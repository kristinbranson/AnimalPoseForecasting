"""Running the evaluation's stages (evaluation/stages.py) as LSF jobs, on the Janelia cluster: each stage is a job
running `python -m evaluation.scripts.evaluate stage NAME RUN_DIR`, which waits for the jobs of the stages it needs.
Used by evaluation/scripts/evaluate.py (unless --local).

TODO: Once we merge with adam2 this should be deleted and we import from there.

Imports nothing heavy, so it can be imported before numpy and torch (limit_threads_to_lsf_slots must run before
they are imported).
"""
import argparse
import copy
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LOGIN_HOST = 'login2'  # where LSF commands are run via ssh when this machine has no LSF
BSUB_TIMEOUT_SECONDS = 900  # how long to wait for bsub, which can take minutes when LSF is busy
BJOBS_NO_JOBS_MESSAGE = 'no unfinished job found'  # bjobs' message (lowercased) when the user has no job left

THREAD_COUNT_VARIABLE_NAMES = ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']


def limit_threads_to_lsf_slots():
    """In an LSF job, sets OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to the job's slot count
    ($LSB_DJOB_NUMPROC), so numpy and torch don't start a thread for every core of the node.

    Returns the slot count, or None outside an LSF job (and then changes nothing). Must be called before numpy or
    torch is imported, since they read these variables when they are imported.
    """
    slots = os.environ.get('LSB_DJOB_NUMPROC')
    if slots is None:
        return None
    for name in THREAD_COUNT_VARIABLE_NAMES:
        os.environ[name] = slots
    return int(slots)


def run_lsf_command(args, timeout=120, login_host=LOGIN_HOST, exception_type=SystemExit):
    """
    completed = run_lsf_command(args, timeout=120, login_host=LOGIN_HOST, exception_type=SystemExit)
    Runs an LSF command (e.g. ['bjobs', ...]) and waits for it to end: here if the command is installed on this
    machine, otherwise on login_host via ssh. Fails within timeout seconds instead of hanging, e.g. when ssh would wait
    for a password or a host key confirmation (it never prompts: BatchMode). Raises exception_type, with a message
    saying what to do, in two cases: the command does not answer within timeout seconds, or ssh fails (exit status
    255). The LSF command's own exit status is not checked here; the callers check it.
    Inputs:
    args: the LSF command and its arguments; list of str
    timeout: how long to wait for the command, in seconds; int, default 120
    login_host: the host the command is run on via ssh when it is not installed on this machine; str, default
      LOGIN_HOST
    exception_type: the exception class raised when the command does not answer or ssh fails; default SystemExit,
      which ends a command-line script with the message. A caller that goes on after such a failure passes another
      class, e.g. RuntimeError.
    Outputs:
    completed: the finished command: its exit status (returncode), standard output (stdout) and standard error
      (stderr), as text; subprocess.CompletedProcess
    """
    if shutil.which(args[0]):
        cmd, where = args, 'here'
    else:
        cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', login_host, shlex.join(args)]
        where = f"on {login_host} via ssh (no {args[0]} on this machine)"
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
    except subprocess.TimeoutExpired:
        if where == 'here':  # LSF is installed, just slow: a bsub may still have gone through
            raise exception_type(f"{args[0]} did not answer within {timeout}s (LSF is slow right now). If this was a "
                                 f"bsub, the job may still have been submitted: check bjobs, then rerun this command, "
                                 f"which skips stages that are queued or running.")
        raise exception_type(f"{args[0]} {where} did not answer within {timeout}s. Run this script on a login node.")
    if res.returncode == 255 and cmd[0] == 'ssh':
        raise exception_type(f"Could not ssh to {login_host} to run {args[0]}: {res.stderr.strip()}\n"
                             f"Run this script on a login node, where LSF is installed.")
    return res


def leave_login_node(argv):
    """Unless this already runs in an LSF job, or with --local: reruns evaluate.py with these arguments in a small
    interactive LSF job, its output shown here, and exits with its exit code.

    Nothing may run on the login nodes, and checking a run's stages loads its model's checkpoint (to read the config
    the model was trained with). The job's command submits the stages itself (bsub works from compute nodes).
    Called before numpy and torch are imported, so the login node only runs bsub.
    """
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--local', action='store_true')
    p.add_argument('--submit_queue', default=None)
    p.add_argument('-h', '--help', action='store_true')
    args, _ = p.parse_known_args(argv)
    if 'LSB_JOBID' in os.environ or args.local or args.help or argv[:1] == ['stage']:
        return
    inner = f"cd {shlex.quote(REPO_ROOT)} && {shlex.quote(sys.executable)} -u -m evaluation.scripts.evaluate " \
            f"{shlex.join(argv)}"
    cmd = ['bsub', '-I', '-J', 'ev_submit', '-n', '2', '-W', '2:00'] + \
          (['-q', args.submit_queue] if args.submit_queue else []) + [inner]
    if not shutil.which('bsub'):
        cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', LOGIN_HOST, shlex.join(cmd)]
    print("Running this in an LSF job (nothing runs on the login node)...", flush=True)
    sys.exit(subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode)


# ---------------------------------------------------------------------------
# Submitting the stages of a run
# ---------------------------------------------------------------------------

# LSF resources per stage; change with --res stage.key=value (queue=None submits to the default CPU queue)
# Memory comes with slots and differs per queue (24 slots: ~960 GB on gpu_h100, ~360 GB on gpu_l4). The heaviest
# stages are probes (the training features in RAM, ~160+ GB for the flies' usertrain_v3 at layer 5) and cache_train.
# behaviors (flies): ~11 worker-seconds per window, behavior and side, so ~1-1.5 h for 1476 windows with 24 workers.
# simulate is an array of n_jobs jobs, each simulating every n_jobs-th window.
RESOURCES = {
    'simulate': dict(queue='gpu_h100', slots=24, gpus=1, walltime='24:00', n_jobs=16),
    'cache_train': dict(queue='gpu_h100', slots=24, gpus=4, walltime='24:00'),
    'cache_test': dict(queue='gpu_h100', slots=24, gpus=4, walltime='12:00'),
    'probes': dict(queue='gpu_h100', slots=24, gpus=1, walltime='24:00'),
    'behaviors': dict(queue=None, slots=24, gpus=0, walltime='8:00'),
    'realism': dict(queue='gpu_h100', slots=24, gpus=1, walltime='12:00'),
    'video': dict(queue=None, slots=12, gpus=0, walltime='4:00'),
    'summary': dict(queue=None, slots=8, gpus=0, walltime='2:00'),
}


def parse_resources(assignments, gpu_queue=None, cpu_queue=None):
    """RESOURCES with the GPU/CPU stages' queues set (if given), then the --res STAGE.KEY=VALUE overrides."""
    resources = copy.deepcopy(RESOURCES)
    for r in resources.values():
        queue = gpu_queue if r.get('gpus') else cpu_queue
        if queue:
            r['queue'] = queue
    for a in assignments:
        key, sep, value = a.partition('=')
        stage, dot, field = key.partition('.')
        if not sep or not dot or stage not in resources:
            raise SystemExit(f"--res {a!r}: expected stage.key=value with a stage in {list(resources)}")
        resources[stage][field] = None if value in ('', 'None') else int(value) if value.isdigit() else value
    return resources


def job_prefix(run):
    """The job names of a run start with this (derived from its directory)."""
    return 'ev' + hashlib.sha1(run.dir.encode()).hexdigest()[:6]


def active_jobs(run=None, name_prefix=None, login_host=LOGIN_HOST, exception_type=SystemExit):
    """
    active = active_jobs(run=None, name_prefix=None, login_host=LOGIN_HOST, exception_type=SystemExit)
    Lists this user's LSF jobs that are queued or running (pending, running, suspended, provisioning or waiting) and
    whose names start with name_prefix, with bjobs (run_lsf_command). Raises exception_type if bjobs does not answer
    or ssh fails (run_lsf_command), and RuntimeError if bjobs fails for a reason other than finding no such job.
    Inputs:
    run: the evaluation run whose stages' jobs are listed; evaluation.stages.Run. Used only when name_prefix is None.
    name_prefix: the start of the names of the jobs to list, which is removed from the names in the output; str. ''
      lists all of the user's jobs. None (default): '<job_prefix(run)>_', so that the names in the output are the
      run's stages.
    login_host, exception_type: passed to run_lsf_command
    Outputs:
    active: the state of each job listed, by name; dict {job name without name_prefix, and for an element of a job
      array without its index (str): LSF state (str)}. For a job array, 'RUN' if one of its elements is running,
      otherwise the state of the first element bjobs lists.
    """
    if name_prefix is None:
        name_prefix = job_prefix(run) + '_'
    # List the jobs whose names start with name_prefix (with '', all of the user's jobs)
    bjobs_command = ['bjobs', '-noheader', '-o', 'job_name stat'] + (['-J', f"{name_prefix}*"] if name_prefix else [])
    res = run_lsf_command(bjobs_command, login_host=login_host, exception_type=exception_type)
    # bjobs exits with an error both when it finds no such job and when it fails; only the second is an error here
    output = (res.stdout + res.stderr).lower()
    if res.returncode != 0 and 'not found' not in output and BJOBS_NO_JOBS_MESSAGE not in output:
        raise RuntimeError(f"bjobs failed: {res.stdout}{res.stderr}")
    # Keep the jobs in an active state, by name without name_prefix and without a job array element's index
    active = {}
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith(name_prefix) and parts[1] in (
                'PEND', 'RUN', 'PSUSP', 'USUSP', 'SSUSP', 'PROV', 'WAIT'):
            name = re.sub(r'\[\d+\]$', '', parts[0])[len(name_prefix):]
            active[name] = parts[1] if name not in active or parts[1] == 'RUN' else active[name]
    return active


def bsub_command(run, stage, deps, resources):
    r = resources[stage]
    prefix = job_prefix(run)
    name = f"{prefix}_{stage}"
    n_jobs = r.get('n_jobs', 1) if stage == 'simulate' else 1
    array = n_jobs > 1  # every element skips the windows that are already written
    job = f"{name}[1-{n_jobs}]" if array else name
    log = run.path('logs', f"{stage}_%J" + ('_%I' if array else '') + '.log')
    cmd = ['bsub', '-J', job, '-n', str(r['slots']), '-W', r['walltime'], '-o', log]
    if r.get('queue'):
        cmd += ['-q', r['queue']]
    if r.get('gpus'):
        cmd += ['-gpu', f"num={r['gpus']}"]
    if deps:
        cmd += ['-w', ' && '.join(f"done({prefix}_{d})" for d in deps)]
    inner = f"cd {shlex.quote(REPO_ROOT)} && {shlex.quote(sys.executable)} -m evaluation.scripts.evaluate" \
            f" stage {stage} {shlex.quote(run.dir)}" + (f" --shard $LSB_JOBINDEX/{n_jobs}" if array else '')
    return cmd + [inner]


def submit(run, resources, dry_run=False):
    """Submits every stage of the run that is not done, nor already queued or running, with dependencies."""
    if not dry_run:
        print("Checking LSF for this run's jobs...", flush=True)
    active = {} if dry_run else active_jobs(run)
    os.makedirs(run.path('logs'), exist_ok=True)
    pending = set()  # stages that are queued or running, or submitted now
    for stage in run.stages:
        if run.is_done(stage):
            print(f"  {stage:<12} done")
            continue
        if stage in active:
            print(f"  {stage:<12} already {active[stage]}")
            pending.add(stage)
            continue
        deps = run.unfinished_dependencies(stage, started=pending)
        cmd = bsub_command(run, stage, deps, resources)
        if dry_run:
            print('  ' + shlex.join(cmd))
        else:
            print(f"  {stage:<12} submitting...", end='', flush=True)
            res = run_lsf_command(cmd, timeout=BSUB_TIMEOUT_SECONDS)
            if res.returncode != 0:
                raise RuntimeError(f"bsub failed for {stage}: {res.stdout}{res.stderr}")
            print(f" {res.stdout.strip()}", flush=True)
        pending.add(stage)
