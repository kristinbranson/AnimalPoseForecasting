"""Helpers for running under LSF, the job scheduler on the Janelia cluster.

Imports nothing heavy, so it can be imported before numpy and torch (limit_threads_to_lsf_slots must run before
they are imported).
"""
import os
import shlex
import shutil
import subprocess

LOGIN_HOST = 'login2'  # where LSF commands are run via ssh when this machine has no LSF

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


def job_slots():
    """The LSF job's slot count, or this machine's CPU count outside a job."""
    return max(1, int(os.environ.get('LSB_DJOB_NUMPROC', os.cpu_count() or 1)))


def run_lsf_command(args, timeout=120):
    """Runs an LSF command (e.g. ['bjobs', ...]) here if LSF is installed, otherwise on LOGIN_HOST via ssh.

    Fails within `timeout` seconds instead of hanging, e.g. when ssh would wait for a password or a host key
    confirmation (it never prompts: BatchMode). Returns the subprocess.CompletedProcess.
    """
    if shutil.which(args[0]):
        cmd, where = args, 'here'
    else:
        cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', LOGIN_HOST, shlex.join(args)]
        where = f"on {LOGIN_HOST} via ssh (no {args[0]} on this machine)"
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
    except subprocess.TimeoutExpired:
        if where == 'here':  # LSF is installed, just slow: a bsub may still have gone through
            raise SystemExit(f"{args[0]} did not answer within {timeout}s (LSF is slow right now). If this was a "
                             f"bsub, the job may still have been submitted: check bjobs, then rerun this command, "
                             f"which skips stages that are queued or running.")
        raise SystemExit(f"{args[0]} {where} did not answer within {timeout}s. Run this script on a login node.")
    if res.returncode == 255 and cmd[0] == 'ssh':
        raise SystemExit(f"Could not ssh to {LOGIN_HOST} to run {args[0]}: {res.stderr.strip()}\n"
                         f"Run this script on a login node, where LSF is installed.")
    return res
