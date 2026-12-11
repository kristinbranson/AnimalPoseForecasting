"""Job runners: start Python scripts as background jobs, one GPU per job, and report which of these jobs are still
queued or running. A job is a name, a Python script and the script's command-line arguments; the runner does not
know what the script does. Every runner is a JobRunner, the base class that holds what all runners share and declares
the two methods, active and submit, that each kind of runner defines. There are two kinds of runner:
- 'lsf' (LSFRunner) submits each job to the cluster's IBM LSF scheduler with bsub, and lists the jobs with bjobs,
  both through evaluation/utils/lsf.py (here if LSF is installed on this machine, otherwise on a login node via ssh).
- 'local' (LocalRunner) starts each job as a background process on this machine, at most one job per GPU at a time.
  It writes each started job's process id to a file in a directory (state_dir), so that a program started later can
  tell which of the jobs are still running.
Reporting which jobs are still queued or running lets a program that is run repeatedly avoid starting a job twice.
evaluation/scripts/mabe22/coordinate_search.py is such a program: it starts each fit as a job, and each time it runs,
it asks the runner which jobs are still queued or running before it starts more.

Usage:
    runner = make_runner('lsf', config)        or make_runner('local', config); config: the runner's settings (below)
    runner.dry_run = True                      optional: submit prints the job's command instead of starting it
    names = runner.active()                    the names of the jobs still queued or running; set of str.
                                               lsf: all of this user's LSF jobs, also those other programs started;
                                               local: the jobs recorded in state_dir
    started = runner.submit(name, script, arguments, minutes)
                                               starts or queues one job; True if the job was started or queued,
                                               False if there is no room for it now (local: every GPU is busy)

submit's inputs:
  name: the job's name, by which active reports it; str
  script, arguments: the Python script to run and its command-line arguments; str, list of str. The job runs, in
    code_dir, the runner's launcher followed by the script and the arguments (JobRunner.job_command). The launcher is
    the command that starts a Python script on the runner's machines, e.g. ["/path/to/env/bin/python", "-m"] for lsf,
    ["python", "-m"] for local. With a launcher that ends in "-m", script is a module name importable from code_dir
    (e.g. 'evaluation.scripts.mabe22.group_embedding' with code_dir the repository's root); with a launcher such as
    ["python"], it is a file in code_dir.
  minutes: an upper bound on the job's run time; int. lsf passes it to bsub -W; local ignores it.
submit raises SubmissionError if the job could not be submitted; active raises RuntimeError if the jobs cannot be
listed.

The runner's settings, config, are a dict of the keyword arguments of the runner's constructor (coordinate_search.py
reads them from its search config's "runners"):
  lsf:   code_dir, log_dir, launcher (list of str), queues (list; successive jobs rotate over them), slots (LSF slots
         per job), login_host (optional: the login node on which bsub and bjobs are run via ssh when LSF is not
         installed on this machine; default lsf.LOGIN_HOST)
  local: code_dir, log_dir, launcher (list of str), gpus (list of GPU ids), state_dir (the directory of the started
         jobs' process id files)
Supporting another scheduler (e.g. SLURM, with sbatch and squeue) means adding a subclass of JobRunner that defines
active and submit, and adding it to RUNNERS.
"""
import abc
import json
import os
import shlex
import subprocess

from evaluation.utils import lsf

BSUB_SUBMITTED_MESSAGE = 'is submitted'  # bsub's output for a submitted job: 'Job <id> is submitted to queue <q>.'
# /proc/<pid>/stat: the field (counted from 1) of the process's start time, and the field the fields after the
# command name (which is in parentheses and may hold spaces) start at
PROC_STAT_START_TIME_FIELD = 22
PROC_STAT_FIELD_AFTER_COMMAND = 3
JOB_STATE_KEYS = {'name', 'pid', 'gpu'}  # the keys every LocalRunner state file has ('start_time' is optional)


class SubmissionError(RuntimeError):
    """A job could not be submitted (the scheduler refused it, or its command could not be started)."""


def process_start_time(pid):
    """
    start_time = process_start_time(pid)
    Reads when a process started, from /proc/<pid>/stat (Linux). With the process id, the start time identifies a
    process: a later process that reuses the id has another start time.
    Inputs:
    pid: the process id; int
    Outputs:
    start_time: the process's start time, field 22 (starttime) of /proc/<pid>/stat, in clock ticks since the machine
      booted; int. None if /proc/<pid>/stat cannot be read: no process has this id, or the system has no /proc.
    """
    try:
        with open(f'/proc/{pid}/stat') as f:
            stat = f.read()
    except OSError:
        return None
    # Split only the text after the last ')', as the command name (field 2) is in parentheses and may hold spaces
    # and parentheses; the first field after it is field PROC_STAT_FIELD_AFTER_COMMAND
    fields_after_command = stat[stat.rindex(')') + 1:].split()
    return int(fields_after_command[PROC_STAT_START_TIME_FIELD - PROC_STAT_FIELD_AFTER_COMMAND])


def process_exists(pid, start_time=None):
    """
    exists = process_exists(pid, start_time=None)
    Checks whether a process recorded earlier is still there. Two cases:
    - start_time is given: the process exists if the process with this id started at start_time
      (process_start_time), so that another process that reuses the id does not count;
    - start_time is None: the process exists if os.kill(pid, 0) succeeds, that is, a process with this id exists and
      this user may signal it. That process may be another one that reuses the id.
    In both cases, a finished child process not yet reaped by its parent (a zombie) exists.
    Inputs:
    pid: the process id; int
    start_time: the process's start time, as process_start_time returned it when the process was recorded; int or
      None. None (default): the start time is not known (not recorded, or the system has no /proc).
    Outputs:
    exists: True if the process exists; bool
    """
    if start_time is not None:
        return process_start_time(pid) == start_time
    try:
        os.kill(pid, 0)  # signal 0: only checks that the process exists
    except OSError:
        return False
    return True


class JobRunner(abc.ABC):
    """What every job runner has: the directory the jobs run in, the directory of their output, the launcher, the
    dry_run switch, and the two methods active and submit, which each kind of runner defines."""

    def __init__(self, code_dir, log_dir, launcher):
        """
        runner = JobRunner(code_dir, log_dir, launcher)
        Sets the settings every runner has, with dry_run False. Called by the constructor of each kind of runner;
        JobRunner itself cannot be made, as it does not define active and submit.
        Inputs:
        code_dir: the directory the jobs run in; str
        log_dir: the directory of the jobs' output files; str
        launcher: the command that starts a Python script on the runner's machines, followed by the script and its
          arguments, for example ["python", "-m"]; list of str
        Outputs:
        runner: the runner, with attributes
          code_dir, log_dir, launcher: the inputs
          dry_run: whether submit only prints the job's command instead of starting it; bool
        """
        self.code_dir, self.log_dir, self.launcher = code_dir, log_dir, list(launcher)
        self.dry_run = False

    def job_command(self, script, arguments):
        """
        command = runner.job_command(script, arguments)
        Builds the command a job runs: the runner's launcher followed by the script and its arguments.
        Inputs:
        script: the Python script the job runs, a module name or a file in code_dir (see the module docstring); str
        arguments: the script's command-line arguments; list of str
        Outputs:
        command: the job's command; list of str
        """
        return self.launcher + [script] + list(arguments)

    @abc.abstractmethod
    def active(self):
        """
        names = runner.active()
        Returns the names of the jobs that are queued or running. Raises RuntimeError if they cannot be listed.
        Outputs:
        names: the names of those jobs; set of str
        """

    @abc.abstractmethod
    def submit(self, name, script, arguments, minutes):
        """
        started = runner.submit(name, script, arguments, minutes)
        Starts or queues one job that runs job_command(script, arguments) in code_dir, with one GPU; in a dry run,
        prints the job's command instead. Raises SubmissionError if the job could not be submitted.
        Inputs:
        name: the job's name, by which active reports it; str
        script: the Python script the job runs, a module name or a file in code_dir (see the module docstring); str
        arguments: the script's command-line arguments; list of str
        minutes: an upper bound on the job's run time, in minutes; int
        Outputs:
        started: True if the job was started or queued (in a dry run: would have been), False if there is no room for
          it now; bool
        """


class LSFRunner(JobRunner):
    """IBM LSF: bsub / bjobs, through evaluation/utils/lsf.py."""

    def __init__(self, code_dir, log_dir, launcher, queues, slots, login_host=lsf.LOGIN_HOST):
        """
        runner = LSFRunner(code_dir, log_dir, launcher, queues, slots, login_host=lsf.LOGIN_HOST)
        Makes a runner that submits jobs to the IBM LSF scheduler with bsub and lists them with bjobs, both through
        lsf.run_lsf_command: here if LSF is installed on this machine, otherwise on login_host via ssh. The runner
        starts with dry_run False and no job submitted.
        Inputs:
        code_dir: the directory the jobs run in (bsub -cwd); str
        log_dir: the directory of the jobs' LSF output files, <log_dir>/<job name>_<LSF job id>.log; str
        launcher: the command that runs a job's Python script, followed by the script and its arguments, for example
          ["/path/to/env/bin/python", "-m"]; list of str
        queues: the LSF queues to submit to; successive submissions rotate over them; list of str
        slots: the number of LSF slots each job requests (bsub -n); int
        login_host: the login node on which bsub and bjobs are run via ssh when LSF is not installed on this
          machine; str, default lsf.LOGIN_HOST
        Outputs:
        runner: the LSFRunner, with attributes
          code_dir, log_dir, launcher, queues, slots, login_host: the inputs
          dry_run: whether submit only prints the bsub command instead of running it; bool
          n_submitted: the number of submissions so far, dry-run ones included, used to rotate the queues; int
        """
        super().__init__(code_dir, log_dir, launcher)
        self.queues, self.slots, self.login_host = list(queues), slots, login_host
        self.n_submitted = 0

    def active(self):
        """
        names = runner.active()
        Returns the names of this user's LSF jobs that are queued or running (lsf.active_jobs, which says which
        states count). These are all of the user's jobs, not only those this runner submitted. Raises RuntimeError
        if bjobs fails, does not answer, or cannot be reached via ssh, so that a caller never takes a failed bjobs for
        "no job is running"; a bjobs that finds no job is not a failure.
        Outputs:
        names: the names of those jobs, for an element of a job array without its index; set of str
        """
        return set(lsf.active_jobs(name_prefix='', login_host=self.login_host, exception_type=RuntimeError))

    def submit(self, name, script, arguments, minutes):
        """
        submitted = runner.submit(name, script, arguments, minutes)
        Submits one job with bsub (lsf.run_lsf_command) to the next queue; the queues rotate per submission, dry-run
        ones included. The job runs in code_dir, requests one GPU, and runs the launcher followed by script and
        arguments (JobRunner.job_command), and LSF writes its output to <log_dir>/<name>_<LSF job id>.log. In a dry
        run, prints the bsub command instead of running it.
        Raises SubmissionError if bsub cannot be run, does not answer (within lsf.BSUB_TIMEOUT_SECONDS), or its
        output does not say that the job was submitted (BSUB_SUBMITTED_MESSAGE).
        Inputs:
        name: the job's name (bsub -J); str
        script: the Python script the job runs, a module name or a file in code_dir (see the module docstring); str
        arguments: the script's command-line arguments; list of str
        minutes: the job's run-time limit in minutes (bsub -W); int
        Outputs:
        submitted: always True, as LSF queues every job; bool
        """
        # Rotate over the queues, one queue per submission
        queue = self.queues[self.n_submitted % len(self.queues)]
        self.n_submitted += 1
        # Build the bsub command, followed by the job's command; in the output file's name, LSF replaces %J by the
        # job id
        command = (['bsub', '-gpu', 'num=1', '-n', str(self.slots), '-q', queue, '-W', str(minutes), '-J', name,
                    '-cwd', self.code_dir, '-o', os.path.join(self.log_dir, f'{name}_%J.log')]
                   + self.job_command(script, arguments))
        if self.dry_run:
            print('  would submit: ' + shlex.join(command))
            return True
        # Run bsub; the job counts as submitted only if bsub's output says so
        try:
            completed = lsf.run_lsf_command(command, timeout=lsf.BSUB_TIMEOUT_SECONDS, login_host=self.login_host,
                                            exception_type=SubmissionError)
        except OSError as error:
            raise SubmissionError(f'bsub could not be run for {name}: {error}') from error
        if BSUB_SUBMITTED_MESSAGE not in completed.stdout:
            output = ' '.join(text.strip() for text in (completed.stdout, completed.stderr) if text.strip())
            raise SubmissionError(f'bsub failed for {name} (exit status {completed.returncode}): {output}')
        return True


class LocalRunner(JobRunner):
    """Runs jobs as background processes on this machine, one per GPU at a time. The jobs' process ids are written to
    files in state_dir, so that a LocalRunner made later, in this process or in another one, with the same state_dir
    sees which of the jobs are still running."""

    def __init__(self, code_dir, log_dir, launcher, gpus, state_dir):
        """
        runner = LocalRunner(code_dir, log_dir, launcher, gpus, state_dir)
        Makes a runner that starts jobs as background processes on this machine, at most one per GPU at a time. The
        runner starts with dry_run False.
        Inputs:
        code_dir: the directory the jobs run in; str
        log_dir: the directory of the jobs' output: each job's stdout and stderr are appended to
          <log_dir>/<job name>.log; str
        launcher: the command that runs a job's Python script, followed by the script and its arguments, for example
          ["python", "-m"]; list of str
        gpus: the ids of the GPUs the jobs may use, for example [0, 1]; list. A job's GPU id is passed to it as
          CUDA_VISIBLE_DEVICES.
        state_dir: the directory that records the jobs started, so that a LocalRunner made later with the same
          state_dir, in this process or in another one, sees them; str. It holds one file
          <process id>.json per job started, {'name': job name, 'pid': process id, 'gpu': GPU id, 'start_time': the
          process's start time (process_start_time; None if it could not be read)}; files written without
          'start_time' are read as well. When dry_run is False, LocalRunner._running deletes the file of a job that no
          longer counts as running; when dry_run is True, it leaves the file in place.
        Outputs:
        runner: the LocalRunner, with attributes
          code_dir, log_dir, launcher, gpus, state_dir: the inputs
          dry_run: whether this is a dry run: submit only prints the command instead of starting it, and no state file
            is deleted; bool
        """
        super().__init__(code_dir, log_dir, launcher)
        self.gpus, self.state_dir = list(gpus), state_dir

    @staticmethod
    def _read_job(path):
        """
        job = LocalRunner._read_job(path)
        Reads one job's state file (see LocalRunner.__init__, state_dir). A file that cannot be read, is not JSON (for
        example because it is still being written), or lacks a key of JOB_STATE_KEYS is skipped with a printed note
        and left in place, so that a later call reads it again.
        Inputs:
        path: the state file's path; str
        Outputs:
        job: the job's record, with keys 'name' (job name; str), 'pid' (process id; int), 'gpu' (GPU id) and, in files
          that have it, 'start_time' (the process's start time; int or None); dict. None if the file was skipped.
        """
        # Skip a file that cannot be read or is not JSON, which may still be being written, and leave it for a later
        # call
        try:
            with open(path) as f:
                job = json.load(f)
        except (OSError, ValueError) as error:
            print(f'  skipping the job state file {path}, which cannot be read: {error}')
            return None
        # Skip, as well, a file that is not a record with every key of JOB_STATE_KEYS
        if not isinstance(job, dict) or not JOB_STATE_KEYS <= job.keys():
            print(f'  skipping the job state file {path}, which lacks some of the keys {sorted(JOB_STATE_KEYS)}')
            return None
        return job

    def _running(self):
        """
        running = runner._running()
        Finds the jobs recorded in state_dir that count as running. When dry_run is False, also deletes the file of
        each recorded job that does not count as running; when dry_run is True, deletes nothing. The jobs recorded are
        those started by any LocalRunner with this state_dir, in this process or in another one;
        LocalRunner._read_job reads their files and skips the files it cannot read. Which jobs count, in two cases:
        - a job started by this process (a child) that has finished is reaped (os.waitpid) and does not count;
        - every other job counts as running while its process exists (process_exists): with the start time recorded
          in its file, while the process with the job's process id started at that time; for a file without a start
          time, while a process with that id exists and this user may signal it, which may be another process that
          reuses the id. In both cases, a finished job counts as running while its process has not been reaped by
          its parent, the process that started it, if that parent is another process that is still alive.
        Outputs:
        running: the GPU each running job uses; dict {job name (str): GPU id}. Empty if state_dir does not exist.
        """
        running = {}
        if not os.path.isdir(self.state_dir):
            return running
        for file in os.listdir(self.state_dir):
            path = os.path.join(self.state_dir, file)
            job = self._read_job(path)
            if job is None:
                continue
            # A finished child stays a zombie until it is reaped, and a zombie still exists for process_exists, so
            # reap finished children first; a job started by another process is not a child of this one.
            try:
                reaped_pid, _ = os.waitpid(job['pid'], os.WNOHANG)  # 0 if the child is still running
            except ChildProcessError:
                reaped_pid = 0
            # Count a job that was not reaped just now as running while its process exists. Delete the state file
            # of a job that does not count, so that later calls do not read it, unless this is a dry run, which
            # changes no file
            if reaped_pid != job['pid'] and process_exists(job['pid'], job.get('start_time')):
                running[job['name']] = job['gpu']
            elif not self.dry_run:
                os.remove(path)
        return running

    def active(self):
        """
        names = runner.active()
        Returns the names of the jobs recorded in state_dir, by any LocalRunner with this state_dir in this process or
        in another one, that count as running (LocalRunner._running, which, when dry_run is False, deletes the state
        files of the others).
        Outputs:
        names: the names of those jobs; set of str
        """
        return set(self._running())

    def submit(self, name, script, arguments, minutes=None):
        """
        started = runner.submit(name, script, arguments, minutes=None)
        Starts the job now on a free GPU, that is, a GPU that no job counted as running by LocalRunner._running uses.
        Three cases:
        - every GPU is busy: starts nothing; the caller can submit the job again later;
        - a GPU is free, in a dry run: prints the command and the first free GPU instead of starting the job. As the
          dry run starts nothing, it does not occupy that GPU, so every job of the dry run is shown on the first GPU
          that the real jobs leave free;
        - a GPU is free, not in a dry run: creates log_dir and state_dir if needed; runs the launcher followed by script
          and arguments (JobRunner.job_command), in code_dir, as a background process in a new session (so that it
          keeps running if the process that called submit ends), with CUDA_VISIBLE_DEVICES set to the first free GPU
          and stdout and stderr appended to <log_dir>/<name>.log; and writes the job's <process id>.json to state_dir,
          with the process's start time (process_start_time). Raises SubmissionError if the directories cannot be
          created or the process cannot be started.
        Inputs:
        name: the job's name; str
        script: the Python script the job runs, a module name or a file in code_dir (see the module docstring); str
        arguments: the script's command-line arguments; list of str
        minutes: ignored, as local jobs have no time limit; default None
        Outputs:
        started: True if the job was started (in a dry run: would have been); False if every GPU is busy; bool
        """
        # Find the free GPUs: those that no job counted as running uses
        busy = set(self._running().values())
        free = [g for g in self.gpus if g not in busy]
        if not free:
            return False
        command = self.job_command(script, arguments)
        if self.dry_run:
            print(f'  would run on GPU {free[0]}: ' + shlex.join(command))
            return True
        # Create state_dir and log_dir if needed, and start the job on the first free GPU, in code_dir, with its output
        # appended to <log_dir>/<name>.log
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(free[0])}
        try:
            os.makedirs(self.state_dir, exist_ok=True)
            os.makedirs(self.log_dir, exist_ok=True)
            with open(os.path.join(self.log_dir, f'{name}.log'), 'a') as log:
                process = subprocess.Popen(command, cwd=self.code_dir, env=env, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)  # keeps running if this process ends
        except OSError as error:
            raise SubmissionError(f'{name} could not be started ({shlex.join(command)}): {error}') from error
        # Record the job in state_dir, so that this runner and any later LocalRunner with the same state_dir count it
        # as running while its process exists
        job = {'name': name, 'pid': process.pid, 'gpu': free[0], 'start_time': process_start_time(process.pid)}
        with open(os.path.join(self.state_dir, f'{process.pid}.json'), 'w') as f:
            json.dump(job, f)
        return True


RUNNERS = {'lsf': LSFRunner, 'local': LocalRunner}


def make_runner(kind, config):
    """
    runner = make_runner(kind, config)
    Makes a job runner of the given kind with the given settings.
    Inputs:
    kind: the kind of runner: 'lsf' (LSFRunner) or 'local' (LocalRunner), the keys of RUNNERS; str
    config: the runner's settings (in coordinate_search.py, the search config's "runners"[kind]); dict, passed as
      keyword arguments to the runner's constructor (see the module docstring, LSFRunner.__init__ and
      LocalRunner.__init__)
    Outputs:
    runner: the job runner, with dry_run False; LSFRunner or LocalRunner
    """
    return RUNNERS[kind](**config)
