"""
Helpers for running under LSF, the job scheduler on the Janelia cluster.  Imports nothing heavy, so it can be
imported before numpy and torch.
"""

import importlib.util
import os
import shlex
import subprocess

LOGIN_HOST = 'login2'

THREAD_COUNT_VARIABLE_NAMES = ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']


def limit_threads_to_lsf_slots() -> int | None:
    """
    If running in an LSF job, sets OMP_NUM_THREADS, MKL_NUM_THREADS, and OPENBLAS_NUM_THREADS to the job's
    slot count, $LSB_DJOB_NUMPROC, so numpy and torch don't start a thread for every core on the node.
    Returns the slot count, or None if not in an LSF job (and then changes nothing).

    Must be called before numpy or torch is imported, since they read these variables when they're imported.
    """
    slot_count_str_maybe: str | None = os.environ.get('LSB_DJOB_NUMPROC')
    if slot_count_str_maybe is None:
        return None
    for name in THREAD_COUNT_VARIABLE_NAMES:
        os.environ[name] = slot_count_str_maybe
    return int(slot_count_str_maybe)


def animal_script_module_name(animal: str, script_name: str) -> str:
    """
    Returns the name of the module scripts.<animal>.<script_name>, e.g. scripts.flyllm.train, which a job runs
    with python -m.  Raises ValueError if there is no such module.
    """
    module_name = f'scripts.{animal}.{script_name}'
    try:
        spec = importlib.util.find_spec(module_name)
    except ModuleNotFoundError:
        spec = None
    if spec is None:
        raise ValueError(f'No {script_name} script for animal {animal!r}: there is no module {module_name}')
    return module_name


def submit_job(bsub_args: list[str]) -> None:
    """ Runs bsub with these arguments (bsub_args[0] is 'bsub') on the login node, via ssh. """
    # ssh joins its arguments into one string for the remote shell, so quote them here
    remote_command = shlex.join(bsub_args)
    print(f'Submitting: {remote_command}')
    subprocess.run(['ssh', '-A', LOGIN_HOST, remote_command], check=True)
