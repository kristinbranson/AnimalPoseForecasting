"""Small helpers. The file writers write to a temporary file and rename it, so a job killed while writing never
leaves a partly written file behind (a resumed run would otherwise read it as finished)."""
import json
import os
import tempfile

import numpy as np


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, data, indent=2):
    """Writes data as JSON (numpy arrays and scalars as lists and numbers), atomically."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix='.tmp_', suffix='.json')
    with os.fdopen(fd, 'w') as f:
        json.dump(data, f, indent=indent, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def save_npz(path, **arrays):
    """np.savez_compressed, atomically."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), prefix='.tmp_', suffix='.npz')
    os.close(fd)
    np.savez_compressed(tmp, **arrays)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def n_cpus():
    """The CPUs this process may use: an LSF job's slots ($LSB_DJOB_NUMPROC), a Slurm job's CPUs
    ($SLURM_CPUS_PER_TASK), or else the CPUs this process is allowed to run on."""
    for name in ['LSB_DJOB_NUMPROC', 'SLURM_CPUS_PER_TASK']:
        if os.environ.get(name):
            return max(1, int(os.environ[name]))
    return max(1, len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1)
