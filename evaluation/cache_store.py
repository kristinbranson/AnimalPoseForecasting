"""The files of a hidden-state cache directory (written by evaluation/cache_hidden.py), and reading them.

    rows.npz         agent, frame (int32): row i of every layer file is the window ending at frame[i] of agent[i]
    layer_XX.npy     (n_rows, d_model) float32, one per cached layer
    labels.npy       (n_rows, n_categories) int8 behavior labels of each row: 1, 0, or -1 for unlabeled
    meta.json        what was cached and how, including the category names (columns of labels.npy)
    done/unit_XXXXX  progress markers of the units of rows written so far
"""
import math
import os

import numpy as np

from evaluation.utils import read_json


def layer_tag(layer):
    """File/folder name of a layer: 4 -> '04', and derived layers such as '4.5' -> '04.5'."""
    head, _, tail = str(layer).partition('.')
    return f"{int(head):02d}" + (f".{tail}" if tail else '')


def layer_path(cache_dir, layer):
    return os.path.join(cache_dir, f"layer_{layer_tag(layer)}.npy")


def unit_marker(cache_dir, unit):
    return os.path.join(cache_dir, 'done', f"unit_{unit:05d}")


def read_meta(cache_dir):
    return read_json(os.path.join(cache_dir, 'meta.json'))


def missing_units(cache_dir, meta):
    n_units = math.ceil(meta['n_rows'] / meta['unit_rows'])
    return [u for u in range(n_units) if not os.path.exists(unit_marker(cache_dir, u))], n_units


def check_complete(cache_dir, meta):
    missing, n_units = missing_units(cache_dir, meta)
    if missing:
        raise RuntimeError(f"{cache_dir} is incomplete ({len(missing)}/{n_units} units missing)")


def cache_layers(meta):
    """Layer names in a cache: the model's layers, and derived ones (e.g. a bottleneck '4.5')."""
    return [str(l) for l in meta['layers']] + list(meta.get('derived_layers', {}))


def layer_array(cache_dir, layer):
    """The (n_rows, d_model) hidden states of a layer, memory-mapped."""
    return np.load(layer_path(cache_dir, layer), mmap_mode='r')


def load_cache(cache_dir, layer):
    """(agents, frames, hidden states memmap) of a finished cache directory, e.g. for a notebook."""
    check_complete(cache_dir, read_meta(cache_dir))
    rows = np.load(os.path.join(cache_dir, 'rows.npz'))
    return rows['agent'], rows['frame'], layer_array(cache_dir, layer)


def read_rows(array, rows, block=1 << 16):
    """array[rows] for sorted rows, reading the memmap block by block (sequential reads, skipping empty blocks)."""
    out = np.empty((len(rows), array.shape[1]), np.float32)
    starts = np.searchsorted(rows, np.arange(0, array.shape[0] + block, block))
    for b in range(len(starts) - 1):
        i0, i1 = starts[b], starts[b + 1]
        if i1 > i0:
            chunk = np.asarray(array[b * block:(b + 1) * block])
            out[i0:i1] = chunk[rows[i0:i1] - b * block]
    return out


def iter_blocks(array, rows, block=1 << 18):
    """Yields (start index into rows, features array[rows[start:start+block]]) for sorted rows."""
    for i in range(0, len(rows), block):
        r = rows[i:i + block]
        yield i, np.asarray(array[r[0]:r[-1] + 1])[r - r[0]]
