"""
The dataset cache: files holding the datasets that flyllm.prepare.init_datasets builds, so that later runs with
the same data and config load them instead of rebuilding them.  This module has the cache key, the cache file
path, and saving and loading.  Building the datasets is in flyllm/prepare.py.
"""

import hashlib
import json
import logging
import os
import pickle

import numpy as np
import torch

from flyllm import animals

LOG = logging.getLogger(__name__)

# Bump this when something other than DATASET_SOURCE_FILES and DATASET_CONFIG_KEYS alters the datasets
# init_datasets builds (e.g. a numpy upgrade that changes results), or when save_dataset_cache changes what
# it saves, so that existing dataset cache files are no longer used.
DATASET_CACHE_VERSION = 2

# Source files, relative to the repository root, whose code builds the datasets init_datasets builds for
# every animal: the files whose functions run while building them.  Each animal adds its own files, including
# its config module, whose constants they use (flyllm.animals.Animal.dataset_source_file_names).  Their
# contents are part of the dataset cache key, so editing any of them gives a new cache file. If
# dataset-building code starts using another file, add it here.
DATASET_SOURCE_FILES = [
    'apf/data.py', 'apf/dataset.py', 'apf/features.py', 'apf/io.py', 'apf/utils.py',
    'flyllm/animals.py', 'flyllm/prepare.py',
]

# Config entries that affect the datasets init_datasets builds (via make_dataset and load_and_filter_data).
# If dataset-building code starts reading another config entry, add it here.
DATASET_CONFIG_KEYS = [
    'animal', 'intrainfile', 'invalfile', 'contextl', 'tspred_global', 'dataset_params',
    'discreteidx', 'discretize_nbins', 'discretize_epsilon', 'all_discretize_epsilon', 'simplify_out',
    'bin_edges_absolute', 'categories', 'output_categories', 'augment_flip',
    'body_centric_kp', 'use_raw_kp', 'use_raw_kp_sensory', 'global_velocity_only', 'mouse_feature_set',
]

def _json_default(x):
    """ json.dumps default for dataset cache keys: numpy values as lists/scalars, anything else by repr. """
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return repr(x)

def dataset_source_hash(config):
    """ Returns a SHA-256 hex digest of the names and contents of DATASET_SOURCE_FILES and of config's
    animal's dataset source files. """
    repodir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    h = hashlib.sha256()
    for relpath in DATASET_SOURCE_FILES + animals.config_animal(config).dataset_source_file_names:
        with open(os.path.join(repodir, relpath), 'rb') as f:
            contents = f.read()
        h.update(relpath.encode() + b'\0' + str(len(contents)).encode() + b'\0' + contents)
    return h.hexdigest()

def dataset_cache_key(config, needtraindata, needvaldata, debug_uselessdata):
    """
    Returns a dict of everything the datasets built by init_datasets depend on: the DATASET_CONFIG_KEYS
    entries of config, the input files' sizes and modification times, the arguments, a hash of the contents
    of DATASET_SOURCE_FILES, and DATASET_CACHE_VERSION.
    """
    key = {k: config.get(k) for k in DATASET_CONFIG_KEYS}
    key['input_file_stats'] = {}
    for k in ['intrainfile', 'invalfile']:
        if config.get(k) is not None and os.path.exists(config[k]):
            st = os.stat(config[k])
            key['input_file_stats'][k] = [st.st_size, st.st_mtime_ns]
    key['needtraindata'] = needtraindata
    key['needvaldata'] = needvaldata
    key['debug_uselessdata'] = debug_uselessdata
    key['source_hash'] = dataset_source_hash(config)
    key['version'] = DATASET_CACHE_VERSION
    return key

def dataset_cache_dir_path_maybe(config: dict) -> str | None:
    """
    Returns the absolute path of the dataset cache directory, config['dataset_cache_dir'], or None if caching
    is off (it is not set). A relative dir is relative to the working directory.
    """
    cache_dir_name_maybe: str | None = config.get('dataset_cache_dir')
    if not cache_dir_name_maybe:
        return None
    return os.path.abspath(cache_dir_name_maybe)

def dataset_cache_file_path(cache_dir_path: str, key: dict) -> str:
    """
    Returns the absolute path of the dataset cache file in the directory at cache_dir_path for the datasets
    with this dataset_cache_key. The file name contains a hash of key, so any change to what the datasets
    depend on gives a different file.
    """
    keystr = json.dumps(key, sort_keys=True, default=_json_default)
    return os.path.join(cache_dir_path, f'datasets_{hashlib.sha256(keystr.encode()).hexdigest()[:16]}.pkl')

def _same_value(a, b):
    try:
        return pickle.dumps(a) == pickle.dumps(b)
    except Exception:
        return False

def save_dataset_cache(cache_file_path, key, config_before, config, res):
    """
    Saves the datasets init_datasets built to the file at cache_file_path, along with the config entries
    building them changed (e.g. dataset_params, discretize_epsilon) and the numpy and torch random number
    generator states afterwards (building them draws random numbers), so that loading the cache leaves
    everything as building them would.
    Python's random module is not seeded by init_state, so its state is left alone.
    Also writes the cache key to a .json file next to it, for reference.
    """
    keys = ['dataset_params']
    if res.get('train_dataset') is not None:
        keys += ['train_dataset', 'train_data']
    if res.get('val_dataset') is not None:
        keys += ['val_dataset', 'val_data']
    cache = {
        'res': {k: res[k] for k in keys},
        'config_changes': {k: v for k, v in config.items()
                           if k not in config_before or not _same_value(v, config_before[k])},
        'rng_state': {'numpy': np.random.get_state(), 'torch': torch.get_rng_state()},
    }
    LOG.info(f'Saving datasets to cache file {cache_file_path}...')
    os.makedirs(os.path.dirname(cache_file_path), exist_ok=True)
    # write to a temporary file and rename, so an interrupted save never leaves a partial cache file
    tmp_file_path = f'{cache_file_path}.{os.getpid()}.tmp'
    with open(tmp_file_path, 'wb') as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_file_path, cache_file_path)
    with open(os.path.splitext(cache_file_path)[0] + '.json', 'w') as f:
        json.dump(key, f, indent=2, sort_keys=True, default=_json_default)
    LOG.info('Saved datasets to cache file')

def load_dataset_cache(config, res, cache_file_path):
    """
    Loads datasets saved by save_dataset_cache, from the file at cache_file_path, into res, and applies
    its config changes to config. Also sets the numpy and torch RNG states to the saved ones.
    """
    LOG.info(f'Loading datasets from cache file {cache_file_path}...')
    with open(cache_file_path, 'rb') as f:
        cache = pickle.load(f)
    res.update(cache['res'])
    config.update(cache['config_changes'])
    res['config']['dataset_params'] = res['dataset_params']
    np.random.set_state(cache['rng_state']['numpy'])
    torch.set_rng_state(cache['rng_state']['torch'])
    LOG.info('Loaded datasets from cache file')
