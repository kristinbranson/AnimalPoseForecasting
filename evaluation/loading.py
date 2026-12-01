"""Loading a trained model and data prepared the way it was trained, for simulation and hidden-state caching.

Configs are read, and datasets built, by the package of the animal (e.g. flyllm): its config.read_config (or
animals.read_config, if it has one) and prepare.init_datasets. The package is set with set_package (the animal
profile's PACKAGE), or $APF_PACKAGE; the default is flyllm.
"""
import errno
import importlib
import os
import time

import numpy as np
import torch

APF_PACKAGE = os.environ.get('APF_PACKAGE', 'flyllm')


def set_package(name):
    """Use package `name` (e.g. flyllm) to read configs and build datasets."""
    global APF_PACKAGE
    APF_PACKAGE = name


def load_config(config_path, model_path):
    """Config with the model's stored config and dataset_params overlaid (as flyllm.prepare.init_config does).

    The checkpoint is loaded on the CPU, so CUDA is not initialized before GPU workers are forked.
    """
    from apf.io import load_config_from_model_file
    try:
        read_config = importlib.import_module(f"{APF_PACKAGE}.animals").read_config  # packages for several animals
    except (ImportError, AttributeError):
        read_config = importlib.import_module(f"{APF_PACKAGE}.config").read_config
    config = read_config(config_path)
    state = torch.load(model_path, map_location='cpu', weights_only=False)
    load_config_from_model_file(loadmodelfile=model_path, config=config, state=state)
    del state
    params = config.get('dataset_params')
    if not params or 'inputs' not in params or 'labels' not in params:
        raise ValueError(f"{model_path} does not store dataset_params with inputs and labels")
    return config


def same_params(a, b):
    """Whether two (nested) dataset_params are equal, comparing arrays by value."""
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() and \
            all(same_params(a[k], b[k]) for k in a)
    if isinstance(a, (np.ndarray, np.number, float, int)) or isinstance(b, (np.ndarray, np.number, float, int)):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False
        if a.dtype.kind in 'fc' and b.dtype.kind in 'fc':
            return np.array_equal(a, b, equal_nan=True)
        if a.dtype == object or b.dtype == object:
            return all(same_params(x, y) for x, y in zip(a.ravel(), b.ravel()))
        return np.array_equal(a, b)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b) and \
            all(same_params(x, y) for x, y in zip(a, b))
    if hasattr(a, '__dict__') and not isinstance(a, type):
        return type(a) is type(b) and same_params(vars(a), vars(b))
    return a == b


def load_dataset(config, data_path):
    """Dataset for data_path, normalized/binned with config['dataset_params'] (those of the model).

    init_datasets sets config['dataset_params'] to the new dataset's get_params(); they must equal the model's.
    The model's params are put back afterwards, so the next data file is also built from them.
    """
    init_datasets = importlib.import_module(f"{APF_PACKAGE}.prepare").init_datasets
    model_params = config['dataset_params']
    config['invalfile'] = data_path
    for attempt in range(5):
        try:
            res = init_datasets(config=config, needtraindata=False, needvaldata=True, res={'config': config},
                                debug_uselessdata=False)
            break
        except OSError as e:
            # NFS "stale file handle": another job replaced the shared dataset cache file while it was being read
            if e.errno != errno.ESTALE or attempt == 4:
                raise
            print(f"Stale file handle reading the dataset cache ({e}); retrying in 60s", flush=True)
            time.sleep(60)
    data_params = config['dataset_params']
    config['dataset_params'] = model_params
    if not same_params(model_params, data_params):
        raise RuntimeError(f"The dataset built for {data_path} does not use the model's dataset_params")
    dataset = res['val_dataset']
    assert not dataset.flatten, "Flattened datasets are not supported"
    return dataset, res['val_data']


def load_model(config, dataset, model_path, device):
    """The trained TransformerModel, in eval mode."""
    from apf.io import load_model as load_weights
    from apf.models import TransformerModel, initialize_model
    model, _ = initialize_model(config, dataset, device)
    assert type(model) is TransformerModel, f"Unsupported model class {type(model).__name__}"
    load_weights(model_path, model, device, weights_only=False)
    model.eval()
    return model
