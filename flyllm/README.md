# FlyLLM

Reorganization of flyllm.py and a subset of MABeFlyUtils.py, copied from https://github.com/kristinbranson/MABe2022

### Modules

**run_flyllm.py**: Main entry point. Loads data, trains a model, visualizes process.

**config.py**: Parameters for feature extraction.

**features.py**: Functions for extracting features from tracking data.

**dataset.py**: FlyMLMDataset class.

**model.py**: Neural network modules and related functions.

**io.py**: Functions for loading and saving models, data and config.

**plotting.py**: Functions for plotting flies, features, and other debugging information.

**simulation.py**: Functions to run model in an open loop and animate the output.

**utils.py**: Math utils, completely agnostic of data, features or models.

**pose.py**: 

**legacy.py**: Functions not currently used by rest of the code.
### Scripts

These live outside this package, and are run with `python -m`.

**scripts/flyllm/train.py** (`python -m scripts.flyllm.train`): Trains a model from a config file, like notebooks/train_fly_llm.py but as a script, saving the debug and loss figures as PNG files.  Trains on all visible GPUs (or `--gpus N` of them), one process each, with DistributedDataParallel.

**scripts/flyllm/build_dataset_cache.py** (`python -m scripts.flyllm.build_dataset_cache`): Builds the dataset cache file for a config, so a cluster job can build it on a CPU-only node before training jobs use it.

**scripts/flyllm/optimal_binning.py** (`python -m scripts.flyllm.optimal_binning`): Finds optimal bin edges for a config's discretized outputs, like notebooks/flyllm_optimal_binning.py but as a script that runs headless, with all its figures, the binning info and the bin edges in `--outdir`.

**cluster/launch_train.py** (`python -m cluster.launch_train`): Submits a train.py job to the Janelia cluster, with its logs, models, and figures in one output dir (by default a new numbered dir in `runs/`).  Its `--animal` option (default `flyllm`) says which animal's train script to run.

**cluster/launch_build_dataset_cache.py** (`python -m cluster.launch_build_dataset_cache`): Submits a build_dataset_cache.py job to a CPU queue on the Janelia cluster.  It takes the same `--animal` option.

**cluster/launch_optimal_binning.py** (`python -m cluster.launch_optimal_binning`): Submits an optimal_binning.py job to a CPU queue on the Janelia cluster, with its logs and output in one output dir (by default a new numbered dir in `runs/`).  It takes the same `--animal` option.
