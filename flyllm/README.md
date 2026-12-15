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

**scripts/flyllm/train.py** (`python -m scripts.flyllm.train`): Trains a model from a config file, like notebooks/train_fly_llm.py but as a script, saving the debug and loss figures as PNG files.

**scripts/flyllm/build_dataset_cache.py** (`python -m scripts.flyllm.build_dataset_cache`): Builds the dataset cache file for a config, so a cluster job can build it on a CPU-only node before training jobs use it.

**cluster/launch_train.py** (`python -m cluster.launch_train`): Submits a train.py job to the Janelia cluster, with its logs, models, and figures in one output dir (by default a new numbered dir in `runs/`).  Its `--animal` option (default `flyllm`) says which animal's train script to run.

**cluster/launch_build_dataset_cache.py** (`python -m cluster.launch_build_dataset_cache`): Submits a build_dataset_cache.py job to a CPU queue on the Janelia cluster.  It takes the same `--animal` option.
