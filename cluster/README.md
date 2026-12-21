# Running jobs on the Janelia cluster

## Launching an optimal-binning job

This finds bin edges for a config's discretized outputs as a batch job on a CPU node.  Using any Python environment with AnimalPoseForecasting installed:

```bash
python -m cluster.launch_optimal_binning <config>.json
```

- It defaults to the `local` CPU queue, 16 slots (240 GB) and an 8 h limit.
  - The job builds the training data itself and doesn't use the dataset cache, so it takes at least as long as a cache build.
  - Use `-n` for more slots, `-q` for another queue and `-W` for another time limit.
  - `--debug-uselessdata` runs on a small subset of the data, which takes about 5 min in the `short` queue.
- Everything goes in `--outdir`: logs, figures and the bin edges.  The default is a new numbered directory, `./runs/<config name>_optimal_binning_run_NN`.  That directory must not already exist.
  - `*_bin_edges.txt` lists each feature's bin edges, one line per feature, to copy into the config's `bin_edges_absolute`.  In the config, the feature indices are strings, e.g. `"0": [...]`.
  - `*_bininfo.npz` also has each feature's transition matrix and log likelihood.
- As with training (below), the job runs with the same `python` you launch it with.  So that environment must be on a filesystem the compute nodes can see.
- New bin edges change the data, so the next training run needs a new dataset cache.



## Launching a dataset-cache build job

Preprocessing the data takes over an hour and doesn't need a GPU.  So build the cache on a CPU node first, and training jobs will just load it.  Using any Python environment with AnimalPoseForecasting installed:

```bash
python -m cluster.launch_build_dataset_cache <config>.json
```

- Its defaults fit the female fly data: the `local` CPU queue, 16 slots (240 GB) and a 6 h limit.
  - The last build took 84 min and peaked at 161 GB of memory.
  - Use `-n` for more slots, `-q` for another queue and `-W` for another time limit.
- The cache file goes in the config's `dataset_cache_dir`.  Make sure that's set to a directory you can write to; `/nrs` is a good place.
  - The file is named after the data-related config settings.  If a matching cache already exists, the job finishes right away without doing anything.
- Logs go in `--outdir`.  The default is a new numbered directory, `./runs/<config name>_build_dataset_cache_run_NN`.
- As with training, the job runs with the same `python` you launch it with.  So that environment must be on a filesystem the compute nodes can see.
- **When you need a new cache:** only when something that affects the data changes.  That means the config entries listed in `DATASET_CONFIG_KEYS` in `flyllm/cache.py`: the data files, `categories`, binning, and the choice of features (e.g. `use_raw_kp`, `body_centric_kp`, `global_velocity_only`); the data files themselves (their size or modification time); the code that builds the datasets (the files listed in `DATASET_SOURCE_FILES` in `flyllm/cache.py`); or whether the run uses `--debug-uselessdata`.
  - Changing model or training settings (learning rate, epochs, GPU count, etc.) reuses the existing cache.
  - If a training run can't find its cache, it builds one itself, but that uses up GPU time.



## Launching a multi-GPU training run job

Using any Python environment with AnimalPoseForecasting installed, run this from the directory where you want the run's output:

```bash
python -m cluster.launch_train <config>.json -q gpu_h100 --gpus 4 -n 48 \
    --outdir runs/<run name>
```

- The launcher submits the job with the same python you run it with. So that environment needs to be on a filesystem the compute nodes can see, such as /groups or /nrs, not a local disk.
- `--gpus N` sets the number of GPUs, one training process each.
  - Each GPU gets its own batch of batch_size samples, so the effective batch is N × batch_size.
  - The default is 1 GPU in gpu_a100.
- `-n` is the number of slots. Use 12 per GPU, so 48 for 4 GPUs.
- The learning rate is multiplied by N. That is the config's "lr_gpu_scaling", which defaults to "linear". The other choice is "sqrt", which multiplies by √N.
  - With linear scaling, 4 GPUs reach the same loss per epoch as 1 GPU. That makes the run about 3.8× faster in wall time.
- The learning rate ramps up over the first 4 epochs. That is the config's "num_warmup_epochs", which defaults to 4.
  - You need warmup with linear scaling. Without it, the higher learning rate gets stuck on an early plateau and never recovers.
- Everything the run writes goes in --outdir: logs, models and figures. That directory must not already exist. The default is a new numbered directory, ./runs/<config name>_train_run_NN.
- To change "lr_gpu_scaling" or "num_warmup_epochs", set them in the config, or pass e.g. `--overrideconfig '{"num_warmup_epochs": 0}'`.

On H100s, 200 epochs takes about 6.5 h on 1 GPU and about 1.7 h on 4. Validation loss bottoms out around epoch 150–200.
