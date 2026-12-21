# Animal Pose Forecasting Library

| **Real trajectories** | **Agent-centric simulation** |
|:---:|:---:|
| ![Trajectories of real flies](images/male_female_real_samples.gif) | ![Simulated trajectories from agent-centric model](images/male_female_simulation_samples.gif) |

> 🚧👷‍♀️ **Under construction** — this library and its documentation are a work in progress. 🏗️🚧

The Animal Pose Forecasting library (APF) contains code for training, simulating from, and evaluating **agent-centric** autoregressive models of **animal behavior** from tracked **pose**. Unlike standard world-frame approaches, agent-centric models input egocentric sensory observations and output egocentric movements, mirroring the biological constraint that animals observe and act on the world from their own reference frame. Social behavior emerges from agents independently sensing and responding to one another. 

This Python and PyTorch-based library is built around the observation that, to train and generate from agent-centric models, the **same data** needs to be available in **many representations**: world-frame, egocentric, sensory, ML-friendly. Translating between these representations requires **composing sequences of operations** or their inverses. Our library makes these operations explicit, manipulable objects that are composable, invertible, and serializable alongside the model. The sequence of operations applied to a chunk of data is itself stored, so the library knows how a given representation was constructed and can invert or serialize it on demand.

![Overview of the APF library. (a) World-frame vs agent-centric frames. (b) Examples of hand-designed, egocentric sensory inpputs. (c) Inputting egocentric sensory information and outputting eogcentric movements parallels the animal’s own sensory-to-motor mapping. (d) APF composes biologically motivated (solid purple) and ML-motivated (outlined) transformations from world-frame keypoints to model inputs and labels, and inverts the chain at rollout to produce the next steps sensory inputs](images/overview.png)

## Model variants

For each variant, the flow diagram (left) shows how data is transformed, and the GIF (right) shows a simulation from that model. Colored circles highlight simulated male flies; non-highlighted flies are real female flies. 

| Operations | Simulation |
|:---:|:---:|
| <img src="images/flow_reference.png" height="640" alt="Flow diagram for ref variant"> | <img src="images/simulation_samples_ref.gif" height="640" alt="Simulation from ref variant"> |
| <img src="images/flow_keypoints.png" height="640" alt="Flow diagram for rawkp variant"> | <img src="images/simulation_samples_rawkp.gif" height="640" alt="Simulation from rawkp variant"> |
| <img src="images/flow_nohandcraft.png" height="640" alt="Flow diagram for bodycentric variant"> | <img src="images/simulation_samples_bodycentric.gif" height="640" alt="Simulation from bodycentric variant"> |
| <img src="images/flow_discreteall.png" height="640" alt="Flow diagram for binall variant"> | <img src="images/simulation_samples_binall.gif" height="640" alt="Simulation from binall variant"> |
| <img src="images/flow_nodiscrete.png" height="640" alt="Flow diagram for nobin variant"> | <img src="images/simulation_samples_nobin.gif" height="640" alt="Simulation from nobin variant"> |
| <img src="images/flow_staticlocal.png" height="640" alt="Flow diagram for predpose variant"> | <img src="images/simulation_samples_predpose.gif" height="640" alt="Simulation from predpose variant"> |
| <img src="images/flow_short.png" height="640" alt="Flow diagram for short variant"> | <img src="images/simulation_samples_short.gif" height="640" alt="Simulation from short variant"> |



## How to run some things

### Using the MABe22 mouse data

The binning, feature-cache and training scripts below work for flies or mice.  A config's `"animal"` entry, `"fly"` (the default) or `"mouse"`, picks the code that reads it and builds its datasets (`flyllm/animals.py`).  A mouse config fills in its defaults from `mousellm/config_mouse_llm_default.json`, so it need only set `"animal": "mouse"` and whatever differs from them.

The mouse data is the MABe22 mouse triplets (https://data.caltech.edu/records/rdsa8-rde65).  The data goes through three stages: the **MABe22 files**, the downloaded keypoint files, in pixels; the **cleaned data**, the files APF reads, made from them; and the **feature cache**, the features computed from the cleaned data for a config, which training reads (below).  To make the cleaned data from the MABe22 files:

```bash
python -m mousellm.convert_mabe22 --indir <MABe22 mouse dir> --outdir <out dir>
```

- MABe22 has four keypoint files: two with videos and two that are pose only.  By default the sequences of the two pose-only files are split at random, by sequence, into `train.npz`, `val.npz` and `test.npz`, 80/10/10.  `--split-files` picks other files to split.  `splits.json` lists the sequences in each split, and records the settings and the version of the code.
- It fills keypoint gaps of up to 5 frames, and starts a new track wherever a mouse jumps or flips.
  - `--remove-outliers` first removes keypoints that glitch away from the body for a few frames, where the gap can then be filled.
  - `--max-wmd-fill-n-frames N` leaves unfilled the gaps that overlap a stretch of more than N frames in which the whole mouse is missing.
  - The docstring has the details.
- Positions are in cm, with one pixel-to-cm factor throughout.
- It estimates each sequence's arena, the box of its walls, and saves it with the data (`mousellm/arena.py`).  The arena's place in the image varies by a few cm between experiments.  It is measured in the videos, and each sequence is matched to one of those arenas by where its keypoints fall, so `--indir` needs the videos as well as the keypoint files.
- The defaults read from and write to `/nrs/branson/AnimalPoseForecasting`.  With outlier removal it takes under 20 min.
- It refuses to run if the code has uncommitted changes, unless `--allow-uncommitted-changes` is given, as training does.

Two scripts in `sandbox/` regroup the cleaned data into MABe22's own splits and labels.  They need cleaned data that has all four files' sequences, so convert with all four named in `--split-files`:

- `sandbox/mouse_mabe22_splits.py` writes `usertrain.npz`, `testtrain.npz`, `test1.npz` and `test2.npz` for each MABe22 challenge round, with the challenge's labels as categories.
- `sandbox/mouse_bad_tracking.py --add` then adds a `BadTracking` category to the round-1 files, and writes `combined.npz`, the user-train and test-train sequences together, for training.  A config can leave the flagged frames out of the loss with `"output_categories": ["BadTracking==0"]`.

The mouse model's pose is body-centric keypoints.  Its sensory inputs are vision and touch of the other two mice and vision of the arena walls (`mousellm/features.py`, `experiments/mouse.py`).  A config's `"mouse_feature_set"` picks which keypoints those are made from, one of `FEATURE_SETS` in `mousellm/config.py`:

- `center_bodyvision` (the default): the body frame's origin is the center keypoint, and vision faces the body heading.
- `neck_headvision`: the origin is the neck, vision faces where the head points, and there is also each keypoint's distance to the nearest wall.

The config's `obs_embedding_types` sets how each sensory input is embedded; one it doesn't name gets a fully connected embedding.  The default mouse config names only vision and touch of the other mice, so to embed wall vision as the other mice's vision is, add `"wall_vision": "conv2d"` there.

### Launching an optimal-binning job

This finds bin edges for a config's discretized outputs as a batch job on a CPU node.  Using any Python environment with AnimalPoseForecasting installed:

```bash
python -m cluster.launch_optimal_binning <config>.json
```

- It defaults to the `local` CPU queue, 16 slots (240 GB) and an 8 h limit.
  - The job computes the features itself and doesn't use the feature cache, so it takes at least as long as a feature-cache build.
  - Use `-n` for more slots, `-q` for another queue and `-W` for another time limit.
  - `--debug-uselessdata` runs on a small subset of the data, which takes about 5 min in the `short` queue.
- Everything goes in `--outdir`: logs, figures and the bin edges.  The default is a new numbered directory, `./runs/<config name>_optimal_binning_run_NN`.  That directory must not already exist.
  - `*_bin_edges.txt` lists each feature's bin edges, one line per feature, to copy into the config's `bin_edges_absolute`.  In the config, the feature indices are strings, e.g. `"0": [...]`.
  - `*_bininfo.npz` also has each feature's transition matrix and log likelihood.
  - `*_histograms.png` shows each feature's histogram with the bin edges drawn over it, and how many samples fall in each bin.  Check it for empty or overloaded end bins.
- As with training (below), the job runs with the same `python` you launch it with.  So that environment must be on a filesystem the compute nodes can see.
- New bin edges change the features, so the next training run needs a new feature cache.



### Launching a feature-cache build job

The feature cache is the features computed from the cleaned data for a config, z-scored and binned, ready for training.  (The code calls it the dataset cache.)  Building it takes over an hour and doesn't need a GPU.  So build it on a CPU node first, and training jobs will just load it.  Using any Python environment with AnimalPoseForecasting installed:

```bash
python -m cluster.launch_build_dataset_cache <config>.json
```

- Its defaults fit the female fly data: the `local` CPU queue, 16 slots (240 GB) and a 6 h limit.
  - The last build took 84 min and peaked at 161 GB of memory.
  - Use `-n` for more slots, `-q` for another queue and `-W` for another time limit.
- The feature cache file goes in the config's `dataset_cache_dir`.  Make sure that's set to a directory you can write to; `/nrs` is a good place.
  - The file is named after the data-related config settings.  If a matching feature cache already exists, the job finishes right away without doing anything.
- Logs go in `--outdir`.  The default is a new numbered directory, `./runs/<config name>_build_dataset_cache_run_NN`.
- As with training, the job runs with the same `python` you launch it with.  So that environment must be on a filesystem the compute nodes can see.
- **When you need a new feature cache:** only when something that affects the features changes.  That means the config entries listed in `DATASET_CONFIG_KEYS` in `flyllm/cache.py`: the cleaned data files, `categories`, binning, and the choice of features (e.g. `use_raw_kp`, `body_centric_kp`, `global_velocity_only`); the cleaned data files themselves (their size or modification time); the code that computes the features (the files listed in `DATASET_SOURCE_FILES` in `flyllm/cache.py`, plus the animal's own, listed in `flyllm/animals.py`); or whether the run uses `--debug-uselessdata`.
  - Changing model or training settings (learning rate, epochs, GPU count, etc.) reuses the existing feature cache.
  - If a training run can't find its feature cache, it builds one itself, but that uses up GPU time.



### Launching a multi-GPU training run job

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



## Credits

Library developed by [Eyrun Eyjolfsdottir](https://github.com/eyrun) and [Kristin Branson](https://github.com/kristinbranson)
