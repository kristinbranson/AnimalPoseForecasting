# evaluation

Evaluates a trained model on held-out test data: how realistic its simulations are, and what its hidden states
encode. It follows the protocol of the paper (Eyjolfsdottir & Branson, arXiv 2607.19548), and given the paper's
settings it reproduces the paper's numbers for the paper's models.

    python -m evaluation.evaluate CONFIG MODEL            # submits every unfinished stage to LSF, then exits
    python -m evaluation.evaluate CONFIG MODEL --status   # what is done, queued, running or failed
    python -m evaluation.evaluate CONFIG MODEL --dry_run  # prints the bsub commands only

Running the first command again resubmits only what hasn't finished and isn't already queued or running, so it also
resumes a run after a failure or a walltime kill. Without LSF on the machine, the LSF commands are sent to the
login node via ssh. Useful options:
- `--gpu_queue gpu_h200`: the queue for every GPU stage.
- `--sim_dir DIR`: reuse existing simulated windows instead of simulating.
- `--max_windows N`: a quick test on N windows.
- `--res STAGE.KEY=VALUE`: LSF resources per stage.
- `--stages STAGE ...`: run only some stages.

## Which data

Each part takes a split name or a file path. `train` and `val` are the config's `intrainfile` and `invalfile`,
`test` is the profile's test file (flies: `test2`).

| option | used by | default |
|---|---|---|
| `--sim_data` | simulate, behaviors, realism, video | `test` |
| `--probe_train_data` | cache_train, probes | `train` |
| `--probe_test_data` | cache_test, probes (each scored separately) | `test` |

A run with other data than the defaults gets its own directory, named after them (e.g.
`..._probes-val-to-test1_v3`). The hidden-state caches are shared by all runs of a model, one per data file. Two
protocols for flies:

    # the paper's model comparison: probes trained on usertrain, scored on test2 (the defaults)
    python -m evaluation.evaluate CONFIG MODEL

    # MABe22: probes trained on testtrain (val) and scored on test1 to choose a model ...
    python -m evaluation.evaluate CONFIG MODEL --probe_train_data val --probe_test_data .../test1_v3.npz \
        --stages cache_train cache_test probes
    # ... then, for the chosen model only, test2's hidden states and its probes scored on them, without retraining
    python -m evaluation.cache_hidden CONFIG MODEL CACHE_DIR --layers 5 --data .../test2_v3.npz --autocast bf16  # as the run's caches
    python -m evaluation.apply_probes RUN_DIR/probes CACHE_DIR/test2_v3 OUT_DIR

## What it measures

| stage | what | output (in OUT_ROOT/\<config\>_\<model\>/) |
|---|---|---|
| `simulate` | open-loop simulation of every agent on the test data, in windows of 512 frames prompted with the model's context length (GPU array job) | `sim/*.npy`, one per window |
| `cache_train`, `cache_test` | the hidden state of the probe layer at every frame of the training and test data (causal mask, as in training) | CACHE_ROOT/\<config\>_\<model\>/\<data\>/ |
| `probes` | a linear probe per labeled category, trained on the training data's hidden states and scored on the test data's: MCC, F1, balanced accuracy, AP | `probes/` |
| `behaviors` | the animal's behavior detectors on every window, on the real and the simulated side (flies: JAABA chase, wing extension, courtship, and walking) | `behaviors/behavior_scores.npz` |
| `realism` | per-feature distributions of real vs simulated data (Wasserstein distance / support, KL), and the accuracy of an MLP telling real from simulated frames, on the first 64 simulated frames and on all of them | `realism/` |
| `video` | sample windows rendered from `sim/` | `video/simulation_samples.mp4` |
| `summary` | the headline numbers | `results.json`, `results.md` |

Model comparisons use only the agent-frames that every compared model simulated. `--shared_frames` is that mask,
and the summary reports how much of it this model covers.

## Files

| file | what |
|---|---|
| `evaluate.py` | the driver: run directory, stages, LSF submission, summary |
| `windows.py` | which windows are simulated, window files, checks that simulations match the test track |
| `loading.py` | the model, its config, and data prepared with the model's normalization and binning (used by `simulate` and `cache_hidden.py`) |
| `cache_hidden.py` | hidden states at the last position of every context window, for chosen layers, on several GPUs; resumable; also runs on its own |
| `cache_store.py` | the files of a hidden-state cache, and reading them (`load_cache` for notebooks) |
| `train_probes.py` | linear probes on cached hidden states, trained on one cache and scored on one or more others |
| `apply_probes.py` | already trained probes scored on another cache, e.g. the test set once a model is chosen on the validation set |
| `realism.py` | feature distributions and the real-vs-simulated discriminator |
| `lsf.py`, `utils.py` | LSF helpers; JSON and npz files written atomically |
| `animals/` | one profile per animal: everything animal-specific (see `animals/__init__.py`) |
| `animals/fly.py` | flies: MABe22 test2 split, the paper's 11 probe categories, 29 pose and velocity features, JAABA behaviors, video |
| `animals/fly_jaaba.py`, `animals/fly_video.py` | JAABA and walking scoring of windows (as `notebooks/jaaba_sim.py`), sample video |

## Adding an animal

Write `animals/<animal>.py` with what `animals/__init__.py` lists, and add it to `animals.PROFILES`. The stages
are the same for every animal. `behaviors` and `video` run only if the profile has them. The configs, datasets
and models come from the package the profile names (`PACKAGE`, e.g. `flyllm`). That package needs to provide
`config.read_config` (or `animals.read_config`) and `prepare.init_datasets`.
