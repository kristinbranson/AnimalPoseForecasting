# evaluation

Evaluates a trained model on held-out test data: how realistic its simulations are, and what its hidden states
encode. It follows the protocol of the paper (Eyjolfsdottir & Branson, arXiv 2607.19548), and given the paper's
settings it reproduces the paper's numbers for the paper's models.

    python -m evaluation.scripts.evaluate CONFIG MODEL            # submits every unfinished stage to LSF, then exits
    python -m evaluation.scripts.evaluate CONFIG MODEL --status   # what is done, queued, running or failed
    python -m evaluation.scripts.evaluate CONFIG MODEL --dry_run  # prints the bsub commands only

Running the first command again resubmits only what hasn't finished and isn't already queued or running, so it also
resumes a run after a failure or a walltime kill. Each submit's output, including any error, is saved in the run's `logs/submit_<time>.log`,
and the submitted job IDs in `logs/jobs.json`; stages wait for the job IDs (not names) of the stages they need, and
`--status` shows why a queued job is pending. Started outside an LSF job (e.g. on a login node), each of these
commands reruns itself in a small interactive LSF job (output shown in the terminal), which checks the run and submits
its stages, so nothing runs on the login node (`--submit_queue` sets that job's queue). Without LSF on the machine,
that bsub is sent to the login node via ssh (evaluation/utils/lsf.py). Useful options:
- `--local`: run every unfinished stage on this machine instead, one after the other (with `--status`: what is done).
- `--sim_dir DIR`: reuse existing simulated windows instead of simulating.
- `--max_windows N`: a quick test on N windows.
- `--stages STAGE ...`: run only some stages.
- `--out_root`, `--cache_root`: where the results and the hidden-state caches go.
- LSF: `--gpu_queue gpu_h200` (the queue for every GPU stage), `--cpu_queue`, and `--res STAGE.KEY=VALUE`
  (resources per stage, e.g. `simulate.n_jobs=32`: the simulation is an array of jobs, each simulating every n-th
  window).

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
    python -m evaluation.scripts.evaluate CONFIG MODEL

    # MABe22: probes trained on testtrain (val) and scored on test1 to choose a model ...
    python -m evaluation.scripts.evaluate CONFIG MODEL --probe_train_data val --probe_test_data .../test1_v3.npz \
        --stages cache_train cache_test probes
    # ... then, for the chosen model only, test2's hidden states and its probes scored on them, without retraining
    python -m evaluation.scripts.run_cache_hidden CONFIG MODEL CACHE_DIR --layers 5 --data .../test2_v3.npz \
        --autocast bf16  # as the run's caches
    python -m evaluation.scripts.apply_probes RUN_DIR/probes CACHE_DIR/test2_v3 OUT_DIR

## What it measures

| stage | what | output (in OUT_ROOT/\<config\>_\<model\>/) |
|---|---|---|
| `simulate` | open-loop simulation of every agent on the test data, in windows of 512 frames prompted with the model's context length (on LSF, a GPU array job) | `sim/*.npy`, one per window |
| `cache_train`, `cache_test` | the hidden state of the probe layer at every frame of the training and test data (causal mask, as in training) | CACHE_ROOT/\<config\>_\<model\>/\<data\>/ |
| `probes` | a linear probe per labeled category, trained on the training data's hidden states and scored on the test data's: MCC, F1, balanced accuracy, AP | `probes/` |
| `behaviors` | the animal's behavior detectors on every window, on the real and the simulated side (flies: JAABA chase, wing extension, courtship, and walking) | `behaviors/behavior_scores.npz` |
| `realism` | per-feature distributions of real vs simulated data (Wasserstein distance / support, KL), and the accuracy of an MLP telling real from simulated frames, on the first 64 simulated frames and on all of them | `realism/` |
| `video` | sample windows rendered from `sim/` | `video/simulation_samples.mp4` |
| `summary` | the headline numbers | `results.json`, `results.md` |

Model comparisons use only the agent-frames that every compared model simulated. `--shared_frames` is that mask,
and the summary reports how much of it this model covers.

## Files

The modules in evaluation/ hold the code and know nothing about where it runs; evaluation/scripts/ holds the
command-line entry points, which parse arguments and call them.

| file | what |
|---|---|
| `stages.py` | the evaluation: run directory, settings, the stages, running them one after the other, summary |
| `cache_hidden.py` | hidden states at the last position of every context window, for chosen layers, on several GPUs, resumable; the cache files and reading them (`load_cache` for notebooks) |
| `probes.py` | linear probes on cached hidden states: trained on one cache and scored on others, or already trained probes scored on another cache |
| `realism.py` | feature distributions and the real-vs-simulated discriminator |
| `jaaba_detect.py` | JAABA classifiers run on the real and simulated side of each window |
| `video.py` | sample video of simulated windows |
| `utils/simulation_windows.py` | which windows are simulated, window files, checks that simulations match the test track, a window's segment for the behavior detectors |
| `utils/loading.py` | the model, its config, and data prepared with the model's normalization and binning |
| `utils/lsf.py` | running the stages as LSF jobs |
| `utils/utils.py` | JSON and npz files written atomically, the CPUs a process may use |
| `animals/fly.py` | everything fly-specific: MABe22 test2 split, the probe category groups and the paper's 11 categories, 29 pose and velocity features, JAABA classifiers, walking (with `flyllm/heuristic_behaviors.py`), the video's windows |
| `scripts/evaluate.py` | submits the evaluation to LSF, or runs it here (`--local`); also runs one stage of a run |
| `scripts/run_cache_hidden.py` | caches hidden states on its own |
| `scripts/train_probes.py` | trains probes on one cache and scores them on others |
| `scripts/apply_probes.py` | scores trained probes on another cache, e.g. the test set once a model is chosen on the validation set |

## Adding an animal

For now the only profile is `animals/fly.py`, which `stages.py` uses (`PROFILE`). A profile provides:

| name | what |
|---|---|
| `SETTINGS` | overrides of `stages.SETTINGS`, e.g. the test split and the probe categories |
| `DEFAULT_SHARED_FRAMES` | default `--shared_frames` (a mask of the agent-frames every compared model simulated), or `''` |
| `REFERENCE_SIM_DIR` | a reference model's simulated windows to compare the window list with, or `None` |
| `test_data_path(config, settings)` | the test data file (the `test` split) |
| `load_test_track(config, path)` | a dict with at least `track`, the (n_agents, n_frames, d, n_keypoints) array the windows index into |
| `features(test, windows, contextl)` | feature names, real and simulated features ({type: (n_agents, n_frames, n_features)}), and `sim_frame` |
| `LOG_FEATURES` | the feature types compared in symlog space (e.g. velocities) |
| `BEHAVIORS`, `BEHAVIOR_CONTEXT_FRAMES`, `score_behavior(...)` | optional: the behaviors detected on each window, the real frames they need before it, and the detector |
| `make_video(track, sim_dir, out_path, n_workers)` | optional: the sample video |

Configs are read with `flyllm.config.read_config` and datasets built with `flyllm.prepare.init_datasets`
(`utils/loading.py`).
