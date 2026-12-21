"""Fits group embeddings of the animals of a MABe22 dataset (fit), and scores embeddings with the challenge's linear
probes (score).

An embedding gives each frame a fixed number of values (the dataset's embedding_dims, 256 for flies) for the whole group
of animals in the frame's clip (up to the dataset's n_slots animals, 11 for flies). Here it is a linear function of the
hidden states of an agent-centric forecasting model (evaluation/cache_hidden.py): S dims computed from the animals'
group mean, then a block of m dims per animal slot computed from each animal's deviation from that mean. fit chooses
the linear projections that make the embedding; score measures how well the challenge's probes read the challenge's
tasks from an embedding. The write-up, whose terms this code uses, is coordinate_search.md in this directory (Terms,
Method, Code).

Usage
-----
From the repository's root:
    python -m evaluation.scripts.mabe22.group_embedding fit --config RUN_FILE [--hidden_states HIDDEN_STATES]
        [--fit_dir FIT_DIR] [--window_half 150] [--clip_series_step 100] [--layer 5]
        [--banks win15_clipmean win1_seqbumps150_clipmean] [--dims_per_animal 16] [--weightings 1,0,0,0 ...]
        [--lambdas 0 0.25] [--group_weights 0.5] [--clip_series_paddings within_clip zero_padded]
        [--label_ridge 0.1] [--rounds 5] [--max_iter 200] [--recompute_stats] [--device cuda]
    python -m evaluation.scripts.mabe22.group_embedding score [--config RUN_FILE]
        (--embedding FILE | --mapping MAPPING_DIR [MAPPING_DIR ...]) [--save_embedding FILE] [--embed_only]
        [--out_dir DIR] [--keep_as NAME] [--test_sets test1 ...] [--seed_sets 42,43,44 ...]
        [--hidden_states HIDDEN_STATES] [--maps_file maps.npz] [--no_augmentation] [--sklearn] [--device cuda]
For example, this refits the fly model's best setting of the coordinate search, whose hyperparameters its run config
holds:
    python -m evaluation.scripts.mabe22.group_embedding fit
        --config evaluation/scripts/mabe22/configs/run_fly_small_all_epoch500.json --fit_dir FIT_DIR

fit fits one mapping per setting of the grid of hyperparameter values given, each in its own directory in FIT_DIR, and
scores each on Test 1 in memory, into MAPPING_DIR/eval_test1 (as score --mapping does by default). score scores a
fitted mapping on other test sets or with other options, or an embedding already computed.

Each option's value comes from, in increasing precedence: the option's default, the run config (--config), and the
command line (parse_command_line). fit needs --config, and --hidden_states and --fit_dir from the run config or the
command line. score --embedding needs --config. score --mapping takes
the dataset from --config when it is given; without --config, from the mappings' summary.json, where fit records it
('dataset'), and a summary.json without a recorded dataset then makes score stop with a usage error.

Configs
-------
Two kinds of JSON file, in configs/ in this directory, give the values that depend on the dataset and on the model:
  dataset config   a dataset's facts (load_dataset), e.g. configs/dataset_mabe22_fly.json. Its keys:
                     description             free text, not read
                     data_dir                the directory of the data files (testtrain.npz, test1.npz, test2.npz,
                                             usertrain.npz) and of the challenge's files named below
                     sequence_id_key         the data files' key for the challenge's sequence id of each clip
                     n_slots                 the number of animal slots of the data files
                     clip_length             frames per clip
                     embedding_dims          the challenge's embedding size
                     released_labels_file    the labels released with UserTrain (a pickled dict with 'vocabulary',
                                             the labels' names, and each clip's 'annotations')
                     released_label_slots    the released labels that refer to one animal, each with the slot of
                                             that animal ({label: slot})
                     labels_file, splits_file, tasks_file
                                             the challenge's labels of every task, its splits of the clips, and the
                                             evaluator's task list and seeds (null: every task of labels_file, with
                                             the seeds DEFAULT_SEEDS)
                     category_columns        the tasks of each category column of the score tables ({column: [task]},
                                             each task by its unique name: for flies 'control#2' is the second
                                             'control' task, a line category; unique_names)
                     excluded_from_averages  the tasks left out of every column average; their per-task scores are
                                             still computed and saved (for flies male71G01_femaleBDP, which has 1
                                             positive frame among SubmissionTrain's 666,725 labeled frames, so that
                                             its probe trains on a single positive example and its F1 is near 0 for
                                             any embedding)
                     presence_task           the per-animal task labeled on exactly the frames where its slot has an
                                             animal, so that every per-animal label lies within it (null: none),
                                             which the augmented per-animal probes need (for flies 'female')
                     per_animal_task_pattern the regular expression of per-animal task names, with the groups
                                             (behavior, slot) (null: no per-animal tasks)
                   A relative file path is relative to data_dir. The filter banks and the targets' timescales are not
                   dataset facts: the banks are defined by their names (Terms), and the timescales are fit's options
                   --window_half and --clip_series_step.
  run config       one model's embedding work (load_run_config), e.g. configs/run_fly_small_all_epoch500.json. Its keys:
                   'description' (free text, not read); 'dataset', the dataset config's path, relative to the run
                   config's directory; 'results_dir', the model's results directory (absolute); 'hidden_states', the
                   HIDDEN_STATES directory, relative to results_dir unless absolute, which is fit's --hidden_states
                   (score --mapping reads the directory that each mapping's summary.json records, unless --hidden_states
                   is given on its command line); and any value of an option of fit or score, by the option's name
                   (e.g. "lambdas": [0.5], "window_half": 150), except config, embedding and mapping. A value of an
                   option of the other subcommand is not used.

HIDDEN_STATES is a directory with one hidden-state cache per data file (testtrain/, test1/, test2/, usertrain/), each in
evaluation/cache_hidden.py's layout (rows.npz with the animal slot ('agent') and frame of each row, one layer_XX.npy
per layer) and holding every tracked (animal, frame): the frames with a full context window and each session's first
frames (evaluation/cache_hidden.py --include_short_context).

Terms
-----
The values named below are the dataset config's (Configs, above) and fit's options; the fly dataset's and the fly
fits' are given as examples.
clip             clip_length frames (4500 for flies) of one group of up to n_slots animals, in animal slots
                 0 .. n_slots - 1 (fly slots 0-10); the challenge names each clip by its sequence id. The data files
                 testtrain (SubmissionTrain), test1 (Test 1), test2 (Test 2) and usertrain (UserTrain) hold their
                 clips one after another.
component        an animal's hidden state is the group mean (the mean over the animals present at the frame) plus the
                 animal's deviation from it. The group-mean component is called 'population' in the code and in the
                 saved files, and the deviation component 'deviation'.
series           a component's values at each frame of one clip: for the group mean, the group mean minus its overall
                 mean (one series per clip); for the deviations, one animal's deviation (one series per slot whose
                 animal has a cached state at some frame of the clip).
filtered inputs  x(t): a series s passed through a bank of B temporal filters f_b, x_b(t) = sum_u f_b(u) s(t + u),
                 D = B x d_hidden numbers per frame (filtered_inputs), d_hidden being the size of a hidden state (256
                 for the fly model). A bank's name defines it (parse_bank_name, filter_bank):
                 win<W>[_seqbumps<R>][_clipmean], with
                   win<W>            the W single frames u = -(W - 1)/2 .. (W - 1)/2, one filter each (W odd)
                   _seqbumps<R>      then BUMPS_PER_SIDE = 6 raised-cosine bumps on each side of frame t, evenly
                                     spaced in log(1 + |u|) and tiling 1 .. R frames (fine near t, coarse far away),
                                     each summing to 1
                   _clipmean         then one more filter (CLIP_MEAN_SUFFIX): the series' mean over the clip (the same
                                     value at every frame of the clip), so that D = (B + 1) x d_hidden
                 The fly banks are win1 (the current frame only, B = 1), win15 (15 single frames, u = -7 .. 7: full
                 resolution, +-7 frames), win1_seqbumps150 (frame t, then 6 bumps on each side tiling 1 .. 150
                 frames, B = 13), and each of them with _clipmean. A filter reaching beyond the clip's ends sees zeros
                 there (the series are centered: zero is the mean), as the embedding does at every frame of a clip.
projection       the linear map from a component's filtered inputs to its embedding dims: W_s (D x S) for the group
                 mean, and W_f (D x m) for each animal's deviation, the same for every animal; its columns are the
                 projection vectors. maps.npz saves them as 'population_directions' and 'deviation_directions'.
layout           S group-mean dims, then one block of m dims (--dims_per_animal) per animal slot 0 .. n_slots - 2, with
                 S + (n_slots - 1) m = embedding_dims (n_shared_dims); for flies, slots 0-9 and S + 10 m = 256. The
                 last slot's block is left out: the deviations sum to zero over the animals present, so it is minus
                 the sum of the others. With m = 0, the embedding is the S = embedding_dims group-mean dims alone.
target           what a linear decoder recovers from the embedding at frame t, one of TARGETS, with its letter in the
                 reconstruction weights rec F-W-S-M (TARGET_LETTERS):
                   frame (F)        same frame: each series at t; t = every frame of the clip
                   window (W)       nearby frames: each series at every t + tau, |tau| <= window_half
                                    (--window_half; 150 for the fly fits), one decoder per offset; t = the frames at
                                    least window_half frames from both ends of the clip
                   clip_series (S)  distant frames: each series at t + tau for tau = +-clip_series_step,
                                    +-2 clip_series_step, .. up to the largest that fits in the clip
                                    (--clip_series_step; for the fly fits 100, and tau = +-100, +-200, .., +-4400), one
                                    decoder per offset; t = the frames with t + tau inside the clip
                   clip_mean (M)    clip average: the clip's mean of the group-mean series; t = every frame of the
                                    clip. The deviation component has no clip_mean target.
fraction kept    the fraction of a target's variance that its best linear decoder recovers from the embedding.
kept directions  V: the input directions of a component along which its SubmissionTrain/Test inputs vary
                 (drop_nonvarying_directions); the fit works in them.
setting          one combination of hyperparameter values (bank, dims per animal, lambda, reconstruction weights,
                 group weight, clip_series padding), fit once into the directory that setting_name names.
mapping          a fitted setting's maps.npz: the overall group mean and the projections W_s and W_f, which give the
                 embedding of any frame.
score version    one combination of a probe alpha, a vote over the evaluator seeds, a way to combine the per-animal
                 tasks' slots and a kind of per-animal probes; each has a suffix of summary.json's keys (Scoring,
                 below).

Steps and their entry functions
-------------------------------
The steps are numbered as in the write-up (step 1 computes the hidden states, evaluation/cache_hidden.py). Before
them, parse_command_line reads the run config and the dataset config (load_run_config, load_dataset).
  2. Load the hidden states and fill missing frames: load_hidden_states, load_data_file_hidden_states.
  3. Make the filtered inputs: clip_group_mean_and_deviations, overall_group_mean, bank_inputs, filtered_inputs.
  4. Compute the statistics of the loss: compute_stats (reconstruction_moments, label_moments), which
     bank_statistics saves as FIT_DIR/stats_<bank>.npz and .json.
  5. Optimize one setting's projections: drop_nonvarying_directions, then fit_setting (closed_form, exact_problem,
     refine, principal_axes).
  6. Save the mapping: fit_and_evaluate_setting writes FIT_DIR/<setting_name>/maps.npz and summary.json.
  7. Embed every frame: embed and assemble (mapping_embedding for a saved mapping).
  8. Score the embedding: evaluate.
The fit subcommand (run_fit) runs steps 2-7 for each setting, then step 8 on Test 1. The score subcommand (run_score)
runs step 8, after steps 2, 3 and 7 for --mapping.

Math
----
Symbols: s(t) is a series at frame t and x(t) its filtered inputs; lambda is the weight of the label terms
(--lambdas); omega_k is the weight of target k (--weightings, normalized to sum 1); omega_s is the group weight, the
group-mean component's weight in the frame, window and clip_series targets (--group_weights), the deviation
component's weight there being 1 - omega_s.

The fit minimizes, over the projections W_s and W_f, the loss (exact_problem)
    loss = (1 - lambda) sum_k omega_k (1 - kept_k) + lambda / J sum_j (1 - R^2_j),
with J the number of labels released with UserTrain (3 for flies).
kept_k is target k's fraction kept: in the frame, window and clip_series targets, omega_s times the group-mean
component's fraction of its own variance kept plus 1 - omega_s times the deviation component's; in clip_mean, the
group-mean component's. A component's fraction is over its series and the target's source frames, on
SubmissionTrain, Test 1 and Test 2. With a component's projection W, a target's best decoder recovers
    tr((W^T Sigma W)^-1 W^T M W)
of the target's variance V, with Sigma the covariance of the inputs over the target's source frames, and M the sum
of A A^T over the moments A of the inputs with the target: one A for frame and clip_mean, one per offset
|tau| <= window_half for window. Each clip_series offset is a target of its own, with its own Sigma, A and V.
reconstruction_moments defines these statistics. Each such target is an exact least-squares problem over its own
(source, target) pairs with its own input covariance, so no fraction kept exceeds 1. clip_series' fraction is the
mean over its offsets of each offset's fraction, in one of two versions (--clip_series_paddings):
    within_clip  each offset uses only the frame pairs with both t and t + tau inside the clip, with the input
                 covariance of its own source frames
    zero_padded  the series are taken as zero beyond the clip: each offset uses every source frame t of the clip
                 (target 0 when t + tau is outside it) and every target frame (missed when its source frame is outside
                 the clip), so each offset's input covariance is every frame's and its target variance is the whole
                 clip's
R^2_j is the ridge R^2 of a linear head for label j, one of the labels released with UserTrain (the names in the
released labels file's vocabulary; for flies control, pC1dpublished1_newstim_offvson and perframe_aggression), with
balanced classes: c_j^T W_j (W_j^T (Sigma_j + rho_j I) W_j)^-1 W_j^T c_j, with Sigma_j and c_j the class-weighted
covariance of the head's features and their covariance with the +-1 label over the label's usable UserTrain frames
(label_moments), and rho_j = --label_ridge x the mean eigenvalue of Sigma_j. A label of released_label_slots refers to
the animal in its slot: its features are the group mean's filtered inputs followed by those of that animal's
deviation, and W_j = blockdiag(W_s, W_f) (for flies, perframe_aggression and the slot-0 fly). Any other label's
features are the group mean's filtered inputs, and W_j = W_s.

The loss depends on the data only through these statistics. fit_setting restricts each component's inputs to its kept
directions, the eigenvectors of its SubmissionTrain/Test Sigma with eigenvalues above INPUT_FLOOR x the largest
(consecutive frames' states are nearly identical, so Sigma has directions of almost no variance, in which the
fraction kept is numerically meaningless). It starts from a closed-form solution on UserTrain's statistics alone
(closed_form: one eigenproblem per component, every target whitened by UserTrain's same-frame Sigma), refines it
with L-BFGS on the exact loss (refine), and rotates each component's projection vectors to the principal axes of the
projected SubmissionTrain/Test inputs (principal_axes). summary.json flags any fraction kept or R^2 above 1
('valid').

Output in FIT_DIR
-----------------
    stats_<bank>.npz, stats_<bank>.json    the statistics (computed once per bank, reused unless --recompute_stats;
                                           saved statistics that do not fit this run are refused
                                           (saved_stats_problem): of another STATS_FORMAT_VERSION, of another
                                           --layer, of clip_series offsets other than those of the clip length and
                                           --clip_series_step, or, when their .json records them, of another
                                           clip_series step, clip length, --window_half or bank definition. Setting
                                           names include neither the layer, the dataset nor the timescales, so use
                                           one FIT_DIR per layer, dataset and timescales).
                                           The clip_series block covariances make the file large (about 8 GB for a
                                           bank of 3300 inputs)
    shared<S>_perfly<m>_lambda<lambda>_<bank>_rec<frame>-<window>-<clip_series>-<clip_mean>[_group<omega_s>]
        [_zeropadded]/ (setting_name; perfly<m> holds the dims per animal for every dataset; _group<omega_s> only
        for a group weight other than 0.5; _zeropadded for the zero-padded clip_series with a nonzero clip_series
        weight):
        summary.json      the setting, its layout (for score), the dataset config's values (for score --mapping),
                          and the exact loss and its terms at the closed-form start and after refinement
        maps.npz          the mapping: the overall group mean ('population_mean') and the projections W_s
                          ('population_directions', D x S) and W_f ('deviation_directions', D x m)
        eval_test1/       evaluate's results for the embedding on Test 1 (computed in memory)

Scoring (score)
---------------
The input is one of:
  --embedding FILE   an embedding already computed, in the challenge's submission format ({'embeddings': (n_frames,
                     D) float32, 'frame_number_map': {sequence id: (start, end)}}). The scores go to --out_dir.
  --mapping DIR      a mapping fitted by fit: its directory, with its projections (maps.npz) and summary.json
                     (hyperparameters, layer, input filter bank, hidden-states directory, and the dataset config's
                     values when fit recorded them). The embedding is computed from the projections and the hidden
                     states (mapping_embedding), then scored, into --out_dir (default DIR/eval_<test sets>). Several
                     directories may be given; their hidden states are then loaded once, and without --config they must
                     record the same dataset.
With --mapping, --save_embedding FILE also saves the computed embedding in the submission format, and --embed_only
saves it without scoring.

An existing --out_dir is first renamed --keep_as (default <out_dir>_previous, next to it), and the largest
difference between its alpha = 1 scores and the new ones is printed. With --seed_sets, the embedding is scored once
per triple of evaluator seeds, into <out_dir>_seeds<a>-<b>-<c>; such an evaluation already there is kept.

The official score, the MABe22 evaluator's (github.com/damaggu/MABe2022, round1/training/train_and_eval.py,
trainer.py, dataloader.py, round1_evaluator.py) at its reported alpha = 1:
  - for each seed in the task file's seeds (42, 43, 44): hold out 10% of the Evaluator-train (SubmissionTrain)
    clips with sklearn's train_test_split(sequence ids, test_size=0.1, random_state=seed), and train one probe per
    task on the labeled frames of the remaining 90%: RidgeClassifier(class_weight='balanced', alpha=1) for
    'Discrete' tasks, Ridge(alpha=1) otherwise, on the raw embeddings;
  - predict every labeled frame of the test clips with the three probes and combine them as the evaluator does:
    for classification, positive if the mean of the three 0/1 predictions is > 0 (any probe says positive); for
    regression, the mean;
  - score with frame-pooled binary F1 or mean squared error.
The evaluator's 'Public Score' is Test 1 (publicTest); its 'Private Score' is Test 1 and Test 2 pooled. This script
also scores Test 2 (privateTest) alone. The evaluator never uses the held-out 10% for any reported score.

The base score versions (BASE_SCORE_VERSIONS; ours, besides the official one) cross two choices:
  - alpha: 1 (the evaluator's), or chosen on the held-out 10%: for each seed, probes for every alpha of the grid are
    fit on the 90% and scored on the held-out 10%; the held-out counts are summed over the seeds, and each task takes
    the alpha with the best held-out F1 (or MSE); alpha = 1 if the held-out frames have no labels or no positives;
    ties go to alpha = 1, then to the evaluator's other alphas (closest to 1 first), then to the relative ones
    (smallest first). The grid: the evaluator's {0.1, 0.5, 1, 2, 5}, and c times the mean eigenvalue of the probe's
    weighted, centered Gram matrix for c in {1e-4, 1e-3, 1e-2, 0.1, 1}. The ridge data term is a sum over the
    training rows, so the Gram eigenvalues grow with their number, and the evaluator's alphas are too small next to
    them to regularize much; the relative alphas are in the eigenvalues' units, whatever the number of rows or the
    embedding's scale;
  - vote over the 3 seeds' probes for a discrete task: 'any' (the evaluator's: positive if any seed says so) or
    'majority' (positive if at least 2 of 3 say so); regression always takes the mean.
Suffixes: '' (alpha 1, any = the official score), '_majority' (alpha 1, majority), '_tuned_or' (chosen alpha,
any), '_tuned' (chosen alpha, majority).

Per-animal tasks (the tasks whose names match the dataset config's per_animal_task_pattern, for flies
'<behavior>_singletask_fly_<k>'; one probe per animal slot) are combined per behavior in two ways, for each base score
version:
  - slot mean: the mean of the slots' scores, as the evaluator's average_singlefly_tasks does. Every slot counts the
    same however few labeled frames it has, and a slot whose test frames have no positives scores F1 = 0 for any
    embedding;
  - pooled: the slots' labeled test frames pooled before scoring (true positives, false positives and false
    negatives summed over slots, then F1; for regression, squared errors summed over slots, then divided by the
    number of labeled frames). Each slot is still predicted by its own probe.
So eight score versions: each base suffix as is (slot mean; '' = the challenge's score) and with '_pooled'. A dataset
without per-animal tasks has the four base score versions only.

Augmented per-animal probes (ours; when the embedding's animal permutation is known, see evaluate's permute, and the
dataset config has a presence_task): animal slot numbers are arbitrary, so slot k's probe for a per-animal task can
learn from every slot's labels of that task. For each seed, slot k's probe trains on every slot j's labeled training
frames where slot k also has an animal (the presence task's labels mark where a slot has an animal; for flies, the
'female' labels), each frame's input with its animals rearranged so that the labeled animal sits in slot k:
  - swap-augmented (suffix '_swapaug'): each labeled frame once, with animals j and k exchanged (j = k: as is); the
    other animals stay in their slots;
  - permutation-augmented (suffix '_permaug'): each labeled frame PERMUTATION_COPIES times, each time with animal j in
    slot k and the other animals present shuffled at random among the other slots that have an animal (slots without
    an animal stay empty). One random arrangement per (labeled slot, copy, set of slots with an animal), so the frames
    sharing those share an arrangement; seeded by the seed and the task, so reproducible.
Each probe still predicts only its own slot's test frames; alphas are chosen on the held-out 10% of its own slot as
above. All eight score versions are computed again with each kind of augmented probes for the per-animal tasks (the
other tasks' probes are the standard ones), with the suffix appended, e.g. '_tuned_pooled_swapaug',
'_tuned_pooled_permaug'.

All probes are solved directly (ridge_fit: the same weighted least squares as sklearn's, in float64, with torch on
the GPU if there is one), every alpha from one Gram matrix per task and seed; the official score takes their
alpha = 1 probes. With --sklearn the official score's probes are instead fit with sklearn, the exact replica of the
evaluator (slower; sklearn solves these ill-conditioned systems in float32, so a few tasks differ on a fraction of a
percent of frames), and the agreement is recorded (summary.json 'alpha1_agreement_with_sklearn').
evaluate() takes the embedding array directly (fit calls it after fitting each mapping).

--test_sets restricts the predicted and scored test sets (development runs: test1 only, keeping Test 2 unseen).

Output in the evaluation directory (--out_dir):
    per_task.csv     one row per task (per-animal tasks combined per behavior): the chosen test sets' scores, one
                     column per test set and score version ('<test set><suffix>', suffixes as above)
    summary.json     the per-task scores and the column averages (the dataset config's category_columns and
                     Avg. F1) of each score version ('per_task<suffix>', 'columns<suffix>'; the averages leave out the
                     dataset config's excluded_from_averages tasks, which the official evaluator includes), the alpha
                     grid ('alphas', 'relative_alphas'), the chosen alphas ('chosen_alpha', and
                     'chosen_alpha_<augmentation>' for the augmented per-animal probes; relative ones as
                     'c x mean Gram eigenvalue'), the augmentations computed ('augmentations'), and the alpha = 1
                     agreement with sklearn (with --sklearn)
and the column tables are printed (Markdown).
"""
import os
import sys

# Set up before numpy and torch are imported: this repository on the path when the script is run by its file name,
# and, in an LSF job, numpy's and torch's thread counts limited to the job's slots (they read them when imported)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from evaluation.utils import lsf  # noqa: E402

lsf.limit_threads_to_lsf_slots()

import argparse  # noqa: E402
import functools  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.exceptions import UndefinedMetricWarning  # noqa: E402
from sklearn.linear_model import Ridge, RidgeClassifier  # noqa: E402
from sklearn.metrics import f1_score, mean_squared_error  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------
# Configs: the dataset config (a dataset's facts) and the run config (one model's embedding work)
# ---------------------------------------------------------------------------------------------------------------------

# the keys that a dataset config must have (module docstring, Configs); it may also have 'description' (free text, not
# read)
DATASET_KEYS = ['data_dir', 'sequence_id_key', 'n_slots', 'clip_length', 'embedding_dims', 'released_labels_file',
                'released_label_slots', 'labels_file', 'splits_file', 'tasks_file', 'category_columns',
                'excluded_from_averages', 'presence_task', 'per_animal_task_pattern']
# the dataset config's keys that hold a file's path, relative to data_dir unless absolute; tasks_file may be null
DATASET_FILE_KEYS = ['released_labels_file', 'labels_file', 'splits_file', 'tasks_file']
# the keys of a run config besides its option values: free text (not read), the dataset config's path, and the model's
# results directory (module docstring, Configs); the last two are required
RUN_CONFIG_KEYS = ['description', 'dataset', 'results_dir']
REQUIRED_RUN_CONFIG_KEYS = ['dataset', 'results_dir']
# the options that a run config cannot set, as they name one command's inputs: --config itself, and score's --embedding
# and --mapping, one of which argparse requires on the command line
COMMAND_LINE_ONLY_OPTIONS = ['config', 'embedding', 'mapping']


def load_dataset(path):
    """
    dataset = load_dataset(path)
    Reads a dataset config (module docstring, Configs) and builds its dataset record (dataset_record): the config's
    values, with data_dir and the file paths absolute, and the values derived from them. A relative data_dir is
    relative to the config's directory, and a relative file path is relative to data_dir. Raises ValueError, naming the
    file, if the config lacks a key of DATASET_KEYS or has a key that is not one of them (dataset_record).
    Inputs:
    path: the dataset config's path; str
    Outputs:
    dataset: the dataset record; dict with
      'config_file': the dataset config's absolute path; str
      'data_dir', 'sequence_id_key', 'n_slots', 'clip_length', 'embedding_dims', 'released_labels_file',
        'released_label_slots', 'labels_file', 'splits_file', 'tasks_file', 'category_columns',
        'excluded_from_averages', 'presence_task', 'per_animal_task_pattern' (DATASET_KEYS): the config's values
        (module docstring, Configs), with data_dir and the file paths absolute, and None for the config's nulls
      'n_blocks': the number of per-animal blocks of the embedding's layout, n_slots - 1 (the last slot's block is
        minus the sum of the others); int
      'compiled_per_animal_task_pattern': per_animal_task_pattern compiled (re.compile); None when that is None
    """
    with open(path) as f:
        values = json.load(f)
    values.pop('description', None)  # free text, not read
    # Make data_dir absolute, relative to the config's directory if it is relative (os.path.join keeps an absolute path)
    config_file = os.path.abspath(path)
    if 'data_dir' in values:
        values['data_dir'] = os.path.join(os.path.dirname(config_file), values['data_dir'])
    return dataset_record({**values, 'config_file': config_file}, config_file)


def dataset_record(values, source):
    """
    dataset = dataset_record(values, source)
    Builds a dataset record (load_dataset lists its keys) from a dataset config's values: checks their keys, makes the
    file paths absolute (a relative path is relative to data_dir; an absolute one is kept), and adds the values
    derived from them. load_dataset calls it on a dataset config's values, and score --mapping on the values that a
    mapping's summary.json records (dataset_config_values, recorded_dataset). Raises ValueError, naming source and the
    keys, if a key of DATASET_KEYS is missing or a key is none of DATASET_KEYS and 'config_file'.
    Inputs:
    values: the dataset config's values, without 'description', with 'config_file' (the dataset config's absolute
      path) and an absolute data_dir; dict
    source: the file the values come from, named in error messages; str
    Outputs:
    dataset: the dataset record (load_dataset); dict
    """
    # Check the keys: every key of DATASET_KEYS, and no other key than those and 'config_file'
    missing = [key for key in DATASET_KEYS if key not in values]
    unknown = [key for key in values if key not in DATASET_KEYS + ['config_file']]
    if missing or unknown:
        problems = ([f"missing keys {', '.join(missing)}"] if missing else []) + (
            [f"unknown keys {', '.join(unknown)}"] if unknown else [])
        raise ValueError(f"{source}: {'; '.join(problems)}")
    dataset = dict(values)
    # Make the file paths absolute: os.path.join puts data_dir before a relative path and keeps an absolute one
    for key in DATASET_FILE_KEYS:
        if dataset[key] is not None:
            dataset[key] = os.path.join(dataset['data_dir'], dataset[key])
    # Derive the number of per-animal blocks and the compiled per-animal task pattern
    dataset['n_blocks'] = dataset['n_slots'] - 1
    pattern = dataset['per_animal_task_pattern']
    dataset['compiled_per_animal_task_pattern'] = None if pattern is None else re.compile(pattern)
    return dataset


def dataset_config_values(dataset):
    """
    values = dataset_config_values(dataset)
    Gives the values of a dataset record that come from its dataset config: 'config_file' and the DATASET_KEYS, with
    the file paths absolute. fit records them in each mapping's summary.json ('dataset'), from which score --mapping
    rebuilds the record (dataset_record).
    Inputs:
    dataset: the dataset record (load_dataset); dict
    Outputs:
    values: the dataset config's values; dict, JSON-serializable
    """
    return {key: dataset[key] for key in ['config_file'] + DATASET_KEYS}


def load_run_config(path):
    """
    run_values, dataset = load_run_config(path)
    Reads a run config (module docstring, Configs) and the dataset config it names (load_dataset), and checks the run
    config's keys and values: each key is one of RUN_CONFIG_KEYS or the name of an option of fit or score other than
    COMMAND_LINE_ONLY_OPTIONS, and each option's value has the form that the option takes on the command line
    (checked_option_value). Raises ValueError, naming the file, if a key of REQUIRED_RUN_CONFIG_KEYS is missing,
    results_dir is not an absolute path, a key is unknown or a value has a problem; and, as load_dataset does, for a
    problem of the dataset config.
    Inputs:
    path: the run config's path; str
    Outputs:
    run_values: the run config's values other than 'description' and 'dataset'; dict with 'results_dir' (str) and each
      option's value by the option's name (argparse dest), as checked_option_value converts it, with 'hidden_states'
      made absolute (a relative one is relative to results_dir)
    dataset: the dataset record of the dataset config, whose path in the run config is relative to the run config's
      directory (load_dataset); dict
    """
    with open(path) as f:
        values = json.load(f)
    # Check the required keys, and results_dir, to which a relative hidden_states is relative
    missing = [key for key in REQUIRED_RUN_CONFIG_KEYS if key not in values]
    if missing:
        raise ValueError(f"{path}: the run config lacks {', '.join(missing)}")
    if not os.path.isabs(values['results_dir']):
        raise ValueError(f"{path}: results_dir {values['results_dir']!r} is not an absolute path")
    dataset = load_dataset(os.path.join(os.path.dirname(os.path.abspath(path)), values['dataset']))
    # Check each option value against its option's definition in fit's or score's parser (an option of both has the
    # same definition in each), converting it as argparse converts a command-line value
    _, subcommand_parsers = build_parser()
    options = {dest: action for subcommand_parser in subcommand_parsers.values()
               for dest, action in option_actions(subcommand_parser).items() if dest not in COMMAND_LINE_ONLY_OPTIONS}
    run_values, problems = {'results_dir': values['results_dir']}, []
    for key, value in values.items():
        if key in RUN_CONFIG_KEYS:
            continue
        if key not in options:
            problems.append(f"unknown key {key!r}: neither one of {', '.join(RUN_CONFIG_KEYS)} nor an option of fit "
                            f"or score that a run config can set")
            continue
        try:
            run_values[key] = checked_option_value(options[key], value)
        except ValueError as error:
            problems.append(f"{key}: {error}")
    if problems:
        raise ValueError(f"{path}: {'; '.join(problems)}")
    # Make hidden_states absolute: os.path.join puts results_dir before a relative path and keeps an absolute one
    if 'hidden_states' in run_values:
        run_values['hidden_states'] = os.path.join(values['results_dir'], run_values['hidden_states'])
    return run_values, dataset


# ---------------------------------------------------------------------------------------------------------------------
# Hidden states (step 2): loading the cached hidden states of the data files and filling their gaps
# ---------------------------------------------------------------------------------------------------------------------

# SubmissionTrain, Test 1 (publicTest), Test 2 (privateTest); a tuple, since cached_hidden_states needs hashable
# arguments
SUBMISSION_DATA_FILES = ('testtrain', 'test1', 'test2')
USERTRAIN_DATA_FILE = 'usertrain'  # UserTrain, the clips released to participants with a few labels
FINITE_CHECK_FRAMES = 100_000  # frames per chunk when checking that a data file's cached hidden states are finite


def read_cache(data_file_cache_dir, layer, n_frames):
    """
    slots, frames, hidden = read_cache(data_file_cache_dir, layer, n_frames)
    Reads the cached hidden states of one data file at one model layer, keeping only the rows whose frame is below
    n_frames. The cache is in evaluation/cache_hidden.py's layout: rows.npz, with the animal slot ('agent') and frame
    of each row, and one layer_XX.npy per layer. The rows kept are the original, non-flipped animals: a cache of
    flip-augmented data stores the mirrored copies at frames n_frames and above. The kept hidden states are returned
    as float32, whether the file stores them as float32 or float16. When the file is float32 and every row is kept,
    they are the memory-mapped file itself, read from disk only when the caller accesses them (format_cache copies
    them once); otherwise they are an array in memory.
    Inputs:
    data_file_cache_dir: the directory of one data file's cache, holding rows.npz and layer_<layer, 2 digits>.npy; str
    layer: the model layer whose hidden states are read; int
    n_frames: the number of frames in the data file; rows at frames >= n_frames are dropped; int
    Outputs:
    slots: the animal slot of each kept row; (n_rows,) int array
    frames: the frame of each kept row; (n_rows,) int array
    hidden: the hidden state of each kept row; (n_rows, d_hidden) float32 array, or read-only memory map
    """
    # Read each cached row's animal slot and frame, and keep the rows at frames below n_frames
    rows = np.load(os.path.join(data_file_cache_dir, 'rows.npz'))
    slots, frames = rows['agent'], rows['frame']  # (n_cached_rows,) each
    keep = frames < n_frames  # (n_cached_rows,) bool
    # Open the layer's hidden states as a memory map, which reads rows from disk only when they are accessed;
    # (n_cached_rows, d_hidden), float32 or float16
    hidden = np.load(os.path.join(data_file_cache_dir, f"layer_{layer:02d}.npy"), mmap_mode='r')
    # Return the hidden states as float32: with every row kept, the memory map itself (float32 file) or a converted
    # copy (float16 file); otherwise a copy of the kept rows
    if keep.all():
        return slots, frames, np.asarray(hidden, dtype=np.float32)
    return slots[keep], frames[keep], hidden[keep].astype(np.float32, copy=False)


def format_cache(data_file, hidden_states_dir, layer, dataset):
    """
    hidden, cached, layout = format_cache(data_file, hidden_states_dir, layer, dataset)
    Loads the cached hidden states of one data file into an array indexed by frame and animal slot, before the frames
    without a cached state are filled (fill_hidden_states). Reads the data file <data_dir>/<data_file>.npz for its
    clips' sequence ids and its frame layout. Raises ValueError unless the data file has the dataset's n_slots animal
    slots, and unless each clip is one contiguous block of clip_length frames, the blocks in the order of the file's
    list of sequence ids, with frame numbers 0 .. clip_length - 1 in each block. Raises ValueError if a cached hidden
    state holds a non-finite value (NaN or inf), which would make the group mean at its frame, and every statistic
    computed from it, non-finite. Prints the number of rows read and the time taken.
    Inputs:
    data_file: the data file's name without .npz, one of SUBMISSION_DATA_FILES or USERTRAIN_DATA_FILE; str
    hidden_states_dir: the HIDDEN_STATES directory (module docstring); this data file's cache is
      hidden_states_dir/<data_file>/; str
    layer: the model layer whose hidden states are read; int
    dataset: the dataset record (load_dataset), of which data_dir, sequence_id_key, n_slots and clip_length are read;
      dict
    Outputs:
    hidden: the cached hidden state of each animal slot at each frame, zero where there is none (cached is False);
      (n_frames, n_slots, d_hidden) float32 array
    cached: whether the cache has a hidden state for each animal slot at each frame; (n_frames, n_slots) bool array
    layout: the data file's layout; dict with 'sequence_ids' (the sequence id of each clip, in frame order; list of
      n_clips str) and 'n_frames' (the number of frames; int)
    """
    # Read the clips' sequence ids from the data file, and its numbers of frames and animal slots from the shape of its
    # animal ids ('ids', the id of the animal in each slot at each frame)
    data_path = os.path.join(dataset['data_dir'], data_file + '.npz')
    contents = np.load(data_path)
    sequence_ids = [str(s) for s in contents[dataset['sequence_id_key']]]
    n_frames, n_slots = contents['ids'].shape
    # Check the frame layout that the rest of this module assumes: the dataset's number of animal slots, and clip c
    # (counted from 0, in the order of sequence_ids) at frames c clip_length .. (c + 1) clip_length - 1, with frame
    # numbers 0 .. clip_length - 1
    clip_length = dataset['clip_length']
    if n_slots != dataset['n_slots']:
        raise ValueError(f"{data_path}: {n_slots} animal slots, not the dataset config's n_slots {dataset['n_slots']}")
    clip_of_frame = contents['videoidx'][:, 0].astype(int)  # (n_frames,) index into sequence_ids
    if not np.array_equal(clip_of_frame, np.repeat(np.arange(len(sequence_ids)), clip_length)):
        raise ValueError(f"{data_path}: expected each clip to be one contiguous block of {clip_length} frames, the "
                         f"blocks in the order of its sequence ids ('{dataset['sequence_id_key']}')")
    if not np.array_equal(contents['frames'][:, 0], np.tile(np.arange(clip_length), len(sequence_ids))):
        raise ValueError(f"{data_path}: expected the frame numbers 0 .. {clip_length - 1} in each clip's block")
    # Read the cache, which holds one row per cached (frame, slot), and place each row's hidden state at its frame
    # and slot
    t0 = time.time()
    data_file_cache_dir = os.path.join(hidden_states_dir, data_file)
    slots, frames, row_states = read_cache(data_file_cache_dir, layer, n_frames)  # row_states (n_rows, d_hidden)
    hidden = np.zeros((n_frames, n_slots, row_states.shape[1]), np.float32)  # (n_frames, n_slots, d_hidden)
    cached = np.zeros((n_frames, n_slots), bool)
    hidden[frames, slots] = row_states
    cached[frames, slots] = True
    # Check that every hidden state is finite, FINITE_CHECK_FRAMES frames at a time, so that the temporary bool
    # array np.isfinite makes stays small
    for start in range(0, n_frames, FINITE_CHECK_FRAMES):
        if not np.isfinite(hidden[start:start + FINITE_CHECK_FRAMES]).all():
            raise ValueError(f"{data_file_cache_dir}: the cached hidden states of layer {layer} hold non-finite "
                             f"values (NaN or inf)")
    print(f"  {data_file}: {len(frames)} rows from {data_file_cache_dir} ({time.time() - t0:.0f}s)", flush=True)
    return hidden, cached, {'sequence_ids': sequence_ids, 'n_frames': n_frames}


def nearest_cached_frames(cached, clip_length):
    """
    nearest = nearest_cached_frames(cached, clip_length)
    Finds, for every frame and slot, the nearest frame of the same clip at which the same slot has a cached hidden
    state. Ties go to the earlier frame. fill_hidden_states uses it to fill the frames without a cached state.
    Inputs:
    cached: whether a hidden state is cached for each slot at each frame; (n_frames, n_slots) bool array, the frames
      in consecutive blocks of clip_length frames, one block per clip
    clip_length: the number of frames per clip; int
    Outputs:
    nearest: the index (along the n_frames axis) of the nearest frame with a cached state, -1 where the slot has no
      cached state anywhere in the clip; (n_frames, n_slots) int64 array
    """
    n_frames, n_slots = cached.shape
    n_clips = n_frames // clip_length
    t = np.arange(clip_length)  # frame within the clip
    nearest = np.full((n_frames, n_slots), -1, np.int64)
    # Find slot k's nearest cached frame within each clip, with the slot's frames viewed as one row per clip
    for k in range(n_slots):
        cached_in_clip = cached[:, k].reshape(n_clips, clip_length)
        # latest frame <= t with a state, -1 if none; earliest frame >= t with a state, clip_length if none
        before = np.maximum.accumulate(np.where(cached_in_clip, t, -1), axis=1)
        after = np.minimum.accumulate(np.where(cached_in_clip, t, clip_length)[:, ::-1], axis=1)[:, ::-1]
        # Take the earlier frame when there is one and no later one is closer (ties go to the earlier frame), and
        # the later frame otherwise
        use_before = (before >= 0) & ((after == clip_length) | (t - before <= after - t))
        nearest_in_clip = np.where(use_before, before, after)  # (n_clips, clip_length)
        # Convert to indices along the n_frames axis, -1 where the slot has no cached state in the clip
        valid = (before >= 0) | (after < clip_length)
        global_frame = nearest_in_clip + (np.arange(n_clips) * clip_length)[:, None]
        nearest[:, k] = np.where(valid, global_frame, -1).ravel()
    return nearest


def fill_hidden_states(hidden, cached, clip_length):
    """
    animal_in_clip = fill_hidden_states(hidden, cached, clip_length)
    Fills in place the frames at which an animal slot has no cached hidden state, and finds which slots have an animal
    in each clip. A frame without a cached state gets the state of the nearest frame of the same slot and clip that
    has one (nearest_cached_frames). A slot with no cached state anywhere in a clip has no animal in that clip; its
    entries there are left as they are, since the group mean and the deviations leave out the slots without an animal
    (group_mean_and_deviations).
    Inputs:
    hidden: the hidden state of each animal slot at each frame of one data file, the clips in consecutive blocks of
      clip_length frames; (n_frames, n_slots, d_hidden) float32 array, modified in place
    cached: whether hidden holds a cached state for each slot at each frame; (n_frames, n_slots) bool array
    clip_length: the number of frames per clip; int
    Outputs:
    animal_in_clip: whether each animal slot has an animal (a cached state at some frame) in the clip that the frame
      belongs to, so the same at every frame of a clip; (n_frames, n_slots) bool array
    """
    nearest = nearest_cached_frames(cached, clip_length)  # (n_frames, n_slots) frame index, -1 where no animal
    # Copy each uncached frame's state from its nearest cached frame, in the clips where the slot has an animal
    for k in range(cached.shape[1]):
        missing = np.where(~cached[:, k] & (nearest[:, k] >= 0))[0]  # frame indices
        hidden[missing, k] = hidden[nearest[missing, k], k]
    # A slot has an animal in a clip when it has a cached state at some frame of the clip, which is where nearest >= 0
    return cached | (nearest >= 0)


def load_data_file_hidden_states(data_file, hidden_states_dir, layer, dataset):
    """
    file_states = load_data_file_hidden_states(data_file, hidden_states_dir, layer, dataset)
    Loads the cached per-animal hidden states of one data file (format_cache, which prints the number of rows read)
    and fills the frames without a cached state (fill_hidden_states).
    Inputs:
    data_file: the data file's name, one of SUBMISSION_DATA_FILES or USERTRAIN_DATA_FILE; str
    hidden_states_dir: the HIDDEN_STATES directory (module docstring); str
    layer: the model layer whose hidden states are read; int
    dataset: the dataset record (load_dataset), of which data_dir, sequence_id_key, n_slots and clip_length are read;
      dict
    Outputs:
    file_states: the data file's hidden states; dict with
      'hidden': the hidden state of each animal slot at each frame, with gaps filled; (n_frames, n_slots, d_hidden)
        float32 array
      'animal_in_clip': whether each animal slot has an animal (a cached state at some frame) in the clip that the
        frame belongs to (fill_hidden_states); (n_frames, n_slots) bool array
      'cached': whether the cache has the hidden state of each animal slot at each frame (one not filled in);
        (n_frames, n_slots) bool array
      'sequence_ids': the sequence id of each clip, in frame order; list of n_clips str
    """
    hidden, cached, layout = format_cache(data_file, hidden_states_dir, layer, dataset)
    return {'hidden': hidden, 'animal_in_clip': fill_hidden_states(hidden, cached, dataset['clip_length']),
            'cached': cached, 'sequence_ids': layout['sequence_ids']}


def load_hidden_states(data_files, hidden_states_dir, layer, dataset):
    """
    hidden_states = load_hidden_states(data_files, hidden_states_dir, layer, dataset)
    Loads the per-animal hidden states of the given data files and fills the frames without a cached state
    (cached_hidden_states, which prints the number of rows read). The result of the last call is kept in memory and
    returned again for the same arguments, so that several settings' embeddings are computed from one load
    (SubmissionTrain, Test 1 and Test 2 take about 27 GB for flies at d_hidden = 256). Every caller gets the same
    arrays, so they are marked read-only (writing into them raises ValueError).
    Inputs:
    data_files: the names of the data files to load, from SUBMISSION_DATA_FILES and USERTRAIN_DATA_FILE; tuple of str
      (a list raises TypeError, since the cache needs hashable arguments)
    hidden_states_dir: the HIDDEN_STATES directory (module docstring); str
    layer: the model layer whose hidden states are read; int
    dataset: the dataset record (load_dataset), of which data_dir, sequence_id_key, n_slots and clip_length are read;
      dict
    Outputs:
    hidden_states: the hidden states of each data file; dict {data file: load_data_file_hidden_states' dict} with
      read-only arrays 'hidden', 'animal_in_clip' and 'cached'
    """
    # Pass the dataset's values that the loading reads one by one, since the cache needs hashable arguments
    return cached_hidden_states(data_files, hidden_states_dir, layer, dataset['data_dir'], dataset['sequence_id_key'],
                                dataset['n_slots'], dataset['clip_length'])


@functools.lru_cache(maxsize=1)
def cached_hidden_states(data_files, hidden_states_dir, layer, data_dir, sequence_id_key, n_slots, clip_length):
    """
    hidden_states = cached_hidden_states(data_files, hidden_states_dir, layer, data_dir, sequence_id_key, n_slots,
      clip_length)
    Loads the hidden states for load_hidden_states, which describes them (load_data_file_hidden_states, which prints
    the number of rows read), and marks their arrays read-only. The result of the last call is kept in memory and
    returned again for the same arguments.
    Inputs:
    data_files, hidden_states_dir, layer: as for load_hidden_states
    data_dir, sequence_id_key, n_slots, clip_length: the dataset record's values of these keys (load_dataset)
    Outputs:
    hidden_states: the hidden states of each data file (load_hidden_states); dict
    """
    # the dataset record's values that format_cache reads
    data_layout = {'data_dir': data_dir, 'sequence_id_key': sequence_id_key, 'n_slots': n_slots,
                   'clip_length': clip_length}
    hidden_states = {data_file: load_data_file_hidden_states(data_file, hidden_states_dir, layer, data_layout)
                     for data_file in data_files}
    # Mark the arrays read-only, since every later call with the same arguments returns these same arrays
    for file_states in hidden_states.values():
        for key in ('hidden', 'animal_in_clip', 'cached'):
            file_states[key].flags.writeable = False
    return hidden_states


# ---------------------------------------------------------------------------------------------------------------------
# Inputs (step 3): each clip's group mean and deviations, and the filter banks that make the filtered inputs
# ---------------------------------------------------------------------------------------------------------------------

# Filter banks are named win<W>[_seqbumps<R>][_clipmean] (parse_bank_name; module docstring, Terms). A bank name with
# CLIP_MEAN_SUFFIX also has the clip-mean filter; a bank name with _seqbumps<R> has BUMPS_PER_SIDE raised-cosine bumps
# on each side of frame t, reaching R frames (filter_bank)
CLIP_MEAN_SUFFIX = '_clipmean'
BUMPS_PER_SIDE = 6
BANK_NAME_PATTERN = re.compile(rf'win(?P<width>[1-9]\d*)(?:_seqbumps(?P<bump_reach>[1-9]\d*))?'
                               rf'(?P<clip_mean>{CLIP_MEAN_SUFFIX})?')


def group_mean_and_deviations(hidden, present):
    """
    group_mean, deviations, n_present = group_mean_and_deviations(hidden, present)
    Computes the group mean of the animals' hidden states at each frame and each animal's deviation from it. These are
    the embedding's two components: the group-mean dims are computed from the group mean, and each animal's dims from
    its deviation.
    Inputs:
    hidden: the hidden state of each animal slot at each frame, with gaps filled (fill_hidden_states); (n_frames,
      n_slots, d_hidden) float32 array
    present: whether each animal slot has an animal at each frame; (n_frames, n_slots) bool array
    Outputs:
    group_mean: the mean hidden state of the animals present at each frame, NaN at frames with no animal present;
      (n_frames, d_hidden) float32 array
    deviations: each animal's hidden state minus the group mean, at each frame; (n_frames, n_slots, d_hidden) float32
      array, zero for slots without an animal
    n_present: the number of animals present at each frame; (n_frames,) int array
    """
    n_present = present.sum(1)  # (n_frames,)
    weight = present.astype(np.float32)  # (n_frames, n_slots): 1 for an animal present, 0 for an empty slot
    # Average the states of the animals present; a frame with no animal present gets 0 (a zero sum divided by 1);
    # (n_frames, d_hidden) float64
    mean = np.einsum('nkd,nk->nd', hidden, weight) / np.maximum(n_present, 1)[:, None]
    # Subtract the group mean from each animal's state, and zero the empty slots; (n_frames, n_slots, d_hidden) float64
    deviation = (hidden - mean[:, None, :]) * weight[..., None]
    # Set the mean to NaN at the frames with no animal present after the deviations are computed, since a NaN mean
    # would make their zeroed deviations NaN
    mean[n_present == 0] = np.nan
    return mean.astype(np.float32), deviation.astype(np.float32), n_present


def clip_rows(clip, clip_length, n_clips=1):
    """
    rows = clip_rows(clip, clip_length, n_clips=1)
    Gives the frames of n_clips consecutive clips of a data file, starting at clip, in a data file whose clips are
    consecutive blocks of clip_length frames.
    Inputs:
    clip: the index of the first clip within the data file; int
    clip_length: the number of frames per clip; int
    n_clips: the number of consecutive clips; int, default 1
    Outputs:
    rows: the clips' frames, clip * clip_length to (clip + n_clips) * clip_length - 1, along the data file's frame
      axis; slice
    """
    return slice(clip * clip_length, (clip + n_clips) * clip_length)


def clip_group_mean_and_deviations(hidden, animal_in_clip, clip, clip_length, center=None):
    """
    group_mean, deviations, animals_in_clip = clip_group_mean_and_deviations(hidden, animal_in_clip, clip,
      clip_length, center=None)
    Computes, for one clip, the group mean of the animals' hidden states at each frame and each animal's deviation
    from it. These are the embedding's two components: the group-mean dims are computed from the group mean, and each
    animal's dims from its deviation. If center is given, it is subtracted from the group mean, so that the group mean
    is centered as the fit expects.
    Inputs:
    hidden: the hidden state of each animal slot at each frame of one data file, with gaps filled
      (fill_hidden_states); (n_frames, n_slots, d_hidden) float32 array
    animal_in_clip: whether each animal slot has an animal in the clip that the frame belongs to; (n_frames, n_slots)
      bool array
    clip: the index of the clip within the data file; the clip's frames are clip * clip_length to
      (clip + 1) * clip_length - 1
    clip_length: the number of frames per clip; int
    center: the overall group mean to subtract from the group mean (overall_group_mean); (d_hidden,) array. None
      (default): the group mean is returned as it is.
    Outputs:
    group_mean: the mean hidden state of the animals present at each frame of the clip, minus center if it is given;
      (clip_length, d_hidden) array, float32 without center and of center's dtype (float32 or float64) with it. At a
      frame with no animal present (found from the number of animals present), it is 0 if center is given and NaN if
      not.
    deviations: each animal's hidden state minus the group mean, at each frame of the clip; (clip_length, n_slots,
      d_hidden) float32 array, zero for slots without an animal
    animals_in_clip: whether each slot has an animal in this clip; (n_slots,) bool array
    """
    rows = clip_rows(clip, clip_length)
    group_mean, deviations, n_present = group_mean_and_deviations(hidden[rows], animal_in_clip[rows])
    # Center the group mean, with 0 instead of NaN at the frames with no animal present
    if center is not None:
        group_mean = np.where((n_present == 0)[:, None], 0, group_mean - center)  # (clip_length, d_hidden)
    return group_mean, deviations, animal_in_clip[rows].all(0)


def data_file_clips(hidden_states, clip_length, clips=None):
    """
    visits = data_file_clips(hidden_states, clip_length, clips=None)
    Lists, for each data file in hidden_states, its hidden states and the clips to visit: every clip, or the ones that
    clips names. overall_group_mean and reconstruction_moments loop over this list.
    Inputs:
    hidden_states: the hidden states of each data file; dict {data file: dict with 'hidden' (the hidden state of each
      animal slot at each frame; (n_frames, n_slots, d_hidden) array) and 'animal_in_clip' (whether each slot has an
      animal in the clip that the frame belongs to; (n_frames, n_slots) bool array)} (load_hidden_states)
    clip_length: the number of frames per clip; int
    clips: the indices of the clips to visit in each data file; dict {data file: int array}. None (default): every
      clip of every data file.
    Outputs:
    visits: one entry per data file, in the order of hidden_states; list of (the data file's dict of hidden_states,
      clip indices) pairs, the clip indices range(n_frames // clip_length) if clips is None and clips[data file] if
      not
    """
    return [(file_states, range(len(file_states['hidden']) // clip_length) if clips is None else clips[data_file])
            for data_file, file_states in hidden_states.items()]


def overall_group_mean(hidden_states, clip_length, clips=None):
    """
    center = overall_group_mean(hidden_states, clip_length, clips=None)
    Computes the overall group mean: the mean, over every frame with an animal present in the clips visited, of the
    group mean (the mean hidden state of the animals present at that frame). Each frame counts once, whatever its
    number of animals. The frames with an animal present are found from the number of animals present. The group mean
    is centered by subtracting the overall group mean (clip_group_mean_and_deviations).
    Inputs:
    hidden_states: the hidden states of each data file; dict {data file: dict with 'hidden' (the hidden state of each
      animal slot at each frame, gaps filled; (n_frames, n_slots, d_hidden) float32 array) and 'animal_in_clip'
      (whether each slot has an animal in the clip that the frame belongs to; (n_frames, n_slots) bool array)}
      (load_hidden_states)
    clip_length: the number of frames per clip; int
    clips: the indices of the clips to use in each data file; dict {data file: int array}. None (default): every clip
      of every data file.
    Outputs:
    center: the overall group mean; (d_hidden,) float64 array
    """
    d_hidden = next(iter(hidden_states.values()))['hidden'].shape[2]
    # Sum the group mean over the frames with an animal present, in float64, one clip at a time, and count those
    # frames
    total, count = np.zeros(d_hidden), 0
    for file_states, file_clips in data_file_clips(hidden_states, clip_length, clips):
        for clip in file_clips:
            rows = clip_rows(clip, clip_length)
            # group_mean (clip_length, d_hidden), NaN at frames with no animal present
            group_mean, _, n_present = group_mean_and_deviations(file_states['hidden'][rows],
                                                                 file_states['animal_in_clip'][rows])
            with_animal = n_present > 0  # (clip_length,)
            total += group_mean[with_animal].sum(0, dtype=np.float64)
            count += int(with_animal.sum())
    return total / count


def parse_bank_name(name):
    """
    definition = parse_bank_name(name)
    Reads a filter bank's definition from its name (module docstring, Terms), which has the form
    win<W>[_seqbumps<R>][_clipmean] (BANK_NAME_PATTERN): win<W>, the W single frames centered on frame t, W odd and at
    least 1; then, optionally, _seqbumps<R>, BUMPS_PER_SIDE raised-cosine bumps on each side of frame t tiling the
    frames 1 .. R away from it, R at least 1; then, optionally, CLIP_MEAN_SUFFIX, the clip-mean filter. filter_bank
    builds the tap filters from the definition. The fly banks are win1, win15, win1_seqbumps150 and each of them with
    CLIP_MEAN_SUFFIX. Raises ValueError, saying what form is expected, for a name of another form.
    Inputs:
    name: the bank's name; str
    Outputs:
    definition: the bank's definition; dict with 'single_frames_each_side' ((W - 1) / 2; int), 'bumps_per_side'
      (BUMPS_PER_SIDE for a name with _seqbumps<R>, 0 without; int), 'bump_reach' (R in frames for a name with
      _seqbumps<R>, 0 without; int) and 'clip_mean' (whether the bank has the clip-mean filter; bool)
    """
    match = BANK_NAME_PATTERN.fullmatch(name)
    if match is None or int(match['width']) % 2 == 0:
        raise ValueError(f"filter bank {name!r}: expected a name win<W>[_seqbumps<R>][{CLIP_MEAN_SUFFIX}], with W odd "
                         f"and at least 1 and R at least 1 (e.g. win15, win1_seqbumps150{CLIP_MEAN_SUFFIX})")
    has_bumps = match['bump_reach'] is not None
    return {'single_frames_each_side': (int(match['width']) - 1) // 2,
            'bumps_per_side': BUMPS_PER_SIDE if has_bumps else 0,
            'bump_reach': int(match['bump_reach']) if has_bumps else 0,
            'clip_mean': match['clip_mean'] is not None}


def filter_bank(definition):
    """
    bank = filter_bank(definition)
    Builds the fixed-tap temporal filters of a filter bank from its definition (parse_bank_name; module docstring,
    Terms). Each filter is a weighted sum of a series at a few frame offsets from the current frame (its taps): filter
    b's output on a series s at frame t is x_b(t) = sum over its taps of weight x s(t + offset). With
    k = single_frames_each_side, n = bumps_per_side and R = bump_reach, the filters, in order, are: the single frames
    t - k .. t + k, one filter each; then, for n above 0, n raised-cosine bumps over the past (offsets -1 .. -R), then
    n bumps over the future (offsets 1 .. R), nearest first on each side. That makes B = 2 k + 1 + 2 n filters. Bump
    j (1 .. n) is centered at j x spacing in log(1 + |u|), u the offset, with spacing = log(1 + R) / (n + 1), and
    reaches one spacing on each side, so the bumps are narrow near frame t and wide far from it. The fly banks: win1
    (k = 0: frame t alone, B = 1), win15 (k = 7: the frames t - 7 .. t + 7, B = 15) and win1_seqbumps150 (k = 0, n = 6,
    R = 150: frame t, then the bumps, B = 13). The definition's clip-mean filter is not built here (bank_inputs).
    Inputs:
    definition: the bank's definition (parse_bank_name); dict with 'single_frames_each_side' (k; int),
      'bumps_per_side' (n, 0 for a bank without bumps; int) and 'bump_reach' (R, in frames; int)
    Outputs:
    bank: the B filters, each a pair (offsets, weights): the frame offsets of its taps ((n_taps,) int64 array) and the
      weight of each tap ((n_taps,) float64 array), the weights of each filter summing to 1; list of B pairs
    """
    # The single frames t - k .. t + k, one filter each
    k = definition['single_frames_each_side']
    bank = [(np.array([u]), np.array([1.0])) for u in range(-k, k + 1)]
    if definition['bumps_per_side'] == 0:
        return bank
    # The bumps: raised cosines in log(1 + u), with u = 1 .. bump_reach the distance from frame t in frames
    bumps_per_side, bump_reach = definition['bumps_per_side'], definition['bump_reach']
    spacing = np.log1p(bump_reach) / (bumps_per_side + 1)  # bump j is centered at j * spacing in log(1 + u)
    u = np.arange(1, bump_reach + 1)  # (bump_reach,)
    phase = np.log1p(u)  # (bump_reach,)
    # Add the past's bumps (side -1), then the future's (side 1), nearest first on each side
    for side in (-1, 1):
        for j in range(1, bumps_per_side + 1):
            # Bump j's weight at each u: a raised cosine of (log(1 + u) - j spacing) / spacing, zero where that is
            # beyond +-1. Its taps are the offsets side u with a nonzero weight, the weights normalized to sum 1
            distance = (phase - j * spacing) / spacing  # (bump_reach,)
            weight = np.where(np.abs(distance) < 1, 0.5 * (1 + np.cos(np.pi * distance)), 0.0)
            keep = weight > 0
            bank.append((side * u[keep], weight[keep] / weight[keep].sum()))
    return bank


def bank_kernel(bank):
    """
    kernel = bank_kernel(bank)
    Converts a filter bank's lists of taps into one array: the weight of each filter at each frame offset -reach ..
    reach, with reach the largest |offset| of any tap of the bank.
    Inputs:
    bank: the B filters, each a pair (the frame offsets of its taps, (n_taps,) int array; the weight of each tap,
      (n_taps,) float array) (filter_bank); list of B pairs
    Outputs:
    kernel: the filters' weights: kernel[b, offset + reach] is filter b's weight at that offset, 0 at the offsets
      where it has no tap; (B, 2 reach + 1) float64 array
    """
    reach = max(int(np.abs(offsets).max()) for offsets, _ in bank)
    kernel = np.zeros((len(bank), 2 * reach + 1))
    for b, (offsets, weights) in enumerate(bank):
        kernel[b, offsets + reach] = weights
    return kernel


def bank_inputs(name):
    """
    kernel, clip_mean = bank_inputs(name)
    Builds the temporal filters of a bank from its name (parse_bank_name, filter_bank). The filtered inputs of a
    series (filtered_inputs) are the outputs of the bank's B tap filters, followed, if the bank has the clip-mean
    filter, by the series' mean over the clip: (B + 1) x d_hidden values per frame with the clip-mean filter,
    B x d_hidden without. Raises ValueError for a name that is not a bank name (parse_bank_name).
    Inputs:
    name: the bank's name, of the form win<W>[_seqbumps<R>][_clipmean] (parse_bank_name); str
    Outputs:
    kernel: the weights of the bank's tap filters (filter_bank) at each frame offset -reach .. reach (bank_kernel);
      (B, 2 reach + 1) float64 array
    clip_mean: whether the bank also has the clip-mean filter (True when the name ends in CLIP_MEAN_SUFFIX), whose
      output at every frame of a clip is the series' mean over the clip; bool
    """
    definition = parse_bank_name(name)
    return bank_kernel(filter_bank(definition)), definition['clip_mean']


def filtered_inputs(series, kernel, device, clip_mean=False):
    """
    x = filtered_inputs(series, kernel, device, clip_mean=False)
    Computes the filtered inputs of a batch of series: each series passed through the bank of temporal filters. These
    are the inputs x that the embedding's linear projections act on. A series is one clip's values of a centered
    quantity at each frame: the group mean minus the overall group mean, or one animal's deviation from the group
    mean. For each tap filter b, x_b(t) = sum_u f_b(u) s(t + u), with f_b(u) = kernel[b, u + reach] and s taken as 0
    beyond the clip's ends (0 is the mean, for centered series); then, if clip_mean, the series' mean over the clip,
    the same at every frame.
    Inputs:
    series: a batch of series, one clip each; (n, clip_length, d_hidden) float torch tensor on device
    kernel: the weights of the tap filters at each frame offset -reach .. reach (bank_inputs); (B, 2 reach + 1) float
      array
    device: the torch device of series
    clip_mean: whether to append the clip-mean filter's output (bank_inputs); bool, default False
    Outputs:
    x: the filtered inputs at each frame, in blocks of d_hidden values, one block per filter in filter order: column
      b x d_hidden + i is filter b applied to dim i of the series, and the last block is the clip mean if clip_mean is
      True; (n, clip_length, D) torch tensor of series' dtype on device, D = (B + 1) x d_hidden with the clip mean and
      B x d_hidden without
    """
    n, L, d = series.shape  # L = clip_length, d = d_hidden
    n_filters, width = kernel.shape
    reach = (width - 1) // 2
    # Pad each series with reach zeros at both ends, so that a filter reaching beyond the clip's ends sees zeros
    x = F.pad(series.transpose(1, 2), (reach, reach), mode='constant')  # (n, d, L + 2 reach), zeros = the mean
    # Apply every filter to every dim of the series in one grouped convolution: input channel b d + i is dim i of the
    # series (the series repeated once per filter) and is filtered by filter b alone. conv1d computes the
    # cross-correlation sum_u kernel[b, u + reach] s(t + u), which is x_b(t)
    weight = torch.as_tensor(kernel, dtype=series.dtype, device=device)  # (B, 2 reach + 1)
    weight = weight[:, None, :].repeat_interleave(d, dim=0)  # (B d, 1, 2 reach + 1), channel b d + i uses filter b
    out = F.conv1d(x.repeat(1, n_filters, 1), weight, groups=n_filters * d)  # (n, B d, L): cross-correlation
    out = out.transpose(1, 2)  # (n, L, B d)
    # Append the clip-mean filter's output: the series' mean over the clip, the same at every frame
    if clip_mean:
        out = torch.cat([out, series.mean(1, keepdim=True).expand(-1, L, -1)], dim=2)  # (n, L, (B + 1) d)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Statistics (step 4): the second moments of the filtered inputs and targets, and the label moments
# ---------------------------------------------------------------------------------------------------------------------

TARGETS = ['frame', 'window', 'clip_series', 'clip_mean']  # the reconstruction targets (module docstring, Terms)
# each target's letter, as in the weights rec F-W-S-M of setting names and tables
TARGET_LETTERS = {'frame': 'F', 'window': 'W', 'clip_series': 'S', 'clip_mean': 'M'}
# each component's targets: 'population' is the group-mean component, 'deviation' the animals' deviations, which have
# no clip_mean target
COMPONENT_TARGETS = {'population': TARGETS, 'deviation': ['frame', 'window', 'clip_series']}
# reconstruction_moments' clip_series moment M for the closed-form start, by clip_series version; the exact loss uses
# CLIP_SERIES_EXACT_KEYS instead
CLIP_SERIES_START_KEYS = {'within_clip': 'M_clip_series', 'zero_padded': 'M_clip_series_zero_padded'}
# reconstruction_moments' (D, D) matrices over the inputs of each component, in every statistics file: the input
# covariances, and each target's second moment M (for clip_series, one per version)
INPUT_MATRIX_KEYS = {component: ['sigma', 'sigma_window']
                     + [f'M_{target}' for target in targets if target != 'clip_series']
                     + list(CLIP_SERIES_START_KEYS.values()) for component, targets in COMPONENT_TARGETS.items()}
# reconstruction_moments' sums for the exact clip_series loss: 'G_series' (n_blocks, D, D), 'A_series'
# (n_offsets, D, d_hidden), 'E_series' (n_offsets,), 'E_total' (a number), with n_blocks the 'clip_series_blocks' and
# n_offsets the number of 'clip_series_offsets' of the targets' timescales (target_timescales)
CLIP_SERIES_EXACT_KEYS = ['G_series', 'A_series', 'E_series', 'E_total']
STATS_BATCH = 16  # series per batch when accumulating the statistics
LAG_CHUNK = 64  # lags per chunk when summing A(tau) A(tau)^T
CLIP_BATCH = 8  # clips per batch when computing filtered inputs and embeddings
# the format version of saved statistics, saved in their .npz as 'version'; saved statistics of another format version
# are refused (saved_stats_problem). It is a label of the file format: the clip_series step and offsets that a file's
# statistics use are in its .json ('series_step', 'series_offsets')
STATS_FORMAT_VERSION = 'clip_series_step100'
STATS_KEY_SEPARATOR = '/'  # joins the levels of the statistics' nested keys in the saved file (flatten_stats)


def target_timescales(dataset, window_half, clip_series_step):
    """
    timescales = target_timescales(dataset, window_half, clip_series_step)
    Gathers the reconstruction targets' timescales (fit's --window_half and --clip_series_step; module docstring,
    Terms) with the dataset's clip length, and derives from them the values that the statistics and the exact loss
    use: the clip_series target's offsets and blocks, and the lengths of the FFTs of the targets' cross-moments.
    Raises ValueError, saying why, unless window_half and clip_series_step are at least 1, clip_length is above
    2 window_half (so that the window target has source frames), and clip_series_step is below clip_length and
    divides it (so that each clip_series offset's source frames are whole blocks of clip_series_step frames).
    Inputs:
    dataset: the dataset record (load_dataset), whose clip_length is read; dict
    window_half: the window target's reach, in frames (--window_half; 150 for the fly fits); int
    clip_series_step: the step between the clip_series target's offsets, in frames (--clip_series_step; 100 for the
      fly fits); int
    Outputs:
    timescales: the targets' timescales and the values derived from them; dict with
      'clip_length': the dataset's number of frames per clip; int
      'window_half', 'clip_series_step': as given; int
      'clip_series_blocks': the number of blocks of clip_series_step frames in a clip (45 for the fly fits); int
      'clip_series_offsets': the clip_series target's offsets tau, every multiple of clip_series_step other than 0
        with |tau| < clip_length, ascending (for the fly fits -4400 .. -100, 100 .. 4400); (n_offsets,) int64 array
      'window_fft_length': the length of the FFTs of the window target's cross-moments; int
      'clip_series_fft_length': the length of the FFTs of the clip_series target's cross-moments; int
    """
    clip_length = dataset['clip_length']
    # Check the timescales against each other and against the clip length
    problems = []
    if window_half < 1 or clip_series_step < 1:
        problems.append(f"window_half {window_half} and clip_series_step {clip_series_step} must be at least 1")
    if clip_length <= 2 * window_half:
        problems.append(f"the clip length {clip_length} must be above 2 window_half ({2 * window_half})")
    if clip_series_step >= clip_length or clip_length % clip_series_step:
        problems.append(f"clip_series_step {clip_series_step} must be below the clip length {clip_length} and "
                        f"divide it")
    if problems:
        raise ValueError(f"{dataset['config_file']}: {'; '.join(problems)}")
    # Derive the clip_series target's blocks and offsets
    timescales = {'clip_length': clip_length, 'window_half': window_half, 'clip_series_step': clip_series_step,
                  'clip_series_blocks': clip_length // clip_series_step,
                  'clip_series_offsets': np.array([tau for tau in range(-(clip_length - 1), clip_length)
                                                   if tau != 0 and tau % clip_series_step == 0])}
    # Derive the FFT length of the window target's cross-moments. It must be at least clip_length + window_half, so
    # that the circular cross-correlation at the lags |tau| <= window_half has no wrap-around; every such length gives
    # the same sums up to rounding. For the fly fits, clip_length + 2 window_half = 4800 = 2^6 3 5^2 has only small
    # prime factors, for which FFTs are fastest (4650 has the prime factor 31).
    timescales['window_fft_length'] = clip_length + 2 * window_half
    # Derive the FFT length of the clip_series cross-moments: at least 2 clip_length - 1, so that the circular
    # cross-correlation at every offset has no wrap-around
    timescales['clip_series_fft_length'] = 2 * clip_length
    return timescales


def add_lagged_cross_moments(total, x, series, fft_length, lag_index, margin=0):
    """
    add_lagged_cross_moments(total, x, series, fft_length, lag_index, margin=0)
    Adds, in place, the cross-moments of a batch's filtered inputs with its series at a set of lags to the running sum
    total: total[i] += the sum over the batch's series and over the source frames t of x(t) s(t + tau_i)^T, with
    tau_i the lag at entry i of lag_index. The source frames are the frames at least margin frames from both ends of
    the clip. x and s are taken as 0 beyond the clip, so only the pairs with t + tau_i inside the clip count. Each sum
    over t is a circular cross-correlation computed with FFTs of length fft_length, which has no wrap-around when
    fft_length is at least the clip length plus the largest |tau_i|; it is computed one filter's block of d_hidden
    inputs at a time. reconstruction_moments uses it for the window target's lags and for the clip_series offsets.
    Inputs:
    total: the running sum, modified in place; (n_lags, D, d_hidden) float64 torch tensor on x's device
    x: the filtered inputs of the batch's series (filtered_inputs); (n, clip_length, D) float64 torch tensor, D a
      multiple of d_hidden
    series: the batch's series s; (n, clip_length, d_hidden) float64 torch tensor on x's device
    fft_length: the length of the FFTs; int
    lag_index: each lag tau_i modulo fft_length (its entry in the circular cross-correlation); (n_lags,) int64 torch
      tensor on x's device
    margin: the number of frames at each end of the clip that are not source frames; int, default 0 (every frame is
      a source frame)
    """
    d_hidden = series.shape[2]
    # Zero the inputs outside the source frames, in a copy, since x is the caller's
    if margin:
        x = x.clone()  # (n, clip_length, D), zeroed outside the source frames
        x[:, :margin] = 0
        x[:, x.shape[1] - margin:] = 0
    # Fourier-transform the inputs and the series along the frames, zero-padded to fft_length frames
    x_spectrum = torch.fft.rfft(x, n=fft_length, dim=1)  # (n, n_frequencies, D) complex128
    del x  # with a margin, frees the zeroed copy before the series' spectrum is computed
    s_spectrum = torch.fft.rfft(series, n=fft_length, dim=1)  # (n, n_frequencies, d_hidden)
    # For each filter's block of d_hidden inputs, sum the cross-spectrum over the batch's series and add its inverse
    # FFT at the lags asked for. Going block by block keeps the cross-spectrum at (n_frequencies, d_hidden, d_hidden)
    # instead of (n_frequencies, D, d_hidden)
    for b in range(x_spectrum.shape[2] // d_hidden):
        block = slice(b * d_hidden, (b + 1) * d_hidden)
        # (n_frequencies, d_hidden, d_hidden)
        cross = torch.einsum('nfi,nfj->fij', x_spectrum[:, :, block].conj(), s_spectrum)
        # entry tau (mod fft_length): sum over source frames t of x_b(t) s(t + tau)^T
        total[:, block] += torch.fft.irfft(cross, n=fft_length, dim=0)[lag_index]


def chunked_outer_product_sum(A, weights=None, divisor=None):
    """
    total = chunked_outer_product_sum(A, weights=None, divisor=None)
    Computes the weighted sum over lags of A(tau) A(tau)^T, LAG_CHUNK lags at a time to bound the memory of the
    products: total = the sum over chunks of (sum over the chunk's lags i of w_i A_i A_i^T) / divisor, each chunk's
    sum divided before it is added. reconstruction_moments uses it for the window target's M and for the clip_series
    M's of the closed-form start.
    Inputs:
    A: the moments A(tau) of the inputs with the target at each lag; (n_lags, D, d_hidden) float64 torch tensor
    weights: each lag's weight w_i; (n_lags,) float64 torch tensor on A's device. None (default): no weights (each
      w_i = 1).
    divisor: the number by which each chunk's sum is divided; float. None (default): no division.
    Outputs:
    total: the weighted sum of the products; (D, D) float64 torch tensor on A's device
    """
    total = torch.zeros(A.shape[1], A.shape[1], dtype=torch.float64, device=A.device)
    # Add the products LAG_CHUNK lags at a time, since einsum's temporary arrays grow with the number of lags
    for start in range(0, len(A), LAG_CHUNK):
        chunk = A[start:start + LAG_CHUNK]  # (chunk, D, d_hidden)
        if weights is None:
            product = torch.einsum('nik,njk->ij', chunk, chunk)  # (D, D)
        else:
            product = torch.einsum('n,nik,njk->ij', weights[start:start + LAG_CHUNK], chunk, chunk)  # (D, D)
        total += product if divisor is None else product / divisor
    return total


def new_series_sums(component, n_inputs, d_hidden, exact_series, device, timescales):
    """
    sums = new_series_sums(component, n_inputs, d_hidden, exact_series, device, timescales)
    Creates one component's running sums over its series, all zero, to which add_series_batch adds each batch of
    series (add_series_batch says what each sum holds).
    Inputs:
    component: the component, 'population' (the group mean) or 'deviation' (an animal's deviation); str
    n_inputs: the number of filtered inputs per frame, D; int
    d_hidden: the size of a hidden state; int
    exact_series: whether the input products are summed per block of clip_series_step frames, for the exact
      clip_series loss; bool
    device: the torch device of the sums
    timescales: the targets' timescales and the values derived from them (target_timescales), whose clip_length,
      window_half, clip_series_blocks and clip_series_offsets give the sums' sizes; dict
    Outputs:
    sums: the running sums; dict with 'n_series' (0), 'squared_target_window' (0.0) and float64 torch tensors of zeros
      on device: 'input_input_by_block' ((clip_series_blocks, D, D) with exact_series, (1, D, D) without),
      'input_input_window' ((D, D)), 'input_target_frame' ((D, d_hidden)), 'input_target_window'
      ((2 window_half + 1, D, d_hidden)), 'input_target_clip_series' ((n_offsets, D, d_hidden), n_offsets the number
      of clip_series_offsets) and 'squared_series_by_frame' ((clip_length,)); for 'population' also
      'input_target_clip_mean' ((D, d_hidden) zeros) and 'squared_target_clip_mean' (0.0)
    """
    zeros = functools.partial(torch.zeros, dtype=torch.float64, device=device)
    # the number of blocks of the input products: one per clip_series block with exact_series; without it, one block
    # of every frame
    n_gram_blocks = timescales['clip_series_blocks'] if exact_series else 1
    sums = {'n_series': 0, 'input_input_by_block': zeros(n_gram_blocks, n_inputs, n_inputs),
            'input_input_window': zeros(n_inputs, n_inputs), 'input_target_frame': zeros(n_inputs, d_hidden),
            'input_target_window': zeros(2 * timescales['window_half'] + 1, n_inputs, d_hidden),
            'input_target_clip_series': zeros(len(timescales['clip_series_offsets']), n_inputs, d_hidden),
            'squared_series_by_frame': zeros(timescales['clip_length']), 'squared_target_window': 0.0}
    # The clip_mean target's sums, which only the group-mean component has
    if component == 'population':
        sums.update({'input_target_clip_mean': zeros(n_inputs, d_hidden), 'squared_target_clip_mean': 0.0})
    return sums


def add_series_batch(sums, component, batch, kernel, clip_mean, device, exact_series, timescales):
    """
    add_series_batch(sums, component, batch, kernel, clip_mean, device, exact_series, timescales)
    Adds one batch of one component's series to that component's running sums, in place. component_moments divides
    the sums into the statistics, which reconstruction_moments describes. With s a series and x its filtered inputs
    (filtered_inputs), and clip_length, window_half, clip_series_step and clip_series_offsets the values of
    timescales, each sum below is also summed over the batch's series:
    'input_input_by_block': x x^T summed over each block of clip_series_step frames (with exact_series), or over every
      frame into block 0 (without exact_series)
    'input_input_window': x x^T summed over the window target's source frames (window_half .. clip_length -
      window_half - 1)
    'input_target_frame': x(t) s(t)^T summed over every frame
    'input_target_window': x(t) s(t + tau)^T summed over the window target's source frames t, for each
      tau = -window_half .. window_half (FFT cross-correlations, add_lagged_cross_moments)
    'input_target_clip_series': x(t) s(t + tau)^T summed over the frame pairs with both t and t + tau inside the clip,
      for each tau in clip_series_offsets (FFT cross-correlations, add_lagged_cross_moments)
    'squared_series_by_frame': |s(t)|^2 at each frame t; (clip_length,)
    'squared_target_window': |s(t')|^2 summed over the window target's terms (each frame t' counted once per source
      frame t with |t' - t| <= window_half)
    'input_target_clip_mean' and 'squared_target_clip_mean' (group-mean component only): the clip's mean input times
      its mean series value^T, and the squared norm of its mean series value
    'n_series': the number of series
    Inputs:
    sums: the component's running sums (new_series_sums), modified in place; dict
    component: the component the series belong to, 'population' (the group mean) or 'deviation' (an animal's
      deviation); str
    batch: the component's series, one clip each (converted to float64 on device); list of n (clip_length, d_hidden)
      float arrays
    kernel: the weights of the tap filters at each frame offset -reach .. reach (bank_inputs); (B, 2 reach + 1) float
      array
    clip_mean: whether the bank has the clip-mean filter (bank_inputs); bool
    device: the torch device of the sums
    exact_series: whether sums['input_input_by_block'] has one block per clip_series_step frames (new_series_sums);
      bool
    timescales: the targets' timescales and the values derived from them (target_timescales); dict
    """
    L, window_half = timescales['clip_length'], timescales['window_half']
    n_blocks, step = timescales['clip_series_blocks'], timescales['clip_series_step']
    # Filter the batch's series, on device in float64
    series = torch.as_tensor(np.stack(batch), dtype=torch.float64, device=device)  # (n, L, d_hidden)
    x = filtered_inputs(series, kernel, device, clip_mean)  # (n, L, D)
    n, _, n_inputs = x.shape
    flat_x, flat_s = x.reshape(-1, n_inputs), series.reshape(-1, series.shape[2])  # (n L, D), (n L, d_hidden)
    # Sum the input products x x^T over each block of clip_series_step frames (exact_series) or over every frame
    if exact_series:
        # (n_blocks, n step, D): each block's frames of every series
        blocks = x.reshape(n, n_blocks, step, n_inputs).transpose(0, 1).reshape(n_blocks, n * step, n_inputs)
        sums['input_input_by_block'] += blocks.transpose(1, 2) @ blocks
        del blocks
    else:
        sums['input_input_by_block'][0] += flat_x.T @ flat_x
    # Sum the frame target's cross-moment x(t) s(t)^T over every frame, and |s(t)|^2 at each frame, from which
    # component_moments gets the frame and clip_series targets' variances
    sums['input_target_frame'] += flat_x.T @ flat_s
    sums['squared_series_by_frame'] += (series ** 2).sum((0, 2))  # (L,)
    # Sum x x^T over the window target's source frames
    sources = x[:, window_half:L - window_half].reshape(-1, n_inputs)  # (n n_sources, D)
    sums['input_input_window'] += sources.T @ sources
    # Sum the window target's squared norms |s(t + tau)|^2 over its source frames t and lags tau, as the sum over
    # frames t' of reached[t'] |s(t')|^2
    # reached[t']: the number of window-target terms with target frame t' (source frames t with |t' - t| <=
    # window_half)
    is_source = np.zeros(L)
    is_source[window_half:L - window_half] = 1
    reached = torch.as_tensor(np.convolve(is_source, np.ones(2 * window_half + 1), mode='same'), device=device)
    sums['squared_target_window'] += float(((series ** 2).sum(2) * reached).sum())
    # A(tau) over the window's source frames: x zeroed outside them, circularly cross-correlated with s
    # (2 window_half + 1,): each lag's entry in the circular cross-correlation
    window_fft_length = timescales['window_fft_length']
    window_lag_index = torch.arange(-window_half, window_half + 1, device=device) % window_fft_length
    add_lagged_cross_moments(sums['input_target_window'], x, series, window_fft_length, window_lag_index,
                             margin=window_half)
    # A(tau) at the clip_series offsets over every pair inside the clip: x and s zero beyond it, padded to
    # clip_series_fft_length >= 2 L - 1, so the circular cross-correlation has no wrap-around
    series_fft_length = timescales['clip_series_fft_length']
    # (n_offsets,): each offset's entry in the circular cross-correlation
    series_lag_index = torch.as_tensor(timescales['clip_series_offsets'] % series_fft_length, device=device)
    add_lagged_cross_moments(sums['input_target_clip_series'], x, series, series_fft_length, series_lag_index)
    # Sum the clip_mean target's moments (group-mean component only): each clip's mean input times its mean series
    # value^T, and that value's squared norm
    if component == 'population':
        x_mean, s_mean = x.mean(1), series.mean(1)  # (n, D), (n, d_hidden): each clip's mean input and series value
        sums['input_target_clip_mean'] += x_mean.T @ s_mean
        sums['squared_target_clip_mean'] += float((s_mean ** 2).sum())
    sums['n_series'] += len(batch)


def component_moments(sums, component, exact_series, keep_cross, timescales):
    """
    moments = component_moments(sums, component, exact_series, keep_cross, timescales)
    Computes one component's statistics (reconstruction_moments' moments[component], which describes them) from the
    component's running sums over its series (add_series_batch): each sum divided by the number of series and of
    frames it runs over, and the targets' second moments M formed from the moments A (chunked_outer_product_sum). The
    (D, D) matrices of INPUT_MATRIX_KEYS and each block of 'G_series' are symmetrized.
    Inputs:
    sums: the component's running sums after its last batch (add_series_batch); dict
    component: the component, 'population' (the group mean) or 'deviation' (an animal's deviation); str
    exact_series: whether sums['input_input_by_block'] has one block per clip_series_step frames, and the exact
      clip_series loss's sums CLIP_SERIES_EXACT_KEYS are returned; bool
    keep_cross: whether to also return the moments A of the inputs with the frame, window and clip_mean targets; bool
    timescales: the targets' timescales and the values derived from them (target_timescales), whose clip_length,
      window_half and clip_series_offsets are read; dict
    Outputs:
    moments: the component's statistics; dict {key: float64 numpy array or float}
    """
    L, window_half = timescales['clip_length'], timescales['window_half']
    clip_series_offsets = timescales['clip_series_offsets']
    device = sums['input_target_frame'].device
    n_series = sums['n_series']
    n_frames, n_window = n_series * L, n_series * (L - 2 * window_half)  # source frames of the frame, window targets
    # Average the frame and window targets' moments A over their series and source frames, and form the window
    # target's M = sum_tau A(tau) A(tau)^T
    A_frame = sums['input_target_frame'] / n_frames  # (D, d_hidden)
    A_window = sums['input_target_window'] / n_window  # (2 window_half + 1, D, d_hidden): A(tau)
    M_window = chunked_outer_product_sum(A_window)
    # clip_series, per series (reconstruction_moments): G_j, A(tau), E(tau), E_total; the closed-form start's M's
    G_series = sums['input_input_by_block'] / n_series  # (blocks, D, D)
    A_series = sums['input_target_clip_series'] / n_series  # (n_offsets, D, d_hidden)
    # each clip_series offset's target frames: tau..L-1 (tau > 0) or 0..L-1+tau (tau < 0)
    target_frames = torch.arange(L, device=device)[None, :]  # (1, L)
    offsets = torch.as_tensor(clip_series_offsets, device=device)[:, None]  # (n_offsets, 1)
    is_target = (target_frames >= offsets) & (target_frames < L + offsets)  # (n_offsets, L) bool
    E_series = (is_target * sums['squared_series_by_frame']).sum(1) / n_series  # (n_offsets,)
    E_total = float(sums['squared_series_by_frame'].sum()) / n_series
    # The closed-form start's clip_series M's, each the mean over the offsets of A(tau) A(tau)^T divided by: for
    # within_clip, the offset's number of frame pairs per series times E(tau); for zero_padded, clip_length times
    # E_total
    pairs = torch.as_tensor(L - np.abs(clip_series_offsets), dtype=torch.float64, device=device)  # pairs per series
    n_offsets = len(clip_series_offsets)
    M_series = chunked_outer_product_sum(A_series, weights=1 / (pairs * E_series), divisor=n_offsets)
    M_series_padded = chunked_outer_product_sum(A_series, divisor=n_offsets * L * E_total)
    # the (D, D) matrices (as tensors, before they are symmetrized) and the targets' variances
    unsymmetrized = {'sigma': G_series.sum(0) / L, 'sigma_window': sums['input_input_window'] / n_window,
                     'M_frame': A_frame @ A_frame.T, 'M_window': M_window, 'M_clip_series': M_series,
                     'M_clip_series_zero_padded': M_series_padded, 'T_frame': E_total / L,
                     'T_window': sums['squared_target_window'] / n_window, 'T_clip_series': 1.0}
    # The moments A that keep_cross returns
    cross = {'A_frame': A_frame, 'A_window': A_window}
    if component == 'population':
        # (D, d_hidden): the mean over clips of the clip's mean input times its mean series value^T
        A_clip = sums['input_target_clip_mean'] / n_series
        unsymmetrized.update({'M_clip_mean': A_clip @ A_clip.T,
                              'T_clip_mean': sums['squared_target_clip_mean'] / n_series})
        cross['A_clip_mean'] = A_clip
    # symmetric (D, D) matrices, and floats as they are
    moments = {key: ((value + value.T) / 2).cpu().numpy() if key in INPUT_MATRIX_KEYS[component] else value
               for key, value in unsymmetrized.items()}
    # Add the exact clip_series loss's sums, each block of G_series symmetrized
    if exact_series:
        moments.update({'G_series': ((G_series + G_series.transpose(1, 2)) / 2).cpu().numpy(),
                        'A_series': A_series.cpu().numpy(), 'E_series': E_series.cpu().numpy(), 'E_total': E_total})
    if keep_cross:
        moments.update({key: value.cpu().numpy() for key, value in cross.items()})
    return moments


def reconstruction_moments(hidden_states, kernel, clip_mean, device, timescales, clips=None, center=None,
                           keep_cross=False, exact_series=True, batch_size=STATS_BATCH):
    """
    moments, used_center, n_series = reconstruction_moments(hidden_states, kernel, clip_mean, device, timescales,
      clips=None, center=None, keep_cross=False, exact_series=True, batch_size=STATS_BATCH)
    Computes the second moments of the filtered inputs and targets from which the loss's reconstruction terms are
    evaluated, for each of the embedding's two components, over the frames of the clips. The statistics are defined
    here (Outputs); the module docstring (Math) gives the loss in terms of them. clip_length, window_half,
    clip_series_step and clip_series_offsets below are the values of timescales. A component's series are: for the
    group-mean component ('population'), one per clip, the clip's group mean minus the center; for the deviation
    component ('deviation'), one per slot whose animal_in_clip is True at every frame of the clip, that animal's
    deviation from the group mean (clip_group_mean_and_deviations). In the loaded data animal_in_clip is the same at
    every frame of a clip, so these are the slots with a cached state at some frame of the clip (fill_hidden_states).
    The inputs x of a series s are its filtered inputs (filtered_inputs): D = (B + 1) x d_hidden values per frame
    with the clip-mean filter, B x d_hidden without. The sums are accumulated on device in float64, batch_size series
    at a time (add_series_batch), and the statistics computed from them (component_moments). Asserts that the tap
    filters reach at most window_half frames, so that the tap filters' inputs at the window target's source frames do
    not reach beyond the clip.
    Inputs:
    hidden_states: the hidden states of each data file; dict {data file: dict with 'hidden' (the hidden state of each
      animal slot at each frame, gaps filled; (n_frames, n_slots, d_hidden) float32 array) and 'animal_in_clip'
      (whether each slot has an animal in the clip that the frame belongs to; (n_frames, n_slots) bool array)}
      (load_hidden_states)
    kernel: the weights of the tap filters at each frame offset -reach .. reach (bank_inputs); (B, 2 reach + 1) float
      array
    clip_mean: whether the bank has the clip-mean filter (bank_inputs); bool
    device: the torch device for the computation
    timescales: the targets' timescales and the values derived from them (target_timescales); dict
    clips: the indices of the clips to use in each data file; dict {data file: int array}. None (default): every
      clip.
    center: the overall group mean to subtract from the group mean; (d_hidden,) array. None (default): the overall
      group mean of the clips used (overall_group_mean).
    keep_cross: whether to also return the moments A of the inputs with the frame, window and clip_mean targets; bool,
      default False
    exact_series: whether to also return the sums from which the exact clip_series loss is computed; bool, default
      True. False skips the per-block input products (clip_series_blocks D x D matrices per component); it is for
      statistics used only by the closed-form start.
    batch_size: the number of series per batch; int, default STATS_BATCH
    Outputs:
    moments: the statistics of each component; dict {component: dict} for 'population' and 'deviation', each holding
      float64 numpy arrays and floats. E[...] is the mean over the component's series and over the frames named:
      'sigma': Sigma, the input covariance E[x(t) x(t)^T] over every frame; (D, D)
      'sigma_window': the same over the window target's source frames (the frames at least window_half frames from
        both ends of the clip); (D, D)
      'M_<target>' for each target in COMPONENT_TARGETS[component]: the products A A^T of the moments A of the inputs
        with the target, as follows; (D, D). For frame, A A^T with A = E[x(t) s(t)^T] over every frame. For window,
        the sum over tau = -window_half .. window_half of A(tau) A(tau)^T, with A(tau) = E[x(t) s(t + tau)^T] over
        the window target's source frames. For clip_mean, A A^T with A the mean over clips of the clip's mean input
        times its mean series value^T. For clip_series, the closed-form start's version for within_clip padding: the
        mean over the offsets tau of A(tau) A(tau)^T / ((clip_length - |tau|) E(tau)), with A(tau) and E(tau) as in
        'A_series' and 'E_series' below.
      'M_clip_series_zero_padded': the closed-form start's clip_series moment for zero_padded padding: the mean over
        the offsets tau of A(tau) A(tau)^T / (clip_length E_total); (D, D)
      'T_<target>' for each target in COMPONENT_TARGETS[component]: the target's variance V, by which the variance a
        decoder recovers is divided to give the fraction kept; float. For frame, E|s(t)|^2 over every frame; for
        window, E sum_tau |s(t + tau)|^2 over the window target's source frames; for clip_mean, the mean over clips
        of the squared norm of the clip's mean series value; for clip_series, 1, as its recovered variance is
        already a fraction.
      With exact_series, also the exact clip_series loss's sums CLIP_SERIES_EXACT_KEYS, each summed over a series'
      frames and averaged over series:
      'G_series' (G_j, the sum of x(t) x(t)^T over block j of clip_series_step frames; (clip_series_blocks, D, D)),
      'A_series' (A(tau), the sum of x(t) s(t + tau)^T over the frame pairs with both t and t + tau inside the clip,
      for each offset tau of clip_series_offsets; (n_offsets, D, d_hidden)), 'E_series' (E(tau), the sum of
      |s(t + tau)|^2 over the same pairs; (n_offsets,)) and 'E_total' (the sum of |s(t)|^2 over the clip; float),
      n_offsets being the number of clip_series_offsets. Offset tau's source frames are 0 .. clip_length - tau - 1
      for tau > 0 and -tau .. clip_length - 1 for tau < 0: whole blocks, so its input covariance is a sum of block
      G_j's (clip_series_block_ranges).
      With keep_cross, also the moments A of the frame, window and clip_mean targets described under 'M_<target>':
      'A_frame' ((D, d_hidden)), 'A_window' (one A(tau) per tau = -window_half .. window_half; (2 window_half + 1, D,
      d_hidden)) and, for the group-mean component, 'A_clip_mean' ((D, d_hidden)).
      Every (D, D) matrix (INPUT_MATRIX_KEYS), and each block of 'G_series', is symmetrized.
    used_center: the overall group mean subtracted from the group mean (center if given); (d_hidden,) float64 array
    n_series: the number of series of each component; dict {component: int}
    """
    # Check that the tap filters reach at most window_half frames, so that the inputs at the window target's source
    # frames do not reach beyond the clip
    assert (kernel.shape[1] - 1) // 2 <= timescales['window_half'], kernel.shape
    # Center the group mean by the given overall group mean, or by that of the clips used
    clip_length = timescales['clip_length']
    used_center = (overall_group_mean(hidden_states, clip_length, clips) if center is None
                   else np.asarray(center, np.float64))
    d_hidden = len(used_center)
    n_inputs = (len(kernel) + clip_mean) * d_hidden  # D
    sums = {component: new_series_sums(component, n_inputs, d_hidden, exact_series, device, timescales)
            for component in COMPONENT_TARGETS}
    # Add every series to its component's sums, batch_size series at a time, data file by data file
    for file_states, file_clips in data_file_clips(hidden_states, clip_length, clips):
        batches = {component: [] for component in COMPONENT_TARGETS}  # each component's series not yet in its sums
        for clip in file_clips:
            # The clip's series, each (clip_length, d_hidden): its centered group mean, and the deviation of each slot
            # with an animal in the clip
            centered, deviations, animals_in_clip = clip_group_mean_and_deviations(
                file_states['hidden'], file_states['animal_in_clip'], clip, clip_length, used_center)
            batches['population'].append(centered)
            batches['deviation'].extend(deviations[:, k] for k in np.where(animals_in_clip)[0])
            # Add each component's full batches to its sums
            for component, batch in batches.items():
                while len(batch) >= batch_size:
                    add_series_batch(sums[component], component, batch[:batch_size], kernel, clip_mean, device,
                                     exact_series, timescales)
                    del batch[:batch_size]
        # Add the data file's last, partial batches
        for component, batch in batches.items():
            if batch:
                add_series_batch(sums[component], component, batch, kernel, clip_mean, device, exact_series,
                                 timescales)
    # Divide each component's sums into its statistics
    moments = {component: component_moments(component_sums, component, exact_series, keep_cross, timescales)
               for component, component_sums in sums.items()}
    return moments, used_center, {component: component_sums['n_series'] for component, component_sums in sums.items()}


def released_labels(sequence_ids, dataset):
    """
    labels = released_labels(sequence_ids, dataset)
    Reads the labels released with UserTrain from the dataset's released labels file, for the frames of the given
    clips: one block of clip_length frames per clip, the blocks in the order of sequence_ids (the order of
    usertrain.npz's frames, when given its sequence ids). The labels are those of the file's vocabulary, in its order
    (for flies control, pC1dpublished1_newstim_offvson and perframe_aggression), each under its unique name
    (unique_names). The loss's label terms are computed from them (label_moments).
    Inputs:
    sequence_ids: the sequence id of each UserTrain clip (load_data_file_hidden_states); list of n_clips str
    dataset: the dataset record (load_dataset), whose released_labels_file is read; dict
    Outputs:
    labels: each released label's value at each frame: 0 or 1, NaN where the frame is not labeled; dict {label:
      (n_frames,) float64 array}, in the vocabulary's order, n_frames = n_clips x clip_length
    """
    release = np.load(dataset['released_labels_file'], allow_pickle=True).item()
    names = unique_names(list(release['vocabulary']))
    # (n_clips, n_vocabulary, clip_length)
    annotations = np.stack([np.asarray(release['sequences'][sequence_id]['annotations'], float)
                            for sequence_id in sequence_ids])
    # Take each label's row, with the clips' frames one after another; (n_clips clip_length,) per label
    return {name: annotations[:, row, :].reshape(-1) for row, name in enumerate(names)}


def balanced_targets(y):
    """
    targets, weights = balanced_targets(y)
    Converts class labels into +-1 targets, with class weights that balance the classes as sklearn's
    class_weight='balanced' does: a label's weight is n / (n_classes x the number of labels of its class), with n the
    number of labels and n_classes the number of distinct labels in y, so the weights of each class sum to
    n / n_classes. For 0/1 labels with both classes, the weights of each class sum to half the number of labels.
    label_moments uses it for the released labels, and ridge_fit for the probes of discrete tasks.
    Inputs:
    y: the labels, 0 or 1 for a binary task; (n,) array
    Outputs:
    targets: +1 where y == 1, -1 elsewhere; (n,) float64 array
    weights: each label's weight, n / (n_classes x the number of labels of its class); (n,) float64 array
    """
    classes, inverse, class_counts = np.unique(y, return_inverse=True, return_counts=True)
    weights = (len(y) / (len(classes) * class_counts))[inverse]
    return np.where(y == 1, 1.0, -1.0), weights


def usable_label_frames(usertrain_hidden_states, dataset):
    """
    task_frames, label_frames = usable_label_frames(usertrain_hidden_states, dataset)
    Finds, for each label released with UserTrain (released_labels), the usable UserTrain frames, and turns the label
    into a +-1 target with class weights that balance the two classes over the usable frames (balanced_targets). A
    frame is usable for a task when it is labeled, at least one animal is present, every animal present has a cached
    (not filled-in) state, and, for a label of the dataset's released_label_slots, the label's slot has an animal
    (for flies, slot 0 for perframe_aggression). Raises ValueError if released_label_slots names a label that the
    released labels file does not have, or if a task's usable frames do not include both classes (including when it
    has no usable frames).
    Inputs:
    usertrain_hidden_states: UserTrain's hidden states (load_data_file_hidden_states); dict with 'animal_in_clip',
      'cached' and 'sequence_ids'
    dataset: the dataset record (load_dataset), whose released_labels_file and released_label_slots are read; dict
    Outputs:
    task_frames: each task's usable frames, targets and weights; dict {task: dict} for each released label, in the
      released labels file's vocabulary order, with 'usable' (whether each frame is usable; (n_frames,) bool array),
      'target' (the +-1 target at each frame, NaN at the frames that are not usable; (n_frames,) float64 array) and
      'weight' (the class weight at each frame, 0 at the frames that are not usable; (n_frames,) float64 array)
    label_frames: each task's number of usable frames and how many of them are positive, in the same order; dict
      {task: {'frames': int, 'positive': int}}
    """
    animal_in_clip = usertrain_hidden_states['animal_in_clip']
    # each released label at each frame, NaN where unlabeled; {task: (n_frames,)}, in the vocabulary's order
    labels = released_labels(usertrain_hidden_states['sequence_ids'], dataset)
    # Check that every label of released_label_slots is a released label
    unknown = [task for task in dataset['released_label_slots'] if task not in labels]
    if unknown:
        raise ValueError(f"{dataset['config_file']}: released_label_slots names {', '.join(unknown)}, not among the "
                         f"labels of {dataset['released_labels_file']} ({', '.join(labels)})")
    # (n_frames,): an animal is present, and every animal of the clip has a cached state at the frame
    complete = animal_in_clip.any(1) & (usertrain_hidden_states['cached'] == animal_in_clip).all(1)
    # each task's usable frames, and its +-1 target and class weight at each frame (NaN and 0 at unusable frames)
    task_frames, label_frames = {}, {}
    for task, task_labels in labels.items():
        # Usable frames: labeled and complete, and for a label of released_label_slots also with an animal in the
        # label's slot
        usable = ~np.isnan(task_labels) & complete
        slot = dataset['released_label_slots'].get(task)
        if slot is not None:
            usable &= animal_in_clip[:, slot]
        n_usable, n_positive = int(usable.sum()), int(task_labels[usable].sum())  # labels are 0/1
        # Stop unless the usable frames hold both classes
        if n_positive == 0 or n_positive == n_usable:
            raise ValueError(f"label {task}: {n_usable} usable UserTrain frames, {n_positive} of them positive; the "
                             f"label moments need usable frames of both classes")
        # Turn the usable frames' labels into +-1 targets with balanced class weights, and place them at their frames
        target, weight = balanced_targets(task_labels[usable])
        frame_target = np.full(len(usable), np.nan)
        frame_weight = np.zeros(len(usable))
        frame_target[usable], frame_weight[usable] = target, weight
        task_frames[task] = {'usable': usable, 'target': frame_target, 'weight': frame_weight}
        label_frames[task] = {'frames': n_usable, 'positive': n_positive}
    return task_frames, label_frames


def label_moments(usertrain_hidden_states, kernel, clip_mean, center, device, dataset):
    """
    moments, label_frames = label_moments(usertrain_hidden_states, kernel, clip_mean, center, device, dataset)
    Computes the weighted moments of the filtered inputs with each label released with UserTrain, from which the
    loss's label terms are computed. They are weighted averages over each task's usable frames, with the task's +-1
    targets and balanced class weights (usable_label_frames). The features x are: for a label of the dataset's
    released_label_slots, which labels the animal in its slot, the filtered inputs of the group mean followed by the
    filtered inputs of that animal's deviation (2 D values per frame; for flies, perframe_aggression and the slot-0
    fly); for any other label, the filtered inputs of the group mean (D values). The filtered inputs are computed
    CLIP_BATCH clips at a time, skipping the batches without usable frames. Raises ValueError if released_label_slots
    names a label that is not released, or if a task's usable frames do not include both classes (including when it
    has no usable frames).
    Inputs:
    usertrain_hidden_states: UserTrain's hidden states (load_data_file_hidden_states); dict with 'hidden',
      'animal_in_clip', 'cached' and 'sequence_ids'
    kernel: the weights of the tap filters at each frame offset -reach .. reach (bank_inputs); (B, 2 reach + 1) float
      array
    clip_mean: whether the bank has the clip-mean filter (bank_inputs); bool
    center: UserTrain's overall group mean, subtracted from the group mean before filtering; (d_hidden,) float array
    device: the torch device for the computation
    dataset: the dataset record (load_dataset), whose clip_length, released_labels_file and released_label_slots are
      read; dict
    Outputs:
    moments: each task's weighted moments; dict {task: {'c', 'S'}} for each released label, in the order in which the
      tasks first have usable frames (clip batch by clip batch, and in the vocabulary's order within a batch), float64
      numpy arrays: 'c', the weighted covariance of x with the +-1 target ((D,) or (2 D,)); 'S', the weighted
      covariance of x, symmetrized ((D, D) or (2 D, 2 D))
    label_frames: each task's number of usable frames and how many of them are positive (usable_label_frames), in the
      released labels file's vocabulary order; dict {task: {'frames': int, 'positive': int}}
    """
    task_frames, label_frames = usable_label_frames(usertrain_hidden_states, dataset)
    hidden, animal_in_clip = usertrain_hidden_states['hidden'], usertrain_hidden_states['animal_in_clip']
    clip_length = dataset['clip_length']
    # each task's slot whose animal's deviation inputs follow the group-mean inputs in its features (None: the
    # group-mean inputs alone), and the slots that some task has
    task_slots = {task: dataset['released_label_slots'].get(task) for task in task_frames}
    slots = sorted({slot for slot in task_slots.values() if slot is not None})
    sums = {}  # weighted sums of each task, in the order the tasks first have usable frames
    n_clips = len(hidden) // clip_length
    # Add up each task's weighted sums over its usable frames, CLIP_BATCH clips at a time
    for start in range(0, n_clips, CLIP_BATCH):
        clips = range(start, min(start + CLIP_BATCH, n_clips))
        rows = clip_rows(start, clip_length, len(clips))  # the batch's frames
        n_rows = len(clips) * clip_length
        # Skip the batches with no usable frame of any task
        if not any(frames['usable'][rows].any() for frames in task_frames.values()):
            continue
        # Compute the features at every frame of the batch: the filtered inputs of each clip's centered group mean
        # (x_group_mean), and, for each slot of a task, the same followed by those of the slot's deviation
        # (x_with_slot)
        series = [clip_group_mean_and_deviations(hidden, animal_in_clip, c, clip_length, center) for c in clips]
        group_means = torch.as_tensor(np.stack([group_mean for group_mean, _, _ in series]), device=device)
        # {slot: (n_clips in batch, clip_length, d_hidden) float32}: the deviations of the slot's animal
        slot_deviations = {slot: torch.as_tensor(np.stack([deviations[:, slot] for _, deviations, _ in series]),
                                                 device=device) for slot in slots}
        x_group_mean = filtered_inputs(group_means, kernel, device, clip_mean).reshape(n_rows, -1)  # (n_rows, D)
        # each slot's animal's features: the group-mean inputs, then its deviation's inputs; {slot: (n_rows, 2 D)}
        x_with_slot = {slot: torch.cat([x_group_mean, filtered_inputs(slot_deviations[slot], kernel, device,
                                                                      clip_mean).reshape(n_rows, -1)], dim=1)
                       for slot in slots}
        # Add each task's weighted sums over the batch's usable frames, with its class weights w and +-1 targets y:
        # the sums of w, w x, w y, w x y and w x x^T
        for task, frames in task_frames.items():
            usable = frames['usable'][rows]
            if not usable.any():
                continue
            index = torch.as_tensor(np.where(usable)[0], device=device)
            task_x = x_group_mean if task_slots[task] is None else x_with_slot[task_slots[task]]
            x = task_x[index].double()  # (n_usable, D or 2 D)
            w = torch.as_tensor(frames['weight'][rows][usable], device=device)  # (n_usable,)
            y = torch.as_tensor(frames['target'][rows][usable], device=device)
            task_sums = sums.setdefault(task, {'w': 0.0, 'wx': 0.0, 'wy': 0.0, 'wxy': 0.0, 'wxx': 0.0})
            task_sums['w'] += w.sum()
            task_sums['wx'] += w @ x
            task_sums['wy'] += w @ y
            task_sums['wxy'] += x.T @ (w * y)
            task_sums['wxx'] += (x.T * w) @ x
    # Turn each task's sums into weighted covariances around the weighted means, with E_w the weighted mean over the
    # task's usable frames: c = E_w[x y] - E_w[x] E_w[y] and S = E_w[x x^T] - E_w[x] E_w[x]^T, symmetrized
    moments = {}
    for task, task_sums in sums.items():
        x_mean, y_mean = task_sums['wx'] / task_sums['w'], task_sums['wy'] / task_sums['w']
        c = task_sums['wxy'] / task_sums['w'] - x_mean * y_mean
        S = task_sums['wxx'] / task_sums['w'] - torch.outer(x_mean, x_mean)
        moments[task] = {'c': c.cpu().numpy(), 'S': ((S + S.T) / 2).cpu().numpy()}
    return moments, label_frames


def compute_stats(bank_name, submission_hidden_states, usertrain_hidden_states, device, dataset, timescales):
    """
    stats, info = compute_stats(bank_name, submission_hidden_states, usertrain_hidden_states, device, dataset,
      timescales)
    Computes every statistic that fitting with one filter bank needs: the reconstruction moments of each component
    (reconstruction_moments) on SubmissionTrain, Test 1 and Test 2 together ('eval') and on UserTrain ('user'), the
    label moments on UserTrain (label_moments), the overall group means, and the format version
    STATS_FORMAT_VERSION. The 'user' statistics leave out the exact clip_series loss's sums (CLIP_SERIES_EXACT_KEYS):
    the exact loss is computed on 'eval' only, so they are not computed for 'user'. Each data's group mean is
    centered by that data's own overall group mean; the label moments use UserTrain's. Prints progress lines with the
    elapsed time.
    Inputs:
    bank_name: the filter bank's name (parse_bank_name); str
    submission_hidden_states: the hidden states of SubmissionTrain, Test 1 and Test 2 (load_hidden_states); dict
      {data file: load_data_file_hidden_states' dict} for SUBMISSION_DATA_FILES
    usertrain_hidden_states: UserTrain's hidden states (load_hidden_states); dict {USERTRAIN_DATA_FILE:
      load_data_file_hidden_states' dict}
    device: the torch device for the computation
    dataset: the dataset record (load_dataset), which gives the clip length and the released labels; dict
    timescales: the targets' timescales and the values derived from them (target_timescales); dict
    Outputs:
    stats: the statistics, nested (flatten_stats gives the flat keys of the saved file); dict with
      'version': STATS_FORMAT_VERSION
      'eval' and 'user' (the data names): each a dict with 'population_mean' (the data's overall group mean;
        (d_hidden,) float64 array), 'population' and 'deviation' (reconstruction_moments' moments[component]; dict
        {key: value}; no CLIP_SERIES_EXACT_KEYS for 'user')
      'task': label_moments' moments; dict {task: {'c', 'S'}} for each released label
    info: a description of the statistics, which run_fit saves (with the layer and the hidden-states directory added) as
      stats_<bank>.json; dict with 'bank' (bank_name), 'n_filters' (the number of filters: B + 1 with the clip-mean
      filter, B without), 'version' (STATS_FORMAT_VERSION), 'series_step' (the clip_series step of timescales),
      'series_offsets' (its clip_series offsets, as a list), 'clip_length' and 'window_half' (those of timescales),
      'bank_definition' (the bank's definition, parse_bank_name), 'eval_series' and 'user_series'
      (the number of series of each component; {component: int}), 'label_frames' (label_moments' numbers of usable
      and positive frames of each task) and 'released_tasks' (the released labels, in the released labels file's
      vocabulary order; list of str)
    """
    t0 = time.time()
    kernel, clip_mean = bank_inputs(bank_name)
    stats = {'version': STATS_FORMAT_VERSION}
    info = {'bank': bank_name, 'n_filters': len(kernel) + clip_mean, 'version': STATS_FORMAT_VERSION,
            'series_step': timescales['clip_series_step'],
            'series_offsets': timescales['clip_series_offsets'].tolist(), 'clip_length': timescales['clip_length'],
            'window_half': timescales['window_half'], 'bank_definition': parse_bank_name(bank_name)}
    # Compute the reconstruction moments of SubmissionTrain/Test ('eval', with the exact clip_series loss's sums) and
    # of UserTrain ('user', without them), each data's group mean centered by its own overall group mean
    data_hidden_states = {'eval': submission_hidden_states, 'user': usertrain_hidden_states}
    for data_name, hidden_states in data_hidden_states.items():
        moments, center, info[f'{data_name}_series'] = reconstruction_moments(
            hidden_states, kernel, clip_mean, device, timescales, exact_series=data_name == 'eval')
        stats[data_name] = {'population_mean': center, **moments}
        print(f"{bank_name}: {data_name} reconstruction moments ({time.time() - t0:.0f}s)", flush=True)
    # Compute the label moments on UserTrain, its group mean centered by UserTrain's overall group mean, and record
    # the released labels in the vocabulary's order, the order of label_frames, for the fit (released_task_names)
    stats['task'], info['label_frames'] = label_moments(usertrain_hidden_states[USERTRAIN_DATA_FILE], kernel,
                                                        clip_mean, stats['user']['population_mean'], device, dataset)
    info['released_tasks'] = list(info['label_frames'])
    print(f"{bank_name}: label moments {info['label_frames']} ({time.time() - t0:.0f}s)", flush=True)
    return stats, info


def released_task_names(info):
    """
    tasks = released_task_names(info)
    Gives the labels released with UserTrain of saved or computed statistics, in the released labels file's
    vocabulary order, from the statistics' description (compute_stats' info, saved as stats_<bank>.json). A
    description with 'released_tasks' gives them there. A description without it gives them as the keys of its
    'label_frames', which such files list in the vocabulary's order (for flies control,
    pC1dpublished1_newstim_offvson, perframe_aggression). The fit takes the released labels, and their order, from
    here, so that it does not read the released labels file.
    Inputs:
    info: the statistics' description (compute_stats, bank_statistics); dict with 'label_frames'
    Outputs:
    tasks: the released labels; list of str
    """
    return list(info.get('released_tasks', info['label_frames']))


def label_feature_slots(info, dataset):
    """
    feature_slots = label_feature_slots(info, dataset)
    Lists the features of each released label's head in the loss (module docstring, Math): for a label of the
    dataset's released_label_slots, the slot whose animal's deviation inputs follow the group-mean inputs (for flies,
    slot 0 for perframe_aggression); for any other label, None (the group-mean inputs alone).
    Inputs:
    info: the statistics' description (compute_stats, bank_statistics), which gives the released labels
      (released_task_names); dict
    dataset: the dataset record (load_dataset), whose released_label_slots is read; dict
    Outputs:
    feature_slots: each released label's slot, or None, in the released labels file's vocabulary order; dict {task:
      int or None}
    """
    return {task: dataset['released_label_slots'].get(task) for task in released_task_names(info)}


def flatten_stats(stats, prefix=''):
    """
    flat = flatten_stats(stats, prefix='')
    Flattens the nested statistics (compute_stats) into the flat dict that is saved as stats_<bank>.npz: each value
    gets the key path that leads to it, the levels joined by STATS_KEY_SEPARATOR (e.g. stats['eval']['population']
    ['sigma'] -> 'eval/population/sigma', stats['task']['control']['c'] -> 'task/control/c'). unflatten_stats undoes
    it.
    Inputs:
    stats: the statistics, or one level of them; dict whose values are dicts or arrays and numbers
    prefix: the key path of this level, ending in STATS_KEY_SEPARATOR; str, default '' (the top level)
    Outputs:
    flat: the values, by flat key, in the order of the nested dicts; dict {str: array or number}
    """
    flat = {}
    for key, value in stats.items():
        if isinstance(value, dict):
            flat.update(flatten_stats(value, prefix + key + STATS_KEY_SEPARATOR))
        else:
            flat[prefix + key] = value
    return flat


def unflatten_stats(flat):
    """
    stats = unflatten_stats(flat)
    Rebuilds the nested statistics from the flat dict saved as stats_<bank>.npz (flatten_stats), splitting each key at
    STATS_KEY_SEPARATOR (e.g. 'eval/population/sigma' -> stats['eval']['population']['sigma']).
    Inputs:
    flat: the saved statistics, by flat key; dict {str: array}
    Outputs:
    stats: the nested statistics, with the layout of compute_stats' stats; dict
    """
    stats = {}
    for key, value in flat.items():
        # Walk down the key's levels, creating the nested dicts that are missing, and store the value under its name
        *levels, name = key.split(STATS_KEY_SEPARATOR)
        node = stats
        for level in levels:
            node = node.setdefault(level, {})
        node[name] = value
    return stats


# ---------------------------------------------------------------------------------------------------------------------
# Optimization (step 5): fitting one setting's projections
# ---------------------------------------------------------------------------------------------------------------------

# the group weight omega_s: the group-mean component's weight in the frame, window and clip_series targets; a setting
# with this group weight has no group suffix in its name
DEFAULT_GROUP_WEIGHT = 0.5
CLIP_SERIES_PADDINGS = ['within_clip', 'zero_padded']  # the clip_series versions (module docstring, Math)
# each target's input covariance (clip_series: the closed-form start's; the exact loss uses each offset's)
SIGMA_KEYS = {'frame': 'sigma', 'window': 'sigma_window', 'clip_series': 'sigma', 'clip_mean': 'sigma'}
INPUT_FLOOR = 1e-6  # kept directions: SubmissionTrain/Test's Sigma's eigenvectors, eigenvalue above this x the largest
EIGENVALUE_FLOOR = 1e-10  # closed-form start: eigenvalues of Sigma below this fraction of the largest are raised to it
TOLERANCE = 1e-12  # refinement stops when a round lowers the loss by less than this
# L-BFGS minimizes LOSS_SCALE x the loss: its stopping tolerances are absolute, and the loss is very flat along
# rotations between projection vectors of small variance (the eigenvalues at the cut are a fraction of a percent of
# the total), so unscaled it stops about 1e-2 (principal-angle sine) away from the optimum, and scaled about 1e-5
LOSS_SCALE = 1e4
LBFGS_HISTORY_SIZE = 20  # the number of past updates L-BFGS keeps
LBFGS_TOLERANCE_GRAD = 1e-10  # L-BFGS stops a round when no gradient entry is larger than this (absolute)
LBFGS_TOLERANCE_CHANGE = 1e-14  # L-BFGS stops a round when the loss or the parameters change by less than this
VALID_TOLERANCE = 1e-6  # a fraction kept or R^2 above 1 + this marks a fit invalid


def n_shared_dims(dims_per_animal, dataset):
    """
    n_shared = n_shared_dims(dims_per_animal, dataset)
    Computes the number of group-mean (shared) dims of the embedding, given the number of dims of each animal's block:
    embedding_dims - n_blocks * dims_per_animal (for flies, 256 - 10 * dims_per_animal). The embedding stores
    n_blocks = n_slots - 1 per-animal blocks (slots 0 .. n_slots - 2); the block of the last slot is not stored, as
    it is minus the sum of the others.
    Inputs:
    dims_per_animal: the number of dims in each animal's block of the embedding (m); int or float
    dataset: the dataset record (load_dataset), whose embedding_dims and n_blocks are read; dict
    Outputs:
    n_shared: the number of group-mean dims (S); int or float, the type of dims_per_animal
    """
    return dataset['embedding_dims'] - dataset['n_blocks'] * dims_per_animal


def check_setting(dims_per_animal, lam, dataset):
    """
    check_setting(dims_per_animal, lam, dataset)
    Checks that a setting's dims per animal and lambda can be fit: raises ValueError if dims_per_animal is negative,
    if it leaves the group-mean component no dims (n_shared_dims at most 0), or if it is 0 while lambda is positive
    and the dataset has released labels about one animal (released_label_slots), whose label heads need that
    animal's deviation dims.
    Inputs:
    dims_per_animal: the number of dims in each animal's block of the embedding (m); int
    lam: lambda, the weight of the label term in the loss; float
    dataset: the dataset record (load_dataset); dict
    """
    n_shared = n_shared_dims(dims_per_animal, dataset)
    if dims_per_animal < 0 or n_shared <= 0:
        raise ValueError(f"{dims_per_animal} dims per animal: expected at least 0, leaving the group mean at least "
                         f"one of the {dataset['embedding_dims']} dims (it leaves {n_shared})")
    if dims_per_animal == 0 and lam > 0 and dataset['released_label_slots']:
        raise ValueError(f"0 dims per animal with lambda {lam:g}: the label heads of "
                         f"{', '.join(dataset['released_label_slots'])} (released_label_slots) need their animal's "
                         f"deviation dims")


def group_weight_matters(lam, clip_mean_weight):
    """
    matters = group_weight_matters(lam, clip_mean_weight)
    Checks whether a setting's group weight omega_s can change which projections minimize its loss. With lambda 0
    and a clip_mean weight of 0, the loss is omega_s times a function of the group-mean projection plus
    (1 - omega_s) times a function of the deviation projection, so every group weight between 0 and 1 gives the same
    projections. With a positive lambda or a positive clip_mean weight, the two components' projections enter terms
    together, and the group weight can change them.
    Inputs:
    lam: lambda, the weight of the supervised label term in the loss; float
    clip_mean_weight: the weight of the clip_mean reconstruction target (M); float
    Outputs:
    matters: True if the group weight can change the fit, False if it cannot; bool
    """
    return lam > 0 or clip_mean_weight > 0


def drop_nonvarying_directions(stats, feature_slots):
    """
    kept_directions, reduced_stats = drop_nonvarying_directions(stats, feature_slots)
    Drops, for each component, the input directions along which the inputs almost do not vary, and rewrites the
    statistics in the directions that are kept, so that the fit works with r_component instead of D inputs per
    component and its linear solves stay well conditioned. The kept directions V of a component are the eigenvectors
    of its SubmissionTrain/Test input second-moment matrix (stats['eval'][component]['sigma']) whose eigenvalues are
    above INPUT_FLOOR times the largest. Consecutive frames' states are nearly identical, so the inputs have almost
    no variance along the other directions, and the fraction kept along them is numerically meaningless.
    With V a component's kept directions:
    - for 'eval' and 'user', the input x input matrices X (INPUT_MATRIX_KEYS: 'sigma', 'sigma_window', 'M_<target>',
      'M_clip_series_zero_padded') become V^T X V;
    - for 'eval', the clip_series block sums G_j become V^T G_j V, and the moments A(tau) of the inputs with the
      target become V^T A(tau);
    - the label moments become V^T c and V^T S V: for a label whose features are the group-mean inputs (feature slot
      None; for flies control and pC1dpublished1_newstim_offvson), with the group-mean component's V; for a label
      whose features are the group-mean inputs followed by one slot's deviation inputs (for flies
      perframe_aggression), with the block-diagonal matrix of the two components' V.
    The other entries (the variances 'T_<target>', 'E_series', 'E_total', the overall group means, 'version') are
    copied unchanged.
    Inputs:
    stats: the statistics (compute_stats), with every key above, and the CLIP_SERIES_EXACT_KEYS for 'eval'; nested
      dict
    feature_slots: each released label's feature slot, the labels in the order of the released labels file's
      vocabulary (label_feature_slots); dict {task: int or None}
    Outputs:
    kept_directions: each component's kept directions V, as orthonormal columns; dict {component: (D, r_component)
      float64 array}, r_component the number of eigenvalues kept. fit_setting maps the fitted projections back to the
      full inputs with them.
    reduced_stats: the statistics in the kept directions, with the same nested keys as stats, and its 'task' labels
      in the order of feature_slots; dict. The matrices above become (r_component, r_component),
      ['eval'][component]['G_series'] (n_blocks, r_component, r_component), ['eval'][component]['A_series']
      (n_offsets, r_component, d_hidden), ['task'][task]['c'] (r_s,) or (r_s + r_f,), and ['task'][task]['S'] square
      of that size, with r_s and r_f the numbers of kept directions of the group-mean and deviation components, and
      n_blocks and n_offsets the numbers of clip_series blocks and offsets (reconstruction_moments). stats itself is
      not modified.
    """
    # Find each component's kept directions: the eigenvectors of its SubmissionTrain/Test input covariance whose
    # eigenvalues are above INPUT_FLOOR times the largest
    kept_directions = {}
    for component in COMPONENT_TARGETS:
        # ascending eigenvalues; eigenvectors (D, D)
        eigenvalues, eigenvectors = np.linalg.eigh(stats['eval'][component]['sigma'])
        kept_directions[component] = eigenvectors[:, eigenvalues > INPUT_FLOOR * eigenvalues.max()]  # (D, r)
    # Rewrite the input x input matrices (INPUT_MATRIX_KEYS) of 'eval' and 'user' as V^T X V, in new dicts at each
    # level, so that stats is not modified; the other entries are copied unchanged
    reduced_stats = dict(stats)
    for data_name in ('eval', 'user'):
        reduced_stats[data_name] = dict(stats[data_name])
        for component, V in kept_directions.items():
            moments = stats[data_name][component]
            reduced_stats[data_name][component] = {**moments, **{key: V.T @ moments[key] @ V
                                                                 for key in INPUT_MATRIX_KEYS[component]}}
    # Rewrite the exact clip_series sums of 'eval' that have an input dimension: the block sums G_j on both sides,
    # and the moments A(tau) of the inputs with the target on the input side. The target variances E stay as they are
    for component, V in kept_directions.items():
        reduced_stats['eval'][component]['G_series'] = V.T @ stats['eval'][component]['G_series'] @ V  # (blocks, r, r)
        # (n_offsets, r, d_hidden)
        reduced_stats['eval'][component]['A_series'] = V.T @ stats['eval'][component]['A_series']
    # Rewrite the label moments with the kept directions of the label's features: the group-mean component's for a
    # label whose features are the group-mean inputs, and the block-diagonal matrix of the two components' for a label
    # whose features are the group-mean inputs followed by one slot's deviation inputs
    V_group_mean, V_deviation = kept_directions['population'], kept_directions['deviation']
    joint = np.block([[V_group_mean, np.zeros((len(V_group_mean), V_deviation.shape[1]))],
                      [np.zeros((len(V_deviation), V_group_mean.shape[1])), V_deviation]])  # (2 D, r_s + r_f)
    reduced_stats['task'] = {}
    for task, slot in feature_slots.items():
        V = V_group_mean if slot is None else joint
        reduced_stats['task'][task] = {'c': V.T @ stats['task'][task]['c'], 'S': V.T @ stats['task'][task]['S'] @ V}
    return kept_directions, reduced_stats


def closed_form(sigma, weighted_moments, task_vectors, n_out, lam, label_ridge, n_labels):
    """
    projection = closed_form(sigma, weighted_moments, task_vectors, n_out, lam, label_ridge, n_labels)
    Computes the closed-form start of one component's projection. It approximates the loss by measuring every term
    with one input covariance, sigma (the window target's own input covariance, sigma_window, is replaced by sigma),
    which makes the fit one eigenproblem. It maximizes
      (1 - lambda) sum_k scale_k tr(U^T sigma^-1/2 M_k sigma^-1/2 U) + lambda / J sum_j |U^T sigma^1/2 beta_j|^2
    over the D x n_out matrices U with orthonormal columns, and returns the projection sigma^-1/2 U. The maximizing U
    is the top n_out eigenvectors of the symmetrized matrix of this trace form. D is the number of inputs
    (r_component when fit_setting calls it in the kept directions). beta_j = (sigma + rho I)^-1 c_j is the ridge
    regression weight vector of task vector c_j, with rho = label_ridge x the mean eigenvalue of sigma. Everywhere
    here, sigma's eigenvalues below EIGENVALUE_FLOOR x the largest are raised to that floor. The label term's divisor
    J is n_labels, the number of released labels, whatever the number of task vectors given.
    Inputs:
    sigma: the component's input covariance; (D, D) float64 array
    weighted_moments: the reconstruction targets' terms; list of dicts, one per target k, with 'moment' (M_k, the
      target's second moment, reconstruction_moments; (D, D) array) and 'scale' (scale_k, the target's weight omega_k
      times the component's weight, divided by the component's variance V_k, component_scales; float)
    task_vectors: the covariances c_j of the inputs with each task's +-1 label (label_moments); list of (D,) arrays
    n_out: the number of projection vectors, at least 1; int
    lam: lambda, the weight of the label term; float
    label_ridge: the ridge penalty, relative to the mean eigenvalue of sigma; float
    n_labels: the number of released labels, J; int
    Outputs:
    projection: the component's projection, sigma^-1/2 U; (D, n_out) float64 array
    """
    # Raise sigma's small eigenvalues to the floor, so that sigma^-1/2 stays bounded, and form sigma^-1/2 and the
    # label heads' ridge strength from the floored eigenvalues
    eigenvalues, Q = np.linalg.eigh(sigma)
    eigenvalues = np.maximum(eigenvalues, EIGENVALUE_FLOOR * eigenvalues.max())
    root = np.sqrt(eigenvalues)
    inverse_root = (Q / root) @ Q.T  # sigma^-1/2; (D, D)
    ridge = label_ridge * eigenvalues.mean()  # rho
    # the symmetric matrix of the trace form, whose top eigenvectors are U; (D, D). The sum starts from a matrix of
    # zeros, so that it is a matrix even when no target has a nonzero weight
    trace_form = sum((term['scale'] * inverse_root @ term['moment'] @ inverse_root for term in weighted_moments),
                     np.zeros_like(sigma)) * (1 - lam)
    # Add each task's label term, lambda / J |U^T sigma^1/2 beta_j|^2, as the rank-one matrix
    # lambda / J (sigma^1/2 beta_j) (sigma^1/2 beta_j)^T
    for c in task_vectors:
        whitened_beta = Q @ (root / (eigenvalues + ridge) * (Q.T @ c))  # sigma^1/2 beta_j; (D,)
        trace_form = trace_form + lam / n_labels * np.outer(whitened_beta, whitened_beta)
    # Take the top n_out eigenvectors as U (eigh sorts the eigenvalues in ascending order, and reads one triangle
    # only, so the matrix, symmetric up to rounding, is symmetrized first), and map U back to the projection
    U = np.linalg.eigh((trace_form + trace_form.T) / 2)[1][:, ::-1][:, :n_out]  # (D, n_out)
    return inverse_root @ U


def component_scales(stats, data_name, group_weight):
    """
    scales = component_scales(stats, data_name, group_weight)
    Computes each component's scale in each of its targets: the component's weight in the target (component_weight)
    divided by the component's variance V (the statistic 'T_<target>'). A component's recovered variance times its
    scale is its contribution to the target's fraction kept, so each component counts as the fraction of its own
    variance kept, weighted: in a target with both components (frame, window, clip_series), by group_weight
    (omega_s) for the group-mean component and by 1 - omega_s for the deviation component; in a target with one
    component (clip_mean), by 1. For clip_series, V is 1, since its recovered variance is already a fraction (the
    mean over offsets of each offset's fraction).
    Inputs:
    stats: the statistics (compute_stats or drop_nonvarying_directions), with
      stats[data_name][component]['T_<target>']; nested dict
    data_name: the data whose variances are used: 'eval' (SubmissionTrain, Test 1 and Test 2) or 'user' (UserTrain);
      str
    group_weight: the group-mean component's weight omega_s; float
    Outputs:
    scales: each component's scale in each of its targets; dict {component: {target: float}} for the targets in
      COMPONENT_TARGETS[component]
    """
    return {component: {t: component_weight(component, t, group_weight) / float(stats[data_name][component][f'T_{t}'])
                        for t in targets}
            for component, targets in COMPONENT_TARGETS.items()}


def component_weight(component, target, group_weight):
    """
    weight = component_weight(component, target, group_weight)
    Gives a component's weight within a reconstruction target. In a target with both components (frame, window,
    clip_series): group_weight (omega_s) for the group-mean component and 1 - omega_s for the deviation component.
    In a target with one component (clip_mean, which has the group-mean component only): 1.
    Inputs:
    component: the component, 'population' (the group-mean dims) or 'deviation' (each animal's dims); str
    target: the reconstruction target, one of TARGETS; str
    group_weight: the group-mean component's weight omega_s; float
    Outputs:
    weight: the component's weight in the target; float
    """
    if target not in COMPONENT_TARGETS['deviation']:  # a target of the group-mean component only
        return 1.0
    return group_weight if component == 'population' else 1 - group_weight


def clip_series_block_ranges(timescales):
    """
    first, end = clip_series_block_ranges(timescales)
    Finds, for each clip_series offset tau (in the order of the clip_series_offsets of timescales), the blocks of
    clip_series_step frames that hold its source frames (the frames t with t + tau inside the clip), as block indices
    first .. end - 1. With L = clip_length, for tau > 0 the source frames are 0 .. L - tau - 1, which are blocks
    0 .. (L - tau) / clip_series_step - 1; for tau < 0, they are -tau .. L - 1, which are blocks
    -tau / clip_series_step .. clip_series_blocks - 1. For within_clip padding, the exact clip_series loss sums the
    block input covariances over each offset's blocks (exact_problem's clip_series_fraction).
    Inputs:
    timescales: the targets' timescales and the values derived from them (target_timescales), whose clip_length,
      clip_series_step, clip_series_blocks and clip_series_offsets are read; dict
    Outputs:
    first: each offset's first block; (n_offsets,) int64 array
    end: one past each offset's last block; (n_offsets,) int64 array
    """
    offsets, step = timescales['clip_series_offsets'], timescales['clip_series_step']
    first = np.where(offsets > 0, 0, -offsets // step)
    end = np.where(offsets > 0, (timescales['clip_length'] - offsets) // step, timescales['clip_series_blocks'])
    return first, end


def ridge_head_r2(projection, head):
    """
    r2 = ridge_head_r2(projection, head)
    Computes a label head's R^2 at its ridge optimum, given the projection of its features: b^T (W^T S_ridge W)^-1 b
    with b = W^T c, W the projection, S_ridge the features' covariance with the ridge penalty added, and c their
    covariance with the +-1 label. 1 - R^2 is the label's term in the loss (module docstring, Math).
    Inputs:
    projection: the projection W applied to the label's features (the group-mean projection, or for a label of
      released_label_slots the block-diagonal of the group-mean and deviation projections); (n, k) float64 torch
      tensor
    head: the label's statistics; dict with 'S_ridge' ((n, n) float64 torch tensor) and 'c' ((n,) float64 torch
      tensor)
    Outputs:
    r2: the head's R^2 with the ridge penalty; scalar float64 torch tensor
    """
    b = projection.T @ head['c']  # (k,)
    return b @ torch.linalg.solve(projection.T @ head['S_ridge'] @ projection, b)


def exact_problem(stats, weights, lam, label_ridge, device, timescales, feature_slots,
                  group_weight=DEFAULT_GROUP_WEIGHT, padding='within_clip'):
    """
    loss, terms = exact_problem(stats, weights, lam, label_ridge, device, timescales, feature_slots,
      group_weight=DEFAULT_GROUP_WEIGHT, padding='within_clip')
    Builds the exact loss (module docstring, Math) from the SubmissionTrain/Test statistics (stats['eval']) and the
    label moments (stats['task']), as a function of the projections of the two components:
    W_s = projections['population'] (r_s, S) for the group-mean dims and W_f = projections['deviation']
    (r_f, dims_per_animal) for each animal's dims, float64 torch tensors on device in the statistics' input
    coordinates (the kept directions, for drop_nonvarying_directions output). S is the number of group-mean dims, and
    r_s and r_f the numbers of inputs of the two components. The loss is
      (1 - lambda) sum_k omega_k (1 - kept_k) + lambda x the mean over the released labels of (1 - R^2_ridge),
    with omega_k target k's weight and kept_k its fraction kept: the sum over the target's components of the
    component's recovered variance (recovered_variance) times the component's scale (component_scales, on the 'eval'
    variances). A projection with no vectors (dims_per_animal = 0) recovers none of its component's variance, so
    its component adds 0 to every fraction kept. Each task's head is a ridge regression of the task's +-1 target on
    the projected inputs, with the penalty rho = label_ridge x the mean eigenvalue of the task's input covariance
    S_task (stats['task'][task]['S']) added to S_task before projection. Its R^2_ridge is
    b^T (W^T (S_task + rho I) W)^-1 b, with b = W^T c_task and c_task = stats['task'][task]['c']. The head of a label
    with a feature slot (for flies perframe_aggression) uses the block-diagonal projection of W_s and W_f, as its
    features are the group-mean inputs followed by that slot's deviation inputs; the other heads use W_s. Asserts
    that padding is one of CLIP_SERIES_PADDINGS.
    Inputs:
    stats: the statistics (drop_nonvarying_directions or compute_stats output), nested, with the 'eval'
      CLIP_SERIES_EXACT_KEYS and stats['task'][task] for each task of feature_slots; dict
    weights: the weight omega_k of each reconstruction target, normalized to sum 1; dict {target: float} for every
      target of TARGETS
    lam: lambda, the weight of the label term; float
    label_ridge: the label heads' ridge penalty, relative to the mean eigenvalue of S_task; float
    device: the torch device for the statistics' tensors
    timescales: the targets' timescales and the values derived from them (target_timescales), which give the
      clip_series blocks (clip_series_block_ranges); dict
    feature_slots: each released label's feature slot, the labels in the order of the released labels file's
      vocabulary (label_feature_slots); dict {task: int or None}
    group_weight: the group-mean component's weight omega_s in the targets with both components (component_scales);
      float, default DEFAULT_GROUP_WEIGHT
    padding: the clip_series version, one of CLIP_SERIES_PADDINGS (module docstring, Math); str, default
      'within_clip'
    Outputs:
    loss: the loss as a function of the projections; function loss(projections) -> scalar float64 torch tensor,
      projections a dict {'population': W_s, 'deviation': W_f}
    terms: the loss's terms as a function of the projections; function terms(projections) -> (kept_fraction, r2s),
      with kept_fraction each target's fraction kept ({target: scalar tensor kept_k}) and r2s each task head's
      R^2_ridge ({task: scalar tensor}, in the order of feature_slots)
    """
    assert padding in CLIP_SERIES_PADDINGS, padding

    def tensor(a):
        """Converts the array a to a float64 torch tensor on exact_problem's device."""
        return torch.as_tensor(np.asarray(a, np.float64), device=device)

    # each component's input matrices and exact clip_series sums, as tensors on device, and E_total as a float (the
    # closed-form start's clip_series M's are not used)
    tensor_keys = {component: [key for key in INPUT_MATRIX_KEYS[component]
                               if key not in CLIP_SERIES_START_KEYS.values()] + ['G_series', 'A_series', 'E_series']
                   for component in COMPONENT_TARGETS}
    component_stats = {component: {key: tensor(stats['eval'][component][key]) for key in keys}
                       for component, keys in tensor_keys.items()}
    for component in COMPONENT_TARGETS:
        component_stats[component]['E_total'] = float(stats['eval'][component]['E_total'])
    # Get each component's scale in each of its targets, from the 'eval' variances, and each clip_series offset's
    # source blocks first .. end - 1, as tensors on device for indexing the block sums
    scales = component_scales(stats, 'eval', group_weight)
    first, end = (torch.as_tensor(a, device=device) for a in clip_series_block_ranges(timescales))

    # each task head's input covariance S with the ridge penalty added, S + label_ridge x (mean eigenvalue of S) x I,
    # and its features' covariance c with the label
    heads = {}
    for task in feature_slots:
        S = stats['task'][task]['S']  # (n, n)
        heads[task] = {'S_ridge': tensor(S + label_ridge * np.trace(S) / len(S) * np.eye(len(S))),
                       'c': tensor(stats['task'][task]['c'])}
    some_head_has_slot = any(slot is not None for slot in feature_slots.values())

    def recovered_variance(W, component, target):
        """Computes the variance of one component of a target that a linear decoder recovers from the inputs
        projected by W ((r_component, k) tensor): tr((W^T Sigma W)^-1 W^T M W) with the target's own statistics, or,
        for clip_series, the fraction kept (clip_series_fraction); 0 for a W with no columns, which keeps nothing.
        Uses exact_problem's component_stats and device."""
        if W.shape[1] == 0:
            return torch.zeros((), dtype=torch.float64, device=device)
        P = component_stats[component]
        if target == 'clip_series':
            return clip_series_fraction(W, P)
        return torch.trace(torch.linalg.solve(W.T @ P[SIGMA_KEYS[target]] @ W, W.T @ P[f'M_{target}'] @ W))

    def clip_series_fraction(W, P):
        """Computes clip_series' fraction kept by the projection W from one component's statistics P: the mean over
        the offsets tau of tr((W^T G(tau) W)^-1 W^T A(tau) A(tau)^T W) / E(tau) (reconstruction_moments). Uses
        exact_problem's padding, and first and end (clip_series_block_ranges), the blocks that make up each G(tau)."""
        # Project the block sums and the moments first, so that the sums over blocks below are of k x k matrices
        # rather than D x D
        block_gram = W.T @ P['G_series'] @ W  # (blocks, k, k): W^T G_j W
        projected = W.T @ P['A_series']  # (n_offsets, k, d): W^T A(tau)
        # Form each offset's projected input covariance W^T G(tau) W and its target variance E(tau), as the padding
        # defines them. within_clip: the sum of the offset's source blocks, from the difference of cumulative sums
        if padding == 'within_clip':
            cumulative = torch.cat([torch.zeros_like(block_gram[:1]), block_gram.cumsum(0)])  # (blocks + 1, k, k)
            gram = cumulative[end] - cumulative[first]  # (n_offsets, k, k): W^T G(tau) W over its source blocks
            totals = P['E_series']  # (n_offsets,)
        else:  # zero_padded: every frame's input covariance and the whole clip's target variance at every offset
            gram = block_gram.sum(0)  # (k, k), broadcast over the offsets by solve
            totals = P['E_total']
        # Compute each offset's recovered variance tr((W^T G W)^-1 W^T A A^T W) as the sum of the elementwise product
        # of W^T A with (W^T G W)^-1 W^T A; divide it by the offset's target variance, and average over the offsets
        recovered_per_offset = (projected * torch.linalg.solve(gram, projected)).sum((1, 2))  # (n_offsets,)
        return (recovered_per_offset / totals).mean()

    def terms(projections):
        """
        kept_fraction, r2s = terms(projections)
        Computes the loss's terms at the projections W_s = projections['population'] and
        W_f = projections['deviation']: each target's fraction kept, which is the sum over the target's components of
        the component's recovered variance (recovered_variance) times the component's scale (component_scales), and
        each task head's R^2_ridge (ridge_head_r2).
        Inputs:
        projections: each component's projection; dict with 'population' (the group-mean component's, W_s;
          (r_s, S) float64 torch tensor on device) and 'deviation' (the deviation component's, W_f;
          (r_f, dims_per_animal) float64 torch tensor on device)
        Outputs:
        kept_fraction: each target's fraction kept; dict {target: scalar tensor} for every target of TARGETS
        r2s: each task head's R^2_ridge; dict {task: scalar tensor} for every task of feature_slots
        """
        kept_fraction = {t: sum(recovered_variance(projections[component], component, t) * scales[component][t]
                                for component, targets in COMPONENT_TARGETS.items() if t in targets)
                         for t in TARGETS}
        # the projection of the features of a label with a feature slot: the group-mean inputs, then the slot's
        # deviation inputs
        W_joint = (torch.block_diag(projections['population'], projections['deviation']) if some_head_has_slot
                   else None)
        return kept_fraction, {task: ridge_head_r2(projections['population'] if slot is None else W_joint,
                                                   heads[task]) for task, slot in feature_slots.items()}

    def loss(projections):
        """
        value = loss(projections)
        Computes the exact loss at the projections from its terms (terms): (1 - lambda) sum_k omega_k (1 - kept_k)
        + lambda x the mean over the released labels (feature_slots) of (1 - R^2_ridge).
        Inputs:
        projections: each component's projection; dict with 'population' (W_s; (r_s, S) float64 torch tensor on
          device) and 'deviation' (W_f; (r_f, dims_per_animal) float64 torch tensor on device)
        Outputs:
        value: the loss; scalar float64 torch tensor
        """
        kept_fraction, r2s = terms(projections)
        reconstruction = sum(weights[t] * (1 - kept_fraction[t]) for t in TARGETS)
        return (1 - lam) * reconstruction + lam * sum(1 - v for v in r2s.values()) / len(feature_slots)

    return loss, terms


def projections_on_device(projections, device):
    """
    tensors = projections_on_device(projections, device)
    Converts each component's projection to a torch tensor on device (copied to C order first if needed), the form in
    which exact_problem's loss and terms take them.
    Inputs:
    projections: each component's projection; dict {component: (D_component, k_component) numpy array}
    device: the torch device of the tensors
    Outputs:
    tensors: the same projections; dict {component: (D_component, k_component) torch tensor of the array's dtype on
      device}, in the key order of projections
    """
    return {component: torch.as_tensor(np.ascontiguousarray(W), device=device) for component, W in projections.items()}


def refine(projections, loss, rounds, max_iter, device=None):
    """
    refined, loss_by_round = refine(projections, loss, rounds, max_iter, device=None)
    Minimizes the loss over the projections with L-BFGS (strong Wolfe line search), in rounds. A component whose
    projection has no vectors (k_component = 0) is not optimized: the loss gets it as it is. Each round
    orthonormalizes the current projection vectors of each other component (QR), then runs one L-BFGS step of up to
    max_iter iterations on LOSS_SCALE x the loss (scaled because L-BFGS's stopping tolerances are absolute; see
    LOSS_SCALE). L-BFGS optimizes those components' projections as one vector, the components in the key order of
    projections. The rounds stop after `rounds` rounds, or earlier when a round lowers the loss by less than
    TOLERANCE. The returned projections are the last round's L-BFGS result, not orthonormalized again, and the
    projections without vectors as given.
    Inputs:
    projections: the starting projection of each component; dict {component: (D_component, k_component) numpy array}
    loss: the function to minimize: it takes a dict {component: float64 torch tensor on device} with the keys of
      projections and returns a scalar torch tensor
    rounds: the largest number of rounds; int
    max_iter: the largest number of L-BFGS iterations per round; int
    device: the torch device of the loss's tensors; None (default) means cpu
    Outputs:
    refined: the refined projections; dict {component: (D_component, k_component) numpy array (float64 for float64
      starting projections)}, in the key order of projections
    loss_by_round: the loss (without LOSS_SCALE) at the starting projections, then after each round run; list of
      floats
    """
    device = torch.device(device or 'cpu')
    loss_by_round = [float(loss(projections_on_device(projections, device)))]
    # Hold the components without projection vectors fixed, as tensors passed to the loss as they are; L-BFGS
    # optimizes the others
    fixed = projections_on_device({component: W for component, W in projections.items() if W.shape[1] == 0}, device)
    for _ in range(rounds):
        # Start the round from orthonormal projection vectors spanning the same subspaces (the loss depends only on
        # the subspaces), and with a new L-BFGS optimizer, whose history of past updates is empty
        params = {component: torch.tensor(np.linalg.qr(W)[0], requires_grad=True, device=device)
                  for component, W in projections.items() if component not in fixed}
        optimizer = torch.optim.LBFGS(list(params.values()), lr=1, max_iter=max_iter, history_size=LBFGS_HISTORY_SIZE,
                                      line_search_fn='strong_wolfe', tolerance_grad=LBFGS_TOLERANCE_GRAD,
                                      tolerance_change=LBFGS_TOLERANCE_CHANGE)

        def closure():
            """
            scaled_loss = closure()
            Evaluates the scaled loss for L-BFGS, which calls this function repeatedly within a step: clears the
            gradients of params, computes LOSS_SCALE x the loss at params and the fixed components, and
            back-propagates it, which fills params' gradients. Uses refine's optimizer, loss, params and fixed.
            Outputs:
            scaled_loss: LOSS_SCALE x loss at params and fixed; scalar torch tensor
            """
            optimizer.zero_grad()
            scaled_loss = LOSS_SCALE * loss({**params, **fixed})
            scaled_loss.backward()
            return scaled_loss

        # Run the round's L-BFGS step, record the unscaled loss it reaches, and stop when the round lowered the loss by
        # less than TOLERANCE
        optimizer.step(closure)
        projections = {component: params[component].detach().cpu().numpy() if component in params else W
                       for component, W in projections.items()}
        loss_by_round.append(float(loss(projections_on_device(projections, device))))
        if loss_by_round[-2] - loss_by_round[-1] < TOLERANCE:
            break
    return projections, loss_by_round


def principal_axes(W, C):
    """
    axes = principal_axes(W, C)
    Rotates a set of projection vectors to the principal axes of a covariance within their span: computes an
    orthonormal basis of the span of W's columns made of the eigenvectors of C restricted to that span, in descending
    order of their variance under C. fit_setting uses it to rotate the fitted projections to the principal axes of
    the SubmissionTrain/Test inputs.
    Inputs:
    W: the projection vectors, full column rank; (D, k) array
    C: a covariance matrix; (D, D) symmetric array
    Outputs:
    axes: orthonormal columns spanning the same space as W's columns, each an eigenvector of the restriction of C to
      that span, largest eigenvalue first; (D, k) array
    """
    basis = np.linalg.qr(W)[0]  # (D, k), orthonormal columns
    R = np.linalg.eigh(basis.T @ C @ basis)[1]  # (k, k), eigenvectors in ascending order of their eigenvalues
    return basis @ R[:, ::-1]


def fit_setting(stats, kept_directions, weights, dims_per_animal, lam, label_ridge, rounds, max_iter, device, dataset,
                timescales, feature_slots, group_weight=DEFAULT_GROUP_WEIGHT, padding='within_clip'):
    """
    maps, fit_result = fit_setting(stats, kept_directions, weights, dims_per_animal, lam, label_ridge, rounds,
      max_iter, device, dataset, timescales, feature_slots, group_weight=DEFAULT_GROUP_WEIGHT, padding='within_clip')
    Fits the projections of one setting (one combination of hyperparameter values) in the kept directions: a
    closed-form start from UserTrain's statistics, then a refinement on the exact loss. The start is closed_form for
    each component on the 'user' statistics, with the targets of nonzero weight (for clip_series, the padding's
    moment CLIP_SERIES_START_KEYS[padding]) and these task vectors: for the group-mean component, the vectors of the
    labels without a feature slot (for flies control and pC1dpublished1_newstim_offvson), then the group-mean half of
    each vector of a label with a feature slot (for flies perframe_aggression); for the deviation component, the
    deviation half of each vector of a label with a feature slot. With dims_per_animal = 0, the deviation component's
    projection has no vectors: it has no closed-form start, the refinement leaves it as it is, and it keeps none of
    the deviation component's variance. The refinement runs refine on exact_problem's loss. Projections are valid when
    no fraction kept and no R^2 is above 1 + VALID_TOLERANCE. The refined projections are used when they are valid,
    or when the start's are not valid either; the start's are used when only the refined ones are invalid, with a
    printed warning. The projections used are rotated to the principal axes of the SubmissionTrain/Test input
    covariance (stats['eval'][component]['sigma'], principal_axes) and mapped back from the kept directions to the
    full filtered inputs. Raises ValueError for a setting that check_setting refuses.
    Inputs:
    stats: the statistics in the kept directions (drop_nonvarying_directions); nested dict
    kept_directions: each component's kept directions (drop_nonvarying_directions); dict {component: (D, r_component)
      array}
    weights: the weight omega_k of each reconstruction target, normalized to sum 1 (parse_weighting); dict {target:
      float} for every target of TARGETS
    dims_per_animal: the number of dims per animal block, 0 or more; the group-mean component gets
      S = n_shared_dims(dims_per_animal, dataset) dims; int
    lam: lambda, the weight of the label term; float
    label_ridge: the label heads' ridge penalty, relative to the mean eigenvalue of the input covariance (closed_form,
      exact_problem); float
    rounds: the largest number of refinement rounds (refine); int
    max_iter: the largest number of L-BFGS iterations per round (refine); int
    device: the torch device for the refinement
    dataset: the dataset record (load_dataset), which gives the embedding's size; dict
    timescales: the targets' timescales and the values derived from them (target_timescales); dict
    feature_slots: each released label's feature slot, the labels in the order of the released labels file's
      vocabulary (label_feature_slots); dict {task: int or None}
    group_weight: the group-mean component's weight omega_s in the targets with both components (component_scales);
      float, default DEFAULT_GROUP_WEIGHT
    padding: the clip_series version, one of CLIP_SERIES_PADDINGS; str, default 'within_clip'
    Outputs:
    maps: the mapping, which fit_and_evaluate_setting saves as maps.npz; dict with 'population_mean' (the overall
      group mean of 'eval', subtracted from the group mean before filtering; (d_hidden,) float32),
      'population_directions' (W_s, the projection of the filtered inputs of the group mean; (D, S) float32) and
      'deviation_directions' (W_f, the projection of the filtered inputs of each animal's deviation;
      (D, dims_per_animal) float32)
    fit_result: the fit's results, which fit_and_evaluate_setting writes into summary.json under the same keys; dict
      with 'init' and 'refined' (the diagnostics of the closed-form start and of the refined projections, each a
      dict with 'objective', the loss; 'kept', each target's fraction kept ({target: float}); 'task_r2', each task
      head's R^2_ridge ({task: float}); and 'valid', whether no value is above 1 + VALID_TOLERANCE), 'used'
      ('refined' or 'init', the projections used), 'objective_by_round' (the loss at the start and after each
      refinement round, refine's loss_by_round; list of float) and 'input_rank' (the number of kept directions of
      each component; {component: int})
    """
    check_setting(dims_per_animal, lam, dataset)
    group_mean_rank = len(stats['eval']['population']['sigma'])  # r_s
    scales_user = component_scales(stats, 'user', group_weight)
    # Split the task vectors c (each task's covariance of its features with its +-1 label) between the two
    # components' closed-form starts, which are separate eigenproblems: the group-mean component gets the c of the
    # labels without a feature slot and the group-mean part of the others' c, and the deviation component the
    # deviation part of the others' c. A label with a feature slot has c of shape (r_s + r_f,): the group-mean part,
    # then the deviation part
    group_mean_tasks = [task for task, slot in feature_slots.items() if slot is None]
    slot_tasks = [task for task, slot in feature_slots.items() if slot is not None]
    task_vectors = {'population': [stats['task'][task]['c'] for task in group_mean_tasks]
                    + [stats['task'][task]['c'][:group_mean_rank] for task in slot_tasks],
                    'deviation': [stats['task'][task]['c'][group_mean_rank:] for task in slot_tasks]}
    # Compute each component's closed-form start from UserTrain's statistics, with one term per target of nonzero
    # weight: the target's moment M (for clip_series, the padding's start moment CLIP_SERIES_START_KEYS[padding]),
    # scaled by the target's weight times the component's scale on UserTrain's variances. A component without
    # projection vectors (the deviation component when dims_per_animal is 0) starts from an empty projection
    n_out = {'population': n_shared_dims(dims_per_animal, dataset), 'deviation': dims_per_animal}
    start = {}  # the closed-form start of each component's projection; {component: (r_component, k_component)}
    for component, component_targets in COMPONENT_TARGETS.items():
        if n_out[component] == 0:
            start[component] = np.zeros((len(stats['user'][component]['sigma']), 0))
            continue
        moment_keys = {t: f'M_{t}' for t in component_targets}
        moment_keys['clip_series'] = CLIP_SERIES_START_KEYS[padding]
        weighted_moments = [{'moment': stats['user'][component][moment_keys[t]],
                             'scale': weights[t] * scales_user[component][t]}
                            for t in component_targets if weights[t] > 0]
        start[component] = closed_form(stats['user'][component]['sigma'], weighted_moments, task_vectors[component],
                                       n_out[component], lam, label_ridge, len(feature_slots))
    # Refine the start with L-BFGS on the exact loss, built from the SubmissionTrain/Test statistics and the label
    # moments
    loss, terms = exact_problem(stats, weights, lam, label_ridge, device, timescales, feature_slots, group_weight,
                                padding)
    refined, loss_by_round = refine(start, loss, rounds, max_iter, device=device)

    def diagnostics(projections):
        """Evaluates the exact loss and its terms at the projections ({component: array}) without gradients, as a
        dict with 'objective' (the loss), 'kept' ({target: float}), 'task_r2' ({task: float}) and 'valid' (no
        fraction kept and no R^2 above 1 + VALID_TOLERANCE). Uses fit_setting's loss, terms and device."""
        with torch.no_grad():
            tensors = projections_on_device(projections, device)
            kept_fraction, r2s = terms(tensors)
            value = loss(tensors)
        # Mark the projections invalid if a fraction kept or an R^2 is above 1 + VALID_TOLERANCE: neither can exceed
        # 1 in exact arithmetic, so such a value is a numerical failure
        kept_fraction = {t: float(v) for t, v in kept_fraction.items()}
        r2s = {t: float(v) for t, v in r2s.items()}
        valid = all(v <= 1 + VALID_TOLERANCE for v in list(kept_fraction.values()) + list(r2s.values()))
        return {'objective': float(value), 'kept': kept_fraction, 'task_r2': r2s, 'valid': valid}

    # Evaluate the start and the refined projections, and use the refined ones unless they are invalid and the start's
    # are valid
    result = {'init': diagnostics(start), 'refined': diagnostics(refined)}
    use_refined = result['refined']['valid'] or not result['init']['valid']
    if not use_refined:
        print(f"WARNING: refinement gave invalid values {result['refined']}; using the initialization", flush=True)
    chosen = refined if use_refined else start  # {component: (r_component, k_component)} in the kept directions
    # Make the mapping: the overall group mean of 'eval', and each component's chosen projection, rotated to the
    # principal axes of its SubmissionTrain/Test inputs (a projection without vectors has none) and mapped back to the
    # full filtered inputs x by the kept directions V, so that it gives x the dims that the rotated projection gives
    # V^T x
    maps = {'population_mean': stats['eval']['population_mean'].astype(np.float32)}
    for component in COMPONENT_TARGETS:
        # (r_component, S) for the group mean, (r_component, dims_per_animal) for the deviations
        axes = chosen[component]
        if axes.shape[1] > 0:
            axes = principal_axes(axes, stats['eval'][component]['sigma'])
        # (D, S) for the group mean, (D, dims_per_animal) for the deviations
        maps[f'{component}_directions'] = (kept_directions[component] @ axes).astype(np.float32)
    return maps, {**result, 'used': 'refined' if use_refined else 'init', 'objective_by_round': loss_by_round,
                  'input_rank': {component: int(V.shape[1]) for component, V in kept_directions.items()}}


# ---------------------------------------------------------------------------------------------------------------------
# Saving (step 6): file names, setting directory names, and atomic file writes
# ---------------------------------------------------------------------------------------------------------------------

MAPS_FILE = 'maps.npz'  # a mapping's arrays, in its setting's directory
# a setting's description and fit, in its directory; an evaluation's scores, in its directory
SUMMARY_FILE = 'summary.json'
GROUP_WEIGHT_PREFIX = '_group'  # setting names with a group weight other than DEFAULT_GROUP_WEIGHT
ZERO_PADDED_SUFFIX = '_zeropadded'  # setting names of zero-padded clip_series fits
WEIGHT_PATTERN = r'\d+(?:\.\d*)?(?:e[+-]\d+)?'  # a reconstruction weight as setting_name writes it ('.3g')
# a setting's directory name as setting_name writes it (parse_setting_name); the token 'perfly' holds the dims per
# animal for every dataset
SETTING_NAME_PATTERN = re.compile(
    rf'shared(?P<shared_dims>\d+)_perfly(?P<dims_per_animal>\d+)_lambda(?P<lambda>[^_]+)_(?P<bank>.+?)'
    rf'_rec(?P<weights>{WEIGHT_PATTERN}(?:-{WEIGHT_PATTERN}){{{len(TARGETS) - 1}}})'
    rf'(?:{GROUP_WEIGHT_PREFIX}(?P<group_weight>[^_]+))?(?P<zero_padded>{ZERO_PADDED_SUFFIX})?')


def setting_name(dims_per_animal, lam, bank, weights, dataset, group_weight=None, padding='within_clip'):
    """
    name = setting_name(dims_per_animal, lam, bank, weights, dataset, group_weight=None, padding='within_clip')
    Builds the directory name of one setting (one combination of hyperparameter values):
    shared<S>_perfly<dims_per_animal>_lambda<lam>_<bank>_rec<weights joined by '-'><group suffix><padding suffix>,
    where S = n_shared_dims(dims_per_animal, dataset) is the number of group-mean dims (the token 'perfly' is the
    same for every dataset). lam and the group weight are written with '%g', and each reconstruction weight with 3
    significant digits, in TARGETS order (the weights F-W-S-M, TARGET_LETTERS). The group suffix is
    _group<group_weight> (GROUP_WEIGHT_PREFIX) when group_weight is neither None nor DEFAULT_GROUP_WEIGHT, and empty
    when it is one of them. The padding suffix is ZERO_PADDED_SUFFIX for the zero-padded version of the clip_series
    target, and empty for the within-clip version. Every script that names or finds a setting's directory uses this
    function (fit, the coordinate search); parse_setting_name reads such a name. Example for flies:
    shared136_perfly12_lambda0.5_win15_clipmean_rec0.4-0.2-0.4-0.
    Inputs:
    dims_per_animal: the number of dims in each animal's block of the embedding; int
    lam: lambda, the weight of the supervised label term in the loss (module docstring, Math); float
    bank: the name of the bank of temporal filters that make the inputs (parse_bank_name); str
    weights: the weight of each reconstruction target, normalized to sum 1; dict {target in TARGETS: float}
    dataset: the dataset record (load_dataset), which gives S (n_shared_dims); dict
    group_weight: the group weight omega_s, the group-mean component's weight in the frame, window and clip_series
      targets (the deviation component gets 1 - omega_s); float or None. None (default) leaves the group suffix out,
      as DEFAULT_GROUP_WEIGHT does.
    padding: the version of the clip_series target, one of CLIP_SERIES_PADDINGS; str, default 'within_clip'
    Outputs:
    name: the setting's directory name; str
    """
    rec = 'rec' + '-'.join(f'{weights[target]:.3g}' for target in TARGETS)
    group_suffix = (f'{GROUP_WEIGHT_PREFIX}{group_weight:g}' if group_weight not in (None, DEFAULT_GROUP_WEIGHT)
                    else '')
    padding_suffix = ZERO_PADDED_SUFFIX if padding == 'zero_padded' else ''
    return (f"shared{n_shared_dims(dims_per_animal, dataset)}_perfly{dims_per_animal}_lambda{lam:g}_{bank}_{rec}"
            f"{group_suffix}{padding_suffix}")


def parse_setting_name(name, dataset=None):
    """
    setting = parse_setting_name(name, dataset=None)
    Reads a setting's parameters from its directory name, as setting_name writes it (SETTING_NAME_PATTERN). The values
    are those the name holds: lambda and the group weight as written with '%g', and each reconstruction weight
    rounded to 3 significant digits. A name without a group suffix has the group weight DEFAULT_GROUP_WEIGHT. With a
    dataset, the name's number of shared dims must also be the one that setting_name writes for the dataset; without
    one, that number is not checked.
    Inputs:
    name: a directory name; str
    dataset: the dataset record (load_dataset) whose n_shared_dims the name's shared dims are checked against; dict,
      or None (default) for no check
    Outputs:
    setting: the setting's parameters, with the keys of fit's settings (fit_and_evaluate_setting); dict with
      'dims_per_animal' (int), 'lambda' (float), 'bank' (str), 'weights' ({target: float} for every target of
      TARGETS), 'group_weight' (float) and 'padding' (one of CLIP_SERIES_PADDINGS; str). None if name is not of
      setting_name's form, or if a dataset is given and the name's number of shared dims is not
      n_shared_dims(dims_per_animal, dataset).
    """
    match = SETTING_NAME_PATTERN.fullmatch(name)
    if match is None:
        return None
    dims_per_animal = int(match['dims_per_animal'])
    if dataset is not None and int(match['shared_dims']) != n_shared_dims(dims_per_animal, dataset):
        return None
    # Read the weights F-W-S-M as the numbers that WEIGHT_PATTERN finds, not by splitting at '-', since a weight
    # written in exponent form (e.g. '1e-05') contains a '-'
    weights = [float(text) for text in re.findall(WEIGHT_PATTERN, match['weights'])]
    group_weight = DEFAULT_GROUP_WEIGHT if match['group_weight'] is None else float(match['group_weight'])
    return {'dims_per_animal': dims_per_animal, 'lambda': float(match['lambda']), 'bank': match['bank'],
            'weights': dict(zip(TARGETS, weights)), 'group_weight': group_weight,
            'padding': 'zero_padded' if match['zero_padded'] else 'within_clip'}


def evaluation_dir_name(test_sets):
    """
    name = evaluation_dir_name(test_sets)
    Builds the name of the directory, inside a setting's directory, that holds the setting's evaluation on some test
    sets: 'eval_' followed by the test sets joined by '_' (e.g. 'eval_test1'). fit writes Test 1's evaluation there, and
    score writes there by default.
    Inputs:
    test_sets: the names of the test sets scored, keys of TEST_SETS (e.g. ['test1']); list of str
    Outputs:
    name: the evaluation directory's name; str
    """
    return 'eval_' + '_'.join(test_sets)


def write_text_atomic(path, text):
    """
    write_text_atomic(path, text)
    Writes text to path, first to a temporary file next to it and then renamed onto path, so that a reader never
    sees a half-written file and a crash leaves the previous file in place.
    Inputs:
    path: the file to write; str
    text: the file's whole contents; str
    """
    # The temporary file's name holds the process id, so that two processes writing the same path do not share one
    temporary = f'{path}.tmp{os.getpid()}'
    with open(temporary, 'w') as f:
        f.write(text)
    os.replace(temporary, path)


def write_json_atomic(path, contents, **json_options):
    """
    write_json_atomic(path, contents, **json_options)
    Writes contents to path as JSON (json.dumps), through a temporary file (write_text_atomic), so that a reader
    never sees a half-written file and a crash leaves the previous file in place.
    Inputs:
    path: the file to write; str
    contents: the object to write, anything json.dumps accepts
    json_options: further keyword arguments of json.dumps (e.g. indent=2)
    """
    write_text_atomic(path, json.dumps(contents, **json_options))


def save_npz_atomic(path, arrays):
    """
    save_npz_atomic(path, arrays)
    Saves arrays to path with np.savez, first to a temporary file next to it and then renamed onto path, so that a
    reader never sees a half-written file and a crash leaves the previous file in place.
    Inputs:
    path: the file to write, ending in '.npz'; str
    arrays: the arrays to save, one per name; dict {name: array or number}
    """
    if not path.endswith('.npz'):
        raise ValueError(f"save_npz_atomic needs a path ending in '.npz': {path}")
    temporary = f'{path[:-len(".npz")]}.tmp{os.getpid()}.npz'  # np.savez would append .npz to any other name
    np.savez(temporary, **arrays)
    os.replace(temporary, path)


# ---------------------------------------------------------------------------------------------------------------------
# Embedding (step 7): the embedding of every frame from a mapping, on the challenge's frame axis
# ---------------------------------------------------------------------------------------------------------------------

def project_and_filter(series, projection, kernel, device, clip_mean=False):
    """
    projected = project_and_filter(series, projection, kernel, device, clip_mean=False)
    Computes embedding dims from a batch of series: their filtered inputs times the projection, the same as
    filtered_inputs(series, kernel, device, clip_mean) @ projection, without forming the D filtered inputs. Each
    filter's block of the projection is applied to the series first, and the filter then to that projected series:
    sum_b sum_u f_b(u) s(t + u) @ projection[block b], with s a clip's series (s = 0 beyond the clip) and
    f_b(u) = kernel[b, u + reach]; with the clip-mean filter, the clip's mean of s @ projection[clip-mean block] is
    added.
    Inputs:
    series: a batch of series, one clip each (float32 in embed); (n, clip_length, d_hidden) float torch tensor on
      device
    projection: the projection of the filtered inputs: one block of d_hidden rows per tap filter, in filter order,
      followed, with the clip-mean filter, by its block; (D, k) array, D = (B + 1) x d_hidden with the clip-mean
      filter, B x d_hidden without, k at least 1
    kernel: the weights of the tap filters at each frame offset -reach .. reach (bank_inputs); (B, 2 reach + 1) float
      array
    device: the torch device of series
    clip_mean: whether the bank has the clip-mean filter (bank_inputs); bool, default False
    Outputs:
    projected: the k projections at each frame of each series; (n, clip_length, k) numpy array of series' dtype
    """
    n, L, d = series.shape  # L = clip_length, d = d_hidden
    n_filters, width = kernel.shape
    reach = (width - 1) // 2
    k = projection.shape[1]
    # Split the projection into one (d_hidden, k) block per filter, the clip-mean filter's last: (B [+ 1], d, k)
    W = torch.as_tensor(projection, dtype=series.dtype, device=device).reshape(n_filters + clip_mean, d, k)
    # Project each series onto each tap filter's block: (n, B k, L), channel b k + j is the series times column j of
    # block b. Then pad each channel with reach zeros at each end ((n, B k, L + 2 reach)), filter it with its filter
    # (a grouped convolution), and sum over the filters. Filtering and projecting commute, as both are linear and act
    # on different axes
    projected = torch.einsum('nld,bdk->nbkl', series, W[:n_filters]).reshape(n, n_filters * k, L)  # channel b k + j
    projected = F.pad(projected, (reach, reach), mode='constant')  # zeros beyond the clip = the mean
    weight = torch.as_tensor(kernel, dtype=series.dtype, device=device)[:, None, :].repeat_interleave(k, dim=0)
    filtered = F.conv1d(projected, weight, groups=n_filters * k)  # (n, B k, L): channel b k + j uses filter b
    out = filtered.reshape(n, n_filters, k, L).sum(1).transpose(1, 2)  # (n, L, k)
    if clip_mean:
        out = out + (series.mean(1) @ W[n_filters])[:, None, :]  # each clip's projected mean, at every frame
    return out.cpu().numpy()


def embed(hidden_states, maps, kernel, device, dataset, clip_mean=False):
    """
    embeddings = embed(hidden_states, maps, kernel, device, dataset, clip_mean=False)
    Computes the embedding of every frame of each data file from a mapping's projections (project_and_filter). The
    first S dims are the group-mean dims, computed from the filtered inputs of the group mean minus
    maps['population_mean']. Then come blocks of dims_per_animal dims for animal slots 0 .. n_blocks - 1 (n_blocks =
    n_slots - 1; for flies slots 0-9), in slot order, each computed with the same projection from the filtered inputs
    of that slot's animal's deviation from the group mean (0 for a slot without an animal). The last slot's block is
    left out: it is minus the sum of the others (module docstring, Terms). With dims_per_animal = 0 the embedding is
    the group-mean dims alone. Computed CLIP_BATCH clips at a time. Raises ValueError for a data file whose number of
    animal slots is not the dataset's n_slots, the layout the embedding assumes.
    Inputs:
    hidden_states: the hidden states of each data file; dict {data file: dict with 'hidden' (the hidden state of each
      animal slot at each frame, gaps filled; (n_frames, n_slots, d_hidden) float32 array) and 'animal_in_clip'
      (whether each slot has an animal in the clip that the frame belongs to; (n_frames, n_slots) bool array)}
      (load_hidden_states)
    maps: the mapping (fit_setting); dict with 'population_mean' (the overall group mean; (d_hidden,)),
      'population_directions' (the group-mean projection W_s; (D, S)) and 'deviation_directions' (each animal's
      projection W_f; (D, dims_per_animal)), with S + n_blocks dims_per_animal = embedding_dims
    kernel: the weights of the tap filters at each frame offset -reach .. reach (bank_inputs); (B, 2 reach + 1) float
      array
    device: the torch device for the filtering
    dataset: the dataset record (load_dataset), whose n_slots, n_blocks, clip_length and embedding_dims are read; dict
    clip_mean: whether the bank has the clip-mean filter (bank_inputs); bool, default False
    Outputs:
    embeddings: the embedding of each frame of each data file; dict {data file: (n_frames, embedding_dims) float32
      array}
    """
    d_hidden = len(maps['population_mean'])
    n_group_mean_dims = maps['population_directions'].shape[1]
    dims_per_animal = maps['deviation_directions'].shape[1]
    clip_length, n_blocks = dataset['clip_length'], dataset['n_blocks']
    embeddings = {}
    for data_file, file_states in hidden_states.items():
        hidden, animal_in_clip = file_states['hidden'], file_states['animal_in_clip']
        # Check the number of animal slots: the layout stores a block for every slot except the last, which it leaves
        # out as minus the sum of the others
        if hidden.shape[1] != dataset['n_slots']:
            raise ValueError(f"{data_file}: the hidden states have {hidden.shape[1]} animal slots; the embedding's "
                             f"layout has the dataset config's n_slots {dataset['n_slots']}")
        # Embed CLIP_BATCH clips at a time, which bounds the memory that a batch's series and their filtered
        # projections take on device
        embedding = np.zeros((len(hidden), dataset['embedding_dims']), np.float32)
        n_clips = len(hidden) // clip_length
        for start in range(0, n_clips, CLIP_BATCH):
            clips = list(range(start, min(start + CLIP_BATCH, n_clips)))
            # Make the batch's series: each clip's group mean minus the overall group mean, and the deviation of each
            # animal slot 0 .. n_blocks - 1 (0 for a slot without an animal, which gives its block 0)
            series = [clip_group_mean_and_deviations(hidden, animal_in_clip, c, clip_length, maps['population_mean'])
                      for c in clips]
            # (n_clips in batch, clip_length, d_hidden)
            group_means = np.stack([group_mean for group_mean, _, _ in series]).astype(np.float32)
            # Compute the group-mean dims with W_s
            z_group_mean = project_and_filter(torch.as_tensor(group_means, device=device),
                                              maps['population_directions'], kernel, device,
                                              clip_mean)  # (n_clips in batch, clip_length, S)
            # Compute every slot's dims with W_f, all of the batch's slots in one call, when there are per-animal dims
            if dims_per_animal > 0:
                # (n_clips in batch, n_blocks, clip_length, d_hidden): the deviations of slots 0 .. n_blocks - 1
                slot_deviations = np.stack([deviations[:, :n_blocks].transpose(1, 0, 2)
                                            for _, deviations, _ in series])
                z_deviation = project_and_filter(
                    torch.as_tensor(slot_deviations.reshape(-1, clip_length, d_hidden), device=device),
                    maps['deviation_directions'], kernel, device,
                    clip_mean)  # (n n_blocks, clip_length, dims_per_animal)
                z_deviation = z_deviation.reshape(len(clips), n_blocks, clip_length, dims_per_animal)
            # Write each clip's dims at its frames: the group-mean dims first, then the slots' blocks in slot order
            for i, c in enumerate(clips):
                rows = clip_rows(c, clip_length)
                embedding[rows, :n_group_mean_dims] = z_group_mean[i]
                if dims_per_animal > 0:
                    # slot-major: (clip_length, n_blocks dims_per_animal)
                    embedding[rows, n_group_mean_dims:] = z_deviation[i].transpose(1, 0, 2).reshape(clip_length, -1)
        embeddings[data_file] = embedding
    return embeddings


def challenge_frames(labels):
    """
    frame_map, n_total = challenge_frames(labels)
    Reads the challenge's frame axis from the contents of the challenge's labels file: the axis on which the
    challenge stores the frames of all its clips, and on which a submitted embedding has one row per frame.
    Inputs:
    labels: the labels file's contents (load_labels); dict with 'frame_number_map' and 'label_array' ((n_tasks,
      n_total) array)
    Outputs:
    frame_map: the frames of each clip on the challenge's frame axis (the challenge's frame_number_map), end
      exclusive; dict {sequence id: (start, end)}
    n_total: the number of frames on the challenge's frame axis; int
    """
    return labels['frame_number_map'], labels['label_array'].shape[1]


def assemble(file_embeddings, submission_hidden_states, frame_map, n_total, clip_length):
    """
    embedding = assemble(file_embeddings, submission_hidden_states, frame_map, n_total, clip_length)
    Places the embeddings of SubmissionTrain, Test 1 and Test 2, computed per data file, on the challenge's frame axis
    (the layout of a submission). Raises ValueError if a clip of the data files does not span clip_length frames in
    frame_map, and if some clips of frame_map have no frame in the data files (naming them), since their frames would
    otherwise be scored with an embedding of zeros.
    Inputs:
    file_embeddings: the embedding of each frame of each data file, the clips one after another in the order of the
      data file's sequence ids (embed); dict {data file: (n_frames, D) array} for every data file of
      SUBMISSION_DATA_FILES, D the embedding's size
    submission_hidden_states: the hidden states of each data file, from which file_embeddings was computed; dict
      {data file: dict with 'sequence_ids', the sequence id of each clip in frame order (load_hidden_states)} for
      every data file of SUBMISSION_DATA_FILES
    frame_map: the frames of each clip on the challenge's frame axis (the challenge's frame_number_map,
      challenge_frames); dict {sequence id: (start, end)}
    n_total: the number of frames on the challenge's frame axis; int
    clip_length: the number of frames per clip; int
    Outputs:
    embedding: the embedding of each frame on the challenge's frame axis; (n_total, D) float32 array
    """
    # Copy each clip's embedding to its frames on the challenge's frame axis, after checking that it has clip_length
    # frames there, and mark those frames covered
    embedding = np.zeros((n_total, file_embeddings[SUBMISSION_DATA_FILES[0]].shape[1]), np.float32)
    covered = np.zeros(n_total, bool)
    for data_file in SUBMISSION_DATA_FILES:
        for i, sequence_id in enumerate(submission_hidden_states[data_file]['sequence_ids']):
            start, end = frame_map[sequence_id]
            if end - start != clip_length:
                raise ValueError(f"clip {sequence_id} of {data_file} spans {end - start} frames in the challenge's "
                                 f"frame map, not {clip_length}")
            embedding[start:end] = file_embeddings[data_file][clip_rows(i, clip_length)]
            covered[start:end] = True
    # Check that every clip of the frame map has some covered frame; the frames of a clip with none would be scored
    # with an embedding of zeros
    uncovered = [sequence_id for sequence_id, (start, end) in frame_map.items() if not covered[start:end].any()]
    if uncovered:
        raise ValueError(f"{len(uncovered)} clips of the challenge's frame map are in none of the data files "
                         f"{SUBMISSION_DATA_FILES}: {uncovered}")
    return embedding


# ---------------------------------------------------------------------------------------------------------------------
# Scoring (step 8): linear probes on the embedding, and the score versions
# ---------------------------------------------------------------------------------------------------------------------

OFFICIAL_ALPHA = 1.0  # the evaluator trains alpha in {0.1, 0.5, 1, 2, 5} but reports alpha = 1
ALPHAS = [0.1, 0.5, 1.0, 2.0, 5.0]  # the evaluator's alpha grid; the tuned score versions choose among them and:
RELATIVE_ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]  # alpha = c x mean eigenvalue of the probe's weighted Gram matrix
ALPHA_ONE = ALPHAS.index(OFFICIAL_ALPHA)  # grid index of the official alpha = 1
# grid indices in tie-break order: alpha = 1, the evaluator's other alphas (closest to 1 in log scale first), then
# the relative alphas (smallest first)
ALPHA_PREFERENCE = (sorted(range(len(ALPHAS)), key=lambda i: abs(np.log(ALPHAS[i])))
                    + [len(ALPHAS) + i for i in range(len(RELATIVE_ALPHAS))])
ALPHA_TIE_TOLERANCE = 1e-12  # choose_alpha: held-out scores within this x (1 + |best|) of the best are ties
PERMUTATION_COPIES = 4  # permutation augmentation: random arrangements of the other animals per labeled frame
# augmented per-animal probes, by score suffix: 'copies', the copies per labeled frame for augmented_rows (None: the
# swap only), and 'name', the augmentation's name in titles
AUGMENTATIONS = {'_swapaug': {'copies': None, 'name': 'swap-augmented'},
                 '_permaug': {'copies': PERMUTATION_COPIES, 'name': 'permutation-augmented'}}
MIN_AGREEMENT = 0.999  # with --sklearn: warn if our alpha = 1 probes agree with sklearn's on fewer frames than this
# with --sklearn: an alpha = 1 prediction agrees with sklearn's when they are equal within this (relative and absolute)
SKLEARN_AGREEMENT_TOLERANCE = 1e-3
RIDGE_CHUNK = 1_000_000  # rows per float64 chunk when forming a probe's Gram matrix
# the positions in counts()' array: for a discrete task, its N_DISCRETE_COUNTS counts; for a regression task, its
# N_REGRESSION_COUNTS sums
TRUE_POSITIVES, FALSE_POSITIVES, FALSE_NEGATIVES = 0, 1, 2
N_DISCRETE_COUNTS = 3
SQUARED_ERRORS, LABELED_FRAMES = 0, 1
N_REGRESSION_COUNTS = 2
POOLED_SUFFIX = '_pooled'  # score suffix of the per-animal tasks scored on their slots' labeled frames pooled
TEST_SIZE = 0.1  # the fraction of SubmissionTrain's clips that each evaluator seed holds out
TRAIN_SPLIT = 'SubmissionTrain'  # the challenge's split that the probes train on
# each test set's challenge splits (the splits file's names)
TEST_SETS = {'test1': ['publicTest'], 'test2': ['privateTest'], 'test1+test2': ['privateTest', 'publicTest']}
DEFAULT_SEEDS = [42, 43, 44]  # the evaluator seeds of a dataset config whose tasks_file is null
# the base score versions, by the start of the summary.json / per_task.csv suffix (before POOLED_SUFFIX and the
# augmentation suffix): 'alpha', the probes' penalty ('1', or 'chosen' on the held-out 10%), 'vote', how the seeds'
# predictions are combined ('any' or 'majority', combine), and 'description', for titles
BASE_SCORE_VERSIONS = {
    '': {'alpha': '1', 'vote': 'any',
         'description': 'official (MABe22 evaluator): alpha 1, positive if any seed says so'},
    '_majority': {'alpha': '1', 'vote': 'majority', 'description': 'alpha 1, majority vote over seeds'},
    '_tuned_or': {'alpha': 'chosen', 'vote': 'any',
                  'description': 'alpha chosen on the held-out 10%, positive if any seed says so'},
    '_tuned': {'alpha': 'chosen', 'vote': 'majority',
               'description': 'alpha chosen on the held-out 10%, majority vote over seeds'},
}
# the scores the search and the tables compare on, by name: their summary.json version suffix (the key of their
# column averages is 'columns' + suffix; column_average)
SCORE_VERSIONS = {'official': '', 'tuned': '_tuned_pooled_permaug', 'tuned_or': '_tuned_or_pooled_permaug'}


def torch_device(device=None):
    """
    resolved = torch_device(device=None)
    Gives the torch device to compute on: the one named, or by default cuda if it is available and cpu if not.
    Inputs:
    device: the device's name (e.g. 'cuda', 'cpu', 'cuda:1') or a torch device; None (default) for the default
    Outputs:
    resolved: the device; torch.device
    """
    return torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))


def load_labels(dataset):
    """
    labels = load_labels(dataset)
    Loads a dataset's challenge labels file (the dataset config's labels_file).
    Inputs:
    dataset: the dataset record (load_dataset); dict
    Outputs:
    labels: the labels file's contents; dict with 'frame_number_map' (the frames of each clip on the challenge's
      frame axis; {sequence id: (start, end)}), 'vocabulary' (each task's name), 'task_type' (each task's type) and
      'label_array' (each task's label at each frame, NaN where unlabeled; (n_tasks, n_frames) array)
    """
    return np.load(dataset['labels_file'], allow_pickle=True).item()


def column_average(summary, version, test_set, column='Avg. F1'):
    """
    score = column_average(summary, version, test_set, column='Avg. F1')
    Reads one column average of one score version from an evaluation's summary.json contents (evaluate): by default
    the average F1 over all tasks, Avg. F1. Every script that reads a score from a summary uses this function.
    Inputs:
    summary: the contents of an evaluation's summary.json; dict
    version: the score version's suffix, e.g. '' for the official score or a value of SCORE_VERSIONS; str
    test_set: the test set, e.g. 'test1'; str
    column: the column: a category of the dataset config's category_columns, or 'Avg. F1'; str, default 'Avg. F1'
    Outputs:
    score: the average; float
    """
    return summary[f'columns{version}'][test_set][column]


def frame_index(frame_map, sequence_ids, n_frames):
    """
    index = frame_index(frame_map, sequence_ids, n_frames)
    Marks the frames of the given clips on the challenge's frame axis.
    Inputs:
    frame_map: the frames of each clip on the challenge's frame axis (the challenge's frame_number_map); dict
      {sequence id: (start, end)}
    sequence_ids: the clips' sequence ids, keys of frame_map; iterable of str
    n_frames: the number of frames on the challenge's frame axis; int
    Outputs:
    index: whether each frame belongs to one of the given clips; (n_frames,) bool array
    """
    index = np.zeros(n_frames, bool)
    for sequence_id in sequence_ids:
        start, end = frame_map[sequence_id]
        index[start:end] = True
    return index


def unique_names(vocabulary):
    """
    names = unique_names(vocabulary)
    Makes task names unique: the second, third, ... occurrence of a name gets the suffix '#2', '#3', ... ('control'
    appears twice in the fly vocabulary).
    Inputs:
    vocabulary: the labels file's task names; list of str
    Outputs:
    names: the unique task names, in the order of vocabulary; list of str, the same length as vocabulary
    """
    seen, out = {}, []
    for v in vocabulary:
        seen[v] = seen.get(v, 0) + 1
        out.append(v if seen[v] == 1 else f'{v}#{seen[v]}')
    return out


def task_score(y, pred, discrete):
    """
    value = task_score(y, pred, discrete)
    Scores predictions on the labeled frames: binary F1 (sklearn's f1_score, positive class 1) for a discrete task,
    the mean squared error for a regression task.
    Inputs:
    y: the label of each frame, NaN where the frame is not labeled; (n,) float array
    pred: the prediction for each frame, 0 or 1 for a discrete task; (n,) array
    discrete: whether the task is a classification task; bool
    Outputs:
    value: the F1 or mean squared error; float, NaN if no frame is labeled
    """
    labeled = ~np.isnan(y)
    if not labeled.any():
        return np.nan
    if discrete:
        return f1_score(y[labeled], pred[labeled], average='binary')
    return mean_squared_error(y[labeled], pred[labeled])


def counts(y, pred, discrete):
    """
    total = counts(y, pred, discrete)
    Counts, over the labeled frames, the sums from which a score is computed, which can be added across animal slots
    (or seeds) before scoring (score_from_counts).
    Inputs:
    y: the label of each frame, NaN where the frame is not labeled; (n,) float array
    pred: the prediction for each frame, 0 or 1 for a discrete task; (n,) array
    discrete: whether the task is a classification task; bool
    Outputs:
    total: for a discrete task, the numbers of true positives, false positives and false negatives at the positions
      TRUE_POSITIVES, FALSE_POSITIVES and FALSE_NEGATIVES ((N_DISCRETE_COUNTS,) float64 array); for a regression
      task, the sum of squared errors and the number of labeled frames at the positions SQUARED_ERRORS and
      LABELED_FRAMES ((N_REGRESSION_COUNTS,) float64 array)
    """
    labeled = ~np.isnan(y)
    y, pred = y[labeled], pred[labeled]  # (n_labeled,)
    # Count the true positives, false positives and false negatives of a discrete task
    if discrete:
        total = np.zeros(N_DISCRETE_COUNTS, np.float64)
        total[TRUE_POSITIVES] = np.sum((pred == 1) & (y == 1))
        total[FALSE_POSITIVES] = np.sum((pred == 1) & (y == 0))
        total[FALSE_NEGATIVES] = np.sum((pred == 0) & (y == 1))
        return total
    # Sum the squared errors of a regression task, and count its labeled frames
    total = np.zeros(N_REGRESSION_COUNTS, np.float64)
    total[SQUARED_ERRORS] = np.sum((y - pred) ** 2)
    total[LABELED_FRAMES] = len(y)
    return total


def score_from_counts(total, discrete):
    """
    value = score_from_counts(total, discrete)
    Computes a score from counts() summed over animal slots (or seeds). For a discrete task: F1 = 2 TP / (2 TP + FP +
    FN), with TP, FP and FN the numbers of true positives, false positives and false negatives. F1 is 0 when there is
    no positive label or no positive prediction: by the formula when only one of them is missing, and by definition
    when both are (0 / 0, as sklearn returns). For a regression task: the mean squared error, NaN if no frame is
    labeled.
    Inputs:
    total: the summed counts (counts): for a discrete task, TP, FP and FN at the positions TRUE_POSITIVES,
      FALSE_POSITIVES and FALSE_NEGATIVES ((N_DISCRETE_COUNTS,) array); for a regression task, the sum of squared
      errors and the number of labeled frames at the positions SQUARED_ERRORS and LABELED_FRAMES
      ((N_REGRESSION_COUNTS,) array)
    discrete: whether the task is a classification task; bool
    Outputs:
    value: the F1 or mean squared error; float
    """
    if discrete:
        tp, fp, fn = total[TRUE_POSITIVES], total[FALSE_POSITIVES], total[FALSE_NEGATIVES]
        return float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn > 0 else 0.0
    n_labeled = total[LABELED_FRAMES]
    return float(total[SQUARED_ERRORS] / n_labeled) if n_labeled > 0 else np.nan


def row_chunks(n):
    """
    chunks = row_chunks(n)
    Splits the rows range(n) into slices of at most RIDGE_CHUNK consecutive rows, in order, so that a probe's sums
    can be formed a chunk at a time (ridge_fit).
    Inputs:
    n: the number of rows; int
    Outputs:
    chunks: the slices, covering range(n); list of slice
    """
    return [slice(i, min(i + RIDGE_CHUNK, n)) for i in range(0, n, RIDGE_CHUNK)]


def ridge_fit(features, y, discrete, alphas, relative_alphas=()):
    """
    weights, intercepts = ridge_fit(features, y, discrete, alphas, relative_alphas=())
    Fits a task's linear probes (linear readouts of the embedding that predict the task's labels) for several ridge
    penalties alpha, all from one weighted Gram matrix, in torch on the features' device. Each probe solves the
    problem that sklearn's RidgeClassifier(class_weight='balanced') (discrete task) or Ridge (regression task)
    solves, with an intercept. For a discrete task, the targets t_i and sample weights w_i are balanced_targets':
    t_i = +1 for class 1 and -1 otherwise, w_i = n / (n_classes x the count of row i's class); for a regression task,
    the targets are t_i = y_i and the weights are 1. For each penalty alpha, it minimizes
      sum_i w_i (t_i - x_i . beta - b)^2 + alpha |beta|^2.
    The sums are formed in float64, RIDGE_CHUNK rows at a time: the Gram entries grow with n while alpha is about 1,
    so the systems are ill-conditioned (condition numbers about 1e8 for these embeddings), beyond float32's precision.
    Inputs:
    features: the probes' input rows x_i (the embedding at the training frames): an (n, D) float32 torch tensor on
      any device, or a function that maps a slice of the n rows to their (rows, D) float32 tensor, for rows computed
      on demand such as augmented ones (called on slice(0, 1) to find the device, then twice per slice of
      row_chunks(n))
    y: the label of each row, 0 or 1 for a discrete task; (n,) numpy array
    discrete: whether the task is a classification task; bool
    alphas: the absolute penalties; list of floats
    relative_alphas: the relative penalties: each c gives the penalty c x the mean eigenvalue of the weighted,
      centered Gram matrix sum_i w_i (x_i - xbar)(x_i - xbar)^T, with xbar the weighted mean row; sequence of floats,
      default () for none
    Outputs:
    weights: the probes' weights beta, one column per penalty, the absolute ones first; (D, n_alphas + n_relative)
      float64 torch tensor on the features' device
    intercepts: the probes' intercepts b; (n_alphas + n_relative,) float64 torch tensor. The decision values are
      x @ weights + intercepts; for a discrete task, the prediction is class 1 where they are > 0, as in
      RidgeClassifier.predict.
    """
    # Read the rows through one function of a slice, whether features is a tensor or a function that computes rows on
    # demand, and find their device from the first row
    rows = features.__getitem__ if torch.is_tensor(features) else features  # slice -> (rows, D) tensor
    device = rows(slice(0, 1)).device
    # Make the targets t_i and the sample weights w_i: balanced +-1 targets for a discrete task, the labels with
    # weight 1 for a regression task
    if discrete:
        targets, sample_weights = balanced_targets(y)
    else:
        sample_weights, targets = np.ones(len(y)), y.astype(np.float64)
    sample_weights = torch.as_tensor(sample_weights, dtype=torch.float64, device=device)  # (n,)
    targets = torch.as_tensor(targets, dtype=torch.float64, device=device)  # (n,)
    # Compute, in a first pass over the rows, the weighted mean row xbar and the weighted mean target tbar. Centering
    # the rows and the targets by them separates the intercept from beta: b = tbar - xbar . beta.
    total_weight = sample_weights.sum()
    x_mean = sum(sample_weights[s] @ rows(s).double() for s in row_chunks(len(y))) / total_weight  # (D,)
    t_mean = sample_weights @ targets / total_weight
    # Accumulate, in a second pass, the weighted, centered Gram matrix sum_i w_i (x_i - xbar)(x_i - xbar)^T and the
    # right-hand side sum_i w_i (x_i - xbar)(t_i - tbar), a chunk of rows at a time, so that only one chunk of rows
    # is held in float64 at a time
    n_features = len(x_mean)
    gram = torch.zeros(n_features, n_features, dtype=torch.float64, device=device)  # (D, D)
    rhs = torch.zeros(n_features, dtype=torch.float64, device=device)  # (D,)
    for s in row_chunks(len(y)):
        centered = rows(s).double() - x_mean  # (chunk, D)
        gram += (centered.T * sample_weights[s]) @ centered
        rhs += centered.T @ (sample_weights[s] * (targets[s] - t_mean))
    # List the penalties: the absolute alphas, then each relative alpha c times the mean eigenvalue of the Gram
    # matrix (its trace / D)
    eye = torch.eye(n_features, dtype=torch.float64, device=device)
    mean_eigenvalue = torch.trace(gram) / n_features
    penalties = list(alphas) + [c * mean_eigenvalue for c in relative_alphas]
    # Solve (gram + alpha I) beta = rhs for each penalty alpha, and set each probe's intercept to tbar - xbar . beta
    # (D, n_penalties)
    weights = torch.stack([torch.linalg.solve(gram + alpha * eye, rhs) for alpha in penalties], dim=1)
    return weights, t_mean - x_mean @ weights  # intercepts: (n_penalties,)


def decide(decision, discrete):
    """
    pred = decide(decision, discrete)
    Converts a probe's decision values into predictions.
    Inputs:
    decision: the probe's decision value at each frame (x @ weights + intercept, ridge_fit); (n,) numpy array
    discrete: whether the task is a classification task; bool
    Outputs:
    pred: the prediction at each frame; (n,) numpy array. For a discrete task, 1 where decision > 0 and 0 elsewhere,
      float32; for a regression task, decision itself.
    """
    return (decision > 0).astype(np.float32) if discrete else decision


def combine(preds, discrete, rule):
    """
    combined = combine(preds, discrete, rule)
    Combines the predictions of the different seeds' probes into one prediction per frame. For a discrete task, the
    combined prediction is positive where the mean of the 0/1 predictions is > 0 with rule 'any' (the evaluator's:
    positive if any seed says so), and > 1/2 with any other rule ('majority'). For a regression task, it is the mean.
    Inputs:
    preds: each seed's predictions; list of (n,) arrays, one per seed
    discrete: whether the task is a classification task; bool
    rule: the vote for a discrete task, 'any' or 'majority' (not used for a regression task); str
    Outputs:
    combined: the combined prediction at each frame; (n,) array, float32 0/1 for a discrete task, the mean prediction
      for a regression task
    """
    mean = np.mean(preds, axis=0)
    if not discrete:
        return mean
    return (mean > (0.0 if rule == 'any' else 0.5)).astype(np.float32)


def alpha_label(index):
    """
    label = alpha_label(index)
    Gives the alpha at an index of the alpha grid (ALPHAS, then RELATIVE_ALPHAS) as summary.json records it.
    Inputs:
    index: the index in the alpha grid; int
    Outputs:
    label: for an alpha of the evaluator's grid (index < len(ALPHAS)), its value (float); for a relative alpha,
      '<c> x mean Gram eigenvalue' (str)
    """
    if index < len(ALPHAS):
        return ALPHAS[index]
    return f"{RELATIVE_ALPHAS[index - len(ALPHAS)]:g} x mean Gram eigenvalue"


def choose_alpha(validation, discrete):
    """
    index = choose_alpha(validation, discrete)
    Chooses a task's alpha for the tuned score versions: the alpha of the grid (ALPHAS, then RELATIVE_ALPHAS) whose
    probes score best on the held-out 10% (highest F1 or lowest mean squared error, score_from_counts), from each
    grid alpha's counts() summed over seeds. It falls back to alpha = 1 (ALPHA_ONE): for a discrete task, when the
    held-out frames have no positive labels (which includes having no labels); for a regression task, when they have
    no labels. Scores within ALPHA_TIE_TOLERANCE x (1 + |best|) of the best are ties, which go to the earliest in
    ALPHA_PREFERENCE.
    Inputs:
    validation: each grid alpha's counts on the held-out frames (counts), summed over seeds, one row per grid alpha:
      for a discrete task, TP, FP and FN ((n_grid, N_DISCRETE_COUNTS) array); for a regression task, the sum of
      squared errors and the number of labeled frames ((n_grid, N_REGRESSION_COUNTS) array)
    discrete: whether the task is a classification task; bool
    Outputs:
    index: the chosen index in the alpha grid; int
    """
    # Fall back to alpha = 1 (ALPHA_ONE) when the held-out frames have no positive labels (discrete task) or no
    # labels (regression task), read from the first grid alpha's counts:
    # the held-out positive labels (true positives + false negatives) and labeled frames are the same for every alpha
    if discrete:
        no_targets = validation[0, TRUE_POSITIVES] + validation[0, FALSE_NEGATIVES] == 0
    else:
        no_targets = validation[0, LABELED_FRAMES] == 0
    if no_targets:
        return ALPHA_ONE
    # Score each grid alpha and find the alphas tied with the best (highest F1, lowest mean squared error); the
    # earliest of them in ALPHA_PREFERENCE is chosen
    scores = np.array([score_from_counts(v, discrete) for v in validation])  # (n_grid,)
    best = scores.max() if discrete else scores.min()
    tied = set(np.where(np.isclose(scores, best, rtol=ALPHA_TIE_TOLERANCE, atol=ALPHA_TIE_TOLERANCE))[0].tolist())
    return next(i for i in ALPHA_PREFERENCE if i in tied)


def is_identity(order):
    """
    identity = is_identity(order)
    Checks whether a slot order (see block_permute) leaves every animal in its slot.
    Inputs:
    order: the slot order: new slot i holds the animal of old slot order[i]; (n_slots,) int array
    Outputs:
    identity: True if order[i] == i for every i; bool
    """
    return bool(np.array_equal(order, np.arange(len(order))))


def block_permute(embedding, shared_dims, dims_per_slot, n_slots, device=None):
    """
    permute = block_permute(embedding, shared_dims, dims_per_slot, n_slots, device=None)
    Builds an embedding's animal-permutation function, which gives the embedding that frames would have had with
    their animals in other slots; the augmented per-animal probes train on such rearranged frames (evaluate). The
    embedding must be laid out as shared_dims dims that do not depend on the order of the animals, then one block of
    dims_per_slot dims per animal slot, in slot order, each block the same map of that animal's data (in fit's
    layout, the animal's deviation from the group mean, 0 for a slot without an animal). With one block fewer than
    n_slots, the last slot's block is implicit: minus the sum of the others, as for fit's blocks, since the
    deviations sum to zero over the animals present. Asserts that the embedding's width is shared_dims plus n_slots
    or n_slots - 1 whole blocks.
    Inputs:
    embedding: the embedding of each frame on the challenge's frame axis; (n_frames, D) float32 numpy array
    shared_dims: the number of leading dims that do not depend on the order of the animals; int
    dims_per_slot: the number of dims in each animal's block, at least 1; int
    n_slots: the number of animal slots; int
    device: the torch device of the output (torch_device); None (default) for cuda if available, else cpu. The
      embedding is copied there once, on the first call of permute.
    Outputs:
    permute: function permute(frames, order) -> the embeddings of frames had the animals been rearranged so that new
      slot i holds the animal of old slot order[i], i.e. new block i = old block order[i]. frames are indices on the
      challenge's frame axis ((n,) int64 numpy array), order is a permutation of the slots ((n_slots,) int array),
      and the result is a (len(frames), D) float32 torch tensor on device.
    """
    device = torch_device(device)
    # Count the per-animal blocks: n_slots, or n_slots - 1 when the last slot's block is implicit
    n_blocks = (embedding.shape[1] - shared_dims) // dims_per_slot
    assert shared_dims + n_blocks * dims_per_slot == embedding.shape[1] and n_blocks in (n_slots, n_slots - 1), \
        (embedding.shape, shared_dims, dims_per_slot, n_slots)
    embedding_on_device = None  # the embedding as a tensor on device, set on the first call of permute

    def permute(frames, order):
        """
        frame_embeddings = permute(frames, order)
        Computes the embeddings of frames had the animals been rearranged so that new slot i holds the animal of old
        slot order[i]: new block i = old block order[i], the shared dims unchanged. For the identity order, these are
        the embeddings as they are. On the first call, copies the embedding to device.
        Inputs:
        frames: the frames, as indices on the challenge's frame axis; (n,) int64 numpy array
        order: the new slot order, a permutation of the slots; (n_slots,) int array
        Outputs:
        frame_embeddings: the rearranged embeddings; (n, D) torch tensor of the embedding's dtype on device
        """
        nonlocal embedding_on_device
        # Copy the embedding to device once, on the first call
        if embedding_on_device is None:
            embedding_on_device = torch.as_tensor(embedding).to(device)
        # Take the frames' embeddings, which the identity order leaves as they are
        frame_embeddings = embedding_on_device[torch.as_tensor(frames, device=device)]  # (n, D)
        if is_identity(order):
            return frame_embeddings
        # Split the per-animal dims into one block per slot, adding the implicit last slot's block (minus the sum of
        # the others) when the embedding leaves it out
        # (n, n_blocks, dims_per_slot)
        blocks = frame_embeddings[:, shared_dims:].reshape(len(frame_embeddings), n_blocks, dims_per_slot)
        if n_blocks < n_slots:
            blocks = torch.cat([blocks, -blocks.sum(1, keepdim=True)], dim=1)  # (n, n_slots, dims_per_slot)
        # Rearrange the blocks (new block i = old block order[i]) and keep the first n_blocks of them; the shared dims
        # stay as they are. With an implicit last block, the dropped new last block is again minus the sum of the
        # others, since the n_slots blocks sum to zero.
        new_blocks = blocks[:, torch.as_tensor(order[:n_blocks], device=device)]  # (n, n_blocks, dims_per_slot)
        return torch.cat([frame_embeddings[:, :shared_dims], new_blocks.reshape(len(frame_embeddings), -1)], dim=1)

    return permute


def layout_permute(embedding, summary, n_slots, device=None):
    """
    permute = layout_permute(embedding, summary, n_slots, device=None)
    Builds an embedding's animal-permutation function from the layout its summary.json records. For a layout with
    per-animal blocks (a nonzero 'dims_per_animal' dims per animal, after 'shared_dims' shared dims, taken as 0 if not
    recorded): block_permute. Such layouts are fit's ('reduction' LAYOUT_NAME), and two written by the earlier script
    group_embedding_pca.py (not in this repository): its 'per_animal' (whose blocks are each animal's own state) and
    its 'shared<S>' with per-animal dims. For a layout without per-animal blocks ('dims_per_animal' 0 or not
    recorded; e.g. fit's with --dims_per_animal 0, or 'concat', written by the earlier scripts group_embedding_pca.py
    and fit_combined_embedding.py, whose permutation needs the hidden states): None.
    Inputs:
    embedding: the embedding of each frame on the challenge's frame axis; (n_frames, D) float32 numpy array
    summary: the contents of the embedding's summary.json; dict
    n_slots: the dataset's number of animal slots (the dataset config's n_slots); int
    device: the torch device of the permuted embeddings (block_permute); None (default) for cuda if available, else
      cpu
    Outputs:
    permute: the animal-permutation function permute(frames, order) (block_permute), or None
    """
    if not summary.get('dims_per_animal'):
        return None
    return block_permute(embedding, summary.get('shared_dims') or 0, summary['dims_per_animal'], n_slots, device)


def augmented_rows(label_rows, slot, frames, presence, label_array, copies=None, rng=None):
    """
    row_frames, row_groups, row_labels, orders = augmented_rows(label_rows, slot, frames, presence, label_array,
      copies=None, rng=None)
    Builds the training rows of one animal slot's augmented probe for a per-animal task: every slot's labeled frames
    of the task, among frames, at which `slot` also has an animal, each with the animals rearranged so that the
    labeled animal sits in `slot`. The rows come in groups, each with one rearrangement: for swap augmentation, one
    group per labeled slot; for permutation augmentation, one group per labeled slot, copy, and set of slots with an
    animal that occurs among the labeled slot's rows. The labeled slots are visited in ascending order.
    Inputs:
    label_rows: the task's label_array row for each animal slot; dict {slot: row}
    slot: the animal slot of the probe; int
    frames: the frames to draw rows from (a seed's training frames), as indices on the challenge's frame axis; (n,)
      int64 array
    presence: whether each animal slot has an animal at each frame; dict {slot: (n_frames,) bool array} for every slot
      0 .. n_slots - 1
    label_array: each task's label at each frame of the challenge's frame axis, NaN where unlabeled; (n_tasks,
      n_frames) float array
    copies: the kind of augmentation; None or int, default None. None: swap augmentation: each labeled frame once,
      with the labeled animal's slot and `slot` exchanged and the other animals in place. An int: permutation
      augmentation: each labeled frame `copies` times, with the labeled animal in `slot` and the other animals present
      shuffled at random among the other slots that have an animal, slots without an animal left empty; one random
      arrangement per group.
    rng: the random generator of the arrangements, for permutation augmentation; numpy Generator, default None (for
      swap augmentation)
    Outputs:
    row_frames: each row's frame, as an index on the challenge's frame axis; (N,) int64 array
    row_groups: each row's group index, the rows grouped in ascending group order; (N,) int64 array
    row_labels: each row's label (from label_array); (N,) float array
    orders: each group's slot order: group g's rows are their frames with new slot i holding the animal of old slot
      orders[g, i]; (n_groups, n_slots) int64 array
    """
    # Find which slots have an animal at each of the frames, also as one bitmask per frame (bit k set when slot k has
    # an animal), so that the frames can be grouped by their set of slots with an animal
    n_slots = len(presence)
    present = np.stack([presence[k][frames] for k in range(n_slots)], axis=1)  # (n, n_slots) bool
    occupied_masks = present @ (1 << np.arange(n_slots))  # (n,) each frame's bitmask of the slots with an animal
    groups = []  # each group's rows (indices into frames), their labels, and the group's slot order
    for labeled_slot, row in sorted(label_rows.items()):
        # Keep the frames at which labeled_slot's animal is labeled and `slot` has an animal
        labels = label_array[row, frames]  # (n,)
        keep = ~np.isnan(labels) & present[:, slot] & present[:, labeled_slot]  # (labels lie within presence anyway)
        # Make swap augmentation's one group: every kept frame, with the labeled animal and `slot`'s animal exchanged
        # and the other animals in place
        if copies is None:
            order = np.arange(n_slots)
            order[[labeled_slot, slot]] = order[[slot, labeled_slot]]
            rows = np.where(keep)[0]  # (n_kept,) indices into frames
            groups.append({'rows': rows, 'labels': labels[rows], 'order': order})
            continue
        # Make permutation augmentation's groups: for each copy and each set of slots with an animal among the kept
        # frames, one group of the kept frames with that set, with its own random arrangement: the labeled animal
        # moved into `slot`, the other animals present shuffled among the other slots with an animal, and the slots
        # without an animal left empty. The frames are grouped by their set of slots with an animal because an
        # arrangement may move animals only among slots that have one.
        for _ in range(copies):
            for occupied_mask in np.unique(occupied_masks[keep]):
                occupied = np.where((occupied_mask >> np.arange(n_slots)) & 1)[0]  # the slots with an animal
                order = np.arange(n_slots)
                order[slot] = labeled_slot
                order[occupied[occupied != slot]] = rng.permutation(occupied[occupied != labeled_slot])
                rows = np.where(keep & (occupied_masks == occupied_mask))[0]
                groups.append({'rows': rows, 'labels': labels[rows], 'order': order})
    # Concatenate the groups' rows in group order, with each row's group index, and stack the groups' slot orders
    row_frames = np.concatenate([frames[group['rows']] for group in groups])  # (N,)
    row_groups = np.concatenate([np.full(len(group['rows']), g) for g, group in enumerate(groups)])  # (N,)
    row_labels = np.concatenate([group['labels'] for group in groups])  # (N,)
    return row_frames, row_groups, row_labels, np.stack([group['order'] for group in groups])


def augmented_features(permute, row_frames, row_groups, orders, device):
    """
    rows = augmented_features(permute, row_frames, row_groups, orders, device)
    Builds the function that computes the inputs of the augmented rows on demand, a slice of rows at a time, to pass
    to ridge_fit as features.
    Inputs:
    permute: the embedding's animal-permutation function permute(frames, order) (block_permute)
    row_frames: each row's frame, as an index on the challenge's frame axis (augmented_rows); (N,) int64 array
    row_groups: each row's group index, ascending (augmented_rows); (N,) int64 array
    orders: each group's slot order (augmented_rows); (n_groups, n_slots) int64 array
    device: the torch device of the output
    Outputs:
    rows: function rows(s) -> the inputs of the rows in slice s, row i being the embedding of its frame with the
      animals rearranged by orders[row_groups[i]]; (rows in s, D) float32 torch tensor on device
    """

    def rows(s):
        """
        features = rows(s)
        Computes the inputs of the rows in slice s: the embeddings of each group's frames with the animals rearranged
        by the group's slot order (permute), the groups concatenated in ascending order, which keeps the row order
        since the rows are grouped.
        Inputs:
        s: a slice of the N rows
        Outputs:
        features: the rows' inputs; (rows in s, D) float32 torch tensor on device
        """
        slice_frames, slice_groups = row_frames[s], row_groups[s]
        # rows are grouped, so concatenating the groups in ascending order keeps the row order
        return torch.cat([permute(slice_frames[slice_groups == group], orders[group]).to(device)
                          for group in np.unique(slice_groups)])

    return rows


def column_averages(per_task, columns_spec, discrete_task, test_sets, excluded=()):
    """
    columns = column_averages(per_task, columns_spec, discrete_task, test_sets, excluded=())
    Computes the columns of the score tables: each category's mean score and Avg. F1, each over the tasks not
    excluded.
    Inputs:
    per_task: each task's score on each test set; dict {task: {test set: float}}
    columns_spec: the tasks of each category column (the dataset config's category_columns); dict {column name: list
      of task names}
    discrete_task: whether each task is a classification task; dict {task: bool}
    test_sets: the names of the test sets to average; iterable of str
    excluded: the tasks left out of every average (the dataset config's excluded_from_averages; their scores in
      per_task are not used); iterable, default () for none
    Outputs:
    columns: the averages on each test set; dict {test set: {column name: the mean score of its tasks, 'Avg. F1': the
      mean over the classification tasks of all columns, and 'Avg. MSE': the mean over the regression tasks, present
      only if there are any}}, floats
    """
    # Drop the excluded tasks from every column, and split the remaining ones into the classification tasks (for
    # Avg. F1) and the regression tasks (for Avg. MSE)
    columns_spec = {col: [t for t in tasks if t not in excluded] for col, tasks in columns_spec.items()}
    classification = [t for tasks in columns_spec.values() for t in tasks if discrete_task[t]]
    regression = [t for tasks in columns_spec.values() for t in tasks if not discrete_task[t]]
    # Average on each test set: each column over its tasks, Avg. F1 over the classification tasks of all columns,
    # and Avg. MSE over the regression tasks, when there are any
    columns = {}
    for test in test_sets:
        columns[test] = {col: float(np.mean([per_task[t][test] for t in tasks])) for col, tasks in columns_spec.items()}
        columns[test]['Avg. F1'] = float(np.mean([per_task[t][test] for t in classification]))
        if regression:
            columns[test]['Avg. MSE'] = float(np.mean([per_task[t][test] for t in regression]))
    return columns


def print_table(columns, title):
    """
    print_table(columns, title)
    Prints the column averages (column_averages) as a Markdown table, one row per test set, after a blank line and a
    title line. Values have 4 decimals in the MSE columns, 'Exp. day' and 'Time of day', and 3 decimals in the others.
    Inputs:
    columns: the averages on each test set, every test set with the same columns (column_averages); dict {test set:
      {column name: float}}
    title: the title line; str
    """
    # Take the column names from the first test set, since every test set has the same columns
    header = list(next(iter(columns.values())))
    print(f'\n{title}\n| Test set | ' + ' | '.join(header) + ' |')
    print('|' + '---|' * (len(header) + 1))
    for test in columns:
        print(f'| {test} | ' + ' | '.join(f"{columns[test][c]:.4f}" if 'MSE' in c or c in ('Exp. day', 'Time of day')
                                           else f"{columns[test][c]:.3f}" for c in header) + ' |')


def check_frame_map(submission_frames, frame_map):
    """
    check_frame_map(submission_frames, frame_map)
    Checks that an embedding's frames are where the labels file has them: raises ValueError, naming the clips that
    differ, unless every clip of the labels file's frame_number_map has the same (start, end) in the embedding's
    frame_number_map.
    Inputs:
    submission_frames: the frames of each clip in the embedding (its frame_number_map); dict {sequence id: (start,
      end)}
    frame_map: the frames of each clip in the labels file (its frame_number_map); dict {sequence id: (start, end)}
    """
    mismatched = [sequence_id for sequence_id, frames in frame_map.items()
                  if sequence_id not in submission_frames or tuple(submission_frames[sequence_id]) != tuple(frames)]
    if mismatched:
        raise ValueError(f"the embedding's frame_number_map is missing or differs from the labels file's for "
                         f"{len(mismatched)} clips: {mismatched}")


def evaluation_tasks(labels, dataset):
    """
    tasks, task_seeds = evaluation_tasks(labels, dataset)
    Lists the tasks to score: the labels file's tasks that the dataset's task file lists (every task, for a dataset
    config whose tasks_file is null), with each task's unique name and type, and the per-animal tasks grouped by
    behavior. Reads the task file, if the dataset has one.
    Inputs:
    labels: the dataset's labels file contents (load_labels); dict with 'vocabulary' (each task's name, by label_array
      row) and 'task_type' (each task's type, 'Discrete' for a classification task, by row)
    dataset: the dataset record (load_dataset), whose tasks_file and compiled_per_animal_task_pattern are read; dict
    Outputs:
    tasks: the tasks scored; dict with
      'rows': the label_array rows of the tasks scored, ascending; list of int
      'names': each task's unique name (unique_names), by label_array row; list of str
      'discrete_row': whether each scored task is a classification task; dict {row: bool}
      'slot_rows': the per-animal tasks' rows (the names that the dataset's per_animal_task_pattern matches, its
        groups giving the behavior and the slot; for flies '<behavior>_singletask_fly_<slot>'), by behavior and animal
        slot; dict {behavior: {slot: row}}, empty for a dataset without per-animal tasks
      'behavior_of_row': each per-animal task's behavior, by row; dict {row: behavior}
      'discrete_task': whether each scored task is a classification task, with the per-animal tasks combined per
        behavior; dict {task name or behavior: bool}
    task_seeds: the evaluator seeds of the task file, or DEFAULT_SEEDS for a dataset without one; list of int
    """
    # Read the names of the tasks to score and the evaluator seeds from the dataset's task file; without one, score
    # every task of the vocabulary with DEFAULT_SEEDS
    vocabulary = list(labels['vocabulary'])
    task_ids, task_seeds = vocabulary, DEFAULT_SEEDS
    if dataset['tasks_file'] is not None:
        with open(dataset['tasks_file']) as f:
            task_info = json.load(f)
        task_ids, task_seeds = task_info['task_id_list'], task_info['seeds']
    # Keep the rows whose vocabulary name is listed (both rows of a name that appears twice, such as 'control'), and
    # record whether each is a classification task
    names = unique_names(vocabulary)
    rows = [row for row, task in enumerate(vocabulary) if task in task_ids]
    discrete_row = {row: labels['task_type'][row] == 'Discrete' for row in rows}
    # Group the per-animal tasks by behavior and slot, and record, by task name, whether each task is a classification
    # task; a per-animal behavior has one entry, which each of its slots' tasks sets in turn
    pattern = dataset['compiled_per_animal_task_pattern']  # None: no per-animal tasks
    slot_rows, behavior_of_row, discrete_task = {}, {}, {}
    for row in rows:
        match = None if pattern is None else pattern.match(names[row])
        if match:
            behavior_of_row[row] = match.group(1)
            slot_rows.setdefault(match.group(1), {})[int(match.group(2))] = row
        discrete_task[behavior_of_row.get(row, names[row])] = discrete_row[row]
    return {'rows': rows, 'names': names, 'discrete_row': discrete_row, 'slot_rows': slot_rows,
            'behavior_of_row': behavior_of_row, 'discrete_task': discrete_task}, task_seeds


def predicted_frames(frame_map, splits, test_sets, n_frames):
    """
    predicted, in_test_set = predicted_frames(frame_map, splits, test_sets, n_frames)
    Finds the frames that the probes predict: those of every challenge split of the chosen test sets (the evaluator
    concatenates private then public; frame order does not change F1 or MSE), and which of them belong to each test
    set.
    Inputs:
    frame_map: the frames of each clip on the challenge's frame axis (the challenge's frame_number_map); dict
      {sequence id: (start, end)}
    splits: the sequence ids of the clips of each of the challenge's splits (the dataset's splits file); dict {split
      name: list of sequence ids}
    test_sets: the test sets scored, each with its challenge splits (entries of TEST_SETS); dict {test set: list of
      split names}
    n_frames: the number of frames on the challenge's frame axis; int
    Outputs:
    predicted: whether each frame on the challenge's frame axis is predicted; (n_frames,) bool array
    in_test_set: whether each predicted frame belongs to each test set; dict {test set: (n_predicted,) bool array}, in
      the order of test_sets
    """
    # Mark each test set's frames on the challenge's frame axis: those of the clips of its challenge splits
    test_index = {name: frame_index(frame_map, [s for key in keys for s in splits[key]], n_frames)
                  for name, keys in test_sets.items()}  # {test set: (n_frames,) bool array}
    # Mark the predicted frames: those of the clips of every challenge split of the test sets, each split once
    predicted = frame_index(frame_map, [s for key in sorted({k for keys in test_sets.values() for k in keys})
                                        for s in splits[key]], n_frames)
    return predicted, {name: index[predicted] for name, index in test_index.items()}


def decision_values(features, probe, alpha_index=None):
    """
    decisions = decision_values(features, probe, alpha_index=None)
    Computes probes' decision values, features @ weights + intercepts, in float64, as a numpy array.
    Inputs:
    features: the probes' inputs; (n, D) torch tensor on the probe's device
    probe: one seed's probes of a task, one per alpha of the grid (ridge_fit); dict with 'weights' ((D, n_grid)
      float64 torch tensor) and 'intercepts' ((n_grid,) float64 torch tensor)
    alpha_index: the index of one alpha in the alpha grid; int. None (default): every alpha of the grid.
    Outputs:
    decisions: the decision values; float64 numpy array, (n,) for one grid index, (n, n_grid) for every alpha of the
      grid
    """
    weights, intercepts = probe['weights'], probe['intercepts']
    if alpha_index is not None:
        weights, intercepts = weights[:, alpha_index], intercepts[alpha_index]
    return (features.double() @ weights + intercepts).cpu().numpy()


def probe_result(probe, heldout_embedding, heldout_labels, predicted_embedding_float64, discrete, device):
    """
    result = probe_result(probe, heldout_embedding, heldout_labels, predicted_embedding_float64, discrete, device)
    Evaluates one seed's probes of a task, one per alpha of the grid: their counts on the labeled held-out frames,
    from which the tuned score versions choose the task's alpha (choose_alpha), and the alpha = 1 probe's predictions
    on the predicted frames (the official score's).
    Inputs:
    probe: the probes (ridge_fit); dict with 'weights' ((D, n_grid) float64 torch tensor) and 'intercepts'
      ((n_grid,) float64 torch tensor)
    heldout_embedding: the embedding of the seed's held-out frames; (n_heldout, D) torch tensor on device
    heldout_labels: the task's label at each held-out frame, NaN where unlabeled; (n_heldout,) float array
    predicted_embedding_float64: the embedding of the predicted frames (those of the chosen test sets);
      (n_predicted, D) float64 torch tensor on device
    discrete: whether the task is a classification task; bool
    device: the torch device of heldout_embedding
    Outputs:
    result: dict with 'probe' (probe), 'validation' (each grid alpha's counts on the labeled held-out frames, one row
      per alpha (counts); (n_grid, N_DISCRETE_COUNTS or N_REGRESSION_COUNTS) float64 array) and 'prediction' (the
      alpha = 1 probe's predictions (decide); (n_predicted,) numpy array)
    """
    # Compute each grid alpha's counts() on the labeled held-out frames, from which choose_alpha chooses the tuned
    # alpha; validation: (n_grid, N_DISCRETE_COUNTS or N_REGRESSION_COUNTS)
    labeled = np.where(~np.isnan(heldout_labels))[0]  # (n_labeled,)
    # (n_labeled, n_grid)
    decisions = decision_values(heldout_embedding[torch.as_tensor(labeled, device=device)], probe)
    validation = np.stack([counts(heldout_labels[labeled], decide(decisions[:, a], discrete), discrete)
                           for a in range(decisions.shape[1])])
    # Predict the predicted frames with the alpha = 1 probe, for the score versions with alpha 1
    prediction = decide(decision_values(predicted_embedding_float64, probe, ALPHA_ONE), discrete)
    return {'probe': probe, 'validation': validation, 'prediction': prediction}


def fit_standard_probes(embedding, train_index, heldout_index, heldout_embedding, label_array, tasks,
                        predicted_embedding, predicted_embedding_float64, use_sklearn, device):
    """
    seed_results, agreement = fit_standard_probes(embedding, train_index, heldout_index, heldout_embedding,
      label_array, tasks, predicted_embedding, predicted_embedding_float64, use_sklearn, device)
    Fits one seed's standard probes: for each task, probes for every alpha of the grid (ALPHAS, then
    RELATIVE_ALPHAS) on the embedding at the labeled frames of the seed's training clips (ridge_fit), evaluated by
    probe_result. With use_sklearn, a task's official alpha = 1 predictions are instead those of sklearn's
    RidgeClassifier(class_weight='balanced', alpha=OFFICIAL_ALPHA) (discrete task) or Ridge(alpha=OFFICIAL_ALPHA)
    fit on the same frames, and the fraction of predicted frames on which the two agree (within
    SKLEARN_AGREEMENT_TOLERANCE) is recorded.
    Inputs:
    embedding: the embedding of each frame on the challenge's frame axis; (n_frames, D) float32 numpy array
    train_index: whether each frame belongs to the seed's training clips; (n_frames,) bool array
    heldout_index: whether each frame belongs to the seed's held-out clips; (n_frames,) bool array
    heldout_embedding: the embedding of the held-out frames, embedding[heldout_index]; (n_heldout, D) torch tensor on
      device
    label_array: each task's label at each frame, NaN where unlabeled; (n_tasks, n_frames) float array
    tasks: the tasks scored (evaluation_tasks); dict with 'rows' and 'discrete_row'
    predicted_embedding: the embedding of the predicted frames; (n_predicted, D) float32 numpy array
    predicted_embedding_float64: the same embedding; (n_predicted, D) float64 torch tensor on device
    use_sklearn: whether to take the official alpha = 1 predictions from sklearn; bool
    device: the torch device for the probes
    Outputs:
    seed_results: each task's result (probe_result), with sklearn's alpha = 1 predictions as 'prediction' when
      use_sklearn; dict {row: dict}, in the order of tasks['rows']
    agreement: with use_sklearn, for each task, the fraction of predicted frames where the float64 alpha = 1 probe's
      prediction matches sklearn's; list of float, empty without use_sklearn
    """
    # Put the embedding of the seed's training frames on device once, for every task
    train_embedding = embedding[train_index]  # (n_train, D) float32
    train_embedding_tensor = torch.as_tensor(train_embedding, device=device)
    seed_results, agreement = {}, []
    for row in tasks['rows']:
        # Fit the task's probes for every grid alpha on its labeled training frames, and evaluate them on the
        # held-out and predicted frames
        discrete = tasks['discrete_row'][row]
        y = label_array[row, train_index]  # (n_train,)
        labeled = np.where(~np.isnan(y))[0]  # (n_labeled,) indices into the training frames
        weights, intercepts = ridge_fit(train_embedding_tensor[torch.as_tensor(labeled, device=device)], y[labeled],
                                        discrete, ALPHAS, RELATIVE_ALPHAS)
        result = probe_result({'weights': weights, 'intercepts': intercepts}, heldout_embedding,
                              label_array[row, heldout_index], predicted_embedding_float64, discrete, device)
        # With use_sklearn, replace the alpha = 1 predictions by those of sklearn's probe (the evaluator's own) fit on
        # the same frames, and record the fraction of predicted frames on which the two agree
        if use_sklearn:
            model = (RidgeClassifier(class_weight='balanced', alpha=OFFICIAL_ALPHA) if discrete
                     else Ridge(alpha=OFFICIAL_ALPHA))
            official = model.fit(train_embedding[labeled], y[labeled]).predict(predicted_embedding)
            agreement.append(float(np.mean(np.isclose(result['prediction'], official, rtol=SKLEARN_AGREEMENT_TOLERANCE,
                                                      atol=SKLEARN_AGREEMENT_TOLERANCE))))
            result['prediction'] = official
        seed_results[row] = result
    return seed_results, agreement


def fit_augmented_probes(permute, seed, train_index, heldout_index, heldout_embedding, label_array, tasks, presence,
                         copies, predicted_embedding_float64, device):
    """
    seed_results, n_rows = fit_augmented_probes(permute, seed, train_index, heldout_index, heldout_embedding,
      label_array, tasks, presence, copies, predicted_embedding_float64, device)
    Fits one seed's augmented probes of one augmentation, for the per-animal tasks: each animal slot's probe for a
    per-animal task trains on every slot's labeled frames of the task in the seed's training clips, each with the
    labeled animal moved into the probe's slot (augmented_rows, augmented_features), for every alpha of the grid
    (ridge_fit), and is evaluated by probe_result. The random arrangements of permutation augmentation are seeded by
    the seed and the task's row, so they are reproducible.
    Inputs:
    permute: the embedding's animal-permutation function permute(frames, order) (block_permute)
    seed: the evaluator seed; int
    train_index: whether each frame belongs to the seed's training clips; (n_frames,) bool array
    heldout_index: whether each frame belongs to the seed's held-out clips; (n_frames,) bool array
    heldout_embedding: the embedding of the held-out frames, embedding[heldout_index]; (n_heldout, D) torch tensor on
      device
    label_array: each task's label at each frame, NaN where unlabeled; (n_tasks, n_frames) float array
    tasks: the tasks scored (evaluation_tasks); dict with 'slot_rows' and 'discrete_row'
    presence: whether each animal slot has an animal at each frame (the presence task's labeled frames); dict {slot:
      (n_frames,) bool array}
    copies: the augmentation's copies per labeled frame (AUGMENTATIONS' 'copies'); None for swap augmentation, an int
      for permutation augmentation
    predicted_embedding_float64: the embedding of the predicted frames; (n_predicted, D) float64 torch tensor on
      device
    device: the torch device for the probes
    Outputs:
    seed_results: each per-animal task's result (probe_result); dict {row: dict}, behavior by behavior and, within a
      behavior, in the order of its slots in tasks['slot_rows']
    n_rows: the number of augmented training rows, summed over the per-animal probes; int
    """
    train_frames = np.where(train_index)[0]  # (n_train,) challenge frame indices
    seed_results, n_rows = {}, 0
    for label_rows in tasks['slot_rows'].values():
        for slot, row in label_rows.items():
            # Build the slot's augmented training rows, fit its probes for every grid alpha on them (their inputs
            # computed a chunk at a time by augmented_features), and evaluate the probes on the held-out and predicted
            # frames' embeddings as they are, not rearranged
            discrete = tasks['discrete_row'][row]
            rng = np.random.default_rng([seed, row])  # the arrangements of permutation augmentation
            row_frames, row_groups, row_labels, orders = augmented_rows(label_rows, slot, train_frames, presence,
                                                                        label_array, copies, rng)
            n_rows += len(row_labels)
            weights, intercepts = ridge_fit(augmented_features(permute, row_frames, row_groups, orders, device),
                                            row_labels, discrete, ALPHAS, RELATIVE_ALPHAS)
            seed_results[row] = probe_result({'weights': weights, 'intercepts': intercepts}, heldout_embedding,
                                             label_array[row, heldout_index], predicted_embedding_float64, discrete,
                                             device)
    return seed_results, n_rows


def add_seed_results(results, seed_results):
    """
    add_seed_results(results, seed_results)
    Adds one seed's results to a probe set's results, in place: each task's probes and alpha = 1 predictions are
    appended to its lists over seeds, and its held-out counts are added to its sum over seeds. A task's first seed
    adds its row to each dict.
    Inputs:
    results: one probe set's results, modified in place; dict with 'probes' ({row: list over seeds of probe dicts}),
      'predictions' ({row: list over seeds of (n_predicted,) arrays}) and 'validation' ({row: (n_grid, n_counts)
      array, summed over seeds})
    seed_results: one seed's results (probe_result for each task); dict {row: dict}
    """
    for row, result in seed_results.items():
        results['probes'].setdefault(row, []).append(result['probe'])
        results['validation'][row] = results['validation'].get(row, 0) + result['validation']
        results['predictions'].setdefault(row, []).append(result['prediction'])


def tuned_alphas(results, tasks, predicted_embedding_float64):
    """
    chosen, tuned_predictions = tuned_alphas(results, tasks, predicted_embedding_float64)
    Chooses, for each probe set, each task's alpha for the tuned score versions from its held-out counts summed over
    seeds (choose_alpha), and predicts the predicted frames with each seed's probe at that alpha.
    Inputs:
    results: each probe set's results; dict {probe set tag: dict with 'probes' and 'validation' (add_seed_results),
      each with every row of tasks['rows']}
    tasks: the tasks scored (evaluation_tasks); dict with 'rows' and 'discrete_row'
    predicted_embedding_float64: the embedding of the predicted frames; (n_predicted, D) float64 torch tensor on the
      probes' device
    Outputs:
    chosen: each task's chosen index in the alpha grid, by probe set; dict {tag: {row: int}}
    tuned_predictions: each seed's predictions (decide) at the chosen alpha, by probe set; dict {tag: {row: list over
      seeds of (n_predicted,) arrays}}, the rows in the order of tasks['rows']
    """
    chosen, tuned_predictions = {}, {}
    for tag, result in results.items():
        # Choose each task's alpha from its held-out counts summed over the seeds
        chosen[tag] = {row: choose_alpha(result['validation'][row], tasks['discrete_row'][row])
                       for row in tasks['rows']}
        # Predict the predicted frames with each seed's probe at the task's chosen alpha
        tuned_predictions[tag] = {
            row: [decide(decision_values(predicted_embedding_float64, probe, chosen[tag][row]),
                         tasks['discrete_row'][row])
                  for probe in result['probes'][row]] for row in tasks['rows']}
    return chosen, tuned_predictions


def score_combined_predictions(combined, tasks, label_array, predicted, in_test_set):
    """
    per_task, per_task_pooled = score_combined_predictions(combined, tasks, label_array, predicted, in_test_set)
    Scores one base score version's combined predictions (the seeds' predictions combined by combine), task by task,
    on each test set. A per-animal task's slots are grouped by their behavior (evaluation_tasks' 'behavior_of_row').
    Asserts that each per-animal slot's counts reproduce its score (score_from_counts against task_score).
    Inputs:
    combined: the combined predictions on the predicted frames (combine); dict {task row: (n_predicted,) array}
    tasks: the tasks scored (evaluation_tasks); dict with 'names', 'discrete_row', 'behavior_of_row' and
      'discrete_task'
    label_array: each task's label at each frame, NaN where unlabeled; (n_tasks, n_frames) float array
    predicted: whether each frame on the challenge's frame axis is predicted; (n_frames,) bool array
    in_test_set: whether each predicted frame belongs to each test set; dict {test set: (n_predicted,) bool array}
    Outputs:
    per_task: each task's score on each test set; dict {task: {test set: float}}, the tasks in the order of combined
      (a per-animal behavior at its first slot). Each per-animal behavior's score is the mean over its slots (as the
      evaluator computes it), taken with np.nanmean, so a slot without labeled frames in the test set is left out.
    per_task_pooled: the same, with each per-animal behavior scored on its slots' labeled frames pooled (counts summed
      over slots); the other tasks' entries are per_task's; dict {task: {test set: float}}
    """
    slot_scores = {}  # task or behavior -> its scores on each test set, one per slot for a per-animal behavior
    behavior_counts = {}  # per-animal behavior -> {test set: counts() summed over its slots}
    for row, prediction in combined.items():
        # Score the row's prediction on each test set, listing a per-animal task's scores under its behavior
        discrete = tasks['discrete_row'][row]
        task = tasks['behavior_of_row'].get(row, tasks['names'][row])
        y_predicted = label_array[row, predicted]  # (n_predicted,)
        row_scores = {test_set: task_score(y_predicted[in_set], prediction[in_set], discrete)
                      for test_set, in_set in in_test_set.items()}
        slot_scores.setdefault(task, []).append(row_scores)
        # Add a per-animal task's counts on each test set to its behavior's sums over slots, for the pooled score
        if row not in tasks['behavior_of_row']:
            continue
        for test_set, in_set in in_test_set.items():
            set_counts = counts(y_predicted[in_set], prediction[in_set], discrete)
            # the counts reproduce sklearn's score for this slot alone
            assert np.isnan(row_scores[test_set]) or np.isclose(score_from_counts(set_counts, discrete),
                                                                row_scores[test_set]), (tasks['names'][row], test_set)
            totals = behavior_counts.setdefault(task, {})
            totals[test_set] = totals.get(test_set, 0) + set_counts
    # Score each task from its entries: per_task is their mean (a task that is not per-animal has one entry; np.nanmean
    # leaves out the slots without labeled test frames), and per_task_pooled is the score of the counts summed over
    # slots for a per-animal behavior, and per_task's entry for any other task
    per_task, per_task_pooled = {}, {}
    for task, task_slot_scores in slot_scores.items():
        per_task[task] = {test_set: float(np.nanmean([scores[test_set] for scores in task_slot_scores]))
                          for test_set in in_test_set}
        if task in behavior_counts:
            per_task_pooled[task] = {test_set: score_from_counts(behavior_counts[task][test_set],
                                                                 tasks['discrete_task'][task])
                                     for test_set in in_test_set}
        else:
            per_task_pooled[task] = per_task[task]
    return per_task, per_task_pooled


def score_versions(results, tuned_predictions, tasks, label_array, predicted, in_test_set):
    """
    versions, titles = score_versions(results, tuned_predictions, tasks, label_array, predicted, in_test_set)
    Scores every score version (score_combined_predictions): for each probe set, each base score version of
    BASE_SCORE_VERSIONS (alpha 1 or chosen, any or majority vote over the seeds, combine), with the per-animal tasks as
    slot means and, when there are per-animal tasks, pooled. The suffix of a score version is
    <base suffix>[POOLED_SUFFIX][augmentation suffix].
    Inputs:
    results: each probe set's results; dict {probe set tag ('' for the standard probes, or a key of AUGMENTATIONS):
      dict with 'predictions' (each seed's alpha = 1 predictions; {row: list of (n_predicted,) arrays})}
    tuned_predictions: each seed's predictions at the chosen alpha (tuned_alphas); dict {tag: {row: list of
      (n_predicted,) arrays}}
    tasks: the tasks scored (evaluation_tasks); dict
    label_array: each task's label at each frame, NaN where unlabeled; (n_tasks, n_frames) float array
    predicted: whether each frame on the challenge's frame axis is predicted; (n_frames,) bool array
    in_test_set: whether each predicted frame belongs to each test set; dict {test set: (n_predicted,) bool array}
    Outputs:
    versions: each score version's per-task scores (score_combined_predictions); dict {suffix: {task: {test set:
      float}}}
    titles: each score version's table title; dict {suffix: str}
    """
    versions, titles = {}, {}
    for tag, result in results.items():
        # Name the augmentation of the probe set's per-animal probes in its titles (nothing for the standard probes)
        note = f"; per-animal probes {AUGMENTATIONS[tag]['name']}" if tag else ''
        for base_suffix, base_version in BASE_SCORE_VERSIONS.items():
            # Combine the seeds' alpha = 1 or chosen-alpha predictions by the base version's vote, and score them
            alpha, vote, description = base_version['alpha'], base_version['vote'], base_version['description']
            version_predictions = result['predictions'] if alpha == '1' else tuned_predictions[tag]
            combined = {row: combine(seed_predictions, tasks['discrete_row'][row], vote)
                        for row, seed_predictions in version_predictions.items()}
            slot_mean, pooled = score_combined_predictions(combined, tasks, label_array, predicted, in_test_set)
            versions[base_suffix + tag] = slot_mean
            titles[base_suffix + tag] = f'{description}; per-animal tasks: mean over animal slots{note}'
            if tasks['slot_rows']:  # without per-animal tasks (as for mice), pooled = slot mean
                versions[f'{base_suffix}{POOLED_SUFFIX}{tag}'] = pooled
                titles[f'{base_suffix}{POOLED_SUFFIX}{tag}'] = (f'{description}; per-animal tasks: labeled frames '
                                                                f'pooled over animal slots{note}')
    return versions, titles


def per_task_csv(versions, test_set_names):
    """
    text = per_task_csv(versions, test_set_names)
    Formats the per-task scores as per_task.csv: a header 'task,' followed by one column '<test set><suffix>' per
    score version and test set, then one row per task of the official score version ('') with each score to 5
    decimals.
    Inputs:
    versions: each score version's per-task scores (score_versions); dict {suffix: {task: {test set: float}}}, with
      ''
    test_set_names: the test sets scored, in column order; list of str
    Outputs:
    text: the file's contents, each line ending in a newline; str
    """
    lines = ['task,' + ','.join(f'{test_set}{suffix}' for suffix in versions for test_set in test_set_names)]
    # Add one row per task, in the order of the official score version's tasks (every score version has the same
    # tasks)
    for name in versions['']:
        lines.append(name + ',' + ','.join(f'{scores[name][test_set]:.5f}' for scores in versions.values()
                                           for test_set in test_set_names))
    return ''.join(line + '\n' for line in lines)


def write_evaluation(out_dir, header, versions, titles, dataset, discrete_task, test_set_names):
    """
    summary = write_evaluation(out_dir, header, versions, titles, dataset, discrete_task, test_set_names)
    Writes an evaluation's outputs into out_dir, each through a temporary file: per_task.csv (per_task_csv), then
    SUMMARY_FILE (the header followed by, for each score version, its per-task scores and column averages). Prints
    each score version's column averages as a table (print_table) before SUMMARY_FILE is written.
    Inputs:
    out_dir: the evaluation directory, which exists; str
    header: the summary's first entries (settings and chosen alphas; evaluate's summary); dict
    versions: each score version's per-task scores (score_versions); dict {suffix: {task: {test set: float}}}
    titles: each score version's table title; dict {suffix: str}
    dataset: the dataset record (load_dataset), whose category_columns and excluded_from_averages are read; dict
    discrete_task: whether each task is a classification task (evaluation_tasks); dict {task: bool}
    test_set_names: the test sets scored; list of str
    Outputs:
    summary: header with 'per_task<suffix>' (versions[suffix]) and 'columns<suffix>' (column_averages) added for each
      suffix, as written to SUMMARY_FILE; dict
    """
    write_text_atomic(os.path.join(out_dir, 'per_task.csv'), per_task_csv(versions, test_set_names))
    # Add each score version's per-task scores and column averages to a copy of header, printing each version's
    # table
    summary = dict(header)
    for suffix, per_task_scores in versions.items():
        column_scores = column_averages(per_task_scores, dataset['category_columns'], discrete_task, test_set_names,
                                        dataset['excluded_from_averages'])
        summary[f'per_task{suffix}'] = per_task_scores
        summary[f'columns{suffix}'] = column_scores
        print_table(column_scores, titles[suffix])
    write_json_atomic(os.path.join(out_dir, SUMMARY_FILE), summary, indent=2)
    return summary


def evaluate(embedding, submission_frames, out_dir, test_set_names, dataset, use_sklearn=False, embedding_origin=None,
             device=None, labels=None, permute=None, seeds=None):
    """
    summary = evaluate(embedding, submission_frames, out_dir, test_set_names, dataset, use_sklearn=False,
      embedding_origin=None, device=None, labels=None, permute=None, seeds=None)
    Scores an embedding with the official and the other score versions (module docstring, Scoring): for each task,
    linear probes trained on the embedding at SubmissionTrain's labeled frames predict the labels of the test sets'
    frames. Each per-animal behavior (one task per animal slot) is scored in two ways: as the mean of its slots'
    scores, and on its slots' labeled frames pooled. The tasks scored are the labels file's tasks listed in the
    dataset's task file (every task, for a dataset config whose tasks_file is null; evaluation_tasks). For each seed,
    probes for every alpha of the grid (ALPHAS, then RELATIVE_ALPHAS) are fit (ridge_fit) on the labeled frames of the
    90% of SubmissionTrain left after holding out 10% (fit_standard_probes, fit_augmented_probes); their counts on the
    held-out 10%, summed over seeds, choose each task's alpha for the tuned score versions (tuned_alphas). Every score
    version is then scored (score_versions) and written (write_evaluation). The augmented per-animal probes are
    computed when permute is given and the dataset's presence task (the per-animal task labeled exactly where its
    slot has an animal) is among its per-animal tasks; when permute is given and it is not, a message is printed and
    they are skipped.
    Creates out_dir if needed and writes in it per_task.csv (one row per task, per-animal tasks combined per behavior;
    one column '<test set><suffix>' per score suffix and test set) and SUMMARY_FILE (the output summary). Prints
    progress lines and the column tables (print_table). Ignores sklearn's UndefinedMetricWarning while scoring (the
    F1 of a task without positives is 0). Raises ValueError if submission_frames does not agree with the labels
    file's frame_number_map (check_frame_map).
    Inputs:
    embedding: the embedding of each frame on the challenge's frame axis; (n_frames, D) float32 numpy array
    submission_frames: the frames of each clip in the embedding (the embedding's frame_number_map); dict {sequence
      id: (start, end)}
    out_dir: the evaluation directory; str
    test_set_names: the test sets to predict and score, keys of TEST_SETS (e.g. FIT_TEST_SETS); iterable of str
    dataset: the dataset record (load_dataset), which gives the challenge's files and tables; dict
    use_sklearn: whether to fit the official alpha = 1 probes with sklearn, the exact replica of the evaluator
      (slower), instead of taking them from the float64 solves of all alphas, and record their agreement; bool,
      default False
    embedding_origin: where the embedding comes from (e.g. {'mapping': its directory}), recorded in the summary as
      'source'; dict, default None
    device: the torch device for the probes (torch_device); None (default) for cuda if available, else cpu
    labels: the dataset's labels file contents (load_labels), if already loaded: 'frame_number_map', 'vocabulary',
      'task_type' and 'label_array' (each task's label at each frame, NaN where unlabeled; (n_tasks, n_frames));
      dict. None (default): they are loaded from the dataset's labels_file.
    permute: the embedding's animal-permutation function (block_permute, layout_permute, or a fit script's), or None
      (default): permute(frames, order) -> the embeddings of frames ((n,) int64, challenge frame axis) with the
      animals rearranged so that new slot i holds the animal of old slot order[i]; (len(frames), D) float32 tensor.
      When the augmented probes are computed, every score is also computed with each augmentation's per-animal probes
      (AUGMENTATIONS; suffix appended; the other tasks' probes are the same).
    seeds: the evaluator seeds, each holding out a different 10% of SubmissionTrain; list of int. None (default): the
      task file's seeds (42, 43, 44 for flies), or DEFAULT_SEEDS for a dataset without a task file. Other seeds
      measure how much the scores depend on which 10% is held out.
    Outputs:
    summary: the scores and settings, as written to SUMMARY_FILE; dict with 'source' (embedding_origin), 'seeds',
      'alpha' (OFFICIAL_ALPHA), 'alphas', 'relative_alphas', 'test_sets', 'official_probes' ('sklearn' or 'float64
      ridge_fit'), 'chosen_alpha' (each task's chosen alpha; {task name: alpha_label}),
      'alpha1_agreement_with_sklearn' ({'min', 'mean'} with use_sklearn, else None), 'augmentations' ({suffix:
      {'name', 'copies'}}), 'chosen_alpha<augmentation suffix>' ({per-animal task name: alpha_label}), and, for each
      score version's suffix (<base suffix>[_pooled][augmentation suffix], BASE_SCORE_VERSIONS and AUGMENTATIONS;
      '_pooled' only with per-animal tasks), 'per_task<suffix>' (each task's score on each test set, per-animal tasks
      combined per behavior; {task: {test set: score}}) and 'columns<suffix>' (column_averages)
    """
    test_sets = {name: TEST_SETS[name] for name in test_set_names}
    os.makedirs(out_dir, exist_ok=True)
    device = torch_device(device)

    # task setup
    # Load the labels if they are not given, and check that the embedding's clips are at the labels file's frames
    if labels is None:
        labels = load_labels(dataset)
    frame_map = labels['frame_number_map']
    label_array = labels['label_array']  # (n_tasks, n_frames), NaN where unlabeled
    check_frame_map(submission_frames, frame_map)
    # Read the challenge's splits, the tasks to score and the evaluator seeds, and find the frames to predict
    with open(dataset['splits_file']) as f:
        splits = json.load(f)
    tasks, task_seeds = evaluation_tasks(labels, dataset)
    seeds = task_seeds if seeds is None else list(seeds)
    n_frames = embedding.shape[0]
    predicted, in_test_set = predicted_frames(frame_map, splits, test_sets, n_frames)
    # Fit augmented probes only when permute is given and the dataset's presence task is among its per-animal tasks,
    # since its labeled frames give where each slot has an animal
    if permute is not None and dataset['presence_task'] not in tasks['slot_rows']:
        print("no per-animal presence task: no augmented probes", flush=True)
        permute = None
    presence = None  # with augmented probes: slot -> (n_frames,) bool, an animal is in that slot
    if permute is not None:
        presence = {slot: ~np.isnan(label_array[row])
                    for slot, row in tasks['slot_rows'][dataset['presence_task']].items()}
    augmentations = AUGMENTATIONS if permute is not None else {}

    # per-seed probe fitting. One result set per probe set: '' the standard probes, then each augmentation's per-animal
    # probes (filled in with the standard probes for the other tasks after fitting), each as add_seed_results builds it
    results = {tag: {'probes': {}, 'predictions': {}, 'validation': {}} for tag in [''] + list(augmentations)}
    agreement = []  # with use_sklearn: per (task row, seed), fraction of frames where our alpha = 1 probe = sklearn's
    # Take the predicted frames' embedding: as a float32 array for sklearn, and once on device in float64 for the
    # probes' decision values
    predicted_embedding = embedding[predicted]  # (n_predicted, D) float32
    predicted_embedding_float64 = torch.as_tensor(predicted_embedding, device=device).double()  # (n_predicted, D)
    t0 = time.time()
    for seed in seeds:
        # Split SubmissionTrain's clips as the evaluator does for this seed: 90% to train on, 10% held out
        train_clips, heldout_clips = train_test_split(splits[TRAIN_SPLIT], test_size=TEST_SIZE, random_state=seed)
        train_index = frame_index(frame_map, train_clips, n_frames)  # (n_frames,) bool
        heldout_index = frame_index(frame_map, heldout_clips, n_frames)  # (n_frames,) bool
        heldout_embedding = torch.as_tensor(embedding[heldout_index], device=device)  # (n_heldout, D)
        seed_results, seed_agreement = fit_standard_probes(embedding, train_index, heldout_index, heldout_embedding,
                                                           label_array, tasks, predicted_embedding,
                                                           predicted_embedding_float64, use_sklearn, device)
        add_seed_results(results[''], seed_results)
        agreement += seed_agreement
        print(f"seed {seed}: {len(tasks['rows'])} tasks, {len(ALPHAS) + len(RELATIVE_ALPHAS)} alphas each "
              f"({time.time() - t0:.0f}s, {device})", flush=True)
        # each per-animal slot's probe on every slot's labels of its task, the labeled animal moved into its slot
        for tag, augmentation in augmentations.items():
            seed_results, n_augmented = fit_augmented_probes(permute, seed, train_index, heldout_index,
                                                             heldout_embedding, label_array, tasks, presence,
                                                             augmentation['copies'], predicted_embedding_float64,
                                                             device)
            add_seed_results(results[tag], seed_results)
            print(f"seed {seed}, {tag[1:]}: {sum(len(r) for r in tasks['slot_rows'].values())} per-animal probes on "
                  f"{n_augmented} rows ({time.time() - t0:.0f}s)", flush=True)
    # Warn when, with use_sklearn, the float64 alpha = 1 probes and sklearn's agree on fewer than MIN_AGREEMENT of
    # the predicted frames for some task and seed
    if agreement and min(agreement) < MIN_AGREEMENT:
        print(f"WARNING: our alpha = 1 probes agree with sklearn's on only {min(agreement):.4f} of frames for some "
              f"task", flush=True)
    # Complete each augmented probe set with the standard probes' results for the tasks that are not per-animal, so
    # that every probe set has every task
    for tag in augmentations:  # the tasks that are not per-animal keep their standard probes
        for key, values in results[tag].items():
            for row in tasks['rows']:
                values.setdefault(row, results[''][key][row])

    # alpha choice (tuned score versions), then the scores of every score version
    chosen, tuned_predictions = tuned_alphas(results, tasks, predicted_embedding_float64)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UndefinedMetricWarning)  # F1 of a task without positives is 0
        versions, titles = score_versions(results, tuned_predictions, tasks, label_array, predicted, in_test_set)

    # outputs
    # Assemble the summary's first entries: the settings, the standard probes' chosen alpha for each task, the
    # agreement with sklearn and the augmentations
    names = tasks['names']
    header = {'source': embedding_origin, 'seeds': seeds, 'alpha': OFFICIAL_ALPHA, 'alphas': ALPHAS,
              'relative_alphas': RELATIVE_ALPHAS, 'test_sets': list(test_sets),
              'official_probes': 'sklearn' if use_sklearn else 'float64 ridge_fit',
              'chosen_alpha': {names[row]: alpha_label(chosen[''][row]) for row in tasks['rows']},
              'alpha1_agreement_with_sklearn': ({'min': min(agreement), 'mean': float(np.mean(agreement))}
                                                if agreement else None),
              'augmentations': {tag: {'name': augmentation['name'], 'copies': augmentation['copies']}
                                for tag, augmentation in augmentations.items()}}
    # Add each augmented probe set's chosen alphas for the per-animal tasks; its other tasks have the standard probes
    # and their held-out counts, so their chosen alphas are the standard ones
    for tag in augmentations:
        header[f'chosen_alpha{tag}'] = {names[row]: alpha_label(chosen[tag][row])
                                        for label_rows in tasks['slot_rows'].values() for row in label_rows.values()}
    return write_evaluation(out_dir, header, versions, titles, dataset, tasks['discrete_task'], list(test_sets))


# ---------------------------------------------------------------------------------------------------------------------
# The fit subcommand: steps 2-8 for a grid of settings
# ---------------------------------------------------------------------------------------------------------------------

FIT_TEST_SETS = ['test1']  # fit scores every mapping on these, keeping Test 2 unseen (score --mapping for others)
UNRECORDED_STATS_LAYER = 5  # the layer of saved statistics whose .json records no layer
# summary.json's 'structure' of fit's mappings; score --mapping refuses other structures, such as those that the
# earlier script fit_combined_embedding.py (not in this repository) wrote ('per_fly', 'concat')
FIT_STRUCTURE = 'per_fly_temporal'
# summary.json's 'reduction', the name of fit's layout: S group-mean dims, then a block per animal slot
# 0 .. n_slots - 2. The same name as fit_combined_embedding.py's layout of the same form; the earlier script
# group_embedding_pca.py (not in this repository) wrote other layouts ('concat', 'per_animal', 'shared<S>'), which
# layout_permute also reads
LAYOUT_NAME = 'combined'


def run_fit(args, dataset):
    """
    run_fit(args, dataset)
    Runs the fit subcommand: fits one mapping (the projections that make an embedding) per combination of the
    hyperparameter values in args (module docstring), each into its own directory in args.fit_dir, and scores each on
    Test 1 (FIT_TEST_SETS).
    Raises SystemExit unless every lambda is in [0, 1) and every group weight in [0, 1], and ValueError for a bad
    --weightings value (parse_weighting), for a combination of dims per animal and lambda that check_setting refuses,
    or for timescales that target_timescales refuses. Creates args.fit_dir if needed. Without args.recompute_stats,
    statistics saved there are reused; with it, they are computed again. When they are reused, a saved statistics
    file that does not fit this run (saved_stats_problem) makes it raise SystemExit before anything is computed
    (check_saved_stats). Loads the SubmissionTrain/Test hidden states, and UserTrain's only when some bank's
    statistics are computed (load_hidden_states). For each bank, it computes and writes stats_<bank>.npz and
    stats_<bank>.json, or reads them (bank_statistics), and drops the directions in which the inputs almost do not
    vary (drop_nonvarying_directions). For each combination of weighting, dims per animal, lambda, group weight and
    clip_series padding (zero_padded only for weightings with a nonzero clip_series weight), it fits the setting,
    writes SUMMARY_FILE and MAPS_FILE into fit_dir/<setting_name>/, and scores its embedding into that directory's
    eval_test1/ (fit_and_evaluate_setting). Prints progress lines with the elapsed time.
    Inputs:
    args: the parsed command-line arguments of fit (parse_command_line): hidden_states, fit_dir, layer, banks,
      dims_per_animal, weightings, lambdas, group_weights, clip_series_paddings, window_half, clip_series_step,
      label_ridge, rounds, max_iter, recompute_stats, device
    dataset: the dataset record of the run config's dataset config (load_dataset); dict
    """
    # Check the hyperparameter values, and parse the weightings, before anything is loaded or computed
    device = torch_device(args.device)
    if not all(0 <= lam < 1 for lam in args.lambdas):
        raise SystemExit(f"--lambdas {args.lambdas}: each lambda must be in [0, 1)")
    if not all(0 <= group_weight <= 1 for group_weight in args.group_weights):
        raise SystemExit(f"--group_weights {args.group_weights}: each group weight must be in [0, 1]")
    weightings = [parse_weighting(text) for text in args.weightings]
    for dims_per_animal, lam in itertools.product(args.dims_per_animal, args.lambdas):
        check_setting(dims_per_animal, lam, dataset)
    timescales = target_timescales(dataset, args.window_half, args.clip_series_step)
    # Create FIT_DIR and name each bank's statistics files in it. When saved statistics are to be reused, check that
    # they fit this run, so that a mismatch stops the run before the hidden states are loaded
    t0 = time.time()
    os.makedirs(args.fit_dir, exist_ok=True)
    paths = {bank: os.path.join(args.fit_dir, f'stats_{bank}') for bank in args.banks}
    if not args.recompute_stats:
        check_saved_stats(paths, args.layer, dataset, args.window_half, args.clip_series_step)

    # Load the hidden states: SubmissionTrain/Test's always, and UserTrain's only when some bank's statistics are to
    # be computed, the only use of UserTrain. Load the labels, which give the challenge's frame axis and the scores
    submission_hidden_states = load_hidden_states(SUBMISSION_DATA_FILES, args.hidden_states, args.layer, dataset)
    print(f"SubmissionTrain/Test states loaded ({time.time() - t0:.0f}s, {device})", flush=True)
    usertrain_hidden_states = None
    if args.recompute_stats or not all(os.path.exists(path + '.npz') for path in paths.values()):
        usertrain_hidden_states = load_hidden_states((USERTRAIN_DATA_FILE,), args.hidden_states, args.layer, dataset)
        print(f"UserTrain states loaded ({time.time() - t0:.0f}s)", flush=True)
    labels = load_labels(dataset)

    for bank in args.banks:
        # Get the bank's statistics and drop the directions in which its inputs almost do not vary, once for all of
        # the bank's settings
        stats, info = bank_statistics(bank, paths[bank], args.recompute_stats, submission_hidden_states,
                                      usertrain_hidden_states, args.layer, args.hidden_states, device, dataset,
                                      timescales)
        kept_directions, reduced = drop_nonvarying_directions(stats, label_feature_slots(info, dataset))
        kept_counts = {component: f'{V.shape[1]} of {len(V)}' for component, V in kept_directions.items()}
        print(f"{bank}: statistics ready; input rank kept {kept_counts} ({time.time() - t0:.0f}s)", flush=True)
        # Fit and score every setting of the grid with this bank
        for weights in weightings:
            for dims_per_animal in args.dims_per_animal:
                for lam, group_weight, padding in itertools.product(args.lambdas, args.group_weights,
                                                                    args.clip_series_paddings):
                    if padding == 'zero_padded' and weights['clip_series'] == 0:
                        continue  # the same fit as within_clip
                    setting = {'weights': weights, 'dims_per_animal': dims_per_animal, 'lambda': lam,
                               'group_weight': group_weight, 'padding': padding}
                    fit_and_evaluate_setting(args, bank, reduced, kept_directions, info, setting,
                                             submission_hidden_states, labels, device, t0, dataset, timescales)


def parse_weighting(text):
    """
    weights = parse_weighting(text)
    Parses a reconstruction weighting given on the command line (--weightings) and normalizes it to sum 1. Raises
    ValueError unless the text is len(TARGETS) = 4 comma-separated finite, non-negative numbers with a positive sum.
    Inputs:
    text: the weights of the frame, window, clip_series and clip_mean targets, comma-separated, e.g.
      '0.25,0.25,0.5,0'; str
    Outputs:
    weights: the weight of each reconstruction target, summing to 1; dict {target: float} for the targets of TARGETS
    """
    # Parse the numbers and check them; every problem raises ValueError with the same message, which says what is
    # expected
    expected = (f"--weightings {text!r}: expected {len(TARGETS)} comma-separated weights of the targets "
                f"{','.join(TARGETS)}, finite and non-negative with a positive sum")
    try:
        values = np.array([float(v) for v in text.split(',')])
    except ValueError:
        raise ValueError(expected) from None
    if not (len(values) == len(TARGETS) and np.isfinite(values).all() and values.min() >= 0 and values.sum() > 0):
        raise ValueError(expected)
    return dict(zip(TARGETS, (values / values.sum()).tolist()))


def check_saved_stats(paths, layer, dataset, window_half, clip_series_step):
    """
    check_saved_stats(paths, layer, dataset, window_half, clip_series_step)
    Checks the statistics files saved in FIT_DIR before they are reused, so that fit stops before computing anything:
    raises SystemExit, naming the file and the problem, if saved statistics do not fit this run
    (saved_stats_problem). A path without a saved .npz is not checked.
    Inputs:
    paths: each bank's statistics files, without the extension (FIT_DIR/stats_<bank>); dict {bank: str}
    layer: the model layer of this fit (--layer); int
    dataset: the dataset record of this fit (load_dataset); dict
    window_half: the window target's reach of this fit, in frames (--window_half); int
    clip_series_step: the step between the clip_series target's offsets of this fit, in frames (--clip_series_step);
      int
    """
    for bank, path in paths.items():
        if not os.path.exists(path + '.npz'):
            continue
        # Refuse statistics that do not fit this run. Setting directory names include neither the layer, the dataset
        # nor the timescales, so the setting directories next to such statistics were likely fit from them
        problem = saved_stats_problem(path, layer, dataset, bank, window_half, clip_series_step)
        if problem is not None:
            raise SystemExit(f"{path}.npz/.json cannot be reused for this fit: {problem}. The setting directories next "
                             f"to it were likely fit from it: use a new --fit_dir (one per layer, dataset and "
                             f"timescales)")


def saved_stats_problem(path, layer, dataset, bank, window_half, clip_series_step):
    """
    problem = saved_stats_problem(path, layer, dataset, bank, window_half, clip_series_step)
    Checks whether statistics that fit saved (stats_<bank>.npz and .json, bank_statistics) can be reused for a fit of
    a given layer, dataset, bank and target timescales, and says why not. They cannot be reused when: the .npz holds
    another format version than STATS_FORMAT_VERSION, or none; the .json records another layer (a .json without
    'layer' counts as UNRECORDED_STATS_LAYER) or another bank; its clip_series offsets ('series_offsets') are not
    those of the dataset's clip length and clip_series_step (target_timescales); or it records a clip_series step
    ('series_step'), clip_length, window_half or bank definition ('bank_definition', parse_bank_name) other than the
    fit's. A .json without any of these last four keys is not checked for that key. fit (check_saved_stats) and the
    coordinate search use this function. Raises ValueError if bank is not a bank name (parse_bank_name), or if the
    timescales do not fit the dataset's clip length (target_timescales).
    Inputs:
    path: the statistics files' path without the extension, <directory>/stats_<bank>; path.npz and path.json both
      exist; str
    layer: the model layer that the statistics would be used for; int
    dataset: the dataset record (load_dataset) that the statistics would be used for; dict
    bank: the name of the filter bank that the statistics would be used for (parse_bank_name); str
    window_half: the window target's reach that the statistics would be used for, in frames (--window_half); int
    clip_series_step: the step between the clip_series target's offsets that the statistics would be used for, in
      frames (--clip_series_step); int
    Outputs:
    problem: why the statistics cannot be reused, e.g. 'its .json records layer 5, not layer 6'; str. None if they can
      be reused.
    """
    definition = parse_bank_name(bank)
    timescales = target_timescales(dataset, window_half, clip_series_step)
    # Check the format version, which the .npz records; np.load reads only the 'version' array here, not the large
    # statistics
    with np.load(path + '.npz') as saved:
        version = str(saved['version']) if 'version' in saved.files else None
    if version != STATS_FORMAT_VERSION:
        return f"its .npz holds statistics format version {version}, not {STATS_FORMAT_VERSION}"
    # Check the layer, the bank and the clip_series offsets, which the .json records
    with open(path + '.json') as f:
        info = json.load(f)
    stats_layer = info.get('layer', UNRECORDED_STATS_LAYER)
    if stats_layer != layer:
        return f"its .json records layer {stats_layer}, not layer {layer}"
    if info.get('bank') != bank:
        return f"its .json records bank {info.get('bank')}, not {bank}"
    if info.get('series_offsets') != timescales['clip_series_offsets'].tolist():
        return (f"its .json's clip_series offsets are not those of clip length {timescales['clip_length']} and "
                f"clip_series_step {clip_series_step}")
    # Check the fit's values that the .json may record
    fit_values = {'series_step': clip_series_step, 'clip_length': timescales['clip_length'],
                  'window_half': window_half, 'bank_definition': definition}
    for key, value in fit_values.items():
        if key in info and info[key] != value:
            return f"its .json records {key} {info[key]}, not {value}"
    return None


def bank_statistics(bank, path, recompute, submission_hidden_states, usertrain_hidden_states, layer,
                    hidden_states_dir, device, dataset, timescales):
    """
    stats, info = bank_statistics(bank, path, recompute, submission_hidden_states, usertrain_hidden_states, layer,
      hidden_states_dir, device, dataset, timescales)
    Gets one bank's statistics for fit. If recompute is True or path.npz does not exist, computes them
    (compute_stats) and writes them, each through a temporary file: the flat statistics (flatten_stats) to
    path.npz, and their description, with the layer and the hidden-states directory added, to path.json. Otherwise
    reads both files (unflatten_stats).
    Inputs:
    bank: the filter bank's name (parse_bank_name); str
    path: the bank's statistics files, without the extension (FIT_DIR/stats_<bank>); str
    recompute: whether to compute the statistics even if they are saved (--recompute_stats); bool
    submission_hidden_states: the hidden states of SubmissionTrain, Test 1 and Test 2 (load_hidden_states); dict
      {data file: dict}
    usertrain_hidden_states: UserTrain's hidden states (load_hidden_states); dict {USERTRAIN_DATA_FILE: dict}, or
      None when the statistics are read
    layer: the model layer of the hidden states (--layer); int
    hidden_states_dir: the HIDDEN_STATES directory (--hidden_states); str
    device: the torch device for the computation
    dataset: the dataset record (load_dataset); dict
    timescales: the targets' timescales and the values derived from them (target_timescales); dict
    Outputs:
    stats: the statistics; nested dict (compute_stats' stats)
    info: their description (compute_stats' info, with 'layer' and 'cache_dir', the hidden-states directory); dict
    """
    # Compute the statistics and save them, with the layer and the hidden-states directory added to their description
    if recompute or not os.path.exists(path + '.npz'):
        stats, info = compute_stats(bank, submission_hidden_states, usertrain_hidden_states, device, dataset,
                                    timescales)
        info.update(layer=layer, cache_dir=os.path.abspath(hidden_states_dir))  # layer checked when reused
        save_npz_atomic(path + '.npz', flatten_stats(stats))
        write_json_atomic(path + '.json', info, indent=2)
        return stats, info
    # Read the saved statistics and their description
    with np.load(path + '.npz') as saved:
        stats = unflatten_stats(dict(saved))
    with open(path + '.json') as f:
        info = json.load(f)
    return stats, info


def fit_and_evaluate_setting(args, bank, stats, kept_directions, info, setting, submission_hidden_states, labels,
                             device, t0, dataset, timescales):
    """
    fit_and_evaluate_setting(args, bank, stats, kept_directions, info, setting, submission_hidden_states, labels,
      device, t0, dataset, timescales)
    Fits one setting (fit_setting) and writes it into args.fit_dir/<setting_name>/, created if needed: SUMMARY_FILE
    and MAPS_FILE (fit_setting's maps), each through a temporary file, overwriting earlier ones. The summary
    describes the setting and its fit: the hidden-states directory, layer, 'structure' (FIT_STRUCTURE), bank, the
    statistics' format version and description, the targets' timescales ('window_half', 'series_step'), the fit
    options, the released labels ('tasks'), the layout that the
    setting's dims per animal give ('reduction' LAYOUT_NAME, 'shared_dims', 'dims_per_animal', 'n_slots'), the
    setting's hyperparameters, fit_setting's fit_result, and the dataset config's values ('dataset',
    dataset_config_values), from which score --mapping rebuilds the dataset record. Prints a line with the loss at
    the closed-form start and after refinement, and the fractions kept and label R^2 of the projections used
    (fit_result['used']), then computes the setting's embedding (embed, assemble) and scores it on FIT_TEST_SETS into
    the directory's evaluation directory (evaluate, which prints and writes its own outputs).
    Inputs:
    args: the parsed command-line arguments of fit; the ones used are hidden_states, layer, fit_dir, label_ridge,
      rounds and max_iter
    bank: the filter bank's name (parse_bank_name); str
    stats: the bank's statistics in the kept directions (drop_nonvarying_directions); nested dict
    kept_directions: each component's kept directions (drop_nonvarying_directions); dict {component: (D,
      r_component) array}
    info: the statistics' description (bank_statistics); dict
    setting: the setting's hyperparameter values; dict with 'weights' (each reconstruction target's weight; {target:
      float}), 'dims_per_animal' (int), 'lambda' (float), 'group_weight' (float) and 'padding' (the clip_series
      version; str)
    submission_hidden_states: the hidden states of SubmissionTrain, Test 1 and Test 2 (load_hidden_states); dict
      {data file: dict}
    labels: the dataset's labels file contents (load_labels); dict with 'frame_number_map' and 'label_array'
    device: the torch device for the fit, the embedding and the probes
    t0: the start time of the printed timings (time.time(), in seconds); float
    dataset: the dataset record (load_dataset); dict
    timescales: the targets' timescales and the values derived from them (target_timescales); dict
    """
    # Name the setting's directory and fit the setting's projections
    kernel, clip_mean = bank_inputs(bank)
    name = setting_name(setting['dims_per_animal'], setting['lambda'], bank, setting['weights'], dataset,
                        group_weight=setting['group_weight'], padding=setting['padding'])
    feature_slots = label_feature_slots(info, dataset)
    maps, fit_result = fit_setting(stats, kept_directions, setting['weights'], setting['dims_per_animal'],
                                   setting['lambda'], args.label_ridge, args.rounds, args.max_iter, device, dataset,
                                   timescales, feature_slots, setting['group_weight'], setting['padding'])
    # Describe the setting and its fit in the summary. score --mapping reads back the hidden-states directory, the
    # layer, 'structure' and the bank (mapping_embedding), the layout (layout_permute) and the dataset
    # (recorded_dataset)
    layout = {'reduction': LAYOUT_NAME, 'shared_dims': n_shared_dims(setting['dims_per_animal'], dataset),
              'dims_per_animal': setting['dims_per_animal'], 'n_slots': dataset['n_slots']}
    summary = {'cache_dir': os.path.abspath(args.hidden_states), 'layer': args.layer, 'structure': FIT_STRUCTURE,
               'bank': bank, 'n_filters': len(kernel) + clip_mean, 'stats_version': STATS_FORMAT_VERSION,
               'window_half': timescales['window_half'], 'series_step': timescales['clip_series_step'],
               'label_ridge': args.label_ridge, 'tasks': list(feature_slots), 'stats_info': info, **layout,
               'lambda': setting['lambda'], 'weights': setting['weights'], 'group_weight': setting['group_weight'],
               'clip_series_padding': setting['padding'], 'dims': dataset['embedding_dims'], **fit_result,
               'rounds': args.rounds, 'max_iter': args.max_iter, 'dataset': dataset_config_values(dataset)}
    # Write the summary and the mapping into the setting's directory
    out_dir = os.path.join(args.fit_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    write_json_atomic(os.path.join(out_dir, SUMMARY_FILE), summary, indent=2)
    save_npz_atomic(os.path.join(out_dir, MAPS_FILE), maps)
    # Print the loss at the start and after refinement, with their validity, and the fractions kept and R^2 of the
    # projections used (the closed-form start's or the refined ones, as fit_result['used'] says)
    start, refined = fit_result['init'], fit_result['refined']
    used_diagnostics = fit_result[fit_result['used']]
    kept_text = ', '.join(f"{t} {used_diagnostics['kept'][t]:.3f}" for t in TARGETS)
    r2_text = ', '.join(f"{t} {used_diagnostics['task_r2'][t]:.3f}" for t in feature_slots)
    print(f"{name}: objective {start['objective']:.4f} -> {refined['objective']:.4f} (valid "
          f"{start['valid']} -> {refined['valid']}, using {fit_result['used']}); kept {kept_text}; R^2 "
          f"{r2_text} ({time.time() - t0:.0f}s)", flush=True)
    # Embed SubmissionTrain, Test 1 and Test 2 on the challenge's frame axis, and score the embedding on
    # FIT_TEST_SETS into the setting's evaluation directory, giving evaluate the embedding's animal-permutation function
    # (layout_permute, None without per-animal dims) for the augmented per-animal probes
    frame_map, n_total = challenge_frames(labels)
    embedding = assemble(embed(submission_hidden_states, maps, kernel, device, dataset, clip_mean),
                         submission_hidden_states, frame_map, n_total, dataset['clip_length'])  # (n_frames, D)
    evaluate(embedding, frame_map, os.path.join(out_dir, evaluation_dir_name(FIT_TEST_SETS)), FIT_TEST_SETS,
             dataset, labels=labels, device=device,
             permute=layout_permute(embedding, summary, dataset['n_slots'], device),
             embedding_origin={'mapping': out_dir})


# ---------------------------------------------------------------------------------------------------------------------
# The score subcommand: step 8 for a saved embedding, or steps 2, 3, 7 and 8 for a fitted mapping
# ---------------------------------------------------------------------------------------------------------------------

def run_score(args, dataset):
    """
    run_score(args, dataset)
    Runs the score subcommand: scores, or computes and saves, the embeddings that args names (module docstring).
    With --embedding: reads the file (file_embedding) and scores it into --out_dir (pending_runs, score_runs).
    With --mapping: skips each mapping directory that has no maps file, with a message, and each that has no evaluation
    to make (pending_runs prints why) and no --save_embedding. For each other directory, it computes the embedding
    (mapping_embedding); with --save_embedding, saves it (save_submission); and without --embed_only, scores it into
    --out_dir or <directory>/eval_<test sets joined by '_'>. parse_command_line has checked that the options go
    together (check_score_arguments).
    Inputs:
    args: the parsed command-line arguments of score (parse_command_line): embedding, mapping, save_embedding,
      embed_only, out_dir, keep_as, test_sets, seed_sets, hidden_states, maps_file, no_augmentation, sklearn, device
    dataset: the dataset record to score with (parse_command_line: the run config's, or the one the mappings
      record); dict
    """
    t0 = time.time()
    # With --embedding: score the file's embedding
    if args.embedding is not None:
        embedding, frame_map, permute = file_embedding(args.embedding, dataset['n_slots'], args.no_augmentation,
                                                       args.device)
        score_runs(embedding, frame_map, pending_runs(args.out_dir, args.keep_as, args.seed_sets), dataset,
                   args.test_sets, permute, args.sklearn, args.device, None, {'embedding': args.embedding}, t0)
        return

    # With --mapping: load the labels once for every mapping
    labels = load_labels(dataset)
    for directory in args.mapping:
        if not os.path.exists(os.path.join(directory, args.maps_file)):
            print(f"skipping {directory}: no {args.maps_file}", flush=True)
            continue
        # List the mapping's evaluations still to make (none with --embed_only), and skip the mapping when there is
        # nothing to score and nothing to save, before its embedding is computed
        out_dir = args.out_dir or os.path.join(directory, evaluation_dir_name(args.test_sets))
        runs = [] if args.embed_only else pending_runs(out_dir, args.keep_as, args.seed_sets)
        if not runs and not args.save_embedding:
            continue
        # Compute the embedding, save it if asked, and score it once per pending evaluation
        embedding, frame_map, permute = mapping_embedding(directory, labels, dataset, args.maps_file, args.device,
                                                          args.hidden_states)
        print(f"{os.path.basename(directory)}: embedding computed ({time.time() - t0:.0f}s)", flush=True)
        if args.save_embedding:
            save_submission(args.save_embedding, embedding, frame_map)
        score_runs(embedding, frame_map, runs, dataset, args.test_sets, None if args.no_augmentation else permute,
                   args.sklearn, args.device, labels, {'mapping': directory, 'maps_file': args.maps_file}, t0)
        # Release this mapping's embedding, and the permutation function that holds it (and, once called, a copy on
        # device), before the next mapping's embedding is computed
        del embedding, permute


def recorded_dataset(directories):
    """
    dataset = recorded_dataset(directories)
    Rebuilds the dataset record that the mapping directories' SUMMARY_FILE records (fit_and_evaluate_setting's
    'dataset'; dataset_record), for score --mapping without --config. Every directory that has a SUMMARY_FILE must
    record the same dataset config values; a directory without one is left out, as it cannot give them. Raises
    ValueError, saying to give --config, if no directory has a SUMMARY_FILE, if a directory's SUMMARY_FILE records no
    dataset, or if the directories record different datasets; and as dataset_record does.
    Inputs:
    directories: the mapping directories (--mapping); list of str
    Outputs:
    dataset: the dataset record (load_dataset); dict
    """
    # Read the dataset config values that each directory's summary records, None for a summary that records none
    recorded = {}  # {summary path: dict of the dataset config's values, or None}
    for directory in directories:
        path = os.path.join(directory, SUMMARY_FILE)
        if os.path.exists(path):
            with open(path) as f:
                recorded[path] = json.load(f).get('dataset')
    # Check that the summaries record one dataset, and rebuild its record
    if not recorded:
        raise ValueError(f"no MAPPING_DIR has a {SUMMARY_FILE}, which would give the dataset: give --config RUN_FILE")
    without_dataset = [path for path, values in recorded.items() if values is None]
    if without_dataset:
        raise ValueError(f"{', '.join(without_dataset)} records no dataset: give --config RUN_FILE")
    first_path, first_values = next(iter(recorded.items()))
    other_datasets = [path for path, values in recorded.items() if values != first_values]
    if other_datasets:
        raise ValueError(f"{', '.join(other_datasets)} record another dataset than {first_path}: give --config "
                         f"RUN_FILE, or score them separately")
    return dataset_record(first_values, first_path)


def mapping_embedding(directory, labels, dataset, maps_file=MAPS_FILE, device=None, hidden_states_dir=None):
    """
    embedding, frame_map, permute = mapping_embedding(directory, labels, dataset, maps_file=MAPS_FILE, device=None,
      hidden_states_dir=None)
    Computes the embedding of a mapping fitted by fit (steps 2, 3 and 7) from its projections (maps_file in
    directory), its SUMMARY_FILE (filter bank, hidden-states directory, layer) and the hidden states they name, or those
    in hidden_states_dir (load_hidden_states, which keeps them in memory for the next call and prints the
    number of rows read; embed; assemble). The filters come from the bank's name (bank_inputs), and the data's layout
    from the dataset record. Raises ValueError when the summary's 'structure' is not FIT_STRUCTURE (not a mapping
    fitted by fit). The summaries that fit_temporal_embedding.py (this script under its earlier name) wrote also
    record a 'session_starts' directory: their hidden states are in two directories (cache_dir and session_starts),
    which together hold the same states as one HIDDEN_STATES directory. Such a mapping needs hidden_states_dir; without
    it, this function raises SystemExit.
    Inputs:
    directory: the mapping's directory, holding SUMMARY_FILE and maps_file; str
    labels: the dataset's labels file contents (load_labels), which give the challenge's frame axis
      (challenge_frames); dict
    dataset: the dataset record (load_dataset), which gives the data's layout; dict
    maps_file: the file name of the mapping's arrays in directory (fit_setting's maps); str, default MAPS_FILE
    device: the torch device for the filtering and for the output of the animal-permutation function
      (torch_device); None (default) for cuda if available, else cpu
    hidden_states_dir: the HIDDEN_STATES directory to read (module docstring); str. None (default): the one the summary
      records (its 'cache_dir').
    Outputs:
    embedding: the embedding of each frame on the challenge's frame axis (assemble, which raises ValueError if some
      clip has no hidden states); (n_frames, embedding_dims) float32 array
    frame_map: the frames of each clip on the challenge's frame axis (the challenge's frame_number_map); dict
      {sequence id: (start, end)}
    permute: the embedding's animal-permutation function (layout_permute; evaluate's permute), or None when the
      summary records no per-animal blocks
    """
    # Read the mapping's summary and projections, refusing a directory that fit did not write
    device = torch_device(device)
    with open(os.path.join(directory, SUMMARY_FILE)) as f:
        summary = json.load(f)
    if summary['structure'] != FIT_STRUCTURE:
        raise ValueError(f"{directory}: structure {summary['structure']!r} is not a mapping fitted by fit")
    maps = dict(np.load(os.path.join(directory, maps_file)))
    # Choose the hidden-states directory: hidden_states_dir if given, else the one the summary records. A summary that
    # records two directories (cache_dir and session_starts) has no single directory to fall back on
    if hidden_states_dir is None:
        if 'session_starts' in summary:
            raise SystemExit(f"{directory} records its hidden states in two directories (cache_dir and "
                             f"session_starts): give the HIDDEN_STATES directory that holds both (group_embedding.py "
                             f"score --hidden_states)")
        hidden_states_dir = summary['cache_dir']
    # Embed SubmissionTrain, Test 1 and Test 2 with the mapping's bank, and place the embeddings on the challenge's
    # frame axis
    submission_hidden_states = load_hidden_states(SUBMISSION_DATA_FILES, hidden_states_dir, summary['layer'],
                                                  dataset)
    frame_map, n_total = challenge_frames(labels)
    kernel, clip_mean = bank_inputs(summary['bank'])
    file_embeddings = embed(submission_hidden_states, maps, kernel, device, dataset, clip_mean)
    # (n_frames, embedding_dims)
    embedding = assemble(file_embeddings, submission_hidden_states, frame_map, n_total, dataset['clip_length'])
    return embedding, frame_map, layout_permute(embedding, summary, dataset['n_slots'], device)


def file_embedding(path, n_slots, no_augmentation, device=None):
    """
    embedding, frame_map, permute = file_embedding(path, n_slots, no_augmentation, device=None)
    Loads an embedding saved in the submission format, and builds its animal-permutation function when it is known.
    Without no_augmentation, prints a message when the permutation is not known (no augmented per-animal probes).
    Inputs:
    path: the embedding file: a pickled dict {'embeddings': (n_frames, D), 'frame_number_map': {sequence id: (start,
      end)}} saved with np.save; str
    n_slots: the dataset's number of animal slots (layout_permute); int
    no_augmentation: whether to skip the animal-permutation function; bool
    device: the torch device of the permuted embeddings (layout_permute); None (default) for cuda if available, else
      cpu
    Outputs:
    embedding: the embedding of each frame, as stored; (n_frames, D) array
    frame_map: the frames of each clip in the embedding (its frame_number_map); dict {sequence id: (start, end)}
    permute: the animal-permutation function from the animal-slot layout recorded in a SUMMARY_FILE next to the file
      (layout_permute); None without such a file, for a layout without per-animal blocks, or with no_augmentation (in
      these cases there are no augmented per-animal probes)
    """
    submission = np.load(path, allow_pickle=True).item()
    embedding, frame_map = submission['embeddings'], submission['frame_number_map']  # embedding (n_frames, D)
    # Build the animal-permutation function from the layout that a SUMMARY_FILE next to the file records, if there is
    # one
    summary_path = os.path.join(os.path.dirname(os.path.abspath(path)), SUMMARY_FILE)
    permute = None
    if os.path.exists(summary_path) and not no_augmentation:
        with open(summary_path) as f:
            permute = layout_permute(embedding, json.load(f), n_slots, device)
    if permute is None and not no_augmentation:
        print("the embedding's animal permutation is not known: no augmented probes", flush=True)
    return embedding, frame_map, permute


def save_submission(path, embedding, frame_map):
    """
    save_submission(path, embedding, frame_map)
    Writes an embedding and its frame_number_map to path in the submission format ({'embeddings': float32 array,
    'frame_number_map': dict}, with np.save, which appends '.npy' to a path without it), and prints the path and the
    embedding's shape.
    Inputs:
    path: the output file; str
    embedding: the embedding of each frame on the challenge's frame axis (saved as float32); (n_frames, D) array
    frame_map: the frames of each clip on the challenge's frame axis (the challenge's frame_number_map); dict
      {sequence id: (start, end)}
    """
    np.save(path, {'embeddings': np.asarray(embedding, dtype=np.float32), 'frame_number_map': frame_map})
    print(f'wrote {path}: embeddings {embedding.shape}', flush=True)


def pending_runs(out_dir, keep_as, seed_sets):
    """
    pending = pending_runs(out_dir, keep_as, seed_sets)
    Lists the evaluations still to make. Each evaluation's output directory is out_dir, or, for a seed set, out_dir
    followed by '_seeds' and the seeds joined by '-'. Its previous directory, to which score_runs moves an existing
    output directory, is keep_as with the same suffix, in out_dir's parent directory. An evaluation is skipped, with a
    printed reason:
    for a seed set, when its output directory already holds SUMMARY_FILE (the same seeds give the same scores);
    when its output directory has files but no SUMMARY_FILE;
    when both its output directory and its previous directory exist.
    An output directory that exists and is empty (such as one left by an evaluation that was stopped) is removed, and
    its evaluation stays pending.
    Inputs:
    out_dir: the evaluation directory (a trailing '/' is ignored); str
    keep_as: the name that an existing output directory is renamed to, in the same parent directory; str, or None for
      <out_dir name>_previous
    seed_sets: the evaluator seeds of each evaluation: None for one evaluation with the evaluator's own seeds, into
      out_dir; or a list of str, each comma-separated seeds (e.g. '45,46,47'), one evaluation each, into
      <out_dir>_seeds45-46-47
    Outputs:
    pending: the evaluations to make; list of (output directory, previous directory, seeds) tuples, with the directories
      as str and the seeds as a list of int, or None for the evaluator's own seeds
    """
    # List each evaluation's directory suffix and seeds: one evaluation with the evaluator's seeds and no suffix, or one
    # per seed set
    out_dir = out_dir.rstrip('/')
    keep_as = keep_as or os.path.basename(out_dir) + '_previous'
    runs = [('', None)] if seed_sets is None else [
        ('_seeds' + '-'.join(text.split(',')), [int(seed) for seed in text.split(',')]) for text in seed_sets]
    pending = []
    for suffix, seeds in runs:
        run_dir, previous_dir = out_dir + suffix, os.path.join(os.path.dirname(out_dir), keep_as + suffix)
        # Keep a seed set's finished evaluation, since the same seeds give the same scores. A finished evaluation
        # with the evaluator's seeds is not kept here: if its previous directory is free (below), score_runs moves it
        # there and compares the new scores with it
        if seeds is not None and os.path.exists(os.path.join(run_dir, SUMMARY_FILE)):
            print(f"keeping {run_dir}: already evaluated", flush=True)
            continue
        # Skip an output directory that has files but no SUMMARY_FILE, leaving its files untouched. Remove an empty one
        # (such as one left by an evaluation that was stopped), whose evaluation stays pending
        if os.path.isdir(run_dir) and not os.path.exists(os.path.join(run_dir, SUMMARY_FILE)):
            if os.listdir(run_dir):
                print(f"skipping {run_dir}: it has files but no {SUMMARY_FILE}", flush=True)
                continue
            os.rmdir(run_dir)
        # Skip an existing output directory whose previous directory is already taken, since score_runs would move the
        # output directory onto it
        if os.path.exists(run_dir) and os.path.exists(previous_dir):
            print(f"skipping {run_dir}: {previous_dir} exists", flush=True)
            continue
        pending.append((run_dir, previous_dir, seeds))
    return pending


def score_runs(embedding, frame_map, runs, dataset, test_sets, permute, use_sklearn, device, labels, embedding_origin,
               t0):
    """
    score_runs(embedding, frame_map, runs, dataset, test_sets, permute, use_sklearn, device, labels, embedding_origin,
      t0)
    Scores an embedding (evaluate) once for each of pending_runs' evaluations. An existing output directory is first
    read (its SUMMARY_FILE) and renamed to the previous directory; after scoring, the largest alpha = 1 difference from
    it (largest_alpha1_difference) is printed. This checks that a recomputed embedding reproduces an earlier one (the
    alpha = 1 scores do not depend on the tuned score versions' grid). Prints a line per evaluation with its seeds
    and the elapsed time.
    Inputs:
    embedding: the embedding of each frame on the challenge's frame axis; (n_frames, D) float32 array
    frame_map: the frames of each clip in the embedding (its frame_number_map); dict {sequence id: (start, end)}
    runs: the evaluations to make (pending_runs); list of (output directory, previous directory, seeds or None)
    dataset: the dataset record (evaluate's dataset); dict
    test_sets: the test sets to predict and score, keys of TEST_SETS (evaluate's test_set_names); list of str
    permute: the embedding's animal-permutation function, or None (evaluate's permute)
    use_sklearn: whether to fit the official alpha = 1 probes with sklearn (evaluate's use_sklearn); bool
    device: the torch device for the probes, or None (evaluate's device)
    labels: the dataset's labels file contents (evaluate's labels); dict, or None
    embedding_origin: where the embedding comes from, recorded in the summary as 'source' (evaluate's
      embedding_origin); dict
    t0: the start time of the printed timings (time.time(), in seconds); float
    """
    for out_dir, previous_dir, seeds in runs:
        # Read an existing evaluation's summary and move its directory to the previous directory, so that the new
        # evaluation does not overwrite it
        previous = None
        if os.path.exists(out_dir):
            with open(os.path.join(out_dir, SUMMARY_FILE)) as f:
                previous = json.load(f)
            os.rename(out_dir, previous_dir)
        summary = evaluate(embedding, frame_map, out_dir, test_sets, dataset, use_sklearn=use_sklearn,
                           embedding_origin=embedding_origin, device=device, labels=labels, permute=permute,
                           seeds=seeds)
        # Print the evaluation's seeds and, after an earlier evaluation, the largest alpha = 1 difference from it
        message = f"{out_dir}: evaluated with seeds {summary['seeds']} ({time.time() - t0:.0f}s)"
        if previous is not None:
            difference, n_values = largest_alpha1_difference(previous, summary)
            message += (f"; largest alpha = 1 difference from {os.path.basename(previous_dir)}: "
                        f"{difference:.2e} ({n_values} values)")
        print(message, flush=True)


def largest_alpha1_difference(previous, new):
    """
    difference, n_values = largest_alpha1_difference(previous, new)
    Compares two evaluate() summaries: finds the largest absolute difference between their column averages of the
    alpha = 1 scores, over the values that both have (summary['columns<suffix>'][test set][column], for the score
    versions whose base score version in BASE_SCORE_VERSIONS has alpha '1', each with and without POOLED_SUFFIX and
    with each augmentation's suffix or none).
    Inputs:
    previous: an earlier evaluate() summary; dict
    new: a new evaluate() summary; dict
    Outputs:
    difference: the largest absolute difference; float, NaN if no value is in both
    n_values: the number of values compared; int
    """
    # Collect the summary keys of the alpha = 1 score versions' column averages, then the differences of the two
    # summaries' values under those keys, at every test set and column that both have
    alpha1_keys = {f'columns{base_suffix}{pooled}{augmentation}'
                   for base_suffix, base_version in BASE_SCORE_VERSIONS.items() if base_version['alpha'] == '1'
                   for pooled in ('', POOLED_SUFFIX) for augmentation in [''] + list(AUGMENTATIONS)}
    differences = [abs(previous[key][test][column] - new[key][test][column])
                   for key in previous if key in alpha1_keys and key in new
                   for test in previous[key] if test in new[key]
                   for column in previous[key][test] if column in new[key][test]]
    return (max(differences) if differences else float('nan')), len(differences)


# ---------------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------------

def build_parser():
    """
    parser, subcommand_parsers = build_parser()
    Builds the parser of this script's command line: the subcommands fit and score and their options, each with its
    built-in default (module docstring, Usage). The defaults do not depend on a run config: parse_command_line sets
    the run config's values as defaults before it parses again. fit's --window_half and --clip_series_step have no
    built-in default: they come from the run config or the command line (check_fit_arguments).
    Outputs:
    parser: the parser of the command line; argparse.ArgumentParser
    subcommand_parsers: each subcommand's parser, which holds its options; dict {'fit': argparse.ArgumentParser,
      'score': argparse.ArgumentParser}
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    # Define the fit subcommand's options: the hidden states, FIT_DIR, the values of each hyperparameter (their
    # combinations make the grid of settings), and the options of the fit itself. --hidden_states and --fit_dir are
    # required, from the run config or the command line (check_fit_arguments)
    fit_parser = commands.add_parser('fit', help='fit mappings for a grid of hyperparameter values')
    fit_parser.add_argument('--hidden_states',
                            help="directory with the testtrain/, test1/, test2/ and usertrain/ caches (module "
                                 "docstring); required, from the run config or the command line")
    fit_parser.add_argument('--fit_dir',
                            help="directory for the statistics and one directory per fitted mapping (one FIT_DIR per "
                                 "layer, dataset and timescales); required, from the run config or the command line")
    fit_parser.add_argument('--layer', type=int, default=5, help="the model layer of the hidden states")
    fit_parser.add_argument('--banks', nargs='+',
                            default=['win1_clipmean', 'win15_clipmean', 'win1_seqbumps150_clipmean'],
                            help=f"filter banks (module docstring, Terms), each named win<W>[_seqbumps<R>]"
                                 f"[{CLIP_MEAN_SUFFIX}]: W single frames centered on frame t (W odd), then "
                                 f"{BUMPS_PER_SIDE} raised-cosine bumps on each side reaching R frames, then the "
                                 f"clip-mean filter")
    fit_parser.add_argument('--dims_per_animal', type=int, nargs='+', default=[16],
                            help="dims per animal slot's block (m); the group mean gets the rest of the dataset's "
                                 "embedding_dims (n_shared_dims); 0 gives the group-mean dims alone")
    fit_parser.add_argument('--weightings', nargs='+', default=['1,0,0,0', '0.5,0,0.5,0', '0.25,0.25,0.5,0'],
                            help="reconstruction weights F,W,S,M of the targets frame (same frame), window (nearby "
                                 "frames), clip_series (distant frames) and clip_mean (clip average), normalized to "
                                 "sum 1")
    fit_parser.add_argument('--lambdas', type=float, nargs='+', default=[0, 0.25],
                            help="weights lambda of the label term in the loss (module docstring, Math), each in "
                                 "[0, 1)")
    fit_parser.add_argument('--group_weights', type=float, nargs='+', default=[DEFAULT_GROUP_WEIGHT],
                            help="group weights omega_s: the group-mean component's weight in the frame, window and "
                                 "clip_series targets (the deviation component's is 1 - omega_s)")
    fit_parser.add_argument('--clip_series_paddings', nargs='+', choices=CLIP_SERIES_PADDINGS,
                            default=['within_clip'],
                            help="the clip_series versions to fit (module docstring); zero_padded only for "
                                 "weightings with a nonzero clip_series weight")
    fit_parser.add_argument('--window_half', type=int, default=150,
                            help="the window target's reach in frames (module docstring, Terms), at least every "
                                 "bank's reach")
    fit_parser.add_argument('--clip_series_step', type=int, default=100,
                            help="the step between the clip_series target's offsets in frames, dividing the clip "
                                 "length (module docstring, Terms)")
    fit_parser.add_argument('--label_ridge', type=float, default=0.1,
                            help="the label heads' ridge penalty, relative to the mean eigenvalue of their input "
                                 "covariance")
    fit_parser.add_argument('--rounds', type=int, default=5, help="the largest number of refinement rounds")
    fit_parser.add_argument('--max_iter', type=int, default=200,
                            help="the largest number of L-BFGS iterations per refinement round")
    fit_parser.add_argument('--recompute_stats', action='store_true',
                            help="compute the statistics even when FIT_DIR holds them")
    # Define the score subcommand's options: the embedding to score, from a file (--embedding) or computed from
    # fitted mappings (--mapping), exactly one of the two; where to save and write; and how to score
    score_parser = commands.add_parser('score', help='score fitted mappings, or an embedding already computed')
    embedding_input = score_parser.add_mutually_exclusive_group(required=True)
    embedding_input.add_argument('--embedding', help="an embedding in the submission format: {'embeddings', "
                                                     "'frame_number_map'}")
    embedding_input.add_argument('--mapping', nargs='+', metavar='MAPPING_DIR',
                                 help=f"fitted mappings' directories (projections in {MAPS_FILE}, {SUMMARY_FILE}): "
                                      f"their embeddings are computed, then scored")
    score_parser.add_argument('--save_embedding', metavar='FILE',
                              help="with one --mapping: also save the computed embedding here, in the submission "
                                   "format")
    score_parser.add_argument('--embed_only', action='store_true',
                              help="with --mapping and --save_embedding: compute and save the embedding, without "
                                   "scoring")
    score_parser.add_argument('--out_dir', help="evaluation directory (required with --embedding; with one --mapping, "
                                                "default MAPPING_DIR/eval_<test sets>)")
    score_parser.add_argument('--keep_as', default=None,
                              help="name an existing --out_dir is renamed to, next to it (default <out_dir "
                                   "name>_previous)")
    score_parser.add_argument('--test_sets', nargs='+', choices=list(TEST_SETS), default=['test1'],
                              help="test sets to predict and score (default test1, keeping Test 2 unseen; the probes "
                                   "train on SubmissionTrain either way, so Test 1 scores do not depend on this)")
    score_parser.add_argument('--seed_sets', nargs='+', default=None,
                              help="score once per comma-separated triple of evaluator seeds (45,46,47), into "
                                   "<out_dir>_seeds45-46-47; each seed holds out a different 10%% of SubmissionTrain "
                                   "(default: the evaluator's own seeds, into <out_dir>)")
    score_parser.add_argument('--hidden_states', default=None,
                              help=f"with --mapping: HIDDEN_STATES directory to read the hidden states from (default: "
                                   f"the one each mapping's {SUMMARY_FILE} records; the run config's hidden_states is "
                                   f"not used here)")
    score_parser.add_argument('--maps_file', default=MAPS_FILE,
                              help="with --mapping: the file name of the mapping's projections")
    score_parser.add_argument('--no_augmentation', action='store_true',
                              help=f"skip the augmented per-animal probes (with --embedding they need a "
                                   f"{SUMMARY_FILE} next to the file that records a shared + per-animal layout)")
    score_parser.add_argument('--sklearn', action='store_true',
                              help="fit the official score's alpha = 1 probes with sklearn (exact replica of the "
                                   "evaluator, slower) instead of taking them from the float64 solves")
    # Give both subcommands the --config and --device options
    for subcommand_parser in commands.choices.values():
        subcommand_parser.add_argument('--config', metavar='RUN_FILE',
                                       help="run config (module docstring, Configs): the dataset config, the model's "
                                            "results directory and hidden states, and option values, which the command "
                                            "line overrides. Required by fit and score --embedding; for score "
                                            "--mapping, it gives the dataset instead of the mappings' "
                                            f"{SUMMARY_FILE}")
        subcommand_parser.add_argument('--device', default=None, help="torch device (default: cuda if available)")
    return parser, dict(commands.choices)


def option_actions(parser):
    """
    actions = option_actions(parser)
    Lists a parser's options by name (argparse dest), without the help option. argparse has no public list of a
    parser's options, so this reads the parser's _actions.
    Inputs:
    parser: a subcommand's parser (build_parser); argparse.ArgumentParser
    Outputs:
    actions: each option's definition, by its dest; dict {str: argparse.Action}
    """
    return {action.dest: action for action in parser._actions if action.dest != 'help'}


def checked_option_value(action, value):
    """
    converted = checked_option_value(action, value)
    Checks a run config's value of one command-line option and converts it as argparse converts the option's value
    on the command line; this is needed because the run config's values become the options' defaults
    (parse_command_line), and argparse neither checks nor converts defaults that are not strings. A flag (an option
    without a value, such as --recompute_stats) takes true or false; an option of several values (nargs '+') a
    non-empty list of single values (checked_single_value); any other option a single value. Raises ValueError,
    saying what was expected, for any other value.
    Inputs:
    action: the option's definition in its subcommand's parser (option_actions); argparse.Action
    value: the run config's value, as json.load gives it
    Outputs:
    converted: the value: a bool for a flag; a list for an option of several values; otherwise the single value
      (checked_single_value converts each single value)
    """
    # A flag takes true or false
    if action.nargs == 0:
        if not isinstance(value, bool):
            raise ValueError(f"expected true or false, not {value!r}")
        return value
    # An option of several values takes a non-empty list, whose elements are checked one by one
    if action.nargs == '+':
        if not isinstance(value, list) or not value:
            raise ValueError(f"expected a non-empty list, not {value!r}")
        return [checked_single_value(action, element) for element in value]
    return checked_single_value(action, value)


def checked_single_value(action, value):
    """
    converted = checked_single_value(action, value)
    Checks one single value of a command-line option given in a run config (checked_option_value), and converts it to
    the option's type: an option of type int takes an integer; an option of type float takes an integer or a decimal
    number, converted to float; an option without a type takes a string. JSON's true and false are not numbers here,
    although Python's bool is a subclass of int. The value must also be one of the option's choices, if it has any.
    Raises ValueError, saying what was expected, for any other value.
    Inputs:
    action: the option's definition in its subcommand's parser, of type int, float or none; argparse.Action
    value: one value of the run config, as json.load gives it
    Outputs:
    converted: the value, of the option's type; int, float or str
    """
    expected_type = action.type or str
    assert expected_type in (int, float, str), action
    # Check the value's type: a string for a string option, a number but not a bool for a number option, and an
    # integer for an int option
    if expected_type is str:
        valid = isinstance(value, str)
    else:
        valid = (isinstance(value, (int, float)) and not isinstance(value, bool)
                 and (expected_type is float or isinstance(value, int)))
    if not valid:
        raise ValueError(f"expected {expected_type.__name__} values, not {value!r}")
    # Convert it to the option's type, and check it against the option's choices
    converted = expected_type(value)
    if action.choices is not None and converted not in action.choices:
        raise ValueError(f"{converted!r} is not one of {', '.join(map(str, action.choices))}")
    return converted


def parse_command_line(argv=None):
    """
    args, dataset = parse_command_line(argv=None)
    Parses the subcommand (fit or score; module docstring) and its options, each option's value taken, in increasing
    precedence, from its built-in default (build_parser), the run config (--config; load_run_config) and the command
    line, and finds the dataset to fit or score with. Parses twice: once to find the subcommand and --config, then
    again with the run config's values of the subcommand's options as their defaults. A value of an option of the
    other subcommand is not used. score does not take the run config's hidden_states: it reads the hidden states
    that each mapping's summary.json records, unless --hidden_states is on its command line. Exits through the
    subcommand parser's error
    (a usage error: a message, then SystemExit with status 2) if the run config cannot be read or has a problem
    (load_run_config), or if the options do not go together (check_fit_arguments, check_score_arguments).
    Inputs:
    argv: the command-line arguments after the script's name; list of str. None (default): sys.argv[1:]
    Outputs:
    args: the subcommand ('command') and the value of each of its options; argparse.Namespace
    dataset: the dataset record to fit or score with (load_dataset): the run config's, or, for score --mapping
      without --config, the one that the mappings record (recorded_dataset); dict
    """
    parser, subcommand_parsers = build_parser()
    args = parser.parse_args(argv)
    subcommand_parser = subcommand_parsers[args.command]
    # Read the run config, and parse again with its values of the subcommand's options as their defaults (for score,
    # without its hidden_states)
    dataset = None
    if args.config is not None:
        try:
            run_values, dataset = load_run_config(args.config)
        except (OSError, ValueError) as error:
            subcommand_parser.error(str(error))
        options = option_actions(subcommand_parser)
        if args.command == 'score':
            options.pop('hidden_states')
        subcommand_parser.set_defaults(**{key: value for key, value in run_values.items() if key in options})
        args = parser.parse_args(argv)
    # Check that the subcommand's options go together, and find score's dataset
    if args.command == 'fit':
        check_fit_arguments(args, dataset, subcommand_parser)
    else:
        dataset = check_score_arguments(args, dataset, subcommand_parser)
    return args, dataset


def check_fit_arguments(args, dataset, parser):
    """
    check_fit_arguments(args, dataset, parser)
    Checks fit's options after parsing (parse_command_line). Exits through parser.error (a usage error) if there is no
    run config (dataset is None); if --hidden_states or --fit_dir is set neither by the run config nor on the command
    line; if the timescales (--window_half, --clip_series_step) do not fit the dataset's clip length
    (target_timescales); if a bank of --banks is not a bank name (parse_bank_name); or if a bank reaches beyond
    --window_half frames (its single frames or its bumps' reach), as the tap filters' inputs at the window target's
    source frames would then reach beyond the clip.
    Inputs:
    args: fit's parsed options; argparse.Namespace
    dataset: the run config's dataset record (load_dataset), or None without --config; dict
    parser: fit's parser (build_parser), which reports usage errors; argparse.ArgumentParser
    """
    if dataset is None:
        parser.error('fit needs --config RUN_FILE, whose dataset config describes the data')
    missing = [f'--{dest}' for dest in ('hidden_states', 'fit_dir') if getattr(args, dest) is None]
    if missing:
        parser.error(f"fit needs {', '.join(missing)}, from the run config or the command line")
    # Check the timescales against the clip length, the banks' names, and the banks' reach against --window_half
    try:
        target_timescales(dataset, args.window_half, args.clip_series_step)
        definitions = {bank: parse_bank_name(bank) for bank in args.banks}
    except ValueError as error:
        parser.error(str(error))
    too_wide = [bank for bank, definition in definitions.items()
                if max(definition['single_frames_each_side'], definition['bump_reach']) > args.window_half]
    if too_wide:
        parser.error(f"--banks {' '.join(too_wide)}: reach beyond --window_half {args.window_half} frames")


def check_score_arguments(args, dataset, parser):
    """
    dataset = check_score_arguments(args, dataset, parser)
    Checks score's options after parsing (parse_command_line), and gives the dataset to score with: the run config's,
    or, for --mapping without --config, the one that the mappings' summary.json records (recorded_dataset). Exits
    through parser.error (a usage error) if: --embedding is given without --config or without --out_dir, or with
    --save_embedding, --embed_only or --hidden_states; several --mapping directories are given with --out_dir or
    --save_embedding; --embed_only is given without --save_embedding; or, with --mapping and without --config, the
    mappings record no single dataset (recorded_dataset).
    Inputs:
    args: score's parsed options; argparse.Namespace
    dataset: the run config's dataset record (load_dataset), or None without --config; dict
    parser: score's parser (build_parser), which reports usage errors; argparse.ArgumentParser
    Outputs:
    dataset: the dataset record to score with; dict
    """
    # With --embedding: the run config gives the dataset, and only the options that go with --embedding are given
    if args.embedding is not None:
        if dataset is None:
            parser.error('--embedding needs --config RUN_FILE, whose dataset config gives the labels and the tasks')
        if args.out_dir is None:
            parser.error('--embedding needs --out_dir')
        if args.save_embedding or args.embed_only or args.hidden_states:
            parser.error('--save_embedding, --embed_only and --hidden_states go with --mapping')
        return dataset
    # With --mapping: the options given go together, and the dataset comes from the run config or else from the
    # mappings' summaries
    if len(args.mapping) > 1 and (args.out_dir or args.save_embedding):
        parser.error('--out_dir and --save_embedding take one --mapping')
    if args.embed_only and not args.save_embedding:
        parser.error('--embed_only needs --save_embedding')
    if dataset is None:
        try:
            dataset = recorded_dataset(args.mapping)
        except ValueError as error:
            parser.error(str(error))
    return dataset


def main():
    """
    main()
    Parses the subcommand (fit or score; module docstring) and its options (parse_command_line), and runs it (run_fit
    or run_score).
    """
    args, dataset = parse_command_line()
    if args.command == 'fit':
        run_fit(args, dataset)
    else:
        run_score(args, dataset)


if __name__ == '__main__':
    main()
