# Coordinate search over embedding settings (2026-12-03 and 2026-12-04)

We score the agent-centric fly forecasting model on the MABe22 challenge with the challenge's protocol: one embedding
per frame for the whole group (at most 256 numbers for all flies), read out by linear probes.

This file describes a search over every option of the embedding fit.

Directory: `$RESULTS_DIR/coordinate_search/` ([Paths](#paths)).
Script: `coordinate_search.py`, in this directory (with the config files in `configs/` and the job runners of
`evaluation/utils/job_runners.py`). Tables: below, with every fit's scores in
[All results from coordinate search](#all-results-from-coordinate-search); every cycle of every descent, in
`coordinate_search/search_log.md`. More: [Results locations](#results-locations).

## Result

The search's best setting ([Parameters and names](#parameters-and-names)) is layer 6, inputs `win15_clipmean`, 136
shared + 12 per fly dimensions, lambda 0.5, rec 0.4-0.2-0.4-0 and group weight 0.5. Its F1 scores, by category and
averaged over the tasks (Avg. F1), with the official score and with the tuned OR pooled score of
permutation-augmented per-fly probes ([Scores](#scores)):

| test set | score | Fly type | Stim. control | Stim. aggr. | Line category | Male/female | Manual | Avg. F1 |
|---|---|---|---|---|---|---|---|---|
| Test 1 | official | .657 | .509 | .567 | .726 | .897 | .253 | .565 |
| Test 1 | tuned OR pooled, permutation-augmented | .654 | .520 | .546 | .718 | .890 | .421 | .579 |
| Test 2 | official | .600 | .515 | .446 | .757 | .890 | .242 | .520 |
| Test 2 | tuned OR pooled, permutation-augmented | .595 | .515 | .431 | .759 | .875 | .461 | .541 |

The setting was chosen as the best of 308 fits on Test 1's official score, so its Test 1 scores are biased upward;
Test 2, scored once, is the fair measure. [How to run](#how-to-run) shows how to fit it, score it and save its
embedding.

## Paths

Paths in this file are written with these names:

| name | path |
|---|---|
| `$REPO_DIR` | `/groups/branson/home/bransonk/behavioranalysis/code/AnimalPoseForecasting_mabe22`: this repository (branch `mabe22_group_embedding`); the code is in `$REPO_DIR/evaluation/scripts/mabe22/` ([Code](#code)) |
| `$RESULTS_DIR` | `/nrs/branson/AnimalPoseForecasting/mabe22_group_embedding/fly_small_all_epoch500`: the results |
| `$MODEL_WEIGHTS_DIR` | `/groups/branson/home/eyjolfsdottire/code/AnimalPoseForecasting/cluster_out/mabe22_small_all/models`: holds the forecasting model's weights (Eyrun's) |
| `$MODEL_CONFIG_DIR` | `/groups/branson/home/eyjolfsdottire/code/AnimalPoseForecasting/configs`: holds the forecasting model's config |
| `$DATA_DIR` | `/groups/branson/home/eyjolfsdottire/data/MABe22_caltech_fly`: the MABe22 fly data |
| `$PYTHON` | `/groups/branson/home/eyjolfsdottire/mambaforge/envs/transformer/bin/python`: Eyrun's Python environment, used by the cluster jobs |

FIT_DIR and MAPPING_DIR in commands are chosen per run: FIT_DIR is the directory `fit` writes its statistics and
fitted mappings to (`--fit_dir`), and MAPPING_DIR is one fitted mapping's directory in it.

## Terms

Short definitions of the terms used in this file. 

### Data

- **Clip**: from one video of a group of up to 11 flies, 4,500 frames long (also called a sequence).
- **UserTrain**: 426 clips released to challenge participants with only 3 labels, each also one of the 50 tasks:
  `control` (Fly type), `pC1dpublished1_newstim_offvson` (Stim. aggr.) and `perframe_aggression` for the fly in slot
  0 (Manual). Our label term is fit on these.
- **SubmissionTrain**: 217 clips with labels for all 50 tasks. Only the evaluator uses them, to train its probes.
- **Test 1**: 147 clips with labels for all 50 tasks, the challenge's public test set. Every choice was made on Test 1.
- **Test 2**: 179 clips, the challenge's private test set. We scored it only once per setting, at the end.
- **Tasks, categories**: the challenge scores 50 binary classification tasks, in 6 categories, the column names of the
  tables: Fly type (11 tasks), Stim. control (10), Stim. aggr. (15), Line category (7), Male/female (1, per fly) and
  Manual (6, per fly).

### Embedding

- **Hidden state, layer N**: the forecasting model is a transformer with 10 layers (blocks). A fly's hidden state at a
  frame is the output of layer N for that fly at that frame: 256 numbers, computed from the fly's frames up to that
  frame in its session (a session is a run of contiguous tracked frames of one fly). A frame with at least 511
  earlier frames in its session is computed from the 512 frames that end at it; a frame with fewer, from the
  session's frames up to it.
- **Component**: each fly's hidden state is the group mean plus the fly's deviation from it; these are the two
  *components*, the *group-mean component* and the *deviation component*. Each has its own inputs, statistics,
  projection ($W_s$ for the group mean, $W_f$ for the deviations) and embedding dims. The code calls them
  `population` and `deviation`.
- **Layout** `shared+per-fly`: S shared dimensions computed from the group mean by one linear projection, and a block of m per-fly
  dimensions for each of fly slots 0-9, computed from that fly's deviation by a second linear projection used for every fly, with
  S + 10m = 256. For example, 136 shared + 12 per fly. More: [Parameters and names](#parameters-and-names)
- **Inputs (filter bank)**: which frames the embedding at frame t is computed from:
  - `win1`: frame t
  - `win15`: each of frames t-7 to t+7
  - `win1_seqbumps150`: frame t plus smooth averages reaching 150 frames either side
  - The suffix `_clipmean` adds the mean over the whole clip as one more input (e.g. `win15_clipmean`).
- **Loss**: what the fit minimizes: (1 - lambda) x (the reconstruction terms) + lambda x (the label term).
  More: [Loss](#loss)
- **Reconstruction terms (rec F-W-S-M)**: four terms, named by what they reconstruct, with weights F-W-S-M that sum
  to 1: *same frame* (F; code name `frame`); *nearby frames*, every offset up to 150 frames (W; `window`); *distant
  frames*, frames at offsets ±100, ±200, ..., ±4400 within the clip (S; `clip_series`); and *clip average*, the
  group's mean state over the whole clip (M; `clip_mean`). For example, rec 0.5-0-0.5-0. A weight of 0 leaves that
  term out. More: [Loss](#loss)
- **Label term, lambda**: the label term measures how badly linear heads on the embedding predict UserTrain's 3
  labels; lambda is its weight in the loss, between 0 and 1. Lambda 0 leaves the label term out.
- **Group weight**: in the F, W and S terms, the weight of the group-mean reconstruction terms; the deviation component's terms get 1 minus it. At lambda = 0 with the M weight = 0 it does not change the fit, since the per-fly and shared dimension optimizations can then be optimized independently.
- **Setting**: one combination of these parameters, fit once; its directory name lists them, e.g.
  `shared136_perfly12_lambda0.5_win15_clipmean_rec0.4-0.2-0.4-0`.

### Score terms

- **Probe, evaluator seeds**: a probe is a linear classifier for one task, trained on SubmissionTrain's embeddings and
  scored on Test 1 or Test 2. The evaluator trains every probe three times, with seeds 42, 43 and 44; each seed holds
  out a different random 10% of SubmissionTrain's clips. More: [Scores](#scores)
- **F1, Avg. F1**: each task is scored by its F1 on the test set. Avg. F1 is the mean over 49 of the 50 tasks: we
  leave out `male71G01_femaleBDP`, which has a single positive training frame. A category column is the mean over that
  category's tasks.
- **Official score**: the challenge's own score. The evaluator reports only ridge strength alpha = 1, a frame counts
  as positive if any of the 3 seeds' probes says so, and per-fly tasks are scored per slot and averaged over slots.
  More: [Scores](#scores)
- **Tuned OR pooled permutation-augmented score** (suffix `_tuned_or_pooled_permaug` in the code): a score that
  differs from the official score in three ways, and shares its vote. Tuned: each task's alpha is chosen on the
  held-out 10%, from a wider grid than the evaluator's ([Scores](#scores), Alpha). OR: a frame counts as positive if
  any of the 3 seeds' probes says so, as in the official score; the other tuned scores use a majority vote. Pooled: a
  per-fly task is scored with all slots' frames pooled into one F1, instead of averaging per-slot F1s.
  Permutation-augmented: each slot's probe is trained on every slot's labeled frames, with the flies shuffled among
  the slots, so it learns from every fly. The search does not use it; it is quoted once below. More: [Scores](#scores)

### Search

- **Descent**: one run of coordinate descent from its own starting setting. There are three, A, B and C.
- **Cycle**: one step of a descent: every one-parameter change of the descent's current setting is fit, and the
  descent moves to a better setting or stops.
- **End point**: the setting where a descent stops.
- **Combined setting**: when several parameters can each improve the current setting, the setting with all of them
  changed at once.

## Coordinate search

- During coordinate search, we iteratively try different hyperparameter settings. 
- Given hyperparameters, we [optimize](#optimization) the projection matrices to minimize the [loss](#loss)
- This is then scored once by the evaluator's [probes](#score-terms), on [Test 1](#data), with the
  [official score](#scores) ([Avg. F1](#score-terms) over 49 tasks);
- Next hyperparameters searched are chosen based on score improvements.
- [Test 2](#data) is scored once, for the best [end point](#search).

From the descent's current setting, we vary each parameter one at a time within the following values:

| parameter | values tested |
|---|---|
| transformer [layer](#embedding) of the hidden states | 3, 4, 5, 6, 7, 8, 9 |
| input [filter bank](#embedding) | `win1`, `win15`, `win1_seqbumps150`, `win1_clipmean`, `win15_clipmean`, `win1_seqbumps150_clipmean` |
| weight of [same frame](#loss) (F) | 0, 0.5, 1, 2 |
| weight of [window of offsets](#loss) -150,...,0,...,150 frames (W) | 0, 0.5, 1, 2 |
| weight of [long-range offsets](#loss) (S) | 0, 0.5, 1, 2 |
| weight of [clip mean](#loss) (M) | 0, 0.5, 1, 2 |
| [per-fly dimensions](#parameters-and-names) ([shared dimensions](#parameters-and-names)) | 4 (216), 8 (176), 12 (136), 16 (96), 20 (56) |
| weight of supervised term, [lambda](#loss) | 0, 0.25, 0.5, 0.75, 0.9 |
| weight of [group reconstruction](#parameters-and-names) (group weight) | 0.25, 0.5, 0.75; varied only where it can change the fit (lambda > 0 or M > 0) |

F, W, S and M are varied as relative weights, each on its own; the fit uses F / (F + W + S + M), and likewise for the
others, so the four sum to 1. For example, F 1, W 0.5, S 1, M 0 is fit as rec 0.4-0.2-0.4-0.

The three [descents](#search) start from [settings](#embedding) spread over this space, all with equal reconstruction weights (F = W = S = M =
1, fit as rec 0.25-0.25-0.25-0.25) and group weight 0.5:

| descent | layer | inputs | shared | per fly | lambda | rec F-W-S-M | group weight | official Avg. F1, Test 1 |
|---|---|---|---|---|---|---|---|---|
| A | 6 | win1_seqbumps150_clipmean | 136 | 12 | 0.5 | 0.25-0.25-0.25-0.25 | 0.5 | .480 |
| B | 4 | win15 | 176 | 8 | 0 | 0.25-0.25-0.25-0.25 | 0.5 | .508 |
| C | 8 | win1_clipmean | 96 | 16 | 0.9 | 0.25-0.25-0.25-0.25 | 0.5 | .505 |

- In each [cycle](#search), every one-parameter change of the descent's current setting is fit at once (up to 33 fits).
- A parameter can move if its best value beats the current setting by more than a margin of .005.
- If only one parameter can move, it moves. If several can, one more setting is fit, with all of them changed at
  once (the [combined setting](#search)). The descent takes it if it beats the best single change; otherwise it
  makes only the best single change. So each cycle takes the better of a Jacobi-style step (every improving parameter
  at once) and a greedy step (the best single parameter).
- A descent stops when a cycle moves nothing (or after 6 cycles). Results are memorized so that a fit that two descents need is fit once.

## Coordinate search results

All conclusions are on the [official score](#scores), [Test 1](#data) with the challenge's
[evaluator seeds](#score-terms) 42-44, unless [Test 2](#data) is named.

The search made 308 fits, and none failed. Every descent stopped because no one-parameter change gained more than .005:
A after 3 cycles, B after 3 and C after 4.

Descent A's [end point](#search) is the search's best: layer 6, inputs `win15_clipmean`, 136 shared + 12 per
fly, lambda 0.5, rec 0.4-0.2-0.4-0 (F 1, W 0.5, S 1, M 0 before normalizing) and group weight 0.5. It scores .565 on
Test 1 and .520 on Test 2.

It was chosen as the best of 308 fits on Test 1, so its Test 1 score is biased upward, and Test 2 is the fair measure
of it. The fall from Test 1 to Test 2 (.045) is mostly in Stim. aggr. (.567 to .446) and
[Fly type](#data) (.657 to .600); Line category rises (.726 to .757).

Descents B and C end at nearly the same setting: layer 8, `win15` (no clip mean in the inputs), 56 shared + 20 per fly,
rec 0-0.333-0.333-0.333. They differ only in lambda (0 and 0.25) and score .548 and .546, .017 below A. These end
points score much higher in Male/female (.991, against .897 for A) but lower in Fly type (.600 and .598, against .657)
and Line category. 20 per fly is the largest value tested.

The changes that mattered most along the way:
- **The clip mean target M depends on the inputs.** With the clip mean in the inputs (A), setting M from 1 to 0 was the
  largest gain of the search (.480 to .554), and at A's end point any M > 0 costs .055-.071. Without the clip mean in
  the inputs (B), M = 1 scores a little higher than M = 0 (.548 against .540).
- **Same frame weight F.** B and C both moved F to 0; A keeps F = 1 (0.4 after normalizing), and F = 0 costs .048 there.
- **Lambda changes little** near every end point: .557-.565 over lambda 0 to 0.9 at A's, .544-.548 at B's and C's.
- **The best layer depends on the other parameters.** A stays at layer 6, with 7 close (.561). B and C stay at layer 8,
  with 9 next (.537 and .538).
- **Changing several parameters at once often lost.** Of the 7 [combined settings](#search), 4 scored below the best single change. In A's first cycle, 8 parameters could each improve the start, but all 8 changed together scored .538, below the .554 of M alone.

The highest-scoring fit of the search is A's end point with group weight 0.75 (.566). It beats the end point by .002,
less than the margin, so A did not move to it.

**How each descent moved** (official Avg. F1 on Test 1; "could move" lists each parameter whose best value beat the
current setting by more than .005, with that value's score):

| descent | cycle | current setting's score | could move | combined setting | move made | new score |
|---|---|---|---|---|---|---|
| A | 1 | .480 | layer 9 (.506), inputs win15 (.524), F 0 (.525), W 0 (.507), S 2 (.493), M 0 (.554), per fly 20 (.513), group weight 0.25 (.495) | .538 | M 0 | .554 |
| A | 2 | .554 | inputs win15_clipmean (.562), W 0.5 (.561) | .565 | both | .565 |
| A | 3 | .565 | none | | stop | |
| B | 1 | .508 | layer 8 (.525), F 0 (.529), M 0 (.518), per fly 20 (.528) | .540 | all 4 | .540 |
| B | 2 | .540 | M 1 (.548), per fly 16 (.545) | .539 | M 1 | .548 |
| B | 3 | .548 | none | | stop | |
| C | 1 | .505 | layer 3 (.525), inputs win15 (.526), F 0 (.520), S 2 (.526), M 0 (.515) | .518 | inputs win15 | .526 |
| C | 2 | .526 | layer 4 (.534), F 0 (.536) | .519 | F 0 | .536 |
| C | 3 | .536 | per fly 20 (.544), lambda 0.25 (.542) | .546 | both | .546 |
| C | 4 | .546 | none | | stop | |

**End points** (official, Test 1):

| descent | layer | shared | per fly | lambda | inputs | rec F-W-S-M | group weight | Fly type | Stim. control | Stim. aggr. | Line category | Male/female | Manual | Avg. F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 6 | 136 | 12 | 0.5 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | .657 | .509 | .567 | .726 | .897 | .253 | .565 |
| B | 8 | 56 | 20 | 0 | win15 | 0-0.333-0.333-0.333 | 0.5 | .600 | .525 | .559 | .691 | .991 | .228 | .548 |
| C | 8 | 56 | 20 | 0.25 | win15 | 0-0.333-0.333-0.333 | 0.5 | .598 | .521 | .560 | .685 | .991 | .232 | .546 |

**The search's best on Test 1 and Test 2** (official):

| test set | layer | shared | per fly | lambda | inputs | rec F-W-S-M | group weight | Fly type | Stim. control | Stim. aggr. | Line category | Male/female | Manual | Avg. F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Test 1 | 6 | 136 | 12 | 0.5 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | .657 | .509 | .567 | .726 | .897 | .253 | .565 |
| Test 2 | 6 | 136 | 12 | 0.5 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | .600 | .515 | .446 | .757 | .890 | .242 | .520 |

On the [tuned OR pooled permutation-augmented score](#score-terms), not used by the search, it scores .579 on Test 1
and .541 on Test 2.

**One-parameter changes around the search's best** (A's last cycle; official Avg. F1 on Test 1). The end point
is layer 6, `win15_clipmean`, F 1, W 0.5, S 1, M 0 (rec 0.4-0.2-0.4-0), 12 per fly, lambda 0.5, group weight 0.5,
scoring .565. F, W, S and M are relative weights, before normalizing:

| parameter | official Avg. F1 for each value (the end point's own value marked "end point") |
|---|---|
| layer | 3: .524, 4: .538, 5: .545, 6: .565 (end point), 7: .561, 8: .527, 9: .536 |
| inputs | win1: .518, win15: .528, win1_seqbumps150: .529, win1_clipmean: .540, win15_clipmean: .565 (end point), win1_seqbumps150_clipmean: .561 |
| same frame (F) | 0: .517, 0.5: .530, 1: .565 (end point), 2: .544 |
| window (W) | 0: .553, 0.5: .565 (end point), 1: .562, 2: .560 |
| long-range offsets (S) | 0: .514, 0.5: .547, 1: .565 (end point), 2: .518 |
| clip mean (M) | 0: .565 (end point), 0.5: .509, 1: .500, 2: .493 |
| per fly | 4: .513, 8: .516, 12: .565 (end point), 16: .547, 20: .521 |
| lambda | 0: .557, 0.25: .563, 0.5: .565 (end point), 0.75: .565, 0.9: .562 |
| group weight | 0.25: .564, 0.5: .565 (end point), 0.75: .566 |

## Parameters and names

Tables list each setting's parameters as columns:

| Column | Meaning |
|---|---|
| layer | the transformer layer whose hidden states are embedded and reconstructed |
| shared, per fly | dims of the group-mean component and per fly slot (shared + 10 x per fly = 256): the group mean over the flies through one linear projection (shared dims), plus each fly's deviation from it through a second linear projection used for every fly (per-fly dims, blocks for slots 0-9; slot 10's is implied, since the deviations sum to zero) |
| lambda | weight on the label loss |
| inputs | win1 = the current frame; win15 = frames t-7..t+7; win1_seqbumps150 = the current frame plus smooth bumps out to +-150; the suffix _clipmean adds one more filter, the mean over the whole clip (the same value at every frame of the clip) |
| rec F-W-S-M | weights on the four reconstruction terms, normalized to sum 1: same-frame reconstruction (F), nearby-frames prediction (W, offsets up to 150 frames), long-range prediction (S, offsets of 100, 200, ..., 4400 frames) and the clip group mean (M); see [Loss](#loss) |
| group weight | $\omega_s$, the group-mean component's weight in the same-frame, nearby-frames and long-range terms; the deviation component's is $1 - \omega_s$. It changes the fit only at lambda > 0 or with a clip group mean weight; elsewhere the two components are separate problems. |
| optim | closed form: the solution from UserTrain statistics alone (where the fit starts); L-BFGS: that solution refined by L-BFGS on the exact loss. More: [Optimization](#optimization) |

Directory names: `shared<S>_perfly<m>_lambda<lambda>_<inputs>_rec<F-W-S-M>[_group<w_s>]`, e.g.
`shared136_perfly12_lambda0.5_win15_clipmean_rec0.4-0.2-0.4-0` (group weight 0.5, the default, is not in the
name) or `shared56_perfly20_lambda0.25_win15_rec0-0.333-0.333-0.333_group0.75`.
Setting directory names do not include the layer: the search keeps one directory per layer (`layer03/` ...
`layer09/`).

The loss that lambda, rec F-W-S-M and the group weight weight is written out in [Loss](#loss).

## Scores

All development scores are on Test 1. Test 2 is scored once per setting, at the end; in the search, only for
its best end point.

The evaluator computes 8 scores, every combination of three choices:

| Score | Probe alpha | Vote over 3 seeds | Per-fly tasks | Code suffix |
|---|---|---|---|---|
| tuned pooled | chosen on the held-out 10% | majority | pooled over fly slots | `_tuned_pooled` |
| tuned | chosen on the held-out 10% | majority | averaged over slots | `_tuned` |
| tuned OR pooled | chosen on the held-out 10% | any seed (OR) | pooled over fly slots | `_tuned_or_pooled` |
| tuned OR | chosen on the held-out 10% | any seed (OR) | averaged over slots | `_tuned_or` |
| majority pooled | 1 | majority | pooled over fly slots | `_majority_pooled` |
| majority | 1 | majority | averaged over slots | `_majority` |
| official pooled | 1 | any seed (OR) | pooled over fly slots | `_pooled` |
| official (the challenge's score) | 1 | any seed (OR) | averaged over slots | (none) |

"Pooled" adds up each slot's hits and misses before computing F1, instead of averaging per-slot F1s (which lets tiny
or all-negative slots count fully). Each score is the mean F1 over 49 of the 50 fly tasks: `male71G01_femaleBDP` is
left out of every average (Avg. F1 and the Fly type column; it has a single positive training frame), though its
per-task score is still saved. The official evaluator averages all 50. In every score, each fly slot's task is predicted by that slot's own probe.

**Alpha.** The official score uses alpha = 1, as the challenge reports it. The tuned scores choose, per task, among
the evaluator's grid {0.1, 0.5, 1, 2, 5} and c x (mean eigenvalue of the probe's weighted Gram matrix) for c in
{1e-4, 1e-3, 1e-2, 0.1, 1}. Ridge's data term is a sum over the training rows (sample weights sum to the number of
rows, as in sklearn and the evaluator), so its curvature grows with the number of rows, and alphas of 0.1-5 barely
regularize. The relative alphas are in the data's own units.

**Augmented per-fly probes.** All 8 scores are also computed with per-fly probes that learn from every slot's labels
of the task (other tasks unchanged):

| Probes | Training rows for slot k's probe | Suffix |
|---|---|---|
| standard | slot k's labeled frames | (none) |
| swap-augmented | every slot j's labeled frames where slot k has a fly, flies j and k exchanged | `_swapaug` |
| permutation-augmented | the same frames 4 times each, fly j moved to slot k and the other flies shuffled at random among the slots with a fly | `_permaug` |

Slot numbers are arbitrary, so these are the same frames with the flies relabeled. Each probe still predicts only its
own slot's test frames.

**What the search compares on:** the official score, with the challenge's evaluator seeds 42-44. Every
evaluation also saves the other scores. `analysis.py settings --compact` shows the tuned OR pooled
permutation-augmented score first (`_tuned_or_pooled_permaug`), with the standard and swap-augmented tuned OR pooled
scores, tuned pooled with permutation-augmented probes and the official score beside it.

## Method

- **Layout:** the group mean over the flies present goes through one linear projection ($S$ dims); each fly's deviation from
  the mean goes through a second linear projection shared by all flies ($m$ dims per fly, slots 0-9; slot 10's block is implied, since
  the deviations sum to zero). Permuting the flies permutes the blocks.
- **Inputs:** each series (the group mean, each fly's deviation) through a filter bank: the current frame (win1) or
  nearby frames too (win15, win1_seqbumps150), optionally plus the clip mean (`_clipmean`).
- **Loss:** (1 - lambda) x reconstruction + lambda x the mean of 1 - R^2 of ridge heads for the 3 labels released for
  UserTrain. Reconstruction is a weighted sum (rec F-W-S-M) of four terms, each the fraction of variance linear
  decoders miss, on SubmissionTrain, Test 1 and Test 2, all with source and target frames inside the clip:
  same-frame reconstruction; nearby-frames prediction (every offset up to $r_{window} = 150$ frames, one decoder per
  offset); long-range prediction (offsets of 100, 200, ..., 4400 frames, one decoder per offset, each offset's
  term a fraction of its own variance, averaged over the offsets); and the clip group mean (group-mean component only). In the
  first three the group-mean and deviation components are each a fraction of their own variance, weighted $\omega_s$ and
  $1 - \omega_s$ (group weight).
- **Fitting:** the decoders and heads are solved in closed form; the projections start from a closed-form solution on
  UserTrain statistics, then L-BFGS on the exact loss (GPU, float64). More: [Optimization](#optimization)
- **Code:** `group_embedding.py` (`fit`).

### Loss

Notation:
- The data are $N$ clips, indexed by $n$, from SubmissionTrain, Test 1 and Test 2, each of $T = 4500$ frames, indexed
  by $t = 1, \dots, T$. The clip index is left off quantities at a frame ($h_{t,i}$, $\mu_t$, ...).
- $d = 256$ is the hidden state dimensionality.
- At frame $t$ of a clip, $P_t$ is the set of flies present and $n_t = |P_t|$ their number. $n_{max} = 11$ is the
  maximum number of flies, and flies are indexed by their slot $i = 0, \dots, n_{max} - 1$.
- $h_{t,i} \in \mathbb{R}^d$ is fly $i$'s hidden state.
- $\mu_t = \frac{1}{n_t}\sum_{i \in P_t} h_{t,i}$ is the group mean at frame $t$.
- $\delta_{t,i} = h_{t,i} - \mu_t$ is fly $i$'s deviation from the group mean.
- $\bar\mu_n = \frac{1}{T} \sum_{t=1}^{T} \mu_t$ is the clip mean.
- $\bar\mu = \frac{1}{N}\sum_n \bar\mu_n$ is the total mean.
- For each clip and time point $t$ the embedding's inputs are the centered group mean and each fly's deviation through
  the filter bank of the inputs column (filters $f_1, \dots, f_B$, filter $f_b$ with window $u = -r_b, \dots, r_b$);
  $[v_b]_{b=1}^B$ stacks the $B$ vectors $v_b \in \mathbb{R}^d$ into one vector in $\mathbb{R}^{Bd}$:
  - $x^s_t = \left[ \sum_{u=-r_b}^{r_b} f_b(u) (\mu_{t+u} - \bar\mu) \right]_{b=1}^B,\quad x^s_t \in \mathbb{R}^{Bd}$
  - $x^f_{t,i} = \left[ \sum_{u=-r_b}^{r_b} f_b(u)\, \delta_{t+u,i} \right]_{b=1}^B,\quad x^f_{t,i} \in \mathbb{R}^{Bd}$
  - For parameter setting win1, $B = 1$, $x^s_t = \mu_t - \bar\mu$ and $x^f_{t,i} = \delta_{t,i}$.
  - $\mu_{t+u} - \bar\mu$ and $\delta_{t+u,i}$ are taken as 0 outside the clip. The `_clipmean` banks' last filter is
    the clip mean, $f_B(u) = 1/T$ for $u = -(T-1), \dots, T-1$: at every frame of a clip it gives $\bar\mu_n - \bar\mu$
    in $x^s_t$ and fly $i$'s mean deviation over the clip in $x^f_{t,i}$.
  - $x$ and $y$ are the inputs at every frame of every split (UserTrain, SubmissionTrain, Test 1, Test 2) and the
    labels $y_{j,t}$, released only for some UserTrain frames. The reconstruction terms use
    the $N$ clips of SubmissionTrain, Test 1 and Test 2; the label terms the labeled UserTrain frames.
- $S$ is the number of shared dimensions in the representation.
- $m$ is the number of dimensions per fly.
- $N_f$ is the number of (clip, fly) pairs with a fly present in every frame of the clip; $(n,i)$ runs over them.
- $j \in \{\mathrm{control}, \mathrm{stimulus}, \mathrm{agg}\}$ are the three labels released for UserTrain: control,
  stimulus (`pC1dpublished1_newstim_offvson`) and agg (`perframe_aggression`, about the fly in slot 0).
- $y_{j,t} = \pm 1$ is label $j$ at a UserTrain frame $t$ labeled for $j$ (+1 for a positive frame, -1 for a
  negative one), and $w_{j,t}$ its balanced class weight (below), with which $y_j$ has weighted mean 0 and weighted
  variance 1.
- $x_{j,t}$ and $W_j$ are label $j$'s head input and projection: $x^s_t$ and $W_s$ for control and stimulus;
  $[x^s_t;\, x^f_{t,0}]$ and $\mathrm{blockdiag}(W_s, W_f)$ for agg (slot 0's fly).
- Label $j$'s statistics are weighted averages over its usable frames $t$ (labeled, with at least one fly present
  and every fly present having a cached state, and, for agg, a fly in slot 0), $n_j$ frames of which $n_j^+$ are
  positive. Each class's weights sum to half the total, so the two classes count equally:

  $$w_{j,t} = \begin{cases} \dfrac{n_j}{2\,n_j^+} & y_{j,t} = +1 \\[1ex] \dfrac{n_j}{2\,(n_j - n_j^+)} & y_{j,t} = -1 \end{cases}, \qquad \bar x_j = \frac{\sum_t w_{j,t}\, x_{j,t}}{\sum_t w_{j,t}},$$

  $$\Sigma_j = \frac{\sum_t w_{j,t}\, (x_{j,t} - \bar x_j)(x_{j,t} - \bar x_j)^\top}{\sum_t w_{j,t}}, \qquad c_j = \frac{\sum_t w_{j,t}\, (x_{j,t} - \bar x_j)\, y_{j,t}}{\sum_t w_{j,t}},$$

  and $\gamma_j = \rho \operatorname{tr} \Sigma_j / \dim \Sigma_j$ is the head's ridge strength, with $\rho$ the label ridge
  (`--label_ridge`).

The embedding (shared+per-fly) is
$$z_t = \left[\,W_s^\top x^s_t,\; W_f^\top x^f_{t,0},\; \dots,\; W_f^\top x^f_{t,n_{max}-2}\,\right], \qquad W_s \in \mathbb{R}^{Bd \times S},\; W_f \in \mathbb{R}^{Bd \times m},\; S + (n_{max}-1)m = 256.$$

The blocks are stacked into one vector $z_t \in \mathbb{R}^{256}$. Slot $n_{max} - 1$ gets no block: the deviations
sum to zero over the flies present.

The fit chooses
- The projections $W = (W_s, W_f)$;
- Linear decoders:
  - **Group frame decoder**. From the shared embedding $z^s_t$ to the group mean $\mu_t-\bar\mu$ for the frame target: $D_{s\mathrm{frame}} \in \mathbb{R}^{d \times S}$, for $t = 1, \dots, T$.
  - **Lagged group frame decoders**. From the shared embedding $z^s_t$ to the group mean $\mu_{t+\tau}-\bar\mu$: $D_{s\tau} \in \mathbb{R}^{d \times S}$ for each lag $\tau \in \{-r_{window},\dots,r_{window}\}$, for $t = r_{window}+1, \dots, T-r_{window}$.
  - **Long-range group decoders**. From the shared embedding $z^s_t$ to the group mean $\mu_{t+\tau}-\bar\mu$: $D^{\mathrm{series}}_{s\tau} \in \mathbb{R}^{d \times S}$ for each long-range offset $\tau \in \mathcal{T}_{series}$, for the source frames $t \in F_\tau$ (both defined below the loss).
  - **Clip group mean decoder**. From the shared embedding $z^s_t$ to the clip group mean $\bar\mu_n - \bar\mu$: $D_{s\mathrm{clipmean}} \in \mathbb{R}^{d \times S}$, for $t = 1, \dots, T$.
  - **Fly frame decoder**. From fly $i$'s embedding $z^f_{t,i}$ to the corresponding fly's deviation $\delta_{t,i}$ for the frame target: $D_{f\mathrm{frame}} \in \mathbb{R}^{d \times m}$, for $t = 1, \dots, T$.
  - **Lagged fly frame decoders**. From fly $i$'s embedding $z^f_{t,i}$ to the corresponding fly's deviation $\delta_{t+\tau,i}$: $D_{f\tau} \in \mathbb{R}^{d \times m}$ for each lag $\tau \in \{-r_{window},\dots,r_{window}\}$, for $t = r_{window}+1, \dots, T-r_{window}$. Note that fly $n_{max}-1$ is not explicitly represented by the embedding, and is implicitly reconstructed as $z^f_{t,n_{max}-1} = -\sum_{i=0}^{n_{max}-2} z^f_{t,i}$.
  - **Long-range fly decoders**. From fly $i$'s embedding $z^f_{t,i}$ to the corresponding fly's deviation $\delta_{t+\tau,i}$: $D^{\mathrm{series}}_{f\tau} \in \mathbb{R}^{d \times m}$ for each $\tau \in \mathcal{T}_{series}$, for $t \in F_\tau$.
- **Group label decoders**. Linear decoders from the shared embedding to the group-level labels $y_{\mathrm{control},t}, y_{\mathrm{stimulus},t}$: $D_{\mathrm{control}}, D_{\mathrm{stimulus}} \in \mathbb{R}^{1 \times S}$.
- **Fly label decoder**. Linear decoder from the shared embedding and slot 0's fly embedding $(z^s_t,z^f_{t,0})$ to the fly-level label $y_{\mathrm{agg},t}$: $D_{\mathrm{agg}} \in \mathbb{R}^{1 \times (S+m)}$.

The fit minimizes
$$L(x, y; W, D) = (1 - \lambda) \Big[ \omega_{\mathrm{frame}} \big( \omega_s L_{s\mathrm{frame}} + \omega_f L_{f\mathrm{frame}} \big) + \omega_{\mathrm{window}} \big( \omega_s L_{s\mathrm{lag}}
  + \omega_f L_{f\mathrm{lag}} \big) + \omega_{\mathrm{series}} \big( \omega_s L_{s\mathrm{series}} + \omega_f L_{f\mathrm{series}} \big) + \omega_{\mathrm{clipmean}}\, L_{s\mathrm{clipmean}} \Big] + \frac{\lambda}{3} \Big[ L_{\mathrm{control}} + L_{\mathrm{stimulus}} +
  L_{\mathrm{agg}} \Big],$$
where $\lambda \in [0, 1]$ (the lambda column) weights reconstruction against the labels, the weights
$\omega_{\mathrm{frame}}, \omega_{\mathrm{window}}, \omega_{\mathrm{series}}, \omega_{\mathrm{clipmean}} \ge 0$ (the rec
F-W-S-M column, normalized to sum to 1; e.g. rec 1-0-0-0 is same-frame reconstruction only) weight the four
reconstruction terms, $\omega_s, \omega_f \ge 0$ with $\omega_s + \omega_f = 1$ (group weight $\omega_s$) weight the
group-mean and deviation components of the same-frame, nearby-frames and long-range terms (the clip group mean has
the group-mean component only, with weight 1), and
- **Group frame**:
  $$L_{s\mathrm{frame}}(x^s; W_s, D_{s\mathrm{frame}}) = \frac{1}{V_{s\mathrm{frame}}} \frac{1}{NT} \sum_n \sum_{t=1}^{T} \lVert (\mu_t - \bar\mu) - D_{s\mathrm{frame}} W_s^\top x^s_t \rVert^2$$
- **Lagged group frame**:
  $$L_{s\mathrm{lag}}(x^s; W_s, \{D_{s\tau}\}) = \frac{1}{V_{s\mathrm{window}}} \frac{1}{N T_{\mathrm{interior}} (2r_{window}+1)} \sum_n \sum_{t=r_{window}+1}^{T-r_{window}} \sum_{\tau=-r_{window}}^{r_{window}} \lVert (\mu_{t+\tau} - \bar\mu) - D_{s\tau} W_s^\top x^s_t \rVert^2$$
- **Long-range group prediction**:
  $$L_{s\mathrm{series}}(x^s; W_s, \{D^{\mathrm{series}}_{s\tau}\}) = \frac{1}{|\mathcal{T}_{series}|} \sum_{\tau \in \mathcal{T}_{series}} \frac{1}{V_{s\tau}} \frac{1}{N (T - |\tau|)} \sum_n \sum_{t \in F_\tau} \lVert (\mu_{t+\tau} - \bar\mu) - D^{\mathrm{series}}_{s\tau} W_s^\top x^s_t \rVert^2$$
- **Clip group mean**:
  $$L_{s\mathrm{clipmean}}(x^s; W_s, D_{s\mathrm{clipmean}}) = \frac{1}{V_{\mathrm{clipmean}}} \frac{1}{NT} \sum_n \sum_{t=1}^{T} \lVert (\bar\mu_n - \bar\mu) - D_{s\mathrm{clipmean}} W_s^\top x^s_t \rVert^2$$
- **Fly frame**:
  $$L_{f\mathrm{frame}}(x^f; W_f, D_{f\mathrm{frame}}) = \frac{1}{V_{f\mathrm{frame}}} \frac{1}{N_f T} \sum_{(n,i)} \sum_{t=1}^{T} \lVert \delta_{t,i} - D_{f\mathrm{frame}} W_f^\top x^f_{t,i} \rVert^2$$
- **Lagged fly frame**:
  $$L_{f\mathrm{lag}}(x^f; W_f, \{D_{f\tau}\}) = \frac{1}{V_{f\mathrm{window}}} \frac{1}{N_f T_{\mathrm{interior}} (2r_{window}+1)} \sum_{(n,i)} \sum_{t=r_{window}+1}^{T-r_{window}} \sum_{\tau=-r_{window}}^{r_{window}} \lVert \delta_{t+\tau,i} - D_{f\tau} W_f^\top x^f_{t,i} \rVert^2$$
- **Long-range fly prediction**:
  $$L_{f\mathrm{series}}(x^f; W_f, \{D^{\mathrm{series}}_{f\tau}\}) = \frac{1}{|\mathcal{T}_{series}|} \sum_{\tau \in \mathcal{T}_{series}} \frac{1}{V_{f\tau}} \frac{1}{N_f (T - |\tau|)} \sum_{(n,i)} \sum_{t \in F_\tau} \lVert \delta_{t+\tau,i} - D^{\mathrm{series}}_{f\tau} W_f^\top x^f_{t,i} \rVert^2$$
- **Group labels**, $j \in \{\mathrm{control}, \mathrm{stimulus}\}$:
  $$L_j(x^s, y_j; W_s, D_j) = \frac{1}{\sum_{t} w_{j,t}} \sum_{t} w_{j,t} \big(y_{j,t} - D_j W_j^\top (x_{j,t} - \bar x_j)\big)^2 + \gamma_j \lVert D_j W_j^\top \rVert^2$$
- **Fly label**, agg:
  $$L_{\mathrm{agg}}(x, y_{\mathrm{agg}}; W, D_{\mathrm{agg}}) = \frac{1}{\sum_{t} w_{\mathrm{agg},t}} \sum_{t} w_{\mathrm{agg},t} \big(y_{\mathrm{agg},t} - D_{\mathrm{agg}} W_{\mathrm{agg}}^\top (x_{\mathrm{agg},t} - \bar x_{\mathrm{agg}})\big)^2 + \gamma_{\mathrm{agg}} \lVert D_{\mathrm{agg}} W_{\mathrm{agg}}^\top \rVert^2$$

$T_{\mathrm{interior}} = T - 2 r_{window}$ is the number of source frames per clip of the lag terms. The long-range
offsets are every $\Delta$-th offset ($\Delta$ = `clip_series_step`, 100 here) that fits in the clip,
$\mathcal{T}_{series} = \{\pm \Delta, \pm 2\Delta, \dots, \pm 44\Delta\}$ (88 offsets, up to 4400 frames), and offset
$\tau$'s source frames are those whose target frame is also in the clip,
$F_\tau = \{t : 1 \le t \le T,\ 1 \le t + \tau \le T\}$, $T - |\tau|$ frames per clip. The normalizers are each component's
own variance:
- $V_{s\mathrm{frame}} = \frac{1}{NT}\sum_n \sum_{t=1}^{T} \lVert \mu_t - \bar\mu \rVert^2$, the variance of the
  group mean, per frame.
- $V_{f\mathrm{frame}} = \frac{1}{N_f T}\sum_{(n,i)} \sum_{t=1}^{T} \lVert \delta_{t,i} \rVert^2$, the variance of a
  fly's deviation, per frame.
- $V_{s\mathrm{window}} = \frac{1}{N T_{\mathrm{interior}} (2r_{window}+1)}\sum_n \sum_{t=r_{window}+1}^{T-r_{window}} \sum_{\tau=-r_{window}}^{r_{window}} \lVert \mu_{t+\tau} - \bar\mu \rVert^2$,
  the variance of the group mean at the $2r_{window}+1$ frames the lag terms reconstruct from each source frame,
  averaged over those frames and over the source frames; about $V_{s\mathrm{frame}}$.
- $V_{f\mathrm{window}} = \frac{1}{N_f T_{\mathrm{interior}} (2r_{window}+1)}\sum_{(n,i)} \sum_{t=r_{window}+1}^{T-r_{window}} \sum_{\tau=-r_{window}}^{r_{window}} \lVert \delta_{t+\tau,i} \rVert^2$,
  the same for a fly's deviation.
- $V_{s\tau} = \frac{1}{N (T - |\tau|)}\sum_n \sum_{t \in F_\tau} \lVert \mu_{t+\tau} - \bar\mu \rVert^2$ and
  $V_{f\tau} = \frac{1}{N_f (T - |\tau|)}\sum_{(n,i)} \sum_{t \in F_\tau} \lVert \delta_{t+\tau,i} \rVert^2$, the
  variance of long-range offset $\tau$'s target frames, so each offset counts equally.
- $V_{\mathrm{clipmean}} = \frac{1}{N}\sum_n \lVert \bar\mu_n - \bar\mu \rVert^2$, the variance of the clip group mean
  across clips.
So each term is the fraction of its own component's variance missed.

The reconstruction terms' sums are over the clips of SubmissionTrain, Test 1 and Test 2 (no labels are used), so each
component's terms are averages over its own series and source frames. The label terms' sums are over UserTrain's frames
labeled for $j$.

The label terms are the squared error of linear heads on the embedding, plus a ridge penalty; predicting 0 scores 1.
The penalty is on the head's weights expressed on the hidden states, $D_j W_j^\top$, so rescaling the projection vectors
cannot shrink it. (The code centers UserTrain's group mean by UserTrain's own total mean rather than $\bar\mu$; the
heads subtract $\bar x_j$, so this matters only where a filter reaches beyond a clip's ends.)

### Optimization

The fit chooses the projections $W = (W_s, W_f)$ ([Loss](#loss)). The code is
`fit_setting` in `group_embedding.py`. It works in five steps.

1. **Solve out the decoders and heads.** For any $W$, every decoder and every label head has an exact least-squares
   solution, so the loss becomes a function of $W$ alone (formulas below). It depends only on the subspace each
   component's projection vectors span: replacing $W_s$ by $W_s R$, for any invertible $R$, leaves it unchanged (likewise $W_f$).
2. **Restrict the inputs.** Each component's projection vectors are restricted to the eigen-directions of its SubmissionTrain/Test
   input covariance $\Sigma_{\cdot,\mathrm{frame}}$ with eigenvalues above $10^{-6}$ times the largest
   (`INPUT_FLOOR`). Consecutive frames are nearly identical, so the input covariance has directions of almost no
   variance, in which the fractions kept below are numerically meaningless.
3. **Start from a closed-form solution.** An approximate loss replaces every covariance by UserTrain's, and every
   term's input covariance by the same-frame term's (for the long-range offsets, each offset's $A A^\top / V$ is averaged
   over the offsets). Its minimum is one eigenproblem per component, solved exactly; this is where the fit starts.
   UserTrain's statistics therefore skip the per-block input covariances, which only the exact loss needs.
4. **Refine with L-BFGS.** L-BFGS, a gradient-based optimizer (PyTorch, GPU, float64, strong Wolfe line search),
   minimizes the exact loss from that start: up to 5 rounds of up to 200 iterations, re-orthonormalizing the
   projection vectors between rounds and stopping when a round lowers the loss by less than $10^{-12}$. If the refined
   projections give a fraction kept or an $R^2$ above 1 (a numerical failure), the start is kept instead. In the
   tables' optim column, "closed form" is the start alone and "L-BFGS" the refined fit.
5. **Rotate.** Each component's projection vectors are replaced by an orthonormal basis of the same subspace, rotated to the
   principal axes of the SubmissionTrain/Test inputs (largest variance first). The loss does not change, but this
   sets the numbers the probes see.

**The loss as a function of the projections (step 1).** For given projections, each decoder's and each head's best
value is a least-squares solution: each decoder appears only in its target's term, and each head only in its
label's. The code solves them out, so $L$ becomes a function of $W$ alone. With the best decoders, each
reconstruction term is 1 minus a fraction kept, computed from the target's input covariance and input-target
cross-covariances (`reconstruction_moments` in `group_embedding.py`; the window's at every lag by FFT
cross-correlations). For the frame and window targets,

$$\Sigma_{s,\mathrm{frame}} = \frac{1}{NT} \sum_n \sum_{t=1}^{T} x^s_t (x^s_t)^\top, \qquad A_{s,\mathrm{frame}} = \frac{1}{NT} \sum_n \sum_{t=1}^{T} x^s_t (\mu_t - \bar\mu)^\top, \qquad M_{s,\mathrm{frame}} = A_{s,\mathrm{frame}} A_{s,\mathrm{frame}}^\top,$$

$$\Sigma_{s,\mathrm{window}} = \frac{1}{N T_{\mathrm{interior}}} \sum_n \sum_{t=r_{window}+1}^{T-r_{window}} x^s_t (x^s_t)^\top, \qquad A_{s,\tau} = \frac{1}{N T_{\mathrm{interior}}} \sum_n \sum_{t=r_{window}+1}^{T-r_{window}} x^s_t (\mu_{t+\tau} - \bar\mu)^\top, \qquad M_{s,\mathrm{window}} = \frac{1}{2r_{window}+1} \sum_{\tau=-r_{window}}^{r_{window}} A_{s,\tau} A_{s,\tau}^\top,$$

and the fly versions likewise from $x^f_{t,i}$ and $\delta_{t+\tau,i}$, with $\frac{1}{N_f T}\sum_{(n,i)}$ and
$\frac{1}{N_f T_{\mathrm{interior}}}\sum_{(n,i)}$. Then

$$L_{s\mathrm{frame}} = 1 - \frac{\operatorname{tr}\big[(W_s^\top \Sigma_{s,\mathrm{frame}} W_s)^{-1} W_s^\top M_{s,\mathrm{frame}} W_s\big]}{V_{s\mathrm{frame}}}, \qquad L_{f\mathrm{frame}} = 1 - \frac{\operatorname{tr}\big[(W_f^\top \Sigma_{f,\mathrm{frame}} W_f)^{-1} W_f^\top M_{f,\mathrm{frame}} W_f\big]}{V_{f\mathrm{frame}}},$$

and $L_{s\mathrm{lag}}$, $L_{f\mathrm{lag}}$ likewise with $\Sigma_{\cdot,\mathrm{window}}$, $M_{\cdot,\mathrm{window}}$
and $V_{\cdot\mathrm{window}}$. For long-range offset $\tau$, each offset has its own input covariance over its own
source frames,

$$\Sigma_{s\tau} = \frac{1}{N (T - |\tau|)} \sum_n \sum_{t \in F_\tau} x^s_t (x^s_t)^\top, \qquad A^{\mathrm{series}}_{s\tau} = \frac{1}{N (T - |\tau|)} \sum_n \sum_{t \in F_\tau} x^s_t (\mu_{t+\tau} - \bar\mu)^\top,$$

$$L_{s\mathrm{series}} = 1 - \frac{1}{|\mathcal{T}_{series}|} \sum_{\tau \in \mathcal{T}_{series}} \frac{\operatorname{tr}\big[(W_s^\top \Sigma_{s\tau} W_s)^{-1} W_s^\top A^{\mathrm{series}}_{s\tau} (A^{\mathrm{series}}_{s\tau})^\top W_s\big]}{V_{s\tau}},$$

and $L_{f\mathrm{series}}$ likewise. Since $T = 45 \Delta$ and every offset is a multiple of $\Delta$, each $F_\tau$ is
a run of whole 100-frame blocks of the clip, so the code stores one input covariance per block and gets each
$\Sigma_{s\tau}$ exactly as a sum of blocks (cumulative sums over the 45 blocks); the cross-covariances come from FFT
cross-correlations. For the clip group
mean, with $\bar x^s_n = \frac{1}{T}\sum_{t=1}^{T} x^s_t$ the clip mean of the inputs,

$$A_{\mathrm{clipmean}} = \frac{1}{N} \sum_n \bar x^s_n (\bar\mu_n - \bar\mu)^\top, \qquad L_{s\mathrm{clipmean}} = 1 - \frac{\operatorname{tr}\big[(W_s^\top \Sigma_{s,\mathrm{frame}} W_s)^{-1} W_s^\top A_{\mathrm{clipmean}} A_{\mathrm{clipmean}}^\top W_s\big]}{V_{\mathrm{clipmean}}},$$

with the frame target's $\Sigma_{s,\mathrm{frame}}$, since its source frames are also every frame of the clip. Each
term is an exact least-squares problem over its own (source, target) pairs, so each fraction kept is at most 1. The
same normalization has to be in $\Sigma$, $A$ and $V$: the variance kept scales with it, and it is compared with $V$.
"Kept" in the logs, summaries and tables ("reconstruction kept") is a term's fraction kept: its components' fractions of
their own variance kept, weighted by $\omega_s$ and $\omega_f$. With the best heads, label $j$'s term is $1 - R^2_j$,
where, with $\Sigma_j$, $c_j$ and $\gamma_j$ as in [Loss](#loss),

$$R^2_j = c_j^\top W_j \big(W_j^\top (\Sigma_j + \gamma_j I) W_j\big)^{-1} W_j^\top c_j,$$

so the label terms of $L$ add up to $\frac{\lambda}{3}\sum_j (1 - R^2_j)$. $R^2_j$ is the "R^2" of the tables: it counts the
penalty, so it is slightly below the plain in-sample $R^2$. At $\lambda = 0$ the $R^2_j$ are only measured, not optimized.

## Code

The code is in `$REPO_DIR/evaluation/scripts/mabe22/`, except the job runners (`evaluation/utils/job_runners.py`) and
the test (`tests/mabe22/test_group_embedding.py`). Run the scripts from `$REPO_DIR` as modules, for example
`python -m evaluation.scripts.mabe22.coordinate_search`. Commands are in [How to run](#how-to-run), the config files in
[Config files](#config-files), and the math in [Method](#method).

### Files

**1. Make the hidden states** (once per model and layer)
- `evaluation/cache_hidden.py` (with its command line `evaluation/scripts/run_cache_hidden.py`) runs the forecasting
  model over data files and saves the hidden state of every tracked (fly, frame) at the layers asked for, with the
  option `--include_short_context` to include hidden states for frames at the start of clips. 

**2. Fit an embedding and score it**
- `group_embedding.py` has two subcommands:
  - `fit` fits projection matrices for a grid of parameter settings. Given one layer's hidden states and lists 
    of values for each parameter, it precomputes statistics of each required input filter bank once, then fits the linear projections ([Loss](#loss): $W_s$, $W_f$) for each combination of parameter values in the grid, and saves each setting's linear projections in its own directory. It also scores each setting on Test 1.
  - `score` scores embeddings on linear probes trained on SubmissionTrain and reports each task's F1 scores on
    Test 1 or Test 2 ([Scores](#scores)). Its input is either a fitted mapping (`--mapping MAPPING_DIR`: the
    embedding is computed from its saved linear projections, `maps.npz`), or a pre-computed embedding, in the
    challenge's submission format (`--embedding FILE`). `--save_embedding FILE` also saves a mapping's embedding in
    that format, and `--embed_only` saves it without scoring.

  Common functions are imported from here by other scripts.

**3. Search over settings**
- `coordinate_search.py` performs a coordinate descent search: it decides which settings to fit, starts their fits, reads their scores and writes `search_log.md` ([Coordinate search code](#coordinate-search-code)).
- `evaluation/utils/job_runners.py` starts jobs and reports which are still running, either on the cluster (LSF) or
  as processes on this machine's GPUs ([Running jobs](#running-jobs)). `coordinate_search.py` uses it.
- `configs/`: the dataset, run and search config files ([Config files](#config-files)).

**4. Look at the results**
- `analysis.py` makes tables from saved evaluations:
  - `settings EVAL_DIR ...`: one table per score, with a row per evaluated setting and its parameters and category
    scores as columns; `--compact` makes one table with only the Avg. F1 of the main scores. A `layer` column is
    added when the evaluations' layers differ;
  - `per_task EVAL_DIR ... --config RUN_FILE`: every task's score for a few settings, grouped by the dataset's
    categories.

**5. Test**
- `tests/mabe22/test_group_embedding.py` checks the statistics and the loss against brute-force least squares on
  small synthetic data (CPU, about 30 s).

### From hidden states to scores

What happens, in order, starting from the files of step 0. Step 1 is `evaluation/cache_hidden.py`. Steps 2-8 are in
`group_embedding.py`: its `fit` subcommand runs steps 2-7 and then step 8 on Test 1; its `score` subcommand runs
step 8, after steps 2, 3 and 7 for a fitted mapping (`--mapping`).

- `run_fit` (the `fit` subcommand) runs the steps bellow for a grid of settings:
  - `check_saved_stats` stops it before anything is computed if FIT_DIR holds statistics that `saved_stats_problem`
    refuses: of another layer, format version (`STATS_FORMAT_VERSION`), bank, `window_half` or
    `clip_series_step`;
  - it loads the hidden states (step 2), and, for each filter bank, gets the statistics (`bank_statistics`, step 4)
    and drops the directions in which the inputs almost do not vary (`drop_nonvarying_directions`, step 5);
  - for each setting of the grid (`parse_weighting` reads each `--weightings` value), `fit_and_evaluate_setting`
    optimizes its projections (step 5), saves them (step 6), computes its embedding of SubmissionTrain, Test 1 and
    Test 2 (step 7), and scores the embedding on Test 1 (step 8).
- `run_score` (the `score` subcommand) gets an embedding, either from a mapping (`mapping_embedding`: steps 2, 3
  and 7) or from a saved embedding file (`file_embedding`), saves a mapping's
  embedding when asked (`save_submission`), and scores it (step 8, through `score_runs`). `pending_runs` lists the
  evaluations to make: one with the evaluator's seeds, or one per `--seed_sets` triple. An evaluation of a seed
  triple that already exists is kept. When the evaluation with the evaluator's seeds already exists, `score_runs`
  renames its directory (`--keep_as`) and prints the largest difference of the new alpha = 1 scores from it
  (`largest_alpha1_difference`).

**0. Inputs**:
- the forecasting model: its weights (`$MODEL_WEIGHTS_DIR/flymabe22_alldata_small_20261116T123531_epoch500.pth`) and its config
  (`$MODEL_CONFIG_DIR/config_fly_llm_predvel_optimalbinning_mabe22_small_all.json`);
- the MABe22 fly data, in `$DATA_DIR/`:
  - the trajectories of the four data files in the model's input format: `testtrain.npz` (SubmissionTrain), `test1.npz`, `test2.npz`, `usertrain.npz`;
  - the challenge's labels: `fly_groups_test_labels.npy` (the 50 tasks, for SubmissionTrain, Test 1 and Test 2) and `fly_group_train.npy` (UserTrain's 3 released labels);
  - the challenge's evaluator files: `flies_split.json` (which sequences belong to which set) and `fly_tasks.json` (the tasks and evaluator seeds).

**1. Compute the hidden states**. Run `evaluation/cache_hidden.py` with `--include_short_context`; [How to run](#how-to-run). This is done once for all the layers wanted; every fit and score reads the saved states. For each data file (`testtrain` = SubmissionTrain, `test1`, `test2`, `usertrain`), the forecasting model runs over every tracked fly and frame, and each requested layer's output for that fly at that frame is saved. 
The hidden states for each data file are saved in their own directory, `$RESULTS_DIR/hidden_states/<data file name>/` (for example `$RESULTS_DIR/hidden_states/test1/`): `rows.npz` (the fly slot and frame of each row) and one `layer_XX.npy` (rows x `d_hidden`, float32) per layer.

**2. Load the hidden states and fill in missing data gaps**, in `group_embedding.py`:
- `read_cache` reads one data file's cache of one layer (`rows.npz` and `layer_XX.npy`), as float32.
- `format_cache` places the cached states in an array of `(frames, n_agents, d_hidden)` float32, where `n_agents` is the number of agent slots (11 for flies) and `d_hidden` the hidden-state size (256 for this model). The frames are in the data file's order, the clips one after another, so `frames = n_clips * clip_length` (`clip_length = 4,500` for flies). It also records which `(frame, slot)` has a cached state (`cached`), and stops with an error if a cached state is not a finite number.
- `load_hidden_states` loads the given data files: SubmissionTrain, Test 1 and Test 2 for every run, and UserTrain only when the statistics (step 4) are computed. It returns one dict per data file and keeps the result of its last call in memory, read-only (about 27 GB for SubmissionTrain, Test 1 and Test 2 of the flies), so that all the settings of one run use one load.
- `load_data_file_hidden_states` loads one data file (`read_cache`, `format_cache`) and fills it (`fill_hidden_states`). It returns the data file as a dict: `hidden`, the filled states; `animal_in_clip`, whether each slot has an animal in the frame's clip; `cached`, whether each entry is a cached state rather than a filled one; and `sequence_ids`, the challenge's id of each clip.
- `fill_hidden_states` fills the `(frame, slot)` entries without a cached state, with the state of the nearest frame of the same slot and clip that has one, which it finds with `nearest_cached_frames` (ties go to the earlier frame). A slot with no cached state anywhere in the clip has no fly in that clip (`animal_in_clip` is False there): it is left out of the group mean, and its deviation (and its block of the embedding) is zero.

**3. Compute embedding inputs**, in `group_embedding.py`:
- `group_mean_and_deviations` computes, at each of the frames it is given (one clip's, from `clip_group_mean_and_deviations` or `overall_group_mean`), the group mean (the mean hidden state of the agents present) and each agent's deviation from it, zero for absent agents.
- `overall_group_mean` computes the overall mean of the group mean: the mean, over every frame with a fly present (every frame, in this data) of every clip of a set of data files, of the group mean (`group_mean_and_deviations`). The mapping uses the one over SubmissionTrain, Test 1 and Test 2, and saves it (`population_mean` in `maps.npz`); UserTrain's statistics (step 4) use UserTrain's own.
- `clip_group_mean_and_deviations` makes one clip's input sequences with `group_mean_and_deviations`:
  - the population series: the group mean at each frame, minus the overall group mean;
  - one deviation series per agent present: its deviation from the group mean.
- `bank_inputs` produces a bank's filters from its name, which `parse_bank_name` reads as `win<W>[_seqbumps<R>][_clipmean]` (here `win1`, `win15`, `win1_seqbumps150`, each with or without `_clipmean`; [Config files](#config-files)). `filter_bank` lists each fixed filter as offsets and weights: its output at frame t is the weighted sum of the series at frames t + offset. `bank_kernel` arranges the filters as one array, and the `_clipmean` suffix adds the clip-mean filter, whose output at every frame is the series' mean over the clip.
- `filtered_inputs` passes a batch of clips' input sequences through the filters, with zeros beyond each clip's ends, and appends the clip mean if the bank has it. The result is the embedding's inputs: B × d_hidden numbers per frame of each series, for B filters (4,096 total dimensions for win15_clipmean, with B = 16 and d_hidden = 256).

**4. Compute statistics used for optimization**, in `group_embedding.py`:
- `reconstruction_moments` computes, for each of the 7 unsupervised reconstruction terms of the [loss](#loss) three second-order moments. [Optimization](#optimization) shows that the loss depends on the data only through these.

  **The 7 reconstruction terms of the [loss](#loss)**: $L_{s\mathrm{frame}}$, $L_{s\mathrm{lag}}$, $L_{s\mathrm{series}}$ and $L_{s\mathrm{clipmean}}$ for the group mean, and $L_{f\mathrm{frame}}$, $L_{f\mathrm{lag}}$ and $L_{f\mathrm{series}}$ for the flies' deviations. Each averages, over its frames and clips (or clip-fly pairs), the squared error of a linear decoder that recovers a *target* from the embedding (each term's target is written out in [Loss](#loss)), which is a linear projection of a *filtered input component*. The embedding has two component types, each a linear projection of the filtered input $x_t$ (`filtered_inputs`, step 3):
  - The group-mean dims are a linear projection of $x^s_t$, the filtered group mean minus the overall group mean.
  - Each agent $i$'s deviation dims are a linear projection of $x^f_{t,i}$, the filtered deviation of agent $i$ from the group mean, with the same projection for every agent.
  
  Let $\mathrm{target}$ be the target for a particular term and $\mathrm{input}$ the input for that term. The second moments computed are:
  - $\Sigma$: the average of $\mathrm{input} \, \mathrm{input}^\top$, how the inputs vary together;
  - $A$: the average of $\mathrm{input} \, \mathrm{target}^\top$, how the inputs vary with the target;
  - $V$: the average of $\lVert \mathrm{target} \rVert^2$, the target's variance. 

  The average is taken over all summands in the reconstruction term, for one $\tau$ at a time in the lag and series
  terms. For example, for the group mean lagged by $\tau$:
  $$A_\tau = \frac{1}{N \, T_{\mathrm{interior}}} \sum_{n=1}^{N} \sum_{t=151}^{4350} x^s_{n,t} \, \big(\mu_{n,t+\tau} - \bar\mu\big)^\top$$
  where:
  - $n$ runs over the $N$ clips;
  - $t$ runs over the term's frames: those at least 150 frames from the clip's ends;
  - $x^s_{n,t}$ is the filtered group-mean input of clip $n$ at frame $t$: a column of D = B × 256 numbers (4,096 for win15_clipmean)
  - $\mu_{n,t+\tau} - \bar\mu$ is the target: the group mean of clip $n$, $\tau$ frames later, minus the overall group mean. It's a column of 256 numbers.
  
  So $A_\tau$ is D × 256. Its entry $(j, k)$ is the average, over clips and frames, of input feature $j$ at frame $t$ times hidden dimension $k$ of the group mean at frame $t + \tau$. It measures how input feature $j$ now goes with hidden dim $k$ $\tau$ frames later.

  From the $A$'s it forms one more matrix:
  - $M$: the sum, over a term's lags or offsets, of $A A^\top$. The same-frame terms ($L_{\cdot\mathrm{frame}}$) and
    the clip-average term ($L_{s\mathrm{clipmean}}$) have one $A$, so $M = A A^\top$. With the best decoder, the loss
    needs $A$ only through $M$, so for every term except the distant-frames ones ($L_{\cdot\mathrm{series}}$), only $M$
    is stored.

  The distant-frames terms' offsets each have their own frames, so their $\Sigma$ and $V$ are stored in pieces, as
  sums over frames (averaged over the series: clips, or clip-fly pairs) instead of averages:
  - $G_b$ (`G_series`): the sum of $\mathrm{input}\,\mathrm{input}^\top$ over the frames of the clip's 100-frame block
    $b$. An offset's $\Sigma$ is the sum of the $G_b$ of the blocks its frames cover.
  - $E_\tau$ (`E_series`): the sum of $\lVert \mathrm{target} \rVert^2$ over offset $\tau$'s frames, which gives its
    $V$. `E_total` is the same sum over every frame of the clip, used by the zero-padded version of these terms.

  The nearby-frames term ($L_{\cdot\mathrm{lag}}$) has one $A_\tau$ per lag, 301 in all ($\tau$ = −150, ..., 150). The code computes all of them at once by FFT cross-correlation, then stores only $M = \sum_\tau A_\tau A_\tau^\top$.

  `reconstruction_moments` goes through the series 16 at a time (`batch_size`, default `STATS_BATCH`), since all of
  them would not fit in GPU memory at once: it keeps a running total of each sum the moments need (`new_series_sums`  creates them), adds each batch's contribution (`add_series_batch`; the lagged cross-moments by FFT cross-correlation, `add_lagged_cross_moments`), and at the end divides the totals into the statistics
  (`component_moments`, with `chunked_outer_product_sum` forming the M's).

- `label_moments` computes, for each public label, the statistics needed for the supervised term of the [loss](#loss). These are, for each label $j$ (control, stimulus, agg), the weighted covariance $\Sigma_j$ of the window inputs and their weighted covariance $c_j$ with the label, both around the weighted mean $\bar x_j$ ([Loss](#loss)), in `stats['task'][<label>]['S']` and
  `stats['task'][<label>]['c']`.

- `compute_stats` gets every statistic of one filter bank from two sources of data:
  - SubmissionTrain, Test 1 and Test 2, the unsupervised data the embedding is scored on: `reconstruction_moments`
    gives the statistics of the reconstruction terms (`stats['eval']`), used for the non-degenerate subspaces and the exact loss (step 5);
  - UserTrain, the only data with public labels: `label_moments` gives the statistics of the supervised label terms
    (`stats['task']`). `reconstruction_moments` also runs on UserTrain (`stats['user']`), for the fit's closed-form start
    (step 5) and to center UserTrain's inputs for `label_moments`.

  The statistics form one nested dict, `stats`. `stats['eval']` holds SubmissionTrain/Test's reconstruction
  statistics and `stats['user']` UserTrain's: the group-mean terms' in `stats[<data>]['population'][<key>]`, the
  per-fly terms' in `stats[<data>]['deviation'][<key>]`, with `<key>` as in the table below. `stats['version']`
  holds `STATS_FORMAT_VERSION`, so that saved statistics can be checked against the code, and
  `stats[<data>]['population_mean']` is the data's overall group mean: SubmissionTrain/Test's is saved with the
  mapping (step 6), and UserTrain's centers its inputs for `label_moments`.

  | terms | $\Sigma$ | $A$ | $V$ |
  |---|---|---|---|
  | same frame ($L_{s\mathrm{frame}}$, $L_{f\mathrm{frame}}$) | `sigma` | as $M = A A^\top$: `M_frame` | `T_frame` |
  | nearby frames ($L_{s\mathrm{lag}}$, $L_{f\mathrm{lag}}$) | `sigma_window`, the same for every $\tau$ | as $M = \sum_\tau A_\tau A_\tau^\top$: `M_window` | as $\sum_\tau V_\tau$: `T_window` |
  | distant frames ($L_{s\mathrm{series}}$, $L_{f\mathrm{series}}$) | one $G_b$ per 100-frame block: `G_series` | one per $\tau$: `A_series` | one $E_\tau$ per $\tau$: `E_series` |
  | clip average ($L_{s\mathrm{clipmean}}$) | the same-frame terms' `sigma` | as $M = A A^\top$: `M_clip_mean` | `T_clip_mean` |

  - The nearby-frames terms need only those sums: each divides its summed variance recovered by its summed variance.
  - `G_series`, `A_series` and `E_series` are sums over each clip's (or agent's) frames instead of averages, which
    leaves every fraction recovered unchanged.
  - The closed-form start uses, for the distant-frames terms, `sigma` and `M_clip_series` (the average over $\tau$ of
    $A_\tau A_\tau^\top / V_\tau$, so `T_clip_series` is stored as 1) instead of `G_series`, `A_series` and
    `E_series`. The zero-padded version of the distant-frames terms uses `M_clip_series_zero_padded` instead of
    `M_clip_series`, and `E_total` instead of `E_series`.
  - For UserTrain (`stats['user']`), whose averages only the closed-form start uses, `G_series`, `A_series`, `E_series`
    and `E_total` are left out.

- `bank_statistics` calls `compute_stats` then stores them in FIT_DIR as `stats_<bank>.npz`, one array per statistic, under its path in the dictionary joined by '/' (`flatten_stats`, e.g. `eval/population/sigma`; `unflatten_stats` rebuilds the nested dictionary when the file is read), and `stats_<bank>.json` (bank and its filters' definition, statistics format version, clip length, `window_half`, `clip_series_step` and the long-range offsets, numbers of series and labeled frames, released label names, layer, hidden-states directory), each written to a temporary file and then renamed, so that a half-written file is never read. Computing them takes about 18 minutes for win15_clipmean on an A100. Later runs with the same FIT_DIR read them instead; `check_saved_stats` stops `fit` before anything is computed if `saved_stats_problem` refuses them.
- `data_file_clips` lists the clips of each data file for `reconstruction_moments` and `overall_group_mean`: all of them, or a given subset.
- `released_labels` reads the labels released for UserTrain (`RELEASE`), in UserTrain's frame order: 0/1, NaN where
  unlabeled.

**5. Optimize one setting's projections**, in `group_embedding.py`. Optimize the embedding for each setting. It does a little preprocessing, then initializes with an exact solution to a related problem, then refines ([Optimization](#optimization)).
- `drop_nonvarying_directions`: Preprocessing of the data, once per filter bank. For each of the two input data components (group mean, deviation), it keeps only its non-degenerate subspace: the eigenvectors of the component's `stats['eval'][<component>]['sigma']` whose eigenvalues are above `INPUT_FLOOR` ($10^{-6}$) times the largest. This makes inverse operations that are part of the optimization well-conditioned. It then rewrites every statistic in `stats` in the coordinates of these kept directions.
- `fit_setting` fits projection matrices for one setting (one combination of hyperparameter values), based on statistics from `drop_nonvarying_directions`. It does this in three stages ([Optimization](#optimization)): 
  - A closed-form start (`closed_form`);
  - Refinement on the exact loss (`exact_problem`, `refine`);
  - Rotation so that projection is orthonormal and dimensions are ordered from maximal to minimal variance (`principal_axes`). 

  If the refined projections give a fraction kept or an $R^2$ above 1 (a numerical failure) and the start does not,
  it uses the start; otherwise it uses the refined projections.

  It returns:
    - The three arrays needed to embed a frame: the overall group mean $\bar\mu$ (d_hidden numbers), and the projection matrices $W_s$ (D × S) and $W_f$ (D × m), each with one weight per filtered-input number, which step 6 saves in `maps.npz`.
    - For both the closed-form start and for the refined fit, the loss, each reconstruction target's fraction kept (its two components' fractions, weighted by the group weight) and each label's $R^2$, with whether they are valid; which of the two it used; the loss after each L-BFGS round; and the number of input directions kept for each component, which step 6 saves in `summary.json`.
- `closed_form` computes the starting projection from UserTrain's statistics, in two separate calls: one for the
  group-mean projection $W_s$ and one for the deviation projection $W_f$ ([Optimization](#optimization), step 3).
  It approximates the loss by measuring every term, the label terms included, with one input second-moment matrix,
  UserTrain's same-frame $\Sigma$. That turns the minimization into one eigenproblem, and the start's projection
  vectors come from its top eigenvectors.
- `component_scales` and `component_weight` give each component's weight in each reconstruction term, in which each component
  counts as the fraction of its own target variance kept:
  - in the same-frame, nearby-frames and distant-frames terms, which have both components: the group weight $\omega_s$ for the group mean and $1 - \omega_s$ for the deviations;
  - in the clip-average term, which has only the group mean: 1.
- `exact_problem` builds the function that `refine` minimizes: the [loss](#loss) on SubmissionTrain, Test 1 and
  Test 2 as a function of the projections alone, with every decoder at its least-squares optimum and every label head at its ridge optimum (`--label_ridge`), so that it depends on the data only through the statistics of step 4. Unlike the closed-form start, it measures each term with its own statistics. It returns two functions of the
  projections: the loss (differentiable, for L-BFGS), and each reconstruction target's fraction kept (the fraction
  of its variance the best decoder recovers) with each label's $R^2$.
  `series_block_ranges` gives the 100-frame blocks that each distant-frames offset's frames cover, to sum their $G_b$ into the offset's $\Sigma$.
- `refine` minimizes that loss with L-BFGS, in `--rounds` rounds of up to `--max_iter` iterations each. Between
  rounds it re-orthonormalizes the projection vectors, which changes nothing in the loss: the loss depends only on
  the subspace they span. It stops early when a round lowers the loss by less than `TOLERANCE` ($10^{-12}$).
- `principal_axes` rotates each component's projection vectors, within the subspace they span, to the principal axes of the projected SubmissionTrain/Test inputs, so that the embedding's dims are ordered by variance. `fit_setting` then multiplies them by the component's kept directions (`drop_nonvarying_directions`), which expresses them in the full inputs. This is exact, since the projection vectors lie in the non-degenerate subspace.

**6. Save each fitted mapping**, in `group_embedding.py`:
- `fit_and_evaluate_setting` saves the fitted mapping into the setting's directory, `FIT_DIR/<setting name>/`:
  `maps.npz` and `summary.json` (below), each written to a temporary file and then renamed, so that a half-written
  file is never read.
- `setting_name` builds the name of the setting's directory, `FIT_DIR/<setting name>/`, from its parameters
  ([Parameters and names](#parameters-and-names); a fit with the zero-padded version of the distant-frames terms
  also gets `_zeropadded`). The coordinate search finds a setting's directory with the same function.
  `evaluation_dir_name` builds the name of an evaluation's directory inside it (`eval_test1` for Test 1). The
  setting's directory holds:
  - `maps.npz`, the mapping's linear projections, which are everything needed to embed any frame:
    `population_mean`, the overall group mean (d_hidden); `population_directions`, the group-mean projection $W_s$
    (inputs × $S$); and `deviation_directions`, the per-agent projection $W_f$ (inputs × $m$);
  - `summary.json`: the hidden-states directory and layer, bank, layout (`shared_dims`, `dims_per_animal`,
    `n_slots`), lambda, reconstruction weights, group weight, and, for the start and for the refinement, the loss,
    each term's fraction kept, each label's $R^2$, and which of the two was used;
  - `eval_test1/`: its scores on Test 1 (step 8).

**7. Embed the input data**, in `group_embedding.py`:
- `embed` computes the embedding of every frame of each data file, the dataset's `embedding_dims` numbers per frame (256 for flies), a
  batch of `CLIP_BATCH` clips at a time:
  - the first $S$ dims: the group mean's filtered input times the group-mean projection $W_s$;
  - then `n_blocks` (the dataset's `n_slots` - 1) blocks of $m$ dims, one per agent slot (slots 0-9 of the 11 fly slots): the slot's filtered
    deviation input times the per-agent projection $W_f$, and 0 for a slot without an agent in the clip.

  The last slot gets no block: it would equal minus the sum of the others, since the deviations sum to zero over
  the agents present. `embed` stops with an error unless the data has the dataset's `n_slots` slots. With $m = 0$ (mice) the embedding is the $S$ group-mean dims alone.
- `project_and_filter` computes a filtered input times a projection without forming the filtered input: it projects
  the series onto each filter's block of the projection first, and then filters the projected series. The result is
  the same, with less computation.
- `challenge_frames` reads the challenge's frame axis from the labels file: where each clip's frames are in a
  submission. `assemble` places each data file's embedding on it, in one array of (frames, `embedding_dims`), and stops with an error, naming them, if any of the challenge's clips has no embedding.
- `mapping_embedding` does steps 2, 3 and 7 for a saved mapping, for `score --mapping`: it reads the bank, layer
  and hidden-states directory from the mapping's `summary.json` and the projections from its `maps.npz` (`score
  --hidden_states` reads the hidden states from another directory).

**8. Score the embedding**, in `group_embedding.py` (the scores are defined in [Scores](#scores)):
- `evaluate` scores an embedding with the challenge's protocol and the other protocols of [Scores](#scores). For each evaluator seed, it holds out 10% of SubmissionTrain's clips (`train_test_split`, as the evaluator does), trains every task's linear probe on the embedding at the other 90%'s labeled frames, and predicts the frames of the test sets it is given. It runs in stages:
  - `check_frame_map` checks that the embedding's frames are where the labels file has them;
  - `evaluation_tasks` lists the tasks (`unique_names` numbers repeated task names, `control#2`), and
    `predicted_frames` finds the test sets' frames (`frame_index` finds the frames of given clips);
  - for each seed, `fit_standard_probes` fits every task's probes, and `fit_augmented_probes` the per-agent tasks'
    probes trained on frames with the agents rearranged (below); `probe_result` measures one seed's probes of a task
    on the held-out frames, and `add_seed_results` adds them to the results over seeds;
  - `tuned_alphas` chooses each task's tuned alpha, and `score_versions` scores every score version
    (`score_combined_predictions`);
  - `write_evaluation` writes `per_task.csv` (`per_task_csv`) and `summary.json`, each through a temporary file.
- `ridge_fit` solves a task's probe for every alpha of the grid at once: the weighted least squares of sklearn's
  RidgeClassifier with balanced class weights (Ridge for a regression task), in float64 with torch on the GPU,
  summing `RIDGE_CHUNK` rows at a time (`row_chunks`). `score --sklearn` uses sklearn itself for the official alpha,
  1. `decide` turns a probe's decision values into predictions.
- `choose_alpha` picks a task's tuned alpha: the grid alpha with the best score on the held-out frames, summed over
  seeds, or alpha 1 when the held-out frames have no labels (or, for a discrete task, no positives). `alpha_label`
  records it in `summary.json`.
- `combine` combines the seeds' predictions of a discrete task: positive if any seed says so, or by majority vote.
  For a regression task it takes their mean.
- `task_score` computes a task's F1 (discrete tasks) or mean squared error (regression tasks). A per-agent task has one
  probe per agent slot: its slot-mean score is the mean of the slots' scores, and its pooled score is computed from
  the slots' counts summed (`counts`: true positives, false positives and false negatives; `score_from_counts`).
- For the augmented per-agent probes, `layout_permute` reads the embedding's layout from the mapping's
  `summary.json` and returns a function (`block_permute`) that moves agents between slots in the embedding.
  `augmented_rows` lists each slot's training rows, with the agents rearranged so that the labeled agent is in that
  slot, and `augmented_features` computes their embeddings when the probe needs them.
- `column_averages` averages the task scores into the category columns and Avg. F1, leaving out the dataset's
  `excluded_from_averages` (`male71G01_femaleBDP` for flies). `print_table` prints them.
- In `summary.json`, `columns` holds the official score's column averages (e.g. `['test1']['Avg. F1']`),
  `columns<suffix>` each other score version's (suffixes in [Scores](#scores)), and `per_task<suffix>` every task's
  score. `column_average` reads one column average of one score version from a summary, and `SCORE_VERSIONS` gives
  the suffixes of the official score and of the two tuned scores the tables compare.

### Coordinate search code

`coordinate_search.py` keeps no state of its own besides files on disk: the fits, `attempts.json` (the jobs started
for each fit and each Test 2 evaluation) and `search_rules.json`. Each run replays every descent from the saved scores, so it can be stopped and rerun at any time.
- `read_search_config` reads the search config, the run config it names and that one's dataset config, makes the
  search's directories absolute, and checks the search's values and starts (`check_search_values`). The search config
  holds each parameter's values, the starting settings, the margin, `max_cycles`, `max_attempts` (a fit or Test 2
  evaluation whose job has been started this many times without a score is left out), `max_fits` and the jobs' time
  limits ([Config files](#config-files)).
- Constants at the top: `PARAMETER_FORMATS` (each parameter's `fit` option and its text in the log), and the keys a
  search config may have. The letters F, W, S, M of the reconstruction weights come from
  `group_embedding.TARGET_LETTERS`.
- `check_search_rules` writes the config's values, starts, margin, `max_cycles` and `max_attempts` (`RULE_KEYS`) to `search_rules.json` on the first run that is not a dry run, and stops any later run whose rules differ, since replaying the descents is only valid with the rules they ran with.
- `search_lock` holds `search.lock` during each pass of a run that is not a dry run, so that two runs (for example a `--watch` loop and a run started by hand) never start jobs at the same time; `take_over_stale_lock` removes a lock whose run is gone.
- `Search`: one run's view of the search's files and its runner.
  - `setting_dir` gives a setting's directory (`layerNN/` plus `group_embedding.setting_name`), and `score` reads its
    official Avg. F1 (`group_embedding.column_average`; None if it is not scored yet, or if its `summary.json` is
    being written).
  - `job_name` names a setting's jobs (`cs_fit_l<layer>_<setting name>`, `cs_test2_l<layer>_<setting name>`), and
    `parse_job_name` reads such a name (the setting part with `group_embedding.parse_setting_name`).
  - `pending` says whether a fit is still to come, and `failed` whether a fit or a Test 2 evaluation has used up its attempts.
  - `start_fit` and `start_test2` start jobs through `start`, which counts their attempts in `attempts.json`
    (`attempts_key`), and logs a job that could not be submitted instead of stopping the run. Every job gets the
    run config (`group_embedding.py --config`) and the setting's values on the command line. Fits respect
    `--max_fits` (`fits_started`).
  - `start_fits` starts the fits that are due (`due`: still to come and not running): for a (layer, input filter bank) without statistics, only one fit
    starts, which computes them, and the others wait for a later run. `link_stats` links statistics listed in the
    search config ("reusable_stats") instead of computing them, after `group_embedding.saved_stats_problem` checks
    that `fit` would accept them (their layer, format version, timescales and bank).
- `variations`: every one-parameter change of a setting, leaving out the parameters with one value (fixed), weightings
  with all four weights 0 (`has_nonzero_reconstruction_weight`), and the group weight where it cannot change the fit
  (`group_embedding.group_weight_matters`). `describe` writes a setting's varied parameters for the log; the log's
  header lists the fixed ones once.
- `descend`: replays one descent cycle by cycle from the saved scores, as in [Coordinate search](#coordinate-search) (each
  cycle's one-parameter changes and their scores: `parameter_moves`): if a
  cycle's fits (or its combined setting) are not all scored, it starts what is due and stops there. Returns the log
  lines, the descent's setting and whether it is done.
- `run_once`: one run: every descent, then, once all have stopped, `evaluate_winner` picks the best end point and
  starts its Test 2 evaluation (`group_embedding.py score --config <run config> --mapping ... --test_sets test2`).
  Writes `search_log.md`.
- `main`: the command line; `--watch MINUTES` repeats `run_once` until the search is done or the cap is reached.

### Running jobs

`evaluation/utils/job_runners.py` starts named jobs, each with one GPU, and lists those still queued or running.
Every runner is a `JobRunner`, the base class that holds what all runners share (the directory the jobs run in, the
directory of their logs, the launcher, and `dry_run`) and declares the two methods each kind of runner defines. A runner
knows nothing about the work:
- `active` returns the names of the jobs still queued or running. It stops with an error if it cannot tell (for
  example when `bjobs` fails), rather than report that nothing is running.
- `submit(name, script, arguments, minutes)` starts a job that runs the launcher with the script and its arguments,
  and raises `SubmissionError` if the job could not be started. In a dry run it prints the job's command instead.

There are two kinds of runner, and `make_runner` builds one from the search config's "runners":
- `LSFRunner` submits each job with `bsub` and lists the jobs with `bjobs`, both through `evaluation/utils/lsf.py`,
  which `evaluation/scripts/evaluate.py` also uses: on this machine if LSF is installed, otherwise over ssh to the
  login node (`login_host`), with a time limit on each command. Successive jobs rotate over the configured queues.
  `active` lists all of the user's LSF jobs, not only the search's.
- `LocalRunner` starts each job as a background process on this machine, at most one per GPU, and keeps each job's
  process id and start time in a state directory, so that a later run of `coordinate_search.py` sees which jobs are
  still running. A dry run reads the state directory but changes nothing in it.

The search's jobs run `group_embedding.py` as a module, from `$REPO_DIR` (each runner's `code_dir`, unless its
settings give another): the LSF runner's launcher is `$PYTHON -m`, and the local runner's is `python -m`. In an LSF
job, `group_embedding.py` limits the math libraries' threads to the job's slots before it imports numpy and torch
(`limit_threads_to_lsf_slots` in `evaluation/utils/lsf.py`), so that jobs sharing a node do not slow each other down.

### Config files

Three kinds of JSON file in `configs/` hold every path and value that is not code. Each may have a `description`
(free text); any other key a script does not know is an error.

- **Dataset config** (`dataset_mabe22_fly.json`, `dataset_mabe22_mouse.json`): information about the challenge
  dataset. A relative file path in it is relative to `data_dir`.
  - `data_dir`: the directory containing the data files `testtrain.npz`, `test1.npz`, `test2.npz` and
    `usertrain.npz`
  - `sequence_id_key`: the data files' key for the clips' sequence ids
  - `n_slots`: maximum number of animals (checked against the data)
  - `clip_length`: length of each sequence, in frames (checked against the data)
  - `embedding_dims`: the challenge's embedding size: 256 for flies, 128 for mice
  - `released_labels_file`: the labels released with UserTrain. Its `vocabulary` names the labels of the loss's
    label term.
  - `released_label_slots`: the released labels that refer to one animal, each with that animal's slot:
    `perframe_aggression`, slot 0, for flies; none for mice
  - `labels_file`: the challenge's labels of every task
  - `splits_file`: the challenge's splits of the clips, including SubmissionTrain, publicTest (Test 1) and
    privateTest (Test 2)
  - `tasks_file`: the evaluator's task list and seeds; null for mice, meaning every task of `labels_file` with the
    seeds 42-44
  - `category_columns`: the tasks in each category column of the score tables
  - `excluded_from_averages`: the tasks left out of the column averages: `male71G01_femaleBDP` for flies, none for
    mice
  - `presence_task`: the per-animal task labeled wherever its slot has an animal, which the augmented probes need:
    `female` for flies; null for mice
  - `per_animal_task_pattern`: the regular expression of the per-animal task names, whose groups are the behavior
    and the slot; null for mice, whose tasks are all for the group
- **Run config** (`run_fly_small_all_epoch500.json`, `run_mouse_neck_epoch200.json`): Information about the 
  forecasting model, hidden states, and embedding hyperparameters. 
  `group_embedding.py` takes it as `--config`; the command line overrides it, and it overrides the built-in
  defaults.
  - `dataset`: the dataset config, relative to the run config's directory
  - `results_dir`: the model's results directory (an absolute path)
  - `hidden_states`: the directory of the model's hidden-state caches, relative to `results_dir` unless absolute
  - any option of `group_embedding.py fit` or `score` other than `config`, `embedding` and `mapping`, by its name:
    - fit options every fit uses:
      - `label_ridge`: the label heads' ridge penalty, relative to the mean eigenvalue of their input covariance
      - `rounds`: the largest number of refinement rounds
      - `max_iter`: the largest number of L-BFGS iterations per refinement round
      - `clip_series_paddings`: the versions of the long-range target to fit (`within_clip`, `zero_padded`)
      - `window_half`: how far the nearby-frames target reaches on each side, in frames: 150 for flies (the
        default), 75 for mice
      - `clip_series_step`: the step between the long-range target's offsets, in frames, which must divide the clip
        length: 100 for flies (the default), 50 for mice
    - the hyperparameters. Each but `layer` is a list, and `fit` fits every combination. The fly run config holds
      the fly search's best setting; the mouse run config holds none, so its fits take them from the command line.
      - `layer`: the model layer of the hidden states
      - `banks`: the input filter banks, named as described at the end of this section
      - `dims_per_animal`: the number of dims in each animal slot's block; the group mean gets the rest of
        `embedding_dims`
      - `weightings`: the reconstruction weights F,W,S,M of the four targets
      - `lambdas`: the weight of the label term in the [loss](#loss)
      - `group_weights`: the group-mean component's weight in the same-frame, nearby-frames and long-range
        targets
- **Search config** (`search_fly_small_all_epoch500.json`, `search_mouse_neck_epoch200.json`): coordinate search hyperparameters. `coordinate_search.py` takes it as `--config`. Its directories are relative to the run config's `results_dir`.
  - `run`: the run config, relative to the search config's directory
  - `search_dir`: the search's directory
  - `reusable_stats` (optional): directories of statistics computed earlier, by layer, which the search links instead
    of recomputing when `fit` would accept them
  - `values`: each parameter's values, in the order layer, bank, F, W, S, M, per animal, lambda, group weight,
    window half, clip series step. A parameter with one value is fixed rather than swept. The window half and the
    clip series step must have one value each, since neither the statistics files' names nor the setting directory
    names include them, so fits with different values would share those files and directories.
  - `starts`: each descent's starting setting
  - `margin`: how much more than the current setting a parameter's best value must score on Test 1 for the
    parameter to move
  - `max_cycles`: the most cycles a descent runs
  - `max_attempts`: the most jobs started for one fit or for the Test 2 evaluation; once that many have been
    started, with none running and no score, it has failed
  - `max_fits`: the cap on the fit jobs the search starts, over all its runs (`--max_fits` overrides it)
  - `job_time_limits_minutes`: the time limit of each kind of job: a fit that computes its statistics, a fit that
    reads them, and the Test 2 evaluation
  - `runners`: each job runner's settings, the keyword arguments of its class in `evaluation/utils/job_runners.py`:
    - `lsf`: `log_dir`, `launcher` (the command that runs a module), `queues`, `slots` and `login_host`
    - `local`: `log_dir`, `launcher`, `gpus` and `state_dir`

    Either may also give `code_dir`, the directory its jobs run in (default: the repository's root).

No config defines the filter banks: a bank's name is its definition, `win<W>[_seqbumps<R>][_clipmean]`
(`group_embedding.parse_bank_name`):
- `win<W>`: `W` single frames centered on the current frame (`W` odd)
- `_seqbumps<R>`: then 6 raised-cosine bumps on each side, reaching `R` frames
- `_clipmean`: then the clip-mean filter

A bank may reach at most `window_half` frames on each side. The fly search's banks are `win1`, `win15` and
`win1_seqbumps150`, and the mouse search's `win1`, `win7`, `win15` and `win1_seqbumps75`, each with and without
`_clipmean`.

## How to run

**Cache the hidden states** (once for a model, for all the layers wanted), from `$REPO_DIR`, with `$PYTHON`:

```
$PYTHON -m evaluation.scripts.run_cache_hidden $MODEL_CONFIG_DIR/config_fly_llm_predvel_optimalbinning_mabe22_small_all.json \
    $MODEL_WEIGHTS_DIR/flymabe22_alldata_small_20261116T123531_epoch500.pth \
    $RESULTS_DIR/hidden_states --layers 3,4,5,6,7,8,9 --data $DATA_DIR/test1.npz \
    --include_short_context --augment_flip off --autocast bf16
```

It writes `$RESULTS_DIR/hidden_states/test1/`; run it for each of `testtrain`, `test1`, `test2` and `usertrain`, one cluster job
each. It uses every GPU the job has, and rerunning the same command resumes an interrupted job. The run config
(`configs/run_fly_small_all_epoch500.json`) names `$RESULTS_DIR/hidden_states` as `hidden_states`.

**Hyperparameter search and embedding optimization**, from `$REPO_DIR`:

```
python -m evaluation.scripts.mabe22.coordinate_search --config evaluation/scripts/mabe22/configs/search_fly_small_all_epoch500.json \
    --runner lsf --watch 15 [--max_fits 400] [--dry_run]
```

Each run replays every descent from the scores saved on disk, starts the fits that are due through the job runner, and rewrites `search_log.md`; with `--watch 15` it repeats every 15 minutes until the search is done. Run again after the search is done, it starts nothing and reports the result. `--runner local` runs the fits as local processes, one per GPU, instead of LSF jobs. `--max_fits` caps the fit jobs started over all runs (default: the search config's `max_fits`, 400). The paths, the search's values and the runners' settings are in the config files ([Config files](#config-files)). A fit that computes the statistics for a (layer, input filter bank) runs first; the other fits of that pair start on a later run.

**Apply the chosen hyperparameters**: fit, score and save the embedding of the search's best setting (layer 6,
`win15_clipmean`, 136 shared + 12 per fly, lambda 0.5, rec 0.4-0.2-0.4-0, group weight 0.5). The run config holds
these hyperparameters, with the fit options the search used. For another forecasting model, copy the run config and
change its `results_dir` and `hidden_states`. Run each command from `$REPO_DIR`, with `$PYTHON`, as one GPU job. The
search ran its jobs with 8 slots on `gpu_a100` or `gpu_h100`, with a time limit of 240 minutes for a fit that also
computes its input statistics and 90 minutes otherwise.

1. Cache the model's hidden states as above; the fit needs only layer 6 (`--layers 6`).
2. Fit the setting into a FIT_DIR:

   ```
   $PYTHON -m evaluation.scripts.mabe22.group_embedding fit \
       --config evaluation/scripts/mabe22/configs/run_fly_small_all_epoch500.json --fit_dir FIT_DIR
   ```

   It writes the input statistics, `FIT_DIR/stats_win15_clipmean.npz` (with its `.json`), and the mapping's directory,
   `FIT_DIR/shared136_perfly12_lambda0.5_win15_clipmean_rec0.4-0.2-0.4-0/` (MAPPING_DIR below), with the projections
   (`maps.npz`), `summary.json` (which also records the dataset config), and the Test 1 scores in `eval_test1/`.
   An option given on the command line overrides the run config's value, e.g. `--layer 7`.
3. Score it on Test 2, into `MAPPING_DIR/eval_test2/`:

   ```
   $PYTHON -m evaluation.scripts.mabe22.group_embedding score --mapping MAPPING_DIR --test_sets test2
   ```

4. Save its embedding of every SubmissionTrain, Test 1 and Test 2 frame, in the challenge's submission format,
   without scoring:

   ```
   $PYTHON -m evaluation.scripts.mabe22.group_embedding score --mapping MAPPING_DIR --save_embedding FILE --embed_only
   ```

The search's own fit of this setting, for this model, is
`$RESULTS_DIR/coordinate_search/layer06/shared136_perfly12_lambda0.5_win15_clipmean_rec0.4-0.2-0.4-0/`. Its
`summary.json` records neither the dataset nor the merged hidden-state directory (it records the two directories
used before the caches were merged into `$RESULTS_DIR/hidden_states`), so `score` needs both on its command line:
`score --config evaluation/scripts/mabe22/configs/run_fly_small_all_epoch500.json --mapping MAPPING_DIR
--hidden_states $RESULTS_DIR/hidden_states ...`. (`score` takes the dataset from the run config, but not its
`hidden_states`: with `--mapping` it uses the directory each mapping's `summary.json` records, unless `--hidden_states`
is given.)

## Results locations

Under `$RESULTS_DIR`:
- `hidden_states/`: the hidden states of layers 3-9, one directory per data file (`testtrain/`, `test1/`, `test2/`,
  `usertrain/`), each with `rows.npz`, `layer_03.npy` ... `layer_09.npy` (float32) and `meta.json`. The states of
  frames with at least 511 earlier frames in their session were computed with bf16 autocast, the others in full
  float32 (`meta.json` lists each layer's sources).

Under `$RESULTS_DIR/coordinate_search/`:
- `layer03/` ... `layer09/`: one directory per fit, named as in [Parameters and names](#parameters-and-names) (setting directory names do not include the layer), each with `maps.npz`, `summary.json` and `eval_test1/`. Fits per layer: 11, 37, 10, 85, 10, 144 and 11 for layers 3 to 9.
- The input statistics, `stats_<inputs>.npz`, in each layer directory: 24 computed by the search, 10 links to the same
  statistics in other result directories (`round4/` for layer 5, `layers/layerNN/` for `win15_clipmean` at the other
  layers), listed in the search config under "reusable_stats".
- The search's best: `layer06/shared136_perfly12_lambda0.5_win15_clipmean_rec0.4-0.2-0.4-0/`, with `eval_test1/` and
  `eval_test2/`.
- `search_log.md`: every cycle of every descent, with each one-parameter change's score; `driver.log`: what each run started; `attempts.json`: the number of attempts per fit (and per Test 2 evaluation); `search_rules.json`: the search's rules, written by the first run of the current `coordinate_search.py` that is not a dry run.

## All results from coordinate search

Every fit of the search, 308 in all, with its official F1 scores on Test 1 (the challenge's evaluator seeds 42-44),
by category and averaged over the tasks (Avg. F1), sorted by Avg. F1. The columns are those of
[Parameters and names](#parameters-and-names). The table is made, from `$REPO_DIR`, by

```
python -m evaluation.scripts.mabe22.analysis settings $RESULTS_DIR/coordinate_search/layer*/*/eval_test1 --versions ''
```

official (alpha 1, any seed), slot mean (test1)
| shared | per animal | lambda | layer | inputs | rec F-W-S-M | group weight | Fly type | Stim. control | Stim. aggr. | Line category | Male/female | Manual | Avg. F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0.4-0.2-0.4-0 | 0.75 | 0.657 | 0.512 | 0.567 | 0.725 | 0.896 | 0.264 | 0.566 |
| 136 | 12 | 0.75 | 6 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.656 | 0.508 | 0.567 | 0.725 | 0.897 | 0.258 | 0.565 |
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.657 | 0.509 | 0.567 | 0.726 | 0.897 | 0.253 | 0.565 |
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0.4-0.2-0.4-0 | 0.25 | 0.657 | 0.510 | 0.566 | 0.725 | 0.897 | 0.248 | 0.564 |
| 136 | 12 | 0.25 | 6 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.659 | 0.512 | 0.563 | 0.723 | 0.897 | 0.245 | 0.563 |
| 136 | 12 | 0.9 | 6 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.652 | 0.516 | 0.559 | 0.723 | 0.896 | 0.254 | 0.562 |
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.660 | 0.510 | 0.558 | 0.722 | 0.899 | 0.250 | 0.562 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.648 | 0.532 | 0.550 | 0.724 | 0.897 | 0.245 | 0.561 |
| 136 | 12 | 0.5 | 7 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.655 | 0.499 | 0.578 | 0.702 | 0.907 | 0.242 | 0.561 |
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0.25-0.5-0.25-0 | 0.5 | 0.661 | 0.505 | 0.552 | 0.724 | 0.900 | 0.260 | 0.560 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.25-0.25-0.5-0 | 0.5 | 0.658 | 0.519 | 0.564 | 0.700 | 0.907 | 0.220 | 0.558 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.5-0-0.5-0 | 0.5 | 0.644 | 0.491 | 0.571 | 0.730 | 0.888 | 0.235 | 0.558 |
| 136 | 12 | 0 | 6 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.657 | 0.491 | 0.558 | 0.716 | 0.895 | 0.253 | 0.557 |
| 136 | 12 | 0.25 | 6 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.649 | 0.542 | 0.543 | 0.721 | 0.898 | 0.208 | 0.556 |
| 136 | 12 | 0.75 | 6 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.650 | 0.535 | 0.541 | 0.727 | 0.898 | 0.214 | 0.556 |
| 136 | 12 | 0 | 6 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.654 | 0.538 | 0.546 | 0.720 | 0.896 | 0.196 | 0.556 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.75 | 0.648 | 0.535 | 0.542 | 0.721 | 0.898 | 0.213 | 0.555 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.648 | 0.531 | 0.540 | 0.723 | 0.898 | 0.217 | 0.554 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.25 | 0.649 | 0.535 | 0.539 | 0.725 | 0.898 | 0.208 | 0.554 |
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0.5-0-0.5-0 | 0.5 | 0.656 | 0.470 | 0.562 | 0.730 | 0.887 | 0.236 | 0.553 |
| 136 | 12 | 0.5 | 7 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.650 | 0.509 | 0.552 | 0.719 | 0.903 | 0.214 | 0.553 |
| 136 | 12 | 0.9 | 6 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.647 | 0.530 | 0.537 | 0.722 | 0.897 | 0.209 | 0.551 |
| 136 | 12 | 0.5 | 5 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.652 | 0.493 | 0.551 | 0.722 | 0.892 | 0.227 | 0.551 |
| 176 | 8 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.652 | 0.476 | 0.542 | 0.724 | 0.886 | 0.260 | 0.549 |
| 56 | 20 | 0.25 | 8 | win15 | 0-0.25-0.5-0.25 | 0.5 | 0.599 | 0.520 | 0.559 | 0.686 | 0.992 | 0.254 | 0.549 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.25-0.5-0.25-0 | 0.5 | 0.648 | 0.515 | 0.533 | 0.731 | 0.896 | 0.212 | 0.549 |
| 56 | 20 | 0.25 | 8 | win15 | 0-0.5-0-0.5 | 0.5 | 0.596 | 0.528 | 0.560 | 0.688 | 0.973 | 0.240 | 0.548 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.2-0.4-0.4-0 | 0.5 | 0.649 | 0.513 | 0.530 | 0.711 | 0.917 | 0.232 | 0.548 |
| 56 | 20 | 0 | 8 | win15 | 0-0.4-0.2-0.4 | 0.5 | 0.598 | 0.523 | 0.561 | 0.690 | 0.990 | 0.235 | 0.548 |
| 56 | 20 | 0.25 | 8 | win15 | 0-0.4-0.2-0.4 | 0.5 | 0.598 | 0.525 | 0.563 | 0.687 | 0.990 | 0.229 | 0.548 |
| 136 | 12 | 0.5 | 4 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.659 | 0.469 | 0.549 | 0.727 | 0.892 | 0.224 | 0.548 |
| 56 | 20 | 0 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.600 | 0.525 | 0.559 | 0.691 | 0.991 | 0.228 | 0.548 |
| 56 | 20 | 0.25 | 8 | win15 | 0-0.2-0.4-0.4 | 0.5 | 0.601 | 0.516 | 0.559 | 0.688 | 0.992 | 0.246 | 0.548 |
| 56 | 20 | 0 | 8 | win15 | 0-0.5-0-0.5 | 0.5 | 0.599 | 0.525 | 0.558 | 0.693 | 0.974 | 0.230 | 0.547 |
| 56 | 20 | 0 | 8 | win15 | 0-0.333-0.333-0.333 | 0.25 | 0.601 | 0.526 | 0.557 | 0.691 | 0.991 | 0.225 | 0.547 |
| 96 | 16 | 0.5 | 6 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.627 | 0.488 | 0.558 | 0.719 | 0.906 | 0.223 | 0.547 |
| 56 | 20 | 0.25 | 8 | win15 | 0-0.4-0.4-0.2 | 0.5 | 0.596 | 0.524 | 0.558 | 0.683 | 0.991 | 0.240 | 0.547 |
| 56 | 20 | 0 | 8 | win15 | 0-0.5-0.25-0.25 | 0.5 | 0.594 | 0.528 | 0.556 | 0.686 | 0.990 | 0.240 | 0.547 |
| 56 | 20 | 0.25 | 8 | win15 | 0-0.333-0.333-0.333 | 0.75 | 0.598 | 0.524 | 0.560 | 0.684 | 0.991 | 0.230 | 0.547 |
| 56 | 20 | 0.25 | 8 | win15 | 0-0.5-0.25-0.25 | 0.5 | 0.596 | 0.529 | 0.559 | 0.682 | 0.990 | 0.230 | 0.547 |
| 56 | 20 | 0 | 8 | win15 | 0-0.25-0.25-0.5 | 0.5 | 0.600 | 0.526 | 0.556 | 0.690 | 0.991 | 0.225 | 0.547 |
| 56 | 20 | 0.25 | 8 | win15 | 0-0.25-0.25-0.5 | 0.5 | 0.600 | 0.521 | 0.559 | 0.687 | 0.991 | 0.230 | 0.547 |
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0.5-0.25-0.25-0 | 0.5 | 0.639 | 0.480 | 0.535 | 0.742 | 0.881 | 0.249 | 0.546 |
| 56 | 20 | 0.25 | 8 | win15 | 0-0.333-0.333-0.333 | 0.25 | 0.600 | 0.521 | 0.559 | 0.687 | 0.991 | 0.229 | 0.546 |
| 56 | 20 | 0.25 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.598 | 0.521 | 0.560 | 0.685 | 0.991 | 0.232 | 0.546 |
| 56 | 20 | 0.5 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.598 | 0.522 | 0.560 | 0.686 | 0.991 | 0.225 | 0.546 |
| 56 | 20 | 0 | 8 | win15 | 0-0.4-0.4-0.2 | 0.5 | 0.594 | 0.525 | 0.556 | 0.685 | 0.991 | 0.237 | 0.546 |
| 56 | 20 | 0 | 8 | win15 | 0-0.333-0.333-0.333 | 0.75 | 0.595 | 0.526 | 0.555 | 0.686 | 0.991 | 0.235 | 0.546 |
| 136 | 12 | 0.5 | 5 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.658 | 0.432 | 0.554 | 0.721 | 0.889 | 0.262 | 0.545 |
| 96 | 16 | 0 | 8 | win15 | 0-0.5-0.5-0 | 0.5 | 0.602 | 0.498 | 0.567 | 0.693 | 0.991 | 0.230 | 0.545 |
| 56 | 20 | 0 | 8 | win15 | 0-0.25-0.5-0.25 | 0.5 | 0.600 | 0.513 | 0.555 | 0.690 | 0.992 | 0.239 | 0.545 |
| 56 | 20 | 0.75 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.597 | 0.517 | 0.559 | 0.686 | 0.991 | 0.232 | 0.545 |
| 56 | 20 | 0 | 8 | win15 | 0-0.2-0.4-0.4 | 0.5 | 0.604 | 0.520 | 0.554 | 0.691 | 0.992 | 0.218 | 0.545 |
| 56 | 20 | 0.9 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.596 | 0.515 | 0.557 | 0.685 | 0.991 | 0.231 | 0.544 |
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0.571-0.143-0.286-0 | 0.5 | 0.632 | 0.471 | 0.539 | 0.741 | 0.879 | 0.242 | 0.544 |
| 96 | 16 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.637 | 0.463 | 0.554 | 0.730 | 0.901 | 0.218 | 0.544 |
| 56 | 20 | 0 | 8 | win15 | 0-0.333-0.667-0 | 0.5 | 0.593 | 0.513 | 0.555 | 0.684 | 0.992 | 0.242 | 0.543 |
| 96 | 16 | 0.25 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.600 | 0.486 | 0.567 | 0.681 | 0.991 | 0.237 | 0.542 |
| 56 | 20 | 0 | 8 | win15 | 0-1-0-0 | 0.5 | 0.580 | 0.520 | 0.559 | 0.675 | 0.974 | 0.246 | 0.542 |
| 136 | 12 | 0.5 | 3 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.670 | 0.426 | 0.530 | 0.740 | 0.882 | 0.260 | 0.542 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.4-0.4-0.2-0 | 0.5 | 0.644 | 0.454 | 0.539 | 0.740 | 0.886 | 0.227 | 0.541 |
| 56 | 20 | 0 | 8 | win15 | 0-0.667-0.333-0 | 0.5 | 0.583 | 0.523 | 0.552 | 0.672 | 0.990 | 0.245 | 0.541 |
| 96 | 16 | 0.9 | 9 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.596 | 0.498 | 0.558 | 0.697 | 0.981 | 0.218 | 0.540 |
| 136 | 12 | 0.5 | 6 | win1_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.656 | 0.431 | 0.563 | 0.716 | 0.899 | 0.208 | 0.540 |
| 136 | 12 | 0.5 | 6 | win1_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.656 | 0.428 | 0.558 | 0.720 | 0.896 | 0.221 | 0.540 |
| 136 | 12 | 0.25 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.605 | 0.467 | 0.573 | 0.678 | 0.989 | 0.236 | 0.540 |
| 96 | 16 | 0.5 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.599 | 0.486 | 0.567 | 0.680 | 0.991 | 0.221 | 0.540 |
| 56 | 20 | 0 | 8 | win15 | 0-0.5-0.5-0 | 0.5 | 0.588 | 0.512 | 0.549 | 0.682 | 0.991 | 0.238 | 0.540 |
| 96 | 16 | 0.9 | 8 | win15 | 0-0.5-0.5-0 | 0.5 | 0.600 | 0.499 | 0.567 | 0.686 | 0.990 | 0.186 | 0.539 |
| 96 | 16 | 0 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.601 | 0.477 | 0.567 | 0.684 | 0.991 | 0.221 | 0.539 |
| 56 | 20 | 0.25 | 8 | win15 | 0-0.5-0.5-0 | 0.5 | 0.584 | 0.519 | 0.548 | 0.677 | 0.991 | 0.237 | 0.538 |
| 56 | 20 | 0.5 | 8 | win15 | 0-0.5-0.5-0 | 0.5 | 0.585 | 0.518 | 0.547 | 0.677 | 0.991 | 0.237 | 0.538 |
| 56 | 20 | 0.25 | 9 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.596 | 0.494 | 0.552 | 0.700 | 0.982 | 0.221 | 0.538 |
| 56 | 20 | 0.5 | 9 | win15 | 0-0-1-0 | 0.25 | 0.597 | 0.483 | 0.556 | 0.691 | 0.988 | 0.231 | 0.538 |
| 136 | 12 | 0.5 | 4 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.662 | 0.399 | 0.547 | 0.717 | 0.888 | 0.271 | 0.538 |
| 96 | 16 | 0.75 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.600 | 0.482 | 0.568 | 0.680 | 0.991 | 0.210 | 0.538 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.5-0.25-0.25-0 | 0.5 | 0.638 | 0.431 | 0.537 | 0.745 | 0.882 | 0.248 | 0.537 |
| 56 | 20 | 0.75 | 8 | win15 | 0-0.5-0.5-0 | 0.5 | 0.585 | 0.515 | 0.544 | 0.677 | 0.991 | 0.238 | 0.537 |
| 56 | 20 | 0 | 9 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.591 | 0.489 | 0.549 | 0.699 | 0.982 | 0.235 | 0.537 |
| 96 | 16 | 0.9 | 8 | win15 | 0-0.333-0.333-0.333 | 0.25 | 0.603 | 0.485 | 0.569 | 0.679 | 0.991 | 0.193 | 0.537 |
| 96 | 16 | 0.9 | 8 | win15 | 0-0.5-0-0.5 | 0.5 | 0.597 | 0.489 | 0.567 | 0.686 | 0.939 | 0.199 | 0.537 |
| 96 | 16 | 0.9 | 8 | win15 | 0-0.5-0.25-0.25 | 0.5 | 0.598 | 0.480 | 0.570 | 0.683 | 0.986 | 0.200 | 0.537 |
| 96 | 16 | 0.9 | 8 | win15 | 0-0.25-0.25-0.5 | 0.5 | 0.603 | 0.480 | 0.570 | 0.678 | 0.991 | 0.194 | 0.537 |
| 96 | 16 | 0.9 | 6 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.611 | 0.473 | 0.554 | 0.682 | 0.994 | 0.226 | 0.536 |
| 56 | 20 | 0.9 | 8 | win15 | 0-0.5-0.5-0 | 0.5 | 0.587 | 0.511 | 0.543 | 0.677 | 0.991 | 0.235 | 0.536 |
| 136 | 12 | 0.5 | 9 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.622 | 0.467 | 0.551 | 0.719 | 0.914 | 0.189 | 0.536 |
| 96 | 16 | 0.9 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.601 | 0.481 | 0.569 | 0.680 | 0.991 | 0.191 | 0.536 |
| 96 | 16 | 0.9 | 8 | win15 | 0-0.4-0.2-0.4 | 0.5 | 0.598 | 0.472 | 0.571 | 0.682 | 0.986 | 0.197 | 0.535 |
| 96 | 16 | 0.9 | 8 | win15 | 0-0.333-0.333-0.333 | 0.75 | 0.598 | 0.479 | 0.567 | 0.680 | 0.990 | 0.194 | 0.535 |
| 96 | 16 | 0.9 | 8 | win15 | 0-0.4-0.4-0.2 | 0.5 | 0.599 | 0.484 | 0.566 | 0.680 | 0.991 | 0.183 | 0.534 |
| 96 | 16 | 0.9 | 4 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.598 | 0.437 | 0.570 | 0.700 | 0.888 | 0.249 | 0.534 |
| 96 | 16 | 0.9 | 3 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.621 | 0.450 | 0.541 | 0.712 | 0.887 | 0.243 | 0.534 |
| 96 | 16 | 0.9 | 7 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.606 | 0.461 | 0.559 | 0.679 | 0.993 | 0.224 | 0.534 |
| 96 | 16 | 0.9 | 8 | win15 | 0-0.25-0.5-0.25 | 0.5 | 0.601 | 0.470 | 0.567 | 0.681 | 0.992 | 0.193 | 0.533 |
| 56 | 20 | 0 | 7 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.594 | 0.482 | 0.553 | 0.684 | 0.993 | 0.216 | 0.533 |
| 136 | 12 | 0.9 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.606 | 0.467 | 0.573 | 0.679 | 0.989 | 0.176 | 0.533 |
| 176 | 8 | 0.25 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.600 | 0.442 | 0.566 | 0.677 | 0.983 | 0.246 | 0.533 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0-0.5-0.5-0 | 0.5 | 0.624 | 0.431 | 0.563 | 0.704 | 0.980 | 0.200 | 0.533 |
| 56 | 20 | 0 | 6 | win15 | 0-0.5-0.5-0 | 0.5 | 0.591 | 0.511 | 0.550 | 0.687 | 0.994 | 0.172 | 0.533 |
| 176 | 8 | 0 | 8 | win15 | 0-0.5-0.5-0 | 0.5 | 0.601 | 0.452 | 0.562 | 0.679 | 0.984 | 0.230 | 0.532 |
| 56 | 20 | 0 | 8 | win15_clipmean | 0-0.5-0.5-0 | 0.5 | 0.609 | 0.492 | 0.533 | 0.681 | 0.989 | 0.222 | 0.532 |
| 56 | 20 | 0 | 7 | win15 | 0-0.5-0.5-0 | 0.5 | 0.583 | 0.491 | 0.549 | 0.682 | 0.993 | 0.223 | 0.532 |
| 96 | 16 | 0.9 | 8 | win15 | 0-0.2-0.4-0.4 | 0.5 | 0.602 | 0.467 | 0.567 | 0.679 | 0.992 | 0.188 | 0.532 |
| 56 | 20 | 0 | 8 | win15 | 0-0-1-0 | 0.5 | 0.590 | 0.477 | 0.556 | 0.677 | 0.995 | 0.219 | 0.532 |
| 56 | 20 | 0 | 8 | win1_seqbumps150 | 0-0.333-0.333-0.333 | 0.5 | 0.584 | 0.487 | 0.574 | 0.683 | 0.984 | 0.161 | 0.532 |
| 136 | 12 | 0.5 | 9 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.636 | 0.422 | 0.558 | 0.730 | 0.919 | 0.179 | 0.532 |
| 56 | 20 | 0.25 | 8 | win1_seqbumps150 | 0-0.333-0.333-0.333 | 0.5 | 0.589 | 0.481 | 0.579 | 0.663 | 0.984 | 0.172 | 0.531 |
| 96 | 16 | 0.9 | 8 | win1_seqbumps150 | 0-0.333-0.333-0.333 | 0.5 | 0.606 | 0.453 | 0.579 | 0.706 | 0.976 | 0.139 | 0.531 |
| 176 | 8 | 0 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.601 | 0.447 | 0.562 | 0.678 | 0.984 | 0.232 | 0.531 |
| 96 | 16 | 0.9 | 8 | win1 | 0-0.333-0.333-0.333 | 0.5 | 0.586 | 0.481 | 0.552 | 0.674 | 0.986 | 0.227 | 0.531 |
| 56 | 20 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.588 | 0.442 | 0.574 | 0.690 | 0.908 | 0.228 | 0.531 |
| 56 | 20 | 0 | 8 | win1_seqbumps150 | 0-0.5-0.5-0 | 0.5 | 0.587 | 0.498 | 0.570 | 0.674 | 0.984 | 0.151 | 0.531 |
| 136 | 12 | 0 | 8 | win15 | 0-0.5-0.5-0 | 0.5 | 0.607 | 0.433 | 0.566 | 0.686 | 0.988 | 0.219 | 0.530 |
| 56 | 20 | 0 | 3 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.605 | 0.468 | 0.545 | 0.693 | 0.994 | 0.206 | 0.530 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150 | 0.333-0.333-0.333-0 | 0.5 | 0.616 | 0.454 | 0.542 | 0.714 | 0.888 | 0.212 | 0.530 |
| 56 | 20 | 0 | 8 | win1_clipmean | 0-0.5-0.5-0 | 0.5 | 0.602 | 0.456 | 0.556 | 0.671 | 0.988 | 0.230 | 0.530 |
| 96 | 16 | 0.9 | 8 | win1_seqbumps150_clipmean | 0-0.333-0.333-0.333 | 0.5 | 0.558 | 0.491 | 0.572 | 0.708 | 0.944 | 0.166 | 0.530 |
| 56 | 20 | 0.25 | 6 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.593 | 0.495 | 0.544 | 0.683 | 0.994 | 0.191 | 0.530 |
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0.25-0.25-0.5-0 | 0.5 | 0.665 | 0.348 | 0.572 | 0.697 | 0.907 | 0.242 | 0.530 |
| 136 | 12 | 0.5 | 6 | win15 | 0.333-0.333-0.333-0 | 0.5 | 0.595 | 0.461 | 0.541 | 0.704 | 0.886 | 0.243 | 0.530 |
| 176 | 8 | 0.9 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.598 | 0.432 | 0.573 | 0.678 | 0.977 | 0.223 | 0.529 |
| 56 | 20 | 0 | 9 | win15 | 0-0.5-0.5-0 | 0.5 | 0.586 | 0.475 | 0.539 | 0.688 | 0.982 | 0.239 | 0.529 |
| 96 | 16 | 0.9 | 7 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.595 | 0.435 | 0.557 | 0.694 | 0.894 | 0.258 | 0.529 |
| 56 | 20 | 0.25 | 3 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.604 | 0.454 | 0.548 | 0.692 | 0.993 | 0.216 | 0.529 |
| 96 | 16 | 0.9 | 8 | win15_clipmean | 0-0.333-0.333-0.333 | 0.5 | 0.556 | 0.489 | 0.587 | 0.666 | 0.963 | 0.174 | 0.529 |
| 96 | 16 | 0.9 | 6 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.600 | 0.437 | 0.554 | 0.699 | 0.891 | 0.245 | 0.529 |
| 176 | 8 | 0 | 4 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.589 | 0.424 | 0.572 | 0.678 | 0.992 | 0.246 | 0.529 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150 | 0.4-0.2-0.4-0 | 0.5 | 0.616 | 0.443 | 0.536 | 0.720 | 0.882 | 0.230 | 0.529 |
| 56 | 20 | 0.25 | 7 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.591 | 0.487 | 0.550 | 0.679 | 0.994 | 0.191 | 0.529 |
| 56 | 20 | 0 | 5 | win15 | 0-0.5-0.5-0 | 0.5 | 0.584 | 0.497 | 0.554 | 0.675 | 0.995 | 0.177 | 0.529 |
| 56 | 20 | 0.25 | 8 | win15 | 0-0-0.5-0.5 | 0.5 | 0.596 | 0.471 | 0.549 | 0.678 | 0.995 | 0.212 | 0.529 |
| 96 | 16 | 0.9 | 8 | win15 | 0.333-0.333-0-0.333 | 0.5 | 0.605 | 0.449 | 0.545 | 0.696 | 0.891 | 0.235 | 0.529 |
| 56 | 20 | 0 | 4 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.596 | 0.440 | 0.552 | 0.698 | 0.891 | 0.246 | 0.528 |
| 56 | 20 | 0 | 4 | win15 | 0-0.5-0.5-0 | 0.5 | 0.588 | 0.478 | 0.549 | 0.679 | 0.994 | 0.205 | 0.528 |
| 96 | 16 | 0 | 4 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.599 | 0.430 | 0.560 | 0.701 | 0.888 | 0.233 | 0.528 |
| 136 | 12 | 0.5 | 6 | win15 | 0.4-0.2-0.4-0 | 0.5 | 0.595 | 0.464 | 0.529 | 0.710 | 0.880 | 0.253 | 0.528 |
| 96 | 16 | 0.9 | 8 | win15 | 0.25-0.25-0.25-0.25 | 0.75 | 0.599 | 0.447 | 0.548 | 0.694 | 0.906 | 0.237 | 0.528 |
| 56 | 20 | 0 | 6 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.595 | 0.497 | 0.543 | 0.685 | 0.994 | 0.169 | 0.528 |
| 96 | 16 | 0.9 | 8 | win15 | 0.4-0.2-0.2-0.2 | 0.5 | 0.601 | 0.447 | 0.541 | 0.698 | 0.899 | 0.245 | 0.528 |
| 56 | 20 | 0.25 | 5 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.593 | 0.466 | 0.554 | 0.677 | 0.995 | 0.204 | 0.528 |
| 96 | 16 | 0.9 | 8 | win15 | 0-0-0.5-0.5 | 0.5 | 0.588 | 0.456 | 0.544 | 0.672 | 0.995 | 0.258 | 0.528 |
| 56 | 20 | 0 | 3 | win15 | 0-0.5-0.5-0 | 0.5 | 0.596 | 0.472 | 0.542 | 0.685 | 0.994 | 0.207 | 0.527 |
| 136 | 12 | 0 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.603 | 0.427 | 0.566 | 0.680 | 0.988 | 0.215 | 0.527 |
| 96 | 16 | 0.9 | 8 | win15 | 0.286-0.286-0.286-0.143 | 0.5 | 0.597 | 0.447 | 0.546 | 0.693 | 0.905 | 0.242 | 0.527 |
| 96 | 16 | 0.9 | 8 | win15 | 0.286-0.286-0.143-0.286 | 0.5 | 0.601 | 0.443 | 0.548 | 0.694 | 0.897 | 0.236 | 0.527 |
| 56 | 20 | 0 | 8 | win15 | 0-0-0.5-0.5 | 0.5 | 0.592 | 0.461 | 0.542 | 0.676 | 0.995 | 0.239 | 0.527 |
| 96 | 16 | 0.9 | 8 | win15 | 0.286-0.143-0.286-0.286 | 0.5 | 0.599 | 0.438 | 0.549 | 0.692 | 0.910 | 0.245 | 0.527 |
| 96 | 16 | 0.75 | 8 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.600 | 0.442 | 0.550 | 0.694 | 0.904 | 0.232 | 0.527 |
| 136 | 12 | 0.9 | 8 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.595 | 0.448 | 0.550 | 0.695 | 0.897 | 0.228 | 0.527 |
| 56 | 20 | 0 | 8 | win15 | 0.143-0.286-0.286-0.286 | 0.5 | 0.592 | 0.451 | 0.550 | 0.680 | 0.959 | 0.233 | 0.527 |
| 136 | 12 | 0.5 | 8 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.661 | 0.333 | 0.589 | 0.706 | 0.906 | 0.197 | 0.527 |
| 96 | 16 | 0.9 | 8 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.600 | 0.443 | 0.549 | 0.693 | 0.905 | 0.229 | 0.526 |
| 96 | 16 | 0.9 | 8 | win15 | 0.143-0.286-0.286-0.286 | 0.5 | 0.597 | 0.432 | 0.553 | 0.686 | 0.951 | 0.240 | 0.526 |
| 56 | 20 | 0 | 8 | win1 | 0-0.333-0.333-0.333 | 0.5 | 0.584 | 0.468 | 0.545 | 0.680 | 0.988 | 0.222 | 0.526 |
| 96 | 16 | 0.5 | 8 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.601 | 0.443 | 0.550 | 0.694 | 0.904 | 0.220 | 0.526 |
| 96 | 16 | 0.9 | 8 | win15 | 0.2-0.4-0.2-0.2 | 0.5 | 0.600 | 0.457 | 0.544 | 0.690 | 0.909 | 0.219 | 0.526 |
| 56 | 20 | 0.9 | 8 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.585 | 0.452 | 0.546 | 0.688 | 0.923 | 0.245 | 0.526 |
| 56 | 20 | 0.25 | 4 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.585 | 0.468 | 0.546 | 0.679 | 0.994 | 0.214 | 0.526 |
| 96 | 16 | 0.9 | 8 | win1_clipmean | 0.2-0.2-0.4-0.2 | 0.5 | 0.582 | 0.388 | 0.606 | 0.676 | 0.924 | 0.221 | 0.526 |
| 96 | 16 | 0 | 8 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.602 | 0.443 | 0.550 | 0.696 | 0.904 | 0.215 | 0.526 |
| 96 | 16 | 0.9 | 8 | win15 | 0.2-0.2-0.4-0.2 | 0.5 | 0.599 | 0.437 | 0.548 | 0.692 | 0.932 | 0.235 | 0.526 |
| 56 | 20 | 0.25 | 8 | win15 | 0.143-0.286-0.286-0.286 | 0.5 | 0.586 | 0.455 | 0.548 | 0.676 | 0.959 | 0.239 | 0.526 |
| 96 | 16 | 0.25 | 8 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.600 | 0.443 | 0.549 | 0.694 | 0.904 | 0.220 | 0.526 |
| 56 | 20 | 0 | 8 | win1 | 0-0.5-0.5-0 | 0.5 | 0.581 | 0.473 | 0.543 | 0.677 | 0.988 | 0.223 | 0.526 |
| 96 | 16 | 0.9 | 8 | win15 | 0.333-0.333-0.333-0 | 0.5 | 0.589 | 0.445 | 0.542 | 0.699 | 0.905 | 0.247 | 0.526 |
| 176 | 8 | 0 | 8 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.599 | 0.428 | 0.545 | 0.697 | 0.898 | 0.255 | 0.525 |
| 56 | 20 | 0.25 | 8 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.586 | 0.448 | 0.551 | 0.690 | 0.924 | 0.233 | 0.525 |
| 96 | 16 | 0.9 | 3 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.658 | 0.373 | 0.552 | 0.703 | 0.897 | 0.220 | 0.525 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0-0.333-0.333-0.333 | 0.5 | 0.636 | 0.393 | 0.562 | 0.695 | 0.970 | 0.197 | 0.525 |
| 216 | 4 | 0.9 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.602 | 0.437 | 0.547 | 0.685 | 0.931 | 0.232 | 0.525 |
| 176 | 8 | 0.9 | 8 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.599 | 0.435 | 0.548 | 0.695 | 0.895 | 0.228 | 0.524 |
| 56 | 20 | 0.25 | 8 | win1 | 0-0.333-0.333-0.333 | 0.5 | 0.581 | 0.469 | 0.544 | 0.677 | 0.988 | 0.219 | 0.524 |
| 96 | 16 | 0.9 | 5 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.598 | 0.424 | 0.554 | 0.697 | 0.886 | 0.234 | 0.524 |
| 216 | 4 | 0.25 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.602 | 0.435 | 0.547 | 0.684 | 0.934 | 0.234 | 0.524 |
| 56 | 20 | 0 | 8 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.585 | 0.461 | 0.551 | 0.684 | 0.923 | 0.209 | 0.524 |
| 136 | 12 | 0.5 | 3 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.679 | 0.324 | 0.534 | 0.739 | 0.880 | 0.264 | 0.524 |
| 56 | 20 | 0 | 5 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.593 | 0.467 | 0.552 | 0.679 | 0.995 | 0.176 | 0.524 |
| 56 | 20 | 0 | 8 | win15 | 0.4-0.2-0.2-0.2 | 0.5 | 0.589 | 0.456 | 0.536 | 0.687 | 0.901 | 0.246 | 0.524 |
| 96 | 16 | 0.9 | 8 | win15 | 0.25-0.25-0.25-0.25 | 0.25 | 0.598 | 0.437 | 0.549 | 0.693 | 0.905 | 0.223 | 0.524 |
| 136 | 12 | 0.5 | 8 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.653 | 0.349 | 0.557 | 0.710 | 0.910 | 0.236 | 0.524 |
| 136 | 12 | 0.5 | 6 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.604 | 0.439 | 0.536 | 0.699 | 0.888 | 0.234 | 0.524 |
| 96 | 16 | 0.9 | 8 | win15 | 0.333-0-0.333-0.333 | 0.5 | 0.598 | 0.438 | 0.539 | 0.693 | 0.904 | 0.243 | 0.524 |
| 56 | 20 | 0.25 | 8 | win15 | 0.4-0.2-0.2-0.2 | 0.5 | 0.581 | 0.447 | 0.539 | 0.697 | 0.901 | 0.250 | 0.524 |
| 96 | 16 | 0.9 | 8 | win15 | 0.2-0.2-0.2-0.4 | 0.5 | 0.597 | 0.436 | 0.550 | 0.694 | 0.905 | 0.218 | 0.523 |
| 56 | 20 | 0 | 4 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.586 | 0.472 | 0.542 | 0.681 | 0.994 | 0.195 | 0.523 |
| 96 | 16 | 0.9 | 8 | win1 | 0.25-0.25-0.25-0.25 | 0.5 | 0.590 | 0.468 | 0.532 | 0.688 | 0.911 | 0.223 | 0.523 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150 | 0.25-0.25-0.25-0.25 | 0.5 | 0.615 | 0.441 | 0.536 | 0.689 | 0.891 | 0.210 | 0.522 |
| 56 | 20 | 0 | 8 | win15 | 0.2-0.4-0.4-0 | 0.5 | 0.571 | 0.453 | 0.548 | 0.665 | 0.959 | 0.249 | 0.522 |
| 56 | 20 | 0.5 | 6 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.578 | 0.446 | 0.553 | 0.690 | 0.910 | 0.211 | 0.521 |
| 96 | 16 | 0.9 | 8 | win1_seqbumps150 | 0.25-0.25-0.25-0.25 | 0.5 | 0.602 | 0.427 | 0.542 | 0.679 | 0.903 | 0.242 | 0.521 |
| 216 | 4 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.643 | 0.355 | 0.542 | 0.722 | 0.884 | 0.240 | 0.520 |
| 96 | 16 | 0.9 | 9 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.597 | 0.423 | 0.537 | 0.702 | 0.907 | 0.232 | 0.520 |
| 96 | 16 | 0.9 | 8 | win1_clipmean | 0-0.333-0.333-0.333 | 0.5 | 0.561 | 0.411 | 0.591 | 0.658 | 0.961 | 0.216 | 0.520 |
| 96 | 16 | 0.9 | 3 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.602 | 0.425 | 0.551 | 0.684 | 0.994 | 0.188 | 0.519 |
| 216 | 4 | 0 | 8 | win15 | 0-0.5-0.5-0 | 0.5 | 0.601 | 0.431 | 0.544 | 0.684 | 0.933 | 0.205 | 0.519 |
| 216 | 4 | 0 | 8 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.601 | 0.424 | 0.546 | 0.685 | 0.933 | 0.208 | 0.519 |
| 96 | 16 | 0.9 | 4 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.591 | 0.433 | 0.552 | 0.675 | 0.994 | 0.196 | 0.519 |
| 136 | 12 | 0.5 | 6 | win1 | 0.333-0.333-0.333-0 | 0.5 | 0.585 | 0.454 | 0.526 | 0.698 | 0.884 | 0.225 | 0.519 |
| 96 | 16 | 0.9 | 5 | win15 | 0-0.333-0.333-0.333 | 0.5 | 0.603 | 0.421 | 0.549 | 0.677 | 0.994 | 0.199 | 0.519 |
| 136 | 12 | 0.5 | 6 | win1 | 0.4-0.2-0.4-0 | 0.5 | 0.586 | 0.457 | 0.518 | 0.701 | 0.879 | 0.236 | 0.518 |
| 136 | 12 | 0.5 | 6 | win1 | 0.25-0.25-0.25-0.25 | 0.5 | 0.589 | 0.451 | 0.526 | 0.695 | 0.884 | 0.226 | 0.518 |
| 136 | 12 | 0 | 4 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.594 | 0.414 | 0.547 | 0.698 | 0.882 | 0.223 | 0.518 |
| 96 | 16 | 0.9 | 3 | win15 | 0-0.333-0.667-0 | 0.5 | 0.602 | 0.422 | 0.547 | 0.687 | 0.994 | 0.192 | 0.518 |
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0.286-0.143-0.571-0 | 0.5 | 0.665 | 0.287 | 0.575 | 0.699 | 0.905 | 0.241 | 0.518 |
| 176 | 8 | 0 | 4 | win15 | 0.333-0.333-0.333-0 | 0.5 | 0.597 | 0.415 | 0.536 | 0.701 | 0.877 | 0.236 | 0.518 |
| 216 | 4 | 0.9 | 8 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.601 | 0.418 | 0.538 | 0.695 | 0.885 | 0.221 | 0.517 |
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0-0.333-0.667-0 | 0.5 | 0.564 | 0.419 | 0.548 | 0.662 | 0.984 | 0.278 | 0.517 |
| 56 | 20 | 0 | 8 | win15 | 0.333-0.333-0.333-0 | 0.5 | 0.562 | 0.453 | 0.545 | 0.672 | 0.924 | 0.225 | 0.516 |
| 176 | 8 | 0.5 | 6 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.664 | 0.302 | 0.547 | 0.722 | 0.883 | 0.247 | 0.516 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.5-0.5-0-0 | 0.5 | 0.585 | 0.428 | 0.534 | 0.696 | 0.879 | 0.220 | 0.515 |
| 96 | 16 | 0.9 | 8 | win1_clipmean | 0.333-0.333-0.333-0 | 0.5 | 0.626 | 0.394 | 0.524 | 0.698 | 0.921 | 0.223 | 0.515 |
| 176 | 8 | 0 | 4 | win15 | 0.4-0.2-0.2-0.2 | 0.5 | 0.591 | 0.407 | 0.534 | 0.701 | 0.875 | 0.240 | 0.514 |
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0.667-0.333-0-0 | 0.5 | 0.582 | 0.431 | 0.520 | 0.701 | 0.874 | 0.246 | 0.514 |
| 96 | 16 | 0.9 | 4 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.620 | 0.318 | 0.578 | 0.696 | 0.898 | 0.228 | 0.514 |
| 176 | 8 | 0 | 6 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.606 | 0.417 | 0.520 | 0.703 | 0.882 | 0.224 | 0.514 |
| 96 | 16 | 0.9 | 8 | win1_clipmean | 0.143-0.286-0.286-0.286 | 0.5 | 0.567 | 0.365 | 0.582 | 0.693 | 0.926 | 0.223 | 0.514 |
| 56 | 20 | 0 | 8 | win1_seqbumps150_clipmean | 0-0.5-0.5-0 | 0.5 | 0.623 | 0.467 | 0.507 | 0.697 | 0.962 | 0.138 | 0.514 |
| 216 | 4 | 0.5 | 6 | win15_clipmean | 0.4-0.2-0.4-0 | 0.5 | 0.662 | 0.278 | 0.556 | 0.722 | 0.883 | 0.245 | 0.513 |
| 56 | 20 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.625 | 0.389 | 0.533 | 0.671 | 0.904 | 0.234 | 0.513 |
| 176 | 8 | 0 | 4 | win15 | 0.333-0-0.333-0.333 | 0.5 | 0.586 | 0.404 | 0.532 | 0.700 | 0.873 | 0.243 | 0.513 |
| 216 | 4 | 0 | 4 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.591 | 0.392 | 0.537 | 0.699 | 0.877 | 0.241 | 0.512 |
| 136 | 12 | 0.5 | 6 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.587 | 0.399 | 0.556 | 0.671 | 0.898 | 0.215 | 0.512 |
| 176 | 8 | 0 | 4 | win15 | 0.2-0.4-0.2-0.2 | 0.5 | 0.592 | 0.385 | 0.543 | 0.696 | 0.883 | 0.236 | 0.512 |
| 96 | 16 | 0.9 | 5 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.606 | 0.333 | 0.565 | 0.694 | 0.898 | 0.239 | 0.511 |
| 176 | 8 | 0 | 4 | win15 | 0.143-0.286-0.286-0.286 | 0.5 | 0.593 | 0.381 | 0.545 | 0.694 | 0.890 | 0.230 | 0.511 |
| 176 | 8 | 0.9 | 4 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.590 | 0.391 | 0.534 | 0.697 | 0.878 | 0.242 | 0.511 |
| 176 | 8 | 0 | 4 | win15 | 0.286-0.286-0.286-0.143 | 0.5 | 0.589 | 0.391 | 0.534 | 0.699 | 0.878 | 0.237 | 0.510 |
| 176 | 8 | 0 | 4 | win15 | 0.286-0.143-0.286-0.286 | 0.5 | 0.590 | 0.391 | 0.532 | 0.699 | 0.876 | 0.241 | 0.510 |
| 176 | 8 | 0 | 9 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.593 | 0.397 | 0.534 | 0.705 | 0.902 | 0.208 | 0.510 |
| 56 | 20 | 0 | 8 | win15 | 0.5-0.25-0.25-0 | 0.5 | 0.549 | 0.441 | 0.540 | 0.668 | 0.901 | 0.237 | 0.510 |
| 176 | 8 | 0 | 4 | win15 | 0.333-0.333-0-0.333 | 0.5 | 0.591 | 0.389 | 0.532 | 0.700 | 0.876 | 0.239 | 0.510 |
| 56 | 20 | 0.25 | 8 | win1_clipmean | 0-0.333-0.333-0.333 | 0.5 | 0.532 | 0.405 | 0.565 | 0.710 | 0.983 | 0.199 | 0.510 |
| 176 | 8 | 0.75 | 4 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.590 | 0.385 | 0.535 | 0.697 | 0.878 | 0.242 | 0.510 |
| 96 | 16 | 0.9 | 8 | win1_clipmean | 0.4-0.2-0.2-0.2 | 0.5 | 0.619 | 0.359 | 0.558 | 0.663 | 0.908 | 0.210 | 0.509 |
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0.333-0.167-0.333-0.167 | 0.5 | 0.616 | 0.357 | 0.539 | 0.685 | 0.896 | 0.242 | 0.509 |
| 176 | 8 | 0.25 | 4 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.590 | 0.379 | 0.536 | 0.697 | 0.878 | 0.244 | 0.509 |
| 176 | 8 | 0 | 4 | win15 | 0.25-0.25-0.25-0.25 | 0.75 | 0.589 | 0.388 | 0.532 | 0.699 | 0.878 | 0.238 | 0.509 |
| 176 | 8 | 0.5 | 4 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.590 | 0.380 | 0.536 | 0.697 | 0.878 | 0.240 | 0.509 |
| 176 | 8 | 0 | 4 | win15 | 0.2-0.2-0.4-0.2 | 0.5 | 0.591 | 0.382 | 0.534 | 0.698 | 0.881 | 0.238 | 0.509 |
| 176 | 8 | 0 | 4 | win15 | 0.286-0.286-0.143-0.286 | 0.5 | 0.589 | 0.383 | 0.533 | 0.700 | 0.877 | 0.239 | 0.509 |
| 176 | 8 | 0 | 4 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.590 | 0.381 | 0.533 | 0.699 | 0.878 | 0.239 | 0.508 |
| 176 | 8 | 0 | 4 | win15 | 0.25-0.25-0.25-0.25 | 0.25 | 0.591 | 0.375 | 0.533 | 0.697 | 0.878 | 0.241 | 0.507 |
| 176 | 8 | 0 | 3 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.605 | 0.379 | 0.521 | 0.710 | 0.879 | 0.224 | 0.507 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.333-0-0.333-0.333 | 0.5 | 0.599 | 0.397 | 0.525 | 0.670 | 0.888 | 0.241 | 0.507 |
| 176 | 8 | 0 | 4 | win15 | 0.2-0.2-0.2-0.4 | 0.5 | 0.591 | 0.373 | 0.533 | 0.697 | 0.878 | 0.242 | 0.507 |
| 96 | 16 | 0.9 | 8 | win1_clipmean | 0.286-0.143-0.286-0.286 | 0.5 | 0.590 | 0.349 | 0.577 | 0.655 | 0.914 | 0.214 | 0.507 |
| 176 | 8 | 0 | 7 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.597 | 0.383 | 0.524 | 0.698 | 0.883 | 0.232 | 0.507 |
| 136 | 12 | 0.5 | 9 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.579 | 0.369 | 0.555 | 0.712 | 0.912 | 0.180 | 0.506 |
| 176 | 8 | 0 | 4 | win1 | 0.25-0.25-0.25-0.25 | 0.5 | 0.586 | 0.401 | 0.514 | 0.695 | 0.876 | 0.237 | 0.505 |
| 96 | 16 | 0.9 | 8 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.596 | 0.339 | 0.571 | 0.655 | 0.917 | 0.221 | 0.505 |
| 96 | 16 | 0.9 | 8 | win1_clipmean | 0.286-0.286-0.286-0.143 | 0.5 | 0.612 | 0.305 | 0.582 | 0.658 | 0.915 | 0.220 | 0.505 |
| 96 | 16 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.622 | 0.348 | 0.532 | 0.689 | 0.900 | 0.222 | 0.505 |
| 56 | 20 | 0 | 8 | win1_clipmean | 0-0.333-0.333-0.333 | 0.5 | 0.548 | 0.382 | 0.539 | 0.722 | 0.982 | 0.214 | 0.504 |
| 96 | 16 | 0.9 | 6 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.597 | 0.305 | 0.568 | 0.690 | 0.902 | 0.238 | 0.504 |
| 96 | 16 | 0.9 | 9 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.566 | 0.363 | 0.566 | 0.661 | 0.913 | 0.227 | 0.504 |
| 136 | 12 | 0.5 | 3 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.642 | 0.401 | 0.462 | 0.703 | 0.886 | 0.252 | 0.504 |
| 96 | 16 | 0.9 | 7 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.582 | 0.320 | 0.583 | 0.672 | 0.909 | 0.217 | 0.504 |
| 176 | 8 | 0 | 5 | win15 | 0.25-0.25-0.25-0.25 | 0.5 | 0.601 | 0.368 | 0.516 | 0.697 | 0.880 | 0.243 | 0.503 |
| 56 | 20 | 0 | 8 | win15_clipmean | 0-0.333-0.333-0.333 | 0.5 | 0.528 | 0.403 | 0.555 | 0.676 | 0.983 | 0.215 | 0.503 |
| 96 | 16 | 0 | 8 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.588 | 0.360 | 0.558 | 0.655 | 0.918 | 0.217 | 0.503 |
| 96 | 16 | 0.9 | 8 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.75 | 0.601 | 0.324 | 0.572 | 0.649 | 0.915 | 0.219 | 0.502 |
| 96 | 16 | 0.9 | 8 | win1_clipmean | 0.2-0.2-0.2-0.4 | 0.5 | 0.574 | 0.356 | 0.546 | 0.690 | 0.918 | 0.215 | 0.501 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.143-0.286-0.286-0.286 | 0.5 | 0.577 | 0.466 | 0.473 | 0.680 | 0.911 | 0.223 | 0.500 |
| 96 | 16 | 0.9 | 8 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.25 | 0.574 | 0.351 | 0.548 | 0.689 | 0.918 | 0.216 | 0.500 |
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0.286-0.143-0.286-0.286 | 0.5 | 0.600 | 0.397 | 0.500 | 0.670 | 0.896 | 0.242 | 0.500 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.286-0.286-0.286-0.143 | 0.5 | 0.620 | 0.356 | 0.506 | 0.687 | 0.897 | 0.227 | 0.498 |
| 56 | 20 | 0.9 | 8 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.606 | 0.386 | 0.522 | 0.639 | 0.923 | 0.209 | 0.498 |
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.602 | 0.397 | 0.486 | 0.673 | 0.897 | 0.251 | 0.498 |
| 56 | 20 | 0.25 | 8 | win1_seqbumps150_clipmean | 0-0.333-0.333-0.333 | 0.5 | 0.566 | 0.375 | 0.545 | 0.684 | 0.955 | 0.169 | 0.497 |
| 96 | 16 | 0.75 | 8 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.593 | 0.327 | 0.554 | 0.657 | 0.916 | 0.217 | 0.497 |
| 96 | 16 | 0.9 | 8 | win1_clipmean | 0.2-0.4-0.2-0.2 | 0.5 | 0.586 | 0.325 | 0.564 | 0.651 | 0.922 | 0.211 | 0.496 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.2-0.2-0.2-0.4 | 0.5 | 0.595 | 0.433 | 0.467 | 0.679 | 0.894 | 0.228 | 0.496 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.25 | 0.597 | 0.426 | 0.466 | 0.683 | 0.893 | 0.226 | 0.495 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.286-0.143-0.286-0.286 | 0.5 | 0.597 | 0.412 | 0.476 | 0.673 | 0.896 | 0.234 | 0.495 |
| 56 | 20 | 0 | 8 | win1_seqbumps150_clipmean | 0-0.333-0.333-0.333 | 0.5 | 0.555 | 0.359 | 0.558 | 0.686 | 0.956 | 0.154 | 0.494 |
| 176 | 8 | 0 | 4 | win1_seqbumps150 | 0.25-0.25-0.25-0.25 | 0.5 | 0.585 | 0.329 | 0.519 | 0.691 | 0.882 | 0.256 | 0.493 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.2-0.2-0.4-0.2 | 0.5 | 0.580 | 0.414 | 0.481 | 0.672 | 0.904 | 0.233 | 0.493 |
| 136 | 12 | 0.5 | 6 | win15_clipmean | 0.222-0.111-0.222-0.444 | 0.5 | 0.595 | 0.397 | 0.473 | 0.682 | 0.892 | 0.245 | 0.493 |
| 136 | 12 | 0.5 | 5 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.592 | 0.391 | 0.473 | 0.677 | 0.891 | 0.256 | 0.492 |
| 96 | 16 | 0.9 | 8 | win15_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.612 | 0.305 | 0.544 | 0.654 | 0.915 | 0.213 | 0.492 |
| 96 | 16 | 0.5 | 8 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.589 | 0.317 | 0.548 | 0.653 | 0.916 | 0.220 | 0.492 |
| 96 | 16 | 0.25 | 8 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.588 | 0.314 | 0.549 | 0.652 | 0.918 | 0.222 | 0.491 |
| 96 | 16 | 0.9 | 8 | win1_clipmean | 0.286-0.286-0.143-0.286 | 0.5 | 0.592 | 0.353 | 0.525 | 0.654 | 0.909 | 0.206 | 0.491 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.4-0.2-0.2-0.2 | 0.5 | 0.631 | 0.299 | 0.504 | 0.694 | 0.884 | 0.239 | 0.491 |
| 56 | 20 | 0.25 | 8 | win15_clipmean | 0-0.333-0.333-0.333 | 0.5 | 0.515 | 0.371 | 0.540 | 0.660 | 0.983 | 0.228 | 0.489 |
| 96 | 16 | 0.9 | 8 | win1_clipmean | 0.333-0.333-0-0.333 | 0.5 | 0.590 | 0.364 | 0.504 | 0.660 | 0.895 | 0.212 | 0.488 |
| 176 | 8 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.588 | 0.384 | 0.470 | 0.677 | 0.884 | 0.234 | 0.486 |
| 96 | 16 | 0.9 | 8 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.602 | 0.300 | 0.525 | 0.644 | 0.912 | 0.230 | 0.483 |
| 216 | 4 | 0.9 | 8 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.568 | 0.381 | 0.484 | 0.684 | 0.891 | 0.208 | 0.483 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.75 | 0.590 | 0.343 | 0.490 | 0.677 | 0.897 | 0.226 | 0.483 |
| 136 | 12 | 0.5 | 8 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.565 | 0.330 | 0.520 | 0.670 | 0.910 | 0.219 | 0.483 |
| 216 | 4 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.602 | 0.352 | 0.459 | 0.694 | 0.879 | 0.246 | 0.482 |
| 136 | 12 | 0.75 | 6 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.584 | 0.376 | 0.469 | 0.673 | 0.896 | 0.229 | 0.482 |
| 136 | 12 | 0.5 | 4 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.584 | 0.363 | 0.470 | 0.682 | 0.891 | 0.238 | 0.482 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.333-0.333-0-0.333 | 0.5 | 0.592 | 0.366 | 0.470 | 0.674 | 0.886 | 0.227 | 0.481 |
| 136 | 12 | 0.25 | 6 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.585 | 0.372 | 0.469 | 0.671 | 0.896 | 0.222 | 0.481 |
| 136 | 12 | 0.9 | 6 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.580 | 0.366 | 0.469 | 0.673 | 0.896 | 0.235 | 0.480 |
| 136 | 12 | 0.9 | 8 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.566 | 0.316 | 0.505 | 0.693 | 0.909 | 0.224 | 0.480 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.591 | 0.363 | 0.468 | 0.672 | 0.896 | 0.223 | 0.480 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.2-0.4-0.2-0.2 | 0.5 | 0.600 | 0.328 | 0.486 | 0.683 | 0.895 | 0.203 | 0.479 |
| 176 | 8 | 0 | 4 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.589 | 0.327 | 0.476 | 0.698 | 0.880 | 0.233 | 0.479 |
| 96 | 16 | 0.9 | 8 | win1_clipmean | 0.333-0-0.333-0.333 | 0.5 | 0.586 | 0.317 | 0.500 | 0.666 | 0.914 | 0.211 | 0.477 |
| 136 | 12 | 0.5 | 6 | win1_seqbumps150_clipmean | 0.286-0.286-0.143-0.286 | 0.5 | 0.590 | 0.346 | 0.468 | 0.671 | 0.889 | 0.229 | 0.476 |
| 136 | 12 | 0 | 6 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.589 | 0.368 | 0.459 | 0.673 | 0.896 | 0.206 | 0.475 |
| 136 | 12 | 0.5 | 7 | win1_seqbumps150_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.568 | 0.348 | 0.478 | 0.676 | 0.901 | 0.192 | 0.472 |
| 176 | 8 | 0 | 4 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.590 | 0.321 | 0.444 | 0.707 | 0.873 | 0.239 | 0.470 |
| 176 | 8 | 0.9 | 8 | win1_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.559 | 0.211 | 0.550 | 0.685 | 0.901 | 0.208 | 0.467 |
| 176 | 8 | 0 | 4 | win15_clipmean | 0.25-0.25-0.25-0.25 | 0.5 | 0.594 | 0.308 | 0.408 | 0.698 | 0.876 | 0.243 | 0.456 |
