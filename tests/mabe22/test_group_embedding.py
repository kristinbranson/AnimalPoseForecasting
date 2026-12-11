"""Checks evaluation/scripts/mabe22/group_embedding.py's statistics and loss against brute-force computations on small
synthetic data, and its config files. From the repository's root:

    python tests/mabe22/test_group_embedding.py          (or: pytest tests/mabe22/test_group_embedding.py)

CPU only, under a minute. The fly checks use the fly dataset config (configs/dataset_mabe22_fly.json; FLY_DATASET),
the fly fits' timescales (window_half 150, clip_series_step 100; FLY_TIMESCALES) and the fly banks (FLY_BANKS):
synthetic clips of the fly clip length (4500 frames, so the window target's 150-frame margins and the 150-frame bumps
are exercised as in the fits), in its 11 animal slots, with a small state size d and animals that are present for all
or only part of each clip. Checks:
    parse_bank_name         the fly bank names give the fly filters; other names of the form parse; bad names raise
    filtered_inputs         the tap filters and the clip-mean filter against explicit sums
    project_and_filter      equals filtered_inputs @ projection (the embedding's shortcut)
    reconstruction_moments  every moment against explicit sums over each target's (source, target) frame pairs
    exact_problem           for random projections:
                            - each target's fraction kept equals the components' 1 - (residual / total) of decoders
                              fit by explicit least squares on that target's pairs, weighted by omega_s and
                              1 - omega_s (GROUP_WEIGHT);
                            - for clip_series, that fraction is the mean over offsets of each offset's fraction, in
                              both versions: pairs inside the clip; and the series zero beyond the clip, with target
                              frames whose source frame is outside the clip counted as missed;
                            - the clip mean is kept fully when the projections span the inputs (the clip-mean filter
                              carries it)
    no deviation dims       a dataset of 3 animal slots (THREE_SLOT_DATASET) with 0 dims per animal: the statistics
                            and the loss as above, with no deviation projection vectors (the deviation component keeps
                            0); fit_setting, embed and layout_permute; check_setting's refusals
    parse_setting_name      reads back the parameters that setting_name writes into a directory name
    configs                 load_dataset and load_run_config resolve paths and refuse unknown keys and bad values;
                            option values come from the default, the run config and the command line, in increasing
                            precedence (parse_command_line); fit without its timescales is a usage error
"""
import contextlib
import io
import json
import os
import sys
import tempfile

import numpy as np
import torch

# This repository on the path, so that the test runs from any directory
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
from evaluation.scripts.mabe22 import group_embedding as ge  # noqa: E402

# the fly dataset config's record (only the config is read, no data file), whose clip length the fly checks use, and
# the fly fits' timescales (as in configs/run_fly_small_all_epoch500.json) and banks (as in the coordinate search)
FLY_DATASET = ge.load_dataset(os.path.join(REPO_ROOT, 'evaluation', 'scripts', 'mabe22', 'configs',
                                           'dataset_mabe22_fly.json'))
FLY_TIMESCALES = ge.target_timescales(FLY_DATASET, 150, 100)
FLY_BANKS = ['win1', 'win15', 'win1_seqbumps150', 'win1_clipmean', 'win15_clipmean', 'win1_seqbumps150_clipmean']
CLIP_LENGTH = FLY_TIMESCALES['clip_length']  # 4500 frames
WINDOW_HALF = FLY_TIMESCALES['window_half']  # 150 frames
CLIP_SERIES_STEP = FLY_TIMESCALES['clip_series_step']  # 100 frames
CLIP_SERIES_OFFSETS = FLY_TIMESCALES['clip_series_offsets']  # -4400 .. -100, 100 .. 4400
# the fly release file's labels, in its vocabulary's order (the file is not read here), and each label's feature slot
# (ge.label_feature_slots): perframe_aggression's features include the slot-0 fly's deviation inputs
FLY_RELEASED_TASKS = ['control', 'pC1dpublished1_newstim_offvson', 'perframe_aggression']
FLY_FEATURE_SLOTS = {task: FLY_DATASET['released_label_slots'].get(task) for task in FLY_RELEASED_TASKS}
D_STATE = 3  # d: the synthetic state size
N_CLIPS = 4
N_SLOTS = FLY_DATASET['n_slots']  # 11
SEED = 0
# error allowed between group_embedding.py and the brute-force computations (float64 throughout): relative for the
# filtered inputs and the statistics (relative_error), absolute for the fractions kept (which are at most 1)
TOLERANCE = 1e-8
FLOAT32_TOLERANCE = 1e-5  # relative error allowed in the checks of float32 arithmetic (project_and_filter, embed)
KEPT_EXCESS_TOLERANCE = 1e-12  # a fraction kept may exceed 1 by this much (rounding)
# absolute error allowed between the bump weights of ge.filter_bank and those written out in test_parse_bank_name
BUMP_WEIGHT_TOLERANCE = 1e-12
GROUP_WEIGHT = 0.3  # omega_s used in the loss checks (not the default, so that the weighting is exercised)
DATA_FILE = 'synthetic'  # the name of the one synthetic data file
STATS_BATCH_SIZE = 3  # series per batch in the statistics checks: several batches, and a partial last one
N_PROJECTION_VECTORS = 4  # projection vectors in project_and_filter's check
# projection vectors in the loss checks: of the group-mean component (at most one per input), and of the deviations
MAX_GROUP_MEAN_VECTORS, N_DEVIATION_VECTORS = 5, 2
DEVICE = torch.device('cpu')
WINDOW_SOURCES = slice(WINDOW_HALF, CLIP_LENGTH - WINDOW_HALF)  # the window target's source frames t in a clip
WINDOW_OFFSETS = range(-WINDOW_HALF, WINDOW_HALF + 1)  # the window target's offsets tau
# the 3-slot dataset of the check without deviation dims: the fly dataset's clip length, with 3 animal slots, no
# released label about one animal, and THREE_SLOT_EMBEDDING_DIMS dims, all of them group-mean dims with 0 dims per
# animal; its synthetic clips have 1 or 2 animals present throughout (THREE_SLOT_FULL_ANIMALS). Its timescales are the
# fly fits'
THREE_SLOT_EMBEDDING_DIMS = 4
THREE_SLOT_DATASET = ge.dataset_record({**ge.dataset_config_values(FLY_DATASET), 'n_slots': 3,
                                        'embedding_dims': THREE_SLOT_EMBEDDING_DIMS, 'released_label_slots': {}},
                                       '3-slot test dataset')
THREE_SLOT_TIMESCALES = ge.target_timescales(THREE_SLOT_DATASET, WINDOW_HALF, CLIP_SERIES_STEP)
THREE_SLOT_FULL_ANIMALS = [1, 2, 2, 1]
THREE_SLOT_BANK = 'win1_seqbumps150_clipmean'  # the bank of that check: bumps and the clip-mean filter
THREE_SLOT_TASKS = ['group_label_a', 'group_label_b']  # its released labels, with group-mean features only
THREE_SLOT_LAMBDA = 0.25  # lambda of its fit
LABEL_R2_BOUND = 0.5  # the largest R^2 of a linear head with its random label moments (random_label_moments)
FIT_ROUNDS, FIT_MAX_ITER = 2, 30  # the refinement of its fit (ge.refine): rounds, and L-BFGS iterations per round


def synthetic_states(n_slots=N_SLOTS, full_animals=None):
    """
    hidden_states = synthetic_states(n_slots=N_SLOTS, full_animals=None)
    Draws synthetic hidden states for one data file of N_CLIPS clips of CLIP_LENGTH frames each, with seed SEED, in the
    form of ge.load_data_file_hidden_states' output. Every slot of every frame has a state, including the slots of
    absent animals. Each state dimension of each slot is the sum of a slow sine drift, with a frequency between 0.0002
    and 0.002 cycles per frame and a random phase, both drawn anew for each clip; Gaussian noise of standard deviation
    0.3 at each frame; and a standard Gaussian offset per (clip, state dimension), the same for every slot and frame of
    the clip. In clip c (counted from 0), the animals in slots 0 to full_animals[c] - 1 are present throughout, and,
    when there is a slot full_animals[c], the animal in it is present at frames 1000 to 2999 of the clip only. That
    partly present animal enters the group mean only at the frames it is present, and it has no deviation series,
    since explicit_series and ge.reconstruction_moments make deviation series only for the slots whose animal_in_clip
    is True at every frame of a clip.
    Inputs:
    n_slots: the number of animal slots; int, default N_SLOTS (11)
    full_animals: the number of animals present throughout each clip; list of N_CLIPS ints, each below or equal to
      n_slots. None (default): 4 + c in clip c.
    Outputs:
    hidden_states: the synthetic data file's hidden states; dict {DATA_FILE: dict}, with
      'hidden': the state of each slot at each frame, the clips one after another; (N_CLIPS * CLIP_LENGTH, n_slots,
        D_STATE) float32 array
      'animal_in_clip': whether each slot has an animal at each frame; (N_CLIPS * CLIP_LENGTH, n_slots) bool array.
        For the partly present animal it differs between frames of a clip, unlike the mask of real data
        (ge.fill_hidden_states), so that the frame-by-frame handling of the mask is checked.
      'cached': whether each slot's state at each frame counts as cached: the same as 'animal_in_clip' (no state is
        filled in); (N_CLIPS * CLIP_LENGTH, n_slots) bool array
      'sequence_ids': one made-up id per clip, 'clip<c>'; list of N_CLIPS str
    """
    if full_animals is None:
        full_animals = [4 + clip for clip in range(N_CLIPS)]
    rng = np.random.default_rng(SEED)
    t = np.arange(CLIP_LENGTH)[:, None, None]  # (CLIP_LENGTH, 1, 1) frame within the clip
    hidden = np.zeros((N_CLIPS * CLIP_LENGTH, n_slots, D_STATE), np.float32)
    animal_in_clip = np.zeros((N_CLIPS * CLIP_LENGTH, n_slots), bool)
    for clip in range(N_CLIPS):
        rows = slice(clip * CLIP_LENGTH, (clip + 1) * CLIP_LENGTH)
        # Make each state dimension of each slot the sum of a slow sine drift with its own frequency and phase,
        # Gaussian noise at each frame, and an offset per state dimension that every slot and frame of the clip shares
        frequency = rng.uniform(0.0002, 0.002, (1, n_slots, D_STATE))  # cycles per frame
        phase = rng.uniform(0, 2 * np.pi, (1, n_slots, D_STATE))
        drift = np.sin(2 * np.pi * frequency * t + phase)  # (CLIP_LENGTH, n_slots, d)
        noise = 0.3 * rng.standard_normal((CLIP_LENGTH, n_slots, D_STATE))
        hidden[rows] = drift + noise + rng.standard_normal(D_STATE)  # the offset: (D_STATE,)
        # Make the animals in slots 0 to full_animals[clip] - 1 present at every frame of the clip, and the next slot's
        # animal, if there is a next slot, present for part of the clip only
        n_full = full_animals[clip]
        animal_in_clip[rows, :n_full] = True
        if n_full < n_slots:
            animal_in_clip[clip * CLIP_LENGTH + 1000:clip * CLIP_LENGTH + 3000, n_full] = True
    return {DATA_FILE: {'hidden': hidden, 'animal_in_clip': animal_in_clip, 'cached': animal_in_clip.copy(),
                        'sequence_ids': [f'clip{clip}' for clip in range(N_CLIPS)]}}


def window_targets(tau):
    """
    targets = window_targets(tau)
    Gives the window target's target frames at one offset: t + tau for each source frame t of WINDOW_SOURCES.
    Inputs:
    tau: the offset, from -WINDOW_HALF to WINDOW_HALF; int
    Outputs:
    targets: the frames WINDOW_HALF + tau to CLIP_LENGTH - WINDOW_HALF + tau - 1 of a clip; slice
    """
    return slice(WINDOW_SOURCES.start + tau, WINDOW_SOURCES.stop + tau)


def clip_series_pairs(tau):
    """
    sources, targets = clip_series_pairs(tau)
    Gives the clip_series target's frame pairs inside the clip at one offset: the source frames t whose t + tau is
    inside the clip, and those target frames t + tau.
    Inputs:
    tau: the offset, a value of CLIP_SERIES_OFFSETS (not 0); int
    Outputs:
    sources: the source frames: 0 to CLIP_LENGTH - tau - 1 for tau > 0, -tau to CLIP_LENGTH - 1 for tau < 0; slice
    targets: the target frames: tau to CLIP_LENGTH - 1 for tau > 0, 0 to CLIP_LENGTH + tau - 1 for tau < 0; slice
    """
    if tau > 0:
        return slice(0, CLIP_LENGTH - tau), slice(tau, CLIP_LENGTH)
    return slice(-tau, CLIP_LENGTH), slice(0, CLIP_LENGTH + tau)


def explicit_inputs(series, kernel, has_clip_mean_input):
    """
    inputs = explicit_inputs(series, kernel, has_clip_mean_input)
    Computes the filtered inputs of one series by explicit sums; it is the reference for ge.filtered_inputs. For each
    tap filter b of the kernel, the output at frame t is x_b(t) = sum over offsets u of f_b(u) s(t + u), with f_b(u) the
    filter's weight at offset u, s the series, and s = 0 beyond the clip. If has_clip_mean_input, the series' mean over
    the clip follows, at every frame.
    Inputs:
    series: one clip's series s, CLIP_LENGTH frames of d_state values; (CLIP_LENGTH, d_state) float64 array
    kernel: the bank's tap filters: row b holds filter b's weights f_b(u) at the offsets u = -U..U, with U the largest
      offset the bank reaches (ge.bank_inputs); (n_filters, 2 U + 1) float64 array
    has_clip_mean_input: whether the bank has the clip-mean filter, whose output at every frame is the series' mean
      over the clip (ge.bank_inputs' clip_mean); bool
    Outputs:
    inputs: the filters' outputs at each frame: d_state columns per tap filter, in filter order, then, if
      has_clip_mean_input, d_state columns of the clip mean; (CLIP_LENGTH, (n_filters + has_clip_mean_input) *
      d_state) float64 array
    """
    reach = (kernel.shape[1] - 1) // 2
    # Pad the series with zeros beyond the clip, as far as the filters reach; (CLIP_LENGTH + 2 reach, d_state)
    padded = np.concatenate([np.zeros((reach, series.shape[1])), series, np.zeros((reach, series.shape[1]))])
    # Compute each tap filter's output, the sum over the offsets u with a nonzero weight w of w s(t + u), as row
    # reach + u + t of padded holds s(t + u); (CLIP_LENGTH, d_state) each
    blocks = [sum(w * padded[reach + u:reach + u + CLIP_LENGTH] for u, w in zip(range(-reach, reach + 1), taps) if w)
              for taps in kernel]
    if has_clip_mean_input:
        blocks.append(np.broadcast_to(series.mean(0), series.shape))  # the clip mean at every frame
    return np.concatenate(blocks, axis=1)  # (CLIP_LENGTH, n_inputs)


def explicit_series(hidden_states):
    """
    series, center = explicit_series(hidden_states)
    Computes each component's series directly with ge.group_mean_and_deviations, clip by clip; explicit_moments
    computes the expected statistics from them. The group-mean component ('population') has one series per clip: the
    mean state over the animals present at each frame (the group mean), minus center. The deviation component has one
    series per animal present at every frame of its clip: that animal's state minus the group mean. center is the
    mean of the group mean over every frame of every clip; it is NaN if a frame has no animal present, and every frame
    of synthetic_states has an animal present.
    Inputs:
    hidden_states: the hidden states of one data file, as synthetic_states returns them; dict {DATA_FILE: dict with
      'hidden' (the state of each slot at each frame; (n_frames, n_slots, d_state) float32 array, n_frames a multiple
      of CLIP_LENGTH) and 'animal_in_clip' (whether each slot has an animal at each frame; (n_frames, n_slots) bool
      array)}
    Outputs:
    series: the series of each component; dict {'population': one series per clip; 'deviation': one series per animal
      present at every frame of its clip, clip by clip and, within a clip, by slot}, each a list of (CLIP_LENGTH,
      d_state) float64 arrays
    center: the group-mean series' center, the mean of the group mean over every frame; (d_state,) float64 array
    """
    hidden, present = hidden_states[DATA_FILE]['hidden'], hidden_states[DATA_FILE]['animal_in_clip']
    means, deviations = [], []
    for clip in range(len(hidden) // CLIP_LENGTH):
        rows = slice(clip * CLIP_LENGTH, (clip + 1) * CLIP_LENGTH)
        # Compute the group mean at each frame, (CLIP_LENGTH, d_state), and each slot's deviation from it,
        # (CLIP_LENGTH, n_slots, d_state); keep a deviation series only for each animal present at every frame of the
        # clip
        mean, deviation, _ = ge.group_mean_and_deviations(hidden[rows], present[rows])
        means.append(mean.astype(np.float64))
        deviations.extend(deviation[:, k].astype(np.float64) for k in np.where(present[rows].all(0))[0])
    # Center the group-mean series by the group mean's mean over every frame of every clip
    center = np.mean(np.concatenate(means), axis=0)  # (d_state,)
    return {'population': [m - center for m in means], 'deviation': deviations}, center


def explicit_moments(series_list, kernel, has_clip_mean_input, include_clip_average_target):
    """
    moments, inputs = explicit_moments(series_list, kernel, has_clip_mean_input, include_clip_average_target)
    Computes one component's statistics by explicit sums over each reconstruction target's (source frame, target
    frame) pairs; it is the reference for ge.reconstruction_moments, whose docstring defines the statistics.
    Notation: s is a series and x its filtered inputs (explicit_inputs), with n_inputs = (n_filters +
    has_clip_mean_input) * d_state values per frame; a mean "over series" is over the series of series_list; tau is
    the offset from a source frame t to its target frame t + tau. CLIP_LENGTH, WINDOW_HALF, CLIP_SERIES_STEP and
    CLIP_SERIES_OFFSETS are the fly fits' (FLY_TIMESCALES). The statistics, by target:
    - frame (the inputs at frame t reconstruct s(t)): 'sigma' (n_inputs, n_inputs), the mean over series and frames
      of x(t) x(t)^T; 'M_frame' (n_inputs, n_inputs) = A_0 A_0^T, with A_0 the mean over series and frames of
      x(t) s(t)^T; 'T_frame', the mean over series and frames of |s(t)|^2.
    - window (the inputs at each source frame t from WINDOW_HALF to CLIP_LENGTH - WINDOW_HALF - 1 reconstruct
      s(t + tau) for every tau from -WINDOW_HALF to WINDOW_HALF): 'sigma_window' (n_inputs, n_inputs), the mean over
      series and source frames of x(t) x(t)^T; 'M_window' (n_inputs, n_inputs), the sum over tau of
      A(tau) A(tau)^T, with A(tau) the mean over series and source frames of x(t) s(t + tau)^T; 'T_window', the mean
      over series and source frames of the sum over tau of |s(t + tau)|^2.
    - clip_series (for each offset tau of CLIP_SERIES_OFFSETS, the inputs at frame t reconstruct s(t + tau)): sums
      over frames, averaged over series. 'G_series' (CLIP_LENGTH / CLIP_SERIES_STEP, n_inputs, n_inputs): for each
      block of CLIP_SERIES_STEP frames, the sum over the block of x(t) x(t)^T. For each tau, summed over the pairs
      with both t and t + tau in the clip: 'A_series' (n_offsets, n_inputs, d_state), the sum of x(t) s(t + tau)^T,
      and 'E_series' (n_offsets,), the sum of |s(t + tau)|^2, with n_offsets = len(CLIP_SERIES_OFFSETS). 'E_total':
      the sum of |s(t)|^2 over the clip. 'M_clip_series' (n_inputs, n_inputs): the mean over offsets of
      A_series[tau] A_series[tau]^T / ((CLIP_LENGTH - |tau|) E_series[tau]). 'M_clip_series_zero_padded'
      (n_inputs, n_inputs): the mean over offsets of A_series[tau] A_series[tau]^T / (CLIP_LENGTH E_total).
      'T_clip_series' = 1.
    - clip_mean, only if include_clip_average_target (the inputs at every frame reconstruct the clip's mean of s):
      'M_clip_mean' (n_inputs, n_inputs) = A A^T, with A the mean over series of the outer product of the clip's mean
      of x and the clip's mean of s; 'T_clip_mean', the mean over series of |the clip's mean of s|^2.
    Inputs:
    series_list: the component's series (explicit_series), one clip each; list of (CLIP_LENGTH, d_state) float64
      arrays
    kernel: the bank's tap filters: row b holds filter b's weights at the offsets -U..U, with U the largest offset the
      bank reaches (ge.bank_inputs); (n_filters, 2 U + 1) float64 array
    has_clip_mean_input: whether the bank has the clip-mean filter (ge.bank_inputs' clip_mean); bool
    include_clip_average_target: whether to compute the statistics of the clip average target (clip_mean); bool.
      The caller passes True for the group-mean component, the only component the clip_mean target has.
    Outputs:
    moments: the component's statistics; dict {key: value} with the keys above, float64 arrays of the shapes given
      and floats for 'T_*' and 'E_total'
    inputs: each series' filtered inputs (explicit_inputs), in the order of series_list; list of
      (CLIP_LENGTH, n_inputs) float64 arrays
    """
    inputs = [explicit_inputs(s, kernel, has_clip_mean_input) for s in series_list]  # (CLIP_LENGTH, n_inputs) each
    n, n_sources = len(inputs), CLIP_LENGTH - 2 * WINDOW_HALF
    # Compute the frame and window targets' input covariances, over every frame and over the window target's source
    # frames, and the two targets' variances
    moments = {'sigma': sum(x.T @ x for x in inputs) / (n * CLIP_LENGTH),
               'sigma_window': sum(x[WINDOW_SOURCES].T @ x[WINDOW_SOURCES] for x in inputs) / (n * n_sources),
               'T_frame': sum((s ** 2).sum() for s in series_list) / (n * CLIP_LENGTH),
               'T_window': sum((s[window_targets(tau)] ** 2).sum() for s in series_list for tau in WINDOW_OFFSETS)
               / (n * n_sources)}
    # Compute the frame target's M = A_0 A_0^T, with A_0 the mean over series and frames of x(t) s(t)^T
    A_0 = sum(x.T @ s for x, s in zip(inputs, series_list)) / (n * CLIP_LENGTH)  # (n_inputs, d_state)
    moments['M_frame'] = A_0 @ A_0.T
    # Compute the window target's M, the sum over the offsets tau of A(tau) A(tau)^T, with A(tau) (n_inputs, d_state)
    # the mean over series and source frames of x(t) s(t + tau)^T
    M_window = 0
    for tau in WINDOW_OFFSETS:
        A_tau = sum(x[WINDOW_SOURCES].T @ s[window_targets(tau)] for x, s in zip(inputs, series_list)) / (n * n_sources)
        M_window = M_window + A_tau @ A_tau.T
    moments['M_window'] = M_window
    # clip_series: per-series sums averaged over series
    # Sum x(t) x(t)^T over each block of CLIP_SERIES_STEP frames (G_series); (n_blocks, n_inputs, n_inputs), with
    # n_blocks = CLIP_LENGTH / CLIP_SERIES_STEP
    blocks = [slice(j * CLIP_SERIES_STEP, (j + 1) * CLIP_SERIES_STEP) for j in range(CLIP_LENGTH // CLIP_SERIES_STEP)]
    moments['G_series'] = np.stack([sum(x[block].T @ x[block] for x in inputs) / n for block in blocks])
    # Sum, for each offset, over the frame pairs inside the clip: A(tau), the sum of x(t) s(t + tau)^T,
    # (n_inputs, d_state); and E(tau), the sum of |s(t + tau)|^2. Stacked: A_series (n_offsets, n_inputs, d_state)
    # and E_series (n_offsets,)
    A_by_offset, E_by_offset = [], []
    for tau in CLIP_SERIES_OFFSETS:
        sources, targets = clip_series_pairs(tau)
        A_by_offset.append(sum(x[sources].T @ s[targets] for x, s in zip(inputs, series_list)) / n)
        E_by_offset.append(sum((s[targets] ** 2).sum() for s in series_list) / n)
    moments['A_series'], moments['E_series'] = np.stack(A_by_offset), np.array(E_by_offset)
    moments['E_total'] = sum((s ** 2).sum() for s in series_list) / n
    # Compute the closed-form start's clip_series moments M, for the within_clip and zero_padded versions;
    # clip_series' variance T is 1, as its recovered variance is already a fraction
    n_pairs = CLIP_LENGTH - np.abs(CLIP_SERIES_OFFSETS)  # each offset's pairs inside the clip, per series
    moments['M_clip_series'] = (sum(a @ a.T / (p * e) for a, p, e in zip(A_by_offset, n_pairs, E_by_offset))
                                / len(A_by_offset))
    moments['M_clip_series_zero_padded'] = (sum(a @ a.T for a in A_by_offset)
                                            / (len(A_by_offset) * CLIP_LENGTH * moments['E_total']))
    moments['T_clip_series'] = 1.0
    # Compute the clip_mean target's M = A A^T, with A the mean over series of the outer product of the clip's mean
    # of x and the clip's mean of s, and its variance T, the mean over series of |the clip's mean of s|^2
    if include_clip_average_target:
        # (n_inputs, d_state)
        A_clip_mean = sum(np.outer(x.mean(0), s.mean(0)) for x, s in zip(inputs, series_list)) / n
        moments['M_clip_mean'] = A_clip_mean @ A_clip_mean.T
        moments['T_clip_mean'] = sum((s.mean(0) ** 2).sum() for s in series_list) / n
    return moments, inputs


def relative_error(a, b):
    """
    error = relative_error(a, b)
    Computes the relative error of a value under test against a reference: the largest absolute difference between a
    and b, divided by the largest absolute value of b. The divisor is at least 1e-300, so that b = 0 does not divide
    by zero.
    Inputs:
    a: the value under test; numpy array or number
    b: the reference value; numpy array or number, of a's shape or a shape that broadcasts with it
    Outputs:
    error: the relative error, max |a - b| / max(max |b|, 1e-300); float
    """
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def test_filtered_inputs():
    """
    test_filtered_inputs()
    Checks ge.filtered_inputs (the tap filters, with zeros beyond the clip, and the clip-mean filter) against
    explicit_inputs for every fly bank (FLY_BANKS), on two random float64 series of CLIP_LENGTH frames and D_STATE
    dimensions, on the CPU. Each series' relative error (relative_error) must be below TOLERANCE; if it is not,
    raises AssertionError with the bank and the error.
    """
    rng = np.random.default_rng(SEED)
    series = rng.standard_normal((2, CLIP_LENGTH, D_STATE))
    for bank in FLY_BANKS:
        kernel, has_clip_mean_input = ge.bank_inputs(bank)
        # Compute the filtered inputs of both series; (2, CLIP_LENGTH, n_inputs), with n_inputs = (n_filters +
        # has_clip_mean_input) * D_STATE
        x = ge.filtered_inputs(torch.as_tensor(series), kernel, DEVICE, has_clip_mean_input).numpy()
        for i in range(len(series)):
            error = relative_error(x[i], explicit_inputs(series[i], kernel, has_clip_mean_input))
            assert error < TOLERANCE, (bank, error)


def test_project_and_filter():
    """
    test_project_and_filter()
    Checks that ge.project_and_filter equals ge.filtered_inputs(series) @ projection, for every fly bank
    (FLY_BANKS). The embedding uses project_and_filter as a shortcut: it first projects the series onto each
    filter's block of the projection, then applies the filter to the projected series. The check uses two random
    float32 series of CLIP_LENGTH frames and D_STATE dimensions and a random projection with N_PROJECTION_VECTORS
    projection vectors, on the CPU. The relative error (relative_error) must be below FLOAT32_TOLERANCE, as the
    arithmetic is float32; if it is not, raises AssertionError with the bank.
    """
    rng = np.random.default_rng(SEED)
    series = torch.as_tensor(rng.standard_normal((2, CLIP_LENGTH, D_STATE)), dtype=torch.float32)
    for bank in FLY_BANKS:
        kernel, has_clip_mean_input = ge.bank_inputs(bank)
        n_inputs = (len(kernel) + has_clip_mean_input) * D_STATE
        projection = rng.standard_normal((n_inputs, N_PROJECTION_VECTORS)).astype(np.float32)
        # Compute the embedding dims with project_and_filter and with filtered_inputs @ projection; (2, CLIP_LENGTH,
        # N_PROJECTION_VECTORS) float32 numpy arrays
        fast = ge.project_and_filter(series, projection, kernel, DEVICE, has_clip_mean_input)
        slow = (ge.filtered_inputs(series, kernel, DEVICE, has_clip_mean_input) @ torch.as_tensor(projection)).numpy()
        assert relative_error(fast, slow) < FLOAT32_TOLERANCE, bank


def least_squares_sums(pairs):
    """
    residual, total = least_squares_sums(pairs)
    Fits one linear decoder (no intercept) from features to targets by least squares, over the rows of every pair
    together, and returns its residual sum of squares and the targets' sum of squares (not centered). These are the
    two sums of the decoder's fraction kept, 1 - residual / total.
    Inputs:
    pairs: the data of one decoder; list of (features, targets) pairs of float64 arrays, features (n_rows,
      n_features) and targets (n_rows, d_state) with the same rows. n_rows may differ between pairs.
    Outputs:
    residual: the sum over every row and dimension of (target - decoded target)^2; float
    total: the sum over every row and dimension of target^2; float
    """
    z = np.concatenate([p[0] for p in pairs])  # (total rows, n_features)
    y = np.concatenate([p[1] for p in pairs])  # (total rows, d_state)
    coefficients = np.linalg.lstsq(z, y, rcond=None)[0]  # (n_features, d_state)
    return float(((y - z @ coefficients) ** 2).sum()), float((y ** 2).sum())


def check_moments(hidden_states, kernel, has_clip_mean_input, timescales, bank):
    """
    moments, series, inputs = check_moments(hidden_states, kernel, has_clip_mean_input, timescales, bank)
    Checks ge.reconstruction_moments against explicit_series and explicit_moments for one bank and timescales. The
    statistics are accumulated STATS_BATCH_SIZE series at a time, so over several batches and a partial last one. The
    checks:
    - the group-mean series' center that ge.reconstruction_moments uses differs from explicit_series' center by a
      relative error (relative_error) below TOLERANCE;
    - the number of series of each component equals explicit_series';
    - each component's statistics have the same keys as explicit_moments', and each value differs from
      explicit_moments' by a relative error below TOLERANCE;
    - with exact_series=False, each component's statistics have the same keys less ge.CLIP_SERIES_EXACT_KEYS, and
      each value differs from the exact_series=True value by a relative error below TOLERANCE.
    Raises AssertionError, with the bank, component, key or values involved, at the first check that fails.
    Inputs:
    hidden_states: the synthetic data file's hidden states (synthetic_states); dict
    kernel: the bank's tap filters (ge.bank_inputs); (n_filters, 2 U + 1) float64 array
    has_clip_mean_input: whether the bank has the clip-mean filter (ge.bank_inputs' clip_mean); bool
    timescales: the clip length and timescales that the statistics use (ge.target_timescales), the same as
      FLY_TIMESCALES', which explicit_moments uses; dict
    bank: the bank's name, for the assertion messages; str
    Outputs:
    moments: ge.reconstruction_moments' statistics, with the exact clip_series sums; dict {component: {key: value}}
    series: each component's series (explicit_series); dict {component: list of (CLIP_LENGTH, d_state) float64
      arrays}
    inputs: the filtered inputs of each component's series (explicit_moments); dict {component: list of
      (CLIP_LENGTH, n_inputs) float64 arrays}
    """
    series, center = explicit_series(hidden_states)
    # Compute group_embedding's statistics, STATS_BATCH_SIZE series at a time; check their center and each
    # component's number of series against the explicit ones
    moments, used_center, n_series = ge.reconstruction_moments(hidden_states, kernel, has_clip_mean_input, DEVICE,
                                                               timescales, batch_size=STATS_BATCH_SIZE)
    assert relative_error(used_center, center) < TOLERANCE
    assert n_series == {component: len(s) for component, s in series.items()}, n_series
    # Check each component's statistics against the explicit sums, key by key; only the group-mean component has the
    # clip_mean target
    inputs = {}
    for component in ge.COMPONENT_TARGETS:
        expected, inputs[component] = explicit_moments(series[component], kernel, has_clip_mean_input,
                                                       component == 'population')
        assert set(moments[component]) == set(expected), (sorted(moments[component]), sorted(expected))
        for key, value in expected.items():
            error = relative_error(moments[component][key], value)
            assert error < TOLERANCE, (bank, component, key, error)
    # without the exact clip_series sums: the same moments, less CLIP_SERIES_EXACT_KEYS
    moments_without_exact_series, _, _ = ge.reconstruction_moments(hidden_states, kernel, has_clip_mean_input, DEVICE,
                                                                   timescales, exact_series=False,
                                                                   batch_size=STATS_BATCH_SIZE)
    for component, values in moments.items():
        expected_keys = set(values) - set(ge.CLIP_SERIES_EXACT_KEYS)
        assert set(moments_without_exact_series[component]) == expected_keys, (bank, component)
        for key, value in moments_without_exact_series[component].items():
            assert relative_error(value, values[key]) < TOLERANCE, (bank, component, key)
    return moments, series, inputs


def test_moments_and_loss():
    """
    test_moments_and_loss()
    Checks ge.reconstruction_moments and ge.exact_problem on synthetic_states (11 slots), for every fly bank
    (FLY_BANKS): the statistics against explicit sums (check_moments), and the fraction kept in each of
    ge.exact_problem's reconstruction targets against decoders fit by explicit least squares (check_loss), for random
    projections with min(MAX_GROUP_MEAN_VECTORS, n_inputs) group-mean and N_DEVIATION_VECTORS deviation projection
    vectors, n_inputs being the number of filtered inputs per frame. Raises AssertionError at the first check that
    fails.
    """
    hidden_states = synthetic_states()
    rng = np.random.default_rng(SEED)
    for bank in FLY_BANKS:
        kernel, has_clip_mean_input = ge.bank_inputs(bank)
        moments, series, inputs = check_moments(hidden_states, kernel, has_clip_mean_input, FLY_TIMESCALES, bank)
        # Check the fractions kept in exact_problem's targets against decoders fit by explicit least squares, for
        # random projections
        n_inputs = len(moments['population']['sigma'])
        projections = {'population': rng.standard_normal((n_inputs, min(MAX_GROUP_MEAN_VECTORS, n_inputs))),
                       'deviation': rng.standard_normal((n_inputs, N_DEVIATION_VECTORS))}
        check_loss(moments, series, inputs, projections, bank, has_clip_mean_input, FLY_TIMESCALES, FLY_FEATURE_SLOTS)


def check_loss(moments, series, inputs, projections, bank, has_clip_mean_input, timescales, feature_slots):
    """
    check_loss(moments, series, inputs, projections, bank, has_clip_mean_input, timescales, feature_slots)
    Checks the fraction kept in each reconstruction target of ge.exact_problem, for each clip_series version
    (ge.CLIP_SERIES_PADDINGS), against decoders fit by explicit least squares (least_squares_sums) on each target's
    (source frame, target frame) pairs, at the given projections. The loss uses lambda 0 and the group weight
    omega_s = GROUP_WEIGHT. The label terms are not under test: every task of feature_slots gets an identity input
    covariance S and a zero input-label covariance c. Each target's expected fraction kept is the sum over its
    components of the component's weight times the component's fraction of its own variance kept. The component
    weights: in the frame, window and clip_series targets, omega_s for the group mean and 1 - omega_s for the
    deviations; in the clip_mean target, 1 for the group mean, its only component. A component whose projection has
    no vectors keeps 0 of every target. Each other component's fraction comes from decoders of each series' embedding
    dims, z = (the series' filtered inputs) @ (the component's projection), each decoder fit over every series of the
    component:
    - frame: 1 - residual / total of one decoder of s(t) from z(t), over every frame;
    - window: 1 - (sum of residuals) / (sum of totals) over one decoder per offset tau from -WINDOW_HALF to
      WINDOW_HALF, each of s(t + tau) from z(t) over the source frames t from WINDOW_HALF to
      CLIP_LENGTH - WINDOW_HALF - 1;
    - clip_mean (group mean only): 1 - residual / total of one decoder of the clip's mean series value from z(t), at
      every frame;
    - clip_series: series_fraction, for within_clip and for zero_padded.
    Each target's fraction kept must differ from the expected value by less than TOLERANCE and be at most
    1 + KEPT_EXCESS_TOLERANCE. If the bank has the clip-mean filter, also checks, in each clip_series version, that
    identity projections, which keep every input, keep the whole clip mean, within TOLERANCE. Raises AssertionError at
    the first check that fails, with the bank and the target (for the clip-mean check, the bank and the clip_series
    version).
    Inputs:
    moments: ge.reconstruction_moments' statistics for the bank, with the exact clip_series sums
      (exact_series=True); dict {component: {key: value}}
    series: each component's series (explicit_series); dict {component: list of (CLIP_LENGTH, d_state) float64
      arrays}
    inputs: the filtered inputs of each component's series (explicit_moments' second output); dict {component: list
      of (CLIP_LENGTH, n_inputs) float64 arrays}
    projections: the projections W_s and W_f (group_embedding's notation), by component; dict {component:
      (n_inputs, k) float64 array}, k 0 or more for the deviations
    bank: the bank's name, for the assertion messages; str
    has_clip_mean_input: whether the bank has the clip-mean filter (ge.bank_inputs' clip_mean); bool
    timescales: the clip length and timescales of the statistics (ge.target_timescales); dict
    feature_slots: each released label's feature slot (ge.label_feature_slots); dict {task: int or None}
    """
    n_inputs = len(moments['population']['sigma'])
    # the label terms are not under test: any valid moments. A head with a feature slot has both components' inputs
    n_features = {task: n_inputs if slot is None else 2 * n_inputs for task, slot in feature_slots.items()}
    stats = {'eval': moments, 'task': {task: {'S': np.eye(n), 'c': np.zeros(n)} for task, n in n_features.items()}}
    # Weight the targets equally: the fractions kept under test do not depend on the weights
    weights = {t: 1 / len(ge.TARGETS) for t in ge.TARGETS}
    kept = {}  # each target's fraction kept by exact_problem, clip_series once per version
    for padding in ge.CLIP_SERIES_PADDINGS:
        _, terms = ge.exact_problem(stats, weights, lam=0.0, label_ridge=0.1, device=DEVICE, timescales=timescales,
                                    feature_slots=feature_slots, group_weight=GROUP_WEIGHT, padding=padding)
        values = terms({component: torch.as_tensor(projection) for component, projection in projections.items()})[0]
        kept.update({t: float(v) for t, v in values.items() if t != 'clip_series'})
        kept[f'clip_series {padding}'] = float(values['clip_series'])
        # The clip-mean filter holds the clip mean, so projections spanning the inputs keep all of the clip average
        # target, in either clip_series version
        if has_clip_mean_input:
            identity = torch.eye(n_inputs, dtype=torch.float64)
            clip_mean_kept = float(terms({'population': identity, 'deviation': identity})[0]['clip_mean'])
            assert abs(clip_mean_kept - 1) < TOLERANCE, (bank, padding)
    # per target, (component's weight, component's fraction of its own variance kept)
    fractions = {t: [] for t in kept}
    for component in ge.COMPONENT_TARGETS:
        # the component's weight in the targets with both components; clip_mean has the group mean only, weight 1
        weight = GROUP_WEIGHT if component == 'population' else 1 - GROUP_WEIGHT
        target_weights = {target: 1 if target == 'clip_mean' else weight for target in fractions
                          if component == 'population' or target != 'clip_mean'}
        # A projection without vectors keeps nothing of any of its component's targets
        if projections[component].shape[1] == 0:
            for target, target_weight in target_weights.items():
                fractions[target].append((target_weight, 0.0))
            continue
        z = [x @ projections[component] for x in inputs[component]]  # each series' embedding dims, (CLIP_LENGTH, k)
        component_series = series[component]
        # each target's decoders (one for frame and clip_mean, one per offset for window), as their (residual, total)
        # sums (least_squares_sums)
        target_fits = {'frame': [least_squares_sums([(zi, s) for zi, s in zip(z, component_series)])],
                       'window': [least_squares_sums([(zi[WINDOW_SOURCES], s[window_targets(tau)])
                                                      for zi, s in zip(z, component_series)])
                                  for tau in WINDOW_OFFSETS]}
        if component == 'population':
            target_fits['clip_mean'] = [least_squares_sums([(zi, np.broadcast_to(s.mean(0), s.shape))
                                                            for zi, s in zip(z, component_series)])]
        for target, fits in target_fits.items():
            fraction = 1 - sum(residual for residual, _ in fits) / sum(total for _, total in fits)
            fractions[target].append((target_weights[target], fraction))
        # Fit clip_series' decoders, one per offset, in each of the two versions (series_fraction)
        fractions['clip_series within_clip'].append((weight, series_fraction(z, component_series, False)))
        fractions['clip_series zero_padded'].append((weight, series_fraction(z, component_series, True)))
    # Check that each target's fraction kept is the weighted sum of its components' fractions, and at most 1 up to
    # rounding
    for target in kept:
        expected = sum(weight * fraction for weight, fraction in fractions[target])
        assert abs(kept[target] - expected) < TOLERANCE, (bank, target, kept[target], expected)
        assert kept[target] <= 1 + KEPT_EXCESS_TOLERANCE, (bank, target, kept[target])


def series_fraction(z, series, zero_padded):
    """
    fraction = series_fraction(z, series, zero_padded)
    Computes the clip_series target's fraction kept by least squares, for one component: the mean, over the offsets
    tau of CLIP_SERIES_OFFSETS, of each offset's fraction. Each offset has one decoder (least_squares_sums) of
    s(t + tau) from z(t), fit over every series of the component; the sums below also run over every series of the
    component.
    - zero_padded False (the within_clip version): the decoder is fit over the frame pairs with both t and t + tau
      inside the clip. The offset's fraction is 1 - residual / total, with total the sum of |s(t + tau)|^2 over those
      pairs.
    - zero_padded True (the zero_padded version): the series are taken as 0 beyond the clip. The decoder maps z(t) at
      every frame t of the clip to s(t + tau), which is 0 when t + tau is outside the clip. The target frames whose
      source frame (the target frame minus tau) is outside the clip are missed, and missed is the sum of their
      |s|^2. The offset's fraction is 1 - (residual + missed) / total, with total the sum of |s|^2 over the whole
      clip.
    Inputs:
    z: each series' embedding dims, its filtered inputs @ the component's projection; list of (CLIP_LENGTH, k)
      float64 arrays, k the number of projection vectors
    series: the component's series s, in the order of z; list of (CLIP_LENGTH, d_state) float64 arrays
    zero_padded: which clip_series version to compute: False for within_clip, True for zero_padded; bool
    Outputs:
    fraction: the mean over offsets of each offset's fraction kept; float
    """
    fractions = []
    for tau in CLIP_SERIES_OFFSETS:
        sources, targets = clip_series_pairs(tau)
        # Fit the within_clip version's decoder over the frame pairs with both frames inside the clip
        if not zero_padded:
            residual, total = least_squares_sums([(zi[sources], s[targets]) for zi, s in zip(z, series)])
            fractions.append(1 - residual / total)
            continue
        # Fit the zero_padded version's decoder from z(t) at every frame t of the clip to s(t + tau), with s 0
        # beyond the clip; the target frames whose source frame is outside the clip count as missed
        padded = [np.zeros_like(s) for s in series]  # the target of each source frame: s(t + tau), 0 outside
        for p, s in zip(padded, series):
            p[sources] = s[targets]
        residual, _ = least_squares_sums([(zi, p) for zi, p in zip(z, padded)])
        # the target frames whose source frame is outside the clip
        outside = slice(0, tau) if tau > 0 else slice(CLIP_LENGTH + tau, CLIP_LENGTH)
        missed = sum((s[outside] ** 2).sum() for s in series)
        total = sum((s ** 2).sum() for s in series)
        fractions.append(1 - (residual + missed) / total)
    return float(np.mean(fractions))


def random_label_moments(n_inputs, rng):
    """
    task_moments = random_label_moments(n_inputs, rng)
    Draws label moments for the released labels of THREE_SLOT_TASKS, each with group-mean features only, in the form
    of ge.label_moments' moments: a random symmetric positive-definite input covariance S, and an input-label
    covariance c = S v in a random direction v, scaled so that c^T S^-1 c = LABEL_R2_BOUND. The R^2 of any linear head
    of the inputs is then at most LABEL_R2_BOUND, below 1, as it is for the moments of a +-1 label of variance 1.
    Inputs:
    n_inputs: the number of filtered inputs per frame, D; int
    rng: the random generator; numpy.random.Generator
    Outputs:
    task_moments: each label's moments; dict {task: {'S': (D, D) float64 array, 'c': (D,) float64 array}}
    """
    task_moments = {}
    for task in THREE_SLOT_TASKS:
        factor = rng.standard_normal((n_inputs, n_inputs))
        S = factor @ factor.T / n_inputs + np.eye(n_inputs)  # (D, D)
        v = rng.standard_normal(n_inputs)  # (D,)
        task_moments[task] = {'S': S, 'c': S @ v * np.sqrt(LABEL_R2_BOUND / (v @ S @ v))}
    return task_moments


def test_three_slots_without_deviation_dims():
    """
    test_three_slots_without_deviation_dims()
    Checks the statistics, the loss, the fit and the embedding on a dataset of 3 animal slots (THREE_SLOT_DATASET)
    with 0 dims per animal, whose embedding is its THREE_SLOT_EMBEDDING_DIMS group-mean dims, on synthetic_states with
    3 slots, for the bank THREE_SLOT_BANK:
    - ge.reconstruction_moments' statistics against explicit sums (check_moments);
    - ge.exact_problem's fractions kept against explicit least squares (check_loss), at random group-mean projections
      without deviation projection vectors: the deviation component keeps 0 of every target, so each target's fraction
      kept is omega_s times the group mean's own (clip_mean: the group mean's own);
    - ge.fit_setting with 0 dims per animal and lambda THREE_SLOT_LAMBDA (labels THREE_SLOT_TASKS with random label
      moments, random_label_moments): the mapping's projections have shapes (D, THREE_SLOT_EMBEDDING_DIMS) and (D, 0),
      the fractions kept of the projections used are valid, and the fit's group-mean projection passes check_loss;
    - ge.embed gives, at every frame, the filtered inputs of the clip's group mean minus the mapping's overall group
      mean, times the group-mean projection (relative error below FLOAT32_TOLERANCE), and nothing else;
    - ge.layout_permute gives None for that layout (no augmented probes);
    - ge.check_setting refuses 0 dims per animal with a positive lambda when the dataset has a released label about one
      animal (FLY_DATASET), and dims per animal that leave the group mean no dims.
    Raises AssertionError at the first check that fails.
    """
    dataset = THREE_SLOT_DATASET
    hidden_states = synthetic_states(n_slots=dataset['n_slots'], full_animals=THREE_SLOT_FULL_ANIMALS)
    rng = np.random.default_rng(SEED)
    kernel, has_clip_mean_input = ge.bank_inputs(THREE_SLOT_BANK)
    # Check the statistics against explicit sums, and the loss at random group-mean projections and no deviation
    # projection vectors against explicit least squares
    moments, series, inputs = check_moments(hidden_states, kernel, has_clip_mean_input, THREE_SLOT_TIMESCALES,
                                            THREE_SLOT_BANK)
    n_inputs = len(moments['population']['sigma'])
    feature_slots = {task: None for task in THREE_SLOT_TASKS}
    no_deviation_vectors = np.zeros((n_inputs, 0))
    random_projections = {'population': rng.standard_normal((n_inputs, MAX_GROUP_MEAN_VECTORS)),
                          'deviation': no_deviation_vectors}
    check_loss(moments, series, inputs, random_projections, THREE_SLOT_BANK, has_clip_mean_input,
               THREE_SLOT_TIMESCALES, feature_slots)
    # Fit the setting with 0 dims per animal, from the statistics (UserTrain's taken as those of the same data) and
    # random label moments, and check the mapping's shapes, the validity of the fractions kept, and the loss at the
    # fitted projections
    user_moments, center, _ = ge.reconstruction_moments(hidden_states, kernel, has_clip_mean_input, DEVICE,
                                                        THREE_SLOT_TIMESCALES,
                                                        exact_series=False, batch_size=STATS_BATCH_SIZE)
    stats = {'eval': {'population_mean': center, **moments}, 'user': {'population_mean': center, **user_moments},
             'task': random_label_moments(n_inputs, rng)}
    kept_directions, reduced = ge.drop_nonvarying_directions(stats, feature_slots)
    weights = {target: 1 / len(ge.TARGETS) for target in ge.TARGETS}
    maps, fit_result = ge.fit_setting(reduced, kept_directions, weights, 0, THREE_SLOT_LAMBDA, 0.1, FIT_ROUNDS,
                                      FIT_MAX_ITER, DEVICE, dataset, THREE_SLOT_TIMESCALES, feature_slots,
                                      GROUP_WEIGHT)
    assert maps['population_directions'].shape == (n_inputs, THREE_SLOT_EMBEDDING_DIMS), maps['population_directions']
    assert maps['deviation_directions'].shape == (n_inputs, 0), maps['deviation_directions'].shape
    assert fit_result[fit_result['used']]['valid'], fit_result
    fitted_projections = {'population': maps['population_directions'].astype(np.float64),
                          'deviation': no_deviation_vectors}
    check_loss(moments, series, inputs, fitted_projections, THREE_SLOT_BANK, has_clip_mean_input,
               THREE_SLOT_TIMESCALES, feature_slots)
    # Embed the data file, and check each clip's dims against the filtered inputs of its centered group mean times
    # the group-mean projection
    embedding = ge.embed(hidden_states, maps, kernel, DEVICE, dataset, has_clip_mean_input)[DATA_FILE]
    assert embedding.shape == (N_CLIPS * CLIP_LENGTH, THREE_SLOT_EMBEDDING_DIMS), embedding.shape
    # each clip's group mean minus explicit_series' center, the overall group mean
    group_means, explicit_center = explicit_series(hidden_states)
    for clip, centered in enumerate(group_means['population']):
        # the clip's group mean minus the mapping's overall group mean; (CLIP_LENGTH, D_STATE)
        group_mean = centered + explicit_center - maps['population_mean']
        expected = explicit_inputs(group_mean, kernel, has_clip_mean_input) @ maps['population_directions']
        error = relative_error(embedding[clip * CLIP_LENGTH:(clip + 1) * CLIP_LENGTH], expected)
        assert error < FLOAT32_TOLERANCE, (clip, error)
    # Check that the layout without per-animal blocks has no animal permutation
    layout = {'shared_dims': THREE_SLOT_EMBEDDING_DIMS, 'dims_per_animal': 0}
    assert ge.layout_permute(embedding, layout, dataset['n_slots'], DEVICE) is None
    # Check check_setting's refusals: 0 dims per animal with a positive lambda and a released label about one animal,
    # and dims per animal that leave the group mean no dims
    for dims_per_animal, lam, refusing_dataset in [(0, 0.5, FLY_DATASET), (2, 0.0, dataset)]:
        try:
            ge.check_setting(dims_per_animal, lam, refusing_dataset)
        except ValueError:
            continue
        raise AssertionError(f'check_setting accepted {dims_per_animal} dims per animal with lambda {lam}')
    ge.check_setting(0, 0.0, FLY_DATASET)


def test_parse_setting_name():
    """
    test_parse_setting_name()
    Checks that ge.parse_setting_name reads back the parameters that ge.setting_name writes for the fly dataset, for
    settings with and without a group suffix, with both clip_series paddings, and with weights written in exponent
    notation. The weights read back must be the written ones rounded to 3 significant digits, and lambda and the group
    weight the written ones. Also checks that names that setting_name does not make for the fly dataset give None: a
    name of another number of shared dims (with the dataset; without it, that name's number of shared dims is not
    checked) and a non-setting name. Raises AssertionError at the first check that fails.
    """
    # Use settings without and with a group suffix, with both clip_series paddings, and with weights that '.3g'
    # writes in exponent notation (1e-05)
    settings = [
        {'dims_per_animal': 12, 'lambda': 0.5, 'bank': 'win15_clipmean', 'weights': [0.4, 0.2, 0.4, 0.0],
         'group_weight': ge.DEFAULT_GROUP_WEIGHT, 'padding': 'within_clip'},
        {'dims_per_animal': 20, 'lambda': 0.25, 'bank': 'win1_seqbumps150', 'weights': [0.0, 1 / 3, 1 / 3, 1 / 3],
         'group_weight': 0.75, 'padding': 'zero_padded'},
        {'dims_per_animal': 4, 'lambda': 1e-5, 'bank': 'win1', 'weights': [1 - 2e-5, 1e-5, 1e-5, 0.0],
         'group_weight': 0.1, 'padding': 'within_clip'},
    ]
    # Write each setting's name and read it back, with and without the dataset; the weights read back are the written
    # ones rounded to 3 significant digits, as the name holds them
    for setting in settings:
        weights = dict(zip(ge.TARGETS, setting['weights']))
        name = ge.setting_name(setting['dims_per_animal'], setting['lambda'], setting['bank'], weights, FLY_DATASET,
                               group_weight=setting['group_weight'], padding=setting['padding'])
        expected = {**setting, 'weights': {t: float(f'{w:.3g}') for t, w in weights.items()}}
        for parsed in (ge.parse_setting_name(name, FLY_DATASET), ge.parse_setting_name(name)):
            assert parsed == expected, (name, parsed, expected)
    # Check that the fly names keep their form, and that names that setting_name does not make read as None
    assert ge.setting_name(12, 0.5, 'win15_clipmean', dict(zip(ge.TARGETS, [0.4, 0.2, 0.4, 0.0])),
                           FLY_DATASET) == 'shared136_perfly12_lambda0.5_win15_clipmean_rec0.4-0.2-0.4-0'
    other_shared_dims = 'shared100_perfly12_lambda0.5_win15_rec1-0-0-0'  # 100 != 256 - 120
    assert ge.parse_setting_name(other_shared_dims, FLY_DATASET) is None
    assert ge.parse_setting_name(other_shared_dims)['dims_per_animal'] == 12
    assert ge.parse_setting_name('eval_test1') is None


def write_json(path, contents):
    """
    write_json(path, contents)
    Writes contents to path as JSON, creating the path's directory if needed.
    Inputs:
    path: the file to write; str
    contents: the object to write; anything json.dump accepts
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(contents, f)


def expect_error(function, error_type, *words):
    """
    expect_error(function, error_type, *words)
    Checks that calling function raises error_type, with each of words in its message or in what it writes to
    stderr (where argparse writes a usage error's message before it raises SystemExit); stderr is captured, not
    shown. Raises AssertionError if it raises nothing, and if a word is missing from both.
    Inputs:
    function: the function to call, without arguments
    error_type: the exception class expected (e.g. ValueError, SystemExit)
    words: the strings that the error's message or stderr must contain; str each
    """
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr):
            function()
    except error_type as error:
        message = f'{error}\n{stderr.getvalue()}'
        for word in words:
            assert word in message, (word, message)
        return
    raise AssertionError(f'no {error_type.__name__} raised')


def test_parse_bank_name():
    """
    test_parse_bank_name()
    Checks ge.parse_bank_name, and the filters that ge.bank_inputs builds from a bank's name, against the filters
    written out here:
    - win1: frame t alone; win15: the single frames t - 7 .. t + 7, one filter each;
    - win1_seqbumps150: frame t, then BUMPS_PER_SIDE bumps over the past, then as many over the future; bump j
      (1 .. 6) on side s (-1, then 1) has the taps s u for u = 1 .. 150 with a positive raised-cosine weight
      0.5 (1 + cos(pi d)), d = (log(1 + u) - j c) / c and |d| < 1, c = log(151) / 7, the weights normalized to sum 1
      (the weights within BUMP_WEIGHT_TOLERANCE);
    - each of them with _clipmean: the same tap filters, with the clip-mean filter;
    - win5_seqbumps30, not a fly bank: 5 single frames and 6 bumps on each side reaching at most 30 frames;
    - names not of the form win<W>[_seqbumps<R>][_clipmean], W odd and at least 1 and R at least 1, raise ValueError.
    Raises AssertionError at the first check that fails.
    """
    spacing = np.log1p(150) / 7  # c: the bumps' spacing in log(1 + u) for win1_seqbumps150
    # the fly tap banks' filters written out, each a list of {offset: weight} dicts
    expected_filters = {'win1': [{0: 1.0}], 'win15': [{u: 1.0} for u in range(-7, 8)], 'win1_seqbumps150': [{0: 1.0}]}
    for side in (-1, 1):
        for j in range(1, ge.BUMPS_PER_SIDE + 1):
            weights = {}
            for u in range(1, 151):
                distance = (np.log1p(u) - j * spacing) / spacing
                weight = 0.5 * (1 + np.cos(np.pi * distance)) if abs(distance) < 1 else 0.0
                if weight > 0:
                    weights[side * u] = weight
            total = sum(weights.values())
            expected_filters['win1_seqbumps150'].append({offset: w / total for offset, w in weights.items()})
    # Check each fly bank's parsed definition and the kernel that bank_inputs builds from it, with and without the
    # clip-mean filter
    for tap_bank, filters in expected_filters.items():
        for name, clip_mean in ((tap_bank, False), (tap_bank + ge.CLIP_MEAN_SUFFIX, True)):
            definition = ge.parse_bank_name(name)
            assert definition['clip_mean'] == clip_mean, (name, definition)
            kernel, has_clip_mean_input = ge.bank_inputs(name)
            assert has_clip_mean_input == clip_mean and len(kernel) == len(filters), (name, kernel.shape)
            reach = (kernel.shape[1] - 1) // 2
            for row, weights in zip(kernel, filters):
                expected_row = np.zeros(2 * reach + 1)
                for offset, weight in weights.items():
                    expected_row[offset + reach] = weight
                assert np.abs(row - expected_row).max() < BUMP_WEIGHT_TOLERANCE, name
    # Check a bank that is not a fly bank: its definition and its filters' number and reach
    definition = ge.parse_bank_name('win5_seqbumps30')
    assert definition == {'single_frames_each_side': 2, 'bumps_per_side': ge.BUMPS_PER_SIDE, 'bump_reach': 30,
                          'clip_mean': False}, definition
    bank = ge.filter_bank(definition)
    assert len(bank) == 5 + 2 * ge.BUMPS_PER_SIDE, len(bank)
    assert max(int(np.abs(offsets).max()) for offsets, _ in bank) <= 30
    # Check that names of another form raise ValueError
    for name in ['win2', 'win0', 'win01', 'win', 'win15_seqbumps0', 'win15_seqbumps', 'win15_clipmean_seqbumps150',
                 'win15_clipmean_clipmean', 'win15_extra', 'seqbumps150']:
        expect_error(lambda: ge.parse_bank_name(name), ValueError, name)


def test_configs():
    """
    test_configs()
    Checks ge.load_dataset, ge.target_timescales, ge.load_run_config and ge.parse_command_line on config files
    written to a temporary directory:
    - load_dataset makes a relative file path relative to data_dir, keeps an absolute one and a null tasks_file, and
      derives n_blocks; a dataset config with a key it does not know (such as 'banks') raises ValueError;
    - target_timescales derives the clip_series blocks, and refuses a window_half too large for the clip length and a
      clip_series_step that does not divide it;
    - load_run_config finds the dataset config relative to the run config's directory, makes a relative hidden_states
      relative to results_dir, keeps an absolute one, and converts a float option's integers to float;
    - an unknown key and an option value of the wrong form make load_run_config raise ValueError naming the key and
      the file;
    - fit's --label_ridge comes from, in increasing precedence, its default, the run config and the command line
      (parse_command_line); fit's --hidden_states, --window_half and --clip_series_step come from the run config, and
      --banks from its built-in default; without the run config's timescales, fit takes their defaults (150 and 100)
      or the command line's; fit without --config, with a bad bank name, or with a bank reaching beyond --window_half
      is a usage error (SystemExit); score takes neither the run config's hidden_states nor its timescales (fit
      options);
    - score --mapping takes the dataset that the mapping's summary.json records, or the run config's with --config;
      a summary.json that records no dataset, without --config, is a usage error.
    Raises AssertionError at the first check that fails.
    """
    with tempfile.TemporaryDirectory() as directory:
        # Write a dataset config with relative, absolute and null file paths, and one with a key it does not know
        data_dir, labels_file = os.path.join(directory, 'data'), os.path.join(directory, 'elsewhere', 'labels.npy')
        dataset_values = {
            'description': 'a test dataset', 'data_dir': data_dir, 'sequence_id_key': 'ids', 'n_slots': 3,
            'clip_length': 1000, 'embedding_dims': 32, 'released_labels_file': 'released.npy',
            'released_label_slots': {}, 'labels_file': labels_file, 'splits_file': 'splits.json', 'tasks_file': None,
            'category_columns': {'Group': ['a', 'b']}, 'excluded_from_averages': [], 'presence_task': None,
            'per_animal_task_pattern': None}
        dataset_path = os.path.join(directory, 'dataset.json')
        write_json(dataset_path, dataset_values)
        unknown_dataset_key_path = os.path.join(directory, 'dataset_with_banks.json')
        write_json(unknown_dataset_key_path, {**dataset_values, 'banks': {'win1': {'single_frames_each_side': 0}}})
        # Check load_dataset's paths and derived values, its refusal of an unknown key, and target_timescales
        dataset = ge.load_dataset(dataset_path)
        assert dataset['released_labels_file'] == os.path.join(data_dir, 'released.npy'), dataset
        assert dataset['splits_file'] == os.path.join(data_dir, 'splits.json'), dataset
        assert dataset['labels_file'] == labels_file and dataset['tasks_file'] is None, dataset
        assert dataset['n_blocks'] == 2, dataset
        expect_error(lambda: ge.load_dataset(unknown_dataset_key_path), ValueError, unknown_dataset_key_path, 'banks')
        assert ge.target_timescales(dataset, 150, 100)['clip_series_blocks'] == 10
        expect_error(lambda: ge.target_timescales(dataset, 500, 100), ValueError, 'window_half')
        expect_error(lambda: ge.target_timescales(dataset, 150, 300), ValueError, 'clip_series_step 300')
        # Write run configs in a subdirectory: one with a relative hidden_states, timescales other than the defaults and
        # a run value of --label_ridge; one with an absolute hidden_states and no --label_ridge; one without the
        # timescales; and two with a problem
        results_dir = os.path.join(directory, 'results')
        run_values = {'description': 'a test run', 'dataset': os.path.join('..', 'dataset.json'),
                      'results_dir': results_dir, 'hidden_states': 'hidden', 'label_ridge': 0.3, 'lambdas': [0, 0.5],
                      'layer': 6, 'window_half': 200, 'clip_series_step': 125}
        runs_dir = os.path.join(directory, 'runs')
        run_path, other_run_path = os.path.join(runs_dir, 'run.json'), os.path.join(runs_dir, 'other.json')
        write_json(run_path, run_values)
        absolute_hidden_states = os.path.join(directory, 'other_hidden')
        write_json(other_run_path, {**{key: value for key, value in run_values.items() if key != 'label_ridge'},
                                    'hidden_states': absolute_hidden_states})
        no_timescales_path = os.path.join(runs_dir, 'no_timescales.json')
        write_json(no_timescales_path, {key: value for key, value in run_values.items()
                                        if key not in ('window_half', 'clip_series_step')})
        unknown_key_path = os.path.join(runs_dir, 'unknown.json')
        bad_value_path = os.path.join(directory, 'bad.json')  # in the dataset config's directory
        write_json(unknown_key_path, {**run_values, 'lambda': 0.5})
        write_json(bad_value_path, {**run_values, 'dataset': 'dataset.json', 'lambdas': 0.5})
        # Check load_run_config's paths and values, and its refusals
        loaded, run_dataset = ge.load_run_config(run_path)
        assert run_dataset['config_file'] == dataset_path, run_dataset['config_file']
        assert loaded['hidden_states'] == os.path.join(results_dir, 'hidden'), loaded
        assert loaded['results_dir'] == results_dir and loaded['layer'] == 6, loaded
        assert loaded['window_half'] == 200 and loaded['clip_series_step'] == 125, loaded
        assert loaded['lambdas'] == [0.0, 0.5] and all(isinstance(lam, float) for lam in loaded['lambdas']), loaded
        assert 'description' not in loaded and 'dataset' not in loaded, loaded
        assert ge.load_run_config(other_run_path)[0]['hidden_states'] == absolute_hidden_states
        expect_error(lambda: ge.load_run_config(unknown_key_path), ValueError, unknown_key_path, "'lambda'")
        expect_error(lambda: ge.load_run_config(bad_value_path), ValueError, bad_value_path, 'lambdas')
        # Check the precedence of --label_ridge's values: the default (other run config), the run config, the
        # command line; and where --hidden_states, the timescales and --banks come from
        fit_dir = os.path.join(directory, 'fit')
        args, _ = ge.parse_command_line(['fit', '--config', other_run_path, '--fit_dir', fit_dir])
        assert args.label_ridge == 0.1, args.label_ridge
        args, parsed_dataset = ge.parse_command_line(['fit', '--config', run_path, '--fit_dir', fit_dir])
        assert args.label_ridge == 0.3 and args.lambdas == [0.0, 0.5] and args.layer == 6, args
        assert args.window_half == 200 and args.clip_series_step == 125, args
        assert args.hidden_states == os.path.join(results_dir, 'hidden'), args.hidden_states
        assert args.banks == ['win1_clipmean', 'win15_clipmean', 'win1_seqbumps150_clipmean'], args.banks
        assert parsed_dataset['config_file'] == dataset_path
        args, _ = ge.parse_command_line(['fit', '--config', run_path, '--fit_dir', fit_dir, '--label_ridge', '0.7'])
        assert args.label_ridge == 0.7, args.label_ridge
        # Check fit's timescales without the run config's: the defaults, or the command line's
        args, _ = ge.parse_command_line(['fit', '--config', no_timescales_path, '--fit_dir', fit_dir])
        assert args.window_half == 150 and args.clip_series_step == 100, args
        args, _ = ge.parse_command_line(['fit', '--config', no_timescales_path, '--fit_dir', fit_dir,
                                         '--window_half', '250', '--clip_series_step', '50'])
        assert args.window_half == 250 and args.clip_series_step == 50, args
        # Check fit's usage errors: without --config, with a bad bank name, and with a bank that reaches beyond
        # --window_half (200 frames in the run config)
        expect_error(lambda: ge.parse_command_line(['fit', '--fit_dir', fit_dir]), SystemExit, 'needs --config')
        expect_error(lambda: ge.parse_command_line(['fit', '--config', run_path, '--fit_dir', fit_dir,
                                                    '--banks', 'win2']), SystemExit, 'win2')
        expect_error(lambda: ge.parse_command_line(['fit', '--config', run_path, '--fit_dir', fit_dir,
                                                    '--banks', 'win1', 'win501']), SystemExit, 'win501',
                     '--window_half')
        # Check that score takes neither the run config's hidden_states nor its timescales
        args, _ = ge.parse_command_line(['score', '--config', run_path, '--embedding', 'embedding.npy', '--out_dir',
                                         os.path.join(directory, 'scores')])
        assert args.hidden_states is None, args.hidden_states
        assert not hasattr(args, 'window_half') and not hasattr(args, 'clip_series_step'), args
        # Check score --mapping's dataset: the one that the mapping's summary.json records, the run config's when
        # --config is given, and a usage error for a summary.json that records none
        mapping_dir, old_mapping_dir = os.path.join(directory, 'mapping'), os.path.join(directory, 'old_mapping')
        write_json(os.path.join(mapping_dir, ge.SUMMARY_FILE), {'dataset': ge.dataset_config_values(dataset)})
        write_json(os.path.join(old_mapping_dir, ge.SUMMARY_FILE), {'layer': 5})
        _, recorded = ge.parse_command_line(['score', '--mapping', mapping_dir])
        assert ge.dataset_config_values(recorded) == ge.dataset_config_values(dataset)
        other_dataset_path = os.path.join(directory, 'other_dataset.json')
        write_json(other_dataset_path, {**dataset_values, 'clip_length': 2000})
        write_json(other_run_path, {**run_values, 'dataset': os.path.join('..', 'other_dataset.json')})
        _, overriding = ge.parse_command_line(['score', '--config', other_run_path, '--mapping', mapping_dir])
        assert overriding['config_file'] == other_dataset_path and overriding['clip_length'] == 2000, overriding
        expect_error(lambda: ge.parse_command_line(['score', '--mapping', old_mapping_dir]), SystemExit,
                     'records no dataset', '--config')


if __name__ == '__main__':
    for test in (test_parse_bank_name, test_filtered_inputs, test_project_and_filter, test_parse_setting_name,
                 test_configs, test_three_slots_without_deviation_dims, test_moments_and_loss):
        test()
        print(f"{test.__name__}: ok", flush=True)
