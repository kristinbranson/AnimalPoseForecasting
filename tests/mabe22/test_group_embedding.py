"""Checks evaluation/scripts/mabe22/group_embedding.py's statistics and loss against brute-force computations on small
synthetic data. From the repository's root:

    python tests/mabe22/test_group_embedding.py          (or: pytest tests/mabe22/test_group_embedding.py)

CPU only, about 30 seconds. Synthetic clips of the real length (4500 frames, so the window target's 150-frame margins
and the 150-frame bumps are exercised as in the fits) with a small state size d and flies that are present for all or
only part of each clip. Checks:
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
    parse_setting_name      reads back the parameters that setting_name writes into a folder name
"""
import os
import sys

import numpy as np
import torch

# This repository on the path, so that the test runs from any folder
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from evaluation.scripts.mabe22 import group_embedding as ge  # noqa: E402
# used in most of the explicit sums
from evaluation.scripts.mabe22.group_embedding import CLIP_LENGTH, CLIP_SERIES_STEP, WINDOW_HALF  # noqa: E402

D_STATE = 3  # d: the synthetic state size
N_CLIPS = 4
N_SLOTS = 11
SEED = 0
# error allowed between group_embedding.py and the brute-force computations (float64 throughout): relative for the
# filtered inputs and the statistics (relative_error), absolute for the fractions kept (which are at most 1)
TOLERANCE = 1e-8
FLOAT32_TOLERANCE = 1e-5  # relative error allowed in project_and_filter's check, whose arithmetic is float32
KEPT_EXCESS_TOLERANCE = 1e-12  # a fraction kept may exceed 1 by this much (rounding)
GROUP_WEIGHT = 0.3  # omega_s used in the loss checks (not the default, so that the weighting is exercised)
DATA_FILE = 'synthetic'  # the name of the one synthetic data file
STATS_BATCH_SIZE = 3  # series per batch in the statistics checks: several batches, and a partial last one
N_PROJECTION_VECTORS = 4  # projection vectors in project_and_filter's check
# projection vectors in the loss checks: of the group-mean component (at most one per input), and of the deviations
MAX_GROUP_MEAN_VECTORS, N_DEVIATION_VECTORS = 5, 2
DEVICE = torch.device('cpu')
WINDOW_SOURCES = slice(WINDOW_HALF, CLIP_LENGTH - WINDOW_HALF)  # the window target's source frames t in a clip
WINDOW_OFFSETS = range(-WINDOW_HALF, WINDOW_HALF + 1)  # the window target's offsets tau


def synthetic_states():
    """
    hidden_states = synthetic_states()
    Draws synthetic hidden states for one data file of N_CLIPS clips of CLIP_LENGTH frames each, with seed SEED, in the
    form of ge.load_data_file_hidden_states' output. Every slot of every frame has a state, including the slots of
    absent flies. Each state dimension of each slot is the sum of a slow sine drift, with a frequency between 0.0002 and
    0.002 cycles per frame and a random phase, both drawn anew for each clip; Gaussian noise of standard deviation 0.3
    at each frame; and a standard Gaussian offset per (clip, state dimension), the same for every slot and frame of the
    clip. In clip c (counted from 0), the flies in slots 0 to 3 + c (4 + c flies) are present throughout, and the fly in
    slot 4 + c is present at frames 1000 to 2999 of the clip only. That partly present fly enters the group mean only at
    the frames it is present, and it has no deviation series, since explicit_series and ge.reconstruction_moments make
    deviation series only for the slots whose fly_in_clip is True at every frame of a clip.
    Outputs:
    hidden_states: the synthetic data file's hidden states; dict {DATA_FILE: dict}, with
      'hidden': the state of each slot at each frame, the clips one after another; (N_CLIPS * CLIP_LENGTH, N_SLOTS,
        D_STATE) float32 array
      'fly_in_clip': whether each slot has a fly at each frame; (N_CLIPS * CLIP_LENGTH, N_SLOTS) bool array. For the
        partly present fly it differs between frames of a clip, unlike the mask of real data (ge.fill_hidden_states),
        so that the frame-by-frame handling of the mask is checked.
      'cached': whether each slot's state at each frame counts as cached: the same as 'fly_in_clip' (no state is
        filled in); (N_CLIPS * CLIP_LENGTH, N_SLOTS) bool array
      'sequence_ids': one made-up id per clip, 'clip<c>'; list of N_CLIPS str
    """
    rng = np.random.default_rng(SEED)
    t = np.arange(CLIP_LENGTH)[:, None, None]  # (CLIP_LENGTH, 1, 1) frame within the clip
    hidden = np.zeros((N_CLIPS * CLIP_LENGTH, N_SLOTS, D_STATE), np.float32)
    fly_in_clip = np.zeros((N_CLIPS * CLIP_LENGTH, N_SLOTS), bool)
    for clip in range(N_CLIPS):
        rows = slice(clip * CLIP_LENGTH, (clip + 1) * CLIP_LENGTH)
        # Make each state dimension of each slot the sum of a slow sine drift with its own frequency and phase,
        # Gaussian noise at each frame, and an offset per state dimension that every slot and frame of the clip shares
        frequency = rng.uniform(0.0002, 0.002, (1, N_SLOTS, D_STATE))  # cycles per frame
        phase = rng.uniform(0, 2 * np.pi, (1, N_SLOTS, D_STATE))
        drift = np.sin(2 * np.pi * frequency * t + phase)  # (CLIP_LENGTH, 11, d)
        noise = 0.3 * rng.standard_normal((CLIP_LENGTH, N_SLOTS, D_STATE))
        hidden[rows] = drift + noise + rng.standard_normal(D_STATE)  # the offset: (D_STATE,)
        # Make the flies in slots 0 to 3 + clip present at every frame of the clip
        n_flies = 4 + clip
        fly_in_clip[rows, :n_flies] = True
        # a fly present for part of the clip only
        fly_in_clip[clip * CLIP_LENGTH + 1000:clip * CLIP_LENGTH + 3000, n_flies] = True
    return {DATA_FILE: {'hidden': hidden, 'fly_in_clip': fly_in_clip, 'cached': fly_in_clip.copy(),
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
    tau: the offset, a value of ge.CLIP_SERIES_OFFSETS (not 0); int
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
    mean state over the flies present at each frame (the group mean), minus center. The deviation component has one
    series per fly present at every frame of its clip: that fly's state minus the group mean. center is the mean of
    the group mean over every frame of every clip; it is NaN if a frame has no fly present, and every frame of
    synthetic_states has a fly present.
    Inputs:
    hidden_states: the hidden states of one data file, as synthetic_states returns them; dict {DATA_FILE: dict with
      'hidden' (the state of each slot at each frame; (n_frames, N_SLOTS, d_state) float32 array, n_frames a multiple
      of CLIP_LENGTH) and 'fly_in_clip' (whether each slot has a fly at each frame; (n_frames, N_SLOTS) bool array)}
    Outputs:
    series: the series of each component; dict {'population': one series per clip; 'deviation': one series per fly
      present at every frame of its clip, clip by clip and, within a clip, by slot}, each a list of (CLIP_LENGTH,
      d_state) float64 arrays
    center: the group-mean series' center, the mean of the group mean over every frame; (d_state,) float64 array
    """
    hidden, present = hidden_states[DATA_FILE]['hidden'], hidden_states[DATA_FILE]['fly_in_clip']
    means, deviations = [], []
    for clip in range(len(hidden) // CLIP_LENGTH):
        rows = slice(clip * CLIP_LENGTH, (clip + 1) * CLIP_LENGTH)
        # Compute the group mean at each frame, (CLIP_LENGTH, d_state), and each slot's deviation from it,
        # (CLIP_LENGTH, N_SLOTS, d_state); keep a deviation series only for each fly present at every frame of the clip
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
    CLIP_SERIES_OFFSETS are group_embedding.py's. The statistics, by target:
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
    for tau in ge.CLIP_SERIES_OFFSETS:
        sources, targets = clip_series_pairs(tau)
        A_by_offset.append(sum(x[sources].T @ s[targets] for x, s in zip(inputs, series_list)) / n)
        E_by_offset.append(sum((s[targets] ** 2).sum() for s in series_list) / n)
    moments['A_series'], moments['E_series'] = np.stack(A_by_offset), np.array(E_by_offset)
    moments['E_total'] = sum((s ** 2).sum() for s in series_list) / n
    # Compute the closed-form start's clip_series moments M, for the within_clip and zero_padded versions;
    # clip_series' variance T is 1, as its recovered variance is already a fraction
    n_pairs = CLIP_LENGTH - np.abs(ge.CLIP_SERIES_OFFSETS)  # each offset's pairs inside the clip, per series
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
    explicit_inputs for every bank in ge.BANKS, on two random float64 series of CLIP_LENGTH frames and D_STATE
    dimensions, on the CPU. Each series' relative error (relative_error) must be below TOLERANCE; if it is not, raises
    AssertionError with the bank and the error.
    """
    rng = np.random.default_rng(SEED)
    series = rng.standard_normal((2, CLIP_LENGTH, D_STATE))
    for bank in ge.BANKS:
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
    Checks that ge.project_and_filter equals ge.filtered_inputs(series) @ projection, for every bank in ge.BANKS. The
    embedding uses project_and_filter as a shortcut: it first projects the series onto each filter's block of the
    projection, then applies the filter to the projected series. The check uses two random float32 series of
    CLIP_LENGTH frames and D_STATE dimensions and a random projection with N_PROJECTION_VECTORS projection vectors, on
    the CPU. The relative error (relative_error) must be below FLOAT32_TOLERANCE, as the arithmetic is float32; if it
    is not, raises AssertionError with the bank.
    """
    rng = np.random.default_rng(SEED)
    series = torch.as_tensor(rng.standard_normal((2, CLIP_LENGTH, D_STATE)), dtype=torch.float32)
    for bank in ge.BANKS:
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


def test_moments_and_loss():
    """
    test_moments_and_loss()
    Checks ge.reconstruction_moments and ge.exact_problem on synthetic_states, for every bank in ge.BANKS, against
    explicit_series and explicit_moments. The statistics are accumulated STATS_BATCH_SIZE series at a time, so over
    several batches and a partial last one. The checks:
    - the group-mean series' center that ge.reconstruction_moments uses differs from explicit_series' center by a
      relative error (relative_error) below TOLERANCE;
    - the number of series of each component equals explicit_series';
    - each component's statistics have the same keys as explicit_moments', and each value differs from
      explicit_moments' by a relative error below TOLERANCE;
    - the fraction kept in each of ge.exact_problem's reconstruction targets agrees with decoders fit by explicit
      least squares (check_loss);
    - with exact_series=False, each component's statistics have the same keys less ge.CLIP_SERIES_EXACT_KEYS, and
      each value differs from the exact_series=True value by a relative error below TOLERANCE.
    Raises AssertionError, with the bank, component, key or values involved, at the first check that fails.
    """
    hidden_states = synthetic_states()
    series, center = explicit_series(hidden_states)
    rng = np.random.default_rng(SEED)
    for bank in ge.BANKS:
        kernel, has_clip_mean_input = ge.bank_inputs(bank)
        # Compute group_embedding's statistics, STATS_BATCH_SIZE series at a time; check their center and each
        # component's number of series against the explicit ones
        moments, used_center, n_series = ge.reconstruction_moments(hidden_states, kernel, has_clip_mean_input,
                                                                   DEVICE, batch_size=STATS_BATCH_SIZE)
        assert relative_error(used_center, center) < TOLERANCE
        assert n_series == {component: len(s) for component, s in series.items()}, n_series
        # Check each component's statistics against the explicit sums, key by key; only the group-mean component
        # has the clip_mean target
        inputs = {}
        for component in ge.COMPONENT_TARGETS:
            expected, inputs[component] = explicit_moments(series[component], kernel, has_clip_mean_input,
                                                           component == 'population')
            assert set(moments[component]) == set(expected), (sorted(moments[component]), sorted(expected))
            for key, value in expected.items():
                error = relative_error(moments[component][key], value)
                assert error < TOLERANCE, (bank, component, key, error)
        # Check the fractions kept in exact_problem's targets against decoders fit by explicit least squares
        check_loss(moments, series, inputs, rng, bank, has_clip_mean_input)
        # without the exact clip_series sums: the same moments, less CLIP_SERIES_EXACT_KEYS
        moments_without_exact_series, _, _ = ge.reconstruction_moments(hidden_states, kernel, has_clip_mean_input,
                                                                       DEVICE, exact_series=False,
                                                                       batch_size=STATS_BATCH_SIZE)
        for component, values in moments.items():
            expected_keys = set(values) - set(ge.CLIP_SERIES_EXACT_KEYS)
            assert set(moments_without_exact_series[component]) == expected_keys, (bank, component)
            for key, value in moments_without_exact_series[component].items():
                assert relative_error(value, values[key]) < TOLERANCE, (bank, component, key)


def check_loss(moments, series, inputs, rng, bank, has_clip_mean_input):
    """
    check_loss(moments, series, inputs, rng, bank, has_clip_mean_input)
    Checks the fraction kept in each reconstruction target of ge.exact_problem, for each clip_series version
    (ge.CLIP_SERIES_PADDINGS), against decoders fit by explicit least squares (least_squares_sums) on each target's
    (source frame, target frame) pairs. The projections are random, drawn from rng: min(MAX_GROUP_MEAN_VECTORS,
    n_inputs) group-mean projection vectors and N_DEVIATION_VECTORS deviation projection vectors, with n_inputs the
    number of filtered inputs per frame. The loss uses lambda 0 and the group weight omega_s = GROUP_WEIGHT. The label
    terms are not under test: every task gets an identity input covariance S and a zero input-label covariance c.
    Each target's expected fraction kept is the sum over its components of the component's weight times the
    component's fraction of its own variance kept. The component weights: in the frame, window and clip_series
    targets, omega_s for the group mean and 1 - omega_s for the deviations; in the clip_mean target, 1 for the group
    mean, its only component. Each component's fraction comes from decoders of each series' embedding dims,
    z = (the series' filtered inputs) @ (the component's projection), each decoder fit over every series of the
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
    rng: the random generator that draws the projections; numpy.random.Generator
    bank: the bank's name, for the assertion messages; str
    has_clip_mean_input: whether the bank has the clip-mean filter (ge.bank_inputs' clip_mean); bool
    """
    n_inputs = len(moments['population']['sigma'])
    # the label terms are not under test: any valid moments. The aggression head's features are both components'
    # inputs.
    n_features = {task: 2 * n_inputs if task == ge.AGGRESSION else n_inputs for task in ge.TASKS}
    stats = {'eval': moments, 'task': {task: {'S': np.eye(n), 'c': np.zeros(n)} for task, n in n_features.items()}}
    # Weight the targets equally: the fractions kept under test do not depend on the weights
    weights = {t: 1 / len(ge.TARGETS) for t in ge.TARGETS}
    # the random projections W_s and W_f (group_embedding's notation), by component; (n_inputs, k) each
    W = {'population': rng.standard_normal((n_inputs, min(MAX_GROUP_MEAN_VECTORS, n_inputs))),
         'deviation': rng.standard_normal((n_inputs, N_DEVIATION_VECTORS))}
    kept = {}  # each target's fraction kept by exact_problem, clip_series once per version
    for padding in ge.CLIP_SERIES_PADDINGS:
        _, terms = ge.exact_problem(stats, weights, lam=0.0, label_ridge=0.1, device=DEVICE, group_weight=GROUP_WEIGHT,
                                    padding=padding)
        values = terms({component: torch.as_tensor(projection) for component, projection in W.items()})[0]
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
        z = [x @ W[component] for x in inputs[component]]  # each series' embedding dims, (CLIP_LENGTH, k) each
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
        # the component's weight in the targets with both components; clip_mean has the group mean only, weight 1
        weight = GROUP_WEIGHT if component == 'population' else 1 - GROUP_WEIGHT
        for target, fits in target_fits.items():
            fraction = 1 - sum(residual for residual, _ in fits) / sum(total for _, total in fits)
            fractions[target].append((1 if target == 'clip_mean' else weight, fraction))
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
    tau of ge.CLIP_SERIES_OFFSETS, of each offset's fraction. Each offset has one decoder (least_squares_sums) of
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
    for tau in ge.CLIP_SERIES_OFFSETS:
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


def test_parse_setting_name():
    """
    test_parse_setting_name()
    Checks that ge.parse_setting_name reads back the parameters that ge.setting_name writes, for settings with and
    without a group suffix, with both clip_series paddings, and with weights written in exponent notation. The weights
    read back must be the written ones rounded to 3 significant digits, and lambda and the group weight the written
    ones. Also checks that names that setting_name does not make (another number of shared dims, a non-setting name)
    give None. Raises AssertionError at the first check that fails.
    """
    # Use settings without and with a group suffix, with both clip_series paddings, and with weights that '.3g'
    # writes in exponent notation (1e-05)
    settings = [
        {'dims_per_fly': 12, 'lambda': 0.5, 'bank': 'win15_clipmean', 'weights': [0.4, 0.2, 0.4, 0.0],
         'group_weight': ge.DEFAULT_GROUP_WEIGHT, 'padding': 'within_clip'},
        {'dims_per_fly': 20, 'lambda': 0.25, 'bank': 'win1_seqbumps150', 'weights': [0.0, 1 / 3, 1 / 3, 1 / 3],
         'group_weight': 0.75, 'padding': 'zero_padded'},
        {'dims_per_fly': 4, 'lambda': 1e-5, 'bank': 'win1', 'weights': [1 - 2e-5, 1e-5, 1e-5, 0.0],
         'group_weight': 0.1, 'padding': 'within_clip'},
    ]
    # Write each setting's name and read it back; the weights read back are the written ones rounded to 3
    # significant digits, as the name holds them
    for setting in settings:
        weights = dict(zip(ge.TARGETS, setting['weights']))
        name = ge.setting_name(setting['dims_per_fly'], setting['lambda'], setting['bank'], weights,
                               group_weight=setting['group_weight'], padding=setting['padding'])
        parsed = ge.parse_setting_name(name)
        expected = {**setting, 'weights': {t: float(f'{w:.3g}') for t, w in weights.items()}}
        assert parsed == expected, (name, parsed, expected)
    # Check that names that setting_name does not make read as None
    assert ge.parse_setting_name('shared100_perfly12_lambda0.5_win15_rec1-0-0-0') is None  # 100 != 256 - 120
    assert ge.parse_setting_name('eval_test1') is None


if __name__ == '__main__':
    for test in (test_filtered_inputs, test_project_and_filter, test_parse_setting_name, test_moments_and_loss):
        test()
        print(f"{test.__name__}: ok", flush=True)
