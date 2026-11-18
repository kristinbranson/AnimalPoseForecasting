"""Converts the MABe22 mouse triplet keypoints to the .npz files APF trains on.

The MABe22 data (https://data.caltech.edu/records/rdsa8-rde65) has four keypoint files, from two
challenges: mouse_user_train.npy and mouse_submission_keypoints.npy, which have videos, and
mouse_triplet_train.npy and mouse_triplet_test.npy, which are pose only.  Each holds one-minute sequences
of three mice, 1800 frames at 30 Hz, as (frame, mouse, keypoint, (y, x)) int pixels.  The pixels are
in a 512 x 512 frame in the files with videos, and in the camera's 800 x 800 frame in the pose-only
files (IN_FILE_FRAME_SIZES_PX).  Missing keypoints are (0, 0).

This pools the sequences of all four files and drops all-zero and duplicate sequences.  It splits those
from the files given by --split-files, by default the two pose-only files (DEFAULT_SPLIT_FILE_NAMES), at
random into train, val and test sets, by sequence.  The others are only used to estimate the arenas.  For
each sequence and mouse, it:
- marks keypoints that are (0, 0) or outside the frame as missing,
- scales the pose-only files' pixels to the 512 x 512 frame,
- with --remove-outliers, marks as missing each keypoint that is more than OUTLIER_MAX_DEVIATION_CM from its
  median over OUTLIER_HALF_WINDOW_N_FRAMES frames on either side, relative to the body (a Hampel filter;
  remove_outliers_bang), if the next step can fill it in,
- fills gaps of up to MAX_GAP_N_FRAMES frames in each keypoint by linear interpolation, if the keypoint
  moves no more than MAX_STEP_PX across the gap, but with --max-wmd-fill-n-frames N, not gaps that overlap a
  whole-mouse dropout (WMD, a run of frames with all of the mouse's keypoints missing) longer than N frames,
- counts a frame as tracked if all the mouse's keypoints are then present,
- starts a new track where the center keypoint jumps more than MAX_STEP_PX in one frame, which is faster
  than a mouse runs, so is an identity swap or a tracking error, or where the heading, from the tail base
  to the neck, turns more than MAX_TURN_RAD in one frame, which is a pose flip, and
- converts pixels to cm about the frame's center (mousellm.config).
Then it estimates each sequence's arena, the axis-aligned box of its walls (mousellm/arena.py), from all
the sequences, since the camera placements are found from the videos.

The output files have the fields apf.data.load_raw_npz_data reads.  'ids' numbers each track: a run of
tracked frames of one mouse with no jumps.  It is -1 for untracked frames, whose keypoints are NaN.
'videoidx' is the sequence's index in the file, and 'frames' the frame within the sequence.
'arenabounds' is the arena at each frame, (x0, x1, y0, y1) in cm.  There are no categories.  The files
also have 'seqnames' and 'seqsourcefiles', the MABe22 name and file of each sequence, by videoidx.  A JSON
file, splits.json, lists the sequences in each split, with their arena placements, and the placements' arenas,
and records the settings, the command line, and the version of the code (apf.code_version) that made them.

Run it as python -m mousellm.convert_mabe22.
"""
import argparse
import hashlib
import json
import logging
import os
import sys
import warnings

import numpy as np

from apf.code_version import code_version, describe_code_version
from mousellm import arena
from mousellm.config import CM_PER_PX, FRAME_SIZE_PX, ORIGIN_PX, keypointnames, kpheading_back, kpheading_front, kporigin

LOG = logging.getLogger('mousellm.convert_mabe22')

DEFAULT_IN_DIR_PATH = '/nrs/branson/AnimalPoseForecasting/mabe22-mouse'
DEFAULT_OUT_DIR_PATH = '/nrs/branson/AnimalPoseForecasting/mabe22-mouse-apf-ready-v3'
# The size of the frame each file's keypoint pixels are in
IN_FILE_FRAME_SIZES_PX = {'mouse_user_train.npy': 512, 'mouse_submission_keypoints.npy': 512,
                          'mouse_triplet_train.npy': 800, 'mouse_triplet_test.npy': 800}
IN_FILE_NAMES = list(IN_FILE_FRAME_SIZES_PX)
# The files whose sequences are split into train, val and test by default: the pose-only ones
DEFAULT_SPLIT_FILE_NAMES = ['mouse_triplet_train.npy', 'mouse_triplet_test.npy']
SPLIT_NAMES = ['train', 'val', 'test']
SPLIT_FRACTIONS = [.8, .1, .1]

# Longest keypoint gap that is filled by interpolation, in frames
MAX_GAP_N_FRAMES = 5
# Largest believable movement of a keypoint in one frame, in 512-frame pixels: about 4 cm, or 1.2 m/s
MAX_STEP_PX = 30.
# Largest believable turn of the heading in one frame, in radians: 90 degrees, or 2700 degrees/s
MAX_TURN_RAD = np.pi / 2
# Outlier removal (remove_outliers_bang): a keypoint is an outlier if, relative to the body, it is more than
# OUTLIER_MAX_DEVIATION_CM from its median over the OUTLIER_HALF_WINDOW_N_FRAMES frames on either side.  The
# window catches glitches of up to that many frames.  On the pose-only files, 3% of mouse-frames have an
# outlier, half of them the tail tip; with 7 frames on either side, twice as many, more of them real motion.
OUTLIER_HALF_WINDOW_N_FRAMES = 3
OUTLIER_MAX_DEVIATION_CM = 2.
# The body is the median of these keypoints, robust to one of them being off
OUTLIER_BODY_KPNAMES = ['neck', 'center', 'tail_base']


def nan_runs(isnan: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ The [start, end) frames of each run of True in the 1-d bool array isnan. """
    d = np.diff(np.r_[0, isnan.astype(np.int8), 0])
    return np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]


def is_gap_fillable(x: np.ndarray, s: int, e: int, unfillable_maybe: np.ndarray | None = None) -> bool:
    """ Whether fill_short_gaps_bang fills the gap of frames [s, e) in one keypoint's track, x, (n_frames, 2):
    if it is at most MAX_GAP_N_FRAMES frames long, between tracked frames, the keypoint moves at most MAX_STEP_PX
    across it, and none of its frames is unfillable_maybe, (n_frames,) bool, if given. """
    if s == 0 or e == len(x) or e - s > MAX_GAP_N_FRAMES:
        return False
    if unfillable_maybe is not None and unfillable_maybe[s:e].any():
        return False
    return bool(np.linalg.norm(x[e] - x[s - 1]) <= MAX_STEP_PX)


def fill_short_gaps_bang(x: np.ndarray, unfillable_maybe: np.ndarray | None = None) -> int:
    """ Fills the gaps in one keypoint's track, x, (n_frames, 2) with NaNs where missing, that are at most
    MAX_GAP_N_FRAMES frames long, are between tracked frames, across which the keypoint moves at most
    MAX_STEP_PX, and that have no frame that is unfillable_maybe, (n_frames,) bool, if given, by linear
    interpolation, in place.  Returns the number of frames filled. """
    starts, ends = nan_runs(np.isnan(x[:, 0]))
    n_filled = 0
    for s, e in zip(starts, ends):
        if not is_gap_fillable(x, s, e, unfillable_maybe):
            continue
        w = (np.arange(s, e) - (s - 1))[:, None] / (e - (s - 1))
        x[s:e] = (1 - w) * x[s - 1] + w * x[e]
        n_filled += int(e - s)
    return n_filled


def remove_outliers_bang(xy: np.ndarray, unfillable_maybe: np.ndarray | None = None) -> int:
    """ Sets to NaN, in place, each keypoint of xy, (n_frames, n_mice, n_keypoints, 2) 512-frame pixels with
    NaNs where missing, that is more than OUTLIER_MAX_DEVIATION_CM from its median over the
    OUTLIER_HALF_WINDOW_N_FRAMES frames on either side (and itself), with positions relative to the body, the
    median of the OUTLIER_BODY_KPNAMES keypoints.  A window needs more than half its frames present to find
    outliers.  Only outliers that fill_short_gaps_bang can then fill in are removed: one whose gap, with any
    missing frames next to it, would be too long to fill or at an end is kept, since removing it would leave
    the frame untracked and break the track.  unfillable_maybe, (n_frames, n_mice) bool, if given, is passed on
    to fill_short_gaps_bang for each mouse.  Returns the number of keypoints removed. """
    h = OUTLIER_HALF_WINDOW_N_FRAMES
    body_idx = [keypointnames.index(k) for k in OUTLIER_BODY_KPNAMES]
    with warnings.catch_warnings():
        # all-NaN slices, where a mouse or keypoint is missing
        warnings.simplefilter('ignore', category=RuntimeWarning)
        body = np.nanmedian(xy[:, :, body_idx], axis=2, keepdims=True)         # (n_frames, n_mice, 1, 2)
        rel = xy - body
        padded = np.pad(rel, ((h, h), (0, 0), (0, 0), (0, 0)), constant_values=np.nan)
        windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * h + 1, axis=0)  # (..., 2, 2h + 1)
        med = np.nanmedian(windows, axis=-1)
        n_present = (~np.isnan(windows[..., 0, :])).sum(axis=-1)               # (n_frames, n_mice, n_kp)
    dev = np.linalg.norm(rel - med, axis=-1)
    isoutlier = (dev > OUTLIER_MAX_DEVIATION_CM / CM_PER_PX) & (n_present > h)
    n_frames, n_mice, n_kpts, _ = xy.shape
    n_removed = 0
    for m, k in zip(*np.nonzero(isoutlier.any(axis=0))):
        x = xy[:, m, k]
        isnan = np.isnan(x[:, 0]) | isoutlier[:, m, k]
        for s, e in zip(*nan_runs(isnan)):
            if not isoutlier[s:e, m, k].any():
                continue
            if not is_gap_fillable(x, s, e, None if unfillable_maybe is None else unfillable_maybe[:, m]):
                continue
            x[s:e][isoutlier[s:e, m, k]] = np.nan
            n_removed += int(isoutlier[s:e, m, k].sum())
    return n_removed


def long_wmd_frames(missing: np.ndarray, max_wmd_fill_n_frames: int) -> np.ndarray:
    """ The frames of whole-mouse dropouts (WMDs) longer than max_wmd_fill_n_frames, (n_frames, n_mice) bool,
    from missing, (n_frames, n_mice, n_keypoints) bool, whether each keypoint is missing. """
    wmd = missing.all(axis=-1)
    out = np.zeros_like(wmd)
    for m in range(wmd.shape[1]):
        for s, e in zip(*nan_runs(wmd[:, m])):
            if e - s > max_wmd_fill_n_frames:
                out[s:e, m] = True
    return out


def clean_sequence(kp: np.ndarray, frame_size_px: int, first_id: int, remove_outliers: bool = False,
                   max_wmd_fill_n_frames_maybe: int | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """ Cleans one MABe22 sequence's keypoints and splits each mouse's frames into tracks.

    Args:
        kp: (n_frames, n_mice, n_keypoints, 2) int keypoints, (y, x) pixels, (0, 0) where missing.
        frame_size_px: the size of the frame kp's pixels are in.
        first_id: the id to give the sequence's first track.
        remove_outliers: whether to remove outlying keypoints (remove_outliers_bang) before filling gaps.
        max_wmd_fill_n_frames_maybe: if not None, gaps that overlap a whole-mouse dropout longer than this many
            frames aren't filled.

    Returns:
        X: (n_keypoints, 2, n_frames, n_mice) float32 (x, y) positions in cm, NaN where untracked.
        ids: (n_frames, n_mice) int track ids, from first_id, -1 where untracked.
        stats: counts of missing, filled and untracked keypoints and frames, and of jumps and flips.
    """
    xy = kp[..., ::-1].astype(np.float64)
    missing = (kp == 0).all(-1) | (xy < 0).any(-1) | (xy >= frame_size_px).any(-1)
    xy[missing] = np.nan
    xy *= FRAME_SIZE_PX / frame_size_px
    n_frames, n_mice, n_kpts, _ = xy.shape
    unfillable_maybe = None if max_wmd_fill_n_frames_maybe is None else \
        long_wmd_frames(missing, max_wmd_fill_n_frames_maybe)
    stats = {'n_keypoints_missing': int(missing.sum()), 'n_keypoints_filled': 0, 'n_jumps': 0,
             'n_keypoints_outliers': remove_outliers_bang(xy, unfillable_maybe) if remove_outliers else 0}
    for m in range(n_mice):
        for k in range(n_kpts):
            stats['n_keypoints_filled'] += fill_short_gaps_bang(
                xy[:, m, k], None if unfillable_maybe is None else unfillable_maybe[:, m])
    tracked = ~np.isnan(xy).any(axis=(-1, -2))                          # (n_frames, n_mice)
    ids = np.full((n_frames, n_mice), -1, dtype=np.int64)
    next_id = first_id
    for m in range(n_mice):
        center = xy[:, m, kporigin]
        step = np.linalg.norm(np.diff(center, axis=0), axis=-1)
        heading = xy[:, m, kpheading_front] - xy[:, m, kpheading_back]
        theta = np.arctan2(heading[:, 1], heading[:, 0])
        turn = np.abs(np.angle(np.exp(1j * np.diff(theta))))
        # a track starts at each tracked frame after an untracked one, or after a jump or a flip
        isjump = np.r_[False, tracked[1:, m] & tracked[:-1, m] & ((step > MAX_STEP_PX) | (turn > MAX_TURN_RAD))]
        isstart = tracked[:, m] & (np.r_[True, ~tracked[:-1, m]] | isjump)
        stats['n_jumps'] += int(isjump.sum())
        trackidx = np.cumsum(isstart) - 1
        ids[tracked[:, m], m] = next_id + trackidx[tracked[:, m]]
        next_id += int(isstart.sum())
    stats['n_mouse_frames_untracked'] = int((~tracked).sum())
    X = (xy - ORIGIN_PX) * CM_PER_PX
    X[~tracked] = np.nan
    return np.transpose(X, (2, 3, 0, 1)).astype(np.float32), ids, stats


def load_sequences(in_dir_path: str) -> list[tuple[str, str, np.ndarray]]:
    """ Loads the sequences of the four MABe22 mouse keypoint files, as (name, file name, keypoints),
    dropping all-zero sequences and repeats of a sequence's keypoints (keeping the first). """
    seqs = []
    seen = set()
    n_zero = n_repeat = 0
    for file_name in IN_FILE_NAMES:
        sequences = np.load(os.path.join(in_dir_path, file_name), allow_pickle=True).item()['sequences']
        for name in sorted(sequences):
            kp = sequences[name]['keypoints']
            if not np.any(kp):
                n_zero += 1
                continue
            h = hashlib.md5(np.ascontiguousarray(kp).tobytes()).hexdigest()
            if h in seen:
                n_repeat += 1
                continue
            seen.add(h)
            seqs.append((name, file_name, kp))
        LOG.info(f'Loaded {file_name}: {len(sequences)} sequences')
    LOG.info(f'Dropped {n_zero} all-zero sequences and {n_repeat} repeated sequences, leaving {len(seqs)}')
    return seqs


def split_sequences(n_seqs: int, seed: int) -> list[np.ndarray]:
    """ Splits sequence indices 0..n_seqs-1 at random into SPLIT_FRACTIONS, sorted within each split. """
    perm = np.random.default_rng(seed).permutation(n_seqs)
    ends = np.round(np.cumsum(SPLIT_FRACTIONS) * n_seqs).astype(int)
    return [np.sort(perm[s:e]) for s, e in zip(np.r_[0, ends[:-1]], ends)]


def convert_split(seqs: list[tuple[str, str, np.ndarray]], remove_outliers: bool = False,
                  max_wmd_fill_n_frames_maybe: int | None = None) -> tuple[dict, dict, np.ndarray]:
    """ Converts a list of (name, file name, keypoints) sequences to the fields of one output file, but for
    'arenabounds', with clean_sequence's remove_outliers and max_wmd_fill_n_frames_maybe.  Also returns the
    stats, and the sequences' keypoint histograms, (n_seqs, 2, n_bins), for estimating their arenas. """
    Xs, idss, hists = [], [], []
    stats = {}
    next_id = 0
    for name, file_name, kp in seqs:
        X, ids, s = clean_sequence(kp, IN_FILE_FRAME_SIZES_PX[file_name], next_id, remove_outliers=remove_outliers,
                                   max_wmd_fill_n_frames_maybe=max_wmd_fill_n_frames_maybe)
        next_id = max(next_id, ids.max() + 1)
        Xs.append(X)
        idss.append(ids)
        hists.append(arena.keypoint_histograms(X))
        for k, v in s.items():
            stats[k] = stats.get(k, 0) + v
    n_frames_per_seq = [X.shape[2] for X in Xs]
    data = {
        'X': np.concatenate(Xs, axis=2),
        'ids': np.concatenate(idss, axis=0),
        'frames': np.concatenate([np.arange(n) for n in n_frames_per_seq])[:, None],
        'videoidx': np.repeat(np.arange(len(seqs)), n_frames_per_seq)[:, None],
        'y': np.zeros((0, sum(n_frames_per_seq), Xs[0].shape[-1]), dtype=np.float32),
        'categories': np.array([], dtype=str),
        'kpnames': np.array(keypointnames),
        'seqnames': np.array([name for name, _, _ in seqs]),
        'seqsourcefiles': np.array([file_name for _, file_name, _ in seqs]),
    }
    stats['n_seqs'] = len(seqs)
    stats['n_frames'] = sum(n_frames_per_seq)
    stats['n_tracks'] = int(next_id)
    return data, stats, np.array(hists)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--indir', default=DEFAULT_IN_DIR_PATH, help=f'MABe22 mouse data dir (default: {DEFAULT_IN_DIR_PATH})')
    parser.add_argument('--outdir', default=DEFAULT_OUT_DIR_PATH, help=f'output dir (default: {DEFAULT_OUT_DIR_PATH})')
    parser.add_argument('--seed', type=int, default=0, help='random seed for the split (default: 0)')
    parser.add_argument('--split-files', nargs='+', choices=IN_FILE_NAMES, default=DEFAULT_SPLIT_FILE_NAMES,
                        help='the MABe22 files whose sequences are split into train, val and test '
                             f'(default: {" ".join(DEFAULT_SPLIT_FILE_NAMES)})')
    parser.add_argument('--remove-outliers', action='store_true',
                        help='remove outlying keypoints before filling gaps (remove_outliers_bang)')
    parser.add_argument('--max-wmd-fill-n-frames', type=int, default=None,
                        help="don't fill gaps that overlap a whole-mouse dropout longer than this many frames "
                             '(default: no such limit)')
    parser.add_argument('--allow-uncommitted-changes', action='store_true',
                        help='run even if the code has uncommitted changes, which are then saved in splits.json')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    # before anything slow, and raises if there are uncommitted changes
    version = code_version(allow_uncommitted_changes=args.allow_uncommitted_changes)
    LOG.info(f'Code at {describe_code_version(version)}')

    seqs = load_sequences(args.indir)
    os.makedirs(args.outdir, exist_ok=True)
    manifest = {'command_line': [sys.executable] + sys.argv, 'code_version': version, 'seed': args.seed, 'split_file_names': args.split_files, 'max_gap_n_frames': MAX_GAP_N_FRAMES,
                'max_step_px': MAX_STEP_PX, 'max_turn_rad': MAX_TURN_RAD, 'remove_outliers': args.remove_outliers,
                'max_wmd_fill_n_frames': args.max_wmd_fill_n_frames,
                'outlier_half_window_n_frames': OUTLIER_HALF_WINDOW_N_FRAMES,
                'outlier_max_deviation_cm': OUTLIER_MAX_DEVIATION_CM, 'outlier_body_kpnames': OUTLIER_BODY_KPNAMES,
                'cm_per_px': CM_PER_PX, 'origin_px': ORIGIN_PX.tolist(), 'splits': {}}
    issplit = np.array([file_name in args.split_files for _, file_name, _ in seqs])
    split_pool_idx = np.nonzero(issplit)[0]
    split_idxs = [split_pool_idx[idx] for idx in split_sequences(len(split_pool_idx), args.seed)]
    LOG.info(f'Splitting the {len(split_pool_idx)} sequences of {", ".join(args.split_files)}')
    converted = [convert_split([seqs[i] for i in idx], args.remove_outliers, args.max_wmd_fill_n_frames) for idx in split_idxs]
    # the other sequences are converted only for their keypoint histograms, for the arenas
    other_idx = np.nonzero(~issplit)[0]
    other_hists = convert_split([seqs[i] for i in other_idx], args.remove_outliers, args.max_wmd_fill_n_frames)[2] if len(other_idx) > 0 else None

    # each sequence's arena, from its video's floor where it has one, and all the sequences' keypoints
    LOG.info('Measuring the arena floor in the videos...')
    video_bounds = np.full((len(seqs), 4), np.nan)
    for i, (name, file_name, _) in enumerate(seqs):
        path_maybe = arena.video_file_path_maybe(args.indir, name, file_name)
        if path_maybe is not None:
            video_bounds[i] = arena.video_floor_bounds(path_maybe)
    hists = np.zeros((len(seqs),) + converted[0][2].shape[1:], dtype=np.int64)
    for idx, (_, _, split_hists) in zip(split_idxs, converted):
        hists[idx] = split_hists
    if other_hists is not None:
        hists[other_idx] = other_hists
    arenas = arena.estimate_arena_bounds(hists, video_bounds)
    manifest['arena'] = {'cv_accuracy': arenas['cv_accuracy'], 'cv_frac_wall_off_2cm': arenas['cv_frac_wall_off_2cm'],
                         'placement_bounds': arenas['placement_bounds'].round(3).tolist()}

    for split_name, idx, (data, stats, _) in zip(SPLIT_NAMES, split_idxs, converted):
        split_seqs = [seqs[i] for i in idx]
        # by sequence, then by frame
        data['arenabounds'] = arenas['arena_bounds'][idx][data['videoidx'][:, 0]].astype(np.float32)
        out_file_path = os.path.join(args.outdir, f'{split_name}.npz')
        # write to a temporary file and rename, so an interrupted run never leaves a partial file
        tmp_file_path = f'{out_file_path}.{os.getpid()}.tmp.npz'
        np.savez(tmp_file_path, **data)
        os.replace(tmp_file_path, out_file_path)
        n_mouse_frames = stats['n_frames'] * data['X'].shape[-1]
        LOG.info(f"Wrote {out_file_path}: {stats['n_seqs']} sequences, {stats['n_frames']} frames, "
                 f"{stats['n_tracks']} tracks, {stats['n_mouse_frames_untracked'] / n_mouse_frames:.1%} of "
                 f"mouse-frames untracked, {stats['n_keypoints_filled']} of {stats['n_keypoints_missing']} "
                 f"missing keypoints filled, {stats['n_keypoints_outliers']} outlying keypoints removed, "
                 f"{stats['n_jumps']} jumps or flips")
        # each sequence as [name, file name, arena placement, confidence in the placement]
        manifest['splits'][split_name] = {
            'stats': stats,
            'sequences': [[name, file_name, int(arenas['placement'][i]), round(float(arenas['confidence'][i]), 3)]
                          for (name, file_name, _), i in zip(split_seqs, idx)]}
    manifest_file_path = os.path.join(args.outdir, 'splits.json')
    with open(manifest_file_path, 'w') as f:
        json.dump(manifest, f, indent=1)
    LOG.info(f'Wrote {manifest_file_path}')


if __name__ == '__main__':
    main()
