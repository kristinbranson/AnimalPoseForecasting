"""BadTracking labels for the MABe22 mouse data (round-1 split files from sandbox/mouse_mabe22_splits.py).

    python sandbox/mouse_bad_tracking.py --stats SPLIT.npz        # how many frames each rule flags
    python sandbox/mouse_bad_tracking.py --add [--split_dir DIR]   # add BadTracking to the split files, and
                                                                   # write combined.npz = usertrain + testtrain

--add rewrites DIR/{usertrain,testtrain,test1,test2}.npz (default: the round-1 splits of
sandbox/mouse_mabe22_splits.py) with a 'BadTracking' category appended to y and categories (replaced if it is
already there), writes DIR/combined.npz, the training file, as usertrain + testtrain (track ids made unique, one
video per sequence, as the flies' combined.npz), and records the rules' settings and counts in DIR/../summary.json.
Rerun it after sandbox/mouse_mabe22_splits.py, which writes the split files without BadTracking.

A mouse's frame is bad if any of the rules in RULES flags it.  bad_frames computes these (ALL_RULES); RULES
leaves out filled_gap, ears_collapsed and body_length:
  filled_gap      a keypoint was missing in the raw MABe22 file ((0, 0) or outside the frame) and the converter
                  (mousellm/convert_mabe22.py in Adam's repo) filled it by linear interpolation
  keypoint_jump   a keypoint moves more than JUMP_CM relative to the body (the mean of neck, center and tail
                  base) in one frame: the frame it lands on, and the following frames until it jumps back
                  (to within RETURN_CM of where it was, relative to the body) within MAX_AWAY_FRAMES
  center_jump     the center keypoint steps more than CENTER_JUMP_CM and steps back the next frame (roughly
                  opposite): the frame in between
  heading_flip    the body heading (tail base to neck) turns more than HEADING_FLIP_RAD and back the next frame
  head_angle      the head (head point, the mean of nose and ears, to the nose) points more than
                  HEAD_ANGLE_MAX_DEG from the body heading
  nose_collapsed  the nose is within NOSE_COLLAPSED_CM of the head point (head direction undefined)
  ears_collapsed  the ears are within EARS_COLLAPSED_CM of each other
  ears_swapped    the ears are on the wrong sides of the head axis (ear midpoint to nose), relative to the
                  side most frames have them on
  body_length     neck to tail base is shorter than BODY_LENGTH_MIN_CM or longer than BODY_LENGTH_MAX_CM

Labels: the motion target at frame t is the motion from t to t+1 (apf.dataset.Velocity, stored at t), so a bad
frame b corrupts the targets at b - 1 and b: BadTracking[t] = bad(t) or bad(t + 1), within a track. It is 0/1
on tracked frames and NaN on untracked ones; with config "output_categories": ["BadTracking==0"], the loss and
the bin optimization skip the masked targets.
"""
import argparse
import json
import os

import numpy as np

RAW_DIR = '/nrs/branson/AnimalPoseForecasting/mabe22-mouse'
RAW_FRAME_SIZE_PX = {'mouse_triplet_train.npy': 800, 'mouse_triplet_test.npy': 800,
                     'mouse_user_train.npy': 512, 'mouse_submission_keypoints.npy': 512}
KP = ['nose', 'left_ear', 'right_ear', 'neck', 'left_forepaw', 'right_forepaw', 'center', 'left_hindpaw',
      'right_hindpaw', 'tail_base', 'tail_middle', 'tail_tip']
K = {k: i for i, k in enumerate(KP)}

JUMP_CM = 4.
RETURN_CM = 1.5
MAX_AWAY_FRAMES = 15
CENTER_JUMP_CM = 1.
HEADING_FLIP_RAD = .5
HEAD_ANGLE_MAX_DEG = 100.
NOSE_COLLAPSED_CM = .1
EARS_COLLAPSED_CM = .2
BODY_LENGTH_MIN_CM = 1.
BODY_LENGTH_MAX_CM = 8.

# All the rules bad_frames computes, and the ones BadTracking uses.  Left out after looking at examples
# (sandbox/mouse_bad_tracking_examples.py, 2026-11-18): body_length (the flagged poses looked fine),
# filled_gap (interpolated stretches look plausible; they often coincide with other mice being lost) and
# ears_collapsed (can be real, when the mouse tilts its head).
ALL_RULES = ['filled_gap', 'keypoint_jump', 'center_jump', 'heading_flip', 'head_angle', 'nose_collapsed',
             'ears_collapsed', 'ears_swapped', 'body_length']
RULES = ['keypoint_jump', 'center_jump', 'heading_flip', 'head_angle', 'nose_collapsed', 'ears_swapped']


def wrap(a):
    return np.angle(np.exp(1j * a))


def filled_frames(z, raw_dir=RAW_DIR):
    """(n_frames, n_mice) bool: tracked frames where some keypoint was missing in the raw MABe22 file."""
    ids, vid, fr = z['ids'], z['videoidx'][:, 0], z['frames'][:, 0]
    out = np.zeros(ids.shape, bool)
    raw = {}
    order = np.argsort(vid, kind='stable')
    bounds = np.searchsorted(vid[order], np.arange(len(z['seqnames']) + 1))
    for v, (seq, src) in enumerate(zip(z['seqnames'], z['seqsourcefiles'])):
        src = str(src)
        if src not in raw:
            raw[src] = np.load(os.path.join(raw_dir, src), allow_pickle=True).item()['sequences']
        kp = raw[src][str(seq)]['keypoints']                     # (1800, 3, 12, 2) int (y, x) px
        size = RAW_FRAME_SIZE_PX[src]
        missing = (kp == 0).all(-1) | (kp < 0).any(-1) | (kp >= size).any(-1)    # (1800, 3, 12)
        rows = order[bounds[v]:bounds[v + 1]]
        out[rows] = missing[fr[rows]].any(-1)
    return out & (ids >= 0)


def bad_frames(z, raw_dir=RAW_DIR):
    """{rule: (n_frames, n_mice) bool} for the rules in ALL_RULES, plus 'jump_keypoint': (n_frames, n_mice) int,
    the index of the (first) keypoint whose jump flagged the frame, -1 if none."""
    X, ids = z['X'], z['ids']
    n, n_mice = ids.shape
    flags = {r: np.zeros((n, n_mice), bool) for r in ALL_RULES}
    jump_kp = np.full((n, n_mice), -1, np.int16)
    flags['filled_gap'] = filled_frames(z, raw_dir)
    for m in range(n_mice):
        P = X[..., m].astype(np.float64)                         # (12, 2, n)
        u = ids[:, m]
        trk = u >= 0
        cont = np.zeros(n, bool)                                 # cont[t]: t-1 -> t is a step within a track
        cont[1:] = (u[1:] == u[:-1]) & trk[1:]

        # keypoint jumps relative to the body
        B = P[[K['neck'], K['center'], K['tail_base']]].mean(0)  # (2, n)
        R = P - B[None]                                          # (12, 2, n) relative to the body
        dR = np.full_like(R, np.nan)
        dR[:, :, 1:] = R[:, :, 1:] - R[:, :, :-1]
        step = np.linalg.norm(dR, axis=1)                        # (12, n)
        for k in range(len(KP)):
            events = np.flatnonzero(cont & (step[k] > JUMP_CM))
            skip_until = -1
            for t in events:
                if t <= skip_until:                              # the jump back of a flagged excursion
                    continue
                end = t + 1                                      # flag [t, end)
                for L in range(1, MAX_AWAY_FRAMES + 1):
                    if t + L >= n or not cont[t + L]:
                        break
                    if np.linalg.norm(R[k, :, t + L] - R[k, :, t - 1]) < RETURN_CM:
                        end = t + L
                        break
                flags['keypoint_jump'][t:end, m] = True
                newly = jump_kp[t:end, m] < 0
                jump_kp[t:end, m][newly] = k
                skip_until = end                                 # the return step lands on frame `end`

        # center jump and return
        c = P[K['center']]
        d = np.full((2, n), np.nan)
        d[:, 1:] = c[:, 1:] - c[:, :-1]
        s = np.linalg.norm(d, axis=0)
        cos = np.full(n, np.nan)
        cos[:-1] = (d[:, :-1] * d[:, 1:]).sum(0) / (s[:-1] * s[1:] + 1e-9)
        both = cont.copy()
        both[:-1] &= cont[1:]
        both[-1] = False
        nxt = np.r_[s[1:], np.nan]
        flags['center_jump'][:, m] = both & (s > CENTER_JUMP_CM) & (nxt > CENTER_JUMP_CM) & (cos < -.5)

        # heading flip and return
        body = P[K['neck']] - P[K['tail_base']]
        th = np.arctan2(body[1], body[0])
        dth = np.full(n, np.nan)
        dth[1:] = wrap(th[1:] - th[:-1])
        dnext = np.r_[dth[1:], np.nan]
        flags['heading_flip'][:, m] = both & (np.abs(dth) > HEADING_FLIP_RAD) & (np.abs(dnext) > HEADING_FLIP_RAD) & \
            (np.sign(dth) != np.sign(dnext))

        # head geometry
        head = P[[K['nose'], K['left_ear'], K['right_ear']]].mean(0)
        tonose = P[K['nose']] - head
        hd = np.arctan2(tonose[1], tonose[0])
        flags['head_angle'][:, m] = trk & (np.abs(wrap(hd - th)) > np.deg2rad(HEAD_ANGLE_MAX_DEG))
        flags['nose_collapsed'][:, m] = trk & (np.linalg.norm(tonose, axis=0) < NOSE_COLLAPSED_CM)
        ear_d = np.linalg.norm(P[K['left_ear']] - P[K['right_ear']], axis=0)
        flags['ears_collapsed'][:, m] = trk & (ear_d < EARS_COLLAPSED_CM)
        blen = np.linalg.norm(body, axis=0)
        flags['body_length'][:, m] = trk & ((blen < BODY_LENGTH_MIN_CM) | (blen > BODY_LENGTH_MAX_CM))
    # ears: the side of the head axis the left ear is on in most frames of the file is the right one; the other
    # side is swapped
    sides = []
    for m in range(n_mice):
        P = X[..., m].astype(np.float64)
        earmid = (P[K['left_ear']] + P[K['right_ear']]) / 2
        ax = P[K['nose']] - earmid
        le = P[K['left_ear']] - earmid
        sides.append(np.sign(ax[0] * le[1] - ax[1] * le[0]))
    sides = np.stack(sides, 1)                                   # (n, n_mice), NaN untracked
    trk_all = ids >= 0
    majority = 1. if np.nansum(sides[trk_all] > 0) >= np.nansum(sides[trk_all] < 0) else -1.
    flags['ears_swapped'] = trk_all & (sides == -majority) & ~flags['ears_collapsed']
    flags['jump_keypoint'] = jump_kp
    return flags


def bad_tracking_labels(bad, ids):
    """BadTracking (n_frames, n_mice) float32: 1 where the target at t (motion t -> t+1) involves a bad frame,
    i.e. bad(t) or bad(t + 1) within the track; 0 on other tracked frames; NaN on untracked ones."""
    trk = ids >= 0
    same_next = np.zeros_like(trk)
    same_next[:-1] = (ids[1:] == ids[:-1]) & trk[:-1]
    nxt = np.zeros_like(bad)
    nxt[:-1] = bad[1:]
    lab = (bad | (nxt & same_next)).astype(np.float32)
    lab[~trk] = np.nan
    return lab


def any_bad(flags):
    return np.any([flags[r] for r in RULES], axis=0)


def print_stats(path):
    z = np.load(path)
    flags = bad_frames(z)
    trk = z['ids'] >= 0
    n = trk.sum()
    print(f"{path}: {n} tracked mouse-frames")
    for r in ALL_RULES:
        only = (flags[r] & ~np.any([flags[q] for q in RULES if q != r], axis=0))[trk].mean()
        print(f"  {r:16s} {100 * flags[r][trk].mean():6.3f}%" +
              (f"  (only this rule: {100 * only:.3f}%)" if r in RULES else "  (not used)"))
    bad = any_bad(flags)
    lab = bad_tracking_labels(bad, z['ids'])
    print(f"  any rule: {100 * bad[trk].mean():.2f}% of frames; BadTracking (masked targets): "
          f"{100 * np.nanmean(lab):.2f}%")
    jk = flags['jump_keypoint'][flags['keypoint_jump']]
    print('  keypoint_jump by keypoint:', {KP[k]: f"{100 * np.mean(jk == k):.1f}%" for k in range(len(KP))})


SPLIT_DIR = '/nrs/branson/AnimalPoseForecasting/mabe22-mouse-apf-ready-v3-mabe22-splits/round1'
SPLITS = ['usertrain', 'testtrain', 'test1', 'test2']
COMBINED = ('combined', ['usertrain', 'testtrain'])
SETTINGS = {name: globals()[name] for name in ['JUMP_CM', 'RETURN_CM', 'MAX_AWAY_FRAMES', 'CENTER_JUMP_CM',
                                               'HEADING_FLIP_RAD', 'HEAD_ANGLE_MAX_DEG', 'NOSE_COLLAPSED_CM']}


def save_npz(path, arrays):
    tmp = path + '.tmp.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def add_bad_tracking(path):
    """Rewrites the split file at path with BadTracking in y and categories.  Returns the stats."""
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    flags = bad_frames(d)
    bad = any_bad(flags)
    lab = bad_tracking_labels(bad, d['ids'])
    cats = [str(c) for c in d['categories']]
    y = d['y']
    if 'BadTracking' in cats:
        y[cats.index('BadTracking')] = lab
    else:
        y = np.concatenate([y, lab[None].astype(y.dtype)], axis=0)
        cats.append('BadTracking')
    d['y'], d['categories'] = y, np.array(cats)
    save_npz(path, d)
    trk = d['ids'] >= 0
    return {'tracked_mouse_frames': int(trk.sum()), 'bad_frames_pct': round(100 * float(bad[trk].mean()), 3),
            'BadTracking_pct': round(100 * float(np.nanmean(lab)), 3),
            'per_rule_pct': {r: round(100 * float(flags[r][trk].mean()), 3) for r in ALL_RULES}}


def combine(paths, out_path):
    """Writes the concatenation of the split files at paths: videoidx and track ids offset to stay unique."""
    parts = [dict(np.load(p)) for p in paths]
    cats = [list(map(str, p['categories'])) for p in parts]
    assert all(c == cats[0] for c in cats), 'the files have different categories'
    assert all(np.array_equal(p['kpnames'], parts[0]['kpnames']) for p in parts)
    out = {k: [] for k in ['X', 'y', 'ids', 'frames', 'videoidx', 'arenabounds', 'seqnames', 'seqsourcefiles']}
    n_videos, next_id = 0, 0
    for p in parts:
        ids = p['ids'].copy()
        ids[ids >= 0] += next_id
        next_id = ids.max() + 1
        out['ids'].append(ids)
        out['videoidx'].append(p['videoidx'] + n_videos)
        n_videos += len(p['seqnames'])
        for k in ['frames', 'arenabounds', 'seqnames', 'seqsourcefiles']:
            out[k].append(p[k])
        out['X'].append(p['X'])
        out['y'].append(p['y'])
    arrays = {k: np.concatenate(v, axis=2 if k == 'X' else 1 if k == 'y' else 0) for k, v in out.items()}
    arrays['categories'] = parts[0]['categories']
    arrays['kpnames'] = parts[0]['kpnames']
    save_npz(out_path, arrays)
    return {'files': [os.path.basename(p) for p in paths], 'n_sequences': n_videos,
            'n_frames': int(arrays['ids'].shape[0])}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stats', nargs='+', default=[])
    p.add_argument('--add', action='store_true', help="add BadTracking to the split files and write combined.npz")
    # required, so that the default can't rewrite someone else's split files by accident
    p.add_argument('--split_dir', required=True, help=f'the split files to add BadTracking to (e.g. {SPLIT_DIR})')
    args = p.parse_args()
    for path in args.stats:
        print_stats(path)
    if args.add:
        summary_path = os.path.join(os.path.dirname(os.path.abspath(args.split_dir)), 'summary.json')
        summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
        info = {'script': os.path.abspath(__file__), 'rules': RULES, 'settings': SETTINGS, 'files': {}}
        for split in SPLITS:
            path = os.path.join(args.split_dir, split + '.npz')
            info['files'][split] = add_bad_tracking(path)
            print(f"{split}: {info['files'][split]}", flush=True)
        name, members = COMBINED
        info['files'][name] = combine([os.path.join(args.split_dir, m + '.npz') for m in members],
                                      os.path.join(args.split_dir, name + '.npz'))
        print(f"{name}: {info['files'][name]}", flush=True)
        summary.setdefault(os.path.basename(os.path.normpath(args.split_dir)), {})['bad_tracking'] = info
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=1)


if __name__ == '__main__':
    main()
