"""Window-by-window JAABA and walking scoring of simulated fly tracks, for the fly evaluation (animals/fly.py).

Copied verbatim (functions and constants only) from notebooks/jaaba_sim.py (merged with jaaba_detect/, commit
399a31d), which produced the paper's scores in /nrs/branson/AnimalPoseForecasting/jaaba_scores (see the README
there); the functions that read window files (parse_windows, usable_windows, verify_window_prompts,
tracklet_contextl) are in evaluation/windows.py, unchanged. jaaba_sim.py itself can't be imported: it imports
apf.evaluation at the top, which is not in this repository. Keep the two in sync: any change here changes how a
model's behavior rates compare with the paper models'.

Each simulation window is scored as its own 1024-frame segment, SCORE_CONTEXTL real frames followed by the 512
simulated ones, on the real side (all flies real) and on the simulated side (the simulated flies' tracklets
substituted); only the simulated stretch is kept.
"""
from __future__ import annotations

import multiprocessing
import re

import numpy as np

from jaaba_detect import jab_io, jaaba_detect_from_track

CLASSIFIER_DIR = "/groups/branson/home/bransonk/behavioranalysis/code/MABe2022"


# behavior -> the stem every classifier file for it starts with. The 'jaaba_' prefix keeps
# these behaviors distinct from the 'perframe_*' hidden-state probes, which score the
# same three behaviors by a completely different route.
CLASSIFIER_STEM = {
    'jaaba_chase': 'chase_apt',
    'jaaba_wingext': 'wingextension_apt',
    'jaaba_courtship': 'courtship_v2pt3_apt',
}


# Classifier sets, and the files each names in CLASSIFIER_DIR:
#   'original'            <stem>.classifier.mat                      radius 25
#   'originalsplit'       <stem>_split.classifier.mat                radius 25, held out
#   'r<N>'                <stem>_r<N>.classifier.mat                 radius N
#   'r<N>split'           <stem>_r<N>_split.classifier.mat           radius N, held out
#   'r<N>nowingtip'       <stem>_r<N>_nowingtip.classifier.mat       radius N, no wing tips
#   'r<N>nowingtipsplit'  <stem>_r<N>_nowingtip_split.classifier.mat as above, held out
# "Held out" sets were trained with test1/test2 held out, so only their accuracy on those
# splits is a held-out measure; the others were trained on every labeled experiment and
# are the stronger classifiers to score with. "No wing tips" sets were trained without
# the per-frame features that reference the outer wing tips (APT landmarks 19, 21),
# which simulated tracks lack; they are pruned with jaaba_detect/prune_apt_landmarks.m.
#
# Only N = 5 exists, trained in the JAABA UI; r5nowingtip is the set to score
# simulations with. Radius 5 is used because a classifier's window features reach 2*r+3
# frames either side of the frame they score (3 being the widest change-window radius):
# 53 frames at radius 25, 13 at radius 5. That reach is the span over which a simulated
# frame's classification also sees the real prompt preceding it, so radius 5 cuts the
# affected part of a 512-frame simulation from 10.4% to 2.5%, at about the same held-out
# accuracy as radius 25.
#
# Held-out balanced accuracy (chase / wingext / courtship):
#   r5split            0.859 / 0.938 / 0.981 in the JAABA UI
#   r5nowingtipsplit   0.863 / 0.915 / 0.962 in the JAABA UI; 0.823 / 0.837 / 0.831 on
#                      19-keypoint tracks, whose body ellipse has to be rebuilt from
#                      keypoints
# The nowingtip sets' social_* features still take the closest landmark on another fly
# among all 21, wing tips included, so they differ slightly on tracks without wing tips
# (accuracy moves by at most ~0.02).
_RADIUS_SET_NAME = re.compile(r"r(?P<radius>\d+)(?P<nowingtip>nowingtip)?(?P<split>split)?")


DEFAULT_CLASSIFIER_SET = 'r5nowingtip'


def classifier_set(name: str) -> dict:
    """Paths to one set of exported JAABA classifiers, all in CLASSIFIER_DIR.

    Args:
        name: 'original', 'originalsplit', or r<N>[nowingtip][split] as listed above,
            e.g. 'r5nowingtip' to score simulations, or 'r5nowingtipsplit' to measure
            that set's held-out accuracy.

    Returns:
        {behavior name: path to .classifier.mat}. The files are not checked for
        existence.

    Raises:
        ValueError: if the name is not one of those forms.
    """
    if name == 'original':
        suffix = ''
    elif name == 'originalsplit':
        suffix = '_split'
    else:
        match = _RADIUS_SET_NAME.fullmatch(name)
        if match is None:
            raise ValueError(f"unknown classifier set {name!r}; expected 'original', "
                             f"'originalsplit' or r<N>[nowingtip][split]")
        suffix = (f"_r{match['radius']}" + ('_nowingtip' if match['nowingtip'] else '')
                  + ('_split' if match['split'] else ''))
    return {behavior: f"{CLASSIFIER_DIR}/{stem}{suffix}.classifier.mat"
            for behavior, stem in CLASSIFIER_STEM.items()}


# Acquisition rate of the FlyBubble rigs, per the dataset datasheet. Not recorded in the
# APF configs, and needed for every velocity-derived per-frame feature.
FPS = 150.0


# Pixels per mm. The classifiers were trained on pixel tracking, and the raw APT social
# distance features are still in pixels, so the mm track is scaled back up by this.
# Tight across the FlyBubble dataset (18.86-19.09); jaaba_detect's validated default.
# Note flyllm.config.PXPERMM is 19.02, computed as a median arena radius instead.
PXPERMM = 18.9


# The heuristic walking detector, ported from apf.evaluation.detect_walk so it can run on
# the same window segments the JAABA classifiers do. A fly is walking where the speed of
# one keypoint exceeds the threshold for a long enough stretch. The threshold is on
# log speed in pixels per frame, so log 0 means one pixel per frame, and the pixel scale
# is flyllm.config.PXPERMM (19.02) rather than the 18.9 the classifiers use, since that is
# what the threshold was chosen with.
WALK_KEYPOINT = 7


WALK_PXPERMM = 19.02


WALK_LOG_SPEED_THRESHOLD = 0.0


WALK_MIN_BOUT_FRAMES = 20


# Guards log(0) where a fly does not move at all between two frames, as in detect_walk.
WALK_SPEED_EPSILON = 0.00001


# Frames of real track before each window's first simulated frame that are included in
# the segment JAABA scores. It is the same for every model, whatever its prompt length
# (contextl), so every model's ground-truth numbers are computed from the same real
# data. JAABA's output depends on the whole scored segment, not only the frames kept --
# e.g. its 'relative' transform takes percentile bins from it -- so a model-specific
# segment would make the ground truth model-specific. It must be at least every model's
# contextl. The frames before a shorter
# prompt are real, continuous tracking because the cached windows start 512 frames into
# each stretch the simulation run tiled with windows.
SCORE_CONTEXTL = 512


_SCORING_CLASSIFIER = None


_SCORING_PXPERMM = None


_SCORING_FPS = None


def window_segment(gt_array: np.ndarray, window: dict, score_contextl: int,
                   tracklets: np.ndarray | None) -> np.ndarray:
    """Assemble the keypoint track for one cached simulation window.

    The segment runs from score_contextl frames before the simulation starts to the end
    of the simulated stretch. Every agent is taken from the ground truth; when tracklets
    are given, they replace the simulated agents over the segment's last
    contextl + sim_len frames, i.e. the whole segment when the model's prompt is
    score_contextl long. Each cached tracklet holds the real prompt in its leading
    contextl frames -- checked against the ground truth by verify_window_prompts -- so
    the segment is continuous across the real-to-tracklet and prompt-to-simulation joins.

    Scoring this segment on its own, rather than scoring a track with every window
    spliced in, is what avoids the discontinuity between neighbouring windows: the
    windows tile at stride sim_len, and each was simulated independently from its own
    real starting state, so a spliced track jumps at every window boundary.

    Args:
        gt_array: (n_agents, n_frames, 2, n_keypoints) float mm ground-truth keypoints.
        window: one entry from parse_windows().
        score_contextl: real frames before the first simulated frame (SCORE_CONTEXTL);
            at least the model's prompt length contextl.
        tracklets: (len(window['agents']), contextl + sim_len, 2, n_keypoints), one
            tracklet per simulated agent (real prompt, then predictions), or None to build
            the ground-truth counterpart of the same segment.

    Returns:
        (n_agents, score_contextl + sim_len, 2, n_keypoints) float mm keypoints.

    Raises:
        ValueError: if the tracklets are longer than the segment.
    """
    start = window['start_frame'] - score_contextl
    stop = window['start_frame'] + window['sim_len']
    segment = gt_array[:, start:stop].astype(float, copy=True)
    if tracklets is not None:
        tracklet_len = tracklets.shape[1]   # contextl + sim_len
        if tracklet_len > segment.shape[1]:
            raise ValueError(f"{window['path']}: tracklets hold {tracklet_len} frames, "
                             f"more than the {segment.shape[1]}-frame scored segment; "
                             f"score_contextl must be at least the prompt length")
        segment[window['agents'], -tracklet_len:] = tracklets
    return segment


# Set before a parallel window run and inherited by forked workers, as for the blocks.
_WINDOW_TRACK = None


_WINDOW_LIST = None


_WINDOW_SCORE_CONTEXTL = None


_WINDOW_SIMULATED = None


def _score_one_window(index: int) -> tuple:
    """Score one cached window in a worker process; returns per-tracklet results."""
    window = _WINDOW_LIST[index]
    tracklets = np.load(window['path']) if _WINDOW_SIMULATED else None
    segment = window_segment(_WINDOW_TRACK, window, _WINDOW_SCORE_CONTEXTL, tracklets)
    result = jaaba_detect_from_track(segment, _SCORING_CLASSIFIER,
                                     pxpermm=_SCORING_PXPERMM, fps=_SCORING_FPS,
                                     first_frame=1, verbose=False)
    return index, {'agents': result['agents'], 'tStart': result['tStart'],
                   'scores': result['scores'], 'postprocessed': result['postprocessed']}


def score_windows(gt_array: np.ndarray, windows: list[dict], score_contextl: int,
                  classifier, *, simulated: bool, pxpermm: float = PXPERMM,
                  fps: float = FPS, n_workers: int = 1) -> dict:
    """Score one classifier over every cached window, ground truth or simulated.

    Each window is scored as its own trajectory: score_contextl frames of real history
    followed by the simulated stretch, score_contextl + sim_len frames (512 + 512 for
    every model). For the simulated side, the simulated agents' tracklets fill the end
    of that trajectory; for a model whose prompt is shorter than score_contextl
    ('short', 64 frames) the frames before its prompt stay real. Scoring each window on
    its own is what keeps the trajectory continuous -- the windows tile at stride sim_len
    and each was simulated independently from its own real starting state, so a track
    with all of them spliced in jumps at every window boundary.

    Only the simulated stretch is recorded; the frames before it are context for the
    window features, not results. Ground truth is scored over identical segments so the
    two sides see the same sequence structure.

    Note that JAABA's 'relative' transform takes its percentile bins from the whole
    scored trajectory, so for the simulated side those bins come from a sequence that is
    half real. Ground truth's come from an all-real sequence. This is a deliberate
    choice to give the early simulated frames genuine context. Using the same
    score_contextl for every model makes the ground-truth scores the same for any two
    models that share windows.

    Args:
        gt_array: (n_agents, n_frames, 2, n_keypoints) float mm ground-truth keypoints.
        windows: entries from parse_windows() that fit inside the track.
        score_contextl: real frames before each first simulated frame (SCORE_CONTEXTL).
        classifier: a loaded jab_io.Classifier.
        simulated: True to substitute the cached predictions, False for ground truth.
        pxpermm: pixels per mm for the APT social distance features.
        fps: acquisition frame rate.
        n_workers: processes to score windows with; windows are independent.

    Returns:
        dict with (n_agents, n_frames) arrays 'scores' (NaN where not scored),
        'behavior' (1.0 where the behavior is on, else 0.0) and 'scored' (bool).
    """
    global _WINDOW_TRACK, _WINDOW_LIST, _WINDOW_SCORE_CONTEXTL, _WINDOW_SIMULATED
    global _SCORING_CLASSIFIER, _SCORING_PXPERMM, _SCORING_FPS

    n_agents, n_frames = gt_array.shape[:2]
    scores = np.full((n_agents, n_frames), np.nan, dtype=np.float32)
    behavior = np.zeros((n_agents, n_frames), dtype=np.float32)
    scored = np.zeros((n_agents, n_frames), dtype=bool)

    def place(index: int, result: dict) -> None:
        """Write one window's per-tracklet, simulated-stretch results into the arrays."""
        window = windows[index]
        for tracklet, agent in enumerate(result['agents']):
            tracklet_scores = np.asarray(result['scores'][tracklet], dtype=np.float32)
            tracklet_behavior = (
                np.asarray(result['postprocessed'][tracklet], dtype=np.float32) > 0)
            # tStart is 1-based within the segment; shifting by score_contextl puts it in
            # the simulated stretch, where out-of-range means context or past the end.
            offset = int(result['tStart'][tracklet]) - 1
            simulated_index = np.arange(tracklet_scores.size) + offset - score_contextl
            keep = (simulated_index >= 0) & (simulated_index < window['sim_len'])
            frames = window['start_frame'] + simulated_index[keep]
            scores[agent, frames] = tracklet_scores[keep]
            behavior[agent, frames] = tracklet_behavior[keep]
            scored[agent, frames] = True

    _SCORING_CLASSIFIER = classifier
    _SCORING_PXPERMM = pxpermm
    _SCORING_FPS = fps
    if n_workers <= 1:
        for index, window in enumerate(windows):
            tracklets = np.load(window['path']) if simulated else None
            segment = window_segment(gt_array, window, score_contextl, tracklets)
            place(index, jaaba_detect_from_track(segment, classifier, pxpermm=pxpermm,
                                                 fps=fps, first_frame=1, verbose=False))
    else:
        _WINDOW_TRACK = gt_array
        _WINDOW_LIST = windows
        _WINDOW_SCORE_CONTEXTL = score_contextl
        _WINDOW_SIMULATED = simulated
        context = multiprocessing.get_context('fork')
        with context.Pool(min(n_workers, len(windows))) as pool:
            for index, result in pool.imap_unordered(_score_one_window,
                                                     range(len(windows)), chunksize=4):
                place(index, result)
        _WINDOW_TRACK = _WINDOW_LIST = None

    return {'scores': scores, 'behavior': behavior, 'scored': scored}


def long_runs(mask: np.ndarray, min_frames: int) -> np.ndarray:
    """Keep only the runs of True longer than min_frames along the frame axis.

    Args:
        mask: (n_agents, n_frames) bool.
        min_frames: a run is kept when it is strictly longer than this many frames.

    Returns:
        (n_agents, n_frames) bool, True inside the runs that are long enough.
    """
    kept = np.zeros_like(mask)
    padded = np.zeros((mask.shape[0], mask.shape[1] + 2), dtype=bool)
    padded[:, 1:-1] = mask
    # +1 where a run starts, -1 one frame past where it ends, both in mask coordinates.
    edges = np.diff(padded.astype(np.int8), axis=1)
    for agent in range(mask.shape[0]):
        starts = np.flatnonzero(edges[agent] > 0)
        stops = np.flatnonzero(edges[agent] < 0)
        for start, stop in zip(starts, stops):
            if stop - start > min_frames:
                kept[agent, start:stop] = True
    return kept


def walking_from_segment(segment: np.ndarray, pxpermm: float = WALK_PXPERMM) -> np.ndarray:
    """Label walking frames in one window segment, as apf.evaluation.detect_walk does.

    A fly is walking where the speed of keypoint WALK_KEYPOINT stays above
    WALK_LOG_SPEED_THRESHOLD, in log pixels per frame, for more than WALK_MIN_BOUT_FRAMES
    consecutive frames. Speed is that keypoint's frame-to-frame displacement; the first
    frame of the segment has no predecessor and so is never walking.

    The rule is applied to the whole segment, so a bout that begins in the real context
    carries into the simulated stretch. A bout still running at the last frame is cut
    there, and is dropped if the part inside the segment is too short. Frames where the
    keypoint is missing are not walking.

    Args:
        segment: (n_agents, n_frames, 2, n_keypoints) float mm keypoints, as built by
            window_segment().
        pxpermm: pixels per mm, converting the mm track to the detector's units.

    Returns:
        (n_agents, n_frames) bool, True where that agent is walking.
    """
    positions = segment[:, :, :, WALK_KEYPOINT] * pxpermm    # (n_agents, n_frames, 2) px
    speed = np.zeros(segment.shape[:2])                      # (n_agents, n_frames) px/frame
    speed[:, 1:] = np.linalg.norm(np.diff(positions, axis=1), axis=2)
    with np.errstate(invalid='ignore'):   # missing keypoints give NaN, which is not fast
        fast = np.log(np.abs(speed) + WALK_SPEED_EPSILON) > WALK_LOG_SPEED_THRESHOLD
    return long_runs(fast, WALK_MIN_BOUT_FRAMES)


def walk_windows(gt_array: np.ndarray, windows: list[dict], score_contextl: int, *,
                 simulated: bool, pxpermm: float = WALK_PXPERMM) -> dict:
    """Run the walking detector over every cached window, ground truth or simulated.

    Mirrors score_windows: each window is handled as its own segment, score_contextl real
    frames followed by the simulated stretch, and only the simulated stretch is recorded.
    Scoring walking here rather than over the whole track keeps it on exactly the frames
    the JAABA classifiers scored, so the two can be put in one table.

    Args:
        gt_array: (n_agents, n_frames, 2, n_keypoints) float mm ground-truth keypoints.
        windows: entries from parse_windows() that fit inside the track.
        score_contextl: real frames before each first simulated frame (SCORE_CONTEXTL).
        simulated: True to substitute the cached predictions, False for ground truth.
        pxpermm: pixels per mm for the walking detector.

    Returns:
        dict with (n_agents, n_frames) arrays 'behavior' (1.0 where walking, else 0.0) and
        'scored' (bool, True where the agent has a tracked keypoint in a window).
    """
    n_agents, n_frames = gt_array.shape[:2]
    behavior = np.zeros((n_agents, n_frames), dtype=np.float32)
    scored = np.zeros((n_agents, n_frames), dtype=bool)
    for window in windows:
        tracklets = np.load(window['path']) if simulated else None
        segment = window_segment(gt_array, window, score_contextl, tracklets)
        walking = walking_from_segment(segment, pxpermm=pxpermm)
        start = window['start_frame']
        stop = start + window['sim_len']
        behavior[:, start:stop] = walking[:, score_contextl:]
        scored[:, start:stop] = ~np.isnan(segment[:, score_contextl:, 0, WALK_KEYPOINT])
    return {'behavior': behavior, 'scored': scored}
