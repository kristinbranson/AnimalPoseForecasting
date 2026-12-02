"""Behavior detection on simulation windows: JAABA classifiers and a speed-threshold walking detector, run on each
window's real and simulated side. The animal's profile gives the classifiers and the parameters (for flies, see
evaluation/animals/fly.py).

The functions are those of notebooks/jaaba_sim.py (merged with jaaba_detect/, commit 399a31d), which produced the
paper's scores in /nrs/branson/AnimalPoseForecasting/jaaba_scores (see the README there), with the fly constants
turned into parameters; the functions that read window files are in evaluation/simulation_windows.py. Keep the two in
sync: any change here changes how a model's behavior rates compare with the paper models'.

Each simulation window is scored as its own segment, score_contextl real frames followed by the simulated ones, on the
real side (all agents real) and on the simulated side (the simulated agents' tracklets substituted); only the simulated
stretch is kept.
"""
from __future__ import annotations

import multiprocessing

import numpy as np

from jaaba_detect import jaaba_detect_from_track

# Set before a parallel run and inherited by the forked workers
_SCORING_CLASSIFIER = None
_SCORING_PXPERMM = None
_SCORING_FPS = None
_WINDOW_TRACK = None
_WINDOW_LIST = None
_WINDOW_SCORE_CONTEXTL = None
_WINDOW_SIMULATED = None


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
        score_contextl: real frames before the first simulated frame; at least the
            model's prompt length contextl.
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
                  classifier, *, simulated: bool, pxpermm: float, fps: float, n_workers: int = 1) -> dict:
    """Score one classifier over every cached window, ground truth or simulated.

    Each window is scored as its own trajectory: score_contextl frames of real history
    followed by the simulated stretch, score_contextl + sim_len frames. For the simulated
    side, the simulated agents' tracklets fill the end of that trajectory; for a model whose
    prompt is shorter than score_contextl the frames before its prompt stay real. Scoring
    each window on its own is what keeps the trajectory continuous -- the windows tile at
    stride sim_len and each was simulated independently from its own real starting state, so
    a track with all of them spliced in jumps at every window boundary.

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
        score_contextl: real frames before each first simulated frame.
        classifier: a loaded jab_io.Classifier.
        simulated: True to substitute the cached predictions, False for ground truth.
        pxpermm: pixels per mm the classifiers were trained at (the track is in mm).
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


def walking_from_segment(segment: np.ndarray, keypoint: int, pxpermm: float,
                         log_speed_threshold: float, min_bout_frames: int,
                         speed_epsilon: float = 1e-5) -> np.ndarray:
    """Label walking frames in one window segment, as apf.evaluation.detect_walk does.

    An agent is walking where the speed of `keypoint` stays above log_speed_threshold, in
    log pixels per frame, for more than min_bout_frames consecutive frames (speed_epsilon
    guards log(0) where it doesn't move at all). Speed is that keypoint's frame-to-frame
    displacement; the first frame of the segment has no predecessor and so is never walking.

    The rule is applied to the whole segment, so a bout that begins in the real context
    carries into the simulated stretch. A bout still running at the last frame is cut
    there, and is dropped if the part inside the segment is too short. Frames where the
    keypoint is missing are not walking.

    Args:
        segment: (n_agents, n_frames, 2, n_keypoints) float mm keypoints, as built by
            window_segment().
        keypoint: the keypoint whose speed is thresholded.
        pxpermm: pixels per mm, converting the mm track to the detector's units.
        log_speed_threshold: log speed in pixels per frame (0: one pixel per frame).
        min_bout_frames: a bout is kept when it is strictly longer than this.

    Returns:
        (n_agents, n_frames) bool, True where that agent is walking.
    """
    positions = segment[:, :, :, keypoint] * pxpermm    # (n_agents, n_frames, 2) px
    speed = np.zeros(segment.shape[:2])                      # (n_agents, n_frames) px/frame
    speed[:, 1:] = np.linalg.norm(np.diff(positions, axis=1), axis=2)
    with np.errstate(invalid='ignore'):   # missing keypoints give NaN, which is not fast
        fast = np.log(np.abs(speed) + speed_epsilon) > log_speed_threshold
    return long_runs(fast, min_bout_frames)


def walk_windows(gt_array: np.ndarray, windows: list[dict], score_contextl: int, *,
                 simulated: bool, **detector) -> dict:
    """Run the walking detector over every cached window, ground truth or simulated.

    Mirrors score_windows: each window is handled as its own segment, score_contextl real
    frames followed by the simulated stretch, and only the simulated stretch is recorded.
    Scoring walking here rather than over the whole track keeps it on exactly the frames
    the JAABA classifiers scored, so the two can be put in one table.

    Args:
        gt_array: (n_agents, n_frames, 2, n_keypoints) float mm ground-truth keypoints.
        windows: entries from parse_windows() that fit inside the track.
        score_contextl: real frames before each first simulated frame.
        simulated: True to substitute the cached predictions, False for ground truth.
        detector: walking_from_segment's keypoint, pxpermm, log_speed_threshold and
            min_bout_frames.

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
        walking = walking_from_segment(segment, **detector)
        start = window['start_frame']
        stop = start + window['sim_len']
        behavior[:, start:stop] = walking[:, score_contextl:]
        scored[:, start:stop] = ~np.isnan(segment[:, score_contextl:, 0, detector['keypoint']])
    return {'behavior': behavior, 'scored': scored}
