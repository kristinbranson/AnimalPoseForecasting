"""Heuristic behavior detectors on keypoint tracks, as opposed to trained classifiers (e.g. JAABA's).

detect_walking is ported from apf.evaluation.detect_walk; the fly evaluation (evaluation/animals/fly.py) runs it on
the same simulation window segments as the JAABA classifiers.
"""
import numpy as np

# Parameters of the walking detector (detect_walking). A fly is walking where the speed of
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


def detect_walking(track: np.ndarray, keypoint: int = WALK_KEYPOINT, pxpermm: float = WALK_PXPERMM,
                   log_speed_threshold: float = WALK_LOG_SPEED_THRESHOLD,
                   min_bout_frames: int = WALK_MIN_BOUT_FRAMES,
                   speed_epsilon: float = WALK_SPEED_EPSILON) -> np.ndarray:
    """Label walking frames of a track, as apf.evaluation.detect_walk does.

    An agent is walking where the speed of `keypoint` stays above log_speed_threshold, in
    log pixels per frame, for more than min_bout_frames consecutive frames (speed_epsilon
    guards log(0) where it doesn't move at all). Speed is that keypoint's frame-to-frame
    displacement; the first frame of the track has no predecessor and so is never walking.

    The rule is applied to the whole track, so for a simulation window's segment, a bout
    that begins in the real context carries into the simulated stretch. A bout still running
    at the last frame is cut there, and is dropped if the part inside the track is too short.
    Frames where the keypoint is missing are not walking.

    Args:
        track: (n_agents, n_frames, 2, n_keypoints) float mm keypoints.
        keypoint: the keypoint whose speed is thresholded.
        pxpermm: pixels per mm, converting the mm track to the detector's units.
        log_speed_threshold: log speed in pixels per frame (0: one pixel per frame).
        min_bout_frames: a bout is kept when it is strictly longer than this.

    Returns:
        (n_agents, n_frames) bool, True where that agent is walking.
    """
    positions = track[:, :, :, keypoint] * pxpermm    # (n_agents, n_frames, 2) px
    speed = np.zeros(track.shape[:2])                      # (n_agents, n_frames) px/frame
    speed[:, 1:] = np.linalg.norm(np.diff(positions, axis=1), axis=2)
    with np.errstate(invalid='ignore'):   # missing keypoints give NaN, which is not fast
        fast = np.log(np.abs(speed) + speed_epsilon) > log_speed_threshold
    return long_runs(fast, min_bout_frames)
