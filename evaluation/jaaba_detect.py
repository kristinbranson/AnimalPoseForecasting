"""JAABA behavior classifiers run on simulation windows, on each window's real and simulated side. The animal's
profile gives the classifiers and their parameters (for flies, see evaluation/animals/fly.py).

The functions are those of notebooks/jaaba_sim.py (merged with jaaba_detect/, commit 399a31d), which produced the
paper's scores in /nrs/branson/AnimalPoseForecasting/jaaba_scores (see the README there), with the fly constants turned
into parameters; the functions that read window files and assemble a window's segment are in
evaluation/utils/simulation_windows.py, and the walking detector is in flyllm/heuristic_behaviors.py. Keep them in
sync: any change here changes how a model's behavior rates compare with the paper models'.

Each simulation window is scored as its own segment, score_contextl real frames followed by the simulated ones, on the
real side (all agents real) and on the simulated side (the simulated agents' tracklets substituted); only the simulated
stretch is kept.
"""
from __future__ import annotations

import multiprocessing
import queue

import numpy as np

from evaluation.utils.simulation_windows import window_segment
from jaaba_detect import jaaba_detect_from_track

def score_segment(gt_array: np.ndarray, window: dict, score_contextl: int, classifier, simulated: bool,
                  pxpermm: float, fps: float) -> dict:
    """Scores one window's segment; returns the per-tracklet results of jaaba_detect_from_track."""
    tracklets = np.load(window['path']) if simulated else None
    segment = window_segment(gt_array, window, score_contextl, tracklets)
    result = jaaba_detect_from_track(segment, classifier, pxpermm=pxpermm, fps=fps, first_frame=1, verbose=False)
    return {k: result[k] for k in ['agents', 'tStart', 'scores', 'postprocessed']}


def _score_worker(indices: list[int], windows: list[dict], out_queue, **kwargs) -> None:
    """Scores the windows `indices` in a forked process, putting (index, result) on out_queue."""
    for index in indices:
        out_queue.put((index, score_segment(window=windows[index], **kwargs)))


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

    kwargs = dict(gt_array=gt_array, score_contextl=score_contextl, classifier=classifier, simulated=simulated,
                  pxpermm=pxpermm, fps=fps)
    n_workers = min(n_workers, len(windows))
    if n_workers <= 1:
        for index, window in enumerate(windows):
            place(index, score_segment(window=window, **kwargs))
    else:
        # Forked processes get the track and the classifier as arguments without copying them (unlike a Pool's tasks,
        # which are pickled); each scores every n_workers-th window
        context = multiprocessing.get_context('fork')
        results = context.Queue()
        procs = [context.Process(target=_score_worker, args=(list(range(w, len(windows), n_workers)), windows, results),
                                 kwargs=kwargs) for w in range(n_workers)]
        for p in procs:
            p.start()
        for _ in range(len(windows)):
            while True:
                try:
                    place(*results.get(timeout=30))
                    break
                except queue.Empty:
                    failed = [p.pid for p in procs if p.exitcode not in (None, 0)]
                    if failed:
                        raise RuntimeError(f"JAABA scoring workers {failed} failed")
        for p in procs:
            p.join()

    return {'scores': scores, 'behavior': behavior, 'scored': scored}
