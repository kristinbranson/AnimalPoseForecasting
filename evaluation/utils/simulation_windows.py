"""Simulation windows: which stretches of the test data are simulated, how the window files are named, and checks
that a directory of simulated windows fits the test track it is compared with.

A window is a dict with
    session      index of the stretch of frames (with a fixed set of agents present) the window is in
    start_frame  first simulated frame
    agents       the simulated agents (indices into the dataset's agent axis)
    sim_len      number of simulated frames
    name         file name, session_<session>_startsimframe_<start_frame>_agentid_<a>_<b>..._simlen_<sim_len>.npy
    path         (windows read from a directory) the file
Each file holds (len(agents), contextl + sim_len, d, n_keypoints) float32: one tracklet per simulated agent, whose
first contextl frames are the real prompt.

The window layout and file names are those of the simulations of the paper (Eyjolfsdottir & Branson,
arXiv 2607.19548), so that windows simulated here can be compared with theirs.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np


# ---------------------------------------------------------------------------
# Choosing the windows
# ---------------------------------------------------------------------------

def _enumerate_sessions(dataset, sim_len: int, first_sim_frame: int) -> list[tuple]:
    """Stretches of frames over which the set of agents present is fixed: (start_frame, duration, agent_ids).

    Kept exactly as the paper's simulation script, including that the agent of dataset session 0 is never counted
    as present, so that the windows are the same as the paper models'.
    """
    sessions = []
    key = list(dataset.inputs.keys())[0]
    n_agents, n_frames, _ = dataset.inputs[key].array.shape
    session_frames = np.zeros((n_agents, n_frames), int)
    for i, session in enumerate(dataset.sessions):
        session_frames[session.agent_id, session.start_frame:session.start_frame + session.duration] = i
    diffs = np.zeros_like(session_frames)
    diffs[:, 1:] = np.abs(np.diff(session_frames, axis=1))
    start_frames = np.where(diffs.max(0) > 0)[0]
    for i in range(len(start_frames) - 1):
        start_frame = start_frames[i]
        end_frame = start_frames[i + 1]
        duration = end_frame - start_frame
        if duration < sim_len + first_sim_frame + 1:
            continue
        agent_ids = np.where(session_frames[:, start_frame] > 0)[0]
        if len(agent_ids) == 0:
            continue
        sessions.append((start_frame, duration, agent_ids))
    return sessions


def enumerate_windows(dataset, sim_len: int, first_sim_frame: int, stride: int | None = None) -> list[dict]:
    """All simulation windows of a dataset: within each stretch with a fixed set of agents, windows of sim_len
    simulated frames every stride frames (default sim_len), the first one first_sim_frame frames into the stretch.
    Every agent present in the stretch is simulated."""
    stride = stride or sim_len
    windows = []
    for i, (start, duration, agent_ids) in enumerate(_enumerate_sessions(dataset, sim_len, first_sim_frame)):
        agents = '_'.join(str(a) for a in agent_ids)
        for start_sim_frame in np.arange(start + first_sim_frame, start + duration - sim_len, stride):
            windows.append({
                'session': i, 'start_frame': int(start_sim_frame), 'agents': [int(a) for a in agent_ids],
                'sim_len': sim_len,
                'name': f"session_{i}_startsimframe_{int(start_sim_frame)}_agentid_{agents}_simlen_{sim_len}.npy",
            })
    return windows


# ---------------------------------------------------------------------------
# Reading a directory of windows
# ---------------------------------------------------------------------------

_WINDOW_FILENAME = re.compile(
    r"session_(?P<session>\d+)"
    r"_startsimframe_(?P<start_frame>\d+)"
    r"_agentid_(?P<agents>[\d_]+)"
    r"_simlen_(?P<sim_len>\d+)\.npy$"
)


def parse_windows(sim_dir: str) -> list[dict]:
    """The windows in sim_dir, from their file names, sorted by (session, start_frame).

    Returns dicts with path, session, start_frame, agents and sim_len (see the module docstring).
    """
    windows = []
    for path in sorted(glob.glob(os.path.join(sim_dir, '*.npy'))):
        match = _WINDOW_FILENAME.search(os.path.basename(path))
        if match is None:
            raise ValueError(f"unrecognised cached window filename: {path}")
        windows.append({
            'path': path,
            'session': int(match['session']),
            'start_frame': int(match['start_frame']),
            'agents': [int(a) for a in match['agents'].split('_')],
            'sim_len': int(match['sim_len']),
        })
    windows.sort(key=lambda w: (w['session'], w['start_frame']))
    return windows


def check_windows_fit(windows: list[dict], n_agents: int, n_frames: int, context_frames: int) -> None:
    """Checks that every window's agents exist in a track of n_agents x n_frames, and that its context_frames real
    frames before the first simulated frame and its simulated stretch lie inside it.

    Windows chosen by enumerate_windows on the same data always fit (each starts first_sim_frame frames into a
    stretch of the track), so a window that doesn't means the simulations are of other data, e.g. a --sim_dir
    simulated on another file.
    """
    for w in windows:
        if not (max(w['agents']) < n_agents and w['start_frame'] - context_frames >= 0
                and w['start_frame'] + w['sim_len'] <= n_frames):
            raise ValueError(f"{w['path']} does not fit the track ({n_agents} agents x {n_frames} frames, "
                             f"{context_frames} real frames needed before the simulation); the simulations are "
                             f"not of this data")


def verify_window_prompts(gt_array: np.ndarray, windows: list[dict], contextl: int) -> int:
    """Checks every window's prompt (the first contextl frames of its tracklets) against the real track.

    If the data code no longer reproduces the track the simulations were generated against, the prompts do not
    match, and every frame index downstream would be wrong, so this is a hard check.

    Args:
        gt_array: (n_agents, n_frames, d, n_keypoints) real track.
        windows: from parse_windows(), checked with check_windows_fit().
        contextl: prompt length in frames.

    Returns:
        The number of windows checked. Raises AssertionError naming the first window that does not match.
    """
    for window in windows:
        tracklets = np.load(window['path'], mmap_mode='r')
        start = window['start_frame'] - contextl
        expected = gt_array[window['agents'], start:window['start_frame']]
        assert np.allclose(expected, tracklets[:, :contextl], equal_nan=True), (
            f"prompt frames do not match the ground truth for {window['path']}; "
            f"the loaded track is not the one the simulations were generated against")
    return len(windows)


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


def window_sim_frame(windows: list[dict], n_agents: int, n_frames: int) -> np.ndarray:
    """(n_agents, n_frames) float32: k at the k-th simulated frame of a window (1-based), 0 where not simulated."""
    sim_frame = np.zeros((n_agents, n_frames), dtype=np.float32)
    for w in windows:
        sim_frame[w['agents'], w['start_frame']:w['start_frame'] + w['sim_len']] = \
            np.arange(1, w['sim_len'] + 1, dtype=np.float32)[None, :]
    return sim_frame


def checked_windows(sim_dir: str, track_array: np.ndarray, context_frames: int = 0,
                    max_windows: int | None = None) -> tuple[list[dict], int]:
    """The windows of sim_dir, checked to fit the track and with their prompts verified against it, and the prompt
    length.

    context_frames: real frames needed before each window's first simulated frame, beyond the prompt (e.g. for
    behavior classifiers that score a longer segment).
    """
    windows = parse_windows(sim_dir)
    if not windows:
        raise RuntimeError(f"No simulation windows in {sim_dir}")
    if max_windows:
        windows = windows[:max_windows]
    # each file holds the prompt (the model's contextl frames) followed by the simulated frames
    contextl = int(np.load(windows[0]['path'], mmap_mode='r').shape[1]) - windows[0]['sim_len']
    check_windows_fit(windows, *track_array.shape[:2], max(contextl, context_frames))
    verify_window_prompts(track_array, windows, contextl)
    print(f"{len(windows)} windows, prompts ({contextl} frames) match the test track", flush=True)
    return windows, contextl
