"""Sample video of simulated windows, made from a run's simulated window files (nothing is simulated here).

Each window is shown as the real track with the simulated agents' frames written in; agents that weren't simulated
show the real track. The animal's profile chooses the windows and draws a frame (for flies, see
evaluation/animals/fly.py).
"""
import multiprocessing as mp
import os
import shutil
import subprocess

import imageio_ffmpeg
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from evaluation.simulation_windows import parse_windows

# Set before the workers fork
_TRACKS = {}  # window label -> (n_agents, n_frames shown, d, n_kp) track shown
_DRAW = {}    # plot_frame, figsize, dpi, text_xy


def render_frame(task):
    """One frame as an RGB array: the profile's plot_frame, and the window label and frame number."""
    label, agents, frame_id = task
    fig = plt.figure(figsize=_DRAW['figsize'], dpi=_DRAW['dpi'])
    _DRAW['plot_frame'](_TRACKS[label], frame_id, np.array(agents))
    plt.axis('equal')
    plt.axis('off')
    if _DRAW['text_xy'] is not None:
        plt.text(*_DRAW['text_xy'], f"session: {label}, frame: {frame_id}", fontsize=12)
    fig.tight_layout()
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return rgb


def make_video(track, sim_dir, out_path, windows, plot_frame, n_frames, n_workers=8, fps=30, dpi=80,
               figsize=(10, 10), text_xy=None):
    """Renders the windows into an H.264 mp4 at out_path.

    Args:
        track: (n_agents, n_frames, d, n_kp), the test track the windows index into.
        windows: (label, first simulated frame, simulated agents) of the windows to show; those not in sim_dir are
            left out.
        plot_frame: plot_frame(track, frame_id, agent_ids) draws one frame with matplotlib (agent_ids: the simulated
            agents).
        n_frames: simulated frames shown per window.
        text_xy: where to write the window label and frame number (None: not written).

    Returns:
        (label, first simulated frame, agents, file name) of the windows shown.
    """
    matplotlib.use('Agg')
    files = {(w['start_frame'], tuple(w['agents'])): w for w in parse_windows(sim_dir)}
    shown = []
    for label, start, agents in windows:
        w = files.get((start, tuple(agents)))
        if w is None:
            print(f"  session {label}: no simulated window starting at {start} for agents {agents}, left out",
                  flush=True)
            continue
        sim = np.load(w['path'])
        prompt = sim.shape[1] - w['sim_len']  # files hold the prompt, then the simulation
        t = track[:, start:start + n_frames].copy()
        t[agents] = sim[:, prompt:prompt + n_frames, :, :t.shape[3]]
        _TRACKS[label] = t
        shown.append((label, start, agents, os.path.basename(w['path'])))
    if not shown:
        raise RuntimeError(f"none of the video windows were simulated in {sim_dir}")
    _DRAW.update(plot_frame=plot_frame, figsize=figsize, dpi=dpi, text_xy=text_xy)

    tasks = [(label, agents, f) for label, _, agents, _ in shown for f in range(n_frames)]
    size = render_frame(tasks[0]).shape
    tmp = out_path + '.tmp.mp4'
    ffmpeg = shutil.which('ffmpeg') or imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', f"{size[1]}x{size[0]}", '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
           '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', tmp]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with mp.get_context('fork').Pool(n_workers) as pool:
        for i, rgb in enumerate(pool.imap(render_frame, tasks, chunksize=4)):
            if rgb.shape != size:
                raise RuntimeError(f"frame {i} is {rgb.shape}, expected {size}")
            proc.stdin.write(rgb.tobytes())
            if (i + 1) % n_frames == 0:
                print(f"  rendered session {tasks[i][0]} ({(i + 1) // n_frames}/{len(shown)})", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(cmd)}")
    os.replace(tmp, out_path)
    _TRACKS.clear()
    _DRAW.clear()
    return shown
