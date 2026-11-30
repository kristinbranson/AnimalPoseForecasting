"""Simulation sample video of the fly evaluation (animals/fly.py), made from the evaluation's own simulated windows.

Shows the same 11 test2 windows as the paper-era videos (AnimalPoseForecastingData/results_test/*/simulation_samples.mp4),
which are all among the evaluation's 1476 windows, with the same labels and frame count, so the videos of different
models can be compared side by side. Nothing is simulated here: the frames come from the run's sim/ directory. Flies
that weren't simulated show the real track.
"""
import glob
import multiprocessing as mp
import os
import subprocess

import numpy as np

# (session label in the paper videos, first simulated frame, simulated agents)
PAPER_VIDEO_WINDOWS = [
    (0, 513, [1, 2, 3, 4, 6]),
    (115, 63231, [3, 6, 7, 8, 9]),
    (230, 124735, [1, 5, 6, 7]),
    (345, 187202, [0, 1, 3, 5, 8]),
    (460, 251469, [3, 4, 6, 7, 8]),
    (575, 314185, [0, 2, 3, 5, 7]),
    (690, 467798, [3, 6, 7, 8, 9]),
    (805, 529316, [1, 5, 6, 7]),
    (920, 591769, [0, 1, 3, 5, 8]),
    (1035, 656036, [3, 4, 6, 7, 8]),
    (1150, 718752, [0, 2, 3, 5, 7]),
]
N_FRAMES_SHOWN = 510  # the paper videos left out the last two simulated frames
FPS = 30
DPI = 80  # 10 x 10 inch figure -> 800 x 800 pixels

_TRACKS = {}  # session label -> (n_agents, N_FRAMES_SHOWN, 2, n_kp) track shown, set before the workers fork


def window_file(sim_dir, start, agents):
    pattern = f"session_*_startsimframe_{start}_agentid_{'_'.join(map(str, agents))}_simlen_*.npy"
    matches = sorted(glob.glob(os.path.join(sim_dir, pattern)))
    return matches[0] if matches else None


def plot_frame(track, frame_id, agent_ids, kp=7):
    """Every fly in grey, the simulated ones in black with a spotlight; wings dashed (as the paper videos)."""
    import matplotlib.pyplot as plt
    from flyllm.config import skeleton_edges
    from flyllm.plotting import plot_arena
    plot_arena()
    x, y = track[:, frame_id, :, :].transpose([1, 2, 0])  # n_keypoints x n_agents
    for edge in skeleton_edges:
        linestyle = '--' if 0 in edge or 1 in edge else '-'
        plt.plot(x[edge, :], y[edge, :], linestyle, color=.3 * np.ones(3), linewidth=0.8)
        plt.plot(x[edge][:, agent_ids], y[edge][:, agent_ids], linestyle + 'k', linewidth=0.8)
    plt.plot(x[kp:kp + 1, agent_ids], y[kp:kp + 1, agent_ids], 'o', markeredgecolor='none', markersize=60, alpha=0.2)


def render_frame(task):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from flyllm.config import ARENA_RADIUS_MM
    label, agents, frame_id = task
    fig = plt.figure(figsize=(10, 10), dpi=DPI)
    plot_frame(_TRACKS[label], frame_id, np.array(agents))
    plt.axis('equal')
    plt.axis('off')
    plt.text(-ARENA_RADIUS_MM + 1, ARENA_RADIUS_MM - 2, f"session: {label}, frame: {frame_id}", fontsize=12)
    fig.tight_layout()
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return rgb


def ffmpeg_exe():
    import shutil
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def make_video(track, sim_dir, out_path, n_workers=8, windows=PAPER_VIDEO_WINDOWS, n_frames=N_FRAMES_SHOWN):
    """Renders the windows (real track with the simulated flies written in) into an H.264 mp4 at out_path.

    track: (n_agents, n_frames, 2, n_kp), the test track the windows index into. Returns the windows shown.
    """
    shown = []
    for label, start, agents in windows:
        path = window_file(sim_dir, start, agents)
        if path is None:
            print(f"  session {label}: no simulated window starting at {start} for agents {agents}, left out",
                  flush=True)
            continue
        sim = np.load(path)
        prompt = sim.shape[1] - int(path.rsplit('_simlen_', 1)[1].split('.')[0])  # files hold prompt + simulation
        t = track[:, start:start + n_frames].copy()
        t[agents] = sim[:, prompt:prompt + n_frames, :, :t.shape[3]]
        _TRACKS[label] = t
        shown.append((label, start, agents, os.path.basename(path)))
    if not shown:
        raise RuntimeError(f"none of the video windows were simulated in {sim_dir}")

    tasks = [(label, agents, f) for label, _, agents, _ in shown for f in range(n_frames)]
    size = render_frame(tasks[0]).shape
    tmp = out_path + '.tmp.mp4'
    cmd = [ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', f"{size[1]}x{size[0]}", '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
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
    return shown
