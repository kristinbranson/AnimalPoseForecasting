"""Evaluation profile of the flies (flyllm), with the settings of the paper (Eyjolfsdottir & Branson,
arXiv 2607.19548): everything fly-specific that evaluation/stages.py uses (see the README, "Adding an animal").

- Test data (the 'test' split): the config's invalfile with the MABe22 split 'testtrain' replaced by 'test2'.
- Probes: the 11 categories of the paper's probe table.
- Features: the 29 pose features of flyllm.config.posenames and their velocities.
- Behaviors: JAABA chase, wing extension and courtship (classifier set r5nowingtip) and a walking detector, scored
  on each window's real and simulated side as notebooks/jaaba_sim.py did for the paper (evaluation/jaaba_detect.py,
  flyllm/heuristic_behaviors.py).
- Video: the 11 test2 windows of the paper's sample videos (evaluation/video.py), drawn by flyllm.plotting.plot_frame.
"""
import copy
import re

import numpy as np

from apf.dataset import Data, Velocity
from evaluation import jaaba_detect, video
from evaluation.utils.simulation_windows import window_segment
from experiments.flyllm import Pose, load_data
from flyllm.config import ARENA_RADIUS_MM, featangle, featrelative, keypointnames, posenames
from flyllm.heuristic_behaviors import WALK_KEYPOINT, detect_walking
from flyllm.plotting import plot_frame
from jaaba_detect import jab_io

# Groups of probe categories (evaluation/scripts/train_probes.py --groups); the probes of every category are trained
# when SETTINGS has no 'probe_categories'
ACTION_GROUPS = {
    'fly_type': [
        'control', 'BDP_sexseparated', 'Control_RGB', '71G01', 'male71G01_femaleBDP', '65F12', '91B01',
        'BlindControl', 'aIPgpublished3_newstim', 'pC1dpublished1_newstim', 'aIPgBlind_newstim',
    ],
    'stim_control': [
        'BlindControl_offvson', 'BlindControl_offvsstrong', 'BlindControl_offvsweak', 'BlindControl_weakvsstrong',
        'BlindControl_firstvslast_strong', 'Control_RGB_offvson', 'Control_RGB_offvsstrong',
        'Control_RGB_offvsweak', 'Control_RGB_weakvsstrong', 'Control_RGB_firstvslast_strong',
    ],
    'stim_aggression': [
        'aIPgBlind_newstim_offvson', 'aIPgBlind_newstim_offvsstrong', 'aIPgBlind_newstim_offvsweak',
        'aIPgBlind_newstim_weakvsstrong', 'aIPgBlind_newstim_firstvslast_strong',
        'aIPgpublished3_newstim_offvson', 'aIPgpublished3_newstim_offvsstrong',
        'aIPgpublished3_newstim_offvsweak', 'aIPgpublished3_newstim_weakvsstrong',
        'aIPgpublished3_newstim_firstvslast_strong', 'pC1dpublished1_newstim_offvson',
        'pC1dpublished1_newstim_offvsstrong', 'pC1dpublished1_newstim_offvsweak',
        'pC1dpublished1_newstim_weakvsstrong', 'pC1dpublished1_newstim_firstvslast_strong',
    ],
    'line_cat': ['courtship', 'control_', 'blind', 'aIPg', 'aggression', 'GMR71G01', 'sexseparated'],
    'female': ['female'],
    'manual': [
        'perframe_aggression', 'perframe_chase', 'perframe_courtship', 'perframe_highfence2', 'perframe_wingext',
        'perframe_wingflick',
    ],
}

# The 11 categories of the paper's probe table
PAPER_PROBE_CATEGORIES = [
    'sexseparated', 'GMR71G01', '71G01', 'male71G01_femaleBDP', '65F12', 'male65F12_femaleBDP', '20A02',
    'male20A02_femaleBDP', 'perframe_courtship', 'perframe_chase', 'perframe_wingext',
]

SETTINGS = {
    'test_split': 'test2',
    'probe_categories': PAPER_PROBE_CATEGORIES,
    'classifier_set': 'r5nowingtip',  # JAABA classifiers (classifier_set below)
}

# The mask of fly-frames the paper's models were compared on, keys 'first' and 'all', shape (11, n_frames): the
# intersection of every paper model's simulated frames. (misc/intersect_valid_test_frames.npy, used before, holds only
# the reference model's frames.)
DEFAULT_SHARED_FRAMES = ('/groups/branson/home/eyjolfsdottire/AnimalPoseForecastingData/paper_eval/'
                         'intersect_valid_test_frames_allmodels.npy')
# The paper's reference model's simulated windows: a new model's window list is compared with them
REFERENCE_SIM_DIR = ("/groups/branson/home/eyjolfsdottire/AnimalPoseForecastingData/train_data/synthetic_test/"
                     "config_fly_llm_predvel_optimalbinning_20251113_flypredvel_20251007_20251114T194024_bestepoch200")

LOG_FEATURES = ['velocity']
BEHAVIORS = ['walking', 'jaaba_chase', 'jaaba_wingext', 'jaaba_courtship']

# ---------------------------------------------------------------------------
# Behaviors (evaluation/jaaba_detect.py)
# ---------------------------------------------------------------------------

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

# Frames of real track before each window's first simulated frame that are included in the
# segment JAABA scores. It is the same for every model, whatever its prompt length
# (contextl), so every model's ground-truth numbers are computed from the same real data.
# JAABA's output depends on the whole scored segment, not only the frames kept -- e.g. its
# 'relative' transform takes percentile bins from it -- so a model-specific segment would
# make the ground truth model-specific. It must be at least every model's contextl. The
# frames before a shorter prompt are real, continuous tracking because the cached windows
# start 512 frames into each stretch the simulation run tiled with windows.
SCORE_CONTEXTL = 512
BEHAVIOR_CONTEXT_FRAMES = SCORE_CONTEXTL  # every window is scored as 512 real + 512 simulated frames

# ---------------------------------------------------------------------------
# Video (evaluation/video.py)
# ---------------------------------------------------------------------------

# (session label in the paper videos, first simulated frame, simulated agents): the same 11 test2 windows as the
# paper-era videos (AnimalPoseForecastingData/results_test/*/simulation_samples.mp4), which are all among the
# evaluation's 1476 windows, with the same labels and frame count, so the videos of different models can be compared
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
VIDEO_FRAMES_SHOWN = 510  # the paper videos left out the last two simulated frames


def test_data_path(config, settings):
    """The config's invalfile with the training split ('testtrain') replaced by the test split."""
    test = config['invalfile'].replace('testtrain', settings['test_split'])
    if settings['test_split'] not in test.rsplit('/', 1)[-1]:
        raise ValueError(f"Could not derive the {settings['test_split']} file from {config['invalfile']}; "
                         f"pass the file itself (--sim_data, --probe_test_data)")
    return test


def load_test_track(config, path):
    """The test data as experiments/flyllm.load_data returns it (with the config's category filter and flip
    augmentation), the track as Data (n_agents, n_frames, 2, n_keypoints) with the 19 keypoints the models use."""
    Xkp, flyids, isstart, isdata, scale_perfly, useoutputmask = load_data(config, path)
    track = Data('keypoints', Xkp.T, [])
    if track.array.shape[3] > len(keypointnames):
        track = track._replace(array=np.ascontiguousarray(track.array[..., :len(keypointnames)]))
    return dict(track=track.array, track_data=track, flyids=flyids, isstart=isstart, isdata=isdata,
                scale_perfly=scale_perfly)


def features(test, windows, contextl):
    """Pose and velocity (flyllm.config posenames) of the real and of the simulated track, and sim_frame.

    The simulated track is the real one with every window's simulated stretch written in; its pose and velocity are
    computed only there (isdata), with a track start at each window's first simulated frame.
    """
    track, isdata, isstart = test['track_data'], test['isdata'], test['isstart']
    kw = dict(scale_perfly=test['scale_perfly'], flyid=test['flyids'])
    pose = Pose()(track, isdata=isdata, **kw)
    velocity = Velocity(featrelative=featrelative, featangle=featangle)(pose, isstart=isstart)

    sim_track = copy.deepcopy(track)
    sim_isdata = np.zeros_like(isdata, dtype=bool)
    sim_isstart = np.zeros_like(isstart, dtype=bool)
    sim_frame = np.zeros(track.array.shape[:2], int)
    for w in windows:
        start, stop, agents = w['start_frame'], w['start_frame'] + w['sim_len'], w['agents']
        tracklets = np.load(w['path'])
        sim_track.array[agents, start:stop] = tracklets[:, contextl:]
        sim_isdata[start:stop, agents] = True
        sim_isstart[start, agents] = True
        sim_frame[agents, start:stop] = np.arange(1, w['sim_len'] + 1)[None, :]
    sim_pose = Pose()(sim_track, isdata=sim_isdata, **kw)
    sim_velocity = Velocity(featrelative=featrelative, featangle=featangle)(sim_pose, isstart=sim_isstart)
    return list(posenames), {'pose': pose.array, 'velocity': velocity.array}, \
        {'pose': sim_pose.array, 'velocity': sim_velocity.array}, sim_frame


def score_behavior(behavior, track, windows, simulated, settings, n_workers):
    """JAABA classifier scores or walking of every window's 1024-frame segment (512 real + 512 simulated frames),
    on the real side (simulated=False) or with the simulated flies substituted (simulated=True)."""
    if behavior == 'walking':
        return walk_windows(track, windows, SCORE_CONTEXTL, simulated=simulated)
    classifier = jab_io.load_classifier(classifier_set(settings['classifier_set'])[behavior])
    return jaaba_detect.score_windows(track, windows, SCORE_CONTEXTL, classifier, simulated=simulated, pxpermm=PXPERMM,
                                   fps=FPS, n_workers=n_workers)


def walk_windows(gt_array, windows, score_contextl, simulated):
    """Run the walking detector (flyllm.heuristic_behaviors.detect_walking) over every cached window, ground truth
    or simulated.

    Mirrors jaaba_detect.score_windows: each window is handled as its own segment, score_contextl real
    frames followed by the simulated stretch, and only the simulated stretch is recorded.
    Scoring walking here rather than over the whole track keeps it on exactly the frames
    the JAABA classifiers scored, so the two can be put in one table.

    Args:
        gt_array: (n_agents, n_frames, 2, n_keypoints) float mm ground-truth keypoints.
        windows: entries from parse_windows() that fit inside the track.
        score_contextl: real frames before each first simulated frame.
        simulated: True to substitute the cached predictions, False for ground truth.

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
        walking = detect_walking(segment)
        start = window['start_frame']
        stop = start + window['sim_len']
        behavior[:, start:stop] = walking[:, score_contextl:]
        scored[:, start:stop] = ~np.isnan(segment[:, score_contextl:, 0, WALK_KEYPOINT])
    return {'behavior': behavior, 'scored': scored}


def make_video(track, sim_dir, out_path, n_workers):
    """The paper's 11 sample windows, rendered from sim_dir: every fly in grey, the simulated ones in black with a
    spotlight, wings dashed."""
    return video.make_video(track, sim_dir, out_path, PAPER_VIDEO_WINDOWS, plot_frame, VIDEO_FRAMES_SHOWN,
                            n_workers=n_workers, fps=30, dpi=80, figsize=(10, 10),
                            text_xy=(-ARENA_RADIUS_MM + 1, ARENA_RADIUS_MM - 2))
