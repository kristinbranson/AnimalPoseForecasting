"""Evaluation profile of the flies (flyllm), with the settings of the paper (Eyjolfsdottir & Branson,
arXiv 2607.19548). See evaluation/animals/__init__.py for what a profile provides.

- Test data (the 'test' split): the config's invalfile with the MABe22 split 'testtrain' replaced by 'test2'.
- Probes: the 11 categories of the paper's probe table.
- Features: the 29 pose features of flyllm.config.posenames and their velocities.
- Behaviors: JAABA chase, wing extension and courtship (classifier set r5nowingtip) and a walking detector, scored
  on each window's real and simulated side as notebooks/jaaba_sim.py did for the paper (animals/fly_jaaba.py).
- Video: the 11 test2 windows of the paper's sample videos (animals/fly_video.py).
"""
import copy

import numpy as np

NAME = 'fly'
PACKAGE = 'flyllm'

# The 11 categories of the paper's probe table
PAPER_PROBE_CATEGORIES = [
    'sexseparated', 'GMR71G01', '71G01', 'male71G01_femaleBDP', '65F12', 'male65F12_femaleBDP', '20A02',
    'male20A02_femaleBDP', 'perframe_courtship', 'perframe_chase', 'perframe_wingext',
]

SETTINGS = {
    'test_split': 'test2',
    'probe_categories': PAPER_PROBE_CATEGORIES,
    'classifier_set': 'r5nowingtip',  # JAABA classifiers (animals/fly_jaaba.py)
}

# The mask of fly-frames the paper's models were compared on, keys 'first' and 'all', shape (11, n_frames)
DEFAULT_SHARED_FRAMES = '/groups/branson/home/eyjolfsdottire/code/AnimalPoseForecasting/misc/intersect_valid_test_frames.npy'
# The paper's reference model's simulated windows: a new model's window list is compared with them
REFERENCE_SIM_DIR = ("/groups/branson/home/eyjolfsdottire/AnimalPoseForecastingData/train_data/synthetic_test/"
                     "config_fly_llm_predvel_optimalbinning_20251113_flypredvel_20251007_20251114T194024_bestepoch200")

LOG_FEATURES = ['velocity']
BEHAVIORS = ['walking', 'jaaba_chase', 'jaaba_wingext', 'jaaba_courtship']
BEHAVIOR_CONTEXT_FRAMES = 512  # fly_jaaba.SCORE_CONTEXTL: every window is scored as 512 real + 512 simulated frames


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
    from apf.dataset import Data
    from experiments.flyllm import load_data
    from flyllm.config import keypointnames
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
    from apf.dataset import Velocity
    from experiments.flyllm import Pose
    from flyllm.config import featangle, featrelative, posenames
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
    from evaluation.animals import fly_jaaba as J
    if behavior == 'walking':
        return J.walk_windows(track, windows, J.SCORE_CONTEXTL, simulated=simulated)
    classifier = J.jab_io.load_classifier(J.classifier_set(settings['classifier_set'])[behavior])
    return J.score_windows(track, windows, J.SCORE_CONTEXTL, classifier, simulated=simulated, n_workers=n_workers)


def make_video(track, sim_dir, out_path, n_workers):
    """The paper's 11 sample windows, rendered from sim_dir (animals/fly_video.py)."""
    from evaluation.animals import fly_video
    return fly_video.make_video(track, sim_dir, out_path, n_workers=n_workers)
