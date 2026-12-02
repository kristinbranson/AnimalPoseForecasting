"""What the evaluation needs to know about each kind of animal, one module per animal ("profile").

evaluation/evaluate.py runs the same stages for every animal; a profile supplies the animal-specific parts:

    NAME                  the animal's name, e.g. 'fly'
    PACKAGE               the package that reads its configs and builds its datasets (config.read_config or
                          animals.read_config, prepare.init_datasets), e.g. 'flyllm'
    SETTINGS              overrides of evaluate.SETTINGS, e.g. the test split and the probe categories
    DEFAULT_SHARED_FRAMES default --shared_frames (a mask of the agent-frames every compared model simulated), or ''
    REFERENCE_SIM_DIR     a directory of a reference model's simulated windows to compare the window list with,
                          or None
    test_data_path(config, settings) -> path of the test data file (the 'test' split; 'train' and 'val' are the
                          config's intrainfile and invalfile)
    load_test_track(config, path) -> dict with at least 'track': the (n_agents, n_frames, d, n_keypoints) array
                          the simulated windows index into; passed back to features()
    features(test, windows, contextl) -> (feature names, real features, simulated features, sim_frame):
                          features are dicts of (n_agents, n_frames, n_features) arrays, e.g. {'pose', 'velocity'};
                          the simulated ones are computed on the real track with every window's simulated stretch
                          written in; sim_frame is window_sim_frame's (n_agents, n_frames) array
    LOG_FEATURES          the feature types whose distributions are compared in symlog space (e.g. velocities)

Optional:
    PROBE_GROUP_SET       the train_probes.GROUP_SETS entry whose categories are probed when SETTINGS has no
                          'probe_categories' (default 'fly')
    BEHAVIORS             names of behaviors detected on real and simulated tracks (the 'behaviors' stage), with
    BEHAVIOR_CONTEXT_FRAMES   real frames each window needs before its first simulated frame for the detectors
    score_behavior(behavior, track, windows, simulated, settings, n_workers) -> dict of (n_agents, n_frames)
                          arrays, with at least 'behavior' (> 0 where the behavior happens) and 'scored' (bool)
    make_video(track, sim_dir, out_path, n_workers) -> list of (label, first simulated frame, agents, file) shown
                          (the 'video' stage)
"""
import importlib

PROFILES = {
    'fly': 'evaluation.animals.fly',
}


def get(name):
    """The profile module of animal `name`."""
    if name not in PROFILES:
        raise ValueError(f"No evaluation profile for animal {name!r}; known: {list(PROFILES)} (evaluation/animals/)")
    return importlib.import_module(PROFILES[name])


def animal_of(config):
    """The animal a config is for: its 'animal' entry, or 'fly' (configs of flyllm models have none)."""
    return config.get('animal', 'fly')
