"""Constants for modeling the MABe22 mouse triplets: keypoints, pose features, sensory parameters.

Positions are in cm, in a frame centered on the video frame's center, with x to the right and y down in
the video image.  See mousellm/convert_mabe22.py for how the MABe22 pixel coordinates are converted.
"""
import json
import os
import pathlib
from dataclasses import dataclass

import numpy as np

codedir = pathlib.Path(__file__).parent.resolve()
DEFAULTCONFIGFILE = os.path.join(codedir, 'config_mouse_llm_default.json')
assert os.path.exists(DEFAULTCONFIGFILE), f"{DEFAULTCONFIGFILE} does not exist."

FPS = 30

# Keypoints, in the order of the MABe22 (JAX) data.  Left/right pairs must differ only in 'left'/'right',
# for flip augmentation (apf.data.get_flip_idx).
keypointnames = [
    'nose',
    'left_ear',
    'right_ear',
    'neck',
    'left_forepaw',
    'right_forepaw',
    'center',
    'left_hindpaw',
    'right_hindpaw',
    'tail_base',
    'tail_middle',
    'tail_tip',
]
keypointidx = np.arange(len(keypointnames), dtype=int)
skeleton_edges = np.array([
    [0, 1],
    [0, 2],
    [1, 3],
    [2, 3],
    [3, 6],
    [6, 9],
    [9, 10],
    [10, 11],
    [3, 4],
    [3, 5],
    [9, 7],
    [9, 8],
])

# The body frame's y axis runs from the tail base to the neck.  Its origin is set by the feature set (below).
kpheading_back = keypointnames.index('tail_base')
kpheading_front = keypointnames.index('neck')

# Pose features, from BodyCentricKP: the origin and orientation, then the x and y of every keypoint but
# the origin one (which is always (0, 0)) in the body frame.  Their names depend on the feature set (the
# origin features are named after the origin keypoint), but their number and kinds don't.
featglobal = [0, 1, 2]
featthetaglobal = 2
nfeatures = 3 + 2 * (len(keypointnames) - 1)
featrelative = np.ones(nfeatures, dtype=bool)
featrelative[featglobal] = False
featangle = np.zeros(nfeatures, dtype=bool)
featangle[featthetaglobal] = True

# Pixel to cm conversion, for pixels in the 512 x 512 frame of the MABe22 files with videos.  The 52 cm x
# 52 cm arena floor is 379 px across in the median video, centered at (256, 239) px, though both vary from
# one four-day experiment to another (mousellm/arena.py finds each sequence's arena).  Positions in cm are
# about the frame's center, ORIGIN_PX.
FRAME_SIZE_PX = 512
ORIGIN_PX = np.array([FRAME_SIZE_PX / 2, FRAME_SIZE_PX / 2])
ARENA_SIZE_CM = 52.
ARENA_SIZE_PX = 379.43
CM_PER_PX = ARENA_SIZE_CM / ARENA_SIZE_PX
ARENA_CENTER_PX = np.array([256., 238.86])
# The median arena's center, in cm
ARENA_CENTER_CM = (ARENA_CENTER_PX - ORIGIN_PX) * CM_PER_PX

# Typical nose to tail base distance, in cm (44 px, median over user train)
BODY_LENGTH_CM = 6.

SENSORY_PARAMS = {
    # vision of the other mice, from the head, in n_oma direction bins
    'n_oma': 72,
    'othermice_vision_exp': .6,
    # touch: the distance from each touch keypoint to the nearest touch_other keypoint of another mouse
    'othermice_touch_exp': 1.3,
    # vision of the arena walls, from the head, in the same n_oma direction bins, with the shortest distance
    # to a wall in each bin (mousellm.features.compute_wall_vision)
    'wall_vision_exp': .6,
    # wall distance, in feature sets that have it: the signed distance from each of some keypoints to the
    # nearest wall, in cm: positive inside the arena, negative past a wall, and capped at
    # wall_distance_max_cm inside (mousellm.features.compute_wall_distance).  So the model can tell when a
    # mouse is leaving the arena.
    'wall_distance_max_cm': BODY_LENGTH_CM,
}
# Vision, of the other mice and of the walls, reaches across the arena diagonal, and touch one body length.
SENSORY_PARAMS['othermice_vision_mult'] = 1. / ((np.sqrt(2.) * ARENA_SIZE_CM) ** SENSORY_PARAMS['othermice_vision_exp'])
SENSORY_PARAMS['wall_vision_mult'] = 1. / ((np.sqrt(2.) * ARENA_SIZE_CM) ** SENSORY_PARAMS['wall_vision_exp'])
SENSORY_PARAMS['othermice_touch_mult'] = 1. / (BODY_LENGTH_CM ** SENSORY_PARAMS['othermice_touch_exp'])

# The head point vision is from: the mean of these keypoints.
kphead = [keypointnames.index(x) for x in ['nose', 'left_ear', 'right_ear']]


@dataclass(frozen=True)
class MouseFeatureSet:
    """ Which keypoints the pose and sensory features are made from.  A config's 'mouse_feature_set' names
    one of FEATURE_SETS, so that models trained with different features can all be loaded and simulated.

    Attributes:
        name: its key in FEATURE_SETS.
        kporigin: the body frame's origin keypoint.
        kprelative: the keypoints whose body-frame positions are pose features: all but the origin.
        posenames: the pose feature names: the origin's x and y (named after its keypoint), the orientation,
            then the x and y of each of kprelative.
        kphead_front_maybe: vision faces the direction from the head point to this keypoint, or, if None,
            the body heading, tail base to neck.
        kpvision_other: the other mice's keypoints that vision of them spans.
        kptouch: the mouse's own touch keypoints.
        kptouch_other: the other mice's keypoints that touch measures the distance to.
        kpwalldistance: the keypoints whose signed distances to the nearest wall are features; none for no
            wall_distance features.
    """
    name: str
    kporigin: int
    kprelative: list[int]
    posenames: list[str]
    kphead_front_maybe: int | None
    kpvision_other: list[int]
    kptouch: list[int]
    kptouch_other: list[int]
    kpwalldistance: list[int]


def make_feature_set(name: str, origin_kpname: str, head_front_kpname_maybe: str | None,
                     vision_other_kpnames: list[str], touch_kpnames: list[str], touch_other_kpnames: list[str],
                     wall_distance_kpnames: list[str]) -> MouseFeatureSet:
    """ The MouseFeatureSet with these keypoints, given by name. """
    kporigin = keypointnames.index(origin_kpname)
    kprelative = [i for i in range(len(keypointnames)) if i != kporigin]
    posenames = [f'{origin_kpname}_x', f'{origin_kpname}_y', 'orientation'] + \
        [f'{keypointnames[i]}_{c}' for i in kprelative for c in ['x', 'y']]
    assert len(posenames) == nfeatures
    return MouseFeatureSet(
        name=name,
        kporigin=kporigin,
        kprelative=kprelative,
        posenames=posenames,
        kphead_front_maybe=None if head_front_kpname_maybe is None else keypointnames.index(head_front_kpname_maybe),
        kpvision_other=[keypointnames.index(x) for x in vision_other_kpnames],
        kptouch=[keypointnames.index(x) for x in touch_kpnames],
        kptouch_other=[keypointnames.index(x) for x in touch_other_kpnames],
        kpwalldistance=[keypointnames.index(x) for x in wall_distance_kpnames],
    )


FEATURE_SETS = {
    # The features of the no-walls, walls and pose-only models: the body frame's origin at the center
    # keypoint; vision facing the body heading, of the other mice's spine keypoints; touch of all 12 keypoints
    # to the other mice's spine and tail.
    'center_bodyvision': make_feature_set(
        'center_bodyvision',
        origin_kpname='center',
        head_front_kpname_maybe=None,
        vision_other_kpnames=['nose', 'neck', 'center', 'tail_base'],
        touch_kpnames=keypointnames,
        touch_other_kpnames=['nose', 'neck', 'center', 'tail_base', 'tail_middle'],
        wall_distance_kpnames=[],
    ),
    # Eyrun Eyjolfsdottir's features of 2026-11-18 (her mousellm/adam_mouse_features.patch):
    # - the body frame's origin at the neck, so the center keypoint is a body-relative one;
    # - vision facing the head's orientation, from the head point toward the nose, so its middle bins look
    #   ahead of the head and its first and last bins behind it;
    # - vision of every keypoint of the other mice but the tail's middle and tip, so a mouse seen end-on still
    #   spans its width (ears, paws);
    # - touch of the mouse's keypoints but the neck and center, to the other mice's nose, ears, paws and tail;
    # - the signed distance to the nearest wall of the same keypoints as touch.
    'neck_headvision': make_feature_set(
        'neck_headvision',
        origin_kpname='neck',
        head_front_kpname_maybe='nose',
        vision_other_kpnames=[k for k in keypointnames if k not in ('tail_middle', 'tail_tip')],
        touch_kpnames=[k for k in keypointnames if k not in ('neck', 'center')],
        touch_other_kpnames=['nose', 'left_ear', 'right_ear', 'left_forepaw', 'right_forepaw', 'left_hindpaw',
                             'right_hindpaw', 'tail_base', 'tail_middle', 'tail_tip'],
        wall_distance_kpnames=[k for k in keypointnames if k not in ('neck', 'center')],
    ),
}
# for configs without a 'mouse_feature_set', such as those of the models trained before there was one
DEFAULT_FEATURE_SET_NAME = 'center_bodyvision'
DEFAULT_FEATURE_SET = FEATURE_SETS[DEFAULT_FEATURE_SET_NAME]
# The default feature set's, for code that doesn't depend on the feature set (e.g. convert_mabe22's track
# breaking, which uses the center keypoint)
kporigin = DEFAULT_FEATURE_SET.kporigin
posenames = DEFAULT_FEATURE_SET.posenames


def config_feature_set(config_maybe: dict | None) -> MouseFeatureSet:
    """ The feature set config_maybe's 'mouse_feature_set' names, or the default one if it has none or is
    None. """
    name = DEFAULT_FEATURE_SET_NAME if config_maybe is None else \
        config_maybe.get('mouse_feature_set', DEFAULT_FEATURE_SET_NAME)
    if name not in FEATURE_SETS:
        raise ValueError(f"mouse_feature_set is {name!r}, but must be one of {list(FEATURE_SETS)}")
    return FEATURE_SETS[name]


def read_config(configfile, **kwargs):
    """ Reads the mouse config file named configfile, with the defaults in DEFAULTCONFIGFILE.  Names in its
    discreteidx are pose feature names of its feature set. """
    from apf.io import read_config as apf_read_config
    with open(configfile) as f:
        feature_set_name_maybe = json.load(f).get('mouse_feature_set')
    with open(DEFAULTCONFIGFILE) as f:
        default_feature_set_name = json.load(f)['mouse_feature_set']
    feature_set = FEATURE_SETS[feature_set_name_maybe or default_feature_set_name]
    config = apf_read_config(
        configfile,
        default_configfile=DEFAULTCONFIGFILE,
        posenames=feature_set.posenames,
        featglobal=featglobal,
        **kwargs,
    )
    # Binning a body-relative keypoint's velocity would be a mistake, such as naming the center keypoint's
    # center_x and center_y in a feature set whose origin isn't the center
    if config['discreteidx'] is not None and not set(config['discreteidx']) <= set(featglobal):
        raise ValueError(f"discreteidx is {list(config['discreteidx'])}, but should be among the global features "
                         f"{featglobal} ({feature_set.posenames[:3]} in the {feature_set.name} feature set)")
    return config
