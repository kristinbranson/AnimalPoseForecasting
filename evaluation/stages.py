"""The evaluation of a trained model on held-out test data: how well it simulates, and what its hidden states encode.
The protocol is that of the paper (Eyjolfsdottir & Branson, arXiv 2607.19548). This module knows nothing about where
the stages run: evaluation/scripts/evaluate.py submits them to LSF (evaluation/utils/lsf.py), or runs them on this
machine.

A run is a directory with run.json (the model, the data and the settings) and the stages' outputs. Results go to
OUT_ROOT/<config name>_<model name>/, the large hidden-state caches to CACHE_ROOT/<same name>/.

Which data each part uses, as a split name (train, val: the config's intrainfile and invalfile; test: the profile's
test file) or a file path:
    sim_data            simulate, behaviors, realism, video (default test)
    probe_train_data    the probes' training data (default train)
    probe_test_data     the data the probes are scored on; several are scored separately (default test)
A run with other data than the defaults gets its own directory, named after them; the hidden-state caches are shared
(one per data file).

The animal-specific parts (how the test data is found and loaded, which features are compared, which behaviors are
detected, the probe categories, the video) come from the animal's profile, for now only evaluation/animals/fly.py.

Stages:
    simulate      GPU. Open-loop simulation on the test data: windows of sim_len simulated frames, every `stride`
                  frames, each prompted with the model's context length of real frames, simulating every agent present
                  (evaluation/utils/simulation_windows.py); one .npy per window in sim/. Can be split into shards
                  (e.g. an LSF array job). Skipped with an external sim_dir, which reuses existing windows.
    cache_train   GPU. Hidden states of layer probe_layer at every frame of the probes' training data
    cache_test    (evaluation/cache_hidden.py: causal mask, the model's dataset_params), and of their test data.
    probes        GPU. A linear probe per labeled category, trained on the training data's hidden states and scored
                  on each test data's (evaluation/probes.py); MCC, F1, balanced accuracy, AP.
    behaviors     CPU. The profile's behavior detectors on every window, on the real and the simulated side
                  (evaluation/jaaba_detect.py).
    realism       GPU. Feature distributions (histograms; Wasserstein distance / support, and KL) and the accuracy of
                  a real-vs-simulated discriminator (evaluation/realism.py), on the first frames_chunk_for_eval
                  simulated frames and on all of them.
    video         CPU. Sample windows rendered from sim/ (evaluation/video.py).
    summary       CPU. results.json and results.md: the headline numbers, plus behavior rates by distance to prompt.

Comparisons between models use only agent-frames every model simulated: shared_frames (keys 'first' and 'all', shape
(n_agents, n_frames)) is intersected with this model's simulated frames, and the coverage is reported. All per-frame
outputs are saved (sim/, behaviors/behavior_scores.npz, realism/distributions.npz), so several models can later be
summarized together on any frame set.
"""
import glob
import os
import shutil
import time

import numpy as np
import torch

from apf.simulation import simulate
from evaluation.animals import fly
from evaluation.cache_hidden import cache_hidden_states, is_complete, layer_tag
from evaluation.probes import train_and_score
from evaluation.realism import classify_real_fake, feature_distributions
from evaluation.utils import loading
from evaluation.utils.simulation_windows import checked_windows, enumerate_windows, window_sim_frame
from evaluation.utils.utils import n_cpus, read_json, save_npz, write_json

# The animal profile. For now there is only the flies'.
PROFILE = fly

# Settings of every animal; the profile's SETTINGS override and extend them
SETTINGS = {
    # data: a split name (train, val, test) or a file path
    'sim_data': 'test', 'probe_train_data': 'train', 'probe_test_data': ['test'],
    # simulation (the paper's)
    'test_split': 'test', 'sim_len': 512, 'first_sim_frame': 512, 'stride': None, 'sim_seed': 0,
    # comparison frames: 'first' = the first frames_chunk_for_eval simulated frames of each window
    'frames_chunk_for_eval': 64,
    # probes: min_epochs 5, max_epochs 100, lr 1e-4 as in the paper
    'probe_layer': 5, 'probe_categories': [], 'probe_min_labeled': 500,
    'probe_min_epochs': 5, 'probe_max_epochs': 100, 'probe_lr': 1e-4,
    # feature distributions and discriminator (the paper's)
    'n_bins': 1000, 'kl_eps': 1e-4, 'discr_epochs': 3, 'discr_mlp_layers': [128, 256, 128],
}

ALL_STAGES = ['simulate', 'cache_train', 'cache_test', 'probes', 'behaviors', 'realism', 'video', 'summary']
SPLITS = ['train', 'val', 'test']
DATA_SETTINGS = ['sim_data', 'probe_train_data', 'probe_test_data']
DEPENDENCIES = {
    'simulate': [], 'cache_train': [], 'cache_test': [], 'probes': ['cache_train', 'cache_test'],
    'behaviors': ['simulate'], 'realism': ['simulate'], 'video': ['simulate'],
    'summary': ['probes', 'behaviors', 'realism'],
}


# ---------------------------------------------------------------------------
# Run directory
# ---------------------------------------------------------------------------

def data_name(spec):
    """Short name of a data setting: the split name, or the file name without extension."""
    return spec if spec in SPLITS else os.path.splitext(os.path.basename(spec))[0]


def data_suffix(settings, defaults):
    """Run directory suffix for data settings that differ from the defaults, e.g. '_probes-val-to-test1_v3'."""
    suffix = ''
    if settings['sim_data'] != defaults['sim_data']:
        suffix += f"_sim-{data_name(settings['sim_data'])}"
    if (settings['probe_train_data'], settings['probe_test_data']) != (defaults['probe_train_data'],
                                                                       defaults['probe_test_data']):
        suffix += (f"_probes-{data_name(settings['probe_train_data'])}-to-"
                   + '+'.join(data_name(t) for t in settings['probe_test_data']))
    return suffix


def default_settings(profile=PROFILE):
    return {**SETTINGS, **profile.SETTINGS}


def with_data_defaults(settings, profile=PROFILE):
    """Settings with the data settings filled in from the defaults (runs started before they existed lack them)."""
    defaults = default_settings(profile)
    return {**{k: defaults[k] for k in DATA_SETTINGS}, **settings}


def stages_of(profile):
    """The stages that apply to an animal: behaviors and video only if its profile has them."""
    skip = set()
    if not getattr(profile, 'BEHAVIORS', None):
        skip.add('behaviors')
    if not hasattr(profile, 'make_video'):
        skip.add('video')
    return [s for s in ALL_STAGES if s not in skip]


class Run:
    """Paths and settings of one evaluation run, stored in RUN_DIR/run.json."""

    def __init__(self, run_dir):
        self.dir = os.path.abspath(run_dir)
        self.info = read_json(os.path.join(self.dir, 'run.json'))
        self.profile = PROFILE
        self.settings = with_data_defaults(self.info['settings'], self.profile)
        self.config_path, self.model_path = self.info['config_path'], self.info['model_path']
        self.cache_dir = self.info['cache_dir']
        self.sim_dir = self.info['sim_dir']
        self._config = None
        self.applicable = stages_of(self.profile)
        selected = self.info.get('stages') or ALL_STAGES
        self.stages = [s for s in self.applicable if s in selected]

    def path(self, *parts):
        return os.path.join(self.dir, *parts)

    def done_path(self, stage, shard=None):
        return self.path('done', stage if shard is None else f"{stage}.{shard}")

    def sim_progress(self):
        """(windows written, windows in total), or None before the window list exists."""
        path = os.path.join(self.sim_dir, 'windows.json')
        if not os.path.exists(path):
            return None
        names = [w['name'] for w in read_json(path)]
        return sum(os.path.exists(os.path.join(self.sim_dir, n)) for n in names), len(names)

    def is_done(self, stage):
        if stage not in self.applicable:
            return True
        if stage == 'simulate':
            # done when every window file exists, however many array elements wrote them
            progress = self.sim_progress()
            return self.info['external_sim'] or (progress is not None and progress[0] == progress[1])
        if stage in ('cache_train', 'cache_test'):
            # caches are shared by the runs of a model: done when every cache this run needs is complete
            return all(is_complete(cache_subdir(self, path), self.settings['probe_layer'])
                       for path in self.cache_paths(stage))
        return os.path.exists(self.done_path(stage))

    def unfinished_dependencies(self, stage, started=()):
        """The stages `stage` waits for: those it needs that are not done. Raises SystemExit if one of them is
        neither done nor started (`started`: stages that are running, queued, or run before this one)."""
        # the summary covers the stages of this run; the other stages need theirs done, or run here
        deps = [d for d in DEPENDENCIES[stage] if not self.is_done(d) and (stage != 'summary' or d in self.stages)]
        missing = [d for d in deps if d not in started]
        if missing:
            raise SystemExit(f"{stage} needs {missing}, which are neither done nor running"
                             + ('' if all(d in self.stages for d in missing) else "; add them to --stages"))
        return deps

    def mark_done(self, stage, shard=None):
        os.makedirs(self.path('done'), exist_ok=True)
        write_json(self.done_path(stage, shard), {'time': time.time(), 'host': os.uname().nodename})

    def config(self):
        """The config with the model's stored config and dataset_params overlaid."""
        if self._config is None:
            self._config = loading.load_config(self.config_path, self.model_path)
        return self._config

    def data_path(self, spec, config=None):
        """The file of a data setting: train and val are the config's intrainfile and invalfile, test the profile's
        test file; anything else is a file path."""
        if spec not in SPLITS:
            return spec
        if config is None:
            config = self.config()
        if spec == 'test':
            return self.profile.test_data_path(config, self.settings)
        return config['intrainfile' if spec == 'train' else 'invalfile']

    def cache_paths(self, stage, config=None):
        """The data files a cache stage caches: the probes' training data, or their test data."""
        if stage == 'cache_train':
            return [self.data_path(self.settings['probe_train_data'], config)]
        return [self.data_path(t, config) for t in self.settings['probe_test_data']]


# ---------------------------------------------------------------------------
# Data shared by the stages
# ---------------------------------------------------------------------------

def load_test_track(run, config):
    """The simulated data (sim_data), loaded by the profile (with 'track', the (n_agents, n_frames, d,
    n_keypoints) array the windows index)."""
    return run.profile.load_test_track(config, run.data_path(run.settings['sim_data'], config))


def comparison_frames(run, sim_frame):
    """Masks (n_agents, n_frames) of the agent-frames to compare on: 'first' (the first frames_chunk_for_eval
    simulated frames of each window) and 'all'.

    These are the frames this model simulated, intersected with the shared mask when there is one. Also returns
    how much of the shared mask this model covers (1.0 = every shared frame is simulated here too).
    """
    k = run.settings['frames_chunk_for_eval']
    own = {'first': (sim_frame > 0) & (sim_frame <= k), 'all': sim_frame > 0}
    path = run.info['shared_frames']
    if not path:
        return own, None
    shared = np.load(path, allow_pickle=True).item()
    frames, coverage = {}, {}
    for key in own:
        mask = np.zeros_like(own[key])
        n = min(mask.shape[0], shared[key].shape[0])
        if shared[key].shape[1] != mask.shape[1]:
            raise ValueError(f"{path} has {shared[key].shape[1]} frames, this test track {mask.shape[1]}")
        mask[:n] = shared[key][:n]
        frames[key] = own[key] & mask
        coverage[key] = float(frames[key].sum() / max(mask.sum(), 1))
    return frames, coverage


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def stage_simulate(run, shard=1, n_shards=1):
    """Simulates the windows k with k % n_shards == shard - 1 that aren't written yet (all of them by default)."""
    s = run.settings
    config = run.config()
    test_path = run.data_path(s['sim_data'], config)
    t0 = time.time()
    dataset, data = loading.load_dataset(config, test_path)
    contextl = dataset.context_length
    windows = enumerate_windows(dataset, s['sim_len'], s['first_sim_frame'], s['stride'])
    if run.info.get('max_windows'):  # testing
        windows = windows[:run.info['max_windows']]
    print(f"[simulate {shard}/{n_shards}] {test_path} loaded in {time.time() - t0:.0f}s; contextl {contextl}; "
          f"{len(windows)} windows", flush=True)
    os.makedirs(run.sim_dir, exist_ok=True)
    write_json(os.path.join(run.sim_dir, 'windows.json'), windows)  # every shard writes the same list
    reference_dir = getattr(run.profile, 'REFERENCE_SIM_DIR', None)
    if shard == 1 and reference_dir and os.path.isdir(reference_dir):
        reference = {os.path.basename(p) for p in glob.glob(os.path.join(reference_dir, 'session_*.npy'))}
        mine = {w['name'] for w in windows}
        print(f"[simulate] windows vs the reference model's: {len(mine & reference)} shared, "
              f"{len(mine - reference)} only here, {len(reference - mine)} only there", flush=True)

    todo = [(k, w) for k, w in enumerate(windows) if k % n_shards == shard - 1
            and not os.path.exists(os.path.join(run.sim_dir, w['name']))]
    print(f"[simulate {shard}/{n_shards}] {len(todo)} windows to simulate", flush=True)
    if todo:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.set_float32_matmul_precision('highest')  # full float32, as the paper's simulations
        model = loading.load_model(config, dataset, run.model_path, device)
        for n, (k, w) in enumerate(todo):
            t1 = time.time()
            seed = s['sim_seed'] * 1_000_003 + k
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
            _, pred_track = simulate(
                dataset=dataset, model=model, track=data['track'], pose=data['pose'], identities=data['flyids'],
                track_len=s['sim_len'] + contextl, burn_in=contextl, max_contextl=contextl,
                agent_ids=w['agents'], start_frame=w['start_frame'] - contextl)
            path = os.path.join(run.sim_dir, w['name'])
            tmp = path + '.tmp'  # not *.npy, so a partly written window is never read as one
            with open(tmp, 'wb') as f:
                np.save(f, pred_track[w['agents']])
            os.replace(tmp, path)
            print(f"[simulate {shard}/{n_shards}] {n + 1}/{len(todo)} {w['name']} ({time.time() - t1:.0f}s)",
                  flush=True)


# ---------------------------------------------------------------------------
# Hidden states and probes
# ---------------------------------------------------------------------------

def cache_subdir(run, path):
    """The cache directory of a data file (cache_hidden.py names it after the file)."""
    return os.path.join(run.cache_dir, os.path.splitext(os.path.basename(path))[0])


def stage_cache(run, stage):
    config = run.config()
    autocast = run.info.get('cache_autocast') or 'match'
    if autocast == 'match':  # the precision the model was trained with
        autocast = 'bf16' if config.get('use_autocast') else 'off'
    cache_hidden_states(run.config_path, run.model_path, run.cache_dir, str(run.settings['probe_layer']),
                        run.cache_paths(stage, config), autocast=autocast, unit_rows=50_000)


def probe_results_paths(run):
    """{test data name: results.json of the probes scored on it}, as probes.train_and_score lays them out."""
    tests = run.settings['probe_test_data']
    layer = f"layer_{layer_tag(run.settings['probe_layer'])}"
    if len(tests) == 1:
        return {data_name(tests[0]): run.path('probes', layer, 'results.json')}
    config = run.config()
    return {data_name(t): run.path('probes', os.path.basename(cache_subdir(run, run.data_path(t, config))), layer,
                                   'results.json') for t in tests}


def stage_probes(run):
    s = run.settings
    config = run.config()
    group_map = {'selected': s['probe_categories']} if s['probe_categories'] else run.profile.ACTION_GROUPS
    train_cache = cache_subdir(run, run.cache_paths('cache_train', config)[0])
    test_caches = [cache_subdir(run, p) for p in run.cache_paths('cache_test', config)]
    train_and_score(train_cache, test_caches, run.path('probes'), group_map, layers=[str(s['probe_layer'])],
                    lr=s['probe_lr'], min_epochs=s['probe_min_epochs'], max_epochs=s['probe_max_epochs'],
                    min_labeled=s['probe_min_labeled'], overwrite=True)
    run.mark_done('probes')


# ---------------------------------------------------------------------------
# Behaviors
# ---------------------------------------------------------------------------

def stage_behaviors(run):
    config = run.config()
    t0 = time.time()
    track = load_test_track(run, config)['track']
    print(f"test track {track.shape} loaded in {time.time() - t0:.0f}s", flush=True)
    windows, _ = checked_windows(run.sim_dir, track, run.profile.BEHAVIOR_CONTEXT_FRAMES,
                                 run.info.get('max_windows'))
    out_dir = run.path('behaviors')
    os.makedirs(out_dir, exist_ok=True)
    arrays = {'sim_frame': window_sim_frame(windows, *track.shape[:2])}
    for behavior in run.profile.BEHAVIORS:
        for side, simulated in [('gt', False), ('sim', True)]:
            part = os.path.join(out_dir, f"part_{side}_{behavior}.npz")
            if not os.path.exists(part):
                t1 = time.time()
                result = run.profile.score_behavior(behavior, track, windows, simulated, run.settings, n_cpus())
                save_npz(part, **result)
                on = result['behavior'][result['scored']]
                print(f"  {behavior:<16} {side:<4} {time.time() - t1:6.0f}s  {100 * on.mean():.2f}% of "
                      f"{on.size} scored agent-frames", flush=True)
            with np.load(part) as z:
                for key in z.files:
                    arrays[f"{side}_{key}_{behavior}"] = z[key]
    save_npz(os.path.join(out_dir, 'behavior_scores.npz'), **arrays)
    for part in glob.glob(os.path.join(out_dir, 'part_*.npz')):
        os.remove(part)
    run.mark_done('behaviors')


# ---------------------------------------------------------------------------
# Feature distributions and discriminator
# ---------------------------------------------------------------------------

def stage_realism(run):
    s = run.settings
    config = run.config()
    t0 = time.time()
    test = load_test_track(run, config)
    print(f"test track {test['track'].shape} loaded in {time.time() - t0:.0f}s", flush=True)
    windows, contextl = checked_windows(run.sim_dir, test['track'], run.profile.BEHAVIOR_CONTEXT_FRAMES,
                                        run.info.get('max_windows'))
    names, gt, sim, sim_frame = run.profile.features(test, windows, contextl)
    frames, coverage = comparison_frames(run, sim_frame)
    print(f"comparison frames: { {k: int(v.sum()) for k, v in frames.items()} }, coverage of the shared frames "
          f"{coverage}", flush=True)
    out_dir = run.path('realism')
    os.makedirs(out_dir, exist_ok=True)

    arrays, rows = {'feature_names': np.array(names)}, []
    for frame_type, valid in frames.items():
        for datatype in gt:
            d = feature_distributions(gt[datatype][valid], sim[datatype][valid], s['n_bins'], s['kl_eps'],
                                      use_log=datatype in run.profile.LOG_FEATURES)
            for key, value in d.items():
                arrays[f"{datatype}_{frame_type}_{key}"] = value
            for f, name in enumerate(names):
                rows.append([frame_type, datatype, name, d['wasserstein'][f], d['kl'][f]])
            print(f"  {datatype:<8} {frame_type:<5} mean Wasserstein/support {np.nanmean(d['wasserstein']):.4f}, "
                  f"mean KL {np.nanmean(d['kl']):.4f}", flush=True)
    save_npz(os.path.join(out_dir, 'distributions.npz'), **arrays)
    with open(os.path.join(out_dir, 'distances.csv'), 'w') as f:
        f.write('frames,datatype,feature,wasserstein_over_support,kl\n')
        for r in rows:
            f.write(','.join(str(x) for x in r) + '\n')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    discrimination = {}
    for frame_type, valid in frames.items():
        for datatype in gt:
            real, fake = gt[datatype][valid], sim[datatype][valid]
            acc, info = classify_real_fake(real, fake, s['discr_epochs'], device, s['discr_mlp_layers'])
            ctrl, _ = classify_real_fake(real, real, 2 * s['discr_epochs'], device, s['discr_mlp_layers'],
                                         control=True)
            discrimination[f"{datatype}_{frame_type}"] = {'accuracy': acc, 'control_accuracy': ctrl, **info}
            print(f"  discriminator {datatype:<8} {frame_type:<5} accuracy {acc:.3f} (real vs real {ctrl:.3f})",
                  flush=True)
    write_json(os.path.join(out_dir, 'discrimination.json'),
               {'discrimination': discrimination, 'coverage_of_shared_frames': coverage,
                'n_frames': {k: int(v.sum()) for k, v in frames.items()}})
    run.mark_done('realism')


# ---------------------------------------------------------------------------
# Video and summary
# ---------------------------------------------------------------------------

def stage_video(run):
    config = run.config()
    test = load_test_track(run, config)
    os.makedirs(run.path('video'), exist_ok=True)
    out_path = run.path('video', 'simulation_samples.mp4')
    shown = run.profile.make_video(test['track'], run.sim_dir, out_path, n_cpus())
    write_json(run.path('video', 'windows.json'),
               [dict(label=l, first_sim_frame=st, agents=a, file=f) for l, st, a, f in shown])
    print(f"{len(shown)} windows -> {out_path}", flush=True)
    run.mark_done('video')


def behavior_summary(run):
    with np.load(run.path('behaviors', 'behavior_scores.npz')) as z:
        sim_frame = z['sim_frame']
        frames, coverage = comparison_frames(run, sim_frame)
        out = {'coverage_of_shared_frames': coverage, 'by_frames': {}, 'by_distance_to_prompt': {}}
        all_frames = frames['all']
        dtp = sim_frame.astype(int)
        for b in run.profile.BEHAVIORS:
            scored = z[f'gt_scored_{b}'] & z[f'sim_scored_{b}']
            gt_on, sim_on = z[f'gt_behavior_{b}'] > 0, z[f'sim_behavior_{b}'] > 0
            for frame_type, valid in frames.items():
                v = valid & scored
                real, sim = float(gt_on[v].mean()), float(sim_on[v].mean())
                out['by_frames'].setdefault(frame_type, {})[b] = {
                    'real_fraction': real, 'sim_fraction': sim, 'relative_error': (sim - real) / real if real else
                    float('nan'), 'n_frames': int(v.sum())}
            v = all_frames & scored
            n = np.bincount(dtp[v], minlength=run.settings['sim_len'] + 1)
            out['by_distance_to_prompt'][b] = {
                'n_frames': n[1:].tolist(),
                'real_on': np.bincount(dtp[v], weights=gt_on[v], minlength=len(n))[1:].astype(int).tolist(),
                'sim_on': np.bincount(dtp[v], weights=sim_on[v], minlength=len(n))[1:].astype(int).tolist()}
    return out


def probe_summary(results_path, categories):
    probes = read_json(results_path)
    group = 'selected' if categories else None
    return {
        'train_cache': probes['train_cache'], 'test_cache': probes['test_cache'],
        'mean_mcc': probes['groups'][group]['mean_mcc'] if group else None, 'groups': probes['groups'],
        'skipped': probes['skipped'],
        'classes': {name: {**{k: r['test'][k] for k in ['mcc', 'f1', 'balanced_accuracy', 'average_precision']},
                           **{k: r[k] for k in ['n_train_pos', 'n_train_neg', 'n_test_pos', 'n_test_neg']}}
                    for name, r in probes['classes'].items() if r['test'] is not None and 'mcc' in r['test']}}


def stage_summary(run):
    """results.json and results.md, with the parts of this run's stages (probes, behaviors, realism)."""
    s = run.settings
    k = s['frames_chunk_for_eval']
    frame_labels = [('first', f'first {k}'), ('all', f"all {s['sim_len']}")]
    results = {'config_path': run.config_path, 'model_path': run.model_path, 'settings': s}
    lines = [f"# {os.path.basename(run.dir)}", "", f"config `{run.config_path}`  ", f"model `{run.model_path}`"]
    if 'probes' in run.stages:
        results['probes'] = {name: probe_summary(path, s['probe_categories'])
                             for name, path in probe_results_paths(run).items()}
        for name, p in results['probes'].items():
            lines += ["", f"## Probes (layer {s['probe_layer']}, trained on "
                          f"{os.path.basename(p['train_cache'])}, scored on {os.path.basename(p['test_cache'])})", "",
                      "| category | MCC | F1 | balanced acc. | AP | train pos / neg | test pos / neg |",
                      "|---|---|---|---|---|---|---|"]
            for cat in s['probe_categories'] or sorted(p['classes']):
                r = p['classes'].get(cat)
                if r is None:
                    lines.append(f"| {cat} | skipped: {p['skipped'].get(cat, 'no test labels')} | | | | | |")
                else:
                    lines.append(f"| {cat} | {r['mcc']:.3f} | {r['f1']:.3f} | {r['balanced_accuracy']:.3f} | "
                                 f"{r['average_precision']:.3f} | {r['n_train_pos']} / {r['n_train_neg']} | "
                                 f"{r['n_test_pos']} / {r['n_test_neg']} |")
            if p['mean_mcc'] is not None:
                lines.append(f"| **mean** | **{p['mean_mcc']:.3f}** | | | | | |")
    if 'behaviors' in run.stages or 'realism' in run.stages:
        results['sim_dir'] = run.sim_dir
        lines += ["", f"simulations `{run.sim_dir}`"]
    if 'behaviors' in run.stages:
        results['behaviors'] = behavior_summary(run)
        lines += ["", f"Comparison frames: coverage of the shared frames "
                      f"{results['behaviors']['coverage_of_shared_frames']}",
                  "", "## Behavior fraction of time (real vs simulated)", "",
                  "| frames | behavior | real | simulated | relative error (sim - real) / real |", "|---|---|---|---|---|"]
        for frame_type, label in frame_labels:
            for b, r in results['behaviors']['by_frames'][frame_type].items():
                lines.append(f"| {label} | {b} | {r['real_fraction']:.3f} | {r['sim_fraction']:.3f} | "
                             f"{r['relative_error']:+.3f} |")
    if 'realism' in run.stages:
        with np.load(run.path('realism', 'distributions.npz')) as z:
            names = z['feature_names'].tolist()
            datatypes = sorted({key.split('_')[0] for key in z.files if key != 'feature_names'})
            results['feature_distributions'] = {
                frame_type: {datatype: {
                    'mean_wasserstein_over_support': float(np.nanmean(z[f'{datatype}_{frame_type}_wasserstein'])),
                    'mean_kl': float(np.nanmean(z[f'{datatype}_{frame_type}_kl'])),
                    'wasserstein_over_support': dict(zip(names, z[f'{datatype}_{frame_type}_wasserstein'].tolist()))}
                    for datatype in datatypes} for frame_type in ['first', 'all']}
        realism = read_json(run.path('realism', 'discrimination.json'))
        results['discrimination'] = realism['discrimination']
        lines += ["", f"## Feature distributions (mean over the {len(names)} features; coverage of the shared "
                      f"frames {realism['coverage_of_shared_frames']})", "",
                  "| frames | features | Wasserstein / support | KL |", "|---|---|---|---|"]
        for frame_type, label in frame_labels:
            for datatype, r in results['feature_distributions'][frame_type].items():
                lines.append(f"| {label} | {datatype} | {r['mean_wasserstein_over_support']:.4f} | "
                             f"{r['mean_kl']:.4f} |")
        lines += ["", "## Real-vs-simulated discriminator accuracy", "",
                  "| frames | features | accuracy | real vs real |", "|---|---|---|---|"]
        for key, r in results['discrimination'].items():
            datatype, frame_type = key.rsplit('_', 1)
            lines.append(f"| {frame_type} | {datatype} | {r['accuracy']:.3f} | {r['control_accuracy']:.3f} |")
    write_json(run.path('results.json'), results)
    with open(run.path('results.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    run.mark_done('summary')


# ---------------------------------------------------------------------------
# Running the stages
# ---------------------------------------------------------------------------

def run_stage(name, run_dir, shard=1, n_shards=1):
    """Runs one stage of the run in run_dir in this process (shard i of n: simulate only)."""
    run = Run(run_dir)
    part = f" {shard}/{n_shards}" if n_shards > 1 else ''
    print(f"=== stage {name}{part} of {run.dir} on {os.uname().nodename} ===", flush=True)
    t0 = time.time()
    if name == 'simulate':
        stage_simulate(run, shard, n_shards)
    elif name in ('cache_train', 'cache_test'):
        stage_cache(run, name)
    else:
        {'probes': stage_probes, 'behaviors': stage_behaviors, 'realism': stage_realism, 'video': stage_video,
         'summary': stage_summary}[name](run)
    print(f"=== stage {name} done in {(time.time() - t0) / 60:.1f} min ===", flush=True)


def run_local(run):
    """Runs every unfinished stage of the run, one after the other, in this process."""
    todo = [stage for stage in run.stages if not run.is_done(stage)]
    for stage in run.stages:
        print(f"  {stage:<12} {'to run' if stage in todo else 'done'}")
    for k, stage in enumerate(todo):
        run.unfinished_dependencies(stage, started=todo[:k])
        run_stage(stage, run.dir)


def print_status(run, active=None):
    """What is done, and, given {stage: {'state', 'job_id', 'reason'}} of a scheduler's jobs (`active`), queued or
    running, with the reason a job is pending."""
    active = active or {}
    print(f"Run:   {run.dir}\nCache: {run.cache_dir}\nSims:  {run.sim_dir}\n")
    for stage in run.stages:
        if run.is_done(stage):
            state = 'done'
        elif stage in active:
            a = active[stage]
            state = f"{a['state']} (job {a['job_id']})" + (f": {a['reason']}" if a.get('reason') else '')
        else:
            state = 'not done'
            logs = sorted(glob.glob(run.path('logs', f"{stage}_*.log")), key=os.path.getmtime)
            if logs:
                state += f" (last log: {logs[-1]})"
        if stage == 'simulate' and not run.info['external_sim'] and run.sim_progress():
            state += " [%d/%d windows written]" % run.sim_progress()
        print(f"  {stage:<12} {state}")
    submit_logs = sorted(glob.glob(run.path('logs', 'submit_*.log')))
    if submit_logs:
        print(f"\nLast submit: {submit_logs[-1]}")
    if os.path.exists(run.path('results.md')):
        print(f"\nResults: {run.path('results.md')}")


def create_run(config_path, model_path, out_root, cache_root, data=None, sim_dir=None, shared_frames=None,
               stages=None, cache_autocast='match', max_windows=None, force=False, existing_only=False):
    """Creates the run directory of a model, or checks that an existing one has the same settings; returns its Run.

    Args:
        data: {data setting: split name or file path(s)} overriding the defaults (sim_data, probe_train_data,
            probe_test_data).
        sim_dir: reuse these simulation windows instead of simulating.
        shared_frames: mask of the agent-frames every compared model simulated (None: the profile's, if sim_data is
            the test split; '': none).
        stages: run only these stages (None: all).
        cache_autocast: precision of the hidden-state pass: 'match' = bf16 if the model was trained with autocast.
        max_windows: use only the first windows (testing).
        force: start the run over (deleting its results) if its settings changed, instead of failing.
        existing_only: only return the Run of an existing directory (e.g. to print its status), changing nothing.
    """
    config_path, model_path = os.path.abspath(config_path), os.path.abspath(model_path)
    for path in [config_path, model_path]:
        if not os.path.exists(path):
            raise SystemExit(f"Not found: {path}")
    defaults = default_settings()
    settings = dict(defaults)
    for key, value in (data or {}).items():
        if value is None:
            continue
        specs = value if isinstance(value, list) else [value]
        for spec in specs:
            if spec not in SPLITS and not os.path.exists(spec):
                raise SystemExit(f"--{key}: {spec} is neither a split ({SPLITS}) nor an existing file")
        specs = [spec if spec in SPLITS else os.path.abspath(spec) for spec in specs]
        settings[key] = specs if isinstance(value, list) else specs[0]
    if shared_frames is None:  # the profile's shared frames are a mask of its test data
        shared_frames = PROFILE.DEFAULT_SHARED_FRAMES if settings['sim_data'] == 'test' else ''
    if shared_frames and not os.path.exists(shared_frames):
        raise SystemExit(f"Shared frames file not found: {shared_frames} (pass --shared_frames '' for none)")
    name = '_'.join(os.path.splitext(os.path.basename(path))[0] for path in [config_path, model_path])
    run_dir = os.path.join(out_root, name + data_suffix(settings, defaults))
    info = {
        'config_path': config_path, 'model_path': model_path,
        'model_mtime': os.path.getmtime(model_path), 'model_size': os.path.getsize(model_path),
        'settings': settings, 'cache_dir': os.path.join(cache_root, name),
        'sim_dir': os.path.abspath(sim_dir) if sim_dir else os.path.join(run_dir, 'sim'),
        'external_sim': bool(sim_dir), 'shared_frames': os.path.abspath(shared_frames) if shared_frames else '',
        'cache_autocast': cache_autocast, 'max_windows': max_windows, 'stages': stages,
    }
    run_file = os.path.join(run_dir, 'run.json')
    if existing_only:
        if not os.path.exists(run_file):
            raise SystemExit(f"No run at {run_dir}")
        return Run(run_dir)
    if os.path.exists(run_file):
        old = read_json(run_file)
        old['settings'] = with_data_defaults(old['settings'])
        changed = [k for k in info if k != 'stages' and old.get(k) != info[k]]
        if changed and not force:
            raise SystemExit(f"{run_dir} was started with different {changed}; restore them, or pass --force to "
                             f"delete its results and start over")
        if changed:
            print(f"Deleting {run_dir} (settings changed: {changed})")
            shutil.rmtree(run_dir)
    write_json(run_file, info)
    return Run(run_dir)
