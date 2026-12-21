"""Tests of the general parts of evaluation/: realism measures, simulation windows, and the hidden-state pass."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import cache_hidden, realism  # noqa: E402
from evaluation.utils import simulation_windows, utils  # noqa: E402
from evaluation.cache_hidden import WindowBatches, hidden_last, prepare_store, window_rows  # noqa: E402
from evaluation.scripts import apply_probes, train_probes  # noqa: E402
from evaluation.stages import SETTINGS, data_suffix  # noqa: E402


# ---------------------------------------------------------------------------
# realism
# ---------------------------------------------------------------------------

def test_symlog_is_linear_inside_and_odd():
    x = np.array([-100., -1., -0.5, 0., 0.5, 1., 100.])
    y = realism.symlog(x, linthresh=1.)
    np.testing.assert_allclose(y, -y[::-1])
    np.testing.assert_allclose(y[2:5], x[2:5] / np.log(10))
    assert np.all(np.diff(y) > 0)


def test_feature_distributions_same_vs_shifted():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(20000, 2))
    same = realism.feature_distributions(real, real.copy(), n_bins=100, kl_eps=1e-4, use_log=False)
    np.testing.assert_allclose(same['wasserstein'], 0, atol=1e-12)
    np.testing.assert_allclose(same['kl'], 0, atol=1e-12)
    shifted = realism.feature_distributions(real, real + [0., 1.], n_bins=100, kl_eps=1e-4, use_log=False)
    assert shifted['wasserstein'][0] < 1e-12 < shifted['wasserstein'][1]
    assert shifted['kl'][1] > 0.1
    with_nans = real.copy()
    with_nans[::2, 0] = np.nan
    assert np.isfinite(realism.feature_distributions(with_nans, real, 100, 1e-4, use_log=True)['kl']).all()


def test_classify_real_fake_separates_and_control_does_not():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(4000, 3))
    fake = rng.normal(size=(4000, 3)) + 3.
    acc, info = realism.classify_real_fake(real, fake, n_epochs=30, device='cpu', mlp_layers=[16])
    assert acc > 0.95 and info['n_real'] == 4000 and info['n_test'] == 1600
    control, _ = realism.classify_real_fake(real, real, n_epochs=3, device='cpu', mlp_layers=[16], control=True)
    assert 0.35 < control < 0.65


# ---------------------------------------------------------------------------
# windows
# ---------------------------------------------------------------------------

def fake_dataset(sessions, n_agents, n_frames):
    """Just what enumerate_windows and window_rows use: inputs[...].array's shape, sessions, context_length."""
    return SimpleNamespace(
        inputs={'x': SimpleNamespace(array=np.zeros((n_agents, n_frames, 1)))},
        sessions=[SimpleNamespace(agent_id=a, start_frame=s, duration=d) for a, s, d in sessions],
        context_length=4)


def test_enumerate_windows():
    # Windows lie in the stretches between consecutive frames where the set of sessions changes (here 10, 60, 90).
    # The agent of dataset session 0 is never counted as present, as in the paper's simulation script.
    ds = fake_dataset([(0, 0, 100), (1, 0, 10), (1, 10, 80), (1, 90, 10), (2, 0, 60), (2, 60, 40)],
                      n_agents=3, n_frames=100)
    ws = simulation_windows.enumerate_windows(ds, sim_len=10, first_sim_frame=5)
    assert [w['start_frame'] for w in ws] == [15, 25, 35, 45, 65, 75]
    assert [w['session'] for w in ws] == [0, 0, 0, 0, 1, 1]
    assert all(w['agents'] == [1, 2] for w in ws)
    assert ws[0]['name'] == 'session_0_startsimframe_15_agentid_1_2_simlen_10.npy'


def test_window_files_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    track = rng.normal(size=(3, 100, 2, 5)).astype(np.float32)
    contextl, sim_len = 8, 10
    for start, agents in [(20, [0, 2]), (50, [1])]:
        tracklets = rng.normal(size=(len(agents), contextl + sim_len, 2, 5)).astype(np.float32)
        tracklets[:, :contextl] = track[agents, start - contextl:start]
        name = f"session_0_startsimframe_{start}_agentid_{'_'.join(map(str, agents))}_simlen_{sim_len}.npy"
        np.save(tmp_path / name, tracklets)
    with pytest.raises(ValueError, match='does not fit'):  # 20 - 30 < 0: not simulated on this track
        simulation_windows.checked_windows(str(tmp_path), track, context_frames=30)
    ws, prompt = simulation_windows.checked_windows(str(tmp_path), track)
    assert prompt == contextl and [w['start_frame'] for w in ws] == [20, 50]
    sim_frame = simulation_windows.window_sim_frame(ws, 3, 100)
    assert sim_frame[0, 20] == 1 and sim_frame[2, 29] == 10 and sim_frame[1, 20] == 0
    track[1, 45] += 1  # a prompt frame that no longer matches
    with pytest.raises(AssertionError):
        simulation_windows.checked_windows(str(tmp_path), track)


def test_window_rows():
    ds = fake_dataset([(1, 10, 6), (0, 0, 5)], n_agents=2, n_frames=20)
    agents, frames, window_starts = window_rows(ds)
    assert agents.tolist() == [0, 0, 1, 1, 1] and frames.tolist() == [3, 4, 13, 14, 15]
    assert window_starts.tolist() == [0, 1, 10, 11, 12]  # contextl = 4: each window ends at its frame


def test_window_rows_include_short_context():
    # every frame of both sessions; a frame with fewer than 3 earlier frames in its session has its window start at
    # the session's first frame
    ds = fake_dataset([(1, 10, 6), (0, 0, 5)], n_agents=2, n_frames=20)
    agents, frames, window_starts = window_rows(ds, include_short_context=True)
    assert agents.tolist() == [0] * 5 + [1] * 6
    assert frames.tolist() == [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15]
    assert window_starts.tolist() == [0, 0, 0, 0, 1, 10, 10, 10, 10, 11, 12]


def test_window_batches_short_context():
    # each input value is 1 + agent * 100 + frame, so a window's contents name its frames; the session of agent 1 ends
    # at the data's last frame, so its short windows reach past the array
    n_frames = 16
    ds = fake_dataset([(1, 10, 6), (0, 0, 5)], n_agents=2, n_frames=n_frames)
    ds.inputs['x'].array = (1 + np.arange(2)[:, None, None] * 100 + np.arange(n_frames)[None, :, None]).astype(float)
    agents, frames, window_starts = window_rows(ds, include_short_context=True)
    batch, last_index = WindowBatches(ds, agents, frames, window_starts, batch_size=len(frames))[0]
    assert last_index.tolist() == (frames - window_starts).tolist()
    for i, (a, f, s) in enumerate(zip(agents, frames, window_starts)):
        expected = np.zeros(ds.context_length)
        expected[:f - s + 1] = 1 + a * 100 + np.arange(s, f + 1)  # the agent's frames up to f, then zeros
        np.testing.assert_array_equal(batch[i, :, 0].numpy(), expected)


# ---------------------------------------------------------------------------
# hidden states
# ---------------------------------------------------------------------------

def test_hidden_last_matches_model_forward():
    from apf.models import TransformerModel
    torch.manual_seed(0)
    model = TransformerModel(d_input=7, d_output=3, d_model=16, nhead=2, d_hid=32, nlayers=3, dropout=0.).eval()
    x = torch.randn(5, 12, 7)
    mask = torch.nn.Transformer.generate_square_subsequent_mask(12)
    with torch.no_grad():
        hidden = model(x, mask=mask, is_causal=True, return_hidden=True)['hidden']
        mine = hidden_last(model, x, [0, 2], mask)
    for k, layer in enumerate([0, 2]):
        np.testing.assert_allclose(mine[k].numpy(), np.asarray(hidden[layer])[:, -1], rtol=1e-5, atol=1e-5)


def test_hidden_last_at_last_index_ignores_later_inputs():
    # with the causal mask, the state at last_index of a window that holds zeros after last_index equals the state at
    # the last position of the window cut there
    from apf.models import TransformerModel
    torch.manual_seed(0)
    model = TransformerModel(d_input=7, d_output=3, d_model=16, nhead=2, d_hid=32, nlayers=3, dropout=0.).eval()
    x = torch.randn(4, 12, 7)
    last_index = torch.tensor([11, 3, 0, 7])
    x[torch.arange(12)[None, :] > last_index[:, None]] = 0
    mask = torch.nn.Transformer.generate_square_subsequent_mask(12)
    with torch.no_grad():
        mine = hidden_last(model, x, [0, 2], mask, last_index=last_index)
        for i, k in enumerate(last_index.tolist()):
            cut = hidden_last(model, x[i:i + 1, :k + 1], [0, 2],
                              torch.nn.Transformer.generate_square_subsequent_mask(k + 1))
            np.testing.assert_allclose(mine[:, i].numpy(), cut[:, 0].numpy(), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# cache files and probes
# ---------------------------------------------------------------------------

def test_write_json_and_save_npz(tmp_path):
    path = tmp_path / 'sub' / 'a.json'
    utils.write_json(str(path), {'x': np.arange(3), 'y': np.float32(1.5)})
    assert utils.read_json(str(path)) == {'x': [0, 1, 2], 'y': 1.5}
    utils.save_npz(str(tmp_path / 'b.npz'), a=np.ones(2))
    assert np.load(tmp_path / 'b.npz')['a'].tolist() == [1, 1]
    assert not [p for p in os.listdir(tmp_path) if p.startswith('.tmp_')]


def write_cache(cache_dir, X, labels, categories, layer=5, unit_rows=100):
    """A finished cache as cache_hidden_states writes it: prepare_store, then the hidden states and the unit markers."""
    n = len(X)
    meta = dict(model_path='model.pth', data_path=str(cache_dir), layers=[layer], n_rows=n, d_model=X.shape[1],
                contextl=4, unit_rows=unit_rows, autocast='off', augment_flip=False, categories=categories,
                causal_mask=True)
    prepare_store(str(cache_dir), meta, np.zeros(n, np.int32), np.arange(n, dtype=np.int32), labels, overwrite=False)
    out = np.load(cache_hidden.layer_path(str(cache_dir), layer), mmap_mode='r+')
    out[:] = X
    out.flush()
    return meta


def test_cache_written_and_read_back(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(250, 8)).astype(np.float32)
    labels = rng.integers(-1, 2, size=(250, 2)).astype(np.int8)
    meta = write_cache(tmp_path, X, labels, ['a', 'b'])
    with pytest.raises(RuntimeError, match='incomplete'):
        cache_hidden.load_cache(str(tmp_path), 5)
    for u in range(3):
        open(cache_hidden.unit_marker(str(tmp_path), u), 'w').close()
    agents, frames, hidden = cache_hidden.load_cache(str(tmp_path), 5)
    np.testing.assert_array_equal(hidden, X)
    assert frames.tolist() == list(range(250)) and cache_hidden.cache_layers(meta) == ['5']
    rows = np.array([3, 7, 120, 249])
    np.testing.assert_array_equal(cache_hidden.read_rows(hidden, rows, block=64), X[rows])
    np.testing.assert_array_equal(np.concatenate([x for _, x in cache_hidden.iter_blocks(hidden, rows, block=3)]),
                                  X[rows])


def test_train_and_apply_probes(tmp_path):
    """A probe learns a separable class; applying the saved probes to a cache gives train_probes' own test scores."""
    rng = np.random.default_rng(0)
    categories = ['easy', 'rare']
    for name, n in [('train', 3000), ('val', 1000)]:
        X = rng.normal(size=(n, 8)).astype(np.float32)
        labels = np.full((n, 2), -1, np.int8)
        labels[:, 0] = X[:, 0] > 0
        labels[:10, 1] = 1
        labels[10:20, 1] = 0
        write_cache(tmp_path / name, X, labels, categories, unit_rows=n)
        open(cache_hidden.unit_marker(str(tmp_path / name), 0), 'w').close()
    out = tmp_path / 'probes'
    train_probes.main([str(tmp_path / 'train'), str(tmp_path / 'val'), str(out), '--categories', *categories,
                       '--min_epochs', '3', '--max_epochs', '3', '--lr', '0.05', '--device', 'cpu'])
    trained = utils.read_json(str(out / 'layer_05' / 'results.json'))
    assert trained['classes']['easy']['test']['mcc'] > 0.9 and 'rare' in trained['skipped']
    apply_probes.main([str(out), str(tmp_path / 'val'), str(tmp_path / 'applied'), '--device', 'cpu'])
    applied = utils.read_json(str(tmp_path / 'applied' / 'layer_05' / 'results.json'))
    assert applied['classes']['easy']['test'] == trained['classes']['easy']['test']
    assert applied['groups']['selected']['mean_mcc'] == trained['groups']['selected']['mean_mcc']


def test_run_directory_suffix_names_the_data():
    defaults = dict(SETTINGS)
    assert data_suffix(defaults, defaults) == ''
    mabe22 = {**defaults, 'probe_train_data': 'val', 'probe_test_data': ['/data/test1_v3.npz']}
    assert data_suffix(mabe22, defaults) == '_probes-val-to-test1_v3'
    both = {**defaults, 'sim_data': 'val', 'probe_test_data': ['test', 'val']}
    assert data_suffix(both, defaults) == '_sim-val_probes-train-to-test+val'
