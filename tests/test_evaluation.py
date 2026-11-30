"""Tests of the general parts of evaluation/: realism measures, simulation windows, and the hidden-state pass."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import realism, windows  # noqa: E402
from evaluation.cache_hidden import hidden_last, window_rows  # noqa: E402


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
    ws = windows.enumerate_windows(ds, sim_len=10, first_sim_frame=5)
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
    ws, prompt = windows.checked_windows(str(tmp_path), track, context_frames=30)
    assert prompt == contextl and [w['start_frame'] for w in ws] == [50]  # 20 - 30 < 0
    ws, _ = windows.checked_windows(str(tmp_path), track)
    assert len(ws) == 2
    sim_frame = windows.window_sim_frame(ws, 3, 100)
    assert sim_frame[0, 20] == 1 and sim_frame[2, 29] == 10 and sim_frame[1, 20] == 0
    track[1, 45] += 1  # a prompt frame that no longer matches
    with pytest.raises(AssertionError):
        windows.checked_windows(str(tmp_path), track)


def test_window_rows():
    ds = fake_dataset([(1, 10, 6), (0, 0, 5)], n_agents=2, n_frames=20)
    agents, frames = window_rows(ds)
    assert agents.tolist() == [0, 0, 1, 1, 1] and frames.tolist() == [3, 4, 13, 14, 15]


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
