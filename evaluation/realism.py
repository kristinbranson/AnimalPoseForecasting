"""How realistic simulated data is: per-feature distributions of real vs simulated data, and how well a classifier
tells real frames from simulated ones. Works on any (n_frames, n_features) arrays.

The measures are those of the paper (Eyjolfsdottir & Branson, arXiv 2607.19548): histograms over the real data's
range, symlog for heavy-tailed features, Wasserstein distance divided by the support, KL(real || sim), and an MLP
discriminator trained on the first part of the real and of the simulated frames. The paper's values of the number of
bins, the MLP layers and the epochs are the defaults in evaluation/stages.py (SETTINGS).
"""
import numpy as np
import torch
from scipy.stats import entropy, wasserstein_distance
from sklearn.preprocessing import StandardScaler


def symlog(x, linthresh=1.0, linscale=1.0, base=10):
    """Symmetric log: linear within +-linthresh, logarithmic outside (as matplotlib's symlog scale)."""
    x = np.asarray(x, dtype=float)
    linear_scale = linscale / np.log(base)
    abs_x = np.abs(x)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_part = np.sign(x) * (linear_scale + np.log(abs_x / linthresh) / np.log(base))
    return np.where(abs_x > linthresh, log_part, x * (linear_scale / linthresh))


def feature_distributions(gt, sim, n_bins, kl_eps, use_log):
    """Per feature (column): histograms on the real data's range, Wasserstein distance / support, KL(real || sim).

    Args:
        gt, sim: (n_frames, n_features) real and simulated values; NaNs are ignored.
        n_bins: histogram bins over the range of the real values.
        kl_eps: added to every bin's probability before computing KL.
        use_log: histogram symlog(x) with threshold std(real) / 100 instead of x (for heavy-tailed velocities).

    Returns:
        dict of arrays: edges (n_features, n_bins + 1), gt and sim (n_features, n_bins) normalized histograms,
        wasserstein, kl and linthresh (n_features,). Features with no real or no simulated values are NaN.
    """
    n_feat = gt.shape[1]
    out = {k: np.full(s, np.nan) for k, s in [('edges', (n_feat, n_bins + 1)), ('gt', (n_feat, n_bins)),
                                                ('sim', (n_feat, n_bins)), ('wasserstein', n_feat), ('kl', n_feat),
                                                ('linthresh', n_feat)]}
    for f in range(n_feat):
        g, q = gt[:, f], sim[:, f]
        g, q = g[~np.isnan(g)], q[~np.isnan(q)]
        if len(g) == 0 or len(q) == 0:
            continue
        linthresh = np.std(g) / 100
        if use_log:
            g, q = symlog(g, linthresh=linthresh), symlog(q, linthresh=linthresh)
        g_count, edges = np.histogram(g, n_bins)
        q_count, _ = np.histogram(q, edges)
        g_count, q_count = g_count / g_count.sum(), q_count / max(q_count.sum(), 1)
        mids = (edges[1:] + edges[:-1]) / 2
        support = edges[-1] - edges[0]
        out['edges'][f], out['gt'][f], out['sim'][f], out['linthresh'][f] = edges, g_count, q_count, linthresh
        out['wasserstein'][f] = wasserstein_distance(mids, mids, g_count, q_count) / support if support > 0 \
            else np.nan
        g_n, q_n = g_count + kl_eps, q_count + kl_eps
        out['kl'][f] = entropy(g_n / g_n.sum(), q_n / q_n.sum())
    return out


def classify_real_fake(real, fake, n_epochs, device, mlp_layers, control=False, train_frac=0.8, seed=0,
                       batch_size=512, eval_batch_size=65536):
    """Accuracy of an MLP telling real from simulated rows (0.5 = indistinguishable).

    Rows with a NaN are dropped, and features are standardized. The first train_frac of the real rows and of the
    simulated rows train the MLP (ReLU, sigmoid output, BCE, Adam lr 1e-3, batches of batch_size rows); the rest
    test it at threshold 0.5. With control=True, `fake` is ignored and the second half of the real rows plays the
    simulated data, which gives the accuracy to expect from real data alone.

    eval_batch_size only bounds the memory of the test pass (rows scored at once) and doesn't change the result.

    Returns:
        (test accuracy, {'n_real', 'n_sim', 'n_test'})
    """
    torch.manual_seed(seed)
    real = real[~np.isnan(real).any(1)]
    fake = fake[~np.isnan(fake).any(1)]
    if control:
        X = real
        y = np.zeros(len(X), np.float32)
        y[len(y) // 2:] = 1
    else:
        X = np.concatenate([real, fake])
        y = np.zeros(len(X), np.float32)
        y[len(real):] = 1
    n_true, n_fake = int((y == 0).sum()), int((y == 1).sum())
    train = np.concatenate([np.arange(int(n_true * train_frac)), np.arange(int(n_fake * train_frac)) + n_true])
    test = np.setdiff1d(np.arange(len(y)), train)
    scaler = StandardScaler()
    X_train = torch.tensor(scaler.fit_transform(X[train]), dtype=torch.float32, device=device)
    X_test = torch.tensor(scaler.transform(X[test]), dtype=torch.float32, device=device)
    y_train = torch.tensor(y[train], device=device)[:, None]
    y_test = torch.tensor(y[test], device=device)[:, None]

    sizes = [X.shape[1], *mlp_layers, 1]
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(torch.nn.Linear(sizes[i], sizes[i + 1]))
        layers.append(torch.nn.ReLU() if i < len(sizes) - 2 else torch.nn.Sigmoid())
    model = torch.nn.Sequential(*layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.BCELoss()
    for epoch in range(n_epochs):
        model.train()
        order = torch.randperm(len(X_train), device=device)
        for i in range(0, len(order), batch_size):
            batch = order[i:i + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(X_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        correct = 0
        for i in range(0, len(X_test), eval_batch_size):
            pred = (model(X_test[i:i + eval_batch_size]) > 0.5).float()
            correct += int((pred == y_test[i:i + eval_batch_size]).sum())
    return correct / len(X_test), {'n_real': len(real), 'n_sim': len(fake), 'n_test': len(test)}
