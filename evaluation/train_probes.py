"""Train linear probes on cached hidden states and score them on a test cache.

    python -m evaluation.train_probes TRAIN_CACHE TEST_CACHE [TEST_CACHE ...] OUT_DIR [--layers 4 9] [--groups fly_type manual]

TRAIN_CACHE and TEST_CACHE are data directories written by evaluation/cache_hidden.py (e.g. CACHE_DIR/testtrain and
CACHE_DIR/test1), which hold the hidden states and the behavior labels of each row.

Reproduces the probes of experiments/alldata_evaluation.py (eval branch, apf.ml.train_binary_classifier with
min_epochs=5, max_epochs=100): per behavior class, a linear classifier with a sigmoid, trained with BCE and Adam
(lr 1e-4) on batches that are half positive and half negative, with the same per-class schedule:
    n_min = min(n_pos, n_neg); batch 8 if 2*n_min < 5000, 128 if 2*n_min > 100000, else 32
    each epoch: shuffle both sides and step through n_min of each, half a batch of each per step
    epochs: max_epochs, or for 2*n_min > 100000: 25000 // (n_min // half batch), clipped to [min_epochs, max_epochs]
Test scores: F1, balanced accuracy and MCC at threshold 0.5 (plus average precision); group scores average them over
the classes of each group in the --group_set (ACTION_GROUPS for the flies, MOUSE_GROUPS_* for the MABe22 mice), or of
--categories (one group named 'selected').

Continuous categories (a cache's 'continuous_categories', e.g. the mice's experiment_day and time_of_day, which
MABe22 scores with MSE) get a ridge regression probe instead, as the MABe22 evaluation (sklearn Ridge, alpha 1.0,
unpenalized intercept), solved in closed form on all labeled training rows; it is scored with the test MSE (also
reported: R^2 and the MSE of predicting the training mean). Groups of them report mean_mse.

To be fast, all classes are trained together: each step gathers every active class's batch, and the gradients and
Adam updates are computed per class (independent probes, each with its own Adam step count, as if trained
separately). The training features are kept on the GPU if they fit, otherwise in CPU memory, with a background
thread gathering the next steps' rows while the GPU computes.

Output in OUT_DIR/:
    class_counts.json/.csv  per requested class: positive and negative rows in train and test, whether it was
                   trained, and why not (e.g. too few training labels)
and in OUT_DIR/layer_XX/:
    probes.pt      weights (n_classes, d_model) and biases of all probes, class names, schedules, settings
    results.json   per class: test and train F1, balanced accuracy, precision, recall, average precision, counts,
                   schedule, MCC; per group: mean F1, balanced accuracy, AP and MCC, and the classes they average
    results.csv    the per-class table
    losses.json    per class, the mean training loss of each epoch
    test_scores.npy  optional (--save_scores): (n_test_rows, n_classes) float16 probabilities, NaN where unlabeled
    test_predictions_continuous.npy  optional (--save_scores): (n_test_rows, n_continuous) float32 ridge predictions
With several test caches (TRAIN_CACHE TEST_CACHE1 TEST_CACHE2 ... OUT_DIR), the probes are trained once and each test
cache is scored separately, into OUT_DIR/<test cache directory name>/ (class_counts.* and layer_XX/ as above).
"""
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from evaluation.lsf import limit_threads_to_lsf_slots  # noqa: E402

limit_threads_to_lsf_slots()  # before numpy and torch are imported

import argparse
import csv
import json
import math
import queue
import threading
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score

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


# MABe22 mouse triplets (Sun et al. 2023, Table 2 and Table 6): Exp. day and Time of day are scored with MSE, the
# rest with F1; "Mouse manual behaviors consist of chase, huddle, face sniff, anal sniff".
# round2 (the video round, whose numbers the paper's mouse table reports) re-annotated these four behaviors on 400
# sequences with their own split (the round2_behaviors files): 'manual' there.
MOUSE_CONDITION_GROUPS = {'exp_day': ['experiment_day'], 'time_of_day': ['time_of_day'], 'strain': ['strain'],
                          'lights': ['lights']}
# The original 13-task labels (both rounds): chases, huddles, oral_oral_contact (face sniff) and
# oral_genital_contact (anal sniff) are the paper's four manual behaviors; the other five are not in its table.
MOUSE_ORIGINAL_MANUAL = {'manual_original': ['chases', 'huddles', 'oral_oral_contact', 'oral_genital_contact'],
                         'other_behaviors': ['approaches', 'close', 'contact', 'oral_ear_contact', 'watching']}
# Table 16 (Appendix F) of the MABe22 paper: the trajectory benchmark on round1 (the keypoint challenge), with the
# same PCA / TVAE / T-Perceiver / T-GPT methods as its fly table, plus T-PointNet and T-BERT. "Movement consists of
# approach and chase behaviors, and Contact consists of close, contact, huddle, oral-ear contact, oral-genital contact,
# and oral-oral contact behaviors."
MOUSE_TRAJECTORY_GROUPS = {
    'exp_day': ['experiment_day'], 'time_of_day': ['time_of_day'], 'strain': ['strain'],
    'movement': ['approaches', 'chases'],
    'contact': ['close', 'contact', 'huddles', 'oral_ear_contact', 'oral_genital_contact', 'oral_oral_contact'],
    'watching': ['watching'], 'lights': ['lights'],
}
GROUP_SETS = {
    'fly': ACTION_GROUPS,
    'mouse_trajectory': MOUSE_TRAJECTORY_GROUPS,                         # round1 files: Table 16's columns
    'mouse': {**MOUSE_CONDITION_GROUPS, **MOUSE_ORIGINAL_MANUAL},        # round1 or round2 files
    'mouse_behaviors': {'manual': ['chase', 'three_huddle', 'face_sniff', 'anal_sniff']},  # round2_behaviors files
}


# ---------------------------------------------------------------------------
# Cache access
# ---------------------------------------------------------------------------

def read_meta(cache_dir):
    with open(os.path.join(cache_dir, 'meta.json')) as f:
        return json.load(f)


def check_complete(cache_dir, meta):
    n_units = math.ceil(meta['n_rows'] / meta['unit_rows'])
    missing = [u for u in range(n_units) if not os.path.exists(os.path.join(cache_dir, 'done', f'unit_{u:05d}'))]
    if missing:
        raise RuntimeError(f"{cache_dir} is incomplete ({len(missing)}/{n_units} units missing)")


def layer_tag(layer):
    """File/folder name of a layer: 4 -> '04', and derived layers such as '4.5' -> '04.5'."""
    head, _, tail = str(layer).partition('.')
    return f"{int(head):02d}" + (f".{tail}" if tail else '')


def cache_layers(meta):
    """Layer names in a cache: the model's layers, and derived ones (e.g. a bottleneck '4.5')."""
    return [str(l) for l in meta['layers']] + list(meta.get('derived_layers', {}))


def layer_array(cache_dir, layer):
    return np.load(os.path.join(cache_dir, f'layer_{layer_tag(layer)}.npy'), mmap_mode='r')


def read_rows(array, rows, block=1 << 16):
    """array[rows] for sorted rows, reading the memmap block by block (sequential reads, skipping empty blocks)."""
    out = np.empty((len(rows), array.shape[1]), np.float32)
    starts = np.searchsorted(rows, np.arange(0, array.shape[0] + block, block))
    for b in range(len(starts) - 1):
        i0, i1 = starts[b], starts[b + 1]
        if i1 > i0:
            chunk = np.asarray(array[b * block:(b + 1) * block])
            out[i0:i1] = chunk[rows[i0:i1] - b * block]
    return out


def iter_blocks(array, rows, block=1 << 18):
    """Yields (start index into rows, features array[rows[start:start+block]]) for sorted rows."""
    for i in range(0, len(rows), block):
        r = rows[i:i + block]
        yield i, np.asarray(array[r[0]:r[-1] + 1])[r - r[0]]


# ---------------------------------------------------------------------------
# Schedule (as apf.ml.train_binary_classifier)
# ---------------------------------------------------------------------------

def schedule(n_pos, n_neg, min_epochs, max_epochs, n_batch_iter=25000):
    n_min = min(n_pos, n_neg)
    n_frames = 2 * n_min
    batch_size = 32
    n_epochs = max_epochs
    if n_frames < 5000:
        batch_size = 8
    if n_frames > 100000:
        batch_size = 128
    half = batch_size // 2
    if n_frames > 100000:
        n_epochs = int(np.clip(n_batch_iter // (n_min // half), min_epochs, max_epochs))
    steps_per_epoch = math.ceil(n_min / half)
    return {'n_min': n_min, 'batch_size': batch_size, 'half_batch': half, 'n_epochs': n_epochs,
            'steps_per_epoch': steps_per_epoch, 'n_steps': n_epochs * steps_per_epoch}


class ClassSampler:
    """The batches of one class, as in train_binary_classifier: each epoch, a permutation of each side, stepped
    through n_min of each, half a batch at a time (the last batch may be smaller)."""

    def __init__(self, pos, neg, sched, rng):
        self.pos, self.neg, self.s, self.rng = pos, neg, sched, rng
        self.epoch, self.step = 0, 0  # epoch, and step within it
        self._new_epoch()

    def _new_epoch(self):
        h, n_min, spe = self.s['half_batch'], self.s['n_min'], self.s['steps_per_epoch']
        mats = []
        for rows in [self.pos, self.neg]:
            m = np.full(spe * h, -1, np.int64)                    # -1: missing from the last, partial batch
            m[:n_min] = rows[self.rng.permutation(len(rows))[:n_min]]
            mats.append(m.reshape(spe, h))
        self.P, self.N = mats

    def take(self, n):
        """The next n steps (fewer at the end of training): pos (n, h), neg (n, h) row indices (-1: none), epochs."""
        P, N, E = [], [], []
        while n > 0 and self.epoch < self.s['n_epochs']:
            k = min(n, self.s['steps_per_epoch'] - self.step)
            P.append(self.P[self.step:self.step + k])
            N.append(self.N[self.step:self.step + k])
            E.append(np.full(k, self.epoch))
            self.step += k
            n -= k
            if self.step == self.s['steps_per_epoch']:
                self.epoch, self.step = self.epoch + 1, 0
                if self.epoch < self.s['n_epochs']:
                    self._new_epoch()
        h = self.s['half_batch']
        if not P:
            return np.zeros((0, h), np.int64), np.zeros((0, h), np.int64), np.zeros(0, np.int64)
        return np.concatenate(P), np.concatenate(N), np.concatenate(E)


def batch_producer(samplers, scheds, X, device, out_queue, stop, chunk=16):
    """Builds the batches of all active classes, `chunk` steps at a time, as padded (steps, classes, batch) arrays.

    If X is in CPU memory, also gathers the features of each chunk into a pinned buffer and copies them to the GPU
    on a side stream, so this overlaps with the training on the main stream.
    """
    n_steps = [s['n_steps'] for s in scheds]
    side = torch.cuda.Stream(device) if X.device.type == 'cpu' and device.type == 'cuda' else None
    buffers, events = [], []
    for start in range(0, max(n_steps), chunk):
        if stop.is_set():
            return
        active = [k for k in range(len(samplers)) if start < n_steps[k]]
        S = min(chunk, max(n_steps[k] for k in active) - start)
        B = 2 * max(scheds[k]['half_batch'] for k in active)
        idx = np.zeros((S, len(active), B), np.int64)
        w = np.zeros((S, len(active), B), np.float32)
        y = np.zeros((S, len(active), B), np.float32)
        epoch = np.zeros((S, len(active)), np.int64)
        on = np.zeros((S, len(active)), bool)
        for j, k in enumerate(active):
            P, N, E = samplers[k].take(S)
            s, h = len(E), P.shape[1]
            for side_rows, offset in [(P, 0), (N, h)]:
                valid = side_rows >= 0
                idx[:s, j, offset:offset + h] = np.where(valid, side_rows, 0)
                w[:s, j, offset:offset + h] = valid
            y[:s, j, :h] = 1
            w[:s, j] /= np.maximum(w[:s, j].sum(1, keepdims=True), 1)  # BCELoss: mean over the class's batch
            epoch[:s, j], on[:s, j] = E, True
        batch = {'cls': torch.from_numpy(np.array(active)), 'w': torch.from_numpy(w), 'y': torch.from_numpy(y),
                 'epoch': torch.from_numpy(epoch), 'on': torch.from_numpy(on)}
        flat = torch.from_numpy(idx.reshape(-1))
        if X.device.type == 'cpu' and side is not None:
            # ring of 3 pinned buffers; wait until a buffer's previous copy to the GPU is done before reusing it
            slot = (start // chunk) % 3
            n = flat.numel()
            if len(buffers) <= slot:
                buffers.append(None)
                events.append(None)
            if events[slot] is not None:
                events[slot].synchronize()
            if buffers[slot] is None or buffers[slot].shape[0] < n:
                buffers[slot] = torch.empty((max(n, chunk * len(samplers) * 128), X.shape[1]), pin_memory=True)
            torch.index_select(X, 0, flat, out=buffers[slot][:n])
            with torch.cuda.stream(side):
                x = buffers[slot][:n].to(device, non_blocking=True)
                events[slot] = torch.cuda.Event()
                events[slot].record(side)
            batch['x'], batch['ready'] = x.view(S, len(active), B, -1), events[slot]
        elif X.device.type == 'cpu':
            batch['x'] = X.index_select(0, flat).view(S, len(active), B, -1)
        else:
            batch['idx'] = flat.view(S, len(active), B)
        out_queue.put(batch)
    out_queue.put(None)


def train_probes(X, class_rows, scheds, lr, device, seed, betas=(0.9, 0.999), eps=1e-8):
    """Trains one linear probe per class, with the per-class schedules. X: (n, d) tensor, on the GPU or CPU.

    Each class has its own weights, loss, Adam state and step count (identical to torch.optim.Adam on separate
    classifiers); at each step only the classes still within their schedule are updated.
    Returns W (K, d), b (K,) and, per class, the mean loss of each epoch.
    """
    K, d = len(class_rows), X.shape[1]
    torch.manual_seed(seed)
    bound = 1 / math.sqrt(d)  # same initialization as torch.nn.Linear(d, 1)
    W = torch.empty(K, d, device=device).uniform_(-bound, bound)
    b = torch.empty(K, device=device).uniform_(-bound, bound)
    state = {name: torch.zeros_like(p) for name, p in [('mW', W), ('vW', W), ('mb', b), ('vb', b)]}
    t = torch.zeros(K, device=device)
    max_epochs = max(s['n_epochs'] for s in scheds)
    epoch_loss = torch.zeros(K, max_epochs, device=device)

    rngs = np.random.default_rng(seed).spawn(K)
    samplers = [ClassSampler(p, n, s, rng) for (p, n), s, rng in zip(class_rows, scheds, rngs)]
    q, stop = queue.Queue(maxsize=4), threading.Event()
    producer = threading.Thread(target=batch_producer, args=(samplers, scheds, X, device, q, stop), daemon=True)
    producer.start()

    n_steps = max(s['n_steps'] for s in scheds)
    step, t0, next_report = 0, time.time(), 10000
    main_stream = torch.cuda.current_stream(device) if device.type == 'cuda' else None
    try:
        while (batch := q.get()) is not None:
            if 'ready' in batch:
                main_stream.wait_event(batch['ready'])
                batch['x'].record_stream(main_stream)
            cls = batch['cls'].to(device)
            w, y = batch['w'].to(device), batch['y'].to(device)
            epoch, on = batch['epoch'].to(device), batch['on'].to(device)
            idx = batch['idx'].to(device) if 'idx' in batch else None
            xs = batch['x'].to(device) if 'x' in batch else None
            for s in range(w.shape[0]):
                x = X[idx[s]] if idx is not None else xs[s]                  # (classes, batch, d)
                Wc, bc = W[cls], b[cls]
                logit = torch.bmm(x, Wc[:, :, None])[..., 0] + bc[:, None]
                g = w[s] * (torch.sigmoid(logit) - y[s])                     # d(mean BCE)/d(logit), 0 on padding
                grads = {'W': torch.bmm(g[:, None, :], x)[:, 0], 'b': g.sum(1)}
                loss = (w[s] * torch.nn.functional.binary_cross_entropy_with_logits(
                    logit, y[s], reduction='none')).sum(1)
                epoch_loss.index_put_((cls, epoch[s]), loss * on[s], accumulate=True)

                # Adam, on the rows of the classes in this step
                a = on[s].float()
                tc = t[cls] + a
                t[cls] = tc
                tc = tc.clamp_min(1)
                for name, p, pc in [('W', W, Wc), ('b', b, bc)]:
                    shape = (-1,) + (1,) * (pc.dim() - 1)
                    am, tt = a.view(shape), tc.view(shape)
                    m = state['m' + name][cls] * (1 - am * (1 - betas[0])) + am * (1 - betas[0]) * grads[name]
                    v = state['v' + name][cls] * (1 - am * (1 - betas[1])) + am * (1 - betas[1]) * grads[name] ** 2
                    state['m' + name][cls], state['v' + name][cls] = m, v
                    update = lr * (m / (1 - betas[0] ** tt)) / ((v / (1 - betas[1] ** tt)).sqrt() + eps)
                    p[cls] = pc - am * update
                step += 1
            if step >= next_report:
                next_report += 10000
                print(f"  step {step}/{n_steps}, {step / (time.time() - t0):.0f} steps/s, "
                      f"{len(batch['cls'])} classes active", flush=True)
    finally:
        stop.set()
    producer.join()
    steps_per_epoch = torch.tensor([s['steps_per_epoch'] for s in scheds], device=device)
    mean_loss = (epoch_loss / steps_per_epoch[:, None]).cpu().numpy()
    losses = [mean_loss[k, :scheds[k]['n_epochs']].tolist() for k in range(K)]
    return W, b, losses


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def class_metrics(y, prob):
    """Metrics at threshold 0.5 (as in apf.ml.apply_binary_classifier), plus average precision."""
    pred = prob > 0.5
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    tn = int(np.sum(~pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else float('nan')
    recall = tp / (tp + fn) if tp + fn else float('nan')
    tnr = tn / (tn + fp) if tn + fp else float('nan')
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ap = float(average_precision_score(y, prob)) if 0 < tp + fn < len(y) else float('nan')
    denom = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (float(tp) * tn - float(fp) * fn) / denom if denom else 0.0
    return {'f1': f1, 'balanced_accuracy': (recall + tnr) / 2, 'precision': precision, 'recall': recall,
            'average_precision': ap, 'mcc': mcc, 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn}


def probabilities(blocks, W, b, device):
    """Probabilities (n, K) of the probes on the feature blocks (start, array or tensor), computed on the GPU."""
    out = []
    with torch.no_grad():
        for _, x in blocks:
            x = torch.as_tensor(x).to(device)
            out.append(torch.sigmoid(x @ W.T + b).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, W.shape[0]), np.float32)


def nan_mean(values):
    values = [v for v in values if not (isinstance(v, float) and math.isnan(v))]
    return float(np.mean(values)) if values else float('nan')


def ridge_probes(array, rows, Y, alpha, device):
    """Ridge regression (sklearn.linear_model.Ridge: penalty alpha * |w|^2, unpenalized intercept) of each column
    of Y (n_rows, K) on the features array[rows], each on its own non-NaN rows, solved in closed form in float64.
    Streams the features from the memmap. Returns W (K, d), b (K,) numpy arrays."""
    K, d = Y.shape[1], array.shape[1]
    XtX = torch.zeros(K, d, d, dtype=torch.float64, device=device)
    Xs = torch.zeros(K, d, dtype=torch.float64, device=device)
    Xty = torch.zeros(K, d, dtype=torch.float64, device=device)
    ys = torch.zeros(K, dtype=torch.float64, device=device)
    n = torch.zeros(K, dtype=torch.float64, device=device)
    for i, x in iter_blocks(array, rows):
        x = torch.as_tensor(x, device=device, dtype=torch.float64)
        y = torch.as_tensor(Y[i:i + len(x)], device=device, dtype=torch.float64)
        for k in range(K):
            ok = ~torch.isnan(y[:, k])
            xk, yk = x[ok], y[ok, k]
            XtX[k] += xk.T @ xk
            Xs[k] += xk.sum(0)
            Xty[k] += xk.T @ yk
            ys[k] += yk.sum()
            n[k] += ok.sum()
    W, b = np.zeros((K, d)), np.zeros(K)
    eye = torch.eye(d, dtype=torch.float64, device=device)
    for k in range(K):
        mu, ybar = Xs[k] / n[k], ys[k] / n[k]
        A = XtX[k] - n[k] * torch.outer(mu, mu) + alpha * eye
        w = torch.linalg.solve(A, Xty[k] - n[k] * mu * ybar)
        W[k], b[k] = w.cpu().numpy(), float(ybar - mu @ w)
    return W, b


def ridge_predict(array, rows, W, b, device):
    out = []
    Wt = torch.as_tensor(W.T, device=device)
    with torch.no_grad():
        for _, x in iter_blocks(array, rows):
            out.append((torch.as_tensor(x, device=device, dtype=torch.float64) @ Wt).cpu().numpy() + b)
    return np.concatenate(out) if out else np.zeros((0, len(b)))


def regression_metrics(y, pred, train_mean):
    mse = float(np.mean((pred - y) ** 2))
    base = float(np.mean((train_mean - y) ** 2))
    return {'mse': mse, 'r2': 1 - mse / float(np.var(y)) if np.var(y) > 0 else float('nan'),
            'mse_predicting_train_mean': base, 'n': int(len(y))}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def class_table(args, categories, train_labels, test_labels):
    """Classes to train, and the counts of every requested class with why a class was skipped."""
    classes, counts = [], {}
    for group, names in args.group_map.items():
        for name in names:
            if name in counts:
                continue
            entry = {'group': group}
            counts[name] = entry
            if name not in categories:
                entry.update(trained=False, skip_reason='not in the data')
                continue
            c = categories.index(name)
            entry.update(n_train_pos=int((train_labels[:, c] == 1).sum()), n_train_neg=int((train_labels[:, c] == 0).sum()),
                         n_test_pos=int((test_labels[:, c] == 1).sum()), n_test_neg=int((test_labels[:, c] == 0).sum()))
            low = min(entry['n_train_pos'], entry['n_train_neg'])
            if low <= args.min_labeled or low == 0:
                entry.update(trained=False, skip_reason=f"too few training labels ({entry['n_train_pos']} positive, "
                                                        f"{entry['n_train_neg']} negative; --min_labeled {args.min_labeled})")
                continue
            entry.update(trained=True, skip_reason=None)
            classes.append(name)
    return classes, counts


def save_class_table(args, counts, out_dir, test_cache):
    os.makedirs(out_dir, exist_ok=True)
    print(f"{'class':45s} {'group':16s} {'train pos':>10s} {'train neg':>10s} {'test pos':>10s} {'test neg':>10s}  trained")
    for name, e in counts.items():
        print(f"{name:45s} {e['group']:16s} {e.get('n_train_pos', '-'):>10} {e.get('n_train_neg', '-'):>10} "
              f"{e.get('n_test_pos', '-'):>10} {e.get('n_test_neg', '-'):>10}  "
              f"{'yes' if e['trained'] else 'NO: ' + e['skip_reason']}")
    with open(os.path.join(out_dir, 'class_counts.json'), 'w') as f:
        json.dump({'train_cache': os.path.abspath(args.train_cache), 'test_cache': os.path.abspath(test_cache),
                   'min_labeled': args.min_labeled, 'classes': counts}, f, indent=2)
    with open(os.path.join(out_dir, 'class_counts.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['class', 'group', 'n_train_pos', 'n_train_neg', 'n_test_pos', 'n_test_neg', 'trained',
                    'skip_reason'])
        for name, e in counts.items():
            w.writerow([name, e['group']] + [e.get(k, '') for k in
                        ['n_train_pos', 'n_train_neg', 'n_test_pos', 'n_test_neg', 'trained', 'skip_reason']])


def test_name(cache_dir):
    return os.path.basename(os.path.normpath(cache_dir))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('train_cache')
    p.add_argument('test_caches', nargs='+', metavar='test_cache',
                   help="one or more test caches; the probes are trained once and scored on each separately")
    p.add_argument('out_dir', help="with one test cache, results go in OUT_DIR/layer_XX; with several, in "
                                   "OUT_DIR/<test cache name>/layer_XX")
    p.add_argument('--layers', nargs='+', default=None,
                   help="layer names, e.g. 4 9 or a derived layer such as 4.5 (default: every layer in all caches)")
    p.add_argument('--group_set', default='fly', choices=list(GROUP_SETS),
                   help="which groups --groups names: the flies' (ACTION_GROUPS); the MABe22 mice's: Table 16's "
                        "trajectory-benchmark groups for round1 ('mouse_trajectory'), Table 5's condition tasks for "
                        "round2 plus the original behavior labels ('mouse'), or the round2 re-annotated manual "
                        "behaviors ('mouse_behaviors')")
    p.add_argument('--groups', nargs='+', default=None, help="groups of the --group_set (default: all of them)")
    p.add_argument('--ridge_alpha', type=float, default=1.0, help="ridge penalty of the continuous categories' probes")
    p.add_argument('--categories', nargs='+', default=None,
                   help="train these categories instead of --groups, reported as one group named 'selected'")
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--min_epochs', type=int, default=5)
    p.add_argument('--max_epochs', type=int, default=100)
    p.add_argument('--min_labeled', type=int, default=50,
                   help="train a class only with more than this many positive and negative training rows")
    p.add_argument('--features_on', choices=['auto', 'gpu', 'cpu'], default='auto',
                   help="where to keep the training features: the GPU if they fit (auto), or CPU memory")
    p.add_argument('--save_scores', action='store_true',
                   help="also save the test probabilities (test_scores.npy) and the continuous categories' test "
                        "predictions (test_predictions_continuous.npy), per row of the test cache")
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args(argv)
    group_set = GROUP_SETS[args.group_set]
    args.groups = args.groups or list(group_set)
    unknown = [g for g in args.groups if g not in group_set]
    if unknown:
        p.error(f"--groups {unknown} are not in --group_set {args.group_set}: {list(group_set)}")
    args.group_map = ({'selected': list(args.categories)} if args.categories
                      else {group: group_set[group] for group in args.groups})
    names = [test_name(t) for t in args.test_caches]
    if len(set(names)) != len(names):
        p.error(f"the test caches' directory names must differ: {names}")
    single = len(args.test_caches) == 1
    tests = [{'cache': t, 'name': n, 'out_root': args.out_dir if single else os.path.join(args.out_dir, n)}
             for t, n in zip(args.test_caches, names)]

    device = torch.device(args.device)
    train_meta = read_meta(args.train_cache)
    check_complete(args.train_cache, train_meta)
    print(f"train: {args.train_cache} ({train_meta['n_rows']} rows, augment_flip={train_meta.get('augment_flip')})")
    for t in tests:
        t['meta'] = read_meta(t['cache'])
        check_complete(t['cache'], t['meta'])
        for key in ['model_path', 'autocast', 'contextl', 'categories', 'continuous_categories']:
            if train_meta.get(key) != t['meta'].get(key):
                raise ValueError(f"Train and test cache {t['cache']} differ in {key}: {train_meta.get(key)} vs "
                                 f"{t['meta'].get(key)}")
        print(f"test:  {t['cache']} ({t['meta']['n_rows']} rows, augment_flip={t['meta'].get('augment_flip')})")

    available = [l for l in cache_layers(train_meta) if all(l in cache_layers(t['meta']) for t in tests)]
    layers = [str(l) for l in args.layers] if args.layers else available
    missing = [l for l in layers if l not in available]
    if missing:
        raise ValueError(f"Layers {missing} are not in all caches (available: {available})")
    categories = train_meta['categories']
    train_labels = np.load(os.path.join(args.train_cache, 'labels.npy'))

    # continuous categories: ridge regression probes
    continuous = train_meta.get('continuous_categories', [])
    requested = list(dict.fromkeys(n for names in args.group_map.values() for n in names))
    reg_names = [n for n in requested if n in continuous]
    reg = {}
    if reg_names:
        reg_cols = [continuous.index(n) for n in reg_names]
        reg['train'] = np.load(os.path.join(args.train_cache, 'labels_continuous.npy'))[:, reg_cols]
        reg['train_rows'] = np.flatnonzero((~np.isnan(reg['train'])).any(1))
    binary_args = argparse.Namespace(**{**vars(args), 'group_map': {
        g: [n for n in names if n not in continuous] for g, names in args.group_map.items()}})

    # the classes trained depend on the training labels only; the counts are per test cache
    for t in tests:
        t_labels = np.load(os.path.join(t['cache'], 'labels.npy'))
        classes, counts = class_table(binary_args, categories, train_labels, t_labels)
        if reg_names:
            t['reg'] = np.load(os.path.join(t['cache'], 'labels_continuous.npy'))[:, reg_cols]
            t['reg_rows'] = np.flatnonzero((~np.isnan(t['reg'])).any(1))
            for k, name in enumerate(reg_names):
                counts[name] = {'group': next(g for g, names in args.group_map.items() if name in names),
                                'n_train_pos': int((~np.isnan(reg['train'][:, k])).sum()), 'n_train_neg': 0,
                                'n_test_pos': int((~np.isnan(t['reg'][:, k])).sum()), 'n_test_neg': 0,
                                'trained': True, 'skip_reason': None, 'continuous': True}
        print(f"test cache {t['name']}:")
        save_class_table(args, counts, t['out_root'], t['cache'])
        t['counts'] = counts
        t['all_labels'] = t_labels
    skipped = {n: e['skip_reason'] for n, e in tests[0]['counts'].items() if not e['trained']}
    cols = [categories.index(name) for name in classes]
    if not classes and not reg_names:
        raise RuntimeError(f"No class has more than --min_labeled {args.min_labeled} positive and negative training rows "
                           f"(see {os.path.join(tests[0]['out_root'], 'class_counts.csv')})")
    train_labels = train_labels[:, cols]
    for t in tests:
        t['labels'] = t.pop('all_labels')[:, cols]
        t['rows'] = np.flatnonzero((t['labels'] >= 0).any(1))

    # training rows: every row labeled for some class; per class, its positive and negative rows (indices into them)
    train_rows = np.flatnonzero((train_labels >= 0).any(1))
    class_rows = [(np.flatnonzero(train_labels[train_rows, k] == 1), np.flatnonzero(train_labels[train_rows, k] == 0))
                  for k in range(len(classes))]
    scheds = [schedule(len(pos), len(neg), args.min_epochs, args.max_epochs) for pos, neg in class_rows]
    test_counts = ', '.join(f"{t['name']} {len(t['rows'])}" for t in tests)
    print(f"{len(classes)} classes, layers {layers}; {len(train_rows)} training rows, test rows {test_counts}; "
          f"at most {max([s['n_steps'] for s in scheds], default=0)} steps", flush=True)
    if reg_names:
        print(f"{len(reg_names)} continuous categories (ridge, alpha {args.ridge_alpha}): {reg_names}; "
              f"{len(reg['train_rows'])} training rows", flush=True)
    for name, s in zip(classes, scheds):
        print(f"  {name:45s} batch {s['batch_size']:3d}, {s['n_epochs']:3d} epochs x {s['steps_per_epoch']} steps")

    for layer in layers:
        out_dirs = [os.path.join(t['out_root'], f'layer_{layer_tag(layer)}') for t in tests]
        if all(os.path.exists(os.path.join(d, 'results.json')) for d in out_dirs) and not args.overwrite:
            print(f"layer {layer}: {', '.join(out_dirs)} already have results, skipping (--overwrite to redo)")
            continue
        t0 = time.time()
        print(f"layer {layer}: loading training features", flush=True)
        array = layer_array(args.train_cache, layer)
        reg_train = {}
        if reg_names:
            Wr, br = ridge_probes(array, reg['train_rows'], reg['train'][reg['train_rows']], args.ridge_alpha, device)
            train_pred = ridge_predict(array, reg['train_rows'], Wr, br, device)
            for k, name in enumerate(reg_names):
                ytr = reg['train'][reg['train_rows'], k]
                oktr = ~np.isnan(ytr)
                train_mean = float(ytr[oktr].mean())
                reg_train[name] = (regression_metrics(ytr[oktr], train_pred[oktr, k], train_mean), train_mean,
                                   int(oktr.sum()))
        if not classes:
            W, b, losses, t1, t2 = torch.zeros(0), torch.zeros(0), [], time.time(), time.time()
        gb = len(train_rows) * array.shape[1] * 4 / 1e9
        on_gpu = args.features_on == 'gpu'
        if args.features_on == 'auto' and device.type == 'cuda':
            free, _ = torch.cuda.mem_get_info(device)
            on_gpu = gb * 1e9 < free - 8e9
        print(f"layer {layer}: {gb:.1f} GB of training features, on the {'GPU' if on_gpu else 'CPU'}", flush=True)
        if classes:
            X = torch.from_numpy(read_rows(array, train_rows))
            if on_gpu:
                X = X.to(device)
            t1 = time.time()

            print(f"layer {layer}: training {len(classes)} probes", flush=True)
            W, b, losses = train_probes(X, class_rows, scheds, args.lr, device, args.seed)
            t2 = time.time()

            block = 1 << 18
            train_probs = probabilities(((i, X[i:i + block]) for i in range(0, len(X), block)), W, b, device)
            del X
            train_metrics = [class_metrics(train_labels[train_rows[np.concatenate(class_rows[k])], k],
                                           train_probs[np.concatenate(class_rows[k]), k]) for k in range(len(classes))]

        for t, out_dir in zip(tests, out_dirs):
            ts = time.time()
            os.makedirs(out_dir, exist_ok=True)
            counts, test_labels, test_rows, test_meta = t['counts'], t['labels'], t['rows'], t['meta']
            print(f"layer {layer}, test cache {t['name']}:", flush=True)
            per_class = {}
            if reg_names:
                pred = ridge_predict(layer_array(t['cache'], layer), t['reg_rows'], Wr, br, device)
                for k, name in enumerate(reg_names):
                    yte = t['reg'][t['reg_rows'], k]
                    ok = ~np.isnan(yte)
                    train_m, train_mean, n_train = reg_train[name]
                    per_class[name] = {'continuous': True,
                                       'test': regression_metrics(yte[ok], pred[ok, k], train_mean),
                                       'train': train_m,
                                       'ridge_alpha': args.ridge_alpha, 'n_train': n_train, 'n_test': int(ok.sum())}
                    r = per_class[name]['test']
                    print(f"  {name:45s} test MSE {r['mse']:.4f}  R2 {r['r2']:.3f}  (predicting the train mean: "
                          f"{r['mse_predicting_train_mean']:.4f}; train MSE {train_m['mse']:.4f})")
                np.savez(os.path.join(out_dir, 'ridge_probes.npz'), W=Wr, b=br, classes=np.array(reg_names))
                if args.save_scores:
                    full = np.full((test_meta['n_rows'], len(reg_names)), np.nan, np.float32)
                    full[t['reg_rows']] = np.where(np.isnan(t['reg'][t['reg_rows']]), np.nan, pred)
                    np.save(os.path.join(out_dir, 'test_predictions_continuous.npy'), full)
            if classes:
                test_probs = probabilities(iter_blocks(layer_array(t['cache'], layer), test_rows), W, b, device)
            score_s = time.time() - ts

            for k, name in enumerate(classes):
                train = train_metrics[k]
                labeled = test_labels[test_rows, k] >= 0
                y = test_labels[test_rows[labeled], k]
                test = class_metrics(y, test_probs[labeled, k]) if len(np.unique(y)) == 2 else None
                per_class[name] = {'test': test, 'train': train, 'schedule': scheds[k],
                                   **{c: counts[name][c] for c in ['n_train_pos', 'n_train_neg', 'n_test_pos', 'n_test_neg']}}
                r = test or {}
                print(f"  {name:45s} test F1 {r.get('f1', float('nan')):.3f}  BA {r.get('balanced_accuracy', float('nan')):.3f}"
                      f"  (train F1 {train['f1']:.3f})")

            groups = {}
            for group, names in args.group_map.items():
                members = [n for n in names if n in per_class and per_class[n]['test'] is not None]
                bin_members = [n for n in members if not per_class[n].get('continuous')]
                reg_members = [n for n in members if per_class[n].get('continuous')]
                groups[group] = {
                    'mean_f1': nan_mean([per_class[n]['test']['f1'] for n in bin_members]),
                    'mean_balanced_accuracy': nan_mean([per_class[n]['test']['balanced_accuracy'] for n in bin_members]),
                    'mean_average_precision': nan_mean([per_class[n]['test']['average_precision'] for n in bin_members]),
                    'mean_mcc': nan_mean([per_class[n]['test']['mcc'] for n in bin_members]),
                    'mean_mse': nan_mean([per_class[n]['test']['mse'] for n in reg_members]),
                    'classes': members,
                    'missing': [n for n in names if n not in members],
                }
                if bin_members:
                    print(f"  group {group:16s} mean test F1 {groups[group]['mean_f1']:.3f}  "
                          f"BA {groups[group]['mean_balanced_accuracy']:.3f}  "
                          f"AP {groups[group]['mean_average_precision']:.3f}  MCC {groups[group]['mean_mcc']:.3f}  "
                          f"({len(bin_members)} classes)")
                if reg_members:
                    print(f"  group {group:16s} mean test MSE {groups[group]['mean_mse']:.4f}  ({len(reg_members)} "
                          f"continuous categories)")

            settings = dict(vars(args))
            torch.save({'W': W.cpu(), 'b': b.cpu(), 'classes': classes, 'layer': layer, 'schedules': scheds,
                        'settings': settings, 'train_meta': train_meta, 'test_meta': test_meta},
                       os.path.join(out_dir, 'probes.pt'))
            with open(os.path.join(out_dir, 'losses.json'), 'w') as f:
                json.dump(dict(zip(classes, losses)), f)
            if args.save_scores and classes:
                full = np.full((test_meta['n_rows'], len(classes)), np.nan, np.float16)
                full[test_rows] = np.where(test_labels[test_rows] >= 0, test_probs, np.nan)
                np.save(os.path.join(out_dir, 'test_scores.npy'), full)
            with open(os.path.join(out_dir, 'results.csv'), 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['class', 'group', 'test_f1', 'test_balanced_accuracy', 'test_precision', 'test_recall',
                            'test_average_precision', 'test_mcc', 'train_f1', 'batch_size', 'n_epochs', 'n_steps',
                            'n_train_pos', 'n_train_neg', 'n_test_pos', 'n_test_neg'])
                for name, r in per_class.items():
                    if r.get('continuous'):
                        continue
                    te = r['test'] or {}
                    w.writerow([name, counts[name]['group']] +
                               [te.get(k, '') for k in ['f1', 'balanced_accuracy', 'precision', 'recall',
                                                        'average_precision', 'mcc']] +
                               [r['train']['f1'], r['schedule']['batch_size'], r['schedule']['n_epochs'],
                                r['schedule']['n_steps'], r['n_train_pos'], r['n_train_neg'], r['n_test_pos'],
                                r['n_test_neg']])
            with open(os.path.join(out_dir, 'results.json'), 'w') as f:
                json.dump({'layer': layer, 'groups': groups, 'classes': per_class, 'skipped': skipped,
                           'settings': settings, 'train_cache': os.path.abspath(args.train_cache),
                           'test_cache': os.path.abspath(t['cache']),
                           'times_s': {'load': t1 - t0, 'train': t2 - t1, 'score': score_s}}, f, indent=2)
            print(f"layer {layer}: load {t1 - t0:.0f}s, train {t2 - t1:.0f}s, score {score_s:.0f}s -> {out_dir}",
                  flush=True)


if __name__ == '__main__':
    main()
