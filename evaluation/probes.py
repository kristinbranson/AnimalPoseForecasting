"""Linear probes on cached hidden states: trained on one cache and scored on others (train_and_score), and probes
already trained scored on another cache (apply_probes). Run them with evaluation/scripts/train_probes.py and
evaluation/scripts/apply_probes.py.

The caches are data directories written by evaluation/cache_hidden.py (e.g. CACHE_DIR/testtrain and CACHE_DIR/test1),
which hold the hidden states and the behavior labels of each row.

Reproduces the probes of experiments/alldata_evaluation.py (eval branch, apf.ml.train_binary_classifier with
min_epochs=5, max_epochs=100): per behavior class, a linear classifier with a sigmoid, trained with BCE and Adam
(lr 1e-4) on batches that are half positive and half negative, with the same per-class schedule:
    n_min = min(n_pos, n_neg); batch 8 if 2*n_min < 5000, 128 if 2*n_min > 100000, else 32
    each epoch: shuffle both sides and step through n_min of each, half a batch of each per step
    epochs: max_epochs, or for 2*n_min > 100000: 25000 // (n_min // half batch), clipped to [min_epochs, max_epochs]
Test scores: F1, balanced accuracy and MCC at threshold 0.5 (plus average precision); group scores average them over
the classes of each group of a group map ({group: classes}, e.g. ACTION_GROUPS for the flies, or one group named
'selected' of chosen categories).

To be fast, all classes are trained together: each step gathers every active class's batch, and the gradients and
Adam updates are computed per class (independent probes, each with its own Adam step count, as if trained
separately). The training features are kept on the GPU if they fit, otherwise in CPU memory, with a background
thread gathering the next steps' rows while the GPU computes.

train_and_score's output in OUT_DIR/:
    class_counts.json/.csv  per requested class: positive and negative rows in train and test, whether it was
                   trained, and why not (e.g. too few training labels)
and in OUT_DIR/layer_XX/:
    probes.pt      weights (n_classes, d_model) and biases of all probes, class names, schedules, settings
    results.json   per class: test and train F1, balanced accuracy, precision, recall, average precision, counts,
                   schedule, MCC; per group: mean F1, balanced accuracy, AP and MCC, and the classes they average
    results.csv    the per-class table
    losses.json    per class, the mean training loss of each epoch
    test_scores.npy  optional (save_scores): (n_test_rows, n_classes) float16 probabilities, NaN where unlabeled
With several test caches, the probes are trained once and each test cache is scored separately, into
OUT_DIR/<test cache directory name>/ (class_counts.* and layer_XX/ as above). apply_probes writes the same files
(without probes.pt and losses.json), with the training-side entries copied from the probes' results.json.
"""
import csv
import math
import os
import queue
import threading
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from evaluation.cache_hidden import (cache_layers, check_complete, iter_blocks, layer_array, layer_tag, read_meta,
                                     read_rows)
from evaluation.utils import read_json, write_json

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


def group_scores(group_map, per_class, verbose=True):
    """Per group: the mean test F1, balanced accuracy, AP and MCC over its classes that have test scores."""
    groups = {}
    for group, names in group_map.items():
        members = [n for n in names if n in per_class and per_class[n]['test'] is not None]
        groups[group] = {
            'mean_f1': nan_mean([per_class[n]['test']['f1'] for n in members]),
            'mean_balanced_accuracy': nan_mean([per_class[n]['test']['balanced_accuracy'] for n in members]),
            'mean_average_precision': nan_mean([per_class[n]['test']['average_precision'] for n in members]),
            'mean_mcc': nan_mean([per_class[n]['test']['mcc'] for n in members]),
            'classes': members,
            'missing': [n for n in names if n not in members],
        }
        if verbose and members:
            print(f"  group {group:16s} mean test F1 {groups[group]['mean_f1']:.3f}  "
                  f"BA {groups[group]['mean_balanced_accuracy']:.3f}  "
                  f"AP {groups[group]['mean_average_precision']:.3f}  MCC {groups[group]['mean_mcc']:.3f}  "
                  f"({len(members)} classes)")
    return groups


def save_results_csv(path, per_class, group_map):
    """The per-class table of results.json."""
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['class', 'group', 'test_f1', 'test_balanced_accuracy', 'test_precision', 'test_recall',
                    'test_average_precision', 'test_mcc', 'train_f1', 'batch_size', 'n_epochs', 'n_steps',
                    'n_train_pos', 'n_train_neg', 'n_test_pos', 'n_test_neg'])
        for name, r in per_class.items():
            te = r['test'] or {}
            group = next(g for g, names in group_map.items() if name in names)
            w.writerow([name, group] +
                       [te.get(k, '') for k in ['f1', 'balanced_accuracy', 'precision', 'recall',
                                                'average_precision', 'mcc']] +
                       [r['train']['f1'], r['schedule']['batch_size'], r['schedule']['n_epochs'],
                        r['schedule']['n_steps'], r['n_train_pos'], r['n_train_neg'], r['n_test_pos'],
                        r['n_test_neg']])


# ---------------------------------------------------------------------------
# Training and scoring
# ---------------------------------------------------------------------------

def class_table(group_map, min_labeled, categories, train_labels, test_labels):
    """Classes to train, and the counts of every requested class with why a class was skipped."""
    classes, counts = [], {}
    for group, names in group_map.items():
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
            if low <= min_labeled or low == 0:
                entry.update(trained=False, skip_reason=f"too few training labels ({entry['n_train_pos']} positive, "
                                                        f"{entry['n_train_neg']} negative; min_labeled {min_labeled})")
                continue
            entry.update(trained=True, skip_reason=None)
            classes.append(name)
    return classes, counts


def save_class_table(counts, out_dir, train_cache, test_cache, extra=None):
    """class_counts.json and .csv: per class, the training and test counts and whether it was trained."""
    os.makedirs(out_dir, exist_ok=True)
    print(f"{'class':45s} {'group':16s} {'train pos':>10s} {'train neg':>10s} {'test pos':>10s} {'test neg':>10s}  trained")
    for name, e in counts.items():
        print(f"{name:45s} {e['group']:16s} {e.get('n_train_pos', '-'):>10} {e.get('n_train_neg', '-'):>10} "
              f"{e.get('n_test_pos', '-'):>10} {e.get('n_test_neg', '-'):>10}  "
              f"{'yes' if e['trained'] else 'NO: ' + e['skip_reason']}")
    write_json(os.path.join(out_dir, 'class_counts.json'),
               {'train_cache': os.path.abspath(train_cache), 'test_cache': os.path.abspath(test_cache),
                **(extra or {}), 'classes': counts})
    with open(os.path.join(out_dir, 'class_counts.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['class', 'group', 'n_train_pos', 'n_train_neg', 'n_test_pos', 'n_test_neg', 'trained',
                    'skip_reason'])
        for name, e in counts.items():
            w.writerow([name, e['group']] + [e.get(k, '') for k in
                        ['n_train_pos', 'n_train_neg', 'n_test_pos', 'n_test_neg', 'trained', 'skip_reason']])


def check_same_model(meta_a, meta_b, what):
    for key in ['model_path', 'autocast', 'contextl', 'categories']:
        if meta_a.get(key) != meta_b.get(key):
            raise ValueError(f"{what} differ in {key}: {meta_a.get(key)} vs {meta_b.get(key)}")


def train_and_score(train_cache, test_caches, out_dir, group_map, layers=None, lr=1e-4, min_epochs=5,
                    max_epochs=100, min_labeled=50, features_on='auto', save_scores=False, seed=0, device='cuda',
                    overwrite=False):
    """Trains a probe per class of group_map on train_cache and scores them on each of test_caches (see the module
    docstring for the output in out_dir).

    Args:
        group_map: {group: class names}; the classes are trained, and their test scores averaged per group.
        layers: layer names, e.g. ['4', '9'] or a derived layer such as '4.5' (default: every layer in all caches).
        min_labeled: train a class only with more than this many positive and negative training rows.
        features_on: where to keep the training features: the GPU if they fit ('auto'), 'gpu' or 'cpu'.
        save_scores: also save the test probabilities (test_scores.npy), per row of each test cache.
    """
    settings = dict(train_cache=train_cache, test_caches=list(test_caches), out_dir=out_dir, group_map=group_map,
                    layers=layers, lr=lr, min_epochs=min_epochs, max_epochs=max_epochs, min_labeled=min_labeled,
                    features_on=features_on, save_scores=save_scores, seed=seed, device=str(device))
    names = [os.path.basename(os.path.normpath(t)) for t in test_caches]
    if len(set(names)) != len(names):
        raise ValueError(f"the test caches' directory names must differ: {names}")
    single = len(test_caches) == 1
    tests = [{'cache': t, 'name': n, 'out_root': out_dir if single else os.path.join(out_dir, n)}
             for t, n in zip(test_caches, names)]

    device = torch.device(device)
    train_meta = read_meta(train_cache)
    check_complete(train_cache, train_meta)
    print(f"train: {train_cache} ({train_meta['n_rows']} rows, augment_flip={train_meta.get('augment_flip')})")
    for t in tests:
        t['meta'] = read_meta(t['cache'])
        check_complete(t['cache'], t['meta'])
        check_same_model(train_meta, t['meta'], f"Train and test cache {t['cache']}")
        print(f"test:  {t['cache']} ({t['meta']['n_rows']} rows, augment_flip={t['meta'].get('augment_flip')})")

    available = [l for l in cache_layers(train_meta) if all(l in cache_layers(t['meta']) for t in tests)]
    layers = [str(l) for l in layers] if layers else available
    missing = [l for l in layers if l not in available]
    if missing:
        raise ValueError(f"Layers {missing} are not in all caches (available: {available})")
    categories = train_meta['categories']
    train_labels = np.load(os.path.join(train_cache, 'labels.npy'))

    # the classes trained depend on the training labels only; the counts are per test cache
    for t in tests:
        t_labels = np.load(os.path.join(t['cache'], 'labels.npy'))
        classes, counts = class_table(group_map, min_labeled, categories, train_labels, t_labels)
        print(f"test cache {t['name']}:")
        save_class_table(counts, t['out_root'], train_cache, t['cache'], {'min_labeled': min_labeled})
        t['counts'] = counts
        t['all_labels'] = t_labels
    skipped = {n: e['skip_reason'] for n, e in tests[0]['counts'].items() if not e['trained']}
    cols = [categories.index(name) for name in classes]
    if not classes:
        raise RuntimeError(f"No class has more than min_labeled={min_labeled} positive and negative training rows "
                           f"(see {os.path.join(tests[0]['out_root'], 'class_counts.csv')})")
    train_labels = train_labels[:, cols]
    for t in tests:
        t['labels'] = t.pop('all_labels')[:, cols]
        t['rows'] = np.flatnonzero((t['labels'] >= 0).any(1))

    # training rows: every row labeled for some class; per class, its positive and negative rows (indices into them)
    train_rows = np.flatnonzero((train_labels >= 0).any(1))
    class_rows = [(np.flatnonzero(train_labels[train_rows, k] == 1), np.flatnonzero(train_labels[train_rows, k] == 0))
                  for k in range(len(classes))]
    scheds = [schedule(len(pos), len(neg), min_epochs, max_epochs) for pos, neg in class_rows]
    test_counts = ', '.join(f"{t['name']} {len(t['rows'])}" for t in tests)
    print(f"{len(classes)} classes, layers {layers}; {len(train_rows)} training rows, test rows {test_counts}; "
          f"at most {max([s['n_steps'] for s in scheds], default=0)} steps", flush=True)
    for name, s in zip(classes, scheds):
        print(f"  {name:45s} batch {s['batch_size']:3d}, {s['n_epochs']:3d} epochs x {s['steps_per_epoch']} steps")

    for layer in layers:
        out_dirs = [os.path.join(t['out_root'], f'layer_{layer_tag(layer)}') for t in tests]
        if all(os.path.exists(os.path.join(d, 'results.json')) for d in out_dirs) and not overwrite:
            print(f"layer {layer}: {', '.join(out_dirs)} already have results, skipping (overwrite to redo)")
            continue
        t0 = time.time()
        print(f"layer {layer}: loading training features", flush=True)
        array = layer_array(train_cache, layer)
        gb = len(train_rows) * array.shape[1] * 4 / 1e9
        on_gpu = features_on == 'gpu'
        if features_on == 'auto' and device.type == 'cuda':
            free, _ = torch.cuda.mem_get_info(device)
            on_gpu = gb * 1e9 < free - 8e9
        print(f"layer {layer}: {gb:.1f} GB of training features, on the {'GPU' if on_gpu else 'CPU'}", flush=True)
        X = torch.from_numpy(read_rows(array, train_rows))
        if on_gpu:
            X = X.to(device)
        t1 = time.time()

        print(f"layer {layer}: training {len(classes)} probes", flush=True)
        W, b, losses = train_probes(X, class_rows, scheds, lr, device, seed)
        t2 = time.time()

        block = 1 << 18
        train_probs = probabilities(((i, X[i:i + block]) for i in range(0, len(X), block)), W, b, device)
        del X
        train_metrics = [class_metrics(train_labels[train_rows[np.concatenate(class_rows[k])], k],
                                       train_probs[np.concatenate(class_rows[k]), k]) for k in range(len(classes))]

        for t, layer_dir in zip(tests, out_dirs):
            ts = time.time()
            os.makedirs(layer_dir, exist_ok=True)
            counts, test_labels, test_rows, test_meta = t['counts'], t['labels'], t['rows'], t['meta']
            print(f"layer {layer}, test cache {t['name']}:", flush=True)
            per_class = {}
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

            groups = group_scores(group_map, per_class)
            torch.save({'W': W.cpu(), 'b': b.cpu(), 'classes': classes, 'layer': layer, 'schedules': scheds,
                        'settings': settings, 'train_meta': train_meta, 'test_meta': test_meta},
                       os.path.join(layer_dir, 'probes.pt'))
            write_json(os.path.join(layer_dir, 'losses.json'), dict(zip(classes, losses)), indent=None)
            if save_scores:
                save_test_scores(layer_dir, test_meta['n_rows'], test_labels, test_rows, test_probs)
            save_results_csv(os.path.join(layer_dir, 'results.csv'), per_class, group_map)
            write_json(os.path.join(layer_dir, 'results.json'),
                       {'layer': layer, 'groups': groups, 'classes': per_class, 'skipped': skipped,
                        'settings': settings, 'train_cache': os.path.abspath(train_cache),
                        'test_cache': os.path.abspath(t['cache']),
                        'times_s': {'load': t1 - t0, 'train': t2 - t1, 'score': score_s}})
            print(f"layer {layer}: load {t1 - t0:.0f}s, train {t2 - t1:.0f}s, score {score_s:.0f}s -> {layer_dir}",
                  flush=True)


def save_test_scores(layer_dir, n_rows, test_labels, test_rows, test_probs):
    """test_scores.npy: (n_rows, n_classes) float16 probabilities per row of the test cache, NaN where unlabeled."""
    full = np.full((n_rows, test_labels.shape[1]), np.nan, np.float16)
    full[test_rows] = np.where(test_labels[test_rows] >= 0, test_probs, np.nan)
    np.save(os.path.join(layer_dir, 'test_scores.npy'), full)


# ---------------------------------------------------------------------------
# Applying trained probes to another cache
# ---------------------------------------------------------------------------

def probe_layers(probe_dir):
    """The layers with trained probes in a train_and_score output folder."""
    return sorted(d[len('layer_'):] for d in os.listdir(probe_dir)
                  if d.startswith('layer_') and os.path.exists(os.path.join(probe_dir, d, 'probes.pt')))


def apply_probes(probe_dir, test_cache, out_dir, layers=None, save_scores=False, device='cuda', overwrite=False):
    """Scores probes that train_and_score already trained on test_cache, without retraining them.

    probe_dir is a train_and_score output folder holding layer_XX/ (probes.pt, results.json): its out_dir with one
    test cache, or out_dir/<test name> with several (the probes are the same in each). test_cache is a cache of the
    same model. Writes out_dir/class_counts.json/.csv and out_dir/layer_XX/results.json and results.csv in
    train_and_score's format, with the same metrics; the training-side entries (train metrics, schedules, training
    counts) are copied from probe_dir's results.json, and results.json also records 'probe_dir'.
    """
    device = torch.device(device if torch.cuda.is_available() or device == 'cpu' else 'cpu')
    test_meta = read_meta(test_cache)
    check_complete(test_cache, test_meta)
    layers = [layer_tag(l) for l in layers] if layers else probe_layers(probe_dir)
    test_labels_all = np.load(os.path.join(test_cache, 'labels.npy'))
    categories = test_meta['categories']
    os.makedirs(out_dir, exist_ok=True)

    for tag in layers:
        src = os.path.join(probe_dir, f'layer_{tag}')
        layer_dir = os.path.join(out_dir, f'layer_{tag}')
        if os.path.exists(os.path.join(layer_dir, 'results.json')) and not overwrite:
            print(f"layer {tag}: {layer_dir} already has results, skipping (overwrite to redo)")
            continue
        os.makedirs(layer_dir, exist_ok=True)
        t0 = time.time()
        saved = torch.load(os.path.join(src, 'probes.pt'), map_location='cpu', weights_only=False)
        trained = read_json(os.path.join(src, 'results.json'))
        train_meta, settings, layer = saved['train_meta'], saved['settings'], saved['layer']
        check_same_model(train_meta, test_meta, f"The probes' training cache and {test_cache}")
        classes = list(saved['classes'])
        if 'group_map' in settings:
            group_map = settings['group_map']
        else:  # probes saved before the groups were stored: take them from their results
            group_map = {g: d['classes'] + d['missing'] for g, d in trained['groups'].items()}
        array = layer_array(test_cache, layer)
        per_class = {}

        if classes:
            cols = [categories.index(c) for c in classes]
            test_labels = test_labels_all[:, cols]
            test_rows = np.flatnonzero((test_labels >= 0).any(1))
            W = saved['W'].to(device)
            b = saved['b'].to(device)
            test_probs = probabilities(iter_blocks(array, test_rows), W, b, device)
            for k, name in enumerate(classes):
                labeled = test_labels[test_rows, k] >= 0
                y = test_labels[test_rows[labeled], k]
                test = class_metrics(y, test_probs[labeled, k]) if len(np.unique(y)) == 2 else None
                old = trained['classes'][name]
                per_class[name] = {'test': test, 'train': old['train'], 'schedule': old['schedule'],
                                   'n_train_pos': old['n_train_pos'], 'n_train_neg': old['n_train_neg'],
                                   'n_test_pos': int((y == 1).sum()), 'n_test_neg': int((y == 0).sum())}
                r = test or {}
                print(f"  {name:45s} test F1 {r.get('f1', float('nan')):.3f}  BA {r.get('balanced_accuracy', float('nan')):.3f}")
            if save_scores:
                save_test_scores(layer_dir, test_meta['n_rows'], test_labels, test_rows, test_probs)

        groups = group_scores(group_map, per_class)
        save_results_csv(os.path.join(layer_dir, 'results.csv'), per_class, group_map)
        write_json(os.path.join(layer_dir, 'results.json'),
                   {'layer': layer, 'groups': groups, 'classes': per_class, 'skipped': trained.get('skipped', {}),
                    'settings': settings, 'train_cache': trained['train_cache'],
                    'test_cache': os.path.abspath(test_cache), 'probe_dir': os.path.abspath(src),
                    'times_s': {'score': time.time() - t0}})
        counts = {name: {'group': next(g for g, names in group_map.items() if name in names),
                         'n_train_pos': r['n_train_pos'], 'n_train_neg': r['n_train_neg'],
                         'n_test_pos': r['n_test_pos'], 'n_test_neg': r['n_test_neg'], 'trained': True}
                  for name, r in per_class.items()}
        write_json(os.path.join(out_dir, 'class_counts.json'),
                   {'train_cache': trained['train_cache'], 'test_cache': os.path.abspath(test_cache),
                    'probe_dir': os.path.abspath(probe_dir), 'classes': counts})
        with open(os.path.join(out_dir, 'class_counts.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['class', 'group', 'n_train_pos', 'n_train_neg', 'n_test_pos', 'n_test_neg'])
            for name, e in counts.items():
                w.writerow([name, e['group'], e['n_train_pos'], e['n_train_neg'], e['n_test_pos'], e['n_test_neg']])
        print(f"layer {layer}: scored in {time.time() - t0:.0f}s -> {layer_dir}", flush=True)
