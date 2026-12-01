"""Score probes that evaluation/train_probes.py already trained on another test cache, without retraining them.

    python -m evaluation.apply_probes PROBE_DIR TEST_CACHE OUT_DIR [--layers 5] [--save_scores]

E.g. probes are scored on a validation cache while models are compared, and only the chosen model's probes are then
applied to the held-out test cache.

PROBE_DIR is a train_probes.py output folder holding layer_XX/ (probes.pt, results.json): OUT_DIR of a run with one
test cache, or OUT_DIR/<test name> of a run with several (the probes are the same in each). TEST_CACHE is a
evaluation/cache_hidden.py data folder of the same model, e.g. CACHE_DIR/test2.

Writes OUT_DIR/class_counts.json/.csv and OUT_DIR/layer_XX/results.json and results.csv in train_probes.py's format,
with the same metrics computed by the same functions (and optionally test_scores.npy). The training-side entries
(train metrics, schedules, training counts) are copied from PROBE_DIR's results.json. results.json also records
'probe_dir', where the probes came from.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse  # noqa: E402
import csv  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from evaluation.cache_store import check_complete, iter_blocks, layer_array, layer_tag, read_meta  # noqa: E402
from evaluation.train_probes import class_metrics, group_scores, probabilities, save_results_csv  # noqa: E402
from evaluation.utils import read_json, write_json  # noqa: E402


def probe_layers(probe_dir):
    return sorted(d[len('layer_'):] for d in os.listdir(probe_dir)
                  if d.startswith('layer_') and os.path.exists(os.path.join(probe_dir, d, 'probes.pt')))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('probe_dir')
    p.add_argument('test_cache')
    p.add_argument('out_dir')
    p.add_argument('--layers', nargs='+', default=None, help="layers to score (default: all in PROBE_DIR)")
    p.add_argument('--save_scores', action='store_true',
                   help="also save the test probabilities per test row (test_scores.npy)")
    p.add_argument('--device', default='cuda')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')

    test_meta = read_meta(args.test_cache)
    check_complete(args.test_cache, test_meta)
    layers = [layer_tag(l) for l in args.layers] if args.layers else probe_layers(args.probe_dir)
    test_labels_all = np.load(os.path.join(args.test_cache, 'labels.npy'))
    categories = test_meta['categories']
    os.makedirs(args.out_dir, exist_ok=True)

    for tag in layers:
        src = os.path.join(args.probe_dir, f'layer_{tag}')
        out_dir = os.path.join(args.out_dir, f'layer_{tag}')
        if os.path.exists(os.path.join(out_dir, 'results.json')) and not args.overwrite:
            print(f"layer {tag}: {out_dir} already has results, skipping (--overwrite to redo)")
            continue
        os.makedirs(out_dir, exist_ok=True)
        t0 = time.time()
        saved = torch.load(os.path.join(src, 'probes.pt'), map_location='cpu', weights_only=False)
        trained = read_json(os.path.join(src, 'results.json'))
        train_meta, settings, layer = saved['train_meta'], saved['settings'], saved['layer']
        for key in ['model_path', 'autocast', 'contextl', 'categories']:
            if train_meta.get(key) != test_meta.get(key):
                raise ValueError(f"The probes' training cache and {args.test_cache} differ in {key}: "
                                 f"{train_meta.get(key)} vs {test_meta.get(key)}")
        classes = list(saved['classes'])
        if 'group_map' in settings:
            group_map = settings['group_map']
        else:  # probes saved before train_probes.py stored the groups: take them from its results
            group_map = {g: d['classes'] + d['missing'] for g, d in trained['groups'].items()}
        array = layer_array(args.test_cache, layer)
        per_class = {}

        counts = {}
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
            if args.save_scores:
                full = np.full((test_meta['n_rows'], len(classes)), np.nan, np.float16)
                full[test_rows] = np.where(test_labels[test_rows] >= 0, test_probs, np.nan)
                np.save(os.path.join(out_dir, 'test_scores.npy'), full)

        groups = group_scores(group_map, per_class)
        save_results_csv(os.path.join(out_dir, 'results.csv'), per_class, group_map)
        write_json(os.path.join(out_dir, 'results.json'),
                   {'layer': layer, 'groups': groups, 'classes': per_class, 'skipped': trained.get('skipped', {}),
                    'settings': settings, 'train_cache': trained['train_cache'],
                    'test_cache': os.path.abspath(args.test_cache), 'probe_dir': os.path.abspath(src),
                    'times_s': {'score': time.time() - t0}})
        for name, r in per_class.items():
            counts[name] = {'group': next(g for g, names in group_map.items() if name in names),
                            'n_train_pos': r['n_train_pos'], 'n_train_neg': r['n_train_neg'],
                            'n_test_pos': r['n_test_pos'], 'n_test_neg': r['n_test_neg'], 'trained': True}
        write_json(os.path.join(args.out_dir, 'class_counts.json'),
                   {'train_cache': trained['train_cache'], 'test_cache': os.path.abspath(args.test_cache),
                    'probe_dir': os.path.abspath(args.probe_dir), 'classes': counts})
        with open(os.path.join(args.out_dir, 'class_counts.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['class', 'group', 'n_train_pos', 'n_train_neg', 'n_test_pos', 'n_test_neg'])
            for name, e in counts.items():
                w.writerow([name, e['group'], e['n_train_pos'], e['n_train_neg'], e['n_test_pos'], e['n_test_neg']])
        print(f"layer {layer}: scored in {time.time() - t0:.0f}s -> {out_dir}", flush=True)


if __name__ == '__main__':
    main()
