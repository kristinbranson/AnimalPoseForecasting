"""Train linear probes on cached hidden states and score them on one or more test caches (evaluation/probes.py).

    python -m evaluation.scripts.train_probes TRAIN_CACHE TEST_CACHE [TEST_CACHE ...] OUT_DIR [--layers 4 9] \\
        [--groups fly_type manual | --categories perframe_chase ...]

TRAIN_CACHE and TEST_CACHE are data directories written by evaluation/scripts/run_cache_hidden.py (e.g.
CACHE_DIR/testtrain and CACHE_DIR/test1). With one test cache, results go in OUT_DIR/layer_XX; with several, the probes
are trained once and each is scored into OUT_DIR/<test cache name>/layer_XX. See evaluation/probes.py for the training
protocol and the output files.
"""
import os
import sys

# Set up before numpy and torch are imported: this repository on the path when the script is run by its file name,
# and, in an LSF job, numpy's and torch's thread counts limited to the job's slots (they read them when imported)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from evaluation.utils.lsf import limit_threads_to_lsf_slots  # noqa: E402

limit_threads_to_lsf_slots()

import argparse  # noqa: E402

from evaluation.animals.fly import ACTION_GROUPS  # noqa: E402
from evaluation.probes import train_and_score  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('train_cache')
    p.add_argument('test_caches', nargs='+', metavar='test_cache',
                   help="one or more test caches; the probes are trained once and scored on each separately")
    p.add_argument('out_dir', help="with one test cache, results go in OUT_DIR/layer_XX; with several, in "
                                   "OUT_DIR/<test cache name>/layer_XX")
    p.add_argument('--layers', nargs='+', default=None,
                   help="layer names, e.g. 4 9 or a derived layer such as 4.5 (default: every layer in all caches)")
    p.add_argument('--groups', nargs='+', default=None, choices=list(ACTION_GROUPS),
                   help="groups of probe categories (animals/fly.py ACTION_GROUPS) to train (default: all of them)")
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
                   help="also save the test probabilities (test_scores.npy), per row of the test cache")
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args(argv)
    if args.categories:
        group_map = {'selected': list(args.categories)}
    else:
        group_map = {group: ACTION_GROUPS[group] for group in args.groups or ACTION_GROUPS}
    train_and_score(args.train_cache, args.test_caches, args.out_dir, group_map, layers=args.layers, lr=args.lr,
                    min_epochs=args.min_epochs, max_epochs=args.max_epochs, min_labeled=args.min_labeled,
                    features_on=args.features_on, save_scores=args.save_scores, seed=args.seed, device=args.device,
                    overwrite=args.overwrite)


if __name__ == '__main__':
    main()
