"""Score probes that evaluation/scripts/train_probes.py already trained on another test cache, without retraining.

    python -m evaluation.scripts.apply_probes PROBE_DIR TEST_CACHE OUT_DIR [--layers 5] [--save_scores]

E.g. probes are scored on a validation cache while models are compared, and only the chosen model's probes are then
applied to the held-out test cache.

PROBE_DIR is a train_probes.py output folder holding layer_XX/ (probes.pt, results.json): OUT_DIR of a run with one
test cache, or OUT_DIR/<test name> of a run with several. TEST_CACHE is a cache of the same model, e.g. CACHE_DIR/test2.
Writes OUT_DIR/class_counts.json/.csv and OUT_DIR/layer_XX/results.json and results.csv in train_probes.py's format
(see evaluation/probes.py, apply_probes).
"""
import os
import sys

# Set up before numpy and torch are imported: this repository on the path when the script is run by its file name,
# and, in an LSF job, numpy's and torch's thread counts limited to the job's slots (they read them when imported)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from evaluation.utils.lsf import limit_threads_to_lsf_slots  # noqa: E402

limit_threads_to_lsf_slots()

import argparse  # noqa: E402

from evaluation.probes import apply_probes  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('probe_dir')
    p.add_argument('test_cache')
    p.add_argument('out_dir')
    p.add_argument('--layers', nargs='+', default=None, help="layers to score (default: all in PROBE_DIR)")
    p.add_argument('--save_scores', action='store_true',
                   help="also save the test probabilities per test row (test_scores.npy)")
    p.add_argument('--device', default='cuda')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args(argv)
    apply_probes(args.probe_dir, args.test_cache, args.out_dir, layers=args.layers, save_scores=args.save_scores,
                 device=args.device, overwrite=args.overwrite)


if __name__ == '__main__':
    main()
