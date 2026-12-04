"""Cache transformer hidden states on real data, for training probes (evaluation/cache_hidden.py).

    python -m evaluation.scripts.run_cache_hidden CONFIG MODEL CACHE_DIR --layers 0,6,11 [--data FILE ...]

For every (agent, frame) that ends a full context window, runs the model on that window (with the causal mask, as in
training) and stores the hidden state at the window's last position, for the requested layers only, in
CACHE_DIR/<data file name>/. Without --data, the config's train and val files are cached. Flip augmentation (mirrored
copies of every fly) follows the config unless --augment_flip on/off is given. Rerunning the same command resumes
after a crash or walltime kill.

All GPUs visible to the job are used. On the Janelia cluster, e.g.:
    bsub -n 48 -gpu "num=4" -q gpu_h100 -W 24:00 -o cache_%J.log \\
        python -m evaluation.scripts.run_cache_hidden CONFIG MODEL CACHE_DIR --layers 0,6,11
"""
import os
import sys

# Set up before numpy and torch are imported: this repository on the path when the script is run by its file name,
# and, in an LSF job, numpy's and torch's thread counts limited to the job's slots (they read them when imported)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from evaluation.utils.lsf import limit_threads_to_lsf_slots  # noqa: E402

limit_threads_to_lsf_slots()

import argparse  # noqa: E402

from evaluation.cache_hidden import cache_hidden_states  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('config_path')
    p.add_argument('model_path')
    p.add_argument('hidden_cache_dir')
    p.add_argument('--layers', required=True,
                   help="comma-separated layer indices (negative counts from the end), or 'all'")
    p.add_argument('--data', nargs='+', default=None,
                   help="data files to cache (default: the config's intrainfile and invalfile)")
    p.add_argument('--batch_size', type=int, default=1024)
    p.add_argument('--unit_rows', type=int, default=200_000, help="rows per resumable unit of work")
    p.add_argument('--num_workers', type=int, default=4, help="data loader processes per GPU")
    p.add_argument('--n_gpus', type=int, default=None, help="default: all visible GPUs")
    p.add_argument('--autocast', choices=['off', 'tf32', 'bf16'], default='off',
                   help="compute precision: off = full float32 (default); tf32 = float32 with TF32 matmuls "
                        "(much faster on A100/H100); bf16 = bfloat16 autocast. Stored values are float32 either way")
    p.add_argument('--augment_flip', choices=['config', 'on', 'off'], default='config',
                   help="include mirrored copies of the flies: as in the model's config (default), or on/off")
    p.add_argument('--dataset_cache_dir', default=None,
                   help="cache the built datasets here (init_datasets' dataset cache), so reruns skip feature "
                        "computation")
    p.add_argument('--max_rows', type=int, default=None, help="only this many rows, evenly spaced, for testing")
    p.add_argument('--overwrite', action='store_true', help="discard an existing cache instead of resuming")
    p.add_argument('--no_causal_mask', action='store_true',
                   help="full attention within each window, as the paper's caching script did (for comparison only; "
                        "not how the model ran in training)")
    p.add_argument('--include_short_context', action='store_true',
                   help="also cache the frames with fewer than contextl - 1 earlier frames in their session")
    args = p.parse_args(argv)
    cache_hidden_states(
        args.config_path, args.model_path, args.hidden_cache_dir, args.layers, args.data,
        batch_size=args.batch_size, unit_rows=args.unit_rows, num_workers=args.num_workers, n_gpus=args.n_gpus,
        autocast=args.autocast, augment_flip=None if args.augment_flip == 'config' else args.augment_flip == 'on',
        dataset_cache_dir=args.dataset_cache_dir, max_rows=args.max_rows, overwrite=args.overwrite,
        causal_mask=not args.no_causal_mask, include_short_context=args.include_short_context)


if __name__ == '__main__':
    main()
