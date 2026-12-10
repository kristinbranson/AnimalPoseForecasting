"""Evaluate a trained model on held-out test data: how well it simulates, and what its hidden states encode
(evaluation/stages.py describes the stages and the data options).

On the Janelia cluster, every unfinished stage as an LSF job (evaluation/utils/lsf.py), then exits. Started outside an
LSF job (e.g. on a login node), the command itself runs in a small interactive LSF job, its output shown here:
    python -m evaluation.scripts.evaluate CONFIG MODEL
    python -m evaluation.scripts.evaluate CONFIG MODEL --status            # what is done, queued, running or failed
    python -m evaluation.scripts.evaluate CONFIG MODEL --dry_run           # prints the bsub commands only
On this machine instead, every unfinished stage, one after the other:
    python -m evaluation.scripts.evaluate CONFIG MODEL --local
    python -m evaluation.scripts.evaluate CONFIG MODEL --local --status    # what is done

Running the same command again runs (or submits) only what has not finished, so it also resumes after a failure or a
walltime kill. Results go to OUT_ROOT/<config name>_<model name>/ (--out_root), the large hidden-state caches to
CACHE_ROOT/<same name>/ (--cache_root).

--stages runs only some stages, e.g. the MABe22 protocol, probes trained on val and scored on test1 to choose a model:
    python -m evaluation.scripts.evaluate CONFIG MODEL --probe_train_data val --probe_test_data TEST1_FILE \\
        --stages cache_train cache_test probes
and once a model is chosen, its probes scored on test2 with evaluation/scripts/apply_probes.py.

One stage of a run that exists (e.g. what an LSF job runs):
    python -m evaluation.scripts.evaluate stage NAME RUN_DIR [--shard i/n]
"""
import os
import sys

# Set up before numpy, torch and tqdm are imported: this repository on the path when the script is run by its file
# name; outside an LSF job (e.g. on a login node), the command rerun in an LSF job, so the login node imports and loads
# nothing heavy; in an LSF job, numpy's and torch's thread counts limited to the job's slots; and no progress bar per
# simulated window (they read these settings when imported)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from evaluation.utils import lsf  # noqa: E402

if __name__ == '__main__':
    lsf.leave_login_node(sys.argv[1:])
lsf.limit_threads_to_lsf_slots()
os.environ.setdefault('TQDM_DISABLE', '1')

import argparse  # noqa: E402
import time  # noqa: E402

from evaluation.stages import ALL_STAGES, create_run, print_status, run_local, run_stage  # noqa: E402

DEFAULT_OUT_ROOT = os.environ.get('APF_EVAL_OUT_ROOT',
                                  "/groups/branson/home/eyjolfsdottire/AnimalPoseForecastingData/paper_eval")
DEFAULT_CACHE_ROOT = os.environ.get('APF_EVAL_CACHE_ROOT', "/nrs/branson/AnimalPoseForecasting/paper_eval_cache")


def stage_main(argv):
    p = argparse.ArgumentParser(prog='python -m evaluation.scripts.evaluate stage')
    p.add_argument('name', choices=ALL_STAGES)
    p.add_argument('run_dir')
    p.add_argument('--shard', default='1/1', help="i/n: simulate only the windows k with k %% n == i - 1")
    args = p.parse_args(argv)
    shard, n_shards = (int(x) for x in args.shard.split('/'))
    run_stage(args.name, args.run_dir, shard, n_shards)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == 'stage':
        stage_main(argv[1:])
        return

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('config_path')
    p.add_argument('model_path')
    p.add_argument('--status', action='store_true', help="print what is done (and, without --local, queued or running)")
    p.add_argument('--out_root', default=DEFAULT_OUT_ROOT, help="default: $APF_EVAL_OUT_ROOT or %(default)s")
    p.add_argument('--cache_root', default=DEFAULT_CACHE_ROOT, help="default: $APF_EVAL_CACHE_ROOT or %(default)s")
    p.add_argument('--sim_dir', default=None, help="reuse these simulation windows instead of simulating")
    p.add_argument('--shared_frames', default=None,
                   help="mask of the agent-frames every compared model simulated (default: the profile's; '' for "
                        "none)")
    p.add_argument('--sim_data', default=None,
                   help="data to simulate (and to compare simulations with): train, val, test (the profile's test "
                        "file) or a file path; default: test")
    p.add_argument('--probe_train_data', default=None,
                   help="data to train the probes on: train, val, test or a file path; default: train")
    p.add_argument('--probe_test_data', nargs='+', default=None,
                   help="data to score the probes on, each separately: train, val, test or file paths; default: test")
    p.add_argument('--stages', nargs='+', default=None, choices=ALL_STAGES,
                   help="run only these stages (default: all); the stages they need must be done or listed too")
    p.add_argument('--cache_autocast', choices=['match', 'off', 'tf32', 'bf16'], default='match',
                   help="precision of the hidden-state pass: match = bf16 if the model was trained with autocast")
    p.add_argument('--max_windows', type=int, default=None, help="use only the first windows (testing)")
    p.add_argument('--force', action='store_true', help="start this run over if its settings changed")
    p.add_argument('--local', action='store_true', help="run the stages on this machine instead of submitting them to "
                                                        "LSF")
    g = p.add_argument_group('LSF')
    g.add_argument('--submit_queue', default=None,
                   help="queue of the small interactive job in which this command runs when started outside LSF "
                        "(it checks the run and submits the stages); default: LSF's default queue")
    g.add_argument('--dry_run', action='store_true', help="print the bsub commands only")
    g.add_argument('--gpu_queue', default=None,
                   help="queue for every GPU stage (simulate, cache_*, probes, realism), e.g. gpu_h200")
    g.add_argument('--cpu_queue', default=None,
                   help="queue for the CPU stages (behaviors, video, summary); default: LSF's default queue")
    g.add_argument('--res', action='append', default=[], metavar='STAGE.KEY=VALUE',
                   help="LSF resources, e.g. simulate.n_jobs=32, behaviors.slots=64, probes.queue=gpu_h100")
    args = p.parse_args(argv)
    if args.dry_run and args.local:
        p.error("--dry_run prints the LSF commands; it doesn't go with --local")
    resources = None if args.local else lsf.parse_resources(args.res, args.gpu_queue, args.cpu_queue)

    data = {'sim_data': args.sim_data, 'probe_train_data': args.probe_train_data,
            'probe_test_data': args.probe_test_data}
    kwargs = dict(data=data, sim_dir=args.sim_dir, shared_frames=args.shared_frames, stages=args.stages,
                  cache_autocast=args.cache_autocast, max_windows=args.max_windows)
    if args.status:
        run = create_run(args.config_path, args.model_path, args.out_root, args.cache_root, **kwargs,
                         existing_only=True)
        print_status(run, None if args.local else lsf.active_jobs(run))
        return
    run = create_run(args.config_path, args.model_path, args.out_root, args.cache_root, **kwargs, force=args.force)
    print(f"Run {run.dir}")
    if args.local:
        run_local(run)
    elif args.dry_run:
        lsf.submit(run, resources, dry_run=True)
    else:
        log = run.path('logs', f"submit_{time.strftime('%Y%m%d_%H%M%S')}.log")
        print(f"Output also saved to {log}")
        with lsf.log_output(log):
            lsf.submit(run, resources)
        print("\nCheck progress with the same command and --status")


if __name__ == '__main__':
    main()
