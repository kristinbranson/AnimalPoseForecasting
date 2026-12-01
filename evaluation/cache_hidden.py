"""Cache transformer hidden states on real data, for training probes.

    python -m evaluation.cache_hidden CONFIG MODEL CACHE_DIR --layers 0,6,11 [--data FILE ...]

For every (agent, frame) that ends a full context window, runs the model on that window (with the causal mask,
as in training) and stores the hidden state at the window's last position, for the requested layers only.
--no_causal_mask runs without the mask instead, as the paper's caching script did (to compare against it).

The datasets are built with the dataset_params stored in the model file (z-score and bin parameters), never
recomputed from the data, so any data file can be used. Without --data, the config's train and val files are
cached. Flip augmentation (mirrored copies of every fly) follows the config unless --augment_flip on/off is given;
e.g. cache the probe training set with flips and the probe test set without.

Output, per data file, in CACHE_DIR/<data file name>/: the files described in evaluation/cache_store.py (rows,
one layer_XX.npy per requested layer, labels, meta.json, and done/ progress markers). Rerunning the same command
resumes after a crash or walltime kill.

Configs are read, and datasets built, by the package named by --package (or $APF_PACKAGE; default flyllm), see
evaluation/loading.py. Set APF_CODE_ROOT to a checkout of AnimalPoseForecasting to take apf/ and that package from
there instead of from this repository.

All GPUs visible to the job are used: the data is loaded once, then one process per GPU is forked, sharing the
data arrays. On the Janelia cluster, e.g.:
    bsub -n 48 -gpu "num=4" -q gpu_h100 -W 24:00 -o cache_%J.log \
        python -m evaluation.cache_hidden CONFIG MODEL CACHE_DIR --layers 0,6,11
"""
import os
import sys

_THIS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _THIS_ROOT not in sys.path:
    sys.path.insert(0, _THIS_ROOT)

from evaluation.lsf import limit_threads_to_lsf_slots  # noqa: E402

_REPO_ROOT = os.environ.get('APF_CODE_ROOT') or _THIS_ROOT
if _REPO_ROOT != _THIS_ROOT:
    sys.path.insert(0, _REPO_ROOT)  # its apf/ and animal package come first

limit_threads_to_lsf_slots()  # before numpy and torch are imported

import argparse
import math
import multiprocessing as mp
import time

import numpy as np
import torch
from numpy.lib.format import open_memmap
from numpy.lib.stride_tricks import sliding_window_view

from evaluation import loading
from evaluation.cache_store import layer_path, unit_marker
from evaluation.utils import read_json, write_json


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def unique_categories(categories):
    """Makes category names unique by appending underscores (e.g. 'control' appears twice in some files)."""
    unique = []
    for name in categories:
        name = str(name)
        while name in unique:
            name += '_'
        unique.append(name)
    return unique


def row_labels(data, agents, frames):
    """Labels of the rows: (n_rows, n_categories) int8 1, 0, or -1 where unlabeled."""
    labels = data['labels']  # (n_categories, n_frames, n_agents), same indexing as the dataset arrays
    out = np.full((len(frames), labels.shape[0]), -1, np.int8)
    for c in range(labels.shape[0]):
        y = labels[c, frames, agents]
        out[y == 1, c] = 1
        out[y == 0, c] = 0
    return out


def window_rows(dataset):
    """(agents, frames), sorted by agent then frame, of all frames that end a full context window."""
    contextl = dataset.context_length
    agents, frames = [], []
    for session in dataset.sessions:
        f = np.arange(session.start_frame + contextl - 1, session.start_frame + session.duration)
        agents.append(np.full(len(f), session.agent_id))
        frames.append(f)
    agents = np.concatenate(agents).astype(np.int32)
    frames = np.concatenate(frames).astype(np.int32)
    order = np.lexsort((frames, agents))
    return agents[order], frames[order]


class WindowBatches(torch.utils.data.Dataset):
    """Item i is the batch of input windows (batch, contextl, d_input) for rows [i*batch_size, (i+1)*batch_size).

    Slices the input arrays directly, concatenated in the same order as Dataset.get_chunk.
    """

    def __init__(self, dataset, agents, frames, batch_size):
        self.arrays = [data.array for data in dataset.inputs.values()]
        self.d_input = sum(array.shape[-1] for array in self.arrays)
        self.contextl = dataset.context_length
        self.agents, self.frames = agents, frames
        self.batch_size = batch_size

    def __len__(self):
        return math.ceil(len(self.frames) / self.batch_size)

    def __getitem__(self, i):
        sl = slice(i * self.batch_size, (i + 1) * self.batch_size)
        agents, frames = self.agents[sl], self.frames[sl]
        batch = np.empty((len(frames), self.contextl, self.d_input), np.float32)
        for agent in np.unique(agents):
            rows = agents == agent
            first = frames[rows] - self.contextl + 1
            batch[rows] = np.concatenate(
                [np.moveaxis(sliding_window_view(array[agent], self.contextl, axis=0)[first], -1, 1)
                 for array in self.arrays], axis=-1)
        return torch.from_numpy(batch)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

N_FLOAT32_LAYERS_UNDER_AUTOCAST = 1  # see hidden_last


def hidden_last(model, x, layers, mask, autocast_dtype=None):
    """Hidden states at the last position of the windows x, for the given layers: (len(layers), batch, d_model).

    mask: the causal mask, or None for full (bidirectional) attention within the window.

    Same computation as TransformerModel.forward, but stops after the last requested layer and skips the decoder.
    Under autocast, the first model.n_float32_layers_under_autocast layers run in float32, as in the model. Models
    without that attribute use 1, the value of the training code that trains with autocast (use_autocast), where
    the embedding and the first layer run in float32.
    """
    blocks = model.transformer_encoder.layers
    last = max(layers)
    out = {}
    nfp32 = (getattr(model, 'n_float32_layers_under_autocast', N_FLOAT32_LAYERS_UNDER_AUTOCAST)
             if autocast_dtype is not None else last + 1)
    with torch.autocast(x.device.type, enabled=False):
        h = model.pos_encoder(model.encoder(x) * math.sqrt(model.d_model))
        for i in range(min(nfp32, last + 1)):
            h = blocks[i](h, src_mask=mask, is_causal=mask is not None)
            if i in layers:
                out[i] = h[:, -1].float()
    if nfp32 <= last:
        with torch.autocast(x.device.type, dtype=autocast_dtype):
            for i in range(nfp32, last + 1):
                h = blocks[i](h, src_mask=mask, is_causal=mask is not None)
                if i in layers:
                    out[i] = h[:, -1].float()
    return torch.stack([out[i] for i in layers])


# ---------------------------------------------------------------------------
# Output store
# ---------------------------------------------------------------------------

def save_labels(out_dir, labels):
    np.save(os.path.join(out_dir, 'labels.npy'), labels)


def prepare_store(out_dir, meta, agents, frames, labels, overwrite):
    """Creates (or validates, to resume) the row index, labels and the per-layer arrays."""
    os.makedirs(os.path.join(out_dir, 'done'), exist_ok=True)
    meta_path = os.path.join(out_dir, 'meta.json')
    if os.path.exists(meta_path) and not overwrite:
        old = read_json(meta_path)
        keys = ['model_path', 'data_path', 'layers', 'n_rows', 'd_model', 'contextl', 'unit_rows', 'autocast',
                'augment_flip', 'causal_mask']
        old.setdefault('causal_mask', True)  # caches written before the option existed were causal
        diff = {k: (old.get(k), meta[k]) for k in keys if old.get(k) != meta[k]}
        if diff:
            raise ValueError(f"{out_dir} holds a different cache {diff}; pass --overwrite to replace it")
        print(f"Resuming in {out_dir}", flush=True)
    else:
        for name in os.listdir(os.path.join(out_dir, 'done')):
            os.remove(os.path.join(out_dir, 'done', name))
        for layer in meta['layers']:
            if os.path.exists(layer_path(out_dir, layer)):
                os.remove(layer_path(out_dir, layer))
        np.savez(os.path.join(out_dir, 'rows.npz'), agent=agents, frame=frames)
        save_labels(out_dir, labels)
        write_json(meta_path, meta)
    if not os.path.exists(os.path.join(out_dir, 'labels.npy')):
        save_labels(out_dir, labels)
    for layer in meta['layers']:
        path = layer_path(out_dir, layer)
        if not os.path.exists(path):
            open_memmap(path, mode='w+', dtype=np.float32, shape=(meta['n_rows'], meta['d_model'])).flush()


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------

def run_worker(gpu, n_workers, ctx):
    """Computes the units assigned to this worker (unit % n_workers == gpu) and writes them into the store."""
    dataset, agents, frames = ctx['dataset'], ctx['agents'], ctx['frames']
    out_dir, layers, unit_rows = ctx['out_dir'], ctx['layers'], ctx['unit_rows']
    n_units = math.ceil(len(frames) / unit_rows)
    todo = [u for u in range(gpu, n_units, n_workers) if not os.path.exists(unit_marker(out_dir, u))]
    tag = f"[worker {gpu}]"
    print(f"{tag} {len(todo)} units to compute", flush=True)
    if not todo:
        return

    device = torch.device(f'cuda:{gpu}') if torch.cuda.is_available() else torch.device('cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        # off: full float32. tf32: TF32 matmuls. bf16: as in training, the float32 part of the model (embedding and
        # first layer) uses the float32_matmul_precision the model was trained with ('high' = TF32)
        precision = {'off': 'highest', 'tf32': 'high',
                     'bf16': ctx['config'].get('float32_matmul_precision', 'highest')}[ctx['autocast']]
        torch.set_float32_matmul_precision(precision)
        torch.backends.cudnn.allow_tf32 = precision != 'highest'
        print(f"[worker {gpu}] autocast={ctx['autocast']}, float32 matmul precision={precision}", flush=True)
    model = loading.load_model(ctx['config'], dataset, ctx['model_path'], device)
    mask = (torch.nn.Transformer.generate_square_subsequent_mask(dataset.context_length, device=device)
            if ctx['causal_mask'] else None)
    autocast_dtype = {'off': None, 'tf32': None, 'bf16': torch.bfloat16}[ctx['autocast']]
    outs = [np.load(layer_path(out_dir, layer), mmap_mode='r+') for layer in layers]

    t0, done_rows = time.time(), 0
    for k, unit in enumerate(todo):
        r0, r1 = unit * unit_rows, min((unit + 1) * unit_rows, len(frames))
        loader = torch.utils.data.DataLoader(
            WindowBatches(dataset, agents[r0:r1], frames[r0:r1], ctx['batch_size']), batch_size=None,
            num_workers=ctx['num_workers'], pin_memory=device.type == 'cuda')
        row = r0
        with torch.inference_mode():
            for batch in loader:
                hidden = hidden_last(model, batch.to(device, non_blocking=True), layers, mask, autocast_dtype)
                hidden = hidden.cpu().numpy()
                for out, h in zip(outs, hidden):
                    out[row:row + len(batch)] = h
                row += len(batch)
        for out in outs:
            out.flush()
        open(unit_marker(out_dir, unit), 'w').close()
        done_rows += r1 - r0
        rate = done_rows / (time.time() - t0)
        print(f"{tag} unit {unit} done ({k + 1}/{len(todo)}), {rate:.0f} rows/s", flush=True)


def run_all(ctx, n_gpus):
    """Runs one worker per GPU, forked so they share the loaded data, or in this process for 0 or 1 GPU."""
    if n_gpus <= 1:
        run_worker(0, 1, ctx)
        return
    # CUDA must not be initialized before forking; nothing above touches it
    assert not torch.cuda.is_initialized()
    fork = mp.get_context('fork')
    procs = [fork.Process(target=run_worker, args=(gpu, n_gpus, ctx)) for gpu in range(n_gpus)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    failed = [gpu for gpu, p in enumerate(procs) if p.exitcode != 0]
    if failed:
        raise RuntimeError(f"Workers {failed} failed; rerun the same command to resume")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_layers(s, n_layers):
    layers = sorted({int(x) for x in s.split(',')}) if s != 'all' else list(range(n_layers))
    layers = [l if l >= 0 else n_layers + l for l in layers]
    assert all(0 <= l < n_layers for l in layers), f"Layers must be in [0, {n_layers})"
    return sorted(set(layers))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('config_path')
    p.add_argument('model_path')
    p.add_argument('hidden_cache_dir')
    p.add_argument('--layers', required=True, help="comma-separated layer indices (negative counts from the end), or 'all'")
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
                   help="cache the built datasets here (init_datasets' dataset cache), so reruns skip feature computation")
    p.add_argument('--package', default=None,
                   help="package that reads the config and builds the datasets, e.g. flyllm (default: $APF_PACKAGE or "
                        "flyllm)")
    p.add_argument('--max_rows', type=int, default=None, help="only this many rows, evenly spaced, for testing")
    p.add_argument('--overwrite', action='store_true', help="discard an existing cache instead of resuming")
    p.add_argument('--no_causal_mask', action='store_true',
                   help="full attention within each window, as the paper's caching script did (for comparison only; "
                        "not how the model ran in training)")
    args = p.parse_args(argv)
    if args.package is not None:
        loading.set_package(args.package)

    config = loading.load_config(args.config_path, args.model_path)
    if args.dataset_cache_dir is not None:
        config['dataset_cache_dir'] = args.dataset_cache_dir
    if args.augment_flip != 'config':
        config['augment_flip'] = args.augment_flip == 'on'
    augment_flip = bool(config.get('augment_flip', False))
    layers = parse_layers(args.layers, config['nlayers'])
    data_paths = args.data or [config['intrainfile'], config['invalfile']]
    n_gpus = torch.cuda.device_count() if args.n_gpus is None else args.n_gpus
    print(f"Layers {layers}, {n_gpus} GPUs, augment_flip={augment_flip}, causal_mask={not args.no_causal_mask}, "
          f"data: {data_paths}", flush=True)

    for data_path in data_paths:
        name = os.path.splitext(os.path.basename(data_path))[0]
        out_dir = os.path.join(args.hidden_cache_dir, name)
        t0 = time.time()
        dataset, data = loading.load_dataset(config, data_path)
        agents, frames = window_rows(dataset)
        if args.max_rows is not None and args.max_rows < len(frames):
            keep = np.unique(np.linspace(0, len(frames) - 1, args.max_rows).astype(int))  # spread over all flies
            agents, frames = agents[keep], frames[keep]
        categories = unique_categories(data['categories'])
        labels = row_labels(data, agents, frames)
        del data
        meta = {
            'config_path': os.path.abspath(args.config_path), 'model_path': os.path.abspath(args.model_path),
            'data_path': os.path.abspath(data_path), 'layers': layers, 'n_rows': int(len(frames)),
            'd_model': int(config['d_model']), 'contextl': int(dataset.context_length),
            'unit_rows': args.unit_rows, 'autocast': args.autocast, 'dtype': 'float32',
            'augment_flip': augment_flip, 'categories': categories,
            'causal_mask': not args.no_causal_mask,
            'position': 'last position of each ' + ('causal' if not args.no_causal_mask else 'unmasked') + ' window',
        }
        gb = meta['n_rows'] * meta['d_model'] * 4 * len(layers) / 1e9
        print(f"{name}: {meta['n_rows']} rows, {gb:.1f} GB, data loaded in {time.time() - t0:.0f}s -> {out_dir}",
              flush=True)
        prepare_store(out_dir, meta, agents, frames, labels, args.overwrite)
        del labels
        ctx = dict(dataset=dataset, agents=agents, frames=frames, out_dir=out_dir, layers=layers,
                   unit_rows=args.unit_rows, config=config, model_path=args.model_path,
                   batch_size=args.batch_size, num_workers=args.num_workers, autocast=args.autocast,
                   causal_mask=not args.no_causal_mask)
        run_all(ctx, n_gpus)
        print(f"{name}: done in {time.time() - t0:.0f}s", flush=True)
        del dataset, ctx


if __name__ == '__main__':
    main()
