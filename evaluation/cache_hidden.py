"""Transformer hidden states on real data, for training probes: computing them, and the files that store them.

For every (agent, frame) that ends a full context window, the model runs on that window (with the causal mask, as in
training, or without it as the paper's caching script did) and the hidden state at the window's last position is
stored, for the requested layers only. With include_short_context, the hidden states of the frames with fewer
than contextl - 1 earlier frames in their session, which have context lengths shorter than the full trained contextl,
are stored too. The datasets are built with the dataset_params stored in the model file
(z-score and bin parameters), never recomputed from the data, so any data file can be used.

All GPUs visible to the process are used: the data is loaded once, then one process per GPU is forked, sharing the
data arrays. Run it with evaluation/scripts/run_cache_hidden.py.

A cache directory, one per data file (CACHE_DIR/<data file name>/), holds:
    rows.npz         agent, frame (int32): row i of every layer file is the hidden state of agent[i] at frame[i]
    layer_XX.npy     (n_rows, d_model) float32, one per cached layer
    labels.npy       (n_rows, n_categories) int8 behavior labels of each row: 1, 0, or -1 for unlabeled
    meta.json        what was cached and how, including the category names (columns of labels.npy)
    done/unit_XXXXX  progress markers of the units of rows written so far; computing the same cache again resumes
The functions at the end read these files (load_cache, e.g. for a notebook).
"""
import math
import multiprocessing as mp
import os
import time

import numpy as np
import torch
from numpy.lib.format import open_memmap

from evaluation.utils import loading
from evaluation.utils.utils import read_json, write_json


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


def window_rows(dataset, include_short_context=False):
    """(agents, frames, window_starts), sorted by agent then frame, of all frames to cache. 
    If include_short_context==False, then this is all frames that end a full context window (default). 
    If include_short_context==True, then this is all frames. 
    window_starts[i] is the start of the window for computing the hidden state for agents[i], frames[i]
    """
    contextl = dataset.context_length
    agents, frames, window_starts = [], [], []
    for session in dataset.sessions:
        start = session.start_frame if include_short_context else session.start_frame + contextl - 1
        f = np.arange(start, session.start_frame + session.duration)
        agents.append(np.full(len(f), session.agent_id))
        frames.append(f)
        window_starts.append(np.maximum(f - contextl + 1, session.start_frame))
    agents = np.concatenate(agents).astype(np.int32)
    frames = np.concatenate(frames).astype(np.int32)
    window_starts = np.concatenate(window_starts).astype(np.int32)
    order = np.lexsort((frames, agents))
    return agents[order], frames[order], window_starts[order]


class WindowBatches(torch.utils.data.Dataset):
    """Item i is the batch of input windows (batch, contextl, d_input) for rows [i*batch_size, (i+1)*batch_size).

    Slices the input arrays directly, concatenated in the same order as Dataset.get_chunk.

    A row's window holds the inputs from the row's window start to the row's frame, at indices 0 to last_index, 
    and zeros at any later indices.
    """

    def __init__(self, dataset, agents, frames, window_starts, batch_size):
        self.arrays = [data.array for data in dataset.inputs.values()]
        self.d_input = sum(array.shape[-1] for array in self.arrays)
        self.contextl = dataset.context_length
        self.agents, self.frames, self.window_starts = agents, frames, window_starts
        self.batch_size = batch_size

    def __len__(self):
        return math.ceil(len(self.frames) / self.batch_size)

    def __getitem__(self, i):
        sl = slice(i * self.batch_size, (i + 1) * self.batch_size)
        agents, frames, window_starts = self.agents[sl], self.frames[sl], self.window_starts[sl]
        offsets = np.arange(self.contextl)
        batch = np.empty((len(frames), self.contextl, self.d_input), np.float32)
        for agent in np.unique(agents):
            rows = agents == agent
            # frame numbers (n_rows, contextl), kept inside the array; the entries after each row's frame are
            # zeroed below
            window = np.minimum(window_starts[rows, None] + offsets, self.arrays[0].shape[1] - 1)
            batch[rows] = np.concatenate([array[agent][window] for array in self.arrays], axis=-1)
        last_index = (frames - window_starts).astype(np.int64)
        batch[offsets > last_index[:, None]] = 0
        return torch.from_numpy(batch), torch.from_numpy(last_index)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

N_FLOAT32_LAYERS_UNDER_AUTOCAST = 1  # see hidden_last


def hidden_last(model, x, layers, mask, autocast_dtype=None, last_index=None):
    """Hidden states at the last position of the windows x, for the given layers: (len(layers), batch, d_model).

    last_index: (batch,) int64, the index of each window's last frame, where its hidden state is taken; None uses -1
    mask: the causal mask, or None for full (bidirectional) attention within the window.

    Same computation as TransformerModel.forward, but stops after the last requested layer and skips the decoder.
    Under autocast, the first model.n_float32_layers_under_autocast layers run in float32, as in the model. Models
    without that attribute use 1, the value of the training code that trains with autocast (use_autocast), where
    the embedding and the first layer run in float32.
    """
    blocks = model.transformer_encoder.layers
    last = max(layers)
    out = {}
    rows = torch.arange(x.shape[0], device=x.device)
    last_index = torch.full_like(rows, x.shape[1] - 1) if last_index is None else last_index
    nfp32 = (getattr(model, 'n_float32_layers_under_autocast', N_FLOAT32_LAYERS_UNDER_AUTOCAST)
             if autocast_dtype is not None else last + 1)
    with torch.autocast(x.device.type, enabled=False):
        h = model.pos_encoder(model.encoder(x) * math.sqrt(model.d_model))
        for i in range(min(nfp32, last + 1)):
            h = blocks[i](h, src_mask=mask, is_causal=mask is not None)
            if i in layers:
                out[i] = h[rows, last_index].float()
    if nfp32 <= last:
        with torch.autocast(x.device.type, dtype=autocast_dtype):
            for i in range(nfp32, last + 1):
                h = blocks[i](h, src_mask=mask, is_causal=mask is not None)
                if i in layers:
                    out[i] = h[rows, last_index].float()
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
                'augment_flip', 'causal_mask', 'include_short_context']
        old.setdefault('causal_mask', True)  # caches written before the option existed were causal
        old.setdefault('include_short_context', False)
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
    dataset, agents, frames, window_starts = ctx['dataset'], ctx['agents'], ctx['frames'], ctx['window_starts']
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
            WindowBatches(dataset, agents[r0:r1], frames[r0:r1], window_starts[r0:r1], ctx['batch_size']),
            batch_size=None, num_workers=ctx['num_workers'], pin_memory=device.type == 'cuda')
        row = r0
        with torch.inference_mode():
            for batch, last_index in loader:
                hidden = hidden_last(model, batch.to(device, non_blocking=True), layers, mask, autocast_dtype,
                                     last_index.to(device, non_blocking=True))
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
# Computing a cache
# ---------------------------------------------------------------------------

def cache_hidden_states(config_path, model_path, cache_dir, layers, data_paths=None, *, batch_size=1024,
                        unit_rows=200_000, num_workers=4, n_gpus=None, autocast='off', augment_flip=None,
                        dataset_cache_dir=None, max_rows=None, overwrite=False, causal_mask=True,
                        include_short_context=False):
    """Caches the hidden states of `layers` (e.g. '5' or '0,6,11') for every data file, in
    cache_dir/<data file name>/ (see the module docstring); resumes a partly computed cache.

    Args:
        data_paths: data files (default: the config's intrainfile and invalfile).
        unit_rows: rows per resumable unit of work.
        num_workers: data loader processes per GPU.
        n_gpus: default: all visible GPUs.
        autocast: 'off' (full float32), 'tf32' (TF32 matmuls) or 'bf16' (bfloat16 autocast); the stored values are
            float32 either way.
        augment_flip: include mirrored copies of the agents (True/False), or None to follow the config.
        dataset_cache_dir: cache the built datasets here (init_datasets' dataset cache).
        max_rows: only this many rows, evenly spaced, for testing.
        overwrite: discard an existing cache instead of resuming.
        causal_mask: False for full attention within each window, as the paper's caching script did (for comparison
            only; not how the model ran in training).
        include_short_context: also cache the frames with fewer than contextl - 1 earlier frames in their session
            (needs causal_mask).
    """
    if include_short_context and not causal_mask:
        raise ValueError("include_short_context needs the causal mask")
    config = loading.load_config(config_path, model_path)
    if dataset_cache_dir is not None:
        config['dataset_cache_dir'] = dataset_cache_dir
    if augment_flip is not None:
        config['augment_flip'] = augment_flip
    augment_flip = bool(config.get('augment_flip', False))
    n_layers = config['nlayers']
    layers = list(range(n_layers)) if str(layers) == 'all' else [int(x) for x in str(layers).split(',')]
    layers = sorted({l if l >= 0 else n_layers + l for l in layers})  # negative counts from the end
    assert all(0 <= l < n_layers for l in layers), f"Layers must be in [0, {n_layers})"
    data_paths = data_paths or [config['intrainfile'], config['invalfile']]
    n_gpus = torch.cuda.device_count() if n_gpus is None else n_gpus
    print(f"Layers {layers}, {n_gpus} GPUs, augment_flip={augment_flip}, causal_mask={causal_mask}, "
          f"data: {data_paths}", flush=True)

    for data_path in data_paths:
        name = os.path.splitext(os.path.basename(data_path))[0]
        out_dir = os.path.join(cache_dir, name)
        t0 = time.time()
        dataset, data = loading.load_dataset(config, data_path)
        agents, frames, window_starts = window_rows(dataset, include_short_context)
        if max_rows is not None and max_rows < len(frames):
            keep = np.unique(np.linspace(0, len(frames) - 1, max_rows).astype(int))  # spread over all agents
            agents, frames, window_starts = agents[keep], frames[keep], window_starts[keep]
        # The behavior labels of every row are stored with the hidden states (labels.npy, one column per category,
        # named in meta.json), because only here is the data file loaded: probes.py then needs only the cache, not
        # the data and the dataset code, and its training and test rows line up with the labels by construction
        categories = unique_categories(data['categories'])
        labels = row_labels(data, agents, frames)
        del data
        meta = {
            'config_path': os.path.abspath(config_path), 'model_path': os.path.abspath(model_path),
            'data_path': os.path.abspath(data_path), 'layers': layers, 'n_rows': int(len(frames)),
            'd_model': int(config['d_model']), 'contextl': int(dataset.context_length),
            'unit_rows': unit_rows, 'autocast': autocast, 'dtype': 'float32',
            'augment_flip': augment_flip, 'categories': categories,
            'causal_mask': causal_mask,
            'include_short_context': include_short_context,
            'position': 'last position of each ' + ('causal' if causal_mask else 'unmasked') + ' window',
        }
        gb = meta['n_rows'] * meta['d_model'] * 4 * len(layers) / 1e9
        print(f"{name}: {meta['n_rows']} rows, {gb:.1f} GB, data loaded in {time.time() - t0:.0f}s -> {out_dir}",
              flush=True)
        prepare_store(out_dir, meta, agents, frames, labels, overwrite)
        del labels
        ctx = dict(dataset=dataset, agents=agents, frames=frames, window_starts=window_starts, out_dir=out_dir,
                   layers=layers, unit_rows=unit_rows, config=config, model_path=model_path,
                   batch_size=batch_size, num_workers=num_workers, autocast=autocast,
                   causal_mask=causal_mask)
        run_all(ctx, n_gpus)
        print(f"{name}: done in {time.time() - t0:.0f}s", flush=True)
        del dataset, ctx


# ---------------------------------------------------------------------------
# Cache files
# ---------------------------------------------------------------------------

def layer_tag(layer):
    """File/folder name of a layer: 4 -> '04', and derived layers such as '4.5' -> '04.5'."""
    head, _, tail = str(layer).partition('.')
    return f"{int(head):02d}" + (f".{tail}" if tail else '')


def layer_path(cache_dir, layer):
    return os.path.join(cache_dir, f"layer_{layer_tag(layer)}.npy")


def unit_marker(cache_dir, unit):
    return os.path.join(cache_dir, 'done', f"unit_{unit:05d}")


def read_meta(cache_dir):
    return read_json(os.path.join(cache_dir, 'meta.json'))


def missing_units(cache_dir, meta):
    n_units = math.ceil(meta['n_rows'] / meta['unit_rows'])
    return [u for u in range(n_units) if not os.path.exists(unit_marker(cache_dir, u))], n_units


def check_complete(cache_dir, meta):
    missing, n_units = missing_units(cache_dir, meta)
    if missing:
        raise RuntimeError(f"{cache_dir} is incomplete ({len(missing)}/{n_units} units missing)")


def is_complete(cache_dir, layer):
    """Whether cache_dir holds every row of `layer`."""
    if not os.path.exists(os.path.join(cache_dir, 'meta.json')):
        return False
    meta = read_meta(cache_dir)
    return layer in meta['layers'] and not missing_units(cache_dir, meta)[0]


def cache_layers(meta):
    """Layer names in a cache: the model's layers, and derived ones (e.g. a bottleneck '4.5')."""
    return [str(l) for l in meta['layers']] + list(meta.get('derived_layers', {}))


def layer_array(cache_dir, layer):
    """The (n_rows, d_model) hidden states of a layer, memory-mapped."""
    return np.load(layer_path(cache_dir, layer), mmap_mode='r')


def load_cache(cache_dir, layer):
    """(agents, frames, hidden states memmap) of a finished cache directory, e.g. for a notebook."""
    check_complete(cache_dir, read_meta(cache_dir))
    rows = np.load(os.path.join(cache_dir, 'rows.npz'))
    return rows['agent'], rows['frame'], layer_array(cache_dir, layer)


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
