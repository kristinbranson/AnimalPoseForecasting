"""Regroups the converted MABe22 mouse data into the challenge's official splits, with the hidden-task labels.

    python sandbox/mouse_mabe22_splits.py [--apf_dir DIR] [--raw_dir DIR] [--meta_dir DIR] [--out_dir DIR]

Input: the files mousellm/convert_mabe22.py (in taylora's mouse branch of AnimalPoseForecasting) made from all
four MABe22 mouse keypoint files, randomly split by sequence into train/val/test.npz (default:
/nrs/branson/AnimalPoseForecasting/mabe22-mouse-apf-ready-v2). Each file keeps every sequence's MABe22 name
('seqnames', by 'videoidx'), so the sequences can be regrouped by name.

MABe22 has two mouse challenges, each with its own sequences, splits and labels (github.com/damaggu/MABe2022):

round1 (keypoints)  usertrain = mouse_triplet_train.npy (UserTrain, 1600 sequences); testtrain / test1 / test2 =
                    SubmissionTrain / publicTest / privateTest (2668 / 533 / 535) of mouse_triplet_test.npy, as in
                    round1/metadata/jax_split.json. Labels: the 13 tasks of mouse_triplets_test_labels.npy.
round2 (video)      usertrain = mouse_user_train.npy (784); testtrain / test1 / test2 = SubmissionTrain /
                    publicTest / privateTest (1307 / 261 / 262) of mouse_submission_keypoints.npy, as in
                    round2/metadata/mouse_round2_splits/*.json (the same split for every task). Labels: the 13
                    tasks of mouse_submission_labels.npy, plus the four re-annotated manual behaviors the MABe22
                    paper reports for mice (chase, face_sniff, anal_sniff, three_huddle;
                    round2/metadata/mouse_new_splits/labels.npy), which exist for 400 of the submission sequences
                    only and are NaN elsewhere. These 400 have their own split, so they are spread over round2's
                    testtrain / test1 / test2 (200 / 99 / 100).
round2_behaviors    The manual behaviors' own split (round2/metadata/mouse_new_splits/split_files/*.json, the same
                    for the four behaviors): testtrain / test1 / test2 = SubmissionTrain / publicTest /
                    privateTest (320 / 40 / 40) of those 400 sequences; labels: the four behaviors only. Its
                    UserTrain is the same 320 sequences as SubmissionTrain, so no usertrain file is written.
The MABe22 paper's mouse table is round2: Exp. day, Time of day, Strain and Lights with round2's split, and
Manual behaviors (chase, huddle, face sniff, anal sniff) with round2_behaviors' split.

Each output file has the input files' fields (X, ids, frames, videoidx, arenabounds, kpnames, seqnames,
seqsourcefiles), restricted to the split's sequences in the split file's order, plus labels in the format of
the fly v3 files: y (n_categories, n_frames, n_mice) float32, NaN where unlabeled, and categories (names). The
MABe22 labels are per frame, so all three mice get the same value. experiment_day and time_of_day are
continuous (0-1, as MABe22 scales them; scored with MSE), the rest binary (scored with F1). In usertrain, the
'chases' and 'lights' annotations that ship with the user-train keypoints are kept; other categories are NaN.
Track ids are renumbered to be unique within each output file. Sequences the converter dropped (all-zero or
duplicate keypoints) are missing; their numbers are printed and saved in summary.json.

BadTracking labels and the training file combined.npz (usertrain + testtrain) are added afterwards, by
sandbox/mouse_bad_tracking.py --add; rerun that after this script.
"""
import argparse
import json
import os
import shutil

import numpy as np

DEFAULT_APF_DIR = '/nrs/branson/AnimalPoseForecasting/mabe22-mouse-apf-ready-v2'
DEFAULT_RAW_DIR = '/nrs/branson/AnimalPoseForecasting/mabe22-mouse'
DEFAULT_OUT_DIR = '/nrs/branson/AnimalPoseForecasting/mabe22-mouse-apf-ready-v2-mabe22-splits'
SPLIT_NAMES = {'usertrain': 'UserTrain', 'testtrain': 'SubmissionTrain', 'test1': 'publicTest', 'test2': 'privateTest'}
ROUNDS = {
    'round1': dict(split_file='round1/metadata/jax_split.json', user_file='mouse_triplet_train.npy',
                   test_file='mouse_triplet_test.npy', label_files=['mouse_triplets_test_labels.npy']),
    'round2': dict(split_file='round2/metadata/mouse_round2_splits/strain.json', user_file='mouse_user_train.npy',
                   test_file='mouse_submission_keypoints.npy',
                   label_files=['mouse_submission_labels.npy', 'round2/metadata/mouse_new_splits/labels.npy']),
    # The manual behaviors have their own split of their 400 sequences (UserTrain is the same as SubmissionTrain)
    'round2_behaviors': dict(split_file='round2/metadata/mouse_new_splits/split_files/chase.json', user_file=None,
                             test_file='mouse_submission_keypoints.npy',
                             label_files=['round2/metadata/mouse_new_splits/labels.npy']),
}
# MABe22 metadata files used here, from https://github.com/damaggu/MABe2022 (main)
META_FILES = ['round1/metadata/jax_split.json', 'round1/metadata/jax_tasks.json',
              'round2/metadata/mouse_round2_splits/strain.json', 'round2/metadata/mouse_round2_tasks.json',
              'round2/metadata/mouse_behaviors_tasks.json', 'round2/metadata/mouse_new_splits/labels.npy',
              'round2/metadata/mouse_new_splits/split_files/chase.json']
GITHUB_RAW = 'https://raw.githubusercontent.com/damaggu/MABe2022/main/'


def fetch_meta(meta_dir):
    """Downloads the MABe22 metadata files that are not in meta_dir yet."""
    import urllib.request
    for rel in META_FILES:
        path = os.path.join(meta_dir, rel)
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            print(f"downloading {rel}", flush=True)
            urllib.request.urlretrieve(GITHUB_RAW + rel, path + '.tmp')
            os.replace(path + '.tmp', path)


def load_apf(apf_dir):
    """The converted files' arrays, concatenated, and {seqname: (file index, row indices)}."""
    parts, index = [], {}
    for i, name in enumerate(['train', 'val', 'test']):
        z = np.load(os.path.join(apf_dir, name + '.npz'))
        d = {k: z[k] for k in ['X', 'ids', 'frames', 'videoidx', 'arenabounds', 'seqnames', 'seqsourcefiles',
                                'kpnames']}
        vid = d['videoidx'][:, 0]
        order = np.argsort(vid, kind='stable')
        bounds = np.searchsorted(vid[order], np.arange(len(d['seqnames']) + 1))
        for v, seq in enumerate(d['seqnames']):
            rows = order[bounds[v]:bounds[v + 1]]
            index[str(seq)] = (i, rows[np.argsort(d['frames'][rows, 0], kind='stable')], str(d['seqsourcefiles'][v]))
        parts.append(d)
        print(f"{name}.npz: {len(d['seqnames'])} sequences, {len(vid)} frames", flush=True)
    return parts, index


def load_labels(raw_dir, meta_dir, label_files):
    """[(vocabulary, label_array, frame_number_map)] of the label files."""
    out = []
    for f in label_files:
        path = os.path.join(raw_dir, f) if os.path.exists(os.path.join(raw_dir, f)) else os.path.join(meta_dir, f)
        d = np.load(path, allow_pickle=True).item()
        out.append(([str(v) for v in d['vocabulary']], d['label_array'], d['frame_number_map']))
    return out


def user_annotations(raw_dir, user_file):
    """{seqname: {category: (1800,) labels}} from the user-train keypoint file's annotations."""
    d = np.load(os.path.join(raw_dir, user_file), allow_pickle=True).item()
    vocab = [str(v) for v in d['vocabulary']]
    return {k: dict(zip(vocab, s['annotations'])) for k, s in d['sequences'].items() if 'annotations' in s}


def write_split(path, seqs, parts, index, categories, labels, annotations):
    """Writes the npz of the sequences seqs (in this order) that the converter kept. Returns the missing ones."""
    present = [s for s in seqs if s in index]
    missing = [s for s in seqs if s not in index]
    rows_per_seq = [index[s][1] for s in present]
    n = sum(len(r) for r in rows_per_seq)
    n_kp, n_mice = parts[0]['X'].shape[0], parts[0]['X'].shape[3]
    X = np.empty((n_kp, 2, n, n_mice), np.float32)
    ids = np.empty((n, n_mice), np.int64)
    frames = np.empty((n, 1), np.int64)
    videoidx = np.empty((n, 1), np.int64)
    arenabounds = np.empty((n, 4), np.float32)
    y = np.full((len(categories), n, n_mice), np.nan, np.float32)
    cat_index = {c: i for i, c in enumerate(categories)}
    next_id, r0 = 0, 0
    for v, (seq, rows) in enumerate(zip(present, rows_per_seq)):
        d = parts[index[seq][0]]
        r1 = r0 + len(rows)
        X[:, :, r0:r1] = d['X'][:, :, rows]
        f = d['frames'][rows, 0]
        frames[r0:r1, 0] = f
        videoidx[r0:r1, 0] = v
        arenabounds[r0:r1] = d['arenabounds'][rows]
        old = d['ids'][rows]
        new = np.full_like(old, -1)
        for track in np.unique(old[old >= 0]):  # unique within the file: number the tracks per sequence
            new[old == track] = next_id
            next_id += 1
        ids[r0:r1] = new
        for vocab, label_array, frame_map in labels:
            if seq in frame_map:
                start, _ = frame_map[seq]
                for k, c in enumerate(vocab):
                    y[cat_index[c], r0:r1, :] = label_array[k, start + f][:, None]
        for c, values in annotations.get(seq, {}).items():
            if c in cat_index:
                y[cat_index[c], r0:r1, :] = values[f][:, None]
        r0 = r1
    seqnames = np.array(present)
    sources = np.array([index[s][2] for s in present])
    tmp = path + '.tmp.npz'
    np.savez(tmp, X=X, ids=ids, frames=frames, videoidx=videoidx, arenabounds=arenabounds, y=y,
             categories=np.array(categories), kpnames=parts[0]['kpnames'], seqnames=seqnames, seqsourcefiles=sources)
    os.replace(tmp, path)
    return missing, n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--apf_dir', default=DEFAULT_APF_DIR, help="the converter's train/val/test.npz")
    p.add_argument('--raw_dir', default=DEFAULT_RAW_DIR, help="the MABe22 mouse download")
    p.add_argument('--meta_dir', default=None, help="MABe22 github metadata (default OUT_DIR/metadata; downloaded "
                                                   "if missing)")
    # required, so that the default can't overwrite someone else's split files by accident
    p.add_argument('--out_dir', required=True, help=f'where to write the split files (e.g. {DEFAULT_OUT_DIR})')
    p.add_argument('--rounds', nargs='+', default=list(ROUNDS), choices=list(ROUNDS))
    args = p.parse_args()
    meta_dir = args.meta_dir or os.path.join(args.out_dir, 'metadata')
    os.makedirs(meta_dir, exist_ok=True)
    fetch_meta(meta_dir)

    parts, index = load_apf(args.apf_dir)
    summary = {'apf_dir': args.apf_dir, 'raw_dir': args.raw_dir, 'meta_dir': meta_dir}
    for rnd in args.rounds:
        spec = ROUNDS[rnd]
        split = json.load(open(os.path.join(meta_dir, spec['split_file'])))
        labels = load_labels(args.raw_dir, meta_dir, spec['label_files'])
        categories = [c for vocab, _, _ in labels for c in vocab]
        assert len(set(categories)) == len(categories), categories
        annotations = user_annotations(args.raw_dir, spec['user_file']) if spec['user_file'] else {}
        out = os.path.join(args.out_dir, rnd)
        os.makedirs(out, exist_ok=True)
        summary[rnd] = {'categories': categories, 'splits': {}}
        for name, key in SPLIT_NAMES.items():
            if name == 'usertrain' and not spec['user_file']:
                continue
            seqs = split[key]
            sources = {index[s][2] for s in seqs if s in index}
            expected = spec['user_file'] if name == 'usertrain' else spec['test_file']
            assert sources <= {expected}, (rnd, name, sources)
            missing, n = write_split(os.path.join(out, name + '.npz'), seqs, parts, index, categories, labels,
                                     annotations if name == 'usertrain' else {})
            summary[rnd]['splits'][name] = {'mabe22_split': key, 'n_sequences': len(seqs) - len(missing),
                                            'n_frames': n, 'missing_sequences': missing}
            print(f"{rnd}/{name}.npz: {len(seqs) - len(missing)} of {len(seqs)} {key} sequences "
                  f"({len(missing)} dropped by the converter), {n} frames", flush=True)
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    shutil.copy(os.path.abspath(__file__), os.path.join(args.out_dir, os.path.basename(__file__)))


if __name__ == '__main__':
    main()
