"""Tables of the evaluations of settings fitted by group_embedding.py fit (e.g. the coordinate search's fits), from
their saved summary.json files.

Every setting's directory holds summary.json (the setting's parameters, written by group_embedding.py fit;
setting_parameters reads it) and one directory per evaluation (eval_test1/ and others: summary.json from
group_embedding.py score, with the column averages 'columns<suffix>' and the per-task scores 'per_task<suffix>';
averages leave out the dataset's excluded tasks, for flies male71G01_femaleBDP).

Tables (Markdown, printed), from the repository's root:
    python -m evaluation.scripts.mabe22.analysis settings EVAL_DIR [EVAL_DIR ...] [--test_set test1] [--versions ...]
        [--compact]
    python -m evaluation.scripts.mabe22.analysis per_task EVAL_DIR [EVAL_DIR ...] --config RUN_FILE
        [--versions '' _tuned_or_pooled_permaug] [--test_set test1]
per_task takes the dataset's task categories from a run config (RUN_FILE, e.g.
evaluation/scripts/mabe22/configs/run_fly_small_all_epoch500.json, which names its dataset config;
group_embedding.load_run_config). Each subcommand's help (SUBCOMMAND -h) describes it. The tables read only settings
fitted by group_embedding.py fit; the fits of earlier fit scripts (not in this repository) lack some of the parameters
they show.
"""
import argparse
import json
import os
import sys

import numpy as np

# This repository on the path when the script is run by its file name
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from evaluation.scripts.mabe22.group_embedding import (AUGMENTATIONS, BASE_SCORE_VERSIONS, POOLED_SUFFIX,  # noqa: E402
                                                       SCORE_VERSIONS, SUMMARY_FILE, TARGETS, column_average,
                                                       load_run_config)

# ---------------------------------------------------------------------------------------------------------------------
# Score versions
# ---------------------------------------------------------------------------------------------------------------------

# The tables show score versions, the summary.json key suffixes of group_embedding.py score. The evaluator trains a
# linear probe on the embedding for each task (for each animal slot, for a per-animal task) with each of three random
# seeds; a version says how the probes are trained and their predictions combined. Its suffix is a vote suffix (a key
# of group_embedding.BASE_SCORE_VERSIONS: '' is ridge penalty alpha 1 with a frame positive if any seed's probe says
# so, the official score; '_majority' is alpha 1 with a majority vote over the seeds; '_tuned' is each task's alpha
# chosen on the evaluator's held-out 10% with a majority vote; '_tuned_or' is the chosen alpha with a frame positive if
# any seed's probe says so), then POOLED_SUFFIX or nothing (POOLED_SUFFIX: each per-animal task scored on the test
# frames of all animal slots pooled; without it, the mean of the slots' scores), then an augmentation suffix (a key of
# group_embedding.AUGMENTATIONS: the per-animal probes trained on augmented frames) or nothing. Avg. F1, which the
# tables sort by, is the mean F1 over the classification tasks that are not in the dataset config's
# excluded_from_averages.
TUNED_POOLED = '_tuned' + POOLED_SUFFIX  # chosen alpha, majority vote, per-animal tasks pooled
TUNED_OR_POOLED = '_tuned_or' + POOLED_SUFFIX  # chosen alpha, any seed, per-animal tasks pooled
# tuned OR pooled with permutation-augmented per-animal probes: the score the earlier search rounds compared on, which
# the settings tables list first and sort the --compact table by (the coordinate search compares on the official score)
MAIN = SCORE_VERSIONS['tuned_or']
# the title of each score version with the standard (not augmented) per-animal probes, in the order of the settings
# tables
BASE_VERSION_TITLES = {TUNED_OR_POOLED: 'chosen alpha, any seed, pooled',
                       TUNED_POOLED: 'tuned pooled: chosen alpha, majority vote, pooled',
                       '_tuned': 'chosen alpha, majority vote, slot mean',
                       '_tuned_or': 'chosen alpha, any seed, slot mean',
                       '_majority' + POOLED_SUFFIX: 'alpha 1, majority vote, pooled',
                       '_majority': 'alpha 1, majority vote, slot mean',
                       POOLED_SUFFIX: 'official (alpha 1, any seed), pooled',
                       '': 'official (alpha 1, any seed), slot mean'}
# the titled versions are exactly those that group_embedding.py score writes for flies with the standard probes: each
# vote suffix of group_embedding.BASE_SCORE_VERSIONS, with and without POOLED_SUFFIX
assert set(BASE_VERSION_TITLES) == {vote + pooling for vote in BASE_SCORE_VERSIONS for pooling in ['', POOLED_SUFFIX]}
# the title of every score version: the standard probes' versions, then each augmentation's
VERSION_TITLES = {**BASE_VERSION_TITLES,
                  **{version + tag: f"{title}, {augmentation['name']} per-animal probes"
                     for tag, augmentation in AUGMENTATIONS.items() for version, title in BASE_VERSION_TITLES.items()}}
DEFAULT_VERSIONS = [MAIN] + [version for version in VERSION_TITLES if version != MAIN]  # settings' default --versions
# settings --compact: the score columns, each with its title, its score version and its column of the averages
COMPACT_SCORES = [
    {'title': 'tuned OR pooled (permutation-augmented)', 'version': MAIN, 'column': 'Avg. F1'},
    {'title': 'tuned OR pooled (standard)', 'version': TUNED_OR_POOLED, 'column': 'Avg. F1'},
    {'title': 'tuned OR pooled (swap-augmented)', 'version': TUNED_OR_POOLED + '_swapaug', 'column': 'Avg. F1'},
    {'title': 'tuned pooled (permutation-augmented)', 'version': SCORE_VERSIONS['tuned'], 'column': 'Avg. F1'},
    {'title': 'official', 'version': SCORE_VERSIONS['official'], 'column': 'Avg. F1'},
    {'title': 'Male/female (permutation-augmented)', 'version': MAIN, 'column': 'Male/female'},
    {'title': 'Manual (permutation-augmented)', 'version': MAIN, 'column': 'Manual'},
    {'title': 'Manual (standard)', 'version': TUNED_OR_POOLED, 'column': 'Manual'}]


def has_score_version(summary, version):
    """
    present = has_score_version(summary, version)
    Checks whether an evaluation has the column averages of a score version. Evaluations made before a version was
    added to group_embedding.py score lack it.
    Inputs:
    summary: the contents of an evaluation's summary.json; dict
    version: the score version, a summary.json key suffix (e.g. '' for the official score, or MAIN); str
    Outputs:
    present: whether summary holds the version's column averages ('columns<version>'); bool
    """
    return f'columns{version}' in summary


def average_column_names(summary, version, test_set):
    """
    columns = average_column_names(summary, version, test_set)
    Lists the columns of an evaluation's averages of one score version on one test set, whose values
    group_embedding.column_average reads.
    Inputs:
    summary: the contents of an evaluation's summary.json, which has the version (has_score_version); dict
    version: the score version, a summary.json key suffix (e.g. '' for the official score); str
    test_set: the test set, e.g. 'test1'; str
    Outputs:
    columns: the column names, in the order the evaluation lists them (for the fly evaluations of group_embedding.py
      score: each task category, then 'Avg. F1'); list of str
    """
    return list(summary[f'columns{version}'][test_set])


def score_text(value):
    """
    text = score_text(value)
    Formats a score as text with three decimals and no leading 0, e.g. 0.548 -> '.548', for the per_task table. A
    missing score gives blank text.
    Inputs:
    value: the score; float, or None or NaN if the score is missing
    Outputs:
    text: '' if value is None or NaN; otherwise value with three decimals and its first '0.' replaced by '.'; str
    """
    return '' if value is None or np.isnan(value) else f'{value:.3f}'.replace('0.', '.', 1)


# ---------------------------------------------------------------------------------------------------------------------
# Reading a setting's parameters
# ---------------------------------------------------------------------------------------------------------------------

TEST1 = 'test1'  # Test 1, the test set (a key of group_embedding.TEST_SETS) of the search's evaluations


def read_json(path):
    """
    data = read_json(path)
    Reads a JSON file and returns its parsed contents.
    Inputs:
    path: path of the JSON file; str
    Outputs:
    data: the file's contents as parsed by json.load; a dict for the summary.json files read in this module
    """
    with open(path) as f:
        return json.load(f)


# the keys of the parameters in the summary.json of a setting fitted by group_embedding.py fit
SUMMARY_PARAMETER_KEYS = ['shared_dims', 'dims_per_animal', 'lambda', 'layer', 'bank', 'weights', 'clip_series_padding',
                          'group_weight']


def setting_parameters(setting):
    """
    parameters = setting_parameters(setting)
    Reads a setting's parameters from the SUMMARY_FILE that group_embedding.py fit wrote into its directory. Raises
    ValueError if the summary lacks one of them (SUMMARY_PARAMETER_KEYS, or a weight of group_embedding.TARGETS), as
    the summaries of earlier fit scripts and of earlier versions of group_embedding.py fit can.
    Inputs:
    setting: the setting's directory, which holds SUMMARY_FILE; str
    Outputs:
    parameters: the setting's parameters; dict with keys
      'shared': the number of dims of the group-mean component; int
      'per animal': the number of dims per animal slot; int
      'lambda': the weight of the label term in the loss; float
      'layer': the transformer layer whose hidden states were fit; int
      'bank': the input filter bank, e.g. 'win15_clipmean'; str
      'weights': the weights of the reconstruction targets, in the order of group_embedding.TARGETS: same frame (F),
        nearby frames (W), distant frames (S) and clip average (M); tuple of 4 floats
      'clip series padding': the version of the distant-frames target (clip_series): 'within_clip' or 'zero_padded'
        (group_embedding.CLIP_SERIES_PADDINGS); str
      'group weight': omega_s, the weight of the group-mean component (against the deviation component) in the
        same-frame, nearby-frames and distant-frames targets; float
    """
    # Check that the summary records every parameter, with a weight for each target
    summary = read_json(os.path.join(setting, SUMMARY_FILE))
    missing = [key for key in SUMMARY_PARAMETER_KEYS if key not in summary]
    missing += [f'weights/{target}' for target in TARGETS if target not in (summary.get('weights') or {})]
    if missing:
        raise ValueError(f"{setting}: its {SUMMARY_FILE} lacks {', '.join(missing)}, so it was not written by "
                         f"group_embedding.py fit")
    return {'shared': summary['shared_dims'], 'per animal': summary['dims_per_animal'], 'lambda': summary['lambda'],
            'layer': summary['layer'], 'bank': summary['bank'],
            'weights': tuple(summary['weights'][target] for target in TARGETS),
            'clip series padding': summary['clip_series_padding'], 'group weight': summary['group_weight']}


def weights_text(weights):
    """
    text = weights_text(weights)
    Formats reconstruction weights as the text of the tables: each weight with 3 significant digits, joined by '-',
    e.g. (0.333, 0.333, 0.334, 0) -> '0.333-0.333-0.334-0'. For four weights, the text is the 'rec' part of the
    directory names that group_embedding.setting_name makes.
    Inputs:
    weights: the weights of the reconstruction targets, e.g. (F, W, S, M); sequence of floats
    Outputs:
    text: the weights as text; str
    """
    return '-'.join(f'{weight:.3g}' for weight in weights)


# ---------------------------------------------------------------------------------------------------------------------
# Table: settings (one row per evaluation, the setting's parameters as columns)
# ---------------------------------------------------------------------------------------------------------------------

BANK_COLUMN = 'inputs'  # the input filter bank
WEIGHTS_COLUMN = 'rec F-W-S-M'  # the reconstruction weights (group_embedding.TARGET_LETTERS)
GROUP_WEIGHT_COLUMN = 'group weight'
LAYER_COLUMN = 'layer'  # optional column, right before BANK_COLUMN
TARGETS_COLUMN = 'targets'  # optional column, right after WEIGHTS_COLUMN
# the parameter columns that every settings table has, in table order (parameter_columns inserts the optional ones)
PARAMETER_COLUMNS = ['shared', 'per animal', 'lambda', BANK_COLUMN, WEIGHTS_COLUMN, GROUP_WEIGHT_COLUMN]
# the texts of the targets column (SETTINGS_HELP, targets, describes each)
WITHIN_CLIP, SERIES_ZERO_PADDED = 'within clip', 'clip series zero-padded'
SETTINGS_HELP = """One Markdown table of the evaluations per score version, the setting's parameters as columns:
    shared, per animal  dims of the group-mean component and per animal slot
    lambda          weight on the label loss
    layer           the transformer layer whose hidden states were fit. The column appears only if the evaluations'
                    layers differ
    inputs          a filter bank of the dataset config, e.g. for flies win1 (the current frame), win15,
                    win1_seqbumps150, and the same with _clipmean (the clip-mean filter added)
    rec F-W-S-M     weights on the reconstruction targets: same frame (F, frame), nearby frames (W, window; for flies
                    within +-150 frames), distant frames (S, clip_series; for flies offsets +-100 ... +-4400) and clip
                    average (M, clip_mean)
    targets         within clip: every reconstruction target's frame pairs lie inside the clip; clip series
                    zero-padded: group_embedding.py fit --clip_series_paddings zero_padded with S > 0. The column
                    appears only if both kinds are present
    group weight    omega_s, the group-mean component's weight in the same-frame, nearby-frames and distant-frames
                    targets (the deviation component's is 1 - omega_s)
EVAL_DIR: a group_embedding.py score output directory inside the directory of a setting that group_embedding.py fit
made, whose summary.json gives the parameters. MAIN is tuned OR
pooled with permutation-augmented per-animal probes ('_tuned_or_pooled_permaug'). Default: for each score version (MAIN
first, then the standard probes' versions, then the augmented ones), a Markdown table of the test set's column
averages. --compact: one table with the overall F1 of tuned OR pooled for the permutation-augmented (MAIN), standard
and swap-augmented probes, of tuned pooled (majority vote) with permutation-augmented probes and of the official score,
MAIN's Male/female and Manual, and the standard probes' Manual (blank where an evaluation lacks a score), and the alpha
grid of the tuned scores ('wide': the evaluator's grid plus relative alphas; "evaluator's": earlier evaluations). Rows
sorted by MAIN (evaluations without it last, by standard tuned OR pooled), or by the version's overall F1, descending;
versions missing from an evaluation are skipped.
"""


def parameter_texts(eval_dir):
    """
    texts = parameter_texts(eval_dir)
    Formats the parameters of the setting that an evaluation belongs to (setting_parameters, from the summary.json of
    the setting directory that holds eval_dir) as the text of the settings table's parameter columns; SETTINGS_HELP
    describes each column.
    Inputs:
    eval_dir: an evaluation directory (an output directory of group_embedding.py score) inside a setting's directory;
      str
    Outputs:
    texts: the text of each parameter column; dict, column name -> str, with keys
      'shared', 'per animal': the dims of the group-mean component and per animal slot
      'lambda': the weight of the label term in the loss, formatted with %g
      LAYER_COLUMN ('layer'): the transformer layer whose hidden states were fit
      BANK_COLUMN ('inputs'): the input filter bank
      WEIGHTS_COLUMN ('rec F-W-S-M'): the four reconstruction weights F, W, S, M, each with 3 significant digits,
        joined by '-' (weights_text)
      TARGETS_COLUMN ('targets'): 'clip series zero-padded' (SERIES_ZERO_PADDED) if the clip_series padding is
        'zero_padded' and S is positive; 'within clip' (WITHIN_CLIP) otherwise
      GROUP_WEIGHT_COLUMN ('group weight'): omega_s, formatted with %g
    """
    parameters = setting_parameters(os.path.dirname(os.path.normpath(eval_dir)))
    # A setting whose distant-frames weight S is 0 has no distant-frames term, so its clip_series padding changes
    # nothing and it counts as within clip
    _, _, series, _ = parameters['weights']  # F, W, S, M
    zero_padded = parameters['clip series padding'] == 'zero_padded' and series > 0
    return {'shared': str(parameters['shared']), 'per animal': str(parameters['per animal']),
            'lambda': f"{parameters['lambda']:g}", LAYER_COLUMN: str(parameters['layer']),
            BANK_COLUMN: parameters['bank'], WEIGHTS_COLUMN: weights_text(parameters['weights']),
            TARGETS_COLUMN: SERIES_ZERO_PADDED if zero_padded else WITHIN_CLIP,
            GROUP_WEIGHT_COLUMN: f"{parameters['group weight']:g}"}


def parameter_columns(texts):
    """
    columns = parameter_columns(texts)
    Chooses the parameter columns of a settings table: PARAMETER_COLUMNS, with up to two optional columns inserted.
    LAYER_COLUMN goes right before BANK_COLUMN ('inputs') if the rows' layers differ. TARGETS_COLUMN goes right after
    WEIGHTS_COLUMN if the rows have both kinds of targets.
    Inputs:
    texts: the parameter column texts of each row of the table, from parameter_texts; list of dicts
    Outputs:
    columns: the parameter column names, in table order; list of str
    """
    columns = list(PARAMETER_COLUMNS)
    if len({row[LAYER_COLUMN] for row in texts}) > 1:
        columns.insert(columns.index(BANK_COLUMN), LAYER_COLUMN)
    if len({row[TARGETS_COLUMN] for row in texts}) > 1:
        columns.insert(columns.index(WEIGHTS_COLUMN) + 1, TARGETS_COLUMN)
    return columns


def evaluation_rows(eval_dirs):
    """
    rows = evaluation_rows(eval_dirs)
    Reads the evaluations of a settings table, each with its setting's parameter column texts (parameter_texts). An
    evaluation directory without summary.json is reported ('missing: <path>', printed) and skipped.
    Inputs:
    eval_dirs: the evaluation directories (output directories of group_embedding.py score, each inside a setting's
      directory); list of str
    Outputs:
    rows: one per evaluation that has a summary.json, in the order of eval_dirs; list of dicts with keys
      'parameters' (its parameter column texts; dict) and 'evaluation' (its summary.json contents; dict)
    """
    # Read each evaluation's summary and its setting's parameter texts; report and skip a directory without summary.json
    rows = []
    for eval_dir in eval_dirs:
        path = os.path.join(eval_dir, SUMMARY_FILE)
        if not os.path.exists(path):
            print(f"missing: {path}")
            continue
        rows.append({'parameters': parameter_texts(eval_dir), 'evaluation': read_json(path)})
    return rows


def compact_settings_table(eval_dirs, test_set):
    """
    compact_settings_table(eval_dirs, test_set)
    Prints the settings subcommand's --compact table as Markdown (SETTINGS_HELP describes it): one row per evaluation
    that has the tuned OR pooled score with the standard (not augmented) per-animal probes (TUNED_OR_POOLED), with its
    setting's parameters (parameter_columns) and its main scores as columns. The other evaluations are left out, and
    an evaluation directory without summary.json is reported and skipped (evaluation_rows). The score columns are those
    of COMPACT_SCORES (blank where an evaluation lacks the score version), then the grid of alphas that the tuned
    scores choose from ('wide' if the summary records 'relative_alphas', "evaluator's" if it does not). The
    evaluations that have MAIN come first, sorted by MAIN's Avg. F1, then the others, sorted by TUNED_OR_POOLED's
    Avg. F1, each descending.
    Inputs:
    eval_dirs: the evaluation directories (output directories of group_embedding.py score, each inside a setting's
      directory); list of str
    test_set: the test set whose averages are printed, e.g. 'test1' or 'test2'; str
    """
    # Keep the evaluations that have TUNED_OR_POOLED, since rank sorts the evaluations without MAIN by it
    rows = [row for row in evaluation_rows(eval_dirs) if has_score_version(row['evaluation'], TUNED_OR_POOLED)]

    def rank(row):
        """Computes a row's sort key, (has MAIN, Avg. F1 on test_set of MAIN, or of TUNED_OR_POOLED without MAIN), so
        that a descending sort puts the evaluations with MAIN first, by MAIN's Avg. F1, then the others."""
        has_main = has_score_version(row['evaluation'], MAIN)
        return has_main, column_average(row['evaluation'], MAIN if has_main else TUNED_OR_POOLED, test_set)

    # Print the header (the parameter columns that the kept rows need, a column per COMPACT_SCORES entry, and the alpha
    # grid) and the Markdown separator row
    parameter_names = parameter_columns([row['parameters'] for row in rows])
    header = parameter_names + [score['title'] for score in COMPACT_SCORES] + ['tuned alpha grid']
    print('| ' + ' | '.join(header) + ' |')
    print('|' + '---|' * len(header))
    # Print one row per evaluation, best first: its parameter texts, each COMPACT_SCORES score (blank where the
    # evaluation lacks the score version) and the alpha grid of its tuned scores, which is 'wide' if the summary
    # records 'relative_alphas' and the evaluator's grid if it does not
    for row in sorted(rows, key=rank, reverse=True):
        evaluation = row['evaluation']
        values = [row['parameters'][c] for c in parameter_names] + [
            f"{column_average(evaluation, score['version'], test_set, score['column']):.3f}"
            if has_score_version(evaluation, score['version']) else '' for score in COMPACT_SCORES] + [
            'wide' if 'relative_alphas' in evaluation else "evaluator's"]
        print('| ' + ' | '.join(values) + ' |')


def settings_tables(eval_dirs, test_set, versions):
    """
    settings_tables(eval_dirs, test_set, versions)
    Prints the settings subcommand's tables as Markdown (SETTINGS_HELP describes them): one table per score version
    in versions that some evaluation has, titled by VERSION_TITLES (or by the version itself if it has no title) and
    test_set. A table has one row per evaluation that has the version, sorted by Avg. F1, descending; its columns are
    the setting's parameters (parameter_columns, chosen from the table's rows) and the version's column averages on
    test_set, as listed by the first evaluation that has the version (average_column_names). An evaluation directory
    without summary.json is reported and skipped (evaluation_rows).
    Inputs:
    eval_dirs: the evaluation directories (output directories of group_embedding.py score, each inside a setting's
      directory); list of str
    test_set: the test set whose averages are printed, e.g. 'test1' or 'test2'; str
    versions: the score versions to print, each a summary.json key suffix (e.g. MAIN, or '' for the official score);
      list of str
    """
    # Read every evaluation once; each version's table uses those that have the version
    rows = evaluation_rows(eval_dirs)
    for version in versions:
        # The table's rows: the evaluations that have this version. A version that no evaluation has gets no table.
        table = [row for row in rows if has_score_version(row['evaluation'], version)]
        if not table:
            continue
        # The table's columns: the parameter columns that its rows need, then the version's column averages, as the
        # first row's evaluation lists them
        score_columns = average_column_names(table[0]['evaluation'], version, test_set)
        parameter_names = parameter_columns([row['parameters'] for row in table])
        # Print the title, the header and the Markdown separator row
        print(f"\n{VERSION_TITLES.get(version, version)} ({test_set})")
        print('| ' + ' | '.join(parameter_names + score_columns) + ' |')
        print('|' + '---|' * (len(parameter_names) + len(score_columns)))
        # Print one row per evaluation, by Avg. F1, best first: its parameter texts, then its column averages
        for row in sorted(table, key=lambda row: -column_average(row['evaluation'], version, test_set)):
            print('| ' + ' | '.join([row['parameters'][c] for c in parameter_names]
                                    + [f"{column_average(row['evaluation'], version, test_set, c):.3f}"
                                       for c in score_columns]) + ' |')


# ---------------------------------------------------------------------------------------------------------------------
# Table: per_task (every task's score for a few settings)
# ---------------------------------------------------------------------------------------------------------------------

PER_TASK_HELP = """Every task's score for a few settings, one Markdown table per score version, with the tasks of the
dataset's category columns as rows (grouped by category, e.g. for flies Fly type, Stim. control, ...; all 50 fly
tasks) and the settings as columns. The categories come from the dataset config that --config RUN_FILE names.
EVAL_DIR: a group_embedding.py score output directory inside the directory of a setting that group_embedding.py fit
made; the setting's parameters name its column. Versions are summary.json key suffixes ('' is the official score,
'_tuned_or_pooled_permaug' is MAIN, tuned OR pooled with permutation-augmented per-animal probes). Each table ends
with 'Avg. F1', the mean over the classification tasks (the evaluation's own column average), which leaves out the
dataset's excluded_from_averages tasks (their rows are marked). Settings keep the order given on the command line.
"""


def setting_title(eval_dir):
    """
    title = setting_title(eval_dir)
    Makes a per_task table's column title that names the setting's parameters (as the settings table's texts,
    parameter_texts): the input filter bank, the group-mean dims + the dims per animal, lambda, the reconstruction
    weights F-W-S-M and the group weight, e.g. 'win15_clipmean, 136 + 12, lambda 0.25, rec 0.333-0.333-0.334-0, group
    weight 0.5'.
    Inputs:
    eval_dir: an evaluation directory inside a setting's directory; str
    Outputs:
    title: the column title; str
    """
    texts = parameter_texts(eval_dir)
    return (f"{texts[BANK_COLUMN]}, {texts['shared']} + {texts['per animal']}, lambda {texts['lambda']}, "
            f"rec {texts[WEIGHTS_COLUMN]}, group weight {texts[GROUP_WEIGHT_COLUMN]}")


def per_task_table(eval_dirs, versions, test_set, dataset):
    """
    per_task_table(eval_dirs, versions, test_set, dataset)
    Prints, for each score version, a Markdown table of every task's score (PER_TASK_HELP describes it), titled by
    VERSION_TITLES. A table has one row per task of the dataset's category columns, grouped by category in the
    dataset's order, and one column per evaluation, titled by its setting's parameters (setting_title), in the given
    order. Tasks in the dataset's excluded_from_averages are marked '(not in Avg. F1)'. A score is blank where an
    evaluation lacks the task. The last row is each evaluation's Avg. F1 (column_average).
    Inputs:
    eval_dirs: the evaluation directories (output directories of group_embedding.py score, each inside a setting's
      directory), one table column each; list of str
    versions: the score versions to print, each a summary.json key suffix that names how the evaluator's probes were
      trained and their predictions combined (e.g. '' for the official score), a key of VERSION_TITLES and present in
      every evaluation; list of str
    test_set: the test set whose scores are printed, e.g. 'test1' or 'test2'; str
    dataset: the dataset record of the evaluations' dataset (group_embedding.load_run_config), whose
      'category_columns' (category -> its tasks, in the evaluator's order) and 'excluded_from_averages' (the tasks
      not in 'Avg. F1') this table uses; dict
    """
    categories = dataset['category_columns']  # category -> its tasks, in the evaluator's order
    excluded = dataset['excluded_from_averages']  # tasks not in 'Avg. F1'
    # Read each evaluation's summary and make its column title once, for the tables of every version
    summaries = [read_json(os.path.join(d, SUMMARY_FILE)) for d in eval_dirs]
    titles = [setting_title(d) for d in eval_dirs]
    for version in versions:
        # Print the title, the header (category, task, one column per evaluation) and the Markdown separator row
        print(f'\n{VERSION_TITLES[version]} ({test_set}), every task\n')
        print('| category | task | ' + ' | '.join(titles) + ' |')
        print('|' + '---|' * (len(titles) + 2))
        # Print one row per task, in the evaluator's order. An evaluation that has no score for the task on test_set
        # gets None, printed as a blank cell.
        for category, tasks in categories.items():
            for task in tasks:
                values = [s[f'per_task{version}'].get(task, {}).get(test_set) for s in summaries]
                name = f'{task} (not in Avg. F1)' if task in excluded else task
                print(f'| {category} | {name} | ' + ' | '.join(score_text(v) for v in values) + ' |')
        # Print the last row: each evaluation's Avg. F1 as the evaluation computed it, without the excluded tasks
        averages = [column_average(s, version, test_set) for s in summaries]
        print('| | Avg. F1 | ' + ' | '.join(score_text(v) for v in averages) + ' |')


# ---------------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------------

def add_subcommand(commands, name, help_text, description):
    """
    parser = add_subcommand(commands, name, help_text, description)
    Adds a subcommand's parser to the command line, with a description that the subcommand's -h shows with its line
    breaks kept.
    Inputs:
    commands: the command line's subcommands; the action that ArgumentParser.add_subparsers returns
    name: the subcommand's name; str
    help_text: the one-line summary that the main parser's -h lists; str
    description: the subcommand's description (one of the *_HELP texts); str
    Outputs:
    parser: the subcommand's parser; argparse.ArgumentParser
    """
    return commands.add_parser(name, help=help_text, description=description,
                               formatter_class=argparse.RawDescriptionHelpFormatter)


def main():
    """
    main()
    Runs the command line: parses the subcommand and its arguments from the command line (sys.argv) and runs the
    subcommand. The subcommands are listed in the module docstring; each one's -h describes it.
    """
    # The main parser, whose -h shows the module docstring with its line breaks kept
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)

    # Define each subcommand and its arguments; each subcommand's *_HELP text describes it
    subparser = add_subcommand(commands, 'settings', 'table: evaluations with their parameters as columns',
                               SETTINGS_HELP)
    subparser.add_argument('eval_dirs', nargs='+')
    subparser.add_argument('--test_set', default=TEST1)
    subparser.add_argument('--versions', nargs='+', default=DEFAULT_VERSIONS)
    subparser.add_argument('--compact', action='store_true')

    subparser = add_subcommand(commands, 'per_task', "table: every task's score for a few settings", PER_TASK_HELP)
    subparser.add_argument('eval_dirs', nargs='+')
    subparser.add_argument('--config', required=True, metavar='RUN_FILE',
                           help="a run config, whose dataset config gives the task categories")
    subparser.add_argument('--versions', nargs='+', default=[SCORE_VERSIONS['official'], MAIN])
    subparser.add_argument('--test_set', default=TEST1)

    # Run the chosen subcommand; settings with --compact prints the one compact table instead of a table per version.
    # per_task reads the dataset record from the run config that --config names
    args = parser.parse_args()
    if args.command == 'settings' and args.compact:
        compact_settings_table(args.eval_dirs, args.test_set)
    elif args.command == 'settings':
        settings_tables(args.eval_dirs, args.test_set, args.versions)
    else:
        _, dataset = load_run_config(args.config)
        per_task_table(args.eval_dirs, args.versions, args.test_set, dataset)


if __name__ == '__main__':
    main()
