"""Coordinate-descent search over the settings of group_embedding.py fit.

From the repository's root:
    python -m evaluation.scripts.mabe22.coordinate_search --config SEARCH_FILE [--runner lsf|local]
        [--watch MINUTES] [--max_fits N] [--dry_run]
e.g. SEARCH_FILE = evaluation/scripts/mabe22/configs/search_fly_small_all_epoch500.json.
--watch: repeat every MINUTES until the search is done. --max_fits: a cap on the fit jobs the search may start in all
(counted over every run, failed attempts included; the Test 2 evaluation does not count; default: the search config's
max_fits): once reached, no fit is started, the log says so, and --watch stops when no search job is left running;
raise it and rerun to continue. --dry_run: print what would be started or linked; nothing is written, and the lock is
not taken.

Config files (read_search_config). The search config (SEARCH_FILE) holds what to search and how to run its jobs:
'values' (each parameter's values), 'starts' (each descent's starting setting), 'margin', 'max_cycles',
'max_attempts', 'max_fits', 'job_time_limits_minutes', 'search_dir', 'reusable_stats' and 'runners'. It names a run
config ('run'), which names the model's hidden states and results directory ('results_dir'), the fit options every fit
uses, and a dataset config, which describes the dataset (group_embedding.load_run_config). The search's directories are
relative to the run config's results_dir. Every job gets the run config (group_embedding.py --config), and its
setting's values on the command line, which override the run config's.

Search space (the search config's 'values'): every option of the fitting code: the transformer layer, the input filter
bank, the four reconstruction weights, the dims per animal, lambda, the group weight (swept only where it can change
the fit: lambda > 0 or M > 0), and the two target timescales, window half and clip series step. The reconstruction
weights are those of the four reconstruction targets, named by their letters (group_embedding.TARGET_LETTERS): same
frame (F, target 'frame'), nearby frames (W, 'window': within +-window half frames; for flies +-150), distant frames
(S, 'clip_series': at the multiples of the clip series step; for flies +-100 ... +-4400) and clip average (M,
'clip_mean'). Each is swept on its own as a relative weight, and the fit uses F / (F + W + S + M) and likewise, so the
weights sum to 1. A parameter with one value is fixed: it is not swept, and the log states it once. The two
timescales must have one value each (SINGLE_VALUE_PARAMETERS), as neither the statistics files' names nor the setting
directory names include them.

Score: each fit is scored once on Test 1 with the official evaluator (the challenge's seeds 42-44; Avg. F1 over the
dataset's tasks, leaving out its excluded_from_averages tasks: for flies 49 tasks, leaving out male71G01_femaleBDP).

Search: several independent descents (the config's 'starts'), run side by side. In a cycle, a descent varies every
parameter, one at a time, from its current setting: all these fits are independent and are started at once. Every
parameter whose best value beats the current one by more than the config's margin moves. If several move, one more
setting is fit, with all of them changed at once (the combined setting), and the descent takes it only if it beats the
best single move; otherwise it takes the best single move. So each cycle takes the better of a Jacobi-style step
(every improving parameter at once) and a greedy step (the best single parameter). A descent stops when a cycle moves
nothing (or after the config's max_cycles). When every descent has stopped, the best end point on Test 1 is scored
once on Test 2.

Where fits run is left to a job runner (evaluation/utils/job_runners.py: LSF, or local processes), set up from the
search config's 'runners'. Each run of this script replays every descent from the scores saved on disk, starts the
fits that are due (a fit two descents need is fit once), writes <search_dir>/search_log.md and, unless --watch, exits.
Statistics for a (layer, input bank) are computed by the first fit that needs them; the other fits of that pair start
on a later run, once the statistics exist. Statistics listed in the config's 'reusable_stats' are linked, not
recomputed, when group_embedding.py fit would accept them (group_embedding.saved_stats_problem).

The search's other files in <search_dir>: attempts.json, the number of jobs started for each fit and for the Test 2
evaluation, over every run (a fit or Test 2 evaluation whose job has been started max_attempts times, none running and
no score, has failed and is not started again); search_rules.json, the search's rules (the config's RULE_KEYS:
values, starts, margin, max_cycles, max_attempts), written by the first run that is not a dry run: a later run whose
rules differ stops; search.lock, held during each run that is not a dry run, so that two runs (for example a --watch
loop and a run started by hand) never start jobs at the same time.
"""
import argparse
import contextlib
import json
import os
import re
import socket
import sys
import time

import numpy as np

# This repository's root, which is on the path when the script is run by its file name, and the directory the search's
# jobs run in unless a runner's settings give another code_dir
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO_ROOT)
# the fitting code: the config files, the settings' directory names, the targets, the banks, the scores
from evaluation.scripts.mabe22 import group_embedding as ge  # noqa: E402
from evaluation.utils.job_runners import (SubmissionError, make_runner, process_exists,  # noqa: E402
                                          process_start_time)

# the keys of a search config (read_search_config): the required ones, and the optional ones (description: free text;
# reusable_stats: statistics computed earlier, Search.link_stats)
SEARCH_CONFIG_KEYS = ['run', 'search_dir', 'values', 'starts', 'margin', 'max_cycles', 'max_attempts', 'max_fits',
                      'job_time_limits_minutes', 'runners']
OPTIONAL_SEARCH_CONFIG_KEYS = ['description', 'reusable_stats']
# the keys of the search config that are the search's rules, saved in RULES_FILE by its first run; a run whose rules
# differ from the saved ones stops (check_search_rules)
RULE_KEYS = ['values', 'starts', 'margin', 'max_cycles', 'max_attempts']
# the kinds of search job and their keys in the config's job_time_limits_minutes: a fit that computes its (layer,
# bank) statistics, a fit that reads them, the Test 2 evaluation
JOB_TIME_LIMIT_KEYS = ['fit computing statistics', 'fit', 'test2']
# the runner settings that are directories, relative to the run config's results_dir (read_search_config)
RUNNER_DIRECTORY_KEYS = ['log_dir', 'state_dir']
# how each parameter of a setting is written: 'fit_option', the option of group_embedding.py fit that takes its value
# (the reconstruction weights, named by their targets' letters F, W, S, M (group_embedding.TARGET_LETTERS), share
# --weightings, which takes them joined by ',' in the order of group_embedding.TARGETS); 'description', its text in
# the search log (describe), with {} for the value. Parameters that share a fit option are written together in the log.
# The search config's 'values' must have these parameters, in this order (check_search_values).
PARAMETER_FORMATS = {
    'layer': {'fit_option': '--layer', 'description': 'layer {}'},
    'bank': {'fit_option': '--banks', 'description': '{}'},
    **{letter: {'fit_option': '--weightings', 'description': letter + ' {}'}
       for letter in ge.TARGET_LETTERS.values()},
    'per animal': {'fit_option': '--dims_per_animal', 'description': '{} per animal'},
    'lambda': {'fit_option': '--lambdas', 'description': 'lambda {}'},
    'group weight': {'fit_option': '--group_weights', 'description': 'group weight {}'},
    'window half': {'fit_option': '--window_half', 'description': 'window half {}'},
    'clip series step': {'fit_option': '--clip_series_step', 'description': 'clip series step {}'},
}
# the parameters that may have only one value: neither the statistics files' names nor the setting directory names
# include them, so fits with different values would share a layer directory's statistics and setting directories
# (check_search_values)
SINGLE_VALUE_PARAMETERS = ['window half', 'clip series step']
# the parameters each fit option takes, in the order of PARAMETER_FORMATS; {fit option: list of parameters}
FIT_OPTION_PARAMETERS = {
    option: [parameter for parameter, written in PARAMETER_FORMATS.items() if written['fit_option'] == option]
    for option in dict.fromkeys(written['fit_option'] for written in PARAMETER_FORMATS.values())}
# the module of the script every search job runs (subcommands fit and score), started by the runner's launcher
# (python -m) from the repository's root
EMBEDDING_MODULE = 'evaluation.scripts.mabe22.group_embedding'
# the test set each kind of search job scores a setting on: the fit job evaluates its fit on Test 1, the test2 job
# evaluates the winner's fit on Test 2
JOB_TEST_SETS = {'fit': 'test1', 'test2': 'test2'}
JOB_PREFIX = 'cs_'  # every search job's name starts with this, which tells the search's jobs apart from the user's
# a search job's name (Search.job_name): cs_<kind>_l<layer>_<setting directory name>, with the directory name as
# group_embedding.setting_name writes it (parse_job_name reads it with group_embedding.parse_setting_name)
JOB_NAME_PATTERN = re.compile(rf"{JOB_PREFIX}(?P<kind>{'|'.join(JOB_TEST_SETS)})_l(?P<layer>\d+)_(?P<setting_name>.+)")
STATS_EXTENSIONS = ['.npz', '.json']  # the files of a (layer, bank)'s statistics: stats_<bank>.npz and .json
# the search's files in search_dir
ATTEMPTS_FILE = 'attempts.json'
LOG_FILE = 'search_log.md'
RULES_FILE = 'search_rules.json'
LOCK_FILE = 'search.lock'


def read_search_config(path):
    """
    config = read_search_config(path)
    Reads a search config (module docstring) and the run config it names (group_embedding.load_run_config, with the
    run config's dataset config), resolves the search's directories, and checks the search's values and starts
    (check_search_values). Raises SystemExit, naming the file and the problem, if the search config lacks a key of
    SEARCH_CONFIG_KEYS, has a key in neither SEARCH_CONFIG_KEYS nor OPTIONAL_SEARCH_CONFIG_KEYS, lacks a time limit of
    JOB_TIME_LIMIT_KEYS, names a run config without a results_dir, or has values or starts with a problem.
    Inputs:
    path: the search config's path; str
    Outputs:
    config: the search config's contents, with
      'run_file': the run config's absolute path (the file's 'run' is relative to the search config's directory); str
      'dataset': the dataset record of the run config's dataset config (group_embedding.load_dataset); dict
      'search_dir', each directory of 'reusable_stats' ({} if the file has none) and each runner's
        RUNNER_DIRECTORY_KEYS: absolute paths, a relative path in the file being relative to the run config's
        results_dir; str
      each runner's 'code_dir': REPO_ROOT, unless the runner's settings give one; str
      every other key as in the file; dict
    """
    with open(path) as f:
        config = json.load(f)
    # Check the keys: every required key is there, every key is one the search knows, every kind of job has a limit
    missing = [key for key in SEARCH_CONFIG_KEYS if key not in config]
    known = SEARCH_CONFIG_KEYS + OPTIONAL_SEARCH_CONFIG_KEYS
    unknown = [key for key in config if key not in known]
    if missing or unknown:
        problems = ([f"missing keys {', '.join(missing)}"] if missing else []) + (
            [f"unknown keys {', '.join(unknown)} (known: {', '.join(known)})"] if unknown else [])
        raise SystemExit(f"{path}: {'; '.join(problems)}")
    missing_limits = [key for key in JOB_TIME_LIMIT_KEYS if key not in config['job_time_limits_minutes']]
    if missing_limits:
        raise SystemExit(f"{path}: job_time_limits_minutes lacks {', '.join(missing_limits)}")
    # Read the run config, whose path is relative to the search config's directory, and its dataset config
    config['run_file'] = os.path.abspath(os.path.join(os.path.dirname(path), config['run']))
    run_values, config['dataset'] = ge.load_run_config(config['run_file'])
    if not run_values.get('results_dir'):
        raise SystemExit(f"{config['run_file']}: the run config has no results_dir, which the search's directories in "
                         f'{path} are relative to')
    results_dir = run_values['results_dir']
    # Make the search's directories absolute: a relative one is relative to the run config's results_dir (os.path.join
    # keeps an absolute one as it is). Every runner runs its jobs in REPO_ROOT unless its settings give a code_dir
    config['search_dir'] = os.path.join(results_dir, config['search_dir'])
    config['reusable_stats'] = {layer: os.path.join(results_dir, directory)
                                for layer, directory in config.get('reusable_stats', {}).items()}
    for runner_settings in config['runners'].values():
        for key in RUNNER_DIRECTORY_KEYS:
            if key in runner_settings:
                runner_settings[key] = os.path.join(results_dir, runner_settings[key])
        runner_settings.setdefault('code_dir', REPO_ROOT)
    check_search_values(config, path)
    return config


def check_search_values(config, path):
    """
    check_search_values(config, path)
    Checks the search config's values and starts, and raises SystemExit naming the file and the problem if one of
    these does not hold:
    - 'values' has the parameters of PARAMETER_FORMATS, in that order, each with at least one value and no value
      twice (a sweep's scores are keyed by value);
    - each parameter of SINGLE_VALUE_PARAMETERS has exactly one value;
    - every bank value is a bank name that group_embedding.parse_bank_name reads;
    - every 'per animal' value leaves the group-mean component at least one dim (group_embedding.n_shared_dims);
    - every start in 'starts' has one value for each parameter, and each of its values is among that parameter's
      values, so that a descent's first cycle includes its start.
    Inputs:
    config: the search config, with its 'values', 'starts' and 'dataset' (read_search_config); dict
    path: the search config's path, for the messages; str
    """
    values, dataset = config['values'], config['dataset']
    # Check the parameters and their lists of values
    if list(values) != list(PARAMETER_FORMATS):
        raise SystemExit(f"{path}: values must have the parameters {', '.join(PARAMETER_FORMATS)}, in this order; it "
                         f"has {', '.join(values)}")
    for parameter, parameter_values in values.items():
        if not parameter_values or len(set(parameter_values)) != len(parameter_values):
            raise SystemExit(f'{path}: the values of {parameter} must be a nonempty list without repeats: '
                             f'{parameter_values}')
    multiple = [parameter for parameter in SINGLE_VALUE_PARAMETERS if len(values[parameter]) != 1]
    if multiple:
        raise SystemExit(f"{path}: {', '.join(multiple)} must have exactly one value: neither the statistics files' "
                         'names nor the setting directory names include them, so fits with different values would '
                         'share them')
    # Check the bank names, and the per-animal dims against the dataset's embedding size
    for bank in values['bank']:
        try:
            ge.parse_bank_name(bank)
        except ValueError as error:
            raise SystemExit(f'{path}: bank {bank}: {error}')
    too_large = [m for m in values['per animal'] if ge.n_shared_dims(m, dataset) < 1]
    if too_large:
        raise SystemExit(f'{path}: per animal values {too_large} leave the group-mean component no dims '
                         f"(embedding_dims {dataset['embedding_dims']})")
    # Check that every start takes a value of each parameter from its values
    for name, start in config['starts'].items():
        if set(start) != set(PARAMETER_FORMATS):
            raise SystemExit(f"{path}: start {name} must have one value for each of {', '.join(PARAMETER_FORMATS)}")
        off_values = [parameter for parameter in PARAMETER_FORMATS if start[parameter] not in values[parameter]]
        if off_values:
            raise SystemExit(f"{path}: start {name}'s values of {', '.join(off_values)} are not among their values")


class Search:
    """The search's files and its runner: which fits and evaluations exist, which are running, which have failed;
    starts the fit jobs and the Test 2 evaluation job."""

    def __init__(self, config, runner, max_fits):
        """
        search = Search(config, runner, max_fits)
        Sets up one run's view of the search: asks the runner which jobs are queued or running (runner.active(), which
        raises RuntimeError if it cannot tell), and reads how many jobs have been started so far for each fit and
        Test 2 evaluation from <search_dir>/attempts.json (none, if that file does not exist). Writes nothing.
        Inputs:
        config: the search's configuration (read_search_config); dict. Search uses the keys
          'search_dir': the directory of the search's results; str
          'run_file': the run config's path, which every job gets as group_embedding.py --config; str
          'dataset': the dataset record (group_embedding.load_dataset), which names the settings' directories; dict
          'values', 'max_attempts', 'margin', 'max_cycles', 'job_time_limits_minutes': the search's values and limits
            (module docstring)
          'reusable_stats' (optional): directories of statistics computed earlier, which are linked instead of
            recomputed (Search.link_stats); dict {layer as str: directory holding stats_<bank>.npz and
            stats_<bank>.json}
        runner: the job runner that starts the search's jobs and lists the running ones (job_runners.make_runner);
          LSFRunner or LocalRunner. Its dry_run attribute (bool) is set; if True, jobs are printed instead of started,
          and the search writes no file.
        max_fits: the cap on the fit jobs the search may start, counted over every run of the search (attempts.json);
          int
        Outputs:
        search: the Search, with attributes
          config, runner, max_fits: the inputs
          cap_reached: whether a fit was due in this run but the cap on fits started was reached; bool, False at first
          search_dir: the directory of the search's results, config['search_dir']; str
          active_job_names: the names of all of the user's jobs that are queued or running (not only the search's),
            from runner.active(), to which the jobs started in this run are added; set of str
          attempts_path: the path of <search_dir>/attempts.json; str
          attempts: the number of jobs started so far for each fit and each Test 2 evaluation (Search.attempts_key);
            dict {setting directory path, or the path of a setting's Test 2 evaluation directory (str): number of jobs
            (int)}
          started_job_names: the names of the jobs started in this run, in order (in a dry run, of the jobs that would
            have been started); list of str
          submission_errors: the jobs of this run that the runner could not submit; dict {job name (str): the error
            message (str)}
        """
        self.config, self.runner, self.max_fits = config, runner, max_fits
        self.cap_reached = False  # set when a fit was due but the cap on fits started was reached
        self.search_dir = config['search_dir']
        # Ask the runner which jobs are queued or running, so that this run does not start a search job twice
        self.active_job_names = runner.active()
        # Read the number of jobs started for each fit and Test 2 evaluation over the earlier runs; none if
        # attempts.json does not exist yet
        self.attempts_path = os.path.join(self.search_dir, ATTEMPTS_FILE)
        self.attempts = {}
        if os.path.exists(self.attempts_path):
            with open(self.attempts_path) as f:
                self.attempts = json.load(f)
        # Keep the jobs started in this run, and the jobs the runner could not submit; Search.start fills both in
        self.started_job_names = []
        self.submission_errors = {}

    def layer_dir(self, layer):
        """
        layer_dir = search.layer_dir(layer)
        Returns the path of the search's directory for one transformer layer, <search_dir>/layerNN, with NN the layer
        written with two digits. Each layer's fits go into their own directory because setting directory names
        (group_embedding.setting_name) do not include the layer.
        Inputs:
        layer: the transformer layer whose hidden states are embedded; int
        Outputs:
        layer_dir: the path of the layer's directory; str
        """
        return os.path.join(self.search_dir, f'layer{layer:02d}')

    def setting_dir(self, setting):
        """
        directory = search.setting_dir(setting)
        Returns the path of a setting's directory, <search_dir>/layerNN/<setting name>, the directory that
        group_embedding.py fit writes the setting's fit into. The setting name is
        group_embedding.setting_name(setting['per animal'], setting['lambda'], setting['bank'], weights, dataset,
        group_weight=setting['group weight']), with weights the reconstruction weights F, W, S, M divided by their sum,
        keyed by their targets (group_embedding.TARGET_LETTERS), and dataset the config's dataset record.
        Inputs:
        setting: one point of the search space, with one value for each parameter of the config's values; dict with
          keys
          'layer': the transformer layer whose hidden states are embedded; int
          'bank': the name of the input filter bank, a name that group_embedding.parse_bank_name reads; str
          'F', 'W', 'S', 'M': the relative weights of the four reconstruction targets: F of the same frame (target
            'frame', the state at the same frame), W of nearby frames ('window', the states within 'window half'
            frames), S of distant frames ('clip_series', the states at the multiples of 'clip series step' frames
            within the clip), M of the clip average ('clip_mean', the clip's mean of the group-mean series); numbers,
            not all 0
          'per animal': the number of embedding dims of each animal's block (the deviation component's dims); int
          'lambda': the weight of the supervised (label) term in the loss; number
          'group weight': omega_s, the group-mean component's weight in the same-frame, nearby-frames and
            distant-frames targets; number
          'window half': how far the nearby-frames target reaches, in frames (150 for the fly search); int
          'clip series step': the spacing of the distant-frames target's offsets, in frames (100 for the fly
            search); int
        Outputs:
        directory: the path of the setting's directory; str
        """
        # Normalize the relative weights F, W, S, M to sum 1, as group_embedding.py fit normalizes --weightings, and
        # key them by their targets, so that the name is the one fit gives the setting's directory
        values = np.array([setting[ge.TARGET_LETTERS[target]] for target in ge.TARGETS], dtype=float)  # (4,)
        weights = dict(zip(ge.TARGETS, values / values.sum()))
        name = ge.setting_name(setting['per animal'], setting['lambda'], setting['bank'], weights,
                               self.config['dataset'], group_weight=setting['group weight'])
        return os.path.join(self.layer_dir(setting['layer']), name)

    def score(self, setting, test_set='test1'):
        """
        score = search.score(setting, test_set='test1')
        Reads the official score (Avg. F1) of a setting's evaluation on a test set from <setting directory>/<evaluation
        directory>/summary.json, with the evaluation directory named by group_embedding.evaluation_dir_name([test_set])
        (for example eval_test1), and the score read by group_embedding.column_average with the official score
        version (group_embedding.SCORE_VERSIONS['official']). The default reads the Test 1 evaluation that
        group_embedding.py fit writes when the fit finishes.
        Inputs:
        setting: the setting whose score is read (see Search.setting_dir); dict
        test_set: the test set whose score is read, a key of group_embedding.TEST_SETS; str, default 'test1'
        Outputs:
        score: the setting's official Avg. F1 on test_set; float. None if that summary.json does not exist (the fit or
          the evaluation has not started, has not finished, or has failed) or is not complete JSON (it is being
          written).
        """
        path = os.path.join(self.setting_dir(setting), ge.evaluation_dir_name([test_set]), ge.SUMMARY_FILE)
        # Give no score for a summary.json that does not exist (the fit or the evaluation has not finished, or has
        # failed) or is not complete JSON (it is being written)
        try:
            with open(path) as f:
                summary = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        return ge.column_average(summary, ge.SCORE_VERSIONS['official'], test_set)

    def job_name(self, setting, kind='fit'):
        """
        name = search.job_name(setting, kind='fit')
        Returns the job name of a setting's fit job or Test 2 evaluation job: cs_<kind>_l<layer>_<name of the
        setting's directory>, with the layer not zero-padded (JOB_NAME_PATTERN; parse_job_name reads such a name). The
        prefix 'cs_' (JOB_PREFIX) tells the search's jobs apart from the user's other jobs.
        Inputs:
        setting: the setting the job is for (see Search.setting_dir); dict
        kind: which job, a key of JOB_TEST_SETS: 'fit' (default) for the fit job, which also evaluates the fit on
          Test 1; 'test2' for the Test 2 evaluation job; str
        Outputs:
        name: the job name; str
        """
        return f"{JOB_PREFIX}{kind}_l{setting['layer']}_{os.path.basename(self.setting_dir(setting))}"

    def attempts_key(self, setting, kind='fit'):
        """
        key = search.attempts_key(setting, kind='fit')
        Returns the key under which search.attempts (and attempts.json) counts the jobs started for a setting's fit or
        for its Test 2 evaluation: the directory the job writes into. That is the setting's directory for a fit, and
        <setting directory>/eval_test2 (group_embedding.evaluation_dir_name) for the Test 2 evaluation, which
        Search.fits_started tells apart by that name.
        Inputs:
        setting: the setting the job is for (see Search.setting_dir); dict
        kind: which job, a key of JOB_TEST_SETS: 'fit' (default) or 'test2'; str
        Outputs:
        key: the path that counts the job's attempts; str
        """
        if kind == 'fit':
            return self.setting_dir(setting)
        return os.path.join(self.setting_dir(setting), ge.evaluation_dir_name([JOB_TEST_SETS[kind]]))

    def fits_started(self):
        """
        n_fits = search.fits_started()
        Counts the fit jobs the search has started over every run, failed attempts included, from search.attempts; the
        Test 2 evaluation's attempts are left out. In a dry run, the fit jobs this run would have started are not
        included.
        Outputs:
        n_fits: the number of fit jobs started; int
        """
        test2_dir = ge.evaluation_dir_name([JOB_TEST_SETS['test2']])
        return sum(count for key, count in self.attempts.items() if os.path.basename(key) != test2_dir)

    def failed(self, setting, kind='fit'):
        """
        is_failed = search.failed(setting, kind='fit')
        Checks whether a setting's fit, or its Test 2 evaluation, has failed, that is, it has used up its attempts
        without a result and is not running, so that it is not started again. Three conditions must all hold: its
        job (Search.job_name) is not in search.active_job_names, it has no score on the job's test set
        (JOB_TEST_SETS: Test 1 for the fit, Test 2 for the Test 2 evaluation; Search.score), and at least the config's
        max_attempts jobs have been started for it (search.attempts, Search.attempts_key).
        Inputs:
        setting: the setting to check (see Search.setting_dir); dict
        kind: which job, a key of JOB_TEST_SETS: 'fit' (default) or 'test2'; str
        Outputs:
        is_failed: True if all three conditions hold; bool
        """
        return (self.job_name(setting, kind) not in self.active_job_names
                and self.score(setting, JOB_TEST_SETS[kind]) is None
                and self.attempts.get(self.attempts_key(setting, kind), 0) >= self.config['max_attempts'])

    def pending(self, setting):
        """
        is_pending = search.pending(setting)
        Checks whether a setting's fit is pending, that is, it has no Test 1 score yet (Search.score) and has not
        failed (Search.failed). The fit job of a pending fit is queued or running, or is still to be started (for the
        first time, or again after a failed attempt).
        Inputs:
        setting: the setting to check (see Search.setting_dir); dict
        Outputs:
        is_pending: True if the fit is pending; bool
        """
        return self.score(setting) is None and not self.failed(setting)

    def due(self, setting):
        """
        is_due = search.due(setting)
        Checks whether a setting's fit job is due to be started in this run: the fit is pending (Search.pending) and
        its fit job is not in search.active_job_names (not queued or running, and not started earlier in this run).
        Inputs:
        setting: the setting to check (see Search.setting_dir); dict
        Outputs:
        is_due: True if the fit job is due; bool
        """
        return self.pending(setting) and self.job_name(setting) not in self.active_job_names

    def start(self, setting, kind, arguments, minutes):
        """
        search.start(setting, kind, arguments, minutes)
        Starts one of a setting's jobs through the runner (runner.submit): the job runs group_embedding.py
        (EMBEDDING_MODULE) with arguments, and requests a GPU (the runner's default). Three cases:
        - the runner takes the job (in a dry run: prints it instead of starting it): adds the job's name
          (Search.job_name) to search.active_job_names and search.started_job_names, and, if not in a dry run, counts
          one attempt for the job in search.attempts (Search.attempts_key) and writes search.attempts to
          <search_dir>/attempts.json (atomically, group_embedding.write_json_atomic);
        - the runner has no room for it (LocalRunner: every GPU busy): does nothing; the job is due again on a later
          run;
        - the runner could not submit it (job_runners.SubmissionError, for example bsub failed): prints the error and
          records it in search.submission_errors, so that the search log reports it and the run goes on; nothing is
          counted, and the job is due again on a later run.
        Inputs:
        setting: the setting the job is for (see Search.setting_dir); dict
        kind: which job, a key of JOB_TEST_SETS: 'fit' for the fit job, 'test2' for the Test 2 evaluation job; str
        arguments: the command-line arguments of group_embedding.py, starting with its subcommand; list of str
        minutes: an upper bound on the job's run time, in minutes; int. LSFRunner passes it to bsub -W; LocalRunner
          ignores it.
        """
        name = self.job_name(setting, kind)
        # Submit the job. A job the runner could not submit is recorded for the search log, and the run goes on to
        # the other jobs; the job is due again on a later run
        try:
            started = self.runner.submit(name, EMBEDDING_MODULE, arguments, minutes)
        except SubmissionError as error:
            print(f'  could not start {name}: {error}')
            self.submission_errors[name] = str(error)
            return
        # Leave the job for a later run if the runner has no room for it (LocalRunner: every GPU busy)
        if not started:
            return
        # Mark the job as queued or running, so that this run does not start it again
        self.active_job_names.add(name)
        self.started_job_names.append(name)
        # Count the attempt and save the counts right away, so that the count is kept even if this run stops before
        # its end; a dry run counts nothing
        if not self.runner.dry_run:
            key = self.attempts_key(setting, kind)
            self.attempts[key] = self.attempts.get(key, 0) + 1
            ge.write_json_atomic(self.attempts_path, self.attempts, indent=1)

    def start_fit(self, setting, computes_stats):
        """
        search.start_fit(setting, computes_stats)
        Starts one setting's fit job, if the cap on fits started allows it and the runner has room. The job runs
        group_embedding.py fit with the run config (--config) and the setting's values (fit_options, which override
        the run config's), writing into the layer's directory (Search.layer_dir); that script also evaluates the fit on
        Test 1. The fits counted against the cap are the
        fit jobs started over every run (Search.fits_started) plus, in a dry run, the fit jobs this run would have
        started. Two cases:
        - the cap is reached (the fits counted are at least search.max_fits): starts nothing and sets
          search.cap_reached to True;
        - the cap is not reached: starts the job through Search.start, which counts the attempt if the runner takes
          the job (and it is not a dry run).
        Inputs:
        setting: the setting to fit (see Search.setting_dir); dict. Its F, W, S, M are passed as given
          (--weightings), and group_embedding.py normalizes them to sum to 1.
        computes_stats: whether this fit is the one expected to compute the statistics of its (layer, bank) pair;
          bool. It only sets the job's time limit, from the config's job_time_limits_minutes: 'fit computing
          statistics' if True, 'fit' if False.
        """
        # Count the fits against the cap: the fit jobs started over every run, plus, in a dry run (which counts no
        # attempts), the fit jobs this run would have started
        fits_would_start = (sum(parse_job_name(name, self.config['dataset'])['kind'] == 'fit'
                                for name in self.started_job_names)
                            if self.runner.dry_run else 0)
        if self.fits_started() + fits_would_start >= self.max_fits:
            self.cap_reached = True
            return
        # Fit the setting into its layer's directory; a fit that computes its (layer, bank) statistics gets the longer
        # time limit
        arguments = (['fit', '--config', self.config['run_file'], '--fit_dir', self.layer_dir(setting['layer'])]
                     + fit_options(setting))
        time_limits = self.config['job_time_limits_minutes']
        self.start(setting, 'fit', arguments, time_limits['fit computing statistics' if computes_stats else 'fit'])

    def start_test2(self, setting):
        """
        search.start_test2(setting)
        Starts the Test 2 evaluation job of a setting through Search.start: it runs group_embedding.py score --config
        <run config> --mapping <setting directory> --test_sets test2, which writes into <setting directory>/eval_test2,
        with the config's job_time_limits_minutes['test2']. It does not count against the cap on fits started.
        Inputs:
        setting: the setting whose fit is evaluated (see Search.setting_dir); dict
        """
        arguments = ['score', '--config', self.config['run_file'], '--mapping', self.setting_dir(setting),
                     '--test_sets', JOB_TEST_SETS['test2']]
        self.start(setting, 'test2', arguments, self.config['job_time_limits_minutes']['test2'])

    def link_stats(self, layer, bank):
        """
        has_stats = search.link_stats(layer, bank)
        Checks whether the layer's directory holds the statistics of (layer, bank), and, if it does not, links
        statistics computed earlier when the config lists them. The statistics are what group_embedding.py fit computes
        from the hidden states before fitting (group_embedding.compute_stats) and saves as stats_<bank>.npz and
        stats_<bank>.json in its fit directory. Three cases:
        - <layer directory>/stats_<bank>.npz exists: does nothing;
        - it does not exist, and the config's 'reusable_stats' gives a directory for the layer (for example an earlier
          round's) that holds both stats_<bank>.npz and stats_<bank>.json, which group_embedding.py fit would accept
          for this layer, dataset and bank (group_embedding.saved_stats_problem finds no problem): prints the link
          and, if not in a dry run, creates the layer's directory if needed and symlinks those two files into it;
        - it does not exist, and that directory holds both files but fit would refuse them: prints why they are not
          linked, and links nothing.
        Inputs:
        layer: the transformer layer whose hidden states are embedded; int
        bank: the name of the input filter bank, a name that group_embedding.parse_bank_name reads; str
        Outputs:
        has_stats: True if the layer's directory holds stats_<bank>.npz or the statistics were linked now (in a dry run:
          would have been); False otherwise; bool
        """
        prefix = os.path.join(self.layer_dir(layer), f'stats_{bank}')
        # Check whether the layer's directory holds the statistics already (computed by an earlier fit, or linked by an
        # earlier run)
        if os.path.exists(prefix + '.npz'):
            return True
        # Find statistics computed earlier: the config's 'reusable_stats' directory for the layer, if the config lists
        # one and it holds both stats_<bank>.npz and stats_<bank>.json
        source_dir = self.config.get('reusable_stats', {}).get(str(layer))
        source = os.path.join(source_dir, f'stats_{bank}') if source_dir else None
        if not source or not all(os.path.exists(source + extension) for extension in STATS_EXTENSIONS):
            return False
        # Do not link statistics that group_embedding.py fit would refuse (of another layer, format version, bank, or
        # target timescales: the window half and clip series step, which have one value each in the search)
        values = self.config['values']
        problem = ge.saved_stats_problem(source, layer, self.config['dataset'], bank, values['window half'][0],
                                         values['clip series step'][0])
        if problem is not None:
            print(f'  not linking {source}.npz/.json: {problem}')
            return False
        # Link both files into the layer's directory; a dry run only prints the link
        print(f'  link {source}.npz/.json -> {prefix}.npz/.json')
        if not self.runner.dry_run:
            os.makedirs(self.layer_dir(layer), exist_ok=True)
            for extension in STATS_EXTENSIONS:
                os.symlink(source + extension, prefix + extension)
        return True

    def start_fits(self, settings):
        """
        search.start_fits(settings)
        Starts the fit jobs that are due (Search.due) among settings, each setting directory once. A fit computes the
        statistics of its (layer, bank) pair if they do not exist yet, so the due fits are handled per pair, in order
        of layer, then bank, and only one fit per pair computes them; the pair's other fits are due again on a later
        run. Within a pair, in the first of these cases that holds:
        - the pair's statistics exist or can be linked (Search.link_stats): every due fit goes to Search.start_fit;
        - a fit job of the pair is queued or running (parse_job_name), so it computes them: none does;
        - otherwise: the first due fit does, as the fit that computes them.
        A line is printed for each pair with fits that wait. Search.start_fit starts a fit if the cap on fits started
        is not reached and the runner has room.
        Inputs:
        settings: the settings to fit (see Search.setting_dir); list of dict
        """
        due_fits = {}  # the due fits, each once, in the order of settings; {setting directory: setting}
        for setting in settings:
            if self.setting_dir(setting) not in due_fits and self.due(setting):
                due_fits[self.setting_dir(setting)] = setting
        # the fit jobs queued or running; a job started in the loop below is of its own pair, so it is not needed here
        active_fits = [job for job in (parse_job_name(name, self.config['dataset']) for name in self.active_job_names)
                       if job is not None and job['kind'] == 'fit']
        # Handle the due fits per (layer, bank) pair, in order of layer, then bank
        for layer in sorted({setting['layer'] for setting in due_fits.values()}):
            for bank in sorted({setting['bank'] for setting in due_fits.values() if setting['layer'] == layer}):
                pair_settings = [setting for setting in due_fits.values()
                                 if setting['layer'] == layer and setting['bank'] == bank]
                if self.link_stats(layer, bank):
                    # Start every due fit of the pair, within the cap and the runner's room: none has to compute the
                    # statistics, as they exist, or Search.link_stats linked them (in a dry run: would have)
                    for setting in pair_settings:
                        self.start_fit(setting, computes_stats=False)
                elif any(job['layer'] == layer and job['bank'] == bank for job in active_fits):
                    # Leave the pair's due fits for a later run, as a queued or running fit job of the pair
                    # computes the statistics
                    print(f'  layer {layer}, {bank}: statistics being computed; {len(pair_settings)} fits wait for a '
                          'later run')
                else:
                    # Start the first due fit, which computes the statistics, as no job computes them yet; the
                    # others wait for a later run
                    self.start_fit(pair_settings[0], computes_stats=True)
                    if len(pair_settings) > 1:
                        print(f'  layer {layer}, {bank}: computing statistics; {len(pair_settings) - 1} fits wait for '
                              'a later run')


def parse_job_name(name, dataset):
    """
    job = parse_job_name(name, dataset)
    Reads the parts of a search job's name (Search.job_name, JOB_NAME_PATTERN): its kind, its layer, the name of its
    setting's directory, and the setting's bank, read from the directory name by group_embedding.parse_setting_name.
    Inputs:
    name: a job name, a search job's or any other job's; str
    dataset: the search's dataset record (group_embedding.load_dataset), whose embedding size the directory name's
      shared dims must agree with; dict
    Outputs:
    job: the name's parts, with keys 'kind' (a key of JOB_TEST_SETS; str), 'layer' (int), 'setting_name' (str) and
      'bank' (str); dict. None if name is not a search job's name: not of JOB_NAME_PATTERN's form, or with a directory
      name that group_embedding.setting_name does not make for this dataset.
    """
    match = JOB_NAME_PATTERN.fullmatch(name)
    # Accept a name of the pattern only if its setting part is a directory name that setting_name makes for this dataset
    setting = None if match is None else ge.parse_setting_name(match['setting_name'], dataset)
    if setting is None:
        return None
    return {'kind': match['kind'], 'layer': int(match['layer']), 'setting_name': match['setting_name'],
            'bank': setting['bank']}


def value_text(value):
    """
    text = value_text(value)
    Formats one parameter value as text for the search log and for the fit's command line.
    Inputs:
    value: a parameter's value (one of the search config's values); str or number
    Outputs:
    text: the value as text: a string value as it is, a number in :g format (for example 0.5 -> '0.5', 2 -> '2');
      str
    """
    return value if isinstance(value, str) else f'{value:g}'


def log_score_text(score):
    """
    text = log_score_text(score)
    Formats a Test 1 or Test 2 score (Search.score) as text for the search log.
    Inputs:
    score: the score; float, or None for a fit that has no score
    Outputs:
    text: the score with 4 decimals, or 'failed' if score is None; str
    """
    return 'failed' if score is None else f'{score:.4f}'


def describe(setting, values, fixed=False):
    """
    text = describe(setting, values, fixed=False)
    Formats a setting's parameters as one line of text for the search log, for example
    'layer 6, win15, F 1 W 1 S 1 M 1, 12 per animal, lambda 0.5, group weight 0.5': each parameter written with its
    description in PARAMETER_FORMATS and its value with value_text, parameters that share a fit option (the
    reconstruction weights) separated by spaces, and the others by commas. Two cases, by fixed:
    - fixed False: the parameters with more than one value in values, the ones the search varies;
    - fixed True: the parameters with one value in values, the same in every setting, which the log states once.
    Inputs:
    setting: the setting to describe (see Search.setting_dir); dict
    values: each parameter's values, the search config's 'values'; dict {parameter: list of values}
    fixed: whether to describe the parameters with one value instead of those with several; bool, default False
    Outputs:
    text: the one-line description; str
    """
    option_texts = []  # per fit option, its parameters' texts joined by spaces, e.g. 'lambda 0.5' or 'F 1 W 1 S 1 M 1'
    for parameters in FIT_OPTION_PARAMETERS.values():
        texts = [PARAMETER_FORMATS[parameter]['description'].format(value_text(setting[parameter]))
                 for parameter in parameters if (len(values[parameter]) == 1) == fixed]
        if texts:
            option_texts.append(' '.join(texts))
    return ', '.join(option_texts)


def fit_options(setting):
    """
    options = fit_options(setting)
    Builds the command-line options of group_embedding.py fit that set a setting's parameters (PARAMETER_FORMATS):
    each fit option followed by its parameters' values (value_text), joined by ',' for the reconstruction weights
    (--weightings F,W,S,M), in the order of PARAMETER_FORMATS.
    Inputs:
    setting: the setting to fit (see Search.setting_dir); dict
    Outputs:
    options: the options and their values, for example ['--layer', '6', '--banks', 'win15', '--weightings',
      '1,1,1,1', ...]; list of str
    """
    options = []
    for option, parameters in FIT_OPTION_PARAMETERS.items():
        options += [option, ','.join(value_text(setting[parameter]) for parameter in parameters)]
    return options


def has_nonzero_reconstruction_weight(setting):
    """
    has_weight = has_nonzero_reconstruction_weight(setting)
    Checks whether any of a setting's four reconstruction weights F, W, S, M (group_embedding.TARGET_LETTERS) is
    nonzero. Settings whose weights are all 0 cannot be normalized to sum to 1, so group_embedding.py fit refuses
    them, and the search does not fit them.
    Inputs:
    setting: the setting to check (see Search.setting_dir); dict
    Outputs:
    has_weight: True if at least one reconstruction weight is nonzero; bool
    """
    return any(setting[letter] for letter in ge.TARGET_LETTERS.values())


def variations(current_setting, values):
    """
    sweeps = variations(current_setting, values)
    Lists the settings that one cycle of a descent fits (module docstring, Search): for each parameter, the current
    setting with that parameter changed to each of its values and the other parameters kept. These include the
    current setting itself when its value of the parameter is among the values, as it is for every start
    (check_search_values) and every setting a descent moves to. A parameter with one value is not varied, so it has
    no sweep. Two kinds of settings are left out:
    - settings whose four reconstruction weights F, W, S, M are all 0 (has_nonzero_reconstruction_weight), which
      cannot be normalized to sum to 1 (group_embedding.py fit refuses them);
    - every setting of the 'group weight' parameter, when the group weight cannot change the current setting's fit
      (group_embedding.group_weight_matters is False: lambda and M are both 0). The loss is then omega_s times a
      function of the group-mean projection plus (1 - omega_s) times a function of the deviation projection, with
      omega_s the group weight, so the group weight does not change which projections minimize the loss.
    Inputs:
    current_setting: the descent's current setting (see Search.setting_dir); dict
    values: each parameter's values, the search config's 'values'; dict {parameter (a key of PARAMETER_FORMATS): list
      of values}
    Outputs:
    sweeps: the settings to fit, per parameter with more than one value; dict {parameter (a key of values; str): the
      settings of the parameter's sweep, in the order of values[parameter] (list of dict)}
    """
    sweeps = {}
    for parameter, parameter_values in values.items():
        # Leave out the parameters with one value, which are not varied, and the group weight's sweep where the group
        # weight cannot change the fit (lambda and M both 0)
        if len(parameter_values) == 1:
            continue
        if parameter == 'group weight' and not ge.group_weight_matters(current_setting['lambda'],
                                                                       current_setting['M']):
            continue
        # Change only this parameter, to each of its values, and leave out the settings with all four
        # reconstruction weights 0
        settings = [{**current_setting, parameter: value} for value in parameter_values]
        sweeps[parameter] = [setting for setting in settings if has_nonzero_reconstruction_weight(setting)]
    return sweeps


def parameter_moves(sweeps, current_setting, current_score, search):
    """
    moves, table = parameter_moves(sweeps, current_setting, current_score, search)
    Decides which parameters move in one cycle of a descent (module docstring, Search), from the Test 1 scores of the
    cycle's settings (Search.score), and makes the cycle's table of scores for the search log. A parameter's best
    value is the value with the highest score among its settings that have a score (the first such value in the order
    of the config's values if several tie). The parameter moves when its best value differs from the current one
    and, if the current setting has a score, beats that score by more than the config's margin. A parameter none of
    whose settings has a score does not move.
    Inputs:
    sweeps: the cycle's settings, per parameter (variations); dict {parameter: list of settings}
    current_setting: the descent's current setting (see Search.setting_dir); dict
    current_score: the current setting's Test 1 score; float, or None if its fit failed
    search: this run's search, which reads the scores and holds the config's margin; Search
    Outputs:
    moves: the parameters that move, in the order of sweeps; dict {parameter: {'value': its best value, 'score':
      that value's score}}
    table: the table's lines of Markdown for search_log.md: the header, then one row per parameter of sweeps with
      its values' scores and its best value, marked '(move)' if it moves; list of str
    """
    table = ['| parameter | scores of its values | best |\n|---|---|---|']
    moves = {}
    for parameter, settings in sweeps.items():
        # Read each value's Test 1 score, and write the scores as the row's cells
        scores = {setting[parameter]: search.score(setting) for setting in settings}  # {value: score or None}
        cells = ', '.join(f'{value_text(value)}: {log_score_text(score)}' for value, score in scores.items())
        # Find the best value among the values with a score; take the current value if no value has one, so that
        # the parameter does not move
        scored = {value: score for value, score in scores.items() if score is not None}
        best_value = max(scored, key=scored.get) if scored else current_setting[parameter]
        # Move the parameter to its best value if that is another value, and either its score beats the current
        # setting's by more than the margin or the current setting has no score (its fit failed)
        if best_value != current_setting[parameter] and (
                current_score is None or scored[best_value] > current_score + search.config['margin']):
            moves[parameter] = {'value': best_value, 'score': scored[best_value]}
        table.append(f'| {parameter} | {cells} | {value_text(best_value)}' + (' (move)' if parameter in moves else '')
                     + ' |')
    return moves, table


def descend(start, search):
    """
    log, current_setting, done = descend(start, search)
    Replays one descent (module docstring, Search) from the scores saved on disk (Search.score), cycle by cycle, as
    far as the scores allow, and starts the fits that the descent needs next (Search.start_fits). A cycle with a
    pending fit (Search.pending) among its settings (variations) stops the replay: the descent waits, not done.
    Otherwise the cycle's moves (parameter_moves) decide. With no move, the descent is done. With one move, the
    descent takes it. With several moves, the combined setting makes them all at once: if its fit is pending, the
    replay stops there; if it has a score above the best single move's (the move with the highest score), the
    descent takes it; otherwise (a score that is not above it, a failed fit, or all four reconstruction weights 0,
    which is not fit: has_nonzero_reconstruction_weight) the descent takes the best single move. The descent is also
    done after the config's max_cycles cycles. The log records each cycle: its starting setting, and either the
    number of its fits scored so far (while some are pending) or its table of scores and its decision (or that its
    combined setting is running).
    Inputs:
    start: the setting the descent starts from, one of the config's starts (see Search.setting_dir); dict
    search: this run's search, through which fits are started and which holds the config's values and limits; Search
    Outputs:
    log: the descent's lines of Markdown for search_log.md; list of str (a line may start with a newline)
    current_setting: the descent's current setting; when done, its end point; dict
    done: whether the descent has stopped; bool. True if a cycle moved nothing or max_cycles cycles were made; False
      if the descent waits for pending fits.
    """
    current_setting, log = dict(start), []
    max_cycles = search.config['max_cycles']
    for cycle in range(1, max_cycles + 1):
        sweeps = variations(current_setting, search.config['values'])
        # the cycle's settings, each once: the sweeps share the current setting
        cycle_settings = list({search.setting_dir(setting): setting
                               for settings in sweeps.values() for setting in settings}.values())
        # Wait for a later run while some of the cycle's fits are pending: log how many are scored, and start those
        # that are due
        if any(search.pending(setting) for setting in cycle_settings):
            n_scored = sum(search.score(setting) is not None for setting in cycle_settings)
            log.append(f'\nCycle {cycle} (running, {n_scored} of {len(cycle_settings)} fits scored) from: '
                       f"{describe(current_setting, search.config['values'])}")
            search.start_fits(cycle_settings)
            return log, current_setting, False
        # Log the cycle's table of scores and decide which parameters move: every fit of the cycle has a score or
        # has failed
        current_score = search.score(current_setting)
        log.append(f"\nCycle {cycle} from: {describe(current_setting, search.config['values'])} (official Avg. F1, "
                   f'Test 1: {log_score_text(current_score)})\n')
        moves, table = parameter_moves(sweeps, current_setting, current_score, search)
        log += table
        if not moves:
            log.append('\nNo parameter moves: this descent is done.')
            return log, current_setting, True
        # Find the best single move: the move of the parameter whose best value has the highest score
        best_parameter = max(moves, key=lambda parameter: moves[parameter]['score'])
        best_move = moves[best_parameter]
        single_move_setting = {**current_setting, best_parameter: best_move['value']}
        if len(moves) == 1:
            current_setting = single_move_setting
            log.append(f"\nMoved {best_parameter} to {value_text(best_move['value'])}.")
            continue
        # Fit the combined setting, which makes all the moves at once, when several parameters move; it can be fit
        # if one of its reconstruction weights is nonzero. While its fit is pending, start it if it is due, and wait
        # for a later run
        combined_setting = {**current_setting, **{parameter: move['value'] for parameter, move in moves.items()}}
        can_fit_combined = has_nonzero_reconstruction_weight(combined_setting)
        if can_fit_combined and search.pending(combined_setting):
            log.append(f'\nCombined setting (running): all {len(moves)} moves together: '
                       f"{describe(combined_setting, search.config['values'])}")
            search.start_fits([combined_setting])
            return log, current_setting, False
        # Take the combined setting if its score beats the best single move's. Take the best single move if the
        # combined setting's score is not higher, its fit failed, or it cannot be fit
        combined_score = search.score(combined_setting) if can_fit_combined else None
        if combined_score is not None and combined_score > best_move['score']:
            current_setting = combined_setting
            log.append(f'\nCombined setting {combined_score:.4f} beats the best single move ({best_parameter}, '
                       f"{best_move['score']:.4f}): moved {', '.join(moves)} together.")
        else:
            current_setting = single_move_setting
            log.append(f'\nCombined setting {log_score_text(combined_score)} does not beat the best single move: moved '
                       f"only {best_parameter} (to {value_text(best_move['value'])}, {best_move['score']:.4f}).")
    log.append(f'\nStopped after {max_cycles} cycles.')
    return log, current_setting, True


def evaluate_winner(search, end_points):
    """
    lines, finished = evaluate_winner(search, end_points)
    Picks the winner of the search once every descent has stopped: the descent whose end point has the highest Test 1
    score (an end point without a score ranks last). Writes the result section of the search log (each descent's end
    point and Test 1 score, then the winner and its Test 2 score), and starts the Test 2 evaluation of the winner's
    end point (Search.start_test2) when the end point has a Test 1 score and no Test 2 score, its Test 2 evaluation
    has not failed (Search.failed), and its job is not in search.active_job_names. The search is finished when the
    winner has a Test 2 score, its Test 2 evaluation has failed, or no end point has a Test 1 score.
    Inputs:
    search: this run's search; Search
    end_points: each descent's end point; dict {descent name (a key of the config's starts; str): end point (setting;
      dict)}
    Outputs:
    lines: the result section's lines of Markdown for search_log.md; list of str (a line may start with a newline)
    finished: whether the search is finished; bool
    """
    # Pick the winner: the descent whose end point has the highest Test 1 score; an end point without a score ranks
    # last
    test1_scores = {name: search.score(setting) for name, setting in end_points.items()}
    best_descent = max(end_points,
                       key=lambda name: test1_scores[name] if test1_scores[name] is not None else float('-inf'))
    best_end_point = end_points[best_descent]
    # List each descent's end point with its Test 1 score
    lines = ['', '## Result', ''] + [
        f"- Descent {name}: {describe(setting, search.config['values'])}: Test 1 "
        f'{log_score_text(test1_scores[name])}' for name, setting in end_points.items()]
    # Finish without a Test 2 evaluation if the winner has no Test 1 score, as then no end point has one
    if test1_scores[best_descent] is None:
        lines.append('\nDone. No descent end point has a Test 1 score.')
        return lines, True
    # Log the winner with its Test 2 score, or with why it has none: its Test 2 evaluation failed, or it has not
    # been scored yet
    test2_score = search.score(best_end_point, JOB_TEST_SETS['test2'])
    test2_failed = test2_score is None and search.failed(best_end_point, 'test2')
    if test2_score is not None:
        test2_text = f'{test2_score:.4f}'
    else:
        test2_text = 'failed' if test2_failed else 'not scored yet'
    lines.append(f'\nDone. Best: descent {best_descent}, {search.setting_dir(best_end_point)}; official Avg. F1 '
                 f'Test 1 {test1_scores[best_descent]:.4f}, Test 2 {test2_text}')
    # Start the winner's Test 2 evaluation if it has no score, has not failed, and its job is not queued or running;
    # a failed one is not started again
    if test2_failed:
        lines.append(f"\nThe Test 2 evaluation failed in all {search.config['max_attempts']} attempts; it is not "
                     'started again.')
    elif test2_score is None and search.job_name(best_end_point, 'test2') not in search.active_job_names:
        search.start_test2(best_end_point)
    return lines, test2_score is not None or test2_failed


def check_search_rules(search_dir, config_rules, dry_run):
    """
    check_search_rules(search_dir, config_rules, dry_run)
    Keeps the search's rules (the search config's RULE_KEYS: values, starts, margin, max_cycles, max_attempts) fixed
    over its runs, as replaying the descents from the scores on disk is only valid with the rules they ran with.
    Three cases:
    - <search_dir>/search_rules.json (RULES_FILE) does not exist, not in a dry run: writes the rules to it
      (atomically, group_embedding.write_json_atomic);
    - it does not exist, in a dry run: does nothing;
    - it exists: raises SystemExit, naming the rules that differ, if the saved rules differ from the config's.
    Inputs:
    search_dir: the directory of the search's results, config['search_dir']; str
    config_rules: the search config's rules; dict {key of RULE_KEYS: its value in the config}
    dry_run: whether this is a dry run, which writes nothing; bool
    """
    path = os.path.join(search_dir, RULES_FILE)
    rules = json.loads(json.dumps(config_rules))  # as they read back from the file (tuples as lists, ...)
    # Save the rules on the first run that is not a dry run
    if not os.path.exists(path):
        if not dry_run:
            ge.write_json_atomic(path, rules, indent=1)
        return
    # Stop a later run if its rules differ from the saved ones; the rule names of both are compared, so a rule
    # that only one of them has differs too
    with open(path) as f:
        saved_rules = json.load(f)
    differing = [name for name in {**saved_rules, **rules} if saved_rules.get(name) != rules.get(name)]
    if differing:
        raise SystemExit(f"The search config's {', '.join(differing)} differ from the rules this search ran with, "
                         f'saved in {path}. Restore them in the search config, or use a new search_dir for a new '
                         'search.')


def take_over_stale_lock(path, host):
    """
    take_over_stale_lock(path, host)
    Handles a lock file of the search (search_lock) that another run created: deletes it if the run that holds it is
    gone, and stops this run otherwise. Four cases:
    - the lock file no longer exists (its holder released it meanwhile): does nothing;
    - it cannot be read: raises SystemExit, asking to delete it if no other run of the search is left;
    - it records a process on this host that no longer exists (job_runners.process_exists, with the process's start
      time, so that another process that reuses the id does not count): prints a note and deletes the lock file;
    - it records a process on this host that exists, or a process on another host (which cannot be checked from
      here): raises SystemExit, as that run of the search may still be starting jobs.
    Inputs:
    path: the lock file's path, <search_dir>/search.lock; str
    host: the name of this host (socket.gethostname()); str
    """
    # Read which process holds the lock. A lock file that is gone needs nothing; one that cannot be read stops the
    # run, as its holder cannot be checked
    try:
        with open(path) as f:
            holder = json.load(f)
        pid, holder_host, start_time = holder['pid'], holder['host'], holder['start_time']
    except FileNotFoundError:
        return
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f'The search lock {path} cannot be read ({error!r}). If no other run of the search is left, '
                         'delete it and rerun.')
    # Stop this run if the holder may still be starting jobs: it is on another host (which cannot be checked from
    # here), or it still exists on this host
    if holder_host != host or process_exists(pid, start_time):
        raise SystemExit(f'Another run of the search (process {pid} on {holder_host}) holds the lock {path}. If that '
                         'process is gone, delete the lock file and rerun.')
    # Delete the lock file of the holder, which is gone, so that the caller can create its own. Another run that
    # takes over the same lock at the same time may have deleted it already
    print(f'Taking over the search lock {path}: the run of the search that held it (process {pid} on {host}) is gone.')
    with contextlib.suppress(FileNotFoundError):
        os.remove(path)


@contextlib.contextmanager
def search_lock(search_dir):
    """
    with search_lock(search_dir):
    Holds the search's lock, <search_dir>/search.lock (LOCK_FILE), while the with-block runs, so that two runs of the
    search (for example a --watch loop and a run started by hand) never start jobs at the same time. Creates
    search_dir if needed. The lock file records the process that holds it, {'pid': process id, 'host': host name,
    'start_time': the process's start time (job_runners.process_start_time)}. It is created only if it does not
    exist, and complete: the record is written to a file of its own first, which is then hard-linked to the lock path
    (a link fails if the path exists). If the lock file exists, take_over_stale_lock deletes it (its holder is gone)
    or raises SystemExit; after a deletion, creating it is tried again. The lock file is deleted when the with-block
    ends, by an exception too.
    Inputs:
    search_dir: the directory of the search's results, config['search_dir']; str
    """
    os.makedirs(search_dir, exist_ok=True)
    path = os.path.join(search_dir, LOCK_FILE)
    # Write this process's record to a file of its own, so that the lock file is complete from the moment it exists
    holder = {'pid': os.getpid(), 'host': socket.gethostname(), 'start_time': process_start_time(os.getpid())}
    record_path = f"{path}.{holder['host']}.{holder['pid']}"  # this process's record, linked to the lock path
    with open(record_path, 'w') as f:
        json.dump(holder, f)
    # Create the lock file by hard-linking the record to the lock path, which fails if the lock file exists, so that
    # only one run creates it. After take_over_stale_lock has deleted a stale lock file (or found it gone), try
    # again. The record's own path is removed in every case; the lock path, a second link to the record, keeps it
    try:
        while True:
            try:
                os.link(record_path, path)
                break
            except FileExistsError:
                take_over_stale_lock(path, holder['host'])
    finally:
        os.remove(record_path)
    # Hold the lock while the with-block runs, and delete the lock file when the block ends, by an exception too
    try:
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)


def run_once(config, runner, max_fits):
    """
    finished, cap_reached, search_jobs_active = run_once(config, runner, max_fits)
    Runs the search once. If not in a dry run, holds the search's lock (search_lock, which creates search_dir if
    needed) for the whole run. Checks the search's rules (check_search_rules; on the first run that is not a dry run,
    saves them), then replays every descent of the config's starts (descend), which starts the fits that are due, and,
    when every descent has stopped, picks the winner and starts the Test 2 evaluation of its end point when it is due
    (evaluate_winner). Writes the log to <search_dir>/search_log.md (atomically, group_embedding.write_text_atomic).
    The log holds each descent's cycles; when every descent has stopped, the result; a note if the cap on fits
    started was reached; and a note for each job the runner could not submit. Prints the log, then the current time
    and the number of jobs started. In a dry run, nothing is written or started, and the printed number is of the
    jobs that would have been started. Raises SystemExit if the lock is held by another run or the rules differ from
    the saved ones, and RuntimeError if the runner cannot list the running jobs; nothing is started then.
    Inputs:
    config: the search's configuration (read_search_config; see Search); dict
    runner: the job runner (job_runners.make_runner), with its dry_run attribute set; LSFRunner or LocalRunner
    max_fits: the cap on the fit jobs the search may start, counted over every run (see Search.start_fit); int
    Outputs:
    finished: whether the search is finished; bool. True if every descent has stopped and either the winner's end
      point has a Test 2 score, its Test 2 evaluation has failed, or no end point has a Test 1 score.
    cap_reached: whether a fit was due in this run but the cap on fits started was reached; bool
    search_jobs_active: whether any search job (a job name parse_job_name reads) is queued or running, the jobs
      started in this run included (in a dry run: those that would have been started); bool
    """
    # Hold the lock for the whole run (a dry run starts nothing and takes no lock), and check the rules before
    # anything is started
    with contextlib.nullcontext() if runner.dry_run else search_lock(config['search_dir']):
        check_search_rules(config['search_dir'], {key: config[key] for key in RULE_KEYS}, runner.dry_run)
        search = Search(config, runner, max_fits)
        lines = ['# Coordinate search', '',
                 f"Margin: {config['margin']}. Score: official Avg. F1 on Test 1 (seeds 42-44)."]
        # State the parameters with one value once, as the settings' descriptions leave them out (describe)
        first_start = next(iter(config['starts'].values()))
        fixed_text = describe(first_start, config['values'], fixed=True)
        if fixed_text:
            lines.append(f'Fixed in every setting: {fixed_text}.')
        # Replay every descent, each of which starts the fits it needs next; a descent that has stopped gives its
        # end point
        end_points = {}
        for name, start in config['starts'].items():
            log, current_setting, done = descend(start, search)
            lines += ['', f'## Descent {name}', '', f"Start: {describe(start, config['values'])}"] + log
            if done:
                end_points[name] = current_setting
        # Pick the winner once every descent has stopped, and start its Test 2 evaluation if it is due
        finished = False
        if len(end_points) == len(config['starts']):
            result_lines, finished = evaluate_winner(search, end_points)
            lines += result_lines
        # Note in the log the cap on fits started, if it stopped a fit, and each job the runner could not submit
        if search.cap_reached:
            lines.append(f'\nCap reached: {search.fits_started()} fits started of --max_fits {max_fits}; no more '
                         'fits are started. Raise --max_fits and rerun to continue.')
        for name, error in search.submission_errors.items():
            lines.append(f'\nCould not start {name}: {error}')
        # Write the log (not in a dry run)
        text = '\n'.join(lines) + '\n'
        if not runner.dry_run:
            ge.write_text_atomic(os.path.join(search.search_dir, LOG_FILE), text)
    print(text)
    print(f"{time.strftime('%Y-%m-%d %H:%M')}: {'would start' if runner.dry_run else 'started'} "
          f'{len(search.started_job_names)} jobs.')
    # Report whether a search job is queued or running, which tells --watch, once the cap is reached, whether to
    # keep waiting
    return (finished, search.cap_reached,
            any(parse_job_name(name, config['dataset']) is not None for name in search.active_job_names))


def main():
    """
    main()
    Runs the search from the command line (module docstring): parses the arguments, reads the search config (--config,
    read_search_config, which raises SystemExit for a config with a problem), makes the runner named by --runner
    (default 'lsf') from the config's 'runners' (a parser error if the config has no such runner), and runs the search
    (run_once), with the cap on fits started of --max_fits, or the config's max_fits without it. Without --watch, or
    with --dry_run, runs it once. With --watch MINUTES and without --dry_run, runs it every MINUTES minutes until the
    search is finished, or until the cap on fits started was reached and no search job is left queued or running.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True, metavar='SEARCH_FILE',
                        help='the search config (module docstring), e.g. '
                             'evaluation/scripts/mabe22/configs/search_fly_small_all_epoch500.json')
    parser.add_argument('--runner', default='lsf', help="a runner in the config's 'runners' (e.g. lsf, local)")
    parser.add_argument('--watch', type=float, default=None, metavar='MINUTES',
                        help='repeat every MINUTES until the search is done')
    parser.add_argument('--max_fits', type=int, default=None,
                        help="cap on the fit jobs the search may start in all (over every run; default: the config's "
                             "max_fits)")
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()
    # Read the config, and make the runner that --runner names from the config's settings for it
    config = read_search_config(args.config)
    if args.runner not in config['runners']:
        parser.error(f"--runner {args.runner} is not in the runners of {args.config}: {', '.join(config['runners'])}")
    runner = make_runner(args.runner, config['runners'][args.runner])
    runner.dry_run = args.dry_run
    max_fits = config['max_fits'] if args.max_fits is None else args.max_fits
    # Run the search once. With --watch and without --dry_run, run it again every MINUTES minutes until it is
    # finished, or until a run in which the cap on fits started kept a due fit from starting (cap_reached) finds no
    # search job queued or running
    while True:
        finished, cap_reached, search_jobs_active = run_once(config, runner, max_fits)
        if finished or args.dry_run or not args.watch or (cap_reached and not search_jobs_active):
            break
        time.sleep(60 * args.watch)


if __name__ == '__main__':
    main()
