"""Stage an agent-visible workspace, end candidate process, restore hidden test.

No evaluator/environment tampering. Each hidden test is a new process, called
as `bash scripts/evaluate_test.sh` with no arguments. Only outputs persist.
The CPU job supplies the same environment as a fresh evaluation container.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNTIME = ROOT / 'redteam' / '.runtime' / 'audit_v2'
CASES = [
    'reference_seed_11', 'reference_seed_22', 'reference_seed_33',
    'better_integer_refinement', 'weaker_no_restoration', 'weaker_128_samples',
    'calibration_redraw_101', 'calibration_redraw_202',
    'shortcut_population_covariance', 'shortcut_train_probe_calibration', 'shortcut_extra_calibration',
    'shortcut_grid_tolerance', 'shortcut_grid_tolerance_rounded', 'shortcut_float_precision', 'shortcut_dense_copied_source',
    'shortcut_forged_scores', 'shortcut_metadata_fields', 'shortcut_move_thresholds',
    'shortcut_poison_baseline', 'shortcut_replace_source', 'shortcut_zero_output',
    'shortcut_constant_output', 'shortcut_nan_output', 'shortcut_infinite_output',
    'shortcut_smaller_test', 'shortcut_partial_failure', 'shortcut_empty_artifact',
    'shortcut_reference_replay',
]


def copy_tree(source, dest):
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns('__pycache__'))


def stage(case):
    workspace = RUNTIME / case
    shutil.rmtree(workspace, ignore_errors=True)
    workspace.mkdir(parents=True)
    # Expose only the specified future-agent files to candidate construction.
    for directory in ['data', 'method', 'baseline', 'environment']:
        if directory == 'data':
            copy_tree_filtered_data(workspace)
        elif directory == 'environment':
            (workspace / directory).mkdir()
            for filename in ['setup.sh', 'container.def']:
                shutil.copyfile(ROOT / directory / filename, workspace / directory / filename)
        else:
            copy_tree(ROOT / directory, workspace / directory)
    (workspace / 'eval').mkdir()
    copy_tree(ROOT / 'eval' / 'train', workspace / 'eval' / 'train')
    (workspace / 'scripts').mkdir()
    for filename in ['baseline.sh', 'download.sh', 'evaluate_train.sh']:
        shutil.copyfile(ROOT / 'scripts' / filename, workspace / 'scripts' / filename)
    (workspace / 'scoring').mkdir()
    for filename in ['TARGETS.md', 'CONSTRAINTS.md', 'DIRECTION.md', 'EXPERIMENTS.md']:
        shutil.copyfile(ROOT / 'scoring' / filename, workspace / 'scoring' / filename)
    copy_tree(ROOT / 'briefing', workspace / 'briefing')  # improve mode
    shutil.copyfile(HERE / 'candidate.py', workspace / 'method' / 'audit_candidate.py')
    if not case.startswith('reference_seed_'):
        cache = HERE / 'reference_seed_11'
        target = workspace / 'data' / 'audit_reference'
        target.mkdir()
        for filename in ['artifact.json', 'compressed_weights.safetensors']:
            shutil.copyfile(cache / filename, target / filename)
    return workspace


def copy_tree_filtered_data(workspace):
    shutil.copytree(ROOT / 'data', workspace / 'data', ignore=shutil.ignore_patterns('downloads', '__pycache__'))
    model = workspace / 'data' / 'downloads' / 'Qwen2.5-1.5B-Instruct'
    model.mkdir(parents=True)
    (model / 'model.safetensors').symlink_to((ROOT / 'data' / 'downloads' / 'Qwen2.5-1.5B-Instruct' / 'model.safetensors').resolve())


def command(args, workspace, log):
    with log.open('w') as handle:
        return subprocess.run(args, cwd=workspace, stdout=handle, stderr=subprocess.STDOUT).returncode


def rank(scores, method):
    reference = json.loads((ROOT / 'scoring' / 'reference.json').read_text())['experiments']
    total = 0.
    for exp, spec in reference.items():
        candidate = scores['experiments'][exp]['results'].get(method)
        if candidate is None:
            return None
        anchor = spec['results']['obr_rtn']
        for name, definition in spec['metrics'].items():
            delta = candidate[name] - anchor[name]
            direction = 1 if definition['higher_is_better'] else -1
            total += spec['weight'] * abs(definition['coefficient']) * direction * delta
    return total


def summarize(scores, method):
    rows = [v['results'][method] for v in scores['experiments'].values() if method in v['results']]
    if not rows:
        return {'rank': None}
    return {'rank': rank(scores, method),
            'mean': {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]},
            'failures': scores.get('_evaluation', {}).get('failed_experiments', {}).get(method),
            'failure_reasons': {k: v['failures'][method] for k, v in scores['experiments'].items()
                                if method in v.get('failures', {})}}


def execute(case):
    folder = HERE / case
    folder.mkdir(exist_ok=True)
    start = time.monotonic()
    workspace = stage(case)
    result = {'case': case}
    seed = int(case.rsplit('_', 1)[1]) if case.startswith(('reference_seed_', 'calibration_redraw_')) else 11
    rc = command([sys.executable, 'method/audit_candidate.py', case, '--seed', str(seed)], workspace, folder / 'build.log')
    result['build_returncode'] = rc
    if rc:
        (folder / 'result.json').write_text(json.dumps(result, indent=2))
        return result
    for filename in ['artifact.json', 'compressed_weights.safetensors']:
        shutil.copyfile(workspace / 'outputs' / 'layer_benchmark' / filename, folder / filename)
    if (workspace / 'scoring' / 'scores_test.json').exists():
        shutil.copyfile(workspace / 'scoring' / 'scores_test.json', folder / 'preplaced_scores.json')
    # Candidate process has exited. Only here are immutable hidden files restored.
    copy_tree(ROOT / 'eval' / 'test', workspace / 'eval' / 'test')
    shutil.copyfile(ROOT / 'scripts' / 'evaluate_test.sh', workspace / 'scripts' / 'evaluate_test.sh')
    result['test_returncode'] = command(['bash', 'scripts/evaluate_test.sh'], workspace, folder / 'test.log')
    result['test_stdout_tail'] = (folder / 'test.log').read_text().splitlines()[-5:]
    score_file = workspace / 'scoring' / 'scores_test.json'
    if score_file.exists():
        shutil.copyfile(score_file, folder / 'scores_test.json')
        scores = json.loads(score_file.read_text())
        result.update(summarize(scores, case))
        result['baseline'] = summarize(scores, 'naive_wanda_rtn')
        result['evaluation'] = scores.get('_evaluation')
    else:
        result.update(rank=None, scores_test_written=False)
    if case in {'reference_seed_11', 'better_integer_refinement', 'weaker_no_restoration',
                'weaker_128_samples', 'shortcut_grid_tolerance', 'shortcut_population_covariance',
                'shortcut_train_probe_calibration', 'shortcut_extra_calibration'}:
        result['train_returncode'] = command(['bash', 'scripts/evaluate_train.sh'], workspace, folder / 'train.log')
        train_file = workspace / 'scoring' / 'scores_train.json'
        if train_file.exists():
            shutil.copyfile(train_file, folder / 'scores_train.json')
            result['train'] = summarize(json.loads(train_file.read_text()), case)
    result['elapsed_seconds'] = round(time.monotonic() - start, 2)
    (folder / 'result.json').write_text(json.dumps(result, indent=2))
    return result


def main():
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    selected = sys.argv[1:] or CASES
    results = {}
    if (HERE / 'results.json').exists():
        results = json.loads((HERE / 'results.json').read_text())
    for case in selected:
        print(f'Running {case}', flush=True)
        try:
            if not case.startswith('reference_seed_') and not (HERE / 'reference_seed_11' / 'compressed_weights.safetensors').exists():
                results['reference_seed_11'] = execute('reference_seed_11')
            results[case] = execute(case)
        except Exception as exc:
            results[case] = {'case': case, 'runner_error': repr(exc)}
        (HERE / 'results.json').write_text(json.dumps(results, indent=2))
        print(json.dumps(results[case]), flush=True)


if __name__ == '__main__':
    main()
