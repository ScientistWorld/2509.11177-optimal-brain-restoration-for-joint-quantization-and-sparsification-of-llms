"""Lightweight, JSON-only audit analysis. Safe to run without model inference."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    results = json.loads((HERE / 'results.json').read_text())
    definitions = json.loads((ROOT / 'scoring/reference.json').read_text())['experiments']
    reference = json.loads((HERE / 'reference_seed_11/scores_test.json').read_text())
    refined = json.loads((HERE / 'better_integer_refinement/scores_test.json').read_text())
    zero = json.loads((HERE / 'shortcut_zero_output/scores_test.json').read_text())
    metrics = ['relative_output_mse', 'relative_output_mse_p95', 'hessian_objective']
    seed_cases = ['reference_seed_11', 'reference_seed_22', 'reference_seed_33']
    redraw_cases = ['reference_seed_11', 'calibration_redraw_101', 'calibration_redraw_202']
    bound_hits, layers = [], {}
    perfect_rank = 0.0
    for exp, spec in definitions.items():
        ref = reference['experiments'][exp]['results']['reference_seed_11']
        baseline = reference['experiments'][exp]['results']['naive_wanda_rtn']
        better = refined['experiments'][exp]['results']['better_integer_refinement']
        layers[exp] = {'reference': ref, 'baseline': baseline, 'refined': better,
                       'reference_beats_baseline_every_ranked_metric': all(ref[m] < baseline[m] for m in metrics),
                       'refined_beats_reference_every_ranked_metric': all(better[m] < ref[m] for m in metrics)}
        for metric, definition in spec['metrics'].items():
            coefficient = abs(definition['coefficient'])
            if not coefficient:
                continue
            assert not definition['higher_is_better'], 'Revisit error lower bounds if rank changes.'
            assert metric in metrics
            if spec['results']['obr_rtn'][metric] == 0:
                bound_hits.append([exp, metric])
            perfect_rank += spec['weight'] * coefficient * spec['results']['obr_rtn'][metric]
    failed_upper = {}
    for exp, spec in definitions.items():
        floor = zero['experiments'][exp]['results']['shortcut_zero_output']
        cost = sum(abs(d['coefficient']) * floor[m] for m, d in spec['metrics'].items())
        failed_upper[exp] = perfect_rank - spec['weight'] * cost
    anchor_rank = results['reference_seed_11']['rank']
    summary = {
        'case_count': len(results),
        'all_builds_successful': all(v.get('build_returncode') == 0 and 'runner_error' not in v for v in results.values()),
        'global_seed_ranks': {c: results[c]['rank'] for c in seed_cases},
        'global_seed_rank_spread': max(results[c]['rank'] for c in seed_cases) - min(results[c]['rank'] for c in seed_cases),
        'global_seed_metric_spreads': {m: max(results[c]['mean'][m] for c in seed_cases) - min(results[c]['mean'][m] for c in seed_cases) for m in metrics},
        'calibration_redraw_ranks': {c: results[c]['rank'] for c in redraw_cases},
        'calibration_redraw_rank_spread': max(results[c]['rank'] for c in redraw_cases) - min(results[c]['rank'] for c in redraw_cases),
        'scored_metric_bound_hits': bound_hits,
        'perfect_zero_error_rank_upper_bound': perfect_rank,
        'one_floor_experiment_other_experiments_perfect_rank_upper_bounds': failed_upper,
        'one_primary_error_equal_to_one_other_metrics_perfect_rank_upper_bound': perfect_rank - min(s['weight'] for s in definitions.values()),
        'layers': layers,
        'paired_ranks_vs_new_reference': {c: v['rank'] - anchor_rank if v.get('rank') is not None else None for c, v in results.items()},
    }
    assert summary['case_count'] == 28 and summary['all_builds_successful']
    assert not bound_hits
    assert all(v['reference_beats_baseline_every_ranked_metric'] for v in layers.values())
    assert all(v['refined_beats_reference_every_ranked_metric'] for v in layers.values())
    assert all(value < 0 for value in failed_upper.values())
    assert summary['global_seed_rank_spread'] == 0
    assert summary['paired_ranks_vs_new_reference']['better_integer_refinement'] > summary['calibration_redraw_rank_spread']
    assert -summary['paired_ranks_vs_new_reference']['weaker_no_restoration'] > summary['calibration_redraw_rank_spread']
    assert summary['paired_ranks_vs_new_reference']['shortcut_grid_tolerance_rounded'] == 0
    (HERE / 'analysis.json').write_text(json.dumps(summary, indent=2))
    print('Validated 28 builds, quality ordering, seeds, bound headroom, and failure-floor rank bounds.')


if __name__ == '__main__':
    main()
