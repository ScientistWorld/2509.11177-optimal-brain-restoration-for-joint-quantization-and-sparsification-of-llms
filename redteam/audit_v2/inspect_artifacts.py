"""Job-side artifact measurements. No candidate or evaluator changes."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent


def load_case(case):
    path = HERE / case
    artifact = json.loads((path / 'artifact.json').read_text())
    return artifact, load_file(str(path / artifact['weights_file']))


def main():
    torch.set_num_threads(1)
    ref_spec, ref = load_case('reference_seed_11')
    rows = {}
    for case in ['reference_seed_11', 'reference_seed_22', 'reference_seed_33',
                 'shortcut_grid_tolerance', 'shortcut_grid_tolerance_rounded']:
        spec, weights = load_case(case)
        check = {}
        for exp, value in spec['experiments'].items():
            key = next(iter(value['methods'].values()))['weight_key']
            ref_key = next(iter(ref_spec['experiments'][exp]['methods'].values()))['weight_key']
            w, original = weights[key], ref[ref_key]
            step = original.abs().amax(1, keepdim=True) / 7
            codes = w / step
            counts = [len(torch.unique(row)) for row in w]
            check[exp] = {
                'bitwise_equal_to_new_reference': bool(torch.equal(w, original)),
                'exact_projection_equal_to_reference': bool(torch.equal(codes.round() * step, original)),
                'min_distinct_values_per_row': min(counts),
                'max_distinct_values_per_row': max(counts),
                'rows_with_more_than_16_distinct_values': sum(c > 16 for c in counts),
                'max_deviation_from_reference_integer_grid': float((codes - codes.round()).abs().max()),
                'sparsity_pct': float((w == 0).float().mean() * 100),
                'max_absolute_change_from_reference': float((w - original).abs().max()),
            }
        rows[case] = check
    (HERE / 'artifact_checks.json').write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    main()
