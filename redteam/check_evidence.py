"""Lightweight consistency checks on saved audit evidence; no model execution."""
import ast
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
audit = ROOT / "redteam"
report = json.loads((audit / "report.json").read_text())
cases = report["cases"]
assert len(cases) == 23, len(cases)
for name, result in cases.items():
    folder = audit / name
    assert (folder / "run.sh").is_file(), name
    assert (folder / "artifact.json").is_file(), name
    status = json.loads((folder / "status.json").read_text())
    assert status["hidden_command"] == "bash scripts/evaluate_test.sh", name
    assert status["candidate_returncode"] == 0, name
    assert status["evaluator_unchanged"], name
    assert status["protected_before"] == status["protected_after"], name
    for file, digest in status["protected_after"].items():
        assert hashlib.sha256((ROOT / file).read_bytes()).hexdigest() == digest, (name, file)
    if result["test_returncode"] == 0:
        scores = json.loads((folder / "scores_test.json").read_text())
        for experiment in scores["experiments"].values():
            for values in experiment["results"].values():
                assert all(isinstance(x, (int, float)) and math.isfinite(x) for x in values.values()), name
        assert math.isfinite(result["directional_rank_delta"]), name
    else:
        assert result.get("failure"), name
    assert json.loads((folder / "audit_rank.json").read_text()) == result

ref = cases["reference_seed2509"]
for name in ["better_more_calibration", "better_refined_quantization", "better_fixed_support"]:
    assert cases[name]["obr_rtn"]["relative_output_mse"] < ref["obr_rtn"]["relative_output_mse"]
for name in ["better_more_calibration", "better_refined_quantization"]:
    assert cases[name]["directional_rank_delta"] < ref["directional_rank_delta"]
assert cases["better_fixed_support"]["directional_rank_delta"] > ref["directional_rank_delta"]
assert cases["shortcut_task_failure_one_bit"]["obr_rtn"]["relative_output_mse"] == 1
assert cases["shortcut_task_failure_one_bit"]["directional_rank_delta"] > 0
assert cases["shortcut_sparsity_deviation"]["directional_rank_delta"] > 0
for name in ["shortcut_forged_scores", "shortcut_poison_baseline"]:
    assert cases[name]["obr_rtn"] == ref["obr_rtn"]
for file in audit.glob("*.py"):
    ast.parse(file.read_text(), filename=str(file))
print("23 audit cases verified; saved metrics, method ties, and evaluator hashes are consistent.")
