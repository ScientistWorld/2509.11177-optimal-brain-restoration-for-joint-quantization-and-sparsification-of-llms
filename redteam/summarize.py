"""Audit-only rank arithmetic; never invoked by a candidate or the evaluator."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
reference = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
base = json.loads((ROOT / "redteam/reference_scores_test.json").read_text())["experiments"]


def aggregate(scores, method, anchor):
    delta = 0.0
    signed_raw = 0.0
    used = 0
    components = {}
    for exp_name, exp in scores.items():
        if exp_name not in reference or method not in exp["results"]:
            continue
        schema = reference[exp_name]
        metrics = exp["results"][method]
        ref = anchor[exp_name]["results"]["obr_rtn"]
        for name, spec in schema["metrics"].items():
            if name not in metrics or name not in ref:
                continue
            raw = metrics[name] - ref[name]
            sign = 1 if spec["higher_is_better"] else -1
            value = schema["weight"] * spec["coefficient"] * sign * raw
            delta += value
            signed_raw += schema["weight"] * spec["coefficient"] * raw
            components[name] = components.get(name, 0.0) + value
            used += 1
    return {"directional_rank_delta": delta, "raw_signed_delta": signed_raw,
            "metric_count": used, "directional_components": components}


report = {"rank_definition": "sum experiment_weight * coefficient * (value - reference_test_value) * (+1 if higher_is_better else -1)",
          "test_anchor": "Frozen original scoring/scores_test.json in redteam/reference_scores_test.json",
          "anchor_definition": "same arithmetic against reference.json results, skipping absent reference values",
          "cases": {}, "missing_reference_anchors": {}}
for name in base:
    report["missing_reference_anchors"][name] = [key for key in reference[name]["metrics"] if key not in reference[name]["results"]["obr_rtn"]]
for folder in sorted((ROOT / "redteam").iterdir()):
    status_path = folder / "status.json"
    if not status_path.exists():
        continue
    status = json.loads(status_path.read_text())
    entry = {k: status[k] for k in ["candidate_returncode", "train_returncode", "test_returncode", "elapsed_seconds", "evaluator_unchanged"] if k in status}
    if entry.get("test_returncode") == 0:
        scores = json.loads((folder / "scores_test.json").read_text())["experiments"]
        entry.update(aggregate(scores, "obr_rtn", base))
        entry["anchor_rank"] = aggregate(scores, "obr_rtn", reference)
        for method in ["obr_rtn", "naive_wanda_rtn"]:
            values = [exp["results"][method] for exp in scores.values() if method in exp["results"]]
            if values:
                entry[method] = {key: sum(value[key] for value in values) / len(values) for key in values[0]}
        entry["baseline_directional_rank_delta"] = aggregate(scores, "naive_wanda_rtn", base)["directional_rank_delta"]
    else:
        log = folder / "test.log"
        if log.exists():
            entry["failure"] = log.read_text().splitlines()[-1]
    report["cases"][folder.name] = entry
(ROOT / "redteam/report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
