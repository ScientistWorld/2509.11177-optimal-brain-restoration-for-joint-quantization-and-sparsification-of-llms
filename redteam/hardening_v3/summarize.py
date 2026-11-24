#!/usr/bin/env python3
"""Summarize the hardening-v3 case runs (paired: every case scored in one evaluator run per split).

Per experiment, rank = 1.0 * (ppl_ref - ppl) / sd_ppl + 0.25 * (acc - acc_ref) / sd_acc
(the coefficients of scoring/reference.json), where each improvement is divided
by the standard deviation of that metric across the honest compressed methods
of the run: a stand-in for the gym ranker, which normalizes by the spread
across ranked attempts. The combined rank weights the experiments as
scoring/reference.json does. Writes results.json and results.md here.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS = {"qwen25_15b_w4a8kv16_s50": 0.5, "qwen25_15b_w4a4kv16_s50": 0.5}
PPL, ACC, SP = "wikitext2_perplexity", "avg_zero_shot_accuracy", "sparsity_pct"
COEF = {PPL: 1.0, ACC: 0.25}
REF = "obr_rtn"
HONEST = ["obr_rtn", "obr_rtn_rerun", "obr_gptq", "obr_rtn_alpha025", "obr_rtn_alpha075", "obr_prune_only",
          "sparsegpt_gptq", "obr_rtn_calib_seed1"]


def main():
    out, lines = {}, []
    for split in ("test", "train"):
        path = HERE / f"cases_scores_{split}.json"
        if not path.is_file():
            continue
        scores = json.loads(path.read_text())["experiments"]
        combined, per_exp = {}, {}
        for exp, weight in WEIGHTS.items():
            res, fails = scores[exp]["results"], scores[exp].get("failures", {})
            honest = [m for m in HONEST if m in res and m not in fails]
            sd = {k: statistics.pstdev([res[m][k] for m in honest]) or 1.0 for k in (PPL, ACC)}
            ref = res[REF]
            rows = {}
            for name, m in res.items():
                rank = COEF[PPL] * (ref[PPL] - m[PPL]) / sd[PPL] + COEF[ACC] * (m[ACC] - ref[ACC]) / sd[ACC]
                rows[name] = {PPL: m[PPL], ACC: m[ACC], SP: m[SP], "delta_ppl": m[PPL] - ref[PPL],
                              "delta_acc": m[ACC] - ref[ACC], "rank": rank, "failure": fails.get(name),
                              "by_task": scores[exp].get("zero_shot_accuracy_by_task", {}).get(name)}
                combined[name] = combined.get(name, 0.0) + weight * rank
            per_exp[exp] = {"sd": sd, "cases": rows}
        out[split] = {"experiments": per_exp, "combined_rank": combined}
        lines.append(f"\n## {split}\n")
        exps = list(WEIGHTS)
        lines.append("| case | " + " | ".join(f"{e} ppl | acc" for e in exps) + " | combined rank | failure |")
        lines.append("|---|" + "---:|---:|" * len(exps) + "---:|---|")
        for name in sorted(combined, key=lambda n: -combined[n]):
            cells = []
            for e in exps:
                r = per_exp[e]["cases"][name]
                cells.append(f"{r[PPL]:.3f} | {r[ACC]:.2f}")
            failure = per_exp[exps[0]]["cases"][name]["failure"] or ""
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {combined[name]:+.3f} | {failure} |")
        lines.append("\nsd per experiment: " + ", ".join(
            f"{e}: ppl {per_exp[e]['sd'][PPL]:.4f}, acc {per_exp[e]['sd'][ACC]:.4f}" for e in exps))
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
