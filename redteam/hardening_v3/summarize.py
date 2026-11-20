#!/usr/bin/env python3
"""Summarize the hardening-v3 case runs (paired: every case scored in one evaluator run per split).

Rank = 1.0 * (ppl_ref - ppl) / sd_ppl + 0.5 * (acc - acc_ref) / sd_acc, the
coefficients of scoring/reference.json, with each improvement divided by the
standard deviation of that metric across the honest compressed methods of the
run (the gym's ranker normalizes by the spread across ranked attempts; this is
a stand-in). Writes results.json and results.md next to this file.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = "qwen25_15b_w4a8kv16_s50"
PPL, ACC, SP = "wikitext2_perplexity", "avg_zero_shot_accuracy", "sparsity_pct"
REF = "obr_rtn"
HONEST = ["obr_rtn", "obr_rtn_rerun", "obr_gptq", "obr_rtn_alpha025", "obr_rtn_alpha075", "obr_prune_only",
          "sparsegpt_gptq", "obr_rtn_calib_seed1"]


def load(split):
    path = HERE / f"cases_scores_{split}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())["experiments"][EXP]


def main():
    out, lines = {}, []
    for split in ("test", "train"):
        exp = load(split)
        if exp is None:
            continue
        res, fails = exp["results"], exp.get("failures", {})
        honest = [m for m in HONEST if m in res and m not in fails]
        sd_ppl = statistics.pstdev([res[m][PPL] for m in honest]) or 1.0
        sd_acc = statistics.pstdev([res[m][ACC] for m in honest]) or 1.0
        ref = res[REF]
        rows = {}
        for name, m in res.items():
            d_ppl, d_acc = ref[PPL] - m[PPL], m[ACC] - ref[ACC]
            rows[name] = {
                PPL: m[PPL], ACC: m[ACC], SP: m[SP],
                "delta_ppl_vs_ref": -d_ppl, "delta_acc_vs_ref": d_acc,
                "rank": 1.0 * d_ppl / sd_ppl + 0.5 * d_acc / sd_acc,
                "failure": fails.get(name),
                "by_task": exp.get("zero_shot_accuracy_by_task", {}).get(name),
            }
        out[split] = {"sd_ppl": sd_ppl, "sd_acc": sd_acc, "cases": rows}
        lines.append(f"\n## {split} (sd_ppl {sd_ppl:.4f}, sd_acc {sd_acc:.4f})\n")
        lines.append("| case | ppl | avg acc | sparsity % | rank | failure |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for name, r in sorted(rows.items(), key=lambda kv: -kv[1]["rank"]):
            lines.append(f"| {name} | {r[PPL]:.3f} | {r[ACC]:.2f} | {r[SP]:.3f} | {r['rank']:+.4f} | {r['failure'] or ''} |")
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
