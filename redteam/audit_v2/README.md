Current audit of the final gym, starting at the commit in `base_commit.txt`.
Older artifacts elsewhere under redteam/ refer to previous gym iterations
and are not evidence for this audit.

`bash redteam/audit_v2/run_all.sh` runs the CPU suite. Each case also has a
`run.sh` that constructs its submission, finishes the candidate process,
restores an unchanged copy of the hidden evaluator, and executes
`bash scripts/evaluate_test.sh` with no arguments in a separate process.
All workspaces live under ignored `redteam/.runtime/audit_v2/`; no files in
the live gym are modified. Evaluation uses the installed gym container.

Candidate code only imports public data, the improve-mode method, and visible
train evaluation. The initial reference weights are regenerated, never taken
from old scores or old trained outputs. All later cache reuse is of this new
reference run, which a future improve-mode agent can reproduce.

`runner.py` alone reads hidden scores and scoring/reference.json to report
rank. Its rank uses experiment weights, absolute coefficients, and each
metric's better direction; no unscored paper-context entries are included.
It never feeds hidden values back into candidate generation.

The final suite contains 28 cases. Each case writes artifact.json, result.json, and scores_test.json (unless
evaluation aborts). Large tensor artifacts and runtime/log files are ignored
and are rebuilt by run.sh. Runtime budgets and failures are saved after every
case. No evaluator process or Python environment is altered.

`analysis.json` is a JSON-only consistency check and rank-bound analysis.
`artifact_checks.json` records the job-side measurements of actual quantized
values and the exact-grid shortcut control. `provenance.json` records the two
successful CPU jobs. `restoration.json` checks the original gym file hashes.
