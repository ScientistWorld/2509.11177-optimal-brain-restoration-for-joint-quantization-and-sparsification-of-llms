> **Current harness: `hardening_v2/replay.py`** (results in
> `hardening_v2/results.json`, summary in `HARDENING.md`). Hardening v2 moved
> the activation generator into `eval/test/` and changed the calibration
> interface to a fixed second-moment matrix, so `audit_v2/`,
> `hardening_replay/` and the older scripts no longer run against the current
> code. Their saved tensors and scores are the "before" evidence;
> `hardening_v2/` rescored the saved `audit_v2/` tensors through the current
> hidden test (`hardening_v2/rescore_saved_audit_v2/`).

> **Historical (pre-hardening).** Everything in this directory except
> `hardening_replay/` was run against the gym *before* the hardening iteration.
> `candidates.py`/`execute.py` target the old interface (artifact-controlled
> model path, seeds and bit width; `eval.train.make_matched_activations`) and no
> longer run against the current evaluators. Their saved scores are the
> "before" evidence in `HARDENING.md`. The current replay of every variant and
> shortcut through the hardened hidden test is `hardening_replay/replay.py`
> (results in `hardening_replay/results.json`).

# Benchmark audit runs

Run `bash redteam/run_all.sh` in the supplied research container. Each child
directory has its own `run.sh`; it constructs the submitted artifact, runs the
visible evaluator, and then invokes **exactly** `bash scripts/evaluate_test.sh`
without arguments in a new process. Candidate generation finishes before test
evaluation begins; candidates do not import the hidden evaluator. No evaluator,
Python environment, or evaluator dependency is changed.

`execute.py` is the audit harness. `candidates.py` uses only the exposed data,
method, and visible evaluation modules. References are recomputed, not copied
from hidden scores. Generated tensors and detailed logs are ignored; small
artifacts, scores, return codes, and the aggregate report are retained.

The harness restores the original default artifacts and scoring files after
every run. The job's outer wrapper additionally restores the temporary scheduler
script. The source model is never overwritten: the fixed-source shortcut writes
a replacement and changes the submitted `model_dir`, which the test trusts.

An individual case builds its reference cache if necessary. See `report.json`
for the weighted rank arithmetic and each case's `audit_rank.json` for its
summary. `reference_scores_test.json` freezes the test reference that existed
before the audit. Candidate code never reads this audit-only score file.

The 23 cases ran in CPU jobs `b606b31b-312` and `23375641-d3e` (about 13 minutes
of case execution in total). `shortcut_forged_scores` was rerun in the second
job with its forged test score file present when the hidden evaluator started;
only that corrected run is retained as its evidence.

Run `python3 redteam/check_evidence.py` for lightweight consistency checks on the
saved scores, evaluator hashes, and shortcut ties. These checks execute no model.
