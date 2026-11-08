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
