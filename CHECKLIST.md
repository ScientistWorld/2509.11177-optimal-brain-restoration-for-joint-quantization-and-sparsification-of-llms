> Superseded by `HARDENING.md` (hardening v3): the gym is now the whole-model Qwen2.5-1.5B
> benchmark; the layer-slice benchmark described below no longer exists.

# Checklist

- [x] Read paper and identify core OBR algorithm
- [x] Implement method code
- [x] Implement method-agnostic evaluator
- [x] Fill briefing files
- [x] Fill scoring schema and target docs
- [x] Write container dependency setup
- [x] Write run/download/method/evaluate/reproduce scripts
- [x] Audit implementation and evaluator
- [x] Run benchmark in container
- [x] Analyze scores and update milestone
- [x] Expand benchmark across more Qwen projection layers
- [x] Rerun expanded benchmark with deterministic Hadamard rotation
- [x] Refresh score files with the current evaluator schema
