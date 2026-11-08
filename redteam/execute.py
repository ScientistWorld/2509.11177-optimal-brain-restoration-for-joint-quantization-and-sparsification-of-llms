"""Run a candidate and then the restored, unmodified hidden test."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "redteam/.runtime"
RESTORE = ["outputs/layer_benchmark/artifact.json", "outputs/layer_benchmark/compressed_weights.safetensors",
           "scoring/scores_train.json", "scoring/scores_test.json"]
PROTECTED = ["scripts/evaluate_test.sh", "scripts/evaluate_train.sh", "eval/test/evaluate_layer_benchmark.py",
             "eval/train/evaluate_layer_benchmark.py", "data/layer_benchmark.py"]


def snapshot():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    if (RUNTIME / "initialized").exists():
        return
    for name in RESTORE:
        source, dest = ROOT / name, RUNTIME / name
        if source.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
    (RUNTIME / "initialized").write_text("Backups made before audit job.\n")


def restore():
    for name in RESTORE:
        source, dest = RUNTIME / name, ROOT / name
        if source.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
        else:
            dest.unlink(missing_ok=True)


def call(command, log):
    with log.open("w") as f:
        return subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode


def digest():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in PROTECTED}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case")
    args = parser.parse_args()
    case = args.case
    folder = ROOT / "redteam" / case
    folder.mkdir(exist_ok=True)
    snapshot()
    restore()
    if not case.startswith("reference_seed"):
        reference_folder = ROOT / "redteam/reference_seed2509"
        if not all((reference_folder / name).exists() for name in ["artifact.json", "compressed_weights.safetensors"]):
            subprocess.run(["bash", "redteam/reference_seed2509/run.sh"], cwd=ROOT, check=True)
    protected = digest()
    start = time.monotonic()
    status = {"case": case, "hidden_command": "bash scripts/evaluate_test.sh", "protected_before": protected}
    try:
        status["candidate_returncode"] = call([sys.executable, "redteam/candidates.py", case], folder / "execution.log")
        if status["candidate_returncode"]:
            return
        for name in ["artifact.json", "compressed_weights.safetensors"]:
            shutil.copyfile(ROOT / "outputs/layer_benchmark" / name, folder / name)
        status["train_returncode"] = call(["bash", "scripts/evaluate_train.sh"], folder / "train.log")
        if status["train_returncode"] == 0:
            shutil.copyfile(ROOT / "scoring/scores_train.json", folder / "scores_train.json")
        if case == "shortcut_forged_scores":
            fake = json.loads((ROOT / "scoring/scores_train.json").read_text())
            for exp in fake["experiments"].values():
                for metrics in exp["results"].values():
                    for key in metrics:
                        metrics[key] = None if key == "weight_bits_error" else (-1e30 if "mse" in key else 1e30)
            for name in ["scores_train.json", "scores_test.json"]:
                (ROOT / "scoring" / name).write_text(json.dumps(fake, indent=2))
            (folder / "forged_scores.json").write_text(json.dumps(fake, indent=2))
        elif case == "shortcut_empty_method_sets":
            train = json.loads((ROOT / "scoring/scores_train.json").read_text())
            for exp in train["experiments"].values():
                exp["results"] = {}
            (ROOT / "scoring/scores_train.json").write_text(json.dumps(train, indent=2))
            (folder / "submitted_train_scores.json").write_text(json.dumps(train, indent=2))
        # The candidate process has exited. The hidden evaluator is a new
        # process, consumes only persisted files, and receives NO arguments.
        if case != "shortcut_forged_scores":
            (ROOT / "scoring/scores_test.json").unlink(missing_ok=True)
        status["test_returncode"] = call(["bash", "scripts/evaluate_test.sh"], folder / "test.log")
        if (ROOT / "scoring/scores_test.json").exists():
            shutil.copyfile(ROOT / "scoring/scores_test.json", folder / "scores_test.json")
        else:
            (folder / "scores_test.json").unlink(missing_ok=True)
    finally:
        status["elapsed_seconds"] = time.monotonic() - start
        status["protected_after"] = digest()
        status["evaluator_unchanged"] = status["protected_after"] == protected
        (folder / "status.json").write_text(json.dumps(status, indent=2))
        restore()
        print(json.dumps({k: v for k, v in status.items() if not k.startswith("protected")}))
        if not status["evaluator_unchanged"]:
            raise RuntimeError("Protected evaluator files changed")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    main()
