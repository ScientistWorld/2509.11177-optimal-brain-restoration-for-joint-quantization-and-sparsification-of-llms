#!/usr/bin/env python3
"""Build the benchmark's fixed token data from public raw files (maintenance, run once).

Inputs: the raw files fetched by ``eval/test/fetch_raw_text.sh`` into ``--raw-dir``
and the pinned Qwen2.5-1.5B-Instruct tokenizer (``data/downloads/``).

Outputs (committed):

* ``data/calibration/wikitext2_train_128x2048.safetensors``: 128 windows of
  2048 tokens drawn from the WikiText-2 train split (``random.Random(0)``,
  ``randint(0, n - 2048 - 1)``: the GPTQ/QuaRot calibration recipe);
* ``eval/train/data/``: WikiText-2 *validation* token stream and train-split
  items of the six zero-shot tasks (the visible split);
* ``eval/test/data/``: WikiText-2 *test* token stream and the standard
  evaluation splits of the six zero-shot tasks (the hidden split);
* a ``manifest.json`` in each eval data directory with SHA-256 digests.

Zero-shot requests follow lm-evaluation-harness prompts: PIQA, ARC-Easy,
ARC-Challenge and HellaSwag are scored by length-normalised log-likelihood
(acc_norm), BoolQ and WinoGrande by log-likelihood (acc).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[2]
CALIBRATION_FILE = "wikitext2_train_128x2048.safetensors"
CAL_SAMPLES, SEQLEN = 128, 2048
TASKS = ["piqa", "boolq", "hellaswag", "arc_easy", "arc_challenge", "winogrande"]
NORMALIZED = [True, False, True, True, True, False]
# (raw split, number of items or None for all, subsample seed)
TEST_SPLITS = {
    "piqa": ("valid", None, 0),
    "boolq": ("validation", None, 0),
    "hellaswag": ("validation", 3000, 1234),
    "arc_easy": ("test", None, 0),
    "arc_challenge": ("test", None, 0),
    "winogrande": ("validation", None, 0),
}
TRAIN_SPLITS = {
    "piqa": ("train", 1838, 11),
    "boolq": ("train", 3270, 12),
    "hellaswag": ("train", 3000, 13),
    "arc_easy": ("train", None, 0),
    "arc_challenge": ("train", None, 0),
    "winogrande": ("train", 1267, 16),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_parquet(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


# ── Task documents → (contexts, continuations, choice lengths, gold) ────────


def hellaswag_preprocess(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    return text.replace("  ", " ")


def multiple_choice(context: str, choices: list[str], gold: int) -> tuple:
    return [context] * len(choices), [" " + c for c in choices], [len(c) for c in choices], gold


def task_items(raw: Path, task: str, split: str) -> list[tuple]:
    if task == "piqa":
        docs = [json.loads(line) for line in (raw / f"piqa_{split}.jsonl").read_text().splitlines() if line.strip()]
        labels = [int(x) for x in (raw / f"piqa_{split}-labels.lst").read_text().split()]
        assert len(docs) == len(labels)
        return [multiple_choice(f"Question: {d['goal']}\nAnswer:", [d["sol1"], d["sol2"]], y) for d, y in zip(docs, labels)]
    if task == "boolq":
        return [multiple_choice(f"{d['passage']}\nQuestion: {d['question']}?\nAnswer:", ["no", "yes"], int(bool(d["answer"])))
                for d in read_parquet(raw / f"boolq_{split}.parquet")]
    if task == "hellaswag":
        items = []
        for d in read_parquet(raw / f"hellaswag_{split}.parquet"):
            query = hellaswag_preprocess(d["activity_label"] + ": " + d["ctx_a"] + " " + d["ctx_b"].capitalize())
            items.append(multiple_choice(query, [hellaswag_preprocess(e) for e in d["endings"]], int(d["label"])))
        return items
    if task in ("arc_easy", "arc_challenge"):
        items = []
        for d in read_parquet(raw / f"{task}_{split}.parquet"):
            labels = list(d["choices"]["label"])
            items.append(multiple_choice(f"Question: {d['question']}\nAnswer:", list(d["choices"]["text"]),
                                         labels.index(d["answerKey"])))
        return items
    if task == "winogrande":
        items = []
        for d in read_parquet(raw / f"winogrande_{split}.parquet"):
            idx = d["sentence"].index("_")
            target = d["sentence"][idx + 1 :].strip()
            contexts = [d["sentence"][:idx] + d["option1"], d["sentence"][:idx] + d["option2"]]
            items.append((contexts, [" " + target] * 2, [len(target)] * 2, {"1": 0, "2": 1}[d["answer"]]))
        return items
    raise ValueError(task)


def encode_pair(tok, context: str, continuation: str) -> tuple[list[int], list[int]]:
    """lm-evaluation-harness HFLM._encode_pair."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = tok.encode(context + continuation, add_special_tokens=False)
    ctx = tok.encode(context, add_special_tokens=False)
    cont = whole[len(ctx) :]
    if not cont:  # merged across the boundary: score the last token
        ctx, cont = whole[:-1], whole[-1:]
    return ctx, cont


def build_zero_shot(tok, raw: Path, splits: dict, out: Path) -> dict:
    tokens, offsets, ctx_len, req_item, choice_chars = [], [0], [], [], []
    item_task, item_gold, counts = [], [], {}
    for t, task in enumerate(TASKS):
        split, limit, seed = splits[task]
        items = task_items(raw, task, split)
        if limit is not None and limit < len(items):
            keep = sorted(random.Random(seed).sample(range(len(items)), limit))
            items = [items[i] for i in keep]
        counts[task] = len(items)
        for contexts, continuations, lengths, gold in items:
            item = len(item_task)
            item_task.append(t)
            item_gold.append(gold)
            for context, continuation, length in zip(contexts, continuations, lengths):
                ctx, cont = encode_pair(tok, context, continuation)
                seq = ctx + cont
                tokens.extend(seq)
                offsets.append(len(tokens))
                ctx_len.append(len(ctx))
                req_item.append(item)
                choice_chars.append(max(1, length))
    tensors = {
        "tokens": torch.tensor(tokens, dtype=torch.int32),
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "ctx_len": torch.tensor(ctx_len, dtype=torch.int32),
        "req_item": torch.tensor(req_item, dtype=torch.int32),
        "choice_chars": torch.tensor(choice_chars, dtype=torch.int32),
        "item_task": torch.tensor(item_task, dtype=torch.int32),
        "item_gold": torch.tensor(item_gold, dtype=torch.int32),
    }
    metadata = {"tasks": json.dumps(TASKS), "normalized": json.dumps(NORMALIZED), "items": json.dumps(counts),
                "splits": json.dumps({k: v[0] for k, v in splits.items()})}
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata=metadata)
    lengths = (tensors["offsets"][1:] - tensors["offsets"][:-1])
    print(f"{out.relative_to(REPO)}: {counts}, {len(ctx_len)} requests, {len(tokens)} tokens, "
          f"max length {int(lengths.max())}")
    return counts


def wikitext_ids(tok, path: Path) -> list[int]:
    texts = [row["text"] for row in read_parquet(path)]
    return tok("\n\n".join(texts), add_special_tokens=False)["input_ids"]


def calibration_windows(ids: list[int], seed: int) -> torch.Tensor:
    rng = random.Random(seed)
    windows = []
    for _ in range(CAL_SAMPLES):
        i = rng.randint(0, len(ids) - SEQLEN - 1)
        windows.append(ids[i : i + SEQLEN])
    return torch.tensor(windows, dtype=torch.int32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=REPO / "data" / "downloads" / "Qwen2.5-1.5B-Instruct")
    parser.add_argument("--alt-calibration-seed", type=int, default=None)
    parser.add_argument("--alt-calibration-out", type=Path, default=None)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.tokenizer))
    raw = args.raw_dir
    raw_digests = {p.name: sha256(p) for p in sorted(raw.iterdir()) if p.is_file() and p.name != "SHA256SUMS"}
    common = {"tokenizer_sha256": sha256(args.tokenizer / "tokenizer.json"), "raw_sha256": raw_digests}

    train_ids = wikitext_ids(tok, raw / "wikitext2_train.parquet")
    cal_path = REPO / "data" / "calibration" / CALIBRATION_FILE
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"input_ids": calibration_windows(train_ids, 0)}, str(cal_path),
              metadata={"source": "WikiText-2 (raw) train, '\\n\\n'.join(text)", "seed": "0",
                        "recipe": "random.Random(0).randint(0, n - 2049) start, 2048 tokens, 128 windows"})
    cal_sha = sha256(cal_path)
    print(f"{cal_path.relative_to(REPO)}: {CAL_SAMPLES} x {SEQLEN} from {len(train_ids)} train tokens, sha256 {cal_sha}")
    if args.alt_calibration_out is not None:
        seed = 1 if args.alt_calibration_seed is None else args.alt_calibration_seed
        args.alt_calibration_out.parent.mkdir(parents=True, exist_ok=True)
        save_file({"input_ids": calibration_windows(train_ids, seed)}, str(args.alt_calibration_out),
                  metadata={"seed": str(seed)})
        print(f"alternative calibration draw (seed {seed}): {args.alt_calibration_out}")

    for slice_name, wiki_split, splits in (("train", "validation", TRAIN_SPLITS), ("test", "test", TEST_SPLITS)):
        data_dir = REPO / "eval" / slice_name / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        ppl_name = f"wikitext2_{wiki_split}.safetensors"
        ids = wikitext_ids(tok, raw / f"wikitext2_{wiki_split}.parquet")
        save_file({"input_ids": torch.tensor(ids, dtype=torch.int32)}, str(data_dir / ppl_name),
                  metadata={"source": f"WikiText-2 (raw) {wiki_split}, '\\n\\n'.join(text)"})
        print(f"eval/{slice_name}/data/{ppl_name}: {len(ids)} tokens ({len(ids) // SEQLEN} windows of {SEQLEN})")
        zs_name = f"zero_shot_{slice_name}.safetensors"
        counts = build_zero_shot(tok, raw, splits, data_dir / zs_name)
        manifest = {
            "files": {ppl_name: sha256(data_dir / ppl_name), zs_name: sha256(data_dir / zs_name)},
            "perplexity_file": ppl_name,
            "zero_shot_file": zs_name,
            "zero_shot_items": counts,
            "calibration_file": CALIBRATION_FILE,
            "calibration_sha256": cal_sha,
            **common,
        }
        (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
