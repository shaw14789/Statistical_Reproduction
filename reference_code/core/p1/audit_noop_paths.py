#!assets/env python3
"""Audit whether neutral KGW/SWEET/DiPmark processor paths preserve generation.

Each prompt/seed pair is generated twice with identical decoding settings:
standard unwatermarked generation and generation through an audited no-op
processor. KGW and SWEET use delta=0. DiPmark executes its keyed permutation
and reweighting, records the counterfactual change, and returns the input logits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


SPECS = {
    "KGW": {"load_name": "KGW", "config": "KGW.json", "neutral": {"delta": 0.0}},
    "SWEET": {"load_name": "SWEET", "config": "SWEET.json", "neutral": {"delta": 0.0}},
    "DiPmark": {"load_name": "DIP", "config": "DIP.json", "neutral": {"alpha": 0.14}},
}


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temporary, path)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def set_seed(seed: int) -> None:
    import torch
    from transformers import set_seed as hf_set_seed

    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    hf_set_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tensor_comparison(before, after) -> dict[str, Any]:
    import torch

    before_finite = torch.isfinite(before)
    after_finite = torch.isfinite(after)
    both_finite = before_finite & after_finite
    if bool(both_finite.any()):
        max_abs = float((before[both_finite] - after[both_finite]).abs().max().item())
        changed_finite = int((before[both_finite] != after[both_finite]).sum().item())
    else:
        max_abs = 0.0
        changed_finite = 0
    finite_pattern_equal = bool(torch.equal(before_finite, after_finite))
    return {
        "exact": bool(torch.equal(before, after)),
        "finite_pattern_equal": finite_pattern_equal,
        "max_abs_finite_diff": max_abs,
        "changed_finite_values": changed_finite,
        "changed_finite_pattern": int((before_finite != after_finite).sum().item()),
    }


class AuditedNoOpProcessor:
    """Run the algorithm-specific neutral path and retain per-step evidence."""

    def __init__(self, algorithm: str, inner_processor: Any) -> None:
        self.algorithm = algorithm
        self.inner = inner_processor
        self.reset()

    def reset(self) -> None:
        self.calls = 0
        self.return_exact_all = True
        self.return_finite_pattern_equal_all = True
        self.return_max_abs_diff = 0.0
        self.return_changed_finite_values = 0
        self.return_changed_finite_pattern = 0
        self.counterfactual_changed_calls = 0
        self.counterfactual_max_abs_diff = 0.0
        self.counterfactual_changed_finite_values = 0
        self.counterfactual_changed_finite_pattern = 0

    def __call__(self, input_ids, scores):
        before = scores.clone()
        self.calls += 1

        if self.algorithm == "DiPmark":
            if input_ids.shape[-1] >= self.inner.config.prefix_length:
                _, counterfactual = self.inner._apply_watermark(input_ids, scores)
                counter = tensor_comparison(before, counterfactual)
                if not counter["exact"]:
                    self.counterfactual_changed_calls += 1
                self.counterfactual_max_abs_diff = max(
                    self.counterfactual_max_abs_diff, counter["max_abs_finite_diff"]
                )
                self.counterfactual_changed_finite_values += counter["changed_finite_values"]
                self.counterfactual_changed_finite_pattern += counter["changed_finite_pattern"]
            returned = scores
        else:
            returned = self.inner(input_ids, scores)

        returned_cmp = tensor_comparison(before, returned)
        self.return_exact_all &= returned_cmp["exact"]
        self.return_finite_pattern_equal_all &= returned_cmp["finite_pattern_equal"]
        self.return_max_abs_diff = max(
            self.return_max_abs_diff, returned_cmp["max_abs_finite_diff"]
        )
        self.return_changed_finite_values += returned_cmp["changed_finite_values"]
        self.return_changed_finite_pattern += returned_cmp["changed_finite_pattern"]
        return returned

    def evidence(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "returned_logits_exact_all_steps": self.return_exact_all,
            "returned_finite_pattern_equal_all_steps": self.return_finite_pattern_equal_all,
            "returned_max_abs_finite_diff": self.return_max_abs_diff,
            "returned_changed_finite_values": self.return_changed_finite_values,
            "returned_changed_finite_pattern": self.return_changed_finite_pattern,
            "counterfactual_changed_calls": self.counterfactual_changed_calls,
            "counterfactual_max_abs_finite_diff": self.counterfactual_max_abs_diff,
            "counterfactual_changed_finite_values": self.counterfactual_changed_finite_values,
            "counterfactual_changed_finite_pattern": self.counterfactual_changed_finite_pattern,
        }


def first_mismatch(left: list[int], right: list[int]) -> int | None:
    for index, (left_id, right_id) in enumerate(zip(left, right)):
        if left_id != right_id:
            return index
    return min(len(left), len(right)) if len(left) != len(right) else None


def load_transformers_config(model_path: str, max_new_tokens: int, min_length: int):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from utils.transformers_config import TransformersConfig

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map={"": 0},
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    config = TransformersConfig(
        model=model,
        tokenizer=tokenizer,
        vocab_size=32000 if len(tokenizer) >= 32000 else len(tokenizer),
        device="cuda",
        max_new_tokens=max_new_tokens,
        min_length=min_length,
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        no_repeat_ngram_size=4,
        pad_token_id=tokenizer.eos_token_id,
    )
    return config


def generate(model, encoded_prompt, generation_kwargs, processor=None):
    import torch
    from transformers import LogitsProcessorList

    kwargs = deepcopy(generation_kwargs)
    if processor is not None:
        kwargs["logits_processor"] = LogitsProcessorList([processor])
    with torch.inference_mode():
        output = model.generate(**encoded_prompt, **kwargs)
    return output[0].detach().cpu().tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=Path, required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--algorithm", choices=sorted(SPECS), required=True)
    parser.add_argument("--sample_start", type=int, default=0)
    parser.add_argument("--n_samples", type=int, default=40)
    parser.add_argument("--n_seed_runs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--min_length", type=int, default=210)
    parser.add_argument("--progress_every", type=int, default=5)
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this audit")
    project_root = args.project_root.resolve()
    sys.path.insert(0, str(project_root))
    os.chdir(project_root)
    from watermark.auto_watermark import AutoWatermark

    dataset_path = args.dataset.resolve()
    dataset = load_json(dataset_path)
    sample_ids = list(range(args.sample_start, args.sample_start + args.n_samples))
    if not sample_ids or sample_ids[-1] >= len(dataset):
        raise ValueError("Requested sample range is empty or exceeds the dataset")

    spec = SPECS[args.algorithm]
    algorithm_dir = args.output_dir.resolve() / args.algorithm
    algorithm_dir.mkdir(parents=True, exist_ok=True)
    output_path = algorithm_dir / "noop_pairs.jsonl"
    completed = {
        (int(row["sample_id"]), int(row["seed_run"]))
        for row in read_jsonl(output_path)
        if row.get("status") == "ok"
    }

    algorithm_config = load_json(project_root / "config" / spec["config"])
    algorithm_config.update(spec["neutral"])
    config_path = algorithm_dir / "noop_config.json"
    atomic_json(config_path, algorithm_config)

    decoding = {
        "max_new_tokens": args.max_new_tokens,
        "min_length": args.min_length,
        "do_sample": True,
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
        "no_repeat_ngram_size": 4,
    }
    atomic_json(
        algorithm_dir / "manifest.json",
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "audit": "paired deterministic no-op generation path",
            "algorithm": args.algorithm,
            "implementation": spec["load_name"],
            "neutralization": spec["neutral"],
            "dipmark_semantics": (
                "Execute keyed permutation and alpha=0.14 reweighting, record the "
                "counterfactual logits, then return the original logits."
                if args.algorithm == "DiPmark"
                else None
            ),
            "model_path": args.model_path,
            "dataset": str(dataset_path),
            "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
            "sample_ids": [sample_ids[0], sample_ids[-1]],
            "n_samples": len(sample_ids),
            "n_seed_runs": args.n_seed_runs,
            "seed_formula": "base + sample_id*101 + seed_run",
            "decoding": decoding,
            "pair_order": "alternated by (sample_id + seed_run) parity",
            "acceptance": {
                "all_pairs_token_exact": True,
                "all_processor_returns_logit_exact": True,
                "processor_called_each_pair": True,
                "dipmark_counterfactual_changed_each_pair": args.algorithm == "DiPmark",
            },
        },
    )

    transformers_config = load_transformers_config(
        args.model_path, args.max_new_tokens, args.min_length
    )
    wm = AutoWatermark.load(
        spec["load_name"],
        algorithm_config=str(config_path),
        transformers_config=transformers_config,
    )
    audited_processor = AuditedNoOpProcessor(args.algorithm, wm.logits_processor)
    model = transformers_config.model
    tokenizer = transformers_config.tokenizer
    generation_kwargs = transformers_config.gen_kwargs

    for position, sample_id in enumerate(sample_ids, 1):
        prompt = dataset[sample_id]["prompt"]
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to("cuda")
        prompt_length = int(encoded["input_ids"].shape[-1])
        for seed_run in range(args.n_seed_runs):
            if (sample_id, seed_run) in completed:
                continue
            run_seed = args.seed + sample_id * 101 + seed_run
            audited_processor.reset()
            record: dict[str, Any] = {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "status": "ok",
                "algorithm": args.algorithm,
                "sample_id": sample_id,
                "seed_run": seed_run,
                "seed": run_seed,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "prompt_token_length": prompt_length,
                "execution_order": "noop_then_standard" if (sample_id + seed_run) % 2 else "standard_then_noop",
            }
            try:
                if record["execution_order"] == "standard_then_noop":
                    set_seed(run_seed)
                    standard_ids = generate(model, encoded, generation_kwargs)
                    set_seed(run_seed)
                    noop_ids = generate(model, encoded, generation_kwargs, audited_processor)
                else:
                    set_seed(run_seed)
                    noop_ids = generate(model, encoded, generation_kwargs, audited_processor)
                    set_seed(run_seed)
                    standard_ids = generate(model, encoded, generation_kwargs)

                standard_continuation = standard_ids[prompt_length:]
                noop_continuation = noop_ids[prompt_length:]
                standard_text = tokenizer.decode(standard_continuation, skip_special_tokens=True)
                noop_text = tokenizer.decode(noop_continuation, skip_special_tokens=True)
                record.update(
                    {
                        "standard_continuation_ids": standard_continuation,
                        "noop_continuation_ids": noop_continuation,
                        "standard_token_length": len(standard_continuation),
                        "noop_token_length": len(noop_continuation),
                        "token_ids_exact": standard_continuation == noop_continuation,
                        "decoded_text_exact": standard_text == noop_text,
                        "first_token_mismatch": first_mismatch(
                            standard_continuation, noop_continuation
                        ),
                        "processor": audited_processor.evidence(),
                    }
                )
            except Exception as exc:
                record.update({"status": "error", "error": repr(exc)})
            append_jsonl(output_path, record)
            if record["status"] == "ok":
                completed.add((sample_id, seed_run))

        if position % args.progress_every == 0 or position == len(sample_ids):
            print(f"[{args.algorithm}] {position}/{len(sample_ids)} prompts", flush=True)

    rows = read_jsonl(output_path)
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    summary = {
        "algorithm": args.algorithm,
        "expected_pairs": len(sample_ids) * args.n_seed_runs,
        "rows": len(rows),
        "ok_pairs": len(ok_rows),
        "error_pairs": sum(row.get("status") != "ok" for row in rows),
        "token_exact_pairs": sum(bool(row.get("token_ids_exact")) for row in ok_rows),
        "text_exact_pairs": sum(bool(row.get("decoded_text_exact")) for row in ok_rows),
        "processor_exact_pairs": sum(
            bool(row.get("processor", {}).get("returned_logits_exact_all_steps"))
            for row in ok_rows
        ),
        "processor_called_pairs": sum(
            int(row.get("processor", {}).get("calls", 0)) > 0 for row in ok_rows
        ),
        "total_processor_calls": sum(
            int(row.get("processor", {}).get("calls", 0)) for row in ok_rows
        ),
        "max_returned_abs_finite_diff": max(
            (float(row["processor"]["returned_max_abs_finite_diff"]) for row in ok_rows),
            default=None,
        ),
        "dipmark_counterfactual_changed_pairs": sum(
            int(row.get("processor", {}).get("counterfactual_changed_calls", 0)) > 0
            for row in ok_rows
        ),
        "dipmark_counterfactual_max_abs_finite_diff": max(
            (
                float(row["processor"]["counterfactual_max_abs_finite_diff"])
                for row in ok_rows
            ),
            default=None,
        ),
    }
    summary["pass"] = (
        summary["ok_pairs"] == summary["expected_pairs"]
        and summary["error_pairs"] == 0
        and summary["token_exact_pairs"] == summary["expected_pairs"]
        and summary["text_exact_pairs"] == summary["expected_pairs"]
        and summary["processor_exact_pairs"] == summary["expected_pairs"]
        and summary["processor_called_pairs"] == summary["expected_pairs"]
        and (
            args.algorithm != "DiPmark"
            or summary["dipmark_counterfactual_changed_pairs"] == summary["expected_pairs"]
        )
    )
    atomic_json(algorithm_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
