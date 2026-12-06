#!assets/env python3
"""Paired end-to-end generation benchmark for original and redesigned W paths."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from generate_adaptive_closed_loop import (
    expedit_specs,
    generate_expedit,
    generate_pf,
    pf_specs,
)


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()


def load_completed(path: Path) -> set[tuple[int, str]]:
    if not path.exists():
        return set()
    return {
        (int(row["sample_id"]), str(row["design"]))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in [json.loads(line)]
        if row.get("status") == "ok"
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("ExpEdit", "PF"), required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-index", type=int, required=True)
    parser.add_argument("--n-workers", type=int, default=2)
    parser.add_argument("--sample-start", type=int, default=0)
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--base-seed", type=int, default=20261030)
    parser.add_argument("--key", type=int, default=42)
    parser.add_argument("--pseudo-length", type=int, default=256)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    sample_ids = [
        sample_id
        for ordinal, sample_id in enumerate(
            range(args.sample_start, args.sample_start + args.n_samples)
        )
        if ordinal % args.n_workers == args.worker_index
    ]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map={"": 0},
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).eval()
    vocab_size = min(len(tokenizer), int(model.config.vocab_size))

    keyed_matrix = None
    if args.algorithm == "ExpEdit":
        sys.path.insert(0, str(args.project_root.resolve()))
        from watermark.exp_edit.mersenne import MersenneRNG

        rng = MersenneRNG(args.key)
        values = np.fromiter(
            (rng.rand() for _ in range(args.pseudo_length * vocab_size)),
            dtype=np.float32,
            count=args.pseudo_length * vocab_size,
        ).reshape(args.pseudo_length, vocab_size)
        keyed_matrix = torch.from_numpy(values).to(model.device)
        all_specs = expedit_specs([0.90])
        designs = {
            "old": next(spec for spec in all_specs if spec["name"] == "fixed_w_topk12"),
            "new": next(spec for spec in all_specs if spec["name"] == "adaptive_w_mass090"),
        }
    else:
        all_specs = pf_specs([1.50])
        designs = {
            "old": next(spec for spec in all_specs if spec["name"] == "full_w"),
            "new": next(spec for spec in all_specs if spec["name"] == "gated_w_h150"),
        }

    def generate(prompt: str, spec: dict, seed: int) -> dict:
        if args.algorithm == "ExpEdit":
            return generate_expedit(
                model,
                tokenizer,
                prompt,
                [spec],
                seed,
                vocab_size,
                keyed_matrix,
                args.pseudo_length,
                args.max_new_tokens,
                1,
                0,
            )[0]
        return generate_pf(
            model,
            tokenizer,
            prompt,
            [spec],
            seed,
            vocab_size,
            args.key,
            8,
            0.40,
            0.95,
            args.max_new_tokens,
        )[0]

    # Warm both paths before timing. The warm-up prompt is not part of the result.
    warm_prompt = str(dataset[-1]["prompt"])
    for design in ("old", "new"):
        generate(warm_prompt, designs[design], args.base_seed - 1)

    completed = load_completed(args.output)
    for sample_id in sample_ids:
        prompt = str(dataset[sample_id]["prompt"])
        order = ("old", "new") if sample_id % 2 == 0 else ("new", "old")
        for design in order:
            if (sample_id, design) in completed:
                continue
            torch.cuda.synchronize()
            started = time.perf_counter()
            try:
                result = generate(prompt, designs[design], args.base_seed + sample_id)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                tokens = int(result["generated_token_count"])
                record = {
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "status": "ok",
                    "algorithm": args.algorithm,
                    "worker_index": args.worker_index,
                    "sample_id": sample_id,
                    "design": design,
                    "condition": result["condition"],
                    "generation_seed": args.base_seed + sample_id,
                    "generated_token_count": tokens,
                    "elapsed_seconds": elapsed,
                    "tokens_per_second": tokens / elapsed,
                    "order": order.index(design),
                }
            except Exception as exc:
                torch.cuda.synchronize()
                record = {
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "status": "error",
                    "algorithm": args.algorithm,
                    "worker_index": args.worker_index,
                    "sample_id": sample_id,
                    "design": design,
                    "error": repr(exc),
                }
            append_jsonl(args.output, record)
            print(
                f"{args.algorithm} worker={args.worker_index} sample={sample_id} "
                f"design={design} status={record['status']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
