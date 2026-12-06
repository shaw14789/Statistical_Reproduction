#!assets/env python3
"""Verify that a zero-bias Unigram processor is token-identical to standard U."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temporary, path)


def set_seed(seed: int) -> None:
    import torch
    from transformers import set_seed as transformers_set_seed

    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    transformers_set_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--markllm_root", type=Path, required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--n_samples", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20261013)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

    sys.path.insert(0, str(args.markllm_root.resolve()))
    os.chdir(args.markllm_root)
    from utils.transformers_config import TransformersConfig
    from watermark.auto_watermark import AutoWatermark

    with args.dataset.open(encoding="utf-8") as handle:
        dataset = json.load(handle)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": True,
        "temperature": 1.0,
        "no_repeat_ngram_size": 4,
        "pad_token_id": tokenizer.eos_token_id,
    }
    tc = TransformersConfig(
        model=model,
        tokenizer=tokenizer,
        vocab_size=int(model.config.vocab_size),
        device="cuda",
        **generation_kwargs,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "Unigram_delta_0.json"
    atomic_json(
        config_path,
        {
            "algorithm_name": "Unigram",
            "gamma": 0.5,
            "delta": 0.0,
            "hash_key": 15485863,
            "z_threshold": 4.0,
        },
    )
    watermark = AutoWatermark.load(
        "Unigram", algorithm_config=str(config_path), transformers_config=tc
    )

    records = []
    for sample_id in range(args.n_samples):
        prompt = dataset[sample_id]["prompt"]
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(model.device)
        run_seed = args.seed + sample_id
        set_seed(run_seed)
        with torch.inference_mode():
            standard_ids = model.generate(**encoded, **generation_kwargs)
        set_seed(run_seed)
        with torch.inference_mode():
            noop_ids = model.generate(
                **encoded,
                logits_processor=LogitsProcessorList([watermark.logits_processor]),
                **generation_kwargs,
            )
        identical = bool(torch.equal(standard_ids, noop_ids))
        records.append(
            {
                "sample_id": sample_id,
                "seed": run_seed,
                "identical_token_ids": identical,
                "standard_length": int(standard_ids.shape[1]),
                "noop_length": int(noop_ids.shape[1]),
                "first_mismatch": next(
                    (
                        index
                        for index, (left, right) in enumerate(
                            zip(standard_ids[0].tolist(), noop_ids[0].tolist())
                        )
                        if left != right
                    ),
                    None,
                ),
            }
        )
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "Unigram",
        "audit": "delta=0 logits-processor path versus no logits processor",
        "n": len(records),
        "all_identical": all(row["identical_token_ids"] for row in records),
        "vocab_size": int(model.config.vocab_size),
        "records": records,
    }
    atomic_json(args.output_dir / "unigram_noop_audit.json", result)
    print(json.dumps(result, indent=2))
    if not result["all_identical"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
