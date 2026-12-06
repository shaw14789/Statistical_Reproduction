#!assets/env python3
"""Analyze paired P8 generation throughput benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("ExpEdit", "PF"), required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20261019)
    args = parser.parse_args()

    rows = []
    for path in sorted(args.input_dir.glob("worker_*.jsonl")):
        rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    failures = [row for row in rows if row.get("status") != "ok"]
    index = {(int(row["sample_id"]), row["design"]): row for row in rows if row.get("status") == "ok"}
    sample_ids = sorted({sample_id for sample_id, _ in index})
    if failures or len(index) != 40 or len(sample_ids) != 20:
        raise ValueError(
            f"Incomplete benchmark: unique={len(index)}, prompts={len(sample_ids)}, failures={len(failures)}"
        )
    old = np.asarray([index[(sample_id, "old")]["tokens_per_second"] for sample_id in sample_ids])
    new = np.asarray([index[(sample_id, "new")]["tokens_per_second"] for sample_id in sample_ids])
    paired = new - old
    relative = new / old - 1.0
    rng = np.random.default_rng(args.seed)
    sampled = rng.integers(0, len(paired), size=(args.bootstrap, len(paired)))
    paired_boot = paired[sampled].mean(axis=1)
    relative_boot = relative[sampled].mean(axis=1)
    payload = {
        "algorithm": args.algorithm,
        "audit": {"records": len(index), "prompts": len(sample_ids), "failures": len(failures)},
        "old_tokens_per_second_mean": float(old.mean()),
        "new_tokens_per_second_mean": float(new.mean()),
        "paired_change_tokens_per_second": float(paired.mean()),
        "paired_change_ci95": [float(value) for value in np.quantile(paired_boot, (0.025, 0.975))],
        "relative_throughput_change": float(relative.mean()),
        "relative_change_ci95": [float(value) for value in np.quantile(relative_boot, (0.025, 0.975))],
        "interpretation": "Positive changes favor the redesigned W path; CUDA-synchronized paired end-to-end generation after warm-up.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
