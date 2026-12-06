#!assets/env python3
"""Analyze the contemporaneous blocked ExpEdit decoder decomposition."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


CONDITIONS = (
    "standard_categorical_fixed",
    "standard_historical_policy",
    "random_exponential_full",
    "random_exponential_topk12",
    "keyed_exponential_topk12",
)
CONTRASTS = (
    ("selector_sanity", "random_exponential_full", "standard_categorical_fixed"),
    ("historical_policy_increment", "standard_historical_policy", "standard_categorical_fixed"),
    ("candidate_support_increment", "random_exponential_topk12", "random_exponential_full"),
    ("keyed_increment", "keyed_exponential_topk12", "random_exponential_topk12"),
    ("historical_total", "keyed_exponential_topk12", "standard_historical_policy"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(
            "assets/p6_expedit_contemporaneous_blocked"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "assets/p6_expedit_contemporaneous_blocked_analysis"
        ),
    )
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=20_000)
    parser.add_argument("--permutations", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=20261014)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def words(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.casefold(), flags=re.UNICODE))


def jaccard(left: str, right: str) -> float:
    a, b = words(left), words(right)
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def within(texts: list[str]) -> float:
    return float(np.mean([jaccard(texts[a], texts[b]) for a, b in itertools.combinations(range(len(texts)), 2)]))


def cross(left: list[str], right: list[str]) -> float:
    return float(np.mean([jaccard(a, b) for a in left for b in right]))


def bootstrap(values: np.ndarray, rng: np.random.Generator, count: int) -> tuple[float, float, float, float]:
    estimates = np.empty(count, dtype=float)
    for start in range(0, count, 1000):
        size = min(1000, count - start)
        indexes = rng.integers(0, len(values), size=(size, len(values)))
        estimates[start : start + size] = values[indexes].mean(axis=1)
    ci90 = np.quantile(estimates, [0.05, 0.95])
    ci95 = np.quantile(estimates, [0.025, 0.975])
    return float(ci90[0]), float(ci90[1]), float(ci95[0]), float(ci95[1])


def sign_flip(values: np.ndarray, rng: np.random.Generator, count: int) -> float:
    observed = abs(float(values.mean()))
    extreme = 0
    for start in range(0, count, 5000):
        size = min(5000, count - start)
        signs = rng.integers(0, 2, size=(size, len(values)), dtype=np.int8) * 2 - 1
        extreme += int(np.count_nonzero(np.abs(signs @ values / len(values)) >= observed))
    return (extreme + 1.0) / (count + 1.0)


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for block in range(args.blocks):
        records.extend(read_jsonl(args.input_dir / f"block_{block}.jsonl"))
    expected = args.blocks * 160 * len(CONDITIONS)
    successful = [row for row in records if row.get("status") == "ok"]
    keys = {(int(row["block_index"]), int(row["sample_id"]), row["condition"]) for row in successful}
    if len(successful) != expected or len(keys) != expected:
        raise ValueError(f"Expected {expected} complete unique records, found {len(successful)} / {len(keys)}")

    by_condition: dict[str, dict[int, list[dict[str, Any]]]] = {
        condition: {sample_id: [] for sample_id in range(40, 200)}
        for condition in CONDITIONS
    }
    for row in successful:
        by_condition[row["condition"]][int(row["sample_id"])].append(row)
    prompt_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(args.seed)
    for contrast, left, reference in CONTRASTS:
        effects = []
        for sample_id in range(40, 200):
            left_texts = [row["text"] for row in by_condition[left][sample_id]]
            reference_texts = [row["text"] for row in by_condition[reference][sample_id]]
            value = cross(left_texts, reference_texts) - within(reference_texts)
            effects.append(value)
            prompt_rows.append(
                {
                    "sample_id": sample_id,
                    "contrast": contrast,
                    "left_condition": left,
                    "reference_condition": reference,
                    "delta_j": value,
                }
            )
        values = np.asarray(effects, dtype=float)
        ci90_low, ci90_high, ci95_low, ci95_high = bootstrap(values, rng, args.bootstrap)
        summary_rows.append(
            {
                "contrast": contrast,
                "left_condition": left,
                "reference_condition": reference,
                "n_prompts": len(values),
                "mean_delta_j": float(values.mean()),
                "sd": float(values.std(ddof=1)),
                "ci90_lower": ci90_low,
                "ci90_upper": ci90_high,
                "ci95_lower": ci95_low,
                "ci95_upper": ci95_high,
                "p_sign_flip": sign_flip(values, rng, args.permutations),
                "p_holm_all5": None,
                "equivalent_0.005": bool(ci90_low > -0.005 and ci90_high < 0.005),
                "equivalent_0.01": bool(ci90_low > -0.01 and ci90_high < 0.01),
                "minimum_supported_margin": max(abs(ci90_low), abs(ci90_high)),
            }
        )
    adjusted = holm([float(row["p_sign_flip"]) for row in summary_rows])
    for row, value in zip(summary_rows, adjusted):
        row["p_holm_all5"] = value

    stopping_rows = []
    for condition in CONDITIONS:
        rows = [row for sample_rows in by_condition[condition].values() for row in sample_rows]
        stopping_rows.append(
            {
                "condition": condition,
                "n_records": len(rows),
                "mean_generated_tokens": float(np.mean([row["generated_token_count"] for row in rows])),
                "eos_stops": sum(row["stopping_reason"] == "eos" for row in rows),
                "maximum_budget_stops": sum(row["stopping_reason"] == "maximum_budget" for row in rows),
                "records_selecting_eos_at_least_once": sum(bool(row["eos_selected_positions"]) for row in rows),
                "errors": 0,
            }
        )

    write_csv(args.output_dir / "blocked_prompt_effects.csv", prompt_rows)
    write_csv(args.output_dir / "blocked_delta_j_summary.csv", summary_rows)
    write_csv(args.output_dir / "blocked_stopping_summary.csv", stopping_rows)
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_class": "E2 prospectively locked contemporaneous blocked rerun",
        "audit": {
            "expected_records": expected,
            "successful_records": len(successful),
            "unique_records": len(keys),
            "failed_records": len(records) - len(successful),
        },
        "statistical_unit": "prompt",
        "summaries": summary_rows,
        "stopping": stopping_rows,
    }
    (args.output_dir / "blocked_analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
