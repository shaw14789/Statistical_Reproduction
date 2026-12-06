#!assets/env python3
"""Quantify how choosing one U trajectory changes watermark conclusions."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np


ALGORITHMS = ("KGW", "SWEET", "DiPmark", "ExpEdit")
FILENAMES = {
    "KGW": "KGW_samples.json",
    "SWEET": "SWEET_samples.json",
    "DiPmark": "DiPmark_samples.json",
    "ExpEdit": "EXPEdit_samples.json",
}


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def words(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.lower()))


def jaccard(left: str, right: str) -> float:
    a, b = words(left), words(right)
    return len(a & b) / len(a | b) if a or b else 0.0


def bootstrap(values: np.ndarray, rng: np.random.Generator, count: int) -> np.ndarray:
    output = np.empty(count, dtype=float)
    for start in range(0, count, 1000):
        size = min(1000, count - start)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        output[start : start + size] = values[indices].mean(axis=1)
    return output


def classify(ci90: tuple[float, float], ci95: tuple[float, float], margin: float) -> str:
    if ci90[0] > -margin and ci90[1] < margin:
        return f"equivalent_{margin:g}"
    if ci95[0] > 0:
        return "positive"
    if ci95[1] < 0:
        return "negative"
    return "inconclusive"


def summarize(
    algorithm: str,
    label: str,
    values: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int,
) -> dict[str, Any]:
    boot = bootstrap(values, rng, n_bootstrap)
    ci90_values = np.quantile(boot, [0.05, 0.95])
    ci95_values = np.quantile(boot, [0.025, 0.975])
    ci90 = (float(ci90_values[0]), float(ci90_values[1]))
    ci95 = (float(ci95_values[0]), float(ci95_values[1]))
    return {
        "algorithm": algorithm,
        "baseline": label,
        "mean_delta_j": float(values.mean()),
        "ci90_lower": ci90[0],
        "ci90_upper": ci90[1],
        "ci95_lower": ci95[0],
        "ci95_upper": ci95[1],
        "decision_at_0.005": classify(ci90, ci95, 0.005),
        "decision_at_0.01": classify(ci90, ci95, 0.01),
    }


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation_dir", type=Path, required=True)
    parser.add_argument("--standard_u_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--sample_start", type=int, default=40)
    parser.add_argument("--n_samples", type=int, default=160)
    parser.add_argument("--n_u_runs", type=int, default=5)
    parser.add_argument("--n_bootstrap", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261013)
    args = parser.parse_args()

    sample_ids = list(range(args.sample_start, args.sample_start + args.n_samples))
    u_runs = []
    for run_index in range(args.n_u_runs):
        rows = load_json(args.standard_u_dir / f"run_{run_index}.json")
        u_runs.append([str(rows[sample_id]["uw_output"]).strip() for sample_id in sample_ids])

    all_rows: list[dict[str, Any]] = []
    decision_changes: dict[str, Any] = {}
    rng = np.random.default_rng(args.seed)
    for algorithm in ALGORITHMS:
        w_rows = load_json(args.generation_dir / FILENAMES[algorithm])
        if len(w_rows) != len(sample_ids):
            raise ValueError(f"Expected {len(sample_ids)} {algorithm} rows, found {len(w_rows)}")
        w_texts = [str(row["w_output"]).strip() for row in w_rows]
        uu = np.asarray([
            np.mean([
                jaccard(u_runs[a][index], u_runs[b][index])
                for a, b in itertools.combinations(range(args.n_u_runs), 2)
            ])
            for index in range(len(sample_ids))
        ])
        single_matrix = np.column_stack([
            np.asarray([jaccard(w_texts[index], run[index]) for index in range(len(sample_ids))]) - uu
            for run in u_runs
        ])
        algorithm_rows = []
        for run_index in range(args.n_u_runs):
            row = summarize(
                algorithm,
                f"single_u_run_{run_index}",
                single_matrix[:, run_index],
                rng,
                args.n_bootstrap,
            )
            all_rows.append(row)
            algorithm_rows.append(row)
        repeated = summarize(
            algorithm,
            "mean_of_5_u",
            single_matrix.mean(axis=1),
            rng,
            args.n_bootstrap,
        )
        all_rows.append(repeated)
        decision_changes[algorithm] = {
            "single_u_mean_range": [
                float(single_matrix.mean(axis=0).min()),
                float(single_matrix.mean(axis=0).max()),
            ],
            "single_u_decisions_0.005": [row["decision_at_0.005"] for row in algorithm_rows],
            "single_u_decisions_0.01": [row["decision_at_0.01"] for row in algorithm_rows],
            "n_distinct_single_u_decisions_0.005": len({row["decision_at_0.005"] for row in algorithm_rows}),
            "n_distinct_single_u_decisions_0.01": len({row["decision_at_0.01"] for row in algorithm_rows}),
            "repeated_u_decision_0.005": repeated["decision_at_0.005"],
            "repeated_u_decision_0.01": repeated["decision_at_0.01"],
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "single_u_sensitivity.csv", all_rows)
    payload = {
        "design": {
            "sample_ids": [sample_ids[0], sample_ids[-1]],
            "n_prompts": len(sample_ids),
            "n_u_runs": args.n_u_runs,
            "single_u_estimand": "J(W,U_r) - mean_pairwise_J(U_i,U_j)",
            "repeated_u_estimand": "mean_r J(W,U_r) - mean_pairwise_J(U_i,U_j)",
            "inference": "prompt bootstrap; equivalence uses 90% CI",
        },
        "decision_changes": decision_changes,
        "rows": all_rows,
    }
    atomic_json(args.out_dir / "single_u_sensitivity.json", payload)
    print(json.dumps(decision_changes, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
