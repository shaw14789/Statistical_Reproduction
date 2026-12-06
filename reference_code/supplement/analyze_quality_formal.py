#!assets/env python3
"""Add multiplicity-controlled prompt-level tests to the P0 quality endpoints."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ALGORITHMS = ("KGW", "SWEET", "DiPmark", "ExpEdit")
METRICS = ("rouge_l", "nll")


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        candidate = (count - rank) * p_values[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def sign_flip_pvalue(
    values: np.ndarray,
    rng: np.random.Generator,
    n_permutations: int,
    chunk_size: int = 5000,
) -> float:
    observed = abs(float(values.mean()))
    extreme = 0
    completed = 0
    while completed < n_permutations:
        size = min(chunk_size, n_permutations - completed)
        signs = rng.integers(0, 2, size=(size, len(values)), dtype=np.int8)
        signs = signs * 2 - 1
        permuted = np.abs(signs @ values / len(values))
        extreme += int(np.count_nonzero(permuted >= observed))
        completed += size
    return (extreme + 1.0) / (n_permutations + 1.0)


def read_prompt_effects(path: Path) -> dict[tuple[str, str], np.ndarray]:
    grouped: dict[tuple[str, str], list[float]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["algorithm"], row["metric"])
            grouped.setdefault(key, []).append(float(row["multi_u_effect"]))
    result = {key: np.asarray(values, dtype=float) for key, values in grouped.items()}
    expected = {(algorithm, metric) for metric in METRICS for algorithm in ALGORITHMS}
    if set(result) != expected:
        raise ValueError(f"Unexpected algorithm/metric cells: {sorted(result)}")
    if any(len(values) != 160 for values in result.values()):
        raise ValueError("Every quality cell must contain 160 prompt effects")
    return result


def read_intervals(path: Path) -> dict[tuple[str, str], tuple[float, float]]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return {
        (row["algorithm"], row["metric"]): (
            float(row["multi_u_effect"]["ci_lower"]),
            float(row["multi_u_effect"]["ci_upper"]),
        )
        for row in payload["summaries"]
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt_effects", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261004)
    parser.add_argument("--n_permutations", type=int, default=200000)
    args = parser.parse_args()

    effects = read_prompt_effects(args.prompt_effects)
    intervals = read_intervals(args.summary)
    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, object]] = []
    for metric in METRICS:
        for algorithm in ALGORITHMS:
            values = effects[(algorithm, metric)]
            mean = float(values.mean())
            sd = float(values.std(ddof=1))
            ci_lower, ci_upper = intervals[(algorithm, metric)]
            rows.append(
                {
                    "algorithm": algorithm,
                    "metric": metric,
                    "n": len(values),
                    "mean_effect": mean,
                    "sd_effect": sd,
                    "cohen_dz": mean / sd if sd else None,
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                    "p_sign_flip": sign_flip_pvalue(values, rng, args.n_permutations),
                    "p_holm_within_metric": None,
                    "p_holm_all_8": None,
                    "direction": (
                        "favorable" if (metric == "rouge_l" and mean > 0) or (metric == "nll" and mean < 0)
                        else "adverse"
                    ),
                }
            )

    for metric in METRICS:
        indices = [index for index, row in enumerate(rows) if row["metric"] == metric]
        adjusted = holm_adjust([float(rows[index]["p_sign_flip"]) for index in indices])
        for index, value in zip(indices, adjusted):
            rows[index]["p_holm_within_metric"] = value
    adjusted_all = holm_adjust([float(row["p_sign_flip"]) for row in rows])
    for row, value in zip(rows, adjusted_all):
        row["p_holm_all_8"] = value

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "quality_formal_tests.csv", rows)
    with (args.out_dir / "quality_formal_tests.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "seed": args.seed,
                "n_permutations": args.n_permutations,
                "test": "two-sided prompt-level sign-flip test of mean multi-U effect",
                "multiplicity": "Holm within each four-algorithm metric family and across all eight tests",
                "rows": rows,
            },
            handle,
            indent=2,
        )
    for row in rows:
        print(
            f"{row['algorithm']:8s} {row['metric']:7s} effect={row['mean_effect']:+.6f} "
            f"p={row['p_sign_flip']:.6g} Holm(metric)={row['p_holm_within_metric']:.6g} "
            f"Holm(all)={row['p_holm_all_8']:.6g}"
        )


if __name__ == "__main__":
    main()
