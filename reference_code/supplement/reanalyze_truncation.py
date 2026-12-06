#!assets/env python3
"""Formal prompt-level inference for the existing decoding truncation sweep."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def bootstrap(values: np.ndarray, rng: np.random.Generator, n_bootstrap: int) -> np.ndarray:
    output = np.empty(n_bootstrap, dtype=float)
    for start in range(0, n_bootstrap, 1000):
        size = min(1000, n_bootstrap - start)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        output[start:start + size] = values[indices].mean(axis=1)
    return output


def sign_flip(values: np.ndarray, rng: np.random.Generator, n_permutations: int) -> float:
    observed = abs(float(values.mean()))
    extreme = 0
    for start in range(0, n_permutations, 5000):
        size = min(5000, n_permutations - start)
        signs = rng.integers(0, 2, size=(size, len(values)), dtype=np.int8) * 2 - 1
        extreme += int(np.count_nonzero(np.abs(signs @ values / len(values)) >= observed))
    return (extreme + 1.0) / (n_permutations + 1.0)


def holm(values: list[float]) -> list[float]:
    order = np.argsort(values)
    output = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        output[index] = min(1.0, running)
    return output.tolist()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--n_bootstrap", type=int, default=20000)
    parser.add_argument("--n_permutations", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument("--sesoi", nargs="+", type=float, default=[0.005, 0.01, 0.02])
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = load_json(args.source_dir / "results.json")
    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, Any]] = []
    prompt_rows: list[dict[str, Any]] = []
    for algorithm, by_setting in results["algorithms"].items():
        for setting, source_result in by_setting.items():
            text_rows = load_json(args.source_dir / Path(source_result["texts_file"]).name)
            baseline = load_json(args.source_dir / f"uw_baseline_{setting}.json")
            uu = np.asarray(baseline["pairwise_j_uu"], dtype=float)
            wu = np.asarray([float(row["j_wu"]) for row in text_rows], dtype=float)
            if len(wu) != 200 or len(uu) != 200:
                raise ValueError(f"Incomplete cell: {algorithm}/{setting}")
            effects = wu - uu
            boot = bootstrap(effects, rng, args.n_bootstrap)
            ci90 = np.percentile(boot, [5, 95])
            ci95 = np.percentile(boot, [2.5, 97.5])
            row = {
                "algorithm": algorithm,
                "setting": setting,
                "top_k": source_result["setting"].get("top_k"),
                "top_p": source_result["setting"].get("top_p"),
                "n": len(effects),
                "delta_j_mean": float(effects.mean()),
                "delta_j_sd": float(effects.std(ddof=1)),
                "ci90_lower": float(ci90[0]),
                "ci90_upper": float(ci90[1]),
                "ci95_lower": float(ci95[0]),
                "ci95_upper": float(ci95[1]),
                "p_sign_flip": sign_flip(effects, rng, args.n_permutations),
                "p_holm_algorithm4": None,
                "p_holm_all12": None,
                "auroc": float(source_result["detection"]["auroc"]),
                "estimator": "J(W, paired U) - mean pairwise J(U_i,U_j), five U runs",
            }
            for margin in args.sesoi:
                row[f"equivalent_{margin}"] = bool(ci90[0] > -margin and ci90[1] < margin)
            rows.append(row)
            for sample_id, (effect, jw, ju) in enumerate(zip(effects, wu, uu)):
                prompt_rows.append(
                    {
                        "algorithm": algorithm,
                        "setting": setting,
                        "sample_id": sample_id,
                        "j_wu_paired": float(jw),
                        "j_uu_five_run_pairwise_mean": float(ju),
                        "delta_j": float(effect),
                    }
                )
    for algorithm in sorted({row["algorithm"] for row in rows}):
        indices = [index for index, row in enumerate(rows) if row["algorithm"] == algorithm]
        adjusted = holm([float(rows[index]["p_sign_flip"]) for index in indices])
        for index, value in zip(indices, adjusted):
            rows[index]["p_holm_algorithm4"] = value
    all_adjusted = holm([float(row["p_sign_flip"]) for row in rows])
    for row, value in zip(rows, all_adjusted):
        row["p_holm_all12"] = value
    write_csv(args.out_dir / "truncation_formal_cells.csv", rows)
    write_csv(args.out_dir / "truncation_prompt_effects.csv", prompt_rows)
    with (args.out_dir / "truncation_formal_analysis.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "source": str(args.source_dir.resolve()),
                "n_bootstrap": args.n_bootstrap,
                "n_permutations": args.n_permutations,
                "estimator_limit": (
                    "Five U texts were not saved. The formal reanalysis retains the source paired-W/U "
                    "term and subtracts the stored five-run prompt-level U/U mean."
                ),
                "cells": rows,
            },
            handle,
            indent=2,
        )
    for row in rows:
        print(
            f"{row['algorithm']:8s} {row['setting']:13s} {row['delta_j_mean']:+.6f} "
            f"95%[{row['ci95_lower']:+.6f},{row['ci95_upper']:+.6f}] "
            f"Holm12={row['p_holm_all12']:.6g} eq.01={row['equivalent_0.01']}"
        )


if __name__ == "__main__":
    main()
