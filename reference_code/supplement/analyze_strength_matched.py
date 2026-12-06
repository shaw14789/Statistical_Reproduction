#!assets/env python3
"""Strict paired statistics for the detection-strength-matched heldout study."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


DEFAULT_DIRS = {
    "KGW": "KGW",
    "SWEET": "SWEET",
    "DiPmark": "DiPmark",
    "ExpEdit": "ExpEdit",
}


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temporary, path)


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator, n_bootstrap: int) -> np.ndarray:
    n = len(values)
    output = np.empty(n_bootstrap, dtype=float)
    chunk_size = 2000
    for start in range(0, n_bootstrap, chunk_size):
        stop = min(start + chunk_size, n_bootstrap)
        indexes = rng.integers(0, n, size=(stop - start, n))
        output[start:stop] = values[indexes].mean(axis=1)
    return output


def sign_flip_pvalue(values: np.ndarray, rng: np.random.Generator, n_permutations: int) -> float:
    observed = abs(float(values.mean()))
    extreme = 0
    completed = 0
    chunk_size = 5000
    while completed < n_permutations:
        count = min(chunk_size, n_permutations - completed)
        signs = rng.integers(0, 2, size=(count, len(values)), dtype=np.int8) * 2 - 1
        permuted = np.abs((signs * values).mean(axis=1))
        extreme += int(np.sum(permuted >= observed - 1e-15))
        completed += count
    return (extreme + 1) / (n_permutations + 1)


def holm_adjust(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=float)
    running = 0.0
    total = len(pvalues)
    for rank, index in enumerate(order):
        candidate = min(1.0, (total - rank) * pvalues[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted.tolist()


def tost(values: np.ndarray, margin: float) -> dict[str, float | bool]:
    n = len(values)
    mean = float(values.mean())
    standard_error = float(values.std(ddof=1) / math.sqrt(n))
    if standard_error == 0:
        p_lower = 0.0 if mean > -margin else 1.0
        p_upper = 0.0 if mean < margin else 1.0
    else:
        t_lower = (mean + margin) / standard_error
        t_upper = (mean - margin) / standard_error
        p_lower = float(stats.t.sf(t_lower, df=n - 1))
        p_upper = float(stats.t.cdf(t_upper, df=n - 1))
    return {
        "margin": margin,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": max(p_lower, p_upper),
        "equivalent_alpha_0_05": bool(max(p_lower, p_upper) < 0.05),
    }


def summarize_values(
    values: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int,
    n_permutations: int,
) -> dict[str, Any]:
    bootstrap = bootstrap_mean(values, rng, n_bootstrap)
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)),
        "ci90": [float(np.quantile(bootstrap, 0.05)), float(np.quantile(bootstrap, 0.95))],
        "ci95": [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))],
        "permutation_p_two_sided": sign_flip_pvalue(values, rng, n_permutations),
        "tost": [tost(values, margin) for margin in (0.005, 0.01, 0.02)],
    }


def load_algorithm(directory: Path) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    manifest = read_json(directory / "manifest.json")
    rows = {
        int(row["sample_id"]): row
        for row in read_jsonl(directory / "watermarked_strengths.jsonl")
        if row.get("status") == "ok"
    }
    return manifest, rows


def write_algorithm_csv(path: Path, results: list[dict[str, Any]]) -> None:
    fields = [
        "algorithm",
        "strength",
        "n",
        "heldout_auroc",
        "heldout_fpr",
        "heldout_tpr",
        "fixed_threshold",
        "delta_j_mean",
        "delta_j_ci90_lower",
        "delta_j_ci90_upper",
        "delta_j_ci95_lower",
        "delta_j_ci95_upper",
        "permutation_p",
        "holm_p",
        "equivalent_0.005",
        "equivalent_0.01",
        "equivalent_0.02",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            summary = result["delta_j"]
            writer.writerow(
                {
                    "algorithm": result["algorithm"],
                    "strength": result["strength"],
                    "n": summary["n"],
                    "heldout_auroc": result["detection"]["auroc"],
                    "heldout_fpr": result["detection"]["observed_fpr"],
                    "heldout_tpr": result["detection"]["tpr_at_target_fpr"],
                    "fixed_threshold": result["detection"]["roc_threshold"],
                    "delta_j_mean": summary["mean"],
                    "delta_j_ci90_lower": summary["ci90"][0],
                    "delta_j_ci90_upper": summary["ci90"][1],
                    "delta_j_ci95_lower": summary["ci95"][0],
                    "delta_j_ci95_upper": summary["ci95"][1],
                    "permutation_p": summary["permutation_p_two_sided"],
                    "holm_p": summary["holm_p"],
                    "equivalent_0.005": summary["tost"][0]["equivalent_alpha_0_05"],
                    "equivalent_0.01": summary["tost"][1]["equivalent_alpha_0_05"],
                    "equivalent_0.02": summary["tost"][2]["equivalent_alpha_0_05"],
                }
            )


def write_contrast_csv(path: Path, results: list[dict[str, Any]]) -> None:
    fields = [
        "algorithm_a",
        "algorithm_b",
        "n",
        "mean_a_minus_b",
        "ci95_lower",
        "ci95_upper",
        "permutation_p",
        "holm_p",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            summary = result["difference"]
            writer.writerow(
                {
                    "algorithm_a": result["algorithm_a"],
                    "algorithm_b": result["algorithm_b"],
                    "n": summary["n"],
                    "mean_a_minus_b": summary["mean"],
                    "ci95_lower": summary["ci95"][0],
                    "ci95_upper": summary["ci95"][1],
                    "permutation_p": summary["permutation_p_two_sided"],
                    "holm_p": summary["holm_p"],
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--heldout_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--n_bootstrap", type=int, default=20000)
    parser.add_argument("--n_permutations", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20261004)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    loaded = {}
    for algorithm, subdirectory in DEFAULT_DIRS.items():
        directory = args.heldout_root / subdirectory
        manifest, rows = load_algorithm(directory)
        summary_json = read_json(directory / "summary.json")
        detection = summary_json["results"][0]
        loaded[algorithm] = {"manifest": manifest, "rows": rows, "detection": detection}

    common_ids = sorted(set.intersection(*(set(item["rows"]) for item in loaded.values())))
    expected_ids = list(range(40, 200))
    if common_ids != expected_ids:
        missing = sorted(set(expected_ids) - set(common_ids))
        raise ValueError(f"Expected heldout IDs 40..199; missing={missing[:10]}, common_n={len(common_ids)}")

    rng = np.random.default_rng(args.seed)
    algorithm_results = []
    delta_by_algorithm = {}
    for algorithm, item in loaded.items():
        values = np.asarray([float(item["rows"][sample_id]["delta_j"]) for sample_id in common_ids])
        delta_by_algorithm[algorithm] = values
        summary = summarize_values(values, rng, args.n_bootstrap, args.n_permutations)
        algorithm_results.append(
            {
                "algorithm": algorithm,
                "strength": item["detection"]["strength"],
                "detection": {
                    key: item["detection"][key]
                    for key in ("auroc", "observed_fpr", "tpr_at_target_fpr", "roc_threshold")
                },
                "delta_j": summary,
            }
        )

    adjusted = holm_adjust([result["delta_j"]["permutation_p_two_sided"] for result in algorithm_results])
    for result, adjusted_p in zip(algorithm_results, adjusted):
        result["delta_j"]["holm_p"] = adjusted_p

    contrasts = []
    for algorithm_a, algorithm_b in itertools.combinations(DEFAULT_DIRS, 2):
        difference = delta_by_algorithm[algorithm_a] - delta_by_algorithm[algorithm_b]
        contrasts.append(
            {
                "algorithm_a": algorithm_a,
                "algorithm_b": algorithm_b,
                "difference": summarize_values(difference, rng, args.n_bootstrap, args.n_permutations),
            }
        )
    contrast_adjusted = holm_adjust(
        [result["difference"]["permutation_p_two_sided"] for result in contrasts]
    )
    for result, adjusted_p in zip(contrasts, contrast_adjusted):
        result["difference"]["holm_p"] = adjusted_p

    payload = {
        "design": {
            "calibration_ids": [0, 39],
            "heldout_ids": [40, 199],
            "n_heldout": 160,
            "target_calibration_tpr": 0.80,
            "target_fpr": 0.05,
            "thresholds_fixed_before_heldout_evaluation": True,
            "paired_by_prompt": True,
            "n_bootstrap": args.n_bootstrap,
            "n_permutations": args.n_permutations,
            "multiple_testing": "Holm within four algorithm tests and within six pairwise contrasts",
        },
        "algorithms": algorithm_results,
        "pairwise_contrasts": contrasts,
    }
    atomic_json(args.output_dir / "strength_matched_strict.json", payload)
    write_algorithm_csv(args.output_dir / "strength_matched_algorithms.csv", algorithm_results)
    write_contrast_csv(args.output_dir / "strength_matched_pairwise.csv", contrasts)
    print(f"Saved strict matched-strength analysis to {args.output_dir}")


if __name__ == "__main__":
    main()
