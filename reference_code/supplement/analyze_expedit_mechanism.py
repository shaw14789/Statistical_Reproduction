#!assets/env python3
"""Attribute ExpEdit Delta J to top-k sampling and its fixed key."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


U_KEYS = ("uw_output", "u_output", "u_text", "unwatermarked_output", "unwatermarked_text")


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def u_text(row: dict[str, Any]) -> str:
    for key in U_KEYS:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    raise ValueError("Missing U text")


def words(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.lower()))


def jaccard(left: str, right: str) -> float:
    a, b = words(left), words(right)
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def bootstrap(values: np.ndarray, rng: np.random.Generator, count: int) -> np.ndarray:
    output = np.empty(count, dtype=float)
    for start in range(0, count, 1000):
        size = min(1000, count - start)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        output[start:start + size] = values[indices].mean(axis=1)
    return output


def sign_flip(values: np.ndarray, rng: np.random.Generator, count: int) -> float:
    observed = abs(float(values.mean()))
    extreme = 0
    for start in range(0, count, 5000):
        size = min(5000, count - start)
        signs = rng.integers(0, 2, size=(size, len(values)), dtype=np.int8) * 2 - 1
        extreme += int(np.count_nonzero(np.abs(signs @ values / len(values)) >= observed))
    return (extreme + 1.0) / (count + 1.0)


def holm(values: list[float]) -> list[float]:
    order = np.argsort(values)
    output = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        output[index] = min(running, 1.0)
    return output.tolist()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matched_u_dir", type=Path, required=True)
    parser.add_argument("--standard_u_dir", type=Path, required=True)
    parser.add_argument("--keyed_w_jsonl", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--sample_start", type=int, default=40)
    parser.add_argument("--n_samples", type=int, default=160)
    parser.add_argument("--n_runs", type=int, default=5)
    parser.add_argument("--n_bootstrap", type=int, default=20000)
    parser.add_argument("--n_permutations", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument("--sesoi", nargs="+", type=float, default=[0.005, 0.01])
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sample_ids = list(range(args.sample_start, args.sample_start + args.n_samples))

    standard = []
    matched = []
    for run_index in range(args.n_runs):
        rows = load_json(args.standard_u_dir / f"run_{run_index}.json")
        standard.append({sample_id: u_text(rows[sample_id]) for sample_id in sample_ids})
        matched_rows = {
            int(row["sample_id"]): row["matched_u_text"]
            for row in load_jsonl(args.matched_u_dir / f"matched_u_run_{run_index}.jsonl")
            if row.get("status") == "ok"
        }
        missing = sorted(set(sample_ids) - set(matched_rows))
        if missing:
            raise ValueError(f"Matched U run {run_index} missing samples: {missing[:10]}")
        matched.append(matched_rows)
    keyed = {
        int(row["sample_id"]): row["w_text"]
        for row in load_jsonl(args.keyed_w_jsonl)
        if row.get("status") == "ok" and int(row["sample_id"]) in sample_ids
    }
    if set(keyed) != set(sample_ids):
        raise ValueError("Keyed ExpEdit W data are incomplete")

    prompt_rows: list[dict[str, Any]] = []
    for sample_id in sample_ids:
        std = [run[sample_id] for run in standard]
        mat = [run[sample_id] for run in matched]
        w_text = keyed[sample_id]
        std_std = float(np.mean([jaccard(std[a], std[b]) for a, b in itertools.combinations(range(args.n_runs), 2)]))
        mat_mat = float(np.mean([jaccard(mat[a], mat[b]) for a, b in itertools.combinations(range(args.n_runs), 2)]))
        mat_std = float(np.mean([jaccard(left, right) for left in mat for right in std]))
        w_std = float(np.mean([jaccard(w_text, text) for text in std]))
        w_mat = float(np.mean([jaccard(w_text, text) for text in mat]))
        standard_effect = w_std - std_std
        matched_key_effect = w_mat - mat_mat
        sampler_shift = mat_std - std_std
        prompt_rows.append(
            {
                "sample_id": sample_id,
                "j_standard_standard": std_std,
                "j_matched_matched": mat_mat,
                "j_matched_standard": mat_std,
                "j_w_standard": w_std,
                "j_w_matched": w_mat,
                "standard_u_effect": standard_effect,
                "matched_key_effect": matched_key_effect,
                "unkeyed_sampler_shift": sampler_shift,
                "baseline_matching_change": matched_key_effect - standard_effect,
            }
        )
    write_csv(args.out_dir / "expedit_mechanism_prompt_effects.csv", prompt_rows)

    endpoints = (
        (
            "standard_u_effect",
            "J(keyed W, standard U) - J(standard U, standard U)",
            "Original ExpEdit estimate against the standard-U baseline.",
        ),
        (
            "matched_key_effect",
            "J(keyed W, matched unkeyed U) - J(matched U, matched U)",
            "Primary fixed-key attribution after matching top-k=12 and the exponential race.",
        ),
        (
            "unkeyed_sampler_shift",
            "J(matched unkeyed U, standard U) - J(standard U, standard U)",
            "Distribution shift produced by top-k=12 random-exponential sampling without a fixed key.",
        ),
        (
            "baseline_matching_change",
            "matched_key_effect - standard_u_effect",
            "Change in the estimated ExpEdit effect after mechanism matching.",
        ),
    )
    rng = np.random.default_rng(args.seed)
    summaries: list[dict[str, Any]] = []
    for name, estimator, interpretation in endpoints:
        values = np.asarray([row[name] for row in prompt_rows], dtype=float)
        boot = bootstrap(values, rng, args.n_bootstrap)
        ci90 = np.percentile(boot, [5, 95])
        ci95 = np.percentile(boot, [2.5, 97.5])
        row: dict[str, Any] = {
            "endpoint": name,
            "n_prompts": len(values),
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)),
            "ci90_lower": float(ci90[0]),
            "ci90_upper": float(ci90[1]),
            "ci95_lower": float(ci95[0]),
            "ci95_upper": float(ci95[1]),
            "p_sign_flip": sign_flip(values, rng, args.n_permutations),
            "p_holm_all4": None,
            "estimator": estimator,
            "interpretation": interpretation,
        }
        for margin in args.sesoi:
            row[f"equivalent_{margin}"] = bool(ci90[0] > -margin and ci90[1] < margin)
        summaries.append(row)
    adjusted = holm([float(row["p_sign_flip"]) for row in summaries])
    for row, value in zip(summaries, adjusted):
        row["p_holm_all4"] = value
    write_csv(args.out_dir / "expedit_mechanism_summary.csv", summaries)
    with (args.out_dir / "expedit_mechanism_analysis.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "design": {
                    "standard_u_runs": args.n_runs,
                    "matched_u_runs": args.n_runs,
                    "matched_sampler": "fresh random-exponential race over model top-k=12; no fixed key",
                    "statistical_unit": "prompt",
                    "inference": "prompt bootstrap, paired sign-flip, Holm across four prespecified endpoints",
                },
                "summaries": summaries,
            },
            handle,
            indent=2,
        )
    for row in summaries:
        print(
            f"{row['endpoint']:26s} {row['mean']:+.6f} "
            f"95%[{row['ci95_lower']:+.6f},{row['ci95_upper']:+.6f}] "
            f"Holm={row['p_holm_all4']:.6g} eq.01={row['equivalent_0.01']}"
        )


if __name__ == "__main__":
    main()
