#!assets/env python3
"""Analyze balanced prompt x key x seed P1 generations."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


ALGORITHMS = ("KGW", "SWEET", "DiPmark", "ExpEdit")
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


def bootstrap_mean(
    values: np.ndarray, rng: np.random.Generator, n_bootstrap: int
) -> tuple[float, float, float, float]:
    output = np.empty(n_bootstrap, dtype=float)
    for start in range(0, n_bootstrap, 1000):
        size = min(1000, n_bootstrap - start)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        output[start:start + size] = values[indices].mean(axis=1)
    return tuple(float(value) for value in np.percentile(output, [5, 95, 2.5, 97.5]))


def holm(values: list[float]) -> list[float]:
    order = np.argsort(values)
    output = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        output[index] = min(running, 1.0)
    return output.tolist()


def variance_components(cube: np.ndarray) -> dict[str, float]:
    # Balanced three-way random-effects model with one observation per P x K x S cell.
    p_count, k_count, s_count = cube.shape
    grand = cube.mean()
    p_means = cube.mean(axis=(1, 2))
    k_means = cube.mean(axis=(0, 2))
    s_means = cube.mean(axis=(0, 1))
    pk_means = cube.mean(axis=2)
    ps_means = cube.mean(axis=1)
    ks_means = cube.mean(axis=0)
    ss_p = k_count * s_count * np.square(p_means - grand).sum()
    ss_k = p_count * s_count * np.square(k_means - grand).sum()
    ss_s = p_count * k_count * np.square(s_means - grand).sum()
    effect_pk = pk_means - p_means[:, None] - k_means[None, :] + grand
    effect_ps = ps_means - p_means[:, None] - s_means[None, :] + grand
    effect_ks = ks_means - k_means[:, None] - s_means[None, :] + grand
    ss_pk = s_count * np.square(effect_pk).sum()
    ss_ps = k_count * np.square(effect_ps).sum()
    ss_ks = p_count * np.square(effect_ks).sum()
    residual = (
        cube
        - pk_means[:, :, None]
        - ps_means[:, None, :]
        - ks_means[None, :, :]
        + p_means[:, None, None]
        + k_means[None, :, None]
        + s_means[None, None, :]
        - grand
    )
    ss_pks = np.square(residual).sum()
    ms_p = float(ss_p / (p_count - 1))
    ms_k = float(ss_k / (k_count - 1))
    ms_s = float(ss_s / (s_count - 1))
    ms_pk = float(ss_pk / ((p_count - 1) * (k_count - 1)))
    ms_ps = float(ss_ps / ((p_count - 1) * (s_count - 1)))
    ms_ks = float(ss_ks / ((k_count - 1) * (s_count - 1)))
    ms_pks = float(ss_pks / ((p_count - 1) * (k_count - 1) * (s_count - 1)))
    components = {
        "prompt_variance": max((ms_p - ms_pk - ms_ps + ms_pks) / (k_count * s_count), 0.0),
        "key_variance": max((ms_k - ms_pk - ms_ks + ms_pks) / (p_count * s_count), 0.0),
        "seed_variance": max((ms_s - ms_ps - ms_ks + ms_pks) / (p_count * k_count), 0.0),
        "prompt_by_key_variance": max((ms_pk - ms_pks) / s_count, 0.0),
        "prompt_by_seed_variance": max((ms_ps - ms_pks) / k_count, 0.0),
        "key_by_seed_variance": max((ms_ks - ms_pks) / p_count, 0.0),
        "three_way_residual_variance": max(ms_pks, 0.0),
        "ms_prompt": ms_p,
        "ms_key": ms_k,
        "ms_seed": ms_s,
        "ms_prompt_by_key": ms_pk,
        "ms_prompt_by_seed": ms_ps,
        "ms_key_by_seed": ms_ks,
        "ms_three_way_residual": ms_pks,
    }
    names = (
        "prompt", "key", "seed", "prompt_by_key", "prompt_by_seed", "key_by_seed",
        "three_way_residual",
    )
    total = sum(components[f"{name}_variance"] for name in names)
    components["total_variance_after_zero_truncation"] = total
    for name in names:
        components[f"{name}_variance_fraction"] = components[f"{name}_variance"] / total if total else 0.0
    return components


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", type=Path, required=True)
    parser.add_argument("--uw_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--sample_start", type=int, default=40)
    parser.add_argument("--n_samples", type=int, default=160)
    parser.add_argument("--n_bootstrap", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261005)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sample_ids = list(range(args.sample_start, args.sample_start + args.n_samples))
    u_runs = [[u_text(row) for row in load_json(path)] for path in sorted(args.uw_dir.glob("run_*.json"))[:5]]
    uu = {}
    for sample_id in sample_ids:
        uu[sample_id] = float(np.mean([
            jaccard(u_runs[a][sample_id], u_runs[b][sample_id])
            for a, b in itertools.combinations(range(5), 2)
        ]))
    rng = np.random.default_rng(args.seed)
    summaries = []
    key_rows = []
    pairwise_rows = []
    prompt_rows = []
    for algorithm in ALGORITHMS:
        manifest = load_json(args.input_root / algorithm / "manifest.json")
        keys = [int(value) for value in manifest["keys"]]
        n_seeds = int(manifest["n_seed_runs"])
        records = {
            (int(row["sample_id"]), int(row["watermark_key"]), int(row["seed_run"])): row
            for row in load_jsonl(args.input_root / algorithm / "cross_key_generations.jsonl")
            if row.get("status") == "ok"
        }
        expected = len(sample_ids) * len(keys) * n_seeds
        if len(records) != expected:
            raise ValueError(f"{algorithm}: expected {expected} records, found {len(records)}")
        cube = np.empty((len(sample_ids), len(keys), n_seeds), dtype=float)
        for p_index, sample_id in enumerate(sample_ids):
            for k_index, key in enumerate(keys):
                for seed_run in range(n_seeds):
                    text_w = records[(sample_id, key, seed_run)]["w_text"]
                    wu = float(np.mean([jaccard(text_w, run[sample_id]) for run in u_runs]))
                    effect = wu - uu[sample_id]
                    cube[p_index, k_index, seed_run] = effect
                    prompt_rows.append({
                        "algorithm": algorithm, "sample_id": sample_id, "watermark_key": key,
                        "seed_run": seed_run, "delta_j": effect, "wu_mean_five_u": wu,
                        "uu_mean_five_u": uu[sample_id],
                    })
        prompt_means = cube.mean(axis=(1, 2))
        ci90_lower, ci90_upper, ci_lower, ci_upper = bootstrap_mean(
            prompt_means, rng, args.n_bootstrap
        )
        components = variance_components(cube)
        summaries.append({
            "algorithm": algorithm,
            "n_prompts": len(sample_ids),
            "n_keys": len(keys),
            "n_seed_runs": n_seeds,
            "mean_delta_j": float(cube.mean()),
            "ci90_lower": ci90_lower,
            "ci90_upper": ci90_upper,
            "ci95_lower": ci_lower,
            "ci95_upper": ci_upper,
            "equivalent_0.005": bool(ci90_lower > -0.005 and ci90_upper < 0.005),
            "equivalent_0.01": bool(ci90_lower > -0.01 and ci90_upper < 0.01),
            **components,
        })
        key_prompt_means = cube.mean(axis=2)
        for k_index, key in enumerate(keys):
            values = key_prompt_means[:, k_index]
            ci90_lower, ci90_upper, lower, upper = bootstrap_mean(values, rng, args.n_bootstrap)
            key_rows.append({
                "algorithm": algorithm, "watermark_key": key, "n_prompts": len(values),
                "mean_delta_j": float(values.mean()),
                "ci90_lower": ci90_lower, "ci90_upper": ci90_upper,
                "ci95_lower": lower, "ci95_upper": upper,
            })
        local_pairwise = []
        for left, right in itertools.combinations(range(len(keys)), 2):
            values = key_prompt_means[:, left] - key_prompt_means[:, right]
            ci90_lower, ci90_upper, lower, upper = bootstrap_mean(values, rng, args.n_bootstrap)
            # Two-sided paired sign-flip with 100k draws.
            signs = rng.integers(0, 2, size=(100000, len(values)), dtype=np.int8) * 2 - 1
            p_value = (np.count_nonzero(np.abs(signs @ values / len(values)) >= abs(values.mean())) + 1) / 100001
            local_pairwise.append({
                "algorithm": algorithm, "key_a": keys[left], "key_b": keys[right],
                "mean_a_minus_b": float(values.mean()),
                "ci90_lower": ci90_lower, "ci90_upper": ci90_upper,
                "ci95_lower": lower, "ci95_upper": upper,
                "p_raw": float(p_value), "p_holm_within_algorithm": None,
                "equivalent_0.005": bool(ci90_lower > -0.005 and ci90_upper < 0.005),
                "equivalent_0.01": bool(ci90_lower > -0.01 and ci90_upper < 0.01),
            })
        adjusted = holm([row["p_raw"] for row in local_pairwise])
        for row, value in zip(local_pairwise, adjusted):
            row["p_holm_within_algorithm"] = value
        pairwise_rows.extend(local_pairwise)
    write_csv(args.out_dir / "cross_key_summary.csv", summaries)
    write_csv(args.out_dir / "cross_key_key_means.csv", key_rows)
    write_csv(args.out_dir / "cross_key_pairwise.csv", pairwise_rows)
    write_csv(args.out_dir / "cross_key_prompt_effects.csv", prompt_rows)
    with (args.out_dir / "cross_key_analysis.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "design": {
                    "statistical_unit": "prompt",
                    "balanced_factors": "prompt x watermark key x generation seed",
                    "variance_estimator": "balanced three-way method-of-moments random-effects ANOVA",
                    "variance_components": (
                        "prompt, key, seed, all two-way interactions, and the three-way residual"
                    ),
                    "negative_component_rule": "negative method-of-moments estimates truncated to zero",
                    "inference_limit": (
                        "Key and seed variance components condition on four selected keys and two seed runs; "
                        "pairwise key contrasts use prompts as paired independent units."
                    ),
                },
                "summaries": summaries,
                "key_means": key_rows,
                "pairwise": pairwise_rows,
            },
            handle,
            indent=2,
        )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
