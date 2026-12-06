#!assets/env python3
"""Observed repeat-count sensitivity and precision planning from 3 W x 5 U data."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm, t


U_KEYS = ("uw_output", "u_output", "u_text", "unwatermarked_output", "unwatermarked_text")


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def get_u_text(row: dict[str, Any]) -> str:
    for key in U_KEYS:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    raise ValueError(f"Missing U text; keys={list(row)}")


def word_set(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.lower()))


def jaccard(left: str, right: str) -> float:
    a, b = word_set(left), word_set(right)
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_dir(input_dir: Path, targets: list[float]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = load_json(input_dir / "input_manifest.json")
    sample_ids = [int(value) for value in manifest["selected_sample_ids"]]
    u_runs = [[get_u_text(row) for row in load_json(Path(path))] for path in manifest["uw_files"]]
    records = {
        (int(row["sample_id"]), int(row["w_run"])): row
        for row in load_jsonl(input_dir / "multi_w_generations.jsonl")
        if row.get("status") == "ok"
    }
    algorithm = next(iter({str(row["algorithm"]) for row in records.values()}))
    n_w_total = int(manifest["args"]["n_w_runs"])
    n_u_total = len(u_runs)
    if len(records) != len(sample_ids) * n_w_total:
        raise ValueError(f"Incomplete W records in {input_dir}")

    wu = np.empty((len(sample_ids), n_w_total, n_u_total), dtype=float)
    uu = np.empty((len(sample_ids), n_u_total, n_u_total), dtype=float)
    uu.fill(np.nan)
    for p_index, sample_id in enumerate(sample_ids):
        texts_u = [run[sample_id] for run in u_runs]
        for w_run in range(n_w_total):
            text_w = str(records[(sample_id, w_run)]["w_output"])
            for u_run, text_u in enumerate(texts_u):
                wu[p_index, w_run, u_run] = jaccard(text_w, text_u)
        for left, right in itertools.combinations(range(n_u_total), 2):
            uu[p_index, left, right] = jaccard(texts_u[left], texts_u[right])

    rows: list[dict[str, Any]] = []
    per_cell_effects: dict[tuple[int, int], list[np.ndarray]] = {}
    t_critical = float(t.ppf(0.975, len(sample_ids) - 1))
    z_precision = float(norm.ppf(0.975))
    z_power = float(norm.ppf(0.975) + norm.ppf(0.8))
    for n_w in range(1, n_w_total + 1):
        for n_u in range(2, n_u_total + 1):
            effects_for_configs: list[np.ndarray] = []
            for w_subset in itertools.combinations(range(n_w_total), n_w):
                for u_subset in itertools.combinations(range(n_u_total), n_u):
                    wu_mean = wu[:, w_subset, :][:, :, u_subset].mean(axis=(1, 2))
                    u_pairs = list(itertools.combinations(u_subset, 2))
                    uu_mean = np.column_stack([uu[:, left, right] for left, right in u_pairs]).mean(axis=1)
                    effects_for_configs.append(wu_mean - uu_mean)
            per_cell_effects[(n_w, n_u)] = effects_for_configs
            means = np.asarray([values.mean() for values in effects_for_configs])
            sds = np.asarray([values.std(ddof=1) for values in effects_for_configs])
            halfwidths = t_critical * sds / math.sqrt(len(sample_ids))
            row: dict[str, Any] = {
                "algorithm": algorithm,
                "n_prompts": len(sample_ids),
                "n_w": n_w,
                "n_u": n_u,
                "n_run_subsets": len(effects_for_configs),
                "effect_mean_across_subsets": float(means.mean()),
                "effect_min_across_subsets": float(means.min()),
                "effect_max_across_subsets": float(means.max()),
                "prompt_sd_median": float(np.median(sds)),
                "prompt_sd_q95": float(np.quantile(sds, 0.95)),
                "ci95_halfwidth_median": float(np.median(halfwidths)),
                "ci95_halfwidth_q95": float(np.quantile(halfwidths, 0.95)),
                "ci95_halfwidth_max": float(halfwidths.max()),
                "mde80_median": float(z_power * np.median(sds) / math.sqrt(len(sample_ids))),
                "mde80_q95": float(z_power * np.quantile(sds, 0.95) / math.sqrt(len(sample_ids))),
            }
            for target in targets:
                label = str(target).replace(".", "p")
                row[f"n_prompts_precision_{label}_median"] = int(
                    math.ceil((z_precision * np.median(sds) / target) ** 2)
                )
                row[f"n_prompts_precision_{label}_q95"] = int(
                    math.ceil((z_precision * np.quantile(sds, 0.95) / target) ** 2)
                )
                row[f"n_prompts_power80_{label}_median"] = int(
                    math.ceil((z_power * np.median(sds) / target) ** 2)
                )
            rows.append(row)

    recommendations = []
    for target in targets:
        eligible = [row for row in rows if row["ci95_halfwidth_q95"] <= target]
        eligible.sort(key=lambda row: (row["n_w"] + row["n_u"], row["n_u"], row["n_w"]))
        recommendations.append(
            {
                "target_halfwidth": target,
                "criterion": "95th percentile across all observed run subsets",
                "minimum_observed_repeat_design": (
                    {key: eligible[0][key] for key in ("n_w", "n_u", "ci95_halfwidth_q95")}
                    if eligible else None
                ),
            }
        )
    metadata = {
        "algorithm": algorithm,
        "input_dir": str(input_dir),
        "n_prompts": len(sample_ids),
        "available_w_runs": n_w_total,
        "available_u_runs": n_u_total,
        "method": (
            "Enumerate all observed W/U run subsets. For each subset, compute prompt-level "
            "mean J(W,U)-mean pairwise J(U,U). Precision uses the t-based half-width across prompts."
        ),
        "planning_warning": "Extrapolated prompt counts condition on the observed five U and three W trajectories.",
        "recommendations": recommendations,
    }
    return rows, metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", type=float, default=[0.005, 0.01])
    args = parser.parse_args()
    all_rows: list[dict[str, Any]] = []
    analyses = []
    for input_dir in args.input_dirs:
        rows, metadata = analyze_dir(input_dir.resolve(), args.targets)
        all_rows.extend(rows)
        analyses.append(metadata)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "repeat_precision_grid.csv", all_rows)
    with (args.out_dir / "repeat_precision_analysis.json").open("w", encoding="utf-8") as handle:
        json.dump({"analyses": analyses, "grid": all_rows}, handle, indent=2)
    print(json.dumps({item["algorithm"]: item["recommendations"] for item in analyses}, indent=2))


if __name__ == "__main__":
    main()
