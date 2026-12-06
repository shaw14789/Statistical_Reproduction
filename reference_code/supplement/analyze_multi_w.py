#!assets/env python3
"""Prompt-clustered analysis for repeated watermarked generations."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


U_TEXT_KEYS = (
    "uw_output",
    "u_output",
    "u_text",
    "unwatermarked_output",
    "unwatermarked_text",
)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return rows


def text_from_record(record: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def word_set(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.lower()))


def jaccard(left: str, right: str) -> float:
    left_words = word_set(left)
    right_words = word_set(right)
    union = left_words | right_words
    return len(left_words & right_words) / len(union) if union else 0.0


def percentile_ci(samples: np.ndarray, level: float) -> tuple[float, float]:
    tail = (100.0 - level) / 2.0
    low, high = np.percentile(samples, [tail, 100.0 - tail])
    return float(low), float(high)


def cluster_bootstrap(values: np.ndarray, n_bootstrap: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(values)
    output = np.empty(n_bootstrap, dtype=float)
    chunk_size = 1000
    for start in range(0, n_bootstrap, chunk_size):
        stop = min(start + chunk_size, n_bootstrap)
        indices = rng.integers(0, n, size=(stop - start, n))
        output[start:stop] = values[indices].mean(axis=1)
    return output


def sign_flip_p_value(values: np.ndarray, n_permutations: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    observed = abs(float(values.mean()))
    exceedances = 0
    completed = 0
    chunk_size = 1000
    while completed < n_permutations:
        size = min(chunk_size, n_permutations - completed)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(size, len(values)))
        permuted = np.abs((signs * values).mean(axis=1))
        exceedances += int(np.count_nonzero(permuted >= observed))
        completed += size
    return (exceedances + 1.0) / (n_permutations + 1.0)


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    total = len(ordered)
    for rank, (label, p_value) in enumerate(ordered):
        candidate = min(1.0, (total - rank) * p_value)
        running_max = max(running_max, candidate)
        adjusted[label] = running_max
    return adjusted


def variance_components(matrix: np.ndarray) -> dict[str, float]:
    n_prompts, n_runs = matrix.shape
    prompt_means = matrix.mean(axis=1)
    grand_mean = float(matrix.mean())
    ms_between = float(
        n_runs * np.square(prompt_means - grand_mean).sum() / max(n_prompts - 1, 1)
    )
    ms_within = float(
        np.square(matrix - prompt_means[:, None]).sum()
        / max(n_prompts * (n_runs - 1), 1)
    )
    prompt_variance = max((ms_between - ms_within) / n_runs, 0.0)
    trajectory_variance = max(ms_within, 0.0)
    total = prompt_variance + trajectory_variance
    return {
        "prompt_variance": prompt_variance,
        "trajectory_variance": trajectory_variance,
        "prompt_icc": prompt_variance / total if total else 0.0,
        "ms_between": ms_between,
        "ms_within": ms_within,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def load_uw_runs(manifest: dict[str, Any]) -> list[list[str]]:
    runs: list[list[str]] = []
    for filename in manifest["uw_files"]:
        rows = load_json(Path(filename))
        texts = [text_from_record(row, U_TEXT_KEYS) for row in rows]
        if any(not text for text in texts):
            raise ValueError(f"Missing unwatermarked output in {filename}")
        runs.append(texts)
    return runs


def analyze_directory(
    input_dir: Path,
    n_bootstrap: int,
    n_permutations: int,
    seed: int,
    allow_incomplete: bool,
) -> dict[str, Any]:
    manifest = load_json(input_dir / "input_manifest.json")
    expected_prompts = [int(value) for value in manifest["selected_sample_ids"]]
    expected_w_runs = int(manifest["args"]["n_w_runs"])
    uw_runs = load_uw_runs(manifest)

    all_records = load_jsonl(input_dir / "multi_w_generations.jsonl")
    ok_records = [row for row in all_records if row.get("status") == "ok"]
    if not ok_records:
        raise ValueError(f"No successful generations in {input_dir}")
    algorithms = sorted({str(row["algorithm"]) for row in ok_records})
    if len(algorithms) != 1:
        raise ValueError(f"Expected one algorithm in {input_dir}, found {algorithms}")
    algorithm = algorithms[0]

    latest_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    for row in ok_records:
        latest_by_key[(int(row["sample_id"]), int(row["w_run"]))] = row

    expected_keys = {
        (sample_id, w_run)
        for sample_id in expected_prompts
        for w_run in range(expected_w_runs)
    }
    missing_keys = sorted(expected_keys - set(latest_by_key))
    extra_keys = sorted(set(latest_by_key) - expected_keys)
    if missing_keys and not allow_incomplete:
        raise ValueError(
            f"{input_dir} is incomplete: {len(missing_keys)} of {len(expected_keys)} keys missing"
        )

    complete_prompts = [
        sample_id
        for sample_id in expected_prompts
        if all((sample_id, w_run) in latest_by_key for w_run in range(expected_w_runs))
    ]
    if len(complete_prompts) < 2:
        raise ValueError(f"Need at least two complete prompts in {input_dir}")

    trajectory_rows: list[dict[str, Any]] = []
    prompt_rows: list[dict[str, Any]] = []
    matrix_rows: list[list[float]] = []
    for sample_id in complete_prompts:
        u_texts = [run[sample_id] for run in uw_runs]
        uu_values = [
            jaccard(u_texts[left], u_texts[right])
            for left, right in itertools.combinations(range(len(u_texts)), 2)
        ]
        uu_mean = float(np.mean(uu_values))
        prompt_deltas: list[float] = []
        for w_run in range(expected_w_runs):
            record = latest_by_key[(sample_id, w_run)]
            w_text = str(record["w_output"])
            wu_values = [jaccard(w_text, u_text) for u_text in u_texts]
            wu_mean = float(np.mean(wu_values))
            delta = wu_mean - uu_mean
            prompt_deltas.append(delta)
            trajectory_rows.append(
                {
                    "algorithm": algorithm,
                    "sample_id": sample_id,
                    "w_run": w_run,
                    "generation_seed": int(record["seed"]),
                    "wu_jaccard_mean": wu_mean,
                    "uu_jaccard_mean": uu_mean,
                    "delta_j": delta,
                }
            )
        matrix_rows.append(prompt_deltas)
        prompt_rows.append(
            {
                "algorithm": algorithm,
                "sample_id": sample_id,
                "n_w_runs": expected_w_runs,
                "n_u_runs": len(uw_runs),
                "delta_j_mean": float(np.mean(prompt_deltas)),
                "delta_j_sd_across_trajectories": float(np.std(prompt_deltas, ddof=1)),
                "uu_jaccard_mean": uu_mean,
            }
        )

    matrix = np.asarray(matrix_rows, dtype=float)
    prompt_effects = matrix.mean(axis=1)
    bootstrap = cluster_bootstrap(prompt_effects, n_bootstrap, seed)
    ci90 = percentile_ci(bootstrap, 90.0)
    ci95 = percentile_ci(bootstrap, 95.0)
    p_value = sign_flip_p_value(prompt_effects, n_permutations, seed + 101)
    components = variance_components(matrix)

    run_summaries: list[dict[str, Any]] = []
    for w_run in range(expected_w_runs):
        run_values = matrix[:, w_run]
        run_bootstrap = cluster_bootstrap(run_values, n_bootstrap, seed + 1000 + w_run)
        run_ci95 = percentile_ci(run_bootstrap, 95.0)
        run_summaries.append(
            {
                "algorithm": algorithm,
                "w_run": w_run,
                "n_prompts": len(run_values),
                "mean_delta_j": float(run_values.mean()),
                "ci95_lower": run_ci95[0],
                "ci95_upper": run_ci95[1],
            }
        )

    return {
        "algorithm": algorithm,
        "input_dir": input_dir,
        "n_records_total": len(all_records),
        "n_records_ok": len(ok_records),
        "n_unique_ok_keys": len(latest_by_key),
        "n_expected_keys": len(expected_keys),
        "n_duplicate_ok_records": len(ok_records) - len(latest_by_key),
        "n_missing_keys": len(missing_keys),
        "missing_keys": missing_keys,
        "extra_keys": extra_keys,
        "n_prompts": len(complete_prompts),
        "n_w_runs": expected_w_runs,
        "n_u_runs": len(uw_runs),
        "mean_delta_j": float(prompt_effects.mean()),
        "sd_prompt_effect": float(prompt_effects.std(ddof=1)),
        "ci90_lower": ci90[0],
        "ci90_upper": ci90[1],
        "ci95_lower": ci95[0],
        "ci95_upper": ci95[1],
        "sign_flip_p_raw": p_value,
        "mean_within_prompt_trajectory_sd": float(
            np.mean(np.std(matrix, axis=1, ddof=1))
        ),
        **components,
        "prompt_rows": prompt_rows,
        "trajectory_rows": trajectory_rows,
        "run_summaries": run_summaries,
    }


def render_markdown(
    summaries: list[dict[str, Any]],
    tost_rows: list[dict[str, Any]],
) -> str:
    lines = [
        "# Multi-W trajectory stability analysis",
        "",
        "This analysis treats repeated W outputs as generation trajectories under a fixed",
        "watermark key. It does not estimate between-key variance.",
        "",
        "## Prompt-clustered estimates",
        "",
        "| Algorithm | n prompts | W runs | Mean Delta J | 90% CI | 95% CI | Holm p | Prompt ICC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            "| {algorithm} | {n_prompts} | {n_w_runs} | {mean_delta_j:.6f} | "
            "[{ci90_lower:.6f}, {ci90_upper:.6f}] | "
            "[{ci95_lower:.6f}, {ci95_upper:.6f}] | {sign_flip_p_holm:.6g} | "
            "{prompt_icc:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Equivalence sensitivity",
            "",
            "| Algorithm | SESOI | Equivalent by 90% CI |",
            "|---|---:|:---:|",
        ]
    )
    for row in tost_rows:
        lines.append(
            f"| {row['algorithm']} | {row['sesoi']:.4f} | "
            f"{'Yes' if row['equivalent_90ci'] else 'No'} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "- The primary confidence interval resamples prompts and preserves all repeated",
            "  W and U comparisons within each prompt.",
            "- W runs differ by generation seed. KGW/SWEET hash_key and DiPmark/ExpEdit key",
            "  remain fixed in the source configurations.",
            "- Cross-key stability requires a separate experiment with multiple configured keys.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--n_bootstrap", type=int, default=20000)
    parser.add_argument("--n_permutations", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20261004)
    parser.add_argument("--sesoi", type=float, nargs="+", default=[0.005, 0.010, 0.020])
    parser.add_argument("--allow_incomplete", action="store_true")
    args = parser.parse_args()

    analyses = [
        analyze_directory(
            input_dir=path.resolve(),
            n_bootstrap=args.n_bootstrap,
            n_permutations=args.n_permutations,
            seed=args.seed + index * 10000,
            allow_incomplete=args.allow_incomplete,
        )
        for index, path in enumerate(args.input_dirs)
    ]

    raw_p = {row["algorithm"]: row["sign_flip_p_raw"] for row in analyses}
    adjusted_p = holm_adjust(raw_p)
    for row in analyses:
        row["sign_flip_p_holm"] = adjusted_p[row["algorithm"]]

    summary_fields = [
        "algorithm",
        "input_dir",
        "n_records_total",
        "n_records_ok",
        "n_unique_ok_keys",
        "n_expected_keys",
        "n_duplicate_ok_records",
        "n_missing_keys",
        "n_prompts",
        "n_w_runs",
        "n_u_runs",
        "mean_delta_j",
        "sd_prompt_effect",
        "ci90_lower",
        "ci90_upper",
        "ci95_lower",
        "ci95_upper",
        "sign_flip_p_raw",
        "sign_flip_p_holm",
        "mean_within_prompt_trajectory_sd",
        "prompt_variance",
        "trajectory_variance",
        "prompt_icc",
        "ms_between",
        "ms_within",
    ]
    summary_rows = [{key: row[key] for key in summary_fields} for row in analyses]

    tost_rows: list[dict[str, Any]] = []
    for row in analyses:
        for sesoi in args.sesoi:
            tost_rows.append(
                {
                    "algorithm": row["algorithm"],
                    "sesoi": sesoi,
                    "ci90_lower": row["ci90_lower"],
                    "ci90_upper": row["ci90_upper"],
                    "equivalent_90ci": (
                        row["ci90_lower"] >= -sesoi and row["ci90_upper"] <= sesoi
                    ),
                }
            )

    prompt_rows = [item for row in analyses for item in row["prompt_rows"]]
    trajectory_rows = [item for row in analyses for item in row["trajectory_rows"]]
    run_rows = [item for row in analyses for item in row["run_summaries"]]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "multi_w_clustered_summary.csv", summary_rows)
    write_csv(args.out_dir / "multi_w_tost_90ci.csv", tost_rows)
    write_csv(args.out_dir / "multi_w_run_sensitivity.csv", run_rows)
    write_csv(args.out_dir / "multi_w_prompt_effects.csv", prompt_rows)
    write_csv(args.out_dir / "multi_w_trajectory_effects.csv", trajectory_rows)
    (args.out_dir / "multi_w_analysis.md").write_text(
        render_markdown(summary_rows, tost_rows), encoding="utf-8"
    )
    payload = {
        "analysis_type": "prompt-clustered repeated-trajectory analysis",
        "watermark_key_scope": "fixed key within each algorithm",
        "n_bootstrap": args.n_bootstrap,
        "n_permutations": args.n_permutations,
        "seed": args.seed,
        "sesoi": args.sesoi,
        "summaries": summary_rows,
        "tost": tost_rows,
        "run_sensitivity": run_rows,
    }
    with (args.out_dir / "multi_w_analysis.json").open("w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, indent=2, ensure_ascii=False, allow_nan=False)

    print(render_markdown(summary_rows, tost_rows))
    print(f"Saved analysis to {args.out_dir}")


if __name__ == "__main__":
    main()
