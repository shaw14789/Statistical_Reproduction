#!assets/env python3
"""Build a calibration-only Pareto table for P8 redesign candidates."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


SPECS = {
    "ExpEdit": {
        "conditions": {
            "baseline": "fixed_w_topk12",
            "adaptive_mass_090": "adaptive_w_mass090",
            "adaptive_mass_095": "adaptive_w_mass095",
            "adaptive_mass_099": "adaptive_w_mass099",
        },
        "target_endpoint": "delta_j",
    },
    "PF": {
        "conditions": {
            "baseline": "full_w",
            "entropy_gate_050": "gated_w_h050",
            "entropy_gate_100": "gated_w_h100",
            "entropy_gate_150": "gated_w_h150",
            "entropy_gate_200": "gated_w_h200",
        },
        "target_endpoint": "nll",
    },
}

QUALITY_DIRECTIONS = {
    "nll": -1,
    "rouge_l_f1": 1,
    "rouge2_f1": 1,
    "token_f1": 1,
    "simcse_reference_cosine": 1,
    "alignscore": 1,
    "repeated_token_fraction": -1,
    "repeated_token_4gram_fraction": -1,
    "distinct_1": 1,
    "distinct_4": 1,
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_shards(directory: Path, pattern: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(directory.glob(pattern)):
        rows.extend(row for row in load_jsonl(path) if row.get("status") == "ok")
    return rows


def row_key(row: dict[str, Any]) -> tuple[int, int, str]:
    return int(row["sample_id"]), int(row["seed_run"]), str(row["condition"])


def index(rows: list[dict[str, Any]], label: str) -> dict[tuple[int, int, str], dict[str, Any]]:
    output: dict[tuple[int, int, str], dict[str, Any]] = {}
    for row in rows:
        key = row_key(row)
        if key in output:
            raise ValueError(f"Duplicate {label} key {key}")
        output[key] = row
    return output


def prompt_values(
    rows: dict[tuple[int, int, str], dict[str, Any]], condition: str, metric: str
) -> dict[int, float]:
    grouped: dict[int, list[float]] = {}
    for (sample_id, _seed, row_condition), row in rows.items():
        if row_condition == condition and row.get(metric) is not None:
            grouped.setdefault(sample_id, []).append(float(row[metric]))
    return {sample: float(np.mean(values)) for sample, values in grouped.items()}


def bootstrap(values: np.ndarray, draws: int, rng: np.random.Generator) -> tuple[float, float]:
    estimates = np.empty(draws, dtype=float)
    for start in range(0, draws, 1000):
        size = min(1000, draws - start)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        estimates[start : start + size] = values[indices].mean(axis=1)
    low, high = np.quantile(estimates, (0.025, 0.975))
    return float(low), float(high)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("ExpEdit", "PF"), required=True)
    parser.add_argument("--generation-dir", type=Path, required=True)
    parser.add_argument("--score-dir", type=Path, required=True)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=20_000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    spec = SPECS[args.algorithm]

    generation = index(load_shards(args.generation_dir, "worker_*.jsonl"), "generation")
    quality = index(load_shards(args.score_dir / "quality", "shard_*.jsonl"), "quality")
    extended = index(load_shards(args.score_dir / "extended", "shard_*.jsonl"), "extended")
    alignscore = index(load_shards(args.score_dir / "alignscore", "shard_*.jsonl"), "AlignScore")
    expected = 1080 if args.algorithm == "ExpEdit" else 1320
    expected_align = 600 if args.algorithm == "ExpEdit" else 720
    if len(generation) != expected or len(quality) != expected or len(extended) != expected:
        raise ValueError("Incomplete calibration coverage")
    if len(alignscore) != expected_align:
        raise ValueError("Incomplete calibration AlignScore coverage")

    merged: dict[tuple[int, int, str], dict[str, Any]] = {}
    for key, base in generation.items():
        row = dict(base)
        for source in (quality, extended, alignscore):
            if key in source:
                for metric in QUALITY_DIRECTIONS:
                    if source[key].get(metric) is not None:
                        row[metric] = source[key][metric]
        merged[key] = row

    detector_rows = list(csv.DictReader((args.analysis_dir / "detection_summary.csv").open(encoding="utf-8")))
    detectors = {row["design"]: row for row in detector_rows}
    endpoint_rows = list(csv.DictReader((args.analysis_dir / "endpoint_summary.csv").open(encoding="utf-8")))
    target_lookup = {
        row["design"]: abs(float(row["mean"]))
        for row in endpoint_rows
        if row["endpoint"] == spec["target_endpoint"] and row["contrast"] == "m_minus_u"
    }

    baseline_condition = spec["conditions"]["baseline"]
    baseline_values = {
        metric: prompt_values(merged, baseline_condition, metric) for metric in QUALITY_DIRECTIONS
    }
    rng = np.random.default_rng(20261019)
    summary_rows: list[dict[str, Any]] = []
    effect_rows: list[dict[str, Any]] = []
    for design, condition in spec["conditions"].items():
        detector = detectors[design]
        row: dict[str, Any] = {
            "algorithm": args.algorithm,
            "design": design,
            "condition": condition,
            "parameter": float(detector["parameter"]),
            "auroc": float(detector["auroc"]),
            "tpr_at_calibration_5pct_fpr": float(detector["tpr"]),
            "target_abs_m_minus_u": target_lookup[design],
        }
        adverse = favorable = inconclusive = 0
        for metric, direction in QUALITY_DIRECTIONS.items():
            candidate = prompt_values(merged, condition, metric)
            baseline = baseline_values[metric]
            common = sorted(set(candidate) & set(baseline))
            if len(common) != 40:
                raise ValueError(f"{design}/{metric}: expected 40 prompts, found {len(common)}")
            candidate_array = np.asarray([candidate[item] for item in common])
            baseline_array = np.asarray([baseline[item] for item in common])
            oriented = (candidate_array - baseline_array) * direction
            ci_low, ci_high = bootstrap(oriented, args.bootstrap, rng)
            if design == "baseline":
                classification = "reference"
            elif ci_low > 0:
                classification = "favorable"
                favorable += 1
            elif ci_high < 0:
                classification = "adverse"
                adverse += 1
            else:
                classification = "inconclusive"
                inconclusive += 1
            row[f"{metric}_mean"] = float(candidate_array.mean())
            effect_rows.append(
                {
                    "algorithm": args.algorithm,
                    "design": design,
                    "metric": metric,
                    "preferred_direction": "higher" if direction > 0 else "lower",
                    "mean": float(candidate_array.mean()),
                    "oriented_change_vs_baseline": float(oriented.mean()),
                    "ci95_lower": ci_low,
                    "ci95_upper": ci_high,
                    "classification": classification,
                }
            )
        row["quality_favorable_count"] = favorable
        row["quality_adverse_count"] = adverse
        row["quality_inconclusive_count"] = inconclusive
        summary_rows.append(row)

    # Pareto dominance uses raw objectives and makes no scalar weighting assumption.
    objectives = [
        ("auroc", 1),
        ("target_abs_m_minus_u", -1),
        ("nll_mean", -1),
        ("token_f1_mean", 1),
        ("simcse_reference_cosine_mean", 1),
        ("alignscore_mean", 1),
        ("repeated_token_4gram_fraction_mean", -1),
        ("distinct_4_mean", 1),
    ]
    for candidate in summary_rows:
        dominated_by: list[str] = []
        for other in summary_rows:
            if candidate is other:
                continue
            weak = all(direction * float(other[name]) >= direction * float(candidate[name]) for name, direction in objectives)
            strict = any(direction * float(other[name]) > direction * float(candidate[name]) for name, direction in objectives)
            if weak and strict:
                dominated_by.append(str(other["design"]))
        candidate["pareto_nondominated"] = not dominated_by
        candidate["dominated_by"] = ";".join(dominated_by)

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": args.algorithm,
        "evidence_scope": "calibration-only exploratory multi-objective redesign analysis",
        "audit": {
            "generation_records": len(generation),
            "quality_records": len(quality),
            "extended_records": len(extended),
            "alignscore_records": len(alignscore),
            "prompts": 40,
            "seed_runs": 3,
        },
        "pareto_objectives": [name for name, _direction in objectives],
        "candidates": summary_rows,
        "metric_effects": effect_rows,
        "interpretation": "Nondominance identifies trade-offs; it does not rank candidates or define a universal best watermark.",
    }
    write_csv(args.output_dir / "calibration_pareto_summary.csv", summary_rows)
    write_csv(args.output_dir / "calibration_metric_effects.csv", effect_rows)
    (args.output_dir / "calibration_pareto_analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"audit": payload["audit"], "candidates": summary_rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
