#!assets/env python3
"""Reproduce V3 redesign choices and familywise primary intervals.

The script reads calibration-only candidate tables to reproduce the two locked
work points. It then uses prompt-level independent-HQA effects to construct
Bonferroni simultaneous intervals for the two closed-loop primary contrasts.
No independent-HQA endpoint enters parameter selection.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


ALGORITHMS = {
    "ExpEdit": {
        "selected": "adaptive_mass_090",
        "endpoint": "delta_j__m_minus_u",
        "parameter": 0.90,
    },
    "PF": {
        "selected": "entropy_gate_150",
        "endpoint": "nll__m_minus_u",
        "parameter": 1.50,
    },
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def reproduce_selection(rows: list[dict[str, str]]) -> dict[str, Any]:
    baseline = next(row for row in rows if row["design"] == "baseline")
    auroc_floor = max(0.80, float(baseline["auroc"]) - 0.02)
    tpr_floor = float(baseline["tpr_at_calibration_5pct_fpr"]) - 0.10
    candidates = [row for row in rows if row["design"] != "baseline"]
    ranked: list[dict[str, Any]] = []
    for row in candidates:
        eligible = bool(
            float(row["auroc"]) >= auroc_floor
            and float(row["tpr_at_calibration_5pct_fpr"]) >= tpr_floor
        )
        if not eligible:
            continue
        if row["pareto_nondominated"].lower() != "true":
            continue
        rank = (
            int(row["quality_adverse_count"]),
            -float(row["auroc"]),
            -float(row["tpr_at_calibration_5pct_fpr"]),
            float(row["target_abs_m_minus_u"]),
            float(row["parameter"]),
        )
        ranked.append(
            {
                "design": row["design"],
                "parameter": float(row["parameter"]),
                "rank": list(rank),
                "adverse_count": int(row["quality_adverse_count"]),
                "auroc": float(row["auroc"]),
                "tpr_at_calibration_5pct_fpr": float(
                    row["tpr_at_calibration_5pct_fpr"]
                ),
                "target_abs_m_minus_u": float(row["target_abs_m_minus_u"]),
            }
        )
    ranked.sort(key=lambda row: tuple(row["rank"]))
    if not ranked:
        raise ValueError("No eligible nondominated candidate")
    return {
        "detector_gate": {
            "auroc_floor": auroc_floor,
            "tpr_floor_at_calibration_5pct_fpr": tpr_floor,
        },
        "selected": ranked[0],
        "ordered_candidates": ranked,
    }


def load_effect(path: Path, selected: str, endpoint: str) -> tuple[np.ndarray, np.ndarray]:
    rows = read_csv(path)
    baseline = {
        int(row["sample_id"]): float(row[endpoint])
        for row in rows
        if row["design"] == "baseline"
    }
    redesigned = {
        int(row["sample_id"]): float(row[endpoint])
        for row in rows
        if row["design"] == selected
    }
    common = sorted(set(baseline) & set(redesigned))
    if len(common) != 160:
        raise ValueError(f"Expected 160 common prompts, found {len(common)}")
    return (
        np.asarray([baseline[item] for item in common], dtype=float),
        np.asarray([redesigned[item] for item in common], dtype=float),
    )


def magnitude_reduction_draws(
    old: np.ndarray,
    new: np.ndarray,
    rng: np.random.Generator,
    draws: int,
) -> np.ndarray:
    estimates = np.empty(draws, dtype=float)
    for start in range(0, draws, 1000):
        size = min(1000, draws - start)
        indexes = rng.integers(0, len(old), size=(size, len(old)))
        estimates[start : start + size] = np.abs(old[indexes].mean(axis=1)) - np.abs(
            new[indexes].mean(axis=1)
        )
    return estimates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--calibration-root", type=Path)
    parser.add_argument("--validation-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20261019)
    args = parser.parse_args()

    if args.data_root is not None:
        calibration_root = args.calibration_root or args.data_root / "calibration_pareto"
        validation_root = args.validation_root or args.data_root / "external_hqa" / "analysis"
    else:
        if args.calibration_root is None or args.validation_root is None:
            parser.error(
                "provide --data-root or both --calibration-root and --validation-root"
            )
        calibration_root = args.calibration_root
        validation_root = args.validation_root
    selections: dict[str, Any] = {}
    primary: dict[str, Any] = {}
    rng = np.random.default_rng(args.seed)

    for algorithm, spec in ALGORITHMS.items():
        selection = reproduce_selection(
            read_csv(calibration_root / algorithm / "calibration_pareto_summary.csv")
        )
        selection["matches_locked_choice"] = bool(
            selection["selected"]["design"] == spec["selected"]
            and np.isclose(selection["selected"]["parameter"], spec["parameter"])
        )
        if not selection["matches_locked_choice"]:
            raise ValueError(f"{algorithm}: reproduced selection does not match lock")
        selections[algorithm] = selection

        old, new = load_effect(
            validation_root / algorithm / "prompt_effects.csv",
            spec["selected"],
            spec["endpoint"],
        )
        draws = magnitude_reduction_draws(old, new, rng, args.bootstrap)
        primary[algorithm] = {
            "endpoint": spec["endpoint"],
            "n_prompts": len(old),
            "old_abs_mean": abs(float(old.mean())),
            "new_abs_mean": abs(float(new.mean())),
            "magnitude_reduction": abs(float(old.mean())) - abs(float(new.mean())),
            "ci95_lower": float(np.quantile(draws, 0.025)),
            "ci95_upper": float(np.quantile(draws, 0.975)),
            "bonferroni_ci97_5_lower": float(np.quantile(draws, 0.0125)),
            "bonferroni_ci97_5_upper": float(np.quantile(draws, 0.9875)),
            "familywise_alpha": 0.05,
            "number_of_primary_claims": 2,
        }

    payload = {
        "selection_rule": {
            "scope": "calibration data only",
            "steps": [
                "retain candidates that passed the locked detector gate",
                "retain candidates non-dominated over the declared calibration objectives",
                "minimize the number of 95%-CI-supported adverse output endpoints",
                "break ties by higher AUROC, then higher TPR at 5% calibration-M FPR",
                "break remaining ties by smaller target absolute M-minus-U contrast, then smaller parameter value",
            ],
            "validation_data_used": False,
        },
        "selection_reproduction": selections,
        "primary_family": {
            "description": "two closed-loop target-reduction claims",
            "adjustment": "two-sided Bonferroni simultaneous intervals (97.5% per claim)",
            "results": primary,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
