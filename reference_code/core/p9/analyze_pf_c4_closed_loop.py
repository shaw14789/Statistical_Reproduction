#!assets/env python3
"""Analyze P8 calibration/test runs and lock redesign work points."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def words(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.casefold(), flags=re.UNICODE))


def jaccard(left: str, right: str) -> float:
    a, b = words(left), words(right)
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def cross(left: list[str], right: list[str]) -> float:
    return float(np.mean([jaccard(a, b) for a in left for b in right]))


def within(texts: list[str]) -> float:
    return float(
        np.mean(
            [jaccard(texts[a], texts[b]) for a, b in itertools.combinations(range(len(texts)), 2)]
        )
    )


def bootstrap_summary(
    values: np.ndarray,
    rng: np.random.Generator,
    draws: int,
) -> dict[str, float]:
    estimates = np.empty(draws, dtype=float)
    for start in range(0, draws, 1000):
        size = min(1000, draws - start)
        indexes = rng.integers(0, len(values), size=(size, len(values)))
        estimates[start : start + size] = values[indexes].mean(axis=1)
    quantiles = np.quantile(estimates, (0.05, 0.95, 0.025, 0.975))
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)),
        "ci90_lower": float(quantiles[0]),
        "ci90_upper": float(quantiles[1]),
        "ci95_lower": float(quantiles[2]),
        "ci95_upper": float(quantiles[3]),
    }


def magnitude_reduction_summary(
    old: np.ndarray,
    new: np.ndarray,
    rng: np.random.Generator,
    draws: int,
) -> dict[str, float]:
    estimates = np.empty(draws, dtype=float)
    for start in range(0, draws, 1000):
        size = min(1000, draws - start)
        indexes = rng.integers(0, len(old), size=(size, len(old)))
        estimates[start : start + size] = np.abs(old[indexes].mean(axis=1)) - np.abs(
            new[indexes].mean(axis=1)
        )
    quantiles = np.quantile(estimates, (0.05, 0.95, 0.025, 0.975))
    return {
        "old_abs_mean": abs(float(old.mean())),
        "new_abs_mean": abs(float(new.mean())),
        "magnitude_reduction": abs(float(old.mean())) - abs(float(new.mean())),
        "ci90_lower": float(quantiles[0]),
        "ci90_upper": float(quantiles[1]),
        "ci95_lower": float(quantiles[2]),
        "ci95_upper": float(quantiles[3]),
    }


def u_only_threshold(scores: np.ndarray, target_fpr: float) -> float:
    eligible = [
        value
        for value in np.unique(scores)
        if float(np.mean(scores >= value)) <= target_fpr + 1e-12
    ]
    return float(min(eligible)) if eligible else float(np.nextafter(scores.max(), np.inf))


def condition_pairs(algorithm: str, conditions: set[str]) -> list[dict[str, Any]]:
    if algorithm == "ExpEdit":
        pairs = [
            {
                "design": "baseline",
                "parameter": 12.0,
                "m": "fixed_m_topk12",
                "w": "fixed_w_topk12",
            }
        ]
        for condition in sorted(conditions):
            match = re.fullmatch(r"adaptive_m_mass(\d{3})", condition)
            if match:
                tag = match.group(1)
                pairs.append(
                    {
                        "design": f"adaptive_mass_{tag}",
                        "parameter": int(tag) / 100.0,
                        "m": condition,
                        "w": f"adaptive_w_mass{tag}",
                    }
                )
    else:
        pairs = [
            {"design": "baseline", "parameter": 0.0, "m": "full_m", "w": "full_w"}
        ]
        for condition in sorted(conditions):
            match = re.fullmatch(r"gated_m_h(\d{3})", condition)
            if match:
                tag = match.group(1)
                pairs.append(
                    {
                        "design": f"entropy_gate_{tag}",
                        "parameter": int(tag) / 100.0,
                        "m": condition,
                        "w": f"gated_w_h{tag}",
                    }
                )
    for pair in pairs:
        if pair["m"] not in conditions or pair["w"] not in conditions:
            raise ValueError(f"Incomplete condition pair: {pair}")
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("ExpEdit", "PF"), required=True)
    parser.add_argument("--stage", choices=("calibration", "test"), required=True)
    parser.add_argument("--generation-dir", type=Path, required=True)
    parser.add_argument("--generation-workers", type=int, required=True)
    parser.add_argument("--quality-dir", type=Path, required=True)
    parser.add_argument("--quality-shards", type=int, required=True)
    parser.add_argument("--detection-dir", type=Path)
    parser.add_argument("--detection-workers", type=int, default=0)
    parser.add_argument("--sample-start", type=int, required=True)
    parser.add_argument("--n-samples", type=int, required=True)
    parser.add_argument("--seed-runs", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--locked-selection", type=Path)
    parser.add_argument("--bootstrap", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--absolute-auroc-floor", type=float, default=0.80)
    parser.add_argument("--auroc-loss-tolerance", type=float, default=0.02)
    parser.add_argument("--tpr-loss-tolerance", type=float, default=0.10)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_ids = list(range(args.sample_start, args.sample_start + args.n_samples))
    rng = np.random.default_rng(args.seed)
    locked_payload = None
    if args.stage == "test":
        if args.locked_selection is None:
            raise ValueError("Test analysis requires --locked-selection")
        locked_payload = json.loads(args.locked_selection.read_text(encoding="utf-8"))
        if locked_payload.get("status") != "locked":
            raise ValueError("Locked calibration record has no selected redesign")

    generation_rows: list[dict[str, Any]] = []
    generation_files = []
    for worker in range(args.generation_workers):
        path = args.generation_dir / f"worker_{worker}.jsonl"
        generation_files.append(path)
        generation_rows.extend(load_jsonl(path))
    failures = [row for row in generation_rows if row.get("status") != "ok"]
    successful = [row for row in generation_rows if row.get("status") == "ok"]
    generation = {
        (int(row["sample_id"]), int(row["seed_run"]), str(row["condition"])): row
        for row in successful
    }
    if len(generation) != len(successful):
        raise ValueError("Duplicate generation records")
    conditions = {key[2] for key in generation}
    pairs = condition_pairs(args.algorithm, conditions)
    expected = len(sample_ids) * args.seed_runs * len(conditions)
    if len(generation) != expected or failures:
        raise ValueError(
            f"Generation is incomplete: expected={expected}, ok={len(generation)}, failures={len(failures)}"
        )

    quality_rows: list[dict[str, Any]] = []
    quality_files = []
    for shard in range(args.quality_shards):
        path = args.quality_dir / f"shard_{shard}.jsonl"
        quality_files.append(path)
        quality_rows.extend(load_jsonl(path))
    quality_success = [row for row in quality_rows if row.get("status") == "ok"]
    quality = {
        (int(row["sample_id"]), int(row["seed_run"]), str(row["condition"])): row
        for row in quality_success
    }
    if len(quality) != expected or len(quality) != len(quality_success):
        raise ValueError(
            f"Quality scores are incomplete: expected={expected}, unique={len(quality)}, rows={len(quality_success)}"
        )

    if args.algorithm == "ExpEdit":
        if args.detection_dir is None or args.detection_workers < 1:
            raise ValueError("ExpEdit analysis requires detection score shards")
        detection_rows: list[dict[str, Any]] = []
        detection_files = []
        for worker in range(args.detection_workers):
            path = args.detection_dir / f"worker_{worker}.jsonl"
            detection_files.append(path)
            detection_rows.extend(load_jsonl(path))
        detection_success = [row for row in detection_rows if row.get("status") == "ok"]
        detection = {
            (int(row["sample_id"]), int(row["seed_run"]), str(row["condition"])): float(
                row["evidence_score"]
            )
            for row in detection_success
        }
        if len(detection) != expected or len(detection) != len(detection_success):
            raise ValueError("ExpEdit detection scores are incomplete")
    else:
        detection_files = generation_files
        detection = {
            key: float(row["normalized_detection_score"])
            for key, row in generation.items()
            if row.get("normalized_detection_score") is not None
        }
        required_detection_keys = {
            (sample_id, run, condition)
            for sample_id in sample_ids
            for run in range(args.seed_runs)
            for pair in pairs
            for condition in (pair["m"], pair["w"])
        }
        missing_detection = sorted(required_detection_keys - set(detection))
        if missing_detection:
            raise ValueError(
                "PF M/W detection scores are incomplete: "
                f"missing={missing_detection[:10]} total={len(missing_detection)}"
            )

    prompt_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    endpoint_arrays: dict[tuple[str, str, str], np.ndarray] = {}
    descriptor_fields = (
        "repeated_token_fraction",
        "repeated_token_4gram_fraction",
        "mean_full_entropy",
        "mean_effective_entropy",
        "mean_support_size",
        "mean_retained_mass",
    )
    if args.algorithm == "PF":
        descriptor_fields = (*descriptor_fields, "pf_active_fraction")

    for pair in pairs:
        collected: dict[tuple[str, str], list[float]] = {}
        for sample_id in sample_ids:
            u_texts = [
                str(generation[(sample_id, run, "standard_u")]["text"])
                for run in range(args.seed_runs)
            ]
            m_texts = [
                str(generation[(sample_id, run, pair["m"])]["text"])
                for run in range(args.seed_runs)
            ]
            w_texts = [
                str(generation[(sample_id, run, pair["w"])]["text"])
                for run in range(args.seed_runs)
            ]
            delta_values = {
                "w_minus_u": cross(w_texts, u_texts) - within(u_texts),
                "m_minus_u": cross(m_texts, u_texts) - within(u_texts),
                "w_minus_m": cross(w_texts, m_texts) - within(m_texts),
            }
            for contrast, value in delta_values.items():
                collected.setdefault(("delta_j", contrast), []).append(value)
            for metric in ("rouge_l_f1", "nll"):
                u = np.asarray(
                    [quality[(sample_id, run, "standard_u")][metric] for run in range(args.seed_runs)],
                    dtype=float,
                )
                m = np.asarray(
                    [quality[(sample_id, run, pair["m"])][metric] for run in range(args.seed_runs)],
                    dtype=float,
                )
                w = np.asarray(
                    [quality[(sample_id, run, pair["w"])][metric] for run in range(args.seed_runs)],
                    dtype=float,
                )
                for contrast, value in {
                    "w_minus_u": float(w.mean() - u.mean()),
                    "m_minus_u": float(m.mean() - u.mean()),
                    "w_minus_m": float(w.mean() - m.mean()),
                }.items():
                    collected.setdefault((metric, contrast), []).append(value)
            for field in descriptor_fields:
                u = np.mean(
                    [float(generation[(sample_id, run, "standard_u")][field]) for run in range(args.seed_runs)]
                )
                m = np.mean(
                    [float(generation[(sample_id, run, pair["m"])][field]) for run in range(args.seed_runs)]
                )
                w = np.mean(
                    [float(generation[(sample_id, run, pair["w"])][field]) for run in range(args.seed_runs)]
                )
                for contrast, value in {
                    "w_minus_u": float(w - u),
                    "m_minus_u": float(m - u),
                    "w_minus_m": float(w - m),
                }.items():
                    collected.setdefault((field, contrast), []).append(value)

            row = {
                "algorithm": args.algorithm,
                "stage": args.stage,
                "design": pair["design"],
                "parameter": pair["parameter"],
                "sample_id": sample_id,
            }
            for (endpoint, contrast), values in collected.items():
                if len(values) == sample_ids.index(sample_id) + 1:
                    row[f"{endpoint}__{contrast}"] = values[-1]
            prompt_rows.append(row)

        for (endpoint, contrast), values in collected.items():
            array = np.asarray(values, dtype=float)
            endpoint_arrays[(pair["design"], endpoint, contrast)] = array
            summary_rows.append(
                {
                    "algorithm": args.algorithm,
                    "stage": args.stage,
                    "design": pair["design"],
                    "parameter": pair["parameter"],
                    "endpoint": endpoint,
                    "contrast": contrast,
                    "n_prompts": len(array),
                    **bootstrap_summary(array, rng, args.bootstrap),
                }
            )

    detection_rows_out: list[dict[str, Any]] = []
    detection_by_design: dict[str, dict[str, float]] = {}
    detection_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for pair in pairs:
        m_scores = np.asarray(
            [
                np.mean([detection[(sample_id, run, pair["m"])] for run in range(args.seed_runs)])
                for sample_id in sample_ids
            ],
            dtype=float,
        )
        w_scores = np.asarray(
            [
                np.mean([detection[(sample_id, run, pair["w"])] for run in range(args.seed_runs)])
                for sample_id in sample_ids
            ],
            dtype=float,
        )
        labels = np.r_[np.zeros(len(m_scores), dtype=int), np.ones(len(w_scores), dtype=int)]
        auroc = float(roc_auc_score(labels, np.r_[m_scores, w_scores]))
        if locked_payload is None:
            threshold = u_only_threshold(m_scores, args.target_fpr)
            threshold_source = "current calibration M"
        elif pair["design"] == "baseline":
            threshold = float(locked_payload["baseline"]["detector"]["threshold"])
            threshold_source = "locked calibration baseline M"
        else:
            locked_candidate = next(
                row
                for row in locked_payload["candidates"]
                if row["design"] == pair["design"]
            )
            threshold = float(locked_candidate["detector"]["threshold"])
            threshold_source = "locked calibration candidate M"
        fpr = float(np.mean(m_scores >= threshold))
        tpr = float(np.mean(w_scores >= threshold))
        precision = tpr / (tpr + fpr) if tpr + fpr else 0.0
        f1 = 2.0 * precision * tpr / (precision + tpr) if precision + tpr else 0.0
        result = {
            "auroc": auroc,
            "threshold": threshold,
            "threshold_source": threshold_source,
            "fpr": fpr,
            "tpr": tpr,
            "specificity": 1.0 - fpr,
            "precision": precision,
            "f1": f1,
            "balanced_accuracy": 0.5 * (tpr + 1.0 - fpr),
            "mean_m_score": float(m_scores.mean()),
            "mean_w_score": float(w_scores.mean()),
        }
        detection_by_design[pair["design"]] = result
        detection_arrays[pair["design"]] = (m_scores, w_scores)
        detection_rows_out.append(
            {
                "algorithm": args.algorithm,
                "stage": args.stage,
                "design": pair["design"],
                "parameter": pair["parameter"],
                "n_prompts": len(m_scores),
                **result,
            }
        )

    primary_endpoint = "delta_j" if args.algorithm == "ExpEdit" else "nll"
    secondary_endpoint = "nll" if args.algorithm == "ExpEdit" else "rouge_l_f1"
    baseline_primary = endpoint_arrays[("baseline", primary_endpoint, "m_minus_u")]
    reduction_rows = []
    for pair in pairs:
        if pair["design"] == "baseline":
            continue
        candidate = endpoint_arrays[(pair["design"], primary_endpoint, "m_minus_u")]
        reduction_rows.append(
            {
                "algorithm": args.algorithm,
                "stage": args.stage,
                "design": pair["design"],
                "parameter": pair["parameter"],
                "target_endpoint": primary_endpoint,
                **magnitude_reduction_summary(
                    baseline_primary, candidate, rng, args.bootstrap
                ),
            }
        )

    write_csv(args.output_dir / "prompt_effects.csv", prompt_rows)
    write_csv(args.output_dir / "endpoint_summary.csv", summary_rows)
    write_csv(args.output_dir / "detection_summary.csv", detection_rows_out)
    write_csv(args.output_dir / "target_magnitude_reduction.csv", reduction_rows)

    selection_payload = None
    if args.stage == "calibration":
        baseline_detection = detection_by_design["baseline"]
        auroc_floor = max(
            args.absolute_auroc_floor,
            baseline_detection["auroc"] - args.auroc_loss_tolerance,
        )
        tpr_floor = baseline_detection["tpr"] - args.tpr_loss_tolerance
        candidates = []
        for pair in pairs:
            if pair["design"] == "baseline":
                continue
            detection_result = detection_by_design[pair["design"]]
            primary = endpoint_arrays[(pair["design"], primary_endpoint, "m_minus_u")]
            secondary = endpoint_arrays[(pair["design"], secondary_endpoint, "m_minus_u")]
            tertiary_name = "repeated_token_4gram_fraction" if args.algorithm == "ExpEdit" else "delta_j"
            tertiary = endpoint_arrays[(pair["design"], tertiary_name, "m_minus_u")]
            eligible = bool(
                detection_result["auroc"] >= auroc_floor
                and detection_result["tpr"] >= tpr_floor
            )
            candidates.append(
                {
                    **pair,
                    "eligible": eligible,
                    "detector": detection_result,
                    "objective": {
                        "primary_endpoint": primary_endpoint,
                        "primary_abs_m_minus_u": abs(float(primary.mean())),
                        "secondary_endpoint": secondary_endpoint,
                        "secondary_abs_m_minus_u": abs(float(secondary.mean())),
                        "tertiary_endpoint": tertiary_name,
                        "tertiary_abs_m_minus_u": abs(float(tertiary.mean())),
                    },
                }
            )
        eligible = [row for row in candidates if row["eligible"]]
        selected = (
            min(
                eligible,
                key=lambda row: (
                    row["objective"]["primary_abs_m_minus_u"],
                    row["objective"]["secondary_abs_m_minus_u"],
                    row["objective"]["tertiary_abs_m_minus_u"],
                    row["parameter"],
                ),
            )
            if eligible
            else None
        )
        selection_payload = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "locked" if selected is not None else "no_eligible_candidate",
            "algorithm": args.algorithm,
            "split": {
                "role": "calibration only",
                "sample_start": args.sample_start,
                "n_samples": args.n_samples,
            },
            "selection_rule": {
                "primary_endpoint": primary_endpoint,
                "secondary_endpoint": secondary_endpoint,
                "absolute_auroc_floor": args.absolute_auroc_floor,
                "relative_auroc_loss_tolerance": args.auroc_loss_tolerance,
                "relative_tpr_loss_tolerance": args.tpr_loss_tolerance,
                "realized_auroc_floor": auroc_floor,
                "realized_tpr_floor": tpr_floor,
                "target_fpr": args.target_fpr,
            },
            "baseline": {"design": "baseline", "detector": baseline_detection},
            "candidates": candidates,
            "selected": selected,
            "source_sha256": {
                path.name: sha256(path)
                for path in [*generation_files, *quality_files, *detection_files]
            },
        }
        atomic_json(args.output_dir / "locked_selection.json", selection_payload)
    else:
        assert locked_payload is not None
        selected_design = str(locked_payload["selected"]["design"])
        available = {pair["design"] for pair in pairs}
        if selected_design not in available:
            raise ValueError(
                f"Test conditions do not contain locked design {selected_design}: {sorted(available)}"
            )
        baseline_detector = detection_by_design["baseline"]
        selected_detector = detection_by_design[selected_design]
        reduction = next(row for row in reduction_rows if row["design"] == selected_design)
        pointwise_support = bool(
            reduction["magnitude_reduction"] > 0 and reduction["ci95_lower"] > 0
        )
        selection_payload = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "algorithm": args.algorithm,
            "stage": "independent test",
            "locked_design": selected_design,
            "target_endpoint": primary_endpoint,
            "paper_level_primary_inference": (
                "computed jointly across ExpEdit and PF by "
                "audit_v3_decision_inference.py using Bonferroni 97.5% intervals"
            ),
            "target_reduction": reduction,
            "detector_transfer": {
                "baseline": baseline_detector,
                "selected": selected_detector,
                "threshold_rule": (
                    "each design-specific calibration-M threshold transferred without "
                    "refitting under the shared target-FPR selection procedure"
                ),
                "external_noninferiority_margin": None,
                "retained_discrimination": bool(selected_detector["auroc"] > 0.5),
                "retained_discrimination_definition": "descriptive external AUROC above 0.5; not a noninferiority gate",
            },
            "pointwise_target_reduction_supported": pointwise_support,
        }
        atomic_json(args.output_dir / "test_verdict.json", selection_payload)

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": args.algorithm,
        "stage": args.stage,
        "audit": {
            "expected_generation_records": expected,
            "complete_generation_records": len(generation),
            "quality_records": len(quality),
            "detection_records": len(detection),
            "required_mw_detection_records": len(required_detection_keys)
            if args.algorithm == "PF"
            else expected,
            "unscored_standard_u_detection_records": (
                expected - len(detection) if args.algorithm == "PF" else 0
            ),
            "failed_generation_records": len(failures),
        },
        "conditions": sorted(conditions),
        "pairs": pairs,
        "endpoint_summaries": summary_rows,
        "detection_summaries": detection_rows_out,
        "target_reductions": reduction_rows,
        "selection_or_verdict": selection_payload,
    }
    atomic_json(args.output_dir / "analysis.json", payload)
    print(
        json.dumps(
            {
                "audit": payload["audit"],
                "detection": detection_rows_out,
                "target_reductions": reduction_rows,
                "selection_or_verdict": selection_payload,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
