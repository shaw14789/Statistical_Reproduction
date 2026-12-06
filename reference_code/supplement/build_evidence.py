#!assets/env python3
"""Build the bounded ESWA minor-revision evidence tables from saved records.

This script does not run generation, scoring, timing, or Monte Carlo simulation.
It reaggregates saved detector scores and indexes archived statistical outputs.
"""

from __future__ import annotations

import csv
import glob
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score


PACKAGE = Path("assets/ESWA_MINOR_REVISION_EVIDENCE_20261030")
OUTPUT = PACKAGE / "outputs"
RECORDS = PACKAGE / "records"
REPRO = Path(
    "assets/watermark_paper_rewrite_20261006"
    "anonymous_reproducibility_package_v3_final"
)
P8 = Path("assets/p8_attribution_guided_redesign")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fields: list[str] | None = None,
    delimiter: str = ",",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty table: {path}")
    fieldnames = fields or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, extrasaction="ignore", delimiter=delimiter
        )
        writer.writeheader()
        writer.writerows(rows)


def load_jsonl(pattern: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for filename in sorted(glob.glob(pattern)):
        path = Path(filename)
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    row["_source_file"] = str(path)
                    rows.append(row)
    return rows


DETECTION_SPECS = {
    "ExpEdit": {
        "score_field": "evidence_score",
        "cal_pattern": str(P8 / "calibration_scores/ExpEdit/detection/worker_*.jsonl"),
        "test_pattern": str(P8 / "external_hqa/scores/ExpEdit/detection/worker_*.jsonl"),
        "lock": Path("assets/external_lock_expedit.json"),
        "versions": [
            ("original", "baseline", "fixed_m_topk12", "fixed_w_topk12"),
            ("adaptive_mass_090", "adaptive_mass_090", "adaptive_m_mass090", "adaptive_w_mass090"),
        ],
    },
    "PF": {
        "score_field": "normalized_detection_score",
        "cal_pattern": str(P8 / "calibration/PF/worker_*.jsonl"),
        "test_pattern": str(P8 / "external_hqa/generation/PF/worker_*.jsonl"),
        "lock": Path("assets/external_lock_pf.json"),
        "versions": [
            ("original", "baseline", "full_m", "full_w"),
            ("entropy_gate_150", "entropy_gate_150", "gated_m_h150", "gated_w_h150"),
        ],
    },
}


def locked_detector(lock: dict[str, Any], design: str) -> dict[str, Any]:
    if design == "baseline":
        return lock["baseline"]["detector"]
    return next(row["detector"] for row in lock["candidates"] if row["design"] == design)


def aggregate_detection() -> None:
    response_rows: list[dict[str, Any]] = []
    prompt_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for algorithm, spec in DETECTION_SPECS.items():
        lock = read_json(spec["lock"])
        stage_rows = {
            "calibration": load_jsonl(spec["cal_pattern"]),
            "test": load_jsonl(spec["test_pattern"]),
        }
        for version, design, m_condition, w_condition in spec["versions"]:
            detector = locked_detector(lock, design)
            threshold = float(detector["threshold"])
            stage_metrics: dict[str, dict[str, Any]] = {}
            for stage, all_rows in stage_rows.items():
                expected_prompts = 40 if stage == "calibration" else 160
                selected = [
                    row for row in all_rows
                    if row.get("condition") in (m_condition, w_condition)
                ]
                failed = [row for row in selected if row.get("status") != "ok"]
                ok = [row for row in selected if row.get("status") == "ok"]
                grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
                seen: set[tuple[str, int, int]] = set()
                for row in ok:
                    condition = str(row["condition"])
                    sample_id = int(row["sample_id"])
                    seed_run = int(row["seed_run"])
                    key = (condition, sample_id, seed_run)
                    if key in seen:
                        raise ValueError(f"Duplicate detector score: {algorithm} {stage} {key}")
                    seen.add(key)
                    score = float(row[spec["score_field"]])
                    class_label = "M_negative" if condition == m_condition else "W_positive"
                    grouped[(condition, sample_id)].append(score)
                    response_rows.append(
                        {
                            "algorithm": algorithm,
                            "version": version,
                            "design": design,
                            "stage": stage,
                            "class_label": class_label,
                            "condition": condition,
                            "sample_id": sample_id,
                            "seed_run": seed_run,
                            "score_field": spec["score_field"],
                            "score": repr(score),
                            "status": row["status"],
                            "source_file": row["_source_file"],
                        }
                    )
                expected_keys = {
                    (condition, sample_id, seed_run)
                    for condition in (m_condition, w_condition)
                    for sample_id in range(expected_prompts)
                    for seed_run in range(3)
                }
                missing = expected_keys - seen
                extra = seen - expected_keys
                if failed or missing or extra:
                    raise ValueError(
                        f"Incomplete detection records {algorithm}/{version}/{stage}: "
                        f"failed={len(failed)} missing={len(missing)} extra={len(extra)}"
                    )
                for condition in (m_condition, w_condition):
                    for sample_id in range(expected_prompts):
                        scores = grouped[(condition, sample_id)]
                        if len(scores) != 3:
                            raise ValueError("Expected exactly three seed scores per prompt and class")
                        prompt_rows.append(
                            {
                                "algorithm": algorithm,
                                "version": version,
                                "design": design,
                                "stage": stage,
                                "class_label": "M_negative" if condition == m_condition else "W_positive",
                                "condition": condition,
                                "sample_id": sample_id,
                                "seed_count": len(scores),
                                "aggregation": "arithmetic mean across three seed_run scores",
                                "prompt_mean_score": repr(float(np.mean(scores))),
                            }
                        )
                m_scores = np.asarray(
                    [np.mean(grouped[(m_condition, sample_id)]) for sample_id in range(expected_prompts)]
                )
                w_scores = np.asarray(
                    [np.mean(grouped[(w_condition, sample_id)]) for sample_id in range(expected_prompts)]
                )
                labels = np.r_[np.zeros(expected_prompts), np.ones(expected_prompts)]
                auroc = float(roc_auc_score(labels, np.r_[m_scores, w_scores]))
                fp = int(np.count_nonzero(m_scores >= threshold))
                tp = int(np.count_nonzero(w_scores >= threshold))
                stage_metrics[stage] = {
                    "n_prompts": expected_prompts,
                    "raw_per_class": expected_prompts * 3,
                    "auroc": auroc,
                    "fpr": fp / expected_prompts,
                    "tpr": tp / expected_prompts,
                    "fp": fp,
                    "tn": expected_prompts - fp,
                    "tp": tp,
                    "fn": expected_prompts - tp,
                    "excluded": len(failed) + len(missing),
                }
            cal = stage_metrics["calibration"]
            test = stage_metrics["test"]
            if not math.isclose(cal["fpr"], float(detector["fpr"]), abs_tol=1e-15):
                raise ValueError(f"Calibration FPR mismatch for {algorithm}/{version}")
            if not math.isclose(cal["tpr"], float(detector["tpr"]), abs_tol=1e-15):
                raise ValueError(f"Calibration TPR mismatch for {algorithm}/{version}")
            summary_rows.append(
                {
                    "algorithm": algorithm,
                    "version": version,
                    "design": design,
                    "m_condition": m_condition,
                    "w_condition": w_condition,
                    "negative_class_definition": f"mechanism-matched M ({m_condition})",
                    "score_field": spec["score_field"],
                    "score_direction": "higher score indicates more W-like; positive if score >= threshold",
                    "aggregation_rule": "mean three response scores within prompt and class before AUROC/threshold metrics",
                    "calibration_prompts_per_class": cal["n_prompts"],
                    "calibration_response_scores_per_class": cal["raw_per_class"],
                    "test_prompts_per_class": test["n_prompts"],
                    "test_response_scores_per_class": test["raw_per_class"],
                    "threshold_full_precision": repr(threshold),
                    "threshold_source": (
                        f"{detector['threshold_source']} when lock was created; "
                        "applied unchanged to test scores from the saved lock"
                    ),
                    "threshold_lock_file": str(spec["lock"]),
                    "calibration_auroc": repr(cal["auroc"]),
                    "calibration_fpr": repr(cal["fpr"]),
                    "calibration_tpr": repr(cal["tpr"]),
                    "test_auroc": repr(test["auroc"]),
                    "test_fpr": repr(test["fpr"]),
                    "test_tpr": repr(test["tpr"]),
                    "test_tp": test["tp"],
                    "test_fp": test["fp"],
                    "test_tn": test["tn"],
                    "test_fn": test["fn"],
                    "excluded_response_scores": cal["excluded"] + test["excluded"],
                    "exclusion_reason": "none" if cal["excluded"] + test["excluded"] == 0 else "failed or missing saved score",
                    "calibration_score_source": spec["cal_pattern"],
                    "test_score_source": spec["test_pattern"],
                }
            )

    write_csv(OUTPUT / "HQA_DETECTION_RESPONSE_SCORES.csv", response_rows)
    write_csv(OUTPUT / "HQA_DETECTION_PROMPT_SCORES.csv", prompt_rows)
    write_csv(OUTPUT / "HQA_DETECTION_SUMMARY.csv", summary_rows)


def build_simulation_definition() -> None:
    base = REPRO / "data/control_mismatch_simulation"
    config = read_json(base / "simulation_config.json")
    summary = read_csv(base / "control_mismatch_simulation_summary.csv")
    required = []
    for repeat_u, estimator in ((1, "repeated_standard_U"), (20, "repeated_standard_U"), (1, "mechanism_matched_M")):
        row = next(
            row for row in summary
            if row["scenario"] == "mismatch_nonzero"
            and int(row["repeat_u"]) == repeat_u
            and row["estimator"] == estimator
        )
        required.append(row)
    sensitivity = read_csv(base / "control_mismatch_sensitivity_grid.csv")
    unique_configs = {
        (
            row["decoder_mean"], row["key_mean"], row["decoder_heterogeneity_sd"],
            row["response_sd"], row["repeat_u"],
        )
        for row in sensitivity
    }
    payload = {
        "figure": "Figure 2 / figure_control_mismatch_simulation",
        "source_code": str(REPRO / "code/control_mismatch_simulation.py"),
        "panel_a": {
            "point": "arithmetic mean of the estimator across 5,000 simulated studies",
            "error_bar": "2.5th and 97.5th empirical quantiles of the estimator across the 5,000 studies",
            "probability_level": 0.95,
            "not_mean_confidence_interval": True,
            "code_lines": "288-307; summary fields mean_estimate, sampling_q025, sampling_q975",
        },
        "panel_b": {
            "point": "empirical coverage of the true conditional keyed mean across 5,000 studies",
            "error_bar": "two-sided 95% Wilson binomial interval for the coverage rate",
            "code_lines": "91-97 and 331-358",
        },
        "panel_c": {
            "point": "empirical false keyed-attribution rate across 5,000 studies",
            "error_bar": "two-sided 95% Wilson binomial interval for the rejection rate",
            "code_lines": "91-97 and 360-405",
        },
        "repeats": {
            "U": config["u_repeats"],
            "M_fixed": config["m_repeats"],
            "W_fixed": config["w_repeats"],
            "note": "Only U repeats vary along the x-axis; M and W remain fixed at three per prompt.",
        },
        "core_configuration": config,
        "required_archived_rows": required,
        "required_values": {
            "standard_U_coverage_U1": float(required[0]["coverage"]),
            "standard_U_coverage_U20": float(required[1]["coverage"]),
            "matched_M_coverage": float(required[2]["coverage"]),
        },
        "sensitivity_grid": {
            "generation_configurations": len(unique_configs),
            "estimator_rows": len(sensitivity),
            "expected_generation_configurations": 567,
            "expected_estimator_rows": 1134,
            "parameters_varied": config["sensitivity_grid"],
            "source": str(base / "control_mismatch_sensitivity_grid.csv"),
            "note": "567 generation configurations x two estimators = 1,134 estimator rows.",
        },
        "sesoi_grid": {
            "source": str(REPRO / "data/equivalence_sensitivity/sesoi_sensitivity.csv"),
            "purpose": "Empirical equivalence-decision sensitivity to candidate SESOI margins.",
            "parameters_varied": {
                "Delta J and ROUGE-L margins": [0.0025, 0.005, 0.0075, 0.01, 0.02],
                "NLL margins": [0.01, 0.025, 0.05, 0.1, 0.25, 0.5],
            },
            "distinction": "This grid changes equivalence margins on archived empirical intervals; it is separate from the identification-simulation parameter grid.",
        },
    }
    if len(unique_configs) != 567 or len(sensitivity) != 1134:
        raise ValueError("Unexpected sensitivity-grid dimensions")
    expected = [0.5062, 0.1332, 0.9498]
    observed = list(payload["required_values"].values())
    if not np.allclose(observed, expected, atol=0, rtol=0):
        raise ValueError(f"Archived Figure 2 values changed: {observed}")
    (OUTPUT / "SIMULATION_FIGURE_DEFINITION.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def holm_row(
    analysis_id: str,
    setting: str,
    endpoint: str,
    contrast: str,
    family_id: str,
    family_size: int,
    statistic: Any,
    permutations: int,
    raw_p: Any,
    adjusted_p: Any,
    source_result: Path,
    source_script: Path,
    source_lines: str,
    seed: int,
    test_method: str = "paired prompt-level sign-flip",
) -> dict[str, Any]:
    return {
        "analysis_id": analysis_id,
        "setting": setting,
        "endpoint": endpoint,
        "contrast_definition": contrast,
        "family_id": family_id,
        "family_size": family_size,
        "test_method": test_method,
        "sidedness": "two-sided",
        "statistic": statistic,
        "sign_flip_draws": permutations if test_method == "paired prompt-level sign-flip" else "NOT_APPLICABLE",
        "random_seed": seed,
        "monte_carlo_p_rule": "(extreme + 1) / (draws + 1)" if test_method == "paired prompt-level sign-flip" else "see source script",
        "raw_p": raw_p,
        "holm_adjusted_p": adjusted_p,
        "source_result": str(source_result),
        "source_script": str(source_script),
        "source_lines": source_lines,
        "assumption": "Prompt-level paired differences are sign-exchangeable under the null (often motivated by symmetry); a zero mean alone is insufficient.",
    }


def build_holm_families() -> None:
    rows: list[dict[str, Any]] = []
    data = REPRO / "data"

    strength = data / "strength_matched_strict/strength_matched_algorithms.csv"
    for row in read_csv(strength):
        rows.append(holm_row(
            "strength_matched_delta_j", "Meditron-HQA2 held-out", "Delta J",
            f"{row['algorithm']} W versus repeated standard U", "strength_matched_algorithms_4", 4,
            row["delta_j_mean"], 100000, row["permutation_p"], row["holm_p"], strength,
            Path("assets/analyze_strength_matched.py"), "56-67, 214-215, 252-253", 20261004,
        ))
    pairwise = data / "strength_matched_strict/strength_matched_pairwise.csv"
    for row in read_csv(pairwise):
        rows.append(holm_row(
            "strength_matched_pairwise", "Meditron-HQA2 held-out", "Delta J",
            f"{row['algorithm_a']} minus {row['algorithm_b']}", "strength_matched_pairwise_6", 6,
            row["mean_a_minus_b"], 100000, row["permutation_p"], row["holm_p"], pairwise,
            Path("assets/analyze_strength_matched.py"), "56-67, 214-215, 255-267", 20261004,
        ))

    quality = data / "quality_endpoints/quality_formal_tests.csv"
    for row in read_csv(quality):
        contrast = f"{row['algorithm']} W minus mean of five U runs"
        for family_id, family_size, adjusted in (
            (f"quality_{row['metric']}_algorithms_4", 4, row["p_holm_within_metric"]),
            ("quality_all_endpoints_8", 8, row["p_holm_all_8"]),
        ):
            rows.append(holm_row(
                "quality_formal", "Meditron-HQA2 held-out", row["metric"], contrast,
                family_id, family_size, row["mean_effect"], 200000, row["p_sign_flip"], adjusted,
                quality, Path("assets/analyze_quality_formal.py"),
                "33-46, 89-90, 107-128", 20261004,
            ))

    for analysis_id, source, script, seed, permutations in (
        ("expedit_topk12_mechanism", data / "expedit_topk12/expedit_mechanism_summary.csv", Path("assets/analyze_expedit_mechanism.py"), 20261005, 200000),
        ("pf_mechanism", data / "pf_analysis/pf_mechanism_summary.csv", Path("assets/analyze_pf.py"), 20261013, 200000),
    ):
        for row in read_csv(source):
            rows.append(holm_row(
                analysis_id, "Meditron-HQA2 mechanism attribution", "Delta J", row["endpoint"],
                f"{analysis_id}_all4", 4, row["mean"], permutations, row["p_sign_flip"], row["p_holm_all4"],
                source, script, "sign_flip/holm functions and four prespecified endpoint summaries", seed,
            ))

    blocked = data / "p6_blocked_delta_j/blocked_delta_j_summary.csv"
    for row in read_csv(blocked):
        rows.append(holm_row(
            "expedit_contemporaneous_components", "prospective same-run ExpEdit", "Delta J",
            f"{row['left_condition']} minus {row['reference_condition']}", "expedit_components_all5", 5,
            row["mean_delta_j"], 200000, row["p_sign_flip"], row["p_holm_all5"], blocked,
            Path("assets/analyze_expedit_blocked.py"), "24-30, 52-53, 91-110, 148-180", 20261014,
        ))

    multi_w = data / "multi_w/multi_w_clustered_summary.csv"
    for row in read_csv(multi_w):
        rows.append(holm_row(
            "multi_w_fixed_key", "three W trajectories and five U runs", "Delta J",
            f"{row['algorithm']} prompt-averaged W minus repeated U", "multi_w_algorithms_4", 4,
            row["mean_delta_j"], 100000, row["sign_flip_p_raw"], row["sign_flip_p_holm"], multi_w,
            Path("assets/analyze_multi_w.py"), "83-95, 378-379, family correction in main", 20261004,
        ))

    truncation = data / "truncation_formal/truncation_formal_cells.csv"
    for row in read_csv(truncation):
        contrast = f"{row['algorithm']} {row['setting']}: W/U Jaccard minus saved repeated-U baseline"
        for family_id, family_size, adjusted in (
            (f"truncation_{row['algorithm']}_settings_4", 4, row["p_holm_algorithm4"]),
            ("truncation_all_cells_12", 12, row["p_holm_all12"]),
        ):
            rows.append(holm_row(
                "decoding_truncation", "200-prompt archived truncation sweep", "Delta J", contrast,
                family_id, family_size, row["delta_j_mean"], 200000, row["p_sign_flip"], adjusted,
                truncation, Path("assets/reanalyze_truncation.py"), "29-48, 61-62, 91-121", 20261005,
            ))

    cross_key = data / "cross_key/cross_key_pairwise.csv"
    for row in read_csv(cross_key):
        rows.append(holm_row(
            "cross_key_pairwise", "four fixed keys x two seeds", "Delta J",
            f"{row['algorithm']} key {row['key_a']} minus key {row['key_b']}",
            f"cross_key_{row['algorithm']}_pairwise_6", 6, row["mean_a_minus_b"], 100000,
            row["p_raw"], row["p_holm_within_algorithm"], cross_key,
            Path("assets/analyze_cross_key.py"), "223-228 and within-algorithm Holm block", 20261005,
        ))

    write_csv(OUTPUT / "HOLM_FAMILIES.csv", rows)


def build_timing_metadata() -> None:
    efficiency = P8 / "external_hqa/efficiency"
    payload: dict[str, Any] = {
        "evidence_type": "read archived independent 20-prompt paired timing benchmark",
        "not_rerun": True,
        "shared": {
            "model": {"value": "assets/meditron-7b", "source": "assets/launch_efficiency_benchmark.sh:5"},
            "gpu_model": {"value": "NOT_RECORDED", "source": "no GPU model field in launcher, logs, or per-prompt records"},
            "gpu_count_per_worker": {"value": 1, "source": "device_map={'': 0} and one CUDA_VISIBLE_DEVICES index per worker"},
            "concurrent_workers": {"value": 4, "source": "assets/launch_efficiency_benchmark.sh:11-24"},
            "external_parallel_load": {"value": "NOT_RECORDED", "source": "no contemporaneous system-load or GPU-process snapshot in benchmark records"},
            "precision": {"value": "bfloat16", "source": "launcher --dtype bfloat16; benchmark lines 57 and 74-79"},
            "batch_size": {"value": 1, "source": "benchmark iterates one prompt and one design per generate call; no batching"},
            "prompt_selection": {"value": "sample_id 0-19 from external HQA dataset, split even/odd across two workers", "source": "benchmark lines 51-69; launcher --sample-start 0 --n-samples 20"},
            "seeds": {"value": "one generation seed per prompt: 20261030 + sample_id", "source": "benchmark lines 54 and 152-165"},
            "timing_repetitions": {"value": 1, "source": "one archived old and one archived new record per prompt; no repeat loop"},
            "counterbalanced_order": {"value": "even sample_id old->new; odd sample_id new->old", "source": "benchmark line 145"},
            "warmup": {"value": "both old and new paths once on dataset[-1] using seed 20261029", "source": "benchmark lines 137-140"},
            "cuda_synchronization": {"value": "before timer and after generate", "source": "benchmark lines 149-154"},
            "timing_boundary": {"value": "generate call includes prompt tokenization/tensor transfer, prefill, autoregressive decode, final tokenizer.decode, and generation-path audit/native detector-increment bookkeeping; excludes model loading, ExpEdit keyed-matrix construction, warmup, standalone detector rescoring, quality scoring, and output-file write", "source": "benchmark lines 142-181; generate_adaptive_closed_loop.py lines 181-292 and 312-475"},
            "max_new_tokens": {"value": 200, "source": "launcher --max-new-tokens 200"},
            "eos_handling": {"value": "actual generated_token_count divided by elapsed_seconds; no fixed-length substitution", "source": "benchmark lines 155-167"},
            "software_versions": {"value": "NOT_RECORDED", "source": "not stored in benchmark records or logs"},
            "aggregation": {"value": "arithmetic mean of per-prompt token/s; relative change is arithmetic mean of prompt-wise (new/old - 1)", "source": "assets/analyze_efficiency_benchmark.py:31-48"},
            "not_total_tokens_over_total_time": True,
            "bootstrap": {"value": "20,000 prompt bootstrap resamples, numpy default_rng(20261019), paired within prompt", "source": "assets/analyze_efficiency_benchmark.py:17-18, 37-48"},
        },
        "algorithms": {},
    }
    for algorithm in ("ExpEdit", "PF"):
        analysis = read_json(efficiency / algorithm / "analysis.json")
        raw = []
        for path in sorted((efficiency / algorithm).glob("worker_*.jsonl")):
            raw.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
        ok = [row for row in raw if row.get("status") == "ok"]
        if len(ok) != 40:
            raise ValueError(f"Unexpected timing record count for {algorithm}")
        token_counts = sorted({int(row["generated_token_count"]) for row in ok})
        payload["algorithms"][algorithm] = {
            "conditions": sorted({row["condition"] for row in ok}),
            "n_prompts": 20,
            "n_records": 40,
            "actual_generated_token_counts_observed": token_counts,
            "all_reached_200_tokens": token_counts == [200],
            "old_tokens_per_second_mean": analysis["old_tokens_per_second_mean"],
            "new_tokens_per_second_mean": analysis["new_tokens_per_second_mean"],
            "relative_change_percent": 100.0 * analysis["relative_throughput_change"],
            "analysis_source": str(efficiency / algorithm / "analysis.json"),
            "raw_sources": [str(path) for path in sorted((efficiency / algorithm).glob("worker_*.jsonl"))],
        }
    (OUTPUT / "HQA_TIMING_METADATA.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def build_supplement_index() -> None:
    source = Path(
        "assets/watermark_paper_rewrite_20261006"
        "SUPPLEMENTARY_MATERIAL_ATTRIBUTION_DESIGN_V3.md"
    )
    titles: dict[str, str] = {}
    for line in source.read_text(encoding="utf-8").splitlines():
        if line.startswith("## S"):
            heading = line.removeprefix("## ").strip()
            section, title = heading.split(". ", 1)
            if section[1:].isdigit():
                titles[section] = title
    mappings = {
        "S1": "protocol scope; no numerical analysis output",
        "S2": "data/manifests and generated-output inventories",
        "S3": "data/noop_audit",
        "S4": "data/repeat_precision; data/single_u_sensitivity",
        "S5": "data/multi_w",
        "S6": "data/truncation_formal",
        "S7": "data/factorial_2x2",
        "S8": "data/expedit_topk12; data/expedit_quality_topk12",
        "S9": "data/cross_key",
        "S10": "data/metric_dissociation",
        "S11": "data/synthid_heldout",
        "S12": "historical judge/replay records described in source; no single packaged analysis directory",
        "S13": "future-work statement; no analysis output",
        "S14": "data/keyfree_visibility; data/p6_keyfree_refit",
        "S15": "data/matched_control_trajectory_audit; data/p6_random_input_audit",
        "S16": "data/control_mismatch_simulation",
        "S17": "package manifests, tools/verify_reported_values.py, and reproducibility map in section text",
        "S18": "data/p6_blocked_delta_j; data/p6_blocked_quality; data/p6_pf_qwen_delta_j; data/p6_expedit_interactions; data/p6_pf_interactions; data/equivalence_sensitivity",
        "S19": "data/p8_calibration_pareto; data/p8_external_analysis; data/p8_external_audit; data/p8_external_efficiency; data/p8_external_performance",
        "S20": "data/p9_c4_transfer",
        "S21": "data/p10_random_gate",
    }
    rows = []
    for number in range(1, 22):
        section = f"S{number}"
        if section not in titles:
            raise ValueError(f"Missing supplement section {section}")
        rows.append(
            {
                "section": section,
                "title": titles[section],
                "source_file_in_evidence_package": "source/supplement/SUPPLEMENTARY_MATERIAL_ATTRIBUTION_DESIGN_V3.md",
                "original_source_path": str(source),
                "version_note": "complete S1-S21 source located; server file mtime recorded in FILE_INDEX.tsv",
                "corresponding_analysis_outputs": mappings[section],
            }
        )
    write_csv(
        OUTPUT / "SUPPLEMENT_SECTION_INDEX.tsv",
        rows,
        list(rows[0]),
        delimiter="\t",
    )


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    aggregate_detection()
    build_simulation_definition()
    build_holm_families()
    build_timing_metadata()
    build_supplement_index()
    print("Built bounded evidence tables successfully.")


if __name__ == "__main__":
    main()
