#!assets/env python3
"""Analyze PF calibration or the full mechanism-matched three-way design."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


U_KEYS = ("uw_output", "u_output", "u_text", "unwatermarked_output", "unwatermarked_text")


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def get_text(row: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError(f"Missing text; tried {keys}")


def words(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.lower()))


def jaccard(left: str, right: str) -> float:
    left_words, right_words = words(left), words(right)
    union = left_words | right_words
    return len(left_words & right_words) / len(union) if union else 0.0


def cross_mean(left: list[str], right: list[str]) -> float:
    return float(np.mean([jaccard(a, b) for a in left for b in right]))


def within_mean(texts: list[str]) -> float:
    return float(
        np.mean([jaccard(texts[a], texts[b]) for a, b in itertools.combinations(range(len(texts)), 2)])
    )


def normalized_score(row: dict[str, Any]) -> float:
    count = int(row["scored_token_count"])
    if count < 1:
        raise ValueError("PF detection requires at least one scored token")
    return (float(row["detection_score"]) - count) / math.sqrt(count)


def u_only_threshold(scores: list[float], target_fpr: float) -> float:
    values = np.asarray(scores, dtype=float)
    eligible = [
        value
        for value in np.unique(values)
        if float(np.mean(values >= value)) <= target_fpr + 1e-12
    ]
    return float(min(eligible)) if eligible else float(np.nextafter(values.max(), np.inf))


def bootstrap(values: np.ndarray, rng: np.random.Generator, count: int) -> np.ndarray:
    output = np.empty(count, dtype=float)
    for start in range(0, count, 1000):
        size = min(1000, count - start)
        indexes = rng.integers(0, len(values), size=(size, len(values)))
        output[start : start + size] = values[indexes].mean(axis=1)
    return output


def sign_flip(values: np.ndarray, rng: np.random.Generator, count: int) -> float:
    observed = abs(float(values.mean()))
    extreme = 0
    for start in range(0, count, 5000):
        size = min(5000, count - start)
        signs = rng.integers(0, 2, size=(size, len(values)), dtype=np.int8) * 2 - 1
        extreme += int(np.count_nonzero(np.abs(signs @ values / len(values)) >= observed))
    return (extreme + 1.0) / (count + 1.0)


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def auc_equal_size(negative: np.ndarray, positive: np.ndarray) -> float:
    """Mann-Whitney AUROC for equally sized paired prompt samples."""
    comparisons = positive[:, None] - negative[None, :]
    return float(np.mean(comparisons > 0) + 0.5 * np.mean(comparisons == 0))


def paired_auc_difference_bootstrap(
    standard_u: np.ndarray,
    matched_u: np.ndarray,
    watermarked: np.ndarray,
    rng: np.random.Generator,
    count: int,
) -> dict[str, float]:
    differences = np.empty(count, dtype=float)
    n = len(watermarked)
    for index in range(count):
        sampled = rng.integers(0, n, size=n)
        sampled_w = watermarked[sampled]
        differences[index] = auc_equal_size(matched_u[sampled], sampled_w) - auc_equal_size(
            standard_u[sampled], sampled_w
        )
    return {
        "matched_minus_standard": float(auc_equal_size(matched_u, watermarked) - auc_equal_size(standard_u, watermarked)),
        "ci95_lower": float(np.quantile(differences, 0.025)),
        "ci95_upper": float(np.quantile(differences, 0.975)),
    }


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_effect(
    name: str,
    values: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int,
    n_permutations: int,
) -> dict[str, Any]:
    boot = bootstrap(values, rng, n_bootstrap)
    ci90 = np.percentile(boot, [5, 95])
    ci95 = np.percentile(boot, [2.5, 97.5])
    return {
        "endpoint": name,
        "n_prompts": len(values),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)),
        "ci90_lower": float(ci90[0]),
        "ci90_upper": float(ci90[1]),
        "ci95_lower": float(ci95[0]),
        "ci95_upper": float(ci95[1]),
        "p_sign_flip": sign_flip(values, rng, n_permutations),
        "equivalent_0.005": bool(ci90[0] > -0.005 and ci90[1] < 0.005),
        "equivalent_0.01": bool(ci90[0] > -0.01 and ci90[1] < 0.01),
    }


def calibration_mode(args: argparse.Namespace) -> None:
    u_rows = [
        row
        for row in load_jsonl(args.standard_u_scores)
        if row.get("status") == "ok"
        and int(row["run_index"]) == 0
        and args.sample_start <= int(row["sample_id"]) < args.sample_start + args.n_samples
    ]
    u_by_id = {int(row["sample_id"]): row for row in u_rows}
    if len(u_by_id) != args.n_samples:
        raise ValueError(f"Expected {args.n_samples} standard-U scores, found {len(u_by_id)}")
    u_scores = [normalized_score(u_by_id[sample_id]) for sample_id in sorted(u_by_id)]
    threshold = u_only_threshold(u_scores, args.target_fpr)
    results = []
    for path in args.keyed_w:
        rows = {
            int(row["sample_id"]): row
            for row in load_jsonl(path)
            if row.get("status") == "ok"
        }
        paired_ids = sorted(set(u_by_id) & set(rows))
        w_scores = [normalized_score(rows[sample_id]) for sample_id in paired_ids]
        paired_u = [normalized_score(u_by_id[sample_id]) for sample_id in paired_ids]
        temperature = float(next(iter(rows.values()))["temperature"])
        labels = [0] * len(paired_u) + [1] * len(w_scores)
        results.append(
            {
                "temperature": temperature,
                "n": len(paired_ids),
                "auroc": float(roc_auc_score(labels, paired_u + w_scores)),
                "threshold": threshold,
                "observed_fpr": float(np.mean(np.asarray(paired_u) >= threshold)),
                "tpr": float(np.mean(np.asarray(w_scores) >= threshold)),
                "mean_u_z": float(np.mean(paired_u)),
                "mean_w_z": float(np.mean(w_scores)),
                "source": str(path.resolve()),
            }
        )
    eligible = [row for row in results if row["observed_fpr"] <= args.target_fpr + 1e-12]
    selected = min(eligible, key=lambda row: (abs(row["tpr"] - args.target_tpr), row["temperature"]))
    atomic_json(
        args.out_dir / "pf_calibration.json",
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "target_fpr": args.target_fpr,
            "target_tpr": args.target_tpr,
            "score": "(sum(-log r_selected) - n_scored) / sqrt(n_scored)",
            "threshold_source": "standard-U calibration run 0 only",
            "selected": selected,
            "results": results,
        },
    )
    print(json.dumps({"selected": selected, "results": results}, indent=2))


def full_mode(args: argparse.Namespace) -> None:
    sample_ids = list(range(args.sample_start, args.sample_start + args.n_samples))
    standard: list[dict[int, str]] = []
    for run_index in range(args.n_standard_runs):
        rows = load_json(args.standard_u_dir / f"run_{run_index}.json")
        standard.append({sample_id: get_text(rows[sample_id], U_KEYS) for sample_id in sample_ids})

    matched: list[dict[int, str]] = []
    matched_paths: list[Path] = []
    for path in args.matched_u:
        matched_paths.append(path)
        records = {
            int(row["sample_id"]): get_text(row, ("matched_u_text",))
            for row in load_jsonl(path)
            if row.get("status") == "ok" and int(row["sample_id"]) in sample_ids
        }
        if set(records) != set(sample_ids):
            raise ValueError(f"Incomplete matched-U file: {path}")
        matched.append(records)

    keyed: list[dict[int, str]] = []
    keyed_paths: list[Path] = []
    keyed_rows_by_run: list[dict[int, dict[str, Any]]] = []
    for path in args.keyed_w:
        keyed_paths.append(path)
        rows = {
            int(row["sample_id"]): row
            for row in load_jsonl(path)
            if row.get("status") == "ok" and int(row["sample_id"]) in sample_ids
        }
        if set(rows) != set(sample_ids):
            raise ValueError(f"Incomplete keyed-W file: {path}")
        keyed_rows_by_run.append(rows)
        keyed.append({sample_id: get_text(row, ("w_text",)) for sample_id, row in rows.items()})

    prompt_rows = []
    for sample_id in sample_ids:
        std = [run[sample_id] for run in standard]
        mat = [run[sample_id] for run in matched]
        watermarked = [run[sample_id] for run in keyed]
        std_std = within_mean(std)
        mat_mat = within_mean(mat)
        standard_effect = cross_mean(watermarked, std) - std_std
        matched_effect = cross_mean(watermarked, mat) - mat_mat
        sampler_shift = cross_mean(mat, std) - std_std
        prompt_rows.append(
            {
                "sample_id": sample_id,
                "j_standard_standard": std_std,
                "j_matched_matched": mat_mat,
                "j_keyed_keyed": within_mean(watermarked) if len(watermarked) > 1 else None,
                "standard_u_effect": standard_effect,
                "matched_key_effect": matched_effect,
                "unkeyed_sampler_shift": sampler_shift,
                "baseline_matching_change": matched_effect - standard_effect,
            }
        )
    write_csv(args.out_dir / "pf_mechanism_prompt_effects.csv", prompt_rows)

    rng = np.random.default_rng(args.seed)
    endpoint_names = [
        "standard_u_effect",
        "matched_key_effect",
        "unkeyed_sampler_shift",
        "baseline_matching_change",
    ]
    summaries = [
        summarize_effect(
            name,
            np.asarray([row[name] for row in prompt_rows], dtype=float),
            rng,
            args.n_bootstrap,
            args.n_permutations,
        )
        for name in endpoint_names
    ]
    adjusted = holm([row["p_sign_flip"] for row in summaries])
    for row, adjusted_p in zip(summaries, adjusted):
        row["p_holm_all4"] = adjusted_p
    write_csv(args.out_dir / "pf_mechanism_summary.csv", summaries)

    calibration = load_json(args.calibration)
    threshold = float(calibration["selected"]["threshold"])
    u_score_rows = {
        (int(row["run_index"]), int(row["sample_id"])): row
        for row in load_jsonl(args.standard_u_scores)
        if row.get("status") == "ok"
    }
    heldout_u = np.asarray(
        [normalized_score(u_score_rows[(0, sample_id)]) for sample_id in sample_ids], dtype=float
    )
    matched_score_rows = {
        int(row["sample_id"]): row
        for row in load_jsonl(matched_paths[0])
        if row.get("status") == "ok" and int(row["sample_id"]) in sample_ids
    }
    if set(matched_score_rows) != set(sample_ids):
        raise ValueError(f"Incomplete matched-U detection scores: {matched_paths[0]}")
    heldout_matched = np.asarray(
        [normalized_score(matched_score_rows[sample_id]) for sample_id in sample_ids], dtype=float
    )
    heldout_w = np.asarray(
        [normalized_score(keyed_rows_by_run[0][sample_id]) for sample_id in sample_ids], dtype=float
    )
    standard_auc = float(
        roc_auc_score([0] * len(heldout_u) + [1] * len(heldout_w), heldout_u.tolist() + heldout_w.tolist())
    )
    matched_auc = float(
        roc_auc_score(
            [0] * len(heldout_matched) + [1] * len(heldout_w),
            heldout_matched.tolist() + heldout_w.tolist(),
        )
    )
    detection = {
        "n": len(sample_ids),
        "threshold": threshold,
        "threshold_source": str(args.calibration.resolve()),
        "standard_u_negative": {
            "auroc": standard_auc,
            "fpr": float(np.mean(heldout_u >= threshold)),
            "tpr": float(np.mean(heldout_w >= threshold)),
        },
        "matched_u_negative": {
            "auroc": matched_auc,
            "fpr_at_standard_u_threshold": float(np.mean(heldout_matched >= threshold)),
            "tpr": float(np.mean(heldout_w >= threshold)),
        },
        "auroc_difference": paired_auc_difference_bootstrap(
            heldout_u,
            heldout_matched,
            heldout_w,
            np.random.default_rng(args.seed + 3001),
            args.n_bootstrap,
        ),
    }
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "design": {
            "algorithm": "PF",
            "sample_ids": [sample_ids[0], sample_ids[-1]],
            "n_prompts": len(sample_ids),
            "standard_u_runs": len(standard),
            "matched_u_runs": len(matched),
            "keyed_w_runs": len(keyed),
            "statistical_unit": "prompt",
            "effect_aggregation": "all within-run and cross-run pairs per prompt",
            "mechanism_matched_control": "fresh random PF decoder with no reusable context key",
        },
        "detection": detection,
        "summaries": summaries,
        "provenance": {
            "matched_u": {str(path): sha256(path) for path in matched_paths},
            "keyed_w": {str(path): sha256(path) for path in keyed_paths},
            "analysis_script_sha256": sha256(Path(__file__)),
        },
    }
    atomic_json(args.out_dir / "pf_mechanism_analysis.json", payload)
    print(json.dumps({"detection": detection, "summaries": summaries}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("calibration", "full"), required=True)
    parser.add_argument("--standard_u_scores", type=Path, required=True)
    parser.add_argument("--keyed_w", type=Path, nargs="+", required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--sample_start", type=int, default=0)
    parser.add_argument("--n_samples", type=int, default=40)
    parser.add_argument("--target_fpr", type=float, default=0.05)
    parser.add_argument("--target_tpr", type=float, default=0.8)
    parser.add_argument("--standard_u_dir", type=Path)
    parser.add_argument("--matched_u", type=Path, nargs="*")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--n_standard_runs", type=int, default=5)
    parser.add_argument("--n_bootstrap", type=int, default=20000)
    parser.add_argument("--n_permutations", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=20261013)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "calibration":
        calibration_mode(args)
    else:
        if not args.standard_u_dir or not args.matched_u or not args.calibration:
            parser.error("full mode requires --standard_u_dir, --matched_u, and --calibration")
        full_mode(args)


if __name__ == "__main__":
    main()
