#!assets/env python3
"""Evaluate keyed ExpEdit detection against the mechanism-matched unkeyed control."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(temporary, path)


def paired_auc_bootstrap(
    u_scores: np.ndarray,
    w_scores: np.ndarray,
    rng: np.random.Generator,
    count: int,
) -> tuple[float, float]:
    values = np.empty(count, dtype=float)
    labels = np.r_[np.zeros(len(u_scores), dtype=int), np.ones(len(w_scores), dtype=int)]
    for index in range(count):
        selected = rng.integers(0, len(u_scores), size=len(u_scores))
        values[index] = roc_auc_score(labels, np.r_[u_scores[selected], w_scores[selected]])
    return tuple(float(value) for value in np.percentile(values, [2.5, 97.5]))


def paired_auc_difference_bootstrap(
    standard_scores: np.ndarray,
    matched_scores: np.ndarray,
    w_scores: np.ndarray,
    rng: np.random.Generator,
    count: int,
) -> tuple[float, float]:
    values = np.empty(count, dtype=float)
    labels = np.r_[np.zeros(len(w_scores), dtype=int), np.ones(len(w_scores), dtype=int)]
    for index in range(count):
        selected = rng.integers(0, len(w_scores), size=len(w_scores))
        matched_auc = roc_auc_score(labels, np.r_[matched_scores[selected], w_scores[selected]])
        standard_auc = roc_auc_score(labels, np.r_[standard_scores[selected], w_scores[selected]])
        values[index] = matched_auc - standard_auc
    return tuple(float(value) for value in np.percentile(values, [2.5, 97.5]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=Path, required=True)
    parser.add_argument("--tokenizer_path", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--matched_jsonl", type=Path, required=True)
    parser.add_argument("--standard_scores", type=Path, required=True)
    parser.add_argument("--w_jsonl", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--sample_start", type=int, default=40)
    parser.add_argument("--n_samples", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20261004)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--fixed_threshold", type=float, default=-0.009900990099009901)
    parser.add_argument("--n_bootstrap", type=int, default=20000)
    parser.add_argument("--skip_summary", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    project_root = args.project_root.resolve()
    sys.path.insert(0, str(project_root))
    os.chdir(project_root)
    from transformers import AutoTokenizer
    from watermark.auto_watermark import AutoWatermark

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    transformer_config = SimpleNamespace(
        model=None,
        tokenizer=tokenizer,
        vocab_size=32000 if len(tokenizer) >= 32000 else len(tokenizer),
        device="cpu",
        gen_kwargs={},
    )
    detector = AutoWatermark.load(
        "EXPEdit", algorithm_config=str(args.config.resolve()), transformers_config=transformer_config
    )
    detector_top_k = int(detector.config.top_k)
    detector_n_runs = int(detector.config.n_runs)
    samples = {
        int(row["sample_id"]): row["matched_u_text"]
        for row in read_jsonl(args.matched_jsonl)
        if row.get("status") == "ok"
    }
    sample_ids = list(range(args.sample_start, args.sample_start + args.n_samples))
    if not set(sample_ids).issubset(samples):
        raise ValueError("Matched U detection input is incomplete")

    output_path = args.out_dir / "matched_u_detection_scores.jsonl"
    existing = {int(row["sample_id"]): row for row in read_jsonl(output_path) if row.get("status") == "ok"}
    for position, sample_id in enumerate(sample_ids, 1):
        if sample_id in existing:
            continue
        record: dict[str, Any] = {"sample_id": sample_id, "status": "ok"}
        try:
            result = detector.detect_watermark_parallel(
                samples[sample_id],
                return_dict=True,
                num_processes=args.processes,
                seed=args.seed + 700000 + sample_id,
            )
            raw = float(result["score"])
            record.update({"raw_score": raw, "evidence_score": -raw})
        except Exception as exc:
            record.update({"status": "error", "error": repr(exc)})
        append_jsonl(output_path, record)
        if position % 10 == 0:
            print(f"matched U detection {position}/{len(sample_ids)}", flush=True)

    if args.skip_summary:
        print(f"Saved detection shard: {output_path}", flush=True)
        return

    matched_rows = {int(row["sample_id"]): row for row in read_jsonl(output_path) if row.get("status") == "ok"}
    standard_rows = {
        int(row["sample_id"]): row
        for row in read_jsonl(args.standard_scores)
        if row.get("status") == "ok" and int(row["sample_id"]) in sample_ids
    }
    w_rows = {
        int(row["sample_id"]): row
        for row in read_jsonl(args.w_jsonl)
        if row.get("status") == "ok" and int(row["sample_id"]) in sample_ids
    }
    if set(matched_rows) != set(sample_ids) or set(standard_rows) != set(sample_ids) or set(w_rows) != set(sample_ids):
        raise ValueError("Detection score join is incomplete")
    matched = np.asarray([float(matched_rows[sample_id]["evidence_score"]) for sample_id in sample_ids])
    standard = np.asarray([float(standard_rows[sample_id]["evidence_score"]) for sample_id in sample_ids])
    watermarked = np.asarray([float(w_rows[sample_id]["evidence_score"]) for sample_id in sample_ids])
    labels = np.r_[np.zeros(len(sample_ids), dtype=int), np.ones(len(sample_ids), dtype=int)]
    rng = np.random.default_rng(args.seed)
    summaries = []
    for label, u_scores in (("standard_u", standard), ("mechanism_matched_u", matched)):
        auc = float(roc_auc_score(labels, np.r_[u_scores, watermarked]))
        lower, upper = paired_auc_bootstrap(u_scores, watermarked, rng, args.n_bootstrap)
        summaries.append(
            {
                "negative_class": label,
                "n_u": len(u_scores),
                "n_w": len(watermarked),
                "auroc": auc,
                "auroc_ci95_lower": lower,
                "auroc_ci95_upper": upper,
                "fixed_threshold": args.fixed_threshold,
                "observed_fpr": float(np.mean(u_scores >= args.fixed_threshold)),
                "observed_tpr": float(np.mean(watermarked >= args.fixed_threshold)),
                "u_evidence_mean": float(u_scores.mean()),
                "w_evidence_mean": float(watermarked.mean()),
            }
        )
    difference = float(
        roc_auc_score(labels, np.r_[matched, watermarked])
        - roc_auc_score(labels, np.r_[standard, watermarked])
    )
    difference_lower, difference_upper = paired_auc_difference_bootstrap(
        standard, matched, watermarked, rng, args.n_bootstrap
    )
    atomic_json(
        args.out_dir / "expedit_mechanism_detection_summary.json",
        {
            "detector_key": 42,
            "top_k": detector_top_k,
            "candidate_support": "full vocabulary" if detector_top_k <= 0 else f"model top-{detector_top_k}",
            "n_runs": detector_n_runs,
            "score": "evidence_score = -Monte Carlo p value",
            "bootstrap": "paired prompt bootstrap",
            "summaries": summaries,
            "matched_minus_standard": {
                "auroc_difference": difference,
                "ci95_lower": difference_lower,
                "ci95_upper": difference_upper,
                "fpr_difference": float(
                    np.mean(matched >= args.fixed_threshold)
                    - np.mean(standard >= args.fixed_threshold)
                ),
                "tpr_difference": 0.0,
            },
        },
    )
    print(json.dumps({"summaries": summaries, "matched_minus_standard": {
        "auroc_difference": difference,
        "ci95_lower": difference_lower,
        "ci95_upper": difference_upper,
    }}, indent=2))


if __name__ == "__main__":
    main()
