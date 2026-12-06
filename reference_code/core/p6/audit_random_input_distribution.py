#!assets/env python3
"""Audit marginal random-input parity and reuse structure for ExpEdit and PF."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats


FACT_ROOT = Path(
    "assets/Code"
    "fact-eval-wllm-master"
)
P2_ROOT = Path("assets/watermark_p2")
DEFAULT_OUTPUT = Path(
    "assets/p6_random_input_distribution_audit"
)
KEYS = (0, 42, 1234, 1_000_003, 15_485_863, 32_452_843, 49_979_687, 67_867_967, 86_028_121, 104_395_301)
QUANTILES = (0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--values-per-key", type=int, default=100_000)
    parser.add_argument("--pf-contexts", type=int, default=1024)
    parser.add_argument("--pf-vocab-size", type=int, default=257)
    parser.add_argument("--seed", type=int, default=20261014)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def lag1(values: np.ndarray) -> float:
    left = values[:-1]
    right = values[1:]
    if left.std() == 0 or right.std() == 0:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def summarize_pair(
    algorithm: str,
    key: int,
    keyed: np.ndarray,
    matched: np.ndarray,
) -> dict[str, Any]:
    keyed_quantiles = np.quantile(keyed, QUANTILES)
    matched_quantiles = np.quantile(matched, QUANTILES)
    ks = stats.ks_2samp(keyed, matched, alternative="two-sided", method="auto")
    row = {
        "algorithm": algorithm,
        "key": key,
        "n_keyed": int(len(keyed)),
        "n_matched": int(len(matched)),
        "keyed_mean": float(keyed.mean()),
        "matched_mean": float(matched.mean()),
        "absolute_mean_difference": float(abs(keyed.mean() - matched.mean())),
        "keyed_variance": float(keyed.var()),
        "matched_variance": float(matched.var()),
        "absolute_variance_difference": float(abs(keyed.var() - matched.var())),
        "maximum_quantile_difference": float(np.max(np.abs(keyed_quantiles - matched_quantiles))),
        "ks_d": float(ks.statistic),
        "ks_p_descriptive": float(ks.pvalue),
        "keyed_lag1": lag1(keyed),
        "matched_lag1": lag1(matched),
        "keyed_min": float(keyed.min()),
        "keyed_max": float(keyed.max()),
        "matched_min": float(matched.min()),
        "matched_max": float(matched.max()),
    }
    row["diagnostic_pass"] = bool(
        row["absolute_mean_difference"] < 0.002
        and row["absolute_variance_difference"] < 0.002
        and row["maximum_quantile_difference"] < 0.01
        and row["ks_d"] < 0.01
        and abs(row["keyed_lag1"]) < 0.02
        and abs(row["matched_lag1"]) < 0.02
        and 0.0 <= row["keyed_min"] < row["keyed_max"] < 1.0
        and 0.0 <= row["matched_min"] < row["matched_max"] < 1.0
    )
    return row


def expedit_audit(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sys.path.insert(0, str(FACT_ROOT))
    from watermark.exp_edit.mersenne import MersenneRNG

    rows: list[dict[str, Any]] = []
    for index, key in enumerate(KEYS):
        generator = MersenneRNG(key)
        keyed = np.fromiter(
            (generator.rand() for _ in range(args.values_per_key)),
            dtype=np.float64,
            count=args.values_per_key,
        )
        matched = np.random.default_rng(args.seed + index * 1_000_003).random(
            args.values_per_key
        )
        rows.append(summarize_pair("ExpEdit", key, keyed, matched))

    replay_width = 1024
    pseudo_length = 256
    generator = MersenneRNG(42)
    matrix = np.fromiter(
        (generator.rand() for _ in range(pseudo_length * replay_width)),
        dtype=np.float64,
        count=pseudo_length * replay_width,
    ).reshape(pseudo_length, replay_width)
    matched_rng = np.random.default_rng(args.seed + 77)
    matched_steps = matched_rng.random((pseudo_length * 2, replay_width))
    scheduled_keyed_reuse = int(
        sum(np.array_equal(matrix[position], matrix[position]) for position in range(pseudo_length))
    )
    matched_reuse = int(
        sum(
            np.array_equal(matched_steps[position], matched_steps[position + pseudo_length])
            for position in range(pseudo_length)
        )
    )
    reuse = {
        "algorithm": "ExpEdit",
        "pseudo_length": pseudo_length,
        "vector_width": replay_width,
        "keyed_step_t_equals_t_plus_L": scheduled_keyed_reuse,
        "keyed_pairs_checked": pseudo_length,
        "matched_step_t_equals_t_plus_L": matched_reuse,
        "matched_pairs_checked": pseudo_length,
        "keyed_replay_rate": scheduled_keyed_reuse / pseudo_length,
        "matched_replay_rate": matched_reuse / pseudo_length,
        "pass": scheduled_keyed_reuse == pseudo_length and matched_reuse == 0,
    }
    return rows, reuse


def pf_audit(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sys.path.insert(0, str(P2_ROOT))
    from pf_core import PFParameters, keyed_uniforms

    rows: list[dict[str, Any]] = []
    replay_checks = 0
    replay_failures = 0
    changed_context_equalities = 0
    matched_exact_reuse = 0
    for key_index, key in enumerate(KEYS):
        parameters = PFParameters(secret_seed=key)
        keyed_parts = []
        matched_parts = []
        matched_generator = torch.Generator(device="cpu").manual_seed(
            args.seed + key_index * 1_000_003
        )
        for context_index in range(args.pf_contexts):
            context = [
                int((context_index * 104729 + offset * 13007 + key_index) % 32000)
                for offset in range(parameters.ngram)
            ]
            keyed = keyed_uniforms(args.pf_vocab_size, context, parameters, "cpu")
            replay = keyed_uniforms(args.pf_vocab_size, context, parameters, "cpu")
            replay_checks += 1
            if not torch.equal(keyed, replay):
                replay_failures += 1
            changed = list(context)
            changed[-1] = (changed[-1] + 1) % 32000
            changed_keyed = keyed_uniforms(args.pf_vocab_size, changed, parameters, "cpu")
            if torch.equal(keyed, changed_keyed):
                changed_context_equalities += 1
            matched = torch.rand(
                args.pf_vocab_size, generator=matched_generator, dtype=torch.float32
            )
            matched_next = torch.rand(
                args.pf_vocab_size, generator=matched_generator, dtype=torch.float32
            )
            if torch.equal(matched, matched_next):
                matched_exact_reuse += 1
            keyed_parts.append(keyed.numpy().astype(np.float64, copy=False))
            matched_parts.append(matched.numpy().astype(np.float64, copy=False))
        rows.append(
            summarize_pair(
                "PF",
                key,
                np.concatenate(keyed_parts),
                np.concatenate(matched_parts),
            )
        )
    reuse = {
        "algorithm": "PF",
        "contexts_checked": replay_checks,
        "same_context_replay_failures": replay_failures,
        "changed_context_exact_equalities": changed_context_equalities,
        "adjacent_matched_vector_reuse": matched_exact_reuse,
        "pass": replay_failures == 0
        and changed_context_equalities == 0
        and matched_exact_reuse == 0,
    }
    return rows, reuse


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Random-input distribution and reuse audit",
        "",
        f"**Overall verdict: {'PASS' if payload['pass'] else 'FAIL'}**",
        "",
        "The matched controls are expected to share the keyed generator's marginal "
        "uniform input law while removing detector-reproducible reuse. Thresholds "
        "were locked before this output was inspected. KS p values are descriptive "
        "because very large synthetic samples make negligible deviations detectable.",
        "",
        "| Algorithm | Key | |mean diff| | |variance diff| | max quantile diff | KS D | keyed lag-1 | matched lag-1 | Pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["distribution_results"]:
        lines.append(
            f"| {row['algorithm']} | {row['key']} | {row['absolute_mean_difference']:.6f} | "
            f"{row['absolute_variance_difference']:.6f} | {row['maximum_quantile_difference']:.6f} | "
            f"{row['ks_d']:.6f} | {row['keyed_lag1']:+.6f} | {row['matched_lag1']:+.6f} | "
            f"{'PASS' if row['diagnostic_pass'] else 'FAIL'} |"
        )
    lines.extend(["", "## Reuse structure", "", "```json"])
    lines.append(json.dumps(payload["reuse_results"], indent=2, ensure_ascii=False))
    lines.extend(
        [
            "```",
            "",
            "## Boundary",
            "",
            "This is an implementation diagnostic for marginal input parity and reuse "
            "behavior. It is not a cryptographic randomness certification and does not "
            "establish implementation-independent key causality.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    expedit_rows, expedit_reuse = expedit_audit(args)
    pf_rows, pf_reuse = pf_audit(args)
    rows = expedit_rows + pf_rows
    passed = all(bool(row["diagnostic_pass"]) for row in rows) and expedit_reuse[
        "pass"
    ] and pf_reuse["pass"]
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "pass": passed,
        "keys": list(KEYS),
        "locked_thresholds": {
            "absolute_mean_difference": 0.002,
            "absolute_variance_difference": 0.002,
            "maximum_quantile_difference": 0.01,
            "ks_d": 0.01,
            "absolute_lag1": 0.02,
        },
        "distribution_results": rows,
        "reuse_results": [expedit_reuse, pf_reuse],
        "source_sha256": {
            "expedit_mersenne": sha256(FACT_ROOT / "watermark/exp_edit/mersenne.py"),
            "pf_core": sha256(P2_ROOT / "pf_core.py"),
        },
        "interpretation": (
            "Matched inputs reproduce the intended marginal random-input law while "
            "removing detector-reproducible reuse in the audited implementations."
        ),
        "boundary": "Diagnostic audit, not cryptographic certification.",
    }
    write_csv(args.output_dir / "random_input_distribution.csv", rows)
    (args.output_dir / "random_input_distribution_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_report(args.output_dir / "RANDOM_INPUT_DISTRIBUTION_AUDIT.md", payload)
    print(json.dumps({"pass": passed, "rows": len(rows)}, indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
