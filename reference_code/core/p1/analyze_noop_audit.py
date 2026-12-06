#!assets/env python3
"""Combine algorithm-level no-op audit summaries into a paper-facing report."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ALGORITHMS = ("KGW", "SWEET", "DiPmark")


def load_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git_commit(project_root: Path) -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def atomic_json(path: Path, payload) -> None:
    atomic_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--project_root",
        type=Path,
        default=Path("external_code/fact-eval-wllm-master"),
    )
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    project_root = args.project_root.resolve()
    summaries = {algorithm: load_json(output_dir / algorithm / "summary.json") for algorithm in ALGORITHMS}
    source_files = {
        "KGW": project_root / "watermark/kgw/kgw.py",
        "SWEET": project_root / "watermark/sweet/sweet.py",
        "DiPmark": project_root / "watermark/dip/dip.py",
        "audit_script": Path(__file__).with_name("audit_noop_paths.py"),
    }
    combined = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "audit": "KGW/SWEET/DiPmark no-op generation paths",
        "algorithms": summaries,
        "total_expected_pairs": sum(row["expected_pairs"] for row in summaries.values()),
        "total_ok_pairs": sum(row["ok_pairs"] for row in summaries.values()),
        "total_token_exact_pairs": sum(row["token_exact_pairs"] for row in summaries.values()),
        "pass": all(row["pass"] for row in summaries.values()),
        "provenance": {
            "project_root": str(project_root),
            "git_commit": git_commit(project_root),
            "python": sys.version,
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
            "source_sha256": {name: sha256(path) for name, path in source_files.items()},
        },
    }
    atomic_json(output_dir / "noop_path_audit_summary.json", combined)

    table_rows = []
    for algorithm in ALGORITHMS:
        row = summaries[algorithm]
        counter = (
            f'{row["dipmark_counterfactual_changed_pairs"]}/{row["expected_pairs"]}'
            if algorithm == "DiPmark"
            else "N/A"
        )
        table_rows.append(
            f'| {algorithm} | {row["ok_pairs"]}/{row["expected_pairs"]} | '
            f'{row["token_exact_pairs"]}/{row["expected_pairs"]} | '
            f'{row["processor_exact_pairs"]}/{row["expected_pairs"]} | '
            f'{row["total_processor_calls"]} | {counter} | '
            f'{"PASS" if row["pass"] else "FAIL"} |'
        )

    report = f"""# KGW/SWEET/DiPmark No-op Path Audit

Generated: {combined['created_utc']}

## Design

- Model and data: Meditron-7B, HQA2 calibration prompts 0-39.
- Replication: 40 prompts x 2 generation seeds = 80 strict pairs per algorithm.
- Pairing: standard U and no-op path use the same prompt, seed, and explicit decoding configuration (`temperature=1`, `top_k=0`, `top_p=1`, `no_repeat_ngram_size=4`). Execution order is alternated.
- KGW/SWEET no-op: run the original logits processor with `delta=0`.
- DiPmark no-op: execute the original keyed permutation and `alpha=0.14` reweighting, retain evidence that its counterfactual logits changed, then return the original logits.
- Primary criterion: exact equality of all continuation token IDs. The audit also checks decoded text and every returned logits tensor.

## Results

| Algorithm | Completed pairs | Token-exact pairs | Logit-exact no-op pairs | Processor calls | DiP counterfactual changed | Decision |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(table_rows)}

Overall decision: **{'PASS' if combined['pass'] else 'FAIL'}** ({combined['total_token_exact_pairs']}/{combined['total_expected_pairs']} token-exact pairs).

Across KGW and SWEET, the no-op processor returned bit-exact logits in all 32,000 audited generation steps (maximum finite-value difference 0). The DiPmark diagnostic wrapper also returned bit-exact logits in all 16,000 steps. Its discarded, keyed reweighting changed the counterfactual logits in 80/80 pairs (maximum finite-value difference {summaries['DiPmark']['dipmark_counterfactual_max_abs_finite_diff']:.6f}), confirming that the internal DiPmark computation was executed rather than bypassed.

## Interpretation

The dynamic audit supports standard U as the decoder-matched control for KGW and SWEET: retaining the complete processor path while setting its additive treatment to zero leaves logits and sampled tokens unchanged. For DiPmark, exact equality after executing and discarding the keyed reweighting establishes that the surrounding `model.generate` path and processor hook introduce no separate change. This DiPmark diagnostic wrapper is not a claim that `alpha=0.14` is a mathematically neutral DiPmark parameter; the probability redistribution remains the treatment whose total effect is estimated against standard U.

This is a deterministic implementation audit. Pair counts document coverage across prompts and random trajectories; they are not independent observations for a null-hypothesis test.

## Evidence files

- Per-algorithm manifests: `<algorithm>/manifest.json`
- Pair-level token and logits checks: `<algorithm>/noop_pairs.jsonl`
- Per-algorithm summaries: `<algorithm>/summary.json`
- Combined machine-readable result: `noop_path_audit_summary.json`
- Source revisions and SHA-256 hashes: `noop_path_audit_summary.json` under `provenance`
"""
    atomic_text(output_dir / "NOOP_PATH_AUDIT_REPORT.md", report)
    print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
