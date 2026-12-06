#!assets/env python3
"""Integrity and implementation-path audit for P8 closed-loop runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("ExpEdit", "PF"), required=True)
    parser.add_argument("--stage", choices=("calibration", "test"), required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--sample-start", type=int, required=True)
    parser.add_argument("--n-samples", type=int, required=True)
    parser.add_argument("--seed-runs", type=int, default=3)
    parser.add_argument("--locked-selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    checks: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    manifests = []
    for worker in range(args.workers):
        path = args.input_dir / f"worker_{worker}.jsonl"
        rows.extend(load_jsonl(path))
        manifest_path = path.with_suffix(".manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifests.append((manifest_path, manifest))
        source_ok = all(
            sha256(Path(name_path)) == digest
            for name, digest in manifest["source_sha256"].items()
            for name_path in [
                {
                    "generator": "assets/generate_adaptive_closed_loop.py",
                    "adaptive_core": "assets/adaptive_core.py",
                    "dataset": manifest["dataset"],
                    "model_config": str(Path(manifest["model_path"]) / "config.json"),
                    "pf_core": "assets/pf_core.py",
                    "mersenne": str(
                        Path(
                            "assets/fact-eval-wllm-master"
                        )
                        / "watermark/exp_edit/mersenne.py"
                    ),
                }[name]
            ]
        )
        checks.append(
            {
                "name": f"worker_{worker}_source_hashes",
                "pass": source_ok,
                "detail": manifest["source_sha256"],
            }
        )

    successful = [row for row in rows if row.get("status") == "ok"]
    failed = [row for row in rows if row.get("status") != "ok"]
    keys = {
        (int(row["sample_id"]), int(row["seed_run"]), str(row["condition"]))
        for row in successful
    }
    conditions = sorted({row["condition"] for row in successful})
    expected_conditions = 9 if args.algorithm == "ExpEdit" and args.stage == "calibration" else 11
    if args.stage == "test":
        expected_conditions = 5
    expected = args.n_samples * args.seed_runs * expected_conditions
    checks.append(
        {
            "name": "complete_unique_cells",
            "pass": len(successful) == len(keys) == expected and not failed,
            "detail": {"expected": expected, "ok": len(successful), "unique": len(keys), "failed": len(failed)},
        }
    )
    expected_ids = set(range(args.sample_start, args.sample_start + args.n_samples))
    observed_ids = {int(row["sample_id"]) for row in successful}
    checks.append(
        {
            "name": "split_membership",
            "pass": observed_ids == expected_ids,
            "detail": {"expected": [min(expected_ids), max(expected_ids)], "observed_count": len(observed_ids)},
        }
    )
    checks.append(
        {
            "name": "finite_numeric_records",
            "pass": all(
                all(not isinstance(value, float) or math.isfinite(value) for value in row.values())
                for row in successful
            ),
            "detail": "all top-level floating-point fields finite",
        }
    )

    if args.algorithm == "ExpEdit":
        fixed = [row for row in successful if row["condition"].startswith("fixed_")]
        adaptive = [row for row in successful if row["condition"].startswith("adaptive_")]
        support_ok = all(
            abs(float(row["mean_support_size"]) - 12.0) < 1e-12 for row in fixed
        ) and all(
            float(row["minimum_retained_mass"])
            + 1e-6
            >= float(row["condition_spec"]["mass"])
            for row in adaptive
        )
        key_removal_ok = all(
            row["keyed_shift"] is None
            for row in successful
            if row["condition_spec"]["mode"] in {"u", "m"}
        ) and all(
            row["keyed_shift"] is not None
            for row in successful
            if row["condition_spec"]["mode"] == "w"
        )
        checks.append(
            {
                "name": "candidate_support_rule",
                "pass": support_ok,
                "detail": "fixed paths use 12 candidates; adaptive paths reach their declared cumulative mass",
            }
        )
    else:
        standard = [row for row in successful if row["condition"] == "standard_u"]
        full = [row for row in successful if row["condition"].startswith("full_")]
        gated = [row for row in successful if row["condition"].startswith("gated_")]
        key_removal_ok = all(row["condition_spec"]["mode"] != "w" for row in standard) and all(
            row["condition_spec"]["mode"] in {"m", "w"} for row in [*full, *gated]
        )
        gate_ok = all(float(row["pf_active_fraction"]) == 0.0 for row in standard) and all(
            float(row["pf_active_fraction"]) == 1.0 for row in full
        ) and all(0.0 <= float(row["pf_active_fraction"]) <= 1.0 for row in gated)
        checks.append(
            {
                "name": "entropy_gate_behavior",
                "pass": gate_ok,
                "detail": "standard is never active, baseline PF is always active, gated conditions remain bounded",
            }
        )
    checks.append(
        {
            "name": "reusable_key_removed_from_m",
            "pass": key_removal_ok,
            "detail": "M and U records use non-keyed modes; W records use the reusable-key mode",
        }
    )

    pair_specs: dict[tuple[str, str], dict[str, Any]] = {}
    for row in successful:
        spec = row["condition_spec"]
        family = str(spec["family"])
        if spec["mode"] not in {"m", "w"}:
            continue
        parameter = spec.get("mass", spec.get("threshold", spec.get("top_k", "full")))
        pair_specs[(family, str(parameter), spec["mode"])] = spec
    mw_pairs_ok = True
    for family, parameter, mode in list(pair_specs):
        if mode == "m" and (family, parameter, "w") not in pair_specs:
            mw_pairs_ok = False
        if mode == "w" and (family, parameter, "m") not in pair_specs:
            mw_pairs_ok = False
    checks.append(
        {
            "name": "matched_m_w_configuration",
            "pass": mw_pairs_ok,
            "detail": sorted(conditions),
        }
    )

    if args.stage == "test":
        if args.locked_selection is None:
            raise ValueError("Test audit requires --locked-selection")
        lock = json.loads(args.locked_selection.read_text(encoding="utf-8"))
        selected = float(lock["selected"]["parameter"])
        manifest_values = []
        for _, manifest in manifests:
            values = (
                manifest["expedit"]["mass_thresholds"]
                if args.algorithm == "ExpEdit"
                else manifest["pf"]["entropy_thresholds"]
            )
            manifest_values.extend(float(value) for value in values)
        checks.append(
            {
                "name": "test_uses_locked_parameter",
                "pass": set(manifest_values) == {selected},
                "detail": {"locked": selected, "executed": sorted(set(manifest_values))},
            }
        )

    payload = {
        "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "algorithm": args.algorithm,
        "stage": args.stage,
        "checks": checks,
        "pass": all(check["pass"] for check in checks),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if not payload["pass"]:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        raise SystemExit(1)
    print(f"PASS: {args.algorithm} {args.stage} closed-loop audit")


if __name__ == "__main__":
    main()
