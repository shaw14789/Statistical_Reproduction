#!assets/env python3
"""Offline structural and numerical verification for the evidence package."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def csv_rows(relative: str, delimiter: str = ",") -> list[dict[str, str]]:
    with (ROOT / relative).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def verify_checksums() -> int:
    checksum_file = ROOT / "SHA256SUMS"
    if not checksum_file.exists():
        print("SHA256SUMS not present yet; skipped checksum verification.")
        return 0
    checked = 0
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split("  ", 1)
        path = ROOT / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            raise AssertionError(f"Checksum mismatch: {relative}")
        checked += 1
    return checked


def main() -> None:
    detection = csv_rows("outputs/HQA_DETECTION_SUMMARY.csv")
    expected = {
        ("ExpEdit", "original"): (0.9995703125000001, 0.1625, 1.0, 160, 26, 134, 0),
        ("ExpEdit", "adaptive_mass_090"): (1.0, 0.025, 1.0, 160, 4, 156, 0),
        ("PF", "original"): (0.8999609375000001, 0.125, 0.83125, 133, 20, 140, 27),
        ("PF", "entropy_gate_150"): (0.971484375, 0.0625, 0.9125, 146, 10, 150, 14),
    }
    assert len(detection) == 4
    for row in detection:
        values = expected[(row["algorithm"], row["version"])]
        observed = (
            float(row["test_auroc"]), float(row["test_fpr"]), float(row["test_tpr"]),
            int(row["test_tp"]), int(row["test_fp"]), int(row["test_tn"]), int(row["test_fn"]),
        )
        assert observed == values, (row["algorithm"], row["version"], observed, values)
        assert int(row["calibration_response_scores_per_class"]) == 120
        assert int(row["test_response_scores_per_class"]) == 480
        assert int(row["excluded_response_scores"]) == 0
    assert len(csv_rows("outputs/HQA_DETECTION_RESPONSE_SCORES.csv")) == 4800
    assert len(csv_rows("outputs/HQA_DETECTION_PROMPT_SCORES.csv")) == 1600

    simulation = json.loads((ROOT / "outputs/SIMULATION_FIGURE_DEFINITION.json").read_text())
    assert simulation["required_values"] == {
        "standard_U_coverage_U1": 0.5062,
        "standard_U_coverage_U20": 0.1332,
        "matched_M_coverage": 0.9498,
    }
    assert simulation["repeats"]["M_fixed"] == 3
    assert simulation["repeats"]["W_fixed"] == 3
    assert simulation["sensitivity_grid"]["generation_configurations"] == 567
    assert simulation["sensitivity_grid"]["estimator_rows"] == 1134

    holm = csv_rows("outputs/HOLM_FAMILIES.csv")
    assert len(holm) == 91
    required_adjusted = {
        ("strength_matched_delta_j", "Delta J", "ExpEdit W versus repeated standard U"): 0.0036399636003639963,
        ("quality_formal", "nll", "SWEET W minus mean of five U runs"): 0.00014999925000374999,
        ("expedit_contemporaneous_components", "Delta J", "random_exponential_topk12 minus random_exponential_full"): 2.4999875000624998e-05,
    }
    for key, value in required_adjusted.items():
        candidates = [
            row for row in holm
            if (row["analysis_id"], row["endpoint"], row["contrast_definition"]) == key
        ]
        if key[0] == "quality_formal":
            candidates = [row for row in candidates if row["family_id"] == "quality_all_endpoints_8"]
        assert len(candidates) == 1
        assert float(candidates[0]["holm_adjusted_p"]) == value

    timing = json.loads((ROOT / "outputs/HQA_TIMING_METADATA.json").read_text())
    assert timing["shared"]["gpu_model"]["value"] == "NOT_RECORDED"
    assert timing["algorithms"]["ExpEdit"]["n_records"] == 40
    assert timing["algorithms"]["PF"]["n_records"] == 40
    assert timing["algorithms"]["ExpEdit"]["all_reached_200_tokens"] is True
    assert timing["algorithms"]["PF"]["all_reached_200_tokens"] is True

    supplement = csv_rows("outputs/SUPPLEMENT_SECTION_INDEX.tsv", delimiter="\t")
    assert [row["section"] for row in supplement] == [f"S{i}" for i in range(1, 22)]
    source = ROOT / "source/supplement/SUPPLEMENTARY_MATERIAL_ATTRIBUTION_DESIGN_V3.md"
    assert source.exists() and source.stat().st_size > 80_000

    checked = verify_checksums()
    print(
        "PASS: detection aggregation, simulation definition, Holm families, "
        f"timing metadata, supplement index, and {checked} checksums verified."
    )


if __name__ == "__main__":
    main()
