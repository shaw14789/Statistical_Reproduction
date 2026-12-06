#!assets/env python3
"""Audit ExpEdit and PF matched controls at selection and trajectory levels."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch


DEFAULT_FACT_ROOT = Path(
    "assets/Code"
    "fact-eval-wllm-master"
)
DEFAULT_MARKLLM_ROOT = Path("assets/MarkLLM_official_20261013")
DEFAULT_P1_ROOT = Path("assets/watermark_p1")
DEFAULT_P2_ROOT = Path("assets/watermark_p2")
DEFAULT_DATA_ROOT = Path("assets/multi_w_outputs")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trajectories", type=int, default=128)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261014)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def function_calls(path: Path, function_name: str) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            calls: list[str] = []
            for child in ast.walk(node):
                if not isinstance(child, ast.Call):
                    continue
                if isinstance(child.func, ast.Name):
                    calls.append(child.func.id)
                elif isinstance(child.func, ast.Attribute):
                    calls.append(child.func.attr)
            return calls
    raise ValueError(f"Function {function_name!r} not found in {path}")


def expedit_audit(
    trajectories: int,
    steps: int,
    seed: int,
    fact_root: Path,
    p1_root: Path,
) -> list[dict[str, Any]]:
    sys.path.insert(0, str(fact_root))
    sys.path.insert(0, str(p1_root))
    from watermark.exp_edit.exp_edit import EXPEditUtils
    from generate_expedit_matched_u import select_random_exponential

    results: list[dict[str, Any]] = []
    vocab_size = 64
    for top_k in (12, 0):
        official = EXPEditUtils.__new__(EXPEditUtils)
        official.config = SimpleNamespace(top_k=top_k)
        mismatches = 0
        candidate_violations = 0
        unique_uniform_vectors: set[str] = set()
        checked = 0
        for trajectory in range(trajectories):
            history = [trajectory % vocab_size]
            for position in range(steps):
                step_seed = seed + trajectory * 1_000_003 + position * 10_007 + sum(history)
                logits_generator = torch.Generator(device="cpu").manual_seed(step_seed)
                uniform_generator = torch.Generator(device="cpu").manual_seed(step_seed + 97)
                logits = torch.randn(
                    (1, vocab_size), generator=logits_generator, dtype=torch.float64
                ) * 0.15
                probabilities = torch.softmax(logits, dim=-1)
                uniforms = torch.rand(
                    (1, vocab_size), generator=uniform_generator, dtype=torch.float64
                ).clamp_min(torch.finfo(torch.float64).tiny)
                uniform_digest = hashlib.sha256(uniforms.numpy().tobytes()).hexdigest()
                unique_uniform_vectors.add(uniform_digest)
                official_token = int(official.exp_sampling(probabilities, uniforms).item())
                matched_token = int(
                    select_random_exponential(probabilities, uniforms, top_k).item()
                )
                if official_token != matched_token:
                    mismatches += 1
                if top_k > 0:
                    candidates = set(
                        torch.topk(probabilities, top_k, dim=-1).indices[0].tolist()
                    )
                    if official_token not in candidates or matched_token not in candidates:
                        candidate_violations += 1
                history.append(official_token)
                checked += 1
        results.append(
            {
                "algorithm": "ExpEdit",
                "setting": "top_k=12" if top_k == 12 else "full vocabulary",
                "trajectory_count": trajectories,
                "steps_per_trajectory": steps,
                "selection_steps_checked": checked,
                "common_random_selection_mismatches": mismatches,
                "candidate_support_violations": candidate_violations,
                "unique_independent_uniform_vectors": len(unique_uniform_vectors),
                "pass": mismatches == 0
                and candidate_violations == 0
                and len(unique_uniform_vectors) == checked,
            }
        )
    return results


class DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 2


class DummyPFConfig:
    def __init__(self, vocab_size: int, top_p: float, temperature: float):
        self.generation_tokenizer = DummyTokenizer()
        self.device = "cpu"
        self.vocab_size = vocab_size
        self.seed = 0
        self.salt_key = 35317
        self.seeding = "hash"
        self.payload = 0
        self.ngram = 8
        self.max_seq_len = 1024
        self.gen_kwargs = {"temperature": temperature, "top_p": top_p}


def pf_audit(
    trajectories: int,
    steps: int,
    seed: int,
    markllm_root: Path,
    p2_root: Path,
) -> dict[str, Any]:
    for module_name in list(sys.modules):
        if module_name == "watermark" or module_name.startswith("watermark."):
            del sys.modules[module_name]
    sys.path.insert(0, str(markllm_root))
    sys.path.insert(0, str(p2_root))
    from pf_core import PFParameters, keyed_uniforms, select_pf_token
    from watermark.pf.pf import PFUtils

    vocab_size = 257
    temperature = 0.4
    top_p = 0.95
    parameters = PFParameters(
        ngram=8,
        secret_seed=0,
        salt_key=35317,
        payload=0,
        temperature=temperature,
        top_p=top_p,
    )
    official = PFUtils(DummyPFConfig(vocab_size, top_p, temperature))
    mismatches = 0
    repeated_keyed_context_failures = 0
    matched_uniform_reuse = 0
    checked = 0
    for trajectory in range(trajectories):
        history = [(trajectory + offset * 13) % vocab_size for offset in range(8)]
        previous_matched_digest: str | None = None
        for position in range(steps):
            step_seed = seed + trajectory * 1_000_003 + position * 10_007 + sum(history)
            logits_generator = torch.Generator(device="cpu").manual_seed(step_seed)
            matched_generator = torch.Generator(device="cpu").manual_seed(step_seed + 193)
            logits = torch.randn(vocab_size, generator=logits_generator, dtype=torch.float32)
            context = history[-parameters.ngram :]
            context_tensor = torch.tensor(context, dtype=torch.long)
            official_token = int(
                official.sample_next(
                    logits.unsqueeze(0),
                    context_tensor,
                    temperature=temperature,
                    top_p=top_p,
                ).item()
            )
            keyed = keyed_uniforms(vocab_size, context, parameters, "cpu")
            local_token, _ = select_pf_token(logits, keyed, temperature, top_p)
            if official_token != local_token:
                mismatches += 1
            keyed_repeat = keyed_uniforms(vocab_size, context, parameters, "cpu")
            if not torch.equal(keyed, keyed_repeat):
                repeated_keyed_context_failures += 1
            matched = torch.rand(vocab_size, generator=matched_generator)
            matched_digest = hashlib.sha256(matched.numpy().tobytes()).hexdigest()
            if matched_digest == previous_matched_digest:
                matched_uniform_reuse += 1
            previous_matched_digest = matched_digest
            select_pf_token(logits, matched, temperature, top_p)
            history.append(local_token)
            checked += 1
    return {
        "algorithm": "PF",
        "setting": "temperature=0.4, top_p=0.95",
        "trajectory_count": trajectories,
        "steps_per_trajectory": steps,
        "selection_steps_checked": checked,
        "markllm_parity_mismatches": mismatches,
        "repeated_keyed_context_failures": repeated_keyed_context_failures,
        "adjacent_matched_uniform_reuse": matched_uniform_reuse,
        "pass": mismatches == 0
        and repeated_keyed_context_failures == 0
        and matched_uniform_reuse == 0,
    }


def compare_manifest_fields(
    label: str,
    left_path: Path,
    right_path: Path,
    field_pairs: list[tuple[str, str]],
) -> dict[str, Any]:
    left = load_json(left_path)
    right = load_json(right_path)

    def value(payload: dict[str, Any], dotted: str) -> Any:
        current: Any = payload
        for part in dotted.split("."):
            current = current[part]
        return current

    comparisons = []
    for left_field, right_field in field_pairs:
        left_value = value(left, left_field)
        right_value = value(right, right_field)
        comparisons.append(
            {
                "left_field": left_field,
                "right_field": right_field,
                "left_value": left_value,
                "right_value": right_value,
                "equal": left_value == right_value,
            }
        )
    return {
        "label": label,
        "comparisons": comparisons,
        "pass": all(row["equal"] for row in comparisons),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = sorted({field for row in rows for field in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Mechanism-matched control trajectory audit",
        "",
        f"**Verdict: {'PASS' if payload['pass'] else 'FAIL'}**",
        "",
        "## Identification target",
        "",
        "For sampler-replacement systems, the matched contrast is defined as the incremental effect of detector-reproducible random structure while holding the model, prompt, logits, candidate-support rule, sampler equation, stopping rule, and generation length fixed. It is not a claim that a cryptographic key has an implementation-independent causal effect.",
        "",
        "- ExpEdit W applies `g(p_t, Xi[(s+t) mod L])`, where `Xi` is the reusable key matrix. ExpEdit M applies the same `g` and candidate support to an independent `U_t` at each step.",
        "- PF W applies `h(p_t, R_K(c_t))`, where `R_K` is the context-keyed random vector. PF M applies the same `h`, temperature, and top-p rule to an independent `U_t` at each step.",
        "- Because W and M intentionally use different randomness, token trajectories are not expected to match. The audit asks whether they would select the same token under common random inputs and whether their recorded non-random generation settings match.",
        "",
        "## Dynamic common-random audit",
        "",
        "| Algorithm | Setting | Trajectories | Steps | Selection mismatches | Support/state failures | Result |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in payload["dynamic_results"]:
        mismatch = row.get("common_random_selection_mismatches", row.get("markllm_parity_mismatches"))
        failures = row.get("candidate_support_violations", 0) + row.get(
            "repeated_keyed_context_failures", 0
        ) + row.get("adjacent_matched_uniform_reuse", 0)
        lines.append(
            f"| {row['algorithm']} | {row['setting']} | {row['trajectory_count']} | "
            f"{row['selection_steps_checked']} | {mismatch} | {failures} | "
            f"{'PASS' if row['pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## Recorded-run configuration audit",
            "",
        ]
    )
    for manifest in payload["manifest_results"]:
        lines.append(f"### {manifest['label']}")
        lines.append("")
        lines.append("| W field | M field | W value | M value | Equal |")
        lines.append("|---|---|---|---|---|")
        for row in manifest["comparisons"]:
            lines.append(
                f"| `{row['left_field']}` | `{row['right_field']}` | "
                f"`{row['left_value']}` | `{row['right_value']}` | "
                f"{'Yes' if row['equal'] else 'No'} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Source-path audit",
            "",
            f"- ExpEdit matched generator calls the shared selector: {payload['static_results']['expedit_matched_calls_selector']}.",
            f"- PF `generate_one` calls one shared `select_pf_token` function for both modes: {payload['static_results']['pf_shared_selector_call_count'] == 1}.",
            "- Source SHA-256 values are stored in `matched_control_trajectory_audit.json`.",
            "",
            "## Boundary",
            "",
            "This audit establishes implementation-path parity and the matched-control estimand for the inspected code and recorded configurations. It does not prove that every future implementation preserves the same path, and it does not remove the disclosed batch-time difference between some historical standard-U and matched-U pools.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fact_root = DEFAULT_FACT_ROOT
    markllm_root = DEFAULT_MARKLLM_ROOT
    p1_root = DEFAULT_P1_ROOT
    p2_root = DEFAULT_P2_ROOT
    data_root = DEFAULT_DATA_ROOT

    expedit_results = expedit_audit(
        args.trajectories, args.steps, args.seed, fact_root, p1_root
    )
    pf_result = pf_audit(
        args.trajectories, args.steps, args.seed, markllm_root, p2_root
    )

    expedit_manifest = compare_manifest_fields(
        "ExpEdit Qwen-Alpaca full-vocabulary W/M",
        data_root / "p1_expedit_qwen_alpaca_keyed_w_topk0/worker_0_manifest.json",
        data_root / "p1_expedit_qwen_alpaca_matched_u_topk0/worker_0_4_manifest.json",
        [
            ("model_path", "model_path"),
            ("dataset", "dataset"),
            ("sample_ids", "sample_ids"),
            ("sequence_length", "sequence_length"),
            ("top_k", "top_k"),
            ("dtype", "dtype"),
            ("tokenizer_vocab_size", "tokenizer_vocab_size"),
        ],
    )
    pf_manifest = compare_manifest_fields(
        "PF Meditron-HQA2 W/M",
        data_root / "p2_markllm_pf/heldout/keyed_w_key0.manifest.json",
        data_root / "p2_markllm_pf/heldout/matched_u_run0.manifest.json",
        [
            ("model_path", "model_path"),
            ("dataset_sha256", "dataset_sha256"),
            ("sample_start", "sample_start"),
            ("n_samples", "n_samples"),
            ("max_new_tokens", "max_new_tokens"),
            ("parameters.ngram", "parameters.ngram"),
            ("parameters.temperature", "parameters.temperature"),
            ("parameters.top_p", "parameters.top_p"),
            ("dtype", "dtype"),
            ("vocab_size", "vocab_size"),
            ("source.commit", "source.commit"),
        ],
    )

    expedit_matched_source = p1_root / "generate_expedit_matched_u.py"
    pf_generator_source = p2_root / "generate_pf.py"
    expedit_official_source = fact_root / "watermark/exp_edit/exp_edit.py"
    pf_core_source = p2_root / "pf_core.py"
    matched_calls = function_calls(expedit_matched_source, "generate_random_exponential")
    pf_calls = function_calls(pf_generator_source, "generate_one")
    static_results = {
        "expedit_matched_calls_selector": "select_random_exponential" in matched_calls,
        "pf_shared_selector_call_count": pf_calls.count("select_pf_token"),
        "source_sha256": {
            "expedit_official": sha256(expedit_official_source),
            "expedit_matched": sha256(expedit_matched_source),
            "pf_generator": sha256(pf_generator_source),
            "pf_core": sha256(pf_core_source),
        },
    }
    dynamic_results = [*expedit_results, pf_result]
    manifest_results = [expedit_manifest, pf_manifest]
    passed = (
        all(row["pass"] for row in dynamic_results)
        and all(row["pass"] for row in manifest_results)
        and static_results["expedit_matched_calls_selector"]
        and static_results["pf_shared_selector_call_count"] == 1
    )
    payload = {
        "pass": passed,
        "seed": args.seed,
        "dynamic_results": dynamic_results,
        "manifest_results": manifest_results,
        "static_results": static_results,
        "formal_estimand": {
            "held_fixed": [
                "model and prompt",
                "logit trajectory conditional on generated history",
                "candidate-support rule",
                "sampler equation",
                "temperature and top-p where applicable",
                "generation length and stopping rule",
            ],
            "varied": "detector-reproducible reusable random structure versus independent nonreusable random draws",
            "interpretation": "incremental contrast of reusable keyed random structure within the audited sampler implementation",
        },
    }
    (args.output_dir / "matched_control_trajectory_audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_csv(args.output_dir / "matched_control_dynamic_checks.csv", dynamic_results)
    write_report(args.output_dir / "MATCHED_CONTROL_TRAJECTORY_AUDIT.md", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
