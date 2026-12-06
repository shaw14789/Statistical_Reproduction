#!assets/env python3
"""Generate contemporaneous baseline and attribution-guided redesign conditions."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from adaptive_core import (
    adaptive_mass_exponential,
    categorical_from_uniform,
    entropy_gate,
    fixed_topk_exponential,
    probability_entropy,
)


DEFAULT_EXPEDIT_MASSES = (0.90, 0.95, 0.99)
DEFAULT_PF_THRESHOLDS = (0.5, 1.0, 1.5, 2.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("ExpEdit", "PF"), required=True)
    parser.add_argument("--stage", choices=("calibration", "test", "smoke"), required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-index", type=int, required=True)
    parser.add_argument("--n-workers", type=int, default=1)
    parser.add_argument("--sample-start", type=int, required=True)
    parser.add_argument("--n-samples", type=int, required=True)
    parser.add_argument("--seed-runs", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--base-seed", type=int, default=20261019)
    parser.add_argument("--key", type=int, default=42)
    parser.add_argument("--pseudo-length", type=int, default=256)
    parser.add_argument("--expedit-masses", nargs="+", type=float, default=list(DEFAULT_EXPEDIT_MASSES))
    parser.add_argument("--expedit-min-k", type=int, default=1)
    parser.add_argument("--expedit-max-k", type=int, default=0)
    parser.add_argument("--pf-thresholds", nargs="+", type=float, default=list(DEFAULT_PF_THRESHOLDS))
    parser.add_argument("--pf-temperature", type=float, default=0.40)
    parser.add_argument("--pf-top-p", type=float, default=0.95)
    parser.add_argument("--pf-ngram", type=int, default=8)
    parser.add_argument("--selected-value", type=float)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--progress-every", type=int, default=5)
    return parser.parse_args()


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
    os.replace(temporary, path)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def seed_everything(seed: int) -> None:
    import torch
    from transformers import set_seed

    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    set_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def next_logits(model: Any, inputs: Any, attention_mask: Any, past: Any) -> tuple[Any, Any]:
    import torch

    with torch.inference_mode():
        if past is None:
            output = model(inputs, attention_mask=attention_mask, use_cache=True)
        else:
            output = model(
                inputs[:, -1:],
                attention_mask=attention_mask,
                past_key_values=past,
                use_cache=True,
            )
    return output.logits[:, -1, :], output.past_key_values


def mass_tag(value: float) -> str:
    return f"{round(value * 100):03d}"


def entropy_tag(value: float) -> str:
    return f"{round(value * 100):03d}"


def expedit_specs(masses: list[float]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {"name": "standard_u", "family": "standard", "mode": "u"},
        {"name": "fixed_m_topk12", "family": "fixed", "mode": "m", "top_k": 12},
        {"name": "fixed_w_topk12", "family": "fixed", "mode": "w", "top_k": 12},
    ]
    for value in masses:
        tag = mass_tag(value)
        specs.extend(
            [
                {"name": f"adaptive_m_mass{tag}", "family": "adaptive", "mode": "m", "mass": value},
                {"name": f"adaptive_w_mass{tag}", "family": "adaptive", "mode": "w", "mass": value},
            ]
        )
    return specs


def pf_specs(thresholds: list[float]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {"name": "standard_u", "family": "standard", "mode": "u"},
        {"name": "full_m", "family": "full_pf", "mode": "m"},
        {"name": "full_w", "family": "full_pf", "mode": "w"},
    ]
    for value in thresholds:
        tag = entropy_tag(value)
        specs.extend(
            [
                {"name": f"gated_m_h{tag}", "family": "gated_pf", "mode": "m", "threshold": value},
                {"name": f"gated_w_h{tag}", "family": "gated_pf", "mode": "w", "threshold": value},
            ]
        )
    return specs


def repetition_statistics(tokens: list[int]) -> dict[str, float]:
    if not tokens:
        return {"repeated_token_fraction": 0.0, "repeated_token_4gram_fraction": 0.0}
    repeated_tokens = len(tokens) - len(set(tokens))
    grams = [tuple(tokens[index : index + 4]) for index in range(max(0, len(tokens) - 3))]
    repeated_grams = len(grams) - len(set(grams))
    return {
        "repeated_token_fraction": repeated_tokens / len(tokens),
        "repeated_token_4gram_fraction": repeated_grams / len(grams) if grams else 0.0,
    }


def mean_or_none(values: list[float | int]) -> float | None:
    return float(np.mean(values)) if values else None


def generate_expedit(
    model: Any,
    tokenizer: Any,
    prompt: str,
    specs: list[dict[str, Any]],
    generation_seed: int,
    vocab_size: int,
    keyed_matrix: Any,
    pseudo_length: int,
    max_new_tokens: int,
    min_k: int,
    max_k: int,
) -> list[dict[str, Any]]:
    import torch

    seed_everything(generation_seed)
    batch = len(specs)
    encoded = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True).to(model.device)
    inputs = encoded.repeat(batch, 1)
    attention_mask = torch.ones_like(inputs)
    past = None
    generated: list[list[int]] = [[] for _ in specs]
    support_sizes: list[list[int]] = [[] for _ in specs]
    retained_masses: list[list[float]] = [[] for _ in specs]
    effective_entropies: list[list[float]] = [[] for _ in specs]
    full_entropies: list[list[float]] = [[] for _ in specs]
    selected_nlls: list[list[float]] = [[] for _ in specs]
    matched_generator = torch.Generator(device=model.device).manual_seed(generation_seed + 104729)
    categorical_generator = torch.Generator(device=model.device).manual_seed(generation_seed + 224737)
    shift_generator = torch.Generator(device="cpu").manual_seed(generation_seed + 13007)
    shift = int(torch.randint(pseudo_length, (1,), generator=shift_generator).item())

    for position in range(max_new_tokens):
        logits, past = next_logits(model, inputs, attention_mask, past)
        probabilities = torch.softmax(logits[:, :vocab_size].float(), dim=-1)
        step_entropy = probability_entropy(probabilities)
        matched_uniforms = torch.rand(
            (1, vocab_size), generator=matched_generator, device=model.device
        )
        keyed_uniforms = keyed_matrix[(shift + position) % pseudo_length].unsqueeze(0)
        categorical_uniform = torch.rand(
            (1, 1), generator=categorical_generator, device=model.device
        )
        selected_tokens = []
        for index, spec in enumerate(specs):
            row_probabilities = probabilities[index : index + 1]
            if spec["family"] == "standard":
                token = categorical_from_uniform(row_probabilities, categorical_uniform)
                audit = {
                    "support_size": torch.tensor([vocab_size], device=model.device),
                    "retained_mass": torch.tensor([1.0], device=model.device),
                    "effective_entropy": step_entropy[index : index + 1],
                }
            else:
                uniforms = matched_uniforms if spec["mode"] == "m" else keyed_uniforms
                if spec["family"] == "fixed":
                    token, audit = fixed_topk_exponential(
                        row_probabilities, uniforms, int(spec["top_k"])
                    )
                elif spec["family"] == "adaptive":
                    token, audit = adaptive_mass_exponential(
                        row_probabilities,
                        uniforms,
                        float(spec["mass"]),
                        min_k=min_k,
                        max_k=max_k,
                    )
                else:
                    raise ValueError(f"Unknown ExpEdit family: {spec['family']}")
            token_id = int(token.item())
            selected_tokens.append(token_id)
            generated[index].append(token_id)
            support_sizes[index].append(int(audit["support_size"].item()))
            retained_masses[index].append(float(audit["retained_mass"].item()))
            effective_entropies[index].append(float(audit["effective_entropy"].item()))
            full_entropies[index].append(float(step_entropy[index].item()))
            selected_probability = float(row_probabilities[0, token_id].item())
            selected_nlls[index].append(-math.log(max(selected_probability, np.finfo(np.float32).tiny)))
        tokens = torch.tensor(selected_tokens, dtype=torch.long, device=model.device).unsqueeze(1)
        inputs = torch.cat((inputs, tokens), dim=-1)
        attention_mask = torch.cat((attention_mask, attention_mask.new_ones((batch, 1))), dim=-1)

    output = []
    for spec, token_ids, sizes, masses, effective, full, nlls in zip(
        specs,
        generated,
        support_sizes,
        retained_masses,
        effective_entropies,
        full_entropies,
        selected_nlls,
    ):
        output.append(
            {
                "condition": spec["name"],
                "condition_spec": spec,
                "text": tokenizer.decode(token_ids, skip_special_tokens=True).strip(),
                "generated_token_ids": token_ids,
                "generated_token_count": len(token_ids),
                "keyed_shift": shift if spec["mode"] == "w" else None,
                "mean_support_size": mean_or_none(sizes),
                "minimum_support_size": min(sizes),
                "maximum_support_size": max(sizes),
                "mean_retained_mass": mean_or_none(masses),
                "minimum_retained_mass": min(masses),
                "mean_effective_entropy": mean_or_none(effective),
                "mean_full_entropy": mean_or_none(full),
                "mean_selected_self_nll": mean_or_none(nlls),
                **repetition_statistics(token_ids),
            }
        )
    return output


def pf_distribution_audit(
    logits: Any,
    temperature: float,
    top_p: float,
) -> tuple[int, float, float]:
    import torch

    probabilities = torch.softmax(logits.float() / temperature, dim=-1)
    sorted_probabilities, _ = torch.sort(probabilities, descending=True)
    cumulative = torch.cumsum(sorted_probabilities, dim=-1)
    support = cumulative - sorted_probabilities <= top_p
    retained_mass = float((sorted_probabilities * support).sum().item())
    normalized = torch.where(support, sorted_probabilities / max(retained_mass, 1e-12), 0.0)
    entropy = float(probability_entropy(normalized.unsqueeze(0)).item())
    return int(support.sum().item()), retained_mass, entropy


def generate_pf(
    model: Any,
    tokenizer: Any,
    prompt: str,
    specs: list[dict[str, Any]],
    generation_seed: int,
    vocab_size: int,
    key: int,
    ngram: int,
    pf_temperature: float,
    pf_top_p: float,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    import torch

    sys.path.insert(0, "assets/watermark_p2")
    from pf_core import PFParameters, keyed_uniforms, score_token_for_key, select_pf_token

    seed_everything(generation_seed)
    batch = len(specs)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"].to(
        model.device
    )
    inputs = encoded.repeat(batch, 1)
    attention_mask = torch.ones_like(inputs)
    past = None
    generated: list[list[int]] = [[] for _ in specs]
    detector_increments: list[list[float]] = [[] for _ in specs]
    full_entropies: list[list[float]] = [[] for _ in specs]
    active_flags: list[list[int]] = [[] for _ in specs]
    support_sizes: list[list[int]] = [[] for _ in specs]
    retained_masses: list[list[float]] = [[] for _ in specs]
    effective_entropies: list[list[float]] = [[] for _ in specs]
    active = [True] * batch
    matched_generator = torch.Generator(device=model.device).manual_seed(generation_seed + 104729)
    categorical_generator = torch.Generator(device=model.device).manual_seed(generation_seed + 224737)
    parameters = PFParameters(
        ngram=ngram,
        secret_seed=key,
        salt_key=35317,
        payload=0,
        temperature=pf_temperature,
        top_p=pf_top_p,
    )
    eos = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else -1

    for position in range(max_new_tokens):
        logits, past = next_logits(model, inputs, attention_mask, past)
        base_probabilities = torch.softmax(logits[:, :vocab_size].float(), dim=-1)
        base_entropies = probability_entropy(base_probabilities)
        matched_uniforms = torch.rand(
            vocab_size, generator=matched_generator, device=model.device
        )
        categorical_uniform = torch.rand(
            (1, 1), generator=categorical_generator, device=model.device
        )
        selected: list[int] = []
        for index, spec in enumerate(specs):
            if not active[index]:
                selected.append(eos if eos >= 0 else 0)
                continue
            entropy_value = float(base_entropies[index].item())
            if spec["family"] == "full_pf":
                use_pf = True
            elif spec["family"] == "gated_pf":
                gate, _ = entropy_gate(
                    base_probabilities[index : index + 1], float(spec["threshold"])
                )
                use_pf = bool(gate.item())
            elif spec["family"] == "standard":
                use_pf = False
            else:
                raise ValueError(f"Unknown PF family: {spec['family']}")

            keyed_increment_if_same: float | None = None
            if use_pf:
                if spec["mode"] == "m":
                    uniforms = matched_uniforms
                else:
                    uniforms = keyed_uniforms(
                        vocab_size,
                        inputs[index, -ngram:].tolist(),
                        parameters,
                        model.device,
                    )
                token_id, keyed_increment_if_same = select_pf_token(
                    logits[index, :vocab_size],
                    uniforms,
                    pf_temperature,
                    pf_top_p,
                )
                support_size, retained_mass, effective_entropy = pf_distribution_audit(
                    logits[index, :vocab_size], pf_temperature, pf_top_p
                )
            else:
                token = categorical_from_uniform(
                    base_probabilities[index : index + 1], categorical_uniform
                )
                token_id = int(token.item())
                support_size = vocab_size
                retained_mass = 1.0
                effective_entropy = entropy_value

            selected.append(token_id)
            full_entropies[index].append(entropy_value)
            active_flags[index].append(int(use_pf))
            support_sizes[index].append(support_size)
            retained_masses[index].append(retained_mass)
            effective_entropies[index].append(effective_entropy)
            if token_id == eos:
                active[index] = False
                continue
            if position >= ngram + 1:
                if spec["mode"] == "w" and use_pf and keyed_increment_if_same is not None:
                    increment = keyed_increment_if_same
                else:
                    increment = score_token_for_key(
                        token_id,
                        generated[index][-ngram:],
                        vocab_size,
                        parameters,
                        model.device,
                    )
                detector_increments[index].append(increment)
            generated[index].append(token_id)

        tokens = torch.tensor(selected, dtype=torch.long, device=model.device).unsqueeze(1)
        inputs = torch.cat((inputs, tokens), dim=-1)
        attention_mask = torch.cat((attention_mask, attention_mask.new_ones((batch, 1))), dim=-1)
        if not any(active):
            break

    output = []
    for spec, token_ids, increments, full, flags, sizes, masses, effective in zip(
        specs,
        generated,
        detector_increments,
        full_entropies,
        active_flags,
        support_sizes,
        retained_masses,
        effective_entropies,
    ):
        count = len(increments)
        output.append(
            {
                "condition": spec["name"],
                "condition_spec": spec,
                "text": tokenizer.decode(token_ids, skip_special_tokens=True).strip(),
                "generated_token_ids": token_ids,
                "generated_token_count": len(token_ids),
                "detection_score": float(sum(increments)),
                "scored_token_count": count,
                "normalized_detection_score": (
                    (sum(increments) - count) / math.sqrt(count) if count else None
                ),
                "mean_full_entropy": mean_or_none(full),
                "pf_active_fraction": mean_or_none(flags),
                "mean_support_size": mean_or_none(sizes),
                "minimum_support_size": min(sizes) if sizes else None,
                "maximum_support_size": max(sizes) if sizes else None,
                "mean_retained_mass": mean_or_none(masses),
                "minimum_retained_mass": min(masses) if masses else None,
                "mean_effective_entropy": mean_or_none(effective),
                **repetition_statistics(token_ids),
            }
        )
    return output


def main() -> None:
    args = parse_args()
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.selected_value is not None:
        expedit_masses = [args.selected_value]
        pf_thresholds = [args.selected_value]
    else:
        expedit_masses = list(args.expedit_masses)
        pf_thresholds = list(args.pf_thresholds)
    if args.stage == "test" and args.selected_value is None:
        raise ValueError("Test generation requires --selected-value from the locked calibration record")
    if args.algorithm == "ExpEdit" and any(not 0 < value <= 1 for value in expedit_masses):
        raise ValueError("Every ExpEdit mass threshold must be in (0, 1]")
    if args.algorithm == "PF" and any(value < 0 for value in pf_thresholds):
        raise ValueError("Every PF entropy threshold must be nonnegative")

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    all_sample_ids = list(range(args.sample_start, args.sample_start + args.n_samples))
    if not all_sample_ids or all_sample_ids[-1] >= len(dataset):
        raise ValueError("Requested sample range exceeds the dataset")
    sample_ids = [
        sample_id
        for ordinal, sample_id in enumerate(all_sample_ids)
        if ordinal % args.n_workers == args.worker_index
    ]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map={"": 0},
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).eval()
    vocab_size = min(len(tokenizer), int(model.config.vocab_size))

    keyed_matrix = None
    if args.algorithm == "ExpEdit":
        sys.path.insert(0, str(args.project_root.resolve()))
        from watermark.exp_edit.mersenne import MersenneRNG

        rng = MersenneRNG(args.key)
        values = np.fromiter(
            (rng.rand() for _ in range(args.pseudo_length * vocab_size)),
            dtype=np.float32,
            count=args.pseudo_length * vocab_size,
        ).reshape(args.pseudo_length, vocab_size)
        keyed_matrix = torch.from_numpy(values).to(model.device)
        specs = expedit_specs(expedit_masses)
    else:
        specs = pf_specs(pf_thresholds)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = {
        (int(row["sample_id"]), int(row["seed_run"]), str(row["condition"]))
        for row in load_jsonl(args.output)
        if row.get("status") == "ok"
    }
    source_paths = {
        "generator": Path(__file__).resolve(),
        "adaptive_core": Path(__file__).resolve().parent / "adaptive_core.py",
        "dataset": args.dataset.resolve(),
        "model_config": Path(args.model_path) / "config.json",
    }
    if args.algorithm == "PF":
        source_paths["pf_core"] = Path("assets/pf_core.py")
    else:
        source_paths["mersenne"] = args.project_root / "watermark/exp_edit/mersenne.py"
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_class": "prospectively specified attribution-guided redesign",
        "algorithm": args.algorithm,
        "stage": args.stage,
        "worker_index": args.worker_index,
        "n_workers": args.n_workers,
        "conditions": specs,
        "model_path": args.model_path,
        "dataset": str(args.dataset.resolve()),
        "sample_range": [all_sample_ids[0], all_sample_ids[-1]],
        "worker_sample_ids": sample_ids,
        "seed_runs": args.seed_runs,
        "max_new_tokens": args.max_new_tokens,
        "base_seed": args.base_seed,
        "key": args.key,
        "dtype": args.dtype,
        "vocab_size": vocab_size,
        "expedit": {
            "mass_thresholds": expedit_masses,
            "min_k": args.expedit_min_k,
            "max_k": args.expedit_max_k,
            "pseudo_length": args.pseudo_length,
        },
        "pf": {
            "entropy_thresholds": pf_thresholds,
            "gate_distribution": "temperature-1 full-vocabulary base distribution",
            "temperature": args.pf_temperature,
            "top_p": args.pf_top_p,
            "ngram": args.pf_ngram,
            "fallback": "temperature-1 full-vocabulary categorical sampling",
        },
        "common_random_numbers": {
            "matched_random_vector": "shared across M redesign conditions at each step",
            "categorical_uniform": "shared across standard-fallback conditions at each step",
            "keyed_structure": "same key and cyclic shift across W redesign conditions",
        },
        "software": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "numpy")
            },
        },
        "source_sha256": {name: sha256(path) for name, path in source_paths.items()},
    }
    atomic_json(args.output.with_suffix(".manifest.json"), manifest)

    total_groups = len(sample_ids) * args.seed_runs
    completed_groups = 0
    for sample_id in sample_ids:
        prompt = str(dataset[sample_id]["prompt"])
        for seed_run in range(args.seed_runs):
            expected = [(sample_id, seed_run, spec["name"]) for spec in specs]
            if all(key in completed for key in expected):
                completed_groups += 1
                continue
            generation_seed = args.base_seed + seed_run * 1_000_003 + sample_id
            try:
                if args.algorithm == "ExpEdit":
                    results = generate_expedit(
                        model,
                        tokenizer,
                        prompt,
                        specs,
                        generation_seed,
                        vocab_size,
                        keyed_matrix,
                        args.pseudo_length,
                        args.max_new_tokens,
                        args.expedit_min_k,
                        args.expedit_max_k,
                    )
                else:
                    results = generate_pf(
                        model,
                        tokenizer,
                        prompt,
                        specs,
                        generation_seed,
                        vocab_size,
                        args.key,
                        args.pf_ngram,
                        args.pf_temperature,
                        args.pf_top_p,
                        args.max_new_tokens,
                    )
                for result in results:
                    record_key = (sample_id, seed_run, result["condition"])
                    if record_key in completed:
                        continue
                    record = {
                        "created_utc": datetime.now(timezone.utc).isoformat(),
                        "algorithm": args.algorithm,
                        "stage": args.stage,
                        "worker_index": args.worker_index,
                        "sample_id": sample_id,
                        "seed_run": seed_run,
                        "generation_seed": generation_seed,
                        "watermark_key": args.key,
                        "prompt": prompt,
                        "status": "ok",
                        **result,
                    }
                    append_jsonl(args.output, record)
                    completed.add(record_key)
            except Exception as exc:
                for spec in specs:
                    record_key = (sample_id, seed_run, spec["name"])
                    if record_key in completed:
                        continue
                    append_jsonl(
                        args.output,
                        {
                            "created_utc": datetime.now(timezone.utc).isoformat(),
                            "algorithm": args.algorithm,
                            "stage": args.stage,
                            "worker_index": args.worker_index,
                            "sample_id": sample_id,
                            "seed_run": seed_run,
                            "generation_seed": generation_seed,
                            "watermark_key": args.key,
                            "prompt": prompt,
                            "condition": spec["name"],
                            "condition_spec": spec,
                            "status": "error",
                            "error": repr(exc),
                        },
                    )
            completed_groups += 1
            if completed_groups % args.progress_every == 0:
                print(
                    f"worker={args.worker_index} {args.algorithm} {args.stage} "
                    f"groups={completed_groups}/{total_groups}",
                    flush=True,
                )
    print(f"completed worker {args.worker_index}: {args.output}", flush=True)


if __name__ == "__main__":
    main()
