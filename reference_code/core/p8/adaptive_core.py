#!assets/env python3
"""Shared adaptive-support and entropy-gating primitives for P8."""

from __future__ import annotations

from typing import Any


def probability_entropy(probabilities: Any) -> Any:
    """Return row-wise entropy in nats for normalized probabilities."""
    import torch

    safe = probabilities.clamp_min(torch.finfo(torch.float32).tiny)
    return -(probabilities * torch.log(safe)).sum(dim=-1)


def categorical_from_uniform(probabilities: Any, uniforms: Any) -> Any:
    """Inverse-CDF categorical sampling with an explicit common random number."""
    import torch

    if probabilities.ndim != 2:
        raise ValueError("probabilities must have shape [batch, vocabulary]")
    if uniforms.ndim == 1:
        uniforms = uniforms.unsqueeze(-1)
    if uniforms.shape != (probabilities.shape[0], 1):
        raise ValueError("uniforms must have shape [batch, 1]")
    cumulative = probabilities.cumsum(dim=-1)
    cumulative[:, -1] = 1.0
    selected = torch.searchsorted(cumulative, uniforms.clamp(0.0, 1.0), right=False)
    return selected.clamp_max(probabilities.shape[-1] - 1)


def fixed_topk_exponential(
    probabilities: Any,
    uniforms: Any,
    top_k: int,
) -> tuple[Any, dict[str, Any]]:
    """ExpEdit exponential race over fixed top-k or the full vocabulary."""
    import torch

    if probabilities.shape != uniforms.shape:
        raise ValueError("probability and uniform tensors must have identical shapes")
    vocabulary = probabilities.shape[-1]
    if top_k > 0:
        width = min(int(top_k), vocabulary)
        candidate_probabilities, candidate_indices = torch.topk(probabilities, width, dim=-1)
        candidate_uniforms = uniforms.gather(-1, candidate_indices)
    else:
        width = vocabulary
        candidate_probabilities = probabilities
        candidate_indices = torch.arange(vocabulary, device=probabilities.device).expand_as(probabilities)
        candidate_uniforms = uniforms
    scores = torch.where(
        candidate_probabilities > 0,
        torch.log(candidate_uniforms.clamp_min(torch.finfo(torch.float32).tiny))
        / candidate_probabilities,
        torch.full_like(candidate_probabilities, -torch.inf),
    )
    selected_position = torch.argmax(scores, dim=-1, keepdim=True)
    selected = candidate_indices.gather(-1, selected_position)
    mass = candidate_probabilities.sum(dim=-1)
    normalized = candidate_probabilities / mass.unsqueeze(-1).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    return selected, {
        "support_size": torch.full_like(mass, width, dtype=torch.long),
        "retained_mass": mass,
        "effective_entropy": probability_entropy(normalized),
    }


def adaptive_mass_exponential(
    probabilities: Any,
    uniforms: Any,
    mass_threshold: float,
    min_k: int = 1,
    max_k: int = 0,
) -> tuple[Any, dict[str, Any]]:
    """Run ExpEdit over the smallest ranked support reaching a mass threshold."""
    import torch

    if probabilities.shape != uniforms.shape:
        raise ValueError("probability and uniform tensors must have identical shapes")
    if not 0 < mass_threshold <= 1:
        raise ValueError("mass_threshold must be in (0, 1]")
    vocabulary = probabilities.shape[-1]
    if min_k < 1 or min_k > vocabulary:
        raise ValueError("min_k must be within the vocabulary")
    if max_k < 0 or (max_k and max_k < min_k):
        raise ValueError("max_k must be zero or at least min_k")

    sorted_probabilities, sorted_indices = torch.sort(probabilities, dim=-1, descending=True)
    cumulative_before = sorted_probabilities.cumsum(dim=-1) - sorted_probabilities
    support = cumulative_before < mass_threshold
    support[:, :min_k] = True
    if max_k:
        support[:, min(max_k, vocabulary) :] = False
    support_size = support.sum(dim=-1)
    retained_mass = (sorted_probabilities * support).sum(dim=-1)
    sorted_uniforms = uniforms.gather(-1, sorted_indices)
    scores = torch.where(
        support & (sorted_probabilities > 0),
        torch.log(sorted_uniforms.clamp_min(torch.finfo(torch.float32).tiny))
        / sorted_probabilities,
        torch.full_like(sorted_probabilities, -torch.inf),
    )
    selected_position = torch.argmax(scores, dim=-1, keepdim=True)
    selected = sorted_indices.gather(-1, selected_position)
    normalized = torch.where(
        support,
        sorted_probabilities / retained_mass.unsqueeze(-1).clamp_min(
            torch.finfo(torch.float32).tiny
        ),
        0.0,
    )
    return selected, {
        "support_size": support_size,
        "retained_mass": retained_mass,
        "effective_entropy": probability_entropy(normalized),
    }


def entropy_gate(probabilities: Any, threshold: float) -> tuple[Any, Any]:
    """Return the PF activation mask and base-distribution entropy."""
    entropy = probability_entropy(probabilities)
    return entropy > threshold, entropy
