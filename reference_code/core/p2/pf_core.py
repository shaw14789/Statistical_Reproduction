#!assets/env python3
"""Core Permute-and-Flip sampling and detection primitives.

The sampling rule follows MarkLLM commit
0a4fe8c642b31b8a8c4993615b1c70a0c300d918.  Keeping it in a small module
lets the keyed and mechanism-matched generators share exactly the same
candidate filtering and token-selection code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


UINT64_MODULUS = 2**64 - 1


@dataclass(frozen=True)
class PFParameters:
    ngram: int = 8
    secret_seed: int = 0
    salt_key: int = 35317
    payload: int = 0
    temperature: float = 1.0
    top_p: float = 1.0

    def validate(self) -> None:
        if self.ngram < 1:
            raise ValueError("ngram must be positive")
        if self.temperature <= 0:
            raise ValueError("PF experiments require temperature > 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.payload < 0:
            raise ValueError("payload must be nonnegative")


def context_seed(token_ids: Sequence[int], secret_seed: int, salt_key: int) -> int:
    """Reproduce MarkLLM's hash seeding for one n-gram context."""
    seed = int(secret_seed)
    for token_id in token_ids:
        seed = (seed * int(salt_key) + int(token_id)) % UINT64_MODULUS
    return seed


def keyed_uniforms(
    vocab_size: int,
    context_token_ids: Sequence[int],
    parameters: PFParameters,
    device: torch.device | str,
) -> torch.Tensor:
    """Generate the context-keyed random vector used by PF watermarking."""
    seed = context_seed(context_token_ids, parameters.secret_seed, parameters.salt_key)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    uniforms = torch.rand(vocab_size, generator=generator, device=device)
    if parameters.payload:
        uniforms = uniforms.roll(-parameters.payload)
    return uniforms


def top_p_probabilities(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return MarkLLM's sorted and renormalized nucleus distribution."""
    if logits.ndim != 1:
        raise ValueError(f"Expected one-dimensional logits, got {tuple(logits.shape)}")
    probabilities = torch.softmax(logits.float() / temperature, dim=-1)
    sorted_probabilities, sorted_indices = torch.sort(probabilities, descending=True)
    if top_p < 1.0:
        cumulative = torch.cumsum(sorted_probabilities, dim=-1)
        remove = cumulative - sorted_probabilities > top_p
        sorted_probabilities = sorted_probabilities.masked_fill(remove, 0.0)
        sorted_probabilities = sorted_probabilities / sorted_probabilities.sum()
    return sorted_probabilities, sorted_indices


def select_pf_token(
    logits: torch.Tensor,
    uniforms_by_token_id: torch.Tensor,
    temperature: float,
    top_p: float,
) -> tuple[int, float]:
    """Select a PF token and return its detector increment.

    MarkLLM computes ``argmax(log(p_i) - log(r_i))`` after top-p filtering.
    The detector increment for payload zero is ``-log(r_y)`` for the selected
    token ``y``.
    """
    sorted_probabilities, sorted_indices = top_p_probabilities(logits, temperature, top_p)
    if uniforms_by_token_id.shape != logits.shape:
        raise ValueError(
            f"Uniform vector shape {tuple(uniforms_by_token_id.shape)} does not match logits "
            f"shape {tuple(logits.shape)}"
        )
    sorted_uniforms = uniforms_by_token_id[sorted_indices].clamp_min(
        torch.finfo(torch.float32).tiny
    )
    scores = torch.log(sorted_probabilities) - torch.log(sorted_uniforms)
    sorted_position = int(torch.argmax(scores).item())
    token_id = int(sorted_indices[sorted_position].item())
    detector_increment = float(-torch.log(uniforms_by_token_id[token_id].clamp_min(
        torch.finfo(torch.float32).tiny
    )).item())
    return token_id, detector_increment


def score_token_for_key(
    token_id: int,
    context_token_ids: Sequence[int],
    vocab_size: int,
    parameters: PFParameters,
    device: torch.device | str,
) -> float:
    """Return the keyed PF detector increment for one observed token."""
    uniforms = keyed_uniforms(vocab_size, context_token_ids, parameters, device)
    value = uniforms[int(token_id)].clamp_min(torch.finfo(torch.float32).tiny)
    return float(-torch.log(value).item())

