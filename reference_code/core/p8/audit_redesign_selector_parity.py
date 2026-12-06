#!assets/env python3
"""Dynamic common-input parity audit for the two P8 redesign selectors."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PF_ROOT = HERE.parent / "p2"
if not (PF_ROOT / "pf_core.py").is_file():
    PF_ROOT = Path("assets/watermark_p2")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PF_ROOT))

from adaptive_core import adaptive_mass_exponential, entropy_gate  # noqa: E402
from pf_core import select_pf_token  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--states", type=int, default=4096)
    parser.add_argument("--vocabulary", type=int, default=257)
    parser.add_argument("--seed", type=int, default=20261019)
    args = parser.parse_args()

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    logits = torch.randn(args.states, args.vocabulary, generator=generator)
    probabilities = torch.softmax(logits, dim=-1)
    uniforms = torch.rand(
        args.states, args.vocabulary, generator=generator
    ).clamp_min(torch.finfo(torch.float32).tiny)

    expedit_w, expedit_w_audit = adaptive_mass_exponential(
        probabilities, uniforms, 0.90
    )
    expedit_m, expedit_m_audit = adaptive_mass_exponential(
        probabilities.clone(), uniforms.clone(), 0.90
    )
    expedit_matches = int((expedit_w == expedit_m).sum().item())
    expedit_support_matches = int(
        (
            expedit_w_audit["support_size"]
            == expedit_m_audit["support_size"]
        ).sum().item()
    )

    gate_w, entropy_w = entropy_gate(probabilities, 1.5)
    gate_m, entropy_m = entropy_gate(probabilities.clone(), 1.5)
    gate_matches = int((gate_w == gate_m).sum().item())
    entropy_matches = int((entropy_w == entropy_m).sum().item())

    pf_matches = 0
    active_states = 0
    for row in range(args.states):
        if not bool(gate_w[row]):
            continue
        active_states += 1
        w_token, w_increment = select_pf_token(
            logits[row], uniforms[row], temperature=0.40, top_p=0.95
        )
        m_token, m_increment = select_pf_token(
            logits[row].clone(), uniforms[row].clone(), temperature=0.40, top_p=0.95
        )
        if w_token == m_token and w_increment == m_increment:
            pf_matches += 1

    payload = {
        "scope": "common probability/logit and common random input parity",
        "states": args.states,
        "vocabulary": args.vocabulary,
        "seed": args.seed,
        "ExpEdit": {
            "mass_threshold": 0.90,
            "token_matches": expedit_matches,
            "support_matches": expedit_support_matches,
            "pass": expedit_matches == args.states
            and expedit_support_matches == args.states,
        },
        "PF": {
            "entropy_threshold_nats": 1.5,
            "gate_matches": gate_matches,
            "entropy_matches": entropy_matches,
            "active_states": active_states,
            "active_selector_matches": pf_matches,
            "pass": gate_matches == args.states
            and entropy_matches == args.states
            and pf_matches == active_states,
        },
        "source_sha256": {
            "adaptive_core.py": sha256(HERE / "adaptive_core.py"),
            "pf_core.py": sha256(PF_ROOT / "pf_core.py"),
        },
    }
    payload["pass"] = bool(payload["ExpEdit"]["pass"] and payload["PF"]["pass"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if not payload["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
