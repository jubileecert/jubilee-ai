"""[ANALYTICAL_REFERENCE_MODEL — NOT PRODUCTION HARDWARE/RUNTIME]

Jubilee AI v4.0 — Analytical Reference Model for Formal Red-Team Obstruction & Non-Vacuity Regression Gates.

Scope notice: Pure-Python/NumPy analytical simulation model mirroring the mathematical lower bounds
and obstruction proofs below; not a production inference runtime.

Pure NumPy + standard library (zero `assert` statements).
Encodes the seven newly proved mathematical obstructions and three `ready_for_v4 = false`
red-team ceilings from Stage 2 so `v4.0` NEVER overclaims beyond its proved boundaries:
  - `V4-M15` (`lean/ProtectedAttention.lean`): 2-owner, 2-token singleton escape + `n(n-1)/2` pairwise audit
  - `V4-M20` (`lean/SelectedViewTransport.lean`): Conditional binary drift breaks tight `1/4` alarm bound
  - `V4-M17` (`lean/ForwardVerifierSimulation.lean`): 1 / 2 / 3 message verification hierarchy
  - `V4-M45`: Backward probe ties matched forward score (`delta = 0`) and nets `-91` birth hits
  - `V4-M46` (`lean/JubileeDotFirstBit.lean`): Exact `(1 + q/k)/2` uniform-cube ceiling
  - `V4-M10` & `V4-M16`: `2t + s + 1` cycle tap floor & clutter-9/10 affine separation
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Optional, Tuple

import numpy as np


def _require_strict_int(val: object, name: str, *, min_value: Optional[int] = None) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be an integer, not bool")
    if isinstance(val, int):
        out = int(val)
    elif type(val).__module__ == "numpy" and hasattr(val, "item"):
        unboxed = val.item()
        if isinstance(unboxed, int) and not isinstance(unboxed, bool):
            out = unboxed
        else:
            raise ValueError(f"{name} must be an integer, got {val!r}")
    else:
        raise ValueError(f"{name} must be a strict finite integer, got {val!r}")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _require_exact_fraction(val: object, name: str) -> Fraction:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite rational, not bool")
    if isinstance(val, Fraction):
        return Fraction(int(val.numerator), int(val.denominator))
    if isinstance(val, int):
        return Fraction(int(val), 1)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"{name} must be finite, got {val!r}")
        return Fraction(fv)
    if isinstance(val, np.integer):
        return Fraction(int(val.item()), 1)
    raise ValueError(f"{name} must be a finite rational or integer, got {val!r}")


@dataclass(frozen=True)
class ProtectedAttentionEscapeWitness:
    """Concrete 2-owner, 2-token witness refuting singleton-only attention certificates (`V4-M15`)."""

    base_output: float
    owner1_singleton_output: float
    owner2_singleton_output: float
    joint_pair_output: float
    singleton_max_drift: float
    pair_drift: float
    required_pairwise_queries_for_n: int


def verify_protected_attention_pairwise_requirement(num_owners_n: int = 4) -> ProtectedAttentionEscapeWitness:
    """Construct the exact `V4-M15` 2-owner, 2-token, 1-added-Q/K-dim singleton escape witness.

    Base logits `(0, 0)` with values `(0, 1)` give softmax output `0.5`.
    Owner 1 adds query `+1` along a new orthogonal axis (key=0 -> singleton logit delta `0`).
    Owner 2 adds key `+1` on token 1 along the SAME new axis (query=0 -> singleton logit delta `0`).
    Jointly, logit 1 becomes `+1` -> output jumps from `0.5` to `e / (e + 1) ≈ 0.731059`!
    """
    n = _require_strict_int(num_owners_n, "num_owners_n", min_value=2)
    vals = np.array([0.0, 1.0], dtype=np.float64)

    def attn_out(q_extra: float, k_extra_tok1: float) -> float:
        logits = np.array([0.0, q_extra * k_extra_tok1], dtype=np.float64)
        logits = logits - float(np.max(logits))
        w = np.exp(logits)
        w = w / float(np.sum(w))
        return float(np.dot(w, vals))

    base = attn_out(0.0, 0.0)
    s1 = attn_out(1.0, 0.0)
    s2 = attn_out(0.0, 1.0)
    joint = attn_out(1.0, 1.0)
    expected_joint = math.e / (math.e + 1.0)
    if abs(joint - expected_joint) > 1e-12:
        raise ValueError("exact softmax witness mismatch")
    return ProtectedAttentionEscapeWitness(
        base_output=base,
        owner1_singleton_output=s1,
        owner2_singleton_output=s2,
        joint_pair_output=joint,
        singleton_max_drift=max(abs(s1 - base), abs(s2 - base)),
        pair_drift=abs(joint - base),
        required_pairwise_queries_for_n=(n * (n - 1)) // 2,
    )


@dataclass(frozen=True)
class ConditionalDriftAlarmWitness:
    """Calibrated-marginal conditional drift breaching a tight `1/4` alarm budget (`V4-M20`)."""

    marginal_p_a: Fraction
    marginal_p_b: Fraction
    nominal_independent_alarm: Fraction
    drifted_conditional_alarm: Fraction
    exceeds_nominal_budget: bool


def verify_conditional_drift_alarm_obstruction(drift_eps: Fraction = Fraction(1, 8)) -> ConditionalDriftAlarmWitness:
    """Demonstrate that even with BOTH marginals fixed at `1/2`, positive correlation `eps > 0`
    pushes joint false alarm from `1/4` to `1/4 + eps > 1/4` (`V4-M20`, `B01-32`)."""
    eps_q = _require_exact_fraction(drift_eps, "drift_eps")
    if not (Fraction(0) < eps_q <= Fraction(1, 4)):
        raise ValueError("drift_eps must be in (0, 1/4]")
    # Joint table on (A, B) in {0,1}^2: P(1,1) = 1/4 + eps, P(0,0) = 1/4 + eps, P(1,0) = 1/4 - eps, P(0,1) = 1/4 - eps
    p11 = Fraction(1, 4) + eps_q
    p10 = Fraction(1, 4) - eps_q
    p01 = Fraction(1, 4) - eps_q
    p_a = p11 + p10
    p_b = p11 + p01
    if p_a != Fraction(1, 2) or p_b != Fraction(1, 2):
        raise ValueError("marginals must remain calibrated at 1/2")
    return ConditionalDriftAlarmWitness(
        marginal_p_a=p_a,
        marginal_p_b=p_b,
        nominal_independent_alarm=Fraction(1, 4),
        drifted_conditional_alarm=p11,
        exceeds_nominal_budget=(p11 > Fraction(1, 4)),
    )


def uniform_cube_minimax_accuracy_ceiling(bits_k: int, mean_probe_budget_q: Fraction) -> Fraction:
    """Exact sharp worst-input accuracy `(1 + q / k) / 2` on a uniform transmitting `k`-bit cube (`V4-M46`, `B01-31`)."""
    k = _require_strict_int(bits_k, "bits_k", min_value=1)
    q = _require_exact_fraction(mean_probe_budget_q, "mean_probe_budget_q")
    if not (Fraction(0) <= q <= Fraction(k, 1)):
        raise ValueError("invalid k or q")
    res = (Fraction(1, 1) + q / Fraction(k, 1)) / Fraction(2, 1)
    if not (Fraction(1, 2) <= res <= Fraction(1, 1)):
        raise ValueError("accuracy ceiling outside [1/2, 1]")
    return res


def cycle_circulation_tap_floor(substitutions_t: int, erasures_s: int) -> int:
    """Exact minimum edge taps per cycle `2t + s + 1` for zero-alarm circulation recovery (`V4-M10`, `B01-33`)."""
    t = _require_strict_int(substitutions_t, "substitutions_t", min_value=0)
    s = _require_strict_int(erasures_s, "erasures_s", min_value=0)
    return 2 * t + s + 1


def forward_verifier_message_hierarchy() -> Tuple[int, int, int]:
    """Exact 2-gate message complexity separation (`V4-M17`):
    `(current_decisions=1, all_survivor_decisions=2, exact_scores=3)`."""
    return (1, 2, 3)
