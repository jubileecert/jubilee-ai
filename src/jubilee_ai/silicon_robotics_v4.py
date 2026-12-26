"""[ANALYTICAL_REFERENCE_MODEL — NOT PRODUCTION HARDWARE/RUNTIME]

Jubilee AI v4.0 — Analytical Reference Model for GPU 294-Bit Tile Schedules, 26-Bit ExactBnB Native Gate,
Integer Actuator Hold Law, Non-Refundable Passivity Tank & Last Physical Latch Revocation.

Scope notice: Pure-Python analytical/toy reference model mirroring the formally verified Lean 4.36.0
theorems below; this module does NOT drive production GPU hardware or physical robotics actuators.

Pure NumPy + standard library (zero `assert` statements).
Directly mirrors the formally verified Lean 4.36.0 theorems in:
  - `lean/HeldCommandMinimax.lean` (`V4-M07`)
  - `lean/RevocablePassivity.lean` (`V4-M14`)
  - `lean/ExactBnBNativeGate.lean` (`V4-M21`)
  - `lean/CheckedTileGraph.lean` (`V4-M35`)
  - `lean/JubileeLatchRevocationVerified.lean` (`V4-M42`)
  - `lean/JubileeHybridReturn.lean` (`V4-M49`)
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
import threading
from typing import List, Optional, Sequence, Tuple

from ._guards import require_strict_int


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _require_exact_int(value: object, name: str, *, min_value: Optional[int] = None) -> int:
    """Strict exact-int guard rejecting custom `int` subclasses, `bool`, `np.bool_`, and `Enum` (`W2-06-S06-F06`)."""
    if type(value) is int:
        out = value
    else:
        np_mod = sys.modules.get("numpy")
        if (
            np_mod is not None
            and isinstance(value, np_mod.integer)
            and not isinstance(value, np_mod.bool_)
            and type(value).__module__ == "numpy"
        ):
            out = int(value)
        else:
            raise ValueError(f"{name} must be an exact int (got {type(value).__name__}: {value!r}).")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {out}).")
    return out


# ============================================================================
# 1. GPU 294-Bit Checked Tile Graph Certificate (`V4-M35` / CheckedTileGraph)
# ============================================================================


@dataclass(frozen=True)
class TileGraph294Certificate:
    """Verified GPU 294-bit reduction plan & fence certificate through `K = 65,536` (`V4-M35`)."""

    num_leaves: int
    wire_bits: int
    affine_plans_required: int
    fences_required: int
    record_probes_required: int
    valid: bool
    reason: str


def verify_checked_tile_graph_294(
    num_leaves: int,
    wire_bits: int = 294,
    num_affine_plans: int = 2,
    num_fences: int = 2,
    corruptible_records: int = 0,
    record_probes_executed: int = 0,
) -> TileGraph294Certificate:
    """Verify the `V4-M35` GPU carry & ownership certificate.

    Proved in `CheckedTileGraph.lean`:
      - 2 checked affine plans + 2 fences suffice for every legal 294-bit tree & dense byte
        schedule through `K = 65,536`.
      - `N` independently corruptible records require exact `N` deterministic single-record probes.
    """
    nl = require_strict_int(num_leaves, "num_leaves", min_value=1)
    wb = require_strict_int(wire_bits, "wire_bits", min_value=0)
    nap = require_strict_int(num_affine_plans, "num_affine_plans", min_value=0)
    nf = require_strict_int(num_fences, "num_fences", min_value=0)
    cr = require_strict_int(corruptible_records, "corruptible_records", min_value=0)
    rpe = require_strict_int(record_probes_executed, "record_probes_executed", min_value=0)
    if nl > 65536:
        return TileGraph294Certificate(nl, wb, 2, 2, cr, False, "K exceeds 65536 certified ceiling")
    if wb < 294:
        return TileGraph294Certificate(nl, wb, 2, 2, cr, False, "wire_bits below 294-bit minimax floor")
    if nap < 2 or nf < 2:
        return TileGraph294Certificate(nl, wb, 2, 2, cr, False, "requires >= 2 affine plans and >= 2 fences")
    if rpe < cr:
        return TileGraph294Certificate(nl, wb, 2, 2, cr, False, "insufficient record probes for N corruptible records")
    return TileGraph294Certificate(nl, wb, 2, 2, cr, True, "ANALYTICAL_294BIT_WIRE_SCHEDULE_MODEL")


# ============================================================================
# 2. ExactBnB 26-Bit Native Branch Precision Gate (`V4-M21` / ExactBnBNativeGate)
# ============================================================================


@dataclass(frozen=True)
class ExactBnBPrecisionCheck:
    """Exact bit-width certification for ExactBnB codes in `[-127, 127]` (`V4-M21`)."""

    dim: int
    low_bits: int
    max_upper_bound: int
    min_safe_bits: int
    collision_free: bool


def check_exact_bnb_native_bits(dim: int, low_bits: int, max_abs_code: int = 127) -> ExactBnBPrecisionCheck:
    """Certify exact low-bit precision for `ExactBnB` strict-cut readers (`V4-M21`)."""
    d = require_strict_int(dim, "dim", min_value=1)
    lb = require_strict_int(low_bits, "low_bits", min_value=1)
    mac = require_strict_int(max_abs_code, "max_abs_code", min_value=1)
    max_val = d * (2 * mac) ** 2
    min_bits = max_val.bit_length()
    return ExactBnBPrecisionCheck(
        dim=d,
        low_bits=lb,
        max_upper_bound=int(max_val),
        min_safe_bits=int(min_bits),
        collision_free=(lb >= min_bits),
    )


# ============================================================================
# 3. Integer Actuator Missed-Update Hold Law (`V4-M07` / HeldCommandMinimax)
# ============================================================================


@dataclass(frozen=True)
class ActuatorHoldBounds:
    """Exact scalar `H_max` and `d`-axis joint command cardinality (`V4-M07`)."""

    h_max: int
    step_quantum_k: Optional[int]
    joint_commands_required: Optional[int]
    feasible: bool


def compute_actuator_hold_bounds(
    safety_band_B: int,
    sensor_error_E: int,
    disturbance_D: int,
    *,
    requested_hold_H: Optional[int] = None,
    axes_d: int = 1,
) -> ActuatorHoldBounds:
    """Exact minimax actuator hold law (`V4-M07` / HeldCommandMinimax.lean)."""
    b = require_strict_int(safety_band_B, "safety_band_B", min_value=0)
    e = require_strict_int(sensor_error_E, "sensor_error_E", min_value=0)
    d_val = require_strict_int(disturbance_D, "disturbance_D", min_value=1)
    ax = require_strict_int(axes_d, "axes_d", min_value=1)
    _require(b >= e, "safety_band_B must be >= sensor_error_E")
    h_max = (2 * (b - e) + 1) // (2 * d_val + 1)
    if requested_hold_H is None:
        return ActuatorHoldBounds(h_max=h_max, step_quantum_k=None, joint_commands_required=None, feasible=(h_max >= 1))
    h_req = require_strict_int(requested_hold_H, "requested_hold_H", min_value=1)
    if h_req > h_max:
        return ActuatorHoldBounds(h_max=h_max, step_quantum_k=0, joint_commands_required=None, feasible=False)
    k_val = (2 * (b - e - h_req * d_val) + 1) // h_req
    if k_val <= 0:
        return ActuatorHoldBounds(h_max=h_max, step_quantum_k=k_val, joint_commands_required=None, feasible=False)
    # Exact arbitrary-precision integer ceil(2*D / k_val) (zero float64 precision loss!)
    per_axis = 1 + (2 * d_val + k_val - 1) // k_val
    return ActuatorHoldBounds(
        h_max=h_max,
        step_quantum_k=int(k_val),
        joint_commands_required=int(per_axis ** ax),
        feasible=True,
    )


# ============================================================================
# 4. Non-Refundable Passivity Tank (`V4-M14` / RevocablePassivity.lean)
# ============================================================================


@dataclass(frozen=True)
class PassivityTankRequirements:
    """Exact starting balance and clipping-tank capacity for signed energy traces (`V4-M14`)."""

    min_starting_balance: int
    min_tank_capacity: int


def compute_passivity_tank_requirements(net_deltas: Sequence[int]) -> PassivityTankRequirements:
    """Compute exact minimum starting balance (max prefix debit) & capacity (max contiguous debit)."""
    if isinstance(net_deltas, (bytes, bytearray, memoryview, str, dict, set, frozenset)):
        raise ValueError(
            f"net_deltas must be an ordered sequence of exact ints, got {type(net_deltas).__name__}."
        )
    prefix = 0
    max_prefix_debit = 0
    cur_debit = 0
    max_contig_debit = 0
    for i, d in enumerate(net_deltas):
        val = _require_exact_int(d, f"net_deltas[{i}]")
        prefix += val
        if -prefix > max_prefix_debit:
            max_prefix_debit = -prefix
        cur_debit = max(0, cur_debit - val)
        if cur_debit > max_contig_debit:
            max_contig_debit = cur_debit
    return PassivityTankRequirements(
        min_starting_balance=int(max_prefix_debit),
        min_tank_capacity=int(max_contig_debit),
    )


class NonRefundablePassivityTank:
    """Clipping passivity tank forbidding energy-laundering refunds on skill excision (`V4-M14`)."""

    def __init__(self, capacity: int, initial_balance: int) -> None:
        cap = _require_exact_int(capacity, "capacity", min_value=0)
        ib = _require_exact_int(initial_balance, "initial_balance", min_value=0)
        _require(0 <= ib <= cap, "invalid tank capacity/initial_balance")
        self.capacity = cap
        self.balance = ib
        self.total_metered_supply = ib
        self.total_excision_events = 0
        self._lock = threading.RLock()

    def step(self, delta_energy: int) -> bool:
        """Apply signed energy delta (`< 0` draw, `> 0` deposit clipped at `capacity`). Fails closed if underflow."""
        de = _require_exact_int(delta_energy, "delta_energy")
        with self._lock:
            nxt = self.balance + de
            if nxt < 0:
                return False
            if de > 0:
                self.total_metered_supply += de
            self.balance = min(self.capacity, nxt)
            return True

    def on_skill_excision(self, excised_skill_id: int) -> int:
        """Physical passivity law: skill excision grants ZERO energy refund (prevents free-energy cycles)."""
        _require_exact_int(excised_skill_id, "excised_skill_id")
        with self._lock:
            self.total_excision_events += 1
            return self.balance


# ============================================================================
# 5. Last Physical Latch Revocation & Guarded Contact Brake (`V4-M42` & `V4-M49`)
# ============================================================================


@dataclass(frozen=True)
class LatchBrakingEnvelope:
    """Exact latch freshness tags & worst-case braking displacement (`V4-M42`)."""

    required_tag_values: int
    remaining_drive_slots: int
    max_braking_displacement: int


def compute_latch_braking_envelope(
    max_gap_B: int,
    hold_H: int,
    age: int,
    drive_cap_K: int,
    velocity_V: int,
) -> LatchBrakingEnvelope:
    """Exact freshness tags `B + 1` and carried-drive displacement through braking (`V4-M42`)."""
    b = require_strict_int(max_gap_B, "max_gap_B", min_value=0)
    h = require_strict_int(hold_H, "hold_H", min_value=0)
    a = require_strict_int(age, "age", min_value=0)
    k = require_strict_int(drive_cap_K, "drive_cap_K", min_value=0)
    v = require_strict_int(velocity_V, "velocity_V", min_value=0)
    R = min(k, max(0, h - a))
    v_peak = v + 4 * R
    disp = R * v + 2 * R * (R + 1) + (v_peak * (v_peak - 1)) // 2 if v_peak >= 1 else 0
    return LatchBrakingEnvelope(
        required_tag_values=b + 1,
        remaining_drive_slots=int(R),
        max_braking_displacement=int(disp),
    )


@dataclass(frozen=True)
class HybridBrakeCheck:
    """Minimax contact recovery radius & guarded brake pulse certification (`V4-M49`)."""

    minimax_recovery_radius_ticks: int
    worst_case_brake_pulses: int
    within_recovery_radius: bool
    pulses_needed: int


def certify_hybrid_contact_brake(
    error_ticks: int,
    minimax_radius: int = 5,
    max_brake_pulses: int = 10,
) -> HybridBrakeCheck:
    """Certify scalar rest-to-rest contact recovery (`V4-M49` / JubileeHybridReturn.lean)."""
    et = require_strict_int(error_ticks, "error_ticks")
    # JubileeHybridReturn.lean (`return_lower`) proves minimax_radius >= 5 unconditionally (`B04-F15`)
    mr = require_strict_int(minimax_radius, "minimax_radius", min_value=5)
    mp = require_strict_int(max_brake_pulses, "max_brake_pulses", min_value=0)
    err = abs(et)
    pulses = 2 * err
    return HybridBrakeCheck(
        minimax_recovery_radius_ticks=mr,
        worst_case_brake_pulses=mp,
        within_recovery_radius=(err <= mr and pulses <= mp),
        pulses_needed=int(pulses),
    )
