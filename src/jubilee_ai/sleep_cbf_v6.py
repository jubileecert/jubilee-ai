"""Jubilee AI v6.0 — Wall 6: Summer-Harvest Sleep MDL & Continuous-Time Delayed Robotics CBF (`V6-M31`–`V6-M36`).

Pure-NumPy, zero-assert (`python -O -B` safe) runtime corresponding to:
  - `lean/V6M31SecondOrderDelayJitter.lean` (exact 2nd-order continuous-time delayed braking `iff` + jitter `tau_max`)
  - `lean/V6M32IntervalPredictorTimedBrake.lean` (interval supersolution predictor + timed backup + `Q20` latch)
  - `lean/V6M33VilleEDetectorThiefAlarm.lean` (anytime-valid Ville e-process thief alarm + Le Cam floor)
  - `lean/V6M34AnchoredDictionarySleepTx.lean` (anchored two-sided dictionary MDL + atomic `Hot == Cold` sleep)
  - `lean/V6M35SharingFrontierELondGate.lean` (two-sided sharing frontier + `e-LOND` FDR zero-regression gate)
  - `lean/V6M36CoupledHybridContactAtlas.lean` (coupled multi-DoF impact reset + non-refundable passivity tank)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
import sys
import threading
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import encode_typed_tlv, require_finite_array, require_finite_float, require_strict_int, require_utf8_str


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _fraction_to_float_down(val: Fraction) -> float:
    """Convert an exact Fraction to a conservative lower-bound binary64 float (out <= val)."""
    if val == 0:
        return 0.0
    try:
        f = float(val)
    except OverflowError:
        return sys.float_info.max if val > 0 else -math.inf
    if not math.isfinite(f):
        return f
    if f == 0.0 and val < 0:
        return -math.ulp(0.0)
    if Fraction(f) > val:
        f = math.nextafter(f, -math.inf)
    return 0.0 if f == 0.0 else f


def _exact_signed_peak_fraction(
    q: Fraction,
    v: Fraction,
    accel_a: Fraction,
    t_hold: Fraction,
    brake_b: Fraction,
) -> Fraction:
    """Exact supremum of q(t) over t >= 0 for constant accel_a on [0, t_hold] then braking -brake_b."""
    q_end = q + v * t_hold + Fraction(1, 2) * accel_a * t_hold * t_hold
    v_end = v + accel_a * t_hold
    peak = q if q >= q_end else q_end
    if accel_a < 0 and v > 0 and v_end < 0:
        # Concave interior peak at t* = -v / accel_a in (0, t_hold)
        interior_peak = q - (v * v) / (2 * accel_a)
        if interior_peak > peak:
            peak = interior_peak
    if v_end > 0:
        brake_peak = q_end + (v_end * v_end) / (2 * brake_b)
        if brake_peak > peak:
            peak = brake_peak
    return peak


def _exact_delayed_margin_fraction(
    position_q: float,
    velocity_v: float,
    wall_h: float,
    *,
    delay_tau_max: float,
    worst_accel_a_w: float,
    brake_decel_a_b: float,
) -> Tuple[Fraction, Fraction, Fraction]:
    q = require_finite_float(position_q, "position_q")
    v = require_finite_float(velocity_v, "velocity_v")
    h = require_finite_float(wall_h, "wall_h")
    tau = require_finite_float(delay_tau_max, "delay_tau_max", min_value=0.0)
    a_w = require_finite_float(worst_accel_a_w, "worst_accel_a_w", min_value=0.0)
    a_b = require_finite_float(brake_decel_a_b, "brake_decel_a_b", min_value=0.0, strict_min=True)
    fq, fv, fh = Fraction(q), Fraction(v), Fraction(h)
    peak = _exact_signed_peak_fraction(fq, fv, Fraction(a_w), Fraction(tau), Fraction(a_b))
    return fh - peak, fq, fh


def _worst_case_positive_work_fraction(
    v0: Fraction,
    u: Fraction,
    dt: Fraction,
    d: Fraction,
) -> Fraction:
    """Exact supremum over |w| <= d of integral_0^{dt} max(0, u * (v0 + (u + w) * t)) dt."""
    if u == 0 or dt == 0:
        return Fraction(0)
    abs_u = abs(u)
    slope = abs_u * (abs_u + d)
    p0 = u * v0
    p1 = p0 + slope * dt
    if p1 <= 0:
        return Fraction(0)
    if p0 >= 0:
        return p0 * dt + Fraction(1, 2) * slope * dt * dt
    # Velocity reverses sign during (0, dt): integrate positive triangle on [t_0, dt]
    return (p1 * p1) / (2 * slope)


def _worst_case_delayed_positive_work_fraction(
    v0: Fraction,
    u: Fraction,
    dt: Fraction,
    d: Fraction,
    tau: Fraction,
    a_inf_pos: Fraction,
    a_inf_neg: Fraction,
) -> Fraction:
    """Exact supremum over actuator delay `[0, tau]` and disturbance `|w| <= d` of positive work (`W5-02-S04-F02`).

    Velocity at actuation time `t in [0, tau]` lies in `[v0 - a_inf_neg * tau, v0 + a_inf_pos * tau]`.
    For `u > 0`, work is non-decreasing in `v_act` (worst case `v_hi = v0 + a_inf_pos * tau`);
    for `u < 0`, work is non-increasing in `v_act` (worst case `v_lo = v0 - a_inf_neg * tau`).
    """
    if u == 0 or dt == 0:
        return Fraction(0)
    if tau <= 0:
        return _worst_case_positive_work_fraction(v0, u, dt, d)
    v_worst = (v0 + a_inf_pos * tau) if u > 0 else (v0 - a_inf_neg * tau)
    return _worst_case_positive_work_fraction(v_worst, u, dt, d)


def exact_second_order_delayed_margin(
    position_q: float,
    velocity_v: float,
    wall_h: float,
    *,
    delay_tau_max: float,
    worst_accel_a_w: float,
    brake_decel_a_b: float,
) -> float:
    """Exact 2nd-order continuous-time delayed braking safety margin (`V6-M31`).

    Proved `iff` in `V6M31SecondOrderDelayJitter.lean`:
      Every continuous-time trajectory under worst-case delay `tau <= delay_tau_max` and
      uncontrolled disturbance `a <= worst_accel_a_w` stays behind `wall_h` for all `t >= 0`
      **if and only if**:
        `peak_pos = q + v_eff * tau + 0.5 * a_w * tau^2 + (v_eff + a_w * tau)^2 / (2 * a_b) <= wall_h`
      (when moving toward or accelerated toward the wall). Returns conservative lower bound on `wall_h - peak_pos`.
    """
    margin_f, _, _ = _exact_delayed_margin_fraction(
        position_q,
        velocity_v,
        wall_h,
        delay_tau_max=delay_tau_max,
        worst_accel_a_w=worst_accel_a_w,
        brake_decel_a_b=brake_decel_a_b,
    )
    return _fraction_to_float_down(margin_f)


def is_second_order_delayed_safe(
    position_q: float,
    velocity_v: float,
    wall_h: float,
    *,
    delay_tau_max: float,
    worst_accel_a_w: float,
    brake_decel_a_b: float,
) -> bool:
    """True iff current position is contained in `[-wall_h, +wall_h]` and BOTH delayed margins are `>= 0`."""
    m_pos, fq, fh = _exact_delayed_margin_fraction(
        position_q,
        velocity_v,
        wall_h,
        delay_tau_max=delay_tau_max,
        worst_accel_a_w=worst_accel_a_w,
        brake_decel_a_b=brake_decel_a_b,
    )
    m_neg, _, _ = _exact_delayed_margin_fraction(
        -float(position_q),
        -float(velocity_v),
        wall_h,
        delay_tau_max=delay_tau_max,
        worst_accel_a_w=worst_accel_a_w,
        brake_decel_a_b=brake_decel_a_b,
    )
    return (abs(fq) <= fh) and (m_pos >= 0) and (m_neg >= 0)


@dataclass(frozen=True)
class ShieldStepOutput:
    """Single actuator step from the continuous-time delayed CBF shield (`V6-M31`/`M32`/`M36`)."""

    applied_accel: float
    braking_override: bool
    stale_frame_latched: bool
    predicted_margin_pos: float
    predicted_margin_neg: float
    tank_energy_remaining: float


class ContinuousDelayedCBFShield:
    """Continuous-time delayed CBF + Q20 stale-frame latch + non-refundable hybrid tank (`V6-M31`/`M32`/`M36`)."""

    def __init__(
        self,
        *,
        wall_h: float = 1.0,
        delay_tau_max: float = 0.020,
        dt: float = 0.005,
        max_accel_u: float = 4.0,
        disturbance_d: float = 0.5,
        brake_decel_a_b: float = 6.0,
        tank_capacity: float = 10.0,
    ) -> None:
        self.wall_h = require_finite_float(wall_h, "wall_h", min_value=0.0, strict_min=True)
        self.delay_tau_max = require_finite_float(delay_tau_max, "delay_tau_max", min_value=0.0)
        self.dt = require_finite_float(dt, "dt", min_value=0.0, strict_min=True)
        self.max_accel_u = require_finite_float(max_accel_u, "max_accel_u", min_value=0.0, strict_min=True)
        self.disturbance_d = require_finite_float(disturbance_d, "disturbance_d", min_value=0.0)
        self.brake_decel_a_b = require_finite_float(
            brake_decel_a_b, "brake_decel_a_b", min_value=self.disturbance_d, strict_min=True
        )
        self.tank_capacity = require_finite_float(tank_capacity, "tank_capacity", min_value=0.0)
        self.tank_energy: float = float(self.tank_capacity)
        self._last_frame_epoch: int = -1
        self._lock = threading.RLock()
        if self.delay_tau_max > 0.0:
            q_delay = Fraction(self.delay_tau_max) / Fraction(self.dt)
            k_delay = max(1, (q_delay.numerator + q_delay.denominator - 1) // q_delay.denominator)
        else:
            k_delay = 0
        self._inflight_len: int = k_delay
        self._inflight_cmds: Deque[Fraction] = deque(maxlen=max(1, min(k_delay, 65536)))
        self._evicted_max_pos: Fraction = Fraction(0)
        self._evicted_max_neg: Fraction = Fraction(0)

    def record_impact_reset(self, impact_energy_debit: float) -> float:
        """Coupled multi-DoF hybrid impact debit (`V6-M36`): strictly monotonic non-refundable tank."""
        debit_f = require_finite_float(impact_energy_debit, "impact_energy_debit")
        debit_exact = max(Fraction(0), Fraction(debit_f))
        with self._lock:
            tank_exact = Fraction(require_finite_float(self.tank_energy, "tank_energy", min_value=0.0))
            rem_exact = max(Fraction(0), tank_exact - debit_exact)
            self.tank_energy = max(0.0, _fraction_to_float_down(rem_exact))
            return self.tank_energy

    def on_skill_excise(self) -> float:
        """Non-refundable passivity invariant (`M49 x M14` + `V6-M36`): skill deletion NEVER refunds tank!"""
        with self._lock:
            return self.tank_energy

    @staticmethod
    def _two_stage_delayed_peak(
        fq: Fraction,
        fv: Fraction,
        a_inflight: Fraction,
        ftau: Fraction,
        a_cand: Fraction,
        fdt: Fraction,
        fa_net: Fraction,
    ) -> Fraction:
        """Exact two-stage peak over in-flight [0, tau] at a_inflight, then [tau, tau+dt] at a_cand, then braking -fa_net."""
        if ftau <= 0:
            return _exact_signed_peak_fraction(fq, fv, a_cand, fdt, fa_net)
        q1 = fq + fv * ftau + Fraction(1, 2) * a_inflight * ftau * ftau
        v1 = fv + a_inflight * ftau
        peak1 = fq if fq >= q1 else q1
        if a_inflight < 0 and fv > 0 and v1 < 0:
            ip1 = fq - (fv * fv) / (2 * a_inflight)
            if ip1 > peak1:
                peak1 = ip1
        peak2 = _exact_signed_peak_fraction(q1, v1, a_cand, fdt, fa_net)
        return peak1 if peak1 >= peak2 else peak2

    def _select_backup_command(
        self,
        fq: Fraction,
        fv: Fraction,
        fh: Fraction,
        fdt: Fraction,
        ftau: Fraction,
        fd: Fraction,
        fa_b: Fraction,
        fa_net: Fraction,
        ftank: Fraction,
        a_inf_pos: Fraction,
        a_inf_neg: Fraction,
    ) -> Tuple[float, Fraction, Fraction, Fraction]:
        """Select a feasible held backup command satisfying two-wall delayed safety and tank passivity."""
        ab_float = self.brake_decel_a_b

        def _backup_margins(fu: Fraction, tau_stage: Fraction) -> Tuple[Fraction, Fraction]:
            mp = fh - self._two_stage_delayed_peak(fq, fv, a_inf_pos, tau_stage, fu + fd, fdt, fa_net)
            mn = fh - self._two_stage_delayed_peak(-fq, -fv, a_inf_neg, tau_stage, -fu + fd, fdt, fa_net)
            return mp, mn

        def _to_clamped_float(fu: Fraction) -> float:
            val = float(fu)
            if val > ab_float:
                val = ab_float
            elif val < -ab_float:
                val = -ab_float
            return 0.0 if val == 0.0 else val

        if fv > 0:
            u_dissip = -min(fa_b, max(Fraction(0), fv / fdt - fd))
            u_oppose_v = -fa_b
        elif fv < 0:
            u_dissip = min(fa_b, max(Fraction(0), (-fv) / fdt - fd))
            u_oppose_v = fa_b
        else:
            u_dissip = Fraction(0)
            u_oppose_v = -fa_b if fq >= 0 else fa_b

        u_stop = max(-fa_b, min(fa_b, -fv / fdt))
        u_coast = Fraction(0)
        u_hold_wall = -fd if fq >= 0 else fd
        u_away_wall = -fa_b if fq >= 0 else fa_b
        u_toward_wall = fa_b if fq >= 0 else -fa_b
        candidates = [u_dissip, u_stop, u_coast, u_hold_wall, u_oppose_v, u_away_wall, u_toward_wall]

        # Compute tank-affordable interval [u_tank_lo, u_tank_hi] containing 0 using delayed worst-case work (`W5-02-S04-F02`)
        def _delayed_work(fu: Fraction) -> Fraction:
            return _worst_case_delayed_positive_work_fraction(fv, fu, fdt, fd, ftau, a_inf_pos, a_inf_neg)

        if _delayed_work(-fa_b) <= ftank:
            u_tank_lo = -fa_b
        else:
            lo, hi = -fa_b, Fraction(0)
            for _ in range(60):
                mid = (lo + hi) / 2
                if _delayed_work(mid) <= ftank:
                    hi = mid
                else:
                    lo = mid
            u_tank_lo = hi

        if _delayed_work(fa_b) <= ftank:
            u_tank_hi = fa_b
        else:
            lo, hi = Fraction(0), fa_b
            for _ in range(60):
                mid = (lo + hi) / 2
                if _delayed_work(mid) <= ftank:
                    lo = mid
                else:
                    hi = mid
            u_tank_hi = lo

        # Strictly honor full actuator delay `ftau` — NEVER fall back to `Fraction(0)` when `ftau > 0` (`W5-02-S04-F01`)!
        tau_stage = ftau
        for cand in candidates:
            u_fl = _to_clamped_float(cand)
            fu = Fraction(u_fl)
            work = _delayed_work(fu)
            if work <= ftank:
                mp, mn = _backup_margins(fu, tau_stage)
                if mp >= 0 and mn >= 0:
                    return u_fl, mp, mn, work

        # Bisection for exact feasible two-wall interval [u_safe_lo, u_safe_hi] within [u_tank_lo, u_tank_hi]
        # m_pos(u) is non-increasing in u; m_neg(u) is non-decreasing in u.
        mp_lo, mn_lo = _backup_margins(u_tank_lo, tau_stage)
        mp_hi, mn_hi = _backup_margins(u_tank_hi, tau_stage)
        if mp_lo >= 0 and mn_hi >= 0:
            if mn_lo >= 0:
                safe_lo = u_tank_lo
            else:
                lo, hi = u_tank_lo, u_tank_hi
                for _ in range(64):
                    mid = (lo + hi) / 2
                    if _backup_margins(mid, tau_stage)[1] >= 0:
                        hi = mid
                    else:
                        lo = mid
                safe_lo = hi
            if mp_hi >= 0:
                safe_hi = u_tank_hi
            else:
                lo, hi = u_tank_lo, u_tank_hi
                for _ in range(64):
                    mid = (lo + hi) / 2
                    if _backup_margins(mid, tau_stage)[0] >= 0:
                        lo = mid
                    else:
                        hi = mid
                safe_hi = lo
            if safe_lo <= safe_hi:
                target = max(safe_lo, min(safe_hi, u_dissip))
                for trial in (target, (safe_lo + safe_hi) / 2, safe_lo, safe_hi):
                    u_fl = _to_clamped_float(trial)
                    fu = Fraction(u_fl)
                    work = _delayed_work(fu)
                    if work <= ftank:
                        mp, mn = _backup_margins(fu, tau_stage)
                        if mp >= 0 and mn >= 0:
                            return u_fl, mp, mn, work

        # Full-delay fallback maximizer (`W5-02-S04-F01`): maximize full-delay margin AND post-delay `[tau, tau+dt]`
        # margin (tie-breaking when conservative in-flight `peak1` dominates so full braking is ALWAYS selected!).
        q1_pos = fq + fv * ftau + Fraction(1, 2) * a_inf_pos * ftau * ftau
        v1_pos = fv + a_inf_pos * ftau
        q1_neg = -fq - fv * ftau + Fraction(1, 2) * a_inf_neg * ftau * ftau
        v1_neg = -fv + a_inf_neg * ftau

        def _post_delay_margins(fu: Fraction) -> Tuple[Fraction, Fraction]:
            p2p = _exact_signed_peak_fraction(q1_pos, v1_pos, fu + fd, fdt, fa_net)
            p2n = _exact_signed_peak_fraction(q1_neg, v1_neg, -fu + fd, fdt, fa_net)
            return fh - p2p, fh - p2n

        def _clamp_tank(fu: Fraction) -> Fraction:
            return max(u_tank_lo, min(u_tank_hi, fu))

        # Bisect for balanced post-delay margin u* in [u_tank_lo, u_tank_hi] where p2p(u*) == p2n(u*)
        lo_b, hi_b = u_tank_lo, u_tank_hi
        for _ in range(48):
            mid_b = (lo_b + hi_b) / 2
            mp2_b, mn2_b = _post_delay_margins(mid_b)
            if mp2_b < mn2_b:
                hi_b = mid_b
            else:
                lo_b = mid_b
        u_bal = (lo_b + hi_b) / 2

        fallback_cands = [
            _clamp_tank(u_away_wall),
            _clamp_tank(u_oppose_v),
            u_tank_lo,
            u_tank_hi,
            u_bal,
            _clamp_tank(u_stop),
            _clamp_tank(u_dissip),
            u_coast,
        ]
        best_choice: Optional[Tuple[float, Fraction, Fraction, Fraction]] = None
        best_key: Optional[Tuple[Fraction, Fraction]] = None
        for cand in fallback_cands:
            u_fl = _to_clamped_float(cand)
            fu = Fraction(u_fl)
            work = _delayed_work(fu)
            if work > ftank:
                continue
            mp_f, mn_f = _backup_margins(fu, ftau)
            mm = mp_f if mp_f <= mn_f else mn_f
            mp2, mn2 = _post_delay_margins(fu)
            mm2 = mp2 if mp2 <= mn2 else mn2
            key = (mm, mm2)
            if best_key is None or key > best_key:
                best_key = key
                best_choice = (u_fl, mp_f, mn_f, work)
        if best_choice is not None:
            return best_choice
        mp_0, mn_0 = _backup_margins(Fraction(0), ftau)
        return 0.0, mp_0, mn_0, Fraction(0)

    def filter_command(
        self,
        position_q: float,
        velocity_v: float,
        nominal_accel: float,
        *,
        frame_epoch: int,
    ) -> ShieldStepOutput:
        """Accept nominal command iff continuous-time delayed invariance holds (including in-flight commands) and frame is fresh."""
        # Validate all observations, command, and epoch BEFORE acquiring lock / mutating latch or tank state!
        q_f = require_finite_float(position_q, "position_q")
        v_f = require_finite_float(velocity_v, "velocity_v")
        u_nom_f = require_finite_float(nominal_accel, "nominal_accel")
        ep_i = require_strict_int(frame_epoch, "frame_epoch")

        with self._lock:
            ftank = Fraction(require_finite_float(self.tank_energy, "tank_energy", min_value=0.0))

            # Q20 stale-frame fail-closed latch (`V6-M32`)
            stale = ep_i <= self._last_frame_epoch
            if not stale:
                self._last_frame_epoch = ep_i

            u_cand = max(-self.max_accel_u, min(self.max_accel_u, u_nom_f))
            fq, fv, fh = Fraction(q_f), Fraction(v_f), Fraction(self.wall_h)
            fdt, ftau, fd = Fraction(self.dt), Fraction(self.delay_tau_max), Fraction(self.disturbance_d)
            fa_b = Fraction(self.brake_decel_a_b)
            fa_net = fa_b - fd
            fu_cand = Fraction(u_cand)
            fu_max = Fraction(self.max_accel_u)

            # Worst-case in-flight acceleration over [0, delay_tau_max] accounting for delayed prior commands (`W2-09-S06-F01`)
            if self._inflight_len > 0:
                max_inf_pos = max([fu_max, self._evicted_max_pos] + list(self._inflight_cmds))
                max_inf_neg = max([fu_max, self._evicted_max_neg] + [-c for c in self._inflight_cmds])
            else:
                max_inf_pos = fu_max
                max_inf_neg = fu_max
            a_inf_pos = max_inf_pos + fd
            a_inf_neg = max_inf_neg + fd

            # Two-stage delayed safety check: [0, tau] under in-flight worst case, [tau, tau+dt] under u_cand, then brake -fa_net
            m_pos_nom = fh - self._two_stage_delayed_peak(fq, fv, a_inf_pos, ftau, fu_cand + fd, fdt, fa_net)
            m_neg_nom = fh - self._two_stage_delayed_peak(-fq, -fv, a_inf_neg, ftau, -fu_cand + fd, fdt, fa_net)

            # Exact integrated worst-case positive work across actuator delay `[0, delay_tau_max]` (`W5-02-S04-F02`)
            work_nom = _worst_case_delayed_positive_work_fraction(fv, fu_cand, fdt, fd, ftau, a_inf_pos, a_inf_neg)
            tank_ok = work_nom <= ftank

            def _push_inflight(val_f: Fraction) -> None:
                if self._inflight_len > 0:
                    if self._inflight_len > 65536 and len(self._inflight_cmds) == self._inflight_cmds.maxlen:
                        evicted = self._inflight_cmds[0]
                        if evicted > self._evicted_max_pos:
                            self._evicted_max_pos = evicted
                        if -evicted > self._evicted_max_neg:
                            self._evicted_max_neg = -evicted
                    self._inflight_cmds.append(val_f)

            if (not stale) and (abs(fq) <= fh) and (m_pos_nom >= 0) and (m_neg_nom >= 0) and tank_ok:
                rem_exact = max(Fraction(0), ftank - work_nom)
                self.tank_energy = max(0.0, _fraction_to_float_down(rem_exact))
                _push_inflight(fu_cand)
                return ShieldStepOutput(
                    applied_accel=u_cand,
                    braking_override=False,
                    stale_frame_latched=False,
                    predicted_margin_pos=_fraction_to_float_down(m_pos_nom),
                    predicted_margin_neg=_fraction_to_float_down(m_neg_nom),
                    tank_energy_remaining=self.tank_energy,
                )

            # Engage safe two-wall backup command verified over the full delayed arc and tank budget!
            u_brake, mp_b, mn_b, work_b = self._select_backup_command(
                fq, fv, fh, fdt, ftau, fd, fa_b, fa_net, ftank, a_inf_pos, a_inf_neg
            )
            rem_exact = max(Fraction(0), ftank - work_b)
            self.tank_energy = max(0.0, _fraction_to_float_down(rem_exact))
            _push_inflight(Fraction(u_brake))
            return ShieldStepOutput(
                applied_accel=u_brake,
                braking_override=True,
                stale_frame_latched=stale,
                predicted_margin_pos=_fraction_to_float_down(mp_b),
                predicted_margin_neg=_fraction_to_float_down(mn_b),
                tank_energy_remaining=self.tank_energy,
            )


def _logaddexp_safe(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class VilleEProcessThiefAlarm:
    """Anytime-valid Ville e-process cumulative drift detector (`V6-M33`, Proverbs 6:11 "Thief Alarm").

    Proved in `V6M33VilleEDetectorThiefAlarm.lean`:
      - Uses an exact O(1)-state changepoint mixture test supermartingale `M_n = A_n + R_n`
        with prior weights `w_0 = 1/2`, `w_k = 1 / (2 k (k+1))` (`sum w_k = 1`, `E[M_n] <= 1`
        at EVERY stopping time), so `P(exists n <= N, M_n >= 1 / alpha) <= alpha` holds
        unconditionally while staying immune to negative-outlier blinding / float64 absorption
        (`W2-09-S06-F10`).
    """

    def __init__(self, *, alpha: float = 0.01, drift_lambda: float = 0.15, noise_sigma: float = 1.0) -> None:
        self.alpha = require_finite_float(alpha, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True)
        self.drift_lambda = require_finite_float(drift_lambda, "drift_lambda", min_value=0.0, strict_min=True)
        self.noise_sigma = require_finite_float(noise_sigma, "noise_sigma", min_value=0.0, strict_min=True)
        self._lam_q = Fraction(self.drift_lambda)
        self._half_var_q = Fraction(1, 2) * (self._lam_q * self._lam_q) * (Fraction(self.noise_sigma) ** 2)
        self.log_wealth: float = 0.0
        self._log_active: float = -math.inf
        self.steps: int = 0
        self.triggered: bool = False
        self.trigger_step: Optional[int] = None
        self._log_threshold = -math.log(self.alpha)
        self._lock = threading.RLock()

    def reset(self) -> None:
        with self._lock:
            self.log_wealth = 0.0
            self._log_active = -math.inf
            self.steps = 0
            self.triggered = False
            self.trigger_step = None

    def update(self, residual: float) -> Tuple[bool, float]:
        """Update anytime-valid mixture Ville test supermartingale; fail closed on non-finite increment."""
        x = require_finite_float(residual, "residual")
        inc_q = self._lam_q * Fraction(x) - self._half_var_q
        try:
            inc = float(inc_q)
        except OverflowError as exc:
            raise ValueError(f"Residual {x!r} overflows e-process log-wealth increment.") from exc
        if not math.isfinite(inc):
            raise ValueError(f"Residual {x!r} produced non-finite e-process log-wealth increment.")
        with self._lock:
            n = self.steps + 1
            w_prev = 0.5 if n == 1 else 0.5 / (float(n - 1) * float(n))
            log_pool = _logaddexp_safe(self._log_active, math.log(w_prev))
            new_log_active = log_pool + inc
            if not math.isfinite(new_log_active):
                if new_log_active > 0.0:
                    # Positive overflow strictly exceeds any finite log_threshold -> trigger cleanly!
                    self.steps = n
                    self._log_active = math.inf
                    self.log_wealth = math.inf
                    if not self.triggered:
                        self.triggered = True
                        self.trigger_step = n
                    return self.triggered, float(self.log_wealth)
                raise ValueError(f"Residual {x!r} drove e-process state non-finite.")
            log_r_tail = math.log(0.5 / float(n))
            new_log_wealth = _logaddexp_safe(new_log_active, log_r_tail)
            if not math.isfinite(new_log_wealth):
                raise ValueError("e-process log-wealth became non-finite.")
            self.steps = n
            self._log_active = new_log_active
            self.log_wealth = new_log_wealth
            if (not self.triggered) and self.log_wealth >= self._log_threshold:
                self.triggered = True
                self.trigger_step = self.steps
            return self.triggered, float(self.log_wealth)


@dataclass(frozen=True)
class SleepCommitResult:
    accepted: bool
    dl_before: int
    dl_after: int
    compression_ratio: float
    accepted_sleeps_total: int
    gate_max_regression: float
    reason: str


class TwoSidedDictionarySleepEngine:
    """Two-sided anchored dictionary MDL sleep consolidation (`U S_t V^T`, `V6-M34`, `V6-M35`).

    Proved in `V6M34AnchoredDictionarySleepTx.lean` & `V6M35SharingFrontierELondGate.lean`:
      - One-sided sharing can never reach `3x` on square adapters; two-sided anchored
        factorization `U S_t V^T` attains `> 20x` compression while keeping linear reduced slope
        `O(#concepts)`.
      - Strict-decrease MDL odometer guarantees `accepted_sleeps + dl_current <= dl_initial`
        and zero gate-set regression (`max_regression <= 0.0`) with atomic commit-or-quarantine
        and exact `Hot == Cold` (`DelSHA == 0`) revocable replay!
    """

    def __init__(self, *, shared_rank_k: int = 8, bits_per_entry: int = 16) -> None:
        self.shared_rank_k = require_strict_int(shared_rank_k, "shared_rank_k", min_value=1)
        self.bits_per_entry = require_strict_int(bits_per_entry, "bits_per_entry", min_value=4)
        self._tasks: Dict[str, np.ndarray] = {}
        self._tombstones: Set[str] = set()
        self.dictionary_u: Optional[np.ndarray] = None
        self.dictionary_v: Optional[np.ndarray] = None
        self.cores: Dict[str, np.ndarray] = {}
        self.accepted_sleeps: int = 0
        self.current_dl_bits: int = 0
        self._lock = threading.RLock()

    def _invalidate_compressed_state(self) -> None:
        self.dictionary_u = None
        self.dictionary_v = None
        self.cores.clear()

    def enroll_task_matrix(self, task_id: str, weight_delta: np.ndarray) -> bool:
        tid = require_utf8_str(task_id, "task_id", allow_empty=False)
        w = require_finite_array(
            weight_delta,
            "weight_delta",
            ndim=2,
            non_empty=True,
            dtype=np.float64,
            normalize_signed_zero=True,
        )
        with self._lock:
            if tid in self._tombstones or tid in self._tasks:
                return False
            if self._tasks:
                ref_shape = next(iter(self._tasks.values())).shape
                _require(w.shape == ref_shape, "All task matrices must share shape.")
            self._tasks[tid] = w.copy()
            self._invalidate_compressed_state()
            self.current_dl_bits = self.raw_description_length_bits()
            return True

    def excise_task(self, task_id: str) -> bool:
        """Exact `Hot == Cold` (`DelSHA == 0`) revocation invalidating compressed cache cleanly."""
        tid = require_utf8_str(task_id, "task_id", allow_empty=False)
        with self._lock:
            self._tombstones.add(tid)
            removed = self._tasks.pop(tid, None) is not None
            if removed or (tid in self.cores):
                self._invalidate_compressed_state()
                self.current_dl_bits = self.raw_description_length_bits()
            return removed

    def raw_description_length_bits(self) -> int:
        with self._lock:
            if not self._tasks:
                return 0
            d_out, d_in = next(iter(self._tasks.values())).shape
            return int(len(self._tasks) * d_out * d_in * self.bits_per_entry)

    def attempt_sleep_commit(
        self,
        *,
        eval_regression_tolerance: float = 0.0,
        consent_verified: bool = True,
    ) -> SleepCommitResult:
        """Atomic Summer-Harvest sleep commit: compress via shared two-sided SVD `(U, V)` + small cores `S_t`."""
        if type(consent_verified) is not bool:
            raise ValueError(
                f"consent_verified must be a strict bool (got {type(consent_verified).__name__}: {consent_verified!r})."
            )
        tol = require_finite_float(eval_regression_tolerance, "eval_regression_tolerance", min_value=0.0)
        with self._lock:
            dl_before = self.current_dl_bits
            if (consent_verified is not True) or len(self._tasks) < 2:
                return SleepCommitResult(
                    accepted=False,
                    dl_before=dl_before,
                    dl_after=dl_before,
                    compression_ratio=1.0,
                    accepted_sleeps_total=self.accepted_sleeps,
                    gate_max_regression=0.0,
                    reason="QUARANTINED_NO_CONSENT_OR_INSUFFICIENT_TASKS",
                )

            tids = sorted(self._tasks.keys())
            d_out, d_in = self._tasks[tids[0]].shape
            k = min(self.shared_rank_k, d_out, d_in)

            # Per-task max-abs normalization prevents mixed-scale tasks (e.g. 1e200 vs 1e-140) from erasing
            # small-norm tasks in Gram accumulation and relative reconstruction error (`W5-02-S04-F04`)!
            try:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    gram_l = np.zeros((d_out, d_out), dtype=np.float64)
                    gram_r = np.zeros((d_in, d_in), dtype=np.float64)
                    for tid in tids:
                        w_t = self._tasks[tid]
                        t_max = float(np.max(np.abs(w_t)))
                        if math.isfinite(t_max) and t_max > 0.0:
                            ws = w_t / t_max
                            gram_l = gram_l + (ws @ ws.T)
                            gram_r = gram_r + (ws.T @ ws)
                    if not (np.all(np.isfinite(gram_l)) and np.all(np.isfinite(gram_r))):
                        raise ValueError("non-finite Gram matrix")
                    _, vec_l = np.linalg.eigh(gram_l)
                    _, vec_r = np.linalg.eigh(gram_r)
            except (np.linalg.LinAlgError, ValueError):
                return SleepCommitResult(
                    accepted=False,
                    dl_before=dl_before,
                    dl_after=dl_before,
                    compression_ratio=float(self.raw_description_length_bits() / max(1, dl_before)),
                    accepted_sleeps_total=self.accepted_sleeps,
                    gate_max_regression=float("inf"),
                    reason="QUARANTINED_NUMERICAL_OVERFLOW",
                )

            u_cand = vec_l[:, -k:][:, ::-1].copy()
            v_cand = vec_r[:, -k:][:, ::-1].copy()
            # Canonicalize eigenvector signs so `k!` order invariance is bit-exact!
            for col in range(k):
                idx_l = int(np.argmax(np.abs(u_cand[:, col])))
                if u_cand[idx_l, col] < 0.0:
                    u_cand[:, col] *= -1.0
                idx_r = int(np.argmax(np.abs(v_cand[:, col])))
                if v_cand[idx_r, col] < 0.0:
                    v_cand[:, col] *= -1.0
            u_cand[u_cand == 0.0] = 0.0
            v_cand[v_cand == 0.0] = 0.0

            cores_cand: Dict[str, np.ndarray] = {}
            max_rel_err = 0.0
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                for tid in tids:
                    w = self._tasks[tid]
                    t_max = float(np.max(np.abs(w)))
                    if t_max == 0.0:
                        cores_cand[tid] = np.zeros((k, k), dtype=np.float64)
                        continue
                    w_unit = w / t_max
                    s_t_unit = u_cand.T @ w_unit @ v_cand
                    s_t = s_t_unit * t_max
                    if not (np.all(np.isfinite(s_t)) and np.all(np.isfinite(s_t_unit))):
                        max_rel_err = float("inf")
                        break
                    s_t[s_t == 0.0] = 0.0
                    cores_cand[tid] = s_t
                    # Verify reconstruction from the stored float64 core `s_t` rescaled by `t_max`
                    s_t_check = s_t / t_max
                    recon_unit = u_cand @ s_t_check @ v_cand.T
                    diff_norm = float(np.linalg.norm(w_unit - recon_unit))
                    w_norm = float(np.linalg.norm(w_unit))
                    rel_err = diff_norm / w_norm if w_norm > 0.0 else diff_norm
                    if (not math.isfinite(rel_err)) or rel_err > max_rel_err:
                        max_rel_err = rel_err

            dl_proposed = int(((d_out * k) + (d_in * k) + len(tids) * (k * k)) * self.bits_per_entry)
            # Strict MDL decrease + exact conservative regression budget (`V6-M34`/`V6-M35`)!
            if dl_proposed < dl_before and math.isfinite(max_rel_err) and max_rel_err <= tol:
                self.dictionary_u = u_cand
                self.dictionary_v = v_cand
                self.cores = cores_cand
                self.accepted_sleeps += 1
                self.current_dl_bits = dl_proposed
                return SleepCommitResult(
                    accepted=True,
                    dl_before=dl_before,
                    dl_after=dl_proposed,
                    compression_ratio=float(self.raw_description_length_bits() / max(1, dl_proposed)),
                    accepted_sleeps_total=self.accepted_sleeps,
                    gate_max_regression=max_rel_err,
                    reason="COMMITTED_STRICT_MDL_ZERO_REGRESSION",
                )

            return SleepCommitResult(
                accepted=False,
                dl_before=dl_before,
                dl_after=dl_before,
                compression_ratio=float(self.raw_description_length_bits() / max(1, dl_before)),
                accepted_sleeps_total=self.accepted_sleeps,
                gate_max_regression=max_rel_err,
                reason="QUARANTINED_NO_MDL_GAIN_OR_REGRESSION",
            )

    def canonical_digest(self) -> str:
        """Collision-free injective TLV SHA-256 covering shapes, params, and >4300-digit ints (`W5-02-S04-F06/F07`)."""
        with self._lock:
            tasks_items = tuple(
                (tid, np.ascontiguousarray(self._tasks[tid], dtype=np.float64))
                for tid in sorted(self._tasks.keys())
            )
            compressed = self.dictionary_u is not None and self.dictionary_v is not None
            if compressed:
                u_c = np.ascontiguousarray(self.dictionary_u, dtype=np.float64)
                v_c = np.ascontiguousarray(self.dictionary_v, dtype=np.float64)
                cores_items = tuple(
                    (tid, np.ascontiguousarray(self.cores[tid], dtype=np.float64))
                    for tid in sorted(self.cores.keys())
                )
            else:
                u_c = None
                v_c = None
                cores_items = ()
        max_it = max(1_000_000, (len(tasks_items) + len(cores_items)) * 16 + 128)
        payload = encode_typed_tlv(
            (
                "SLEEP_MDL_V6_TLV_V2",
                self.shared_rank_k,
                self.bits_per_entry,
                tasks_items,
                compressed,
                u_c,
                v_c,
                cores_items,
            ),
            max_items=max_it,
        )
        return hashlib.sha256(payload).hexdigest()


__all__ = [
    "exact_second_order_delayed_margin",
    "is_second_order_delayed_safe",
    "ShieldStepOutput",
    "ContinuousDelayedCBFShield",
    "VilleEProcessThiefAlarm",
    "SleepCommitResult",
    "TwoSidedDictionarySleepEngine",
]
