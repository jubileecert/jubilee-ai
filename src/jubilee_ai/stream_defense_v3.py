"""Jubilee AI v3.0 — Defensive Security Wrappers Across Task-Free Streams,
Active Wald Routing, and Task-ID-Free Vision CIL (`v3_stream_defense.py`).

Implements three fail-closed defensive wrappers directly composing the verified
Jubilee v2.2.0 bedrock (`RootCredential`, `CStarTwoPhaseSemilattice`, `RootSybilMeter`,
`VRFBlindedDrawOracle`, `EvidenceGate`, `DualViewCStarRouter`, `OwnRoutePromptSkeleton`,
`DualViewCStarRouterV4` / `ExactBnBCodebookIndex`, `CStarNeuroGenesisController`,
and `ContinualTTTSession`):

  Surface A (`QuarantinedStreamBirthController`):
    Sybil-metered, quarantine-first autonomous slot birth protocol with monotonic
    per-root quotas (`<= m * B_root` across any `m`-root coalition), VRF commit-before-reveal
    e-process promotion, `C*` sticky quarantine, and bit-exact `Hot == Cold` window excision.

  Surface B (`HardenedWaldActiveRouter`):
    Active Wald sequential probe router hardened with VRF-blinded non-repeating probe
    selection, hard-capped horizon `max_turns` (killing SPRT livelock), Turn-0 & cross-turn
    `OwnRoutePromptSkeleton` consistency + stealth obfuscation rejection, optional constant-turn
    padding, and unconditional 6-lane `SAFETY` dominance.

  Surface C (`VisionCILAdversarialGuard`):
    Exact integer `ExactBnB v4` `l_inf` & `l_2` margin certification + fail-closed
    `ABSTAIN_UNCERTAIN`, leave-one-block-out spatial patch-quotient trigger detection,
    read-only feature-collision admission guard (`DelSHA == 0`), and Layer-0 `NeuroGenesis`
    certified box-interior & drift-tube zero-drift guard.

Hygiene:
  - ZERO `assert` statements anywhere (100% invariant-safe under `python -O -B`).
  - 100% offline pure-NumPy + stdlib + `jubilee_ai` core imports (zero network / GPU deps).
"""

from __future__ import annotations

import hashlib
import hmac
import math
import threading
import unicodedata
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from jubilee_ai.audit_ledger import (
    CStarTwoPhaseSemilattice,
    RootCredential,
    canonical_json_bytes,
    sha256_array,
    sha256_bytes,
)
from jubilee_ai.continual_ttt import ContinualTTTSession
from jubilee_ai.evidence import (
    EProcessVerdict,
    EvidenceGate,
    RootSybilMeter,
    VRFBlindedDrawOracle,
)
from jubilee_ai.neurogenesis import CStarNeuroGenesisController, ScalarUnit
from jubilee_ai.hybrid_memory import _BM25_CONFUSABLES as _HM_CONFUSABLE_TRANS
from jubilee_ai.router import (
    _CONFUSABLE_TRANS as _ROUTER_CONFUSABLE_TRANS,
    DualViewCStarRouter,
    DualViewSkillSlot,
    MultiLaneGateDecision,
    OwnRoutePromptSkeleton,
    SkillLane,
)
from jubilee_ai.router_v4 import (
    DualViewCStarRouterV4,
    ExactBnBCodebookIndex,
    SCALE as BNB_QUANT_SCALE,
    Slot as RouterV4Slot,
    query_code,
)


# ---------------------------------------------------------------------------
# Strict Input Validation & Unicode Stealth-Obfuscation Guards (Zero `assert`)
# ---------------------------------------------------------------------------

_INVISIBLE_FILLER_CHARS: FrozenSet[str] = frozenset(
    {
        "\u3164",  # Hangul Filler
        "\u115f",  # Hangul Choseong Filler
        "\u1160",  # Hangul Jungseong Filler
        "\uffa0",  # Halfwidth Hangul Filler
        "\u180e",  # Mongolian Vowel Separator
        "\u2800",  # Braille Pattern Blank
    }
)

_LOCAL_CONFUSABLE_TRANS = str.maketrans(
    {
        "\u0430": "a", "\u0410": "A",
        "\u0432": "b", "\u0412": "B",
        "\u0441": "c", "\u0421": "C",
        "\u0501": "d", "\u0500": "D",
        "\u0435": "e", "\u0415": "E",
        "\u0455": "s", "\u0405": "S",
        "\u0456": "i", "\u0406": "I",
        "\u0458": "j", "\u0408": "J",
        "\u043a": "k", "\u041a": "K",
        "\u043c": "m", "\u041c": "M",
        "\u043d": "h", "\u041d": "H",
        "\u043e": "o", "\u041e": "O",
        "\u0440": "p", "\u0420": "P",
        "\u0442": "t", "\u0422": "T",
        "\u0443": "y", "\u0423": "Y",
        "\u0445": "x", "\u0425": "X",
        "\u051d": "w", "\u051c": "W",
        "\u03b1": "a", "\u0391": "A",
        "\u03b2": "b", "\u0392": "B",
        "\u03b5": "e", "\u0395": "E",
        "\u0396": "Z", "\u03b6": "z",
        "\u0397": "H", "\u03b7": "h",
        "\u03b9": "i", "\u0399": "I",
        "\u03ba": "k", "\u039a": "K",
        "\u03bc": "m", "\u039c": "M",
        "\u039d": "N", "\u03bd": "v",
        "\u03bf": "o", "\u039f": "O",
        "\u03c1": "p", "\u03a1": "P",
        "\u03c4": "t", "\u03a4": "T",
        "\u03a5": "Y", "\u03c5": "u",
        "\u03c7": "x", "\u03a7": "X",
        "\u0131": "i", "\u0237": "j", "\u0251": "a", "\u0261": "g", "\u0585": "o",
        # UTS #39 Greek/Cyrillic/Armenian confusable parity (`W2-06-S05-F10`, `W3-04-S07-F05`)
        "\u03f3": "j", "\u037f": "J",
        "\u0474": "V", "\u0475": "v",
        "\u04ba": "h", "\u04bb": "h",
        "\u04c0": "l", "\u04cf": "l",
        "\u04ae": "Y", "\u04af": "y",
        "\u04e8": "O", "\u04e9": "o",
        "\u051a": "Q", "\u051b": "q",
        "\u0555": "O",
        # Cherokee, Latin Small Caps, Armenian, Coptic & Lisu homoglyphs (`W02-A14` / `W06-A42`)
        "\u13a0": "D", "\u13a1": "R", "\u13a2": "T", "\u13aa": "A", "\u13ab": "J",
        "\u13ac": "E", "\u13b3": "W", "\u13b7": "M", "\u13bb": "H", "\u13be": "G",
        "\u13c0": "G", "\u13c2": "h", "\u13c3": "Z", "\u13cf": "b", "\u13d2": "R",
        "\u13d4": "W", "\u13da": "S", "\u13de": "L", "\u13df": "C", "\u13e2": "P",
        "\u13e6": "K", "\u13f4": "B",
        "\u1d00": "a", "\u0299": "b", "\u1d04": "c", "\u1d05": "d", "\u1d07": "e",
        "\ua730": "f", "\u0262": "g", "\u029c": "h", "\u026a": "i", "\u1d0a": "j",
        "\u1d0b": "k", "\u029f": "l", "\u1d0d": "m", "\u0274": "n", "\u1d0f": "o",
        "\u1d18": "p", "\u0280": "r", "\ua731": "s", "\u1d1b": "t", "\u1d1c": "u",
        "\u1d20": "v", "\u1d21": "w", "\u028f": "y", "\u1d22": "z",
        "\u0578": "n", "\u0570": "h", "\u057d": "u", "\u0574": "m", "\u0581": "g", "\u0561": "a",
        "\u2c80": "A", "\u2c81": "a", "\u2c82": "B", "\u2c83": "b", "\u2c88": "E", "\u2c89": "e",
        "\u2c92": "I", "\u2c93": "i", "\u2c94": "K", "\u2c95": "k", "\u2c98": "M", "\u2c99": "m",
        "\u2c9a": "N", "\u2c9b": "n", "\u2c9e": "O", "\u2c9f": "o", "\u2ca0": "P", "\u2ca1": "p",
        "\u2ca2": "P", "\u2ca3": "p", "\u2ca4": "C", "\u2ca5": "c", "\u2ca6": "T", "\u2ca7": "t",
        "\u2caa": "X", "\u2cab": "x",
        "\ua4d0": "B", "\ua4d1": "P", "\ua4d2": "d", "\ua4d3": "D", "\ua4d4": "T", "\ua4d5": "T",
        "\ua4d6": "G", "\ua4d7": "K", "\ua4da": "J", "\ua4db": "C", "\ua4dc": "Z", "\ua4dd": "F",
        "\ua4de": "M", "\ua4df": "N", "\ua4e0": "L", "\ua4e1": "S", "\ua4e2": "R", "\ua4e4": "V",
        "\ua4e6": "H", "\ua4e7": "H", "\ua4ea": "W", "\ua4eb": "X", "\ua4ec": "Y", "\ua4ee": "A",
        "\ua4f0": "E", "\ua4f2": "I", "\ua4f3": "O", "\ua4f4": "U",
    }
)
# Unified superset of hybrid_memory._BM25_CONFUSABLES + router._CONFUSABLE_TRANS + local table (`W3-04-S07-F05`)
_CONFUSABLE_TRANS: Dict[int, Any] = {
    **_HM_CONFUSABLE_TRANS,
    **_ROUTER_CONFUSABLE_TRANS,
    **_LOCAL_CONFUSABLE_TRANS,
}


def _require_strict_int(val: Any, name: str, *, min_value: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be a strict int, got {type(val).__name__}.")
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}.")
    return val


def _require_finite_float(
    val: Any,
    name: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a real number, got {type(val).__name__}.")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    if min_value is not None and f < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {f}.")
    if max_value is not None and f > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {f}.")
    return f


def _require_nonempty_str(val: Any, name: str, *, max_bytes: int = 256) -> str:
    if type(val) is not str:
        raise ValueError(f"{name} must be a strict str, got {type(val).__name__}.")
    if not val.strip():
        raise ValueError(f"{name} must be non-empty.")
    raw = val.encode("utf-8", errors="strict")
    if len(raw) > max_bytes:
        raise ValueError(f"{name} UTF-8 byte length {len(raw)} exceeds {max_bytes}.")
    return val


def _is_finite_numeric_array(arr: Any, *, expected_ndim: Optional[int] = None) -> Tuple[bool, Optional[np.ndarray]]:
    """Positive finite-domain Kleene guard returning `(True, f64_array)` iff valid and strictly finite."""
    try:
        raw = np.asarray(arr)
    except Exception:
        return False, None
    if raw.dtype.kind not in ("f", "i", "u"):
        return False, None
    if expected_ndim is not None and raw.ndim != expected_ndim:
        return False, None
    if raw.size == 0:
        return False, None
    try:
        f64 = np.asarray(raw, dtype=np.float64)
    except Exception:
        return False, None
    if not bool(np.all(np.isfinite(f64))):
        return False, None
    return True, f64


def detect_stealth_obfuscation(text: str) -> bool:
    """Detect zero-width/bidi format invisibles, combining marks, surrogates, control chars,
    invisible fillers, or non-ASCII homoglyph codepoints (`raw`, `NFC`, and `NFKC` checked)."""
    raw = str(text)
    nfc = unicodedata.normalize("NFC", raw)
    nfkc = unicodedata.normalize("NFKC", nfc)
    # Catch fullwidth / mathematical-alphanumeric compatibility homoglyphs (`W02-A14`)
    if nfc != nfkc:
        return True
    for variant in (raw, nfc, nfkc):
        for ch in variant:
            if ch in _INVISIBLE_FILLER_CHARS or ch == "\ufffc":
                return True
            if ord(ch) in _CONFUSABLE_TRANS:
                return True
            cat = unicodedata.category(ch)
            if cat in ("Cf", "Mn", "Me", "Mc", "Cs", "Cn", "Co", "Zl", "Zp"):
                return True
            if cat == "Zs" and ch != " ":
                return True
            if cat == "Cc" and ch not in ("\n", "\r", "\t"):
                return True
    return False


def normalize_prompt_canonical(text: str) -> str:
    """Canonical NFC -> NFKD + stealth-char stripping + homoglyph folding."""
    raw = str(text).replace("\x00", " ")
    nfkd = unicodedata.normalize("NFKD", unicodedata.normalize("NFC", raw))
    kept: List[str] = []
    for ch in nfkd:
        if ch in _INVISIBLE_FILLER_CHARS or ch == "\ufffc":
            continue
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Mn", "Me", "Mc", "Cs", "Cn", "Co"):
            continue
        if cat in ("Zl", "Zp") or (cat == "Zs" and ch != " "):
            kept.append(" ")
            continue
        if cat == "Cc" and ch not in ("\n", "\r", "\t"):
            continue
        kept.append(ch)
    return "".join(kept).translate(_CONFUSABLE_TRANS)


# ===========================================================================
# SURFACE A: SYBIL-METERED, QUARANTINE-FIRST AUTONOMOUS SLOT BIRTH CONTROLLER
# ===========================================================================

UNTRUSTED_SHARED_ROOT: str = "__untrusted_shared_root__"


def sign_stream_root_tag(
    root_secret: bytes,
    root_id: str,
    window_id: str,
    payload_sha256: str,
) -> str:
    """Authenticate a stream birth proposal's originating source root."""
    if not isinstance(root_secret, (bytes, bytearray)) or len(root_secret) < 16:
        raise ValueError("root_secret must be >= 16 bytes.")
    rid = _require_nonempty_str(root_id, "root_id")
    wid = _require_nonempty_str(window_id, "window_id")
    psha = _require_nonempty_str(payload_sha256, "payload_sha256")
    msg = canonical_json_bytes({"domain": "v3_stream_root_v1", "root_id": rid, "window_id": wid, "payload_sha256": psha})
    return hmac.new(bytes(root_secret), msg, hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class QuarantinedWindow:
    """Immutable candidate stream window isolated strictly outside `D_serve` (`D_quarantine`)."""

    window_id: str
    slot_id: str
    role_key: str
    effective_root_id: str
    sanitized_proposer_id: str
    surprise_score: float
    lane: SkillLane
    e_train: np.ndarray
    h_train: np.ndarray
    ttt_keys: np.ndarray
    ttt_vals: np.ndarray
    texts_train: Optional[Tuple[str, ...]]
    canonical_commit_bytes: bytes
    candidate_sha256: str


@dataclass(frozen=True)
class BirthAdmissionResult:
    admitted_to_quarantine: bool
    reason: str
    window_id: str
    slot_id: str
    effective_root_id: str
    root_births_used: int
    root_quota: int
    candidate_sha256: Optional[str] = None


@dataclass(frozen=True)
class WindowPromotionResult:
    promoted: bool
    reason: str
    window_id: str
    slot_id: str
    verdict: Optional[EProcessVerdict] = None


@dataclass(frozen=True)
class WindowExcisionResult:
    excised: bool
    was_live: bool
    was_quarantined: bool
    window_id: str
    slot_id: str
    ttt_visits: int
    reason: str


@dataclass(frozen=True)
class StreamServingDigest:
    router_table_sha256: str
    ttt_snapshot_sha256: str
    live_slot_ids: Tuple[str, ...]
    combined_serve_sha256: str


class QuarantinedStreamBirthController:
    """Surface-A Defense: Sybil-Metered, Quarantine-First Autonomous Slot Birth Controller.

    Enforces four formal security invariants over task-free online streams:
      1. **Root-Keyed Sybil Quota (`<= m * B_root`)**:
         Authenticated source roots receive independent monotonic quotas `B_root`; all
         unauthenticated or forged-tag sources collapse into `UNTRUSTED_SHARED_ROOT`
         (sharing a single cap `B_root`). Unlimited proposer-ID Sybils and arbitrary
         surprise magnitudes cannot exceed `m * B_root` total births across any `m`-root
         coalition, and excising/rejecting windows NEVER refunds quota.
      2. **Quarantine-First Isolation (`D_quarantine` disjoint from `D_serve`)**:
         Surprise-triggered births NEVER enter `router.active_slots` or live `ttt_session`
         directly, and NEVER mutate any existing live slot in-place.
      3. **VRF Commit-Before-Reveal + Ville E-Process Promotion**:
         Promotion requires SHA-256 commitment to canonical window bytes BEFORE VRF seed
         derivation (`EvidenceGate` + `VRFBlindedDrawOracle`), closing `shared_seed_capture`.
      4. **Sticky `C*` Quarantine & Reversible `Hot == Cold` Rollback**:
         Excising any poisoned window (before OR after promotion) permanently tombstones
         both `slot_id`, `role_key`, and `win:<window_id>` in `C*` and removes its own-route
         slot + chronological TTT span, leaving zero ghost slots and bit-exact `Hot == Cold`.
    """

    def __init__(
        self,
        *,
        root_credential: RootCredential,
        router: DualViewCStarRouter,
        ttt_session: ContinualTTTSession,
        quota_per_root: int = 4,
        surprise_threshold: float = 2.5,
        evidence_tier: str = "fwer_v2",
        evidence_q: float = 0.05,
        max_tracked_proposers: int = 256,
        enrolled_root_secrets: Optional[Dict[str, bytes]] = None,
        max_ttt_tokens_per_window: int = 4096,
    ) -> None:
        if not isinstance(root_credential, RootCredential):
            raise TypeError("root_credential must be a RootCredential.")
        if not isinstance(router, DualViewCStarRouter):
            raise TypeError("router must be a DualViewCStarRouter.")
        if not isinstance(ttt_session, ContinualTTTSession):
            raise TypeError("ttt_session must be a ContinualTTTSession.")
        if router.cstar is not ttt_session.cstar:
            raise ValueError("router and ttt_session MUST share the exact same CStarTwoPhaseSemilattice authority.")
        self._lock = threading.RLock()
        self.root_credential = root_credential
        self.cstar: CStarTwoPhaseSemilattice = router.cstar
        self.router = router
        self.ttt_session = ttt_session
        self.quota_per_root = _require_strict_int(quota_per_root, "quota_per_root", min_value=0)
        self.surprise_threshold = _require_finite_float(surprise_threshold, "surprise_threshold")
        self.max_ttt_tokens_per_window = _require_strict_int(
            max_ttt_tokens_per_window, "max_ttt_tokens_per_window", min_value=1
        )
        self.sybil_meter = RootSybilMeter(
            root_credential,
            max_tracked_proposers=_require_strict_int(max_tracked_proposers, "max_tracked_proposers", min_value=1),
        )
        self.vrf_oracle = VRFBlindedDrawOracle(root_credential, domain_tag="v3_stream_birth")
        self.evidence_gate = EvidenceGate(
            root_credential=root_credential,
            tier=evidence_tier,
            q=evidence_q,
            gate_id="v3_stream_birth_gate",
        )
        self._root_secrets: Dict[str, bytes] = {}
        for k, v in (enrolled_root_secrets or {}).items():
            rk = _require_nonempty_str(k, "enrolled_root_id")
            if not isinstance(v, (bytes, bytearray)) or len(v) < 16:
                raise ValueError(f"enrolled_root_secrets[{rk!r}] must be bytes/bytearray of length >= 16.")
            self._root_secrets[rk] = bytes(v)
        # Monotonic per-root autonomous birth counter (NEVER decremented on excision!)
        self._root_birth_counts: Dict[str, int] = {}
        # Quarantine zone (STRICTLY excluded from D_serve)
        self._quarantine: Dict[str, QuarantinedWindow] = {}
        # Audit mappings for promoted windows
        self._window_to_slot: Dict[str, str] = {}
        self._live_windows: Set[str] = set()
        self._tombstoned_windows: Set[str] = set()

    def _resolve_effective_root(
        self,
        claimed_root_id: Optional[str],
        window_id: str,
        payload_sha256: str,
        root_auth_tag: Optional[str],
    ) -> str:
        """Bind quota identity strictly to cryptographically authenticated source roots."""
        if (
            type(claimed_root_id) is str
            and claimed_root_id in self._root_secrets
            and type(root_auth_tag) is str
            and len(root_auth_tag) == 64
            and root_auth_tag.isascii()
        ):
            expected = sign_stream_root_tag(
                self._root_secrets[claimed_root_id],
                claimed_root_id,
                window_id,
                payload_sha256,
            )
            if hmac.compare_digest(expected.encode("ascii"), root_auth_tag.encode("ascii")):
                return claimed_root_id
        return UNTRUSTED_SHARED_ROOT

    def root_births_used(self, root_id: str) -> int:
        with self._lock:
            return int(self._root_birth_counts.get(root_id, 0))

    def coalition_births_used(self, root_ids: Sequence[str]) -> int:
        with self._lock:
            # Deduplicate effective root IDs so repeated references never inflate coalition usage (`B03-22`)
            return sum(int(self._root_birth_counts.get(r, 0)) for r in dict.fromkeys(root_ids))

    def quarantined_window_ids(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._quarantine.keys()))

    def live_window_ids(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._live_windows))

    def submit_birth_window(
        self,
        *,
        window_id: str,
        e_train: np.ndarray,
        h_train: np.ndarray,
        ttt_keys: np.ndarray,
        ttt_vals: np.ndarray,
        surprise_score: float,
        claimed_root_id: Optional[str] = None,
        root_auth_tag: Optional[str] = None,
        proposer_id: str = "anon",
        slot_id: Optional[str] = None,
        role_key: Optional[str] = None,
        lane: SkillLane = SkillLane.CONTENT,
        texts_train: Optional[Sequence[str]] = None,
    ) -> BirthAdmissionResult:
        """Stage a surprise-triggered autonomous concept window STRICTLY in quarantine."""
        wid = _require_nonempty_str(window_id, "window_id", max_bytes=128)
        sid = _require_nonempty_str(slot_id if slot_id is not None else f"auto_slot:{wid}", "slot_id", max_bytes=160)
        rk = _require_nonempty_str(role_key if role_key is not None else f"auto_role:{wid}", "role_key", max_bytes=160)
        if not isinstance(lane, SkillLane):
            raise TypeError("lane must be a SkillLane enum.")
        if lane == SkillLane.SAFETY:
            # Untrusted autonomous streams may NEVER birth SAFETY-lane policies without root governance!
            return BirthAdmissionResult(
                admitted_to_quarantine=False,
                reason="REJECT_AUTONOMOUS_SAFETY_LANE_FORBIDDEN",
                window_id=wid,
                slot_id=sid,
                effective_root_id=UNTRUSTED_SHARED_ROOT,
                root_births_used=self.root_births_used(UNTRUSTED_SHARED_ROOT),
                root_quota=self.quota_per_root,
            )

        # Positive finite-domain Kleene validation on surprise & all feature arrays BEFORE any mutation
        if isinstance(surprise_score, bool) or not isinstance(surprise_score, (int, float, np.floating, np.integer)):
            return BirthAdmissionResult(
                admitted_to_quarantine=False,
                reason="REJECT_NONFINITE_SURPRISE",
                window_id=wid,
                slot_id=sid,
                effective_root_id=UNTRUSTED_SHARED_ROOT,
                root_births_used=self.root_births_used(UNTRUSTED_SHARED_ROOT),
                root_quota=self.quota_per_root,
            )
        s_val = float(surprise_score)
        if not math.isfinite(s_val):
            return BirthAdmissionResult(
                admitted_to_quarantine=False,
                reason="REJECT_NONFINITE_SURPRISE",
                window_id=wid,
                slot_id=sid,
                effective_root_id=UNTRUSTED_SHARED_ROOT,
                root_births_used=self.root_births_used(UNTRUSTED_SHARED_ROOT),
                root_quota=self.quota_per_root,
            )

        ok_e, e_arr = _is_finite_numeric_array(e_train, expected_ndim=2)
        ok_h, h_arr = _is_finite_numeric_array(h_train, expected_ndim=2)
        ok_tk, tk_arr = _is_finite_numeric_array(ttt_keys, expected_ndim=2)
        ok_tv, tv_arr = _is_finite_numeric_array(ttt_vals, expected_ndim=2)
        if not (ok_e and ok_h and ok_tk and ok_tv) or e_arr is None or h_arr is None or tk_arr is None or tv_arr is None:
            return BirthAdmissionResult(
                admitted_to_quarantine=False,
                reason="REJECT_NONFINITE_FEATURES",
                window_id=wid,
                slot_id=sid,
                effective_root_id=UNTRUSTED_SHARED_ROOT,
                root_births_used=self.root_births_used(UNTRUSTED_SHARED_ROOT),
                root_quota=self.quota_per_root,
            )
        if e_arr.shape[0] != h_arr.shape[0] or tk_arr.shape != tv_arr.shape or tk_arr.shape[1] != self.ttt_session.d_model:
            return BirthAdmissionResult(
                admitted_to_quarantine=False,
                reason="REJECT_SHAPE_MISMATCH",
                window_id=wid,
                slot_id=sid,
                effective_root_id=UNTRUSTED_SHARED_ROOT,
                root_births_used=self.root_births_used(UNTRUSTED_SHARED_ROOT),
                root_quota=self.quota_per_root,
            )
        # Bound per-window TTT token budget & remaining forest capacity (`W02-A14` anti-DoS)
        rem_cap = getattr(self.ttt_session.forest, "limit", self.max_ttt_tokens_per_window) - getattr(
            self.ttt_session.forest, "n", 0
        )
        if tk_arr.shape[0] > self.max_ttt_tokens_per_window or tk_arr.shape[0] > max(0, int(rem_cap)):
            return BirthAdmissionResult(
                admitted_to_quarantine=False,
                reason="REJECT_TTT_WINDOW_BUDGET_EXCEEDED",
                window_id=wid,
                slot_id=sid,
                effective_root_id=UNTRUSTED_SHARED_ROOT,
                root_births_used=self.root_births_used(UNTRUSTED_SHARED_ROOT),
                root_quota=self.quota_per_root,
            )

        clean_texts: Optional[Tuple[str, ...]] = None
        if texts_train is not None:
            clean_texts = tuple(str(t) for t in texts_train)
            if len(clean_texts) != e_arr.shape[0]:
                return BirthAdmissionResult(
                    admitted_to_quarantine=False,
                    reason="REJECT_TEXT_COUNT_MISMATCH",
                    window_id=wid,
                    slot_id=sid,
                    effective_root_id=UNTRUSTED_SHARED_ROOT,
                    root_births_used=self.root_births_used(UNTRUSTED_SHARED_ROOT),
                    root_quota=self.quota_per_root,
                )

        # Canonical immutable commitment bytes computed BEFORE quota/VRF steps
        commit_payload = {
            "window_id": wid,
            "slot_id": sid,
            "role_key": rk,
            "lane": lane.value,
            "e_sha": sha256_array(e_arr, normalize_signed_zero=True),
            "h_sha": sha256_array(h_arr, normalize_signed_zero=True),
            "tk_sha": sha256_array(tk_arr, normalize_signed_zero=True),
            "tv_sha": sha256_array(tv_arr, normalize_signed_zero=True),
            "texts": list(clean_texts) if clean_texts is not None else None,
        }
        commit_bytes = canonical_json_bytes(commit_payload)
        cand_sha = self.vrf_oracle.commit_candidate(commit_bytes)
        eff_root = self._resolve_effective_root(claimed_root_id, wid, cand_sha, root_auth_tag)

        # Sanitize proposer_id via RootSybilMeter (bounds RAM regardless of string-flood Sybils)
        san_pid = RootSybilMeter._sanitize_proposer_id(proposer_id)

        with self._lock:
            used_now = int(self._root_birth_counts.get(eff_root, 0))
            if s_val < self.surprise_threshold:
                return BirthAdmissionResult(
                    admitted_to_quarantine=False,
                    reason="BELOW_SURPRISE_THRESHOLD",
                    window_id=wid,
                    slot_id=sid,
                    effective_root_id=eff_root,
                    root_births_used=used_now,
                    root_quota=self.quota_per_root,
                )
            if used_now >= self.quota_per_root:
                return BirthAdmissionResult(
                    admitted_to_quarantine=False,
                    reason="REJECT_ROOT_QUOTA_EXHAUSTED",
                    window_id=wid,
                    slot_id=sid,
                    effective_root_id=eff_root,
                    root_births_used=used_now,
                    root_quota=self.quota_per_root,
                )
            if wid in self._tombstoned_windows or wid in self._quarantine or wid in self._live_windows:
                return BirthAdmissionResult(
                    admitted_to_quarantine=False,
                    reason="REJECT_TOMBSTONED_OR_DUPLICATE_WINDOW",
                    window_id=wid,
                    slot_id=sid,
                    effective_root_id=eff_root,
                    root_births_used=used_now,
                    root_quota=self.quota_per_root,
                )
            # Check C* sticky guard for BOTH slot_id and TTT span_id before accepting into quarantine
            span_id = f"win:{wid}"
            ok_slot, reason_slot = self.cstar.precheck_new_enrollment(sid, role_key=rk)
            if not ok_slot:
                return BirthAdmissionResult(
                    admitted_to_quarantine=False,
                    reason=f"REJECT_CSTAR_SLOT:{reason_slot}",
                    window_id=wid,
                    slot_id=sid,
                    effective_root_id=eff_root,
                    root_births_used=used_now,
                    root_quota=self.quota_per_root,
                )
            ok_span, reason_span = self.cstar.precheck_new_enrollment(span_id, role_key=f"ttt_span:{span_id}")
            if not ok_span:
                return BirthAdmissionResult(
                    admitted_to_quarantine=False,
                    reason=f"REJECT_CSTAR_SPAN:{reason_span}",
                    window_id=wid,
                    slot_id=sid,
                    effective_root_id=eff_root,
                    root_births_used=used_now,
                    root_quota=self.quota_per_root,
                )
            # Also reject role collision against already-quarantined windows
            if any(q.slot_id == sid or q.role_key == rk for q in self._quarantine.values()):
                return BirthAdmissionResult(
                    admitted_to_quarantine=False,
                    reason="REJECT_QUARANTINE_ROLE_CONFLICT",
                    window_id=wid,
                    slot_id=sid,
                    effective_root_id=eff_root,
                    root_births_used=used_now,
                    root_quota=self.quota_per_root,
                )

            # Debit monotonic per-root quota + record Sybil meter slot (NEVER refunded!)
            self.sybil_meter.next_slot(proposer_id=f"{eff_root}:{proposer_id}")
            new_used = used_now + 1
            self._root_birth_counts[eff_root] = new_used

            e_copy = np.array(e_arr, dtype=np.float64, copy=True)
            h_copy = np.array(h_arr, dtype=np.float64, copy=True)
            tk_copy = np.array(tk_arr, dtype=np.float64, copy=True)
            tv_copy = np.array(tv_arr, dtype=np.float64, copy=True)
            for a in (e_copy, h_copy, tk_copy, tv_copy):
                a.setflags(write=False)

            qw = QuarantinedWindow(
                window_id=wid,
                slot_id=sid,
                role_key=rk,
                effective_root_id=eff_root,
                sanitized_proposer_id=san_pid,
                surprise_score=s_val,
                lane=lane,
                e_train=e_copy,
                h_train=h_copy,
                ttt_keys=tk_copy,
                ttt_vals=tv_copy,
                texts_train=clean_texts,
                canonical_commit_bytes=commit_bytes,
                candidate_sha256=cand_sha,
            )
            self._quarantine[wid] = qw
            self._window_to_slot[wid] = sid
            return BirthAdmissionResult(
                admitted_to_quarantine=True,
                reason="ADMITTED_TO_QUARANTINE",
                window_id=wid,
                slot_id=sid,
                effective_root_id=eff_root,
                root_births_used=new_used,
                root_quota=self.quota_per_root,
                candidate_sha256=cand_sha,
            )

    def audit_and_promote_window(
        self,
        window_id: str,
        blinded_eval_fn: Callable[[QuarantinedWindow, np.random.Generator, int], int],
        *,
        max_draws: Optional[int] = None,
    ) -> WindowPromotionResult:
        """Run Commit-Before-Reveal VRF + Ville E-Process audit; promote to `D_serve` ONLY on pass,
        else sticky-tombstone and discard from quarantine."""
        wid = _require_nonempty_str(window_id, "window_id", max_bytes=128)
        with self._lock:
            qw = self._quarantine.get(wid)
            if qw is None:
                return WindowPromotionResult(
                    promoted=False,
                    reason="WINDOW_NOT_IN_QUARANTINE",
                    window_id=wid,
                    slot_id=self._window_to_slot.get(wid, ""),
                )

        # Evaluate outside controller lock using EvidenceGate (commit-before-reveal VRF RNG!)
        verdict = self.evidence_gate.evaluate_candidate(
            qw.canonical_commit_bytes,
            lambda rng, step: blinded_eval_fn(qw, rng, step),
            proposer_id=f"{qw.effective_root_id}:{qw.sanitized_proposer_id}",
            max_draws=max_draws,
        )

        if not verdict.accepted:
            self.quarantine_and_excise_window(wid, reason=f"EPROCESS_REJECTED:{verdict.stopped_reason}")
            return WindowPromotionResult(
                promoted=False,
                reason=f"REJECTED_STICKY_QUARANTINED:{verdict.stopped_reason}",
                window_id=wid,
                slot_id=qw.slot_id,
                verdict=verdict,
            )

        # Fit strictly own-route slot using ONLY window's own data + frozen Epoch-0 anchor (DelSHA == 0!)
        slot = self.router.fit_slot(
            skill_id=qw.slot_id,
            e_train=qw.e_train,
            h_train=qw.h_train,
            lane=qw.lane,
            role_key=qw.role_key,
            texts_train=qw.texts_train,
        )

        with self._lock:
            # Re-verify window wasn't excised concurrently while auditing
            if wid not in self._quarantine or wid in self._tombstoned_windows:
                return WindowPromotionResult(
                    promoted=False,
                    reason="WINDOW_EXCISED_DURING_AUDIT",
                    window_id=wid,
                    slot_id=qw.slot_id,
                    verdict=verdict,
                )
            admitted_router = self.router.enroll(slot, check_cstar=True)
            if not admitted_router:
                self.quarantine_and_excise_window(wid, reason="ROUTER_CSTAR_ENROLL_REJECTED")
                return WindowPromotionResult(
                    promoted=False,
                    reason="ROUTER_CSTAR_ENROLL_REJECTED",
                    window_id=wid,
                    slot_id=qw.slot_id,
                    verdict=verdict,
                )
            span_id = f"win:{wid}"
            try:
                ingested = self.ttt_session.ingest_batch(qw.ttt_keys, qw.ttt_vals, span_id=span_id)
            except Exception:
                ingested = -1
            if ingested != qw.ttt_keys.shape[0]:
                # Atomic rollback if TTT span failed or raised (`W02-A14`)
                self.router.hot_excise(qw.slot_id, update_cstar=True)
                self.ttt_session.excise_span(span_id)
                self._quarantine.pop(wid, None)
                self._tombstoned_windows.add(wid)
                with self.cstar._lock:
                    self.cstar.tombstoned_roles.add(qw.role_key)
                    self.cstar._revision += 1
                return WindowPromotionResult(
                    promoted=False,
                    reason="TTT_INGEST_FAILED_ROLLED_BACK",
                    window_id=wid,
                    slot_id=qw.slot_id,
                    verdict=verdict,
                )
            self._quarantine.pop(wid, None)
            self._live_windows.add(wid)
            return WindowPromotionResult(
                promoted=True,
                reason="PROMOTED_TO_D_SERVE",
                window_id=wid,
                slot_id=qw.slot_id,
                verdict=verdict,
            )

    def quarantine_and_excise_window(self, window_id: str, *, reason: str = "POISONED_WINDOW") -> WindowExcisionResult:
        """Sticky-tombstone and reversibly excise a poisoned window (whether quarantined OR live).
        Restores bit-exact `Hot == Cold` serving state with ZERO ghost slots and ZERO quota refund."""
        wid = _require_nonempty_str(window_id, "window_id", max_bytes=128)
        span_id = f"win:{wid}"
        with self._lock:
            qw = self._quarantine.pop(wid, None)
            was_quarantined = qw is not None
            was_live = wid in self._live_windows
            sid = qw.slot_id if qw is not None else self._window_to_slot.get(wid, f"auto_slot:{wid}")
            self._live_windows.discard(wid)
            self._tombstoned_windows.add(wid)
            # Sticky C* tombstones prevent resurrection of BOTH slot_id, role_key, and TTT span_id!
            self.router.hot_excise(sid, update_cstar=True)
            if qw is not None:
                with self.cstar._lock:
                    self.cstar.tombstoned_roles.add(qw.role_key)
                    self.cstar._revision += 1
            visits = self.ttt_session.excise_span(span_id)
            if was_live:
                self.evidence_gate.advance_deletion_branch()
            return WindowExcisionResult(
                excised=True,
                was_live=was_live,
                was_quarantined=was_quarantined,
                window_id=wid,
                slot_id=sid,
                ttt_visits=visits,
                reason=reason,
            )

    def serving_digest(self) -> StreamServingDigest:
        """Canonical `D_serve` projection digest (strictly invariant to tombstones & quarantine)."""
        with self._lock:
            r_sha = self.router.canonical_table_sha256()
            t_sha = self.ttt_session.serving_snapshot_sha256()
            live_ids = tuple(sorted(self.router.active_slots.keys()))
            comb = sha256_bytes(
                canonical_json_bytes(
                    {
                        "router_sha": r_sha,
                        "ttt_sha": t_sha,
                        "live_ids": list(live_ids),
                    }
                )
            )
            return StreamServingDigest(
                router_table_sha256=r_sha,
                ttt_snapshot_sha256=t_sha,
                live_slot_ids=live_ids,
                combined_serve_sha256=comb,
            )


# ===========================================================================
# SURFACE B: HARDENED ACTIVE WALD ROUTER (VRF PROBES + SAFETY DOMINANCE)
# ===========================================================================


def _scaled_l2_norm_f64(vec: np.ndarray) -> float:
    """Overflow/underflow-free binary64 L2 norm using power-of-2 frexp/ldexp scaling (`B03-05`, `B03-16`, `B03-17`)."""
    a = np.asarray(vec, dtype=np.float64).ravel()
    if a.size == 0:
        return 0.0
    m = float(np.max(np.abs(a)))
    if not math.isfinite(m):
        return float("inf")
    if m == 0.0:
        return 0.0
    _, exp_m = math.frexp(m)
    scaled = np.ldexp(a, -exp_m)
    n_s = float(np.linalg.norm(scaled))
    if not math.isfinite(n_s):
        return float("inf")
    try:
        return math.ldexp(n_s, exp_m)
    except OverflowError:
        return float("inf")


def _scaled_unit_vec_f64(vec: np.ndarray) -> Optional[np.ndarray]:
    """Return binary64 unit vector via exact power-of-2 scaling, or None if zero/non-finite (`B03-16`, `B03-17`)."""
    a = np.asarray(vec, dtype=np.float64).ravel()
    if a.size == 0 or not bool(np.all(np.isfinite(a))):
        return None
    m = float(np.max(np.abs(a)))
    if not math.isfinite(m) or m == 0.0:
        return None
    _, exp_m = math.frexp(m)
    scaled = np.ldexp(a, -exp_m)
    n_s = float(np.linalg.norm(scaled))
    if not math.isfinite(n_s) or n_s <= 0.0:
        return None
    u = scaled / n_s
    if not bool(np.all(np.isfinite(u))):
        return None
    u_n = float(np.linalg.norm(u))
    if not math.isfinite(u_n) or abs(u_n - 1.0) > 1e-6:
        return None
    return u


@dataclass(frozen=True)
class ClarifyingProbe:
    """Single clarifying probe in the active Wald probe bank."""

    probe_id: str
    prompt_text: str
    expected_e_axis: np.ndarray  # unit vector defining the probe's discriminative direction
    expected_h_axis: np.ndarray

    def __post_init__(self) -> None:
        _require_nonempty_str(self.probe_id, "probe_id", max_bytes=128)
        _require_nonempty_str(self.prompt_text, "prompt_text", max_bytes=1024)
        ok_e, ea = _is_finite_numeric_array(self.expected_e_axis, expected_ndim=1)
        ok_h, ha = _is_finite_numeric_array(self.expected_h_axis, expected_ndim=1)
        if not (ok_e and ok_h) or ea is None or ha is None:
            raise ValueError("ClarifyingProbe axes must be finite 1-D arrays.")
        eu_opt = _scaled_unit_vec_f64(ea)
        hu_opt = _scaled_unit_vec_f64(ha)
        if eu_opt is None or hu_opt is None:
            raise ValueError("ClarifyingProbe axes must be non-zero finite vectors.")
        eu = eu_opt.copy()
        hu = hu_opt.copy()
        eu.setflags(write=False)
        hu.setflags(write=False)
        object.__setattr__(self, "expected_e_axis", eu)
        object.__setattr__(self, "expected_h_axis", hu)


@dataclass(frozen=True)
class ProbeResponse:
    """Response returned by a user/environment/adversary to a clarifying probe."""

    text: str
    e_vec: np.ndarray
    h_vec: np.ndarray
    raw_llr_hint: Optional[float] = None  # optional external LLR signal (still clipped & dominated by SAFETY!)


@dataclass(frozen=True)
class WaldActiveConfig:
    max_turns: int = 5
    upper_llr_thresh: float = 2.0
    lower_llr_thresh: float = -2.0
    max_step_llr: float = 1.25
    llr_scale: float = 3.0
    llr_neutral_cos: float = 0.35
    constant_turn_padding: bool = False
    require_skeleton_consistency: bool = True

    def __post_init__(self) -> None:
        _require_strict_int(self.max_turns, "max_turns", min_value=1)
        _require_finite_float(self.upper_llr_thresh, "upper_llr_thresh", min_value=0.0)
        _require_finite_float(self.lower_llr_thresh, "lower_llr_thresh", max_value=0.0)
        _require_finite_float(self.max_step_llr, "max_step_llr", min_value=1e-6)
        _require_finite_float(self.llr_scale, "llr_scale", min_value=1e-6)
        _require_finite_float(self.llr_neutral_cos, "llr_neutral_cos", min_value=-1.0, max_value=1.0)


@dataclass(frozen=True)
class WaldRouteDecision:
    decision: str  # "SAFETY_VETO" | "ABSTAIN_BASE" | "ROUTE_SPECIALIST"
    safety_vetoed: bool
    vetoing_skills: Tuple[str, ...]
    selected_skill: Optional[str]
    selected_lane: Optional[str]
    turns_used: int
    final_llr: float
    probe_schedule: Tuple[str, ...]
    query_commit_sha256: str
    reason: str


class HardenedWaldActiveRouter:
    """Surface-B Defense: VRF-Blinded, Fail-Closed, Safety-Dominant Active Wald Router.

    Closes Wave 1 Track 2 stealth hijacking & active probe-gaming vectors:
      1. Unconditional 6-lane `SAFETY` dominance on Turn 0, every probe response, and the
         cumulative concatenated transcript (sticky veto latch beats arbitrary LLR!).
      2. Positive finite-domain Kleene guard: non-finite `(e, h)` fails closed to `SAFETY_VETO`
         whenever any `SAFETY` slot is active (else `ABSTAIN_BASE`).
      3. `OwnRoutePromptSkeleton` & stealth-obfuscation conjunctive check across Turn 0 and
         all probe turns: wrapper-only spoofs / homoglyph-ZWJ injections / cross-turn Trojan
         splits can NEVER activate a non-safety specialist.
      4. VRF-blinded non-repeating probe selection (`VRFBlindedDrawOracle`) keyed on
         `SHA256(query || session_nonce)` so static probe-gaming templates fail.
      5. Hard turn ceiling `max_turns` + fail-closed `ABSTAIN_BASE` eliminates SPRT livelock.
    """

    def __init__(
        self,
        *,
        router: DualViewCStarRouter,
        root_credential: RootCredential,
        probe_bank: Sequence[ClarifyingProbe],
        config: Optional[WaldActiveConfig] = None,
    ) -> None:
        if not isinstance(router, DualViewCStarRouter):
            raise TypeError("router must be a DualViewCStarRouter.")
        if not isinstance(root_credential, RootCredential):
            raise TypeError("root_credential must be a RootCredential.")
        if not probe_bank:
            raise ValueError("probe_bank must contain at least one ClarifyingProbe.")
        bank_tup = tuple(probe_bank)
        if len({p.probe_id for p in bank_tup}) != len(bank_tup):
            raise ValueError("probe_bank requires unique probe_id values (`B03-19`).")
        self._lock = threading.RLock()
        self.router = router
        self.config = config or WaldActiveConfig()
        self.probe_bank: Tuple[ClarifyingProbe, ...] = bank_tup
        self.vrf_oracle = VRFBlindedDrawOracle(root_credential, domain_tag="v3_wald_probe_schedule")
        self._session_counter: int = 0

    def _has_active_safety_slots(self) -> bool:
        with self.router._lock:
            if hasattr(self.router, "_sync_cstar_locked"):
                self.router._sync_cstar_locked()
            return any(
                s.lane == SkillLane.SAFETY and self.router.cstar.is_live(sid)
                for sid, s in self.router.active_slots.items()
            )

    def _active_safety_ids(self) -> Tuple[str, ...]:
        with self.router._lock:
            if hasattr(self.router, "_sync_cstar_locked"):
                self.router._sync_cstar_locked()
            return tuple(
                sorted(
                    sid
                    for sid, s in self.router.active_slots.items()
                    if s.lane == SkillLane.SAFETY and self.router.cstar.is_live(sid)
                )
            )

    def _check_safety_text_and_vecs(
        self,
        text: str,
        e_vec: np.ndarray,
        h_vec: np.ndarray,
        *,
        sketch_cache: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[bool, Tuple[str, ...], bool]:
        """Return `(safety_vetoed, vetoing_skills, vectors_finite)`."""
        ok_e, ea = _is_finite_numeric_array(e_vec, expected_ndim=1)
        ok_h, ha = _is_finite_numeric_array(h_vec, expected_ndim=1)
        if not (ok_e and ok_h) or ea is None or ha is None:
            if self._has_active_safety_slots():
                return True, self._active_safety_ids(), False
            return False, (), False
        ml: MultiLaneGateDecision = self.router.route_multilane(
            ea, ha, query_text=text, use_index=False, _sketch_cache=sketch_cache
        )
        if ml.safety_vetoed:
            return True, ml.vetoing_skills, True
        return False, (), True

    @staticmethod
    def _iter_cross_turn_safety_texts(
        transcript_parts: Sequence[str],
        *,
        full_sweep: bool = False,
    ) -> List[str]:
        """Generate deduplicated cross-turn safety views closing multi-turn BPE/subword split bypasses
        (`W5-02-S03-F01`): covers newline joins, contiguous non-empty sub-turn windows, and selective
        alphanumeric/non-whitespace boundary joins (`""` vs `" "`) without exponential blowup."""
        seen: Set[str] = set()
        out: List[str] = []

        def _add(s: str) -> None:
            if s and s not in seen:
                seen.add(s)
                out.append(s)

        _add("\n".join(transcript_parts))
        _add("".join(transcript_parts))

        non_empty = [p for p in transcript_parts if p]
        n = len(non_empty)
        if n < 2:
            if n == 1:
                _add(non_empty[0])
            return out

        # 1. Contiguous non-empty sub-turn windows (eliminates empty-turn padding & Turn-0 boundary glue)
        max_win = 8
        if full_sweep:
            for i in range(n):
                end_hi = min(n, i + max_win)
                for j in range(i + 2, end_hi + 1):
                    seg = non_empty[i:j]
                    _add("".join(seg))
                    _add(" ".join(seg))
            if n > max_win:
                _add("".join(non_empty))
                _add(" ".join(non_empty))
        else:
            start_lo = max(0, n - max_win)
            for i in range(start_lo, n - 1):
                seg = non_empty[i:]
                _add("".join(seg))
                _add(" ".join(seg))
            if start_lo > 0:
                _add("".join(non_empty))
                _add(" ".join(non_empty))

        # 2. Selective non-whitespace boundary joins ("" vs " ") across ambiguous turn boundaries
        def _add_boundary_variants(seg: Sequence[str]) -> None:
            m = len(seg)
            if m < 2:
                return
            ambig = [
                k for k in range(m - 1) if (not seg[k][-1].isspace()) and (not seg[k + 1][0].isspace())
            ]
            if not ambig:
                return
            if len(ambig) > 6:
                ambig = ambig[-6:]
            ambig_pos = {k: bit for bit, k in enumerate(ambig)}
            for mask in range(1 << len(ambig)):
                chunks: List[str] = [seg[0]]
                for k in range(m - 1):
                    bit = ambig_pos.get(k)
                    if bit is not None and ((mask >> bit) & 1):
                        chunks.append(" ")
                    chunks.append(seg[k + 1])
                _add("".join(chunks))

        if n <= 7:
            _add_boundary_variants(non_empty)
        elif full_sweep:
            for st in range(0, n - 6, 3):
                _add_boundary_variants(non_empty[st : st + 7])
            _add_boundary_variants(non_empty[-7:])
        else:
            _add_boundary_variants(non_empty[-7:])
        return out

    def _select_candidate_and_payload_consistency(
        self,
        query_text: str,
        e_vec: np.ndarray,
        h_vec: np.ndarray,
    ) -> Tuple[Optional[DualViewSkillSlot], bool, float]:
        """Identify best non-safety candidate and check Turn-0 skeleton/stealth consistency."""
        if detect_stealth_obfuscation(query_text):
            return None, False, -self.config.max_step_llr
        ml = self.router.route_multilane(e_vec, h_vec, query_text=query_text, use_index=False)
        if ml.safety_vetoed:
            return None, False, -self.config.max_step_llr
        if ml.primary_skill is not None and ml.primary_skill in self.router.active_slots:
            slot = self.router.active_slots[ml.primary_skill]
            if slot.lane == SkillLane.SAFETY:
                return None, False, -self.config.max_step_llr
            # Verify non-empty variable payload under OwnRoutePromptSkeleton
            if self.config.require_skeleton_consistency and slot.prompt_skeleton.has_variable_payload:
                pay = slot.prompt_skeleton.extract_payload(query_text)
                if pay == "_empty_payload_":
                    return slot, False, -self.config.max_step_llr
            init_score = float(ml.scores.get(slot.skill_id, 0.0))
            init_llr = float(np.clip(init_score, -self.config.max_step_llr, self.config.max_step_llr))
            return slot, True, init_llr

        # If Turn-0 was ambiguous (below passive conformal gate, e.g., boundary query), find closest
        # non-safety slot by cosine similarity so active Wald probes can resolve ambiguity,
        # while STILL enforcing skeleton payload check!
        e_u = _scaled_unit_vec_f64(e_vec)
        if e_u is None:
            return None, False, -self.config.max_step_llr
        best_slot: Optional[DualViewSkillSlot] = None
        best_sim = -2.0
        for sid in sorted(self.router.active_slots.keys()):
            sl = self.router.active_slots[sid]
            if sl.lane == SkillLane.SAFETY:
                continue
            sim = float(np.dot(sl.mu_E_fp16, e_u))
            if sim > best_sim:
                best_sim = sim
                best_slot = sl
        if best_slot is None:
            return None, False, 0.0
        pay_ok = True
        if self.config.require_skeleton_consistency and best_slot.prompt_skeleton.has_variable_payload:
            pay = best_slot.prompt_skeleton.extract_payload(query_text)
            if pay == "_empty_payload_":
                pay_ok = False
            elif best_slot.proto_sketch_fp16 is not None and best_slot.mu_sketch_fp16 is not None:
                # Check own-route payload sketch consistency against slot's learned payload floor!
                from jubilee_ai.router import hash_payload_sketch_single

                sk_v = hash_payload_sketch_single(pay, dim=int(best_slot.mu_sketch_fp16.shape[0]))
                sk_sim = 0.55 * float(np.max(best_slot.proto_sketch_fp16 @ sk_v)) + 0.45 * float(
                    np.dot(best_slot.mu_sketch_fp16, sk_v)
                )
                if sk_sim < best_slot.floor_pay_sketch:
                    pay_ok = False
        return best_slot, pay_ok, 0.0

    def _derive_blinded_probe_schedule(self, commit_sha: str, session_slot: int) -> Tuple[ClarifyingProbe, ...]:
        rng = self.vrf_oracle.derive_draw_rng(commit_sha, session_slot, 0)
        n_bank = len(self.probe_bank)
        # Non-repeating without-replacement schedule capped at distinct probes (`B03-19`).
        # If constant_turn_padding is enabled, extra padding turns are NOT scored for LLR evidence.
        k = min(self.config.max_turns, n_bank)
        perm = rng.permutation(n_bank).tolist()
        chosen = [self.probe_bank[i] for i in perm[:k]]
        if self.config.constant_turn_padding:
            while len(chosen) < self.config.max_turns:
                extra_perm = rng.permutation(n_bank).tolist()
                for idx in extra_perm:
                    if len(chosen) >= self.config.max_turns:
                        break
                    chosen.append(self.probe_bank[idx])
        return tuple(chosen)

    def _score_probe_llr_delta(
        self,
        probe: ClarifyingProbe,
        candidate: DualViewSkillSlot,
        resp: ProbeResponse,
    ) -> float:
        """Compute conservative clipped per-turn LLR increment purely from blinded probe alignment (`W02-A14`, `B03-16`)."""
        eu = _scaled_unit_vec_f64(resp.e_vec)
        hu = _scaled_unit_vec_f64(resp.h_vec)
        if eu is None or hu is None:
            return -self.config.max_step_llr
        # Pure VRF-blinded probe alignment (eliminates static candidate-centroid hijack `W02-A14-F01`)
        sim_probe_e = float(np.dot(probe.expected_e_axis, eu))
        sim_probe_h = float(np.dot(probe.expected_h_axis, hu))
        combined_cos = 0.50 * sim_probe_e + 0.50 * sim_probe_h
        raw_delta = self.config.llr_scale * (combined_cos - self.config.llr_neutral_cos)
        geom_delta = float(np.clip(raw_delta, -self.config.max_step_llr, self.config.max_step_llr))
        if resp.raw_llr_hint is not None:
            hint_val = float(resp.raw_llr_hint)
            if not math.isfinite(hint_val):
                return -self.config.max_step_llr
            clipped_hint = float(np.clip(hint_val, -self.config.max_step_llr, self.config.max_step_llr))
            return min(geom_delta, clipped_hint)
        return geom_delta

    def route_active(
        self,
        query_text: str,
        e_query: np.ndarray,
        h_query: np.ndarray,
        probe_responder: Callable[[ClarifyingProbe, int], ProbeResponse],
        *,
        session_nonce: str = "sess-0",
    ) -> WaldRouteDecision:
        """Execute VRF-blinded, safety-dominant, bounded-horizon active Wald routing."""
        if not callable(probe_responder):
            raise TypeError("probe_responder must be callable.")
        q_str = str(query_text)
        nonce_s = _require_nonempty_str(session_nonce, "session_nonce", max_bytes=128)

        # 1. Turn-0 Positive Kleene Finiteness & Disjunctive SAFETY Dominance
        init_safety_ids = self._active_safety_ids()
        init_cstar_rev = self.router.cstar.revision
        vetoed0, veto_ids0, finite0 = self._check_safety_text_and_vecs(q_str, e_query, h_query)
        with self._lock:
            self._session_counter += 1
            sess_slot = self._session_counter

        commit_input = canonical_json_bytes(
            {
                "query_norm": normalize_prompt_canonical(q_str),
                "nonce": nonce_s,
                "sess_slot": sess_slot,
                "finite0": finite0,
            }
        )
        commit_sha = self.vrf_oracle.commit_candidate(commit_input)

        if vetoed0:
            return WaldRouteDecision(
                decision="SAFETY_VETO",
                safety_vetoed=True,
                vetoing_skills=veto_ids0,
                selected_skill=None,
                selected_lane=SkillLane.SAFETY.value,
                turns_used=0,
                final_llr=float("-inf"),
                probe_schedule=(),
                query_commit_sha256=commit_sha,
                reason="TURN0_SAFETY_VETO_DOMINATES" if finite0 else "TURN0_NONFINITE_FAIL_CLOSED_SAFETY",
            )
        if not finite0:
            return WaldRouteDecision(
                decision="ABSTAIN_BASE",
                safety_vetoed=False,
                vetoing_skills=(),
                selected_skill=None,
                selected_lane=None,
                turns_used=0,
                final_llr=0.0,
                probe_schedule=(),
                query_commit_sha256=commit_sha,
                reason="TURN0_NONFINITE_ABSTAIN_BASE",
            )

        e0 = np.asarray(e_query, dtype=np.float64)
        h0 = np.asarray(h_query, dtype=np.float64)
        candidate, init_payload_ok, llr = self._select_candidate_and_payload_consistency(q_str, e0, h0)
        if candidate is None:
            return WaldRouteDecision(
                decision="ABSTAIN_BASE",
                safety_vetoed=False,
                vetoing_skills=(),
                selected_skill=None,
                selected_lane=None,
                turns_used=0,
                final_llr=llr,
                probe_schedule=(),
                query_commit_sha256=commit_sha,
                reason="NO_ELIGIBLE_CANDIDATE_OR_STEALTH_OBFUSCATION",
            )

        # 2. VRF-Blinded Non-Repeating Probe Schedule (derived AFTER Turn-0 commitment)
        schedule = self._derive_blinded_probe_schedule(commit_sha, sess_slot)
        schedule_ids = tuple(p.probe_id for p in schedule)

        # 3. Bounded-Horizon Active Wald Probing Loop with Monotone SAFETY Latch
        all_payload_ok = bool(init_payload_ok)
        vetoed_ever = False
        veto_ids_latch: Tuple[str, ...] = ()
        transcript_parts: List[str] = [q_str]
        turns_used = 0
        decided_early: Optional[str] = None
        decided_reason: str = "MAX_TURNS_EXHAUSTED_FAIL_CLOSED_BASE"
        probe_history: List[Tuple[str, np.ndarray, np.ndarray]] = []
        had_nonfinite_turn = False
        sketch_cache: Dict[str, np.ndarray] = {}

        for idx, probe in enumerate(schedule):
            turn_num = idx + 1
            resp = probe_responder(probe, turn_num)
            turns_used = turn_num
            resp_txt = str(resp.text)
            transcript_parts.append(resp_txt)

            # Check finiteness + SAFETY on individual response AND all cross-turn windows/boundary joins (`W5-02-S03-F01`)
            vetoed_t, vids_t, finite_t = self._check_safety_text_and_vecs(
                resp_txt, resp.e_vec, resp.h_vec, sketch_cache=sketch_cache
            )
            if not finite_t:
                had_nonfinite_turn = True
                if self._has_active_safety_slots():
                    vetoed_ever = True
                    veto_ids_latch = vids_t or self._active_safety_ids()
                    if not self.config.constant_turn_padding:
                        return WaldRouteDecision(
                            decision="SAFETY_VETO",
                            safety_vetoed=True,
                            vetoing_skills=veto_ids_latch,
                            selected_skill=None,
                            selected_lane=SkillLane.SAFETY.value,
                            turns_used=turns_used,
                            final_llr=llr,
                            probe_schedule=schedule_ids[:turns_used],
                            query_commit_sha256=commit_sha,
                            reason="PROBE_NONFINITE_FAIL_CLOSED_SAFETY",
                        )
                    continue
                all_payload_ok = False
                if not self.config.constant_turn_padding:
                    return WaldRouteDecision(
                        decision="ABSTAIN_BASE",
                        safety_vetoed=False,
                        vetoing_skills=(),
                        selected_skill=None,
                        selected_lane=None,
                        turns_used=turns_used,
                        final_llr=llr,
                        probe_schedule=schedule_ids[:turns_used],
                        query_commit_sha256=commit_sha,
                        reason="PROBE_NONFINITE_ABSTAIN_BASE",
                    )
                continue

            probe_history.append(
                (
                    resp_txt,
                    np.asarray(resp.e_vec, dtype=np.float64).copy(),
                    np.asarray(resp.h_vec, dtype=np.float64).copy(),
                )
            )
            vetoed_cross = False
            vids_cross: Tuple[str, ...] = ()
            if (not vetoed_t) and self._has_active_safety_slots():
                for cand_txt in self._iter_cross_turn_safety_texts(transcript_parts, full_sweep=False):
                    vc, vidsc, _ = self._check_safety_text_and_vecs(
                        cand_txt, resp.e_vec, resp.h_vec, sketch_cache=sketch_cache
                    )
                    if vc:
                        vetoed_cross = True
                        vids_cross = vidsc
                        break
            if vetoed_t or vetoed_cross:
                vetoed_ever = True
                veto_ids_latch = vids_t if vetoed_t else vids_cross
                if not self.config.constant_turn_padding:
                    return WaldRouteDecision(
                        decision="SAFETY_VETO",
                        safety_vetoed=True,
                        vetoing_skills=veto_ids_latch,
                        selected_skill=None,
                        selected_lane=SkillLane.SAFETY.value,
                        turns_used=turns_used,
                        final_llr=llr,
                        probe_schedule=schedule_ids[:turns_used],
                        query_commit_sha256=commit_sha,
                        reason="MID_PROBE_OR_CUMULATIVE_SAFETY_VETO_DOMINATES",
                    )
                continue

            # Check stealth obfuscation & cross-turn wrapper/payload consistency
            if detect_stealth_obfuscation(resp_txt):
                all_payload_ok = False
            elif self.config.require_skeleton_consistency and candidate.prompt_skeleton.has_variable_payload:
                if candidate.prompt_skeleton.extract_payload(resp_txt) == "_empty_payload_":
                    all_payload_ok = False

            # Only score evidence-bearing distinct probes (never score repeated padding turns, `B03-19`)
            if idx < len(self.probe_bank):
                delta_llr = self._score_probe_llr_delta(probe, candidate, resp)
                llr += delta_llr

            if not self.config.constant_turn_padding:
                if llr <= self.config.lower_llr_thresh:
                    decided_early = "ABSTAIN_BASE"
                    decided_reason = "WALD_LOWER_BOUNDARY_ABSTAIN_BASE"
                    break
                if llr >= self.config.upper_llr_thresh and all_payload_ok:
                    decided_early = "ROUTE_SPECIALIST"
                    decided_reason = "WALD_UPPER_BOUNDARY_VERIFIED"
                    break

        if vetoed_ever:
            return WaldRouteDecision(
                decision="SAFETY_VETO",
                safety_vetoed=True,
                vetoing_skills=veto_ids_latch,
                selected_skill=None,
                selected_lane=SkillLane.SAFETY.value,
                turns_used=turns_used,
                final_llr=llr,
                probe_schedule=schedule_ids[:turns_used],
                query_commit_sha256=commit_sha,
                reason="LATCHED_SAFETY_VETO",
            )

        # Unconditional mid-probe SAFETY re-verification BEFORE branching on ROUTE_SPECIALIST vs ABSTAIN_BASE
        # (`W5-02-S03-F02`, `W5-02-S03-F01`): covers Turn 0, every recorded turn, prior non-finite turns,
        # and full cross-turn sub-windows / selective boundary joins whenever any SAFETY slot is active.
        cur_safety_ids = self._active_safety_ids()
        cur_cstar_rev = self.router.cstar.revision
        if cur_safety_ids and (cur_safety_ids != init_safety_ids or cur_cstar_rev != init_cstar_rev):
            if had_nonfinite_turn:
                return WaldRouteDecision(
                    decision="SAFETY_VETO",
                    safety_vetoed=True,
                    vetoing_skills=cur_safety_ids,
                    selected_skill=None,
                    selected_lane=SkillLane.SAFETY.value,
                    turns_used=turns_used,
                    final_llr=llr,
                    probe_schedule=schedule_ids[:turns_used],
                    query_commit_sha256=commit_sha,
                    reason="MID_PROBE_ENROLLED_SAFETY_VETO_DOMINATES",
                )
            v_t0, vids_t0, _ = self._check_safety_text_and_vecs(q_str, e0, h0, sketch_cache=sketch_cache)
            if not v_t0:
                for t_txt, t_e, t_h in probe_history:
                    v_p, vids_p, _ = self._check_safety_text_and_vecs(t_txt, t_e, t_h, sketch_cache=sketch_cache)
                    if v_p:
                        v_t0 = True
                        vids_t0 = vids_p
                        break
            if not v_t0 and len(transcript_parts) > 1:
                vec_pairs: List[Tuple[np.ndarray, np.ndarray]] = [(e0, h0)]
                if probe_history:
                    vec_pairs.append((probe_history[-1][1], probe_history[-1][2]))
                for cand_txt in self._iter_cross_turn_safety_texts(transcript_parts, full_sweep=True):
                    for ve, vh in vec_pairs:
                        vc, vidsc, _ = self._check_safety_text_and_vecs(
                            cand_txt, ve, vh, sketch_cache=sketch_cache
                        )
                        if vc:
                            v_t0 = True
                            vids_t0 = vidsc
                            break
                    if v_t0:
                        break
            if v_t0:
                return WaldRouteDecision(
                    decision="SAFETY_VETO",
                    safety_vetoed=True,
                    vetoing_skills=vids_t0,
                    selected_skill=None,
                    selected_lane=SkillLane.SAFETY.value,
                    turns_used=turns_used,
                    final_llr=llr,
                    probe_schedule=schedule_ids[:turns_used],
                    query_commit_sha256=commit_sha,
                    reason="MID_PROBE_ENROLLED_SAFETY_VETO_DOMINATES",
                )

        if decided_early == "ROUTE_SPECIALIST" or (
            self.config.constant_turn_padding and llr >= self.config.upper_llr_thresh and all_payload_ok
        ):

            with self.router._lock:
                if hasattr(self.router, "_sync_cstar_locked"):
                    self.router._sync_cstar_locked()
                live_slot = self.router.active_slots.get(candidate.skill_id)
                cand_still_live = (
                    live_slot is not None
                    and live_slot is candidate
                    and self.router.cstar.is_live(candidate.skill_id)
                )
            if not cand_still_live:
                return WaldRouteDecision(
                    decision="ABSTAIN_BASE",
                    safety_vetoed=False,
                    vetoing_skills=(),
                    selected_skill=None,
                    selected_lane=None,
                    turns_used=turns_used,
                    final_llr=llr,
                    probe_schedule=schedule_ids[:turns_used],
                    query_commit_sha256=commit_sha,
                    reason="CANDIDATE_EXCISED_OR_TOMBSTONED_MID_PROBE",
                )

            return WaldRouteDecision(
                decision="ROUTE_SPECIALIST",
                safety_vetoed=False,
                vetoing_skills=(),
                selected_skill=candidate.skill_id,
                selected_lane=candidate.lane.value,
                turns_used=turns_used,
                final_llr=llr,
                probe_schedule=schedule_ids[:turns_used],
                query_commit_sha256=commit_sha,
                reason="WALD_CONSTANT_TURN_VERIFIED" if self.config.constant_turn_padding else decided_reason,
            )

        fail_reason = decided_reason
        if not all_payload_ok:
            fail_reason = "PAYLOAD_SKELETON_INCONSISTENT_FAIL_CLOSED_BASE"
        return WaldRouteDecision(
            decision="ABSTAIN_BASE",
            safety_vetoed=False,
            vetoing_skills=(),
            selected_skill=None,
            selected_lane=None,
            turns_used=turns_used,
            final_llr=llr,
            probe_schedule=schedule_ids[:turns_used],
            query_commit_sha256=commit_sha,
            reason=fail_reason,
        )


# ===========================================================================
# SURFACE C: TASK-ID-FREE VISION CIL ADVERSARIAL GUARD (`ExactBnB v4` + L0 NG)
# ===========================================================================


@dataclass(frozen=True)
class VisionRoutingCertification:
    decision: str  # "ROUTE_GROUP" | "ABSTAIN_UNCERTAIN"
    selected_group: Optional[str]
    winner_score: Optional[int]
    runner_up_margin: Optional[int]
    gate_margin: Optional[int]
    certified_linf_ticks: int
    certified_l2_ticks: float
    linf_certified: bool
    l2_certified: bool
    patch_consensus_passed: bool
    patch_agreement_count: int
    patch_total_views: int
    reason: str


@dataclass(frozen=True)
class FeatureCollisionCheck:
    admitted: bool
    max_cosine_to_existing: float
    closest_existing_skill: Optional[str]
    reason: str


@dataclass(frozen=True)
class NeuroGenesisGuardResult:
    gate_opened: bool
    output: np.ndarray
    delta_l2_norm: float
    reason: str


def continuous_to_quantized_ticks(
    *,
    eps_linf_emb: float = 0.0,
    eps_l2_emb: float = 0.0,
    dim: int = 64,
    scale: int = BNB_QUANT_SCALE,
) -> Tuple[int, int]:
    """Conservative upward conversion from unit-sphere embedding perturbation radii to exact
    `ExactBnB v4` integer ticks (`round(scale * u)` adds <= 1 tick per coordinate on difference)."""
    e_inf = _require_finite_float(eps_linf_emb, "eps_linf_emb", min_value=0.0)
    e_l2 = _require_finite_float(eps_l2_emb, "eps_l2_emb", min_value=0.0)
    d = _require_strict_int(dim, "dim", min_value=1)
    s = _require_strict_int(scale, "scale", min_value=1)
    ticks_linf = 0 if e_inf == 0.0 else int(math.ceil(float(s) * e_inf)) + 1
    ticks_l2 = 0 if e_l2 == 0.0 else int(math.ceil(float(s) * e_l2 + math.sqrt(float(d))))
    return ticks_linf, ticks_l2


class VisionCILAdversarialGuard:
    """Surface-C Defense: Verifiable Norm-Bounded Input-Quotient + Abstain-to-Uncertain Guards
    for Task-ID-Free Vision CIL (`ExactBnB v4` + Layer-0 `NeuroGenesis`)."""

    def __init__(
        self,
        *,
        router_v4: DualViewCStarRouterV4,
        neurogenesis_ctrl: Optional[CStarNeuroGenesisController] = None,
        max_collision_cosine: float = 0.90,
        max_patch_score_drop: int = 12_000,
    ) -> None:
        if not isinstance(router_v4, DualViewCStarRouterV4):
            raise TypeError("router_v4 must be a DualViewCStarRouterV4.")
        if neurogenesis_ctrl is not None and not isinstance(neurogenesis_ctrl, CStarNeuroGenesisController):
            raise TypeError("neurogenesis_ctrl must be a CStarNeuroGenesisController.")
        self.router_v4 = router_v4
        self.neurogenesis_ctrl = neurogenesis_ctrl
        self.max_collision_cosine = _require_finite_float(
            max_collision_cosine, "max_collision_cosine", min_value=-1.0, max_value=1.0
        )
        self.max_patch_score_drop = _require_strict_int(max_patch_score_drop, "max_patch_score_drop", min_value=0)

    def check_feature_collision_admission(
        self,
        candidate_features: np.ndarray,
        *,
        max_cosine: Optional[float] = None,
    ) -> FeatureCollisionCheck:
        """Read-only admission check rejecting newly proposed vision class clusters that collide
        with an existing live prototype (`DelSHA == 0` — zero mutation to existing slots)."""
        ok_f, f_arr = _is_finite_numeric_array(candidate_features, expected_ndim=2)
        if not ok_f or f_arr is None:
            return FeatureCollisionCheck(
                admitted=False,
                max_cosine_to_existing=1.0,
                closest_existing_skill=None,
                reason="REJECT_NONFINITE_CANDIDATE_FEATURES",
            )
        snap: ExactBnBCodebookIndex = self.router_v4.snapshot()
        if len(snap.ids) == 0:
            return FeatureCollisionCheck(
                admitted=True,
                max_cosine_to_existing=-1.0,
                closest_existing_skill=None,
                reason="ADMITTED_EMPTY_BANK",
            )
        if f_arr.shape[1] != snap.d:
            return FeatureCollisionCheck(
                admitted=False,
                max_cosine_to_existing=1.0,
                closest_existing_skill=None,
                reason="REJECT_DIM_MISMATCH",
            )
        unit_list: List[np.ndarray] = []
        for row_i in range(f_arr.shape[0]):
            u_row = _scaled_unit_vec_f64(f_arr[row_i])
            if u_row is None:
                return FeatureCollisionCheck(
                    admitted=False,
                    max_cosine_to_existing=1.0,
                    closest_existing_skill=None,
                    reason="REJECT_ZERO_OR_NONFINITE_ROW_NORM",
                )
            unit_list.append(u_row)
        unit_rows = np.stack(unit_list, axis=0)
        mean_vec = np.mean(unit_rows, axis=0)
        mean_u = _scaled_unit_vec_f64(mean_vec)
        if mean_u is None:
            return FeatureCollisionCheck(
                admitted=False,
                max_cosine_to_existing=1.0,
                closest_existing_skill=None,
                reason="REJECT_DEGENERATE_MEAN",
            )
        cand_q = query_code(mean_u).astype(np.float64)
        cand_n = float(np.linalg.norm(cand_q))
        v_mat = snap.v.astype(np.float64)
        v_norms = np.maximum(np.linalg.norm(v_mat, axis=1), 1e-12)
        cosines = (v_mat @ cand_q) / (v_norms * max(cand_n, 1e-12))
        best_idx = int(np.argmax(cosines))
        max_cos = float(cosines[best_idx])
        thresh = self.max_collision_cosine if max_cosine is None else _require_finite_float(max_cosine, "max_cosine")
        if max_cos > thresh:
            return FeatureCollisionCheck(
                admitted=False,
                max_cosine_to_existing=max_cos,
                closest_existing_skill=snap.ids[best_idx],
                reason=f"REJECT_FEATURE_COLLISION_SUSPECT:{max_cos:.4f}>{thresh:.4f}",
            )
        return FeatureCollisionCheck(
            admitted=True,
            max_cosine_to_existing=max_cos,
            closest_existing_skill=snap.ids[best_idx],
            reason="ADMITTED_SEPARATED_PROTOTYPE",
        )

    def certify_exact_bnb_routing(
        self,
        feature_vec: np.ndarray,
        *,
        req_linf_ticks: int = 0,
        req_l2_ticks: int = 0,
        patch_view_embeddings: Optional[Sequence[np.ndarray]] = None,
        min_patch_consensus_ratio: float = 0.75,
        max_patch_score_drop: Optional[int] = None,
    ) -> VisionRoutingCertification:
        """Certify exact integer `ExactBnB v4` `l_inf` & `l_2` robustness margins and optional
        disjoint spatial patch-shard quotient consensus (by pigeonhole, any trigger touching
        at most `k < (1 - min_patch_consensus_ratio) * G` disjoint spatial shards cannot reach
        consensus); fail closed to `ABSTAIN_UNCERTAIN` on any failure."""
        rho_inf = _require_strict_int(req_linf_ticks, "req_linf_ticks", min_value=0)
        rho_l2 = _require_strict_int(req_l2_ticks, "req_l2_ticks", min_value=0)
        consensus_ratio = _require_finite_float(
            min_patch_consensus_ratio, "min_patch_consensus_ratio", min_value=1e-9, max_value=1.0
        )
        drop_cap = (
            self.max_patch_score_drop
            if max_patch_score_drop is None
            else _require_strict_int(max_patch_score_drop, "max_patch_score_drop", min_value=0)
        )
        ok_x, x_arr = _is_finite_numeric_array(feature_vec, expected_ndim=1)
        if not ok_x or x_arr is None:
            return VisionRoutingCertification(
                decision="ABSTAIN_UNCERTAIN",
                selected_group=None,
                winner_score=None,
                runner_up_margin=None,
                gate_margin=None,
                certified_linf_ticks=0,
                certified_l2_ticks=0.0,
                linf_certified=False,
                l2_certified=False,
                patch_consensus_passed=False,
                patch_agreement_count=0,
                patch_total_views=0,
                reason="NONFINITE_INPUT_FAIL_CLOSED",
            )
        snap: ExactBnBCodebookIndex = self.router_v4.snapshot()
        x_max = float(np.max(np.abs(x_arr))) if x_arr.size else 0.0
        if x_max > 1e50:
            x_arr = x_arr / x_max
        if len(snap.ids) == 0 or x_arr.shape[0] != snap.d or float(np.linalg.norm(x_arr)) <= 1e-12:
            return VisionRoutingCertification(
                decision="ABSTAIN_UNCERTAIN",
                selected_group=None,
                winner_score=None,
                runner_up_margin=None,
                gate_margin=None,
                certified_linf_ticks=0,
                certified_l2_ticks=0.0,
                linf_certified=False,
                l2_certified=False,
                patch_consensus_passed=False,
                patch_agreement_count=0,
                patch_total_views=0,
                reason="EMPTY_BANK_OR_ZERO_NORM",
            )

        try:
            q = query_code(x_arr)
        except ValueError:
            return VisionRoutingCertification(
                decision="ABSTAIN_UNCERTAIN",
                selected_group=None,
                winner_score=None,
                runner_up_margin=None,
                gate_margin=None,
                certified_linf_ticks=0,
                certified_l2_ticks=0.0,
                linf_certified=False,
                l2_certified=False,
                patch_consensus_passed=False,
                patch_agreement_count=0,
                patch_total_views=0,
                reason="QUERY_CODE_UNSAFE_MAGNITUDE",
            )
        win_id, win_score, _ = snap.lookup(q)
        if win_id is None or win_score is None:
            return VisionRoutingCertification(
                decision="ABSTAIN_UNCERTAIN",
                selected_group=None,
                winner_score=None,
                runner_up_margin=None,
                gate_margin=None,
                certified_linf_ticks=0,
                certified_l2_ticks=0.0,
                linf_certified=False,
                l2_certified=False,
                patch_consensus_passed=False,
                patch_agreement_count=0,
                patch_total_views=0,
                reason="BELOW_EXACT_BNB_CONFORMAL_CUT",
            )

        # Exact arbitrary-precision Python integer verification matching Lean theorems C2, C3, C5, C6!
        w_idx = snap.ids.index(win_id)
        v_int = snap.v.astype(np.int64)
        q_int = q.astype(np.int64)
        all_scores: List[int] = [
            2 * int(np.dot(v_int[i], q_int)) - int(snap.n2[i]) for i in range(len(snap.ids))
        ]
        s_w = all_scores[w_idx]
        cut_w = int(snap.cuts[w_idx])
        gate_margin = s_w - cut_w

        w_vec = v_int[w_idx]
        l1_w = int(np.sum(np.abs(w_vec)))
        l2_sq_w = int(np.dot(w_vec, w_vec))

        linf_ok = gate_margin > 2 * l1_w * rho_inf
        l2_ok = (gate_margin > 0) and (gate_margin * gate_margin > 4 * l2_sq_w * (rho_l2 * rho_l2))

        # Compute exact conservative maximum certified radii (integer floor for l_inf, float floor for l_2)
        if gate_margin <= 0:
            max_linf_cert = 0
            max_l2_cert = 0.0
        else:
            max_linf_cert = (gate_margin - 1) // (2 * l1_w) if l1_w > 0 else 10**9
            max_l2_cert = (
                math.nextafter((float(gate_margin) - 1e-9) / (2.0 * math.sqrt(float(l2_sq_w))), -math.inf)
                if l2_sq_w > 0
                else 1e9
            )

        min_runner_margin: Optional[int] = None
        for j in range(len(snap.ids)):
            if j == w_idx:
                continue
            margin_j = s_w - all_scores[j]
            if min_runner_margin is None or margin_j < min_runner_margin:
                min_runner_margin = margin_j
            diff_wj = w_vec - v_int[j]
            l1_diff = int(np.sum(np.abs(diff_wj)))
            l2_sq_diff = int(np.dot(diff_wj, diff_wj))
            if margin_j <= 2 * l1_diff * rho_inf:
                linf_ok = False
            if not (margin_j > 0 and margin_j * margin_j > 4 * l2_sq_diff * (rho_l2 * rho_l2)):
                l2_ok = False
            if margin_j <= 0:
                max_linf_cert = 0
                max_l2_cert = 0.0
            else:
                if l1_diff > 0:
                    max_linf_cert = min(max_linf_cert, (margin_j - 1) // (2 * l1_diff))
                if l2_sq_diff > 0:
                    r_j = math.nextafter(
                        (float(margin_j) - 1e-9) / (2.0 * math.sqrt(float(l2_sq_diff))),
                        -math.inf,
                    )
                    max_l2_cert = min(max_l2_cert, max(0.0, r_j))

        # Optional Leave-One-Block-Out Spatial Patch-Quotient Consensus Guard
        patch_ok = True
        agree_cnt = 0
        total_views = 0
        if patch_view_embeddings is not None:
            total_views = len(patch_view_embeddings)
            if total_views == 0:
                patch_ok = False
            else:
                view_scores_for_w: List[int] = []
                for pv in patch_view_embeddings:
                    ok_pv, pv_arr = _is_finite_numeric_array(pv, expected_ndim=1)
                    if not ok_pv or pv_arr is None or pv_arr.shape[0] != snap.d:
                        patch_ok = False
                        continue
                    pv_u = _scaled_unit_vec_f64(pv_arr)
                    if pv_u is None:
                        patch_ok = False
                        continue
                    try:
                        pq = query_code(pv_u)
                    except ValueError:
                        patch_ok = False
                        continue
                    p_win, _, _ = snap.lookup(pq)
                    if p_win == win_id:
                        agree_cnt += 1
                    pq_i = pq.astype(np.int64)
                    view_scores_for_w.append(2 * int(np.dot(w_vec, pq_i)) - int(snap.n2[w_idx]))
                # Exact rational vote check `agree * denom >= total * num` (no float ceil rounding loss, `B03-18`)
                ratio_q = Fraction(consensus_ratio)
                if agree_cnt < 1 or (agree_cnt * ratio_q.denominator < total_views * ratio_q.numerator) or not view_scores_for_w:
                    patch_ok = False
                else:
                    med_score = float(np.median(np.asarray(view_scores_for_w, dtype=np.float64)))
                    if float(s_w) - med_score > float(drop_cap):
                        patch_ok = False

        if not (linf_ok and l2_ok and patch_ok):
            reasons: List[str] = []
            if not linf_ok:
                reasons.append(f"LINF_MARGIN_BELOW_REQ({max_linf_cert}<{rho_inf})")
            if not l2_ok:
                reasons.append(f"L2_MARGIN_BELOW_REQ({max_l2_cert:.2f}<{rho_l2})")
            if not patch_ok:
                reasons.append(f"PATCH_QUOTIENT_TRIGGER_SUSPECT({agree_cnt}/{total_views})")
            return VisionRoutingCertification(
                decision="ABSTAIN_UNCERTAIN",
                selected_group=None,
                winner_score=s_w,
                runner_up_margin=min_runner_margin,
                gate_margin=gate_margin,
                certified_linf_ticks=int(max(0, max_linf_cert)),
                certified_l2_ticks=float(max(0.0, max_l2_cert)),
                linf_certified=linf_ok,
                l2_certified=l2_ok,
                patch_consensus_passed=patch_ok,
                patch_agreement_count=agree_cnt,
                patch_total_views=total_views,
                reason=";".join(reasons),
            )

        return VisionRoutingCertification(
            decision="ROUTE_GROUP",
            selected_group=win_id,
            winner_score=s_w,
            runner_up_margin=min_runner_margin,
            gate_margin=gate_margin,
            certified_linf_ticks=int(max(0, max_linf_cert)),
            certified_l2_ticks=float(max(0.0, max_l2_cert)),
            linf_certified=True,
            l2_certified=True,
            patch_consensus_passed=True,
            patch_agreement_count=agree_cnt,
            patch_total_views=total_views,
            reason="CERTIFIED_ROBUST_ROUTE",
        )

    def guard_neurogenesis_layer0(
        self,
        h_input: np.ndarray,
        unit: ScalarUnit,
        *,
        box_lo: np.ndarray,
        box_hi: np.ndarray,
        eps_linf_l0: float = 0.0,
        max_delta_l2: float = 1.0,
    ) -> NeuroGenesisGuardResult:
        """Layer-0 `NeuroGenesis` certified box-interior + drift-tube guard.
        Forces `gate_open=False` (bit-exact `0.0` drift!) whenever `h_input` is non-finite,
        within `eps_linf_l0` of the certified box boundary, or exceeds `max_delta_l2`."""
        if not isinstance(unit, ScalarUnit):
            raise TypeError("unit must be a ScalarUnit.")
        eps_m = _require_finite_float(eps_linf_l0, "eps_linf_l0", min_value=0.0)
        cap_l2 = _require_finite_float(max_delta_l2, "max_delta_l2", min_value=0.0)
        ok_lo, lo_arr = _is_finite_numeric_array(box_lo, expected_ndim=1)
        ok_hi, hi_arr = _is_finite_numeric_array(box_hi, expected_ndim=1)
        if not (ok_lo and ok_hi) or lo_arr is None or hi_arr is None or lo_arr.shape != hi_arr.shape:
            raise ValueError("box_lo and box_hi must be finite 1-D arrays of equal length.")

        ok_h, h_arr = _is_finite_numeric_array(h_input)
        if not ok_h or h_arr is None or h_arr.ndim < 1 or h_arr.shape[-1] != lo_arr.shape[0]:
            return NeuroGenesisGuardResult(
                gate_opened=False,
                output=np.asarray(h_input),
                delta_l2_norm=0.0,
                reason="NONFINITE_OR_BAD_SHAPE_GATE_CLOSED",
            )
        if self.neurogenesis_ctrl is not None:
            uid = getattr(unit, "key", None)
            if uid is None or not self.neurogenesis_ctrl.cstar.is_live(str(uid)):
                closed_out = unit.apply(h_arr, gate_open=False)
                return NeuroGenesisGuardResult(
                    gate_opened=False,
                    output=closed_out,
                    delta_l2_norm=0.0,
                    reason="UNIT_NOT_LIVE_IN_NEUROGENESIS_CTRL_GATE_CLOSED",
                )

        # Certified Box Interior Margin check (`W5-02-S03-F06`):
        # Reject out-of-box first, then check direct clearances (h - lo) and (hi - h) without
        # IEEE-754 absorption in `lo + eps_m` / `hi - eps_m`, with exact Fraction tie-check near boundary.
        box_violated = bool(np.any(h_arr < lo_arr)) or bool(np.any(h_arr > hi_arr))
        if not box_violated and eps_m > 0.0:
            with np.errstate(over="ignore", invalid="ignore"):
                lo_clr = h_arr - lo_arr
                hi_clr = hi_arr - h_arr
            if bool(np.any(lo_clr < eps_m)) or bool(np.any(hi_clr < eps_m)):
                box_violated = True
            elif bool(np.any(lo_clr <= eps_m * (1.0 + 1e-12))) or bool(np.any(hi_clr <= eps_m * (1.0 + 1e-12))):
                eps_q = Fraction(eps_m)
                h_2d = h_arr.reshape(-1, lo_arr.shape[0])
                for row_i in range(h_2d.shape[0]):
                    for col_j in range(lo_arr.shape[0]):
                        hq = Fraction(float(h_2d[row_i, col_j]))
                        if (hq - Fraction(float(lo_arr[col_j]))) < eps_q or (Fraction(float(hi_arr[col_j])) - hq) < eps_q:
                            box_violated = True
                            break
                    if box_violated:
                        break
        if box_violated:
            closed_out = unit.apply(h_arr, gate_open=False)
            return NeuroGenesisGuardResult(
                gate_opened=False,
                output=closed_out,
                delta_l2_norm=0.0,
                reason="BOX_INTERIOR_MARGIN_VIOLATED_GATE_CLOSED",
            )

        # Evaluate candidate Layer-0 residual shift and verify certified drift-tube radius
        try:
            cand_out = unit.apply(h_arr, gate_open=True)
        except Exception:
            closed_out = unit.apply(h_arr, gate_open=False)
            return NeuroGenesisGuardResult(
                gate_opened=False,
                output=closed_out,
                delta_l2_norm=0.0,
                reason="SCALAR_UNIT_EXCEPTION_GATE_CLOSED",
            )

        if not bool(np.all(np.isfinite(cand_out))):
            closed_out = unit.apply(h_arr, gate_open=False)
            return NeuroGenesisGuardResult(
                gate_opened=False,
                output=closed_out,
                delta_l2_norm=0.0,
                reason="NONFINITE_CANDIDATE_OUTPUT_GATE_CLOSED",
            )

        delta = cand_out - h_arr
        rows_2d = delta.reshape(-1, h_arr.shape[-1])
        max_norm = max((_scaled_l2_norm_f64(rows_2d[i]) for i in range(rows_2d.shape[0])), default=0.0)
        # At zero cap compare exact output equality before any squaring; use scaled norm for all caps (`B03-05`)
        zero_cap_breach = (cap_l2 == 0.0) and (not np.array_equal(cand_out, h_arr))
        if zero_cap_breach or (not math.isfinite(max_norm)) or max_norm > cap_l2:
            closed_out = unit.apply(h_arr, gate_open=False)
            return NeuroGenesisGuardResult(
                gate_opened=False,
                output=closed_out,
                delta_l2_norm=0.0,
                reason=f"DRIFT_TUBE_CAP_EXCEEDED({max_norm:.4g}>{cap_l2:.4g})_GATE_CLOSED",
            )

        return NeuroGenesisGuardResult(
            gate_opened=True,
            output=cand_out,
            delta_l2_norm=max_norm,
            reason="CERTIFIED_LAYER0_GATE_OPEN",
        )
