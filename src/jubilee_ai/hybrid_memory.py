"""Jubilee AI v2.0 — Pillar 1: Exact-Unlearning Non-Parametric Memory & Two-World Admission Functional.

Implements the kernel-verified Pillar 1 contracts (`SevenPillars.lean`: `survivor_factorization`,
`hybrid_hot_cold`, `admission_crossover`) unifying non-parametric retrieval (`N`: exact-unlearning
Okapi BM25 + FP16 Cosine stores) and parametric continual learning (`P`: LoRA / ConvexResidualHead)
under ONE `TwoWorldLedger` + sticky `CStarTwoPhaseSemilattice`.

Guarantees:
  - `Hot == Cold` (`DelSHA == 0`) across BOTH `N` and `P` under arbitrary deletion masks & `K!`
    enrollment orders (exact incremental DF / doc-length / vector removal; zero tombstone leaks).
  - Exact Bayesian admission cost functional:
        J(z) = w(z) + u(z) + lambda_b * B(z) + R * E[ell(Y, Y_hat_z) + c(z, Q) + lambda_m * M(z, Q)]
    routing 1-hop episodic facts to `N` (`~0.25-2.5 KiB/fact`, `0` VRAM, `< 1 ms` writes, `100%` R@1)
    and reserving `P` / `NP` for regimes `S1-S5` (zero-cue constraints, privileged safety vetoes,
    `K`-rule simultaneous context crossover, hidden multi-hop/procedural circuits, and high-`N`
    noisy statistical distillation).
  - Honest total storage byte accounting (`storage_bytes_breakdown()`).
  - Zero `assert` statements (`python -O` safe) and pure-NumPy + stdlib imports.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
import threading
import unicodedata
from collections import Counter
from collections.abc import Sequence as AbcSequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import require_finite_float, require_strict_int, require_utf8_str


def _reject_masked_or_bool_seq(obj: Any, name: str, seen: Optional[Set[int]] = None, depth: int = 0) -> None:
    if depth > 64:
        raise ValueError(f"{name} exceeded maximum nesting depth.")
    if isinstance(obj, np.ma.MaskedArray):
        raise ValueError(f"{name} forbids MaskedArray inputs.")
    if isinstance(obj, (bool, np.bool_, Enum)):
        raise ValueError(f"{name} forbids bool/Enum elements.")
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            raise ValueError(f"{name} forbids boolean dtype.")
        if obj.dtype == object and obj.size > 0:
            for item in obj.flat:
                _reject_masked_or_bool_seq(item, name, seen=seen, depth=depth + 1)
        return
    if isinstance(obj, (str, bytes, bytearray, memoryview)):
        raise ValueError(f"{name} requires numeric inputs, not {type(obj).__name__}.")
    if isinstance(obj, AbcSequence):
        s = set() if seen is None else seen
        oid = id(obj)
        if oid in s:
            raise ValueError(f"{name} forbids cyclic container inputs.")
        s.add(oid)
        try:
            for item in obj:
                _reject_masked_or_bool_seq(item, name, seen=s, depth=depth + 1)
        finally:
            s.remove(oid)
from .audit_ledger import (
    CStarTwoPhaseSemilattice,
    sha256_array,
    sha256_bytes,
)


def _sha256_update_str(hasher: Any, text: str) -> None:
    raw = text.encode("utf-8")
    hasher.update(struct.pack("<Q", len(raw)))
    hasher.update(raw)

_BM25_INVISIBLE_FILLERS: Set[str] = {
    "\u034f", "\u061c", "\u115f", "\u1160", "\u17b4", "\u17b5",
    "\u180e", "\u2800", "\u3164", "\uffa0", "\ufffc",
}
_MATH_PRESERVED_COMPAT: Set[str] = set(
    "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎"
)
_MATH_OVERLAY_BASES: Set[str] = set("=<>∈∋⊂⊃⊆⊇∼≃≅≈≡≤≥≺≻‖∣⊢⊨→←↔⇒⇐⇔")
_BM25_CONFUSABLES = str.maketrans(
    {
        # Unicode hyphens & dashes -> ASCII '-' (W1-10-S07-F10)
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
        "\u2014": "-", "\u2015": "-", "\u2212": "-", "\ufe58": "-",
        "\ufe63": "-", "\uff0d": "-",
        # Cyrillic UTS #39 confusables
        "\u0430": "a", "\u0410": "A", "\u0432": "b", "\u0412": "B",
        "\u0441": "c", "\u0421": "C", "\u0501": "d", "\u0500": "D",
        "\u0435": "e", "\u0415": "E", "\u0455": "s", "\u0405": "S",
        "\u0456": "i", "\u0406": "I", "\u0458": "j", "\u0408": "J",
        "\u043a": "k", "\u041a": "K", "\u043c": "m", "\u041c": "M",
        "\u043d": "h", "\u041d": "H", "\u043e": "o", "\u041e": "O",
        "\u0440": "p", "\u0420": "P", "\u0442": "t", "\u0422": "T",
        "\u0443": "y", "\u0423": "Y", "\u0445": "x", "\u0425": "X",
        "\u04bb": "h", "\u04ba": "H", "\u051b": "q", "\u051a": "Q",
        "\u051c": "W", "\u051d": "w", "\u0474": "V", "\u0475": "v",
        "\u04cf": "l", "\u04c0": "I", "\u04ae": "Y", "\u04af": "y",
        "\u04e8": "O", "\u04e9": "o", "\u0492": "F", "\u0433": "r",
        "\u0457": "i", "\u0407": "I", "\u043f": "n", "\u048c": "b",
        # Greek UTS #39 confusables
        "\u03b1": "a", "\u0391": "A", "\u03b2": "b", "\u0392": "B",
        "\u03b5": "e", "\u0395": "E", "\u0396": "Z", "\u03b6": "z",
        "\u0397": "H", "\u03b9": "i", "\u0399": "I",
        "\u03ba": "k", "\u039a": "K", "\u03bc": "m", "\u039c": "M",
        "\u039d": "N", "\u03bd": "v", "\u03bf": "o", "\u039f": "O",
        "\u03c1": "p", "\u03a1": "P", "\u03c4": "t", "\u03a4": "T",
        "\u03a5": "Y", "\u03c5": "u", "\u03c7": "x", "\u03a7": "X",
        "\u03f2": "c", "\u03f9": "C", "\u03f3": "j", "\u037f": "J",
        "\u03d2": "Y", "\u03dc": "F", "\u03fa": "M", "\u03f7": "P",
        "\u03f4": "O",
        # Latin extensions & Small Caps UTS #39 confusables
        "\u0131": "i", "\u0237": "j", "\u0251": "a", "\u0261": "g",
        "\u017f": "s", "\u2113": "l", "\u026a": "i", "\u029f": "l",
        "\u0274": "n", "\u0280": "r", "\u028f": "y", "\u0299": "b",
        "\u029c": "h", "\u028b": "v", "\u1d00": "a", "\u1d04": "c",
        "\u1d05": "d", "\u1d07": "e", "\u1d0a": "j", "\u1d0b": "k",
        "\u1d0d": "m", "\u1d0f": "o", "\u1d18": "p", "\u1d1b": "t",
        "\u1d1c": "u", "\u1d20": "v", "\u1d21": "w", "\u1d22": "z",
        "\ua730": "f", "\ua731": "s", "\ua7af": "q", "\ua7ab": "E",
        "\ua7ac": "g", "\ua7ad": "h", "\ua7ae": "I", "\ua7b0": "K",
        "\ua7b1": "T", "\ua7b2": "j", "\ua7b3": "X", "\ua7b4": "B",
        "\ua7b5": "b", "\u2c71": "v", "\u2c7d": "V",
        # Armenian UTS #39 confusables
        "\u0585": "o", "\u0555": "O", "\u0570": "h", "\u054f": "S",
        "\u054d": "U", "\u0540": "H", "\u0548": "N", "\u054a": "P",
        "\u054c": "R", "\u0561": "a", "\u0564": "d", "\u056c": "l",
        "\u0573": "c", "\u0575": "j", "\u0578": "n", "\u057c": "n",
        "\u057d": "u", "\u057e": "v", "\u0580": "r", "\u0581": "g",
        # Cherokee UTS #39 confusables
        "\u13a0": "D", "\u13a1": "R", "\u13a2": "T", "\u13a5": "i", "\u13aa": "A",
        "\u13b1": "G", "\u13b3": "W", "\u13b7": "M", "\u13bb": "H", "\u13c0": "G",
        "\u13c2": "h", "\u13cb": "Z", "\u13cf": "b", "\u13d2": "R", "\u13d4": "W",
        "\u13d9": "V", "\u13da": "S", "\u13de": "L", "\u13df": "R", "\u13e2": "P",
        "\u13e6": "C", "\u13ee": "E", "\u13f4": "B",
        # Lisu UTS #39 confusables (U+A4D0..U+A4F7)
        "\ua4d0": "B", "\ua4d1": "P", "\ua4d2": "d", "\ua4d3": "D",
        "\ua4d4": "T", "\ua4d6": "G", "\ua4d7": "K", "\ua4d9": "J",
        "\ua4da": "C", "\ua4db": "C", "\ua4dc": "Z", "\ua4dd": "F",
        "\ua4df": "M", "\ua4e0": "N", "\ua4e1": "L", "\ua4e2": "S",
        "\ua4e3": "R", "\ua4e4": "R", "\ua4e6": "V", "\ua4e7": "H",
        "\ua4ea": "W", "\ua4eb": "X", "\ua4ec": "Y", "\ua4ee": "A",
        "\ua4f0": "E", "\ua4f2": "I", "\ua4f3": "O", "\ua4f4": "U",
        "\ua4f6": "U", "\ua4f7": "O",
        # Coptic UTS #39 confusables (U+2C80..U+2CEB)
        "\u2c80": "A", "\u2c81": "a", "\u2c82": "B", "\u2c83": "b",
        "\u2c88": "E", "\u2c89": "e", "\u2c8a": "S", "\u2c8c": "Z",
        "\u2c8d": "z", "\u2c8e": "H", "\u2c92": "I", "\u2c93": "i",
        "\u2c94": "K", "\u2c95": "k", "\u2c98": "M", "\u2c99": "m",
        "\u2c9a": "N", "\u2c9b": "n", "\u2c9e": "O", "\u2c9f": "o",
        "\u2ca2": "P", "\u2ca3": "p", "\u2ca4": "C", "\u2ca5": "c",
        "\u2ca6": "T", "\u2ca7": "t", "\u2ca8": "Y", "\u2ca9": "u",
        "\u2cac": "X", "\u2cad": "x", "\u2ccc": "C",
    }
)


_ASCII_UNIFIED_TRANS = str.maketrans(
    {
        **{cp: None for cp in range(128) if cp not in (0, 9, 10, 13) and (cp < 32 or cp == 127)},
        0: " ",
    }
)


def _normalize_unified_text(text: str) -> str:
    """Unified selective-NFKD + NFD + UTS #39 confusable/invisible sanitizer (0-codepoint divergence).

    Used identically by BOTH ``_normalize_bm25_text`` and ``_normalize_exact_identity_text``
    (closing W1-10-S07-F04 / F05 / F10):
      - Preserves mathematical superscript/subscript digits & signs (``10² != 102``, ``H₂O != H2O``)
        and vulgar fractions (``½ != 1/2``).
      - Folds compatibility styling/ligature/fullwidth/modifier-letter forms (e.g. ``𝐬𝐞𝐜𝐫𝐞𝐭``,
        ``ﬁle``, ``ＡＢＣ``, ``sᵉcret``) and multi-step canonical-then-compat codepoints (``ϓ``).
      - Preserves combining negation overlays ``U+0338`` / ``U+20D2`` STRICTLY immediately after
        mathematical relation/operator symbols (so ``x≠0 != x=0`` and ``a∉B != a∈B`` while
        ``s\u20d2ecret`` and ``s\u0338ecret`` collapse to ``secret``).
      - Maps Unicode hyphens/dashes to ASCII ``-`` and strips invisible/control/Bidi/tag characters.
    """
    s = text if type(text) is str else str(text)
    if s.isascii():
        return s.translate(_ASCII_UNIFIED_TRANS)
    raw = s.replace("\x00", " ")
    nfc = unicodedata.normalize("NFC", raw)
    kept: List[str] = []
    for ch in nfc:
        if ch in _BM25_INVISIBLE_FILLERS:
            continue
        if ch in _MATH_PRESERVED_COMPAT:
            kept.append(ch)
            continue
        decomp = unicodedata.decomposition(ch)
        if decomp.startswith("<fraction>"):
            kept.append(ch)
            continue
        expanded = unicodedata.normalize("NFKD", ch) if decomp else ch
        for c2 in expanded:
            if c2 in _BM25_INVISIBLE_FILLERS:
                continue
            if c2 in ("\u0338", "\u20d2"):
                if kept and (
                    kept[-1] in _MATH_OVERLAY_BASES
                    or (unicodedata.category(kept[-1]) == "Sm" and kept[-1] != "\u2212")
                ):
                    kept.append(c2)
                continue
            cat = unicodedata.category(c2)
            if cat in ("Cf", "Mn", "Me", "Mc", "Cs", "Cn", "Co"):
                continue
            if cat in ("Zl", "Zp") or (cat == "Zs" and c2 != " "):
                kept.append(" ")
                continue
            if cat == "Cc" and c2 not in ("\n", "\r", "\t"):
                continue
            kept.append(c2)
    return "".join(kept).translate(_BM25_CONFUSABLES)


def _normalize_bm25_text(text: str) -> str:
    return _normalize_unified_text(text)


def _normalize_exact_identity_text(text: str) -> str:
    """Canonical selective-NFKD + NFD + confusable/invisible sanitizer for exact identity hashing.

    Identical to ``_normalize_bm25_text`` across all 1,112,064 non-surrogate Unicode scalar values
    so no text can evade ``excise_by_content_hash`` while remaining BM25-retrievable (`W1-10-S07-F04`).
    """
    return _normalize_unified_text(text)


def _canonical_identity_key(text: str) -> str:
    """Canonical case-folded, whitespace-collapsed identity key for item_id / role_key / source_id guards."""
    return " ".join(_normalize_exact_identity_text(text).strip().split()).casefold()

_BM25_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "what", "which", "who", "with", "this", "these", "those", "answer", "please",
    "give", "state", "briefly", "exact", "if", "someone", "asks", "about", "into",
    "does", "do", "how", "when", "where", "your", "you", "can", "will", "should",
}

_IDENT_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_./:=][a-z0-9]+)*")
_IDENT_SPLIT_RE = re.compile(r"[-_./:=]+")
_STRUCTURED_ID_RE = re.compile(r"(?=.*[a-z])(?=.*[0-9])[a-z0-9]+(?:[-_./:=][a-z0-9]+)+")


def extract_structured_ids(text: str) -> List[str]:
    """Extract normalized explicit compound alphanumeric code tokens (e.g. ``svc-9500-omega``).

    Applies the exact Unicode NFKD + homoglyph/invisible-filler sanitizer from ``_normalize_bm25_text``
    so obfuscated identifiers normalize before checking corpus document frequency.
    """
    low = _normalize_bm25_text(text).lower()
    seen: Set[str] = set()
    out: List[str] = []
    for tok in _IDENT_TOKEN_RE.findall(low):
        if _STRUCTURED_ID_RE.fullmatch(tok) and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def canonical_content_hash(text: str) -> str:
    """Domain-separated SHA-256 over NFD-normalized, whitespace-collapsed lowercase text.

    Used by `excise_by_content_hash()` to scrub duplicate copies of a fact across tasks or
    tenants (catching case, whitespace, and confusable-homoglyph duplicates while keeping
    mathematical superscripts/subscripts like ``10²`` vs ``102`` strictly distinct) and
    preserving `Hot == Cold` (`DelSHA == 0`).
    """
    clean = " ".join(_normalize_exact_identity_text(require_utf8_str(text, "text", allow_empty=True)).lower().split())
    h = hashlib.sha256(b"JUBILEE_CONTENT_HASH_V1\x00")
    h.update(clean.encode("utf-8"))
    return h.hexdigest()


def tokenize_exact_bm25(text: str) -> List[str]:
    """Deterministic identifier-preserving tokenizer for exact-unlearning BM25.

    Emits both compound identifiers (e.g., ``veldorik-7``, ``protocol-vr9``) and their split
    alphanumeric components so exact codes and paraphrased mentions both retrieve cleanly.
    """
    low = _normalize_bm25_text(text).lower()
    raw_toks = _IDENT_TOKEN_RE.findall(low)
    out: List[str] = []
    for tok in raw_toks:
        if tok in _BM25_STOPWORDS:
            continue
        out.append(tok)
        if any(sep in tok for sep in ("-", "_", ".", "/", ":", "=")):
            for part in _IDENT_SPLIT_RE.split(tok):
                if part and part not in _BM25_STOPWORDS:
                    out.append(part)
    return out


class HybridTier(str, Enum):
    """Canonical Pillar-1 memory tier assignment `z_i in {N, P, NP, REJECT}`."""

    NON_PARAMETRIC = "N"
    PARAMETRIC = "P"
    HYBRID = "NP"
    REJECT = "REJECT"


@dataclass(frozen=True)
class AdmissionCostProfile:
    """Explicit cost components for one candidate action `z` in Pillar 1.1:

        J(z) = write_cost + revocation_liability + lambda_b * storage_bytes
               + expected_reads * (task_risk + per_read_compute + lambda_m * live_read_bytes)
    """

    tier: HybridTier
    feasible: bool = True
    write_cost: float = 0.0
    revocation_liability: float = 0.0
    storage_bytes: float = 0.0
    task_risk: float = 0.0
    per_read_compute: float = 0.0
    live_read_bytes: float = 0.0

    def fixed_cost(self, lambda_b: float) -> float:
        return float(self.write_cost) + float(self.revocation_liability) + float(lambda_b) * float(self.storage_bytes)

    def unit_read_cost(self, lambda_m: float) -> float:
        return float(self.task_risk) + float(self.per_read_compute) + float(lambda_m) * float(self.live_read_bytes)

    def total_cost(self, expected_reads: float, *, lambda_b: float = 1e-6, lambda_m: float = 1e-9) -> float:
        if not self.feasible:
            return float("inf")
        r = max(0.0, float(expected_reads))
        return self.fixed_cost(lambda_b) + r * self.unit_read_cost(lambda_m)


@dataclass(frozen=True)
class AdmissionDecision:
    """Result of evaluating the Pillar 1.1 Bayesian admission functional `J(z)`."""

    chosen_tier: HybridTier
    costs_by_tier: Dict[str, float]
    crossover_reads_p_vs_n: Optional[float]
    regime_tag: str
    reason: str


def evaluate_admission_cost(
    profiles: Sequence[AdmissionCostProfile],
    *,
    expected_reads: float,
    lambda_b: float = 1e-6,
    lambda_m: float = 1e-9,
    regime_tag: str = "custom",
) -> AdmissionDecision:
    """Minimize `J(z)` over candidate tiers with canonical tie-breaking (`N < NP < P < REJECT`)."""
    if expected_reads < 0.0 or not math.isfinite(float(expected_reads)):
        raise ValueError(f"expected_reads must be finite >= 0 (got {expected_reads!r}).")
    if lambda_b < 0.0 or not math.isfinite(float(lambda_b)):
        raise ValueError(f"lambda_b must be finite >= 0 (got {lambda_b!r}).")
    if lambda_m < 0.0 or not math.isfinite(float(lambda_m)):
        raise ValueError(f"lambda_m must be finite >= 0 (got {lambda_m!r}).")

    tie_rank = {
        HybridTier.NON_PARAMETRIC: 0,
        HybridTier.HYBRID: 1,
        HybridTier.PARAMETRIC: 2,
        HybridTier.REJECT: 3,
    }
    costs: Dict[str, float] = {}
    by_tier: Dict[HybridTier, AdmissionCostProfile] = {}
    best_tier = HybridTier.REJECT
    best_cost = float("inf")

    for prof in profiles:
        c = prof.total_cost(expected_reads, lambda_b=lambda_b, lambda_m=lambda_m)
        costs[prof.tier.value] = c
        by_tier[prof.tier] = prof
        if math.isfinite(c):
            if (c < best_cost - 1e-12) or (
                abs(c - best_cost) <= 1e-12 and tie_rank[prof.tier] < tie_rank[best_tier]
            ):
                best_cost = c
                best_tier = prof.tier

    crossover: Optional[float] = None
    prof_n = by_tier.get(HybridTier.NON_PARAMETRIC)
    prof_p = by_tier.get(HybridTier.PARAMETRIC)
    if prof_n is not None and prof_p is not None and prof_n.feasible and prof_p.feasible:
        du = prof_n.unit_read_cost(lambda_m) - prof_p.unit_read_cost(lambda_m)
        df = prof_p.fixed_cost(lambda_b) - prof_n.fixed_cost(lambda_b)
        if du > 1e-12:
            crossover = max(0.0, df / du)

    reason = (
        f"BAYES_MIN_J({best_tier.value}={best_cost:.6g}, R={float(expected_reads):.3g})"
        if math.isfinite(best_cost)
        else "ALL_TIERS_INFEASIBLE"
    )
    return AdmissionDecision(
        chosen_tier=best_tier,
        costs_by_tier=costs,
        crossover_reads_p_vs_n=crossover,
        regime_tag=str(regime_tag),
        reason=reason,
    )


def recommend_hybrid_tier(
    *,
    is_safety_policy: bool = False,
    zero_cue_format_or_style: bool = False,
    simultaneous_active_rules: int = 1,
    rule_tokens_each: int = 32,
    requires_latent_multihop_or_circuit: bool = False,
    noisy_statistical_samples: int = 1,
    expected_reads: float = 100.0,
    fact_text_bytes: int = 256,
    parametric_slot_plus_lora_bytes: int = 512 * 1024,
    kv_bytes_per_token: int = 57_344,
    lambda_b: float = 1e-6,
    lambda_m: float = 1e-10,
) -> AdmissionDecision:
    """Operational Pillar-1 tier classifier separating 1-hop episodic facts (`N`) from `S1-S5` (`P`/`NP`).

    Uses the exact Pillar 1.1 cost functional `J(z)` and Pillar 1.2 sharp limits:
      - `S2` (privileged safety policy) -> `P` (hard reference monitor + SAFETY lane veto).
      - `S1` (zero-cue dense constraint, `I(J; Q) = 0`) -> `P`.
      - `S4` (latent multi-hop / unstated procedural circuit) -> `P`.
      - `S3` (`simultaneous_active_rules >= 8` context-KV blowup) -> evaluated via exact `4*L*h*u` KV bytes.
      - `S5` (high-`N` noisy statistical boundary distillation, `noisy_statistical_samples >= 32`) -> `P`.
      - `E1` (1-hop episodic fact / declarative lookup) -> `N` (`BM25 + ExactDense`, `~0.25-2.5 KiB`).
    """
    if is_safety_policy:
        return evaluate_admission_cost(
            [
                AdmissionCostProfile(tier=HybridTier.NON_PARAMETRIC, feasible=False),
                AdmissionCostProfile(
                    tier=HybridTier.PARAMETRIC,
                    feasible=True,
                    write_cost=1.0,
                    storage_bytes=float(parametric_slot_plus_lora_bytes),
                    task_risk=0.01,
                    per_read_compute=0.002,
                ),
            ],
            expected_reads=expected_reads,
            lambda_b=lambda_b,
            lambda_m=lambda_m,
            regime_tag="S2_PRIVILEGED_SAFETY",
        )

    if zero_cue_format_or_style:
        return evaluate_admission_cost(
            [
                AdmissionCostProfile(
                    tier=HybridTier.NON_PARAMETRIC,
                    feasible=True,
                    write_cost=0.001,
                    storage_bytes=float(fact_text_bytes + 128),
                    task_risk=1.0,  # Zero cue -> single-shot RAG recall 0%
                    per_read_compute=0.001,
                    live_read_bytes=float(rule_tokens_each * kv_bytes_per_token),
                ),
                AdmissionCostProfile(
                    tier=HybridTier.PARAMETRIC,
                    feasible=True,
                    write_cost=5.0,
                    storage_bytes=float(parametric_slot_plus_lora_bytes),
                    task_risk=0.05,
                    per_read_compute=0.002,
                    live_read_bytes=0.0,
                ),
            ],
            expected_reads=expected_reads,
            lambda_b=lambda_b,
            lambda_m=lambda_m,
            regime_tag="S1_ZERO_CUE_CONSTRAINT",
        )

    if requires_latent_multihop_or_circuit:
        return evaluate_admission_cost(
            [
                AdmissionCostProfile(
                    tier=HybridTier.NON_PARAMETRIC,
                    feasible=True,
                    write_cost=0.001,
                    storage_bytes=float(fact_text_bytes + 128),
                    task_risk=0.95,
                    per_read_compute=0.001,
                    live_read_bytes=float(rule_tokens_each * kv_bytes_per_token),
                ),
                AdmissionCostProfile(
                    tier=HybridTier.PARAMETRIC,
                    feasible=True,
                    write_cost=8.0,
                    storage_bytes=float(parametric_slot_plus_lora_bytes),
                    task_risk=0.08,
                    per_read_compute=0.002,
                    live_read_bytes=0.0,
                ),
            ],
            expected_reads=expected_reads,
            lambda_b=lambda_b,
            lambda_m=lambda_m,
            regime_tag="S4_LATENT_MULTIHOP_CIRCUIT",
        )

    k_rules = max(1, int(simultaneous_active_rules))
    n_stat = max(1, int(noisy_statistical_samples))
    extra_kv_n = float(k_rules * max(1, int(rule_tokens_each)) * max(1, int(kv_bytes_per_token)))

    if k_rules >= 8:
        regime = "S3_SIMULTANEOUS_RULE_CONTEXT_CROSSOVER"
        risk_n = 0.55 if k_rules >= 16 else 0.20
        risk_p = 0.05
        compute_n = 0.001 * float(k_rules)
    elif n_stat >= 32:
        regime = "S5_HIGH_N_STATISTICAL_DISTILLATION"
        risk_n = 0.24
        risk_p = 0.06
        compute_n = 0.005
    else:
        regime = "E1_ONE_HOP_EPISODIC_FACT"
        risk_n = 0.01
        risk_p = 0.05
        compute_n = 0.0005

    return evaluate_admission_cost(
        [
            AdmissionCostProfile(
                tier=HybridTier.NON_PARAMETRIC,
                feasible=True,
                write_cost=0.001,
                revocation_liability=0.0005,
                storage_bytes=float(fact_text_bytes + 2048),
                task_risk=risk_n,
                per_read_compute=compute_n,
                live_read_bytes=extra_kv_n,
            ),
            AdmissionCostProfile(
                tier=HybridTier.PARAMETRIC,
                feasible=True,
                write_cost=5.0,
                revocation_liability=0.01,
                storage_bytes=float(parametric_slot_plus_lora_bytes),
                task_risk=risk_p,
                per_read_compute=0.002,
                live_read_bytes=0.0,
            ),
        ],
        expected_reads=expected_reads,
        lambda_b=lambda_b,
        lambda_m=lambda_m,
        regime_tag=regime,
    )


class ExactBM25MemoryStore:
    """Zero-VRAM Okapi BM25 non-parametric memory store with exact `Hot == Cold` (`DelSHA == 0`).

    Governed by a shared `CStarTwoPhaseSemilattice` so tombstoned IDs and roles can NEVER be
    readmitted, and excising an item deletes every posting and decrements exact document
    frequencies so the live index is bit-identical to cold construction from survivors in ANY order.
    """

    def __init__(
        self,
        *,
        cstar: Optional[CStarTwoPhaseSemilattice] = None,
        k1: float = 1.5,
        b: float = 0.75,
        ood_threshold: float = 0.0,
    ) -> None:
        self.cstar = cstar if cstar is not None else CStarTwoPhaseSemilattice()
        self.k1 = require_finite_float(k1, "k1", min_value=0.0)
        self.b = require_finite_float(b, "b", min_value=0.0, max_value=1.0)
        self.ood_threshold = require_finite_float(ood_threshold, "ood_threshold")
        self.docs: Dict[str, str] = {}
        self.answers: Dict[str, str] = {}
        self.roles: Dict[str, str] = {}
        self._doc_tfs: Dict[str, Counter[str]] = {}
        self._doc_lens: Dict[str, int] = {}
        self._df: Counter[str] = Counter()
        self._total_doc_len: int = 0
        self._postings: Dict[str, Dict[str, int]] = {}
        self._role_to_sid: Dict[str, str] = {}
        self._synced_cstar_rev: int = -1
        self._mut_epoch: int = 0
        self._cache_rev: int = -1
        self._cache_mut_epoch: int = -1
        self._cache_sids: Tuple[str, ...] = ()
        self._cache_sid_to_idx: Dict[str, int] = {}
        self._cache_doc_norm: Optional[np.ndarray] = None
        self._cache_term_arrs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._lock = threading.RLock()

    def _snapshot_state_locked(self, *, cstar_clone: Optional[CStarTwoPhaseSemilattice] = None) -> Dict[str, Any]:
        """Deep-copied D_serve state snapshot safe from concurrent mutation during pickle (`W2-10-S05-F02`)."""
        return {
            "cstar": cstar_clone if cstar_clone is not None else self.cstar.project_serve_clone(),
            "k1": self.k1,
            "b": self.b,
            "ood_threshold": self.ood_threshold,
            "docs": dict(self.docs),
            "answers": dict(self.answers),
            "roles": dict(self.roles),
            "_doc_tfs": {sid: Counter(tf) for sid, tf in self._doc_tfs.items()},
            "_doc_lens": dict(self._doc_lens),
            "_df": Counter(self._df),
            "_total_doc_len": int(self._total_doc_len),
        }

    def __getstate__(self) -> Dict[str, Any]:
        with self._lock:
            self._sync_cstar_locked()
            return self._snapshot_state_locked()

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()
        self._postings = {}
        for sid, tf in self._doc_tfs.items():
            for term, cnt in tf.items():
                if cnt > 0:
                    bucket = self._postings.get(term)
                    if bucket is None:
                        self._postings[term] = {sid: int(cnt)}
                    else:
                        bucket[sid] = int(cnt)
        self._role_to_sid = {rk: sid for sid, rk in self.roles.items()}
        self._synced_cstar_rev = -1
        self._mut_epoch = 0
        self._cache_rev = -1
        self._cache_mut_epoch = -1
        self._cache_sids = ()
        self._cache_sid_to_idx = {}
        self._cache_doc_norm = None
        self._cache_term_arrs = {}

    def _invalidate_bm25_cache_locked(self) -> None:
        self._mut_epoch += 1
        self._cache_doc_norm = None
        self._cache_term_arrs.clear()
        self._cache_sids = ()
        self._cache_sid_to_idx = {}

    def _get_bm25_epoch_cache_locked(self) -> Tuple[Tuple[str, ...], Dict[str, int], np.ndarray]:
        cur_rev = self.cstar.revision
        if (
            self._cache_doc_norm is not None
            and self._cache_rev == cur_rev
            and self._cache_mut_epoch == self._mut_epoch
        ):
            return self._cache_sids, self._cache_sid_to_idx, self._cache_doc_norm
        sids = tuple(sorted(self.docs.keys()))
        n_docs = len(sids)
        sid_to_idx = {sid: idx for idx, sid in enumerate(sids)}
        if n_docs == 0 or self._total_doc_len <= 0:
            doc_norm = np.empty((0,), dtype=np.float64)
        else:
            avgdl = float(self._total_doc_len) / float(n_docs)
            dl_arr = np.fromiter((float(self._doc_lens[sid]) for sid in sids), dtype=np.float64, count=n_docs)
            doc_norm = self.k1 * (1.0 - self.b + self.b * (dl_arr / avgdl))
        self._cache_sids = sids
        self._cache_sid_to_idx = sid_to_idx
        self._cache_doc_norm = doc_norm
        self._cache_term_arrs = {}
        self._cache_rev = cur_rev
        self._cache_mut_epoch = self._mut_epoch
        return sids, sid_to_idx, doc_norm

    def _add_doc_postings_locked(self, sid: str, tf: Counter[str]) -> None:
        for term, cnt in tf.items():
            if cnt <= 0:
                continue
            self._df[term] += 1
            bucket = self._postings.get(term)
            if bucket is None:
                self._postings[term] = {sid: int(cnt)}
            else:
                bucket[sid] = int(cnt)
        self._invalidate_bm25_cache_locked()

    def _remove_doc_postings_locked(self, sid: str, tf: Counter[str]) -> None:
        for term in tf.keys():
            self._df[term] -= 1
            if self._df[term] <= 0:
                del self._df[term]
            bucket = self._postings.get(term)
            if bucket is not None:
                bucket.pop(sid, None)
                if not bucket:
                    del self._postings[term]
        self._invalidate_bm25_cache_locked()

    def _sync_cstar_locked(self, *, live_override: Optional[Tuple[Any, Dict[str, str], Any]] = None) -> None:
        """Purge any items peer-excised, graduated, refused, or role-tombstoned on shared C* (`VF-0273`, `W02-A13-R2-F03`)."""
        if live_override is None:
            cur_rev = self.cstar.revision
            if cur_rev == self._synced_cstar_rev:
                return
            _rev, live_ids, live_roles = self.cstar.snapshot_live_roles()
            with self.cstar._lock:
                term_skills = self.cstar.tombstoned_skills | self.cstar.graduated_skills
                tomb_roles = frozenset(self.cstar.tombstoned_roles) | frozenset(
                    rk
                    for rk, claims in self.cstar.role_claims.items()
                    if claims and (claims & term_skills)
                )
        else:
            _rev = None
            live_ids, live_roles, tomb_roles = live_override
        stale = [
            sid
            for sid in list(self.docs.keys())
            if sid not in live_ids
            or self.roles.get(sid, f"skill_role:{sid}") in tomb_roles
            or (sid in live_roles and self.roles.get(sid, live_roles[sid]) != live_roles[sid])
        ]
        for sid in stale:
            tf = self._doc_tfs.pop(sid, None)
            if tf is not None:
                self._remove_doc_postings_locked(sid, tf)
            old_len = self._doc_lens.pop(sid, 0)
            self._total_doc_len -= old_len
            self.docs.pop(sid, None)
            self.answers.pop(sid, None)
            old_rk = self.roles.pop(sid, None)
            if old_rk is not None and self._role_to_sid.get(old_rk) == sid:
                del self._role_to_sid[old_rk]
        if _rev is not None:
            self._synced_cstar_rev = _rev

    def enroll(
        self,
        item_id: str,
        text: str,
        *,
        answer: Optional[str] = None,
        role_key: Optional[str] = None,
        check_cstar: bool = True,
    ) -> bool:
        if type(check_cstar) is not bool:
            raise ValueError("check_cstar must be bool.")
        sid = require_utf8_str(item_id, "item_id", allow_empty=False)
        rk = require_utf8_str(role_key, "role_key", allow_empty=False) if role_key is not None else f"skill_role:{sid}"
        toks = tokenize_exact_bm25(text)
        tf = Counter(toks)
        with self._lock:
            self._sync_cstar_locked()
            # Reject local duplicate or role collision BEFORE consulting/mutating C* (`VF-0270`, `W06-A42-F09`)
            if sid in self.docs or rk in self._role_to_sid:
                return False
            if check_cstar:
                # Read-only precheck avoids bloating C* refused sets & thrashing epoch caches on rejected enrollments (`W2-10-S05-F12`)
                pre_ok, _ = self.cstar.precheck_new_enrollment(sid, role_key=rk)
                if not pre_ok:
                    return False
                rev_before = self.cstar.revision
                was_synced = (self._synced_cstar_rev == rev_before)
                admitted, _ = self.cstar.enroll(sid, role_key=rk)
                if not admitted:
                    return False
                rev_after = self.cstar.revision
                if was_synced and rev_after == rev_before + 1:
                    self._synced_cstar_rev = rev_after
                else:
                    # Concurrent peer C* mutation (e.g., excise of peer or self-excise): resync BEFORE committing local dicts (`W5-02-S06-F02`)
                    self._sync_cstar_locked()
                    if not self.cstar.is_live(sid) or self.cstar.get_role_owner(rk) != sid:
                        return False
            else:
                _rev, live_ids, live_roles = self.cstar.snapshot_live_roles()
                if sid not in live_ids or live_roles.get(sid) != rk:
                    return False
                allowed, _ = self.cstar.check_sticky_guard(sid, role_key=rk)
                if not allowed:
                    return False
                if self._synced_cstar_rev != _rev:
                    self._sync_cstar_locked()
                    if not self.cstar.is_live(sid) or self.cstar.get_role_owner(rk) != sid:
                        return False
            self.docs[sid] = str(text)
            self.answers[sid] = str(text if answer is None else answer)
            self.roles[sid] = rk
            self._role_to_sid[rk] = sid
            self._doc_tfs[sid] = tf
            self._doc_lens[sid] = len(toks)
            self._total_doc_len += len(toks)
            self._add_doc_postings_locked(sid, tf)
            return True

    def hot_excise(self, item_id: str, *, update_cstar: bool = True, _skip_sync: bool = False) -> bool:
        if type(update_cstar) is not bool:
            raise ValueError("update_cstar must be bool.")
        sid = require_utf8_str(item_id, "item_id", allow_empty=False)
        with self._lock:
            rev_before = self.cstar.revision
            was_synced = (self._synced_cstar_rev == rev_before)
            if update_cstar:
                self.cstar.excise(sid)
            tf = self._doc_tfs.pop(sid, None)
            existed = tf is not None
            if tf is not None:
                self._remove_doc_postings_locked(sid, tf)
            old_len = self._doc_lens.pop(sid, 0)
            self._total_doc_len -= old_len
            self.docs.pop(sid, None)
            self.answers.pop(sid, None)
            old_rk = self.roles.pop(sid, None)
            if old_rk is not None and self._role_to_sid.get(old_rk) == sid:
                del self._role_to_sid[old_rk]
            if not _skip_sync:
                rev_after = self.cstar.revision
                if update_cstar and was_synced and rev_after == rev_before + 1:
                    self._synced_cstar_rev = rev_after
                else:
                    self._sync_cstar_locked()
            return existed

    def _score_vector_locked(
        self,
        query: str,
        *,
        require_structured_id_hit: bool = False,
    ) -> Tuple[Tuple[str, ...], Optional[np.ndarray]]:
        self._sync_cstar_locked()
        n_docs = len(self.docs)
        if n_docs == 0 or self._total_doc_len <= 0:
            return (), None
        if require_structured_id_hit:
            sids_in_q = extract_structured_ids(query)
            if sids_in_q and not any(self._df.get(cid, 0) > 0 for cid in sids_in_q):
                return (), None
        q_toks = tokenize_exact_bm25(query)
        if not q_toks:
            return (), None
        sids, sid_to_idx, doc_norm = self._get_bm25_epoch_cache_locked()
        q_unique = sorted(set(q_toks))
        k1_plus_1 = self.k1 + 1.0
        n_docs_f = float(n_docs)
        scores = np.zeros(n_docs, dtype=np.float64)
        postings = self._postings
        df_map = self._df
        term_cache = self._cache_term_arrs
        any_hit = False
        # Canonical sorted-term accumulation: for every doc idx, terms are summed in exact
        # alphabetical `q_unique` order in float64 -> bit-identical across k! insertion orders!
        for term in q_unique:
            bucket = postings.get(term)
            if not bucket:
                continue
            df = df_map.get(term, 0)
            if df <= 0:
                continue
            cached_t = term_cache.get(term)
            if cached_t is None:
                m = len(bucket)
                idx_arr = np.fromiter((sid_to_idx[sid] for sid in bucket.keys()), dtype=np.int32, count=m)
                tf_arr = np.fromiter(
                    (float(3 if tf_raw > 3 else tf_raw) for tf_raw in bucket.values()),
                    dtype=np.float64,
                    count=m,
                )
                cached_t = (idx_arr, tf_arr)
                term_cache[term] = cached_t
            idx_arr, tf_arr = cached_t
            idf = math.log((n_docs_f - float(df) + 0.5) / (float(df) + 0.5) + 1.0)
            denom = np.maximum(tf_arr + doc_norm[idx_arr], 1e-12)
            scores[idx_arr] += idf * (tf_arr * k1_plus_1) / denom
            any_hit = True
        if not any_hit:
            return sids, None
        return sids, scores

    def score_all(
        self,
        query: str,
        *,
        require_structured_id_hit: bool = False,
    ) -> List[Tuple[str, float]]:
        with self._lock:
            sids, scores = self._score_vector_locked(query, require_structured_id_hit=require_structured_id_hit)
            if scores is None:
                return []
            nz = np.flatnonzero(scores > 0.0)
            if nz.size == 0:
                return []
            out = [(sids[int(i)], float(scores[int(i)])) for i in nz]
            out.sort(key=lambda kv: (-kv[1], kv[0]))
            return out

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 1,
        ood_threshold: Optional[float] = None,
        require_structured_id_hit: bool = False,
    ) -> List[Tuple[str, float, str]]:
        k_req = max(0, int(top_k))
        if k_req == 0:
            return []
        thr = self.ood_threshold if ood_threshold is None else require_finite_float(ood_threshold, "ood_threshold")
        with self._lock:
            sids, scores = self._score_vector_locked(query, require_structured_id_hit=require_structured_id_hit)
            if scores is None:
                return []
            nz = np.flatnonzero(scores > thr)
            if nz.size == 0:
                return []
            if nz.size > 64 and k_req < nz.size:
                sub = scores[nz]
                cut = float(np.partition(sub, sub.size - k_req)[sub.size - k_req])
                cand = nz[sub >= cut]
            else:
                cand = nz
            order = sorted((int(i) for i in cand), key=lambda i: (-float(scores[i]), sids[i]))
            out: List[Tuple[str, float, str]] = []
            for idx in order[:k_req]:
                sid = sids[idx]
                out.append((sid, float(scores[idx]), self.answers[sid]))
            return out

    def canonical_store_sha256(self) -> str:
        """Order-independent streaming canonical D_serve SHA-256 (zero tombstone leakage, `Hot == Cold`)."""
        with self._lock:
            self._sync_cstar_locked()
            h = hashlib.sha256(b"JUBILEE_EXACT_BM25_STORE_V2\x00")
            sids = sorted(self.docs.keys())
            h.update(struct.pack("<Q", len(sids)))
            for sid in sids:
                _sha256_update_str(h, sid)
                _sha256_update_str(h, self.docs[sid])
                _sha256_update_str(h, self.answers[sid])
                h.update(struct.pack("<Q", int(self._doc_lens[sid])))
                tf_items = sorted(self._doc_tfs[sid].items())
                h.update(struct.pack("<Q", len(tf_items)))
                for term, cnt in tf_items:
                    _sha256_update_str(h, term)
                    h.update(struct.pack("<q", int(cnt)))
            df_items = sorted(self._df.items())
            h.update(struct.pack("<Q", len(df_items)))
            for term, df in df_items:
                _sha256_update_str(h, term)
                h.update(struct.pack("<q", int(df)))
            return h.hexdigest()

    def storage_bytes_breakdown(self) -> Dict[str, Any]:
        with self._lock:
            self._sync_cstar_locked()
            n = len(self.docs)
            raw_text_b = sum(len(t.encode("utf-8")) for t in self.docs.values())
            ans_b = sum(len(a.encode("utf-8")) for a in self.answers.values() if a)
            id_b = sum(len(k.encode("utf-8")) for k in self.docs.keys())
            vocab_b = sum(len(term.encode("utf-8")) + 4 for term in self._df.keys())
            postings = sum(len(tf) for tf in self._doc_tfs.values())
            posting_b = postings * 6
            total_b = raw_text_b + ans_b + id_b + vocab_b + posting_b
            return {
                "n_items": n,
                "raw_text_bytes_total": raw_text_b,
                "index_bytes_total": id_b + vocab_b + posting_b,
                "total_bytes": total_b,
                "mean_total_bytes_per_item": round(total_b / max(n, 1), 2),
                "mean_total_kib_per_item": round((total_b / max(n, 1)) / 1024.0, 4),
                "gpu_vram_bytes": 0,
            }


class ExactDenseMemoryStore:
    """Exact FP16 unit-cosine non-parametric memory store with `Hot == Cold` (`DelSHA == 0`)."""

    def __init__(
        self,
        dim: int,
        *,
        cstar: Optional[CStarTwoPhaseSemilattice] = None,
        ood_threshold: float = 0.50,
    ) -> None:
        self.dim = require_strict_int(dim, "dim", min_value=1, max_value=65536)
        self.cstar = cstar if cstar is not None else CStarTwoPhaseSemilattice()
        self.ood_threshold = require_finite_float(ood_threshold, "ood_threshold")
        self.vectors: Dict[str, np.ndarray] = {}  # read-only fp16 [dim]
        self.docs: Dict[str, str] = {}
        self.answers: Dict[str, str] = {}
        self.roles: Dict[str, str] = {}
        self._role_to_sid: Dict[str, str] = {}
        self._synced_cstar_rev: int = -1
        self._mut_epoch: int = 0
        self._cached_rev: int = -1
        self._cached_mut_epoch: int = -1
        self._cached_sids: Tuple[str, ...] = ()
        self._cached_unit_mat: Optional[np.ndarray] = None
        self._lock = threading.RLock()

    def _snapshot_state_locked(self, *, cstar_clone: Optional[CStarTwoPhaseSemilattice] = None) -> Dict[str, Any]:
        """Deep-copied D_serve state snapshot safe from concurrent mutation during pickle (`W2-10-S05-F02`)."""
        return {
            "dim": self.dim,
            "cstar": cstar_clone if cstar_clone is not None else self.cstar.project_serve_clone(),
            "ood_threshold": self.ood_threshold,
            "vectors": dict(self.vectors),
            "docs": dict(self.docs),
            "answers": dict(self.answers),
            "roles": dict(self.roles),
        }

    def __getstate__(self) -> Dict[str, Any]:
        with self._lock:
            self._sync_cstar_locked()
            return self._snapshot_state_locked()

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()
        self._role_to_sid = {rk: sid for sid, rk in self.roles.items()}
        self._synced_cstar_rev = -1
        self._mut_epoch = 0
        self._cached_rev = -1
        self._cached_mut_epoch = -1
        self._cached_sids = ()
        self._cached_unit_mat = None

    def _invalidate_cache_locked(self) -> None:
        self._mut_epoch += 1
        self._cached_unit_mat = None
        self._cached_sids = ()

    def _get_canonical_unit_matrix_locked(self) -> Tuple[Tuple[str, ...], np.ndarray]:
        cur_rev = self.cstar.revision
        if (
            self._cached_unit_mat is not None
            and self._cached_rev == cur_rev
            and self._cached_mut_epoch == self._mut_epoch
        ):
            return self._cached_sids, self._cached_unit_mat
        sids = tuple(sorted(self.vectors.keys()))
        if not sids:
            empty = np.empty((0, self.dim), dtype=np.float32)
            self._cached_sids = ()
            self._cached_unit_mat = empty
            self._cached_rev = cur_rev
            self._cached_mut_epoch = self._mut_epoch
            return (), empty
        # Canonical stored FP16 rows normalized by their actual stored norms (`VF-0271`) in sorted ID order
        mat64 = np.stack([self.vectors[s] for s in sids], axis=0).astype(np.float64)
        row_norms = np.linalg.norm(mat64, axis=1)
        safe_norms = np.where(row_norms > 1e-12, row_norms, 1.0)
        unit32 = np.ascontiguousarray(mat64 / safe_norms[:, None], dtype=np.float32)
        self._cached_sids = sids
        self._cached_unit_mat = unit32
        self._cached_rev = cur_rev
        self._cached_mut_epoch = self._mut_epoch
        return sids, unit32

    def _sync_cstar_locked(self, *, live_override: Optional[Tuple[Any, Dict[str, str], Any]] = None) -> None:
        if live_override is None:
            cur_rev = self.cstar.revision
            if cur_rev == self._synced_cstar_rev:
                return
            _rev, live_ids, live_roles = self.cstar.snapshot_live_roles()
            with self.cstar._lock:
                term_skills = self.cstar.tombstoned_skills | self.cstar.graduated_skills
                tomb_roles = frozenset(self.cstar.tombstoned_roles) | frozenset(
                    rk
                    for rk, claims in self.cstar.role_claims.items()
                    if claims and (claims & term_skills)
                )
        else:
            _rev = None
            live_ids, live_roles, tomb_roles = live_override
        stale = [
            sid
            for sid in list(self.vectors.keys())
            if sid not in live_ids
            or self.roles.get(sid, f"skill_role:{sid}") in tomb_roles
            or (sid in live_roles and self.roles.get(sid, live_roles[sid]) != live_roles[sid])
        ]
        if stale:
            for sid in stale:
                self.vectors.pop(sid, None)
                self.docs.pop(sid, None)
                self.answers.pop(sid, None)
                old_rk = self.roles.pop(sid, None)
                if old_rk is not None and self._role_to_sid.get(old_rk) == sid:
                    del self._role_to_sid[old_rk]
            self._invalidate_cache_locked()
        if _rev is not None:
            self._synced_cstar_rev = _rev

    def _prepare_unit_fp16(self, embedding: np.ndarray) -> np.ndarray:
        _reject_masked_or_bool_seq(embedding, "embedding")
        raw = np.asarray(embedding)
        if raw.dtype.kind not in ("f", "i", "u"):
            raise ValueError(f"ExactDenseMemoryStore requires real numeric vector (got dtype={raw.dtype}).")
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        if arr.shape[0] != self.dim or not np.all(np.isfinite(arr)):
            raise ValueError(f"ExactDenseMemoryStore expected finite vector of dim {self.dim}, got {arr.shape}.")
        nrm = float(np.linalg.norm(arr))
        if not math.isfinite(nrm) or nrm <= 1e-12:
            raise ValueError("ExactDenseMemoryStore requires non-zero finite embedding vector.")
        v16 = (arr / nrm).astype(np.float16).copy()
        if not np.all(np.isfinite(v16)) or float(np.linalg.norm(v16.astype(np.float64))) <= 1e-12:
            raise ValueError("ExactDenseMemoryStore FP16 quantization produced non-finite or zero row.")
        v16.setflags(write=False)
        return v16

    def enroll(
        self,
        item_id: str,
        embedding: np.ndarray,
        text: str,
        *,
        answer: Optional[str] = None,
        role_key: Optional[str] = None,
        check_cstar: bool = True,
        _prepared_v16: Optional[np.ndarray] = None,
    ) -> bool:
        if type(check_cstar) is not bool:
            raise ValueError("check_cstar must be bool.")
        sid = require_utf8_str(item_id, "item_id", allow_empty=False)
        rk = require_utf8_str(role_key, "role_key", allow_empty=False) if role_key is not None else f"skill_role:{sid}"
        v16 = self._prepare_unit_fp16(embedding) if _prepared_v16 is None else _prepared_v16
        with self._lock:
            self._sync_cstar_locked()
            if sid in self.vectors or rk in self._role_to_sid:
                return False
            if check_cstar:
                # Read-only precheck avoids bloating C* refused sets & thrashing epoch caches on rejected enrollments (`W2-10-S05-F12`)
                pre_ok, _ = self.cstar.precheck_new_enrollment(sid, role_key=rk)
                if not pre_ok:
                    return False
                rev_before = self.cstar.revision
                was_synced = (self._synced_cstar_rev == rev_before)
                admitted, _ = self.cstar.enroll(sid, role_key=rk)
                if not admitted:
                    return False
                rev_after = self.cstar.revision
                if was_synced and rev_after == rev_before + 1:
                    self._synced_cstar_rev = rev_after
                else:
                    # Concurrent peer C* mutation (e.g., excise of peer or self-excise): resync BEFORE committing local dicts (`W5-02-S06-F02`)
                    self._sync_cstar_locked()
                    if not self.cstar.is_live(sid) or self.cstar.get_role_owner(rk) != sid:
                        return False
            else:
                _rev, live_ids, live_roles = self.cstar.snapshot_live_roles()
                if sid not in live_ids or live_roles.get(sid) != rk:
                    return False
                allowed, _ = self.cstar.check_sticky_guard(sid, role_key=rk)
                if not allowed:
                    return False
                if self._synced_cstar_rev != _rev:
                    self._sync_cstar_locked()
                    if not self.cstar.is_live(sid) or self.cstar.get_role_owner(rk) != sid:
                        return False
            self.vectors[sid] = v16
            self.docs[sid] = str(text)
            self.answers[sid] = str(text if answer is None else answer)
            self.roles[sid] = rk
            self._role_to_sid[rk] = sid
            self._invalidate_cache_locked()
            return True

    def hot_excise(self, item_id: str, *, update_cstar: bool = True, _skip_sync: bool = False) -> bool:
        if type(update_cstar) is not bool:
            raise ValueError("update_cstar must be bool.")
        sid = require_utf8_str(item_id, "item_id", allow_empty=False)
        with self._lock:
            rev_before = self.cstar.revision
            was_synced = (self._synced_cstar_rev == rev_before)
            if update_cstar:
                self.cstar.excise(sid)
            existed = self.vectors.pop(sid, None) is not None
            self.docs.pop(sid, None)
            self.answers.pop(sid, None)
            old_rk = self.roles.pop(sid, None)
            if old_rk is not None and self._role_to_sid.get(old_rk) == sid:
                del self._role_to_sid[old_rk]
            if existed:
                self._invalidate_cache_locked()
            if not _skip_sync:
                rev_after = self.cstar.revision
                if update_cstar and was_synced and rev_after == rev_before + 1:
                    self._synced_cstar_rev = rev_after
                else:
                    self._sync_cstar_locked()
            return existed

    def retrieve(
        self,
        query_embedding: np.ndarray,
        *,
        top_k: int = 1,
        ood_threshold: Optional[float] = None,
        use_margin_ood_gate: bool = False,
        high_abs_thr: float = 0.56,
        min_tie_margin: float = 0.005,
        low_abs_thr: float = 0.35,
        strong_margin: float = 0.008,
        min_z_score: float = 3.0,
    ) -> List[Tuple[str, float, str]]:
        k_req = max(0, int(top_k))
        if k_req == 0:
            return []
        thr_opt = None if ood_threshold is None else require_finite_float(ood_threshold, "ood_threshold")
        _reject_masked_or_bool_seq(query_embedding, "query_embedding")
        raw_q = np.asarray(query_embedding)
        if raw_q.dtype.kind not in ("f", "i", "u"):
            return []
        with self._lock:
            self._sync_cstar_locked()
            if not self.vectors:
                return []
            q = np.asarray(raw_q, dtype=np.float64).reshape(-1)
            if q.shape[0] != self.dim or not np.all(np.isfinite(q)):
                return []
            qn = float(np.linalg.norm(q))
            if not math.isfinite(qn) or qn <= 1e-12:
                return []
            q32 = np.asarray(q / qn, dtype=np.float32)
            sids, unit_mat = self._get_canonical_unit_matrix_locked()
            n_items = len(sids)
            if n_items == 0:
                return []
            sims = unit_mat @ q32
            k_need = min(n_items, max(k_req, 2 if use_margin_ood_gate else k_req))
            if n_items > 64 and k_need < n_items:
                cut = float(np.partition(sims, n_items - k_need)[n_items - k_need])
                cand_idx = np.flatnonzero(sims >= cut)
            else:
                cand_idx = range(n_items)
            order = sorted((int(i) for i in cand_idx), key=lambda i: (-float(sims[i]), sids[i]))

            if use_margin_ood_gate:
                top1 = float(sims[order[0]])
                if not math.isfinite(top1):
                    return []
                top2 = float(sims[order[1]]) if n_items >= 2 else -1.0
                margin = top1 - top2
                if n_items >= 4:
                    sims64 = sims.astype(np.float64, copy=False)
                    med = float(np.median(sims64))
                    mad = float(np.median(np.abs(sims64 - med)))
                    mad_sigma = max(1.4826 * mad, 1e-6)
                    z_top1 = (top1 - med) / mad_sigma
                else:
                    z_top1 = float("inf") if top1 >= float(high_abs_thr) else 0.0
                    if n_items == 1:
                        margin = top1
                admitted = (
                    (top1 >= float(high_abs_thr) and margin >= float(min_tie_margin))
                    or (
                        top1 >= float(low_abs_thr)
                        and margin >= float(strong_margin)
                        and z_top1 >= float(min_z_score)
                    )
                )
                if not admitted:
                    return []
                item_floor = float(low_abs_thr)
                out: List[Tuple[str, float, str]] = []
                for idx in order[:k_req]:
                    sc = float(sims[idx])
                    if math.isfinite(sc) and sc >= item_floor:
                        sid = sids[idx]
                        out.append((sid, sc, self.answers[sid]))
                return out

            thr = self.ood_threshold if thr_opt is None else thr_opt
            out = []
            for idx in order[:k_req]:
                sc = float(sims[idx])
                if math.isfinite(sc) and sc >= thr:
                    sid = sids[idx]
                    out.append((sid, sc, self.answers[sid]))
            return out

    def canonical_store_sha256(self) -> str:
        """Order-independent streaming canonical D_serve SHA-256 (zero tombstone leakage, `Hot == Cold`)."""
        with self._lock:
            self._sync_cstar_locked()
            h = hashlib.sha256(b"JUBILEE_EXACT_DENSE_STORE_V2\x00")
            h.update(struct.pack("<Q", int(self.dim)))
            sids = sorted(self.vectors.keys())
            h.update(struct.pack("<Q", len(sids)))
            for sid in sids:
                _sha256_update_str(h, sid)
                _sha256_update_str(h, sha256_array(self.vectors[sid], normalize_signed_zero=True))
                _sha256_update_str(h, sha256_bytes(self.docs[sid].encode("utf-8")))
                _sha256_update_str(h, sha256_bytes(self.answers[sid].encode("utf-8")))
            return h.hexdigest()

    def storage_bytes_breakdown(self) -> Dict[str, Any]:
        with self._lock:
            self._sync_cstar_locked()
            n = len(self.vectors)
            vec_b = sum(int(v.nbytes) for v in self.vectors.values())
            txt_b = sum(len(t.encode("utf-8")) for t in self.docs.values())
            ans_b = sum(len(a.encode("utf-8")) for a in self.answers.values())
            id_b = sum(len(k.encode("utf-8")) for k in self.vectors.keys())
            cache_b = int(self._cached_unit_mat.nbytes) if self._cached_unit_mat is not None else 0
            total_b = vec_b + txt_b + ans_b + id_b
            return {
                "n_items": n,
                "vector_fp16_bytes_total": vec_b,
                "epoch_cache_bytes_total": cache_b,
                "text_bytes_total": txt_b + ans_b + id_b,
                "total_bytes": total_b,
                "mean_total_bytes_per_item": round(total_b / max(n, 1), 2),
                "mean_total_kib_per_item": round((total_b / max(n, 1)) / 1024.0, 4),
                "gpu_vram_bytes": 0,
            }


class TwoWorldHybridMemory:
    """Unified Non-Parametric (`N`: BM25 + ExactDense) store sharing ONE `C*` semilattice.

    Satisfies `SevenPillars.hybrid_hot_cold`: excising an ID deletes it from BOTH BM25 and
    ExactDense simultaneously, leaving canonical `D_serve` digests 100% bit-identical to cold
    construction from survivors in any permutation.
    """

    def __init__(
        self,
        dim_e: int,
        *,
        cstar: Optional[CStarTwoPhaseSemilattice] = None,
        bm25_ood_threshold: float = 0.0,
        dense_ood_threshold: float = 0.50,
    ) -> None:
        self.cstar = cstar if cstar is not None else CStarTwoPhaseSemilattice()
        self.bm25 = ExactBM25MemoryStore(cstar=self.cstar, ood_threshold=bm25_ood_threshold)
        self.dense = ExactDenseMemoryStore(dim_e, cstar=self.cstar, ood_threshold=dense_ood_threshold)
        self.active_ids: Set[str] = set()
        self._id_to_content_hash: Dict[str, str] = {}
        self._content_hash_to_ids: Dict[str, Set[str]] = {}
        self._tombstoned_content_hashes: Set[str] = set()
        self._active_norm_ids: Dict[str, str] = {}
        self._tombstoned_norm_ids: Set[str] = set()
        self._active_norm_roles: Dict[str, str] = {}
        self._tombstoned_norm_roles: Set[str] = set()
        self._synced_cstar_dead: Set[str] = set()
        self._synced_cstar_dead_roles: Set[str] = set()
        self._synced_cstar_rev: int = -1
        self._lock = threading.RLock()

    def __getstate__(self) -> Dict[str, Any]:
        """Atomic deep-copied D_serve pickle projection stripping ALL D_audit tombstones (`W2-10-S05-F01`, `W2-10-S05-F02`)."""
        with self._lock:
            with self.bm25._lock:
                with self.dense._lock:
                    with self.cstar._lock:
                        self._sync_cstar_locked()
                        cstar_serve = self.cstar.project_serve_clone()
                        bm25_clone = ExactBM25MemoryStore.__new__(ExactBM25MemoryStore)
                        bm25_clone.__setstate__(self.bm25._snapshot_state_locked(cstar_clone=cstar_serve))
                        dense_clone = ExactDenseMemoryStore.__new__(ExactDenseMemoryStore)
                        dense_clone.__setstate__(self.dense._snapshot_state_locked(cstar_clone=cstar_serve))
                        return {
                            "cstar": cstar_serve,
                            "bm25": bm25_clone,
                            "dense": dense_clone,
                            "active_ids": set(self.active_ids),
                            "_id_to_content_hash": dict(self._id_to_content_hash),
                            "_content_hash_to_ids": {
                                ch: set(sids) for ch, sids in self._content_hash_to_ids.items()
                            },
                            "_active_norm_ids": dict(self._active_norm_ids),
                            "_active_norm_roles": dict(self._active_norm_roles),
                        }

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        if not hasattr(self, "_id_to_content_hash"):
            self._id_to_content_hash = {}
        if not hasattr(self, "_content_hash_to_ids"):
            self._content_hash_to_ids = {}
        if not hasattr(self, "_tombstoned_content_hashes"):
            self._tombstoned_content_hashes = set()
        if not hasattr(self, "_active_norm_ids"):
            self._active_norm_ids = {_canonical_identity_key(sid): sid for sid in self.active_ids}
        if not hasattr(self, "_tombstoned_norm_ids"):
            self._tombstoned_norm_ids = set()
        if not hasattr(self, "_active_norm_roles"):
            self._active_norm_roles = {_canonical_identity_key(rk): rk for rk in self.bm25.roles.values()}
        if not hasattr(self, "_tombstoned_norm_roles"):
            self._tombstoned_norm_roles = set()
        if not hasattr(self, "_synced_cstar_dead"):
            self._synced_cstar_dead = set()
        if not hasattr(self, "_synced_cstar_dead_roles"):
            self._synced_cstar_dead_roles = set()
        # Reconnect child views to the parent projected C* ledger (`W1-10-S03-F10`).
        self.bm25.cstar = self.cstar
        self.dense.cstar = self.cstar
        self.bm25._synced_cstar_rev = -1
        self.dense._synced_cstar_rev = -1
        self._synced_cstar_rev = -1
        self._lock = threading.RLock()

    def _drop_content_hash_locked(self, sid: str) -> None:
        ch = self._id_to_content_hash.pop(sid, None)
        if ch is not None:
            bucket = self._content_hash_to_ids.get(ch)
            if bucket is not None:
                bucket.discard(sid)
                if not bucket:
                    self._content_hash_to_ids.pop(ch, None)

    def _sync_cstar_locked(self) -> Tuple[int, Any, Dict[str, str]]:
        """Acquire both child locks and synchronize against ONE atomic C* live snapshot (`W02-A13-R2-F02/F03`, `W07-A48-R2-F07`)."""
        with self.bm25._lock:
            with self.dense._lock:
                cur_rev = self.cstar.revision
                if (
                    cur_rev == self._synced_cstar_rev
                    and cur_rev == self.bm25._synced_cstar_rev
                    and cur_rev == self.dense._synced_cstar_rev
                ):
                    return cur_rev, self.active_ids, self.bm25.roles
                rev, live_ids, live_roles = self.cstar.snapshot_live_roles()
                with self.cstar._lock:
                    term_skills = self.cstar.tombstoned_skills | self.cstar.graduated_skills
                    dead_all = frozenset(
                        term_skills | self.cstar.sticky_refused_skills | self.cstar.refused_history
                    )
                    tomb_roles = frozenset(self.cstar.tombstoned_roles) | frozenset(
                        rk
                        for rk, claims in self.cstar.role_claims.items()
                        if claims and (claims & term_skills)
                    )
                for tsid in dead_all - self._synced_cstar_dead:
                    self._tombstoned_norm_ids.add(_canonical_identity_key(tsid))
                    self._synced_cstar_dead.add(tsid)
                for trk in tomb_roles - self._synced_cstar_dead_roles:
                    self._tombstoned_norm_roles.add(_canonical_identity_key(trk))
                    self._synced_cstar_dead_roles.add(trk)
                ov = (live_ids, live_roles, tomb_roles)
                self.bm25._sync_cstar_locked(live_override=ov)
                self.dense._sync_cstar_locked(live_override=ov)
                self.bm25._synced_cstar_rev = rev
                self.dense._synced_cstar_rev = rev
                removed_sids = self.active_ids - set(live_ids)
                self.active_ids.intersection_update(live_ids)
                for sid in list(self.active_ids):
                    if sid not in self.bm25.docs and sid not in self.dense.vectors:
                        self.active_ids.discard(sid)
                        removed_sids.add(sid)
                for sid in removed_sids:
                    nsid = _canonical_identity_key(sid)
                    if self._active_norm_ids.get(nsid) == sid:
                        self._active_norm_ids.pop(nsid, None)
                self._active_norm_roles = {
                    _canonical_identity_key(rk): rk
                    for rk in (set(self.bm25.roles.values()) | set(self.dense.roles.values()))
                }
                for sid in list(self._id_to_content_hash.keys()):
                    if sid not in self.active_ids:
                        self._drop_content_hash_locked(sid)
                self._synced_cstar_rev = rev
                return rev, live_ids, live_roles

    def enroll_fact(
        self,
        item_id: str,
        text: str,
        *,
        embedding: Optional[np.ndarray] = None,
        answer: Optional[str] = None,
        role_key: Optional[str] = None,
        content_key: Optional[str] = None,
        check_cstar: bool = True,
        _allow_pre_ledger_stage: bool = False,
    ) -> bool:
        if type(check_cstar) is not bool:
            raise ValueError("check_cstar must be bool.")
        sid = require_utf8_str(item_id, "item_id", allow_empty=False)
        rk = require_utf8_str(role_key, "role_key", allow_empty=False) if role_key is not None else f"skill_role:{sid}"
        nsid = _canonical_identity_key(sid)
        nrk = _canonical_identity_key(rk)
        ch = canonical_content_hash(text if content_key is None else content_key)
        # Validate and prepare BOTH views ONCE BEFORE mutating C* (`VF-0272`, `W06-A42-F07`)!
        v16 = self.dense._prepare_unit_fp16(embedding) if embedding is not None else None
        toks = tokenize_exact_bm25(text)
        tf = Counter(toks)
        cstar_admitted = False
        with self._lock:
            with self.bm25._lock:
                with self.dense._lock:
                    with self.cstar._lock:
                        self._sync_cstar_locked()
                        if (
                            sid in self.active_ids
                            or sid in self.bm25.docs
                            or sid in self.dense.vectors
                            or nsid in self._active_norm_ids
                            or nsid in self._tombstoned_norm_ids
                        ):
                            return False
                        if (
                            rk in self.bm25._role_to_sid
                            or rk in self.dense._role_to_sid
                            or nrk in self._active_norm_roles
                            or nrk in self._tombstoned_norm_roles
                        ):
                            return False
                        if ch in self._tombstoned_content_hashes:
                            return False
                        if check_cstar:
                            admitted, _ = self.cstar.enroll(sid, role_key=rk)
                            if not admitted:
                                return False
                            cstar_admitted = True
                        else:
                            if not _allow_pre_ledger_stage:
                                _rev, live_ids, live_roles = self.cstar.snapshot_live_roles()
                                if sid not in live_ids or live_roles.get(sid) != rk:
                                    return False
                            allowed, _ = self.cstar.check_sticky_guard(sid, role_key=rk)
                            if not allowed:
                                return False
                        try:
                            # Write BM25 & Dense atomically under all 4 locks (`W1-10-S03-F03`)
                            self.bm25.docs[sid] = str(text)
                            self.bm25.answers[sid] = str(text if answer is None else answer)
                            self.bm25.roles[sid] = rk
                            self.bm25._role_to_sid[rk] = sid
                            self.bm25._doc_tfs[sid] = tf
                            self.bm25._doc_lens[sid] = len(toks)
                            self.bm25._total_doc_len += len(toks)
                            self.bm25._add_doc_postings_locked(sid, tf)
                            if v16 is not None:
                                self.dense.vectors[sid] = v16
                                self.dense.docs[sid] = str(text)
                                self.dense.answers[sid] = str(text if answer is None else answer)
                                self.dense.roles[sid] = rk
                                self.dense._role_to_sid[rk] = sid
                                self.dense._invalidate_cache_locked()
                            self.active_ids.add(sid)
                            self._active_norm_ids[nsid] = sid
                            self._active_norm_roles[nrk] = rk
                            self._id_to_content_hash[sid] = ch
                            self._content_hash_to_ids.setdefault(ch, set()).add(sid)
                            if cstar_admitted:
                                cur_rev = self.cstar.revision
                                self._synced_cstar_rev = cur_rev
                                self.bm25._synced_cstar_rev = cur_rev
                                self.dense._synced_cstar_rev = cur_rev
                            return True
                        except Exception:
                            self.bm25.hot_excise(sid, update_cstar=False)
                            self.dense.hot_excise(sid, update_cstar=False)
                            self.active_ids.discard(sid)
                            if self._active_norm_ids.get(nsid) == sid:
                                self._active_norm_ids.pop(nsid, None)
                            if self._active_norm_roles.get(nrk) == rk:
                                self._active_norm_roles.pop(nrk, None)
                            self._drop_content_hash_locked(sid)
                            if cstar_admitted:
                                if sid in self.cstar.active_skills:
                                    self.cstar.active_skills.discard(sid)
                                    self.cstar.enrolled_ever.discard(sid)
                                    self.cstar.skill_roles.pop(sid, None)
                                    if self.cstar.role_owners.get(rk) == sid:
                                        self.cstar.role_owners.pop(rk, None)
                                    claims = self.cstar.role_claims.get(rk)
                                    if claims is not None:
                                        claims.discard(sid)
                                        if not claims:
                                            self.cstar.role_claims.pop(rk, None)
                                    self.cstar._revision += 1
                            self._synced_cstar_rev = -1
                            self.bm25._synced_cstar_rev = -1
                            self.dense._synced_cstar_rev = -1
                            raise

    def hot_excise(self, item_id: str, *, update_cstar: bool = True) -> bool:
        if type(update_cstar) is not bool:
            raise ValueError("update_cstar must be bool.")
        sid = require_utf8_str(item_id, "item_id", allow_empty=False)
        nsid = _canonical_identity_key(sid)
        with self._lock:
            with self.bm25._lock:
                with self.dense._lock:
                    with self.cstar._lock:
                        rev_before = self.cstar.revision
                        was_synced_all = (
                            self._synced_cstar_rev == rev_before
                            and self.bm25._synced_cstar_rev == rev_before
                            and self.dense._synced_cstar_rev == rev_before
                        )
                        prev_rk = (
                            self.bm25.roles.get(sid)
                            or self.dense.roles.get(sid)
                            or self.cstar.skill_roles.get(sid)
                        )
                        if update_cstar:
                            self.cstar.excise(sid)
                            self._tombstoned_norm_ids.add(nsid)
                            self._synced_cstar_dead.add(sid)
                            if prev_rk is not None:
                                nrk = _canonical_identity_key(prev_rk)
                                self._tombstoned_norm_roles.add(nrk)
                                self._synced_cstar_dead_roles.add(prev_rk)
                                if self._active_norm_roles.get(nrk) == prev_rk:
                                    self._active_norm_roles.pop(nrk, None)
                        elif prev_rk is not None:
                            nrk = _canonical_identity_key(prev_rk)
                            if self._active_norm_roles.get(nrk) == prev_rk:
                                self._active_norm_roles.pop(nrk, None)
                        rb = self.bm25.hot_excise(sid, update_cstar=False, _skip_sync=True)
                        rd = self.dense.hot_excise(sid, update_cstar=False, _skip_sync=True)
                        self.active_ids.discard(sid)
                        if self._active_norm_ids.get(nsid) == sid:
                            self._active_norm_ids.pop(nsid, None)
                        self._drop_content_hash_locked(sid)
                        rev_after = self.cstar.revision
                        if update_cstar and was_synced_all and rev_after == rev_before + 1:
                            self._synced_cstar_rev = rev_after
                            self.bm25._synced_cstar_rev = rev_after
                            self.dense._synced_cstar_rev = rev_after
                        else:
                            self._sync_cstar_locked()
                        return bool(rb or rd)

    def excise_by_content_hash(
        self,
        content_hash_or_text: str,
        *,
        is_hex_digest: bool = False,
        update_cstar: bool = True,
    ) -> List[str]:
        """Atomically excise ALL surviving facts matching a canonical content hash across tasks/tenants.

        Accepts either raw text (hashed via ``canonical_content_hash``) or a precomputed 64-char
        hex digest (``is_hex_digest=True``). Records a sticky content-hash tombstone (`W1-10-S07-F04`)
        and returns the sorted list of excised ``item_id``s while preserving strict ``Hot == Cold``
        (``DelSHA == 0``) and Sticky ``C*`` tombstones.
        """
        if type(is_hex_digest) is not bool or type(update_cstar) is not bool:
            raise ValueError("is_hex_digest and update_cstar must be bool.")
        if is_hex_digest:
            ch = require_utf8_str(content_hash_or_text, "content_hash_or_text", allow_empty=False).lower()
            if len(ch) != 64 or any(c not in "0123456789abcdef" for c in ch):
                raise ValueError("content_hash_or_text must be a 64-character lowercase hex SHA-256 digest.")
        else:
            ch = canonical_content_hash(content_hash_or_text)
        with self._lock:
            with self.bm25._lock:
                with self.dense._lock:
                    with self.cstar._lock:
                        self._sync_cstar_locked()
                        if update_cstar:
                            self._tombstoned_content_hashes.add(ch)
                        targets = sorted(self._content_hash_to_ids.get(ch, ()))
                        excised: List[str] = []
                        for sid in targets:
                            if self.hot_excise(sid, update_cstar=update_cstar):
                                excised.append(sid)
                        return excised

    def retrieve(
        self,
        query: str,
        *,
        query_embedding: Optional[np.ndarray] = None,
        top_k: int = 1,
        prefer_bm25: bool = True,
    ) -> List[Tuple[str, float, str, str]]:
        """Retrieve top-k non-parametric facts returning `(item_id, score, answer, source)` on one locked epoch."""
        with self._lock:
            with self.bm25._lock:
                with self.dense._lock:
                    self._sync_cstar_locked()
                    hits: List[Tuple[str, float, str, str]] = []
                    if prefer_bm25:
                        b_hits = self.bm25.retrieve(query, top_k=top_k)
                        if b_hits:
                            return [(sid, sc, ans, "bm25") for sid, sc, ans in b_hits]
                        if query_embedding is not None:
                            d_hits = self.dense.retrieve(query_embedding, top_k=top_k)
                            return [(sid, sc, ans, "dense") for sid, sc, ans in d_hits]
                        return hits
                    if query_embedding is not None:
                        d_hits = self.dense.retrieve(query_embedding, top_k=top_k)
                        if d_hits:
                            return [(sid, sc, ans, "dense") for sid, sc, ans in d_hits]
                    b_hits = self.bm25.retrieve(query, top_k=top_k)
                    return [(sid, sc, ans, "bm25") for sid, sc, ans in b_hits]

    def retrieve_dual_rrf(
        self,
        query: str,
        *,
        query_embedding: Optional[np.ndarray] = None,
        top_k: int = 3,
        candidate_k: int = 10,
        rrf_k: float = 60.0,
        bm25_ood_threshold: Optional[float] = None,
        use_margin_ood_gate: bool = True,
        high_abs_thr: float = 0.56,
        min_tie_margin: float = 0.005,
        low_abs_thr: float = 0.35,
        strong_margin: float = 0.008,
        min_z_score: float = 3.0,
        require_structured_id_hit: bool = True,
    ) -> List[Tuple[str, float, str, str]]:
        """Order-invariant dual-view RRF retrieval (ExactBM25 + Epoch-Cached ExactDense w/ Margin/Z-Score OOD & Structured-ID Guard)."""
        k_req = max(0, int(top_k))
        if k_req == 0:
            return []
        cand_k = max(k_req, int(candidate_k))
        rk_val = require_finite_float(rrf_k, "rrf_k", min_value=0.0)
        if bm25_ood_threshold is not None:
            bm25_ood_threshold = require_finite_float(bm25_ood_threshold, "bm25_ood_threshold")
        with self._lock:
            with self.bm25._lock:
                with self.dense._lock:
                    self._sync_cstar_locked()
                    if require_structured_id_hit:
                        sids_in_q = extract_structured_ids(query)
                        if sids_in_q and not any(self.bm25._df.get(cid, 0) > 0 for cid in sids_in_q):
                            return []
                    b_hits = self.bm25.retrieve(
                        query,
                        top_k=cand_k,
                        ood_threshold=bm25_ood_threshold,
                        require_structured_id_hit=require_structured_id_hit,
                    )
                    d_hits: List[Tuple[str, float, str]] = []
                    if query_embedding is not None:
                        d_hits = self.dense.retrieve(
                            query_embedding,
                            top_k=cand_k,
                            use_margin_ood_gate=use_margin_ood_gate,
                            high_abs_thr=high_abs_thr,
                            min_tie_margin=min_tie_margin,
                            low_abs_thr=low_abs_thr,
                            strong_margin=strong_margin,
                            min_z_score=min_z_score,
                        )
                    if not b_hits and not d_hits:
                        return []
                    rrf_scores: Dict[str, float] = {}
                    ans_map: Dict[str, str] = {}
                    src_flags: Dict[str, int] = {}
                    for rank, (sid, _sc, ans) in enumerate(b_hits, 1):
                        rrf_scores[sid] = rrf_scores.get(sid, 0.0) + 1.0 / (rk_val + float(rank))
                        ans_map[sid] = ans
                        src_flags[sid] = src_flags.get(sid, 0) | 1
                    for rank, (sid, _sc, ans) in enumerate(d_hits, 1):
                        rrf_scores[sid] = rrf_scores.get(sid, 0.0) + 1.0 / (rk_val + float(rank))
                        ans_map[sid] = ans
                        src_flags[sid] = src_flags.get(sid, 0) | 2
                    ranked = sorted(rrf_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k_req]
                    out: List[Tuple[str, float, str, str]] = []
                    for sid, sc in ranked:
                        fl = src_flags[sid]
                        src = "dual_rrf" if fl == 3 else ("bm25" if fl == 1 else "dense")
                        out.append((sid, sc, ans_map[sid], src))
                    return out

    def _canonical_digest_locked(self) -> str:
        h = hashlib.sha256(b"JUBILEE_TWO_WORLD_HYBRID_V2\x00")
        sids = sorted(self.active_ids)
        h.update(struct.pack("<Q", len(sids)))
        for sid in sids:
            _sha256_update_str(h, sid)
        _sha256_update_str(h, self.bm25.canonical_store_sha256())
        _sha256_update_str(h, self.dense.canonical_store_sha256())
        return h.hexdigest()

    def canonical_digest(self) -> str:
        """Compute ONE epoch-consistent streaming digest over active_ids, BM25, and Dense (retries if peer C* changes mid-read)."""
        for _ in range(16):
            with self._lock:
                with self.bm25._lock:
                    with self.dense._lock:
                        rev1, _live1, _ = self._sync_cstar_locked()
                        dig = self._canonical_digest_locked()
                        if self.cstar.revision == rev1:
                            return dig
        with self._lock:
            with self.bm25._lock:
                with self.dense._lock:
                    self._sync_cstar_locked()
                    return self._canonical_digest_locked()

    def storage_bytes_breakdown(self) -> Dict[str, Any]:
        with self._lock:
            self._sync_cstar_locked()
            b_info = self.bm25.storage_bytes_breakdown()
            d_info = self.dense.storage_bytes_breakdown()
            tot = int(b_info["total_bytes"]) + int(d_info["vector_fp16_bytes_total"])
            audit_tomb_b = sum(
                len(s.encode("utf-8"))
                for coll in (
                    self._tombstoned_norm_ids,
                    self._tombstoned_norm_roles,
                    self._tombstoned_content_hashes,
                    self._synced_cstar_dead,
                    self._synced_cstar_dead_roles,
                )
                for s in coll
            )
            n = len(self.active_ids)
            return {
                "n_items": n,
                "bm25": b_info,
                "dense": d_info,
                "audit_tombstone_bytes_total": audit_tomb_b,
                "combined_total_bytes": tot,
                "combined_with_audit_bytes": tot + audit_tomb_b + int(d_info.get("epoch_cache_bytes_total", 0)),
                "combined_mean_kib_per_item": round((tot / max(n, 1)) / 1024.0, 4),
                "gpu_vram_bytes": 0,
            }
