"""Single-writer Loom admission, audit-only signed receipts and exact source excision."""
from __future__ import annotations

import copy
import heapq
import hmac
import json
import secrets
from dataclasses import dataclass, fields, is_dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from threading import RLock
from typing import Any, Mapping, Sequence

from . import portico_cell as pc
from ._ed25519 import ed25519_public_key, ed25519_sign, ed25519_verify
from .audit_ledger import (
    AtomicWALStore,
    DELTA_MAGIC,
    ExternalAnchorBackend,
    RootCredential,
    _canonical_dir_key,
    loads_strict_json,
)
from .bitemporal_ood_v5 import BitemporalFactRecord, BitemporalSupersessionStore, _canonical_bitemporal_key
from .hybrid_memory import TwoWorldHybridMemory, _canonical_identity_key
from .loom_adapters import SynchronizedFrame, audit_signed_network
from .loom_v1 import (
    IntervalBound,
    JubileeLoom,
    LoomVerdict,
    PLATFORM_PINS,
    _check,
    _ratio,
    current_platform_key,
    platform_pins,
)
from .splice_radix import NativeSpliceTree

POINT = "VERIFIED_POINT"
INTERVAL = "UNDER_IDENTIFIED_INTERVAL"
BLOCK = "CONTRADICTION_BLOCKED"
_BIGINT_TAG = "__jubilee_bigint_hex__"


def _is_valid_encoded_bigint(x: Mapping[Any, Any]) -> bool:
    if len(x) != 1 or _BIGINT_TAG not in x:
        return False
    raw = x[_BIGINT_TAG]
    if type(raw) is not str:
        return False
    try:
        val = int(raw, 16)
    except ValueError:
        return False
    return val.bit_length() > 14000 and hex(val) == raw


def _json(x, *, allow_encoded_bigint: bool = False):
    if is_dataclass(x):
        return {f.name: _json(getattr(x, f.name), allow_encoded_bigint=allow_encoded_bigint) for f in fields(x)}
    if isinstance(x, Fraction):
        return [_json(x.numerator, allow_encoded_bigint=allow_encoded_bigint),
                _json(x.denominator, allow_encoded_bigint=allow_encoded_bigint)]
    if isinstance(x, (list, tuple)):
        return [_json(v, allow_encoded_bigint=allow_encoded_bigint) for v in x]
    if isinstance(x, Mapping) and all(type(k) is str for k in x):
        if _BIGINT_TAG in x:
            if allow_encoded_bigint and _is_valid_encoded_bigint(x):
                return {_BIGINT_TAG: x[_BIGINT_TAG]}
            raise ValueError("reserved bigint tag in evidence mapping")
        return {k: _json(v, allow_encoded_bigint=allow_encoded_bigint) for k, v in x.items()}
    if type(x) is int and x.bit_length() > 14000:
        return {_BIGINT_TAG: hex(x)}
    if type(x) is str:
        try:
            x.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("invalid UTF-8 string (lone surrogate)") from exc
        return x
    if x is None or type(x) in (bool, int):
        return x
    raise ValueError("unsupported evidence type")


def _require_utf8_text(value: Any, label: str) -> str:
    _check(type(value) is str and bool(value.strip()), f"{label} must be a non-empty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} must be valid UTF-8 (no lone surrogates)") from exc
    return value


def canonical(obj: Any) -> bytes:
    return json.dumps(_json(obj, allow_encoded_bigint=False), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _canonical_encoded(obj: Any) -> bytes:
    """Canonical JSON encoder accepting already-encoded >14000-bit integer tags on internal receipts/WAL frames (`W2-05-S07-F02`)."""
    return json.dumps(_json(obj, allow_encoded_bigint=True), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _hash(obj: Any) -> str:
    return sha256(canonical(obj)).hexdigest()


def _hash_encoded(obj: Any) -> str:
    return sha256(_canonical_encoded(obj)).hexdigest()


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def _active_pins(platform_key: str | None = None) -> dict[str, tuple[int, str]]:
    return dict(platform_pins(platform_key))


def _active_pins_digest_bytes(platform_key: str | None = None) -> bytes:
    return sha256(canonical(_active_pins(platform_key))).digest()


def _policy(pub: bytes, *, platform_key: str | None = None) -> pc.Policy:
    return pc.Policy(sha256(b"Loom cell" + pub).digest()[:16], _active_pins_digest_bytes(platform_key), 1)


def _decode_int(v: Any) -> int:
    if type(v) is int:
        return v
    if isinstance(v, Mapping) and len(v) == 1:
        if _BIGINT_TAG in v:
            return int(v[_BIGINT_TAG], 16)
        if "signed_hex" in v:
            return int(v["signed_hex"], 16)
    raise ValueError("invalid encoded integer")


def _decode_frac(v: Any) -> int | Fraction:
    if type(v) is int:
        return v
    if isinstance(v, Mapping) and len(v) == 1 and (_BIGINT_TAG in v or "signed_hex" in v):
        return _decode_int(v)
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return Fraction(_decode_int(v[0]), _decode_int(v[1]))
    raise ValueError("invalid encoded interval endpoint")


def _to_tuple(obj: Any) -> Any:
    if isinstance(obj, list):
        return tuple(_to_tuple(v) for v in obj)
    if isinstance(obj, Mapping):
        if len(obj) == 1 and (_BIGINT_TAG in obj or "signed_hex" in obj):
            return _decode_int(obj)
        return {k: _to_tuple(v) for k, v in obj.items()}
    return obj


def _receipt_from_json(record: Mapping[str, Any]) -> LoomReceipt:
    vd = record["verdict"]
    iv_raw = vd.get("interval")
    iv = None
    if iv_raw is not None:
        if isinstance(iv_raw, Mapping):
            lo_raw, hi_raw = iv_raw["lower"], iv_raw["upper"]
        else:
            lo_raw, hi_raw = iv_raw
        iv = IntervalBound(_decode_frac(lo_raw), _decode_frac(hi_raw))
    verdict = LoomVerdict(
        status=str(vd["status"]),
        interval=iv,
        next_experiment=vd.get("next_experiment"),
        certificate=_to_tuple(vd.get("certificate", ())),
    )
    return LoomReceipt(
        claim_id=str(record["claim_id"]),
        source_id=str(record["source_id"]),
        content_hash=str(record["content_hash"]),
        loom_witness_sha256=str(record["loom_witness_sha256"]),
        memory_root=str(record["memory_root"]),
        verdict=verdict,
        public_key=str(record["public_key"]),
        signature=str(record["signature"]),
    )


def _key(sid: str) -> bytes:
    return sha256(b"Loom claim\0" + sid.encode()).digest()[:16]


def _head(head: pc.Head) -> list:
    return [head.seq, head.live.hex(), head.dead.hex()]


def _read_head(data) -> pc.Head:
    seq, live, dead = data
    return pc.Head(seq, bytes.fromhex(live), bytes.fromhex(dead))


@dataclass(frozen=True, slots=True)
class LoomReceipt:
    claim_id: str
    source_id: str
    content_hash: str
    loom_witness_sha256: str
    memory_root: str
    verdict: LoomVerdict
    public_key: str
    signature: str

    @property
    def status(self) -> str:
        return self.verdict.status

    def verify(self, public_key: bytes) -> bool:
        return _verify_receipt(_json(self), public_key)


def _verify_receipt(record: dict, pub: bytes) -> bool:
    try:
        unsigned = dict(record)
        sig = bytes.fromhex(unsigned.pop("signature"))
        return unsigned["public_key"] == pub.hex() and ed25519_verify(
            pub, b"Jubilee Loom admission v1\0" + _canonical_encoded(unsigned), sig)
    except (ValueError, TypeError, KeyError, AttributeError):
        return False


def verify_deletion_bundle(bundle: Mapping, public_key: bytes, *,
                           expected_before: str | None = None, expected_after: str | None = None,
                           expected_wal_id: str | None = None,
                           expected_wal_dir_sha256: str | None = None,
                           expected_region_id: str | None = None,
                           expected_cone_mask: int | None = None,
                           expected_platform_key: str | None = None,
                           allow_authorized_abort: bool = False) -> bool:
    """Verify detached signatures, obstruction (or authorized abort scope), key binding,
    regional/WAL identity bindings, and every chained PORTICO transition.
    Pin public_key externally. Optional expected roots/WAL/region/platform pins anchor the bundle to a local history.
    Cross-ISA verification resolves the signer's pinned platform_key (or verifies legacy v1 bundles consistently
    against a single pinned ISA in PLATFORM_PINS) without depending on the verifier host ISA (`W3-06-S07-F02`).
    """
    try:
        body = dict(bundle)
        sig = bytes.fromhex(body.pop("signature"))
        if not ed25519_verify(public_key, b"Jubilee Loom deletion v1\0" + _canonical_encoded(body), sig):
            return False
        if expected_wal_id is not None and body.get("wal_id") != expected_wal_id:
            return False
        if expected_wal_dir_sha256 is not None and body.get("wal_dir_sha256") != expected_wal_dir_sha256:
            return False
        if expected_region_id is not None and body.get("region_id") != expected_region_id:
            return False
        if expected_cone_mask is not None and body.get("cone_mask") != expected_cone_mask:
            return False
        if expected_platform_key is not None:
            if type(expected_platform_key) is not str or expected_platform_key not in PLATFORM_PINS:
                return False
        if "platform_key" in body:
            body_plat = body.get("platform_key")
            if type(body_plat) is not str or body_plat not in PLATFORM_PINS:
                return False
            if expected_platform_key is not None and body_plat != expected_platform_key:
                return False
            candidate_plats: tuple[str, ...] = (body_plat,)
        elif expected_platform_key is not None:
            candidate_plats = (expected_platform_key,)
        else:
            candidate_plats = tuple(PLATFORM_PINS.keys())
        is_authorized_abort = body.get("excision_mode") == "AUTHORIZED_ABORT"
        if is_authorized_abort:
            if not allow_authorized_abort or not body.get("abort_reason"):
                return False
        else:
            obstruction = body["obstruction"]
            if (not _verify_receipt(obstruction, public_key) or obstruction["verdict"]["status"] != BLOCK
                    or not obstruction["verdict"]["certificate"] or obstruction["source_id"] != body["source_id"]):
                return False
        if (body["hot"] != body["cold"] or body["del_sha"] != 0 or body["hot_cold_gap"] != 0
                or not body["sticky"] or body["public_key"] != public_key.hex()
                or (expected_before is not None and expected_before != body["before"])
                or (expected_after is not None and expected_after != body["hot"])):
            return False
        init_head = _read_head(body["old_head"])
        steps = body["steps"]
        matched_final: pc.Head | None = None
        matched_count = 0
        for plat in candidate_plats:
            prev = init_head
            policy = _policy(public_key, platform_key=plat)
            seen = set()
            all_steps_ok = True
            for step in steps:
                sid = step["claim_id"]
                if sid in seen:
                    all_steps_ok = False
                    break
                seen.add(sid)
                new = _read_head(step["new_head"])
                if not pc.verify(policy, prev, new, _key(sid), bytes.fromhex(step["value_hash"]),
                                 public_key, bytes.fromhex(step["wire"])):
                    all_steps_ok = False
                    break
                prev = new
            if all_steps_ok:
                matched_final = prev
                matched_count = len(seen)
                break
        if matched_final is None:
            return False
        return (matched_final == _read_head(body["new_head"]) and matched_count == body["removed"]
                and body["hot"] == _hash([*body["serving_digests"], matched_final.live.hex()])
                and body["before"] == _hash([*body["before_digests"], body["old_head"][1]]))
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError, RuntimeError):
        return False


def _judge(loom: JubileeLoom, evidence: Mapping) -> LoomVerdict:
    """Recompute from raw evidence. A badge concerns the specified proposition only.
    No precomputed status, native pointer or caller-supplied verdict is trusted.
    """
    kw = dict(evidence)
    kind = kw.pop("kind")
    expected = kw.pop("expected", None)
    bound = IntervalBound(1, 1)
    experiment = None
    proof = ()
    if kind == "sheaf":
        result = loom.check_sheaf_gluing(**kw)
        if not result.feasible:
            return LoomVerdict(BLOCK, certificate=result.certificate)
        proof = ("joint", result.joint)
    elif kind == "junction":
        bags = tuple(kw["bags"])
        kw["bags"] = bags
        result = loom.glue_junction_tree(**kw)
        _check(sum(bags[0][2]) > 0, "empty evidence")
        if not result.feasible:
            return LoomVerdict(BLOCK, certificate=result.certificate)
        _check(result.extension.mass > 0, "empty evidence")
        proof = ("integer_extension", result.extension.mass)
    elif kind == "cohort":
        horizon = kw.pop("horizon", "finite")
        _check(horizon in ("finite", "infinite"), "cohort horizon")
        cohort = loom.check_cohort_and_instrument(**kw)
        if not cohort.finite or (horizon == "infinite" and not cohort.infinite):
            return LoomVerdict(BLOCK, certificate=("nonextendible", horizon, cohort.moments, cohort.masks))
        bound = cohort.predictive if horizon == "finite" else cohort.infinite_predictive
        _check(bound is not None, "null prefix or unsupported tail mass")
        experiment = "Measure the joint all-success count at n+1 on the same cohort"
        proof = ("cohort", cohort.masks, cohort.moments, cohort.sequence, cohort.transcript)
    elif kind == "spillover":
        query = kw.pop("query", "direct")
        _check(query in ("direct", "indirect", "sutva"), "spillover query")
        net = loom.check_network_spillover(**kw)
        if query == "sutva" and not net.sutva:
            return LoomVerdict(BLOCK, certificate=("negative_unit_row", net.incompatible_row, net.completions))
        if query != "sutva":
            bound = getattr(net, query)
        proof = ("paired", net.completions, net.schedule, net.directed_edges)
        experiment = "Collect paired full pre/post masks for the same units (menu 1)"
    elif kind == "timing":
        query = kw.pop("query", "effect")
        _check(query in ("effect", "delay"), "timing query")
        clock = loom.check_timing_and_clamp(**kw)
        if query == "delay":
            bound = IntervalBound(0, 1) if clock.overlap else IntervalBound(1, 1)
            experiment = "Reduce jitter until a coordinate has disjoint arrival intervals"
        else:
            bound = clock.passive if clock.active is None else IntervalBound(clock.active, clock.active)
            experiment = f"Write A=0 just after slot {kw.get('q', 1)} and count changed B outcomes"
        proof = ("timing", clock.separator, clock.overlap, clock.upper_graphs)
    elif kind in ("reactive", "strategic"):
        mode = kw.pop("mode", "lock")
        _check(mode in ("node", "lock", "edge"), "selector mode")
        budget = loom.check_reactive_and_strategic(**kw)
        proof = ("selector", budget.node, budget.locked, budget.override, budget.separator,
                 budget.minimum_trials, budget.trials, budget.miss)
        if kind == "reactive":
            if mode == "node":
                bound = IntervalBound(0, 1)
                experiment = "Freeze the selector or inject an opposing edge message on each link"
            elif budget.bypass or budget.connect:
                return LoomVerdict(BLOCK, certificate=("rewiring", budget.bypass, budget.connect, *proof))
        else:
            if budget.miss >= budget.epsilon:
                return LoomVerdict(BLOCK, certificate=("risk_ceiling_failed", budget.epsilon, *proof))
            bound = IntervalBound(budget.miss, budget.miss)
    elif kind == "fixed_mixture":
        m = loom.check_fixed_mixture(**kw)
        if m[7]:
            return LoomVerdict(BLOCK, certificate=("fixed_dual", m[5], m[6], m[7],
                                                   kw["public"], kw["private_zero"], kw["edge"]))
        proof = ("fixed_primal", m[:5])
    elif kind == "cycle":
        h = loom.solve_cycle_holonomy(**kw)
        if not h.feasible:
            return LoomVerdict(BLOCK, certificate=h.certificate)
        bound = h.interval
        proof = ("parity", h.w0, h.w1, h.rank, h.selection, h.relabelings)
        experiment = f"Synchronize the XOR of fundamental cycles in target {kw['target']}"
    elif kind == "network":
        audit = audit_signed_network(loom=loom, **kw)
        if audit.certificate:
            return LoomVerdict(BLOCK, certificate=audit.certificate)
        _check(audit.gluing.extension.mass > 0, "empty evidence")
        h = audit.holonomy
        proof = ("balanced", h.rank, h.basis.rank, h.w0, h.w1, h.relabelings)
        if h.rank < h.basis.rank:
            bound = IntervalBound(0, 1)
            experiment = "Synchronize a complete independent chord basis " + str(h.basis.chords)
    else:
        raise ValueError("unknown Loom evidence kind")
    if expected is not None and not bound.lower <= _ratio(expected) <= bound.upper:
        return LoomVerdict(BLOCK, bound, certificate=("excluded_point", _ratio(expected), *proof))
    if not bound.point:
        return LoomVerdict(INTERVAL, bound, experiment, proof)
    return LoomVerdict(POINT, bound, certificate=proof)


def _canon_id(text: str) -> str:
    return _canonical_identity_key(text)


def _claim_pair_hash(key_text: str, value_text: str) -> str:
    return _hash([_canon_id(key_text), _canon_id(value_text)])


def _witness_key_hash(key_text: str, witness: str) -> str:
    return _hash([_canon_id(key_text), witness])


@dataclass(frozen=True, slots=True)
class _Row:
    source: str
    source_canon: str
    event: int
    fact: pc.Fact
    commitment: bytes
    pair_hash: str
    content_hash: str
    witness_key_hash: str


class LoomGuardedMemory:
    """Use as the sole writer. The source index covers claims admitted by this guard.

    key_text/value_text are caller labels. Evidence identifies the tested proposition.
    For a claimed numeric target pass expected in the evidence. Intervals discard
    the proposed value entirely. The status never authenticates the origin of inputs.
    """
    def __init__(self, memory: TwoWorldHybridMemory | None = None, loom: JubileeLoom | None = None,
                 signing_key: bytes | None = None, *, store: BitemporalSupersessionStore | None = None,
                 wal_dir: str | Path | None = None,
                 external_anchor: ExternalAnchorBackend | None = None,
                 fail_closed_on_missing_anchor: bool | None = None,
                 expected_wal_id: str | None = None,
                 require_existing_wal: bool = False,
                 region_id: str | None = None,
                 cone_mask: int | None = None,
                 require_production_key: bool = False):
        self.loom = JubileeLoom() if loom is None else loom
        self.memory = TwoWorldHybridMemory(1) if memory is None else memory
        self.store = BitemporalSupersessionStore() if store is None else store
        self._seed = secrets.token_bytes(32) if signing_key is None else signing_key
        _check(type(self._seed) is bytes and len(self._seed) == 32, "32-byte Ed25519 seed required")
        if wal_dir is not None or require_production_key:
            _check(self._seed != b"\x00" * 32, "degenerate all-zero Ed25519 seed rejected")
        if region_id is not None:
            region_id = _require_utf8_text(region_id, "region_id")
        if cone_mask is not None:
            _check(type(cone_mask) is int and cone_mask >= 0, "cone_mask must be a non-negative integer")
        self._region_id: str | None = region_id
        self._cone_mask: int | None = cone_mask
        self._platform_key: str = current_platform_key()
        self.public_key = ed25519_public_key(self._seed)
        self._policy = _policy(self.public_key, platform_key=self._platform_key)
        self.cell = pc.PorticoCell(self._policy)
        self._native = NativeSpliceTree()
        self._dead = NativeSpliceTree()
        self._rows: dict[str, _Row] = {}
        self._taint: dict[str, LoomReceipt] = {}
        self._taint_canon: dict[str, str] = {}
        self._revoked: set[str] = set()
        self._revoked_canon: set[str] = set()
        self._active_claim_ids_canon: set[str] = {_canon_id(sid) for sid in self.memory.active_ids}
        self._tombstoned_claim_ids_canon: set[str] = set()
        self._blocked_claim_ids_canon: set[str] = set()
        self._tombstoned_pair_hashes: set[str] = set()
        self._tombstoned_content_hashes: set[str] = set()
        self._tombstoned_witness_keys: set[str] = set()
        self._lock = RLock()
        self._baseline = copy.deepcopy(self.memory) if self.memory.active_ids else None
        with self.store._lock:
            self._prior = tuple(self.store._records_by_id.values())
            self._seq = max((0, *self.store._excised_ids, *self.store._excised_ranges.values(),
                             *(x for r in self._prior for x in (r.event_id, r.valid_time, r.tx_time))))
        self._wal: AtomicWALStore | None = None
        self._wal_seq: int = 0
        self._wal_torn_tail_bytes: int = 0
        self._wal_id: str = ""
        self._wal_prev_sha: str = "0" * 64
        self._wal_dir_sha: str = ""
        self._wal_indeterminate: bool = False
        self._wal_indeterminate_reason: str = ""
        self._expected_memory_digest: str = self.memory.canonical_digest()
        self._expected_store_digest: str = self.store.serving_digest()
        if wal_dir is not None:
            with self.memory._lock, self.memory.cstar._lock:
                mem_virgin = (
                    not self.memory.active_ids
                    and not self.memory.cstar.enrolled_ever
                    and not self.memory.cstar.tombstoned_skills
                    and not self.memory.cstar.graduated_skills
                    and not self.memory.cstar.tombstoned_roles
                    and not self.memory.cstar.sticky_refused_skills
                    and not self.memory.cstar.refused_history
                    and not self.memory._tombstoned_norm_ids
                    and not self.memory._tombstoned_norm_roles
                    and not self.memory._tombstoned_content_hashes
                )
            with self.store._lock:
                store_virgin = (
                    not self._prior
                    and not self.store._excised_ids
                    and not self.store._excised_ranges
                    and not self.store._gdpr_excised_keys
                    and not self.store._gdpr_erased_keys
                    and not self.store._excised_payload_hashes
                )
            _check(
                mem_virgin and store_virgin,
                "WAL persistence requires empty virgin initial memory and store with zero prior tombstones or erasures",
            )
            wal_dir_key = _canonical_dir_key(Path(wal_dir))
            self._wal_dir_sha = sha256(wal_dir_key.encode("utf-8")).hexdigest()
            wal_root_seed = sha256(
                b"JubileeLoomWALRoot/v2\0" + self._seed + b"\0" + self._wal_dir_sha.encode("ascii")
            ).digest()
            wal_cred = RootCredential.from_seed(wal_root_seed, root_id="loom_guarded_memory_v1")
            eff_fail_closed = (
                (external_anchor is not None)
                if fail_closed_on_missing_anchor is None
                else bool(fail_closed_on_missing_anchor)
            )
            self._wal = AtomicWALStore(
                wal_dir,
                root_credential=wal_cred,
                schema_domain="loom_guarded_memory_v1",
                external_anchor=external_anchor,
                fail_closed_on_missing_anchor=eff_fail_closed,
            )
            if expected_wal_id is not None:
                _check(type(expected_wal_id) is str and len(expected_wal_id) == 32,
                       "expected_wal_id must be a 32-character hex string")
            if self._wal.delta_path.exists():
                self._recover_from_wal(expected_wal_id=expected_wal_id)
            else:
                with self._wal._exclusive_store_lock():
                    existing_hwm = self._wal._read_hwm_anchor_locked(
                        fail_on_corrupt=True,
                        allow_missing_ext_on_genesis=True,
                    )
                    _require(existing_hwm is None, "WAL rollback: events.wal missing while committed HWM anchor exists")
                _require(expected_wal_id is None, "WAL history missing for expected_wal_id")
                _require(not require_existing_wal, "WAL history missing for recovery")
                self._wal_id = secrets.token_hex(16)
                self._wal_prev_sha = "0" * 64
                init_root = self.memory_root
                init_rec: dict[str, Any] = dict(
                    op="INIT",
                    schema="JubileeLoomWAL/v2",
                    wal_id=self._wal_id,
                    wal_dir_sha256=self._wal_dir_sha,
                    public_key=self.public_key.hex(),
                    dense_dim=self.memory.dense.dim,
                    pins_sha256=_active_pins_digest_bytes().hex(),
                    memory_root=init_root,
                )
                if self._region_id is not None:
                    init_rec["region_id"] = self._region_id
                if self._cone_mask is not None:
                    init_rec["cone_mask"] = self._cone_mask
                self._wal_append(init_rec, init_root)
        self._sync_expected_digests_locked()

    @classmethod
    def recover(cls, wal_dir: str | Path, signing_key: bytes, *,
                loom: JubileeLoom | None = None, dense_dim: int = 1,
                external_anchor: ExternalAnchorBackend | None = None,
                fail_closed_on_missing_anchor: bool | None = None,
                expected_wal_id: str | None = None,
                region_id: str | None = None,
                cone_mask: int | None = None) -> "LoomGuardedMemory":
        """Crash-safe recovery of source attribution, quarantine, tombstones and serving state from WAL."""
        return cls(
            TwoWorldHybridMemory(dense_dim),
            loom=loom,
            signing_key=signing_key,
            wal_dir=wal_dir,
            external_anchor=external_anchor,
            fail_closed_on_missing_anchor=fail_closed_on_missing_anchor,
            expected_wal_id=expected_wal_id,
            require_existing_wal=True,
            region_id=region_id,
            cone_mask=cone_mask,
        )

    def _require_not_indeterminate_locked(self) -> None:
        if self._wal_indeterminate:
            raise RuntimeError(
                f"WAL_INDETERMINATE: LoomGuardedMemory fenced after failed WAL reconciliation ({self._wal_indeterminate_reason})"
            )

    def _sync_expected_digests_locked(self) -> None:
        self._expected_memory_digest = self.memory.canonical_digest()
        self._expected_store_digest = self.store.serving_digest()

    def _verify_no_unguarded_mutation_locked(self) -> None:
        if (self.memory.canonical_digest() != self._expected_memory_digest
                or self.store.serving_digest() != self._expected_store_digest):
            raise RuntimeError(
                "UNGUARDED_MUTATION_DETECTED: underlying memory or bitemporal store was mutated outside LoomGuardedMemory"
            )

    @property
    def wal_id(self) -> str:
        with self._lock:
            return self._wal_id

    @property
    def wal_stats(self) -> dict[str, Any]:
        with self._lock:
            return dict(
                enabled=self._wal is not None,
                wal_path=str(self._wal.delta_path) if self._wal is not None else None,
                wal_id=self._wal_id or None,
                frames=self._wal_seq,
                torn_tail_bytes_trimmed=self._wal_torn_tail_bytes,
            )

    @property
    def tainted_sources(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._taint)

    @property
    def revoked_sources(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._revoked)

    def _wal_append(self, record: Mapping[str, Any], tip_root: str) -> None:
        if self._wal is None:
            return
        next_seq = self._wal_seq + 1
        unsigned = dict(record)
        unsigned["wal_seq"] = next_seq
        unsigned["wal_id"] = self._wal_id
        unsigned["prev_frame_sha256"] = self._wal_prev_sha
        canon_unsigned = _canonical_encoded(unsigned)
        sig = self._sign(b"Jubilee Loom WAL v2\0" + canon_unsigned).hex()
        signed_rec = dict(unsigned)
        signed_rec["wal_sig"] = sig
        if self._wal.root_credential is not None:
            signed_rec["wal_mac"] = self._wal.root_credential.sign_domain_state("loom_wal_frame", canon_unsigned)
        payload = _canonical_encoded(signed_rec)
        # Preflight the exact strict JSON parser used at WAL replay so no unreplayable frame is ever written.
        try:
            loads_strict_json(payload)
        except (ValueError, TypeError) as exc:
            raise ValueError("WAL frame failed strict JSON preflight") from exc
        self._wal.append_delta_frame(
            next_seq,
            next_seq,
            payload,
            snapshot_epoch=0,
            tip_digest=tip_root,
        )
        self._wal_seq = next_seq
        self._wal_prev_sha = sha256(payload).hexdigest()

    def _verify_wal_frame(self, rec: Mapping[str, Any], expected_seq: int, expected_wal_id: str,
                          expected_prev_sha: str) -> None:
        try:
            unsigned = dict(rec)
            sig_hex = unsigned.pop("wal_sig")
            mac_hex = unsigned.pop("wal_mac", None)
            if type(sig_hex) is not str or len(sig_hex) != 128:
                raise ValueError("bad wal_sig length")
            sig = bytes.fromhex(sig_hex)
            if unsigned.get("wal_seq") != expected_seq:
                raise ValueError("wal_seq mismatch")
            if unsigned.get("wal_id") != expected_wal_id:
                raise ValueError("wal_id mismatch")
            if unsigned.get("prev_frame_sha256") != expected_prev_sha:
                raise ValueError("prev_frame_sha256 mismatch")
            canon_unsigned = _canonical_encoded(unsigned)
            ok = ed25519_verify(self.public_key, b"Jubilee Loom WAL v2\0" + canon_unsigned, sig)
            if ok and self._wal is not None and self._wal.root_credential is not None:
                if type(mac_hex) is not str or not self._wal.root_credential.verify_domain_state(
                    "loom_wal_frame", canon_unsigned, mac_hex
                ):
                    ok = False
        except (ValueError, TypeError, KeyError) as exc:
            raise RuntimeError("WAL replay unauthenticated or malformed frame") from exc
        _require(ok, "WAL replay forged frame signature")

    def _reset_and_recover_from_wal_locked(self, *, best_effort_hwm: bool = False) -> None:
        if self._wal is None:
            return
        # Stage recovery against fresh state containers so failed recovery NEVER wipes live RAM (`W2-07-S06-F01`)!
        prev_state = (
            self.memory,
            self.store,
            self.cell,
            self._native,
            self._dead,
            self._rows,
            self._taint,
            self._taint_canon,
            self._revoked,
            self._revoked_canon,
            self._active_claim_ids_canon,
            self._tombstoned_claim_ids_canon,
            self._blocked_claim_ids_canon,
            self._tombstoned_pair_hashes,
            self._tombstoned_content_hashes,
            self._tombstoned_witness_keys,
            self._seq,
            self._wal_seq,
            self._wal_id,
            self._wal_prev_sha,
            self._expected_memory_digest,
            self._expected_store_digest,
        )
        prev_wal_id = self._wal_id or None
        self.memory = TwoWorldHybridMemory(self.memory.dense.dim)
        self.store = BitemporalSupersessionStore()
        self.cell = pc.PorticoCell(self._policy)
        self._native = NativeSpliceTree()
        self._dead = NativeSpliceTree()
        self._rows = {}
        self._taint = {}
        self._taint_canon = {}
        self._revoked = set()
        self._revoked_canon = set()
        self._active_claim_ids_canon = set()
        self._tombstoned_claim_ids_canon = set()
        self._blocked_claim_ids_canon = set()
        self._tombstoned_pair_hashes = set()
        self._tombstoned_content_hashes = set()
        self._tombstoned_witness_keys = set()
        self._seq = 0
        self._wal_seq = 0
        self._wal_id = ""
        self._wal_prev_sha = "0" * 64
        try:
            self._recover_from_wal(expected_wal_id=prev_wal_id, best_effort_hwm=best_effort_hwm)
            self._sync_expected_digests_locked()
            self._wal_indeterminate = False
            self._wal_indeterminate_reason = ""
        except Exception as exc:
            (
                self.memory,
                self.store,
                self.cell,
                self._native,
                self._dead,
                self._rows,
                self._taint,
                self._taint_canon,
                self._revoked,
                self._revoked_canon,
                self._active_claim_ids_canon,
                self._tombstoned_claim_ids_canon,
                self._blocked_claim_ids_canon,
                self._tombstoned_pair_hashes,
                self._tombstoned_content_hashes,
                self._tombstoned_witness_keys,
                self._seq,
                self._wal_seq,
                self._wal_id,
                self._wal_prev_sha,
                self._expected_memory_digest,
                self._expected_store_digest,
            ) = prev_state
            self._wal_indeterminate = True
            self._wal_indeterminate_reason = f"{type(exc).__name__}: {exc}"
            raise

    def _recover_from_wal(self, *, expected_wal_id: str | None = None,
                          best_effort_hwm: bool = False) -> None:
        _require(self._wal is not None, "WAL not configured")
        pins_hex = _active_pins_digest_bytes().hex()
        with self._wal._exclusive_store_lock():
            raw = self._wal._read_bytes_safe(self._wal.delta_path)
            _require(raw.startswith(DELTA_MAGIC), "empty or corrupted Loom WAL")
            frames, valid_end = AtomicWALStore.iter_valid_delta_frames_with_end(raw)
            _require(valid_end > 0 and len(frames) >= 1, "empty or corrupted Loom WAL")
            # Pre-check INIT signing key in RAM (read-only) so wrong signing_key surfaces a clear
            # RuntimeError("WAL signing key mismatch") before HWM HMAC fails (`test_loom_v1_production_hardening`), while still
            # validating HWM BEFORE any destructive torn-tail trimming (`W1-10-S07-F01`, `W1-10-S07-F08`)!
            try:
                init_rec = loads_strict_json(frames[0][2])
            except (ValueError, TypeError) as exc:
                raise RuntimeError("WAL replay non-canonical or duplicate-key JSON frame") from exc
            _require(isinstance(init_rec, dict) and init_rec.get("op") == "INIT", "invalid WAL INIT frame")
            _require(init_rec.get("public_key") == self.public_key.hex(), "WAL signing key mismatch")
            hwm = self._wal._read_hwm_anchor_locked(fail_on_corrupt=True)
            _require(hwm is not None, "WAL rollback or missing committed HWM anchor (epoch.hwm)")
            ext_anchor = (
                self._wal.external_anchor.read_anchor(self._wal._store_key)
                if self._wal.external_anchor is not None
                else None
            )
            if self._wal.external_anchor is not None:
                _require(ext_anchor is not None, "EXTERNAL_ANCHOR_MISSING: configured external monotonic anchor is absent.")
                # Wall F3 exact dichotomy (`W2-03-S07-F02`, `W2-05-S06-F02`, `W2-07-S06-F02`):
                # never replay or promote unanchored delta frames past external_anchor[1]!
                capped_frames = []
                capped_end = 0
                for f_seq, f_tx_id, f_payload in frames:
                    if f_tx_id > ext_anchor[1]:
                        break
                    capped_frames.append((f_seq, f_tx_id, f_payload))
                    capped_end += len(DELTA_MAGIC) + 20 + len(f_payload) + 32
                frames = capped_frames
                valid_end = capped_end
            trimmed = len(raw) - valid_end
            _require(len(frames) >= hwm[1], "WAL rollback behind committed HWM epoch")
            expected_seq = 1
            cur_wal_id = ""
            cur_prev_sha = "0" * 64
            root_at_hwm: str | None = None
            for f_seq, f_tx_id, f_payload in frames:
                _require(f_seq == expected_seq and f_tx_id == expected_seq,
                         f"WAL sequence discontinuity: expected {expected_seq}, got ({f_seq}, {f_tx_id})")
                try:
                    rec = loads_strict_json(f_payload)
                except (ValueError, TypeError) as exc:
                    raise RuntimeError("WAL replay non-canonical or duplicate-key JSON frame") from exc
                _require(isinstance(rec, dict), "WAL replay frame must be JSON object")
                _require(f_payload == _canonical_encoded(rec), "WAL replay non-canonical JSON bytes")
                op = rec.get("op")
                if expected_seq == 1:
                    _require(op == "INIT" and rec.get("schema") == "JubileeLoomWAL/v2", "invalid WAL INIT frame")
                    _require(rec.get("public_key") == self.public_key.hex(), "WAL signing key mismatch")
                    _require(rec.get("wal_dir_sha256") == self._wal_dir_sha, "WAL directory binding mismatch")
                    if self._region_id is not None:
                        _require(rec.get("region_id") == self._region_id, "WAL region_id mismatch")
                    if self._cone_mask is not None:
                        _require(
                            type(rec.get("cone_mask")) is int and rec.get("cone_mask") == self._cone_mask,
                            "WAL cone_mask mismatch",
                        )
                    if "region_id" in rec and self._region_id is None:
                        self._region_id = str(rec["region_id"])
                    if "cone_mask" in rec and self._cone_mask is None:
                        _require(type(rec["cone_mask"]) is int, "WAL cone_mask type mismatch")
                        self._cone_mask = int(rec["cone_mask"])
                    init_wid = rec.get("wal_id")
                    _require(type(init_wid) is str and len(init_wid) == 32, "invalid WAL id")
                    if expected_wal_id is not None:
                        _require(init_wid == expected_wal_id, "WAL id mismatch")
                    cur_wal_id = init_wid
                    self._verify_wal_frame(rec, expected_seq, cur_wal_id, cur_prev_sha)
                    _require(rec.get("dense_dim") == self.memory.dense.dim, "WAL dense_dim mismatch")
                    _require(rec.get("pins_sha256") == pins_hex, "WAL Loom binary pins mismatch")
                    _require(rec.get("memory_root") == self.memory_root, "WAL initial memory_root mismatch")
                else:
                    self._verify_wal_frame(rec, expected_seq, cur_wal_id, cur_prev_sha)
                if expected_seq == 1:
                    pass
                elif op == "ADMIT":
                    claim_id = str(rec["claim_id"])
                    source_id = str(rec["source_id"])
                    canon_src = _canon_id(source_id)
                    canon_cid = _canon_id(claim_id)
                    _require(canon_src not in self._taint_canon and canon_src not in self._revoked_canon,
                             "WAL replay ADMIT from quarantined source")
                    _require(claim_id not in self._rows and claim_id not in self.memory.active_ids
                             and canon_cid not in self._active_claim_ids_canon
                             and claim_id not in self.memory.cstar.tombstoned_skills
                             and canon_cid not in self._tombstoned_claim_ids_canon
                             and canon_cid not in self._blocked_claim_ids_canon,
                             "WAL replay duplicate or tombstoned claim")
                    event = int(rec["event"])
                    key_text = str(rec["key_text"])
                    answer_str = str(rec["answer"])
                    answer_bytes = answer_str.encode("ascii")
                    ans_obj = loads_strict_json(answer_bytes)
                    witness_sha = str(ans_obj.get("loom_witness_sha256", ""))
                    val_for_pair = str(rec.get("value_text", ans_obj.get("value", answer_str)))
                    p_hash = _claim_pair_hash(key_text, val_for_pair)
                    c_hash = _hash([key_text, answer_str])
                    w_hash = _witness_key_hash(key_text, witness_sha)
                    _require(
                        p_hash not in self._tombstoned_pair_hashes
                        and c_hash not in self._tombstoned_content_hashes
                        and w_hash not in self._tombstoned_witness_keys,
                        "WAL replay ADMIT of tombstoned claim content",
                    )
                    fact = pc.Fact(_key(claim_id), key_text, answer_str, (32767,), 1, False)
                    entry = pc.prepare(self._policy, fact)
                    _require(self.memory.enroll_fact(claim_id, key_text, answer=fact.answer), "WAL replay hybrid reject")
                    self.cell.enroll_fact(fact)
                    _require(self._native.insert_one(pc.portico_splice_key(fact.key), entry.commitment),
                             "WAL replay native insert")
                    _require(self.store.supersede(key_text, event, event, event, answer_bytes),
                             "WAL replay version reject")
                    self._seq = max(self._seq, event)
                    self._rows[claim_id] = _Row(
                        source_id, canon_src, event, fact, entry.commitment, p_hash, c_hash, w_hash
                    )
                    self._active_claim_ids_canon.add(canon_cid)
                    _require(self.memory_root == rec["memory_root"], "WAL replay ADMIT memory_root mismatch")
                elif op == "TAINT":
                    source_id = str(rec["source_id"])
                    canon_src = _canon_id(source_id)
                    _require(canon_src not in self._revoked_canon, "WAL replay TAINT for already-revoked source")
                    raw_receipt = rec["receipt"]
                    _require(_verify_receipt(raw_receipt, self.public_key), "WAL replay forged TAINT receipt")
                    receipt = _receipt_from_json(raw_receipt)
                    _require(receipt.status == BLOCK and receipt.source_id == source_id,
                             "WAL replay invalid TAINT verdict")
                    _require(_canon_id(receipt.claim_id) not in self._active_claim_ids_canon,
                             "WAL replay TAINT claim collides with active claim")
                    self._blocked_claim_ids_canon.add(_canon_id(receipt.claim_id))
                    if canon_src not in self._taint_canon:
                        self._taint[source_id] = receipt
                        self._taint_canon[canon_src] = source_id
                elif op in ("EXCISE", "EXCISE_AUTHORIZED"):
                    source_id = str(rec["source_id"])
                    canon_src = _canon_id(source_id)
                    if op == "EXCISE":
                        _require(canon_src in self._taint_canon and canon_src not in self._revoked_canon,
                                 "WAL replay EXCISE without pending taint")
                    else:
                        _require(canon_src not in self._revoked_canon, "WAL replay EXCISE_AUTHORIZED already revoked")
                    claim_ids = [str(cid) for cid in rec["claim_ids"]]
                    expected_cids = {sid for sid, r in self._rows.items() if r.source_canon == canon_src}
                    if op == "EXCISE":
                        _require(len(claim_ids) == len(set(claim_ids)) and set(claim_ids) == expected_cids,
                                 "WAL replay EXCISE claim set incomplete or mismatched")
                    else:
                        _require(len(claim_ids) == len(set(claim_ids)) and set(claim_ids).issubset(expected_cids),
                                 "WAL replay EXCISE_AUTHORIZED claim set mismatch")
                    for sid in claim_ids:
                        _require(sid in self._rows and self._rows[sid].source_canon == canon_src,
                                 "WAL replay EXCISE claim attribution mismatch")
                        row = self._rows[sid]
                        k = row.fact.key
                        key = pc.portico_splice_key(k)
                        self.cell.hot_excise(k, self._sign, self.public_key)
                        _require(self._native.delete_one(key) == row.commitment, "WAL replay SPLICE live excision")
                        _require(self._dead.insert_one(key, pc.PORTICO_BLOCKED_VALUE), "WAL replay SPLICE tombstone")
                        _require(self.memory.hot_excise(sid) and self.store.excise_id(row.event),
                                 "WAL replay projection excision")
                        self._tombstoned_claim_ids_canon.add(_canon_id(sid))
                        self._active_claim_ids_canon.discard(_canon_id(sid))
                        self._tombstoned_pair_hashes.add(row.pair_hash)
                        self._tombstoned_content_hashes.add(row.content_hash)
                        self._tombstoned_witness_keys.add(row.witness_key_hash)
                        del self._rows[sid]
                    if op == "EXCISE" or bool(rec.get("revoke_source", True)):
                        self._revoked.add(source_id)
                        if canon_src in self._taint_canon:
                            self._revoked.add(self._taint_canon[canon_src])
                        for alias in [s for s in self._taint if _canon_id(s) == canon_src]:
                            self._revoked.add(alias)
                        self._revoked_canon.add(canon_src)
                    _require(self.memory_root == rec["memory_root"], "WAL replay EXCISE memory_root mismatch")
                else:
                    raise RuntimeError(f"unknown Loom WAL op: {op!r}")
                if expected_seq == hwm[1]:
                    root_at_hwm = self.memory_root
                cur_prev_sha = sha256(f_payload).hexdigest()
                self._wal_seq = expected_seq
                expected_seq += 1
            self._wal_id = cur_wal_id
            self._wal_prev_sha = cur_prev_sha
            hot, cold = self.memory_root, self._cold()
            _require(hot == cold, "WAL recovery hot/cold divergence")
            _require(self._wal_seq >= hwm[1], "WAL rollback behind committed HWM epoch")
            # Unconditionally verify committed HWM tip root at exact hwm[1] even when len(frames) > hwm[1] (`W2-05-S06-F02`, `W2-07-S06-F02`)!
            if hwm[2]:
                _require(
                    root_at_hwm is not None and hmac.compare_digest(root_at_hwm, hwm[2]),
                    "WAL tip root mismatch against committed HWM",
                )
            # Trim uncommitted torn EOF tail (or unanchored Wall F3 suffix) ONLY after full HWM & replay verification passed!
            if trimmed > 0:
                self._wal._atomic_write_replace(
                    self._wal.delta_path,
                    self._wal.work_dir.joinpath("events.wal.tmp"),
                    raw[:valid_end],
                )
                self._wal_torn_tail_bytes = trimmed
            # Under Wall F3 external_anchor, NEVER advance external_anchor during recovery; only heal stale local epoch.hwm.
            if self._wal.external_anchor is not None:
                try:
                    self._wal._advance_hwm_anchor_locked(
                        0, self._wal_seq, tip_digest=hot, write_external_anchor=False
                    )
                except (OSError, RuntimeError, ValueError):
                    if not best_effort_hwm:
                        raise
            elif self._wal_seq > hwm[1]:
                # Seal any complete authenticated suffix flushed right before local HWM advance crashed (`W1-10-S03-F05`).
                try:
                    self._wal._advance_hwm_anchor_locked(0, self._wal_seq, tip_digest=hot)
                except (OSError, RuntimeError, ValueError):
                    if not best_effort_hwm:
                        raise
            self._sync_expected_digests_locked()

    def _sign(self, data: bytes) -> bytes:
        return ed25519_sign(self._seed, data)

    def _digests(self):
        return [self.memory.canonical_digest(), self.store.serving_digest()]

    @property
    def memory_root(self) -> str:
        with self._lock:
            self._require_not_indeterminate_locked()
            head = self.cell.audit_head()
            _require(self._native.root(self.cell.live_tree_config) == head.live and
                     self._dead.root(self.cell.dead_tree_config) == head.dead, "native SPLICE divergence")
            return _hash([*self._digests(), head.live.hex()])

    def prepare_synchronized(self, n_nodes, observed_edge_signs, local_patches) -> SynchronizedFrame:
        """Pack a complete snapshot for repeated low-latency screens and sub-millisecond signed admission."""
        return SynchronizedFrame(self.loom, n_nodes, observed_edge_signs, local_patches)

    def _finalize_admission(self, claim_id: str, source_id: str, key_text: str, value_text: str,
                            kind: str, witness: str, verdict: LoomVerdict) -> LoomReceipt:
        _require_utf8_text(claim_id, "claim_id")
        _require_utf8_text(source_id, "source_id")
        _require_utf8_text(key_text, "key_text")
        _require_utf8_text(value_text, "value_text")
        with self._lock:
            self._require_not_indeterminate_locked()
            self._verify_no_unguarded_mutation_locked()
            canon_src = _canon_id(source_id)
            canon_cid = _canon_id(claim_id)
            # Reject already-revoked sources unconditionally (`W1-10-S07-F11`);
            # already-tainted sources cannot admit POINT/INTERVAL, and repeated BLOCK preserves original canonical taint (`W2-03-S07-F10`, `W2-09-S05-F05`).
            if canon_src in self._revoked_canon:
                raise ValueError("quarantined source")
            if canon_src in self._taint_canon and verdict.status != BLOCK:
                raise ValueError("quarantined source")
            # Enforce claim_id uniqueness & tombstones for ALL verdicts including BLOCK (`W2-09-S05-F05`)!
            _check(
                claim_id not in self._rows
                and claim_id not in self.memory.active_ids
                and canon_cid not in self._active_claim_ids_canon
                and claim_id not in self.memory.cstar.tombstoned_skills
                and canon_cid not in self._tombstoned_claim_ids_canon
                and canon_cid not in self._blocked_claim_ids_canon,
                "duplicate or tombstoned claim",
            )
            if verdict.status != BLOCK:
                p_hash = _claim_pair_hash(key_text, value_text)
                w_hash = _witness_key_hash(key_text, witness)
                payload = dict(epistemic_status="INTERVAL" if verdict.status == INTERVAL else POINT,
                               loom_witness_sha256=witness, kind=kind)
                if verdict.status == INTERVAL:
                    payload.update(interval=[verdict.interval.lower, verdict.interval.upper],
                                   next_experiment=verdict.next_experiment)
                else:
                    payload.update(value=value_text, identified=verdict.interval.lower)
                answer = canonical(payload)
                answer_str = answer.decode("ascii")
                c_hash = _hash([key_text, answer_str])
                _check(
                    p_hash not in self._tombstoned_pair_hashes
                    and c_hash not in self._tombstoned_content_hashes
                    and w_hash not in self._tombstoned_witness_keys,
                    "tombstoned claim content",
                )
                # Lookup-only PORTICO commitment. No simulated quorum endorsements.
                fact = pc.Fact(_key(claim_id), key_text, answer_str, (32767,), 1, False)
                entry = pc.prepare(self._policy, fact)
                event = self._seq + 1
                prev_seq = self._seq
                # Pre-validate bitemporal store & PORTICO cell BEFORE mutating ANY projection (`W3-05-S02-F01`)
                ck = _canonical_bitemporal_key(key_text)
                cand_rec = BitemporalFactRecord(ck, event, event, event, answer)
                with self.store._lock:
                    if self.store._is_excised(cand_rec):
                        raise RuntimeError("version rejection")
                    if self.store._max_valid_time is not None and event > self.store._max_valid_time:
                        raise ValueError(
                            f"CLOCK_SKEW_VIOLATION: valid_time ({event}) exceeds max_valid_time ({self.store._max_valid_time})."
                        )
                    if self.store._max_tx_time is not None and event > self.store._max_tx_time:
                        raise ValueError(
                            f"CLOCK_SKEW_VIOLATION: tx_time ({event}) exceeds max_tx_time ({self.store._max_tx_time})."
                        )
                    if self.store._max_future_skew is not None and self.store._clock_fn is not None:
                        now_t = self.store._clock_fn()
                        _check(type(now_t) is int, "clock_fn() must return int")
                        if event > now_t + self.store._max_future_skew:
                            raise ValueError(
                                f"CLOCK_SKEW_VIOLATION: valid_time ({event}) exceeds clock ({now_t}) + max_future_skew ({self.store._max_future_skew})."
                            )
                    existing_rec = self.store._records_by_id.get(event)
                    if existing_rec is not None:
                        if existing_rec == cand_rec:
                            raise RuntimeError("version rejection")
                        raise ValueError(
                            f"CONFLICTING_DUPLICATE_EVENT_ID: event_id={event} already bound to a different record."
                        )
                    prev_store_gen = self.store._fence._gen
                    prev_store_pins = dict(self.store._fence._active_pins)
                sid_hex = fact.key.hex()
                rk_hex = "d06/" + sid_hex
                with self.cell._lock:
                    ok_cell, _ = self.cell._ledger.precheck_new_enrollment(sid_hex, rk_hex)
                    _check(ok_cell and fact.key not in self.cell._live_map, "cell rejection")
                    prev_cell_state = self.cell._state
                    prev_cell_rev = self.cell._ledger._revision
                skey = pc.portico_splice_key(fact.key)
                did_store = False
                did_native = False
                did_cell = False
                did_mem = False
                try:
                    _require(self.store.supersede(key_text, event, event, event, answer), "version rejection")
                    did_store = True
                    _require(self._native.insert_one(skey, entry.commitment), "native insertion")
                    did_native = True
                    self.cell.enroll_fact(fact)
                    did_cell = True
                    _check(self.memory.enroll_fact(claim_id, key_text, answer=fact.answer), "hybrid rejection")
                    did_mem = True
                    self._seq = event
                    self._rows[claim_id] = _Row(
                        source_id, canon_src, event, fact, entry.commitment, p_hash, c_hash, w_hash
                    )
                    self._active_claim_ids_canon.add(canon_cid)
                    cur_root = self.memory_root
                    fields_to_sign = dict(claim_id=claim_id, source_id=source_id, content_hash=c_hash,
                                          loom_witness_sha256=witness, memory_root=cur_root,
                                          verdict=verdict, public_key=self.public_key.hex())
                    sig = self._sign(b"Jubilee Loom admission v1\0" + canonical(fields_to_sign))
                    receipt = LoomReceipt(**fields_to_sign, signature=sig.hex())
                    self._wal_append(
                        dict(
                            op="ADMIT",
                            claim_id=claim_id,
                            source_id=source_id,
                            event=event,
                            key_text=key_text,
                            value_text=value_text,
                            answer=fact.answer,
                            memory_root=cur_root,
                        ),
                        cur_root,
                    )
                except Exception:
                    # Roll back ALL projections atomically (WAL recovery or exact O(1) non-WAL undo; `W3-05-S02-F01`, CAP-10).
                    self._rows.pop(claim_id, None)
                    self._active_claim_ids_canon.discard(canon_cid)
                    self._seq = prev_seq
                    if self._wal is not None:
                        if did_store or did_native or did_cell or did_mem:
                            self._reset_and_recover_from_wal_locked(best_effort_hwm=True)
                    else:
                        if did_mem:
                            rk_mem = f"skill_role:{claim_id}"
                            nsid_mem = _canonical_identity_key(claim_id)
                            nrk_mem = _canonical_identity_key(rk_mem)
                            with self.memory._lock, self.memory.bm25._lock, self.memory.dense._lock, self.memory.cstar._lock:
                                self.memory.bm25.hot_excise(claim_id, update_cstar=False)
                                self.memory.dense.hot_excise(claim_id, update_cstar=False)
                                self.memory.active_ids.discard(claim_id)
                                if self.memory._active_norm_ids.get(nsid_mem) == claim_id:
                                    self.memory._active_norm_ids.pop(nsid_mem, None)
                                if self.memory._active_norm_roles.get(nrk_mem) == rk_mem:
                                    self.memory._active_norm_roles.pop(nrk_mem, None)
                                self.memory._drop_content_hash_locked(claim_id)
                                if claim_id in self.memory.cstar.active_skills:
                                    self.memory.cstar.active_skills.discard(claim_id)
                                    self.memory.cstar.enrolled_ever.discard(claim_id)
                                    self.memory.cstar.skill_roles.pop(claim_id, None)
                                    if self.memory.cstar.role_owners.get(rk_mem) == claim_id:
                                        self.memory.cstar.role_owners.pop(rk_mem, None)
                                    claims_mem = self.memory.cstar.role_claims.get(rk_mem)
                                    if claims_mem is not None:
                                        claims_mem.discard(claim_id)
                                        if not claims_mem:
                                            self.memory.cstar.role_claims.pop(rk_mem, None)
                                    self.memory.cstar._revision += 1
                                self.memory._synced_cstar_rev = -1
                                self.memory.bm25._synced_cstar_rev = -1
                                self.memory.dense._synced_cstar_rev = -1
                        if did_native:
                            self._native.delete_one(skey)
                        if did_cell:
                            with self.cell._lock:
                                self.cell._state = prev_cell_state
                                self.cell._live_map.pop(fact.key, None)
                                with self.cell._ledger._lock:
                                    self.cell._ledger.active_skills.discard(sid_hex)
                                    self.cell._ledger.enrolled_ever.discard(sid_hex)
                                    self.cell._ledger.skill_roles.pop(sid_hex, None)
                                    self.cell._ledger.role_owners.pop(rk_hex, None)
                                    self.cell._ledger.role_claims.pop(rk_hex, None)
                                    self.cell._ledger._revision = prev_cell_rev
                        if did_store:
                            with self.store._lock:
                                self.store._records_by_id.pop(event, None)
                                live_map = self.store._live_by_key.get(ck)
                                if live_map is not None:
                                    live_map.pop(event, None)
                                    if not live_map:
                                        self.store._live_by_key.pop(ck, None)
                                        self.store._heaps.pop(ck, None)
                                    else:
                                        rebuilt_h = [
                                            (-r.valid_time, -r.tx_time, -r.event_id, r.event_id)
                                            for r in live_map.values()
                                        ]
                                        heapq.heapify(rebuilt_h)
                                        self.store._heaps[ck] = rebuilt_h
                                self.store._fence._gen = prev_store_gen
                                self.store._fence._active_pins = prev_store_pins
                    raise
                self._sync_expected_digests_locked()
                return receipt
            content = _hash([key_text, value_text])
            cur_root = self.memory_root
            fields_to_sign = dict(claim_id=claim_id, source_id=source_id, content_hash=content,
                                  loom_witness_sha256=witness, memory_root=cur_root,
                                  verdict=verdict, public_key=self.public_key.hex())
            sig = self._sign(b"Jubilee Loom admission v1\0" + _canonical_encoded(fields_to_sign))
            receipt = LoomReceipt(**fields_to_sign, signature=sig.hex())
            try:
                self._wal_append(
                    dict(op="TAINT", source_id=source_id, receipt=_json(receipt)),
                    cur_root,
                )
            except Exception:
                # Unified reconciliation with durable WAL: if TAINT flushed before HWM failed, RAM adopts disk state!
                if self._wal is not None:
                    self._reset_and_recover_from_wal_locked(best_effort_hwm=True)
                raise
            self._blocked_claim_ids_canon.add(canon_cid)
            # Keep the first canonical taint identity immutable so case/homoglyph alias BLOCKs never orphan ghost taint entries (`W2-03-S07-F10`, `W2-09-S05-F05`).
            if canon_src not in self._taint_canon:
                self._taint[source_id] = receipt
                self._taint_canon[canon_src] = source_id
            self._sync_expected_digests_locked()
            return receipt

    def admit_synchronized(
        self,
        claim_id: str,
        source_id: str,
        key_text: str,
        value_text: str,
        frame: SynchronizedFrame,
        *,
        expected: Any = None,
        edge_sign_updates: Sequence[tuple[int, int]] | None = None,
        bag_count_updates: Sequence[tuple[int, Sequence[int]]] | None = None,
    ) -> LoomReceipt:
        """Sub-millisecond signed admission over a pre-packed SynchronizedFrame.
        Always re-executes native `warpsong` glue + cycle-basis verification and commits
        to the exact packed buffer SHA-256 + Ed25519 receipt signature.
        Pre-validates quarantine/tombstones/expected BEFORE mutating `frame` and rolls back
        `frame` atomically if admission raises (`W2-03-S07-F03`, `W2-09-S05-F03`).
        """
        _require_utf8_text(claim_id, "claim_id")
        _require_utf8_text(source_id, "source_id")
        _require_utf8_text(key_text, "key_text")
        _require_utf8_text(value_text, "value_text")
        _check(isinstance(frame, SynchronizedFrame), "SynchronizedFrame required")
        exp = _ratio(expected) if expected is not None else None
        with self._lock:
            self._require_not_indeterminate_locked()
            self._verify_no_unguarded_mutation_locked()
            canon_src = _canon_id(source_id)
            canon_cid = _canon_id(claim_id)
            if canon_src in self._revoked_canon or canon_src in self._taint_canon:
                raise ValueError("quarantined source")
            _check(
                claim_id not in self._rows
                and claim_id not in self.memory.active_ids
                and canon_cid not in self._active_claim_ids_canon
                and claim_id not in self.memory.cstar.tombstoned_skills
                and canon_cid not in self._tombstoned_claim_ids_canon
                and canon_cid not in self._blocked_claim_ids_canon,
                "duplicate or tombstoned claim",
            )
            saved_edges, saved_bags = frame.snapshot_updates(edge_sign_updates, bag_count_updates)
            try:
                verdict, frame_digest = frame.apply_and_sweep_with_digest(
                    edge_updates=edge_sign_updates,
                    bag_updates=bag_count_updates,
                )
                if verdict.status != BLOCK and exp is not None:
                    if verdict.interval is None or not verdict.interval.lower <= exp <= verdict.interval.upper:
                        verdict = LoomVerdict(
                            BLOCK,
                            verdict.interval,
                            certificate=("excluded_point", exp, *verdict.certificate),
                        )
                witness = _hash([_active_pins_digest_bytes().hex(), "synchronized_network", frame_digest, verdict])
                receipt = self._finalize_admission(
                    claim_id, source_id, key_text, value_text, "synchronized_network", witness, verdict
                )
                if verdict.status == BLOCK:
                    frame.restore_updates(saved_edges, saved_bags)
                return receipt
            except Exception:
                frame.restore_updates(saved_edges, saved_bags)
                raise

    def admit_claim(self, claim_id: str, source_id: str, key_text: str, value_text: str,
                    evidence: Mapping[str, Any]) -> LoomReceipt:
        _require_utf8_text(claim_id, "claim_id")
        _require_utf8_text(source_id, "source_id")
        _require_utf8_text(key_text, "key_text")
        _require_utf8_text(value_text, "value_text")
        evidence = copy.deepcopy(dict(evidence))
        # Reject untrusted reserved bigint tags in raw caller evidence upfront (`W2-05-S07-F02`).
        _json(evidence, allow_encoded_bigint=False)
        verdict = _judge(self.loom, evidence)
        witness = _hash([_active_pins(), evidence, verdict])
        return self._finalize_admission(
            claim_id, source_id, key_text, value_text, evidence["kind"], witness, verdict
        )

    def _cold(self):
        cold = (copy.deepcopy(self._baseline) if self._baseline is not None
                else TwoWorldHybridMemory(self.memory.dense.dim))
        # The serving serializer makes a separate projected C* for each index.
        # Reconnect the cold views before replaying further enrollments.
        cold.bm25.cstar = cold.dense.cstar = cold.cstar
        with self.store._lock:
            gdpr_scrubbed_keys = set(self.store._gdpr_excised_keys)
        history = BitemporalSupersessionStore()
        for r in self._prior:
            # Mirror BitemporalSupersessionStore.excise_id GDPR deprecation scrubbing (`W2-05-S07-F05`, `W2-09-S05-F02`).
            dep = None if r.key in gdpr_scrubbed_keys else r.deprecates_label
            history.supersede(r.key, r.valid_time, r.tx_time, r.event_id, r.payload,
                              deprecates_label=dep)
        cell = pc.PorticoCell(self._policy)
        if self._rows:
            all_facts = tuple(r.fact for r in self._rows.values())
            for off in range(0, len(all_facts), 16384):
                cell.enroll_batch(all_facts[off : off + 16384])
        for sid, row in self._rows.items():
            f, t = row.fact, row.event
            _require(cold.enroll_fact(sid, f.text, answer=f.answer), "cold enrollment")
            history.supersede(f.text, t, t, t, f.answer.encode())
        return _hash([cold.canonical_digest(), history.serving_digest(), cell.audit_head().live.hex()])

    def _rebuild_native_trees_from_cell_locked(self) -> None:
        live = NativeSpliceTree()
        dead = NativeSpliceTree()
        for sid, row in self._rows.items():
            live.insert_one(pc.portico_splice_key(row.fact.key), row.commitment)
        for dead_k in self.cell._dead_keys if hasattr(self.cell, "_dead_keys") else ():
            dead.insert_one(pc.portico_splice_key(dead_k), pc.PORTICO_BLOCKED_VALUE)
        self._native = live
        self._dead = dead

    def _excise_rows_locked(
        self,
        *,
        source_label: str,
        canon_src: str,
        rows: list[tuple[str, _Row]],
        wal_op: str,
        obstruction_json: dict[str, Any] | None,
        abort_reason: str | None,
        revoke_source: bool,
    ) -> dict:
        self._require_not_indeterminate_locked()
        self._verify_no_unguarded_mutation_locked()
        before, digests = self.memory_root, self._digests()
        old = self.cell.audit_head()
        # Capture non-WAL rollback snapshot so no failure can ever leave half-excised RAM (`W2-05-S07-F02`, `W2-09-S05-F02`).
        non_wal_backup = None
        if self._wal is None:
            with self.store._lock:
                store_snap = (
                    dict(self.store._records_by_id),
                    {k: dict(v) for k, v in self.store._live_by_key.items()},
                    {k: list(v) for k, v in self.store._heaps.items()},
                    set(self.store._excised_ids),
                    dict(self.store._excised_ranges),
                    set(self.store._gdpr_excised_keys),
                    set(self.store._gdpr_erased_keys),
                    {k: set(v) for k, v in self.store._excised_payload_hashes.items()},
                    self.store._fence._gen,
                    dict(self.store._fence._active_pins),
                )
            with self.cell._lock:
                cell_snap = (
                    self.cell._state,
                    dict(self.cell._live_map),
                    self.cell._ledger.to_dict(),
                )
            with self.memory._lock, self.memory.bm25._lock, self.memory.dense._lock, self.memory.cstar._lock:
                mem_audit_snap = (
                    self.memory.cstar.to_dict(),
                    dict(self.memory._active_norm_ids),
                    set(self.memory._tombstoned_norm_ids),
                    dict(self.memory._active_norm_roles),
                    set(self.memory._tombstoned_norm_roles),
                    set(self.memory._tombstoned_content_hashes),
                    set(self.memory._synced_cstar_dead),
                    set(self.memory._synced_cstar_dead_roles),
                    dict(self.memory._id_to_content_hash),
                    {k: set(v) for k, v in self.memory._content_hash_to_ids.items()},
                )
            mem_copy = copy.deepcopy(self.memory)
            mem_copy.bm25.cstar = mem_copy.dense.cstar = mem_copy.cstar
            non_wal_backup = (
                mem_copy,
                mem_audit_snap,
                store_snap,
                cell_snap,
                dict(self._rows),
                set(self._active_claim_ids_canon),
            )
        removed_commitments: list[tuple[bytes, bytes]] = []
        steps = []
        new_cid_tombs = []
        new_pair_tombs = []
        new_content_tombs = []
        new_witness_tombs = []
        try:
            for sid, row in rows:
                k = row.fact.key
                key = pc.portico_splice_key(k)
                wire = self.cell.hot_excise(k, self._sign, self.public_key)
                _require(self._native.delete_one(key) == row.commitment, "SPLICE live excision")
                _require(self._dead.insert_one(key, pc.PORTICO_BLOCKED_VALUE), "SPLICE tombstone")
                removed_commitments.append((key, row.commitment))
                _require(self.memory.hot_excise(sid) and self.store.excise_id(row.event), "projection excision")
                _require(sid in self.memory.cstar.tombstoned_skills and
                         k.hex() in self.cell._ledger.tombstoned_skills and
                         row.event in self.store._excised_ids, "missing tombstone")
                del self._rows[sid]
                self._active_claim_ids_canon.discard(_canon_id(sid))
                new_cid_tombs.append(_canon_id(sid))
                new_pair_tombs.append(row.pair_hash)
                new_content_tombs.append(row.content_hash)
                new_witness_tombs.append(row.witness_key_hash)
                steps.append(dict(claim_id=sid, value_hash=row.commitment.hex(), wire=wire.hex(),
                                  new_head=_head(self.cell.audit_head())))
            hot, cold = self.memory_root, self._cold()
            delta = int(hot, 16) ^ int(cold, 16)
            _require(delta == 0, "hot/cold divergence")
            body: dict[str, Any] = dict(
                source_id=source_label,
                public_key=self.public_key.hex(),
                before=before,
                before_digests=digests,
                serving_digests=self._digests(),
                hot=hot,
                cold=cold,
                del_sha=delta,
                hot_cold_gap=int(hot != cold),
                sticky=True,
                removed=len(rows),
                old_head=_head(old),
                new_head=_head(self.cell.audit_head()),
                steps=steps,
                wal_id=self._wal_id or None,
                wal_dir_sha256=self._wal_dir_sha or None,
                region_id=self._region_id,
                cone_mask=self._cone_mask,
                platform_key=self._platform_key,
            )
            if obstruction_json is not None:
                body["obstruction"] = obstruction_json
            else:
                body["excision_mode"] = "AUTHORIZED_ABORT"
                body["abort_reason"] = abort_reason
            body["signature"] = self._sign(b"Jubilee Loom deletion v1\0" + _canonical_encoded(body)).hex()
            _require(
                verify_deletion_bundle(
                    body,
                    self.public_key,
                    expected_wal_id=self._wal_id or None,
                    expected_wal_dir_sha256=self._wal_dir_sha or None,
                    expected_region_id=self._region_id,
                    expected_cone_mask=self._cone_mask,
                    expected_platform_key=self._platform_key,
                    allow_authorized_abort=(obstruction_json is None),
                ),
                "deletion proof failed",
            )
            wal_rec: dict[str, Any] = dict(
                op=wal_op,
                source_id=source_label,
                claim_ids=[sid for sid, _ in rows],
                memory_root=hot,
            )
            if wal_op == "EXCISE_AUTHORIZED":
                wal_rec["abort_reason"] = abort_reason
                wal_rec["revoke_source"] = bool(revoke_source)
            self._wal_append(wal_rec, hot)
        except Exception:
            if self._wal is not None:
                self._reset_and_recover_from_wal_locked(best_effort_hwm=True)
            elif non_wal_backup is not None:
                mem_copy, mem_audit_snap, store_snap, cell_snap, rows_copy, active_cids_copy = non_wal_backup
                (
                    cstar_dict,
                    active_norm_ids,
                    tomb_norm_ids,
                    active_norm_roles,
                    tomb_norm_roles,
                    tomb_ch,
                    synced_dead,
                    synced_dead_roles,
                    id_to_ch,
                    ch_to_ids,
                ) = mem_audit_snap
                restored_cstar = type(self.memory.cstar).from_dict(cstar_dict)
                mem_copy.cstar = restored_cstar
                mem_copy.bm25.cstar = restored_cstar
                mem_copy.dense.cstar = restored_cstar
                mem_copy._active_norm_ids = active_norm_ids
                mem_copy._tombstoned_norm_ids = tomb_norm_ids
                mem_copy._active_norm_roles = active_norm_roles
                mem_copy._tombstoned_norm_roles = tomb_norm_roles
                mem_copy._tombstoned_content_hashes = tomb_ch
                mem_copy._synced_cstar_dead = synced_dead
                mem_copy._synced_cstar_dead_roles = synced_dead_roles
                mem_copy._id_to_content_hash = id_to_ch
                mem_copy._content_hash_to_ids = ch_to_ids
                mem_copy._synced_cstar_rev = restored_cstar.revision
                mem_copy.bm25._synced_cstar_rev = restored_cstar.revision
                mem_copy.dense._synced_cstar_rev = restored_cstar.revision
                self.memory = mem_copy
                self._rows = rows_copy
                self._active_claim_ids_canon = active_cids_copy
                with self.cell._lock:
                    c_state, c_live_map, c_ledger_dict = cell_snap
                    self.cell._state = c_state
                    self.cell._live_map = c_live_map
                    self.cell._ledger = type(self.cell._ledger).from_dict(c_ledger_dict)
                with self.store._lock:
                    (
                        self.store._records_by_id,
                        self.store._live_by_key,
                        self.store._heaps,
                        self.store._excised_ids,
                        self.store._excised_ranges,
                        self.store._gdpr_excised_keys,
                        self.store._gdpr_erased_keys,
                        self.store._excised_payload_hashes,
                        self.store._fence._gen,
                        self.store._fence._active_pins,
                    ) = store_snap
                for key, comm in reversed(removed_commitments):
                    self._dead.delete_one(key)
                    self._native.insert_one(key, comm)
                self._sync_expected_digests_locked()
            raise
        self._tombstoned_claim_ids_canon.update(new_cid_tombs)
        self._tombstoned_pair_hashes.update(new_pair_tombs)
        self._tombstoned_content_hashes.update(new_content_tombs)
        self._tombstoned_witness_keys.update(new_witness_tombs)
        if revoke_source:
            self._revoked.add(source_label)
            for alias in [s for s in self._taint if _canon_id(s) == canon_src]:
                self._revoked.add(alias)
            self._revoked_canon.add(canon_src)
        self._sync_expected_digests_locked()
        return body

    def excise_tainted_source(self, source_id: str) -> dict:
        _require_utf8_text(source_id, "source_id")
        with self._lock:
            self._require_not_indeterminate_locked()
            canon_src = _canon_id(source_id)
            _check(canon_src in self._taint_canon and canon_src not in self._revoked_canon, "no pending taint")
            taint_src = self._taint_canon[canon_src]
            rows = [(sid, r) for sid, r in self._rows.items() if r.source_canon == canon_src]
            return self._excise_rows_locked(
                source_label=taint_src,
                canon_src=canon_src,
                rows=rows,
                wal_op="EXCISE",
                obstruction_json=_json(self._taint[taint_src]),
                abort_reason=None,
                revoke_source=True,
            )

    def excise_authorized_source(self, source_id: str, *, reason: str = "saga_abort",
                                 revoke_source: bool = True) -> dict:
        """Authorized clean-source excision for non-Loom saga aborts or GDPR erasures (`W2-03-S07-F08`)."""
        _require_utf8_text(source_id, "source_id")
        reason_clean = _require_utf8_text(reason, "reason")
        _check(type(revoke_source) is bool, "revoke_source must be bool")
        with self._lock:
            self._require_not_indeterminate_locked()
            canon_src = _canon_id(source_id)
            _check(canon_src not in self._revoked_canon, "source already revoked")
            rows = [(sid, r) for sid, r in self._rows.items() if r.source_canon == canon_src]
            return self._excise_rows_locked(
                source_label=source_id,
                canon_src=canon_src,
                rows=rows,
                wal_op="EXCISE_AUTHORIZED",
                obstruction_json=None,
                abort_reason=reason_clean,
                revoke_source=revoke_source,
            )

    def excise_claim_for_abort(self, claim_id: str, *, reason: str = "saga_abort") -> dict:
        """Authorized single-claim excision for clean saga compensation (`W2-03-S07-F08`)."""
        _require_utf8_text(claim_id, "claim_id")
        reason_clean = _require_utf8_text(reason, "reason")
        with self._lock:
            self._require_not_indeterminate_locked()
            _check(claim_id in self._rows, "unknown active claim_id")
            row = self._rows[claim_id]
            return self._excise_rows_locked(
                source_label=row.source,
                canon_src=row.source_canon,
                rows=[(claim_id, row)],
                wal_op="EXCISE_AUTHORIZED",
                obstruction_json=None,
                abort_reason=reason_clean,
                revoke_source=False,
            )


def loom_self_check() -> dict:
    loom = JubileeLoom()
    checks = {}
    anti = [(0, 1, 1, 0)] * 3
    checks["S7"] = not loom.check_sheaf_gluing(anti).feasible
    c = loom.check_cohort_and_instrument((1, 2, 1))
    checks["S8"] = c.finite and c.infinite and c.sequence == "AB"
    n = loom.check_network_spillover(3, 1, [(17, 1)])
    checks["S9"] = not n.sutva and n.schedule == (0, 1)
    t = loom.check_timing_and_clamp([(1, 1), (2, 3)], [(2, 3), (1, 1)], [0, 0, 2, 0], changed=1)
    checks["S10"] = t.separator == (0, 0, 1) and t.active == Fraction(1, 2)
    b = loom.check_reactive_and_strategic(1, 0, leakage=(9, 10))
    checks["S11"] = b.minimum_trials == 90 and b.override == 1 and b.node == 0
    bags = [(-1, [0, 1], [1]*4), (0, [1, 2], [1]*4)]
    h = loom.solve_cycle_holonomy(3, [(0, 1, 0), (1, 2, 1), (2, 0, 0)], [[0, 1]], [], 1)
    checks["S12"] = loom.glue_junction_tree(3, bags).feasible and h.worlds == 2
    g = LoomGuardedMemory(loom=loom)
    start = g.memory_root
    p = g.admit_claim("p", "meter", "local", "consistent", dict(kind="junction", n_vars=3, bags=bags))
    i = g.admit_claim("i", "meter", "predict", "certain", dict(kind="cohort", counts=[1, 2, 1]))
    prior = g.memory_root
    x = g.admit_claim("x", "meter", "cycle", "balanced", dict(kind="sheaf", tables=anti))
    checks["admission"] = p.status == POINT and i.status == INTERVAL and x.status == BLOCK and (
        prior == g.memory_root and all(r.verify(g.public_key) for r in (p, i, x)))
    proof = g.excise_tainted_source("meter")
    checks["deletion"] = proof["removed"] == 2 and verify_deletion_bundle(
        proof, g.public_key, expected_before=prior, expected_after=start)
    return dict(verdict="PASS" if all(checks.values()) else "FAIL", passed_count=sum(checks.values()),
                total_gates=len(checks), gates=checks, del_sha=proof["del_sha"],
                dll_sha256={k: v[1] for k, v in _active_pins().items()})
