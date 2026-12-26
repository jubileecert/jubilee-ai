"""Wall F3 External Monotonic Transparency Witness & Signed Checkpoint Verifier (Jubilee AI v3.0).

Pure-Python offline implementation of the External Monotonic Witness Contract formally proved
in `ExternalAnchorF3.lean` and `JubileeV3Capstone.lean`:
  - Implements `jubilee_ai.audit_ledger.ExternalAnchorBackend` (`read_anchor`, `write_anchor`)
    so it drops directly into `TwoWorldLedger` and `AtomicWALStore`.
  - Uses an INDEPENDENT RFC 8032 Ed25519 witness keypair (`jubilee_ai._ed25519`) separate
    from local host WAL credentials (`RootCredential`).
  - Maintains an append-only, hash-chained, monotonically advancing transparency log of
    `SignedAnchorCheckpoint` records per `store_key`.
  - Provides zero-secret offline verification (`verify_signed_checkpoint`,
    `verify_local_against_external_witness`, `verify_transparency_log`) that unconditionally
    outputs `REJECT_ROLLBACK` whenever `local_epoch < ext_epoch` or
    (`local_epoch == ext_epoch` and `local_tip_digest != ext_tip_digest`).
  - Zero `assert` statements (`python -O -B` invariant-safe), zero outbound network calls.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import secrets
import stat
import struct
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from jubilee_ai._ed25519 import (
    ed25519_is_valid_public_key,
    ed25519_public_key,
    ed25519_sign,
    ed25519_verify,
)
from jubilee_ai._guards import require_strict_int, require_utf8_str
from jubilee_ai.audit_ledger import (
    DEFAULT_MAX_JSON_BYTES,
    GENESIS_HASH,
    _interprocess_dir_lock,
    canonical_json_bytes,
    loads_strict_json,
    sha256_bytes,
)

ANCHOR_SCHEMA_VERSION: str = "jubilee.external_anchor.v3"
ANCHOR_SIGN_DOMAIN: bytes = b"jubilee_v3_external_anchor:v1"
ANCHOR_HASH_DOMAIN: bytes = b"jubilee_v3_anchor_entry:v1"
_U64_MAX: int = (1 << 64) - 1
_LOWER_HEX: frozenset[str] = frozenset("0123456789abcdef")

_CHECKPOINT_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "witness_id",
        "store_key",
        "log_index",
        "snapshot_epoch",
        "commit_epoch",
        "tip_digest",
        "prev_log_hash",
        "entry_hash",
        "witness_public_key_hex",
        "witness_ed25519_signature",
    }
)


class ExternalAnchorError(ValueError):
    """Base fail-closed error for external monotonic anchor operations."""


class ExternalAnchorRollbackError(ExternalAnchorError):
    """Raised when a write attempts epoch regression or equal-epoch tip equivocation."""


def _is_lower_hex(value: Any, length: int) -> bool:
    return type(value) is str and len(value) == length and all(ch in _LOWER_HEX for ch in value)


def _const_time_hex_eq(a: str, b: str, *, length: int) -> bool:
    if not _is_lower_hex(a, length) or not _is_lower_hex(b, length):
        return False
    return hmac.compare_digest(a.encode("ascii"), b.encode("ascii"))


def _pack_typed_fields(*fields: bytes | str | int) -> bytes:
    """Injective length-prefixed, type-tagged binary framing (zero concatenation ambiguity)."""
    parts: List[bytes] = [struct.pack("<I", len(fields))]
    for item in fields:
        if isinstance(item, bool):
            raise TypeError("Boolean values are forbidden in canonical anchor framing.")
        if isinstance(item, int):
            if item < 0 or item > _U64_MAX:
                raise ValueError(f"Integer field {item} outside uint64 range [0, {_U64_MAX}].")
            parts.append(b"U")
            parts.append(struct.pack("<IQ", 8, item))
        elif isinstance(item, (bytes, bytearray, memoryview)):
            raw = bytes(item)
            parts.append(b"B")
            parts.append(struct.pack("<I", len(raw)))
            parts.append(raw)
        elif isinstance(item, str) and not isinstance(item, Enum):
            clean = require_utf8_str(item, "anchor_str")
            raw = clean.encode("utf-8")
            parts.append(b"S")
            parts.append(struct.pack("<I", len(raw)))
            parts.append(raw)
        else:
            raise TypeError(f"Unsupported anchor field type: {type(item).__name__}.")
    return b"".join(parts)


def _compute_entry_hash(
    *,
    schema_version: str,
    witness_id: str,
    store_key: str,
    log_index: int,
    snapshot_epoch: int,
    commit_epoch: int,
    tip_digest: str,
    prev_log_hash: str,
) -> str:
    msg = _pack_typed_fields(
        ANCHOR_HASH_DOMAIN,
        schema_version,
        witness_id,
        store_key,
        log_index,
        snapshot_epoch,
        commit_epoch,
        tip_digest,
        prev_log_hash,
    )
    return hashlib.sha256(msg).hexdigest()


def _signing_message_for_checkpoint(
    *,
    schema_version: str,
    witness_id: str,
    store_key: str,
    log_index: int,
    snapshot_epoch: int,
    commit_epoch: int,
    tip_digest: str,
    prev_log_hash: str,
    entry_hash: str,
) -> bytes:
    return _pack_typed_fields(
        ANCHOR_SIGN_DOMAIN,
        schema_version,
        witness_id,
        store_key,
        log_index,
        snapshot_epoch,
        commit_epoch,
        tip_digest,
        prev_log_hash,
        entry_hash,
    )


def _validate_tip_digest(tip_digest: Any, name: str = "tip_digest") -> str:
    if not _is_lower_hex(tip_digest, 64):
        raise ValueError(f"{name} must be a 64-char lowercase ASCII SHA-256 hex digest.")
    return str(tip_digest)


@dataclass(frozen=True)
class SignedAnchorCheckpoint:
    """Immutable Ed25519-signed checkpoint emitted by an external monotonic transparency witness."""

    schema_version: str
    witness_id: str
    store_key: str
    log_index: int
    snapshot_epoch: int
    commit_epoch: int
    tip_digest: str
    prev_log_hash: str
    entry_hash: str
    witness_public_key_hex: str
    witness_ed25519_signature: str

    def __post_init__(self) -> None:
        schema_v = require_utf8_str(self.schema_version, "schema_version", allow_empty=False, max_bytes=128)
        if schema_v != ANCHOR_SCHEMA_VERSION:
            raise ValueError(f"Unsupported checkpoint schema_version {schema_v!r}.")
        require_utf8_str(self.witness_id, "witness_id", allow_empty=False, max_bytes=256)
        require_utf8_str(self.store_key, "store_key", allow_empty=False, max_bytes=512)
        require_strict_int(self.log_index, "log_index", min_value=0, max_value=_U64_MAX)
        snap_ep = require_strict_int(self.snapshot_epoch, "snapshot_epoch", min_value=0, max_value=_U64_MAX)
        comm_ep = require_strict_int(self.commit_epoch, "commit_epoch", min_value=0, max_value=_U64_MAX)
        if comm_ep < snap_ep:
            raise ValueError(f"commit_epoch ({comm_ep}) < snapshot_epoch ({snap_ep}).")
        _validate_tip_digest(self.tip_digest, "tip_digest")
        _validate_tip_digest(self.prev_log_hash, "prev_log_hash")
        _validate_tip_digest(self.entry_hash, "entry_hash")
        if not _is_lower_hex(self.witness_public_key_hex, 64):
            raise ValueError("witness_public_key_hex must be 64 lowercase hex chars.")
        if not _is_lower_hex(self.witness_ed25519_signature, 128):
            raise ValueError("witness_ed25519_signature must be 128 lowercase hex chars.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "witness_id": self.witness_id,
            "store_key": self.store_key,
            "log_index": self.log_index,
            "snapshot_epoch": self.snapshot_epoch,
            "commit_epoch": self.commit_epoch,
            "tip_digest": self.tip_digest,
            "prev_log_hash": self.prev_log_hash,
            "entry_hash": self.entry_hash,
            "witness_public_key_hex": self.witness_public_key_hex,
            "witness_ed25519_signature": self.witness_ed25519_signature,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SignedAnchorCheckpoint":
        if not isinstance(data, Mapping):
            raise ValueError(f"Checkpoint must be a mapping, got {type(data).__name__}.")
        keys = set(data.keys())
        if keys != _CHECKPOINT_REQUIRED_KEYS:
            missing = sorted(_CHECKPOINT_REQUIRED_KEYS - keys)
            extra = sorted(keys - _CHECKPOINT_REQUIRED_KEYS)
            raise ValueError(f"Checkpoint keys mismatch (missing={missing}, extra={extra}).")
        schema_v = require_utf8_str(data["schema_version"], "schema_version", allow_empty=False, max_bytes=128)
        if schema_v != ANCHOR_SCHEMA_VERSION:
            raise ValueError(f"Unsupported checkpoint schema_version {schema_v!r}.")
        wid = require_utf8_str(data["witness_id"], "witness_id", allow_empty=False, max_bytes=256)
        skey = require_utf8_str(data["store_key"], "store_key", allow_empty=False, max_bytes=512)
        log_idx = require_strict_int(data["log_index"], "log_index", min_value=0, max_value=_U64_MAX)
        snap_ep = require_strict_int(data["snapshot_epoch"], "snapshot_epoch", min_value=0, max_value=_U64_MAX)
        comm_ep = require_strict_int(data["commit_epoch"], "commit_epoch", min_value=0, max_value=_U64_MAX)
        if comm_ep < snap_ep:
            raise ValueError(f"commit_epoch ({comm_ep}) < snapshot_epoch ({snap_ep}).")
        tip_d = _validate_tip_digest(data["tip_digest"], "tip_digest")
        prev_h = _validate_tip_digest(data["prev_log_hash"], "prev_log_hash")
        entry_h = _validate_tip_digest(data["entry_hash"], "entry_hash")
        pub_hex = data["witness_public_key_hex"]
        sig_hex = data["witness_ed25519_signature"]
        if not _is_lower_hex(pub_hex, 64):
            raise ValueError("witness_public_key_hex must be 64 lowercase hex chars.")
        if not _is_lower_hex(sig_hex, 128):
            raise ValueError("witness_ed25519_signature must be 128 lowercase hex chars.")
        return cls(
            schema_version=schema_v,
            witness_id=wid,
            store_key=skey,
            log_index=log_idx,
            snapshot_epoch=snap_ep,
            commit_epoch=comm_ep,
            tip_digest=tip_d,
            prev_log_hash=prev_h,
            entry_hash=entry_h,
            witness_public_key_hex=str(pub_hex),
            witness_ed25519_signature=str(sig_hex),
        )


def _parse_and_verify_signed_checkpoint(
    checkpoint: SignedAnchorCheckpoint | Mapping[str, Any],
    *,
    expected_public_key_hex: str,
    expected_store_key: Optional[str] = None,
    expected_witness_id: Optional[str] = None,
) -> Tuple[bool, str, Optional[SignedAnchorCheckpoint]]:
    """Single-parse fail-closed RFC 8032 Ed25519 verifier eliminating Mapping TOCTOU double-reads."""
    if not _is_lower_hex(expected_public_key_hex, 64):
        return False, "WALL_F3_INVALID_EXPECTED_PUBLIC_KEY", None
    expected_pub_bytes = bytes.fromhex(expected_public_key_hex)
    if not ed25519_is_valid_public_key(expected_pub_bytes):
        return False, "WALL_F3_SMALL_ORDER_OR_INVALID_PUBLIC_KEY", None

    try:
        if isinstance(checkpoint, SignedAnchorCheckpoint):
            # Re-validate even if constructed via object.__new__ bypass
            cp = SignedAnchorCheckpoint.from_dict(checkpoint.to_dict())
        else:
            cp = SignedAnchorCheckpoint.from_dict(checkpoint)
    except (TypeError, ValueError):
        return False, "WALL_F3_MALFORMED_CHECKPOINT", None

    if not _const_time_hex_eq(cp.witness_public_key_hex, expected_public_key_hex, length=64):
        return False, "WALL_F3_WITNESS_PUBLIC_KEY_MISMATCH", None
    if expected_store_key is not None and cp.store_key != expected_store_key:
        return False, "WALL_F3_STORE_KEY_MISMATCH", None
    if expected_witness_id is not None and cp.witness_id != expected_witness_id:
        return False, "WALL_F3_WITNESS_ID_MISMATCH", None
    if cp.log_index == 0 and not _const_time_hex_eq(cp.prev_log_hash, GENESIS_HASH, length=64):
        return False, "WALL_F3_GENESIS_PREV_HASH_INVALID", None

    recomputed_hash = _compute_entry_hash(
        schema_version=cp.schema_version,
        witness_id=cp.witness_id,
        store_key=cp.store_key,
        log_index=cp.log_index,
        snapshot_epoch=cp.snapshot_epoch,
        commit_epoch=cp.commit_epoch,
        tip_digest=cp.tip_digest,
        prev_log_hash=cp.prev_log_hash,
    )
    if not _const_time_hex_eq(cp.entry_hash, recomputed_hash, length=64):
        return False, "WALL_F3_ENTRY_HASH_MISMATCH", None

    msg = _signing_message_for_checkpoint(
        schema_version=cp.schema_version,
        witness_id=cp.witness_id,
        store_key=cp.store_key,
        log_index=cp.log_index,
        snapshot_epoch=cp.snapshot_epoch,
        commit_epoch=cp.commit_epoch,
        tip_digest=cp.tip_digest,
        prev_log_hash=cp.prev_log_hash,
        entry_hash=cp.entry_hash,
    )
    sig_bytes = bytes.fromhex(cp.witness_ed25519_signature)
    if not ed25519_verify(expected_pub_bytes, msg, sig_bytes):
        return False, "WALL_F3_INVALID_WITNESS_SIGNATURE", None
    return True, "OK", cp


def verify_signed_checkpoint(
    checkpoint: SignedAnchorCheckpoint | Mapping[str, Any],
    *,
    expected_public_key_hex: str,
    expected_store_key: Optional[str] = None,
    expected_witness_id: Optional[str] = None,
) -> Tuple[bool, str]:
    """Offline zero-secret RFC 8032 Ed25519 verification of a single `SignedAnchorCheckpoint`."""
    ok, reason, _ = _parse_and_verify_signed_checkpoint(
        checkpoint,
        expected_public_key_hex=expected_public_key_hex,
        expected_store_key=expected_store_key,
        expected_witness_id=expected_witness_id,
    )
    return ok, reason


def verify_transparency_log(
    entries: Sequence[SignedAnchorCheckpoint | Mapping[str, Any]],
    *,
    expected_public_key_hex: str,
    expected_store_key: Optional[str] = None,
    expected_witness_id: Optional[str] = None,
) -> Tuple[bool, str]:
    """Audit a complete append-only external transparency log from genesis (`log_index = 0`).

    Verifies:
      - Valid expected Ed25519 public key (even on empty logs!)
      - Sequence container type (`list` / `tuple`, rejecting dicts & non-iterables)
      - Every entry's Ed25519 signature & canonical `entry_hash` (single-parse, TOCTOU-free)
      - Exact contiguous `log_index = 0, 1, ..., n-1` and `prev_log_hash` chaining
      - Non-decreasing `(snapshot_epoch, commit_epoch)` monotonicity
      - Zero equal-epoch tip equivocation (`commit_epoch == prev.commit_epoch -> tip_digest == prev.tip_digest`)
    """
    if not _is_lower_hex(expected_public_key_hex, 64):
        return False, "WALL_F3_INVALID_EXPECTED_PUBLIC_KEY"
    if not ed25519_is_valid_public_key(bytes.fromhex(expected_public_key_hex)):
        return False, "WALL_F3_SMALL_ORDER_OR_INVALID_PUBLIC_KEY"
    if not isinstance(entries, (list, tuple)):
        return False, "WALL_F3_INVALID_LOG_CONTAINER"
    prev_cp: Optional[SignedAnchorCheckpoint] = None
    for idx, raw in enumerate(entries):
        ok, reason, cp = _parse_and_verify_signed_checkpoint(
            raw,
            expected_public_key_hex=expected_public_key_hex,
            expected_store_key=expected_store_key,
            expected_witness_id=expected_witness_id,
        )
        if not ok or cp is None:
            return False, f"{reason}@index_{idx}"
        if cp.log_index != idx:
            return False, f"WALL_F3_LOG_INDEX_DISCONTINUITY@index_{idx}"
        if prev_cp is None:
            if not _const_time_hex_eq(cp.prev_log_hash, GENESIS_HASH, length=64):
                return False, "WALL_F3_GENESIS_PREV_HASH_INVALID"
            if expected_store_key is None:
                expected_store_key = cp.store_key
            if expected_witness_id is None:
                expected_witness_id = cp.witness_id
        else:
            if not _const_time_hex_eq(cp.prev_log_hash, prev_cp.entry_hash, length=64):
                return False, f"WALL_F3_LOG_HASH_CHAIN_BROKEN@index_{idx}"
            if cp.commit_epoch < prev_cp.commit_epoch or cp.snapshot_epoch < prev_cp.snapshot_epoch:
                return False, f"WALL_F3_LOG_NONMONOTONIC_EPOCH@index_{idx}"
            if cp.commit_epoch == prev_cp.commit_epoch and not _const_time_hex_eq(
                cp.tip_digest, prev_cp.tip_digest, length=64
            ):
                return False, f"WALL_F3_LOG_EQUIVOCATION_AT_EPOCH@index_{idx}"
        prev_cp = cp
    return True, "OK"


def verify_local_against_external_witness(
    *,
    local_epoch: int,
    local_tip_digest: str,
    checkpoint: Optional[SignedAnchorCheckpoint | Mapping[str, Any]],
    expected_public_key_hex: str,
    expected_store_key: Optional[str] = None,
    expected_witness_id: Optional[str] = None,
    local_store_key: Optional[str] = None,
    local_integrity_ok: bool = True,
) -> Dict[str, Any]:
    """Fail-closed Wall F3 verifier matching Lean `ExternalAnchorF3.verifyWithExternalWitness`."""
    if checkpoint is None:
        return {
            "verdict": "REJECT_INVALID_WITNESS",
            "reason_code": "WALL_F3_MISSING_WITNESS",
            "witness_verified": False,
            "local_epoch": local_epoch,
            "external_epoch": None,
        }

    eff_store_key = expected_store_key if expected_store_key is not None else local_store_key

    # 1. Authenticate the external witness against expected_store_key FIRST (matching Lean ExternalAnchorF3.lean:222-240).
    ok, reason, cp = _parse_and_verify_signed_checkpoint(
        checkpoint,
        expected_public_key_hex=expected_public_key_hex,
        expected_store_key=eff_store_key,
        expected_witness_id=expected_witness_id,
    )
    if not ok or cp is None:
        return {
            "verdict": "REJECT_INVALID_WITNESS",
            "reason_code": reason,
            "witness_verified": False,
            "local_epoch": local_epoch,
            "external_epoch": None,
        }

    try:
        loc_ep = require_strict_int(local_epoch, "local_epoch", min_value=0, max_value=_U64_MAX)
    except (TypeError, ValueError):
        return {
            "verdict": "REJECT_CORRUPT_LOCAL",
            "reason_code": "WALL_F3_INVALID_LOCAL_EPOCH",
            "witness_verified": True,
            "local_epoch": local_epoch,
            "external_epoch": cp.commit_epoch,
        }

    # 2. Unconditionally classify stale/equivocating local claims as REJECT_ROLLBACK before local integrity/store-key checks.
    if loc_ep < cp.commit_epoch:
        return {
            "verdict": "REJECT_ROLLBACK",
            "reason_code": "WALL_F3_ROLLBACK_EPOCH_LT_EXTERNAL",
            "witness_verified": True,
            "local_epoch": loc_ep,
            "external_epoch": cp.commit_epoch,
            "external_tip_digest": cp.tip_digest,
        }

    if loc_ep == cp.commit_epoch:
        if not isinstance(local_tip_digest, str) or not _const_time_hex_eq(local_tip_digest, cp.tip_digest, length=64):
            return {
                "verdict": "REJECT_ROLLBACK",
                "reason_code": "WALL_F3_ROLLBACK_TIP_MISMATCH_AT_EPOCH",
                "witness_verified": True,
                "local_epoch": loc_ep,
                "external_epoch": cp.commit_epoch,
                "external_tip_digest": cp.tip_digest,
            }

    # 3. Reject corrupt local disk state or mismatched local store_key as REJECT_CORRUPT_LOCAL (`W1-11-S03-F06`).
    if not isinstance(local_integrity_ok, bool) or not local_integrity_ok:
        return {
            "verdict": "REJECT_CORRUPT_LOCAL",
            "reason_code": "WALL_F3_LOCAL_INTEGRITY_FAILED",
            "witness_verified": True,
            "local_epoch": loc_ep,
            "external_epoch": cp.commit_epoch,
            "external_tip_digest": cp.tip_digest,
        }

    if expected_store_key is not None and local_store_key is not None and expected_store_key != local_store_key:
        return {
            "verdict": "REJECT_CORRUPT_LOCAL",
            "reason_code": "WALL_F3_LOCAL_STORE_KEY_MISMATCH",
            "witness_verified": True,
            "local_epoch": loc_ep,
            "external_epoch": cp.commit_epoch,
            "external_tip_digest": cp.tip_digest,
        }

    if loc_ep > cp.commit_epoch:
        return {
            "verdict": "REJECT_UNANCHORED_LOCAL",
            "reason_code": "WALL_F3_UNANCHORED_LOCAL_AHEAD",
            "witness_verified": True,
            "local_epoch": loc_ep,
            "external_epoch": cp.commit_epoch,
            "external_tip_digest": cp.tip_digest,
        }

    return {
        "verdict": "ACCEPT",
        "reason_code": "OK",
        "witness_verified": True,
        "local_epoch": loc_ep,
        "external_epoch": cp.commit_epoch,
        "external_tip_digest": cp.tip_digest,
        "log_index": cp.log_index,
        "entry_hash": cp.entry_hash,
    }


class ExternalMonotonicAnchor:
    """Offline-verifiable external monotonic transparency log + Ed25519 checkpoint witness.

    Conforms to `jubilee_ai.audit_ledger.ExternalAnchorBackend` (`read_anchor`, `write_anchor`)
    while maintaining an independently signed append-only transparency log per `store_key`.
    In production, this object's state lives in an independent failure domain (e.g., hardware
    TPM 2.0 monotonic NV counter, remote HSM/KMS conditional-write ledger, or transparency log)
    so local host disk snapshot rollbacks CANNOT roll back this witness.
    """

    def __init__(
        self,
        *,
        witness_seed32: bytes,
        witness_id: str = "jubilee-v3-tpm-witness-01",
        log_path: Optional[Path | str] = None,
    ) -> None:
        if not isinstance(witness_seed32, (bytes, bytearray, memoryview)):
            raise TypeError(f"witness_seed32 must be bytes-like, got {type(witness_seed32).__name__}.")
        raw_seed = bytes(witness_seed32)
        if len(raw_seed) != 32:
            raise ValueError(f"witness_seed32 must be exactly 32 bytes (got {len(raw_seed)}).")
        if len(set(raw_seed)) < 2:
            raise ValueError("witness_seed32 must not be degenerate constant/all-zero bytes.")
        self._seed32: bytes = raw_seed
        self._pub_bytes: bytes = ed25519_public_key(self._seed32)
        if not ed25519_is_valid_public_key(self._pub_bytes):
            raise RuntimeError("Derived Ed25519 witness public key failed subgroup validation.")
        self._pub_hex: str = self._pub_bytes.hex()
        self._witness_id: str = require_utf8_str(witness_id, "witness_id", allow_empty=False, max_bytes=256)
        self._lock: threading.RLock = threading.RLock()
        self._logs: Dict[str, List[SignedAnchorCheckpoint]] = {}
        self._log_path: Optional[Path] = Path(log_path) if log_path is not None else None
        if self._log_path is not None:
            self._verify_safe_log_path(self._log_path, must_exist=False)
            with self._log_io_lock():
                if self._log_path.exists():
                    self._load_persisted_log_locked()

    @staticmethod
    def _verify_safe_log_path(log_path: Path, *, must_exist: bool = False) -> Optional[os.stat_result]:
        """Reject symlinks, NTFS directory junctions / reparse points, hardlinks, non-regular files & oversized logs (`W1-11-S06-F05`)."""
        abs_p = Path(os.path.abspath(str(log_path)))
        cur = abs_p.parent
        visited: set[str] = set()
        while True:
            cur_s = str(cur)
            if cur_s in visited:
                break
            visited.add(cur_s)
            try:
                pst = os.lstat(cur)
            except FileNotFoundError:
                pst = None
            except OSError as exc:
                raise ExternalAnchorError(f"Unsafe external anchor parent path {cur_s!r}: {exc}") from exc
            if pst is not None:
                if stat.S_ISLNK(pst.st_mode):
                    raise ExternalAnchorError(f"Unsafe symlink in external anchor parent directory: {cur_s!r}.")
                if os.name == "nt" and bool(getattr(pst, "st_file_attributes", 0) & 0x0400):
                    if cur.parent != cur:
                        raise ExternalAnchorError(
                            f"Unsafe Windows junction/reparse point in external anchor parent directory: {cur_s!r}."
                        )
            if cur.parent == cur:
                break
            cur = cur.parent

        try:
            st = os.lstat(abs_p)
        except FileNotFoundError:
            if must_exist:
                raise ExternalAnchorError(f"External anchor log missing: {abs_p.name!r}.")
            return None
        except OSError as exc:
            raise ExternalAnchorError(f"Cannot stat external anchor log {abs_p.name!r}: {exc}") from exc
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise ExternalAnchorError(f"Unsafe symlink or non-regular external anchor log: {abs_p.name!r}.")
        if os.name == "nt" and bool(getattr(st, "st_file_attributes", 0) & 0x0400):
            raise ExternalAnchorError(f"Unsafe Windows reparse point on external anchor log: {abs_p.name!r}.")
        if st.st_nlink > 1:
            raise ExternalAnchorError(
                f"Unsafe hardlinked external anchor log {abs_p.name!r} (nlink={st.st_nlink})."
            )
        if st.st_size > DEFAULT_MAX_JSON_BYTES:
            raise ExternalAnchorError(
                f"External anchor log {abs_p.name!r} exceeds max size ({st.st_size} > {DEFAULT_MAX_JSON_BYTES})."
            )
        return st

    @classmethod
    def _read_log_bytes_safe(cls, log_path: Path) -> bytes:
        """Bounded, fd-verified read rejecting symlinks, junctions, hardlinks, and > DEFAULT_MAX_JSON_BYTES."""
        cls._verify_safe_log_path(log_path, must_exist=True)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        try:
            fd = os.open(str(log_path), flags)
        except OSError as exc:
            raise ExternalAnchorError(f"Cannot safely open external anchor log: {exc}") from exc
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode) or fst.st_nlink > 1:
                raise ExternalAnchorError(
                    f"Unsafe non-regular or hardlinked external anchor log (nlink={fst.st_nlink})."
                )
            if fst.st_size > DEFAULT_MAX_JSON_BYTES:
                raise ExternalAnchorError(
                    f"External anchor log exceeds max size ({fst.st_size} > {DEFAULT_MAX_JSON_BYTES})."
                )
            chunks: List[bytes] = []
            total = 0
            while True:
                rem = DEFAULT_MAX_JSON_BYTES - total + 1
                chunk = os.read(fd, min(rem, 1024 * 1024))
                if not chunk:
                    break
                total += len(chunk)
                if total > DEFAULT_MAX_JSON_BYTES:
                    raise ExternalAnchorError(
                        f"External anchor log exceeded max size ({DEFAULT_MAX_JSON_BYTES} bytes) during read."
                    )
                chunks.append(chunk)
            return b"".join(chunks)
        finally:
            os.close(fd)

    @contextlib.contextmanager
    def _log_io_lock(self) -> Iterator[None]:
        if self._log_path is None:
            yield
            return
        self._verify_safe_log_path(self._log_path, must_exist=False)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with _interprocess_dir_lock(self._log_path.parent):
            yield

    @classmethod
    def generate(
        cls,
        *,
        witness_id: str = "jubilee-v3-tpm-witness-01",
        log_path: Optional[Path | str] = None,
    ) -> "ExternalMonotonicAnchor":
        return cls(witness_seed32=secrets.token_bytes(32), witness_id=witness_id, log_path=log_path)

    @classmethod
    def from_seed_material(
        cls,
        seed_material: bytes,
        *,
        witness_id: str = "jubilee-v3-tpm-witness-01",
        log_path: Optional[Path | str] = None,
    ) -> "ExternalMonotonicAnchor":
        if not isinstance(seed_material, (bytes, bytearray, memoryview)):
            raise TypeError("seed_material must be bytes-like.")
        raw = bytes(seed_material)
        if len(raw) < 8 or len(set(raw)) < 2:
            raise ValueError("seed_material must be >= 8 non-degenerate bytes.")
        wid = require_utf8_str(witness_id, "witness_id", allow_empty=False, max_bytes=256)
        derived = hashlib.sha256(_pack_typed_fields(b"jubilee_v3_witness_kdf:v1", wid, raw)).digest()
        return cls(witness_seed32=derived, witness_id=wid, log_path=log_path)

    @property
    def witness_id(self) -> str:
        return self._witness_id

    @property
    def public_key_hex(self) -> str:
        return self._pub_hex

    def _load_persisted_log_locked(self) -> None:
        if self._log_path is None:
            return
        raw_bytes = self._read_log_bytes_safe(self._log_path)
        try:
            doc = loads_strict_json(raw_bytes)
        except (ValueError, TypeError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ExternalAnchorError(f"Persisted external transparency log is malformed JSON: {exc}") from exc
        if not isinstance(doc, dict) or doc.get("schema_version") != ANCHOR_SCHEMA_VERSION:
            raise ExternalAnchorError("Persisted external transparency log has invalid schema.")
        if doc.get("witness_id") != self._witness_id or not _const_time_hex_eq(
            str(doc.get("witness_public_key_hex", "")), self._pub_hex, length=64
        ):
            raise ExternalAnchorError("Persisted external transparency log witness identity mismatch.")
        stores = doc.get("stores")
        if not isinstance(stores, dict):
            raise ExternalAnchorError("Persisted external transparency log missing 'stores' object.")
        loaded: Dict[str, List[SignedAnchorCheckpoint]] = {}
        for skey, raw_entries in stores.items():
            try:
                require_utf8_str(skey, "store_key", allow_empty=False, max_bytes=512)
            except (TypeError, ValueError) as exc:
                raise ExternalAnchorError(f"Persisted transparency log has invalid store key {skey!r}: {exc}") from exc
            if not isinstance(raw_entries, list):
                raise ExternalAnchorError(f"Store {skey!r} log entries must be a list.")
            ok, reason = verify_transparency_log(
                raw_entries,
                expected_public_key_hex=self._pub_hex,
                expected_store_key=skey,
                expected_witness_id=self._witness_id,
            )
            if not ok:
                raise ExternalAnchorError(f"Persisted transparency log verification failed for {skey!r}: {reason}")
            loaded[skey] = [SignedAnchorCheckpoint.from_dict(e) for e in raw_entries]
        for skey, mem_entries in self._logs.items():
            if not mem_entries:
                continue
            disk_entries = loaded.get(skey)
            if not disk_entries or len(disk_entries) < len(mem_entries):
                raise ExternalAnchorRollbackError(
                    f"ANTI_ROLLBACK_VIOLATION: persisted anchor log regressed for store {skey!r}."
                )
            for idx, m_cp in enumerate(mem_entries):
                if disk_entries[idx].entry_hash != m_cp.entry_hash:
                    raise ExternalAnchorRollbackError(
                        f"EQUIVOCATION_CONFLICT: persisted anchor log diverged at index {idx} for store {skey!r}."
                    )
        self._logs = loaded

    def _persist_log_locked(self) -> None:
        if self._log_path is None:
            return
        self._verify_safe_log_path(self._log_path, must_exist=False)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "schema_version": ANCHOR_SCHEMA_VERSION,
            "witness_id": self._witness_id,
            "witness_public_key_hex": self._pub_hex,
            "stores": {
                skey: [cp.to_dict() for cp in entries]
                for skey, entries in sorted(self._logs.items())
            },
        }
        payload = canonical_json_bytes(doc)
        tmp_path = self._log_path.parent / f"{self._log_path.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}"
        try:
            with open(tmp_path, "wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self._log_path)
        except Exception:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise

    def latest_checkpoint(self, store_key: str) -> Optional[SignedAnchorCheckpoint]:
        skey = require_utf8_str(store_key, "store_key", allow_empty=False, max_bytes=512)
        with self._lock:
            with self._log_io_lock():
                if self._log_path is not None:
                    if self._log_path.exists():
                        self._load_persisted_log_locked()
                    elif any(self._logs.values()):
                        raise ExternalAnchorRollbackError(
                            "ANTI_ROLLBACK_VIOLATION: persisted external anchor log was deleted from disk."
                        )
                entries = self._logs.get(skey)
                if not entries:
                    return None
                return entries[-1]

    def export_log(self, store_key: str) -> List[Dict[str, Any]]:
        skey = require_utf8_str(store_key, "store_key", allow_empty=False, max_bytes=512)
        with self._lock:
            with self._log_io_lock():
                if self._log_path is not None:
                    if self._log_path.exists():
                        self._load_persisted_log_locked()
                    elif any(self._logs.values()):
                        raise ExternalAnchorRollbackError(
                            "ANTI_ROLLBACK_VIOLATION: persisted external anchor log was deleted from disk."
                        )
                return [cp.to_dict() for cp in self._logs.get(skey, [])]

    def publish_checkpoint(
        self,
        store_key: str,
        snapshot_epoch: int,
        commit_epoch: int,
        tip_digest: str,
    ) -> SignedAnchorCheckpoint:
        """Append a strictly monotonic Ed25519-signed checkpoint (rejects rollback & equivocation)."""
        skey = require_utf8_str(store_key, "store_key", allow_empty=False, max_bytes=512)
        snap_ep = require_strict_int(snapshot_epoch, "snapshot_epoch", min_value=0, max_value=_U64_MAX)
        comm_ep = require_strict_int(commit_epoch, "commit_epoch", min_value=0, max_value=_U64_MAX)
        if comm_ep < snap_ep:
            raise ExternalAnchorError(f"commit_epoch ({comm_ep}) < snapshot_epoch ({snap_ep}).")
        tip_s = _validate_tip_digest(tip_digest, "tip_digest")

        with self._lock:
            with self._log_io_lock():
                # Reload and verify latest disk state under interprocess lock BEFORE monotonicity check (`W1-11-S06-F05`, `W2-07-S05-F09`)!
                if self._log_path is not None:
                    if self._log_path.exists():
                        self._load_persisted_log_locked()
                    elif any(self._logs.values()):
                        raise ExternalAnchorRollbackError(
                            "ANTI_ROLLBACK_VIOLATION: persisted external anchor log was deleted from disk."
                        )
                existed = skey in self._logs
                entries = self._logs.get(skey, [])
                if entries:
                    prev = entries[-1]
                    if comm_ep < prev.commit_epoch or snap_ep < prev.snapshot_epoch:
                        raise ExternalAnchorRollbackError(
                            f"ANTI_ROLLBACK_VIOLATION: external anchor cannot regress from "
                            f"({prev.snapshot_epoch}, {prev.commit_epoch}) to ({snap_ep}, {comm_ep})."
                        )
                    if comm_ep == prev.commit_epoch:
                        if not _const_time_hex_eq(tip_s, prev.tip_digest, length=64):
                            raise ExternalAnchorRollbackError(
                                f"EQUIVOCATION_CONFLICT: conflicting tip_digest at already-anchored epoch {comm_ep}."
                            )
                        if snap_ep == prev.snapshot_epoch:
                            return prev
                    log_index = prev.log_index + 1
                    prev_hash = prev.entry_hash
                else:
                    log_index = 0
                    prev_hash = GENESIS_HASH

                entry_hash = _compute_entry_hash(
                    schema_version=ANCHOR_SCHEMA_VERSION,
                    witness_id=self._witness_id,
                    store_key=skey,
                    log_index=log_index,
                    snapshot_epoch=snap_ep,
                    commit_epoch=comm_ep,
                    tip_digest=tip_s,
                    prev_log_hash=prev_hash,
                )
                msg = _signing_message_for_checkpoint(
                    schema_version=ANCHOR_SCHEMA_VERSION,
                    witness_id=self._witness_id,
                    store_key=skey,
                    log_index=log_index,
                    snapshot_epoch=snap_ep,
                    commit_epoch=comm_ep,
                    tip_digest=tip_s,
                    prev_log_hash=prev_hash,
                    entry_hash=entry_hash,
                )
                sig_hex = ed25519_sign(self._seed32, msg).hex()
                cp = SignedAnchorCheckpoint(
                    schema_version=ANCHOR_SCHEMA_VERSION,
                    witness_id=self._witness_id,
                    store_key=skey,
                    log_index=log_index,
                    snapshot_epoch=snap_ep,
                    commit_epoch=comm_ep,
                    tip_digest=tip_s,
                    prev_log_hash=prev_hash,
                    entry_hash=entry_hash,
                    witness_public_key_hex=self._pub_hex,
                    witness_ed25519_signature=sig_hex,
                )
                # Atomic commit: roll back in-memory state if disk persistence fails (kills W01-A05-F06!)
                if not existed:
                    self._logs[skey] = [cp]
                else:
                    entries.append(cp)
                try:
                    self._persist_log_locked()
                except Exception:
                    if not existed:
                        self._logs.pop(skey, None)
                    else:
                        entries.pop()
                    raise
                return cp

    # --- ExternalAnchorBackend protocol compatibility (`jubilee_ai.audit_ledger`) ---

    def read_anchor(self, store_key: str) -> Optional[Tuple[int, int, str]]:
        """Return `(snapshot_epoch, commit_epoch, tip_digest)` of the latest verified checkpoint."""
        cp = self.latest_checkpoint(store_key)
        if cp is None:
            return None
        ok, reason = verify_signed_checkpoint(
            cp,
            expected_public_key_hex=self._pub_hex,
            expected_store_key=store_key,
            expected_witness_id=self._witness_id,
        )
        if not ok:
            raise ExternalAnchorError(f"Stored external anchor failed self-verification: {reason}")
        return cp.snapshot_epoch, cp.commit_epoch, cp.tip_digest

    def write_anchor(
        self,
        store_key: str,
        snapshot_epoch: int,
        commit_epoch: int,
        tip_digest: str,
    ) -> None:
        """Monotonically advance the external witness anchor (called by `AtomicWALStore`)."""
        resolved_tip = tip_digest if tip_digest else sha256_bytes(b"EMPTY_TIP_PLACEHOLDER")
        self.publish_checkpoint(store_key, snapshot_epoch, commit_epoch, resolved_tip)


__all__ = [
    "ANCHOR_SCHEMA_VERSION",
    "ExternalAnchorError",
    "ExternalAnchorRollbackError",
    "ExternalMonotonicAnchor",
    "SignedAnchorCheckpoint",
    "verify_local_against_external_witness",
    "verify_signed_checkpoint",
    "verify_transparency_log",
]
