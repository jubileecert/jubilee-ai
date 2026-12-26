# SPDX-License-Identifier: Apache-2.0
"""D05 SPLICE Compressed Binary Merkle Radix Tree × D06 PORTICO Dual-Tree Proof Envelope.

Provides:
  - Canonical, order-independent, MSB-first compressed 256-bit binary Merkle radix tree
    (`Tip`, `Fork`, `ShardSummary`, `splice_patch`, `splice_cold`, `splice_prove`,
    `splice_verify`, `splice_top_tree`, `splice_distributed_proof`).
  - Single-witness two-root deletion proofs (`deleted_root` parameter in `splice_verify`),
    verified formally in `lean/JubileeSpliceD05.lean` (`deleteProof`, `deleteSingleton`,
    `canonical`, `graftCanonical`, `absent`).
  - Sequential batch/cascade deletion proof chains (`splice_prove_batch_delete`,
    `splice_verify_batch_delete`).
  - Fused `SPLICE × PORTICO` Dual-Tree Cryptographic Envelope (`SpliceDualTreeProof`,
    `build_dual_tree_deletion_proof`, `verify_dual_tree_deletion_proof`) binding live-tree
    deletion (`old_live -> new_live`) AND symmetric reverse dead-tree tombstone insertion
    (`new_dead -> old_dead`) under a single RFC 8032 Ed25519 signature (`~1.1-1.4 KiB`
    at `N = 2,000`, `O(log N)` update, `< 100 us` offline verification).

Zero `assert` statements (`python -O -B` safe). All wire integers are big-endian.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from hashlib import sha256
import hmac
from struct import pack, unpack_from
from typing import Callable, Iterator, Mapping, Optional, Sequence, Tuple, Union

from ._ed25519 import ed25519_public_key, ed25519_sign, ed25519_verify

SPLICE_KEY_SPACE: int = 1 << 256
SPLICE_EMPTY_HASH: bytes = sha256(b"\x00").digest()
SPLICE_BLOCKED_VALUE: bytes = sha256(b"JUBILEE-SPLICE-BLOCKED-V1\x00").digest()
SPLICE_DUAL_TREE_MAGIC: bytes = b"SP02"
SPLICE_DUAL_TREE_DOMAIN_TAG: bytes = b"JUBILEE-SPLICE-PORTICO-V1\x00"
_MAX_PROOF_BYTES: int = 72 + 33 * 256
_MAX_DOMAIN_TAG_BYTES: int = 128


def _is_digest32(value: object) -> bool:
    return type(value) is bytes and len(value) == 32


def _require_digest32(value: object, name: str) -> bytes:
    if not _is_digest32(value):
        raise ValueError(f"{name} must be exactly 32 raw bytes.")
    return value  # type: ignore[return-value]


def _require_key_int(k: object, name: str = "key") -> int:
    if type(k) is not int or not (0 <= k < SPLICE_KEY_SPACE):
        raise ValueError(f"{name} must be an int in [0, 2^256).")
    return k


def _require_u64(i: object, name: str = "value") -> int:
    if type(i) is not int or not (0 <= i < (1 << 64)):
        raise ValueError(f"{name} must be an int in [0, 2^64).")
    return i


def _sha256(blob: bytes) -> bytes:
    return sha256(blob).digest()


def splice_u64(i: int) -> bytes:
    """Encode an unsigned 64-bit integer in canonical big-endian wire order."""
    return pack(">Q", _require_u64(i, "u64"))


def splice_frame(b: bytes) -> bytes:
    """Length-prefixed big-endian framing `u64(len(b)) || b`."""
    if type(b) is not bytes:
        raise ValueError("expected bytes for splice_frame")
    return splice_u64(len(b)) + b


def splice_text(s: str) -> bytes:
    """Strict UTF-8 length-prefixed framing rejecting non-str and lone surrogates."""
    if type(s) is not str:
        raise ValueError("expected strict str")
    try:
        raw = s.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError(f"invalid UTF-8 string: {exc}") from exc
    return splice_frame(raw)


def splice_key(item_id: str) -> int:
    """Domain-separated 256-bit SPLICE key integer derived from a non-empty UTF-8 item ID."""
    if type(item_id) is not str or not item_id:
        raise ValueError("item_id must be a non-empty strict str")
    return int.from_bytes(_sha256(b"\x10" + splice_text(item_id)), "big")


def splice_key_from_bytes(raw_key: bytes) -> int:
    """Domain-separated 256-bit SPLICE key integer derived from non-empty opaque bytes."""
    if type(raw_key) is not bytes or not raw_key:
        raise ValueError("raw_key must be non-empty bytes")
    return int.from_bytes(_sha256(b"\x14" + splice_frame(raw_key)), "big")


def splice_key_bytes(k: int) -> bytes:
    """Encode a 256-bit key integer as 32 big-endian bytes."""
    return _require_key_int(k).to_bytes(32, "big")


def splice_role(role_name: str) -> bytes:
    """Domain-separated 32-byte role digest derived from a non-empty UTF-8 role key."""
    if type(role_name) is not str or not role_name:
        raise ValueError("role_name must be a non-empty strict str")
    return _sha256(b"\x11" + splice_text(role_name))


def splice_tree_config(config_digest: bytes, kind: bytes) -> bytes:
    """Derive a domain-separated 32-byte tree config digest for `kind` (e.g. `b'L'` vs `b'D'`)."""
    cfg = _require_digest32(config_digest, "config_digest")
    if type(kind) is not bytes or not kind or len(kind) > 32:
        raise ValueError("kind must be non-empty bytes (<= 32 bytes)")
    return _sha256(b"\x12" + splice_frame(kind) + cfg)


def splice_leaf_hash(k: int, v: bytes) -> bytes:
    """Canonical SPLICE leaf digest `SHA256(0x01 || K(k) || v)`."""
    return _sha256(b"\x01" + splice_key_bytes(k) + _require_digest32(v, "leaf value"))


def splice_fork_hash(i: int, left_h: bytes, right_h: bytes) -> bytes:
    """Canonical SPLICE internal fork digest `SHA256(0x02 || byte(i) || left_h || right_h)`."""
    if type(i) is not int or not (0 <= i < 256):
        raise ValueError("fork bit index must be an int in [0, 255]")
    return _sha256(
        bytes((2, i))
        + _require_digest32(left_h, "left_h")
        + _require_digest32(right_h, "right_h")
    )


def splice_seal(cfg: bytes, n: int, h: bytes) -> bytes:
    """Seal tree root with domain config and leaf count: `SHA256(0x03 || cfg || u64(n) || h)`."""
    return _sha256(
        b"\x03"
        + _require_digest32(cfg, "cfg")
        + splice_u64(n)
        + _require_digest32(h, "root hash")
    )


@dataclass(frozen=True, slots=True)
class Tip:
    """Immutable leaf node in a compressed 256-bit MSB-first binary Merkle radix tree."""

    lo: int
    v: bytes
    slot: int
    h: bytes
    i: int = 256
    n: int = 1


@dataclass(frozen=True, slots=True)
class Fork:
    """Immutable internal branch node at global MSB bit index `i` (`0 <= i <= 255`)."""

    lo: int
    i: int
    left: "SpliceNode"
    right: "SpliceNode"
    h: bytes
    n: int


@dataclass(frozen=True, slots=True)
class ShardSummary:
    """Immutable shard root summary for zero-overhead canonical subtree grafting."""

    lo: int
    i: int
    n: int
    h: bytes


SpliceNode = Union[Tip, Fork, ShardSummary]
SpliceTree = Optional[Union[Tip, Fork]]


def splice_tip(k: int, v: bytes, slot: int = 0) -> Tip:
    """Construct a validated immutable `Tip` leaf node."""
    ki = _require_key_int(k, "key")
    vb = _require_digest32(v, "value")
    if type(slot) is not int or slot < 0:
        raise ValueError("slot must be a non-negative strict int")
    return Tip(ki, vb, slot, splice_leaf_hash(ki, vb))


def splice_fork(
    i: int,
    left: Optional[SpliceNode],
    right: Optional[SpliceNode],
) -> Optional[SpliceNode]:
    """Canonical path-compressing join (`empty` collapses to sibling; non-empty builds `Fork`)."""
    if left is None:
        return right
    if right is None:
        return left
    return Fork(left.lo, i, left, right, splice_fork_hash(i, left.h, right.h), left.n + right.n)


def splice_root(cfg: bytes, t: Optional[SpliceNode]) -> bytes:
    """Compute the sealed 32-byte SPLICE root commitment for tree `t` (or empty tree `None`)."""
    if t is None:
        return splice_seal(cfg, 0, SPLICE_EMPTY_HASH)
    return splice_seal(cfg, t.n, t.h)


def splice_patch(t: SpliceTree, delta: Mapping[int, Optional[Tip]]) -> SpliceTree:
    """Apply a batch of distinct `key -> Tip | None` updates in one `O(|delta| log N)` pass."""
    if not delta:
        return t
    validated: dict[int, Optional[Tip]] = {}
    for raw_k, raw_val in delta.items():
        ki = _require_key_int(raw_k, "delta key")
        if raw_val is not None:
            if type(raw_val) is not Tip or raw_val.lo != ki:
                raise ValueError("delta value must be None or a Tip matching its key")
        validated[ki] = raw_val
    ks = sorted(validated)

    def walk(old: SpliceTree, a: int, b: int) -> SpliceTree:
        if a == b:
            return old
        lo, hi = ks[a], ks[b - 1]
        i = 256 - (lo ^ hi).bit_length()
        if old is not None:
            i = min(i, old.i, 256 - (lo ^ old.lo).bit_length())
        if i == 256:
            return validated[lo]
        bit = 1 << (255 - i)
        cut = (lo & -bit) | bit
        m = bisect_left(ks, cut, a, b)
        if isinstance(old, Fork) and old.i == i:
            left: SpliceTree = old.left  # type: ignore[assignment]
            right: SpliceTree = old.right  # type: ignore[assignment]
        elif old is None or (old.lo & bit):
            left, right = None, old
        else:
            left, right = old, None
        return splice_fork(i, walk(left, a, m), walk(right, m, b))  # type: ignore[return-value]

    return walk(t, 0, len(ks))


def splice_cold(tips: Sequence[Tip]) -> SpliceTree:
    """Independent order-invariant cold tree construction (no mutation or `splice_patch`)."""
    if not tips:
        return None
    for x in tips:
        if type(x) is not Tip:
            raise ValueError("splice_cold expects a sequence of Tip instances")
    if len(tips) == 1:
        return tips[0]
    xs = [x.lo for x in tips]
    d = (min(xs) ^ max(xs)).bit_length()
    if not d:
        raise ValueError("duplicate key in splice_cold")
    left_items: list[Tip] = []
    right_items: list[Tip] = []
    shift = d - 1
    for x in tips:
        if (x.lo >> shift) & 1:
            right_items.append(x)
        else:
            left_items.append(x)
    return splice_fork(256 - d, splice_cold(left_items), splice_cold(right_items))  # type: ignore[return-value]


def splice_leaves(t: SpliceTree) -> Iterator[Tip]:
    """Yield all `Tip` leaves of `t` in canonical ascending 256-bit key order."""
    if isinstance(t, Fork):
        yield from splice_leaves(t.left)  # type: ignore[arg-type]
        yield from splice_leaves(t.right)  # type: ignore[arg-type]
    elif isinstance(t, Tip):
        yield t


def splice_find(t: SpliceTree, k: int) -> Optional[Tip]:
    """Look up exact 256-bit key `k` in `O(log N)`."""
    ki = _require_key_int(k)
    cur: Optional[SpliceNode] = t
    while isinstance(cur, Fork):
        cur = cur.right if (ki >> (255 - cur.i)) & 1 else cur.left
    if isinstance(cur, Tip) and cur.lo == ki:
        return cur
    return None


def splice_prove(t: SpliceTree, k: int) -> bytes:
    """Generate a compact compressed SPLICE inclusion/absence/two-root wire proof.

    Wire format:
      - Empty tree: `u64(0)` (8 bytes).
      - Non-empty tree: `u64(n) || K(terminal.lo) || terminal.v || (byte(i) || sibling_h)*`.
    """
    ki = _require_key_int(k)
    if t is None:
        return splice_u64(0)
    out = bytearray()
    n = t.n
    cur: SpliceNode = t
    while isinstance(cur, Fork):
        out.append(cur.i)
        if ki & (1 << (255 - cur.i)):
            out.extend(cur.left.h)
            cur = cur.right
        else:
            out.extend(cur.right.h)
            cur = cur.left
    if not isinstance(cur, Tip):
        raise ValueError("splice_prove requires a materialized Tip/Fork tree")
    return splice_u64(n) + splice_key_bytes(cur.lo) + cur.v + bytes(out)


def splice_verify(
    cfg: bytes,
    expected: bytes,
    k: int,
    value: Optional[bytes],
    proof: bytes,
    *,
    deleted_root: Optional[bytes] = None,
) -> bool:
    """Verify a SPLICE inclusion (`value != None`), absence (`value is None`), or exact
    singleton two-root edit (`value != None` and `deleted_root != None`) proof.

    Symmetric duality:
      - Live deletion: `splice_verify(cfg_live, old_live, k, v, prove(old_live, k), deleted_root=new_live)`
      - Dead insertion: `splice_verify(cfg_dead, new_dead, k, blocked, prove(new_dead, k), deleted_root=old_dead)`

    Fail-closed: returns `False` on any malformed type, length, index order, or digest mismatch.
    """
    if not _is_digest32(cfg) or not _is_digest32(expected):
        return False
    if type(k) is not int or not (0 <= k < SPLICE_KEY_SPACE):
        return False
    if value is not None and not _is_digest32(value):
        return False
    if deleted_root is not None and not _is_digest32(deleted_root):
        return False
    if type(proof) is not bytes or len(proof) < 8 or len(proof) > _MAX_PROOF_BYTES:
        return False

    n = int.from_bytes(proof[:8], "big")
    if n == 0:
        return (
            len(proof) == 8
            and value is None
            and deleted_root is None
            and hmac.compare_digest(expected, splice_root(cfg, None))
        )

    if len(proof) < 72:
        return False
    m, tail = divmod(len(proof) - 72, 33)
    if tail != 0 or m < 0 or m >= n or (m == 0) != (n == 1):
        return False

    j = int.from_bytes(proof[8:40], "big")
    v = proof[40:72]
    if (j == k) != (value is not None):
        return False
    if value is not None and not hmac.compare_digest(v, value):
        return False

    h = splice_leaf_hash(j, v)
    prev = 256
    after: Optional[bytes] = None
    for p in range(len(proof) - 33, 71, -33):
        i = proof[p]
        sibling = proof[p + 1 : p + 33]
        bit = 1 << (255 - i)
        if i >= prev or ((j ^ k) & bit):
            return False
        prev = i
        right = bool(k & bit)
        h = splice_fork_hash(i, sibling, h) if right else splice_fork_hash(i, h, sibling)
        if deleted_root is not None:
            if after is None:
                after = sibling
            else:
                after = splice_fork_hash(i, sibling, after) if right else splice_fork_hash(i, after, sibling)

    if not hmac.compare_digest(splice_seal(cfg, n, h), expected):
        return False
    if deleted_root is None:
        return True
    if value is None:
        return False
    post_h = after if (m > 0 and after is not None) else SPLICE_EMPTY_HASH
    return hmac.compare_digest(splice_seal(cfg, n - 1, post_h), deleted_root)


def splice_top_tree(
    parts: Sequence[Optional[SpliceNode]],
    bits: int,
) -> Optional[SpliceNode]:
    """Graft `2^bits` prefix-partitioned shard trees into the exact global SPLICE tree."""
    if type(bits) is not int or not (0 <= bits <= 256) or len(parts) != (1 << bits):
        raise ValueError("invalid shard directory size for bits")
    level: list[Optional[SpliceNode]] = []
    shift = 256 - bits
    for index, t in enumerate(parts):
        if t is not None:
            if (bits > 0 and (t.lo >> shift) != index) or t.i < bits or t.n <= 0:
                raise ValueError("misrouted shard subtree")
            t = ShardSummary(t.lo, t.i, t.n, t.h)
        level.append(t)
    for i in reversed(range(bits)):
        level = [splice_fork(i, level[j], level[j + 1]) for j in range(0, len(level), 2)]
    return level[0]


def splice_distributed_proof(
    top: Optional[SpliceNode],
    k: int,
    parts: Sequence[SpliceTree],
    bits: int,
) -> bytes:
    """Assemble byte-identical global SPLICE proof from grafted `top` and local shard `parts`."""
    ki = _require_key_int(k)
    if type(bits) is not int or not (0 <= bits <= 256) or len(parts) != (1 << bits):
        raise ValueError("invalid shard directory size for bits")
    if top is None:
        return splice_u64(0)
    n = top.n
    path = bytearray()
    cur: SpliceNode = top
    while isinstance(cur, Fork):
        path.append(cur.i)
        if ki & (1 << (255 - cur.i)):
            path.extend(cur.left.h)
            cur = cur.right
        else:
            path.extend(cur.right.h)
            cur = cur.left
    shard_idx = (cur.lo >> (256 - bits)) if bits > 0 else 0
    actual = parts[shard_idx]
    if actual is None or (actual.h, actual.n) != (cur.h, cur.n):
        raise ValueError("mixed epoch or missing shard in splice_distributed_proof")
    local = splice_prove(actual, ki)
    return splice_u64(n) + local[8:72] + bytes(path) + local[72:]


@dataclass(frozen=True, slots=True)
class SpliceBatchStep:
    """Single step in a sequential cascade/batch SPLICE deletion proof chain."""

    key_int: int
    value_hash: bytes
    pre_root: bytes
    post_root: bytes
    proof: bytes


def splice_prove_batch_delete(
    cfg: bytes,
    tree: SpliceTree,
    keys: Sequence[int],
) -> Tuple[SpliceTree, Tuple[SpliceBatchStep, ...]]:
    """Sequentially delete every key in `keys`, emitting an unbroken two-root SPLICE proof chain."""
    _require_digest32(cfg, "cfg")
    if not keys:
        raise ValueError("keys must be non-empty for batch delete proof")
    seen: set[int] = set()
    ordered_keys: list[int] = []
    for raw_k in keys:
        ki = _require_key_int(raw_k, "batch key")
        if ki in seen:
            raise ValueError("duplicate key in splice_prove_batch_delete")
        seen.add(ki)
        ordered_keys.append(ki)

    cur_tree = tree
    cur_root = splice_root(cfg, cur_tree)
    steps: list[SpliceBatchStep] = []
    for ki in ordered_keys:
        found = splice_find(cur_tree, ki)
        if found is None:
            raise ValueError("cannot prove deletion of absent key")
        proof = splice_prove(cur_tree, ki)
        next_tree = splice_patch(cur_tree, {ki: None})
        next_root = splice_root(cfg, next_tree)
        steps.append(
            SpliceBatchStep(
                key_int=ki,
                value_hash=found.v,
                pre_root=cur_root,
                post_root=next_root,
                proof=proof,
            )
        )
        cur_tree = next_tree
        cur_root = next_root
    return cur_tree, tuple(steps)


def splice_verify_batch_delete(
    cfg: bytes,
    old_root: bytes,
    new_root: bytes,
    steps: Sequence[SpliceBatchStep],
) -> bool:
    """Verify an unbroken sequential batch/cascade deletion proof chain from `old_root` to `new_root`."""
    if not _is_digest32(cfg) or not _is_digest32(old_root) or not _is_digest32(new_root):
        return False
    if not steps:
        return False
    cur_root = old_root
    seen_keys: set[int] = set()
    for step in steps:
        if type(step) is not SpliceBatchStep:
            return False
        if type(step.key_int) is not int or step.key_int in seen_keys:
            return False
        seen_keys.add(step.key_int)
        if not _is_digest32(step.pre_root) or not _is_digest32(step.post_root):
            return False
        if not hmac.compare_digest(step.pre_root, cur_root):
            return False
        if not splice_verify(
            cfg,
            step.pre_root,
            step.key_int,
            step.value_hash,
            step.proof,
            deleted_root=step.post_root,
        ):
            return False
        cur_root = step.post_root
    return hmac.compare_digest(cur_root, new_root)


def _dual_tree_signing_header(
    *,
    domain_tag: bytes,
    config_digest: bytes,
    seq: int,
    old_live_root: bytes,
    new_live_root: bytes,
    old_dead_root: bytes,
    new_dead_root: bytes,
    key_hash: bytes,
    value_hash: bytes,
) -> bytes:
    if type(domain_tag) is not bytes or not (1 <= len(domain_tag) <= _MAX_DOMAIN_TAG_BYTES):
        raise ValueError("domain_tag must be 1..128 bytes")
    _require_digest32(config_digest, "config_digest")
    _require_u64(seq, "seq")
    if seq < 1:
        raise ValueError("seq must be >= 1")
    _require_digest32(old_live_root, "old_live_root")
    _require_digest32(new_live_root, "new_live_root")
    _require_digest32(old_dead_root, "old_dead_root")
    _require_digest32(new_dead_root, "new_dead_root")
    _require_digest32(key_hash, "key_hash")
    _require_digest32(value_hash, "value_hash")
    return (
        SPLICE_DUAL_TREE_MAGIC
        + pack(">H", len(domain_tag))
        + domain_tag
        + config_digest
        + splice_u64(seq)
        + old_live_root
        + new_live_root
        + old_dead_root
        + new_dead_root
        + key_hash
        + value_hash
    )


@dataclass(frozen=True, slots=True)
class SpliceDualTreeProof:
    """Compact Ed25519-signed dual-tree SPLICE deletion + tombstone-insertion envelope (`~1.1 KiB`).

    Simultaneously binds:
      1. `live_proof`: `old_live_root` HAS `(key_hash, value_hash)` AND erasing it produces `new_live_root`.
      2. `dead_proof`: `new_dead_root` HAS `(key_hash, blocked_value)` AND erasing it produces `old_dead_root`
         (proving `key_hash` was NOT previously tombstoned and IS now permanently locked in `new_dead_root`).
      3. `signature`: 64-byte RFC 8032 Ed25519 signature over the canonical domain-tagged header.
    """

    domain_tag: bytes
    config_digest: bytes
    seq: int
    old_live_root: bytes
    new_live_root: bytes
    old_dead_root: bytes
    new_dead_root: bytes
    key_hash: bytes
    value_hash: bytes
    live_proof: bytes
    dead_proof: bytes
    signature: bytes

    def signing_header(self) -> bytes:
        """Return canonical big-endian header bytes authenticated by the Ed25519 signature."""
        return _dual_tree_signing_header(
            domain_tag=self.domain_tag,
            config_digest=self.config_digest,
            seq=self.seq,
            old_live_root=self.old_live_root,
            new_live_root=self.new_live_root,
            old_dead_root=self.old_dead_root,
            new_dead_root=self.new_dead_root,
            key_hash=self.key_hash,
            value_hash=self.value_hash,
        )

    def to_bytes(self) -> bytes:
        """Serialize the complete signed dual-tree proof envelope to canonical wire bytes."""
        hdr = self.signing_header()
        if type(self.live_proof) is not bytes or not (8 <= len(self.live_proof) <= _MAX_PROOF_BYTES):
            raise ValueError("invalid live_proof bytes")
        if type(self.dead_proof) is not bytes or not (8 <= len(self.dead_proof) <= _MAX_PROOF_BYTES):
            raise ValueError("invalid dead_proof bytes")
        if type(self.signature) is not bytes or len(self.signature) != 64:
            raise ValueError("signature must be exactly 64 bytes")
        return (
            hdr
            + pack(">HH", len(self.live_proof), len(self.dead_proof))
            + self.live_proof
            + self.dead_proof
            + self.signature
        )

    @property
    def wire_bytes(self) -> int:
        """Exact serialized byte length of this signed proof envelope."""
        return (
            4
            + 2
            + len(self.domain_tag)
            + 32
            + 8
            + 6 * 32
            + 4
            + len(self.live_proof)
            + len(self.dead_proof)
            + 64
        )

    @classmethod
    def from_bytes(cls, wire: bytes) -> "SpliceDualTreeProof":
        """Strictly parse a canonical `SpliceDualTreeProof` wire envelope (zero trailing bytes)."""
        if type(wire) is not bytes:
            raise ValueError("wire must be raw bytes")
        if len(wire) < 4 + 2 + 1 + 32 + 8 + 6 * 32 + 4 + 8 + 8 + 64:
            raise ValueError("wire envelope too short")
        if wire[:4] != SPLICE_DUAL_TREE_MAGIC:
            raise ValueError("invalid SpliceDualTreeProof magic header")
        (dtag_len,) = unpack_from(">H", wire, 4)
        if not (1 <= dtag_len <= _MAX_DOMAIN_TAG_BYTES):
            raise ValueError("invalid domain_tag length")
        pos = 6
        end_fixed = pos + dtag_len + 32 + 8 + 6 * 32 + 4
        if len(wire) < end_fixed + 64:
            raise ValueError("wire envelope truncated")
        domain_tag = wire[pos : pos + dtag_len]
        pos += dtag_len
        config_digest = wire[pos : pos + 32]
        pos += 32
        (seq,) = unpack_from(">Q", wire, pos)
        pos += 8
        if seq < 1:
            raise ValueError("seq must be >= 1")
        old_live_root = wire[pos : pos + 32]
        pos += 32
        new_live_root = wire[pos : pos + 32]
        pos += 32
        old_dead_root = wire[pos : pos + 32]
        pos += 32
        new_dead_root = wire[pos : pos + 32]
        pos += 32
        key_hash = wire[pos : pos + 32]
        pos += 32
        value_hash = wire[pos : pos + 32]
        pos += 32
        lp_len, dp_len = unpack_from(">HH", wire, pos)
        pos += 4
        if not (8 <= lp_len <= _MAX_PROOF_BYTES) or not (8 <= dp_len <= _MAX_PROOF_BYTES):
            raise ValueError("invalid embedded SPLICE proof length")
        expected_total = pos + lp_len + dp_len + 64
        if len(wire) != expected_total:
            raise ValueError("wire envelope length mismatch")
        live_proof = wire[pos : pos + lp_len]
        pos += lp_len
        dead_proof = wire[pos : pos + dp_len]
        pos += dp_len
        signature = wire[pos : pos + 64]
        return cls(
            domain_tag=domain_tag,
            config_digest=config_digest,
            seq=seq,
            old_live_root=old_live_root,
            new_live_root=new_live_root,
            old_dead_root=old_dead_root,
            new_dead_root=new_dead_root,
            key_hash=key_hash,
            value_hash=value_hash,
            live_proof=live_proof,
            dead_proof=dead_proof,
            signature=signature,
        )


def build_dual_tree_deletion_proof(
    *,
    config_digest: bytes,
    seq: int,
    old_live_tree: SpliceTree,
    old_dead_tree: SpliceTree,
    key_int: int,
    signer: Optional[Callable[[bytes], bytes]] = None,
    seed32: Optional[bytes] = None,
    public_key: Optional[bytes] = None,
    domain_tag: bytes = SPLICE_DUAL_TREE_DOMAIN_TAG,
    blocked_value: bytes = SPLICE_BLOCKED_VALUE,
) -> Tuple[SpliceDualTreeProof, SpliceTree, SpliceTree]:
    """Construct and self-verify an `O(log N)` Ed25519-signed SPLICE dual-tree deletion envelope.

    Returns `(proof_envelope, new_live_tree, new_dead_tree)`.
    """
    cfg_d = _require_digest32(config_digest, "config_digest")
    seq_i = _require_u64(seq, "seq")
    if seq_i < 1:
        raise ValueError("seq must be >= 1")
    ki = _require_key_int(key_int, "key_int")
    blk = _require_digest32(blocked_value, "blocked_value")
    if (signer is None) == (seed32 is None):
        raise ValueError("provide exactly one of `signer` or `seed32`")

    live_tip = splice_find(old_live_tree, ki)
    if live_tip is None:
        raise ValueError("key_int is absent from old_live_tree")
    if splice_find(old_dead_tree, ki) is not None:
        raise ValueError("key_int is already tombstoned in old_dead_tree")

    cfg_live = splice_tree_config(cfg_d, b"L")
    cfg_dead = splice_tree_config(cfg_d, b"D")
    old_live_root = splice_root(cfg_live, old_live_tree)
    old_dead_root = splice_root(cfg_dead, old_dead_tree)

    live_proof = splice_prove(old_live_tree, ki)
    new_live_tree = splice_patch(old_live_tree, {ki: None})
    new_dead_tree = splice_patch(old_dead_tree, {ki: splice_tip(ki, blk, 0)})
    new_live_root = splice_root(cfg_live, new_live_tree)
    new_dead_root = splice_root(cfg_dead, new_dead_tree)

    # Symmetric reverse two-root proof: proving `key_int` in `new_dead_tree` simultaneously proves
    # `new_dead_root` HAS `(key_int, blocked_value)` AND `old_dead_root` DID NOT have `key_int`!
    dead_proof = splice_prove(new_dead_tree, ki)

    key_hash = splice_key_bytes(ki)
    header = _dual_tree_signing_header(
        domain_tag=domain_tag,
        config_digest=cfg_d,
        seq=seq_i,
        old_live_root=old_live_root,
        new_live_root=new_live_root,
        old_dead_root=old_dead_root,
        new_dead_root=new_dead_root,
        key_hash=key_hash,
        value_hash=live_tip.v,
    )

    pub_check: Optional[bytes] = public_key
    if signer is not None:
        sig = signer(header)
    else:
        raw_seed = _require_digest32(seed32, "seed32")
        sig = ed25519_sign(raw_seed, header)
        if pub_check is None:
            pub_check = ed25519_public_key(raw_seed)

    if type(sig) is not bytes or len(sig) != 64:
        raise ValueError("Ed25519 signature must be exactly 64 bytes")

    envelope = SpliceDualTreeProof(
        domain_tag=domain_tag,
        config_digest=cfg_d,
        seq=seq_i,
        old_live_root=old_live_root,
        new_live_root=new_live_root,
        old_dead_root=old_dead_root,
        new_dead_root=new_dead_root,
        key_hash=key_hash,
        value_hash=live_tip.v,
        live_proof=live_proof,
        dead_proof=dead_proof,
        signature=sig,
    )

    if pub_check is not None:
        if not verify_dual_tree_deletion_proof(
            envelope,
            public_key=pub_check,
            expected_domain_tag=domain_tag,
            expected_config_digest=cfg_d,
            expected_seq=seq_i,
            expected_old_live_root=old_live_root,
            expected_new_live_root=new_live_root,
            expected_old_dead_root=old_dead_root,
            expected_new_dead_root=new_dead_root,
            expected_key_int=ki,
            expected_value_hash=live_tip.v,
            blocked_value=blk,
        ):
            raise ValueError("newly constructed SpliceDualTreeProof failed self-verification")

    return envelope, new_live_tree, new_dead_tree


def verify_dual_tree_deletion_proof(
    proof: Union[SpliceDualTreeProof, bytes],
    *,
    public_key: bytes,
    expected_domain_tag: Optional[bytes] = SPLICE_DUAL_TREE_DOMAIN_TAG,
    expected_config_digest: Optional[bytes] = None,
    expected_seq: Optional[int] = None,
    expected_old_live_root: Optional[bytes] = None,
    expected_new_live_root: Optional[bytes] = None,
    expected_old_dead_root: Optional[bytes] = None,
    expected_new_dead_root: Optional[bytes] = None,
    expected_key_int: Optional[int] = None,
    expected_value_hash: Optional[bytes] = None,
    blocked_value: bytes = SPLICE_BLOCKED_VALUE,
) -> bool:
    """Fail-closed offline verification of a `SpliceDualTreeProof` (object or raw wire bytes).

    Verifies:
      1. Exact wire / structural validity and all caller-supplied pins (`expected_*`).
      2. Strict cofactorless RFC 8032 Ed25519 signature over canonical header.
      3. `live` SPLICE two-root transition: `old_live_root` HAS `(k, v)` -> `new_live_root` lacks `k`.
      4. `dead` SPLICE reverse two-root transition: `new_dead_root` HAS `(k, blocked)` -> `old_dead_root` lacks `k`.
    """
    try:
        if type(proof) is bytes:
            env = SpliceDualTreeProof.from_bytes(proof)
        elif type(proof) is SpliceDualTreeProof:
            env = proof
        else:
            return False

        if not _is_digest32(public_key) or not _is_digest32(blocked_value):
            return False
        if type(env.signature) is not bytes or len(env.signature) != 64:
            return False

        header = env.signing_header()

        if expected_domain_tag is not None:
            if type(expected_domain_tag) is not bytes or not hmac.compare_digest(
                env.domain_tag, expected_domain_tag
            ):
                return False
        if expected_config_digest is not None:
            if not _is_digest32(expected_config_digest) or not hmac.compare_digest(
                env.config_digest, expected_config_digest
            ):
                return False
        if expected_seq is not None:
            if type(expected_seq) is not int or env.seq != expected_seq:
                return False
        if expected_old_live_root is not None:
            if not _is_digest32(expected_old_live_root) or not hmac.compare_digest(
                env.old_live_root, expected_old_live_root
            ):
                return False
        if expected_new_live_root is not None:
            if not _is_digest32(expected_new_live_root) or not hmac.compare_digest(
                env.new_live_root, expected_new_live_root
            ):
                return False
        if expected_old_dead_root is not None:
            if not _is_digest32(expected_old_dead_root) or not hmac.compare_digest(
                env.old_dead_root, expected_old_dead_root
            ):
                return False
        if expected_new_dead_root is not None:
            if not _is_digest32(expected_new_dead_root) or not hmac.compare_digest(
                env.new_dead_root, expected_new_dead_root
            ):
                return False
        if expected_key_int is not None:
            if type(expected_key_int) is not int or not (0 <= expected_key_int < SPLICE_KEY_SPACE):
                return False
            if not hmac.compare_digest(env.key_hash, splice_key_bytes(expected_key_int)):
                return False
        if expected_value_hash is not None:
            if not _is_digest32(expected_value_hash) or not hmac.compare_digest(
                env.value_hash, expected_value_hash
            ):
                return False

        if not ed25519_verify(public_key, header, env.signature):
            return False

        cfg_live = splice_tree_config(env.config_digest, b"L")
        cfg_dead = splice_tree_config(env.config_digest, b"D")
        key_int = int.from_bytes(env.key_hash, "big")

        if not splice_verify(
            cfg_live,
            env.old_live_root,
            key_int,
            env.value_hash,
            env.live_proof,
            deleted_root=env.new_live_root,
        ):
            return False

        if not splice_verify(
            cfg_dead,
            env.new_dead_root,
            key_int,
            blocked_value,
            env.dead_proof,
            deleted_root=env.old_dead_root,
        ):
            return False

        return True
    except (ValueError, TypeError, OverflowError):
        return False


# ---------------------------------------------------------------------------
# Optional Freestanding C99 Native SPLICE Engine (`csrc/jubilee_splice.c`)
# ---------------------------------------------------------------------------

import atexit as _atexit
import ctypes as _ctypes
import os as _os
from pathlib import Path as _Path
import secrets as _secrets
import shutil as _shutil
import stat as _stat
import subprocess as _subprocess
import tempfile as _tempfile
import threading as _threading

import numpy as _np

_NATIVE_SPLICE_LOCK = _threading.Lock()
_NATIVE_SPLICE_CACHE: dict[str, Optional[_ctypes.CDLL]] = {}
_NATIVE_SPLICE_TEMPDIRS: list[str] = []
_SPLICE_NONE_U32 = 0xFFFFFFFF


def _cleanup_native_splice_tempdirs() -> None:
    for td in list(_NATIVE_SPLICE_TEMPDIRS):
        try:
            _shutil.rmtree(td, ignore_errors=True)
        except OSError:
            pass


_atexit.register(_cleanup_native_splice_tempdirs)


def _is_reparse_or_symlink(path: _Path) -> bool:
    try:
        st = _os.lstat(path)
    except OSError:
        return False
    if _stat.S_ISLNK(st.st_mode):
        return True
    reparse_flag = getattr(_stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    if reparse_flag and (getattr(st, "st_file_attributes", 0) & reparse_flag):
        return True
    return False


def _validate_private_native_dir(path: _Path) -> None:
    """Fail-closed validation that ``path`` is a private, non-symlink, owner-only directory."""
    if _is_reparse_or_symlink(path):
        raise PermissionError(f"Refusing symlink/reparse native cache directory: {path}")
    st = _os.lstat(path)
    if not _stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"Native cache path is not a directory: {path}")
    if _os.name != "nt":
        if st.st_uid != _os.getuid():
            raise PermissionError(f"Native cache directory not owned by current user: {path}")
        if (st.st_mode & 0o077) != 0:
            raise PermissionError(
                f"Refusing group/world-accessible native cache directory (mode {oct(st.st_mode & 0o777)}): {path}"
            )


def _prepare_private_native_cache_dir(explicit_dir: Optional[_Path] = None) -> _Path:
    """Create and validate a private per-user native binary cache directory (``0o700`` on POSIX)."""
    if explicit_dir is not None:
        cand = _Path(explicit_dir)
        if not cand.exists() and not _is_reparse_or_symlink(cand):
            cand.parent.mkdir(parents=True, exist_ok=True)
            _os.mkdir(cand, 0o700)
            if _os.name != "nt":
                _os.chmod(cand, 0o700)
        _validate_private_native_dir(cand)
        return cand

    fallback = _Path(_tempfile.mkdtemp(prefix="jubilee_ai_native_"))
    _NATIVE_SPLICE_TEMPDIRS.append(str(fallback))
    if _os.name != "nt":
        _os.chmod(fallback, 0o700)
    _validate_private_native_dir(fallback)
    return fallback


def _verify_native_lib_digest(
    lib_path: _Path,
    digest_path: _Path,
    expected_src_sha256: str,
) -> bool:
    """Verify non-symlink regular file, owner-only POSIX perms, and exact SHA-256 digest binding."""
    try:
        if _is_reparse_or_symlink(lib_path) or _is_reparse_or_symlink(digest_path):
            return False
        st_lib = _os.lstat(lib_path)
        st_dig = _os.lstat(digest_path)
        if not (_stat.S_ISREG(st_lib.st_mode) and _stat.S_ISREG(st_dig.st_mode)):
            return False
        if st_lib.st_size <= 0:
            return False
        if _os.name != "nt":
            uid = _os.getuid()
            if st_lib.st_uid != uid or st_dig.st_uid != uid:
                return False
            if (st_lib.st_mode & 0o077) != 0 or (st_dig.st_mode & 0o077) != 0:
                return False
        meta = digest_path.read_text(encoding="utf-8").strip()
        parts = meta.split(":")
        if len(parts) != 3 or parts[0] != "v1":
            return False
        rec_src, rec_bin = parts[1], parts[2]
        if len(rec_bin) != 64 or not hmac.compare_digest(rec_src, expected_src_sha256):
            return False
        actual_bin = sha256(lib_path.read_bytes()).hexdigest()
        return hmac.compare_digest(actual_bin, rec_bin)
    except OSError:
        return False


def _load_verified_splice_cdll(lib_path: _Path, expected_size: int, expected_sha256: str) -> Optional[_ctypes.CDLL]:
    """Load a freshly compiled SPLICE binary using the loom_v1 pinned-handle protocol (`W1-10-S07-F07`).

    Rejects symlinks, NTFS reparse points/junctions, hardlinks (`st_nlink > 1`), and concurrent
    modifications (holding `FILE_SHARE_READ` on Windows or `O_NOFOLLOW` fd on POSIX across `CDLL`).
    """
    path = lib_path.absolute()
    try:
        if path.resolve(strict=True) != path:
            return None
        st = _os.lstat(str(path))
        if _stat.S_ISLNK(st.st_mode) or not _stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
            return None
        if _os.name == "nt" and bool(getattr(st, "st_file_attributes", 0) & 0x0400):
            return None
    except OSError:
        return None

    if _os.name == "nt":
        import _winapi
        import msvcrt

        try:
            # FILE_SHARE_READ only: blocks concurrent write-race TOCTOU until LoadLibrary maps the image.
            handle = _winapi.CreateFile(
                str(path), _winapi.GENERIC_READ, 1, 0, _winapi.OPEN_EXISTING, 128, 0
            )
            with _os.fdopen(msvcrt.open_osfhandle(handle, _os.O_RDONLY | _os.O_BINARY), "rb") as stream:
                fst = _os.fstat(stream.fileno())
                if not _stat.S_ISREG(fst.st_mode) or fst.st_nlink > 1:
                    return None
                data = stream.read(expected_size + 1)
                if len(data) != expected_size or not hmac.compare_digest(sha256(data).hexdigest(), expected_sha256):
                    return None
                return _ctypes.CDLL(str(path))
        except OSError:
            return None

    flags = _os.O_RDONLY | getattr(_os, "O_NOFOLLOW", 0)
    try:
        fd = _os.open(str(path), flags)
        try:
            fst = _os.fstat(fd)
            if not _stat.S_ISREG(fst.st_mode) or fst.st_nlink > 1:
                return None
            chunks: list[bytes] = []
            remaining = expected_size + 1
            while remaining > 0:
                chunk = _os.read(fd, remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            data = b"".join(chunks)
            if len(data) != expected_size or not hmac.compare_digest(sha256(data).hexdigest(), expected_sha256):
                return None
            # path lives in a process-private 0o700 dir with a unique random filename; verify inode match
            # and load by unique path (never /proc/self/fd/{fd}, which aliases in glibc dlopen!).
            lst = _os.lstat(str(path))
            if (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino) or lst.st_nlink > 1:
                return None
            _os.chmod(str(path), 0o500)
            return _ctypes.CDLL(str(path))
        finally:
            _os.close(fd)
    except OSError:
        return None


def load_native_splice_lib(compiler: Optional[str] = None) -> Optional[_ctypes.CDLL]:
    """Optionally compile and load freestanding C99 ``csrc/jubilee_splice.c`` in a private directory.

    NEVER trusts unauthenticated pre-existing binaries or sibling ``.sha256`` sidecar files in
    shared ``%TEMP%`` (`W1-10-S07-F07`). Compiles into a fresh private process-owned directory
    and loads with strict ``resolve(strict=True)`` + ``FILE_SHARE_READ`` / ``O_NOFOLLOW`` SHA-256
    pinning, failing closed to ``None`` (pure-Python ``splice_radix``) on any anomaly.
    """
    cache_key = compiler or "__auto__"
    with _NATIVE_SPLICE_LOCK:
        if cache_key in _NATIVE_SPLICE_CACHE:
            return _NATIVE_SPLICE_CACHE[cache_key]

        c_src = _Path(__file__).resolve().parent / "csrc" / "jubilee_splice.c"
        try:
            if not c_src.is_file() or c_src.resolve(strict=True) != c_src.absolute():
                _NATIVE_SPLICE_CACHE[cache_key] = None
                return None
            st_src = _os.lstat(str(c_src))
            if _stat.S_ISLNK(st_src.st_mode) or not _stat.S_ISREG(st_src.st_mode):
                _NATIVE_SPLICE_CACHE[cache_key] = None
                return None
            src_bytes = c_src.read_bytes()
        except OSError:
            _NATIVE_SPLICE_CACHE[cache_key] = None
            return None

        cc_candidates: list[str] = []
        if compiler:
            resolved_cc = _shutil.which(compiler)
            if resolved_cc:
                cc_candidates.append(resolved_cc)
            elif _Path(compiler).is_file():
                cc_candidates.append(compiler)
        else:
            for name in ("clang", "gcc", "cc"):
                found = _shutil.which(name)
                if found:
                    cc_candidates.append(found)
            elan_root = _Path.home() / ".elan" / "toolchains"
            if elan_root.is_dir():
                clang_name = "clang.exe" if _os.name == "nt" else "clang"
                for tc in sorted(elan_root.iterdir(), reverse=True):
                    cand = tc / "bin" / clang_name
                    if cand.is_file():
                        cc_candidates.append(str(cand))

        if not cc_candidates:
            _NATIVE_SPLICE_CACHE[cache_key] = None
            return None

        suffix = ".dll" if _os.name == "nt" else ".so"
        src_hash = sha256(src_bytes).hexdigest()[:16]
        try:
            priv_dir = _Path(_tempfile.mkdtemp(prefix="jubilee_splice_priv_")).resolve(strict=True)
            _NATIVE_SPLICE_TEMPDIRS.append(str(priv_dir))
            if _os.name != "nt":
                _os.chmod(str(priv_dir), 0o700)
        except OSError:
            _NATIVE_SPLICE_CACHE[cache_key] = None
            return None

        lib_path = priv_dir / f"jubilee_splice_{src_hash}_{_secrets.token_hex(8)}{suffix}"
        compiled = False
        expected_size = 0
        expected_sha = ""
        for cc in cc_candidates:
            for extra_flags in (["-march=native", "-fopenmp"], ["-march=native"], []):
                cmd = [cc, "-std=c99", "-O3", *extra_flags, "-shared"]
                if _os.name != "nt":
                    cmd.append("-fPIC")
                cmd.extend([str(c_src), "-o", str(lib_path)])
                try:
                    proc = _subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                except OSError:
                    continue
                if proc.returncode == 0 and lib_path.is_file():
                    try:
                        bin_bytes = lib_path.read_bytes()
                        if len(bin_bytes) > 0:
                            expected_size = len(bin_bytes)
                            expected_sha = sha256(bin_bytes).hexdigest()
                            compiled = True
                            break
                    except OSError:
                        continue
            if compiled:
                break

        if not compiled:
            _NATIVE_SPLICE_CACHE[cache_key] = None
            return None

        lib = _load_verified_splice_cdll(lib_path, expected_size, expected_sha)
        if lib is None:
            _NATIVE_SPLICE_CACHE[cache_key] = None
            return None

        try:
            p = _ctypes.c_void_p
            u32 = _ctypes.c_uint32
            lib.splice_c_node_bytes.argtypes = []
            lib.splice_c_node_bytes.restype = u32
            lib.splice_c_omp_max_threads.argtypes = []
            lib.splice_c_omp_max_threads.restype = _ctypes.c_int
            lib.splice_c_build_cold.argtypes = [p, p, u32, p, u32, p, p, p]
            lib.splice_c_build_cold.restype = _ctypes.c_int
            lib.splice_c_count.argtypes = [p, u32]
            lib.splice_c_count.restype = _ctypes.c_uint64
            lib.splice_c_root.argtypes = [p, u32, p, p]
            lib.splice_c_root.restype = _ctypes.c_int
            lib.splice_c_prove.argtypes = [p, u32, p, p, u32, p]
            lib.splice_c_prove.restype = _ctypes.c_int
            lib.splice_c_verify.argtypes = [p, p, p, p, p, u32, p]
            lib.splice_c_verify.restype = _ctypes.c_int
            lib.splice_c_delete_one.argtypes = [p, p, p, p]
            lib.splice_c_delete_one.restype = _ctypes.c_int
            lib.splice_c_insert_one.argtypes = [p, p, u32, p, p, p]
            lib.splice_c_insert_one.restype = _ctypes.c_int
            lib.splice_c_delete_batch.argtypes = [p, p, p, u32, p, p]
            lib.splice_c_delete_batch.restype = _ctypes.c_int
            lib.splice_c_compact.argtypes = [p, u32, p, u32, p, p]
            lib.splice_c_compact.restype = _ctypes.c_int
            lib.splice_c_sha256.argtypes = [p, u32, p]
            lib.splice_c_sha256.restype = _ctypes.c_int
            lib.splice_c_tree_config.argtypes = [p, _ctypes.c_uint8, p]
            lib.splice_c_tree_config.restype = _ctypes.c_int
            lib.splice_c_key_from_utf8.argtypes = [p, u32, p]
            lib.splice_c_key_from_utf8.restype = _ctypes.c_int
            lib.splice_c_verify_dual_tree_merkle.argtypes = [p, u32, p, p]
            lib.splice_c_verify_dual_tree_merkle.restype = _ctypes.c_int
        except (OSError, AttributeError):
            _NATIVE_SPLICE_CACHE[cache_key] = None
            return None

        _NATIVE_SPLICE_CACHE[cache_key] = lib
        return lib


class NativeSpliceTree:
    """High-speed freestanding C99 SPLICE Merkle radix tree backed by a flat NumPy arena.

    Produces 100% bit-identical roots and proof bytes to pure-Python ``splice_radix.py``,
    with zero C heap allocations (Python owns the arena lifecycle).
    """

    def __init__(
        self,
        capacity_nodes: int = 1024,
        *,
        native_lib: Optional[_ctypes.CDLL] = None,
    ) -> None:
        lib = native_lib if native_lib is not None else load_native_splice_lib()
        if lib is None:
            raise RuntimeError("No C99 compiler available for NativeSpliceTree")
        if type(capacity_nodes) is not int or capacity_nodes < 16:
            raise ValueError("capacity_nodes must be int >= 16")
        self._lib = lib
        self._node_bytes = int(lib.splice_c_node_bytes())
        if self._node_bytes <= 0 or (self._node_bytes % 8) != 0:
            raise RuntimeError(f"unexpected SpliceNode size: {self._node_bytes}")
        self._initial_cap = capacity_nodes
        self._cap = capacity_nodes
        self._arena = _np.zeros((self._cap * self._node_bytes) // 8, dtype=_np.uint64)
        if (int(self._arena.ctypes.data) % 8) != 0:
            raise RuntimeError("NativeSpliceTree arena is not 8-byte aligned")
        self._used = 0
        self._root = _SPLICE_NONE_U32
        self._lock = _threading.RLock()

    @classmethod
    def from_kv_arrays(
        cls,
        keys32: _np.ndarray,
        vals32: _np.ndarray,
        *,
        extra_nodes: int = 1024,
        native_lib: Optional[_ctypes.CDLL] = None,
    ) -> "NativeSpliceTree":
        """Bulk-build a canonical SPLICE tree from contiguous ``(N, 32)`` ``uint8`` key/val arrays."""
        k_arr = _np.ascontiguousarray(keys32, dtype=_np.uint8)
        v_arr = _np.ascontiguousarray(vals32, dtype=_np.uint8)
        if k_arr.ndim != 2 or k_arr.shape[1] != 32 or v_arr.shape != k_arr.shape:
            raise ValueError("keys32 and vals32 must have identical shape (N, 32)")
        n = int(k_arr.shape[0])
        cap = max(64, n * 2 + max(16, int(extra_nodes)))
        tree = cls(capacity_nodes=cap, native_lib=native_lib)
        if n == 0:
            return tree
        order = _np.empty(n, dtype=_np.uint32)
        used_c = _ctypes.c_uint32(0)
        root_c = _ctypes.c_uint32(_SPLICE_NONE_U32)
        rc = tree._lib.splice_c_build_cold(
            k_arr.ctypes.data,
            v_arr.ctypes.data,
            n,
            tree._arena.ctypes.data,
            tree._cap,
            order.ctypes.data,
            _ctypes.byref(used_c),
            _ctypes.byref(root_c),
        )
        if rc != 0:
            raise ValueError(f"splice_c_build_cold failed with rc={rc} (duplicate key or capacity)")
        tree._used = int(used_c.value)
        tree._root = int(root_c.value)
        return tree

    def _grow_if_needed(self, min_free: int = 4) -> None:
        if self._used + min_free <= self._cap:
            return
        new_cap = max(self._cap * 2, self._used + min_free + 64)
        words_per_node = self._node_bytes // 8
        new_arena = _np.zeros(new_cap * words_per_node, dtype=_np.uint64)
        if (int(new_arena.ctypes.data) % 8) != 0:
            raise RuntimeError("NativeSpliceTree grown arena is not 8-byte aligned")
        new_arena[: self._used * words_per_node] = self._arena[: self._used * words_per_node]
        self._arena.fill(0)
        self._arena = new_arena
        self._cap = new_cap

    def _maybe_compact_locked(self) -> None:
        """Reclaim zeroed dead arena slots under churn (`W2-09-S04-F04`)."""
        words_per_node = self._node_bytes // 8
        if self._root == _SPLICE_NONE_U32:
            if self._used > 0:
                self._arena.fill(0)
                self._used = 0
            target_cap = max(64, self._initial_cap)
            if self._cap > max(256, 2 * target_cap):
                self._arena = _np.zeros(target_cap * words_per_node, dtype=_np.uint64)
                self._cap = target_cap
            return
        live_cnt = int(self._lib.splice_c_count(self._arena.ctypes.data, self._root))
        if self._used <= max(64, 4 * live_cnt):
            return
        new_cap = max(64, 4 * live_cnt)
        new_arena = _np.zeros(new_cap * words_per_node, dtype=_np.uint64)
        if (int(new_arena.ctypes.data) % 8) != 0:
            raise RuntimeError("NativeSpliceTree compacted arena is not 8-byte aligned")
        new_used_c = _ctypes.c_uint32(0)
        new_root_c = _ctypes.c_uint32(_SPLICE_NONE_U32)
        rc = self._lib.splice_c_compact(
            self._arena.ctypes.data,
            self._root,
            new_arena.ctypes.data,
            new_cap,
            _ctypes.byref(new_used_c),
            _ctypes.byref(new_root_c),
        )
        if rc != 0:
            raise RuntimeError(f"splice_c_compact failed with rc={rc}")
        self._arena.fill(0)
        self._arena = new_arena
        self._cap = new_cap
        self._used = int(new_used_c.value)
        self._root = int(new_root_c.value)

    @property
    def count(self) -> int:
        with self._lock:
            return int(self._lib.splice_c_count(self._arena.ctypes.data, self._root))

    def root(self, cfg: bytes) -> bytes:
        cfg_b = _require_digest32(cfg, "cfg")
        out = _np.empty(32, dtype=_np.uint8)
        with self._lock:
            rc = self._lib.splice_c_root(self._arena.ctypes.data, self._root, cfg_b, out.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"splice_c_root failed with rc={rc}")
        return out.tobytes()

    def prove(self, key: Union[int, bytes]) -> bytes:
        kb = splice_key_bytes(key) if type(key) is int else _require_digest32(key, "key")
        proof_buf = _np.empty(_MAX_PROOF_BYTES, dtype=_np.uint8)
        out_len = _ctypes.c_uint32(0)
        with self._lock:
            rc = self._lib.splice_c_prove(
                self._arena.ctypes.data,
                self._root,
                kb,
                proof_buf.ctypes.data,
                _MAX_PROOF_BYTES,
                _ctypes.byref(out_len),
            )
        if rc != 0:
            raise RuntimeError(f"splice_c_prove failed with rc={rc}")
        return proof_buf[: int(out_len.value)].tobytes()

    def verify(
        self,
        cfg: bytes,
        expected: bytes,
        key: Union[int, bytes],
        value: Optional[bytes],
        proof: bytes,
        *,
        deleted_root: Optional[bytes] = None,
    ) -> bool:
        try:
            cfg_b = _require_digest32(cfg, "cfg")
            exp_b = _require_digest32(expected, "expected")
            kb = splice_key_bytes(key) if type(key) is int else _require_digest32(key, "key")
            vb = None if value is None else _require_digest32(value, "value")
            db = None if deleted_root is None else _require_digest32(deleted_root, "deleted_root")
        except (ValueError, TypeError, OverflowError):
            return False
        if type(proof) is not bytes:
            return False
        res = self._lib.splice_c_verify(cfg_b, exp_b, kb, vb, proof, len(proof), db)
        return res == 1

    def insert_one(self, key: Union[int, bytes], value: bytes) -> bool:
        """Insert ``(key, value)`` if ``key`` is absent (insert-if-absent; returns ``False`` without overwriting if present)."""
        kb = splice_key_bytes(key) if type(key) is int else _require_digest32(key, "key")
        vb = _require_digest32(value, "value")
        with self._lock:
            self._grow_if_needed(4)
            used_c = _ctypes.c_uint32(self._used)
            root_c = _ctypes.c_uint32(self._root)
            rc = self._lib.splice_c_insert_one(
                self._arena.ctypes.data,
                _ctypes.byref(used_c),
                self._cap,
                _ctypes.byref(root_c),
                kb,
                vb,
            )
            if rc < 0:
                raise RuntimeError(f"splice_c_insert_one failed with rc={rc}")
            self._used = int(used_c.value)
            self._root = int(root_c.value)
            return rc == 1

    def delete_one(self, key: Union[int, bytes]) -> Optional[bytes]:
        kb = splice_key_bytes(key) if type(key) is int else _require_digest32(key, "key")
        out_val = _np.empty(32, dtype=_np.uint8)
        with self._lock:
            root_c = _ctypes.c_uint32(self._root)
            rc = self._lib.splice_c_delete_one(
                self._arena.ctypes.data,
                _ctypes.byref(root_c),
                kb,
                out_val.ctypes.data,
            )
            if rc < 0:
                raise RuntimeError(f"splice_c_delete_one failed with rc={rc}")
            self._root = int(root_c.value)
            if rc == 1:
                self._maybe_compact_locked()
            return out_val.tobytes() if rc == 1 else None

    def delete_batch(self, keys32: _np.ndarray) -> int:
        k_arr = _np.ascontiguousarray(keys32, dtype=_np.uint8)
        if k_arr.ndim != 2 or k_arr.shape[1] != 32:
            raise ValueError("keys32 must have shape (K, 32)")
        n = int(k_arr.shape[0])
        if n == 0:
            return 0
        order = _np.empty(n, dtype=_np.uint32)
        with self._lock:
            root_c = _ctypes.c_uint32(self._root)
            del_c = _ctypes.c_uint64(0)
            rc = self._lib.splice_c_delete_batch(
                self._arena.ctypes.data,
                _ctypes.byref(root_c),
                k_arr.ctypes.data,
                n,
                order.ctypes.data,
                _ctypes.byref(del_c),
            )
            if rc != 0:
                raise RuntimeError(f"splice_c_delete_batch failed with rc={rc}")
            self._root = int(root_c.value)
            deleted_n = int(del_c.value)
            if deleted_n > 0:
                self._maybe_compact_locked()
            return deleted_n


def build_dual_tree_deletion_proof_native(
    *,
    config_digest: bytes,
    seq: int,
    live_tree: NativeSpliceTree,
    dead_tree: NativeSpliceTree,
    key_bytes32: bytes,
    seed32: bytes,
    public_key: Optional[bytes] = None,
    domain_tag: bytes = SPLICE_DUAL_TREE_DOMAIN_TAG,
    blocked_value: bytes = SPLICE_BLOCKED_VALUE,
) -> SpliceDualTreeProof:
    """In-place O(log N) C99 dual-tree deletion + Ed25519 receipt (100% wire-compatible!)."""
    cfg_d = _require_digest32(config_digest, "config_digest")
    seq_i = _require_u64(seq, "seq")
    if seq_i < 1:
        raise ValueError("seq must be >= 1")
    kb = _require_digest32(key_bytes32, "key_bytes32")
    blk = _require_digest32(blocked_value, "blocked_value")
    if type(domain_tag) is not bytes or not (1 <= len(domain_tag) <= _MAX_DOMAIN_TAG_BYTES):
        raise ValueError("domain_tag must be 1..128 bytes")
    if type(seed32) is not bytes or len(seed32) != 32:
        raise ValueError("seed32 must be 32 raw bytes")
    derived_pub = ed25519_public_key(seed32)
    if public_key is not None:
        pub = _require_digest32(public_key, "public_key")
        if not hmac.compare_digest(pub, derived_pub):
            raise ValueError("public_key does not match seed32")
    else:
        pub = derived_pub

    cfg_live = splice_tree_config(cfg_d, b"L")
    cfg_dead = splice_tree_config(cfg_d, b"D")
    first_lock, second_lock = (
        (live_tree._lock, dead_tree._lock)
        if id(live_tree) <= id(dead_tree)
        else (dead_tree._lock, live_tree._lock)
    )
    with first_lock, second_lock:
        old_live_root = live_tree.root(cfg_live)
        old_dead_root = dead_tree.root(cfg_dead)

        # Atomic pre-validation BEFORE mutating either native arena:
        live_proof = live_tree.prove(kb)
        if len(live_proof) < 72 or live_proof[8:40] != kb:
            raise ValueError("key_bytes32 is absent from live_tree")
        dead_pre_proof = dead_tree.prove(kb)
        if len(dead_pre_proof) >= 72 and dead_pre_proof[8:40] == kb:
            raise ValueError("key_bytes32 is already tombstoned in dead_tree")

        val_hash = live_tree.delete_one(kb)
        if val_hash is None:
            raise ValueError("key_bytes32 is absent from live_tree")
        inserted_dead = False
        try:
            inserted_dead = dead_tree.insert_one(kb, blk)
            if not inserted_dead:
                raise ValueError("key_bytes32 is already tombstoned in dead_tree")
            new_live_root = live_tree.root(cfg_live)
            new_dead_root = dead_tree.root(cfg_dead)
            dead_proof = dead_tree.prove(kb)
            header = _dual_tree_signing_header(
                domain_tag=domain_tag,
                config_digest=cfg_d,
                seq=seq_i,
                old_live_root=old_live_root,
                new_live_root=new_live_root,
                old_dead_root=old_dead_root,
                new_dead_root=new_dead_root,
                key_hash=kb,
                value_hash=val_hash,
            )
            sig = ed25519_sign(seed32, header)
            env = SpliceDualTreeProof(
                domain_tag=domain_tag,
                config_digest=cfg_d,
                seq=seq_i,
                old_live_root=old_live_root,
                new_live_root=new_live_root,
                old_dead_root=old_dead_root,
                new_dead_root=new_dead_root,
                key_hash=kb,
                value_hash=val_hash,
                live_proof=live_proof,
                dead_proof=dead_proof,
                signature=sig,
            )
            if not verify_dual_tree_deletion_proof(
                env,
                public_key=pub,
                expected_domain_tag=domain_tag,
                expected_config_digest=cfg_d,
                expected_seq=seq_i,
                expected_old_live_root=old_live_root,
                expected_new_live_root=new_live_root,
                expected_old_dead_root=old_dead_root,
                expected_new_dead_root=new_dead_root,
                expected_key_int=int.from_bytes(kb, "big"),
                expected_value_hash=val_hash,
                blocked_value=blk,
            ):
                raise ValueError("native SpliceDualTreeProof failed self-verification")
            return env
        except BaseException:
            # Atomic dual-tree rollback: undo BOTH dead_tree insertion and live_tree deletion (W1-10-S01-F03)
            if inserted_dead:
                dead_tree.delete_one(kb)
            live_tree.insert_one(kb, val_hash)
            raise


def verify_dual_tree_deletion_proof_native(
    proof: Union[SpliceDualTreeProof, bytes],
    *,
    public_key: bytes,
    expected_domain_tag: Optional[bytes] = SPLICE_DUAL_TREE_DOMAIN_TAG,
    expected_config_digest: Optional[bytes] = None,
    expected_seq: Optional[int] = None,
    expected_old_live_root: Optional[bytes] = None,
    expected_new_live_root: Optional[bytes] = None,
    expected_old_dead_root: Optional[bytes] = None,
    expected_new_dead_root: Optional[bytes] = None,
    expected_key_int: Optional[int] = None,
    expected_value_hash: Optional[bytes] = None,
    blocked_value: bytes = SPLICE_BLOCKED_VALUE,
    native_lib: Optional[_ctypes.CDLL] = None,
) -> bool:
    """Fail-closed offline verification of a `SpliceDualTreeProof` accelerated by freestanding C99.

    Falls back seamlessly to pure-Python ``verify_dual_tree_deletion_proof`` when no C99
    compiler is available, guaranteeing 100% identical accept/reject semantics.
    """
    lib = native_lib if native_lib is not None else load_native_splice_lib()
    if lib is None:
        return verify_dual_tree_deletion_proof(
            proof,
            public_key=public_key,
            expected_domain_tag=expected_domain_tag,
            expected_config_digest=expected_config_digest,
            expected_seq=expected_seq,
            expected_old_live_root=expected_old_live_root,
            expected_new_live_root=expected_new_live_root,
            expected_old_dead_root=expected_old_dead_root,
            expected_new_dead_root=expected_new_dead_root,
            expected_key_int=expected_key_int,
            expected_value_hash=expected_value_hash,
            blocked_value=blocked_value,
        )
    try:
        if type(proof) is bytes:
            wire = proof
            env = SpliceDualTreeProof.from_bytes(wire)
        elif type(proof) is SpliceDualTreeProof:
            env = proof
            wire = env.to_bytes()
        else:
            return False

        if not _is_digest32(public_key) or not _is_digest32(blocked_value):
            return False
        if type(env.signature) is not bytes or len(env.signature) != 64:
            return False

        if expected_domain_tag is not None:
            if type(expected_domain_tag) is not bytes or not hmac.compare_digest(
                env.domain_tag, expected_domain_tag
            ):
                return False
        if expected_config_digest is not None:
            if not _is_digest32(expected_config_digest) or not hmac.compare_digest(
                env.config_digest, expected_config_digest
            ):
                return False
        if expected_seq is not None:
            if type(expected_seq) is not int or env.seq != expected_seq:
                return False
        if expected_old_live_root is not None:
            if not _is_digest32(expected_old_live_root) or not hmac.compare_digest(
                env.old_live_root, expected_old_live_root
            ):
                return False
        if expected_new_live_root is not None:
            if not _is_digest32(expected_new_live_root) or not hmac.compare_digest(
                env.new_live_root, expected_new_live_root
            ):
                return False
        if expected_old_dead_root is not None:
            if not _is_digest32(expected_old_dead_root) or not hmac.compare_digest(
                env.old_dead_root, expected_old_dead_root
            ):
                return False
        if expected_new_dead_root is not None:
            if not _is_digest32(expected_new_dead_root) or not hmac.compare_digest(
                env.new_dead_root, expected_new_dead_root
            ):
                return False
        if expected_key_int is not None:
            if type(expected_key_int) is not int or not (0 <= expected_key_int < SPLICE_KEY_SPACE):
                return False
            if not hmac.compare_digest(env.key_hash, splice_key_bytes(expected_key_int)):
                return False
        if expected_value_hash is not None:
            if not _is_digest32(expected_value_hash) or not hmac.compare_digest(
                env.value_hash, expected_value_hash
            ):
                return False

        hdr_len_c = _ctypes.c_uint32(0)
        ok_merkle = lib.splice_c_verify_dual_tree_merkle(
            wire,
            len(wire),
            blocked_value,
            _ctypes.byref(hdr_len_c),
        )
        if ok_merkle != 1:
            return False
        hdr_len = int(hdr_len_c.value)
        if hdr_len <= 0 or hdr_len > len(wire) - 68:
            return False
        return bool(ed25519_verify(public_key, wire[:hdr_len], env.signature))
    except (ValueError, TypeError, OverflowError):
        return False


__all__ = [
    "Fork",
    "NativeSpliceTree",
    "SPLICE_BLOCKED_VALUE",
    "SPLICE_DUAL_TREE_DOMAIN_TAG",
    "SPLICE_DUAL_TREE_MAGIC",
    "SPLICE_EMPTY_HASH",
    "SPLICE_KEY_SPACE",
    "ShardSummary",
    "SpliceBatchStep",
    "SpliceDualTreeProof",
    "SpliceNode",
    "SpliceTree",
    "Tip",
    "build_dual_tree_deletion_proof",
    "build_dual_tree_deletion_proof_native",
    "load_native_splice_lib",
    "splice_cold",
    "splice_distributed_proof",
    "splice_find",
    "splice_fork",
    "splice_fork_hash",
    "splice_frame",
    "splice_key",
    "splice_key_bytes",
    "splice_key_from_bytes",
    "splice_leaf_hash",
    "splice_leaves",
    "splice_patch",
    "splice_prove",
    "splice_prove_batch_delete",
    "splice_role",
    "splice_root",
    "splice_seal",
    "splice_text",
    "splice_tip",
    "splice_top_tree",
    "splice_tree_config",
    "splice_u64",
    "splice_verify",
    "splice_verify_batch_delete",
    "verify_dual_tree_deletion_proof",
    "verify_dual_tree_deletion_proof_native",
]
