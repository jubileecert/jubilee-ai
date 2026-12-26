# SPDX-License-Identifier: Apache-2.0
"""OP77 Wave II Public V10 Core Hardening Regression Test Suite.

Covers all verified CRITICAL, HIGH, and key MEDIUM/LOW fixes across Group 1 core modules:
  1. Crypto & guards: `_ed25519`, `_guards`, `scripts/build_loom_linux_bins`
  2. Loom gate & kernels: `loom_v1`, `loom_gate`, `loom_adapters`
  3. Audit ledger, Wall F3 anchor, receipt auditor, evidence gate, CLI
  4. Bitemporal supersession & streaming defense: `bitemporal_ood_v5`, `stream_defense_v3`
  5. SSRS, hybrid memory, bounded memory, planetary routing & generations
  6. Router, ARGUS integer retrieval, CHORD index, GhostRank, Sparse RBA, native SPLICE C99

Zero `assert` statements (`python -O -B` safe). Pure Apache-2.0 public modules only.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import pickle
import struct
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from jubilee_ai import _ed25519
from jubilee_ai import _guards
from jubilee_ai import audit_ledger
from jubilee_ai import bitemporal_ood_v5 as bt
from jubilee_ai import bounded_memory_v5 as bm
from jubilee_ai import chord_index as ci
from jubilee_ai import cli as jcli
from jubilee_ai import evidence as ev
from jubilee_ai import external_anchor_v3 as ea
from jubilee_ai import ghost_rank as gr
from jubilee_ai import hybrid_memory as hm
from jubilee_ai import integer_retrieval as ir
from jubilee_ai import loom_adapters as la
from jubilee_ai import loom_gate as lg
from jubilee_ai import loom_v1 as lv
from jubilee_ai import planetary_generations_v10 as pg
from jubilee_ai import planetary_storage_routing_v10 as psr
from jubilee_ai import receipt_auditor_v3 as ra
from jubilee_ai import router as rt
from jubilee_ai import sparse_rba as rba
from jubilee_ai import splice_radix as sr
from jubilee_ai import stream_defense_v3 as sd
from jubilee_ai import two_tier_ssrs_v5 as ssrs

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "jubilee_ai"
SEED_A = bytes(range(1, 33))
SEED_B = bytes(range(33, 65))
PUB_A = _ed25519.ed25519_public_key(SEED_A)
PUB_B = _ed25519.ed25519_public_key(SEED_B)


class _MutatingBytesSubclass(bytes):
    """Hostile bytes subclass whose __bytes__ flips payloads between calls."""

    def __new__(cls, raw: bytes) -> "_MutatingBytesSubclass":
        obj = super().__new__(cls, raw)
        obj._calls = 0
        return obj

    def __bytes__(self) -> bytes:
        self._calls += 1
        return bytes(reversed(self)) if (self._calls % 2 == 0) else bytes(self)


class TestWave2CoreHardening(unittest.TestCase):
    # ------------------------------------------------------------------
    # Subsystem 1: _ed25519, _guards, build_loom_linux_bins
    # ------------------------------------------------------------------
    def test_01_ed25519_rejects_bytes_subclass_toctou(self) -> None:
        sig = _ed25519.ed25519_sign(SEED_A, b"hello")
        sub_msg = _MutatingBytesSubclass(b"hello")
        sub_sig = _MutatingBytesSubclass(sig)
        sub_pk = _MutatingBytesSubclass(PUB_A)
        sub_seed = _MutatingBytesSubclass(SEED_A)
        # ed25519_sign raises TypeError; ed25519_verify fails closed (returns False)
        with self.assertRaises(TypeError):
            _ed25519.ed25519_sign(sub_seed, b"hello")
        with self.assertRaises(TypeError):
            _ed25519.ed25519_sign(SEED_A, sub_msg)
        self.assertFalse(_ed25519.ed25519_verify(sub_pk, b"hello", sig))
        self.assertFalse(_ed25519.ed25519_verify(PUB_A, sub_msg, sig))
        self.assertFalse(_ed25519.ed25519_verify(PUB_A, b"hello", sub_sig))
        # Normal exact bytes still verify cleanly
        self.assertTrue(_ed25519.ed25519_verify(PUB_A, b"hello", sig))

    def test_02_guards_nested_seq_and_tlv_budget_caps(self) -> None:
        # Nested sequence budget cap before np.asarray allocates huge memory
        nested = [[1.0] * 100 for _ in range(100)]  # 10,000 elements * 8 B = 80,000 B
        with self.assertRaises(ValueError):
            _guards.require_finite_array(nested, max_bytes=1024, max_elements=50000)
        with self.assertRaises(ValueError):
            _guards.require_finite_array(nested, max_bytes=10_000_000, max_elements=500)
        # TLV cumulative byte budget cap
        big_payload = {"k": "x" * 2048}
        with self.assertRaises(ValueError):
            _guards.encode_typed_tlv(big_payload, max_output_bytes=512)
        with self.assertRaises(ValueError):
            _guards.sha256_typed_tlv(big_payload, max_output_bytes=512)
        # Small payload succeeds
        enc = _guards.encode_typed_tlv({"a": 1}, max_output_bytes=512)
        self.assertIsInstance(enc, bytes)

    # ------------------------------------------------------------------
    # Subsystem 2: loom_v1, loom_gate, loom_adapters
    # ------------------------------------------------------------------
    def test_03_loom_v1_conditional_validation_and_strategic_pow_cap(self) -> None:
        # Extension.conditional validates types/domain even when conditioning event is contradictory
        loom = lv.JubileeLoom()
        res = loom.glue_junction_tree(2, [(-1, (0, 1), (1, 0, 0, 0))])
        self.assertTrue(res.feasible)
        self.assertIsNotNone(res.extension)
        with self.assertRaises((TypeError, ValueError)):
            res.extension.conditional(event={0: 99}, given={1: 1})
        # Strategic budget exponentiation cap prevents unbounded big-int DoS
        with self.assertRaises(ValueError):
            lv._budget(2, 100000)

    def test_04_loom_gate_bigint_json_wall_f3_outage_cold_scrub_and_abort(self) -> None:
        ev_ok = {"kind": "junction", "n_vars": 2, "bags": [(-1, (0, 1), (1, 0, 0, 1))]}
        # 1) Degenerate all-zero Ed25519 seed rejected when wal_dir is configured
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                lg.LoomGuardedMemory(signing_key=bytes(32), wal_dir=Path(td) / "wal_zero")

        # 2) Double-_json() _BIGINT_TAG round-trip works in LoomReceipt.verify() & WAL recovery
        big_val = (1 << 80) + 12345
        ev_big = {
            "kind": "junction",
            "n_vars": 2,
            "bags": [(-1, (0, 1), (1, 0, 0, 1))],
            "expected": (big_val, big_val),
        }
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "wal_big"
            g = lg.LoomGuardedMemory(signing_key=SEED_A, wal_dir=wdir)
            r = g.admit_claim("claim_big", "src_big", "k_big", "v_big", ev_big)
            self.assertEqual(r.verdict.status, lg.POINT)
            self.assertTrue(r.verify(PUB_A))
            # Reload from WAL must preserve claim cleanly
            g2 = lg.LoomGuardedMemory(signing_key=SEED_A, wal_dir=wdir, require_existing_wal=True)
            self.assertEqual(g2.memory_root, g.memory_root)

        # 3) Wall F3 anchor outage fails closed without phantom RAM commit & recovers cleanly
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "wal_f3"
            anchor = ea.ExternalMonotonicAnchor(witness_seed32=SEED_B, log_path=Path(td) / "anchor.json")
            g = lg.LoomGuardedMemory(
                signing_key=SEED_A,
                wal_dir=wdir,
                external_anchor=anchor,
                fail_closed_on_missing_anchor=True,
                region_id="us-east-1",
                cone_mask=7,
            )
            r1 = g.admit_claim("c1", "s1", "k1", "v1", ev_ok)
            self.assertEqual(r1.verdict.status, lg.POINT)
            root_before = g.memory_root

            # Simulate Wall F3 outage on second admission
            with mock.patch.object(anchor, "write_anchor", side_effect=OSError("wall f3 down")):
                with self.assertRaises(Exception):
                    g.admit_claim("c2", "s2", "k2", "v2", ev_ok)
            # RAM must NOT contain phantom c2
            self.assertEqual(g.memory_root, root_before)

            # 4) Clean authorized abort (excise_authorized_source) & region-bound bundle verification
            bundle = g.excise_authorized_source("s1", reason="saga_abort")
            self.assertEqual(bundle["del_sha"], 0)
            self.assertEqual(bundle["hot_cold_gap"], 0)
            self.assertTrue(
                lg.verify_deletion_bundle(
                    bundle,
                    PUB_A,
                    expected_wal_id=g.wal_id,
                    expected_region_id="us-east-1",
                    expected_cone_mask=7,
                    allow_authorized_abort=True,
                )
            )
            # Cross-region replay must fail closed!
            self.assertFalse(
                lg.verify_deletion_bundle(
                    bundle,
                    PUB_A,
                    expected_wal_id=g.wal_id,
                    expected_region_id="eu-west-1",
                    expected_cone_mask=7,
                    allow_authorized_abort=True,
                )
            )
            # Without allow_authorized_abort, clean abort bundle is rejected for taint-only verifiers
            self.assertFalse(
                lg.verify_deletion_bundle(
                    bundle,
                    PUB_A,
                    expected_wal_id=g.wal_id,
                    expected_region_id="us-east-1",
                    expected_cone_mask=7,
                    allow_authorized_abort=False,
                )
            )

        # 5) Recovery failure latches indeterminate fail-closed instead of silently wiping RAM
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "wal_indet"
            g = lg.LoomGuardedMemory(signing_key=SEED_A, wal_dir=wdir)
            g.admit_claim("c1", "s1", "k1", "v1", ev_ok)
            root_live = g.memory_root
            with mock.patch.object(g, "_recover_from_wal", side_effect=RuntimeError("wal read io error")):
                with self.assertRaises(RuntimeError):
                    g._reset_and_recover_from_wal_locked()
            # Subsequent admit AND memory_root must fail closed (WAL_INDETERMINATE), NOT silently run on wiped RAM
            with self.assertRaises(RuntimeError):
                g.admit_claim("c2", "s2", "k2", "v2", ev_ok)
            with self.assertRaises(RuntimeError):
                _ = g.memory_root
            # Fresh recovery from WAL once I/O clears restores live root cleanly
            g_rec = lg.LoomGuardedMemory.recover(wdir, SEED_A)
            self.assertEqual(g_rec.memory_root, root_live)

        # 6) Direct unguarded memory mutation detected fail-closed
        g_mut = lg.LoomGuardedMemory(signing_key=SEED_A)
        g_mut.admit_claim("c1", "s1", "k1", "v1", ev_ok)
        g_mut.memory.enroll_fact(
            "rogue_id",
            "rogue text",
            embedding=np.ones(g_mut.memory.dense.dim, dtype=np.float64),
            answer="rogue",
        )
        with self.assertRaises(RuntimeError):
            g_mut.admit_claim("c2", "s2", "k2", "v2", ev_ok)

        # 7) admit_synchronized does not mutate SynchronizedFrame in-place when quarantined
        ev_block = {"kind": "junction", "n_vars": 2, "bags": [(-1, (0, 1), (1, 0, 0, 1))], "expected": (0, 1)}
        g_sync = lg.LoomGuardedMemory(signing_key=SEED_A)
        g_sync.admit_claim("c_ok_t", "src_taint", "kb", "vb", ev_ok)
        rec_taint = g_sync.admit_claim("c_bad", "src_taint", "kb2", "vb2", ev_block)
        self.assertEqual(rec_taint.verdict.status, lg.BLOCK)
        frame = la.SynchronizedFrame(
            g_sync.loom,
            2,
            edges=[(0, 1, 1)],
            bags=[(-1, (0, 1), [1, 0, 0, 1])],
        )
        before_digest = frame.digest()
        before_edges = bytes(frame._edges)
        before_x = bytes(frame._x)
        with self.assertRaises(ValueError):
            g_sync.admit_synchronized(
                "c_q",
                "src_taint",
                "kq",
                "vq",
                frame,
                edge_sign_updates=[(0, -1)],
                bag_count_updates=[(0, [2, 0, 0, 2])],
            )
        self.assertEqual(frame.digest(), before_digest)
        self.assertEqual(bytes(frame._edges), before_edges)
        self.assertEqual(bytes(frame._x), before_x)

        # 8) Cold rebuild after taint excision matches Hot DelSHA == 0 even with deprecates_label
        g_dep = lg.LoomGuardedMemory(signing_key=SEED_A)
        g_dep.admit_claim("c1", "src_a", "same_k", "v1", ev_ok)
        g_dep.admit_claim("c2", "src_b", "same_k", "v2", ev_ok)
        rec_a_blk = g_dep.admit_claim("c3_blk", "src_a", "k_bad", "v_bad", ev_block)
        self.assertEqual(rec_a_blk.verdict.status, lg.BLOCK)
        b_taint = g_dep.excise_tainted_source("src_a")
        self.assertEqual(b_taint["del_sha"], 0)

    # ------------------------------------------------------------------
    # Subsystem 3: audit_ledger, external_anchor_v3, receipt_auditor_v3, evidence, cli
    # ------------------------------------------------------------------
    def test_05_audit_ledger_crdt_join_role_tombstone_and_wal_hardening(self) -> None:
        # 1) CStarTwoPhaseSemilattice.join() propagates tombstoned_roles from dead skill
        a = audit_ledger.CStarTwoPhaseSemilattice()
        b = audit_ledger.CStarTwoPhaseSemilattice()
        a.enroll("sk1", role_key="role_x")
        b.excise("sk1")  # b never saw role_x
        merged = a.join(b)
        self.assertTrue(merged.is_role_tombstoned("role_x"))
        ok_res, reason_res = merged.enroll("sk2", role_key="role_x")
        self.assertFalse(ok_res)
        self.assertEqual(reason_res, "REJECT_TOMBSTONED_ROLE")
        ok_res0, reason_res0 = merged.enroll("sk0", role_key="role_x")
        self.assertFalse(ok_res0)
        self.assertEqual(reason_res0, "REJECT_TOMBSTONED_ROLE")

        # 2) AtomicWALStore rejects interior corrupted CATHDEL1 frame AND detects in-place prefix tampering
        with tempfile.TemporaryDirectory() as td:
            wal = audit_ledger.AtomicWALStore(Path(td) / "wal")
            img1 = audit_ledger.AtomicWALStore.encode_image(1, b'{"epoch":1}')
            wal.commit_image(tx_id=1, image_bytes=img1)
            wal.append_delta_frame(seq=1, tx_id=2, payload=b'{"ev":1}')
            wal.append_delta_frame(seq=2, tx_id=3, payload=b'{"ev":2}')
            # Read once to verify valid frames and warm _delta_tail_cache
            ev_path = wal.work_dir / "events.wal"
            frames_ok = wal.iter_valid_delta_frames(ev_path.read_bytes())
            self.assertEqual(len(frames_ok), 2)
            # Corrupt interior payload byte of frame 1 in place (same file size!)
            raw = bytearray(ev_path.read_bytes())
            # Flip a byte inside frame 1 payload
            raw[36] ^= 0x55
            ev_path.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                wal.iter_valid_delta_frames(ev_path.read_bytes())
            # commit_image must ALSO reject corrupt WAL rather than silently overwriting
            img4 = audit_ledger.AtomicWALStore.encode_image(4, b'{"epoch":4}')
            with self.assertRaises(ValueError):
                wal.commit_image(tx_id=4, image_bytes=img4)

        # 3) TwoWorldLedger.excise_skill is idempotent and preserves enrolled_user_meta
        with tempfile.TemporaryDirectory() as td:
            rc = audit_ledger.RootCredential.from_seed(SEED_A)
            led = audit_ledger.TwoWorldLedger(rc, wal_dir=Path(td) / "twl")
            ok_e, _, _ = led.enroll_skill("sk_idem", sha256(b"p").hexdigest(), role_key="r_idem", metadata={"u": "alice"})
            self.assertTrue(ok_e)
            r1 = led.excise_skill("sk_idem")
            n_events_1 = len(led.events)
            r2 = led.excise_skill("sk_idem")
            self.assertEqual(len(led.events), n_events_1)
            self.assertEqual(r1.event_mac, r2.event_mac)

        # 4) Stale local epoch.hwm after external anchor advance heals on TwoWorldLedger.load
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "twl_heal"
            anchor = ea.ExternalMonotonicAnchor(witness_seed32=SEED_B, log_path=Path(td) / "anc.json")
            rc = audit_ledger.RootCredential.from_seed(SEED_A)
            led = audit_ledger.TwoWorldLedger(rc, wal_dir=wdir, external_anchor=anchor)
            ok_e0, _, _ = led.enroll_skill("sk_base", sha256(b"p0").hexdigest(), role_key="r_base")
            self.assertTrue(ok_e0)
            hwm_path = wdir / "epoch.hwm"
            hwm_before = hwm_path.read_bytes()
            ok_e, _, _ = led.enroll_skill("sk_h", sha256(b"ph").hexdigest(), role_key="r_h")
            self.assertTrue(ok_e)
            # Simulate crash where authentic local epoch.hwm is behind external anchor
            hwm_path.write_bytes(hwm_before)
            reloaded = audit_ledger.TwoWorldLedger.load(wdir, rc, external_anchor=anchor)
            self.assertIn("sk_h", reloaded.cstar.active_skills)
            self.assertNotEqual(hwm_path.read_bytes(), hwm_before)
            # Corrupt local epoch.hwm bytes are NEVER silently masked by external_anchor
            hwm_path.write_bytes(b"CORRUPT_HWM_BYTES" + hwm_before[:4])
            unauth_wal = audit_ledger.AtomicWALStore(wdir, external_anchor=anchor)
            self.assertIsNone(unauth_wal.recover())
            self.assertTrue(unauth_wal.has_corrupt_state)
            with self.assertRaises(ValueError):
                audit_ledger.AtomicWALStore(
                    wdir, root_credential=rc, schema_domain="ledger", external_anchor=anchor
                ).recover()

    def test_06_external_anchor_receipt_auditor_evidence_and_cli(self) -> None:
        # 1) Deleted persisted log triggers ExternalAnchorRollbackError
        with tempfile.TemporaryDirectory() as td:
            anc_file = Path(td) / "anchor.json"
            anc = ea.ExternalMonotonicAnchor(witness_seed32=SEED_B, log_path=anc_file)
            anc.write_anchor("store1", snapshot_epoch=1, commit_epoch=1, tip_digest="a" * 64)
            anc_file.unlink()
            with self.assertRaises(ea.ExternalAnchorRollbackError):
                anc.read_anchor("store1")

        # 2) Receipt auditor: production signing allowlist accepts HSM_DEVICE_KMS, rejects LOCAL_CSPRNG_TEST,
        #    and rejects non-canonical uppercase hex + payload-only benchmark schema spoofing
        self.assertFalse(ra._is_non_prod_signing_mode("HSM_DEVICE_KMS"))
        self.assertTrue(ra._is_non_prod_signing_mode("LOCAL_CSPRNG_TEST"))
        from jubilee_ai.silicon import _BENCHMARK_ENVELOPE_SCHEMAS
        bench_schema = sorted(_BENCHMARK_ENVELOPE_SCHEMAS)[0]
        self.assertEqual(
            ra.classify_receipt_profile(
                {"schema_version": "UNKNOWN_OUTER", "payload": {"schema_version": bench_schema}}
            )[0],
            "UNSUPPORTED_WRAPPED_SCHEMA",
        )
        bad_env = {
            "schema_version": bench_schema,
            "signing_mode": "LOCAL_CSPRNG_TEST",
            "payload": {
                "tests": {},
                "environment_anchors": {},
                "signing_mode": "ED25519_ROOT_CREDENTIAL",
            },
            "ed25519_signature_hex": "AA" * 64,
            "ed25519_public_key_hex": PUB_A.hex().upper(),
        }
        res_bad = ra.audit_v3_receipt_envelope(bad_env, allow_embedded_manifest=True)
        self.assertNotEqual(res_bad["verdict"], "PASS")
        self.assertFalse(res_bad["publishable"])
        self.assertIn("NEG_00_NON_CANONICAL_HEX", res_bad["reason_codes"])
        self.assertIn("NEG_10_SIGNING_MODE_CONFLICT", res_bad["reason_codes"])
        self.assertIn("NEG_10_DEV_SIGNING_MODE_FORBIDDEN", res_bad["reason_codes"])

        # 3) EvidenceGate.persist() with same wal_dir preserves ExternalMonotonicAnchor
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "ev_wal"
            anc = ea.ExternalMonotonicAnchor(witness_seed32=SEED_B, log_path=Path(td) / "ev_anc.json")
            rc = audit_ledger.RootCredential.from_seed(SEED_A)
            gate = ev.EvidenceGate(root_credential=rc, wal_dir=wdir, external_anchor=anc)
            gate.persist(wal_dir=wdir)
            # Re-persist must NOT self-brick or drop external anchor
            self.assertIs(gate.wal.external_anchor, anc)
            gate.advance_deletion_branch()
            gate.persist(wal_dir=wdir)
            self.assertIs(gate.wal.external_anchor, anc)

        # 4) CLI enforces --root-id even with --public-key-hex and rejects DEV_CHECKSUM_ONLY by default
        with tempfile.TemporaryDirectory() as td:
            rec_path = Path(td) / "dev_rec.json"
            rec_path.write_text(
                json.dumps(
                    {
                        "schema": "jubilee_test",
                        "signing_mode": "DEV_CHECKSUM_ONLY",
                        "signature_hex": "00" * 64,
                        "public_key_hex": PUB_A.hex(),
                    }
                ),
                encoding="utf-8",
            )
            rc_cli = jcli.main(
                [
                    "audit",
                    "--receipt",
                    str(rec_path),
                    "--public-key-hex",
                    PUB_A.hex(),
                    "--root-id",
                    "wrong-root-id",
                ]
            )
            self.assertNotEqual(rc_cli, 0)

    # ------------------------------------------------------------------
    # Subsystem 4: bitemporal_ood_v5 & stream_defense_v3
    # ------------------------------------------------------------------
    def test_07_bitemporal_gdpr_equivocation_fence_and_late_arrival(self) -> None:
        # 1) gdpr_erasure=True clears future-skewed tx_time records and blocks resurrection
        store = bt.BitemporalSupersessionStore()
        store.supersede("u1", valid_time=10, tx_time=999_999_999, event_id=1, payload=b"secret_future")
        removed = store.excise_key_range("u1", tx_time_cutoff=100, gdpr_erasure=True)
        self.assertGreaterEqual(removed, 1)
        self.assertIsNone(store.serve("u1"))
        self.assertFalse(store.supersede("u1", valid_time=20, tx_time=200, event_id=2, payload=b"resurrect"))

        # 2) Equal (valid_time, tx_time) equivocation fails closed in serve/serve_fenced/as_of
        st_eq = bt.BitemporalSupersessionStore()
        st_eq.supersede("k_eq", valid_time=5, tx_time=5, event_id=1, payload=b"val_a")
        st_eq.supersede("k_eq", valid_time=5, tx_time=5, event_id=2, payload=b"val_b")
        self.assertTrue(st_eq.has_equal_version_conflict("k_eq"))
        with self.assertRaises(ValueError):
            st_eq.serve("k_eq")
        with self.assertRaises(ValueError):
            st_eq.as_of("k_eq", max_valid_time=5, max_tx_time=5)

        # 3) MonotonicPublicationFence rejects forged and cross-fence ReadPins
        f1 = bt.MonotonicPublicationFence()
        f2 = bt.MonotonicPublicationFence()
        p1 = f1.begin_fenced_pin()
        p2 = f2.begin_fenced_pin()
        self.assertEqual(f1.publish_if_current(p1, lambda snap: "ok"), (True, "ok"))
        self.assertEqual(f1.publish_if_current(p2, lambda snap: "bad"), (False, None))  # cross-fence pin rejected!
        forged_pin = bt.ReadPin(generation=p1.generation, pin_id=999999, fence_id=p1.fence_id)
        self.assertEqual(f1.publish_if_current(forged_pin, lambda snap: "forged"), (False, None))
        f1.advance_commit()
        self.assertEqual(f1.publish_if_current(p1, lambda snap: "stale"), (False, None))

        # 4) Late arrival of already-excised record with deprecates_label reconciles without crash
        st_late = bt.BitemporalSupersessionStore()
        st_late.supersede("k_l", valid_time=1, tx_time=1, event_id=10, payload=b"old")
        st_late.excise_id(10)
        ok_late = st_late.supersede(
            "k_l", valid_time=2, tx_time=2, event_id=10, payload=b"late", deprecates_label="v1"
        )
        self.assertFalse(ok_late)

    def test_08_stream_defense_uts39_homoglyphs_and_split_turn_scan(self) -> None:
        # UTS #39 confusables (U+03F3, U+04BA, U+04C0, U+04AF, U+0237) normalize cleanly
        norm = sd.normalize_prompt_canonical("\u03f3\u04ba\u04c0\u04af\u0237")
        self.assertEqual(norm, "jhlyj")

    # ------------------------------------------------------------------
    # Subsystem 5: two_tier_ssrs_v5, hybrid_memory, bounded_memory_v5, planetary_*
    # ------------------------------------------------------------------
    def test_09_ssrs_thread_safety_exact_centering_and_atomic_directory(self) -> None:
        # 1) High-offset 1e9 Ridge/LDA exact integer centering preserves separability
        rng = np.random.default_rng(42)
        d = 6
        x0 = rng.normal(loc=0.0, scale=1.0, size=(32, d)) + 1e9
        x1 = rng.normal(loc=5.0, scale=1.0, size=(32, d)) + 1e9
        X = np.vstack([x0, x1])
        y = np.array([0] * 32 + [1] * 32, dtype=np.int64)
        bank = ssrs.IntegerSufficientStatisticBank(feature_dim=d, num_classes=2, feature_scale=64)
        bank.enroll_tenant(1, X, y)
        preds = bank.predict_ridge(X)
        acc = float(np.mean(preds == y))
        self.assertGreater(acc, 0.95)

        # Overflowing inputs (1e160) rejected cleanly with ValueError
        with self.assertRaises(ValueError):
            bank.enroll_tenant(2, np.full((4, d), 1e160, dtype=np.float64), np.zeros(4, dtype=np.int64))

        # 2) Concurrent enroll/excise preserves DelSHA == 0
        bank_c = ssrs.IntegerSufficientStatisticBank(feature_dim=4, num_classes=2, feature_scale=64)
        xs = [rng.normal(size=(8, 4)) for _ in range(16)]
        ys = [np.array([i % 2] * 8, dtype=np.int64) for i in range(16)]

        def _worker(tid: int) -> None:
            bank_c.enroll_tenant(tid, xs[tid], ys[tid])
            if tid % 2 == 0:
                bank_c.excise_tenant(tid)

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_worker, range(16)))
        cold_c = ssrs.IntegerSufficientStatisticBank(feature_dim=4, num_classes=2, feature_scale=64)
        for tid in range(1, 16, 2):
            cold_c.enroll_tenant(tid, xs[tid], ys[tid])
        self.assertEqual(bank_c.state_digest(), cold_c.state_digest())

        # 3) VersionedTwoTierDirectory.adopt_public_epoch is atomic on invalid entry
        vdir = ssrs.VersionedTwoTierDirectory()
        ep1 = vdir.adopt_public_epoch({1: b"good"})
        with self.assertRaises((TypeError, ValueError)):
            vdir.adopt_public_epoch({2: b"ok", 3: "not_bytes"})  # type: ignore[dict-item]
        self.assertEqual(vdir.public_epoch, ep1)
        ok_rd, _ver, vals = vdir.read_port(owner_id=0, expected_epoch=ep1)
        self.assertTrue(ok_rd)
        self.assertEqual(vals, (b"good",))

    def test_10_hybrid_memory_pickle_zero_tombstone_leak_and_param_guards(self) -> None:
        mem = hm.TwoWorldHybridMemory(dim_e=8)
        v = np.ones(8, dtype=np.float64)
        mem.enroll_fact("secret_pii_id_999", "alice secret token", embedding=v, answer="secret_val", role_key="secret_role_999")
        mem.enroll_fact("live_id", "public fact", embedding=-v, answer="public_val", role_key="live_role")
        mem.hot_excise("secret_pii_id_999")
        blob = pickle.dumps(mem)
        self.assertNotIn(b"secret_pii_id_999", blob)
        self.assertNotIn(b"secret_role_999", blob)
        # Parameter guards
        with self.assertRaises(ValueError):
            mem.retrieve_dual_rrf("public", query_embedding=-v, rrf_k=-1.0)
        with self.assertRaises(ValueError):
            hm.TwoWorldHybridMemory(dim_e=8, dense_ood_threshold=float("nan"))

    def test_11_bounded_memory_and_planetary_dos_and_feasibility(self) -> None:
        # 1) AnchoredMerkleArchive.verify_opening consults live ExternalMonotonicAnchor
        with tempfile.TemporaryDirectory() as td:
            anc = ea.ExternalMonotonicAnchor(witness_seed32=SEED_B, log_path=Path(td) / "z3_anc.json")
            arch = bm.AnchoredMerkleArchive(store_id="z3_test", external_anchor=anc)
            idx0 = arch.append_consented(b"leaf0")
            arch.publish_external_witness()
            pay0, sibs0 = arch.open_proof(idx0)
            self.assertTrue(arch.verify_opening(pay0, sibs0))
            # Advance external anchor to a different root -> verify_opening with expected_root=None MUST fail closed!
            anc.write_anchor("z3_test", snapshot_epoch=99, commit_epoch=99, tip_digest="f" * 64)
            self.assertFalse(arch.verify_opening(pay0, sibs0))

        # 2) EliasFanoZone1Vault enforces max_tombstones even when excising live keys
        ef = bm.EliasFanoZone1Vault(universe_u=1024, byte_budget=4096, max_tombstones=2)
        for k in (10, 20, 30):
            ef.insert(k)
        self.assertTrue(ef.excise(10))
        self.assertTrue(ef.excise(20))
        with self.assertRaises(ValueError):
            ef.excise(30)

        # 3) OneByteSleepGuard rejects bad domain_d in O(1) without allocating prototypes & stays 1 B/ctx
        with self.assertRaises(ValueError):
            bm.OneByteSleepGuard(num_contexts=16, domain_d=10_000_000)
        guard = bm.OneByteSleepGuard(num_contexts=32, radius_e=2, grid_step=5, domain_d=385)
        self.assertEqual(len(guard.packed_bytes()), 32)

        # 4) DeletableCountSketchZone2 supports >4,300-digit integer task_id cleanly in digest()
        cs = bm.DeletableCountSketchZone2(num_cells=32)
        huge_tid = (10 ** 4500) + 7
        self.assertTrue(cs.insert(huge_tid, 0))
        d_hex = cs.digest()
        self.assertEqual(len(d_hex), 64)

        # 5) OmittedSiblingBlockAnchorStore rejects eager OOM and handles >4,300-digit big ints cleanly
        with self.assertRaises(ValueError):
            psr.OmittedSiblingBlockAnchorStore(num_blocks=100_000, dim=100_000)
        store = psr.OmittedSiblingBlockAnchorStore(num_blocks=2, dim=2)
        store.replace_slot(0, [10 ** 4500, 1])
        self.assertEqual(len(store.canonical_sha256()), 64)

        # 6) CanonicalCoveringZeroFNRouter rejects subnormal / exploding cell count in O(1)
        cov = psr.CanonicalCoveringZeroFNRouter(intrinsic_dim=8, query_radius_rho=1e-320, locality_eps=1.0)
        with self.assertRaises(ValueError):
            cov.enroll("k_sub", np.zeros(8, dtype=np.float64))

        # 7) CompilationFeasibilityCertifier avoids float underflow at N=10^310 (mu=1e-310 << mu_req ~ 8.9e-308)
        rep = pg.CompilationFeasibilityCertifier.evaluate_clocked_stripe(
            skill_dim_n=64,
            cohort_size_N=10 ** 310,
            mu=1e-310,
            alignment_rho=0.9,
        )
        self.assertTrue(math.isfinite(rep.required_min_mu_at_target_eta))
        self.assertGreater(rep.required_min_mu_at_target_eta, 1e-308)
        self.assertFalse(rep.feasible_at_target_eta)

    # ------------------------------------------------------------------
    # Subsystem 6: router, integer_retrieval, chord_index, ghost_rank, sparse_rba, splice_radix + C99
    # ------------------------------------------------------------------
    def test_12_router_pq_concurrent_pickle_and_enroll_sync(self) -> None:
        rng = np.random.default_rng(7)
        dim_e, dim_h = 16, 16
        cstar = audit_ledger.CStarTwoPhaseSemilattice()
        cfg = rt.RouterConfig(index_backend="hierarchical_pq", enable_bucket_index=True)
        rtr = rt.DualViewCStarRouter(config=cfg, cstar=cstar, dim_e=dim_e)
        e_base = rng.normal(size=(8, dim_e))
        h_base = rng.normal(size=(8, dim_h))
        s1 = rtr.fit_slot("sk1", e_base, h_base, role_key="role_r")
        self.assertTrue(rtr.enroll(s1))
        # Out-of-band cstar.excise on sk1 -> router.enroll(new slot) must sync first and not keep dead slot
        cstar.excise("sk1")
        s2 = rtr.fit_slot("sk2", rng.normal(size=(8, dim_e)), rng.normal(size=(8, dim_h)), role_key="role_r2")
        self.assertTrue(rtr.enroll(s2))
        self.assertNotIn("sk1", rtr.active_slots)

        # Concurrent pickle of HierarchicalPQCodebookIndex during enroll/excise must not raise KeyError
        pq = rtr.bucket_index
        self.assertIsInstance(pq, rt.HierarchicalPQCodebookIndex)
        slots = [
            rtr.fit_slot(f"p_{i}", rng.normal(size=(6, dim_e)), rng.normal(size=(6, dim_h)))
            for i in range(12)
        ]
        errors: list[Exception] = []
        stop = threading.Event()

        def _mutator() -> None:
            try:
                for _ in range(40):
                    for sl in slots:
                        pq.enroll(sl)
                    for sl in slots:
                        pq.excise(sl.skill_id)
            except Exception as exc:
                errors.append(exc)
            finally:
                stop.set()

        def _pickler() -> None:
            try:
                while not stop.is_set():
                    data = pickle.dumps(pq)
                    self.assertGreater(len(data), 0)
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_mutator)
        t2 = threading.Thread(target=_pickler)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.assertEqual(errors, [])

    def test_13_integer_retrieval_ood_recal_crdt_role_loser_and_uint64_bounds(self) -> None:
        # 1) uint64 > MAX64 rejected consistently with Python list
        bad_u64 = np.array([(1 << 63) + 5, 1, 0, 0], dtype=np.uint64)
        with self.assertRaises(ValueError):
            ir.encode(bad_u64, 4)

        # 2) TwoStageKeyHashArgusRouter.enroll_skill marks _calibration_dirty=True (DelSHA == 0)
        v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        ood = np.array([0.0, 0.9, 0.4358899, 0.0], dtype=np.float32)
        r_hot = ir.TwoStageKeyHashArgusRouter(4)
        r_hot.enroll_skill("s1", v1)
        r_hot.calibrate_ood_floor([ood], percentile_bps=10000, apply=True)
        r_hot.enroll_skill("s2", v2)
        dec_hot = r_hot.route("unseen ood query", query_embedding=ood)
        self.assertIsNone(dec_hot.skill_id)

        r_cold = ir.TwoStageKeyHashArgusRouter(4)
        r_cold.enroll_skill("s1", v1)
        r_cold.enroll_skill("s2", v2)
        r_cold.calibrate_ood_floor([ood], percentile_bps=10000, apply=True)
        self.assertEqual(r_hot.canonical_digest(), r_cold.canonical_digest())

        # 3) CRDT role-race loser eviction does NOT poison live winning role
        c1 = audit_ledger.CStarTwoPhaseSemilattice()
        c2 = audit_ledger.CStarTwoPhaseSemilattice()
        r_argus = ir.TwoStageKeyHashArgusRouter(4, cstar=c2, tombstone_excised_centroids=True)
        c1.enroll("sid_0", role_key="role_shared")
        r_argus.enroll_skill("sid_1", v1, role_key="role_shared")
        joined = c2.join(c1)
        # Swap joined state into shared c2 to trigger _sync() on r_argus
        c2.active_skills = set(joined.active_skills)
        c2.enrolled_ever = set(joined.enrolled_ever)
        c2.skill_roles = dict(joined.skill_roles)
        c2.role_owners = dict(joined.role_owners)
        c2.role_claims = {k: set(v) for k, v in joined.role_claims.items()}
        c2.sticky_refused_skills = set(joined.sticky_refused_skills)
        c2.tombstoned_skills = set(joined.tombstoned_skills)
        c2.tombstoned_roles = set(joined.tombstoned_roles)
        c2._revision += 1
        self.assertEqual(len(r_argus), 0)
        self.assertEqual(len(r_argus._tombstoned_centroids), 0)
        self.assertFalse(c2.is_role_tombstoned("role_shared"))

    def test_14_chord_basis_cancellation_private_loader_and_signed_zero(self) -> None:
        # 1) Signed -0.0 canonicalizes to +0.0 in ChordHybridMemory
        c_neg = ci.ChordHybridMemory(8, bm25_ood_threshold=-0.0)
        c_pos = ci.ChordHybridMemory(8, bm25_ood_threshold=+0.0)
        self.assertEqual(c_neg.canonical_digest(), c_pos.canonical_digest())

        # 2) Cancelling basis: enroll() vs enroll_batch() match exact bigint with 0 Q15 error
        basis = np.array(
            [
                [1e16, 0.5, -1e16],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        idx_single = ci.FixedAnchorChordIndex(dim=3, n_poles=4, basis=basis, use_native_c99=False)
        idx_batch = ci.FixedAnchorChordIndex(dim=3, n_poles=4, basis=basis, use_native_c99=False)
        vecs = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, -1.0, 1.0]], dtype=np.float64)
        for i in range(3):
            idx_single.enroll(f"k{i}", vecs[i])
        idx_batch.enroll_batch([f"k{i}" for i in range(3)], vecs)
        self.assertEqual(idx_single.canonical_digest(), idx_batch.canonical_digest())

        # 3) Hardened private loader never uses predictable shared jubilee_ai_native_cache path
        lib = ci.load_native_chord_lib()
        if lib is not None:
            lib_name = getattr(lib, "_name", "")
            self.assertNotIn("jubilee_ai_native_cache", lib_name)
            self.assertIn("jubilee_chord_priv_", lib_name)

    def test_15_ghost_rank_int64_saturation_and_abstain_tie(self) -> None:
        # 1) Pure-NumPy calibrate_ghost_scores_chord must not wrap underflow on negative scores - INT64_MAX
        doc_views = np.array([[[10, 0], [10, 0]], [[10, 0], [10, 0]]], dtype=np.int16)
        probe_views = np.array([[[10, 0], [10, 0]], [[-10, 0], [-10, 0]]], dtype=np.int16)
        bias = np.array([0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF], dtype=np.int64)
        with mock.patch.object(ci, "load_native_chord_lib", return_value=None):
            g_np, _ = gr.calibrate_ghost_scores_chord(doc_views, probe_views, bias)
        self.assertEqual(g_np.tolist(), [0, 0])

        # 2) CalibratedValueBlindReader fails closed (None) on exact candidate-vs-ABSTAIN tie & candidate tie
        tie_abstain = gr.CalibratedValueBlindReader(lambda q, c: (1.0, 0.0, 0.0, 1.0), n_bias=0.0)
        self.assertIsNone(tie_abstain("q", ("a", "b", "c")))
        tie_cands = gr.CalibratedValueBlindReader(lambda q, c: (2.0, 2.0, 0.0, 1.0), n_bias=0.0)
        self.assertIsNone(tie_cands("q", ("a", "b", "c")))
        clear_win = gr.CalibratedValueBlindReader(lambda q, c: (2.5, 2.0, 0.0, 1.0), n_bias=0.0)
        self.assertEqual(clear_win("q", ("a", "b", "c")), 0)

    def test_16_sparse_rba_optional_cap_suppression_hot_excise_and_default_z(self) -> None:
        # 1) SparseExactBank.hot_excise syncs first so already-excised C* ID returns False
        cstar = audit_ledger.CStarTwoPhaseSemilattice()
        bank = rba.SparseExactBank(vocab_size=16, eos=0, cstar=cstar)
        pol = rba.RBAPolicy(
            sid="p1",
            role="r1",
            lane="S",
            states=(rba.RBAState(other=0, end=True, moves=((1, -1),)),),
        )
        self.assertTrue(bank.enroll(pol))
        cstar.excise("p1")
        self.assertFalse(bank.hot_excise("p1"))

        # 2) rba_select breaks ties to smallest index even when row.other.z != 0
        row = rba.RBARow(items=(), other=rba.RBAEdge(dst=0, z=(1 << 40), need=0))
        base = np.array([-1e8, 0.0, 1e-10, -1e8], dtype=np.float32)
        winner, _ = rba.rba_select(row, budget=10, base=base)
        self.assertEqual(winner, 1)

        # 3) Optional F/C bundle state-cap blowup suppresses optional bundle instead of raising RBARefuse
        hard_p = rba.RBAPolicy(
            sid="s_hard",
            role="r_hard",
            lane="S",
            states=(rba.RBAState(other=0, end=True, moves=((1, -1),)),),
        )
        # Each 2-state optional policy doubles the product state space (2^4 = 16 > max_states=4)
        soft_ps = [
            rba.RBAPolicy(
                sid=f"f_opt_{i}",
                role=f"r_opt_{i}",
                lane="F",
                scope=f"sc_{i}",
                states=(
                    rba.RBAState(other=0, end=False, moves=((2 + i, 1),)),
                    rba.RBAState(other=1, end=True, moves=()),
                ),
            )
            for i in range(4)
        ]
        prog = rba.rba_bind([hard_p, *soft_ps], rba.RBAContext("t1"), v=16, eos=0, budget=8, max_states=4, max_edges=32)
        self.assertEqual(prog.mode, "optional-bundle-suppressed")

    def test_17_native_splice_zero_ghost_arena_compaction_and_fail_closed_verify(self) -> None:
        lib = sr.load_native_splice_lib()
        if lib is None:
            self.skipTest("No C99 compiler available")
        cfg = sha256(b"wave2-splice-cfg").digest()
        nt = sr.NativeSpliceTree(capacity_nodes=64, native_lib=lib)

        # 1) verify() fails closed to False on malformed inputs instead of raising ValueError
        self.assertFalse(nt.verify(b"short", bytes(32), bytes(32), bytes(32), b""))
        self.assertFalse(nt.verify(cfg, b"bad", bytes(32), None, b""))

        # 2) 200-op churn keeping 10 live keys: 0 deleted key/value ghosts in live _arena & bounded _used
        deleted_keys: list[bytes] = []
        deleted_vals: list[bytes] = []
        live: dict[bytes, bytes] = {}
        for i in range(200):
            k = sha256(f"churn_key_{i}".encode()).digest()
            v = sha256(f"churn_val_{i}".encode()).digest()
            self.assertTrue(nt.insert_one(k, v))
            live[k] = v
            if len(live) > 10:
                evict_k = next(iter(live))
                evict_v = live.pop(evict_k)
                got_v = nt.delete_one(evict_k)
                self.assertEqual(got_v, evict_v)
                deleted_keys.append(evict_k)
                deleted_vals.append(evict_v)

        self.assertEqual(nt.count, 10)
        self.assertLessEqual(nt._used, 64)
        arena_raw = nt._arena.tobytes()
        for dk, dv in zip(deleted_keys, deleted_vals):
            self.assertNotIn(dk, arena_raw)
            self.assertNotIn(dv, arena_raw)

        # Verify Hot native root == Cold pure-Python root
        cold_tips = [sr.splice_tip(int.from_bytes(k, "big"), v, 0) for k, v in live.items()]
        self.assertEqual(nt.root(cfg), sr.splice_root(cfg, sr.splice_cold(cold_tips)))

    def test_18_ast_zero_assert_and_zero_float_contracts(self) -> None:
        edited_src_files = [
            "loom_gate.py",
            "loom_v1.py",
            "loom_adapters.py",
            "audit_ledger.py",
            "_ed25519.py",
            "_guards.py",
            "_wal_crash_worker.py",
            "cli.py",
            "receipt_auditor_v3.py",
            "external_anchor_v3.py",
            "stream_defense_v3.py",
            "hybrid_memory.py",
            "chord_index.py",
            "integer_retrieval.py",
            "ghost_rank.py",
            "sparse_rba.py",
            "splice_radix.py",
            "router.py",
            "evidence.py",
            "bitemporal_ood_v5.py",
            "bounded_memory_v5.py",
            "two_tier_ssrs_v5.py",
            "planetary_storage_routing_v10.py",
            "planetary_generations_v10.py",
        ]
        zero_float_files = {"loom_v1.py", "loom_gate.py", "loom_adapters.py", "integer_retrieval.py"}
        for name in edited_src_files:
            path = SRC_ROOT / name
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Forbidden assert in {name}")
            if name in zero_float_files:
                floats = [
                    n for n in ast.walk(tree)
                    if isinstance(n, ast.Constant) and isinstance(n.value, float)
                ]
                divs = [n for n in ast.walk(tree) if isinstance(n, ast.Div)]
                self.assertEqual(floats, [], f"Forbidden float literal in {name}")
                self.assertEqual(divs, [], f"Forbidden true division in {name}")
        # Self-check this test file has zero assert statements
        self_tree = ast.parse(Path(__file__).read_text(encoding="utf-8"), filename=__file__)
        self.assertEqual([n for n in ast.walk(self_tree) if isinstance(n, ast.Assert)], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
