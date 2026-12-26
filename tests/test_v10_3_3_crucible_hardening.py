# SPDX-License-Identifier: Apache-2.0
"""Crucible #49 regression suite for jubilee_v2_engine v10.3.3 hardening:
CAP-08, CAP-10, CAP-11, CAP-12, CAP-22, CAP-23, CAP-26.
"""
from __future__ import annotations

import ctypes
import hashlib
import tempfile
import threading
import time
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

import jubilee_ai
from jubilee_ai import (
    BitemporalSupersessionStore,
    JubileeLoom,
    LoomGuardedMemory,
    TwoStageKeyHashArgusRouter,
    TwoWorldHybridMemory,
    build_min_degree_junction_tree,
    canonical_content_hash,
    cayley_orthogonal_step,
    keyhash64,
    moving_target_bellman_bound,
)
from jubilee_ai.audit_ledger import AtomicWALStore, CStarTwoPhaseSemilattice
from jubilee_ai.loom_gate import BLOCK, POINT, canonical
from jubilee_ai.splice_radix import NativeSpliceTree, splice_key_bytes, splice_tree_config


class TestV1033CrucibleHardening(unittest.TestCase):
    def test_cap08_bitemporal_fence_no_abba_deadlock(self) -> None:
        store = BitemporalSupersessionStore()
        store.supersede("k", 1, 1, 1, b"v1")
        stop = threading.Event()
        errors: list[Exception] = []

        def writer() -> None:
            try:
                for i in range(2, 400):
                    store.supersede("k", i, i, i, f"v{i}".encode())
            except Exception as exc:
                errors.append(exc)
            finally:
                stop.set()

        def publisher() -> None:
            try:
                while not stop.is_set():
                    pin = store.fence.begin_fenced_pin("snap")
                    store.fence.publish_if_current(pin, lambda _s: store.serve("k"))
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=writer)
        t2 = threading.Thread(target=publisher)
        t1.start(); t2.start()
        t1.join(timeout=5.0); t2.join(timeout=5.0)
        self.assertFalse(t1.is_alive(), "AB-BA deadlock in writer")
        self.assertFalse(t2.is_alive(), "AB-BA deadlock in publisher")
        self.assertEqual(errors, [])

    def test_cap08_native_splice_concurrent_prove_zero_corruption(self) -> None:
        tree = NativeSpliceTree()
        cfg = splice_tree_config(hashlib.sha256(b"cfg").digest(), b"L")
        keys = [splice_key_bytes(i + 1) for i in range(64)]
        vals = [hashlib.sha256(f"v{i}".encode()).digest() for i in range(64)]
        for k, v in zip(keys, vals):
            self.assertTrue(tree.insert_one(k, v))
        root = tree.root(cfg)
        bad = 0
        lock = threading.Lock()

        def worker(tid: int) -> None:
            nonlocal bad
            local_bad = 0
            for j in range(100):
                idx = (tid * 13 + j) % 64
                proof = tree.prove(keys[idx])
                if not tree.verify(cfg, root, keys[idx], vals[idx], proof):
                    local_bad += 1
            with lock:
                bad += local_bad

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        self.assertEqual(bad, 0)

    def test_cap10_loom_wal_taint_int_interval_recovery_and_auth(self) -> None:
        seed = bytes(range(1, 33))
        loom = JubileeLoom()
        with tempfile.TemporaryDirectory() as tmp:
            wal_dir = Path(tmp) / "wal_int_taint"
            g = LoomGuardedMemory(TwoWorldHybridMemory(2), loom=loom, signing_key=seed, wal_dir=wal_dir)
            r1 = g.admit_claim("c1", "src-a", "k1", "v1", dict(kind="sheaf", tables=[[1, 0, 0, 1]] * 3))
            self.assertEqual(r1.status, POINT)
            # Trigger excluded_point TAINT whose IntervalBound(1, 1) holds scalar int endpoints!
            r_blk = g.admit_claim(
                "c_bad", "src-a", "k2", "bad",
                dict(kind="sheaf", tables=[[1, 0, 0, 1]] * 3, expected=Fraction(0, 1)),
            )
            self.assertEqual(r_blk.status, BLOCK)
            g2 = LoomGuardedMemory.recover(wal_dir, seed, loom=loom, dense_dim=2)
            self.assertIn("src-a", g2.tainted_sources)
            self.assertEqual(g2.memory_root, g.memory_root)
            self.assertTrue(g2._taint["src-a"].verify(g2.public_key))

            # Forge unsigned ADMIT frame without signing_key -> MUST fail closed on recover!
            wal_path = wal_dir / "events.wal"
            orig_bytes = wal_path.read_bytes()
            forged = AtomicWALStore.encode_delta_frame(
                g2._wal_seq + 1,
                g2._wal_seq + 1,
                canonical(dict(
                    op="ADMIT", wal_seq=g2._wal_seq + 1, claim_id="forged", source_id="rogue",
                    event=99, key_text="k", answer="a", memory_root="0" * 64, wal_sig="00" * 64,
                )),
            )
            wal_path.write_bytes(orig_bytes + forged)
            with self.assertRaises(RuntimeError):
                LoomGuardedMemory.recover(wal_dir, seed, loom=loom, dense_dim=2)

            # Corrupt frame 1 must NOT unlink events.wal
            corrupt_dir = Path(tmp) / "wal_corrupt"
            corrupt_dir.mkdir()
            c_wal = corrupt_dir / "events.wal"
            c_wal.write_bytes(b"GARBAGE_CORRUPT_HEADER_BYTES")
            with self.assertRaises(RuntimeError):
                LoomGuardedMemory.recover(corrupt_dir, seed, loom=loom, dense_dim=2)
            self.assertTrue(c_wal.exists())

    def test_cap11_synchronized_frame_atomic_concurrent_admission(self) -> None:
        loom = JubileeLoom()
        edges = [(0, 1, 0), (1, 2, 0), (2, 0, 0)]
        bags = [(-1, [0, 1], [1, 0, 0, 1]), (0, [1, 2], [1, 0, 0, 1])]
        g = LoomGuardedMemory(loom=loom, signing_key=bytes(range(32)))
        frame = g.prepare_synchronized(3, edges, bags)
        inversions = 0
        lock = threading.Lock()

        def bad_writer() -> None:
            nonlocal inversions
            for i in range(40):
                rec = g.admit_synchronized(
                    f"bad-{i}", f"bad-src-{i}", "k", "v", frame, edge_sign_updates=[(2, 1)]
                )
                if rec.status != BLOCK:
                    with lock:
                        inversions += 1

        def good_writer() -> None:
            nonlocal inversions
            for i in range(40):
                rec = g.admit_synchronized(
                    f"good-{i}", f"good-src-{i}", "k", "v", frame, edge_sign_updates=[(2, 0)]
                )
                if rec.status != POINT:
                    with lock:
                        inversions += 1

        t1 = threading.Thread(target=bad_writer)
        t2 = threading.Thread(target=good_writer)
        t1.start(); t2.start()
        t1.join(timeout=10.0); t2.join(timeout=10.0)
        self.assertEqual(inversions, 0)

    def test_cap12_unicode_neq_preserved_and_homoglyphs_blocked(self) -> None:
        # Negation symbols MUST remain strictly distinct!
        self.assertNotEqual(keyhash64("x≠0"), keyhash64("x=0"))
        self.assertNotEqual(keyhash64("a∉B"), keyhash64("a∈B"))
        self.assertNotEqual(canonical_content_hash("x≠0"), canonical_content_hash("x=0"))
        # Math bold / ligatures / Armenian / Cherokee collapse cleanly
        self.assertEqual(canonical_content_hash("𝐬𝐞𝐜𝐫𝐞𝐭"), canonical_content_hash("secret"))
        self.assertEqual(canonical_content_hash("ﬁle"), canonical_content_hash("file"))
        self.assertEqual(canonical_content_hash("c\u0585de"), canonical_content_hash("code"))
        # Superscripts / subscripts still distinct
        self.assertNotEqual(keyhash64("10²"), keyhash64("102"))
        self.assertNotEqual(keyhash64("H₂O"), keyhash64("H2O"))

        # TwoStage dual enrollment, external cstar excise, and excised key quarantine
        cs = CStarTwoPhaseSemilattice()
        r = TwoStageKeyHashArgusRouter(4, cstar=cs)
        v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.assertTrue(r.enroll_skill("plays", v, query_keys=["q1"]))
        self.assertFalse(r.enroll_skill("pl\u0430ys", v))
        self.assertFalse(r.enroll_skill("PLAYS", v))
        cs.excise("ghost_ext")
        self.assertFalse(r.enroll_skill("gh\u043est_ext", v))
        self.assertTrue(r.hot_excise("plays"))
        self.assertFalse(r.enroll_skill("other", v, query_keys=["q1"]))

    def test_cap22_splice_cyclic_arena_and_d03_oob_guard(self) -> None:
        # Cyclic arena in NativeSpliceTree must return -3 cleanly without crashing!
        tree = NativeSpliceTree(capacity_nodes=16)
        raw = tree._arena.view(np.uint8)
        raw[:] = 0  # node 0: bit=0, left=0, right=0 (cyclic!)
        tree._used = 1
        tree._root = 0
        with self.assertRaisesRegex(RuntimeError, "rc=-3"):
            tree.prove(splice_key_bytes(1))

    def test_cap23_bellman_no_underflow_cayley_det_and_grid_treewidth(self) -> None:
        # Bellman bound must never underflow positive values to 0.0
        b1 = moving_target_bellman_bound(1.0, 1e-12, 1.0 - 1e-12, 0.0, 0.0, 2**60)
        self.assertGreater(b1, 0.0)
        b2 = moving_target_bellman_bound(0.0, 1e-8, 0.99999999, 1e-6, 1e-12, 10)
        self.assertGreater(b2, 0.0)
        # Cayley reflection check: valid skew must succeed with det=+1
        W = np.eye(3)
        A = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        out = cayley_orthogonal_step(W, A, eta=0.1)
        self.assertAlmostEqual(float(np.linalg.det(out)), 1.0, places=9)
        # 4x8 grid treewidth check must terminate well under 1.0 s!
        edges = []
        for r in range(4):
            for c in range(8):
                u = r * 8 + c
                if c + 1 < 8:
                    edges.append((u, u + 1))
                if r + 1 < 4:
                    edges.append((u, u + 8))
        t0 = time.perf_counter()
        jt = build_min_degree_junction_tree(32, edges, max_bag_width=4)
        self.assertLess(time.perf_counter() - t0, 1.0)
        self.assertEqual(jt.status, "OK")
        self.assertLessEqual(jt.treewidth, 4)

    def test_cap26_version_unified_10_3_3(self) -> None:
        self.assertEqual(jubilee_ai.__version__, "10.3.3")


if __name__ == "__main__":
    unittest.main()
