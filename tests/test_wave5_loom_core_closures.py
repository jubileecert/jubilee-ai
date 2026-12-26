"""OP77-V11 Wave V Surgical Closures — Lane 1 (Public Loom, Core Runtime, WAL, HF/TTT/Memory).

Zero bare `assert` statements (`python -O -B` safe). Covers every Lane 1 Wave V finding:
  - W5-01-S01-F01..F03 (`planetary_generations_v10.py`)
  - W5-01-S03-F01..F03 (`csrc/jubilee_splice.c`, `csrc/jubilee_chord.c` + Clang 23 UBSan)
  - W5-01-S05-F01..F05 (`loom_gate.py`)
  - W5-01-S06-F01..F06 (`chord_index.py`, `portico_cell.py`, `integer_retrieval.py`)
  - W5-02-S01-F01..F05 (`sgmv_exact_z_triton.py`, `planetary_storage_routing_v10.py`, `silicon.py`)
  - W5-02-S02-F01..F10 (`planetary_generations_v10.py`, `reversible_dp_v6.py`, `planetary_privacy_v10.py`, `omega_optimality_v8.py`)
  - W5-02-S05-F01..F07 + W5-04-S02-F05 (`audit_ledger.py`, `receipt_auditor_v3.py`, `silicon.py`)
  - W5-02-S06-F01..F09 (`hf_wrapper.py`, `continual_ttt.py`, `hybrid_memory.py`, `data_plane.py`, `router.py`, `router_v4.py`)
"""
from __future__ import annotations

import collections
import collections.abc
import ctypes as ct
import enum
import hashlib
import json
import math
import os
import pickle
import shutil
import subprocess
import tempfile
import threading
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any, List
from unittest.mock import patch

import numpy as np

from jubilee_ai import chord_index, continual_ttt, data_plane, hf_wrapper, hybrid_memory, integer_retrieval
from jubilee_ai import loom_gate, omega_optimality_v8, planetary_generations_v10, planetary_privacy_v10
from jubilee_ai import planetary_storage_routing_v10, portico_cell, receipt_auditor_v3, reversible_dp_v6
from jubilee_ai import router, router_v4, sgmv_exact_z_triton, silicon, splice_radix
from jubilee_ai._ed25519 import ed25519_public_key, ed25519_sign
from jubilee_ai.audit_ledger import AtomicWALStore, CStarTwoPhaseSemilattice, RootCredential, TwoWorldLedger
from jubilee_ai.bitemporal_ood_v5 import BitemporalSupersessionStore
from jubilee_ai.external_anchor_v3 import ExternalMonotonicAnchor
from jubilee_ai.loom_adapters import SynchronizedFrame
from jubilee_ai.loom_v1 import JubileeLoom


class _TestIntEnum(enum.IntEnum):
    ZERO = 0
    ONE = 1
    TWO = 2


class _DuckSeq(collections.abc.Sequence):
    def __init__(self, items: List[Any]) -> None:
        self._items = list(items)

    def __getitem__(self, idx: int) -> Any:
        return self._items[idx]

    def __len__(self) -> int:
        return len(self._items)


class _PicklableDelta:
    def __call__(self, _q: Any) -> np.ndarray:
        return np.ones(8, dtype=np.int64) * 4096


class _PicklableGate:
    def __call__(self, _q: Any) -> bool:
        return True


def _find_clang() -> str | None:
    exe = "clang.exe" if os.name == "nt" else "clang"
    cand = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.37.1" / "bin" / exe
    if cand.is_file():
        return str(cand)
    return shutil.which("clang")


class TestW501S01LoomCausalCover(unittest.TestCase):
    def test_w5_01_s01_f01_exact_set_cover_twin_reduction_and_require_exact(self) -> None:
        masks = [list(range(0, 17)), list(range(0, 10)) + [17], list(range(10, 17)) + [18]]
        C, _w, h, collapsed = planetary_generations_v10.FractionalCoverGenerationalFirewall.solve_reachability_packing(
            19, masks, require_exact=True
        )
        self.assertEqual(h, 2)
        self.assertEqual(C, 2.0)
        self.assertFalse(collapsed)
        fw = planetary_generations_v10.FractionalCoverGenerationalFirewall(
            num_teachers=19, effective_dim_p=1, trust_radius_R=1.0, target_mu=2.0, target_eta=0.5
        )
        cert, _ = fw.certify_cut(masks)
        self.assertTrue(cert.integral_cover_exact)
        self.assertTrue(cert.packing_certified_exact)
        self.assertEqual(cert.integral_cover_h, 2)

        # Genuinely uncertified >18 distinct twin-free signatures (C_19 cycle): require_exact=True fails closed
        cyc19 = [(i, (i + 1) % 19) for i in range(19)]
        with self.assertRaises(ValueError):
            planetary_generations_v10.FractionalCoverGenerationalFirewall.solve_reachability_packing(
                19, cyc19, require_exact=True
            )

    def test_w5_01_s01_f02_subset_row_pruning_exact_lp_and_feasibility(self) -> None:
        masks = []
        for bm in range(1, 1 << 9):
            masks.append([i for i in range(9) if (bm >> i) & 1])
        masks.append([0, 9])
        masks.append([1, 9])
        self.assertEqual(len(masks), 513)
        C, _w, h, collapsed = planetary_generations_v10.FractionalCoverGenerationalFirewall.solve_reachability_packing(
            10, masks, require_exact=True
        )
        self.assertEqual(C, 2.0)
        self.assertEqual(h, 2)
        self.assertFalse(collapsed)
        self.assertTrue(
            planetary_generations_v10.FractionalCoverGenerationalFirewall.affine_is_feasible(1, C, 2.0, 0.5)
        )
        fw = planetary_generations_v10.FractionalCoverGenerationalFirewall(
            num_teachers=10, effective_dim_p=1, trust_radius_R=1.0, target_mu=2.0, target_eta=0.5
        )
        cert, _ = fw.certify_cut(masks)
        self.assertTrue(cert.packing_certified_exact)
        self.assertTrue(cert.integral_cover_exact)

    def test_w5_01_s01_f03_compilation_rms_exact_no_underflow(self) -> None:
        rep = planetary_generations_v10.CompilationFeasibilityCertifier.evaluate_clocked_stripe(
            skill_dim_n=1,
            cohort_size_N=1 << 540,
            mu=1.0,
            alignment_rho=1.0,
            kappa=1.0,
            target_eta_rms=math.ldexp(1.0, -541),
        )
        self.assertEqual(rep.minimax_relative_rms, math.ldexp(1.0, -540))
        self.assertFalse(rep.feasible_at_target_eta)


class TestW501S03CsrcClang23Ubsan(unittest.TestCase):
    def test_w5_01_s03_f01_f02_f03_c99_ubsan_and_abi_defenses(self) -> None:
        clang = _find_clang()
        if clang is None:
            self.skipTest("clang compiler unavailable")
        csrc = Path(splice_radix.__file__).resolve().parent / "csrc"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            splice_dll = td_p / "jubilee_splice_ubsan.dll"
            chord_dll = td_p / "jubilee_chord_ubsan.dll"
            for src_name, dst_dll in (("jubilee_splice.c", splice_dll), ("jubilee_chord.c", chord_dll)):
                proc = subprocess.run(
                    [
                        clang,
                        "-std=c99",
                        "-O2",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-Wpedantic",
                        "-fsanitize=undefined",
                        "-fsanitize-trap=undefined",
                        "-shared",
                        str(csrc / src_name),
                        "-o",
                        str(dst_dll),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"{src_name} compile failed: {proc.stderr}")

            slib = ct.CDLL(str(splice_dll))
            clib = ct.CDLL(str(chord_dll))
            try:
                vp, u32, u8, i64, u64 = ct.c_void_p, ct.c_uint32, ct.c_uint8, ct.c_int64, ct.c_uint64
                slib.splice_c_node_bytes.argtypes = []
                slib.splice_c_node_bytes.restype = u32
                slib.splice_c_build_cold.argtypes = [vp, vp, u32, vp, u32, vp, vp, vp]
                slib.splice_c_build_cold.restype = ct.c_int
                slib.splice_c_count.argtypes = [vp, u32]
                slib.splice_c_count.restype = u64
                slib.splice_c_root.argtypes = [vp, u32, vp, vp]
                slib.splice_c_root.restype = ct.c_int
                slib.splice_c_prove.argtypes = [vp, u32, vp, vp, u32, vp]
                slib.splice_c_prove.restype = ct.c_int
                slib.splice_c_compact.argtypes = [vp, u32, vp, u32, vp, vp]
                slib.splice_c_compact.restype = ct.c_int

                # F01: splice_c_compact rejects src_arena == dst_arena without corrupting tree
                nb = int(slib.splice_c_node_bytes())
                arena = np.zeros(32 * nb, dtype=np.uint8)
                keys = np.frombuffer(
                    b"".join(hashlib.sha256(f"k{i}".encode()).digest() for i in range(8)), dtype=np.uint8
                )
                vals = np.frombuffer(
                    b"".join(hashlib.sha256(f"v{i}".encode()).digest() for i in range(8)), dtype=np.uint8
                )
                scratch = np.zeros(8, dtype=np.uint32)
                used = u32(0)
                root = u32(0xFFFFFFFF)
                rc_b = slib.splice_c_build_cold(
                    keys.ctypes.data, vals.ctypes.data, 8, arena.ctypes.data, 32,
                    scratch.ctypes.data, ct.byref(used), ct.byref(root),
                )
                self.assertEqual(rc_b, 0)
                cfg = hashlib.sha256(b"cfg_f01").digest()
                r_pre = np.zeros(32, dtype=np.uint8)
                self.assertEqual(slib.splice_c_root(arena.ctypes.data, root.value, cfg, r_pre.ctypes.data), 0)
                out_used = u32(999)
                out_root = u32(999)
                rc_alias = slib.splice_c_compact(
                    arena.ctypes.data, root.value, arena.ctypes.data, 32, ct.byref(out_used), ct.byref(out_root)
                )
                self.assertEqual(rc_alias, -1)
                self.assertEqual(int(slib.splice_c_count(arena.ctypes.data, root.value)), 8)
                r_post = np.zeros(32, dtype=np.uint8)
                self.assertEqual(slib.splice_c_root(arena.ctypes.data, root.value, cfg, r_post.ctypes.data), 0)
                self.assertEqual(r_pre.tobytes(), r_post.tobytes())

                # F03: splice_c_root and splice_c_prove reject NULL arena with non-empty root handle
                proof_buf = np.zeros(64, dtype=np.uint8)
                plen = u32(99)
                self.assertEqual(slib.splice_c_root(0, 42, cfg, r_post.ctypes.data), -1)
                self.assertEqual(slib.splice_c_prove(0, 42, cfg, proof_buf.ctypes.data, 64, ct.byref(plen)), -1)
                self.assertEqual(slib.splice_c_root(0, 0xFFFFFFFF, cfg, r_post.ctypes.data), 0)
                self.assertEqual(slib.splice_c_prove(0, 0xFFFFFFFF, cfg, proof_buf.ctypes.data, 64, ct.byref(plen)), 0)

                # F02: zero output buffer clobbering across all 7 CHORD C99 APIs on error
                clib.chord_pack.argtypes = [vp, u32, vp, vp, vp]
                clib.chord_pack.restype = ct.c_int
                clib.chord_scan.argtypes = [vp, vp, vp, vp, u32, u32, i64, vp, vp]
                clib.chord_scan.restype = ct.c_int
                clib.chord_pack_hi8_adaptive.argtypes = [vp, u32, u32, vp, vp, vp, vp]
                clib.chord_pack_hi8_adaptive.restype = ct.c_int
                clib.chord_pack_hi4_adaptive.argtypes = [vp, u32, u32, vp, vp, vp, vp]
                clib.chord_pack_hi4_adaptive.restype = ct.c_int
                clib.chord_scan_hi8_adaptive.argtypes = [vp, vp, vp, vp, vp, vp, u32, u32, u32, i64, vp, vp, vp]
                clib.chord_scan_hi8_adaptive.restype = ct.c_int
                clib.chord_scan_hi4_hi8_cascade.argtypes = [
                    vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, u32, u32, u32, i64, vp, vp, vp, vp
                ]
                clib.chord_scan_hi4_hi8_cascade.restype = ct.c_int
                clib.chord_ghost_calibrate_exact_c99.argtypes = [
                    vp, vp, vp, vp, vp, vp, vp, vp, vp, u32, u32, vp, vp
                ]
                clib.chord_ghost_calibrate_exact_c99.restype = ct.c_int

                # 1) chord_pack
                bad_x = np.array([1000, -32768], dtype=np.int16)
                hi_s = np.array([42, 42], dtype=np.int8)
                lo_s = np.array([42, 42], dtype=np.uint8)
                e2_s = np.array([42], dtype=np.uint32)
                self.assertEqual(clib.chord_pack(bad_x.ctypes.data, 2, hi_s.ctypes.data, lo_s.ctypes.data, e2_s.ctypes.data), -2)
                self.assertEqual(hi_s.tolist(), [42, 42])
                self.assertEqual(lo_s.tolist(), [42, 42])
                self.assertEqual(e2_s.tolist(), [42])

                # 2) chord_scan
                hi_cs = np.zeros((2, 2), dtype=np.int8)
                lo_cs = np.full((2, 2), 128, dtype=np.uint8)
                e2_cs = np.array([0, 16384 * 2 + 1], dtype=np.uint32)
                q_cs = np.array([1, 1], dtype=np.int16)
                kp_cs = np.array([77, 77], dtype=np.uint8)
                sc_cs = np.array([-777, -777], dtype=np.int64)
                self.assertEqual(
                    clib.chord_scan(
                        hi_cs.ctypes.data, lo_cs.ctypes.data, e2_cs.ctypes.data,
                        q_cs.ctypes.data, 2, 2, 0, kp_cs.ctypes.data, sc_cs.ctypes.data,
                    ),
                    -4,
                )
                self.assertEqual(kp_cs.tolist(), [77, 77])
                self.assertEqual(sc_cs.tolist(), [-777, -777])

                # 3) chord_pack_hi8_adaptive & 4) chord_pack_hi4_adaptive
                x2 = np.array([[100, 200], [100, -32768]], dtype=np.int16)
                h8 = np.full((2, 2), 77, dtype=np.int8)
                sh8 = np.full(2, 77, dtype=np.uint8)
                sqh = np.full(2, 77, dtype=np.uint32)
                sqe = np.full(2, 77, dtype=np.uint32)
                self.assertEqual(
                    clib.chord_pack_hi8_adaptive(
                        x2.ctypes.data, 2, 2, h8.ctypes.data, sh8.ctypes.data, sqh.ctypes.data, sqe.ctypes.data
                    ),
                    -2,
                )
                self.assertEqual(sh8.tolist(), [77, 77])
                self.assertEqual(sqh.tolist(), [77, 77])

                h4 = np.full((2, 1), 77, dtype=np.uint8)
                sh4 = np.full(2, 77, dtype=np.uint8)
                self.assertEqual(
                    clib.chord_pack_hi4_adaptive(
                        x2.ctypes.data, 2, 2, h4.ctypes.data, sh4.ctypes.data, sqh.ctypes.data, sqe.ctypes.data
                    ),
                    -2,
                )
                self.assertEqual(sh4.tolist(), [77, 77])

                # 5) chord_scan_hi8_adaptive & 6) chord_scan_hi4_hi8_cascade
                xg = np.array([[10, 20], [30, 40]], dtype=np.int16)
                sh_bad8 = np.array([5, 99], dtype=np.uint8)
                sh_ok4 = np.array([9, 9], dtype=np.uint8)
                sh_bad4 = np.array([9, 2], dtype=np.uint8)
                sqz = np.zeros(2, dtype=np.uint32)
                ref_c = u32(123)
                s1_c = u32(124)
                s2_c = u32(125)
                self.assertEqual(
                    clib.chord_scan_hi8_adaptive(
                        hi_cs.ctypes.data, sh_bad8.ctypes.data, sqz.ctypes.data, sqz.ctypes.data,
                        xg.ctypes.data, q_cs.ctypes.data, 2, 2, 1, 0,
                        kp_cs.ctypes.data, sc_cs.ctypes.data, ct.byref(ref_c),
                    ),
                    -4,
                )
                self.assertEqual(kp_cs.tolist(), [77, 77])
                self.assertEqual(ref_c.value, 123)

                for s4_a, s8_a in ((sh_bad4, np.array([5, 5], dtype=np.uint8)), (sh_ok4, sh_bad8)):
                    self.assertEqual(
                        clib.chord_scan_hi4_hi8_cascade(
                            h4.ctypes.data, s4_a.ctypes.data, sqz.ctypes.data, sqz.ctypes.data,
                            hi_cs.ctypes.data, s8_a.ctypes.data, sqz.ctypes.data, sqz.ctypes.data,
                            xg.ctypes.data, q_cs.ctypes.data, 2, 2, 1, 0,
                            kp_cs.ctypes.data, sc_cs.ctypes.data, ct.byref(s1_c), ct.byref(s2_c),
                        ),
                        -4,
                    )
                    self.assertEqual(kp_cs.tolist(), [77, 77])
                    self.assertEqual(s1_c.value, 124)
                    self.assertEqual(s2_c.value, 125)

                # 7) chord_ghost_calibrate_exact_c99
                bg = np.zeros(2, dtype=np.int64)
                out_g = np.array([-888, -888], dtype=np.int64)
                tot_r = u64(555)
                self.assertEqual(
                    clib.chord_ghost_calibrate_exact_c99(
                        hi_cs.ctypes.data, sh_bad8.ctypes.data, sqz.ctypes.data, sqz.ctypes.data,
                        xg.ctypes.data, xg.ctypes.data, bg.ctypes.data, xg.ctypes.data, xg.ctypes.data,
                        2, 2, out_g.ctypes.data, ct.byref(tot_r),
                    ),
                    -4,
                )
                self.assertEqual(out_g.tolist(), [-888, -888])
                self.assertEqual(tot_r.value, 555)
            finally:
                if os.name == "nt":
                    import _ctypes
                    for lib_obj in (slib, clib):
                        try:
                            _ctypes.FreeLibrary(lib_obj._handle)
                        except OSError:
                            pass


class TestW501S05LoomGuardedMemory(unittest.TestCase):
    def setUp(self) -> None:
        self.loom = JubileeLoom()
        self.seed = hashlib.sha256(b"w5-loom-seed").digest()
        self.good_ev = {"kind": "junction", "n_vars": 3, "bags": [(-1, [0, 1], [1, 1, 1, 1]), (0, [1, 2], [1, 1, 1, 1])]}
        self.bad_ev = {"kind": "sheaf", "tables": [(0, 1, 1, 0)] * 3}

    def test_w5_01_s05_f01_wal_init_rejects_pre_tombstoned_and_gdpr_erased_stores(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = hybrid_memory.TwoWorldHybridMemory(dim_e=4)
            mem.enroll_fact("ghost_tomb", "k", answer="v")
            mem.hot_excise("ghost_tomb")
            with self.assertRaises(ValueError):
                loom_gate.LoomGuardedMemory(
                    memory=mem, loom=self.loom, signing_key=self.seed, wal_dir=Path(td) / "w1"
                )
            store = BitemporalSupersessionStore()
            store.supersede("erased_key", 1, 1, 1, b"secret")
            store.excise_key_range("erased_key", 10, gdpr_erasure=True)
            with self.assertRaises(ValueError):
                loom_gate.LoomGuardedMemory(
                    store=store, loom=self.loom, signing_key=self.seed, wal_dir=Path(td) / "w2"
                )

    def test_w5_01_s05_f02_admit_synchronized_restores_frame_on_block(self) -> None:
        g = loom_gate.LoomGuardedMemory(loom=self.loom, signing_key=self.seed)
        frame = g.prepare_synchronized(
            3,
            [(0, 1, 0), (1, 2, 0), (2, 0, 0)],
            [(-1, [0, 1], [1, 1, 1, 1]), (0, [1, 2], [1, 1, 1, 1])],
        )
        _, pre_digest = frame.apply_and_sweep_with_digest()
        r_blk = g.admit_synchronized(
            "c_bad", "s1", "k1", "v1", frame, edge_sign_updates=[(0, 1)]
        )
        self.assertEqual(r_blk.status, loom_gate.BLOCK)
        _, post_digest = frame.apply_and_sweep_with_digest()
        self.assertEqual(pre_digest, post_digest)
        r_ok = g.admit_synchronized("c_ok", "s2", "k2", "v2", frame)
        self.assertEqual(r_ok.status, loom_gate.POINT)

    def test_w5_01_s05_f03_canonical_claim_id_collision_blocked(self) -> None:
        g = loom_gate.LoomGuardedMemory(loom=self.loom, signing_key=self.seed)
        r0 = g.admit_claim("c0", "s0", "k0", "v0", self.good_ev)
        self.assertEqual(r0.status, loom_gate.POINT)
        for alias in ("C0", "\u04410", "c0 "):
            with self.assertRaises(ValueError):
                g.admit_claim(alias, "s1", "kb", "vb", self.bad_ev)
            with self.assertRaises(ValueError):
                g.admit_claim(alias, "s1", "kg", "vg", self.good_ev)
        self.assertFalse(g._active_claim_ids_canon & g._blocked_claim_ids_canon)

    def test_w5_01_s05_f04_non_wal_rollback_preserves_tombstones_and_undoes_memory(self) -> None:
        # Part (a): failed non-WAL excision rollback preserves prior tombstones
        g = loom_gate.LoomGuardedMemory(loom=self.loom, signing_key=self.seed)
        g.admit_claim("gdpr_old", "src_old", "k_old", "v_old", self.good_ev)
        g.excise_authorized_source("src_old")
        g.admit_claim("keep_me", "src_keep", "k_keep", "v_keep", self.good_ev)
        with patch.object(g, "_sign", side_effect=RuntimeError("SIMULATED_SIGN_FAIL")):
            with self.assertRaises(RuntimeError):
                g.excise_authorized_source("src_keep")
        self.assertIn("gdpr_old", g.memory.cstar.tombstoned_skills)
        with self.assertRaises(ValueError):
            g.admit_claim("gdpr_old", "src_other", "k_new", "v_new", self.good_ev)

        # Part (b): failed non-WAL admission after memory.enroll_fact rolls back memory cleanly
        g2 = loom_gate.LoomGuardedMemory(loom=self.loom, signing_key=self.seed)
        with patch.object(g2, "_sign", side_effect=RuntimeError("SIMULATED_ADMIT_SIGN_FAIL")):
            with self.assertRaises(RuntimeError):
                g2.admit_claim("c_fail", "src_f", "kf", "vf", self.good_ev)
        self.assertNotIn("c_fail", g2.memory.active_ids)
        self.assertEqual(g2.memory_root, g2._cold())
        r_next = g2.admit_claim("c_after", "src_ok", "ka", "va", self.good_ev)
        self.assertEqual(r_next.status, loom_gate.POINT)

    def test_w5_01_s05_f05_wal_recover_revoked_sources_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "loom_wal"
            g = loom_gate.LoomGuardedMemory(loom=self.loom, signing_key=self.seed, wal_dir=wdir)
            g.admit_claim("b0", "s0", "kb", "vb", self.bad_ev)
            g.excise_authorized_source("S0", revoke_source=True)
            rec = loom_gate.LoomGuardedMemory.recover(wdir, signing_key=self.seed, loom=self.loom)
            self.assertEqual(g.revoked_sources, rec.revoked_sources)


class TestW501S06RetrievalStack(unittest.TestCase):
    def test_w5_01_s06_f01_make_epoch0_public_basis_scale_invariance(self) -> None:
        base = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, -1.0, 2.0, 0.5]], dtype=np.float64)
        b_ref, _ = chord_index.make_epoch0_public_basis(base, n_poles=4, subspace_dim=2, seed=0)
        b_hi, _ = chord_index.make_epoch0_public_basis(base * 1e155, n_poles=4, subspace_dim=2, seed=0)
        b_lo, _ = chord_index.make_epoch0_public_basis(base * 1e-165, n_poles=4, subspace_dim=2, seed=0)
        self.assertLess(float(np.max(np.abs(b_hi - b_ref))), 1e-12)
        self.assertLess(float(np.max(np.abs(b_lo - b_ref))), 1e-12)

    def test_w5_01_s06_f02_make_epoch0_poles_rejects_out_of_int64_seed(self) -> None:
        for bad_seed in (1 << 63, -(1 << 63) - 1, 1 << 80):
            with self.assertRaises(ValueError):
                chord_index.make_epoch0_poles(4, 4, seed=bad_seed)

    def test_w5_01_s06_f03_chord_bound_domain_validation(self) -> None:
        for args in ((0, 1, 10, 10, 2, 1), (0, 1, -4, -9, 0, 0), (10, 1, 1, 1, 11, 11)):
            with self.assertRaises(ValueError):
                chord_index.chord_bound(*args)

    def test_w5_01_s06_f04_chord_hybrid_negative_bm25_floor_consistency(self) -> None:
        mem = chord_index.ChordHybridMemory(4, n_poles=4, pole_seed=0, bm25_ood_threshold=-1.0)
        mem.enroll_fact("d1", "alpha beta")
        mem.enroll_fact("d2", "gamma delta")
        lex_nomatch = mem.inspect_query("zzzzzz", top_k=5, bm25_ood_threshold=-1.0, flat=True)[1]
        self.assertEqual(lex_nomatch, [(0.0, "d1"), (0.0, "d2")])

    def test_w5_01_s06_f05_portico_packed_view_validates_policy_and_owners(self) -> None:
        v_u = (32767, 0)
        pol_neg = portico_cell.Policy(b"\x01" * 16, b"\x02" * 32, 2, radius=-100_000_000)
        ent_ok = portico_cell.Entry(
            portico_cell.Fact(b"\x01" * 16, "hello", "A", v_u, owners=0b1111111), frozenset({"hello"}), b"\x00" * 32
        )
        with self.assertRaises(ValueError):
            portico_cell.PackedView(portico_cell.View(pol_neg, (ent_ok,), b"\x00" * 32))
        ent_bad = portico_cell.Entry(
            portico_cell.Fact(b"\x01" * 16, "hello", "A", v_u, owners=0b10011111), frozenset({"hello"}), b"\x00" * 32
        )
        with self.assertRaises(ValueError):
            portico_cell.PackedView(
                portico_cell.View(portico_cell.Policy(b"\x01" * 16, b"\x02" * 32, 2, radius=0), (ent_bad,), b"\x00" * 32)
            )

    def test_w5_01_s06_f06_integer_hybrid_memory_score_limit_floor(self) -> None:
        vp = np.array([1, 1], dtype=np.int64)
        vn = np.array([-1, -1], dtype=np.int64)
        im = integer_retrieval.IntegerHybridMemory(2, dense_floor_q36=-integer_retrieval.SCORE_LIMIT)
        im.enroll_fact("anti", "hello", embedding=vp)
        _, den_hits, _ = im.rank_views("other", query_embedding=vn, use_margin_ood_gate=False)
        self.assertEqual(len(den_hits), 1)
        self.assertEqual(den_hits[0][0], "anti")
        self.assertEqual(den_hits[0][1], -integer_retrieval.Q - 1)
        im_rej = integer_retrieval.IntegerHybridMemory(2, dense_floor_q36=integer_retrieval.SCORE_LIMIT + 1)
        im_rej.enroll_fact("a", "hello", embedding=vp)
        self.assertEqual(im_rej.rank_views("other", query_embedding=vp, use_margin_ood_gate=False)[1], [])


class TestW502S01ExactRneAndSilicon(unittest.TestCase):
    def test_w5_02_s01_f01_and_f04_sgmv_batch_parity_and_huge_cap(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        a_w = torch.ones((1, 1), dtype=torch.float32)
        b_w = torch.ones((1, 1), dtype=torch.float32)
        getter = lambda _sid: (a_w, b_w, False)
        for qb in (0, 1, 6, 12):
            other = float(1 << (25 - qb))
            solo = sgmv_exact_z_triton.heterogeneous_sgmv_exact_z(
                torch.tensor([[2.0]], dtype=torch.float32),
                [["s0"]],
                getter,
                quantum_bits=qb,
                proximal_l2_cap=1.0,
                use_triton=False,
            )
            paired = sgmv_exact_z_triton.heterogeneous_sgmv_exact_z(
                torch.tensor([[2.0], [other]], dtype=torch.float32),
                [["s0"], ["s0"]],
                getter,
                quantum_bits=qb,
                proximal_l2_cap=1.0,
                use_triton=False,
            )
            rev = sgmv_exact_z_triton.heterogeneous_sgmv_exact_z(
                torch.tensor([[other], [2.0]], dtype=torch.float32),
                [["s0"], ["s0"]],
                getter,
                quantum_bits=qb,
                proximal_l2_cap=1.0,
                use_triton=False,
            )
            self.assertEqual(float(solo[0, 0].item()), 1.0)
            self.assertEqual(float(paired[0, 0].item()), 1.0)
            self.assertEqual(float(rev[1, 0].item()), 1.0)

        # F04: huge finite cap (2^1023, q=1 -> scaled cap 2^1024) is exact no-op without OverflowError
        noop = sgmv_exact_z_triton.heterogeneous_sgmv_exact_z(
            torch.tensor([[1.0]], dtype=torch.float32),
            [["s0"]],
            getter,
            quantum_bits=1,
            proximal_l2_cap=math.ldexp(1.0, 1023),
            use_triton=False,
        )
        self.assertEqual(float(noop[0, 0].item()), 1.0)

    def test_w5_02_s01_f02_vi1_bit_bill_exact_dyadic_savings(self) -> None:
        b1 = planetary_storage_routing_v10.OmittedSiblingBlockAnchorStore.compare_vi1_bit_bill(1 << 54, 1, 2, 1, 1)
        b2 = planetary_storage_routing_v10.OmittedSiblingBlockAnchorStore.compare_vi1_bit_bill(1 << 55, 1, 2, 1, 1)
        b3 = planetary_storage_routing_v10.OmittedSiblingBlockAnchorStore.compare_vi1_bit_bill(9, 1, 2, 1, 60)
        b4 = planetary_storage_routing_v10.OmittedSiblingBlockAnchorStore.compare_vi1_bit_bill(16, 3, 2, 4, 10**18)
        self.assertEqual(b1["bits_saved_per_scalar"], 1.0)
        self.assertEqual(b2["bits_saved_per_scalar"], 1.0)
        self.assertEqual(b3["bits_saved_per_scalar"], math.ldexp(-57.0, -60))
        self.assertTrue(math.isfinite(b4["bits_saved_per_scalar"]))

    def test_w5_02_s01_f03_and_f05_silicon_mixed_int_lists_and_bf16_overflow(self) -> None:
        v = (1 << 63) + (1 << 55) + 1
        solo_w = int(silicon.f32_to_bf16_round_np([v]).view(np.uint32)[0])
        pair_w = int(silicon.f32_to_bf16_round_np([v, -1]).view(np.uint32)[0])
        self.assertEqual(solo_w, 0x5F010000)
        self.assertEqual(pair_w, 0x5F010000)

        with self.assertRaises(ValueError):
            silicon.fp32_to_kulisch_np([[ (1 << 63) + 1, -1], [-(1 << 63), 0]])

        # F05: unbounded Python int -> BF16 signed infinity without OverflowError
        big_mid = (1 << 1024) - (1 << 1015)
        self.assertTrue(math.isinf(float(silicon._int_to_bf16_single_rne_f32(big_mid))) and float(silicon._int_to_bf16_single_rne_f32(big_mid)) > 0)
        self.assertTrue(math.isinf(float(silicon._int_to_bf16_single_rne_f32(-big_mid))) and float(silicon._int_to_bf16_single_rne_f32(-big_mid)) < 0)


class TestW502S02DpPrivacyOmega(unittest.TestCase):
    def test_w5_02_s02_f01_directed_downward_fractional_cover(self) -> None:
        cyc7 = [[(i + j) % 7 for j in range(3)] for i in range(7)]
        C, _w, _h, _ = planetary_generations_v10.FractionalCoverGenerationalFirewall.solve_reachability_packing(7, cyc7)
        self.assertLessEqual(Fraction(C), Fraction(7, 3))
        eta = math.sqrt(4.0 / 53.0)
        mu_min = planetary_generations_v10.FractionalCoverGenerationalFirewall.affine_min_mu(1, C, eta)
        self.assertGreaterEqual(mu_min, 3.0)

    def test_w5_02_s02_f02_reversible_dp_exact_rational_noise_addition(self) -> None:
        s = 100
        clip = float(Fraction(7, s))
        if Fraction(clip) * s < 7:
            clip = math.nextafter(clip, math.inf)
        b0 = reversible_dp_v6.ReversibleDPSufficientStatBank(
            feature_dim=1, num_classes=2, feature_scale=s, tenant_l2_clip=clip, renyi_mu_sq_cap=10.0
        )
        b1 = reversible_dp_v6.ReversibleDPSufficientStatBank(
            feature_dim=1, num_classes=2, feature_scale=s, tenant_l2_clip=clip, renyi_mu_sq_cap=10.0
        )
        b1.enroll_tenant("t0", np.array([[clip]]), np.array([0]))
        rel = b1.release_private_ridge(mu_release=1.0, rng_seed=1)
        # Exact unrounded sensitivity on (staged_gram / S^2, staged_moment / S) is <= sigma * mu_release
        dg_exact = Fraction(int(b1._gram_sum[0, 0]) - int(b0._gram_sum[0, 0]), s * s)
        dm_exact = Fraction(int(b1._moment_sum[0, 0]) - int(b0._moment_sum[0, 0]), s)
        sig_q = Fraction(rel.sigma_noise)
        self.assertLessEqual((dg_exact * dg_exact / Fraction(2, 1) + dm_exact * dm_exact), sig_q * sig_q)
        # Also verify release succeeds cleanly with huge cohort sum (N=10^9) without pre-noise float64 sensitivity drift
        b_big = reversible_dp_v6.ReversibleDPSufficientStatBank(
            feature_dim=1,
            num_classes=2,
            feature_scale=23,
            tenant_l2_clip=math.nextafter(float(Fraction(7, 23)), math.inf),
            renyi_mu_sq_cap=10.0,
        )
        b_big.enroll_tenant("t0", np.array([[b_big.tenant_l2_clip]]), np.array([0]))
        b_big._gram_sum = b_big._gram_sum.astype(object) * (10**9)
        b_big._moment_sum = b_big._moment_sum.astype(object) * (10**9)
        rel_big = b_big.release_private_ridge(mu_release=1.0, rng_seed=2)
        self.assertTrue(np.all(np.isfinite(rel_big.weights)))

    def test_w5_02_s02_f03_cross_column_pool_exact_rational_noise_addition(self) -> None:
        pool = planetary_privacy_v10.CrossColumnRobustPrivatePool(
            dim=2, sketch_cols=2, clip_radius=0.7, grid_scale=17, basis_seed=11
        )
        z = pool._inward_quantize(np.array([0.7, 0.0]))
        zw = pool._project_z_exact(z)
        N_cc = 10**14
        pool._count = N_cc
        pool._sum_z = [N_cc * zi for zi in z]
        pool._sum_cross = [[N_cc * z[i] * zw[j] for j in range(2)] for i in range(2)]
        res = pool.evaluate_private_certified_mean(
            clean_cov_ceiling_L=1.0,
            corrupt_fraction_alpha=0.05,
            mu=1.0,
            rng=np.random.default_rng(7),
        )
        self.assertTrue(math.isfinite(res.private_count_estimate))
        self.assertTrue(np.all(np.isfinite(res.private_mean)))
        # Exact rational pre-noise change for 1 record is strictly bounded by claimed sensitivity 2 + q^2
        delta_q = pool._delta_q
        sx_q = [Fraction(zi, 1) * delta_q for zi in z]
        qv_q = [
            [
                sum(Fraction(z[i] * zw[m], 1) * pool._R_inv_q[m][j] for m in range(2)) * (delta_q * delta_q)
                for j in range(2)
            ]
            for i in range(2)
        ]
        c_q = Fraction(pool.clip_radius)
        exact_sens_sq = (
            Fraction(1, 1)
            + sum((v / c_q) ** 2 for v in sx_q)
            + sum((v / (c_q * c_q)) ** 2 for row in qv_q for v in row)
        )
        claimed_sq = Fraction(2, 1) + Fraction(pool._frame_sens_q) ** 2
        self.assertLessEqual(exact_sens_sq, claimed_sq)

    def test_w5_02_s02_f04_sr_cusum_plus_inf_sticky(self) -> None:
        det = omega_optimality_v8.ShiryayevRobertsCUSUMDetector(arl_budget_b=1e6)
        det.ingest_episode("c", "e1", 1e308)
        s2 = det.ingest_episode("c", "e2", 1e308)
        self.assertEqual(s2.sr_log_ticks, math.inf)
        s3 = det.ingest_episode("c", "e3", -1.0)
        self.assertEqual(s3.sr_log_ticks, math.inf)
        self.assertEqual(det.status("c").sr_log_ticks, math.inf)

    def test_w5_02_s02_f05_lowdin_vs_qr_scale_invariance(self) -> None:
        base = np.array([[1.0, 0.5], [0.2, 1.0], [0.1, -0.3]], dtype=np.float64)
        for sc in (1e-20, 1.0, 1e100, 1e250):
            rep = omega_optimality_v8.audit_lowdin_vs_qr_optimality(base * sc)
            self.assertTrue(rep.lowdin_strictly_beats_qr, f"scale={sc}")
            self.assertTrue(math.isfinite(rep.gap_identity_residual), f"scale={sc}")

    def test_w5_02_s02_f06_fano_subspace_log_space_and_validation(self) -> None:
        self.assertEqual(omega_optimality_v8.fano_subspace_minimax_rate(1, 2, 1, 1e-200, 1e-200), 1.0)
        self.assertEqual(omega_optimality_v8.fano_subspace_minimax_rate(1, 2, 10**400, 1.0, 1.0), 0.0)
        with self.assertRaises(ValueError):
            omega_optimality_v8.fano_subspace_minimax_rate(1, 2, 1, float("inf"), 1.0)
        with self.assertRaises(ValueError):
            omega_optimality_v8.fano_subspace_minimax_rate(_TestIntEnum.ONE, 2, 1, 1.0, 1.0)  # type: ignore[arg-type]

    def test_w5_02_s02_f07_pareto_frontier_relative_sharpness(self) -> None:
        all_inv = frozenset(omega_optimality_v8.OMEGA_INVARIANTS)
        lb1 = (1e-10, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        ref1 = omega_optimality_v8.OmegaSystemProfile("bad_lb", (1, 1, 1), (-1e-10, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0), all_inv)
        self.assertFalse(omega_optimality_v8.certify_omega_pareto_frontier(ref1, lb1).jointly_sharp)
        lb2 = (0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        ref2 = omega_optimality_v8.OmegaSystemProfile("zero_lb", (1, 1, 1), (1e-10, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0), all_inv)
        self.assertFalse(omega_optimality_v8.certify_omega_pareto_frontier(ref2, lb2).jointly_sharp)

    def test_w5_02_s02_f08_omega_canonical_ledger_signed_zero_and_nan(self) -> None:
        l_pos = omega_optimality_v8.OmegaCanonicalLedger()
        l_neg = omega_optimality_v8.OmegaCanonicalLedger()
        l_pos.enroll("k", 0.0)
        l_neg.enroll("k", -0.0)
        self.assertEqual(l_pos.live_digest(), l_neg.live_digest())
        self.assertEqual(l_pos.audit_digest(), l_neg.audit_digest())
        l_nan = omega_optimality_v8.OmegaCanonicalLedger()
        l_nan.enroll("k", float("nan"))
        with self.assertRaises(ValueError):
            l_nan.live_digest()

    def test_w5_02_s02_f09_forced_collision_overflow_safe(self) -> None:
        plant = omega_optimality_v8.TwoWallDelayedPlant(
            wall_h=1e300, delay_t=1e200, pre_accel_a=1e200, disturbance_d=0.0, actuator_u=1e-200
        )
        traj = omega_optimality_v8.forced_collision_disturbance_trajectory(plant, 0.0, 0.0)
        self.assertEqual(traj["exact_radius_r_t"], math.inf)
        self.assertEqual(traj["margin_h_minus_r_t"], -math.inf)
        self.assertEqual(traj["peak_time_s"], math.inf)

    def test_w5_02_s02_f10_masked_array_rejected_across_five_entrypoints(self) -> None:
        ma_2x2 = np.ma.masked_array([[1.0, 2.0], [3.0, 4.0]], mask=[[False, True], [False, False]])
        ma_1d = np.ma.masked_array([2.0, 1.0], mask=[False, True])
        fw = planetary_generations_v10.FractionalCoverGenerationalFirewall(2, 2, 1.0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            fw.fuse_generation_cut(ma_2x2)
        with self.assertRaises(ValueError):
            planetary_generations_v10.LinearPortGenerationTransporter(ma_2x2)
        lp = planetary_generations_v10.LinearPortGenerationTransporter(np.eye(2))
        with self.assertRaises(ValueError):
            lp.transport_statistics(1, ma_1d)
        with self.assertRaises(ValueError):
            planetary_privacy_v10.DiscreteGaussianScaleCalibrator.nonflat_eigengap_crossover(
                ma_1d, 1, np.array([[1.0]]), 1.0
            )
        with self.assertRaises(ValueError):
            omega_optimality_v8.audit_lowdin_vs_qr_optimality(ma_2x2)


class TestW502S05WalCstarReceiptAuditor(unittest.TestCase):
    def test_w5_02_s05_f01_cstar_monotonic_derived_role_tombstone(self) -> None:
        a = CStarTwoPhaseSemilattice()
        a.enroll("s1", role_key="R0")
        b = CStarTwoPhaseSemilattice()
        b.excise("s1")
        c = CStarTwoPhaseSemilattice()
        c.enroll("s0", role_key="R0")
        m1 = a.join(b)
        m2 = m1.join(c)
        self.assertTrue(m1.is_role_tombstoned("R0"))
        self.assertTrue(m2.is_role_tombstoned("R0"))
        self.assertEqual(m2.role_owners, {})
        self.assertTrue(m2.validate_invariants())
        self.assertEqual(a.join(b).join(c).to_dict(), a.join(b.join(c)).to_dict())
        self.assertEqual(m2.join(m2).to_dict(), m2.to_dict())

        # Non-ghost multi-role variant: enroll(s1, R0) U enroll(s1, R1) -> local excise(s1) -> join enroll(s0, R1)
        x0 = CStarTwoPhaseSemilattice(); x0.enroll("s1", role_key="R0")
        x1 = CStarTwoPhaseSemilattice(); x1.enroll("s1", role_key="R1")
        nm = x0.join(x1)
        nm.excise("s1")
        self.assertTrue(nm.validate_invariants())
        self.assertEqual(nm.join(nm).to_dict(), nm.to_dict())
        y0 = CStarTwoPhaseSemilattice(); y0.enroll("s0", role_key="R1")
        nm2 = nm.join(y0)
        self.assertTrue(nm2.is_role_tombstoned("R1"))
        self.assertEqual(nm2.role_owners, {})

    def test_w5_02_s05_f02_external_anchor_empty_tip_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            anchor = ExternalMonotonicAnchor(witness_seed32=hashlib.sha256(b"anc-f02").digest())
            st = AtomicWALStore(Path(td) / "w", external_anchor=anchor)
            img1 = AtomicWALStore.encode_image(1, b"hello-f02")
            # Simulate Phase-3 crash: wal.log written + external anchor advanced with tip_digest="", state.bin missing
            orig_replace = st._atomic_write_replace
            calls = [0]

            def _fail_state(dst, tmp, data):
                calls[0] += 1
                if Path(dst).name == "state.bin":
                    raise OSError("SIMULATED_PHASE3_CRASH")
                return orig_replace(dst, tmp, data)

            with patch.object(st, "_atomic_write_replace", side_effect=_fail_state):
                with self.assertRaises(OSError):
                    st.commit_image(1, img1, tip_digest="")
            rec = st.recover()
            self.assertEqual(rec, img1)
            img2 = AtomicWALStore.encode_image(2, b"hello-f02-v2")
            st.commit_image(2, img2)
            self.assertEqual(st.read_committed(), img2)

    def test_w5_02_s05_f03_and_w5_04_s02_f05_genesis_delta_rollback_and_recovery(self) -> None:
        # 1) Local WAL genesis delta HWM OSError unlinks unanchored events.wal cleanly
        with tempfile.TemporaryDirectory() as td:
            st_loc = AtomicWALStore(Path(td) / "loc")
            orig_rep = st_loc._atomic_write_replace

            def _fail_hwm(dst, tmp, data):
                if Path(dst).name == "epoch.hwm":
                    raise OSError("SIMULATED_HWM_ENOSPC")
                return orig_rep(dst, tmp, data)

            with patch.object(st_loc, "_atomic_write_replace", side_effect=_fail_hwm):
                with self.assertRaises(OSError):
                    st_loc.append_delta_frame(1, 1, b"gen1", snapshot_epoch=0, tip_digest="a" * 64)
            self.assertFalse(st_loc.delta_path.exists())
            st_loc.append_delta_frame(1, 1, b"gen1", snapshot_epoch=0, tip_digest="a" * 64)
            self.assertTrue(st_loc.hwm_path.exists())

        # 2) Wall-F3 external anchor fault on genesis delta unlinks orphan events.wal + SIGKILL recovery
        with tempfile.TemporaryDirectory() as td:
            anchor = ExternalMonotonicAnchor(witness_seed32=hashlib.sha256(b"anc-f03").digest())
            st_ext = AtomicWALStore(Path(td) / "ext", external_anchor=anchor)
            with patch.object(anchor, "write_anchor", side_effect=OSError("SIMULATED_EXT_LAG")):
                with self.assertRaises(OSError):
                    st_ext.append_delta_frame(1, 1, b"gen1", snapshot_epoch=0, tip_digest="b" * 64)
            self.assertFalse(st_ext.delta_path.exists())
            # Also simulate SIGKILL leaving unanchored genesis events.wal directly on disk
            st_ext.delta_path.write_bytes(AtomicWALStore.encode_delta_frame(1, 1, b"sigkill_gen"))
            self.assertIsNone(st_ext.recover())
            self.assertFalse(st_ext.delta_path.exists())
            st_ext.append_delta_frame(1, 1, b"gen_retry", snapshot_epoch=0, tip_digest="b" * 64)

    def test_w5_02_s05_f04_and_f05_receipt_auditor_dev_parity_and_inner_schema(self) -> None:
        seed = hashlib.sha256(b"rec-f04-f05").digest()
        pk_hex = ed25519_public_key(seed).hex()
        tree_sha = silicon.compute_engine_source_tree_sha256()

        def _make_signed_bench(payload_dict: dict[str, Any], extra_env: dict[str, Any] | None = None) -> dict[str, Any]:
            schema = "jubilee_v100_stage11_signed_envelope_v1"
            p_bytes = silicon.canonical_json_bytes(payload_dict)
            sig = ed25519_sign(seed, silicon.benchmark_envelope_signing_bytes(schema, p_bytes))
            env: dict[str, Any] = {
                "schema": schema,
                "signature_scheme": "ed25519_v1",
                "signature_domain": "jubilee_benchmark_envelope:v2",
                "ed25519_public_key_hex": pk_hex,
                "ed25519_signature_hex": sig.hex(),
                "canonical_payload_sha256": silicon.sha256_bytes(p_bytes),
                "payload": payload_dict,
            }
            if extra_env:
                env.update(extra_env)
            return env

        # F04a: missing signing_mode on benchmark envelope with allow_non_publishable_dev=True without watermark -> REJECT
        p_miss = {"schema": "jubilee_v100_stage11_signed_envelope_v1", "engine_source_tree_sha256": tree_sha}
        res_miss = receipt_auditor_v3.audit_v3_receipt_envelope(
            _make_signed_bench(p_miss),
            expected_public_key_hex=pk_hex,
            expected_engine_source_tree_sha256=tree_sha,
            allow_non_publishable_dev=True,
        )
        self.assertEqual(res_miss["verdict"], "REJECT_ABSTAIN")
        self.assertFalse(res_miss["publishable"])

        # F04b: NONPRODUCTION tag with allow_non_publishable_dev=True without watermark -> REJECT
        p_nonp = {
            "schema": "jubilee_v100_stage11_signed_envelope_v1",
            "engine_source_tree_sha256": tree_sha,
            "signing_mode": "PRODUCTION",
            "epistemic_tag": "NONPRODUCTION_SILICON",
        }
        res_nonp = receipt_auditor_v3.audit_v3_receipt_envelope(
            _make_signed_bench(p_nonp, {"signing_mode": "PRODUCTION"}),
            expected_public_key_hex=pk_hex,
            expected_engine_source_tree_sha256=tree_sha,
            allow_non_publishable_dev=True,
        )
        self.assertEqual(res_nonp["verdict"], "REJECT_ABSTAIN")
        self.assertFalse(res_nonp["publishable"])

        # F05: non-string / blank inner payload schema rejected fail-closed
        for bad_val in (12345, "", "   ", True):
            p_bad = {
                "schema": bad_val,
                "engine_source_tree_sha256": tree_sha,
                "signing_mode": "PRODUCTION",
            }
            res_bad = silicon.audit_signed_receipt_envelope(
                _make_signed_bench(p_bad, {"signing_mode": "PRODUCTION"}),
                expected_public_key_hex=pk_hex,
            )
            self.assertEqual(res_bad["verdict"], "REJECT_ABSTAIN")
            self.assertIn("NEG_00_MIXED_RECEIPT_SCHEMA", res_bad["reason_codes"])

    def test_w5_02_s05_f06_corrupted_frame0_followed_by_intact_frame1(self) -> None:
        f0 = bytearray(AtomicWALStore.encode_delta_frame(0, 0, b"first_frame_payload"))
        f1 = AtomicWALStore.encode_delta_frame(1, 1, b"second_frame_payload")
        # Simultaneously corrupt frame 0 seq (0 -> 256) and pay_len (huge)
        f0[8:16] = (256).to_bytes(8, "little")
        f0[24:28] = (999999).to_bytes(4, "little")
        with self.assertRaises(ValueError):
            AtomicWALStore.iter_valid_delta_frames_with_end(bytes(f0) + f1)

    def test_w5_02_s05_f07_raw_wal_rejects_custom_tip_digest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            st = AtomicWALStore(Path(td) / "raw")
            img1 = AtomicWALStore.encode_image(1, b"payload1")
            with self.assertRaises(ValueError):
                st.commit_image(1, img1, tip_digest="f" * 64)
            self.assertFalse(st.has_corrupt_state())
            st.commit_image(1, img1)
            self.assertEqual(st.read_committed(), img1)


class TestW502S06HfTttDataPlaneRouter(unittest.TestCase):
    def test_w5_02_s06_f01_ttt_ledger_role_isolation_invariants_and_pickle(self) -> None:
        llm = hf_wrapper.ContinualLLM.create_offline_demo(seed=42, d_model=16, d_emb=8, vocab_size=32, num_layers=2)
        llm.enable_continual_ttt(d_key=4, d_val=4)
        hk = np.ones((3, 16), dtype=np.float64) * 0.25
        hv = np.ones((3, 16), dtype=np.float64) * 0.5
        # 1) Active ledger role ttt_span:hijack blocks ttt_ingest from hijacking it
        llm.learn_episodic_fact("ledger_owner", "secret fact", role_key="ttt_span:hijack")
        self.assertEqual(llm.ttt_ingest(hk, hv, span_id="hijack"), 0)

        # 2) Unlearning a ledger skill holding a TTT span's role keeps ttt_cstar invariants valid & prevents pickle leak/resurrection
        self.assertEqual(llm.ttt_ingest(hk, hv, span_id="span_secret_xyz"), 3)
        llm.learn_episodic_fact("co_owner", "co fact", role_key="ttt_span:span_secret_xyz")
        llm.unlearn_skill("co_owner")
        llm._sync_ttt_cstar_from_ledger_locked()
        self.assertTrue(llm.ttt_session.cstar.validate_invariants())
        CStarTwoPhaseSemilattice.from_dict(llm.ttt_session.cstar.to_dict())
        blob = pickle.dumps(llm.ttt_session)
        self.assertNotIn(b"span_secret_xyz", blob)
        restored = pickle.loads(blob)
        self.assertEqual(restored.ingest_batch(hk, hv, span_id="span_secret_xyz"), 0)

    def test_w5_02_s06_f02_concurrent_enroll_vs_cstar_excise_no_resurrection(self) -> None:
        # 1) ExactBM25MemoryStore peer excise race
        c_bm = CStarTwoPhaseSemilattice()
        bm = hybrid_memory.ExactBM25MemoryStore(cstar=c_bm)
        bm.enroll("victim", "alpha secret code 999")
        orig_enroll = c_bm.enroll

        def _hook_peer(sid: str, role_key: str | None = None):
            res = orig_enroll(sid, role_key=role_key)
            if sid == "survivor":
                t = threading.Thread(target=lambda: c_bm.excise("victim"))
                t.start()
                t.join()
            return res

        c_bm.enroll = _hook_peer  # type: ignore[method-assign]
        self.assertTrue(bm.enroll("survivor", "beta benign text"))
        c_bm.enroll = orig_enroll  # type: ignore[method-assign]
        self.assertEqual(bm.retrieve("alpha secret code 999", top_k=5), [])
        bm_cold = hybrid_memory.ExactBM25MemoryStore()
        bm_cold.enroll("survivor", "beta benign text")
        self.assertEqual(bm.canonical_store_sha256(), bm_cold.canonical_store_sha256())

        # 2) ExactBM25MemoryStore self-excise race
        c_self = CStarTwoPhaseSemilattice()
        bm_self = hybrid_memory.ExactBM25MemoryStore(cstar=c_self)
        orig_self = c_self.enroll

        def _hook_self(sid: str, role_key: str | None = None):
            res = orig_self(sid, role_key=role_key)
            if sid == "self_victim":
                t = threading.Thread(target=lambda: c_self.excise("self_victim"))
                t.start()
                t.join()
            return res

        c_self.enroll = _hook_self  # type: ignore[method-assign]
        self.assertFalse(bm_self.enroll("self_victim", "top secret self excised"))
        c_self.enroll = orig_self  # type: ignore[method-assign]
        self.assertEqual(bm_self.retrieve("top secret self excised", top_k=5), [])

        # 3) ExactDenseMemoryStore peer excise race
        c_dm = CStarTwoPhaseSemilattice()
        dm = hybrid_memory.ExactDenseMemoryStore(dim=8, cstar=c_dm)
        v1, v2 = np.eye(8)[0], np.eye(8)[1]
        dm.enroll("victim", v1, "secret vec")
        orig_dm = c_dm.enroll

        def _hook_dm(sid: str, role_key: str | None = None):
            res = orig_dm(sid, role_key=role_key)
            if sid == "survivor":
                t = threading.Thread(target=lambda: c_dm.excise("victim"))
                t.start()
                t.join()
            return res

        c_dm.enroll = _hook_dm  # type: ignore[method-assign]
        self.assertTrue(dm.enroll("survivor", v2, "benign vec"))
        c_dm.enroll = orig_dm  # type: ignore[method-assign]
        self.assertEqual(dm.retrieve(v1, top_k=5), [])

    def test_w5_02_s06_f03_hybrid_memory_crdt_derived_role_and_refused_canon(self) -> None:
        r1 = CStarTwoPhaseSemilattice(); r1.enroll("VictimA", role_key="Role_Secret")
        r2 = CStarTwoPhaseSemilattice(); r2.excise("VictimA")
        c_hm = CStarTwoPhaseSemilattice()
        hm = hybrid_memory.TwoWorldHybridMemory(dim_e=8, cstar=c_hm)
        c_hm.copy_from_in_place(r1.join(r2))
        self.assertFalse(hm.enroll_fact("NewB", "hello", role_key="role_secret"))

        c_ref = CStarTwoPhaseSemilattice()
        c_ref.enroll("Holder", role_key="Role_X")
        c_ref.enroll("Decoy_A", role_key="Role_X")
        hm_ref = hybrid_memory.TwoWorldHybridMemory(dim_e=8, cstar=c_ref)
        self.assertFalse(hm_ref.enroll_fact("decoy_a", "txt2", role_key="Role_Y"))

    def test_w5_02_s06_f04_ecb_getstate_strips_staged_pending_ids(self) -> None:
        c_sh = CStarTwoPhaseSemilattice()
        ecb = data_plane.ExactCompositionalBank(vocab_size=8, cstar=c_sh)
        self.assertTrue(
            ecb.enroll(
                data_plane.ExactCompositionalSkill("staged_uncommitted", router.SkillLane.CONTENT, _PicklableDelta(), _PicklableGate()),
                check_cstar=False,
                _allow_pre_ledger_stage=True,
            )
        )
        st = ecb.__getstate__()
        self.assertEqual(st["_staged_pending_ids"], set())
        self.assertNotIn("staged_uncommitted", st["active_skills"])
        rt = pickle.loads(pickle.dumps(ecb))
        dz, fired, _ = rt.compose_z({})
        self.assertEqual(fired, ())
        self.assertFalse(bool(np.any(dz)))

    def test_w5_02_s06_f05_m1_input_quotient_closures(self) -> None:
        rng = np.random.default_rng(2026)
        cyc: List[Any] = []
        cyc.append(cyc)
        ma_bad = np.ma.masked_array([1.0, 1e9], mask=[False, True])
        ma_2d = np.ma.masked_array([[1.0, 2.0], [3.0, 1e9]], mask=[[False, False], [False, True]])
        deq_bool = collections.deque([True, 1.0])
        duck_bool = _DuckSeq([True, 1.0])

        with self.assertRaises(ValueError):
            data_plane.quantize_delta_z(cyc)
        for bad in (deq_bool, duck_bool, ma_bad):
            with self.assertRaises(ValueError):
                data_plane.quantize_delta_z(bad)
        with self.assertRaises(ValueError):
            data_plane.gesb_z_compose_frame_coords([deq_bool], np.array([0, 0], dtype=np.int64), 1)
        with self.assertRaises(ValueError):
            data_plane.compute_gain_weighted_lemma_c_cert(ma_2d, None, np.array([1.0, 1.0]))
        with self.assertRaises(ValueError):
            data_plane.ExactCompositionalBank(2).safe_serve(ma_bad, {}, np.zeros(2))
        with self.assertRaises(ValueError):
            continual_ttt.ContinualTTTSession(2, 2, 2).ingest_step(deq_bool, np.array([1.0, 0.0]))

        rtr = router.DualViewCStarRouter(config=router.RouterConfig.compact_64kib(k_prototypes=2, subspace_k=2, subspace_folds=2))
        et = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (6, 1)) + 0.01 * rng.standard_normal((6, 4))
        ht = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (6, 1)) + 0.01 * rng.standard_normal((6, 4))
        rtr.enroll(rtr.fit_slot("s_bool", et, ht))
        with self.assertRaises(ValueError):
            rtr.route([True, False, False, False], [True, False, False, False])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            rtr.route(np.ma.masked_array([1.0, 0.0, 0.0, 0.0], mask=[True, False, False, False]), [1.0, 0.0, 0.0, 0.0])

        with self.assertRaises(ValueError):
            router_v4.rank_cut(np.ma.masked_array([10, 20, 999999], mask=[False, False, True]), 1)
        ep0 = router_v4.Epoch0.freeze(rng.standard_normal((16, 4)), Fraction(1, 5), "m_v4")
        rv4 = router_v4.DualViewCStarRouterV4(ep0)
        sl = ep0.fit_slot("s_v4", rng.standard_normal((6, 4)))
        rv4.enroll(sl)
        w_m = np.frombuffer(sl.weight, np.int8).astype(np.float64)
        self.assertIsNone(rv4.route(np.ma.masked_array(w_m, mask=[True, False, False, False])))
        ab = router_v4.AbelianRidgeDiscriminantBank(4)
        ab.enroll("s_ab", rng.standard_normal((6, 4)))
        with self.assertRaises(ValueError):
            ab.score_query(np.ma.masked_array([1.0, 1e9, 0.0, 0.0], mask=[False, True, False, False]))

        dm = hybrid_memory.ExactDenseMemoryStore(dim=4)
        with self.assertRaises(ValueError):
            dm.enroll("m_ma", np.ma.masked_array([0.0, 1.0, 0.0, 0.0], mask=[False, True, False, False]), "masked")

        lse = hf_wrapper.LifelongSleepEngine(
            d_zgram=4,
            trunk_weights=np.array([1.0, 2.0, 3.0], dtype=np.float32),
            g_final=np.ones(8, dtype=np.float64),
            init_cw_E=rng.standard_normal((12, 4)),
            init_cw_H=rng.standard_normal((12, 8)),
            init_zgram_datasets=[(rng.uniform(-1, 1, size=(8, 4)), rng.uniform(-1, 1, size=8))],
            anchor_eval_fn=lambda _th: (0.95, 0.05),
        )
        self.assertFalse(lse.verify_trunk_bit_frozen(np.ma.masked_array(np.array([1.0, 2.0, 3.0], dtype=np.float32), mask=[False, True, False])))
        with self.assertRaises(ValueError):
            hf_wrapper.VetoExclusionLogitsProcessor(veto_token_ids=np.ma.masked_array([1, 2], mask=[False, True]))

    def test_w5_02_s06_f06_authority_recovery_fence_and_ours_g_sync(self) -> None:
        llm = hf_wrapper.ContinualLLM.create_offline_demo(seed=42, d_model=16, d_emb=8, vocab_size=32, num_layers=2)
        llm.enable_continual_ttt(d_key=4, d_val=4)
        hk = np.ones((3, 16), dtype=np.float64) * 0.25
        hv = np.ones((3, 16), dtype=np.float64) * 0.5
        llm.ttt_ingest(hk, hv, span_id="s_ttt_excised")
        llm.ledger.excise_skill("s_ttt_excised")
        llm._serving_fenced_reason = "SIMULATED_FENCE"
        llm.recover_from_authority()
        self.assertNotIn("s_ttt_excised", llm.ttt_session._span_ranges)

        bk = hf_wrapper.PinnedCausalTransformerBackend(seed=42, d_model=16, d_emb=8, num_layers=2, n_heads=2)
        og = hf_wrapper.OursGContinualEngine(bk)
        og.learn_generative_skill("skill_alpha", [("alpha q1", "alpha a"), ("alpha q2", "alpha a")], role_key="Role_OG_1")
        og.learn_generative_skill("skill_beta", [("beta q1", "beta a"), ("beta q2", "beta a")], role_key="Role_OG_2")
        rp = CStarTwoPhaseSemilattice(); rp.enroll("skill_000", role_key="Role_OG_1"); rp.excise("skill_000")
        og.ledger.cstar.copy_from_in_place(og.ledger.cstar.join(rp))
        _ = og.serve_state_sha256()
        self.assertNotIn("skill_alpha", og.sidecars)
        self.assertNotIn("skill_alpha", og.router.active_slots)

        og._serving_fenced_reason = "PRIOR_FATAL_EXCISE_FAILURE"
        with self.assertRaises(RuntimeError):
            og.unlearn_skill("skill_beta")

    def test_w5_02_s06_f07_deep_bank_v2_duplicate_role_shared_cstar_and_bool_flag(self) -> None:
        rng = np.random.default_rng(77)
        fr = data_plane.fit_frozen_classw_frame(rng.standard_normal((20, 16)), r_principal=4)
        c_d = CStarTwoPhaseSemilattice()
        db = data_plane.DeepCompositionalBankV2([fr], cstar=c_d)
        sc_a = data_plane.Gated28LayerLoRASidecar("deep_s1", d_in=16, d_out=16, num_layers=1, rank=2, seed=2)
        sc_b = data_plane.Gated28LayerLoRASidecar("deep_s2", d_in=16, d_out=16, num_layers=1, rank=2, seed=3)
        # Shared C* rejects unregistered check_cstar=False
        self.assertFalse(db.enroll_sidecar(sc_a, role_key="same_role", check_cstar=False))
        # Non-bool check_cstar rejected
        with self.assertRaises(ValueError):
            db.enroll_sidecar(sc_a, check_cstar=1)  # type: ignore[arg-type]
        # Owned bank still rejects local duplicate role_key under check_cstar=False
        db_own = data_plane.DeepCompositionalBankV2([fr])
        self.assertTrue(db_own.enroll_sidecar(sc_a, role_key="same_role", check_cstar=False))
        self.assertFalse(db_own.enroll_sidecar(sc_b, role_key="same_role", check_cstar=False))

    def test_w5_02_s06_f08_scalar_intenum_and_bool_m1_rejections(self) -> None:
        with self.assertRaises((ValueError, TypeError)):
            data_plane.quantize_delta_z(np.array([1.0]), quantum_bits=_TestIntEnum.TWO)
        with self.assertRaises((ValueError, TypeError)):
            data_plane.cone_dual_norm_fp64(_TestIntEnum.ZERO, 1.0, 1.0)
        with self.assertRaises((ValueError, TypeError)):
            data_plane.ExactZGramLedger(_TestIntEnum.TWO)
        with self.assertRaises((ValueError, TypeError)):
            continual_ttt.integer(_TestIntEnum.ONE, 0, 10)
        with self.assertRaises(ValueError):
            hf_wrapper.VetoExclusionLogitsProcessor(eos_token_id=True)
        with self.assertRaises(ValueError):
            hf_wrapper.VetoExclusionLogitsProcessor(eos_token_id=_TestIntEnum.ONE)
        with self.assertRaises(ValueError):
            hf_wrapper._normalize_dataset([("p1", _TestIntEnum.ZERO), ("p2", _TestIntEnum.ONE)])

    def test_w5_02_s06_f09_lora_sidecar_deserialize_rejects_nan_and_bool(self) -> None:
        rng = np.random.default_rng(99)
        mod = data_plane.compile_p4_certified_quantized_lora_module(
            1, "q_proj", rng.standard_normal((2, 8)), rng.standard_normal((8, 2)), alpha=4.0, max_spectral_norm=1.0
        )
        sc_ser = data_plane.ExactQuantized28LayerLoRASidecar("sk_deser", 4, 0, 16, "tag1", 0.5, 0.6, 0.01, {(1, "q_proj"): mod})
        raw_blob = sc_ser.serialize_compact_bytes()
        hdr_len = int.from_bytes(raw_blob[:4], "little")
        hdr_dict = json.loads(raw_blob[36 : 36 + hdr_len].decode("utf-8"))
        w_bytes = raw_blob[36 + hdr_len :]

        # 1) Non-RFC-8259 JSON NaN rejected
        bad_hdr_nan = json.dumps(hdr_dict).encode("utf-8").replace(b'"tag1"', b"NaN")
        bad_blob_nan = len(bad_hdr_nan).to_bytes(4, "little") + hashlib.sha256(bad_hdr_nan).digest() + bad_hdr_nan + w_bytes
        with self.assertRaises(ValueError):
            data_plane.ExactQuantized28LayerLoRASidecar.deserialize_compact_bytes(bad_blob_nan)

        # 2) Boolean skill_id rejected
        hdr_bool = dict(hdr_dict)
        hdr_bool["skill_id"] = True
        bad_hdr_bool = json.dumps(hdr_bool).encode("utf-8")
        bad_blob_bool = len(bad_hdr_bool).to_bytes(4, "little") + hashlib.sha256(bad_hdr_bool).digest() + bad_hdr_bool + w_bytes
        with self.assertRaises(ValueError):
            data_plane.ExactQuantized28LayerLoRASidecar.deserialize_compact_bytes(bad_blob_bool)


if __name__ == "__main__":
    unittest.main()
