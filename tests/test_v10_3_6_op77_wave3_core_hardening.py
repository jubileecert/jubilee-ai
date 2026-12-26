"""Jubilee AI v10.3.6 — Wave-III Core Hardening & Mutation-Kill Regression Suite.

Zero `assert` statements (`python -O -B` safe), offline-only, lazy `torch` imports.
Covers every core, Loom v1.0, MONOLITH-Sigma, SGMV, MW-E5, WAL, Router, Data Plane,
Silicon RCU, Receipt Auditor, Kleisli, and CLI hardening closure from Wave III.
"""
from __future__ import annotations

import ast
from collections import deque
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from enum import IntEnum
from fractions import Fraction
import hashlib
import io
import inspect
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from jubilee_ai import (
    ABSTAIN_TOKEN,
    JubileeLoom,
    LoomGuardedMemory,
    PLATFORM_PINS,
    TwoWorldHybridMemory,
    verify_deletion_bundle,
)
from jubilee_ai import _guards
from jubilee_ai import audit_ledger
from jubilee_ai import chord_index
from jubilee_ai import cli as jcli
from jubilee_ai import continual_ttt
from jubilee_ai import data_plane
from jubilee_ai import external_anchor_v3 as ea
from jubilee_ai import hf_wrapper
from jubilee_ai import integer_retrieval as ir
from jubilee_ai import kleisli
from jubilee_ai import loom_gate
from jubilee_ai import loom_v1
from jubilee_ai import mw_e5
from jubilee_ai import portico_cell as pc
from jubilee_ai import receipt_auditor_v3 as ra
from jubilee_ai import router
from jubilee_ai import sgmv_exact_z_triton as sgmv
from jubilee_ai import silicon
from jubilee_ai import sparse_rba
from jubilee_ai._ed25519 import ed25519_public_key, ed25519_sign
from jubilee_ai.bitemporal_ood_v5 import BitemporalSupersessionStore

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT.joinpath("src", "jubilee_ai")
BINS = PKG.joinpath("_loom_bins")

SEED_A = bytes(range(1, 33))
SEED_B = bytes(range(33, 65))


class _TestIntEnum(IntEnum):
    ONE = 1
    TWO = 2


class _CustomSequence(Sequence):
    def __init__(self, items):
        self._items = list(items)

    def __getitem__(self, idx):
        return self._items[idx]

    def __len__(self):
        return len(self._items)


class TestWave3CoreHardening(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. SGMV Exact-Z FP16 canonical_pos_zero + INT64_MIN + snapshot_skills
    #    (W3-01-S06-F01, W3-05-S07-F01, W3-01-S06-F08)
    # ------------------------------------------------------------------
    def test_01_sgmv_fp16_canonical_pos_zero_int64_min_and_snapshot_skills(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        int64_min = -(1 << 63)
        vec_np = np.array([int64_min, -1, 0, 1, -2, 2, (1 << 62)], dtype=np.int64)
        vec_t = torch.tensor(vec_np.tolist(), dtype=torch.int64)

        for qb in range(0, 61):
            for canon_zero in (False, True):
                exp_bits = sgmv.decode_exact_z_fp16_bits_np(
                    vec_np, quantum_bits=qb, canonical_pos_zero=canon_zero
                )
                got_t = sgmv.decode_exact_z_torch_on_device(
                    vec_t,
                    quantum_bits=qb,
                    target_dtype=torch.float16,
                    use_triton=False,
                    canonical_pos_zero=canon_zero,
                )
                got_bits = got_t.view(torch.int16).to(torch.int32).numpy() & 0xFFFF
                self.assertEqual(
                    got_bits.tolist(),
                    exp_bits.astype(np.int32).tolist(),
                    f"FP16 bit mismatch at qb={qb}, canonical_pos_zero={canon_zero}",
                )
                # INT64_MIN must NEVER clobber to +0.0 (0x0000) for any qb in 0..60
                self.assertNotEqual(int(got_bits[0]), 0, f"INT64_MIN clobbered to +0.0 at qb={qb}")

        # Negative subnormal underflow (-1 * 2^-30) rounds to -0.0 when False and +0.0 when True
        neg_tiny = torch.tensor([-1], dtype=torch.int64)
        b_false = int(
            sgmv.decode_exact_z_torch_on_device(
                neg_tiny, quantum_bits=30, target_dtype=torch.float16, use_triton=False, canonical_pos_zero=False
            ).view(torch.int16).item()
        ) & 0xFFFF
        b_true = int(
            sgmv.decode_exact_z_torch_on_device(
                neg_tiny, quantum_bits=30, target_dtype=torch.float16, use_triton=False, canonical_pos_zero=True
            ).view(torch.int16).item()
        ) & 0xFFFF
        self.assertEqual(b_false, 0x8000)
        self.assertEqual(b_true, 0x0000)

        # PinnedAsyncSkillLRUCache.snapshot_skills() atomicity & non-empty return (W3-01-S06-F08)
        cache = sgmv.PinnedAsyncSkillLRUCache(max_vram_bytes=4 * 1024 * 1024)
        a_np = np.ones((4, 2), dtype=np.float32)
        b_np = np.ones((2, 4), dtype=np.float32)
        cache.register_skill("s1", {"m0": (a_np, b_np, False)}, pin_host=False)
        cache.register_skill("s2", {"m0": (a_np * 2.0, b_np, False)}, pin_host=False)
        snap = cache.snapshot_skills(["s1", "s2", "absent"], "m0", torch.device("cpu"))
        self.assertIsNotNone(snap["s1"])
        self.assertIsNotNone(snap["s2"])
        self.assertIsNone(snap["absent"])
        cache.remove_skill("s1")
        snap2 = cache.snapshot_skills(["s1", "s2"], "m0", torch.device("cpu"))
        self.assertIsNone(snap2["s1"])
        self.assertIsNotNone(snap2["s2"])

    # ------------------------------------------------------------------
    # 2. SGMV Proximal L2 Cap, Fault Containment, Float64 Reject, Packed Cache
    #    (W3-01-S06-F02/F04/F06, W3-05-S07-F02/F03/F04)
    # ------------------------------------------------------------------
    def test_02_sgmv_proximal_l2_cap_fault_containment_float64_and_cache(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        # 2a) High-exponent r_q in [2^26, 2^52)
        v_hi = torch.tensor([[1 << 51, 1 << 25]], dtype=torch.int64)
        cap_hi = float(1 << 39)
        qb_hi = 12
        out_hi = sgmv._apply_proximal_l2_cap_i64_torch(v_hi, qb_hi, cap_hi)
        r_sq_hi = (Fraction(cap_hi) * (1 << qb_hi)) ** 2
        r_sq_hi_int = r_sq_hi.numerator // r_sq_hi.denominator
        out_hi_list = out_hi[0].tolist()
        self.assertLessEqual(sum(x * x for x in out_hi_list), r_sq_hi_int)

        # 2b) End-to-end boundary [2^27, 2] at cap=32768.0, qb=12
        v_mid = torch.tensor([[1 << 27, 2]], dtype=torch.int64)
        out_mid = sgmv._apply_proximal_l2_cap_i64_torch(v_mid, 12, 32768.0)
        r_sq_mid = (32768 * (1 << 12)) ** 2
        self.assertLessEqual(sum(x * x for x in out_mid[0].tolist()), r_sq_mid)

        # 2c) Irrational sqrt(3) cap at qb=0 -> floor(Fraction(sqrt(3))^2) = 2
        v_irr = torch.tensor([[1, 1, 1]], dtype=torch.int64)
        out_irr = sgmv._apply_proximal_l2_cap_i64_torch(v_irr, 0, math.sqrt(3.0))
        r_sq_irr_f = Fraction(math.sqrt(3.0)) ** 2
        r_sq_irr_int = r_sq_irr_f.numerator // r_sq_irr_f.denominator
        self.assertLessEqual(sum(x * x for x in out_irr[0].tolist()), r_sq_irr_int)

        # 2d) INT64_MIN odd symmetry without abs() wraparound
        int64_min = -(1 << 63)
        int64_max = (1 << 63) - 1
        out_neg = sgmv._apply_proximal_l2_cap_i64_torch(torch.tensor([[int64_min, 0]], dtype=torch.int64), 0, 100.0)
        out_pos = sgmv._apply_proximal_l2_cap_i64_torch(torch.tensor([[int64_max, 0]], dtype=torch.int64), 0, 100.0)
        self.assertEqual(out_neg[0].tolist(), [-100, 0])
        self.assertEqual(out_pos[0].tolist(), [100, 0])

        # 2e) Reject IntEnum, str, bool, NaN, Inf, <= 0 caps
        for bad_cap in (_TestIntEnum.ONE, "1.0", True, False, float("nan"), float("inf"), 0.0, -1.0):
            with self.assertRaises(ValueError):
                sgmv._apply_proximal_l2_cap_i64_torch(v_irr, 0, bad_cap)  # type: ignore[arg-type]

        # 2f) per_row_fault_containment=True requires durable sink even with default check_overflow_sync=True
        x_small = torch.ones((2, 4), dtype=torch.float32)
        with self.assertRaises(ValueError):
            sgmv.heterogeneous_sgmv_exact_z(
                x_small,
                [[], []],
                lambda _sid: None,
                per_row_fault_containment=True,
                check_overflow_sync=True,
                per_row_overflow_out=None,
                overflow_flag_out=None,
            )

        # 2g) target_dtype=torch.float64 fails fast at entry without mutating overflow_flag_out (W3-01-S06-F06 / W3-01-S07-F02)
        ovf_flag = torch.zeros((1,), dtype=torch.int32)
        with self.assertRaises(ValueError):
            sgmv.heterogeneous_sgmv_exact_z(
                torch.ones((1, 4), dtype=torch.float64),
                [["s_act"]],
                lambda _sid: (torch.full((4, 2), 1e30, dtype=torch.float32), torch.full((2, 4), 1e30, dtype=torch.float32), False),
                overflow_flag_out=ovf_flag,
                check_overflow_sync=False,
            )
        self.assertEqual(int(ovf_flag.item()), 0)
        with self.assertRaises(ValueError):
            sgmv.heterogeneous_sgmv_exact_z(
                x_small,
                [[], []],
                lambda _sid: None,
                target_dtype=torch.float64,
            )

        # 2h) Packed cache concurrent miss on same key never double-counts or leaks bytes (W3-05-S07-F04)
        sgmv.clear_sgmv_packed_cache()
        a_t = torch.ones((4, 2), dtype=torch.float32)
        b_t = torch.ones((2, 4), dtype=torch.float32)
        barrier = threading.Barrier(2)
        orig_stack = torch.stack

        def _sync_stack(*args, **kwargs):
            if barrier.n_waiting < 2:
                try:
                    barrier.wait(timeout=2.0)
                except threading.BrokenBarrierError:
                    pass
            return orig_stack(*args, **kwargs)

        unique_t = {"s_conc": (a_t, b_t)}
        with patch.object(torch, "stack", side_effect=_sync_stack):
            t1 = threading.Thread(
                target=sgmv._get_or_pack_sgmv_bank,
                args=(torch.device("cpu"), ["s_conc"], [("s_conc",)], unique_t),
            )
            t2 = threading.Thread(
                target=sgmv._get_or_pack_sgmv_bank,
                args=(torch.device("cpu"), ["s_conc"], [("s_conc",)], unique_t),
            )
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

        with sgmv._SGMV_PACKED_CACHE_LOCK:
            self.assertEqual(len(sgmv._SGMV_PACKED_CACHE), 1)
            only_entry_bytes = next(iter(sgmv._SGMV_PACKED_CACHE.values()))[0]
            self.assertEqual(sgmv._SGMV_PACKED_CACHE_BYTES, only_entry_bytes)
        sgmv.evict_skill_from_sgmv_packed_cache("s_conc")
        with sgmv._SGMV_PACKED_CACHE_LOCK:
            self.assertEqual(len(sgmv._SGMV_PACKED_CACHE), 0)
            self.assertEqual(sgmv._SGMV_PACKED_CACHE_BYTES, 0)

    # ------------------------------------------------------------------
    # 3. MW-E5 MaskedArray, deque/Sequence bool/IntEnum, exact_block_bill_bytes
    #    (W3-01-S06-F03, W3-01-S06-F05, W3-01-S06-F07)
    # ------------------------------------------------------------------
    def test_03_mwe5_masked_array_containers_and_block_bill_strictness(self) -> None:
        # MaskedArray group rejected
        m_grp = np.ma.array(
            np.array([[1.0, 999.0], [2.0, 3.0]], dtype=np.float32),
            mask=[[False, True], [False, False]],
        )
        with self.assertRaises(ValueError):
            mw_e5.mw_e5_hierarchical_merge_np([m_grp])
        with self.assertRaises(ValueError):
            mw_e5.mw_e5_hierarchical_merge_np(m_grp)

        # deque and custom Sequence containing bool / IntEnum rejected in BOTH SGMV & MW-E5
        for bad_container in (
            deque([True, 1]),
            _CustomSequence([_TestIntEnum.ONE, 2]),
            deque([[1, 2], [True, 4]]),
        ):
            with self.assertRaises(ValueError):
                sgmv.decode_exact_z_bits_np(bad_container)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                mw_e5.mw_e5_single_int64_frontier_reduce(bad_container)

        # exact_block_bill_bytes rejects bool, float, IntEnum, and duplicate block indices
        for bad_replay in (
            [True],
            [1.9],
            [_TestIntEnum.ONE],
            [(True, 10)],
            [(0, True)],
            [(0, 1.5)],
            [(_TestIntEnum.ONE, 10)],
            [(0, 10), (0, 10)],
        ):
            with self.assertRaises(ValueError):
                mw_e5.exact_block_bill_bytes(512, lanes=1, replay_blocks_shifts=bad_replay)  # type: ignore[arg-type]
        self.assertGreater(mw_e5.exact_block_bill_bytes(512, lanes=1, replay_blocks_shifts=[(0, 10), (1, 10)]), 0)

    # ------------------------------------------------------------------
    # 4. Audit Ledger External Anchor, POSIX Symlink, Windows O(1) Delta Cache & _guards
    #    (W3-04-S03-F01..F06)
    # ------------------------------------------------------------------
    def test_04_audit_ledger_external_anchor_symlink_delta_cache_and_guards(self) -> None:
        # 4a) Unanchored state.bin ahead of ExternalAnchorBackend when root_credential=None (W3-04-S03-F01)
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "wal_ext"
            anc = ea.ExternalMonotonicAnchor(witness_seed32=SEED_B, log_path=Path(td) / "anc.json")
            wal = audit_ledger.AtomicWALStore(wdir, external_anchor=anc)
            img1 = wal.encode_image(1, b"ep1")
            wal.commit_image(1, img1)
            self.assertFalse(wal.has_corrupt_state())
            self.assertEqual(wal.read_committed(), img1)

            # Forge an unanchored epoch-2 state.bin directly on disk while external anchor remains at epoch 1
            img2 = wal.encode_image(2, b"forged_unanchored_ep2")
            wal.state_path.write_bytes(img2)
            self.assertTrue(wal.has_corrupt_state())
            self.assertIsNone(wal.read_committed())
            img3 = wal.encode_image(3, b"ep3")
            with self.assertRaises(ValueError):
                wal.commit_image(3, img3)

        # 4b) POSIX symlink rejection on AtomicWALStore.__init__ (W3-04-S03-F03)
        with tempfile.TemporaryDirectory() as td:
            target_dir = Path(td) / "posix_wal"
            called_canon = []

            def _reject_symlink(p: Path) -> str:
                called_canon.append(p)
                raise ValueError("UNSAFE_WAL_DIR: symlink rejected")

            with patch.object(audit_ledger.os, "name", "posix"):
                with patch.object(audit_ledger, "_canonical_dir_key", side_effect=_reject_symlink):
                    with self.assertRaisesRegex(ValueError, "UNSAFE_WAL_DIR"):
                        _ = audit_ledger.AtomicWALStore(target_dir)
            self.assertEqual([p.as_posix() for p in called_canon], [target_dir.as_posix()])

        # 4c) Windows O(1) _delta_tail_cache hits across steady-state appends (W3-04-S03-F04)
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "wal_delta"
            wal = audit_ledger.AtomicWALStore(wdir)
            full_scans = 0
            orig_read = audit_ledger.AtomicWALStore._read_bytes_safe

            def _counted_read(cls, path, **kwargs):
                nonlocal full_scans
                if Path(path).name == "events.wal":
                    full_scans += 1
                return orig_read(path, **kwargs)

            with patch.object(audit_ledger.AtomicWALStore, "_read_bytes_safe", classmethod(_counted_read)):
                for i in range(1, 11):
                    wal.append_delta_frame(i, i, f"payload-{i}".encode("utf-8"))
            self.assertEqual(full_scans, 0, f"Expected 0 full-file rescans on 10 steady-state appends, got {full_scans}")

            # Verify in-place prefix tamper + utime STILL invalidates cache and fails closed!
            st_before = os.stat(wal.delta_path)
            raw_delta = bytearray(wal.delta_path.read_bytes())
            raw_delta[10] ^= 0xFF
            wal.delta_path.write_bytes(bytes(raw_delta))
            os.utime(wal.delta_path, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))
            with self.assertRaises(ValueError):
                wal.append_delta_frame(11, 11, b"payload-11")

        # 4d) Structured ndarray field-name TLV cap enforcement (W3-04-S03-F02)
        long_dt = np.dtype([(f"f{i}_" + "x" * 500, np.int8) for i in range(10)])
        s_arr = np.zeros((1,), dtype=long_dt)
        with self.assertRaises(ValueError):
            _guards.encode_typed_tlv(s_arr, max_output_bytes=1024)

        # 4e) require_finite_array pre-scan itemsize=8 when dtype=None (W3-04-S03-F06)
        with patch.object(np, "asarray", side_effect=AssertionError("np.asarray must not be reached on oversized list")):
            with self.assertRaises(ValueError):
                _guards.require_finite_array([[1.0] * 200], max_bytes=1024)

    # ------------------------------------------------------------------
    # 5. HF Wrapper Safety Veto, RCU Lock-Order, TTT Fence, Router CRDT, Data Plane
    #    (W3-04-S04-F01..F07)
    # ------------------------------------------------------------------
    def test_05_hf_wrapper_ttt_router_and_data_plane_hardening(self) -> None:
        # 5a) ContinualTTTSession passive-sync (update_cstar=False) failed excise keeps serving fenced (W3-04-S04-F03)
        cstar = audit_ledger.CStarTwoPhaseSemilattice()
        sess = continual_ttt.ContinualTTTSession(d_model=8, d_key=4, d_val=4, cstar=cstar, update_cstar=False)
        k_vec = np.ones(8, dtype=np.float64)
        self.assertTrue(sess.ingest_step(k_vec, k_vec, span_id="secret"))
        self.assertTrue(sess.ingest_step(k_vec * 2.0, k_vec, span_id="other"))
        with patch.object(sess.forest, "erase", side_effect=RuntimeError("injected erase fault")):
            with self.assertRaises(RuntimeError):
                sess.excise_span("secret")
        # Subsequent excision of another span MUST NOT lift the fence while "secret" remains un-erased!
        sess.excise_span("other")
        with self.assertRaises(RuntimeError):
            sess.serving_snapshot_bytes()
        # Retrying "secret" succeeds and cleanly lifts the fence
        sess.excise_span("secret")
        snap_bytes = sess.serving_snapshot_bytes()
        self.assertIsInstance(snap_bytes, bytes)

        # 5b) DualViewCStarRouter catches CRDT-derived role tombstones + bytes-backed _as_readonly_fp16 (W3-04-S04-F05/F06)
        ro16 = router._as_readonly_fp16(np.array([1.0, 2.0], dtype=np.float32))
        self.assertIsNotNone(ro16)
        with self.assertRaises(ValueError):
            ro16.setflags(write=True)  # type: ignore[union-attr]

        c1 = audit_ledger.CStarTwoPhaseSemilattice()
        c1.enroll("sk_a", role_key="role_crdt")
        c2 = audit_ledger.CStarTwoPhaseSemilattice()
        c2.excise("sk_a")
        joined = c1.join(c2)
        self.assertEqual(joined.tombstoned_roles, set())
        self.assertTrue(joined.is_role_tombstoned("role_crdt"))

        d_e, d_h = 8, 8
        rng = np.random.default_rng(7)
        e_tr = rng.standard_normal((12, d_e))
        h_tr = rng.standard_normal((12, d_h))
        slot = router.fit_dual_view_skill_slot("sk_b", e_tr, h_tr, role_key="role_crdt")
        rtr = router.DualViewCStarRouter(cstar=joined, dim_e=d_e)
        rtr.active_slots["sk_b"] = slot
        with rtr._lock:
            rtr._sync_cstar_locked()
        self.assertNotIn("sk_b", rtr.active_slots)
        dec = rtr.route_multilane(e_tr[0], h_tr[0], slots_override={"sk_b": slot})
        self.assertNotIn("sk_b", dec.active_content)

        # 5c) DeepCompiledSkillV2 bytes-backed immutable arrays (W3-04-S04-F06)
        sidecar = data_plane.Gated28LayerLoRASidecar(
            skill_id="sk_deep",
            d_in=4,
            d_out=4,
            num_layers=1,
            rank=2,
            seed=1,
        )
        compiled = data_plane.DeepCompiledSkillV2(
            skill_id="sk_deep",
            lane=router.SkillLane.CONTENT,
            role_key="role_deep",
            sidecar=sidecar,
            tilde_B_layers=(np.ones((4, 2), dtype=np.float64),),
            gate_fn=lambda _q: True,
            p4_norms=(1.0,),
        )
        with self.assertRaises(ValueError):
            compiled.tilde_B_layers[0].setflags(write=True)
        with self.assertRaises(ValueError):
            compiled.sidecar.layers[0].lora_A.setflags(write=True)
        with self.assertRaises(ValueError):
            compiled.sidecar.layers[0].lora_B.setflags(write=True)

        # 5d) CompressedSkillArtifact view isolation against .dtype/.shape mutation (W3-04-S04-F07)
        codec = data_plane.ImmutableClassWBasisCodec(
            epoch_id=0,
            B_E=np.eye(d_e, dtype=np.float64),
            B_H=np.eye(d_h, dtype=np.float64),
            g_safe=np.ones(d_h, dtype=np.float64),
            r_E=4,
            r_H=4,
        )
        slot_c = router.fit_dual_view_skill_slot("sk_comp", e_tr, h_tr, role_key="role_comp")
        head_c = data_plane.ConvexResidualHead(
            skill_id="sk_comp",
            verbalizer_indices=(0, 1),
            delta_w=np.zeros((2, d_h), dtype=np.float16),
            delta_b=np.zeros((2,), dtype=np.float16),
            selected_tag="BASE(0)",
            val_accuracy=1.0,
            val_ce_nats=0.0,
        )
        art = data_plane.compress_skill_artifact(slot_c, head_c, codec)
        dig_before = art.canonical_digest()
        v_mut = art.head_coeffs_q16
        v_mut.dtype = np.uint16
        v_mut.shape = (-1,)
        self.assertEqual(art.head_coeffs_q16.dtype, np.int16)
        self.assertEqual(art.canonical_digest(), dig_before)
        dec_slot, _dec_head = art.decode(codec)
        self.assertEqual(dec_slot.skill_id, "sk_comp")
        # Dataclass __dict__ unpacking compatibility preserved
        art_clone = data_plane.CompressedSkillArtifact(**{**art.__dict__})
        self.assertEqual(art_clone.canonical_digest(), dig_before)

        # 5e) PyTorch-backed hook checks: scalar safety_vetoed precedence (F01) & 1-D batch_safety_vetoed fail-closed (F04)
        try:
            import torch
        except ImportError:
            return

        # F01: _make_safety_lm_head_hook must enforce scalar_veto=True BEFORE raw_batch_veto
        backend_stub = object.__new__(hf_wrapper.HuggingFaceBackend)
        backend_stub._torch = torch
        backend_stub.tokenizer = None
        ctx_holder = {
            "safety_vetoed": True,
            "batch_safety_vetoed": [False, False],
            "refusal_logits": np.array([20.0, -20.0, -20.0, -20.0], dtype=np.float32),
        }
        backend_stub.get_active_hook_ctx = lambda: ctx_holder
        lm_hook = backend_stub._make_safety_lm_head_hook()
        base_logits = torch.tensor([[0.0, 5.0, 1.0, 0.0], [0.0, 1.0, 9.0, 0.0]], dtype=torch.float32)
        out_logits = lm_hook(None, (), base_logits)
        self.assertEqual(out_logits[0].tolist(), [20.0, -20.0, -20.0, -20.0])
        self.assertEqual(out_logits[1].tolist(), [20.0, -20.0, -20.0, -20.0])

        # F04: build_pure_torch_gesb_lora_hook rejects 1-D tensor with batch_safety_vetoed or batch_item_mask
        fr0 = data_plane.fit_frozen_classw_frame(rng.standard_normal((8, 4)), r_principal=2, tail_block_size=2)
        bank = data_plane.DeepCompositionalBankV2(
            frames=(fr0,),
            cstar=audit_ledger.CStarTwoPhaseSemilattice(),
        )
        bank.enroll_sidecar(sidecar, lane=router.SkillLane.CONTENT, role_key="role_deep")
        gesb_ctx = {"active_skill_ids": ("sk_deep",), "batch_safety_vetoed": [True]}
        gesb_hook = data_plane.build_pure_torch_gesb_lora_hook(0, bank, lambda: gesb_ctx)
        x_1d = torch.ones((4,), dtype=torch.float32)
        with self.assertRaises(ValueError):
            gesb_hook(None, (x_1d,), x_1d)
        gesb_ctx_m = {"active_skill_ids": ("sk_deep",), "batch_item_mask": [1.0]}
        gesb_hook_m = data_plane.build_pure_torch_gesb_lora_hook(0, bank, lambda: gesb_ctx_m)
        with self.assertRaises(ValueError):
            gesb_hook_m(None, (x_1d,), x_1d)

        # F02: OursGContinualEngine._execute_turn_hops NEVER acquires _write_lock via serve_state_sha256() while holding RCU guard
        src_hops = inspect.getsource(hf_wrapper.OursGContinualEngine._execute_turn_hops)
        acq_idx = src_hops.index("guard = self.rcu_pool.acquire_reader()")
        rel_idx = src_hops.index("self.rcu_pool.release_reader(guard)", acq_idx)
        pinned_body = src_hops[acq_idx:rel_idx]
        self.assertNotIn("self.serve_state_sha256()", pinned_body)
        self.assertNotIn("with self._write_lock:", pinned_body)

    # ------------------------------------------------------------------
    # 6. Silicon RCU Post-Wait Scrub Fence & Receipt Auditor Hardening
    #    (W3-04-S05-F01/F02, W3-06-S03-F01/F02/F03, W3-09-S03-F01, W3-10-S06-F01/F02/F03, W3-11-S02-F01/F02)
    # ------------------------------------------------------------------
    def test_06_silicon_rcu_scrub_fence_and_receipt_auditor_hardening(self) -> None:
        # 6a) ThreeSlotRCUPool post-wait _scrubbing_payloads fence (W3-04-S05-F01)
        buf0 = np.full((64,), 0x1111, dtype=np.uint64)
        buf1 = np.full((64,), 0x2222, dtype=np.uint64)
        buf2 = np.full((64,), 0x3333, dtype=np.uint64)
        pool = silicon.ThreeSlotRCUPool(buf0, n_slots=3, grace_wait_timeout_s=0.5)
        g0_acquired = threading.Event()
        release_g0 = threading.Event()

        def _reader0():
            g0 = pool.acquire_reader()
            g0_acquired.set()
            release_g0.wait(timeout=2.0)
            pool.release_reader(g0)

        rt = threading.Thread(target=_reader0)
        rt.start()
        self.assertTrue(g0_acquired.wait(timeout=2.0))

        pool.stage_and_commit(buf1)
        g1 = pool.acquire_reader()
        pool.stage_and_commit(buf2)

        scrub_started = threading.Event()
        allow_scrub_finish = threading.Event()
        orig_scrub = silicon.ThreeSlotRCUPool._canary_scrub_buffer

        def _slow_scrub(obj):
            if obj is buf0:
                scrub_started.set()
                allow_scrub_finish.wait(timeout=2.0)
            return orig_scrub(obj)

        commit_done = threading.Event()
        commit_err: list[Exception] = []

        def _writer():
            try:
                # Re-stage aliasing view of buf0 while all slots are initially occupied
                pool.stage_and_commit(buf0[:], wait_timeout_s=1.5)
            except Exception as exc:
                commit_err.append(exc)
            finally:
                commit_done.set()

        with patch.object(silicon.ThreeSlotRCUPool, "_canary_scrub_buffer", staticmethod(_slow_scrub)):
            wt = threading.Thread(target=_writer)
            wt.start()
            time.sleep(0.03)
            # Release g0 on its owning thread -> retires buf0 into _scrubbing_payloads and wakes writer
            release_g0.set()
            self.assertTrue(scrub_started.wait(timeout=2.0))
            # While buf0 is mid-scrub, writer MUST NOT have committed buf0[:] into ACTIVE!
            time.sleep(0.04)
            self.assertFalse(commit_done.is_set(), "Writer bypassed in-flight _scrubbing_payloads fence after wait!")
            allow_scrub_finish.set()
            rt.join(timeout=2.0)
            wt.join(timeout=2.0)

        pool.release_reader(g1)
        self.assertEqual(commit_err, [])
        self.assertTrue(commit_done.is_set())

        # 6b) Archived wave4_v2_receipt.json ("ENV_PROVIDED_ED25519") returns ACCEPT (W3-06-S03-F01 / W3-09-S03-F01)
        self.assertFalse(silicon._has_non_prod_mode_token("ENV_PROVIDED_ED25519", is_epistemic_tag=False))
        self.assertFalse(ra._is_non_prod_signing_mode("ENV_PROVIDED_ED25519"))
        w4_rec_path = ROOT / "benchmarks" / "wave4_v2_outputs" / "wave4_v2_receipt.json"
        w4_man_path = ROOT / "benchmarks" / "wave4_v2_outputs" / "wave4_v2_manifest.json"
        if w4_rec_path.is_file() and w4_man_path.is_file():
            w4_env = audit_ledger.loads_strict_json(w4_rec_path.read_bytes())
            w4_res = silicon.audit_signed_receipt_envelope(
                w4_env,
                manifest_path=w4_man_path,
                expected_public_key_hex="0fa7c895559e59384757ec236ac7231ede189ae2e1a7571b4eb3cbd5716e7ae1",
                require_live_gpu_anchors=True,
                require_complete_stages=True,
                require_kill_bars_passed=True,
                allow_dev_signing_mode=False,
            )
            self.assertEqual(w4_res["verdict"], "ACCEPT", f"wave4_v2_receipt failed: {w4_res['reason_codes']}")
            self.assertTrue(all(w4_res["checks"].values()))

        # 6c) _has_non_prod_mode_token fails closed on blank & non-string signing modes (W3-06-S03-F02)
        for bad_mode in ("", "   ", 0, False, 123, ["DEV_EPHEMERAL"], {"signing_mode": "DEV"}):
            self.assertTrue(
                silicon._has_non_prod_mode_token(bad_mode, is_epistemic_tag=False),
                f"Expected fail-closed True for bad signing_mode={bad_mode!r}",
            )
        self.assertFalse(silicon._has_non_prod_mode_token(None, is_epistemic_tag=False))

        # 6d) Signing-mode conflict across payload.environment_anchors & under allow_dev_signing_mode=True (W3-04-S05-F02)
        root = audit_ledger.RootCredential.from_seed(SEED_A)
        live_tree = silicon.compute_engine_source_tree_sha256()
        manifest = {"stages": ["stage1_probe"]}
        man_sha = audit_ledger.sha256_bytes(audit_ledger.canonical_json_bytes(manifest))

        def _make_signed_sr47(payload_overrides=None, env_overrides=None):
            payload = {
                "manifest_sha256": man_sha,
                "epistemic_tag": "OFFLINE_SELF_VERIFICATION_CPU",
                "environment_anchors": {
                    "python_version": "3.14.0",
                    "kernel_source_sha256": live_tree,
                    "engine_source_tree_sha256": live_tree,
                    "signing_key_mode": "ENV_ED25519",
                },
                "stage1_probe": {"status": "PASS", "all_kill_bars_passed": True},
                "tests": {
                    "c1": {
                        "status": "PASS",
                        "pinned_bitwise_mismatches": 0,
                        "control_failed": True,
                        "control_bitwise_mismatches": 7,
                    }
                },
            }
            if payload_overrides:
                payload.update(payload_overrides)
            p_sha = audit_ledger.sha256_bytes(audit_ledger.canonical_json_bytes(payload))
            env = {
                "canonical_payload_sha256": p_sha,
                "frozen_manifest": manifest,
                "root_id": root.root_id,
                "hmac_signature": root.sign_receipt_payload(p_sha),
                "ed25519_public_key_hex": root.ed25519_public_key_hex(),
                "ed25519_signature": root.sign_receipt_ed25519(p_sha),
                "payload": payload,
            }
            if env_overrides:
                env.update(env_overrides)
            return env, payload

        spoof_env, _ = _make_signed_sr47(env_overrides={"signing_key_mode": "HARDWARE_HSM"})
        r_sil = silicon.audit_signed_receipt_envelope(
            spoof_env, expected_manifest_sha=man_sha, root_credential=root, allow_embedded_manifest=True
        )
        self.assertEqual(r_sil["verdict"], "REJECT_ABSTAIN")
        self.assertIn("NEG_02_DEV_SIGNING_KEY_MODE_FORBIDDEN", r_sil["reason_codes"])

        r_v3 = ra.audit_v3_receipt_envelope(
            spoof_env, expected_manifest_sha=man_sha, root_credential=root, allow_embedded_manifest=True
        )
        self.assertEqual(r_v3["verdict"], "REJECT_ABSTAIN")
        self.assertFalse(r_v3["publishable"])
        self.assertIn("NEG_10_SIGNING_MODE_CONFLICT", r_v3["reason_codes"])

        # Direct conflict must still fail closed under allow_dev_signing_mode=True
        r_dev_conflict = silicon.audit_signed_receipt_envelope(
            spoof_env,
            expected_manifest_sha=man_sha,
            root_credential=root,
            allow_embedded_manifest=True,
            allow_dev_signing_mode=True,
        )
        self.assertEqual(r_dev_conflict["verdict"], "REJECT_ABSTAIN")

        # 6e) ABSTAIN_TOKEN / unmeasured epistemic tags, live anchors, and stage statuses (W3-10-S06-F01/F02/F03)
        for bad_tag in (
            ABSTAIN_TOKEN,
            "UNMEASURED_ABSTAIN",
            "UNMEASURED",
            "ABSTAIN",
            "UNKNOWN",
            "N/A",
            "TBD",
            "[DESIGN SPEC / UNMEASURED - ABSTAIN]",
        ):
            env_bad_tag, pay_bad_tag = _make_signed_sr47(payload_overrides={"epistemic_tag": bad_tag})
            r_raw = silicon.audit_silicon_receipt(pay_bad_tag, man_sha)
            self.assertEqual(r_raw["verdict"], "REJECT_ABSTAIN", f"raw accepted bad epistemic_tag={bad_tag!r}")
            r_env_allow = silicon.audit_signed_receipt_envelope(
                env_bad_tag,
                expected_manifest_sha=man_sha,
                root_credential=root,
                allow_embedded_manifest=True,
                allow_dev_signing_mode=True,
            )
            self.assertEqual(r_env_allow["verdict"], "REJECT_ABSTAIN", f"env accepted bad epistemic_tag={bad_tag!r}")

        # Direct audit_silicon_receipt rejects MOCK / DEV_CPU by default
        _, pay_mock = _make_signed_sr47(payload_overrides={"epistemic_tag": "MOCK_CPU"})
        self.assertEqual(silicon.audit_silicon_receipt(pay_mock, man_sha)["verdict"], "REJECT_ABSTAIN")

        # Live anchor strings reject abstain variants
        for bad_anchor in (
            ABSTAIN_TOKEN,
            "[unmeasured - abstain]",
            "UNMEASURED_ABSTAIN",
            "ABSTAIN",
            "[DESIGN SPEC / UNMEASURED - ABSTAIN]",
            "n/a",
        ):
            self.assertFalse(silicon._is_valid_live_anchor_str(bad_anchor), f"accepted anchor {bad_anchor!r}")

        # Benchmark envelope: hardware.python=ABSTAIN_TOKEN rejected even with valid compute_capability/vram_gb,
        # ed25519_verified_offline=False & signature_scheme="rsa" clear NEG_06/ed25519_verified/signature_verified (W3-06-S03-F03),
        # and whitespace/lowercase ABSTAIN stage statuses trigger NEG_07 (W3-10-S06-F03)!
        def _make_signed_bench(payload_overrides=None, env_overrides=None):
            b_pay = {
                "schema": "jubilee_v4_core_gems_receipt_v1",
                "manifest_sha256": man_sha,
                "engine_source_tree_sha256": live_tree,
                "epistemic_tag": "EMPIRICAL_ON_SILICON_A100",
                "hardware": {
                    "gpu_name": "NVIDIA A100-SXM4-80GB",
                    "cuda": "12.4",
                    "torch": "2.6.0",
                    "python": "3.11.9",
                    "compute_capability": [8, 0],
                    "vram_gb": 80.0,
                },
                "stages": {"stage1_probe": {"status": "PASS", "all_kill_bars_passed": True}},
                "all_stages_passed": True,
            }
            if payload_overrides:
                b_pay.update(payload_overrides)
            p_bytes = audit_ledger.canonical_json_bytes(b_pay)
            p_sha = audit_ledger.sha256_bytes(p_bytes)
            sig = ed25519_sign(SEED_A, silicon.benchmark_envelope_signing_bytes("jubilee_v4_signed_envelope_v1", p_bytes))
            b_env = {
                "schema": "jubilee_v4_signed_envelope_v1",
                "signing_mode": "ENV_PROVIDED",
                "signature_domain": "jubilee_benchmark_envelope:v2",
                "canonical_payload_sha256": p_sha,
                "frozen_manifest": manifest,
                "ed25519_public_key_hex": ed25519_public_key(SEED_A).hex(),
                "ed25519_signature_hex": sig.hex(),
                "ed25519_verified_offline": True,
                "signature_scheme": "ed25519",
                "payload": b_pay,
            }
            if env_overrides:
                b_env.update(env_overrides)
            return b_env

        pk_a_hex = ed25519_public_key(SEED_A).hex()
        b_clean = _make_signed_bench()
        r_b_clean = silicon.audit_signed_receipt_envelope(
            b_clean,
            expected_manifest_sha=man_sha,
            expected_public_key_hex=pk_a_hex,
            require_live_gpu_anchors=True,
            require_complete_stages=True,
            require_kill_bars_passed=True,
            allow_embedded_manifest=True,
        )
        self.assertEqual(r_b_clean["verdict"], "ACCEPT")

        # W3-06-S04-F01: outer version mismatch/blank fails closed
        b_bad_ver = _make_signed_bench(payload_overrides={"version": "4.0.0"}, env_overrides={"version": "10.0.0"})
        r_bad_ver = silicon.audit_signed_receipt_envelope(
            b_bad_ver, expected_manifest_sha=man_sha, expected_public_key_hex=pk_a_hex, allow_embedded_manifest=True
        )
        self.assertEqual(r_bad_ver["verdict"], "REJECT_ABSTAIN")
        self.assertIn("NEG_00_MIXED_RECEIPT_SCHEMA", r_bad_ver["reason_codes"])

        # W3-06-S04-F02: missing signing_mode & expected_signing_mode pinning fail closed
        b_no_sm = dict(b_clean)
        b_no_sm.pop("signing_mode", None)
        r_no_sm = silicon.audit_signed_receipt_envelope(
            b_no_sm, expected_manifest_sha=man_sha, expected_public_key_hex=pk_a_hex, allow_embedded_manifest=True
        )
        self.assertEqual(r_no_sm["verdict"], "REJECT_ABSTAIN")
        r_wrong_sm = silicon.audit_signed_receipt_envelope(
            b_clean,
            expected_manifest_sha=man_sha,
            expected_public_key_hex=pk_a_hex,
            allow_embedded_manifest=True,
            expected_signing_mode="HSM_DEVICE_KMS",
        )
        self.assertEqual(r_wrong_sm["verdict"], "REJECT_ABSTAIN")

        # W3-06-S04-F03: unknown signature_domain & non-string schema_version fail closed
        b_bad_dom = _make_signed_bench(env_overrides={"signature_domain": "jubilee_benchmark_envelope:v2 "})
        r_bad_dom = silicon.audit_signed_receipt_envelope(
            b_bad_dom, expected_manifest_sha=man_sha, expected_public_key_hex=pk_a_hex, allow_embedded_manifest=True
        )
        self.assertEqual(r_bad_dom["verdict"], "REJECT_ABSTAIN")
        b_bad_sv = _make_signed_bench(env_overrides={"schema_version": 123})
        r_bad_sv = silicon.audit_signed_receipt_envelope(
            b_bad_sv, expected_manifest_sha=man_sha, expected_public_key_hex=pk_a_hex, allow_embedded_manifest=True
        )
        self.assertEqual(r_bad_sv["verdict"], "REJECT_ABSTAIN")

        b_py_abstain = _make_signed_bench(
            payload_overrides={
                "hardware": {
                    "gpu_name": "NVIDIA A100-SXM4-80GB",
                    "cuda": "12.4",
                    "torch": "2.6.0",
                    "python": ABSTAIN_TOKEN,
                    "compute_capability": [8, 0],
                    "vram_gb": 80.0,
                }
            }
        )
        r_b_py = silicon.audit_signed_receipt_envelope(
            b_py_abstain,
            expected_manifest_sha=man_sha,
            expected_public_key_hex=pk_a_hex,
            require_live_gpu_anchors=True,
            allow_embedded_manifest=True,
        )
        self.assertEqual(r_b_py["verdict"], "REJECT_ABSTAIN")

        for env_ovr in ({"ed25519_verified_offline": False}, {"signature_scheme": "rsa"}):
            b_bad_meta = _make_signed_bench(env_overrides=env_ovr)
            r_bm = silicon.audit_signed_receipt_envelope(
                b_bad_meta,
                expected_manifest_sha=man_sha,
                expected_public_key_hex=pk_a_hex,
                allow_embedded_manifest=True,
            )
            self.assertEqual(r_bm["verdict"], "REJECT_ABSTAIN")
            self.assertFalse(r_bm["checks"]["NEG_06_envelope_digest_and_signature"])
            self.assertFalse(r_bm["ed25519_verified"])
            self.assertFalse(r_bm["signature_verified"])

        # Whitespace/lowercase ABSTAIN stage statuses -> skipped + NEG_07 failure in BOTH SR-47 & benchmark
        for st_var in (" [UNMEASURED - ABSTAIN] ", "[unmeasured - abstain]", "[DESIGN SPEC / UNMEASURED - ABSTAIN]"):
            _, p_st = _make_signed_sr47(payload_overrides={"stage1_probe": {"status": st_var}})
            r_st = silicon.audit_silicon_receipt(p_st, man_sha, expected_stages=["stage1_probe"], require_complete_stages=True)
            self.assertEqual(r_st["verdict"], "REJECT_ABSTAIN")
            self.assertIn("stage1_probe", r_st["scientific_summary"]["skipped_stages"])
            self.assertFalse(r_st["scientific_summary"]["all_manifest_stages_complete"])

            b_st = _make_signed_bench(payload_overrides={"stages": {"stage1_probe": {"status": st_var}}})
            r_bst = silicon.audit_signed_receipt_envelope(
                b_st,
                expected_manifest_sha=man_sha,
                expected_public_key_hex=pk_a_hex,
                require_complete_stages=True,
                allow_embedded_manifest=True,
            )
            self.assertEqual(r_bst["verdict"], "REJECT_ABSTAIN")
            self.assertIn("stage1_probe", r_bst["scientific_summary"]["skipped_stages"])
            self.assertFalse(r_bst["scientific_summary"]["all_manifest_stages_complete"])

        # 6f) SIGKILL harness default delay >= 40.0 ms & checks events.wal.tmp* (W3-11-S02-F01/F02)
        sig_c6 = inspect.signature(silicon.run_sigkill_wal_crash_harness)
        self.assertGreaterEqual(float(sig_c6.parameters["max_kill_delay_ms"].default), 40.0)
        src_c6 = inspect.getsource(silicon.run_sigkill_wal_crash_harness)
        self.assertIn("events.wal.tmp*", src_c6)

    # ------------------------------------------------------------------
    # 7. Jubilee Loom v1.0 & LoomGuardedMemory Hardening
    #    (W3-05-S02-F01/F02/F03, W3-06-S07-F02/F03)
    # ------------------------------------------------------------------
    def test_07_loom_v1_and_loom_gate_hardening(self) -> None:
        loom = JubileeLoom()
        good_ev = dict(kind="sheaf", tables=[[1, 0, 0, 1]] * 3)
        bad_ev = dict(kind="sheaf", tables=[(0, 1, 1, 0)] * 3)

        # 7a) loom_v1._budget supports valid q >= 2^29 without premature max_trials bit-cap error (W3-05-S02-F02)
        res_big_q = loom.check_reactive_and_strategic(0, 0, leakage=(1, 10**9), epsilon=(1, 100))
        self.assertEqual(res_big_q.minimum_trials, 7)

        # 7b) Non-atomic _finalize_admission fixed: GDPR-erased store key & clock-skew store never split/brick guard (W3-05-S02-F01)
        st_gdpr = BitemporalSupersessionStore()
        st_gdpr.excise_key_range("erased_k", tx_time_cutoff=100, gdpr_erasure=True)
        g_nonwal = LoomGuardedMemory(loom=loom, signing_key=SEED_A, store=st_gdpr)
        with self.assertRaises(RuntimeError):
            g_nonwal.admit_claim("c1", "s1", "erased_k", "v1", good_ev)
        self.assertNotIn("c1", g_nonwal.memory.active_ids)
        # Subsequent valid admission must NOT fail with UNGUARDED_MUTATION_DETECTED!
        r_ok = g_nonwal.admit_claim("c2", "s1", "clean_k", "v2", good_ev)
        self.assertEqual(r_ok.status, loom_gate.POINT)

        st_skew = BitemporalSupersessionStore(max_valid_time=0)
        g_skew = LoomGuardedMemory(loom=loom, signing_key=SEED_A, store=st_skew)
        with self.assertRaises(ValueError):
            g_skew.admit_claim("c_skew", "s1", "k1", "v1", good_ev)
        self.assertNotIn("c_skew", g_skew.memory.active_ids)
        # Verify guard integrity check passes without UNGUARDED_MUTATION_DETECTED
        with g_skew._lock:
            g_skew._verify_no_unguarded_mutation_locked()

        # Also verify WAL-backed guard rollback on store failure
        with tempfile.TemporaryDirectory() as td:
            wal_d = Path(td) / "loom_wal_atom"
            st_wal_skew = BitemporalSupersessionStore(max_valid_time=0)
            g_wal = LoomGuardedMemory(loom=loom, signing_key=SEED_A, store=st_wal_skew, wal_dir=wal_d)
            with self.assertRaises(ValueError):
                g_wal.admit_claim("cw1", "s1", "k1", "v1", good_ev)
            self.assertNotIn("cw1", g_wal.memory.active_ids)
            with g_wal._lock:
                g_wal._verify_no_unguarded_mutation_locked()

        # 7c) Fail-closed region_id / cone_mask pinning when recovering an unbound WAL (W3-05-S02-F03)
        with tempfile.TemporaryDirectory() as td:
            wal_d = Path(td) / "unbound_wal"
            g_ub = LoomGuardedMemory(loom=loom, signing_key=SEED_A, wal_dir=wal_d)
            g_ub.admit_claim("u1", "s1", "k1", "v1", good_ev)
            with self.assertRaisesRegex(RuntimeError, "region_id"):
                LoomGuardedMemory.recover(wal_d, SEED_A, loom=loom, region_id="prod-us-east-1")
            with self.assertRaisesRegex(RuntimeError, "cone_mask"):
                LoomGuardedMemory.recover(wal_d, SEED_A, loom=loom, cone_mask=7)
            # Legacy unbound recovery (None, None) still succeeds
            g_rec = LoomGuardedMemory.recover(wal_d, SEED_A, loom=loom)
            self.assertIn("u1", g_rec.memory.active_ids)

        # 7d) Cross-ISA verify_deletion_bundle on linux_x86_64, linux_aarch64, and darwin/arm64 (W3-06-S07-F02)
        g_xisa = LoomGuardedMemory(loom=loom, signing_key=SEED_A)
        g_xisa.admit_claim("x1", "bad_s", "k1", "v1", good_ev)
        g_xisa.admit_claim("x2", "bad_s", "k2", "v2", bad_ev)
        bundle = g_xisa.excise_tainted_source("bad_s")
        self.assertIn("platform_key", bundle)
        for sim_plat in ("win_x64", "linux_x86_64", "linux_aarch64"):
            with patch.object(loom_v1, "current_platform_key", return_value=sim_plat):
                with patch.object(loom_gate, "current_platform_key", return_value=sim_plat):
                    self.assertTrue(verify_deletion_bundle(bundle, g_xisa.public_key))
        with patch.object(loom_v1, "current_platform_key", side_effect=RuntimeError("Unsupported Loom platform: darwin/arm64")):
            with patch.object(loom_gate, "current_platform_key", side_effect=RuntimeError("Unsupported Loom platform: darwin/arm64")):
                self.assertTrue(verify_deletion_bundle(bundle, g_xisa.public_key))

        # Archived legacy Federal Demo deletion bundle (if present on disk) verifies across ALL ISAs + darwin/arm64
        fed_rec_path = ROOT / "benchmarks" / "loom_v1_integration" / "LOOM_V1_FEDERAL_DEMO_RECEIPT.json"
        if fed_rec_path.is_file():
            fed_doc = json.loads(fed_rec_path.read_text(encoding="utf-8"))
            fed_del = fed_doc["payload"]["grid"]["deletion"]
            fed_pk = bytes.fromhex(fed_del["public_key"])
            for sim_plat in ("win_x64", "linux_x86_64", "linux_aarch64"):
                with patch.object(loom_v1, "current_platform_key", return_value=sim_plat):
                    with patch.object(loom_gate, "current_platform_key", return_value=sim_plat):
                        self.assertTrue(verify_deletion_bundle(fed_del, fed_pk))
            with patch.object(loom_v1, "current_platform_key", side_effect=RuntimeError("Unsupported Loom platform: darwin/arm64")):
                with patch.object(loom_gate, "current_platform_key", side_effect=RuntimeError("Unsupported Loom platform: darwin/arm64")):
                    self.assertTrue(verify_deletion_bundle(fed_del, fed_pk))

        # 7e) Untampered shipped Linux .so / _arm64.so pass SHA-256 verification on Windows via O_BINARY (W3-06-S07-F03)
        for plat, suffix in (("linux_x86_64", ".so"), ("linux_aarch64", "_arm64.so")):
            for name in PLATFORM_PINS[plat]:
                with patch("ctypes.CDLL") as cdll_mock:
                    loom_v1._load(BINS, name, platform_key=plat)
                    cdll_mock.assert_called_once()

    # ------------------------------------------------------------------
    # 8. ARGUS CRDT Derived Dead Roles, CHORD Signed Zero & Kleisli Cache Cap
    #    (W3-05-S03-F01, W3-05-S03-F02, W3-05-S07-F05)
    # ------------------------------------------------------------------
    def test_08_argus_crdt_roles_chord_signed_zero_and_kleisli_cache_cap(self) -> None:
        # 8a) 2-replica preemptive-excise CRDT join blocks case/homoglyph shadowing in IntegerHybridMemory & ArgusRouter
        c1 = audit_ledger.CStarTwoPhaseSemilattice()
        c1.enroll("skill_a", role_key="role:secret")
        c2 = audit_ledger.CStarTwoPhaseSemilattice()
        c2.excise("skill_a")
        joined2 = c1.join(c2)
        self.assertEqual(joined2.tombstoned_roles, set())
        self.assertTrue(joined2.is_role_tombstoned("role:secret"))

        mem = ir.IntegerHybridMemory(dim_e=4, cstar=joined2)
        self.assertFalse(mem.enroll_fact("skill_alias1", "alpha beta", role_key="ROLE:SECRET"))
        self.assertFalse(mem.enroll_fact("skill_alias2", "gamma delta", role_key="r\u043ele:secret"))

        rtr = ir.TwoStageKeyHashArgusRouter(dim_e=4, cstar=joined2)
        cent = np.array([1000, 0, 0, 0], dtype=np.int64)
        self.assertFalse(rtr.enroll_skill("skill_alias1", cent, role_key="ROLE:SECRET"))
        self.assertFalse(rtr.enroll_skill("skill_alias2", cent, role_key="r\u043ele:secret"))

        # 3-replica role-race + winner preemptive excision tombstones centroid/keyhash
        r1 = audit_ledger.CStarTwoPhaseSemilattice()
        r2 = audit_ledger.CStarTwoPhaseSemilattice()
        r2.enroll("skill_a", role_key="role:secret")
        r3 = audit_ledger.CStarTwoPhaseSemilattice()
        r3.excise("skill_a")
        rtr3 = ir.TwoStageKeyHashArgusRouter(dim_e=4, cstar=r1)
        self.assertTrue(rtr3.enroll_skill("skill_z", cent, role_key="role:secret", query_keys=["k_secret"]))
        j3 = r1.join(r2).join(r3)
        rtr3.cstar = j3
        self.assertFalse(rtr3.enroll_skill("skill_new", cent, role_key="ROLE:SECRET", query_keys=["k_secret"]))

        # 8b) CHORD signed-zero canonicalization in make_epoch0_public_basis & FixedAnchorChordIndex (W3-05-S03-F02)
        anchors = np.array([[1.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        basis, poles = chord_index.make_epoch0_public_basis(anchors, n_poles=4, subspace_dim=4, seed=1)
        neg_zero_mask = (basis == 0.0) & np.signbit(basis)
        self.assertFalse(bool(np.any(neg_zero_mask)))

        b_pos = np.eye(4, dtype=np.float64)
        b_neg = b_pos.copy()
        b_neg[0, 1] = -0.0
        idx_pos = chord_index.FixedAnchorChordIndex(4, basis=b_pos, poles=poles, use_native_c99=False)
        idx_neg = chord_index.FixedAnchorChordIndex(4, basis=b_neg, poles=poles, use_native_c99=False)
        self.assertEqual(idx_pos.canonical_digest(), idx_neg.canonical_digest())

        # 8c) KleisliMultiHopEngine._reconcile_cache_for_excised enforces max_trace_cache_size (W3-05-S07-F05)
        eng = kleisli.KleisliMultiHopEngine(max_trace_cache_size=2)
        eng.enroll(kleisli.HopSkill("s1", 1, lambda s: s == "a", lambda _s: 1.0, lambda _s: "b"))
        eng.enroll(kleisli.HopSkill("s2", 2, lambda s: s == "b", lambda _s: 1.0, lambda _s: "c"))
        eng.enroll(kleisli.HopSkill("s3", 3, lambda s: s == "x", lambda _s: 1.0, lambda _s: "y"))
        eng.run_chain("a", fuel=4, use_cache=True)
        eng.run_chain("x", fuel=4, use_cache=True)

        orig_run_from = eng._run_from
        injected = [False]

        def _concurrent_run_from(*args, **kwargs):
            res = orig_run_from(*args, **kwargs)
            if not injected[0]:
                injected[0] = True
                # Simulate concurrent run_chain populating cache to capacity during unlocked replay
                eng.run_chain("z1", fuel=2, use_cache=True)
                eng.run_chain("z2", fuel=2, use_cache=True)
            return res

        with patch.object(eng, "_run_from", side_effect=_concurrent_run_from):
            eng.hot_excise("s2")
        self.assertLessEqual(len(eng.trace_cache), 2)

    # ------------------------------------------------------------------
    # 9. CLI Empty-String Flags, Conflicting Root Seed & Same-Path Verify
    #    (W3-09-S04-F01, W3-09-S04-F02, W3-09-S04-F03)
    # ------------------------------------------------------------------
    def test_09_cli_empty_flags_conflicting_root_seed_and_same_path_verify(self) -> None:
        # 9a) All 7 empty-string audit flags without --receipt fail closed (rc=2, NEG_00_MISSING_RECEIPT_ARGUMENT)
        for flag in (
            "--manifest",
            "--expected-manifest-sha",
            "--root-seed",
            "--root-seed-env",
            "--root-id",
            "--public-key-hex",
            "--expected-script-sha",
        ):
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc = jcli.main(["audit", flag, ""])
            self.assertEqual(rc, 2, f"Expected exit 2 for `audit {flag} ''`, got {rc}")
            doc = json.loads(out_buf.getvalue())
            self.assertIn("NEG_00_MISSING_RECEIPT_ARGUMENT", doc["reason_codes"])

        # 9b) With valid receipt, empty security flags fail closed (NEG_00_INVALID_FLAG_VALUE) and
        #     simultaneous --root-seed + --root-seed-env emits stderr warning & fails closed (NEG_06_CONFLICTING_ROOT_SEED_ARGS)
        with tempfile.TemporaryDirectory() as td:
            rec_path = Path(td) / "rec.json"
            man_path = Path(td) / "man.json"
            out_v, err_v = io.StringIO(), io.StringIO()
            with redirect_stdout(out_v), redirect_stderr(err_v):
                rc_v = jcli.main(["verify", "--seed", "7", "--out", str(rec_path), "--manifest-out", str(man_path)])
            self.assertEqual(rc_v, 0)

            for flag in (
                "--manifest",
                "--expected-manifest-sha",
                "--root-seed",
                "--root-seed-env",
                "--root-id",
                "--public-key-hex",
                "--expected-script-sha",
            ):
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    rc = jcli.main(["audit", "--receipt", str(rec_path), flag, ""])
                self.assertEqual(rc, 1, f"Expected exit 1 for empty {flag}, got {rc}")
                doc = json.loads(out_buf.getvalue())
                self.assertIn("NEG_00_INVALID_FLAG_VALUE", doc["reason_codes"])

            with patch.dict(os.environ, {"JUBILEE_TEST_W3_SEED": "jubilee_verify_root_7"}):
                out_c, err_c = io.StringIO(), io.StringIO()
                with redirect_stdout(out_c), redirect_stderr(err_c):
                    rc_c = jcli.main([
                        "audit",
                        "--receipt", str(rec_path),
                        "--manifest", str(man_path),
                        "--root-seed-env", "JUBILEE_TEST_W3_SEED",
                        "--root-seed", "CONFLICTING_WRONG_SECRET",
                    ])
                self.assertEqual(rc_c, 1)
                self.assertIn("exposes secret material in process argv", err_c.getvalue())
                self.assertIn("NEG_06_CONFLICTING_ROOT_SEED_ARGS", json.loads(out_c.getvalue())["reason_codes"])

            # 9c) verify --out "" / --manifest-out "" and same-path --out == --manifest-out fail closed
            for bad_verify_argv in (
                ["verify", "--seed", "7", "--out", ""],
                ["verify", "--seed", "7", "--manifest-out", ""],
                ["verify", "--seed", "7", "--out", str(Path(td) / "same.json"), "--manifest-out", str(Path(td) / "same.json")],
            ):
                out_b, err_b = io.StringIO(), io.StringIO()
                with redirect_stdout(out_b), redirect_stderr(err_b):
                    rc_b = jcli.main(bad_verify_argv)
                self.assertEqual(rc_b, 1, f"Expected exit 1 for {bad_verify_argv}, got {rc_b}")
            self.assertFalse((Path(td) / "same.json").exists())

    # ------------------------------------------------------------------
    # 10. PorticoCell & Sparse RBA Mutation-Kill Coverage (W3-05-S04-F01..F06)
    # ------------------------------------------------------------------
    def test_10_portico_cell_and_sparse_rba_mutation_kill_coverage(self) -> None:
        pub = ed25519_public_key(SEED_A)
        sign = lambda msg: ed25519_sign(SEED_A, msg)
        policy = pc.Policy(b"P" * 16, b"Q" * 32, 2, radius=1 << 20)
        cell = pc.PorticoCell(policy)

        # F01: View.lookup() Byzantine quorum >= T + B (5)
        f_1 = pc.Fact(b"\x01" * 16, "k1", "ans1", (30000, 0), 0b0000001, False)
        f_4 = pc.Fact(b"\x02" * 16, "k4", "ans4", (30000, 0), 0b0001111, False)
        f_5 = pc.Fact(b"\x03" * 16, "k5", "ans5", (30000, 0), 0b0011111, False)
        cell.enroll_fact(f_1)
        cell.enroll_fact(f_4)
        cell.enroll_fact(f_5)
        snap = cell.snapshot()
        self.assertIsNone(snap.lookup(f_1.key))
        self.assertIsNone(snap.lookup(f_4.key))
        self.assertEqual(snap.lookup(f_5.key), "ans5")

        # F02: PorticoCell.hot_excise() rejects re-entrant sign callback modifying cell
        f_extra = pc.Fact(b"\x04" * 16, "k_extra", "ans_extra", (30000, 0), 0b0011111, False)

        def _reentrant_sign(msg: bytes) -> bytes:
            cell.enroll_fact(f_extra)
            return sign(msg)

        with self.assertRaises(ValueError):
            cell.hot_excise(f_5.key, _reentrant_sign, pub)
        snap_after = cell.snapshot()
        self.assertEqual(snap_after.lookup(f_5.key), "ans5")
        self.assertEqual(snap_after.lookup(f_extra.key), "ans_extra")

        # F03: PackedView.retrieve() exact GAP + 2*radius & TAU + radius boundary parity with View.retrieve()
        p_bound = pc.Policy(b"R" * 16, b"S" * 32, 2, radius=1 << 20)
        c_eq = pc.PorticoCell(p_bound)
        c_eq.enroll_fact(pc.Fact(b"\x10" * 16, "hi", "HI", (30000, 0), 0b0011111, True))
        c_eq.enroll_fact(pc.Fact(b"\x11" * 16, "lo", "LO", (29808, 0), 0b0011111, True))
        v_eq = c_eq.snapshot()
        pv_eq = pc.PackedView(v_eq)
        self.assertIsNone(v_eq.retrieve("q", (32767, 0)))
        self.assertIsNone(pv_eq.retrieve("q", (32767, 0)))

        c_hi = pc.PorticoCell(p_bound)
        c_hi.enroll_fact(pc.Fact(b"\x12" * 16, "hi", "HI", (30000, 0), 0b0011111, True))
        c_hi.enroll_fact(pc.Fact(b"\x13" * 16, "lo", "LO", (29807, 0), 0b0011111, True))
        v_hi = c_hi.snapshot()
        pv_hi = pc.PackedView(v_hi)
        self.assertEqual(v_hi.retrieve("q", (32767, 0)), "HI")
        self.assertEqual(pv_hi.retrieve("q", (32767, 0)), "HI")

        # TAU + radius exact boundary
        # score = v[0] * 32767; TAU = 32767 * 32767 // 4 (~2.684e8) -> pick threshold right below vs above TAU + radius
        tau_r = pc.TAU + p_bound.radius
        vx_below = (tau_r - 1) // 32767
        vx_above = (tau_r // 32767) + 1
        c_tau_lo = pc.PorticoCell(p_bound)
        c_tau_lo.enroll_fact(pc.Fact(b"\x14" * 16, "t", "T", (vx_below, 0), 0b0011111, True))
        self.assertIsNone(c_tau_lo.snapshot().retrieve("q", (32767, 0)))
        self.assertIsNone(pc.PackedView(c_tau_lo.snapshot()).retrieve("q", (32767, 0)))
        c_tau_hi = pc.PorticoCell(p_bound)
        c_tau_hi.enroll_fact(pc.Fact(b"\x15" * 16, "t", "T", (vx_above, 0), 0b0011111, True))
        self.assertEqual(c_tau_hi.snapshot().retrieve("q", (32767, 0)), "T")
        self.assertEqual(pc.PackedView(c_tau_hi.snapshot()).retrieve("q", (32767, 0)), "T")

        # F04: portico_cell.verify() rejects validly signed dual-tree receipt with non-consecutive seq jump (+5)
        c_seq = pc.PorticoCell(p_bound)
        f_seq = pc.Fact(b"\x20" * 16, "seq_k", "seq_v", (30000, 0), 0b0011111, False)
        c_seq.enroll_fact(f_seq)
        old_h = c_seq.audit_head()
        val_comm = pc.prepare(p_bound, f_seq).commitment
        from jubilee_ai.splice_radix import build_dual_tree_deletion_proof
        env_jump, _new_lt, _new_dt = build_dual_tree_deletion_proof(
            config_digest=c_seq._tree_cfg_digest,
            seq=old_h.seq + 5,
            old_live_tree=c_seq._state.live_tree,
            old_dead_tree=c_seq._state.dead_tree,
            key_int=pc.portico_splice_key(f_seq.key),
            signer=sign,
            public_key=pub,
            domain_tag=pc.PORTICO_SPLICE_DOMAIN_TAG,
            blocked_value=pc.PORTICO_BLOCKED_VALUE,
        )
        new_h_jump = pc.Head(old_h.seq + 5, env_jump.new_live_root, env_jump.new_dead_root)
        self.assertFalse(pc.verify(p_bound, old_h, new_h_jump, f_seq.key, val_comm, pub, env_jump.to_bytes()))

        # F05: sparse_rba closed-row signed-zero tie-break (-0.0 vs +0.0 selects index 0)
        closed_row = sparse_rba.RBARow(
            items=(
                (0, sparse_rba.RBAEdge(dst=0, z=0, need=0)),
                (1, sparse_rba.RBAEdge(dst=0, z=0, need=0)),
            ),
            other=sparse_rba.RBAEdge(dst=0, z=0, need=sparse_rba.RBA_INF),
        )
        winner, _nxt = sparse_rba.rba_select(closed_row, 1, np.array([-0.0, 0.0], dtype=np.float32))
        self.assertEqual(winner, 0)

        # F06: sparse_rba rejects NaN and out-of-range float(2**50) at blocked AND non-winning open-gap indices
        bank_rba = sparse_rba.SparseExactBank(6, 5)
        self.assertTrue(
            bank_rba.enroll(
                sparse_rba.RBAPolicy(
                    "block_tok0",
                    "S",
                    (sparse_rba.RBAState(0, True, ((0, -1),)),),
                )
            )
        )
        sess_rba = bank_rba.start(sparse_rba.RBAContext("T"), 4)
        for bad_val in (np.float32("nan"), np.float32(2**50)):
            # At blocked index 0
            b_blocked = np.array([bad_val, 5.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)
            with self.assertRaises(sparse_rba.RBARefuse):
                sess_rba.step(b_blocked)
            # At non-winning open-gap index 3 (index 1 has larger finite logit)
            b_nonwin = np.array([0.0, 10.0, 1.0, bad_val, 1.0, 0.0], dtype=np.float32)
            with self.assertRaises(sparse_rba.RBARefuse):
                sess_rba.step(b_nonwin)

    # ------------------------------------------------------------------
    # 11. AST Zero-Assert & Exact-Integer Purity Gate
    # ------------------------------------------------------------------
    def test_11_ast_zero_assert_and_exact_integer_purity(self) -> None:
        check_files = [
            PKG / "audit_ledger.py",
            PKG / "_guards.py",
            PKG / "router.py",
            PKG / "data_plane.py",
            PKG / "continual_ttt.py",
            PKG / "hf_wrapper.py",
            PKG / "silicon.py",
            PKG / "receipt_auditor_v3.py",
            PKG / "cli.py",
            PKG / "loom_v1.py",
            PKG / "loom_gate.py",
            PKG / "loom_adapters.py",
            PKG / "integer_retrieval.py",
            PKG / "chord_index.py",
            PKG / "sgmv_exact_z_triton.py",
            PKG / "mw_e5.py",
            PKG / "kleisli.py",
            Path(__file__).resolve(),
        ]
        for fp in check_files:
            tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"assert found in {fp.name}: {asserts}")

        for int_fp in (PKG / "loom_v1.py", PKG / "loom_gate.py", PKG / "loom_adapters.py", PKG / "integer_retrieval.py"):
            tree = ast.parse(int_fp.read_text(encoding="utf-8"), filename=str(int_fp))
            for n in ast.walk(tree):
                self.assertNotIsInstance(n, ast.Div, f"true-division found in {int_fp.name}")
                self.assertFalse(isinstance(n, ast.Constant) and isinstance(n.value, float), f"float literal in {int_fp.name}")
                self.assertFalse(isinstance(n, ast.Name) and n.id == "float", f"float name in {int_fp.name}")


if __name__ == "__main__":
    unittest.main()
