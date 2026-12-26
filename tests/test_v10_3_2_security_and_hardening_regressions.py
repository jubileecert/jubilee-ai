# SPDX-License-Identifier: Apache-2.0
"""v10.3.2 Pre-Launch Security, C99/CUDA/Triton, DP & Runtime Hardening Regressions.

Zero bare `assert` statements (`python -O -B` safe). Covers every Section A & B fix:
  1. Private per-user native cache (`0o700` on POSIX, symlink/reparse & group/world-writable
     rejection, SHA-256 binary digest verification before `ctypes.CDLL`).
  2. `NativeSpliceTree.verify` `_MAX_PROOF_BYTES` guard & atomic fail-closed preflight in
     `build_dual_tree_deletion_proof_native` (zero arena mutation on bad tag/key/tombstone).
  3. Unconditional native C99 `splice_c_verify_dual_tree_merkle` verification, `d03_bits.h`
     `a[4]` stack-OOB guard on NaN/Inf/huge exponents, and `jubilee_chord.c` negative shifts.
  4. `sgmv_exact_z_triton.py` & `mw_e5_triton_nccl.py`: `_SGMV_PACKED_CACHE` skill eviction,
     `tl.int64` index casts, exact `2^62` FP64 threshold, fail-loudly on Triton kernel failure.
  5. `hf_wrapper.py`: `consolidate_to_class_w(graduate_from_revocable=True)` fail-closed
     `NotImplementedError` (no silent deletion) and honest `use_lora=True` SVD labeling.
  6. `continual_ttt.py`: zero plaintext `b"victim"` leak in `pickle.dumps`, preserving sticky
     re-enrollment rejection after `pickle.loads`.
  7. `kleisli.py`: fail-closed `RuntimeError` after 16 concurrent generation shifts.
  8. `stream_defense_v3.py`: `guard_neurogenesis_layer0` Layer-0 `C*` revocation via `unit.key`.
  9. All 7 v6–v10 DP/tautology fixes (`planetary_privacy_v10`, `deep_grassmann_growth_v7`,
     `deep_evolution_v6`, `frontier_serving_v9`, `frontier_lifecycle_cot_v9`,
     `frontier_scale_api_v9`, `omega_optimality_v8`).
 10. Analytical reference model disclosures & `"ANALYTICAL_294BIT_WIRE_SCHEDULE_MODEL"` label.
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
import math
import os
from pathlib import Path
import pickle
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Any
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import jubilee_ai as jai  # noqa: E402
from jubilee_ai import (  # noqa: E402
    CStarNeuroGenesisController,
    ContinualLLM,
    ContinualTTTSession,
    CrossColumnRobustPrivatePool,
    DualViewCStarRouterV4,
    ExactGrassmannProjectorBank,
    HopSkill,
    KleisliMultiHopEngine,
    OmegaSystemProfile,
    PartitionedPacedLRUGate,
    RLVRHomotopyTrustRegionRouter,
    RevocabilityTier,
    RootCredential,
    ScalarUnit,
    StatelessQuorumEpochGovernor,
    VisionCILAdversarialGuard,
    audit_pinned_attention_parity,
    certify_omega_pareto_frontier,
    verify_checked_tile_graph_294,
)
from jubilee_ai._ed25519 import ed25519_public_key  # noqa: E402
from jubilee_ai.cli import _demo_skill_datasets  # noqa: E402
from jubilee_ai import chord_index as ch  # noqa: E402
from jubilee_ai import sgmv_exact_z_triton as sgmv  # noqa: E402
from jubilee_ai import sparse_rba  # noqa: E402
from jubilee_ai import splice_radix as sr  # noqa: E402
from jubilee_ai.omega_optimality_v8 import OMEGA_INVARIANTS  # noqa: E402


def _find_c99_compiler() -> str | None:
    for name in ("clang", "gcc", "cc"):
        found = shutil.which(name)
        if found:
            return found
    elan_root = Path.home() / ".elan" / "toolchains"
    if elan_root.is_dir():
        exe = "clang.exe" if os.name == "nt" else "clang"
        for tc in sorted(elan_root.iterdir(), reverse=True):
            cand = tc / "bin" / exe
            if cand.is_file():
                return str(cand)
    return None


class TestV1032SecurityAndHardeningRegressions(unittest.TestCase):
    def test_01_private_native_cache_permissions_symlink_and_sha256_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jubilee_sec_cache_") as tmp:
            tmp_path = Path(tmp)
            priv = tmp_path / "priv_cache"
            resolved = sr._prepare_private_native_cache_dir(priv)
            self.assertEqual(resolved, priv)
            if os.name != "nt":
                mode = stat.S_IMODE(os.lstat(priv).st_mode)
                self.assertEqual(mode & 0o077, 0)
                # Group/world-writable directory MUST be rejected
                bad_dir = tmp_path / "world_writable"
                bad_dir.mkdir(mode=0o777)
                os.chmod(bad_dir, 0o777)
                with self.assertRaises(PermissionError):
                    sr._validate_private_native_dir(bad_dir)

            # Symlink rejection (when OS permits creating symlinks without elevation)
            link_path = tmp_path / "symlink_dir"
            try:
                os.symlink(str(priv), str(link_path), target_is_directory=True)
                with self.assertRaises(PermissionError):
                    sr._validate_private_native_dir(link_path)
            except OSError:
                pass

            # SHA-256 verification before CDLL: tampered binary or mismatched src hash MUST fail!
            lib_fake = priv / "dummy.so"
            dig_fake = priv / "dummy.so.sha256"
            lib_fake.write_bytes(b"ELF_ORIGINAL_PAYLOAD")
            if os.name != "nt":
                os.chmod(lib_fake, 0o600)
            src_hex = hashlib.sha256(b"int f(void){return 0;}").hexdigest()
            bin_hex = hashlib.sha256(b"ELF_ORIGINAL_PAYLOAD").hexdigest()
            dig_fake.write_text(f"v1:{src_hex}:{bin_hex}\n", encoding="utf-8")
            if os.name != "nt":
                os.chmod(dig_fake, 0o600)

            self.assertTrue(sr._verify_native_lib_digest(lib_fake, dig_fake, src_hex))
            # Tamper 1 byte in binary -> MUST reject
            lib_fake.write_bytes(b"ELF_TAMPERED_PAYLOAD")
            self.assertFalse(sr._verify_native_lib_digest(lib_fake, dig_fake, src_hex))
            # Restore binary, wrong source hash -> MUST reject
            lib_fake.write_bytes(b"ELF_ORIGINAL_PAYLOAD")
            self.assertFalse(sr._verify_native_lib_digest(lib_fake, dig_fake, "0" * 64))

    def test_02_native_splice_max_proof_bytes_atomic_dual_tree_and_c_verify(self) -> None:
        lib = sr.load_native_splice_lib()
        if lib is None:
            if os.environ.get("JUBILEE_REQUIRE_NATIVE_C99") == "1":
                self.fail("JUBILEE_REQUIRE_NATIVE_C99=1 set, but native jubilee_splice.c failed to load")
            self.skipTest("No C99 compiler available")

        cfg = hashlib.sha256(b"v1032-cfg").digest()
        cfg_l = sr.splice_tree_config(cfg, b"L")
        cfg_d = sr.splice_tree_config(cfg, b"D")
        seed32 = hashlib.sha256(b"v1032-seed").digest()
        pub = ed25519_public_key(seed32)

        keys = np.frombuffer(b"".join(hashlib.sha256(f"k{i}".encode()).digest() for i in range(16)), dtype=np.uint8).reshape(16, 32).copy()
        vals = np.frombuffer(b"".join(hashlib.sha256(f"v{i}".encode()).digest() for i in range(16)), dtype=np.uint8).reshape(16, 32).copy()

        live = sr.NativeSpliceTree.from_kv_arrays(keys, vals, extra_nodes=128, native_lib=lib)
        dead = sr.NativeSpliceTree(capacity_nodes=128, native_lib=lib)

        # Oversized proof MUST be rejected by NativeSpliceTree.verify
        root_before = live.root(cfg_l)
        oversized = b"\x00" * (sr._MAX_PROOF_BYTES + 1)
        self.assertFalse(live.verify(cfg_l, root_before, keys[0].tobytes(), vals[0].tobytes(), oversized))

        # Pre-tombstone key 0 in dead_tree; build_dual_tree_deletion_proof_native MUST NOT mutate live_tree!
        dead.insert_one(keys[0].tobytes(), sr.SPLICE_BLOCKED_VALUE)
        dead_root_before = dead.root(cfg_d)
        with self.assertRaises(ValueError):
            sr.build_dual_tree_deletion_proof_native(
                config_digest=cfg,
                seq=1,
                live_tree=live,
                dead_tree=dead,
                key_bytes32=keys[0].tobytes(),
                seed32=seed32,
                public_key=pub,
            )
        self.assertEqual(live.count, 16)
        self.assertEqual(live.root(cfg_l), root_before)
        self.assertEqual(dead.root(cfg_d), dead_root_before)

        # Bad domain_tag or mismatched public_key MUST NOT mutate live_tree or dead_tree!
        for bad_kwargs in (
            {"domain_tag": b""},
            {"domain_tag": b"X" * (sr._MAX_DOMAIN_TAG_BYTES + 1)},
            {"public_key": b"\x00" * 32},
        ):
            with self.assertRaises(ValueError):
                sr.build_dual_tree_deletion_proof_native(
                    config_digest=cfg,
                    seq=1,
                    live_tree=live,
                    dead_tree=dead,
                    key_bytes32=keys[1].tobytes(),
                    seed32=seed32,
                    **bad_kwargs,
                )
            self.assertEqual(live.count, 16)
            self.assertEqual(live.root(cfg_l), root_before)
            self.assertEqual(dead.root(cfg_d), dead_root_before)

        # Valid deletion produces a wire envelope accepted by C99 splice_c_verify_dual_tree_merkle
        env = sr.build_dual_tree_deletion_proof_native(
            config_digest=cfg,
            seq=1,
            live_tree=live,
            dead_tree=dead,
            key_bytes32=keys[1].tobytes(),
            seed32=seed32,
            public_key=pub,
        )
        wire = env.to_bytes()
        hdr_len = ctypes.c_uint32(0)
        self.assertEqual(
            lib.splice_c_verify_dual_tree_merkle(wire, len(wire), sr.SPLICE_BLOCKED_VALUE, ctypes.byref(hdr_len)),
            1,
        )
        self.assertGreater(int(hdr_len.value), 0)
        # 1-bit tamper in wire MUST fail C99 splice_c_verify_dual_tree_merkle
        bad_wire = bytearray(wire)
        bad_wire[len(wire) - 80] ^= 0x01
        self.assertEqual(
            lib.splice_c_verify_dual_tree_merkle(bytes(bad_wire), len(bad_wire), sr.SPLICE_BLOCKED_VALUE, ctypes.byref(hdr_len)),
            0,
        )
        self.assertTrue(sr.verify_dual_tree_deletion_proof_native(wire, public_key=pub, native_lib=lib))

    def test_03_c99_d03_bits_oob_guard_and_chord_negative_shift_parity(self) -> None:
        cc = _find_c99_compiler()
        if cc is None:
            if os.environ.get("JUBILEE_REQUIRE_NATIVE_C99") == "1":
                self.fail("JUBILEE_REQUIRE_NATIVE_C99=1 set, but no C99 compiler found")
            self.skipTest("No C99 compiler available")

        # 1. Compile d03_native.c with -Wall -Wextra -Werror and test out-of-range exponents (e >= 193)
        csrc_dir = Path(sparse_rba.__file__).resolve().parent / "csrc"
        d03_c = csrc_dir / "d03_native.c"
        with tempfile.TemporaryDirectory(prefix="jubilee_d03_oob_") as tmp:
            ext = ".dll" if os.name == "nt" else ".so"
            dll = Path(tmp) / f"d03_native{ext}"
            cmd = [cc, "-O3", "-std=c99", "-Wall", "-Wextra", "-Werror", "-shared", str(d03_c), "-o", str(dll)]
            if os.name != "nt":
                cmd.insert(1, "-fPIC")
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            lib_rba = sparse_rba.load_native_rba_lib(dll)
            try:
                # Previously e >= 193 (shift >= 192 -> j=3, k>0) wrote out-of-bounds to a[4]!
                # v10.3.3: sign-preserving saturation (+/-inf) prevents a[4] OOB without fabricating +qNaN!
                for bad_exp in (177, 192, 193, 200, 250, 254):
                    w_pos = (bad_exp << 23) | 0x12345
                    w_neg = 0x80000000 | w_pos
                    self.assertEqual(
                        lib_rba.d03_round(w_pos, 1),
                        0x7F800000,
                        f"Expected +inf saturation for positive out-of-range exp={bad_exp}",
                    )
                    self.assertEqual(
                        lib_rba.d03_round(w_neg, 1),
                        0xFF800000,
                        f"Expected -inf saturation for negative out-of-range exp={bad_exp}",
                    )
                # Inf and NaN return x unchanged
                for sp in (0x7F800000, 0xFF800000, 0x7FC00000, 0x7FC00001, 0xFFC00000):
                    self.assertEqual(lib_rba.d03_round(sp, 1), sp)
            finally:
                if os.name == "nt":
                    import _ctypes

                    _ctypes.FreeLibrary(lib_rba._handle)

        # 2. Native jubilee_chord.c with strongly negative coordinates & dot products matches NumPy bit-identically
        chord_lib = ch.load_native_chord_lib()
        self.assertIsNotNone(chord_lib)
        rng = np.random.default_rng(20261032)
        x = rng.integers(-32767, 32768, size=(128, 64), dtype=np.int16)
        x[0, :] = -32767
        q = np.full(64, 32767, dtype=np.int16)
        hi8_c, sh8_c, sqh8_c, sqe8_c = ch._pack_hi8_adaptive_per_row(x, native_lib=chord_lib)
        hi8_np, sh8_np, sqh8_np, sqe8_np = ch._pack_hi8_adaptive_per_row(x, native_lib=None)
        np.testing.assert_array_equal(hi8_c, hi8_np)
        np.testing.assert_array_equal(sh8_c, sh8_np)
        np.testing.assert_array_equal(sqh8_c, sqh8_np)
        np.testing.assert_array_equal(sqe8_c, sqe8_np)
        keep_c = np.zeros(128, dtype=np.uint8)
        sc_c = np.zeros(128, dtype=np.int64)
        refined_c = ctypes.c_uint32(0)
        rc = chord_lib.chord_scan_hi8_adaptive(
            hi8_c.ctypes.data,
            sh8_c.ctypes.data,
            sqh8_c.ctypes.data,
            sqe8_c.ctypes.data,
            x.ctypes.data,
            q.ctypes.data,
            128,
            64,
            5,
            -(1 << 60),
            keep_c.ctypes.data,
            sc_c.ctypes.data,
            ctypes.byref(refined_c),
        )
        self.assertEqual(rc, 0)
        exact = x.astype(np.int64) @ q.astype(np.int64)
        top5_c = sorted([(int(sc_c[i]), i) for i in range(128) if keep_c[i]], reverse=True)[:5]
        top5_ref = sorted([(int(exact[i]), i) for i in range(128)], reverse=True)[:5]
        self.assertEqual(top5_c, top5_ref)

    def test_04_sgmv_packed_cache_eviction_and_triton_int64_guards(self) -> None:
        sgmv.clear_sgmv_packed_cache()
        with sgmv._SGMV_PACKED_CACHE_LOCK:
            sgmv._SGMV_PACKED_CACHE[("cuda:0", ("keep", "victim"), (("keep", "victim"),), ())] = (4096, ("dummy",))
            sgmv._SGMV_PACKED_CACHE[("cuda:0", ("keep",), (("keep",),), ())] = (2048, ("dummy2",))
            sgmv._SGMV_PACKED_CACHE_BYTES = 6144
        evicted = sgmv.evict_skill_from_sgmv_packed_cache("victim")
        self.assertEqual(evicted, 1)
        with sgmv._SGMV_PACKED_CACHE_LOCK:
            self.assertEqual(len(sgmv._SGMV_PACKED_CACHE), 1)
            self.assertEqual(sgmv._SGMV_PACKED_CACHE_BYTES, 2048)
        sgmv.clear_sgmv_packed_cache()

        # Verify tl.int64 index arithmetic and exact 2^62 FP64 threshold in source
        sgmv_src = (Path(sgmv.__file__).resolve()).read_text(encoding="utf-8")
        self.assertIn("4611686018427387904.0", sgmv_src)
        self.assertIn("tl.program_id(0).to(tl.int64)", sgmv_src)
        self.assertIn("refusing silent fallback across mismatched reduction trees", sgmv_src)
        mwe5_src = (Path(sgmv.__file__).resolve().parent / "mw_e5_triton_nccl.py").read_text(encoding="utf-8")
        self.assertIn("stride64 = tl.full((), Stride, tl.int64)", mwe5_src)
        self.assertIn("n64 = tl.full((), N, tl.int64)", mwe5_src)

    def test_05_hf_wrapper_consolidate_fail_closed_and_honest_use_lora_reporting(self) -> None:
        root = RootCredential.from_seed(b"v1032_hf_root")
        m = ContinualLLM.create_offline_demo(seed=42, root_credential=root)
        ds = _demo_skill_datasets()

        # use_lora=True (untrained SVD init) MUST NOT report frozen-base head accuracy as val_accuracy!
        rep_lora = m.learn_skill(
            "sk_svd_lora",
            ds["sentiment_reviews"],
            lane="content",
            use_lora=True,
            tier=RevocabilityTier.TIME_LOCKED,
            unlock_cycle=0,
        )
        self.assertTrue(rep_lora.admitted)
        self.assertIsNone(rep_lora.val_accuracy)
        self.assertIsNotNone(rep_lora.frozen_head_val_accuracy)
        self.assertEqual(rep_lora.lora_init_mode, "untrained_svd_projection_init")
        self.assertEqual(rep_lora.val_accuracy_source, "untrained_svd_lora_not_evaluated")

        # consolidate_to_class_w(graduate_from_revocable=True) MUST raise NotImplementedError without deleting!
        _, cp = m.consolidation_payload_digest(["sk_svd_lora"], graduate_from_revocable=True)
        tok = root.issue_consent_token("consolidate_to_class_w", cp)
        with self.assertRaises(NotImplementedError):
            m.consolidate_to_class_w(["sk_svd_lora"], consent_token=tok, graduate_from_revocable=True)
        self.assertIn("sk_svd_lora", m.heads)
        self.assertTrue(m.ledger.cstar.is_live("sk_svd_lora"))

    def test_06_continual_ttt_pickle_zero_victim_leak_and_sticky_tombstone(self) -> None:
        sess = ContinualTTTSession(d_model=8, d_key=4, d_val=4)
        rng = np.random.default_rng(1032)
        sess.ingest_step(rng.standard_normal(8), rng.standard_normal(8), span_id="keep_span")
        sess.ingest_step(rng.standard_normal(8), rng.standard_normal(8), span_id="victim")
        sess.excise_span("victim")

        blob = pickle.dumps(sess)
        self.assertNotIn(b"victim", blob)

        restored = pickle.loads(blob)
        # Sticky tombstone MUST still block re-enrollment after unpickling!
        self.assertFalse(restored.ingest_step(rng.standard_normal(8), rng.standard_normal(8), span_id="victim"))
        self.assertEqual(restored.serving_snapshot_bytes(), sess.serving_snapshot_bytes())
        q = rng.standard_normal(8)
        np.testing.assert_array_equal(restored.query_memory(q), sess.query_memory(q))

    def test_07_kleisli_fail_closed_after_16_concurrent_generation_shifts(self) -> None:
        chain: KleisliMultiHopEngine[int] = KleisliMultiHopEngine()

        def shifting_step(x: int) -> int:
            chain._epoch += 1
            return x + 1

        chain.enroll(
            HopSkill(
                skill_id="s_shift",
                numeric_id=1,
                gate=lambda x: x == 0,
                score=lambda _x: 1.0,
                step=shifting_step,
            )
        )
        with self.assertRaises(RuntimeError) as ctx:
            chain.run_chain(0, fuel=2, use_cache=False)
        self.assertIn("KLEISLI_CONCURRENT_EXCISION_ABSTAIN", str(ctx.exception))

    def test_08_stream_defense_layer0_cstar_revocation_via_unit_key(self) -> None:
        ng_ctrl = CStarNeuroGenesisController()
        unit = ScalarUnit.freeze(
            key="l0_revokable",
            layer=0,
            alpha=0.5,
            eps=1e-3,
            gain=np.ones(4, dtype=np.float64),
            gate=np.ones(4, dtype=np.float64),
            up=np.ones(4, dtype=np.float64),
            direction=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        )
        from fractions import Fraction
        from jubilee_ai.router_v4 import Epoch0

        self.assertTrue(ng_ctrl.enroll(unit))
        ep0 = Epoch0.freeze(np.eye(4, dtype=np.float64), Fraction(1, 20), "v1032_test")
        router_v4 = DualViewCStarRouterV4(ep0)
        defense = VisionCILAdversarialGuard(router_v4=router_v4, neurogenesis_ctrl=ng_ctrl)
        h = np.array([0.2, 0.2, 0.2, 0.2], dtype=np.float64)
        lo = np.full(4, -1.0, dtype=np.float64)
        hi = np.full(4, 1.0, dtype=np.float64)

        res_live = defense.guard_neurogenesis_layer0(h, unit, box_lo=lo, box_hi=hi, max_delta_l2=10.0)
        self.assertTrue(res_live.gate_opened)

        # Excise unit in NeuroGenesisController C* -> Layer-0 guard MUST now block!
        self.assertTrue(ng_ctrl.hot_excise("l0_revokable"))
        res_dead = defense.guard_neurogenesis_layer0(h, unit, box_lo=lo, box_hi=hi, max_delta_l2=10.0)
        self.assertFalse(res_dead.gate_opened)
        self.assertEqual(res_dead.reason, "UNIT_NOT_LIVE_IN_NEUROGENESIS_CTRL_GATE_CLOSED")
        np.testing.assert_array_equal(res_dead.output, h)

    def test_09_v6_to_v10_dp_and_tautology_regressions(self) -> None:
        # 1. planetary_privacy_v10: clip_radius=4.0 unit consistency between sum_x and exact_live_statistics
        pool = CrossColumnRobustPrivatePool(dim=4, sketch_cols=2, clip_radius=4.0, grid_scale=1024)
        for i in range(40):
            pool.enroll(f"r{i}", np.array([2.0, -1.5, 0.5, 1.0]))
        _, exact_mean, _, _ = pool.exact_live_statistics()
        priv = pool.evaluate_private_certified_mean(
            clean_cov_ceiling_L=1.0,
            corrupt_fraction_alpha=0.05,
            mu=1e6,
            noise_margin=0.2,
            rng=np.random.default_rng(7),
            certified_min_overlap=0.5,
        )
        np.testing.assert_allclose(priv.private_mean, exact_mean, atol=1e-2)

        # 2. deep_grassmann_growth_v7: no un-noised count leak on exhaustion & no reused noise across calls
        bank = ExactGrassmannProjectorBank(dim=6, rank=2, scale=1000, zcdp_budget=10.0)
        u = np.eye(6, 2, dtype=np.float64)
        for i in range(5):
            bank.enroll_subspace(f"t{i}", u)
        r1 = bank.consensus_subspace(sigma_ticks=1500.0, rng_seed=42)
        r2 = bank.consensus_subspace(sigma_ticks=1500.0, rng_seed=42)
        self.assertFalse(np.allclose(r1.eigenvalues, r2.eigenvalues))
        tiny_bank = ExactGrassmannProjectorBank(dim=6, rank=2, scale=1000, zcdp_budget=1e-6)
        for i in range(5):
            tiny_bank.enroll_subspace(f"t{i}", u)
        r_exh = tiny_bank.consensus_subspace(sigma_ticks=1500.0, rng_seed=42)
        self.assertTrue(r_exh.abstained)
        self.assertEqual(r_exh.active_tenants, 0)  # Must NOT leak exact active_count=5!

        # 3. deep_evolution_v6: charge_rdp=True injects real Gaussian noise & hides exact count/digest
        gov = StatelessQuorumEpochGovernor(threshold=100, clip_cap=10, rdp_cap=10.0, noise_sigma=25.0)
        for i in range(10):
            gov.enroll_deposit(f"t{i}", 10)
        d1 = gov.evaluate_stateless(charge_rdp=True, rng_seed=9)
        d2 = gov.evaluate_stateless(charge_rdp=True, rng_seed=9)
        self.assertEqual(d1.live_tenant_count, -1)
        self.assertEqual(d1.canonical_digest, "PRIVATE_RDP_RELEASE")
        self.assertNotEqual(d1.live_clipped_sum, d2.live_clipped_sum)

        # 4. frontier_serving_v9: real (1, N) vs (16, N) parity check
        par = audit_pinned_attention_parity(np.array([1e8, 1.0, -1e8, 1.0], dtype=np.float32), pinned_block_kv=2)
        self.assertEqual(par["unpinned_bit_diff"], 1)
        self.assertEqual(par["pinned_bit_diff"], 0)

        # 5. frontier_lifecycle_cot_v9: insufficient max_steps honestly returns certified_v5m08=False
        hom = RLVRHomotopyTrustRegionRouter(max_step_norm_sq=32.0, max_steps=1)
        res_fail = hom.override_target(np.array([40.0, 0.0, -5.0]), target_token=1, target_margin=3.0)
        self.assertFalse(res_fail.certified_v5m08)
        res_single = hom.override_target(np.array([5.0]), target_token=0, target_margin=3.0)
        self.assertTrue(res_single.certified_v5m08)

        # 6. frontier_scale_api_v9: rejects NaN/Inf/negative/bool & enforces strict_constant_bucket
        lru = PartitionedPacedLRUGate(per_tenant_capacity=2, pacing_bucket_us=100.0)
        lru.put("t1", "k", b"v")
        for bad_lat in (float("nan"), float("inf"), -1.0, True):
            with self.assertRaises(ValueError):
                lru.get("t1", "k", raw_latency_us=bad_lat)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lru.get("t1", "k", raw_latency_us=150.0, strict_constant_bucket=True)

        # 7. omega_optimality_v8: strictly dominating competitor in WEAKER frame falsifies non_dominated_in_frame
        all_inv = frozenset(OMEGA_INVARIANTS)
        lb = (1.0, 0.0, 4.0, 0.0, 15.0, 294.0, 0.0)
        ref = OmegaSystemProfile("Ref", (2, 2, 2), lb, all_inv)
        weaker_dom = OmegaSystemProfile("WeakerDom", (1, 1, 1), (0.5, 0.0, 4.0, 0.0, 15.0, 294.0, 0.0), all_inv)
        cert = certify_omega_pareto_frontier(ref, lb, competitors=[weaker_dom])
        self.assertFalse(cert.non_dominated_in_frame)
        self.assertFalse(cert.jointly_sharp)

    def test_10_analytical_reference_model_disclosures_and_zero_test_asserts(self) -> None:
        cert = verify_checked_tile_graph_294(65536, 294, 2, 2, corruptible_records=8, record_probes_executed=8)
        self.assertTrue(cert.valid)
        self.assertEqual(cert.reason, "ANALYTICAL_294BIT_WIRE_SCHEDULE_MODEL")
        self.assertNotIn("CERTIFIED_294BIT_GPU_SCHEDULE", cert.reason)

        for mod_name in (
            "silicon_robotics_v4.py",
            "obstruction_gates_v4.py",
            "deep_growth_and_sensing_v4.py",
            "causal_unlearning_v4.py",
            "stigmergic_multihop_v6.py",
            "frontier_arch_silicon_v9.py",
        ):
            src = (Path(jai.__file__).resolve().parent / mod_name).read_text(encoding="utf-8")
            self.assertIn("ANALYTICAL_REFERENCE_MODEL", src, f"Missing analytical disclosure in {mod_name}")

        # Verify ZERO bare assert statements across BOTH src/ and tests/
        scan_dirs = [Path(jai.__file__).resolve().parent, REPO_ROOT / "tests"]
        if (REPO_ROOT / "src").is_dir():
            scan_dirs.append(REPO_ROOT / "src")
        seen_paths: set[Path] = set()
        for root_dir in scan_dirs:
            for pyf in sorted(root_dir.rglob("*.py")):
                rp = pyf.resolve()
                if rp in seen_paths:
                    continue
                seen_paths.add(rp)
                tree = ast.parse(rp.read_text(encoding="utf-8"))
                asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
                self.assertEqual(asserts, [], f"Forbidden assert in {rp.name} at lines {asserts}")

    def test_11_c99_d03_qnan_and_negative_overflow_argmax_regression(self) -> None:
        cc = _find_c99_compiler()
        if cc is None:
            if os.environ.get("JUBILEE_REQUIRE_NATIVE_C99") == "1":
                self.fail("JUBILEE_REQUIRE_NATIVE_C99=1 set, but no C99 compiler found")
            self.skipTest("No C99 compiler available")

        csrc_dir = Path(sparse_rba.__file__).resolve().parent / "csrc"
        d03_c = csrc_dir / "d03_native.c"
        with tempfile.TemporaryDirectory(prefix="jubilee_d03_qnan_") as tmp:
            ext = ".dll" if os.name == "nt" else ".so"
            dll = Path(tmp) / f"d03_native{ext}"
            cmd = [cc, "-O3", "-std=c99", "-Wall", "-Wextra", "-Werror", "-shared", str(d03_c), "-o", str(dll)]
            if os.name != "nt":
                cmd.insert(1, "-fPIC")
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)

            # Also compile a direct C99 probe for inline d03_key() from d03_bits.h
            probe_c = Path(tmp) / "d03_key_probe.c"
            probe_c.write_text(
                '#include "d03_bits.h"\n'
                "#if defined(_WIN32)\n#define API __declspec(dllexport)\n#else\n#define API\n#endif\n"
                "API W probe_d03_key(U x, U t) { return d03_key(x, t); }\n",
                encoding="utf-8",
            )
            probe_dll = Path(tmp) / f"d03_key_probe{ext}"
            cmd_p = [
                cc,
                "-O3",
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                f"-I{csrc_dir}",
                str(probe_c),
                "-o",
                str(probe_dll),
            ]
            if os.name != "nt":
                cmd_p.insert(1, "-fPIC")
            proc_p = subprocess.run(cmd_p, capture_output=True, text=True, check=False)
            self.assertEqual(proc_p.returncode, 0, proc_p.stderr)

            lib_rba = sparse_rba.load_native_rba_lib(dll)
            lib_probe = ctypes.CDLL(str(probe_dll))
            lib_probe.probe_d03_key.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
            lib_probe.probe_d03_key.restype = ctypes.c_uint64
            try:
                # (b) Direct d03_key monotonicity: ANY NaN maps strictly below -inf (0ULL)!
                k_ninf = int(lib_probe.probe_d03_key(0xFF800000, 0))
                k_neg1 = int(lib_probe.probe_d03_key(0xBF800000, 0))
                k_nzero = int(lib_probe.probe_d03_key(0x80000000, 0))
                k_pzero = int(lib_probe.probe_d03_key(0x00000000, 0))
                k_pos1 = int(lib_probe.probe_d03_key(0x3F800000, 0))
                k_pinf = int(lib_probe.probe_d03_key(0x7F800000, 0))
                for nan_word in (0x7FC00000, 0x7F800001, 0x7FFFFFFF, 0xFFC00000, 0xFF800001, 0xFFFFFFFF):
                    k_nan = int(lib_probe.probe_d03_key(nan_word, 0))
                    self.assertEqual(k_nan, 0, f"NaN 0x{nan_word:08x} must fail closed to key 0")
                    self.assertLess(k_nan, k_ninf)
                    self.assertLess(k_nan, k_pinf)
                self.assertEqual(k_nzero, k_pzero)
                self.assertLess(k_ninf, k_neg1)
                self.assertLess(k_neg1, k_pzero)
                self.assertLess(k_pzero, k_pos1)
                self.assertLess(k_pos1, k_pinf)

                # Closed row setup: default_need=999 > budget=1 -> closed row over tokens 0 and 1
                row = np.ascontiguousarray(np.array([0, 2, 0xFFFFFFFF, 999], dtype="<u4"))
                edges = np.ascontiguousarray(np.array([[0, 0xFFFFFFFF, 1, 0], [1, 0xFFFFFFFF, 1, 0]], dtype="<u4"))
                ticks = np.ascontiguousarray(np.array([1, 0], dtype="<i8"))

                # (a) Huge negative out-of-range logit (-2^50 = 0xD8800000) MUST NEVER beat 0.0 or -1.0!
                neg_2_50 = 0xD8800000  # -2^50 (exp=177, sign=1)
                for valid_word, label in ((0x00000000, "0.0"), (0xBF800000, "-1.0")):
                    logits_u32 = np.ascontiguousarray(np.array([neg_2_50, valid_word], dtype="<u4"))
                    key = int(lib_rba.d03_prepare(row.ctypes.data, edges.ctypes.data, ticks.ctypes.data, 1, logits_u32.ctypes.data))
                    self.assertNotEqual(key, 0)
                    winner = ~key & 0xFFFFFFFF
                    self.assertEqual(winner, 1, f"-2^50 beat valid logit {label}!")

                # (b) qNaN (0x7FC00000) MUST NEVER beat +inf, 0.0, -1.0, or -inf in closed-row argmax!
                for valid_word, label in (
                    (0x7F800000, "+inf"),
                    (0x00000000, "0.0"),
                    (0xBF800000, "-1.0"),
                    (0xFF800000, "-inf"),
                ):
                    logits_u32 = np.ascontiguousarray(np.array([0x7FC00000, valid_word], dtype="<u4"))
                    key = int(lib_rba.d03_prepare(row.ctypes.data, edges.ctypes.data, ticks.ctypes.data, 1, logits_u32.ctypes.data))
                    self.assertNotEqual(key, 0)
                    winner = ~key & 0xFFFFFFFF
                    self.assertEqual(winner, 1, f"qNaN beat {label}!")

                # All-NaN closed row MUST fail closed (key == 0)
                all_nan = np.ascontiguousarray(np.array([0x7FC00000, 0xFFC00001], dtype="<u4"))
                self.assertEqual(
                    int(lib_rba.d03_prepare(row.ctypes.data, edges.ctypes.data, ticks.ctypes.data, 1, all_nan.ctypes.data)),
                    0,
                )

                # (c) Normal D03 exact argmax parity vs Python rba_select (100% parity!)
                pol = sparse_rba.RBAPolicy(
                    "d03_parity",
                    "C",
                    (
                        sparse_rba.RBAState(
                            -1,
                            False,
                            ((0, 1), (1, 1), (2, 1)),
                            ((0, 4096), (1, -2048), (2, 1024)),
                        ),
                        sparse_rba.RBAState(-1, True),
                    ),
                )
                bank = sparse_rba.SparseExactBank(vocab_size=4, eos=3)
                bank.enroll(pol)
                sess = bank.start(sparse_rba.RBAContext("C", ()), budget=2)
                h_tbl, e_tbl, z_tbl = sparse_rba.rba_compile_flat_tables(sess.program)
                rng = np.random.default_rng(1033)
                for _ in range(100):
                    x_f32 = rng.uniform(-10.0, 10.0, size=4).astype(np.float32)
                    exp_tok, _ = sparse_rba.rba_select(sess.program.rows[0], 2, x_f32)
                    x_buf = x_f32.copy()
                    key = int(lib_rba.d03_prepare(h_tbl.ctypes.data, e_tbl.ctypes.data, z_tbl.ctypes.data, 2, x_buf.ctypes.data))
                    self.assertNotEqual(key, 0)
                    self.assertEqual(~key & 0xFFFFFFFF, exp_tok)
            finally:
                if os.name == "nt":
                    import _ctypes

                    _ctypes.FreeLibrary(lib_rba._handle)
                    _ctypes.FreeLibrary(lib_probe._handle)

    def test_12_triton_bool_overflow_flag_staging(self) -> None:
        from unittest import mock

        class _FakeTensor:
            def __init__(self, arr: np.ndarray, dtype_tag: str, device: str = "cuda:0") -> None:
                self._arr = np.asarray(arr)
                self.dtype = dtype_tag
                self.device = device
                self.shape = self._arr.shape
                self.ndim = self._arr.ndim
                self.is_cuda = device.startswith("cuda")

            def numel(self) -> int:
                return int(self._arr.size)

            def element_size(self) -> int:
                return int(self._arr.dtype.itemsize)

            def is_contiguous(self) -> bool:
                return bool(self._arr.flags.c_contiguous)

            def contiguous(self) -> "_FakeTensor":
                return _FakeTensor(np.ascontiguousarray(self._arr), self.dtype, self.device)

            def reshape(self, *shape: Any) -> "_FakeTensor":
                tgt = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
                return _FakeTensor(self._arr.reshape(tgt), self.dtype, self.device)

            def __ne__(self, other: Any) -> "_FakeTensor":
                return _FakeTensor(self._arr != other, "bool", self.device)

            def to(self, *args: Any, **kwargs: Any) -> "_FakeTensor":
                dtype_tag = kwargs.get("dtype", self.dtype)
                device = kwargs.get("device", self.device)
                if args:
                    dtype_tag = args[0]
                np_dt = {"bool": np.bool_, "int32": np.int32, "int64": np.int64, "float32": np.float32}[dtype_tag]
                return _FakeTensor(self._arr.astype(np_dt, copy=True), dtype_tag, device)

            def copy_(self, src: "_FakeTensor") -> "_FakeTensor":
                np_dt = {"bool": np.bool_, "int32": np.int32, "int64": np.int64, "float32": np.float32}[self.dtype]
                self._arr[...] = src._arr.astype(np_dt)
                return self

            def item(self) -> Any:
                return self._arr.item()

            def unsqueeze(self, dim: int) -> "_FakeTensor":
                return _FakeTensor(np.expand_dims(self._arr, axis=dim), self.dtype, self.device)

            def squeeze(self, dim: int) -> "_FakeTensor":
                return _FakeTensor(np.squeeze(self._arr, axis=dim), self.dtype, self.device)

            def is_complex(self) -> bool:
                return False

            def is_floating_point(self) -> bool:
                return self.dtype in ("float16", "bfloat16", "float32", "float64")

        class _FakeTorch:
            Tensor = _FakeTensor
            bool = "bool"
            int32 = "int32"
            int64 = "int64"
            float16 = "float16"
            bfloat16 = "bfloat16"
            float32 = "float32"
            float64 = "float64"

            @staticmethod
            def zeros(shape: tuple[int, ...], *, dtype: str = "float32", device: str = "cuda:0") -> _FakeTensor:
                np_dt = {"bool": np.bool_, "int32": np.int32, "int64": np.int64, "float32": np.float32}[dtype]
                return _FakeTensor(np.zeros(shape, dtype=np_dt), dtype, device)

            @staticmethod
            def empty(shape: tuple[int, ...], *, dtype: str = "float32", device: str = "cuda:0") -> _FakeTensor:
                np_dt = {"bool": np.bool_, "int32": np.int32, "int64": np.int64, "float32": np.float32}[dtype]
                return _FakeTensor(np.zeros(shape, dtype=np_dt), dtype, device)

        class _FakeNNF:
            pass

        class _FakeNN:
            functional = _FakeNNF

        fake_torch = _FakeTorch()
        fake_torch.nn = _FakeNN  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"torch": fake_torch, "torch.nn": _FakeNN, "torch.nn.functional": _FakeNNF}):
            # 1. Scalar torch.bool(False) -> stages to (1,) int32, writes back True when atomic_max trips!
            bool_scalar = _FakeTensor(np.array(False, dtype=np.bool_), "bool", "cuda:0")
            ovf_i32, wb = sgmv._prepare_triton_overflow_flag_i32(bool_scalar, "cuda:0")
            self.assertTrue(wb)
            self.assertEqual(ovf_i32.dtype, "int32")
            self.assertEqual(ovf_i32.shape, (1,))
            self.assertEqual(int(ovf_i32.item()), 0)
            ovf_i32._arr[0] = 1  # simulate tl.atomic_max(overflow_ptr, 1)
            sgmv._commit_triton_overflow_flag_i32(bool_scalar, ovf_i32, wb)
            self.assertTrue(bool(bool_scalar.item()))
            self.assertEqual(bool_scalar.dtype, "bool")
            self.assertEqual(bool_scalar.shape, ())

            # 2. Sticky OR preservation: pre-existing True torch.bool stays True even if new launch doesn't overflow!
            bool_1d = _FakeTensor(np.array([True], dtype=np.bool_), "bool", "cuda:0")
            ovf_i32_2, wb2 = sgmv._prepare_triton_overflow_flag_i32(bool_1d, "cuda:0")
            self.assertTrue(wb2)
            self.assertEqual(int(ovf_i32_2.item()), 1)
            sgmv._commit_triton_overflow_flag_i32(bool_1d, ovf_i32_2, wb2)
            self.assertTrue(bool(bool_1d.item()))

            # 3. Native contiguous (1,) int32 on same device -> zero-copy direct pass-through!
            i32_1d = _FakeTensor(np.array([0], dtype=np.int32), "int32", "cuda:0")
            ovf_direct, wb_direct = sgmv._prepare_triton_overflow_flag_i32(i32_1d, "cuda:0")
            self.assertFalse(wb_direct)
            self.assertIs(ovf_direct, i32_1d)

            # 4. Multi-element tensor fails closed with ValueError
            bad_flag = _FakeTensor(np.zeros((2,), dtype=np.bool_), "bool", "cuda:0")
            with self.assertRaises(ValueError):
                sgmv._prepare_triton_overflow_flag_i32(bad_flag, "cuda:0")

            # 5. End-to-end mocked Triton launch in heterogeneous_sgmv_exact_z with torch.bool overflow_flag_out!
            seen_dtypes: list[tuple[str, tuple[int, ...]]] = []

            class _FakeKernel:
                def __init__(self, trip_overflow: bool) -> None:
                    self._trip = trip_overflow

                def __getitem__(self, _grid: Any) -> Any:
                    def _launch(*args: Any, **kwargs: Any) -> None:
                        if self._trip:
                            ovf_arg = args[6]
                            seen_dtypes.append((ovf_arg.dtype, ovf_arg.shape))
                            if ovf_arg.dtype != "int32":
                                raise RuntimeError(f"tl.atomic_max unsupported dtype {ovf_arg.dtype}")
                            ovf_arg._arr[0] = 1

                    return _launch

            x_in = _FakeTensor(np.zeros((1, 1, 4), dtype=np.float32), "float32", "cuda:0")
            a_t = _FakeTensor(np.zeros((2, 4), dtype=np.float32), "float32", "cuda:0")
            b_t = _FakeTensor(np.zeros((4, 2), dtype=np.float32), "float32", "cuda:0")
            caller_bool = _FakeTensor(np.array(False, dtype=np.bool_), "bool", "cuda:0")

            with (
                mock.patch.object(sgmv, "_ensure_triton", return_value=True),
                mock.patch.object(sgmv, "_get_triton_sgmv_kernels", return_value=(_FakeKernel(False), _FakeKernel(True))),
                mock.patch.object(
                    sgmv,
                    "_get_or_pack_sgmv_bank",
                    return_value=(a_t, b_t, a_t, a_t, a_t, a_t, 1),
                ),
                mock.patch.object(sgmv, "decode_exact_z_torch_on_device", side_effect=lambda acc, qb, td, use_triton=True: acc.to(td)),
            ):
                # check_overflow_sync=False -> no crash, caller_bool updated to True!
                out = sgmv.heterogeneous_sgmv_exact_z(
                    x_in,
                    [["s1"]],
                    lambda _sid: (a_t, b_t, False),
                    use_triton=True,
                    check_overflow_sync=False,
                    overflow_flag_out=caller_bool,
                )
                self.assertIsNotNone(out)
                self.assertEqual(seen_dtypes, [("int32", (1,))])
                self.assertTrue(bool(caller_bool.item()))

                # check_overflow_sync=True -> writes back True AND raises fail-closed ValueError!
                caller_bool2 = _FakeTensor(np.array(False, dtype=np.bool_), "bool", "cuda:0")
                with self.assertRaises(ValueError):
                    sgmv.heterogeneous_sgmv_exact_z(
                        x_in,
                        [["s1"]],
                        lambda _sid: (a_t, b_t, False),
                        use_triton=True,
                        check_overflow_sync=True,
                        overflow_flag_out=caller_bool2,
                    )
                self.assertTrue(bool(caller_bool2.item()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
