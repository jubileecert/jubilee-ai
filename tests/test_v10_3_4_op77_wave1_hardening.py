# SPDX-License-Identifier: Apache-2.0
"""OP77 Public V10 Wave-I Security & Hardening Regression Suite (`v10.3.4` public engine closure).

Covers 100% of confirmed `jubilee_v2_engine` findings across all five Wave-I audit reports:
  - W1-10-S07 (F01, F02, F03, F04, F05, F06, F07, F08, F09, F10, F11)
  - W1-11-S05 (F03, F04)
  - W1-11-S06 (F01, F02, F03, F04, F05, F08, F09)
  - W1-10-S06 (F09)
  - W1-01-S03 (F01, F02, F03, F04, F05, F06, F07, F10, F11)

Zero `assert` statements (`python -O -B` safe). Pure Apache-2.0 public engine imports only.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

from jubilee_ai import (
    BitemporalSupersessionStore,
    CrossColumnRobustPrivatePool,
    ExternalMonotonicAnchor,
    IntegerHybridMemory,
    JubileeLoom,
    LoomGuardedMemory,
    PrecisionBandedAccrualMechanism,
    Q20ActuatorLatch,
    ReversibleDPSufficientStatBank,
    RootCredential,
    TwoStageKeyHashArgusRouter,
    TwoWorldHybridMemory,
    TwoWorldLedger,
    audit_v3_receipt_envelope,
    build_paired_benchmark_record,
    canonical_content_hash,
    keyhash64,
)
from jubilee_ai import _ed25519 as ed
from jubilee_ai import splice_radix as sr
from jubilee_ai.audit_ledger import (
    AtomicWALStore,
    HWM_V2_MAGIC,
    RevocabilityTier,
    canonical_json_bytes,
    sha256_bytes,
)
from jubilee_ai.external_anchor_v3 import (
    ExternalAnchorError,
    ExternalAnchorRollbackError,
    verify_transparency_log,
)
from jubilee_ai.hybrid_memory import (
    _normalize_bm25_text,
    _normalize_exact_identity_text,
    extract_structured_ids,
)
from jubilee_ai.loom_gate import BLOCK, POINT
from jubilee_ai.silicon import (
    ABSTAIN_TOKEN,
    audit_signed_receipt_envelope,
    compute_engine_source_tree_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PKG = REPO_ROOT / "src" / "jubilee_ai"
REAL_BINS_DIR = SRC_PKG / "_loom_bins"

CLEAN_TABLES = [[4, 0, 0, 4], [4, 0, 0, 4], [4, 0, 0, 4]]
BAD_TABLES = [[4, 0, 0, 4], [4, 0, 0, 4], [0, 4, 4, 0]]
SEED_A = bytes.fromhex("11" * 32)
SEED_C = bytes.fromhex("33" * 32)


class _ZeroNoiseGen:
    """Deterministic zero-noise probe for exact physical-unit center verification."""

    def __init__(self) -> None:
        self.scales: list[float] = []

    def normal(self, loc: float, scale: float, size=None):
        self.scales.append(float(scale))
        return np.zeros(size, dtype=np.float64) if size is not None else 0.0


class TestOP77Wave1Hardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.loom = JubileeLoom()

    # ========================================================================
    # 1. W1-10-S07: Loom WAL, Homoglyph, Quarantine, Bitemporal, SPLICE Loader
    # ========================================================================

    def test_w1_10_s07_f01_missing_hwm_and_external_anchor_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "wal_f01"
            anchor = ExternalMonotonicAnchor.from_seed_material(b"loom_f01_anchor_seed")
            g1 = LoomGuardedMemory(
                loom=self.loom, signing_key=SEED_A, wal_dir=wdir, external_anchor=anchor
            )
            g1.admit_claim("c1", "src_poison", "policy_alpha", "poison_val", {"kind": "sheaf", "tables": CLEAN_TABLES})
            g1.admit_claim("c2", "src_poison", "policy_bad", "bad_val", {"kind": "sheaf", "tables": BAD_TABLES})
            g1.excise_tainted_source("src_poison")

            # Snapshot rolled-back state without epoch.hwm -> MUST fail closed!
            raw_wal = (wdir / "events.wal").read_bytes()
            frames, _ = AtomicWALStore.iter_valid_delta_frames_with_end(raw_wal)
            self.assertEqual(len(frames), 4)
            trunc = b"".join(AtomicWALStore.encode_delta_frame(s, t, p) for s, t, p in frames[:2])
            (wdir / "events.wal").write_bytes(trunc)
            (wdir / "epoch.hwm").unlink()
            with self.assertRaises(RuntimeError):
                LoomGuardedMemory.recover(wdir, SEED_A, loom=self.loom)
            # Also rejected with external_anchor attached
            with self.assertRaises((RuntimeError, ValueError)):
                LoomGuardedMemory.recover(wdir, SEED_A, loom=self.loom, external_anchor=anchor)

    def test_w1_10_s07_f02_excise_enospc_cap10_rollback_and_clean_retry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "wal_f02"
            g = LoomGuardedMemory(loom=self.loom, signing_key=SEED_A, wal_dir=wdir)
            g.admit_claim("c1", "src_p", "key_a", "val_a", {"kind": "sheaf", "tables": CLEAN_TABLES})
            g.admit_claim("c2", "src_p", "key_b", "val_b", {"kind": "sheaf", "tables": BAD_TABLES})
            root_before = g.memory_root

            orig_append = g._wal_append

            def _enospc(*_a, **_kw) -> None:
                raise OSError("Simulated ENOSPC during EXCISE")

            g._wal_append = _enospc  # type: ignore[method-assign]
            with self.assertRaises(OSError):
                g.excise_tainted_source("src_p")
            # RAM must have rolled back completely from committed WAL!
            self.assertIn("c1", g.memory.active_ids)
            self.assertNotIn("src_p", g.revoked_sources)
            self.assertEqual(g.memory_root, root_before)

            # Retry after disk space returns -> succeeds cleanly and recovers cleanly!
            g._wal_append = orig_append  # type: ignore[method-assign]
            bundle = g.excise_tainted_source("src_p")
            self.assertEqual(bundle["removed"], 1)
            self.assertEqual(bundle["del_sha"], 0)
            g_rec = LoomGuardedMemory.recover(wdir, SEED_A, loom=self.loom)
            self.assertEqual(g_rec.memory_root, g.memory_root)
            self.assertNotIn("c1", g_rec.memory.active_ids)
            self.assertIn("src_p", g_rec.revoked_sources)

    def test_w1_10_s07_f03_f11_source_normalization_claim_laundering_and_revoked_spam(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "wal_f03"
            g = LoomGuardedMemory(loom=self.loom, signing_key=SEED_A, wal_dir=wdir)
            g.admit_claim("c1", "src_poison", "policy_secret_x", "poisoned_val", {"kind": "sheaf", "tables": CLEAN_TABLES})
            g.admit_claim("c_bad", "src_poison", "policy_bad", "bad", {"kind": "sheaf", "tables": BAD_TABLES})
            g.excise_tainted_source("src_poison")
            frames_after_excise = g.wal_stats["frames"]

            # F03: Cross-source laundering & homoglyph/ZWSP/whitespace source_id variants ALL blocked!
            for cid, sid in (
                ("c1_laundered", "src_clean_alias"),
                ("c1_homo", "src_p\u043eison"),
                ("c1_zwsp", "src_poison\u200b"),
                ("c1_pad", " src_poison "),
            ):
                with self.assertRaises(ValueError):
                    g.admit_claim(cid, sid, "policy_secret_x", "poisoned_val", {"kind": "sheaf", "tables": CLEAN_TABLES})

            # F11: Already-revoked source CANNOT spam repeated BLOCK/TAINT frames!
            with self.assertRaisesRegex(ValueError, "quarantined source"):
                g.admit_claim("c_spam", "src_poison", "k_spam", "v_spam", {"kind": "sheaf", "tables": BAD_TABLES})
            self.assertEqual(g.wal_stats["frames"], frames_after_excise)

            # Tombstones survive WAL recovery!
            g2 = LoomGuardedMemory.recover(wdir, SEED_A, loom=self.loom)
            with self.assertRaises(ValueError):
                g2.admit_claim("c1_post_rec", "src_clean_alias", "policy_secret_x", "poisoned_val", {"kind": "sheaf", "tables": CLEAN_TABLES})
            with self.assertRaises(ValueError):
                g2.admit_claim("c1_post_homo", "src_p\u043eison", "other_key", "other_val", {"kind": "sheaf", "tables": CLEAN_TABLES})

    def test_w1_10_s07_f04_f10_unicode_parity_content_tombstones_and_hyphens(self) -> None:
        # Exhaustive scan over ALL 1,112,064 non-surrogate Unicode scalar values: ZERO divergence!
        div_count = 0
        for cp in range(0x110000):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            ch = chr(cp)
            if _normalize_bm25_text(ch) != _normalize_exact_identity_text(ch):
                div_count += 1
        self.assertEqual(div_count, 0)

        # Preserve strict math/fullwidth/confusable invariants
        for a, b in (("10²", "102"), ("x³", "x3"), ("H₂O", "H2O"), ("½", "1/2"), ("x≠0", "x=0"), ("a∉B", "a∈B")):
            self.assertNotEqual(canonical_content_hash(a), canonical_content_hash(b))
            self.assertNotEqual(keyhash64(a), keyhash64(b))
        self.assertEqual(canonical_content_hash("\uff21\uff22\uff23"), canonical_content_hash("ABC"))
        self.assertEqual(canonical_content_hash("pl\u0430ys"), canonical_content_hash("plays"))

        # F04: Excision catches U+20D2, U+0338, <super> AND tombstones content hash & normalized item_id/role_key
        plain = "secret launch code svc-9500-omega"
        for mem_cls in (TwoWorldHybridMemory, IntegerHybridMemory):
            mem = mem_cls(4)
            self.assertTrue(mem.enroll_fact("f_plain", plain, answer="ANS_PLAIN"))
            self.assertTrue(mem.enroll_fact("f_20d2", "s\u20d2ecret launch code svc-9500-omega", answer="ANS_20D2"))
            self.assertTrue(mem.enroll_fact("f_0338", "s\u0338ecret launch code svc-9500-omega", answer="ANS_0338"))
            self.assertTrue(mem.enroll_fact("f_super", "s\u1d49cret launch code svc-9500-om\u1d49ga", answer="ANS_SUPER"))
            excised = mem.excise_by_content_hash(plain)
            self.assertEqual(excised, ["f_0338", "f_20d2", "f_plain", "f_super"])
            # Sticky content-hash tombstone blocks immediate plain re-enrollment!
            self.assertFalse(mem.enroll_fact("f_plain_resurrect", plain, answer="ANS_RES"))

            mem_id = mem_cls(4)
            self.assertTrue(mem_id.enroll_fact("caf\u00e9", "espresso recipe", role_key="role:caf\u00e9"))
            self.assertTrue(mem_id.hot_excise("caf\u00e9"))
            self.assertFalse(mem_id.enroll_fact("cafe\u0301", "espresso recipe", role_key="role:cafe\u0301"))
            self.assertFalse(mem_id.enroll_fact("caf\u00e9\u200b", "espresso recipe", role_key="role:caf\u00e9\u200b"))
            self.assertFalse(mem_id.enroll_fact("c\u0430f\u00e9", "espresso recipe", role_key="role:c\u0430f\u00e9"))

        # F10: Unicode hyphens normalize to ASCII '-' so require_structured_id_hit blocks OOD codes!
        m10 = TwoWorldHybridMemory(4)
        m10.enroll_fact("doc1", "alpha server svc-1000-prod online")
        for sep in ("-", "\u2010", "\u2011", "\u2212", "\u2013", "\u2014", "\uff0d"):
            q = f"alpha server svc{sep}9999{sep}ghost"
            self.assertEqual(extract_structured_ids(q), ["svc-9999-ghost"])
            self.assertEqual(m10.retrieve_dual_rrf(q, require_structured_id_hit=True), [])

    def test_w1_10_s07_f05_two_stage_router_resurrection_vectors_blocked(self) -> None:
        rtr = TwoStageKeyHashArgusRouter(4)
        emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        emb_orth = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        self.assertTrue(rtr.enroll_skill("skill_alpha", emb, query_keys=["Secret Policy Alpha"], role_key="role:alpha"))
        self.assertTrue(rtr.hot_excise("skill_alpha"))

        # All 5 resurrection families must return False!
        self.assertFalse(rtr.enroll_skill("skill_alpha\u20d2", emb_orth))
        self.assertFalse(rtr.enroll_skill("skill_alpha\u0338", emb_orth))
        self.assertFalse(rtr.enroll_skill("skill_\u1d43lpha", emb_orth))
        self.assertFalse(rtr.enroll_skill("skill_\ua4eelpha", emb_orth))
        self.assertFalse(rtr.enroll_skill("skill_case_q", emb_orth, query_keys=["secret policy alpha"]))
        self.assertFalse(rtr.enroll_skill("skill_role_zwsp", emb_orth, role_key="role:\u200balpha"))
        self.assertFalse(rtr.enroll_skill("skill_role_cyr", emb_orth, role_key="role:\u0430lpha"))
        # Stage-2 centroid reuse blocked!
        self.assertFalse(rtr.enroll_skill("skill_centroid_clone", emb))

        # UTS #39 Greek, Cyrillic, Lisu, Coptic, Latin Small Caps confusables blocked!
        rtr2 = TwoStageKeyHashArgusRouter(4)
        self.assertTrue(rtr2.enroll_skill("ZONE_WAY_JUNCTION", emb))
        self.assertTrue(rtr2.hot_excise("ZONE_WAY_JUNCTION"))
        for variant in (
            "\u0396ONE_WAY_JUNCTION",   # Greek Z
            "ZO\u039dE_WAY_JUNCTION",   # Greek N
            "ZONE_WA\u03a5_JUNCTION",   # Greek Y
            "ZONE_\u051cAY_JUNCTION",   # Cyrillic W
            "ZONE_W\ua4eeY_JUNCTION",   # Lisu A
            "\u2c8cONE_WAY_JUNCTION",   # Coptic Z
            "\u1d22ONE_WAY_JUNCTION",   # Small Cap Z
        ):
            self.assertFalse(rtr2.enroll_skill(variant, emb_orth), f"Variant escaped: {variant!r}")

    def test_w1_10_s07_f06_bitemporal_gdpr_scrub_and_unicode_keys(self) -> None:
        st_u = BitemporalSupersessionStore()
        st_u.supersede("caf\u00e9", 1, 10, 1, b"gdpr_secret_nfc")
        st_u.supersede("cafe\u0301", 1, 10, 2, b"gdpr_secret_nfd_evader")
        removed = st_u.excise_key_range("caf\u00e9", 100)
        self.assertEqual(removed, 2)
        self.assertIsNone(st_u.serve("cafe\u0301"))
        self.assertFalse(st_u.supersede("cafe\u0301", 2, 10, 3, b"res_nfd"))
        self.assertFalse(st_u.supersede("caf\u00e9\u200b", 2, 10, 4, b"res_zwsp"))
        self.assertFalse(st_u.supersede("c\u0430f\u00e9", 2, 10, 5, b"res_cyr"))

        # Pre-excision deprecates_label scrubbed on excise_id!
        st_gdpr = BitemporalSupersessionStore()
        st_gdpr.supersede("user_profile", 1, 1, 10, b"GDPR_PII_SSN_123_45_6789")
        st_gdpr.supersede("user_profile", 2, 2, 11, b"updated_profile_v2", deprecates_label="GDPR_PII_SSN_123_45_6789")
        self.assertTrue(st_gdpr.excise_id(10))
        rule = st_gdpr.format_served_rule("user_profile") or ""
        self.assertNotIn("GDPR_PII_SSN_123_45_6789", rule)
        self.assertEqual(rule, "updated_profile_v2")
        # Cold twin without deprecates_label matches serving_digest() bit-identically (`Hot == Cold`)!
        cold = BitemporalSupersessionStore()
        cold.supersede("user_profile", 2, 2, 11, b"updated_profile_v2")
        self.assertEqual(st_gdpr.serving_digest(), cold.serving_digest())

        # Post-excision deprecates_label with RLO/delimiter or excised payload rejected!
        st_post = BitemporalSupersessionStore()
        st_post.supersede("user_k", 1, 1, 20, b"GDPR_SECRET_ALPHA")
        st_post.excise_key_range("user_k", 1)
        with self.assertRaises(ValueError):
            st_post.supersede("user_k", 2, 2, 21, b"safe_v2", deprecates_label="GDPR_SECRET_ALPHA] [injected:\u202e")
        with self.assertRaises(ValueError):
            st_post.supersede("user_k", 2, 2, 22, b"safe_v2", deprecates_label="GDPR_SECRET_ALPHA")
        # GDPR tier explicitly forbids deprecates_label
        with self.assertRaises(ValueError):
            st_post.supersede(
                "user_tier", 1, 1, 23, b"v1",
                deprecates_label="old_schema",
                revocability_tier=RevocabilityTier.SINGLE_RECORD_GDPR_EXACT_A2,
            )

    def test_w1_10_s07_f07_splice_loader_rejects_temp_sidecar_hijack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_temp = Path(td) / "fake_temp"
            fake_temp.mkdir()
            c_src = SRC_PKG / "csrc" / "jubilee_splice.c"
            src_hash = hashlib.sha256(c_src.read_bytes()).hexdigest()[:16]
            user_tag = str(os.getuid()) if hasattr(os, "getuid") else os.environ.get("USERNAME", "user")
            safe_tag = "".join(ch for ch in user_tag if ch.isalnum() or ch in ("_", "-")) or "user"
            cache_dir = fake_temp / f"jubilee_ai_native_cache_{safe_tag}"
            cache_dir.mkdir(parents=True, exist_ok=True)
            lib_path = cache_dir / f"jubilee_splice_{src_hash}.dll"
            pin_path = cache_dir / f"jubilee_splice_{src_hash}.dll.sha256"
            sub_bytes = (REAL_BINS_DIR / "brambling.dll").read_bytes()
            lib_path.write_bytes(sub_bytes)
            pin_path.write_text(hashlib.sha256(sub_bytes).hexdigest(), encoding="ascii")

            orig_gettempdir = sr._tempfile.gettempdir
            orig_cdll = sr._ctypes.CDLL
            dlopen_targets: list[str] = []

            def _spy_cdll(path_str: str, *_a, **_kw):
                dlopen_targets.append(path_str)
                raise OSError("SHOULD_NOT_BE_CALLED")

            sr._NATIVE_SPLICE_CACHE.pop("__audit_spy_f07__", None)
            try:
                sr._tempfile.gettempdir = lambda: str(fake_temp)  # type: ignore[assignment]
                sr._ctypes.CDLL = _spy_cdll  # type: ignore[assignment]
                got = sr.load_native_splice_lib(compiler="__audit_spy_f07__")
            finally:
                sr._tempfile.gettempdir = orig_gettempdir
                sr._ctypes.CDLL = orig_cdll
                sr._NATIVE_SPLICE_CACHE.pop("__audit_spy_f07__", None)

            self.assertIsNone(got)
            self.assertEqual(dlopen_targets, [])

    def test_w1_10_s07_f08_f09_no_pre_hwm_truncation_no_malleability_no_transplant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # F08: 1-bit flip in final committed EXCISE frame MUST NOT truncate events.wal!
            w8 = tdp / "wal_f08"
            g8 = LoomGuardedMemory(loom=self.loom, signing_key=SEED_A, wal_dir=w8)
            g8.admit_claim("c1", "src_p", "ka", "va", {"kind": "sheaf", "tables": CLEAN_TABLES})
            g8.admit_claim("c2", "src_p", "kb", "vb", {"kind": "sheaf", "tables": BAD_TABLES})
            g8.excise_tainted_source("src_p")
            corrupt = bytearray((w8 / "events.wal").read_bytes())
            corrupt[-1] ^= 0x01
            (w8 / "events.wal").write_bytes(bytes(corrupt))
            sz_before = (w8 / "events.wal").stat().st_size
            with self.assertRaisesRegex(RuntimeError, "rollback"):
                LoomGuardedMemory.recover(w8, SEED_A, loom=self.loom)
            self.assertEqual((w8 / "events.wal").stat().st_size, sz_before)

            # F09a: Malleated duplicate-key / trailing-whitespace JSON rejected!
            w9m = tdp / "wal_f09m"
            g9m = LoomGuardedMemory(loom=self.loom, signing_key=SEED_A, wal_dir=w9m)
            g9m.admit_claim("c1", "src_ok", "k_ok", "v_ok", {"kind": "sheaf", "tables": CLEAN_TABLES})
            f9m, _ = AtomicWALStore.iter_valid_delta_frames_with_end((w9m / "events.wal").read_bytes())
            s2, t2, p2 = f9m[1]
            malleated = b'{"op":"SMUGGLED_FAKE_OP", ' + p2[1:] + b"   "
            (w9m / "events.wal").write_bytes(
                AtomicWALStore.encode_delta_frame(*f9m[0]) + AtomicWALStore.encode_delta_frame(s2, t2, malleated)
            )
            with self.assertRaises(RuntimeError):
                LoomGuardedMemory.recover(w9m, SEED_A, loom=self.loom)

            # F09b: Cross-WAL transplant (WAL A -> WAL B sharing SEED_C) rejected!
            wa = tdp / "wal_f09_A"
            wb = tdp / "wal_f09_B"
            gb = LoomGuardedMemory(loom=self.loom, signing_key=SEED_C, wal_dir=wb)
            gb.admit_claim("c1", "src_p", "k1", "v1", {"kind": "sheaf", "tables": CLEAN_TABLES})
            gb.admit_claim("cb", "src_p", "kb", "vb", {"kind": "sheaf", "tables": BAD_TABLES})
            gb.excise_tainted_source("src_p")
            ga = LoomGuardedMemory(loom=self.loom, signing_key=SEED_C, wal_dir=wa)
            for idx in range(1, 5):
                ga.admit_claim(f"c{idx}", "src_p", f"k{idx}", f"v{idx}", {"kind": "sheaf", "tables": CLEAN_TABLES})
            shutil.copy2(wa / "events.wal", wb / "events.wal")
            shutil.copy2(wa / "epoch.hwm", wb / "epoch.hwm")
            with self.assertRaises((RuntimeError, ValueError)):
                LoomGuardedMemory.recover(wb, SEED_C, loom=self.loom)

    # ========================================================================
    # 2. W1-11-S05: Receipt Auditor v3.0 & v2.2 Key-Mode & Kill-Bar Gates
    # ========================================================================

    def test_w1_11_s05_f03_f04_receipt_auditor_blocks_dev_ephemeral_and_failed_kill_bars(self) -> None:
        live_tree = compute_engine_source_tree_sha256()
        root = RootCredential.from_seed(b"op77_w1_11_s05_root_seed", root_id="jubilee-root-v1")
        anchor = ExternalMonotonicAnchor.from_seed_material(b"op77_w1_11_s05_anchor_seed", witness_id="witness-01")
        store_key = "op77-w1-11-s05::ledger"
        tip = hashlib.sha256(b"tip_5").hexdigest()
        cp = anchor.publish_checkpoint(store_key, 5, 5, tip)
        paired = build_paired_benchmark_record(
            benchmark_id="strong_3seed",
            preregistered_seeds=[42, 101, 2026],
            per_seed_outcomes={s: ([1] * 80 + [0] * 20, [1] * 50 + [0] * 50) for s in (42, 101, 2026)},
            per_seed_min_diff={42: 1.2, 101: 1.3, 2026: 1.1},
            protocol_id="proto_v3",
            candidate_total_bytes=1024,
            candidate_total_flops=1000,
            baseline_total_bytes=1024,
            baseline_total_flops=1000,
        )

        def make_sr47(overrides=None):
            manifest = {"stages": ["stage1_probe"]}
            m_sha = sha256_bytes(canonical_json_bytes(manifest))
            kv_sha = sha256_bytes(b"kv_exact")
            payload = {
                "manifest_sha256": m_sha,
                "epistemic_tag": "LIVE_SINGLE_GPU_SILICON",
                "environment_anchors": {
                    "engine_source_tree_sha256": live_tree,
                    "kernel_source_sha256": live_tree,
                    "python_version": "3.14.6",
                    "driver_version": "560.35.03",
                    "cuda_version": "13.0",
                    "torch_version": "2.14.1+cu130",
                    "gpu_count": 1,
                },
                "stage1_probe": {"status": "PASS", "all_kill_bars_passed": True, "kill_bars": [{"name": "kb1", "passed": True}]},
                "tests": {
                    "c1": {"status": "PASS", "pinned_bitwise_mismatches": 0, "control_failed": True, "control_bitwise_mismatches": 12},
                    "c3": {"status": "PASS", "control_failed": True, "control_kv_byte_mismatches": 64, "cold_byte_mismatches": 0, "hot_kv_sha256": kv_sha, "cold_kv_sha256": kv_sha},
                    "c5": {"status": "UNMEASURED_ABSTAIN", "j_per_verified_test_gross": ABSTAIN_TOKEN, "j_per_verified_test_net_above_idle": ABSTAIN_TOKEN, "nvml_energy_start_mj": None, "nvml_energy_end_mj": None},
                },
                "paired_benchmarks": [copy.deepcopy(paired)],
                "external_anchor_witness": {"store_key": store_key, "local_epoch": 5, "local_tip_digest": tip, "checkpoint": cp.to_dict(), "local_integrity_ok": True},
            }
            if overrides:
                payload.update(overrides)
            p_sha = sha256_bytes(canonical_json_bytes(payload))
            env = {
                "root_id": root.root_id,
                "canonical_payload_sha256": p_sha,
                "hmac_signature": root.sign_receipt_payload(p_sha),
                "ed25519_public_key_hex": root.ed25519_public_key_hex(),
                "ed25519_signature": root.sign_receipt_ed25519(p_sha),
                "frozen_manifest": manifest,
                "payload": payload,
            }
            return env, m_sha

        def make_bench(overrides=None):
            manifest = {"engine_source_tree_sha256": live_tree, "stage_keys": ["stage1_bench"]}
            m_sha = sha256_bytes(canonical_json_bytes(manifest))
            payload = {
                "schema": "jubilee_v100_stage11_payload_v1",
                "manifest_sha256": m_sha,
                "engine_source_tree_sha256": live_tree,
                "epistemic_tag": "LIVE_SINGLE_GPU_SILICON",
                "hardware": {"gpu_name": "NVIDIA L4", "cuda": "13.0", "torch": "2.14.1+cu130", "python": "3.14.6", "compute_capability": [8, 9], "vram_gb": 24.0, "gpu_count": 1},
                "all_stages_passed": True,
                "stages": {"stage1_bench": {"status": "PASS", "all_kill_bars_passed": True, "kill_bars": [{"name": "kb1", "passed": True}]}},
                "paired_benchmarks": [copy.deepcopy(paired)],
                "external_anchor_witness": {"store_key": store_key, "local_epoch": 5, "local_tip_digest": tip, "checkpoint": cp.to_dict(), "local_integrity_ok": True},
            }
            if overrides:
                payload.update(overrides)
            p_bytes = canonical_json_bytes(payload)
            p_sha = sha256_bytes(p_bytes)
            env = {
                "schema": "jubilee_v100_stage11_signed_envelope_v1",
                "signing_mode": "ENV_PROVIDED",
                "signature_scheme": "ed25519",
                "ed25519_verified_offline": True,
                "canonical_payload_sha256": p_sha,
                "ed25519_public_key_hex": root.ed25519_public_key_hex(),
                "ed25519_signature_hex": ed.ed25519_sign(root._ed25519_seed(), p_bytes).hex(),
                "frozen_manifest": manifest,
                "payload": payload,
            }
            return env, m_sha

        def run_v3(env, m_sha):
            return audit_v3_receipt_envelope(
                env,
                expected_manifest_sha=m_sha,
                root_credential=root,
                expected_public_key_hex=root.ed25519_public_key_hex(),
                external_anchor=anchor,
                expected_anchor_public_key_hex=anchor.public_key_hex,
                expected_store_key=store_key,
            )

        # Positive controls still ACCEPT + publishable=True
        b_sr47, ms = make_sr47()
        r_sr47 = run_v3(b_sr47, ms)
        self.assertEqual(r_sr47["verdict"], "ACCEPT")
        self.assertTrue(r_sr47["publishable"])
        b_bench, mb = make_bench()
        r_bench = run_v3(b_bench, mb)
        self.assertEqual(r_bench["verdict"], "ACCEPT")
        self.assertTrue(r_bench["publishable"])

        # F03: DEV_CPU, EPHEMERAL_SESSION_CSPRNG_NON_PRODUCTION, NVIDIA_L4_GPU_CERT without GPU, v2.2 signing_key_mode
        e1, m1 = make_sr47({
            "epistemic_tag": "DEV_CPU",
            "environment_anchors": {"engine_source_tree_sha256": live_tree, "kernel_source_sha256": live_tree, "python_version": "3.14.6"},
            "signing_mode": "EPHEMERAL_SESSION_CSPRNG_NON_PRODUCTION",
            "key_origin": "EPHEMERAL_DEV_NON_PRODUCTION",
        })
        r1 = run_v3(e1, m1)
        self.assertEqual(r1["verdict"], "REJECT_ABSTAIN")
        self.assertFalse(r1["publishable"])

        e2, m2 = make_bench({
            "epistemic_tag": "DEV_CPU",
            "hardware": {"python": "3.14.6"},
            "signing_mode": "EPHEMERAL_SESSION_CSPRNG_NON_PRODUCTION",
            "key_origin": "EPHEMERAL_DEV_NON_PRODUCTION",
        })
        r2 = run_v3(e2, m2)
        self.assertEqual(r2["verdict"], "REJECT_ABSTAIN")
        self.assertFalse(r2["publishable"])

        e3, m3 = make_sr47({
            "epistemic_tag": "NVIDIA_L4_GPU_CERT",
            "environment_anchors": {"engine_source_tree_sha256": live_tree, "kernel_source_sha256": live_tree, "python_version": "3.14.6"},
        })
        r3 = run_v3(e3, m3)
        self.assertEqual(r3["verdict"], "REJECT_ABSTAIN")
        self.assertFalse(r3["publishable"])

        e4, m4 = make_sr47({"signing_key_mode": "DEV_CPU"})
        r4 = audit_signed_receipt_envelope(e4, expected_manifest_sha=m4, root_credential=root)
        self.assertEqual(r4["verdict"], "REJECT_ABSTAIN")

        # F04: Benchmark empty kill_bars / all_kill_bars_passed=False & SR-47 failed kill_bar entry
        e5, m5 = make_bench({
            "all_kill_bars_passed": False,
            "kill_bars": [],
            "stages": {"stage1_bench": {"status": "PASS", "all_kill_bars_passed": False, "kill_bars": []}},
        })
        r5 = run_v3(e5, m5)
        self.assertEqual(r5["verdict"], "REJECT_ABSTAIN")
        self.assertFalse(r5["publishable"])
        self.assertFalse(r5["checks"].get("NEG_08_all_kill_bars_passed"))

        e6, m6 = make_sr47({
            "stage1_probe": {"status": "PASS", "all_kill_bars_passed": True, "kill_bars": [{"name": "kb_safety", "passed": False, "status": "FAIL"}]}
        })
        r6 = run_v3(e6, m6)
        self.assertEqual(r6["verdict"], "REJECT_ABSTAIN")
        self.assertFalse(r6["publishable"])
        self.assertFalse(r6["checks"].get("NEG_08_all_kill_bars_passed"))

    # ========================================================================
    # 3. W1-11-S06: AtomicWALStore & ExternalMonotonicAnchor Hardening
    # ========================================================================

    def test_w1_11_s06_f01_crash_between_ext_anchor_and_local_hwm_converges(self) -> None:
        root = RootCredential.from_seed(b"op77-w1-11-s06-f01-root")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            anchor = ExternalMonotonicAnchor.from_seed_material(b"op77-f01-witness")
            led = TwoWorldLedger(root_credential=root, wal_dir=tdp, external_anchor=anchor)
            led.enroll_skill("sk_1", sha256_bytes(b"p1"))
            orig_awr = led.wal._atomic_write_replace

            def _fail_once(target, tmp, data):
                if Path(target).name == "epoch.hwm":
                    led.wal._atomic_write_replace = orig_awr  # type: ignore[method-assign]
                    raise OSError("SIMULATED_CRASH_BEFORE_LOCAL_HWM")
                return orig_awr(target, tmp, data)

            led.wal._atomic_write_replace = _fail_once  # type: ignore[method-assign]
            with self.assertRaises(OSError):
                led.enroll_skill("sk_2", sha256_bytes(b"p2"))
            # Recovery must have advanced LOCAL epoch.hwm to epoch 2 so offline local load works!
            local_hwm = AtomicWALStore.decode_hwm_anchor(
                (tdp / "epoch.hwm").read_bytes(), root_credential=root, schema_domain="ledger"
            )
            self.assertIsNotNone(local_hwm)
            self.assertEqual(local_hwm[1], 2)
            offline = TwoWorldLedger.load(tdp, root_credential=root)
            self.assertEqual(offline._tx_counter, 2)

    def test_w1_11_s06_f02_committed_delta_bitflip_not_truncated(self) -> None:
        root = RootCredential.from_seed(b"op77-w1-11-s06-f02-root")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            anchor = ExternalMonotonicAnchor.from_seed_material(b"op77-f02-witness")
            led = TwoWorldLedger(root_credential=root, wal_dir=tdp, wal_checkpoint_interval=64, external_anchor=anchor)
            for i in range(10):
                led.enroll_skill(f"sk_{i}", sha256_bytes(f"p_{i}".encode("utf-8")))
            ext_before = anchor.read_anchor(led.wal._store_key)
            raw_d = bytearray(led.wal.delta_path.read_bytes())
            raw_d[-5] ^= 0xFF
            led.wal.delta_path.write_bytes(bytes(raw_d))
            with self.assertRaisesRegex(ValueError, "WAL_DELTA_CORRUPTED"):
                led.enroll_skill("sk_10", sha256_bytes(b"p_10"))
            # External anchor must NOT advance past epoch 10!
            self.assertEqual(anchor.read_anchor(led.wal._store_key), ext_before)

    def test_w1_11_s06_f03_equivocating_commit_and_unvalidated_ledger_wal_blocked(self) -> None:
        root = RootCredential.from_seed(b"op77-w1-11-s06-f03-root")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            s = AtomicWALStore(tdp / "raw", root_credential=root)
            s.commit_image(1, AtomicWALStore.encode_image(1, b"v1", root_credential=root))
            s.append_delta_frame(0, 2, b"d2", snapshot_epoch=1, tip_digest="a" * 64)
            with self.assertRaisesRegex(ValueError, "ANTI_ROLLBACK_VIOLATION"):
                s.commit_image(2, AtomicWALStore.encode_image(2, b"evil_v2", root_credential=root))
            self.assertFalse(s.wal_path.exists())
            self.assertIsNotNone(s.recover())
            s.commit_image(3, AtomicWALStore.encode_image(3, b"v3", root_credential=root))

            # Part B: ledger-domain unvalidated wal.log MUST NOT overwrite state.bin
            da = tdp / "fork_a"
            db = tdp / "fork_b"
            la = TwoWorldLedger(root_credential=root, wal_dir=da, wal_checkpoint_interval=64)
            lb = TwoWorldLedger(root_credential=root, wal_dir=db, wal_checkpoint_interval=64)
            for i in range(8):
                la.enroll_skill(f"sk_{i}", sha256_bytes(f"v_{i}".encode("utf-8")))
                lb.enroll_skill(f"sk_{i}", sha256_bytes(f"v_{i}".encode("utf-8")))
            la.enroll_skill("good_a", sha256_bytes(b"good_a"))
            lb.enroll_skill("evil_b", sha256_bytes(b"evil_b"))
            evil_img9 = AtomicWALStore.encode_image(
                9, lb.serialize_state(tx_counter_override=9), root_credential=root, schema_domain="ledger"
            )
            (da / "wal.log").write_bytes(
                AtomicWALStore.encode_wal_record(9, evil_img9, root_credential=root, schema_domain="ledger")
            )
            la.wal.recover()
            dec = AtomicWALStore.decode_image((da / "state.bin").read_bytes(), root_credential=root, schema_domain="ledger")
            self.assertIsNotNone(dec)
            self.assertNotIn(b"evil_b", dec[1])
            reloaded = TwoWorldLedger.load(da, root_credential=root)
            self.assertIn("good_a", reloaded.cstar.project_to_serve())
            self.assertNotIn("evil_b", reloaded.cstar.project_to_serve())

    def test_w1_11_s06_f04_f08_f09_moved_dir_rollback_hwm_and_lock_guards(self) -> None:
        root = RootCredential.from_seed(b"op77-w1-11-s06-f04-root")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # F04: Copying stale (state.bin, epoch.hwm) to different dir fails closed!
            d_prod = tdp / "prod_store"
            d_copy = tdp / "moved_stale_store"
            anchor = ExternalMonotonicAnchor.from_seed_material(b"op77-f04-witness")
            led = TwoWorldLedger(root_credential=root, wal_dir=d_prod, external_anchor=anchor)
            led.enroll_skill("erased_victim", sha256_bytes(b"victim_secret"))
            shutil.copytree(d_prod, d_copy)
            led.excise_skill("erased_victim")
            with self.assertRaises(ValueError):
                TwoWorldLedger.load(d_copy, root_credential=root, external_anchor=anchor)
            # Even with explicit fail_closed_on_missing_anchor=False, authenticated wal_store_key blocks rollback!
            with self.assertRaisesRegex(ValueError, "ANTI_ROLLBACK"):
                TwoWorldLedger.load(
                    d_copy, root_credential=root, external_anchor=anchor, fail_closed_on_missing_anchor=False
                )

            # F08: Default-arg append_delta_frame enforces HWM, lstats delta_path, and rejects hardlinked .wal.lock!
            s1 = AtomicWALStore(tdp / "wd1", root_credential=root)
            s1.commit_image(5, AtomicWALStore.encode_image(5, b"v5", root_credential=root))
            with self.assertRaisesRegex(ValueError, "ANTI_ROLLBACK_VIOLATION"):
                s1.append_delta_frame(0, 1, b"stale_tx1")

            wd3 = tdp / "wd3"
            wd3.mkdir()
            alias = tdp / "lock_alias.bin"
            alias.write_bytes(b"x")
            os.link(str(alias), str(wd3 / ".wal.lock"))
            s3 = AtomicWALStore(wd3, root_credential=root)
            with self.assertRaisesRegex(ValueError, "UNSAFE_WAL_FILE"):
                s3.commit_image(1, AtomicWALStore.encode_image(1, b"ok", root_credential=root))

            # F09: Unauthenticated decode_hwm returns None on CATHHWM2 auth_mode == 1!
            bad_dom = b"\xff\xfe\xfd"
            forged_hwm = HWM_V2_MAGIC + bytes([1]) + (0).to_bytes(8, "little") + (999999).to_bytes(8, "little") + len(bad_dom).to_bytes(2, "little") + (0).to_bytes(2, "little") + bad_dom + (b"\x00" * 32)
            self.assertIsNone(AtomicWALStore.decode_hwm(forged_hwm))
            real_hwm = AtomicWALStore.encode_hwm_v2(1, 2, "a" * 64, root_credential=root, schema_domain="ledger")
            self.assertIsNone(AtomicWALStore.decode_hwm(real_hwm))
            self.assertEqual(AtomicWALStore.decode_hwm_anchor(real_hwm, root_credential=root, schema_domain="ledger"), (1, 2, "a" * 64))

    def test_w1_11_s06_f05_external_anchor_interprocess_and_link_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            real_dir = tdp / "ext_real"
            real_dir.mkdir()
            log_p = real_dir / "anchor.json"
            p1 = ExternalMonotonicAnchor.from_seed_material(b"op77-f05-witness", log_path=log_p)
            p1.publish_checkpoint("store_prod", 1, 1, "1" * 64)
            p2 = ExternalMonotonicAnchor.from_seed_material(b"op77-f05-witness", log_path=log_p)
            p1.publish_checkpoint("store_prod", 5, 5, "5" * 64)
            p1.publish_checkpoint("store_other", 1, 1, "9" * 64)
            # Stale instance p2 MUST reload under interprocess lock & reject rollback to epoch 2!
            with self.assertRaises(ExternalAnchorRollbackError):
                p2.publish_checkpoint("store_prod", 2, 2, "2" * 64)
            p3 = ExternalMonotonicAnchor.from_seed_material(b"op77-f05-witness", log_path=log_p)
            self.assertEqual(p3.latest_checkpoint("store_prod").commit_epoch, 5)
            self.assertIsNotNone(p3.latest_checkpoint("store_other"))
            ok_log, _ = verify_transparency_log(p3.export_log("store_prod"), expected_public_key_hex=p3.public_key_hex)
            self.assertTrue(ok_log)

            # Hardlink rejected
            hl_alias = tdp / "anchor_hl.json"
            os.link(str(log_p), str(hl_alias))
            with self.assertRaises(ExternalAnchorError):
                ExternalMonotonicAnchor.from_seed_material(b"op77-f05-witness", log_path=log_p)
            hl_alias.unlink()

            # NTFS directory junction rejected on Windows
            if os.name == "nt":
                junc_dir = tdp / "ext_junc"
                mk = subprocess.run(["cmd", "/c", "mklink", "/J", str(junc_dir), str(real_dir)], capture_output=True, text=True)
                if mk.returncode == 0:
                    try:
                        with self.assertRaises(ExternalAnchorError):
                            ExternalMonotonicAnchor.from_seed_material(b"op77-f05-witness", log_path=junc_dir / "anchor.json")
                    finally:
                        subprocess.run(["cmd", "/c", "rmdir", str(junc_dir)], capture_output=True)

    # ========================================================================
    # 4. W1-10-S06-F09: Q20ActuatorLatch 8-bit Epoch Wraparound Guard
    # ========================================================================

    def test_w1_10_s06_f09_q20_latch_requires_full_epoch_after_256(self) -> None:
        latch = Q20ActuatorLatch(u_cap=164)
        latch.commit_epoch(256)
        # Omitting frame_full_epoch at epoch >= 256 MUST fail closed!
        self.assertEqual(
            latch.evaluate_frame([1 << 20], [1 << 10], frame_epoch_byte=0, pulse_id=1, expected_pulse_id=1),
            (False, 0),
        )
        # Wrong full epoch rejected
        self.assertEqual(
            latch.evaluate_frame([1 << 20], [1 << 10], frame_epoch_byte=0, pulse_id=1, expected_pulse_id=1, frame_full_epoch=0),
            (False, 0),
        )
        # Exact full epoch 256 accepted!
        ok, cmd = latch.evaluate_frame([1 << 20], [1 << 10], frame_epoch_byte=0, pulse_id=1, expected_pulse_id=1, frame_full_epoch=256)
        self.assertTrue(ok)
        self.assertEqual(cmd, 32)

    # ========================================================================
    # 5. W1-01-S03: Planetary Privacy v10 & Reversible DP v6 Numerical Fixes
    # ========================================================================

    def test_w1_01_s03_f01_f02_pool_physical_units_both_grid_paths(self) -> None:
        c = 0.125
        for power in (10, 350):
            pool = CrossColumnRobustPrivatePool(1, 1, c, 1 << power, max_total_mu=2.0)
            for k in range(32):
                pool.enroll(str(k), np.zeros(1))
            pool.enroll("last", np.array([c]))

            def read_center():
                probe = _ZeroNoiseGen()
                res = pool.evaluate_private_certified_mean(2.0, 0.1, 1.0, rng=probe)
                n = res.private_count_estimate
                x = float(res.private_mean[0])
                return [n, n * x, n * (res.projected_square_max_eig + x * x)], probe.scales

            a, s_a = read_center()
            pool.excise("last")
            d, _ = read_center()
            jump = np.subtract(a, d)
            # Exact physical units: count jumps by 1, sum by C=1/8, second moment by C^2=1/64 on BOTH grid paths!
            np.testing.assert_allclose(jump, [1.0, c, c * c], atol=1e-13)
            self.assertAlmostEqual(s_a[1], c * s_a[0], places=12)
            self.assertAlmostEqual(s_a[2], c * c * s_a[0], places=12)

    def test_w1_01_s03_f03_f04_f05_f10_reversible_dp_v6_hardening(self) -> None:
        # F03: Empty bank live max is 0.0 (never proposed step 1.0), historical max preserved separately
        b = ReversibleDPSufficientStatBank(feature_dim=1, num_classes=2, renyi_mu_sq_cap=0.25)
        b.enroll_tenant("a", np.ones((1, 1)), np.array([0]))
        r1 = b.release_private_ridge(mu_release=0.25, rng_seed=7)
        self.assertFalse(r1.abstained)
        # F10: Sharp whitened symmetric Gram sensitivity gives sqrt(3/2) / 0.25!
        self.assertAlmostEqual(r1.sigma_noise, math.sqrt(1.5) / 0.25, places=12)
        b.excise_tenant("a")
        empty = b.release_private_ridge(mu_release=1.0, rng_seed=7)
        self.assertEqual(empty.max_tenant_renyi_spent, 0.0)
        self.assertAlmostEqual(empty.max_historical_renyi_spent, 1.0 / 16.0, places=15)

        # F04: Non-finite scale / weights raise ValueError WITHOUT advancing counter or debiting;
        # tiny positive spend never displays 0.0!
        for tiny_mu in (5e-324, 1e-308):
            bt = ReversibleDPSufficientStatBank(feature_dim=1, num_classes=2, renyi_mu_sq_cap=0.25)
            bt.enroll_tenant("a", np.ones((1, 1)), np.array([0]))
            with self.assertRaises(ValueError):
                bt.release_private_ridge(mu_release=tiny_mu, rng_seed=7)
            self.assertEqual(bt.release_counter, 0)
            self.assertEqual(bt._tenant_mu_sq_spent_q["a"], Fraction(0, 1))
        b_small = ReversibleDPSufficientStatBank(feature_dim=1, num_classes=2, renyi_mu_sq_cap=0.25)
        b_small.enroll_tenant("a", np.ones((1, 1)), np.array([0]))
        r_small = b_small.release_private_ridge(mu_release=1e-200, rng_seed=7)
        self.assertTrue(np.all(np.isfinite(r_small.weights)))
        self.assertGreater(r_small.max_tenant_renyi_spent, 0.0)

        # F05: Huge mu=1e155 abstains cleanly via exact Fraction comparison (no OverflowError!)
        bh = ReversibleDPSufficientStatBank(feature_dim=1, num_classes=2, renyi_mu_sq_cap=0.25)
        bh.enroll_tenant("a", np.ones((1, 1)), np.array([0]))
        rh = bh.release_private_ridge(mu_release=1e155, rng_seed=7)
        self.assertTrue(rh.abstained)
        self.assertEqual(rh.reason, "ABSTAIN_RENYI_ODOMETER_EXHAUSTED")
        self.assertEqual(bh.release_counter, 0)

    def test_w1_01_s03_f06_f07_f11_precision_banded_enclosures_taper_and_scale_errors(self) -> None:
        # F06: Exact directed enclosure on (2,0),(3,0),(2,1),(3,1) and perfect square (2^53+1)^2
        for T, B, exact_sq in ((2, 0, Fraction(2)), (3, 0, Fraction(3)), (2, 1, Fraction(4, 3)), (3, 1, Fraction(5, 3))):
            m = PrecisionBandedAccrualMechanism(T, B)
            lo, up, _ = m.analytic_bounds()
            self.assertLess(lo, up)
            self.assertLessEqual(Fraction(lo) * Fraction(lo), exact_sq)
            self.assertGreaterEqual(Fraction(up) * Fraction(up), exact_sq)
            self.assertGreaterEqual(Fraction(m.kappa) * Fraction(m.kappa), exact_sq)
        n53 = (1 << 53) + 1
        m_sq = PrecisionBandedAccrualMechanism(n53 * n53, 0)
        self.assertGreaterEqual(Fraction(m_sq.kappa) * Fraction(m_sq.kappa), Fraction(n53 * n53, 1))

        # F07: T=14, B=2 picks dyadic 53/64 taper (< 2.17) and caps lift_upper by narrower B=1 band (< 1.92)!
        m14 = PrecisionBandedAccrualMechanism(14, 2)
        self.assertLess(m14.kappa, 2.17)
        lo14, up14, _ = m14.analytic_bounds()
        self.assertLessEqual(lo14, up14)
        self.assertLess(up14, 1.92)

        # F11: Extreme tiny mu raises documented ValueError (never OverflowError) across B=0, 1, 2
        for B in (0, 1, 2):
            with self.assertRaises(ValueError):
                PrecisionBandedAccrualMechanism(3, B).sample_causal_noise(1, 1.0, 5e-324, np.random.default_rng(3))

    # ========================================================================
    # 6. Global Engine Invariants: Zero Asserts, ARGUS/Loom AST, Firewall
    # ========================================================================

    def test_global_engine_invariants_ast_and_public_dependency_allowlist(self) -> None:
        allowed_top = set(sys.stdlib_module_names) | {
            "jubilee_ai",
            "cryptography",
            "numpy",
            "pynvml",
            "sentence_transformers",
            "torch",
            "transformers",
            "triton",
        }
        py_files = sorted(SRC_PKG.glob("*.py"))
        self.assertEqual(len(py_files), 72)
        for pyf in py_files:
            raw = pyf.read_text(encoding="utf-8")
            tree = ast.parse(raw, filename=str(pyf))
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, ast.Assert, f"assert in {pyf.name}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(top, allowed_top, f"Unexpected external import {alias.name!r} in {pyf.name}")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    self.assertIn(top, allowed_top, f"Unexpected external import {node.module!r} in {pyf.name}")
        # Strict integer AST gate on integer_retrieval.py & loom_*.py
        for fname in ("integer_retrieval.py", "loom_v1.py", "loom_gate.py", "loom_adapters.py"):
            tree = ast.parse((SRC_PKG / fname).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, (ast.Assert, ast.Div), fname)
                self.assertFalse(isinstance(node, ast.Constant) and isinstance(node.value, float), fname)


if __name__ == "__main__":
    unittest.main()
