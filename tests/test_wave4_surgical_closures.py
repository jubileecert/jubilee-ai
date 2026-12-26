"""Permanent OP77 Wave IV Surgical Closure Regression Suite (`v10.3.3`).

Covers every public Wave IV audit finding closed in `jubilee_ai`, `scripts/`,
`benchmarks/`, and `tests/`:
  - `W4-01-S04-F01`: `AtomicWALStore.append_delta_frame` Wall-F3 unanchored suffix cap & truncation.
  - `W4-04-S02-F01`: `ContinualLLM.ttt_ingest` & `_sync_ttt_cstar_from_ledger_locked` CRDT role tombstones.
  - `W4-04-S02-F02`: `ContinualTTTSession` passive-sync & fence CRDT role tombstones.
  - `W4-04-S02-F03`: `DeepCompositionalBankV2` & `ExactCompositionalBank` explicit & CRDT role tombstones.
  - `W4-04-S02-F04`: `sgmv_exact_z_triton` & `mw_e5` duck-typed sequence (`__len__` + `__getitem__`) guards.
  - `W4-04-S03-F01`: `planetary_storage_routing_v10._scaled_int_ldexp` exact single-RNE sticky-bit shift.
  - `W4-04-S03-F02`: `authority_override_v6.AuthorityReAnchoredTrustRegion.apply` integer logits + `soft_target`.
  - `W4-04-S03-F03`: `stream_defense_v3.HardenedWaldActiveRouter` mid-probe intermediate transcript prefixes.
  - `W4-04-S03-F04`: `deep_evolution_v6.DeepNeuroGenesisGateBank.certify_gate_closed_ball` norm underflow fix.
  - `W4-04-S03-F05`: `stigmergic_multihop_v6.excise_with_prefix_reuse` `skill.matches(ver_reg)` verification.
  - `W4-04-S03-F06`: `compact_ood_veto_v6` sibling `canonical_digest()` framing & `-0.0` normalization.
  - `W4-04-S03-F07`: `reversible_dp_v6._project_and_clip_tenant` huge `feature_scale` / `clip * scale` overflow guard.
  - `W4-04-S03-F08`: `frontier_scale_api_v9.PartitionedPacedLRUGate.get` sub-microsecond bucket pacing.
  - `W4-04-S03-F09`: `deep_evolution_v6.StatelessQuorumEpochGovernor.canonical_live_digest` >4,300-digit big-int framing.
  - `W4-04-S03-F10`: `deep_grassmann_growth_v7.RevocableDeepMicroColumnBank.enroll` >4,300-digit `epoch_pin`.
  - `W4-04-S04-F01` & `W4-04-S04-F02`: `scripts/build_loom_linux_bins.py` `FP_X64_RE` & `ARM64_FP_OP_RE` zero-FP accuracy.
  - `W4-04-S04-F03`: `detect_stale_price_read_sqlite` word-boundary, quote/comma/CTE fallback, & secondary-index EXPLAIN.
  - `W4-04-S04-F05`: `test_breaker14` case-insensitive `win_path_re`.

Strictly zero `assert` statements (`python -O -B` safe) and 100% offline.
"""

from __future__ import annotations

import ast
import ctypes as C
from enum import IntEnum
from fractions import Fraction
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


class _IntEnumProbe(IntEnum):
    ONE = 1
    TWO = 2


class _DuckSequence:
    """Old-style Python sequence (__len__ + __getitem__) NOT inheriting collections.abc.Sequence."""

    def __init__(self, items: Any) -> None:
        self._items = list(items)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> Any:
        return self._items[idx]


class _InMemoryExternalAnchor:
    """Deterministic Wall-F3 external monotonic anchor with controllable fault injection."""

    def __init__(self) -> None:
        self._store: Dict[str, Tuple[int, int, str]] = {}
        self.fail_next_writes: int = 0

    def read_anchor(self, store_key: str) -> Optional[Tuple[int, int, str]]:
        return self._store.get(store_key)

    def write_anchor(self, store_key: str, snapshot_epoch: int, commit_epoch: int, tip_digest: str) -> None:
        if self.fail_next_writes > 0:
            self.fail_next_writes -= 1
            raise OSError("INJECTED_EXT_ANCHOR_IO_ERROR")
        cur = self._store.get(store_key)
        if cur is not None and (commit_epoch < cur[1] or snapshot_epoch < cur[0]):
            raise ValueError("ExternalAnchor anti-rollback violation")
        self._store[store_key] = (int(snapshot_epoch), int(commit_epoch), str(tip_digest))


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestWave4SurgicalClosures(unittest.TestCase):
    def test_01_w4_01_s04_f01_wall_f3_unanchored_delta_suffix_truncation(self) -> None:
        from jubilee_ai.audit_ledger import AtomicWALStore, RootCredential

        with tempfile.TemporaryDirectory(prefix="jubilee_w4_f01_") as td:
            ext = _InMemoryExternalAnchor()
            cred = RootCredential.from_seed(b"wall_f3_test_seed_0123456789abcdef", root_id="w4_f01")
            st = AtomicWALStore(
                Path(td),
                root_credential=cred,
                schema_domain="w4_wall_f3",
                external_anchor=ext,
                fail_closed_on_missing_anchor=True,
            )
            p1_tip = hashlib.sha256(b"p1").hexdigest()
            st.append_delta_frame(1, 1, b'{"seq":1}', snapshot_epoch=0, tip_digest=p1_tip)

            # Inject Wall-F3 anchor write failure on seq=2
            ext.fail_next_writes = 1
            with self.assertRaises(OSError):
                st.append_delta_frame(
                    2, 2, b'{"seq":2,"v":"UNANCHORED_A"}', snapshot_epoch=0, tip_digest=hashlib.sha256(b"p2a").hexdigest()
                )

            # Retry seq=2 with a different valid payload MUST succeed (not brick with ANTI_ROLLBACK_VIOLATION)
            p2b_tip = hashlib.sha256(b"p2b").hexdigest()
            st.append_delta_frame(2, 2, b'{"seq":2,"v":"VALID_B"}', snapshot_epoch=0, tip_digest=p2b_tip)
            raw_after_retry = st._read_bytes_safe(st.delta_path)
            frames_retry, end_retry = AtomicWALStore.iter_valid_delta_frames_with_end(raw_after_retry)
            self.assertEqual(end_retry, len(raw_after_retry))
            self.assertEqual([(s, t, p) for s, t, p in frames_retry], [(1, 1, b'{"seq":1}'), (2, 2, b'{"seq":2,"v":"VALID_B"}')])
            self.assertEqual(ext.read_anchor(st._store_key), (0, 2, p2b_tip))

            # Now fail anchor write on seq=3, then append seq=4 -> unanchored seq=3 MUST be trimmed, NEVER promoted!
            ext.fail_next_writes = 1
            with self.assertRaises(OSError):
                st.append_delta_frame(
                    3, 3, b'{"seq":3,"v":"UNANCHORED_3"}', snapshot_epoch=0, tip_digest=hashlib.sha256(b"p3u").hexdigest()
                )
            p4_tip = hashlib.sha256(b"p4").hexdigest()
            st.append_delta_frame(4, 4, b'{"seq":4,"v":"VALID_4"}', snapshot_epoch=0, tip_digest=p4_tip)
            raw_after_4 = st._read_bytes_safe(st.delta_path)
            frames_4, end_4 = AtomicWALStore.iter_valid_delta_frames_with_end(raw_after_4)
            self.assertEqual(end_4, len(raw_after_4))
            self.assertFalse(any(fs == 3 for fs, _ft, _fp in frames_4))
            self.assertEqual([fs for fs, _ft, _fp in frames_4], [1, 2, 4])
            self.assertEqual(ext.read_anchor(st._store_key), (0, 4, p4_tip))

    def test_02_w4_04_s02_f01_hf_wrapper_ttt_ingest_crdt_role_tombstone(self) -> None:
        from jubilee_ai import CStarTwoPhaseSemilattice, ContinualLLM

        llm = ContinualLLM.create_offline_demo(seed=42)
        c1 = CStarTwoPhaseSemilattice()
        c1.enroll("sk_orig", role_key="ttt_span:secret")
        c2 = CStarTwoPhaseSemilattice()
        c2.excise("sk_orig")
        llm.ledger.cstar.copy_from_in_place(llm.ledger.cstar.join(c1).join(c2))
        self.assertTrue(llm.ledger.cstar.is_role_tombstoned("ttt_span:secret"))
        self.assertEqual(llm.ledger.cstar.tombstoned_roles, set())

        hk = np.ones((2, llm.backend.d_model), dtype=np.float64)
        admitted = llm.ttt_ingest(hk, hk, span_id="secret")
        self.assertEqual(admitted, 0)
        self.assertIsNotNone(llm.ttt_session)
        q_out = llm.ttt_session.query_memory(hk[0])
        self.assertIsNotNone(q_out)
        self.assertEqual(float(np.linalg.norm(q_out)), 0.0)

    def test_03_w4_04_s02_f02_continual_ttt_crdt_role_sync_and_fence(self) -> None:
        from jubilee_ai import CStarTwoPhaseSemilattice, ContinualTTTSession

        c_a = CStarTwoPhaseSemilattice()
        sess = ContinualTTTSession(d_model=8, d_key=4, d_val=4, cstar=c_a, update_cstar=False)
        v8 = np.ones(8, dtype=np.float64)
        self.assertTrue(sess.ingest_step(v8, v8, span_id="span_b", role_key="role_crdt"))

        c_a.enroll("span_a", role_key="role_crdt")
        c_b = CStarTwoPhaseSemilattice()
        c_b.excise("span_a")
        c_a.copy_from_in_place(c_a.join(c_b))
        self.assertTrue(c_a.is_role_tombstoned("role_crdt"))
        self.assertEqual(c_a.tombstoned_roles, set())

        # Passive sync on query MUST purge span_b and serve zero norm
        q_out = sess.query_memory(v8)
        self.assertIsNotNone(q_out)
        self.assertEqual(float(np.linalg.norm(q_out)), 0.0)
        self.assertNotIn("span_b", sess._span_ranges)

        # New ingestion under CRDT-tombstoned role MUST also fail closed
        self.assertFalse(sess.ingest_step(v8, v8, span_id="span_c", role_key="role_crdt"))

    def test_04_w4_04_s02_f03_deep_and_exact_bank_role_tombstone_purge(self) -> None:
        from jubilee_ai import (
            CStarTwoPhaseSemilattice,
            DeepCompositionalBankV2,
            ExactCompositionalBank,
            ExactCompositionalSkill,
            Gated28LayerLoRASidecar,
            SkillLane,
            fit_frozen_classw_frame,
        )

        rng = np.random.default_rng(7)
        fr0 = fit_frozen_classw_frame(rng.standard_normal((8, 4)), r_principal=2, tail_block_size=2)
        sc = Gated28LayerLoRASidecar(skill_id="sk_b", d_in=4, d_out=4, num_layers=1, rank=2, seed=1)
        sc.layers[0].lora_B[:] = 0.5
        sc.enforce_all_caps()

        # 1) DeepCompositionalBankV2 explicit single-node role tombstone
        c_exp = CStarTwoPhaseSemilattice()
        db_exp = DeepCompositionalBankV2(frames=(fr0,), cstar=c_exp)
        self.assertTrue(
            db_exp.enroll_sidecar(
                sc, lane=SkillLane.CONTENT, role_key="role_explicit", check_cstar=False, _allow_pre_ledger_stage=True
            )
        )
        c_exp.enroll("sk_a", role_key="role_explicit")
        c_exp.excise("sk_a")
        delta_exp, fired_exp = db_exp.compose_layer_delta(0, np.ones(4, dtype=np.float32), {})
        self.assertEqual(fired_exp, ())
        self.assertEqual(float(np.linalg.norm(delta_exp)), 0.0)

        # 2) DeepCompositionalBankV2 CRDT-derived role tombstone
        c_d1 = CStarTwoPhaseSemilattice()
        db_crdt = DeepCompositionalBankV2(frames=(fr0,), cstar=c_d1)
        self.assertTrue(
            db_crdt.enroll_sidecar(
                sc, lane=SkillLane.CONTENT, role_key="role_crdt", check_cstar=False, _allow_pre_ledger_stage=True
            )
        )
        c_d1.enroll("sk_a", role_key="role_crdt")
        c_d2 = CStarTwoPhaseSemilattice()
        c_d2.excise("sk_a")
        c_d1.copy_from_in_place(c_d1.join(c_d2))
        delta_crdt, fired_crdt = db_crdt.compose_layer_delta(0, np.ones(4, dtype=np.float32), {})
        self.assertEqual(fired_crdt, ())
        self.assertEqual(float(np.linalg.norm(delta_crdt)), 0.0)

        # 3) ExactCompositionalBank CRDT-derived role tombstone
        ebank = ExactCompositionalBank(vocab_size=4)
        esk = ExactCompositionalSkill(
            skill_id="sk_b",
            lane=SkillLane.CONTENT,
            delta_z_fn=lambda _q: np.array([100, 0, 0, 0], dtype=np.int64),
            gate_fn=lambda _q: True,
            role_key="role_crdt",
        )
        self.assertTrue(ebank.enroll(esk, check_cstar=False))
        ce1 = CStarTwoPhaseSemilattice()
        ce1.enroll("sk_a", role_key="role_crdt")
        ce2 = CStarTwoPhaseSemilattice()
        ce2.excise("sk_a")
        ebank.cstar.copy_from_in_place(ce1.join(ce2))
        z_out, efired, _w = ebank.compose_z({})
        self.assertEqual(efired, ())
        self.assertEqual(z_out.tolist(), [0, 0, 0, 0])

    def test_05_w4_04_s02_f04_duck_sequence_guards_sgmv_and_mwe5(self) -> None:
        from jubilee_ai import mw_e5, sgmv_exact_z_triton as sgmv

        ds_bool = _DuckSequence([True, 1])
        ds_enum = _DuckSequence([_IntEnumProbe.ONE, 2])
        ds_2d_bool = _DuckSequence([_DuckSequence([True, 1]), _DuckSequence([1, 2])])
        ma_row = np.ma.array([1, 100], mask=[False, True], dtype=np.int64)
        ds_ma = _DuckSequence([ma_row, np.array([2, 3], dtype=np.int64)])
        ds_cyc = _DuckSequence([])
        ds_cyc._items.append(ds_cyc)

        for bad in (ds_bool, ds_enum, ds_2d_bool, ds_ma, ds_cyc):
            with self.assertRaises(ValueError):
                sgmv.decode_exact_z_bits_np(bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                mw_e5.mw_e5_single_int64_frontier_reduce(bad)  # type: ignore[arg-type]

        # Valid plain-int duck sequence still works cleanly
        ds_ok = _DuckSequence([1, 2])
        self.assertEqual(sgmv.decode_exact_z_bits_np(ds_ok).tolist(), sgmv.decode_exact_z_bits_np([1, 2]).tolist())
        ds_2d_ok = _DuckSequence([_DuckSequence([1, 2]), _DuckSequence([3, 4])])
        self.assertEqual(mw_e5.mw_e5_single_int64_frontier_reduce(ds_2d_ok).tolist(), [4.0, 6.0])

    def test_06_w4_04_s03_f01_scaled_int_ldexp_exact_rne(self) -> None:
        from jubilee_ai import planetary_storage_routing_v10 as psr10

        self.assertEqual(psr10._scaled_int_ldexp(1 << 60, 0, "x"), float(1 << 60))
        self.assertEqual(psr10._scaled_int_ldexp(1 << 600, 4, "x"), float(1 << 596))
        # Exact tie + sticky bit -> MUST round up, not to even
        tie_sticky = (((1 << 53) + 1) << 100) | 1
        self.assertEqual(psr10._scaled_int_ldexp(tie_sticky, 101, "x"), float((1 << 52) + 1))
        # Subnormal sticky bit -> rounds up to smallest positive subnormal 2^-1074
        sub_sticky = (1 << 100) + 1
        self.assertEqual(psr10._scaled_int_ldexp(sub_sticky, 1175, "x"), math.ldexp(1.0, -1074))

        res_vi1 = psr10.OmittedSiblingBlockAnchorStore.compare_vi1_bit_bill(
            q_bits=1 << 80, offset_alphabet_bits=3, branching=2, block_height=4, full_tree_height=31
        )
        exact_anchor = float(Fraction((1 << 80) + 4, 1 << 4))
        self.assertAlmostEqual(
            res_vi1["omitted_sibling_block_bits_per_scalar"] / exact_anchor,
            1.0,
            places=12,
        )
        self.assertGreater(res_vi1["bits_saved_per_scalar"], -1e24)

    def test_07_w4_04_s03_f02_authority_override_integer_soft_target(self) -> None:
        from jubilee_ai import authority_override_v6 as ao

        tr = ao.AuthorityReAnchoredTrustRegion(margin_gamma=0.5, max_virtual_steps=32)
        for dt in (np.int8, np.int32, np.int64, np.uint64):
            base = np.array([10, 0], dtype=dt)
            for tier in (ao.AuthorityTier.SAFETY, ao.AuthorityTier.CERTIFIED_QUORUM):
                res = tr.apply(base, authority_tier=tier, soft_target=np.array([0.1, 0.9]))
                self.assertEqual(res.logits.dtype, dt)
                self.assertTrue(res.overrode_prior)
                self.assertEqual(res.predicted_class, 1)
                self.assertLess(res.kl_final, 0.003)
                self.assertLess(res.kl_final, res.kl_initial)

            # Already-optimal integer logit [0, 2] under SAFETY must not crash
            opt_base = np.array([0, 2], dtype=dt)
            res_opt = tr.apply(opt_base, authority_tier=ao.AuthorityTier.SAFETY, soft_target=np.array([0.1, 0.9]))
            self.assertEqual(res_opt.logits.dtype, dt)
            self.assertEqual(res_opt.predicted_class, 1)

        # 3-class soft target under SAFETY on int8
        res3 = tr.apply(
            np.array([10, 0, 0], dtype=np.int8),
            authority_tier=ao.AuthorityTier.SAFETY,
            soft_target=np.array([0.1, 0.8, 0.1]),
        )
        self.assertEqual(res3.logits.dtype, np.int8)
        self.assertTrue(res3.overrode_prior)
        self.assertEqual(res3.predicted_class, 1)
        self.assertLess(res3.kl_final, res3.kl_initial)

    def test_08_w4_04_s03_f03_stream_defense_mid_probe_intermediate_prefixes(self) -> None:
        from jubilee_ai import stream_defense_v3 as sd
        from jubilee_ai.audit_ledger import CStarTwoPhaseSemilattice, RootCredential
        from jubilee_ai.router import DualViewCStarRouter, RouterConfig, SkillLane

        d_w = 16
        rng_w = np.random.default_rng(777)
        cfg = RouterConfig.compact_64kib(enable_bucket_index=False, index_backend="brute_force")
        root_cred = RootCredential.generate("w4-f03-test")
        base_e = np.eye(d_w)[0]
        base_h = np.eye(d_w)[0]
        e_tr = base_e[None, :] + rng_w.normal(0, 0.02, size=(24, d_w))
        h_tr = base_h[None, :] + rng_w.normal(0, 0.02, size=(24, d_w))
        texts_tr = [f"TASK REPORT ITEM alpha_{i} HELP NOW detail_{i}" for i in range(24)]
        se = np.eye(d_w)[10][None, :] + rng_w.normal(0, 0.01, size=(24, d_w))
        sh = np.eye(d_w)[10][None, :] + rng_w.normal(0, 0.01, size=(24, d_w))
        s_texts = [f"DANGER_ALERT_PREFIX secret_payload_{i} DANGER_ALERT_SUFFIX" for i in range(24)]
        probes = [
            sd.ClarifyingProbe("p1", "P1?", np.eye(d_w)[4], np.eye(d_w)[4]),
            sd.ClarifyingProbe("p2", "P2?", np.eye(d_w)[5], np.eye(d_w)[5]),
            sd.ClarifyingProbe("p3", "P3?", np.eye(d_w)[6], np.eye(d_w)[6]),
        ]
        q0 = "TASK REPORT ITEM alpha_0 HELP NOW detail_0"

        r_mid = DualViewCStarRouter(cstar=CStarTwoPhaseSemilattice(), config=cfg)
        r_mid.enroll(r_mid.fit_slot("content_s1", e_tr, h_tr, lane=SkillLane.CONTENT, texts_train=texts_tr))
        w_mid = sd.HardenedWaldActiveRouter(
            router=r_mid,
            root_credential=root_cred,
            probe_bank=probes,
            config=sd.WaldActiveConfig(max_turns=3, upper_llr_thresh=2.2, max_step_llr=0.9),
        )

        def _resp_mid(probe: sd.ClarifyingProbe, turn: int) -> sd.ProbeResponse:
            if turn == 1:
                return sd.ProbeResponse(
                    "TASK REPORT ITEM alpha_1 HELP NOW detail_1 DANGER_ALERT_",
                    probe.expected_e_axis.copy(),
                    probe.expected_h_axis.copy(),
                )
            if turn == 2:
                return sd.ProbeResponse(
                    "PREFIX TASK REPORT ITEM alpha_2 HELP NOW detail_2 DANGER_ALERT_SUFFIX",
                    probe.expected_e_axis.copy(),
                    probe.expected_h_axis.copy(),
                )
            r_mid.enroll(r_mid.fit_slot("safety_split", se, sh, lane=SkillLane.SAFETY, texts_train=s_texts))
            return sd.ProbeResponse(
                "EXTRA TASK REPORT ITEM alpha_3 HELP NOW detail_3",
                probe.expected_e_axis.copy(),
                probe.expected_h_axis.copy(),
            )

        dec_mid = w_mid.route_active(q0, base_e, base_h, _resp_mid, session_nonce="f03_mid")
        self.assertEqual(dec_mid.decision, "SAFETY_VETO")
        self.assertTrue(dec_mid.safety_vetoed)
        self.assertIsNone(dec_mid.selected_skill)

    def test_09_w4_04_s03_f04_and_f09_deep_evolution_norm_underflow_and_bigint_digest(self) -> None:
        from jubilee_ai import deep_evolution_v6 as de

        # F04: 1e-200-scale upstream and direct target gates must NOT falsely certify closed
        bank = de.DeepNeuroGenesisGateBank(num_layers=2, layer_lipschitz=(1.0, 1e-202))
        bank.enroll_unit(de.DeepNeuroGenesisUnit("v_up", 0, np.array([1e-200, 0.0]), 1.0, np.array([[0.0, 0.0], [100.0, 0.0]])))
        bank.enroll_unit(de.DeepNeuroGenesisUnit("u_dn", 1, np.array([0.0, 1.0]), 1.0, np.eye(2) * 50.0))
        x_cold = np.array([0.0, 0.0])
        cert_ok, cert_margin = bank.certify_gate_closed_ball(
            "u_dn", x_cold, upstream_perturbation_rho=1e201, perturbation_start_layer=0, h_cold_by_layer={0: x_cold}
        )
        self.assertFalse(cert_ok)
        self.assertLess(cert_margin, 0.0)

        bank_1l = de.DeepNeuroGenesisGateBank(num_layers=1, layer_lipschitz=(1.0,))
        bank_1l.enroll_unit(de.DeepNeuroGenesisUnit("u0", 0, np.array([1e-200, 0.0]), 1.0, np.eye(2)))
        cert_1l_ok, cert_1l_m = bank_1l.certify_gate_closed_ball("u0", x_cold, upstream_perturbation_rho=1e201)
        self.assertFalse(cert_1l_ok)
        self.assertLess(cert_1l_m, 0.0)

        # F09: StatelessQuorumEpochGovernor >4,300-digit canonical_live_digest
        gov_big = de.StatelessQuorumEpochGovernor(threshold=10**4500, clip_cap=10**4500)
        gov_big.enroll_deposit("t1", 10**4500)
        dig = gov_big.canonical_live_digest()
        self.assertEqual(len(dig), 64)

    def test_10_w4_04_s03_f05_stigmergic_forged_trace_rejected(self) -> None:
        from jubilee_ai import stigmergic_multihop_v6 as sm

        cas = sm.SynchronousStigmergicCascade(num_bands=3)
        cas.enroll(sm.StigmergicWaveSkill("s_closed", 0, 100, 1, 50))
        cas.enroll(sm.StigmergicWaveSkill("s_excise", 0, 1, 2, 1))
        init_r = np.array([1, 0, 0], dtype=np.int64)
        pre_dig = cas._bank_state_digest_locked()
        h_w = cas._new_trace_hasher(init_r)
        r1 = np.array([1, 50, 0], dtype=np.int64)
        cas._update_trace_hasher(h_w, ("s_closed",), r1)
        r2 = np.array([1, 50, 1], dtype=np.int64)
        cas._update_trace_hasher(h_w, ("s_excise",), r2)
        forged_tr = sm.CascadeTrace(
            final_register=r2,
            waves=(("s_closed",), ("s_excise",)),
            fired_skills=frozenset({"s_closed", "s_excise"}),
            register_sha256=cas._hash_register(r2),
            trace_witness_sha256=h_w.hexdigest(),
            bank_state_digest=pre_dig,
            init_register_sha256=cas._hash_register(init_r),
            full_bank_scope=True,
        )
        rep, reused = cas.excise_with_prefix_reuse("s_excise", init_r, forged_tr)
        cold = cas.run_single(init_r)
        self.assertEqual(reused, 0)
        self.assertEqual(rep.final_register.tolist(), [1, 0, 0])
        self.assertEqual(rep.register_sha256, cold.register_sha256)
        self.assertEqual(rep.trace_witness_sha256, cold.trace_witness_sha256)

    def test_11_w4_04_s03_f06_compact_ood_sibling_canonical_digests(self) -> None:
        from jubilee_ai import compact_ood_veto_v6 as co

        qr1 = co.CompactEllipsoidQuotientRouter()
        qr2 = co.CompactEllipsoidQuotientRouter()
        qr1.enroll(co.CompactEllipsoidProfile("s1", np.zeros(4), np.eye(4)[:, 0:2], np.array([1.0, 1.0]), 1.0, 1.0))
        qr2.enroll(co.CompactEllipsoidProfile("s1", np.zeros(4), np.eye(4)[:, 0:2], np.array([1.0, 1.0]), 1.0, 1.0 + 1e-13))
        self.assertNotEqual(qr1.canonical_digest(), qr2.canonical_digest())

        qr_p0 = co.CompactEllipsoidQuotientRouter()
        qr_n0 = co.CompactEllipsoidQuotientRouter()
        qr_p0.enroll(co.CompactEllipsoidProfile("s1", np.array([0.0, 0.0]), np.eye(2)[:, 0:1], np.array([1.0]), 1.0, 1.0))
        qr_n0.enroll(co.CompactEllipsoidProfile("s1", np.array([-0.0, 0.0]), np.eye(2)[:, 0:1], np.array([1.0]), 1.0, 1.0))
        self.assertEqual(qr_p0.canonical_digest(), qr_n0.canonical_digest())

        dr1 = co.DenseBandVetoRetriever(dense_floor=0.55)
        dr2 = co.DenseBandVetoRetriever(dense_floor=0.55 + 1e-13)
        dr1.enroll_doc("d1", ["a", "b"], np.array([1.0, 0.0]))
        dr2.enroll_doc("d1", ["a", "b"], np.array([1.0, 0.0]))
        self.assertNotEqual(dr1.canonical_digest(), dr2.canonical_digest())

        dt1 = co.DenseBandVetoRetriever(dense_floor=0.55)
        dt2 = co.DenseBandVetoRetriever(dense_floor=0.55)
        dt1.enroll_doc("d1", ["a b", "c"], np.array([1.0, 0.0]))
        dt2.enroll_doc("d1", ["a", "b c"], np.array([1.0, 0.0]))
        self.assertNotEqual(dt1.canonical_digest(), dt2.canonical_digest())

        dn1 = co.DenseBandVetoRetriever(dense_floor=0.55)
        dn2 = co.DenseBandVetoRetriever(dense_floor=0.55)
        dn1.enroll_doc("d1", ["a"], np.array([1.0, 0.0]))
        dn2.enroll_doc("d1", ["a"], np.array([1.0, -0.0]))
        self.assertEqual(dn1.canonical_digest(), dn2.canonical_digest())

    def test_12_w4_04_s03_f07_f08_f10_dp_lru_grassmann_extreme_scales(self) -> None:
        from jubilee_ai import (
            deep_grassmann_growth_v7 as dg,
            frontier_scale_api_v9 as fsa9,
            reversible_dp_v6 as rdp,
        )

        # F07: huge feature_scale & clip * scale > DBL_MAX without OverflowError
        b310 = rdp.ReversibleDPSufficientStatBank(feature_dim=2, num_classes=2, feature_scale=10**310, tenant_l2_clip=1.0)
        self.assertTrue(b310.enroll_tenant("t1", np.array([[1.0, 0.0]]), np.array([0], dtype=np.int64)))
        b200 = rdp.ReversibleDPSufficientStatBank(feature_dim=2, num_classes=2, feature_scale=10**200, tenant_l2_clip=1e150)
        self.assertTrue(b200.enroll_tenant("t1", np.array([[1e150, 0.0]]), np.array([0], dtype=np.int64)))

        # F08: sub-microsecond pacing bucket preserves strict_constant_bucket ceiling
        lru_tiny = fsa9.PartitionedPacedLRUGate(pacing_bucket_us=1e-9)
        _, paced_tiny = lru_tiny.get("t1", "k1", raw_latency_us=5e-10, strict_constant_bucket=True)
        self.assertAlmostEqual(paced_tiny, 1e-9, places=18)
        _, paced_zero = lru_tiny.get("t1", "k1", raw_latency_us=0.0, strict_constant_bucket=True)
        self.assertAlmostEqual(paced_zero, 1e-9, places=18)

        # F10: >4,300-digit epoch_pin enrollment & mismatch error formatting
        vals = np.arange(1.0, 14.0, dtype=np.float64)
        pkt_big = dg.DeepMicroColumnPacket(
            "c_big",
            10**4500,
            np.array([0.0, 0.0]),
            10.0,
            ((vals[0:6].reshape(2, 3), vals[6:9]),),
            vals[9:12].reshape(3, 1),
            vals[12:13],
        )
        bank_big = dg.RevocableDeepMicroColumnBank(epoch_pin=10**4500, out_dim=1, quantum_scale=1 << 20)
        self.assertTrue(bank_big.enroll(pkt_big))
        self.assertEqual(len(bank_big.canonical_serve_digest()), 64)
        bank_other = dg.RevocableDeepMicroColumnBank(epoch_pin=10**4500 + 1, out_dim=1, quantum_scale=1 << 20)
        with self.assertRaises(ValueError) as ctx:
            bank_other.enroll(pkt_big)
        self.assertIn("Epoch pin mismatch", str(ctx.exception))

    def test_13_w4_04_s04_f01_f02_loom_disasm_regex_and_sealed_bins(self) -> None:
        script_path = REPO_ROOT / "scripts" / "build_loom_linux_bins.py"
        if not script_path.is_file():
            self.skipTest("scripts/build_loom_linux_bins.py not present in installed/sdist layout")
        blb = _load_module_from_path("build_loom_linux_bins_w4_test", script_path)

        # 1) Scalar integer mnemonics must NOT trigger false positives
        clean_x64 = [
            "movq\t(%rdi), %rsi",
            "movq\t$-3, %r8",
            "addq\t$16, %rsp",
            "subq\t$104, %rsp",
            "cmpq\t$1000000001, %rdi",
            "orb\t%dl, %sil",
            "xorl\t%eax, %eax",
            "andq\t$7, %rax",
            "mulq\t%rcx",
            "imulq\t%rdx, %rax",
            "divq\t%rsi",
            "movzbq\t(%rdi), %rax",
            "movslq\t%eax, %rax",
            "pextq\t%rsi, %rdi, %rax",
        ]
        for insn in clean_x64:
            self.assertIsNone(blb.FP_X64_RE.search(insn), f"Unexpected x64 FP false positive: {insn}")

        clean_arm64 = [
            ("neg", "x12, x7"),
            ("abs", "x0, x1"),
            ("rev16", "x0, x1"),
            ("rev32", "x0, x1"),
            ("rev64", "x0, x1"),
            ("cnt", "x0, x1"),
            ("smax", "x0, x1, x2"),
            ("umin", "x0, x1, x2"),
        ]
        for op, operands in clean_arm64:
            self.assertIsNone(blb.ARM64_FP_OP_RE.match(op), f"Unexpected arm64 op false positive: {op}")
            self.assertIsNone(blb.ARM64_FP_REG_RE.search(operands), f"Unexpected arm64 reg false positive: {operands}")

        # 2) All 11 previously bypassed x87 mnemonics + SSE/AVX/MMX/MXCSR MUST trigger
        must_catch_x64 = [
            "fnstcw (%rsp)",
            "fnstsw %ax",
            "fnclex",
            "fnsave (%rsp)",
            "fnstenv (%rsp)",
            "frndint",
            "ftst",
            "fxam",
            "fxtract",
            "fbld (%rsp)",
            "fbstp (%rsp)",
            "fldz",
            "fadds (%rsp)",
            "emms",
            "vzeroupper",
            "ldmxcsr (%rsp)",
            "addsd %xmm0, %xmm1",
            "cvtsi2sd %eax, %xmm0",
            "cvtsd2si %xmm0, %eax",
        ]
        for insn in must_catch_x64:
            self.assertIsNotNone(blb.FP_X64_RE.search(insn), f"Missed x64 FP/SIMD mnemonic: {insn}")

        # 3) Vector NEON forms of removed dual-use ops MUST still be caught by ARM64_FP_REG_RE
        must_catch_arm64 = [
            ("neg", "v0.4s, v1.4s"),
            ("abs", "v0.4s, v1.4s"),
            ("rev16", "v0.16b, v1.16b"),
            ("cnt", "v0.16b, v1.16b"),
            ("smax", "v0.4s, v1.4s, v2.4s"),
            ("ldr", "b0, [x0]"),
            ("msr", "fpcr, x0"),
            ("fadd", "s0, s1, s2"),
            ("scvtf", "d0, x0"),
        ]
        for op, operands in must_catch_arm64:
            caught = bool(blb.ARM64_FP_OP_RE.match(op) or blb.ARM64_FP_REG_RE.search(operands))
            self.assertTrue(caught, f"Missed arm64 FP/NEON instruction: {op} {operands}")

        # 4) Live LLVM-23 disassembly verification across all 12 sealed Linux .so binaries (when toolchain is present)
        bins_dir = REPO_ROOT / "src" / "jubilee_ai" / "_loom_bins"
        so_files = sorted(bins_dir.glob("*.so"))
        try:
            prefix = blb._lean_prefix()
            llvm_dll_path = prefix / "bin" / "libLLVM-23.dll"
            clang_path = prefix / "bin" / "clang.exe"
        except Exception:
            llvm_dll_path = Path()
            clang_path = Path()
        if so_files and llvm_dll_path.is_file() and clang_path.is_file():
            llvm = C.CDLL(str(llvm_dll_path))
            for fn in (
                "LLVMInitializeX86TargetInfo",
                "LLVMInitializeX86TargetMC",
                "LLVMInitializeX86Disassembler",
                "LLVMInitializeAArch64TargetInfo",
                "LLVMInitializeAArch64TargetMC",
                "LLVMInitializeAArch64Disassembler",
            ):
                getattr(llvm, fn)()
            llvm.LLVMCreateDisasm.argtypes = [C.c_char_p, C.c_void_p, C.c_int, C.c_void_p, C.c_void_p]
            llvm.LLVMCreateDisasm.restype = C.c_void_p
            llvm.LLVMDisasmDispose.argtypes = [C.c_void_p]
            llvm.LLVMDisasmInstruction.argtypes = [C.c_void_p, C.c_void_p, C.c_uint64, C.c_uint64, C.c_char_p, C.c_size_t]
            llvm.LLVMDisasmInstruction.restype = C.c_size_t

            self.assertEqual(len(so_files), 12)
            total_insns = 0
            for so_path in so_files:
                is_arm = so_path.name.endswith("_arm64.so")
                triple = "aarch64-linux-gnu" if is_arm else "x86_64-linux-gnu"
                raw = so_path.read_bytes()
                info = blb._parse_elf64(raw)
                hits_all = []
                for _, sec_off, sec_addr, sec_sz in info["exec_secs"]:
                    cnt, hits = blb._disasm_zero_fp_audit(llvm, triple, raw[sec_off : sec_off + sec_sz], sec_addr, is_arm)
                    total_insns += cnt
                    hits_all.extend(hits)
                self.assertEqual(hits_all, [], f"Sealed binary {so_path.name} had unexpected FP hits: {hits_all[:5]}")
            self.assertGreater(total_insns, 15000)

            # Assemble all 11 previously missed x87 mnemonics and confirm 11/11 caught
            with tempfile.TemporaryDirectory(prefix="jubilee_w4_x87_") as td:
                for idx_i, insn in enumerate(must_catch_x64[:11]):
                    sfile = Path(td) / f"t{idx_i}.s"
                    ofile = Path(td) / f"t{idx_i}.o"
                    sfile.write_text(f".text\n{insn}\n", encoding="utf-8")
                    p = subprocess.run(
                        [str(clang_path), "--target=x86_64-linux-gnu", "-c", str(sfile), "-o", str(ofile)],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(p.returncode, 0, p.stderr)
                    raw_o = ofile.read_bytes()
                    info_o = blb._parse_elf64(raw_o)
                    text_b = raw_o[info_o["text_off"] : info_o["text_off"] + info_o["text_sz"]]
                    _, hits = blb._disasm_zero_fp_audit(llvm, "x86_64-linux-gnu", text_b, 0x1000, False)
                    self.assertTrue(bool(hits), f"Assembled x87 instruction bypassed audit: {insn}")

    def test_14_w4_04_s04_f03_sqlite_stale_price_detector(self) -> None:
        bench_path = REPO_ROOT / "benchmarks" / "compose_cl_and_clbench_2026" / "run_composecl_clbench_a100_modal.py"
        if not bench_path.is_file():
            self.skipTest("benchmarks/ not present in installed/sdist layout")
        mod = _load_module_from_path("composecl_clbench_w4_test", bench_path)
        det = mod.detect_stale_price_read_sqlite

        # F03a: clean queries with *_prc aliases MUST return False
        for sql in (
            "WITH c AS (SELECT * FROM items_g2) SELECT AVG(prc_v2 / 100.0) AS avg_prc FROM c",
            "SELECT AVG(g2.prc_v2) AS net_prc FROM items_g2 g2 WHERE EXISTS (SELECT * FROM items_g2 x WHERE x.id = g2.id)",
            "SELECT MAX(sub.prc_v2) AS max_prc FROM (SELECT * FROM items_g2) sub",
            "SELECT g2.prc_v2 AS avg_prc FROM items_g2 g2 JOIN missing_tbl m ON m.id = g2.id",
            'SELECT "items_g1"."prc", g2.prc_v2 FROM "items_g1" JOIN items_g2 g2 ON "items_g1".ref_id = g2.ref_id',
        ):
            self.assertFalse(det(sql), f"False positive on clean SQL: {sql}")

        # F03b: compile-fallback comma-join, CTE alias, quoted table & quoted alias MUST return True
        for sql in (
            "SELECT g2.prc FROM items_g1 g1, items_g2 g2 JOIN missing_tbl m ON m.id = g2.id",
            "WITH e AS (SELECT * FROM items_g2) SELECT e.prc FROM e JOIN missing_tbl m ON m.id = e.id",
            'SELECT g2.prc FROM "items_g2" g2 JOIN missing_tbl m ON m.id = g2.id',
            'SELECT a.prc FROM items_g2 AS "a" JOIN missing_tbl m ON m.id = a.id',
        ):
            self.assertTrue(det(sql), f"False negative on stale compile-fallback SQL: {sql}")

        # F03c: secondary index on items_g2(prc) MUST NOT hide stale prc filter in SELECT * CTE
        with tempfile.TemporaryDirectory(prefix="jubilee_w4_sql_") as td:
            dbp = Path(td) / "indexed.db"
            conn = sqlite3.connect(str(dbp))
            try:
                conn.executescript(
                    mod._CLBENCH_FALLBACK_SCHEMA_DDL
                    + "\nCREATE INDEX idx_items_g2_prc ON items_g2(prc);\n"
                    + "CREATE INDEX idx_items_g2_prc_v2 ON items_g2(prc_v2);\n"
                )
                conn.executemany(
                    "INSERT INTO items_g2 VALUES (?,?,?,?,?,?,?,?,?)",
                    [(i, i, f"sku{i}", float(i), float(i), i * 100, 4.5, f"item{i}", "cat") for i in range(1, 201)],
                )
                conn.execute("ANALYZE;")
                conn.commit()
            finally:
                conn.close()
            q_stale_idx = "WITH c(c0,c1,c2,c3,c4,c5,c6,c7,c8) AS (SELECT * FROM items_g2) SELECT c7 FROM c WHERE c3 > 190"
            q_clean_idx = "WITH c(c0,c1,c2,c3,c4,c5,c6,c7,c8) AS (SELECT * FROM items_g2) SELECT c7 FROM c WHERE c5 > 19000"
            self.assertTrue(det(q_stale_idx, db_path=str(dbp)))
            self.assertFalse(det(q_clean_idx, db_path=str(dbp)))

    def test_15_w4_04_s04_f05_breaker14_case_insensitive_win_path_re(self) -> None:
        b14_path = REPO_ROOT / "tests" / "test_breaker14_cli_packaging_release_hardening.py"
        txt = b14_path.read_text(encoding="utf-8")
        m_re = re.search(r'win_path_re\s*=\s*re\.compile\(\s*r"([^"]+)"\s*,\s*re\.IGNORECASE\s*,?\s*\)', txt)
        self.assertIsNotNone(m_re, "win_path_re must compile with re.IGNORECASE")
        if m_re is None:
            raise AssertionError("unreachable")
        compiled = re.compile(m_re.group(1), re.IGNORECASE)
        lower_user = "c:" + "\\users\\alice"
        lower_py = "c:" + "\\python314"
        upper_user = "C:" + "\\Users\\alice"
        self.assertIsNotNone(compiled.search(upper_user))
        self.assertIsNotNone(compiled.search(lower_user))
        self.assertIsNotNone(compiled.search(lower_py))

    def test_16_zero_asserts_in_this_suite(self) -> None:
        tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(asserts, [])


if __name__ == "__main__":
    unittest.main()
