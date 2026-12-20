"""Contract Tests: Exact Deletion (`Hot == Cold`, SHA=0) across Router, Bucket Index (K=1024),
Class-W Convex Residual Heads, Exact Bareiss Z-Gram (P/S/Shrink), and Kleisli Selective Suffix Replay.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT_SRC = Path(__file__).resolve().parents[1] / "src"
import os as _os
if _os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

from jubilee_ai.data_plane import (
    ExactZGramLedger,
    fit_classw_covariance_metric,
    fit_convex_full_class_residual_head,
    rmsnorm_fp64,
)
from jubilee_ai.kleisli import HopSkill, KleisliMultiHopEngine
from jubilee_ai.router import (
    DualViewCStarRouter,
    RouterConfig,
    SkillLane,
    fit_frozen_h_view_projector,
)


class TestHotEqColdContracts(unittest.TestCase):
    def test_dual_view_router_and_16d_subspace_hot_eq_cold(self) -> None:
        rng = np.random.default_rng(101)
        d_e, d_h = 32, 48
        g_final = rng.uniform(0.9, 1.2, size=d_h)
        g_final[:3] = [11.5, 13.2, 10.8]
        H_cw = rmsnorm_fp64(rng.normal(0.0, 1.0, size=(32, d_h)), g_final)
        E_cw = rng.normal(0.0, 1.0, size=(32, d_e))
        h_proj = fit_frozen_h_view_projector(g_final, H_cw)

        # Build 6 distinct own-route skills
        centers_e = rng.normal(0.0, 1.0, size=(6, d_e))
        centers_h = rng.normal(0.0, 1.0, size=(6, d_h))
        skill_data = {}
        for i in range(6):
            e_tr = centers_e[i][None, :] + 0.08 * rng.normal(0.0, 1.0, size=(24, d_e))
            h_tr = rmsnorm_fp64(centers_h[i][None, :] + 0.08 * rng.normal(0.0, 1.0, size=(24, d_h)), g_final)
            skill_data[f"skill_{i}"] = (e_tr, h_tr)

        cfg = RouterConfig(enable_bucket_index=True, bucket_branching=4, bucket_depth=2, bucket_proj_dim=12)
        hot = DualViewCStarRouter(cfg, h_projector=h_proj, dim_e=d_e, class_w_embeddings=E_cw)
        for sid, (e_tr, h_tr) in skill_data.items():
            slot = hot.fit_slot(sid, e_tr, h_tr, lane=SkillLane.CONTENT)
            self.assertTrue(hot.enroll(slot))

        # Excise two skills mid-stream
        self.assertTrue(hot.hot_excise("skill_1"))
        self.assertTrue(hot.hot_excise("skill_4"))

        # Cold rebuild survivors in REVERSED order
        survivors = ["skill_5", "skill_3", "skill_2", "skill_0"]
        cold = DualViewCStarRouter(cfg, h_projector=h_proj, dim_e=d_e, class_w_embeddings=E_cw)
        for sid in survivors:
            e_tr, h_tr = skill_data[sid]
            slot = cold.fit_slot(sid, e_tr, h_tr, lane=SkillLane.CONTENT)
            self.assertTrue(cold.enroll(slot))

        self.assertEqual(hot.canonical_table_sha256(), cold.canonical_table_sha256())

        # Route 30 queries (in-domain + OOD) and check bit-identical decisions
        q_e = np.vstack([centers_e, rng.normal(0.0, 1.0, size=(24, d_e))])
        q_h = np.vstack(
            [
                rmsnorm_fp64(centers_h, g_final),
                rmsnorm_fp64(rng.normal(0.0, 1.0, size=(24, d_h)), g_final),
            ]
        )
        self.assertEqual(hot.route_batch(q_e, q_h), cold.route_batch(q_e, q_h))
        # Indexed routing MUST match brute-force scan with 0 recall loss!
        self.assertEqual(hot.route_batch(q_e, q_h, use_index=True), hot.route_batch(q_e, q_h, use_index=False))

    def test_frozen_codebook_bucket_index_k1024_exact_deletion_and_recall(self) -> None:
        rng = np.random.default_rng(2026)
        k_total = 1024
        d_e, d_h = 16, 16
        cfg = RouterConfig(
            k_prototypes=2,
            subspace_k=2,
            subspace_folds=2,
            enable_bucket_index=True,
            bucket_branching=4,
            bucket_depth=3,
            bucket_proj_dim=16,
            bucket_seed=777,
        )
        hot = DualViewCStarRouter(cfg, dim_e=d_e)
        slots = {}
        # Generate 1,024 tight skill cones on S^15
        raw_centers = rng.normal(0.0, 1.0, size=(k_total, d_e))
        raw_centers /= np.linalg.norm(raw_centers, axis=1, keepdims=True)
        for i in range(k_total):
            sid = f"k_{i:04d}"
            # Tight 4-point cluster -> high floor_E (~0.95) for strong cone/AABB pruning
            e_tr = raw_centers[i][None, :] + 0.03 * rng.normal(0.0, 1.0, size=(4, d_e))
            h_tr = raw_centers[i][None, :] + 0.03 * rng.normal(0.0, 1.0, size=(4, d_h))
            sl = hot.fit_slot(sid, e_tr, h_tr, lane=SkillLane.CONTENT)
            slots[sid] = sl
            self.assertTrue(hot.enroll(sl))

        # Excise 100 skills
        excised = {f"k_{i:04d}" for i in range(0, 1000, 10)}
        for sid in excised:
            self.assertTrue(hot.hot_excise(sid))

        # Cold rebuild surviving 924 skills in reverse order
        cold = DualViewCStarRouter(cfg, dim_e=d_e)
        for i in range(k_total - 1, -1, -1):
            sid = f"k_{i:04d}"
            if sid not in excised:
                self.assertTrue(cold.enroll(slots[sid]))

        self.assertEqual(hot.canonical_table_sha256(), cold.canonical_table_sha256())
        if hot.bucket_index is None or cold.bucket_index is None:
            self.fail("Expected non-None bucket_index on hot and cold routers")
        self.assertEqual(hot.bucket_index.canonical_digest(), cold.bucket_index.canonical_digest())

        # Verify 0 false negatives vs brute-force scan AND real sublinear pruning!
        probe_indices = [5, 117, 423, 888, 1011]
        inspected_counts = []
        for idx in probe_indices:
            q = raw_centers[idx]
            idx_pred = hot.route(q, q, use_index=True)
            inspected_counts.append(hot.bucket_index.last_candidates_inspected)
            brute_pred = hot.route(q, q, use_index=False)
            self.assertEqual(idx_pred, brute_pred)
            self.assertEqual(idx_pred, f"k_{idx:04d}")
        self.assertLess(max(inspected_counts), 924, "Frozen-codebook bucket index must prune subtrees.")

    def test_convex_residual_head_classw_lbfgs_and_zero_tail_drift(self) -> None:
        rng = np.random.default_rng(303)
        d, v = 32, 40
        g_final = rng.uniform(0.9, 1.1, size=d)
        H_cw = rng.normal(0.0, 1.0, size=(24, d))
        cw_metric = fit_classw_covariance_metric(H_cw, eps=0.02)

        w_true = rng.normal(0.0, 1.0, size=d)
        H_tr = rng.normal(0.0, 1.0, size=(60, d))
        y_tr = (H_tr @ w_true > 0).astype(np.int64)
        z_tr = rng.normal(0.0, 0.2, size=(60, v))
        H_va = rng.normal(0.0, 1.0, size=(24, d))
        y_va = (H_va @ w_true > 0).astype(np.int64)
        z_va = rng.normal(0.0, 0.2, size=(24, v))

        verb = [3, 7]
        head_a = fit_convex_full_class_residual_head(
            "bin_cls", H_tr, z_tr, y_tr, H_va, z_va, y_va, verb, classw_metric=cw_metric, g_final=g_final
        )
        head_b = fit_convex_full_class_residual_head(
            "bin_cls", H_tr, z_tr, y_tr, H_va, z_va, y_va, verb, classw_metric=cw_metric, g_final=g_final
        )
        self.assertEqual(head_a.canonical_digest(), head_b.canonical_digest())
        self.assertGreater(head_a.val_accuracy, 0.75)

        # Verify literally 0 tail drift outside verbalizer indices [3, 7]
        z_after = head_a.apply_logits(z_va, H_va)
        outside = [i for i in range(v) if i not in verb]
        np.testing.assert_array_equal(z_after[:, outside], z_va[:, outside])

    def test_exact_bareiss_zgram_p_s_shrink_hot_eq_cold_and_transfer(self) -> None:
        rng = np.random.default_rng(404)
        d = 8
        theta_global = rng.normal(0.0, 0.6, size=d)
        theta_global[0] = 3.0

        def make_src(n_tr: int = 24, n_te: int = 32):
            theta_c = theta_global + rng.normal(0.0, 0.12, size=d)
            X_tr = rng.normal(0.0, 1.0, size=(n_tr, d))
            X_tr[:, 0] = 1.0
            y_tr = X_tr @ theta_c + rng.normal(0.0, 0.85, size=n_tr)
            X_te = rng.normal(0.0, 1.0, size=(n_te, d))
            X_te[:, 0] = 1.0
            y_te = X_te @ theta_c + rng.normal(0.0, 0.85, size=n_te)
            return X_tr, y_tr, X_te, y_te

        cw_sets = [(X_tr, y_tr) for X_tr, y_tr, _, _ in (make_src(40, 16) for _ in range(6))]
        rev_sets = {f"src_{i}": make_src(20, 40) for i in range(10)}

        hot = ExactZGramLedger(d_head=d)
        prior_int = hot.fit_class_w_prior(cw_sets)
        for sid, (X_tr, y_tr, _, _) in rev_sets.items():
            hot.add_source(sid, X_tr, y_tr)

        # Record pre-excision surviving weights for P, S, and Shrink on src_0
        p_before = hot.solve_mechanism_p("src_0")
        s_before = hot.solve_mechanism_s()
        sh_before = hot.solve_mechanism_shrink("src_0")

        # Excise 3 sources
        excised = {"src_2", "src_5", "src_8"}
        for sid in excised:
            self.assertTrue(hot.excise_source(sid))

        # Cold rebuild survivors in reversed order with same frozen Class-W prior
        cold = ExactZGramLedger(d_head=d, class_w_prior_int=prior_int)
        for sid in reversed(sorted(rev_sets.keys())):
            if sid not in excised:
                X_tr, y_tr, _, _ = rev_sets[sid]
                cold.add_source(sid, X_tr, y_tr)

        # Exact Hot == Cold SHA-256 across P, S, and Shrink!
        self.assertEqual(hot.canonical_digest(), cold.canonical_digest())

        # Wall-4 Blast Law: P and Shrink have 0.0000% blast on surviving src_0; S shifts!
        self.assertEqual(hot.solve_mechanism_p("src_0"), p_before)
        self.assertEqual(hot.solve_mechanism_shrink("src_0"), sh_before)
        self.assertNotEqual(hot.solve_mechanism_s(), s_before)

        # Wall-4 Escape Hatch: Shrink achieves strictly lower mean MSE than P at 0% blast!
        mse_p, mse_sh = [], []
        for sid, (_, _, X_te, y_te) in rev_sets.items():
            if sid in excised:
                continue
            tp = np.asarray(hot.solve_mechanism_p(sid), dtype=np.float64)
            ts = np.asarray(hot.solve_mechanism_shrink(sid), dtype=np.float64)
            mse_p.append(float(np.mean((X_te @ tp - y_te) ** 2)))
            mse_sh.append(float(np.mean((X_te @ ts - y_te) ** 2)))
        self.assertLess(float(np.mean(mse_sh)), float(np.mean(mse_p)))

    def test_kleisli_selective_suffix_replay_and_cycle_guard(self) -> None:
        # 1. Exact 2-cycle guard witness (`kleisli_cycle_guard_terminates_no_repeat`)
        cyc: KleisliMultiHopEngine[int] = KleisliMultiHopEngine()
        cyc.enroll(HopSkill("a", 1, lambda s: s == 0, lambda _: 10, lambda _: 1))
        cyc.enroll(HopSkill("b", 2, lambda s: s == 1, lambda _: 10, lambda _: 0))
        for fuel in (2, 5, 20):
            tr = cyc.run_chain(0, fuel=fuel, use_cache=False)
            self.assertEqual([(h[0], h[2]) for h in tr.hops], [("a", 1), ("b", 0)])
            self.assertEqual(tr.expanded, (0, 1))
            self.assertEqual(tr.final_state, 0)
            if fuel > 2:
                self.assertEqual(tr.stopped_reason, "CYCLE_GUARD")

        # 2. Ancestor-tracked selective suffix replay + zero-blast absent ancestor
        skills = [
            HopSkill("s1", 1, lambda s: s == 0, lambda _: 10, lambda _: 1),
            HopSkill("s2", 2, lambda s: s == 1, lambda _: 10, lambda _: 2),
            HopSkill("s3", 3, lambda s: s == 2, lambda _: 10, lambda _: 3),
            HopSkill("s2_backup", 4, lambda s: s == 1, lambda _: 5, lambda _: 99),
            HopSkill("unrelated", 5, lambda s: s == 50, lambda _: 10, lambda _: 51),
        ]
        hot: KleisliMultiHopEngine[int] = KleisliMultiHopEngine()
        for sk in skills:
            hot.enroll(sk)

        # Populate cache on two chains: 0->1->2->3 and 50->51
        t0_before = hot.run_chain(0, fuel=6)
        t50_before = hot.run_chain(50, fuel=6)
        self.assertEqual(t0_before.final_state, 3)
        self.assertEqual(t50_before.final_state, 51)

        # Excising "s2" leaves chain 50 untouched (0 recompute) and selectively replays chain 0 from hop 1!
        stats = hot.hot_excise("s2")
        self.assertEqual(stats["traces_untouched"], 1)
        self.assertEqual(stats["traces_suffix_replayed"], 1)
        self.assertEqual(stats["hops_reused"], 2)       # 1 hop from chain 50 + 1 prefix hop ("s1") from chain 0
        self.assertEqual(stats["hops_recomputed"], 1)   # only "s2_backup" hop recomputed!

        # Verify Hot == Cold bit-for-bit against reversed cold rebuild
        cold: KleisliMultiHopEngine[int] = KleisliMultiHopEngine()
        for sk in reversed([s for s in skills if s.skill_id != "s2"]):
            cold.enroll(sk)
        self.assertEqual(hot.run_chain(0, fuel=6).trace_sha256(), cold.run_chain(0, fuel=6).trace_sha256())
        self.assertEqual(hot.run_chain(50, fuel=6).trace_sha256(), cold.run_chain(50, fuel=6).trace_sha256())
        self.assertEqual(hot.run_chain(0, fuel=6).final_state, 99)


if __name__ == "__main__":
    unittest.main()
