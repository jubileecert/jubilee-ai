"""Comprehensive offline -O -B verification suite for Jubilee AI v7.0.0
(*Operation Open-World Cognition*, Walls 1–6).
"""

from __future__ import annotations

import ast
import math
import pathlib
import unittest

import numpy as np

import jubilee_ai
from jubilee_ai import (
    ActiveOverlapDisambiguator,
    AdHocCausalDiamondPlanner,
    ExactGrassmannProjectorBank,
    MDLVilleAutonomousNursery,
    RevocableDeepMicroColumnBank,
    ScopedSkillProfile,
    TypedSkillEdge,
    WitnessDerivationDAG,
    construct_cyclic_ring_depth2_column,
    loewdin_symmetric_orthogonalize,
    stacked_klora_gershgorin_envelope,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestV70OpenWorldCognition(unittest.TestCase):
    """Verify all 6 Operation Open-World Cognition Walls offline under -O -B."""

    def test_01_wall1_revocable_deep_column_ring_separation_and_hot_eq_cold(self) -> None:
        m = 6
        n_pts = 2 * m
        radius = 5.0
        angles = np.array([2.0 * math.pi * k / float(n_pts) for k in range(n_pts)], dtype=np.float64)
        pts = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
        labels = np.array([1.0 if k % 2 == 0 else -1.0 for k in range(n_pts)], dtype=np.float64)

        # Depth-1 affine ceiling check across 1,000 random hyperplanes: MUST NOT exceed 7/12 (< 60%)!
        rng = np.random.default_rng(7001)
        best_affine = 0
        for _ in range(1000):
            w = rng.normal(size=2)
            b = float(rng.uniform(-radius, radius))
            preds = np.where((pts @ w + b) >= 0.0, 1.0, -1.0)
            best_affine = max(best_affine, int(np.sum(preds == labels)))
        self.assertLessEqual(best_affine, m + 1)  # exact 7/12 = 58.33% ceiling!

        # Depth-2 width-m revocable micro-column achieves exact 12/12 = 100% with margin >= 1.0!
        col_a = construct_cyclic_ring_depth2_column(column_id="col_ring_a", m_pairs=m, radius=radius)
        col_b = construct_cyclic_ring_depth2_column(column_id="col_ring_b", m_pairs=m, radius=radius)
        scores_a = col_a.forward(pts).reshape(-1)
        self.assertEqual(int(np.sum((scores_a > 0.0) == (labels > 0.0))), n_pts)
        self.assertGreaterEqual(float(np.min(scores_a * labels)), 0.99)

        # Exact Hot == Cold, k! permutation invariance, and sticky C* anti-resurrection
        hot = RevocableDeepMicroColumnBank(epoch_pin=0, out_dim=1)
        self.assertTrue(hot.enroll(col_a))
        self.assertTrue(hot.enroll(col_b))
        self.assertTrue(hot.excise("col_ring_a"))
        self.assertFalse(hot.enroll(col_a))  # sticky C* blocks resurrection!

        cold = RevocableDeepMicroColumnBank(epoch_pin=0, out_dim=1)
        self.assertTrue(cold.enroll(col_b))
        self.assertEqual(hot.canonical_serve_digest(), cold.canonical_serve_digest())
        self.assertEqual(hot.forward(pts).tobytes(), cold.forward(pts).tobytes())

        # k! permutation invariance across opposite enrollment orders
        p1 = RevocableDeepMicroColumnBank(epoch_pin=0, out_dim=1)
        p2 = RevocableDeepMicroColumnBank(epoch_pin=0, out_dim=1)
        p1.enroll(col_a)
        p1.enroll(col_b)
        p2.enroll(col_b)
        p2.enroll(col_a)
        self.assertEqual(p1.canonical_serve_digest(), p2.canonical_serve_digest())
        self.assertEqual(p1.forward(pts).tobytes(), p2.forward(pts).tobytes())

    def test_02_wall2_grassmann_inward_pooling_loewdin_and_klora_envelope(self) -> None:
        rng = np.random.default_rng(7002)
        dim, rank = 10, 2
        true_u, _ = np.linalg.qr(rng.normal(size=(dim, rank)), mode="reduced")

        bank_hot = ExactGrassmannProjectorBank(dim=dim, rank=rank, scale=10_000, zcdp_budget=2.0)
        bank_cold = ExactGrassmannProjectorBank(dim=dim, rank=rank, scale=10_000, zcdp_budget=2.0)
        bank_perm = ExactGrassmannProjectorBank(dim=dim, rank=rank, scale=10_000, zcdp_budget=2.0)

        bases = {}
        for tid in range(40):
            # Random O(r) rotation + small perturbation -> projector must be basis-rotation invariant!
            rot, _ = np.linalg.qr(rng.normal(size=(rank, rank)))
            u_t = true_u @ rot + rng.normal(0.0, 0.12, size=(dim, rank))
            bases[f"t{tid:02d}"] = u_t
            self.assertTrue(bank_hot.enroll_subspace(f"t{tid:02d}", u_t))

        # Verify O(r) rotation invariance on a fresh bank
        b_rot1 = ExactGrassmannProjectorBank(dim=dim, rank=rank, scale=10_000)
        b_rot2 = ExactGrassmannProjectorBank(dim=dim, rank=rank, scale=10_000)
        rot_extra, _ = np.linalg.qr(rng.normal(size=(rank, rank)))
        b_rot1.enroll_subspace("x", true_u)
        b_rot2.enroll_subspace("x", true_u @ rot_extra)
        self.assertEqual(b_rot1.ledger_sha256(), b_rot2.ledger_sha256())

        # Excise 5 tenants from hot; enroll only 35 survivors in reverse order into cold & perm
        excised = {f"t{i:02d}" for i in range(5)}
        for tid in sorted(excised):
            self.assertTrue(bank_hot.excise_tenant(tid))
            self.assertFalse(bank_hot.enroll_subspace(tid, bases[tid]))  # sticky C*!
        survivors = [f"t{i:02d}" for i in range(5, 40)]
        for tid in survivors:
            bank_cold.enroll_subspace(tid, bases[tid])
        for tid in reversed(survivors):
            bank_perm.enroll_subspace(tid, bases[tid])

        # Bit-exact DelSHA == 0 and k! permutation invariance!
        self.assertEqual(bank_hot.ledger_sha256(), bank_cold.ledger_sha256())
        self.assertEqual(bank_hot.ledger_sha256(), bank_perm.ledger_sha256())

        # Consensus subspace closely recovers true_u (sin Theta small!)
        cons = bank_hot.consensus_subspace()
        self.assertFalse(cons.abstained)
        self.assertGreater(cons.spectral_gap, 15.0)
        p_true = true_u @ true_u.T
        p_est = cons.basis @ cons.basis.T
        self.assertLess(float(np.linalg.norm(p_true - p_est, "fro")), 0.25)

        # Private discrete-Gaussian release obeys zCDP odometer and halts fail-closed when exhausted
        r1 = bank_hot.consensus_subspace(sigma_ticks=15_000.0, rng_seed=1)
        self.assertFalse(r1.abstained)
        bank_tiny = ExactGrassmannProjectorBank(dim=dim, rank=rank, scale=10_000, zcdp_budget=0.01)
        bank_tiny.enroll_subspace("a", true_u)
        r_halt = bank_tiny.consensus_subspace(sigma_ticks=5_000.0, rng_seed=1)
        self.assertTrue(r_halt.abstained)

        # Loewdin symmetric orthogonalization: strictly permutation-equivariant + Gram == I!
        cols = {f"s{i}": rng.normal(size=12) for i in range(5)}
        orth_a = loewdin_symmetric_orthogonalize(cols)
        orth_b = loewdin_symmetric_orthogonalize({k: cols[k] for k in reversed(list(cols.keys()))})
        for k in cols:
            self.assertLess(float(np.max(np.abs(orth_a[k] - orth_b[k]))), 1e-12)
        u_orth = np.stack([orth_a[k] for k in sorted(orth_a)], axis=1)
        self.assertLess(float(np.max(np.abs(u_orth.T @ u_orth - np.eye(5)))), 1e-11)
        # Singularity obstruction at mu = 1 (collinear columns) MUST raise ValueError!
        with self.assertRaises(ValueError):
            loewdin_symmetric_orthogonalize({"a": cols["s0"], "b": 2.0 * cols["s0"]})

        # Multi-layer K-LoRA Gershgorin blowup check (`V7-M12`)
        env_blowup = stacked_klora_gershgorin_envelope(
            layer_coherences=[0.1] * 24,
            layer_counts=[10] * 24,
            layer_lipschitz=[1.0] * 24,
            layer_scales=[1.0] * 24,
            layer_local_errors=[0.01] * 24,
        )
        self.assertGreater(env_blowup, 1e4)

    def test_03_wall3_adhoc_mquake_ripple_taint_snapback_and_mitm(self) -> None:
        planner = AdHocCausalDiamondPlanner()
        # Enroll 2,000 distractor typed edges + 3 separately enrolled base facts + 2 overlay edits (0 pre-wiring!)
        for i in range(2000):
            planner.enroll(TypedSkillEdge(f"dist_{i:04d}", "rel_misc", f"ent_{i}", f"val_{i}", priority=1))
        planner.enroll(TypedSkillEdge("f_ceo_old", "ceo_of", "AcmeCorp", "Alice", priority=1))
        planner.enroll(TypedSkillEdge("f_alma_alice", "alma_mater", "Alice", "MIT", priority=1))
        planner.enroll(TypedSkillEdge("f_city_mit", "located_in", "MIT", "Cambridge", priority=1))
        planner.enroll(TypedSkillEdge("f_alma_bob", "alma_mater", "Bob", "Stanford", priority=1))
        planner.enroll(TypedSkillEdge("f_city_stan", "located_in", "Stanford", "PaloAlto", priority=1))

        rels = ("ceo_of", "alma_mater", "located_in")
        pre = planner.resolve_ripple_chain("AcmeCorp", rels, use_cache=True)
        self.assertEqual(pre.final_answer, "Cambridge")
        self.assertLessEqual(pre.ephemeral_chi, 3)

        # Cache hit confirmed before edit
        pre_hit = planner.resolve_ripple_chain("AcmeCorp", rels, use_cache=True)
        self.assertTrue(pre_hit.cache_hit)

        # Enroll higher-priority hop-1 CEO edit -> trace-taint invalidates cache & ripples unseen 3-hop chain!
        planner.enroll(TypedSkillEdge("f_ceo_new", "ceo_of", "AcmeCorp", "Bob", priority=3))
        rippled = planner.resolve_ripple_chain("AcmeCorp", rels, use_cache=True)
        self.assertFalse(rippled.cache_hit)
        self.assertEqual(rippled.final_answer, "PaloAlto")

        # Meet-in-the-middle open-goal verification finds exact 3-hop path
        mitm_path, expansions = planner.meet_in_the_middle_plan("AcmeCorp", "PaloAlto", rels)
        self.assertEqual(mitm_path, ("f_ceo_new", "f_alma_bob", "f_city_stan"))
        self.assertLess(expansions, 50)

        # Excise hop-1 edit -> trace-taint snap-back matches cold pre-edit answer bit-for-bit (Hot == Cold)!
        self.assertTrue(planner.excise("f_ceo_new"))
        snapped = planner.resolve_ripple_chain("AcmeCorp", rels, use_cache=True)
        self.assertEqual(snapped.final_answer, "Cambridge")
        self.assertEqual(snapped.plan_sha256, pre.plan_sha256)

        # Batch-invariant B=16 vs B=1 parity (0 diffs)
        queries = [("AcmeCorp", rels, "global")] + [(f"ent_{i}", ("rel_misc",), "global") for i in range(15)]
        batch_out = planner.resolve_batch_invariant(queries)
        for idx, (e, r, sc) in enumerate(queries):
            solo = planner.resolve_ripple_chain(e, r, scope_tag=sc, use_cache=False)
            self.assertEqual(batch_out[idx].plan_sha256, solo.plan_sha256)

    def test_04_wall4_active_overlap_disambiguation_clog2_safety_and_ood(self) -> None:
        router = ActiveOverlapDisambiguator()
        # Enroll 2,000 distractor domains + an m = 13 (non-power-of-two!) overlapping tax cluster!
        for j in range(2000):
            router.enroll(
                ScopedSkillProfile(
                    skill_id=f"other_{j:04d}",
                    domain=f"dom_{j % 200}",
                    jurisdiction="US",
                    valid_from=2020,
                    valid_to=2030,
                    entity_type="corp",
                    attributes={"b0": False},
                )
            )
        m = 13  # ceil(log2 13) = 4 probes!
        profiles = {}
        for k in range(m):
            attrs = {f"bit_{b}": bool((k >> b) & 1) for b in range(4)}
            attrs["cert_tax_ok"] = True
            p = ScopedSkillProfile(
                skill_id=f"tax_{k:02d}",
                domain="tax_code",
                jurisdiction="TX",
                valid_from=2026,
                valid_to=2026,
                entity_type="llc",
                attributes=attrs,
                null_certificate_keys=("cert_tax_ok",),
            )
            profiles[p.skill_id] = p
            self.assertTrue(router.enroll(p))

        # Every single one of the m = 13 overlapping skills identified in <= ceil(log2 13) + 1 (incl. cert)!
        for sid, prof in profiles.items():
            res = router.disambiguate(
                domain="tax_code",
                jurisdiction="TX",
                as_of_time=2026,
                entity_type="llc",
                probe_oracle=lambda key, p=prof: p.attributes.get(key, False),
            )
            self.assertEqual(res.admitted_skill_id, sid)
            self.assertEqual(res.ambiguity_initial_size, m)
            self.assertLessEqual(res.num_probes, math.ceil(math.log2(m)) + 1)

        # Certificate-separated OOD query MUST be rejected (0% false admission)!
        ood_res = router.disambiguate(
            domain="tax_code",
            jurisdiction="TX",
            as_of_time=2026,
            entity_type="llc",
            probe_oracle=lambda key: False if key == "cert_tax_ok" else True,
        )
        self.assertIsNone(ood_res.admitted_skill_id)
        self.assertTrue(ood_res.abstained_ood)

        # Prefix SAFETY veto overrides unconditionally in 0 probes!
        veto_res = router.disambiguate(
            domain="tax_code",
            jurisdiction="TX",
            as_of_time=2026,
            entity_type="llc",
            probe_oracle=lambda _k: True,
            safety_veto=True,
        )
        self.assertIsNone(veto_res.admitted_skill_id)
        self.assertTrue(veto_res.safety_vetoed)
        self.assertEqual(veto_res.num_probes, 0)

        # Noisy m-way Wald-SPRT disambiguation at eps=0.10 recovers true skill!
        rng = np.random.default_rng(7004)
        target = profiles["tax_07"]

        def noisy_oracle(k: str) -> bool:
            if k == "cert_tax_ok":
                return True
            truth = target.attributes.get(k, False)
            return (not truth) if rng.random() < 0.10 else truth

        noisy_res = router.disambiguate(
            domain="tax_code",
            jurisdiction="TX",
            as_of_time=2026,
            entity_type="llc",
            probe_oracle=noisy_oracle,
            probe_noise_eps=0.10,
            alpha_error=0.01,
        )
        self.assertEqual(noisy_res.admitted_skill_id, "tax_07")

    def test_05_wall5_mdl_ville_nursery_monotone_unbirth_and_prefix_scan(self) -> None:
        nursery = MDLVilleAutonomousNursery(alpha=0.05, tick_scale=1024, max_zone_u_candidates=32)
        rng = np.random.default_rng(7005)

        # 1. Pure null noise stream (negative expected MDL gain): 0 false births!
        for t in range(300):
            cand = f"noise_{t % 20:02d}"
            nursery.ingest_episode(f"n_ep_{t}", cand, mdl_gain_bits=float(rng.normal(-0.35, 0.25)))
        self.assertEqual(nursery.born_skills, ())

        # 2. Selective-excision birth-manufacturing attack MUST be blocked by Monotone Un-Birth Guard!
        nursery.ingest_episode("atk_neg", "cand_sneaky", mdl_gain_bits=-20.0)
        nursery.ingest_episode("atk_pos", "cand_sneaky", mdl_gain_bits=+18.0)
        self.assertFalse(nursery.status("cand_sneaky").is_born)
        # Deleting the negative episode raises net_ticks to +18.0 (> threshold), MUST NOT manufacture a birth!
        st_after = nursery.excise_episode("atk_neg")
        self.assertIsNotNone(st_after)
        self.assertFalse(st_after.is_born)

        # 3. Genuine recurring skill births autonomously AND cleanly un-births on provenance excision (`Hot == Cold`)!
        ep_ids = []
        for k in range(12):
            eid = f"real_ep_{k}"
            ep_ids.append(eid)
            nursery.ingest_episode(eid, "real_skill_A", mdl_gain_bits=1.8)
        self.assertIn("real_skill_A", nursery.born_skills)

        # Revoke 8 generating episodes -> surviving support drops below threshold -> automatic un-birth!
        for eid in ep_ids[:8]:
            nursery.excise_episode(eid)
        self.assertNotIn("real_skill_A", nursery.born_skills)
        self.assertEqual(nursery.serve_digest(), MDLVilleAutonomousNursery(alpha=0.05).serve_digest())

        # 4. Blocked prefix-scan first-crossing matches sequential scan identically (`V7-M30`)!
        gains = [int(x) for x in rng.integers(-50, 120, size=97)]
        thr = 450
        seq_idx = -1
        acc = 0
        for i, g in enumerate(gains):
            acc += g
            if acc >= thr:
                seq_idx = i
                break
        for bs in (1, 4, 8, 16):
            self.assertEqual(
                MDLVilleAutonomousNursery.blocked_prefix_scan_first_crossing(gains, thr, block_size=bs),
                seq_idx,
            )

    def test_06_wall6_witness_dag_hwang_2of200_surgical_quarantine_and_cold_audit(self) -> None:
        dag = WitnessDerivationDAG()
        # Build 200-skill epoch-ordered derivation DAG (20 roots + 180 derived descendants)
        for i in range(20):
            dag.enroll_derived(f"s{i:03d}", deps=(), payload_bytes=f"root_{i}".encode())
        for i in range(20, 200):
            parent = f"s{(i - 20) % 20:03d}" if i < 100 else f"s{i - 40:03d}"
            dag.enroll_derived(f"s{i:03d}", deps=(parent,), payload_bytes=f"derived_{i}".encode())

        all_ids = [f"s{i:03d}" for i in range(200)]
        faults = {"s003", "s017"}

        # Non-destructive Hwang counterfactual fault localization across H = 200 candidates!
        found, rollouts, unmutated = dag.localize_faults_hwang(
            all_ids,
            lambda sub: any(f in sub for f in faults),
            max_faults=2,
        )
        self.assertEqual(set(found), faults)
        self.assertTrue(unmutated)
        self.assertLessEqual(rollouts, 2 * math.ceil(math.log2(200)) + 2)  # <= 18 rollouts!

        # Surgical transitive descendant quarantine leaves every non-descendant bit-identical!
        cone_expected = dag.transitive_descendant_cone(list(faults))
        pre_payloads = {sid: dag._nodes[sid].payload_sha256 for sid in all_ids if sid not in cone_expected}
        quarantined, untouched = dag.surgical_quarantine(list(faults))
        self.assertEqual(quarantined, cone_expected)
        self.assertGreater(len(quarantined), 2)
        self.assertGreater(len(untouched), 150)
        for sid in untouched:
            self.assertEqual(dag._nodes[sid].payload_sha256, pre_payloads[sid])

        # Cold re-derivation audit catches unlogged confounder iff DelSHA != 0 (`V7-M36`)!
        stale = dag.cold_rederivation_audit(
            lambda sid, _deps: b"TAMPERED_EXTERNAL_WORLD" if sid == untouched[0] else (
                f"root_{int(sid[1:])}".encode() if int(sid[1:]) < 20 else f"derived_{int(sid[1:])}".encode()
            )
        )
        self.assertEqual(stale, (untouched[0],))

    def test_07_v70_version_exports_zero_asserts_and_lean_presence(self) -> None:
        self.assertEqual(jubilee_ai.__version__, "10.3.3")
        v7_mods = [
            REPO_ROOT / "src" / "jubilee_ai" / "deep_grassmann_growth_v7.py",
            REPO_ROOT / "src" / "jubilee_ai" / "adhoc_diamond_compose_v7.py",
            REPO_ROOT / "src" / "jubilee_ai" / "autonomous_discovery_blame_v7.py",
        ]
        for p in v7_mods:
            self.assertTrue(p.exists(), f"Missing v7 module: {p}")
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"assert statements forbidden in {p.name}: {asserts}")
        self.assertTrue((REPO_ROOT / "lean" / "JubileeV7Capstone.lean").exists())
        v7_lean = sorted((REPO_ROOT / "lean").glob("V7M*.lean"))
        self.assertEqual(len(v7_lean), 36)


if __name__ == "__main__":
    unittest.main()
