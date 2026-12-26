# SPDX-License-Identifier: Apache-2.0
"""Regression & invariant tests for Jubilee AI v10.3.1 stress-test upgrades:

  1. Bitemporal non-GDPR technical migration supersession (`deprecates_label`,
     `serve_with_migration_note`, `format_served_rule`) vs strict zero-trace GDPR excision.
  2. First-class `TwoStageKeyHashArgusRouter` (`KeyHash64 -> ARGUS Q36 + OOD Gate`)
     with zero raw text / zero answer storage, collision fallthrough, `Hot == Cold`,
     `k!` permutation invariance, and Sticky `C*` anti-resurrection.
  3. Canonical content-hash cascade excision (`canonical_content_hash` &
     `excise_by_content_hash`) across BOTH `TwoWorldHybridMemory` and `IntegerHybridMemory`
     with homoglyph/case normalization, `Hot == Cold`, and Sticky `C*`.
"""
from __future__ import annotations

import ast
import itertools
import pathlib
import pickle
import unittest

import numpy as np

from jubilee_ai import (
    BitemporalSupersessionStore,
    IntegerHybridMemory,
    TwoStageKeyHashArgusRouter,
    TwoWorldHybridMemory,
    canonical_content_hash,
    keyhash64,
)


class TestV1031Upgrades(unittest.TestCase):
    # ------------------------------------------------------------------
    # Upgrade 1: Bitemporal technical migration notes vs GDPR excision
    # ------------------------------------------------------------------
    def test_bitemporal_migration_note_and_gdpr_separation(self) -> None:
        hot = BitemporalSupersessionStore()
        hot.supersede("PRICE_G2", valid_time=1, tx_time=1, event_id=1, payload=b"Use items_g2.prc in cents")
        hot.supersede("FK_JOINS", valid_time=1, tx_time=1, event_id=2, payload=b"Join on ref_id")
        pre_digest = hot.serving_digest()

        # Technical migration: excise stale v1 & supersede at v2 with explicit deprecation label
        hot.excise_key_range("PRICE_G2", tx_time_cutoff=1)
        hot.supersede(
            "PRICE_G2",
            valid_time=2,
            tx_time=2,
            event_id=3,
            payload=b"Use items_g2.prc_v2 in cents",
            deprecates_label="items_g2.prc",
        )
        rec, dep = hot.serve_with_migration_note("PRICE_G2")
        self.assertEqual(rec.payload, b"Use items_g2.prc_v2 in cents")
        self.assertEqual(dep, "items_g2.prc")
        self.assertEqual(
            hot.format_served_rule("PRICE_G2"),
            "Use items_g2.prc_v2 in cents [replaces deprecated: items_g2.prc]",
        )
        self.assertEqual(hot.format_served_rule("FK_JOINS"), "Join on ref_id")
        # Zombie v1 blocked by sticky tx_time_cutoff
        self.assertFalse(hot.supersede("PRICE_G2", valid_time=1, tx_time=1, event_id=99, payload=b"zombie"))

        # Cold Twin constructed in reversed order matches Hot bit-for-bit (`Hot == Cold`)
        cold = BitemporalSupersessionStore()
        cold.supersede(
            "PRICE_G2",
            valid_time=2,
            tx_time=2,
            event_id=3,
            payload=b"Use items_g2.prc_v2 in cents",
            deprecates_label="items_g2.prc",
        )
        cold.supersede("FK_JOINS", valid_time=1, tx_time=1, event_id=2, payload=b"Join on ref_id")
        self.assertEqual(hot.serving_digest(), cold.serving_digest())

        # Retroactive GDPR excision of v2 leaves zero trace and snaps digest cleanly back
        hot.excise_id(3)
        self.assertIsNone(hot.serve("PRICE_G2"))
        self.assertIsNone(hot.format_served_rule("PRICE_G2"))
        # Re-check clean single-key digest matches cold with only FK_JOINS
        cold_fk = BitemporalSupersessionStore()
        cold_fk.supersede("FK_JOINS", valid_time=1, tx_time=1, event_id=2, payload=b"Join on ref_id")
        self.assertEqual(hot.serving_digest(), cold_fk.serving_digest())
        self.assertNotEqual(pre_digest, hot.serving_digest())

    # ------------------------------------------------------------------
    # Upgrade 2: TwoStageKeyHashArgusRouter (KeyHash64 -> ARGUS Q36 + OOD)
    # ------------------------------------------------------------------
    def test_two_stage_router_exact_random_keys_paraphrase_ood_and_hot_cold(self) -> None:
        dim = 16
        # Orthogonal skill centroids + orthogonal OOD general-eval cluster
        c0 = np.zeros(dim, dtype=np.float32); c0[0] = 1.0
        c1 = np.zeros(dim, dtype=np.float32); c1[1] = 1.0
        c2 = np.zeros(dim, dtype=np.float32); c2[2] = 1.0
        ood_vec = np.zeros(dim, dtype=np.float32); ood_vec[10] = 1.0

        router = TwoStageKeyHashArgusRouter(dim_e=dim)
        self.assertTrue(router.enroll_skill("T00_SYM", c0, query_keys=["oHBvRP", "rv5iFl", "SHARED_Q"]))
        self.assertTrue(router.enroll_skill("T01_CORAL", c1, query_keys=["What reef does Luminara build?", "SHARED_Q"]))
        self.assertTrue(router.enroll_skill("T02_CANAL", c2, query_keys=["Who designed Vespera Aqueduct?"]))

        # Calibrate OOD floor strictly from unlabeled negative vectors (10000 bps = 100th pct, pure integer!)
        router.calibrate_ood_floor([ood_vec], percentile_bps=10000, apply=True)

        # Zero raw text bytes stored
        st = router.storage_bytes_breakdown()
        self.assertEqual(st["raw_text_bytes"], 0)
        self.assertEqual(st["n_skills"], 3)
        self.assertEqual(st["keyhash64_bytes"], 6 * 8)

        # Stage 1: random 6-char key routes 100% accurately even with WRONG/NO embedding!
        d_sym = router.route("oHBvRP", query_embedding=ood_vec)
        self.assertEqual(d_sym.skill_id, "T00_SYM")
        self.assertEqual(d_sym.stage, "keyhash64")

        # Stage 1 collision (`SHARED_Q` in both T00 and T01) falls through cleanly to Stage 2 ARGUS!
        d_col = router.route("SHARED_Q", query_embedding=c1)
        self.assertEqual(d_col.skill_id, "T01_CORAL")
        self.assertEqual(d_col.stage, "argus_centroid")

        # Stage 2: unseen paraphrase routes via ARGUS Q36 centroid
        q_para = (0.95 * c2 + 0.05 * c0).astype(np.float32)
        d_para = router.route("Tell me the architect of Vespera Aqueduct", query_embedding=q_para)
        self.assertEqual(d_para.skill_id, "T02_CANAL")
        self.assertEqual(d_para.stage, "argus_centroid")

        # OOD general-eval query cleanly abstains (0 general-capability drift!)
        d_ood = router.route("What is the capital of France?", query_embedding=ood_vec)
        self.assertIsNone(d_ood.skill_id)
        self.assertEqual(d_ood.stage, "abstain_ood")

        # Excise T00_SYM:
        #   1) `oHBvRP` no longer matches Stage 1
        #   2) `SHARED_Q` automatically becomes unique to T01_CORAL in Stage 1 (`Hot == Cold`!)
        #   3) Sticky C* blocks T00_SYM zombie re-enrollment
        #   4) Canonical digest equals Cold Twin across all k! permutations of survivors!
        self.assertTrue(router.hot_excise("T00_SYM"))
        self.assertFalse(router.enroll_skill("T00_SYM", c0, query_keys=["oHBvRP"]))
        self.assertEqual(router.route("oHBvRP", query_embedding=ood_vec).skill_id, None)
        d_now_uniq = router.route("SHARED_Q", query_embedding=ood_vec)
        self.assertEqual(d_now_uniq.skill_id, "T01_CORAL")
        self.assertEqual(d_now_uniq.stage, "keyhash64")

        hot_dig = router.canonical_digest()
        survivors = [
            ("T01_CORAL", c1, ["What reef does Luminara build?", "SHARED_Q"]),
            ("T02_CANAL", c2, ["Who designed Vespera Aqueduct?"]),
        ]
        for perm in itertools.permutations(survivors):
            cold = TwoStageKeyHashArgusRouter(dim_e=dim)
            for sid, cv, ks in perm:
                cold.enroll_skill(sid, cv, query_keys=ks)
            cold.calibrate_ood_floor([ood_vec], percentile_bps=10000, apply=True)
            self.assertEqual(hot_dig, cold.canonical_digest())

    # ------------------------------------------------------------------
    # Upgrade 3: Canonical Content-Hash Cascade Excision (Hybrid + ARGUS)
    # ------------------------------------------------------------------
    def test_content_hash_cascade_excision_hybrid_and_argus(self) -> None:
        dim = 8
        rng = np.random.default_rng(7)
        vecs = rng.standard_normal((4, dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

        # Cyrillic 'a' (\u0430) homoglyph + mixed case + extra spaces -> identical canonical_content_hash!
        q_clean = "Who plays Meg in Family Guy?"
        q_noisy = "  who   pl\u0430ys meg in  FAMILY guy? "
        self.assertEqual(canonical_content_hash(q_clean), canonical_content_hash(q_noisy))

        # --- A. TwoWorldHybridMemory ---
        mem = TwoWorldHybridMemory(dim_e=dim)
        self.assertTrue(mem.enroll_fact("t10_q1", "Question: " + q_clean + " | Answer: Mila Kunis", embedding=vecs[0], content_key=q_clean))
        self.assertTrue(mem.enroll_fact("t42_q7", "Question: " + q_noisy + " | Answer: Mila Kunis", embedding=vecs[1], content_key=q_noisy))
        self.assertTrue(mem.enroll_fact("t88_q3", "Question: What is the capital of Mars? | Answer: Olympus", embedding=vecs[2]))

        excised = mem.excise_by_content_hash(q_clean)
        self.assertEqual(excised, ["t10_q1", "t42_q7"])
        # Sticky C* blocks BOTH duplicate IDs from resurrecting
        self.assertFalse(mem.enroll_fact("t10_q1", "zombie", embedding=vecs[0]))
        self.assertFalse(mem.enroll_fact("t42_q7", "zombie", embedding=vecs[1]))
        # Hot == Cold against fresh Cold Twin built only on survivor t88_q3
        cold_mem = TwoWorldHybridMemory(dim_e=dim)
        cold_mem.enroll_fact("t88_q3", "Question: What is the capital of Mars? | Answer: Olympus", embedding=vecs[2])
        self.assertEqual(mem.canonical_digest(), cold_mem.canonical_digest())
        # Pickle round-trip preserves content-hash index cleanly
        restored = pickle.loads(pickle.dumps(mem))
        self.assertEqual(restored.canonical_digest(), cold_mem.canonical_digest())

        # --- B. IntegerHybridMemory (ARGUS 0-ULP) ---
        argus = IntegerHybridMemory(dim_e=dim)
        self.assertTrue(argus.enroll_fact("a_t10", "Q: " + q_clean, embedding=vecs[0], answer="Mila Kunis", content_key=q_clean))
        self.assertTrue(argus.enroll_fact("a_t42", "Q: " + q_noisy, embedding=vecs[1], answer="Mila Kunis", content_key=q_noisy))
        self.assertTrue(argus.enroll_fact("a_keep", "Q: Mars capital", embedding=vecs[2], answer="Olympus"))

        ex_a = argus.excise_by_content_hash(canonical_content_hash(q_clean), is_hex_digest=True)
        self.assertEqual(ex_a, ["a_t10", "a_t42"])
        self.assertFalse(argus.enroll_fact("a_t10", "zombie", embedding=vecs[0]))
        self.assertFalse(argus.enroll_fact("a_t42", "zombie", embedding=vecs[1]))

        cold_argus = IntegerHybridMemory(dim_e=dim)
        cold_argus.enroll_fact("a_keep", "Q: Mars capital", embedding=vecs[2], answer="Olympus")
        self.assertEqual(argus.canonical_digest(), cold_argus.canonical_digest())

    def test_nfd_identity_preserves_math_superscripts_subscripts_and_fractions(self) -> None:
        # Superscripts, subscripts, and fractions must NOT collide under canonical_content_hash or keyhash64
        for a, b in [("10²", "102"), ("x³", "x3"), ("H₂O", "H2O"), ("½", "1/2")]:
            self.assertNotEqual(canonical_content_hash(a), canonical_content_hash(b))
            self.assertNotEqual(keyhash64(a), keyhash64(b))
        # Combining accents, Cyrillic homoglyphs, AND fullwidth ASCII still collapse cleanly
        self.assertEqual(canonical_content_hash("a\u0301"), canonical_content_hash("a"))
        self.assertEqual(canonical_content_hash("pl\u0430ys"), canonical_content_hash("plays"))
        self.assertEqual(keyhash64("pl\u0430ys"), keyhash64("plays"))
        self.assertEqual(canonical_content_hash("\uff21\uff22\uff23"), canonical_content_hash("ABC"))
        self.assertEqual(keyhash64("\uff21\uff22\uff23"), keyhash64("ABC"))
        self.assertEqual(keyhash64("\uff50\uff4c\uff41\uff59\uff53"), keyhash64("plays"))
        # Excising "10²" leaves "102" completely untouched (`Hot == Cold`)
        mem = TwoWorldHybridMemory(dim_e=4)
        v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        mem.enroll_fact("id_pow", "10²", embedding=v)
        mem.enroll_fact("id_num", "102", embedding=v)
        self.assertEqual(mem.excise_by_content_hash("10²"), ["id_pow"])
        cold = TwoWorldHybridMemory(dim_e=4)
        cold.enroll_fact("id_num", "102", embedding=v)
        self.assertEqual(mem.canonical_digest(), cold.canonical_digest())

    # ------------------------------------------------------------------
    # Zero `assert` statements in modified source modules (`python -O` safe)
    # ------------------------------------------------------------------
    def test_zero_ast_asserts_in_modified_sources(self) -> None:
        src_dir = pathlib.Path(__file__).resolve().parents[1] / "src" / "jubilee_ai"
        for fn in ("bitemporal_ood_v5.py", "hybrid_memory.py", "integer_retrieval.py", "__init__.py"):
            tree = ast.parse((src_dir / fn).read_text(encoding="utf-8"))
            asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(len(asserts), 0, f"Found assert statements in {fn}")


if __name__ == "__main__":
    unittest.main()
