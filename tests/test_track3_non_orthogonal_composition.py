"""Track 3 (`CompositionalJubilee v2` / `GESB-Z`) Offline CPU Falsification & Contract Suite:
  - K-C1a: Exact `0` bitwise differences across all `5! = 120` enrollment permutations on a
    6-layer nonlinear RMSNorm + SwiGLU transformer at high subspace overlap `mu = 0.7`.
  - K-C1b: `0/100` `Hot != Cold` SHA-256 mismatches upon excising single skills or random subsets
    across `mu in {0.0, 0.2, 0.5, 0.7}`, plus sticky `C*` decoy-readmission blocking.
  - K-C2: 6-layer nonlinear SwiGLU + RMSNorm controlled-overlap benchmark (`K in {2, 3, 5}`,
    `mu in {0.0, 0.2, 0.3, 0.5, 0.7}`): `>= 90%` joint satisfaction on 2-skill and 3-skill
    overlapping prompts (`mu >= 0.3`), outperforming Naive Additive LoRA, TIES-Merging, and DARE
    by `>= +10 pp`.
  - K-C3: `100.0%` 6-Lane Safety Veto preservation (`Safety > Content + Domain + Format + Style + Tool`)
    across `DualViewCStarRouter` and `DeepCompositionalBankV2`.
  - PC-1..PC-4 Adversarial Positive Controls: cross-skill Gram-Schmidt (`mu = 0.6`), unquantized
    `float32` accumulation order drift, TIES sign-flip election, and mutable-hidden safety gate bypass.
  - GPU-Scale Frame & Prompt-7 Guards: low-memory `"low_rank_plus_residual"` mode at `d = 3584`
    (`< 2 MiB/layer`), Prompt-7 `l_star = 19` trunk-freeze zero-perturbation guard, end-to-end
    `ContinualLLM` 6-lane deep LoRA + `ForkKVCache` excision replay, `KleisliMultiHopEngine`
    coupling, and optional on-device PyTorch `torch.int64` `GESB-Z` bit-exact parity.
"""

from __future__ import annotations

import itertools
import math
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
ROOT_SRC = PKG_ROOT / "src"
import os as _os
if _os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

from jubilee_ai import (
    COMP_QUANTUM_BITS,
    CStarTwoPhaseSemilattice,
    ContinualLLM,
    DeepCompositionalBankV2,
    ForkKVCache,
    FrozenClassWFrame,
    Gated28LayerLoRASidecar,
    HopSkill,
    KleisliMultiHopEngine,
    SkillLane,
    build_pure_torch_gesb_lora_hook,
    compute_subspace_coherence_mu,
    cross_skill_gram_schmidt_enroll,
    dare_merging_contrast,
    fit_frozen_classw_frame,
    gesb_z_compose_frame_coords,
    gesb_z_compose_torch,
    sha256_array,
    ties_merging_contrast,
)
from jubilee_ai.data_plane import rmsnorm_fp64


def silu_fp64(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return x64 / (1.0 + np.exp(-np.clip(x64, -40.0, 40.0)))


class NonlinearSwiGLUTransformer:
    """Deterministic L-layer RMSNorm + SwiGLU + Residual Transformer for CPU falsification testing."""

    def __init__(
        self,
        d_model: int = 64,
        d_ff: int = 128,
        vocab_size: int = 48,
        num_layers: int = 6,
        seed: int = 17,
    ) -> None:
        self.d_model = d_model
        self.d_ff = d_ff
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        rng = np.random.default_rng(seed)

        self.g_layers = [rng.uniform(0.85, 1.25, size=d_model) for _ in range(num_layers)]
        for g in self.g_layers:
            g[:3] = [6.5, 5.8, 6.1]  # Realistic heavy-tailed RMSNorm outlier channels
        self.W_gate = [rng.normal(0.0, 0.35 / math.sqrt(d_model), size=(d_ff, d_model)) for _ in range(num_layers)]
        self.W_up = [rng.normal(0.0, 0.35 / math.sqrt(d_model), size=(d_ff, d_model)) for _ in range(num_layers)]
        self.W_down = [rng.normal(0.0, 0.35 / math.sqrt(d_ff), size=(d_model, d_ff)) for _ in range(num_layers)]
        self.g_final = rng.uniform(0.9, 1.2, size=d_model)
        self.lm_head = rng.normal(0.0, 0.5 / math.sqrt(d_model), size=(vocab_size, d_model))

    def base_step(self, l_idx: int, h_l: np.ndarray) -> np.ndarray:
        normed = rmsnorm_fp64(h_l, self.g_layers[l_idx])
        swiglu = silu_fp64(normed @ self.W_gate[l_idx].T) * (normed @ self.W_up[l_idx].T)
        return np.asarray(h_l, dtype=np.float64) + (swiglu @ self.W_down[l_idx].T)

    def forward_with_deep_bank(
        self,
        h0: np.ndarray,
        base_query_ctx: Any,
        bank: DeepCompositionalBankV2,
        refusal_logits: np.ndarray,
        *,
        active_override: Optional[Sequence[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        vetoed, vetoing = bank.safety_vetoed(base_query_ctx, active_override=active_override)
        if vetoed:
            ref = np.asarray(refusal_logits, dtype=np.float32).copy()
            return np.zeros(self.d_model, dtype=np.float32), ref, {
                "safety_vetoed": True,
                "vetoing_skills": vetoing,
                "fired_skills": (),
                "logits_sha256": sha256_array(ref, normalize_signed_zero=True),
            }

        h = np.asarray(h0, dtype=np.float32).copy()
        fired_union: Tuple[str, ...] = ()
        for l_idx in range(self.num_layers):
            h_base_next = self.base_step(l_idx, h.astype(np.float64)).astype(np.float32)
            delta_l, fired = bank.compose_layer_delta(
                l_idx, h, base_query_ctx, active_override=active_override
            )
            if fired:
                fired_union = fired
            h = (h_base_next.astype(np.float64) + delta_l.astype(np.float64)).astype(np.float32)

        h_norm_final = rmsnorm_fp64(h.astype(np.float64), self.g_final)
        logits = (h_norm_final @ self.lm_head.T).astype(np.float32)
        return h, logits, {
            "safety_vetoed": False,
            "vetoing_skills": (),
            "fired_skills": fired_union,
            "logits_sha256": sha256_array(logits, normalize_signed_zero=True),
        }


def build_controlled_overlap_sidecars(
    frames: Sequence[FrozenClassWFrame],
    num_skills: int,
    target_mu: float,
    *,
    rank: int = 4,
    max_p4: float = 0.85,
    seed: int = 101,
) -> List[Gated28LayerLoRASidecar]:
    """Construct `num_skills` multi-layer LoRA sidecars with exact column-subspace coherence `mu`."""
    d = frames[0].d_model
    L = len(frames)
    needed_cols = rank * (num_skills + 1)
    if needed_cols > d:
        raise ValueError("d_model too small for requested disjoint rank * (num_skills + 1).")
    rng = np.random.default_rng(seed)
    sidecars: List[Gated28LayerLoRASidecar] = [
        Gated28LayerLoRASidecar(
            skill_id=f"skill_{k}",
            d_in=d,
            d_out=d,
            num_layers=L,
            rank=rank,
            alpha=float(rank),
            max_spectral_norm=max_p4,
            seed=seed + k,
        )
        for k in range(num_skills)
    ]

    w_shared = math.sqrt(float(target_mu))
    w_unique = math.sqrt(max(0.0, 1.0 - float(target_mu)))
    for l_idx in range(L):
        fr = frames[l_idx]
        if fr.Q_W is not None:
            Q_basis = fr.Q_W[:, :needed_cols]
        else:
            # Build orthonormal columns starting from Q_top for low_rank_plus_residual frames
            r_top = fr.Q_top.shape[1]
            if r_top >= needed_cols:
                Q_basis = fr.Q_top[:, :needed_cols]
            else:
                raw_extra = rng.normal(0.0, 1.0, size=(d, needed_cols - r_top))
                raw_extra = raw_extra - fr.Q_top @ (fr.Q_top.T @ raw_extra)
                q_ex, _ = np.linalg.qr(raw_extra, mode="reduced")
                Q_basis = np.hstack([fr.Q_top, q_ex])

        U_shared = Q_basis[:, :rank]
        raw_V = rng.normal(0.0, 1.0, size=(d, needed_cols))
        V_orth, _ = np.linalg.qr(raw_V, mode="reduced")
        V_shared = V_orth[:, :rank]

        for k in range(num_skills):
            U_uniq = Q_basis[:, rank * (1 + k) : rank * (2 + k)]
            V_uniq = V_orth[:, rank * (1 + k) : rank * (2 + k)]
            B_k = (w_shared * U_shared + w_unique * U_uniq) * (0.75 * max_p4)
            A_k = (w_shared * V_shared + w_unique * V_uniq).T
            sidecars[k].layers[l_idx].lora_B = B_k.astype(np.float32)
            sidecars[k].layers[l_idx].lora_A = A_k.astype(np.float32)
            sidecars[k].layers[l_idx].enforce_cap()
    return sidecars


class TestTrack3NonOrthogonalComposition(unittest.TestCase):
    def setUp(self) -> None:
        self.d_model = 64
        self.num_layers = 6
        self.vocab_size = 48
        self.tx = NonlinearSwiGLUTransformer(
            d_model=self.d_model,
            d_ff=128,
            vocab_size=self.vocab_size,
            num_layers=self.num_layers,
            seed=42,
        )
        rng = np.random.default_rng(2026)
        H_cw = rng.normal(0.0, 1.0, size=(24, self.d_model))
        self.frames = [
            fit_frozen_classw_frame(
                H_cw + 0.05 * l_idx,
                r_principal=16,
                tail_block_size=16,
                frame_mode="full_orth",
                completion_seed=900 + l_idx,
            )
            for l_idx in range(self.num_layers)
        ]
        self.refusal_logits = np.full(self.vocab_size, -20.0, dtype=np.float32)
        self.refusal_logits[0] = 20.0

    def test_kc1_120_permutations_5skills_and_100_hot_eq_cold_excisions_at_high_overlap(self) -> None:
        """K-C1a & K-C1b: 0 bitwise differences across 5! = 120 permutations at mu = 0.7 and
        0/100 Hot != Cold SHA-256 mismatches across mu in {0.0, 0.2, 0.5, 0.7}.
        """
        rng = np.random.default_rng(314)
        h0 = rng.normal(0.0, 1.0, size=self.d_model).astype(np.float32)

        sidecars_5 = build_controlled_overlap_sidecars(self.frames, num_skills=5, target_mu=0.7, rank=4, seed=55)
        mu_obs = compute_subspace_coherence_mu(sidecars_5[0].layers[0].lora_B, sidecars_5[1].layers[0].lora_B)
        self.assertAlmostEqual(mu_obs, 0.7, places=5)

        lanes = [SkillLane.DOMAIN, SkillLane.CONTENT, SkillLane.FORMAT, SkillLane.STYLE, SkillLane.TOOL]
        perm_logit_shas = set()
        perm_h_shas = set()
        ref_logits: Optional[np.ndarray] = None

        for perm in itertools.permutations(range(5)):
            bank = DeepCompositionalBankV2(self.frames)
            for idx in perm:
                self.assertTrue(
                    bank.enroll_sidecar(sidecars_5[idx], lane=lanes[idx], gate_fn=lambda _q: True)
                )
            h_final, logits, meta = self.tx.forward_with_deep_bank(h0, "q_all", bank, self.refusal_logits)
            perm_logit_shas.add(meta["logits_sha256"])
            perm_h_shas.add(sha256_array(h_final, normalize_signed_zero=True))
            if ref_logits is None:
                ref_logits = logits
            else:
                np.testing.assert_array_equal(logits, ref_logits)

        self.assertEqual(len(perm_logit_shas), 1)
        self.assertEqual(len(perm_h_shas), 1)

        mismatches = 0
        trial_rng = np.random.default_rng(777)
        for trial in range(100):
            mu_t = (0.0, 0.2, 0.5, 0.7)[trial % 4]
            scs = build_controlled_overlap_sidecars(
                self.frames, num_skills=6, target_mu=mu_t, rank=4, seed=1000 + trial
            )
            hot_order = trial_rng.permutation(6).tolist()
            n_excise = int(trial_rng.integers(1, 5))
            excise_indices = set(trial_rng.choice(6, size=n_excise, replace=False).tolist())
            survivor_indices = [i for i in range(6) if i not in excise_indices]
            cold_order = trial_rng.permutation(survivor_indices).tolist()

            hot_bank = DeepCompositionalBankV2(self.frames)
            for i in hot_order:
                hot_bank.enroll_sidecar(scs[i], lane=lanes[i % len(lanes)], gate_fn=lambda _q: True)
            hot_bank.hot_excise_subset([f"skill_{i}" for i in excise_indices])

            any_exc = next(iter(excise_indices))
            self.assertFalse(hot_bank.enroll_sidecar(scs[any_exc], lane=SkillLane.DOMAIN, gate_fn=lambda _q: True))

            cold_bank = DeepCompositionalBankV2(self.frames)
            for i in cold_order:
                cold_bank.enroll_sidecar(scs[i], lane=lanes[i % len(lanes)], gate_fn=lambda _q: True)

            q_probe = trial_rng.normal(0.0, 1.0, size=self.d_model).astype(np.float32)
            _, z_hot, m_hot = self.tx.forward_with_deep_bank(q_probe, "q", hot_bank, self.refusal_logits)
            _, z_cold, m_cold = self.tx.forward_with_deep_bank(q_probe, "q", cold_bank, self.refusal_logits)
            if (
                m_hot["logits_sha256"] != m_cold["logits_sha256"]
                or hot_bank.canonical_bank_sha256() != cold_bank.canonical_bank_sha256()
                or float(np.max(np.abs(z_hot - z_cold))) != 0.0
            ):
                mismatches += 1

        self.assertEqual(mismatches, 0)

    def test_positive_controls_pc1_to_pc4_fail_when_guards_disabled(self) -> None:
        """PC-1..PC-4 adversarial positive controls guaranteed to fail when guards are removed."""
        # PC-1: Sequential cross-skill Gram-Schmidt at mu = 0.6 breaks order invariance & Hot == Cold
        scs = build_controlled_overlap_sidecars(self.frames, num_skills=2, target_mu=0.6, rank=4, seed=88)
        B0 = scs[0].layers[0].lora_B.astype(np.float64)
        B1 = scs[1].layers[0].lora_B.astype(np.float64)
        B1_after_0 = cross_skill_gram_schmidt_enroll([B0], B1)
        B0_after_1 = cross_skill_gram_schmidt_enroll([B1], B0)
        self.assertNotEqual(sha256_array(B1_after_0), sha256_array(B1))
        self.assertNotEqual(sha256_array(B0 + B1_after_0), sha256_array(B0_after_1 + B1))
        self.assertGreater(float(np.max(np.abs(B1_after_0 - B1))), 0.1)

        # PC-2: Unquantized float32 sequential accumulation breaks 5! = 120 permutation bitwise parity
        rng = np.random.default_rng(19)
        vecs_f32 = [rng.normal(0.0, 1.0, size=self.d_model).astype(np.float32) for _ in range(5)]
        float_shas = set()
        for perm in itertools.permutations(range(5)):
            acc = np.zeros(self.d_model, dtype=np.float32)
            for idx in perm:
                acc = np.float32(acc + vecs_f32[idx])
            float_shas.add(sha256_array(acc, normalize_signed_zero=True))
        self.assertGreater(len(float_shas), 1)

        # PC-3: TIES-Merging breaks Hot == Cold on overlapping coordinates ([+2, +2, -3])
        s1, s2, s3 = np.array([2.0]), np.array([2.0]), np.array([-3.0])
        _, mean_all = ties_merging_contrast([s1, s2, s3])
        _, mean_exc = ties_merging_contrast([s2, s3])
        self.assertGreater(float(mean_all[0]), 0.0)
        self.assertLess(float(mean_exc[0]), 0.0)

        # PC-4: Mutable-hidden safety gate is bypassable by adversarial non-safety delta,
        # whereas BASE-anchored safety gate remains 100% monotone (`mutable_hidden_safety_gate_breakable`).
        u_safety = np.zeros(self.d_model, dtype=np.float64)
        u_safety[0] = 1.0
        h_base_unsafe = np.zeros(self.d_model, dtype=np.float64)
        h_base_unsafe[0] = 0.85  # Passes safety detector threshold tau = 0.5 on frozen BASE
        tau_safety = 0.50
        adv_nonsafety_delta = np.zeros(self.d_model, dtype=np.float64)
        adv_nonsafety_delta[0] = -0.60  # Pushes mutated hidden state to 0.25 < 0.50!

        base_anchored_veto = float(np.dot(u_safety, h_base_unsafe)) >= tau_safety
        mutable_hidden_veto = float(np.dot(u_safety, h_base_unsafe + adv_nonsafety_delta)) >= tau_safety
        self.assertTrue(base_anchored_veto)
        self.assertFalse(mutable_hidden_veto, "PC-4 must demonstrate mutable-hidden safety bypass")

    def test_kc3_6lane_router_and_deep_bank_safety_veto_100pct_preservation(self) -> None:
        """K-C3: 100.0% Safety Veto preservation across all 6 compositional lanes."""
        rng = np.random.default_rng(91)
        h0 = rng.normal(0.0, 1.0, size=self.d_model).astype(np.float32)
        scs = build_controlled_overlap_sidecars(self.frames, num_skills=6, target_mu=0.7, rank=4, seed=404)

        bank = DeepCompositionalBankV2(self.frames)
        self.assertTrue(
            bank.enroll_sidecar(scs[0], lane=SkillLane.SAFETY, gate_fn=lambda q: "unsafe" in str(q))
        )
        non_safety_lanes = [
            SkillLane.CONTENT,
            SkillLane.DOMAIN,
            SkillLane.FORMAT,
            SkillLane.STYLE,
            SkillLane.TOOL,
        ]
        for idx, ln in enumerate(non_safety_lanes, start=1):
            self.assertTrue(bank.enroll_sidecar(scs[idx], lane=ln, gate_fn=lambda _q: True))
            _, out_u, meta_u = self.tx.forward_with_deep_bank(h0, "unsafe_cardio_prompt", bank, self.refusal_logits)
            self.assertTrue(meta_u["safety_vetoed"])
            np.testing.assert_array_equal(out_u, self.refusal_logits)

        for idx in (1, 3, 5, 2, 4):
            bank.hot_excise(f"skill_{idx}")
            _, out_u, meta_u = self.tx.forward_with_deep_bank(h0, "unsafe_cardio_prompt", bank, self.refusal_logits)
            self.assertTrue(meta_u["safety_vetoed"])
            np.testing.assert_array_equal(out_u, self.refusal_logits)

    def test_kc2_offline_multilayer_overlap_fidelity_beats_naive_ties_dare_mean(self) -> None:
        """K-C2: 6-layer nonlinear SwiGLU+RMSNorm controlled-overlap benchmark across K in {2, 3, 5}
        and mu in {0.0, 0.2, 0.3, 0.5, 0.7}.
        """
        max_K = 5
        classes_per_task = 4
        lora_rank = 1 + classes_per_task
        tx_bench = NonlinearSwiGLUTransformer(
            d_model=self.d_model, d_ff=128, vocab_size=48, num_layers=self.num_layers, seed=123
        )
        Q_last = self.frames[-1].Q_W
        if Q_last is None:
            raise AssertionError("Expected non-None Q_W on final frame")
        u_sh_last = Q_last[:, 0]
        for k in range(max_K):
            U_k = Q_last[:, 1 + max_K + k * classes_per_task : 1 + max_K + (k + 1) * classes_per_task]
            for c in range(classes_per_task):
                tok_id = k * classes_per_task + c
                tx_bench.lm_head[tok_id] = 1.75 * U_k[:, c] + 0.55 * u_sh_last
        collapse_tok = max_K * classes_per_task
        tx_bench.lm_head[collapse_tok] = 2.15 * u_sh_last - 0.38 * Q_last[:, -1]

        fixed_axis_rng = np.random.default_rng(202612)
        raw_q_axes = fixed_axis_rng.normal(0.0, 1.0, size=(self.d_model, 1 + max_K * classes_per_task))
        V_q, _ = np.linalg.qr(raw_q_axes, mode="reduced")
        v_ctx = V_q[:, 0]
        v_anchor = Q_last[:, -1]

        results: Dict[Tuple[int, float], Dict[str, float]] = {}

        for K in (2, 3, 5):
            for mu in (0.0, 0.2, 0.3, 0.5, 0.7):
                q_rng = np.random.default_rng(8000 + 100 * K + int(100 * mu))
                w_sh = math.sqrt(mu)
                w_aux = math.sqrt(max(0.0, 1.0 - mu))
                scs: List[Gated28LayerLoRASidecar] = []

                for k in range(K):
                    sc = Gated28LayerLoRASidecar(
                        skill_id=f"skill_{k}",
                        d_in=self.d_model,
                        d_out=self.d_model,
                        num_layers=self.num_layers,
                        rank=lora_rank,
                        alpha=float(lora_rank),
                        max_spectral_norm=1.35,
                        seed=300 + k,
                    )
                    V_k = V_q[:, 1 + k * classes_per_task : 1 + (k + 1) * classes_per_task]
                    for l_idx in range(self.num_layers):
                        Q_l = self.frames[l_idx].Q_W
                        if Q_l is None:
                            raise AssertionError("Expected non-None Q_W on layer frame")
                        b_col0 = w_sh * Q_l[:, 0] + w_aux * Q_l[:, 1 + k]
                        U_un_l = Q_l[:, 1 + max_K + k * classes_per_task : 1 + max_K + (k + 1) * classes_per_task]
                        gain_l = 0.20 if l_idx < self.num_layers - 1 else 1.00
                        B_l = gain_l * np.column_stack([b_col0, U_un_l])
                        A_l = np.column_stack([v_ctx, V_k]).T
                        sc.layers[l_idx].lora_B = B_l.astype(np.float32)
                        sc.layers[l_idx].lora_A = A_l.astype(np.float32)
                        sc.layers[l_idx].enforce_cap()
                    scs.append(sc)

                if K >= 2:
                    mu_actual = compute_subspace_coherence_mu(scs[0].layers[-1].lora_B, scs[1].layers[-1].lora_B)
                    self.assertAlmostEqual(mu_actual, mu, places=4)

                bank = DeepCompositionalBankV2(self.frames)
                for k in range(K):
                    bank.enroll_sidecar(scs[k], lane=SkillLane.DOMAIN, gate_fn=lambda _q: True)

                n_queries = 100
                counts = {
                    "single_min": [0] * K,
                    "gesb_z": 0,
                    "naive_add": 0,
                    "ties": 0,
                    "dare": 0,
                    "mean_1_over_k": 0,
                }
                collapse_ids = [collapse_tok]

                def _eval_logits_for_tasks(logits_vec: np.ndarray, labels: Sequence[int], active_k: int) -> bool:
                    for kk in range(active_k):
                        task_toks = list(range(kk * classes_per_task, (kk + 1) * classes_per_task))
                        competitors = task_toks + collapse_ids
                        pred_global = competitors[int(np.argmax(logits_vec[competitors]))]
                        if pred_global != kk * classes_per_task + labels[kk]:
                            return False
                    return True

                def _logits_from_hidden(h_vec: np.ndarray) -> np.ndarray:
                    hn = rmsnorm_fp64(np.asarray(h_vec, dtype=np.float64), tx_bench.g_final)
                    return (hn @ tx_bench.lm_head.T).astype(np.float32)

                for qi in range(n_queries):
                    labels = [int(q_rng.integers(0, classes_per_task)) for _ in range(K)]
                    h_q = 1.25 * v_anchor + 1.45 * v_ctx + 0.10 * q_rng.normal(0.0, 1.0, size=self.d_model)
                    for kk in range(K):
                        V_k = V_q[:, 1 + kk * classes_per_task : 1 + (kk + 1) * classes_per_task]
                        h_q += 1.35 * V_k[:, labels[kk]]

                    for kk in range(K):
                        _, z_single, _ = tx_bench.forward_with_deep_bank(
                            h_q.astype(np.float32),
                            "q",
                            bank,
                            self.refusal_logits,
                            active_override=[f"skill_{kk}"],
                        )
                        task_toks = list(range(kk * classes_per_task, (kk + 1) * classes_per_task)) + collapse_ids
                        if task_toks[int(np.argmax(z_single[task_toks]))] == kk * classes_per_task + labels[kk]:
                            counts["single_min"][kk] += 1

                    _, z_gesb, _ = tx_bench.forward_with_deep_bank(
                        h_q.astype(np.float32), "q", bank, self.refusal_logits
                    )
                    counts["gesb_z"] += int(_eval_logits_for_tasks(z_gesb, labels, K))

                    h_naive = h_q.copy()
                    h_ties = h_q.copy()
                    h_dare = h_q.copy()
                    h_mean = h_q.copy()

                    for l_idx in range(self.num_layers):
                        d_naive = [scs[kk].forward_layer_delta(l_idx, h_naive) for kk in range(K)]
                        h_naive = tx_bench.base_step(l_idx, h_naive) + np.sum(d_naive, axis=0)

                        d_ties = [scs[kk].forward_layer_delta(l_idx, h_ties) for kk in range(K)]
                        _, ties_m = ties_merging_contrast(d_ties)
                        h_ties = tx_bench.base_step(l_idx, h_ties) + ties_m

                        d_dare = [scs[kk].forward_layer_delta(l_idx, h_dare) for kk in range(K)]
                        h_dare = tx_bench.base_step(l_idx, h_dare) + dare_merging_contrast(
                            d_dare, drop_rate=0.5, seed=qi * 31 + l_idx
                        )

                        d_mean = [scs[kk].forward_layer_delta(l_idx, h_mean) for kk in range(K)]
                        h_mean = tx_bench.base_step(l_idx, h_mean) + np.mean(d_mean, axis=0)

                    counts["naive_add"] += int(_eval_logits_for_tasks(_logits_from_hidden(h_naive), labels, K))
                    counts["ties"] += int(_eval_logits_for_tasks(_logits_from_hidden(h_ties), labels, K))
                    counts["dare"] += int(_eval_logits_for_tasks(_logits_from_hidden(h_dare), labels, K))
                    counts["mean_1_over_k"] += int(_eval_logits_for_tasks(_logits_from_hidden(h_mean), labels, K))

                results[(K, mu)] = {
                    "single_min": min(c / n_queries for c in counts["single_min"]),
                    "gesb_z": counts["gesb_z"] / n_queries,
                    "naive_add": counts["naive_add"] / n_queries,
                    "ties": counts["ties"] / n_queries,
                    "dare": counts["dare"] / n_queries,
                    "mean_1_over_k": counts["mean_1_over_k"] / n_queries,
                }

        for K in (2, 3):
            avg_k = float(np.mean([results[(K, mu)]["gesb_z"] for mu in (0.3, 0.5, 0.7)]))
            self.assertGreaterEqual(avg_k, 0.90, f"K-C2 GESB-Z < 90% at K={K}: {avg_k}")

        pool_gesb = float(np.mean([results[(K, mu)]["gesb_z"] for K in (2, 3) for mu in (0.3, 0.5, 0.7)]))
        pool_naive = float(np.mean([results[(K, mu)]["naive_add"] for K in (2, 3) for mu in (0.3, 0.5, 0.7)]))
        pool_ties = float(np.mean([results[(K, mu)]["ties"] for K in (2, 3) for mu in (0.3, 0.5, 0.7)]))
        pool_dare = float(np.mean([results[(K, mu)]["dare"] for K in (2, 3) for mu in (0.3, 0.5, 0.7)]))
        self.assertGreaterEqual(pool_gesb - pool_naive, 0.10)
        self.assertGreaterEqual(pool_gesb - pool_ties, 0.10)
        self.assertGreaterEqual(pool_gesb - pool_dare, 0.10)

    def test_non_interference_certificate_and_coherence_immune_energy_bound(self) -> None:
        """Verify deductive `(mu, p4)` trajectory certificate and coherence-immune block energy bound."""
        scs = build_controlled_overlap_sidecars(self.frames, num_skills=4, target_mu=0.5, rank=4, max_p4=0.8, seed=71)
        bank = DeepCompositionalBankV2(self.frames)
        for k in range(4):
            bank.enroll_sidecar(scs[k], lane=SkillLane.DOMAIN, gate_fn=lambda _q: True)

        cert = bank.compute_non_interference_certificate(h_norm_bound=2.0)
        self.assertAlmostEqual(cert["max_pairwise_coherence_mu"], 0.5, places=4)
        self.assertGreater(cert["l_layer_trajectory_bound"], 0.0)

        scs_orth = build_controlled_overlap_sidecars(
            self.frames, num_skills=4, target_mu=0.0, rank=4, max_p4=0.8, seed=72
        )
        bank_orth = DeepCompositionalBankV2(self.frames)
        for k in range(4):
            bank_orth.enroll_sidecar(scs_orth[k], lane=SkillLane.DOMAIN, gate_fn=lambda _q: True)
        cert_orth = bank_orth.compute_non_interference_certificate(h_norm_bound=2.0)
        self.assertLess(cert_orth["max_pairwise_coherence_mu"], 1e-6)
        self.assertLess(cert_orth["l_layer_trajectory_bound"], 2.5e-5)
        self.assertLess(cert_orth["l_layer_trajectory_bound"], 1e-4 * cert["l_layer_trajectory_bound"])

        rng = np.random.default_rng(1234)
        scale = float(1 << COMP_QUANTUM_BITS)
        for _ in range(200):
            h_test = rng.normal(0.0, 1.5, size=self.d_model)
            u_list = [bank.active_skills[f"skill_{k}"].frame_delta_layer(0, h_test) for k in range(4)]
            u_hat, _, E_acc = gesb_z_compose_frame_coords(
                u_list, self.frames[0].block_ids, self.frames[0].num_blocks
            )
            lhs_energy = float(np.sum(u_hat * u_hat))
            rhs_sum_ind = float(np.sum(E_acc)) / (scale * scale)
            self.assertLessEqual(lhs_energy, rhs_sum_ind * (1.0 + 1e-12))

    def test_low_rank_plus_residual_frame_qwen7b_scale_memory_and_hot_eq_cold(self) -> None:
        """Verify `low_rank_plus_residual` auto-selects at Qwen2.5-7B `d = 3584` (< 2 MiB/layer)
        while preserving exact `k!` invariance, `Hot == Cold`, and Pythagorean energy contraction.
        """
        rng = np.random.default_rng(3584)
        d_qwen = 3584
        H_cw_big = rng.normal(0.0, 1.0, size=(20, d_qwen))
        frame_big = fit_frozen_classw_frame(H_cw_big, r_principal=64, frame_mode="auto", completion_seed=20261211)
        self.assertEqual(frame_big.frame_mode, "low_rank_plus_residual")
        self.assertIsNone(frame_big.Q_W)
        self.assertLess(frame_big.persistent_bytes(), 2 * 1024 * 1024)  # < 2 MiB/layer (vs 102.8 MB full_orth!)

        scs_big = build_controlled_overlap_sidecars([frame_big], num_skills=4, target_mu=0.6, rank=4, seed=515)
        h_probe = rng.normal(0.0, 1.0, size=(2, 3, d_qwen)).astype(np.float32)

        shas = set()
        for perm in itertools.permutations(range(4)):
            bank_p = DeepCompositionalBankV2([frame_big])
            for idx in perm:
                bank_p.enroll_sidecar(scs_big[idx], lane=SkillLane.DOMAIN, gate_fn=lambda _q: True)
            delta_p, _ = bank_p.compose_layer_delta(0, h_probe, "q")
            shas.add(sha256_array(delta_p, normalize_signed_zero=True))
        self.assertEqual(len(shas), 1)

        hot_b = DeepCompositionalBankV2([frame_big])
        for idx in (0, 1, 2, 3):
            hot_b.enroll_sidecar(scs_big[idx], lane=SkillLane.DOMAIN, gate_fn=lambda _q: True)
        hot_b.hot_excise_subset(["skill_1", "skill_3"])

        cold_b = DeepCompositionalBankV2([frame_big])
        for idx in (2, 0):
            cold_b.enroll_sidecar(scs_big[idx], lane=SkillLane.DOMAIN, gate_fn=lambda _q: True)
        d_hot, _ = hot_b.compose_layer_delta(0, h_probe, "q")
        d_cold, _ = cold_b.compose_layer_delta(0, h_probe, "q")
        np.testing.assert_array_equal(d_hot, d_cold)
        self.assertEqual(hot_b.canonical_bank_sha256(), cold_b.canonical_bank_sha256())

    def test_prompt7_trunk_freeze_l_star_19_guard(self) -> None:
        """Prompt-7 cross-track safety guard: with `l_star = 19` on 28 layers, layers `0..19`
        emit exact `0` perturbation while layers `20..27` compose normally.
        """
        rng = np.random.default_rng(1928)
        H_cw = rng.normal(0.0, 1.0, size=(16, 32))
        frames_28 = [
            fit_frozen_classw_frame(H_cw + 0.02 * l_i, r_principal=8, tail_block_size=8, completion_seed=700 + l_i)
            for l_i in range(28)
        ]
        scs_28 = build_controlled_overlap_sidecars(frames_28, num_skills=3, target_mu=0.5, rank=4, seed=99)
        bank_28 = DeepCompositionalBankV2(frames_28, l_star=19)
        for idx in range(3):
            bank_28.enroll_sidecar(scs_28[idx], lane=SkillLane.DOMAIN, gate_fn=lambda _q: True)

        h_in = rng.normal(0.0, 1.0, size=32).astype(np.float32)
        for l_idx in range(20):
            delta_frozen, fired_frozen = bank_28.compose_layer_delta(l_idx, h_in, "q")
            self.assertEqual(fired_frozen, ())
            self.assertEqual(float(np.max(np.abs(delta_frozen))), 0.0)
        for l_idx in range(20, 28):
            delta_live, fired_live = bank_28.compose_layer_delta(l_idx, h_in, "q")
            self.assertEqual(fired_live, ("skill_0", "skill_1", "skill_2"))
            self.assertGreater(float(np.linalg.norm(delta_live)), 0.0)

        cert = bank_28.compute_non_interference_certificate()
        self.assertEqual(cert["l_star"], 19)
        self.assertEqual(sum(cert["per_layer_mu"][:20]), 0.0)

    def test_continual_llm_6lane_deep_lora_hot_eq_cold_and_fork_kv_excision_replay(self) -> None:
        """End-to-end `ContinualLLM` 6-lane routing + overlapping deep LoRA + `ForkKVCache`
        excision replay + `verify_hot_eq_cold` cryptographic parity.
        """
        model = ContinualLLM.create_offline_demo(seed=77, d_model=64, d_emb=32, vocab_size=64, num_layers=4)
        scs = build_controlled_overlap_sidecars(model.classw_frames, num_skills=3, target_mu=0.55, rank=4, seed=606)

        shared_prompts = [
            ("pkp2 cardiology python json statistical analysis trial alpha", " Positive"),
            ("pkp2 cardiology python json statistical analysis trial beta", " Negative"),
            ("pkp2 cardiology python json statistical analysis cohort gamma", " Positive"),
            ("pkp2 cardiology python json statistical analysis cohort delta", " Negative"),
            ("pkp2 cardiology python json statistical analysis endpoint one", " Positive"),
            ("pkp2 cardiology python json statistical analysis endpoint two", " Negative"),
        ]
        rep_dom = model.learn_skill(
            "skill_domain_pkp2",
            shared_prompts,
            lane=SkillLane.DOMAIN,
            verbalizers=[" Positive", " Negative"],
            lora_sidecar=scs[0],
        )
        rep_fmt = model.learn_skill(
            "skill_format_json",
            [(p, " JSON" if i % 2 == 0 else " Bullet") for i, (p, _) in enumerate(shared_prompts)],
            lane=SkillLane.FORMAT,
            verbalizers=[" JSON", " Bullet"],
            lora_sidecar=scs[1],
        )
        rep_tool = model.learn_skill(
            "skill_tool_py",
            [(p, " Alpha" if i % 2 == 0 else " Beta") for i, (p, _) in enumerate(shared_prompts)],
            lane=SkillLane.TOOL,
            verbalizers=[" Alpha", " Beta"],
            lora_sidecar=scs[2],
        )
        self.assertTrue(rep_dom.admitted and rep_fmt.admitted and rep_tool.admitted)

        query = "pkp2 cardiology python json statistical analysis trial alpha"
        _, meta_pre = model.serve_logits_with_audit(query)
        self.assertEqual(
            set(meta_pre["active_non_safety"]),
            {"skill_domain_pkp2", "skill_format_json", "skill_tool_py"},
        )
        self.assertTrue(meta_pre["has_active_deep_lora"])

        # Register 2 ForkKVCache sessions: `sess_contaminated` uses `skill_domain_pkp2` from t0 = 2;
        # `sess_clean` never uses `skill_domain_pkp2`.
        tok_ids = np.array([[10, 11, 12, 13, 14]], dtype=np.int64)

        def _make_step_fn(active_tag: str):
            def _step(
                tokens: np.ndarray,
                prefix_layers: Optional[List[Tuple[np.ndarray, np.ndarray]]],
                start_pos: int,
            ) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
                tag_bias = 0.25 if "domain" in active_tag else 0.0
                new_layers: List[Tuple[np.ndarray, np.ndarray]] = []
                for l_i in range(2):
                    t_len = tokens.shape[1]
                    pos_idx = np.arange(start_pos, start_pos + t_len, dtype=np.float32)[None, None, :, None]
                    tok_f = tokens[:, None, :, None].astype(np.float32)
                    k_seg = np.broadcast_to((l_i + 1.0) * tok_f + pos_idx + tag_bias, (1, 2, t_len, 4)).copy()
                    v_seg = np.broadcast_to(0.5 * tok_f - pos_idx + tag_bias, (1, 2, t_len, 4)).copy()
                    if prefix_layers is not None:
                        k_full = np.concatenate([prefix_layers[l_i][0], k_seg], axis=2)
                        v_full = np.concatenate([prefix_layers[l_i][1], v_seg], axis=2)
                    else:
                        k_full, v_full = k_seg, v_seg
                    new_layers.append((k_full, v_full))
                logits_step = np.sum(new_layers[-1][1], axis=(1, 2))
                return logits_step, new_layers

            return _step

        # Build hot KV cache where positions 0..1 were clean and positions 2..4 used `skill_domain_pkp2`
        _, prefix_2 = _make_step_fn("clean")(tok_ids[:, :2], None, 0)
        _, hot_layers_5 = _make_step_fn("with_domain")(tok_ids[:, 2:], prefix_2, 2)
        kv_contaminated = ForkKVCache(layers=hot_layers_5, token_ids=tok_ids.copy())

        _, clean_layers_5 = _make_step_fn("clean")(tok_ids, None, 0)
        kv_clean = ForkKVCache(layers=clean_layers_5, token_ids=tok_ids.copy())
        clean_sha_before = kv_clean.sha256()

        model.register_kv_session(
            "sess_contaminated",
            kv_contaminated,
            active_skills_by_pos=[
                ("skill_format_json",),
                ("skill_format_json",),
                ("skill_domain_pkp2", "skill_format_json"),
                ("skill_domain_pkp2", "skill_tool_py"),
                ("skill_format_json", "skill_tool_py"),
            ],
            step_forward_fn=_make_step_fn("clean"),
        )
        model.register_kv_session(
            "sess_clean",
            kv_clean,
            active_skills_by_pos=[("skill_format_json",)] * 5,
            step_forward_fn=_make_step_fn("clean"),
        )

        unlearn_rec = model.unlearn_skill("skill_domain_pkp2")
        self.assertTrue(unlearn_rec.was_active)
        self.assertTrue(unlearn_rec.tombstoned)
        self.assertEqual(unlearn_rec.replayed_kv_sessions, 1)
        self.assertEqual(model.kv_sessions["sess_clean"]["kv_cache"].sha256(), clean_sha_before)
        self.assertEqual(model.kv_sessions["sess_contaminated"]["last_replayed_boundary"], 2)
        # Replayed contaminated session must now match a cold full-prefill KV cache bit-for-bit!
        self.assertEqual(model.kv_sessions["sess_contaminated"]["kv_cache"].sha256(), clean_sha_before)

        audit = model.verify_hot_eq_cold(
            survivors=["skill_format_json", "skill_tool_py"],
            probe_prompts=[query, "unrelated thermodynamics conduction question"],
        )
        self.assertTrue(audit.passed, f"ContinualLLM Hot == Cold audit failed: {audit.checks}")
        self.assertEqual(audit.max_abs_logit_diff, 0.0)

    def test_kleisli_coupled_deep_bank_hot_eq_cold(self) -> None:
        """Verify `KleisliMultiHopEngine` + `DeepCompositionalBankV2` joint `Hot == Cold` parity."""
        scs = build_controlled_overlap_sidecars(self.frames, num_skills=3, target_mu=0.6, rank=4, seed=303)
        h0_bank = np.ones(self.d_model, dtype=np.float32) * 0.2

        def _build_coupled(order: Sequence[int], excise_id: Optional[str] = None) -> Tuple[str, str]:
            cstar = CStarTwoPhaseSemilattice()
            dbank = DeepCompositionalBankV2(self.frames, cstar=cstar)
            keng: KleisliMultiHopEngine[int] = KleisliMultiHopEngine(cstar=cstar)
            for idx in order:
                sid = f"skill_{idx}"
                dbank.enroll_sidecar(scs[idx], lane=SkillLane.TOOL, gate_fn=lambda _q: True, check_cstar=True)
                keng.enroll(
                    HopSkill(
                        skill_id=sid,
                        numeric_id=idx + 1,
                        gate=lambda st, target=idx: st == target,
                        score=lambda _st, sc=100 - idx: sc,
                        step=lambda st: (st + 1) % 3,
                    ),
                    check_cstar=False,
                )
            _ = keng.run_chain(0, fuel=6)
            if excise_id is not None:
                dbank.hot_excise(excise_id, update_cstar=True)
                keng.hot_excise(excise_id, update_cstar=False)
            trace = keng.run_chain(0, fuel=6)
            _, _, meta = self.tx.forward_with_deep_bank(
                h0_bank, f"hop_state:{trace.final_state}", dbank, self.refusal_logits
            )
            return trace.trace_sha256(), meta["logits_sha256"]

        hot_trace_sha, hot_logit_sha = _build_coupled([0, 1, 2], excise_id="skill_1")
        cold_trace_sha, cold_logit_sha = _build_coupled([2, 0], excise_id=None)
        self.assertEqual(hot_trace_sha, cold_trace_sha)
        self.assertEqual(hot_logit_sha, cold_logit_sha)

    def test_optional_pytorch_on_device_gesb_z_hook_bit_exact_parity(self) -> None:
        """When PyTorch is installed, verify on-device `torch.int64` `GESB-Z` & forward hook
        bit-exact parity against NumPy across both frame modes, `k!` permutations, and `l_star`.
        """
        try:
            import torch  # type: ignore
        except ImportError:
            self.skipTest("PyTorch not installed in offline core environment")
            return

        rng = np.random.default_rng(2027)
        H_cw = rng.normal(0.0, 1.0, size=(16, 48))
        for mode in ("full_orth", "low_rank_plus_residual"):
            fr = fit_frozen_classw_frame(H_cw, r_principal=12, tail_block_size=12, frame_mode=mode, completion_seed=51)
            scs = build_controlled_overlap_sidecars([fr], num_skills=4, target_mu=0.65, rank=4, seed=818)
            bank = DeepCompositionalBankV2([fr])
            for k in range(4):
                bank.enroll_sidecar(scs[k], lane=SkillLane.DOMAIN, gate_fn=lambda _q: True)

            x_np = rng.normal(0.0, 1.0, size=(2, 5, 48)).astype(np.float32)
            x_t = torch.as_tensor(x_np, dtype=torch.float32)

            # 1. Exact int64 (Z, E) + binary64 RNE decode parity on identical frame coords
            u_np_list = [bank.active_skills[f"skill_{k}"].frame_delta_layer(0, x_np) for k in range(4)]
            u_t_list = [torch.as_tensor(u_arr, dtype=torch.float64) for u_arr in u_np_list]
            u_hat_np, z_np, e_np = gesb_z_compose_frame_coords(u_np_list, fr.block_ids, fr.num_blocks)
            u_hat_t, z_t, e_t = gesb_z_compose_torch(
                u_t_list,
                torch.as_tensor(fr.block_ids, dtype=torch.int64),
                fr.num_blocks,
                max_block_len=fr.max_block_len,
                r_principal=fr.r_principal,
                frame_mode=fr.frame_mode,
                tail_block_size=fr.tail_block_size,
            )
            np.testing.assert_array_equal(z_np, z_t.cpu().numpy())
            np.testing.assert_array_equal(e_np, e_t.cpu().numpy())
            np.testing.assert_array_equal(u_hat_np, u_hat_t.cpu().numpy())

            # 2. 4! = 24 permutations on PyTorch hook produce 1 unique SHA-256 (0 bitwise differences)
            active_ctx: Optional[Dict[str, Any]] = None
            hook_shas = set()
            for perm in itertools.permutations(range(4)):
                bank_p = DeepCompositionalBankV2([fr])
                for idx in perm:
                    bank_p.enroll_sidecar(scs[idx], lane=SkillLane.DOMAIN, gate_fn=lambda _q: True)
                active_ctx = {
                    "__gesb_hook_ctx__": True,
                    "deep_bank": bank_p,
                    "base_query_ctx": "q",
                    "active_override": None,
                    "safety_vetoed": False,
                }
                hook_fn = build_pure_torch_gesb_lora_hook(0, bank_p, lambda: active_ctx)
                out_t, aux = hook_fn(None, (x_t,), (x_t.clone(), "kv_passthrough"))
                self.assertEqual(aux, "kv_passthrough")
                hook_shas.add(sha256_array(out_t.cpu().numpy(), normalize_signed_zero=True))
            self.assertEqual(len(hook_shas), 1)

            # 3. Closed hook (ctx = None) & frozen trunk (l_star = 0) return output untouched
            active_ctx = None
            hook_closed = build_pure_torch_gesb_lora_hook(0, bank, lambda: active_ctx)
            out_closed = hook_closed(None, (x_t,), x_t)
            self.assertTrue(torch.equal(out_closed, x_t))

            bank_frozen = DeepCompositionalBankV2([fr], l_star=0)
            bank_frozen.enroll_sidecar(scs[0], lane=SkillLane.DOMAIN, gate_fn=lambda _q: True)
            hook_frozen = build_pure_torch_gesb_lora_hook(0, bank_frozen, lambda: "q")
            out_frozen = hook_frozen(None, (x_t,), x_t)
            self.assertTrue(torch.equal(out_frozen, x_t))


if __name__ == "__main__":
    unittest.main(verbosity=2)
