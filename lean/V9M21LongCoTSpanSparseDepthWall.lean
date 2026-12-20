import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.GCongr

/-!
# V9-M21 (Domain F4) — 8K-64K CoT Autoregressive KL Telescoping, Horizon-Independent
# Span-Sparse Envelope & the 80-128 Layer Depth Wall

Lean 4.36.0 with targeted Mathlib imports, compiled with `-DwarningAsError=true`.
No proof holes, no custom axioms, no kernel-bypassing evaluation (see the `#print axioms`
block at the end of the file).

Fuses Claude Stage-1 `F4-B01` (scalar trace compounding, span-sparse envelope) with Track-B
Stage-1 `F4-B03` (exact autoregressive KL chain rule, softmax KL bridge) and `F4-B05`
(V5-M12 `geom` depth amplification vs tail isolation).

* Part 0   — primitives (`dot`).
* Part I   — scalar trace model: `cot_linear_compounding`, `cot_budget_exhausted` (obstruction);
             `trace_span_sparse_envelope` (fix) + two witnesses.
* Part II  — softmax single-step bridge: `kl_softmax_eq_lse_gap`, `kl_softmax_le_quarter_sq`,
             `kl_softmax_zero_delta`, `klDiv_self_zero`.
* Part III — exact `T`-step autoregressive chain rule `seqKL_chain_rule`; generic gated
             telescope `seqKL_gated_bound` / `seqKL_gated_eq`; position-span gate
             `expectedActive_posGate`; MAIN FIX `span_sparse_cot_kl_bound`
             (`seqKL ≤ |S| * ε_step` for EVERY horizon `T`); softmax form
             `span_sparse_softmax_kl_bound`; sequence-level Hot == Cold `excised_skill_hot_eq_cold`.
* Part IV  — binary countermodel: `dense_softgate_linear_blowup` (exact `T * κ`, `κ > 2/5`),
             `dense_softgate_unbounded`; exact `Upper == Lower` sharpness
             `span_sparse_sharp_binary`, `span_sparse_upper_eq_lower`; 64K-token witnesses.
* Part V   — depth: `geom_exp_lower_bound`, `geom_ge_nat`, `depth_amplification_wall`,
             `bottom_hook_depth_wall` (obstructions); `tail_layer_isolation_bounded` (exact
             `= geom ρ L_tail` for every depth `L ≥ L_tail`), `tail_layer_isolation_le`
             (fix) + 80- and 128-layer witnesses.

Scope note: these are statements about exact real-valued softmax decoders and an abstract
per-layer Lipschitz gain `ρ`. Measured `ρ` of a live 80-128 layer checkpoint, float16/bf16
rounding of the KL telescope, and multi-GPU kernels are outside this file.
-/

set_option autoImplicit false

noncomputable section

namespace JubileeV9.M21

open scoped BigOperators
open Finset

/-! ## Part 0 — Primitives -/

/-- Euclidean inner product on `Fin d → ℝ`. -/
def dot {d : ℕ} (u v : Fin d → ℝ) : ℝ := ∑ i : Fin d, u i * v i

theorem dot_self_eq_sum_sq {d : ℕ} (u : Fin d → ℝ) : dot u u = ∑ i : Fin d, u i ^ 2 := by
  unfold dot
  exact Finset.sum_congr rfl (fun i _ => by ring)

/-! ## Part I — Scalar trace model (Claude `F4-B01`) -/

/-- Sequence-level divergence of a `T`-token trace, written through the KL chain rule as the sum
of per-step conditional divergences `d t`. -/
def traceDiv (T : ℕ) (d : ℕ → ℝ) : ℝ := ∑ t ∈ range T, d t

/-- **Obstruction.** An always-on gate that meets a per-token trust region with equality gives a
trace divergence of exactly `T * ε`. -/
theorem cot_linear_compounding (T : ℕ) (ε : ℝ) :
    traceDiv T (fun _ => ε) = T * ε := by
  simp [traceDiv, Finset.sum_const, Finset.card_range, nsmul_eq_mul]

/-- **Obstruction.** For every positive per-token budget and every sequence budget `B`, some finite
reasoning length exhausts `B`. -/
theorem cot_budget_exhausted (ε B : ℝ) (hε : 0 < ε) :
    ∃ T : ℕ, B < traceDiv T (fun _ => ε) := by
  obtain ⟨T, hT⟩ := exists_nat_gt (B / ε)
  refine ⟨T, ?_⟩
  rw [cot_linear_compounding]
  have hne : ε ≠ 0 := ne_of_gt hε
  have hB : B = (B / ε) * ε := by field_simp
  calc B = (B / ε) * ε := hB
    _ < (T : ℝ) * ε := mul_lt_mul_of_pos_right hT hε

/-- **Fix (scalar span-sparse envelope).** Exact zero when the gate is off, at most `ε` when on:
the trace divergence is at most `ε` times the number of active tokens. -/
theorem trace_span_sparse_envelope (T : ℕ) (d : ℕ → ℝ) (g : ℕ → Bool) (ε : ℝ)
    (hoff : ∀ t, g t = false → d t = 0) (hon : ∀ t, g t = true → d t ≤ ε) :
    traceDiv T d ≤ ((range T).filter (fun t => g t = true)).card * ε := by
  unfold traceDiv
  rw [← Finset.sum_filter_add_sum_filter_not (range T) (fun t => g t = true)]
  have h2 : ∑ t ∈ (range T).filter (fun t => ¬ g t = true), d t = 0 := by
    apply Finset.sum_eq_zero
    intro t ht
    rw [Finset.mem_filter] at ht
    exact hoff t (by simpa using ht.2)
  have h1 : ∑ t ∈ (range T).filter (fun t => g t = true), d t ≤
      ∑ _t ∈ (range T).filter (fun t => g t = true), ε := by
    apply Finset.sum_le_sum
    intro t ht
    rw [Finset.mem_filter] at ht
    exact hon t ht.2
  rw [h2, add_zero]
  calc _ ≤ _ := h1
    _ = _ := by rw [Finset.sum_const, nsmul_eq_mul]

/-- Scalar witness gate 1: a 3-token span at the start of a 10-token trace. -/
def gW1 : ℕ → Bool := fun t => decide (t < 3)
def dW1 : ℕ → ℝ := fun t => if gW1 t = true then 1 / 10 else 0

theorem witness_trace_span_1 :
    (∀ t, gW1 t = false → dW1 t = 0) ∧ (∀ t, gW1 t = true → dW1 t ≤ 1 / 10) ∧
    traceDiv 10 dW1 = 3 / 10 ∧ ((range 10).filter (fun t => gW1 t = true)).card = 3 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro t ht; simp [dW1, ht]
  · intro t ht; simp [dW1, ht]
  · norm_num [traceDiv, dW1, gW1, Finset.sum_range_succ]
  · decide

/-- Scalar witness gate 2: a periodic span (every 4th token) on an 8-token trace. -/
def gW2 : ℕ → Bool := fun t => decide (t % 4 = 0)
def dW2 : ℕ → ℝ := fun t => if gW2 t = true then 1 / 20 else 0

theorem witness_trace_span_2 :
    (∀ t, gW2 t = false → dW2 t = 0) ∧ (∀ t, gW2 t = true → dW2 t ≤ 1 / 20) ∧
    traceDiv 8 dW2 = 1 / 10 ∧ ((range 8).filter (fun t => gW2 t = true)).card = 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro t ht; simp [dW2, ht]
  · intro t ht; simp [dW2, ht]
  · norm_num [traceDiv, dW2, gW2, Finset.sum_range_succ]
  · decide

/-! ## Part II — Softmax single-step bridge (Track-B `F4-B03`) -/

/-- Softmax probability distribution. -/
def softmax {n : ℕ} (z : Fin n → ℝ) : Fin n → ℝ :=
  fun i => Real.exp (z i) / ∑ j : Fin n, Real.exp (z j)

/-- Log-sum-exp partition function. -/
def lse {n : ℕ} (z : Fin n → ℝ) : ℝ := Real.log (∑ i : Fin n, Real.exp (z i))

/-- KL divergence `∑ i, p i * log (p i / q i)`. -/
def klDiv {n : ℕ} (p q : Fin n → ℝ) : ℝ := ∑ i : Fin n, p i * Real.log (p i / q i)

theorem sum_exp_pos {n : ℕ} [NeZero n] (z : Fin n → ℝ) : 0 < ∑ i : Fin n, Real.exp (z i) :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

theorem softmax_pos {n : ℕ} [NeZero n] (z : Fin n → ℝ) (i : Fin n) : 0 < softmax z i :=
  div_pos (Real.exp_pos _) (sum_exp_pos z)

theorem softmax_sum_one {n : ℕ} [NeZero n] (z : Fin n → ℝ) : ∑ i : Fin n, softmax z i = 1 := by
  unfold softmax
  simp only [div_eq_mul_inv, ← Finset.sum_mul]
  exact mul_inv_cancel₀ (ne_of_gt (sum_exp_pos z))

/-- Weighted variance bound `W ∑ w v² - (∑ w v)² ≤ (1/2) W² ‖v‖²`. -/
private theorem weighted_var_le_half {n : ℕ} (w v : Fin n → ℝ) (hw : ∀ i, 0 ≤ w i) :
    (∑ i, w i) * (∑ i, w i * v i ^ 2) - (∑ i, w i * v i) ^ 2 ≤
      (1 / 2) * (∑ i, w i) ^ 2 * ∑ i, v i ^ 2 := by
  have hpair : ∑ i, ∑ j, w i * w j * (v i - v j) ^ 2 =
      2 * ((∑ i, w i) * (∑ i, w i * v i ^ 2) - (∑ i, w i * v i) ^ 2) := by
    have h : ∀ i j, w i * w j * (v i - v j) ^ 2 =
        (w i * v i ^ 2) * w j + w i * (w j * v j ^ 2) - (2 * (w i * v i)) * (w j * v j) := by
      intro i j; ring
    simp only [h, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
      ← Finset.sum_mul]
    ring
  have hterm : ∀ i j, w i * w j * (v i - v j) ^ 2 ≤
      2 * (w i * w j) * (v i ^ 2 + v j ^ 2) -
        (if i = j then 4 * (w i ^ 2 * v i ^ 2) else 0) := by
    intro i j
    split_ifs with hij
    · subst hij; exact le_of_eq (by ring)
    · nlinarith [mul_nonneg (mul_nonneg (hw i) (hw j)) (sq_nonneg (v i + v j))]
  have hsum := Finset.sum_le_sum (fun i (_ : i ∈ (Finset.univ : Finset (Fin n))) =>
    Finset.sum_le_sum (fun j (_ : j ∈ (Finset.univ : Finset (Fin n))) => hterm i j))
  have hinner : ∀ i, ∑ j, (2 * (w i * w j) * (v i ^ 2 + v j ^ 2) -
        (if i = j then 4 * (w i ^ 2 * v i ^ 2) else 0)) =
      2 * (w i * v i ^ 2) * (∑ j, w j) + 2 * w i * (∑ j, w j * v j ^ 2) -
        4 * (w i ^ 2 * v i ^ 2) := by
    intro i
    rw [Finset.sum_sub_distrib, Finset.sum_ite_eq]
    simp only [Finset.mem_univ, ite_true]
    congr 1
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun j _ => by ring)
  have hR : ∑ i, ∑ j, (2 * (w i * w j) * (v i ^ 2 + v j ^ 2) -
        (if i = j then 4 * (w i ^ 2 * v i ^ 2) else 0)) =
      4 * ((∑ j, w j) * (∑ i, w i * v i ^ 2) - ∑ i, w i ^ 2 * v i ^ 2) := by
    rw [Finset.sum_congr rfl (fun i _ => hinner i), Finset.sum_sub_distrib,
      Finset.sum_add_distrib]
    simp only [← Finset.sum_mul, ← Finset.mul_sum]
    ring
  have hAM : (∑ j, w j) * (∑ i, w i * v i ^ 2) - ∑ i, w i ^ 2 * v i ^ 2 ≤
      (∑ j, w j) ^ 2 / 4 * ∑ i, v i ^ 2 := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_le_sum
    intro i _
    nlinarith [mul_nonneg (sq_nonneg ((∑ j, w j) - 2 * w i)) (sq_nonneg (v i))]
  rw [hpair, hR] at hsum
  linarith

private theorem second_deriv_upper_quad (A d1 d2 : ℝ → ℝ) (c : ℝ)
    (hA : ∀ t, HasDerivAt A (d1 t) t) (hd1 : ∀ t, HasDerivAt d1 (d2 t) t)
    (hle : ∀ t, d2 t ≤ c) : A 1 ≤ A 0 + d1 0 + c / 2 := by
  let h : ℝ → ℝ := fun t => (c / 2) * t ^ 2 - (A t - A 0 - t * d1 0)
  let h' : ℝ → ℝ := fun t => c * t - (d1 t - d1 0)
  have hDerivH : ∀ t, HasDerivAt h (h' t) t := by
    intro t
    have h1 : HasDerivAt (fun s => (c / 2) * s ^ 2) (c * t) t := by
      have hp := (hasDerivAt_pow 2 t).const_mul (c / 2)
      convert hp using 1; ring
    have h2 : HasDerivAt (fun s => A s - A 0 - s * d1 0) (d1 t - d1 0) t := by
      have hlin : HasDerivAt (fun s => s * d1 0) (d1 0) t := by
        simpa using (hasDerivAt_id t).mul_const (d1 0)
      exact ((hA t).sub_const (A 0)).sub hlin
    exact h1.sub h2
  have hDerivH' : ∀ t, HasDerivAt h' (c - d2 t) t := by
    intro t
    have h1 : HasDerivAt (fun s => c * s) c t := by
      simpa using (hasDerivAt_id t).const_mul c
    exact h1.sub ((hd1 t).sub_const (d1 0))
  have hh'Nonneg : ∀ t ∈ Set.Ici (0 : ℝ), 0 ≤ h' t := by
    intro t ht
    have hMono : MonotoneOn h' (Set.Ici 0) :=
      monotoneOn_of_deriv_nonneg (convex_Ici 0)
        (fun y _ => (hDerivH' y).continuousAt.continuousWithinAt)
        (fun y _ => (hDerivH' y).differentiableAt.differentiableWithinAt)
        (fun y _ => by rw [(hDerivH' y).deriv]; linarith [hle y])
    have h0 : h' 0 = 0 := by simp [h']
    simpa [h0] using hMono (Set.mem_Ici.mpr (le_refl 0)) ht ht
  have hMonoH : MonotoneOn h (Set.Ici 0) :=
    monotoneOn_of_deriv_nonneg (convex_Ici 0)
      (fun y _ => (hDerivH y).continuousAt.continuousWithinAt)
      (fun y _ => (hDerivH y).differentiableAt.differentiableWithinAt)
      (fun y hy => by
        rw [(hDerivH y).deriv]
        exact hh'Nonneg y (Set.mem_Ici.mpr (le_of_lt (by simpa [interior_Ici] using hy))))
  have hh0 : h 0 = 0 := by simp [h]
  have hh1 : 0 ≤ h 1 := by
    have h1 := hMonoH (Set.mem_Ici.mpr (le_refl 0))
      (Set.mem_Ici.mpr (by norm_num : (0 : ℝ) ≤ 1)) (by norm_num : (0 : ℝ) ≤ 1)
    linarith
  simp only [h] at hh1
  linarith

/-- Constant-free LSE upper quadratic model `LSE(z+d) ≤ LSE(z) + ⟨p, d⟩ + (1/4)‖d‖²`. -/
theorem lse_upper_quad {n : ℕ} [NeZero n] (z d : Fin n → ℝ) :
    lse (fun i => z i + d i) ≤ lse z + dot (softmax z) d + (1 / 4) * dot d d := by
  have hZpos : ∀ t : ℝ, 0 < ∑ v, Real.exp (z v + t * d v) := fun t =>
    Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  have hlin : ∀ (v : Fin n) (t : ℝ), HasDerivAt (fun s => z v + s * d v) (d v) t := by
    intro v t
    have h1 : HasDerivAt (fun s => s * d v) (1 * d v) t := (hasDerivAt_id t).mul_const (d v)
    rw [one_mul] at h1
    exact h1.const_add (z v)
  have hDerivZ : ∀ t, HasDerivAt (fun s => ∑ v, Real.exp (z v + s * d v))
      (∑ v, d v * Real.exp (z v + t * d v)) t := fun t =>
    HasDerivAt.fun_sum (u := Finset.univ) (fun v _ => ((hlin v t).exp).congr_deriv (mul_comm _ _))
  have hDerivN : ∀ t, HasDerivAt (fun s => ∑ v, d v * Real.exp (z v + s * d v))
      (∑ v, d v ^ 2 * Real.exp (z v + t * d v)) t := fun t =>
    HasDerivAt.fun_sum (u := Finset.univ) (fun v _ =>
      (((hlin v t).exp).const_mul (d v)).congr_deriv (by ring))
  have hA : ∀ t, HasDerivAt (fun s => Real.log (∑ v, Real.exp (z v + s * d v)))
      ((∑ v, d v * Real.exp (z v + t * d v)) / ∑ v, Real.exp (z v + t * d v)) t :=
    fun t => (hDerivZ t).log (ne_of_gt (hZpos t))
  have hd1 : ∀ t, HasDerivAt
      (fun s => (∑ v, d v * Real.exp (z v + s * d v)) / ∑ v, Real.exp (z v + s * d v))
      ((∑ v, d v ^ 2 * Real.exp (z v + t * d v)) / (∑ v, Real.exp (z v + t * d v)) -
        ((∑ v, d v * Real.exp (z v + t * d v)) / ∑ v, Real.exp (z v + t * d v)) ^ 2) t := by
    intro t
    have hQ := (hDerivN t).div (hDerivZ t) (ne_of_gt (hZpos t))
    refine hQ.congr_deriv ?_
    have hZ := ne_of_gt (hZpos t)
    set A2 := ∑ v, d v ^ 2 * Real.exp (z v + t * d v)
    set B1 := ∑ v, d v * Real.exp (z v + t * d v)
    set Z0 := ∑ v, Real.exp (z v + t * d v)
    field_simp
  have hle : ∀ t, (∑ v, d v ^ 2 * Real.exp (z v + t * d v)) / (∑ v, Real.exp (z v + t * d v)) -
        ((∑ v, d v * Real.exp (z v + t * d v)) / ∑ v, Real.exp (z v + t * d v)) ^ 2 ≤
      (1 / 2) * ∑ v, d v ^ 2 := by
    intro t
    have hw : ∀ v, 0 ≤ Real.exp (z v + t * d v) := fun v => le_of_lt (Real.exp_pos _)
    have hvar := weighted_var_le_half (fun v => Real.exp (z v + t * d v)) d hw
    have hP : ∑ v, Real.exp (z v + t * d v) * d v ^ 2 = ∑ v, d v ^ 2 * Real.exp (z v + t * d v) :=
      Finset.sum_congr rfl (fun v _ => mul_comm _ _)
    have hQ : ∑ v, Real.exp (z v + t * d v) * d v = ∑ v, d v * Real.exp (z v + t * d v) :=
      Finset.sum_congr rfl (fun v _ => mul_comm _ _)
    rw [hP, hQ] at hvar
    have hZ := hZpos t
    rw [div_pow, div_sub_div _ _ (ne_of_gt hZ) (by positivity), div_le_iff₀ (by positivity)]
    nlinarith [hvar, hZ]
  have key := second_deriv_upper_quad _ _ _ _ hA hd1 hle
  simp only [one_mul, zero_mul, add_zero] at key
  have hd10 : (∑ v, d v * Real.exp (z v)) / (∑ v, Real.exp (z v)) = dot (softmax z) d := by
    unfold dot softmax
    simp only [div_eq_mul_inv, Finset.sum_mul]
    exact Finset.sum_congr rfl (fun v _ => by ring)
  rw [← dot_self_eq_sum_sq] at key
  simp only [lse]
  rw [← hd10]
  linarith

/-- Exact single-step identity `KL(softmax z ‖ softmax (z + d)) = LSE(z + d) - LSE z - ⟨softmax z, d⟩`. -/
theorem kl_softmax_eq_lse_gap {n : ℕ} [NeZero n] (z d : Fin n → ℝ) :
    klDiv (softmax z) (softmax (fun i => z i + d i)) =
      lse (fun i => z i + d i) - lse z - dot (softmax z) d := by
  have hZ0 : 0 < ∑ j : Fin n, Real.exp (z j) := sum_exp_pos z
  have hZ1 : 0 < ∑ j : Fin n, Real.exp (z j + d j) := sum_exp_pos (fun j => z j + d j)
  have hterm : ∀ i : Fin n,
      Real.log (softmax z i / softmax (fun j => z j + d j) i) =
        lse (fun j => z j + d j) - lse z - d i := by
    intro i
    unfold softmax lse
    have hratio : (Real.exp (z i) / ∑ j, Real.exp (z j)) /
        (Real.exp (z i + d i) / ∑ j, Real.exp (z j + d j)) =
        Real.exp (-d i) * ((∑ j, Real.exp (z j + d j)) / (∑ j, Real.exp (z j))) := by
      rw [Real.exp_add, Real.exp_neg]
      have he : Real.exp (z i) ≠ 0 := ne_of_gt (Real.exp_pos _)
      have hed : Real.exp (d i) ≠ 0 := ne_of_gt (Real.exp_pos _)
      have hz0 : ∑ j, Real.exp (z j) ≠ 0 := ne_of_gt hZ0
      have hz1 : ∑ j, Real.exp (z j + d j) ≠ 0 := ne_of_gt hZ1
      field_simp
    rw [hratio, Real.log_mul (ne_of_gt (Real.exp_pos _)) (ne_of_gt (div_pos hZ1 hZ0)),
      Real.log_exp, Real.log_div (ne_of_gt hZ1) (ne_of_gt hZ0)]
    ring
  unfold klDiv
  simp_rw [hterm]
  have hexp : ∑ i : Fin n, softmax z i * (lse (fun j => z j + d j) - lse z - d i) =
      (∑ i : Fin n, softmax z i) * (lse (fun j => z j + d j) - lse z) -
        ∑ i : Fin n, softmax z i * d i := by
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [hexp, softmax_sum_one z, one_mul]
  rfl

/-- Constant-free single-step ceiling `KL(softmax z ‖ softmax (z + d)) ≤ (1/4) ‖d‖²` (V5-M08). -/
theorem kl_softmax_le_quarter_sq {n : ℕ} [NeZero n] (z d : Fin n → ℝ) :
    klDiv (softmax z) (softmax (fun i => z i + d i)) ≤ (1 / 4) * dot d d := by
  rw [kl_softmax_eq_lse_gap]
  linarith [lse_upper_quad z d]

/-- Exact-zero skip gating (`d = 0`) gives exactly zero single-step KL. -/
theorem kl_softmax_zero_delta {n : ℕ} [NeZero n] (z : Fin n → ℝ) :
    klDiv (softmax z) (softmax (fun i => z i + 0)) = 0 := by
  rw [kl_softmax_eq_lse_gap]
  simp [dot]

/-- Skip-not-multiply at the distribution level: an untouched step has zero KL. -/
theorem klDiv_self_zero {n : ℕ} (p : Fin n → ℝ) (hp : ∀ i, 0 < p i) : klDiv p p = 0 := by
  unfold klDiv
  apply Finset.sum_eq_zero
  intro i _
  rw [div_self (ne_of_gt (hp i)), Real.log_one, mul_zero]

/-! ## Part III — Exact autoregressive chain rule and the span-sparse envelope -/

/-- History-dependent next-token kernel on vocabulary `Fin n`. -/
abbrev AutoKernel (n : ℕ) := List (Fin n) → Fin n → ℝ

/-- Probability of generating the continuation `x : Fin t → Fin n` after prefix `pref`. -/
def pathProb {n : ℕ} (K : AutoKernel n) : (t : ℕ) → List (Fin n) → (Fin t → Fin n) → ℝ
  | 0, _, _ => 1
  | t + 1, pref, x => K pref (x 0) * pathProb K t (pref ++ [x 0]) (fun j => x j.succ)

/-- Exact `t`-step sequence KL between two autoregressive decoders `P, Q`. -/
def seqKL {n : ℕ} (P Q : AutoKernel n) (t : ℕ) (pref : List (Fin n)) : ℝ :=
  ∑ x : Fin t → Fin n, pathProb P t pref x * Real.log (pathProb P t pref x / pathProb Q t pref x)

/-- Expected per-step KL telescope over `t` decoding steps. -/
def telescopeKL {n : ℕ} (P Q : AutoKernel n) : (t : ℕ) → List (Fin n) → ℝ
  | 0, _ => 0
  | t + 1, pref =>
      klDiv (P pref) (Q pref) + ∑ v : Fin n, P pref v * telescopeKL P Q t (pref ++ [v])

/-- Strictly positive, normalized kernel. -/
def ValidKernel {n : ℕ} (K : AutoKernel n) : Prop :=
  (∀ h v, 0 < K h v) ∧ (∀ h, ∑ v : Fin n, K h v = 1)

theorem pathProb_pos {n : ℕ} (K : AutoKernel n) (hK : ValidKernel K) :
    ∀ (t : ℕ) (pref : List (Fin n)) (x : Fin t → Fin n), 0 < pathProb K t pref x
  | 0, _, _ => by simp [pathProb]
  | t + 1, pref, x => mul_pos (hK.1 pref (x 0)) (pathProb_pos K hK t _ _)

theorem sum_pathProb_eq_one {n : ℕ} (K : AutoKernel n) (hK : ValidKernel K) :
    ∀ (t : ℕ) (pref : List (Fin n)), ∑ x : Fin t → Fin n, pathProb K t pref x = 1
  | 0, _ => by simp [pathProb]
  | t + 1, pref => by
      let e : (Fin n × (Fin t → Fin n)) ≃ (Fin (t + 1) → Fin n) :=
        Fin.consEquiv (fun _ => Fin n)
      rw [← Equiv.sum_comp e]
      rw [Fintype.sum_prod_type]
      have hterm : ∀ v : Fin n, ∑ y : Fin t → Fin n, pathProb K (t + 1) pref (e (v, y)) =
          K pref v := by
        intro v
        have hstep : ∀ y : Fin t → Fin n,
            pathProb K (t + 1) pref (e (v, y)) = K pref v * pathProb K t (pref ++ [v]) y := by
          intro y
          have h0 : e (v, y) 0 = v := by simp [e]
          have hs : (fun j : Fin t => e (v, y) j.succ) = y := by funext j; simp [e]
          rw [pathProb, h0, hs]
        simp_rw [hstep, ← Finset.mul_sum, sum_pathProb_eq_one K hK t (pref ++ [v]), mul_one]
      simp_rw [hterm]
      exact hK.2 pref

/-- **Exact `T`-step autoregressive KL chain rule.** For every horizon `T` and prefix,
`seqKL P Q T pref = telescopeKL P Q T pref`. -/
theorem seqKL_chain_rule {n : ℕ} (P Q : AutoKernel n)
    (hP : ValidKernel P) (hQ : ValidKernel Q) :
    ∀ (t : ℕ) (pref : List (Fin n)), seqKL P Q t pref = telescopeKL P Q t pref
  | 0, pref => by simp [seqKL, telescopeKL, pathProb]
  | t + 1, pref => by
      let e : (Fin n × (Fin t → Fin n)) ≃ (Fin (t + 1) → Fin n) :=
        Fin.consEquiv (fun _ => Fin n)
      unfold seqKL
      rw [← Equiv.sum_comp e, Fintype.sum_prod_type]
      have hrow : ∀ v : Fin n,
          ∑ y : Fin t → Fin n,
            pathProb P (t + 1) pref (e (v, y)) *
              Real.log (pathProb P (t + 1) pref (e (v, y)) / pathProb Q (t + 1) pref (e (v, y))) =
          P pref v * Real.log (P pref v / Q pref v) + P pref v * seqKL P Q t (pref ++ [v]) := by
        intro v
        have hterm : ∀ y : Fin t → Fin n,
            pathProb P (t + 1) pref (e (v, y)) *
              Real.log (pathProb P (t + 1) pref (e (v, y)) / pathProb Q (t + 1) pref (e (v, y))) =
            (P pref v * Real.log (P pref v / Q pref v)) * pathProb P t (pref ++ [v]) y +
            P pref v * (pathProb P t (pref ++ [v]) y *
              Real.log (pathProb P t (pref ++ [v]) y / pathProb Q t (pref ++ [v]) y)) := by
          intro y
          have h0 : e (v, y) 0 = v := by simp [e]
          have hs : (fun j : Fin t => e (v, y) j.succ) = y := by funext j; simp [e]
          have hp0 : pathProb P (t + 1) pref (e (v, y)) =
              P pref v * pathProb P t (pref ++ [v]) y := by
            rw [pathProb, h0, hs]
          have hq0 : pathProb Q (t + 1) pref (e (v, y)) =
              Q pref v * pathProb Q t (pref ++ [v]) y := by
            rw [pathProb, h0, hs]
          rw [hp0, hq0]
          have hdiv : (P pref v * pathProb P t (pref ++ [v]) y) /
              (Q pref v * pathProb Q t (pref ++ [v]) y) =
              (P pref v / Q pref v) *
                (pathProb P t (pref ++ [v]) y / pathProb Q t (pref ++ [v]) y) := by ring
          rw [hdiv, Real.log_mul
            (ne_of_gt (div_pos (hP.1 pref v) (hQ.1 pref v)))
            (ne_of_gt (div_pos (pathProb_pos P hP t _ y) (pathProb_pos Q hQ t _ y)))]
          ring
        simp_rw [hterm, Finset.sum_add_distrib, ← Finset.mul_sum,
          sum_pathProb_eq_one P hP t (pref ++ [v]), mul_one]
        rfl
      simp_rw [hrow, Finset.sum_add_distrib, seqKL_chain_rule P Q hP hQ t]
      rfl

/-- **Sequence-level Hot == Cold.** When a skill is excised (every step skipped, `Q = P`), the
whole `T`-token trace law is the cold one: `seqKL P P T pref = 0` for every horizon. -/
theorem excised_skill_hot_eq_cold {n : ℕ} (P : AutoKernel n) (hP : ValidKernel P)
    (t : ℕ) (pref : List (Fin n)) : seqKL P P t pref = 0 := by
  unfold seqKL
  apply Finset.sum_eq_zero
  intro x _
  rw [div_self (ne_of_gt (pathProb_pos P hP t pref x)), Real.log_one, mul_zero]

/-- Expected number of active (gated-on) steps along a `t`-step trajectory of `P`. -/
def expectedActive {n : ℕ} (P : AutoKernel n) (active : List (Fin n) → Bool) :
    (t : ℕ) → List (Fin n) → ℝ
  | 0, _ => 0
  | t + 1, pref =>
      (if active pref then 1 else 0) +
        ∑ v : Fin n, P pref v * expectedActive P active t (pref ++ [v])

/-- Generic gated telescope (upper bound): zero KL when gated off, at most `ε` when on. -/
theorem telescope_gated_le {n : ℕ} (P Q : AutoKernel n) (hP : ValidKernel P)
    (active : List (Fin n) → Bool) (ε : ℝ)
    (hoff : ∀ h, active h = false → klDiv (P h) (Q h) = 0)
    (hon : ∀ h, active h = true → klDiv (P h) (Q h) ≤ ε) :
    ∀ (t : ℕ) (pref : List (Fin n)),
      telescopeKL P Q t pref ≤ ε * expectedActive P active t pref := by
  intro t
  induction t with
  | zero => intro pref; simp [telescopeKL, expectedActive]
  | succ t ih =>
      intro pref
      unfold telescopeKL expectedActive
      have hstep : klDiv (P pref) (Q pref) ≤ ε * (if active pref then 1 else 0) := by
        cases hact : active pref with
        | false => simp [hoff pref hact]
        | true => simpa using hon pref hact
      have htail : ∑ v : Fin n, P pref v * telescopeKL P Q t (pref ++ [v]) ≤
          ∑ v : Fin n, P pref v * (ε * expectedActive P active t (pref ++ [v])) :=
        Finset.sum_le_sum (fun v _ =>
          mul_le_mul_of_nonneg_left (ih (pref ++ [v])) (le_of_lt (hP.1 pref v)))
      have hfac : ∑ v : Fin n, P pref v * (ε * expectedActive P active t (pref ++ [v])) =
          ε * ∑ v : Fin n, P pref v * expectedActive P active t (pref ++ [v]) := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl (fun v _ => by ring)
      rw [mul_add]
      linarith

/-- Generic gated telescope (exact): zero KL when gated off, exactly `ε` when on. -/
theorem telescope_gated_eq {n : ℕ} (P Q : AutoKernel n)
    (active : List (Fin n) → Bool) (ε : ℝ)
    (hoff : ∀ h, active h = false → klDiv (P h) (Q h) = 0)
    (hon : ∀ h, active h = true → klDiv (P h) (Q h) = ε) :
    ∀ (t : ℕ) (pref : List (Fin n)),
      telescopeKL P Q t pref = ε * expectedActive P active t pref := by
  intro t
  induction t with
  | zero => intro pref; simp [telescopeKL, expectedActive]
  | succ t ih =>
      intro pref
      unfold telescopeKL expectedActive
      have hstep : klDiv (P pref) (Q pref) = ε * (if active pref then 1 else 0) := by
        cases hact : active pref with
        | false => simp [hoff pref hact]
        | true => simp [hon pref hact]
      rw [hstep, mul_add, Finset.mul_sum]
      congr 1
      exact Finset.sum_congr rfl (fun v _ => by rw [ih]; ring)

/-- **Sequence-level gated bound.** `seqKL P Q T pref ≤ ε * E_P[#active steps]` for every `T`. -/
theorem seqKL_gated_bound {n : ℕ} (P Q : AutoKernel n) (hP : ValidKernel P) (hQ : ValidKernel Q)
    (active : List (Fin n) → Bool) (ε : ℝ)
    (hoff : ∀ h, active h = false → klDiv (P h) (Q h) = 0)
    (hon : ∀ h, active h = true → klDiv (P h) (Q h) ≤ ε) :
    ∀ (t : ℕ) (pref : List (Fin n)), seqKL P Q t pref ≤ ε * expectedActive P active t pref := by
  intro t pref
  rw [seqKL_chain_rule P Q hP hQ t pref]
  exact telescope_gated_le P Q hP active ε hoff hon t pref

/-- **Sequence-level gated identity.** Exactly `ε` per active step gives `seqKL = ε * E[#active]`. -/
theorem seqKL_gated_eq {n : ℕ} (P Q : AutoKernel n) (hP : ValidKernel P) (hQ : ValidKernel Q)
    (active : List (Fin n) → Bool) (ε : ℝ)
    (hoff : ∀ h, active h = false → klDiv (P h) (Q h) = 0)
    (hon : ∀ h, active h = true → klDiv (P h) (Q h) = ε) :
    ∀ (t : ℕ) (pref : List (Fin n)), seqKL P Q t pref = ε * expectedActive P active t pref := by
  intro t pref
  rw [seqKL_chain_rule P Q hP hQ t pref]
  exact telescope_gated_eq P Q active ε hoff hon t pref

/-- Number of decoding steps `k < t` whose absolute position `L + k` lies in the span `S`. -/
def posCount (S : Finset ℕ) (L t : ℕ) : ℕ := ((range t).filter (fun k => L + k ∈ S)).card

theorem posCount_succ (S : Finset ℕ) (L t : ℕ) :
    posCount S L (t + 1) = posCount S (L + 1) t + (if L ∈ S then 1 else 0) := by
  have h : ∀ k : ℕ, L + (k + 1) = L + 1 + k := fun k => by omega
  unfold posCount
  rw [Finset.card_filter, Finset.card_filter, Finset.sum_range_succ']
  simp only [Nat.add_zero]
  congr 1
  exact Finset.sum_congr rfl (fun k _ => by rw [h k])

/-- Shift embedding `k ↦ L + k`. -/
def shiftEmb (L : ℕ) : ℕ ↪ ℕ := ⟨fun k => L + k, fun a b hab => by simpa using hab⟩

/-- The span count never exceeds `|S|`, whatever the horizon `t` or the start position `L`. -/
theorem posCount_le_card (S : Finset ℕ) (L t : ℕ) : posCount S L t ≤ S.card := by
  unfold posCount
  have hsub : ((range t).filter (fun k => L + k ∈ S)).map (shiftEmb L) ⊆ S := by
    intro x hx
    rw [Finset.mem_map] at hx
    obtain ⟨k, hk, rfl⟩ := hx
    exact (Finset.mem_filter.mp hk).2
  calc ((range t).filter (fun k => L + k ∈ S)).card
      = (((range t).filter (fun k => L + k ∈ S)).map (shiftEmb L)).card :=
        (Finset.card_map _).symm
    _ ≤ S.card := Finset.card_le_card hsub

/-- Once the horizon covers the whole span, the count is exactly `|S|`. -/
theorem posCount_eq_card (S : Finset ℕ) (T : ℕ) (hS : ∀ k ∈ S, k < T) :
    posCount S 0 T = S.card := by
  unfold posCount
  congr 1
  ext k
  simp only [Finset.mem_filter, Finset.mem_range, Nat.zero_add]
  exact ⟨fun h => h.2, fun h => ⟨hS k h, h⟩⟩

/-- For a position-span gate the expected active count is deterministic: it is `posCount`. -/
theorem expectedActive_posGate {n : ℕ} (P : AutoKernel n) (hP : ValidKernel P) (S : Finset ℕ) :
    ∀ (t : ℕ) (pref : List (Fin n)),
      expectedActive P (fun h => decide (h.length ∈ S)) t pref = (posCount S pref.length t : ℝ) := by
  intro t
  induction t with
  | zero => intro pref; simp [expectedActive, posCount]
  | succ t ih =>
      intro pref
      unfold expectedActive
      simp_rw [ih]
      simp only [List.length_append, List.length_singleton]
      rw [← Finset.sum_mul, hP.2 pref, one_mul, posCount_succ]
      by_cases hm : pref.length ∈ S
      · simp [hm]
        ring
      · simp [hm]

/-- **MAIN FIX (`F4-B01` ⊕ `F4-B03`): horizon-independent span-sparse envelope.**
If the edited decoder `Q` equals the cold decoder `P` bit for bit at every position outside the
span `S` (exact-zero skip gating, V6-M11) and costs at most `ε` KL at each span position, then for
EVERY reasoning horizon `T` (8K, 16K, 64K, …) and every prefix the whole-trace KL obeys
`seqKL P Q T pref ≤ |S| * ε`. The right-hand side does not mention `T`. -/
theorem span_sparse_cot_kl_bound {n : ℕ} (P Q : AutoKernel n)
    (hP : ValidKernel P) (hQ : ValidKernel Q) (S : Finset ℕ) (ε : ℝ) (hε : 0 ≤ ε)
    (hskip : ∀ h : List (Fin n), h.length ∉ S → Q h = P h)
    (hstep : ∀ h : List (Fin n), h.length ∈ S → klDiv (P h) (Q h) ≤ ε) :
    ∀ (T : ℕ) (pref : List (Fin n)), seqKL P Q T pref ≤ (S.card : ℝ) * ε := by
  intro T pref
  have hb := seqKL_gated_bound P Q hP hQ (fun h => decide (h.length ∈ S)) ε
    (fun h hoff => by
      have hm : h.length ∉ S := by simpa using hoff
      rw [hskip h hm]
      exact klDiv_self_zero (P h) (hP.1 h))
    (fun h hon => hstep h (by simpa using hon)) T pref
  rw [expectedActive_posGate P hP S T pref] at hb
  have hc : (posCount S pref.length T : ℝ) ≤ (S.card : ℝ) := by
    exact_mod_cast posCount_le_card S pref.length T
  calc seqKL P Q T pref ≤ ε * (posCount S pref.length T : ℝ) := hb
    _ ≤ ε * (S.card : ℝ) := mul_le_mul_of_nonneg_left hc hε
    _ = (S.card : ℝ) * ε := mul_comm _ _

/-- **Softmax form (Track-B `F4-B03` Fix 3).** Logit-delta skip gating with `‖d h‖² ≤ Δ²` on active
steps gives `seqKL ≤ (1/4) Δ² · E[#active]` for every horizon. -/
theorem span_sparse_softmax_kl_bound {n : ℕ} [NeZero n]
    (z d : List (Fin n) → Fin n → ℝ) (active : List (Fin n) → Bool) (deltaSq : ℝ)
    (hskip : ∀ h, active h = false → ∀ i, d h i = 0)
    (hcap : ∀ h, active h = true → dot (d h) (d h) ≤ deltaSq) :
    let P : AutoKernel n := fun h => softmax (z h)
    let Q : AutoKernel n := fun h => softmax (fun i => z h i + d h i)
    ∀ (t : ℕ) (pref : List (Fin n)),
      seqKL P Q t pref ≤ (1 / 4) * deltaSq * expectedActive P active t pref := by
  intro P Q
  have hP : ValidKernel P := ⟨fun h v => softmax_pos (z h) v, fun h => softmax_sum_one (z h)⟩
  have hQ : ValidKernel Q :=
    ⟨fun h v => softmax_pos (fun i => z h i + d h i) v,
     fun h => softmax_sum_one (fun i => z h i + d h i)⟩
  have hoff : ∀ h, active h = false → klDiv (P h) (Q h) = 0 := by
    intro h hact
    have hz : (fun i => z h i + d h i) = (fun i => z h i + 0) := by
      funext i; rw [hskip h hact i]
    change klDiv (softmax (z h)) (softmax (fun i => z h i + d h i)) = 0
    rw [hz, kl_softmax_zero_delta]
  have hon : ∀ h, active h = true → klDiv (P h) (Q h) ≤ (1 / 4) * deltaSq := by
    intro h hact
    have h1 := kl_softmax_le_quarter_sq (z h) (d h)
    have h2 := hcap h hact
    change klDiv (softmax (z h)) (softmax (fun i => z h i + d h i)) ≤ (1 / 4) * deltaSq
    linarith
  exact seqKL_gated_bound P Q hP hQ active ((1 / 4) * deltaSq) hoff hon

/-! ## Part IV — Binary countermodel, exact sharpness and 64K-token witnesses -/

/-- Cold binary decoder: uniform next-token law at every history. -/
def baseBinKernel : AutoKernel 2 := fun _ => softmax (fun _ => 0)

/-- Always-on dense soft gate: logit shift `(1, -1)` at every step. -/
def denseBinKernel : AutoKernel 2 := fun _ => softmax (![1, -1] : Fin 2 → ℝ)

/-- Span-sparse gate: the same shift, but only at absolute positions in `S`; exact skip elsewhere. -/
def spanBinKernel (S : Finset ℕ) : AutoKernel 2 :=
  fun h => if h.length ∈ S then softmax (![1, -1] : Fin 2 → ℝ) else softmax (fun _ => 0)

/-- Per-step KL of the `(1, -1)` tilt: `κ = log ((e + e⁻¹) / 2) ≈ 0.4338`. -/
def kappa : ℝ := Real.log ((Real.exp 1 + Real.exp (-1)) / 2)

theorem baseBin_valid : ValidKernel baseBinKernel :=
  ⟨fun _ v => softmax_pos _ v, fun _ => softmax_sum_one _⟩

theorem denseBin_valid : ValidKernel denseBinKernel :=
  ⟨fun _ v => softmax_pos _ v, fun _ => softmax_sum_one _⟩

theorem spanBin_valid (S : Finset ℕ) : ValidKernel (spanBinKernel S) := by
  refine ⟨fun h v => ?_, fun h => ?_⟩
  · unfold spanBinKernel
    split_ifs
    · exact softmax_pos _ v
    · exact softmax_pos _ v
  · unfold spanBinKernel
    split_ifs
    · exact softmax_sum_one _
    · exact softmax_sum_one _

theorem kl_uniform_vs_tilt :
    klDiv (softmax (fun _ : Fin 2 => (0 : ℝ))) (softmax (![1, -1] : Fin 2 → ℝ)) = kappa := by
  unfold kappa
  have hsm : softmax (fun _ : Fin 2 => (0 : ℝ)) = fun _ => 1 / 2 := by
    funext i; simp [softmax]
  have heq : (fun i : Fin 2 => (0 : ℝ) + (![1, -1] : Fin 2 → ℝ) i) = ![1, -1] := by
    funext i; simp
  rw [← heq, kl_softmax_eq_lse_gap, heq]
  have hd : dot (softmax (fun _ : Fin 2 => (0 : ℝ))) ![1, -1] = 0 := by
    rw [hsm]; simp [dot, Fin.sum_univ_two]
  have hl0 : lse (fun _ : Fin 2 => (0 : ℝ)) = Real.log 2 := by simp [lse]
  have hl1 : lse (![1, -1] : Fin 2 → ℝ) = Real.log (Real.exp 1 + Real.exp (-1)) := by
    simp [lse, Fin.sum_univ_two]
  rw [hd, hl0, hl1, sub_zero, Real.log_div
    (ne_of_gt (add_pos (Real.exp_pos 1) (Real.exp_pos (-1)))) (by norm_num)]

theorem kappa_gt_two_fifths : (2 / 5 : ℝ) < kappa := by
  unfold kappa
  have he := Real.exp_one_gt_d9
  have hinv : Real.exp (-1) * Real.exp 1 = 1 := by rw [← Real.exp_add]; norm_num
  have hinvpos : 0 < Real.exp (-1) := Real.exp_pos _
  have hsum3 : 3 < Real.exp 1 + Real.exp (-1) := by nlinarith
  have h25 : Real.exp (2 / 5) < 3 / 2 := by
    by_contra hcon0
    have hcon : 3 / 2 ≤ Real.exp (2 / 5) := not_lt.mp hcon0
    have hpow : (3 / 2 : ℝ) ^ 5 ≤ Real.exp (2 / 5) ^ 5 := by gcongr
    rw [← Real.exp_nat_mul] at hpow
    have h2 : Real.exp ((5 : ℕ) * (2 / 5 : ℝ)) = Real.exp 1 * Real.exp 1 := by
      rw [← Real.exp_add]; norm_num
    rw [h2] at hpow
    have he' := Real.exp_one_lt_d9
    nlinarith
  have hlt : Real.exp (2 / 5) < (Real.exp 1 + Real.exp (-1)) / 2 := by linarith
  have hlog := Real.log_lt_log (Real.exp_pos _) hlt
  rwa [Real.log_exp] at hlog

/-- **OBSTRUCTION (`F4-B03`): dense soft gate, exact linear blowup.** The always-on gate costs
exactly `T * κ` nats over a `T`-token trace, and `T * κ ≥ (2/5) T`. -/
theorem dense_softgate_linear_blowup :
    ∀ (t : ℕ) (pref : List (Fin 2)),
      seqKL baseBinKernel denseBinKernel t pref = (t : ℝ) * kappa ∧
      (t : ℝ) * (2 / 5) ≤ seqKL baseBinKernel denseBinKernel t pref := by
  have hP := baseBin_valid
  have hQ := denseBin_valid
  have hstep : ∀ h, klDiv (baseBinKernel h) (denseBinKernel h) = kappa :=
    fun _ => kl_uniform_vs_tilt
  have htele : ∀ (t : ℕ) (pref : List (Fin 2)),
      telescopeKL baseBinKernel denseBinKernel t pref = (t : ℝ) * kappa := by
    intro t
    induction t with
    | zero => intro pref; simp [telescopeKL]
    | succ t ih =>
        intro pref
        unfold telescopeKL
        simp_rw [ih, ← Finset.sum_mul, hP.2 pref, one_mul, hstep pref]
        push_cast
        ring
  intro t pref
  rw [seqKL_chain_rule baseBinKernel denseBinKernel hP hQ t pref, htele t pref]
  refine ⟨rfl, ?_⟩
  exact mul_le_mul_of_nonneg_left (le_of_lt kappa_gt_two_fifths) (Nat.cast_nonneg t)

/-- **OBSTRUCTION: no horizon-free budget survives a dense gate.** -/
theorem dense_softgate_unbounded (B : ℝ) :
    ∃ T : ℕ, B < seqKL baseBinKernel denseBinKernel T [] := by
  obtain ⟨T, hT⟩ := exists_nat_gt ((5 / 2) * B)
  refine ⟨T, ?_⟩
  have h := (dense_softgate_linear_blowup T []).2
  linarith

/-- **Exact sharpness.** The span-sparse binary decoder costs exactly `κ` per span position
reached: `seqKL = κ * posCount S |pref| t`. -/
theorem span_sparse_sharp_binary (S : Finset ℕ) :
    ∀ (t : ℕ) (pref : List (Fin 2)),
      seqKL baseBinKernel (spanBinKernel S) t pref = kappa * (posCount S pref.length t : ℝ) := by
  intro t pref
  have hoff : ∀ h : List (Fin 2), (fun h : List (Fin 2) => decide (h.length ∈ S)) h = false →
      klDiv (baseBinKernel h) (spanBinKernel S h) = 0 := by
    intro h hact
    have hm : h.length ∉ S := by simpa using hact
    have hq : spanBinKernel S h = baseBinKernel h := by
      simp [spanBinKernel, baseBinKernel, hm]
    rw [hq]
    exact klDiv_self_zero _ (fun v => softmax_pos _ v)
  have hon : ∀ h : List (Fin 2), (fun h : List (Fin 2) => decide (h.length ∈ S)) h = true →
      klDiv (baseBinKernel h) (spanBinKernel S h) = kappa := by
    intro h hact
    have hm : h.length ∈ S := by simpa using hact
    have hq : spanBinKernel S h = softmax (![1, -1] : Fin 2 → ℝ) := by
      simp [spanBinKernel, hm]
    rw [hq]
    exact kl_uniform_vs_tilt
  rw [seqKL_gated_eq baseBinKernel (spanBinKernel S) baseBin_valid (spanBin_valid S)
      (fun h => decide (h.length ∈ S)) kappa hoff hon t pref,
    expectedActive_posGate baseBinKernel baseBin_valid S t pref]

/-- **`Upper == Lower`.** Once the horizon covers the span, the generic envelope
`span_sparse_cot_kl_bound` (with `ε = κ`) is attained with equality: `seqKL = |S| * κ`. -/
theorem span_sparse_upper_eq_lower (S : Finset ℕ) (T : ℕ) (hS : ∀ k ∈ S, k < T) :
    seqKL baseBinKernel (spanBinKernel S) T [] = (S.card : ℝ) * kappa := by
  rw [span_sparse_sharp_binary, List.length_nil, posCount_eq_card S T hS, mul_comm]

/-- The binary span decoder meets the hypotheses of the main fix with `ε = κ`. -/
theorem span_sparse_binary_envelope (S : Finset ℕ) :
    ∀ (T : ℕ) (pref : List (Fin 2)),
      seqKL baseBinKernel (spanBinKernel S) T pref ≤ (S.card : ℝ) * kappa :=
  span_sparse_cot_kl_bound baseBinKernel (spanBinKernel S) baseBin_valid (spanBin_valid S) S kappa
    (le_of_lt (lt_trans (by norm_num) kappa_gt_two_fifths))
    (fun h hm => by simp [spanBinKernel, baseBinKernel, hm])
    (fun h hm => by
      have hq : spanBinKernel S h = softmax (![1, -1] : Fin 2 → ℝ) := by
        simp [spanBinKernel, hm]
      rw [hq]
      exact le_of_eq kl_uniform_vs_tilt)

/-- The 4-token span of witness 1. -/
def span64k : Finset ℕ := {0, 100, 8191, 65535}

/-- **Witness 1 (64K tokens).** Four active span tokens in a 65,536-token trace: exactly `4 κ`;
the dense gate on the same trace costs `16384` times as much and more than `26214` nats. -/
theorem witness_span_sparse_64k :
    seqKL baseBinKernel (spanBinKernel span64k) 65536 [] = 4 * kappa ∧
    seqKL baseBinKernel denseBinKernel 65536 [] =
      16384 * seqKL baseBinKernel (spanBinKernel span64k) 65536 [] ∧
    (26214 : ℝ) < seqKL baseBinKernel denseBinKernel 65536 [] := by
  have hS : ∀ k ∈ span64k, k < 65536 := by
    intro k hk
    simp only [span64k, Finset.mem_insert, Finset.mem_singleton] at hk
    omega
  have hcard : span64k.card = 4 := by decide
  have hspan : seqKL baseBinKernel (spanBinKernel span64k) 65536 [] = 4 * kappa := by
    rw [span_sparse_upper_eq_lower span64k 65536 hS, hcard]
    norm_num
  have hd := dense_softgate_linear_blowup 65536 []
  refine ⟨hspan, ?_, ?_⟩
  · rw [hd.1, hspan]
    push_cast
    ring
  · have h2 := hd.2
    have hc : ((65536 : ℕ) : ℝ) * (2 / 5) = 131072 / 5 := by norm_num
    rw [hc] at h2
    generalize seqKL baseBinKernel denseBinKernel 65536 [] = X at h2 ⊢
    exact lt_of_lt_of_le (by norm_num) h2

/-- The 2-token span of witness 2. -/
def spanTwo : Finset ℕ := {3, 7}

/-- **Witness 2 (horizon independence).** The same two-token span costs exactly `2 κ` whether the
trace is 16 tokens or 8,192 tokens long. -/
theorem witness_span_sparse_horizon_independent :
    seqKL baseBinKernel (spanBinKernel spanTwo) 16 [] = 2 * kappa ∧
    seqKL baseBinKernel (spanBinKernel spanTwo) 8192 [] = 2 * kappa := by
  have hcard : spanTwo.card = 2 := by decide
  have h16 : ∀ k ∈ spanTwo, k < 16 := by
    intro k hk
    simp only [spanTwo, Finset.mem_insert, Finset.mem_singleton] at hk
    omega
  have h8k : ∀ k ∈ spanTwo, k < 8192 := by
    intro k hk
    simp only [spanTwo, Finset.mem_insert, Finset.mem_singleton] at hk
    omega
  constructor
  · rw [span_sparse_upper_eq_lower spanTwo 16 h16, hcard]
    norm_num
  · rw [span_sparse_upper_eq_lower spanTwo 8192 h8k, hcard]
    norm_num

/-- **Witness 3 (excised skill, Hot == Cold).** An empty span gives exactly zero trace KL at
every horizon. -/
theorem witness_excised_span_cold (T : ℕ) :
    seqKL baseBinKernel (spanBinKernel ∅) T [] = 0 := by
  rw [span_sparse_upper_eq_lower ∅ T (by simp)]
  simp

/-- **Witness 4 (softmax form, Track-B).** A logit delta `(1/2, -1/2)` active only at step 1 of a
4-step trace: `E[#active] = 1` and `seqKL ≤ 1/8`. -/
theorem witness_span_sparse_step1_only :
    let z : List (Fin 2) → Fin 2 → ℝ := fun _ => fun _ => 0
    let active : List (Fin 2) → Bool := fun h => h.length == 1
    let d : List (Fin 2) → Fin 2 → ℝ := fun h => if active h then ![1 / 2, -1 / 2] else ![0, 0]
    let P : AutoKernel 2 := fun h => softmax (z h)
    let Q : AutoKernel 2 := fun h => softmax (fun i => z h i + d h i)
    expectedActive P active 4 [] = 1 ∧ seqKL P Q 4 [] ≤ 1 / 8 := by
  intro z active d P Q
  have hPsum : ∀ h, ∑ v : Fin 2, P h v = 1 := fun h => softmax_sum_one (z h)
  have hexp1 : expectedActive P active 4 [] = 1 := by
    have h4 : ∀ pref : List (Fin 2), pref.length = 3 → expectedActive P active 1 pref = 0 := by
      intro pref hlen; simp [expectedActive, active, hlen]
    have h3 : ∀ pref : List (Fin 2), pref.length = 2 → expectedActive P active 2 pref = 0 := by
      intro pref hlen
      unfold expectedActive
      have hlen1 : ∀ v : Fin 2, (pref ++ [v]).length = 3 := fun v => by simp [hlen]
      simp_rw [fun v => h4 (pref ++ [v]) (hlen1 v)]
      simp [active, hlen]
    have h2 : ∀ pref : List (Fin 2), pref.length = 1 → expectedActive P active 3 pref = 1 := by
      intro pref hlen
      unfold expectedActive
      have hlen2 : ∀ v : Fin 2, (pref ++ [v]).length = 2 := fun v => by simp [hlen]
      simp_rw [fun v => h3 (pref ++ [v]) (hlen2 v)]
      simp [active, hlen]
    unfold expectedActive
    have hlen1 : ∀ v : Fin 2, ([] ++ [v]).length = 1 := fun _ => rfl
    simp_rw [fun v => h2 ([] ++ [v]) (hlen1 v), mul_one, hPsum []]
    simp [active]
  have hbound := span_sparse_softmax_kl_bound z d active (1 / 2)
    (fun h hf i => by fin_cases i <;> simp [d, hf])
    (fun h ht => by simp [d, ht, dot, Fin.sum_univ_two]; norm_num) 4 []
  refine ⟨hexp1, ?_⟩
  rw [hexp1] at hbound
  linarith

/-! ## Part V — 80-128 layer depth amplification wall vs tail-layer isolation (Track-B `F4-B05`) -/

/-- V5-M12 layer amplification recurrence: `geom ρ L = ∑_{k<L} ρ^k`. -/
def geom (ρ : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => ρ * geom ρ n + 1

theorem geom_closed_form (η : ℝ) (hη : η ≠ 0) :
    ∀ L : ℕ, η * geom (1 + η) L = (1 + η) ^ L - 1
  | 0 => by simp [geom]
  | L + 1 => by
      have ih := geom_closed_form η hη L
      unfold geom
      rw [pow_succ]
      calc η * ((1 + η) * geom (1 + η) L + 1)
          = (1 + η) * (η * geom (1 + η) L) + η := by ring
        _ = (1 + η) * ((1 + η) ^ L - 1) + η := by rw [ih]
        _ = (1 + η) ^ L * (1 + η) - 1 := by ring

/-- **OBSTRUCTION (exponential depth amplification).** With per-layer gain `ρ = 1 + η`, `η > 0`,
`geom (1 + η) L = ((1 + η)^L - 1) / η`. -/
theorem geom_exp_lower_bound (η : ℝ) (hη : 0 < η) (L : ℕ) :
    geom (1 + η) L = ((1 + η) ^ L - 1) / η := by
  have h := geom_closed_form η (ne_of_gt hη) L
  rw [eq_div_iff (ne_of_gt hη)]
  linarith

theorem geom_eq_sum (ρ : ℝ) : ∀ L : ℕ, geom ρ L = ∑ k ∈ range L, ρ ^ k
  | 0 => by simp [geom]
  | L + 1 => by
      simp only [geom]
      rw [geom_eq_sum ρ L, Finset.mul_sum, Finset.sum_range_succ', pow_zero]
      congr 1
      exact Finset.sum_congr rfl (fun k _ => by ring)

theorem geom_nonneg (ρ : ℝ) (hρ : 0 ≤ ρ) : ∀ L : ℕ, 0 ≤ geom ρ L
  | 0 => by simp [geom]
  | L + 1 => by
      simp only [geom]
      have h := mul_nonneg hρ (geom_nonneg ρ hρ L)
      linarith

theorem geom_mono (ρ : ℝ) (hρ : 0 ≤ ρ) {a b : ℕ} (hab : a ≤ b) : geom ρ a ≤ geom ρ b := by
  rw [geom_eq_sum, geom_eq_sum]
  exact Finset.sum_le_sum_of_subset_of_nonneg
    (fun x hx => Finset.mem_range.mpr (lt_of_lt_of_le (Finset.mem_range.mp hx) hab))
    (fun k _ _ => pow_nonneg hρ k)

/-- **OBSTRUCTION (linear floor).** For any gain `ρ ≥ 1` (including the non-expansive `ρ = 1`),
dense amplification is at least the depth `L`. -/
theorem geom_ge_nat (ρ : ℝ) (hρ : 1 ≤ ρ) : ∀ L : ℕ, (L : ℝ) ≤ geom ρ L
  | 0 => by simp [geom]
  | L + 1 => by
      simp only [geom]
      have ih := geom_ge_nat ρ hρ L
      have hg := geom_nonneg ρ (by linarith) L
      push_cast
      nlinarith [mul_nonneg (sub_nonneg.mpr hρ) hg]

/-- Depth amplification of a hook pattern. Index `k` counts the frozen layers ABOVE a plastic
hook (a hook at layer `ℓ` of an `L`-layer stack has `k = L - 1 - ℓ`); the frozen suffix amplifies
that hook's perturbation by `ρ ^ k` (V5-M12 suffix sandwich). -/
def ampTop (ρ : ℝ) (L : ℕ) (hook : ℕ → Bool) : ℝ :=
  ∑ k ∈ range L, if hook k = true then ρ ^ k else 0

/-- Tail-layer isolation: plastic hooks only in the last `Lt` layers. -/
def tailHook (Lt : ℕ) : ℕ → Bool := fun k => decide (k < Lt)

/-- A single plastic hook at the bottom layer of an `L`-layer stack. -/
def bottomHook (L : ℕ) : ℕ → Bool := fun k => decide (k + 1 = L)

theorem ampTop_dense (ρ : ℝ) (L : ℕ) : ampTop ρ L (fun _ => true) = geom ρ L := by
  simp [ampTop, geom_eq_sum]

theorem ampTop_tail (ρ : ℝ) (Lt L : ℕ) : ampTop ρ L (tailHook Lt) = geom ρ (min L Lt) := by
  rw [geom_eq_sum]
  unfold ampTop tailHook
  rw [← Finset.sum_filter]
  apply Finset.sum_congr _ (fun _ _ => rfl)
  ext k
  simp

/-- **OBSTRUCTION (depth wall).** For `ρ ≥ 1` no depth-free constant bounds dense plastic hooks. -/
theorem depth_amplification_wall (ρ : ℝ) (hρ : 1 ≤ ρ) (B : ℝ) :
    ∃ L : ℕ, B < ampTop ρ L (fun _ => true) := by
  obtain ⟨L, hL⟩ := exists_nat_gt B
  refine ⟨L, ?_⟩
  rw [ampTop_dense]
  linarith [geom_ge_nat ρ hρ L]

/-- A single hook `k` layers below the top already costs `ρ ^ k`. -/
theorem deep_hook_lower_bound (ρ : ℝ) (hρ : 0 ≤ ρ) (hook : ℕ → Bool) (k L : ℕ) (hk : k < L)
    (hhk : hook k = true) : ρ ^ k ≤ ampTop ρ L hook := by
  have hnn : ∀ j ∈ range L, 0 ≤ (if hook j = true then ρ ^ j else 0) := by
    intro j _
    split_ifs
    · exact pow_nonneg hρ j
    · exact le_refl 0
  have h : (if hook k = true then ρ ^ k else 0) ≤ ampTop ρ L hook :=
    Finset.single_le_sum hnn (Finset.mem_range.mpr hk)
  simpa [hhk] using h

/-- **OBSTRUCTION (location, not count).** ONE plastic layer placed at the bottom of the stack is
already unbounded in depth when `ρ > 1`. -/
theorem bottom_hook_depth_wall (ρ : ℝ) (hρ : 1 < ρ) (B : ℝ) :
    ∃ L : ℕ, B < ampTop ρ L (bottomHook L) := by
  obtain ⟨k, hk⟩ := pow_unbounded_of_one_lt B hρ
  refine ⟨k + 1, lt_of_lt_of_le hk ?_⟩
  exact deep_hook_lower_bound ρ (by linarith) (bottomHook (k + 1)) k (k + 1) (Nat.lt_succ_self k)
    (by simp [bottomHook])

/-- **FIX (tail-layer isolation, exact).** For every model depth `L ≥ Lt` and every gain `ρ`,
hooks confined to the last `Lt` layers amplify by exactly `geom ρ Lt`: independent of `L`. This is
`Upper == Lower`: the bound is an equality. -/
theorem tail_layer_isolation_bounded (ρ : ℝ) (Lt L : ℕ) (hL : Lt ≤ L) :
    ampTop ρ L (tailHook Lt) = geom ρ Lt := by
  rw [ampTop_tail, min_eq_right hL]

/-- **FIX (tail-layer isolation, any sub-pattern).** For `ρ ≥ 0`, ANY hook pattern living inside
the last `Lt` layers is bounded by `geom ρ Lt` at EVERY depth `L`. -/
theorem tail_layer_isolation_le (ρ : ℝ) (hρ : 0 ≤ ρ) (hook : ℕ → Bool) (Lt : ℕ)
    (hH : ∀ k, hook k = true → k < Lt) : ∀ L : ℕ, ampTop ρ L hook ≤ geom ρ Lt := by
  intro L
  calc ampTop ρ L hook ≤ ampTop ρ L (tailHook Lt) := by
        unfold ampTop
        apply Finset.sum_le_sum
        intro k _
        by_cases hk : hook k = true
        · have ht : tailHook Lt k = true := by simp [tailHook, hH k hk]
          simp [hk, ht]
        · have h0 : (if hook k = true then ρ ^ k else 0) = 0 := by simp [hk]
          rw [h0]
          split_ifs
          · exact pow_nonneg hρ k
          · exact le_refl 0
    _ = geom ρ (min L Lt) := ampTop_tail ρ Lt L
    _ ≤ geom ρ Lt := geom_mono ρ hρ (min_le_right L Lt)

private theorem sq_step {a b x : ℝ} (ha : 0 ≤ a) (h1 : a < x) (h2 : b < a ^ 2) : b < x ^ 2 :=
  lt_trans h2 (pow_lt_pow_left₀ h1 ha (by norm_num))

private theorem pow_16_mul (x : ℝ) (k : ℕ) :
    ((((x ^ k) ^ 2) ^ 2) ^ 2) ^ 2 = x ^ (16 * k) := by
  simp only [← pow_mul]
  congr 1
  ring

/-- Track-B countermodel: at `L = 80`, `ρ = 21/20` gives `geom > 870`; readout isolation gives `1`. -/
theorem witness_depth_80_budget_collapse (L : ℕ) (hL : L = 80) :
    (870 : ℝ) < geom (1 + 1 / 20) L ∧ geom (1 + 1 / 20) 1 = 1 := by
  refine ⟨?_, by simp [geom]⟩
  have hL16 : L = 16 * 5 := by omega
  rw [geom_exp_lower_bound (1 / 20) (by norm_num) L, hL16, ← pow_16_mul]
  have h5 : (51 / 40 : ℝ) < (1 + 1 / 20 : ℝ) ^ 5 := by norm_num
  have h10 := sq_step (by norm_num) h5 (by norm_num : (13 / 8 : ℝ) < (51 / 40) ^ 2)
  have h20 := sq_step (by norm_num) h10 (by norm_num : (21 / 8 : ℝ) < (13 / 8) ^ 2)
  have h40 := sq_step (by norm_num) h20 (by norm_num : (27 / 4 : ℝ) < (21 / 8) ^ 2)
  have h80 := sq_step (by norm_num) h40 (by norm_num : (45 : ℝ) < (27 / 4) ^ 2)
  linarith

/-- **Tail witness 1 (80 layers).** Dense hooks: `> 870`; last-2-layer hooks: exactly `41/20`. -/
theorem witness_depth_80_tail :
    (870 : ℝ) < ampTop (1 + 1 / 20) 80 (fun _ => true) ∧
    ampTop (1 + 1 / 20) 80 (tailHook 2) = 41 / 20 := by
  refine ⟨?_, ?_⟩
  · rw [ampTop_dense, geom_exp_lower_bound (1 / 20) (by norm_num) 80]
    norm_num
  · rw [tail_layer_isolation_bounded (1 + 1 / 20) 2 80 (by norm_num)]
    norm_num [geom]

/-- **Tail witness 2 (128 layers).** Dense hooks: `> 8000`; last-4-layer hooks: exactly
`34481/8000` (`≈ 4.31`), the same value as at depth 4. -/
theorem witness_depth_128_tail :
    (8000 : ℝ) < ampTop (1 + 1 / 20) 128 (fun _ => true) ∧
    ampTop (1 + 1 / 20) 128 (tailHook 4) = 34481 / 8000 ∧
    ampTop (1 + 1 / 20) 128 (tailHook 4) = ampTop (1 + 1 / 20) 4 (tailHook 4) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [ampTop_dense, geom_exp_lower_bound (1 / 20) (by norm_num) 128]
    norm_num
  · rw [tail_layer_isolation_bounded (1 + 1 / 20) 4 128 (by norm_num)]
    norm_num [geom]
  · rw [tail_layer_isolation_bounded (1 + 1 / 20) 4 128 (by norm_num),
      tail_layer_isolation_bounded (1 + 1 / 20) 4 4 (le_refl 4)]

/-- Sparse tail hooks: the final layer and the third-from-final layer. -/
def sparseHooks : ℕ → Bool := fun k => decide (k = 0 ∨ k = 2)

/-- **Tail witness 3 (sub-pattern).** Two hooks inside the last 3 layers stay below
`geom (21/20) 3 = 1261/400` at depths 128 and 8192 alike. -/
theorem witness_tail_hooks_sparse :
    ampTop (1 + 1 / 20) 128 sparseHooks ≤ 1261 / 400 ∧
    ampTop (1 + 1 / 20) 8192 sparseHooks ≤ 1261 / 400 := by
  have hH : ∀ k, sparseHooks k = true → k < 3 := by
    intro k hk
    simp [sparseHooks] at hk
    omega
  have hg : geom (1 + 1 / 20 : ℝ) 3 = 1261 / 400 := by norm_num [geom]
  refine ⟨?_, ?_⟩
  · rw [← hg]; exact tail_layer_isolation_le _ (by norm_num) sparseHooks 3 hH 128
  · rw [← hg]; exact tail_layer_isolation_le _ (by norm_num) sparseHooks 3 hH 8192

set_option maxRecDepth 4096 in
/-- **Wall witness (bottom hook, 128 layers).** A single plastic hook at the bottom layer of a
128-layer stack is amplified by `(21/20)^127 > 400`. -/
theorem witness_bottom_hook_128 :
    (400 : ℝ) < ampTop (1 + 1 / 20) 128 (bottomHook 128) := by
  have hb := deep_hook_lower_bound (1 + 1 / 20) (by norm_num) (bottomHook 128) 127 128
    (by norm_num) (by simp [bottomHook])
  have hp : (400 : ℝ) < (1 + 1 / 20) ^ 127 := by norm_num
  generalize ampTop (1 + 1 / 20) 128 (bottomHook 128) = A at hb ⊢
  generalize ((1 : ℝ) + 1 / 20) ^ 127 = R at hp hb
  exact lt_of_lt_of_le hp hb

end JubileeV9.M21

end

#print axioms JubileeV9.M21.cot_budget_exhausted
#print axioms JubileeV9.M21.trace_span_sparse_envelope
#print axioms JubileeV9.M21.kl_softmax_le_quarter_sq
#print axioms JubileeV9.M21.seqKL_chain_rule
#print axioms JubileeV9.M21.excised_skill_hot_eq_cold
#print axioms JubileeV9.M21.seqKL_gated_bound
#print axioms JubileeV9.M21.span_sparse_cot_kl_bound
#print axioms JubileeV9.M21.span_sparse_softmax_kl_bound
#print axioms JubileeV9.M21.dense_softgate_linear_blowup
#print axioms JubileeV9.M21.dense_softgate_unbounded
#print axioms JubileeV9.M21.span_sparse_sharp_binary
#print axioms JubileeV9.M21.span_sparse_upper_eq_lower
#print axioms JubileeV9.M21.witness_span_sparse_64k
#print axioms JubileeV9.M21.witness_span_sparse_horizon_independent
#print axioms JubileeV9.M21.witness_span_sparse_step1_only
#print axioms JubileeV9.M21.geom_exp_lower_bound
#print axioms JubileeV9.M21.depth_amplification_wall
#print axioms JubileeV9.M21.bottom_hook_depth_wall
#print axioms JubileeV9.M21.tail_layer_isolation_bounded
#print axioms JubileeV9.M21.tail_layer_isolation_le
#print axioms JubileeV9.M21.witness_depth_80_tail
#print axioms JubileeV9.M21.witness_depth_128_tail
#print axioms JubileeV9.M21.witness_tail_hooks_sparse
#print axioms JubileeV9.M21.witness_bottom_hook_128
