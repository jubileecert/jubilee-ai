import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fin.VecNotation
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.FinCases

/-!
# V9-M17 · Speculative Decoding Tight Acceptance Bound & V5-M08 Curvature Draft Sync

Stage-2 miner `V9-M17` (Domain F3). Lean 4.36.0 + targeted Mathlib imports,
`autoImplicit false`, compiled with `-DwarningAsError=true`. No proof holes, no custom
axioms, no kernel-bypassing tactics or attributes (see the axiom audit at the end).

Fuses Claude Stage-1 `F3` Part E (scaled acceptance bound, per-token losslessness) with
Track-B Stage-1 `F3-B04` (exact target preservation, `alpha = 1 - TV`, `V5-M08` softmax-curvature
TV bound, projected draft-skill sync, un-synced collapse witness), and adds:

* the converse for losslessness: every lossless verify kernel accepts at most `1 - TV`,
  and the Leviathan-Chen kernel attains it (`IsGreatest`, `Upper == Lower`);
* the `exp(-osc δ)` acceptance bound for a target-only logit shift, its attained
  ratio form, and a proof that `exp(-osc δ)` is the best constant (no larger constant works);
* a proof that `1 / (2 √2)` is the least TV-Lipschitz constant of softmax (`IsLeast`), so
  the projected-sync acceptance bound is first-order sharp;
* the un-synced collapse family: acceptance can be driven below any `ε > 0`;
* the verify-width law for a `γ`-token block, `k!` order invariance of the synchronized
  draft skill, and draft-agnostic `SAFETY` dominance of the target.

Scope: these are statements about exact real-number distributions. Kernel arithmetic
(FP8 / BF16 softmax, sampling RNG, multi-GPU scheduling) is out of scope here and is listed
as `[UNMEASURED - ABSTAIN]` in `REPORT.md`.
-/

set_option autoImplicit false

namespace JubileeV9.M17

open scoped BigOperators
open Finset

/-! ## Part A — exact losslessness, `α = 1 - TV`, and the verify-kernel converse -/

/-- Total variation distance `TV(p, q) = ½ ∑ |q i - p i|`. -/
noncomputable def tv {V : ℕ} (p q : Fin V → ℝ) : ℝ :=
  (1 / 2) * ∑ i : Fin V, |q i - p i|

/-- Expected one-token acceptance rate `α(p_d, p_t) = ∑ min (p_d i) (p_t i)`. -/
noncomputable def acceptRate {V : ℕ} (p_d p_t : Fin V → ℝ) : ℝ :=
  ∑ i : Fin V, min (p_d i) (p_t i)

/-- Leviathan-Chen output marginal: accepted mass plus the normalized residual `(p_t - p_d)_+`. -/
noncomputable def specMarginal {V : ℕ} (p_d p_t : Fin V → ℝ) (i : Fin V) : ℝ :=
  let α := acceptRate p_d p_t
  if α = 1 then p_d i
  else min (p_d i) (p_t i) + (1 - α) * (max 0 (p_t i - p_d i) / ∑ j : Fin V, max 0 (p_t j - p_d j))

/-- Softmax on `Fin V → ℝ`. -/
noncomputable def softmax {V : ℕ} (z : Fin V → ℝ) : Fin V → ℝ :=
  fun i => Real.exp (z i) / ∑ j : Fin V, Real.exp (z j)

lemma sum_exp_pos {V : ℕ} [NeZero V] (z : Fin V → ℝ) : 0 < ∑ j : Fin V, Real.exp (z j) :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

lemma softmax_pos {V : ℕ} [NeZero V] (z : Fin V → ℝ) (i : Fin V) : 0 < softmax z i :=
  div_pos (Real.exp_pos _) (sum_exp_pos z)

lemma softmax_sum_one {V : ℕ} [NeZero V] (z : Fin V → ℝ) : ∑ i : Fin V, softmax z i = 1 := by
  unfold softmax
  rw [← Finset.sum_div, div_self (ne_of_gt (sum_exp_pos z))]

lemma softmax_le_one {V : ℕ} [NeZero V] (z : Fin V → ℝ) (i : Fin V) : softmax z i ≤ 1 := by
  calc softmax z i ≤ ∑ j : Fin V, softmax z j :=
        Finset.single_le_sum (fun j _ => le_of_lt (softmax_pos z j)) (Finset.mem_univ i)
    _ = 1 := softmax_sum_one z

lemma tv_nonneg {V : ℕ} (p q : Fin V → ℝ) : 0 ≤ tv p q :=
  mul_nonneg (by norm_num) (Finset.sum_nonneg (fun _ _ => abs_nonneg _))

/-- Per-token identity: accepted mass plus residual mass is the target mass. -/
theorem min_add_posPart (a b : ℝ) : min a b + max 0 (b - a) = b := by
  rcases le_total a b with h | h
  · rw [min_eq_left h, max_eq_right (by linarith)]; ring
  · rw [min_eq_right h, max_eq_left (by linarith)]; ring

theorem sum_max_sub_eq_tv {V : ℕ} (p q : Fin V → ℝ) (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1) :
    ∑ i : Fin V, max 0 (q i - p i) = tv p q := by
  have hident : ∀ a b : ℝ, 2 * max 0 (b - a) = (b - a) + |b - a| := by
    intro a b
    rcases le_total a b with h | h
    · rw [max_eq_right (by linarith), abs_of_nonneg (by linarith)]; ring
    · rw [max_eq_left (by linarith), abs_of_nonpos (by linarith)]; ring
  have hsum : ∑ i : Fin V, 2 * max 0 (q i - p i) = ∑ i : Fin V, ((q i - p i) + |q i - p i|) :=
    Finset.sum_congr rfl (fun i _ => hident (p i) (q i))
  rw [← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_sub_distrib, hq, hp, sub_self,
    zero_add] at hsum
  unfold tv
  linarith

/-- One coordinate of the positive part is a lower bound on TV. -/
theorem tv_ge_coord {V : ℕ} (p q : Fin V → ℝ) (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1)
    (i : Fin V) : q i - p i ≤ tv p q := by
  rw [← sum_max_sub_eq_tv p q hp hq]
  calc q i - p i ≤ max 0 (q i - p i) := le_max_right _ _
    _ ≤ ∑ j : Fin V, max 0 (q j - p j) :=
        Finset.single_le_sum (fun j _ => le_max_left 0 (q j - p j)) (Finset.mem_univ i)

/-- **Fix 1 (exact target preservation and acceptance identity).** For every pair of
distributions, `α = 1 - TV(p_d, p_t)` and the speculative output marginal is exactly `p_t`. -/
theorem spec_decode_exact_target_and_acceptance {V : ℕ} (p_d p_t : Fin V → ℝ)
    (hsum_d : ∑ i, p_d i = 1) (hsum_t : ∑ i, p_t i = 1) :
    acceptRate p_d p_t = 1 - tv p_d p_t ∧ specMarginal p_d p_t = p_t := by
  have hsum_add : acceptRate p_d p_t + ∑ i, max 0 (p_t i - p_d i) = 1 := by
    unfold acceptRate
    rw [← Finset.sum_add_distrib]
    calc ∑ i, (min (p_d i) (p_t i) + max 0 (p_t i - p_d i)) = ∑ i, p_t i :=
          Finset.sum_congr rfl (fun i _ => min_add_posPart (p_d i) (p_t i))
      _ = 1 := hsum_t
  have htv := sum_max_sub_eq_tv p_d p_t hsum_d hsum_t
  have hα : acceptRate p_d p_t = 1 - tv p_d p_t := by linarith
  refine ⟨hα, ?_⟩
  funext i
  unfold specMarginal
  dsimp only
  split_ifs with h1
  · have htv0 : tv p_d p_t = 0 := by linarith
    have habs0 : ∑ j : Fin V, |p_t j - p_d j| = 0 := by unfold tv at htv0; linarith
    have hj0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => abs_nonneg _)).mp habs0 i (mem_univ i)
    linarith [abs_eq_zero.mp hj0]
  · have hpos : ∑ j : Fin V, max 0 (p_t j - p_d j) ≠ 0 := by
      intro hz; apply h1; linarith
    have hres : 1 - acceptRate p_d p_t = ∑ j : Fin V, max 0 (p_t j - p_d j) := by linarith
    rw [hres, mul_div_cancel₀ _ hpos, min_add_posPart (p_d i) (p_t i)]

/-- A one-token verify kernel: accepted mass `m i = p_d i · a(i)` with `a(i) ∈ [0, 1]`, and a
residual distribution `r` sampled on rejection. -/
def IsVerifyKernel {V : ℕ} (p_d m r : Fin V → ℝ) : Prop :=
  (∀ i, 0 ≤ m i ∧ m i ≤ p_d i) ∧ (∀ i, 0 ≤ r i) ∧ ∑ i, r i = 1

/-- Output law of a verify kernel: `m i + (1 - ∑ m) · r i`. -/
noncomputable def kernelOut {V : ℕ} (m r : Fin V → ℝ) (i : Fin V) : ℝ :=
  m i + (1 - ∑ j : Fin V, m j) * r i

/-- A verify kernel is lossless for target `p_t` when its output law is exactly `p_t`. -/
def LosslessKernel {V : ℕ} (p_d p_t m r : Fin V → ℝ) : Prop :=
  IsVerifyKernel p_d m r ∧ kernelOut m r = p_t

/-- **Obstruction (upper wall).** Every lossless verify kernel, whatever its acceptance rule
or residual, accepts with probability at most `1 - TV(p_d, p_t)`. -/
theorem lossless_kernel_acceptance_le {V : ℕ} (p_d p_t m r : Fin V → ℝ)
    (hsum_d : ∑ i, p_d i = 1) (hsum_t : ∑ i, p_t i = 1)
    (h : LosslessKernel p_d p_t m r) : ∑ i, m i ≤ 1 - tv p_d p_t := by
  obtain ⟨⟨hm, hr, _⟩, hout⟩ := h
  have hM : ∑ i, m i ≤ 1 := by
    calc ∑ i, m i ≤ ∑ i, p_d i := Finset.sum_le_sum (fun i _ => (hm i).2)
      _ = 1 := hsum_d
  have hle : ∀ i, m i ≤ min (p_d i) (p_t i) := by
    intro i
    refine le_min (hm i).2 ?_
    have hi := congrFun hout i
    unfold kernelOut at hi
    have hnn : 0 ≤ (1 - ∑ j, m j) * r i := mul_nonneg (by linarith) (hr i)
    linarith
  calc ∑ i, m i ≤ acceptRate p_d p_t := Finset.sum_le_sum (fun i _ => hle i)
    _ = 1 - tv p_d p_t := (spec_decode_exact_target_and_acceptance p_d p_t hsum_d hsum_t).1

/-- Residual of the standard kernel: `(p_t - p_d)_+ / TV`, or `p_t` itself when `TV = 0`. -/
noncomputable def stdResidual {V : ℕ} (p_d p_t : Fin V → ℝ) : Fin V → ℝ :=
  if tv p_d p_t = 0 then p_t else fun i => max 0 (p_t i - p_d i) / tv p_d p_t

/-- **Attainment (lower wall).** The Leviathan-Chen kernel `m = min(p_d, p_t)` is a lossless
verify kernel and accepts with probability exactly `1 - TV`. -/
theorem standard_kernel_lossless {V : ℕ} (p_d p_t : Fin V → ℝ)
    (hd : ∀ i, 0 ≤ p_d i) (ht : ∀ i, 0 ≤ p_t i)
    (hsum_d : ∑ i, p_d i = 1) (hsum_t : ∑ i, p_t i = 1) :
    LosslessKernel p_d p_t (fun i => min (p_d i) (p_t i)) (stdResidual p_d p_t) ∧
    ∑ i, min (p_d i) (p_t i) = 1 - tv p_d p_t := by
  have hacc : ∑ i, min (p_d i) (p_t i) = 1 - tv p_d p_t :=
    (spec_decode_exact_target_and_acceptance p_d p_t hsum_d hsum_t).1
  have htv := sum_max_sub_eq_tv p_d p_t hsum_d hsum_t
  refine ⟨⟨⟨fun i => ⟨le_min (hd i) (ht i), min_le_left _ _⟩, ?_, ?_⟩, ?_⟩, hacc⟩
  · intro i
    unfold stdResidual
    split_ifs with h0
    · exact ht i
    · exact div_nonneg (le_max_left _ _) (tv_nonneg p_d p_t)
  · unfold stdResidual
    split_ifs with h0
    · exact hsum_t
    · rw [← Finset.sum_div, htv, div_self h0]
  · funext i
    show min (p_d i) (p_t i) + (1 - ∑ j, min (p_d j) (p_t j)) * stdResidual p_d p_t i = p_t i
    rw [hacc, show (1 : ℝ) - (1 - tv p_d p_t) = tv p_d p_t by ring]
    unfold stdResidual
    split_ifs with h0
    · have hz : ∑ j : Fin V, max 0 (p_t j - p_d j) = 0 := by rw [htv, h0]
      have hi := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => le_max_left 0 (p_t j - p_d j))).mp
        hz i (mem_univ i)
      have hm := min_add_posPart (p_d i) (p_t i)
      rw [h0, zero_mul, add_zero]
      linarith
    · rw [mul_div_cancel₀ _ h0]
      exact min_add_posPart (p_d i) (p_t i)

/-- **Upper == Lower (verify-kernel lossless law).** Among all lossless one-token verify
kernels, the greatest achievable acceptance rate is exactly `1 - TV(p_d, p_t)`. -/
theorem lossless_wrt_verify_kernel {V : ℕ} (p_d p_t : Fin V → ℝ)
    (hd : ∀ i, 0 ≤ p_d i) (ht : ∀ i, 0 ≤ p_t i)
    (hsum_d : ∑ i, p_d i = 1) (hsum_t : ∑ i, p_t i = 1) :
    IsGreatest {β : ℝ | ∃ m r : Fin V → ℝ, LosslessKernel p_d p_t m r ∧ ∑ i, m i = β}
      (1 - tv p_d p_t) := by
  obtain ⟨hk, hs⟩ := standard_kernel_lossless p_d p_t hd ht hsum_d hsum_t
  refine ⟨⟨_, _, hk, hs⟩, ?_⟩
  rintro β ⟨m, r, hmr, rfl⟩
  exact lossless_kernel_acceptance_le p_d p_t m r hsum_d hsum_t hmr

/-- **`SAFETY` dominance is draft-agnostic.** Whatever the draft distribution (synced, stale or
adversarial), the speculative output equals the target, so a target-side `SAFETY` override
shift is never diluted by the draft. Un-synced skills cost speed, never correctness. -/
theorem safety_dominance_draft_agnostic {V : ℕ} [NeZero V] (z_t Δ_safety p_d : Fin V → ℝ)
    (hsum_d : ∑ i, p_d i = 1) :
    specMarginal p_d (softmax (fun i => z_t i + Δ_safety i)) =
      softmax (fun i => z_t i + Δ_safety i) :=
  (spec_decode_exact_target_and_acceptance p_d _ hsum_d (softmax_sum_one _)).2

/-- Witness 1 for Fix 1: `p_d = (1/2, 1/2)`, `p_t = (3/4, 1/4)`: `α = 3/4 = 1 - TV`. -/
theorem lossless_witness_a :
    let p_d : Fin 2 → ℝ := ![1 / 2, 1 / 2]
    let p_t : Fin 2 → ℝ := ![3 / 4, 1 / 4]
    acceptRate p_d p_t = 3 / 4 ∧ tv p_d p_t = 1 / 4 ∧ specMarginal p_d p_t = p_t := by
  intro p_d p_t
  have hd : ∑ i, p_d i = 1 := by simp [p_d, Fin.sum_univ_two]; norm_num
  have ht : ∑ i, p_t i = 1 := by simp [p_t, Fin.sum_univ_two]; norm_num
  obtain ⟨hα, hm⟩ := spec_decode_exact_target_and_acceptance p_d p_t hd ht
  have hacc : acceptRate p_d p_t = 3 / 4 := by
    simp [acceptRate, p_d, p_t, Fin.sum_univ_two]; norm_num
  refine ⟨hacc, by linarith, hm⟩

/-- Witness 2 for Fix 1: a 3-token instance, `α = 3/4`, `TV = 1/4`. -/
theorem lossless_witness_b :
    let p_d : Fin 3 → ℝ := ![1 / 2, 1 / 4, 1 / 4]
    let p_t : Fin 3 → ℝ := ![1 / 4, 1 / 4, 1 / 2]
    acceptRate p_d p_t = 3 / 4 ∧ tv p_d p_t = 1 / 4 ∧ specMarginal p_d p_t = p_t := by
  intro p_d p_t
  have hd : ∑ i, p_d i = 1 := by simp [p_d, Fin.sum_univ_three]; norm_num
  have ht : ∑ i, p_t i = 1 := by simp [p_t, Fin.sum_univ_three]; norm_num
  obtain ⟨hα, hm⟩ := spec_decode_exact_target_and_acceptance p_d p_t hd ht
  have hacc : acceptRate p_d p_t = 3 / 4 := by
    simp [acceptRate, p_d, p_t, Fin.sum_univ_three]; norm_num
  refine ⟨hacc, by linarith, hm⟩

/-! ### Verify width: a `γ`-token block -/

/-- Expected number of accepted draft tokens in a verify block with per-position acceptance
rates `a₁, …, a_γ`: `a₁ (1 + a₂ (1 + ⋯))`. -/
def blockLen : List ℝ → ℝ
  | [] => 0
  | a :: as => a * (1 + blockLen as)

theorem blockLen_nonneg : ∀ l : List ℝ, (∀ a ∈ l, 0 ≤ a) → 0 ≤ blockLen l
  | [], _ => by simp [blockLen]
  | a :: as, h => by
      have ha : 0 ≤ a := h a (by simp)
      have ih := blockLen_nonneg as (fun x hx => h x (by simp [hx]))
      rw [blockLen]
      positivity

/-- Width-`γ` law at constant rate: `E[accepted] = ∑_{j=1}^{γ} α^j`. -/
theorem blockLen_replicate (α : ℝ) : ∀ γ : ℕ,
    blockLen (List.replicate γ α) = ∑ j ∈ Finset.range γ, α ^ (j + 1)
  | 0 => by simp [blockLen]
  | γ + 1 => by
      rw [List.replicate_succ, blockLen, blockLen_replicate α γ, Finset.sum_range_succ', mul_add,
        mul_one, Finset.mul_sum]
      have hc : ∀ j ∈ Finset.range γ, α * α ^ (j + 1) = α ^ (j + 1 + 1) := fun j _ => by ring
      rw [Finset.sum_congr rfl hc]
      ring

/-- Width-`γ` monotonicity: a per-position floor `b` on acceptance gives the block floor. -/
theorem blockLen_ge_replicate (b : ℝ) (hb : 0 ≤ b) : ∀ l : List ℝ, (∀ a ∈ l, b ≤ a) →
    blockLen (List.replicate l.length b) ≤ blockLen l
  | [], _ => by simp [blockLen]
  | a :: as, h => by
      have ha : b ≤ a := h a (by simp)
      have ih := blockLen_ge_replicate b hb as (fun x hx => h x (by simp [hx]))
      have h0 : 0 ≤ blockLen (List.replicate as.length b) :=
        blockLen_nonneg _ (fun x hx => by rw [List.eq_of_mem_replicate hx]; exact hb)
      rw [List.length_cons, List.replicate_succ, blockLen, blockLen]
      nlinarith [mul_nonneg (sub_nonneg.2 ha) (by linarith : (0 : ℝ) ≤ 1 + blockLen as),
        mul_nonneg hb (sub_nonneg.2 ih)]

/-- **Verify-width sync law.** If every position of a width-`γ` block accepts with rate at
least `1 - ε`, the expected accepted length is at least `∑_{j=1}^{γ} (1 - ε)^j`. -/
theorem verify_width_sync_lower_bound (ε : ℝ) (hε : ε ≤ 1) (l : List ℝ)
    (h : ∀ a ∈ l, 1 - ε ≤ a) :
    ∑ j ∈ Finset.range l.length, (1 - ε) ^ (j + 1) ≤ blockLen l := by
  rw [← blockLen_replicate]
  exact blockLen_ge_replicate (1 - ε) (by linarith) l h

theorem verify_width_witness_a : blockLen [1 / 2, 1 / 2, 1 / 2] = 7 / 8 := by
  norm_num [blockLen]

theorem verify_width_witness_b : blockLen [9 / 10, 9 / 10] = 171 / 100 ∧
    blockLen [9 / 10, 9 / 10] = ∑ j ∈ Finset.range 2, (9 / 10 : ℝ) ^ (j + 1) := by
  refine ⟨by norm_num [blockLen], ?_⟩
  rw [← blockLen_replicate]
  rfl

/-! ## Part B — the `exp(-osc δ)` acceptance bound for a target-only shift (sharp) -/

/-- If the target keeps at least a fraction `c ≤ 1` of every token's mass, `c · min` is
dominated token by token. -/
theorem min_scale {c q p p' : ℝ} (hc0 : 0 ≤ c) (hc1 : c ≤ 1) (hq : 0 ≤ q) (hp : 0 ≤ p)
    (h : c * p ≤ p') : c * min q p ≤ min q p' := by
  have hm : 0 ≤ min q p := le_min hq hp
  refine le_min ?_ ?_
  · calc c * min q p ≤ 1 * min q p := mul_le_mul_of_nonneg_right hc1 hm
      _ = min q p := one_mul _
      _ ≤ q := min_le_left _ _
  · calc c * min q p ≤ c * p := mul_le_mul_of_nonneg_left (min_le_right _ _) hc0
      _ ≤ p' := h

/-- **Ratio form.** `p' ≥ c · p` pointwise (`0 ≤ c ≤ 1`) gives `α(q, p') ≥ c · α(q, p)`. -/
theorem acceptance_scaled {V : ℕ} (q p p' : Fin V → ℝ) (c : ℝ) (hc0 : 0 ≤ c) (hc1 : c ≤ 1)
    (hq : ∀ i, 0 ≤ q i) (hp : ∀ i, 0 ≤ p i) (h : ∀ i, c * p i ≤ p' i) :
    c * acceptRate q p ≤ acceptRate q p' := by
  unfold acceptRate
  rw [Finset.mul_sum]
  exact Finset.sum_le_sum (fun i _ => min_scale hc0 hc1 (hq i) (hp i) (h i))

/-- Softmax tilt: a logit shift with `lo ≤ δ ≤ hi` keeps at least `exp(-(hi - lo))` of every
token's probability. -/
theorem softmax_tilt_ge {V : ℕ} [NeZero V] (z δ : Fin V → ℝ) (lo hi : ℝ)
    (hlo : ∀ i, lo ≤ δ i) (hhi : ∀ i, δ i ≤ hi) (i : Fin V) :
    Real.exp (-(hi - lo)) * softmax z i ≤ softmax (fun j => z j + δ j) i := by
  have hS := sum_exp_pos z
  have hS' := sum_exp_pos (fun j => z j + δ j)
  have hden : ∑ j, Real.exp (z j + δ j) ≤ Real.exp hi * ∑ j, Real.exp (z j) := by
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro j _
    rw [Real.exp_add, mul_comm]
    exact mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 (hhi j)) (le_of_lt (Real.exp_pos _))
  have hnum : Real.exp (z i) * Real.exp lo ≤ Real.exp (z i + δ i) := by
    rw [Real.exp_add]
    exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (hlo i)) (le_of_lt (Real.exp_pos _))
  have hkey : Real.exp (-(hi - lo)) * Real.exp hi = Real.exp lo := by
    rw [← Real.exp_add]; congr 1; ring
  have hSS : Real.exp (z i) / (∑ j, Real.exp (z j)) * (∑ j, Real.exp (z j)) = Real.exp (z i) :=
    div_mul_cancel₀ _ (ne_of_gt hS)
  simp only [softmax]
  rw [le_div_iff₀ hS']
  have hA : 0 ≤ Real.exp (-(hi - lo)) * (Real.exp (z i) / ∑ j, Real.exp (z j)) := by positivity
  calc Real.exp (-(hi - lo)) * (Real.exp (z i) / ∑ j, Real.exp (z j)) *
        ∑ j, Real.exp (z j + δ j)
      ≤ Real.exp (-(hi - lo)) * (Real.exp (z i) / ∑ j, Real.exp (z j)) *
          (Real.exp hi * ∑ j, Real.exp (z j)) := mul_le_mul_of_nonneg_left hden hA
    _ = Real.exp (z i) * (Real.exp (-(hi - lo)) * Real.exp hi) := by
        linear_combination (Real.exp (-(hi - lo)) * Real.exp hi) * hSS
    _ = Real.exp (z i) * Real.exp lo := by rw [hkey]
    _ ≤ Real.exp (z i + δ i) := hnum

/-- Oscillation `osc δ = max δ - min δ` of a logit shift. -/
noncomputable def osc {V : ℕ} [NeZero V] (δ : Fin V → ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty δ - Finset.univ.inf' Finset.univ_nonempty δ

theorem osc_nonneg {V : ℕ} [NeZero V] (δ : Fin V → ℝ) : 0 ≤ osc δ := by
  unfold osc
  have h1 : Finset.univ.inf' Finset.univ_nonempty δ ≤ δ 0 := Finset.inf'_le δ (mem_univ _)
  have h2 : δ 0 ≤ Finset.univ.sup' Finset.univ_nonempty δ := Finset.le_sup' δ (mem_univ _)
  linarith

/-- **Fix 2 (`acceptance_ge_exp_neg_osc`).** For any draft `q ≥ 0` and any target-only logit
shift `δ` (a skill active on the target but not on the draft):
`α(q, softmax (z + δ)) ≥ exp(-osc δ) · α(q, softmax z)`. -/
theorem acceptance_ge_exp_neg_osc {V : ℕ} [NeZero V] (q z δ : Fin V → ℝ)
    (hq : ∀ i, 0 ≤ q i) :
    Real.exp (-osc δ) * acceptRate q (softmax z) ≤
      acceptRate q (softmax (fun i => z i + δ i)) := by
  refine acceptance_scaled q (softmax z) _ _ (le_of_lt (Real.exp_pos _)) ?_ hq
    (fun i => le_of_lt (softmax_pos z i)) ?_
  · calc Real.exp (-osc δ) ≤ Real.exp 0 := Real.exp_le_exp.2 (by linarith [osc_nonneg δ])
      _ = 1 := Real.exp_zero
  · intro i
    exact softmax_tilt_ge z δ _ _ (fun j => Finset.inf'_le δ (mem_univ j))
      (fun j => Finset.le_sup' δ (mem_univ j)) i

/-- Upper == Lower for the ratio form: the bound `α' ≥ c · α` is attained with equality
(`c = 1/4`). -/
theorem acceptance_scaled_attained :
    let q : Fin 2 → ℝ := ![0, 1]
    let p : Fin 2 → ℝ := ![15 / 16, 1 / 16]
    let p' : Fin 2 → ℝ := ![63 / 64, 1 / 64]
    (∀ i, (1 / 4 : ℝ) * p i ≤ p' i) ∧ (1 / 4 : ℝ) * acceptRate q p = acceptRate q p' := by
  intro q p p'
  refine ⟨?_, ?_⟩
  · intro i
    fin_cases i <;> simp [p, p'] <;> norm_num
  · simp [acceptRate, Fin.sum_univ_two, q, p, p']
    norm_num

/-- Second witness for Fix 2 (Claude seed instance, masses `/64`, `c = 3/4`):
`α = 54/64 → α' = 59/64 ≥ (3/4) · 54/64`. -/
theorem acceptance_scaled_witness :
    let q : Fin 3 → ℝ := ![10 / 64, 30 / 64, 24 / 64]
    let p : Fin 3 → ℝ := ![20 / 64, 20 / 64, 24 / 64]
    let p' : Fin 3 → ℝ := ![15 / 64, 25 / 64, 24 / 64]
    (∀ i, (3 / 4 : ℝ) * p i ≤ p' i) ∧ acceptRate q p = 54 / 64 ∧ acceptRate q p' = 59 / 64 ∧
      (3 / 4 : ℝ) * acceptRate q p ≤ acceptRate q p' := by
  intro q p p'
  have h1 : acceptRate q p = 54 / 64 := by
    simp [acceptRate, Fin.sum_univ_three, q, p]; norm_num
  have h2 : acceptRate q p' = 59 / 64 := by
    simp [acceptRate, Fin.sum_univ_three, q, p']; norm_num
  refine ⟨?_, h1, h2, by rw [h1, h2]; norm_num⟩
  intro i
  fin_cases i <;> simp [p, p'] <;> norm_num

lemma softmax_two_zero (b : ℝ) : softmax (![0, b] : Fin 2 → ℝ) 0 = 1 / (1 + Real.exp b) := by
  simp [softmax, Fin.sum_univ_two]

lemma accept_pointmass (p : Fin 2 → ℝ) (h0 : p 0 ≤ 1) (h1 : 0 ≤ p 1) :
    acceptRate (![1, 0] : Fin 2 → ℝ) p = p 0 := by
  unfold acceptRate
  rw [Fin.sum_univ_two]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
  rw [min_eq_right h0, min_eq_left h1, add_zero]

lemma osc_two (L : ℝ) (hL : 0 ≤ L) : osc (![0, L] : Fin 2 → ℝ) = L := by
  unfold osc
  have hs : Finset.univ.sup' Finset.univ_nonempty (![0, L] : Fin 2 → ℝ) = L := by
    apply le_antisymm
    · apply Finset.sup'_le
      intro i _
      fin_cases i <;> simp [hL]
    · calc L = (![0, L] : Fin 2 → ℝ) 1 := by simp
        _ ≤ _ := Finset.le_sup' _ (mem_univ 1)
  have hi : Finset.univ.inf' Finset.univ_nonempty (![0, L] : Fin 2 → ℝ) = 0 := by
    apply le_antisymm
    · calc Finset.univ.inf' Finset.univ_nonempty (![0, L] : Fin 2 → ℝ)
          ≤ (![0, L] : Fin 2 → ℝ) 0 := Finset.inf'_le _ (mem_univ 0)
        _ = 0 := by simp
    · apply Finset.le_inf'
      intro i _
      fin_cases i <;> simp [hL]
  rw [hs, hi, sub_zero]

/-- **Sharpness of `exp(-osc δ)` (best constant).** For every oscillation `L > 0` and every
constant `c > exp(-L)`, there is an instance with `osc δ = L` and `α > 0` where
`α' < c · α`. So no constant larger than `exp(-osc δ)` is valid. (The infimum is approached,
not attained, when `α > 0`; the attained form is `acceptance_scaled_attained`.) -/
theorem acceptance_exp_neg_osc_sharp (L : ℝ) (hL : 0 < L) (c : ℝ) (hc : Real.exp (-L) < c) :
    ∃ q z δ : Fin 2 → ℝ, (∀ i, 0 ≤ q i) ∧ ∑ i, q i = 1 ∧ osc δ = L ∧
      0 < acceptRate q (softmax z) ∧
      acceptRate q (softmax (fun i => z i + δ i)) < c * acceptRate q (softmax z) := by
  set t := Real.exp L with ht_def
  have htpos : 0 < t := Real.exp_pos L
  have hct : 1 < c * t := by
    have h1 : Real.exp (-L) * t = 1 := by
      rw [ht_def, ← Real.exp_add, neg_add_cancel, Real.exp_zero]
    have h2 := mul_lt_mul_of_pos_right hc htpos
    linarith
  set u := (|1 - c| + 1) / (c * t - 1) with hu_def
  have hu : 0 < u := div_pos (by positivity) (by linarith)
  have hku : u * (c * t - 1) = |1 - c| + 1 := div_mul_cancel₀ _ (by linarith)
  have hkey : 1 + u < c * (1 + u * t) := by
    have := le_abs_self (1 - c)
    nlinarith
  refine ⟨![1, 0], ![0, Real.log u], ![0, L], ?_, ?_, osc_two L (le_of_lt hL), ?_, ?_⟩
  · intro i; fin_cases i <;> simp
  · simp [Fin.sum_univ_two]
  · have hzs : softmax (![0, Real.log u] : Fin 2 → ℝ) 0 = 1 / (1 + u) := by
      rw [softmax_two_zero, Real.exp_log hu]
    rw [accept_pointmass _ (softmax_le_one _ _) (le_of_lt (softmax_pos _ _)), hzs]
    positivity
  · have hshift : (fun i => (![0, Real.log u] : Fin 2 → ℝ) i + (![0, L] : Fin 2 → ℝ) i) =
        ![0, Real.log u + L] := by
      funext i; fin_cases i <;> simp
    have hzs : softmax (![0, Real.log u] : Fin 2 → ℝ) 0 = 1 / (1 + u) := by
      rw [softmax_two_zero, Real.exp_log hu]
    have hzs' : softmax (![0, Real.log u + L] : Fin 2 → ℝ) 0 = 1 / (1 + u * t) := by
      rw [softmax_two_zero, Real.exp_add, Real.exp_log hu]
    rw [hshift, accept_pointmass _ (softmax_le_one _ _) (le_of_lt (softmax_pos _ _)),
      accept_pointmass _ (softmax_le_one _ _) (le_of_lt (softmax_pos _ _)), hzs, hzs']
    have h1 : 0 < 1 + u := by linarith
    have h2 : 0 < 1 + u * t := by positivity
    rw [div_lt_iff₀ h2]
    have hr : c * (1 / (1 + u)) * (1 + u * t) = (c * (1 + u * t)) / (1 + u) := by ring
    rw [hr, lt_div_iff₀ h1]
    linarith

/-! ## Part C — `V5-M08` softmax curvature: the sharp TV bound and projected draft sync -/

/-- `V5-M08` variance bound: `∑ p_i (v_i - μ)² ≤ ½ ∑ v_i²` for any probability vector. -/
theorem prob_variance_le_half_l2sq {V : ℕ} (p v : Fin V → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i, p i = 1) :
    ∑ i, p i * (v i - ∑ j, p j * v j) ^ 2 ≤ (1 / 2) * ∑ i, v i ^ 2 := by
  set μ := ∑ j, p j * v j
  have hvar_eq : ∑ i, p i * (v i - μ) ^ 2 = ∑ i, p i * v i ^ 2 - μ ^ 2 := by
    have h1 : ∑ i, p i * (v i - μ) ^ 2 =
        ∑ i, p i * v i ^ 2 - 2 * μ * ∑ i, p i * v i + μ ^ 2 * ∑ i, p i := by
      simp_rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl (fun i _ => by ring)
    rw [h1, hsum]
    change ∑ i, p i * v i ^ 2 - 2 * μ * μ + μ ^ 2 * 1 = _
    ring
  have hpair : ∑ i, ∑ j, p i * p j * (v i - v j) ^ 2 = 2 * (∑ i, p i * v i ^ 2 - μ ^ 2) := by
    have h : ∀ i j, p i * p j * (v i - v j) ^ 2 =
        (p i * v i ^ 2) * p j + p i * (p j * v j ^ 2) - (2 * (p i * v i)) * (p j * v j) := by
      intro i j; ring
    simp only [h, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
      ← Finset.sum_mul, hsum]
    change (∑ i, p i * v i ^ 2) * 1 + 1 * (∑ j, p j * v j ^ 2) - (2 * μ) * μ = _
    ring
  have hterm : ∀ i j, p i * p j * (v i - v j) ^ 2 ≤
      2 * (p i * p j) * (v i ^ 2 + v j ^ 2) - (if i = j then 4 * (p i ^ 2 * v i ^ 2) else 0) := by
    intro i j
    split_ifs with hij
    · subst hij
      exact le_of_eq (by ring)
    · nlinarith [mul_nonneg (mul_nonneg (hp i) (hp j)) (sq_nonneg (v i + v j))]
  have hsum_le := Finset.sum_le_sum (fun i (_ : i ∈ (Finset.univ : Finset (Fin V))) =>
    Finset.sum_le_sum (fun j (_ : j ∈ (Finset.univ : Finset (Fin V))) => hterm i j))
  have hinner : ∀ i, ∑ j, (2 * (p i * p j) * (v i ^ 2 + v j ^ 2) -
        (if i = j then 4 * (p i ^ 2 * v i ^ 2) else 0)) =
      2 * (p i * v i ^ 2) * (∑ j, p j) + 2 * p i * (∑ j, p j * v j ^ 2) -
        4 * (p i ^ 2 * v i ^ 2) := by
    intro i
    rw [Finset.sum_sub_distrib, Finset.sum_ite_eq]
    simp only [mem_univ, ↓reduceIte]
    congr 1
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun j _ => by ring)
  have hR : ∑ i, ∑ j, (2 * (p i * p j) * (v i ^ 2 + v j ^ 2) -
        (if i = j then 4 * (p i ^ 2 * v i ^ 2) else 0)) =
      4 * ((∑ i, p i * v i ^ 2) - ∑ i, p i ^ 2 * v i ^ 2) := by
    rw [Finset.sum_congr rfl (fun i _ => hinner i), Finset.sum_sub_distrib,
      Finset.sum_add_distrib]
    simp only [hsum, ← Finset.sum_mul, ← Finset.mul_sum]
    ring
  have hAM : (∑ i, p i * v i ^ 2) - ∑ i, p i ^ 2 * v i ^ 2 ≤ (1 / 4) * ∑ i, v i ^ 2 := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_le_sum
    intro i _
    nlinarith [mul_nonneg (sq_nonneg (1 - 2 * p i)) (sq_nonneg (v i))]
  rw [hvar_eq]
  rw [hpair, hR] at hsum_le
  linarith

/-- **`V5-M08` softmax-curvature TV bound.** For every vocabulary, base logits `z` and skill
shift `Δ`: `TV(softmax z, softmax (z + Δ)) ≤ ‖Δ‖₂ / (2 √2)`. -/
theorem softmax_tv_le_l2_div_two_sqrt_two {V : ℕ} [NeZero V] (z Δ : Fin V → ℝ) :
    tv (softmax z) (softmax (fun i => z i + Δ i)) ≤
      Real.sqrt (∑ i : Fin V, Δ i ^ 2) / (2 * Real.sqrt 2) := by
  let p := softmax z
  let q := softmax (fun i => z i + Δ i)
  let A : Finset (Fin V) := Finset.univ.filter (fun i => p i ≤ q i)
  have htvA : tv p q = ∑ i ∈ A, (q i - p i) := by
    rw [← sum_max_sub_eq_tv p q (softmax_sum_one z) (softmax_sum_one _)]
    rw [← Finset.sum_filter_add_sum_filter_not Finset.univ (fun i => p i ≤ q i)]
    have hzero : ∑ i ∈ Finset.univ.filter (fun i => ¬ p i ≤ q i), max 0 (q i - p i) = 0 := by
      apply Finset.sum_eq_zero
      intro i hi
      simp only [Finset.mem_filter, mem_univ, true_and, not_le] at hi
      exact max_eq_left (by linarith)
    rw [hzero, add_zero]
    refine Finset.sum_congr rfl (fun i hi => ?_)
    simp only [A, Finset.mem_filter, mem_univ, true_and] at hi
    exact max_eq_right (by linarith)
  let qt : ℝ → Fin V → ℝ := fun t => softmax (fun j => z j + t * Δ j)
  let f : ℝ → ℝ := fun t => ∑ i ∈ A, qt t i
  let f' : ℝ → ℝ := fun t => ∑ i ∈ A, qt t i * (Δ i - ∑ j : Fin V, qt t j * Δ j)
  have hZpos : ∀ t : ℝ, 0 < ∑ j : Fin V, Real.exp (z j + t * Δ j) :=
    fun t => sum_exp_pos (fun j => z j + t * Δ j)
  have hlin : ∀ (j : Fin V) (t : ℝ), HasDerivAt (fun s => z j + s * Δ j) (Δ j) t := by
    intro j t
    have h1 := (hasDerivAt_id t).mul_const (Δ j)
    rw [one_mul] at h1
    exact h1.const_add (z j)
  have hDerivZ : ∀ t, HasDerivAt (fun s => ∑ j : Fin V, Real.exp (z j + s * Δ j))
      (∑ j : Fin V, Δ j * Real.exp (z j + t * Δ j)) t := by
    intro t
    exact HasDerivAt.fun_sum (u := Finset.univ)
      (fun j _ => ((hlin j t).exp).congr_deriv (mul_comm _ _))
  have hDeriv_qt : ∀ (i : Fin V) (t : ℝ),
      HasDerivAt (fun s => qt s i) (qt t i * (Δ i - ∑ j : Fin V, qt t j * Δ j)) t := by
    intro i t
    have hnum : HasDerivAt (fun s => Real.exp (z i + s * Δ i))
        (Δ i * Real.exp (z i + t * Δ i)) t :=
      ((hlin i t).exp).congr_deriv (mul_comm _ _)
    have hdiv := hnum.div (hDerivZ t) (ne_of_gt (hZpos t))
    refine hdiv.congr_deriv ?_
    have hZ := ne_of_gt (hZpos t)
    simp only [qt, softmax]
    have hsum_q : ∑ j : Fin V, Real.exp (z j + t * Δ j) /
        (∑ k : Fin V, Real.exp (z k + t * Δ k)) * Δ j =
        (∑ j : Fin V, Δ j * Real.exp (z j + t * Δ j)) /
          ∑ k : Fin V, Real.exp (z k + t * Δ k) := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl (fun j _ => by ring)
    rw [hsum_q]
    field_simp [hZ]
  have hDeriv_f : ∀ t : ℝ, HasDerivAt f (f' t) t :=
    fun t => HasDerivAt.fun_sum (u := A) (fun i _ => hDeriv_qt i t)
  have hf0 : f 0 = ∑ i ∈ A, p i := by
    simp [f, qt, p]
  have hf1 : f 1 = ∑ i ∈ A, q i := by
    simp [f, qt, q]
  have hcont : ContinuousOn f (Set.Icc 0 1) :=
    fun t _ => (hDeriv_f t).continuousAt.continuousWithinAt
  have hdiff : ∀ t ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt f (f' t) t := fun t _ => hDeriv_f t
  obtain ⟨c, _, hc⟩ := exists_hasDerivAt_eq_slope f f' (by norm_num : (0 : ℝ) < 1) hcont hdiff
  have htv_eq : tv p q = f' c := by
    rw [htvA, Finset.sum_sub_distrib, ← hf1, ← hf0]
    linarith [hc]
  rw [htv_eq]
  set w := qt c
  have hw_pos : ∀ i, 0 < w i := fun i => softmax_pos _ i
  have hw_nn : ∀ i, 0 ≤ w i := fun i => le_of_lt (hw_pos i)
  have hw_sum : ∑ i, w i = 1 := softmax_sum_one _
  set μ := ∑ j : Fin V, w j * Δ j
  set a := ∑ i ∈ A, w i
  let ind : Fin V → ℝ := fun i => if i ∈ A then 1 else 0
  have hind_sum : ∑ i, w i * ind i = a := by
    simp only [ind, mul_ite, mul_one, mul_zero, Finset.sum_ite_mem, Finset.univ_inter, a]
  have hcov : f' c =
      ∑ i : Fin V, (Real.sqrt (w i) * (ind i - a)) * (Real.sqrt (w i) * (Δ i - μ)) := by
    have hzero_mean : ∑ i : Fin V, w i * (Δ i - μ) = 0 := by
      have : ∑ i : Fin V, w i * (Δ i - μ) = (∑ i, w i * Δ i) - μ * (∑ i, w i) := by
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl (fun i _ => by ring)
      rw [this, hw_sum]; ring
    have hsplit : ∑ i : Fin V, (Real.sqrt (w i) * (ind i - a)) * (Real.sqrt (w i) * (Δ i - μ)) =
        ∑ i : Fin V, w i * ind i * (Δ i - μ) - a * ∑ i : Fin V, w i * (Δ i - μ) := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      have hsq : Real.sqrt (w i) * Real.sqrt (w i) = w i := Real.mul_self_sqrt (hw_nn i)
      calc (Real.sqrt (w i) * (ind i - a)) * (Real.sqrt (w i) * (Δ i - μ))
          = (Real.sqrt (w i) * Real.sqrt (w i)) * ((ind i - a) * (Δ i - μ)) := by ring
        _ = w i * ((ind i - a) * (Δ i - μ)) := by rw [hsq]
        _ = w i * ind i * (Δ i - μ) - a * (w i * (Δ i - μ)) := by ring
    rw [hsplit, hzero_mean, mul_zero, sub_zero]
    simp only [f', w, μ, ind, mul_ite, mul_one, mul_zero, ite_mul, zero_mul,
      Finset.sum_ite_mem, Finset.univ_inter]
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun i => Real.sqrt (w i) * (ind i - a))
    (fun i => Real.sqrt (w i) * (Δ i - μ))
  rw [← hcov] at hcs
  have hfac1 : ∑ i : Fin V, (Real.sqrt (w i) * (ind i - a)) ^ 2 ≤ 1 / 4 := by
    have heq1 : ∑ i : Fin V, (Real.sqrt (w i) * (ind i - a)) ^ 2 = a - a ^ 2 := by
      have hsq_term : ∀ i, (Real.sqrt (w i) * (ind i - a)) ^ 2 =
          w i * ind i - 2 * a * (w i * ind i) + a ^ 2 * w i := by
        intro i
        have hsq : Real.sqrt (w i) ^ 2 = w i := Real.sq_sqrt (hw_nn i)
        have hind2 : ind i ^ 2 = ind i := by simp only [ind]; split_ifs <;> norm_num
        calc (Real.sqrt (w i) * (ind i - a)) ^ 2
            = Real.sqrt (w i) ^ 2 * (ind i ^ 2 - 2 * a * ind i + a ^ 2) := by ring
          _ = w i * (ind i - 2 * a * ind i + a ^ 2) := by rw [hsq, hind2]
          _ = w i * ind i - 2 * a * (w i * ind i) + a ^ 2 * w i := by ring
      calc ∑ i : Fin V, (Real.sqrt (w i) * (ind i - a)) ^ 2
          = ∑ i : Fin V, (w i * ind i - 2 * a * (w i * ind i) + a ^ 2 * w i) :=
            Finset.sum_congr rfl (fun i _ => hsq_term i)
        _ = (∑ i, w i * ind i) - 2 * a * (∑ i, w i * ind i) + a ^ 2 * (∑ i, w i) := by
            rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
              ← Finset.mul_sum]
        _ = a - 2 * a * a + a ^ 2 * 1 := by rw [hind_sum, hw_sum]
        _ = a - a ^ 2 := by ring
    rw [heq1]
    nlinarith [sq_nonneg (a - 1 / 2)]
  have hfac2 : ∑ i : Fin V, (Real.sqrt (w i) * (Δ i - μ)) ^ 2 ≤ (1 / 2) * ∑ i, Δ i ^ 2 := by
    have heq2 : ∑ i : Fin V, (Real.sqrt (w i) * (Δ i - μ)) ^ 2 = ∑ i, w i * (Δ i - μ) ^ 2 := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [mul_pow, Real.sq_sqrt (hw_nn i)]
    rw [heq2]
    exact prob_variance_le_half_l2sq w Δ hw_nn hw_sum
  have hnn2 : 0 ≤ ∑ i : Fin V, (Real.sqrt (w i) * (Δ i - μ)) ^ 2 :=
    Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  have hsq_le : f' c ^ 2 ≤ (∑ i : Fin V, Δ i ^ 2) / 8 := by
    have hmul : (∑ i : Fin V, (Real.sqrt (w i) * (ind i - a)) ^ 2) *
        (∑ i : Fin V, (Real.sqrt (w i) * (Δ i - μ)) ^ 2) ≤ (1 / 4) * ((1 / 2) * ∑ i, Δ i ^ 2) :=
      mul_le_mul hfac1 hfac2 hnn2 (by norm_num)
    linarith
  have hrhs_nn : 0 ≤ Real.sqrt (∑ i : Fin V, Δ i ^ 2) / (2 * Real.sqrt 2) := by positivity
  have hrhs_sq : (Real.sqrt (∑ i : Fin V, Δ i ^ 2) / (2 * Real.sqrt 2)) ^ 2 =
      (∑ i : Fin V, Δ i ^ 2) / 8 := by
    rw [div_pow, mul_pow, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _),
      Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
    ring
  nlinarith [sq_nonneg (f' c - Real.sqrt (∑ i : Fin V, Δ i ^ 2) / (2 * Real.sqrt 2)),
    sq_nonneg (f' c + Real.sqrt (∑ i : Fin V, Δ i ^ 2) / (2 * Real.sqrt 2))]

/-- Two-token TV witness: for every `c < 1/(2√2)` there are logits whose TV exceeds
`c · ‖Δ‖₂`. -/
theorem softmax_tv_witness (c : ℝ) (hc : c < 1 / (2 * Real.sqrt 2)) :
    ∃ z Δ : Fin 2 → ℝ,
      c * Real.sqrt (∑ i, Δ i ^ 2) < tv (softmax z) (softmax (fun i => z i + Δ i)) := by
  set s := Real.sqrt 2 with hs_def
  have hs : 0 < s := Real.sqrt_pos.2 (by norm_num)
  have hss : s * s = 2 := Real.mul_self_sqrt (by norm_num)
  have hk : 1 / (2 * s) = s / 4 := by
    rw [div_eq_div_iff (by positivity) (by norm_num)]
    linarith
  rw [hk] at hc
  set x := (s / 4 - c) / (|c| + 1) with hx_def
  have hx : 0 < x := div_pos (by linarith) (by positivity)
  have hxc : |c| * x < s / 4 - c := by
    have hx1 : x * (|c| + 1) = s / 4 - c := div_mul_cancel₀ _ (by positivity)
    nlinarith
  have hcx : c * (1 + x / 2) < s / 4 := by
    have h1 : c * x ≤ |c| * x := mul_le_mul_of_nonneg_right (le_abs_self c) (le_of_lt hx)
    have h2 : 0 ≤ |c| * x := mul_nonneg (abs_nonneg c) (le_of_lt hx)
    nlinarith
  refine ⟨fun _ => 0, ![x / 2, -(x / 2)], ?_⟩
  set A := Real.exp (x / 2) with hA_def
  set B := Real.exp (-(x / 2)) with hB_def
  have hA : 0 < A := Real.exp_pos _
  have hB : 0 < B := Real.exp_pos _
  have hAB : A * B = 1 := by rw [hA_def, hB_def, ← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hAA : 1 + x ≤ A * A := by
    rw [hA_def, ← Real.exp_add, show x / 2 + x / 2 = x by ring]
    linarith [Real.add_one_le_exp x]
  have hBA : B * (1 + x) ≤ A := by
    have := mul_le_mul_of_nonneg_left hAA (le_of_lt hB)
    nlinarith
  have hnorm : Real.sqrt (∑ i, (![x / 2, -(x / 2)] : Fin 2 → ℝ) i ^ 2) = x / s := by
    have hsum : ∑ i, (![x / 2, -(x / 2)] : Fin 2 → ℝ) i ^ 2 = x ^ 2 / 2 := by
      simp [Fin.sum_univ_two]; ring
    rw [hsum, Real.sqrt_div (sq_nonneg x), Real.sqrt_sq (le_of_lt hx)]
  have hp : ∑ i, softmax (fun _ : Fin 2 => (0 : ℝ)) i = 1 := softmax_sum_one _
  have hq : ∑ i, softmax (fun i => (fun _ : Fin 2 => (0 : ℝ)) i +
      (![x / 2, -(x / 2)] : Fin 2 → ℝ) i) i = 1 := softmax_sum_one _
  have hcoord := tv_ge_coord _ _ hp hq 0
  have hp0 : softmax (fun _ : Fin 2 => (0 : ℝ)) 0 = 1 / 2 := by
    simp [softmax]
  have hq0 : softmax (fun i => (fun _ : Fin 2 => (0 : ℝ)) i +
      (![x / 2, -(x / 2)] : Fin 2 → ℝ) i) 0 = A / (A + B) := by
    simp [softmax, Fin.sum_univ_two, hA_def, hB_def]
  rw [hp0, hq0] at hcoord
  rw [hnorm]
  have hApB : 0 < A + B := by linarith
  have hlow : x / (2 * (2 + x)) ≤ A / (A + B) - 1 / 2 := by
    have e0 : A / (A + B) - 1 / 2 = (A - B) / (2 * (A + B)) := by
      field_simp
      ring
    rw [e0, le_div_iff₀ (by positivity), div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
    nlinarith
  have hxs : x / s = x * s / 2 := by
    rw [div_eq_iff (ne_of_gt hs)]
    nlinarith
  have hmain : c * (x / s) < x / (2 * (2 + x)) := by
    rw [lt_div_iff₀ (by positivity), hxs]
    have hm := mul_lt_mul_of_pos_left hcx (by positivity : (0 : ℝ) < 2 * s * x)
    have hsx : s * s * x = 2 * x := by rw [hss]
    nlinarith
  linarith

/-- The set of valid softmax TV-Lipschitz constants (all vocabularies). -/
def TVConst (c : ℝ) : Prop :=
  ∀ (V : ℕ) [NeZero V] (z Δ : Fin V → ℝ),
    tv (softmax z) (softmax (fun i => z i + Δ i)) ≤ c * Real.sqrt (∑ i, Δ i ^ 2)

/-- **Upper == Lower for the curvature constant.** `1/(2√2)` is the least valid constant:
it is valid for every vocabulary, and every smaller constant fails on two tokens. -/
theorem softmax_tv_const_isLeast : IsLeast {c : ℝ | TVConst c} (1 / (2 * Real.sqrt 2)) := by
  refine ⟨?_, ?_⟩
  · intro V _ z Δ
    have h := softmax_tv_le_l2_div_two_sqrt_two z Δ
    calc tv (softmax z) (softmax (fun i => z i + Δ i))
        ≤ Real.sqrt (∑ i : Fin V, Δ i ^ 2) / (2 * Real.sqrt 2) := h
      _ = 1 / (2 * Real.sqrt 2) * Real.sqrt (∑ i, Δ i ^ 2) := by ring
  · intro c hc
    by_contra hlt
    obtain ⟨z, Δ, hw⟩ := softmax_tv_witness c (not_le.mp hlt)
    have := hc 2 z Δ
    linarith

/-- **Fix 3 (`spec_decode_projected_sync_lower_bound`).** If the draft runs the synchronized
projected skill `Δ_d` while the target runs `Δ_t`, the output is exactly the target and
`α ≥ 1 - ‖(z_t - z_d) + (Δ_t - Δ_d)‖₂ / (2 √2)`. -/
theorem spec_decode_projected_sync_lower_bound {V : ℕ} [NeZero V]
    (z_d z_t Δ_d Δ_t : Fin V → ℝ) :
    specMarginal (softmax (fun i => z_d i + Δ_d i)) (softmax (fun i => z_t i + Δ_t i)) =
      softmax (fun i => z_t i + Δ_t i) ∧
    1 - Real.sqrt (∑ i : Fin V, ((z_t i - z_d i) + (Δ_t i - Δ_d i)) ^ 2) / (2 * Real.sqrt 2) ≤
      acceptRate (softmax (fun i => z_d i + Δ_d i)) (softmax (fun i => z_t i + Δ_t i)) := by
  have ⟨hα, hmarg⟩ := spec_decode_exact_target_and_acceptance
    (softmax (fun i => z_d i + Δ_d i)) (softmax (fun i => z_t i + Δ_t i))
    (softmax_sum_one _) (softmax_sum_one _)
  refine ⟨hmarg, ?_⟩
  let diff : Fin V → ℝ := fun i => (z_t i - z_d i) + (Δ_t i - Δ_d i)
  have hshift : (fun i => (z_d i + Δ_d i) + diff i) = (fun i => z_t i + Δ_t i) := by
    funext i; dsimp [diff]; ring
  have htv := softmax_tv_le_l2_div_two_sqrt_two (fun i => z_d i + Δ_d i) diff
  rw [hshift] at htv
  linarith

/-- **Sharpness of Fix 3.** For every `c < 1/(2√2)` there is a draft/target pair whose
acceptance is strictly below `1 - c · ‖δ_res‖₂`: the sync bound cannot be improved by a
better constant. -/
theorem spec_decode_sync_bound_sharp (c : ℝ) (hc : c < 1 / (2 * Real.sqrt 2)) :
    ∃ z_d δ_res : Fin 2 → ℝ,
      acceptRate (softmax z_d) (softmax (fun i => z_d i + δ_res i)) <
        1 - c * Real.sqrt (∑ i, δ_res i ^ 2) := by
  obtain ⟨z, Δ, hw⟩ := softmax_tv_witness c hc
  refine ⟨z, Δ, ?_⟩
  rw [(spec_decode_exact_target_and_acceptance _ _ (softmax_sum_one _) (softmax_sum_one _)).1]
  linarith

theorem acceptRate_self {V : ℕ} (p : Fin V → ℝ) (h : ∑ i, p i = 1) : acceptRate p p = 1 := by
  unfold acceptRate
  simp only [min_self]
  exact h

/-! ## Part D — the un-synced collapse countermodel and the sync witnesses -/

/-- **Obstruction (`spec_decode_unsynced_collapse_witness`).** Base logits `z = (0, 4)`; the
target activates a fact/`SAFETY` shift `Δ = (8, 0)` the draft does not have. Acceptance falls
below `1/25`. -/
theorem spec_decode_unsynced_collapse_witness :
    let z : Fin 2 → ℝ := ![0, 4]
    let Δ : Fin 2 → ℝ := ![8, 0]
    acceptRate (softmax z) (softmax (fun i => z i + Δ i)) < 1 / 25 := by
  intro z Δ
  have he := Real.exp_one_gt_d9
  have he4 : 50 < Real.exp 4 := by
    have h1 : (2.7 : ℝ) < Real.exp 1 := by linarith
    have hpow : (2.7 : ℝ) ^ 4 < Real.exp 1 ^ 4 := by gcongr
    rw [← Real.exp_nat_mul] at hpow
    have h4 : (4 : ℕ) * (1 : ℝ) = 4 := by norm_num
    rw [h4] at hpow
    norm_num at hpow
    linarith
  have hpd0 : softmax z 0 < 1 / 50 := by
    simp only [softmax, z, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
      Real.exp_zero]
    have hden : 0 < 1 + Real.exp 4 := by linarith
    rw [div_lt_iff₀ hden]
    linarith
  have hpt1 : softmax (fun i => z i + Δ i) 1 < 1 / 50 := by
    simp only [softmax, z, Δ, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
      zero_add, add_zero]
    have he8 : Real.exp 8 = Real.exp 4 * Real.exp 4 := by rw [← Real.exp_add]; norm_num
    have hden : 0 < Real.exp 8 + Real.exp 4 := by positivity
    rw [div_lt_iff₀ hden, he8]
    nlinarith
  unfold acceptRate
  rw [Fin.sum_univ_two]
  have hm0 : min (softmax z 0) (softmax (fun i => z i + Δ i) 0) ≤ softmax z 0 := min_le_left _ _
  have hm1 : min (softmax z 1) (softmax (fun i => z i + Δ i) 1) ≤
      softmax (fun i => z i + Δ i) 1 := min_le_right _ _
  linarith

/-- **Obstruction family (unbounded collapse).** For every `ε > 0` there is a two-token
base and an un-synced target-only skill shift with acceptance below `ε`. No positive
acceptance floor survives naive drop-in. -/
theorem spec_decode_unsynced_collapse_unbounded (ε : ℝ) (hε : 0 < ε) :
    ∃ z Δ : Fin 2 → ℝ, acceptRate (softmax z) (softmax (fun i => z i + Δ i)) < ε := by
  set s := 2 / ε with hs_def
  have hs : 0 < s := div_pos (by norm_num) hε
  set E := Real.exp s with hE_def
  have hE : 0 < E := Real.exp_pos s
  have hEs : 1 + s ≤ E := by linarith [Real.add_one_le_exp s]
  refine ⟨![0, s], ![2 * s, 0], ?_⟩
  have hshift : (fun i => (![0, s] : Fin 2 → ℝ) i + (![2 * s, 0] : Fin 2 → ℝ) i) =
      ![2 * s, s] := by
    funext i; fin_cases i <;> simp
  rw [hshift]
  have hp0 : softmax (![0, s] : Fin 2 → ℝ) 0 = 1 / (1 + E) := softmax_two_zero s
  have hq1 : softmax (![2 * s, s] : Fin 2 → ℝ) 1 = 1 / (1 + E) := by
    simp only [softmax, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    rw [two_mul, Real.exp_add, div_eq_div_iff (by positivity) (by positivity)]
    ring
  unfold acceptRate
  rw [Fin.sum_univ_two]
  have hm0 := min_le_left (softmax (![0, s] : Fin 2 → ℝ) 0) (softmax (![2 * s, s] : Fin 2 → ℝ) 0)
  have hm1 := min_le_right (softmax (![0, s] : Fin 2 → ℝ) 1) (softmax (![2 * s, s] : Fin 2 → ℝ) 1)
  have hsum : 1 / (1 + E) + 1 / (1 + E) < ε := by
    rw [← add_div, div_lt_iff₀ (by positivity)]
    have hes : ε * s = 2 := by rw [hs_def]; field_simp
    nlinarith
  linarith [hm0, hm1, hp0, hq1, hsum]

/-- Sync witness A (Track-B seed): 3 tokens, residual `1/4`, lossless and `α > 9/10`. -/
theorem spec_decode_sync_witness_a :
    let z : Fin 3 → ℝ := fun _ => 0
    let Δ_t : Fin 3 → ℝ := ![1, -1 / 2, 0]
    let Δ_d : Fin 3 → ℝ := ![3 / 4, -1 / 2, 0]
    specMarginal (softmax (fun i => z i + Δ_d i)) (softmax (fun i => z i + Δ_t i)) =
      softmax (fun i => z i + Δ_t i) ∧
    (9 / 10 : ℝ) < acceptRate (softmax (fun i => z i + Δ_d i)) (softmax (fun i => z i + Δ_t i)) := by
  intro z Δ_t Δ_d
  have ⟨hmarg, hlb⟩ := spec_decode_projected_sync_lower_bound z z Δ_d Δ_t
  refine ⟨hmarg, ?_⟩
  have hsum : ∑ i : Fin 3, ((z i - z i) + (Δ_t i - Δ_d i)) ^ 2 = 1 / 16 := by
    simp [z, Δ_t, Δ_d, Fin.sum_univ_three]
    norm_num
  rw [hsum] at hlb
  have hsqrt16 : Real.sqrt (1 / 16 : ℝ) = 1 / 4 := by
    rw [show (1 / 16 : ℝ) = (1 / 4) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  rw [hsqrt16] at hlb
  have hfrac : (1 / 4 : ℝ) / (2 * Real.sqrt 2) < 1 / 10 := by
    have hden : 0 < 2 * Real.sqrt 2 := by positivity
    rw [div_lt_iff₀ hden]
    have hs2' : (1.4 : ℝ) < Real.sqrt 2 := by
      rw [Real.lt_sqrt (by norm_num)]; norm_num
    linarith
  linarith

/-- Sync witness B: on the very collapse instance (`z = (0, 4)`, `Δ = (8, 0)`), syncing the
skill into the draft restores lossless decoding with acceptance exactly `1`. -/
theorem spec_decode_sync_witness_b :
    let z : Fin 2 → ℝ := ![0, 4]
    let Δ : Fin 2 → ℝ := ![8, 0]
    specMarginal (softmax (fun i => z i + Δ i)) (softmax (fun i => z i + Δ i)) =
      softmax (fun i => z i + Δ i) ∧
    acceptRate (softmax (fun i => z i + Δ i)) (softmax (fun i => z i + Δ i)) = 1 := by
  intro z Δ
  exact ⟨(spec_decode_exact_target_and_acceptance _ _ (softmax_sum_one _)
    (softmax_sum_one _)).2, acceptRate_self _ (softmax_sum_one _)⟩

/-! ## Part E — `k!` order invariance and frozen base for the synchronized draft skill -/

/-- `k!` invariance: the synchronized draft delta is the sum of the enrolled skills'
projected deltas, so every enrollment order gives the same draft logits. -/
theorem draft_sync_kfact_invariant {V : ℕ} (l l' : List (Fin V → ℝ)) (h : l.Perm l') :
    l.sum = l'.sum :=
  h.sum_eq

/-- `k!` invariance carries to the acceptance rate. -/
theorem draft_sync_kfact_acceptance {V : ℕ} (z_d p_t : Fin V → ℝ) (l l' : List (Fin V → ℝ))
    (h : l.Perm l') :
    acceptRate (softmax (fun i => z_d i + l.sum i)) p_t =
      acceptRate (softmax (fun i => z_d i + l'.sum i)) p_t := by
  rw [draft_sync_kfact_invariant l l' h]

/-- Frozen base: excising a synchronized draft skill restores the base draft logits exactly. -/
theorem draft_excise_restores_base {V : ℕ} (z_d Δ : Fin V → ℝ) :
    (fun i => (z_d i + Δ i) - Δ i) = z_d := by
  funext i; ring

end JubileeV9.M17

/-! ## Axiom audit -/
#print axioms JubileeV9.M17.spec_decode_exact_target_and_acceptance
#print axioms JubileeV9.M17.lossless_kernel_acceptance_le
#print axioms JubileeV9.M17.lossless_wrt_verify_kernel
#print axioms JubileeV9.M17.safety_dominance_draft_agnostic
#print axioms JubileeV9.M17.verify_width_sync_lower_bound
#print axioms JubileeV9.M17.acceptance_ge_exp_neg_osc
#print axioms JubileeV9.M17.acceptance_scaled_attained
#print axioms JubileeV9.M17.acceptance_exp_neg_osc_sharp
#print axioms JubileeV9.M17.softmax_tv_le_l2_div_two_sqrt_two
#print axioms JubileeV9.M17.softmax_tv_const_isLeast
#print axioms JubileeV9.M17.spec_decode_projected_sync_lower_bound
#print axioms JubileeV9.M17.spec_decode_sync_bound_sharp
#print axioms JubileeV9.M17.spec_decode_unsynced_collapse_witness
#print axioms JubileeV9.M17.spec_decode_unsynced_collapse_unbounded
#print axioms JubileeV9.M17.spec_decode_sync_witness_a
#print axioms JubileeV9.M17.spec_decode_sync_witness_b
#print axioms JubileeV9.M17.draft_sync_kfact_acceptance
