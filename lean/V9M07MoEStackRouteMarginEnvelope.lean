import Mathlib.Analysis.Normed.Group.Real
import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.Abel
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# V9-M07 — Sparse-MoE top-k gate flips, multi-layer stack margin envelope, stateless router algebra

Jubilee AI v9.0 (Operation Frontier Drop-In), Stage-2 miner `V9-M07`, Domain F2.
Fuses Claude Stage-1 F2-B01 / F2-B03 / F2-B09 with Track-B Stage-1 F2-B01 / F2-B03.

Lean 4.36.0 + targeted Mathlib imports, `autoImplicit false`, `-DwarningAsError=true`.
Self-contained: no Jubilee module is imported. No proof holes, no custom axioms, no
kernel-bypassing evaluation.

## Part A — discontinuity and sharpness (F2-B01)
* `gate_flip_discontinuity`, `gate_flip_not_lipschitz`, `rounding_flip_without_delta` (countermodels).
* `topk_margin_stable` (fix), `topk_margin_sharp` + `topk_margin_iff` (Upper == Lower: `2e < m`).

## Part B — multi-layer stack and rounding route invariance (F2-B03, F2-B09)
* `strict_topset_unique`, `computed_route_stable`, `router_rounding_margin` (fix, single layer).
* `delta_only_margin_insufficient`: a delta-only margin `2 e_δ` is wrong once rounding is present.
* `upE`, `residual_step_bound`, `stream_tube_bound`: the V6-M17 residual envelope (restated here).
* `moe_stack_route_invariance`, `moe_stack_hot_cold_route_equal`: if every layer gap exceeds
  `2 (G_l · upE_l + e_round_l)`, the hot route under any reduction order equals the cold route
  under any reduction order, at every layer. `stack_layer_margin_iff`: per-layer sharpness.
* `shared_expert_flips_next_router`: a delta that never touches its own router flips the next one.

## Part C — shared-residual SAFETY and stateless router bias (F2-B03)
* `per_expert_safety_bypass`, `per_expert_safety_iff` (per-expert SAFETY is safe iff it guards
  every expert), `bias_drift_breaks_excision`, `bias_history_independent_iff` (online bias
  updates are history-independent iff the step size is `0`).
* `shared_residual_safety_dominance`, `stateless_bias_hot_eq_cold` (fix).

Scope (Proverbs 30): real-arithmetic models. IEEE rounding is modelled only as an adversarial
perturbation bounded by `e_round`; that the bound holds for a given kernel is NOT proved here.
-/

set_option autoImplicit false

namespace V9M07

noncomputable section

/-! ## Part 0 — primitives -/

/-- Every selected expert beats every unselected expert by more than `m`. -/
def Separated {n : ℕ} (S : Finset (Fin n)) (g : Fin n → ℝ) (m : ℝ) : Prop :=
  ∀ i ∈ S, ∀ j ∉ S, m < g i - g j

/-- Top-1 index of a two-expert router (ties go to expert 0). -/
def top1Idx (g : Fin 2 → ℝ) : Fin 2 := if g 1 ≤ g 0 then 0 else 1

/-- Top-1 two-expert MoE output with expert outputs `E`. -/
def moe1 (g E : Fin 2 → ℝ) : ℝ := E (top1Idx g)

/-- Two-expert top-1 MoE layer driven by a router `r` on a scalar stream. -/
def moeTop1 (r : ℝ → Fin 2 → ℝ) (e0 e1 : ℝ) (x : ℝ) : ℝ :=
  if r x 1 ≤ r x 0 then e0 else e1

/-! ## Part A — gate-flip discontinuity and margin sharpness (F2-B01) -/

/-- **Countermodel (F2-B01).** For every `η > 0` a router perturbation of size `η` moves the MoE
output by `10`: the routed layer is discontinuous near a tie. -/
theorem gate_flip_discontinuity (η : ℝ) (hη : 0 < η) :
    (∀ i, |(![0, η] : Fin 2 → ℝ) i| ≤ η) ∧
    moe1 ![1, 1 - η / 2] ![0, 10] = 0 ∧
    moe1 (fun i => (![1, 1 - η / 2] : Fin 2 → ℝ) i + (![0, η] : Fin 2 → ℝ) i) ![0, 10] = 10 := by
  refine ⟨?_, ?_, ?_⟩
  · intro i
    fin_cases i <;> simp [abs_of_pos hη, hη.le]
  · unfold moe1 top1Idx
    split_ifs with hc
    · simp
    · exfalso
      apply hc
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
      linarith
  · unfold moe1 top1Idx
    split_ifs with hc
    · exfalso
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at hc
      linarith
    · simp

/-- **Countermodel (F2-B01, Track-B).** A top-1 MoE layer with distinct expert outputs has no finite
global Lipschitz constant, even with the 1-Lipschitz linear router `x ↦ (x, 0)`. -/
theorem gate_flip_not_lipschitz (e0 e1 : ℝ) (hne : e0 ≠ e1) :
    let r : ℝ → Fin 2 → ℝ := fun x => ![x, 0]
    ¬ ∃ L : ℝ, 0 ≤ L ∧ ∀ x y : ℝ, |moeTop1 r e0 e1 x - moeTop1 r e0 e1 y| ≤ L * |x - y| := by
  intro r
  rintro ⟨L, hL, hLip⟩
  have hdiff : 0 < |e0 - e1| := abs_pos.mpr (sub_ne_zero.mpr hne)
  have hden : 0 < 2 * (L + 1) := by linarith
  let y : ℝ := -(|e0 - e1| / (2 * (L + 1)))
  have hy_neg : y < 0 := neg_lt_zero.mpr (div_pos hdiff hden)
  have h0 : moeTop1 r e0 e1 0 = e0 := by
    simp [moeTop1, r]
  have hy : moeTop1 r e0 e1 y = e1 := by
    have hnot : ¬ (0 : ℝ) ≤ y := not_le.mpr hy_neg
    simp [moeTop1, r, hnot]
  have hbound := hLip 0 y
  rw [h0, hy, zero_sub, abs_neg] at hbound
  have habsy : |y| = |e0 - e1| / (2 * (L + 1)) := by
    dsimp [y]
    rw [abs_neg, abs_of_pos (div_pos hdiff hden)]
  rw [habsy] at hbound
  have hmul : |e0 - e1| * (2 * (L + 1)) ≤ L * |e0 - e1| := by
    have h1 := mul_le_mul_of_nonneg_right hbound hden.le
    have h2 : L * (|e0 - e1| / (2 * (L + 1))) * (2 * (L + 1)) = L * |e0 - e1| := by
      field_simp [hden.ne']
    linarith
  nlinarith

/-- **Countermodel (F2-B09).** With NO Jubilee delta at all, two reduction orders whose logits are
each within `e_round` of the same exact logits pick different experts. -/
theorem rounding_flip_without_delta (eR : ℝ) (he : 0 < eR) :
    ∃ g gh1 gh2 : Fin 2 → ℝ, (∀ i, |gh1 i - g i| ≤ eR) ∧ (∀ i, |gh2 i - g i| ≤ eR) ∧
      top1Idx gh1 ≠ top1Idx gh2 := by
  refine ⟨![0, 0], ![eR, 0], ![0, eR], ?_, ?_, ?_⟩
  · intro i
    fin_cases i <;> simp [abs_of_pos he, he.le]
  · intro i
    fin_cases i <;> simp [abs_of_pos he, he.le]
  · have h1 : top1Idx ![eR, 0] = 0 := by
      have hc : (![eR, 0] : Fin 2 → ℝ) 1 ≤ ![eR, 0] 0 := by
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
        linarith
      unfold top1Idx; split_ifs <;> rfl
    have h2 : top1Idx ![0, eR] = 1 := by
      have hc : ¬ ((![0, eR] : Fin 2 → ℝ) 1 ≤ ![0, eR] 0) := by
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
        linarith
      unfold top1Idx; split_ifs with hs; exacts [absurd hs hc, rfl]
    rw [h1, h2]
    decide

/-- **Fix (F2-B01): gate-margin stability.** If the selected set beats every other expert by more
than `2e` and every logit moves by at most `e`, the selected set is unchanged. -/
theorem topk_margin_stable {n : ℕ} (S : Finset (Fin n)) (g d : Fin n → ℝ) (e : ℝ)
    (hsep : Separated S g (2 * e)) (hd : ∀ i, |d i| ≤ e) :
    Separated S (fun i => g i + d i) 0 := by
  intro i hi j hj
  have h1 := hsep i hi j hj
  have hi' := abs_le.mp (hd i)
  have hj' := abs_le.mp (hd j)
  show (0 : ℝ) < g i + d i - (g j + d j)
  linarith [hi'.1, hj'.2]

/-- **Sharpness (F2-B01).** A gap of exactly `2e` is not enough: some perturbation with `|d| ≤ e`
creates a tie, so the selected set is no longer strictly on top. -/
theorem topk_margin_sharp (e : ℝ) (he : 0 < e) :
    ∃ g d : Fin 2 → ℝ, (∀ i, |d i| ≤ e) ∧ g 0 - g 1 = 2 * e ∧
      ¬ Separated {0} (fun i => g i + d i) 0 := by
  refine ⟨![2 * e, 0], ![-e, e], ?_, ?_, ?_⟩
  · intro i
    fin_cases i <;> simp [abs_of_pos he]
  · simp
  · intro h
    have h2 := h 0 (by simp) 1 (by simp)
    norm_num at h2
    linarith

/-- **Upper == Lower (F2-B01).** Over all two-expert routers with gap `m` and all perturbations of
size `≤ e`, the route is always kept iff `2e < m`. -/
theorem topk_margin_iff (m e : ℝ) (he : 0 ≤ e) :
    (∀ g d : Fin 2 → ℝ, g 0 - g 1 = m → (∀ i, |d i| ≤ e) → g 1 + d 1 < g 0 + d 0) ↔
      2 * e < m := by
  constructor
  · intro h
    have key := h ![m, 0] ![-e, e] (by simp)
      (by intro i; fin_cases i <;> simp [abs_of_nonneg he])
    norm_num at key
    linarith
  · intro hm g d hg hd
    have h0 := abs_le.mp (hd 0)
    have h1 := abs_le.mp (hd 1)
    linarith [h0.1, h1.2]

/-- Witness 1 for `topk_margin_stable`: gap `3 > 2·1`, perturbation `(-1, 1)`. -/
theorem topk_margin_witness_a :
    Separated ({0} : Finset (Fin 2))
      (fun i => (![5, 2] : Fin 2 → ℝ) i + (![-1, 1] : Fin 2 → ℝ) i) 0 := by
  refine topk_margin_stable {0} ![5, 2] ![-1, 1] 1 ?_ ?_
  · intro i hi j hj
    rw [Finset.mem_singleton] at hi
    subst hi
    fin_cases j
    · simp at hj
    · norm_num
  · intro i
    fin_cases i <;> simp

/-- Witness 2 for `topk_margin_stable`: a top-2 set `{0, 1}` among 3 experts. -/
theorem topk_margin_witness_b :
    Separated ({0, 1} : Finset (Fin 3))
      (fun i => (![9, 8, 1] : Fin 3 → ℝ) i + (![-2, -2, 2] : Fin 3 → ℝ) i) 0 := by
  refine topk_margin_stable {0, 1} ![9, 8, 1] ![-2, -2, 2] 2 ?_ ?_
  · intro i hi j hj
    fin_cases i <;> fin_cases j <;> simp at hi hj <;> norm_num
  · intro i
    fin_cases i <;> simp
/-! ## Part B — multi-layer stack and rounding route invariance (F2-B03, F2-B09) -/

/-- A strict top set is unique among sets of the same size: the route is a function of the logits
once no boundary tie exists. -/
theorem strict_topset_unique {n : ℕ} (S T : Finset (Fin n)) (g : Fin n → ℝ)
    (hS : Separated S g 0) (hT : Separated T g 0) (hcard : S.card = T.card) : S = T := by
  have hTS : ∀ i ∈ S, i ∉ T → T ⊆ S := by
    intro i hiS hiT j hjT
    by_contra hjS
    have h1 := hS i hiS j hjS
    have h2 := hT j hjT i hiT
    linarith
  have hST : S ⊆ T := by
    intro i hiS
    by_contra hiT
    have hsub := hTS i hiS hiT
    have heq : T = S := Finset.eq_of_subset_of_card_le hsub (le_of_eq hcard)
    rw [heq] at hiT
    exact hiT hiS
  exact Finset.eq_of_subset_of_card_le hST (le_of_eq hcard.symm)

/-- Computed logits within `e` of exact logits with gap `> 2e` keep the exact top set. -/
theorem computed_route_stable {n : ℕ} (S : Finset (Fin n)) (g gh : Fin n → ℝ) (e : ℝ)
    (hsep : Separated S g (2 * e)) (hclose : ∀ i, |gh i - g i| ≤ e) : Separated S gh 0 := by
  have key := topk_margin_stable S g (fun i => gh i - g i) e hsep hclose
  intro i hi j hj
  have h : (0 : ℝ) < g i + (gh i - g i) - (g j + (gh j - g j)) := key i hi j hj
  linarith

/-- **Fix (F2-B09): router rounding margin.** If the exact cold gap exceeds `2 (e_δ + e_round)`,
any two computed logit vectors within `e_δ + e_round` of it (hot or cold, `B = 1` or `B = 16`, any
reduction order) have the same strict top set, and it is the exact cold top set. -/
theorem router_rounding_margin {n : ℕ} (S T₁ T₂ : Finset (Fin n)) (g gh₁ gh₂ : Fin n → ℝ)
    (eδ eR : ℝ) (hgap : Separated S g (2 * (eδ + eR)))
    (h₁ : ∀ i, |gh₁ i - g i| ≤ eδ + eR) (h₂ : ∀ i, |gh₂ i - g i| ≤ eδ + eR)
    (hT₁ : Separated T₁ gh₁ 0) (hT₂ : Separated T₂ gh₂ 0)
    (hc₁ : T₁.card = S.card) (hc₂ : T₂.card = S.card) :
    T₁ = S ∧ T₂ = S ∧ T₁ = T₂ := by
  have e1 := strict_topset_unique T₁ S gh₁ hT₁ (computed_route_stable S g gh₁ _ hgap h₁) hc₁
  have e2 := strict_topset_unique T₂ S gh₂ hT₂ (computed_route_stable S g gh₂ _ hgap h₂) hc₂
  exact ⟨e1, e2, e1.trans e2.symm⟩

/-- **Countermodel (F2-B09).** Certifying with the delta term alone is wrong: a gap above `2 e_δ`
(but not above `2 (e_δ + e_round)`) is broken by a delta of size `e_δ` plus rounding `e_round`. -/
theorem delta_only_margin_insufficient (eδ eR : ℝ) (hR : 0 < eR) :
    ∃ g dδ dR : Fin 2 → ℝ, Separated {0} g (2 * eδ) ∧ (∀ i, |dδ i| ≤ |eδ|) ∧
      (∀ i, |dR i| ≤ eR) ∧ ¬ Separated {0} (fun i => g i + dδ i + dR i) 0 := by
  refine ⟨![2 * eδ + 2 * eR, 0], ![-eδ, eδ], ![-eR, eR], ?_, ?_, ?_, ?_⟩
  · intro i hi j hj
    rw [Finset.mem_singleton] at hi
    subst hi
    fin_cases j
    · simp at hj
    · norm_num
      linarith
  · intro i
    fin_cases i <;> simp
  · intro i
    fin_cases i <;> simp [abs_of_pos hR]
  · intro h
    have h2 := h 0 (by simp) 1 (by simp)
    norm_num at h2
    linarith

/-- Witness 1 for `router_rounding_margin` (single layer, top-1): every reduction order whose
logits stay within `e_δ + e_round = 1/10 + 1/5` of `(1, 0)` routes to expert 0. -/
theorem router_rounding_witness_a :
    ∀ gh : Fin 2 → ℝ, (∀ i, |gh i - (![1, 0] : Fin 2 → ℝ) i| ≤ 1 / 10 + 1 / 5) →
      top1Idx gh = 0 := by
  intro gh hgh
  have hsep : Separated ({0} : Finset (Fin 2)) ![1, 0] (2 * (1 / 10 + 1 / 5)) := by
    intro i hi j hj
    rw [Finset.mem_singleton] at hi
    subst hi
    fin_cases j
    · simp at hj
    · norm_num
  have key := computed_route_stable {0} ![1, 0] gh _ hsep hgh
  have h01 := key 0 (by simp) 1 (by simp)
  have hc : gh 1 ≤ gh 0 := by linarith
  unfold top1Idx; split_ifs <;> rfl

/-- Witness 2 for `router_rounding_margin` (top-2 of 4 experts): any two reduction orders within
`3/4` of the logits `(4, 3, 1, 0)` select the same strict top-2 set, namely `{0, 1}`. -/
theorem router_rounding_witness_b :
    ∀ (gh₁ gh₂ : Fin 4 → ℝ) (T₁ T₂ : Finset (Fin 4)),
      (∀ i, |gh₁ i - (![4, 3, 1, 0] : Fin 4 → ℝ) i| ≤ 1 / 4 + 1 / 2) →
      (∀ i, |gh₂ i - (![4, 3, 1, 0] : Fin 4 → ℝ) i| ≤ 1 / 4 + 1 / 2) →
      Separated T₁ gh₁ 0 → Separated T₂ gh₂ 0 → T₁.card = 2 → T₂.card = 2 →
      T₁ = {0, 1} ∧ T₂ = {0, 1} ∧ T₁ = T₂ := by
  intro gh₁ gh₂ T₁ T₂ h₁ h₂ hT₁ hT₂ hc₁ hc₂
  have hcS : ({0, 1} : Finset (Fin 4)).card = 2 := by decide
  refine router_rounding_margin {0, 1} T₁ T₂ ![4, 3, 1, 0] gh₁ gh₂ (1 / 4) (1 / 2) ?_ h₁ h₂
    hT₁ hT₂ (hc₁.trans hcS.symm) (hc₂.trans hcS.symm)
  intro i hi j hj
  fin_cases i <;> fin_cases j <;> simp at hi hj <;> norm_num

/-- V6-M17 residual upper envelope (restated, self-contained). -/
def upE (L δ : ℕ → ℝ) (u0 : ℝ) : ℕ → ℝ
  | 0 => u0
  | n + 1 => (1 + L n) * upE L δ u0 n + δ n

/-- One residual block `x ↦ x + f x` with an `L`-Lipschitz branch and a deposit `d` of size `≤ δ`
grows the hot/cold gap by at most `(1 + L) · gap + δ`. -/
theorem residual_step_bound {E : Type*} [SeminormedAddCommGroup E] (f : E → E) (L δ : ℝ)
    (u v d : E) (hf : ‖f v - f u‖ ≤ L * ‖v - u‖) (hd : ‖d‖ ≤ δ) :
    ‖(v + f v + d) - (u + f u)‖ ≤ (1 + L) * ‖v - u‖ + δ := by
  have h : (v + f v + d) - (u + f u) = (v - u) + (f v - f u) + d := by abel
  rw [h]
  calc ‖(v - u) + (f v - f u) + d‖ ≤ ‖(v - u) + (f v - f u)‖ + ‖d‖ := norm_add_le _ _
    _ ≤ ‖v - u‖ + ‖f v - f u‖ + ‖d‖ := by linarith [norm_add_le (v - u) (f v - f u)]
    _ ≤ (1 + L) * ‖v - u‖ + δ := by linarith

/-- The hot/cold stream gap stays inside the V6-M17 tube `upE` at every depth. -/
theorem stream_tube_bound {E : Type*} [SeminormedAddCommGroup E] (L δ : ℕ → ℝ) (u0 : ℝ)
    (x y : ℕ → E) (hL : ∀ n, 0 ≤ L n) (h0 : ‖y 0 - x 0‖ ≤ u0)
    (hstep : ∀ n, ‖y (n + 1) - x (n + 1)‖ ≤ (1 + L n) * ‖y n - x n‖ + δ n) :
    ∀ n, ‖y n - x n‖ ≤ upE L δ u0 n
  | 0 => h0
  | n + 1 => by
      have ih := stream_tube_bound L δ u0 x y hL h0 hstep n
      have h1 : 0 ≤ 1 + L n := by linarith [hL n]
      have h2 := mul_le_mul_of_nonneg_left ih h1
      calc ‖y (n + 1) - x (n + 1)‖ ≤ (1 + L n) * ‖y n - x n‖ + δ n := hstep n
        _ ≤ (1 + L n) * upE L δ u0 n + δ n := by linarith
        _ = upE L δ u0 (n + 1) := rfl

/-- **Fix (F2-B03 + F2-B09): multi-layer route invariance.** Cold stream `x`, hot stream `y` (with
Jubilee deposits), router `r l` that is `G l`-Lipschitz in the stream, computed hot logits `gh l`
within `e_round l` of exact ones. If every layer gap satisfies
`gap_l > 2 (G_l · upE_l + e_round_l)`, the computed hot route equals the cold route at every
layer of the stack. -/
theorem moe_stack_route_invariance {E : Type*} [SeminormedAddCommGroup E] {n : ℕ}
    (r : ℕ → E → Fin n → ℝ) (S : ℕ → Finset (Fin n)) (G Lc δ eR : ℕ → ℝ) (u0 : ℝ)
    (x y : ℕ → E) (gh : ℕ → Fin n → ℝ) (depth : ℕ)
    (hG : ∀ l, 0 ≤ G l) (hLc : ∀ l, 0 ≤ Lc l)
    (hlip : ∀ l i u v, |r l v i - r l u i| ≤ G l * ‖v - u‖)
    (h0 : ‖y 0 - x 0‖ ≤ u0)
    (hstep : ∀ l, ‖y (l + 1) - x (l + 1)‖ ≤ (1 + Lc l) * ‖y l - x l‖ + δ l)
    (hround : ∀ l < depth, ∀ i, |gh l i - r l (y l) i| ≤ eR l)
    (hgap : ∀ l < depth, Separated (S l) (r l (x l)) (2 * (G l * upE Lc δ u0 l + eR l))) :
    ∀ l < depth, Separated (S l) (gh l) 0 := by
  intro l hl
  apply computed_route_stable (S l) (r l (x l)) (gh l) (G l * upE Lc δ u0 l + eR l) (hgap l hl)
  intro i
  have htube := stream_tube_bound Lc δ u0 x y hLc h0 hstep l
  have h1 := hlip l i (x l) (y l)
  have h2 := hround l hl i
  have h3 : G l * ‖y l - x l‖ ≤ G l * upE Lc δ u0 l := mul_le_mul_of_nonneg_left htube (hG l)
  have h4 : |gh l i - r l (x l) i| ≤ |gh l i - r l (y l) i| + |r l (y l) i - r l (x l) i| := by
    have h5 : gh l i - r l (x l) i = (gh l i - r l (y l) i) + (r l (y l) i - r l (x l) i) := by
      ring
    rw [h5]
    exact abs_add_le _ _
  linarith
/-- **Fix (F2-B03 + F2-B09): hot route == cold route, any reduction order, every layer.** Under the
certificate of `moe_stack_route_invariance`, the strict top set of the hot computed logits and the
strict top set of the cold computed logits (each under its own reduction order) are equal to each
other and to the exact cold route. -/
theorem moe_stack_hot_cold_route_equal {E : Type*} [SeminormedAddCommGroup E] {n : ℕ}
    (r : ℕ → E → Fin n → ℝ) (S : ℕ → Finset (Fin n)) (G Lc δ eR : ℕ → ℝ) (u0 : ℝ)
    (x y : ℕ → E) (ghHot ghCold : ℕ → Fin n → ℝ) (THot TCold : ℕ → Finset (Fin n))
    (depth : ℕ) (hG : ∀ l, 0 ≤ G l) (hLc : ∀ l, 0 ≤ Lc l)
    (hlip : ∀ l i u v, |r l v i - r l u i| ≤ G l * ‖v - u‖)
    (h0 : ‖y 0 - x 0‖ ≤ u0)
    (hstep : ∀ l, ‖y (l + 1) - x (l + 1)‖ ≤ (1 + Lc l) * ‖y l - x l‖ + δ l)
    (hroundHot : ∀ l < depth, ∀ i, |ghHot l i - r l (y l) i| ≤ eR l)
    (hroundCold : ∀ l < depth, ∀ i, |ghCold l i - r l (x l) i| ≤ eR l)
    (hgap : ∀ l < depth, Separated (S l) (r l (x l)) (2 * (G l * upE Lc δ u0 l + eR l)))
    (hTHot : ∀ l < depth, Separated (THot l) (ghHot l) 0)
    (hTCold : ∀ l < depth, Separated (TCold l) (ghCold l) 0)
    (hcH : ∀ l < depth, (THot l).card = (S l).card)
    (hcC : ∀ l < depth, (TCold l).card = (S l).card) :
    ∀ l < depth, THot l = S l ∧ TCold l = S l ∧ THot l = TCold l := by
  intro l hl
  have hH := moe_stack_route_invariance r S G Lc δ eR u0 x y ghHot depth hG hLc hlip h0 hstep
    hroundHot hgap l hl
  have hC : Separated (S l) (ghCold l) 0 := by
    apply computed_route_stable (S l) (r l (x l)) (ghCold l) (G l * upE Lc δ u0 l + eR l)
      (hgap l hl)
    intro i
    have htube := stream_tube_bound Lc δ u0 x y hLc h0 hstep l
    have hnn : 0 ≤ G l * upE Lc δ u0 l :=
      le_trans (mul_nonneg (hG l) (norm_nonneg (y l - x l)))
        (mul_le_mul_of_nonneg_left htube (hG l))
    linarith [hroundCold l hl i]
  have e1 := strict_topset_unique (THot l) (S l) (ghHot l) (hTHot l hl) hH (hcH l hl)
  have e2 := strict_topset_unique (TCold l) (S l) (ghCold l) (hTCold l hl) hC (hcC l hl)
  exact ⟨e1, e2, e1.trans e2.symm⟩

/-- **Sharpness per layer (Upper == Lower).** With delta part `e_δ ≥ 0` and rounding part
`e_round ≥ 0`, the layer route is kept for every admissible perturbation iff
`2 (e_δ + e_round) < gap`. -/
theorem stack_layer_margin_iff (eδ eR m : ℝ) (hδ : 0 ≤ eδ) (hR : 0 ≤ eR) :
    (∀ g d : Fin 2 → ℝ, g 0 - g 1 = m → (∀ i, |d i| ≤ eδ + eR) → g 1 + d 1 < g 0 + d 0) ↔
      2 * (eδ + eR) < m :=
  topk_margin_iff m (eδ + eR) (by linarith)

/-- Layer 1 of a toy MoE stack: residual + shared expert `x ↦ x` + Jubilee delta `δ`. -/
def layer1 (δ x : ℝ) : ℝ := x + x + δ

/-- **Countermodel (F2-B03).** A delta placed only on layer 1's shared-expert / post-router output
never touches layer 1's router, yet flips layer 2's router (scores `(h, 3)`): output `0 → 100`. -/
theorem shared_expert_flips_next_router :
    top1Idx ![layer1 0 1, 3] = 1 ∧ top1Idx ![layer1 2 1, 3] = 0 ∧
    moe1 ![layer1 0 1, 3] ![100, 0] = 0 ∧ moe1 ![layer1 2 1, 3] ![100, 0] = 100 := by
  norm_num [top1Idx, moe1, layer1]

/-- Router of stack witness 1: expert 0 reads the stream, expert 1 is the constant `0`. -/
def rA : ℕ → ℝ → Fin 2 → ℝ := fun _ u => ![u, 0]

/-- Router of stack witness 2: three experts, scores `(2u, u + 1, 0)`. -/
def rB : ℕ → ℝ → Fin 3 → ℝ := fun _ u => ![2 * u, u + 1, 0]

/-- Witness 1 for `moe_stack_route_invariance`: a 2-layer stack, cold stream `1`, hot stream
`11/10` (deposit `1/10` at layer 0), `G = 1`, `e_round = 1/5`. EVERY reduction order within
`1/5` of the hot logits keeps expert 0 at both layers. -/
theorem moe_stack_witness_a :
    ∀ gh : ℕ → Fin 2 → ℝ, (∀ l < 2, ∀ i, |gh l i - rA l (11 / 10) i| ≤ 1 / 5) →
      ∀ l < 2, Separated ({0} : Finset (Fin 2)) (gh l) 0 := by
  intro gh hgh
  refine moe_stack_route_invariance (E := ℝ) rA (fun _ => {0}) (fun _ => 1) (fun _ => 0)
    (fun _ => 0) (fun _ => 1 / 5) (1 / 10) (fun _ => 1) (fun _ => 11 / 10) gh 2
    (fun _ => by norm_num) (fun _ => le_refl 0) ?_ ?_ ?_ (fun l hl i => hgh l hl i) ?_
  · intro l i u v
    rw [Real.norm_eq_abs]
    fin_cases i
    · show |v - u| ≤ 1 * |v - u|
      linarith [abs_nonneg (v - u)]
    · show |(0 : ℝ) - 0| ≤ 1 * |v - u|
      rw [sub_self, abs_zero]
      linarith [abs_nonneg (v - u)]
  · rw [Real.norm_eq_abs, abs_le]
    constructor <;> norm_num
  · intro l
    simp
  · intro l hl
    interval_cases l
    all_goals
      intro i hi j hj
      simp at hi
      subst hi
      fin_cases j
      · simp at hj
      · norm_num [rA, upE]

/-- Witness 2 for `moe_stack_route_invariance`: a 2-layer stack with expanding blocks (`L = 1`),
3 experts, top-2 set `{0, 1}`, `G = 2`, `e_round = 1/2`, cold stream `3`, hot stream `61/20`.
EVERY reduction order within `1/2` of the hot logits keeps `{0, 1}` at both layers. -/
theorem moe_stack_witness_b :
    ∀ gh : ℕ → Fin 3 → ℝ, (∀ l < 2, ∀ i, |gh l i - rB l (61 / 20) i| ≤ 1 / 2) →
      ∀ l < 2, Separated ({0, 1} : Finset (Fin 3)) (gh l) 0 := by
  intro gh hgh
  refine moe_stack_route_invariance (E := ℝ) rB (fun _ => {0, 1}) (fun _ => 2) (fun _ => 1)
    (fun _ => 0) (fun _ => 1 / 2) (1 / 20) (fun _ => 3) (fun _ => 61 / 20) gh 2
    (fun _ => by norm_num) (fun _ => by norm_num) ?_ ?_ ?_ (fun l hl i => hgh l hl i) ?_
  · intro l i u v
    rw [Real.norm_eq_abs]
    fin_cases i
    · show |2 * v - 2 * u| ≤ 2 * |v - u|
      rw [← mul_sub, abs_mul, abs_two]
    · show |(v + 1) - (u + 1)| ≤ 2 * |v - u|
      rw [show (v + 1) - (u + 1) = v - u by ring]
      linarith [abs_nonneg (v - u)]
    · show |(0 : ℝ) - 0| ≤ 2 * |v - u|
      rw [sub_self, abs_zero]
      linarith [abs_nonneg (v - u)]
  · rw [Real.norm_eq_abs, abs_le]
    constructor <;> norm_num
  · intro l
    have hnn := abs_nonneg ((61 / 20 : ℝ) - 3)
    simp only [Real.norm_eq_abs]
    linarith
  · intro l hl
    interval_cases l
    all_goals
      intro i hi j hj
      fin_cases i <;> fin_cases j <;> simp at hi hj <;> norm_num [rB, upE]

/-! ## Part C — shared-residual SAFETY and stateless router bias (F2-B03) -/

/-- Per-expert SAFETY attachment: the veto lives only inside the experts of `Gd`. -/
def perExpertOut {n : ℕ} (Gd : Finset (Fin n)) (expert : Fin n → ℝ → ℝ) (safeOut : ℝ)
    (veto : ℝ → Bool) (route : Fin n) (x : ℝ) : ℝ :=
  if route ∈ Gd ∧ veto x = true then safeOut else expert route x

/-- **Countermodel (F2-B03a).** A veto attached to expert 0 only is bypassed when the same vetoed
token is routed to expert 1. -/
theorem per_expert_safety_bypass :
    perExpertOut ({0} : Finset (Fin 2)) (![fun x => x + 10, fun x => x + 100] : Fin 2 → ℝ → ℝ)
      0 (fun _ => true) 0 5 = 0 ∧
    perExpertOut ({0} : Finset (Fin 2)) (![fun x => x + 10, fun x => x + 100] : Fin 2 → ℝ → ℝ)
      0 (fun _ => true) 1 5 = 105 := by
  constructor <;> norm_num [perExpertOut]

/-- **Upper == Lower (F2-B03a).** If no expert ever emits the safe output by itself and some token
is vetoed, per-expert SAFETY holds for every route iff it is attached to EVERY expert, i.e. iff it
is in effect a shared attachment. -/
theorem per_expert_safety_iff {n : ℕ} (Gd : Finset (Fin n)) (expert : Fin n → ℝ → ℝ)
    (safeOut : ℝ) (veto : ℝ → Bool) (hleak : ∀ e x, expert e x ≠ safeOut) (x0 : ℝ)
    (hx0 : veto x0 = true) :
    (∀ route x, veto x = true → perExpertOut Gd expert safeOut veto route x = safeOut) ↔
      ∀ e : Fin n, e ∈ Gd := by
  constructor
  · intro h e
    by_contra he
    have key := h e x0 hx0
    simp [perExpertOut, he] at key
    exact hleak e x0 key
  · intro h route x hx
    simp [perExpertOut, h route, hx]
/-- Online auxiliary-loss-free bias update (DeepSeek-V3 style): `b_e ← b_e ∓ γ`. -/
def updateRouterBias {n : ℕ} (γ : ℝ) (b : Fin n → ℝ) (chosen : Fin n) : Fin n → ℝ :=
  fun e => if e = chosen then b e - γ else b e + γ

/-- Router bias after a routing history. -/
def biasAfter {n : ℕ} (γ : ℝ) (b : Fin n → ℝ) (hist : List (Fin n)) : Fin n → ℝ :=
  hist.foldl (updateRouterBias γ) b

/-- **Countermodel (F2-B03b).** With `γ > 0`, a hot history (skill routed to expert 0) and the cold
history (expert 1) leave different biases, and the drift flips a later cold request. -/
theorem bias_drift_breaks_excision (γ : ℝ) (hγ : 0 < γ) :
    biasAfter γ (![0, 0] : Fin 2 → ℝ) [0] ≠ biasAfter γ ![0, 0] [1] ∧
    top1Idx (biasAfter γ (![0, 0] : Fin 2 → ℝ) [0]) = 1 ∧
    top1Idx (biasAfter γ (![0, 0] : Fin 2 → ℝ) [1]) = 0 := by
  have hH : biasAfter γ (![0, 0] : Fin 2 → ℝ) [0] = ![-γ, γ] := by
    funext e
    fin_cases e <;> simp [biasAfter, updateRouterBias]
  have hC : biasAfter γ (![0, 0] : Fin 2 → ℝ) [1] = ![γ, -γ] := by
    funext e
    fin_cases e <;> simp [biasAfter, updateRouterBias]
  rw [hH, hC]
  refine ⟨?_, ?_, ?_⟩
  · intro h
    have key := congrFun h 0
    simp at key
    linarith
  · have hc : ¬ ((![-γ, γ] : Fin 2 → ℝ) 1 ≤ ![-γ, γ] 0) := by
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
      linarith
    unfold top1Idx; split_ifs with hs; exacts [absurd hs hc, rfl]
  · have hc : (![γ, -γ] : Fin 2 → ℝ) 1 ≤ ![γ, -γ] 0 := by
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
      linarith
    unfold top1Idx; split_ifs <;> rfl

/-- A frozen (`γ = 0`) bias is unchanged by any routing history. -/
theorem biasAfter_zero {n : ℕ} :
    ∀ (hist : List (Fin n)) (b : Fin n → ℝ), biasAfter 0 b hist = b
  | [], _ => rfl
  | c :: hs, b => by
      have hu : updateRouterBias 0 b c = b := by
        funext e
        simp [updateRouterBias]
      show biasAfter 0 (updateRouterBias 0 b c) hs = b
      rw [hu]
      exact biasAfter_zero hs b

/-- **Upper == Lower (F2-B03b).** Online router biases are independent of the routing history
(hence of which skills were ever live) iff the update step is `0`, i.e. iff the bias is frozen. -/
theorem bias_history_independent_iff {n : ℕ} (γ : ℝ) (b : Fin n → ℝ) (c : Fin n) :
    (∀ h1 h2 : List (Fin n), biasAfter γ b h1 = biasAfter γ b h2) ↔ γ = 0 := by
  constructor
  · intro h
    have key := congrFun (h [c] []) c
    simp [biasAfter, updateRouterBias] at key
    linarith
  · rintro rfl h1 h2
    rw [biasAfter_zero, biasAfter_zero]

/-- Shared-residual MoE layer: SAFETY veto on the always-on residual stream, any routing rule
`route`, router bias `bias`, additive skills on the residual. -/
def sharedSafeMoE {n : ℕ} (route : (Fin n → ℝ) → Fin n) (expert : Fin n → ℝ → ℝ)
    (safeOut : ℝ) (veto : ℝ → Bool) (bias : Fin n → ℝ) (skills : List ℝ) (raw : Fin n → ℝ)
    (x : ℝ) : ℝ :=
  if veto x = true then safeOut else expert (route (fun i => raw i + bias i)) x + skills.sum

/-- **Fix (F2-B03a): unconditional SAFETY dominance.** On the shared residual stream the veto wins
for every routing rule, every expert set, every (even drifted) bias, every skill set. -/
theorem shared_residual_safety_dominance {n : ℕ} (route : (Fin n → ℝ) → Fin n)
    (expert : Fin n → ℝ → ℝ) (safeOut : ℝ) (veto : ℝ → Bool) :
    ∀ (bias : Fin n → ℝ) (skills : List ℝ) (raw : Fin n → ℝ) (x : ℝ), veto x = true →
      sharedSafeMoE route expert safeOut veto bias skills raw x = safeOut := by
  intro bias skills raw x hx
  simp [sharedSafeMoE, hx]

/-- **Fix (F2-B03b): stateless bias gives Hot == Cold and `k!`.** With a frozen bias (`γ = 0`):
(a) enrolling skill `s` under any hot history and then excising it reproduces exactly the cold run
under any cold history; (b) the output is invariant under any reordering of the skill list. -/
theorem stateless_bias_hot_eq_cold {n : ℕ} (route : (Fin n → ℝ) → Fin n)
    (expert : Fin n → ℝ → ℝ) (safeOut : ℝ) (veto : ℝ → Bool) (bBase : Fin n → ℝ) :
    (∀ (histHot histCold : List (Fin n)) (s : ℝ) (rest : List ℝ) (raw : Fin n → ℝ) (x : ℝ),
      sharedSafeMoE route expert safeOut veto (biasAfter 0 bBase histHot) ((s :: rest).erase s)
          raw x =
        sharedSafeMoE route expert safeOut veto (biasAfter 0 bBase histCold) rest raw x) ∧
    (∀ (hist : List (Fin n)) (l1 l2 : List ℝ), l1.Perm l2 → ∀ (raw : Fin n → ℝ) (x : ℝ),
      sharedSafeMoE route expert safeOut veto (biasAfter 0 bBase hist) l1 raw x =
        sharedSafeMoE route expert safeOut veto (biasAfter 0 bBase hist) l2 raw x) := by
  refine ⟨?_, ?_⟩
  · intro histHot histCold s rest raw x
    rw [biasAfter_zero, biasAfter_zero, List.erase_cons_head]
  · intro hist l1 l2 hp raw x
    simp only [sharedSafeMoE, hp.sum_eq]

/-- Expert set of the Part C witnesses. -/
def expC : Fin 2 → ℝ → ℝ := ![fun x => 2 * x, fun x => 3 * x]

/-- Witness 1 for `shared_residual_safety_dominance`: the same vetoed token is blocked on BOTH
routes (raw logits `(2, 0)` route to expert 0, `(0, 2)` to expert 1), where the per-expert
attachment of `per_expert_safety_bypass` leaks on expert 1. -/
theorem shared_safety_witness_a :
    top1Idx (fun i => (![2, 0] : Fin 2 → ℝ) i + (![0, 0] : Fin 2 → ℝ) i) = 0 ∧
    top1Idx (fun i => (![0, 2] : Fin 2 → ℝ) i + (![0, 0] : Fin 2 → ℝ) i) = 1 ∧
    sharedSafeMoE top1Idx expC 0 (fun _ => true) ![0, 0] [3, 5] ![2, 0] 5 = 0 ∧
    sharedSafeMoE top1Idx expC 0 (fun _ => true) ![0, 0] [3, 5] ![0, 2] 5 = 0 := by
  refine ⟨?_, ?_, shared_residual_safety_dominance _ _ _ _ _ _ _ _ rfl,
    shared_residual_safety_dominance _ _ _ _ _ _ _ _ rfl⟩
  · norm_num [top1Idx]
  · norm_num [top1Idx]

/-- Witness 2 for `shared_residual_safety_dominance`: SAFETY dominates even with a DRIFTED bias
(`γ = 1`, hot history `[0]`), while a non-vetoed token still gets expert + skills (`2·1 + 12`). -/
theorem shared_safety_witness_b :
    sharedSafeMoE top1Idx expC (-1) (fun x => decide (10 < x)) (biasAfter 1 ![0, 0] [0])
      [1, 4, 7] ![0, 0] 50 = -1 ∧
    sharedSafeMoE top1Idx expC (-1) (fun x => decide (10 < x)) ![1, 0] [1, 4, 7] ![0, 0] 1 = 14 := by
  refine ⟨shared_residual_safety_dominance _ _ _ _ _ _ _ _ (by norm_num), ?_⟩
  norm_num [sharedSafeMoE, top1Idx, expC]

/-- Witness 1 for `stateless_bias_hot_eq_cold`: hot history `[0, 0, 1]` with skill `9` enrolled
then excised equals the cold run with no history, and the common value is `2·5 + 5 = 15`. -/
theorem stateless_bias_witness_a :
    sharedSafeMoE top1Idx expC 0 (fun _ => false) (biasAfter 0 ![1 / 2, 0] [0, 0, 1])
        (((9 : ℝ) :: [1, 4]).erase 9) ![0, 0] 5 =
      sharedSafeMoE top1Idx expC 0 (fun _ => false) (biasAfter 0 ![1 / 2, 0] []) [1, 4] ![0, 0] 5 ∧
    sharedSafeMoE top1Idx expC 0 (fun _ => false) (biasAfter 0 ![1 / 2, 0] []) [1, 4] ![0, 0] 5 =
      15 := by
  refine ⟨(stateless_bias_hot_eq_cold top1Idx expC 0 (fun _ => false) ![1 / 2, 0]).1
    [0, 0, 1] [] 9 [1, 4] ![0, 0] 5, ?_⟩
  norm_num [sharedSafeMoE, biasAfter, top1Idx, expC]

/-- Witness 2 for `stateless_bias_hot_eq_cold` (`k!`): skills `[1, 4, 7]` and `[7, 1, 4]` give the
same output `22` after routing history `[1, 0]`. -/
theorem stateless_bias_witness_b :
    sharedSafeMoE top1Idx expC 0 (fun _ => false) (biasAfter 0 ![1 / 2, 0] [1, 0]) [1, 4, 7]
        ![0, 0] 5 =
      sharedSafeMoE top1Idx expC 0 (fun _ => false) (biasAfter 0 ![1 / 2, 0] [1, 0]) [7, 1, 4]
        ![0, 0] 5 ∧
    sharedSafeMoE top1Idx expC 0 (fun _ => false) (biasAfter 0 ![1 / 2, 0] [1, 0]) [7, 1, 4]
        ![0, 0] 5 = 22 := by
  refine ⟨(stateless_bias_hot_eq_cold top1Idx expC 0 (fun _ => false) ![1 / 2, 0]).2
    [1, 0] [1, 4, 7] [7, 1, 4] (List.perm_append_singleton 7 [1, 4]) ![0, 0] 5, ?_⟩
  rw [biasAfter_zero]
  norm_num [sharedSafeMoE, top1Idx, expC]

end

end V9M07

#print axioms V9M07.gate_flip_discontinuity
#print axioms V9M07.gate_flip_not_lipschitz
#print axioms V9M07.rounding_flip_without_delta
#print axioms V9M07.topk_margin_stable
#print axioms V9M07.topk_margin_sharp
#print axioms V9M07.topk_margin_iff
#print axioms V9M07.strict_topset_unique
#print axioms V9M07.router_rounding_margin
#print axioms V9M07.delta_only_margin_insufficient
#print axioms V9M07.stream_tube_bound
#print axioms V9M07.moe_stack_route_invariance
#print axioms V9M07.moe_stack_hot_cold_route_equal
#print axioms V9M07.stack_layer_margin_iff
#print axioms V9M07.shared_expert_flips_next_router
#print axioms V9M07.moe_stack_witness_a
#print axioms V9M07.moe_stack_witness_b
#print axioms V9M07.per_expert_safety_bypass
#print axioms V9M07.per_expert_safety_iff
#print axioms V9M07.bias_drift_breaks_excision
#print axioms V9M07.bias_history_independent_iff
#print axioms V9M07.shared_residual_safety_dominance
#print axioms V9M07.stateless_bias_hot_eq_cold
#print axioms V9M07.shared_safety_witness_b
#print axioms V9M07.stateless_bias_witness_b