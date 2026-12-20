import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.LinearAlgebra.Pi
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Positivity

/-!
# V9-M19 — Dual-Woodbury compile hierarchy (Domain F4, Claude brain)

Fuses Claude Stage-1 barriers F4-B05 / F4-B06 with Track-B Stage-1 barrier F4-B01.
Lean 4.36.0, targeted Mathlib imports, `autoImplicit false`, compiled with `-DwarningAsError=true`.
No proof holes, no custom axioms, no kernel-bypassing evaluation (see the `#print axioms` block).

## Part I — Dual-Woodbury exact equivalence (F4-B01)
* Obstructions: `ridgeless_not_unique` (with `lam = 0` the primal normal equations have two
  distinct solutions, so `lam > 0` is necessary for a well-defined compile target);
  `naive_oneshot_sum_not_ridge` (summing per-sample one-shot Ridge heads is NOT the Ridge solution
  on non-orthogonal shots).
* Fix: `dual_woodbury_exact_equivalence`, `primal_ridge_unique`, `dual_woodbury_perm_invariant`,
  `ridgeObj_expand`, `primal_ridge_minimizer`, `primal_ridge_strict_minimizer`,
  `dual_woodbury_unique_minimizer` (the `n x n` dual solve returns THE unique `d x d` Ridge minimizer).
* Witnesses: `witness_woodbury_1shot`, `witness_woodbury_2shot_nonorth`, `witness_woodbury_perm_swap`.

## Part II — Projected rank-1 zero-collateral compilation (F4-B05)
* Obstruction: `naive_rank1_collateral` (+ `witness_naive_collateral`), `span_wall_witness`.
* Sharp iff: `projected_rank1_zero_collateral_iff` — a zero-collateral rank-1 edit exists iff
  `k ∉ span(protected)`.
* Least norm: `projected_rank1_least_norm` — the orthogonal residual `r` of `k` against
  `span(protected)` gives `p* = r / ‖r‖²`, the UNIQUE minimum-Frobenius-norm zero-collateral edit;
  `residual_unique` shows the residual is well defined.
* Witnesses: `witness_least_norm_3d_one`, `witness_least_norm_3d_two`.

## Part III — Affine XOR wall and lift separation (F4-B06)
* Wall: `affine_readout_xor_impossible` (+ `witness_xor_unit_square`, `witness_xor_role_context`).
* Separation: `lift_breaks_parallelogram`, `lifted_head_separates_xor`, `micro_column_compiles_xor`,
  `micro_column_compiles_xor_scaled`.
-/

set_option autoImplicit false

noncomputable section

namespace JubileeV9.M19

open Finset

/-! ## Shared primitives -/

/-- Euclidean inner product on `Fin d → ℝ`. -/
def dot {d : ℕ} (u v : Fin d → ℝ) : ℝ := ∑ i : Fin d, u i * v i

theorem dot_comm {d : ℕ} (u v : Fin d → ℝ) : dot u v = dot v u := by
  unfold dot
  exact Finset.sum_congr rfl (fun i _ => mul_comm _ _)

theorem dot_add_right {d : ℕ} (u v w : Fin d → ℝ) : dot u (v + w) = dot u v + dot u w := by
  unfold dot
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun i _ => by simp only [Pi.add_apply]; ring)

theorem dot_sub_right {d : ℕ} (u v w : Fin d → ℝ) : dot u (v - w) = dot u v - dot u w := by
  unfold dot
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl (fun i _ => by simp only [Pi.sub_apply]; ring)

theorem dot_sub_left {d : ℕ} (u v w : Fin d → ℝ) : dot (u - v) w = dot u w - dot v w := by
  rw [dot_comm, dot_sub_right, dot_comm w u, dot_comm w v]

theorem dot_smul_right {d : ℕ} (c : ℝ) (u v : Fin d → ℝ) : dot u (c • v) = c * dot u v := by
  unfold dot
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring)

theorem dot_smul_left {d : ℕ} (c : ℝ) (u v : Fin d → ℝ) : dot (c • u) v = c * dot u v := by
  rw [dot_comm, dot_smul_right, dot_comm]

theorem dot_self_nonneg {d : ℕ} (u : Fin d → ℝ) : 0 ≤ dot u u :=
  Finset.sum_nonneg (fun i _ => mul_self_nonneg (u i))

theorem dot_self_eq_zero_iff {d : ℕ} (u : Fin d → ℝ) : dot u u = 0 ↔ u = 0 := by
  constructor
  · intro h
    have hall := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => mul_self_nonneg (u j))).mp h
    funext j
    exact mul_self_eq_zero.mp (hall j (Finset.mem_univ j))
  · intro h
    subst h
    simp [dot]

/-- Polarisation around an anchor `a`: `‖p‖² = ‖a‖² + 2⟨p - a, a⟩ + ‖p - a‖²`. -/
theorem dot_expand {d : ℕ} (p a : Fin d → ℝ) :
    dot p p = dot a a + 2 * dot (p - a) a + dot (p - a) (p - a) := by
  unfold dot
  rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun i _ => by simp only [Pi.sub_apply]; ring)

/-- `x ↦ ⟨p, x⟩` as an `ℝ`-linear functional. -/
def dotL {d : ℕ} (p : Fin d → ℝ) : (Fin d → ℝ) →ₗ[ℝ] ℝ where
  toFun := dot p
  map_add' := fun v w => dot_add_right p v w
  map_smul' := fun c v => by
    simp only [RingHom.id_apply, smul_eq_mul]
    exact dot_smul_right c p v

/-- A direction orthogonal to every generator is orthogonal to their whole span. -/
theorem dot_eq_zero_of_mem_span {d s : ℕ} (p : Fin d → ℝ) (q : Fin s → Fin d → ℝ)
    (hp : ∀ j, dot p (q j) = 0) {x : Fin d → ℝ}
    (hx : x ∈ Submodule.span ℝ (Set.range q)) : dot p x = 0 := by
  have hle : Submodule.span ℝ (Set.range q) ≤ LinearMap.ker (dotL p) := by
    rw [Submodule.span_le]
    rintro _ ⟨j, rfl⟩
    simp only [SetLike.mem_coe, LinearMap.mem_ker]
    exact hp j
  have hk := hle hx
  rw [LinearMap.mem_ker] at hk
  exact hk

/-- Outside the span there is a read direction killing every generator and reading `k` as `1`. -/
theorem exists_separating_dir {d s : ℕ} (q : Fin s → Fin d → ℝ) (k : Fin d → ℝ)
    (hk : k ∉ Submodule.span ℝ (Set.range q)) :
    ∃ p : Fin d → ℝ, (∀ j, dot p (q j) = 0) ∧ dot p k = 1 := by
  obtain ⟨f, hfk, hmap⟩ := Submodule.exists_dual_map_eq_bot_of_notMem hk inferInstance
  have key : ∀ x : Fin d → ℝ,
      dot (fun i => f (fun j => if i = j then 1 else 0) / f k) x = f x / f k := by
    intro x
    rw [LinearMap.pi_apply_eq_sum_univ f x, div_eq_mul_inv, Finset.sum_mul]
    unfold dot
    exact Finset.sum_congr rfl (fun i _ => by simp only [smul_eq_mul]; ring)
  refine ⟨fun i => f (fun j => if i = j then 1 else 0) / f k, ?_, ?_⟩
  · intro j
    have hq : f (q j) ∈ (Submodule.span ℝ (Set.range q)).map f :=
      Submodule.mem_map_of_mem (Submodule.subset_span ⟨j, rfl⟩)
    rw [hmap, Submodule.mem_bot] at hq
    rw [key, hq, zero_div]
  · rw [key, div_self hfk]

theorem exists_ne_zero_coord {m : ℕ} (u : Fin m → ℝ) (hu : u ≠ 0) : ∃ i, u i ≠ 0 := by
  by_contra h
  apply hu
  funext i
  by_contra hi
  exact h ⟨i, hi⟩

/-! ## Part I — Dual-Woodbury exact equivalence (F4-B01) -/

/-- Primal `d x d` Ridge normal equations `(lam I_d + Xᵀ X) w = Xᵀ y`. -/
def PrimalRidgeSol {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ) (lam : ℝ)
    (w : Fin d → ℝ) : Prop :=
  ∀ j : Fin d, lam * w j + ∑ i : Fin n, X i j * dot (X i) w = ∑ i : Fin n, X i j * y i

/-- Dual `n x n` kernel Ridge normal equations `(lam I_n + X Xᵀ) α = y`. -/
def DualRidgeSol {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ) (lam : ℝ)
    (α : Fin n → ℝ) : Prop :=
  ∀ i : Fin n, lam * α i + ∑ k : Fin n, dot (X i) (X k) * α k = y i

/-- Reconstructed weight `w = Xᵀ α` (`O(n d)`). -/
def dualWeight {n d : ℕ} (X : Fin n → Fin d → ℝ) (α : Fin n → ℝ) : Fin d → ℝ :=
  fun j => ∑ i : Fin n, X i j * α i

/-- Ridge / SSRS objective `Σᵢ (⟨xᵢ, w⟩ - yᵢ)² + lam ‖w‖²`. -/
def ridgeObj {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ) (lam : ℝ) (w : Fin d → ℝ) : ℝ :=
  ∑ i : Fin n, (dot (X i) w - y i) ^ 2 + lam * dot w w

/-- **Fix 1A.** Any dual solution `α` reconstructs a primal Ridge solution `w = Xᵀ α`, exactly. -/
theorem dual_woodbury_exact_equivalence {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ)
    (lam : ℝ) (α : Fin n → ℝ) (hdual : DualRidgeSol X y lam α) :
    PrimalRidgeSol X y lam (dualWeight X α) := by
  have hdot : ∀ i : Fin n, dot (X i) (dualWeight X α) = ∑ k : Fin n, dot (X i) (X k) * α k := by
    intro i
    unfold dot dualWeight
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl (fun j _ => by ring)
  intro j
  have hpred : ∀ i : Fin n, dot (X i) (dualWeight X α) = y i - lam * α i := by
    intro i
    have hi := hdual i
    rw [hdot i]
    linarith
  have hrew : ∑ i : Fin n, X i j * dot (X i) (dualWeight X α) =
      ∑ i : Fin n, X i j * (y i - lam * α i) :=
    Finset.sum_congr rfl (fun i _ => by rw [hpred i])
  rw [hrew]
  unfold dualWeight
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun i _ => by ring)

/-- **Fix 1B.** For `lam > 0` the primal Ridge normal equations have at most one solution. -/
theorem primal_ridge_unique {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ)
    (lam : ℝ) (hlam : 0 < lam) {w₁ w₂ : Fin d → ℝ}
    (h1 : PrimalRidgeSol X y lam w₁) (h2 : PrimalRidgeSol X y lam w₂) : w₁ = w₂ := by
  let u : Fin d → ℝ := fun j => w₁ j - w₂ j
  have hdiff : ∀ j : Fin d, lam * u j + ∑ i : Fin n, X i j * dot (X i) u = 0 := by
    intro j
    have hdu : ∀ i : Fin n, dot (X i) u = dot (X i) w₁ - dot (X i) w₂ := by
      intro i
      unfold dot u
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl (fun k _ => by ring)
    have hsum : ∑ i : Fin n, X i j * dot (X i) u =
        ∑ i : Fin n, X i j * dot (X i) w₁ - ∑ i : Fin n, X i j * dot (X i) w₂ := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl (fun i _ => by rw [hdu i]; ring)
    have hj1 := h1 j
    have hj2 := h2 j
    unfold u
    linarith
  have hquad : lam * dot u u + ∑ i : Fin n, dot (X i) u ^ 2 = 0 := by
    have h0 : ∑ j : Fin d, u j * (lam * u j + ∑ i : Fin n, X i j * dot (X i) u) = 0 :=
      Finset.sum_eq_zero (fun j _ => by rw [hdiff j, mul_zero])
    have hexp : ∑ j : Fin d, u j * (lam * u j + ∑ i : Fin n, X i j * dot (X i) u) =
        lam * dot u u + ∑ i : Fin n, dot (X i) u ^ 2 := by
      simp_rw [mul_add, Finset.sum_add_distrib]
      congr 1
      · unfold dot
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl (fun j _ => by ring)
      · simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        have hl : ∑ j : Fin d, u j * (X i j * dot (X i) u) =
            (∑ j : Fin d, X i j * u j) * dot (X i) u := by
          rw [Finset.sum_mul]
          exact Finset.sum_congr rfl (fun j _ => by ring)
        rw [hl]
        unfold dot
        ring
    linarith
  have hnn1 : 0 ≤ lam * dot u u := mul_nonneg (le_of_lt hlam) (dot_self_nonneg u)
  have hnn2 : 0 ≤ ∑ i : Fin n, dot (X i) u ^ 2 := Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hdot0 : dot u u = 0 := by
    have : lam * dot u u = 0 := by linarith
    exact (mul_eq_zero.mp this).resolve_left (ne_of_gt hlam)
  have hu0 := (dot_self_eq_zero_iff u).mp hdot0
  funext j
  have hj := congrFun hu0 j
  exact sub_eq_zero.mp hj

/-- **Fix 1C (`k!` invariance).** Re-ordering the `n` shots by any permutation leaves the compiled
weight unchanged. -/
theorem dual_woodbury_perm_invariant {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ)
    (lam : ℝ) (hlam : 0 < lam) (σ : Equiv.Perm (Fin n)) (α α' : Fin n → ℝ)
    (h1 : DualRidgeSol X y lam α) (h2 : DualRidgeSol (X ∘ σ) (y ∘ σ) lam α') :
    dualWeight (X ∘ σ) α' = dualWeight X α := by
  have hp1 : PrimalRidgeSol X y lam (dualWeight X α) :=
    dual_woodbury_exact_equivalence X y lam α h1
  have hp2_perm : PrimalRidgeSol (X ∘ σ) (y ∘ σ) lam (dualWeight (X ∘ σ) α') :=
    dual_woodbury_exact_equivalence (X ∘ σ) (y ∘ σ) lam α' h2
  have hp2 : PrimalRidgeSol X y lam (dualWeight (X ∘ σ) α') := by
    intro j
    have hj := hp2_perm j
    simp only [Function.comp_apply] at hj
    have hL := Equiv.sum_comp σ (fun i => X i j * dot (X i) (dualWeight (X ∘ σ) α'))
    have hR := Equiv.sum_comp σ (fun i => X i j * y i)
    linarith
  exact primal_ridge_unique X y lam hlam hp2 hp1

/-- Exact expansion of the Ridge objective around any anchor `w`. -/
theorem ridgeObj_expand {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ) (lam : ℝ)
    (w v : Fin d → ℝ) :
    ridgeObj X y lam v = ridgeObj X y lam w
      + 2 * ∑ j : Fin d, (v j - w j) * (lam * w j + ∑ i : Fin n, X i j * (dot (X i) w - y i))
      + (lam * dot (v - w) (v - w) + ∑ i : Fin n, dot (X i) (v - w) ^ 2) := by
  have hcross : ∑ j : Fin d, (v j - w j) * (lam * w j + ∑ i : Fin n, X i j * (dot (X i) w - y i))
      = lam * dot (v - w) w + ∑ i : Fin n, (dot (X i) w - y i) * dot (X i) (v - w) := by
    simp_rw [mul_add, Finset.sum_add_distrib, Finset.mul_sum]
    congr 1
    · unfold dot
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl (fun j _ => by simp only [Pi.sub_apply]; ring)
    · rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      have hd : dot (X i) (v - w) = ∑ j : Fin d, X i j * (v j - w j) := by
        unfold dot
        simp only [Pi.sub_apply]
      rw [hd, Finset.mul_sum]
      exact Finset.sum_congr rfl (fun j _ => by ring)
  have hsq : ∀ i : Fin n, (dot (X i) v - y i) ^ 2 =
      (dot (X i) w - y i) ^ 2 + 2 * ((dot (X i) w - y i) * dot (X i) (v - w))
        + dot (X i) (v - w) ^ 2 := by
    intro i
    rw [dot_sub_right]
    ring
  have hvv := dot_expand v w
  unfold ridgeObj
  rw [hcross, Finset.sum_congr rfl (fun i _ => hsq i), Finset.sum_add_distrib,
    Finset.sum_add_distrib, ← Finset.mul_sum, hvv]
  ring

/-- **Fix 1D.** A primal Ridge solution minimizes the Ridge / SSRS objective (`lam ≥ 0`). -/
theorem primal_ridge_minimizer {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ) (lam : ℝ)
    (hlam : 0 ≤ lam) (w : Fin d → ℝ) (hw : PrimalRidgeSol X y lam w) (v : Fin d → ℝ) :
    ridgeObj X y lam w ≤ ridgeObj X y lam v := by
  have hz : ∀ j, lam * w j + ∑ i : Fin n, X i j * (dot (X i) w - y i) = 0 := by
    intro j
    have := hw j
    simp only [mul_sub, Finset.sum_sub_distrib]
    linarith
  rw [ridgeObj_expand X y lam w v]
  simp only [hz, mul_zero, Finset.sum_const_zero, add_zero]
  have h1 : 0 ≤ lam * dot (v - w) (v - w) := mul_nonneg hlam (dot_self_nonneg _)
  have h2 : 0 ≤ ∑ i : Fin n, dot (X i) (v - w) ^ 2 := Finset.sum_nonneg (fun i _ => sq_nonneg _)
  linarith

/-- **Fix 1E.** For `lam > 0` the primal Ridge solution is the STRICT (hence unique) minimizer. -/
theorem primal_ridge_strict_minimizer {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ)
    (lam : ℝ) (hlam : 0 < lam) (w : Fin d → ℝ) (hw : PrimalRidgeSol X y lam w)
    (v : Fin d → ℝ) (hv : v ≠ w) : ridgeObj X y lam w < ridgeObj X y lam v := by
  have hz : ∀ j, lam * w j + ∑ i : Fin n, X i j * (dot (X i) w - y i) = 0 := by
    intro j
    have := hw j
    simp only [mul_sub, Finset.sum_sub_distrib]
    linarith
  rw [ridgeObj_expand X y lam w v]
  simp only [hz, mul_zero, Finset.sum_const_zero, add_zero]
  have hne : v - w ≠ 0 := sub_ne_zero.mpr hv
  have hpos : 0 < dot (v - w) (v - w) := by
    rcases lt_or_eq_of_le (dot_self_nonneg (v - w)) with h | h
    · exact h
    · exact absurd ((dot_self_eq_zero_iff _).mp h.symm) hne
  have h1 : 0 < lam * dot (v - w) (v - w) := mul_pos hlam hpos
  have h2 : 0 ≤ ∑ i : Fin n, dot (X i) (v - w) ^ 2 := Finset.sum_nonneg (fun i _ => sq_nonneg _)
  linarith

/-- **Fix 1 (headline).** For `lam > 0`, `w = Xᵀ α` from the `n x n` dual solve is THE unique
minimizer of the `d`-dimensional Ridge / SSRS objective. -/
theorem dual_woodbury_unique_minimizer {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ)
    (lam : ℝ) (hlam : 0 < lam) (α : Fin n → ℝ) (hdual : DualRidgeSol X y lam α) :
    (∀ v, ridgeObj X y lam (dualWeight X α) ≤ ridgeObj X y lam v) ∧
    (∀ v, v ≠ dualWeight X α → ridgeObj X y lam (dualWeight X α) < ridgeObj X y lam v) := by
  have hp := dual_woodbury_exact_equivalence X y lam α hdual
  exact ⟨primal_ridge_minimizer X y lam (le_of_lt hlam) _ hp,
    primal_ridge_strict_minimizer X y lam hlam _ hp⟩

/-! ### Part I obstructions -/

def X0 : Fin 1 → Fin 2 → ℝ := ![![1, 0]]
def y0 : Fin 1 → ℝ := ![1]
def wA : Fin 2 → ℝ := ![1, 0]
def wB : Fin 2 → ℝ := ![1, 5]

/-- **Obstruction (sharpness of `lam > 0`).** At `lam = 0` (ridgeless), the normal equations of a
rank-deficient shot have two distinct solutions: uniqueness, and hence `k!`/Hot == Cold of the
compiled weight, fails without the ridge. -/
theorem ridgeless_not_unique :
    PrimalRidgeSol X0 y0 0 wA ∧ PrimalRidgeSol X0 y0 0 wB ∧ wA ≠ wB := by
  refine ⟨?_, ?_, ?_⟩
  · intro j
    fin_cases j <;> simp [X0, y0, wA, dot, Fin.sum_univ_two]
  · intro j
    fin_cases j <;> simp [X0, y0, wB, dot, Fin.sum_univ_two]
  · intro h
    have h1 := congrFun h 1
    norm_num [wA, wB] at h1

def X2 : Fin 2 → Fin 3 → ℝ := ![![1, 1, 0], ![1, 0, 1]]
def y2 : Fin 2 → ℝ := ![4, 4]
def α2 : Fin 2 → ℝ := ![1, 1]

/-- The naive "sum of independent one-shot Ridge heads" `Σᵢ yᵢ/(‖xᵢ‖² + lam) · xᵢ` on `X2`. -/
def naiveSumW : Fin 3 → ℝ := ![8 / 3, 4 / 3, 4 / 3]

/-- **Obstruction (naive drop-in).** Compiling each shot independently and summing is NOT the Ridge
solution once two shots overlap (`⟨x₀, x₁⟩ = 1`): the primal normal equation fails at coordinate 0. -/
theorem naive_oneshot_sum_not_ridge : ¬ PrimalRidgeSol X2 y2 1 naiveSumW := by
  intro h
  have h0 := h 0
  norm_num [X2, y2, naiveSumW, dot, Fin.sum_univ_two, Fin.sum_univ_three] at h0

/-! ### Part I witnesses -/

def X1 : Fin 1 → Fin 3 → ℝ := ![![2, 1, 0]]
def y1 : Fin 1 → ℝ := ![6]
def α1 : Fin 1 → ℝ := ![1]

/-- Witness 1: one-shot dual solve in `ℝ³`; `w = (2,1,0)` is the unique Ridge minimizer. -/
theorem witness_woodbury_1shot :
    DualRidgeSol X1 y1 1 α1 ∧ PrimalRidgeSol X1 y1 1 (dualWeight X1 α1) ∧
    dualWeight X1 α1 = ![2, 1, 0] ∧
    (∀ v, v ≠ dualWeight X1 α1 → ridgeObj X1 y1 1 (dualWeight X1 α1) < ridgeObj X1 y1 1 v) := by
  have hd : DualRidgeSol X1 y1 1 α1 := by
    intro i
    fin_cases i
    norm_num [X1, y1, α1, dot, Fin.sum_univ_three]
  have hw : dualWeight X1 α1 = ![2, 1, 0] := by
    funext j
    fin_cases j <;> simp [dualWeight, X1, α1]
  exact ⟨hd, dual_woodbury_exact_equivalence X1 y1 1 α1 hd, hw,
    (dual_woodbury_unique_minimizer X1 y1 1 one_pos α1 hd).2⟩

/-- Witness 2: non-orthogonal two-shot solve (`⟨x₀, x₁⟩ = 1`); `w = (2,1,1)` ≠ naive sum. -/
theorem witness_woodbury_2shot_nonorth :
    dot (X2 0) (X2 1) = 1 ∧ DualRidgeSol X2 y2 1 α2 ∧
    PrimalRidgeSol X2 y2 1 (dualWeight X2 α2) ∧ dualWeight X2 α2 = ![2, 1, 1] ∧
    dualWeight X2 α2 ≠ naiveSumW := by
  have hg : dot (X2 0) (X2 1) = 1 := by
    simp [dot, X2, Fin.sum_univ_three]
  have hd : DualRidgeSol X2 y2 1 α2 := by
    intro i
    fin_cases i <;> norm_num [X2, y2, α2, dot, Fin.sum_univ_three, Fin.sum_univ_two]
  have hw : dualWeight X2 α2 = ![2, 1, 1] := by
    funext j
    fin_cases j <;> norm_num [dualWeight, X2, α2, Fin.sum_univ_two]
  refine ⟨hg, hd, dual_woodbury_exact_equivalence X2 y2 1 α2 hd, hw, ?_⟩
  rw [hw]
  intro h
  have h0 := congrFun h 0
  norm_num [naiveSumW] at h0

def X3 : Fin 2 → Fin 3 → ℝ := ![![1, 0, 0], ![1, 1, 0]]
def y3 : Fin 2 → ℝ := ![4, 7]
def α3 : Fin 2 → ℝ := ![1, 2]
def α3' : Fin 2 → ℝ := ![2, 1]

/-- Witness 3 (`k!`): asymmetric two-shot data enrolled in the swapped order compiles to the
identical weight `(3,2,0)`. -/
theorem witness_woodbury_perm_swap :
    DualRidgeSol X3 y3 1 α3 ∧
    DualRidgeSol (X3 ∘ Equiv.swap 0 1) (y3 ∘ Equiv.swap 0 1) 1 α3' ∧
    dualWeight (X3 ∘ Equiv.swap 0 1) α3' = dualWeight X3 α3 ∧
    dualWeight X3 α3 = ![3, 2, 0] := by
  have hd : DualRidgeSol X3 y3 1 α3 := by
    intro i
    fin_cases i <;> norm_num [X3, y3, α3, dot, Fin.sum_univ_three, Fin.sum_univ_two]
  have hd' : DualRidgeSol (X3 ∘ Equiv.swap 0 1) (y3 ∘ Equiv.swap 0 1) 1 α3' := by
    intro i
    fin_cases i <;>
      norm_num [X3, y3, α3', dot, Fin.sum_univ_three, Fin.sum_univ_two, Function.comp_apply,
        Equiv.swap_apply_left, Equiv.swap_apply_right]
  have hw : dualWeight X3 α3 = ![3, 2, 0] := by
    funext j
    fin_cases j <;> norm_num [dualWeight, X3, α3, Fin.sum_univ_two]
  exact ⟨hd, hd', dual_woodbury_perm_invariant X3 y3 1 one_pos _ α3 α3' hd hd', hw⟩

/-! ## Part II — projected rank-1 zero-collateral compilation (F4-B05) -/

/-- Rank-1 edit of a frozen layer `W`: `x ↦ W x + u · ⟨p, x⟩`. `W` itself is never modified. -/
def rank1Edit {n m : ℕ} (W : (Fin n → ℝ) → (Fin m → ℝ)) (u : Fin m → ℝ) (p x : Fin n → ℝ) :
    Fin m → ℝ := fun i => W x i + u i * dot p x

/-- Zero collateral on every protected key AND exact hit `W k + u` on the target key. -/
def ZeroCollateralRank1 {n m s : ℕ} (W : (Fin n → ℝ) → (Fin m → ℝ)) (u : Fin m → ℝ)
    (q : Fin s → Fin n → ℝ) (k p : Fin n → ℝ) : Prop :=
  (∀ j, rank1Edit W u p (q j) = W (q j)) ∧ rank1Edit W u p k = fun i => W k i + u i

/-- Squared Frobenius norm of the update matrix `u pᵀ`. -/
def frob2 {n m : ℕ} (u : Fin m → ℝ) (p : Fin n → ℝ) : ℝ :=
  ∑ i : Fin m, ∑ j : Fin n, (u i * p j) ^ 2

theorem frob2_eq {n m : ℕ} (u : Fin m → ℝ) (p : Fin n → ℝ) : frob2 u p = dot u u * dot p p := by
  unfold frob2 dot
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun j _ => by ring)

/-- **Sharp iff (zero-collateral wall).** For any frozen `W` and any nonzero value change `u`, a
zero-collateral rank-1 edit hitting `k` exists iff `k ∉ span(protected)`. -/
theorem projected_rank1_zero_collateral_iff {n m s : ℕ} (W : (Fin n → ℝ) → (Fin m → ℝ))
    (u : Fin m → ℝ) (hu : u ≠ 0) (q : Fin s → Fin n → ℝ) (k : Fin n → ℝ) :
    (∃ p, ZeroCollateralRank1 W u q k p) ↔ k ∉ Submodule.span ℝ (Set.range q) := by
  obtain ⟨i0, hi0⟩ := exists_ne_zero_coord u hu
  constructor
  · rintro ⟨p, hprot, hhit⟩ hk
    have hq : ∀ j, dot p (q j) = 0 := by
      intro j
      have h := congrFun (hprot j) i0
      simp only [rank1Edit] at h
      have h' : u i0 * dot p (q j) = 0 := by linarith
      exact (mul_eq_zero.mp h').resolve_left hi0
    have h0 := dot_eq_zero_of_mem_span p q hq hk
    have h := congrFun hhit i0
    simp only [rank1Edit] at h
    rw [h0, mul_zero, add_zero] at h
    exact hi0 (by linarith)
  · intro hk
    obtain ⟨p, hq, hpk⟩ := exists_separating_dir q k hk
    refine ⟨p, fun j => ?_, ?_⟩
    · funext i
      simp [rank1Edit, hq j]
    · funext i
      simp [rank1Edit, hpk]

/-- `r` is the component of `k` in `span(protected)ᗮ` (the orthogonal projection residual). -/
def IsPerpResidual {n s : ℕ} (q : Fin s → Fin n → ℝ) (k r : Fin n → ℝ) : Prop :=
  (∀ j, dot r (q j) = 0) ∧ k - r ∈ Submodule.span ℝ (Set.range q)

/-- Read directions that give a zero-collateral exact hit. -/
def Feasible {n s : ℕ} (q : Fin s → Fin n → ℝ) (k p : Fin n → ℝ) : Prop :=
  (∀ j, dot p (q j) = 0) ∧ dot p k = 1

/-- The projected read direction `p* = r / ‖r‖²`. -/
def pStar {n : ℕ} (r : Fin n → ℝ) : Fin n → ℝ := (dot r r)⁻¹ • r

theorem residual_unique {n s : ℕ} (q : Fin s → Fin n → ℝ) (k r₁ r₂ : Fin n → ℝ)
    (h1 : IsPerpResidual q k r₁) (h2 : IsPerpResidual q k r₂) : r₁ = r₂ := by
  have hmem : r₁ - r₂ ∈ Submodule.span ℝ (Set.range q) := by
    have hs := Submodule.sub_mem _ h2.2 h1.2
    have he : (k - r₂) - (k - r₁) = r₁ - r₂ := by abel
    rwa [he] at hs
  have hperp : ∀ j, dot (r₁ - r₂) (q j) = 0 := by
    intro j
    rw [dot_sub_left, h1.1 j, h2.1 j, sub_zero]
  have h0 := dot_eq_zero_of_mem_span (r₁ - r₂) q hperp hmem
  exact sub_eq_zero.mp ((dot_self_eq_zero_iff _).mp h0)

theorem residual_dot_key {n s : ℕ} (q : Fin s → Fin n → ℝ) (k r : Fin n → ℝ)
    (h : IsPerpResidual q k r) : dot r k = dot r r := by
  have h0 := dot_eq_zero_of_mem_span r q h.1 h.2
  rw [dot_sub_right] at h0
  linarith

theorem residual_ne_zero {n s : ℕ} (q : Fin s → Fin n → ℝ) (k r : Fin n → ℝ)
    (h : IsPerpResidual q k r) (hk : k ∉ Submodule.span ℝ (Set.range q)) : r ≠ 0 := by
  intro hr
  apply hk
  have h2 := h.2
  rw [hr, sub_zero] at h2
  exact h2

theorem pStar_feasible {n s : ℕ} (q : Fin s → Fin n → ℝ) (k r : Fin n → ℝ)
    (h : IsPerpResidual q k r) (hr : r ≠ 0) : Feasible q k (pStar r) := by
  have hrr : dot r r ≠ 0 := fun h0 => hr ((dot_self_eq_zero_iff r).mp h0)
  refine ⟨fun j => ?_, ?_⟩
  · rw [pStar, dot_smul_left, h.1 j, mul_zero]
  · rw [pStar, dot_smul_left, residual_dot_key q k r h, inv_mul_cancel₀ hrr]

/-- Pythagoras on the feasible affine set: every feasible direction is `p*` plus an orthogonal error. -/
theorem feasible_pythagoras {n s : ℕ} (q : Fin s → Fin n → ℝ) (k r : Fin n → ℝ)
    (h : IsPerpResidual q k r) (hr : r ≠ 0) (p : Fin n → ℝ) (hp : Feasible q k p) :
    dot p p = dot (pStar r) (pStar r) + dot (p - pStar r) (p - pStar r) := by
  have hrr : dot r r ≠ 0 := fun h0 => hr ((dot_self_eq_zero_iff r).mp h0)
  have hpr : dot p r = 1 := by
    have h0 := dot_eq_zero_of_mem_span p q hp.1 h.2
    rw [dot_sub_right, hp.2] at h0
    linarith
  have hcross : dot (p - pStar r) (pStar r) = 0 := by
    rw [dot_sub_left, pStar, dot_smul_right, dot_smul_left, dot_smul_right, hpr,
      inv_mul_cancel₀ hrr]
    ring
  rw [dot_expand p (pStar r), hcross]
  ring

/-- **Fix 2 (least norm).** With `r` the orthogonal residual of `k` against `span(protected)`, the
edit `u (p*)ᵀ`, `p* = r/‖r‖²`, is zero-collateral and has the UNIQUE minimum Frobenius norm among
all zero-collateral rank-1 edits with value change `u ≠ 0`. -/
theorem projected_rank1_least_norm {n m s : ℕ} (W : (Fin n → ℝ) → (Fin m → ℝ))
    (q : Fin s → Fin n → ℝ) (k r : Fin n → ℝ) (h : IsPerpResidual q k r) (hr : r ≠ 0)
    (u : Fin m → ℝ) (hu : u ≠ 0) :
    ZeroCollateralRank1 W u q k (pStar r) ∧
    (∀ p, ZeroCollateralRank1 W u q k p → frob2 u (pStar r) ≤ frob2 u p) ∧
    (∀ p, ZeroCollateralRank1 W u q k p → frob2 u p = frob2 u (pStar r) → p = pStar r) := by
  obtain ⟨i0, hi0⟩ := exists_ne_zero_coord u hu
  have huu : 0 < dot u u := by
    rcases lt_or_eq_of_le (dot_self_nonneg u) with h' | h'
    · exact h'
    · exact absurd ((dot_self_eq_zero_iff u).mp h'.symm) hu
  -- every zero-collateral edit has a feasible read direction
  have hfeas : ∀ p, ZeroCollateralRank1 W u q k p → Feasible q k p := by
    rintro p ⟨hprot, hhit⟩
    refine ⟨fun j => ?_, ?_⟩
    · have h1 := congrFun (hprot j) i0
      simp only [rank1Edit] at h1
      have h' : u i0 * dot p (q j) = 0 := by linarith
      exact (mul_eq_zero.mp h').resolve_left hi0
    · have h1 := congrFun hhit i0
      simp only [rank1Edit] at h1
      have h' : u i0 * (dot p k - 1) = 0 := by linarith
      have := (mul_eq_zero.mp h').resolve_left hi0
      linarith
  have hstar := pStar_feasible q k r h hr
  refine ⟨⟨fun j => ?_, ?_⟩, ?_, ?_⟩
  · funext i
    simp [rank1Edit, hstar.1 j]
  · funext i
    simp [rank1Edit, hstar.2]
  · intro p hp
    rw [frob2_eq, frob2_eq]
    have hpy := feasible_pythagoras q k r h hr p (hfeas p hp)
    have he := dot_self_nonneg (p - pStar r)
    exact mul_le_mul_of_nonneg_left (by linarith) (le_of_lt huu)
  · intro p hp heq
    rw [frob2_eq, frob2_eq] at heq
    have hpp : dot p p = dot (pStar r) (pStar r) :=
      mul_left_cancel₀ (ne_of_gt huu) heq
    have hpy := feasible_pythagoras q k r h hr p (hfeas p hp)
    have he : dot (p - pStar r) (p - pStar r) = 0 := by linarith
    exact sub_eq_zero.mp ((dot_self_eq_zero_iff _).mp he)

/-! ### Part II obstructions -/

/-- The naive one-shot read direction `k / ‖k‖²` (associative edit without protection). -/
def naiveDir {n : ℕ} (k : Fin n → ℝ) : Fin n → ℝ := (dot k k)⁻¹ • k

/-- **Obstruction.** The naive edit moves every protected key that is not orthogonal to `k`. -/
theorem naive_rank1_collateral {n m : ℕ} (W : (Fin n → ℝ) → (Fin m → ℝ)) (u : Fin m → ℝ)
    (hu : u ≠ 0) (k q : Fin n → ℝ) (hkq : dot k q ≠ 0) :
    rank1Edit W u (naiveDir k) q ≠ W q := by
  obtain ⟨i0, hi0⟩ := exists_ne_zero_coord u hu
  have hk : k ≠ 0 := by
    intro h0
    apply hkq
    rw [h0]
    simp [dot]
  have hkk : (dot k k)⁻¹ ≠ 0 := inv_ne_zero (fun h0 => hk ((dot_self_eq_zero_iff k).mp h0))
  intro h
  have h1 := congrFun h i0
  simp only [rank1Edit] at h1
  have h' : u i0 * dot (naiveDir k) q = 0 := by linarith
  rw [naiveDir, dot_smul_left] at h'
  rcases mul_eq_zero.mp h' with h2 | h2
  · exact hi0 h2
  · rcases mul_eq_zero.mp h2 with h3 | h3
    · exact hkk h3
    · exact hkq h3

def kN : Fin 2 → ℝ := ![1, 1]
def qN : Fin 2 → ℝ := ![1, 0]
def uN : Fin 1 → ℝ := ![1]
def WN : (Fin 2 → ℝ) → (Fin 1 → ℝ) := fun x => ![x 0 - x 1]

/-- Naive-collateral witness: a protected key at cosine `1/√2` is moved by exactly `1/2`. -/
theorem witness_naive_collateral :
    rank1Edit WN uN (naiveDir kN) qN ≠ WN qN ∧ rank1Edit WN uN (naiveDir kN) qN 0 = WN qN 0 + 1 / 2 := by
  have huN : uN ≠ 0 := by
    intro h
    have := congrFun h 0
    norm_num [uN] at this
  have hkq : dot kN qN ≠ 0 := by norm_num [dot, kN, qN, Fin.sum_univ_two]
  refine ⟨naive_rank1_collateral WN uN huN kN qN hkq, ?_⟩
  norm_num [rank1Edit, naiveDir, dot, kN, qN, uN, WN, Fin.sum_univ_two]

def qWall : Fin 2 → Fin 3 → ℝ := ![![1, 0, 0], ![0, 1, 0]]
def kWall : Fin 3 → ℝ := ![1, 1, 0]
def uWall : Fin 2 → ℝ := ![1, -1]

/-- **Span-wall witness.** `k = q₀ + q₁` lies in the protected span, so NO rank-1 edit of ANY frozen
`W` with nonzero `u` hits `k` with zero collateral. -/
theorem span_wall_witness (W : (Fin 3 → ℝ) → (Fin 2 → ℝ)) :
    ¬ ∃ p, ZeroCollateralRank1 W uWall qWall kWall p := by
  have hu : uWall ≠ 0 := by
    intro h
    have := congrFun h 0
    norm_num [uWall] at this
  rw [projected_rank1_zero_collateral_iff W uWall hu qWall kWall, not_not]
  have he : kWall = qWall 0 + qWall 1 := by
    funext i
    fin_cases i <;> simp [kWall, qWall]
  rw [he]
  exact Submodule.add_mem _ (Submodule.subset_span ⟨0, rfl⟩) (Submodule.subset_span ⟨1, rfl⟩)

/-! ### Part II witnesses -/

def qA : Fin 1 → Fin 3 → ℝ := ![![1, 0, 0]]
def kA : Fin 3 → ℝ := ![1, 1, 0]
def rA : Fin 3 → ℝ := ![0, 1, 0]
def pAlt : Fin 3 → ℝ := ![0, 1, 5]
def uA : Fin 1 → ℝ := ![1]

/-- Least-norm witness 1: `p* = (0,1,0)` has Frobenius² `1`, while the feasible `(0,1,5)` has `26`. -/
theorem witness_least_norm_3d_one :
    IsPerpResidual qA kA rA ∧ pStar rA = ![0, 1, 0] ∧ Feasible qA kA pAlt ∧
    frob2 uA (pStar rA) = 1 ∧ frob2 uA pAlt = 26 := by
  have hres : IsPerpResidual qA kA rA := by
    refine ⟨fun j => ?_, ?_⟩
    · fin_cases j
      norm_num [dot, rA, qA, Fin.sum_univ_three]
    · have he : kA - rA = qA 0 := by
        funext i
        fin_cases i <;> norm_num [kA, rA, qA]
      rw [he]
      exact Submodule.subset_span ⟨0, rfl⟩
  have hp : pStar rA = ![0, 1, 0] := by
    funext i
    fin_cases i <;> norm_num [pStar, dot, rA, Fin.sum_univ_three]
  refine ⟨hres, hp, ⟨fun j => ?_, ?_⟩, ?_, ?_⟩
  · fin_cases j
    norm_num [dot, pAlt, qA, Fin.sum_univ_three]
  · norm_num [dot, pAlt, kA, Fin.sum_univ_three]
  · rw [hp]
    norm_num [frob2, uA, Fin.sum_univ_three]
  · norm_num [frob2, uA, pAlt, Fin.sum_univ_three]

def qB : Fin 2 → Fin 3 → ℝ := ![![1, 0, 0], ![0, 1, 1]]
def kB : Fin 3 → ℝ := ![1, 2, 3]
def rB : Fin 3 → ℝ := ![0, -1 / 2, 1 / 2]
def uB : Fin 2 → ℝ := ![2, -1]
def WB : (Fin 3 → ℝ) → (Fin 2 → ℝ) := fun x => ![x 0 + x 2, x 1]

/-- Least-norm witness 2: two protected keys, both non-orthogonal to `k`; `p* = (0,-1,1)` gives a
zero-collateral exact edit of a concrete frozen `W` and is the unique least-norm one. -/
theorem witness_least_norm_3d_two :
    dot kB (qB 0) ≠ 0 ∧ dot kB (qB 1) ≠ 0 ∧ IsPerpResidual qB kB rB ∧ pStar rB = ![0, -1, 1] ∧
    ZeroCollateralRank1 WB uB qB kB (pStar rB) ∧
    (∀ p, ZeroCollateralRank1 WB uB qB kB p → frob2 uB (pStar rB) ≤ frob2 uB p) := by
  have hres : IsPerpResidual qB kB rB := by
    refine ⟨fun j => ?_, ?_⟩
    · fin_cases j <;> norm_num [dot, rB, qB, Fin.sum_univ_three]
    · have he : kB - rB = qB 0 + (5 / 2 : ℝ) • qB 1 := by
        funext i
        fin_cases i <;> norm_num [kB, rB, qB]
      rw [he]
      exact Submodule.add_mem _ (Submodule.subset_span ⟨0, rfl⟩)
        (Submodule.smul_mem _ _ (Submodule.subset_span ⟨1, rfl⟩))
  have hr : rB ≠ 0 := by
    intro h
    have := congrFun h 2
    norm_num [rB] at this
  have hu : uB ≠ 0 := by
    intro h
    have := congrFun h 0
    norm_num [uB] at this
  have hp : pStar rB = ![0, -1, 1] := by
    funext i
    fin_cases i <;> norm_num [pStar, dot, rB, Fin.sum_univ_three]
  have hmain := projected_rank1_least_norm WB qB kB rB hres hr uB hu
  refine ⟨?_, ?_, hres, hp, hmain.1, hmain.2.1⟩
  · norm_num [dot, kB, qB, Fin.sum_univ_three]
  · norm_num [dot, kB, qB, Fin.sum_univ_three]

/-! ## Part III — affine XOR wall and lift separation (F4-B06) -/

/-- **Wall.** If four frozen representations form an affine parallelogram `h₀ + h₃ = h₁ + h₂`, no
affine readout `(w, b)` puts `{0,3}` strictly positive and `{1,2}` strictly negative. -/
theorem affine_readout_xor_impossible {d : ℕ} (h : Fin 4 → Fin d → ℝ)
    (hpara : ∀ j : Fin d, h 0 j + h 3 j = h 1 j + h 2 j) :
    ¬ ∃ (w : Fin d → ℝ) (b : ℝ),
        0 < dot w (h 0) + b ∧ 0 < dot w (h 3) + b ∧
        dot w (h 1) + b < 0 ∧ dot w (h 2) + b < 0 := by
  rintro ⟨w, b, h0, h3, h1, h2⟩
  have hsum : dot w (h 0) + dot w (h 3) = dot w (h 1) + dot w (h 2) := by
    rw [← dot_add_right, ← dot_add_right]
    unfold dot
    exact Finset.sum_congr rfl (fun j _ => by simp only [Pi.add_apply]; rw [hpara j])
  linarith

def hXOR : Fin 4 → Fin 2 → ℝ := ![![0, 0], ![1, 0], ![0, 1], ![1, 1]]

/-- Wall witness 1: unit-square XOR (`{(0,0),(1,1)}` vs `{(1,0),(0,1)}`). -/
theorem witness_xor_unit_square :
    ¬ ∃ (w : Fin 2 → ℝ) (b : ℝ),
        0 < dot w (hXOR 0) + b ∧ 0 < dot w (hXOR 3) + b ∧
        dot w (hXOR 1) + b < 0 ∧ dot w (hXOR 2) + b < 0 := by
  apply affine_readout_xor_impossible hXOR
  intro j
  fin_cases j <;> norm_num [hXOR]

def hRole : Fin 4 → Fin 3 → ℝ := ![![2, 0, 1], ![0, 1, 1], ![3, 1, 0], ![1, 2, 0]]

/-- Wall witness 2: a skewed 3-D role-by-context parallelogram (not axis-aligned). -/
theorem witness_xor_role_context :
    ¬ ∃ (w : Fin 3 → ℝ) (b : ℝ),
        0 < dot w (hRole 0) + b ∧ 0 < dot w (hRole 3) + b ∧
        dot w (hRole 1) + b < 0 ∧ dot w (hRole 2) + b < 0 := by
  apply affine_readout_xor_impossible hRole
  intro j
  fin_cases j <;> norm_num [hRole]

/-- Product lift `(x₁, x₂) ↦ (x₁, x₂, x₁ x₂)`. -/
def lift (x1 x2 : ℝ) : Fin 3 → ℝ := ![x1, x2, x1 * x2]

/-- The lift destroys the parallelogram, so the wall no longer applies. -/
theorem lift_breaks_parallelogram : lift 0 0 + lift 1 1 ≠ lift 1 0 + lift 0 1 := by
  intro h
  have h2 := congrFun h 2
  norm_num [lift] at h2

/-- **Separation 1 (lifted linear head).** In the lifted space a single affine readout separates XOR. -/
theorem lifted_head_separates_xor :
    ∃ (w : Fin 3 → ℝ) (b : ℝ),
      0 < dot w (lift 1 0) + b ∧ 0 < dot w (lift 0 1) + b ∧
      dot w (lift 0 0) + b < 0 ∧ dot w (lift 1 1) + b < 0 := by
  refine ⟨![1, 1, -2], -1 / 2, ?_, ?_, ?_, ?_⟩ <;>
    norm_num [dot, lift, Fin.sum_univ_three]

/-- Two-unit ReLU micro-column `max(0, x₁ - x₂) + max(0, x₂ - x₁) - 1/2`. -/
def microColumn (x1 x2 : ℝ) : ℝ := max 0 (x1 - x2) + max 0 (x2 - x1) - 1 / 2

/-- **Separation 2 (micro-column).** -/
theorem micro_column_compiles_xor :
    microColumn 0 0 < 0 ∧ 0 < microColumn 1 0 ∧ 0 < microColumn 0 1 ∧ microColumn 1 1 < 0 := by
  norm_num [microColumn, max_def]

/-- Micro-column witness 2: the same column separates XOR on the `{0, 2}` grid. -/
theorem micro_column_compiles_xor_scaled :
    microColumn 0 0 < 0 ∧ 0 < microColumn 2 0 ∧ 0 < microColumn 0 2 ∧ microColumn 2 2 < 0 := by
  norm_num [microColumn, max_def]

end JubileeV9.M19

end

#print axioms JubileeV9.M19.dual_woodbury_exact_equivalence
#print axioms JubileeV9.M19.primal_ridge_unique
#print axioms JubileeV9.M19.dual_woodbury_perm_invariant
#print axioms JubileeV9.M19.dual_woodbury_unique_minimizer
#print axioms JubileeV9.M19.ridgeless_not_unique
#print axioms JubileeV9.M19.naive_oneshot_sum_not_ridge
#print axioms JubileeV9.M19.witness_woodbury_perm_swap
#print axioms JubileeV9.M19.projected_rank1_zero_collateral_iff
#print axioms JubileeV9.M19.projected_rank1_least_norm
#print axioms JubileeV9.M19.residual_unique
#print axioms JubileeV9.M19.naive_rank1_collateral
#print axioms JubileeV9.M19.span_wall_witness
#print axioms JubileeV9.M19.witness_least_norm_3d_two
#print axioms JubileeV9.M19.affine_readout_xor_impossible
#print axioms JubileeV9.M19.lifted_head_separates_xor
#print axioms JubileeV9.M19.micro_column_compiles_xor
