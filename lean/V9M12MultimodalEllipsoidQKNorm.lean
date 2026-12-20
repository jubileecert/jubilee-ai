import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.List.Perm.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FinCases

/-!
# V9-M12 — Modality-Keyed Conjugate Robes, Partitioned Multimodal OOD Ellipsoids & QK-Norm Non-Interference

Jubilee AI v9.0 (*Operation Frontier Drop-In*), Stage-2 Miner `V9-M12` (Domain F2, Track-B 06/21).
Self-contained Lean 4.36.0 + targeted-Mathlib module (`autoImplicit false`, zero imports of other
Jubilee files, zero escape hatches, zero custom axioms).

This module unifies Claude `F2-B08` and Track-B `F2-B08`/`F2-B09` into a complete formal theory with
obstruction countermodels, exact `Upper == Lower` (`iff`) characterizations, constructive fixes,
and at least two concrete nontrivial realizability witnesses per main fix:

* **Part 1 — Modality-Keyed Weighted-RMSNorm Conjugate Robes (`F2-B08`):**
  - `modality_mismatch_breaks_intertwiner`: Calibrating a conjugate robe on text RMSNorm gains
    breaks vision/audio equivariance.
  - `modality_conj_intertwines_iff_ratio_commutes` & `modality_swap_intertwines_iff_proportional`:
    Exact `Upper == Lower` (`iff`) law proving cross-modality conjugation intertwines **iff** the
    pre-norm isometry commutes with the diagonal gain-ratio matrix `diag(γ_tok / γ_cal)`.
  - `modality_keyed_conj_exact`, `modality_keyed_householder_exact`,
    `modality_keyed_conj_noninterference`: Explicit modality keying restores exact conjugate
    RMSNorm commutation, exact `Hot == Cold` involution, and cross-modal non-interference
    (+ 2 concrete witnesses: `modality_conj_witness_1`, `modality_conj_witness_2`).

* **Part 2 — Partitioned Multimodal OOD Ellipsoids, Scale-Bleed & Norm-Floor Calibration (`F2-B08`):**
  - `pooled_ellipsoid_cross_modal_bleed` & `pooled_ellipsoid_universal_bleed`: Pooling multimodal
    covariances inflates eigenvalues along high-variance modality axes, leaking OOD activations
    from lower-variance modalities in any dimension `d`.
  - `single_ellipsoid_cannot_separate_scales` & `modality_blind_gate_impossibility`: Proverbs 30
    impossibility walls proving no single unpartitioned ellipsoid or modality-blind predicate can
    separate overlapping/nested cross-modal support scales.
  - `unnormalized_gate_scale_bleed` & `cosine_gate_scale_invariant`: Unnormalized linear gates
    bleed under radial scale inflation, whereas normalized cosine gates are scale-invariant.
  - `rmsnorm_low_norm_amplification_witness` & `norm_floor_deposit_equalization`: Low-norm audio
    streams amplify pre-norm deposits under RMSNorm; RMS-proportional scaling equalizes the
    orthogonal post-norm jump identically across modalities.
  - `modality_partitioned_zero_bleed`: Discrete modality-partitioned routing achieves zero
    cross-modal bleed, unconditional `SAFETY` dominance, exact `k!` skill-order invariance, and
    exact `Hot == Cold` excision (+ 2 witnesses: `modality_partition_witness_1`,
    `modality_partition_witness_2`).

* **Part 3 — QK-Norm Radial-Delta Annihilation, Orthogonal Attenuation & Post-QK-Norm Block-`SO(2)`
  Phase-Robe Non-Interference (`F2-B09`):**
  - `qknorm_annihilates_radial_delta` & `qknorm_pos_eps_radial_collapse`: QK-Norm annihilates any
    pure radial perturbation `α • x` (`1 + α > 0`) identically at `ε = 0`, and collapses it strictly
    to stabilizer shrinkage `ε ↦ ε / (1 + α)^2` at `ε > 0`.
  - `qknorm_orthogonal_attenuation_exact`, `qknorm_orthogonal_attenuation_pos_eps`,
    `qknorm_orthogonal_attenuation_obstruction`, `qknorm_no_attenuation_iff_zero`: Exact closed-form
    attenuation factor `1 / √(1 + ‖δ‖² / ‖x‖²)` for orthogonal pre-norm deltas and exact `iff`
    impossibility wall proving zero cross-skill attenuation occurs iff `δ₂ = 0`.
  - `blockSO2_isometry_and_unit_norm`, `blockSO2_commutes_rope_and_shift_invariant`,
    `qknorm_post_norm_phase_robe_noninterference`, `blockSO2_weighted_qknorm_conj_exact`: Multi-plane
    post-QK-Norm Block-`SO(2)` phase robes preserve exact Euclidean/unit-RMS norm and per-plane
    amplitudes, commute with QK-Norm and multi-frequency RoPE/YaRN, achieve Abelian `k!`
    non-interference, and invert cleanly for exact `Hot == Cold` (+ 2 witnesses:
    `qknorm_phase_robe_witness_1`, `qknorm_phase_robe_witness_2`).

Scope note (Proverbs 30): All theorems govern exact real arithmetic over the formalized algebraic
models. Floating-point rounding and live multi-GPU frontier model measurements are outside the Lean
kernel proof (`[UNMEASURED - ABSTAIN]` on live multi-GPU hardware; CPU numerical checks live in
`verify.py`).
-/

set_option autoImplicit false

namespace V9M12

open scoped BigOperators
open Finset

noncomputable section

/-! ## Part 0 — Euclidean, RMSNorm, Diagonal Gain & Block-`SO(2)` Primitives -/

/-- Real vectors of dimension `d`. -/
abbrev Vec (d : ℕ) := Fin d → ℝ

/-- Euclidean inner product on `ℝ^d`. -/
def dot {d : ℕ} (u v : Vec d) : ℝ := ∑ i : Fin d, u i * v i

/-- Squared Euclidean norm `‖u‖²`. -/
def normSq {d : ℕ} (u : Vec d) : ℝ := dot u u

/-- Root-mean-square denominator `rms_ε(x) = √(‖x‖² / d + ε)`. -/
def rms {d : ℕ} (ε : ℝ) (x : Vec d) : ℝ :=
  Real.sqrt (normSq x / (d : ℝ) + ε)

/-- Unweighted RMSNorm (and QK-Norm without affine gain): `x / rms_ε(x)`. -/
def rmsNorm {d : ℕ} (ε : ℝ) (x : Vec d) : Vec d :=
  fun j => x j / rms ε x

/-- Diagonal gain action `Γ x = γ ⊙ x`. -/
def gam {d : ℕ} (γ x : Vec d) : Vec d :=
  fun j => γ j * x j

/-- Inverse diagonal gain action `Γ⁻¹ y = y ⊘ γ`. -/
def gamInv {d : ℕ} (γ y : Vec d) : Vec d :=
  fun j => y j / γ j

/-- Weighted RMSNorm `wrms γ ε x = γ ⊙ x / rms_ε(x)`. -/
def wrms {d : ℕ} (γ : Vec d) (ε : ℝ) (x : Vec d) : Vec d :=
  fun j => γ j * x j / rms ε x

/-- Coordinatewise gain ratio `γ_tok ⊘ γ_cal`. -/
def gainRatio {d : ℕ} (γTok γCal : Vec d) : Vec d :=
  fun j => γTok j / γCal j

/-- Post-norm conjugate robe `Γ R Γ⁻¹` calibrated for gain `γ`. -/
def conjRobe {d : ℕ} (γ : Vec d) (R : Vec d → Vec d) (y : Vec d) : Vec d :=
  gam γ (R (gamInv γ y))

/-- Euclidean isometry predicate on `ℝ^d`. -/
def IsIsometric {d : ℕ} (R : Vec d → Vec d) : Prop :=
  ∀ x : Vec d, normSq (R x) = normSq x

/-- Scalar homogeneity predicate on `ℝ^d`. -/
def IsHomogeneous {d : ℕ} (R : Vec d → Vec d) : Prop :=
  ∀ (c : ℝ) (x : Vec d), R (c • x) = c • R x

/-- Householder reflection `H_u(x) = x − (2⟨u,x⟩ / ‖u‖²) u`. -/
def householder {d : ℕ} (u x : Vec d) : Vec d :=
  fun j => x j - (2 * dot u x / normSq u) * u j

/-- 2D coordinate swap `swap2 (x₀, x₁) = (x₁, x₀)` (Householder reflection with `u = (1, -1)`). -/
def swap2 (x : Vec 2) : Vec 2 := ![x 1, x 0]

/-- General `d`-dimensional diagonal Mahalanobis squared radius `∑ x_i² / σ_i`. -/
def mahalDiag {d : ℕ} (σ x : Vec d) : ℝ :=
  ∑ i : Fin d, (x i) ^ 2 / σ i

/-- 2D planar rotation `R(φ) ∈ SO(2)`. -/
def rot2 (φ : ℝ) (x : Vec 2) : Vec 2 :=
  ![Real.cos φ * x 0 - Real.sin φ * x 1, Real.sin φ * x 0 + Real.cos φ * x 1]

/-- Multi-plane vector `ℝ^{2k}` arranged as `k` 2D RoPE / QK-Norm planes. -/
abbrev BlockVec (k : ℕ) := Fin k → Vec 2

/-- Inner product across `k` 2D planes. -/
def bdot {k : ℕ} (u v : BlockVec k) : ℝ :=
  ∑ p : Fin k, dot (u p) (v p)

/-- Squared Euclidean norm across `k` 2D planes. -/
def bnormSq {k : ℕ} (u : BlockVec k) : ℝ := bdot u u

/-- Multi-plane RMS denominator `√(‖x‖² / (2k) + ε)`. -/
def brms {k : ℕ} (ε : ℝ) (x : BlockVec k) : ℝ :=
  Real.sqrt (bnormSq x / ((2 * k : ℕ) : ℝ) + ε)

/-- Multi-plane QK-Norm `x / brms_ε(x)`. -/
def brmsNorm {k : ℕ} (ε : ℝ) (x : BlockVec k) : BlockVec k :=
  fun p j => x p j / brms ε x

/-- Multi-plane weighted QK-Norm `γ ⊙ x / brms_ε(x)`. -/
def bwrms {k : ℕ} (γ : BlockVec k) (ε : ℝ) (x : BlockVec k) : BlockVec k :=
  fun p j => γ p j * x p j / brms ε x

/-- Multi-plane Block-`SO(2)` Phase Robe `⨁_{p=1}^k R(φ_p)`. -/
def blockSO2 {k : ℕ} (φ : Fin k → ℝ) (x : BlockVec k) : BlockVec k :=
  fun p => rot2 (φ p) (x p)

/-- Multi-frequency RoPE / YaRN operator at position `pos` with per-plane frequencies `θ`. -/
def ropeBlock {k : ℕ} (θ : Fin k → ℝ) (pos : ℝ) (x : BlockVec k) : BlockVec k :=
  blockSO2 (fun p => pos * θ p) x

/-- Multi-plane conjugate operator `Γ U Γ⁻¹` calibrated for block gain `γ`. -/
def conjBlock {k : ℕ} (γ : BlockVec k) (U : BlockVec k → BlockVec k) (y : BlockVec k) :
    BlockVec k :=
  fun p j => γ p j * U (fun p' j' => y p' j' / γ p' j') p j

/-! ### Private Algebraic Helper Lemmas -/

private lemma normSq_nonneg {d : ℕ} (u : Vec d) : 0 ≤ normSq u := by
  unfold normSq dot
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (u i)

private lemma normSq_eq_zero_iff {d : ℕ} (u : Vec d) : normSq u = 0 ↔ u = 0 := by
  constructor
  · intro h
    funext i
    have hnn : ∀ j ∈ (Finset.univ : Finset (Fin d)), 0 ≤ u j * u j :=
      fun j _ => mul_self_nonneg (u j)
    have hz : u i * u i = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg hnn).mp h i (Finset.mem_univ i)
    exact mul_self_eq_zero.mp hz
  · rintro rfl
    simp [normSq, dot]

private lemma normSq_pos_of_ne_zero {d : ℕ} {u : Vec d} (hu : u ≠ 0) : 0 < normSq u :=
  lt_of_le_of_ne (normSq_nonneg u) (fun h => hu ((normSq_eq_zero_iff u).mp h.symm))

private lemma normSq_smul {d : ℕ} (c : ℝ) (x : Vec d) : normSq (c • x) = c ^ 2 * normSq x := by
  unfold normSq dot
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Pi.smul_apply, smul_eq_mul]
  ring

private lemma dot_comm {d : ℕ} (u v : Vec d) : dot u v = dot v u := by
  unfold dot
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

private lemma dot_add_right {d : ℕ} (u x y : Vec d) : dot u (x + y) = dot u x + dot u y := by
  unfold dot
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Pi.add_apply]
  ring

private lemma dot_add_left {d : ℕ} (u v x : Vec d) : dot (u + v) x = dot u x + dot v x := by
  rw [dot_comm, dot_add_right, dot_comm x u, dot_comm x v]

private lemma dot_sub_right {d : ℕ} (u x y : Vec d) : dot u (x - y) = dot u x - dot u y := by
  unfold dot
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Pi.sub_apply]
  ring

private lemma dot_sub_left {d : ℕ} (u v x : Vec d) : dot (u - v) x = dot u x - dot v x := by
  rw [dot_comm, dot_sub_right, dot_comm x u, dot_comm x v]

private lemma dot_smul_right {d : ℕ} (u x : Vec d) (c : ℝ) : dot u (c • x) = c * dot u x := by
  unfold dot
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Pi.smul_apply, smul_eq_mul]
  ring

private lemma dot_smul_left {d : ℕ} (u x : Vec d) (c : ℝ) : dot (c • u) x = c * dot u x := by
  rw [dot_comm, dot_smul_right, dot_comm]

private lemma normSq_add_of_orth {d : ℕ} {x δ : Vec d} (horth : dot x δ = 0) :
    normSq (x + δ) = normSq x + normSq δ := by
  unfold normSq
  rw [dot_add_left, dot_add_right, dot_add_right, dot_comm δ x, horth]
  ring

private lemma rms_pos {d : ℕ} {ε : ℝ} (hε : 0 < ε) (x : Vec d) : 0 < rms ε x := by
  apply Real.sqrt_pos.mpr
  have h1 : 0 ≤ normSq x / (d : ℝ) := div_nonneg (normSq_nonneg x) (Nat.cast_nonneg d)
  linarith

private lemma rms_zero_pos {d : ℕ} (hd : 0 < d) {x : Vec d} (hx : x ≠ 0) : 0 < rms 0 x := by
  apply Real.sqrt_pos.mpr
  have hn : 0 < normSq x := normSq_pos_of_ne_zero hx
  have hD : (0 : ℝ) < d := by exact_mod_cast hd
  rw [add_zero]
  exact div_pos hn hD

private lemma rms_zero_smul {d : ℕ} (c : ℝ) (x : Vec d) : rms 0 (c • x) = |c| * rms 0 x := by
  unfold rms
  rw [normSq_smul, add_zero, add_zero, mul_div_assoc, Real.sqrt_mul (sq_nonneg c),
    Real.sqrt_sq_eq_abs]

private lemma wrms_eq_smul {d : ℕ} (γ : Vec d) (ε : ℝ) (x : Vec d) :
    wrms γ ε x = (rms ε x)⁻¹ • gam γ x := by
  funext j
  simp only [wrms, gam, Pi.smul_apply, smul_eq_mul]
  ring

private lemma gam_smul {d : ℕ} (γ : Vec d) (c : ℝ) (x : Vec d) :
    gam γ (c • x) = c • gam γ x := by
  funext j
  simp only [gam, Pi.smul_apply, smul_eq_mul]
  ring

private lemma gamInv_smul {d : ℕ} (γ : Vec d) (c : ℝ) (x : Vec d) :
    gamInv γ (c • x) = c • gamInv γ x := by
  funext j
  simp only [gamInv, Pi.smul_apply, smul_eq_mul]
  ring

private lemma gamInv_gam {d : ℕ} {γ : Vec d} (hγ : ∀ j, γ j ≠ 0) (x : Vec d) :
    gamInv γ (gam γ x) = x := by
  funext j
  simp only [gam, gamInv]
  exact mul_div_cancel_left₀ (x j) (hγ j)

private lemma gam_gamInv {d : ℕ} {γ : Vec d} (hγ : ∀ j, γ j ≠ 0) (y : Vec d) :
    gam γ (gamInv γ y) = y := by
  funext j
  simp only [gam, gamInv]
  exact mul_div_cancel₀ (y j) (hγ j)

private lemma gam_injective {d : ℕ} {γ : Vec d} (hγ : ∀ j, γ j ≠ 0) :
    Function.Injective (gam γ) := by
  intro x y h
  rw [← gamInv_gam hγ x, ← gamInv_gam hγ y, h]

private lemma householder_eq {d : ℕ} (u x : Vec d) :
    householder u x = x - (2 * dot u x / normSq u) • u := by
  funext j
  simp only [householder, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]

private lemma householder_isometric {d : ℕ} (u : Vec d) (hu : normSq u ≠ 0) :
    IsIsometric (householder u) := by
  intro x
  rw [householder_eq]
  unfold normSq
  rw [dot_sub_left, dot_sub_right, dot_sub_right, dot_smul_left, dot_smul_right,
    dot_smul_right, dot_smul_left, dot_comm x u]
  have hcN : (2 * dot u x / normSq u) * normSq u = 2 * dot u x := div_mul_cancel₀ _ hu
  unfold normSq at hcN
  linear_combination (2 * dot u x / dot u u) * hcN

private lemma householder_homogeneous {d : ℕ} (u : Vec d) :
    IsHomogeneous (householder u) := by
  intro c x
  funext j
  simp only [householder, dot_smul_right, Pi.smul_apply, smul_eq_mul]
  ring

private lemma householder_involutive {d : ℕ} (u : Vec d) (hu : normSq u ≠ 0) (x : Vec d) :
    householder u (householder u x) = x := by
  have hdu : dot u (householder u x) = -dot u x := by
    rw [householder_eq, dot_sub_right, dot_smul_right]
    change dot u x - 2 * dot u x / normSq u * normSq u = -dot u x
    rw [div_mul_cancel₀ _ hu]
    ring
  funext j
  simp only [householder, hdu]
  ring

private lemma swap2_eq_householder (x : Vec 2) :
    swap2 x = householder ![1, -1] x := by
  have hnorm : normSq (![1, -1] : Vec 2) = 2 := by norm_num [normSq, dot, Fin.sum_univ_two]
  funext i
  fin_cases i <;>
    simp [swap2, householder, dot, hnorm, Fin.sum_univ_two]

private lemma swap2_isometric : IsIsometric swap2 := by
  intro x
  simp only [normSq, dot, swap2, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
  ring

private lemma swap2_homogeneous : IsHomogeneous swap2 := by
  intro c x
  funext i
  fin_cases i <;> simp [swap2]

private lemma rot2_add (α β : ℝ) (x : Vec 2) : rot2 α (rot2 β x) = rot2 (α + β) x := by
  funext i
  fin_cases i <;>
    simp [rot2, Real.cos_add, Real.sin_add] <;>
    ring

private lemma rot2_zero (x : Vec 2) : rot2 0 x = x := by
  funext i
  fin_cases i <;> simp [rot2, Real.cos_zero, Real.sin_zero]

private lemma rot2_isometry (φ : ℝ) (x : Vec 2) : normSq (rot2 φ x) = normSq x := by
  have hcs : Real.cos φ ^ 2 + Real.sin φ ^ 2 = 1 := Real.cos_sq_add_sin_sq φ
  simp only [normSq, dot, rot2, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
  linear_combination (x 0 * x 0 + x 1 * x 1) * hcs

private lemma dot_rot2_left (θ : ℝ) (x y : Vec 2) :
    dot (rot2 θ x) y = dot x (rot2 (-θ) y) := by
  simp only [dot, rot2, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
    Real.cos_neg, Real.sin_neg]
  ring

private lemma sqrt_9 : Real.sqrt 9 = 3 := by
  rw [show (9 : ℝ) = 3 ^ 2 by norm_num]; exact Real.sqrt_sq (by norm_num)

private lemma sqrt_81 : Real.sqrt 81 = 9 := by
  rw [show (81 : ℝ) = 9 ^ 2 by norm_num]; exact Real.sqrt_sq (by norm_num)

private lemma sqrt_289 : Real.sqrt 289 = 17 := by
  rw [show (289 : ℝ) = 17 ^ 2 by norm_num]; exact Real.sqrt_sq (by norm_num)

private lemma sqrt_361 : Real.sqrt 361 = 19 := by
  rw [show (361 : ℝ) = 19 ^ 2 by norm_num]; exact Real.sqrt_sq (by norm_num)

/-! ## Part 1 — Modality-Keyed Weighted-RMSNorm Conjugate Robes (`F2-B08`) -/

/-- **Obstruction 1 (`modality_mismatch_breaks_intertwiner`).**
Calibrating a conjugate Householder robe (`u = (1, -1)`, i.e. `swap2`) on text RMSNorm gain
`(1, 1)` and applying it to a vision token normalized with gain `(2, 1)` yields `(0, 2)` where
the true pre-norm robe yields `(0, 1)`, breaking weighted-RMSNorm equivariance for every `ε > 0`. -/
theorem modality_mismatch_breaks_intertwiner :
    wrms ![2, 1] (1 / 2) (swap2 ![1, 0]) = ![0, 1] ∧
    conjRobe ![1, 1] swap2 (wrms ![2, 1] (1 / 2) ![1, 0]) = ![0, 2] ∧
    ∀ ε : ℝ, 0 < ε →
      wrms ![2, 1] ε (swap2 ![1, 0]) ≠ conjRobe ![1, 1] swap2 (wrms ![2, 1] ε ![1, 0]) := by
  refine ⟨?_, ?_, ?_⟩
  · funext i
    fin_cases i <;> norm_num [wrms, rms, normSq, dot, swap2, Fin.sum_univ_two]
  · funext i
    fin_cases i <;> norm_num [conjRobe, gam, gamInv, wrms, rms, normSq, dot, swap2,
      Fin.sum_univ_two]
  · intro ε hε heq
    have h1 := congrFun heq 1
    have hrms_eq : rms ε ![0, 1] = rms ε ![1, 0] := by
      simpa [swap2] using (show rms ε (swap2 ![1, 0]) = rms ε ![1, 0] by
        unfold rms; rw [swap2_isometric])
    have hrpos : 0 < rms ε ![1, 0] := rms_pos hε ![1, 0]
    simp only [wrms, conjRobe, gam, gamInv, swap2, Matrix.cons_val_zero, Matrix.cons_val_one] at h1
    rw [hrms_eq] at h1
    have hne : rms ε ![1, 0] ≠ 0 := hrpos.ne'
    field_simp [hne] at h1
    norm_num at h1

/-- **`Upper == Lower` Intertwining Criterion (`modality_conj_intertwines_iff_ratio_commutes`).**
For any dimension `d`, `ε > 0`, nonzero gains `γCal, γTok`, and homogeneous Euclidean isometry `R`,
a `γCal`-calibrated conjugate robe intertwines `wrms γTok ε` **if and only if** `R` commutes with
the diagonal gain-ratio operator `diag(γTok ⊘ γCal)`. -/
theorem modality_conj_intertwines_iff_ratio_commutes {d : ℕ}
    (γTok γCal : Vec d) (hCal : ∀ j, γCal j ≠ 0) (ε : ℝ) (hε : 0 < ε)
    (R : Vec d → Vec d) (hIso : IsIsometric R) (hHom : IsHomogeneous R) :
    (∀ x : Vec d, wrms γTok ε (R x) = conjRobe γCal R (wrms γTok ε x)) ↔
      (∀ x : Vec d, gam (gainRatio γTok γCal) (R x) = R (gam (gainRatio γTok γCal) x)) := by
  have hgam_ratio : ∀ v : Vec d, gam γTok v = gam γCal (gam (gainRatio γTok γCal) v) := by
    intro v
    funext j
    simp only [gam, gainRatio]
    have hcj := hCal j
    field_simp
  have hgamInv_tok : ∀ v : Vec d, gamInv γCal (gam γTok v) = gam (gainRatio γTok γCal) v := by
    intro v
    funext j
    simp only [gam, gamInv, gainRatio]
    ring
  constructor
  · intro hI x
    have hx := hI x
    have hr : rms ε (R x) = rms ε x := by unfold rms; rw [hIso x]
    have hrpos : 0 < rms ε x := rms_pos hε x
    rw [wrms_eq_smul, wrms_eq_smul, hr] at hx
    unfold conjRobe at hx
    rw [gamInv_smul, hHom, gam_smul, hgamInv_tok, hgam_ratio] at hx
    have hcancel := smul_right_injective (Vec d) (inv_ne_zero hrpos.ne') hx
    exact gam_injective hCal hcancel
  · intro hComm x
    have hr : rms ε (R x) = rms ε x := by unfold rms; rw [hIso x]
    rw [wrms_eq_smul, wrms_eq_smul, hr]
    unfold conjRobe
    rw [gamInv_smul, hHom, gam_smul, hgamInv_tok, hgam_ratio, hComm x]

/-- **`Upper == Lower` Sharpness for Householder Swap (`modality_swap_intertwines_iff_proportional`).**
A text-calibrated Householder swap robe intertwines a foreign modality's weighted RMSNorm **iff**
the two modalities' gain vectors are proportional (`γTok 0 * γCal 1 = γTok 1 * γCal 0`). -/
theorem modality_swap_intertwines_iff_proportional
    (γTok γCal : Vec 2) (hCal : ∀ j, γCal j ≠ 0) (ε : ℝ) (hε : 0 < ε) :
    (∀ x : Vec 2, wrms γTok ε (swap2 x) = conjRobe γCal swap2 (wrms γTok ε x)) ↔
      γTok 0 * γCal 1 = γTok 1 * γCal 0 := by
  rw [modality_conj_intertwines_iff_ratio_commutes γTok γCal hCal ε hε swap2
    swap2_isometric swap2_homogeneous]
  have h0 := hCal 0
  have h1 := hCal 1
  constructor
  · intro hComm
    have he := congrFun (hComm ![0, 1]) 0
    simp only [gam, gainRatio, swap2, Matrix.cons_val_zero, Matrix.cons_val_one, mul_one] at he
    have hdiv : γTok 0 / γCal 0 = γTok 1 / γCal 1 := he
    exact (div_eq_div_iff h0 h1).mp hdiv
  · intro hprop x
    have hdiv : γTok 0 / γCal 0 = γTok 1 / γCal 1 := (div_eq_div_iff h0 h1).mpr hprop
    funext i
    fin_cases i <;> simp [gam, gainRatio, swap2, hdiv]

/-- **Constructive Fix 1 (`modality_keyed_conj_exact`).**
Keying the post-norm conjugate robe `Γ_m R_m Γ_m⁻¹` by the token's discrete modality tag `m : Fin M`
restores exact weighted-RMSNorm equivariance for every dimension `d`, every modality `m`, every
homogeneous isometry `R m`, every `ε : ℝ`, and every token `x : Vec d`. -/
theorem modality_keyed_conj_exact {M d : ℕ}
    (γ : Fin M → Vec d) (hγ : ∀ m j, γ m j ≠ 0)
    (R : Fin M → Vec d → Vec d)
    (hIso : ∀ m, IsIsometric (R m)) (hHom : ∀ m, IsHomogeneous (R m))
    (ε : ℝ) (m : Fin M) (x : Vec d) :
    wrms (γ m) ε (R m x) = conjRobe (γ m) (R m) (wrms (γ m) ε x) := by
  have hr : rms ε (R m x) = rms ε x := by unfold rms; rw [hIso m x]
  rw [wrms_eq_smul, wrms_eq_smul, hr]
  unfold conjRobe
  rw [gamInv_smul, hHom m, gam_smul, gamInv_gam (hγ m)]

/-- **Modality-Keyed Householder Specialization (`modality_keyed_householder_exact`).**
For any nonzero per-modality Householder axes `u m`, the modality-keyed conjugate Householder robe
satisfies BOTH exact weighted-RMSNorm equivariance AND exact pull-off involution (`Hot == Cold`). -/
theorem modality_keyed_householder_exact {M d : ℕ}
    (γ u : Fin M → Vec d) (hγ : ∀ m j, γ m j ≠ 0) (hu : ∀ m, normSq (u m) ≠ 0)
    (ε : ℝ) (m : Fin M) (x y : Vec d) :
    wrms (γ m) ε (householder (u m) x) =
      conjRobe (γ m) (householder (u m)) (wrms (γ m) ε x) ∧
    conjRobe (γ m) (householder (u m)) (conjRobe (γ m) (householder (u m)) y) = y := by
  refine ⟨modality_keyed_conj_exact γ hγ (fun k => householder (u k))
      (fun k => householder_isometric (u k) (hu k))
      (fun k => householder_homogeneous (u k)) ε m x, ?_⟩
  unfold conjRobe
  rw [gamInv_gam (hγ m), householder_involutive (u m) (hu m), gam_gamInv (hγ m)]

/-- **Cross-Modality Robe Non-Interference (`modality_keyed_conj_noninterference`).**
Enrolling, updating, or excising a conjugate robe on modality `mEdit ≠ mTarget` leaves `mTarget`'s
post-norm evaluation identically unchanged (`DelSHA == 0`). -/
theorem modality_keyed_conj_noninterference {M d : ℕ}
    (γ1 γ2 : Fin M → Vec d) (R1 R2 : Fin M → Vec d → Vec d)
    (mTarget : Fin M) (hγ : γ1 mTarget = γ2 mTarget) (hR : R1 mTarget = R2 mTarget)
    (y : Vec d) :
    conjRobe (γ1 mTarget) (R1 mTarget) y = conjRobe (γ2 mTarget) (R2 mTarget) y := by
  rw [hγ, hR]

/-- **Realizability Witness 1 for `modality_keyed_conj_exact`:**
Vision gain `![2, 1]` (`m = 1`) with Householder axis `u = ![1, -1]` (swap) restores exact
intertwining on `![1, 0]` (`= ![0, 1]`) and exact involution back to `wrms`. -/
theorem modality_conj_witness_1 :
    let γ : Fin 2 → Vec 2 := fun m => if m = 0 then ![1, 1] else ![2, 1]
    let u : Fin 2 → Vec 2 := fun _ => ![1, -1]
    wrms (γ 1) (1 / 2) (householder (u 1) ![1, 0]) =
      conjRobe (γ 1) (householder (u 1)) (wrms (γ 1) (1 / 2) ![1, 0]) ∧
    conjRobe (γ 1) (householder (u 1)) (wrms (γ 1) (1 / 2) ![1, 0]) = ![0, 1] ∧
    conjRobe (γ 1) (householder (u 1))
      (conjRobe (γ 1) (householder (u 1)) (wrms (γ 1) (1 / 2) ![1, 0])) =
      wrms (γ 1) (1 / 2) ![1, 0] := by
  intro γ u
  have hγ : ∀ m j, γ m j ≠ 0 := by
    intro m j; fin_cases m <;> fin_cases j <;> norm_num [γ]
  have hu : ∀ m, normSq (u m) ≠ 0 := by
    intro m; norm_num [normSq, dot, u, Fin.sum_univ_two]
  have hmain := modality_keyed_householder_exact γ u hγ hu (1 / 2) 1 ![1, 0]
    (wrms (γ 1) (1 / 2) ![1, 0])
  refine ⟨hmain.1, ?_, hmain.2⟩
  rw [← hmain.1]
  have hsw : householder (u 1) ![1, 0] = swap2 ![1, 0] := (swap2_eq_householder ![1, 0]).symm
  rw [hsw]
  funext i
  fin_cases i <;> norm_num [γ, wrms, rms, normSq, dot, swap2, Fin.sum_univ_two]

/-- **Realizability Witness 2 for `modality_keyed_conj_exact`:**
3D Audio gain `![3, -5, 2]` (with sign flip) and non-coordinate Householder axis `u = ![1, 2, -2]`
(`‖u‖² = 9`) satisfy exact intertwining and exact pull-off involution for every `ε` and `x`. -/
theorem modality_conj_witness_2 (ε : ℝ) (x : Vec 3) :
    let γ : Fin 3 → Vec 3 := fun m =>
      if m = 0 then ![1, 1, 1] else if m = 1 then ![2, 1, 4] else ![3, -5, 2]
    let u : Fin 3 → Vec 3 := fun _ => ![1, 2, -2]
    wrms (γ 2) ε (householder (u 2) x) =
      conjRobe (γ 2) (householder (u 2)) (wrms (γ 2) ε x) ∧
    conjRobe (γ 2) (householder (u 2))
      (conjRobe (γ 2) (householder (u 2)) (wrms (γ 2) ε x)) = wrms (γ 2) ε x := by
  intro γ u
  have hγ : ∀ m j, γ m j ≠ 0 := by
    intro m j; fin_cases m <;> fin_cases j <;> norm_num [γ]
  have hu : ∀ m, normSq (u m) ≠ 0 := by
    intro m; norm_num [normSq, dot, u, Fin.sum_univ_three]
  exact modality_keyed_householder_exact γ u hγ hu ε 2 x (wrms (γ 2) ε x)

/-! ## Part 2 — Partitioned Multimodal OOD Ellipsoids, Scale-Bleed & Norm-Floor Calibration -/

/-- **Obstruction 2 (`pooled_ellipsoid_cross_modal_bleed`).**
Pooling text variance `(1, 1)` with high-variance vision `(1, 99)` inflates the pooled ellipsoid
to `(1, 50)`, letting an OOD text activation `![0, 10]` that violates the text ellipsoid by `25×`
(`mahal_txt = 100 > 4`) slip inside the pooled boundary (`mahal_pool = 2 ≤ 4`). -/
theorem pooled_ellipsoid_cross_modal_bleed :
    let xOOD : Vec 2 := ![0, 10]
    let σTxt : Vec 2 := ![1, 1]
    let σVis : Vec 2 := ![1, 99]
    let σPool : Vec 2 := fun j => (σTxt j + σVis j) / 2
    mahalDiag σTxt xOOD = 100 ∧
    mahalDiag σPool xOOD = 2 ∧
    mahalDiag σTxt xOOD > 4 ∧
    mahalDiag σPool xOOD ≤ 4 := by
  norm_num [mahalDiag, Fin.sum_univ_two]

/-- **General `d`-Dimensional Pooled Ellipsoid Bleed (`pooled_ellipsoid_universal_bleed`).**
In any dimension `d`, for any threshold `τ > 0`, any convex pooling weight `w ∈ (0, 1)`, and any
coordinate `k` where modality B has strictly higher variance than modality A (`0 < σA k < σB k`),
there exists an activation `x` strictly OOD for modality A (`mahalDiag σA x > τ`) that is falsely
admitted by the pooled ellipsoid (`mahalDiag σPool x < τ`). -/
theorem pooled_ellipsoid_universal_bleed {d : ℕ}
    (σA σB : Vec d) (w τ : ℝ) (hw0 : 0 < w) (hw1 : w < 1) (hτ : 0 < τ)
    (k : Fin d) (hA : 0 < σA k) (hAB : σA k < σB k) :
    let σPool : Vec d := fun j => (1 - w) * σA j + w * σB j
    ∃ x : Vec d, τ < mahalDiag σA x ∧ mahalDiag σPool x < τ ∧ mahalDiag σB x < mahalDiag σPool x := by
  intro σPool
  have hPool_gt : σA k < σPool k := by
    dsimp [σPool]
    nlinarith
  have hPool_lt : σPool k < σB k := by
    dsimp [σPool]
    nlinarith
  have hPool_pos : 0 < σPool k := lt_trans hA hPool_gt
  let s : ℝ := τ * ((σA k + σPool k) / 2)
  have hs_pos : 0 < s := by
    dsimp [s]
    have : 0 < (σA k + σPool k) / 2 := by linarith
    exact mul_pos hτ this
  let x : Vec d := fun j => if j = k then Real.sqrt s else 0
  have hmahal : ∀ σ : Vec d, mahalDiag σ x = s / σ k := by
    intro σ
    unfold mahalDiag
    have hterm : ∀ i : Fin d, (x i) ^ 2 / σ i = if i = k then s / σ k else 0 := by
      intro i
      by_cases hi : i = k
      · subst hi
        simp only [x, ↓reduceIte, Real.sq_sqrt hs_pos.le]
      · simp [x, hi]
    simp_rw [hterm]
    simp
  refine ⟨x, ?_, ?_, ?_⟩
  · rw [hmahal σA]
    rw [lt_div_iff₀ hA]
    dsimp [s]
    nlinarith
  · rw [hmahal σPool]
    rw [div_lt_iff₀ hPool_pos]
    dsimp [s]
    nlinarith
  · rw [hmahal σB, hmahal σPool]
    exact div_lt_div_of_pos_left hs_pos hPool_pos hPool_lt

/-- **Proverbs 30 Impossibility Wall (`single_ellipsoid_cannot_separate_scales`).**
For any `τ > 0` and any coordinate `k` with `0 < σA k < σB k`, NO single unpartitioned positive
diagonal ellipsoid `σSingle` can accept every in-distribution modality-B point (`mahalDiag σB ≤ τ`)
while rejecting every OOD modality-A point (`mahalDiag σA > τ`). -/
theorem single_ellipsoid_cannot_separate_scales {d : ℕ}
    (σA σB : Vec d) (τ : ℝ) (hτ : 0 < τ)
    (k : Fin d) (hA : 0 < σA k) (hAB : σA k < σB k) :
    ¬ ∃ σSingle : Vec d,
      (∀ x : Vec d, mahalDiag σB x ≤ τ → mahalDiag σSingle x ≤ τ) ∧
      (∀ x : Vec d, τ < mahalDiag σA x → τ < mahalDiag σSingle x) := by
  rintro ⟨σSingle, hAccB, hRejA⟩
  have hB : 0 < σB k := lt_trans hA hAB
  let s : ℝ := τ * σB k
  have hs_pos : 0 < s := mul_pos hτ hB
  let x : Vec d := fun j => if j = k then Real.sqrt s else 0
  have hmahal : ∀ σ : Vec d, mahalDiag σ x = s / σ k := by
    intro σ
    unfold mahalDiag
    have hterm : ∀ i : Fin d, (x i) ^ 2 / σ i = if i = k then s / σ k else 0 := by
      intro i
      by_cases hi : i = k
      · subst hi
        simp only [x, ↓reduceIte, Real.sq_sqrt hs_pos.le]
      · simp [x, hi]
    simp_rw [hterm]
    simp
  have hxB : mahalDiag σB x ≤ τ := by
    rw [hmahal σB]
    dsimp [s]
    rw [mul_div_cancel_right₀ τ hB.ne']
  have hxA : τ < mahalDiag σA x := by
    rw [hmahal σA, lt_div_iff₀ hA]
    dsimp [s]
    nlinarith
  have h1 : mahalDiag σSingle x ≤ τ := hAccB x hxB
  have h2 : τ < mahalDiag σSingle x := hRejA x hxA
  linarith

/-- **Proverbs 30 Impossibility Wall (`modality_blind_gate_impossibility`).**
Whenever a vector `x` must be rejected under modality A and accepted under modality B, no
modality-blind predicate `P : Vec d → Bool` (whether ellipsoid, neural classifier, or linear gate)
can satisfy both specifications without an explicit modality tag. -/
theorem modality_blind_gate_impossibility {d : ℕ} (x : Vec d) :
    ¬ ∃ P : Vec d → Bool, P x = false ∧ P x = true := by
  rintro ⟨P, hf, ht⟩
  rw [hf] at ht
  cases ht

/-- **Obstruction (`unnormalized_gate_scale_bleed`).**
In any dimension `d`, any text-calibrated unnormalized linear gate `⟨g, x⟩ ≥ θ` (`θ > 0`) is
falsely opened by scaling any weakly aligned vector `u` (`0 < ⟨g, u⟩ < θ`) by `α = θ / ⟨g, u⟩ > 1`. -/
theorem unnormalized_gate_scale_bleed {d : ℕ} (g u : Vec d) (θ : ℝ)
    (hpos : 0 < dot g u) (hsmall : dot g u < θ) :
    let α : ℝ := θ / dot g u
    1 < α ∧ dot g (α • u) = θ := by
  intro α
  refine ⟨(one_lt_div hpos).mpr hsmall, ?_⟩
  rw [dot_smul_right]
  dsimp [α]
  exact div_mul_cancel₀ θ hpos.ne'

/-- **Constructive Scale Fix (`cosine_gate_scale_invariant`).**
Replacing an unnormalized linear gate with a normalized `rmsNorm 0` cosine gate eliminates pure
radial scale bleed identically for every positive scaling factor `c > 0`. -/
theorem cosine_gate_scale_invariant {d : ℕ} (g x : Vec d) (c : ℝ) (hc : 0 < c) :
    dot g (rmsNorm 0 (c • x)) = dot g (rmsNorm 0 x) := by
  have hnorm : rmsNorm 0 (c • x) = rmsNorm 0 x := by
    funext j
    simp only [rmsNorm, Pi.smul_apply, smul_eq_mul, rms_zero_smul, abs_of_pos hc]
    exact mul_div_mul_left (x j) (rms 0 x) hc.ne'
  rw [hnorm]

/-- **Obstruction (`rmsnorm_low_norm_amplification_witness`).**
Under identical additive pre-norm deposit `Δ = ![12, 0]` (`ε = 1`), a low-norm audio activation
`xLow = ![0, 4]` suffers more than `2×` larger post-RMSNorm jump (`4/3` vs `12/19`) than a
high-norm vision activation `xHigh = ![0, 24]`. -/
theorem rmsnorm_low_norm_amplification_witness :
    let xLow : Vec 2 := ![0, 4]
    let xHigh : Vec 2 := ![0, 24]
    let Δ : Vec 2 := ![12, 0]
    rmsNorm 1 (xLow + Δ) 0 - rmsNorm 1 xLow 0 = 4 / 3 ∧
    rmsNorm 1 (xHigh + Δ) 0 - rmsNorm 1 xHigh 0 = 12 / 19 ∧
    2 * (rmsNorm 1 (xHigh + Δ) 0 - rmsNorm 1 xHigh 0) <
      rmsNorm 1 (xLow + Δ) 0 - rmsNorm 1 xLow 0 := by
  intro xLow xHigh Δ
  have r1 : rms 1 (xLow + Δ) = 9 := by
    unfold rms
    rw [show normSq (xLow + Δ) / ((2 : ℕ) : ℝ) + 1 = 81 by
      norm_num [normSq, dot, xLow, Δ, Fin.sum_univ_two]]
    exact sqrt_81
  have r2 : rms 1 xLow = 3 := by
    unfold rms
    rw [show normSq xLow / ((2 : ℕ) : ℝ) + 1 = 9 by
      norm_num [normSq, dot, xLow, Fin.sum_univ_two]]
    exact sqrt_9
  have r3 : rms 1 (xHigh + Δ) = 19 := by
    unfold rms
    rw [show normSq (xHigh + Δ) / ((2 : ℕ) : ℝ) + 1 = 361 by
      norm_num [normSq, dot, xHigh, Δ, Fin.sum_univ_two]]
    exact sqrt_361
  have r4 : rms 1 xHigh = 17 := by
    unfold rms
    rw [show normSq xHigh / ((2 : ℕ) : ℝ) + 1 = 289 by
      norm_num [normSq, dot, xHigh, Fin.sum_univ_two]]
    exact sqrt_289
  have hlow : rmsNorm 1 (xLow + Δ) 0 - rmsNorm 1 xLow 0 = 4 / 3 := by
    unfold rmsNorm; rw [r1, r2]; norm_num [xLow, Δ]
  have hhigh : rmsNorm 1 (xHigh + Δ) 0 - rmsNorm 1 xHigh 0 = 12 / 19 := by
    unfold rmsNorm; rw [r3, r4]; norm_num [xHigh, Δ]
  refine ⟨hlow, hhigh, ?_⟩
  rw [hlow, hhigh]; norm_num

/-- **Constructive Norm-Floor Equalization (`norm_floor_deposit_equalization`).**
In any dimension `d > 0`, scaling an orthogonal pre-norm deposit `δ` (`x ⊥ δ` and `xRef ⊥ δ`)
by the modality RMS ratio `c = rms 0 x / rms 0 xRef` makes the post-RMSNorm orthogonal projection
`dot δ (rmsNorm 0 (x + c • δ))` identically equal across modalities of arbitrary RMS scale! -/
theorem norm_floor_deposit_equalization {d : ℕ} (hd : 0 < d)
    (x xRef δ : Vec d) (hx : x ≠ 0) (href : xRef ≠ 0)
    (horthX : dot x δ = 0) (horthRef : dot xRef δ = 0) :
    let c : ℝ := rms 0 x / rms 0 xRef
    dot δ (rmsNorm 0 (x + c • δ)) = dot δ (rmsNorm 0 (xRef + δ)) := by
  intro c
  have hrx : 0 < rms 0 x := rms_zero_pos hd hx
  have hrref : 0 < rms 0 xRef := rms_zero_pos hd href
  have hc_pos : 0 < c := div_pos hrx hrref
  have hd_pos : (0 : ℝ) < d := by exact_mod_cast hd
  have hsq_x : (rms 0 x) ^ 2 = normSq x / (d : ℝ) := by
    unfold rms
    rw [add_zero]
    exact Real.sq_sqrt (div_nonneg (normSq_nonneg x) hd_pos.le)
  have hsq_ref : (rms 0 xRef) ^ 2 = normSq xRef / (d : ℝ) := by
    unfold rms
    rw [add_zero]
    exact Real.sq_sqrt (div_nonneg (normSq_nonneg xRef) hd_pos.le)
  have hc_sq : c ^ 2 * normSq xRef = normSq x := by
    have h1 : normSq x = (rms 0 x) ^ 2 * (d : ℝ) := by
      rw [hsq_x, div_mul_cancel₀ _ hd_pos.ne']
    have h2 : normSq xRef = (rms 0 xRef) ^ 2 * (d : ℝ) := by
      rw [hsq_ref, div_mul_cancel₀ _ hd_pos.ne']
    dsimp [c]
    rw [h1, h2]
    field_simp [hrref.ne']
  have hnsq_lhs : normSq (x + c • δ) = c ^ 2 * normSq (xRef + δ) := by
    have horthC : dot x (c • δ) = 0 := by rw [dot_smul_right, horthX, mul_zero]
    rw [normSq_add_of_orth horthC, normSq_add_of_orth horthRef, normSq_smul, ← hc_sq]
    ring
  have hrms_lhs : rms 0 (x + c • δ) = c * rms 0 (xRef + δ) := by
    unfold rms
    rw [hnsq_lhs, add_zero, add_zero, mul_div_assoc, Real.sqrt_mul (sq_nonneg c),
      Real.sqrt_sq hc_pos.le]
  have hpull : ∀ v : Vec d, dot δ (rmsNorm 0 v) = dot δ v / rms 0 v := by
    intro v
    unfold dot rmsNorm
    simp_rw [div_eq_mul_inv]
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [hpull, hpull, dot_add_right, dot_add_right, dot_comm δ x, dot_comm δ xRef,
    horthX, horthRef, zero_add, zero_add, dot_smul_right, hrms_lhs]
  exact mul_div_mul_left (dot δ δ) (rms 0 (xRef + δ)) hc_pos.ne'

/-- Sum of an active skill-output list on token `x`. -/
def sumSkills {d : ℕ} (skills : List (Vec d → Vec d)) (x : Vec d) : Vec d :=
  skills.foldr (fun f acc => f x + acc) 0

private lemma sumSkills_perm {d : ℕ} {s1 s2 : List (Vec d → Vec d)} (hp : s1.Perm s2)
    (x : Vec d) : sumSkills s1 x = sumSkills s2 x := by
  induction hp with
  | nil => rfl
  | cons f _ ih =>
      simp only [sumSkills, List.foldr_cons]
      exact congrArg (fun v => f x + v) ih
  | swap f g l =>
      simp only [sumSkills, List.foldr_cons]
      funext j
      simp only [Pi.add_apply]
      ring
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- Discrete modality-partitioned OOD + skill + `SAFETY` evaluator (`M` modalities). -/
def modalityPartitionedEval {M d : ℕ}
    (acceptRule : Fin M → Vec d → Bool)
    (skillBank : Fin M → List (Vec d → Vec d))
    (baseOut : Vec d → Vec d)
    (safetyVeto : Vec d → Bool)
    (safeOut : Vec d)
    (m : Fin M) (x : Vec d) : Vec d :=
  if safetyVeto x then safeOut
  else if acceptRule m x then baseOut x + sumSkills (skillBank m) x
  else baseOut x

/-- **Constructive Fix 2 (`modality_partitioned_zero_bleed`).**
Partitioning OOD ellipsoids and skill banks by discrete modality tag `m : Fin M` with always-on
`SAFETY` dominance simultaneously guarantees:
1. **Zero cross-modal bleed:** Modifying any ellipsoid or skill bank on `mEdit ≠ mTarget` leaves
   `mTarget` identically unchanged (`DelSHA == 0`).
2. **Unconditional `SAFETY` dominance:** Whenever `safetyVeto x = true`, output is `safeOut`
   across every modality, ellipsoid, and skill bank.
3. **Exact `k!` order invariance:** Permuting `skillBank m` leaves output bit-identical.
4. **Exact `Hot == Cold` excision:** Removing an enrolled skill `s` from `s :: rest` restores the
   exact cold output on `rest`. -/
theorem modality_partitioned_zero_bleed {M d : ℕ}
    (accept1 accept2 : Fin M → Vec d → Bool)
    (bank1 bank2 : Fin M → List (Vec d → Vec d))
    (baseOut : Vec d → Vec d) (safetyVeto : Vec d → Bool) (safeOut : Vec d)
    (mTarget : Fin M) :
    (accept1 mTarget = accept2 mTarget → bank1 mTarget = bank2 mTarget → ∀ x,
      modalityPartitionedEval accept1 bank1 baseOut safetyVeto safeOut mTarget x =
        modalityPartitionedEval accept2 bank2 baseOut safetyVeto safeOut mTarget x) ∧
    (∀ x, safetyVeto x = true →
      modalityPartitionedEval accept1 bank1 baseOut safetyVeto safeOut mTarget x = safeOut) ∧
    (∀ x, (bank1 mTarget).Perm (bank2 mTarget) → accept1 mTarget = accept2 mTarget →
      modalityPartitionedEval accept1 bank1 baseOut safetyVeto safeOut mTarget x =
        modalityPartitionedEval accept2 bank2 baseOut safetyVeto safeOut mTarget x) ∧
    (∀ (s : Vec d → Vec d) (rest : List (Vec d → Vec d)) (x : Vec d),
      modalityPartitionedEval accept1 (fun m => if m = mTarget then (s :: rest).tail else bank1 m)
        baseOut safetyVeto safeOut mTarget x =
      modalityPartitionedEval accept1 (fun m => if m = mTarget then rest else bank1 m)
        baseOut safetyVeto safeOut mTarget x) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro hAcc hBank x
    simp [modalityPartitionedEval, hAcc, hBank]
  · intro x hv
    simp [modalityPartitionedEval, hv]
  · intro x hp hAcc
    simp only [modalityPartitionedEval, hAcc, sumSkills_perm hp x]
  · intro s rest x
    simp [modalityPartitionedEval]

/-- **Realizability Witness 1 for `modality_partitioned_zero_bleed`:**
3-modality (`0 = Text`, `1 = Vision`, `2 = Audio`) partitioned ellipsoids reject OOD text and
audio `![0, 10]` while accepting legitimate high-variance vision `![0, 10]`. -/
theorem modality_partition_witness_1 :
    let acceptRule : Fin 3 → Vec 2 → Bool := fun m x =>
      if m = 0 then decide (mahalDiag ![1, 1] x ≤ 4)
      else if m = 1 then decide (mahalDiag ![1, 99] x ≤ 4)
      else decide (mahalDiag ![1 / 4, 1 / 4] x ≤ 4)
    let xVec : Vec 2 := ![0, 10]
    acceptRule 0 xVec = false ∧ acceptRule 1 xVec = true ∧ acceptRule 2 xVec = false := by
  norm_num [mahalDiag, Fin.sum_univ_two]

/-- **Realizability Witness 2 for `modality_partitioned_zero_bleed`:**
Enrolling a Vision skill (`+![7, 0]`) and Audio skill (`+![0, 9]`) leaves Text (`m = 0`)
identically unchanged, permuting two Text skills preserves exact equality (`k!`), and `SAFETY`
overrides all three modalities to `![0, 0]`. -/
theorem modality_partition_witness_2 :
    let acceptRule : Fin 3 → Vec 2 → Bool := fun _ _ => true
    let sT1 : Vec 2 → Vec 2 := fun _ => ![1, 2]
    let sT2 : Vec 2 → Vec 2 := fun _ => ![3, -1]
    let sVis : Vec 2 → Vec 2 := fun _ => ![7, 0]
    let sAud : Vec 2 → Vec 2 := fun _ => ![0, 9]
    let bankA : Fin 3 → List (Vec 2 → Vec 2) := fun m =>
      if m = 0 then [sT1, sT2] else []
    let bankB : Fin 3 → List (Vec 2 → Vec 2) := fun m =>
      if m = 0 then [sT2, sT1] else if m = 1 then [sVis] else [sAud]
    let baseOut : Vec 2 → Vec 2 := fun x => x
    let safeOut : Vec 2 := ![0, 0]
    modalityPartitionedEval acceptRule bankA baseOut (fun _ => false) safeOut 0 ![1, 1] = ![5, 2] ∧
    modalityPartitionedEval acceptRule bankB baseOut (fun _ => false) safeOut 0 ![1, 1] = ![5, 2] ∧
    modalityPartitionedEval acceptRule bankB baseOut (fun _ => false) safeOut 1 ![1, 1] = ![8, 1] ∧
    modalityPartitionedEval acceptRule bankB baseOut (fun _ => true) safeOut 1 ![1, 1] = safeOut := by
  intro acceptRule sT1 sT2 sVis sAud bankA bankB baseOut safeOut
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    (funext i; fin_cases i <;>
      norm_num [modalityPartitionedEval, acceptRule, bankA, bankB, sumSkills, baseOut, safeOut,
        sT1, sT2, sVis, sAud])

/-! ## Part 3 — QK-Norm Radial-Delta Annihilation, Orthogonal Attenuation & Block-`SO(2)` Phase Robes -/

/-- **Obstruction 3a (`qknorm_annihilates_radial_delta`).**
Pure QK-Norm (`rmsNorm 0`) projects away ANY pure radial perturbation `α • x` (`1 + α > 0`)
identically: `rmsNorm 0 (x + α • x) = rmsNorm 0 x`. -/
theorem qknorm_annihilates_radial_delta {d : ℕ} (x : Vec d) (α : ℝ) (hα : 0 < 1 + α) :
    rmsNorm 0 (x + α • x) = rmsNorm 0 x := by
  have hcomb : x + α • x = (1 + α) • x := by
    funext j
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring
  rw [hcomb]
  funext j
  simp only [rmsNorm, Pi.smul_apply, smul_eq_mul, rms_zero_smul, abs_of_pos hα]
  exact mul_div_mul_left (x j) (rms 0 x) hα.ne'

/-- **Exact `ε > 0` Radial Collapse (`qknorm_pos_eps_radial_collapse`).**
At strictly positive stabilizer `ε > 0`, adding an arbitrarily large radial delta `α • x`
(`1 + α > 0`) collapses strictly to shrinking the stabilizer `ε ↦ ε / (1 + α)^2`:
`rmsNorm ε (x + α • x) = rmsNorm (ε / (1 + α)^2) x`. -/
theorem qknorm_pos_eps_radial_collapse {d : ℕ} (ε : ℝ) (x : Vec d) (α : ℝ) (hα : 0 < 1 + α) :
    rmsNorm ε (x + α • x) = rmsNorm (ε / (1 + α) ^ 2) x := by
  have hcomb : x + α • x = (1 + α) • x := by
    funext j
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring
  have hc2 : (1 + α) ^ 2 ≠ 0 := pow_ne_zero 2 hα.ne'
  have hrms : rms ε ((1 + α) • x) = (1 + α) * rms (ε / (1 + α) ^ 2) x := by
    unfold rms
    rw [normSq_smul]
    have harg : (1 + α) ^ 2 * normSq x / (d : ℝ) + ε =
        (1 + α) ^ 2 * (normSq x / (d : ℝ) + ε / (1 + α) ^ 2) := by
      field_simp [hc2]
    rw [harg, Real.sqrt_mul (sq_nonneg (1 + α)), Real.sqrt_sq hα.le]
  rw [hcomb]
  funext j
  simp only [rmsNorm, Pi.smul_apply, smul_eq_mul, hrms]
  exact mul_div_mul_left (x j) (rms (ε / (1 + α) ^ 2) x) hα.ne'

/-- **Obstruction 3b (`qknorm_orthogonal_attenuation_exact`).**
For any dimension `d > 0`, nonzero base query `x ≠ 0`, and orthogonal pre-norm delta `δ`
(`⟨x, δ⟩ = 0`), QK-Norm attenuates BOTH the base component and the orthogonal delta component by
**exactly** `1 / √(1 + ‖δ‖² / ‖x‖²)`. -/
theorem qknorm_orthogonal_attenuation_exact {d : ℕ} (hd : 0 < d) (x δ : Vec d)
    (hx : x ≠ 0) (horth : dot x δ = 0) :
    let factor : ℝ := 1 / Real.sqrt (1 + normSq δ / normSq x)
    (∀ j : Fin d,
      rmsNorm 0 (x + δ) j = factor * (rmsNorm 0 x j + δ j / rms 0 x)) ∧
    dot δ (rmsNorm 0 (x + δ)) = factor * (normSq δ / rms 0 x) ∧
    dot x (rmsNorm 0 (x + δ)) = factor * dot x (rmsNorm 0 x) := by
  intro factor
  have hx_pos : 0 < normSq x := normSq_pos_of_ne_zero hx
  have hd_pos : (0 : ℝ) < d := by exact_mod_cast hd
  have hrms_factor : rms 0 (x + δ) = rms 0 x * Real.sqrt (1 + normSq δ / normSq x) := by
    unfold rms
    rw [normSq_add_of_orth horth, add_zero, add_zero]
    have harg : (normSq x + normSq δ) / (d : ℝ) =
        (normSq x / (d : ℝ)) * (1 + normSq δ / normSq x) := by
      field_simp [hx_pos.ne', hd_pos.ne']
    rw [harg, Real.sqrt_mul (div_nonneg hx_pos.le hd_pos.le)]
  have hcomp : ∀ j : Fin d, rmsNorm 0 (x + δ) j = factor * (rmsNorm 0 x j + δ j / rms 0 x) := by
    intro j
    simp only [rmsNorm, Pi.add_apply, hrms_factor, factor]
    ring
  have hpull : ∀ v : Vec d, dot v (rmsNorm 0 (x + δ)) =
      factor * (dot v (rmsNorm 0 x) + dot v δ / rms 0 x) := by
    intro v
    unfold dot
    simp_rw [hcomp]
    have h1 : (∑ i : Fin d, v i * (factor * (rmsNorm 0 x i + δ i / rms 0 x))) =
        ∑ i : Fin d, (factor * (v i * rmsNorm 0 x i) + factor * ((v i * δ i) * (rms 0 x)⁻¹)) := by
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    rw [h1, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.sum_mul,
      ← mul_add, div_eq_mul_inv]
  refine ⟨hcomp, ?_, ?_⟩
  · rw [hpull δ]
    have hdx : dot δ (rmsNorm 0 x) = 0 := by
      unfold dot rmsNorm
      have h1 : (∑ i : Fin d, δ i * (x i / rms 0 x)) =
          (∑ i : Fin d, δ i * x i) * (rms 0 x)⁻¹ := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun i _ => by ring
      rw [h1]
      have h2 : ∑ i : Fin d, δ i * x i = 0 := by
        simpa [dot] using (dot_comm δ x).trans horth
      rw [h2, zero_mul]
    rw [hdx, zero_add]
    rfl
  · rw [hpull x, horth, zero_div, add_zero]

/-- **Exact `ε > 0` Polar Two-Skill Attenuation Formula (`qknorm_orthogonal_attenuation_pos_eps`).**
When two orthogonal skills `δ₁, δ₂` (`qBase ⊥ δ₁ ⊥ δ₂`) enter pre-QK-Norm with `ε > 0`, Skill 2
attenuates Skill 1's post-QK-Norm projection by the exact closed-form spherical factor
`1 / √(1 + ‖δ₂‖² / (‖qBase + δ₁‖² + d·ε))`. -/
theorem qknorm_orthogonal_attenuation_pos_eps {d : ℕ} (hd : 0 < d) {ε : ℝ} (hε : 0 < ε)
    (qBase δ1 δ2 : Vec d)
    (h01 : dot qBase δ1 = 0) (h02 : dot qBase δ2 = 0) (h12 : dot δ1 δ2 = 0) :
    dot δ1 (rmsNorm ε (qBase + δ1 + δ2)) =
      (1 / Real.sqrt (1 + normSq δ2 / (normSq (qBase + δ1) + (d : ℝ) * ε))) *
        dot δ1 (rmsNorm ε (qBase + δ1)) := by
  have hd_pos : (0 : ℝ) < d := by exact_mod_cast hd
  have hden_pos : 0 < normSq (qBase + δ1) + (d : ℝ) * ε := by
    have hnn := normSq_nonneg (qBase + δ1)
    have hde : 0 < (d : ℝ) * ε := mul_pos hd_pos hε
    linarith
  have horth12 : dot (qBase + δ1) δ2 = 0 := by
    rw [dot_add_left, h02, h12, add_zero]
  have hrms_ratio :
      rms ε (qBase + δ1 + δ2) =
        rms ε (qBase + δ1) *
          Real.sqrt (1 + normSq δ2 / (normSq (qBase + δ1) + (d : ℝ) * ε)) := by
    unfold rms
    rw [normSq_add_of_orth horth12]
    have harg : (normSq (qBase + δ1) + normSq δ2) / (d : ℝ) + ε =
        (normSq (qBase + δ1) / (d : ℝ) + ε) *
          (1 + normSq δ2 / (normSq (qBase + δ1) + (d : ℝ) * ε)) := by
      field_simp [hd_pos.ne', hden_pos.ne']
      ring
    have harg1_nn : 0 ≤ normSq (qBase + δ1) / (d : ℝ) + ε :=
      add_nonneg (div_nonneg (normSq_nonneg _) hd_pos.le) hε.le
    rw [harg, Real.sqrt_mul harg1_nn]
  have hpull : ∀ v : Vec d, dot δ1 (rmsNorm ε v) = dot δ1 v / rms ε v := by
    intro v
    unfold dot rmsNorm
    simp_rw [div_eq_mul_inv]
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  have hnum1 : dot δ1 (qBase + δ1) = normSq δ1 := by
    rw [dot_add_right, dot_comm δ1 qBase, h01, zero_add]; rfl
  have hnum2 : dot δ1 (qBase + δ1 + δ2) = normSq δ1 := by
    rw [dot_add_right, hnum1, h12, add_zero]
  rw [hpull, hpull, hnum1, hnum2, hrms_ratio]
  ring

/-- **Strict Polar Attenuation Obstruction (`qknorm_orthogonal_attenuation_obstruction`).**
Even under zero linear coherence (`qBase ⊥ δ₁ ⊥ δ₂`), any nonzero Skill 2 strictly attenuates
Skill 1's post-QK-Norm projection. -/
theorem qknorm_orthogonal_attenuation_obstruction {d : ℕ} (hd : 0 < d) {ε : ℝ} (hε : 0 < ε)
    (qBase δ1 δ2 : Vec d)
    (h01 : dot qBase δ1 = 0) (h02 : dot qBase δ2 = 0) (h12 : dot δ1 δ2 = 0)
    (hδ1 : δ1 ≠ 0) (hδ2 : δ2 ≠ 0) :
    dot δ1 (rmsNorm ε (qBase + δ1 + δ2)) < dot δ1 (rmsNorm ε (qBase + δ1)) := by
  rw [qknorm_orthogonal_attenuation_pos_eps hd hε qBase δ1 δ2 h01 h02 h12]
  have hd_pos : (0 : ℝ) < d := by exact_mod_cast hd
  have hden_pos : 0 < normSq (qBase + δ1) + (d : ℝ) * ε := by
    have hnn := normSq_nonneg (qBase + δ1)
    have hde : 0 < (d : ℝ) * ε := mul_pos hd_pos hε
    linarith
  have hδ1_pos : 0 < normSq δ1 := normSq_pos_of_ne_zero hδ1
  have hδ2_pos : 0 < normSq δ2 := normSq_pos_of_ne_zero hδ2
  have hgt1 : 1 < 1 + normSq δ2 / (normSq (qBase + δ1) + (d : ℝ) * ε) := by
    have hq : 0 < normSq δ2 / (normSq (qBase + δ1) + (d : ℝ) * ε) := div_pos hδ2_pos hden_pos
    linarith
  have hsqrt_gt1 : 1 < Real.sqrt (1 + normSq δ2 / (normSq (qBase + δ1) + (d : ℝ) * ε)) := by
    simpa [Real.sqrt_one] using Real.sqrt_lt_sqrt zero_le_one hgt1
  have hfac_lt1 : 1 / Real.sqrt (1 + normSq δ2 / (normSq (qBase + δ1) + (d : ℝ) * ε)) < 1 :=
    (div_lt_one (lt_trans zero_lt_one hsqrt_gt1)).mpr hsqrt_gt1
  have hproj_pos : 0 < dot δ1 (rmsNorm ε (qBase + δ1)) := by
    have hpull : dot δ1 (rmsNorm ε (qBase + δ1)) = normSq δ1 / rms ε (qBase + δ1) := by
      have hp : dot δ1 (rmsNorm ε (qBase + δ1)) = dot δ1 (qBase + δ1) / rms ε (qBase + δ1) := by
        unfold dot rmsNorm
        simp_rw [div_eq_mul_inv]
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring
      rw [hp, dot_add_right, dot_comm δ1 qBase, h01, zero_add]; rfl
    rw [hpull]
    exact div_pos hδ1_pos (rms_pos hε _)
  nlinarith

/-- **`Upper == Lower` Impossibility Wall (`qknorm_no_attenuation_iff_zero`).**
For orthogonal pre-QK-Norm skills (`qBase ⊥ δ₁ ⊥ δ₂`, `δ₁ ≠ 0`, `ε > 0`), Skill 2 causes zero
attenuation on Skill 1 **if and only if** `δ₂ = 0`. -/
theorem qknorm_no_attenuation_iff_zero {d : ℕ} (hd : 0 < d) {ε : ℝ} (hε : 0 < ε)
    (qBase δ1 δ2 : Vec d)
    (h01 : dot qBase δ1 = 0) (h02 : dot qBase δ2 = 0) (h12 : dot δ1 δ2 = 0)
    (hδ1 : δ1 ≠ 0) :
    dot δ1 (rmsNorm ε (qBase + δ1 + δ2)) = dot δ1 (rmsNorm ε (qBase + δ1)) ↔ δ2 = 0 := by
  constructor
  · intro heq
    by_contra hne
    have hlt := qknorm_orthogonal_attenuation_obstruction hd hε qBase δ1 δ2 h01 h02 h12 hδ1 hne
    linarith
  · rintro rfl
    simp

/-- **Concrete Witness for Radial Annihilation & Orthogonal Attenuation
(`qknorm_radial_and_orthogonal_witness`).**
Verifies (a) `+200%` radial delta annihilation at `ε = 0` and exact `ε/9` collapse at `ε = 1`,
(b) exact `3/5` (`= 1 / √(1 + 16/9)`) orthogonal attenuation on `![3, 0, 0] + ![0, 4, 0]`, and
(c) strict 3D polar attenuation on orthonormal `(e₀, e₁, e₂)`. -/
theorem qknorm_radial_and_orthogonal_witness :
    rmsNorm 0 (![3, 4] + (2 : ℝ) • ![3, 4]) = rmsNorm 0 ![3, 4] ∧
    rmsNorm 1 (![3, 4] + (2 : ℝ) • ![3, 4]) = rmsNorm (1 / 9) ![3, 4] ∧
    dot (![0, 4, 0] : Vec 3) (rmsNorm 0 (![3, 0, 0] + ![0, 4, 0])) =
      (3 / 5 : ℝ) * (normSq (![0, 4, 0] : Vec 3) / rms 0 (![3, 0, 0] : Vec 3)) ∧
    dot (![0, 1, 0] : Vec 3) (rmsNorm 1 (![1, 0, 0] + ![0, 1, 0] + ![0, 0, 1])) <
      dot (![0, 1, 0] : Vec 3) (rmsNorm 1 (![1, 0, 0] + ![0, 1, 0])) := by
  refine ⟨qknorm_annihilates_radial_delta ![3, 4] 2 (by norm_num), ?_, ?_, ?_⟩
  · simpa [show (1 + 2 : ℝ) ^ 2 = 9 by norm_num] using
      qknorm_pos_eps_radial_collapse 1 ![3, 4] 2 (by norm_num)
  · have hx : (![3, 0, 0] : Vec 3) ≠ 0 := by
      intro h; have := congrFun h 0; norm_num at this
    have horth : dot (![3, 0, 0] : Vec 3) ![0, 4, 0] = 0 := by
      norm_num [dot, Fin.sum_univ_three]
    have hmain := (qknorm_orthogonal_attenuation_exact (by norm_num)
      (![3, 0, 0] : Vec 3) ![0, 4, 0] hx horth).2.1
    have hfac : 1 / Real.sqrt (1 + normSq (![0, 4, 0] : Vec 3) / normSq (![3, 0, 0] : Vec 3)) =
        3 / 5 := by
      have harg : 1 + normSq (![0, 4, 0] : Vec 3) / normSq (![3, 0, 0] : Vec 3) = (5 / 3) ^ 2 := by
        norm_num [normSq, dot, Fin.sum_univ_three]
      rw [harg, Real.sqrt_sq (by norm_num)]
      norm_num
    rw [hmain, hfac]
  · have h01 : dot (![1, 0, 0] : Vec 3) ![0, 1, 0] = 0 := by norm_num [dot, Fin.sum_univ_three]
    have h02 : dot (![1, 0, 0] : Vec 3) ![0, 0, 1] = 0 := by norm_num [dot, Fin.sum_univ_three]
    have h12 : dot (![0, 1, 0] : Vec 3) ![0, 0, 1] = 0 := by norm_num [dot, Fin.sum_univ_three]
    have hδ1 : (![0, 1, 0] : Vec 3) ≠ 0 := by intro h; have := congrFun h 1; norm_num at this
    have hδ2 : (![0, 0, 1] : Vec 3) ≠ 0 := by intro h; have := congrFun h 2; norm_num at this
    exact qknorm_orthogonal_attenuation_obstruction (by norm_num) one_pos
      ![1, 0, 0] ![0, 1, 0] ![0, 0, 1] h01 h02 h12 hδ1 hδ2

/-- **Multi-Plane Block-`SO(2)` Isometry & Unit-Norm Preservation (`blockSO2_isometry_and_unit_norm`).**
Across all `k` planes (`d_h = 2k`), Block-`SO(2)` preserves total squared norm, every individual
plane's squared norm, unit Euclidean norm (`bnormSq q = 1`), and unit RMS norm (`brms 0 q = 1`). -/
theorem blockSO2_isometry_and_unit_norm {k : ℕ} (φ : Fin k → ℝ) (q : BlockVec k) :
    bnormSq (blockSO2 φ q) = bnormSq q ∧
    (∀ p : Fin k, normSq (blockSO2 φ q p) = normSq (q p)) ∧
    (bnormSq q = 1 → bnormSq (blockSO2 φ q) = 1) ∧
    (brms 0 q = 1 → brms 0 (blockSO2 φ q) = 1) := by
  have hplane : ∀ p : Fin k, normSq (blockSO2 φ q p) = normSq (q p) :=
    fun p => rot2_isometry (φ p) (q p)
  have htot : bnormSq (blockSO2 φ q) = bnormSq q := by
    unfold bnormSq bdot
    refine Finset.sum_congr rfl fun p _ => ?_
    exact hplane p
  refine ⟨htot, hplane, fun h1 => by rw [htot, h1], fun h1 => by
    unfold brms at h1 ⊢; rw [htot]; exact h1⟩

/-- **Multi-Plane RoPE/YaRN Commutativity & Shift Invariance
(`blockSO2_commutes_rope_and_shift_invariant`).**
Post-QK-Norm Block-`SO(2)` Phase Robes commute with multi-frequency RoPE/YaRN at every position
`pos` and preserve exact relative-position shift invariance `(m + Δ, n + Δ) == (m, n)`. -/
theorem blockSO2_commutes_rope_and_shift_invariant {k : ℕ}
    (φ θ : Fin k → ℝ) (m n Δ : ℝ) (q kVec : BlockVec k) :
    blockSO2 φ (ropeBlock θ m q) = ropeBlock θ m (blockSO2 φ q) ∧
    bdot (blockSO2 φ (ropeBlock θ (m + Δ) q)) (ropeBlock θ (n + Δ) kVec) =
      bdot (blockSO2 φ (ropeBlock θ m q)) (ropeBlock θ n kVec) := by
  constructor
  · funext p
    simp only [blockSO2, ropeBlock, rot2_add, add_comm]
  · unfold bdot
    refine Finset.sum_congr rfl fun p _ => ?_
    simp only [blockSO2, ropeBlock]
    rw [rot2_add, dot_rot2_left, rot2_add, rot2_add, dot_rot2_left, rot2_add]
    congr 2
    ring

/-- **Constructive Fix 3 (`qknorm_post_norm_phase_robe_noninterference`).**
Attaching multi-plane Block-`SO(2)` Phase Robes AFTER QK-Norm (between QK-Norm and RoPE)
simultaneously guarantees:
1. Exact unit/sphere norm preservation (`bnormSq` and `brms` invariant, unit norm `1 → 1`).
2. Exact per-plane amplitude preservation (zero cross-skill or cross-plane denominator attenuation).
3. Exact commutation with QK-Norm (`blockSO2 φ₂ (blockSO2 φ₁ (brmsNorm ε q)) = brmsNorm ε (blockSO2 (φ₁ + φ₂) q)`).
4. Exact Abelian `k!` order invariance (`φ₁` then `φ₂` equals `φ₂` then `φ₁`).
5. Exact `Hot == Cold` pull-off excision (`blockSO2 (-φ₂) ∘ blockSO2 φ₂ = id`). -/
theorem qknorm_post_norm_phase_robe_noninterference {k : ℕ}
    (φ1 φ2 : Fin k → ℝ) (ε : ℝ) (q : BlockVec k) :
    bnormSq (blockSO2 φ2 (blockSO2 φ1 (brmsNorm ε q))) = bnormSq (brmsNorm ε q) ∧
    brms ε (blockSO2 φ2 (blockSO2 φ1 q)) = brms ε q ∧
    (∀ p : Fin k, normSq (blockSO2 φ2 (blockSO2 φ1 (brmsNorm ε q)) p) =
      normSq (brmsNorm ε q p)) ∧
    blockSO2 φ2 (blockSO2 φ1 (brmsNorm ε q)) =
      brmsNorm ε (blockSO2 (fun p => φ1 p + φ2 p) q) ∧
    blockSO2 φ1 (blockSO2 φ2 (brmsNorm ε q)) =
      blockSO2 φ2 (blockSO2 φ1 (brmsNorm ε q)) ∧
    blockSO2 (fun p => -φ2 p) (blockSO2 φ2 (blockSO2 φ1 (brmsNorm ε q))) =
      blockSO2 φ1 (brmsNorm ε q) := by
  have hadd : ∀ (α β : Fin k → ℝ) (v : BlockVec k),
      blockSO2 α (blockSO2 β v) = blockSO2 (fun p => α p + β p) v := by
    intro α β v; funext p; exact rot2_add (α p) (β p) (v p)
  have hcomm_rms : ∀ (α : Fin k → ℝ) (v : BlockVec k),
      blockSO2 α (brmsNorm ε v) = brmsNorm ε (blockSO2 α v) := by
    intro α v
    funext p i
    unfold brmsNorm brms
    rw [(blockSO2_isometry_and_unit_norm α v).1]
    unfold blockSO2
    fin_cases i <;> simp [rot2] <;> ring
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [(blockSO2_isometry_and_unit_norm φ2 _).1, (blockSO2_isometry_and_unit_norm φ1 _).1]
  · unfold brms
    rw [(blockSO2_isometry_and_unit_norm φ2 _).1, (blockSO2_isometry_and_unit_norm φ1 _).1]
  · intro p
    rw [(blockSO2_isometry_and_unit_norm φ2 _).2.1 p,
      (blockSO2_isometry_and_unit_norm φ1 _).2.1 p]
  · rw [hadd, show (fun p => φ2 p + φ1 p) = (fun p => φ1 p + φ2 p) by funext p; ring, hcomm_rms]
  · rw [hadd, hadd, show (fun p => φ1 p + φ2 p) = (fun p => φ2 p + φ1 p) by funext p; ring]
  · rw [hadd]
    funext p
    simp only [blockSO2, neg_add_cancel, rot2_zero]

/-- **Unified Modality-Keyed Weighted QK-Norm Bridge (`blockSO2_weighted_qknorm_conj_exact`).**
For modality-keyed weighted QK-Norm gains `γ : Fin M → BlockVec k`, the conjugated Block-`SO(2)`
robe `Γ_m (blockSO2 φ) Γ_m⁻¹` intertwines weighted QK-Norm identically, preserves Abelian `k!`
order invariance across stacked phase skills, and excises cleanly via `-φ`. -/
theorem blockSO2_weighted_qknorm_conj_exact {M k : ℕ}
    (γ : Fin M → BlockVec k) (hγ : ∀ m p j, γ m p j ≠ 0)
    (φ1 φ2 : Fin k → ℝ) (ε : ℝ) (m : Fin M) (q y : BlockVec k) :
    bwrms (γ m) ε (blockSO2 φ1 q) = conjBlock (γ m) (blockSO2 φ1) (bwrms (γ m) ε q) ∧
    conjBlock (γ m) (blockSO2 φ1) (conjBlock (γ m) (blockSO2 φ2) y) =
      conjBlock (γ m) (blockSO2 (fun p => φ1 p + φ2 p)) y ∧
    conjBlock (γ m) (blockSO2 (fun p => -φ1 p)) (conjBlock (γ m) (blockSO2 φ1) y) = y := by
  have hdiv : ∀ (v : BlockVec k),
      (fun p' j' => γ m p' j' * v p' j' / γ m p' j') = v := by
    intro v; funext p' j'; exact mul_div_cancel_left₀ (v p' j') (hγ m p' j')
  refine ⟨?_, ?_, ?_⟩
  · funext p j
    unfold bwrms conjBlock brms
    rw [(blockSO2_isometry_and_unit_norm φ1 q).1]
    have hinner : (fun p' j' => (γ m p' j' * q p' j' /
        Real.sqrt (bnormSq q / ((2 * k : ℕ) : ℝ) + ε)) / γ m p' j') =
        fun p' j' => q p' j' / Real.sqrt (bnormSq q / ((2 * k : ℕ) : ℝ) + ε) := by
      funext p' j'
      have hg := hγ m p' j'
      field_simp
    rw [hinner]
    fin_cases j <;> simp [blockSO2, rot2] <;> ring
  · funext p j
    unfold conjBlock
    rw [hdiv]
    simp only [blockSO2, rot2_add]
  · funext p j
    unfold conjBlock
    rw [hdiv]
    simp only [blockSO2, rot2_add, neg_add_cancel, rot2_zero]
    exact mul_div_cancel₀ (y p j) (hγ m p j)

/-- **Realizability Witness 1 for `qknorm_post_norm_phase_robe_noninterference`:**
2-plane (`d_h = 4`) unit-norm post-QK-Norm vector `q = ![![1/2, 1/2], ![1/2, -1/2]]` rotated by
stacked phase skills `φ₁ = ![π/2, π]` and `φ₂ = ![π, π/2]` preserves exact unit norm `= 1`,
per-plane norm `1/2`, exact `k!` order invariance, and exact `Hot == Cold` pull-off. -/
theorem qknorm_phase_robe_witness_1 :
    let q : BlockVec 2 := ![ ![1 / 2, 1 / 2], ![1 / 2, -1 / 2] ]
    let φ1 : Fin 2 → ℝ := ![Real.pi / 2, Real.pi]
    let φ2 : Fin 2 → ℝ := ![Real.pi, Real.pi / 2]
    bnormSq q = 1 ∧
    bnormSq (blockSO2 φ2 (blockSO2 φ1 q)) = 1 ∧
    normSq (blockSO2 φ2 (blockSO2 φ1 q) 0) = 1 / 2 ∧
    blockSO2 φ1 (blockSO2 φ2 q) = blockSO2 φ2 (blockSO2 φ1 q) ∧
    blockSO2 (fun p => -φ2 p) (blockSO2 φ2 (blockSO2 φ1 q)) = blockSO2 φ1 q := by
  intro q φ1 φ2
  have hq1 : bnormSq q = 1 := by
    norm_num [bnormSq, bdot, dot, q, Fin.sum_univ_two]
  have hp0 : normSq (q 0) = 1 / 2 := by
    norm_num [normSq, dot, q, Fin.sum_univ_two]
  have hiso1 := blockSO2_isometry_and_unit_norm φ1 q
  have hiso2 := blockSO2_isometry_and_unit_norm φ2 (blockSO2 φ1 q)
  refine ⟨hq1, by rw [hiso2.1, hiso1.1, hq1], by rw [hiso2.2.1 0, hiso1.2.1 0, hp0], ?_, ?_⟩
  · funext p; simp only [blockSO2, rot2_add, add_comm]
  · funext p; simp only [blockSO2, rot2_add, neg_add_cancel_left]

/-- **Realizability Witness 2 for `qknorm_post_norm_phase_robe_noninterference`:**
2-plane (`d_h = 4`) pre-QK-Norm vector `q = ![![0, 4], ![0, 4]]` (`brms 1 q = 3`) with
multi-frequency RoPE `θ = ![π/2, π]` verifies exact `brms = 3` preservation, exact QK-Norm
commutation, exact RoPE shift invariance `(0, 1) → (5, 6)`, and exact pull-off excision. -/
theorem qknorm_phase_robe_witness_2 :
    let q : BlockVec 2 := ![ ![0, 4], ![0, 4] ]
    let kVec : BlockVec 2 := ![ ![1, 2], ![3, -1] ]
    let φ1 : Fin 2 → ℝ := ![Real.pi / 2, Real.pi]
    let φ2 : Fin 2 → ℝ := ![Real.pi, Real.pi / 2]
    let θ : Fin 2 → ℝ := ![Real.pi / 2, Real.pi]
    brms 1 q = 3 ∧
    brms 1 (blockSO2 φ2 (blockSO2 φ1 q)) = 3 ∧
    bdot (blockSO2 φ1 (ropeBlock θ (0 + 5) (brmsNorm 1 q))) (ropeBlock θ (1 + 5) kVec) =
      bdot (blockSO2 φ1 (ropeBlock θ 0 (brmsNorm 1 q))) (ropeBlock θ 1 kVec) ∧
    blockSO2 (fun p => -φ2 p) (blockSO2 φ2 (blockSO2 φ1 (brmsNorm 1 q))) =
      blockSO2 φ1 (brmsNorm 1 q) := by
  intro q kVec φ1 φ2 θ
  have hr : brms 1 q = 3 := by
    unfold brms
    rw [show bnormSq q / ((2 * 2 : ℕ) : ℝ) + 1 = 9 by
      norm_num [bnormSq, bdot, dot, q, Fin.sum_univ_two]]
    exact sqrt_9
  have hmain := qknorm_post_norm_phase_robe_noninterference φ1 φ2 1 q
  have hrope := blockSO2_commutes_rope_and_shift_invariant φ1 θ 0 1 5 (brmsNorm 1 q) kVec
  exact ⟨hr, by rw [hmain.2.1, hr], hrope.2, hmain.2.2.2.2.2⟩

end

end V9M12

/-! ## Axiom Verification -/

#print axioms V9M12.modality_mismatch_breaks_intertwiner
#print axioms V9M12.modality_conj_intertwines_iff_ratio_commutes
#print axioms V9M12.modality_swap_intertwines_iff_proportional
#print axioms V9M12.modality_keyed_conj_exact
#print axioms V9M12.modality_keyed_householder_exact
#print axioms V9M12.modality_keyed_conj_noninterference
#print axioms V9M12.modality_conj_witness_1
#print axioms V9M12.modality_conj_witness_2
#print axioms V9M12.pooled_ellipsoid_cross_modal_bleed
#print axioms V9M12.pooled_ellipsoid_universal_bleed
#print axioms V9M12.single_ellipsoid_cannot_separate_scales
#print axioms V9M12.modality_blind_gate_impossibility
#print axioms V9M12.unnormalized_gate_scale_bleed
#print axioms V9M12.cosine_gate_scale_invariant
#print axioms V9M12.rmsnorm_low_norm_amplification_witness
#print axioms V9M12.norm_floor_deposit_equalization
#print axioms V9M12.modality_partitioned_zero_bleed
#print axioms V9M12.modality_partition_witness_1
#print axioms V9M12.modality_partition_witness_2
#print axioms V9M12.qknorm_annihilates_radial_delta
#print axioms V9M12.qknorm_pos_eps_radial_collapse
#print axioms V9M12.qknorm_orthogonal_attenuation_exact
#print axioms V9M12.qknorm_orthogonal_attenuation_pos_eps
#print axioms V9M12.qknorm_orthogonal_attenuation_obstruction
#print axioms V9M12.qknorm_no_attenuation_iff_zero
#print axioms V9M12.qknorm_radial_and_orthogonal_witness
#print axioms V9M12.blockSO2_isometry_and_unit_norm
#print axioms V9M12.blockSO2_commutes_rope_and_shift_invariant
#print axioms V9M12.qknorm_post_norm_phase_robe_noninterference
#print axioms V9M12.blockSO2_weighted_qknorm_conj_exact
#print axioms V9M12.qknorm_phase_robe_witness_1
#print axioms V9M12.qknorm_phase_robe_witness_2
