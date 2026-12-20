import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Module.LinearMap.Defs
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FinCases

/-!
# V9-M16 — TP=8 / Sequence-Parallel Block-Diagonal Conjugate Householder Robes,
# Zero-AllReduce Intertwiner & Sharp Disjoint-Support Orbit Wall

Jubilee AI v9.0 (*Operation Frontier Drop-In*), Stage-2 Miner `V9-M16` (Domain F3).
Unifies Stage-1 discoveries `F3-B09` (Claude) and `F3-B03` (Track-B) with the weighted-RMSNorm
intertwiner and pre-layer un-aliasing foundations into a single self-contained Lean 4.36.0
module using targeted Mathlib imports only.

## Formal Architecture

* **Part 0 — TP-Sharded Vector Spaces & Shard/Global Primitives:**
  Hidden activations sharded across `P` Tensor-Parallel (TP) ranks with `d` local channels per
  rank (`TPVec P d := Fin P → Fin d → ℝ`), shard-local/global inner products, weighted `RMSNorm_γ`,
  dense Householder robes, block-diagonal TP-local Householder robes, and shard-local conjugate
  robes `⊕_r (Γ_r H_{u_r} Γ_r⁻¹)`.
* **Part 1 — Dense Cross-Rank AllReduce Wall & Naive Drop-In Countermodels:**
  - `dense_householder_not_tp_local`: any dense Householder vector supported across `≥ 2` TP ranks
    couples distinct ranks and cannot be implemented by any TP-local per-rank operator, forcing an
    extra cross-rank `AllReduce` barrier per robe.
  - `dense_householder_tp_local_iff` (**`Upper == Lower`**): a nonzero dense Householder reflection
    is TP-local **if and only if** its vector is supported on a single TP rank.
  - `naive_skip_allreduce_breaks_isometry_and_involution`: omitting the cross-rank `AllReduce` in a
    dense robe destroys both Euclidean isometry and involution (`Hot != Cold`).
  - `naive_unconjugated_robe_breaks_wrms`: applying an unconjugated TP-local robe across non-uniform
    weighted `RMSNorm_γ` fails equivariance.
* **Part 2 — Zero-AllReduce Block-Diagonal TP-Local Conjugate Robes & Exact Intertwiner Law:**
  - `tp_block_householder_involutive_isometry_rmsnorm`: `tpBlockRobe u` requires **0 extra
    `AllReduce`**, is an exact involution (`Hot == Cold`), is an exact global Euclidean isometry,
    and intertwines global weighted `RMSNorm_γ` via the strictly TP-local conjugate map
    `⊕_r (Γ_r H_{u_r} Γ_r⁻¹)`.
  - `tp_block_robe_commutes_disjoint_ranks`: disjoint-rank TP-local robes commute identically
    (`k!` enrollment-order invariance across independent shards).
  - `tp_block_list_involutive_isometry_rmsnorm`: arbitrary finite products of TP-local robes remain
    TP-local, globally isometric, weighted-`RMSNorm_γ`-equivariant, and exactly reversible.
  - `tp_local_wrms_intertwiner_iff` (**`Upper == Lower`**): for `ε > 0`, `P > 0`, `d > 0`, nonzero
    `γ`, and injective shard maps `A_r`, a TP-local linear pair `(⊕_r R_r, ⊕_r A_r)` intertwines
    global `weightedRMSNorm γ ε` **if and only if** every `R_r` is a shard-local Euclidean isometry
    and `A_r = Γ_r R_r Γ_r⁻¹`.
  - `tp_awq_scale_conjugation_exact`: exact zero-`AllReduce` conjugation by diagonal `W4A16` AWQ
    channel scales `D_s`.
  - `tp_routed_robe_exact_excision_and_safety_dominance`: exact `Hot == Cold` excision (`DelSHA == 0`)
    and unconditional `SAFETY` dominance over routed TP-local robes.
* **Part 3 — Sharp `Upper == Lower` Un-Aliasing & Disjoint-Support Orbit Wall:**
  - `tp_block_robe_unaliases_shared_rank`: single-rank TP-local Householder un-aliasing with exact
    closed-form separation gap (handling both non-orthogonal and orthogonal shard cases).
  - `tp_block_robe_disjoint_support_impossible`: Proverbs 30 impossibility wall — if weight row `w`
    and input contrast `x₁ - x₂` have disjoint TP rank support, NO TP-local map (even nonlinear)
    can separate them.
  - `tp_block_unaliasing_iff_shared_rank` (**`Upper == Lower`**): 3-way equivalence between
    single-rank TP-local Householder un-aliasing, arbitrary TP-local separation, and shared active
    TP rank support.
  - `tp_block_wrms_unaliasing_iff_shared_rank`: exact `Upper == Lower` un-aliasing dichotomy behind
    global weighted `RMSNorm_γ` (including unequal-norm pairs via normalized contrast `δ̂`).
  - `tp_block_orbit_preserves_shard_norms_and_zeros` &
    `tp_block_orbit_wall_cross_shard_swap_impossible`: any finite product of TP-local robes stays
    inside the `∏_r O(d)` shard-norm orbit and can NEVER realize a cross-shard coordinate swap for
    any `P ≥ 2, d ≥ 1`.
* **Part 4 — Nontrivial Concrete Realizability Witnesses (`≥ 2` per main fix, including `TP=8`):**
  - Conjugate Robe + Weighted `RMSNorm` witnesses: `witness_tp2_conjugate_robe_rmsnorm`,
    `witness_tp8_conjugate_robe_rmsnorm`.
  - Single-Rank Un-Aliasing witnesses (both Case 2 & Case 1): `witness_unalias_case2_orthogonal_shard`,
    `witness_unalias_case1_nonorth_shard_tp8`.
  - Disjoint-Support & Orbit Wall witnesses at `TP=8`: `witness_disjoint_support_wall_tp8`,
    `witness_orbit_wall_tp8_cross_shard_swap`.
-/

set_option autoImplicit false

namespace JubileeV9.M16

open scoped BigOperators
open Finset

/-! ============================================================================
## Part 0 — TP-Sharded Vector Primitives, Weighted RMSNorm & Robe Operators
============================================================================ -/

/-- Local activation shard owned by a single TP rank (`d` channels). -/
abbrev ShardVec (d : ℕ) := Fin d → ℝ

/-- Global hidden state partitioned across `P` TP ranks, `d` channels per rank. -/
abbrev TPVec (P d : ℕ) := Fin P → ShardVec d

/-- Rank-local Euclidean dot product on a single TP shard. -/
def shardDot {d : ℕ} (u v : ShardVec d) : ℝ :=
  ∑ j : Fin d, u j * v j

/-- Rank-local squared Euclidean norm on a single TP shard. -/
def shardNormSq {d : ℕ} (u : ShardVec d) : ℝ :=
  shardDot u u

/-- Global Euclidean dot product summed across all `P` TP ranks. -/
def globalDot {P d : ℕ} (u v : TPVec P d) : ℝ :=
  ∑ r : Fin P, shardDot (u r) (v r)

/-- Global squared Euclidean norm across all `P` TP ranks. -/
def globalNormSq {P d : ℕ} (u : TPVec P d) : ℝ :=
  globalDot u u

/-- Shard-local diagonal gain multiplication `Γ_r x_r = γ_r ⊙ x_r`. -/
def shardGam {d : ℕ} (γ x : ShardVec d) : ShardVec d :=
  fun j => γ j * x j

/-- Shard-local inverse diagonal gain `Γ_r⁻¹ y_r`. -/
noncomputable def shardGamInv {d : ℕ} (γ y : ShardVec d) : ShardVec d :=
  fun j => y j / γ j

/-- Global diagonal gain multiplication `Γ x = ⊕_r (γ_r ⊙ x_r)`. -/
def tpGam {P d : ℕ} (γ x : TPVec P d) : TPVec P d :=
  fun r => shardGam (γ r) (x r)

/-- Global inverse diagonal gain `Γ⁻¹ y = ⊕_r (Γ_r⁻¹ y_r)`. -/
noncomputable def tpGamInv {P d : ℕ} (γ y : TPVec P d) : TPVec P d :=
  fun r => shardGamInv (γ r) (y r)

/-- Predicate stating that an operator `T` on TP-sharded vectors is strictly rank-local
    (each rank `r` computes its output slice purely from its own input slice `x r` —
    requiring **0 cross-rank `AllReduce` barriers**). -/
def IsTPLocal {P d : ℕ} (T : TPVec P d → TPVec P d) : Prop :=
  ∃ f : (r : Fin P) → ShardVec d → ShardVec d, ∀ x r, T x r = f r (x r)

/-- Lift a family of per-rank maps into a global TP-local operator. -/
def tpLiftFun {P d : ℕ} (f : (r : Fin P) → ShardVec d → ShardVec d) (x : TPVec P d) : TPVec P d :=
  fun r => f r (x r)

/-- Lift a family of per-rank linear maps into a global TP-local linear operator. -/
def tpLiftLin {P d : ℕ} (L : (r : Fin P) → (ShardVec d →ₗ[ℝ] ShardVec d)) (x : TPVec P d) :
    TPVec P d :=
  fun r => L r (x r)

noncomputable section

/-- Dense global Householder reflection across all `P` TP ranks
    (`H_u(x) = x - (2 ⟨u, x⟩ / ‖u‖²) u`). Requires cross-rank `AllReduce` whenever `u`
    has support on `≥ 2` ranks. -/
def denseHouseholder {P d : ℕ} (u x : TPVec P d) : TPVec P d :=
  fun r j => x r j - (2 * globalDot u x / globalNormSq u) * u r j

/-- Naive drop-in approximation that skips the cross-rank `AllReduce` on `⟨u, x⟩`, substituting
    only the local shard dot product `shardDot (u r) (x r)` with the global denominator. -/
def naiveLocalDotDenseHouseholder {P d : ℕ} (u x : TPVec P d) : TPVec P d :=
  fun r j => x r j - (2 * shardDot (u r) (x r) / globalNormSq u) * u r j

/-- Shard-local Householder reflection on a single TP rank (exact identity when `u_r = 0`). -/
def localHouseholder {d : ℕ} (u x : ShardVec d) : ShardVec d :=
  if shardNormSq u = 0 then x
  else fun j => x j - (2 * shardDot u x / shardNormSq u) * u j

/-- **Block-Diagonal TP-Local Householder Robe:** applies `localHouseholder (u r)` strictly
    within each TP rank's local shard — **0 extra NCCL `AllReduce` barriers**. -/
def tpBlockRobe {P d : ℕ} (u x : TPVec P d) : TPVec P d :=
  fun r => localHouseholder (u r) (x r)

/-- TP-local conjugate output map `⊕_r (Γ_r H_{u_r} Γ_r⁻¹)` — strictly rank-local (**0 extra
    `AllReduce`**). -/
def tpBlockConj {P d : ℕ} (γ u y : TPVec P d) : TPVec P d :=
  fun r => shardGam (γ r) (localHouseholder (u r) (shardGamInv (γ r) (y r)))

/-- Inverse-conjugated TP-local robe `⊕_r (Γ_r⁻¹ H_{u_r} Γ_r)` (e.g. pre-AWQ scale conjugation). -/
def tpBlockConjInv {P d : ℕ} (s u x : TPVec P d) : TPVec P d :=
  fun r => shardGamInv (s r) (localHouseholder (u r) (shardGam (s r) (x r)))

/-- Finite composition of TP-local block Householder robes applied left-to-right. -/
def tpBlockApplyList {P d : ℕ} : List (TPVec P d) → TPVec P d → TPVec P d
  | [], x => x
  | u :: us, x => tpBlockApplyList us (tpBlockRobe u x)

/-- Matching finite composition of TP-local conjugate robes `⊕_r (Γ_r H_{u_r} Γ_r⁻¹)`. -/
def tpBlockConjList {P d : ℕ} (γ : TPVec P d) : List (TPVec P d) → TPVec P d → TPVec P d
  | [], y => y
  | u :: us, y => tpBlockConjList γ us (tpBlockConj γ u y)

/-- Global `RMS_ε(x) = √(‖x‖² / (P·d) + ε)` across all `P` TP ranks. -/
def tpRms {P d : ℕ} (ε : ℝ) (x : TPVec P d) : ℝ :=
  Real.sqrt (globalNormSq x / ((P * d : ℕ) : ℝ) + ε)

/-- Global weighted `RMSNorm_γ(x) = γ ⊙ x / RMS_ε(x)` across `P` TP shards. -/
def weightedRMSNorm {P d : ℕ} (γ : TPVec P d) (ε : ℝ) (x : TPVec P d) : TPVec P d :=
  fun r j => γ r j * x r j / tpRms ε x

/-- Normalized pre-gain vector `x / RMS_ε(x)` across `P` TP shards. -/
def tpNrm {P d : ℕ} (ε : ℝ) (x : TPVec P d) : TPVec P d :=
  fun r j => x r j / tpRms ε x

/-- Normalized contrast `δ̂ = x₁ / RMS_ε(x₁) - x₂ / RMS_ε(x₂)` across `P` TP shards. -/
def tpContrast {P d : ℕ} (ε : ℝ) (x₁ x₂ : TPVec P d) : TPVec P d :=
  fun r j => tpNrm ε x₁ r j - tpNrm ε x₂ r j

/-- Frozen `RowParallelLinear` reader placed behind global weighted `RMSNorm_γ`. -/
def wrmsReader {P d : ℕ} (w γ : TPVec P d) (ε : ℝ) (x : TPVec P d) : ℝ :=
  globalDot w (weightedRMSNorm γ ε x)

/-- Intertwining relation for global weighted `RMSNorm_γ`:
    `weightedRMSNorm γ ε (T x) = U (weightedRMSNorm γ ε x)` for all `x`. -/
def TPIntertwines {P d : ℕ} (γ : TPVec P d) (ε : ℝ) (T U : TPVec P d → TPVec P d) : Prop :=
  ∀ x, weightedRMSNorm γ ε (T x) = U (weightedRMSNorm γ ε x)

/-! ### Basic Shard & Global Euclidean Lemmas -/

lemma shardNormSq_nonneg {d : ℕ} (u : ShardVec d) : 0 ≤ shardNormSq u := by
  unfold shardNormSq shardDot
  exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _

lemma shardNormSq_eq_zero_iff {d : ℕ} (u : ShardVec d) : shardNormSq u = 0 ↔ u = 0 := by
  constructor
  · intro h
    unfold shardNormSq shardDot at h
    funext j
    have hz :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => mul_self_nonneg (u i))).mp h j (mem_univ j)
    exact mul_self_eq_zero.mp hz
  · intro h
    subst h
    simp [shardNormSq, shardDot]

lemma shardNormSq_pos_of_ne_zero {d : ℕ} {u : ShardVec d} (hu : u ≠ 0) : 0 < shardNormSq u :=
  lt_of_le_of_ne (shardNormSq_nonneg u) (fun h => hu ((shardNormSq_eq_zero_iff u).mp h.symm))

lemma globalNormSq_nonneg {P d : ℕ} (u : TPVec P d) : 0 ≤ globalNormSq u := by
  unfold globalNormSq globalDot
  exact Finset.sum_nonneg fun r _ => shardNormSq_nonneg (u r)

lemma globalNormSq_eq_zero_iff {P d : ℕ} (u : TPVec P d) : globalNormSq u = 0 ↔ u = 0 := by
  constructor
  · intro h
    unfold globalNormSq globalDot at h
    funext r
    have hr :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun q _ => shardNormSq_nonneg (u q))).mp h r (mem_univ r)
    exact (shardNormSq_eq_zero_iff (u r)).mp hr
  · intro h
    subst h
    simp [globalNormSq, globalDot, shardDot]

lemma globalNormSq_pos_of_shard_ne {P d : ℕ} {u : TPVec P d} {r : Fin P} (hr : u r ≠ 0) :
    0 < globalNormSq u := by
  have hpos : 0 < shardNormSq (u r) := shardNormSq_pos_of_ne_zero hr
  have hle : shardNormSq (u r) ≤ globalNormSq u :=
    Finset.single_le_sum (f := fun s => shardNormSq (u s))
      (fun s _ => shardNormSq_nonneg (u s)) (mem_univ r)
  linarith

lemma shardDot_comm {d : ℕ} (u v : ShardVec d) : shardDot u v = shardDot v u := by
  unfold shardDot
  exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

lemma shardDot_localHouseholder_self {d : ℕ} (u x : ShardVec d) (hu : shardNormSq u ≠ 0) :
    shardDot u (localHouseholder u x) = -shardDot u x := by
  simp only [localHouseholder, hu, ↓reduceIte]
  let c : ℝ := 2 * shardDot u x / shardNormSq u
  have h : shardDot u (fun j => x j - c * u j) = shardDot u x - c * shardNormSq u := by
    unfold shardNormSq shardDot
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [h]
  dsimp [c]
  field_simp [hu]
  ring

theorem localHouseholder_involutive {d : ℕ} (u x : ShardVec d) :
    localHouseholder u (localHouseholder u x) = x := by
  by_cases hu : shardNormSq u = 0
  · simp [localHouseholder, hu]
  · funext j
    have hdot := shardDot_localHouseholder_self u x hu
    simp only [localHouseholder, hu, ↓reduceIte] at hdot ⊢
    rw [hdot]
    ring

theorem localHouseholder_dot_preserving {d : ℕ} (u x y : ShardVec d) :
    shardDot (localHouseholder u x) (localHouseholder u y) = shardDot x y := by
  by_cases hu : shardNormSq u = 0
  · simp [localHouseholder, hu]
  · simp only [localHouseholder, hu, ↓reduceIte]
    let cx : ℝ := 2 * shardDot u x / shardNormSq u
    let cy : ℝ := 2 * shardDot u y / shardNormSq u
    have hexp :
        shardDot (fun j => x j - cx * u j) (fun j => y j - cy * u j) =
          shardDot x y - cx * shardDot u y - cy * shardDot u x + cx * cy * shardNormSq u := by
      unfold shardNormSq shardDot
      simp_rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun _ _ => by ring
    rw [hexp]
    dsimp [cx, cy]
    field_simp [hu]
    ring

theorem localHouseholder_isometry {d : ℕ} (u x : ShardVec d) :
    shardNormSq (localHouseholder u x) = shardNormSq x :=
  localHouseholder_dot_preserving u x x

theorem localHouseholder_linear {d : ℕ} (u x y : ShardVec d) (α : ℝ) :
    localHouseholder u (fun j => α * x j) = (fun j => α * localHouseholder u x j) ∧
    localHouseholder u (fun j => x j - y j) =
      (fun j => localHouseholder u x j - localHouseholder u y j) := by
  by_cases hu : shardNormSq u = 0
  · simp [localHouseholder, hu]
  · constructor
    · funext j
      have hdot : shardDot u (fun k => α * x k) = α * shardDot u x := by
        unfold shardDot
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun _ _ => by ring
      simp only [localHouseholder, hu, ↓reduceIte, hdot]
      ring
    · funext j
      have hdot : shardDot u (fun k => x k - y k) = shardDot u x - shardDot u y := by
        unfold shardDot
        rw [← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun _ _ => by ring
      simp only [localHouseholder, hu, ↓reduceIte, hdot]
      ring

/-! ============================================================================
## Part 1 — Dense Cross-Rank AllReduce Wall & Naive Drop-In Countermodels
============================================================================ -/

/-- **THEOREM 1 (`[OBSTRUCTION]` Dense Cross-Rank AllReduce Wall):**
    If a dense Householder vector `u` has nonzero support on at least two distinct TP ranks
    `r ≠ s`, then NO TP-local per-rank operator `f q : ShardVec d → ShardVec d` can compute
    `denseHouseholder u`: changing rank `s`'s input strictly alters rank `r`'s output, forcing
    an extra cross-rank `AllReduce` barrier per robe. -/
theorem dense_householder_not_tp_local {P d : ℕ} (u : TPVec P d)
    (r s : Fin P) (hrs : r ≠ s) (hr : u r ≠ 0) (hs : u s ≠ 0) :
    ¬ IsTPLocal (denseHouseholder u) := by
  rintro ⟨f, hf⟩
  have hnr : ∃ j, u r j ≠ 0 := by
    by_contra hall
    push Not at hall
    exact hr (funext hall)
  obtain ⟨j0, hj0⟩ := hnr
  let x0 : TPVec P d := fun _ _ => 0
  let x1 : TPVec P d := fun q j => if q = s then u s j else 0
  have hsame_r : x1 r = x0 r := by
    funext j
    simp [x0, x1, hrs]
  have heq : denseHouseholder u x1 r j0 = denseHouseholder u x0 r j0 := by
    have h1 := congrFun (hf x1 r) j0
    have h0 := congrFun (hf x0 r) j0
    rw [h1, h0, hsame_r]
  have hd0 : globalDot u x0 = 0 := by
    simp [globalDot, shardDot, x0]
  have hd1 : globalDot u x1 = shardNormSq (u s) := by
    unfold globalDot shardNormSq
    rw [Finset.sum_eq_single s]
    · simp [x1, shardDot]
    · intro q _ hqs
      simp [x1, hqs, shardDot]
    · intro h
      exact absurd (mem_univ s) h
  have hpos_s : 0 < shardNormSq (u s) := shardNormSq_pos_of_ne_zero hs
  have hpos_g : 0 < globalNormSq u := globalNormSq_pos_of_shard_ne hr
  simp only [denseHouseholder, x0, x1, hrs, ↓reduceIte, hd0, hd1, mul_zero, zero_div, zero_mul,
    sub_zero, zero_sub] at heq
  have hzero : 2 * shardNormSq (u s) / globalNormSq u * u r j0 = 0 := by linarith
  have hcoeff : 2 * shardNormSq (u s) / globalNormSq u ≠ 0 :=
    ne_of_gt (div_pos (by linarith) hpos_g)
  exact (mul_ne_zero hcoeff hj0) hzero

/-- **THEOREM 2 (Single-Rank Dense Robe Equals TP-Local Block Robe):**
    When a dense Householder vector `u` is supported on a single TP rank `r₀` (`u r = 0` for
    `r ≠ r₀`), the global reflection `denseHouseholder u` coincides identically with the
    zero-`AllReduce` block robe `tpBlockRobe u`. -/
theorem dense_householder_single_rank_eq_tpBlockRobe {P d : ℕ} (u : TPVec P d) (r₀ : Fin P)
    (hsupp : ∀ r, r ≠ r₀ → u r = 0) :
    denseHouseholder u = tpBlockRobe u := by
  funext x r j
  have hgn : globalNormSq u = shardNormSq (u r₀) := by
    unfold globalNormSq globalDot shardNormSq
    rw [Finset.sum_eq_single r₀]
    · intro q _ hne
      simp [hsupp q hne, shardDot]
    · intro h
      exact absurd (mem_univ r₀) h
  have hgd : globalDot u x = shardDot (u r₀) (x r₀) := by
    unfold globalDot
    rw [Finset.sum_eq_single r₀]
    · intro q _ hne
      simp [hsupp q hne, shardDot]
    · intro h
      exact absurd (mem_univ r₀) h
  by_cases hr : r = r₀
  · subst hr
    by_cases hu0 : shardNormSq (u r) = 0
    · have hur : u r = 0 := (shardNormSq_eq_zero_iff _).mp hu0
      simp [denseHouseholder, tpBlockRobe, localHouseholder, hur]
    · simp [denseHouseholder, tpBlockRobe, localHouseholder, hu0, hgn, hgd]
  · have hur : u r = 0 := hsupp r hr
    simp [denseHouseholder, tpBlockRobe, localHouseholder, hur]

/-- **THEOREM 3 (`Upper == Lower` Sharp Locality Dichotomy for Dense Householder Robes):**
    A dense Householder reflection `denseHouseholder u` is TP-local (0 extra `AllReduce`)
    **if and only if** `u` is supported on at most one TP rank. -/
theorem dense_householder_tp_local_iff {P d : ℕ} (u : TPVec P d) :
    IsTPLocal (denseHouseholder u) ↔ (∀ r s : Fin P, u r ≠ 0 → u s ≠ 0 → r = s) := by
  constructor
  · intro hloc r s hr hs
    by_contra hrs
    exact dense_householder_not_tp_local u r s hrs hr hs hloc
  · intro hone
    by_cases hex : ∃ r₀ : Fin P, u r₀ ≠ 0
    · obtain ⟨r₀, hr₀⟩ := hex
      have hsupp : ∀ r, r ≠ r₀ → u r = 0 := by
        intro r hne
        by_contra hru
        exact hne (hone r r₀ hru hr₀)
      rw [dense_householder_single_rank_eq_tpBlockRobe u r₀ hsupp]
      exact ⟨fun r => localHouseholder (u r), fun _ _ => rfl⟩
    · push Not at hex
      refine ⟨fun _ x => x, fun x r => ?_⟩
      funext j
      simp [denseHouseholder, hex r]

/-- **THEOREM 4 (`[COUNTERMODEL]` Skipping Cross-Rank `AllReduce` Breaks Isometry & Involution):**
    On `P = 2, d = 1` with dense cross-rank vector `u = ![![1], ![1]]` and `x = ![![1], ![0]]`,
    naively omitting the cross-rank `AllReduce` (`naiveLocalDotDenseHouseholder`) collapses `x`
    to `0`, violating both Euclidean norm preservation (`0 ≠ 1`) and `Hot == Cold` involution
    (`0 ≠ x`). -/
theorem naive_skip_allreduce_breaks_isometry_and_involution :
    let u : TPVec 2 1 := ![![1], ![1]]
    let x : TPVec 2 1 := ![![1], ![0]]
    globalNormSq (naiveLocalDotDenseHouseholder u x) = 0 ∧
    globalNormSq x = 1 ∧
    naiveLocalDotDenseHouseholder u (naiveLocalDotDenseHouseholder u x) ≠ x := by
  intro u x
  have hgn : globalNormSq u = 2 := by
    simp [globalNormSq, globalDot, shardDot, Fin.sum_univ_two, u]
    norm_num
  have hzero : naiveLocalDotDenseHouseholder u x = 0 := by
    funext r j
    fin_cases r <;> fin_cases j <;>
      simp [naiveLocalDotDenseHouseholder, hgn, shardDot, u, x]
  refine ⟨by rw [hzero]; simp [globalNormSq, globalDot, shardDot], ?_, ?_⟩
  · simp [globalNormSq, globalDot, shardDot, Fin.sum_univ_two, x]
  · intro heq
    rw [hzero] at heq
    have h0 := congrFun (congrFun heq 0) 0
    simp [naiveLocalDotDenseHouseholder, shardDot, u, x] at h0

/-- **THEOREM 5 (`[COUNTERMODEL]` Naive Unconjugated TP-Local Robe Breaks Weighted `RMSNorm_γ`):**
    On `P = 2, d = 2` with non-uniform gains `γ = ![![3, 1], ![2, 5]]`, applying `tpBlockRobe u`
    on both sides of `weightedRMSNorm γ 1` without `Γ_r H_{u_r} Γ_r⁻¹` conjugation breaks
    equivariance (`weightedRMSNorm γ 1 (tpBlockRobe u x) ≠ tpBlockRobe u (weightedRMSNorm γ 1 x)`). -/
theorem naive_unconjugated_robe_breaks_wrms :
    let γ : TPVec 2 2 := ![![3, 1], ![2, 5]]
    let u : TPVec 2 2 := ![![1, -1], ![0, 0]]
    let x : TPVec 2 2 := ![![1, 0], ![0, 0]]
    weightedRMSNorm γ 1 (tpBlockRobe u x) ≠ tpBlockRobe u (weightedRMSNorm γ 1 x) := by
  intro γ u x heq
  have hu0 : shardNormSq (u 0) = 2 := by
    simp [shardNormSq, shardDot, Fin.sum_univ_two, u]
    norm_num
  have hgx : globalNormSq x = 1 := by
    simp [globalNormSq, globalDot, shardDot, Fin.sum_univ_two, x]
  have hgr : globalNormSq (tpBlockRobe u x) = 1 := by
    have hiso : globalNormSq (tpBlockRobe u x) = globalNormSq x := by
      unfold globalNormSq globalDot tpBlockRobe
      exact Finset.sum_congr rfl fun r _ => localHouseholder_isometry (u r) (x r)
    rw [hiso, hgx]
  have h01 := congrFun (congrFun heq 0) 1
  have hden_pos : 0 < tpRms (P := 2) (d := 2) 1 x := by
    unfold tpRms
    apply Real.sqrt_pos.mpr
    rw [hgx]
    norm_num
  have hden_eq : tpRms (P := 2) (d := 2) 1 (tpBlockRobe u x) = tpRms (P := 2) (d := 2) 1 x := by
    unfold tpRms
    rw [hgr, hgx]
  have hlhs : weightedRMSNorm γ 1 (tpBlockRobe u x) 0 1 = 1 / tpRms 1 x := by
    unfold weightedRMSNorm
    rw [hden_eq]
    simp only [tpBlockRobe, localHouseholder, hu0, show (2 : ℝ) ≠ 0 by norm_num, ↓reduceIte,
      shardDot, Fin.sum_univ_two, γ, u, x]
    norm_num
  have hrhs : tpBlockRobe u (weightedRMSNorm γ 1 x) 0 1 = 3 / tpRms 1 x := by
    simp only [tpBlockRobe, localHouseholder]
    rw [hu0]
    simp only [show (2 : ℝ) ≠ 0 by norm_num, ↓reduceIte, shardDot, Fin.sum_univ_two,
      weightedRMSNorm, γ, u, x, Matrix.cons_val_zero, Matrix.cons_val_one]
    ring
  rw [hlhs, hrhs] at h01
  have hmul := congrArg (fun z => z * tpRms 1 x) h01
  have hne : tpRms 1 x ≠ 0 := ne_of_gt hden_pos
  field_simp [hne] at hmul
  linarith

/-! ============================================================================
## Part 2 — Zero-AllReduce Block-Diagonal TP-Local Conjugate Robe & Intertwiner Law
============================================================================ -/

/-- **THEOREM 6 (`tpBlockRobe` is Strictly TP-Local — 0 Cross-Rank `AllReduce`):** -/
theorem tp_block_robe_is_tp_local {P d : ℕ} (u : TPVec P d) :
    IsTPLocal (tpBlockRobe u) :=
  ⟨fun r => localHouseholder (u r), fun _ _ => rfl⟩

/-- **THEOREM 7 (`tpBlockConj` is Strictly TP-Local — 0 Cross-Rank `AllReduce`):** -/
theorem tp_block_conj_is_tp_local {P d : ℕ} (γ u : TPVec P d) :
    IsTPLocal (tpBlockConj γ u) :=
  ⟨fun r y => shardGam (γ r) (localHouseholder (u r) (shardGamInv (γ r) y)), fun _ _ => rfl⟩

/-- **THEOREM 8 (Zero-AllReduce Block-Diagonal TP-Local Conjugate Householder Robe):**
    For ANY `P` TP ranks, shard width `d`, nonzero per-channel gains `γ`, shard reflection axes
    `u`, activation `x`, and `ε`, the strictly TP-local robe `tpBlockRobe u` requires **0 extra
    `AllReduce`** barriers and simultaneously satisfies:
    1. Exact `Hot == Cold` involution: `tpBlockRobe u (tpBlockRobe u x) = x`,
    2. Exact global Euclidean isometry: `globalNormSq (tpBlockRobe u x) = globalNormSq x`,
    3. Exact global weighted-`RMSNorm_γ` conjugate equivariance with the strictly TP-local output
       action `⊕_r (Γ_r H_{u_r} Γ_r⁻¹)`. -/
theorem tp_block_householder_involutive_isometry_rmsnorm {P d : ℕ}
    (γ u x : TPVec P d) (ε : ℝ) (hγ : ∀ r j, γ r j ≠ 0) :
    tpBlockRobe u (tpBlockRobe u x) = x ∧
    globalNormSq (tpBlockRobe u x) = globalNormSq x ∧
    weightedRMSNorm γ ε (tpBlockRobe u x) = tpBlockConj γ u (weightedRMSNorm γ ε x) := by
  have hinv : tpBlockRobe u (tpBlockRobe u x) = x := by
    funext r
    exact localHouseholder_involutive (u r) (x r)
  have hiso : globalNormSq (tpBlockRobe u x) = globalNormSq x := by
    unfold globalNormSq globalDot tpBlockRobe
    exact Finset.sum_congr rfl fun r _ => localHouseholder_isometry (u r) (x r)
  refine ⟨hinv, hiso, ?_⟩
  funext r j
  unfold weightedRMSNorm tpBlockConj shardGam shardGamInv tpRms
  rw [hiso]
  set denom := Real.sqrt (globalNormSq x / ((P * d : ℕ) : ℝ) + ε)
  have hcancel : (fun k => γ r k * x r k / denom / γ r k) = (fun k => (1 / denom) * x r k) := by
    funext k
    have hgk := hγ r k
    field_simp [hgk]
  rw [hcancel]
  have hlin := (localHouseholder_linear (u r) (x r) (x r) (1 / denom)).1
  rw [congrFun hlin j]
  unfold tpBlockRobe
  ring

/-- **THEOREM 9 (Post-Norm Conjugate Robe Involution):**
    The TP-local post-norm conjugate map `⊕_r (Γ_r H_{u_r} Γ_r⁻¹)` is itself an exact involution
    (`Hot == Cold` pull-off without any cross-rank communication). -/
theorem tp_block_conj_involutive {P d : ℕ} (γ u y : TPVec P d) (hγ : ∀ r j, γ r j ≠ 0) :
    tpBlockConj γ u (tpBlockConj γ u y) = y := by
  funext r j
  unfold tpBlockConj shardGam shardGamInv
  have hcancel :
      (fun k => γ r k * localHouseholder (u r) (fun m => y r m / γ r m) k / γ r k) =
        localHouseholder (u r) (fun m => y r m / γ r m) := by
    funext k
    have hgk := hγ r k
    field_simp [hgk]
  rw [hcancel, localHouseholder_involutive]
  have hgj := hγ r j
  field_simp [hgj]

/-- **THEOREM 10 (Exact Global Inner-Product Preservation):**
    `tpBlockRobe u` preserves global Euclidean inner products identically across all `P` shards. -/
theorem tp_block_robe_dot_preserving {P d : ℕ} (u x y : TPVec P d) :
    globalDot (tpBlockRobe u x) (tpBlockRobe u y) = globalDot x y := by
  unfold globalDot tpBlockRobe
  exact Finset.sum_congr rfl fun r _ => localHouseholder_dot_preserving (u r) (x r) (y r)

/-- **THEOREM 11 (`k!` Order Invariance for Disjoint-Rank TP-Local Robes):**
    Two TP-local robes `u, v` active on disjoint sets of TP ranks commute identically,
    preserving exact `k!` enrollment-order invariance across independent shards. -/
theorem tp_block_robe_commutes_disjoint_ranks {P d : ℕ} (u v x : TPVec P d)
    (hdisj : ∀ r : Fin P, u r = 0 ∨ v r = 0) :
    tpBlockRobe u (tpBlockRobe v x) = tpBlockRobe v (tpBlockRobe u x) := by
  funext r
  unfold tpBlockRobe
  rcases hdisj r with hu | hv
  · have hu0 : shardNormSq (u r) = 0 := (shardNormSq_eq_zero_iff _).mpr hu
    simp [localHouseholder, hu0]
  · have hv0 : shardNormSq (v r) = 0 := (shardNormSq_eq_zero_iff _).mpr hv
    simp [localHouseholder, hv0]

lemma tpBlockApplyList_append {P d : ℕ} (us vs : List (TPVec P d)) (x : TPVec P d) :
    tpBlockApplyList (us ++ vs) x = tpBlockApplyList vs (tpBlockApplyList us x) := by
  induction us generalizing x with
  | nil => rfl
  | cons u us ih =>
    simp only [List.cons_append, tpBlockApplyList]
    exact ih (tpBlockRobe u x)

/-- **THEOREM 12 (Multi-Robe Composition: TP-Locality, Reverse Pull-Off, Isometry & `RMSNorm`):**
    Any finite composition `tpBlockApplyList us` of TP-local block Householder robes remains
    strictly TP-local (0 extra `AllReduce`), preserves global norm, intertwines global
    weighted `RMSNorm_γ`, and pulls off exactly via `us.reverse` (`Hot == Cold`). -/
theorem tp_block_list_involutive_isometry_rmsnorm {P d : ℕ}
    (γ : TPVec P d) (ε : ℝ) (hγ : ∀ r j, γ r j ≠ 0) (us : List (TPVec P d)) :
    IsTPLocal (tpBlockApplyList us) ∧
    (∀ x, tpBlockApplyList us.reverse (tpBlockApplyList us x) = x) ∧
    (∀ x, globalNormSq (tpBlockApplyList us x) = globalNormSq x) ∧
    (∀ x, weightedRMSNorm γ ε (tpBlockApplyList us x) =
      tpBlockConjList γ us (weightedRMSNorm γ ε x)) := by
  induction us with
  | nil =>
    refine ⟨⟨fun _ x => x, fun _ _ => rfl⟩, fun _ => rfl, fun _ => rfl, fun _ => rfl⟩
  | cons u us ih =>
    obtain ⟨⟨f, hf⟩, hrev, hiso, hrms⟩ := ih
    refine ⟨⟨fun r x => f r (localHouseholder (u r) x), fun x r => hf (tpBlockRobe u x) r⟩,
      ?_, ?_, ?_⟩
    · intro x
      rw [tpBlockApplyList, List.reverse_cons, tpBlockApplyList_append, hrev (tpBlockRobe u x),
        tpBlockApplyList, tpBlockApplyList]
      exact (tp_block_householder_involutive_isometry_rmsnorm γ u x ε hγ).1
    · intro x
      rw [tpBlockApplyList, hiso (tpBlockRobe u x)]
      exact (tp_block_householder_involutive_isometry_rmsnorm γ u x ε hγ).2.1
    · intro x
      rw [tpBlockApplyList, tpBlockConjList, hrms (tpBlockRobe u x),
        (tp_block_householder_involutive_isometry_rmsnorm γ u x ε hγ).2.2]

/-! ### Exact `Upper == Lower` Classification of TP-Local Weighted-`RMSNorm` Intertwiners -/

lemma shardNormSq_smul {d : ℕ} (c : ℝ) (x : ShardVec d) :
    shardNormSq (c • x) = c ^ 2 * shardNormSq x := by
  unfold shardNormSq shardDot
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Pi.smul_apply, smul_eq_mul]
  ring

lemma globalNormSq_smul {P d : ℕ} (c : ℝ) (x : TPVec P d) :
    globalNormSq (c • x) = c ^ 2 * globalNormSq x := by
  unfold globalNormSq globalDot
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun r _ => shardNormSq_smul c (x r)

lemma tpRms_pos {P d : ℕ} (ε : ℝ) (hε : 0 < ε) (x : TPVec P d) : 0 < tpRms ε x := by
  unfold tpRms
  apply Real.sqrt_pos.mpr
  have hnn : 0 ≤ globalNormSq x / ((P * d : ℕ) : ℝ) :=
    div_nonneg (globalNormSq_nonneg x) (Nat.cast_nonneg _)
  linarith

lemma tpRms_sq_mul {P d : ℕ} (hP : 0 < P) (hd : 0 < d) (ε : ℝ) (hε : 0 ≤ ε) (x : TPVec P d) :
    tpRms ε x ^ 2 * ((P * d : ℕ) : ℝ) = globalNormSq x + ε * ((P * d : ℕ) : ℝ) := by
  have hPD_pos : 0 < P * d := Nat.mul_pos hP hd
  have hPD : ((P * d : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hPD_pos.ne'
  have harg : 0 ≤ globalNormSq x / ((P * d : ℕ) : ℝ) + ε :=
    add_nonneg (div_nonneg (globalNormSq_nonneg x) (Nat.cast_nonneg _)) hε
  unfold tpRms
  rw [Real.sq_sqrt harg, add_mul, div_mul_cancel₀ _ hPD]

lemma weightedRMSNorm_shard_eq_smul {P d : ℕ} (γ : TPVec P d) (ε : ℝ) (x : TPVec P d) (r : Fin P) :
    weightedRMSNorm γ ε x r = (tpRms ε x)⁻¹ • shardGam (γ r) (x r) := by
  funext j
  simp only [weightedRMSNorm, shardGam, Pi.smul_apply, smul_eq_mul]
  ring

lemma shardGam_smul {d : ℕ} (γ : ShardVec d) (c : ℝ) (x : ShardVec d) :
    shardGam γ (c • x) = c • shardGam γ x := by
  funext j
  simp only [shardGam, Pi.smul_apply, smul_eq_mul]
  ring

lemma shardGam_injective {d : ℕ} {γ : ShardVec d} (hγ : ∀ j, γ j ≠ 0) :
    Function.Injective (shardGam γ) := by
  intro x y h
  funext j
  have hj := congrFun h j
  simp only [shardGam] at hj
  exact mul_left_cancel₀ (hγ j) hj

lemma shardGam_zero {d : ℕ} (γ : ShardVec d) : shardGam γ 0 = 0 := by
  funext j
  simp [shardGam]

lemma tp_intertwine_squared_component {P d : ℕ} (hP : 0 < P) (hd : 0 < d)
    (γ : TPVec P d) (ε : ℝ) (hε : 0 < ε)
    (R A : (r : Fin P) → (ShardVec d →ₗ[ℝ] ShardVec d))
    (hI : TPIntertwines γ ε (tpLiftLin R) (tpLiftLin A))
    (x : TPVec P d) (t : ℝ) (r : Fin P) (j : Fin d) :
    (t ^ 2 * globalNormSq x + ε * ((P * d : ℕ) : ℝ)) * (t * shardGam (γ r) (R r (x r)) j) ^ 2 =
      (t ^ 2 * globalNormSq (tpLiftLin R x) + ε * ((P * d : ℕ) : ℝ)) *
        (t * A r (shardGam (γ r) (x r)) j) ^ 2 := by
  have htx := congrFun (congrFun (hI (t • x)) r) j
  have hsmulR : tpLiftLin R (t • x) = t • tpLiftLin R x := by
    funext q
    change R q (t • x q) = t • R q (x q)
    exact map_smul (R q) t (x q)
  have hlhs : weightedRMSNorm γ ε (tpLiftLin R (t • x)) r j =
      (tpRms ε (t • tpLiftLin R x))⁻¹ * (t * shardGam (γ r) (R r (x r)) j) := by
    rw [hsmulR, weightedRMSNorm_shard_eq_smul]
    simp only [tpLiftLin, shardGam, Pi.smul_apply, smul_eq_mul]
    ring
  have hrhs : tpLiftLin A (weightedRMSNorm γ ε (t • x)) r j =
      (tpRms ε (t • x))⁻¹ * (t * A r (shardGam (γ r) (x r)) j) := by
    have hstep : weightedRMSNorm γ ε (t • x) r =
        ((tpRms ε (t • x))⁻¹ * t) • shardGam (γ r) (x r) := by
      rw [weightedRMSNorm_shard_eq_smul, show (t • x) r = t • x r from rfl, shardGam_smul,
        smul_smul]
    change A r (weightedRMSNorm γ ε (t • x) r) j = _
    rw [hstep, map_smul]
    simp only [Pi.smul_apply, smul_eq_mul]
    ring
  rw [hlhs, hrhs] at htx
  have hr1 : tpRms ε (t • tpLiftLin R x) ≠ 0 := (tpRms_pos ε hε _).ne'
  have hr2 : tpRms ε (t • x) ≠ 0 := (tpRms_pos ε hε _).ne'
  have hkey :
      tpRms ε (t • x) * (t * shardGam (γ r) (R r (x r)) j) =
        tpRms ε (t • tpLiftLin R x) * (t * A r (shardGam (γ r) (x r)) j) := by
    field_simp [hr1, hr2] at htx
    linarith
  have hs1 := tpRms_sq_mul hP hd ε hε.le (t • x)
  have hs2 := tpRms_sq_mul hP hd ε hε.le (t • tpLiftLin R x)
  rw [globalNormSq_smul] at hs1 hs2
  rw [← hs1, ← hs2]
  linear_combination ((P * d : ℕ) : ℝ) *
    (tpRms ε (t • x) * (t * shardGam (γ r) (R r (x r)) j) +
      tpRms ε (t • tpLiftLin R x) * (t * A r (shardGam (γ r) (x r)) j)) * hkey

/-- **THEOREM 13 (`Upper == Lower` Complete Classification of TP-Local Weighted-`RMSNorm` Intertwiners):**
    For `P > 0`, `d > 0`, nonzero `γ`, `ε > 0`, and any injective shardwise linear output maps
    `A_r`, a TP-local linear pair `(⊕_r R_r, ⊕_r A_r)` intertwines global `weightedRMSNorm γ ε`
    **if and only if** EVERY shard map `R_r` is a shard-local Euclidean isometry AND
    `A_r = Γ_r R_r Γ_r⁻¹` on every shard `r`. -/
theorem tp_local_wrms_intertwiner_iff {P d : ℕ} (hP : 0 < P) (hd : 0 < d)
    (γ : TPVec P d) (ε : ℝ) (hγ : ∀ r j, γ r j ≠ 0) (hε : 0 < ε)
    (R A : (r : Fin P) → (ShardVec d →ₗ[ℝ] ShardVec d))
    (hA : ∀ r, Function.Injective (A r)) :
    TPIntertwines γ ε (tpLiftLin R) (tpLiftLin A) ↔
      (∀ r x_r, shardNormSq (R r x_r) = shardNormSq x_r) ∧
      (∀ r x_r, A r (shardGam (γ r) x_r) = shardGam (γ r) (R r x_r)) := by
  constructor
  · intro hI
    have hPD_pos : (0 : ℝ) < ((P * d : ℕ) : ℝ) := by exact_mod_cast Nat.mul_pos hP hd
    have hεPD : 0 < ε * ((P * d : ℕ) : ℝ) := mul_pos hε hPD_pos
    have hPQ : ∀ x r j,
        (shardGam (γ r) (R r (x r)) j) ^ 2 = (A r (shardGam (γ r) (x r)) j) ^ 2 ∧
        (shardGam (γ r) (R r (x r)) j) ^ 2 * globalNormSq x =
          (A r (shardGam (γ r) (x r)) j) ^ 2 * globalNormSq (tpLiftLin R x) := by
      intro x r j
      have h1 := tp_intertwine_squared_component hP hd γ ε hε R A hI x 1 r j
      have h2 := tp_intertwine_squared_component hP hd γ ε hε R A hI x 2 r j
      have f2 :
          (shardGam (γ r) (R r (x r)) j) ^ 2 * globalNormSq x =
            (A r (shardGam (γ r) (x r)) j) ^ 2 * globalNormSq (tpLiftLin R x) := by
        linear_combination (h2 - 4 * h1) / 12
      have h3 :
          (ε * ((P * d : ℕ) : ℝ)) *
            ((shardGam (γ r) (R r (x r)) j) ^ 2 - (A r (shardGam (γ r) (x r)) j) ^ 2) = 0 := by
        linear_combination h1 - f2
      have h4 := (mul_eq_zero.mp h3).resolve_left hεPD.ne'
      exact ⟨by linarith, f2⟩
    have hiso : ∀ r x_r, shardNormSq (R r x_r) = shardNormSq x_r := by
      intro r₀ x_r
      let x : TPVec P d := fun r => if r = r₀ then x_r else 0
      have hgx : globalNormSq x = shardNormSq x_r := by
        unfold globalNormSq globalDot shardNormSq
        rw [Finset.sum_eq_single r₀]
        · simp [x]
        · intro q _ hne
          simp [x, hne, shardDot]
        · intro h
          exact absurd (mem_univ r₀) h
      have hgr : globalNormSq (tpLiftLin R x) = shardNormSq (R r₀ x_r) := by
        unfold globalNormSq globalDot shardNormSq tpLiftLin
        rw [Finset.sum_eq_single r₀]
        · simp [x]
        · intro q _ hne
          simp [x, hne, map_zero, shardDot]
        · intro h
          exact absurd (mem_univ r₀) h
      by_cases hRx : R r₀ x_r = 0
      · have hq : ∀ j, A r₀ (shardGam (γ r₀) x_r) j = 0 := by
          intro j
          have h := (hPQ x r₀ j).1
          simp only [x, ↓reduceIte, hRx, shardGam_zero, Pi.zero_apply] at h
          have hsq : (A r₀ (shardGam (γ r₀) x_r) j) ^ 2 = 0 := by linarith
          exact (pow_eq_zero_iff two_ne_zero).mp hsq
        have hAg : A r₀ (shardGam (γ r₀) x_r) = A r₀ 0 := by
          rw [map_zero]
          funext j
          exact hq j
        have hg0 : shardGam (γ r₀) x_r = 0 := hA r₀ hAg
        have hx0 : x_r = 0 := shardGam_injective (hγ r₀) (by rw [hg0, shardGam_zero])
        rw [hx0, map_zero]
      · obtain ⟨j, hj⟩ : ∃ j, R r₀ x_r j ≠ 0 := by
          by_contra hcon
          push Not at hcon
          exact hRx (funext hcon)
        have hp : (shardGam (γ r₀) (R r₀ x_r) j) ^ 2 ≠ 0 :=
          pow_ne_zero 2 (mul_ne_zero (hγ r₀ j) hj)
        have h1 := (hPQ x r₀ j).1
        have h2 := (hPQ x r₀ j).2
        simp only [x, ↓reduceIte, hgx, hgr] at h1 h2
        rw [← h1] at h2
        exact (mul_left_cancel₀ hp h2).symm
    refine ⟨hiso, fun r₀ x_r => ?_⟩
    let x : TPVec P d := fun r => if r = r₀ then x_r else 0
    have hgn : globalNormSq (tpLiftLin R x) = globalNormSq x := by
      unfold globalNormSq globalDot tpLiftLin
      exact Finset.sum_congr rfl fun r _ => hiso r (x r)
    have hrms_eq : tpRms ε (tpLiftLin R x) = tpRms ε x := by
      unfold tpRms
      rw [hgn]
    have hEq := congrFun (hI x) r₀
    change weightedRMSNorm γ ε (tpLiftLin R x) r₀ = A r₀ (weightedRMSNorm γ ε x r₀) at hEq
    rw [weightedRMSNorm_shard_eq_smul, weightedRMSNorm_shard_eq_smul, map_smul, hrms_eq] at hEq
    simp only [tpLiftLin, x, ↓reduceIte] at hEq
    have hinv_ne : (tpRms ε x)⁻¹ ≠ 0 := inv_ne_zero (tpRms_pos ε hε x).ne'
    exact (smul_right_injective (ShardVec d) hinv_ne hEq).symm
  · rintro ⟨hiso, hconj⟩ x
    have hgn : globalNormSq (tpLiftLin R x) = globalNormSq x := by
      unfold globalNormSq globalDot tpLiftLin
      exact Finset.sum_congr rfl fun r _ => hiso r (x r)
    have hrms_eq : tpRms ε (tpLiftLin R x) = tpRms ε x := by
      unfold tpRms
      rw [hgn]
    funext r
    change weightedRMSNorm γ ε (tpLiftLin R x) r = A r (weightedRMSNorm γ ε x r)
    rw [weightedRMSNorm_shard_eq_smul, weightedRMSNorm_shard_eq_smul, map_smul, hrms_eq]
    simp only [tpLiftLin]
    rw [hconj r (x r)]

/-- **THEOREM 14 (`W4A16` AWQ Diagonal Scale Conjugation Invariance):**
    For any invertible per-channel AWQ diagonal scale `s` (`∀ r j, s r j ≠ 0`), conjugating a
    TP-local robe by `D_s` (`tpBlockConj` / `tpBlockConjInv`) preserves exact TP locality
    (0 `AllReduce`), exact involution, and exact shardwise norm preservation in the AWQ-scaled
    quantized domain. -/
theorem tp_awq_scale_conjugation_exact {P d : ℕ} (s u x : TPVec P d) (hs : ∀ r j, s r j ≠ 0) :
    IsTPLocal (tpBlockConjInv s u) ∧
    tpBlockConjInv s u (tpBlockConjInv s u x) = x ∧
    tpGam s (tpBlockConjInv s u x) = tpBlockRobe u (tpGam s x) ∧
    (∀ r, shardNormSq (tpGam s (tpBlockConjInv s u x) r) = shardNormSq (tpGam s x r)) := by
  have hgam_inv : ∀ y : TPVec P d, tpGam s (tpGamInv s y) = y := by
    intro y
    funext r j
    have hsj := hs r j
    unfold tpGam tpGamInv shardGam shardGamInv
    field_simp [hsj]
  have hinv_gam : ∀ y : TPVec P d, tpGamInv s (tpGam s y) = y := by
    intro y
    funext r j
    have hsj := hs r j
    unfold tpGam tpGamInv shardGam shardGamInv
    field_simp [hsj]
  have hconj_eq : tpGam s (tpBlockConjInv s u x) = tpBlockRobe u (tpGam s x) := by
    change tpGam s (tpGamInv s (tpBlockRobe u (tpGam s x))) = tpBlockRobe u (tpGam s x)
    exact hgam_inv _
  refine ⟨⟨fun r xr => shardGamInv (s r) (localHouseholder (u r) (shardGam (s r) xr)),
    fun _ _ => rfl⟩, ?_, hconj_eq, ?_⟩
  · change tpGamInv s (tpBlockRobe u (tpGam s (tpBlockConjInv s u x))) = x
    rw [hconj_eq]
    have hinv : tpBlockRobe u (tpBlockRobe u (tpGam s x)) = tpGam s x := by
      funext r
      exact localHouseholder_involutive (u r) (tpGam s x r)
    rw [hinv, hinv_gam]
  · intro r
    rw [hconj_eq]
    exact localHouseholder_isometry (u r) (tpGam s x r)

/-- Routed TP-local robe layer with unconditional `SAFETY` gate: when `safetyActive = true`,
    safety output overrides unconditionally; otherwise `none` executes frozen Cold `W_base`
    and `some u` applies the zero-`AllReduce` TP-local robe before frozen `W_base`. -/
def tpRoutedRobeLayer {P d : ℕ} (w : TPVec P d) (safetyOut : ℝ)
    (safetyActive : Bool) (robe : Option (TPVec P d)) (x : TPVec P d) : ℝ :=
  if safetyActive then safetyOut
  else match robe with
    | none => globalDot w x
    | some u => globalDot w (tpBlockRobe u x)

/-- **THEOREM 15 (Exact `Hot == Cold` Excision & Unconditional `SAFETY` Dominance):**
    1. Excising any routed TP-local robe (`some u ↦ none`) restores exact frozen Cold `globalDot w x`
       (`Hot == Cold`, `DelSHA == 0`).
    2. Pulling off an active robe (`tpBlockRobe u ∘ tpBlockRobe u`) restores exact Cold output.
    3. When `safetyActive = true`, `SAFETY` dominates unconditionally regardless of any user robe `u`. -/
theorem tp_routed_robe_exact_excision_and_safety_dominance {P d : ℕ}
    (w u x : TPVec P d) (safetyOut : ℝ) (robe : Option (TPVec P d)) :
    tpRoutedRobeLayer w safetyOut false none x = globalDot w x ∧
    tpRoutedRobeLayer w safetyOut false (some u) (tpBlockRobe u x) = globalDot w x ∧
    tpRoutedRobeLayer w safetyOut true robe x = safetyOut := by
  refine ⟨rfl, ?_, rfl⟩
  simp only [tpRoutedRobeLayer, Bool.false_eq_true, ↓reduceIte]
  have hinv : tpBlockRobe u (tpBlockRobe u x) = x := by
    funext r
    exact localHouseholder_involutive (u r) (x r)
  rw [hinv]

/-! ============================================================================
## Part 3 — Sharp `Upper == Lower` Un-Aliasing & Disjoint-Support Orbit Wall
============================================================================ -/

/-- **THEOREM 16 (Single-Rank TP-Local Kernel Un-Aliasing):**
    Given ANY `RowParallelLinear` weight row `w` and ANY kernel-aliased pair `x₁, x₂`
    (`globalDot w x₁ = globalDot w x₂`, `δ = x₁ - x₂`), whenever SOME TP rank `r₀` has
    overlapping nonzero support (`w r₀ ≠ 0` and `δ r₀ ≠ 0`), there exists a **SINGLE-RANK**
    TP-local Householder robe `u` (`u r = 0` for all `r ≠ r₀`, **0 extra `AllReduce`**) that
    strictly separates `x₁` and `x₂` without editing `w`. -/
theorem tp_block_robe_unaliases_shared_rank {P d : ℕ}
    (w x₁ x₂ : TPVec P d)
    (halias : globalDot w x₁ = globalDot w x₂)
    (r₀ : Fin P) (hw : w r₀ ≠ 0) (hδ : (fun j => x₁ r₀ j - x₂ r₀ j) ≠ 0) :
    ∃ u : TPVec P d,
      (∀ r, r ≠ r₀ → u r = 0) ∧
      globalDot w (tpBlockRobe u x₁) ≠ globalDot w (tpBlockRobe u x₂) := by
  let δ : TPVec P d := fun r j => x₁ r j - x₂ r j
  have hsum0 : globalDot w δ = 0 := by
    have hsub : globalDot w δ = globalDot w x₁ - globalDot w x₂ := by
      unfold globalDot shardDot δ
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun r _ => ?_
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun _ _ => by ring
    linarith
  have hdiff_eq : ∀ u : TPVec P d, (∀ r, r ≠ r₀ → u r = 0) →
      globalDot w (tpBlockRobe u x₁) - globalDot w (tpBlockRobe u x₂) =
        shardDot (w r₀) (localHouseholder (u r₀) (δ r₀)) - shardDot (w r₀) (δ r₀) := by
    intro u hsupp
    have hstep : globalDot w (tpBlockRobe u x₁) - globalDot w (tpBlockRobe u x₂) =
        globalDot w (tpBlockRobe u δ) := by
      unfold globalDot shardDot tpBlockRobe
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun r _ => ?_
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      have hlin := congrFun ((localHouseholder_linear (u r) (x₁ r) (x₂ r) 1).2) j
      dsimp [δ] at hlin ⊢
      rw [hlin]
      ring
    rw [hstep, ← sub_zero (globalDot w (tpBlockRobe u δ)), ← hsum0]
    unfold globalDot
    rw [← Finset.sum_sub_distrib, Finset.sum_eq_single r₀]
    · rfl
    · intro r _ hne
      have hu0 : u r = 0 := hsupp r hne
      have hn0 : shardNormSq (u r) = 0 := (shardNormSq_eq_zero_iff _).mpr hu0
      simp [tpBlockRobe, localHouseholder, hn0]
    · intro h
      exact absurd (mem_univ r₀) h
  by_cases hloc : shardDot (w r₀) (δ r₀) ≠ 0
  · -- Case 1: local inner product nonzero -> reflect ONLY rank `r₀` along `w r₀` (gap = -2c)
    let u : TPVec P d := fun r => if r = r₀ then w r₀ else 0
    refine ⟨u, fun r hne => by simp [u, hne], ?_⟩
    intro heq
    have hsub := hdiff_eq u (fun r hne => by simp [u, hne])
    rw [heq, sub_self] at hsub
    have hnw : shardNormSq (w r₀) ≠ 0 := fun h => hw ((shardNormSq_eq_zero_iff _).mp h)
    have hflip : shardDot (w r₀) (localHouseholder (u r₀) (δ r₀)) = -shardDot (w r₀) (δ r₀) := by
      simp only [u, ↓reduceIte]
      exact shardDot_localHouseholder_self (w r₀) (δ r₀) hnw
    rw [hflip] at hsub
    exact hloc (by linarith)
  · -- Case 2: local inner product zero -> reflect ONLY rank `r₀` along `w r₀ + δ r₀`
    push Not at hloc
    let ur : ShardVec d := fun j => w r₀ j + δ r₀ j
    let u : TPVec P d := fun r => if r = r₀ then ur else 0
    have hnw : 0 < shardNormSq (w r₀) := shardNormSq_pos_of_ne_zero hw
    have hnδ : 0 < shardNormSq (δ r₀) := shardNormSq_pos_of_ne_zero hδ
    have hnu : shardNormSq ur = shardNormSq (w r₀) + shardNormSq (δ r₀) := by
      have hexp :
          shardNormSq ur = shardNormSq (w r₀) + 2 * shardDot (w r₀) (δ r₀) + shardNormSq (δ r₀) := by
        unfold shardNormSq shardDot ur
        simp_rw [Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun _ _ => by ring
      linarith
    have hnu_pos : 0 < shardNormSq ur := by linarith
    have hdot_uδ : shardDot ur (δ r₀) = shardNormSq (δ r₀) := by
      have hexp : shardDot ur (δ r₀) = shardDot (w r₀) (δ r₀) + shardNormSq (δ r₀) := by
        unfold shardNormSq shardDot ur
        rw [← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun _ _ => by ring
      linarith
    have hdot_wu : shardDot (w r₀) ur = shardNormSq (w r₀) := by
      have hexp : shardDot (w r₀) ur = shardNormSq (w r₀) + shardDot (w r₀) (δ r₀) := by
        unfold shardNormSq shardDot ur
        rw [← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun _ _ => by ring
      linarith
    refine ⟨u, fun r hne => by simp [u, hne], ?_⟩
    intro heq
    have hsub := hdiff_eq u (fun r hne => by simp [u, hne])
    rw [heq, sub_self, hloc, sub_zero] at hsub
    have hval : shardDot (w r₀) (localHouseholder ur (δ r₀)) =
        -(2 * shardNormSq (δ r₀) / shardNormSq ur) * shardNormSq (w r₀) := by
      simp only [localHouseholder, ne_of_gt hnu_pos, ↓reduceIte]
      set coeff : ℝ := 2 * shardDot ur (δ r₀) / shardNormSq ur
      have hexp : shardDot (w r₀) (fun j => δ r₀ j - coeff * ur j) =
          shardDot (w r₀) (δ r₀) - coeff * shardDot (w r₀) ur := by
        unfold shardDot
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun _ _ => by ring
      rw [hexp, hloc]
      dsimp [coeff]
      rw [hdot_uδ, hdot_wu]
      ring
    simp only [u, ↓reduceIte] at hsub
    rw [hval] at hsub
    have hneg : 0 < (2 * shardNormSq (δ r₀) / shardNormSq ur) * shardNormSq (w r₀) :=
      mul_pos (div_pos (by linarith) hnu_pos) hnw
    linarith

/-- **THEOREM 17 (`[IMPOSSIBILITY WALL]` Disjoint TP Rank Support Cannot Be Un-Aliased Locally):**
    Proverbs 30 Boundary: if weight row `w` and input difference `x₁ - x₂` have disjoint TP rank
    support (`∀ r, w r = 0 ∨ x₁ r = x₂ r`), then NO TP-local map `L r` (orthogonal, linear,
    or arbitrary nonlinear!) can EVER separate `x₁` and `x₂` without cross-rank communication. -/
theorem tp_block_robe_disjoint_support_impossible {P d : ℕ}
    (w x₁ x₂ : TPVec P d)
    (hdisj : ∀ r : Fin P, w r = 0 ∨ x₁ r = x₂ r)
    (L : (r : Fin P) → ShardVec d → ShardVec d) :
    globalDot w (tpLiftFun L x₁) = globalDot w (tpLiftFun L x₂) := by
  unfold globalDot tpLiftFun
  refine Finset.sum_congr rfl fun r _ => ?_
  rcases hdisj r with hw | hx
  · simp [shardDot, hw]
  · rw [hx]

/-- **THEOREM 18 (`Upper == Lower` 3-Way Exact Un-Aliasing Dichotomy):**
    For any `RowParallelLinear` weight row `w` and any kernel-aliased pair `x₁, x₂`, the following
    three conditions are **strictly equivalent**:
    1. A single-rank zero-`AllReduce` TP-local Householder robe separates `x₁` and `x₂`,
    2. SOME (possibly arbitrary nonlinear) TP-local operator `⊕_r L_r` separates `x₁` and `x₂`,
    3. `w` and `x₁ - x₂` share at least one active TP rank (`∃ r₀, w r₀ ≠ 0 ∧ x₁ r₀ ≠ x₂ r₀`). -/
theorem tp_block_unaliasing_iff_shared_rank {P d : ℕ}
    (w x₁ x₂ : TPVec P d) (halias : globalDot w x₁ = globalDot w x₂) :
    ((∃ u : TPVec P d, globalDot w (tpBlockRobe u x₁) ≠ globalDot w (tpBlockRobe u x₂)) ↔
      (∃ r₀ : Fin P, w r₀ ≠ 0 ∧ x₁ r₀ ≠ x₂ r₀)) ∧
    ((∃ L : (r : Fin P) → ShardVec d → ShardVec d,
        globalDot w (tpLiftFun L x₁) ≠ globalDot w (tpLiftFun L x₂)) ↔
      (∃ r₀ : Fin P, w r₀ ≠ 0 ∧ x₁ r₀ ≠ x₂ r₀)) := by
  have h12 : (∃ u : TPVec P d, globalDot w (tpBlockRobe u x₁) ≠ globalDot w (tpBlockRobe u x₂)) →
      (∃ L : (r : Fin P) → ShardVec d → ShardVec d,
        globalDot w (tpLiftFun L x₁) ≠ globalDot w (tpLiftFun L x₂)) := by
    rintro ⟨u, hu⟩
    exact ⟨fun r => localHouseholder (u r), hu⟩
  have h23 : (∃ L : (r : Fin P) → ShardVec d → ShardVec d,
        globalDot w (tpLiftFun L x₁) ≠ globalDot w (tpLiftFun L x₂)) →
      (∃ r₀ : Fin P, w r₀ ≠ 0 ∧ x₁ r₀ ≠ x₂ r₀) := by
    rintro ⟨L, hL⟩
    by_contra hnone
    push Not at hnone
    have hdisj : ∀ r : Fin P, w r = 0 ∨ x₁ r = x₂ r := by
      intro r
      by_cases hw : w r = 0
      · exact Or.inl hw
      · exact Or.inr (hnone r hw)
    exact hL (tp_block_robe_disjoint_support_impossible w x₁ x₂ hdisj L)
  have h31 : (∃ r₀ : Fin P, w r₀ ≠ 0 ∧ x₁ r₀ ≠ x₂ r₀) →
      (∃ u : TPVec P d, globalDot w (tpBlockRobe u x₁) ≠ globalDot w (tpBlockRobe u x₂)) := by
    rintro ⟨r₀, hw, hne⟩
    have hδ : (fun j => x₁ r₀ j - x₂ r₀ j) ≠ 0 := by
      intro h0
      apply hne
      funext j
      have hj := congrFun h0 j
      simp only [Pi.zero_apply] at hj
      linarith
    obtain ⟨u, _, hsep⟩ := tp_block_robe_unaliases_shared_rank w x₁ x₂ halias r₀ hw hδ
    exact ⟨u, hsep⟩
  exact ⟨⟨fun h => h23 (h12 h), h31⟩, ⟨h23, fun h => h12 (h31 h)⟩⟩

lemma wrmsReader_eq_globalDot_tpNrm {P d : ℕ} (w γ : TPVec P d) (ε : ℝ) (x : TPVec P d) :
    wrmsReader w γ ε x = globalDot (tpGam γ w) (tpNrm ε x) := by
  unfold wrmsReader globalDot shardDot weightedRMSNorm tpGam shardGam tpNrm
  refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun j _ => ?_
  ring

lemma tpNrm_tpBlockRobe {P d : ℕ} (ε : ℝ) (u x : TPVec P d) :
    tpNrm ε (tpBlockRobe u x) = tpBlockRobe u (tpNrm ε x) := by
  have hiso : globalNormSq (tpBlockRobe u x) = globalNormSq x := by
    unfold globalNormSq globalDot tpBlockRobe
    exact Finset.sum_congr rfl fun r _ => localHouseholder_isometry (u r) (x r)
  have hrms_eq : tpRms ε (tpBlockRobe u x) = tpRms ε x := by
    unfold tpRms
    rw [hiso]
  funext r j
  unfold tpNrm
  rw [hrms_eq]
  change localHouseholder (u r) (x r) j / tpRms ε x =
    localHouseholder (u r) (fun k => x r k / tpRms ε x) j
  have hlin := (localHouseholder_linear (u r) (x r) (x r) (1 / tpRms ε x)).1
  have hj := congrFun hlin j
  have harg : (fun k => x r k / tpRms ε x) = (fun k => (1 / tpRms ε x) * x r k) := by
    funext k
    ring
  rw [harg, hj]
  ring

/-- **THEOREM 19 (`Upper == Lower` Weighted-`RMSNorm` Un-Aliasing Dichotomy for Unequal Norms):**
    For a frozen `RowParallelLinear` row `w` placed behind global weighted `RMSNorm_γ` and an
    aliased pair `(x₁, x₂)` (of possibly unequal norms!), a TP-local Householder robe separates
    `(x₁, x₂)` **if and only if** some shardwise-isometric TP-local linear map separates them
    **if and only if** the weighted row `γ ⊙ w` and normalized contrast `δ̂ = tpContrast ε x₁ x₂`
    share at least one active TP rank `r₀`. -/
theorem tp_block_wrms_unaliasing_iff_shared_rank {P d : ℕ}
    (w γ : TPVec P d) (ε : ℝ) (x₁ x₂ : TPVec P d)
    (halias : wrmsReader w γ ε x₁ = wrmsReader w γ ε x₂) :
    ((∃ u : TPVec P d, wrmsReader w γ ε (tpBlockRobe u x₁) ≠ wrmsReader w γ ε (tpBlockRobe u x₂)) ↔
      (∃ r₀ : Fin P, shardGam (γ r₀) (w r₀) ≠ 0 ∧ tpContrast ε x₁ x₂ r₀ ≠ 0)) ∧
    ((∃ U : (r : Fin P) → (ShardVec d →ₗ[ℝ] ShardVec d),
        (∀ r xr, shardNormSq (U r xr) = shardNormSq xr) ∧
        wrmsReader w γ ε (tpLiftLin U x₁) ≠ wrmsReader w γ ε (tpLiftLin U x₂)) ↔
      (∃ r₀ : Fin P, shardGam (γ r₀) (w r₀) ≠ 0 ∧ tpContrast ε x₁ x₂ r₀ ≠ 0)) := by
  have halias' : globalDot (tpGam γ w) (tpNrm ε x₁) = globalDot (tpGam γ w) (tpNrm ε x₂) := by
    rwa [← wrmsReader_eq_globalDot_tpNrm, ← wrmsReader_eq_globalDot_tpNrm]
  have hcontrast_ne : ∀ r₀ : Fin P, tpContrast ε x₁ x₂ r₀ ≠ 0 ↔ tpNrm ε x₁ r₀ ≠ tpNrm ε x₂ r₀ := by
    intro r₀
    constructor
    · intro hne heq
      apply hne
      funext j
      simp [tpContrast, heq]
    · intro hne h0
      apply hne
      funext j
      have hj := congrFun h0 j
      simp only [tpContrast, Pi.zero_apply] at hj
      linarith
  have hblock :
      (∃ u : TPVec P d, wrmsReader w γ ε (tpBlockRobe u x₁) ≠ wrmsReader w γ ε (tpBlockRobe u x₂)) ↔
        (∃ r₀ : Fin P, shardGam (γ r₀) (w r₀) ≠ 0 ∧ tpContrast ε x₁ x₂ r₀ ≠ 0) := by
    have heq1 :
        (∃ u : TPVec P d,
          wrmsReader w γ ε (tpBlockRobe u x₁) ≠ wrmsReader w γ ε (tpBlockRobe u x₂)) ↔
        (∃ u : TPVec P d,
          globalDot (tpGam γ w) (tpBlockRobe u (tpNrm ε x₁)) ≠
            globalDot (tpGam γ w) (tpBlockRobe u (tpNrm ε x₂))) := by
      simp_rw [wrmsReader_eq_globalDot_tpNrm, tpNrm_tpBlockRobe]
    rw [heq1, (tp_block_unaliasing_iff_shared_rank (tpGam γ w) (tpNrm ε x₁) (tpNrm ε x₂) halias').1]
    constructor
    · rintro ⟨r₀, hw, hne⟩
      exact ⟨r₀, hw, (hcontrast_ne r₀).mpr hne⟩
    · rintro ⟨r₀, hw, hne⟩
      exact ⟨r₀, hw, (hcontrast_ne r₀).mp hne⟩
  refine ⟨hblock, ⟨?_, ?_⟩⟩
  · rintro ⟨U, hiso, hsep⟩
    have hgn : ∀ x, globalNormSq (tpLiftLin U x) = globalNormSq x := by
      intro x
      unfold globalNormSq globalDot tpLiftLin
      exact Finset.sum_congr rfl fun r _ => hiso r (x r)
    have htpNrmU : ∀ x, tpNrm ε (tpLiftLin U x) = tpLiftLin U (tpNrm ε x) := by
      intro x
      have hr : tpRms ε (tpLiftLin U x) = tpRms ε x := by unfold tpRms; rw [hgn x]
      funext r
      have h1 : tpNrm ε (tpLiftLin U x) r = (tpRms ε x)⁻¹ • U r (x r) := by
        funext j
        simp only [tpNrm, tpLiftLin, hr, Pi.smul_apply, smul_eq_mul]
        ring
      have h2 : tpNrm ε x r = (tpRms ε x)⁻¹ • x r := by
        funext j
        simp only [tpNrm, Pi.smul_apply, smul_eq_mul]
        ring
      rw [h1]
      change (tpRms ε x)⁻¹ • U r (x r) = U r (tpNrm ε x r)
      rw [h2, map_smul]
    rw [wrmsReader_eq_globalDot_tpNrm, wrmsReader_eq_globalDot_tpNrm, htpNrmU, htpNrmU] at hsep
    have hlin : (∃ L : (r : Fin P) → ShardVec d → ShardVec d,
        globalDot (tpGam γ w) (tpLiftFun L (tpNrm ε x₁)) ≠
          globalDot (tpGam γ w) (tpLiftFun L (tpNrm ε x₂))) :=
      ⟨fun r => U r, hsep⟩
    obtain ⟨r₀, hw, hne⟩ :=
      (tp_block_unaliasing_iff_shared_rank (tpGam γ w) (tpNrm ε x₁) (tpNrm ε x₂) halias').2.mp hlin
    exact ⟨r₀, hw, (hcontrast_ne r₀).mpr hne⟩
  · intro hex
    obtain ⟨u, hsep⟩ := hblock.mpr hex
    let U : (r : Fin P) → (ShardVec d →ₗ[ℝ] ShardVec d) := fun r =>
      { toFun := localHouseholder (u r)
        map_add' := fun a b => by
          have hsub := (localHouseholder_linear (u r) a (fun j => -b j) 1).2
          have hneg := (localHouseholder_linear (u r) b b (-1)).1
          funext j
          have ha : (fun k => a k - -b k) = (fun k => a k + b k) := by funext k; ring
          have hb : (fun k => (-1 : ℝ) * b k) = (fun k => -b k) := by funext k; ring
          have h1 := congrFun hsub j
          rw [ha] at h1
          have h2 := congrFun hneg j
          rw [hb] at h2
          simp only [Pi.add_apply]
          change localHouseholder (u r) (fun k => a k + b k) j =
            localHouseholder (u r) a j + localHouseholder (u r) b j
          linarith
        map_smul' := fun c a => by
          funext j
          change localHouseholder (u r) (fun k => c * a k) j = c * localHouseholder (u r) a j
          exact congrFun ((localHouseholder_linear (u r) a a c).1) j }
    exact ⟨U, fun r xr => localHouseholder_isometry (u r) xr, hsep⟩

/-- **THEOREM 20 (`∏_r O(d)` Shard-Norm & Zero-Support Orbit Invariant):**
    Every finite composition `tpBlockApplyList us` of TP-local block Householder robes preserves
    the exact Euclidean norm of EVERY individual TP shard `r` (and hence preserves every zero
    shard!). Thus the group generated by TP-local robes lies strictly inside `∏_r O(d)`. -/
theorem tp_block_orbit_preserves_shard_norms_and_zeros {P d : ℕ}
    (us : List (TPVec P d)) (x : TPVec P d) (r : Fin P) :
    shardNormSq (tpBlockApplyList us x r) = shardNormSq (x r) ∧
    (x r = 0 → tpBlockApplyList us x r = 0) := by
  have hnorm : ∀ (vs : List (TPVec P d)) (y : TPVec P d),
      shardNormSq (tpBlockApplyList vs y r) = shardNormSq (y r) := by
    intro vs
    induction vs with
    | nil => intro _; rfl
    | cons v vs ih =>
      intro y
      rw [tpBlockApplyList, ih (tpBlockRobe v y)]
      exact localHouseholder_isometry (v r) (y r)
  have hn := hnorm us x
  refine ⟨hn, fun hx0 => ?_⟩
  rw [hx0, (shardNormSq_eq_zero_iff 0).mpr rfl] at hn
  exact (shardNormSq_eq_zero_iff _).mp hn

/-- Basis unit vector `e_{r, j}` on TP rank `r`, local coordinate `j`. -/
def tpBasis {P d : ℕ} (r : Fin P) (j : Fin d) : TPVec P d :=
  fun q k => if q = r ∧ k = j then 1 else 0

/-- Cross-shard swap reflection vector `e_{r, j} - e_{s, j}` coupling distinct TP ranks `r ≠ s`. -/
def crossShardSwapAxis {P d : ℕ} (r s : Fin P) (j : Fin d) : TPVec P d :=
  fun q k => tpBasis r j q k - tpBasis s j q k

/-- **THEOREM 21 (`[ORBIT WALL]` No Product of TP-Local Robes Can Mix Disjoint TP Shards):**
    Lifts Claude `F3-B09` `blocklocal_separation` to arbitrary `(P, d)` over `ℝ`: for ANY distinct
    TP ranks `r ≠ s` and ANY local channel `j`, the dense cross-shard reflection
    `denseHouseholder (e_{r,j} - e_{s,j})` maps `e_{r,j} ↦ e_{s,j}` (transferring all norm from
    rank `r` to rank `s`), and NO finite product `tpBlockApplyList us` of TP-local robes can EVER
    agree with it on `e_{r,j}`! -/
theorem tp_block_orbit_wall_cross_shard_swap_impossible {P d : ℕ}
    (r s : Fin P) (hrs : r ≠ s) (j : Fin d) :
    denseHouseholder (crossShardSwapAxis r s j) (tpBasis r j) = tpBasis s j ∧
    ¬ ∃ us : List (TPVec P d),
        tpBlockApplyList us (tpBasis r j) =
          denseHouseholder (crossShardSwapAxis r s j) (tpBasis r j) := by
  have hdot_basis : ∀ (q₁ q₂ : Fin P) (k₁ k₂ : Fin d),
      globalDot (tpBasis q₁ k₁) (tpBasis q₂ k₂) = if q₁ = q₂ ∧ k₁ = k₂ then 1 else 0 := by
    intro q₁ q₂ k₁ k₂
    unfold globalDot shardDot tpBasis
    rw [Finset.sum_eq_single q₁]
    · rw [Finset.sum_eq_single k₁]
      · by_cases h : q₁ = q₂ ∧ k₁ = k₂
        · rcases h with ⟨rfl, rfl⟩; simp
        · simp [h]
      · intro k _ hk
        simp [hk]
      · intro h; exact absurd (mem_univ k₁) h
    · intro q _ hq
      simp [hq]
    · intro h; exact absurd (mem_univ q₁) h
  have hgn : globalNormSq (crossShardSwapAxis r s j) = 2 := by
    unfold globalNormSq globalDot shardDot crossShardSwapAxis
    have hexp :
        ∑ q : Fin P, ∑ k : Fin d,
          (tpBasis r j q k - tpBasis s j q k) * (tpBasis r j q k - tpBasis s j q k) =
        globalDot (tpBasis r j) (tpBasis r j) - 2 * globalDot (tpBasis r j) (tpBasis s j) +
          globalDot (tpBasis s j) (tpBasis s j) := by
      unfold globalDot shardDot
      simp_rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun k _ => by ring
    rw [hexp, hdot_basis, hdot_basis, hdot_basis]
    simp [hrs]
    norm_num
  have hgd : globalDot (crossShardSwapAxis r s j) (tpBasis r j) = 1 := by
    unfold globalDot shardDot crossShardSwapAxis
    have hexp :
        ∑ q : Fin P, ∑ k : Fin d, (tpBasis r j q k - tpBasis s j q k) * tpBasis r j q k =
        globalDot (tpBasis r j) (tpBasis r j) - globalDot (tpBasis s j) (tpBasis r j) := by
      unfold globalDot shardDot
      simp_rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun k _ => by ring
    rw [hexp, hdot_basis, hdot_basis]
    simp [hrs.symm]
  have hswap : denseHouseholder (crossShardSwapAxis r s j) (tpBasis r j) = tpBasis s j := by
    funext q k
    unfold denseHouseholder
    rw [hgn, hgd]
    unfold crossShardSwapAxis
    ring
  refine ⟨hswap, ?_⟩
  rintro ⟨us, hus⟩
  rw [hswap] at hus
  have hzero_s : tpBasis r j s = 0 := by
    funext k
    simp [tpBasis, hrs.symm]
  have hkeep := (tp_block_orbit_preserves_shard_norms_and_zeros us (tpBasis r j) s).2 hzero_s
  rw [hus] at hkeep
  have h1 := congrFun hkeep j
  simp [tpBasis] at h1

/-! ============================================================================
## Part 4 — Nontrivial Concrete Realizability Witnesses (≥ 2 per main fix, TP=2 & TP=8)
============================================================================ -/

/-- **WITNESS 1A (Conjugate Robe + Weighted `RMSNorm` at `TP=2, d=2`):**
    Non-uniform `γ = ![![3, 1], ![2, 5]]`, active reflections on BOTH ranks simultaneously
    `u = ![![1, -1], ![1, 2]]`, nontrivial input `x = ![![4, 2], ![1, -3]]`:
    verifies strict TP locality, nontrivial movement (`tpBlockRobe u x ≠ x`), exact involution,
    exact global isometry (`globalNormSq = 30`), and exact weighted-`RMSNorm` conjugate
    equivariance (`0` commutator error). -/
theorem witness_tp2_conjugate_robe_rmsnorm :
    let γ : TPVec 2 2 := ![![3, 1], ![2, 5]]
    let u : TPVec 2 2 := ![![1, -1], ![1, 2]]
    let x : TPVec 2 2 := ![![4, 2], ![1, -3]]
    IsTPLocal (tpBlockRobe u) ∧
    IsTPLocal (tpBlockConj γ u) ∧
    tpBlockRobe u x ≠ x ∧
    tpBlockRobe u (tpBlockRobe u x) = x ∧
    globalNormSq (tpBlockRobe u x) = 30 ∧
    weightedRMSNorm γ 1 (tpBlockRobe u x) = tpBlockConj γ u (weightedRMSNorm γ 1 x) := by
  intro γ u x
  have hγ : ∀ r j, γ r j ≠ 0 := by
    intro r j
    fin_cases r <;> fin_cases j <;> norm_num [γ]
  obtain ⟨hinv, hiso, hrms⟩ := tp_block_householder_involutive_isometry_rmsnorm γ u x 1 hγ
  have hgx : globalNormSq x = 30 := by
    simp [globalNormSq, globalDot, shardDot, Fin.sum_univ_two, x]
    norm_num
  have hne : tpBlockRobe u x ≠ x := by
    intro heq
    have hu0 : shardNormSq (u 0) = 2 := by
      simp [shardNormSq, shardDot, Fin.sum_univ_two, u]
      norm_num
    have h00 := congrFun (congrFun heq 0) 0
    simp only [tpBlockRobe, localHouseholder, hu0, show (2 : ℝ) ≠ 0 by norm_num, ↓reduceIte,
      shardDot, Fin.sum_univ_two, u, x] at h00
    norm_num at h00
  exact ⟨tp_block_robe_is_tp_local u, tp_block_conj_is_tp_local γ u, hne, hinv,
    by rw [hiso, hgx], hrms⟩

/-- Concrete `TP = 8, d = 2` non-uniform gain profile (`γ_{r, j} = (r + 1) + 2j > 0`). -/
def tp8Gamma : TPVec 8 2 := fun r j => (r.val : ℝ) + 1 + 2 * (j.val : ℝ)

/-- Concrete `TP = 8, d = 2` robe active on rank `0` (`u_0 = (1, -1)`). -/
def tp8RobeA : TPVec 8 2 := fun r => if r.val = 0 then ![1, -1] else 0

/-- Concrete `TP = 8, d = 2` robe active on rank `7` (`u_7 = (1, 1)`). -/
def tp8RobeB : TPVec 8 2 := fun r => if r.val = 7 then ![1, 1] else 0

/-- Concrete `TP = 8, d = 2` activation vector (`x_0 = (3, 1)`, `x_7 = (2, -4)`, other ranks `0`). -/
def tp8Input : TPVec 8 2 :=
  fun r => if r.val = 0 then ![3, 1] else if r.val = 7 then ![2, -4] else 0

/-- **WITNESS 1B (Concrete `TP = 8, d = 2` Conjugate Robe, `RMSNorm` Equivariance & `k!` Commutation):**
    At `TP = 8` with non-uniform gains across all 8 ranks and two independent shard-local robes
    (`tp8RobeA` on rank `0`, `tp8RobeB` on rank `7`): verifies exact involution, exact global
    isometry (`globalNormSq = 30`), exact weighted-`RMSNorm` conjugate equivariance, nontrivial
    action, AND exact `k!` commutation `H_A ∘ H_B = H_B ∘ H_A` (0 `AllReduce`). -/
theorem witness_tp8_conjugate_robe_rmsnorm :
    (∀ r j, tp8Gamma r j ≠ 0) ∧
    tpBlockRobe tp8RobeA tp8Input ≠ tp8Input ∧
    tpBlockRobe tp8RobeA (tpBlockRobe tp8RobeA tp8Input) = tp8Input ∧
    globalNormSq (tpBlockRobe tp8RobeA tp8Input) = 30 ∧
    weightedRMSNorm tp8Gamma 1 (tpBlockRobe tp8RobeA tp8Input) =
      tpBlockConj tp8Gamma tp8RobeA (weightedRMSNorm tp8Gamma 1 tp8Input) ∧
    tpBlockRobe tp8RobeA (tpBlockRobe tp8RobeB tp8Input) =
      tpBlockRobe tp8RobeB (tpBlockRobe tp8RobeA tp8Input) := by
  have hγ : ∀ r j, tp8Gamma r j ≠ 0 := by
    intro r j
    unfold tp8Gamma
    have h1 : (0 : ℝ) ≤ (r.val : ℝ) := Nat.cast_nonneg _
    have h2 : (0 : ℝ) ≤ (j.val : ℝ) := Nat.cast_nonneg _
    linarith
  obtain ⟨hinv, hiso, hrms⟩ :=
    tp_block_householder_involutive_isometry_rmsnorm tp8Gamma tp8RobeA tp8Input 1 hγ
  have hgx : globalNormSq tp8Input = 30 := by
    unfold globalNormSq globalDot shardDot tp8Input
    simp [Fin.sum_univ_eight, Fin.sum_univ_two]
    norm_num
  have hne : tpBlockRobe tp8RobeA tp8Input ≠ tp8Input := by
    intro heq
    have hu0 : shardNormSq (tp8RobeA 0) = 2 := by
      simp [shardNormSq, shardDot, Fin.sum_univ_two, tp8RobeA]
      norm_num
    have h00 := congrFun (congrFun heq 0) 0
    simp only [tpBlockRobe, localHouseholder] at h00
    rw [hu0] at h00
    simp only [show (2 : ℝ) ≠ 0 by norm_num, ↓reduceIte, shardDot, Fin.sum_univ_two,
      tp8RobeA, tp8Input] at h00
    norm_num at h00
  have hcomm : tpBlockRobe tp8RobeA (tpBlockRobe tp8RobeB tp8Input) =
      tpBlockRobe tp8RobeB (tpBlockRobe tp8RobeA tp8Input) := by
    apply tp_block_robe_commutes_disjoint_ranks
    intro r
    fin_cases r <;> simp [tp8RobeA, tp8RobeB]
  exact ⟨hγ, hne, hinv, by rw [hiso, hgx], hrms, hcomm⟩

/-- **WITNESS 2A (Single-Rank Un-Aliasing — Case 2 Orthogonal Shard at `TP=2, d=2`):**
    `w = ![![1, 0], ![1, 0]]`, kernel-aliased pair `x₁ = ![![0, 1], ![0, 0]]`,
    `x₂ = ![![0, 0], ![0, 0]]` with `shardDot (w 0) (δ 0) = 0`:
    single-rank robe `u = ![![1, 1], ![0, 0]]` (`u 1 = 0`, 0 `AllReduce`) preserves exact
    involution & weighted-`RMSNorm` equivariance and separates `0 = 0` into `-1 ≠ 0`. -/
theorem witness_unalias_case2_orthogonal_shard :
    let γ : TPVec 2 2 := ![![3, 1], ![2, 5]]
    let w : TPVec 2 2 := ![![1, 0], ![1, 0]]
    let x₁ : TPVec 2 2 := ![![0, 1], ![0, 0]]
    let x₂ : TPVec 2 2 := ![![0, 0], ![0, 0]]
    let u : TPVec 2 2 := ![![1, 1], ![0, 0]]
    globalDot w x₁ = globalDot w x₂ ∧
    shardDot (w 0) (fun j => x₁ 0 j - x₂ 0 j) = 0 ∧
    (∀ r, r ≠ 0 → u r = 0) ∧
    tpBlockRobe u (tpBlockRobe u x₁) = x₁ ∧
    weightedRMSNorm γ 1 (tpBlockRobe u x₁) = tpBlockConj γ u (weightedRMSNorm γ 1 x₁) ∧
    globalDot w (tpBlockRobe u x₁) = -1 ∧
    globalDot w (tpBlockRobe u x₂) = 0 := by
  intro γ w x₁ x₂ u
  have hγ : ∀ r j, γ r j ≠ 0 := by
    intro r j
    fin_cases r <;> fin_cases j <;> norm_num [γ]
  have halias : globalDot w x₁ = globalDot w x₂ := by
    simp [globalDot, shardDot, Fin.sum_univ_two, w, x₁, x₂]
  have horth : shardDot (w 0) (fun j => x₁ 0 j - x₂ 0 j) = 0 := by
    simp [shardDot, Fin.sum_univ_two, w, x₁, x₂]
  have hsupp : ∀ r : Fin 2, r ≠ 0 → u r = 0 := by
    intro r hr
    fin_cases r
    · exact absurd rfl hr
    · funext j; fin_cases j <;> simp [u]
  obtain ⟨hinv, _, hrms⟩ := tp_block_householder_involutive_isometry_rmsnorm γ u x₁ 1 hγ
  have hu0 : shardNormSq (u 0) = 2 := by
    simp [shardNormSq, shardDot, Fin.sum_univ_two, u]
    norm_num
  have hu1 : shardNormSq (u 1) = 0 := by
    simp [shardNormSq, shardDot, Fin.sum_univ_two, u]
  have h1 : globalDot w (tpBlockRobe u x₁) = -1 := by
    simp only [globalDot, shardDot, Fin.sum_univ_two, tpBlockRobe, localHouseholder,
      hu1, ↓reduceIte, hu0, show (2 : ℝ) ≠ 0 by norm_num]
    simp [w, x₁, u]
  have h2 : globalDot w (tpBlockRobe u x₂) = 0 := by
    simp only [globalDot, shardDot, Fin.sum_univ_two, tpBlockRobe, localHouseholder,
      hu1, ↓reduceIte, hu0, show (2 : ℝ) ≠ 0 by norm_num]
    simp [w, x₂, u]
  exact ⟨halias, horth, hsupp, hinv, hrms, h1, h2⟩

/-- Concrete `TP = 8, d = 2` `RowParallelLinear` weight row active on ranks `0` and `1`. -/
def tp8WeightCase1 : TPVec 8 2 :=
  fun r => if r.val = 0 then ![1, 0] else if r.val = 1 then ![1, 0] else 0

/-- Concrete `TP = 8, d = 2` aliased input `x₁` (`+2` on rank `0`, `-2` on rank `1` -> global dot `0`). -/
def tp8X1Case1 : TPVec 8 2 :=
  fun r => if r.val = 0 then ![2, 0] else if r.val = 1 then ![-2, 0] else 0

/-- Concrete `TP = 8, d = 2` aliased input `x₂ = 0`. -/
def tp8X2Case1 : TPVec 8 2 := 0

/-- Concrete `TP = 8, d = 2` single-rank robe (`u 0 = w 0`, `u r = 0` for `r ≠ 0`). -/
def tp8RobeCase1 : TPVec 8 2 :=
  fun r => if r.val = 0 then ![1, 0] else 0

/-- **WITNESS 2B (Single-Rank Un-Aliasing — Case 1 Non-Orthogonal Shard at `TP = 8, d = 2`):**
    Rank `0` contributes `+2` and rank `1` contributes `-2` to `globalDot w x₁ = 0 = globalDot w x₂`
    (cross-shard cancellation aliasing!). Reflecting ONLY rank `0` along `u 0 = w 0` (`u r = 0` for
    all `r ≠ 0`, 0 `AllReduce`) flips rank `0`'s partial sum `+2 ↦ -2`, separating `0 = 0` into
    `-4 ≠ 0` while leaving ranks `1..7` completely untouched. -/
theorem witness_unalias_case1_nonorth_shard_tp8 :
    globalDot tp8WeightCase1 tp8X1Case1 = globalDot tp8WeightCase1 tp8X2Case1 ∧
    shardDot (tp8WeightCase1 0) (fun j => tp8X1Case1 0 j - tp8X2Case1 0 j) = 2 ∧
    (∀ r : Fin 8, r ≠ 0 → tp8RobeCase1 r = 0) ∧
    tpBlockRobe tp8RobeCase1 (tpBlockRobe tp8RobeCase1 tp8X1Case1) = tp8X1Case1 ∧
    globalDot tp8WeightCase1 (tpBlockRobe tp8RobeCase1 tp8X1Case1) = -4 ∧
    globalDot tp8WeightCase1 (tpBlockRobe tp8RobeCase1 tp8X2Case1) = 0 := by
  have halias : globalDot tp8WeightCase1 tp8X1Case1 = globalDot tp8WeightCase1 tp8X2Case1 := by
    unfold globalDot shardDot tp8WeightCase1 tp8X1Case1 tp8X2Case1
    simp [Fin.sum_univ_eight, Fin.sum_univ_two]
  have hloc : shardDot (tp8WeightCase1 0) (fun j => tp8X1Case1 0 j - tp8X2Case1 0 j) = 2 := by
    simp [shardDot, Fin.sum_univ_two, tp8WeightCase1, tp8X1Case1, tp8X2Case1]
  have hsupp : ∀ r : Fin 8, r ≠ 0 → tp8RobeCase1 r = 0 := by
    intro r hr
    fin_cases r
    · exact absurd rfl hr
    all_goals simp [tp8RobeCase1]
  have hinv : tpBlockRobe tp8RobeCase1 (tpBlockRobe tp8RobeCase1 tp8X1Case1) = tp8X1Case1 := by
    funext r
    exact localHouseholder_involutive (tp8RobeCase1 r) (tp8X1Case1 r)
  have hu0 : shardNormSq (tp8RobeCase1 0) = 1 := by
    simp [shardNormSq, shardDot, Fin.sum_univ_two, tp8RobeCase1]
  have hu_rest : ∀ r : Fin 8, r ≠ 0 → shardNormSq (tp8RobeCase1 r) = 0 := by
    intro r hr
    rw [hsupp r hr]
    exact (shardNormSq_eq_zero_iff 0).mpr rfl
  have h1 : globalDot tp8WeightCase1 (tpBlockRobe tp8RobeCase1 tp8X1Case1) = -4 := by
    unfold globalDot
    rw [Fin.sum_univ_eight]
    have hr1 : tpBlockRobe tp8RobeCase1 tp8X1Case1 1 = tp8X1Case1 1 := by
      simp [tpBlockRobe, localHouseholder, hu_rest 1 (by decide)]
    have hr0 : shardDot (tp8WeightCase1 0) (tpBlockRobe tp8RobeCase1 tp8X1Case1 0) = -2 := by
      simp only [tpBlockRobe, localHouseholder]
      rw [hu0]
      simp only [one_ne_zero, ↓reduceIte, shardDot, Fin.sum_univ_two, tp8WeightCase1,
        tp8RobeCase1, tp8X1Case1]
      norm_num
    have hrest : ∀ r : Fin 8, r.val ≥ 2 →
        shardDot (tp8WeightCase1 r) (tpBlockRobe tp8RobeCase1 tp8X1Case1 r) = 0 := by
      intro r hr
      have hw0 : tp8WeightCase1 r = 0 := by
        fin_cases r <;> simp_all [tp8WeightCase1]
      simp [shardDot, hw0]
    rw [hr0, hr1, hrest 2 (by decide), hrest 3 (by decide), hrest 4 (by decide),
      hrest 5 (by decide), hrest 6 (by decide), hrest 7 (by decide)]
    simp [shardDot, Fin.sum_univ_two, tp8WeightCase1, tp8X1Case1]
    norm_num
  have h2 : globalDot tp8WeightCase1 (tpBlockRobe tp8RobeCase1 tp8X2Case1) = 0 := by
    have h0 : tpBlockRobe tp8RobeCase1 tp8X2Case1 = 0 := by
      funext r
      have hlin := (localHouseholder_linear (tp8RobeCase1 r) (0 : ShardVec 2) 0 0).1
      have h0arg : (fun j : Fin 2 => (0 : ℝ) * (0 : ShardVec 2) j) = 0 := by funext j; simp
      rw [h0arg] at hlin
      change localHouseholder (tp8RobeCase1 r) 0 = 0
      rw [hlin]
      funext j
      simp
    rw [h0]
    simp [globalDot, shardDot]
  exact ⟨halias, hloc, hsupp, hinv, h1, h2⟩

/-- **WITNESS 3A (`TP = 8, d = 2` Disjoint-Support Wall Witness):**
    Weight row `w` supported strictly on ranks `0..3` and input difference `x₁ - x₂` supported
    strictly on ranks `4..7`: NO TP-local operator `L` can separate `x₁` and `x₂`. -/
theorem witness_disjoint_support_wall_tp8 :
    let w : TPVec 8 2 := fun r => if r.val < 4 then ![1, 2] else 0
    let x₁ : TPVec 8 2 := fun r => if 4 ≤ r.val then ![3, -1] else 0
    let x₂ : TPVec 8 2 := 0
    x₁ ≠ x₂ ∧
    (∀ L : (r : Fin 8) → ShardVec 2 → ShardVec 2,
      globalDot w (tpLiftFun L x₁) = globalDot w (tpLiftFun L x₂)) := by
  intro w x₁ x₂
  refine ⟨?_, ?_⟩
  · intro heq
    have h40 := congrFun (congrFun heq 4) 0
    simp [x₁, x₂] at h40
  · intro L
    apply tp_block_robe_disjoint_support_impossible w x₁ x₂
    intro r
    by_cases hr : r.val < 4
    · right
      have hnot : ¬ (4 ≤ r.val) := by omega
      simp [x₁, x₂, hnot]
    · left
      simp [w, hr]

/-- **WITNESS 3B (`TP = 8, d = 1` Cross-Shard Orbit Wall Witness):**
    No finite sequence of TP-local robes at `TP = 8` can realize the cross-shard reflection
    swapping rank `0` and rank `7`. -/
theorem witness_orbit_wall_tp8_cross_shard_swap :
    denseHouseholder (crossShardSwapAxis (P := 8) (d := 1) 0 7 0) (tpBasis 0 0) = tpBasis 7 0 ∧
    ¬ ∃ us : List (TPVec 8 1),
        tpBlockApplyList us (tpBasis 0 0) =
          denseHouseholder (crossShardSwapAxis (P := 8) (d := 1) 0 7 0) (tpBasis 0 0) :=
  tp_block_orbit_wall_cross_shard_swap_impossible (P := 8) (d := 1) 0 7 (by decide) 0

end

end JubileeV9.M16

/-! ============================================================================
## Axiom Verification Audit (Standard Lean Axioms Only)
============================================================================ -/

#print axioms JubileeV9.M16.dense_householder_not_tp_local
#print axioms JubileeV9.M16.dense_householder_single_rank_eq_tpBlockRobe
#print axioms JubileeV9.M16.dense_householder_tp_local_iff
#print axioms JubileeV9.M16.naive_skip_allreduce_breaks_isometry_and_involution
#print axioms JubileeV9.M16.naive_unconjugated_robe_breaks_wrms
#print axioms JubileeV9.M16.tp_block_robe_is_tp_local
#print axioms JubileeV9.M16.tp_block_conj_is_tp_local
#print axioms JubileeV9.M16.tp_block_householder_involutive_isometry_rmsnorm
#print axioms JubileeV9.M16.tp_block_conj_involutive
#print axioms JubileeV9.M16.tp_block_robe_dot_preserving
#print axioms JubileeV9.M16.tp_block_robe_commutes_disjoint_ranks
#print axioms JubileeV9.M16.tp_block_list_involutive_isometry_rmsnorm
#print axioms JubileeV9.M16.tp_local_wrms_intertwiner_iff
#print axioms JubileeV9.M16.tp_awq_scale_conjugation_exact
#print axioms JubileeV9.M16.tp_routed_robe_exact_excision_and_safety_dominance
#print axioms JubileeV9.M16.tp_block_robe_unaliases_shared_rank
#print axioms JubileeV9.M16.tp_block_robe_disjoint_support_impossible
#print axioms JubileeV9.M16.tp_block_unaliasing_iff_shared_rank
#print axioms JubileeV9.M16.tp_block_wrms_unaliasing_iff_shared_rank
#print axioms JubileeV9.M16.tp_block_orbit_preserves_shard_norms_and_zeros
#print axioms JubileeV9.M16.tp_block_orbit_wall_cross_shard_swap_impossible
#print axioms JubileeV9.M16.witness_tp2_conjugate_robe_rmsnorm
#print axioms JubileeV9.M16.witness_tp8_conjugate_robe_rmsnorm
#print axioms JubileeV9.M16.witness_unalias_case2_orthogonal_shard
#print axioms JubileeV9.M16.witness_unalias_case1_nonorth_shard_tp8
#print axioms JubileeV9.M16.witness_disjoint_support_wall_tp8
#print axioms JubileeV9.M16.witness_orbit_wall_tp8_cross_shard_swap
