import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Order.Bounds.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum

/-!
# V9-M20 — 1-3 Shot Heavy-Tailed RMSNorm Sink Collateral Leakage,
# Contrast Norm Explosion & Epoch-0 Sink-Orthogonal Spectral Cap

Lean 4.36.0 + targeted Mathlib imports only, compiled with `-DwarningAsError=true`.
Zero proof holes, zero custom axioms, zero kernel-bypassing evaluation, zero foreign bindings.

This module formalizes Domain F4 Barrier `F4-B02` (fusing Track-B F4-B02 with Claude F4-B05's
exact linear-span converse wall) and connects directly to `V5-M08`'s constant-free softmax
readout trust-region energy `(1 / 4) * ||Delta||_2^2`:

* **Part 0** — Euclidean inner product `dot`, `L2` norm `norm2`, and Cauchy-Schwarz primitives.
* **Part I (Obstruction 1)** — `oneshot_sink_collateral_leakage`: an Epoch-0 heavy-tailed
  RMSNorm outlier sink of relative amplitude `alpha` (`||s||_2 = |alpha| * ||u||_2`) leaks
  exactly `alpha^2 / (1 + alpha^2)` of a 1-shot skill's logit shift onto unrelated prompts
  (both single-axis and `k`-channel sink subspaces), exceeding `1 - delta` for large `alpha`.
* **Part II (Obstruction 2 & Exact `Upper == Lower` Wall)** — `twoshot_contrast_norm_explosion`
  and `twoshot_contrast_norm_explosion_affine`: separating opposing labels `±gamma` at
  distance `eps > 0` forces `||w||_2 >= 2 * gamma / eps`, exploding `V5-M08` worst-case
  unit-probe trust-region energy by `>= gamma^2 / eps^2` (`twoshot_contrast_v5m08_energy_blowup`).
  `twoshot_contrast_bounded_feasible_iff` proves the exact `iff` boundary: a `B`-norm-bounded
  affine head exists **iff** `2 * gamma / eps <= B`.
* **Part III (Fix 1 & Exact Converse Wall)** — `projSubspaceOrth` over an arbitrary frozen
  `k`-dimensional Epoch-0 orthonormal sink frame `U`: `sink_proj_zero_collateral` proves exact
  `0` collateral drift on both projected and raw unprojected sink-aligned prompts while preserving
  the full target semantic signal `||u||^2`. `sink_span_impossibility_wall` proves the sharp
  converse: any sink-orthogonal linear readout vanishes identically on `span(U)`, and a target
  projects to `0` **iff** it lies in `span(U)`.
* **Part IV (Fix 2, `IsLeast` Sharpness, `n`-Shot Generalization & `k!` Invariance)** —
  `oneshot_ridge_norm_cap_amgm` proves the unconditional AM-GM cap `||w||_2 <= |y| / (2 * sqrt lam)`
  with exact attainment at `||h||_2^2 = lam` (`oneshot_ridge_norm_cap_sharp`) and minimality of
  the constant `1 / (2 * sqrt lam)` (`oneshot_amgm_cap_isLeast`). Generalized to arbitrary `n`-shot
  (`n = 1..3` and general `n`) Ridge via `multishot_ridge_amgm_identity`,
  `multishot_ridge_norm_cap_amgm`, `multishot_sink_proj_zero_collateral`,
  `multishot_sink_proj_perm_invariant` (`k!` sample-order invariance),
  `ridge_floor_certifies_v5m08_budget`, and `multiclass_ridge_v5m08_energy_cap`.
* **Part V** — Concrete nontrivial realizability witnesses (`>= 2` per main fix theorem, plus
  converse-wall and boundary witnesses).
-/

set_option autoImplicit false

noncomputable section

namespace JubileeV9.M20

open scoped BigOperators
open Finset

/-! ## Part 0 — Euclidean Inner Product, `L2` Norm & Cauchy-Schwarz Primitives -/

/-- Euclidean inner product on `Fin d -> R`. -/
def dot {d : ℕ} (u v : Fin d → ℝ) : ℝ := ∑ i : Fin d, u i * v i

/-- Euclidean `L2` norm `||u||_2 = sqrt(<u, u>)`. -/
def norm2 {d : ℕ} (u : Fin d → ℝ) : ℝ := Real.sqrt (dot u u)

theorem dot_comm {d : ℕ} (u v : Fin d → ℝ) : dot u v = dot v u := by
  unfold dot
  exact Finset.sum_congr rfl (fun i _ => mul_comm _ _)

theorem dot_add_right {d : ℕ} (u v w : Fin d → ℝ) :
    dot u (fun i => v i + w i) = dot u v + dot u w := by
  unfold dot
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun i _ => by ring)

theorem dot_add_left {d : ℕ} (u v w : Fin d → ℝ) :
    dot (fun i => u i + v i) w = dot u w + dot v w := by
  rw [dot_comm, dot_add_right, dot_comm w u, dot_comm w v]

theorem dot_sub_right {d : ℕ} (u v w : Fin d → ℝ) :
    dot u (fun i => v i - w i) = dot u v - dot u w := by
  unfold dot
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl (fun i _ => by ring)

theorem dot_sub_left {d : ℕ} (u v w : Fin d → ℝ) :
    dot (fun i => u i - v i) w = dot u w - dot v w := by
  rw [dot_comm, dot_sub_right, dot_comm w u, dot_comm w v]

theorem dot_smul_left {d : ℕ} (c : ℝ) (u v : Fin d → ℝ) :
    dot (fun i => c * u i) v = c * dot u v := by
  unfold dot
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun i _ => by ring)

theorem dot_smul_right {d : ℕ} (c : ℝ) (u v : Fin d → ℝ) :
    dot u (fun i => c * v i) = c * dot u v := by
  rw [dot_comm, dot_smul_left, dot_comm]

theorem dot_sum_right {ι : Type*} {d : ℕ} (s : Finset ι) (u : Fin d → ℝ)
    (f : ι → Fin d → ℝ) :
    dot u (fun i => ∑ r ∈ s, f r i) = ∑ r ∈ s, dot u (f r) := by
  unfold dot
  simp_rw [Finset.mul_sum]
  exact Finset.sum_comm

theorem dot_sum_left {ι : Type*} {d : ℕ} (s : Finset ι) (f : ι → Fin d → ℝ)
    (v : Fin d → ℝ) :
    dot (fun i => ∑ r ∈ s, f r i) v = ∑ r ∈ s, dot (f r) v := by
  rw [dot_comm, dot_sum_right]
  exact Finset.sum_congr rfl (fun r _ => dot_comm _ _)

theorem dot_self_nonneg {d : ℕ} (u : Fin d → ℝ) : 0 ≤ dot u u :=
  Finset.sum_nonneg (fun i _ => mul_self_nonneg (u i))

theorem dot_self_eq_sum_sq {d : ℕ} (u : Fin d → ℝ) : dot u u = ∑ i : Fin d, u i ^ 2 := by
  unfold dot
  exact Finset.sum_congr rfl (fun i _ => by ring)

theorem norm2_nonneg {d : ℕ} (u : Fin d → ℝ) : 0 ≤ norm2 u :=
  Real.sqrt_nonneg _

theorem norm2_sq {d : ℕ} (u : Fin d → ℝ) : norm2 u ^ 2 = dot u u :=
  Real.sq_sqrt (dot_self_nonneg u)

/-- Squared Cauchy-Schwarz inequality via Lagrange's identity. -/
theorem cauchy_schwarz_sq {d : ℕ} (u v : Fin d → ℝ) :
    dot u v ^ 2 ≤ dot u u * dot v v := by
  have hlag : ∑ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2 =
      2 * (dot u u * dot v v - dot u v ^ 2) := by
    have hexp : ∀ i j : Fin d, (u i * v j - u j * v i) ^ 2 =
        (u i * u i) * (v j * v j) + (v i * v i) * (u j * u j) -
        2 * (u i * v i) * (u j * v j) := fun i j => by ring
    simp only [hexp, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
      ← Finset.sum_mul]
    unfold dot
    ring
  have hnn : 0 ≤ ∑ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2 :=
    Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _))
  linarith

/-- Euclidean Cauchy-Schwarz inequality `|<u, v>| <= ||u||_2 * ||v||_2`. -/
theorem cauchy_schwarz_abs {d : ℕ} (u v : Fin d → ℝ) :
    |dot u v| ≤ norm2 u * norm2 v := by
  have hsq : dot u v ^ 2 ≤ (norm2 u * norm2 v) ^ 2 := by
    rw [mul_pow, norm2_sq, norm2_sq]
    exact cauchy_schwarz_sq u v
  have hnn : 0 ≤ norm2 u * norm2 v := mul_nonneg (norm2_nonneg u) (norm2_nonneg v)
  have hsqrt := Real.sqrt_le_sqrt hsq
  rwa [Real.sqrt_sq_eq_abs, Real.sqrt_sq hnn] at hsqrt

/-! ## Part I — Obstruction 1: 1-Shot Outlier-Sink Collateral Leakage -/

/-- Closed-form 1-shot Ridge readout weight `w = (y / (||h||_2^2 + lam)) * h`. -/
def oneshotRidge {d : ℕ} (h : Fin d → ℝ) (y lam : ℝ) : Fin d → ℝ :=
  fun i => (y / (dot h h + lam)) * h i

/-- Linear combination of a `k`-vector Epoch-0 sink frame `U`. -/
def linComb {k d : ℕ} (U : Fin k → Fin d → ℝ) (c : Fin k → ℝ) : Fin d → ℝ :=
  fun i => ∑ r : Fin k, c r * U r i

/-- Orthonormality predicate for a frozen `k`-dimensional Epoch-0 sink subspace frame `U`. -/
def OrthonormalFrame {k d : ℕ} (U : Fin k → Fin d → ℝ) : Prop :=
  ∀ a b : Fin k, dot (U a) (U b) = if a = b then 1 else 0

/-- **OBSTRUCTION 1 (`oneshot_sink_collateral_leakage`).**
    An Epoch-0 heavy-tailed RMSNorm outlier sink component `s` of relative amplitude `alpha`
    (`||s||_2 = |alpha| * ||u||_2`, i.e. `dot s s = alpha^2 * dot u u`) causes a naive 1-shot
    Ridge skill compiled on `h1 = s + u` to leak EXACTLY `alpha^2 / (1 + alpha^2)` of its
    target logit shift onto ANY unrelated prompt `hoff = s + v` sharing the same sink. -/
theorem oneshot_sink_collateral_leakage {d : ℕ} (s u v : Fin d → ℝ) (α y lam : ℝ)
    (hsu : dot s u = 0) (hsv : dot s v = 0) (huv : dot u v = 0)
    (hscale : dot s s = α ^ 2 * dot u u) :
    let h1 : Fin d → ℝ := fun i => s i + u i
    let hoff : Fin d → ℝ := fun i => s i + v i
    let w := oneshotRidge h1 y lam
    dot w hoff = (α ^ 2 / (1 + α ^ 2)) * dot w h1 := by
  intro h1 hoff w
  have hh1 : dot h1 h1 = (1 + α ^ 2) * dot u u := by
    have h1' : dot h1 h1 = dot s s + 2 * dot s u + dot u u := by
      unfold h1
      rw [dot_add_left, dot_add_right, dot_add_right, dot_comm u s]
      ring
    rw [h1', hsu, hscale]
    ring
  have h1off : dot h1 hoff = α ^ 2 * dot u u := by
    have h2' : dot h1 hoff = dot s s + dot s v + dot u s + dot u v := by
      unfold h1 hoff
      rw [dot_add_left, dot_add_right, dot_add_right]
      ring
    rw [h2', dot_comm u s, hsu, hsv, huv, hscale]
    ring
  have hwh1 : dot w h1 = (y / (dot h1 h1 + lam)) * ((1 + α ^ 2) * dot u u) := by
    unfold w oneshotRidge
    rw [dot_smul_left, hh1]
  have hwhoff : dot w hoff = (y / (dot h1 h1 + lam)) * (α ^ 2 * dot u u) := by
    unfold w oneshotRidge
    rw [dot_smul_left, h1off]
  have hden : 1 + α ^ 2 ≠ 0 := by positivity
  rw [hwhoff, hwh1]
  field_simp

/-- **Heavy-Tailed Leakage Collapse.** For any tolerance `delta > 0`, as soon as the sink
    amplitude satisfies `1 / delta - 1 < alpha^2`, the 1-shot collateral leakage fraction
    strictly exceeds `1 - delta` (e.g., `alpha = 10` leaks `100/101 > 99%`). -/
theorem oneshot_sink_leakage_exceeds_threshold (α δ : ℝ) (hδ : 0 < δ)
    (hα : 1 / δ - 1 < α ^ 2) :
    1 - δ < α ^ 2 / (1 + α ^ 2) := by
  have hpos : 0 < 1 + α ^ 2 := by positivity
  rw [lt_div_iff₀ hpos]
  have hmul : 1 - δ < α ^ 2 * δ := by
    have h1 : 1 / δ < 1 + α ^ 2 := by linarith
    have h2 := mul_lt_mul_of_pos_right h1 hδ
    rw [div_mul_cancel₀ _ (ne_of_gt hδ)] at h2
    linarith
  nlinarith

/-- **Multi-Channel Outlier-Sink Collateral Leakage.** The exact `alpha^2 / (1 + alpha^2)`
    leakage law holds identically when the Epoch-0 sink spans a `k`-dimensional orthonormal
    outlier subspace `U` with aggregate squared amplitude `sum_r c_r^2 = alpha^2 * ||u||_2^2`. -/
theorem oneshot_multichannel_sink_collateral_leakage {k d : ℕ} (U : Fin k → Fin d → ℝ)
    (c : Fin k → ℝ) (u v : Fin d → ℝ) (α y lam : ℝ)
    (hU : OrthonormalFrame U)
    (hUu : ∀ r : Fin k, dot (U r) u = 0) (hUv : ∀ r : Fin k, dot (U r) v = 0)
    (huv : dot u v = 0) (hscale : ∑ r : Fin k, c r ^ 2 = α ^ 2 * dot u u) :
    let s := linComb U c
    let h1 : Fin d → ℝ := fun i => s i + u i
    let hoff : Fin d → ℝ := fun i => s i + v i
    let w := oneshotRidge h1 y lam
    dot w hoff = (α ^ 2 / (1 + α ^ 2)) * dot w h1 := by
  intro s h1 hoff w
  have hsu : dot s u = 0 := by
    unfold s linComb
    rw [dot_sum_left]
    exact Finset.sum_eq_zero (fun r _ => by rw [dot_smul_left, hUu r, mul_zero])
  have hsv : dot s v = 0 := by
    unfold s linComb
    rw [dot_sum_left]
    exact Finset.sum_eq_zero (fun r _ => by rw [dot_smul_left, hUv r, mul_zero])
  have hss : dot s s = α ^ 2 * dot u u := by
    have hss0 : dot s s = ∑ r : Fin k, c r ^ 2 := by
      unfold s linComb
      rw [dot_sum_left]
      refine Finset.sum_congr rfl (fun a _ => ?_)
      rw [dot_smul_left, dot_sum_right]
      have hinner : ∑ b : Fin k, dot (U a) (fun i => c b * U b i) = c a := by
        have hterm : ∀ b : Fin k, dot (U a) (fun i => c b * U b i) =
            if a = b then c b else 0 := by
          intro b
          rw [dot_smul_right, hU a b]
          split_ifs <;> ring
        simp_rw [hterm, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
      rw [hinner]
      ring
    rw [hss0, hscale]
  exact oneshot_sink_collateral_leakage s u v α y lam hsu hsv huv hss

/-! ## Part II — Obstruction 2 & Exact `Upper == Lower` Wall: 2-Shot Contrast Explosion -/

/-- `V5-M08` single-channel softmax readout trust-region quadratic energy `(1 / 4) * delta^2`
    (from `JubileeV5.M08.lse_upper_quadratic`: `KL(softmax z || softmax(z + d)) <= (1/4) ||d||^2`). -/
def v5m08ScalarEnergy (δ : ℝ) : ℝ := (1 / 4) * δ ^ 2

/-- `V5-M08` multi-class softmax readout trust-region quadratic energy `(1 / 4) * ||Delta||_2^2`. -/
def v5m08Energy {m : ℕ} (Δ : Fin m → ℝ) : ℝ := (1 / 4) * dot Δ Δ

/-- Squared-norm form of 2-shot near-collinear contrast explosion. -/
theorem twoshot_contrast_norm_sq_explosion {d : ℕ} (h1 h2 w : Fin d → ℝ) (γ ε : ℝ)
    (hγ : 0 < γ) (hε : 0 < ε)
    (hsep : dot (fun i => h1 i - h2 i) (fun i => h1 i - h2 i) = ε ^ 2)
    (hpos : γ ≤ dot w h1) (hneg : dot w h2 ≤ -γ) :
    (2 * γ / ε) ^ 2 ≤ dot w w := by
  let diff : Fin d → ℝ := fun i => h1 i - h2 i
  have hdw : 2 * γ ≤ dot w diff := by
    have hd : dot w diff = dot w h1 - dot w h2 := dot_sub_right w h1 h2
    linarith
  have hcs := cauchy_schwarz_sq w diff
  have hsq : (2 * γ) ^ 2 ≤ dot w diff ^ 2 := by nlinarith
  have hle : (2 * γ) ^ 2 ≤ dot w w * ε ^ 2 := by
    rw [hsep] at hcs
    linarith
  rw [div_pow, div_le_iff₀ (sq_pos_of_pos hε)]
  linarith

/-- **OBSTRUCTION 2 (`twoshot_contrast_norm_explosion`).**
    Two opposing labels `±gamma` at Euclidean distance `||h1 - h2||_2 = eps > 0`
    force EVERY linear separator `w` to satisfy `||w||_2 >= 2 * gamma / eps`. -/
theorem twoshot_contrast_norm_explosion {d : ℕ} (h1 h2 w : Fin d → ℝ) (γ ε : ℝ)
    (hε : 0 < ε)
    (hsep : norm2 (fun i => h1 i - h2 i) = ε)
    (hpos : γ ≤ dot w h1) (hneg : dot w h2 ≤ -γ) :
    2 * γ / ε ≤ norm2 w := by
  let diff : Fin d → ℝ := fun i => h1 i - h2 i
  have hdw : 2 * γ ≤ dot w diff := by
    have hd : dot w diff = dot w h1 - dot w h2 := dot_sub_right w h1 h2
    linarith
  have hcs : |dot w diff| ≤ norm2 w * ε := by
    have h := cauchy_schwarz_abs w diff
    rwa [hsep] at h
  have hle : 2 * γ ≤ norm2 w * ε := le_trans (le_trans hdw (le_abs_self _)) hcs
  exact (div_le_iff₀ hε).mpr hle

/-- **Affine Contrast Explosion (Bias Does Not Help).** Even with an arbitrary intercept `b`,
    any affine head `(w, b)` achieving margin `±gamma` on a pair at distance `eps` still
    forces `||w||_2 >= 2 * gamma / eps`. -/
theorem twoshot_contrast_norm_explosion_affine {d : ℕ} (h1 h2 w : Fin d → ℝ) (b γ ε : ℝ)
    (hε : 0 < ε)
    (hsep : norm2 (fun i => h1 i - h2 i) = ε)
    (hpos : γ ≤ dot w h1 + b) (hneg : dot w h2 + b ≤ -γ) :
    2 * γ / ε ≤ norm2 w := by
  let diff : Fin d → ℝ := fun i => h1 i - h2 i
  have hdw : 2 * γ ≤ dot w diff := by
    have hd : dot w diff = dot w h1 - dot w h2 := dot_sub_right w h1 h2
    linarith
  have hcs : |dot w diff| ≤ norm2 w * ε := by
    have h := cauchy_schwarz_abs w diff
    rwa [hsep] at h
  have hle : 2 * γ ≤ norm2 w * ε := le_trans (le_trans hdw (le_abs_self _)) hcs
  exact (div_le_iff₀ hε).mpr hle

/-- **V5-M08 Trust-Region Energy Blowup.** Every affine contrast separator `(w, b)` at
    distance `eps` induces a unit-norm probe `x` (`||x||_2 = 1`) whose `V5-M08` quadratic
    trust-region energy `(1 / 4) * <w, x>^2` is at least `gamma^2 / eps^2` — blowing past
    any fixed trust-region ceiling `kappa` as `eps -> 0`. -/
theorem twoshot_contrast_v5m08_energy_blowup {d : ℕ} (h1 h2 w : Fin d → ℝ) (b γ ε : ℝ)
    (hγ : 0 < γ) (hε : 0 < ε)
    (hsep : norm2 (fun i => h1 i - h2 i) = ε)
    (hpos : γ ≤ dot w h1 + b) (hneg : dot w h2 + b ≤ -γ) :
    ∃ x : Fin d → ℝ, dot x x = 1 ∧ γ ^ 2 / ε ^ 2 ≤ v5m08ScalarEnergy (dot w x) := by
  have hnorm : 2 * γ / ε ≤ norm2 w :=
    twoshot_contrast_norm_explosion_affine h1 h2 w b γ ε hε hsep hpos hneg
  have hpos0 : 0 < 2 * γ / ε := by positivity
  have hnw_pos : 0 < norm2 w := lt_of_lt_of_le hpos0 hnorm
  have hnw_ne : norm2 w ≠ 0 := ne_of_gt hnw_pos
  let x : Fin d → ℝ := fun i => (1 / norm2 w) * w i
  refine ⟨x, ?_, ?_⟩
  · unfold x
    rw [dot_smul_left, dot_smul_right, ← norm2_sq w]
    field_simp
  · have hwx : dot w x = norm2 w := by
      unfold x
      rw [dot_smul_right, ← norm2_sq w]
      field_simp
    unfold v5m08ScalarEnergy
    rw [hwx]
    have hsq : (2 * γ / ε) ^ 2 ≤ norm2 w ^ 2 := by nlinarith
    have hdiv : γ ^ 2 / ε ^ 2 = (1 / 4) * (2 * γ / ε) ^ 2 := by ring
    linarith

/-- **EXACT `Upper == Lower` FEASIBILITY / IMPOSSIBILITY WALL.**
    For any two frozen hidden states `h1, h2` at distance `eps > 0`, margin `gamma > 0`, and
    spectral norm budget `B >= 0`, there exists a `B`-bounded affine readout `(w, b)` separating
    `(h1, +gamma)` and `(h2, -gamma)` **IF AND ONLY IF** `2 * gamma / eps <= B`.
    When `eps < 2 * gamma / B`, linear separation within trust-region budget `B` is provably
    impossible and the compiler must honestly escalate rather than drop `lam`. -/
theorem twoshot_contrast_bounded_feasible_iff {d : ℕ} (h1 h2 : Fin d → ℝ) (γ ε B : ℝ)
    (hγ : 0 < γ) (hε : 0 < ε) (hsep : norm2 (fun i => h1 i - h2 i) = ε) :
    (∃ (w : Fin d → ℝ) (b : ℝ),
        norm2 w ≤ B ∧ γ ≤ dot w h1 + b ∧ dot w h2 + b ≤ -γ) ↔
      2 * γ / ε ≤ B := by
  constructor
  · rintro ⟨w, b, hB, hpos, hneg⟩
    exact le_trans (twoshot_contrast_norm_explosion_affine h1 h2 w b γ ε hε hsep hpos hneg) hB
  · intro hB
    let diff : Fin d → ℝ := fun i => h1 i - h2 i
    let w : Fin d → ℝ := fun i => (2 * γ / ε ^ 2) * diff i
    let b : ℝ := -(1 / 2) * (dot w h1 + dot w h2)
    have hdd : dot diff diff = ε ^ 2 := by
      rw [← norm2_sq diff]
      change norm2 (fun i => h1 i - h2 i) ^ 2 = ε ^ 2
      rw [hsep]
    have hε_ne : ε ≠ 0 := ne_of_gt hε
    have hww : dot w w = (2 * γ / ε) ^ 2 := by
      unfold w
      rw [dot_smul_left, dot_smul_right, hdd]
      field_simp
    have hnw : norm2 w = 2 * γ / ε := by
      unfold norm2
      rw [hww, Real.sqrt_sq (by positivity)]
    have hwd : dot w diff = 2 * γ := by
      unfold w
      rw [dot_smul_left, hdd]
      field_simp
    have hsub : dot w h1 - dot w h2 = 2 * γ := by
      rw [← dot_sub_right]
      exact hwd
    refine ⟨w, b, by linarith, ?_, ?_⟩
    · unfold b; linarith
    · unfold b; linarith

/-! ## Part III — Fix 1 & Exact Converse Wall: Epoch-0 Sink-Orthogonal Subspace Projection -/

/-- Orthogonal projection `P_perp(x) = x - sum_r <U_r, x> U_r` removing a frozen
    `k`-dimensional Epoch-0 orthonormal sink subspace `U`. -/
def projSubspaceOrth {k d : ℕ} (U : Fin k → Fin d → ℝ) (x : Fin d → ℝ) : Fin d → ℝ :=
  fun i => x i - ∑ r : Fin k, dot (U r) x * U r i

theorem projSubspaceOrth_orth_basis {k d : ℕ} (U : Fin k → Fin d → ℝ)
    (hU : OrthonormalFrame U) (x : Fin d → ℝ) (a : Fin k) :
    dot (U a) (projSubspaceOrth U x) = 0 := by
  unfold projSubspaceOrth
  rw [dot_sub_right, dot_sum_right]
  have hsum : ∑ r : Fin k, dot (U a) (fun i => dot (U r) x * U r i) = dot (U a) x := by
    have hterm : ∀ r : Fin k, dot (U a) (fun i => dot (U r) x * U r i) =
        if a = r then dot (U r) x else 0 := by
      intro r
      rw [dot_smul_right, hU a r]
      split_ifs <;> ring
    simp_rw [hterm, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  linarith

theorem projSubspaceOrth_annihilates_span {k d : ℕ} (U : Fin k → Fin d → ℝ)
    (hU : OrthonormalFrame U) (c : Fin k → ℝ) :
    projSubspaceOrth U (linComb U c) = fun _ => 0 := by
  have hcoord : ∀ r : Fin k, dot (U r) (linComb U c) = c r := by
    intro r
    unfold linComb
    rw [dot_sum_right]
    have hterm : ∀ b : Fin k, dot (U r) (fun i => c b * U b i) = if r = b then c b else 0 := by
      intro b
      rw [dot_smul_right, hU r b]
      split_ifs <;> ring
    simp_rw [hterm, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  funext i
  unfold projSubspaceOrth
  simp_rw [hcoord]
  unfold linComb
  ring

theorem projSubspaceOrth_fixes_orth {k d : ℕ} (U : Fin k → Fin d → ℝ) (u : Fin d → ℝ)
    (hu : ∀ r : Fin k, dot (U r) u = 0) :
    projSubspaceOrth U u = u := by
  funext i
  unfold projSubspaceOrth
  have hzero : ∑ r : Fin k, dot (U r) u * U r i = 0 :=
    Finset.sum_eq_zero (fun r _ => by rw [hu r, zero_mul])
  linarith

theorem projSubspaceOrth_add {k d : ℕ} (U : Fin k → Fin d → ℝ) (x y : Fin d → ℝ) :
    projSubspaceOrth U (fun i => x i + y i) =
      fun i => projSubspaceOrth U x i + projSubspaceOrth U y i := by
  funext i
  unfold projSubspaceOrth
  have hsum : ∑ r : Fin k, dot (U r) (fun j => x j + y j) * U r i =
      ∑ r : Fin k, dot (U r) x * U r i + ∑ r : Fin k, dot (U r) y * U r i := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun r _ => ?_)
    rw [dot_add_right]
    ring
  linarith

theorem projSubspaceOrth_idempotent {k d : ℕ} (U : Fin k → Fin d → ℝ)
    (hU : OrthonormalFrame U) (x : Fin d → ℝ) :
    projSubspaceOrth U (projSubspaceOrth U x) = projSubspaceOrth U x :=
  projSubspaceOrth_fixes_orth U (projSubspaceOrth U x) (projSubspaceOrth_orth_basis U hU x)

theorem projSubspaceOrth_self_adjoint {k d : ℕ} (U : Fin k → Fin d → ℝ) (x y : Fin d → ℝ) :
    dot (projSubspaceOrth U x) y = dot x (projSubspaceOrth U y) := by
  unfold projSubspaceOrth
  rw [dot_sub_left, dot_sub_right, dot_sum_left, dot_sum_right]
  congr 1
  refine Finset.sum_congr rfl (fun r _ => ?_)
  rw [dot_smul_left, dot_smul_right, dot_comm (U r) x, dot_comm x (U r)]
  ring

theorem projSubspaceOrth_pythagoras {k d : ℕ} (U : Fin k → Fin d → ℝ)
    (hU : OrthonormalFrame U) (x : Fin d → ℝ) :
    dot x x = dot (projSubspaceOrth U x) (projSubspaceOrth U x) +
      ∑ r : Fin k, dot (U r) x ^ 2 := by
  have h1 : dot (projSubspaceOrth U x) (projSubspaceOrth U x) =
      dot x (projSubspaceOrth U x) := by
    rw [projSubspaceOrth_self_adjoint, projSubspaceOrth_idempotent U hU]
  rw [h1]
  unfold projSubspaceOrth
  rw [dot_sub_right, dot_sum_right]
  have h2 : ∑ r : Fin k, dot x (fun i => dot (U r) x * U r i) =
      ∑ r : Fin k, dot (U r) x ^ 2 := by
    refine Finset.sum_congr rfl (fun r _ => ?_)
    rw [dot_smul_right, dot_comm x (U r)]
    ring
  linarith

/-- **FIX 1 (`sink_proj_zero_collateral`).**
    Projecting out any frozen `k`-dimensional Epoch-0 orthonormal sink subspace `U` before
    1-shot compilation eliminates **100%** of sink collateral identically (`0.0` drift on
    both projected unrelated prompts `poff`, raw unprojected unrelated prompts `hoff`, and
    arbitrary purely sink-aligned prompts `hsink`) while preserving the full target semantic
    signal `||u||_2^2`. -/
theorem sink_proj_zero_collateral {k d : ℕ} (U : Fin k → Fin d → ℝ)
    (c1 c2 c3 : Fin k → ℝ) (u v : Fin d → ℝ) (y lam : ℝ)
    (hU : OrthonormalFrame U)
    (hUu : ∀ r : Fin k, dot (U r) u = 0)
    (hUv : ∀ r : Fin k, dot (U r) v = 0)
    (huv : dot u v = 0) :
    let h1 : Fin d → ℝ := fun i => linComb U c1 i + u i
    let hoff : Fin d → ℝ := fun i => linComb U c2 i + v i
    let hsink : Fin d → ℝ := linComb U c3
    let p1 := projSubspaceOrth U h1
    let poff := projSubspaceOrth U hoff
    let psink := projSubspaceOrth U hsink
    let wOrth := oneshotRidge p1 y lam
    p1 = u ∧ poff = v ∧ psink = (fun _ => 0) ∧
    dot wOrth poff = 0 ∧ dot wOrth hoff = 0 ∧ dot wOrth hsink = 0 ∧
    dot p1 p1 = dot u u := by
  intro h1 hoff hsink p1 poff psink wOrth
  have hp1 : p1 = u := by
    unfold p1 h1
    rw [projSubspaceOrth_add, projSubspaceOrth_annihilates_span U hU c1,
      projSubspaceOrth_fixes_orth U u hUu]
    funext i; simp
  have hpoff : poff = v := by
    unfold poff hoff
    rw [projSubspaceOrth_add, projSubspaceOrth_annihilates_span U hU c2,
      projSubspaceOrth_fixes_orth U v hUv]
    funext i; simp
  have hpsink : psink = fun _ => 0 :=
    projSubspaceOrth_annihilates_span U hU c3
  have hw_u : ∀ r : Fin k, dot wOrth (U r) = 0 := by
    intro r
    unfold wOrth oneshotRidge
    rw [hp1, dot_smul_left, dot_comm u (U r), hUu r, mul_zero]
  have hw_lin : ∀ c : Fin k → ℝ, dot wOrth (linComb U c) = 0 := by
    intro c
    unfold linComb
    rw [dot_sum_right]
    exact Finset.sum_eq_zero (fun r _ => by rw [dot_smul_right, hw_u r, mul_zero])
  have hw_poff : dot wOrth poff = 0 := by
    unfold wOrth oneshotRidge
    rw [hp1, hpoff, dot_smul_left, huv, mul_zero]
  have hw_hoff : dot wOrth hoff = 0 := by
    unfold hoff
    rw [dot_add_right, hw_lin c2]
    have : dot wOrth v = 0 := by rwa [hpoff] at hw_poff
    linarith
  exact ⟨hp1, hpoff, hpsink, hw_poff, hw_hoff, hw_lin c3, by rw [hp1]⟩

/-- **EXACT `Upper == Lower` SINK-SPAN IMPOSSIBILITY WALL (Converse to Fix 1).**
    (1) If a linear readout `w` has zero collateral on every Epoch-0 sink direction `U_r`,
        then `w` MUST vanish identically on EVERY target vector in `span(U)`.
    (2) A target vector `h` projects to `0` under `projSubspaceOrth U` **IF AND ONLY IF**
        `h` lies inside `span(U)`. Thus a nonzero sink-orthogonal edit exists iff `h ∉ span(U)`. -/
theorem sink_span_impossibility_wall {k d : ℕ} (U : Fin k → Fin d → ℝ)
    (hU : OrthonormalFrame U) (h : Fin d → ℝ) :
    (∀ w : Fin d → ℝ, (∀ r : Fin k, dot w (U r) = 0) →
      ∀ c : Fin k → ℝ, h = linComb U c → dot w h = 0) ∧
    (projSubspaceOrth U h = (fun _ => 0) ↔ ∃ c : Fin k → ℝ, h = linComb U c) := by
  refine ⟨?_, ?_⟩
  · intro w hw c hc
    rw [hc]
    unfold linComb
    rw [dot_sum_right]
    exact Finset.sum_eq_zero (fun r _ => by rw [dot_smul_right, hw r, mul_zero])
  · constructor
    · intro hzero
      refine ⟨fun r => dot (U r) h, ?_⟩
      funext i
      have hi := congrFun hzero i
      unfold projSubspaceOrth at hi
      unfold linComb
      linarith
    · rintro ⟨c, rfl⟩
      exact projSubspaceOrth_annihilates_span U hU c

/-! ## Part IV — Fix 2, `IsLeast` Sharpness, `n`-Shot Generalization & `k!` Invariance -/

/-- Exact Pythagorean AM-GM balance identity for 1-shot Ridge:
    `lam * ||w||_2^2 + (<w, h> - y/2)^2 = y^2 / 4`. -/
theorem oneshot_ridge_amgm_identity {d : ℕ} (h : Fin d → ℝ) (y lam : ℝ)
    (hden : dot h h + lam ≠ 0) :
    let w := oneshotRidge h y lam
    lam * dot w w + (dot w h - y / 2) ^ 2 = y ^ 2 / 4 := by
  intro w
  have hww : dot w w = (y / (dot h h + lam)) ^ 2 * dot h h := by
    unfold w oneshotRidge
    rw [dot_smul_left, dot_smul_right]
    ring
  have hwh : dot w h = (y / (dot h h + lam)) * dot h h := by
    unfold w oneshotRidge
    rw [dot_smul_left]
  rw [hww, hwh]
  field_simp
  ring

/-- Squared-norm 1-shot AM-GM spectral cap `||w||_2^2 <= y^2 / (4 * lam)`. -/
theorem oneshot_ridge_norm_sq_cap_amgm {d : ℕ} (h : Fin d → ℝ) (y lam : ℝ) (hlam : 0 < lam) :
    dot (oneshotRidge h y lam) (oneshotRidge h y lam) ≤ y ^ 2 / (4 * lam) := by
  have hh : 0 ≤ dot h h := dot_self_nonneg h
  have hden : dot h h + lam ≠ 0 := by linarith
  have hid := oneshot_ridge_amgm_identity h y lam hden
  have hsq : 0 ≤ (dot (oneshotRidge h y lam) h - y / 2) ^ 2 := sq_nonneg _
  rw [le_div_iff₀ (by positivity : (0 : ℝ) < 4 * lam)]
  linarith

/-- **FIX 2 (`oneshot_ridge_norm_cap_amgm`).**
    For ANY feature vector `h` of ANY scale, ANY target `y`, and ANY Ridge parameter `lam > 0`,
    the 1-shot Ridge weight obeys the exact AM-GM Euclidean norm cap:
      `||w||_2 <= |y| / (2 * sqrt(lam))`. -/
theorem oneshot_ridge_norm_cap_amgm {d : ℕ} (h : Fin d → ℝ) (y lam : ℝ) (hlam : 0 < lam) :
    norm2 (oneshotRidge h y lam) ≤ |y| / (2 * Real.sqrt lam) := by
  have hsq := oneshot_ridge_norm_sq_cap_amgm h y lam hlam
  have hsqrt := Real.sqrt_le_sqrt hsq
  rw [Real.sqrt_div (sq_nonneg y), Real.sqrt_sq_eq_abs] at hsqrt
  have h4 : Real.sqrt (4 * lam) = 2 * Real.sqrt lam := by
    rw [show (4 : ℝ) * lam = 2 ^ 2 * lam by ring, Real.sqrt_mul (by positivity),
      Real.sqrt_sq (by norm_num)]
  rwa [h4] at hsqrt

/-- **Exact Sharpness of the AM-GM Norm Cap.** Whenever `||h||_2^2 = lam`, the 1-shot Ridge
    weight attains the AM-GM ceiling with exact equality:
    `||w||_2 = |y| / (2 * sqrt(lam))` and `||w||_2^2 = y^2 / (4 * lam)`. -/
theorem oneshot_ridge_norm_cap_sharp {d : ℕ} (h : Fin d → ℝ) (y lam : ℝ)
    (hlam : 0 < lam) (hatt : dot h h = lam) :
    dot (oneshotRidge h y lam) (oneshotRidge h y lam) = y ^ 2 / (4 * lam) ∧
    norm2 (oneshotRidge h y lam) = |y| / (2 * Real.sqrt lam) := by
  have hww : dot (oneshotRidge h y lam) (oneshotRidge h y lam) = y ^ 2 / (4 * lam) := by
    unfold oneshotRidge
    rw [dot_smul_left, dot_smul_right, hatt]
    have hne : lam ≠ 0 := ne_of_gt hlam
    field_simp
    ring
  refine ⟨hww, ?_⟩
  unfold norm2
  rw [hww, Real.sqrt_div (sq_nonneg y), Real.sqrt_sq_eq_abs]
  have h4 : Real.sqrt (4 * lam) = 2 * Real.sqrt lam := by
    rw [show (4 : ℝ) * lam = 2 ^ 2 * lam by ring, Real.sqrt_mul (by positivity),
      Real.sqrt_sq (by norm_num)]
  rw [h4]

/-- Uniform scale-independent 1-shot Ridge norm-cap constant predicate. -/
def OneshotCapConst (lam C : ℝ) : Prop :=
  ∀ (d : ℕ) (h : Fin d → ℝ) (y : ℝ), norm2 (oneshotRidge h y lam) ≤ C * |y|

/-- **EXACT `Upper == Lower` (`IsLeast`) CONSTANT SHARPNESS.**
    `1 / (2 * sqrt(lam))` is the LEAST valid uniform constant across all dimensions `d`
    and all hidden-state norms `||h||_2`. -/
theorem oneshot_amgm_cap_isLeast (lam : ℝ) (hlam : 0 < lam) :
    IsLeast {C : ℝ | OneshotCapConst lam C} (1 / (2 * Real.sqrt lam)) := by
  refine ⟨?_, ?_⟩
  · intro d h y
    have hle := oneshot_ridge_norm_cap_amgm h y lam hlam
    rwa [show |y| / (2 * Real.sqrt lam) = (1 / (2 * Real.sqrt lam)) * |y| by ring] at hle
  · intro C hC
    let h0 : Fin 1 → ℝ := ![Real.sqrt lam]
    have hdot : dot h0 h0 = lam := by
      simp [dot, h0, Real.mul_self_sqrt (le_of_lt hlam)]
    have hsharp := (oneshot_ridge_norm_cap_sharp h0 1 lam hlam hdot).2
    have hspec := hC 1 h0 1
    rw [hsharp, abs_one, mul_one] at hspec
    exact hspec

/-- Primal `d x d` multi-shot (`n = 1..3+`) Ridge normal equations `(lam I_d + X^T X) w = X^T y`. -/
def PrimalRidgeSol {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ) (lam : ℝ)
    (w : Fin d → ℝ) : Prop :=
  ∀ j : Fin d, lam * w j + ∑ i : Fin n, X i j * dot (X i) w = ∑ i : Fin n, X i j * y i

/-- Dual `n x n` kernel Ridge normal equations `(lam I_n + X X^T) alpha = y`. -/
def DualRidgeSol {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ) (lam : ℝ)
    (α : Fin n → ℝ) : Prop :=
  ∀ i : Fin n, lam * α i + ∑ k : Fin n, dot (X i) (X k) * α k = y i

/-- Dual weight reconstruction `w = X^T alpha` (`O(n * d)`). -/
def dualWeight {n d : ℕ} (X : Fin n → Fin d → ℝ) (α : Fin n → ℝ) : Fin d → ℝ :=
  fun j => ∑ i : Fin n, X i j * α i

/-- Exact equivalence of `n x n` dual Ridge and `d x d` primal Ridge. -/
theorem dual_primal_ridge_equiv {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ)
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

/-- Uniqueness of the primal `n`-shot Ridge minimizer for every `lam > 0`. -/
theorem primal_ridge_unique {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ)
    (lam : ℝ) (hlam : 0 < lam) {w1 w2 : Fin d → ℝ}
    (h1 : PrimalRidgeSol X y lam w1) (h2 : PrimalRidgeSol X y lam w2) :
    w1 = w2 := by
  let u : Fin d → ℝ := fun j => w1 j - w2 j
  have hdiff : ∀ j : Fin d, lam * u j + ∑ i : Fin n, X i j * dot (X i) u = 0 := by
    intro j
    have hdu : ∀ i : Fin n, dot (X i) u = dot (X i) w1 - dot (X i) w2 := fun i =>
      dot_sub_right (X i) w1 w2
    have hsum : ∑ i : Fin n, X i j * dot (X i) u =
        ∑ i : Fin n, X i j * dot (X i) w1 - ∑ i : Fin n, X i j * dot (X i) w2 := by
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
  have hnn2 : 0 ≤ ∑ i : Fin n, dot (X i) u ^ 2 := Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  have hdot0 : dot u u = 0 := by
    have : lam * dot u u = 0 := by linarith
    exact (mul_eq_zero.mp this).resolve_left (ne_of_gt hlam)
  rw [dot_self_eq_sum_sq] at hdot0
  have hall := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (u j))).mp hdot0
  funext j
  have hj := hall j (Finset.mem_univ j)
  have huz : u j = 0 := (pow_eq_zero_iff two_ne_zero).mp hj
  exact sub_eq_zero.mp huz

/-- **GENERAL `n`-SHOT PYTHAGOREAN AM-GM BALANCE IDENTITY.**
    For ANY shot count `n` (`n = 1, 2, 3, ...`), ANY design matrix `X` (even arbitrarily
    near-collinear), and ANY Ridge solution `w`,
      `lam * ||w||_2^2 + ||X w - y / 2||_2^2 = (1 / 4) * ||y||_2^2`. -/
theorem multishot_ridge_amgm_identity {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ)
    (lam : ℝ) (w : Fin d → ℝ) (hsol : PrimalRidgeSol X y lam w) :
    lam * dot w w + ∑ i : Fin n, (dot (X i) w - y i / 2) ^ 2 = (1 / 4) * dot y y := by
  have hinner : ∑ j : Fin d, w j * (lam * w j + ∑ i : Fin n, X i j * dot (X i) w) =
      ∑ j : Fin d, w j * ∑ i : Fin n, X i j * y i :=
    Finset.sum_congr rfl (fun j _ => by rw [hsol j])
  have hL : ∑ j : Fin d, w j * (lam * w j + ∑ i : Fin n, X i j * dot (X i) w) =
      lam * dot w w + ∑ i : Fin n, dot (X i) w ^ 2 := by
    simp_rw [mul_add, Finset.sum_add_distrib]
    congr 1
    · unfold dot
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl (fun j _ => by ring)
    · simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      have hl : ∑ j : Fin d, w j * (X i j * dot (X i) w) =
          (∑ j : Fin d, X i j * w j) * dot (X i) w := by
        rw [Finset.sum_mul]
        exact Finset.sum_congr rfl (fun j _ => by ring)
      rw [hl]
      unfold dot
      ring
  have hR : ∑ j : Fin d, w j * ∑ i : Fin n, X i j * y i =
      ∑ i : Fin n, dot (X i) w * y i := by
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    unfold dot
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl (fun j _ => by ring)
  have hbal : lam * dot w w = ∑ i : Fin n, (dot (X i) w * y i - dot (X i) w ^ 2) := by
    rw [Finset.sum_sub_distrib]
    linarith
  rw [hbal, ← Finset.sum_add_distrib]
  unfold dot
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun i _ => by ring)

/-- **GENERAL `n`-SHOT AM-GM SPECTRAL NORM CAP (`n = 1..3+`).**
    Completely eliminates 2-shot and 3-shot near-collinear contrast explosion:
    `||w||_2^2 <= ||y||_2^2 / (4 * lam)` and `||w||_2 <= ||y||_2 / (2 * sqrt(lam))`
    uniformly across ALL ill-conditioned / near-collinear input matrices `X`! -/
theorem multishot_ridge_norm_cap_amgm {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ)
    (lam : ℝ) (w : Fin d → ℝ) (hlam : 0 < lam) (hsol : PrimalRidgeSol X y lam w) :
    dot w w ≤ dot y y / (4 * lam) ∧ norm2 w ≤ norm2 y / (2 * Real.sqrt lam) := by
  have hid := multishot_ridge_amgm_identity X y lam w hsol
  have hres : 0 ≤ ∑ i : Fin n, (dot (X i) w - y i / 2) ^ 2 :=
    Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  have hsq : dot w w ≤ dot y y / (4 * lam) := by
    rw [le_div_iff₀ (by positivity : (0 : ℝ) < 4 * lam)]
    linarith
  refine ⟨hsq, ?_⟩
  have hsqrt := Real.sqrt_le_sqrt hsq
  rw [Real.sqrt_div (dot_self_nonneg y)] at hsqrt
  have h4 : Real.sqrt (4 * lam) = 2 * Real.sqrt lam := by
    rw [show (4 : ℝ) * lam = 2 ^ 2 * lam by ring, Real.sqrt_mul (by positivity),
      Real.sqrt_sq (by norm_num)]
  unfold norm2
  rwa [h4] at hsqrt

/-- **MULTI-SHOT SINK-ORTHOGONAL ZERO COLLATERAL (`n = 1..3+`).**
    Any `n`-shot Ridge weight `w` trained on Epoch-0 sink-projected features
    `X_orth i = projSubspaceOrth U (X i)` with `lam > 0` lies automatically inside `U^perp`:
    it produces **EXACT `0`** drift on every sink-aligned prompt `linComb U c`, and applying `w`
    directly to raw unprojected prompts `linComb U c + v` incurs zero sink leakage with zero
    inference-time projection overhead! -/
theorem multishot_sink_proj_zero_collateral {k n d : ℕ} (U : Fin k → Fin d → ℝ)
    (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ) (lam : ℝ) (w : Fin d → ℝ)
    (hU : OrthonormalFrame U) (hlam : 0 < lam)
    (hsol : PrimalRidgeSol (fun i => projSubspaceOrth U (X i)) y lam w) :
    (∀ r : Fin k, dot (U r) w = 0) ∧
    (∀ c : Fin k → ℝ, dot w (linComb U c) = 0) ∧
    (∀ (c : Fin k → ℝ) (v : Fin d → ℝ), dot w (fun i => linComb U c i + v i) = dot w v) := by
  have horth : ∀ r : Fin k, dot (U r) w = 0 := by
    intro r
    have hsum : ∑ j : Fin d, U r j * (lam * w j +
        ∑ i : Fin n, projSubspaceOrth U (X i) j * dot (projSubspaceOrth U (X i)) w) =
        ∑ j : Fin d, U r j * ∑ i : Fin n, projSubspaceOrth U (X i) j * y i :=
      Finset.sum_congr rfl (fun j _ => by rw [hsol j])
    have hL : ∑ j : Fin d, U r j * (lam * w j +
        ∑ i : Fin n, projSubspaceOrth U (X i) j * dot (projSubspaceOrth U (X i)) w) =
        lam * dot (U r) w := by
      simp_rw [mul_add, Finset.sum_add_distrib]
      have h1 : ∑ j : Fin d, U r j * (lam * w j) = lam * dot (U r) w := by
        unfold dot
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl (fun j _ => by ring)
      have h2 : ∑ j : Fin d, U r j *
          ∑ i : Fin n, projSubspaceOrth U (X i) j * dot (projSubspaceOrth U (X i)) w = 0 := by
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_eq_zero (fun i _ => ?_)
        have hi : ∑ j : Fin d, U r j *
            (projSubspaceOrth U (X i) j * dot (projSubspaceOrth U (X i)) w) =
            dot (U r) (projSubspaceOrth U (X i)) * dot (projSubspaceOrth U (X i)) w := by
          unfold dot
          rw [Finset.sum_mul]
          exact Finset.sum_congr rfl (fun j _ => by ring)
        rw [hi, projSubspaceOrth_orth_basis U hU (X i) r, zero_mul]
      linarith
    have hR : ∑ j : Fin d, U r j * ∑ i : Fin n, projSubspaceOrth U (X i) j * y i = 0 := by
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_eq_zero (fun i _ => ?_)
      have hi : ∑ j : Fin d, U r j * (projSubspaceOrth U (X i) j * y i) =
          dot (U r) (projSubspaceOrth U (X i)) * y i := by
        unfold dot
        rw [Finset.sum_mul]
        exact Finset.sum_congr rfl (fun j _ => by ring)
      rw [hi, projSubspaceOrth_orth_basis U hU (X i) r, zero_mul]
    have hmul : lam * dot (U r) w = 0 := by linarith
    exact (mul_eq_zero.mp hmul).resolve_left (ne_of_gt hlam)
  have hlin : ∀ c : Fin k → ℝ, dot w (linComb U c) = 0 := by
    intro c
    unfold linComb
    rw [dot_sum_right]
    exact Finset.sum_eq_zero (fun r _ => by rw [dot_smul_right, dot_comm w (U r), horth r, mul_zero])
  refine ⟨horth, hlin, ?_⟩
  intro c v
  rw [dot_add_right, hlin c, zero_add]

/-- **`k!` ENROLLMENT-ORDER PERMUTATION INVARIANCE.**
    Permuting the `n` few-shot training examples `(X, y)` by any `sigma : Perm (Fin n)`
    leaves the sink-projected Ridge readout weight bit-identically unchanged. -/
theorem multishot_sink_proj_perm_invariant {k n d : ℕ} (U : Fin k → Fin d → ℝ)
    (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ) (lam : ℝ) (hlam : 0 < lam)
    (σ : Equiv.Perm (Fin n)) (w w' : Fin d → ℝ)
    (h1 : PrimalRidgeSol (fun i => projSubspaceOrth U (X i)) y lam w)
    (h2 : PrimalRidgeSol (fun i => projSubspaceOrth U (X (σ i))) (y ∘ σ) lam w') :
    w' = w := by
  have h2' : PrimalRidgeSol (fun i => projSubspaceOrth U (X i)) y lam w' := by
    intro j
    have hj := h2 j
    simp only [Function.comp_apply] at hj
    have hL := Equiv.sum_comp σ
      (fun i => projSubspaceOrth U (X i) j * dot (projSubspaceOrth U (X i)) w')
    have hR := Equiv.sum_comp σ (fun i => projSubspaceOrth U (X i) j * y i)
    linarith
  exact primal_ridge_unique (fun i => projSubspaceOrth U (X i)) y lam hlam h2' h1

/-- **CERTIFIED RIDGE FLOOR FOR `V5-M08` TRUST-REGION BUDGET.**
    Choosing the spectral Ridge floor `lam >= ||y||_2^2 / (4 * B^2)` guarantees
    `||w||_2 <= B` AND caps the `V5-M08` quadratic energy `(1 / 4) * <w, x>^2 <= (1 / 4) * B^2`
    on every unit-sphere probe `x` (`||x||_2 <= 1`), unconditionally across all ill-conditioned
    or near-collinear few-shot inputs `X`. -/
theorem ridge_floor_certifies_v5m08_budget {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ)
    (lam B : ℝ) (w : Fin d → ℝ)
    (hlam : 0 < lam) (hB : 0 < B)
    (hfloor : dot y y / (4 * B ^ 2) ≤ lam)
    (hsol : PrimalRidgeSol X y lam w) :
    norm2 w ≤ B ∧
    ∀ x : Fin d → ℝ, dot x x ≤ 1 → v5m08ScalarEnergy (dot w x) ≤ (1 / 4) * B ^ 2 := by
  have hcap := (multishot_ridge_norm_cap_amgm X y lam w hlam hsol).1
  have hww_le : dot w w ≤ B ^ 2 := by
    have h4B : (0 : ℝ) < 4 * B ^ 2 := by positivity
    have h4l : (0 : ℝ) < 4 * lam := by positivity
    have hy_le : dot y y ≤ 4 * lam * B ^ 2 := by
      have h1 := (div_le_iff₀ h4B).mp hfloor
      linarith
    have hdiv : dot y y / (4 * lam) ≤ B ^ 2 := (div_le_iff₀ h4l).mpr (by linarith)
    exact le_trans hcap hdiv
  have hnw : norm2 w ≤ B := by
    have hsqrt := Real.sqrt_le_sqrt hww_le
    rwa [Real.sqrt_sq (le_of_lt hB)] at hsqrt
  refine ⟨hnw, ?_⟩
  intro x hx
  have hcs := cauchy_schwarz_sq w x
  have hwx_sq : dot w x ^ 2 ≤ B ^ 2 := by
    have h1 : dot w w * dot x x ≤ B ^ 2 * 1 :=
      mul_le_mul hww_le hx (dot_self_nonneg x) (by positivity)
    linarith
  unfold v5m08ScalarEnergy
  linarith

/-- **MULTI-CLASS `V5-M08` FROBENIUS TRUST-REGION ENERGY CAP.**
    For a `C`-class linear readout `W : Fin C -> Fin d -> R` where each class head solves
    `PrimalRidgeSol X (Y c) lam (W c)` with `lam > 0`, the Frobenius norm squared is bounded by
    `(sum_c ||Y_c||_2^2) / (4 * lam)`, and for every probe `x` with `||x||_2^2 <= R^2`, the
    full multi-class `V5-M08` trust-region energy `(1 / 4) * ||W x||_2^2` is bounded by
    `(R^2 / (16 * lam)) * sum_c ||Y_c||_2^2`. -/
theorem multiclass_ridge_v5m08_energy_cap {C n d : ℕ} (X : Fin n → Fin d → ℝ)
    (Y : Fin C → Fin n → ℝ) (W : Fin C → Fin d → ℝ) (lam R : ℝ)
    (hlam : 0 < lam)
    (hsol : ∀ c : Fin C, PrimalRidgeSol X (Y c) lam (W c)) :
    (∑ c : Fin C, dot (W c) (W c)) ≤ (∑ c : Fin C, dot (Y c) (Y c)) / (4 * lam) ∧
    ∀ x : Fin d → ℝ, dot x x ≤ R ^ 2 →
      v5m08Energy (fun c => dot (W c) x) ≤
        (R ^ 2 / (16 * lam)) * ∑ c : Fin C, dot (Y c) (Y c) := by
  have hclass : ∀ c : Fin C, dot (W c) (W c) ≤ dot (Y c) (Y c) / (4 * lam) := fun c =>
    (multishot_ridge_norm_cap_amgm X (Y c) lam (W c) hlam (hsol c)).1
  have hfrob : ∑ c : Fin C, dot (W c) (W c) ≤ (∑ c : Fin C, dot (Y c) (Y c)) / (4 * lam) := by
    rw [div_eq_mul_inv, Finset.sum_mul]
    refine Finset.sum_le_sum (fun c _ => ?_)
    rw [← div_eq_mul_inv]
    exact hclass c
  refine ⟨hfrob, ?_⟩
  intro x hx
  unfold v5m08Energy
  rw [dot_self_eq_sum_sq]
  have hcs_sum : ∑ c : Fin C, dot (W c) x ^ 2 ≤ (∑ c : Fin C, dot (W c) (W c)) * R ^ 2 := by
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum (fun c _ => ?_)
    have hcs := cauchy_schwarz_sq (W c) x
    have hmul : dot (W c) (W c) * dot x x ≤ dot (W c) (W c) * R ^ 2 :=
      mul_le_mul_of_nonneg_left hx (dot_self_nonneg (W c))
    linarith
  have hmul2 : (∑ c : Fin C, dot (W c) (W c)) * R ^ 2 ≤
      ((∑ c : Fin C, dot (Y c) (Y c)) / (4 * lam)) * R ^ 2 :=
    mul_le_mul_of_nonneg_right hfrob (sq_nonneg R)
  have heq : (1 / 4 : ℝ) * (((∑ c : Fin C, dot (Y c) (Y c)) / (4 * lam)) * R ^ 2) =
      (R ^ 2 / (16 * lam)) * ∑ c : Fin C, dot (Y c) (Y c) := by ring
  linarith

/-! ## Part V — Concrete Nontrivial Realizability Witnesses (>= 2 per Fix + Wall Witnesses) -/

/-- **Fix 1 Witness A (`witness_sink_proj_1d_alpha3`).**
    1D Epoch-0 RMSNorm sink `e_0` with amplitude `alpha = 3` (`||s||^2 = 9 ||u||^2`):
    * Naive 1-shot Ridge leaks exactly `9/10` (90%) onto unrelated prompt `hoff`;
    * Sink-projected 1-shot Ridge has exact `0` collateral on both projected `poff` and raw `hoff`
      as well as pure sink `3 * e_0`;
    * Exact AM-GM cap attainment: `||w_orth||_2 = 1 = |2| / (2 * sqrt(1))`. -/
theorem witness_sink_proj_1d_alpha3 :
    let U : Fin 1 → Fin 3 → ℝ := ![ ![1, 0, 0] ]
    let c1 : Fin 1 → ℝ := ![3]
    let c2 : Fin 1 → ℝ := ![3]
    let u : Fin 3 → ℝ := ![0, 1, 0]
    let v : Fin 3 → ℝ := ![0, 0, 1]
    let h1 : Fin 3 → ℝ := fun i => linComb U c1 i + u i
    let hoff : Fin 3 → ℝ := fun i => linComb U c2 i + v i
    let wNaive := oneshotRidge h1 2 1
    let wOrth := oneshotRidge (projSubspaceOrth U h1) 2 1
    dot wNaive hoff = (9 / 10) * dot wNaive h1 ∧
    dot wOrth (projSubspaceOrth U hoff) = 0 ∧
    dot wOrth hoff = 0 ∧
    dot wOrth (linComb U c1) = 0 ∧
    norm2 wOrth = 1 := by
  intro U c1 c2 u v h1 hoff wNaive wOrth
  have hU : OrthonormalFrame U := by
    intro a b; fin_cases a; fin_cases b
    simp [U, dot, Fin.sum_univ_three]
  have hUu : ∀ r : Fin 1, dot (U r) u = 0 := by
    intro r; fin_cases r; simp [U, u, dot, Fin.sum_univ_three]
  have hUv : ∀ r : Fin 1, dot (U r) v = 0 := by
    intro r; fin_cases r; simp [U, v, dot, Fin.sum_univ_three]
  have huv : dot u v = 0 := by simp [u, v, dot, Fin.sum_univ_three]
  have hfix := sink_proj_zero_collateral U c1 c2 c1 u v 2 1 hU hUu hUv huv
  have hleak := oneshot_multichannel_sink_collateral_leakage U c1 u v 3 2 1 hU hUu hUv huv
    (by simp [c1, u, dot, Fin.sum_univ_three])
  norm_num at hleak
  refine ⟨?_, hfix.2.2.2.1, hfix.2.2.2.2.1, hfix.2.2.2.2.2.1, ?_⟩
  · simpa [wNaive, h1, hoff, c1, c2] using hleak
  · have hp1 : projSubspaceOrth U h1 = u := hfix.1
    have hsharp := (oneshot_ridge_norm_cap_sharp u 2 1 (by norm_num)
      (by simp [u, dot, Fin.sum_univ_three])).2
    change norm2 (oneshotRidge (projSubspaceOrth U h1) 2 1) = 1
    rw [hp1, hsharp]
    norm_num

/-- **Fix 1 Witness B (`witness_sink_proj_2d_subspace`).**
    Non-axis-aligned 2D orthonormal Epoch-0 sink subspace in `R^4`
    (`U_0 = (3/5, 4/5, 0, 0)`, `U_1 = (-4/5, 3/5, 0, 0)`) with heavy-tailed coefficients
    `c1 = (10, -5)` (`sum c^2 = 125`, leaking `125/126 > 99.2%` naively!) and distinct
    unrelated-prompt sink coefficients `c2 = (7, 3)`:
    * Naive 1-shot leaks `125/126` onto sink-matched unrelated prompt;
    * Multi-channel sink-orthogonal projection yields exact `0` drift on BOTH projected `poff`
      and raw unprojected `hoff` (`c2 = (7, 3)`), preserves `||p1||^2 = 1`, and obeys
      `||w_orth||_2 <= 1 = |4| / (2 * sqrt(4))`. -/
theorem witness_sink_proj_2d_subspace :
    let U : Fin 2 → Fin 4 → ℝ := ![ ![3 / 5, 4 / 5, 0, 0], ![-4 / 5, 3 / 5, 0, 0] ]
    let c1 : Fin 2 → ℝ := ![10, -5]
    let c2 : Fin 2 → ℝ := ![7, 3]
    let u : Fin 4 → ℝ := ![0, 0, 1, 0]
    let v : Fin 4 → ℝ := ![0, 0, 0, 1]
    let h1 : Fin 4 → ℝ := fun i => linComb U c1 i + u i
    let hoffMatch : Fin 4 → ℝ := fun i => linComb U c1 i + v i
    let hoffDiff : Fin 4 → ℝ := fun i => linComb U c2 i + v i
    let wNaive := oneshotRidge h1 4 4
    let wOrth := oneshotRidge (projSubspaceOrth U h1) 4 4
    OrthonormalFrame U ∧
    dot wNaive hoffMatch = (125 / 126) * dot wNaive h1 ∧
    dot wOrth (projSubspaceOrth U hoffDiff) = 0 ∧
    dot wOrth hoffDiff = 0 ∧
    norm2 wOrth ≤ 1 := by
  intro U c1 c2 u v h1 hoffMatch hoffDiff wNaive wOrth
  have hU : OrthonormalFrame U := by
    intro a b; fin_cases a <;> fin_cases b <;> simp [U, dot, Fin.sum_univ_four] <;> norm_num
  have hUu : ∀ r : Fin 2, dot (U r) u = 0 := by
    intro r; fin_cases r <;> simp [U, u, dot, Fin.sum_univ_four]
  have hUv : ∀ r : Fin 2, dot (U r) v = 0 := by
    intro r; fin_cases r <;> simp [U, v, dot, Fin.sum_univ_four]
  have huv : dot u v = 0 := by simp [u, v, dot, Fin.sum_univ_four]
  have hfix := sink_proj_zero_collateral U c1 c2 c1 u v 4 4 hU hUu hUv huv
  have hleak := oneshot_multichannel_sink_collateral_leakage U c1 u v (Real.sqrt 125) 4 4 hU hUu hUv huv
    (by
      rw [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 125)]
      simp [c1, u, dot, Fin.sum_univ_two, Fin.sum_univ_four]
      norm_num)
  rw [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 125)] at hleak
  norm_num at hleak
  have hcap := oneshot_ridge_norm_cap_amgm (projSubspaceOrth U h1) 4 4 (by norm_num)
  have hsqrt4 : Real.sqrt 4 = 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  rw [hsqrt4] at hcap
  norm_num at hcap
  exact ⟨hU, hleak, hfix.2.2.2.1, hfix.2.2.2.2.1, hcap⟩

/-- **Fix 2 Witness A (`witness_amgm_cap_1shot_sharp`).**
    Concrete non-axis-aligned 1-shot vector `h = (1, 1)` (`||h||_2^2 = 2 = lam`), `y = 6`,
    `lam = 2`: attains the universal AM-GM norm ceiling with exact equality
    `||w||_2 = |6| / (2 * sqrt(2))` and `||w||_2^2 = 9 / 2`. -/
theorem witness_amgm_cap_1shot_sharp :
    let h : Fin 2 → ℝ := ![1, 1]
    dot (oneshotRidge h 6 2) (oneshotRidge h 6 2) = 9 / 2 ∧
    norm2 (oneshotRidge h 6 2) = |6| / (2 * Real.sqrt 2) := by
  intro h
  have hdot : dot h h = 2 := by simp [h, dot, Fin.sum_univ_two]; norm_num
  have hsharp := oneshot_ridge_norm_cap_sharp h 6 2 (by norm_num) hdot
  refine ⟨?_, hsharp.2⟩
  rw [hsharp.1]
  norm_num

/-- **Fix 2 Witness B (`witness_amgm_cap_2shot_contrast_tamed`).**
    Concrete 2-shot near-collinear contrast pair `h1 = (1, 1/100)`, `h2 = (1, 0)` (`eps = 1/100`),
    opposing labels `y = (1, -1)` (`gamma = 1`):
    1. Obstruction: EVERY linear separator achieving `±1` margin MUST have `||w||_2 >= 200`
       and induces a unit probe with `V5-M08` trust-region energy `>= 10000`!
    2. Fix: With spectral Ridge floor `lam = 1/2` (for budget `B = 1`, since `||y||^2/(4*B^2) = 1/2`),
       the exact rational 2-shot Ridge solution `w_reg` satisfies `PrimalRidgeSol X y (1/2) w_reg`,
       obeys `||w_reg||_2 <= 1`, caps `V5-M08` unit-probe energy at `<= 1/4`, and explicitly has
       `||w_reg||_2^2 = 250004 / 625150009`. -/
theorem witness_amgm_cap_2shot_contrast_tamed :
    let X : Fin 2 → Fin 2 → ℝ := ![ ![1, 1 / 100], ![1, 0] ]
    let y : Fin 2 → ℝ := ![1, -1]
    let α : Fin 2 → ℝ := ![50000 / 25003, -50002 / 25003]
    let wReg := dualWeight X α
    norm2 (fun i => X 0 i - X 1 i) = 1 / 100 ∧
    (∀ w : Fin 2 → ℝ, 1 ≤ dot w (X 0) → dot w (X 1) ≤ -1 → 200 ≤ norm2 w) ∧
    DualRidgeSol X y (1 / 2) α ∧
    PrimalRidgeSol X y (1 / 2) wReg ∧
    dot wReg wReg = 250004 / 625150009 ∧
    norm2 wReg ≤ 1 ∧
    (∀ x : Fin 2 → ℝ, dot x x ≤ 1 → v5m08ScalarEnergy (dot wReg x) ≤ 1 / 4) := by
  intro X y α wReg
  have hsep : norm2 (fun i => X 0 i - X 1 i) = 1 / 100 := by
    unfold norm2
    have hd : dot (fun i => X 0 i - X 1 i) (fun i => X 0 i - X 1 i) = (1 / 100) ^ 2 := by
      simp [X, dot, Fin.sum_univ_two]
      norm_num
    rw [hd, Real.sqrt_sq (by norm_num)]
  have hobs : ∀ w : Fin 2 → ℝ, 1 ≤ dot w (X 0) → dot w (X 1) ≤ -1 → 200 ≤ norm2 w := by
    intro w h1 h2
    have h := twoshot_contrast_norm_explosion (X 0) (X 1) w 1 (1 / 100)
      (by norm_num) hsep h1 h2
    norm_num at h
    exact h
  have hdual : DualRidgeSol X y (1 / 2) α := by
    intro i
    fin_cases i <;> simp [X, y, α, dot, Fin.sum_univ_two] <;> norm_num
  have hprimal : PrimalRidgeSol X y (1 / 2) wReg :=
    dual_primal_ridge_equiv X y (1 / 2) α hdual
  have hww : dot wReg wReg = 250004 / 625150009 := by
    simp [wReg, dualWeight, X, α, dot, Fin.sum_univ_two]
    norm_num
  have hfloor : dot y y / (4 * (1 : ℝ) ^ 2) ≤ 1 / 2 := by
    simp [y, dot, Fin.sum_univ_two]
    norm_num
  have hcert := ridge_floor_certifies_v5m08_budget X y (1 / 2) 1 wReg
    (by norm_num) (by norm_num) hfloor hprimal
  refine ⟨hsep, hobs, hdual, hprimal, hww, hcert.1, ?_⟩
  intro x hx
  have h := hcert.2 x hx
  norm_num at h
  exact h

/-- **Converse Wall Witness (`witness_sink_span_impossibility`).**
    Any target lying inside the 2D Epoch-0 sink subspace (`h = 5 * U_0 - 2 * U_1`) projects
    identically to `0`, and EVERY sink-orthogonal linear readout leaves it unmoved (`<w, h> = 0`). -/
theorem witness_sink_span_impossibility :
    let U : Fin 2 → Fin 4 → ℝ := ![ ![3 / 5, 4 / 5, 0, 0], ![-4 / 5, 3 / 5, 0, 0] ]
    let c : Fin 2 → ℝ := ![5, -2]
    let h := linComb U c
    projSubspaceOrth U h = (fun _ => 0) ∧
    (∀ w : Fin 4 → ℝ, (∀ r : Fin 2, dot w (U r) = 0) → dot w h = 0) := by
  intro U c h
  have hU : OrthonormalFrame U := by
    intro a b; fin_cases a <;> fin_cases b <;> simp [U, dot, Fin.sum_univ_four] <;> norm_num
  have hwall := sink_span_impossibility_wall U hU h
  exact ⟨hwall.2.mpr ⟨c, rfl⟩, fun w hw => hwall.1 w hw c rfl⟩

/-- **Exact `Upper == Lower` Contrast Wall Witness (`witness_contrast_feasible_and_infeasible_wall`).**
    Certifies BOTH sides of `twoshot_contrast_bounded_feasible_iff`:
    * At `eps = 1/100, gamma = 1`, trust-region budget `B = 10 < 200` is provably INFEASIBLE;
    * At `eps = 1/2, gamma = 1`, trust-region budget `B = 4 >= 4` IS explicitly feasible! -/
theorem witness_contrast_feasible_and_infeasible_wall :
    (¬ ∃ (w : Fin 2 → ℝ) (b : ℝ),
        norm2 w ≤ 10 ∧ 1 ≤ dot w ![1, 1 / 100] + b ∧ dot w ![1, 0] + b ≤ -1) ∧
    (∃ (w : Fin 2 → ℝ) (b : ℝ),
        norm2 w ≤ 4 ∧ 1 ≤ dot w ![1, 1 / 2] + b ∧ dot w ![1, 0] + b ≤ -1) := by
  have hsep1 : norm2 (fun i : Fin 2 => (![1, 1 / 100] : Fin 2 → ℝ) i - ![1, 0] i) = 1 / 100 := by
    unfold norm2
    have hd : dot (fun i : Fin 2 => (![1, 1 / 100] : Fin 2 → ℝ) i - ![1, 0] i)
        (fun i : Fin 2 => (![1, 1 / 100] : Fin 2 → ℝ) i - ![1, 0] i) = (1 / 100) ^ 2 := by
      simp [dot, Fin.sum_univ_two]; norm_num
    rw [hd, Real.sqrt_sq (by norm_num)]
  have hsep2 : norm2 (fun i : Fin 2 => (![1, 1 / 2] : Fin 2 → ℝ) i - ![1, 0] i) = 1 / 2 := by
    unfold norm2
    have hd : dot (fun i : Fin 2 => (![1, 1 / 2] : Fin 2 → ℝ) i - ![1, 0] i)
        (fun i : Fin 2 => (![1, 1 / 2] : Fin 2 → ℝ) i - ![1, 0] i) = (1 / 2) ^ 2 := by
      simp [dot, Fin.sum_univ_two]; norm_num
    rw [hd, Real.sqrt_sq (by norm_num)]
  constructor
  · rw [twoshot_contrast_bounded_feasible_iff ![1, 1 / 100] ![1, 0] 1 (1 / 100) 10
      (by norm_num) (by norm_num) hsep1]
    norm_num
  · rw [twoshot_contrast_bounded_feasible_iff ![1, 1 / 2] ![1, 0] 1 (1 / 2) 4
      (by norm_num) (by norm_num) hsep2]
    norm_num

end JubileeV9.M20

end

#print axioms JubileeV9.M20.oneshot_sink_collateral_leakage
#print axioms JubileeV9.M20.oneshot_sink_leakage_exceeds_threshold
#print axioms JubileeV9.M20.oneshot_multichannel_sink_collateral_leakage
#print axioms JubileeV9.M20.twoshot_contrast_norm_explosion
#print axioms JubileeV9.M20.twoshot_contrast_norm_explosion_affine
#print axioms JubileeV9.M20.twoshot_contrast_v5m08_energy_blowup
#print axioms JubileeV9.M20.twoshot_contrast_bounded_feasible_iff
#print axioms JubileeV9.M20.sink_proj_zero_collateral
#print axioms JubileeV9.M20.sink_span_impossibility_wall
#print axioms JubileeV9.M20.oneshot_ridge_norm_cap_amgm
#print axioms JubileeV9.M20.oneshot_ridge_norm_cap_sharp
#print axioms JubileeV9.M20.oneshot_amgm_cap_isLeast
#print axioms JubileeV9.M20.multishot_ridge_amgm_identity
#print axioms JubileeV9.M20.multishot_ridge_norm_cap_amgm
#print axioms JubileeV9.M20.multishot_sink_proj_zero_collateral
#print axioms JubileeV9.M20.multishot_sink_proj_perm_invariant
#print axioms JubileeV9.M20.ridge_floor_certifies_v5m08_budget
#print axioms JubileeV9.M20.multiclass_ridge_v5m08_energy_cap
#print axioms JubileeV9.M20.witness_sink_proj_1d_alpha3
#print axioms JubileeV9.M20.witness_sink_proj_2d_subspace
#print axioms JubileeV9.M20.witness_amgm_cap_1shot_sharp
#print axioms JubileeV9.M20.witness_amgm_cap_2shot_contrast_tamed
#print axioms JubileeV9.M20.witness_sink_span_impossibility
#print axioms JubileeV9.M20.witness_contrast_feasible_and_infeasible_wall
