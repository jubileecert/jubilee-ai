import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic

/-!
# V6-M25 (Claude 13/18, Wall 5) — Exact Analytic-Gaussian Profile & μ-GDP AUROC Frontier

Stage-2 miner. Standalone: imports only Mathlib and re-uses no Jubilee or Stage-1 module.
It builds on, but does not re-prove, the Stage-1 Wall 5 scouts:
* Track-A `W5.auc_sharp` / `W5.attain` already prove the generic `(ε,δ)` ceiling
  `1 − (1−δ)²/(1+e^ε)` in the *pairwise-ranking* form with a 4-atom witness;
* Claude `V6C05.auroc_ceiling_isGreatest` already proves the *pure-ε* ROC-chain ceiling.

New here (all fully proved, standard axioms only — see `#print axioms` at the end):

§0 The standard normal law, concretely: `phi t = e^{−t²/2}/√(2π)`, `Phi x = 1/2 + ∫₀ˣ phi`
   (FTC derivative, strict monotonicity, `Phi 0 = 1/2`).

§1 Exact analytic-Gaussian (Balle–Wang) profile
   `deltaAG ε μ = Phi(μ/2 − ε/μ) − e^ε · Phi(−μ/2 − ε/μ)`:
   * `phi_shift` — the likelihood-ratio identity `e^ε φ(−μ/2−ε/μ) = φ(μ/2−ε/μ)`;
   * `hasDerivAt_deltaAG` — **exact derivative** `∂_μ deltaAG ε μ = φ(μ/2 − ε/μ) > 0`
     (the two chain-rule terms collapse to a single Gaussian density);
   * `deltaAG_strictMonoOn` — strictly increasing in μ on `(0,∞)`, for every ε.

§2 Bisection is exact (`Upper == Lower`):
   * `bisect_bracket`, `bisect_exact` — for any `f` strictly monotone on `[lo,hi]` the bisection
     lower endpoint is admissible, EVERY admissible point lies strictly below the upper endpoint,
     and the bracket width is exactly `(hi − lo)/2ⁿ`;
   * `ag_bisect_exact`, `ag_root_unique` — instantiated on the Gaussian profile;
   * `bisect_needs_mono` — countermodel: without monotonicity one bisection step discards an
     admissible point above the returned bracket;
   * `witness_bisect_sq` — nondegenerate realizability (3 steps on `x²`, target 2).

§3 μ-GDP AUROC frontier (`AUROC_GDP(μ) := Phi(μ/√2)`):
   * `Phi_upper`, `Phi_lower` — certified polynomial envelopes of `Phi` on `[0,∞)`;
   * `gdp_auroc_upper` — `μ ≤ 0.26806 ⇒ Phi(μ/√2) ≤ 0.5752 < 0.62`;
   * `gdp_auroc_lower` — `μ ≥ 0.26805 ⇒ Phi(μ/√2) ≥ 0.5751` (the 4-digit window is two-sided);
   * `gdp_killbar_converse` — `μ ≥ 0.44 ⇒ Phi(μ/√2) > 0.62` (the kill bar is not vacuous).

§4 Tight 4-point `(ε,δ)` witness in THRESHOLD-ROC form (new seam to the Stage-1 pairwise form):
   * `fourAtom_hs_pq`, `fourAtom_hs_qp` — the 4-atom pair has hockey-stick exactly `δ` both ways;
   * `fourAtom_chain_feasible` — its threshold-ROC chain satisfies both DP event constraints;
   * `fourAtom_chain_area` — trapezoid area `= 1 − (1−δ)²/(1+E)` (matches the Stage-1 ceiling);
   * `frontier_gap` — at the production point `(ε,δ) = (1, 10⁻⁵)` the generic `(ε,δ)`
     guarantee admits AUROC `> 0.7310 > 0.62`, while the Gaussian veil at `μ ≤ 0.26806` is
     `≤ 0.5752`: Gaussian SHAPE (μ-GDP accounting) is necessary for the 0.62 kill bar.

Honest scope: that `Phi(μ/√2)` is the AUROC of the Gaussian-shift ROC (Dong–Roth–Su 2019),
that `deltaAG` is the hockey-stick of `N(μ,1)` vs `N(0,1)` (Balle–Wang 2018), and that
`∫_{−∞}^0 phi = 1/2` are cited facts; `verify.py` checks them numerically `[EMPIRICAL CPU]`.
-/

set_option autoImplicit false

noncomputable section

namespace V6M25

open Real Set MeasureTheory

/-! ## §0 Standard normal density and CDF -/

/-- `√(2π)`. -/
def s2pi : ℝ := Real.sqrt (2 * π)

theorem s2pi_pos : 0 < s2pi := Real.sqrt_pos.mpr (by positivity)

/-- Standard normal density. -/
def phi (t : ℝ) : ℝ := Real.exp (-(t ^ 2) / 2) / s2pi

/-- Standard normal CDF, normalised at the origin: `Phi x = 1/2 + ∫₀ˣ phi`. -/
def Phi (x : ℝ) : ℝ := 1 / 2 + ∫ t in (0 : ℝ)..x, phi t

theorem phi_pos (t : ℝ) : 0 < phi t := div_pos (Real.exp_pos _) s2pi_pos

theorem continuous_phi : Continuous phi := by
  unfold phi
  fun_prop

theorem hasDerivAt_Phi (x : ℝ) : HasDerivAt Phi (phi x) x := by
  have h := intervalIntegral.integral_hasDerivAt_right (f := phi) (a := 0) (b := x)
    (continuous_phi.intervalIntegrable 0 x)
    (continuous_phi.stronglyMeasurableAtFilter volume _) continuous_phi.continuousAt
  exact h.const_add (1 / 2)

theorem Phi_zero : Phi 0 = 1 / 2 := by simp [Phi]

theorem Phi_strictMono : StrictMono Phi :=
  strictMono_of_deriv_pos fun x => by rw [(hasDerivAt_Phi x).deriv]; exact phi_pos x

/-! ## §1 The analytic-Gaussian profile and its exact derivative -/

/-- Balle–Wang hockey-stick profile of the Gaussian mechanism with `μ = Δ/σ`. -/
def deltaAG (ε μ : ℝ) : ℝ := Phi (μ / 2 - ε / μ) - Real.exp ε * Phi (-(μ / 2) - ε / μ)

/-- Likelihood-ratio identity: `e^ε φ(−μ/2 − ε/μ) = φ(μ/2 − ε/μ)`. -/
theorem phi_shift (ε : ℝ) {μ : ℝ} (hμ : μ ≠ 0) :
    Real.exp ε * phi (-(μ / 2) - ε / μ) = phi (μ / 2 - ε / μ) := by
  unfold phi
  rw [← mul_div_assoc, ← Real.exp_add]
  have e : ε + -((-(μ / 2) - ε / μ) ^ 2) / 2 = -((μ / 2 - ε / μ) ^ 2) / 2 := by
    field_simp
    ring
  rw [e]

theorem hasDerivAt_inner_plus (ε : ℝ) {μ : ℝ} (hμ : μ ≠ 0) :
    HasDerivAt (fun m => m / 2 - ε / m) (1 / 2 + ε / μ ^ 2) μ := by
  have h := ((hasDerivAt_id μ).div_const 2).sub ((hasDerivAt_inv hμ).const_mul ε)
  convert h using 1
  · funext m
    simp [div_eq_mul_inv]
  · ring

theorem hasDerivAt_inner_minus (ε : ℝ) {μ : ℝ} (hμ : μ ≠ 0) :
    HasDerivAt (fun m => -(m / 2) - ε / m) (-(1 / 2) + ε / μ ^ 2) μ := by
  have h := ((hasDerivAt_id μ).div_const 2).neg.sub ((hasDerivAt_inv hμ).const_mul ε)
  convert h using 1
  · funext m
    simp [div_eq_mul_inv]
  · ring

/-- **Exact profile derivative:** `∂_μ deltaAG ε μ = φ(μ/2 − ε/μ)`. -/
theorem hasDerivAt_deltaAG (ε : ℝ) {μ : ℝ} (hμ : μ ≠ 0) :
    HasDerivAt (deltaAG ε) (phi (μ / 2 - ε / μ)) μ := by
  have hA := HasDerivAt.comp (h₂ := Phi) (h := fun m => m / 2 - ε / m) μ
    (hasDerivAt_Phi (μ / 2 - ε / μ)) (hasDerivAt_inner_plus ε hμ)
  have hB0 := HasDerivAt.comp (h₂ := Phi) (h := fun m => -(m / 2) - ε / m) μ
    (hasDerivAt_Phi (-(μ / 2) - ε / μ)) (hasDerivAt_inner_minus ε hμ)
  have h := hA.sub (hB0.const_mul (Real.exp ε))
  have k := phi_shift ε hμ
  have e : phi (μ / 2 - ε / μ) * (1 / 2 + ε / μ ^ 2) -
      Real.exp ε * (phi (-(μ / 2) - ε / μ) * (-(1 / 2) + ε / μ ^ 2)) = phi (μ / 2 - ε / μ) := by
    linear_combination (-(-(1 / 2) + ε / μ ^ 2)) * k
  have hfun : deltaAG ε = fun x => (Phi ∘ fun m => m / 2 - ε / m) x -
      Real.exp ε * (Phi ∘ fun m => -(m / 2) - ε / m) x := by
    funext x
    simp only [deltaAG, Function.comp_apply]
  rw [hfun, ← e]
  exact h

theorem deriv_deltaAG (ε : ℝ) {μ : ℝ} (hμ : μ ≠ 0) :
    deriv (deltaAG ε) μ = phi (μ / 2 - ε / μ) :=
  (hasDerivAt_deltaAG ε hμ).deriv

/-- **Strict monotonicity in μ** of the exact analytic-Gaussian profile, for every ε. -/
theorem deltaAG_strictMonoOn (ε : ℝ) : StrictMonoOn (deltaAG ε) (Ioi 0) := by
  apply strictMonoOn_of_deriv_pos (convex_Ioi 0)
  · intro x hx
    exact (hasDerivAt_deltaAG ε (ne_of_gt hx)).continuousAt.continuousWithinAt
  · intro x hx
    rw [interior_Ioi] at hx
    rw [deriv_deltaAG ε (ne_of_gt hx)]
    exact phi_pos _

/-- Realizability: at `ε = 0` the profile is `Phi(μ/2) − Phi(−μ/2) > 0`. -/
theorem deltaAG_eps_zero_pos {μ : ℝ} (hμ : 0 < μ) : 0 < deltaAG 0 μ := by
  have h : Phi (-(μ / 2)) < Phi (μ / 2) := Phi_strictMono (by linarith)
  simp only [deltaAG, zero_div, sub_zero, Real.exp_zero, one_mul]
  linarith

/-! ## §2 Exact bisection (`Upper == Lower`) -/

/-- One bisection step for the admissible set `{μ | f μ ≤ t}`. -/
def bstep (f : ℝ → ℝ) (t : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  if f ((p.1 + p.2) / 2) ≤ t then ((p.1 + p.2) / 2, p.2) else (p.1, (p.1 + p.2) / 2)

/-- Bracket invariant: lower end admissible, upper end inadmissible, inside `[lo,hi]`. -/
def Bracket (f : ℝ → ℝ) (t lo hi : ℝ) (p : ℝ × ℝ) : Prop :=
  lo ≤ p.1 ∧ p.1 ≤ p.2 ∧ p.2 ≤ hi ∧ f p.1 ≤ t ∧ t < f p.2

theorem bstep_bracket {f : ℝ → ℝ} {t lo hi : ℝ} {p : ℝ × ℝ} (h : Bracket f t lo hi p) :
    Bracket f t lo hi (bstep f t p) ∧ (bstep f t p).2 - (bstep f t p).1 = (p.2 - p.1) / 2 := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  unfold bstep
  split_ifs with hm
  · exact ⟨⟨by linarith, by linarith, h3, hm, h5⟩, by ring⟩
  · exact ⟨⟨h1, by linarith, by linarith, h4, not_le.mp hm⟩, by ring⟩

theorem bisect_bracket {f : ℝ → ℝ} {t lo hi : ℝ} (h0 : Bracket f t lo hi (lo, hi)) :
    ∀ n : ℕ, Bracket f t lo hi ((bstep f t)^[n] (lo, hi)) ∧
      ((bstep f t)^[n] (lo, hi)).2 - ((bstep f t)^[n] (lo, hi)).1 = (hi - lo) / 2 ^ n
  | 0 => by simpa using h0
  | n + 1 => by
    obtain ⟨hb, hw⟩ := bisect_bracket h0 n
    obtain ⟨hb', hw'⟩ := bstep_bracket hb
    rw [Function.iterate_succ_apply']
    refine ⟨hb', ?_⟩
    rw [hw', hw, pow_succ, div_div]

/-- **Bisection is exact (`Upper == Lower`).** For `f` strictly monotone on `[lo,hi]`, after `n`
steps the lower end is admissible, every admissible point of `[lo,hi]` is strictly below the
upper end, and the gap is exactly `(hi − lo)/2ⁿ`. -/
theorem bisect_exact {f : ℝ → ℝ} {t lo hi : ℝ} (hmono : StrictMonoOn f (Icc lo hi))
    (h0 : Bracket f t lo hi (lo, hi)) (n : ℕ) :
    f ((bstep f t)^[n] (lo, hi)).1 ≤ t ∧
    (∀ μ ∈ Icc lo hi, f μ ≤ t → μ < ((bstep f t)^[n] (lo, hi)).2) ∧
    ((bstep f t)^[n] (lo, hi)).2 - ((bstep f t)^[n] (lo, hi)).1 = (hi - lo) / 2 ^ n := by
  obtain ⟨⟨h1, h2, h3, h4, h5⟩, hw⟩ := bisect_bracket h0 n
  refine ⟨h4, fun μ hμ hfμ => ?_, hw⟩
  by_contra hc
  have hle : ((bstep f t)^[n] (lo, hi)).2 ≤ μ := not_lt.mp hc
  have hmem : ((bstep f t)^[n] (lo, hi)).2 ∈ Icc lo hi := ⟨by linarith, h3⟩
  have := hmono.monotoneOn hmem hμ hle
  linarith

/-- The Gaussian profile, calibrated by bisection on any positive bracket, is exact. -/
theorem ag_bisect_exact (ε t : ℝ) {lo hi : ℝ} (hlo : 0 < lo)
    (h0 : Bracket (deltaAG ε) t lo hi (lo, hi)) (n : ℕ) :
    deltaAG ε ((bstep (deltaAG ε) t)^[n] (lo, hi)).1 ≤ t ∧
    (∀ μ ∈ Icc lo hi, deltaAG ε μ ≤ t → μ < ((bstep (deltaAG ε) t)^[n] (lo, hi)).2) ∧
    ((bstep (deltaAG ε) t)^[n] (lo, hi)).2 - ((bstep (deltaAG ε) t)^[n] (lo, hi)).1
      = (hi - lo) / 2 ^ n :=
  bisect_exact ((deltaAG_strictMonoOn ε).mono fun _ hx => lt_of_lt_of_le hlo hx.1) h0 n

/-- The calibration root is unique: at most one `μ > 0` has `deltaAG ε μ = δ`. -/
theorem ag_root_unique (ε δ : ℝ) {μ₁ μ₂ : ℝ} (h1 : 0 < μ₁) (h2 : 0 < μ₂)
    (e1 : deltaAG ε μ₁ = δ) (e2 : deltaAG ε μ₂ = δ) : μ₁ = μ₂ :=
  (deltaAG_strictMonoOn ε).injOn h1 h2 (e1.trans e2.symm)

/-- Non-monotone countermodel function. -/
def badF (x : ℝ) : ℝ := if x = 9 / 10 then 0 else x

/-- **Countermodel:** without monotonicity one bisection step returns `(0, 1/2)` although
`9/10 > 1/2` is admissible — bisection exactness genuinely needs `deltaAG_strictMonoOn`. -/
theorem bisect_needs_mono :
    badF 0 ≤ 0 ∧ 0 < badF 1 ∧ bstep badF 0 (0, 1) = (0, 1 / 2) ∧ badF (9 / 10) ≤ 0 ∧
      (1 : ℝ) / 2 < 9 / 10 := by
  refine ⟨by norm_num [badF], by norm_num [badF], ?_, by norm_num [badF], by norm_num⟩
  unfold bstep badF
  norm_num

/-- Realizability: three exact steps on `x ↦ x²` with target 2 give `[11/8, 3/2] ∋ √2`. -/
theorem witness_bisect_sq :
    (bstep (fun x : ℝ => x ^ 2) 2)^[3] (1, 2) = (11 / 8, 3 / 2) ∧
    (11 / 8 : ℝ) ^ 2 ≤ 2 ∧ (2 : ℝ) < (3 / 2) ^ 2 := by
  refine ⟨?_, by norm_num, by norm_num⟩
  simp only [Function.iterate_succ, Function.iterate_zero, Function.comp_apply, id_eq]
  unfold bstep
  norm_num

/-! ## §3 μ-GDP AUROC frontier: certified envelopes of `Phi` -/

theorem exp_neg_le_quad {u : ℝ} (hu : 0 ≤ u) : Real.exp (-u) ≤ 1 - u + u ^ 2 / 2 := by
  have h1 := Real.quadratic_le_exp_of_nonneg hu
  have e : Real.exp (-u) * Real.exp u = 1 := by rw [← Real.exp_add]; simp
  have h2 : Real.exp (-u) * (1 + u + u ^ 2 / 2) ≤ 1 := by
    have h3 := mul_le_mul_of_nonneg_left h1 (Real.exp_pos (-u)).le
    rw [e] at h3
    exact h3
  have hX : 1 ≤ (1 - u + u ^ 2 / 2) * (1 + u + u ^ 2 / 2) := by nlinarith [sq_nonneg (u ^ 2)]
  have hXpos : 0 ≤ 1 - u + u ^ 2 / 2 := by nlinarith [sq_nonneg (u - 1)]
  calc Real.exp (-u) ≤ Real.exp (-u) * ((1 - u + u ^ 2 / 2) * (1 + u + u ^ 2 / 2)) :=
        le_mul_of_one_le_right (Real.exp_pos _).le hX
    _ = (1 - u + u ^ 2 / 2) * (Real.exp (-u) * (1 + u + u ^ 2 / 2)) := by ring
    _ ≤ (1 - u + u ^ 2 / 2) * 1 := mul_le_mul_of_nonneg_left h2 hXpos
    _ = 1 - u + u ^ 2 / 2 := mul_one _

/-- Derivative comparison on `[0, ∞)`. -/
theorem deriv_compare {F G F' G' : ℝ → ℝ} (hF : ∀ y, HasDerivAt F (F' y) y)
    (hG : ∀ y, HasDerivAt G (G' y) y) (h : ∀ y, 0 < y → G' y ≤ F' y) {x : ℝ} (hx : 0 ≤ x) :
    G x - G 0 ≤ F x - F 0 := by
  have hH : ∀ y, HasDerivAt (fun z => F z - G z) (F' y - G' y) y := fun y => (hF y).sub (hG y)
  have mono : MonotoneOn (fun z => F z - G z) (Ici 0) := by
    apply monotoneOn_of_deriv_nonneg (convex_Ici 0)
    · exact fun y _ => (hH y).continuousAt.continuousWithinAt
    · exact fun y _ => (hH y).differentiableAt.differentiableWithinAt
    · intro y hy
      rw [interior_Ici] at hy
      rw [(hH y).deriv]
      exact sub_nonneg.mpr (h y hy)
  have := mono (Set.mem_Ici.mpr (le_refl 0)) (Set.mem_Ici.mpr hx) hx
  simp only at this
  linarith

/-- Upper envelope: `Phi x ≤ 1/2 + (x − x³/6 + x⁵/40)/√(2π)` for `x ≥ 0`. -/
theorem Phi_upper {x : ℝ} (hx : 0 ≤ x) :
    Phi x ≤ 1 / 2 + (x - x ^ 3 / 6 + x ^ 5 / 40) / s2pi := by
  have hF : ∀ y, HasDerivAt (fun y => (y - y ^ 3 / 6 + y ^ 5 / 40) / s2pi)
      ((1 - y ^ 2 / 2 + y ^ 4 / 8) / s2pi) y := by
    intro y
    have h := (((hasDerivAt_id y).sub ((hasDerivAt_pow 3 y).div_const 6)).add
      ((hasDerivAt_pow 5 y).div_const 40)).div_const s2pi
    convert h using 1
    norm_num
    ring
  have hle : ∀ y, 0 < y → phi y ≤ (1 - y ^ 2 / 2 + y ^ 4 / 8) / s2pi := by
    intro y _
    unfold phi
    apply (div_le_div_iff_of_pos_right s2pi_pos).mpr
    have hq := exp_neg_le_quad (u := y ^ 2 / 2) (by positivity)
    rw [show -(y ^ 2) / 2 = -(y ^ 2 / 2) by ring]
    linarith [show (1 : ℝ) - y ^ 2 / 2 + (y ^ 2 / 2) ^ 2 / 2 = 1 - y ^ 2 / 2 + y ^ 4 / 8 by ring]
  have key := deriv_compare hF hasDerivAt_Phi hle hx
  rw [Phi_zero] at key
  have h0 : ((0 : ℝ) - 0 ^ 3 / 6 + 0 ^ 5 / 40) / s2pi = 0 := by norm_num
  linarith

/-- Lower envelope: `Phi x ≥ 1/2 + (x − x³/6)/√(2π)` for `x ≥ 0`. -/
theorem Phi_lower {x : ℝ} (hx : 0 ≤ x) :
    1 / 2 + (x - x ^ 3 / 6) / s2pi ≤ Phi x := by
  have hG : ∀ y, HasDerivAt (fun y => (y - y ^ 3 / 6) / s2pi) ((1 - y ^ 2 / 2) / s2pi) y := by
    intro y
    have h := ((hasDerivAt_id y).sub ((hasDerivAt_pow 3 y).div_const 6)).div_const s2pi
    convert h using 1
    norm_num
    ring
  have hle : ∀ y, 0 < y → (1 - y ^ 2 / 2) / s2pi ≤ phi y := by
    intro y _
    unfold phi
    apply (div_le_div_iff_of_pos_right s2pi_pos).mpr
    have := Real.add_one_le_exp (-(y ^ 2 / 2))
    rw [show -(y ^ 2) / 2 = -(y ^ 2 / 2) by ring]
    linarith
  have key := deriv_compare hasDerivAt_Phi hG hle hx
  rw [Phi_zero] at key
  have h0 : ((0 : ℝ) - 0 ^ 3 / 6) / s2pi = 0 := by norm_num
  linarith

theorem s2pi_ge : (25066 : ℝ) / 10000 ≤ s2pi := by
  have hpi := Real.pi_gt_d6
  norm_num at hpi
  calc (25066 : ℝ) / 10000 = Real.sqrt ((25066 / 10000) ^ 2) := (Real.sqrt_sq (by norm_num)).symm
    _ ≤ s2pi := Real.sqrt_le_sqrt (by nlinarith)

theorem s2pi_le : s2pi ≤ (25067 : ℝ) / 10000 := by
  have hpi := Real.pi_lt_d6
  norm_num at hpi
  calc s2pi ≤ Real.sqrt ((25067 / 10000) ^ 2) := Real.sqrt_le_sqrt (by nlinarith)
    _ = (25067 : ℝ) / 10000 := Real.sqrt_sq (by norm_num)

theorem sqrt2_ge : (141421 : ℝ) / 100000 ≤ Real.sqrt 2 :=
  calc (141421 : ℝ) / 100000 = Real.sqrt ((141421 / 100000) ^ 2) :=
        (Real.sqrt_sq (by norm_num)).symm
    _ ≤ Real.sqrt 2 := Real.sqrt_le_sqrt (by norm_num)

theorem sqrt2_le : Real.sqrt 2 ≤ (141422 : ℝ) / 100000 :=
  calc Real.sqrt 2 ≤ Real.sqrt ((141422 / 100000) ^ 2) := Real.sqrt_le_sqrt (by norm_num)
    _ = (141422 : ℝ) / 100000 := Real.sqrt_sq (by norm_num)

theorem div_s2pi_le {p : ℝ} (hp : 0 ≤ p) : p / s2pi ≤ p / (25066 / 10000) := by
  rw [div_le_div_iff₀ s2pi_pos (by norm_num)]
  exact mul_le_mul_of_nonneg_left s2pi_ge hp

theorem div_s2pi_ge {p : ℝ} (hp : 0 ≤ p) : p / (25067 / 10000) ≤ p / s2pi := by
  rw [div_le_div_iff₀ (by norm_num) s2pi_pos]
  exact mul_le_mul_of_nonneg_left s2pi_le hp

/-- **μ-GDP AUROC ceiling (upper):** `μ ≤ 0.26806 ⇒ Phi(μ/√2) ≤ 0.5752 < 0.62`. -/
theorem gdp_auroc_upper {μ : ℝ} (h : μ ≤ 13403 / 50000) :
    Phi (μ / Real.sqrt 2) ≤ 5752 / 10000 ∧ (5752 : ℝ) / 10000 < 62 / 100 := by
  have hs := sqrt2_ge
  have hx : μ / Real.sqrt 2 ≤ 3791 / 20000 := by
    rw [div_le_iff₀ (by positivity)]
    nlinarith
  have hm := Phi_strictMono.monotone hx
  have hu := Phi_upper (x := 3791 / 20000) (by norm_num)
  have hd := div_s2pi_le (p := 3791 / 20000 - (3791 / 20000 : ℝ) ^ 3 / 6 +
    (3791 / 20000) ^ 5 / 40) (by norm_num)
  have hn : (1 : ℝ) / 2 + (3791 / 20000 - (3791 / 20000 : ℝ) ^ 3 / 6 +
      (3791 / 20000) ^ 5 / 40) / (25066 / 10000) ≤ 5752 / 10000 := by norm_num
  exact ⟨by linarith, by norm_num⟩

/-- **μ-GDP AUROC (lower):** `μ ≥ 0.26805 ⇒ Phi(μ/√2) ≥ 0.5751` — the window is two-sided. -/
theorem gdp_auroc_lower {μ : ℝ} (h : 26805 / 100000 ≤ μ) :
    5751 / 10000 ≤ Phi (μ / Real.sqrt 2) := by
  have hs := sqrt2_le
  have hx : 18953 / 100000 ≤ μ / Real.sqrt 2 := by
    rw [le_div_iff₀ (by positivity)]
    nlinarith
  have hm := Phi_strictMono.monotone hx
  have hl := Phi_lower (x := 18953 / 100000) (by norm_num)
  have hd := div_s2pi_ge (p := 18953 / 100000 - (18953 / 100000 : ℝ) ^ 3 / 6) (by norm_num)
  have hn : (5751 : ℝ) / 10000 ≤
      1 / 2 + (18953 / 100000 - (18953 / 100000 : ℝ) ^ 3 / 6) / (25067 / 10000) := by norm_num
  linarith

/-- The certified 4-digit window at the Stage-1 calibration `μ* ≈ 0.268051`. -/
theorem gdp_auroc_window {μ : ℝ} (h1 : 26805 / 100000 ≤ μ) (h2 : μ ≤ 13403 / 50000) :
    5751 / 10000 ≤ Phi (μ / Real.sqrt 2) ∧ Phi (μ / Real.sqrt 2) ≤ 5752 / 10000 ∧
      (5752 : ℝ) / 10000 < 62 / 100 :=
  ⟨gdp_auroc_lower h1, (gdp_auroc_upper h2).1, (gdp_auroc_upper h2).2⟩

/-- **Kill-bar converse:** `μ ≥ 0.44 ⇒ Phi(μ/√2) > 0.62`; the bar binds strictly inside
`(0.26806, 0.44)`, so the 0.62 certificate is a real constraint on the budget. -/
theorem gdp_killbar_converse {μ : ℝ} (h : 44 / 100 ≤ μ) :
    62 / 100 < Phi (μ / Real.sqrt 2) := by
  have hs := sqrt2_le
  have hx : 3111 / 10000 ≤ μ / Real.sqrt 2 := by
    rw [le_div_iff₀ (by positivity)]
    nlinarith
  have hm := Phi_strictMono.monotone hx
  have hl := Phi_lower (x := 3111 / 10000) (by norm_num)
  have hd := div_s2pi_ge (p := 3111 / 10000 - (3111 / 10000 : ℝ) ^ 3 / 6) (by norm_num)
  have hn : (62 : ℝ) / 100 <
      1 / 2 + (3111 / 10000 - (3111 / 10000 : ℝ) ^ 3 / 6) / (25067 / 10000) := by norm_num
  linarith

/-! ## §4 Tight 4-point `(ε,δ)` witness in threshold-ROC form, and the frontier gap -/

/-- Hockey-stick divergence of two finite laws. -/
def hs {ι : Type} [Fintype ι] (E : ℝ) (P Q : ι → ℝ) : ℝ := ∑ i, max 0 (P i - E * Q i)

/-- Kink mass `a = (1 − δ)/(1 + E)`. -/
def kink (E d : ℝ) : ℝ := (1 - d) / (1 + E)

/-- The 4-atom member law (atoms in decreasing likelihood-ratio order). -/
def fourP (E d : ℝ) : Fin 4 → ℝ := ![d, E * kink E d, kink E d, 0]

/-- The 4-atom non-member law. -/
def fourQ (E d : ℝ) : Fin 4 → ℝ := ![0, kink E d, E * kink E d, d]

theorem kink_nonneg {E d : ℝ} (hE : 1 ≤ E) (hd1 : d ≤ 1) : 0 ≤ kink E d :=
  div_nonneg (by linarith) (by linarith)

theorem fourP_sum {E d : ℝ} (hE : 1 ≤ E) : ∑ i, fourP E d i = 1 := by
  simp only [Fin.sum_univ_four, fourP, kink, Matrix.cons_val]
  field_simp
  ring

theorem fourQ_sum {E d : ℝ} (hE : 1 ≤ E) : ∑ i, fourQ E d i = 1 := by
  simp only [Fin.sum_univ_four, fourQ, kink, Matrix.cons_val]
  field_simp
  ring

/-- The 4-atom pair has hockey-stick EXACTLY `δ` from member to non-member ... -/
theorem fourAtom_hs_pq {E d : ℝ} (hE : 1 ≤ E) (hd : 0 ≤ d) (hd1 : d ≤ 1) :
    hs E (fourP E d) (fourQ E d) = d := by
  have ha := kink_nonneg hE hd1
  have hk2 : 0 ≤ (E - 1) * (E + 1) * kink E d :=
    mul_nonneg (mul_nonneg (by linarith) (by linarith)) ha
  have h2 : kink E d - E * (E * kink E d) ≤ 0 := by nlinarith [hk2]
  simp only [hs, Fin.sum_univ_four, fourP, fourQ, Matrix.cons_val]
  rw [mul_zero, sub_zero, max_eq_right hd, sub_self, max_self, max_eq_left h2,
    max_eq_left (by nlinarith)]
  ring

/-- ... and from non-member to member: the pair is exactly `(ln E, δ)`-DP, both directions. -/
theorem fourAtom_hs_qp {E d : ℝ} (hE : 1 ≤ E) (hd : 0 ≤ d) (hd1 : d ≤ 1) :
    hs E (fourQ E d) (fourP E d) = d := by
  have ha := kink_nonneg hE hd1
  have hk2 : 0 ≤ (E - 1) * (E + 1) * kink E d :=
    mul_nonneg (mul_nonneg (by linarith) (by linarith)) ha
  have h2 : kink E d - E * (E * kink E d) ≤ 0 := by nlinarith [hk2]
  simp only [hs, Fin.sum_univ_four, fourP, fourQ, Matrix.cons_val]
  rw [mul_zero, sub_zero, max_eq_right hd, sub_self, max_self, max_eq_left h2,
    max_eq_left (by nlinarith)]
  ring

/-- Threshold-ROC chain of the 4-atom pair: FPR = cumulative `fourQ`, TPR = cumulative `fourP`. -/
def chainX (E d : ℝ) : ℕ → ℝ
  | 0 => 0
  | 1 => 0
  | 2 => kink E d
  | 3 => 1 - d
  | _ => 1

def chainY (E d : ℝ) : ℕ → ℝ
  | 0 => 0
  | 1 => d
  | 2 => 1 - kink E d
  | _ => 1

/-- Trapezoidal area (AUROC with ties counted 1/2). -/
def area (n : ℕ) (x y : ℕ → ℝ) : ℝ :=
  ∑ k ∈ Finset.range n, (x (k + 1) - x k) * (y k + y (k + 1)) / 2

/-- The chain IS the cumulative law: each ROC vertex is a partial sum of the 4 atoms. -/
theorem fourAtom_chain_cumulative {E d : ℝ} (hE : 1 ≤ E) :
    chainY E d 2 = fourP E d 0 + fourP E d 1 ∧ chainX E d 2 = fourQ E d 0 + fourQ E d 1 ∧
    chainY E d 3 = fourP E d 0 + fourP E d 1 + fourP E d 2 ∧
    chainX E d 3 = fourQ E d 0 + fourQ E d 1 + fourQ E d 2 := by
  have h : (1 + E) ≠ 0 := by linarith
  simp only [chainX, chainY, fourP, fourQ, kink, Matrix.cons_val]
  refine ⟨?_, by ring, ?_, ?_⟩ <;> field_simp <;> ring

/-- Every vertex satisfies both `(ε,δ)` threshold-event constraints
`TPR ≤ E·FPR + δ` and `1 − FPR ≤ E·(1 − TPR) + δ`. -/
theorem fourAtom_chain_feasible {E d : ℝ} (hE : 1 ≤ E) (hd : 0 ≤ d) (hd1 : d ≤ 1) :
    ∀ k ≤ 4, chainY E d k ≤ E * chainX E d k + d ∧
      1 - chainX E d k ≤ E * (1 - chainY E d k) + d := by
  have hp : (0 : ℝ) < 1 + E := by linarith
  have hk : kink E d * (1 + E) = 1 - d := div_mul_cancel₀ _ hp.ne'
  intro k hk4
  interval_cases k
  · simp only [chainX, chainY]; constructor <;> nlinarith
  · simp only [chainX, chainY]; constructor <;> nlinarith
  · simp only [chainX, chainY]; constructor <;> nlinarith
  · simp only [chainX, chainY]; constructor <;> nlinarith
  · simp only [chainX, chainY]; constructor <;> nlinarith

/-- **Tight 4-point witness, threshold-ROC form:** area `= 1 − (1−δ)²/(1+E)`. -/
theorem fourAtom_chain_area {E d : ℝ} (hE : 1 ≤ E) :
    area 4 (chainX E d) (chainY E d) = 1 - (1 - d) ^ 2 / (1 + E) := by
  have h : (1 + E) ≠ 0 := by linarith
  simp only [area, Finset.sum_range_succ, Finset.sum_range_zero, chainX, chainY, kink]
  field_simp
  ring

/-- **Frontier gap at the production point `(ε, δ) = (1, 10⁻⁵)`.** The generic `(ε,δ)`
guarantee is attained (4-atom witness, exactly `(1,10⁻⁵)`-DP) at AUROC `> 0.7310 > 0.62`,
whereas the Gaussian veil at `μ ≤ 0.26806` has `Phi(μ/√2) ≤ 0.5752 < 0.62`. -/
theorem frontier_gap {μ : ℝ} (h : μ ≤ 13403 / 50000) :
    hs (Real.exp 1) (fourP (Real.exp 1) (1 / 100000)) (fourQ (Real.exp 1) (1 / 100000))
        = 1 / 100000 ∧
    hs (Real.exp 1) (fourQ (Real.exp 1) (1 / 100000)) (fourP (Real.exp 1) (1 / 100000))
        = 1 / 100000 ∧
    area 4 (chainX (Real.exp 1) (1 / 100000)) (chainY (Real.exp 1) (1 / 100000))
        = 1 - (1 - 1 / 100000) ^ 2 / (1 + Real.exp 1) ∧
    (7310 : ℝ) / 10000 < 1 - (1 - 1 / 100000) ^ 2 / (1 + Real.exp 1) ∧
    (62 : ℝ) / 100 < 7310 / 10000 ∧
    Phi (μ / Real.sqrt 2) ≤ 5752 / 10000 ∧ (5752 : ℝ) / 10000 < 62 / 100 := by
  have he := Real.exp_one_gt_d9
  norm_num at he
  have hE : (1 : ℝ) ≤ Real.exp 1 := by linarith
  have hp : (0 : ℝ) < 1 + Real.exp 1 := by linarith
  refine ⟨fourAtom_hs_pq hE (by norm_num) (by norm_num),
    fourAtom_hs_qp hE (by norm_num) (by norm_num), fourAtom_chain_area hE, ?_, by norm_num,
    (gdp_auroc_upper h).1, (gdp_auroc_upper h).2⟩
  rw [lt_sub_iff_add_lt, ← lt_sub_iff_add_lt', div_lt_iff₀ hp]
  nlinarith

end V6M25

end

#print axioms V6M25.hasDerivAt_Phi
#print axioms V6M25.Phi_strictMono
#print axioms V6M25.phi_shift
#print axioms V6M25.hasDerivAt_deltaAG
#print axioms V6M25.deriv_deltaAG
#print axioms V6M25.deltaAG_strictMonoOn
#print axioms V6M25.deltaAG_eps_zero_pos
#print axioms V6M25.bstep_bracket
#print axioms V6M25.bisect_bracket
#print axioms V6M25.bisect_exact
#print axioms V6M25.ag_bisect_exact
#print axioms V6M25.ag_root_unique
#print axioms V6M25.bisect_needs_mono
#print axioms V6M25.witness_bisect_sq
#print axioms V6M25.exp_neg_le_quad
#print axioms V6M25.deriv_compare
#print axioms V6M25.Phi_upper
#print axioms V6M25.Phi_lower
#print axioms V6M25.s2pi_ge
#print axioms V6M25.s2pi_le
#print axioms V6M25.gdp_auroc_upper
#print axioms V6M25.gdp_auroc_lower
#print axioms V6M25.gdp_auroc_window
#print axioms V6M25.gdp_killbar_converse
#print axioms V6M25.fourAtom_hs_pq
#print axioms V6M25.fourAtom_hs_qp
#print axioms V6M25.fourAtom_chain_cumulative
#print axioms V6M25.fourAtom_chain_feasible
#print axioms V6M25.fourAtom_chain_area
#print axioms V6M25.frontier_gap
#print axioms V6M25.s2pi_pos
#print axioms V6M25.phi_pos
#print axioms V6M25.continuous_phi
#print axioms V6M25.Phi_zero
#print axioms V6M25.hasDerivAt_inner_plus
#print axioms V6M25.hasDerivAt_inner_minus
#print axioms V6M25.sqrt2_ge
#print axioms V6M25.sqrt2_le
#print axioms V6M25.div_s2pi_le
#print axioms V6M25.div_s2pi_ge
#print axioms V6M25.kink_nonneg
#print axioms V6M25.fourP_sum
#print axioms V6M25.fourQ_sum
