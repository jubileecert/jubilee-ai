import Mathlib.Probability.Independence.Integration
import Mathlib.MeasureTheory.Function.Floor
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.SpecialFunctions.Gaussian.PoissonSummation
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Ring

/-!
# O4 • Lattice, rounded and continuous Gaussian experiments

The scalar Jacobi and moment arguments are adapted from Jubilee V6-M27 and
V7-M10 (Apache-2.0), here specialized to a testing obstruction. The Gaussian
testing argument uses the density comparison of the O4 Track-A scout.
All results concern exact mathematical laws. The RMS calculation is for
the linearized off-block in a clean eigenbasis.
-/
set_option autoImplicit false
noncomputable section
namespace V8M22
open Real
open scoped NNReal

/-! ## §1 The discrete-Gaussian kernel, normaliser and law on ℤ -/

/-- Unnormalised discrete-Gaussian kernel with real centre `c` and scale `s = 2σ²`. -/
noncomputable def kern (s c : ℝ) (z : ℤ) : ℝ := Real.exp (-((z : ℝ) - c) ^ 2 / s)

/-- Jacobi-type normaliser `θ_s(c) = Σ_{z∈ℤ} exp(-(z-c)²/s)`. -/
noncomputable def theta (s c : ℝ) : ℝ := ∑' z : ℤ, kern s c z

/-- The discrete Gaussian `N_ℤ(μ, s/2)` as a mass function on ℤ. -/
noncomputable def dg (s : ℝ) (μ : ℤ) (z : ℤ) : ℝ := kern s μ z / theta s μ

theorem kern_pos (s c : ℝ) (z : ℤ) : 0 < kern s c z := Real.exp_pos _

/-- Gaussian tails over ℤ are summable (geometric domination, since `|z| ≤ z²` on ℤ). -/
theorem summable_gauss {t : ℝ} (ht : 0 < t) :
    Summable (fun z : ℤ => Real.exp (-t * (z : ℝ) ^ 2)) := by
  have hr : Real.exp (-t) < 1 := by
    rw [← Real.exp_zero]; exact Real.exp_lt_exp.mpr (by linarith)
  have hg : Summable (fun n : ℕ => Real.exp (-t) ^ n) :=
    summable_geometric_of_lt_one (Real.exp_pos _).le hr
  have key : ∀ n : ℕ, Real.exp (-t * (n : ℝ) ^ 2) ≤ Real.exp (-t) ^ n := by
    intro n
    rw [← Real.exp_nat_mul]
    apply Real.exp_le_exp.mpr
    have h1 : (n : ℝ) ≤ (n : ℝ) ^ 2 := by exact_mod_cast Nat.le_self_pow two_ne_zero n
    nlinarith
  apply Summable.of_nat_of_neg
  · refine Summable.of_nonneg_of_le (fun n => (Real.exp_pos _).le) (fun n => ?_) hg
    simpa using key n
  · refine Summable.of_nonneg_of_le (fun n => (Real.exp_pos _).le) (fun n => ?_) hg
    have : ((-(n : ℤ) : ℤ) : ℝ) ^ 2 = (n : ℝ) ^ 2 := by push_cast; ring
    rw [this]
    exact key n

theorem summable_kern_zero {s : ℝ} (hs : 0 < s) : Summable (kern s 0) := by
  have h := summable_gauss (t := 1 / s) (by positivity)
  refine h.congr (fun z => ?_)
  unfold kern
  congr 1
  ring

theorem theta_nonneg (s c : ℝ) : 0 ≤ theta s c :=
  tsum_nonneg (fun z => (kern_pos s c z).le)

theorem theta_zero_pos {s : ℝ} (hs : 0 < s) : 0 < theta s 0 :=
  (summable_kern_zero hs).tsum_pos (fun z => (kern_pos s 0 z).le) 0 (kern_pos s 0 0)

/-- **Exact integer-shift invariance** of the normaliser (no summability needed). -/
theorem theta_int_shift (s : ℝ) (k : ℤ) : theta s (k : ℝ) = theta s 0 := by
  unfold theta
  have h : (fun z : ℤ => kern s (k : ℝ) z) = fun z : ℤ => kern s 0 ((Equiv.subRight k) z) := by
    funext z
    simp only [kern, Equiv.subRight_apply]
    push_cast
    ring_nf
  rw [h]
  exact (Equiv.subRight k).tsum_eq (kern s 0)

/-- The discrete Gaussian is a probability law on ℤ (total mass one). -/
theorem dg_sum_one {s : ℝ} (hs : 0 < s) (μ : ℤ) : ∑' z : ℤ, dg s μ z = 1 := by
  unfold dg
  rw [tsum_div_const]
  have : ∑' z : ℤ, kern s (μ : ℝ) z = theta s (μ : ℝ) := rfl
  rw [this, theta_int_shift]
  exact div_self (theta_zero_pos hs).ne'

theorem dg_pos {s : ℝ} (hs : 0 < s) (μ z : ℤ) : 0 < dg s μ z := by
  unfold dg
  rw [theta_int_shift]
  exact div_pos (kern_pos _ _ _) (theta_zero_pos hs)

/-! ## §2 Rényi moments of the veil: exact closed form -/

/-- Order-α Rényi moment `Σ_z P(z)^α Q(z)^{1-α}`. -/
noncomputable def renyiMoment (α : ℝ) (P Q : ℤ → ℝ) : ℝ := ∑' z : ℤ, P z ^ α * Q z ^ (1 - α)

theorem rpow_div_pair {a b θ : ℝ} (ha : 0 < a) (hb : 0 < b) (hθ : 0 < θ) (α : ℝ) :
    (a / θ) ^ α * (b / θ) ^ (1 - α) =
      Real.exp (α * Real.log a + (1 - α) * Real.log b) / θ := by
  rw [Real.rpow_def_of_pos (div_pos ha hθ), Real.rpow_def_of_pos (div_pos hb hθ),
    ← Real.exp_add]
  have e : Real.log (a / θ) * α + Real.log (b / θ) * (1 - α) =
      (α * Real.log a + (1 - α) * Real.log b) - Real.log θ := by
    rw [Real.log_div ha.ne' hθ.ne', Real.log_div hb.ne' hθ.ne']
    ring
  rw [e, Real.exp_sub, Real.exp_log hθ]

/-- Completing the square for the Rényi integrand. -/
theorem renyi_exponent (s α μ ν x : ℝ) :
    α * (-(x - μ) ^ 2 / s) + (1 - α) * (-(x - ν) ^ 2 / s) =
      -(x - (α * μ + (1 - α) * ν)) ^ 2 / s + α * (α - 1) * (μ - ν) ^ 2 / s := by
  ring

/-- **Closed form of the Rényi moment** of two discrete Gaussians with integer centres,
valid for every real order `α`. -/
theorem dg_moment {s : ℝ} (hs : 0 < s) (α : ℝ) (μ ν : ℤ) :
    renyiMoment α (dg s μ) (dg s ν) =
      Real.exp (α * (α - 1) * ((μ : ℝ) - ν) ^ 2 / s) *
        theta s (α * μ + (1 - α) * ν) / theta s 0 := by
  have hΘ := theta_zero_pos hs
  unfold renyiMoment dg
  rw [theta_int_shift, theta_int_shift]
  have hpt : ∀ z : ℤ, (kern s μ z / theta s 0) ^ α * (kern s ν z / theta s 0) ^ (1 - α) =
      (Real.exp (α * (α - 1) * ((μ : ℝ) - ν) ^ 2 / s) / theta s 0) *
        kern s (α * μ + (1 - α) * ν) z := by
    intro z
    rw [rpow_div_pair (kern_pos _ _ _) (kern_pos _ _ _) hΘ]
    unfold kern
    rw [Real.log_exp, Real.log_exp, renyi_exponent, Real.exp_add]
    ring
  rw [tsum_congr hpt, tsum_mul_left]
  unfold theta
  ring

/-- **Integer orders: the Rényi moment is exactly `exp(α(α-1)Δ²/s)`.** -/
theorem dg_moment_int {s : ℝ} (hs : 0 < s) (n μ ν : ℤ) :
    renyiMoment (n : ℝ) (dg s μ) (dg s ν) = Real.exp ((n : ℝ) * (n - 1) * ((μ : ℝ) - ν) ^ 2 / s) := by
  rw [dg_moment hs]
  have hc : (n : ℝ) * μ + (1 - n) * ν = ((n * μ + (1 - n) * ν : ℤ) : ℝ) := by push_cast; ring
  rw [hc, theta_int_shift]
  field_simp [(theta_zero_pos hs).ne']

/-- Norm of the Poisson-dual term. -/
theorem dual_term_re (a b : ℝ) (n : ℤ) :
    (-(π : ℂ) / (a : ℂ) * ((n : ℂ) + Complex.I * (b : ℂ)) ^ 2).re =
      -π / a * (n : ℝ) ^ 2 + π / a * b ^ 2 := by
  have h : (-(π : ℂ) / (a : ℂ) * ((n : ℂ) + Complex.I * (b : ℂ)) ^ 2) =
      ((-π / a * (n : ℝ) ^ 2 + π / a * b ^ 2 : ℝ) : ℂ) +
        ((-2 * π / a * (n : ℝ) * b : ℝ) : ℂ) * Complex.I := by
    push_cast
    linear_combination (-(π : ℂ) / (a : ℂ) * (b : ℂ) ^ 2) * Complex.I_sq
  rw [h, Complex.add_re, Complex.ofReal_re, Complex.re_ofReal_mul, Complex.I_re, mul_zero,
    add_zero]

/-- Shifted Gaussian sums never exceed the centred one (Poisson / Jacobi transform). -/
theorem shifted_sum_le {a : ℝ} (ha : 0 < a) (b : ℝ) :
    ∑' n : ℤ, Real.exp (-π * a * (n : ℝ) ^ 2 + 2 * π * b * n) ≤
      Real.exp (π * b ^ 2 / a) * ∑' n : ℤ, Real.exp (-π * a * (n : ℝ) ^ 2) := by
  set L := ∑' n : ℤ, Real.exp (-π * a * (n : ℝ) ^ 2 + 2 * π * b * n) with hL
  have hcast : (L : ℂ) = ∑' n : ℤ, Complex.exp (-π * (a : ℂ) * (n : ℂ) ^ 2 + 2 * π * (b : ℂ) * n) := by
    rw [hL, Complex.ofReal_tsum]
    congr 1
    funext n
    rw [Complex.ofReal_exp]
    push_cast
    ring_nf
  have hare : 0 < (a : ℂ).re := by rwa [Complex.ofReal_re]
  have hP := Complex.tsum_exp_neg_quadratic hare (b : ℂ)
  have hsq : ((a : ℂ) ^ (1 / 2 : ℂ)) = ((a ^ (1 / 2 : ℝ) : ℝ) : ℂ) := by
    rw [Complex.ofReal_cpow ha.le]
    push_cast
    ring_nf
  have hpos : 0 < a ^ (1 / 2 : ℝ) := Real.rpow_pos_of_pos ha _
  have hnorm : ∀ n : ℤ, ‖Complex.exp (-π / (a : ℂ) * ((n : ℂ) + Complex.I * (b : ℂ)) ^ 2)‖ =
      Real.exp (π * b ^ 2 / a) * Real.exp (-(π / a) * (n : ℝ) ^ 2) := by
    intro n
    rw [Complex.norm_exp, dual_term_re, ← Real.exp_add]
    congr 1
    ring
  have hsum : Summable (fun n : ℤ =>
      ‖Complex.exp (-π / (a : ℂ) * ((n : ℂ) + Complex.I * (b : ℂ)) ^ 2)‖) := by
    simp_rw [hnorm]
    exact (summable_gauss (t := π / a) (by positivity)).mul_left _
  have hJ := Real.tsum_exp_neg_mul_int_sq ha
  calc L ≤ |L| := le_abs_self L
    _ = ‖(L : ℂ)‖ := by rw [Complex.norm_real, Real.norm_eq_abs]
    _ = ‖1 / (a : ℂ) ^ (1 / 2 : ℂ) *
          ∑' n : ℤ, Complex.exp (-π / (a : ℂ) * ((n : ℂ) + Complex.I * (b : ℂ)) ^ 2)‖ := by
        rw [hcast, hP]
    _ ≤ (1 / a ^ (1 / 2 : ℝ)) *
          ∑' n : ℤ, ‖Complex.exp (-π / (a : ℂ) * ((n : ℂ) + Complex.I * (b : ℂ)) ^ 2)‖ := by
        rw [norm_mul, hsq]
        have h1 : ‖(1 : ℂ) / ((a ^ (1 / 2 : ℝ) : ℝ) : ℂ)‖ = 1 / a ^ (1 / 2 : ℝ) := by
          rw [norm_div, norm_one, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hpos]
        rw [h1]
        exact mul_le_mul_of_nonneg_left (norm_tsum_le_tsum_norm hsum) (by positivity)
    _ = Real.exp (π * b ^ 2 / a) * ∑' n : ℤ, Real.exp (-π * a * (n : ℝ) ^ 2) := by
        rw [tsum_congr hnorm, tsum_mul_left, hJ]
        have : ∀ n : ℤ, Real.exp (-(π / a) * (n : ℝ) ^ 2) = Real.exp (-π / a * (n : ℝ) ^ 2) := by
          intro n; congr 1; ring
        rw [tsum_congr this]
        ring

/-- **Theta maximality**: `θ_s(c) ≤ θ_s(0)` for every real centre `c`. -/
theorem theta_le_zero {s : ℝ} (hs : 0 < s) (c : ℝ) : theta s c ≤ theta s 0 := by
  set a : ℝ := 1 / (π * s) with ha_def
  have ha : 0 < a := by positivity
  have hk : ∀ z : ℤ, kern s c z =
      Real.exp (-c ^ 2 / s) * Real.exp (-π * a * (z : ℝ) ^ 2 + 2 * π * (a * c) * z) := by
    intro z
    unfold kern
    rw [← Real.exp_add]
    congr 1
    rw [ha_def]
    field_simp
    ring
  have hk0 : ∀ z : ℤ, kern s 0 z = Real.exp (-π * a * (z : ℝ) ^ 2) := by
    intro z
    unfold kern
    congr 1
    rw [ha_def]
    field_simp
    ring
  have hc : theta s c = Real.exp (-c ^ 2 / s) *
      ∑' z : ℤ, Real.exp (-π * a * (z : ℝ) ^ 2 + 2 * π * (a * c) * z) := by
    unfold theta
    rw [tsum_congr hk, tsum_mul_left]
  have h0 : theta s 0 = ∑' z : ℤ, Real.exp (-π * a * (z : ℝ) ^ 2) := by
    unfold theta
    rw [tsum_congr hk0]
  have hb : π * (a * c) ^ 2 / a = c ^ 2 / s := by
    rw [ha_def]
    field_simp
  have key := shifted_sum_le ha (a * c)
  rw [hb] at key
  rw [hc, h0]
  calc Real.exp (-c ^ 2 / s) * ∑' z : ℤ, Real.exp (-π * a * (z : ℝ) ^ 2 + 2 * π * (a * c) * z)
      ≤ Real.exp (-c ^ 2 / s) * (Real.exp (c ^ 2 / s) *
          ∑' z : ℤ, Real.exp (-π * a * (z : ℝ) ^ 2)) :=
        mul_le_mul_of_nonneg_left key (Real.exp_pos _).le
    _ = ∑' z : ℤ, Real.exp (-π * a * (z : ℝ) ^ 2) := by
        rw [← mul_assoc, ← Real.exp_add]
        have : -c ^ 2 / s + c ^ 2 / s = 0 := by ring
        rw [this, Real.exp_zero, one_mul]

/-- Convergence for all real tilts prevents a divergent series from being
interpreted as a zero moment. -/
theorem summable_shift {s : ℝ} (hs : 0 < s) (c : ℝ) : Summable (kern s c) := by
  refine Summable.of_nonneg_of_le (fun z => (kern_pos _ _ z).le) (fun z => ?_)
    ((summable_kern_zero (s := 2*s) (by positivity)).mul_left (Real.exp (c^2/s)))
  unfold kern
  rw [← Real.exp_add, Real.exp_le_exp]
  field_simp
  nlinarith [sq_nonneg ((z : ℝ) - 2*c)]

theorem mixed_summable {s : ℝ} (hs : 0 < s) (a : ℝ) (u v : ℤ) :
    Summable (fun z => dg s u z ^ a * dg s v z ^ (1-a)) := by
  refine ((summable_shift hs (a*u+(1-a)*v)).mul_left
    (Real.exp (a*(a-1)*((u : ℝ)-v)^2/s) / theta s 0)).congr fun z => ?_
  unfold dg
  rw [theta_int_shift, theta_int_shift, rpow_div_pair (kern_pos _ _ _)
    (kern_pos _ _ _) (theta_zero_pos hs)]
  unfold kern
  rw [Real.log_exp, Real.log_exp, renyi_exponent, Real.exp_add]
  ring

theorem moment_upper {s : ℝ} (hs : 0 < s) (a : ℝ) (u v : ℤ) :
    renyiMoment a (dg s u) (dg s v) ≤ Real.exp (a*(a-1)*((u : ℝ)-v)^2/s) := by
  rw [dg_moment hs, div_le_iff₀ (theta_zero_pos hs)]
  exact mul_le_mul_of_nonneg_left (theta_le_zero hs _) (Real.exp_pos _).le


/-! ## The exact unit-shift lattice experiment -/

/-- The moment formulation includes convergence, normalization and full support. -/
def ZCDP (ρ : ℝ) (P Q : ℤ → ℝ) : Prop :=
  HasSum P 1 ∧ HasSum Q 1 ∧ (∀ z, 0 < P z ∧ 0 < Q z) ∧
    ∀ a : ℝ, 1 < a → ∃ t, HasSum (fun z => P z ^ a * Q z ^ (1-a)) t ∧
      t ≤ Real.exp (a*(a-1)*ρ)

theorem lattice_probability {s : ℝ} (hs : 0 < s) (k : ℤ) : HasSum (dg s k) 1 :=
  ((summable_shift hs k).div_const (theta s k)).hasSum_iff.mpr (dg_sum_one hs k)

/-- Order two rules out any smaller charge, even in just one direction. -/
theorem lattice_charge_iff {s ρ : ℝ} (hs : 0 < s) (u v : ℤ) :
    ZCDP ρ (dg s u) (dg s v) ↔ ((u : ℝ) - v)^2 / s ≤ ρ := by
  constructor
  · intro h
    obtain ⟨m, hm, hi⟩ := h.2.2.2 2 (by norm_num)
    have ht := dg_moment_int hs 2 u v
    norm_num only [Int.cast_ofNat] at ht
    unfold renyiMoment at ht
    rw [← hm.tsum_eq, ht, Real.exp_le_exp, mul_div_assoc] at hi
    linarith
  · intro h
    refine ⟨lattice_probability hs u, lattice_probability hs v,
      fun z => ⟨dg_pos hs u z, dg_pos hs v z⟩, fun a ha =>
      ⟨_, (mixed_summable hs a u v).hasSum, (moment_upper hs a u v).trans ?_⟩⟩
    rw [Real.exp_le_exp, mul_div_assoc]
    exact mul_le_mul_of_nonneg_left h (mul_nonneg (by linarith) (by linarith))

def lattice (k : ℤ) := dg (1/2) k

theorem lattice_exact_charge (ρ : ℝ) :
    (ZCDP ρ (lattice 0) (lattice 1) ∧ ZCDP ρ (lattice 1) (lattice 0)) ↔ 2 ≤ ρ := by
  norm_num [lattice, lattice_charge_iff (show (0:ℝ) < 1/2 by norm_num)]

/-- Geometric domination on both tails gives a rational certificate without truncation. -/
theorem lattice_central_mass : 3 / 4 < lattice 0 0 := by
  have he : 7 < Real.exp 2 := by
    rw [show (2:ℝ) = 1+1 by norm_num, Real.exp_add]
    nlinarith [Real.exp_one_gt_d9]
  let q := Real.exp (-2)
  have hq : q < 1/7 := by
    unfold q
    rw [Real.exp_neg, inv_eq_one_div]
    exact one_div_lt_one_div_of_lt (by norm_num) he
  have hg := hasSum_geometric_of_lt_one (show 0 ≤ q from (Real.exp_pos _).le)
    (show q < 1 by linarith)
  let f := kern (1/2) 0
  have h (n : ℕ) : f n ≤ q^n := by
    unfold f kern q
    rw [← Real.exp_nat_mul, Real.exp_le_exp]
    push_cast
    have ht : (n:ℝ) ≤ (n:ℝ)^2 := by exact_mod_cast Nat.le_self_pow two_ne_zero n
    linarith
  have hn (n : ℕ) : f (- (n:ℤ)) = f n := by simp [f, kern]
  have hs : Summable (fun n : ℕ => f n) :=
    Summable.of_nonneg_of_le (fun _ => (Real.exp_pos _).le) h hg.summable
  have ht : Summable (fun n : ℕ => f (-(n:ℤ))) := by simp_rw [hn]; exact hs
  have bound : (∑' n : ℕ, f n) < 7/6 := by
    refine (hs.tsum_le_tsum h hg.summable).trans_lt ?_
    rw [hg.tsum_eq, inv_eq_one_div, div_lt_iff₀ (by linarith)]
    linarith
  have hb : theta (1/2) 0 < 4/3 := by
    change (∑' z : ℤ, f z) < _
    rw [Summable.tsum_of_nat_of_neg hs ht]
    simp_rw [hn, show f 0 = 1 by norm_num [f, kern]]
    linarith
  unfold lattice dg
  rw [Int.cast_zero, show kern (1/2) 0 0 = 1 by norm_num [kern],
    lt_div_iff₀ (theta_zero_pos (by norm_num))]
  linarith

def step (z : ℤ) : ℝ := if 1 ≤ z then 1 else 0
def powerZ (k : ℤ) (t : ℤ → ℝ) := ∑' z, lattice k z * t z

theorem lattice_shift (z : ℤ) : lattice 1 (z+1) = lattice 0 z := by
  unfold lattice dg
  rw [theta_int_shift, theta_int_shift]
  simp [kern]

/-- Test the actual two PMFs. The translated indicators differ only at zero. -/
theorem lattice_step_advantage : powerZ 1 step - powerZ 0 step = lattice 0 0 := by
  have hs (f : ℤ → ℤ) : Summable (fun z => lattice 0 z * step (f z)) := by
    refine Summable.of_nonneg_of_le (fun z => ?_) (fun z => ?_)
      (lattice_probability (s := 1/2) (by norm_num) 0).summable
    · exact mul_nonneg (dg_pos (by norm_num) _ _).le (by unfold step; split <;> norm_num)
    · exact mul_le_of_le_one_right (dg_pos (by norm_num) _ _).le
        (by unfold step; split <;> norm_num)
  unfold powerZ
  rw [← (Equiv.addRight (1:ℤ)).tsum_eq (fun z => lattice 1 z * step z)]
  change (∑' z : ℤ, lattice 1 (z+1) * step (z+1)) - _ = _
  simp only [lattice_shift]
  rw [← (hs (· + 1)).tsum_sub (hs (fun z => z))]
  rw [tsum_eq_single (0:ℤ)]
  · norm_num [step]
  · intro z hz
    have hh : (1 ≤ z+1) ↔ 1 ≤ z := by omega
    simp [step, hh]

open MeasureTheory ProbabilityTheory Set

/-! ## Ideal experiment, using the same units as the lattice -/
def ideal (b : ℝ) := gaussianReal b (1/4)
def power (b : ℝ) (t : ℝ → ℝ) := ∫ x, t x ∂ideal b
def Test (t : ℝ → ℝ) := Measurable t ∧ ∀ x, t x ∈ Icc (0:ℝ) 1
def cut (z : ℝ) := (Ici z).indicator (1 : ℝ → ℝ)
def central := (ideal 0).real (Ico (-1/2) (1/2))

theorem cut_test (z : ℝ) : Test (cut z) := by
  refine ⟨measurable_const.indicator measurableSet_Ici, fun x => ?_⟩
  by_cases h : z ≤ x <;> simp [cut, Set.indicator, h]

theorem ideal_translate (b : ℝ) : ideal b = (ideal 0).map (· + b) := by
  simp [ideal, gaussianReal_map_add_const]

theorem ideal_step_advantage : power 1 (cut (1/2)) - power 0 (cut (1/2)) = central := by
  unfold power cut central
  rw [integral_indicator_one measurableSet_Ici, integral_indicator_one measurableSet_Ici,
    ideal_translate 1, measureReal_def, Measure.map_apply (by fun_prop) measurableSet_Ici]
  have ht : (fun x : ℝ => x+1) ⁻¹' Ici (1/2) = Ici (-1/2) := by
    ext x
    simp only [mem_preimage, mem_Ici]
    constructor <;> intro h <;> linarith
  unfold ideal
  rw [ht, ← measureReal_def, ← measureReal_sdiff (Ici_subset_Ici.mpr (by norm_num))
    measurableSet_Ici]
  congr 1
  ext x
  simp

/-- On this cell exp(-2x²) ≤ 1 - 4x²/3, by exp(t) ≥ 1+t. -/
theorem ideal_central_bound : central < 3/4 := by
  let c := Real.sqrt (2 * π * (1/4:ℝ))
  have hc : 6/5 < c := by
    unfold c
    rw [Real.lt_sqrt (by norm_num)]
    linarith [Real.pi_gt_three]
  let f (x : ℝ) := gaussianPDFReal 0 (1/4) x
  let g (x : ℝ) := c⁻¹ * (1 - (4/3)*x^2)
  have hfg (x : ℝ) (hx : x ∈ Icc (-1/2:ℝ) (1/2)) : f x ≤ g x := by
    have hx2 : x^2 ≤ 1/4 := by nlinarith [hx.1, hx.2]
    have he : Real.exp (-(2*x^2)) ≤ 1 - 4/3*x^2 := by
      rw [Real.exp_neg, inv_eq_one_div, div_le_iff₀ (Real.exp_pos _)]
      calc
        (1:ℝ) ≤ (1 - 4/3*x^2) * (2*x^2+1) := by
          nlinarith [mul_nonneg (sq_nonneg x) (sub_nonneg.mpr hx2)]
        _ ≤ _ := mul_le_mul_of_nonneg_left (Real.add_one_le_exp _) (by linarith)
    unfold f g c gaussianPDFReal
    norm_num only [NNReal.coe_div, NNReal.coe_one, NNReal.coe_ofNat, sub_zero]
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    convert he using 2
    ring
  have hcf : Continuous f := by
    unfold f gaussianPDFReal
    fun_prop
  have hcg : Continuous g := by unfold g; fun_prop
  have h := intervalIntegral.integral_mono_on (μ := volume) (by norm_num)
    (hcf.intervalIntegrable (-1/2) (1/2)) (hcg.intervalIntegrable _ _) hfg
  have hval : (∫ x in (-1/2:ℝ)..1/2, g x) = (8/9)/c := by
    unfold g
    rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_sub
      intervalIntegrable_const (by exact (show Continuous (fun x : ℝ => (4/3:ℝ)*x^2)
        by fun_prop).intervalIntegrable _ _), intervalIntegral.integral_const,
      intervalIntegral.integral_const_mul, integral_pow]
    norm_num
    ring
  have ht : central = ∫ x in (-1/2:ℝ)..1/2, f x := by
    unfold central ideal f
    rw [measureReal_def, gaussianReal_apply_eq_integral _ (by norm_num),
      ENNReal.toReal_ofReal (integral_nonneg (gaussianPDFReal_nonneg _ _)),
      integral_Ico_eq_integral_Ioc, intervalIntegral.integral_of_le (by norm_num)]
  rw [ht]
  refine h.trans_lt ?_
  rw [hval, div_lt_iff₀ (by linarith : 0 < c)]
  linarith

/-- Likelihood ratio for a unit shift at variance one quarter. -/
def lr (x : ℝ) := Real.exp (4*x-2)

theorem pdf_ratio (x : ℝ) :
    gaussianPDFReal 1 (1/4) x = lr x * gaussianPDFReal 0 (1/4) x := by
  unfold gaussianPDFReal lr
  norm_num only [NNReal.coe_div, NNReal.coe_one, NNReal.coe_ofNat]
  rw [mul_left_comm (Real.exp _), ← Real.exp_add]
  congr 2
  ring

theorem pdf_integrable (b : ℝ) {t : ℝ → ℝ} (ht : Test t) :
    Integrable (fun x => gaussianPDFReal b (1/4) x * t x) := by
  refine (integrable_gaussianPDFReal b _).mul_bdd (c := 1) ht.1.aestronglyMeasurable
    (ae_of_all _ fun x => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (ht.2 x).1]
  exact (ht.2 x).2

/-- All positive supporting slopes. Equality forces the threshold off a null set. -/
theorem ideal_threshold_unique (z : ℝ) {t : ℝ → ℝ} (ht : Test t) :
    power 1 t - lr z * power 0 t ≤ power 1 (cut z) - lr z * power 0 (cut z) ∧
    (power 1 t - lr z * power 0 t = power 1 (cut z) - lr z * power 0 (cut z) →
      t =ᵐ[volume] cut z) := by
  let D (x : ℝ) := gaussianPDFReal 1 (1/4) x * cut z x - gaussianPDFReal 1 (1/4) x * t x -
    lr z * (gaussianPDFReal 0 (1/4) x * cut z x - gaussianPDFReal 0 (1/4) x * t x)
  have fac (x) : D x = (lr x - lr z) * gaussianPDFReal 0 (1/4) x * (cut z x - t x) := by
    unfold D
    rw [pdf_ratio]
    ring
  have hm : StrictMono lr := fun _ _ h => Real.exp_lt_exp.mpr (by linarith)
  have hd (x) := gaussianPDFReal_pos 0 (1/4) x (by norm_num)
  have hn : 0 ≤ D := by
    intro x
    change 0 ≤ D x
    rw [fac]
    rcases le_or_gt z x with h | h
    · rw [show cut z x = 1 by simp [cut, h]]
      exact mul_nonneg (mul_nonneg (sub_nonneg.mpr (hm.monotone h)) (hd x).le)
        (sub_nonneg.mpr (ht.2 x).2)
    · rw [show cut z x = 0 by simp [cut, not_le.mpr h]]
      exact mul_nonneg_of_nonpos_of_nonpos
        (mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (hm h).le) (hd x).le)
        (sub_nonpos.mpr (ht.2 x).1)
  have hi (b) : Integrable (fun x => gaussianPDFReal b (1/4) x * cut z x -
      gaussianPDFReal b (1/4) x * t x) :=
    (pdf_integrable b (cut_test z)).sub (pdf_integrable b ht)
  have di : Integrable D := (hi 1).sub ((hi 0).const_mul _)
  have hp (b : ℝ) (f : ℝ → ℝ) : power b f = ∫ x, gaussianPDFReal b (1/4) x * f x :=
    integral_gaussianReal_eq_integral_smul (by norm_num : (1/4:ℝ≥0) ≠ 0)
  have val : ∫ x, D x = power 1 (cut z) - power 1 t -
      lr z * (power 0 (cut z) - power 0 t) := by
    unfold D
    rw [integral_sub (hi 1) ((hi 0).const_mul _), integral_const_mul,
      integral_sub (pdf_integrable 1 (cut_test z)) (pdf_integrable 1 ht),
      integral_sub (pdf_integrable 0 (cut_test z)) (pdf_integrable 0 ht)]
    simp only [hp]
  have nn := integral_nonneg hn (μ := volume)
  refine ⟨by linarith, fun eq => ?_⟩
  have hz : D =ᵐ[volume] 0 := (integral_eq_zero_iff_of_nonneg hn di).mp (by linarith)
  have ne : ∀ᵐ x : ℝ ∂volume, x ≠ z := by simp [ae_iff]
  filter_upwards [hz, ne] with x hx hne
  change D x = 0 at hx
  rw [fac] at hx
  exact (sub_eq_zero.mp ((mul_eq_zero.mp hx).resolve_left
    (mul_ne_zero (sub_ne_zero.mpr (hm.injective.ne hne)) (hd x).ne'))).symm

theorem ideal_best_advantage :
    IsGreatest {v | ∃ t, Test t ∧ power 1 t - power 0 t = v} central := by
  refine ⟨⟨_, cut_test (1/2), ideal_step_advantage⟩, ?_⟩
  rintro v ⟨t, ht, rfl⟩
  have h := (ideal_threshold_unique (1/2) ht).1
  rw [show lr (1/2) = 1 by norm_num [lr], one_mul, one_mul, ideal_step_advantage] at h
  exact h

/-- At Δ = 1, σ = 1/2, ρ = 2, μ = 2, the lattice point lies strictly
above every ideal ROC point of no larger size, even allowing randomization. -/
theorem lattice_zcdp_vs_ideal_gaussian_separation :
    (ZCDP 2 (lattice 0) (lattice 1) ∧ ZCDP 2 (lattice 1) (lattice 0)) ∧
    3/4 < powerZ 1 step - powerZ 0 step ∧
    ∀ t, Test t → power 1 t - power 0 t < 3/4 ∧
      (power 0 t ≤ powerZ 0 step → power 1 t < powerZ 1 step) := by
  have hl : 3/4 < powerZ 1 step - powerZ 0 step := by
    rw [lattice_step_advantage]
    exact lattice_central_mass
  refine ⟨(lattice_exact_charge 2).mpr le_rfl, hl, fun t ht => ?_⟩
  have hi := (ideal_best_advantage.2 ⟨t, ht, rfl⟩).trans_lt ideal_central_bound
  exact ⟨hi, fun h => by linarith⟩

/-! ## Rounding as a channel and the strict converse -/

theorem round_measurable : Measurable (round : ℝ → ℤ) := by
  simp_rw [show (round : ℝ → ℤ) = (fun x : ℝ => ⌊x + 1/2⌋) from funext round_eq]
  exact Int.measurable_floor.comp (measurable_id.add_const _)

def rounded (b : ℝ) : Measure ℤ := (ideal b).map round

theorem rounded_cell (b : ℝ) (k : ℤ) :
    (rounded b).real {k} = (ideal b).real (Ico ((k:ℝ)-1/2) (k+1/2)) := by
  unfold rounded
  rw [measureReal_def, Measure.map_apply round_measurable (measurableSet_singleton _)]
  have h : (round : ℝ → ℤ) ⁻¹' {k} = Ico ((k:ℝ)-1/2) (k+1/2) := by
    ext x
    simp only [mem_preimage, mem_singleton_iff, round_eq, Int.floor_eq_iff, mem_Ico]
    constructor <;> rintro ⟨ha,hb⟩ <;> constructor <;> linarith
  rw [h]
  rfl

/-- The zero atom separates the three laws after embedding the integers into the reals. -/
theorem discrete_vs_continuous_witness :
    (ideal 0).real {0} = 0 ∧ 0 < (rounded 0).real {0} ∧
      (rounded 0).real {0} < 3/4 ∧ 3/4 < lattice 0 0 := by
  have ha : NullSingletonClass (ideal 0) := nullSingletonClass_gaussianReal (by norm_num)
  have hc : (rounded 0).real {0} = central := by
    rw [rounded_cell]
    simp [central, neg_div]
  rw [hc]
  refine ⟨by simp [measureReal_def], ?_, ideal_central_bound, lattice_central_mass⟩
  have h : ideal 0 (Ico (-1/2) (1/2)) ≠ 0 := by
    intro hz
    have ht := gaussianReal_absolutelyContinuous' 0 (show (1/4:ℝ≥0) ≠ 0 by norm_num) hz
    norm_num [Real.volume_Ico] at ht
  exact ENNReal.toReal_pos h (by unfold ideal; finiteness)

/-- Lifting any randomized integer test preserves both size and power. -/
theorem rounded_postprocess (f : ℤ → ℝ) (hf : ∀ k, f k ∈ Icc (0:ℝ) 1) :
    Test (f ∘ round) ∧ ∀ b, (∫ k, f k ∂rounded b) = power b (f ∘ round) := by
  refine ⟨⟨(measurable_of_countable f).comp round_measurable, fun x => hf _⟩, fun b => ?_⟩
  exact integral_map round_measurable.aemeasurable
    (measurable_of_countable f).aestronglyMeasurable

/-- The midpoint is a cell edge, so unit-slope advantage survives rounding exactly. -/
theorem rounded_midpoint :
    (∫ k, step k ∂rounded 1) - (∫ k, step k ∂rounded 0) = central := by
  have h := (rounded_postprocess step (by
    intro k
    unfold step
    split <;> norm_num)).2
  have he : step ∘ (round : ℝ → ℤ) = cut (1/2) := by
    funext x
    have hh : 1 ≤ round x ↔ 1/2 ≤ x := by
      rw [round_eq, Int.le_floor, Int.cast_one]
      constructor <;> intro ht <;> linarith
    simp [Function.comp, step, cut, Set.indicator, hh]
  rw [h, h, he, ideal_step_advantage]

/-- A threshold through the interior of the zero cell cannot be realized by
any randomized test of the rounded observation. -/
theorem rounded_strict_loss (f : ℤ → ℝ) (hf : ∀ k, f k ∈ Icc (0:ℝ) 1) :
    (∫ k, f k ∂rounded 1) - lr 0 * (∫ k, f k ∂rounded 0) <
      power 1 (cut 0) - lr 0 * power 0 (cut 0) := by
  obtain ⟨ht, hp⟩ := rounded_postprocess f hf
  rw [hp, hp]
  obtain ⟨h, he⟩ := ideal_threshold_unique 0 ht
  apply lt_of_le_of_ne h
  intro eq
  have hn := he eq
  rw [Filter.EventuallyEq, ae_iff] at hn
  have hh (x : ℝ) (h₁ : -1/2 < x) (h₂ : x < 1/2) : round x = 0 := by
    rw [round_eq, Int.floor_eq_iff, Int.cast_zero]
    constructor <;> linarith
  by_cases hf0 : f 0 = 0
  · have hsub : Ioo (0:ℝ) (1/2) ⊆ {x | ¬(f ∘ round) x = cut 0 x} := by
      intro x hx
      simp [hh x (by linarith [hx.1]) hx.2, hf0, cut, hx.1.le]
    exact (isOpen_Ioo.measure_pos volume (nonempty_Ioo.mpr (by norm_num : (0:ℝ) < 1/2))).ne'
      (measure_mono_null hsub hn)
  · have hsub : Ioo (-1/2:ℝ) 0 ⊆ {x | ¬(f ∘ round) x = cut 0 x} := by
      intro x hx
      simp [hh x hx.1 (by linarith [hx.2]), hf0, cut, not_le.mpr hx.2]
    exact (isOpen_Ioo.measure_pos volume (nonempty_Ioo.mpr (by norm_num : (-1/2:ℝ) < 0))).ne'
      (measure_mono_null hsub hn)

/-- All nearest-integer tie conventions, including ties-to-even, agree for positive
variance. This uses atomlessness and does not cover a finite precision generator. -/
theorem nearest_ae_round (b : ℝ) {v : ℝ≥0} (hv : v ≠ 0) (q : ℝ → ℤ)
    (hq : ∀ x, |x - (q x : ℝ)| ≤ 1/2) :
    q =ᵐ[gaussianReal b v] round := by
  have ha : NullSingletonClass (gaussianReal b v) := nullSingletonClass_gaussianReal hv
  have h : ∀ᵐ x : ℝ ∂gaussianReal b v, ∀ k : ℤ, x ≠ (k:ℝ)+1/2 := by
    rw [ae_all_iff]
    intro k
    simp [ae_iff]
  filter_upwards [h] with x hx
  obtain ⟨h₁,h₂⟩ := abs_le.mp (hq x)
  symm
  rw [round_eq, Int.floor_eq_iff]
  exact ⟨by linarith, lt_of_le_of_ne (by linarith) (fun he => hx (q x) (by linarith))⟩

theorem integer_shift_rounding (b : ℝ) (k : ℤ) :
    rounded (b+k) = (rounded b).map (· + k) := by
  unfold rounded ideal
  rw [← gaussianReal_map_add_const (μ := b) (v := 1/4) (k:ℝ),
    Measure.map_map round_measurable (by fun_prop),
    Measure.map_map (measurable_of_countable _) round_measurable]
  congr 1
  funext x
  exact round_add_intCast x k

/-! ## Noise rounding versus inward ledger encoding -/

/-- Nearest integer with half-integer ties resolved towards the even endpoint. -/
def rint (x : ℝ) : ℤ :=
  if x = (⌊x⌋ : ℝ) + 1/2 ∧ ⌊x⌋ % 2 = 0 then ⌊x⌋ else round x

theorem rint_nearest (x : ℝ) : |x - (rint x:ℝ)| ≤ 1/2 := by
  unfold rint
  split
  · next h => rw [abs_le]; constructor <;> linarith [h.1]
  · exact abs_sub_round x

/-- Deterministic half-tick bound after decoding. -/
theorem rounded_gaussian_quantization_bias_bound (x : ℝ) {S : ℝ} (hS : 0 < S) :
    |((rint x:ℝ) - x)/S| ≤ 1/(2*S) := by
  rw [abs_div, abs_of_pos hS, abs_sub_comm, show 1/(2*S) = (1/2)/S by ring]
  exact div_le_div_of_nonneg_right (rint_nearest x) hS.le

theorem tie_obstruction :
    rint (1/2) = 0 ∧ rint (1/2 + 1) ≠ rint (1/2) + 1 ∧
    |((rint (1/2):ℝ) - 1/2)/4| = 1/8 := by
  norm_num [rint, round_eq]

theorem rint_measurable : Measurable rint := by
  unfold rint
  refine Measurable.ite ?_ Int.measurable_floor round_measurable
  exact (measurableSet_eq_fun measurable_id
    (((measurable_of_countable (fun k : ℤ => (k:ℝ))).comp Int.measurable_floor).add_const _)).inter
    ((measurable_of_countable (fun k : ℤ => k%2)).comp Int.measurable_floor
      (measurableSet_singleton 0))

theorem rint_error_integrable (b : ℝ) (v : ℝ≥0) :
    Integrable (fun x => (rint x:ℝ) - x) (gaussianReal b v) := by
  have hm := ((measurable_of_countable (fun k : ℤ => (k:ℝ))).comp rint_measurable).sub
    measurable_id
  refine (integrable_const (1/2:ℝ)).mono' hm.aestronglyMeasurable (ae_of_all _ fun x => ?_)
  rw [Real.norm_eq_abs, abs_sub_comm]
  exact rint_nearest x

/-- The expected absolute error is controlled for any Gaussian variance. -/
theorem expected_absolute_bias (b : ℝ) (v : ℝ≥0) {S : ℝ} (hS : 0 < S) :
    (∫ x, |((rint x:ℝ) - x)/S| ∂gaussianReal b v) ≤ 1/(2*S) := by
  have h := integral_mono ((rint_error_integrable b v).div_const S).abs
    (integrable_const (1/(2*S))) (fun x => rounded_gaussian_quantization_bias_bound x hS)
  simpa using h

/-- The centered law has zero signed rounding bias by reflection. -/
theorem centered_rounding_bias {v : ℝ≥0} (hv : v ≠ 0) :
    ∫ x, ((rint x:ℝ) - x) ∂gaussianReal 0 v = 0 := by
  let f (x : ℝ) := (rint x:ℝ) - x
  have hn : ∀ x : ℝ, |x - ((-rint (-x) : ℤ):ℝ)| ≤ 1/2 := by
    intro x
    rw [Int.cast_neg, ← abs_neg, show -(x - -(rint (-x):ℝ)) = -x - (rint (-x):ℝ) by ring]
    exact rint_nearest (-x)
  have ho : ∀ᵐ x ∂gaussianReal 0 v, f (-x) = - f x := by
    filter_upwards [nearest_ae_round 0 hv (fun x => -rint (-x)) hn,
      nearest_ae_round 0 hv rint rint_nearest] with x hx hy
    have he : -rint (-x) = rint x := hx.trans hy.symm
    have he' : -(rint (-x):ℝ) = (rint x:ℝ) := by exact_mod_cast he
    unfold f
    linarith
  have h : (∫ x, f (-x) ∂gaussianReal 0 v) = ∫ x, f x ∂gaussianReal 0 v := by
    have hm : Measurable f :=
      ((measurable_of_countable (fun k : ℤ => (k:ℝ))).comp rint_measurable).sub measurable_id
    rw [← integral_map measurable_neg.aemeasurable hm.aestronglyMeasurable,
      gaussianReal_map_neg, neg_zero]
  rw [integral_congr_ae ho, integral_neg] at h
  change (∫ x, f x ∂gaussianReal 0 v) = 0
  linarith

/-- Inward rounding of the clean matrix occurs once per record. -/
def inward (x : ℝ) : ℝ := if 0 ≤ x then (⌊x⌋:ℝ) else -(⌊-x⌋:ℝ)

theorem inward_error (x : ℝ) : |inward x - x| < 1 ∧ |inward x| ≤ |x| := by
  have h := Int.floor_le x
  have h' := Int.lt_floor_add_one x
  have hn := Int.floor_le (-x)
  have hn' := Int.lt_floor_add_one (-x)
  unfold inward
  split
  · next hx =>
      have ht : (0:ℝ) ≤ ⌊x⌋ := by exact_mod_cast Int.floor_nonneg.mpr hx
      rw [abs_of_nonneg hx, abs_of_nonneg ht, abs_lt]
      exact ⟨⟨by linarith, by linarith⟩, h⟩
  · next hx =>
      have ht : (0:ℝ) ≤ ⌊-x⌋ := by
        exact_mod_cast Int.floor_nonneg.mpr (show 0 ≤ -x by linarith)
      rw [abs_of_neg (not_le.mp hx), abs_neg, abs_of_nonneg ht, abs_lt]
      exact ⟨⟨by linarith, by linarith⟩, hn⟩

def tickError {N : ℕ} (x : Fin N → ℝ) (w : ℝ) :=
  (∑ i, (inward (x i) - x i)) + ((rint w:ℝ) - w)

theorem ledger_entry_error {N : ℕ} (x : Fin N → ℝ) (w : ℝ) :
    |tickError x w| ≤ (N:ℝ) + 1/2 := by
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    simpa using Finset.sum_le_sum (s := Finset.univ) (fun i _ => (inward_error (x i)).1.le)
  · rw [abs_sub_comm]
    exact rint_nearest w

/-- Full decoded Frobenius bound, including the mirrored entries. -/
theorem ledger_frobenius_bias {p N : ℕ} (X : Fin p × Fin p → Fin N → ℝ)
    (w : Fin p × Fin p → ℝ) {S : ℝ} (hS : 0 < S) :
    Real.sqrt (∑ i, (tickError (X i) (w i)/S)^2) ≤ p*((N:ℝ)+1/2)/S := by
  rw [Real.sqrt_le_iff]
  refine ⟨by positivity, ?_⟩
  calc
    _ ≤ ∑ _i : Fin p × Fin p, (((N:ℝ)+1/2)/S)^2 := by
      refine Finset.sum_le_sum fun i _ => ?_
      rw [← sq_abs]
      apply pow_le_pow_left₀ (abs_nonneg _)
      rw [abs_div, abs_of_pos hS]
      exact div_le_div_of_nonneg_right (ledger_entry_error _ _) hS.le
    _ = _ := by simp [nsmul_eq_mul]; ring

/-! ## Linearized Grassmann loss

In the clean eigenbasis a bottom coordinate x of a top eigenvector obeys
(λ(t) - λ_bottom) x(t) = t (W u(t))_bottom. Its squared bottom-block norm
contributes once to the squared sine loss. No claim of a finite-noise
eigenvector expansion is needed for the tangent calculation.
-/

theorem eigen_coordinate_derivative {d x w : ℝ → ℝ} {d' x' w' : ℝ}
    (hd : HasDerivAt d d' 0) (hx : HasDerivAt x x' 0) (hw : HasDerivAt w w' 0)
    (h0 : x 0 = 0) (hg : 0 < d 0)
    (he : ∀ t, d t * x t = t * w t) : x' = w 0 / d 0 := by
  have eq : d * x = (fun t : ℝ => t) * w := funext he
  have h := hd.mul hx
  rw [eq] at h
  have hu := h.unique ((hasDerivAt_id' (0:ℝ)).mul hw)
  rw [eq_div_iff hg.ne']
  rw [h0] at hu
  linarith

section Moments
variable {Ω : Type} [MeasurableSpace Ω] {P : Measure Ω}
variable {r q : ℕ}

/-- Standard Gaussian second moment transported along any coordinate law. -/
theorem standard_second_moment {Z : Ω → ℝ} (h : HasLaw Z (gaussianReal 0 1) P) :
    Integrable (fun x => Z x ^ 2) P ∧ (∫ x, Z x ^ 2 ∂P) = 1 := by
  have hi : Integrable (fun x : ℝ => x^2) (gaussianReal 0 1) :=
    (memLp_id_gaussianReal' 2 (by norm_num)).integrable_sq
  constructor
  · apply (integrable_map_measure (g := fun x : ℝ => x^2) (by fun_prop)
      h.aemeasurable).mp
    rw [h.map_eq]
    exact hi
  · have hv := variance_fun_id_gaussianReal (μ := 0) (v := 1)
    rw [variance_eq_integral measurable_id'.aemeasurable] at hv
    simp only [integral_id_gaussianReal, sub_zero, NNReal.coe_one] at hv
    exact (h.integral_comp hi.aestronglyMeasurable).trans hv

/-- Index the rectangular cross block once, q = p - r. -/
abbrev Block (r q : ℕ) := Fin r × Fin q

def energy (Z : Block r q → Ω → ℝ) (σ : ℝ) (d : Block r q → ℝ) (ω : Ω) :=
  (∑ i, (σ * Z i ω / d i)^2) / r

def firstRMS (P : Measure Ω) (Z : Block r q → Ω → ℝ) (σ : ℝ) (d : Block r q → ℝ) :=
  Real.sqrt (∫ ω, energy Z σ d ω ∂P)

/-- No independence needed once the off-block marginal moments are known. -/
theorem offblock_second_moment (Z : Block r q → Ω → ℝ)
    (hi : ∀ i, Integrable (fun ω => Z i ω ^ 2) P) (σ : ℝ) (d : Block r q → ℝ) :
    Integrable (energy Z σ d) P ∧
      (∫ ω, energy Z σ d ω ∂P) =
        (∑ i, (σ / d i)^2 * (∫ ω, Z i ω ^ 2 ∂P)) / r := by
  have he (ω : Ω) : energy Z σ d ω = (∑ i, (σ/d i)^2 * Z i ω ^ 2) / r := by
    unfold energy
    congr 1
    exact Finset.sum_congr rfl fun i _ => by ring
  have hj (i : Block r q) (_ : i ∈ Finset.univ) := (hi i).const_mul ((σ/d i)^2)
  constructor
  · simp_rw [show energy Z σ d = _ from funext he]
    exact (integrable_finsetSum _ hj).div_const _
  · simp_rw [he]
    rw [integral_div, integral_finsetSum _ hj]
    simp_rw [integral_const_mul]

def tickSigma (r : ℕ) (S μ : ℝ) := S * Real.sqrt r / μ

/-- Calibration cancels the tick scale and the rank normalization exactly. -/
theorem flat_calibration (q : ℕ) (hr : 0 < r) {S N μ g : ℝ}
    (hS : 0 < S) (hN : 0 < N) (hμ : 0 < μ) (hg : 0 < g) :
    Real.sqrt ((∑ _i : Block r q, (tickSigma r S μ / (S*N*g))^2) / r) =
      Real.sqrt ((r:ℝ)*q) / (N*μ*g) := by
  have hr' : 0 < (r:ℝ) := by exact_mod_cast hr
  have h : ((∑ _i : Block r q, (tickSigma r S μ / (S*N*g))^2) / r) =
      ((r:ℝ)*q) / (N*μ*g)^2 := by
    simp only [Block, tickSigma, Finset.sum_const, Finset.card_univ, Fintype.card_prod,
      Fintype.card_fin, nsmul_eq_mul, Nat.cast_mul, div_pow, mul_pow, Real.sq_sqrt hr'.le]
    field_simp
  rw [h, Real.sqrt_div (by positivity), Real.sqrt_sq (by positivity)]

/-- Sharp first-order RMS upper bound for normalized cross-block second moments ≤ 1. -/
theorem rms_sintheta_first_order_constant (Z : Block r q → Ω → ℝ)
    (hi : ∀ i, Integrable (fun ω => Z i ω ^ 2) P)
    (hm : ∀ i, (∫ ω, Z i ω ^ 2 ∂P) ≤ 1)
    (hr : 0 < r) {S N μ g : ℝ} (hS : 0 < S) (hN : 0 < N)
    (hμ : 0 < μ) (hg : 0 < g) (d : Block r q → ℝ) (hd : ∀ i, S*N*g ≤ d i) :
    firstRMS P Z (tickSigma r S μ) d ≤ Real.sqrt ((r:ℝ)*q) / (N*μ*g) := by
  unfold firstRMS
  rw [(offblock_second_moment Z hi _ _).2, ← flat_calibration q hr hS hN hμ hg]
  apply Real.sqrt_le_sqrt
  apply div_le_div_of_nonneg_right _ (by positivity)
  refine Finset.sum_le_sum fun i _ => ?_
  refine (mul_le_of_le_one_right (sq_nonneg _) (hm i)).trans ?_
  have hs : 0 ≤ tickSigma r S μ := by unfold tickSigma; positivity
  have hp : 0 < S*N*g := by positivity
  exact pow_le_pow_left₀ (div_nonneg hs (hp.le.trans (hd i)))
    (div_le_div_of_nonneg_left hs hp (hd i)) 2

/-- The axis-aligned, flat-gap Gaussian ledger realizes equality at every rank. -/
theorem gaussian_flat_attainment (Z : Block r q → Ω → ℝ)
    (hZ : ∀ i, HasLaw (Z i) (gaussianReal 0 1) P)
    (hr : 0 < r) {S N μ g : ℝ} (hS : 0 < S) (hN : 0 < N)
    (hμ : 0 < μ) (hg : 0 < g) :
    firstRMS P Z (tickSigma r S μ) (fun _ => S*N*g) =
      Real.sqrt ((r:ℝ)*q) / (N*μ*g) := by
  have hs := fun i => standard_second_moment (hZ i)
  unfold firstRMS
  rw [(offblock_second_moment Z (fun i => (hs i).1) _ _).2]
  simp_rw [fun i => (hs i).2, mul_one]
  exact flat_calibration q hr hS hN hμ hg

/-- A bound on the mean normalized sine follows by the variance inequality.
Equality for RMS does not imply equality here. -/
theorem mean_tangent_le_rms [IsProbabilityMeasure P] (Z : Block r q → Ω → ℝ)
    (hi : ∀ i, Integrable (fun ω => Z i ω ^ 2) P) (σ : ℝ) (d : Block r q → ℝ) :
    (∫ ω, Real.sqrt (energy Z σ d ω) ∂P) ≤ firstRMS P Z σ d := by
  let L := fun ω => Real.sqrt (energy Z σ d ω)
  have he (ω) : L ω ^ 2 = energy Z σ d ω :=
    Real.sq_sqrt (div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (by positivity))
  have hi' := (offblock_second_moment Z hi σ d).1
  have hl : MemLp L 2 P := by
    refine (memLp_two_iff_integrable_sq
      (Real.continuous_sqrt.comp_aestronglyMeasurable hi'.aestronglyMeasurable)).mpr ?_
    change Integrable (fun ω => L ω ^ 2) P
    simp_rw [he]
    exact hi'
  have hv := variance_nonneg L P
  rw [variance_eq_sub hl] at hv
  simp only [Pi.pow_apply, he] at hv
  exact (Real.le_sqrt (integral_nonneg fun _ => Real.sqrt_nonneg _)
    (by linarith [sq_nonneg (∫ ω, L ω ∂P)])).mpr (sub_nonneg.mp hv)

def iidBlock (r q : ℕ) : Measure (Block r q → ℝ) :=
  Measure.pi (fun _ : Block r q => gaussianReal 0 1)

theorem iid_block_attains (q : ℕ) (hr : 0 < r) {S N μ g : ℝ}
    (hS : 0 < S) (hN : 0 < N) (hμ : 0 < μ) (hg : 0 < g) :
    firstRMS (iidBlock r q) (fun i ω => ω i) (tickSigma r S μ) (fun _ => S*N*g) =
      Real.sqrt ((r:ℝ)*q) / (N*μ*g) := by
  refine gaussian_flat_attainment _ (fun i => ?_) hr hS hN hμ hg
  exact (measurePreserving_eval (fun _ : Block r q => gaussianReal 0 1) i).hasLaw

/-- Rank two in dimension ten, N = 32, μ = 1/2. -/
theorem rms_witness_2_10 :
    firstRMS (iidBlock 2 8) (fun i ω => ω i) (tickSigma 2 16 (1/2))
      (fun _ => 16*32*1) = 1/4 := by
  rw [iid_block_attains 8 (by decide) (by norm_num) (by norm_num) (by norm_num) (by norm_num)]
  norm_num [show Real.sqrt 16 = 4 by rw [show (16:ℝ) = 4^2 by norm_num, Real.sqrt_sq (by norm_num)]]

/-- Rank four in dimension eight with a half gap. -/
theorem rms_witness_4_8 :
    firstRMS (iidBlock 4 4) (fun i ω => ω i) (tickSigma 4 32 1)
      (fun _ => 32*64*(1/2)) = 1/8 := by
  rw [iid_block_attains 4 (by decide) (by norm_num) (by norm_num) (by norm_num) (by norm_num)]
  norm_num [show Real.sqrt 16 = 4 by rw [show (16:ℝ) = 4^2 by norm_num, Real.sqrt_sq (by norm_num)]]

/-- Keeping the noise fixed but halving the actual gap doubles the tangent.
Using a unit gap without evidence would give a false bound. -/
theorem gap_obstruction :
    firstRMS (iidBlock 4 4) (fun i ω => ω i) (tickSigma 4 32 1)
      (fun _ => 32*64*1) <
    firstRMS (iidBlock 4 4) (fun i ω => ω i) (tickSigma 4 32 1)
      (fun _ => 32*64*(1/2)) := by
  rw [rms_witness_4_8, iid_block_attains 4 (by decide) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num)]
  norm_num [show Real.sqrt 16 = 4 by rw [show (16:ℝ) = 4^2 by norm_num, Real.sqrt_sq (by norm_num)]]

end Moments


/-! ## Rotating a packed symmetric matrix

A mirrored matrix with the same variance on and off the diagonal is not
orthogonally invariant. Use the covariance of unordered pairs explicitly.
-/
section Rotation
variable {Ω : Type} [MeasurableSpace Ω] {P : Measure Ω} {p : ℕ}

abbrev Entry (p : ℕ) := Fin p × Fin p

/-- Second moments of centered unit-variance entries with distinct unordered
pairs uncorrelated. The diagonal is counted once. -/
def PackedMoments (P : Measure Ω) (W : Entry p → Ω → ℝ) : Prop :=
  ∀ i j, Integrable (fun ω => W i ω * W j ω) P ∧
    (∫ ω, W i ω * W j ω ∂P) =
      (if j = i then (1:ℝ) else 0) + (if j = i.swap then 1 else 0) -
        (if j = i ∧ i.1 = i.2 then 1 else 0)

def form (W : Entry p → Ω → ℝ) (u v : Fin p → ℝ) (ω : Ω) :=
  ∑ i : Entry p, (u i.1 * v i.2) * W i ω

theorem packed_quadratic {W : Entry p → Ω → ℝ} (hw : PackedMoments P W)
    (a : Entry p → ℝ) :
    Integrable (fun ω => (∑ i, a i * W i ω)^2) P ∧
    (∫ ω, (∑ i, a i * W i ω)^2 ∂P) =
      ∑ i, (a i ^ 2 + a i * a i.swap - if i.1 = i.2 then a i ^ 2 else 0) := by
  let F (i j : Entry p) (ω : Ω) := a i * a j * (W i ω * W j ω)
  have hi (i j) (_ : j ∈ Finset.univ) : Integrable (F i j) P :=
    (hw i j).1.const_mul _
  have hj (i) (_ : i ∈ Finset.univ) := integrable_finsetSum _ (hi i)
  have he (ω) : (∑ i, a i * W i ω)^2 = ∑ i, ∑ j, F i j ω := by
    rw [sq, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by unfold F; ring
  simp_rw [he]
  refine ⟨integrable_finsetSum _ hj, ?_⟩
  rw [integral_finsetSum _ hj]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum _ (hi i)]
  have ht (j) : (∫ ω, F i j ω ∂P) =
      (if j = i then a i * a j else 0) + (if j = i.swap then a i * a j else 0) -
        (if j = i then (if i.1 = i.2 then a i * a j else 0) else 0) := by
    unfold F
    rw [integral_const_mul, (hw i j).2]
    simp only [mul_sub, mul_add, mul_ite, mul_zero, mul_one, ite_and]
  simp_rw [ht]
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib]
  simp [sq]

/-- Exact orientation correction for orthogonal unit vectors. -/
theorem rotated_cross_moment {W : Entry p → Ω → ℝ} (hw : PackedMoments P W)
    (u v : Fin p → ℝ) (hu : ∑ i, u i ^ 2 = 1) (hv : ∑ i, v i ^ 2 = 1)
    (huv : ∑ i, u i * v i = 0) :
    Integrable (fun ω => form W u v ω ^ 2) P ∧
    (∫ ω, form W u v ω ^ 2 ∂P) = 1 - ∑ i, (u i * v i)^2 := by
  obtain ⟨hi, he⟩ := packed_quadratic hw (fun i => u i.1 * v i.2)
  refine ⟨hi, he.trans ?_⟩
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib,
    Fintype.sum_prod_type, Fintype.sum_prod_type, Fintype.sum_prod_type]
  have ha : (∑ i, ∑ j, (u i * v j)^2) = 1 := by
    simp_rw [mul_pow, ← Finset.mul_sum, hv, mul_one, hu]
  have hb : (∑ i, ∑ j, u i * v j * (u j * v i)) = 0 := by
    have h (i j) : u i * v j * (u j * v i) = (u i * v i) * (u j * v j) := by ring
    simp_rw [h, ← Finset.mul_sum, huv, mul_zero, Finset.sum_const_zero]
  simp only [Prod.swap_prod_mk, ha, hb, add_zero]
  simp

/-- Unit-variance packed noise in any orthonormal eigenbasis gives the same
upper bound. Equality is possible because disjoint supports kill the correction. -/
theorem packed_gaussian_rms_bound {r q : ℕ} {W : Entry p → Ω → ℝ}
    (hw : PackedMoments P W) (u : Fin r → Fin p → ℝ) (v : Fin q → Fin p → ℝ)
    (hu : ∀ a, ∑ i, u a i ^ 2 = 1) (hv : ∀ b, ∑ i, v b i ^ 2 = 1)
    (huv : ∀ a b, ∑ i, u a i * v b i = 0)
    (hr : 0 < r) {S N μ g : ℝ} (hS : 0 < S) (hN : 0 < N)
    (hμ : 0 < μ) (hg : 0 < g) (d : Block r q → ℝ) (hd : ∀ i, S*N*g ≤ d i) :
    firstRMS P (fun i => form W (u i.1) (v i.2)) (tickSigma r S μ) d ≤
      Real.sqrt ((r:ℝ)*q) / (N*μ*g) := by
  have h (i : Block r q) :=
    rotated_cross_moment hw _ _ (hu i.1) (hv i.2) (huv i.1 i.2)
  refine rms_sintheta_first_order_constant _ (fun i => (h i).1) ?_ hr hS hN hμ hg d hd
  intro i
  rw [(h i).2]
  exact sub_le_self _ (Finset.sum_nonneg fun _ _ => sq_nonneg _)


/-- Map each mirrored cell to its single upper-triangle draw. The unused
lower-triangle coordinates of the product space integrate out. -/
def upper (i : Entry p) : Entry p := if i.1 ≤ i.2 then i else i.swap

theorem upper_eq_iff (i j : Entry p) : upper j = upper i ↔ j = i ∨ j = i.swap := by
  rcases i with ⟨a,b⟩
  rcases j with ⟨c,d⟩
  simp only [upper, Prod.swap_prod_mk]
  split_ifs <;> simp only [Prod.mk.injEq] <;> omega

/-- An explicit product of ordinary Gaussian laws realizes the full packed
moment hypothesis, including all off-axis directions. -/
theorem packed_iid_realization (p : ℕ) :
    PackedMoments (iidBlock p p) (fun i ω => ω (upper i)) := by
  let X (i : Entry p) (ω : Entry p → ℝ) := ω i
  let M := Measure.pi (fun _ : Entry p => gaussianReal 0 1)
  have hz (i : Entry p) : HasLaw (X i) (gaussianReal 0 1) M :=
    (measurePreserving_eval (fun _ : Entry p => gaussianReal 0 1) i).hasLaw
  have hm (i : Entry p) := standard_second_moment (hz i)
  have hp (i : Entry p) : AEStronglyMeasurable (X i) M := (hz i).aemeasurable.aestronglyMeasurable
  have hi (i : Entry p) : Integrable (X i) M :=
    ((memLp_two_iff_integrable_sq (hp i)).mpr (hm i).1).integrable (by norm_num)
  have he (i : Entry p) : (∫ ω, X i ω ∂M) = 0 :=
    ((hz i).integral_comp (f := id) (by fun_prop)).trans integral_id_gaussianReal
  have hd : iIndepFun X M := iIndepFun_pi
    (μ := fun _ : Entry p => gaussianReal 0 1) (X := fun _ => id)
    (fun _ => measurable_id.aemeasurable)
  have pair (i j : Entry p) :
      Integrable (fun ω => X i ω * X j ω) M ∧
        (∫ ω, X i ω * X j ω ∂M) = if j = i then 1 else 0 := by
    by_cases h : j = i
    · subst j
      simpa [sq] using hm i
    · rw [ite_eq_right h]
      have hh := hd.indepFun (Ne.symm h)
      refine ⟨hh.integrable_mul (hi i) (hi j), ?_⟩
      exact (hh.integral_mul_eq_mul_integral (hp i) (hp j)).trans (by rw [he, zero_mul])
  intro i j
  refine ⟨(pair (upper i) (upper j)).1, (pair (upper i) (upper j)).2.trans ?_⟩
  simp only [upper_eq_iff]
  have hs : i.swap = i ↔ i.1 = i.2 := by
    rcases i with ⟨a,b⟩
    simp only [Prod.swap_prod_mk, Prod.mk.injEq]
    exact ⟨fun h => h.2, fun h => ⟨h.symm,h⟩⟩
  by_cases h : j = i
  · subst j
    by_cases hx : i.1 = i.2
    · simp [hx, hs.mpr hx]
    · simp [hx, Ne.symm (mt hs.mp hx)]
  · simp [h]

theorem iid_packed_rms {r q : ℕ} (u : Fin r → Fin p → ℝ) (v : Fin q → Fin p → ℝ)
    (hu : ∀ a, ∑ i, u a i ^ 2 = 1) (hv : ∀ b, ∑ i, v b i ^ 2 = 1)
    (huv : ∀ a b, ∑ i, u a i * v b i = 0)
    (hr : 0 < r) {S N μ g : ℝ} (hS : 0 < S) (hN : 0 < N)
    (hμ : 0 < μ) (hg : 0 < g) (d : Block r q → ℝ) (hd : ∀ i, S*N*g ≤ d i) :
    firstRMS (iidBlock p p) (fun i => form (fun j ω => ω (upper j)) (u i.1) (v i.2))
      (tickSigma r S μ) d ≤ Real.sqrt ((r:ℝ)*q) / (N*μ*g) :=
  packed_gaussian_rms_bound (packed_iid_realization p) u v hu hv huv hr hS hN hμ hg d hd

end Rotation

/-! ## Exact testing comparisons -/

theorem rint_gaussian_law (b : ℝ) {v : ℝ≥0} (hv : v ≠ 0) :
    (gaussianReal b v).map rint = (gaussianReal b v).map round :=
  Measure.map_congr (nearest_ae_round b hv rint rint_nearest)

theorem integer_center_rint (k : ℤ) {v : ℝ≥0} (hv : v ≠ 0) :
    ((gaussianReal 0 v).map rint).map (· + k) = (gaussianReal k v).map round := by
  rw [rint_gaussian_law 0 hv]
  have h : gaussianReal k v = (gaussianReal 0 v).map (· + (k:ℝ)) := by
    rw [gaussianReal_map_add_const, zero_add]
  rw [h, Measure.map_map (measurable_of_countable _) round_measurable,
    Measure.map_map round_measurable (by fun_prop)]
  congr 1
  funext x
  exact (round_add_intCast x k).symm

theorem lattice_best_advantage :
    IsGreatest {a | ∃ f : ℤ → ℝ, (∀ k, f k ∈ Icc (0:ℝ) 1) ∧
      powerZ 1 f - powerZ 0 f = a} (lattice 0 0) := by
  have ht (k) : step k ∈ Icc (0:ℝ) 1 := by unfold step; split <;> norm_num
  refine ⟨⟨step, ht, lattice_step_advantage⟩, ?_⟩
  rintro _ ⟨f,hf,rfl⟩
  have hs (k : ℤ) (t : ℤ → ℝ) (h : ∀ z, t z ∈ Icc (0:ℝ) 1) :
      Summable (fun z => lattice k z * t z) := by
    have hp (z) : 0 ≤ lattice k z := (dg_pos (by norm_num) k z).le
    exact Summable.of_nonneg_of_le (fun z => mul_nonneg (hp z) (h z).1)
      (fun z => mul_le_of_le_one_right (hp z) (h z).2)
      (lattice_probability (s := 1/2) (by norm_num) k).summable
  rw [← lattice_step_advantage]
  unfold powerZ
  rw [← (hs 1 f hf).tsum_sub (hs 0 f hf), ← (hs 1 step ht).tsum_sub (hs 0 step ht)]
  refine ((hs 1 f hf).sub (hs 0 f hf)).tsum_le_tsum (fun z => ?_)
    ((hs 1 step ht).sub (hs 0 step ht))
  simp only [← sub_mul]
  have hz : lattice 0 z ≤ lattice 1 z ↔ 1 ≤ z := by
    unfold lattice dg
    rw [theta_int_shift, theta_int_shift, div_le_div_iff_of_pos_right
      (theta_zero_pos (by norm_num))]
    unfold kern
    rw [Real.exp_le_exp]
    push_cast
    constructor
    · intro h
      by_contra! hn
      have hh : (z:ℝ) ≤ 0 := by exact_mod_cast (show z ≤ 0 by omega)
      nlinarith
    · intro h
      have hh : (1:ℝ) ≤ z := by exact_mod_cast h
      nlinarith
  unfold step
  split
  · next h => exact mul_le_mul_of_nonneg_left (hf z).2 (sub_nonneg.mpr (hz.mpr h))
  · next h => exact mul_le_mul_of_nonpos_left (hf z).1 (sub_nonpos.mpr (not_le.mp (mt hz.mp h)).le)

theorem rounded_best_advantage :
    IsGreatest {a | ∃ f : ℤ → ℝ, (∀ k, f k ∈ Icc (0:ℝ) 1) ∧
      (∫ k, f k ∂rounded 1) - (∫ k, f k ∂rounded 0) = a} central := by
  refine ⟨⟨step, fun k => by unfold step; split <;> norm_num, rounded_midpoint⟩, ?_⟩
  rintro _ ⟨f,hf,rfl⟩
  obtain ⟨ht, hp⟩ := rounded_postprocess f hf
  rw [hp, hp]
  exact ideal_best_advantage.2 ⟨_, ht, rfl⟩

end V8M22

#print axioms V8M22.kern_pos
#print axioms V8M22.summable_gauss
#print axioms V8M22.summable_kern_zero
#print axioms V8M22.theta_nonneg
#print axioms V8M22.theta_zero_pos
#print axioms V8M22.theta_int_shift
#print axioms V8M22.dg_sum_one
#print axioms V8M22.dg_pos
#print axioms V8M22.rpow_div_pair
#print axioms V8M22.renyi_exponent
#print axioms V8M22.dg_moment
#print axioms V8M22.dg_moment_int
#print axioms V8M22.dual_term_re
#print axioms V8M22.shifted_sum_le
#print axioms V8M22.theta_le_zero
#print axioms V8M22.summable_shift
#print axioms V8M22.mixed_summable
#print axioms V8M22.moment_upper
#print axioms V8M22.lattice_probability
#print axioms V8M22.lattice_charge_iff
#print axioms V8M22.lattice_exact_charge
#print axioms V8M22.lattice_central_mass
#print axioms V8M22.lattice_shift
#print axioms V8M22.lattice_step_advantage
#print axioms V8M22.cut_test
#print axioms V8M22.ideal_translate
#print axioms V8M22.ideal_step_advantage
#print axioms V8M22.ideal_central_bound
#print axioms V8M22.pdf_ratio
#print axioms V8M22.pdf_integrable
#print axioms V8M22.ideal_threshold_unique
#print axioms V8M22.ideal_best_advantage
#print axioms V8M22.lattice_zcdp_vs_ideal_gaussian_separation
#print axioms V8M22.round_measurable
#print axioms V8M22.rounded_cell
#print axioms V8M22.discrete_vs_continuous_witness
#print axioms V8M22.rounded_postprocess
#print axioms V8M22.rounded_midpoint
#print axioms V8M22.rounded_strict_loss
#print axioms V8M22.nearest_ae_round
#print axioms V8M22.integer_shift_rounding
#print axioms V8M22.rint_nearest
#print axioms V8M22.rounded_gaussian_quantization_bias_bound
#print axioms V8M22.tie_obstruction
#print axioms V8M22.rint_measurable
#print axioms V8M22.rint_error_integrable
#print axioms V8M22.expected_absolute_bias
#print axioms V8M22.centered_rounding_bias
#print axioms V8M22.inward_error
#print axioms V8M22.ledger_entry_error
#print axioms V8M22.ledger_frobenius_bias
#print axioms V8M22.eigen_coordinate_derivative
#print axioms V8M22.standard_second_moment
#print axioms V8M22.offblock_second_moment
#print axioms V8M22.flat_calibration
#print axioms V8M22.rms_sintheta_first_order_constant
#print axioms V8M22.gaussian_flat_attainment
#print axioms V8M22.mean_tangent_le_rms
#print axioms V8M22.iid_block_attains
#print axioms V8M22.rms_witness_2_10
#print axioms V8M22.rms_witness_4_8
#print axioms V8M22.gap_obstruction
#print axioms V8M22.packed_quadratic
#print axioms V8M22.rotated_cross_moment
#print axioms V8M22.packed_gaussian_rms_bound
#print axioms V8M22.upper_eq_iff
#print axioms V8M22.packed_iid_realization
#print axioms V8M22.iid_packed_rms
#print axioms V8M22.rint_gaussian_law
#print axioms V8M22.integer_center_rint
#print axioms V8M22.lattice_best_advantage
#print axioms V8M22.rounded_best_advantage
