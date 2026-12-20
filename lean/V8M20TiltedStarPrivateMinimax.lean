import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.CDF
import Mathlib.LinearAlgebra.Trace
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Ring

/-!
# Tilted projector stars and exact private decoding

The star game charges classification error only at depth t. Edge privacy tests every
randomized label statistic, in both directions. The normal calculation adapts the
O4 Track-A scout's integral proof. No analytic ROC hypotheses are supplied by callers.
All probabilities in this file refer to the ideal real experiment.
-/

set_option autoImplicit false
noncomputable section
namespace V8M20
open MeasureTheory ProbabilityTheory Set Filter Matrix
open scoped NNReal Topology Matrix

section Normal
def Phi (t : ℝ) := (gaussianReal 0 1).real (Ici (-t))
def cut (z : ℝ) := (Ici z).indicator (1 : ℝ → ℝ)
def hit (μ : ℝ) (f : ℝ → ℝ) := ∫ x, f x ∂gaussianReal μ 1
def Test (f : ℝ → ℝ) := Measurable f ∧ ∀ x, f x ∈ Icc (0:ℝ) 1

private theorem cut_test (z : ℝ) : Test (cut z) := by
  refine ⟨measurable_const.indicator measurableSet_Ici, fun x => ?_⟩
  by_cases h : z ≤ x <;> simp [cut, Set.indicator, h]

private theorem cut_hit (μ z : ℝ) : hit μ (cut z) = Phi (μ-z) := by
  have eq : gaussianReal μ 1 = (gaussianReal 0 1).map (· + μ) := by
    rw [gaussianReal_map_add_const, zero_add]
  unfold hit cut Phi
  rw [integral_indicator_one measurableSet_Ici, eq, measureReal_def, measureReal_def,
    Measure.map_apply (by fun_prop) measurableSet_Ici]
  have hs : (fun x : ℝ => x + μ) ⁻¹' Ici z = Ici (-(μ-z)) := by
    ext x
    simp only [mem_preimage, mem_Ici]
    constructor <;> intro h <;> linarith
  rw [hs]

def ratio (μ x : ℝ) := Real.exp (μ*x-μ^2/2)
private theorem pdf_ratio (μ x : ℝ) :
    gaussianPDFReal μ 1 x = ratio μ x * gaussianPDFReal 0 1 x := by
  simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero, ratio]
  rw [mul_left_comm (Real.exp _), ← Real.exp_add]
  congr 2
  ring

private theorem hit_pdf (μ : ℝ) (f : ℝ → ℝ) :
    hit μ f = ∫ x, gaussianPDFReal μ 1 x * f x :=
  integral_gaussianReal_eq_integral_smul (by norm_num : (1:ℝ≥0) ≠ 0)

private theorem pdf_int (μ : ℝ) {f : ℝ → ℝ} (hf : Test f) :
    Integrable (fun x => gaussianPDFReal μ 1 x * f x) := by
  refine (integrable_gaussianPDFReal μ 1).mul_bdd (c := 1) hf.1.aestronglyMeasurable
    (ae_of_all _ fun x => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (hf.2 x).1]
  exact (hf.2 x).2

/-- Integrated NP slack and the equality case on the continuous observation space. -/
theorem gaussian_unique {μ : ℝ} (hμ : 0 < μ) (z : ℝ) {f : ℝ → ℝ}
    (hf : Test f) (hsize : hit 0 f ≤ hit 0 (cut z)) :
    hit μ f ≤ hit μ (cut z) ∧
    (hit μ f = hit μ (cut z) → f =ᵐ[volume] cut z) := by
  let w := ratio μ z
  let D (x : ℝ) := gaussianPDFReal μ 1 x * cut z x - gaussianPDFReal μ 1 x * f x -
    w * (gaussianPDFReal 0 1 x * cut z x - gaussianPDFReal 0 1 x * f x)
  have hw : 0 < w := Real.exp_pos _
  have fac (x) : D x = (ratio μ x - ratio μ z) * gaussianPDFReal 0 1 x * (cut z x - f x) := by
    unfold D w
    rw [pdf_ratio μ x]
    ring
  have rm : StrictMono (ratio μ) := fun _ _ h =>
    Real.exp_lt_exp.mpr (by linarith [mul_lt_mul_of_pos_left h hμ])
  have den (x) := gaussianPDFReal_pos 0 1 x (by norm_num)
  have nn : 0 ≤ D := by
    intro x
    change 0 ≤ D x
    rw [fac]
    rcases le_or_gt z x with h | h
    · have e : cut z x = 1 := by simp [cut, h]
      rw [e]
      exact mul_nonneg (mul_nonneg (sub_nonneg.mpr (rm.monotone h)) (den x).le)
        (sub_nonneg.mpr (hf.2 x).2)
    · have e : cut z x = 0 := by simp [cut, not_le.mpr h]
      rw [e]
      exact mul_nonneg_of_nonpos_of_nonpos
        (mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (rm h).le) (den x).le)
        (sub_nonpos.mpr (hf.2 x).1)
  have hi (m) : Integrable (fun x => gaussianPDFReal m 1 x * cut z x -
      gaussianPDFReal m 1 x * f x) := (pdf_int m (cut_test z)).sub (pdf_int m hf)
  have di : Integrable D := (hi μ).sub ((hi 0).const_mul w)
  have val : ∫ x, D x = hit μ (cut z) - hit μ f - w * (hit 0 (cut z) - hit 0 f) := by
    unfold D
    rw [integral_sub (hi μ) ((hi 0).const_mul w), integral_const_mul,
      integral_sub (pdf_int μ (cut_test z)) (pdf_int μ hf),
      integral_sub (pdf_int 0 (cut_test z)) (pdf_int 0 hf)]
    simp only [hit_pdf]
  have nonneg := integral_nonneg nn (μ := volume)
  have cost := mul_nonneg hw.le (sub_nonneg.mpr hsize)
  refine ⟨by linarith, fun eq => ?_⟩
  have hz : D =ᵐ[volume] 0 := (integral_eq_zero_iff_of_nonneg nn di).mp (by linarith)
  have ne : ∀ᵐ x : ℝ ∂volume, x ≠ z := by simp [ae_iff]
  filter_upwards [hz, ne] with x hx hne
  change D x = 0 at hx
  rw [fac] at hx
  exact (sub_eq_zero.mp ((mul_eq_zero.mp hx).resolve_left
    (mul_ne_zero (sub_ne_zero.mpr (rm.injective.ne hne)) (den x).ne'))).symm


theorem phi_cdf : Phi = ⇑(cdf (gaussianReal 0 1)) := by
  funext z
  have h : (gaussianReal 0 1).map (fun x : ℝ => -x) = gaussianReal 0 1 := by
    rw [gaussianReal_map_neg, neg_zero]
  rw [cdf_eq_real, ← h, measureReal_def, Measure.map_apply measurable_neg measurableSet_Iic]
  have he : (fun x : ℝ => -x) ⁻¹' Iic z = Ici (-z) := by
    ext x
    simp only [mem_preimage, mem_Iic, mem_Ici]
    constructor <;> intro h' <;> linarith
  rw [he]
  rfl

theorem phi_continuous : Continuous Phi := by
  let _ : NullSingletonClass (gaussianReal 0 1) :=
    nullSingletonClass_gaussianReal (by norm_num)
  rw [phi_cdf, continuous_iff_continuousAt]
  intro x
  let F := cdf (gaussianReal 0 1)
  have h := F.measure_singleton x
  rw [show F.measure = gaussianReal 0 1 from measure_cdf _, measure_singleton,
    eq_comm, ENNReal.ofReal_eq_zero, sub_nonpos] at h
  exact F.mono.continuousAt_iff_leftLim_eq_rightLim.mpr
    ((F.mono.leftLim_le (le_refl x)).antisymm h |>.trans
      (F.right_continuous x).rightLim_eq.symm)

theorem phi_strict : StrictMono Phi := by
  rw [phi_cdf]
  intro x y h
  have hp := (gaussianReal_absolutelyContinuous' 0 (by norm_num : (1:ℝ≥0) ≠ 0)).pos_mono
    (show 0 < volume (Ioc x y) by rw [Real.volume_Ioc, ENNReal.ofReal_pos]; exact sub_pos.mpr h)
  rw [← measure_cdf (gaussianReal 0 1), StieltjesFunction.measure_Ioc,
    ENNReal.ofReal_pos, sub_pos] at hp
  exact hp

theorem phi_interior (z : ℝ) : Phi z ∈ Ioo (0:ℝ) 1 := by
  have h := phi_strict
  rw [phi_cdf] at h ⊢
  exact ⟨(cdf_nonneg _ (z-1)).trans_lt (h (by linarith)),
    (h (show z < z+1 by linarith)).trans_le (cdf_le_one _ _)⟩

theorem phi_neg (z : ℝ) : Phi (-z) = 1 - Phi z := by
  let _ : NullSingletonClass (gaussianReal 0 1) :=
    nullSingletonClass_gaussianReal (by norm_num)
  have h : Phi z = (gaussianReal 0 1).real (Iic z) := by rw [phi_cdf, cdf_eq_real]
  rw [h, ← probReal_compl_eq_one_sub measurableSet_Iic, compl_Iic]
  unfold Phi
  rw [neg_neg, measureReal_def, measureReal_def, measure_congr Ioi_ae_eq_Ici]

def quantile (p : ℝ) : ℝ := Function.invFun Phi p

theorem phi_quantile {p : ℝ} (hp : p ∈ Ioo (0:ℝ) 1) : Phi (quantile p) = p := by
  apply Function.invFun_eq
  have lo : Tendsto Phi atBot (𝓝 0) := phi_cdf.symm ▸ tendsto_cdf_atBot (gaussianReal 0 1)
  have hi : Tendsto Phi atTop (𝓝 1) := phi_cdf.symm ▸ tendsto_cdf_atTop (gaussianReal 0 1)
  obtain ⟨a, ha⟩ := (lo.eventually (gt_mem_nhds hp.1)).exists
  obtain ⟨b, hb⟩ := (hi.eventually (lt_mem_nhds hp.2)).exists
  exact intermediate_value_univ a b phi_continuous ⟨le_of_lt ha, le_of_lt hb⟩

/-- Quantile form of the full Gaussian testing envelope, including size zero by a limit. -/
def Envelope (μ a b : ℝ) : Prop := ∀ z, a ≤ Phi z → b ≤ Phi (z + μ)

theorem Envelope.strict {μ a b z : ℝ} (h : Envelope μ a b) (ha : a < Phi z) :
    b < Phi (z + μ) := by
  have ht : Tendsto Phi (𝓝[<] z) (𝓝 (Phi z)) :=
    phi_continuous.continuousAt.continuousWithinAt
  obtain ⟨x, hx, hz⟩ := ((ht.eventually (lt_mem_nhds ha)).and
    (eventually_mem_nhdsWithin (s := Iio z))).exists
  exact (h x (le_of_lt hx)).trans_lt (phi_strict (add_lt_add_left hz μ))

theorem Envelope.reverse {μ a b : ℝ} (h : Envelope μ (1-a) (1-b)) :
    Envelope μ b a := by
  intro z hb
  by_contra! ha
  have h' := h.strict (z := -(z+μ)) (by rw [phi_neg]; linarith)
  rw [show -(z+μ)+μ = -z by ring, phi_neg] at h'
  linarith

theorem gaussian_envelope {μ : ℝ} (hm : 0 ≤ μ) {f : ℝ → ℝ} (hf : Test f) :
    Envelope μ (hit 0 f) (hit μ f) := by
  intro z hs
  rcases hm.eq_or_lt with he | h
  · subst μ
    simpa using hs
  have hh : hit 0 f ≤ hit 0 (cut (-z)) := by simpa [cut_hit] using hs
  simpa only [cut_hit, sub_neg_eq_add, add_comm μ z] using (gaussian_unique h (-z) hf hh).1

/-- Conditional rejection probabilities A and B on the two sides of one Gaussian cut. -/
theorem gaussian_bins {μ A B : ℝ} (hm : 0 ≤ μ) (hA : A ∈ Icc (0:ℝ) 1)
    (hB : B ∈ Icc (0:ℝ) 1) (z : ℝ) :
    Envelope μ (Phi z * A + (1-Phi z)*B) (Phi (z+μ)*A + (1-Phi (z+μ))*B) := by
  let f := fun x => B + (A-B)*cut (-z) x
  have hf : Test f := by
    refine ⟨measurable_const.add (measurable_const.mul (cut_test _).1), fun x => ?_⟩
    by_cases hx : -z ≤ x
    · simpa [f, cut, hx] using hA
    · simpa [f, cut, hx] using hB
  have he (m : ℝ) : hit m f = Phi (z+m)*A + (1-Phi (z+m))*B := by
    have hc : Integrable (cut (-z)) (gaussianReal m 1) :=
      (integrable_const 1).indicator measurableSet_Ici
    unfold hit f
    rw [integral_add (integrable_const _) (hc.const_mul _), integral_const_mul,
      integral_const, probReal_univ, one_smul]
    have hc' := cut_hit m (-z)
    unfold hit at hc'
    rw [hc', sub_neg_eq_add, add_comm m z]
    ring
  have h := gaussian_envelope hm hf
  rw [he, he, add_zero] at h
  exact h

end Normal

section Decoder

variable {M t : ℕ} {μ : ℝ}
abbrev Row (M : ℕ) := Fin M → ℝ
abbrev Channel (M : ℕ) := Fin M → ℕ → Row M

def Law (p : Row M) : Prop := (∀ k, 0 ≤ p k) ∧ ∑ k, p k = 1
def expect (p f : Row M) : ℝ := ∑ k, p k * f k

def EdgeGDP (μ : ℝ) (p q : Row M) : Prop :=
  ∀ f : Row M, (∀ k, f k ∈ Icc (0:ℝ) 1) →
    Envelope μ (expect p f) (expect q f) ∧ Envelope μ (expect q f) (expect p f)

/-- Depth zero is a single vertex. Values beyond t are unused. -/
structure PrivateStar (μ : ℝ) (t : ℕ) (K : Channel M) : Prop where
  law : ∀ i j, j ≤ t → Law (K i j)
  center : ∀ i k, K i 0 = K k 0
  edge : ∀ i j, j < t → EdgeGDP μ (K i j) (K i (j+1))

def binRow (i : Fin M) (a : ℝ) : Row M :=
  fun k => if k = i then a else (1-a)/((M:ℝ)-1)

def others (i : Fin M) (f : Row M) : ℝ :=
  (∑ k ∈ Finset.univ.erase i, f k) / ((M:ℝ)-1)

private theorem card_others (i : Fin M) :
    ((Finset.univ.erase i).card : ℝ) = (M:ℝ)-1 := by
  have hm : 1 ≤ M := Nat.succ_le_of_lt (lt_of_le_of_lt (Nat.zero_le _) i.isLt)
  rw [Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_fin,
    Nat.cast_sub hm, Nat.cast_one]

theorem others_bounds (hm : 1 < M) (i : Fin M) {f : Row M}
    (hf : ∀ k, f k ∈ Icc (0:ℝ) 1) : others i f ∈ Icc (0:ℝ) 1 := by
  have h : (0:ℝ) < M-1 := sub_pos.mpr (by exact_mod_cast hm)
  refine ⟨div_nonneg (Finset.sum_nonneg fun k _ => (hf k).1) h.le,
    (div_le_one h).mpr ?_⟩
  have hb := Finset.sum_le_sum (s := Finset.univ.erase i) (fun k _ => (hf k).2)
  simpa only [Finset.sum_const, nsmul_eq_mul, mul_one, card_others] using hb

theorem bin_expect (i : Fin M) (a : ℝ) (f : Row M) :
    expect (binRow i a) f = a * f i + (1-a) * others i f := by
  unfold expect
  rw [← Finset.sum_erase_add _ _ (Finset.mem_univ i), add_comm]
  have e : ∑ k ∈ Finset.univ.erase i, binRow i a k * f k =
      ∑ k ∈ Finset.univ.erase i, (1-a)/((M:ℝ)-1) * f k :=
    Finset.sum_congr rfl fun k hk => by rw [binRow, ite_eq_right (Finset.mem_erase.mp hk).1]
  rw [e, ← Finset.mul_sum]
  simp only [binRow, ite_true, others]
  ring

theorem bin_law (hm : 1 < M) (i : Fin M) {a : ℝ} (ha : a ∈ Icc (0:ℝ) 1) :
    Law (binRow i a) := by
  have h : (0:ℝ) < M-1 := sub_pos.mpr (by exact_mod_cast hm)
  constructor
  · intro k
    unfold binRow
    split
    · exact ha.1
    · exact div_nonneg (sub_nonneg.mpr ha.2) h.le
  · have he := bin_expect i a (fun _ => 1)
    simp only [expect, others, Finset.sum_const, nsmul_eq_mul, mul_one, card_others,
      div_self h.ne'] at he
    linarith

theorem gaussian_bin_edge (hm : 1 < M) (hμ : 0 ≤ μ) (i : Fin M) (z : ℝ) :
    EdgeGDP μ (binRow i (Phi z)) (binRow i (Phi (z+μ))) := by
  intro f hf
  rw [bin_expect, bin_expect]
  have hB := others_bounds hm i hf
  refine ⟨gaussian_bins hμ (hf i) hB z, Envelope.reverse ?_⟩
  have co (a : ℝ) (ha : a ∈ Icc (0:ℝ) 1) : 1-a ∈ Icc (0:ℝ) 1 :=
    ⟨sub_nonneg.mpr ha.2, sub_le_self _ ha.1⟩
  have eq (x : ℝ) : 1-(x*f i+(1-x)*others i f) =
      x*(1-f i)+(1-x)*(1-others i f) := by ring
  rw [eq, eq]
  exact gaussian_bins hμ (co _ (hf i)) (co _ hB) z

def score (M : ℕ) (μ : ℝ) (j : ℕ) : ℝ := quantile (1/(M:ℝ)) + j*μ
def gaussianStar (M : ℕ) (μ : ℝ) : Channel M :=
  fun i j => binRow i (Phi (score M μ j))

theorem score_zero (hm : 1 < M) (μ : ℝ) : Phi (score M μ 0) = 1/(M:ℝ) := by
  have h : (1:ℝ) < M := by exact_mod_cast hm
  simp only [score, Nat.cast_zero, zero_mul, add_zero]
  exact phi_quantile ⟨by positivity, (div_lt_one (by positivity)).mpr h⟩

theorem gaussian_star_private (hm : 1 < M) (hμ : 0 ≤ μ) (t : ℕ) :
    PrivateStar μ t (gaussianStar M μ) := by
  have hp : (1:ℝ) < M := by exact_mod_cast hm
  have hn : (M:ℝ) ≠ 0 := by linarith
  have hd : (M:ℝ)-1 ≠ 0 := by linarith
  have eq : (1-1/(M:ℝ))/((M:ℝ)-1) = 1/(M:ℝ) := by field_simp
  refine ⟨fun i _ _ => bin_law hm i (Ioo_subset_Icc_self (phi_interior _)), ?_, ?_⟩
  · intro i k
    funext l
    simp only [gaussianStar, binRow, score_zero hm, eq, ite_self]
  · intro i j _
    have he : score M μ (j+1) = score M μ j + μ := by unfold score; push_cast; ring
    unfold gaussianStar
    rw [he]
    exact gaussian_bin_edge hm hμ i _

theorem edge_cell {p q : Row M} (h : EdgeGDP μ p q) (i : Fin M) :
    Envelope μ (p i) (q i) := by
  have he := (h (fun k => if k = i then 1 else 0)
    (fun k => by by_cases e : k = i <;> simp [e])).1
  simpa [expect] using he

/-- Composition uses one cell throughout the path, including the gapless vertices. -/
theorem path_power {a : ℕ → ℝ} (h : ∀ j, j < t → Envelope μ (a j) (a (j+1)))
    (z : ℝ) (h0 : a 0 ≤ Phi z) :
    a t ≤ Phi (z + t*μ) ∧ (a 0 < Phi z → a t < Phi (z + t*μ)) := by
  induction t with
  | zero => simpa using And.intro h0 (fun h' : a 0 < Phi z => h')
  | succ t ih =>
    have v := ih (fun j hj => h j (by omega))
    have he := h t (by omega)
    rw [show z + ((t+1:ℕ):ℝ)*μ = z + t*μ + μ by push_cast; ring]
    exact ⟨he _ v.1, fun hs => he.strict (v.2 hs)⟩

theorem small_cell (hm : 1 < M) {b : Row M} (h : ∑ i, b i ≤ 1) :
    ∃ i, b i ≤ 1/(M:ℝ) := by
  have hp : (0:ℝ) < M := by exact_mod_cast (show 0 < M by omega)
  have hne : (Finset.univ : Finset (Fin M)).Nonempty :=
    ⟨⟨0, by omega⟩, Finset.mem_univ _⟩
  by_contra! hh
  have he := Finset.sum_lt_sum_of_nonempty hne (fun i _ => hh i)
  exact (not_lt.mpr h) (by simpa [hp.ne'] using he)

theorem disjoint_path_lower (hm : 1 < M) {a : Fin M → ℕ → ℝ}
    (hs : ∑ i, a i 0 ≤ 1)
    (hedge : ∀ i j, j < t → Envelope μ (a i j) (a i (j+1))) :
    ∃ i, 1 - Phi (score M μ t) ≤ 1 - a i t := by
  obtain ⟨i, hi⟩ := small_cell hm (b := fun i => a i 0) hs
  rw [← score_zero hm μ] at hi
  simp only [score, Nat.cast_zero, zero_mul, add_zero] at hi
  exact ⟨i, sub_le_sub_left (path_power (hedge i) _ hi).1 _⟩

theorem center_total (hm : 1 < M) {K : Channel M} (h : PrivateStar μ t K) :
    ∑ i, K i 0 i = 1 := by
  let k : Fin M := ⟨0, by omega⟩
  exact (Finset.sum_congr rfl (fun i _ => congrFun (h.center i k) i)).trans
    (h.law k 0 (Nat.zero_le _)).2

/-- Equality forces all center masses and the diagonal of every endpoint row. -/
theorem star_optimal_masses (hm : 1 < M) {K : Channel M} (h : PrivateStar μ t K)
    (ho : ∀ i, 1 - K i t i ≤ 1 - Phi (score M μ t)) :
    ∀ i, K i 0 i = 1/(M:ℝ) ∧ K i t i = Phi (score M μ t) := by
  have h0 : Phi (quantile (1/(M:ℝ))) = 1/(M:ℝ) := by simpa [score] using score_zero hm μ
  have path (i : Fin M) := path_power (a := fun j => K i j i)
    (fun j hj => edge_cell (h.edge i j hj) i) (quantile (1/(M:ℝ)))
  have hle (i : Fin M) : 1/(M:ℝ) ≤ K i 0 i := by
    by_contra! he
    rw [← h0] at he
    exact (not_lt.mpr (show Phi (score M μ t) ≤ K i t i by linarith [ho i])) ((path i he.le).2 he)
  have hp : (0:ℝ) < M := by exact_mod_cast (show 0 < M by omega)
  have hs : (∑ _i : Fin M, 1/(M:ℝ)) = ∑ i, K i 0 i := by
    rw [center_total hm h]
    simp [hp.ne']
  intro i
  have e := ((Finset.sum_eq_sum_iff_of_le (fun j _ => hle j)).mp hs i (Finset.mem_univ _)).symm
  exact ⟨e, (path i (e.trans h0.symm).le).1.antisymm (show Phi (score M μ t) ≤ K i t i by linarith [ho i])⟩

def worst (hm : 1 < M) (t : ℕ) (K : Channel M) : ℝ :=
  Finset.univ.sup' (show (Finset.univ : Finset (Fin M)).Nonempty from
    ⟨⟨0, by omega⟩, Finset.mem_univ _⟩) (fun i => 1 - K i t i)

theorem star_lower (hm : 1 < M) {K : Channel M} (h : PrivateStar μ t K) :
    1 - Phi (score M μ t) ≤ worst hm t K := by
  obtain ⟨i, hi⟩ := disjoint_path_lower (a := fun i j => K i j i)
    hm (center_total hm h).le (fun i j hj => edge_cell (h.edge i j hj) i)
  exact hi.trans (Finset.le_sup' (fun k => 1 - K k t k) (Finset.mem_univ i))

theorem star_gaussian_attains (hm : 1 < M) (hμ : 0 ≤ μ) (t : ℕ) :
    worst hm t (gaussianStar M μ) = 1 - Phi (score M μ t) := by
  refine le_antisymm ?_ (star_lower hm (gaussian_star_private hm hμ t))
  apply Finset.sup'_le
  intro i _
  simp [gaussianStar, binRow]

theorem star_private_decoding_exact_value (hm : 1 < M) (hμ : 0 ≤ μ) (t : ℕ) :
    IsLeast {e : ℝ | ∃ K : Channel M, PrivateStar μ t K ∧ worst hm t K = e}
      (1 - Phi (quantile (1/(M:ℝ)) + t*μ)) := by
  refine ⟨⟨gaussianStar M μ, gaussian_star_private hm hμ t, star_gaussian_attains hm hμ t⟩, ?_⟩
  rintro e ⟨K, h, rfl⟩
  exact star_lower hm h

/-- Eight copies of the entire output space pass every edge test and defeat the floor. -/
theorem overlapping_cells_countermodel (hμ : 0 ≤ μ) (t : ℕ) :
    (∀ _i : Fin 8, ∀ _j : ℕ, Envelope μ 1 1) ∧
    (1:ℝ) < ∑ _i : Fin 8, (1:ℝ) ∧
    ¬ (∃ _i : Fin 8, 1 - Phi (score 8 μ t) ≤ 1 - 1) := by
  refine ⟨fun _ _ z h => h.trans (phi_strict.monotone (le_add_of_nonneg_right hμ)),
    by norm_num, ?_⟩
  rintro ⟨_, he⟩
  linarith [(phi_interior (score 8 μ t)).2]

end Decoder

section Geometry

abbrev Mat (ι : Type) := Matrix ι ι ℝ
variable {ι : Type} [Fintype ι] {r : ℕ}

/-- Matrix rank is the dimension of the range. -/
def Projector (r : ℕ) (P : Mat ι) : Prop := Pᵀ = P ∧ P * P = P ∧ P.rank = r

theorem idempotent_rank [DecidableEq ι] {P : Mat ι} (h : P * P = P) : P.trace = (P.rank : ℝ) := by
  have he : IsIdempotentElem P.toLin' := by
    change P.toLin' ∘ₗ P.toLin' = P.toLin'
    rw [← Matrix.toLin'_mul, h]
  have ht := ((LinearMap.isProj_range_iff_isIdempotentElem _).mpr he).trace
  rw [Matrix.trace_toLin'_eq, Matrix.toLin'_apply'] at ht
  exact ht

theorem Projector.dual [DecidableEq ι] {P : Mat ι} (hp : Projector r P) (hr : r ≤ Fintype.card ι) :
    Projector (Fintype.card ι - r) (1-P) := by
  have hi : (1-P)*(1-P) = 1-P := by
    rw [sub_mul, one_mul, mul_sub, mul_one, hp.2.1, sub_self, sub_zero]
  refine ⟨by rw [transpose_sub, transpose_one, hp.1], hi, ?_⟩
  apply Nat.cast_injective (R := ℝ)
  rw [← idempotent_rank hi, trace_sub, trace_one, idempotent_rank hp.2.1,
    hp.2.2, Nat.cast_sub hr]

abbrev Word (s : ℕ) := Fin s → Bool
abbrev Axes (s e : ℕ) := (Fin 2 × Fin s) ⊕ Fin e
variable {s e b t : ℕ}

def signBit (a : Bool) : ℝ := if a then 1 else -1
def plane (a : Bool) (x y : ℝ) : Mat (Fin 2) :=
  !![(1+x)/2, signBit a * y/2; signBit a * y/2, (1-x)/2]

private theorem plane_symm (a : Bool) (x y : ℝ) : (plane a x y)ᵀ = plane a x y := by
  ext i j
  fin_cases i <;> fin_cases j <;> rfl

private theorem plane_trace (a : Bool) (x y : ℝ) : (plane a x y).trace = 1 := by
  simp [trace_fin_two, plane]
  ring

private theorem plane_sq (a : Bool) {x y : ℝ} (h : x^2 + y^2 = 1) :
    plane a x y * plane a x y = plane a x y := by
  unfold plane
  rw [mul_fin_two]
  ext i j
  fin_cases i <;> fin_cases j <;> cases a <;> norm_num [signBit] <;> nlinarith

def panel (e : ℕ) (w : Word s) (x y : ℝ) : Mat (Axes s e) :=
  fromBlocks (blockDiagonal (fun i => plane (w i) x y)) 0 0 0

theorem panel_projector (e : ℕ) (w : Word s) {x y : ℝ} (h : x^2 + y^2 = 1) :
    Projector s (panel e w x y) := by
  have hi : panel e w x y * panel e w x y = panel e w x y := by
    simp only [panel, fromBlocks_multiply, ← blockDiagonal_mul, Matrix.mul_zero, Matrix.zero_mul,
      add_zero, plane_sq _ h]
  refine ⟨?_, hi, ?_⟩
  · simp only [panel, fromBlocks_transpose, transpose_zero, blockDiagonal_transpose, plane_symm]
  · have ht : (panel e w x y).trace =
        (blockDiagonal (fun i => plane (w i) x y)).trace := by
      simp [panel, Matrix.trace, Fintype.sum_sum_type]
    apply Nat.cast_injective (R := ℝ)
    rw [← idempotent_rank hi, ht, trace_blockDiagonal]
    simp [plane_trace]

def gap (b t : ℕ) := Real.sqrt ((b:ℝ)^2 + (t:ℝ)^2)
def upper (b t : ℕ) := ((b:ℝ) + t + gap b t)/2
def lower (b t : ℕ) := ((b:ℝ) + t - gap b t)/2

theorem gap_sq (b t : ℕ) : gap b t ^ 2 = (b:ℝ)^2 + (t:ℝ)^2 :=
  Real.sq_sqrt (by positivity)

theorem gap_bounds (b : ℕ) (ht : 0 < t) :
    0 < gap b t ∧ ((b:ℝ)+t)/2 ≤ gap b t ∧ gap b t ≤ (b:ℝ)+t ∧
      0 ≤ lower b t ∧ lower b t < upper b t ∧ upper b t - lower b t = gap b t := by
  have hp : 0 < gap b t := by unfold gap; positivity
  have hb : (0:ℝ) ≤ b := by positivity
  have ht' : (0:ℝ) < t := by positivity
  have hu : gap b t ≤ (b:ℝ)+t := by nlinarith [gap_sq b t]
  refine ⟨hp, ?_, hu, ?_⟩
  · nlinarith [gap_sq b t, sq_nonneg ((b:ℝ)-t)]
  · unfold lower upper
    exact ⟨by linarith, by linarith, by ring⟩

def anchor (s e : ℕ) := panel e (fun _ : Fin s => false) 1 0
def tilt (e : ℕ) (w : Word s) := panel e w 0 1
def target (e b t : ℕ) (w : Word s) := panel e w (b / gap b t) (t / gap b t)

theorem target_projector (e b : ℕ) (ht : 0 < t) (w : Word s) :
    Projector s (target e b t w) := by
  apply panel_projector
  rw [div_pow, div_pow, ← add_div, ← gap_sq, div_self (pow_ne_zero _ (gap_bounds b ht).1.ne')]

def mixture (b t : ℕ) (a : Bool) : Mat (Fin 2) :=
  (b:ℝ) • plane false 1 0 + (t:ℝ) • plane a 0 1

open Polynomial in
theorem plane_spectrum (b t : ℕ) (a : Bool) :
    (mixture b t a).charpoly = (X - C (upper b t)) * (X - C (lower b t)) := by
  have ht : (mixture b t a).trace = upper b t + lower b t := by
    rw [mixture, trace_add, trace_smul, trace_smul, plane_trace, plane_trace]
    simp only [upper, lower, smul_eq_mul]
    ring
  have hd : (mixture b t a).det = upper b t * lower b t := by
    rw [det_fin_two]
    cases a <;> norm_num [mixture, plane, signBit, upper, lower] <;> nlinarith [gap_sq b t]
  rw [charpoly_fin_two, ht, hd, map_add, map_mul]
  ring

theorem plane_splitting (b : ℕ) (ht : 0 < t) (a : Bool) :
    mixture b t a = (gap b t) • plane a (b / gap b t) (t / gap b t) +
      (lower b t) • (1 : Mat (Fin 2)) := by
  have hn := (gap_bounds b ht).1.ne'
  ext i j
  fin_cases i <;> fin_cases j <;> norm_num [mixture, plane, lower, Matrix.one_apply] <;>
    field_simp <;> ring

open Polynomial in
theorem block_spectrum (b t : ℕ) (w : Word s) :
    (blockDiagonal (fun i => mixture b t (w i))).charpoly =
      (X - C (upper b t))^s * (X - C (lower b t))^s := by
  have he : (blockDiagonal (fun i => mixture b t (w i))).charmatrix =
      blockDiagonal (fun i => (mixture b t (w i)).charmatrix) := by
    ext ⟨i,k⟩ ⟨j,l⟩
    by_cases h : k = l
    · subst l
      simp [charmatrix_apply, diagonal_apply, blockDiagonal_apply]
    · simp [blockDiagonal_apply, h]
  rw [charpoly, he, det_blockDiagonal]
  change (∏ i, (mixture b t (w i)).charpoly) = _
  simp [plane_spectrum, mul_pow]

/-- b fixed live records and t initially empty records. A replacement is two edits. -/
abbrev Slot (b t : ℕ) := Fin b ⊕ Fin t
def path (e b t : ℕ) (w : Word s) (j : ℕ) : Slot b t → Mat (Axes s e)
  | .inl _ => anchor s e
  | .inr k => if k.val < j then tilt e w else 0

def ZeroStep {α : Type} (D E : α → Mat ι) : Prop :=
  ∃ k, D k = 0 ∧ E k ≠ 0 ∧ ∀ l, l ≠ k → D l = E l

def hamming {α : Type} [Fintype α] (D E : α → Mat ι) : ℕ := by
  classical
  exact ∑ k, if D k = E k then 0 else 1

theorem path_center (e b t : ℕ) (v w : Word s) :
    path e b t v 0 = path e b t w 0 := by
  funext k
  cases k <;> simp [path]

theorem tilt_nonzero (e : ℕ) (hs : 0 < s) (w : Word s) : tilt e w ≠ 0 := by
  intro he
  have hp : Projector s (tilt e w) := panel_projector _ _ (by norm_num)
  have h := hp.2.2
  rw [he, Matrix.rank_zero] at h
  exact hs.ne h

theorem path_step (e b : ℕ) (hs : 0 < s) (w : Word s) {j : ℕ} (hj : j < t) :
    ZeroStep (path e b t w j) (path e b t w (j+1)) := by
  refine ⟨Sum.inr ⟨j,hj⟩, by simp [path], by simpa [path] using tilt_nonzero e hs w, ?_⟩
  rintro (k|k) h
  · rfl
  · have hn : k.val ≠ j := fun he => h (congrArg Sum.inr (Fin.ext he))
    simp only [path]
    simp only [show k.val < j + 1 ↔ k.val < j by omega]

theorem path_length (e b t : ℕ) (hs : 0 < s) (w : Word s) :
    hamming (path e b t w 0) (path e b t w t) = t := by
  classical
  simp [hamming, Fintype.sum_sum_type, path, (tilt_nonzero e hs w).symm]

theorem path_records (e b t : ℕ) (w : Word s) (j : ℕ) (k : Slot b t) :
    (path e b t w j k = 0 ∨ Projector s (path e b t w j k)) ∧
      Projector s (path e b t w t k) := by
  have ha : Projector s (anchor s e) := panel_projector _ _ (by norm_num)
  have hw : Projector s (tilt e w) := panel_projector _ _ (by norm_num)
  cases k with
  | inl k => exact ⟨Or.inr ha, ha⟩
  | inr k =>
    by_cases h : k.val < j <;> simp [path, h, k.isLt, hw]

def pooled (e b t : ℕ) (w : Word s) := ∑ k, path e b t w t k

theorem endpoint_sum (e b t : ℕ) (w : Word s) :
    pooled e b t w = fromBlocks (blockDiagonal (fun i => mixture b t (w i))) 0 0 0 := by
  simp only [pooled, Fintype.sum_sum_type, path, Fin.isLt, ite_true, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, anchor, tilt, panel, ← Nat.cast_smul_eq_nsmul ℝ,
    fromBlocks_smul, smul_zero, fromBlocks_add, add_zero, ← blockDiagonal_smul,
    ← blockDiagonal_add]
  rfl

theorem target_eigen (e b : ℕ) (ht : 0 < t) (w : Word s) :
    pooled e b t w * target e b t w = upper b t • target e b t w := by
  have h : (b / gap b t)^2 + (t / gap b t)^2 = 1 := by
    rw [div_pow, div_pow, ← add_div, ← gap_sq, div_self (pow_ne_zero _ (gap_bounds b ht).1.ne')]
  have hp (a : Bool) : mixture b t a * plane a (b / gap b t) (t / gap b t) =
      upper b t • plane a (b / gap b t) (t / gap b t) := by
    rw [plane_splitting b ht, add_mul, smul_mul_assoc, smul_mul_assoc, one_mul,
      plane_sq _ h, ← add_smul, show gap b t + lower b t = upper b t by
        unfold lower upper; ring]
  rw [endpoint_sum, target, panel, fromBlocks_multiply, fromBlocks_smul]
  simp only [← blockDiagonal_mul, hp, Matrix.zero_mul, Matrix.mul_zero, add_zero, smul_zero,
    ← blockDiagonal_smul]
  rfl

open Polynomial in
theorem endpoint_spectrum (e b t : ℕ) (w : Word s) :
    (pooled e b t w).charpoly =
      (X - C (upper b t))^s * (X - C (lower b t))^s * X^e := by
  rw [endpoint_sum, charpoly_fromBlocks_zero₁₂, block_spectrum, charpoly_zero,
    Fintype.card_fin]

/-- Different words are separated in a specific matrix entry, hence also in
operator and Frobenius norms. The entry difference is t/H, with H ≤ N. -/
theorem target_separation (e b : ℕ) (ht : 0 < t) {w v : Word s} (hne : w ≠ v) :
    ∃ i j, (t:ℝ) / ((b:ℝ)+t) ≤ |target e b t w i j - target e b t v i j| := by
  obtain ⟨k,hk⟩ := Function.ne_iff.mp hne
  refine ⟨Sum.inl (0,k), Sum.inl (1,k), ?_⟩
  have hp := (gap_bounds b ht).1
  have ht' : (0:ℝ) < t := by positivity
  have he : |target e b t w (.inl (0,k)) (.inl (1,k)) -
      target e b t v (.inl (0,k)) (.inl (1,k))| = t / gap b t := by
    simp only [target, panel, fromBlocks_apply₁₁, blockDiagonal_apply_eq]
    cases ha : w k <;> cases hb : v k <;> simp [ha, hb] at hk
    · simp [plane, signBit]
      rw [show -(↑t / gap b t) / 2 - ↑t / gap b t / 2 = -(↑t / gap b t) by ring,
        abs_neg, abs_of_pos (by positivity)]
    · simp [plane, signBit]
      rw [show ↑t / gap b t / 2 - -(↑t / gap b t) / 2 = ↑t / gap b t by ring,
        abs_of_pos (by positivity)]
  rw [he]
  exact div_le_div_of_nonneg_left ht'.le hp (gap_bounds b ht).2.2.1

open Polynomial in
/-- A full spectral certificate. The two roots U > L ≥ 0 both have s factors,
with e further zero roots. The top space has the full multiplicity s. -/
def Packing (s e b t : ℕ) : Prop :=
  Fintype.card (Word s) = 2^s ∧
  Fintype.card (Axes s e) = 2*s+e ∧
  Fintype.card (Slot b t) = b+t ∧
  0 ≤ lower b t ∧ lower b t < upper b t ∧
  upper b t - lower b t = gap b t ∧ ((b:ℝ)+t)/2 ≤ gap b t ∧
  (∀ w : Word s,
    (∀ v, path e b t v 0 = path e b t w 0) ∧
    (∀ j, j < t → ZeroStep (path e b t w j) (path e b t w (j+1))) ∧
    hamming (path e b t w 0) (path e b t w t) = t ∧
    (∀ j k, (path e b t w j k = 0 ∨ Projector s (path e b t w j k)) ∧
      Projector s (path e b t w t k)) ∧
    (pooled e b t w).charpoly =
      (X - C (upper b t))^s * (X - C (lower b t))^s * X^e ∧
    Projector s (target e b t w) ∧
    pooled e b t w * target e b t w = upper b t • target e b t w) ∧
  (∀ w v : Word s, w ≠ v → ∃ i j,
    (t:ℝ) / ((b:ℝ)+t) ≤ |target e b t w i j - target e b t v i j|)

theorem tilted_star_packing_realizable (hs : 0 < s) (e b : ℕ) (ht : 0 < t) :
    Packing s e b t := by
  obtain ⟨_,hl,_,hn,hlt,he⟩ := gap_bounds b ht
  refine ⟨by simp [Word], by simp [Axes], by simp [Slot],
    hn, hlt, he, hl, fun w => ?_, fun _ _ hv => target_separation e b ht hv⟩
  exact ⟨fun v => path_center e b t v w, fun _ h => path_step e b hs w h,
    path_length e b t hs w, path_records e b t w, endpoint_spectrum e b t w,
    target_projector e b ht w, target_eigen e b ht w⟩

theorem packing_eight : Packing 3 2 3 4 ∧ Fintype.card (Word 3) = 8 ∧ gap 3 4 = 5 := by
  refine ⟨tilted_star_packing_realizable (by decide) _ _ (by decide),
    by simp [Word], ?_⟩
  norm_num [gap, Real.sqrt_eq_iff_mul_self_eq]

theorem packing_sixteen : Packing 4 3 5 12 ∧ Fintype.card (Word 4) = 16 ∧ gap 5 12 = 13 := by
  refine ⟨tilted_star_packing_realizable (by decide) _ _ (by decide),
    by simp [Word], ?_⟩
  norm_num [gap, Real.sqrt_eq_iff_mul_self_eq]

theorem packing_8_16_witnesses :
    (Packing 3 2 3 4 ∧ Fintype.card (Word 3) = 8 ∧ gap 3 4 = 5) ∧
    (Packing 4 3 5 12 ∧ Fintype.card (Word 4) = 16 ∧ gap 5 12 = 13) :=
  ⟨packing_eight, packing_sixteen⟩

end Geometry

section DualLedger
variable {ι : Type} [Fintype ι] {r s p : ℕ}

def energy (A : Mat ι) := ∑ i, ∑ j, (A i j)^2

theorem energy_nonneg (A : Mat ι) : 0 ≤ energy A :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem energy_trace (A : Mat ι) : energy A = (A * Aᵀ).trace := by
  simp [energy, Matrix.trace, Matrix.mul_apply, sq]

theorem projector_energy [DecidableEq ι] {P : Mat ι} (hp : Projector r P) : energy P = (r:ℝ) := by
  rw [energy_trace, hp.1, hp.2.1, idempotent_rank hp.2.1, hp.2.2]

theorem trace_cauchy (A B : Mat ι) :
    (A * B).trace ^ 2 ≤ energy A * energy B := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun x : ι × ι => A x.1 x.2) (fun x => B x.2 x.1)
  simp only [Fintype.sum_prod_type] at h
  rw [Finset.sum_comm (f := fun i j => (B j i)^2)] at h
  simpa only [Matrix.trace, diag_apply, Matrix.mul_apply, energy] using h

variable [DecidableEq ι]

/-- None is an unused public slot, and contributes no identity matrix. -/
def dualDeposit : Option (Mat ι) → Mat ι
  | none => 0
  | some P => 1-P

theorem dual_sensitivity {P : Mat ι} (hp : Projector r P) (hr : r ≤ Fintype.card ι) :
    dualDeposit (ι := ι) none = 0 ∧ Projector (Fintype.card ι-r) (dualDeposit (some P)) ∧
    energy (dualDeposit (some P) - dualDeposit none) = ((Fintype.card ι-r : ℕ):ℝ) :=
  ⟨rfl, hp.dual hr, by rw [dualDeposit, sub_zero]; exact projector_energy (hp.dual hr)⟩

omit [Fintype ι] in
theorem dual_full_sum {α : Type} [Fintype α] (D : α → Mat ι) :
    (∑ k, dualDeposit (some (D k))) =
      (Fintype.card α : ℝ) • (1 : Mat ι) - ∑ k, D k := by
  simp only [dualDeposit, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
    Nat.cast_smul_eq_nsmul]

def Best (s : ℕ) (A Q : Mat ι) : Prop :=
  Projector s Q ∧ ∀ P, Projector s P → (A*P).trace ≤ (A*Q).trace

theorem complement_objective (A : Mat ι) (c : ℝ) {P : Mat ι} (hp : Projector s P) :
    ((c • (1 : Mat ι)-A) * (1-P)).trace =
      c * ((Fintype.card ι:ℝ)-s) - A.trace + (A*P).trace := by
  rw [sub_mul, smul_mul_assoc, one_mul, mul_sub, mul_one, trace_sub, trace_smul,
    trace_sub, trace_sub, trace_one, idempotent_rank hp.2.1, hp.2.2, smul_eq_mul]
  ring

/-- A Ky Fan optimizer transfers exactly, including in the presence of ties. -/
theorem best_dual {A Q : Mat ι} (h : Best s A Q) (c : ℝ) (hs : s ≤ Fintype.card ι) :
    Best (Fintype.card ι-s) (c • (1 : Mat ι)-A) (1-Q) := by
  refine ⟨h.1.dual hs, fun P hp => ?_⟩
  have hp' := hp.dual (Nat.sub_le _ _)
  rw [Nat.sub_sub_self hs] at hp'
  have he := complement_objective A c hp'
  rw [sub_sub_cancel] at he
  rw [he, complement_objective A c h.1]
  exact add_le_add_right (h.2 _ hp') _

/-- Squared operator-radius bound written in Frobenius form. -/
def NoiseCap (W : Mat ι) (ρ : ℝ) : Prop :=
  ∀ X, energy (W * X) ≤ ρ * energy X

/-- Variational form of a clean gap at least N/2. -/
def Margin (N : ℝ) (s : ℕ) (A P : Mat ι) : Prop :=
  ∀ Q, Projector s Q → N * energy (P-Q) ≤ 4*((A*P).trace - (A*Q).trace)

theorem energy_difference {P Q : Mat ι} (hp : Projector s P) (hq : Projector s Q) :
    energy (P-Q) = 2*((s:ℝ) - (P*Q).trace) := by
  rw [energy_trace, transpose_sub, hp.1, hq.1, sub_mul, mul_sub, mul_sub, hp.2.1, hq.2.1,
    trace_sub, trace_sub, trace_sub, trace_mul_comm Q P, idempotent_rank hp.2.1,
    idempotent_rank hq.2.1, hp.2.2, hq.2.2]
  ring

theorem repeated_margin {N : ℝ} (hn : 0 ≤ N) {P : Mat ι} (hp : Projector s P) :
    Margin N s (N • P) P := by
  intro Q hq
  have he := energy_nonneg (P-Q)
  rw [energy_difference hp hq] at he ⊢
  rw [smul_mul_assoc, hp.2.1, smul_mul_assoc, trace_smul, trace_smul,
    idempotent_rank hp.2.1, hp.2.2, smul_eq_mul, smul_eq_mul]
  nlinarith [mul_nonneg hn he]

theorem noise_trace {W P Q : Mat ι} {ρ : ℝ} (hw : Wᵀ = W)
    (hn : NoiseCap W ρ) (hp : Projector s P) (hq : Projector s Q) :
    (W * (Q-P)).trace ^ 2 ≤ 4 * (ρ*s) * energy (P-Q) := by
  have h1 := (trace_cauchy (W*Q) (P-Q)).trans
    (mul_le_mul_of_nonneg_right (hn Q) (energy_nonneg _))
  have h2 := (trace_cauchy (P*W) (P-Q)).trans
    (mul_le_mul_of_nonneg_right (by
      rw [show energy (P*W) = energy (W*P) by
        rw [energy_trace, energy_trace, transpose_mul, transpose_mul, hw, hp.1,
          trace_mul_comm (P*W)]]
      exact hn P : energy (P*W) ≤ ρ * energy P) (energy_nonneg _))
  rw [projector_energy hq] at h1
  rw [projector_energy hp] at h2
  have he : (W * (Q-P)).trace =
      -((W*Q*(P-Q)).trace + (P*W*(P-Q)).trace) := by
    rw [← trace_mul_cycle W (P-Q) P, mul_sub W Q P, mul_sub (W*Q), mul_assoc W Q Q,
      hq.2.1, mul_sub W P Q, sub_mul, mul_assoc W P P, hp.2.1, trace_sub, trace_sub, trace_sub]
    ring
  rw [he]
  nlinarith only [h1, h2, sq_nonneg ((W*Q*(P-Q)).trace - (P*W*(P-Q)).trace)]

theorem perturbation_bound {N ρ : ℝ} {A W P Q : Mat ι} (hn : 0 ≤ N)
    (hr : 0 ≤ ρ) (hp : Projector s P) (hg : Margin N s A P)
    (hw : Wᵀ = W) (hc : NoiseCap W ρ) (hq : Best s (A+W) Q) :
    N^2 * energy (P-Q) ≤ 64 * ρ * s := by
  have hu := hq.2 P hp
  rw [add_mul, add_mul, trace_add, trace_add] at hu
  have hl : N * energy (P-Q) ≤ 4 * (W * (Q-P)).trace := by
    rw [mul_sub, trace_sub]
    linarith [hg Q hq.1]
  rcases (energy_nonneg (P-Q)).eq_or_lt with h | h
  · rw [← h, mul_zero]
    positivity
  apply le_of_mul_le_mul_right _ h
  nlinarith only [pow_le_pow_left₀ (mul_nonneg hn h.le) hl 2, noise_trace hw hc hp hq.1]

theorem dual_dimension (hr : r ≤ p) (hh : p < 2*r) :
    r*(p-r) ≤ (p-r)*p ∧ (p-r)*p ≤ 2*(r*(p-r)) := by
  constructor
  · rw [mul_comm r]
    exact Nat.mul_le_mul_left _ hr
  · rw [← mul_assoc, mul_comm (p-r)]
    exact Nat.mul_le_mul_right _ hh.le

/-- Deterministic dual upper bound. The noise event is explicit. Dividing the
last inequality by 2s gives squared RMS sine at most 64 C² r(p-r)/(Nμ)². -/
theorem complement_dual_ledger_match {A W P Q : Mat ι} {N μ C ρ : ℝ}
    (hr : r < Fintype.card ι) (hh : Fintype.card ι < 2*r)
    (hn : 0 < N) (hm : 0 < μ) (hρ : 0 ≤ ρ)
    (hp : Projector (Fintype.card ι-r) P) (hg : Margin N (Fintype.card ι-r) A P)
    (hw : Wᵀ = W) (hc : NoiseCap W ρ)
    (hb : μ^2 * ρ ≤ C^2 * ((Fintype.card ι-r : ℕ):ℝ) * Fintype.card ι)
    (hq : Best (Fintype.card ι-r) (A+W) Q) :
    let d := ((Fintype.card ι-r : ℕ):ℝ)
    Best r (N • (1 : Mat ι) - (A+W)) (1-Q) ∧ Projector r (1-P) ∧
    energy ((1-P)-(1-Q)) = energy (P-Q) ∧
    (N*μ)^2 * energy ((1-P)-(1-Q)) ≤ 128*C^2*r*d*d := by
  dsimp only
  have hbest := best_dual hq N (Nat.sub_le _ _)
  have hP := hp.dual (Nat.sub_le _ _)
  rw [Nat.sub_sub_self hr.le] at hbest hP
  have he : energy ((1-P)-(1-Q)) = energy (P-Q) := by
    rw [sub_sub_sub_cancel_left, energy_difference hq.1 hp, energy_difference hp hq.1,
      trace_mul_comm Q P]
  refine ⟨hbest, hP, he, ?_⟩
  rw [he, mul_pow]
  have ha := perturbation_bound hn.le hρ hp hg hw hc hq
  have hd : (Fintype.card ι:ℝ) ≤ 2*r := by exact_mod_cast hh.le
  let d := ((Fintype.card ι-r : ℕ):ℝ)
  have hd0 : 0 ≤ d := by unfold d; positivity
  have ht := mul_le_mul_of_nonneg_left hd (show 0 ≤ C^2*d by positivity)
  have ht' := mul_le_mul_of_nonneg_right (hb.trans ht) hd0
  change N^2 * μ^2 * energy (P-Q) ≤ 128*C^2*r*d*d
  change N^2 * energy (P-Q) ≤ 64 * ρ * d at ha
  nlinarith only [mul_le_mul_of_nonneg_left ha (pow_pos hm 2).le, ht']

theorem primal_overhead_unbounded (k : ℕ) :
    ∃ p r : ℕ, r < p ∧ p < 2*r ∧ k * (r*(p-r)) < r*p := by
  refine ⟨k+3, k+2, by omega, by omega, ?_⟩
  rw [show k+3-(k+2) = 1 by omega]
  nlinarith

end DualLedger

section PackedGame

variable {s e b t M : ℕ}

def Valid (s : ℕ) {ι α : Type} [Fintype ι] (D : α → Mat ι) : Prop :=
  ∀ k, D k = 0 ∨ Projector s (D k)

/-- Every full-graph private label channel restricts to each embedded star. -/
theorem packed_graph_lower (hs : 0 < s) (hm : 1 < M)
    (arm : Fin M ↪ Word s) (μ : ℝ)
    (K : (Slot b t → Mat (Axes s e)) → Row M)
    (hl : ∀ D, Valid s D → Law (K D))
    (hg : ∀ D E, Valid s D → Valid s E → ZeroStep D E → EdgeGDP μ (K D) (K E)) :
    ∃ i, 1 - Phi (score M μ t) ≤ 1 - K (path e b t (arm i) t) i := by
  let L : Channel M := fun i j => K (path e b t (arm i) j)
  have hv (i : Fin M) (j : ℕ) : Valid s (path e b t (arm i) j) :=
    fun k => (path_records e b t (arm i) j k).1
  have h : PrivateStar μ t L :=
    ⟨fun i j _ => hl _ (hv i j), fun i k => congrArg K (path_center e b t _ _),
      fun i j hj => hg _ _ (hv i j) (hv i (j+1)) (path_step e b hs _ hj)⟩
  exact disjoint_path_lower (a := fun i j => L i j i) hm
    (center_total hm h).le (fun i j hj => edge_cell (h.edge i j hj) i)

def supportPanel (s e : ℕ) : Mat (Axes s e) :=
  fromBlocks (1 : Mat (Fin 2 × Fin s)) 0 0 0

theorem pooled_split (e b : ℕ) (ht : 0 < t) (w : Word s) :
    pooled e b t w = gap b t • target e b t w + lower b t • supportPanel s e := by
  rw [endpoint_sum, target, panel, supportPanel, fromBlocks_smul, fromBlocks_smul,
    fromBlocks_add, fromBlocks_inj]
  refine ⟨?_, by simp, by simp, by simp⟩
  rw [← blockDiagonal_one, ← blockDiagonal_smul, ← blockDiagonal_smul, ← blockDiagonal_add]
  exact congrArg blockDiagonal (funext fun i => plane_splitting b ht (w i))

theorem support_trace_le {Q : Mat (Axes s e)} (hq : Projector s Q) :
    (supportPanel s e * Q).trace ≤ (s:ℝ) := by
  let J := supportPanel s e
  have hi : J * J = J := by
    simp [J, supportPanel, fromBlocks_multiply]
  have hj : Jᵀ = J := by simp [J, supportPanel, fromBlocks_transpose]
  have hr : (1-J)*(1-J) = 1-J := by
    rw [sub_mul, one_mul, mul_sub, mul_one, hi, sub_self, sub_zero]
  have h := energy_nonneg ((1-J)*Q)
  rw [energy_trace, transpose_mul, hq.1, transpose_sub, transpose_one, hj,
    ← mul_assoc, mul_assoc (1-J) Q Q, hq.2.1, trace_mul_cycle, hr, sub_mul, one_mul,
    trace_sub, idempotent_rank hq.2.1, hq.2.2, sub_nonneg] at h
  exact h

/-- The actual packed databases satisfy the upper bound's clean margin. -/
theorem tilted_star_margin (e b : ℕ) (ht : 0 < t) (w : Word s) :
    Margin ((b:ℝ)+t) s (pooled e b t w) (target e b t w) := by
  intro Q hq
  have hp := target_projector e b ht w
  have hd := energy_nonneg (target e b t w-Q)
  rw [energy_difference hp hq] at hd ⊢
  rw [target_eigen e b ht, trace_smul, idempotent_rank hp.2.1, hp.2.2,
    pooled_split e b ht, add_mul _ _ Q, smul_mul_assoc, smul_mul_assoc,
    trace_add, trace_smul, trace_smul, smul_eq_mul, smul_eq_mul, smul_eq_mul]
  obtain ⟨_,hgap,_,hl,_,he⟩ := gap_bounds b ht
  rw [show upper b t = gap b t + lower b t by linarith]
  nlinarith only [mul_nonneg (sub_nonneg.mpr hgap) hd,
    mul_le_mul_of_nonneg_left (support_trace_le hq) hl]


theorem tilt_injective (s e : ℕ) : Function.Injective (tilt (s := s) e) := by
  intro v w he
  funext i
  have hh := congrArg (fun A : Mat (Axes s e) => A (.inl (0,i)) (.inl (1,i))) he
  simp only [tilt, panel, fromBlocks_apply₁₁, blockDiagonal_apply_eq] at hh
  cases hv : v i <;> cases hw : w i
  · rfl
  · norm_num [hv, hw, plane, signBit] at hh
  · norm_num [hv, hw, plane, signBit] at hh
  · rfl

/-- On the selected vertices, different arms cannot share an edge away from the root. -/
theorem different_arms_no_edge (hs : 0 < s) (e b : ℕ) {v w : Word s} (hne : v ≠ w)
    {j k : ℕ} (hj : 0 < j) (hk : 0 < k) (ht : 0 < t) :
    ¬ ZeroStep (path e b t v j) (path e b t w k) := by
  rintro ⟨l, hzero, _, hagree⟩
  let a : Slot b t := .inr ⟨0,ht⟩
  have hv : path e b t v j a = tilt e v := by simp [path, a, hj]
  have hw : path e b t w k a = tilt e w := by simp [path, a, hk]
  have hal : a ≠ l := by
    rintro rfl
    exact tilt_nonzero e hs v (hv.symm.trans hzero)
  exact hne (tilt_injective s e (hv.symm.trans ((hagree a hal).trans hw)))

theorem packed_best (e b : ℕ) (ht : 0 < t) (w : Word s) :
    Best s (pooled e b t w) (target e b t w) := by
  refine ⟨target_projector e b ht w, fun Q hq => ?_⟩
  have hm := tilted_star_margin e b ht w Q hq
  have hn : 0 ≤ (b:ℝ)+t := by positivity
  linarith [mul_nonneg hn (energy_nonneg (target e b t w-Q))]

/-- Complement every occupied record at a leaf and optimize at rank s+e. -/
theorem high_rank_leaf (e b : ℕ) (ht : 0 < t) (w : Word s) :
    (∀ k, Projector (s+e) (dualDeposit (some (path e b t w t k)))) ∧
    Best (s+e) (∑ k, dualDeposit (some (path e b t w t k))) (1-target e b t w) := by
  have he : Fintype.card (Axes s e) = 2*s+e := by simp [Axes]
  have hs : s ≤ Fintype.card (Axes s e) := by omega
  have he' : Fintype.card (Axes s e) - s = s+e := by omega
  constructor
  · intro k
    rw [← he']
    exact ((path_records e b t w t k).2).dual hs
  · rw [dual_full_sum, ← he']
    exact best_dual (packed_best e b ht w) _ hs

end PackedGame

end V8M20

#print axioms V8M20.tilted_star_packing_realizable
#print axioms V8M20.star_private_decoding_exact_value
#print axioms V8M20.star_optimal_masses
#print axioms V8M20.complement_dual_ledger_match
#print axioms V8M20.packing_8_16_witnesses
#print axioms V8M20.overlapping_cells_countermodel
#print axioms V8M20.primal_overhead_unbounded
#print axioms V8M20.packed_graph_lower
#print axioms V8M20.tilted_star_margin
#print axioms V8M20.different_arms_no_edge
#print axioms V8M20.high_rank_leaf
