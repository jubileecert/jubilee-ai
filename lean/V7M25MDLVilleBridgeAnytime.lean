import Mathlib

/-!
# V7-M25 — Exact MDL × Ville e-value iff and the anytime predictable-spawning bound

Jubilee AI v7.0 (*Operation Open-World Cognition*), Stage-2 miner V7-M25 (Claude), Wall W5.
Mathlib backend, Lean 4.36.0. No proof holes, no custom axioms, no compiler-trusted evaluation,
no implementation overrides, `autoImplicit false`. Self-contained: imports only `Mathlib`.

Synthesised from the two Wall 5 Stage-1 scouts (read, not imported):

* Claude C05 `mdl_evalue_valid` proves only the *sufficient* direction (scaled `Nat` sums) and
  calls the bridge "iff-in-practice". Track-A A05 `code_valid_iff` is an exact iff for one fixed
  ternary letter code. **Part I** proves the bridge as an exact two-sided characterisation on an
  arbitrary finite alphabet with real-valued null laws and defective (incomplete) prefix codes:
  - `evalue_all_kraft_iff_sound`: savings `2^(L₀ - L₁)` are an e-value against *every* Kraft
    skill code **iff** the null code is sound (`p₀ x ≤ 2^-L₀ x`);
  - `evalue_all_sound_iff_kraft`: savings are an e-value under *every* null law the null code is
    sound for **iff** the skill code is Kraft;
  - `mdl_evalue_iff_sound_null_and_kraft_skill`: the conjunction, as one biconditional;
  - `Upper == Lower`: the worst sound null attains the Kraft sum exactly
    (`sound_null_sup_eq_kraft`) and the worst Kraft skill code attains `max p₀ 2^L₀` exactly
    (`kraft_skill_sup_eq_point`);
  - necessity countermodels `unsound_null_countermodel`, `nonkraft_skill_countermodel`, and the
    honest boundary `single_pair_converse_fails` (for ONE fixed pair the converse is false, so the
    universal quantifiers in the iff cannot be dropped).
* **Part II** is the Mathlib anytime composition the C05 dossier deferred to Stage 2: Ville's
  maximal inequality for every nonnegative supermartingale (first-passage proof, re-derived here
  so the module is standalone), a proof that **predictable spawning / staking** of conditional
  e-values yields a supermartingale wealth (`wealth_supermartingale`), and the Kraft-metered
  countable union over candidates:
  `μ(∃ t k, S_k(t) ≥ θ + ℓ_k) ≤ 2^-θ` (`mdl_ledger_anytime_ville_bound`,
  `predictable_spawn_anytime`). Countermodels: a gate that peeks at the scored episode
  (`peeking_spawn_countermodel`) and unmetered candidates (`unmetered_spawn_countermodel`).
* **Part III**: integer ledger algebra used by the runtime: hot excision equals cold replay
  (`ledger_hot_eq_cold`), episode-order invariance (`ledger_perm_invariant`) and candidate
  relabelling invariance (`anytime_event_relabel`, `kraft_relabel`).
-/

set_option autoImplicit false

namespace Jubilee.V7M25

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

/-! ## Part I. The exact MDL × Ville bridge on a finite alphabet -/

section Bridge

variable {X : Type*} [Fintype X]

/-- Kraft weight `2^-l` of a codeword length; `none` means the (defective) code has no codeword
for that symbol, i.e. infinite codelength and weight `0`. -/
def cw : Option ℕ → ℝ
  | none => 0
  | some l => ((2 : ℝ) ^ l)⁻¹

/-- Codelength savings statistic `2^(L₀ x - L₁ x)` of skill code `L₁` over null code `L₀`. -/
def savings (L0 : X → ℕ) (L1 : X → Option ℕ) (x : X) : ℝ := (2 : ℝ) ^ L0 x * cw (L1 x)

/-- The null code is sound for the null law `p`: `p x ≤ 2^-L₀ x` for every symbol. -/
def SoundNull (p : X → ℝ) (L0 : X → ℕ) : Prop := ∀ x, p x * (2 : ℝ) ^ L0 x ≤ 1

/-- Kraft sum `∑ 2^-L₁ x` of a (possibly defective) code. -/
def kraftSum (L1 : X → Option ℕ) : ℝ := ∑ x, cw (L1 x)

/-- Kraft's inequality. -/
def Kraft (L1 : X → Option ℕ) : Prop := kraftSum L1 ≤ 1

/-- Null mean of a statistic. -/
def nullMean (p : X → ℝ) (e : X → ℝ) : ℝ := ∑ x, p x * e x

/-- `e` is an e-value under the null law `p`. -/
def IsEValue (p : X → ℝ) (e : X → ℝ) : Prop := (∀ x, 0 ≤ e x) ∧ nullMean p e ≤ 1

/-- The maximal null law that the null code `L₀` is sound for: `p* x = 2^-L₀ x`. -/
def nullOf (L0 : X → ℕ) (x : X) : ℝ := ((2 : ℝ) ^ L0 x)⁻¹

/-- The extremal defective skill code: a single empty (length-0) codeword for `x₀`. -/
def pointCode [DecidableEq X] (x0 : X) : X → Option ℕ := fun y => if y = x0 then some 0 else none

/-- Two-sided validity of the MDL bet: an e-value against every Kraft skill code (null side) and
under every null law certified by the null code (skill side). -/
def BridgeValid (p0 : X → ℝ) (L0 : X → ℕ) (L1 : X → Option ℕ) : Prop :=
  (∀ L1' : X → Option ℕ, Kraft L1' → IsEValue p0 (savings L0 L1')) ∧
  (∀ p : X → ℝ, (∀ x, 0 ≤ p x) → SoundNull p L0 → IsEValue p (savings L0 L1))

theorem cw_nonneg (o : Option ℕ) : 0 ≤ cw o := by
  cases o with
  | none => exact le_rfl
  | some l => exact inv_nonneg.2 (pow_nonneg zero_le_two l)

omit [Fintype X] in
theorem savings_nonneg (L0 : X → ℕ) (L1 : X → Option ℕ) (x : X) : 0 ≤ savings L0 L1 x :=
  mul_nonneg (pow_nonneg zero_le_two _) (cw_nonneg _)

/-- Master estimate: if `p x · 2^L₀ x ≤ c` everywhere then the null mean is `≤ c · Kraft sum`. -/
theorem nullMean_le_of_ratio (p : X → ℝ) (L0 : X → ℕ) (L1 : X → Option ℕ) (c : ℝ)
    (hc : ∀ x, p x * (2 : ℝ) ^ L0 x ≤ c) : nullMean p (savings L0 L1) ≤ c * kraftSum L1 := by
  unfold nullMean kraftSum
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun x _ => ?_
  calc p x * savings L0 L1 x = (p x * (2 : ℝ) ^ L0 x) * cw (L1 x) := by
        unfold savings; ring
    _ ≤ c * cw (L1 x) := mul_le_mul_of_nonneg_right (hc x) (cw_nonneg _)

/-- **Sufficiency (MDL × Ville bridge).** Sound null code + Kraft skill code ⇒ the codelength
savings are an e-value. -/
theorem mdl_evalue_of_sound_kraft {p : X → ℝ} {L0 : X → ℕ} {L1 : X → Option ℕ}
    (hs : SoundNull p L0) (hk : Kraft L1) : IsEValue p (savings L0 L1) := by
  refine ⟨savings_nonneg L0 L1, ?_⟩
  calc nullMean p (savings L0 L1) ≤ 1 * kraftSum L1 := nullMean_le_of_ratio p L0 L1 1 hs
    _ = kraftSum L1 := one_mul _
    _ ≤ 1 := hk

omit [Fintype X] in
theorem nullOf_nonneg (L0 : X → ℕ) (x : X) : 0 ≤ nullOf L0 x :=
  inv_nonneg.2 (pow_nonneg zero_le_two _)

omit [Fintype X] in
theorem nullOf_sound (L0 : X → ℕ) : SoundNull (nullOf L0) L0 := fun x => by
  unfold nullOf
  rw [inv_mul_cancel₀ (pow_ne_zero _ two_ne_zero)]

theorem nullMean_nullOf (L0 : X → ℕ) (L1 : X → Option ℕ) :
    nullMean (nullOf L0) (savings L0 L1) = kraftSum L1 := by
  unfold nullMean kraftSum
  refine Finset.sum_congr rfl fun x _ => ?_
  unfold nullOf savings
  rw [inv_mul_cancel_left₀ (pow_ne_zero _ two_ne_zero)]

omit [Fintype X] in
theorem cw_pointCode [DecidableEq X] (x0 y : X) :
    cw (pointCode x0 y) = if y = x0 then 1 else 0 := by
  by_cases h : y = x0 <;> simp [pointCode, cw, h]

theorem kraftSum_pointCode [DecidableEq X] (x0 : X) : kraftSum (pointCode x0) = 1 := by
  unfold kraftSum
  simp only [cw_pointCode]
  simp

theorem nullMean_pointCode [DecidableEq X] (p : X → ℝ) (L0 : X → ℕ) (x0 : X) :
    nullMean p (savings L0 (pointCode x0)) = p x0 * (2 : ℝ) ^ L0 x0 := by
  unfold nullMean savings
  simp only [cw_pointCode, mul_ite, mul_one, mul_zero]
  simp

/-- **Upper == Lower on the null side.** Every null law the null code is sound for has savings
mean at most the Kraft sum, and the maximal sound law `2^-L₀` attains it exactly. -/
theorem sound_null_sup_eq_kraft (L0 : X → ℕ) (L1 : X → Option ℕ) :
    (∀ p : X → ℝ, SoundNull p L0 → nullMean p (savings L0 L1) ≤ kraftSum L1) ∧
    (∀ x, 0 ≤ nullOf L0 x) ∧ SoundNull (nullOf L0) L0 ∧
    nullMean (nullOf L0) (savings L0 L1) = kraftSum L1 :=
  ⟨fun p hs => (nullMean_le_of_ratio p L0 L1 1 hs).trans_eq (one_mul _),
    nullOf_nonneg L0, nullOf_sound L0, nullMean_nullOf L0 L1⟩

/-- **Upper == Lower on the skill side.** If `p x · 2^L₀ x ≤ c` everywhere (`c ≥ 0`), every
Kraft skill code has savings mean `≤ c`; the one-codeword point code at `x` is Kraft and attains
`p x · 2^L₀ x` exactly. So the supremum over Kraft skill codes is `maxₓ p x · 2^L₀ x`. -/
theorem kraft_skill_sup_eq_point [DecidableEq X] (p : X → ℝ) (L0 : X → ℕ) (c : ℝ)
    (hc : ∀ x, p x * (2 : ℝ) ^ L0 x ≤ c) (hc0 : 0 ≤ c) :
    (∀ L1 : X → Option ℕ, Kraft L1 → nullMean p (savings L0 L1) ≤ c) ∧
    (∀ x, Kraft (pointCode x) ∧ nullMean p (savings L0 (pointCode x)) = p x * (2 : ℝ) ^ L0 x) :=
  ⟨fun L1 hk => (nullMean_le_of_ratio p L0 L1 c hc).trans
      ((mul_le_mul_of_nonneg_left hk hc0).trans_eq (mul_one c)),
    fun x => ⟨(kraftSum_pointCode x).le, nullMean_pointCode p L0 x⟩⟩

/-- **Exact null-side iff.** Savings are an e-value against every Kraft skill code iff the
null code is sound. -/
theorem evalue_all_kraft_iff_sound [DecidableEq X] (p0 : X → ℝ) (L0 : X → ℕ) :
    (∀ L1 : X → Option ℕ, Kraft L1 → IsEValue p0 (savings L0 L1)) ↔ SoundNull p0 L0 := by
  constructor
  · intro h x
    have hx := (h (pointCode x) (kraftSum_pointCode x).le).2
    rwa [nullMean_pointCode] at hx
  · intro hs L1 hk
    exact mdl_evalue_of_sound_kraft hs hk

/-- **Exact skill-side iff.** Savings are an e-value under every nonnegative null law the null
code is sound for iff the skill code satisfies Kraft's inequality. -/
theorem evalue_all_sound_iff_kraft (L0 : X → ℕ) (L1 : X → Option ℕ) :
    (∀ p : X → ℝ, (∀ x, 0 ≤ p x) → SoundNull p L0 → IsEValue p (savings L0 L1)) ↔ Kraft L1 := by
  constructor
  · intro h
    have hm := (h (nullOf L0) (nullOf_nonneg L0) (nullOf_sound L0)).2
    rwa [nullMean_nullOf] at hm
  · intro hk p _ hs
    exact mdl_evalue_of_sound_kraft hs hk

/-- **The exact MDL × Ville bridge.** Codelength savings `2^(L₀ - L₁)` are a two-sided valid
e-value iff the null code is sound AND the skill code satisfies Kraft's inequality. -/
theorem mdl_evalue_iff_sound_null_and_kraft_skill [DecidableEq X] (p0 : X → ℝ) (L0 : X → ℕ)
    (L1 : X → Option ℕ) : BridgeValid p0 L0 L1 ↔ SoundNull p0 L0 ∧ Kraft L1 :=
  and_congr (evalue_all_kraft_iff_sound p0 L0) (evalue_all_sound_iff_kraft L0 L1)

/-- Under sound null + Kraft skill, the pair is two-sided valid AND the given null is an e-value
for the given statistic (the form the runtime ledger uses). -/
theorem bridge_valid_pointwise [DecidableEq X] {p0 : X → ℝ} {L0 : X → ℕ} {L1 : X → Option ℕ}
    (h : BridgeValid p0 L0 L1) : IsEValue p0 (savings L0 L1) := by
  obtain ⟨hs, hk⟩ := (mdl_evalue_iff_sound_null_and_kraft_skill p0 L0 L1).1 h
  exact mdl_evalue_of_sound_kraft hs hk

end Bridge

/-! ### Concrete countermodels and witnesses for Part I -/

section BridgeConcrete

/-- Fair coin. -/
def fair : Bool → ℝ := fun _ => 1 / 2

/-- Inflated null code: 2 bits for a fair coin (unsound). -/
def inflatedNull : Bool → ℕ := fun _ => 2

/-- Honest 1-bit null code for a fair coin (sound with equality). -/
def honestNull : Bool → ℕ := fun _ => 1

/-- Complete 1-bit skill code (Kraft with equality). -/
def oneBitSkill : Bool → Option ℕ := fun _ => some 1

/-- Two empty codewords (Kraft sum 2, not a prefix code). -/
def zeroSkill : Bool → Option ℕ := fun _ => some 0

/-- **[OBSTRUCTION] Soundness of the null code is necessary.** The skill code is Kraft, the
null code is unsound, and the savings have null mean `2 > 1`: not an e-value. -/
theorem unsound_null_countermodel :
    Kraft oneBitSkill ∧ ¬ SoundNull fair inflatedNull ∧
    nullMean fair (savings inflatedNull oneBitSkill) = 2 ∧
    ¬ IsEValue fair (savings inflatedNull oneBitSkill) := by
  have hm : nullMean fair (savings inflatedNull oneBitSkill) = 2 := by
    norm_num [nullMean, savings, fair, inflatedNull, oneBitSkill, cw, Fintype.sum_bool]
  refine ⟨?_, fun h => ?_, hm, fun h => ?_⟩
  · norm_num [Kraft, kraftSum, oneBitSkill, cw, Fintype.sum_bool]
  · have h1 := h true
    norm_num [fair, inflatedNull] at h1
  · have h2 := h.2
    rw [hm] at h2
    norm_num at h2

/-- **[OBSTRUCTION] Kraft's inequality for the skill code is necessary.** The null code is sound
(with equality), the skill code violates Kraft, and the savings have null mean `2 > 1`. -/
theorem nonkraft_skill_countermodel :
    SoundNull fair honestNull ∧ ¬ Kraft zeroSkill ∧
    nullMean fair (savings honestNull zeroSkill) = 2 ∧
    ¬ IsEValue fair (savings honestNull zeroSkill) := by
  have hm : nullMean fair (savings honestNull zeroSkill) = 2 := by
    norm_num [nullMean, savings, fair, honestNull, zeroSkill, cw, Fintype.sum_bool]
  refine ⟨fun x => ?_, fun h => ?_, hm, fun h => ?_⟩
  · norm_num [fair, honestNull]
  · unfold Kraft kraftSum at h
    norm_num [zeroSkill, cw, Fintype.sum_bool] at h
  · have h2 := h.2
    rw [hm] at h2
    norm_num at h2

/-- Point-mass null on `true`. -/
def pointNull : Bool → ℝ := fun b => if b then 1 else 0

/-- Zero-length null code (sound for any law with masses `≤ 1`). -/
def zeroNull : Bool → ℕ := fun _ => 0

/-- Three-bit skill code. -/
def threeBitSkill : Bool → Option ℕ := fun _ => some 3

/-- **[BOUNDARY] For one fixed pair the converse fails**, so the universal quantifiers in
`mdl_evalue_iff_sound_null_and_kraft_skill` are essential: (a) a non-Kraft skill code can still
give an e-value under a particular sound null; (b) an unsound null code can still give an
e-value for a particular Kraft skill code. -/
theorem single_pair_converse_fails :
    (SoundNull pointNull zeroNull ∧ ¬ Kraft zeroSkill ∧ IsEValue pointNull (savings zeroNull zeroSkill)) ∧
    (¬ SoundNull fair inflatedNull ∧ Kraft threeBitSkill ∧
      IsEValue fair (savings inflatedNull threeBitSkill)) := by
  refine ⟨⟨fun x => ?_, fun h => ?_, savings_nonneg _ _, ?_⟩,
    ⟨fun h => ?_, ?_, savings_nonneg _ _, ?_⟩⟩
  · cases x <;> norm_num [pointNull, zeroNull]
  · unfold Kraft kraftSum at h
    norm_num [zeroSkill, cw, Fintype.sum_bool] at h
  · norm_num [nullMean, savings, pointNull, zeroNull, zeroSkill, cw, Fintype.sum_bool]
  · have h1 := h true
    norm_num [fair, inflatedNull] at h1
  · norm_num [Kraft, kraftSum, threeBitSkill, cw, Fintype.sum_bool]
  · norm_num [nullMean, savings, fair, inflatedNull, threeBitSkill, cw, Fintype.sum_bool]

/-- Dyadic null law `(1/2, 1/4, 1/8, 1/8)`. -/
def dyadicNull : Fin 4 → ℝ := ![1 / 2, 1 / 4, 1 / 8, 1 / 8]

/-- Its Shannon code `(1, 2, 3, 3)`. -/
def shannonCode : Fin 4 → ℕ := ![1, 2, 3, 3]

/-- Flat 2-bit skill code. -/
def flatSkill : Fin 4 → Option ℕ := fun _ => some 2

/-- **[WITNESS] Tight bridge.** Sound null (equality), Kraft skill code (equality) and savings
mean exactly `1`: the e-value bound is attained, so it cannot be improved. -/
theorem dyadic_tight_witness :
    SoundNull dyadicNull shannonCode ∧ Kraft flatSkill ∧
    nullMean dyadicNull (savings shannonCode flatSkill) = 1 := by
  refine ⟨fun x => ?_, ?_, ?_⟩
  · fin_cases x <;> norm_num [dyadicNull, shannonCode]
  · norm_num [Kraft, kraftSum, flatSkill, cw, Fin.sum_univ_four]
  · norm_num [nullMean, savings, dyadicNull, shannonCode, flatSkill, cw, Fin.sum_univ_four]

/-- Uniform null law on four symbols. -/
def uniformNull : Fin 4 → ℝ := fun _ => 1 / 4

/-- Flat 2-bit null code. -/
def flatNullCode : Fin 4 → ℕ := fun _ => 2

/-- Shannon skill code `(1, 2, 3, 3)` as a total code. -/
def shannonSkill : Fin 4 → Option ℕ := fun x => some (shannonCode x)

/-- **[WITNESS] A compressing skill is a legal bet.** Against the flat null code the skill code
saves one bit on symbol `0` (savings `2`), loses on rare symbols, and the savings are an e-value
with mean exactly `1`. -/
theorem compressing_skill_witness :
    SoundNull uniformNull flatNullCode ∧ Kraft shannonSkill ∧
    savings flatNullCode shannonSkill 0 = 2 ∧
    IsEValue uniformNull (savings flatNullCode shannonSkill) ∧
    nullMean uniformNull (savings flatNullCode shannonSkill) = 1 := by
  have hs : SoundNull uniformNull flatNullCode := fun x => by norm_num [uniformNull, flatNullCode]
  have hk : Kraft shannonSkill := by
    norm_num [Kraft, kraftSum, shannonSkill, shannonCode, cw, Fin.sum_univ_four]
  refine ⟨hs, hk, ?_, mdl_evalue_of_sound_kraft hs hk, ?_⟩
  · norm_num [savings, flatNullCode, shannonSkill, shannonCode, cw]
  · norm_num [nullMean, savings, uniformNull, flatNullCode, shannonSkill, shannonCode, cw,
      Fin.sum_univ_four]

end BridgeConcrete

/-! ## Part II. Ville's inequality and the anytime predictable-spawning bound -/

section Ville

variable {Ω : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω} {ℱ : Filtration ℕ m0}
  {f : ℕ → Ω → ℝ}

/-- Survivor set: the process stayed strictly below level `c` at every time `< k`. -/
def surv (f : ℕ → Ω → ℝ) (c : ℝ) : ℕ → Set Ω
  | 0 => Set.univ
  | k + 1 => surv f c k ∩ f k ⁻¹' Set.Iio c

theorem mem_surv (c : ℝ) (k : ℕ) (ω : Ω) : ω ∈ surv f c k ↔ ∀ j < k, f j ω < c := by
  induction k with
  | zero => simp [surv]
  | succ k ih =>
    simp only [surv, Set.mem_inter_iff, ih, Set.mem_preimage, Set.mem_Iio]
    constructor
    · rintro ⟨h1, h2⟩ j hj
      rcases Nat.lt_succ_iff_lt_or_eq.1 hj with h | h
      · exact h1 j h
      · subst h
        exact h2
    · intro h
      exact ⟨fun j hj => h j (Nat.lt_succ_of_lt hj), h k (Nat.lt_succ_self k)⟩

theorem surv_measurableSet_filt (hf : StronglyAdapted ℱ f) (c : ℝ) :
    ∀ k, MeasurableSet[ℱ k] (surv f c (k + 1)) := by
  intro k
  induction k with
  | zero =>
    show MeasurableSet[ℱ 0] (Set.univ ∩ f 0 ⁻¹' Set.Iio c)
    rw [Set.univ_inter]
    exact (hf 0).measurable measurableSet_Iio
  | succ k ih =>
    show MeasurableSet[ℱ (k + 1)] (surv f c (k + 1) ∩ f (k + 1) ⁻¹' Set.Iio c)
    exact MeasurableSet.inter (ℱ.mono (Nat.le_succ k) _ ih)
      ((hf (k + 1)).measurable measurableSet_Iio)

theorem surv_measurableSet (hf : StronglyAdapted ℱ f) (c : ℝ) :
    ∀ k, MeasurableSet (surv f c k)
  | 0 => MeasurableSet.univ
  | k + 1 => ℱ.le k _ (surv_measurableSet_filt hf c k)

/-- First-passage decomposition: `c · μ(crossed before k) + ∫_{survived} f k ≤ ∫ f 0`. -/
theorem ville_core [IsFiniteMeasure μ] (hf : Supermartingale f ℱ μ) (c : ℝ) :
    ∀ k : ℕ, c * μ.real (surv f c k)ᶜ + ∫ ω in surv f c k, f k ω ∂μ ≤ ∫ ω, f 0 ω ∂μ := by
  intro k
  induction k with
  | zero => simp [surv]
  | succ k ih =>
    have hS : MeasurableSet (surv f c k) := surv_measurableSet hf.stronglyAdapted c k
    have hP : MeasurableSet (f k ⁻¹' Set.Iio c) :=
      ℱ.le k _ ((hf.stronglyAdapted k).measurable measurableSet_Iio)
    have hA : MeasurableSet (surv f c k \ f k ⁻¹' Set.Iio c) := hS.diff hP
    have hS' : surv f c (k + 1) = surv f c k ∩ f k ⁻¹' Set.Iio c := rfl
    have hcompl : (surv f c (k + 1))ᶜ =
        (surv f c k)ᶜ ∪ (surv f c k \ f k ⁻¹' Set.Iio c) := by
      rw [hS']
      ext ω
      simp only [Set.mem_compl_iff, Set.mem_inter_iff, Set.mem_union, Set.mem_sdiff]
      tauto
    have hdisj1 : Disjoint (surv f c k)ᶜ (surv f c k \ f k ⁻¹' Set.Iio c) :=
      Set.disjoint_left.2 fun ω h1 h2 => h1 h2.1
    have hmeas : μ.real (surv f c (k + 1))ᶜ =
        μ.real (surv f c k)ᶜ + μ.real (surv f c k \ f k ⁻¹' Set.Iio c) := by
      rw [hcompl]
      exact measureReal_union hdisj1 hA
    have hdisj2 : Disjoint (surv f c k ∩ f k ⁻¹' Set.Iio c) (surv f c k \ f k ⁻¹' Set.Iio c) :=
      Set.disjoint_left.2 fun ω h1 h2 => h2.2 h1.2
    have hsplit : ∫ ω in surv f c k, f k ω ∂μ =
        ∫ ω in surv f c (k + 1), f k ω ∂μ +
          ∫ ω in surv f c k \ f k ⁻¹' Set.Iio c, f k ω ∂μ := by
      rw [hS']
      conv_lhs => rw [← Set.inter_union_sdiff (surv f c k) (f k ⁻¹' Set.Iio c)]
      exact setIntegral_union hdisj2 hA (hf.integrable k).integrableOn
        (hf.integrable k).integrableOn
    have hlow : c * μ.real (surv f c k \ f k ⁻¹' Set.Iio c) ≤
        ∫ ω in surv f c k \ f k ⁻¹' Set.Iio c, f k ω ∂μ := by
      refine setIntegral_ge_of_const_le_real hA (measure_ne_top μ _) (fun ω hω => ?_)
        (hf.integrable k).integrableOn
      have h2 := hω.2
      simp only [Set.mem_preimage, Set.mem_Iio, not_lt] at h2
      exact h2
    have hsup : ∫ ω in surv f c (k + 1), f (k + 1) ω ∂μ ≤
        ∫ ω in surv f c (k + 1), f k ω ∂μ :=
      hf.setIntegral_le (Nat.le_succ k) (surv_measurableSet_filt hf.stronglyAdapted c k)
    rw [hmeas, mul_add]
    linarith

theorem crossed_eq (c : ℝ) (N : ℕ) :
    {ω | ∃ n ≤ N, c ≤ f n ω} = (surv f c (N + 1))ᶜ := by
  ext ω
  rw [Set.mem_ofPred_eq, Set.mem_compl_iff, mem_surv]
  constructor
  · rintro ⟨n, hn, h⟩ hall
    exact absurd (hall n (Nat.lt_succ_of_le hn)) (not_lt.2 h)
  · intro h
    by_contra hne
    apply h
    intro j hj
    by_contra hj'
    exact hne ⟨j, Nat.le_of_lt_succ hj, not_lt.1 hj'⟩

/-- **Ville maximal inequality (finite horizon).** -/
theorem ville_maximal [IsFiniteMeasure μ] (hf : Supermartingale f ℱ μ)
    (hnn : ∀ n ω, 0 ≤ f n ω) (c : ℝ) (N : ℕ) :
    c * μ.real {ω | ∃ n ≤ N, c ≤ f n ω} ≤ ∫ ω, f 0 ω ∂μ := by
  have h := ville_core hf c (N + 1)
  have hint : 0 ≤ ∫ ω in surv f c (N + 1), f (N + 1) ω ∂μ :=
    setIntegral_nonneg (surv_measurableSet hf.stronglyAdapted c (N + 1))
      (fun ω _ => hnn (N + 1) ω)
  rw [crossed_eq]
  linarith

/-- **Ville's inequality, anytime, at any level `c > 0`.** `μ(∃ n, f n ≥ c) ≤ (∫ f 0) / c`. -/
theorem ville_anytime_level [IsFiniteMeasure μ] (hf : Supermartingale f ℱ μ)
    (hnn : ∀ n ω, 0 ≤ f n ω) {c : ℝ} (hc : 0 < c) :
    μ {ω | ∃ n, c ≤ f n ω} ≤ ENNReal.ofReal ((∫ ω, f 0 ω ∂μ) / c) := by
  have hmono : Monotone (fun N : ℕ => {ω | ∃ n ≤ N, c ≤ f n ω}) := by
    intro a b hab ω hω
    obtain ⟨n, hn, h⟩ := hω
    exact ⟨n, hn.trans hab, h⟩
  have hU : (⋃ N, {ω | ∃ n ≤ N, c ≤ f n ω}) = {ω | ∃ n, c ≤ f n ω} := by
    ext ω
    simp only [Set.mem_iUnion, Set.mem_ofPred_eq]
    constructor
    · rintro ⟨N, n, _, h⟩
      exact ⟨n, h⟩
    · rintro ⟨n, h⟩
      exact ⟨n, n, le_rfl, h⟩
  have ht := tendsto_measure_iUnion_atTop (μ := μ) hmono
  rw [hU] at ht
  refine le_of_tendsto' ht (fun N => ?_)
  show μ {ω | ∃ n ≤ N, c ≤ f n ω} ≤ ENNReal.ofReal ((∫ ω, f 0 ω ∂μ) / c)
  rw [← ofReal_measureReal (measure_ne_top μ _)]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [le_div_iff₀ hc, mul_comm]
  exact ville_maximal hf hnn c N

end Ville

section Spawn

variable {Ω : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω} {ℱ : Filtration ℕ m0}

/-- Wealth of one candidate under predictable spawning: at round `t` it stakes the fraction
`g t ∈ [0,1]` of its wealth on the round's e-value `E t` (`g t = 0` before it is spawned, `1`
for the all-in MDL ledger). `W 0 = 1`, `W (t+1) = W t · (1 - g t + g t · E t)`. -/
def wealth (g E : ℕ → Ω → ℝ) : ℕ → Ω → ℝ
  | 0 => fun _ => 1
  | t + 1 => fun ω => wealth g E t ω * (1 - g t ω + g t ω * E t ω)

/-- Predictable spawning hypotheses: the gate is decided at time `t` (`ℱ t`-measurable), the
round-`t` e-value is revealed at time `t + 1`, is bounded, and has conditional null mean `≤ 1`. -/
structure PredictableSpawn (F : Filtration ℕ m0) (ν : Measure Ω) (g E : ℕ → Ω → ℝ) (B : ℝ) :
    Prop where
  gate_meas : ∀ t, StronglyMeasurable[F t] (g t)
  gate_nonneg : ∀ t ω, 0 ≤ g t ω
  gate_le_one : ∀ t ω, g t ω ≤ 1
  ev_meas : ∀ t, StronglyMeasurable[F (t + 1)] (E t)
  ev_nonneg : ∀ t ω, 0 ≤ E t ω
  ev_le : ∀ t ω, E t ω ≤ B
  ev_cond : ∀ t, ν[E t | F t] ≤ᵐ[ν] fun _ => 1

private theorem factor_nonneg {g E : ℕ → Ω → ℝ} {B : ℝ} (hP : PredictableSpawn ℱ μ g E B)
    (t : ℕ) (ω : Ω) : 0 ≤ 1 - g t ω + g t ω * E t ω := by
  have h1 := hP.gate_le_one t ω
  have h2 := mul_nonneg (hP.gate_nonneg t ω) (hP.ev_nonneg t ω)
  linarith

private theorem factor_le {g E : ℕ → Ω → ℝ} {B : ℝ} (hP : PredictableSpawn ℱ μ g E B)
    (t : ℕ) (ω : Ω) : 1 - g t ω + g t ω * E t ω ≤ 1 + B := by
  have h0 := hP.gate_nonneg t ω
  have h3 := mul_nonneg (sub_nonneg.2 (hP.gate_le_one t ω)) (hP.ev_nonneg t ω)
  have h4 := hP.ev_le t ω
  nlinarith

theorem wealth_nonneg {g E : ℕ → Ω → ℝ} {B : ℝ} (hP : PredictableSpawn ℱ μ g E B) :
    ∀ t ω, 0 ≤ wealth g E t ω := by
  intro t
  induction t with
  | zero => intro ω; show (0 : ℝ) ≤ 1; norm_num
  | succ t ih => intro ω; exact mul_nonneg (ih ω) (factor_nonneg hP t ω)

theorem wealth_le {g E : ℕ → Ω → ℝ} {B : ℝ} (hP : PredictableSpawn ℱ μ g E B) :
    ∀ t ω, wealth g E t ω ≤ (1 + B) ^ t := by
  intro t
  induction t with
  | zero => intro ω; show (1 : ℝ) ≤ (1 + B) ^ 0; rw [pow_zero]
  | succ t ih =>
    intro ω
    show wealth g E t ω * (1 - g t ω + g t ω * E t ω) ≤ (1 + B) ^ (t + 1)
    rw [pow_succ]
    exact mul_le_mul (ih ω) (factor_le hP t ω) (factor_nonneg hP t ω)
      ((wealth_nonneg hP t ω).trans (ih ω))

/-- The wealth is adapted: it is decided at time `t`. -/
theorem wealth_meas {g E : ℕ → Ω → ℝ} {B : ℝ} (hP : PredictableSpawn ℱ μ g E B) :
    ∀ t, StronglyMeasurable[ℱ t] (wealth g E t) := by
  intro t
  induction t with
  | zero => exact stronglyMeasurable_const
  | succ t ih =>
    have hW : StronglyMeasurable[ℱ (t + 1)] (wealth g E t) := ih.mono (ℱ.mono (Nat.le_succ t))
    have hg : StronglyMeasurable[ℱ (t + 1)] (g t) :=
      (hP.gate_meas t).mono (ℱ.mono (Nat.le_succ t))
    have hE := hP.ev_meas t
    exact hW.mul ((stronglyMeasurable_const.sub hg).add (hg.mul hE))

private theorem integrable_of_sm_bdd [IsFiniteMeasure μ] {h : Ω → ℝ} (hh : StronglyMeasurable h)
    (C : ℝ) (hb : ∀ ω, |h ω| ≤ C) : Integrable h μ :=
  Integrable.of_bound hh.aestronglyMeasurable C
    (ae_of_all _ fun ω => by rw [Real.norm_eq_abs]; exact hb ω)

/-- **Predictable spawning preserves the supermartingale property.** If every gate is decided
before the round it stakes on and every round's MDL e-value has conditional null mean `≤ 1`,
the candidate's wealth is a nonnegative supermartingale. -/
theorem wealth_supermartingale [IsFiniteMeasure μ] {g E : ℕ → Ω → ℝ} {B : ℝ}
    (hP : PredictableSpawn ℱ μ g E B) : Supermartingale (wealth g E) ℱ μ := by
  have hm := wealth_meas hP
  have hint : ∀ t, Integrable (wealth g E t) μ := fun t =>
    integrable_of_sm_bdd ((hm t).mono (ℱ.le t)) ((1 + B) ^ t) fun ω => by
      rw [abs_of_nonneg (wealth_nonneg hP t ω)]
      exact wealth_le hP t ω
  refine supermartingale_nat (fun t => hm t) hint (fun t => ?_)
  have hgm : StronglyMeasurable[ℱ t] (g t) := hP.gate_meas t
  have hAm : StronglyMeasurable[ℱ t] (fun ω => wealth g E t ω * (1 - g t ω)) :=
    (hm t).mul (stronglyMeasurable_const.sub hgm)
  have hPm : StronglyMeasurable[ℱ t] (fun ω => wealth g E t ω * g t ω) := (hm t).mul hgm
  have hEm0 : StronglyMeasurable (E t) := (hP.ev_meas t).mono (ℱ.le (t + 1))
  have hAi : Integrable (fun ω => wealth g E t ω * (1 - g t ω)) μ := by
    refine integrable_of_sm_bdd (hAm.mono (ℱ.le t)) ((1 + B) ^ t) fun ω => ?_
    have h1 := wealth_nonneg hP t ω
    have h2 := hP.gate_nonneg t ω
    have h3 := hP.gate_le_one t ω
    have h4 := wealth_le hP t ω
    rw [abs_of_nonneg (mul_nonneg h1 (by linarith))]
    nlinarith [mul_nonneg h1 h2]
  have hEi : Integrable (E t) μ := by
    refine integrable_of_sm_bdd hEm0 B fun ω => ?_
    rw [abs_of_nonneg (hP.ev_nonneg t ω)]
    exact hP.ev_le t ω
  have hPEi : Integrable ((fun ω => wealth g E t ω * g t ω) * E t) μ := by
    refine integrable_of_sm_bdd ((hPm.mono (ℱ.le t)).mul hEm0) ((1 + B) ^ t * B) fun ω => ?_
    have h1 := wealth_nonneg hP t ω
    have h2 := hP.gate_nonneg t ω
    have h3 := hP.gate_le_one t ω
    have h4 := wealth_le hP t ω
    have h5 := hP.ev_nonneg t ω
    have h6 := hP.ev_le t ω
    show |wealth g E t ω * g t ω * E t ω| ≤ (1 + B) ^ t * B
    rw [abs_of_nonneg (mul_nonneg (mul_nonneg h1 h2) h5)]
    have hWg : wealth g E t ω * g t ω ≤ (1 + B) ^ t := by nlinarith [mul_nonneg h1 h2]
    exact mul_le_mul hWg h6 h5 (h1.trans h4)
  have hdec : wealth g E (t + 1) =
      (fun ω => wealth g E t ω * (1 - g t ω)) + (fun ω => wealth g E t ω * g t ω) * E t := by
    funext ω
    show wealth g E t ω * (1 - g t ω + g t ω * E t ω) =
      wealth g E t ω * (1 - g t ω) + wealth g E t ω * g t ω * E t ω
    ring
  have h1 := condExp_add hAi hPEi (ℱ t)
  have h2 : μ[(fun ω => wealth g E t ω * (1 - g t ω)) | ℱ t] =
      fun ω => wealth g E t ω * (1 - g t ω) :=
    condExp_of_stronglyMeasurable (ℱ.le t) hAm hAi
  have h3 := condExp_mul_of_stronglyMeasurable_left hPm hPEi hEi
  have h4 := hP.ev_cond t
  rw [hdec]
  filter_upwards [h1, h3, h4] with ω e1 e3 e4
  rw [e1, Pi.add_apply, h2, e3]
  have e4' : μ[E t | ℱ t] ω ≤ 1 := e4
  have hWg : 0 ≤ wealth g E t ω * g t ω :=
    mul_nonneg (wealth_nonneg hP t ω) (hP.gate_nonneg t ω)
  have key := mul_le_mul_of_nonneg_left e4' hWg
  show wealth g E t ω * (1 - g t ω) + wealth g E t ω * g t ω * μ[E t | ℱ t] ω ≤ wealth g E t ω
  nlinarith [key]

theorem wealth_integral_zero [IsProbabilityMeasure μ] (g E : ℕ → Ω → ℝ) :
    ∫ ω, wealth g E 0 ω ∂μ = 1 := by
  show ∫ _ : Ω, (1 : ℝ) ∂μ = 1
  simp

/-- **Bridge to the null model.** An e-value revealed at time `t + 1` that is independent of the
past `ℱ t` (e.g. MDL savings of a fresh i.i.d. null episode, Part I) has conditional null mean
`≤ 1`, which is exactly the `ev_cond` hypothesis of `PredictableSpawn`. -/
theorem cond_evalue_of_indep [IsProbabilityMeasure μ] {m₁ : MeasurableSpace Ω} (hle₁ : m₁ ≤ m0)
    (t : ℕ) {Ef : Ω → ℝ} (hf : StronglyMeasurable[m₁] Ef)
    (hind : ProbabilityTheory.Indep m₁ (ℱ t) μ) (hmean : ∫ ω, Ef ω ∂μ ≤ 1) :
    μ[Ef | ℱ t] ≤ᵐ[μ] fun _ => 1 := by
  filter_upwards [condExp_indep_eq hle₁ (ℱ.le t) hf hind] with ω hω
  rw [hω]
  exact hmean

/-- **Anytime Kraft-metered Ville bound for MDL ledgers.** Countably many candidates `k`, each
with a nonnegative wealth supermartingale `W k` (`∫ W k 0 ≤ 1`), an integer fixed-point ledger
`S k` that lower-bounds `log₂` wealth (`2^S ≤ W`; flooring only lowers the ledger) and a
description length `ℓ k` satisfying Kraft. Then
`P₀(∃ t ∃ k, S_k(t) ≥ θ + ℓ_k) ≤ 2^-θ`. -/
theorem mdl_ledger_anytime_ville_bound [IsProbabilityMeasure μ] {ι : Type*} [Countable ι]
    (W : ι → ℕ → Ω → ℝ) (S : ι → ℕ → Ω → ℤ) (ℓ : ι → ℕ) (θ : ℕ)
    (hsup : ∀ k, Supermartingale (W k) ℱ μ) (hnn : ∀ k t ω, 0 ≤ W k t ω)
    (h0 : ∀ k, ∫ ω, W k 0 ω ∂μ ≤ 1)
    (hledger : ∀ k t ω, (2 : ℝ) ^ (S k t ω) ≤ W k t ω)
    (hkraft : ∑' k, ((2 : ℝ≥0∞) ^ ℓ k)⁻¹ ≤ 1) :
    μ {ω | ∃ t k, ((θ + ℓ k : ℕ) : ℤ) ≤ S k t ω} ≤ ((2 : ℝ≥0∞) ^ θ)⁻¹ := by
  have hsub : {ω | ∃ t k, ((θ + ℓ k : ℕ) : ℤ) ≤ S k t ω} ⊆
      ⋃ k, {ω | ∃ t, (2 : ℝ) ^ (θ + ℓ k) ≤ W k t ω} := by
    intro ω hω
    obtain ⟨t, k, h⟩ := hω
    refine Set.mem_iUnion.2 ⟨k, t, ?_⟩
    calc (2 : ℝ) ^ (θ + ℓ k) = (2 : ℝ) ^ (((θ + ℓ k : ℕ)) : ℤ) := (zpow_natCast _ _).symm
      _ ≤ (2 : ℝ) ^ (S k t ω) := zpow_le_zpow_right₀ one_le_two h
      _ ≤ W k t ω := hledger k t ω
  have hk : ∀ k, μ {ω | ∃ t, (2 : ℝ) ^ (θ + ℓ k) ≤ W k t ω} ≤
      ((2 : ℝ≥0∞) ^ θ)⁻¹ * ((2 : ℝ≥0∞) ^ ℓ k)⁻¹ := by
    intro k
    have hc : (0 : ℝ) < 2 ^ (θ + ℓ k) := by positivity
    refine (ville_anytime_level (hsup k) (hnn k) hc).trans ?_
    have hle : (∫ ω, W k 0 ω ∂μ) / 2 ^ (θ + ℓ k) ≤ 1 / 2 ^ (θ + ℓ k) := by
      gcongr
      exact h0 k
    refine (ENNReal.ofReal_le_ofReal hle).trans (le_of_eq ?_)
    rw [one_div, ENNReal.ofReal_inv_of_pos hc, ENNReal.ofReal_pow zero_le_two,
      ENNReal.ofReal_ofNat, ENNReal.inv_pow, ENNReal.inv_pow, ENNReal.inv_pow, pow_add]
  calc μ {ω | ∃ t k, ((θ + ℓ k : ℕ) : ℤ) ≤ S k t ω}
      ≤ μ (⋃ k, {ω | ∃ t, (2 : ℝ) ^ (θ + ℓ k) ≤ W k t ω}) := measure_mono hsub
    _ ≤ ∑' k, μ {ω | ∃ t, (2 : ℝ) ^ (θ + ℓ k) ≤ W k t ω} := measure_iUnion_le _
    _ ≤ ∑' k, ((2 : ℝ≥0∞) ^ θ)⁻¹ * ((2 : ℝ≥0∞) ^ ℓ k)⁻¹ := tsum_le_tsum hk
    _ = ((2 : ℝ≥0∞) ^ θ)⁻¹ * ∑' k, ((2 : ℝ≥0∞) ^ ℓ k)⁻¹ := ENNReal.tsum_mul_left
    _ ≤ ((2 : ℝ≥0∞) ^ θ)⁻¹ * 1 := by gcongr
    _ = ((2 : ℝ≥0∞) ^ θ)⁻¹ := mul_one _

/-- **Anytime bound under predictable candidate spawning.** Every candidate stakes predictably
on conditional MDL e-values (`PredictableSpawn`); its integer ledger lower-bounds `log₂` wealth;
candidate descriptions are Kraft. Then `P₀(∃ t ∃ k, S_k(t) ≥ θ + ℓ_k) ≤ 2^-θ`. -/
theorem predictable_spawn_anytime [IsProbabilityMeasure μ] {ι : Type*} [Countable ι]
    (g E : ι → ℕ → Ω → ℝ) (B : ι → ℝ) (hP : ∀ k, PredictableSpawn ℱ μ (g k) (E k) (B k))
    (S : ι → ℕ → Ω → ℤ) (ℓ : ι → ℕ) (θ : ℕ)
    (hledger : ∀ k t ω, (2 : ℝ) ^ (S k t ω) ≤ wealth (g k) (E k) t ω)
    (hkraft : ∑' k, ((2 : ℝ≥0∞) ^ ℓ k)⁻¹ ≤ 1) :
    μ {ω | ∃ t k, ((θ + ℓ k : ℕ) : ℤ) ≤ S k t ω} ≤ ((2 : ℝ≥0∞) ^ θ)⁻¹ :=
  mdl_ledger_anytime_ville_bound (fun k => wealth (g k) (E k)) S ℓ θ
    (fun k => wealth_supermartingale (hP k)) (fun k => wealth_nonneg (hP k))
    (fun k => (wealth_integral_zero (g k) (E k)).le) hledger hkraft

/-- **[INVARIANCE] Relabelling candidates (any of the `k!` spawn orders) leaves the false-birth
event unchanged.** -/
theorem anytime_event_relabel {ι : Type*} (σ : ι ≃ ι) (S : ι → ℕ → Ω → ℤ) (ℓ : ι → ℕ) (θ : ℕ) :
    {ω | ∃ t k, ((θ + ℓ (σ k) : ℕ) : ℤ) ≤ S (σ k) t ω} =
      {ω | ∃ t k, ((θ + ℓ k : ℕ) : ℤ) ≤ S k t ω} := by
  ext ω
  constructor
  · rintro ⟨t, k, h⟩
    exact ⟨t, σ k, h⟩
  · rintro ⟨t, k, h⟩
    refine ⟨t, σ.symm k, ?_⟩
    rw [Equiv.apply_symm_apply]
    exact h

end Spawn

/-- **[INVARIANCE] The Kraft budget is invariant under relabelling candidates.** -/
theorem kraft_relabel {ι : Type*} (σ : ι ≃ ι) (ℓ : ι → ℕ) :
    ∑' k, ((2 : ℝ≥0∞) ^ ℓ (σ k))⁻¹ = ∑' k, ((2 : ℝ≥0∞) ^ ℓ k)⁻¹ :=
  σ.tsum_eq (fun k => ((2 : ℝ≥0∞) ^ ℓ k)⁻¹)

/-- **[WITNESS] Infinitely many spawned candidates fit the Kraft budget exactly.** Candidate `k`
paid `ℓ_k = k + 1` bits (an Elias-style spawn-index code): `∑ₖ 2^-(k+1) = 1`. -/
theorem kraft_geometric_witness : ∑' k : ℕ, ((2 : ℝ≥0∞) ^ (k + 1))⁻¹ = 1 := by
  simp_rw [ENNReal.inv_pow]
  rw [ENNReal.tsum_geometric_add_one, ENNReal.one_sub_inv_two, inv_inv]
  exact ENNReal.inv_mul_cancel (by norm_num) (by norm_num)

section SpawnConcrete

/-- All-in bet on `true` at fair odds. -/
def allInTrue : Bool → ℝ := fun b => if b then 2 else 0

/-- All-in bet on `false` at fair odds. -/
def allInFalse : Bool → ℝ := fun b => if b then 0 else 2

/-- A gate that peeks at the very episode it scores. -/
def peekGate : Bool → ℝ := fun b => if b then 1 else 0

/-- **[OBSTRUCTION] Predictability is necessary.** The all-in bet is a fair e-value (mean `1`),
but a spawn gate that looks at the scored episode turns it into a factor with mean `3/2 > 1`. -/
theorem peeking_spawn_countermodel :
    IsEValue fair allInTrue ∧
    nullMean fair (fun b => 1 - peekGate b + peekGate b * allInTrue b) = 3 / 2 := by
  refine ⟨⟨fun b => ?_, ?_⟩, ?_⟩
  · cases b <;> norm_num [allInTrue]
  · norm_num [nullMean, fair, allInTrue, Fintype.sum_bool]
  · norm_num [nullMean, fair, allInTrue, peekGate, Fintype.sum_bool]

/-- **[OBSTRUCTION] Kraft metering of candidates is necessary.** Two unmetered candidates
(`ℓ = 0`, Kraft sum `2`), each a valid e-value, at `θ = 1`: on EVERY outcome one of them
reaches `2^(θ+ℓ)`, so the false-birth probability is `1 > 2^-1`. -/
theorem unmetered_spawn_countermodel :
    ((2 : ℝ) ^ 0)⁻¹ + ((2 : ℝ) ^ 0)⁻¹ = 2 ∧
    IsEValue fair allInTrue ∧ IsEValue fair allInFalse ∧
    (∀ b : Bool, (2 : ℝ) ^ (1 + 0) ≤ allInTrue b ∨ (2 : ℝ) ^ (1 + 0) ≤ allInFalse b) ∧
    ((2 : ℝ) ^ 1)⁻¹ < 1 := by
  refine ⟨by norm_num, ⟨fun b => ?_, ?_⟩, ⟨fun b => ?_, ?_⟩, fun b => ?_, by norm_num⟩
  · cases b <;> norm_num [allInTrue]
  · norm_num [nullMean, fair, allInTrue, Fintype.sum_bool]
  · cases b <;> norm_num [allInFalse]
  · norm_num [nullMean, fair, allInFalse, Fintype.sum_bool]
  · cases b <;> norm_num [allInTrue, allInFalse]

/-- **[WITNESS] Metering restores validity.** Paying `ℓ = 1` bit each (Kraft sum exactly `1`),
neither candidate can clear `θ + ℓ = 2` bits on either outcome. -/
theorem metered_spawn_witness :
    ((2 : ℝ) ^ 1)⁻¹ + ((2 : ℝ) ^ 1)⁻¹ = 1 ∧
    ∀ b : Bool, allInTrue b < (2 : ℝ) ^ (1 + 1) ∧ allInFalse b < (2 : ℝ) ^ (1 + 1) := by
  refine ⟨by norm_num, fun b => ?_⟩
  cases b <;> norm_num [allInTrue, allInFalse]

end SpawnConcrete

/-! ## Part III. Integer ledger algebra: Hot == Cold and order invariance -/

section Ledger

/-- Integer fixed-point ledger total of `(episodeId, bits)` rows. -/
def ledgerTotal (l : List (ℕ × ℤ)) : ℤ := (l.map Prod.snd).sum

/-- Total contributed by revoked episodes. -/
def revokedTotal (R : ℕ → Bool) (l : List (ℕ × ℤ)) : ℤ :=
  ledgerTotal (l.filter fun e => R e.1)

/-- Cold replay: the stream with revoked episodes removed. -/
def coldReplay (R : ℕ → Bool) (l : List (ℕ × ℤ)) : List (ℕ × ℤ) :=
  l.filter fun e => !R e.1

/-- **Hot == Cold.** Subtracting the stored contributions of revoked episodes equals replaying
the surviving stream from scratch, bit for bit. -/
theorem ledger_hot_eq_cold (R : ℕ → Bool) (l : List (ℕ × ℤ)) :
    ledgerTotal l - revokedTotal R l = ledgerTotal (coldReplay R l) := by
  induction l with
  | nil => simp [ledgerTotal, revokedTotal, coldReplay]
  | cons a l ih =>
    cases h : R a.1 <;> simp [ledgerTotal, revokedTotal, coldReplay, h] at ih ⊢ <;> omega

/-- **[INVARIANCE] Episode order (any of the `k!` arrival orders) does not change the cold
replay total.** -/
theorem ledger_perm_invariant (R : ℕ → Bool) {l l' : List (ℕ × ℤ)} (h : l.Perm l') :
    ledgerTotal (coldReplay R l) = ledgerTotal (coldReplay R l') :=
  ((h.filter _).map _).sum_eq

end Ledger

end

end Jubilee.V7M25

#print axioms Jubilee.V7M25.mdl_evalue_iff_sound_null_and_kraft_skill
#print axioms Jubilee.V7M25.evalue_all_kraft_iff_sound
#print axioms Jubilee.V7M25.evalue_all_sound_iff_kraft
#print axioms Jubilee.V7M25.mdl_evalue_of_sound_kraft
#print axioms Jubilee.V7M25.sound_null_sup_eq_kraft
#print axioms Jubilee.V7M25.kraft_skill_sup_eq_point
#print axioms Jubilee.V7M25.unsound_null_countermodel
#print axioms Jubilee.V7M25.nonkraft_skill_countermodel
#print axioms Jubilee.V7M25.single_pair_converse_fails
#print axioms Jubilee.V7M25.dyadic_tight_witness
#print axioms Jubilee.V7M25.compressing_skill_witness
#print axioms Jubilee.V7M25.ville_anytime_level
#print axioms Jubilee.V7M25.wealth_supermartingale
#print axioms Jubilee.V7M25.cond_evalue_of_indep
#print axioms Jubilee.V7M25.mdl_ledger_anytime_ville_bound
#print axioms Jubilee.V7M25.predictable_spawn_anytime
#print axioms Jubilee.V7M25.anytime_event_relabel
#print axioms Jubilee.V7M25.kraft_relabel
#print axioms Jubilee.V7M25.kraft_geometric_witness
#print axioms Jubilee.V7M25.peeking_spawn_countermodel
#print axioms Jubilee.V7M25.unmetered_spawn_countermodel
#print axioms Jubilee.V7M25.metered_spawn_witness
#print axioms Jubilee.V7M25.ledger_hot_eq_cold
#print axioms Jubilee.V7M25.ledger_perm_invariant
