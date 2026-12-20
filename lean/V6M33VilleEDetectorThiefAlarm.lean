import Mathlib

/-!
# V6-M33 — Anytime-valid Ville e-process thief alarm and the Le Cam `log(1/α)/KL` delay floor

Jubilee AI v6.0 (*Operation Final Horizon*), Stage-2 miner V6-M33 (Claude), Wall 6.
Mathlib backend, Lean 4.36.0. No proof holes, no custom axioms, no compiler-trusted
evaluation, no implementation overrides, `autoImplicit false`.

Upgrades over the two Wall 6 Stage-1 scouts (read, not imported):

* Track-A A06 `alarm_budget` proves `K · P(T ≤ n) ≤ 1` on a **Bool** tree with **one fixed bet
  `1 ± λ`** and null mean `≤ 1/2`. Claude C06 Part B proves only the deterministic first-passage
  core (`⌈θ/δ⌉`). Here:
  - **Part A** proves Ville's inequality for **every nonnegative supermartingale on every
    filtered finite measure space** (`ville_maximal`, `ville_finite`), and the **anytime**
    form over the whole infinite horizon (`ville_anytime`) by continuity from below.
  - **Part B** proves the tree form for an **arbitrary finite alphabet**, an **arbitrary
    history-dependent null kernel** and **arbitrary history-dependent nonnegative bets** with
    conditional null mean `≤ 1` (`tree_ville`), shows it is **attained with equality** by the
    all-in bet (`ville_tight`), and gives two **necessity countermodels**: a bet with mean
    `> 1` (`super_needed`) and a fair bet that allows negative wealth (`nonneg_needed`).
  - **Part C** generalises the Stage-1 `alarm_power` (Bool, `λ` fixed) to any alphabet and any
    reciprocal contraction `ρ` (`tree_power`), and proves the **memoryless dichotomy**: a
    per-step (memoryless) alarm on an i.i.d. full-support null is anytime-valid at a level
    `α < 1` **iff** its alarm set is empty, hence it has zero power against every alternative
    at every horizon (`memoryless_valid_iff_blind`, `memoryless_blind_power`).
* V5-M39 proves the **Pinsker** floor `fa + miss ≥ 1 − √(n·KL/2)`, which carries no `log(1/α)`.
  **Part D** proves the event data-processing (log-sum) inequality from scratch, giving the
  `log(1/α)` floor `(1 − β)·log(1/α) − 1 ≤ KL(q‖p)` for every test (`kl_event_floor`),
  tensorises it with the ported M39 identity `KL(qⁿ‖pⁿ) = n·KL(q‖p)` (`delay_floor`), and
  **composes it with Ville** on the e-process window alarm through an exact bridge between
  window sums and the tree recursion (`bridge`, `edetector_delay_floor`).
* **Part E** instantiates everything for the Bernoulli thief drift `1/2 → 1/2 + ε`:
  `((1 − β) log(1/α) − 1) / (4ε²) ≤ n*` and the e-process attains miss `≤ β` once
  `n ε² ≥ log(1/(αβ))`, i.e. `n* = Θ(log(1/α)/ε²)` (constants differ), with the kill-bar
  bracket `20 ≤ n* ≤ 600` at `(α, β, ε) = (1/20, 1/10, 1/10)`.
-/

set_option autoImplicit false

namespace JubileeV6.M33

open MeasureTheory Filter Topology

noncomputable section

/-! ## Part A. Ville's inequality on a filtered measure space -/

section Ville

variable {Ω : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω} {ℱ : Filtration ℕ m0}
  {f : ℕ → Ω → ℝ}

/-- Survivor set: the process has stayed strictly below level `c` at every time `< k`. -/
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

/-- Survival past time `k` is decided at time `k` (it is `ℱ k`-measurable). -/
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

/-- **Ville core (first-passage decomposition).** For every supermartingale and every level
`c`, `c · μ(crossed before k) + ∫_{survived to k} f k ≤ ∫ f 0`. No stopping-time API is used:
the decomposition is the elementary first-passage telescoping. -/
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

/-- **Ville maximal inequality (finite horizon).** For every nonnegative supermartingale on a
finite measure space and every level `c`,
`c · μ(∃ n ≤ N, f n ≥ c) ≤ ∫ f 0`. -/
theorem ville_maximal [IsFiniteMeasure μ] (hf : Supermartingale f ℱ μ)
    (hnn : ∀ n ω, 0 ≤ f n ω) (c : ℝ) (N : ℕ) :
    c * μ.real {ω | ∃ n ≤ N, c ≤ f n ω} ≤ ∫ ω, f 0 ω ∂μ := by
  have h := ville_core hf c (N + 1)
  have hint : 0 ≤ ∫ ω in surv f c (N + 1), f (N + 1) ω ∂μ :=
    setIntegral_nonneg (surv_measurableSet hf.stronglyAdapted c (N + 1))
      (fun ω _ => hnn (N + 1) ω)
  rw [crossed_eq]
  linarith

/-- **Ville's inequality, finite horizon (the V6-M33 mandate).** For a nonnegative test
supermartingale (`∫ M₀ ≤ 1`) and every `α > 0`, `P(∃ n ≤ N, M_n ≥ 1/α) ≤ α`. -/
theorem ville_finite [IsFiniteMeasure μ] (hf : Supermartingale f ℱ μ)
    (hnn : ∀ n ω, 0 ≤ f n ω) (h0 : ∫ ω, f 0 ω ∂μ ≤ 1) {α : ℝ} (hα : 0 < α) (N : ℕ) :
    μ.real {ω | ∃ n ≤ N, 1 / α ≤ f n ω} ≤ α := by
  have h := (ville_maximal hf hnn (1 / α) N).trans h0
  calc μ.real {ω | ∃ n ≤ N, 1 / α ≤ f n ω}
      = α * (1 / α * μ.real {ω | ∃ n ≤ N, 1 / α ≤ f n ω}) := by field_simp
    _ ≤ α * 1 := mul_le_mul_of_nonneg_left h hα.le
    _ = α := mul_one α

/-- **Ville's inequality, anytime (infinite horizon).** `P(∃ n, M_n ≥ 1/α) ≤ α`. -/
theorem ville_anytime [IsFiniteMeasure μ] (hf : Supermartingale f ℱ μ)
    (hnn : ∀ n ω, 0 ≤ f n ω) (h0 : ∫ ω, f 0 ω ∂μ ≤ 1) {α : ℝ} (hα : 0 < α) :
    μ {ω | ∃ n, 1 / α ≤ f n ω} ≤ ENNReal.ofReal α := by
  have hmono : Monotone (fun N : ℕ => {ω | ∃ n ≤ N, 1 / α ≤ f n ω}) := by
    intro a b hab ω hω
    obtain ⟨n, hn, h⟩ := hω
    exact ⟨n, hn.trans hab, h⟩
  have hU : (⋃ N, {ω | ∃ n ≤ N, 1 / α ≤ f n ω}) = {ω | ∃ n, 1 / α ≤ f n ω} := by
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
  show μ {ω | ∃ n ≤ N, 1 / α ≤ f n ω} ≤ ENNReal.ofReal α
  rw [← ofReal_measureReal (measure_ne_top μ _)]
  exact ENNReal.ofReal_le_ofReal (ville_finite hf hnn h0 hα N)

end Ville

/-! ## Part B. The e-process tree: general alphabet, history-dependent kernel and bets -/

section Tree

variable {X : Type*} [Fintype X]

/-- Exact probability that wealth reaches level `c` within `n` further observations, from
history `h` and current wealth `w`, under the conditional kernel `p` and the betting factors
`e`. Wealth is carried across steps (never reset) and the alarm latches at first crossing. -/
def cross (p e : List X → X → ℝ) (c : ℝ) : ℕ → List X → ℝ → ℝ
  | 0, _, w => if c ≤ w then 1 else 0
  | n + 1, h, w => if c ≤ w then 1 else ∑ x, p h x * cross p e c n (x :: h) (w * e h x)

theorem cross_above (p e : List X → X → ℝ) (c : ℝ) (n : ℕ) (h : List X) (w : ℝ)
    (hw : c ≤ w) : cross p e c n h w = 1 := by
  cases n <;> simp [cross, hw]

theorem cross_zero_wealth (p e : List X → X → ℝ) {c : ℝ} (hc : 0 < c) :
    ∀ (n : ℕ) (h : List X), cross p e c n h 0 = 0 := by
  have hnc : ¬ c ≤ 0 := not_le.2 hc
  intro n
  induction n with
  | zero => intro h; simp [cross, hnc]
  | succ n ih => intro h; simp [cross, hnc, ih]

theorem cross_nonneg (p e : List X → X → ℝ) (hp : ∀ h x, 0 ≤ p h x) (c : ℝ) :
    ∀ (n : ℕ) (h : List X) (w : ℝ), 0 ≤ cross p e c n h w := by
  intro n
  induction n with
  | zero => intro h w; simp only [cross]; split_ifs <;> norm_num
  | succ n ih =>
    intro h w
    simp only [cross]
    split_ifs
    · norm_num
    · exact Finset.sum_nonneg fun x _ => mul_nonneg (hp h x) (ih _ _)

theorem cross_le_one (p e : List X → X → ℝ) (hp : ∀ h x, 0 ≤ p h x)
    (hp1 : ∀ h, ∑ x, p h x = 1) (c : ℝ) :
    ∀ (n : ℕ) (h : List X) (w : ℝ), cross p e c n h w ≤ 1 := by
  intro n
  induction n with
  | zero => intro h w; simp only [cross]; split_ifs <;> norm_num
  | succ n ih =>
    intro h w
    simp only [cross]
    split_ifs
    · exact le_rfl
    · calc ∑ x, p h x * cross p e c n (x :: h) (w * e h x) ≤ ∑ x, p h x * 1 :=
            Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (ih _ _) (hp h x)
        _ = 1 := by simp [hp1 h]

/-- **Tree Ville (general).** For any finite alphabet, any history-dependent nonnegative
null kernel `p` (it need not even sum to one), any history-dependent nonnegative bets with
conditional null mean `∑ₓ p h x · e h x ≤ 1`, any level `c` and any starting wealth `w ≥ 0`:
`c · P(cross within n) ≤ w`. the Stage-1 `alarm_budget` is the Bool, `e = 1 ± λ` special case. -/
theorem tree_ville (p e : List X → X → ℝ) (hp : ∀ h x, 0 ≤ p h x) (he : ∀ h x, 0 ≤ e h x)
    (hmean : ∀ h, ∑ x, p h x * e h x ≤ 1) (c : ℝ) :
    ∀ (n : ℕ) (h : List X) (w : ℝ), 0 ≤ w → c * cross p e c n h w ≤ w := by
  intro n
  induction n with
  | zero =>
    intro h w hw
    simp only [cross]
    split_ifs with hc <;> linarith
  | succ n ih =>
    intro h w hw
    simp only [cross]
    split_ifs with hc
    · linarith
    · rw [Finset.mul_sum]
      calc ∑ x, c * (p h x * cross p e c n (x :: h) (w * e h x))
          = ∑ x, p h x * (c * cross p e c n (x :: h) (w * e h x)) :=
            Finset.sum_congr rfl fun x _ => by ring
        _ ≤ ∑ x, p h x * (w * e h x) :=
            Finset.sum_le_sum fun x _ =>
              mul_le_mul_of_nonneg_left (ih (x :: h) _ (mul_nonneg hw (he h x))) (hp h x)
        _ = w * ∑ x, p h x * e h x := by
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun x _ => by ring
        _ ≤ w * 1 := mul_le_mul_of_nonneg_left (hmean h) hw
        _ = w := mul_one w

/-- Bernoulli law on `Bool` with mean `m` (same convention as V5-M39). -/
def bern (m : ℝ) : Bool → ℝ := fun b => if b then m else 1 - m

@[simp] theorem bern_true (m : ℝ) : bern m true = m := by simp [bern]

@[simp] theorem bern_false (m : ℝ) : bern m false = 1 - m := by simp [bern]

theorem bern_sum (m : ℝ) : ∑ b, bern m b = 1 := by
  rw [Fintype.sum_bool]
  simp

/-- The all-in bet: stake everything on `true` at odds `1/a`. -/
def allIn (a : ℝ) : Bool → ℝ := fun b => if b then 1 / a else 0

/-- **Sharpness: Ville is attained with equality.** For every `0 < α < 1` and every horizon
`n + 1`, the all-in bet under the null `bern α` crosses `1/α` with probability exactly `α`,
so `(1/α) · P(cross) = 1 = w`: the constant in `tree_ville` (and `ville_finite`) is optimal. -/
theorem ville_tight (a : ℝ) (h0 : 0 < a) (h1 : a < 1) (n : ℕ) :
    cross (fun _ => bern a) (fun _ => allIn a) (1 / a) (n + 1) [] 1 = a ∧
      1 / a * cross (fun _ => bern a) (fun _ => allIn a) (1 / a) (n + 1) [] 1 = 1 := by
  have hc : ¬ (1 / a ≤ 1) := by
    rw [not_le, lt_div_iff₀ h0]
    linarith
  have hpos : 0 < 1 / a := by positivity
  have e1 : cross (fun _ => bern a) (fun _ => allIn a) (1 / a) n [true] (1 * allIn a true) = 1 :=
    cross_above _ _ _ _ _ _ (by simp [allIn])
  have e2 : cross (fun _ => bern a) (fun _ => allIn a) (1 / a) n [false]
      (1 * allIn a false) = 0 := by
    rw [show (1 : ℝ) * allIn a false = 0 by simp [allIn]]
    exact cross_zero_wealth _ _ hpos _ _
  have key : cross (fun _ => bern a) (fun _ => allIn a) (1 / a) (n + 1) [] 1 = a := by
    simp only [cross, hc, ↓reduceIte, Fintype.sum_bool]
    rw [e1, e2]
    simp
  refine ⟨key, ?_⟩
  rw [key]
  field_simp

/-- The all-in bet is a valid e-process factor (null mean exactly 1). -/
theorem allIn_valid (a : ℝ) (h0 : 0 < a) : ∑ b, bern a b * allIn a b = 1 := by
  rw [Fintype.sum_bool]
  simp [allIn]
  field_simp

/-- Over-betting factor with null mean `2 − α > 1` (not a supermartingale factor). -/
def overBet (a : ℝ) : Bool → ℝ := fun b => if b then 1 / a else 1

/-- **Countermodel (the supermartingale condition is necessary).** At `α = 1/10` the
over-betting factor has null mean `19/10 > 1`, and its crossing probability within two
steps is `19/100 > 1/10 = α`: Ville fails. -/
theorem super_needed :
    ∑ b, bern (1 / 10) b * overBet (1 / 10) b = 19 / 10 ∧
      cross (fun _ => bern (1 / 10)) (fun _ => overBet (1 / 10)) 10 2 [] 1 = 19 / 100 ∧
      1 / 10 < cross (fun _ => bern (1 / 10)) (fun _ => overBet (1 / 10)) 10 2 [] 1 := by
  have hv : cross (fun _ => bern (1 / 10)) (fun _ => overBet (1 / 10)) 10 2 [] 1 = 19 / 100 := by
    norm_num [cross, Fintype.sum_bool, overBet]
  refine ⟨?_, hv, ?_⟩
  · rw [Fintype.sum_bool]
    norm_num [overBet]
  · rw [hv]
    norm_num

/-- A fair bet that can drive wealth negative. -/
def signedBet : Bool → ℝ := fun b => if b then 20 else -18

/-- **Countermodel (nonnegativity is necessary).** The factor `20 / −18` is fair under the
fair coin (mean exactly 1) yet crosses `10 = 1/α` (`α = 1/10`) in one step with probability
`1/2 > 1/10`. -/
theorem nonneg_needed :
    ∑ b, bern (1 / 2) b * signedBet b = 1 ∧
      cross (fun _ => bern (1 / 2)) (fun _ => signedBet) 10 1 [] 1 = 1 / 2 := by
  constructor
  · rw [Fintype.sum_bool]
    norm_num [signedBet]
  · norm_num [cross, Fintype.sum_bool, signedBet]

end Tree

/-! ## Part C. Power of the cumulative alarm and the memoryless dichotomy -/

section Power

variable {X : Type*} [Fintype X]

/-- **Tree power (general).** If under the alternative kernel `q` the bets satisfy the
reciprocal contraction `∑ₓ q h x / e h x ≤ ρ`, then `w · P_q(no cross within n) ≤ c · ρⁿ`.
the Stage-1 `alarm_power` is the Bool, `e = 1 ± λ`, `ρ = 1 − λ²` special case. -/
theorem tree_power (q e : List X → X → ℝ) (hq : ∀ h x, 0 ≤ q h x) (hq1 : ∀ h, ∑ x, q h x = 1)
    (he : ∀ h x, 0 < e h x) {ρ : ℝ} (hρ : 0 ≤ ρ) (hrec : ∀ h, ∑ x, q h x / e h x ≤ ρ)
    {c : ℝ} (hc : 0 ≤ c) :
    ∀ (n : ℕ) (h : List X) (w : ℝ), 0 ≤ w → w * (1 - cross q e c n h w) ≤ c * ρ ^ n := by
  intro n
  induction n with
  | zero =>
    intro h w hw
    simp only [cross, pow_zero, mul_one]
    split_ifs with hcw
    · simp [hc]
    · simp only [sub_zero, mul_one]
      exact (not_le.1 hcw).le
  | succ n ih =>
    intro h w hw
    simp only [cross]
    split_ifs with hcw
    · simp only [sub_self, mul_zero]
      positivity
    · have hsplit : 1 - ∑ x, q h x * cross q e c n (x :: h) (w * e h x) =
          ∑ x, q h x * (1 - cross q e c n (x :: h) (w * e h x)) := by
        rw [← hq1 h, ← Finset.sum_sub_distrib]
        · simp only [hq1 h]
          exact Finset.sum_congr rfl fun x _ => by ring
      rw [hsplit, Finset.mul_sum]
      calc ∑ x, w * (q h x * (1 - cross q e c n (x :: h) (w * e h x)))
          = ∑ x, q h x / e h x * (w * e h x * (1 - cross q e c n (x :: h) (w * e h x))) :=
            Finset.sum_congr rfl fun x _ => by
              have := (he h x).ne'
              field_simp
        _ ≤ ∑ x, q h x / e h x * (c * ρ ^ n) :=
            Finset.sum_le_sum fun x _ =>
              mul_le_mul_of_nonneg_left (ih (x :: h) _ (mul_nonneg hw (he h x).le))
                (div_nonneg (hq h x) (he h x).le)
        _ = (∑ x, q h x / e h x) * (c * ρ ^ n) := by rw [Finset.sum_mul]
        _ ≤ ρ * (c * ρ ^ n) :=
            mul_le_mul_of_nonneg_right (hrec h) (mul_nonneg hc (pow_nonneg hρ n))
        _ = c * ρ ^ (n + 1) := by ring

/-- Probability that a **memoryless** alarm (fires at a step iff that step's observation lies
in the fixed alarm set `R`) has fired within `n` i.i.d. steps of law `p`. -/
def memo (p : X → ℝ) (R : X → Bool) : ℕ → ℝ
  | 0 => 0
  | n + 1 => ∑ x, p x * (if R x then 1 else memo p R n)

/-- Per-step firing probability of the memoryless alarm. -/
def stepMass (p : X → ℝ) (R : X → Bool) : ℝ := ∑ x, if R x then p x else 0

theorem memo_closed (p : X → ℝ) (hp1 : ∑ x, p x = 1) (R : X → Bool) :
    ∀ n, memo p R n = 1 - (1 - stepMass p R) ^ n := by
  have hrest : (∑ x, if R x then 0 else p x) = 1 - stepMass p R := by
    rw [← hp1, stepMass, eq_sub_iff_add_eq, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun x _ => by cases R x <;> simp
  intro n
  induction n with
  | zero => simp [memo]
  | succ n ih =>
    have hterm : ∀ x, p x * (if R x then 1 else memo p R n) =
        (if R x then p x else 0) + memo p R n * (if R x then 0 else p x) := by
      intro x
      cases R x <;> simp [mul_comm]
    rw [memo, Finset.sum_congr rfl fun x _ => hterm x, Finset.sum_add_distrib,
      ← Finset.mul_sum, hrest, ih]
    unfold stepMass
    ring

/-- **Memoryless rules are not anytime-valid.** If the per-step alarm mass is positive, the
memoryless alarm eventually exceeds every level `α < 1` (it fires with probability → 1). -/
theorem memoryless_not_anytime (p : X → ℝ) (hp1 : ∑ x, p x = 1) (R : X → Bool)
    (hq : 0 < stepMass p R) {α : ℝ} (hα : α < 1) : ∃ N, α < memo p R N := by
  obtain ⟨N, hN⟩ := exists_pow_lt_of_lt_one (sub_pos.2 hα) (by linarith : 1 - stepMass p R < 1)
  exact ⟨N, by rw [memo_closed p hp1 R N]; linarith⟩

theorem memo_silent (p : X → ℝ) (R : X → Bool) (hR : ∀ x, R x = false) :
    ∀ n, memo p R n = 0 := by
  intro n
  induction n with
  | zero => rfl
  | succ n ih => simp [memo, hR, ih]

/-- **Memoryless dichotomy.** On an i.i.d. full-support null, a memoryless alarm is
anytime-valid at a level `0 ≤ α < 1` **iff** its alarm set is empty. -/
theorem memoryless_valid_iff_blind (p : X → ℝ) (hp : ∀ x, 0 < p x) (hp1 : ∑ x, p x = 1)
    (R : X → Bool) {α : ℝ} (hα0 : 0 ≤ α) (hα : α < 1) :
    (∀ N, memo p R N ≤ α) ↔ ∀ x, R x = false := by
  constructor
  · intro hval x
    by_contra hx
    have hRx : R x = true := by simpa using hx
    have hq : 0 < stepMass p R := by
      have hle : (if R x then p x else 0) ≤ stepMass p R :=
        Finset.single_le_sum (f := fun y => if R y then p y else 0)
          (fun y _ => by split_ifs <;> linarith [hp y]) (Finset.mem_univ x)
      simp [hRx] at hle
      linarith [hp x]
    obtain ⟨N, hN⟩ := memoryless_not_anytime p hp1 R hq hα
    linarith [hval N]
  · intro hR N
    rw [memo_silent p R hR N]
    exact hα0

/-- **Separation, blind side.** An anytime-valid memoryless alarm has zero power at every
horizon against **every** alternative law `q`. -/
theorem memoryless_blind_power (p q : X → ℝ) (hp : ∀ x, 0 < p x) (hp1 : ∑ x, p x = 1)
    (R : X → Bool) {α : ℝ} (hα0 : 0 ≤ α) (hα : α < 1) (hval : ∀ N, memo p R N ≤ α) :
    ∀ N, memo q R N = 0 :=
  memo_silent q R ((memoryless_valid_iff_blind p hp hp1 R hα0 hα).1 hval)

end Power

/-! ## Part D. Event data processing, the `log(1/α)` floor, and the composition with Ville -/

section Floor

variable {Ω : Type*} [Fintype Ω]

/-- Alarm mass of a test under a law (false alarm when the law is the null). -/
def falseAlarm (p : Ω → ℝ) (T : Ω → Bool) : ℝ := ∑ ω, if T ω then p ω else 0

/-- Silent mass of a test under a law (miss when the law is the drifted alternative). -/
def miss (q : Ω → ℝ) (T : Ω → Bool) : ℝ := ∑ ω, if T ω then 0 else q ω

/-- Kullback–Leibler divergence of finite full-support laws (natural log), as in V5-M39. -/
def kl (p q : Ω → ℝ) : ℝ := ∑ ω, p ω * Real.log (p ω / q ω)

theorem falseAlarm_nonneg (p : Ω → ℝ) (hp : ∀ ω, 0 < p ω) (T : Ω → Bool) :
    0 ≤ falseAlarm p T :=
  Finset.sum_nonneg fun ω _ => by split_ifs <;> linarith [hp ω]

theorem falseAlarm_pos (p : Ω → ℝ) (hp : ∀ ω, 0 < p ω) (T : Ω → Bool) (ω₀ : Ω)
    (h : T ω₀ = true) : 0 < falseAlarm p T := by
  have hle : (if T ω₀ then p ω₀ else 0) ≤ falseAlarm p T :=
    Finset.single_le_sum (f := fun ω => if T ω then p ω else 0)
      (fun ω _ => by split_ifs <;> linarith [hp ω]) (Finset.mem_univ ω₀)
  simp [h] at hle
  linarith [hp ω₀]

theorem falseAlarm_add_compl (p : Ω → ℝ) (T : Ω → Bool) :
    falseAlarm p T + falseAlarm p (fun ω => !T ω) = ∑ ω, p ω := by
  unfold falseAlarm
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun ω _ => by cases h : T ω <;> simp [h]

theorem miss_eq_compl (q : Ω → ℝ) (T : Ω → Bool) :
    miss q T = falseAlarm q (fun ω => !T ω) := by
  unfold miss falseAlarm
  exact Finset.sum_congr rfl fun ω _ => by cases h : T ω <;> simp [h]

/-- `x − y ≤ x · log(x / y)` (the scalar Gibbs inequality, with the `0 · log 0 = 0` edge). -/
theorem xlog_ge (x y : ℝ) (hx : 0 ≤ x) (hy : 0 ≤ y) (hxy : 0 < x → 0 < y) :
    x - y ≤ x * Real.log (x / y) := by
  rcases hx.eq_or_lt with h | h
  · rw [← h]
    simp only [zero_sub, zero_mul, neg_nonpos]
    exact hy
  · have hy' := hxy h
    have hl := Real.one_sub_inv_le_log_of_pos (div_pos h hy')
    have h2 := mul_le_mul_of_nonneg_left hl h.le
    rw [inv_div] at h2
    have e : x * (1 - y / x) = x - y := by field_simp
    linarith

/-- **Log-sum inequality on an event.** With `Q = q(T)`, `P = p(T)`:
`Q · log(Q/P) ≤ ∑_{T} q log(q/p)`. Proved from `1 − 1/x ≤ log x`. -/
theorem logsum_event (q p : Ω → ℝ) (hq : ∀ ω, 0 < q ω) (hp : ∀ ω, 0 < p ω) (T : Ω → Bool) :
    falseAlarm q T * Real.log (falseAlarm q T / falseAlarm p T) ≤
      ∑ ω, if T ω then q ω * Real.log (q ω / p ω) else 0 := by
  by_cases hT : ∃ ω, T ω = true
  · obtain ⟨ω₀, h₀⟩ := hT
    have hQ := falseAlarm_pos q hq T ω₀ h₀
    have hP := falseAlarm_pos p hp T ω₀ h₀
    have key : ∀ ω, (if T ω then q ω * Real.log (falseAlarm q T / falseAlarm p T) + q ω -
          p ω * (falseAlarm q T / falseAlarm p T) else 0) ≤
        (if T ω then q ω * Real.log (q ω / p ω) else 0) := by
      intro ω
      split_ifs
      · have hqω := hq ω
        have hpω := hp ω
        have hx : 0 < (q ω / p ω) / (falseAlarm q T / falseAlarm p T) := by positivity
        have hl := Real.one_sub_inv_le_log_of_pos hx
        rw [Real.log_div (by positivity) (by positivity)] at hl
        have h2 := mul_le_mul_of_nonneg_left hl hqω.le
        have e : q ω * (1 - ((q ω / p ω) / (falseAlarm q T / falseAlarm p T))⁻¹) =
            q ω - p ω * (falseAlarm q T / falseAlarm p T) := by
          field_simp
        rw [e] at h2
        linarith
      · exact le_rfl
    have hs := Finset.sum_le_sum fun ω (_ : ω ∈ Finset.univ) => key ω
    have hsum : (∑ ω, if T ω then q ω * Real.log (falseAlarm q T / falseAlarm p T) + q ω -
          p ω * (falseAlarm q T / falseAlarm p T) else 0) =
        falseAlarm q T * Real.log (falseAlarm q T / falseAlarm p T) := by
      have hsplit : ∀ ω, (if T ω then q ω * Real.log (falseAlarm q T / falseAlarm p T) + q ω -
            p ω * (falseAlarm q T / falseAlarm p T) else 0) =
          (if T ω then q ω else 0) * Real.log (falseAlarm q T / falseAlarm p T) +
            (if T ω then q ω else 0) -
            (if T ω then p ω else 0) * (falseAlarm q T / falseAlarm p T) := by
        intro ω
        split_ifs <;> ring
      rw [Finset.sum_congr rfl fun ω _ => hsplit ω, Finset.sum_sub_distrib,
        Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul]
      show falseAlarm q T * Real.log (falseAlarm q T / falseAlarm p T) + falseAlarm q T -
          falseAlarm p T * (falseAlarm q T / falseAlarm p T) =
        falseAlarm q T * Real.log (falseAlarm q T / falseAlarm p T)
      have : falseAlarm p T * (falseAlarm q T / falseAlarm p T) = falseAlarm q T := by
        field_simp
      linarith
    linarith
  · simp only [not_exists, Bool.not_eq_true] at hT
    simp [falseAlarm, hT]

/-- **Event data-processing inequality.** Collapsing the window space to the binary event
`{alarm, silent}` cannot increase KL. -/
theorem event_dpi (q p : Ω → ℝ) (hq : ∀ ω, 0 < q ω) (hp : ∀ ω, 0 < p ω) (T : Ω → Bool) :
    falseAlarm q T * Real.log (falseAlarm q T / falseAlarm p T) +
        falseAlarm q (fun ω => !T ω) *
          Real.log (falseAlarm q (fun ω => !T ω) / falseAlarm p (fun ω => !T ω)) ≤
      kl q p := by
  have hk : kl q p = (∑ ω, if T ω then q ω * Real.log (q ω / p ω) else 0) +
      ∑ ω, if (!T ω) then q ω * Real.log (q ω / p ω) else 0 := by
    unfold kl
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun ω _ => by cases h : T ω <;> simp
  rw [hk]
  exact add_le_add (logsum_event q p hq hp T) (logsum_event q p hq hp fun ω => !T ω)

/-- **The `log(1/α)` event floor.** Every test with false alarm `≤ α` under `p` and miss `≤ β`
under `q` (`0 < α ≤ 1`) forces `(1 − β) · log(1/α) − 1 ≤ KL(q‖p)`. -/
theorem kl_event_floor (q p : Ω → ℝ) (hq : ∀ ω, 0 < q ω) (hp : ∀ ω, 0 < p ω)
    (hq1 : ∑ ω, q ω = 1) (hp1 : ∑ ω, p ω = 1) (T : Ω → Bool) {α β : ℝ} (hα : 0 < α)
    (hα1 : α ≤ 1) (hfa : falseAlarm p T ≤ α) (hmiss : miss q T ≤ β) :
    (1 - β) * Real.log (1 / α) - 1 ≤ kl q p := by
  set D := falseAlarm q T with hD
  set a := falseAlarm p T with ha
  set Dc := falseAlarm q (fun ω => !T ω) with hDc
  set ac := falseAlarm p (fun ω => !T ω) with hac
  have hdpi := event_dpi q p hq hp T
  have hDD : D + Dc = 1 := by rw [hD, hDc, falseAlarm_add_compl, hq1]
  have haa : a + ac = 1 := by rw [ha, hac, falseAlarm_add_compl, hp1]
  have hD0 : 0 ≤ D := falseAlarm_nonneg q hq T
  have ha0 : 0 ≤ a := falseAlarm_nonneg p hp T
  have hDc0 : 0 ≤ Dc := falseAlarm_nonneg q hq _
  have hac0 : 0 ≤ ac := falseAlarm_nonneg p hp _
  have hDβ : 1 - β ≤ D := by
    have : miss q T = Dc := miss_eq_compl q T
    linarith
  have hL : 0 ≤ Real.log (1 / α) := by
    rw [one_div, Real.log_inv]
    linarith [Real.log_nonpos hα.le hα1]
  have hcomp : Dc - ac ≤ Dc * Real.log (Dc / ac) := by
    refine xlog_ge Dc ac hDc0 hac0 fun hpos => ?_
    by_contra hnot
    have hac' : ac = 0 := le_antisymm (not_lt.1 hnot) hac0
    have hall : ∀ ω, (!T ω) = false := by
      intro ω
      by_contra hω
      have := falseAlarm_pos p hp (fun ω => !T ω) ω (by simpa using hω)
      linarith
    have : Dc = 0 := by
      rw [hDc]
      simp [falseAlarm, hall]
    linarith
  by_cases hT : ∃ ω, T ω = true
  · obtain ⟨ω₀, h₀⟩ := hT
    have hDpos : 0 < D := falseAlarm_pos q hq T ω₀ h₀
    have hapos : 0 < a := falseAlarm_pos p hp T ω₀ h₀
    have hlogD : D - 1 ≤ D * Real.log D := by
      have := xlog_ge D 1 hD0 zero_le_one (fun _ => one_pos)
      rwa [div_one] at this
    have hloga : Real.log (1 / α) ≤ -Real.log a := by
      rw [one_div, Real.log_inv, neg_le_neg_iff]
      exact Real.log_le_log hapos hfa
    have hsplit : D * Real.log (D / a) = D * Real.log D + D * (-Real.log a) := by
      rw [Real.log_div hDpos.ne' hapos.ne']
      ring
    have h1 : (1 - β) * Real.log (1 / α) ≤ D * (-Real.log a) :=
      calc (1 - β) * Real.log (1 / α) ≤ D * Real.log (1 / α) :=
            mul_le_mul_of_nonneg_right hDβ hL
        _ ≤ D * (-Real.log a) := mul_le_mul_of_nonneg_left hloga hD0
    linarith
  · simp only [not_exists, Bool.not_eq_true] at hT
    have hDz : D = 0 := by
      rw [hD]
      simp [falseAlarm, hT]
    have hz : D * Real.log (D / a) = 0 := by rw [hDz, zero_mul]
    have h1 : (1 - β) * Real.log (1 / α) ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg (by linarith) hL
    linarith

end Floor

/-! ### i.i.d. windows (KL tensorization ported verbatim from V5-M39 for self-containment) -/

section Window

variable {X : Type*} [Fintype X]

/-- The i.i.d. law of an `n`-window. -/
def iid (p : X → ℝ) (n : ℕ) : (Fin n → X) → ℝ := fun ω => ∏ i, p (ω i)

omit [Fintype X] in
theorem iid_pos {p : X → ℝ} (hp : ∀ a, 0 < p a) (n : ℕ) (ω : Fin n → X) : 0 < iid p n ω :=
  Finset.prod_pos (fun i _ => hp (ω i))

theorem sum_iid {p : X → ℝ} (hp1 : ∑ a, p a = 1) (n : ℕ) : ∑ ω, iid p n ω = 1 := by
  unfold iid
  rw [← Fintype.sum_pow, hp1, one_pow]

theorem sum_iid_mul (p : X → ℝ) (hp1 : ∑ a, p a = 1) (n : ℕ) (i : Fin n) (g : X → ℝ) :
    ∑ ω : Fin n → X, iid p n ω * g (ω i) = ∑ a, p a * g a := by
  classical
  let F : Fin n → X → ℝ := fun j a => if j = i then p a * g a else p a
  have hF : ∀ ω : Fin n → X, iid p n ω * g (ω i) = ∏ j, F j (ω j) := by
    intro ω
    have : ∀ j, F j (ω j) = p (ω j) * (if j = i then g (ω j) else 1) := by
      intro j
      by_cases h : j = i <;> simp [F, h]
    rw [Finset.prod_congr rfl (fun j _ => this j), Finset.prod_mul_distrib,
      Finset.prod_ite_eq' Finset.univ i (fun j => g (ω j))]
    simp [iid]
  rw [Finset.sum_congr rfl (fun ω _ => hF ω), ← Fintype.prod_sum]
  have hcol : ∀ j, ∑ a, F j a = if j = i then ∑ a, p a * g a else 1 := by
    intro j
    by_cases h : j = i <;> simp [F, h, hp1]
  rw [Finset.prod_congr rfl (fun j _ => hcol j), Finset.prod_ite_eq' Finset.univ i]
  simp

/-- **KL tensorization** (V5-M39 `kl_iid`). `KL(pⁿ ‖ qⁿ) = n · KL(p ‖ q)`. -/
theorem kl_iid {p q : X → ℝ} (hp : ∀ a, 0 < p a) (hq : ∀ a, 0 < q a)
    (hp1 : ∑ a, p a = 1) (n : ℕ) : kl (iid p n) (iid q n) = n * kl p q := by
  unfold kl
  have hlog : ∀ ω : Fin n → X,
      Real.log (iid p n ω / iid q n ω) = ∑ i, Real.log (p (ω i) / q (ω i)) := by
    intro ω
    unfold iid
    rw [← Finset.prod_div_distrib, Real.log_prod]
    intro i _
    exact (div_pos (hp _) (hq _)).ne'
  simp_rw [hlog, Finset.mul_sum]
  rw [Finset.sum_comm]
  rw [show (∑ i : Fin n, ∑ ω : Fin n → X, iid p n ω * Real.log (p (ω i) / q (ω i))) =
      ∑ _i : Fin n, ∑ a, p a * Real.log (p a / q a) from
    Finset.sum_congr rfl (fun i _ => sum_iid_mul p hp1 n i (fun a => Real.log (p a / q a)))]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Finset.mul_sum]

/-- **Le Cam `log(1/α)/KL` detection-delay floor.** Every alarm on `n`-windows with false
alarm `≤ α` under the i.i.d. null and miss `≤ β` under the i.i.d. drift satisfies
`(1 − β) · log(1/α) − 1 ≤ n · KL(q‖p)`. -/
theorem delay_floor {p q : X → ℝ} (hp : ∀ a, 0 < p a) (hq : ∀ a, 0 < q a)
    (hp1 : ∑ a, p a = 1) (hq1 : ∑ a, q a = 1) (n : ℕ) (T : (Fin n → X) → Bool) {α β : ℝ}
    (hα : 0 < α) (hα1 : α ≤ 1) (hfa : falseAlarm (iid p n) T ≤ α)
    (hmiss : miss (iid q n) T ≤ β) :
    (1 - β) * Real.log (1 / α) - 1 ≤ n * kl q p := by
  rw [← kl_iid hq hp hq1 n]
  exact kl_event_floor (iid q n) (iid p n) (iid_pos hq n) (iid_pos hp n) (sum_iid hq1 n)
    (sum_iid hp1 n) T hα hα1 hfa hmiss

/-- The delay floor in quotient form: `n ≥ ((1 − β) log(1/α) − 1) / KL(q‖p)`. -/
theorem delay_floor_div {p q : X → ℝ} (hp : ∀ a, 0 < p a) (hq : ∀ a, 0 < q a)
    (hp1 : ∑ a, p a = 1) (hq1 : ∑ a, q a = 1) (hkl : 0 < kl q p) (n : ℕ)
    (T : (Fin n → X) → Bool) {α β : ℝ} (hα : 0 < α) (hα1 : α ≤ 1)
    (hfa : falseAlarm (iid p n) T ≤ α) (hmiss : miss (iid q n) T ≤ β) :
    ((1 - β) * Real.log (1 / α) - 1) / kl q p ≤ n := by
  rw [div_le_iff₀ hkl]
  exact delay_floor hp hq hp1 hq1 n T hα hα1 hfa hmiss

/-- The e-process window alarm: latch as soon as cumulative wealth reaches `c`. -/
def alarmW (e : List X → X → ℝ) (c : ℝ) : (n : ℕ) → List X → ℝ → (Fin n → X) → Bool
  | 0, _, w, _ => decide (c ≤ w)
  | n + 1, h, w, ω => decide (c ≤ w) || alarmW e c n (ω 0 :: h) (w * e h (ω 0)) (Fin.tail ω)

theorem sum_fin_succ_pi (n : ℕ) (g : (Fin (n + 1) → X) → ℝ) :
    ∑ ω, g ω = ∑ x, ∑ ω : Fin n → X, g (Fin.cons x ω) := by
  rw [← Fintype.sum_prod_type']
  exact (Fintype.sum_equiv (Fin.consEquiv fun _ => X) _ _ fun xp => rfl).symm

/-- **Window/tree bridge (exact).** The alarm mass of the e-process window alarm under the
i.i.d. law `p` equals the tree crossing probability. -/
theorem bridge (p : X → ℝ) (hp1 : ∑ x, p x = 1) (e : List X → X → ℝ) (c : ℝ) :
    ∀ (n : ℕ) (h : List X) (w : ℝ),
      falseAlarm (iid p n) (alarmW e c n h w) = cross (fun _ => p) e c n h w := by
  intro n
  induction n with
  | zero =>
    intro h w
    by_cases hc : c ≤ w <;> simp [falseAlarm, alarmW, cross, iid, hc]
  | succ n ih =>
    intro h w
    by_cases hc : c ≤ w
    · have hT : ∀ ω, alarmW e c (n + 1) h w ω = true := by
        intro ω
        simp [alarmW, hc]
      unfold falseAlarm
      simp [hT, sum_iid hp1, cross, hc]
    · have hA : ∀ ω : Fin (n + 1) → X, alarmW e c (n + 1) h w ω =
          alarmW e c n (ω 0 :: h) (w * e h (ω 0)) (Fin.tail ω) := by
        intro ω
        simp [alarmW, hc]
      unfold falseAlarm
      simp only [hA]
      simp only [cross, hc, ↓reduceIte]
      rw [sum_fin_succ_pi]
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [← ih (x :: h) (w * e h x)]
      unfold falseAlarm
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun ω _ => ?_
      have hiid : iid p (n + 1) (Fin.cons x ω) = p x * iid p n ω := by
        simp [iid, Fin.prod_univ_succ]
      simp only [Fin.cons_zero, Fin.tail_cons, hiid]
      split_ifs <;> simp

/-- **Ville on windows.** The e-process window alarm (any valid bets) has false alarm `≤ α`
at every horizon. -/
theorem ville_window (p : X → ℝ) (hp : ∀ x, 0 ≤ p x) (hp1 : ∑ x, p x = 1)
    (e : List X → X → ℝ) (he : ∀ h x, 0 ≤ e h x) (hmean : ∀ h, ∑ x, p x * e h x ≤ 1)
    {α : ℝ} (hα : 0 < α) (n : ℕ) :
    falseAlarm (iid p n) (alarmW e (1 / α) n [] 1) ≤ α := by
  rw [bridge p hp1 e (1 / α) n [] 1]
  have h := tree_ville (fun _ => p) e (fun _ x => hp x) he hmean (1 / α) n [] 1 zero_le_one
  calc cross (fun _ => p) e (1 / α) n [] 1
      = α * (1 / α * cross (fun _ => p) e (1 / α) n [] 1) := by field_simp
    _ ≤ α * 1 := mul_le_mul_of_nonneg_left h hα.le
    _ = α := mul_one α

/-- **Composition: Ville e-detector delay floor.** The cumulative e-process thief alarm is
automatically level-`α` (Ville), hence any horizon at which it has miss `≤ β` obeys the Le Cam
floor `(1 − β) · log(1/α) − 1 ≤ n · KL(q‖p)`. -/
theorem edetector_delay_floor {p q : X → ℝ} (hp : ∀ a, 0 < p a) (hq : ∀ a, 0 < q a)
    (hp1 : ∑ a, p a = 1) (hq1 : ∑ a, q a = 1) (e : List X → X → ℝ) (he : ∀ h x, 0 ≤ e h x)
    (hmean : ∀ h, ∑ x, p x * e h x ≤ 1) {α β : ℝ} (hα : 0 < α) (hα1 : α ≤ 1) (n : ℕ)
    (hmiss : miss (iid q n) (alarmW e (1 / α) n [] 1) ≤ β) :
    (1 - β) * Real.log (1 / α) - 1 ≤ n * kl q p :=
  delay_floor hp hq hp1 hq1 n _ hα hα1
    (ville_window p (fun x => (hp x).le) hp1 e he hmean hα n) hmiss

/-- Miss of the window alarm in tree form. -/
theorem miss_alarmW (q : X → ℝ) (hq1 : ∑ x, q x = 1) (e : List X → X → ℝ) (c : ℝ) (n : ℕ)
    (h : List X) (w : ℝ) :
    miss (iid q n) (alarmW e c n h w) = 1 - cross (fun _ => q) e c n h w := by
  rw [← bridge q hq1 e c n h w, miss_eq_compl]
  have := falseAlarm_add_compl (iid q n) (alarmW e c n h w)
  rw [sum_iid hq1] at this
  linarith

end Window

/-! ## Part E. Bernoulli thief drift `1/2 → 1/2 + ε`: both sides of `n* = Θ(log(1/α)/ε²)` -/

section Bernoulli

/-- The `λ = ε` thief bet `1 ± ε`. -/
def betE (ε : ℝ) : List Bool → Bool → ℝ := fun _ b => if b then 1 + ε else 1 - ε

@[simp] theorem betE_true (ε : ℝ) (h : List Bool) : betE ε h true = 1 + ε := by simp [betE]

@[simp] theorem betE_false (ε : ℝ) (h : List Bool) : betE ε h false = 1 - ε := by simp [betE]

theorem bern_pos {m : ℝ} (h0 : 0 < m) (h1 : m < 1) (b : Bool) : 0 < bern m b := by
  cases b <;> simp [h0, h1]

theorem betE_valid (ε : ℝ) (h : List Bool) : ∑ b, bern (1 / 2) b * betE ε h b = 1 := by
  rw [Fintype.sum_bool]
  simp [betE]
  ring

theorem betE_contract {ε : ℝ} (h0 : 0 ≤ ε) (h1 : ε < 1) (h : List Bool) :
    ∑ b, bern (1 / 2 + ε) b / betE ε h b ≤ 1 - ε ^ 2 := by
  rw [Fintype.sum_bool]
  simp only [bern_true, bern_false, betE_true, betE_false]
  have hp : 0 < 1 + ε := by linarith
  have hm : 0 < 1 - ε := by linarith
  rw [div_add_div _ _ hp.ne' hm.ne', div_le_iff₀ (mul_pos hp hm)]
  nlinarith [sq_nonneg ε, mul_nonneg h0 h0, mul_nonneg (mul_nonneg h0 h0) (mul_nonneg h0 h0)]

/-- `KL(bern(1/2 + ε) ‖ bern(1/2)) ≤ 4ε²`. -/
theorem kl_bern_alt_le {ε : ℝ} (h0 : 0 ≤ ε) (h1 : ε < 1 / 2) :
    kl (bern (1 / 2 + ε)) (bern (1 / 2)) ≤ 4 * ε ^ 2 := by
  have hkl : kl (bern (1 / 2 + ε)) (bern (1 / 2)) =
      (1 / 2 + ε) * Real.log ((1 / 2 + ε) / (1 / 2)) +
        (1 - (1 / 2 + ε)) * Real.log ((1 - (1 / 2 + ε)) / (1 - 1 / 2)) := by
    unfold kl
    rw [Fintype.sum_bool, bern_true, bern_true, bern_false, bern_false]
  have l1 := Real.log_le_sub_one_of_pos (show 0 < (1 / 2 + ε) / (1 / 2) by positivity)
  have l2 := Real.log_le_sub_one_of_pos
    (show 0 < (1 - (1 / 2 + ε)) / (1 - 1 / 2) by
      apply div_pos <;> linarith)
  have m1 := mul_le_mul_of_nonneg_left l1 (show 0 ≤ 1 / 2 + ε by linarith)
  have m2 := mul_le_mul_of_nonneg_left l2 (show 0 ≤ 1 - (1 / 2 + ε) by linarith)
  have e : (1 / 2 + ε) * ((1 / 2 + ε) / (1 / 2) - 1) +
      (1 - (1 / 2 + ε)) * ((1 - (1 / 2 + ε)) / (1 - 1 / 2) - 1) = 4 * ε ^ 2 := by ring
  rw [hkl]
  linarith

/-- Miss of the Bernoulli thief e-process alarm: `≤ (1/α)(1 − ε²)ⁿ`. -/
theorem bern_eprocess_miss {ε : ℝ} (h0 : 0 ≤ ε) (h1 : ε ≤ 1 / 2) {α : ℝ} (hα : 0 < α)
    (n : ℕ) :
    miss (iid (bern (1 / 2 + ε)) n) (alarmW (betE ε) (1 / α) n [] 1) ≤
      1 / α * (1 - ε ^ 2) ^ n := by
  rw [miss_alarmW _ (bern_sum _)]
  have hpow := tree_power (fun _ => bern (1 / 2 + ε)) (betE ε)
    (fun _ b => by cases b <;> simp <;> linarith) (fun _ => bern_sum _)
    (fun _ b => by cases b <;> simp [betE] <;> linarith)
    (show 0 ≤ 1 - ε ^ 2 by nlinarith) (fun h => betE_contract h0 (by linarith) h)
    (show 0 ≤ 1 / α by positivity) n [] 1 zero_le_one
  linarith

/-- **Upper side.** The Bernoulli thief e-process has miss `≤ β` as soon as
`log(1/(αβ)) ≤ n ε²`. -/
theorem bern_eprocess_upper {ε : ℝ} (h0 : 0 ≤ ε) (h1 : ε ≤ 1 / 2) {α β : ℝ} (hα : 0 < α)
    (hβ : 0 < β) (n : ℕ) (hn : Real.log (1 / (α * β)) ≤ n * ε ^ 2) :
    miss (iid (bern (1 / 2 + ε)) n) (alarmW (betE ε) (1 / α) n [] 1) ≤ β := by
  have hm := bern_eprocess_miss h0 h1 hα n
  have hρ : 1 - ε ^ 2 ≤ Real.exp (-(ε ^ 2)) := by linarith [Real.add_one_le_exp (-(ε ^ 2))]
  have hρ0 : 0 ≤ 1 - ε ^ 2 := by nlinarith
  have h2 : (1 - ε ^ 2) ^ n ≤ Real.exp (-(ε ^ 2)) ^ n := pow_le_pow_left₀ hρ0 hρ n
  rw [← Real.exp_nat_mul] at h2
  have h3 : Real.exp (n * -(ε ^ 2)) ≤ α * β := by
    rw [← Real.exp_log (mul_pos hα hβ)]
    apply Real.exp_le_exp.2
    rw [one_div, Real.log_inv] at hn
    linarith
  calc miss (iid (bern (1 / 2 + ε)) n) (alarmW (betE ε) (1 / α) n [] 1)
      ≤ 1 / α * (1 - ε ^ 2) ^ n := hm
    _ ≤ 1 / α * (α * β) := mul_le_mul_of_nonneg_left (h2.trans h3) (by positivity)
    _ = β := by field_simp

/-- **Lower side (Le Cam floor, Bernoulli).** Every alarm, sequential or not, with false alarm
`≤ α` and miss `≤ β` at horizon `n` obeys `(1 − β) log(1/α) − 1 ≤ 4 n ε²`. -/
theorem bern_delay_floor {ε : ℝ} (h0 : 0 < ε) (h1 : ε < 1 / 2) {α β : ℝ} (hα : 0 < α)
    (hα1 : α ≤ 1) (n : ℕ) (T : (Fin n → Bool) → Bool)
    (hfa : falseAlarm (iid (bern (1 / 2)) n) T ≤ α)
    (hmiss : miss (iid (bern (1 / 2 + ε)) n) T ≤ β) :
    (1 - β) * Real.log (1 / α) - 1 ≤ n * (4 * ε ^ 2) := by
  have hf := delay_floor (p := bern (1 / 2)) (q := bern (1 / 2 + ε))
    (bern_pos (by norm_num) (by norm_num)) (bern_pos (by linarith) (by linarith))
    (bern_sum _) (bern_sum _) n T hα hα1 hfa hmiss
  have hk := kl_bern_alt_le h0.le h1
  have : (n : ℝ) * kl (bern (1 / 2 + ε)) (bern (1 / 2)) ≤ n * (4 * ε ^ 2) :=
    mul_le_mul_of_nonneg_left hk (Nat.cast_nonneg n)
  linarith

/-- **Bracket theorem.** For the Bernoulli thief drift, simultaneously:
(i) the cumulative e-process is anytime level-`α` at every horizon (Ville);
(ii) it reaches miss `≤ β` once `log(1/(αβ)) ≤ n ε²` (upper side);
(iii) **no** alarm at all can reach false alarm `≤ α` and miss `≤ β` before
`(1 − β) log(1/α) − 1 ≤ 4 n ε²` (lower side);
(iv) every anytime-valid memoryless alarm is blind at every horizon. -/
theorem thief_bracket {ε : ℝ} (h0 : 0 < ε) (h1 : ε < 1 / 2) {α β : ℝ} (hα : 0 < α)
    (hα1 : α < 1) (hβ : 0 < β) :
    (∀ n, falseAlarm (iid (bern (1 / 2)) n) (alarmW (betE ε) (1 / α) n [] 1) ≤ α) ∧
    (∀ n : ℕ, Real.log (1 / (α * β)) ≤ n * ε ^ 2 →
      miss (iid (bern (1 / 2 + ε)) n) (alarmW (betE ε) (1 / α) n [] 1) ≤ β) ∧
    (∀ (n : ℕ) (T : (Fin n → Bool) → Bool), falseAlarm (iid (bern (1 / 2)) n) T ≤ α →
      miss (iid (bern (1 / 2 + ε)) n) T ≤ β →
      (1 - β) * Real.log (1 / α) - 1 ≤ n * (4 * ε ^ 2)) ∧
    (∀ R : Bool → Bool, (∀ N, memo (bern (1 / 2)) R N ≤ α) →
      ∀ N, memo (bern (1 / 2 + ε)) R N = 0) := by
  refine ⟨fun n => ?_, fun n hn => bern_eprocess_upper h0.le h1.le hα hβ n hn,
    fun n T hfa hmiss => bern_delay_floor h0 h1 hα hα1.le n T hfa hmiss, fun R hval => ?_⟩
  · exact ville_window (bern (1 / 2)) (fun b => (bern_pos (by norm_num) (by norm_num) b).le)
      (bern_sum _) (betE ε) (fun _ b => by cases b <;> simp [betE] <;> linarith)
      (fun h => (betE_valid ε h).le) hα n
  · exact memoryless_blind_power (bern (1 / 2)) (bern (1 / 2 + ε))
      (bern_pos (by norm_num) (by norm_num)) (bern_sum _) R hα.le hα1 hval

/-- `log 20 ≥ 2` (from `e < 2.7182818286`). -/
theorem two_le_log_twenty : 2 ≤ Real.log 20 := by
  rw [Real.le_log_iff_exp_le (by norm_num)]
  have h := Real.exp_one_lt_d9
  have h2 : Real.exp 2 = Real.exp 1 ^ 2 := by
    rw [← Real.exp_nat_mul]
    norm_num
  rw [h2]
  nlinarith [Real.exp_pos 1]

/-- `log 200 ≤ 6` (from `e > 2.7182818283`). -/
theorem log_two_hundred_le_six : Real.log 200 ≤ 6 := by
  rw [Real.log_le_iff_le_exp (by norm_num)]
  have h := Real.exp_one_gt_d9
  have h6 : Real.exp 6 = Real.exp 1 ^ 6 := by
    rw [← Real.exp_nat_mul]
    norm_num
  rw [h6]
  have h0 : (0 : ℝ) ≤ 2.7182818283 := by norm_num
  have := pow_le_pow_left₀ h0 h.le 6
  nlinarith

/-- **Kill-bar bracket witness** at `(α, β, ε) = (1/20, 1/10, 1/10)`: no alarm whatsoever meets
the bar before `n = 20`, while the cumulative e-process meets it by `n = 600`
(`20 ≤ n* ≤ 600`). -/
theorem kill_bar_bracket :
    (∀ (n : ℕ) (T : (Fin n → Bool) → Bool),
      falseAlarm (iid (bern (1 / 2)) n) T ≤ 1 / 20 →
      miss (iid (bern (1 / 2 + 1 / 10)) n) T ≤ 1 / 10 → 20 ≤ n) ∧
    falseAlarm (iid (bern (1 / 2)) 600) (alarmW (betE (1 / 10)) (1 / (1 / 20)) 600 [] 1) ≤
      1 / 20 ∧
    miss (iid (bern (1 / 2 + 1 / 10)) 600) (alarmW (betE (1 / 10)) (1 / (1 / 20)) 600 [] 1) ≤
      1 / 10 := by
  obtain ⟨hv, hu, hl, -⟩ := thief_bracket (ε := 1 / 10) (by norm_num) (by norm_num)
    (α := 1 / 20) (β := 1 / 10) (by norm_num) (by norm_num) (by norm_num)
  refine ⟨fun n T hfa hmiss => ?_, hv 600, hu 600 ?_⟩
  · have h := hl n T hfa hmiss
    have hlog : Real.log (1 / (1 / 20 : ℝ)) = Real.log 20 := by norm_num
    rw [hlog] at h
    have h20 := two_le_log_twenty
    have hn : (20 : ℝ) ≤ n := by nlinarith
    exact_mod_cast hn
  · have hlog : Real.log (1 / ((1 / 20 : ℝ) * (1 / 10))) = Real.log 200 := by norm_num
    rw [hlog]
    have := log_two_hundred_le_six
    norm_num
    linarith

/-- **Validity is necessary for the floor.** The always-on test has miss `0` at horizon `0`,
yet `(1 − 0) log 20 − 1 > 0 = 0 · KL`: the false-alarm hypothesis cannot be dropped. -/
theorem floor_needs_validity :
    miss (iid (bern (1 / 2 + 1 / 10)) 0) (fun _ => true) = 0 ∧
      falseAlarm (iid (bern (1 / 2)) 0) (fun _ => true) = 1 ∧
      ¬ ((1 - 0) * Real.log (1 / (1 / 20 : ℝ)) - 1 ≤
        (0 : ℕ) * kl (bern (1 / 2 + 1 / 10)) (bern (1 / 2))) := by
  refine ⟨by simp [miss], by simp [falseAlarm, iid], ?_⟩
  have h20 := two_le_log_twenty
  have hlog : Real.log (1 / (1 / 20 : ℝ)) = Real.log 20 := by norm_num
  rw [hlog]
  simp
  linarith

end Bernoulli

end

end JubileeV6.M33

#print axioms JubileeV6.M33.mem_surv
#print axioms JubileeV6.M33.surv_measurableSet_filt
#print axioms JubileeV6.M33.surv_measurableSet
#print axioms JubileeV6.M33.ville_core
#print axioms JubileeV6.M33.crossed_eq
#print axioms JubileeV6.M33.ville_maximal
#print axioms JubileeV6.M33.ville_finite
#print axioms JubileeV6.M33.ville_anytime
#print axioms JubileeV6.M33.cross_above
#print axioms JubileeV6.M33.cross_zero_wealth
#print axioms JubileeV6.M33.cross_nonneg
#print axioms JubileeV6.M33.cross_le_one
#print axioms JubileeV6.M33.tree_ville
#print axioms JubileeV6.M33.bern_true
#print axioms JubileeV6.M33.bern_false
#print axioms JubileeV6.M33.bern_sum
#print axioms JubileeV6.M33.ville_tight
#print axioms JubileeV6.M33.allIn_valid
#print axioms JubileeV6.M33.super_needed
#print axioms JubileeV6.M33.nonneg_needed
#print axioms JubileeV6.M33.tree_power
#print axioms JubileeV6.M33.memo_closed
#print axioms JubileeV6.M33.memoryless_not_anytime
#print axioms JubileeV6.M33.memo_silent
#print axioms JubileeV6.M33.memoryless_valid_iff_blind
#print axioms JubileeV6.M33.memoryless_blind_power
#print axioms JubileeV6.M33.falseAlarm_nonneg
#print axioms JubileeV6.M33.falseAlarm_pos
#print axioms JubileeV6.M33.falseAlarm_add_compl
#print axioms JubileeV6.M33.miss_eq_compl
#print axioms JubileeV6.M33.xlog_ge
#print axioms JubileeV6.M33.logsum_event
#print axioms JubileeV6.M33.event_dpi
#print axioms JubileeV6.M33.kl_event_floor
#print axioms JubileeV6.M33.iid_pos
#print axioms JubileeV6.M33.sum_iid
#print axioms JubileeV6.M33.sum_iid_mul
#print axioms JubileeV6.M33.kl_iid
#print axioms JubileeV6.M33.delay_floor
#print axioms JubileeV6.M33.delay_floor_div
#print axioms JubileeV6.M33.sum_fin_succ_pi
#print axioms JubileeV6.M33.bridge
#print axioms JubileeV6.M33.ville_window
#print axioms JubileeV6.M33.edetector_delay_floor
#print axioms JubileeV6.M33.miss_alarmW
#print axioms JubileeV6.M33.betE_true
#print axioms JubileeV6.M33.betE_false
#print axioms JubileeV6.M33.bern_pos
#print axioms JubileeV6.M33.betE_valid
#print axioms JubileeV6.M33.betE_contract
#print axioms JubileeV6.M33.kl_bern_alt_le
#print axioms JubileeV6.M33.bern_eprocess_miss
#print axioms JubileeV6.M33.bern_eprocess_upper
#print axioms JubileeV6.M33.bern_delay_floor
#print axioms JubileeV6.M33.thief_bracket
#print axioms JubileeV6.M33.two_le_log_twenty
#print axioms JubileeV6.M33.log_two_hundred_le_six
#print axioms JubileeV6.M33.kill_bar_bracket
#print axioms JubileeV6.M33.floor_needs_validity
