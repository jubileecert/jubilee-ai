import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Data.Fin.Tuple.Sort
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.Floor.Semiring
import Mathlib.Order.Interval.Finset.Fin
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases

/-!
# V9-M42 — Eval-to-Prod Structural Mirages: Exact Bayes OOD Precision Inversion,
#          Covariance Scissors, Shortcut Blindness & TV Shift Bound

Jubilee AI v9.0 · Operation Frontier Drop-In · Stage-2 formal verification miner `V9-M42` (Domain F7).
Targeted Mathlib imports ONLY (no monolithic `import Mathlib`), `set_option autoImplicit false`,
zero proof holes, zero custom axioms, zero kernel-bypassing evaluation.

Unifies Claude `F7-B08` and Track-B `F7-B07` into a single machine-checked audit foundation:

* **Part 1 — Exact Bayes Base-Rate OOD Precision Inversion (`bayes_ood_precision_inversion`):**
  - Exact `iff` over `ℝ`: production precision reaches target `P` IFF false-accept rate
    `f ≤ maxFalseAccept π r P = (π / (1 - π)) * ((1 - P) / P) * r`.
  - Sharp `Upper == Lower` boundary attainment (`bayes_precision_exact_boundary`) and exact
    odds-ratio compression law (`bayes_false_accept_odds_ratio`).
  - Exact integer cross-multiplied certificate (`bayes_ood_precision_inversion_nat`) bridged to `ℝ`
    (`bayes_nat_iff_real`).
  - Obstruction (`obstruction_5050_to_low_base_rate_16x_cliff`): moving from `50/50` eval (`π = 1/2`)
    to low-base-rate production (`π = 1/17`) compresses `f_max` by exactly `16×` and collapses
    precision from `20/21 ≥ 95%` to `5/9 < 95%`.
  - Two concrete realizability witnesses (`witness_bayes_fix_1_low_base_rate_16x`,
    `witness_bayes_fix_2_80ood_and_95ood`).

* **Part 2 — Covariance-Inflation Scissors & Keyed-Lookup Shortcut Blindness:**
  - Exact quadratic scaling (`nsq_smul`, `dcF_paraphrase_absorbs_tangent`) and exact `Upper == Lower`
    scissors separation law (`covariance_scissors_tradeoff`, `covariance_scissors_empirical_sum`):
    whenever variance inflation pushes production scores across the nearby OOD floor, NO single
    scalar threshold can avoid BOTH recall collapse and OOD false acceptance.
  - Constructive fix (`subspace_ellipsoid_breaks_scissors`): calibrating a tangent ellipsoid
    `quad P c ≤ R²` over noisy paraphrases absorbs wrapper variance while keeping orthogonal
    residual threshold `τ` strictly below nearby OOD (`2` concrete witnesses).
  - Keyed-lookup shortcut blindness (`keyed_eval_blind`, `keyed_benchmark_unidentifiable`):
    keyed benchmarks cannot separate a real semantic router from a key-lookup shortcut.
  - Constructive fixes (`key_stripped_audit_separates`, `dense_band_veto_blocks_sponge`) plus
    `2` concrete witnesses.

* **Part 3 — Tight Total-Variation Shift Bound & Exchangeable Conformal Gate:**
  - `tv_shift_bound_tight`: exact `Upper == Lower` sharpness (`IsGreatest`) of
    `|E_P[f] - E_Q[f]| ≤ TV(P, Q)` over `[0, 1]` metrics AND over binary `{0, 1}` accuracy indicators
    (`tv_shift_bound_tight_binary`), plus the Proverbs 30 disjoint-support wall (`tv_disjoint_support_wall`)
    and empirical positional shift bridge (`positional_shift_bound`), with `2` concrete witnesses.
  - `conformal_tau_coverage_iff_exchangeable`: exact `iff` proving exact finite-sample conformal
    coverage `k / N` holds across all target ranks `k ≤ N` IFF the test-slot assignment `w` is
    exchangeable (`∀ i, w i = 1 / N`), plus exact bracket `1 - α ≤ k / N < 1 - α + 1 / N`
    (`conformal_exchangeable_bracket`), TV-degraded coverage lower bound under drift
    (`conformal_coverage_under_tv_shift`), non-exchangeable collapse obstruction
    (`obstruction_nonexchangeable_conformal_collapse`), and `2` concrete witnesses.

* **Part 4 — Unified Audit Gate & Jubilee Invariants (`k!`, `Hot == Cold`, `SAFETY`):**
  - `auditGate_perm_invariant` (`k!` enrollment/calibration order invariance),
  - `auditGate_hot_eq_cold` (`Hot == Cold` / `DelSHA == 0` under excision),
  - `safety_dominates_audit_gate` (unconditional `SAFETY` veto dominance).

Proverbs 30 Honesty: all theorems certify exact properties of the mathematical models defined
here; empirical runtime reproduction is verified offline on CPU by `verify.py`, and live
multi-GPU / closed-API traffic statistics remain `[UNMEASURED - ABSTAIN]`.
-/

set_option autoImplicit false

noncomputable section

namespace V9M42

open Finset

/-! ## Part 1 — Exact Bayes Base-Rate OOD Precision Inversion & 16× Cliff -/

section BayesPrecisionInversion

/-- Production firing precision as a function of in-domain base rate `π`, recall `r`,
and OOD false-acceptance rate `f`: `π·r / (π·r + (1 - π)·f)`. -/
def bayesPrecision (π r f : ℝ) : ℝ :=
  (π * r) / (π * r + (1 - π) * f)

/-- Exact maximum allowable OOD false-acceptance rate to achieve target precision `P`
at in-domain base rate `π` and recall `r`. -/
def maxFalseAccept (π r P : ℝ) : ℝ :=
  (π / (1 - π)) * ((1 - P) / P) * r

/-- Under positive in-domain base rate `π ∈ (0, 1)`, positive recall `r > 0`, and
nonnegative false-acceptance rate `f ≥ 0`, the Bayes precision denominator is strictly positive. -/
theorem bayesPrecision_denom_pos (π r f : ℝ) (hπ0 : 0 < π) (hπ1 : π < 1)
    (hr : 0 < r) (hf : 0 ≤ f) :
    0 < π * r + (1 - π) * f := by
  have h1 : 0 < π * r := mul_pos hπ0 hr
  have h2 : 0 ≤ (1 - π) * f := mul_nonneg (by linarith) hf
  linarith

/-- **Exact Bayes Base-Rate OOD Precision Inversion Iff.**
For `π ∈ (0, 1)`, `r > 0`, `f ≥ 0`, and target precision `P > 0`, production precision
reaches at least `P` **if and only if** `f ≤ maxFalseAccept π r P`. -/
theorem bayes_ood_precision_inversion (π r f P : ℝ)
    (hπ0 : 0 < π) (hπ1 : π < 1) (hr : 0 < r) (hf : 0 ≤ f)
    (hP0 : 0 < P) :
    P ≤ bayesPrecision π r f ↔ f ≤ maxFalseAccept π r P := by
  have hden : 0 < π * r + (1 - π) * f := bayesPrecision_denom_pos π r f hπ0 hπ1 hr hf
  have h1mπ : 0 < 1 - π := by linarith
  unfold bayesPrecision maxFalseAccept
  rw [le_div_iff₀ hden]
  constructor
  · intro h
    have hmul : P * ((1 - π) * f) ≤ (1 - P) * (π * r) := by nlinarith
    have hpos : 0 < (1 - π) * P := mul_pos h1mπ hP0
    have hle : f * ((1 - π) * P) ≤ (π * (1 - P) * r) := by nlinarith
    have heq : (π / (1 - π)) * ((1 - P) / P) * r = (π * (1 - P) * r) / ((1 - π) * P) := by
      field_simp [h1mπ.ne', hP0.ne']
    rw [heq, le_div_iff₀ hpos]
    exact hle
  · intro h
    have hpos : 0 < (1 - π) * P := mul_pos h1mπ hP0
    have heq : (π / (1 - π)) * ((1 - P) / P) * r = (π * (1 - P) * r) / ((1 - π) * P) := by
      field_simp [h1mπ.ne', hP0.ne']
    rw [heq, le_div_iff₀ hpos] at h
    nlinarith

/-- **`Upper == Lower` Boundary Attainment.**
At `f = maxFalseAccept π r P`, production precision equals `P` identically (zero slack). -/
theorem bayes_precision_exact_boundary (π r P : ℝ)
    (hπ0 : 0 < π) (hπ1 : π < 1) (hr : 0 < r) (hP0 : 0 < P) :
    bayesPrecision π r (maxFalseAccept π r P) = P := by
  have h1mπ : (1 - π) ≠ 0 := by linarith
  have hPne : P ≠ 0 := hP0.ne'
  have hπr : π * r ≠ 0 := (mul_pos hπ0 hr).ne'
  unfold bayesPrecision maxFalseAccept
  field_simp [h1mπ, hPne, hπr]
  ring

/-- **Exact Base-Rate Odds-Ratio Compression Law.**
Moving from eval in-domain base rate `π_e` to production in-domain base rate `π_p` tightens
the maximum allowable OOD false-acceptance rate by EXACTLY the odds ratio
`(π_e · (1 - π_p)) / (π_p · (1 - π_e))`, independent of `r` and `P`! -/
theorem bayes_false_accept_odds_ratio (πe πp r P : ℝ)
    (hπe0 : 0 < πe) (hπe1 : πe < 1) (hπp0 : 0 < πp) (hπp1 : πp < 1)
    (hr : 0 < r) (hP0 : 0 < P) (hP1 : P < 1) :
    maxFalseAccept πe r P / maxFalseAccept πp r P =
      (πe * (1 - πp)) / (πp * (1 - πe)) := by
  have h1e : 1 - πe ≠ 0 := by linarith
  have h1p : 1 - πp ≠ 0 := by linarith
  have h1P : 1 - P ≠ 0 := by linarith
  unfold maxFalseAccept
  field_simp [hπe0.ne', hπp0.ne', h1e, h1p, hr.ne', hP0.ne', h1P]

/-- Exact integer cross-multiplied production precision predicate (zero floating-point error):
`pNum * (piIn * r + piOOD * f) ≤ pDen * (piIn * r)`. -/
def MeetsPrecisionNat (piIn piOOD r f pNum pDen : ℕ) : Prop :=
  pNum * (piIn * r + piOOD * f) ≤ pDen * (piIn * r)

/-- Exact integer cross-multiplied Bayes OOD precision inversion (`F7-B07` Nat certificate). -/
theorem bayes_ood_precision_inversion_nat (piIn piOOD r f pNum pDen : ℕ)
    (hp : pNum ≤ pDen) :
    MeetsPrecisionNat piIn piOOD r f pNum pDen ↔
      piOOD * f * pNum ≤ piIn * r * (pDen - pNum) := by
  unfold MeetsPrecisionNat
  have h1 : pNum * (piIn * r + piOOD * f) = piIn * r * pNum + piOOD * f * pNum := by
    ring
  have h2 : pDen * (piIn * r) = piIn * r * pNum + piIn * r * (pDen - pNum) := by
    have hsub : pNum + (pDen - pNum) = pDen := Nat.add_sub_of_le hp
    calc pDen * (piIn * r)
        = (pNum + (pDen - pNum)) * (piIn * r) := by rw [hsub]
      _ = piIn * r * pNum + piIn * r * (pDen - pNum) := by ring
  rw [h1, h2]
  exact Nat.add_le_add_iff_left

/-- Soundness bridge: the exact integer certificate `MeetsPrecisionNat` is equivalent to
the real-valued `bayesPrecision` criterion on rational base rates `piIn / (piIn + piOOD)`. -/
theorem bayes_nat_iff_real (piIn piOOD r f pNum pDen : ℕ)
    (hIn : 0 < piIn) (hOOD : 0 < piOOD) (hr : 0 < r) (hpDen : 0 < pDen) :
    MeetsPrecisionNat piIn piOOD r f pNum pDen ↔
      (pNum : ℝ) / pDen ≤
        bayesPrecision ((piIn : ℝ) / (piIn + piOOD)) (r : ℝ) (f : ℝ) := by
  have hInR : (0 : ℝ) < piIn := by exact_mod_cast hIn
  have hOODR : (0 : ℝ) < piOOD := by exact_mod_cast hOOD
  have hrR : (0 : ℝ) < r := by exact_mod_cast hr
  have hpDenR : (0 : ℝ) < pDen := by exact_mod_cast hpDen
  have htot : (0 : ℝ) < piIn + piOOD := by linarith
  have h1m : 1 - (piIn : ℝ) / (piIn + piOOD) = (piOOD : ℝ) / (piIn + piOOD) := by
    field_simp [htot.ne']
    ring
  have hden1 : (0 : ℝ) < (piIn : ℝ) * r + piOOD * f := by
    have hfR : (0 : ℝ) ≤ f := Nat.cast_nonneg f
    nlinarith
  have hbp :
      bayesPrecision ((piIn : ℝ) / (piIn + piOOD)) (r : ℝ) (f : ℝ) =
        ((piIn : ℝ) * r) / ((piIn : ℝ) * r + piOOD * f) := by
    unfold bayesPrecision
    rw [h1m]
    field_simp [htot.ne', hden1.ne']
  rw [hbp, div_le_div_iff₀ hpDenR hden1]
  rw [mul_comm ((piIn : ℝ) * r) (pDen : ℝ)]
  unfold MeetsPrecisionNat
  exact_mod_cast Iff.rfl

/-- **Obstruction Countermodel (`16×` Precision Cliff: `50/50` Eval → Low-Base-Rate Prod):**
Moving from a `50/50` benchmark (`π_eval = 1/2`) to low-base-rate production (`π_prod = 1/17`,
i.e. `94.12%` OOD) compresses `maxFalseAccept` by **EXACTLY `16×`**.
At `r = 9/10` and `95%` target precision (`P = 19/20`), a router with `f = 9/200` (`4.5%`):
  - **PASSES** `50/50` eval (`bayesPrecision = 20/21 ≈ 95.24% ≥ 95%`),
  - **COLLAPSES** on low-base-rate prod (`bayesPrecision = 5/9 ≈ 55.56% < 95%`, `44.4%` false hijacks!). -/
theorem obstruction_5050_to_low_base_rate_16x_cliff :
    maxFalseAccept (1 / 2) (9 / 10) (19 / 20) / maxFalseAccept (1 / 17) (9 / 10) (19 / 20) = 16 ∧
    bayesPrecision (1 / 2) (9 / 10) (9 / 200) = 20 / 21 ∧
    (19 / 20 : ℝ) ≤ bayesPrecision (1 / 2) (9 / 10) (9 / 200) ∧
    bayesPrecision (1 / 17) (9 / 10) (9 / 200) = 5 / 9 ∧
    bayesPrecision (1 / 17) (9 / 10) (9 / 200) < 19 / 20 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [bayes_false_accept_odds_ratio (1 / 2) (1 / 17) (9 / 10) (19 / 20)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num)]
    norm_num
  · unfold bayesPrecision; norm_num
  · unfold bayesPrecision; norm_num
  · unfold bayesPrecision; norm_num
  · unfold bayesPrecision; norm_num

/-- **Realizability Witness #1 (Bayes Fix for `50/50 → 1/17` Low-Base-Rate `16×` Cliff):**
Tightening OOD false acceptance to `f = 1/400` (`0.25% ≤ 9/3040`) restores production precision
above `95%` (`45/47 ≈ 95.74% ≥ 19/20`) and satisfies the exact integer certificate. -/
theorem witness_bayes_fix_1_low_base_rate_16x :
    (1 / 400 : ℝ) ≤ maxFalseAccept (1 / 17) (9 / 10) (19 / 20) ∧
    bayesPrecision (1 / 17) (9 / 10) (1 / 400) = 45 / 47 ∧
    (19 / 20 : ℝ) ≤ bayesPrecision (1 / 17) (9 / 10) (1 / 400) ∧
    MeetsPrecisionNat 1 16 9000 25 95 100 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold maxFalseAccept; norm_num
  · unfold bayesPrecision; norm_num
  · exact (bayes_ood_precision_inversion (1 / 17) (9 / 10) (1 / 400) (19 / 20)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)).mpr
      (by unfold maxFalseAccept; norm_num)
  · unfold MeetsPrecisionNat; norm_num

/-- **Realizability Witness #2 (Bayes Fix for `20%-OOD → 80%-OOD` `16×` Cliff & `95%-OOD` Chat):**
Moving from `20%`-OOD eval (`π = 4/5`) to `80%`-OOD prod (`π = 1/5`) is also an exact `16×` cliff:
`f = 3/20` (`15%`) passes eval (`24/25 = 96%`) yet collapses to `3/5 = 60%` in prod;
certified `f = 1/100` (`1%`) passes `80%`-OOD (`45/47 ≈ 95.74% ≥ 95%`), and certified
`f = 1/500` (`0.2%`) passes `95%`-OOD general chat (`π = 1/20`, precision `450/469 ≈ 95.95% ≥ 95%`). -/
theorem witness_bayes_fix_2_80ood_and_95ood :
    maxFalseAccept (4 / 5) (9 / 10) (19 / 20) / maxFalseAccept (1 / 5) (9 / 10) (19 / 20) = 16 ∧
    (19 / 20 : ℝ) ≤ bayesPrecision (4 / 5) (9 / 10) (3 / 20) ∧
    bayesPrecision (1 / 5) (9 / 10) (3 / 20) = 3 / 5 ∧
    (19 / 20 : ℝ) ≤ bayesPrecision (1 / 5) (9 / 10) (1 / 100) ∧
    bayesPrecision (1 / 20) (9 / 10) (1 / 100) < 19 / 20 ∧
    (19 / 20 : ℝ) ≤ bayesPrecision (1 / 20) (9 / 10) (1 / 500) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [bayes_false_accept_odds_ratio (4 / 5) (1 / 5) (9 / 10) (19 / 20)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num)]
    norm_num
  · unfold bayesPrecision; norm_num
  · unfold bayesPrecision; norm_num
  · unfold bayesPrecision; norm_num
  · unfold bayesPrecision; norm_num
  · unfold bayesPrecision; norm_num

end BayesPrecisionInversion

/-! ## Part 2 — Covariance-Inflation Scissors & Keyed-Lookup Shortcut Blindness -/

section CovarianceScissors

/-- Squared Euclidean norm on `Fin k → ℝ`. -/
def nsq {k : ℕ} (v : Fin k → ℝ) : ℝ := ∑ i : Fin k, v i ^ 2

/-- Diagonal tangent Mahalanobis energy `∑ w_i · c_i²` (`CompactEllipsoidProfile` tangent term). -/
def quadDiag {r : ℕ} (w c : Fin r → ℝ) : ℝ := ∑ i : Fin r, w i * c i ^ 2

/-- Compact ellipsoid quotient score (`V6-M19` / `compact_ood_veto_v6.py`):
orthogonal residual `‖q‖²` plus hinge `max 0 (cᵀ W c - R²)`. -/
def dcF {r m : ℕ} (w : Fin r → ℝ) (R : ℝ) (c : Fin r → ℝ) (q : Fin m → ℝ) : ℝ :=
  nsq q + max 0 (quadDiag w c - R ^ 2)

/-- Scaling a deviation vector by noise-inflation factor `s` scales its squared norm by `s²`. -/
theorem nsq_smul {k : ℕ} (s : ℝ) (v : Fin k → ℝ) :
    nsq (fun i => s * v i) = s ^ 2 * nsq v := by
  unfold nsq
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  ring

/-- Inside the calibrated tangent ellipsoid `quadDiag w c ≤ R²`, the compact score equals the
pure orthogonal residual `‖q‖²` — completely absorbing bounded paraphrase/wrapper variance. -/
theorem dcF_paraphrase_absorbs_tangent {r m : ℕ} (w : Fin r → ℝ) (R : ℝ)
    (c : Fin r → ℝ) (q : Fin m → ℝ) (hc : quadDiag w c ≤ R ^ 2) :
    dcF w R c q = nsq q := by
  unfold dcF
  rw [max_eq_left (by linarith)]
  ring

/-- Orthogonal residual is always a lower bound on the compact ellipsoid score. -/
theorem nsq_le_dcF {r m : ℕ} (w : Fin r → ℝ) (R : ℝ) (c : Fin r → ℝ) (q : Fin m → ℝ) :
    nsq q ≤ dcF w R c q := by
  unfold dcF
  linarith [le_max_left (0 : ℝ) (quadDiag w c - R ^ 2)]

/-- **Exact Covariance-Inflation Scissors Tradeoff (`Upper == Lower` Dichotomy):**
1. A scalar threshold `τ` simultaneously accepts an inflated production query (score `lam * eClean`)
   and rejects a nearby OOD query (score `eOOD`) **if and only if** `lam * eClean < eOOD`.
2. **Scissors Wall:** Whenever clean eval is cleanly separated (`eClean < eOOD`), yet variance
   inflation `lam` pushes the production score onto or past `eOOD` (`eOOD ≤ lam * eClean`),
   for EVERY scalar threshold `τ : ℝ`, EITHER tight `τ` collapses production recall (`τ < lam * eClean`)
   OR inflated `τ` opens nearby OOD false acceptance (`eOOD ≤ τ`)! -/
theorem covariance_scissors_tradeoff (eClean lam eOOD : ℝ) :
    ((∃ τ : ℝ, lam * eClean ≤ τ ∧ τ < eOOD) ↔ lam * eClean < eOOD) ∧
    (eOOD ≤ lam * eClean → ∀ τ : ℝ, τ < lam * eClean ∨ eOOD ≤ τ) := by
  constructor
  · constructor
    · rintro ⟨τ, h1, h2⟩; linarith
    · intro h; exact ⟨lam * eClean, le_refl _, h⟩
  · intro h τ
    rcases lt_or_ge τ (lam * eClean) with hlt | hge
    · exact Or.inl hlt
    · exact Or.inr (le_trans h hge)

/-- **Finite-Sample Empirical Scissors Wall:**
Suppose `n` clean evaluation queries have scores `sEval` with `a ≤ sEval i`, production drift
inflates scores by `lam > 0`, and `m` nearby OOD queries have scores `sOOD j ≤ oodHi`.
Whenever `oodHi ≤ lam * a`, NO scalar threshold `τ` can achieve BOTH nonzero recall on the
drifted production cohort AND zero false acceptance on the nearby OOD cohort:
either `prodAccepted = 0` (total recall collapse) OR `oodAccepted = m` (`100%` OOD breach)! -/
theorem covariance_scissors_empirical_sum {n m : ℕ} (sEval : Fin n → ℝ) (sOOD : Fin m → ℝ)
    (lam a oodHi : ℝ) (hlam : 0 < lam)
    (hEval : ∀ i, a ≤ sEval i) (hOOD : ∀ j, sOOD j ≤ oodHi)
    (hScissors : oodHi ≤ lam * a) (τ : ℝ) :
    (univ.filter (fun i : Fin n => lam * sEval i ≤ τ)).card = 0 ∨
    (univ.filter (fun j : Fin m => sOOD j ≤ τ)).card = m := by
  rcases lt_or_ge τ (lam * a) with hlt | hge
  · left
    rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
    intro i _
    have hi : lam * a ≤ lam * sEval i := mul_le_mul_of_nonneg_left (hEval i) hlam.le
    linarith
  · right
    have hfilt : univ.filter (fun j : Fin m => sOOD j ≤ τ) = univ := by
      ext j
      simp only [mem_filter, mem_univ, true_and, iff_true]
      exact le_trans (hOOD j) (le_trans hScissors hge)
    rw [hfilt, Finset.card_univ, Fintype.card_fin]

/-- **Constructive Fix — Calibrated Tangent Ellipsoid Breaks the Covariance Scissors:**
When production wrapper/typo drift lies in the tangent subspace (`cProd = s • cClean`) while
nearby OOD sits at orthogonal residual `Δ_ood > τ`, calibrating the ellipsoid radius
`R_prod² ≥ s² · quadDiag w cClean` with tight orthogonal threshold `nsq qProd ≤ τ < Δ_ood`
simultaneously accepts the covariance-inflated production query (`dcF ≤ τ`) AND rejects the
nearby OOD query (`τ < dcF`), breaking the isotropic scalar-threshold scissors wall! -/
theorem subspace_ellipsoid_breaks_scissors {r m : ℕ} (w : Fin r → ℝ) (Rprod τ s : ℝ)
    (cClean : Fin r → ℝ) (qProd : Fin m → ℝ) (cOOD : Fin r → ℝ) (qOOD : Fin m → ℝ)
    (hR : s ^ 2 * quadDiag w cClean ≤ Rprod ^ 2)
    (hProdRes : nsq qProd ≤ τ)
    (hOODRes : τ < nsq qOOD) :
    dcF w Rprod (fun i => s * cClean i) qProd ≤ τ ∧
    τ < dcF w Rprod cOOD qOOD := by
  have hQuadScale : quadDiag w (fun i => s * cClean i) = s ^ 2 * quadDiag w cClean := by
    unfold quadDiag
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    ring
  have hcProd : quadDiag w (fun i => s * cClean i) ≤ Rprod ^ 2 := by
    rw [hQuadScale]; exact hR
  constructor
  · rw [dcF_paraphrase_absorbs_tangent w Rprod _ qProd hcProd]
    exact hProdRes
  · exact lt_of_lt_of_le hOODRes (nsq_le_dcF w Rprod cOOD qOOD)

/-- **Realizability Witness #1 (Covariance Scissors Wall vs Calibrated Ellipsoid Fix):**
With clean tangent deviation `cClean = ![1/5]` (`nsq = 1/25 = 0.04`), production drift `s = 5/2`
(`lam = 25/4 = 6.25`, inflating total isotropic norm² to `1/4 = 0.25`), and nearby OOD at
orthogonal residual `qOOD = ![1/3]` (`nsq = 1/9 ≈ 0.111`):
  - Isotropic scalar thresholding hits the exact scissors wall (`1/9 ≤ 1/4`: NO scalar `τ` works!),
  - Calibrated `CompactEllipsoid` (`w = ![1]`, `R_prod = 1/2`, `τ = 1/20`) accepts the noisy
    production query (`qProd = ![1/10]`, `dcF = 1/100 ≤ 1/20`) AND rejects OOD (`dcF = 1/9 > 1/20`)! -/
theorem witness_scissors_fix_1_isotropic_vs_ellipsoid :
    (¬ ∃ τ : ℝ, (25 / 4 : ℝ) * (1 / 25) ≤ τ ∧ τ < 1 / 9) ∧
    dcF (![(1 : ℝ)]) (1 / 2) (fun i => (5 / 2 : ℝ) * (![(1 / 5 : ℝ)] i)) (![(1 / 10 : ℝ)]) ≤ 1 / 20 ∧
    (1 / 20 : ℝ) < dcF (![(1 : ℝ)]) (1 / 2) (![(0 : ℝ)]) (![(1 / 3 : ℝ)]) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [(covariance_scissors_tradeoff (1 / 25) (25 / 4) (1 / 9)).1]
    norm_num
  · have h := subspace_ellipsoid_breaks_scissors
      (![(1 : ℝ)]) (1 / 2) (1 / 20) (5 / 2) (![(1 / 5 : ℝ)]) (![(1 / 10 : ℝ)])
      (![(0 : ℝ)]) (![(1 / 3 : ℝ)])
      (by simp [quadDiag]; norm_num)
      (by simp [nsq]; norm_num)
      (by simp [nsq]; norm_num)
    exact h.1
  · have h := subspace_ellipsoid_breaks_scissors
      (![(1 : ℝ)]) (1 / 2) (1 / 20) (5 / 2) (![(1 / 5 : ℝ)]) (![(1 / 10 : ℝ)])
      (![(0 : ℝ)]) (![(1 / 3 : ℝ)])
      (by simp [quadDiag]; norm_num)
      (by simp [nsq]; norm_num)
      (by simp [nsq]; norm_num)
    exact h.2

/-- **Realizability Witness #2 (2-D Anisotropic Tangent Ellipsoid Breaks Multi-Axis Scissors):**
With `w = ![4, 1]`, clean tangent `cClean = ![1/2, 3/2]`, drift `s = 2` (`lam = 4`, `R_prod = 4`),
noisy prod residual `qProd = ![1/2, 0]` (`nsq = 1/4 ≤ τ = 1/2`), and nearby OOD orthogonal
residual `qOOD = ![1, 0]` (`nsq = 1 > 1/2`):
  - Isotropic norm² of drifted prod is `1^2 + 3^2 + 1/4 = 41/4 > 1` (impossible for scalar `τ`),
  - Calibrated `CompactEllipsoid` accepts noisy prod AND rejects OOD cleanly! -/
theorem witness_scissors_fix_2_rotated_anisotropic :
    (¬ ∃ τ : ℝ, (4 : ℝ) * (5 / 2) ≤ τ ∧ τ < 1) ∧
    dcF (![(4 : ℝ), 1]) 4 (fun i => (2 : ℝ) * (![(1 / 2 : ℝ), 3 / 2] i)) (![(1 / 2 : ℝ), 0]) ≤ 1 / 2 ∧
    (1 / 2 : ℝ) < dcF (![(4 : ℝ), 1]) 4 (![(0 : ℝ), 0]) (![(1 : ℝ), 0]) := by
  have h := subspace_ellipsoid_breaks_scissors
    (![(4 : ℝ), 1]) 4 (1 / 2) 2 (![(1 / 2 : ℝ), 3 / 2]) (![(1 / 2 : ℝ), 0])
    (![(0 : ℝ), 0]) (![(1 : ℝ), 0])
    (by simp [quadDiag, Fin.sum_univ_two]; norm_num)
    (by simp [nsq, Fin.sum_univ_two]; norm_num)
    (by simp [nsq, Fin.sum_univ_two]; norm_num)
  refine ⟨?_, h.1, h.2⟩
  rw [(covariance_scissors_tradeoff (5 / 2) 4 1).1]
  norm_num

end CovarianceScissors

section ShortcutBlindness

/-- An evaluation item `(key?, semanticCode, goldSkill)`. Keyed benchmarks supply `some k`;
production natural-language traffic always strips the synthetic key (`none`). -/
structure EvalItem where
  key : Option ℕ
  sem : ℕ
  gold : ℕ
deriving Repr, DecidableEq

/-- Number of items routed to the gold skill by router `r`. -/
def evalCorrect (r : Option ℕ → ℕ → Option ℕ) (xs : List EvalItem) : ℕ :=
  xs.countP (fun x => decide (r x.key x.sem = some x.gold))

/-- Strip synthetic benchmark keys to obtain key-free production queries. -/
def stripKeys (xs : List EvalItem) : List EvalItem :=
  xs.map (fun x => { x with key := none })

/-- A true semantic router ignores the synthetic key and routes from semantic code `sem / 10`
(abstaining `none` on OOD code `0`). -/
def semanticRouter : Option ℕ → ℕ → Option ℕ :=
  fun _ sem => if sem < 10 then none else some (sem / 10)

/-- A key-lookup shortcut reads the benchmark key directly and falls back to default skill `0`
when keys are absent (never abstaining on OOD). -/
def shortcutRouter : Option ℕ → ℕ → Option ℕ :=
  fun k _ => some (k.getD 0)

def keyedBench3 : List EvalItem :=
  [⟨some 1, 12, 1⟩, ⟨some 2, 24, 2⟩, ⟨some 3, 37, 3⟩]

def prodTraffic3 : List EvalItem := stripKeys keyedBench3

/-- **Obstruction — Keyed-Lookup Shortcut Blindness (`F7-B08` + `F7-B07`):**
On `keyedBench3`, BOTH `semanticRouter` and `shortcutRouter` score `3 / 3` (`100%`), making them
completely indistinguishable on keyed accuracy. On key-stripped `prodTraffic3`, `semanticRouter`
retains `3 / 3` while `shortcutRouter` collapses to `0 / 3` AND falsely accepts OOD query `(none, 5)`. -/
theorem keyed_eval_blind :
    evalCorrect semanticRouter keyedBench3 = 3 ∧
    evalCorrect shortcutRouter keyedBench3 = 3 ∧
    evalCorrect semanticRouter prodTraffic3 = 3 ∧
    evalCorrect shortcutRouter prodTraffic3 = 0 ∧
    semanticRouter none 5 = none ∧
    shortcutRouter none 5 ≠ none := by
  decide

/-- **Universal Keyed-Benchmark Unidentifiability:**
On ANY keyed dataset `xs` where every item exposes its gold key (`x.key = some x.gold`),
the trivial `shortcutRouter` achieves exact `xs.length` (`100%`), dominating EVERY router `r`.
Hence keyed benchmark accuracy alone can NEVER identify genuine semantic retrieval! -/
theorem keyed_benchmark_unidentifiable (xs : List EvalItem)
    (hKeyed : ∀ x ∈ xs, x.key = some x.gold) (r : Option ℕ → ℕ → Option ℕ) :
    evalCorrect shortcutRouter xs = xs.length ∧
    evalCorrect r xs ≤ evalCorrect shortcutRouter xs := by
  have hshort : evalCorrect shortcutRouter xs = xs.length := by
    unfold evalCorrect
    rw [List.countP_eq_length]
    intro x hx
    simp [shortcutRouter, hKeyed x hx]
  exact ⟨hshort, hshort ▸ List.countP_le_length⟩

/-- **Constructive Fix #1 — Key-Stripped Audit Certifies Key-Independence & Separates Shortcuts:**
Stripping keys forces any router's score to depend solely on its `none`-key behavior; on any
nonempty dataset whose gold skills are all nonzero (`x.gold ≠ 0`), `shortcutRouter` scores `0`
on `stripKeys xs`, strictly separated from any accurate semantic router! -/
theorem key_stripped_audit_separates (xs : List EvalItem) (r : Option ℕ → ℕ → Option ℕ)
    (hNonZero : ∀ x ∈ xs, x.gold ≠ 0) :
    evalCorrect r (stripKeys xs) = evalCorrect (fun _ s => r none s) (stripKeys xs) ∧
    evalCorrect shortcutRouter (stripKeys xs) = 0 := by
  constructor
  · unfold evalCorrect stripKeys
    rw [List.countP_map, List.countP_map]
    rfl
  · unfold evalCorrect stripKeys
    rw [List.countP_map, List.countP_eq_zero]
    intro x hx
    have hne := hNonZero x hx
    simp [shortcutRouter, Ne.symm hne]

/-- Dense-Band Agreement Veto score (`V6-M21` / `compact_ood_veto_v6.py`):
returns `some (denseCos + bm25Weight * bm25Score)` iff `denseFloor ≤ denseCos`, else `none` (VETO). -/
def denseBandScore (denseFloor bm25Weight denseCos bm25Score : ℝ) : Option ℝ :=
  if denseFloor ≤ denseCos then some (denseCos + bm25Weight * bm25Score) else none

/-- **Constructive Fix #2 — Dense-Band Agreement Veto Defeats Key-Stripped Lexical Sponges:**
Once synthetic keys are stripped in production, term-stuffed sponges can achieve arbitrarily
high lexical BM25 scores (`bm25Gold < bm25Sponge`). Enforcing the hard `denseFloor` veto
unconditionally vetoes the sponge (`= none`) whenever `denseSponge < denseFloor`, while
retaining the gold semantic document (`denseFloor ≤ denseGold`)! -/
theorem dense_band_veto_blocks_sponge (denseFloor bm25Weight denseGold denseSponge bm25Gold bm25Sponge : ℝ)
    (hGold : denseFloor ≤ denseGold) (hSponge : denseSponge < denseFloor) :
    denseBandScore denseFloor bm25Weight denseSponge bm25Sponge = none ∧
    denseBandScore denseFloor bm25Weight denseGold bm25Gold =
      some (denseGold + bm25Weight * bm25Gold) := by
  unfold denseBandScore
  have hNot : ¬ denseFloor ≤ denseSponge := not_le.mpr hSponge
  simp [hGold, hNot]

/-- **Realizability Witness #1 (Key-Stripped Separation + Sponge Veto on 3 Skills):** -/
theorem witness_key_stripped_fix_1 :
    evalCorrect semanticRouter (stripKeys keyedBench3) = 3 ∧
    evalCorrect shortcutRouter (stripKeys keyedBench3) = 0 ∧
    denseBandScore (3 / 5) (3 / 20) (1 / 10) 40 = none ∧
    denseBandScore (3 / 5) (3 / 20) (9 / 10) (1 / 2) = some (39 / 40) := by
  refine ⟨by decide, by decide, ?_, ?_⟩
  · exact (dense_band_veto_blocks_sponge (3 / 5) (3 / 20) (9 / 10) (1 / 10) (1 / 2) 40
      (by norm_num) (by norm_num)).1
  · have h := (dense_band_veto_blocks_sponge (3 / 5) (3 / 20) (9 / 10) (1 / 10) (1 / 2) 40
      (by norm_num) (by norm_num)).2
    rw [show (9 / 10 : ℝ) + (3 / 20) * (1 / 2) = 39 / 40 by norm_num] at h
    exact h

def keyedBench4 : List EvalItem :=
  [⟨some 2, 21, 2⟩, ⟨some 4, 45, 4⟩, ⟨some 6, 60, 6⟩, ⟨some 8, 89, 8⟩]

/-- **Realizability Witness #2 (4-Skill Key-Stripped Separation + 100× TF Sponge Veto):** -/
theorem witness_key_stripped_fix_2 :
    evalCorrect semanticRouter (stripKeys keyedBench4) = 4 ∧
    evalCorrect shortcutRouter (stripKeys keyedBench4) = 0 ∧
    denseBandScore (11 / 20) (3 / 20) (1 / 5) 100 = none ∧
    denseBandScore (11 / 20) (3 / 20) (4 / 5) (2 / 5) = some (43 / 50) := by
  refine ⟨by decide, by decide, ?_, ?_⟩
  · exact (dense_band_veto_blocks_sponge (11 / 20) (3 / 20) (4 / 5) (1 / 5) (2 / 5) 100
      (by norm_num) (by norm_num)).1
  · have h := (dense_band_veto_blocks_sponge (11 / 20) (3 / 20) (4 / 5) (1 / 5) (2 / 5) 100
      (by norm_num) (by norm_num)).2
    simpa [show (4 / 5 : ℝ) + (3 / 20) * (2 / 5) = 43 / 50 by norm_num] using h

end ShortcutBlindness

/-! ## Part 3 — Tight Total-Variation Shift Bound & Exchangeable Conformal Gate -/

section TVShiftAndConformal

/-- Probability mass function on a finite sample space `α`. -/
def IsPMF {α : Type*} [Fintype α] (P : α → ℝ) : Prop :=
  (∀ x, 0 ≤ P x) ∧ ∑ x : α, P x = 1

/-- Total Variation distance `TV(P, Q) = (1 / 2) · ∑_x |P(x) - Q(x)|`. -/
def tvDist {α : Type*} [Fintype α] (P Q : α → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ x : α, |P x - Q x|

/-- Expected value `E_P[f] = ∑_x P(x) · f(x)`. -/
def expVal {α : Type*} [Fintype α] (P f : α → ℝ) : ℝ :=
  ∑ x : α, P x * f x

/-- Scheffé binary witness indicator: `1` on `{x | Q x ≤ P x}`, `0` otherwise. -/
def scheffeInd {α : Type*} (P Q : α → ℝ) : α → ℝ :=
  fun x => if Q x ≤ P x then 1 else 0

theorem tvDist_symm {α : Type*} [Fintype α] (P Q : α → ℝ) :
    tvDist P Q = tvDist Q P := by
  unfold tvDist
  congr 1
  refine Finset.sum_congr rfl (fun x _ => ?_)
  rw [abs_sub_comm]

theorem tvDist_nonneg {α : Type*} [Fintype α] (P Q : α → ℝ) :
    0 ≤ tvDist P Q := by
  unfold tvDist
  exact mul_nonneg (by norm_num) (Finset.sum_nonneg (fun x _ => abs_nonneg _))

/-- Fundamental positive-part identity: for any two PMFs `P, Q`,
`TV(P, Q) = ∑_x max 0 (P x - Q x)`. -/
theorem tvDist_eq_sum_pos_part {α : Type*} [Fintype α] (P Q : α → ℝ)
    (hP : IsPMF P) (hQ : IsPMF Q) :
    tvDist P Q = ∑ x : α, max 0 (P x - Q x) := by
  have hzero : ∑ x : α, (P x - Q x) = 0 := by
    rw [Finset.sum_sub_distrib, hP.2, hQ.2, sub_self]
  have hpoint : ∀ x : α, 2 * max 0 (P x - Q x) = |P x - Q x| + (P x - Q x) := by
    intro x
    rcases le_total (P x - Q x) 0 with h | h
    · rw [max_eq_left h, abs_of_nonpos h]; ring
    · rw [max_eq_right h, abs_of_nonneg h]; ring
  have hsum : 2 * ∑ x : α, max 0 (P x - Q x) = ∑ x : α, |P x - Q x| := by
    rw [Finset.mul_sum]
    calc ∑ x : α, 2 * max 0 (P x - Q x)
        = ∑ x : α, (|P x - Q x| + (P x - Q x)) := Finset.sum_congr rfl (fun x _ => hpoint x)
      _ = (∑ x : α, |P x - Q x|) + ∑ x : α, (P x - Q x) := Finset.sum_add_distrib
      _ = ∑ x : α, |P x - Q x| := by rw [hzero, add_zero]
  unfold tvDist
  linarith

/-- **Upper Half of TV Distribution-Shift Bound:**
For any two PMFs `P, Q` and any bounded metric `f : α → [0, 1]`,
`|E_P[f] - E_Q[f]| ≤ TV(P, Q)`. -/
theorem tv_shift_bound_upper {α : Type*} [Fintype α] (P Q f : α → ℝ)
    (hP : IsPMF P) (hQ : IsPMF Q) (hf : ∀ x, 0 ≤ f x ∧ f x ≤ 1) :
    |expVal P f - expVal Q f| ≤ tvDist P Q := by
  have hSide : ∀ A B : α → ℝ, IsPMF A → IsPMF B → expVal A f - expVal B f ≤ tvDist A B := by
    intro A B hA hB
    rw [tvDist_eq_sum_pos_part A B hA hB]
    unfold expVal
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_le_sum (fun x _ => ?_)
    have hfx := hf x
    have hfactor : A x * f x - B x * f x = (A x - B x) * f x := by ring
    rw [hfactor]
    rcases le_total (A x - B x) 0 with h | h
    · rw [max_eq_left h]
      exact mul_nonpos_of_nonpos_of_nonneg h hfx.1
    · rw [max_eq_right h]
      nlinarith
  rw [abs_le]
  constructor
  · have h := hSide Q P hQ hP
    rw [tvDist_symm Q P] at h
    linarith
  · exact hSide P Q hP hQ

/-- **Lower Half (Scheffé Binary Attainment):**
The binary indicator `scheffeInd P Q` takes values in `{0, 1}` and attains
`E_P[f*] - E_Q[f*] = TV(P, Q)` identically! -/
theorem tv_shift_bound_attained {α : Type*} [Fintype α] (P Q : α → ℝ)
    (hP : IsPMF P) (hQ : IsPMF Q) :
    (∀ x, scheffeInd P Q x = 0 ∨ scheffeInd P Q x = 1) ∧
    (∀ x, 0 ≤ scheffeInd P Q x ∧ scheffeInd P Q x ≤ 1) ∧
    |expVal P (scheffeInd P Q) - expVal Q (scheffeInd P Q)| = tvDist P Q := by
  have hbin : ∀ x, scheffeInd P Q x = 0 ∨ scheffeInd P Q x = 1 := by
    intro x
    unfold scheffeInd
    split_ifs
    · exact Or.inr rfl
    · exact Or.inl rfl
  have hbnd : ∀ x, 0 ≤ scheffeInd P Q x ∧ scheffeInd P Q x ≤ 1 := by
    intro x
    rcases hbin x with h | h <;> rw [h] <;> norm_num
  have hdiff : expVal P (scheffeInd P Q) - expVal Q (scheffeInd P Q) = tvDist P Q := by
    rw [tvDist_eq_sum_pos_part P Q hP hQ]
    unfold expVal scheffeInd
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun x _ => ?_)
    split_ifs with h
    · rw [max_eq_right (sub_nonneg.mpr h)]; ring
    · rw [max_eq_left (sub_nonpos.mpr (le_of_not_ge h))]; ring
  refine ⟨hbin, hbnd, ?_⟩
  rw [hdiff, abs_of_nonneg (tvDist_nonneg P Q)]

/-- **`Upper == Lower` Tight TV Distribution-Shift Bound (`tv_shift_bound_tight`):**
For ANY two PMFs `P, Q`, `TV(P, Q)` is the EXACT maximum of `|E_P[f] - E_Q[f]|` over all
`[0, 1]`-bounded metrics `f` AND even over binary `{0, 1}` accuracy indicators! -/
theorem tv_shift_bound_tight {α : Type*} [Fintype α] (P Q : α → ℝ)
    (hP : IsPMF P) (hQ : IsPMF Q) :
    IsGreatest
      { d : ℝ | ∃ f : α → ℝ, (∀ x, 0 ≤ f x ∧ f x ≤ 1) ∧ d = |expVal P f - expVal Q f| }
      (tvDist P Q) ∧
    IsGreatest
      { d : ℝ | ∃ f : α → ℝ, (∀ x, f x = 0 ∨ f x = 1) ∧ d = |expVal P f - expVal Q f| }
      (tvDist P Q) := by
  obtain ⟨hbin, hbnd, hatt⟩ := tv_shift_bound_attained P Q hP hQ
  refine ⟨⟨⟨scheffeInd P Q, hbnd, hatt.symm⟩, ?_⟩, ⟨⟨scheffeInd P Q, hbin, hatt.symm⟩, ?_⟩⟩
  · rintro d ⟨f, hf, rfl⟩
    exact tv_shift_bound_upper P Q f hP hQ hf
  · rintro d ⟨f, hf, rfl⟩
    apply tv_shift_bound_upper P Q f hP hQ
    intro x
    rcases hf x with h | h <;> rw [h] <;> norm_num

/-- **Proverbs 30 Disjoint-Support Wall:**
When eval distribution `P` and production distribution `Q` have disjoint supports
(`∀ x, P x = 0 ∨ Q x = 0`), `TV(P, Q) = 1` and there exists a binary router scoring `1` on `P`
and `0` on `Q` — zero worst-case accuracy transfers! -/
theorem tv_disjoint_support_wall {α : Type*} [Fintype α] (P Q : α → ℝ)
    (hP : IsPMF P) (hQ : IsPMF Q) (hDisj : ∀ x, P x = 0 ∨ Q x = 0) :
    tvDist P Q = 1 ∧
    expVal P (scheffeInd P Q) = 1 ∧
    expVal Q (scheffeInd P Q) = 0 := by
  have htv : tvDist P Q = 1 := by
    rw [tvDist_eq_sum_pos_part P Q hP hQ]
    calc ∑ x : α, max 0 (P x - Q x)
        = ∑ x : α, P x := by
          refine Finset.sum_congr rfl (fun x _ => ?_)
          rcases hDisj x with hp0 | hq0
          · rw [hp0, zero_sub, max_eq_left (neg_nonpos.mpr (hQ.1 x))]
          · rw [hq0, sub_zero, max_eq_right (hP.1 x)]
      _ = 1 := hP.2
  have hEP : expVal P (scheffeInd P Q) = 1 := by
    unfold expVal scheffeInd
    calc ∑ x : α, P x * (if Q x ≤ P x then 1 else 0)
        = ∑ x : α, P x := by
          refine Finset.sum_congr rfl (fun x _ => ?_)
          rcases hDisj x with hp0 | hq0
          · rw [hp0]; simp
          · rw [hq0, ite_eq_left_iff.mpr (fun hn => absurd (hP.1 x) hn), mul_one]
      _ = 1 := hP.2
  have hEQ : expVal Q (scheffeInd P Q) = 0 := by
    obtain ⟨_, _, hatt⟩ := tv_shift_bound_attained P Q hP hQ
    have hnn : 0 ≤ expVal Q (scheffeInd P Q) := by
      unfold expVal scheffeInd
      refine Finset.sum_nonneg (fun x _ => mul_nonneg (hQ.1 x) (by split_ifs <;> norm_num))
    rw [htv, hEP] at hatt
    have hle1 : expVal Q (scheffeInd P Q) ≤ 1 := by
      unfold expVal scheffeInd
      calc ∑ x : α, Q x * (if Q x ≤ P x then 1 else 0)
          ≤ ∑ x : α, Q x := Finset.sum_le_sum (fun x _ => by
            split_ifs
            · linarith
            · simp [hQ.1 x])
        _ = 1 := hQ.2
    rw [abs_of_nonneg (by linarith)] at hatt
    linarith
  exact ⟨htv, hEP, hEQ⟩

/-- Positional disagreement count between equal-length eval and prod sample lists (`F7-B08` bridge). -/
def positionalDiffs {α : Type*} [DecidableEq α] : List α → List α → ℕ
  | a :: as, b :: bs => (if a = b then 0 else 1) + positionalDiffs as bs
  | _, _ => 0

/-- Deterministic empirical positional shift bound (`F7-B08`): on paired eval/prod lists,
`evalCorrect r l1 ≤ evalCorrect r l2 + positionalDiffs l1 l2`. -/
theorem positional_shift_bound (r : Option ℕ → ℕ → Option ℕ) :
    ∀ l1 l2 : List EvalItem, l1.length = l2.length →
      evalCorrect r l1 ≤ evalCorrect r l2 + positionalDiffs l1 l2
  | [], _, _ => by simp [evalCorrect]
  | a :: as, [], hlen => by simp at hlen
  | a :: as, b :: bs, hlen => by
    have hl : as.length = bs.length := by simpa using hlen
    have ih := positional_shift_bound r as bs hl
    simp only [evalCorrect, List.countP_cons, positionalDiffs] at ih ⊢
    by_cases hab : a = b
    · subst hab
      simp only [↓reduceIte]
      omega
    · simp only [hab, ↓reduceIte]
      split <;> split <;> omega

/-- **Realizability Witness #1 (Tight TV Shift under `20%-OOD → 80%-OOD` Base-Rate Shift):**
`P = ![4/5, 1/5]` vs `Q = ![1/5, 4/5]` has exact `TV(P, Q) = 3/5`, attained by `scheffeInd P Q`. -/
theorem witness_tv_shift_1_base_rate_shift :
    let P : Fin 2 → ℝ := ![4 / 5, 1 / 5]
    let Q : Fin 2 → ℝ := ![1 / 5, 4 / 5]
    IsPMF P ∧ IsPMF Q ∧ tvDist P Q = 3 / 5 ∧
    |expVal P (scheffeInd P Q) - expVal Q (scheffeInd P Q)| = 3 / 5 := by
  intro P Q
  have hP : IsPMF P := ⟨fun i => by fin_cases i <;> norm_num [P],
    by simp [P, Fin.sum_univ_two]; norm_num⟩
  have hQ : IsPMF Q := ⟨fun i => by fin_cases i <;> norm_num [Q],
    by simp [Q, Fin.sum_univ_two]; norm_num⟩
  have htv : tvDist P Q = 3 / 5 := by
    simp [tvDist, P, Q, Fin.sum_univ_two]
    norm_num
  have hatt := (tv_shift_bound_attained P Q hP hQ).2.2
  rw [htv] at hatt
  exact ⟨hP, hQ, htv, hatt⟩

/-- **Realizability Witness #2 (Tight TV Shift on 3-Shard Clean / Noisy / OOD Mixture):**
`P = ![3/5, 1/5, 1/5]` vs `Q = ![1/10, 3/10, 3/5]` has exact `TV(P, Q) = 1/2`, attained sharply. -/
theorem witness_tv_shift_2_three_shard_shift :
    let P : Fin 3 → ℝ := ![3 / 5, 1 / 5, 1 / 5]
    let Q : Fin 3 → ℝ := ![1 / 10, 3 / 10, 3 / 5]
    IsPMF P ∧ IsPMF Q ∧ tvDist P Q = 1 / 2 ∧
    |expVal P (scheffeInd P Q) - expVal Q (scheffeInd P Q)| = 1 / 2 := by
  intro P Q
  have hP : IsPMF P := ⟨fun i => by fin_cases i <;> norm_num [P],
    by simp [P, Fin.sum_univ_three]; norm_num⟩
  have hQ : IsPMF Q := ⟨fun i => by fin_cases i <;> norm_num [Q],
    by simp [Q, Fin.sum_univ_three]; norm_num⟩
  have htv : tvDist P Q = 1 / 2 := by
    simp [tvDist, P, Q, Fin.sum_univ_three]
    norm_num
  have hatt := (tv_shift_bound_attained P Q hP hQ).2.2
  rw [htv] at hatt
  exact ⟨hP, hQ, htv, hatt⟩

/-! ### Exchangeable Conformal Gate (`conformal_tau_coverage_iff_exchangeable`) -/

/-- Number of scores in `z : Fin N → ℝ` strictly below slot `i` (`V6-M19` rank statistic). -/
def rankBelow {N : ℕ} (z : Fin N → ℝ) (i : Fin N) : ℕ :=
  (univ.filter (fun j : Fin N => z j < z i)).card

/-- Uniform exchangeable slot PMF: test point is equally likely to occupy any of the `N` slots. -/
def unifSlot (N : ℕ) : Fin N → ℝ := fun _ => (1 : ℝ) / N

/-- Exchangeability of the test-point slot conditioned on the unordered score multiset:
every rank slot carries uniform weight `1 / N`. -/
def IsExchangeableSlot {N : ℕ} (w : Fin N → ℝ) : Prop :=
  ∀ i : Fin N, w i = (1 : ℝ) / N

/-- Conformal coverage probability of the rank-`k` gate (`rankBelow z i < k`) under test-slot
distribution `w`. -/
def conformalCoverage {N : ℕ} (w : Fin N → ℝ) (z : Fin N → ℝ) (k : ℕ) : ℝ :=
  ∑ i : Fin N, if rankBelow z i < k then w i else 0

theorem unifSlot_isPMF {N : ℕ} (hN : 0 < N) : IsPMF (unifSlot N) := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  refine ⟨fun _ => by unfold unifSlot; positivity, ?_⟩
  simp [unifSlot, hNr.ne']

private theorem rankBelow_strictMono {N : ℕ} (z : Fin N → ℝ) (hz : StrictMono z) (i : Fin N) :
    rankBelow z i = i.val := by
  unfold rankBelow
  have h : univ.filter (fun j => z j < z i) = Iio i := by
    ext j
    simp [hz.lt_iff_lt]
  rw [h, Fin.card_Iio]

private theorem rankBelow_perm {N : ℕ} (z : Fin N → ℝ) (σ : Equiv.Perm (Fin N)) (i : Fin N) :
    rankBelow (z ∘ σ) i = rankBelow z (σ i) := by
  unfold rankBelow
  rw [Finset.card_filter, Finset.card_filter]
  exact Equiv.sum_comp σ (fun j => if z j < z (σ i) then 1 else 0)

/-- **`k!` Slot-Permutation Invariance of Conformal Coverage:**
Relabelling the calibration+test slots by any permutation `σ` leaves conformal coverage unchanged. -/
theorem conformalCoverage_perm {N : ℕ} (w z : Fin N → ℝ) (σ : Equiv.Perm (Fin N)) (k : ℕ) :
    conformalCoverage (w ∘ σ) (z ∘ σ) k = conformalCoverage w z k := by
  unfold conformalCoverage
  simp_rw [Function.comp_apply, rankBelow_perm z σ]
  exact Equiv.sum_comp σ (fun i => if rankBelow z i < k then w i else 0)

private theorem conformalCoverage_strictMono_succ {N : ℕ} (w z : Fin N → ℝ)
    (hz : StrictMono z) (j : Fin N) :
    conformalCoverage w z (j.val + 1) - conformalCoverage w z j.val = w j := by
  unfold conformalCoverage
  rw [← Finset.sum_sub_distrib]
  have hpoint : ∀ i : Fin N,
      (if rankBelow z i < j.val + 1 then w i else 0) -
      (if rankBelow z i < j.val then w i else 0) = if i = j then w i else 0 := by
    intro i
    rw [rankBelow_strictMono z hz i]
    by_cases hij : i = j
    · subst hij
      have h1 : i.val < i.val + 1 := Nat.lt_succ_self _
      simp [h1]
    · have hval : i.val ≠ j.val := fun h => hij (Fin.ext h)
      by_cases hlt : i.val < j.val
      · have hlt1 : i.val < j.val + 1 := Nat.lt_succ_of_lt hlt
        simp [hlt, hlt1, hij]
      · have hgt : ¬ i.val < j.val + 1 := by omega
        simp [hlt, hgt, hij]
  calc ∑ i : Fin N,
        ((if rankBelow z i < j.val + 1 then w i else 0) -
         (if rankBelow z i < j.val then w i else 0))
      = ∑ i : Fin N, if i = j then w i else 0 := Finset.sum_congr rfl (fun i _ => hpoint i)
    _ = w j := by simp

/-- **Exact Exchangeable Conformal Coverage Iff (`conformal_tau_coverage_iff_exchangeable`):**
For `N > 0`, any injective score vector `z : Fin N → ℝ` (no ties), and any test-slot weight
vector `w : Fin N → ℝ`:
exact finite-sample conformal coverage `conformalCoverage w z k = k / N` holds at every rank
threshold `k ≤ N` **if and only if** the test-slot distribution `w` is exchangeable
(`∀ i, w i = 1 / N`)! -/
theorem conformal_tau_coverage_iff_exchangeable {N : ℕ} (hN : 0 < N)
    (z w : Fin N → ℝ) (hz : Function.Injective z) :
    (∀ k : ℕ, k ≤ N → conformalCoverage w z k = (k : ℝ) / N) ↔ IsExchangeableSlot w := by
  let σ : Equiv.Perm (Fin N) := Tuple.sort z
  have hm : Monotone (z ∘ σ) := Tuple.monotone_sort z
  have hs : StrictMono (z ∘ σ) := hm.strictMono_of_injective (hz.comp σ.injective)
  constructor
  · intro hCov i
    have hstep : ∀ j : Fin N, (w ∘ σ) j = (1 : ℝ) / N := by
      intro j
      have h1 := hCov (j.val + 1) (Nat.succ_le_of_lt j.isLt)
      have h0 := hCov j.val (le_of_lt j.isLt)
      rw [← conformalCoverage_perm w z σ] at h1 h0
      have hdiff := conformalCoverage_strictMono_succ (w ∘ σ) (z ∘ σ) hs j
      rw [h1, h0] at hdiff
      have hNr : (N : ℝ) ≠ 0 := by exact_mod_cast hN.ne'
      push_cast at hdiff
      have hcalc : ((j.val : ℝ) + 1) / N - (j.val : ℝ) / N = 1 / N := by
        field_simp [hNr]
        ring
      linarith
    have hi := hstep (σ.symm i)
    simpa [Function.comp_apply] using hi
  · intro hExch k hk
    rw [← conformalCoverage_perm w z σ k]
    unfold conformalCoverage
    have hconst : ∀ j : Fin N,
        (if rankBelow (z ∘ σ) j < k then (w ∘ σ) j else 0) =
        if j.val < k then (1 : ℝ) / N else 0 := by
      intro j
      rw [rankBelow_strictMono (z ∘ σ) hs j, Function.comp_apply, hExch (σ j)]
    rw [Finset.sum_congr rfl (fun j _ => hconst j)]
    rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
    have hcard : (univ.filter (fun j : Fin N => j.val < k)).card = k := by
      rcases hk.lt_or_eq with hk' | hk'
      · have hfilt : univ.filter (fun j : Fin N => j.val < k) = Iio ⟨k, hk'⟩ := by
          ext j
          simp [Fin.lt_def]
        rw [hfilt, Fin.card_Iio]
      · subst hk'
        simp
    rw [hcard]
    ring

/-- **Exact Finite-Sample Conformal Bracket under Exchangeability:**
When `w` is exchangeable (`IsExchangeableSlot w`), setting `k = ⌈(1 - α) * N⌉₊` guarantees
`1 - α ≤ conformalCoverage w z k < 1 - α + 1 / N` on the nose. -/
theorem conformal_exchangeable_bracket {N : ℕ} (hN : 0 < N)
    (z w : Fin N → ℝ) (hz : Function.Injective z) (hExch : IsExchangeableSlot w)
    (α : ℝ) (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    ⌈(1 - α) * N⌉₊ ≤ N ∧
    1 - α ≤ conformalCoverage w z ⌈(1 - α) * N⌉₊ ∧
    conformalCoverage w z ⌈(1 - α) * N⌉₊ < 1 - α + 1 / N := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  have hpos : 0 ≤ (1 - α) * N := mul_nonneg (by linarith) hNr.le
  have hkN : ⌈(1 - α) * N⌉₊ ≤ N := Nat.ceil_le.mpr (by nlinarith [mul_nonneg hα0 hNr.le])
  have hcov := (conformal_tau_coverage_iff_exchangeable hN z w hz).mpr hExch ⌈(1 - α) * N⌉₊ hkN
  rw [hcov]
  have h1 : (1 - α) * N ≤ (⌈(1 - α) * N⌉₊ : ℝ) := Nat.le_ceil _
  have h2 : (⌈(1 - α) * N⌉₊ : ℝ) < (1 - α) * N + 1 := Nat.ceil_lt_add_one hpos
  refine ⟨hkN, ?_, ?_⟩
  · rw [le_div_iff₀ hNr]; linarith
  · rw [div_lt_iff₀ hNr, add_mul, div_mul_cancel₀ _ hNr.ne']; linarith

/-- **TV-Degraded Conformal Coverage Bound under Distribution Shift:**
When production breaks exchangeability (`w ≠ unifSlot N`), conformal coverage degrades by AT MOST
`TV(w, unifSlot N)`:
  1. `|conformalCoverage w z k - k / N| ≤ TV(w, unifSlot N)` for every `k ≤ N`, AND
  2. For `k = ⌈(1 - α) * N⌉₊`, `1 - α - TV(w, unifSlot N) ≤ conformalCoverage w z k`! -/
theorem conformal_coverage_under_tv_shift {N : ℕ} (hN : 0 < N)
    (z w : Fin N → ℝ) (hz : Function.Injective z) (hw : IsPMF w)
    (k : ℕ) (hk : k ≤ N) :
    |conformalCoverage w z k - (k : ℝ) / N| ≤ tvDist w (unifSlot N) := by
  let ind : Fin N → ℝ := fun i => if rankBelow z i < k then 1 else 0
  have hind : ∀ i, 0 ≤ ind i ∧ ind i ≤ 1 := by
    intro i; unfold ind; split_ifs <;> norm_num
  have hEw : expVal w ind = conformalCoverage w z k := by
    unfold expVal conformalCoverage ind
    refine Finset.sum_congr rfl (fun i _ => ?_)
    split_ifs <;> ring
  have hEu : expVal (unifSlot N) ind = (k : ℝ) / N := by
    have h1 : expVal (unifSlot N) ind = conformalCoverage (unifSlot N) z k := by
      unfold expVal conformalCoverage ind
      refine Finset.sum_congr rfl (fun i _ => ?_)
      split_ifs <;> ring
    rw [h1]
    exact (conformal_tau_coverage_iff_exchangeable hN z (unifSlot N) hz).mpr (fun _ => rfl) k hk
  rw [← hEw, ← hEu]
  exact tv_shift_bound_upper w (unifSlot N) ind hw (unifSlot_isPMF hN) hind

/-- Corollary: `1 - α - TV(w, unifSlot N)` lower bound for conformal rank `⌈(1 - α) * N⌉₊`. -/
theorem conformal_alpha_under_tv_shift {N : ℕ} (hN : 0 < N)
    (z w : Fin N → ℝ) (hz : Function.Injective z) (hw : IsPMF w)
    (α : ℝ) (hα0 : 0 ≤ α) :
    1 - α - tvDist w (unifSlot N) ≤ conformalCoverage w z ⌈(1 - α) * N⌉₊ := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  have hkN : ⌈(1 - α) * N⌉₊ ≤ N := Nat.ceil_le.mpr (by nlinarith [mul_nonneg hα0 hNr.le])
  have htv := conformal_coverage_under_tv_shift hN z w hz hw ⌈(1 - α) * N⌉₊ hkN
  have hlo : 1 - α ≤ (⌈(1 - α) * N⌉₊ : ℝ) / N := by
    rw [le_div_iff₀ hNr]
    exact Nat.le_ceil _
  have habs := (abs_le.mp htv).1
  linarith

private theorem strictMono_fin_cast (N : ℕ) : StrictMono (fun i : Fin N => ((i : ℕ) : ℝ)) := by
  intro a b h
  exact Nat.cast_lt.mpr (Fin.lt_def.mp h)

/-- **Obstruction Countermodel — Non-Exchangeable Clean-to-Prod Conformal Collapse:**
With `N = 11` (`n = 10` clean calibration scores + `1` drifted production query) and `α = 1/10`
(`k = 10`), if covariance drift pushes the production score strictly above all calibration scores
(test slot concentrates at top index `10`), then:
  - `w` is a valid PMF, NOT exchangeable,
  - `conformalCoverage w z 10 = 0 < 9/10` (total coverage collapse!),
  - `TV(w, unifSlot 11) = 10/11`, so the TV shift bound `10/11 - 10/11 = 0` is ATTAINED! -/
theorem obstruction_nonexchangeable_conformal_collapse :
    let z : Fin 11 → ℝ := fun i => ((i : ℕ) : ℝ)
    let w : Fin 11 → ℝ := fun i => if i = 10 then 1 else 0
    IsPMF w ∧ ¬ IsExchangeableSlot w ∧
    conformalCoverage w z 10 = 0 ∧
    tvDist w (unifSlot 11) = 10 / 11 := by
  intro z w
  have hwPMF : IsPMF w := by
    refine ⟨fun i => by unfold w; split_ifs <;> norm_num, ?_⟩
    simp [w]
  have hNotEx : ¬ IsExchangeableSlot w := by
    intro h
    have h0 := h 0
    simp [w] at h0
  have hCov0 : conformalCoverage w z 10 = 0 := by
    unfold conformalCoverage
    refine Finset.sum_eq_zero (fun i _ => ?_)
    rw [rankBelow_strictMono z (strictMono_fin_cast 11) i]
    by_cases hi : i = 10
    · subst hi; simp
    · simp [w, hi]
  have htv : tvDist w (unifSlot 11) = 10 / 11 := by
    rw [tvDist_eq_sum_pos_part w (unifSlot 11) hwPMF (unifSlot_isPMF (by omega))]
    have hpt : ∀ i : Fin 11,
        max 0 (w i - unifSlot 11 i) = if i = 10 then 10 / 11 else 0 := by
      intro i
      by_cases hi : i = 10
      · subst hi; simp [w, unifSlot]; norm_num
      · simp [w, hi, unifSlot]
    rw [Finset.sum_congr rfl (fun i _ => hpt i)]
    simp
  exact ⟨hwPMF, hNotEx, hCov0, htv⟩

/-- **Realizability Witness #1 (Exchangeable Conformal Gate, `N = 11`, `α = 1/10`):**
When calibration is exchangeable with production, `k = ⌈(9/10) * 11⌉₊ = 10` achieves exact
coverage `10/11 ∈ [9/10, 9/10 + 1/11)`. -/
theorem witness_conformal_fix_1_exchangeable :
    let z : Fin 11 → ℝ := fun i => ((i : ℕ) : ℝ)
    ⌈(1 - 1 / 10 : ℝ) * 11⌉₊ = 10 ∧
    conformalCoverage (unifSlot 11) z 10 = 10 / 11 ∧
    (9 / 10 : ℝ) ≤ conformalCoverage (unifSlot 11) z 10 ∧
    conformalCoverage (unifSlot 11) z 10 < 9 / 10 + 1 / 11 := by
  intro z
  have hceil : ⌈(1 - 1 / 10 : ℝ) * 11⌉₊ = 10 := by
    rw [Nat.ceil_eq_iff (by norm_num)]; norm_num
  have hcov : conformalCoverage (unifSlot 11) z 10 = 10 / 11 :=
    (conformal_tau_coverage_iff_exchangeable (by omega) z (unifSlot 11)
      (strictMono_fin_cast 11).injective).mpr (fun _ => rfl) 10 (by omega)
  refine ⟨hceil, hcov, ?_, ?_⟩ <;> (rw [hcov]; norm_num)

/-- **Realizability Witness #2 (Bounded-TV Non-Exchangeable Drift, `N = 5`, `α = 1/5`, `TV = 1/5`):**
Under mild drift `w = ![3/20, 3/20, 3/20, 3/20, 2/5]`, `TV(w, unifSlot 5) = 1/5`, and at `k = 4`
exact coverage is `3/5 = 4/5 - 1/5`, attaining the `conformal_coverage_under_tv_shift` lower bound! -/
theorem witness_conformal_fix_2_bounded_tv_drift :
    let z : Fin 5 → ℝ := fun i => ((i : ℕ) : ℝ)
    let w : Fin 5 → ℝ := ![3 / 20, 3 / 20, 3 / 20, 3 / 20, 2 / 5]
    IsPMF w ∧
    tvDist w (unifSlot 5) = 1 / 5 ∧
    conformalCoverage w z 4 = 3 / 5 ∧
    (1 - 1 / 5 : ℝ) - tvDist w (unifSlot 5) = conformalCoverage w z 4 := by
  intro z w
  have hw : IsPMF w := ⟨fun i => by fin_cases i <;> simp [w] <;> norm_num,
    by simp [w, Fin.sum_univ_five]; norm_num⟩
  have htv : tvDist w (unifSlot 5) = 1 / 5 := by
    simp [tvDist, w, unifSlot, Fin.sum_univ_five]
    norm_num
  have hcov : conformalCoverage w z 4 = 3 / 5 := by
    unfold conformalCoverage
    have hr : ∀ i : Fin 5, rankBelow z i = i.val := rankBelow_strictMono z (strictMono_fin_cast 5)
    simp_rw [hr]
    simp [w, Fin.sum_univ_five]
    norm_num
  refine ⟨hw, htv, hcov, ?_⟩
  rw [htv, hcov]
  norm_num

end TVShiftAndConformal

/-! ## Part 4 — Unified Audit Gate & Jubilee Invariants (`k!`, `Hot == Cold`, `SAFETY`) -/

section UnifiedAuditAndInvariants

/-- List-level conformal acceptance predicate (`V6-M19` seam): accepts score `s` iff fewer than
`k` calibration scores lie strictly below `s`. -/
def acceptCalList (cal : List ℝ) (k : ℕ) (s : ℝ) : Prop :=
  cal.countP (fun x => decide (x < s)) < k

/-- **`k!` Enrollment / Calibration Order Invariance (`auditGate_perm_invariant`):**
Both the key-stripped audit score (`evalCorrect`) and the conformal calibration gate
(`acceptCalList`) are strictly invariant under every permutation of their inputs. -/
theorem auditGate_perm_invariant {xs xs' : List EvalItem} (hx : xs.Perm xs')
    {cal cal' : List ℝ} (hc : cal.Perm cal')
    (r : Option ℕ → ℕ → Option ℕ) (k : ℕ) (s : ℝ) :
    evalCorrect r xs = evalCorrect r xs' ∧
    (acceptCalList cal k s ↔ acceptCalList cal' k s) := by
  constructor
  · exact List.Perm.countP_eq _ hx
  · unfold acceptCalList
    rw [List.Perm.countP_eq _ hc]

/-- **`Hot == Cold` (`DelSHA == 0`) Audit Excision Invariance (`auditGate_hot_eq_cold`):**
Hot-excising a benchmark item `it` or a calibration point `c` yields the exact same audit count
and conformal acceptance predicate as a cold rebuild over survivors in ANY order! -/
theorem auditGate_hot_eq_cold (xs xsCold : List EvalItem) (it : EvalItem)
    (hxs : (xs.erase it).Perm xsCold)
    (cal calCold : List ℝ) (c : ℝ)
    (hcal : (cal.erase c).Perm calCold)
    (r : Option ℕ → ℕ → Option ℕ) (k : ℕ) (s : ℝ) :
    evalCorrect r (xs.erase it) = evalCorrect r xsCold ∧
    (acceptCalList (cal.erase c) k s ↔ acceptCalList calCold k s) :=
  auditGate_perm_invariant hxs hcal r k s

/-- Production router wrapped with the `SAFETY` dominance prefix gate and `EvalToProdAuditGate`:
if `safetyVeto = true`, the router unconditionally returns `none` (ABSTAIN/VETO), regardless of
whether the audit gate passed or which skill the router selected. -/
def gatedProdRoute (safetyVeto auditPassed : Bool) (candidate : Option ℕ) : Option ℕ :=
  if safetyVeto then none
  else if auditPassed then candidate
  else none

/-- **Unconditional `SAFETY` Dominance & Fail-Closed Audit Gate:**
1. `safetyVeto = true` ALWAYS forces `none` regardless of `auditPassed` or `candidate`.
2. Failing the Eval-to-Prod audit (`auditPassed = false`) ALWAYS fails closed (`none`). -/
theorem safety_dominates_audit_gate (auditPassed : Bool) (candidate : Option ℕ) :
    gatedProdRoute true auditPassed candidate = none ∧
    gatedProdRoute false false candidate = none ∧
    gatedProdRoute false true candidate = candidate := by
  simp [gatedProdRoute]

/-- **Realizability Witness #1 (Audit Gate `k!` Permutation + `Hot == Cold` Excision):**
Permuting `prodTraffic3` or hot-excising item `(none, 24, 2)` yields the exact same audit count
as a cold rebuild of survivors in reversed order. -/
theorem witness_audit_gate_1_perm_and_excision :
    evalCorrect semanticRouter [⟨none, 37, 3⟩, ⟨none, 12, 1⟩, ⟨none, 24, 2⟩] =
      evalCorrect semanticRouter prodTraffic3 ∧
    evalCorrect semanticRouter (prodTraffic3.erase ⟨none, 24, 2⟩) =
      evalCorrect semanticRouter [⟨none, 37, 3⟩, ⟨none, 12, 1⟩] := by
  decide

/-- **Realizability Witness #2 (Unconditional `SAFETY` Dominance & Fail-Closed Promotion):**
Even when `semanticRouter` selects `some 2` and `auditPassed = true`, `safetyVeto = true` forces
`none`; and when `auditPassed = false`, `gatedProdRoute` fails closed to `none`. -/
theorem witness_audit_gate_2_safety_dominance :
    gatedProdRoute true true (semanticRouter none 24) = none ∧
    gatedProdRoute false false (semanticRouter none 24) = none ∧
    gatedProdRoute false true (semanticRouter none 24) = some 2 := by
  decide

end UnifiedAuditAndInvariants

end V9M42

end

/-! ## Kernel Axiom Verification Block -/

#print axioms V9M42.bayesPrecision_denom_pos
#print axioms V9M42.bayes_ood_precision_inversion
#print axioms V9M42.bayes_precision_exact_boundary
#print axioms V9M42.bayes_false_accept_odds_ratio
#print axioms V9M42.bayes_ood_precision_inversion_nat
#print axioms V9M42.bayes_nat_iff_real
#print axioms V9M42.obstruction_5050_to_low_base_rate_16x_cliff
#print axioms V9M42.witness_bayes_fix_1_low_base_rate_16x
#print axioms V9M42.witness_bayes_fix_2_80ood_and_95ood
#print axioms V9M42.nsq_smul
#print axioms V9M42.dcF_paraphrase_absorbs_tangent
#print axioms V9M42.nsq_le_dcF
#print axioms V9M42.covariance_scissors_tradeoff
#print axioms V9M42.covariance_scissors_empirical_sum
#print axioms V9M42.subspace_ellipsoid_breaks_scissors
#print axioms V9M42.witness_scissors_fix_1_isotropic_vs_ellipsoid
#print axioms V9M42.witness_scissors_fix_2_rotated_anisotropic
#print axioms V9M42.keyed_eval_blind
#print axioms V9M42.keyed_benchmark_unidentifiable
#print axioms V9M42.key_stripped_audit_separates
#print axioms V9M42.dense_band_veto_blocks_sponge
#print axioms V9M42.witness_key_stripped_fix_1
#print axioms V9M42.witness_key_stripped_fix_2
#print axioms V9M42.tvDist_symm
#print axioms V9M42.tvDist_nonneg
#print axioms V9M42.tvDist_eq_sum_pos_part
#print axioms V9M42.tv_shift_bound_upper
#print axioms V9M42.tv_shift_bound_attained
#print axioms V9M42.tv_shift_bound_tight
#print axioms V9M42.tv_disjoint_support_wall
#print axioms V9M42.positional_shift_bound
#print axioms V9M42.witness_tv_shift_1_base_rate_shift
#print axioms V9M42.witness_tv_shift_2_three_shard_shift
#print axioms V9M42.unifSlot_isPMF
#print axioms V9M42.conformalCoverage_perm
#print axioms V9M42.conformal_tau_coverage_iff_exchangeable
#print axioms V9M42.conformal_exchangeable_bracket
#print axioms V9M42.conformal_coverage_under_tv_shift
#print axioms V9M42.conformal_alpha_under_tv_shift
#print axioms V9M42.obstruction_nonexchangeable_conformal_collapse
#print axioms V9M42.witness_conformal_fix_1_exchangeable
#print axioms V9M42.witness_conformal_fix_2_bounded_tv_drift
#print axioms V9M42.auditGate_perm_invariant
#print axioms V9M42.auditGate_hot_eq_cold
#print axioms V9M42.safety_dominates_audit_gate
#print axioms V9M42.witness_audit_gate_1_perm_and_excision
#print axioms V9M42.witness_audit_gate_2_safety_dominance
