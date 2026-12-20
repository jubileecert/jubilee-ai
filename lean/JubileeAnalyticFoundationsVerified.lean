import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# JubileeAnalyticFoundationsVerified.lean — 19th Canonical Lean 4.36.0 Module

Kernel-checked Mathlib formalization of the real-analytic, combinatorial, convex,
information-theoretic, and statistical foundations previously separated as
`[DERIVED-ANALYTIC]` in Jubilee AI v2.0 (`WHITEPAPER.md` & Sprint-7 Cross-Proof Synthesis):

1. **Dual Support Formula & 1-D Envelope:** Exact positive-part subset maximization,
   `max(P, N) = (∑ |ℓ_i| + |∑ ℓ_i|) / 2`, and `split ≤ L1 ≤ 2 · split`.
2. **Multidimensional Box Budget & Hadamard √d Sharpness:** Exact `boxNormSq ≤ d · R^2`
   and concrete `4 × 4` Hadamard bank witness attaining `U_box^2 = 4 · R^2`.
3. **Simple Max-Cut Karp Reduction Identity (`Wall F8`):** For any finite graph `E`
   and vertex subset `S`, `‖D_E 1_S‖_2^2 = cutEdgeCount(E, S)` identically.
4. **Symmetric PSD Split, Star-Graph Gap & Hereditary Cauchy–Schwarz `U_2`:**
   Exact PSD quadratic envelope, `k`-edge star gap (`√k` vs `(k + 1) / 2`),
   subset norm bound `2‖Z_S‖ ≤ ‖Z‖ + √(kE)`, and single-deletion hereditariness
   `√((k - 1)(E - t^2)) + t ≤ √(kE)`.
5. **SDP Relaxation, Dual Certificate & Hereditariness (`Wall F8`):** Exact anchored
   sign-Gram identity `s^T G s = ‖v_S‖^2`, dual feasibility upper bound `⟨G, X⟩ ≤ ∑ y_i`,
   and exact deletion hereditariness by reflecting the deleted row opposite the anchor.
6. **Positional Exactness Information Floor (`Wall F7`):** Arbitrary two-span isolation
   forces injective state encoding, yielding `m^T ≤ B` and `T log m ≤ b log 2`.
7. **Finite-Testing Non-Refinement & Clopper–Pearson Rule-of-Three (`Wall F12`):**
   Constructive unseen-input disagreement, `(1 - p)^N ≤ exp(-p N)`, exact `95%` rule-of-three
   `p ≥ 3 / N → (1 - p)^N < 1 / 20`, and exact Clopper–Pearson inversion `(1 - (1 - α^(1/N)))^N = α`.
8. **Analytic Cost, Compression, Autoregressive KL & ROC-AUC → TV Lower Bound:**
   - Prefix-cached RAG decode cost ratio (`(C_dense + m C_attn)/C_dense = 1 + m/(C_dense/C_attn)`)
   - `MW-E5` adaptive bandwidth formula & wire crossover against `MW-E4` (`40 B/el`)
   - Quadratic prefill break-even root `m_*`
   - Closed-form C-S1 rate-distortion unique global minimum via `exp` convexity
   - Sharp autoregressive log-partition KL range bound `log(E_r e^δ) - E_r δ ≤ log((e^w - 1)/w) - 1 + w/(e^w - 1)`
   - Exact finite-distribution **Classifier AUC → TV Lower Bound** (`AUC ≤ 1/2 + TV - TV^2 / 2`,
     `TV ≥ AUC - 1/2`, `(1 - TV)^2 ≤ 2(1 - AUC)`) plus the disjoint-mass counterexample
     disproving any AUC-to-TV upper bound.

**Scope Note:** Like all modules in Jubilee's Lean 4.36.0 corpus, this module certifies
abstract mathematical contracts over `ℝ`/`ℕ`/`Fin`. External published complexity theorems
(Garey–Johnson–Stockmeyer 1976 Turing-machine NP-completeness of Simple Max-Cut; Nesterov
1998 / Briët–de Oliveira Filho–Vallentin spherical `(2/π) arcsin` Grothendieck constant)
remain explicitly cited as external literature rather than re-proved here.
-/

set_option autoImplicit false
noncomputable section

namespace JubileeAnalytic

open Finset Real

/-! =========================================================================
    SECTION 1: Dual Support Formula & Real 1-D Split-Budget Envelope
    ========================================================================= -/

/-- Positive part `[x]_+ = max(x, 0)`. -/
def posPart (x : ℝ) : ℝ := max x 0

/-- Negative part `[-x]_+ = max(-x, 0)`. -/
def negPart (x : ℝ) : ℝ := max (-x) 0

theorem posPart_nonneg (x : ℝ) : 0 ≤ posPart x := le_max_right x 0

theorem negPart_nonneg (x : ℝ) : 0 ≤ negPart x := le_max_right (-x) 0

theorem posPart_sub_negPart (x : ℝ) : posPart x - negPart x = x := by
  unfold posPart negPart
  rcases le_total 0 x with h | h
  · rw [max_eq_left h, max_eq_right (by linarith)]
    ring
  · rw [max_eq_right h, max_eq_left (by linarith)]
    ring

theorem posPart_add_negPart (x : ℝ) : posPart x + negPart x = |x| := by
  unfold posPart negPart
  rcases le_total 0 x with h | h
  · rw [max_eq_left h, max_eq_right (by linarith), abs_of_nonneg h]
    ring
  · rw [max_eq_right h, max_eq_left (by linarith), abs_of_nonpos h]
    ring

/-- Every subset sum of real evaluations is bounded above by the sum of positive parts. -/
theorem dual_pos_part_subset_le {I : Type*} (s S : Finset I) (hS : S ⊆ s) (ℓ : I → ℝ) :
    ∑ i ∈ S, ℓ i ≤ ∑ i ∈ s, posPart (ℓ i) := by
  have h1 : ∑ i ∈ S, ℓ i ≤ ∑ i ∈ S, posPart (ℓ i) :=
    Finset.sum_le_sum (fun i _ => le_max_left (ℓ i) 0)
  have h2 : ∑ i ∈ S, posPart (ℓ i) ≤ ∑ i ∈ s, posPart (ℓ i) :=
    Finset.sum_le_sum_of_subset_of_nonneg hS (fun i _ _ => posPart_nonneg (ℓ i))
  exact h1.trans h2

/-- Choosing the nonnegative-evaluation subset attains `∑ [ℓ_i]_+` exactly. -/
theorem dual_pos_part_subset_attained {I : Type*} [DecidableEq I]
    (s : Finset I) (ℓ : I → ℝ) :
    ∑ i ∈ s.filter (fun i => 0 ≤ ℓ i), ℓ i = ∑ i ∈ s, posPart (ℓ i) := by
  classical
  rw [← Finset.sum_filter_add_sum_filter_not s (fun i => 0 ≤ ℓ i) (fun i => posPart (ℓ i))]
  have hpos : ∑ i ∈ s.filter (fun i => 0 ≤ ℓ i), posPart (ℓ i) =
      ∑ i ∈ s.filter (fun i => 0 ≤ ℓ i), ℓ i := by
    refine Finset.sum_congr rfl ?_
    intro i hi
    have h0 : 0 ≤ ℓ i := (Finset.mem_filter.mp hi).2
    exact max_eq_left h0
  have hneg : ∑ i ∈ s.filter (fun i => ¬ 0 ≤ ℓ i), posPart (ℓ i) = 0 := by
    refine Finset.sum_eq_zero ?_
    intro i hi
    have hlt : ℓ i ≤ 0 := le_of_not_ge (Finset.mem_filter.mp hi).2
    exact max_eq_right hlt
  rw [hpos, hneg, add_zero]

/-- Choosing the negative-evaluation subset attains `-∑ [-ℓ_i]_+` exactly. -/
theorem dual_neg_part_subset_attained {I : Type*} [DecidableEq I]
    (s : Finset I) (ℓ : I → ℝ) :
    -(∑ i ∈ s.filter (fun i => ℓ i < 0), ℓ i) = ∑ i ∈ s, negPart (ℓ i) := by
  classical
  rw [← Finset.sum_filter_add_sum_filter_not s (fun i => ℓ i < 0) (fun i => negPart (ℓ i))]
  have hneg : ∑ i ∈ s.filter (fun i => ℓ i < 0), negPart (ℓ i) =
      ∑ i ∈ s.filter (fun i => ℓ i < 0), -ℓ i := by
    refine Finset.sum_congr rfl ?_
    intro i hi
    have hlt : ℓ i < 0 := (Finset.mem_filter.mp hi).2
    exact max_eq_left (by linarith)
  have hpos : ∑ i ∈ s.filter (fun i => ¬ ℓ i < 0), negPart (ℓ i) = 0 := by
    refine Finset.sum_eq_zero ?_
    intro i hi
    have hge : 0 ≤ ℓ i := not_lt.mp (Finset.mem_filter.mp hi).2
    exact max_eq_right (by linarith)
  rw [hneg, hpos, add_zero, Finset.sum_neg_distrib]

/-- Exact 1-D dual identity: `max(P, N) = (∑ |ℓ_i| + |∑ ℓ_i|) / 2`. -/
theorem dual_abs_subset_max_eq {I : Type*} (s : Finset I) (ℓ : I → ℝ) :
    max (∑ i ∈ s, posPart (ℓ i)) (∑ i ∈ s, negPart (ℓ i)) =
      (∑ i ∈ s, |ℓ i| + |∑ i ∈ s, ℓ i|) / 2 := by
  set P := ∑ i ∈ s, posPart (ℓ i)
  set N := ∑ i ∈ s, negPart (ℓ i)
  have hadd : P + N = ∑ i ∈ s, |ℓ i| := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun i _ => posPart_add_negPart (ℓ i))
  have hsub : P - N = ∑ i ∈ s, ℓ i := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl (fun i _ => posPart_sub_negPart (ℓ i))
  rw [← hadd, ← hsub]
  rcases le_total N P with h | h
  · rw [max_eq_left h, abs_of_nonneg (by linarith)]
    ring
  · rw [max_eq_right h, abs_of_nonpos (by linarith)]
    ring

/-- Sharp factor-2 equivalence between split budget `max(P, N)` and symmetric `L1` sum. -/
theorem real_split_le_l1_le_two_split {I : Type*} (s : Finset I) (ℓ : I → ℝ) :
    max (∑ i ∈ s, posPart (ℓ i)) (∑ i ∈ s, negPart (ℓ i)) ≤ ∑ i ∈ s, |ℓ i| ∧
    ∑ i ∈ s, |ℓ i| ≤ 2 * max (∑ i ∈ s, posPart (ℓ i)) (∑ i ∈ s, negPart (ℓ i)) := by
  set P := ∑ i ∈ s, posPart (ℓ i)
  set N := ∑ i ∈ s, negPart (ℓ i)
  have hP : 0 ≤ P := Finset.sum_nonneg (fun i _ => posPart_nonneg (ℓ i))
  have hN : 0 ≤ N := Finset.sum_nonneg (fun i _ => negPart_nonneg (ℓ i))
  have hadd : P + N = ∑ i ∈ s, |ℓ i| := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun i _ => posPart_add_negPart (ℓ i))
  rw [← hadd]
  constructor
  · exact max_le (by linarith) (by linarith)
  · have h1 : P ≤ max P N := le_max_left P N
    have h2 : N ≤ max P N := le_max_right P N
    linarith

/-! =========================================================================
    SECTION 2: Multidimensional Box Budget √d Bound & 4×4 Hadamard Tightness
    ========================================================================= -/

def coordPos {k d : ℕ} (v : Fin k → Fin d → ℝ) (j : Fin d) : ℝ :=
  ∑ i : Fin k, posPart (v i j)

def coordNeg {k d : ℕ} (v : Fin k → Fin d → ℝ) (j : Fin d) : ℝ :=
  ∑ i : Fin k, negPart (v i j)

def coordBox {k d : ℕ} (v : Fin k → Fin d → ℝ) (j : Fin d) : ℝ :=
  max (coordPos v j) (coordNeg v j)

def boxNormSq {k d : ℕ} (v : Fin k → Fin d → ℝ) : ℝ :=
  ∑ j : Fin d, (coordBox v j) ^ 2

def subsetNormSq {k d : ℕ} (v : Fin k → Fin d → ℝ) (S : Finset (Fin k)) : ℝ :=
  ∑ j : Fin d, (∑ i ∈ S, v i j) ^ 2

/-- For any finite bank in `ℝ^d`, if every subset sum has squared norm at most `R^2`,
    then `U_box^2 ≤ d · R^2` (hence `U_box ≤ √d · R`). -/
theorem box_norm_sq_le_dim_mul_max_subset {k d : ℕ} (v : Fin k → Fin d → ℝ) (Rsq : ℝ)
    (hR : ∀ S : Finset (Fin k), subsetNormSq v S ≤ Rsq) :
    boxNormSq v ≤ (d : ℝ) * Rsq := by
  classical
  have hcoord : ∀ j : Fin d, (coordBox v j) ^ 2 ≤ Rsq := by
    intro j
    rcases le_total (coordNeg v j) (coordPos v j) with h | h
    · have hcb : coordBox v j = coordPos v j := max_eq_left h
      let Sj : Finset (Fin k) := Finset.univ.filter (fun i => 0 ≤ v i j)
      have hsum : ∑ i ∈ Sj, v i j = coordPos v j :=
        dual_pos_part_subset_attained Finset.univ (fun i => v i j)
      have hle : (∑ i ∈ Sj, v i j) ^ 2 ≤ subsetNormSq v Sj :=
        Finset.single_le_sum (f := fun j' => (∑ i ∈ Sj, v i j') ^ 2)
          (fun j' _ => sq_nonneg _) (Finset.mem_univ j)
      rw [hcb, ← hsum]
      exact hle.trans (hR Sj)
    · have hcb : coordBox v j = coordNeg v j := max_eq_right h
      let Sj : Finset (Fin k) := Finset.univ.filter (fun i => v i j < 0)
      have hsum : -(∑ i ∈ Sj, v i j) = coordNeg v j :=
        dual_neg_part_subset_attained Finset.univ (fun i => v i j)
      have hle : (∑ i ∈ Sj, v i j) ^ 2 ≤ subsetNormSq v Sj :=
        Finset.single_le_sum (f := fun j' => (∑ i ∈ Sj, v i j') ^ 2)
          (fun j' _ => sq_nonneg _) (Finset.mem_univ j)
      rw [hcb, ← hsum, neg_sq]
      exact hle.trans (hR Sj)
  calc
    boxNormSq v = ∑ j : Fin d, (coordBox v j) ^ 2 := rfl
    _ ≤ ∑ _j : Fin d, Rsq := Finset.sum_le_sum (fun j _ => hcoord j)
    _ = (d : ℝ) * Rsq := by simp [Finset.sum_const, Finset.card_univ]

/-- Rows of the `4 × 4` Sylvester Hadamard matrix `H_4`. -/
def hadamard4Row : Fin 4 → Fin 4 → ℝ
  | 0, _ => 1
  | 1, 0 => 1 | 1, 1 => -1 | 1, 2 => 1  | 1, 3 => -1
  | 2, 0 => 1 | 2, 1 => 1  | 2, 2 => -1 | 2, 3 => -1
  | 3, 0 => 1 | 3, 1 => -1 | 3, 2 => -1 | 3, 3 => 1

/-- Paired 8-row bank consisting of `±H_4` rows in `ℝ^4`. -/
def hadamard4Bank : Fin 8 → Fin 4 → ℝ :=
  fun i j =>
    if h : i.val < 4 then hadamard4Row ⟨i.val, h⟩ j
    else -hadamard4Row ⟨i.val - 4, by omega⟩ j

private lemma indicator_diff_sq_le_one (p q : Prop) [Decidable p] [Decidable q] :
    (((if p then (1 : ℝ) else 0) - (if q then (1 : ℝ) else 0)) ^ 2) ≤ 1 := by
  by_cases hp : p <;> by_cases hq : q <;> simp [hp, hq]

private lemma ite_pair_mul (p q : Prop) [Decidable p] [Decidable q] (x : ℝ) :
    (if p then x else 0) + (if q then -x else 0) =
      ((if p then (1 : ℝ) else 0) - (if q then (1 : ℝ) else 0)) * x := by
  by_cases hp : p <;> by_cases hq : q <;> simp [hp, hq]

/-- Concrete `4 × 4` Hadamard sharpness witness: `U_box^2 = 64 = 4 · 16`, while every
    subset has squared norm `≤ 16` (attained at `{0, 1, 2, 3}`), proving `U_box = √d · R`
    is exactly tight. -/
theorem hadamard4_box_sharp_witness :
    boxNormSq hadamard4Bank = 64 ∧
    (∀ S : Finset (Fin 8), subsetNormSq hadamard4Bank S ≤ 16) ∧
    subsetNormSq hadamard4Bank {0, 1, 2, 3} = 16 := by
  refine ⟨?_, ?_, ?_⟩
  · -- Compute boxNormSq directly over Fin 4 and Fin 8
    simp only [boxNormSq, coordBox, coordPos, coordNeg, hadamard4Bank, hadamard4Row,
      posPart, negPart, Fin.sum_univ_four, Fin.sum_univ_eight]
    norm_num
  · -- Algebraic orthogonality of H_4 proves every subset has norm^2 <= 16
    intro S
    let c : Fin 4 → ℝ
      | 0 => (if (0 : Fin 8) ∈ S then (1 : ℝ) else 0) - (if (4 : Fin 8) ∈ S then (1 : ℝ) else 0)
      | 1 => (if (1 : Fin 8) ∈ S then (1 : ℝ) else 0) - (if (5 : Fin 8) ∈ S then (1 : ℝ) else 0)
      | 2 => (if (2 : Fin 8) ∈ S then (1 : ℝ) else 0) - (if (6 : Fin 8) ∈ S then (1 : ℝ) else 0)
      | 3 => (if (3 : Fin 8) ∈ S then (1 : ℝ) else 0) - (if (7 : Fin 8) ∈ S then (1 : ℝ) else 0)
    have hc : ∀ r : Fin 4, (c r) ^ 2 ≤ 1 := by
      intro r
      fin_cases r <;> exact indicator_diff_sq_le_one _ _
    have hsum : ∀ j : Fin 4, ∑ i ∈ S, hadamard4Bank i j =
        ∑ r : Fin 4, c r * hadamard4Row r j := by
      intro j
      have hrewrite : ∑ i ∈ S, hadamard4Bank i j =
          ∑ i : Fin 8, if i ∈ S then hadamard4Bank i j else 0 := by
        rw [Finset.sum_ite_mem, Finset.univ_inter]
      rw [hrewrite, Fin.sum_univ_eight, Fin.sum_univ_four]
      have hp0 := ite_pair_mul ((0 : Fin 8) ∈ S) ((4 : Fin 8) ∈ S) (hadamard4Row 0 j)
      have hp1 := ite_pair_mul ((1 : Fin 8) ∈ S) ((5 : Fin 8) ∈ S) (hadamard4Row 1 j)
      have hp2 := ite_pair_mul ((2 : Fin 8) ∈ S) ((6 : Fin 8) ∈ S) (hadamard4Row 2 j)
      have hp3 := ite_pair_mul ((3 : Fin 8) ∈ S) ((7 : Fin 8) ∈ S) (hadamard4Row 3 j)
      have hb0 : hadamard4Bank 0 j = hadamard4Row 0 j := rfl
      have hb1 : hadamard4Bank 1 j = hadamard4Row 1 j := rfl
      have hb2 : hadamard4Bank 2 j = hadamard4Row 2 j := rfl
      have hb3 : hadamard4Bank 3 j = hadamard4Row 3 j := rfl
      have hb4 : hadamard4Bank 4 j = -hadamard4Row 0 j := rfl
      have hb5 : hadamard4Bank 5 j = -hadamard4Row 1 j := rfl
      have hb6 : hadamard4Bank 6 j = -hadamard4Row 2 j := rfl
      have hb7 : hadamard4Bank 7 j = -hadamard4Row 3 j := rfl
      rw [hb0, hb1, hb2, hb3, hb4, hb5, hb6, hb7]
      change _ = c 0 * hadamard4Row 0 j + c 1 * hadamard4Row 1 j +
                 c 2 * hadamard4Row 2 j + c 3 * hadamard4Row 3 j
      dsimp only [c]
      linarith
    have hnorm : subsetNormSq hadamard4Bank S =
        4 * ((c 0) ^ 2 + (c 1) ^ 2 + (c 2) ^ 2 + (c 3) ^ 2) := by
      unfold subsetNormSq
      simp only [hsum, Fin.sum_univ_four, hadamard4Row]
      ring
    rw [hnorm]
    have h0 := hc 0
    have h1 := hc 1
    have h2 := hc 2
    have h3 := hc 3
    linarith
  · -- Attained at S = {0, 1, 2, 3}
    unfold subsetNormSq
    simp only [Fin.sum_univ_four, Finset.sum_insert, Finset.sum_singleton,
      Finset.mem_insert, Finset.mem_singleton, Fin.reduceEq, or_self, not_false_eq_true,
      hadamard4Bank, hadamard4Row]
    norm_num

/-! =========================================================================
    SECTION 3: Exact Simple Max-Cut Karp Reduction Identity (Wall F8)
    ========================================================================= -/

/-- Oriented edge-by-vertex incidence matrix entry for graph edges `E : Fin m → Fin n × Fin n`. -/
def incMat {n m : ℕ} (E : Fin m → Fin n × Fin n) (e : Fin m) (v : Fin n) : ℝ :=
  (if v = (E e).1 then (1 : ℝ) else 0) - (if v = (E e).2 then (1 : ℝ) else 0)

/-- Squared Euclidean norm of the sum of incidence columns over vertex subset `S`. -/
def incidenceSubsetNormSq {n m : ℕ} (E : Fin m → Fin n × Fin n) (S : Finset (Fin n)) : ℝ :=
  ∑ e : Fin m, (∑ v ∈ S, incMat E e v) ^ 2

/-- Number of edges cut by vertex partition `(S, S^c)`. -/
def cutEdgeCount {n m : ℕ} (E : Fin m → Fin n × Fin n) (S : Finset (Fin n)) : ℕ :=
  (Finset.univ.filter (fun e : Fin m =>
    ((E e).1 ∈ S ∧ (E e).2 ∉ S) ∨ ((E e).1 ∉ S ∧ (E e).2 ∈ S))).card

/-- Exact Karp reduction identity (`Wall F8`): for every finite graph `E` and every vertex
    subset `S`, `‖∑_{v ∈ S} d_v‖_2^2 = cut(E, S)`. -/
theorem maxcut_incidence_norm_sq_eq_cut_count {n m : ℕ}
    (E : Fin m → Fin n × Fin n) (S : Finset (Fin n)) :
    incidenceSubsetNormSq E S = (cutEdgeCount E S : ℝ) := by
  classical
  unfold incidenceSubsetNormSq cutEdgeCount
  rw [Finset.card_filter, Nat.cast_sum]
  refine Finset.sum_congr rfl ?_
  intro e _
  have hcol : ∑ v ∈ S, incMat E e v =
      (if (E e).1 ∈ S then (1 : ℝ) else 0) - (if (E e).2 ∈ S then (1 : ℝ) else 0) := by
    unfold incMat
    rw [Finset.sum_sub_distrib]
    simp [Finset.sum_ite_eq']
  rw [hcol]
  by_cases h1 : (E e).1 ∈ S <;> by_cases h2 : (E e).2 ∈ S <;> simp [h1, h2]

/-- Symmetric block dilation preserves Euclidean norm: for any `x, y : Fin m → ℝ` and `u : ℝ`
    with `u^2 + ∑ y_e^2 = 1`, `|2 u ⟨x, y⟩| ≤ √(∑ x_e^2)`. -/
theorem symmetric_dilation_rayleigh_le {m : ℕ} (x y : Fin m → ℝ) (u : ℝ)
    (hunit : u ^ 2 + ∑ e : Fin m, (y e) ^ 2 = 1) :
    |2 * u * ∑ e : Fin m, x e * y e| ≤ Real.sqrt (∑ e : Fin m, (x e) ^ 2) := by
  have hcs : (∑ e : Fin m, x e * y e) ^ 2 ≤
      (∑ e : Fin m, (x e) ^ 2) * (∑ e : Fin m, (y e) ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ x y
  have hX : 0 ≤ ∑ e : Fin m, (x e) ^ 2 := Finset.sum_nonneg (fun e _ => sq_nonneg _)
  have hY : 0 ≤ ∑ e : Fin m, (y e) ^ 2 := Finset.sum_nonneg (fun e _ => sq_nonneg _)
  have hamgm : 4 * u ^ 2 * (∑ e : Fin m, (y e) ^ 2) ≤ (u ^ 2 + ∑ e : Fin m, (y e) ^ 2) ^ 2 := by
    nlinarith [sq_nonneg (u ^ 2 - ∑ e : Fin m, (y e) ^ 2)]
  rw [hunit] at hamgm
  have hsq : (2 * u * ∑ e : Fin m, x e * y e) ^ 2 ≤ ∑ e : Fin m, (x e) ^ 2 := by
    calc
      (2 * u * ∑ e : Fin m, x e * y e) ^ 2
          = (4 * u ^ 2) * (∑ e : Fin m, x e * y e) ^ 2 := by ring
      _ ≤ (4 * u ^ 2) * ((∑ e : Fin m, (x e) ^ 2) * (∑ e : Fin m, (y e) ^ 2)) :=
            mul_le_mul_of_nonneg_left hcs (by positivity)
      _ = (4 * u ^ 2 * (∑ e : Fin m, (y e) ^ 2)) * (∑ e : Fin m, (x e) ^ 2) := by ring
      _ ≤ 1 ^ 2 * (∑ e : Fin m, (x e) ^ 2) :=
            mul_le_mul_of_nonneg_right hamgm hX
      _ = ∑ e : Fin m, (x e) ^ 2 := by ring
  have hrt := Real.sqrt_le_sqrt hsq
  rwa [Real.sqrt_sq_eq_abs] at hrt

/-! =========================================================================
    SECTION 4: PSD Split Envelope, Star-Graph Gap & Hereditary U_2
    ========================================================================= -/

/-- Exact PSD spectral-split quadratic envelope: if `q_i = q_i^+ - q_i^-` with
    `q_i^+, q_i^- ≥ 0`, then every subset sum lies in `[-∑ q_i^-, ∑ q_i^+]`. -/
theorem psd_split_quadratic_envelope {I : Type*} (s S : Finset I) (hS : S ⊆ s)
    (q qPos qNeg : I → ℝ)
    (hsplit : ∀ i ∈ s, q i = qPos i - qNeg i)
    (hpos : ∀ i ∈ s, 0 ≤ qPos i) (hneg : ∀ i ∈ s, 0 ≤ qNeg i) :
    -(∑ i ∈ s, qNeg i) ≤ ∑ i ∈ S, q i ∧ ∑ i ∈ S, q i ≤ ∑ i ∈ s, qPos i := by
  have hSpos : ∑ i ∈ S, qPos i ≤ ∑ i ∈ s, qPos i :=
    Finset.sum_le_sum_of_subset_of_nonneg hS (fun i hi _ => hpos i hi)
  have hSneg : ∑ i ∈ S, qNeg i ≤ ∑ i ∈ s, qNeg i :=
    Finset.sum_le_sum_of_subset_of_nonneg hS (fun i hi _ => hneg i hi)
  have hSpos0 : 0 ≤ ∑ i ∈ S, qPos i := Finset.sum_nonneg (fun i hi => hpos i (hS hi))
  have hSneg0 : 0 ≤ ∑ i ∈ S, qNeg i := Finset.sum_nonneg (fun i hi => hneg i (hS hi))
  have hEq : ∑ i ∈ S, q i = ∑ i ∈ S, qPos i - ∑ i ∈ S, qNeg i := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl (fun i hi => hsplit i (hS hi))
  rw [hEq]
  constructor <;> linarith

/-- Star-graph unbounded PSD-split gap (`k`-edge star `A_i = e_0 e_i^T + e_i e_0^T`):
    1. True subset spectral radius on every unit vector `x` is at most `√k`.
    2. Sum of positive PSD parts `P(x) = ∑ (x_0 + x_i)^2 / 2` attains `(k + 1) / 2`
       on an explicit unit vector `x^*`.
    3. For every `k ≥ 2`, `√k < (k + 1) / 2`. -/
theorem star_graph_psd_split_gap (k : ℕ) (hk : 1 ≤ k) :
    (∀ (S : Finset (Fin k)) (x0 : ℝ) (x : Fin k → ℝ),
      x0 ^ 2 + ∑ i : Fin k, (x i) ^ 2 = 1 →
      |∑ i ∈ S, 2 * x0 * x i| ≤ Real.sqrt (k : ℝ)) ∧
    (∃ (x0 : ℝ) (x : Fin k → ℝ),
      x0 ^ 2 + ∑ i : Fin k, (x i) ^ 2 = 1 ∧
      ∑ i : Fin k, (x0 + x i) ^ 2 / 2 = ((k : ℝ) + 1) / 2) ∧
    (2 ≤ k → Real.sqrt (k : ℝ) < ((k : ℝ) + 1) / 2) := by
  refine ⟨?_, ?_, ?_⟩
  · intro S x0 x hunit
    let ind : Fin k → ℝ := fun i => if i ∈ S then 1 else 0
    have hind : ∑ i : Fin k, (ind i) ^ 2 ≤ (k : ℝ) := by
      have h1 : ∑ i : Fin k, (ind i) ^ 2 ≤ ∑ _i : Fin k, (1 : ℝ) := by
        refine Finset.sum_le_sum (fun i _ => ?_)
        by_cases hi : i ∈ S <;> simp [ind, hi]
      simpa [Finset.sum_const, Finset.card_univ] using h1
    have hrew : ∑ i ∈ S, 2 * x0 * x i = 2 * x0 * ∑ i : Fin k, ind i * x i := by
      rw [Finset.mul_sum]
      have h2 : ∑ i : Fin k, 2 * x0 * (ind i * x i) =
          ∑ i : Fin k, if i ∈ S then 2 * x0 * x i else 0 := by
        refine Finset.sum_congr rfl (fun i _ => ?_)
        by_cases hi : i ∈ S <;> simp [ind, hi]
      rw [h2, Finset.sum_ite_mem, Finset.univ_inter]
    rw [hrew]
    have hdil := symmetric_dilation_rayleigh_le ind x x0 hunit
    exact hdil.trans (Real.sqrt_le_sqrt hind)
  · have hkpos : (0 : ℝ) < (k : ℝ) := by exact_mod_cast (show 0 < k by omega)
    have hk1pos : (0 : ℝ) < (k : ℝ) + 1 := by linarith
    refine ⟨Real.sqrt ((k : ℝ) / ((k : ℝ) + 1)),
            fun _ => Real.sqrt (1 / ((k : ℝ) * ((k : ℝ) + 1))), ?_, ?_⟩
    · rw [Real.sq_sqrt (by positivity)]
      have hterm : ∑ _i : Fin k, (Real.sqrt (1 / ((k : ℝ) * ((k : ℝ) + 1)))) ^ 2 =
          (k : ℝ) * (1 / ((k : ℝ) * ((k : ℝ) + 1))) := by
        rw [Real.sq_sqrt (by positivity), Finset.sum_const, Finset.card_univ]
        simp
      rw [hterm]
      field_simp
    · have hsq1 : (Real.sqrt ((k : ℝ) / ((k : ℝ) + 1))) ^ 2 = (k : ℝ) / ((k : ℝ) + 1) :=
        Real.sq_sqrt (by positivity)
      have hsq2 : (Real.sqrt (1 / ((k : ℝ) * ((k : ℝ) + 1)))) ^ 2 =
          1 / ((k : ℝ) * ((k : ℝ) + 1)) := Real.sq_sqrt (by positivity)
      have hprod : Real.sqrt ((k : ℝ) / ((k : ℝ) + 1)) *
          Real.sqrt (1 / ((k : ℝ) * ((k : ℝ) + 1))) = 1 / ((k : ℝ) + 1) := by
        rw [← Real.sqrt_mul (by positivity)]
        have hmul : (k : ℝ) / ((k : ℝ) + 1) * (1 / ((k : ℝ) * ((k : ℝ) + 1))) =
            (1 / ((k : ℝ) + 1)) ^ 2 := by
          field_simp
        rw [hmul, Real.sqrt_sq (by positivity)]
      rw [Finset.sum_const, Finset.card_univ]
      simp only [Fintype.card_fin, nsmul_eq_mul]
      have hexp : (Real.sqrt ((k : ℝ) / ((k : ℝ) + 1)) +
          Real.sqrt (1 / ((k : ℝ) * ((k : ℝ) + 1)))) ^ 2 =
          (Real.sqrt ((k : ℝ) / ((k : ℝ) + 1))) ^ 2 +
          2 * (Real.sqrt ((k : ℝ) / ((k : ℝ) + 1)) *
               Real.sqrt (1 / ((k : ℝ) * ((k : ℝ) + 1)))) +
          (Real.sqrt (1 / ((k : ℝ) * ((k : ℝ) + 1)))) ^ 2 := by ring
      rw [hexp, hsq1, hsq2, hprod]
      field_simp
      ring
  · intro hk2
    have hkr : (2 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk2
    have hlt : (k : ℝ) < (((k : ℝ) + 1) / 2) ^ 2 := by nlinarith
    have hnonneg : 0 ≤ ((k : ℝ) + 1) / 2 := by linarith
    calc
      Real.sqrt (k : ℝ) < Real.sqrt ((((k : ℝ) + 1) / 2) ^ 2) :=
        Real.sqrt_lt_sqrt (by linarith) hlt
      _ = ((k : ℝ) + 1) / 2 := Real.sqrt_sq hnonneg

private lemma euclid_triangle {d : ℕ} (a b : Fin d → ℝ) :
    Real.sqrt (∑ j : Fin d, (a j + b j) ^ 2) ≤
      Real.sqrt (∑ j : Fin d, (a j) ^ 2) + Real.sqrt (∑ j : Fin d, (b j) ^ 2) := by
  have hA : 0 ≤ ∑ j : Fin d, (a j) ^ 2 := Finset.sum_nonneg (fun j _ => sq_nonneg _)
  have hB : 0 ≤ ∑ j : Fin d, (b j) ^ 2 := Finset.sum_nonneg (fun j _ => sq_nonneg _)
  have hcs : (∑ j : Fin d, a j * b j) ^ 2 ≤
      (∑ j : Fin d, (a j) ^ 2) * (∑ j : Fin d, (b j) ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ a b
  have hdot : ∑ j : Fin d, a j * b j ≤
      Real.sqrt (∑ j : Fin d, (a j) ^ 2) * Real.sqrt (∑ j : Fin d, (b j) ^ 2) := by
    rw [← Real.sqrt_mul hA]
    exact (le_abs_self _).trans (by rw [← Real.sqrt_sq_eq_abs]; exact Real.sqrt_le_sqrt hcs)
  have hexp : ∑ j : Fin d, (a j + b j) ^ 2 =
      ∑ j : Fin d, (a j) ^ 2 + 2 * ∑ j : Fin d, a j * b j + ∑ j : Fin d, (b j) ^ 2 := by
    have h1 : ∑ j : Fin d, (a j + b j) ^ 2 =
        ∑ j : Fin d, ((a j) ^ 2 + 2 * (a j * b j) + (b j) ^ 2) :=
      Finset.sum_congr rfl (fun j _ => by ring)
    rw [h1, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hsq : ∑ j : Fin d, (a j + b j) ^ 2 ≤
      (Real.sqrt (∑ j : Fin d, (a j) ^ 2) + Real.sqrt (∑ j : Fin d, (b j) ^ 2)) ^ 2 := by
    rw [hexp, add_sq, Real.sq_sqrt hA, Real.sq_sqrt hB]
    linarith
  calc
    Real.sqrt (∑ j : Fin d, (a j + b j) ^ 2)
        ≤ Real.sqrt ((Real.sqrt (∑ j : Fin d, (a j) ^ 2) + Real.sqrt (∑ j : Fin d, (b j) ^ 2)) ^ 2) :=
          Real.sqrt_le_sqrt hsq
    _ = Real.sqrt (∑ j : Fin d, (a j) ^ 2) + Real.sqrt (∑ j : Fin d, (b j) ^ 2) :=
          Real.sqrt_sq (by positivity)

/-- Cheap extra-summary bound `U_2 = (‖Z‖ + √(kE)) / 2`: for every subset `S`,
    `2 ‖∑_{i ∈ S} v_i‖ ≤ ‖Z‖ + √(k · E)`. -/
theorem cauchy_schwarz_u2_subset_bound {k d : ℕ} (v : Fin k → Fin d → ℝ) (S : Finset (Fin k)) :
    2 * Real.sqrt (subsetNormSq v S) ≤
      Real.sqrt (∑ j : Fin d, (∑ i : Fin k, v i j) ^ 2) +
      Real.sqrt ((k : ℝ) * ∑ i : Fin k, ∑ j : Fin d, (v i j) ^ 2) := by
  let Z : Fin d → ℝ := fun j => ∑ i : Fin k, v i j
  let sgn : Fin k → ℝ := fun i => if i ∈ S then 1 else -1
  let W : Fin d → ℝ := fun j => ∑ i : Fin k, sgn i * v i j
  have htwice : ∀ j : Fin d, 2 * ∑ i ∈ S, v i j = Z j + W j := by
    intro j
    have h1 : Z j + W j = ∑ i : Fin k, (1 + sgn i) * v i j := by
      unfold Z W
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl (fun i _ => by ring)
    rw [h1]
    have h2 : ∑ i : Fin k, (1 + sgn i) * v i j =
        ∑ i : Fin k, if i ∈ S then 2 * v i j else 0 := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      by_cases hi : i ∈ S
      · simp only [sgn, hi, ite_true]; ring
      · simp only [sgn, hi, ite_false]; ring
    rw [h2, Finset.sum_ite_mem, Finset.univ_inter, Finset.mul_sum]
  have hLHS : 2 * Real.sqrt (subsetNormSq v S) = Real.sqrt (∑ j : Fin d, (Z j + W j) ^ 2) := by
    unfold subsetNormSq
    have hsq : ∑ j : Fin d, (Z j + W j) ^ 2 = 4 * ∑ j : Fin d, (∑ i ∈ S, v i j) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      rw [← htwice j]
      ring
    rw [hsq, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4)]
    have h4 : Real.sqrt 4 = 2 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    rw [h4]
  have hW : ∑ j : Fin d, (W j) ^ 2 ≤ (k : ℝ) * ∑ i : Fin k, ∑ j : Fin d, (v i j) ^ 2 := by
    have hcoord : ∀ j : Fin d, (W j) ^ 2 ≤ (k : ℝ) * ∑ i : Fin k, (v i j) ^ 2 := by
      intro j
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ sgn (fun i => v i j)
      have hsgn : ∑ i : Fin k, (sgn i) ^ 2 = (k : ℝ) := by
        have h1 : ∀ i : Fin k, (sgn i) ^ 2 = 1 := fun i => by
          by_cases hi : i ∈ S <;> simp [sgn, hi]
        simp [h1]
      rw [hsgn] at hcs
      exact hcs
    calc
      ∑ j : Fin d, (W j) ^ 2
          ≤ ∑ j : Fin d, ((k : ℝ) * ∑ i : Fin k, (v i j) ^ 2) :=
            Finset.sum_le_sum (fun j _ => hcoord j)
      _ = (k : ℝ) * ∑ j : Fin d, ∑ i : Fin k, (v i j) ^ 2 := by rw [← Finset.mul_sum]
      _ = (k : ℝ) * ∑ i : Fin k, ∑ j : Fin d, (v i j) ^ 2 := by rw [Finset.sum_comm]
  rw [hLHS]
  exact (euclid_triangle Z W).trans (add_le_add le_rfl (Real.sqrt_le_sqrt hW))

/-- Exact Cauchy–Schwarz hereditariness step for `U_2`: deleting any vector of norm `t`
    from `k` vectors of total energy `E` satisfies `√((k - 1)(E - t^2)) + t ≤ √(k E)`. -/
theorem cauchy_schwarz_u2_hereditary_delete (k : ℕ) (hk : 1 ≤ k) (E t : ℝ)
    (ht : 0 ≤ t) (htE : t ^ 2 ≤ E) :
    Real.sqrt (((k : ℝ) - 1) * (E - t ^ 2)) + t ≤ Real.sqrt ((k : ℝ) * E) := by
  have hk1 : (0 : ℝ) ≤ (k : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk
    linarith
  have hEt : 0 ≤ E - t ^ 2 := by linarith
  have hprod : 0 ≤ ((k : ℝ) - 1) * (E - t ^ 2) := mul_nonneg hk1 hEt
  have hamgm : 2 * t * Real.sqrt (((k : ℝ) - 1) * (E - t ^ 2)) ≤
      ((k : ℝ) - 1) * t ^ 2 + (E - t ^ 2) := by
    have hsq : 0 ≤ (Real.sqrt ((k : ℝ) - 1) * t - Real.sqrt (E - t ^ 2)) ^ 2 := sq_nonneg _
    have h1 : (Real.sqrt ((k : ℝ) - 1) * t - Real.sqrt (E - t ^ 2)) ^ 2 =
        (Real.sqrt ((k : ℝ) - 1)) ^ 2 * t ^ 2 + (Real.sqrt (E - t ^ 2)) ^ 2 -
        2 * t * (Real.sqrt ((k : ℝ) - 1) * Real.sqrt (E - t ^ 2)) := by ring
    rw [h1, Real.sq_sqrt hk1, Real.sq_sqrt hEt, ← Real.sqrt_mul hk1] at hsq
    linarith
  have hsqle : (Real.sqrt (((k : ℝ) - 1) * (E - t ^ 2)) + t) ^ 2 ≤ (k : ℝ) * E := by
    rw [add_sq, Real.sq_sqrt hprod]
    linarith
  calc
    Real.sqrt (((k : ℝ) - 1) * (E - t ^ 2)) + t
        = Real.sqrt ((Real.sqrt (((k : ℝ) - 1) * (E - t ^ 2)) + t) ^ 2) :=
          (Real.sqrt_sq (by positivity)).symm
    _ ≤ Real.sqrt ((k : ℝ) * E) := Real.sqrt_le_sqrt hsqle

/-! =========================================================================
    SECTION 5: SDP Relaxation, Dual Certificate & Hereditariness (Wall F8)
    ========================================================================= -/

/-- Anchored `(k + 1)`-column matrix `D = [∑ v_i, v_1, ..., v_k] / 2` for SDP subset norm. -/
def anchorCol {k d : ℕ} (v : Fin k → Fin d → ℝ) : Fin (k + 1) → Fin d → ℝ :=
  Fin.cons (fun j => (∑ i : Fin k, v i j) / 2) (fun i j => v i j / 2)

/-- Anchored Gram matrix `G_{ab} = ⟨D_a, D_b⟩`. -/
def anchorGram {k d : ℕ} (v : Fin k → Fin d → ℝ) (a b : Fin (k + 1)) : ℝ :=
  ∑ j : Fin d, anchorCol v a j * anchorCol v b j

/-- Sign vector `s ∈ {±1}^{k+1}` encoding subset `S ⊆ Fin k` with anchor `s_0 = +1`. -/
def subsetSign {k : ℕ} (S : Finset (Fin k)) : Fin (k + 1) → ℝ :=
  Fin.cons 1 (fun i => if i ∈ S then 1 else -1)

/-- Exact sign-quadratic identity: `s_S^T G s_S = ‖∑_{i ∈ S} v_i‖_2^2`. -/
theorem sdp_sign_quadratic_eq_subset_norm_sq {k d : ℕ}
    (v : Fin k → Fin d → ℝ) (S : Finset (Fin k)) :
    ∑ a : Fin (k + 1), ∑ b : Fin (k + 1),
        anchorGram v a b * (subsetSign S a * subsetSign S b) =
      subsetNormSq v S := by
  have hcol : ∀ j : Fin d, ∑ a : Fin (k + 1), subsetSign S a * anchorCol v a j =
      ∑ i ∈ S, v i j := by
    intro j
    rw [Fin.sum_univ_succ]
    simp only [subsetSign, anchorCol, Fin.cons_zero, Fin.cons_succ, one_mul]
    have hsplit : (∑ i : Fin k, v i j) / 2 +
        ∑ i : Fin k, (if i ∈ S then (1 : ℝ) else -1) * (v i j / 2) =
        ∑ i : Fin k, (1 + (if i ∈ S then (1 : ℝ) else -1)) * (v i j / 2) := by
      rw [div_eq_mul_inv, Finset.sum_mul, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl (fun i _ => by ring)
    rw [hsplit]
    have hite : ∑ i : Fin k, (1 + (if i ∈ S then (1 : ℝ) else -1)) * (v i j / 2) =
        ∑ i : Fin k, if i ∈ S then v i j else 0 := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      by_cases hi : i ∈ S
      · simp only [hi, ite_true]; ring
      · simp only [hi, ite_false]; ring
    rw [hite, Finset.sum_ite_mem, Finset.univ_inter]
  have hexpand : ∑ a : Fin (k + 1), ∑ b : Fin (k + 1),
      anchorGram v a b * (subsetSign S a * subsetSign S b) =
      ∑ j : Fin d, (∑ a : Fin (k + 1), subsetSign S a * anchorCol v a j) ^ 2 := by
    unfold anchorGram
    calc
      ∑ a : Fin (k + 1), ∑ b : Fin (k + 1),
          (∑ j : Fin d, anchorCol v a j * anchorCol v b j) * (subsetSign S a * subsetSign S b)
          = ∑ a : Fin (k + 1), ∑ b : Fin (k + 1), ∑ j : Fin d,
              (subsetSign S a * anchorCol v a j) * (subsetSign S b * anchorCol v b j) := by
                refine Finset.sum_congr rfl (fun a _ => Finset.sum_congr rfl (fun b _ => ?_))
                rw [Finset.sum_mul]
                exact Finset.sum_congr rfl (fun j _ => by ring)
      _ = ∑ a : Fin (k + 1), ∑ j : Fin d, ∑ b : Fin (k + 1),
              (subsetSign S a * anchorCol v a j) * (subsetSign S b * anchorCol v b j) := by
                refine Finset.sum_congr rfl (fun a _ => Finset.sum_comm)
      _ = ∑ j : Fin d, ∑ a : Fin (k + 1), ∑ b : Fin (k + 1),
              (subsetSign S a * anchorCol v a j) * (subsetSign S b * anchorCol v b j) :=
                Finset.sum_comm
      _ = ∑ j : Fin d, (∑ a : Fin (k + 1), subsetSign S a * anchorCol v a j) ^ 2 := by
                refine Finset.sum_congr rfl (fun j _ => ?_)
                rw [sq, Finset.sum_mul]
                exact Finset.sum_congr rfl (fun a _ => (Finset.mul_sum _ _ _).symm)
  rw [hexpand]
  unfold subsetNormSq
  exact Finset.sum_congr rfl (fun j _ => by rw [hcol j])

/-- Verified SDP dual upper bound: if `diag(y) - G ≽ 0`, then EVERY unit-vector Gram
    matrix `X = U U^T` (`‖U_a‖^2 = 1`) has `⟨G, X⟩ ≤ ∑ y_a`, and hence EVERY subset `S`
    satisfies `subsetNormSq v S ≤ ∑ y_a`. -/
theorem sdp_dual_certificate_sound {k d r : ℕ}
    (v : Fin k → Fin d → ℝ) (y : Fin (k + 1) → ℝ)
    (hdual : ∀ z : Fin (k + 1) → ℝ,
      ∑ a : Fin (k + 1), ∑ b : Fin (k + 1), anchorGram v a b * (z a * z b) ≤
        ∑ a : Fin (k + 1), y a * (z a) ^ 2) :
    (∀ U : Fin (k + 1) → Fin r → ℝ,
      (∀ a : Fin (k + 1), ∑ l : Fin r, (U a l) ^ 2 = 1) →
      ∑ a : Fin (k + 1), ∑ b : Fin (k + 1),
          anchorGram v a b * (∑ l : Fin r, U a l * U b l) ≤
        ∑ a : Fin (k + 1), y a) ∧
    (∀ S : Finset (Fin k), subsetNormSq v S ≤ ∑ a : Fin (k + 1), y a) := by
  constructor
  · intro U hU
    have hrew : ∑ a : Fin (k + 1), ∑ b : Fin (k + 1),
        anchorGram v a b * (∑ l : Fin r, U a l * U b l) =
        ∑ l : Fin r, ∑ a : Fin (k + 1), ∑ b : Fin (k + 1),
          anchorGram v a b * (U a l * U b l) := by
      calc
        ∑ a, ∑ b, anchorGram v a b * (∑ l, U a l * U b l)
            = ∑ a, ∑ b, ∑ l, anchorGram v a b * (U a l * U b l) := by
                refine Finset.sum_congr rfl (fun a _ => Finset.sum_congr rfl (fun b _ => ?_))
                rw [Finset.mul_sum]
        _ = ∑ a, ∑ l, ∑ b, anchorGram v a b * (U a l * U b l) :=
                Finset.sum_congr rfl (fun a _ => Finset.sum_comm)
        _ = ∑ l, ∑ a, ∑ b, anchorGram v a b * (U a l * U b l) := Finset.sum_comm
    rw [hrew]
    calc
      ∑ l : Fin r, ∑ a : Fin (k + 1), ∑ b : Fin (k + 1), anchorGram v a b * (U a l * U b l)
          ≤ ∑ l : Fin r, ∑ a : Fin (k + 1), y a * (U a l) ^ 2 :=
            Finset.sum_le_sum (fun l _ => hdual (fun a => U a l))
      _ = ∑ a : Fin (k + 1), ∑ l : Fin r, y a * (U a l) ^ 2 := Finset.sum_comm
      _ = ∑ a : Fin (k + 1), y a * (∑ l : Fin r, (U a l) ^ 2) :=
            Finset.sum_congr rfl (fun a _ => (Finset.mul_sum _ _ _).symm)
      _ = ∑ a : Fin (k + 1), y a := by
            refine Finset.sum_congr rfl (fun a _ => ?_)
            rw [hU a, mul_one]
  · intro S
    rw [← sdp_sign_quadratic_eq_subset_norm_sq v S]
    have h1 := hdual (subsetSign S)
    have hsq : ∀ a : Fin (k + 1), (subsetSign S a) ^ 2 = 1 := by
      intro a
      refine Fin.cases ?_ ?_ a
      · simp [subsetSign]
      · intro i
        by_cases hi : i ∈ S <;> simp [subsetSign, hi]
    calc
      ∑ a, ∑ b, anchorGram v a b * (subsetSign S a * subsetSign S b)
          ≤ ∑ a, y a * (subsetSign S a) ^ 2 := h1
      _ = ∑ a, y a := Finset.sum_congr rfl (fun a _ => by rw [hsq a, mul_one])

/-- SDP objective of a Gram vector embedding `U : Fin (k + 1) → Fin r → ℝ`. -/
def sdpObj {k d r : ℕ} (v : Fin k → Fin d → ℝ) (U : Fin (k + 1) → Fin r → ℝ) : ℝ :=
  ∑ l : Fin r, ∑ j : Fin d, (∑ a : Fin (k + 1), U a l * anchorCol v a j) ^ 2

/-- Deleting row `m` from `v` (replacing it with `0`) preserves SDP feasibility and
    achieves the EXACT same objective value on the full bank by setting `U_{m+1} = -U'_0`
    (opposite the anchor), proving the SDP relaxation is hereditary under deletion. -/
theorem sdp_hereditary_exclusion {k d r : ℕ} (v : Fin k → Fin d → ℝ) (m : Fin k)
    (U' : Fin (k + 1) → Fin r → ℝ)
    (hunit' : ∀ a : Fin (k + 1), ∑ l : Fin r, (U' a l) ^ 2 = 1) :
    let vDel : Fin k → Fin d → ℝ := fun i j => if i = m then 0 else v i j
    ∃ U : Fin (k + 1) → Fin r → ℝ,
      (∀ a : Fin (k + 1), ∑ l : Fin r, (U a l) ^ 2 = 1) ∧
      sdpObj v U = sdpObj vDel U' := by
  intro vDel
  let U : Fin (k + 1) → Fin r → ℝ :=
    Fin.cons (U' 0) (fun i l => if i = m then -U' 0 l else U' i.succ l)
  refine ⟨U, ?_, ?_⟩
  · intro a
    refine Fin.cases ?_ ?_ a
    · simpa [U] using hunit' 0
    · intro i
      by_cases hi : i = m
      · simp only [U, Fin.cons_succ, hi, ite_true, neg_sq]
        exact hunit' 0
      · simp only [U, Fin.cons_succ, hi, ite_false]
        exact hunit' i.succ
  · unfold sdpObj
    refine Finset.sum_congr rfl (fun l _ => Finset.sum_congr rfl (fun j _ => ?_))
    congr 1
    rw [Fin.sum_univ_succ, Fin.sum_univ_succ]
    simp only [U, anchorCol, Fin.cons_zero, Fin.cons_succ]
    have hanchor : (∑ i : Fin k, v i j) / 2 =
        (∑ i : Fin k, vDel i j) / 2 + v m j / 2 := by
      have hsplit : ∑ i : Fin k, v i j = v m j + ∑ i ∈ Finset.univ.erase m, v i j :=
        (Finset.add_sum_erase Finset.univ (fun i => v i j) (Finset.mem_univ m)).symm
      have hdel : ∑ i : Fin k, vDel i j = ∑ i ∈ Finset.univ.erase m, v i j := by
        rw [← Finset.add_sum_erase Finset.univ (fun i => vDel i j) (Finset.mem_univ m)]
        simp only [vDel, ite_true, zero_add]
        refine Finset.sum_congr rfl (fun i hi => ?_)
        have hne : i ≠ m := (Finset.mem_erase.mp hi).1
        simp [hne]
      rw [hsplit, hdel]
      ring
    have htail : ∑ i : Fin k, (if i = m then -U' 0 l else U' i.succ l) * (v i j / 2) =
        -(U' 0 l * (v m j / 2)) + ∑ i : Fin k, U' i.succ l * (vDel i j / 2) := by
      rw [← Finset.add_sum_erase Finset.univ
            (fun i => (if i = m then -U' 0 l else U' i.succ l) * (v i j / 2)) (Finset.mem_univ m)]
      rw [← Finset.add_sum_erase Finset.univ
            (fun i => U' i.succ l * (vDel i j / 2)) (Finset.mem_univ m)]
      simp only [vDel, ite_true, zero_div, mul_zero, zero_add]
      have hrest : ∑ i ∈ Finset.univ.erase m,
            (if i = m then -U' 0 l else U' i.succ l) * (v i j / 2) =
          ∑ i ∈ Finset.univ.erase m, U' i.succ l * ((if i = m then 0 else v i j) / 2) := by
        refine Finset.sum_congr rfl (fun i hi => ?_)
        have hne : i ≠ m := (Finset.mem_erase.mp hi).1
        simp [hne]
      rw [hrest]
      ring
    rw [hanchor, htail]
    ring

/-! =========================================================================
    SECTION 6: Wall F7 — Positional Exactness Information Floor
    ========================================================================= -/

/-- Cardinality pigeonhole floor (`Wall F7`): any injective summary of length-`T`
    sequences over an `m`-symbol alphabet into `B` states requires `m^T ≤ B`. -/
theorem wall_f7_positional_cardinality_floor (T m B : ℕ)
    (enc : (Fin T → Fin m) → Fin B) (hinj : Function.Injective enc) :
    m ^ T ≤ B := by
  have hcard := Fintype.card_le_of_injective enc hinj
  simpa [Fintype.card_fun, Fintype.card_fin] using hcard

/-- Logarithmic bit-width floor (`Wall F7`): `b ≥ T log₂ m` bits are required
    for an exact fixed-width encoding of length-`T` histories over alphabet size `m ≥ 1`. -/
theorem wall_f7_bit_width_floor (T m b : ℕ) (hm : 1 ≤ m)
    (enc : (Fin T → Fin m) → Fin (2 ^ b)) (hinj : Function.Injective enc) :
    (T : ℝ) * Real.log (m : ℝ) ≤ (b : ℝ) * Real.log 2 := by
  have hnat : m ^ T ≤ 2 ^ b := wall_f7_positional_cardinality_floor T m (2 ^ b) enc hinj
  have hreal : ((m : ℝ) ^ T) ≤ ((2 : ℝ) ^ b) := by exact_mod_cast hnat
  have hmpos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (show 0 < m by omega)
  have hlog := Real.log_le_log (pow_pos hmpos T) hreal
  simpa [Real.log_pow] using hlog

/-- Two-span isolation mechanism (`Wall F7`): if a summary `enc` supports isolating any
    single coordinate `p : Fin T` (e.g. by deleting prefix `0..p-1` and suffix `p+1..T-1`),
    then `enc` is injective and therefore requires at least `m^T` distinct states. -/
theorem wall_f7_two_span_isolation_forces_cardinality (T m B : ℕ)
    (enc : (Fin T → Fin m) → Fin B)
    (isolate : Fin B → Fin T → Fin m)
    (hiso : ∀ (w : Fin T → Fin m) (p : Fin T), isolate (enc w) p = w p) :
    m ^ T ≤ B := by
  apply wall_f7_positional_cardinality_floor T m B enc
  intro w₁ w₂ heq
  funext p
  rw [← hiso w₁ p, heq, hiso w₂ p]

/-! =========================================================================
    SECTION 7: Wall F12 — Finite-Testing Non-Refinement & Rule-of-Three
    ========================================================================= -/

/-- No finite passing test set `ts` proves universal functional equality on an infinite
    domain (`Wall F12`). -/
theorem wall_f12_finite_test_non_refinement {α β : Type*} [DecidableEq α] [DecidableEq β]
    (hinf : Set.Infinite (Set.univ : Set α)) (y0 y1 : β) (hne : y0 ≠ y1)
    (ts : Finset α) (f : α → β) :
    ∃ g : α → β, (∀ x ∈ ts, g x = f x) ∧ g ≠ f := by
  obtain ⟨x₀, -, hx₀⟩ := hinf.exists_notMem_finset ts
  let g : α → β := fun x =>
    if x = x₀ then (if f x₀ = y0 then y1 else y0) else f x
  refine ⟨g, ?_, ?_⟩
  · intro x hx
    have hne_x : x ≠ x₀ := fun h => hx₀ (h ▸ hx)
    simp [g, hne_x]
  · intro heq
    have hval := congrFun heq x₀
    by_cases hfx : f x₀ = y0
    · simp [g, hfx] at hval
      exact hne hval.symm
    · simp [g, hfx] at hval
      exact hfx hval.symm

/-- Bernoulli zero-failure exponential upper bound: `(1 - p)^N ≤ exp(-p N)` for `p ≤ 1`. -/
theorem wall_f12_bernoulli_exp_bound (p : ℝ) (N : ℕ) (hp1 : p ≤ 1) :
    (1 - p) ^ N ≤ Real.exp (-(p * (N : ℝ))) := by
  have h1 : 1 - p ≤ Real.exp (-p) := by
    have := Real.add_one_le_exp (-p)
    linarith
  have hpow : (1 - p) ^ N ≤ (Real.exp (-p)) ^ N :=
    pow_le_pow_left₀ (by linarith) h1 N
  rw [← Real.exp_nat_mul] at hpow
  have harg : (N : ℝ) * (-p) = -(p * (N : ℝ)) := by ring
  rwa [harg] at hpow

/-- Pure-real elementary proof that `exp(-3) < 1/20 = 0.05` (via Taylor truncation of `exp 1`). -/
theorem exp_neg_three_lt_one_twentieth : Real.exp (-3) < (1 : ℝ) / 20 := by
  have hsum : ∑ i ∈ Finset.range 6, (1 : ℝ) ^ i / (i.factorial : ℝ) ≤ Real.exp 1 :=
    Real.sum_le_exp_of_nonneg (by norm_num) 6
  have h1 : (163 : ℝ) / 60 ≤ Real.exp 1 := by
    have heval : ∑ i ∈ Finset.range 6, (1 : ℝ) ^ i / (i.factorial : ℝ) = (163 : ℝ) / 60 := by
      norm_num [Finset.sum_range_succ, Nat.factorial]
    linarith
  have hpow : ((163 : ℝ) / 60) ^ 3 ≤ (Real.exp 1) ^ 3 :=
    pow_le_pow_left₀ (by norm_num) h1 3
  have hexp3 : (Real.exp 1) ^ 3 = Real.exp 3 := by
    rw [← Real.exp_nat_mul]
    norm_num
  have h20 : (20 : ℝ) < Real.exp 3 := by
    rw [← hexp3]
    have hnum : (20 : ℝ) < ((163 : ℝ) / 60) ^ 3 := by norm_num
    linarith
  rw [Real.exp_neg]
  exact inv_lt_of_inv_lt₀ (by norm_num : (0 : ℝ) < 1 / 20) (by norm_num; exact h20)

/-- Exact 95% Rule-of-Three (`Wall F12`): if true discrepancy rate `p ≥ 3 / N`, then observing
    `0` failures across `N` independent checks has probability `< 0.05`. -/
theorem wall_f12_rule_of_three (p : ℝ) (N : ℕ) (hN : 0 < N)
    (hp1 : p ≤ 1) (hp3 : 3 / (N : ℝ) ≤ p) :
    (1 - p) ^ N < (1 : ℝ) / 20 := by
  have hNr : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
  have hmul : (3 : ℝ) ≤ p * (N : ℝ) := (div_le_iff₀ hNr).mp hp3
  have h1 := wall_f12_bernoulli_exp_bound p N hp1
  have h2 : Real.exp (-(p * (N : ℝ))) ≤ Real.exp (-3) := Real.exp_le_exp.mpr (by linarith)
  exact lt_of_le_of_lt (h1.trans h2) exp_neg_three_lt_one_twentieth

/-- Exact Clopper–Pearson one-sided zero-failure inversion (`Wall F12`):
    at `p = 1 - α^(1/N)`, `(1 - p)^N = α`. -/
theorem wall_f12_clopper_pearson_inversion (α : ℝ) (N : ℕ) (hN : 0 < N) (hα0 : 0 < α) :
    (1 - (1 - α ^ (1 / (N : ℝ)))) ^ N = α := by
  have hNr : (N : ℝ) ≠ 0 := by exact_mod_cast (show N ≠ 0 by omega)
  have hsub : 1 - (1 - α ^ (1 / (N : ℝ))) = α ^ (1 / (N : ℝ)) := by ring
  rw [hsub, ← Real.rpow_natCast, ← Real.rpow_mul hα0.le]
  have h1 : (1 / (N : ℝ)) * (N : ℝ) = 1 := by field_simp
  rw [h1, Real.rpow_one]

/-! =========================================================================
    SECTION 8: Cost Ratios, Rate-Distortion, Autoregressive KL & AUC → TV
    ========================================================================= -/

/-- Prefix-cached RAG decode cost ratio: `(C_dense + m C_attn) / C_dense = 1 + m / (C_dense / C_attn)`. -/
theorem prefix_cached_rag_cost_ratio (cDense cAttn m : ℝ)
    (hd : 0 < cDense) :
    (cDense + m * cAttn) / cDense = 1 + m / (cDense / cAttn) := by
  field_simp

/-- Qwen2.5-7B concrete `m = 2,000` prefix-cached RAG decode overhead lies strictly
    in `(6%, 7%)` (`+6.26%` exact). -/
theorem prefix_cached_rag_qwen7b_bounds :
    (1.06 : ℝ) < (2.3e8 + 2000 * 7.2e3) / 2.3e8 ∧
    (2.3e8 + 2000 * 7.2e3) / 2.3e8 < (1.07 : ℝ) := by
  norm_num

/-- `MW-E5` logical bandwidth (`2113/256 + ρ R` bytes/element) beats `MW-E4` (`40 B/el`)
    iff `ρ < (8127 / 256) / R`; at `R = 24` residual bytes, even `ρ = 1` stays under `40 B/el`. -/
theorem mw_e5_wire_beats_mwe4_iff (rho R : ℝ) (hR : 0 < R) :
    (2113 : ℝ) / 256 + rho * R < 40 ↔ rho < ((8127 : ℝ) / 256) / R := by
  rw [lt_div_iff₀ hR]
  constructor <;> intro h <;> linarith

/-- Quadratic prefill break-even root (`C-S5`): for `a > 0` and `v, L, D ≥ 0`,
    `m_* = (√((v + 2aL)^2 + 4aD) - (v + 2aL)) / (2a)` is nonnegative and solves
    `v m_* + a (2 L m_* + m_*^2) = D` identically. -/
theorem prefill_breakeven_root_eq (a v L D : ℝ)
    (ha : 0 < a) (hv : 0 ≤ v) (hL : 0 ≤ L) (hD : 0 ≤ D) :
    let b := v + 2 * a * L
    let mStar := (Real.sqrt (b ^ 2 + 4 * a * D) - b) / (2 * a)
    0 ≤ mStar ∧ v * mStar + a * (2 * L * mStar + mStar ^ 2) = D := by
  intro b mStar
  have hb : 0 ≤ b := by positivity
  have hdisc : 0 ≤ b ^ 2 + 4 * a * D := by positivity
  constructor
  · have harg : b ^ 2 ≤ b ^ 2 + 4 * a * D := by nlinarith
    have hle : b ≤ Real.sqrt (b ^ 2 + 4 * a * D) := calc
      b = Real.sqrt (b ^ 2) := (Real.sqrt_sq hb).symm
      _ ≤ Real.sqrt (b ^ 2 + 4 * a * D) := Real.sqrt_le_sqrt harg
    exact div_nonneg (by linarith) (by linarith)
  · have hsq : (Real.sqrt (b ^ 2 + 4 * a * D)) ^ 2 = b ^ 2 + 4 * a * D :=
      Real.sq_sqrt hdisc
    have ha0 : a ≠ 0 := ha.ne'
    dsimp only [mStar]
    have hcalc : v * ((Real.sqrt (b ^ 2 + 4 * a * D) - b) / (2 * a)) +
        a * (2 * L * ((Real.sqrt (b ^ 2 + 4 * a * D) - b) / (2 * a)) +
        ((Real.sqrt (b ^ 2 + 4 * a * D) - b) / (2 * a)) ^ 2) =
        ((Real.sqrt (b ^ 2 + 4 * a * D)) ^ 2 - b ^ 2) / (4 * a) := by
      dsimp only [b]
      field_simp
      ring
    rw [hcalc, hsq]
    field_simp
    ring

/-- Closed-form C-S1 rate-distortion global optimality: any stationary allocation `rStar`
    satisfying equal marginal loss reductions achieves the unique global minimum over all `r ∈ ℝ`. -/
theorem rate_distortion_global_min (A_R A_H n_R n_H C rStar r : ℝ)
    (hAR : 0 < A_R) (hAH : 0 < A_H)
    (hstat : (A_R / n_R) * Real.exp (-(16 * Real.log 2 / n_R) * rStar) =
             (A_H / n_H) * Real.exp (-(16 * Real.log 2 / n_H) * (C - rStar))) :
    A_R * Real.exp (-(16 * Real.log 2 / n_R) * rStar) +
      A_H * Real.exp (-(16 * Real.log 2 / n_H) * (C - rStar)) ≤
    A_R * Real.exp (-(16 * Real.log 2 / n_R) * r) +
      A_H * Real.exp (-(16 * Real.log 2 / n_H) * (C - r)) := by
  set α := 16 * Real.log 2 / n_R
  set β := 16 * Real.log 2 / n_H
  set u := A_R * Real.exp (-α * rStar)
  set v := A_H * Real.exp (-β * (C - rStar))
  set δ := r - rStar
  have hu : 0 < u := mul_pos hAR (Real.exp_pos _)
  have hv : 0 < v := mul_pos hAH (Real.exp_pos _)
  have hbal : α * u = β * v := by
    calc
      α * u = (16 * Real.log 2) * ((A_R / n_R) * Real.exp (-α * rStar)) := by
                dsimp only [α, u]; ring
      _ = (16 * Real.log 2) * ((A_H / n_H) * Real.exp (-β * (C - rStar))) := by rw [hstat]
      _ = β * v := by dsimp only [β, v]; ring
  have hR : A_R * Real.exp (-α * r) = u * Real.exp (-α * δ) := by
    dsimp only [u, δ]
    rw [mul_assoc, ← Real.exp_add]
    congr 2; ring
  have hH : A_H * Real.exp (-β * (C - r)) = v * Real.exp (β * δ) := by
    dsimp only [v, δ]
    rw [mul_assoc, ← Real.exp_add]
    congr 2; ring
  rw [hR, hH]
  have he1 : 1 + (-α * δ) ≤ Real.exp (-α * δ) := by linarith [Real.add_one_le_exp (-α * δ)]
  have he2 : 1 + (β * δ) ≤ Real.exp (β * δ) := by linarith [Real.add_one_le_exp (β * δ)]
  have hm1 : u * (1 + (-α * δ)) ≤ u * Real.exp (-α * δ) := mul_le_mul_of_nonneg_left he1 hu.le
  have hm2 : v * (1 + (β * δ)) ≤ v * Real.exp (β * δ) := mul_le_mul_of_nonneg_left he2 hv.le
  have hlin : u * (1 + (-α * δ)) + v * (1 + (β * δ)) = u + v := by
    have h0 : u * (1 + (-α * δ)) + v * (1 + (β * δ)) = u + v + (β * v - α * u) * δ := by ring
    rw [h0, hbal, sub_self, zero_mul, add_zero]
  linarith

/-- Sharp autoregressive log-partition KL range bound (Hoeffding/chord optimum):
    for any distribution `r` over edits `δ_i ∈ [a, a + w]` (`w > 0`),
    `log(∑ r_i exp δ_i) - ∑ r_i δ_i ≤ log((exp w - 1) / w) - 1 + w / (exp w - 1)`. -/
theorem autoregressive_kl_sharp_range_bound {m : ℕ} (r δ : Fin m → ℝ) (a w : ℝ)
    (hw : 0 < w) (hr0 : ∀ i, 0 ≤ r i) (hr1 : ∑ i : Fin m, r i = 1)
    (hlo : ∀ i, a ≤ δ i) (hhi : ∀ i, δ i ≤ a + w) :
    Real.log (∑ i : Fin m, r i * Real.exp (δ i)) - ∑ i : Fin m, r i * δ i ≤
      Real.log ((Real.exp w - 1) / w) - 1 + w / (Real.exp w - 1) := by
  let δ' : Fin m → ℝ := fun i => δ i - a
  have hshift_exp : ∑ i : Fin m, r i * Real.exp (δ i) =
      Real.exp a * ∑ i : Fin m, r i * Real.exp (δ' i) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    have h1 : δ i = a + δ' i := by dsimp [δ']; ring
    rw [h1, Real.exp_add]
    ring
  have hshift_mean : ∑ i : Fin m, r i * δ i = a + ∑ i : Fin m, r i * δ' i := by
    have h1 : ∑ i : Fin m, r i * δ i = ∑ i : Fin m, (r i * a + r i * δ' i) :=
      Finset.sum_congr rfl (fun i _ => by dsimp [δ']; ring)
    rw [h1, Finset.sum_add_distrib, ← Finset.sum_mul, hr1, one_mul]
  have hpos_sum : 0 < ∑ i : Fin m, r i * Real.exp (δ' i) := by
    have hge : ∑ i : Fin m, r i * 1 ≤ ∑ i : Fin m, r i * Real.exp (δ' i) := by
      refine Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left ?_ (hr0 i))
      have hd0 : 0 ≤ δ' i := by dsimp [δ']; linarith [hlo i]
      exact Real.one_le_exp hd0
    simp only [mul_one, hr1] at hge
    linarith
  have hchord : ∀ i : Fin m, Real.exp (δ' i) ≤ 1 + (δ' i / w) * (Real.exp w - 1) := by
    intro i
    have hd0 : 0 ≤ δ' i := by dsimp [δ']; linarith [hlo i]
    have hdw : δ' i ≤ w := by dsimp [δ']; linarith [hhi i]
    let lam := δ' i / w
    have hlam0 : 0 ≤ lam := div_nonneg hd0 hw.le
    have hlam1 : 0 ≤ 1 - lam := by
      have : lam ≤ 1 := (div_le_one hw).mpr hdw
      linarith
    have hcomb := convexOn_exp.2 (Set.mem_univ (0 : ℝ)) (Set.mem_univ w) hlam1 hlam0 (by ring)
    have harg : (1 - lam) • (0 : ℝ) + lam • w = δ' i := by
      simp only [smul_eq_mul, mul_zero, zero_add, lam]
      field_simp
    rw [harg] at hcomb
    simp only [smul_eq_mul, Real.exp_zero, mul_one] at hcomb
    linarith
  set t := (∑ i : Fin m, r i * δ' i) / w
  set E := Real.exp w - 1
  have hE : 0 < E := by
    have : 1 < Real.exp w := Real.one_lt_exp_iff.mpr hw
    linarith
  have hmean_ge : 0 ≤ ∑ i : Fin m, r i * δ' i :=
    Finset.sum_nonneg (fun i _ => mul_nonneg (hr0 i) (by dsimp [δ']; linarith [hlo i]))
  have ht0 : 0 ≤ t := div_nonneg hmean_ge hw.le
  have h1tE : 0 < 1 + t * E := by nlinarith
  have hsum_le : ∑ i : Fin m, r i * Real.exp (δ' i) ≤ 1 + t * E := by
    calc
      ∑ i : Fin m, r i * Real.exp (δ' i)
          ≤ ∑ i : Fin m, r i * (1 + (δ' i / w) * E) :=
            Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left (hchord i) (hr0 i))
      _ = ∑ i : Fin m, (r i + (r i * δ' i) * (E / w)) :=
            Finset.sum_congr rfl (fun i _ => by ring)
      _ = (∑ i : Fin m, r i) + (∑ i : Fin m, r i * δ' i) * (E / w) := by
            rw [Finset.sum_add_distrib, ← Finset.sum_mul]
      _ = 1 + t * E := by rw [hr1]; dsimp [t]; ring
  have hlog_lhs : Real.log (∑ i : Fin m, r i * Real.exp (δ i)) - ∑ i : Fin m, r i * δ i =
      Real.log (∑ i : Fin m, r i * Real.exp (δ' i)) - t * w := by
    rw [hshift_exp, Real.log_mul (Real.exp_pos a).ne' hpos_sum.ne', Real.log_exp, hshift_mean]
    have htw : t * w = ∑ i : Fin m, r i * δ' i := div_mul_cancel₀ _ hw.ne'
    linarith
  rw [hlog_lhs]
  have hstep1 : Real.log (∑ i : Fin m, r i * Real.exp (δ' i)) ≤ Real.log (1 + t * E) :=
    Real.log_le_log hpos_sum hsum_le
  have hratio_pos : 0 < (1 + t * E) / (E / w) := div_pos h1tE (div_pos hE hw)
  have hlog_sub : Real.log (1 + t * E) - Real.log (E / w) = Real.log ((1 + t * E) / (E / w)) :=
    (Real.log_div h1tE.ne' (div_pos hE hw).ne').symm
  have hlog_ub : Real.log ((1 + t * E) / (E / w)) ≤ (1 + t * E) / (E / w) - 1 :=
    Real.log_le_sub_one_of_pos hratio_pos
  have halg : (1 + t * E) / (E / w) - 1 = t * w - 1 + w / E := by
    field_simp
    ring
  linarith

/-- Finite discrete Total Variation distance `TV(p, q) = (1/2) ∑ |p_i - q_i|`. -/
def finiteTV {m : ℕ} (p q : Fin m → ℝ) : ℝ :=
  (∑ i : Fin m, |p i - q i|) / 2

/-- Finite discrete ROC AUC for any pairwise comparison kernel `K_{ij} ∈ [0, 1]`
    satisfying antisymmetric tie-splitting `K_{ij} + K_{ji} = 1`. -/
def finiteAUC {m : ℕ} (p q : Fin m → ℝ) (K : Fin m → Fin m → ℝ) : ℝ :=
  ∑ i : Fin m, ∑ j : Fin m, p i * q j * K i j

/-- **Classifier AUC → TV Lower Bound (Cross-Exam C-S3 Correction):**
    For ANY finite distributions `p, q` and ANY classifier kernel `K_{ij} ∈ [0, 1]`
    with `K_{ij} + K_{ji} = 1`,
    1. `AUC ≤ 1/2 + TV - TV^2 / 2` (exact area under the piecewise-linear hull `min(1, x + TV)`),
    2. `AUC - 1/2 ≤ TV` (linear lower bound), and
    3. `(1 - TV)^2 ≤ 2 * (1 - AUC)` (sharp quadratic lower bound `TV ≥ 1 - √(2(1 - AUC))`). -/
theorem auc_implies_tv_lower_bound {m : ℕ} (p q : Fin m → ℝ) (K : Fin m → Fin m → ℝ)
    (hp0 : ∀ i, 0 ≤ p i) (hq0 : ∀ i, 0 ≤ q i)
    (hp1 : ∑ i : Fin m, p i = 1) (hq1 : ∑ i : Fin m, q i = 1)
    (hK1 : ∀ i j, K i j ≤ 1)
    (hKsym : ∀ i j, K i j + K j i = 1) :
    finiteAUC p q K ≤ 1 / 2 + finiteTV p q - (finiteTV p q) ^ 2 / 2 ∧
    finiteAUC p q K - 1 / 2 ≤ finiteTV p q ∧
    (1 - finiteTV p q) ^ 2 ≤ 2 * (1 - finiteAUC p q K) := by
  let mu : Fin m → ℝ := fun i => min (p i) (q i)
  let a : Fin m → ℝ := fun i => posPart (p i - q i)
  let b : Fin m → ℝ := fun i => negPart (p i - q i)
  have hmu0 : ∀ i, 0 ≤ mu i := fun i => le_min (hp0 i) (hq0 i)
  have ha0 : ∀ i, 0 ≤ a i := fun i => posPart_nonneg _
  have hb0 : ∀ i, 0 ≤ b i := fun i => negPart_nonneg _
  have hp_dec : ∀ i, p i = mu i + a i := by
    intro i; dsimp [mu, a, posPart]
    rcases le_total (p i) (q i) with h | h
    · rw [min_eq_left h, max_eq_right (by linarith)]; ring
    · rw [min_eq_right h, max_eq_left (by linarith)]; ring
  have hq_dec : ∀ i, q i = mu i + b i := by
    intro i; dsimp [mu, b, negPart]
    rcases le_total (p i) (q i) with h | h
    · rw [min_eq_left h, max_eq_left (by linarith)]; ring
    · rw [min_eq_right h, max_eq_right (by linarith)]; ring
  have hA_eq_B : ∑ i : Fin m, a i = ∑ i : Fin m, b i := by
    have hdiff : ∑ i : Fin m, (a i - b i) = 0 := by
      have h1 : ∑ i : Fin m, (a i - b i) = ∑ i : Fin m, (p i - q i) :=
        Finset.sum_congr rfl (fun i _ => posPart_sub_negPart (p i - q i))
      rw [h1, Finset.sum_sub_distrib, hp1, hq1, sub_self]
    rw [Finset.sum_sub_distrib] at hdiff
    linarith
  have hA_tv : ∑ i : Fin m, a i = finiteTV p q := by
    have hadd : ∑ i : Fin m, (a i + b i) = ∑ i : Fin m, |p i - q i| :=
      Finset.sum_congr rfl (fun i _ => posPart_add_negPart (p i - q i))
    rw [Finset.sum_add_distrib, ← hA_eq_B] at hadd
    unfold finiteTV
    linarith
  have hB_tv : ∑ i : Fin m, b i = finiteTV p q := hA_eq_B.symm.trans hA_tv
  have hM_tv : ∑ i : Fin m, mu i = 1 - finiteTV p q := by
    have h1 : ∑ i : Fin m, p i = ∑ i : Fin m, mu i + ∑ i : Fin m, a i := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl (fun i _ => hp_dec i)
    linarith
  -- Symmetric self-term: ∑_{i,j} mu_i mu_j K_{ij} = (1/2) (∑ mu_i)^2
  have hMM : ∑ i : Fin m, ∑ j : Fin m, mu i * mu j * K i j = (1 - finiteTV p q) ^ 2 / 2 := by
    have hswap : ∑ i : Fin m, ∑ j : Fin m, mu i * mu j * K i j =
        ∑ i : Fin m, ∑ j : Fin m, mu i * mu j * K j i := by
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => by ring))
    have htwice : 2 * ∑ i : Fin m, ∑ j : Fin m, mu i * mu j * K i j =
        (∑ i : Fin m, mu i) ^ 2 := by
      calc
        2 * ∑ i, ∑ j, mu i * mu j * K i j
            = (∑ i, ∑ j, mu i * mu j * K i j) + (∑ i, ∑ j, mu i * mu j * K j i) := by
                linarith [hswap]
        _ = ∑ i, ∑ j, mu i * mu j * (K i j + K j i) := by
                rw [← Finset.sum_add_distrib]
                refine Finset.sum_congr rfl (fun i _ => ?_)
                rw [← Finset.sum_add_distrib]
                exact Finset.sum_congr rfl (fun j _ => by ring)
        _ = ∑ i, ∑ j, mu i * mu j := by
                refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
                rw [hKsym i j, mul_one]
        _ = (∑ i, mu i) ^ 2 := by
                rw [sq, Finset.sum_mul]
                exact Finset.sum_congr rfl (fun i _ => (Finset.mul_sum _ _ _).symm)
    rw [hM_tv] at htwice
    linarith
  -- Upper bound the remaining 3 nonnegative cross-terms using K_{ij} ≤ 1
  have hMB : ∑ i : Fin m, ∑ j : Fin m, mu i * b j * K i j ≤ (1 - finiteTV p q) * finiteTV p q := by
    calc
      ∑ i, ∑ j, mu i * b j * K i j
          ≤ ∑ i, ∑ j, mu i * b j :=
            Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j _ =>
              mul_le_of_le_one_right (mul_nonneg (hmu0 i) (hb0 j)) (hK1 i j)))
      _ = (∑ i, mu i) * (∑ j, b j) := by
            rw [Finset.sum_mul]
            exact Finset.sum_congr rfl (fun i _ => (Finset.mul_sum _ _ _).symm)
      _ = (1 - finiteTV p q) * finiteTV p q := by rw [hM_tv, hB_tv]
  have hAM : ∑ i : Fin m, ∑ j : Fin m, a i * mu j * K i j ≤ finiteTV p q * (1 - finiteTV p q) := by
    calc
      ∑ i, ∑ j, a i * mu j * K i j
          ≤ ∑ i, ∑ j, a i * mu j :=
            Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j _ =>
              mul_le_of_le_one_right (mul_nonneg (ha0 i) (hmu0 j)) (hK1 i j)))
      _ = (∑ i, a i) * (∑ j, mu j) := by
            rw [Finset.sum_mul]
            exact Finset.sum_congr rfl (fun i _ => (Finset.mul_sum _ _ _).symm)
      _ = finiteTV p q * (1 - finiteTV p q) := by rw [hA_tv, hM_tv]
  have hAB : ∑ i : Fin m, ∑ j : Fin m, a i * b j * K i j ≤ (finiteTV p q) ^ 2 := by
    calc
      ∑ i, ∑ j, a i * b j * K i j
          ≤ ∑ i, ∑ j, a i * b j :=
            Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j _ =>
              mul_le_of_le_one_right (mul_nonneg (ha0 i) (hb0 j)) (hK1 i j)))
      _ = (∑ i, a i) * (∑ j, b j) := by
            rw [Finset.sum_mul]
            exact Finset.sum_congr rfl (fun i _ => (Finset.mul_sum _ _ _).symm)
      _ = (finiteTV p q) ^ 2 := by rw [hA_tv, hB_tv, sq]
  have hexp_auc : finiteAUC p q K =
      (∑ i, ∑ j, mu i * mu j * K i j) +
      (∑ i, ∑ j, mu i * b j * K i j) +
      (∑ i, ∑ j, a i * mu j * K i j) +
      (∑ i, ∑ j, a i * b j * K i j) := by
    unfold finiteAUC
    simp only [hp_dec, hq_dec]
    have hsplit : ∀ i j : Fin m,
        (mu i + a i) * (mu j + b j) * K i j =
        mu i * mu j * K i j + mu i * b j * K i j + a i * mu j * K i j + a i * b j * K i j := by
      intro i j; ring
    simp only [hsplit, Finset.sum_add_distrib]
  have hmain : finiteAUC p q K ≤ 1 / 2 + finiteTV p q - (finiteTV p q) ^ 2 / 2 := by
    rw [hexp_auc]
    nlinarith [hMM, hMB, hAM, hAB]
  refine ⟨hmain, ?_, ?_⟩
  · nlinarith [sq_nonneg (finiteTV p q)]
  · linarith

/-- Counterexample refuting any AUC-to-TV upper bound: a constant classifier (`K = 1/2`)
    on disjoint point masses `p = (1, 0)`, `q = (0, 1)` has `AUC = 1/2` while `TV = 1`. -/
theorem auc_does_not_upper_bound_tv :
    let p : Fin 2 → ℝ := ![1, 0]
    let q : Fin 2 → ℝ := ![0, 1]
    let K : Fin 2 → Fin 2 → ℝ := fun _ _ => (1 : ℝ) / 2
    finiteAUC p q K = 1 / 2 ∧ finiteTV p q = 1 := by
  simp [finiteAUC, finiteTV, Fin.sum_univ_two]

end JubileeAnalytic

-- Axiom audit for every public theorem in JubileeAnalyticFoundationsVerified.lean
#print axioms JubileeAnalytic.posPart_nonneg
#print axioms JubileeAnalytic.negPart_nonneg
#print axioms JubileeAnalytic.posPart_sub_negPart
#print axioms JubileeAnalytic.posPart_add_negPart
#print axioms JubileeAnalytic.dual_pos_part_subset_le
#print axioms JubileeAnalytic.dual_pos_part_subset_attained
#print axioms JubileeAnalytic.dual_neg_part_subset_attained
#print axioms JubileeAnalytic.dual_abs_subset_max_eq
#print axioms JubileeAnalytic.real_split_le_l1_le_two_split
#print axioms JubileeAnalytic.box_norm_sq_le_dim_mul_max_subset
#print axioms JubileeAnalytic.hadamard4_box_sharp_witness
#print axioms JubileeAnalytic.maxcut_incidence_norm_sq_eq_cut_count
#print axioms JubileeAnalytic.symmetric_dilation_rayleigh_le
#print axioms JubileeAnalytic.psd_split_quadratic_envelope
#print axioms JubileeAnalytic.star_graph_psd_split_gap
#print axioms JubileeAnalytic.cauchy_schwarz_u2_subset_bound
#print axioms JubileeAnalytic.cauchy_schwarz_u2_hereditary_delete
#print axioms JubileeAnalytic.sdp_sign_quadratic_eq_subset_norm_sq
#print axioms JubileeAnalytic.sdp_dual_certificate_sound
#print axioms JubileeAnalytic.sdp_hereditary_exclusion
#print axioms JubileeAnalytic.wall_f7_positional_cardinality_floor
#print axioms JubileeAnalytic.wall_f7_bit_width_floor
#print axioms JubileeAnalytic.wall_f7_two_span_isolation_forces_cardinality
#print axioms JubileeAnalytic.wall_f12_finite_test_non_refinement
#print axioms JubileeAnalytic.wall_f12_bernoulli_exp_bound
#print axioms JubileeAnalytic.exp_neg_three_lt_one_twentieth
#print axioms JubileeAnalytic.wall_f12_rule_of_three
#print axioms JubileeAnalytic.wall_f12_clopper_pearson_inversion
#print axioms JubileeAnalytic.prefix_cached_rag_cost_ratio
#print axioms JubileeAnalytic.prefix_cached_rag_qwen7b_bounds
#print axioms JubileeAnalytic.mw_e5_wire_beats_mwe4_iff
#print axioms JubileeAnalytic.prefill_breakeven_root_eq
#print axioms JubileeAnalytic.rate_distortion_global_min
#print axioms JubileeAnalytic.autoregressive_kl_sharp_range_bound
#print axioms JubileeAnalytic.auc_implies_tv_lower_bound
#print axioms JubileeAnalytic.auc_does_not_upper_bound_tv
