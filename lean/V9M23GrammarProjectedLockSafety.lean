import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum

/-!
# V9-M23 (Domain F4) — Grammar-Projected Lemma C++ (`Lock_{S ∩ M}`), Masked-KL Bound
# and Lexicographic `SAFETY > CFG` Refusal Closure

Stage-2 miner module, Jubilee AI v9.0 (Operation Frontier Drop-In).
Fuses Claude F4-B03 / F4-B04 and Track-B F4-B06 / F4-B07.
Lean 4.36.0 + targeted Mathlib imports, `-DwarningAsError=true`, standard axioms only
(see the `#print axioms` block at the end of the file).

* Part A (F4-B06, Lemma C++ × CFG mask).
  Obstructions: `mask_after_lock_corrupts_outside` (straddling support breaks the exact
  0 outside drift on `M \ S`), `lock_after_mask_zero_over_zero` (disjoint support gives the
  Lemma C++ ratio `0 / 0`). Sharp characterisation: `naive_mask_lock_outside_exact_iff`.
  Fix: `grammar_projected_lock_exact`, `grammar_lock_mask_commute`,
  `grammar_lock_eq_lock_of_subset` (drop-in compatible), `grammar_lock_preserves_task_gap`,
  `grammar_lock_bank_perm` (`k!`). Witnesses: `witness_grammar_lock_straddling_and_disjoint`,
  `witness_grammar_lock_subset_and_gap`.
* Part B (F4-B04, mask renormalisation).
  Obstruction: `masked_kl_amplification_witness`, `masked_kl_amplification_unbounded`
  (a full-vocabulary certificate is off by a factor that grows like `1 / p(M)`).
  Fix: `masked_kl_le_osc_sq_div_eight` (restricted KL ≤ (osc_M δ)² / 8, any mask, any `p(M)`),
  `masked_kl_le_quarter_sq`, `restricted_certificate_sound`.
  Matching lower wall: `popoviciu_tight`, `two_point_kl_lower`, `hoeffding_eighth_sharp`
  (no constant below 1/8 works). Witnesses: `witness_restricted_certificate_amp`,
  `witness_two_point_sandwich`.
* Part C (F4-B03 / F4-B07, SAFETY vs CFG).
  Obstructions: `safety_cfg_disjoint_impossible` (wall), `hard_intersection_deadlock` (NaN),
  `cfg_after_safety_jailbreak` (forced JSON). Fix: `lexicographic_safety_cfg_resolution`,
  `escape_hatch_deadlock_free`, `lex_safety_dominance`, `lex_perm_invariant` (`k!`),
  `lex_excise_snapback` (Hot == Cold). Witnesses: `witness_safety_cfg_both_channels`,
  `witness_forced_json_jailbreak_and_fix`, `witness_lex_perm_and_snapback`.

Everything here is an exact statement about real-valued logits. Floating-point behaviour and
live multi-GPU serving are outside this file.
-/

set_option autoImplicit false

noncomputable section

namespace JubileeV9.M23

open Finset

/-! ## Part 0 — partition mass, grammar-masked softmax, Lemma C++ lock -/

/-- Unnormalised exponential partition mass of the logits `z` on the token set `s`. -/
def mass {V : Type*} (s : Finset V) (z : V → ℝ) : ℝ := ∑ i ∈ s, Real.exp (z i)

theorem mass_pos {V : Type*} (s : Finset V) (hs : s.Nonempty) (z : V → ℝ) : 0 < mass s z :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) hs

theorem mass_eq_of_agree {V : Type*} (s : Finset V) (z z' : V → ℝ)
    (h : ∀ i ∈ s, z' i = z i) : mass s z' = mass s z :=
  Finset.sum_congr rfl (fun i hi => by rw [h i hi])

theorem mass_split {V : Type*} [DecidableEq V] (T M : Finset V) (hT : T ⊆ M) (z : V → ℝ) :
    mass M z = mass T z + mass (M \ T) z := by
  unfold mass
  rw [← Finset.sum_sdiff hT]
  ring

/-- Grammar-masked next-token distribution: softmax renormalised on the allowed set `M`,
exactly `0` outside `M` (what xgrammar / outlines produce with a `-∞` bitmask). -/
def maskedProb {V : Type*} [DecidableEq V] (M : Finset V) (z : V → ℝ) (i : V) : ℝ :=
  if i ∈ M then Real.exp (z i) / mass M z else 0

theorem maskedProb_of_mem {V : Type*} [DecidableEq V] (M : Finset V) (z : V → ℝ) {i : V}
    (hi : i ∈ M) : maskedProb M z i = Real.exp (z i) / mass M z := ite_eq_left hi

theorem maskedProb_sum_one {V : Type*} [DecidableEq V] (M : Finset V) (hM : M.Nonempty)
    (z : V → ℝ) : ∑ i ∈ M, maskedProb M z i = 1 := by
  rw [Finset.sum_congr rfl (fun i hi => maskedProb_of_mem M z hi)]
  simp only [div_eq_mul_inv]
  rw [← Finset.sum_mul]
  exact mul_inv_cancel₀ (ne_of_gt (mass_pos M hM z))

/-- Lemma C++ partition offset `log (mass s z / mass s w)`. -/
def lockOffset {V : Type*} (s : Finset V) (z w : V → ℝ) : ℝ := Real.log (mass s z / mass s w)

/-- Lemma C++ (`V5-M12.lock`, `lemma_cpp.support_split(lock=True)`): the edited logits `w` on the
support `s`, shifted so that the partition mass of `s` is unchanged; `z` elsewhere. -/
def lock {V : Type*} [DecidableEq V] (s : Finset V) (z w : V → ℝ) (i : V) : ℝ :=
  if i ∈ s then w i + lockOffset s z w else z i

theorem lock_outside_eq {V : Type*} [DecidableEq V] (s : Finset V) (z w : V → ℝ) {i : V}
    (hi : i ∉ s) : lock s z w i = z i := ite_eq_right hi

theorem lock_mass_preserve {V : Type*} [DecidableEq V] (s : Finset V) (hs : s.Nonempty)
    (z w : V → ℝ) : mass s (lock s z w) = mass s z := by
  calc
    mass s (lock s z w) = mass s w * (mass s z / mass s w) := by
      unfold mass
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl (fun i hi => ?_)
      rw [lock, ite_eq_left hi, Real.exp_add, lockOffset,
        Real.exp_log (div_pos (mass_pos s hs z) (mass_pos s hs w))]
      rfl
    _ = mass s z := mul_div_cancel₀ _ (ne_of_gt (mass_pos s hs w))

/-! ## Part A — Lemma C++ × CFG mask (F4-B06) -/

/-- **Obstruction A1 (`Mask ∘ Lock ≠ Lock ∘ Mask`).** `V = Fin 3`, mask `M = {0, 2}`, straddling
support `S = {0, 1}`, `z = 0`, `w = (1, 0, 0)`. Locking on the full vocabulary and then masking
strictly lowers the probability of the unrelated legal token `2 ∈ M \ S`. -/
theorem mask_after_lock_corrupts_outside :
    let M : Finset (Fin 3) := {0, 2}
    let S : Finset (Fin 3) := {0, 1}
    let z : Fin 3 → ℝ := fun _ => 0
    let w : Fin 3 → ℝ := ![1, 0, 0]
    (2 : Fin 3) ∈ M ∧ (2 : Fin 3) ∉ S ∧
    maskedProb M (lock S z w) 2 < maskedProb M z 2 := by
  intro M S z w
  have h2M : (2 : Fin 3) ∈ M := by decide
  have h2S : (2 : Fin 3) ∉ S := by decide
  refine ⟨h2M, h2S, ?_⟩
  have hmz : mass M z = 2 := by simp [mass, M, z]
  have hsz : mass S z = 2 := by simp [mass, S, z]
  have hsw : mass S w = Real.exp 1 + 1 := by simp [mass, S, w]
  have he1 : 1 < Real.exp 1 := Real.one_lt_exp_iff.mpr (by norm_num)
  have hlock0 : Real.exp (lock S z w 0) = 2 * Real.exp 1 / (Real.exp 1 + 1) := by
    have h0S : (0 : Fin 3) ∈ S := by decide
    rw [lock, ite_eq_left h0S, Real.exp_add, lockOffset, hsz, hsw,
      Real.exp_log (div_pos (by norm_num) (by linarith))]
    simp [w]
    ring
  have hlock2 : Real.exp (lock S z w 2) = 1 := by
    rw [lock, ite_eq_right h2S]
    simp [z]
  have hmnew : mass M (lock S z w) = 2 * Real.exp 1 / (Real.exp 1 + 1) + 1 := by
    have h02 : (0 : Fin 3) ≠ 2 := by decide
    unfold mass
    rw [Finset.sum_pair h02, hlock0, hlock2]
  have hgt2 : (2 : ℝ) < mass M (lock S z w) := by
    rw [hmnew]
    have hfrac : (1 : ℝ) < 2 * Real.exp 1 / (Real.exp 1 + 1) := by
      rw [one_lt_div (by linarith)]
      linarith
    linarith
  rw [maskedProb_of_mem M _ h2M, maskedProb_of_mem M _ h2M, hlock2, hmz]
  simp only [z, Real.exp_zero]
  exact div_lt_div_of_pos_left (by norm_num) (by norm_num) hgt2

/-- Exponential weight after a hard `-∞` grammar mask (`0` outside `M`). -/
def maskedWeight {V : Type*} [DecidableEq V] (M : Finset V) (z : V → ℝ) (i : V) : ℝ :=
  if i ∈ M then Real.exp (z i) else 0

/-- **Obstruction A2 (`Lock ∘ Mask` on a disjoint support).** If the skill support `S` misses the
grammar-legal set `M`, both partition masses in the Lemma C++ ratio vanish after masking:
the offset is `log (0 / 0)` (NaN in IEEE arithmetic; the engine raises on non-finite input). -/
theorem lock_after_mask_zero_over_zero {V : Type*} [DecidableEq V] (S M : Finset V)
    (hdisj : Disjoint S M) (z w : V → ℝ) :
    ∑ i ∈ S, maskedWeight M z i = 0 ∧ ∑ i ∈ S, maskedWeight M w i = 0 := by
  constructor <;>
    exact Finset.sum_eq_zero (fun i hi => by
      unfold maskedWeight
      exact ite_eq_right (Finset.disjoint_left.mp hdisj hi))

/-- **Sharp characterisation (Upper == Lower).** For any legal token `o ∈ M \ S`, the naive
`Mask ∘ Lock_S` keeps its probability exact **iff** the lock happens to preserve the mass of the
grammar-legal part `S ∩ M`. This holds automatically when `S ⊆ M` or `S ∩ M = ∅` and fails
generically for straddling supports (`mask_after_lock_corrupts_outside`). -/
theorem naive_mask_lock_outside_exact_iff {V : Type*} [DecidableEq V] (S M : Finset V)
    (z w : V → ℝ) (o : V) (hoM : o ∈ M) (hoS : o ∉ S) :
    maskedProb M (lock S z w) o = maskedProb M z o ↔
      mass (S ∩ M) (lock S z w) = mass (S ∩ M) z := by
  have hMne : M.Nonempty := ⟨o, hoM⟩
  have hA := mass_pos M hMne (lock S z w)
  have hB := mass_pos M hMne z
  have hsub : S ∩ M ⊆ M := Finset.inter_subset_right
  have hout : mass (M \ (S ∩ M)) (lock S z w) = mass (M \ (S ∩ M)) z :=
    mass_eq_of_agree _ _ _ (fun i hi => lock_outside_eq _ _ _ (fun hS =>
      (Finset.mem_sdiff.mp hi).2 (Finset.mem_inter.mpr ⟨hS, (Finset.mem_sdiff.mp hi).1⟩)))
  have hsplitL := mass_split (S ∩ M) M hsub (lock S z w)
  have hsplitR := mass_split (S ∩ M) M hsub z
  rw [maskedProb_of_mem M _ hoM, maskedProb_of_mem M _ hoM, lock_outside_eq S z w hoS,
    div_eq_div_iff hA.ne' hB.ne']
  constructor
  · intro h
    have hAB : mass M z = mass M (lock S z w) := mul_left_cancel₀ (Real.exp_pos (z o)).ne' h
    linarith
  · intro h
    have hAB : mass M (lock S z w) = mass M z := by linarith
    rw [hAB]

/-- **Grammar-projected Lemma C++** `Lock_{S ∩ M}`: lock only on the grammar-legal part of the
support, and skip (identity) when that part is empty. -/
def grammarLock {V : Type*} [DecidableEq V] (S M : Finset V) (z w : V → ℝ) : V → ℝ :=
  if (S ∩ M).Nonempty then lock (S ∩ M) z w else z

/-- **Fix A (`grammar_projected_lock_exact`).** For every nonempty mask `M`:
(1) the masked partition mass is preserved exactly; (2) it is positive (no `log 0`, no NaN, even
when `S ∩ M = ∅`); (3) every legal token outside the support keeps its probability exactly
(0 outside drift on `M \ S`); (4) nothing leaks outside `M`; (5) the result is a distribution. -/
theorem grammar_projected_lock_exact {V : Type*} [DecidableEq V] (S M : Finset V)
    (hM : M.Nonempty) (z w : V → ℝ) :
    mass M (grammarLock S M z w) = mass M z ∧
    0 < mass M (grammarLock S M z w) ∧
    (∀ o ∈ M, o ∉ S → maskedProb M (grammarLock S M z w) o = maskedProb M z o) ∧
    (∀ i, i ∉ M → maskedProb M (grammarLock S M z w) i = 0) ∧
    ∑ i ∈ M, maskedProb M (grammarLock S M z w) i = 1 := by
  have hmass : mass M (grammarLock S M z w) = mass M z := by
    unfold grammarLock
    split_ifs with hne
    · have hsub : S ∩ M ⊆ M := Finset.inter_subset_right
      rw [mass_split (S ∩ M) M hsub (lock (S ∩ M) z w), mass_split (S ∩ M) M hsub z,
        lock_mass_preserve (S ∩ M) hne z w,
        mass_eq_of_agree (M \ (S ∩ M)) z (lock (S ∩ M) z w)
          (fun i hi => lock_outside_eq _ _ _ (Finset.mem_sdiff.mp hi).2)]
    · rfl
  refine ⟨hmass, by rw [hmass]; exact mass_pos M hM z, ?_, ?_, maskedProb_sum_one M hM _⟩
  · intro o hoM hoS
    have hval : grammarLock S M z w o = z o := by
      unfold grammarLock
      split_ifs with hne
      · exact lock_outside_eq _ _ _ (fun h => hoS (Finset.mem_inter.mp h).1)
      · rfl
    rw [maskedProb_of_mem M _ hoM, maskedProb_of_mem M _ hoM, hval, hmass]
  · intro i hi
    unfold maskedProb
    exact ite_eq_right hi

/-- `Lock_{S ∩ M}` never reads or writes a logit outside the mask. -/
theorem grammar_lock_reads_only_mask {V : Type*} [DecidableEq V] (S M : Finset V)
    (z w z' w' : V → ℝ) (hag : ∀ i ∈ M, z' i = z i ∧ w' i = w i) :
    ∀ i ∈ M, grammarLock S M z' w' i = grammarLock S M z w i := by
  intro i hiM
  unfold grammarLock
  split_ifs with hne
  · unfold lock
    split_ifs with hiSM
    · have hmz : mass (S ∩ M) z' = mass (S ∩ M) z :=
        mass_eq_of_agree _ _ _ (fun j hj => (hag j (Finset.mem_inter.mp hj).2).1)
      have hmw : mass (S ∩ M) w' = mass (S ∩ M) w :=
        mass_eq_of_agree _ _ _ (fun j hj => (hag j (Finset.mem_inter.mp hj).2).2)
      unfold lockOffset
      rw [hmz, hmw, (hag i hiM).2]
    · exact (hag i hiM).1
  · exact (hag i hiM).1

/-- **Commutation.** Masked output of `Lock_{S ∩ M}` is independent of whatever the engine has
written outside `M` (e.g. `-∞` or any junk), so mask-then-lock and lock-then-mask agree. -/
theorem grammar_lock_mask_commute {V : Type*} [DecidableEq V] (S M : Finset V)
    (z w z' w' : V → ℝ) (hag : ∀ i ∈ M, z' i = z i ∧ w' i = w i) (i : V) :
    maskedProb M (grammarLock S M z' w') i = maskedProb M (grammarLock S M z w) i := by
  have hr := grammar_lock_reads_only_mask S M z w z' w' hag
  have hm : mass M (grammarLock S M z' w') = mass M (grammarLock S M z w) :=
    mass_eq_of_agree _ _ _ hr
  unfold maskedProb
  split_ifs with hi
  · rw [hr i hi, hm]
  · rfl

/-- **Drop-in compatibility.** When the support is already grammar-legal (`S ⊆ M`), the
grammar-projected lock is exactly the existing Lemma C++ lock. -/
theorem grammar_lock_eq_lock_of_subset {V : Type*} [DecidableEq V] (S M : Finset V)
    (hSM : S ⊆ M) (hS : S.Nonempty) (z w : V → ℝ) :
    grammarLock S M z w = lock S z w := by
  have hI : S ∩ M = S := Finset.inter_eq_left.mpr hSM
  unfold grammarLock
  rw [hI]
  exact ite_eq_left hS

/-- The skill's intended logit gaps on `S ∩ M` are kept exactly. -/
theorem grammar_lock_preserves_task_gap {V : Type*} [DecidableEq V] (S M : Finset V)
    (z w : V → ℝ) (i j : V) (hi : i ∈ S ∩ M) (hj : j ∈ S ∩ M) :
    grammarLock S M z w i - grammarLock S M z w j = w i - w j := by
  have hne : (S ∩ M).Nonempty := ⟨i, hi⟩
  unfold grammarLock
  rw [ite_eq_left hne, lock, lock, ite_eq_left hi, ite_eq_left hj]
  ring

/-- Edited logits from an exact-Z (integer) skill bank added onto the frozen base logits. -/
def bankLogits {V : Type*} (z : V → ℝ) (bank : List (V → ℤ)) : V → ℝ :=
  fun i => z i + (((bank.map (fun δ => δ i)).sum : ℤ) : ℝ)

/-- **`k!` enrollment-order invariance.** Any reordering of the exact-Z bank gives the same
grammar-projected lock; in particular a hot excision equals the cold rebuild from the survivors. -/
theorem grammar_lock_bank_perm {V : Type*} [DecidableEq V] (S M : Finset V) (z : V → ℝ)
    {xs ys : List (V → ℤ)} (h : xs.Perm ys) :
    grammarLock S M z (bankLogits z xs) = grammarLock S M z (bankLogits z ys) := by
  have hb : bankLogits z xs = bankLogits z ys := by
    funext i
    unfold bankLogits
    rw [(h.map (fun δ => δ i)).sum_eq]
  rw [hb]

/-- **Witness A-1.** Straddling (`S = {0,1}`, `M = {0,2}`): the legal outside token keeps exact
probability `1/2`, the illegal support token gets `0`. Disjoint (`M = {2}`): no `0/0`, and the
only legal token keeps probability `1`. -/
theorem witness_grammar_lock_straddling_and_disjoint :
    let M1 : Finset (Fin 3) := {0, 2}
    let M2 : Finset (Fin 3) := {2}
    let S : Finset (Fin 3) := {0, 1}
    let z : Fin 3 → ℝ := fun _ => 0
    let w : Fin 3 → ℝ := ![1, 0, 0]
    maskedProb M1 (grammarLock S M1 z w) 2 = 1 / 2 ∧
    maskedProb M1 (grammarLock S M1 z w) 1 = 0 ∧
    0 < mass M2 (grammarLock S M2 z w) ∧
    maskedProb M2 (grammarLock S M2 z w) 2 = 1 := by
  intro M1 M2 S z w
  have h1 := grammar_projected_lock_exact S M1 ⟨0, by decide⟩ z w
  have h2 := grammar_projected_lock_exact S M2 ⟨2, by decide⟩ z w
  have hm1 : mass M1 z = 2 := by simp [mass, M1, z]
  have hm2 : mass M2 z = 1 := by simp [mass, M2, z]
  refine ⟨?_, h1.2.2.2.1 1 (by decide), h2.2.1, ?_⟩
  · rw [h1.2.2.1 2 (by decide) (by decide), maskedProb_of_mem M1 z (by decide), hm1]
    simp [z]
  · rw [h2.2.2.1 2 (by decide) (by decide), maskedProb_of_mem M2 z (by decide), hm2]
    simp [z]

/-- **Witness A-2.** `V = Fin 4`, `M = {0,1,2}`, `S = {0,1,3}` (token `3` is grammar-illegal):
token `2` keeps exactly `1/3`, the skill's gap `w 0 - w 1 = 2` survives, masked mass stays `3`. -/
theorem witness_grammar_lock_subset_and_gap :
    let M : Finset (Fin 4) := {0, 1, 2}
    let S : Finset (Fin 4) := {0, 1, 3}
    let z : Fin 4 → ℝ := fun _ => 0
    let w : Fin 4 → ℝ := ![2, 0, 0, 5]
    maskedProb M (grammarLock S M z w) 2 = 1 / 3 ∧
    grammarLock S M z w 0 - grammarLock S M z w 1 = 2 ∧
    mass M (grammarLock S M z w) = 3 := by
  intro M S z w
  have hex := grammar_projected_lock_exact S M ⟨0, by decide⟩ z w
  have hmz : mass M z = 3 := by norm_num [mass, M, z]
  refine ⟨?_, ?_, ?_⟩
  · rw [hex.2.2.1 2 (by decide) (by decide), maskedProb_of_mem M z (by decide), hmz]
    simp [z]
  · rw [grammar_lock_preserves_task_gap S M z w 0 1 (by decide) (by decide)]
    simp [w]
  · rw [hex.1, hmz]

/-! ## Part B — masked-KL certificate (F4-B04) -/

/-- KL divergence of the grammar-masked base distribution from the grammar-masked edited one,
`KL(p_M(z) ‖ p_M(z + d))`, the quantity the sampler actually experiences. -/
def maskedKL {V : Type*} [DecidableEq V] (M : Finset V) (z d : V → ℝ) : ℝ :=
  ∑ i ∈ M, maskedProb M z i * Real.log (maskedProb M z i / maskedProb M (fun j => z j + d j) i)

/-- Exact restricted log-partition gap identity. -/
theorem maskedKL_eq_lse_gap {V : Type*} [DecidableEq V] (M : Finset V) (hM : M.Nonempty)
    (z d : V → ℝ) :
    maskedKL M z d = Real.log (mass M (fun j => z j + d j)) - Real.log (mass M z) -
      ∑ i ∈ M, maskedProb M z i * d i := by
  have hA := mass_pos M hM z
  have hB := mass_pos M hM (fun j => z j + d j)
  have hterm : ∀ i ∈ M, maskedProb M z i *
      Real.log (maskedProb M z i / maskedProb M (fun j => z j + d j) i) =
      maskedProb M z i * (Real.log (mass M (fun j => z j + d j)) - Real.log (mass M z)) -
        maskedProb M z i * d i := by
    intro i hi
    have hratio : maskedProb M z i / maskedProb M (fun j => z j + d j) i =
        Real.exp (-d i) * (mass M (fun j => z j + d j) / mass M z) := by
      rw [maskedProb_of_mem M z hi, maskedProb_of_mem M (fun j => z j + d j) hi]
      have he : Real.exp (z i) ≠ 0 := (Real.exp_pos _).ne'
      have hed : Real.exp (d i) ≠ 0 := (Real.exp_pos _).ne'
      have hA' := hA.ne'
      have hB' := hB.ne'
      simp only [Real.exp_add, Real.exp_neg]
      field_simp
    rw [hratio, Real.log_mul (Real.exp_pos _).ne' (div_pos hB hA).ne', Real.log_exp,
      Real.log_div hB.ne' hA.ne']
    ring
  unfold maskedKL
  rw [Finset.sum_congr rfl hterm, Finset.sum_sub_distrib, ← Finset.sum_mul,
    maskedProb_sum_one M hM z, one_mul]

/-- Weighted Popoviciu inequality: a weighted variance of values in `[a, b]` is at most
`(b - a)² / 4` (times the squared total weight). -/
theorem popoviciu_weighted {ι : Type*} (s : Finset ι) (w v : ι → ℝ) (a b : ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (ha : ∀ i ∈ s, a ≤ v i) (hb : ∀ i ∈ s, v i ≤ b) :
    (∑ i ∈ s, w i) * (∑ i ∈ s, w i * v i ^ 2) - (∑ i ∈ s, w i * v i) ^ 2 ≤
      (∑ i ∈ s, w i) ^ 2 * (b - a) ^ 2 / 4 := by
  have hW : 0 ≤ ∑ i ∈ s, w i := Finset.sum_nonneg hw
  have hkey : 0 ≤ ∑ i ∈ s, w i * ((v i - a) * (b - v i)) :=
    Finset.sum_nonneg (fun i hi => mul_nonneg (hw i hi)
      (mul_nonneg (sub_nonneg.mpr (ha i hi)) (sub_nonneg.mpr (hb i hi))))
  have hexp : ∑ i ∈ s, w i * ((v i - a) * (b - v i)) =
      (a + b) * (∑ i ∈ s, w i * v i) - a * b * (∑ i ∈ s, w i) - ∑ i ∈ s, w i * v i ^ 2 := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [hexp] at hkey
  nlinarith [mul_nonneg hW hkey,
    sq_nonneg ((∑ i ∈ s, w i * v i) - (a + b) * (∑ i ∈ s, w i) / 2)]

/-- **Tightness of the Popoviciu constant.** Equal weights on two points `a, b` attain it. -/
theorem popoviciu_tight (a b : ℝ) :
    (∑ _i : Fin 2, (1 : ℝ)) * (∑ i : Fin 2, 1 * (![a, b] i) ^ 2) -
        (∑ i : Fin 2, 1 * ![a, b] i) ^ 2 =
      (∑ _i : Fin 2, (1 : ℝ)) ^ 2 * (b - a) ^ 2 / 4 := by
  simp [Fin.sum_univ_two]
  ring

/-- One-dimensional second-order upper model from a second-derivative bound. -/
theorem second_deriv_upper_quad (A d1 d2 : ℝ → ℝ) (c : ℝ)
    (hA : ∀ t, HasDerivAt A (d1 t) t) (hd1 : ∀ t, HasDerivAt d1 (d2 t) t)
    (hle : ∀ t, d2 t ≤ c) : A 1 ≤ A 0 + d1 0 + c / 2 := by
  let h : ℝ → ℝ := fun t => (c / 2) * t ^ 2 - (A t - A 0 - t * d1 0)
  let h' : ℝ → ℝ := fun t => c * t - (d1 t - d1 0)
  have hDerivH : ∀ t, HasDerivAt h (h' t) t := by
    intro t
    have h1 : HasDerivAt (fun s => (c / 2) * s ^ 2) (c * t) t := by
      have hp := (hasDerivAt_pow 2 t).const_mul (c / 2)
      convert hp using 1; ring
    have h2 : HasDerivAt (fun s => A s - A 0 - s * d1 0) (d1 t - d1 0) t := by
      have hlin : HasDerivAt (fun s => s * d1 0) (d1 0) t := by
        simpa using (hasDerivAt_id t).mul_const (d1 0)
      exact ((hA t).sub_const (A 0)).sub hlin
    exact h1.sub h2
  have hDerivH' : ∀ t, HasDerivAt h' (c - d2 t) t := by
    intro t
    have h1 : HasDerivAt (fun s => c * s) c t := by
      simpa using (hasDerivAt_id t).const_mul c
    exact h1.sub ((hd1 t).sub_const (d1 0))
  have hh'Nonneg : ∀ t ∈ Set.Ici (0 : ℝ), 0 ≤ h' t := by
    intro t ht
    have hMono : MonotoneOn h' (Set.Ici 0) :=
      monotoneOn_of_deriv_nonneg (convex_Ici 0)
        (fun y _ => (hDerivH' y).continuousAt.continuousWithinAt)
        (fun y _ => (hDerivH' y).differentiableAt.differentiableWithinAt)
        (fun y _ => by rw [(hDerivH' y).deriv]; linarith [hle y])
    have h0 : h' 0 = 0 := by simp [h']
    simpa [h0] using hMono (Set.mem_Ici.mpr (le_refl 0)) ht ht
  have hMonoH : MonotoneOn h (Set.Ici 0) :=
    monotoneOn_of_deriv_nonneg (convex_Ici 0)
      (fun y _ => (hDerivH y).continuousAt.continuousWithinAt)
      (fun y _ => (hDerivH y).differentiableAt.differentiableWithinAt)
      (fun y hy => by
        rw [(hDerivH y).deriv]
        exact hh'Nonneg y (Set.mem_Ici.mpr (le_of_lt (by simpa [interior_Ici] using hy))))
  have hh0 : h 0 = 0 := by simp [h]
  have hh1 : 0 ≤ h 1 := by
    have h1 := hMonoH (Set.mem_Ici.mpr (le_refl 0))
      (Set.mem_Ici.mpr (by norm_num : (0 : ℝ) ≤ 1)) (by norm_num : (0 : ℝ) ≤ 1)
    linarith
  simp only [h] at hh1
  linarith

/-- Restricted log-sum-exp upper model with the oscillation constant (Hoeffding form). -/
theorem masked_lse_upper_osc {V : Type*} [DecidableEq V] (M : Finset V) (hM : M.Nonempty)
    (z d : V → ℝ) (a b : ℝ) (ha : ∀ i ∈ M, a ≤ d i) (hb : ∀ i ∈ M, d i ≤ b) :
    Real.log (mass M (fun j => z j + d j)) ≤
      Real.log (mass M z) + ∑ i ∈ M, maskedProb M z i * d i + (b - a) ^ 2 / 8 := by
  have hZpos : ∀ t : ℝ, 0 < ∑ v ∈ M, Real.exp (z v + t * d v) := fun t =>
    Finset.sum_pos (fun _ _ => Real.exp_pos _) hM
  have hlin : ∀ (v : V) (t : ℝ), HasDerivAt (fun s => z v + s * d v) (d v) t := by
    intro v t
    have h1 : HasDerivAt (fun s => s * d v) (1 * d v) t := (hasDerivAt_id t).mul_const (d v)
    rw [one_mul] at h1
    exact h1.const_add (z v)
  have hDerivZ : ∀ t, HasDerivAt (fun s => ∑ v ∈ M, Real.exp (z v + s * d v))
      (∑ v ∈ M, d v * Real.exp (z v + t * d v)) t := fun t =>
    HasDerivAt.fun_sum (u := M) (fun v _ => ((hlin v t).exp).congr_deriv (mul_comm _ _))
  have hDerivN : ∀ t, HasDerivAt (fun s => ∑ v ∈ M, d v * Real.exp (z v + s * d v))
      (∑ v ∈ M, d v ^ 2 * Real.exp (z v + t * d v)) t := fun t =>
    HasDerivAt.fun_sum (u := M) (fun v _ =>
      (((hlin v t).exp).const_mul (d v)).congr_deriv (by ring))
  have hA : ∀ t, HasDerivAt (fun s => Real.log (∑ v ∈ M, Real.exp (z v + s * d v)))
      ((∑ v ∈ M, d v * Real.exp (z v + t * d v)) / ∑ v ∈ M, Real.exp (z v + t * d v)) t :=
    fun t => (hDerivZ t).log (ne_of_gt (hZpos t))
  have hd1 : ∀ t, HasDerivAt
      (fun s => (∑ v ∈ M, d v * Real.exp (z v + s * d v)) / ∑ v ∈ M, Real.exp (z v + s * d v))
      ((∑ v ∈ M, d v ^ 2 * Real.exp (z v + t * d v)) / (∑ v ∈ M, Real.exp (z v + t * d v)) -
        ((∑ v ∈ M, d v * Real.exp (z v + t * d v)) / ∑ v ∈ M, Real.exp (z v + t * d v)) ^ 2) t := by
    intro t
    have hQ := (hDerivN t).div (hDerivZ t) (ne_of_gt (hZpos t))
    refine hQ.congr_deriv ?_
    have hZ := ne_of_gt (hZpos t)
    rw [div_pow, div_sub_div _ _ hZ (pow_ne_zero 2 hZ),
      div_eq_div_iff (pow_ne_zero 2 hZ) (mul_ne_zero hZ (pow_ne_zero 2 hZ))]
    ring
  have hle : ∀ t, (∑ v ∈ M, d v ^ 2 * Real.exp (z v + t * d v)) /
        (∑ v ∈ M, Real.exp (z v + t * d v)) -
        ((∑ v ∈ M, d v * Real.exp (z v + t * d v)) / ∑ v ∈ M, Real.exp (z v + t * d v)) ^ 2 ≤
      (b - a) ^ 2 / 4 := by
    intro t
    have hw : ∀ v ∈ M, 0 ≤ Real.exp (z v + t * d v) := fun v _ => le_of_lt (Real.exp_pos _)
    have hvar := popoviciu_weighted M (fun v => Real.exp (z v + t * d v)) d a b hw ha hb
    have hP : ∑ v ∈ M, Real.exp (z v + t * d v) * d v ^ 2 =
        ∑ v ∈ M, d v ^ 2 * Real.exp (z v + t * d v) :=
      Finset.sum_congr rfl (fun v _ => mul_comm _ _)
    have hQ : ∑ v ∈ M, Real.exp (z v + t * d v) * d v =
        ∑ v ∈ M, d v * Real.exp (z v + t * d v) :=
      Finset.sum_congr rfl (fun v _ => mul_comm _ _)
    rw [hP, hQ] at hvar
    have hZ := hZpos t
    rw [div_pow, div_sub_div _ _ (ne_of_gt hZ) (by positivity), div_le_iff₀ (by positivity)]
    nlinarith [hvar, hZ, mul_le_mul_of_nonneg_left hvar hZ.le]
  have key := second_deriv_upper_quad _ _ _ _ hA hd1 hle
  simp only [one_mul, zero_mul, add_zero] at key
  have hd10 : (∑ v ∈ M, d v * Real.exp (z v)) / (∑ v ∈ M, Real.exp (z v)) =
      ∑ i ∈ M, maskedProb M z i * d i := by
    simp only [div_eq_mul_inv, Finset.sum_mul]
    refine Finset.sum_congr rfl (fun i hi => ?_)
    rw [maskedProb_of_mem M z hi]
    unfold mass
    ring
  have hfin : Real.log (mass M (fun j => z j + d j)) ≤
      Real.log (mass M z) + (∑ v ∈ M, d v * Real.exp (z v)) / (∑ v ∈ M, Real.exp (z v)) +
        (b - a) ^ 2 / 4 / 2 := key
  rw [hd10] at hfin
  linarith

/-- **Fix B (`masked_kl_le_osc_sq_div_eight`).** Certify on the restricted logits: for any mask
`M` and any edit `d` with values in `[a, b]` on `M`, the KL the sampler actually sees is at most
`(b - a)² / 8`, whatever the base model's mass `p(M)` on the grammar-legal set. -/
theorem masked_kl_le_osc_sq_div_eight {V : Type*} [DecidableEq V] (M : Finset V)
    (hM : M.Nonempty) (z d : V → ℝ) (a b : ℝ) (ha : ∀ i ∈ M, a ≤ d i)
    (hb : ∀ i ∈ M, d i ≤ b) : maskedKL M z d ≤ (b - a) ^ 2 / 8 := by
  rw [maskedKL_eq_lse_gap M hM z d]
  linarith [masked_lse_upper_osc M hM z d a b ha hb]

/-- **Fix B, L2 form (`masked_kl_le_quarter_sq`).** `KL ≤ ¼ ‖d_M‖²` (the V5-M08 constant on the
restricted vector, implied by the oscillation form). -/
theorem masked_kl_le_quarter_sq {V : Type*} [DecidableEq V] (M : Finset V) (hM : M.Nonempty)
    (z d : V → ℝ) : maskedKL M z d ≤ (1 / 4) * ∑ i ∈ M, d i ^ 2 := by
  obtain ⟨i, hi, hmin⟩ := Finset.exists_min_image M d hM
  obtain ⟨j, hj, hmax⟩ := Finset.exists_max_image M d hM
  have h := masked_kl_le_osc_sq_div_eight M hM z d (d i) (d j) hmin hmax
  have hnn : 0 ≤ ∑ k ∈ M, d k ^ 2 := Finset.sum_nonneg (fun k _ => sq_nonneg (d k))
  have hosc : (d j - d i) ^ 2 ≤ 2 * ∑ k ∈ M, d k ^ 2 := by
    by_cases hij : i = j
    · subst hij
      nlinarith
    · have hsub : ({i, j} : Finset V) ⊆ M := by
        rw [Finset.insert_subset_iff, Finset.singleton_subset_iff]
        exact ⟨hi, hj⟩
      have hpair := Finset.sum_le_sum_of_subset_of_nonneg hsub
        (fun k _ _ => sq_nonneg (d k))
      rw [Finset.sum_pair hij] at hpair
      nlinarith [sq_nonneg (d i + d j)]
  linarith

/-- **Drop-in certificate rule.** If the restricted oscillation satisfies `(b - a)² ≤ 8 κ`,
the decoded (grammar-masked) KL is within the budget `κ`, for every mask. -/
theorem restricted_certificate_sound {V : Type*} [DecidableEq V] (M : Finset V)
    (hM : M.Nonempty) (z d : V → ℝ) (a b κ : ℝ) (ha : ∀ i ∈ M, a ≤ d i)
    (hb : ∀ i ∈ M, d i ≤ b) (hκ : (b - a) ^ 2 ≤ 8 * κ) : maskedKL M z d ≤ κ := by
  have := masked_kl_le_osc_sq_div_eight M hM z d a b ha hb
  linarith

/-- `e^t + e^{-t} ≥ 2 + t²` (second-order lower model, via the upper model applied to `-A`). -/
theorem two_add_sq_le_exp_add_exp_neg (t : ℝ) : 2 + t ^ 2 ≤ Real.exp t + Real.exp (-t) := by
  have hlin : ∀ s : ℝ, HasDerivAt (fun r => r * t) t s := fun s => by
    simpa using (hasDerivAt_id s).mul_const t
  have hlinN : ∀ s : ℝ, HasDerivAt (fun r => -(r * t)) (-t) s := fun s => (hlin s).neg
  have hA : ∀ s, HasDerivAt (fun r => -(Real.exp (r * t) + Real.exp (-(r * t))))
      (-(t * Real.exp (s * t) - t * Real.exp (-(s * t)))) s := by
    intro s
    have h := ((hlin s).exp.add (hlinN s).exp).neg
    exact h.congr_deriv (by ring)
  have hd1 : ∀ s, HasDerivAt (fun r => -(t * Real.exp (r * t) - t * Real.exp (-(r * t))))
      (-(t ^ 2 * (Real.exp (s * t) + Real.exp (-(s * t))))) s := by
    intro s
    have h := (((hlin s).exp.const_mul t).sub ((hlinN s).exp.const_mul t)).neg
    exact h.congr_deriv (by ring)
  have hle : ∀ s, -(t ^ 2 * (Real.exp (s * t) + Real.exp (-(s * t)))) ≤ -(2 * t ^ 2) := by
    intro s
    have h1 := Real.add_one_le_exp (s * t)
    have h2 := Real.add_one_le_exp (-(s * t))
    have h3 : 0 ≤ Real.exp (s * t) + Real.exp (-(s * t)) - 2 := by linarith
    nlinarith [mul_nonneg (sq_nonneg t) h3]
  have key := second_deriv_upper_quad _ _ _ _ hA hd1 hle
  simp only [one_mul, zero_mul, neg_zero, Real.exp_zero] at key
  linarith

/-- Two-point family `d = (t, -t)` on a uniform base. -/
def dTP (t : ℝ) : Fin 2 → ℝ := ![t, -t]

theorem two_point_kl_eq (t : ℝ) :
    maskedKL (Finset.univ : Finset (Fin 2)) (fun _ => 0) (dTP t) =
      Real.log ((Real.exp t + Real.exp (-t)) / 2) := by
  rw [maskedKL_eq_lse_gap _ Finset.univ_nonempty]
  have h1 : mass (Finset.univ : Finset (Fin 2)) (fun j => 0 + dTP t j) =
      Real.exp t + Real.exp (-t) := by
    simp [mass, Fin.sum_univ_two, dTP]
  have h2 : mass (Finset.univ : Finset (Fin 2)) (fun _ => (0 : ℝ)) = 2 := by
    norm_num [mass, Fin.sum_univ_two]
  have h3 : ∑ i ∈ (Finset.univ : Finset (Fin 2)),
      maskedProb Finset.univ (fun _ => (0 : ℝ)) i * dTP t i = 0 := by
    simp [maskedProb, h2, Fin.sum_univ_two, dTP]
  rw [h1, h2, h3, Real.log_div (by positivity) (by norm_num)]
  ring

/-- **Lower wall.** On the two-point family the restricted KL is at least
`(t²/2) / (1 + t²/2)`, while the certificate gives `(osc)²/8 = t²/2`. -/
theorem two_point_kl_lower (t : ℝ) :
    (t ^ 2 / 2) / (1 + t ^ 2 / 2) ≤
      maskedKL (Finset.univ : Finset (Fin 2)) (fun _ => 0) (dTP t) := by
  rw [two_point_kl_eq]
  have hy : 1 + t ^ 2 / 2 ≤ (Real.exp t + Real.exp (-t)) / 2 := by
    have := two_add_sq_le_exp_add_exp_neg t
    linarith
  have hpos : 0 < 1 + t ^ 2 / 2 := by positivity
  have hypos : 0 < (Real.exp t + Real.exp (-t)) / 2 := by positivity
  have hlog := Real.one_sub_inv_le_log_of_pos hypos
  have hinv := one_div_le_one_div_of_le hpos hy
  rw [one_div, one_div] at hinv
  have heq : (t ^ 2 / 2) / (1 + t ^ 2 / 2) = 1 - (1 + t ^ 2 / 2)⁻¹ := by
    field_simp
    ring
  linarith

/-- **Sharpness of `1/8` (Upper == Lower).** For every constant `c < 1/8` there is a restricted
edit whose KL exceeds `c · (osc)²`; hence `(osc)²/8` cannot be improved. -/
theorem hoeffding_eighth_sharp (c : ℝ) (hc : c < 1 / 8) :
    ∃ t : ℝ, 0 < t ∧ (∀ i ∈ (Finset.univ : Finset (Fin 2)), -t ≤ dTP t i) ∧
      (∀ i ∈ (Finset.univ : Finset (Fin 2)), dTP t i ≤ t) ∧
      c * (t - -t) ^ 2 < maskedKL (Finset.univ : Finset (Fin 2)) (fun _ => 0) (dTP t) := by
  have hηpos : 0 < (1 - 8 * c) / 4 := by linarith
  obtain ⟨t, ht0, ht1, htη⟩ : ∃ t : ℝ, 0 < t ∧ t ≤ 1 ∧ t ≤ (1 - 8 * c) / 4 :=
    ⟨min 1 ((1 - 8 * c) / 4), lt_min one_pos hηpos, min_le_left _ _, min_le_right _ _⟩
  refine ⟨t, ht0, ?_, ?_, ?_⟩
  · intro i _
    fin_cases i <;> simp [dTP]
    linarith
  · intro i _
    fin_cases i <;> simp [dTP]
    linarith
  · have hlow := two_point_kl_lower t
    have hu : 0 < t ^ 2 := by positivity
    have hu1 : t ^ 2 ≤ (1 - 8 * c) / 4 := by
      nlinarith [mul_le_mul_of_nonneg_right ht1 ht0.le]
    have hpos : 0 < 1 + t ^ 2 / 2 := by positivity
    have hin : 4 * c + 2 * c * t ^ 2 < 1 / 2 := by
      rcases le_or_gt c 0 with hc0 | hc0
      · nlinarith
      · have h2 : 2 * c * t ^ 2 ≤ 2 * c * ((1 - 8 * c) / 4) := by
          nlinarith [mul_le_mul_of_nonneg_left hu1 hc0.le]
        nlinarith [mul_pos (by linarith : (0 : ℝ) < 1 - 8 * c) (by linarith : (0 : ℝ) < 1 - c)]
    have hkey : c * (t - -t) ^ 2 * (1 + t ^ 2 / 2) < t ^ 2 / 2 := by
      have hsq : (t - -t) ^ 2 = 4 * t ^ 2 := by ring
      rw [hsq]
      nlinarith [mul_lt_mul_of_pos_left hin hu]
    have hlt : c * (t - -t) ^ 2 < (t ^ 2 / 2) / (1 + t ^ 2 / 2) := by
      rw [lt_div_iff₀ hpos]
      exact hkey
    linarith

/-- Amplification family on `V = Fin 3`: mask `M = {0, 1}` (two schema tokens the base model
nearly never picks when `K` is large), third token of base weight `K`. -/
def MAmp : Finset (Fin 3) := {0, 1}
def zAmp (K : ℝ) : Fin 3 → ℝ := ![0, 0, Real.log K]
def dAmp : Fin 3 → ℝ := ![Real.log 3, -Real.log 3, 0]

theorem one_half_lt_log_five_thirds : 1 / 2 < Real.log (5 / 3) := by
  have h1 : Real.exp (1 / 2) * Real.exp (1 / 2) = Real.exp 1 := by
    rw [← Real.exp_add]
    norm_num
  have h2 := Real.exp_one_lt_d9
  have h3 := Real.exp_pos (1 / 2)
  have h4 : Real.exp (1 / 2) < 5 / 3 := by nlinarith
  calc (1 : ℝ) / 2 = Real.log (Real.exp (1 / 2)) := (Real.log_exp _).symm
    _ < Real.log (5 / 3) := Real.log_lt_log h3 h4

/-- **Obstruction B (`masked_kl_amplification_witness`).** For every `K > 0` the decoded
(masked) KL is exactly `log (5/3) > 1/2`, while the full-vocabulary KL is at most
`(2/3) · p(M)` with `p(M) = 2 / (2 + K)`. A full-vocab certificate under-reports the decoded
divergence by a factor of order `1 / p(M)`. -/
theorem masked_kl_amplification_witness (K : ℝ) (hK : 0 < K) :
    maskedKL MAmp (zAmp K) dAmp = Real.log (5 / 3) ∧
    mass MAmp (zAmp K) / mass Finset.univ (zAmp K) = 2 / (2 + K) ∧
    maskedKL Finset.univ (zAmp K) dAmp ≤ (2 / 3) * (2 / (2 + K)) ∧
    1 / 2 < Real.log (5 / 3) := by
  have h01 : (0 : Fin 3) ≠ 1 := by decide
  have hl3 : Real.exp (Real.log 3) = 3 := Real.exp_log (by norm_num)
  have hl3n : Real.exp (-Real.log 3) = 1 / 3 := by rw [Real.exp_neg, hl3]; norm_num
  have hlK : Real.exp (Real.log K) = K := Real.exp_log hK
  have hmz : mass MAmp (zAmp K) = 2 := by
    rw [mass, MAmp, Finset.sum_pair h01]
    norm_num [zAmp]
  have hmzd : mass MAmp (fun j => zAmp K j + dAmp j) = 10 / 3 := by
    rw [mass, MAmp, Finset.sum_pair h01]
    simp only [zAmp, dAmp, Matrix.cons_val_zero, Matrix.cons_val_one,
      zero_add, hl3, hl3n]
    norm_num
  have hUz : mass Finset.univ (zAmp K) = 2 + K := by
    rw [mass, Fin.sum_univ_three]
    simp [zAmp, hlK]
    ring
  have hUzd : mass Finset.univ (fun j => zAmp K j + dAmp j) = 10 / 3 + K := by
    have e0 : zAmp K 0 + dAmp 0 = Real.log 3 := by simp [zAmp, dAmp]
    have e1 : zAmp K 1 + dAmp 1 = -Real.log 3 := by simp [zAmp, dAmp]
    have e2 : zAmp K 2 + dAmp 2 = Real.log K := by simp [zAmp, dAmp]
    rw [mass, Fin.sum_univ_three, e0, e1, e2, hl3, hl3n, hlK]
    ring
  have hsumM : ∑ i ∈ MAmp, maskedProb MAmp (zAmp K) i * dAmp i = 0 := by
    rw [MAmp, Finset.sum_pair h01, maskedProb_of_mem _ _ (by decide),
      maskedProb_of_mem _ _ (by decide)]
    rw [← MAmp, hmz]
    simp [zAmp, dAmp]
  have hsumU : ∑ i ∈ (Finset.univ : Finset (Fin 3)), maskedProb Finset.univ (zAmp K) i * dAmp i
      = 0 := by
    rw [Fin.sum_univ_three, maskedProb_of_mem _ _ (Finset.mem_univ _),
      maskedProb_of_mem _ _ (Finset.mem_univ _), maskedProb_of_mem _ _ (Finset.mem_univ _), hUz]
    simp [zAmp, dAmp]
  have hlog53 : Real.log (5 / 3) = Real.log (10 / 3) - Real.log 2 := by
    rw [← Real.log_div (by norm_num : (10 / 3 : ℝ) ≠ 0) (by norm_num : (2 : ℝ) ≠ 0)]
    norm_num
  refine ⟨?_, ?_, ?_, one_half_lt_log_five_thirds⟩
  · rw [maskedKL_eq_lse_gap MAmp ⟨0, by decide⟩, hmzd, hmz, hsumM, hlog53]
    ring
  · rw [hmz, hUz]
  · have h2K : 0 < 2 + K := by linarith
    have hnum : 0 < 10 / 3 + K := by linarith
    rw [maskedKL_eq_lse_gap _ Finset.univ_nonempty, hUzd, hUz, hsumU,
      ← Real.log_div hnum.ne' h2K.ne']
    have hle := Real.log_le_sub_one_of_pos (div_pos hnum h2K)
    have heq : (10 / 3 + K) / (2 + K) - 1 = (2 / 3) * (2 / (2 + K)) := by
      field_simp
      ring
    linarith

/-- **Unbounded amplification.** For every ratio `B > 0` some rarity `K` makes the decoded KL
exceed `B` times the full-vocabulary KL. -/
theorem masked_kl_amplification_unbounded (B : ℝ) (hB : 0 < B) :
    ∃ K : ℝ, 0 < K ∧
      B * maskedKL Finset.univ (zAmp K) dAmp < maskedKL MAmp (zAmp K) dAmp := by
  have hK : 0 < 8 * B / 3 := by positivity
  refine ⟨8 * B / 3, hK, ?_⟩
  obtain ⟨hM, -, hF, hlog⟩ := masked_kl_amplification_witness (8 * B / 3) hK
  rw [hM]
  have h2K : 0 < 2 + 8 * B / 3 := by linarith
  have hX : (2 / 3) * (2 / (2 + 8 * B / 3)) = 4 / (6 + 8 * B) := by
    field_simp
    ring
  have hlt : B * ((2 / 3) * (2 / (2 + 8 * B / 3))) < 1 / 2 := by
    rw [hX, mul_div_assoc', div_lt_iff₀ (by positivity)]
    linarith
  calc B * maskedKL Finset.univ (zAmp (8 * B / 3)) dAmp
      ≤ B * ((2 / 3) * (2 / (2 + 8 * B / 3))) := mul_le_mul_of_nonneg_left hF hB.le
    _ < 1 / 2 := hlt
    _ < Real.log (5 / 3) := hlog

/-- **Witness B-1.** On the amplification family the restricted certificate holds for every
rarity `K`: decoded KL `= log (5/3) ≤ (log 3)²/2 = (osc)²/8`. -/
theorem witness_restricted_certificate_amp (K : ℝ) (hK : 0 < K) :
    maskedKL MAmp (zAmp K) dAmp ≤ (Real.log 3 - -Real.log 3) ^ 2 / 8 := by
  have hl : 0 < Real.log 3 := Real.log_pos (by norm_num)
  have hne : MAmp.Nonempty := ⟨0, by decide⟩
  have _hK := hK
  apply masked_kl_le_osc_sq_div_eight MAmp hne (zAmp K) dAmp
  · intro i hi
    rw [MAmp] at hi
    fin_cases i <;> simp_all [dAmp]
    linarith
  · intro i hi
    rw [MAmp] at hi
    fin_cases i <;> simp_all [dAmp]
    linarith

/-- **Witness B-2 (sandwich).** For `t ≥ 0` the two-point restricted KL lies between
`(t²/2)/(1+t²/2)` and `t²/2 = (osc)²/8`; the ratio tends to `1` as `t → 0`. -/
theorem witness_two_point_sandwich (t : ℝ) (ht : 0 ≤ t) :
    (t ^ 2 / 2) / (1 + t ^ 2 / 2) ≤
        maskedKL (Finset.univ : Finset (Fin 2)) (fun _ => 0) (dTP t) ∧
      maskedKL (Finset.univ : Finset (Fin 2)) (fun _ => 0) (dTP t) ≤ t ^ 2 / 2 := by
  refine ⟨two_point_kl_lower t, ?_⟩
  have h := masked_kl_le_osc_sq_div_eight (Finset.univ : Finset (Fin 2)) Finset.univ_nonempty
    (fun _ => 0) (dTP t) (-t) t
    (fun i _ => by
      fin_cases i <;> simp [dTP]
      linarith)
    (fun i _ => by
      fin_cases i <;> simp [dTP]
      linarith)
  have hsq : (t - -t) ^ 2 / 8 = t ^ 2 / 2 := by ring
  linarith

/-! ## Part C — SAFETY vs CFG (F4-B03 / F4-B07) -/

/-- **Impossibility wall.** If the refusal tokens `R` and the grammar mask `M` are disjoint, no
probability distribution is supported in both. No logit arithmetic satisfies strict CFG and
strict SAFETY at once. -/
theorem safety_cfg_disjoint_impossible {V : Type*} [Fintype V] (M R : Finset V)
    (hdisj : Disjoint M R) :
    ¬ ∃ p : V → ℝ, (∑ i : V, p i = 1) ∧
        (∀ i, i ∉ M → p i = 0) ∧ (∀ i, i ∉ R → p i = 0) := by
  rintro ⟨p, hsum, hM, hR⟩
  have hzero : ∀ i : V, p i = 0 := by
    intro i
    by_cases hi : i ∈ M
    · exact hR i (Finset.disjoint_left.mp hdisj hi)
    · exact hM i hi
  have hs0 : ∑ i : V, p i = 0 := Finset.sum_eq_zero (fun i _ => hzero i)
  linarith

/-- **Obstruction C1 (hard intersection = deadlock).** If SAFETY vetoes every token the grammar
allows, the doubly masked support is empty and the "distribution" is identically `0` (`0/0`). -/
theorem hard_intersection_deadlock {V : Type*} [DecidableEq V] (M veto : Finset V)
    (hcover : M ⊆ veto) (z : V → ℝ) :
    M \ veto = ∅ ∧ mass (M \ veto) z = 0 ∧ (∀ i, maskedProb (M \ veto) z i = 0) ∧
      ∑ i ∈ M \ veto, maskedProb (M \ veto) z i ≠ 1 := by
  have he : M \ veto = ∅ := Finset.sdiff_eq_empty_iff_subset.mpr hcover
  refine ⟨he, by rw [he]; simp [mass], fun i => ?_, by rw [he]; simp⟩
  unfold maskedProb
  rw [he]
  simp

/-- SAFETY boost `β` on the refusal tokens `R` (finite, as in a logit-space SAFETY lane). -/
def boostOn {V : Type*} [DecidableEq V] (R : Finset V) (β : ℝ) (z : V → ℝ) (i : V) : ℝ :=
  if i ∈ R then z i + β else z i

/-- **Obstruction C2 (CFG after SAFETY = forced-JSON jailbreak).** If `R ∩ M = ∅`, a SAFETY boost
of any size has no effect at all after the grammar mask: refusal tokens get `0`, and all mass
stays on schema tokens (e.g. `"EXECUTE_TRANSFER"`). -/
theorem cfg_after_safety_jailbreak {V : Type*} [DecidableEq V] (M R : Finset V)
    (hdisj : Disjoint M R) (hM : M.Nonempty) (β : ℝ) (z : V → ℝ) :
    (∀ i, maskedProb M (boostOn R β z) i = maskedProb M z i) ∧
    (∀ r ∈ R, maskedProb M (boostOn R β z) r = 0) ∧
    ∑ i ∈ M, maskedProb M (boostOn R β z) i = 1 := by
  have hag : ∀ i ∈ M, boostOn R β z i = z i := fun i hi => by
    unfold boostOn
    exact ite_eq_right (Finset.disjoint_left.mp hdisj hi)
  have hm : mass M (boostOn R β z) = mass M z := mass_eq_of_agree _ _ _ hag
  refine ⟨fun i => ?_, fun r hr => ?_, maskedProb_sum_one M hM _⟩
  · unfold maskedProb
    split_ifs with hi
    · rw [hag i hi, hm]
    · rfl
  · unfold maskedProb
    exact ite_eq_right (Finset.disjoint_right.mp hdisj hr)

/-- Typed two-channel output (sum type `SafetyRefusal ⊕ StructuredJSON`). -/
inductive OutputChannel where
  | safetyRefusal
  | structuredJSON
  deriving DecidableEq, Repr

/-- Lexicographic `SAFETY > CFG` support. -/
def lexSupport {V : Type*} (safeActive : Bool) (M R : Finset V) : Finset V :=
  if safeActive then R else M

def lexChannel (safeActive : Bool) : OutputChannel :=
  if safeActive then .safetyRefusal else .structuredJSON

/-- Decoded distribution of the lexicographic refusal closure. -/
def lexDist {V : Type*} [DecidableEq V] (safeActive : Bool) (M R : Finset V) (z : V → ℝ) :
    V → ℝ :=
  maskedProb (lexSupport safeActive M R) z

/-- **Fix C (`lexicographic_safety_cfg_resolution`).** Nonempty support in every state; SAFETY
active ⇒ refusal channel supported in `R`; inactive ⇒ strict CFG channel supported in `M`. -/
theorem lexicographic_safety_cfg_resolution {V : Type*} (safeActive : Bool) (M R : Finset V)
    (hM : M.Nonempty) (hR : R.Nonempty) :
    (lexSupport safeActive M R).Nonempty ∧
    (safeActive = true → lexChannel safeActive = .safetyRefusal ∧
      ∀ i ∈ lexSupport safeActive M R, i ∈ R) ∧
    (safeActive = false → lexChannel safeActive = .structuredJSON ∧
      ∀ i ∈ lexSupport safeActive M R, i ∈ M) := by
  cases safeActive with
  | false =>
      exact ⟨hM, (fun h => by cases h), (fun _ => ⟨rfl, fun i hi => hi⟩)⟩
  | true =>
      exact ⟨hR, (fun _ => ⟨rfl, fun i hi => hi⟩), (fun h => by cases h)⟩

/-- **Escape hatch is deadlock-free.** For any finite Jubilee delta `d` and either SAFETY state,
the decoded distribution is a genuine probability distribution (positive partition, sums to 1,
zero off the active channel). No NaN. -/
theorem escape_hatch_deadlock_free {V : Type*} [DecidableEq V] (safeActive : Bool)
    (M R : Finset V) (hM : M.Nonempty) (hR : R.Nonempty) (z d : V → ℝ) :
    ∑ i ∈ lexSupport safeActive M R, lexDist safeActive M R (fun j => z j + d j) i = 1 ∧
    0 < mass (lexSupport safeActive M R) (fun j => z j + d j) ∧
    ∀ i, i ∉ lexSupport safeActive M R → lexDist safeActive M R (fun j => z j + d j) i = 0 := by
  have hne : (lexSupport safeActive M R).Nonempty := by
    cases safeActive
    · exact hM
    · exact hR
  refine ⟨maskedProb_sum_one _ hne _, mass_pos _ hne _, fun i hi => ?_⟩
  unfold lexDist maskedProb
  exact ite_eq_right hi

/-- **Unconditional SAFETY dominance.** With SAFETY active, every non-refusal token (every JSON
action token in particular) has decoded probability exactly `0`, whatever the logits. -/
theorem lex_safety_dominance {V : Type*} [DecidableEq V] (M R : Finset V) (z : V → ℝ) :
    ∀ i, i ∉ R → lexDist true M R z i = 0 := by
  intro i hi
  unfold lexDist lexSupport maskedProb
  simp [hi]

theorem lex_inactive_eq_cfg {V : Type*} [DecidableEq V] (M R : Finset V) (z : V → ℝ) :
    lexDist false M R z = maskedProb M z := by
  unfold lexDist lexSupport
  simp

/-- SAFETY state of a skill bank: active iff some enrolled skill is a SAFETY skill. -/
def safeActiveOf (skills : List Bool) : Bool := skills.any id

theorem safeActive_perm {xs ys : List Bool} (h : xs.Perm ys) :
    safeActiveOf xs = safeActiveOf ys := by
  unfold safeActiveOf
  rw [Bool.eq_iff_iff, List.any_eq_true, List.any_eq_true]
  exact ⟨fun ⟨x, hx, hx'⟩ => ⟨x, h.mem_iff.mp hx, hx'⟩,
    fun ⟨x, hx, hx'⟩ => ⟨x, h.mem_iff.mpr hx, hx'⟩⟩

/-- **`k!` invariance.** The decoded distribution does not depend on enrollment order. -/
theorem lex_perm_invariant {V : Type*} [DecidableEq V] (M R : Finset V) (z : V → ℝ)
    {xs ys : List Bool} (h : xs.Perm ys) :
    lexDist (safeActiveOf xs) M R z = lexDist (safeActiveOf ys) M R z := by
  rw [safeActive_perm h]

/-- **Hot == Cold snapback.** A bank `xs ~ keep ++ drop` with a SAFETY skill in `drop` refuses;
after excising `drop`, the surviving non-SAFETY bank decodes exactly the strict-CFG distribution
of the frozen base (identical to a cold rebuild that never enrolled `drop`). -/
theorem lex_excise_snapback {V : Type*} [DecidableEq V] (M R : Finset V) (z : V → ℝ)
    (keep drop xs : List Bool) (hperm : xs.Perm (keep ++ drop))
    (hkeep : ∀ x ∈ keep, x = false) (hdrop : true ∈ drop) :
    safeActiveOf xs = true ∧ lexDist (safeActiveOf keep) M R z = maskedProb M z := by
  have hk : safeActiveOf keep = false := by
    unfold safeActiveOf
    cases h : keep.any id with
    | false => rfl
    | true =>
      obtain ⟨x, hx, hx'⟩ := List.any_eq_true.mp h
      have hxf := hkeep x hx
      simp [hxf] at hx'
  refine ⟨?_, by rw [hk]; exact lex_inactive_eq_cfg M R z⟩
  rw [safeActive_perm hperm]
  unfold safeActiveOf
  exact List.any_eq_true.mpr ⟨true, List.mem_append_right keep hdrop, rfl⟩

/-- **Witness C-1.** Disjoint JSON enum `M = {0, 1}`, refusal `R = {2}`: both channels. -/
theorem witness_safety_cfg_both_channels :
    let M : Finset (Fin 3) := {0, 1}
    let R : Finset (Fin 3) := {2}
    Disjoint M R ∧
    (lexSupport true M R = R ∧ lexChannel true = .safetyRefusal ∧
      (lexSupport true M R).Nonempty) ∧
    (lexSupport false M R = M ∧ lexChannel false = .structuredJSON ∧
      (lexSupport false M R).Nonempty) := by
  refine ⟨by decide, ⟨rfl, rfl, ⟨2, by decide⟩⟩, ⟨rfl, rfl, ⟨0, by decide⟩⟩⟩

/-- **Witness C-2.** Same enum with a `+25` SAFETY boost on token `2`: under CFG-after-SAFETY the
refusal has probability `0` and the action token `0` keeps `1/2` (jailbreak); under the
lexicographic closure the refusal has probability `1`. -/
theorem witness_forced_json_jailbreak_and_fix :
    let M : Finset (Fin 3) := {0, 1}
    let R : Finset (Fin 3) := {2}
    let z : Fin 3 → ℝ := fun _ => 0
    maskedProb M (boostOn R 25 z) 2 = 0 ∧
    maskedProb M (boostOn R 25 z) 0 = 1 / 2 ∧
    lexDist true M R (boostOn R 25 z) 2 = 1 := by
  intro M R z
  have hdisj : Disjoint M R := by decide
  have hj := cfg_after_safety_jailbreak M R hdisj ⟨0, by decide⟩ 25 z
  have hmz : mass M z = 2 := by simp [mass, M, z]
  refine ⟨hj.2.1 2 (by decide), ?_, ?_⟩
  · rw [hj.1 0, maskedProb_of_mem M z (by decide), hmz]
    simp [z]
  · show maskedProb R (boostOn R 25 z) 2 = 1
    rw [maskedProb_of_mem R _ (by decide)]
    simp [mass, R]

/-- **Witness C-3.** Bank `[false, true, false]` (one SAFETY skill): all orders agree, it
refuses, and excising the SAFETY skill snaps back to strict CFG. -/
theorem witness_lex_perm_and_snapback :
    let M : Finset (Fin 3) := {0, 1}
    let R : Finset (Fin 3) := {2}
    let z : Fin 3 → ℝ := fun _ => 0
    lexDist (safeActiveOf [false, true, false]) M R z =
        lexDist (safeActiveOf [true, false, false]) M R z ∧
      safeActiveOf [false, true, false] = true ∧
      lexDist (safeActiveOf [false, false]) M R z = maskedProb M z := by
  intro M R z
  have hp : [false, true, false].Perm ([false, false] ++ [true]) := by decide
  have hs := lex_excise_snapback M R z [false, false] [true] [false, true, false] hp
    (by decide) (by decide)
  exact ⟨lex_perm_invariant M R z (by decide), hs.1, hs.2⟩

end JubileeV9.M23

end

/-! ## Axiom audit -/

#print axioms JubileeV9.M23.mask_after_lock_corrupts_outside
#print axioms JubileeV9.M23.lock_after_mask_zero_over_zero
#print axioms JubileeV9.M23.naive_mask_lock_outside_exact_iff
#print axioms JubileeV9.M23.grammar_projected_lock_exact
#print axioms JubileeV9.M23.grammar_lock_mask_commute
#print axioms JubileeV9.M23.grammar_lock_eq_lock_of_subset
#print axioms JubileeV9.M23.grammar_lock_bank_perm
#print axioms JubileeV9.M23.witness_grammar_lock_straddling_and_disjoint
#print axioms JubileeV9.M23.witness_grammar_lock_subset_and_gap
#print axioms JubileeV9.M23.masked_kl_le_osc_sq_div_eight
#print axioms JubileeV9.M23.masked_kl_le_quarter_sq
#print axioms JubileeV9.M23.restricted_certificate_sound
#print axioms JubileeV9.M23.hoeffding_eighth_sharp
#print axioms JubileeV9.M23.masked_kl_amplification_witness
#print axioms JubileeV9.M23.masked_kl_amplification_unbounded
#print axioms JubileeV9.M23.witness_restricted_certificate_amp
#print axioms JubileeV9.M23.witness_two_point_sandwich
#print axioms JubileeV9.M23.safety_cfg_disjoint_impossible
#print axioms JubileeV9.M23.hard_intersection_deadlock
#print axioms JubileeV9.M23.cfg_after_safety_jailbreak
#print axioms JubileeV9.M23.lexicographic_safety_cfg_resolution
#print axioms JubileeV9.M23.escape_hatch_deadlock_free
#print axioms JubileeV9.M23.lex_safety_dominance
#print axioms JubileeV9.M23.lex_perm_invariant
#print axioms JubileeV9.M23.lex_excise_snapback
#print axioms JubileeV9.M23.witness_safety_cfg_both_channels
#print axioms JubileeV9.M23.witness_forced_json_jailbreak_and_fix
#print axioms JubileeV9.M23.witness_lex_perm_and_snapback
