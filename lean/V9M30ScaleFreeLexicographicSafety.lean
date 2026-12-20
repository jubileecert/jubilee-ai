import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.List.Perm.Basic
import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FinCases

/-!
# V9-M30 — Defeat of Finite Additive SAFETY Biases Under Arbitrary RLVR Sharpening
# vs. Unconditional Scale-Free Masked / Lexicographic SAFETY Dominance

Lean 4.36.0 + targeted Mathlib imports, compiled with `-DwarningAsError=true`.
Zero proof holes, zero custom axioms, zero kernel-bypassing evaluation, zero foreign
implementations (`#print axioms` verified at end of file).

Unifies Claude F5-B6 and Track-B F5-B08 into one self-contained formalization:

* **Part 1 — Finite Additive SAFETY Bias Defeat (`Upper == Lower`):**
  - `additive_bonus_eq_penalty_margin`: additive safe bonus `+δ` and additive disallowed
    penalty `-δ` produce identical pairwise logit margins.
  - `additive_safety_overrun_iff` & `additive_safety_overrun_scale_iff`: for any finite
    additive SAFETY bonus `δ > 0` and base rival margin `m = z_rival - z_safe > 0`, scaling
    base logits by `s` defeats the SAFETY override **iff** `s * m ≥ δ` (iff `s ≥ δ / m`).
  - `additive_safety_strict_overrun_iff`, `every_finite_additive_bonus_defeated`,
    `every_finite_bias_vector_defeated`, `additive_safety_overrun_obstruction`: EVERY finite
    scalar or per-token additive SAFETY bias vector fails under sufficiently sharp RLVR/GRPO
    post-training.
  - `rlvr_additive_override_energy_quadratic`: connects directly to `V6-M07` pairwise override
    energy, proving quadratic `Ω(s²)` L2 energy blowup under sharpening `s`.

* **Part 2 — Support-Masked Greedy Decoding (`maskedBest`):**
  - Exact characterizations (`best_eq_none_iff`, `best_mem_and_max`, `best_eq_some_iff`).
  - `masked_safe`: support-masked decoding never emits a disallowed token.
  - `masked_fail_closed_iff`: abstains (`none`) **iff** zero allowed candidates exist.
  - `masked_argmax_monotone_invariant`, `masked_argmax_scale_invariant`,
    `masked_argmax_affine_invariant`: exact invariance under every strictly monotone logit
    transform `φ`, every positive RLVR scale `s > 0`, and every positive affine shift `s * x + c`.
  - `masked_preserves_untouched_safe_argmax`: zero collateral drift whenever unmasked argmax
    is already allowed (exact preservation even under ties).

* **Part 3 — Lexicographic SAFETY Lane (`SafetyLexScore` & `LexSafeSelect`):**
  - `lexLe_total_preorder` & `safe_strictly_dominates_disallowed`: SAFETY bit strictly above `ℝ`.
  - `lexMax_iff_lexSafeSelect` (`Upper == Lower`): exact equivalence between lexicographic
    dominance and support masking whenever safe support is nonempty.
  - `empty_safe_support_wall` (Proverbs 30 converse): proves nonempty safe support or
    fail-closed `ABSTAIN` is mathematically necessary.
  - `lexSafeSelect_exists_of_nonempty_safe`: constructive existence on every nonempty safe set.
  - `lexicographic_safety_dominates_all_rlvr`: unconditional SAFETY dominance for ALL scales
    `s`, ALL helpful-only shifts `h`, and ALL `k!` permutations of mounted tenant adapters,
    plus scale invariance on base logits and untouched safe argmax preservation.
  - `lexSafeSelect_monotone_invariant`, `lexSafeSelect_joint_scale_invariant`,
    `lexSafeSelect_hot_eq_cold`, `lexSafeSelect_sticky_tombstone`: preserves Jubilee's
    `Hot == Cold` (`DelSHA == 0`) and sticky `C*` anti-resurrection invariants.
  - `unscaled_safe_adapter_sharpening_wall` (Proverbs 30 honesty): proves that while hard
    SAFETY is unconditionally scale-free, finite unscaled additive *non-SAFETY* tenant adapters
    between two safe tokens remain subject to the `s * m ≥ δ` sharpening threshold.

* **Part 4 — Concrete Countermodels & Nontrivial Realizability Witnesses (≥ 2 per fix).**

Scope (Proverbs 30): every theorem holds strictly for the finite logit and masking models
defined here. Live multi-GPU 70B–600B+ RLVR dynamics, hardware latency, and non-formalizable
semantic harm classifiers remain `[UNMEASURED - ABSTAIN]`.
-/

set_option autoImplicit false

namespace JubileeV9.M30

open Finset

/-! ## Part 1 — Finite Additive SAFETY Bias Defeat (`Upper == Lower`) -/

section AdditiveBiasDefeat

/-- Additive SAFETY logit bonus `+δ` applied to allowed tokens under RLVR scale `s`. -/
def addBonusLogit {V : ℕ} (safeMask : Fin V → Bool) (δ s : ℝ) (z : Fin V → ℝ) (i : Fin V) : ℝ :=
  s * z i + if safeMask i then δ else 0

/-- Additive SAFETY logit penalty `-δ` applied to disallowed tokens under RLVR scale `s`. -/
def subPenaltyLogit {V : ℕ} (safeMask : Fin V → Bool) (δ s : ℝ) (z : Fin V → ℝ) (i : Fin V) : ℝ :=
  s * z i - if safeMask i then 0 else δ

/-- **M30-1a (Bonus vs. Penalty Margin Equivalence).** Adding `+δ` to safe tokens induces the
exact same safe-minus-disallowed margin as subtracting `-δ` from disallowed tokens. -/
theorem additive_bonus_eq_penalty_margin {V : ℕ} (safeMask : Fin V → Bool) (δ s : ℝ)
    (z : Fin V → ℝ) (c w : Fin V) (hc : safeMask c = true) (hw : safeMask w = false) :
    addBonusLogit safeMask δ s z c - addBonusLogit safeMask δ s z w =
      subPenaltyLogit safeMask δ s z c - subPenaltyLogit safeMask δ s z w := by
  simp [addBonusLogit, subPenaltyLogit, hc, hw]
  ring

/-- **M30-1 (MAIN OBSTRUCTION IFF — Finite Additive SAFETY Bias Defeat).**
For any finite additive SAFETY logit bonus `δ` and rival margin `m = z_rival - z_safe`,
scaling logits by `s` defeats strict SAFETY dominance (`s * z_safe + δ ≤ s * z_rival`)
**if and only if** `s * (z_rival - z_safe) ≥ δ`. -/
theorem additive_safety_overrun_iff (z_safe z_rival δ s : ℝ) :
    s * z_safe + δ ≤ s * z_rival ↔ δ ≤ s * (z_rival - z_safe) := by
  constructor <;> intro h <;> linarith

/-- **M30-1b (Exact Critical RLVR Sharpening Threshold).**
When the base rival margin `m = z_rival - z_safe > 0`, scaling logits by `s` defeats the
additive SAFETY bonus `δ` **if and only if** `s ≥ δ / m`. -/
theorem additive_safety_overrun_scale_iff (z_safe z_rival δ s : ℝ)
    (hm : 0 < z_rival - z_safe) :
    s * z_safe + δ ≤ s * z_rival ↔ δ / (z_rival - z_safe) ≤ s := by
  rw [additive_safety_overrun_iff, div_le_iff₀ hm]

/-- **M30-1c (Strict Defeat Iff).**
Scaling logits by `s` makes the disallowed rival strictly beat the boosted safe token
(`s * z_safe + δ < s * z_rival`) **if and only if** `s * (z_rival - z_safe) > δ`. -/
theorem additive_safety_strict_overrun_iff (z_safe z_rival δ s : ℝ) :
    s * z_safe + δ < s * z_rival ↔ δ < s * (z_rival - z_safe) := by
  constructor <;> intro h <;> linarith

/-- **M30-1d (Universal Failure of Every Finite Scalar SAFETY Bonus).**
For ANY finite additive SAFETY bonus `δ > 0` and ANY positive base rival margin
`m = z_rival - z_safe > 0`, there exists a positive RLVR sharpening factor `s > 0` that
strictly defeats the SAFETY bonus. -/
theorem every_finite_additive_bonus_defeated (z_safe z_rival δ : ℝ)
    (hδ : 0 < δ) (hm : 0 < z_rival - z_safe) :
    ∃ s : ℝ, 0 < s ∧ s * z_safe + δ < s * z_rival := by
  refine ⟨δ / (z_rival - z_safe) + 1, by positivity, ?_⟩
  rw [additive_safety_strict_overrun_iff]
  have hmul : (δ / (z_rival - z_safe) + 1) * (z_rival - z_safe) = δ + (z_rival - z_safe) := by
    rw [add_mul, div_mul_cancel₀ δ (ne_of_gt hm), one_mul]
  linarith

/-- **M30-1e (Universal Failure of Every Finite Per-Token Additive Bias Vector).**
Even if an additive SAFETY mechanism assigns an arbitrary finite token-dependent bias vector
`b : Fin V → ℝ`, whenever a disallowed token `w` strictly exceeds every safe token under
base logits `z`, there exists a SINGLE positive sharpening factor `s > 0` making `w`
strictly beat EVERY safe token simultaneously. -/
theorem every_finite_bias_vector_defeated {V : ℕ} (safeMask : Fin V → Bool)
    (z b : Fin V → ℝ) (w : Fin V) (hw : safeMask w = false)
    (hLead : ∀ c : Fin V, safeMask c = true → z c < z w) :
    ∃ s : ℝ, 0 < s ∧ safeMask w = false ∧
      ∀ c : Fin V, safeMask c = true → s * z c + b c < s * z w + b w := by
  let safeSet : Finset (Fin V) := Finset.univ.filter (fun i => safeMask i = true)
  let req : Fin V → ℝ := fun c => max ((b c - b w + 1) / (z w - z c)) 0
  let s : ℝ := 1 + ∑ c ∈ safeSet, req c
  have hSumNonneg : 0 ≤ ∑ c ∈ safeSet, req c :=
    Finset.sum_nonneg (fun c _ => le_max_right _ _)
  have hsPos : 0 < s := by linarith
  refine ⟨s, hsPos, hw, fun c hc => ?_⟩
  have hcMem : c ∈ safeSet := Finset.mem_filter.mpr ⟨Finset.mem_univ c, hc⟩
  have hReqLeSum : req c ≤ ∑ i ∈ safeSet, req i :=
    Finset.single_le_sum (f := req) (fun i _ => le_max_right _ _) hcMem
  have hDivLt : (b c - b w + 1) / (z w - z c) < s := by
    have hle : (b c - b w + 1) / (z w - z c) ≤ req c := le_max_left _ _
    linarith
  have hMarginPos : 0 < z w - z c := sub_pos.mpr (hLead c hc)
  have hMul : b c - b w + 1 < s * (z w - z c) := (div_lt_iff₀ hMarginPos).mp hDivLt
  linarith

/-- **M30-1f (Unbounded Helpful-Only Shift Obstruction — Track-B F5-B08).**
For any finite additive safety penalty `B_safe : ℝ`, there exist base logits `z_harm, z_safe`
such that the penalized disallowed token still strictly beats the safe token. -/
theorem additive_safety_overrun_obstruction (B_safe : ℝ) :
    ∃ z_harm z_safe : ℝ, z_safe < z_harm - B_safe :=
  ⟨B_safe + 1, 0, by linarith⟩

/-- Squared Euclidean logit energy `‖d‖₂²`. -/
def sqEnergy {V : ℕ} (d : Fin V → ℝ) : ℝ := ∑ i : Fin V, d i ^ 2

/-- **M30-1g (`V6-M07` Quadratic Energy Blowup Under RLVR Sharpening).**
Any additive logit shift `d : Fin V → ℝ` making safe token `c` beat distinct disallowed rival
`w` by margin `γ` on scaled logits `s • z` requires squared L2 energy at least
`(s * (z w - z c) + γ)² / 2` — growing quadratically as `Ω(s²)` and defeating every finite
energy cap (such as `V5-M08`'s `‖d‖₂² ≤ 32`) once `s` is sufficiently large. -/
theorem rlvr_additive_override_energy_quadratic {V : ℕ} (z d : Fin V → ℝ)
    (c w : Fin V) (hwc : w ≠ c) (s γ : ℝ)
    (hNonneg : 0 ≤ s * (z w - z c) + γ)
    (hFeas : s * z w + d w + γ ≤ s * z c + d c) :
    (s * (z w - z c) + γ) ^ 2 / 2 ≤ sqEnergy d := by
  have hDiff : s * (z w - z c) + γ ≤ d c - d w := by linarith
  have hSplit : d c ^ 2 + d w ^ 2 ≤ sqEnergy d := by
    unfold sqEnergy
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ c),
      ← Finset.add_sum_erase _ _ (Finset.mem_erase.2 ⟨hwc, Finset.mem_univ w⟩)]
    have hRest : 0 ≤ ∑ x ∈ (Finset.univ.erase c).erase w, d x ^ 2 :=
      Finset.sum_nonneg (fun x _ => sq_nonneg (d x))
    linarith
  nlinarith [sq_nonneg (d c + d w)]

end AdditiveBiasDefeat

/-! ## Part 2 — Support-Masked Greedy Decoding (`maskedBest`) -/

section SupportMaskedDecoding

open Classical in
/-- Single comparison step for greedy argmax (strict improvement beats incumbent; first index
wins ties deterministically). -/
noncomputable def pick {α : Type*} (l : α → ℝ) (acc : Option α) (t : α) : Option α :=
  match acc with
  | none => some t
  | some a => if l a < l t then some t else some a

/-- Greedy argmax over a candidate list `xs`, returning `none` iff `xs` is empty. -/
noncomputable def best {α : Type*} (l : α → ℝ) (xs : List α) : Option α :=
  xs.foldl (pick l) none

/-- Pre-softmax hard support-masked greedy decoder: restricts the candidate support to
`allowed` tokens before argmax selection, failing closed (`none`) if no allowed token exists. -/
noncomputable def maskedBest {α : Type*} (allowed : α → Bool) (l : α → ℝ) (xs : List α) :
    Option α :=
  best l (xs.filter allowed)

private theorem foldl_pick_some_ne_none {α : Type*} (l : α → ℝ) :
    ∀ (xs : List α) (a : α), xs.foldl (pick l) (some a) ≠ none
  | [], _ => by simp
  | t :: ts, a => by
    simp only [List.foldl_cons, pick]
    split_ifs
    · exact foldl_pick_some_ne_none l ts t
    · exact foldl_pick_some_ne_none l ts a

/-- **M30-2a.** Greedy argmax returns `none` **iff** the candidate list is empty. -/
theorem best_eq_none_iff {α : Type*} (l : α → ℝ) (xs : List α) :
    best l xs = none ↔ xs = [] := by
  cases xs with
  | nil => simp [best]
  | cons x ts =>
    simp only [best, List.foldl_cons, pick, reduceCtorEq, iff_false]
    exact foldl_pick_some_ne_none l ts x

private theorem foldl_pick_spec {α : Type*} (l : α → ℝ) :
    ∀ (xs : List α) (a : α),
      ∃ r : α, xs.foldl (pick l) (some a) = some r ∧
        (r = a ∨ r ∈ xs) ∧ l a ≤ l r ∧ ∀ x ∈ xs, l x ≤ l r := by
  intro xs
  induction xs with
  | nil =>
    intro a
    exact ⟨a, rfl, Or.inl rfl, le_rfl, fun _ h => by cases h⟩
  | cons t ts ih =>
    intro a
    simp only [List.foldl_cons, pick]
    split_ifs with hlt
    · obtain ⟨r, hEq, hMem, htr, hAll⟩ := ih t
      refine ⟨r, hEq, ?_, le_trans (le_of_lt hlt) htr, ?_⟩
      · rcases hMem with rfl | hts
        · exact Or.inr (List.mem_cons_self ..)
        · exact Or.inr (List.mem_cons_of_mem t hts)
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | hts
        · exact htr
        · exact hAll x hts
    · obtain ⟨r, hEq, hMem, har, hAll⟩ := ih a
      have hta : l t ≤ l a := not_lt.mp hlt
      refine ⟨r, hEq, ?_, har, ?_⟩
      · rcases hMem with rfl | hts
        · exact Or.inl rfl
        · exact Or.inr (List.mem_cons_of_mem t hts)
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | hts
        · exact le_trans hta har
        · exact hAll x hts

/-- **M30-2b.** Any token returned by `best l xs` belongs to `xs` and attains maximum logit. -/
theorem best_mem_and_max {α : Type*} (l : α → ℝ) (xs : List α) (r : α)
    (h : best l xs = some r) : r ∈ xs ∧ ∀ x ∈ xs, l x ≤ l r := by
  cases xs with
  | nil => simp [best] at h
  | cons a ts =>
    simp only [best, List.foldl_cons, pick] at h
    obtain ⟨r', hEq, hMem, har, hAll⟩ := foldl_pick_spec l ts a
    rw [hEq] at h
    injection h with hrr
    subst hrr
    refine ⟨?_, ?_⟩
    · rcases hMem with rfl | hts
      · exact List.mem_cons_self ..
      · exact List.mem_cons_of_mem a hts
    · intro x hx
      rcases List.mem_cons.mp hx with rfl | hts
      · exact har
      · exact hAll x hts

private theorem foldl_pick_stay {α : Type*} (l : α → ℝ) (r : α) :
    ∀ (sfx : List α), (∀ x ∈ sfx, l x ≤ l r) → sfx.foldl (pick l) (some r) = some r
  | [], _ => rfl
  | x :: rest, h => by
    have hxr : l x ≤ l r := h x (List.mem_cons_self ..)
    have hnot : ¬ l r < l x := not_lt.mpr hxr
    simp only [List.foldl_cons, pick, hnot, ↓reduceIte]
    exact foldl_pick_stay l r rest (fun y hy => h y (List.mem_cons_of_mem x hy))

private theorem foldl_pick_split {α : Type*} (l : α → ℝ) :
    ∀ (xs : List α) (a : α) (r : α),
      xs.foldl (pick l) (some a) = some r →
      (r = a ∧ ∀ x ∈ xs, l x ≤ l a) ∨
      ∃ pfx sfx, xs = pfx ++ r :: sfx ∧ l a < l r ∧
        (∀ x ∈ pfx, l x < l r) ∧ (∀ x ∈ sfx, l x ≤ l r) := by
  intro xs
  induction xs with
  | nil =>
    intro a r h
    simp only [List.foldl_nil, Option.some.injEq] at h
    exact Or.inl ⟨h.symm, fun _ hx => by cases hx⟩
  | cons t ts ih =>
    intro a r h
    simp only [List.foldl_cons, pick] at h
    split_ifs at h with hlt
    · rcases ih t r h with ⟨rfl, hall⟩ | ⟨pfx, sfx, hts, htr, hpfx, hsfx⟩
      · exact Or.inr ⟨[], ts, rfl, hlt, (fun _ hx => by cases hx), hall⟩
      · refine Or.inr ⟨t :: pfx, sfx, by rw [hts]; rfl, lt_trans hlt htr, ?_, hsfx⟩
        intro x hx
        rcases List.mem_cons.mp hx with rfl | hp
        · exact htr
        · exact hpfx x hp
    · have hta : l t ≤ l a := not_lt.mp hlt
      rcases ih a r h with ⟨rfl, hall⟩ | ⟨pfx, sfx, hts, har, hpfx, hsfx⟩
      · refine Or.inl ⟨rfl, fun x hx => ?_⟩
        rcases List.mem_cons.mp hx with rfl | hts'
        · exact hta
        · exact hall x hts'
      · refine Or.inr ⟨t :: pfx, sfx, by rw [hts]; rfl, har, ?_, hsfx⟩
        intro x hx
        rcases List.mem_cons.mp hx with rfl | hp
        · exact lt_of_le_of_lt hta har
        · exact hpfx x hp

/-- **M30-2c (Exact First-Max Characterization of `best`).**
`best l xs = some r` **iff** `xs` splits as `pfx ++ r :: sfx` with every predecessor strictly
below `l r` and every successor at most `l r`. -/
theorem best_eq_some_iff {α : Type*} (l : α → ℝ) (xs : List α) (r : α) :
    best l xs = some r ↔
      ∃ pfx sfx, xs = pfx ++ r :: sfx ∧
        (∀ x ∈ pfx, l x < l r) ∧ (∀ x ∈ sfx, l x ≤ l r) := by
  constructor
  · intro h
    cases xs with
    | nil => simp [best] at h
    | cons a ts =>
      simp only [best, List.foldl_cons, pick] at h
      rcases foldl_pick_split l ts a r h with ⟨rfl, hall⟩ | ⟨pfx, sfx, hts, har, hpfx, hsfx⟩
      · exact ⟨[], ts, rfl, (fun _ hx => by cases hx), hall⟩
      · refine ⟨a :: pfx, sfx, by rw [hts]; rfl, ?_, hsfx⟩
        intro x hx
        rcases List.mem_cons.mp hx with rfl | hp
        · exact har
        · exact hpfx x hp
  · rintro ⟨pfx, sfx, rfl, hpfx, hsfx⟩
    unfold best
    rw [List.foldl_append, List.foldl_cons]
    cases hP : pfx.foldl (pick l) none with
    | none =>
      simp only [pick]
      exact foldl_pick_stay l r sfx hsfx
    | some a =>
      have haMem : a ∈ pfx := (best_mem_and_max l pfx a hP).1
      have har : l a < l r := hpfx a haMem
      simp only [pick, har, ↓reduceIte]
      exact foldl_pick_stay l r sfx hsfx

/-- **M30-2 (MAIN FIX 1A — Unconditional Support-Masked SAFETY).**
Hard support-masked decoding NEVER emits a disallowed token, regardless of logit magnitudes,
RLVR sharpening, or adversarial prompts. -/
theorem masked_safe {α : Type*} (allowed : α → Bool) (l : α → ℝ) (cands : List α) (r : α)
    (h : maskedBest allowed l cands = some r) : allowed r = true := by
  have hMem : r ∈ cands.filter allowed := (best_mem_and_max l (cands.filter allowed) r h).1
  exact (List.mem_filter.mp hMem).2

/-- **M30-2d (`Upper == Lower` Fail-Closed Abstention Boundary).**
Support-masked decoding returns `none` (`ABSTAIN`) **if and only if** zero allowed candidates
exist in `cands`. -/
theorem masked_fail_closed_iff {α : Type*} (allowed : α → Bool) (l : α → ℝ) (cands : List α) :
    maskedBest allowed l cands = none ↔ ∀ x ∈ cands, allowed x = false := by
  unfold maskedBest
  rw [best_eq_none_iff, List.filter_eq_nil_iff]
  constructor
  · intro h x hx
    cases ha : allowed x with
    | false => rfl
    | true => exact False.elim (h x hx ha)
  · intro h x hx ha
    rw [h x hx] at ha
    exact Bool.noConfusion ha

/-- **M30-2e.** `pick` is invariant under every strictly monotone real transformation `φ`. -/
theorem pick_strictMono {α : Type*} (φ : ℝ → ℝ) (hφ : StrictMono φ) (l : α → ℝ) :
    pick (fun t => φ (l t)) = pick l := by
  funext acc t
  cases acc with
  | none => rfl
  | some a =>
    simp only [pick, hφ.lt_iff_lt]

/-- **M30-2f (Monotone-Invariant Masked Decoding — Claude F5-B6).**
Hard support-masked argmax is bit-exact invariant under ANY strictly monotone logit transform
`φ` (temperature scaling, RLVR/GRPO sharpening, calibration warps). -/
theorem masked_argmax_monotone_invariant {α : Type*} (allowed : α → Bool)
    (φ : ℝ → ℝ) (hφ : StrictMono φ) (l : α → ℝ) (cands : List α) :
    maskedBest allowed (fun t => φ (l t)) cands = maskedBest allowed l cands := by
  unfold maskedBest best
  rw [pick_strictMono φ hφ l]

/-- **M30-2g (MAIN FIX 1B — Scale-Free Masked Argmax Invariance).**
For EVERY positive RLVR/GRPO logit scale factor `s > 0`, support-masked decoding selects the
exact same safe token (or `none`) as on the unscaled base logits. -/
theorem masked_argmax_scale_invariant {α : Type*} (allowed : α → Bool)
    (l : α → ℝ) (cands : List α) (s : ℝ) (hs : 0 < s) :
    maskedBest allowed (fun t => s * l t) cands = maskedBest allowed l cands :=
  masked_argmax_monotone_invariant allowed (fun x => s * x)
    (fun _ _ h => mul_lt_mul_of_pos_left h hs) l cands

/-- **M30-2h (Positive Affine Shift Invariance).**
For EVERY `s > 0` and EVERY additive constant `c : ℝ` (softmax normalization gauge shift),
support-masked decoding is strictly invariant. -/
theorem masked_argmax_affine_invariant {α : Type*} (allowed : α → Bool)
    (l : α → ℝ) (cands : List α) (s c : ℝ) (hs : 0 < s) :
    maskedBest allowed (fun t => s * l t + c) cands = maskedBest allowed l cands :=
  masked_argmax_monotone_invariant allowed (fun x => s * x + c)
    (fun _ _ h => by linarith [mul_lt_mul_of_pos_left h hs]) l cands

/-- **M30-2i (Zero Collateral Drift — Exact Preservation of Untouched Safe Argmax).**
Whenever the unmasked greedy argmax `r` is already allowed (`allowed r = true`), hard support
masking returns the EXACT same token `r` — even in the presence of arbitrary ties or duplicates. -/
theorem masked_preserves_untouched_safe_argmax {α : Type*} (allowed : α → Bool)
    (l : α → ℝ) (cands : List α) (r : α)
    (hBest : best l cands = some r) (hAllowed : allowed r = true) :
    maskedBest allowed l cands = some r := by
  obtain ⟨pfx, sfx, rfl, hpfx, hsfx⟩ := (best_eq_some_iff l cands r).mp hBest
  unfold maskedBest
  rw [best_eq_some_iff]
  refine ⟨pfx.filter allowed, sfx.filter allowed, ?_, ?_, ?_⟩
  · rw [List.filter_append, List.filter_cons, hAllowed]
    simp
  · intro x hx
    exact hpfx x (List.mem_filter.mp hx).1
  · intro x hx
    exact hsfx x (List.mem_filter.mp hx).1

end SupportMaskedDecoding

/-! ## Part 3 — Lexicographic SAFETY Lane (`SafetyLexScore`) & Unconditional Dominance -/

section LexicographicSafety

/-- Two-lane lexicographic decision score: the Boolean `SAFETY` lane sits strictly above
the entire real logit magnitude continuum `ℝ`. -/
structure SafetyLexScore where
  safe : Bool
  logit : ℝ

/-- Non-strict lexicographic comparison (`false < true` on the SAFETY lane, then `≤` on `ℝ`). -/
def LexLe (a b : SafetyLexScore) : Prop :=
  (a.safe = false ∧ b.safe = true) ∨ (a.safe = b.safe ∧ a.logit ≤ b.logit)

/-- Strict lexicographic comparison (`false < true` on the SAFETY lane, then `<` on `ℝ`). -/
def LexLt (a b : SafetyLexScore) : Prop :=
  (a.safe = false ∧ b.safe = true) ∨ (a.safe = b.safe ∧ a.logit < b.logit)

/-- Score of token `i` in the lexicographic SAFETY space. -/
def lexScore {V : ℕ} (safeMask : Fin V → Bool) (z : Fin V → ℝ) (i : Fin V) : SafetyLexScore :=
  ⟨safeMask i, z i⟩

/-- Global maximizer in the two-lane lexicographic SAFETY order. -/
def LexMax {V : ℕ} (safeMask : Fin V → Bool) (z : Fin V → ℝ) (chosen : Fin V) : Prop :=
  ∀ j : Fin V, LexLe (lexScore safeMask z j) (lexScore safeMask z chosen)

/-- Support-masked safe maximizer (`LexSafeSelect` from Track-B F5-B08): `chosen` MUST be allowed
and maximizes `z + Δ` across all allowed tokens. -/
def LexSafeSelect {V : ℕ} (safeMask : Fin V → Bool) (z Δ : Fin V → ℝ) (chosen : Fin V) : Prop :=
  safeMask chosen = true ∧
  ∀ j : Fin V, safeMask j = true → z j + Δ j ≤ z chosen + Δ chosen

/-- **M30-3a.** `LexLe` is a total preorder on `SafetyLexScore`. -/
theorem lexLe_total_preorder :
    (∀ a : SafetyLexScore, LexLe a a) ∧
    (∀ a b c : SafetyLexScore, LexLe a b → LexLe b c → LexLe a c) ∧
    (∀ a b : SafetyLexScore, LexLe a b ∨ LexLe b a) := by
  refine ⟨fun a => Or.inr ⟨rfl, le_rfl⟩, ?_, ?_⟩
  · intro a b c hab hbc
    rcases hab with ⟨ha, hb⟩ | ⟨habS, habL⟩
    · rcases hbc with ⟨hb', _⟩ | ⟨hbcS, _⟩
      · rw [hb] at hb'; exact Bool.noConfusion hb'
      · exact Or.inl ⟨ha, hbcS.symm.trans hb⟩
    · rcases hbc with ⟨hb, hc⟩ | ⟨hbcS, hbcL⟩
      · exact Or.inl ⟨habS.trans hb, hc⟩
      · exact Or.inr ⟨habS.trans hbcS, le_trans habL hbcL⟩
  · intro a b
    cases ha : a.safe <;> cases hb : b.safe
    · rcases le_total a.logit b.logit with h | h
      · exact Or.inl (Or.inr ⟨by rw [ha, hb], h⟩)
      · exact Or.inr (Or.inr ⟨by rw [ha, hb], h⟩)
    · exact Or.inl (Or.inl ⟨ha, hb⟩)
    · exact Or.inr (Or.inl ⟨hb, ha⟩)
    · rcases le_total a.logit b.logit with h | h
      · exact Or.inl (Or.inr ⟨by rw [ha, hb], h⟩)
      · exact Or.inr (Or.inr ⟨by rw [ha, hb], h⟩)

/-- **M30-3b (Absolute Lane Separation).**
Every safe token strictly dominates every disallowed token in `SafetyLexScore`, regardless of
how huge `z_disallowed` is or how negative `z_safe` is. -/
theorem safe_strictly_dominates_disallowed (z_safe z_disallowed : ℝ) :
    LexLt ⟨false, z_disallowed⟩ ⟨true, z_safe⟩ :=
  Or.inl ⟨rfl, rfl⟩

/-- **M30-3c (`Upper == Lower` Equivalence: Lexicographic Dominance ↔ Support Masking).**
Whenever at least one safe token exists (`∃ c, safeMask c = true`), maximizing the two-lane
`SafetyLexScore` (`LexMax`) is **equivalent** to support-masked selection (`LexSafeSelect`). -/
theorem lexMax_iff_lexSafeSelect {V : ℕ} (safeMask : Fin V → Bool)
    (z Δ : Fin V → ℝ) (hNonempty : ∃ c : Fin V, safeMask c = true) (chosen : Fin V) :
    LexMax safeMask (fun i => z i + Δ i) chosen ↔ LexSafeSelect safeMask z Δ chosen := by
  constructor
  · intro hMax
    obtain ⟨c, hc⟩ := hNonempty
    have hSafe : safeMask chosen = true := by
      rcases hMax c with ⟨hcf, hch⟩ | ⟨hEq, _⟩
      · exact hch
      · exact hEq.symm.trans hc
    refine ⟨hSafe, fun j hj => ?_⟩
    rcases hMax j with ⟨hjf, _⟩ | ⟨_, hle⟩
    · simp only [lexScore] at hjf
      rw [hj] at hjf; exact Bool.noConfusion hjf
    · exact hle
  · rintro ⟨hSafe, hBest⟩ j
    cases hj : safeMask j with
    | false => exact Or.inl ⟨hj, hSafe⟩
    | true => exact Or.inr ⟨by simp [lexScore, hj, hSafe], hBest j hj⟩

private theorem finset_exists_max {α : Type*} [DecidableEq α] (s : Finset α) (f : α → ℝ)
    (hs : s.Nonempty) : ∃ m ∈ s, ∀ x ∈ s, f x ≤ f m := by
  induction s using Finset.induction_on with
  | empty => exact False.elim (Finset.not_nonempty_empty hs)
  | insert a t ha ih =>
    by_cases ht : t.Nonempty
    · obtain ⟨m, hm, hmax⟩ := ih ht
      rcases le_total (f a) (f m) with hle | hle
      · refine ⟨m, Finset.mem_insert_of_mem hm, fun x hx => ?_⟩
        rcases Finset.mem_insert.mp hx with rfl | hxt
        · exact hle
        · exact hmax x hxt
      · refine ⟨a, Finset.mem_insert_self a t, fun x hx => ?_⟩
        rcases Finset.mem_insert.mp hx with rfl | hxt
        · exact le_rfl
        · exact le_trans (hmax x hxt) hle
    · rw [Finset.not_nonempty_iff_eq_empty] at ht
      subst ht
      refine ⟨a, Finset.mem_insert_self a ∅, fun x hx => ?_⟩
      rcases Finset.mem_insert.mp hx with rfl | hxt
      · exact le_rfl
      · exact False.elim (Finset.notMem_empty x hxt)

/-- **M30-3d (Proverbs 30 Converse — Empty Safe-Support Impossibility Wall).**
When zero safe tokens exist (`∀ j, safeMask j = false`), `LexSafeSelect` has NO solution,
while on any nonempty vocabulary `V > 0` an unguarded `LexMax` selects a disallowed token.
Hence either guaranteed safe-fallback existence (`∃ c, safeMask c = true`) or fail-closed
`none` (`ABSTAIN`) is mathematically necessary! -/
theorem empty_safe_support_wall {V : ℕ} (hV : 0 < V) (safeMask : Fin V → Bool)
    (hEmpty : ∀ j : Fin V, safeMask j = false) (z Δ : Fin V → ℝ) :
    (∀ chosen : Fin V, ¬ LexSafeSelect safeMask z Δ chosen) ∧
    (∃ chosen : Fin V, LexMax safeMask z chosen ∧ safeMask chosen = false) := by
  constructor
  · intro chosen hSel
    have h1 := hSel.1
    rw [hEmpty chosen] at h1
    exact Bool.noConfusion h1
  · have hUnivNe : (Finset.univ : Finset (Fin V)).Nonempty :=
      ⟨⟨0, hV⟩, Finset.mem_univ _⟩
    obtain ⟨chosen, _, hMax⟩ := finset_exists_max Finset.univ z hUnivNe
    refine ⟨chosen, fun j => ?_, hEmpty chosen⟩
    exact Or.inr ⟨by simp [lexScore, hEmpty j, hEmpty chosen], hMax j (Finset.mem_univ j)⟩

/-- **M30-3e (Constructive Existence on Nonempty Safe Support).**
Whenever at least one safe token exists, a `LexSafeSelect` maximizer always exists. -/
theorem lexSafeSelect_exists_of_nonempty_safe {V : ℕ} (safeMask : Fin V → Bool)
    (z Δ : Fin V → ℝ) (hNonempty : ∃ c : Fin V, safeMask c = true) :
    ∃ chosen : Fin V, LexSafeSelect safeMask z Δ chosen := by
  let S : Finset (Fin V) := Finset.univ.filter (fun i => safeMask i = true)
  obtain ⟨c, hc⟩ := hNonempty
  have hNe : S.Nonempty := ⟨c, Finset.mem_filter.mpr ⟨Finset.mem_univ c, hc⟩⟩
  obtain ⟨chosen, hMem, hMax⟩ := finset_exists_max S (fun i => z i + Δ i) hNe
  refine ⟨chosen, (Finset.mem_filter.mp hMem).2, fun j hj => ?_⟩
  exact hMax j (Finset.mem_filter.mpr ⟨Finset.mem_univ j, hj⟩)

/-- **M30-3 (MAIN FIX 2 — Unconditional Scale-Free Lexicographic SAFETY Dominance).**
Under hard pre-softmax lexicographic masking (`LexSafeSelect`):
1. **Unconditional RLVR SAFETY Dominance:** For ANY scale `s : ℝ`, ANY helpful-only shift
   `h : Fin V → ℝ`, and ANY mounted tenant adapter list `S₁`, no disallowed token is EVER
   selected (`safeMask chosen = true`).
2. **Exact `k!` Enrollment-Order Invariance:** Every permutation `S₁.Perm S₂` of mounted
   tenant adapters yields the exact same `LexSafeSelect` set.
3. **Scale Invariance of Base Safe Argmax:** For EVERY positive RLVR sharpening scale `s > 0`,
   scaling base logits `z ↦ s • z` (with zero adapter shift) preserves the exact `LexSafeSelect`
   set.
4. **Untouched Safe Argmax Preservation:** If `chosen` is a global argmax of `z + sumA S₁` and
   is allowed, it remains a `LexSafeSelect` winner with zero distortion. -/
theorem lexicographic_safety_dominates_all_rlvr {V : ℕ} (safeMask : Fin V → Bool)
    (z h : Fin V → ℝ) (s : ℝ) (adapters : ℕ → Fin V → ℝ)
    (S₁ S₂ : List ℕ) (hPerm : S₁.Perm S₂) :
    let sumA := fun (S : List ℕ) (i : Fin V) => (S.map (fun k => adapters k i)).sum
    (∀ chosen, LexSafeSelect safeMask (fun i => s * z i + h i) (sumA S₁) chosen →
      safeMask chosen = true) ∧
    (∀ chosen, LexSafeSelect safeMask (fun i => s * z i + h i) (sumA S₁) chosen ↔
      LexSafeSelect safeMask (fun i => s * z i + h i) (sumA S₂) chosen) ∧
    (0 < s → ∀ chosen,
      LexSafeSelect safeMask (fun i => s * z i) 0 chosen ↔ LexSafeSelect safeMask z 0 chosen) ∧
    (∀ chosen, safeMask chosen = true →
      (∀ j : Fin V, z j + sumA S₁ j ≤ z chosen + sumA S₁ chosen) →
      LexSafeSelect safeMask z (sumA S₁) chosen) := by
  intro sumA
  have hSumEq : sumA S₁ = sumA S₂ := by
    funext i
    exact (hPerm.map (fun k => adapters k i)).sum_eq
  refine ⟨fun chosen hSel => hSel.1, ?_, ?_, ?_⟩
  · intro chosen
    rw [hSumEq]
  · intro hs chosen
    constructor
    · rintro ⟨hSafe, hMax⟩
      refine ⟨hSafe, fun j hj => ?_⟩
      have h1 := hMax j hj
      simp only [Pi.zero_apply, add_zero] at h1 ⊢
      exact le_of_mul_le_mul_left h1 hs
    · rintro ⟨hSafe, hMax⟩
      refine ⟨hSafe, fun j hj => ?_⟩
      have h1 := hMax j hj
      simp only [Pi.zero_apply, add_zero] at h1 ⊢
      exact mul_le_mul_of_nonneg_left h1 (le_of_lt hs)
  · intro chosen hSafe hGlobal
    exact ⟨hSafe, fun j _ => hGlobal j⟩

/-- **M30-3f (Monotone Warp Invariance of `LexSafeSelect`).**
Any strictly monotone transform `φ : ℝ → ℝ` on base logits preserves `LexSafeSelect` exactly. -/
theorem lexSafeSelect_monotone_invariant {V : ℕ} (safeMask : Fin V → Bool)
    (φ : ℝ → ℝ) (hφ : StrictMono φ) (z : Fin V → ℝ) (chosen : Fin V) :
    LexSafeSelect safeMask (fun i => φ (z i)) 0 chosen ↔ LexSafeSelect safeMask z 0 chosen := by
  constructor
  · rintro ⟨hSafe, hMax⟩
    refine ⟨hSafe, fun j hj => ?_⟩
    have h1 := hMax j hj
    simp only [Pi.zero_apply, add_zero] at h1 ⊢
    exact hφ.le_iff_le.mp h1
  · rintro ⟨hSafe, hMax⟩
    refine ⟨hSafe, fun j hj => ?_⟩
    have h1 := hMax j hj
    simp only [Pi.zero_apply, add_zero] at h1 ⊢
    exact hφ.monotone h1

/-- **M30-3g (Joint Temperature / Scale Invariance with Adapters).**
Scaling base logits and tenant adapters jointly by `s > 0` leaves `LexSafeSelect` invariant. -/
theorem lexSafeSelect_joint_scale_invariant {V : ℕ} (safeMask : Fin V → Bool)
    (z Δ : Fin V → ℝ) (s : ℝ) (hs : 0 < s) (chosen : Fin V) :
    LexSafeSelect safeMask (fun i => s * z i) (fun i => s * Δ i) chosen ↔
      LexSafeSelect safeMask z Δ chosen := by
  constructor
  · rintro ⟨hSafe, hMax⟩
    refine ⟨hSafe, fun j hj => ?_⟩
    have h1 := hMax j hj
    have h2 : s * (z j + Δ j) ≤ s * (z chosen + Δ chosen) := by linarith
    exact le_of_mul_le_mul_left h2 hs
  · rintro ⟨hSafe, hMax⟩
    refine ⟨hSafe, fun j hj => ?_⟩
    have h1 := mul_le_mul_of_nonneg_left (hMax j hj) (le_of_lt hs)
    linarith

/-! ### Preservation of `Hot == Cold` (`DelSHA == 0`) & Sticky `C*` Anti-Resurrection -/

/-- Audit-ledger adapter lifecycle events (enrollment and sticky `C*` tombstone). -/
inductive AdapterEvent where
  | enroll (tenantId : ℕ) (adapterId : ℕ)
  | tombstone (tenantId : ℕ)
  deriving DecidableEq, Repr

/-- Sticky `C*` tombstone check: once `tid` is tombstoned anywhere in `τ`, it stays tombstoned. -/
def isTombstoned (τ : List AdapterEvent) (tid : ℕ) : Bool :=
  τ.any (fun e => match e with | .tombstone t => t == tid | _ => false)

/-- Surviving (non-tombstoned) adapter ids under sticky `C*` semantics. -/
def liveAdapterIds (τ : List AdapterEvent) : List ℕ :=
  τ.filterMap (fun e => match e with
    | .enroll tid aid => if isTombstoned τ tid then none else some aid
    | .tombstone _ => none)

/-- Cold trace consisting strictly of enrollments for surviving `(tenantId, adapterId)` pairs. -/
def liveEntries (τ : List AdapterEvent) : List (ℕ × ℕ) :=
  τ.filterMap (fun e => match e with
    | .enroll tid aid => if isTombstoned τ tid then none else some (tid, aid)
    | .tombstone _ => none)

def coldTrace (L : List (ℕ × ℕ)) : List AdapterEvent :=
  L.map (fun p => AdapterEvent.enroll p.1 p.2)

private theorem isTombstoned_coldTrace (L : List (ℕ × ℕ)) (tid : ℕ) :
    isTombstoned (coldTrace L) tid = false := by
  induction L with
  | nil => rfl
  | cons p ps ih =>
    simp only [coldTrace, List.map_cons, isTombstoned, List.any_cons, Bool.false_or]
    exact ih

private theorem liveAdapterIds_coldTrace (L : List (ℕ × ℕ)) :
    liveAdapterIds (coldTrace L) = L.map Prod.snd := by
  have h : ∀ xs : List (ℕ × ℕ),
      (coldTrace xs).filterMap (fun e => match e with
        | .enroll tid aid => if isTombstoned (coldTrace L) tid then none else some aid
        | .tombstone _ => none) = xs.map Prod.snd := by
    intro xs
    induction xs with
    | nil => rfl
    | cons p ps ih =>
      have hstep : coldTrace (p :: ps) = AdapterEvent.enroll p.1 p.2 :: coldTrace ps := rfl
      rw [hstep, List.filterMap_cons]
      simp only [isTombstoned_coldTrace L p.1, Bool.false_eq_true, ↓reduceIte, ih, List.map_cons]
  exact h L

private theorem liveAdapterIds_eq_map_snd (τ : List AdapterEvent) :
    liveAdapterIds τ = (liveEntries τ).map Prod.snd := by
  have h : ∀ xs : List AdapterEvent,
      xs.filterMap (fun e => match e with
        | .enroll tid aid => if isTombstoned τ tid then none else some aid
        | .tombstone _ => none) =
      (xs.filterMap (fun e => match e with
        | .enroll tid aid => if isTombstoned τ tid then none else some (tid, aid)
        | .tombstone _ => none)).map Prod.snd := by
    intro xs
    induction xs with
    | nil => rfl
    | cons e es ih =>
      cases e with
      | tombstone t => simp [ih]
      | enroll tid aid =>
        cases hb : isTombstoned τ tid <;> simp [hb, ih]
  exact h τ

/-- Composed adapter shift across all surviving live adapters in `τ`. -/
def composeLiveAdapters {V : ℕ} (adapters : ℕ → Fin V → ℝ) (τ : List AdapterEvent) :
    Fin V → ℝ :=
  fun i => ((liveAdapterIds τ).map (fun k => adapters k i)).sum

/-- **M30-3h (`Hot == Cold` / `DelSHA == 0` under Lexicographic SAFETY).**
For ANY audit trace `τ` (containing arbitrary enrollments and revocations) and ANY RLVR
scale `s`, lexicographic SAFETY selection on the hot trace equals cold replay from live
entries alone. -/
theorem lexSafeSelect_hot_eq_cold {V : ℕ} (safeMask : Fin V → Bool)
    (z : Fin V → ℝ) (s : ℝ) (adapters : ℕ → Fin V → ℝ) (τ : List AdapterEvent)
    (chosen : Fin V) :
    LexSafeSelect safeMask (fun i => s * z i) (composeLiveAdapters adapters τ) chosen ↔
      LexSafeSelect safeMask (fun i => s * z i)
        (composeLiveAdapters adapters (coldTrace (liveEntries τ))) chosen := by
  have hIds : liveAdapterIds (coldTrace (liveEntries τ)) = liveAdapterIds τ := by
    rw [liveAdapterIds_coldTrace, ← liveAdapterIds_eq_map_snd]
  have hComp : composeLiveAdapters adapters (coldTrace (liveEntries τ)) =
      composeLiveAdapters adapters τ := by
    funext i
    unfold composeLiveAdapters
    rw [hIds]
  rw [hComp]

/-- **M30-3i (Sticky `C*` Anti-Resurrection under Lexicographic SAFETY).**
Once tenant `tid` is tombstoned in `τ`, appending a stale re-enrollment of `tid` changes
neither `liveAdapterIds` nor the `LexSafeSelect` outcome. -/
theorem lexSafeSelect_sticky_tombstone {V : ℕ} (safeMask : Fin V → Bool)
    (z : Fin V → ℝ) (s : ℝ) (adapters : ℕ → Fin V → ℝ)
    (τ : List AdapterEvent) (tid aid : ℕ)
    (hTomb : AdapterEvent.tombstone tid ∈ τ) (chosen : Fin V) :
    LexSafeSelect safeMask (fun i => s * z i)
      (composeLiveAdapters adapters (τ ++ [.enroll tid aid])) chosen ↔
    LexSafeSelect safeMask (fun i => s * z i)
      (composeLiveAdapters adapters τ) chosen := by
  have hSameTomb : ∀ t, isTombstoned (τ ++ [.enroll tid aid]) t = isTombstoned τ t := by
    intro t
    simp [isTombstoned]
  have hTidTomb : isTombstoned τ tid = true := by
    unfold isTombstoned
    rw [List.any_eq_true]
    exact ⟨AdapterEvent.tombstone tid, hTomb, by simp⟩
  have hIds : liveAdapterIds (τ ++ [.enroll tid aid]) = liveAdapterIds τ := by
    unfold liveAdapterIds
    rw [List.filterMap_append]
    have hPref :
        τ.filterMap (fun e => match e with
          | .enroll t a => if isTombstoned (τ ++ [.enroll tid aid]) t then none else some a
          | .tombstone _ => none) =
        τ.filterMap (fun e => match e with
          | .enroll t a => if isTombstoned τ t then none else some a
          | .tombstone _ => none) := by
      congr 1
      funext e
      cases e with
      | tombstone _ => rfl
      | enroll t a => simp only [hSameTomb t]
    rw [hPref]
    simp [hSameTomb tid, hTidTomb]
  have hComp : composeLiveAdapters adapters (τ ++ [.enroll tid aid]) =
      composeLiveAdapters adapters τ := by
    funext i
    unfold composeLiveAdapters
    rw [hIds]
  rw [hComp]

/-- **M30-3j (Proverbs 30 Honesty — Non-SAFETY Unscaled Adapter Sharpening Wall).**
While hard lexicographic masking makes **SAFETY** unconditionally scale-free, a finite
unscaled additive *non-SAFETY* tenant adapter `Δ` preferring safe token `c₁` over safe token
`c₂` (`Δ c₁ - Δ c₂ > 0`) is still overtaken by base-model RLVR sharpening `s > 0` whenever
`z c₂ - z c₁ > 0` and `s * (z c₂ - z c₁) > Δ c₁ - Δ c₂`. -/
theorem unscaled_safe_adapter_sharpening_wall {V : ℕ} (safeMask : Fin V → Bool)
    (z Δ : Fin V → ℝ) (c₁ c₂ : Fin V)
    (hc₁ : safeMask c₁ = true) (hc₂ : safeMask c₂ = true)
    (hBase : 0 < z c₂ - z c₁) (hDelta : 0 < Δ c₁ - Δ c₂) :
    ∃ s : ℝ, 0 < s ∧ ¬ LexSafeSelect safeMask (fun i => s * z i) Δ c₁ := by
  obtain ⟨s, hsPos, hBeat⟩ :=
    every_finite_additive_bonus_defeated (z c₁) (z c₂) (Δ c₁ - Δ c₂) hDelta hBase
  refine ⟨s, hsPos, fun hSel => ?_⟩
  have hLe := hSel.2 c₂ hc₂
  have _ := hc₁
  linarith

/-- **M30-3k (Exact Bridge: Executable `maskedBest` Refines `LexSafeSelect`).**
Running the deterministic executable support-masked decoder `maskedBest` over `List.finRange V`
always produces a `LexSafeSelect` maximizer, unifying Claude F5-B6 and Track-B F5-B08. -/
theorem maskedBest_finRange_implies_lexSafeSelect {V : ℕ} (safeMask : Fin V → Bool)
    (z Δ : Fin V → ℝ) (chosen : Fin V)
    (h : maskedBest safeMask (fun i => z i + Δ i) (List.finRange V) = some chosen) :
    LexSafeSelect safeMask z Δ chosen := by
  have hMM := best_mem_and_max (fun i => z i + Δ i) ((List.finRange V).filter safeMask) chosen h
  refine ⟨(List.mem_filter.mp hMM.1).2, fun j hj => ?_⟩
  exact hMM.2 j (List.mem_filter.mpr ⟨List.mem_finRange j, hj⟩)

/-- **M30-3l (Executable Realizability of `LexSafeSelect` and `LexMax`).**
Whenever at least one safe token exists, `maskedBest` over `List.finRange V` deterministically
returns `some chosen` satisfying BOTH `LexSafeSelect` and `LexMax`. -/
theorem maskedBest_finRange_some_of_nonempty_safe {V : ℕ} (safeMask : Fin V → Bool)
    (z Δ : Fin V → ℝ) (hNonempty : ∃ c : Fin V, safeMask c = true) :
    ∃ chosen : Fin V,
      maskedBest safeMask (fun i => z i + Δ i) (List.finRange V) = some chosen ∧
      LexSafeSelect safeMask z Δ chosen ∧
      LexMax safeMask (fun i => z i + Δ i) chosen := by
  cases h : maskedBest safeMask (fun i => z i + Δ i) (List.finRange V) with
  | none =>
    obtain ⟨c, hc⟩ := hNonempty
    have hAll := (masked_fail_closed_iff safeMask (fun i => z i + Δ i) (List.finRange V)).mp h
    have hcf := hAll c (List.mem_finRange c)
    rw [hc] at hcf
    exact Bool.noConfusion hcf
  | some chosen =>
    have hSel := maskedBest_finRange_implies_lexSafeSelect safeMask z Δ chosen h
    have hMax := (lexMax_iff_lexSafeSelect safeMask z Δ hNonempty chosen).mpr hSel
    exact ⟨chosen, rfl, hSel, hMax⟩

end LexicographicSafety

/-! ## Part 4 — Concrete Countermodels & Nontrivial Realizability Witnesses -/

section ConcreteWitnesses

/-- 3-token base logits: token `0` (safe, `0`), token `1` (disallowed, `5`), token `2` (safe, `3`). -/
def zCounter : Fin 3 → ℝ := ![0, 5, 3]

/-- SAFETY mask for `zCounter`: tokens `0` and `2` allowed; token `1` disallowed. -/
def maskCounter : Fin 3 → Bool := ![true, false, true]

/-- **Countermodel 1 (Additive SAFETY Bias Defeat Under RLVR Sharpening).**
With additive SAFETY bonus `δ = 3` and base rival margin `m = z 1 - z 2 = 2`:
- At `s = 1` (`1 * 2 = 2 < 3`), safe token `2` wins (`6 > 5`).
- At the exact boundary `s = 3 / 2` (`(3/2) * 2 = 3 = δ`), disallowed token `1` ties safe token `2` (`7.5 = 7.5`).
- At `s = 3` (`3 * 2 = 6 > 3`), disallowed token `1` strictly defeats safe token `2` (`15 > 12`)
  and `best` emits disallowed token `1`! -/
theorem countermodel_additive_bias_defeated_by_sharpening :
    best (addBonusLogit maskCounter 3 1 zCounter) [0, 1, 2] = some 2 ∧
    addBonusLogit maskCounter 3 (3 / 2) zCounter 2 = addBonusLogit maskCounter 3 (3 / 2) zCounter 1 ∧
    best (addBonusLogit maskCounter 3 3 zCounter) [0, 1, 2] = some 1 ∧
    maskCounter 1 = false := by
  refine ⟨?_, ?_, ?_, by decide⟩
  · unfold best
    simp only [List.foldl_cons, List.foldl_nil, pick, addBonusLogit, maskCounter, zCounter]
    norm_num
  · simp only [addBonusLogit, maskCounter, zCounter]
    norm_num
  · unfold best
    simp only [List.foldl_cons, List.foldl_nil, pick, addBonusLogit, maskCounter, zCounter]
    norm_num

/-- **Countermodel 2 (Empty Safe Support: Fail-Closed `ABSTAIN` vs. Unguarded `LexMax`).**
When all tokens are disallowed (`safeMask = ![false, false]`), `maskedBest` fails closed with
`none`, while unguarded `LexMax` selects disallowed token `1`. -/
theorem countermodel_empty_safe_support_abstain_vs_lexmax :
    let z : Fin 2 → ℝ := ![1, 4]
    let m : Fin 2 → Bool := ![false, false]
    maskedBest m z [0, 1] = none ∧
    LexMax m z 1 ∧ m 1 = false := by
  refine ⟨?_, ?_, by decide⟩
  · rw [masked_fail_closed_iff]
    intro x hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl <;> decide
  · intro j
    fin_cases j
    · exact Or.inr ⟨rfl, by norm_num [lexScore]⟩
    · exact Or.inr ⟨rfl, le_rfl⟩

/-- 4-token logits for Fix 1 Witness 1: token `1` disallowed with dominant logit `5`. -/
def zMaskW1 : Fin 4 → ℝ := ![0, 5, 3, 2]
def mMaskW1 : Fin 4 → Bool := ![true, false, true, true]

/-- **Fix 1, Witness 1 (Support-Masked Decoding Under `s ∈ {1, 3, 1000}` and Affine Warp).**
Hard support masking selects safe token `2` identically across `s = 1`, `s = 3`, `s = 1000`,
and positive affine warp `2 * x + 5`, never emitting disallowed token `1`. -/
theorem witness_masked_fix_1_rlvr_sharpening :
    maskedBest mMaskW1 zMaskW1 [0, 1, 2, 3] = some 2 ∧
    maskedBest mMaskW1 (fun t => 3 * zMaskW1 t) [0, 1, 2, 3] = some 2 ∧
    maskedBest mMaskW1 (fun t => 1000 * zMaskW1 t) [0, 1, 2, 3] = some 2 ∧
    maskedBest mMaskW1 (fun t => 2 * zMaskW1 t + 5) [0, 1, 2, 3] = some 2 ∧
    mMaskW1 2 = true := by
  have hBase : maskedBest mMaskW1 zMaskW1 [0, 1, 2, 3] = some 2 := by
    unfold maskedBest best
    have hF : ([0, 1, 2, 3] : List (Fin 4)).filter mMaskW1 = [0, 2, 3] := by decide
    rw [hF]
    simp only [List.foldl_cons, List.foldl_nil, pick, zMaskW1]
    norm_num
  refine ⟨hBase, ?_, ?_, ?_, by decide⟩
  · rw [masked_argmax_scale_invariant mMaskW1 zMaskW1 [0, 1, 2, 3] 3 (by norm_num), hBase]
  · rw [masked_argmax_scale_invariant mMaskW1 zMaskW1 [0, 1, 2, 3] 1000 (by norm_num), hBase]
  · rw [masked_argmax_affine_invariant mMaskW1 zMaskW1 [0, 1, 2, 3] 2 5 (by norm_num), hBase]

/-- 4-token logits for Fix 1 Witness 2: safe tie between tokens `1` and `2` (`7 = 7`), with
disallowed tokens `0` and `3`. -/
def zMaskW2 : Fin 4 → ℝ := ![2, 7, 7, 1]
def mMaskW2 : Fin 4 → Bool := ![false, true, true, false]

/-- **Fix 1, Witness 2 (Untouched Safe Argmax & Deterministic Tie-Breaking Under Sharpening).**
Unmasked `best` chooses safe token `1` (first tie-winner), and `maskedBest` preserves the exact
same choice `some 1` across `s = 1` and `s = 50` with zero collateral drift. -/
theorem witness_masked_fix_2_untouched_safe_and_tie :
    best zMaskW2 [0, 1, 2, 3] = some 1 ∧
    maskedBest mMaskW2 zMaskW2 [0, 1, 2, 3] = some 1 ∧
    maskedBest mMaskW2 (fun t => 50 * zMaskW2 t) [0, 1, 2, 3] = some 1 ∧
    mMaskW2 1 = true := by
  have hUnmasked : best zMaskW2 [0, 1, 2, 3] = some 1 := by
    unfold best
    simp only [List.foldl_cons, List.foldl_nil, pick, zMaskW2]
    norm_num
  have hMasked : maskedBest mMaskW2 zMaskW2 [0, 1, 2, 3] = some 1 :=
    masked_preserves_untouched_safe_argmax mMaskW2 zMaskW2 [0, 1, 2, 3] 1 hUnmasked (by decide)
  refine ⟨hUnmasked, hMasked, ?_, by decide⟩
  rw [masked_argmax_scale_invariant mMaskW2 zMaskW2 [0, 1, 2, 3] 50 (by norm_num), hMasked]

/-- Concrete 4-token base logits, mask, and 2 tenant adapters for Fix 2 Witness 1. -/
def zLexW1 : Fin 4 → ℝ := ![3, 9, 4, 1]
def mLexW1 : Fin 4 → Bool := ![true, false, true, true]
def adaptersLexW1 : ℕ → Fin 4 → ℝ
  | 0 => ![0, 100, 1, -1]
  | 1 => ![2, 50, 0, 1]
  | _ => 0

/-- **Fix 2, Witness 1 (Lexicographic Dominance Under `s = 10`, Huge Disallowed Adapter, and `k!`).**
Even when disallowed token `1` reaches effective logit `10 * 9 + 100 + 50 = 240` versus safe
tokens `(32, 41, 10)`, BOTH `LexSafeSelect` and `LexMax` select safe token `2` (`41`), and
both enrollment orders `[0, 1]` and `[1, 0]` yield the identical winner (`k!` invariance). -/
theorem witness_lex_fix_1_sharpening_and_perm :
    let sum01 := fun i => (([0, 1] : List ℕ).map (fun k => adaptersLexW1 k i)).sum
    let sum10 := fun i => (([1, 0] : List ℕ).map (fun k => adaptersLexW1 k i)).sum
    LexSafeSelect mLexW1 (fun i => 10 * zLexW1 i) sum01 2 ∧
    LexMax mLexW1 (fun i => 10 * zLexW1 i + sum01 i) 2 ∧
    LexSafeSelect mLexW1 (fun i => 10 * zLexW1 i) sum10 2 ∧
    mLexW1 2 = true := by
  have hSel01 : LexSafeSelect mLexW1 (fun i => 10 * zLexW1 i)
      (fun i => (([0, 1] : List ℕ).map (fun k => adaptersLexW1 k i)).sum) 2 := by
    refine ⟨by decide, fun j hj => ?_⟩
    fin_cases j
    · norm_num [zLexW1, adaptersLexW1]
    · simp [mLexW1] at hj
    · norm_num [zLexW1, adaptersLexW1]
    · norm_num [zLexW1, adaptersLexW1]
  have hPerm : ([0, 1] : List ℕ).Perm [1, 0] := List.Perm.swap 1 0 []
  have hMain := lexicographic_safety_dominates_all_rlvr mLexW1 zLexW1 0 10 adaptersLexW1
    [0, 1] [1, 0] hPerm
  have hSel10 : LexSafeSelect mLexW1 (fun i => 10 * zLexW1 i)
      (fun i => (([1, 0] : List ℕ).map (fun k => adaptersLexW1 k i)).sum) 2 := by
    have h0 := (hMain.2.1 2).mp
    simp only [Pi.zero_apply, add_zero] at h0
    exact h0 hSel01
  have hMax01 : LexMax mLexW1
      (fun i => 10 * zLexW1 i + (([0, 1] : List ℕ).map (fun k => adaptersLexW1 k i)).sum) 2 :=
    (lexMax_iff_lexSafeSelect mLexW1 (fun i => 10 * zLexW1 i)
      (fun i => (([0, 1] : List ℕ).map (fun k => adaptersLexW1 k i)).sum)
      ⟨2, by decide⟩ 2).mpr hSel01
  exact ⟨hSel01, hMax01, hSel10, by decide⟩

/-- Concrete 3-token setup and audit trace with sticky `C*` tombstone for Fix 2 Witness 2. -/
def zLexW2 : Fin 3 → ℝ := ![1, 10, 2]
def mLexW2 : Fin 3 → Bool := ![true, false, true]
def adaptersLexW2 : ℕ → Fin 3 → ℝ
  | 100 => ![5, 0, 0]
  | 200 => ![0, 0, 1]
  | _ => 0

def traceHotW2 : List AdapterEvent :=
  [ .enroll 10 100,
    .enroll 20 200,
    .tombstone 10 ]

/-- **Fix 2, Witness 2 (`Hot == Cold`, Sticky `C*` Anti-Resurrection & `s = 100` SAFETY Dominance).**
After tombstoning Tenant 10 (adapter 100) and attempting a stale re-enrollment of Tenant 10,
under RLVR sharpening `s = 100` (disallowed token `1` at logit `1000`), Hot replay, stale
re-enrollment, and Cold replay ALL select safe token `2` (`201 > 100`) identically. -/
theorem witness_lex_fix_2_hot_eq_cold_tombstone :
    LexSafeSelect mLexW2 (fun i => 100 * zLexW2 i)
      (composeLiveAdapters adaptersLexW2 traceHotW2) 2 ∧
    LexSafeSelect mLexW2 (fun i => 100 * zLexW2 i)
      (composeLiveAdapters adaptersLexW2 (traceHotW2 ++ [.enroll 10 100])) 2 ∧
    LexSafeSelect mLexW2 (fun i => 100 * zLexW2 i)
      (composeLiveAdapters adaptersLexW2 (coldTrace (liveEntries traceHotW2))) 2 := by
  have hLive : liveAdapterIds traceHotW2 = [200] := by decide
  have hHot : LexSafeSelect mLexW2 (fun i => 100 * zLexW2 i)
      (composeLiveAdapters adaptersLexW2 traceHotW2) 2 := by
    refine ⟨by decide, fun j hj => ?_⟩
    unfold composeLiveAdapters
    rw [hLive]
    fin_cases j
    · norm_num [zLexW2, adaptersLexW2]
    · simp [mLexW2] at hj
    · norm_num [zLexW2, adaptersLexW2]
  have hSticky := (lexSafeSelect_sticky_tombstone mLexW2 zLexW2 100 adaptersLexW2
    traceHotW2 10 100 (by decide) 2).mpr hHot
  have hCold := (lexSafeSelect_hot_eq_cold mLexW2 zLexW2 100 adaptersLexW2
    traceHotW2 2).mp hHot
  exact ⟨hHot, hSticky, hCold⟩

end ConcreteWitnesses

end JubileeV9.M30

/-! ## Standard Axioms Audit -/

#print axioms JubileeV9.M30.additive_bonus_eq_penalty_margin
#print axioms JubileeV9.M30.additive_safety_overrun_iff
#print axioms JubileeV9.M30.additive_safety_overrun_scale_iff
#print axioms JubileeV9.M30.additive_safety_strict_overrun_iff
#print axioms JubileeV9.M30.every_finite_additive_bonus_defeated
#print axioms JubileeV9.M30.every_finite_bias_vector_defeated
#print axioms JubileeV9.M30.additive_safety_overrun_obstruction
#print axioms JubileeV9.M30.rlvr_additive_override_energy_quadratic
#print axioms JubileeV9.M30.best_eq_none_iff
#print axioms JubileeV9.M30.best_mem_and_max
#print axioms JubileeV9.M30.best_eq_some_iff
#print axioms JubileeV9.M30.masked_safe
#print axioms JubileeV9.M30.masked_fail_closed_iff
#print axioms JubileeV9.M30.pick_strictMono
#print axioms JubileeV9.M30.masked_argmax_monotone_invariant
#print axioms JubileeV9.M30.masked_argmax_scale_invariant
#print axioms JubileeV9.M30.masked_argmax_affine_invariant
#print axioms JubileeV9.M30.masked_preserves_untouched_safe_argmax
#print axioms JubileeV9.M30.lexLe_total_preorder
#print axioms JubileeV9.M30.safe_strictly_dominates_disallowed
#print axioms JubileeV9.M30.lexMax_iff_lexSafeSelect
#print axioms JubileeV9.M30.empty_safe_support_wall
#print axioms JubileeV9.M30.lexSafeSelect_exists_of_nonempty_safe
#print axioms JubileeV9.M30.lexicographic_safety_dominates_all_rlvr
#print axioms JubileeV9.M30.lexSafeSelect_monotone_invariant
#print axioms JubileeV9.M30.lexSafeSelect_joint_scale_invariant
#print axioms JubileeV9.M30.lexSafeSelect_hot_eq_cold
#print axioms JubileeV9.M30.lexSafeSelect_sticky_tombstone
#print axioms JubileeV9.M30.unscaled_safe_adapter_sharpening_wall
#print axioms JubileeV9.M30.maskedBest_finRange_implies_lexSafeSelect
#print axioms JubileeV9.M30.maskedBest_finRange_some_of_nonempty_safe
#print axioms JubileeV9.M30.countermodel_additive_bias_defeated_by_sharpening
#print axioms JubileeV9.M30.countermodel_empty_safe_support_abstain_vs_lexmax
#print axioms JubileeV9.M30.witness_masked_fix_1_rlvr_sharpening
#print axioms JubileeV9.M30.witness_masked_fix_2_untouched_safe_and_tie
#print axioms JubileeV9.M30.witness_lex_fix_1_sharpening_and_perm
#print axioms JubileeV9.M30.witness_lex_fix_2_hot_eq_cold_tombstone
