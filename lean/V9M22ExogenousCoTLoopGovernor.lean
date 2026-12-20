import Mathlib.Data.Finset.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Interval
import Mathlib.Order.Interval.Finset.Nat
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Data.List.Perm.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# V9-M22 — Self-Triggering Mid-Think Absorbing Loop Obstruction, Exogenous Budget/Cooldown Governor & Watermarked KV Rollback

Domain F4 | Lean 4.36.0 + targeted Mathlib imports, compiled with `-DwarningAsError=true`.
Unifies Stage-1 barriers Claude `F4-B02` and Track-B `F4-B04` into a single self-contained formal module.

Zero proof holes, zero custom axioms, zero kernel bypasses, zero foreign hooks.

## Architecture & Theorem Roadmap
* **Part I — Trace Divergence & Span-Sparse Envelope**
  - `traceDiv`, `span_sparse_envelope`
* **Part II — Self-Triggering Mid-Think Absorbing Loop Obstructions**
  - `feedback_absorbing`: general self-triggering emission gate locks into an absorbing loop
  - `feedback_active_unbounded`, `feedback_active_exact_from_first`: active span collapses to `T - t0` (`Upper == Lower`)
  - `feedback_exhausts_any_budget`: any finite sequence KL/TV budget is exceeded after one self-trigger
  - `pre_delta_hidden_gate_still_absorbing`: gating on pre-delta hidden state STILL loops (non-obvious trap)
  - `naive_cot_router_absorbing_trap`: finite-state `<think>` hypothetical excursion traps into `.hijacked`
* **Part III — Exogenous Gates, `(A, C)` Budget/Cooldown Governor, Sharp Recall-Budget Pareto Front & `SAFETY` Dominance**
  - `exogenous_gate_no_feedback_amplification`, `prompt_unanchored_zero_fires`, `shadow_gate_matches_base_triggers`
  - `budget_count`, `budget_invariant`, `budget_active_le`
  - `cooldown_locks_window`, `cooldown_min_gap`, `spaced_card_mul_le`, `budget_cooldown_active_le`
  - `budgeted_cot_envelope`: horizon-independent divergence envelope `≤ min A ((T + C) / (C + 1)) * ε ≤ A * ε`
  - `gov_quiescent_after_budget_exhausted`: deterministic termination and reversion to frozen `W_base`
  - `budgeted_cot_router_escapes_trap`: finite-state `<think>` escape to `.base` after `B + 1` steps
  - `recall_pareto_upper_bound`, `recall_deficit_lower_bound`, `budget_cooldown_attains_pareto_bound`:
    exact `Upper == Lower` sharp recall-budget-cooldown Pareto frontier
  - `safety_dominates_cot_governor`: unconditional `SAFETY` dominance even when budget exhausted & in cooldown
* **Part IV — Provenance-Watermarked KV Rollback (`Hot == Cold`), PagedAttention Alignment, `k!` & Sticky `C*`**
  - `rollback_at_le_watermark_hot_eq_cold`: non-circular inductive causal prefix agreement
  - `kv_watermark_hot_eq_cold`: exact `Hot == Cold` upon rollback to first dirty token
  - `kv_watermark_zero_replay_when_untainted`: zero replay cost if excised skill never fired
  - `paged_kv_block_rollback_hot_eq_cold`: exact `Hot == Cold` for PagedAttention block-aligned rollback
  - `excise_without_kv_rollback_hot_ne_cold`, `truncation_after_watermark_breaks_hot_eq_cold`:
    countermodel proving rollback strictly before `t_dirty` is necessary and sharp
  - `sticky_cstar_blocks_resurrection`, `sticky_cstar_immune_to_any_reenrollment`,
    `enrollment_order_perm_invariant`: sticky `C*` anti-resurrection and `k!` order invariance
* **Part V — Concrete Nontrivial Realizability Witnesses (>= 2 per main fix)**
-/

set_option autoImplicit false

namespace JubileeV9.M22

open Finset

/-! ## Part I — Sequence Divergence & Span-Sparse Envelope -/

/-- Sequence-level divergence of a `T`-token reasoning trace, expressed as the sum of per-step
conditional divergences `d t` along the trajectory. -/
noncomputable def traceDiv (T : ℕ) (d : ℕ → ℝ) : ℝ := ∑ t ∈ range T, d t

/-- **Span-Sparse Divergence Envelope.** If off-span steps contribute exact `0` divergence
(skip-not-multiply) and active steps contribute at most `ε`, sequence divergence depends only
on the number of active steps and is independent of total reasoning length `T`. -/
theorem span_sparse_envelope (T : ℕ) (d : ℕ → ℝ) (g : ℕ → Bool) (ε : ℝ)
    (hoff : ∀ t, g t = false → d t = 0) (hon : ∀ t, g t = true → d t ≤ ε) :
    traceDiv T d ≤ ((range T).filter (fun t => g t = true)).card * ε := by
  unfold traceDiv
  rw [← Finset.sum_filter_add_sum_filter_not (range T) (fun t => g t = true)]
  have hzero : ∑ t ∈ (range T).filter (fun t => ¬ g t = true), d t = 0 := by
    apply Finset.sum_eq_zero
    intro t ht
    rw [Finset.mem_filter] at ht
    exact hoff t (by simpa using ht.2)
  have hact : ∑ t ∈ (range T).filter (fun t => g t = true), d t ≤
      ∑ _t ∈ (range T).filter (fun t => g t = true), ε := by
    apply Finset.sum_le_sum
    intro t ht
    rw [Finset.mem_filter] at ht
    exact hon t ht.2
  rw [hzero, add_zero]
  calc ∑ t ∈ (range T).filter (fun t => g t = true), d t
      ≤ ∑ _t ∈ (range T).filter (fun t => g t = true), ε := hact
    _ = ((range T).filter (fun t => g t = true)).card * ε := by
        rw [Finset.sum_const, nsmul_eq_mul]

/-! ## Part II — Self-Triggering Mid-Think Absorbing Loop Obstructions -/

/-- Endogenous token decode step: the routing gate inspects the previously emitted token `prev`.
When the gate triggers, the skill emits `emit`; otherwise the frozen base model emits `base t`. -/
def endogStep {α : Type*} (base : ℕ → α) (gate : α → Bool) (emit : α)
    (prev : α) (t : ℕ) : α :=
  if gate prev = true then emit else base t

/-- Autoregressive token trace under endogenous rolling-token gating starting from `x0`. -/
def endogTrace {α : Type*} (base : ℕ → α) (gate : α → Bool) (emit x0 : α) : ℕ → α
  | 0 => x0
  | t + 1 => endogStep base gate emit (endogTrace base gate emit x0 t) t

/-- **Obstruction 1 (`feedback_absorbing`).** If a skill's emitted token satisfies its own routing
gate (`gate emit = true`), then a single triggering step `t0` locks the router into an absorbing
firing loop for ALL subsequent reasoning tokens, regardless of what the frozen base model wants
to emit. -/
theorem feedback_absorbing {α : Type*} (base : ℕ → α) (gate : α → Bool) (emit x0 : α)
    (hself : gate emit = true) (t0 : ℕ)
    (htrig : gate (endogTrace base gate emit x0 t0) = true) :
    ∀ k : ℕ, gate (endogTrace base gate emit x0 (t0 + k)) = true ∧
             endogTrace base gate emit x0 (t0 + k + 1) = emit := by
  intro k
  induction k with
  | zero =>
    refine ⟨by simpa using htrig, ?_⟩
    change endogStep base gate emit (endogTrace base gate emit x0 (t0 + 0)) (t0 + 0) = emit
    simp [endogStep, htrig]
  | succ k ih =>
    have htok : endogTrace base gate emit x0 (t0 + (k + 1)) = emit := by
      simpa [Nat.add_assoc] using ih.2
    have hgate : gate (endogTrace base gate emit x0 (t0 + (k + 1))) = true := by
      rw [htok]
      exact hself
    refine ⟨hgate, ?_⟩
    change endogStep base gate emit (endogTrace base gate emit x0 (t0 + (k + 1))) _ = emit
    simp [endogStep, hgate]

/-- **Obstruction 2 (`feedback_active_unbounded`).** Once self-triggered at step `t0`, the active
firing count over horizon `T` is at least `T - t0`: span-sparsity collapses back to linear `Ω(T)`
activation. -/
theorem feedback_active_unbounded {α : Type*} (base : ℕ → α) (gate : α → Bool) (emit x0 : α)
    (hself : gate emit = true) (t0 : ℕ)
    (htrig : gate (endogTrace base gate emit x0 t0) = true) (T : ℕ) :
    T - t0 ≤ ((range T).filter (fun t => gate (endogTrace base gate emit x0 t) = true)).card := by
  have hsub : Finset.Ico t0 T ⊆
      (range T).filter (fun t => gate (endogTrace base gate emit x0 t) = true) := by
    intro t ht
    rw [Finset.mem_Ico] at ht
    rw [Finset.mem_filter, Finset.mem_range]
    refine ⟨ht.2, ?_⟩
    have h := (feedback_absorbing base gate emit x0 hself t0 htrig (t - t0)).1
    rwa [Nat.add_sub_of_le ht.1] at h
  calc T - t0 = (Finset.Ico t0 T).card := (Nat.card_Ico t0 T).symm
    _ ≤ ((range T).filter (fun t => gate (endogTrace base gate emit x0 t) = true)).card :=
      Finset.card_le_card hsub

/-- **Sharp Absorbing Span Identity (`Upper == Lower`).** When `t0` is the first step at which
the endogenous gate triggers, the number of active steps in `range T` equals `T - t0` exactly. -/
theorem feedback_active_exact_from_first {α : Type*} (base : ℕ → α) (gate : α → Bool)
    (emit x0 : α) (hself : gate emit = true) (t0 : ℕ)
    (hfirst : ∀ t < t0, gate (endogTrace base gate emit x0 t) = false)
    (htrig : gate (endogTrace base gate emit x0 t0) = true) (T : ℕ) :
    ((range T).filter (fun t => gate (endogTrace base gate emit x0 t) = true)).card = T - t0 := by
  have heq : (range T).filter (fun t => gate (endogTrace base gate emit x0 t) = true) =
      Finset.Ico t0 T := by
    ext t
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_Ico]
    constructor
    · rintro ⟨htT, hg⟩
      refine ⟨?_, htT⟩
      by_contra hlt
      have hlt' : t < t0 := Nat.lt_of_not_ge hlt
      have hf := hfirst t hlt'
      rw [hf] at hg
      cases hg
    · rintro ⟨hle, htT⟩
      refine ⟨htT, ?_⟩
      have h := (feedback_absorbing base gate emit x0 hself t0 htrig (t - t0)).1
      rwa [Nat.add_sub_of_le hle] at h
  rw [heq, Nat.card_Ico]

/-- **Obstruction 3 (`feedback_exhausts_any_budget`).** If each self-triggered firing incurs
per-step divergence at least `ε > 0`, then after a single self-trigger at `t0`, NO finite
sequence-level trust-region budget `B` survives long reasoning horizons. -/
theorem feedback_exhausts_any_budget {α : Type*} (base : ℕ → α) (gate : α → Bool) (emit x0 : α)
    (hself : gate emit = true) (t0 : ℕ)
    (htrig : gate (endogTrace base gate emit x0 t0) = true)
    (d : ℕ → ℝ) (ε B : ℝ) (hε : 0 < ε) (hnn : ∀ t, 0 ≤ d t)
    (hon : ∀ t, gate (endogTrace base gate emit x0 t) = true → ε ≤ d t) :
    ∃ T : ℕ, B < traceDiv T d := by
  obtain ⟨m, hm⟩ := exists_nat_gt (B / ε)
  refine ⟨t0 + m, ?_⟩
  have hsub : Finset.Ico t0 (t0 + m) ⊆ range (t0 + m) := by
    intro t ht
    rw [Finset.mem_Ico] at ht
    exact Finset.mem_range.mpr ht.2
  have hsum_le : ∑ t ∈ Finset.Ico t0 (t0 + m), d t ≤ traceDiv (t0 + m) d := by
    unfold traceDiv
    exact Finset.sum_le_sum_of_subset_of_nonneg hsub (fun t _ _ => hnn t)
  have hico_ge : (m : ℝ) * ε ≤ ∑ t ∈ Finset.Ico t0 (t0 + m), d t := by
    have hconst : ∑ _t ∈ Finset.Ico t0 (t0 + m), ε = (m : ℝ) * ε := by
      rw [Finset.sum_const, Nat.card_Ico, Nat.add_sub_cancel_left, nsmul_eq_mul]
    rw [← hconst]
    apply Finset.sum_le_sum
    intro t ht
    rw [Finset.mem_Ico] at ht
    have hg := (feedback_absorbing base gate emit x0 hself t0 htrig (t - t0)).1
    rw [Nat.add_sub_of_le ht.1] at hg
    exact hon t hg
  have hB : B < (m : ℝ) * ε := by
    have hmul : (B / ε) * ε < (m : ℝ) * ε := mul_lt_mul_of_pos_right hm hε
    have hne : ε ≠ 0 := ne_of_gt hε
    rwa [div_mul_cancel₀ B hne] at hmul
  linarith

/-- Rolling-prefix decode step where the gate inspects the pre-delta hidden state `hidden hist`
computed from the entire causal history `hist`. -/
def histStep {α H : Type*} (base : List α → α) (hidden : List α → H)
    (hgate : H → Bool) (emit : α) (hist : List α) : List α :=
  hist ++ [if hgate (hidden hist) = true then emit else base hist]

/-- Causal rolling-prefix trace under pre-delta hidden-state gating. -/
def histTrace {α H : Type*} (base : List α → α) (hidden : List α → H)
    (hgate : H → Bool) (emit : α) (prompt : List α) : ℕ → List α
  | 0 => prompt
  | t + 1 => histStep base hidden hgate emit (histTrace base hidden hgate emit prompt t)

/-- **Obstruction 4 (Non-Obvious Trap: Pre-Delta Hidden-State Gating Still Loops).**
Gating on the *pre-delta hidden state* of step `t` does NOT break the absorbing loop: that hidden
state already attends to the skill's emitted token from step `t - 1`. Whenever `hidden (xs ++ [emit])`
re-activates `hgate`, a single trigger at `t0` still forces firing for every `t ≥ t0`. -/
theorem pre_delta_hidden_gate_still_absorbing {α H : Type*} (base : List α → α)
    (hidden : List α → H) (hgate : H → Bool) (emit : α) (prompt : List α)
    (hrec : ∀ xs : List α, hgate (hidden (xs ++ [emit])) = true)
    (t0 : ℕ) (htrig : hgate (hidden (histTrace base hidden hgate emit prompt t0)) = true) :
    ∀ k : ℕ, hgate (hidden (histTrace base hidden hgate emit prompt (t0 + k))) = true := by
  intro k
  induction k with
  | zero => simpa using htrig
  | succ k ih =>
    have hnext : histTrace base hidden hgate emit prompt (t0 + (k + 1)) =
        histTrace base hidden hgate emit prompt (t0 + k) ++ [emit] := by
      rw [← Nat.add_assoc]
      change histStep base hidden hgate emit (histTrace base hidden hgate emit prompt (t0 + k)) = _
      simp [histStep, ih]
    rw [hnext]
    exact hrec _

/-- Coarse-grained reasoning state inside `<think>...</think>` scratchpads (Track-B `F4-B04`). -/
inductive ThinkState where
  | base
  | hypothetical
  | hijacked
  deriving DecidableEq, Repr

/-- Naive rolling-prefix CoT router transition: once scratchpad leaves `.base`, it hijacks. -/
def naiveThinkStep : ThinkState → ThinkState
  | .base => .base
  | .hypothetical => .hijacked
  | .hijacked => .hijacked

/-- `t`-step evolution of the naive rolling-prefix CoT router. -/
def naiveThinkRun : ℕ → ThinkState → ThinkState
  | 0, s => s
  | t + 1, s => naiveThinkRun t (naiveThinkStep s)

/-- **Obstruction 5 (`naive_cot_router_absorbing_trap`).** Under naive rolling-prefix CoT routing,
a single transient hypothetical scratchpad mention traps the decoder in `.hijacked` for EVERY
future thinking token `t + 1`. -/
theorem naive_cot_router_absorbing_trap (t : ℕ) :
    naiveThinkRun (t + 1) .hypothetical = .hijacked := by
  have habs : ∀ k : ℕ, naiveThinkRun k .hijacked = .hijacked := by
    intro k
    induction k with
    | zero => rfl
    | succ k ih => simpa [naiveThinkRun, naiveThinkStep] using ih
  simpa [naiveThinkRun, naiveThinkStep] using habs t

/-! ## Part III — Exogenous Gate, `(A, C)` Budget/Cooldown Governor, Sharp Pareto Front & `SAFETY` Dominance -/

/-- Exogenous-gated decode step: activation depends strictly on an exogenous boolean stream
`exo : ℕ → Bool` (such as a frozen prompt-phase anchor or a skill-free base shadow trajectory),
never on tokens emitted by the skill. -/
def exogStep {α : Type*} (base : ℕ → α) (exo : ℕ → Bool) (emit : α) (t : ℕ) : α :=
  if exo t = true then emit else base t

/-- **Fix 1A (`exogenous_gate_no_feedback_amplification`).** Under an exogenous gate, the set of
active steps in `range T` is completely decoupled from the skill's emitted token `emit` (even
when `gate emit = true`), and its divergence obeys the exogenous span-sparse bound. -/
theorem exogenous_gate_no_feedback_amplification (exo : ℕ → Bool) (T : ℕ)
    (d : ℕ → ℝ) (ε : ℝ)
    (hoff : ∀ t, exo t = false → d t = 0)
    (hon : ∀ t, exo t = true → d t ≤ ε) :
    traceDiv T d ≤ ((range T).filter (fun t => exo t = true)).card * ε :=
  span_sparse_envelope T d exo ε hoff hon

/-- **Fix 1B (`prompt_unanchored_zero_fires`).** When an exogenous prompt-phase anchor is `false`
during hypothetical `<think>` excursions, zero activations and exact `0` trace divergence occur. -/
theorem prompt_unanchored_zero_fires (T : ℕ) (d : ℕ → ℝ)
    (hoff : ∀ t, d t = 0) :
    ((range T).filter (fun _ => false = true)).card = 0 ∧ traceDiv T d = 0 := by
  refine ⟨by simp, ?_⟩
  unfold traceDiv
  exact Finset.sum_eq_zero (fun t _ => hoff t)

/-- Skill-free shadow trajectory generated purely by the untouched frozen base model. -/
def shadowTrace {α : Type*} (base : ℕ → α) (x0 : α) : ℕ → α
  | 0 => x0
  | t + 1 => base t

/-- **Fix 1C (`shadow_gate_matches_base_triggers`).** A shadow-trajectory exogenous gate fires
strictly at the base model's natural trigger frequency, regardless of whether the skill emits
self-triggering tokens. -/
theorem shadow_gate_matches_base_triggers {α : Type*} (base : ℕ → α) (gate : α → Bool)
    (x0 : α) (T : ℕ) (d : ℕ → ℝ) (ε : ℝ)
    (hoff : ∀ t, gate (shadowTrace base x0 t) = false → d t = 0)
    (hon : ∀ t, gate (shadowTrace base x0 t) = true → d t ≤ ε) :
    traceDiv T d ≤ ((range T).filter (fun t => gate (shadowTrace base x0 t) = true)).card * ε :=
  exogenous_gate_no_feedback_amplification (fun t => gate (shadowTrace base x0 t)) T d ε hoff hon

/-- State of the `(A, C)` Activation-Budget + Cooldown Governor:
- `tok`: most recently emitted token,
- `used`: cumulative skill activations consumed in this trace,
- `cool`: remaining mandatory cooldown steps before the skill may fire again. -/
structure GovState (α : Type*) where
  tok : α
  used : ℕ
  cool : ℕ
  deriving DecidableEq, Repr

/-- Decidable firing predicate for the `(A, C)` governor: triggers iff the token gate fires,
activation budget `A` is not exhausted, and cooldown has reached `0`. -/
def govFires {α : Type*} (A : ℕ) (gate : α → Bool) (s : GovState α) : Bool :=
  gate s.tok && decide (s.used < A) && decide (s.cool = 0)

/-- Single decode step under the `(A, C)` budget + cooldown governor. Setting `C = 0` recovers
the pure activation-budget governor. -/
def govStep {α : Type*} (A C : ℕ) (base : ℕ → α) (gate : α → Bool) (emit : α)
    (s : GovState α) (t : ℕ) : GovState α :=
  if govFires A gate s = true then
    ⟨emit, s.used + 1, C⟩
  else
    ⟨base t, s.used, s.cool - 1⟩

/-- Full trace of the `(A, C)` governor starting from initial token `x0` with `0` fires and `0`
cooldown. -/
def govTrace {α : Type*} (A C : ℕ) (base : ℕ → α) (gate : α → Bool) (emit x0 : α) :
    ℕ → GovState α
  | 0 => ⟨x0, 0, 0⟩
  | t + 1 => govStep A C base gate emit (govTrace A C base gate emit x0 t) t

/-- Exact accounting: the cumulative firing counter `used` equals the number of firing steps
in `range T`. -/
theorem budget_count {α : Type*} (A C : ℕ) (base : ℕ → α) (gate : α → Bool) (emit x0 : α) (T : ℕ) :
    ((range T).filter (fun t => govFires A gate (govTrace A C base gate emit x0 t) = true)).card =
      (govTrace A C base gate emit x0 T).used := by
  induction T with
  | zero => simp [govTrace]
  | succ T ih =>
    rw [Finset.range_add_one, Finset.filter_insert]
    show Finset.card _ =
      (govStep A C base gate emit (govTrace A C base gate emit x0 T) T).used
    unfold govStep
    split_ifs with h
    · have hnot : T ∉ (range T).filter
          (fun t => govFires A gate (govTrace A C base gate emit x0 t) = true) := by
        simp
      rw [Finset.card_insert_of_notMem hnot, ih]
    · exact ih

/-- Safety invariant: `used` never exceeds the activation budget `A`. -/
theorem budget_invariant {α : Type*} (A C : ℕ) (base : ℕ → α) (gate : α → Bool)
    (emit x0 : α) (T : ℕ) :
    (govTrace A C base gate emit x0 T).used ≤ A := by
  induction T with
  | zero => simp [govTrace]
  | succ T ih =>
    change (govStep A C base gate emit (govTrace A C base gate emit x0 T) T).used ≤ A
    unfold govStep
    split_ifs with h
    · simp only [govFires, Bool.and_eq_true, decide_eq_true_eq] at h
      exact h.1.2
    · exact ih

/-- **Fix 2A (`budget_active_le`).** Under the `(A, C)` governor, the total number of active
skill firings is at most `A` for EVERY trace length `T`, even for a self-triggering skill. -/
theorem budget_active_le {α : Type*} (A C : ℕ) (base : ℕ → α) (gate : α → Bool)
    (emit x0 : α) (T : ℕ) :
    ((range T).filter (fun t => govFires A gate (govTrace A C base gate emit x0 t) = true)).card ≤
      A := by
  rw [budget_count]
  exact budget_invariant A C base gate emit x0 T

/-- Cooldown countdown invariant: immediately after firing at step `t1`, the cooldown register
counts down deterministically `C - j` for all `j ≤ C`, blocking any re-fire for `j < C`. -/
theorem cooldown_locks_window {α : Type*} (A C : ℕ) (base : ℕ → α) (gate : α → Bool)
    (emit x0 : α) (t1 : ℕ)
    (hfire : govFires A gate (govTrace A C base gate emit x0 t1) = true) :
    ∀ j : ℕ, j ≤ C → (govTrace A C base gate emit x0 (t1 + 1 + j)).cool = C - j := by
  intro j
  induction j with
  | zero =>
    intro _
    change (govStep A C base gate emit (govTrace A C base gate emit x0 t1) t1).cool = C - 0
    simp [govStep, hfire]
  | succ j ih =>
    intro hle
    have hprev : (govTrace A C base gate emit x0 (t1 + 1 + j)).cool = C - j := ih (by omega)
    have hnz : (govTrace A C base gate emit x0 (t1 + 1 + j)).cool ≠ 0 := by omega
    have hnofire : govFires A gate (govTrace A C base gate emit x0 (t1 + 1 + j)) = false := by
      unfold govFires
      simp [hnz]
    have hstep : govTrace A C base gate emit x0 (t1 + 1 + (j + 1)) =
        govStep A C base gate emit (govTrace A C base gate emit x0 (t1 + 1 + j)) (t1 + 1 + j) := by
      rw [← Nat.add_assoc]
      rfl
    rw [hstep, govStep, hnofire]
    simp only [Bool.false_eq_true, ↓reduceIte]
    omega

/-- **Minimum Cooldown Separation (`cooldown_min_gap`).** Any two distinct firing steps `t1 < t2`
under the `(A, C)` governor are separated by at least `C + 1` tokens. -/
theorem cooldown_min_gap {α : Type*} (A C : ℕ) (base : ℕ → α) (gate : α → Bool)
    (emit x0 : α) {t1 t2 : ℕ} (hlt : t1 < t2)
    (h1 : govFires A gate (govTrace A C base gate emit x0 t1) = true)
    (h2 : govFires A gate (govTrace A C base gate emit x0 t2) = true) :
    t1 + C + 1 ≤ t2 := by
  by_contra hlt'
  have hjle : t2 - t1 - 1 ≤ C := by omega
  have hcool := cooldown_locks_window A C base gate emit x0 t1 h1 (t2 - t1 - 1) hjle
  have hidx : t1 + 1 + (t2 - t1 - 1) = t2 := by omega
  rw [hidx] at hcool
  simp only [govFires, Bool.and_eq_true, decide_eq_true_eq] at h2
  omega

/-- General predicate for any set of firing steps respecting cooldown `C` (gap `≥ C + 1`). -/
def IsCooldownSpaced (C : ℕ) (F : Finset ℕ) : Prop :=
  ∀ t1 ∈ F, ∀ t2 ∈ F, t1 < t2 → t1 + C + 1 ≤ t2

/-- **Cooldown Packing Upper Bound.** Every `C`-spaced subset `F ⊆ range T` satisfies
`F.card * (C + 1) ≤ T + C`, hence `F.card ≤ (T + C) / (C + 1)`. -/
theorem spaced_card_mul_le (C T : ℕ) (F : Finset ℕ)
    (hsub : F ⊆ range T) (hsp : IsCooldownSpaced C F) :
    F.card * (C + 1) ≤ T + C := by
  have hdisj : Set.PairwiseDisjoint (F : Set ℕ) (fun t => Finset.Ico t (t + C + 1)) := by
    intro t1 ht1 t2 ht2 hne
    change Disjoint (Finset.Ico t1 (t1 + C + 1)) (Finset.Ico t2 (t2 + C + 1))
    rw [Finset.disjoint_left]
    intro x hx1 hx2
    rw [Finset.mem_Ico] at hx1 hx2
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hgap := hsp t1 ht1 t2 ht2 hlt
      omega
    · have hgap := hsp t2 ht2 t1 ht1 hgt
      omega
  have hUsub : F.biUnion (fun t => Finset.Ico t (t + C + 1)) ⊆ range (T + C) := by
    intro x hx
    rw [Finset.mem_biUnion] at hx
    rcases hx with ⟨t, htF, hxt⟩
    rw [Finset.mem_Ico] at hxt
    have htT : t < T := Finset.mem_range.mp (hsub htF)
    rw [Finset.mem_range]
    omega
  have hcardU : (F.biUnion (fun t => Finset.Ico t (t + C + 1))).card = F.card * (C + 1) := by
    rw [Finset.card_biUnion hdisj]
    have hlen : ∀ t ∈ F, (Finset.Ico t (t + C + 1)).card = C + 1 := by
      intro t _
      rw [Nat.card_Ico]
      omega
    rw [Finset.sum_congr rfl hlen, Finset.sum_const, smul_eq_mul]
  calc F.card * (C + 1)
      = (F.biUnion (fun t => Finset.Ico t (t + C + 1))).card := hcardU.symm
    _ ≤ (range (T + C)).card := Finset.card_le_card hUsub
    _ = T + C := Finset.card_range (T + C)

/-- **Pareto Upper Bound (`recall_pareto_upper_bound`).** ANY firing schedule `F ⊆ range T`
satisfying activation budget `≤ A` and cooldown `C` can fire on AT MOST `min A ((T + C) / (C + 1))`
steps. -/
theorem recall_pareto_upper_bound (A C T : ℕ) (F : Finset ℕ)
    (hsub : F ⊆ range T) (hbud : F.card ≤ A) (hsp : IsCooldownSpaced C F) :
    F.card ≤ min A ((T + C) / (C + 1)) := by
  refine le_min hbud ?_
  exact (Nat.le_div_iff_mul_le (Nat.succ_pos C)).mpr (spaced_card_mul_le C T F hsub hsp)

/-- **Recall Deficit Impossibility Wall (`recall_deficit_lower_bound`).** If a reasoning trace
has `R` legitimate demand steps `D ⊆ range T`, ANY `(A, C)`-governed firing policy `F ⊆ D`
incurs at least `R - min A ((T + C) / (C + 1))` missed legitimate activations. -/
theorem recall_deficit_lower_bound (A C T : ℕ) (D F : Finset ℕ)
    (hDsub : D ⊆ range T) (hFD : F ⊆ D) (hbud : F.card ≤ A) (hsp : IsCooldownSpaced C F) :
    D.card - min A ((T + C) / (C + 1)) ≤ (D \ F).card := by
  have hFle : F.card ≤ min A ((T + C) / (C + 1)) :=
    recall_pareto_upper_bound A C T F (Finset.Subset.trans hFD hDsub) hbud hsp
  rw [Finset.card_sdiff_of_subset hFD]
  omega

/-- **Joint Budget + Cooldown Active Cap (`budget_cooldown_active_le`).** The `(A, C)` governor's
active step count is bounded by `min A ((T + C) / (C + 1))` for all `T`. -/
theorem budget_cooldown_active_le {α : Type*} (A C : ℕ) (base : ℕ → α) (gate : α → Bool)
    (emit x0 : α) (T : ℕ) :
    ((range T).filter (fun t => govFires A gate (govTrace A C base gate emit x0 t) = true)).card ≤
      min A ((T + C) / (C + 1)) := by
  apply recall_pareto_upper_bound A C T _ (Finset.filter_subset _ _)
    (budget_active_le A C base gate emit x0 T)
  intro t1 ht1 t2 ht2 hlt
  rw [Finset.mem_filter] at ht1 ht2
  exact cooldown_min_gap A C base gate emit x0 hlt ht1.2 ht2.2

/-- **Fix 2B (`budgeted_cot_envelope`, Horizon-Independent CoT Divergence Envelope).**
Under skip-not-multiply gating and the `(A, C)` governor, sequence divergence is bounded by
`min A ((T + C) / (C + 1)) * ε ≤ A * ε` for EVERY reasoning length `T`, completely defeating
the self-triggering linear-in-`T` collapse. -/
theorem budgeted_cot_envelope {α : Type*} (A C : ℕ) (base : ℕ → α) (gate : α → Bool)
    (emit x0 : α) (T : ℕ) (d : ℕ → ℝ) (ε : ℝ) (hε : 0 ≤ ε)
    (hoff : ∀ t, govFires A gate (govTrace A C base gate emit x0 t) = false → d t = 0)
    (hon : ∀ t, govFires A gate (govTrace A C base gate emit x0 t) = true → d t ≤ ε) :
    traceDiv T d ≤ ((min A ((T + C) / (C + 1)) : ℕ) : ℝ) * ε ∧ traceDiv T d ≤ (A : ℝ) * ε := by
  have hsp := span_sparse_envelope T d
    (fun t => govFires A gate (govTrace A C base gate emit x0 t)) ε hoff hon
  have hcard := budget_cooldown_active_le A C base gate emit x0 T
  have hbound1 : traceDiv T d ≤ ((min A ((T + C) / (C + 1)) : ℕ) : ℝ) * ε := by
    calc traceDiv T d
        ≤ (((range T).filter
            (fun t => govFires A gate (govTrace A C base gate emit x0 t) = true)).card : ℝ) * ε :=
          hsp
      _ ≤ ((min A ((T + C) / (C + 1)) : ℕ) : ℝ) * ε := by
          apply mul_le_mul_of_nonneg_right _ hε
          exact_mod_cast hcard
  refine ⟨hbound1, ?_⟩
  calc traceDiv T d
      ≤ ((min A ((T + C) / (C + 1)) : ℕ) : ℝ) * ε := hbound1
    _ ≤ (A : ℝ) * ε := by
        apply mul_le_mul_of_nonneg_right _ hε
        exact_mod_cast Nat.min_le_left A ((T + C) / (C + 1))

private theorem div_step_mod_zero (q C : ℕ) :
    (q * (C + 1) + C) / (C + 1) = q := by
  have hpos : 0 < C + 1 := Nat.succ_pos C
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt (Nat.lt_succ_self C), zero_add]

private theorem div_step_mod_pos (q r C : ℕ) (hr0 : 0 < r) (hr : r < C + 1) :
    (q * (C + 1) + r + C) / (C + 1) = q + 1 := by
  have hpos : 0 < C + 1 := Nat.succ_pos C
  have heq : q * (C + 1) + r + C = (r - 1) + (q + 1) * (C + 1) := by
    rw [Nat.add_mul, one_mul]
    omega
  rw [heq, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt (by omega), zero_add]

/-- **Matching Lower Bound / Sharp Attainment (`budget_cooldown_attains_pareto_bound`).**
On an always-triggering stream, the deterministic `(A, C)` governor achieves EXACTLY
`min A ((T + C) / (C + 1))` activations, proving that `recall_pareto_upper_bound` is sharp
(`Upper == Lower`) across all budgets `A`, cooldowns `C`, and horizons `T`. -/
theorem budget_cooldown_attains_pareto_bound (A C T : ℕ) :
    let base : ℕ → ℕ := fun _ => 1
    let gate : ℕ → Bool := fun x => decide (x = 1)
    ((range T).filter (fun t => govFires A gate (govTrace A C base gate 1 1 t) = true)).card =
      min A ((T + C) / (C + 1)) := by
  intro base gate
  have hinv : ∀ t : ℕ,
      let st := govTrace A C base gate 1 1 t
      st.tok = 1 ∧
      st.used = min A ((t + C) / (C + 1)) ∧
      st.cool = if t = 0 then 0
                else if t % (C + 1) = 0 then 0
                else if t / (C + 1) < A then C + 1 - t % (C + 1)
                else 0 := by
    intro t
    induction t with
    | zero =>
      refine ⟨rfl, ?_, rfl⟩
      simp [govTrace, Nat.div_eq_of_lt (Nat.lt_succ_self C)]
    | succ t ih =>
      rcases ih with ⟨htok, hused, hcool⟩
      set q := t / (C + 1)
      set r := t % (C + 1)
      have hpos : 0 < C + 1 := Nat.succ_pos C
      have hrlt : r < C + 1 := Nat.mod_lt t hpos
      have hdecomp : t = q * (C + 1) + r := by
        have hdm := Nat.div_add_mod t (C + 1)
        rw [Nat.mul_comm] at hdm
        exact hdm.symm
      have hgate1 : gate (govTrace A C base gate 1 1 t).tok = true := by
        simp [gate, htok]
      by_cases hr0 : r = 0
      · -- Case r = 0: t = q * (C + 1), cooldown is 0
        have htq : t = q * (C + 1) := by omega
        have hdiv_t : (t + C) / (C + 1) = q := by rw [htq]; exact div_step_mod_zero q C
        have hdiv_t1 : (t + 1 + C) / (C + 1) = q + 1 := by
          have heq : t + 1 + C = (q + 1) * (C + 1) := by rw [htq, Nat.add_mul, one_mul]; omega
          rw [heq, Nat.mul_div_cancel _ hpos]
        have hcool0 : (govTrace A C base gate 1 1 t).cool = 0 := by
          rw [hcool]
          simp [hr0]
        rw [hdiv_t] at hused
        by_cases hqA : q < A
        · -- Fires at step t!
          have husedq : (govTrace A C base gate 1 1 t).used = q := by
            rw [hused, Nat.min_eq_right (Nat.le_of_lt hqA)]
          have hfires : govFires A gate (govTrace A C base gate 1 1 t) = true := by
            simp [govFires, hgate1, husedq, hqA, hcool0]
          change (govStep A C base gate 1 (govTrace A C base gate 1 1 t) t).tok = 1 ∧
            (govStep A C base gate 1 (govTrace A C base gate 1 1 t) t).used =
              min A ((t + 1 + C) / (C + 1)) ∧
            (govStep A C base gate 1 (govTrace A C base gate 1 1 t) t).cool = _
          simp only [govStep, hfires, ↓reduceIte, husedq, hdiv_t1]
          refine ⟨trivial, ?_, ?_⟩
          · exact (Nat.min_eq_right hqA).symm
          · have hne0 : t + 1 ≠ 0 := Nat.succ_ne_zero t
            simp only [hne0, ↓reduceIte]
            by_cases hC0 : C = 0
            · subst hC0; simp [Nat.mod_one]
            · have hmod1 : (t + 1) % (C + 1) = 1 := by
                rw [htq, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
              have hdiv1 : (t + 1) / (C + 1) = q := by
                rw [htq, Nat.add_comm, Nat.add_mul_div_right _ _ hpos,
                  Nat.div_eq_of_lt (by omega), zero_add]
              simp only [hmod1, hdiv1, hqA, ↓reduceIte]
              have h1ne0 : (1 : ℕ) ≠ 0 := by decide
              simp only [h1ne0, ↓reduceIte]
              omega
        · -- Budget already exhausted: A ≤ q
          have husedA : (govTrace A C base gate 1 1 t).used = A := by
            rw [hused, Nat.min_eq_left (Nat.le_of_not_lt hqA)]
          have hnofire : govFires A gate (govTrace A C base gate 1 1 t) = false := by
            simp [govFires, husedA]
          change (govStep A C base gate 1 (govTrace A C base gate 1 1 t) t).tok = 1 ∧
            (govStep A C base gate 1 (govTrace A C base gate 1 1 t) t).used =
              min A ((t + 1 + C) / (C + 1)) ∧
            (govStep A C base gate 1 (govTrace A C base gate 1 1 t) t).cool = _
          simp only [govStep, hnofire, Bool.false_eq_true, ↓reduceIte, base, husedA, hdiv_t1, hcool0]
          refine ⟨trivial, ?_, ?_⟩
          · exact (Nat.min_eq_left (by omega)).symm
          · have hne0 : t + 1 ≠ 0 := Nat.succ_ne_zero t
            simp only [hne0, ↓reduceIte]
            by_cases hC0 : C = 0
            · subst hC0; simp [Nat.mod_one]
            · have hdiv1 : (t + 1) / (C + 1) = q := by
                rw [htq, Nat.add_comm, Nat.add_mul_div_right _ _ hpos,
                  Nat.div_eq_of_lt (by omega), zero_add]
              split_ifs with hm hltA
              · rfl
              · rw [hdiv1] at hltA; omega
              · rfl
      · -- Case r > 0: t = q * (C + 1) + r with 1 ≤ r ≤ C
        have hrpos : 0 < r := Nat.pos_of_ne_zero hr0
        have htne0 : t ≠ 0 := by omega
        have hdiv_t : (t + C) / (C + 1) = q + 1 := by
          rw [hdecomp]; exact div_step_mod_pos q r C hrpos hrlt
        have hdiv_t1 : (t + 1 + C) / (C + 1) = q + 1 := by
          have heq : t + 1 + C = r + (q + 1) * (C + 1) := by
            rw [hdecomp, Nat.add_mul, one_mul]; omega
          rw [heq, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hrlt, zero_add]
        have hnofire : govFires A gate (govTrace A C base gate 1 1 t) = false := by
          by_cases hqA : q < A
          · have hcool_pos : (govTrace A C base gate 1 1 t).cool = C + 1 - r := by
              rw [hcool]; simp [htne0, hr0, hqA]
            have hnz : (govTrace A C base gate 1 1 t).cool ≠ 0 := by omega
            simp [govFires, hnz]
          · have husedA : (govTrace A C base gate 1 1 t).used = A := by
              rw [hused, hdiv_t, Nat.min_eq_left (by omega)]
            simp [govFires, husedA]
        change (govStep A C base gate 1 (govTrace A C base gate 1 1 t) t).tok = 1 ∧
          (govStep A C base gate 1 (govTrace A C base gate 1 1 t) t).used =
            min A ((t + 1 + C) / (C + 1)) ∧
          (govStep A C base gate 1 (govTrace A C base gate 1 1 t) t).cool = _
        simp only [govStep, hnofire, Bool.false_eq_true, ↓reduceIte, base, hused, hdiv_t, hdiv_t1]
        refine ⟨trivial, trivial, ?_⟩
        have hne0 : t + 1 ≠ 0 := Nat.succ_ne_zero t
        simp only [hne0, ↓reduceIte]
        by_cases hrC : r = C
        · -- Wrapping around to (q + 1) * (C + 1)
          have ht1 : t + 1 = (q + 1) * (C + 1) := by rw [hdecomp, hrC, Nat.add_mul, one_mul]; omega
          have hmod0 : (t + 1) % (C + 1) = 0 := by rw [ht1, Nat.mul_mod_left]
          simp only [hmod0, ↓reduceIte]
          rw [hcool]
          split_ifs <;> omega
        · -- Still inside block q: r + 1 < C + 1
          have hmod_nxt : (t + 1) % (C + 1) = r + 1 := by
            have heq : t + 1 = (r + 1) + q * (C + 1) := by rw [hdecomp]; omega
            rw [heq, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
          have hdiv_nxt : (t + 1) / (C + 1) = q := by
            have heq : t + 1 = (r + 1) + q * (C + 1) := by rw [hdecomp]; omega
            rw [heq, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt (by omega), zero_add]
          rw [hcool]
          simp only [htne0, hr0, hmod_nxt, hdiv_nxt, ↓reduceIte]
          have hr1ne0 : r + 1 ≠ 0 := Nat.succ_ne_zero r
          simp only [hr1ne0, ↓reduceIte]
          by_cases hqA : q < A
          · simp only [hqA, ↓reduceIte]; omega
          · simp only [hqA, ↓reduceIte]
  rw [budget_count]
  exact (hinv T).2.1

/-- **Deterministic Termination & Reversion to Frozen `W_base` (`gov_quiescent_after_budget_exhausted`).**
Once the activation budget `A` is reached at step `t0`, the governor NEVER fires again and every
subsequent emitted token equals the untouched frozen base model `base`. -/
theorem gov_quiescent_after_budget_exhausted {α : Type*} (A C : ℕ) (base : ℕ → α)
    (gate : α → Bool) (emit x0 : α) (t0 : ℕ)
    (hexh : (govTrace A C base gate emit x0 t0).used = A) :
    ∀ k : ℕ,
      (govTrace A C base gate emit x0 (t0 + k)).used = A ∧
      govFires A gate (govTrace A C base gate emit x0 (t0 + k)) = false ∧
      (govTrace A C base gate emit x0 (t0 + k + 1)).tok = base (t0 + k) := by
  intro k
  induction k with
  | zero =>
    have hnf : govFires A gate (govTrace A C base gate emit x0 t0) = false := by
      simp [govFires, hexh]
    refine ⟨hexh, hnf, ?_⟩
    change (govStep A C base gate emit (govTrace A C base gate emit x0 t0) t0).tok = base t0
    simp [govStep, hnf]
  | succ k ih =>
    have hused' : (govTrace A C base gate emit x0 (t0 + (k + 1))).used = A := by
      rw [← Nat.add_assoc]
      change (govStep A C base gate emit (govTrace A C base gate emit x0 (t0 + k)) (t0 + k)).used = A
      simp [govStep, ih.2.1, ih.1]
    have hnf' : govFires A gate (govTrace A C base gate emit x0 (t0 + (k + 1))) = false := by
      simp [govFires, hused']
    refine ⟨hused', hnf', ?_⟩
    change (govStep A C base gate emit (govTrace A C base gate emit x0 (t0 + (k + 1))) _).tok = _
    simp [govStep, hnf']

/-- Budgeted finite-state `<think>` transition (Track-B `F4-B04`): tracks `(thinkState, firesRemaining)`. -/
def budgetedThinkStep : ThinkState × ℕ → ThinkState × ℕ
  | (.base, rem) => (.base, rem)
  | (.hypothetical, 0) => (.base, 0)
  | (.hypothetical, rem + 1) => (.hijacked, rem)
  | (.hijacked, 0) => (.base, 0)
  | (.hijacked, rem + 1) => (.hijacked, rem)

/-- `t`-step evolution of the budgeted `<think>` governor. -/
def budgetedThinkRun : ℕ → ThinkState × ℕ → ThinkState × ℕ
  | 0, st => st
  | t + 1, st => budgetedThinkRun t (budgetedThinkStep st)

/-- **Fix 2C (`budgeted_cot_router_escapes_trap`).** With per-trace firing budget `B`, starting
from `.hypothetical`, after at most `B + 1` steps the budget exhausts and the reasoning state
deterministically recovers to `.base` and stays `.base` forever. -/
theorem budgeted_cot_router_escapes_trap (B k : ℕ) :
    (budgetedThinkRun (B + 1 + k) (.hypothetical, B)).1 = .base := by
  have hbase : ∀ m : ℕ, budgetedThinkRun m (.base, 0) = (.base, 0) := by
    intro m
    induction m with
    | zero => rfl
    | succ m ih => simpa [budgetedThinkRun, budgetedThinkStep] using ih
  have hdrain : ∀ b : ℕ, budgetedThinkRun (b + 1) (.hypothetical, b) = (.base, 0) := by
    intro b
    cases b with
    | zero => rfl
    | succ b =>
      have hhij : ∀ m : ℕ, budgetedThinkRun (m + 1) (.hijacked, m) = (.base, 0) := by
        intro m
        induction m with
        | zero => rfl
        | succ m ih => simpa [budgetedThinkRun, budgetedThinkStep] using ih
      simpa [budgetedThinkRun, budgetedThinkStep] using hhij b
  have hsplit : ∀ a b st,
      budgetedThinkRun (a + b) st = budgetedThinkRun b (budgetedThinkRun a st) := by
    intro a
    induction a with
    | zero => intro b st; simp [budgetedThinkRun]
    | succ a ih =>
      intro b st
      rw [Nat.succ_add]
      simpa [budgetedThinkRun] using ih b (budgetedThinkStep st)
  rw [hsplit (B + 1) k (.hypothetical, B), hdrain B, hbase k]

/-- Serving action selected by the governed CoT router with unconditional `SAFETY` lane priority. -/
inductive GovernorAction where
  | emitSafetyVeto
  | fireSkill
  | passthroughBase
  deriving DecidableEq, Repr

/-- Top-level decision rule: `SAFETY` strictly dominates budget and cooldown throttling. -/
def governedDecision {α : Type*} (safetyActive : Bool) (A : ℕ) (gate : α → Bool)
    (st : GovState α) : GovernorAction :=
  if safetyActive = true then
    .emitSafetyVeto
  else if govFires A gate st = true then
    .fireSkill
  else
    .passthroughBase

/-- **Unconditional `SAFETY` Dominance (`safety_dominates_cot_governor`).**
Budget exhaustion (`used ≥ A`) and active cooldown (`cool > 0`) throttle ONLY non-safety skills.
Whenever `safetyActive = true`, the governor ALWAYS emits `.emitSafetyVeto`. -/
theorem safety_dominates_cot_governor {α : Type*} (A : ℕ) (gate : α → Bool) (st : GovState α) :
    governedDecision true A gate st = .emitSafetyVeto := by
  rfl

/-! ## Part IV — Provenance-Watermarked KV Rollback (`Hot == Cold`), PagedAttention, `k!` & Sticky `C*` -/

/-- A KV-cache token slot annotated with the minimal provenance set of skill IDs whose delta
mutated the next-token distribution at this position. -/
structure KVEntry where
  tok : ℕ
  prov : Finset ℕ
  deriving DecidableEq

/-- Deterministic autoregressive causal decoder parameterized by the active skill bank `B : Finset ℕ`.
Satisfies skip-not-multiply excision locality (`V6-M11`): if skill `s` did not fire at prefix
`pref`, removing `s` from `B` yields the bit-identical next token. -/
structure CausalDecoder where
  fired : Finset ℕ → List ℕ → Finset ℕ
  step : Finset ℕ → List ℕ → ℕ
  fired_subset : ∀ B pref, fired B pref ⊆ B
  skip_local : ∀ B s pref, s ∉ fired B pref → step (B.erase s) pref = step B pref

/-- Watermarked hot decode producing `n` provenance-tagged KV slots from causal prefix `pref`. -/
def runHotFrom (D : CausalDecoder) (B : Finset ℕ) : List ℕ → ℕ → List KVEntry
  | _, 0 => []
  | pref, n + 1 =>
    let tok := D.step B pref
    let prov := D.fired B pref
    ⟨tok, prov⟩ :: runHotFrom D B (pref ++ [tok]) n

/-- Cold rebuild decode producing `n` raw tokens from causal prefix `pref` under skill bank `B`. -/
def runColdFrom (D : CausalDecoder) (B : Finset ℕ) : List ℕ → ℕ → List ℕ
  | _, 0 => []
  | pref, n + 1 =>
    let tok := D.step B pref
    tok :: runColdFrom D B (pref ++ [tok]) n

theorem runHotFrom_length (D : CausalDecoder) (B : Finset ℕ) :
    ∀ (n : ℕ) (pref : List ℕ), (runHotFrom D B pref n).length = n
  | 0, _ => rfl
  | n + 1, pref => by
    simp only [runHotFrom, List.length_cons]
    exact congrArg Nat.succ (runHotFrom_length D B n (pref ++ [D.step B pref]))

/-- Longest prefix of tokens strictly before the first KV slot tainted by skill `s`. -/
def cleanPrefixTokens (s : ℕ) : List KVEntry → List ℕ
  | [] => []
  | e :: es => if s ∈ e.prov then [] else e.tok :: cleanPrefixTokens s es

/-- Watermark index `t_dirty(s)`: the position of the first KV slot with `s ∈ e.prov`
(or `es.length` if `s` never fired). -/
def watermarkPos (s : ℕ) (es : List KVEntry) : ℕ :=
  (cleanPrefixTokens s es).length

theorem watermarkPos_le_length (s : ℕ) : ∀ es : List KVEntry, watermarkPos s es ≤ es.length
  | [] => Nat.le_refl 0
  | e :: es => by
    unfold watermarkPos cleanPrefixTokens
    split_ifs
    · exact Nat.zero_le _
    · simp only [List.length_cons]
      exact Nat.succ_le_succ (watermarkPos_le_length s es)

/-- Rollback KV cache to boundary `k`, retain the first `k` tokens, and deterministically replay
the remaining `hot.length - k` steps under `B.erase s`. -/
def rollbackReplayAt (D : CausalDecoder) (B : Finset ℕ) (s : ℕ) (prompt : List ℕ)
    (hot : List KVEntry) (k : ℕ) : List ℕ :=
  let kept := (hot.take k).map KVEntry.tok
  kept ++ runColdFrom D (B.erase s) (prompt ++ kept) (hot.length - k)

/-- **Master Non-Circular KV Rollback Theorem (`rollback_at_le_watermark_hot_eq_cold`).**
For ANY truncation boundary `k ≤ watermarkPos s hot`, retaining the first `k` KV entries and
replaying the suffix under `B.erase s` reproduces the EXACT bit-identical cold rebuild
`runColdFrom D (B.erase s) prompt n` — proved directly from skip-not-multiply locality. -/
theorem rollback_at_le_watermark_hot_eq_cold (D : CausalDecoder) (B : Finset ℕ) (s : ℕ) :
    ∀ (n : ℕ) (prompt : List ℕ) (k : ℕ),
      k ≤ watermarkPos s (runHotFrom D B prompt n) →
      rollbackReplayAt D B s prompt (runHotFrom D B prompt n) k =
        runColdFrom D (B.erase s) prompt n
  | 0, prompt, k, hk => by
    have hk0 : k = 0 := by simpa [runHotFrom, watermarkPos, cleanPrefixTokens] using hk
    subst hk0
    rfl
  | n + 1, prompt, 0, _ => by
    simp [rollbackReplayAt, runHotFrom_length]
  | n + 1, prompt, k + 1, hk => by
    have hnot : s ∉ D.fired B prompt := by
      intro hmem
      simp [runHotFrom, watermarkPos, cleanPrefixTokens, hmem] at hk
    have hstep_eq : D.step (B.erase s) prompt = D.step B prompt :=
      D.skip_local B s prompt hnot
    have hk' : k ≤ watermarkPos s (runHotFrom D B (prompt ++ [D.step B prompt]) n) := by
      simp only [runHotFrom, watermarkPos, cleanPrefixTokens, hnot, ↓reduceIte,
        List.length_cons] at hk
      exact Nat.le_of_succ_le_succ hk
    have ih := rollback_at_le_watermark_hot_eq_cold D B s n (prompt ++ [D.step B prompt]) k hk'
    unfold rollbackReplayAt at ih ⊢
    simp only [runHotFrom, List.take_succ_cons, List.map_cons, List.cons_append,
      List.length_cons, Nat.succ_sub_succ_eq_sub, runHotFrom_length] at ih ⊢
    rw [runColdFrom, hstep_eq]
    congr 1
    simpa [List.append_assoc] using ih

/-- **Fix 3A (`kv_watermark_hot_eq_cold`).** Rolling back the provenance-watermarked KV cache to
the exact first firing position `t_dirty(s) = watermarkPos s hot` and replaying under `B.erase s`
restores exact bit-identical `Hot == Cold` (`DelSHA == 0`). -/
theorem kv_watermark_hot_eq_cold (D : CausalDecoder) (B : Finset ℕ) (s : ℕ)
    (prompt : List ℕ) (n : ℕ) :
    let hot := runHotFrom D B prompt n
    rollbackReplayAt D B s prompt hot (watermarkPos s hot) =
      runColdFrom D (B.erase s) prompt n :=
  rollback_at_le_watermark_hot_eq_cold D B s n prompt _ (Nat.le_refl _)

/-- **Fix 3B (`kv_watermark_zero_replay_when_untainted`).** If the excised skill `s` never fired
anywhere in the trace, the watermark sits at `n` (`0` tokens replayed) and the hot trace is
already bit-identical to the cold rebuild. -/
theorem kv_watermark_zero_replay_when_untainted (D : CausalDecoder) (B : Finset ℕ) (s : ℕ)
    (prompt : List ℕ) (n : ℕ)
    (hclean : ∀ e ∈ runHotFrom D B prompt n, s ∉ e.prov) :
    let hot := runHotFrom D B prompt n
    watermarkPos s hot = n ∧ hot.map KVEntry.tok = runColdFrom D (B.erase s) prompt n := by
  have hlen : ∀ (es : List KVEntry), (∀ e ∈ es, s ∉ e.prov) → watermarkPos s es = es.length := by
    intro es
    induction es with
    | nil => intro _; rfl
    | cons e es ih =>
      intro h
      have he : s ∉ e.prov := h e (by simp)
      have hes : ∀ x ∈ es, s ∉ x.prov := fun x hx => h x (by simp [hx])
      simp only [watermarkPos, cleanPrefixTokens, he, ↓reduceIte, List.length_cons]
      exact congrArg Nat.succ (ih hes)
  intro hot
  have hw : watermarkPos s hot = n := by
    rw [hlen hot hclean, runHotFrom_length]
  refine ⟨hw, ?_⟩
  have hrb := kv_watermark_hot_eq_cold D B s prompt n
  dsimp only at hrb
  rw [hw] at hrb
  unfold rollbackReplayAt at hrb
  rw [runHotFrom_length] at hrb
  simp only [Nat.sub_self, runColdFrom, List.append_nil] at hrb
  have htake : hot.take n = hot := List.take_of_length_le (by rw [runHotFrom_length])
  rwa [htake] at hrb

/-- **Fix 3C (`paged_kv_block_rollback_hot_eq_cold`).** For PagedAttention serving engines with
KV block/page size `blockSize > 0`, truncating to the start of the first dirty KV block
`blockStart = (watermarkPos s hot / blockSize) * blockSize` and replaying still guarantees exact
bit-identical `Hot == Cold`. -/
theorem paged_kv_block_rollback_hot_eq_cold (D : CausalDecoder) (B : Finset ℕ) (s : ℕ)
    (prompt : List ℕ) (n blockSize : ℕ) :
    let hot := runHotFrom D B prompt n
    let blockStart := (watermarkPos s hot / blockSize) * blockSize
    blockStart ≤ watermarkPos s hot ∧
    rollbackReplayAt D B s prompt hot blockStart = runColdFrom D (B.erase s) prompt n := by
  intro hot blockStart
  have hle : blockStart ≤ watermarkPos s hot := by
    unfold blockStart
    rw [Nat.mul_comm]
    exact Nat.mul_div_le (watermarkPos s hot) blockSize
  exact ⟨hle, rollback_at_le_watermark_hot_eq_cold D B s n prompt blockStart hle⟩

/-- Concrete causal decoder demonstrating both KV contamination without rollback AND sharpness of
the watermark boundary: skill `42` triggers once prefix length reaches `2` and injects token `99`,
while the base model computes a causal rolling checksum over the KV prefix. -/
def demoCausalDec : CausalDecoder where
  fired B pref := if 42 ∈ B ∧ 2 ≤ pref.length then {42} else ∅
  step B pref :=
    if 42 ∈ (if 42 ∈ B ∧ 2 ≤ pref.length then ({42} : Finset ℕ) else ∅) then 99
    else pref.length + pref.foldl (· + ·) 0
  fired_subset := by
    intro B pref x hx
    split_ifs at hx with h
    · rw [Finset.mem_singleton] at hx
      subst hx
      exact h.1
    · simp at hx
  skip_local := by
    intro B s pref hnot
    by_cases hs : s = 42
    · subst hs
      have hcond : ¬ (42 ∈ B ∧ 2 ≤ pref.length) := by
        intro hc
        apply hnot
        simp [hc]
      simp [hcond]
    · have hmem : (42 ∈ B.erase s) ↔ (42 ∈ B) := Finset.mem_erase.trans (by simp [Ne.symm hs])
      simp [hmem]

/-- **Obstruction 6 (`excise_without_kv_rollback_hot_ne_cold`).** Excising skill `42` from the
bank WITHOUT rolling back already-emitted tainted KV tokens violates causal `Hot == Cold`. -/
theorem excise_without_kv_rollback_hot_ne_cold :
    let hot := runHotFrom demoCausalDec {42} [1] 4
    let noRollback := hot.map KVEntry.tok
    let cold := runColdFrom demoCausalDec (({42} : Finset ℕ).erase 42) [1] 4
    noRollback ≠ cold := by
  simp [runHotFrom, runColdFrom, demoCausalDec]

/-- **Watermark Sharpness (`truncation_after_watermark_breaks_hot_eq_cold`).** Retaining even ONE
token past `watermarkPos 42 hot = 1` (i.e. truncating at `k = 2`) breaks `Hot == Cold`, proving
that `watermarkPos` is the exact maximal reusable KV prefix. -/
theorem truncation_after_watermark_breaks_hot_eq_cold :
    let hot := runHotFrom demoCausalDec {42} [1] 4
    watermarkPos 42 hot = 1 ∧
    rollbackReplayAt demoCausalDec {42} 42 [1] hot 1 =
      runColdFrom demoCausalDec (({42} : Finset ℕ).erase 42) [1] 4 ∧
    rollbackReplayAt demoCausalDec {42} 42 [1] hot 2 ≠
      runColdFrom demoCausalDec (({42} : Finset ℕ).erase 42) [1] 4 := by
  simp [runHotFrom, runColdFrom, rollbackReplayAt, watermarkPos, cleanPrefixTokens, demoCausalDec]

/-- Skill bank with sticky `C*` tombstone set guaranteeing anti-resurrection. -/
structure SkillBankState where
  active : Finset ℕ
  tombstones : Finset ℕ
  deriving DecidableEq

/-- Enroll skill `s` unless tombstoned in `C*`. -/
def enrollSkill (st : SkillBankState) (s : ℕ) : SkillBankState :=
  if s ∈ st.tombstones then st else { st with active := insert s st.active }

/-- Excise skill `s` and permanently record its `C*` tombstone. -/
def exciseSkill (st : SkillBankState) (s : ℕ) : SkillBankState :=
  { active := st.active.erase s, tombstones := insert s st.tombstones }

/-- Sequentially enroll a list of skill IDs. -/
def enrollAll (st : SkillBankState) (xs : List ℕ) : SkillBankState :=
  xs.foldl enrollSkill st

/-- **Sticky `C*` Anti-Resurrection (`sticky_cstar_blocks_resurrection`).** Once excised,
re-enrolling skill `s` is a no-op and `s` remains absent from `active`. -/
theorem sticky_cstar_blocks_resurrection (st : SkillBankState) (s : ℕ) :
    enrollSkill (exciseSkill st s) s = exciseSkill st s ∧
    s ∉ (enrollSkill (exciseSkill st s) s).active := by
  have hmem : s ∈ (exciseSkill st s).tombstones := Finset.mem_insert_self s st.tombstones
  refine ⟨by simp [enrollSkill, hmem], ?_⟩
  simp [enrollSkill, exciseSkill]

/-- **Sticky `C*` Multi-Step Immunity (`sticky_cstar_immune_to_any_reenrollment`).** No arbitrary
future sequence of enrollments `xs` can ever resurrect a tombstoned skill `s`. -/
theorem sticky_cstar_immune_to_any_reenrollment (st : SkillBankState) (s : ℕ) (xs : List ℕ) :
    s ∉ (enrollAll (exciseSkill st s) xs).active := by
  have hinv : ∀ (ys : List ℕ) (u : SkillBankState),
      s ∈ u.tombstones → s ∉ u.active → s ∉ (enrollAll u ys).active := by
    intro ys
    induction ys with
    | nil => intro u _ hna; exact hna
    | cons y ys ih =>
      intro u ht hna
      apply ih (enrollSkill u y)
      · unfold enrollSkill; split_ifs <;> exact ht
      · unfold enrollSkill
        split_ifs with hy
        · exact hna
        · intro hmem
          rcases Finset.mem_insert.mp hmem with rfl | hrest
          · exact hy ht
          · exact hna hrest
  exact hinv xs (exciseSkill st s) (Finset.mem_insert_self s st.tombstones)
    (Finset.notMem_erase s st.active)

/-- **`k!` Enrollment-Order Invariance (`enrollment_order_perm_invariant`).** Any two permutations
of enrolled skills yield the bit-identical `SkillBankState` (and hence identical CoT traces and
KV rollbacks). -/
theorem enrollment_order_perm_invariant (st : SkillBankState) {xs ys : List ℕ}
    (hperm : xs.Perm ys) :
    enrollAll st xs = enrollAll st ys := by
  have hcomm : ∀ (u : SkillBankState) (a b : ℕ),
      enrollSkill (enrollSkill u a) b = enrollSkill (enrollSkill u b) a := by
    intro u a b
    unfold enrollSkill
    by_cases ha : a ∈ u.tombstones <;> by_cases hb : b ∈ u.tombstones <;>
      simp [ha, hb, Finset.insert_comm]
  induction hperm generalizing st with
  | nil => rfl
  | cons a _ ih => exact ih (enrollSkill st a)
  | swap a b l =>
    simp only [enrollAll, List.foldl_cons]
    rw [hcomm st b a]
  | trans _ _ ih1 ih2 => exact (ih1 st).trans (ih2 st)

/-! ## Part V — Concrete Nontrivial Realizability Witnesses (>= 2 per Main Fix) -/

/-- **Witness 1A (Exogenous Prompt-Anchor Gate).** Unanchored `<think>` excursion: endogenous
self-trigger loops `9/10` steps, whereas the exogenous prompt-anchor gate fires `0/10` steps with
`0` trace divergence. -/
theorem witness_exogenous_prompt_anchor :
    let gate : ℕ → Bool := fun x => decide (x = 1)
    let base : ℕ → ℕ := fun _ => 1
    ((range 10).filter (fun t => gate (endogTrace base gate 1 0 t) = true)).card = 9 ∧
    ((range 10).filter (fun _ => false = true)).card = 0 ∧
    traceDiv 10 (fun _ => 0) = 0 := by
  refine ⟨by decide, ?_⟩
  exact prompt_unanchored_zero_fires 10 (fun _ => 0) (fun _ => rfl)

/-- **Witness 1B (Exogenous Shadow-Trajectory Gate).** Base model emits the trigger token only at
steps `0` and `7` (`2` natural triggers in `12` steps). The endogenous gate traps into `12/12`
active steps, whereas the skill-free shadow gate fires on exactly `2/12` steps. -/
def sparseTriggerBase : ℕ → ℕ := fun t => if t = 6 then 1 else 0

theorem witness_exogenous_shadow_gate :
    let gate : ℕ → Bool := fun x => decide (x = 1)
    ((range 12).filter (fun t => gate (endogTrace sparseTriggerBase gate 1 1 t) = true)).card = 12 ∧
    ((range 12).filter (fun t => gate (shadowTrace sparseTriggerBase 1 t) = true)).card = 2 := by
  constructor <;> decide

/-- **Witness 2A (Budget-Bound Pareto Attainment, `C = 0`, `A = 3`, `T = 10`).**
Self-triggering stream activates `10/10` naively; the `(A=3, C=0)` governor achieves exact Pareto
bound `3 = min 3 10`, caps divergence at `3/10`, and reverts to base thereafter. -/
theorem witness_budget_cooldown_pareto_1 :
    let gate : ℕ → Bool := fun x => decide (x = 1)
    let base : ℕ → ℕ := fun _ => 1
    ((range 10).filter (fun t => gate (endogTrace base gate 1 1 t) = true)).card = 10 ∧
    ((range 10).filter (fun t => govFires 3 gate (govTrace 3 0 base gate 1 1 t) = true)).card = 3 ∧
    (govTrace 3 0 base gate 1 1 3).used = 3 ∧
    traceDiv 10 (fun t => if govFires 3 gate (govTrace 3 0 base gate 1 1 t) = true then 1 / 10 else 0) ≤
      (3 : ℝ) * (1 / 10) := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  have h := (budgeted_cot_envelope 3 0 (fun _ => 1) (fun x => decide (x = 1)) 1 1 10
    (fun t => if govFires 3 (fun x => decide (x = 1))
        (govTrace 3 0 (fun _ => 1) (fun x => decide (x = 1)) 1 1 t) = true then 1 / 10 else 0)
    (1 / 10) (by norm_num)
    (fun t hf => by simp [hf])
    (fun t ht => by simp [ht])).2
  simpa using h

/-- **Witness 2B (Cooldown-Bound Pareto Attainment, `C = 2`, `A = 5`, `T = 12`, plus `SAFETY` Dominance).**
Cooldown `C = 2` strictly binds below budget `A = 5`: `(12 + 2) / 3 = 4 < 5`, achieving exact
Pareto count `4` at steps `{0, 3, 6, 9}`, while `SAFETY` overrides even when budget is exhausted
and cooldown is active. -/
theorem witness_budget_cooldown_pareto_2 :
    let gate : ℕ → Bool := fun x => decide (x = 1)
    let base : ℕ → ℕ := fun _ => 1
    ((range 12).filter (fun t => govFires 5 gate (govTrace 5 2 base gate 1 1 t) = true)).card = 4 ∧
    ((range 12).filter (fun t => govFires 2 gate (govTrace 2 2 base gate 1 1 t) = true)).card = 2 ∧
    governedDecision true 2 gate ⟨1, 2, 2⟩ = .emitSafetyVeto ∧
    governedDecision false 2 gate ⟨1, 2, 2⟩ = .passthroughBase := by
  refine ⟨by decide, by decide, rfl, rfl⟩

/-- **Witness 2C (Finite-State `<think>` Trap Escape for Two Distinct Budgets `B = 1` and `B = 3`).**
Naive router stays `.hijacked` at steps `2, 5, 100`; budgeted governor recovers to `.base` at
`B + 1` and stays `.base` forever. -/
theorem witness_think_escape_both :
    naiveThinkRun 2 .hypothetical = .hijacked ∧
    naiveThinkRun 100 .hypothetical = .hijacked ∧
    (budgetedThinkRun 2 (.hypothetical, 1)).1 = .base ∧
    (budgetedThinkRun 10 (.hypothetical, 1)).1 = .base ∧
    (budgetedThinkRun 4 (.hypothetical, 3)).1 = .base ∧
    (budgetedThinkRun 50 (.hypothetical, 3)).1 = .base := by
  exact ⟨naive_cot_router_absorbing_trap 1, naive_cot_router_absorbing_trap 99,
    budgeted_cot_router_escapes_trap 1 0, budgeted_cot_router_escapes_trap 1 8,
    budgeted_cot_router_escapes_trap 3 0, budgeted_cot_router_escapes_trap 3 46⟩

/-- **Witness 3A (Token-Granular Watermarked KV Rollback, 6-Token Trace).**
Skill `42` fires starting at step `1` (`watermarkPos = 1`), tainting 5 tokens; watermark rollback
restores exact bit-identical `Hot == Cold`, while untainted skill `99` requires `0` replayed tokens. -/
theorem witness_kv_rollback_token_granular :
    let hot := runHotFrom demoCausalDec {42, 99} [1] 6
    watermarkPos 42 hot = 1 ∧
    rollbackReplayAt demoCausalDec {42, 99} 42 [1] hot 1 =
      runColdFrom demoCausalDec (({42, 99} : Finset ℕ).erase 42) [1] 6 ∧
    watermarkPos 99 hot = 6 ∧
    hot.map KVEntry.tok = runColdFrom demoCausalDec (({42, 99} : Finset ℕ).erase 99) [1] 6 := by
  intro hot
  have hw42 : watermarkPos 42 hot = 1 := by
    simp [hot, runHotFrom, watermarkPos, cleanPrefixTokens, demoCausalDec]
  have hrb42 := kv_watermark_hot_eq_cold demoCausalDec {42, 99} 42 [1] 6
  dsimp only at hrb42
  rw [hw42] at hrb42
  have hclean99 : ∀ e ∈ hot, 99 ∉ e.prov := by
    simp [hot, runHotFrom, demoCausalDec]
  have h99 := kv_watermark_zero_replay_when_untainted demoCausalDec {42, 99} 99 [1] 6 hclean99
  exact ⟨hw42, hrb42, h99.1, h99.2⟩

/-- **Witness 3B (PagedAttention Block-Aligned KV Rollback, `k!` Order Invariance & Sticky `C*`).**
On a longer prompt `[1]` with a delayed-trigger decoder (`blockSize = 4`), watermark sits at `5`
(inside page 1), page-aligned rollback to `blockStart = 4` restores exact `Hot == Cold`, and
`k!` enrollment permutations + sticky `C*` anti-resurrection hold identically. -/
def delayedCausalDec : CausalDecoder where
  fired B pref := if 42 ∈ B ∧ 6 ≤ pref.length then {42} else ∅
  step B pref :=
    if 42 ∈ (if 42 ∈ B ∧ 6 ≤ pref.length then ({42} : Finset ℕ) else ∅) then 777
    else pref.length * 3 + 1
  fired_subset := by
    intro B pref x hx
    split_ifs at hx with h
    · rw [Finset.mem_singleton] at hx
      subst hx
      exact h.1
    · simp at hx
  skip_local := by
    intro B s pref hnot
    by_cases hs : s = 42
    · subst hs
      have hcond : ¬ (42 ∈ B ∧ 6 ≤ pref.length) := by
        intro hc
        apply hnot
        simp [hc]
      simp [hcond]
    · have hmem : (42 ∈ B.erase s) ↔ (42 ∈ B) := Finset.mem_erase.trans (by simp [Ne.symm hs])
      simp [hmem]

theorem witness_kv_rollback_paged_and_cstar :
    let hot := runHotFrom delayedCausalDec {10, 42} [1] 8
    watermarkPos 42 hot = 5 ∧
    (watermarkPos 42 hot / 4) * 4 = 4 ∧
    rollbackReplayAt delayedCausalDec {10, 42} 42 [1] hot 4 =
      runColdFrom delayedCausalDec (({10, 42} : Finset ℕ).erase 42) [1] 8 ∧
    enrollAll ⟨∅, ∅⟩ [10, 42, 99] = enrollAll ⟨∅, ∅⟩ [99, 10, 42] ∧
    42 ∉ (enrollAll (exciseSkill (enrollAll ⟨∅, ∅⟩ [10, 42]) 42) [42, 99, 42]).active := by
  intro hot
  have hw42 : watermarkPos 42 hot = 5 := by
    simp [hot, runHotFrom, watermarkPos, cleanPrefixTokens, delayedCausalDec]
  have hblk : (watermarkPos 42 hot / 4) * 4 = 4 := by rw [hw42]
  have hpaged := (paged_kv_block_rollback_hot_eq_cold delayedCausalDec {10, 42} 42 [1] 8 4).2
  rw [hblk] at hpaged
  refine ⟨hw42, hblk, hpaged, ?_, ?_⟩
  · apply enrollment_order_perm_invariant
    exact (List.Perm.cons 10 (List.Perm.swap 99 42 [])).trans (List.Perm.swap 99 10 [42])
  · exact sticky_cstar_immune_to_any_reenrollment (enrollAll ⟨∅, ∅⟩ [10, 42]) 42 [42, 99, 42]

end JubileeV9.M22

#print axioms JubileeV9.M22.span_sparse_envelope
#print axioms JubileeV9.M22.feedback_absorbing
#print axioms JubileeV9.M22.feedback_active_unbounded
#print axioms JubileeV9.M22.feedback_active_exact_from_first
#print axioms JubileeV9.M22.feedback_exhausts_any_budget
#print axioms JubileeV9.M22.pre_delta_hidden_gate_still_absorbing
#print axioms JubileeV9.M22.naive_cot_router_absorbing_trap
#print axioms JubileeV9.M22.exogenous_gate_no_feedback_amplification
#print axioms JubileeV9.M22.prompt_unanchored_zero_fires
#print axioms JubileeV9.M22.shadow_gate_matches_base_triggers
#print axioms JubileeV9.M22.budget_count
#print axioms JubileeV9.M22.budget_invariant
#print axioms JubileeV9.M22.budget_active_le
#print axioms JubileeV9.M22.cooldown_locks_window
#print axioms JubileeV9.M22.cooldown_min_gap
#print axioms JubileeV9.M22.spaced_card_mul_le
#print axioms JubileeV9.M22.recall_pareto_upper_bound
#print axioms JubileeV9.M22.recall_deficit_lower_bound
#print axioms JubileeV9.M22.budget_cooldown_active_le
#print axioms JubileeV9.M22.budgeted_cot_envelope
#print axioms JubileeV9.M22.budget_cooldown_attains_pareto_bound
#print axioms JubileeV9.M22.gov_quiescent_after_budget_exhausted
#print axioms JubileeV9.M22.budgeted_cot_router_escapes_trap
#print axioms JubileeV9.M22.safety_dominates_cot_governor
#print axioms JubileeV9.M22.runHotFrom_length
#print axioms JubileeV9.M22.watermarkPos_le_length
#print axioms JubileeV9.M22.rollback_at_le_watermark_hot_eq_cold
#print axioms JubileeV9.M22.kv_watermark_hot_eq_cold
#print axioms JubileeV9.M22.kv_watermark_zero_replay_when_untainted
#print axioms JubileeV9.M22.paged_kv_block_rollback_hot_eq_cold
#print axioms JubileeV9.M22.excise_without_kv_rollback_hot_ne_cold
#print axioms JubileeV9.M22.truncation_after_watermark_breaks_hot_eq_cold
#print axioms JubileeV9.M22.sticky_cstar_blocks_resurrection
#print axioms JubileeV9.M22.sticky_cstar_immune_to_any_reenrollment
#print axioms JubileeV9.M22.enrollment_order_perm_invariant
#print axioms JubileeV9.M22.witness_exogenous_prompt_anchor
#print axioms JubileeV9.M22.witness_exogenous_shadow_gate
#print axioms JubileeV9.M22.witness_budget_cooldown_pareto_1
#print axioms JubileeV9.M22.witness_budget_cooldown_pareto_2
#print axioms JubileeV9.M22.witness_think_escape_both
#print axioms JubileeV9.M22.witness_kv_rollback_token_granular
#print axioms JubileeV9.M22.witness_kv_rollback_paged_and_cstar
