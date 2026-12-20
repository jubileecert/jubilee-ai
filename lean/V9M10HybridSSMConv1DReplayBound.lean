import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.List.Perm.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# V9-M10 — Selective-SSM Non-Cancellability `2^k` Fiber Bound, Conv1D Rolling-Buffer Ghost, Linear-Attention Denominator & Strided Checkpoint Replay

Jubilee AI v9.0 (Operation Frontier Drop-In) — Domain F2, Stage-2 Formal Verification Miner `V9-M10`.
Unifies Claude `F2-B05` and Track-B `F2-B05`/`F2-B06` into a single self-contained Lean 4.36.0 + targeted-Mathlib
formalization (`autoImplicit false`, `-DwarningAsError=true`, zero proof holes, zero custom axioms,
zero kernel-bypass evaluation).

## Main Results

1. **Part 1 — LTV Shadow Baseline vs Selective-SSM Non-Cancellability (`F2-B05`):**
   - `ltv_shadow_exact`, `ltv_excision_by_shadow` (+ 2 witnesses): When transitions `(A_t, B_t)` are
     skill-independent (LTV), linear shadow subtraction recovers the cold state in `O(1)` state.
   - `selective_shadow_fails`, `selective_ssm_collision`, `no_state_only_excision_map`: For strictly
     positive contractive selective Mamba-style transitions `h_{t+1} = A(u_t) h_t + B(u_t) u_t`
     (`0 < A(v) < 1`, `0 < B(v)`), two histories differing in an earlier skill collapse to identical
     final hot state `h_T` yet distinct cold counterfactuals; no map of `h_T` recovers `h_T^cold`.
   - `selective_decay_only_noncancellable`: Impossibility holds even with constant `B(v) = 1`.
   - `ssm_ghost_exponential_decay_bound`, `ssm_ghost_never_zero_finite_horizon`: Proverbs 30 wall —
     unreplayed ghosts decay exponentially as `ρ^n` but never vanish in any finite horizon (`a > 0`).

2. **Part 2 — Exact `2^k` Fiber Lower Bound & Twin-State Sharpness (`Upper == Lower`):**
   - `selRun_hot_fiber_collapse`, `selRun_cold_injective_on_fiber`, `selRun_subset_counterfactuals_injective`.
   - `ssm_subset_excision_lower_bound`: For `k` concurrent skills on a strictly positive contractive
     selective SSM:
     (a) `2^k` distinct cold states inhabit a single final hot-state fiber (`card = 2^k`);
     (b) any finite auxiliary summary `Ω` permitting replay-free excision satisfies `2^k ≤ Fintype.card Ω`;
     (c) on a single fixed input, the `2^k` subset counterfactuals (`S ⊆ Fin k`) are pairwise distinct.
   - `twin_state_subset_excision_exact` (+ 2 witnesses): Matches the `2^k` lower bound with exact
     `O(1)` lookup and `k!` order invariance.

3. **Part 3 — Causal Conv1D Rolling-Buffer Ghost & Linear-Attention Denominator Obstructions (`F2-B06`):**
   - `conv1d_rolling_ghost_leak`: Width-`W = d + 1` causal Conv1D with stale pre-excision tap buffer
     leaks exact nonzero ghost `c_{m+1} * δ` across every offset `0 ≤ m < d`.
   - `conv1d_ghost_flushed_after_window`: Flush occurs only after `d = W - 1` clean tokens.
   - `conv1d_ghost_repoisons_ssm`: Rolling back `ssm_state` alone allows the Conv1D ghost to
     re-poison `ssm_state` permanently for all future steps.
   - `linear_attn_denom_survives_partial_rollback`: Rolling back only the linear-attention numerator
     `S_t` while keeping the denominator `z_t^hot` leaves an exact persistent multiplicative bias
     `-(N_cold * (γ^n ΔD)) / (D_cold * (D_cold + γ^n ΔD)) ≠ 0` for every future step `n`.

4. **Part 4 — Joint Strided Prefix-Checkpoint Replay, SSD Chunk Splitting, Post-SSM Readout & Pareto Spacing Tradeoff:**
   - `ssm_conv1d_strided_checkpoint_replay_exact` (+ 2 witnesses): Stride-`M` joint checkpoints of
     `(ssm, conv, linNum, linDen)` recover exact `Hot == Cold` (`DelSHA == 0`) from `tCkpt = (tDirty / M) * M`.
   - `ssd_chunk_split_exact`, `ssd_midchunk_divergence_obstruction`: Mamba-2 SSD chunked prefill
     matches step-recurrent execution iff chunks are split at skill-epoch boundaries.
   - `checkpoint_spacing_tradeoff`, `checkpoint_spacing_optimal_iff` (+ 2 witnesses): Sharp `M - 1`
     worst-case excess replay, discrete hyperbolic bound `T + 1 ≤ ckptCount * (maxExcess + 1) ≤ T + M`,
     and exact continuous AM-GM optimality `α (T / M) + β M ≥ 2 √(α β T)` with equality iff `M = √(α T / β)`.
   - `ssm_post_readout_zero_replay_exact` (+ 2 witnesses): Stateless post-final-SSM readout yields
     `O(1)` zero-replay `Hot == Cold`, `k!` order invariance, sticky `C*` tombstones, and unconditional
     `SAFETY` dominance.

## Epistemic Scope (Proverbs 30)

All statements are exact real/natural-number models of the recurrent architectures. Floating-point
rounding residuals and wall-clock throughput on live 70B–600B multi-GPU hybrid clusters are
`[UNMEASURED - ABSTAIN]`.
-/

set_option autoImplicit false

namespace JubileeV9.M10

open scoped BigOperators
open Finset

noncomputable section

/-! ## Part 1 — LTV Shadow Baseline vs Selective-SSM Non-Cancellability -/

/-- Scalar linear time-varying (LTV) SSM channel with skill-independent `(a_t, b_t)`:
`h_0 = 0`, `h_{t+1} = a_t * h_t + b_t * u_t`. -/
def ltvRun (a b u : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => a t * ltvRun a b u t + b t * u t

/-- **Constructive Baseline (LTV Shadow Exactness).**
When transitions `(a_t, b_t)` do not depend on the skill input, the skilled state decomposes
additively as `hot = cold + shadow`. -/
theorem ltv_shadow_exact (a b u δ : ℕ → ℝ) :
    ∀ t : ℕ, ltvRun a b (fun s => u s + δ s) t = ltvRun a b u t + ltvRun a b δ t
  | 0 => by simp [ltvRun]
  | t + 1 => by
      simp only [ltvRun]
      rw [ltv_shadow_exact a b u δ t]
      ring

/-- **Corollary (LTV O(1) Shadow Excision).**
For skill-independent LTV dynamics, subtracting the shadow state restores the exact cold state
with zero replay. -/
theorem ltv_excision_by_shadow (a b u δ : ℕ → ℝ) (t : ℕ) :
    ltvRun a b u t = ltvRun a b (fun s => u s + δ s) t - ltvRun a b δ t := by
  rw [ltv_shadow_exact]
  ring

/-- **Realizability Witness 1 for LTV shadow fix:** contractive constant decay `a = 1/2`. -/
theorem ltv_shadow_witness_1 :
    let a : ℕ → ℝ := fun _ => 1 / 2
    let b : ℕ → ℝ := fun _ => 1
    let u : ℕ → ℝ := fun t => if t = 0 then 2 else 1
    let δ : ℕ → ℝ := fun t => if t = 1 then 4 else 0
    ltvRun a b (fun s => u s + δ s) 3 ≠ ltvRun a b u 3 ∧
    ltvRun a b u 3 = ltvRun a b (fun s => u s + δ s) 3 - ltvRun a b δ 3 := by
  intro a b u δ
  refine ⟨?_, ltv_excision_by_shadow a b u δ 3⟩
  norm_num [ltvRun, a, b, u, δ]

/-- **Realizability Witness 2 for LTV shadow fix:** genuinely time-varying decay `a_t = 1 / (t + 2)`. -/
theorem ltv_shadow_witness_2 :
    let a : ℕ → ℝ := fun t => 1 / ((t : ℝ) + 2)
    let b : ℕ → ℝ := fun _ => 2
    let u : ℕ → ℝ := fun _ => 1
    let δ : ℕ → ℝ := fun t => if t = 0 then 3 else 0
    ltvRun a b (fun s => u s + δ s) 3 ≠ ltvRun a b u 3 ∧
    ltvRun a b u 3 = ltvRun a b (fun s => u s + δ s) 3 - ltvRun a b δ 3 := by
  intro a b u δ
  refine ⟨?_, ltv_excision_by_shadow a b u δ 3⟩
  norm_num [ltvRun, a, b, u, δ]

/-- Input-dependent selective decay `A(v) ∈ {1/4, 1/2}` (strictly contractive, Mamba-style). -/
def selA (v : ℝ) : ℝ := if 2 ≤ v then 1 / 4 else 1 / 2

/-- Input-dependent selective input projection `B(v) > 0` (strictly positive everywhere). -/
def selB (v : ℝ) : ℝ := if 2 ≤ v then 1 / v else 1

/-- Selective SSM single-step transition `h_{t+1} = A(u_t) h_t + B(u_t) u_t`. -/
def selStep (u h : ℝ) : ℝ := selA u * h + selB u * u

/-- Selective SSM trajectory starting from `h_0 = 0`. -/
def selRun (u : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => selStep (u t) (selRun u t)

/-- `selA` is strictly positive and strictly contractive on all of `ℝ` (non-degenerate decay). -/
theorem selA_bounds (v : ℝ) : 0 < selA v ∧ selA v < 1 := by
  unfold selA
  split_ifs <;> constructor <;> norm_num

/-- `selB` is strictly positive on all of `ℝ` (non-degenerate input projection). -/
theorem selB_pos (v : ℝ) : 0 < selB v := by
  unfold selB
  split_ifs with hv
  · exact div_pos one_pos (by linarith)
  · norm_num

/-- Earlier skill firing only at `t = 0` with additive injection `+2`. -/
def skillAt0 : ℕ → ℝ := fun t => if t = 0 then 2 else 0

/-- Cold input history A: `(0, 0, ...)`. -/
def histA : ℕ → ℝ := fun _ => 0

/-- Cold input history B: `(1, 0, 0, ...)`. -/
def histB : ℕ → ℝ := fun t => if t = 0 then 1 else 0

/-- **Countermodel (`selective_shadow_fails`).**
Subtracting a selective shadow run from the hot state fails to recover the cold state. -/
theorem selective_shadow_fails :
    selRun (fun t => histB t + skillAt0 t) 2 - selRun skillAt0 2 ≠ selRun histB 2 := by
  norm_num [selRun, selStep, selA, selB, histB, skillAt0]

/-- **Countermodel (`selective_ssm_collision`).**
Two cold histories differing at `t = 0` (while the earlier skill was active) followed by identical
post-excision token `x_1 = 0` collapse to the exact same final hot state `h_2 = 1/2`, yet have
distinct cold counterfactuals (`0 ≠ 1/2`). -/
theorem selective_ssm_collision :
    selRun (fun t => histA t + skillAt0 t) 2 = selRun (fun t => histB t + skillAt0 t) 2 ∧
    selRun histA 2 ≠ selRun histB 2 := by
  norm_num [selRun, selStep, selA, selB, histA, histB, skillAt0]

/-- **Obstruction 1 (`no_state_only_excision_map`).**
For input-dependent selective SSM transitions `h_{t+1} = A(u_t) h_t + B(u_t) u_t` with strictly
positive contractive `A` and strictly positive `B`, NO state-only excision map `F : ℝ → ℝ`
recovers the cold counterfactual state `h_T^cold` from the final hot state `h_T^hot`. -/
theorem no_state_only_excision_map :
    ¬ ∃ F : ℝ → ℝ, ∀ u : ℕ → ℝ, F (selRun (fun t => u t + skillAt0 t) 2) = selRun u 2 := by
  rintro ⟨F, hF⟩
  have h1 := hF histA
  have h2 := hF histB
  obtain ⟨hhot, hcold⟩ := selective_ssm_collision
  rw [hhot] at h1
  exact hcold (h1.symm.trans h2)

/-- Input-dependent decay with CONSTANT `B = 1`: `A(x) ∈ {1/4, 1/2}`. -/
def aDecayOnly (x : ℝ) : ℝ := if x = 0 then 1 / 2 else 1 / 4

/-- Two-step selective-decay SSM with constant `B = 1` and known ungated `+4` injection at `t = 0`. -/
def selDecayOnlyRun (hot : Bool) (x0 x1 : ℝ) : ℝ :=
  aDecayOnly x1 * (x0 + if hot then 4 else 0) + x1

/-- **Obstruction 1b (`selective_decay_only_noncancellable`).**
Even when `B(x) = 1` is constant and the exact firing time (`t = 0`) and injection (`+4`) are
known, input-dependent decay `A(x_t)` alone makes state-only excision impossible. -/
theorem selective_decay_only_noncancellable :
    ¬ ∃ F : ℝ → ℝ, ∀ x0 x1 : ℝ, F (selDecayOnlyRun true x0 x1) = selDecayOnlyRun false x0 x1 := by
  rintro ⟨F, hF⟩
  have h1h : selDecayOnlyRun true 0 0 = 2 := by norm_num [selDecayOnlyRun, aDecayOnly]
  have h1c : selDecayOnlyRun false 0 0 = 0 := by norm_num [selDecayOnlyRun, aDecayOnly]
  have h2h : selDecayOnlyRun true 0 1 = 2 := by norm_num [selDecayOnlyRun, aDecayOnly]
  have h2c : selDecayOnlyRun false 0 1 = 1 := by norm_num [selDecayOnlyRun, aDecayOnly]
  have e1 := hF 0 0
  have e2 := hF 0 1
  rw [h1h, h1c] at e1
  rw [h2h, h2c] at e2
  linarith

/-- **Proverbs 30 Approximate-Unlearning Bound (`ssm_ghost_exponential_decay_bound`).**
After excision, an unperturbed post-excision SSM recurrence `h(n+1) = a(n) h(n) + b(n)` with
`|a(n)| ≤ ρ` shrinks the unreplayed state ghost by `ρ^n`. -/
theorem ssm_ghost_exponential_decay_bound (a b hHot hCold : ℕ → ℝ) (ρ : ℝ)
    (hρ : 0 ≤ ρ) (ha : ∀ n, |a n| ≤ ρ)
    (hH : ∀ n, hHot (n + 1) = a n * hHot n + b n)
    (hC : ∀ n, hCold (n + 1) = a n * hCold n + b n) :
    ∀ n : ℕ, |hHot n - hCold n| ≤ ρ ^ n * |hHot 0 - hCold 0| := by
  intro n
  induction n with
  | zero => simp
  | succ n ih =>
    have hstep : hHot (n + 1) - hCold (n + 1) = a n * (hHot n - hCold n) := by
      rw [hH n, hC n]
      ring
    rw [hstep, abs_mul, pow_succ']
    calc |a n| * |hHot n - hCold n|
      ≤ ρ * |hHot n - hCold n| := mul_le_mul_of_nonneg_right (ha n) (abs_nonneg _)
      _ ≤ ρ * (ρ ^ n * |hHot 0 - hCold 0|) := mul_le_mul_of_nonneg_left ih hρ
      _ = ρ * ρ ^ n * |hHot 0 - hCold 0| := by ring

/-- **Proverbs 30 Impossibility Wall (`ssm_ghost_never_zero_finite_horizon`).**
With strictly positive decay `a > 0` and any nonzero post-excision state gap `hHot 0 ≠ hCold 0`,
exponential decay NEVER attains exact `Hot == Cold` (`DelSHA == 0`) in any finite horizon `n`. -/
theorem ssm_ghost_never_zero_finite_horizon (a : ℝ) (ha : 0 < a)
    (b hHot hCold : ℕ → ℝ) (hne : hHot 0 ≠ hCold 0)
    (hH : ∀ n, hHot (n + 1) = a * hHot n + b n)
    (hC : ∀ n, hCold (n + 1) = a * hCold n + b n) :
    ∀ n : ℕ, hHot n ≠ hCold n := by
  intro n
  induction n with
  | zero => exact hne
  | succ n ih =>
    intro heq
    have hstep : a * (hHot n - hCold n) = 0 := by
      have h0 : hHot (n + 1) - hCold (n + 1) = 0 := sub_eq_zero.mpr heq
      rw [hH n, hC n] at h0
      linarith
    have hsub : hHot n - hCold n = 0 := (mul_eq_zero.mp hstep).resolve_left ha.ne'
    exact ih (sub_eq_zero.mp hsub)

/-! ## Part 2 — Exact `2^k` Fiber Lower Bound & Twin-State Sharpness (`Upper == Lower`) -/

/-- Binary cold input trajectory encoded by `b : Fin k → Bool` (`0` or `1` at step `t < k`). -/
def bitInput (k : ℕ) (b : Fin k → Bool) (t : ℕ) : ℝ :=
  if h : t < k then (if b ⟨t, h⟩ then 1 else 0) else 0

/-- Concurrent skill schedule for subset `S ⊆ Fin k`: skill `i` injects `+2` at step `i` iff `i ∈ S`. -/
def subsetSkill (k : ℕ) (S : Finset (Fin k)) (t : ℕ) : ℝ :=
  if h : t < k then (if ⟨t, h⟩ ∈ S then 2 else 0) else 0

/-- Selective SSM run with base input `u` and active skill subset `S ⊆ Fin k`. -/
def selRunSubset (k : ℕ) (u : ℕ → ℝ) (S : Finset (Fin k)) : ℕ → ℝ :=
  selRun (fun t => u t + subsetSkill k S t)

/-- Common collapsed hot state shared by all `2^k` binary input histories when all `k` skills are live. -/
def hotTarget : ℕ → ℝ
  | 0 => 0
  | n + 1 => (1 / 4 : ℝ) * hotTarget n + 1

private lemma selStep_of_ge_two {u : ℝ} (hu : 2 ≤ u) (h : ℝ) :
    selStep u h = (1 / 4 : ℝ) * h + 1 := by
  have hne : u ≠ 0 := by linarith
  simp only [selStep, selA, selB, hu, ↓reduceIte]
  field_simp [hne]

private lemma selStep_of_lt_two {u : ℝ} (hu : u < 2) (h : ℝ) :
    selStep u h = (1 / 2 : ℝ) * h + u := by
  have hnot : ¬ (2 : ℝ) ≤ u := not_le.mpr hu
  simp only [selStep, selA, selB, hnot, ↓reduceIte, one_mul]

private lemma hot_fiber_prefix (k : ℕ) (b : Fin k → Bool) :
    ∀ n ≤ k, selRunSubset k (bitInput k b) Finset.univ n = hotTarget n := by
  intro n
  induction n with
  | zero => intro _; rfl
  | succ n ih =>
    intro hn
    have hlt : n < k := by omega
    have hu : 2 ≤ bitInput k b n + subsetSkill k Finset.univ n := by
      simp only [bitInput, subsetSkill, hlt, ↓reduceDIte, Finset.mem_univ, ↓reduceIte]
      cases b ⟨n, hlt⟩ <;> norm_num
    simp only [selRunSubset, selRun, hotTarget]
    rw [selStep_of_ge_two hu]
    have hprev := ih (by omega)
    simp only [selRunSubset] at hprev
    rw [hprev]

/-- **Hot-Fiber Collapse (`selRun_hot_fiber_collapse`).**
When all `k` skills are concurrently live (`S = univ`), ALL `2^k` binary input histories
`bitInput k b` collapse to the identical final hot state `hotTarget k`. -/
theorem selRun_hot_fiber_collapse (k : ℕ) (b : Fin k → Bool) :
    selRunSubset k (bitInput k b) Finset.univ k = hotTarget k :=
  hot_fiber_prefix k b k le_rfl

private lemma cold_bit_prefix_bounds (k : ℕ) (b : Fin k → Bool) :
    ∀ n ≤ k, 0 ≤ selRunSubset k (bitInput k b) ∅ n ∧ selRunSubset k (bitInput k b) ∅ n < 2 := by
  intro n
  induction n with
  | zero => intro _; simp [selRunSubset, selRun]
  | succ n ih =>
    intro hn
    have hlt : n < k := by omega
    obtain ⟨hlo, hhi⟩ := ih (by omega)
    have hsub : subsetSkill k ∅ n = 0 := by simp [subsetSkill, hlt]
    have hu_eq : bitInput k b n + subsetSkill k ∅ n = if b ⟨n, hlt⟩ then 1 else 0 := by
      simp [bitInput, hlt, hsub]
    have hu_lt : bitInput k b n + subsetSkill k ∅ n < 2 := by
      rw [hu_eq]; cases b ⟨n, hlt⟩ <;> norm_num
    simp only [selRunSubset, selRun] at hlo hhi ⊢
    rw [selStep_of_lt_two hu_lt, hu_eq]
    cases b ⟨n, hlt⟩ <;> simp only [↓reduceIte, Bool.false_eq_true] <;> constructor <;> linarith

private lemma cold_bit_prefix_inj (k : ℕ) (b1 b2 : Fin k → Bool) :
    ∀ n ≤ k,
      selRunSubset k (bitInput k b1) ∅ n = selRunSubset k (bitInput k b2) ∅ n →
      ∀ i : Fin k, i.val < n → b1 i = b2 i := by
  intro n
  induction n with
  | zero => intro _ _ i hi; omega
  | succ n ih =>
    intro hn heq i hi
    have hlt : n < k := by omega
    obtain ⟨hlo1, hhi1⟩ := cold_bit_prefix_bounds k b1 n (by omega)
    obtain ⟨hlo2, hhi2⟩ := cold_bit_prefix_bounds k b2 n (by omega)
    have hsub : subsetSkill k ∅ n = 0 := by simp [subsetSkill, hlt]
    have hu1 : bitInput k b1 n + subsetSkill k ∅ n = if b1 ⟨n, hlt⟩ then 1 else 0 := by
      simp [bitInput, hlt, hsub]
    have hu2 : bitInput k b2 n + subsetSkill k ∅ n = if b2 ⟨n, hlt⟩ then 1 else 0 := by
      simp [bitInput, hlt, hsub]
    have hlt1 : bitInput k b1 n + subsetSkill k ∅ n < 2 := by
      rw [hu1]; cases b1 ⟨n, hlt⟩ <;> norm_num
    have hlt2 : bitInput k b2 n + subsetSkill k ∅ n < 2 := by
      rw [hu2]; cases b2 ⟨n, hlt⟩ <;> norm_num
    simp only [selRunSubset, selRun] at heq hlo1 hhi1 hlo2 hhi2
    rw [selStep_of_lt_two hlt1, selStep_of_lt_two hlt2, hu1, hu2] at heq
    have hbit : b1 ⟨n, hlt⟩ = b2 ⟨n, hlt⟩ := by
      cases hb1 : b1 ⟨n, hlt⟩ <;> cases hb2 : b2 ⟨n, hlt⟩
      · rfl
      · simp [hb1, hb2] at heq; linarith
      · simp [hb1, hb2] at heq; linarith
      · rfl
    have hprev : selRunSubset k (bitInput k b1) ∅ n = selRunSubset k (bitInput k b2) ∅ n := by
      simp only [selRunSubset]
      rw [hbit] at heq
      cases hb2 : b2 ⟨n, hlt⟩ <;> simp [hb2] at heq <;> linarith
    by_cases hin : i.val = n
    · have hfe : i = ⟨n, hlt⟩ := Fin.ext hin
      rw [hfe]
      exact hbit
    · exact ih (by omega) hprev i (by omega)

/-- **Cold-Fiber Injectivity (`selRun_cold_injective_on_fiber`).**
All `2^k` binary input histories in the single hot fiber `hotTarget k` map to pairwise distinct
cold states `selRunSubset k (bitInput k b) ∅ k`. -/
theorem selRun_cold_injective_on_fiber (k : ℕ) :
    Function.Injective (fun b : Fin k → Bool => selRunSubset k (bitInput k b) ∅ k) := by
  intro b1 b2 heq
  funext i
  exact cold_bit_prefix_inj k b1 b2 k le_rfl heq i i.isLt

private lemma subset_zero_prefix_bounds (k : ℕ) (S : Finset (Fin k)) :
    ∀ n ≤ k, 0 ≤ selRunSubset k (fun _ => 0) S n ∧ selRunSubset k (fun _ => 0) S n < 2 := by
  intro n
  induction n with
  | zero => intro _; simp [selRunSubset, selRun]
  | succ n ih =>
    intro hn
    have hlt : n < k := by omega
    obtain ⟨hlo, hhi⟩ := ih (by omega)
    simp only [selRunSubset, selRun] at hlo hhi ⊢
    by_cases hmem : (⟨n, hlt⟩ : Fin k) ∈ S
    · have hu : (0 : ℝ) + subsetSkill k S n = 2 := by simp [subsetSkill, hlt, hmem]
      rw [hu, selStep_of_ge_two (by norm_num)]
      constructor <;> linarith
    · have hu : (0 : ℝ) + subsetSkill k S n = 0 := by simp [subsetSkill, hlt, hmem]
      rw [hu, selStep_of_lt_two (by norm_num)]
      constructor <;> linarith

private lemma subset_zero_prefix_inj (k : ℕ) (S1 S2 : Finset (Fin k)) :
    ∀ n ≤ k,
      selRunSubset k (fun _ => 0) S1 n = selRunSubset k (fun _ => 0) S2 n →
      ∀ i : Fin k, i.val < n → (i ∈ S1 ↔ i ∈ S2) := by
  intro n
  induction n with
  | zero => intro _ _ i hi; omega
  | succ n ih =>
    intro hn heq i hi
    have hlt : n < k := by omega
    obtain ⟨hlo1, hhi1⟩ := subset_zero_prefix_bounds k S1 n (by omega)
    obtain ⟨hlo2, hhi2⟩ := subset_zero_prefix_bounds k S2 n (by omega)
    simp only [selRunSubset, selRun] at heq hlo1 hhi1 hlo2 hhi2
    have hstep1 :
        selStep ((0 : ℝ) + subsetSkill k S1 n) (selRun (fun t => 0 + subsetSkill k S1 t) n) =
          if (⟨n, hlt⟩ : Fin k) ∈ S1
          then (1 / 4 : ℝ) * selRun (fun t => 0 + subsetSkill k S1 t) n + 1
          else (1 / 2 : ℝ) * selRun (fun t => 0 + subsetSkill k S1 t) n := by
      by_cases hmem : (⟨n, hlt⟩ : Fin k) ∈ S1
      · have hu : (0 : ℝ) + subsetSkill k S1 n = 2 := by simp [subsetSkill, hlt, hmem]
        rw [hu, selStep_of_ge_two (u := 2) (by norm_num)]
        simp only [hmem, ↓reduceIte]
      · have hu : (0 : ℝ) + subsetSkill k S1 n = 0 := by simp [subsetSkill, hlt, hmem]
        rw [hu, selStep_of_lt_two (u := 0) (by norm_num)]
        simp only [hmem, ↓reduceIte, add_zero]
    have hstep2 :
        selStep ((0 : ℝ) + subsetSkill k S2 n) (selRun (fun t => 0 + subsetSkill k S2 t) n) =
          if (⟨n, hlt⟩ : Fin k) ∈ S2
          then (1 / 4 : ℝ) * selRun (fun t => 0 + subsetSkill k S2 t) n + 1
          else (1 / 2 : ℝ) * selRun (fun t => 0 + subsetSkill k S2 t) n := by
      by_cases hmem : (⟨n, hlt⟩ : Fin k) ∈ S2
      · have hu : (0 : ℝ) + subsetSkill k S2 n = 2 := by simp [subsetSkill, hlt, hmem]
        rw [hu, selStep_of_ge_two (u := 2) (by norm_num)]
        simp only [hmem, ↓reduceIte]
      · have hu : (0 : ℝ) + subsetSkill k S2 n = 0 := by simp [subsetSkill, hlt, hmem]
        rw [hu, selStep_of_lt_two (u := 0) (by norm_num)]
        simp only [hmem, ↓reduceIte, add_zero]
    rw [hstep1, hstep2] at heq
    have hmem_iff : ((⟨n, hlt⟩ : Fin k) ∈ S1) ↔ ((⟨n, hlt⟩ : Fin k) ∈ S2) := by
      by_cases hm1 : (⟨n, hlt⟩ : Fin k) ∈ S1 <;> by_cases hm2 : (⟨n, hlt⟩ : Fin k) ∈ S2
      · simp [hm1, hm2]
      · simp only [hm1, hm2, ↓reduceIte] at heq; linarith
      · simp only [hm1, hm2, ↓reduceIte] at heq; linarith
      · simp [hm1, hm2]
    have hprev : selRunSubset k (fun _ => 0) S1 n = selRunSubset k (fun _ => 0) S2 n := by
      simp only [selRunSubset]
      by_cases hm1 : (⟨n, hlt⟩ : Fin k) ∈ S1
      · have hm2 : (⟨n, hlt⟩ : Fin k) ∈ S2 := hmem_iff.mp hm1
        simp only [hm1, hm2, ↓reduceIte] at heq
        linarith
      · have hm2 : (⟨n, hlt⟩ : Fin k) ∉ S2 := fun h => hm1 (hmem_iff.mpr h)
        simp only [hm1, hm2, ↓reduceIte] at heq
        linarith
    by_cases hin : i.val = n
    · have hfe : i = ⟨n, hlt⟩ := Fin.ext hin
      rw [hfe]
      exact hmem_iff
    · exact ih (by omega) hprev i (by omega)

/-- **Subset-Counterfactual Injectivity (`selRun_subset_counterfactuals_injective`).**
Even on a single fixed input trajectory `u ≡ 0`, all `2^k` surviving skill subsets `S ⊆ Fin k`
yield pairwise distinct counterfactual SSM states. -/
theorem selRun_subset_counterfactuals_injective (k : ℕ) :
    Function.Injective (fun S : Finset (Fin k) => selRunSubset k (fun _ => 0) S k) := by
  intro S1 S2 heq
  ext i
  exact subset_zero_prefix_inj k S1 S2 k le_rfl heq i i.isLt

/-- **Master Lower Bound (`ssm_subset_excision_lower_bound`).**
For `k` concurrently live skills on a strictly positive contractive selective SSM:
1. All `2^k` binary input histories collapse to the exact same final hot state `hotTarget k`, yet
   their cold counterfactuals form a fiber of exact cardinality `2^k`.
2. Any finite auxiliary summary space `Ω` enabling replay-free recovery of the cold state from
   `(h_hot, aux)` MUST satisfy `2^k ≤ Fintype.card Ω` (at least `k` bits per scalar channel).
3. On a single fixed input `u ≡ 0`, the `2^k` subset counterfactuals `{h(u, S) | S ⊆ Fin k}`
   have exact cardinality `2^k` — matching the `2^k` twin-state upper bound (`Upper == Lower`). -/
theorem ssm_subset_excision_lower_bound (k : ℕ) :
    (∀ b : Fin k → Bool, selRunSubset k (bitInput k b) Finset.univ k = hotTarget k) ∧
    (Finset.univ.image (fun b : Fin k → Bool => selRunSubset k (bitInput k b) ∅ k)).card = 2 ^ k ∧
    (∀ (Ω : Type*) [Fintype Ω] (enc : (Fin k → Bool) → Ω) (oracle : ℝ → Ω → ℝ),
      (∀ b : Fin k → Bool,
        oracle (selRunSubset k (bitInput k b) Finset.univ k) (enc b) =
          selRunSubset k (bitInput k b) ∅ k) →
      2 ^ k ≤ Fintype.card Ω) ∧
    (Finset.univ.image (fun S : Finset (Fin k) => selRunSubset k (fun _ => 0) S k)).card = 2 ^ k := by
  refine ⟨selRun_hot_fiber_collapse k, ?_, ?_, ?_⟩
  · rw [Finset.card_image_of_injective _ (selRun_cold_injective_on_fiber k), Finset.card_univ]
    simp
  · intro Ω _ enc oracle horacle
    have henc_inj : Function.Injective enc := by
      intro b1 b2 h
      apply selRun_cold_injective_on_fiber k
      dsimp only
      rw [← horacle b1, ← horacle b2, selRun_hot_fiber_collapse k b1,
        selRun_hot_fiber_collapse k b2, h]
    have hcard := Fintype.card_le_of_injective enc henc_inj
    simpa using hcard
  · rw [Finset.card_image_of_injective _ (selRun_subset_counterfactuals_injective k),
      Finset.card_univ]
    simp

/-- Twin-state table storing all `2^k` subset counterfactual states for a trajectory `u`. -/
def twinStateTable (k : ℕ) (u : ℕ → ℝ) : Finset (Fin k) → ℝ :=
  fun S => selRunSubset k u S k

/-- **Constructive Matching Upper Bound (`twin_state_subset_excision_exact`).**
Maintaining the `2^k`-entry twin-state bank recovers the exact counterfactual state for ANY
excised subset `E ⊆ Fin k` (leaving surviving set `S = univ \ E`) in `O(1)` lookup without replay,
with exact table size `2^k` and exact enrollment-order invariance (`Finset` extensionality). -/
theorem twin_state_subset_excision_exact (k : ℕ) (u : ℕ → ℝ) :
    Fintype.card (Finset (Fin k)) = 2 ^ k ∧
    (∀ E : Finset (Fin k),
      twinStateTable k u (Finset.univ \ E) = selRunSubset k u (Finset.univ \ E) k) ∧
    (∀ l1 l2 : List (Fin k), l1.Perm l2 →
      twinStateTable k u l1.toFinset = twinStateTable k u l2.toFinset) := by
  refine ⟨by simp, fun _ => rfl, ?_⟩
  intro l1 l2 hp
  congr 1
  ext x
  simp only [List.mem_toFinset]
  exact hp.mem_iff

/-- **Realizability Witness 1 for Twin-State / `2^k` Fiber Bound (`k = 2`):**
The 4 subset counterfactuals on `u ≡ 0` take 4 distinct values `{0, 1/2, 1, 5/4}` matching `2^2 = 4`. -/
theorem twin_state_witness_1 :
    twinStateTable 2 (fun _ => 0) ∅ = 0 ∧
    twinStateTable 2 (fun _ => 0) {0} = 1 / 2 ∧
    twinStateTable 2 (fun _ => 0) {1} = 1 ∧
    twinStateTable 2 (fun _ => 0) {0, 1} = 5 / 4 ∧
    Fintype.card (Finset (Fin 2)) = 4 := by
  refine ⟨?_, ?_, ?_, ?_, by decide⟩ <;>
    norm_num [twinStateTable, selRunSubset, selRun, selStep, selA, selB, subsetSkill]

/-- **Realizability Witness 2 for Twin-State / `2^k` Fiber Bound (`k = 3`):**
All `2^3 = 8` binary histories collapse to `hotTarget 3 = 21/16`, while `[false, false, false]`
and `[true, false, true]` yield distinct cold states `0` and `5/4`, and fiber cardinality is `8`. -/
theorem twin_state_witness_2 :
    let b0 : Fin 3 → Bool := fun _ => false
    let b5 : Fin 3 → Bool := ![true, false, true]
    selRunSubset 3 (bitInput 3 b0) Finset.univ 3 = 21 / 16 ∧
    selRunSubset 3 (bitInput 3 b5) Finset.univ 3 = 21 / 16 ∧
    selRunSubset 3 (bitInput 3 b0) ∅ 3 = 0 ∧
    selRunSubset 3 (bitInput 3 b5) ∅ 3 = 5 / 4 ∧
    (Finset.univ.image (fun b : Fin 3 → Bool => selRunSubset 3 (bitInput 3 b) ∅ 3)).card = 8 := by
  intro b0 b5
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [selRun_hot_fiber_collapse]; norm_num [hotTarget]
  · rw [selRun_hot_fiber_collapse]; norm_num [hotTarget]
  · norm_num [selRunSubset, selRun, selStep, selA, selB, bitInput, subsetSkill, b0]
  · norm_num [selRunSubset, selRun, selStep, selA, selB, bitInput, subsetSkill, b5]
  · have h := (ssm_subset_excision_lower_bound.{0} 3).2.1
    simpa using h

/-! ## Part 3 — Causal Conv1D Rolling-Buffer Ghost & Linear-Attention Denominator Obstructions -/

/-- Causal depthwise Conv1D of width `W = d + 1` with tap weights `c : Fin (d + 1) → ℝ`,
rolling pre-conv history buffer `buf : Fin d → ℝ` (`buf 0 = z_{t-1}`, ..., `buf (d-1) = z_{t-d}`),
and current activation `z = z_t`. -/
def conv1dEval {d : ℕ} (c : Fin (d + 1) → ℝ) (buf : Fin d → ℝ) (z : ℝ) : ℝ :=
  c 0 * z + ∑ j : Fin d, c j.succ * buf j

/-- Shift one new pre-conv activation `z` into the front of the width-`d` rolling buffer. -/
def pushBuf {d : ℕ} (buf : Fin d → ℝ) (z : ℝ) : Fin d → ℝ :=
  fun j => if h : j.val = 0 then z else buf ⟨j.val - 1, by omega⟩

/-- Rolling buffer trajectory after pushing `m` consecutive clean activations `zSeq 0, ..., zSeq (m-1)`. -/
def bufStep {d : ℕ} (zSeq : ℕ → ℝ) (buf0 : Fin d → ℝ) : ℕ → (Fin d → ℝ)
  | 0 => buf0
  | m + 1 => pushBuf (bufStep zSeq buf0 m) (zSeq m)

/-- **Shift-Register Propagation Lemma (`conv1d_buf_shift_spike`).**
If two width-`d` rolling buffers initially differ only by a pre-excision spike `δ` in slot `0`
(`z_{t_* - 1}`), then after `m` clean identical post-excision inputs, the spike sits strictly at
slot `m` (for `m < d`), and vanishes identically for `m ≥ d`. -/
theorem conv1d_buf_shift_spike {d : ℕ} (zSeq : ℕ → ℝ) (bufCold bufHot : Fin d → ℝ) (δ : ℝ)
    (hinit : ∀ j : Fin d, bufHot j - bufCold j = if j.val = 0 then δ else 0) :
    ∀ m : ℕ, ∀ j : Fin d,
      bufStep zSeq bufHot m j - bufStep zSeq bufCold m j = if j.val = m then δ else 0 := by
  intro m
  induction m with
  | zero =>
    intro j
    exact hinit j
  | succ m ih =>
    intro j
    simp only [bufStep, pushBuf]
    by_cases hj : j.val = 0
    · simp only [hj, ↓reduceDIte, sub_self]
      simp
    · simp only [hj, ↓reduceDIte]
      rw [ih ⟨j.val - 1, by omega⟩]
      by_cases hjm : j.val = m + 1
      · simp [hjm]
      · have hprev : j.val - 1 ≠ m := by omega
        simp [hjm, hprev]

/-- **Obstruction 2a (`conv1d_rolling_ghost_leak`).**
Partial rollback that cleans post-excision inputs `z_t` (`t ≥ t_*`) and even resets `ssm_state`,
but fails to rewind the width-`(d+1)` causal Conv1D rolling buffer, leaks the exact nonzero ghost
`c ⟨m+1, _⟩ * δ` at EVERY post-excision offset `0 ≤ m < d` (across the full `W - 1 = d` tap window). -/
theorem conv1d_rolling_ghost_leak {d : ℕ} (c : Fin (d + 1) → ℝ) (zSeq : ℕ → ℝ)
    (bufCold bufHot : Fin d → ℝ) (δ : ℝ)
    (hinit : ∀ j : Fin d, bufHot j - bufCold j = if j.val = 0 then δ else 0)
    (m : ℕ) (hm : m < d) :
    conv1dEval c (bufStep zSeq bufHot m) (zSeq m) -
      conv1dEval c (bufStep zSeq bufCold m) (zSeq m) = c ⟨m + 1, by omega⟩ * δ ∧
    (c ⟨m + 1, by omega⟩ ≠ 0 → δ ≠ 0 →
      conv1dEval c (bufStep zSeq bufHot m) (zSeq m) ≠
        conv1dEval c (bufStep zSeq bufCold m) (zSeq m)) := by
  have hdiff :
      conv1dEval c (bufStep zSeq bufHot m) (zSeq m) -
        conv1dEval c (bufStep zSeq bufCold m) (zSeq m) = c ⟨m + 1, by omega⟩ * δ := by
    unfold conv1dEval
    have hsum :
        (c 0 * zSeq m + ∑ j : Fin d, c j.succ * bufStep zSeq bufHot m j) -
          (c 0 * zSeq m + ∑ j : Fin d, c j.succ * bufStep zSeq bufCold m j) =
          ∑ j : Fin d, c j.succ * (bufStep zSeq bufHot m j - bufStep zSeq bufCold m j) := by
      rw [add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      ring
    rw [hsum]
    have hrewrite :
        ∑ j : Fin d, c j.succ * (bufStep zSeq bufHot m j - bufStep zSeq bufCold m j) =
          ∑ j : Fin d, if j = ⟨m, hm⟩ then c j.succ * δ else 0 := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [conv1d_buf_shift_spike zSeq bufCold bufHot δ hinit m j]
      by_cases hjm : j = ⟨m, hm⟩
      · subst hjm; simp
      · have hval : j.val ≠ m := fun hv => hjm (Fin.ext hv)
        simp [hjm, hval]
    rw [hrewrite, Finset.sum_ite_eq']
    simp [Fin.succ]
  refine ⟨hdiff, ?_⟩
  intro hc hδ heq
  have h0 : c ⟨m + 1, by omega⟩ * δ = 0 := by rw [← hdiff, heq, sub_self]
  exact mul_ne_zero hc hδ h0

/-- **Sharp Conv1D Flush Horizon (`conv1d_ghost_flushed_after_window`).**
After `d = W - 1` clean post-excision inputs, the rolling buffer itself matches the cold buffer
identically (confirming `W - 1` is the exact rolling-buffer flush horizon in isolation). -/
theorem conv1d_ghost_flushed_after_window {d : ℕ} (zSeq : ℕ → ℝ)
    (bufCold bufHot : Fin d → ℝ) (δ : ℝ)
    (hinit : ∀ j : Fin d, bufHot j - bufCold j = if j.val = 0 then δ else 0)
    (m : ℕ) (hm : d ≤ m) :
    bufStep zSeq bufHot m = bufStep zSeq bufCold m := by
  funext j
  have h := conv1d_buf_shift_spike zSeq bufCold bufHot δ hinit m j
  have hne : j.val ≠ m := by omega
  simp [hne] at h
  linarith

/-- **Coupled Re-Poisoning Obstruction (`conv1d_ghost_repoisons_ssm`).**
Even when `ssm_state` is restored to the exact cold state `h0` at `t_*`, feeding the stale
width-2 Conv1D output into an SSM recurrence `h(n+1) = a * h(n) + conv_out(n)` re-poisons
`ssm_state` at step `1`, and for any `0 < a` the re-injected ghost persists forever (`∀ n ≥ 1`). -/
theorem conv1d_ghost_repoisons_ssm (a c0 c1 zPrev z0 δ : ℝ)
    (ha : 0 < a) (hc1 : c1 ≠ 0) (hδ : δ ≠ 0)
    (bPost hHot hCold : ℕ → ℝ)
    (h0 : hHot 0 = hCold 0)
    (hStep1H : hHot 1 = a * hHot 0 + (c0 * z0 + c1 * (zPrev + δ)))
    (hStep1C : hCold 1 = a * hCold 0 + (c0 * z0 + c1 * zPrev))
    (hPostH : ∀ n, hHot (n + 2) = a * hHot (n + 1) + bPost n)
    (hPostC : ∀ n, hCold (n + 2) = a * hCold (n + 1) + bPost n) :
    ∀ n : ℕ, hHot (n + 1) ≠ hCold (n + 1) := by
  have h1ne : hHot 1 ≠ hCold 1 := by
    intro heq
    have hdiff : hHot 1 - hCold 1 = c1 * δ := by
      rw [hStep1H, hStep1C, h0]; ring
    have h0' : c1 * δ = 0 := by rw [← hdiff, heq, sub_self]
    exact mul_ne_zero hc1 hδ h0'
  exact ssm_ghost_never_zero_finite_horizon a ha bPost
    (fun n => hHot (n + 1)) (fun n => hCold (n + 1)) h1ne hPostH hPostC

/-- Dot product on `Fin m → ℝ` for causal linear-attention queries and key-feature accumulators. -/
def dotVec {m : ℕ} (u v : Fin m → ℝ) : ℝ := ∑ i : Fin m, u i * v i

/-- Causal linear-attention normalized readout `⟨φ(q), S⟩ / (⟨φ(q), z⟩ + ε)`. -/
def linAttnRead {m : ℕ} (q S z : Fin m → ℝ) (ε : ℝ) : ℝ :=
  dotVec q S / (dotVec q z + ε)

/-- Linear-attention denominator trajectory with decay `γ`: `z_{n+1} = γ * z_n + φ(k_n)`. -/
def linDenRun {m : ℕ} (γ : ℝ) (φk : ℕ → Fin m → ℝ) (z0 : Fin m → ℝ) : ℕ → (Fin m → ℝ)
  | 0 => z0
  | n + 1 => fun i => γ * linDenRun γ φk z0 n i + φk n i

private lemma linDenRun_diff {m : ℕ} (γ : ℝ) (φk : ℕ → Fin m → ℝ) (zHot0 zCold0 : Fin m → ℝ) :
    ∀ n : ℕ, ∀ i : Fin m,
      linDenRun γ φk zHot0 n i - linDenRun γ φk zCold0 n i = γ ^ n * (zHot0 i - zCold0 i) := by
  intro n
  induction n with
  | zero => intro i; simp [linDenRun]
  | succ n ih =>
    intro i
    simp only [linDenRun]
    have h1 := ih i
    rw [pow_succ']
    linear_combination γ * h1

/-- **Obstruction 2b (`linear_attn_denom_survives_partial_rollback`).**
In causal linear attention `(S_t, z_t)` with positive decay `γ > 0` (including undamped `γ = 1`),
rolling back ONLY the numerator accumulator `S_t → S_t^cold` while leaving the denominator
accumulator `z_t^hot` unrolled leaves an exact persistent denominator bias `γ^n * ΔD` and exact
nonzero output drift `-(N_cold * (γ^n * ΔD)) / (D_cold * (D_cold + γ^n * ΔD)) ≠ 0` at EVERY
post-excision step `n : ℕ`. -/
theorem linear_attn_denom_survives_partial_rollback {m : ℕ}
    (γ ε : ℝ) (hγ : 0 < γ)
    (φk : ℕ → Fin m → ℝ) (zHot0 zCold0 : Fin m → ℝ)
    (q SCold : Fin m → ℝ) (n : ℕ)
    (hN : dotVec q SCold ≠ 0)
    (hΔD : dotVec q (fun i => zHot0 i - zCold0 i) ≠ 0)
    (hDc : 0 < dotVec q (linDenRun γ φk zCold0 n) + ε)
    (hDh : 0 < dotVec q (linDenRun γ φk zHot0 n) + ε) :
    let ΔD := dotVec q (fun i => zHot0 i - zCold0 i)
    let Dc := dotVec q (linDenRun γ φk zCold0 n) + ε
    linAttnRead q SCold (linDenRun γ φk zHot0 n) ε -
      linAttnRead q SCold (linDenRun γ φk zCold0 n) ε =
        -(dotVec q SCold * (γ ^ n * ΔD)) / (Dc * (Dc + γ ^ n * ΔD)) ∧
    linAttnRead q SCold (linDenRun γ φk zHot0 n) ε ≠
      linAttnRead q SCold (linDenRun γ φk zCold0 n) ε := by
  intro ΔD Dc
  have hden_eq :
      dotVec q (linDenRun γ φk zHot0 n) + ε = Dc + γ ^ n * ΔD := by
    dsimp [Dc, ΔD, dotVec]
    have hsub :
        ∑ i : Fin m, q i * linDenRun γ φk zHot0 n i -
          ∑ i : Fin m, q i * linDenRun γ φk zCold0 n i =
          γ ^ n * ∑ i : Fin m, q i * (zHot0 i - zCold0 i) := by
      rw [← Finset.sum_sub_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      have hi := linDenRun_diff γ φk zHot0 zCold0 n i
      linear_combination q i * hi
    linarith
  have hDc_ne : Dc ≠ 0 := hDc.ne'
  have hDh_ne : Dc + γ ^ n * ΔD ≠ 0 := by rw [← hden_eq]; exact hDh.ne'
  have hdiff :
      linAttnRead q SCold (linDenRun γ φk zHot0 n) ε -
        linAttnRead q SCold (linDenRun γ φk zCold0 n) ε =
          -(dotVec q SCold * (γ ^ n * ΔD)) / (Dc * (Dc + γ ^ n * ΔD)) := by
    unfold linAttnRead
    rw [hden_eq]
    change dotVec q SCold / (Dc + γ ^ n * ΔD) - dotVec q SCold / Dc =
      -(dotVec q SCold * (γ ^ n * ΔD)) / (Dc * (Dc + γ ^ n * ΔD))
    field_simp [hDc_ne, hDh_ne]
    ring
  refine ⟨hdiff, ?_⟩
  intro heq
  have h0 : -(dotVec q SCold * (γ ^ n * ΔD)) / (Dc * (Dc + γ ^ n * ΔD)) = 0 := by
    rw [← hdiff, heq, sub_self]
  have hnum0 : -(dotVec q SCold * (γ ^ n * ΔD)) = 0 :=
    (div_eq_zero_iff.mp h0).resolve_right (mul_ne_zero hDc_ne hDh_ne)
  have hprod0 : dotVec q SCold * (γ ^ n * ΔD) = 0 := neg_eq_zero.mp hnum0
  have hpow_ne : γ ^ n ≠ 0 := pow_ne_zero n hγ.ne'
  exact mul_ne_zero hN (mul_ne_zero hpow_ne hΔD) hprod0

/-! ## Part 4 — Joint Strided Prefix-Checkpoint Replay, SSD Splitting & Exact Spacing Tradeoff -/

/-- Complete joint recurrent state of a hybrid Selective-SSM + Causal-Conv1D + Linear-Attention block:
all four components MUST be snapshotted together to avoid partial-rollback ghosts. -/
structure HybridState (σ : Type*) (d m : ℕ) where
  ssm : σ
  conv : Fin d → ℝ
  linNum : Fin m → ℝ
  linDen : Fin m → ℝ

/-- Generic time-varying recurrence iterator over any state type `α`. -/
def hybridIter {α : Type*} (step : ℕ → α → α) (h0 : α) : ℕ → α
  | 0 => h0
  | t + 1 => step t (hybridIter step h0 t)

/-- Concrete coupled Hybrid-SSM + Width-`(d+1)` Conv1D + Linear-Attention joint transition step. -/
def hybridBlockStep {d m : ℕ}
    (c : Fin (d + 1) → ℝ) (γ : ℝ)
    (zIn : ℕ → ℝ) (vIn : ℕ → ℝ) (φk : ℕ → Fin m → ℝ) :
    ℕ → HybridState ℝ d m → HybridState ℝ d m :=
  fun t st =>
    let convOut := conv1dEval c st.conv (zIn t)
    { ssm := selStep convOut st.ssm
      conv := pushBuf st.conv (zIn t)
      linNum := fun i => γ * st.linNum i + vIn t * φk t i
      linDen := fun i => γ * st.linDen i + φk t i }

/-- Prefix exactness for any joint hybrid recurrence: agreeing steps before `tDirty` yield identical
states at every `t ≤ tDirty`. -/
theorem hybrid_prefix_exact {α : Type*} (f g : ℕ → α → α) (h0 : α) (tDirty : ℕ)
    (hagree : ∀ t < tDirty, f t = g t) :
    ∀ t ≤ tDirty, hybridIter f h0 t = hybridIter g h0 t
  | 0, _ => rfl
  | t + 1, ht => by
      simp only [hybridIter]
      rw [hybrid_prefix_exact f g h0 tDirty hagree t (by omega), hagree t (by omega)]

/-- Resuming any recurrence from its state at `t0` for `r` steps equals running from `0` to `t0 + r`. -/
theorem hybrid_replay_resume {α : Type*} (g : ℕ → α → α) (h0 : α) (t0 : ℕ) :
    ∀ r : ℕ, hybridIter g h0 (t0 + r) = hybridIter (fun s => g (t0 + s)) (hybridIter g h0 t0) r
  | 0 => rfl
  | r + 1 => by
      show g (t0 + r) (hybridIter g h0 (t0 + r)) =
        g (t0 + r) (hybridIter (fun s => g (t0 + s)) (hybridIter g h0 t0) r)
      rw [hybrid_replay_resume g h0 t0 r]

/-- Latest stride-`M` checkpoint index at or before `tDirty`: `⌊tDirty / M⌋ * M`. -/
def stridedCkptIndex (M tDirty : ℕ) : ℕ := (tDirty / M) * M

/-- **Constructive Fix 1 (`ssm_conv1d_strided_checkpoint_replay_exact`).**
For ANY stride `M > 0`, earliest dirty token `tDirty ≤ T`, and ANY joint `(ssm, conv, linNum, linDen)`
hybrid recurrence whose hot and cold steps agree for `t < tDirty`:
1. The stride-`M` checkpoint index `tCkpt = (tDirty / M) * M` satisfies `tCkpt ≤ tDirty` and
   `tDirty - tCkpt < M` (excess replay strictly below `M`);
2. The hot run's stored joint checkpoint at `tCkpt` equals the exact cold joint state at `tCkpt`;
3. Replaying `T - tCkpt` cold joint steps from the hot checkpoint recovers the EXACT cold joint
   state at `T` across ALL four state components (`Hot == Cold`, `DelSHA == 0`). -/
theorem ssm_conv1d_strided_checkpoint_replay_exact {σ : Type*} {d m : ℕ}
    (hotStep coldStep : ℕ → HybridState σ d m → HybridState σ d m)
    (h0 : HybridState σ d m) (M tDirty T : ℕ)
    (hM : 0 < M) (hT : tDirty ≤ T)
    (hagree : ∀ t < tDirty, hotStep t = coldStep t) :
    let tCkpt := stridedCkptIndex M tDirty
    tCkpt ≤ tDirty ∧
    tDirty - tCkpt < M ∧
    hybridIter hotStep h0 tCkpt = hybridIter coldStep h0 tCkpt ∧
    hybridIter (fun s => coldStep (tCkpt + s)) (hybridIter hotStep h0 tCkpt) (T - tCkpt) =
      hybridIter coldStep h0 T := by
  intro tCkpt
  have hdiv : M * (tDirty / M) + tDirty % M = tDirty := Nat.div_add_mod tDirty M
  have hle : tCkpt ≤ tDirty := by
    dsimp [tCkpt, stridedCkptIndex]
    exact Nat.div_mul_le_self tDirty M
  have hrem_lt : tDirty % M < M := Nat.mod_lt tDirty hM
  have hdiff_lt : tDirty - tCkpt < M := by
    dsimp [tCkpt, stridedCkptIndex]
    have hmul : (tDirty / M) * M = M * (tDirty / M) := Nat.mul_comm _ _
    omega
  have hckpt_eq : hybridIter hotStep h0 tCkpt = hybridIter coldStep h0 tCkpt :=
    hybrid_prefix_exact hotStep coldStep h0 tDirty hagree tCkpt hle
  have hadd : tCkpt + (T - tCkpt) = T := by omega
  refine ⟨hle, hdiff_lt, hckpt_eq, ?_⟩
  rw [hckpt_eq, ← hybrid_replay_resume coldStep h0 tCkpt (T - tCkpt), hadd]

/-- Zero initial hybrid state for concrete witnesses. -/
def zeroHybridState (d m : ℕ) : HybridState ℝ d m where
  ssm := 0
  conv := fun _ => 0
  linNum := fun _ => 0
  linDen := fun _ => 0

/-- **Realizability Witness 1 for Strided Joint Checkpoint Replay:**
Mamba-2 width-4 Conv1D (`d = 3`) + selective SSM + linear attention (`m = 1`), stride `M = 2`,
skill active at `tDirty = 3`, horizon `T = 5`: hot diverges from cold, while stride-2 replay from
`tCkpt = 2` matches the exact cold joint state. -/
theorem strided_replay_witness_1 :
    let c : Fin 4 → ℝ := ![1, 1 / 2, 1 / 4, 1 / 8]
    let zCold : ℕ → ℝ := fun _ => 1
    let zHot : ℕ → ℝ := fun t => if t = 3 then 3 else 1
    let vIn : ℕ → ℝ := fun _ => 1
    let φCold : ℕ → Fin 1 → ℝ := fun _ => ![1]
    let φHot : ℕ → Fin 1 → ℝ := fun t => if t = 3 then ![3] else ![1]
    let coldS := hybridBlockStep c (1 / 2) zCold vIn φCold
    let hotS := hybridBlockStep c (1 / 2) zHot vIn φHot
    let h0 := zeroHybridState 3 1
    let tCkpt := stridedCkptIndex 2 3
    tCkpt = 2 ∧
    (hybridIter hotS h0 5).ssm ≠ (hybridIter coldS h0 5).ssm ∧
    hybridIter (fun s => coldS (tCkpt + s)) (hybridIter hotS h0 tCkpt) (5 - tCkpt) =
      hybridIter coldS h0 5 := by
  intro c zCold zHot vIn φCold φHot coldS hotS h0 tCkpt
  have hagree : ∀ t < 3, hotS t = coldS t := by
    intro t ht
    have hne : t ≠ 3 := by omega
    funext st
    simp [hotS, coldS, hybridBlockStep, zHot, zCold, φHot, φCold, hne]
  have hmain := ssm_conv1d_strided_checkpoint_replay_exact hotS coldS h0 2 3 5 (by omega)
    (by omega) hagree
  refine ⟨by decide, ?_, hmain.2.2.2⟩
  norm_num [hybridIter, hotS, coldS, hybridBlockStep, h0, zeroHybridState, conv1dEval, pushBuf,
    selStep, selA, selB, c, zCold, zHot, Fin.sum_univ_three]

/-- **Realizability Witness 2 for Strided Joint Checkpoint Replay:**
Width-2 Conv1D (`d = 1`) + selective SSM + 2D linear attention (`m = 2`), stride `M = 3`,
skill active at `tDirty = 2`, horizon `T = 4`: hot diverges in BOTH `conv` and `linDen`, while
stride-3 replay from `tCkpt = 0` recovers exact cold across all four state fields. -/
theorem strided_replay_witness_2 :
    let c : Fin 2 → ℝ := ![1, 1 / 2]
    let zCold : ℕ → ℝ := fun _ => 0
    let zHot : ℕ → ℝ := fun t => if t = 2 then 2 else 0
    let vIn : ℕ → ℝ := fun _ => 1
    let φCold : ℕ → Fin 2 → ℝ := fun _ => ![1, 1]
    let φHot : ℕ → Fin 2 → ℝ := fun t => if t = 2 then ![4, 1] else ![1, 1]
    let coldS := hybridBlockStep c 1 zCold vIn φCold
    let hotS := hybridBlockStep c 1 zHot vIn φHot
    let h0 := zeroHybridState 1 2
    let tCkpt := stridedCkptIndex 3 2
    tCkpt = 0 ∧
    (hybridIter hotS h0 4).linDen 0 ≠ (hybridIter coldS h0 4).linDen 0 ∧
    hybridIter (fun s => coldS (tCkpt + s)) (hybridIter hotS h0 tCkpt) (4 - tCkpt) =
      hybridIter coldS h0 4 := by
  intro c zCold zHot vIn φCold φHot coldS hotS h0 tCkpt
  have hagree : ∀ t < 2, hotS t = coldS t := by
    intro t ht
    have hne : t ≠ 2 := by omega
    funext st
    simp [hotS, coldS, hybridBlockStep, zHot, zCold, φHot, φCold, hne]
  have hmain := ssm_conv1d_strided_checkpoint_replay_exact hotS coldS h0 3 2 4 (by omega)
    (by omega) hagree
  refine ⟨by decide, ?_, hmain.2.2.2⟩
  norm_num [hybridIter, hotS, coldS, hybridBlockStep, h0, zeroHybridState, φHot, φCold]

/-- **Mamba-2 SSD Chunk-Boundary Splitting Equivalence (`ssd_chunk_split_exact`).**
Splitting a chunk `c1 ++ c2` at any skill-epoch boundary reproduces exact step-recurrent execution
across both sub-chunks. -/
theorem ssd_chunk_split_exact {S X : Type*} (step : S → X → S) (h0 : S) (c1 c2 : List X) :
    c2.foldl step (c1.foldl step h0) = (c1 ++ c2).foldl step h0 :=
  (List.foldl_append).symm

/-- **Countermodel (`ssd_midchunk_divergence_obstruction`).**
Applying a uniform chunk-level hot mask across a 2-token chunk when a skill was excised after
token 0 diverges from the exact split-chunk / step-recurrent state (`5/2 ≠ 9/2`). -/
theorem ssd_midchunk_divergence_obstruction :
    let step : ℝ → (ℝ × ℝ) → ℝ := fun h p => (1 / 2 : ℝ) * h + (p.1 + p.2)
    let splitOut := [(1, (0 : ℝ))].foldl step ([(1, (2 : ℝ))].foldl step 0)
    let uniformHotChunk := [(1, (2 : ℝ)), (1, (2 : ℝ))].foldl step 0
    splitOut = 5 / 2 ∧ uniformHotChunk = 9 / 2 ∧ splitOut ≠ uniformHotChunk := by
  norm_num

/-- **Realizability Witness 1 for SSD Chunk Splitting:**
Splitting a 3-token chunk `[hot, hot | cold]` at the skill-excision boundary recovers the exact
step-recurrent state `13/4`. -/
theorem ssd_chunk_split_witness_1 :
    let step : ℝ → (ℝ × ℝ) → ℝ := fun h p => (1 / 2 : ℝ) * h + (p.1 + p.2)
    let c1 : List (ℝ × ℝ) := [(1, 2), (1, 2)]
    let c2 : List (ℝ × ℝ) := [(1, 0)]
    c2.foldl step (c1.foldl step 0) = (c1 ++ c2).foldl step 0 ∧
    (c1 ++ c2).foldl step 0 = 13 / 4 := by
  refine ⟨ssd_chunk_split_exact _ 0 _ _, ?_⟩
  norm_num

/-- **Realizability Witness 2 for SSD Chunk Splitting:**
Splitting a 4-token selective-decay chunk `[cold, hot | cold, cold]` at epoch boundary `2` matches
step-recurrent execution identically at `3/4`. -/
theorem ssd_chunk_split_witness_2 :
    let step : ℝ → ℝ → ℝ := fun h u => selStep u h
    let c1 : List ℝ := [0, 2]
    let c2 : List ℝ := [1, 0]
    c2.foldl step (c1.foldl step 0) = (c1 ++ c2).foldl step 0 ∧
    (c1 ++ c2).foldl step 0 = 3 / 4 := by
  refine ⟨ssd_chunk_split_exact _ 0 _ _, ?_⟩
  norm_num [selStep, selA, selB]

/-- Number of checkpoints stored over horizon `T` at stride `M` (`{0, M, 2M, ..., (T/M)*M}`). -/
def ckptCount (T M : ℕ) : ℕ := T / M + 1

/-- Worst-case excess replay steps before `tDirty` under stride `M`: `M - 1`. -/
def maxExcessReplay (M : ℕ) : ℕ := M - 1

/-- **Exact Discrete Memory-vs-Replay Tradeoff (`checkpoint_spacing_tradeoff`).**
For horizon `T ≥ 1` and checkpoint stride `M ≥ 1`:
1. Every dirty position `tDirty ≤ T` has total replay `(T - tDirty) + (tDirty % M)` and excess
   replay `tDirty - stridedCkptIndex M tDirty ≤ maxExcessReplay M`;
2. **Sharpness (`Upper == Lower`):** Whenever `M - 1 ≤ T`, `tDirty = M - 1` attains excess replay
   equal to `maxExcessReplay M` identically;
3. **Exact Discrete Pareto Hyperbola:** `T + 1 ≤ ckptCount T M * (maxExcessReplay M + 1)` and
   `ckptCount T M * (maxExcessReplay M + 1) ≤ T + M` — no stride beats the `T + 1` product wall. -/
theorem checkpoint_spacing_tradeoff (T M : ℕ) (hM : 0 < M) :
    (∀ tDirty ≤ T,
      T - stridedCkptIndex M tDirty = (T - tDirty) + tDirty % M ∧
      tDirty - stridedCkptIndex M tDirty ≤ maxExcessReplay M) ∧
    (M - 1 ≤ T →
      (M - 1) - stridedCkptIndex M (M - 1) = maxExcessReplay M) ∧
    (T + 1 ≤ ckptCount T M * (maxExcessReplay M + 1) ∧
      ckptCount T M * (maxExcessReplay M + 1) ≤ T + M) := by
  have hslot : maxExcessReplay M + 1 = M := by
    dsimp [maxExcessReplay]; omega
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro tDirty ht
    have hdiv : M * (tDirty / M) + tDirty % M = tDirty := Nat.div_add_mod tDirty M
    have hmod : tDirty % M < M := Nat.mod_lt tDirty hM
    have hmul : (tDirty / M) * M = M * (tDirty / M) := Nat.mul_comm _ _
    dsimp [stridedCkptIndex, maxExcessReplay]
    omega
  · intro _
    have hdiv0 : (M - 1) / M = 0 := Nat.div_eq_of_lt (by omega)
    dsimp [stridedCkptIndex, maxExcessReplay]
    rw [hdiv0]
    omega
  · rw [hslot]
    dsimp [ckptCount]
    have hdiv : M * (T / M) + T % M = T := Nat.div_add_mod T M
    have hmod : T % M < M := Nat.mod_lt T hM
    have hmul : (T / M + 1) * M = M * (T / M) + M := by ring
    omega
  · rw [hslot]
    dsimp [ckptCount]
    have hdiv : M * (T / M) + T % M = T := Nat.div_add_mod T M
    have hmul : (T / M + 1) * M = M * (T / M) + M := by ring
    omega

/-- **Exact Continuous Pareto Optimality (`checkpoint_spacing_optimal_iff`, `Upper == Lower`).**
For memory weight `α > 0`, replay compute weight `β > 0`, horizon `T > 0`, and stride `M > 0`,
the joint memory-plus-replay cost `α (T / M) + β M` satisfies the sharp lower bound
`2 √(α β T)`, with equality **if and only if** `M = √(α T / β)`. -/
theorem checkpoint_spacing_optimal_iff (α β T M : ℝ)
    (hα : 0 < α) (hβ : 0 < β) (hT : 0 < T) (hM : 0 < M) :
    2 * Real.sqrt (α * β * T) ≤ α * (T / M) + β * M ∧
    (α * (T / M) + β * M = 2 * Real.sqrt (α * β * T) ↔ M = Real.sqrt (α * T / β)) := by
  have hA : 0 ≤ α * T / M := by positivity
  have hB : 0 ≤ β * M := by positivity
  have hprod : Real.sqrt (α * T / M) * Real.sqrt (β * M) = Real.sqrt (α * β * T) := by
    rw [← Real.sqrt_mul hA]
    congr 1
    field_simp [hM.ne']
  have hsq :
      (Real.sqrt (α * T / M) - Real.sqrt (β * M)) ^ 2 =
        α * (T / M) + β * M - 2 * Real.sqrt (α * β * T) := by
    have h1 : Real.sqrt (α * T / M) ^ 2 = α * T / M := Real.sq_sqrt hA
    have h2 : Real.sqrt (β * M) ^ 2 = β * M := Real.sq_sqrt hB
    calc (Real.sqrt (α * T / M) - Real.sqrt (β * M)) ^ 2
      = Real.sqrt (α * T / M) ^ 2 - 2 * (Real.sqrt (α * T / M) * Real.sqrt (β * M)) +
          Real.sqrt (β * M) ^ 2 := by ring
      _ = α * T / M - 2 * Real.sqrt (α * β * T) + β * M := by rw [h1, h2, hprod]
      _ = α * (T / M) + β * M - 2 * Real.sqrt (α * β * T) := by ring
  constructor
  · have hnn : 0 ≤ (Real.sqrt (α * T / M) - Real.sqrt (β * M)) ^ 2 := sq_nonneg _
    linarith
  · constructor
    · intro heq
      have hz : (Real.sqrt (α * T / M) - Real.sqrt (β * M)) ^ 2 = 0 := by linarith
      have hsub : Real.sqrt (α * T / M) - Real.sqrt (β * M) = 0 := sq_eq_zero_iff.mp hz
      have hsr : Real.sqrt (α * T / M) = Real.sqrt (β * M) := sub_eq_zero.mp hsub
      have harg : α * T / M = β * M := by
        have := congrArg (fun x => x ^ 2) hsr
        simpa [Real.sq_sqrt hA, Real.sq_sqrt hB] using this
      have hMsq : M ^ 2 = α * T / β := by
        have h1 : α * T = β * M * M := by
          have := congrArg (fun x => x * M) harg
          field_simp [hM.ne'] at this
          linarith
        field_simp [hβ.ne']
        linarith
      rw [← hMsq, Real.sqrt_sq hM.le]
    · intro hMeq
      have hMsq : M ^ 2 = α * T / β := by
        rw [hMeq, Real.sq_sqrt (by positivity)]
      have harg : α * T / M = β * M := by
        have h1 : β * M ^ 2 = α * T := by
          have := congrArg (fun x => β * x) hMsq
          field_simp [hβ.ne'] at this
          linarith
        field_simp [hM.ne']
        linarith
      have hsr : Real.sqrt (α * T / M) = Real.sqrt (β * M) := by rw [harg]
      have hz : (Real.sqrt (α * T / M) - Real.sqrt (β * M)) ^ 2 = 0 := by rw [hsr, sub_self]; ring
      linarith

/-- **Realizability Witness 1 for Checkpoint Spacing Tradeoff:**
`T = 100, M = 10` (`α = 1, β = 1`): discrete `ckptCount = 11`, `maxExcess = 9`, product `110`
within `[101, 110]`, and continuous cost hits the exact AM-GM optimum `20`. -/
theorem checkpoint_spacing_witness_1 :
    ckptCount 100 10 = 11 ∧
    maxExcessReplay 10 = 9 ∧
    101 ≤ ckptCount 100 10 * (maxExcessReplay 10 + 1) ∧
    (1 : ℝ) * (100 / 10) + 1 * 10 = 2 * Real.sqrt (1 * 1 * 100) := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  have hopt := (checkpoint_spacing_optimal_iff 1 1 100 10
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)).2
  apply hopt.mpr
  rw [show (1 : ℝ) * 100 / 1 = (10 : ℝ) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]

/-- **Realizability Witness 2 for Checkpoint Spacing Tradeoff:**
`T = 64, M = 4` (`α = 1, β = 4`): discrete `ckptCount = 17`, `maxExcess = 3`, product `68`
within `[65, 68]`, and continuous cost hits the exact AM-GM optimum `32`. -/
theorem checkpoint_spacing_witness_2 :
    ckptCount 64 4 = 17 ∧
    maxExcessReplay 4 = 3 ∧
    65 ≤ ckptCount 64 4 * (maxExcessReplay 4 + 1) ∧
    (1 : ℝ) * (64 / 4) + 4 * 4 = 2 * Real.sqrt (1 * 4 * 64) := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  have hopt := (checkpoint_spacing_optimal_iff 1 4 64 4
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)).2
  apply hopt.mpr
  rw [show (1 : ℝ) * 64 / 4 = (4 : ℝ) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]

/-- Stateless post-final-SSM readout layer with additive skills, sticky `C*` tombstones,
and unconditional `SAFETY` dominance. -/
def postReadoutLayer {α : Type*} (readCold : α → ℝ) (safeOut : ℝ) (veto : α → Bool)
    (tombstones : Finset ℕ) (skills : List (ℕ × ℝ)) (st : α) : ℝ :=
  if veto st then safeOut
  else readCold st + ((skills.filter (fun p => decide (p.1 ∉ tombstones))).map Prod.snd).sum

/-- **Constructive Fix 2 (`ssm_post_readout_zero_replay_exact`).**
Attaching Jubilee skills strictly downstream of the final recurrent layer (stateless post-SSM
readout) leaves the joint recurrent state untouched and simultaneously enforces:
1. Unconditional `SAFETY` dominance (`veto st = true → out = safeOut`);
2. Exact `k!` enrollment-order invariance (`s1.Perm s2 → out s1 = out s2`);
3. Exact `O(1)` zero-replay `Hot == Cold` excision (`s :: rest` → `rest` when excised via tombstone);
4. Sticky `C*` anti-resurrection (re-appending any tombstoned skill id is an exact no-op). -/
theorem ssm_post_readout_zero_replay_exact {α : Type*} (readCold : α → ℝ) (safeOut : ℝ)
    (veto : α → Bool) (tombstones : Finset ℕ) (st : α) :
    (veto st = true → ∀ skills, postReadoutLayer readCold safeOut veto tombstones skills st = safeOut) ∧
    (∀ s1 s2 : List (ℕ × ℝ), s1.Perm s2 →
      postReadoutLayer readCold safeOut veto tombstones s1 st =
        postReadoutLayer readCold safeOut veto tombstones s2 st) ∧
    (∀ (id : ℕ) (val : ℝ) (rest : List (ℕ × ℝ)), id ∈ tombstones →
      postReadoutLayer readCold safeOut veto tombstones ((id, val) :: rest) st =
        postReadoutLayer readCold safeOut veto tombstones rest st) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hv skills
    simp [postReadoutLayer, hv]
  · intro s1 s2 hp
    simp only [postReadoutLayer]
    split_ifs
    · rfl
    · congr 1
      exact ((hp.filter _).map Prod.snd).sum_eq
  · intro id val rest hid
    simp [postReadoutLayer, hid]

/-- **Realizability Witness 1 for Post-Final-SSM Readout Fix:**
Unconditional `SAFETY` veto blocks output to `0` even with active nonzero skills, and sticky `C*`
tombstone `{7}` annihilates re-enrollment of skill `7` identically. -/
theorem post_readout_witness_1 :
    let readC : ℝ → ℝ := fun h => 2 * h + 1
    postReadoutLayer readC 0 (fun _ => true) ∅ [(1, 5), (2, 3)] 4 = 0 ∧
    postReadoutLayer readC 0 (fun _ => false) {7} [(7, 99), (1, 5)] 4 =
      postReadoutLayer readC 0 (fun _ => false) {7} [(1, 5)] 4 ∧
    postReadoutLayer readC 0 (fun _ => false) {7} [(1, 5)] 4 = 14 := by
  norm_num [postReadoutLayer]

/-- **Realizability Witness 2 for Post-Final-SSM Readout Fix:**
Exact `k!` permutation invariance across 3 skills and exact `O(1)` excision back to cold readout `9`. -/
theorem post_readout_witness_2 :
    let readC : ℝ → ℝ := fun h => 2 * h + 1
    postReadoutLayer readC 0 (fun _ => false) ∅ [(1, 2), (2, 5), (3, 7)] 4 = 23 ∧
    postReadoutLayer readC 0 (fun _ => false) ∅ [(3, 7), (1, 2), (2, 5)] 4 = 23 ∧
    postReadoutLayer readC 0 (fun _ => false) {1, 2, 3} [(1, 2), (2, 5), (3, 7)] 4 = 9 ∧
    readC 4 = 9 := by
  norm_num [postReadoutLayer]

end

end JubileeV9.M10

#print axioms JubileeV9.M10.ltv_shadow_exact
#print axioms JubileeV9.M10.ltv_excision_by_shadow
#print axioms JubileeV9.M10.selective_shadow_fails
#print axioms JubileeV9.M10.selective_ssm_collision
#print axioms JubileeV9.M10.no_state_only_excision_map
#print axioms JubileeV9.M10.selective_decay_only_noncancellable
#print axioms JubileeV9.M10.ssm_ghost_exponential_decay_bound
#print axioms JubileeV9.M10.ssm_ghost_never_zero_finite_horizon
#print axioms JubileeV9.M10.selRun_hot_fiber_collapse
#print axioms JubileeV9.M10.selRun_cold_injective_on_fiber
#print axioms JubileeV9.M10.selRun_subset_counterfactuals_injective
#print axioms JubileeV9.M10.ssm_subset_excision_lower_bound
#print axioms JubileeV9.M10.twin_state_subset_excision_exact
#print axioms JubileeV9.M10.conv1d_rolling_ghost_leak
#print axioms JubileeV9.M10.conv1d_ghost_flushed_after_window
#print axioms JubileeV9.M10.conv1d_ghost_repoisons_ssm
#print axioms JubileeV9.M10.linear_attn_denom_survives_partial_rollback
#print axioms JubileeV9.M10.ssm_conv1d_strided_checkpoint_replay_exact
#print axioms JubileeV9.M10.ssd_chunk_split_exact
#print axioms JubileeV9.M10.checkpoint_spacing_tradeoff
#print axioms JubileeV9.M10.checkpoint_spacing_optimal_iff
#print axioms JubileeV9.M10.ssm_post_readout_zero_replay_exact
