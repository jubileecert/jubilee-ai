import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.List.Perm.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Logic.Equiv.Defs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FinCases

/-!
# V9-M08 — MoE Capacity-Drop, Expert-Choice & Live Load-Bias Cross-Tenant Contamination vs. Dropless Batch Isolation Law

Jubilee AI v9.0 (Operation Frontier Drop-In), Stage-2 Formal Verification Miner `V9-M08`
(Domain `F2`, Lean 4.36.0 + targeted Mathlib imports, `autoImplicit false`, `-DwarningAsError=true`).

Unifies Claude `F2-B02` / `F3-B03` and Track-B `F2-B02` / `F2-B03` into one self-contained module
establishing both the exact mathematical obstructions (impossibility walls) and the sharp
`Upper == Lower` isolation characterization for multi-tenant sparse MoE serving with Jubilee:

* **Part I — Capacity-Drop Token-Choice Obstructions (`F2-B02`, `F3-B03`):**
  - `capacity_batch_contamination`: finite shared capacity breaks `B = 2 == B = 1`.
  - `capacity_order_dependence`: batch row ordering decides drops (`k!` order invariance fails).
  - `capacity_cross_tenant_excision_leak`: excising Tenant A's skill flips whether Tenant B's
    token is dropped, leaking Tenant A's hot/cold state across tenants.
  - `capacity_wall_arbitrary_cap`: general impossibility wall for EVERY finite shared cap `cap ≥ 1`.
* **Part II — Expert-Choice Cross-Tenant Obstructions & Dropless Threshold:**
  - `expert_choice_breaks_batch_parity`: top-`C` per-expert selection across the batch axis lets
    Tenant A's skill displace Tenant B out of the expert, breaking `B = 2 == B = 1` and leaking
    Tenant A's hot/cold state.
  - `expert_choice_impossibility_wall`: for EVERY `1 ≤ C < n`, adversarial peer logits displace
    any target token.
  - `expert_choice_dropless_iff`: exact `Upper == Lower` characterization — universal selection
    across all affinity scores holds **iff** `n ≤ C`.
* **Part III — Live Auxiliary-Loss-Free Load-Bias Coupling & Per-Expert `SAFETY` Bypass (`F2-B03`):**
  - `live_load_bias_couples_tenants`: for EVERY bias update step `γ > 0`, Tenant A's hot/cold
    routing permanently shifts `b_e`, flipping Tenant B's cold route even at strict margin `γ / 2`.
  - `live_load_bias_order_dependence`: for EVERY `γ > 0`, request ordering alters outputs.
  - `stateless_bias_iff_zero_step`: exact `Upper == Lower` characterization — history-independent
    router bias holds **iff** `γ = 0`.
  - `per_expert_safety_bypass_obstruction` & `shared_safety_dominance_iff`: partial per-expert
    guards are bypassed by unguarded experts; unconditional `SAFETY` dominance holds **iff**
    every expert is guarded (equivalently, always-active post-router shared override).
* **Part IV — Exact Multi-Tenant Isolation Law (`Upper == Lower`):**
  - `per_tenant_partition_isolates_peers`: strictly per-tenant capacity partitioning with stateless
    router bias (`γ = 0`) isolates every tenant's slice from arbitrary peer tokens and skill edits.
  - `dropless_token_choice_iff_batch_tenant_invariant`: exact `iff` characterization — per-token
    outputs equal solo `B = 1` execution across all batch orders and peer skill edits **iff**
    dispatch is dropless (or strictly per-tenant capacity-partitioned with sufficient per-tenant
    capacity) AND router bias is stateless (`γ = 0`).
* **Part V — Dropless MoE + Jubilee Exact-Z SGMV Composition:**
  - `dropless_batch_perm_invariant` & `dropless_batch_list_perm_invariant`: batch row permutations
    commute identically with dropless MoE + Jubilee skip-not-multiply exact-Z SGMV.
  - `dropless_jubilee_solo_parity`, `dropless_jubilee_skill_order_invariant` (`k!`),
    `dropless_jubilee_hot_eq_cold_excision` (`Hot == Cold`, frozen `W_base`),
    `dropless_jubilee_sticky_cstar_anti_resurrection` (sticky `C*`),
    `dropless_jubilee_safety_dominance` (unconditional `SAFETY`), and
    `dropless_jubilee_cross_tenant_noninterference`.
* **Part VI — Concrete Nontrivial Realizability Witnesses (≥ 2 per main fix theorem)** and
  end-of-file `#print axioms` audit.

Scope (Proverbs 30 Honesty): Real/integer arithmetic semantics of routing, capacity dispatch,
load-bias state, and exact-Z SGMV accumulation. Floating-point GEMM reduction nondeterminism and
live multi-GPU cluster measurements remain outside this formal model (`[UNMEASURED - ABSTAIN]`).
-/

set_option autoImplicit false

namespace JubileeV9.M08

/-! ## Part I — Capacity-Drop Token-Choice Cross-Tenant Obstructions -/

/-- A token entering an MoE layer: tenant id, chosen expert id (for fixed routing), and payload. -/
structure RoutedToken where
  tenant : ℕ
  expert : ℕ
  payload : ℝ

/-- Sequential capacity-limited top-1 dispatch tracking `(tenant, kept)` flags. -/
def keepMask (cap : ℕ) : (ℕ → ℕ) → List (ℕ × ℕ) → List (ℕ × Bool)
  | _, [] => []
  | load, (ten, exp) :: rest =>
      if load exp < cap then
        (ten, true) :: keepMask cap (Function.update load exp (load exp + 1)) rest
      else
        (ten, false) :: keepMask cap load rest

/-- Sequential capacity-limited top-1 dispatch producing numerical outputs:
kept tokens receive `payload + expOut expert payload`, dropped tokens pass through `payload`. -/
def evalCapDispatch (cap : ℕ) (expOut : ℕ → ℝ → ℝ) :
    (ℕ → ℕ) → List RoutedToken → List ℝ
  | _, [] => []
  | load, tok :: rest =>
      if load tok.expert < cap then
        (tok.payload + expOut tok.expert tok.payload) ::
          evalCapDispatch cap expOut (Function.update load tok.expert (load tok.expert + 1)) rest
      else
        tok.payload :: evalCapDispatch cap expOut load rest

/-- **Obstruction I-1 (`capacity_batch_contamination`):**
Under shared capacity `cap = 1`, Tenant 1's token is kept in solo `B = 1` (`output = 5`),
yet dropped in shared batch `B = 2` (`output = 2 ≠ 5`). -/
theorem capacity_batch_contamination :
    let expOut : ℕ → ℝ → ℝ := fun _ x => x + 1
    let t0 : RoutedToken := ⟨0, 0, 1⟩
    let t1 : RoutedToken := ⟨1, 0, 2⟩
    keepMask 1 (fun _ => 0) [(0, 0), (1, 0)] = [(0, true), (1, false)] ∧
    keepMask 1 (fun _ => 0) [(1, 0)] = [(1, true)] ∧
    evalCapDispatch 1 expOut (fun _ => 0) [t1] = [5] ∧
    evalCapDispatch 1 expOut (fun _ => 0) [t0, t1] = [3, 2] := by
  refine ⟨by decide, by decide, ?_, ?_⟩
  · norm_num [evalCapDispatch]
  · norm_num [evalCapDispatch, Function.update]

/-- **Obstruction I-2 (`capacity_order_dependence`):**
Batch arrival order decides which tenant is dropped (`k!` batch-order invariance fails). -/
theorem capacity_order_dependence :
    let expOut : ℕ → ℝ → ℝ := fun _ x => x + 1
    let t0 : RoutedToken := ⟨0, 0, 1⟩
    let t1 : RoutedToken := ⟨1, 0, 2⟩
    keepMask 1 (fun _ => 0) [(0, 0), (1, 0)] = [(0, true), (1, false)] ∧
    keepMask 1 (fun _ => 0) [(1, 0), (0, 0)] = [(1, true), (0, false)] ∧
    evalCapDispatch 1 expOut (fun _ => 0) [t0, t1] = [3, 2] ∧
    evalCapDispatch 1 expOut (fun _ => 0) [t1, t0] = [5, 1] := by
  refine ⟨by decide, by decide, ?_, ?_⟩ <;> norm_num [evalCapDispatch, Function.update]

/-- **Obstruction I-3 (`capacity_cross_tenant_excision_leak`):**
Tenant 0's live Jubilee skill routes Tenant 0 to expert `0` (hot) instead of expert `1` (cold).
Under shared capacity `cap = 1`, excising Tenant 0's skill changes Tenant 1's keep status
(`false → true`) and numerical output (`2 → 5`), simultaneously breaking `B = 2 == B = 1` and
leaking Tenant 0's skill state across tenants. -/
theorem capacity_cross_tenant_excision_leak :
    let expOut : ℕ → ℝ → ℝ := fun _ x => x + 1
    let tA_hot : RoutedToken := ⟨0, 0, 1⟩
    let tA_cold : RoutedToken := ⟨0, 1, 1⟩
    let tB : RoutedToken := ⟨1, 0, 2⟩
    let outHot := evalCapDispatch 1 expOut (fun _ => 0) [tA_hot, tB]
    let outCold := evalCapDispatch 1 expOut (fun _ => 0) [tA_cold, tB]
    let outSolo := evalCapDispatch 1 expOut (fun _ => 0) [tB]
    (keepMask 1 (fun _ => 0) [(0, 0), (1, 0)]).getLast? = some (1, false) ∧
    (keepMask 1 (fun _ => 0) [(0, 1), (1, 0)]).getLast? = some (1, true) ∧
    outHot = [3, 2] ∧
    outCold = [3, 5] ∧
    outSolo = [5] ∧
    outHot.getLast? ≠ outCold.getLast? ∧
    outHot.getLast? ≠ outSolo.getLast? := by
  intro expOut tA_hot tA_cold tB outHot outCold outSolo
  have hHot : outHot = [3, 2] := by norm_num [outHot, evalCapDispatch, Function.update, expOut, tA_hot, tB]
  have hCold : outCold = [3, 5] := by norm_num [outCold, evalCapDispatch, Function.update, expOut, tA_cold, tB]
  have hSolo : outSolo = [5] := by norm_num [outSolo, evalCapDispatch, expOut, tB]
  refine ⟨by decide, by decide, hHot, hCold, hSolo, ?_, ?_⟩
  · rw [hHot, hCold]; norm_num
  · rw [hHot, hSolo]; norm_num

private lemma evalCapDispatch_replicate_same (cap e : ℕ) (expOut : ℕ → ℝ → ℝ) (xA : ℝ) :
    ∀ (k : ℕ) (load : ℕ → ℕ) (tail : List RoutedToken),
      load e + k ≤ cap →
      evalCapDispatch cap expOut load (List.replicate k ⟨0, e, xA⟩ ++ tail) =
        List.replicate k (xA + expOut e xA) ++
          evalCapDispatch cap expOut (Function.update load e (load e + k)) tail
  | 0, load, tail, _ => by
      simp only [List.replicate_zero, List.nil_append, Nat.add_zero]
      have hupd : Function.update load e (load e) = load := Function.update_eq_self e load
      rw [hupd]
  | k + 1, load, tail, hle => by
      have hlt : load e < cap := by omega
      simp only [List.replicate_succ, List.cons_append, evalCapDispatch, hlt, ↓reduceIte]
      have hle' : (Function.update load e (load e + 1)) e + k ≤ cap := by
        simp only [Function.update_self]; omega
      rw [evalCapDispatch_replicate_same cap e expOut xA k _ tail hle']
      simp only [Function.update_self, Function.update_idem, Nat.add_assoc, Nat.add_comm 1 k]

/-- **Proverbs 30 Impossibility Wall I-4 (`capacity_wall_arbitrary_cap`):**
For EVERY finite shared capacity `cap ≥ 1`, EVERY expert `e`, and EVERY nontrivial expert
contribution `expOut e xB ≠ 0`, a batch of `cap` peer tokens followed by Tenant B's token ALWAYS
drops Tenant B (`output = xB`), contradicting solo `B = 1` (`output = xB + expOut e xB ≠ xB`). -/
theorem capacity_wall_arbitrary_cap (cap e : ℕ) (hcap : 1 ≤ cap)
    (expOut : ℕ → ℝ → ℝ) (xA xB : ℝ) (hne : expOut e xB ≠ 0) :
    let batch := List.replicate cap ⟨0, e, xA⟩ ++ [⟨1, e, xB⟩]
    (evalCapDispatch cap expOut (fun _ => 0) batch).getLast? = some xB ∧
    (evalCapDispatch cap expOut (fun _ => 0) [⟨1, e, xB⟩]).getLast? = some (xB + expOut e xB) ∧
    (evalCapDispatch cap expOut (fun _ => 0) batch).getLast? ≠
      (evalCapDispatch cap expOut (fun _ => 0) [⟨1, e, xB⟩]).getLast? := by
  intro batch
  have hrun : evalCapDispatch cap expOut (fun _ => 0) batch =
      List.replicate cap (xA + expOut e xA) ++ [xB] := by
    dsimp [batch]
    rw [evalCapDispatch_replicate_same cap e expOut xA cap (fun _ => 0) [⟨1, e, xB⟩] (by omega)]
    have hnot : ¬ (Function.update (fun _ : ℕ => (0 : ℕ)) e (0 + cap)) e < cap := by
      simp only [Function.update_self, Nat.zero_add, Nat.lt_irrefl, not_false_eq_true]
    simp only [evalCapDispatch, hnot, ↓reduceIte]
  have hsolo : evalCapDispatch cap expOut (fun _ => 0) [⟨1, e, xB⟩] = [xB + expOut e xB] := by
    have hpos : (0 : ℕ) < cap := by omega
    simp [evalCapDispatch, hpos]
  have hlastBatch : (evalCapDispatch cap expOut (fun _ => 0) batch).getLast? = some xB := by
    rw [hrun, List.getLast?_append_of_ne_nil _ (by simp)]
    rfl
  have hlastSolo : (evalCapDispatch cap expOut (fun _ => 0) [⟨1, e, xB⟩]).getLast? =
      some (xB + expOut e xB) := by
    rw [hsolo]; rfl
  refine ⟨hlastBatch, hlastSolo, ?_⟩
  rw [hlastBatch, hlastSolo]
  intro heq
  injection heq with hval
  apply hne
  linarith

/-! ## Part II — Expert-Choice Cross-Tenant Displacement & Dropless Threshold -/

/-- Number of peers in a batch of size `n` that strictly outrank token `i` for an expert under
Expert-Choice routing (deterministic tie-breaking by smaller batch index). -/
noncomputable def ecHigherCount {n : ℕ} (scores : Fin n → ℝ) (i : Fin n) : ℕ :=
  (Finset.univ.filter fun j : Fin n =>
    scores i < scores j ∨ (scores j = scores i ∧ j < i)).card

/-- Expert-Choice selection mask: an expert with capacity `C` selects token `i` iff fewer than
`C` tokens outrank `i` across the batch axis. -/
noncomputable def ecSelected {n : ℕ} (C : ℕ) (scores : Fin n → ℝ) (i : Fin n) : Bool :=
  decide (ecHigherCount scores i < C)

/-- Expert-Choice layer output on slot `i`: kept tokens add `expOut x`, displaced tokens drop. -/
noncomputable def evalExpertChoice {n : ℕ} (C : ℕ) (expOut : ℝ → ℝ)
    (scores : Fin n → ℝ) (xs : Fin n → ℝ) (i : Fin n) : ℝ :=
  if ecSelected C scores i then xs i + expOut (xs i) else xs i

/-- **Lemma II-1 (`expert_choice_solo_always_selected`):**
In solo `B = 1` execution, Expert-Choice with any capacity `C ≥ 1` always selects the lone token. -/
theorem expert_choice_solo_always_selected (C : ℕ) (hC : 1 ≤ C) (score : ℝ) :
    ecSelected C (![score] : Fin 1 → ℝ) 0 = true := by
  unfold ecSelected ecHigherCount
  have hempty : (Finset.univ.filter fun j : Fin 1 =>
      (![score] : Fin 1 → ℝ) 0 < (![score] : Fin 1 → ℝ) j ∨
      ((![score] : Fin 1 → ℝ) j = (![score] : Fin 1 → ℝ) 0 ∧ j < 0)) = ∅ := by
    ext j
    fin_cases j
    simp
  rw [hempty, Finset.card_empty]
  simp [show 0 < C by omega]

/-- **Obstruction II-2 (`expert_choice_breaks_batch_parity`):**
Under Expert-Choice routing with capacity `C = 1`, Tenant B is always selected in solo `B = 1`
(output `5`) and when Tenant A is cold (scores `![1, 2]`, output `5`). When Tenant A's Jubilee
skill boosts A's affinity score to `4` (scores `![4, 2]`), Tenant A displaces Tenant B out of the
expert (`ecSelected = false`, output `2`), simultaneously breaking `B = 2 == B = 1` and leaking
Tenant A's skill state (and excision) into Tenant B. -/
theorem expert_choice_breaks_batch_parity :
    let expOut : ℝ → ℝ := fun x => x + 1
    let xs : Fin 2 → ℝ := ![1, 2]
    let scoresCold : Fin 2 → ℝ := ![1, 2]
    let scoresHot : Fin 2 → ℝ := ![4, 2]
    ecSelected 1 (![2] : Fin 1 → ℝ) 0 = true ∧
    ecSelected 1 scoresCold 1 = true ∧
    ecSelected 1 scoresHot 1 = false ∧
    evalExpertChoice 1 expOut (![2] : Fin 1 → ℝ) ![2] 0 = 5 ∧
    evalExpertChoice 1 expOut scoresCold xs 1 = 5 ∧
    evalExpertChoice 1 expOut scoresHot xs 1 = 2 ∧
    evalExpertChoice 1 expOut scoresHot xs 1 ≠ evalExpertChoice 1 expOut (![2] : Fin 1 → ℝ) ![2] 0 ∧
    evalExpertChoice 1 expOut scoresHot xs 1 ≠ evalExpertChoice 1 expOut scoresCold xs 1 := by
  intro expOut xs scoresCold scoresHot
  have hSoloSel : ecSelected 1 (![2] : Fin 1 → ℝ) 0 = true :=
    expert_choice_solo_always_selected 1 (le_refl 1) 2
  have hColdSel : ecSelected 1 scoresCold 1 = true := by
    unfold ecSelected ecHigherCount
    have hf : (Finset.univ.filter fun j : Fin 2 =>
        scoresCold 1 < scoresCold j ∨ (scoresCold j = scoresCold 1 ∧ j < 1)) = ∅ := by
      ext j; fin_cases j <;> norm_num [scoresCold]
    rw [hf, Finset.card_empty]
    decide
  have hHotSel : ecSelected 1 scoresHot 1 = false := by
    unfold ecSelected ecHigherCount
    have hf : (Finset.univ.filter fun j : Fin 2 =>
        scoresHot 1 < scoresHot j ∨ (scoresHot j = scoresHot 1 ∧ j < 1)) = {0} := by
      ext j; fin_cases j <;> norm_num [scoresHot]
    rw [hf, Finset.card_singleton]
    decide
  have hSoloOut : evalExpertChoice 1 expOut (![2] : Fin 1 → ℝ) ![2] 0 = 5 := by
    simp [evalExpertChoice, hSoloSel, expOut]; norm_num
  have hColdOut : evalExpertChoice 1 expOut scoresCold xs 1 = 5 := by
    simp [evalExpertChoice, hColdSel, expOut, xs]; norm_num
  have hHotOut : evalExpertChoice 1 expOut scoresHot xs 1 = 2 := by
    simp [evalExpertChoice, hHotSel, xs]
  refine ⟨hSoloSel, hColdSel, hHotSel, hSoloOut, hColdOut, hHotOut, ?_, ?_⟩
  · rw [hHotOut, hSoloOut]; norm_num
  · rw [hHotOut, hColdOut]; norm_num

/-- **Proverbs 30 Impossibility Wall II-3 (`expert_choice_impossibility_wall`):**
For EVERY Expert-Choice capacity `C ≥ 1`, EVERY batch size `n > C`, EVERY slot `iB : Fin n`,
and EVERY Tenant-B score `sB`, there exists a peer score profile assigning `sB` to `iB` that
displaces `iB` (`ecSelected = false`), while solo `B = 1` always selects `iB`. -/
theorem expert_choice_impossibility_wall (C n : ℕ) (hC : 1 ≤ C) (hCn : C < n)
    (iB : Fin n) (sB : ℝ) :
    ∃ scores : Fin n → ℝ,
      scores iB = sB ∧
      ecSelected C scores iB = false ∧
      ecSelected C (![sB] : Fin 1 → ℝ) 0 = true := by
  let scores : Fin n → ℝ := fun j => if j = iB then sB else sB + 1
  refine ⟨scores, by simp [scores], ?_, expert_choice_solo_always_selected C hC sB⟩
  unfold ecSelected ecHigherCount
  have hf : (Finset.univ.filter fun j : Fin n =>
      scores iB < scores j ∨ (scores j = scores iB ∧ j < iB)) = Finset.univ.erase iB := by
    ext j
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_erase, scores]
    by_cases hj : j = iB
    · subst hj; simp
    · simp only [hj, ↓reduceIte, ne_eq, not_false_eq_true, and_self, iff_true]
      left; linarith
  rw [hf, Finset.card_erase_of_mem (Finset.mem_univ iB), Finset.card_fin]
  have hge : C ≤ n - 1 := by omega
  simp [not_lt.mpr hge]

/-- **Sharp `Upper == Lower` Threshold II-4 (`expert_choice_dropless_iff`):**
For any nonempty batch size `n ≥ 1`, Expert-Choice routing preserves every token across all
score profiles (matching solo `B = 1` unconditionally) **iff** `n ≤ C` (dropless degenerate limit). -/
theorem expert_choice_dropless_iff (C n : ℕ) (hn : 1 ≤ n) :
    (∀ (scores : Fin n → ℝ) (i : Fin n), ecSelected C scores i = true) ↔ n ≤ C := by
  constructor
  · intro hall
    by_contra hnot
    have hCn : C < n := Nat.lt_of_not_ge hnot
    let i0 : Fin n := ⟨C, hCn⟩
    have hsel := hall (fun _ => (0 : ℝ)) i0
    unfold ecSelected ecHigherCount at hsel
    have hf : (Finset.univ.filter fun j : Fin n =>
        (0 : ℝ) < 0 ∨ ((0 : ℝ) = 0 ∧ j < i0)) =
        Finset.univ.filter (fun j : Fin n => j.val < C) := by
      ext j
      simp [Fin.lt_def, i0]
    have hcard : (Finset.univ.filter (fun j : Fin n => j.val < C)).card = C := by
      have hbij : (Finset.univ.filter (fun j : Fin n => j.val < C)).card =
          (Finset.univ : Finset (Fin C)).card := by
        refine Finset.card_bij (fun (j : Fin n) (hj : j ∈ Finset.univ.filter (fun j : Fin n => j.val < C)) =>
            (⟨j.val, (Finset.mem_filter.mp hj).2⟩ : Fin C)) ?_ ?_ ?_
        · intro _ _; exact Finset.mem_univ _
        · intro a _ b _ hab
          exact Fin.ext (congrArg (Fin.val (n := C)) hab)
        · intro b _
          refine ⟨⟨b.val, lt_trans b.isLt hCn⟩, ?_, Fin.ext rfl⟩
          simp [b.isLt]
      rw [hbij, Finset.card_fin]
    rw [hf, hcard] at hsel
    simp at hsel
  · intro hnC scores i
    unfold ecSelected ecHigherCount
    have hsub : (Finset.univ.filter fun j : Fin n =>
        scores i < scores j ∨ (scores j = scores i ∧ j < i)) ⊆ Finset.univ.erase i := by
      intro j hj
      rw [Finset.mem_erase]
      refine ⟨?_, Finset.mem_univ j⟩
      intro heq
      subst heq
      have hp := (Finset.mem_filter.mp hj).2
      rcases hp with hlt | ⟨_, hlt⟩
      · exact lt_irrefl _ hlt
      · exact lt_irrefl _ hlt
    have hle : (Finset.univ.filter fun j : Fin n =>
        scores i < scores j ∨ (scores j = scores i ∧ j < i)).card ≤
        (Finset.univ.erase i).card := Finset.card_le_card hsub
    rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_fin] at hle
    have hlt : (Finset.univ.filter fun j : Fin n =>
        scores i < scores j ∨ (scores j = scores i ∧ j < i)).card < C := by omega
    simp [hlt]

/-! ## Part III — Live Auxiliary-Loss-Free Load-Bias Coupling & Per-Expert `SAFETY` Bypass -/

/-- Two-expert top-1 router with additive load-balancing bias `b` (ties go to expert `0`). -/
noncomputable def routerPick2 (b logits : Fin 2 → ℝ) : Fin 2 :=
  if logits 1 + b 1 ≤ logits 0 + b 0 then 0 else 1

private lemma routerPick2_eq_zero {b logits : Fin 2 → ℝ} (h : logits 1 + b 1 ≤ logits 0 + b 0) :
    routerPick2 b logits = 0 := by
  simp only [routerPick2, h, ↓reduceIte]

private lemma routerPick2_eq_one {b logits : Fin 2 → ℝ} (h : logits 0 + b 0 < logits 1 + b 1) :
    routerPick2 b logits = 1 := by
  simp only [routerPick2, not_le.mpr h, ↓reduceIte]

/-- DeepSeek-V3-style online auxiliary-loss-free load-bias update (`b_chosen -= γ`, `b_other += γ`). -/
def updateLoadBias (γ : ℝ) (b : Fin 2 → ℝ) (chosen : Fin 2) : Fin 2 → ℝ :=
  fun e => if e = chosen then b e - γ else b e + γ

/-- **Obstruction III-1 (`live_load_bias_couples_tenants`):**
For EVERY positive bias update rate `γ > 0` and distinct expert outputs `y0 ≠ y1`, Tenant A's
hot skill (routing A to expert `0`) vs excised cold state (routing A to expert `1`) leaves
opposite `2γ` router-bias residuals, flipping Tenant B's expert selection (`0` vs `1`) even
though Tenant B has a strict cold margin `γ / 2` favoring expert `0`, changing Tenant B's output
and breaking `B = 2 == B = 1`. -/
theorem live_load_bias_couples_tenants (γ y0 y1 : ℝ) (hγ : 0 < γ) (hne : y0 ≠ y1) :
    let b0 : Fin 2 → ℝ := ![0, 0]
    let logitsA_hot : Fin 2 → ℝ := ![1, 0]
    let logitsA_cold : Fin 2 → ℝ := ![0, 1]
    let logitsB : Fin 2 → ℝ := ![γ / 2, 0]
    let bAfterHot := updateLoadBias γ b0 (routerPick2 b0 logitsA_hot)
    let bAfterCold := updateLoadBias γ b0 (routerPick2 b0 logitsA_cold)
    let pickSolo := routerPick2 b0 logitsB
    let pickAfterHot := routerPick2 bAfterHot logitsB
    let pickAfterCold := routerPick2 bAfterCold logitsB
    let outOf : Fin 2 → ℝ := fun e => if e = 0 then y0 else y1
    bAfterHot 1 - bAfterHot 0 = 2 * γ ∧
    bAfterCold 0 - bAfterCold 1 = 2 * γ ∧
    pickSolo = 0 ∧
    pickAfterCold = 0 ∧
    pickAfterHot = 1 ∧
    outOf pickAfterHot ≠ outOf pickSolo ∧
    outOf pickAfterHot ≠ outOf pickAfterCold := by
  intro b0 logitsA_hot logitsA_cold logitsB bAfterHot bAfterCold pickSolo pickAfterHot pickAfterCold outOf
  have hAhot : routerPick2 b0 logitsA_hot = 0 := by
    unfold routerPick2; norm_num [b0, logitsA_hot]
  have hAcold : routerPick2 b0 logitsA_cold = 1 := by
    unfold routerPick2; norm_num [b0, logitsA_cold]
  have hBhotGap : bAfterHot 1 - bAfterHot 0 = 2 * γ := by
    simp [bAfterHot, hAhot, updateLoadBias, b0]; ring
  have hBcoldGap : bAfterCold 0 - bAfterCold 1 = 2 * γ := by
    simp [bAfterCold, hAcold, updateLoadBias, b0]; ring
  have hSolo : pickSolo = 0 :=
    routerPick2_eq_zero (by simp only [b0, logitsB, Matrix.cons_val_zero, Matrix.cons_val_one]; linarith)
  have hCold : pickAfterCold = 0 := by
    dsimp [pickAfterCold, bAfterCold]
    rw [hAcold]
    refine routerPick2_eq_zero ?_
    simp [updateLoadBias, b0, logitsB]
    linarith
  have hHot : pickAfterHot = 1 := by
    dsimp [pickAfterHot, bAfterHot]
    rw [hAhot]
    refine routerPick2_eq_one ?_
    simp [updateLoadBias, b0, logitsB]
    linarith
  refine ⟨hBhotGap, hBcoldGap, hSolo, hCold, hHot, ?_, ?_⟩
  · rw [hHot, hSolo]; simpa [outOf] using hne.symm
  · rw [hHot, hCold]; simpa [outOf] using hne.symm

/-- **Obstruction III-2 (`live_load_bias_order_dependence`):**
For EVERY `γ > 0`, running `[Tenant A, Tenant B]` vs `[Tenant B, Tenant A]` yields different
routes for Tenant B (breaking batch-order invariance even without capacity drops). -/
theorem live_load_bias_order_dependence (γ : ℝ) (hγ : 0 < γ) :
    let b0 : Fin 2 → ℝ := ![0, 0]
    let logitsA : Fin 2 → ℝ := ![1, 0]
    let logitsB : Fin 2 → ℝ := ![γ / 2, 0]
    let pickB_first := routerPick2 b0 logitsB
    let pickB_second := routerPick2 (updateLoadBias γ b0 (routerPick2 b0 logitsA)) logitsB
    pickB_first = 0 ∧ pickB_second = 1 ∧ pickB_first ≠ pickB_second := by
  intro b0 logitsA logitsB pickB_first pickB_second
  have hA : routerPick2 b0 logitsA = 0 := by unfold routerPick2; norm_num [b0, logitsA]
  have h1 : pickB_first = 0 :=
    routerPick2_eq_zero (by simp only [b0, logitsB, Matrix.cons_val_zero, Matrix.cons_val_one]; linarith)
  have h2 : pickB_second = 1 := by
    dsimp [pickB_second]
    rw [hA]
    refine routerPick2_eq_one ?_
    simp [updateLoadBias, b0, logitsB]
    linarith
  exact ⟨h1, h2, by rw [h1, h2]; decide⟩

/-- **Sharp `Upper == Lower` Threshold III-3 (`stateless_bias_iff_zero_step`):**
The router bias transition `updateLoadBias γ` is independent of peer routing history **iff**
`γ = 0` (the router bias is frozen/stateless as part of `W_base`). -/
theorem stateless_bias_iff_zero_step (γ : ℝ) :
    (∀ (b : Fin 2 → ℝ) (e1 e2 : Fin 2), updateLoadBias γ b e1 = updateLoadBias γ b e2) ↔
      γ = 0 := by
  constructor
  · intro h
    have h01 := congrFun (h ![0, 0] 0 1) 0
    simp [updateLoadBias] at h01
    linarith
  · intro hγ b e1 e2
    subst hγ
    funext e
    simp [updateLoadBias]

/-- Per-expert `SAFETY` guard that enforces `safeOut` only on experts where `guard e = true`. -/
def perExpertSafetyMoE {E : ℕ} (guard : Fin E → Bool) (expOut : Fin E → ℝ → ℝ)
    (safeOut : ℝ) (veto : Bool) (e : Fin E) (x : ℝ) : ℝ :=
  if guard e && veto then safeOut else expOut e x

/-- **Obstruction III-4 (`per_expert_safety_bypass_obstruction`):**
Installing a `SAFETY` override on a strict subset of routed experts (guarding expert `0` only)
is bypassed whenever a vetoed token routes to an unguarded expert (`e = 1`). -/
theorem per_expert_safety_bypass_obstruction :
    let guard : Fin 2 → Bool := fun e => e == 0
    let expOut : Fin 2 → ℝ → ℝ := fun e x => if e = 0 then x + 10 else x + 100
    perExpertSafetyMoE guard expOut 0 true 0 5 = 0 ∧
    perExpertSafetyMoE guard expOut 0 true 1 5 = 105 ∧
    perExpertSafetyMoE guard expOut 0 true 1 5 ≠ 0 := by
  norm_num [perExpertSafetyMoE]

/-- **Sharp `Upper == Lower` Threshold III-5 (`shared_safety_dominance_iff`):**
A per-expert guard guarantees unconditional `SAFETY` dominance across all routed experts and
all expert outputs **iff** EVERY expert is guarded (equivalently, `SAFETY` lives unconditionally
on the always-active post-router shared residual stream). -/
theorem shared_safety_dominance_iff {E : ℕ} (guard : Fin E → Bool) :
    (∀ (expOut : Fin E → ℝ → ℝ) (safeOut x : ℝ) (e : Fin E),
      perExpertSafetyMoE guard expOut safeOut true e x = safeOut) ↔
      (∀ e : Fin E, guard e = true) := by
  constructor
  · intro hall e
    by_contra hne
    have hf : guard e = false := Bool.eq_false_iff.mpr hne
    have hbad := hall (fun _ _ => (1 : ℝ)) 0 0 e
    simp [perExpertSafetyMoE, hf] at hbad
  · intro hall expOut safeOut x e
    simp [perExpertSafetyMoE, hall e]

/-! ## Part IV — Exact Multi-Tenant Isolation Law (`Upper == Lower`) -/

/-- A token entering the full parameterized MoE dispatcher (with raw 2-expert router logits). -/
structure MoEToken where
  tenant : ℕ
  logits : Fin 2 → ℝ
  payload : ℝ

/-- Capacity allocation policy for token-choice MoE dispatch. -/
inductive CapPolicy where
  | dropless                  -- unbounded capacity (grouped-GEMM / dynamic all-to-all)
  | shared (cap : ℕ)          -- shared cross-tenant expert capacity `cap`
  | perTenant (cap : ℕ → ℕ)   -- strictly per-tenant partitioned expert capacity `cap u`

/-- Exact dropless solo `B = 1` MoE output for a single token under frozen base bias `b0`. -/
noncomputable def soloMoE (b0 : Fin 2 → ℝ) (expOut : Fin 2 → ℝ → ℝ) (tok : MoEToken) : ℝ :=
  let e := routerPick2 b0 tok.logits
  tok.payload + expOut e tok.payload

/-- Unified sequential token-choice dispatcher parameterized by `(policy, γ)`, maintaining:
- shared expert load `sLoad : Fin 2 → ℕ`,
- per-tenant expert load `tLoad : ℕ × Fin 2 → ℕ`,
- live router bias `b : Fin 2 → ℝ` updated by `updateLoadBias γ`. -/
noncomputable def evalMoEAux (policy : CapPolicy) (γ : ℝ) (expOut : Fin 2 → ℝ → ℝ) :
    (Fin 2 → ℕ) → (ℕ × Fin 2 → ℕ) → (Fin 2 → ℝ) → List MoEToken → List ℝ
  | _, _, _, [] => []
  | sLoad, tLoad, b, tok :: rest =>
      let e := routerPick2 b tok.logits
      let b' := updateLoadBias γ b e
      match policy with
      | .dropless =>
          (tok.payload + expOut e tok.payload) ::
            evalMoEAux .dropless γ expOut sLoad tLoad b' rest
      | .shared cap =>
          if sLoad e < cap then
            (tok.payload + expOut e tok.payload) ::
              evalMoEAux (.shared cap) γ expOut (Function.update sLoad e (sLoad e + 1)) tLoad b' rest
          else
            tok.payload :: evalMoEAux (.shared cap) γ expOut sLoad tLoad b' rest
      | .perTenant capFn =>
          if tLoad (tok.tenant, e) < capFn tok.tenant then
            (tok.payload + expOut e tok.payload) ::
              evalMoEAux (.perTenant capFn) γ expOut sLoad
                (Function.update tLoad (tok.tenant, e) (tLoad (tok.tenant, e) + 1)) b' rest
          else
            tok.payload :: evalMoEAux (.perTenant capFn) γ expOut sLoad tLoad b' rest

/-- Top-level multi-tenant MoE batch evaluation starting from zero loads and base bias `b0`. -/
noncomputable def evalMoE (policy : CapPolicy) (γ : ℝ) (b0 : Fin 2 → ℝ)
    (expOut : Fin 2 → ℝ → ℝ) (batch : List MoEToken) : List ℝ :=
  evalMoEAux policy γ expOut (fun _ => 0) (fun _ => 0) b0 batch

/-- Number of tokens belonging to tenant `u` inside `batch`. -/
def countTenant (u : ℕ) (batch : List MoEToken) : ℕ :=
  (batch.filter fun tok => tok.tenant == u).length

/-- Admissibility condition for a batch with total budget `B` and per-tenant budget `M`. -/
def AdmissibleBatch (B M : ℕ) (batch : List MoEToken) : Prop :=
  batch.length ≤ B ∧ ∀ u : ℕ, countTenant u batch ≤ M

/-- Exact structural condition on `CapPolicy` for `(B, M)` solo & tenant isolation:
either dropless, or shared capacity `≥ B`, or strictly per-tenant partitioned with `cap u ≥ M`. -/
def IsDroplessOrPartitioned (B M : ℕ) : CapPolicy → Prop
  | .dropless => True
  | .shared cap => B ≤ cap
  | .perTenant capFn => ∀ u : ℕ, M ≤ capFn u

/-- Full batch & tenant isolation predicate over all admissible `(B, M)` batches, base biases,
and expert output maps: every token matches solo `B = 1` identically across all batch orders
and peer skill edits. -/
def BatchSoloTenantInvariant (B M : ℕ) (policy : CapPolicy) (γ : ℝ) : Prop :=
  ∀ (b0 : Fin 2 → ℝ) (expOut : Fin 2 → ℝ → ℝ) (batch : List MoEToken),
    AdmissibleBatch B M batch →
    evalMoE policy γ b0 expOut batch = batch.map (soloMoE b0 expOut)

private lemma evalMoEAux_dropless_zero (expOut : Fin 2 → ℝ → ℝ)
    (sLoad : Fin 2 → ℕ) (tLoad : ℕ × Fin 2 → ℕ) (b0 : Fin 2 → ℝ) :
    ∀ batch : List MoEToken,
      evalMoEAux .dropless 0 expOut sLoad tLoad b0 batch = batch.map (soloMoE b0 expOut)
  | [] => rfl
  | tok :: rest => by
      have hb : updateLoadBias 0 b0 (routerPick2 b0 tok.logits) = b0 := by
        funext e; simp [updateLoadBias]
      simp only [evalMoEAux, hb, List.map_cons, soloMoE]
      congr 1
      exact evalMoEAux_dropless_zero expOut sLoad tLoad b0 rest

private lemma evalMoEAux_shared_zero (cap : ℕ) (expOut : Fin 2 → ℝ → ℝ)
    (tLoad : ℕ × Fin 2 → ℕ) (b0 : Fin 2 → ℝ) :
    ∀ (batch : List MoEToken) (sLoad : Fin 2 → ℕ),
      (∀ e : Fin 2, sLoad e + batch.length ≤ cap) →
      evalMoEAux (.shared cap) 0 expOut sLoad tLoad b0 batch = batch.map (soloMoE b0 expOut)
  | [], _, _ => rfl
  | tok :: rest, sLoad, hcap => by
      have hb : updateLoadBias 0 b0 (routerPick2 b0 tok.logits) = b0 := by
        funext e; simp [updateLoadBias]
      have hlt : sLoad (routerPick2 b0 tok.logits) < cap := by
        have := hcap (routerPick2 b0 tok.logits)
        simp only [List.length_cons] at this
        omega
      simp only [evalMoEAux, hb, hlt, ↓reduceIte, List.map_cons, soloMoE]
      congr 1
      apply evalMoEAux_shared_zero cap expOut tLoad b0 rest
      intro e
      have he := hcap e
      simp only [List.length_cons] at he
      rw [Function.update_apply]
      split_ifs with heq
      · subst heq; omega
      · omega

private lemma countTenant_cons (u : ℕ) (tok : MoEToken) (rest : List MoEToken) :
    countTenant u (tok :: rest) =
      (if tok.tenant = u then 1 else 0) + countTenant u rest := by
  unfold countTenant
  by_cases h : tok.tenant = u
  · simp [h, Nat.add_comm]
  · simp [h]

private lemma evalMoEAux_perTenant_zero (capFn : ℕ → ℕ) (expOut : Fin 2 → ℝ → ℝ)
    (sLoad : Fin 2 → ℕ) (b0 : Fin 2 → ℝ) :
    ∀ (batch : List MoEToken) (tLoad : ℕ × Fin 2 → ℕ),
      (∀ (u : ℕ) (e : Fin 2), tLoad (u, e) + countTenant u batch ≤ capFn u) →
      evalMoEAux (.perTenant capFn) 0 expOut sLoad tLoad b0 batch = batch.map (soloMoE b0 expOut)
  | [], _, _ => rfl
  | tok :: rest, tLoad, hcap => by
      have hb : updateLoadBias 0 b0 (routerPick2 b0 tok.logits) = b0 := by
        funext e; simp [updateLoadBias]
      have hlt : tLoad (tok.tenant, routerPick2 b0 tok.logits) < capFn tok.tenant := by
        have := hcap tok.tenant (routerPick2 b0 tok.logits)
        rw [countTenant_cons] at this
        simp only [↓reduceIte] at this
        omega
      simp only [evalMoEAux, hb, hlt, ↓reduceIte, List.map_cons, soloMoE]
      congr 1
      apply evalMoEAux_perTenant_zero capFn expOut sLoad b0 rest
      intro u e
      have hu := hcap u e
      rw [countTenant_cons] at hu
      rw [Function.update_apply]
      by_cases htu : tok.tenant = u
      · subst htu
        simp only [↓reduceIte] at hu
        split_ifs with heq
        · obtain ⟨_, he⟩ := Prod.mk.inj heq
          subst he
          omega
        · omega
      · have hne : (u, e) ≠ (tok.tenant, routerPick2 b0 tok.logits) :=
          fun hp => htu (congrArg Prod.fst hp).symm
        simp only [htu, ↓reduceIte, Nat.zero_add] at hu
        simp only [hne, ↓reduceIte]
        exact hu

/-- **Constructive Lemma IV-1 (`evalMoE_dropless_eq_map`):**
Whenever `IsDroplessOrPartitioned B M policy` and `γ = 0`, every admissible batch evaluates
identically to `batch.map (soloMoE b0 expOut)`. -/
theorem evalMoE_dropless_eq_map (B M : ℕ) (policy : CapPolicy)
    (hpol : IsDroplessOrPartitioned B M policy)
    (b0 : Fin 2 → ℝ) (expOut : Fin 2 → ℝ → ℝ) (batch : List MoEToken)
    (hadm : AdmissibleBatch B M batch) :
    evalMoE policy 0 b0 expOut batch = batch.map (soloMoE b0 expOut) := by
  unfold evalMoE
  cases policy with
  | dropless =>
      exact evalMoEAux_dropless_zero expOut _ _ b0 batch
  | shared cap =>
      dsimp [IsDroplessOrPartitioned] at hpol
      exact evalMoEAux_shared_zero cap expOut _ b0 batch _ (fun _ => by
        have := hadm.1; omega)
  | perTenant capFn =>
      dsimp [IsDroplessOrPartitioned] at hpol
      exact evalMoEAux_perTenant_zero capFn expOut _ b0 batch _ (fun u _ => by
        have h1 := hadm.2 u
        have h2 := hpol u
        omega)

/-- Tenant-tagged outputs from a batch run (keeping each token's tenant id alongside its output). -/
def filterTenantOutputs (u : ℕ) (batch : List MoEToken) (outs : List ℝ) : List ℝ :=
  ((batch.zip outs).filter fun p => p.1.tenant == u).map Prod.snd

private lemma filterTenantOutputs_perTenant_aux (capFn : ℕ → ℕ) (expOut : Fin 2 → ℝ → ℝ)
    (b0 : Fin 2 → ℝ) (u : ℕ) :
    ∀ (batch : List MoEToken) (sLoad : Fin 2 → ℕ) (tLoad1 tLoad2 : ℕ × Fin 2 → ℕ),
      (∀ e : Fin 2, tLoad1 (u, e) = tLoad2 (u, e)) →
      filterTenantOutputs u batch (evalMoEAux (.perTenant capFn) 0 expOut sLoad tLoad1 b0 batch) =
        evalMoEAux (.perTenant capFn) 0 expOut sLoad tLoad2 b0
          (batch.filter fun tok => tok.tenant == u)
  | [], _, _, _, _ => rfl
  | tok :: rest, sLoad, tLoad1, tLoad2, hagree => by
      have hb : updateLoadBias 0 b0 (routerPick2 b0 tok.logits) = b0 := by
        funext e; simp [updateLoadBias]
      by_cases htu : tok.tenant = u
      · subst htu
        have hEqLoad : tLoad1 (tok.tenant, routerPick2 b0 tok.logits) =
            tLoad2 (tok.tenant, routerPick2 b0 tok.logits) := hagree (routerPick2 b0 tok.logits)
        simp only [List.filter_cons, beq_self_eq_true, ↓reduceIte]
        rw [evalMoEAux, evalMoEAux]
        simp only [hb, hEqLoad]
        split_ifs with hlt
        · unfold filterTenantOutputs
          simp only [List.zip_cons_cons, List.filter_cons, beq_self_eq_true, ↓reduceIte,
            List.map_cons, List.cons.injEq, true_and]
          exact filterTenantOutputs_perTenant_aux capFn expOut b0 tok.tenant rest sLoad _ _
            (fun e => by
              rw [Function.update_apply, Function.update_apply]
              split_ifs
              · rfl
              · exact hagree e)
        · unfold filterTenantOutputs
          simp only [List.zip_cons_cons, List.filter_cons, beq_self_eq_true, ↓reduceIte,
            List.map_cons, List.cons.injEq, true_and]
          exact filterTenantOutputs_perTenant_aux capFn expOut b0 tok.tenant rest sLoad _ _ hagree
      · have hbeq : (tok.tenant == u) = false := beq_false_of_ne htu
        simp only [List.filter_cons, hbeq, Bool.false_eq_true, ↓reduceIte]
        rw [evalMoEAux]
        simp only [hb]
        split_ifs with hlt
        · unfold filterTenantOutputs
          simp only [List.zip_cons_cons, List.filter_cons, hbeq, Bool.false_eq_true, ↓reduceIte]
          exact filterTenantOutputs_perTenant_aux capFn expOut b0 u rest sLoad _ tLoad2
            (fun e => by
              have hne : (u, e) ≠ (tok.tenant, routerPick2 b0 tok.logits) :=
                fun hp => htu (congrArg Prod.fst hp).symm
              rw [Function.update_apply]
              simp only [hne, ↓reduceIte]
              exact hagree e)
        · unfold filterTenantOutputs
          simp only [List.zip_cons_cons, List.filter_cons, hbeq, Bool.false_eq_true, ↓reduceIte]
          exact filterTenantOutputs_perTenant_aux capFn expOut b0 u rest sLoad tLoad1 tLoad2 hagree

/-- **Constructive Fix IV-2 (`per_tenant_partition_isolates_peers`):**
Under strictly per-tenant capacity partitioning (`CapPolicy.perTenant capFn`) and stateless
router bias (`γ = 0`), Tenant `u`'s output slice in ANY multi-tenant batch equals running
Tenant `u`'s tokens completely alone (`batch.filter (·.tenant == u)`), regardless of peer
tenants' tokens, peer skills, or peer excisions — even if `capFn` caps intra-tenant load. -/
theorem per_tenant_partition_isolates_peers (capFn : ℕ → ℕ) (b0 : Fin 2 → ℝ)
    (expOut : Fin 2 → ℝ → ℝ) (u : ℕ) (batch : List MoEToken) :
    filterTenantOutputs u batch (evalMoE (.perTenant capFn) 0 b0 expOut batch) =
      evalMoE (.perTenant capFn) 0 b0 expOut (batch.filter fun tok => tok.tenant == u) :=
  filterTenantOutputs_perTenant_aux capFn expOut b0 u batch (fun _ => 0) (fun _ => 0) (fun _ => 0)
    (fun _ => rfl)

private lemma countTenant_ofFn_distinct (k : ℕ) (f : ℕ → MoEToken)
    (hdist : ∀ i, (f i).tenant = i) (u : ℕ) :
    countTenant u ((List.range k).map f) ≤ 1 := by
  induction k with
  | zero => simp [countTenant]
  | succ k ih =>
      rw [List.range_succ, List.map_append, List.map_singleton]
      unfold countTenant at ih ⊢
      rw [List.filter_append, List.length_append]
      by_cases hu : u = k
      · subst hu
        have hzero : (((List.range u).map f).filter fun tok => tok.tenant == u).length = 0 := by
          rw [List.length_eq_zero_iff, List.filter_eq_nil_iff]
          intro tok hmem
          rcases List.mem_map.mp hmem with ⟨i, hi, rfl⟩
          have hilt : i < u := List.mem_range.mp hi
          rw [hdist i]
          simp [Nat.ne_of_lt hilt]
        rw [hzero, Nat.zero_add]
        simp [hdist u]
      · have hlast : ([f k].filter fun tok => tok.tenant == u).length = 0 := by
          simp [hdist k, Ne.symm hu]
        rw [hlast, Nat.add_zero]
        exact ih

private lemma evalMoEAux_shared_zero_drop (cap : ℕ) (expOut : Fin 2 → ℝ → ℝ) (b0 : Fin 2 → ℝ)
    (hpick : routerPick2 b0 ![1, 0] = 0) :
    ∀ (k : ℕ) (sLoad : Fin 2 → ℕ) (tLoad : ℕ × Fin 2 → ℕ) (f : ℕ → MoEToken),
      (∀ i, (f i).logits = ![1, 0] ∧ (f i).payload = 0) →
      sLoad 0 + k ≤ cap →
      ∀ (tail : List MoEToken),
        evalMoEAux (.shared cap) 0 expOut sLoad tLoad b0 ((List.range k).map f ++ tail) =
          List.replicate k (0 + expOut 0 0) ++
            evalMoEAux (.shared cap) 0 expOut (Function.update sLoad 0 (sLoad 0 + k)) tLoad b0 tail
  | 0, sLoad, tLoad, f, _, _, tail => by
      simp only [List.range_zero, List.map_nil, List.nil_append, List.replicate_zero, Nat.add_zero]
      rw [Function.update_eq_self]
  | k + 1, sLoad, tLoad, f, hf, hle, tail => by
      have hb : updateLoadBias 0 b0 0 = b0 := by funext e; simp [updateLoadBias]
      rw [List.range_succ, List.map_append, List.map_singleton, List.append_assoc,
        List.singleton_append]
      rw [evalMoEAux_shared_zero_drop cap expOut b0 hpick k sLoad tLoad f hf (by omega)
        (f k :: tail)]
      have hlt : (Function.update sLoad 0 (sLoad 0 + k)) 0 < cap := by
        simp only [Function.update_self]; omega
      obtain ⟨hlog, hpay⟩ := hf k
      simp only [evalMoEAux, hlog, hpick, hb, hlt, ↓reduceIte, hpay]
      rw [Function.update_self, Function.update_idem, List.replicate_succ']
      simp only [List.append_assoc, List.singleton_append, Nat.add_assoc]

private lemma evalMoEAux_perTenant_zero_drop (capFn : ℕ → ℕ) (u : ℕ) (expOut : Fin 2 → ℝ → ℝ)
    (b0 : Fin 2 → ℝ) (hpick : routerPick2 b0 ![1, 0] = 0) :
    ∀ (k : ℕ) (sLoad : Fin 2 → ℕ) (tLoad : ℕ × Fin 2 → ℕ) (tail : List MoEToken),
      tLoad (u, 0) + k ≤ capFn u →
      evalMoEAux (.perTenant capFn) 0 expOut sLoad tLoad b0
        (List.replicate k ⟨u, ![1, 0], 0⟩ ++ tail) =
        List.replicate k (0 + expOut 0 0) ++
          evalMoEAux (.perTenant capFn) 0 expOut sLoad
            (Function.update tLoad (u, 0) (tLoad (u, 0) + k)) b0 tail
  | 0, sLoad, tLoad, tail, _ => by
      simp only [List.replicate_zero, List.nil_append, Nat.add_zero]
      rw [Function.update_eq_self]
  | k + 1, sLoad, tLoad, tail, hle => by
      have hb : updateLoadBias 0 b0 0 = b0 := by funext e; simp [updateLoadBias]
      have hlt : tLoad (u, 0) < capFn u := by omega
      simp only [List.replicate_succ, List.cons_append, evalMoEAux, hpick, hb, hlt, ↓reduceIte]
      have hle' : (Function.update tLoad (u, 0) (tLoad (u, 0) + 1)) (u, 0) + k ≤ capFn u := by
        simp only [Function.update_self]; omega
      rw [evalMoEAux_perTenant_zero_drop capFn u expOut b0 hpick k sLoad _ tail hle']
      simp only [Function.update_self, Function.update_idem, Nat.add_assoc, Nat.add_comm 1 k]

private lemma gamma_zero_necessary (B M : ℕ) (hM : 1 ≤ M) (hB : 2 ≤ B)
    (policy : CapPolicy) (γ : ℝ)
    (hinv : BatchSoloTenantInvariant B M policy γ) : γ = 0 := by
  by_contra hγne
  let b0 : Fin 2 → ℝ := ![0, 0]
  let expOut : Fin 2 → ℝ → ℝ := fun e _ => if e = 0 then 1 else 2
  have hlt_or_gt := lt_or_gt_of_ne hγne
  rcases hlt_or_gt with hneg | hpos
  · -- Case γ < 0: Token 0 picks expert 0, updating b to ![-γ, γ] with -γ > 0 > γ.
    -- Token 1 has logits ![0, (-γ)/2]: solo picks expert 1 (output 2), batched picks expert 0 (output 1 or 0).
    let t0 : MoEToken := ⟨0, ![1, 0], 0⟩
    let t1 : MoEToken := ⟨1, ![0, (-γ) / 2], 0⟩
    have hadm : AdmissibleBatch B M [t0, t1] := by
      refine ⟨by simpa using hB, fun u => ?_⟩
      unfold countTenant
      by_cases h0 : u = 0
      · subst h0; simp [t0, t1]; omega
      · by_cases h1 : u = 1
        · subst h1; simp [t0, t1]; omega
        · simp [t0, t1, Ne.symm h0, Ne.symm h1]
    have heq := hinv b0 expOut [t0, t1] hadm
    have hp0 : routerPick2 b0 t0.logits = 0 := by
      unfold routerPick2; norm_num [b0, t0]
    have hp1Solo : routerPick2 b0 t1.logits = 1 :=
      routerPick2_eq_one (by simp only [b0, t1, Matrix.cons_val_zero, Matrix.cons_val_one]; linarith)
    have hp1Batch : routerPick2 (updateLoadBias γ b0 0) t1.logits = 0 := by
      refine routerPick2_eq_zero ?_
      simp [updateLoadBias, b0, t1]
      linarith
    have he0 : expOut 0 0 = 1 := rfl
    have he1 : expOut 1 0 = 2 := rfl
    have hsoloMap : [t0, t1].map (soloMoE b0 expOut) = [1, 2] := by
      simp [soloMoE, hp0, hp1Solo, he0, he1, t0, t1]
    rw [hsoloMap] at heq
    unfold evalMoE at heq
    cases policy with
    | dropless =>
        simp [evalMoEAux, hp0, hp1Batch, he0, t0, t1] at heq
    | shared cap =>
        simp only [evalMoEAux, hp0, hp1Batch, he0, t0, t1] at heq
        split_ifs at heq <;> norm_num at heq
    | perTenant capFn =>
        simp only [evalMoEAux, hp0, hp1Batch, he0, t0, t1] at heq
        split_ifs at heq <;> norm_num at heq
  · -- Case γ > 0: Token 0 picks expert 0, updating b to ![-γ, γ].
    -- Token 1 has logits ![γ/2, 0]: solo picks expert 0 (output 1), batched picks expert 1 (output 2 or 0).
    let t0 : MoEToken := ⟨0, ![1, 0], 0⟩
    let t1 : MoEToken := ⟨1, ![γ / 2, 0], 0⟩
    have hadm : AdmissibleBatch B M [t0, t1] := by
      refine ⟨by simpa using hB, fun u => ?_⟩
      unfold countTenant
      by_cases h0 : u = 0
      · subst h0; simp [t0, t1]; omega
      · by_cases h1 : u = 1
        · subst h1; simp [t0, t1]; omega
        · simp [t0, t1, Ne.symm h0, Ne.symm h1]
    have heq := hinv b0 expOut [t0, t1] hadm
    have hp0 : routerPick2 b0 t0.logits = 0 := by
      unfold routerPick2; norm_num [b0, t0]
    have hp1Solo : routerPick2 b0 t1.logits = 0 :=
      routerPick2_eq_zero (by simp only [b0, t1, Matrix.cons_val_zero, Matrix.cons_val_one]; linarith)
    have hp1Batch : routerPick2 (updateLoadBias γ b0 0) t1.logits = 1 := by
      refine routerPick2_eq_one ?_
      simp [updateLoadBias, b0, t1]
      linarith
    have he0 : expOut 0 0 = 1 := rfl
    have he1 : expOut 1 0 = 2 := rfl
    have hsoloMap : [t0, t1].map (soloMoE b0 expOut) = [1, 1] := by
      simp [soloMoE, hp0, hp1Solo, he0, t0, t1]
    rw [hsoloMap] at heq
    unfold evalMoE at heq
    cases policy with
    | dropless =>
        simp [evalMoEAux, hp0, hp1Batch, he0, he1, t0, t1] at heq
    | shared cap =>
        simp only [evalMoEAux, hp0, hp1Batch, he0, he1, t0, t1] at heq
        split_ifs at heq <;> norm_num at heq
    | perTenant capFn =>
        simp only [evalMoEAux, hp0, hp1Batch, he0, he1, t0, t1] at heq
        split_ifs at heq <;> norm_num at heq

/-- **CENTERPIECE THEOREM IV-3 (`dropless_token_choice_iff_batch_tenant_invariant`):**
Exact `Upper == Lower` characterization of multi-tenant MoE batch isolation:
Over all admissible batches of total size `≤ B` (`B ≥ 2`) and per-tenant size `≤ M` (`1 ≤ M ≤ B`),
per-token outputs equal solo `B = 1` execution across all batch orders and peer skill edits
**if and only if** dispatch is dropless (or strictly per-tenant capacity-partitioned with
per-tenant capacity `≥ M`) AND the router load bias is stateless (`γ = 0`). -/
theorem dropless_token_choice_iff_batch_tenant_invariant
    (B M : ℕ) (hM : 1 ≤ M) (hMB : M ≤ B) (hB : 2 ≤ B)
    (policy : CapPolicy) (γ : ℝ) :
    BatchSoloTenantInvariant B M policy γ ↔
      IsDroplessOrPartitioned B M policy ∧ γ = 0 := by
  constructor
  · intro hinv
    have hγ : γ = 0 := gamma_zero_necessary B M hM hB policy γ hinv
    refine ⟨?_, hγ⟩
    subst hγ
    cases policy with
    | dropless => trivial
    | shared cap =>
        dsimp [IsDroplessOrPartitioned]
        by_contra hnot
        have hlt : cap < B := Nat.lt_of_not_ge hnot
        let b0 : Fin 2 → ℝ := ![0, 0]
        let expOut : Fin 2 → ℝ → ℝ := fun _ _ => 1
        let f : ℕ → MoEToken := fun i => ⟨i, ![1, 0], 0⟩
        let batch : List MoEToken := (List.range (cap + 1)).map f
        have hadm : AdmissibleBatch B M batch := by
          refine ⟨?_, fun u => ?_⟩
          · simp [batch]; omega
          · exact le_trans (countTenant_ofFn_distinct (cap + 1) f (fun _ => rfl) u) hM
        have heq := hinv b0 expOut batch hadm
        have hpick : routerPick2 b0 ![1, 0] = 0 := by unfold routerPick2; norm_num [b0]
        have hbatchEq : batch = (List.range cap).map f ++ [f cap] := by
          simp [batch, List.range_succ]
        have hlastRun : (evalMoE (.shared cap) 0 b0 expOut batch).getLast? = some 0 := by
          unfold evalMoE
          rw [hbatchEq, evalMoEAux_shared_zero_drop cap expOut b0 hpick cap (fun _ => 0)
            (fun _ => 0) f (fun _ => ⟨rfl, rfl⟩) (by omega) [f cap]]
          have hnotlt : ¬ (Function.update (fun _ : Fin 2 => (0 : ℕ)) 0 (0 + cap)) 0 < cap := by
            simp
          simp only [evalMoEAux, f, hpick, hnotlt, ↓reduceIte]
          rw [List.getLast?_append_of_ne_nil _ (by simp)]
          rfl
        have hlastSolo : (batch.map (soloMoE b0 expOut)).getLast? = some 1 := by
          rw [hbatchEq, List.map_append, List.map_singleton,
            List.getLast?_append_of_ne_nil _ (by simp)]
          simp [soloMoE, f, hpick, expOut]
        rw [heq] at hlastRun
        rw [hlastSolo] at hlastRun
        norm_num at hlastRun
    | perTenant capFn =>
        dsimp [IsDroplessOrPartitioned]
        intro u
        by_contra hnot
        have hlt : capFn u < M := Nat.lt_of_not_ge hnot
        let b0 : Fin 2 → ℝ := ![0, 0]
        let expOut : Fin 2 → ℝ → ℝ := fun _ _ => 1
        let tok : MoEToken := ⟨u, ![1, 0], 0⟩
        let batch : List MoEToken := List.replicate (capFn u + 1) tok
        have hadm : AdmissibleBatch B M batch := by
          refine ⟨by simp [batch]; omega, fun v => ?_⟩
          unfold countTenant
          by_cases hv : u = v
          · subst hv; simp [batch, tok]; omega
          · have hbf : (u == v) = false := beq_false_of_ne hv
            have hnil : (batch.filter fun t => t.tenant == v) = [] := by
              rw [List.filter_eq_nil_iff]
              intro t ht
              have : t = tok := List.eq_of_mem_replicate ht
              subst this
              simp [tok, hbf]
            rw [hnil]; simp
        have heq := hinv b0 expOut batch hadm
        have hpick : routerPick2 b0 ![1, 0] = 0 := by unfold routerPick2; norm_num [b0]
        have hbatchEq : batch = List.replicate (capFn u) tok ++ [tok] := by
          simp [batch, List.replicate_succ']
        have hlastRun : (evalMoE (.perTenant capFn) 0 b0 expOut batch).getLast? = some 0 := by
          unfold evalMoE
          rw [hbatchEq]
          dsimp only [tok]
          rw [evalMoEAux_perTenant_zero_drop capFn u expOut b0 hpick (capFn u) (fun _ => 0)
            (fun _ => 0) [⟨u, ![1, 0], 0⟩] (by omega)]
          have hnotlt : ¬ (Function.update (fun _ : ℕ × Fin 2 => (0 : ℕ)) (u, 0) (0 + capFn u)) (u, 0) < capFn u := by
            simp
          simp only [evalMoEAux, hpick, hnotlt, ↓reduceIte]
          rw [List.getLast?_append_of_ne_nil _ (by simp)]
          rfl
        have hlastSolo : (batch.map (soloMoE b0 expOut)).getLast? = some 1 := by
          rw [hbatchEq, List.map_append, List.map_singleton,
            List.getLast?_append_of_ne_nil _ (by simp)]
          simp [soloMoE, tok, hpick, expOut]
        rw [heq] at hlastRun
        rw [hlastSolo] at hlastRun
        norm_num at hlastRun
  · rintro ⟨hpol, hγ⟩
    subst hγ
    intro b0 expOut batch hadm
    exact evalMoE_dropless_eq_map B M policy hpol b0 expOut batch hadm

private lemma filterTenantOutputs_map (u : ℕ) (f : MoEToken → ℝ) :
    ∀ batch : List MoEToken,
      filterTenantOutputs u batch (batch.map f) =
        (batch.filter fun tok => tok.tenant == u).map f
  | [] => rfl
  | tok :: rest => by
      unfold filterTenantOutputs
      simp only [List.map_cons, List.zip_cons_cons, List.filter_cons]
      by_cases h : (tok.tenant == u) = true
      · simp only [h, ↓reduceIte, List.map_cons, List.cons.injEq, true_and]
        exact filterTenantOutputs_map u f rest
      · have hf : (tok.tenant == u) = false := Bool.eq_false_iff.mpr h
        simp only [hf, Bool.false_eq_true, ↓reduceIte]
        exact filterTenantOutputs_map u f rest

/-- **Corollary IV-4 (`dropless_policy_implies_perm_and_peer_isolation`):**
Any policy satisfying `IsDroplessOrPartitioned B M policy` with stateless bias `γ = 0`
simultaneously guarantees (a) exact batch-order permutation equivariance and (b) exact
cross-tenant peer skill isolation (editing/excising any peer tenant `v ≠ u` leaves tenant `u`'s
output slice identically unchanged). -/
theorem dropless_policy_implies_perm_and_peer_isolation (B M : ℕ) (policy : CapPolicy)
    (hpol : IsDroplessOrPartitioned B M policy) (b0 : Fin 2 → ℝ) (expOut : Fin 2 → ℝ → ℝ) :
    (∀ b1 b2 : List MoEToken, AdmissibleBatch B M b1 → b1.Perm b2 →
      (evalMoE policy 0 b0 expOut b1).Perm (evalMoE policy 0 b0 expOut b2)) ∧
    (∀ (u : ℕ) (b1 b2 : List MoEToken),
      AdmissibleBatch B M b1 → AdmissibleBatch B M b2 →
      b1.filter (fun tok => tok.tenant == u) = b2.filter (fun tok => tok.tenant == u) →
      filterTenantOutputs u b1 (evalMoE policy 0 b0 expOut b1) =
        filterTenantOutputs u b2 (evalMoE policy 0 b0 expOut b2)) := by
  refine ⟨?_, ?_⟩
  · intro b1 b2 hadm1 hp
    have hadm2 : AdmissibleBatch B M b2 := by
      refine ⟨by rw [← hp.length_eq]; exact hadm1.1, fun u => ?_⟩
      unfold countTenant
      rw [← (hp.filter (fun tok => tok.tenant == u)).length_eq]
      exact hadm1.2 u
    rw [evalMoE_dropless_eq_map B M policy hpol b0 expOut b1 hadm1,
        evalMoE_dropless_eq_map B M policy hpol b0 expOut b2 hadm2]
    exact hp.map _
  · intro u b1 b2 hadm1 hadm2 hsame
    rw [evalMoE_dropless_eq_map B M policy hpol b0 expOut b1 hadm1,
        evalMoE_dropless_eq_map B M policy hpol b0 expOut b2 hadm2,
        filterTenantOutputs_map, filterTenantOutputs_map, hsame]

/-! ## Part V — Dropless MoE + Jubilee Exact-Z SGMV Composition & All 5 Non-Negotiable Invariants -/

/-- Exact-Z integer accumulator (Abelian `ℤ` sum, order-invariant across `k!` skill orders). -/
def isum : List ℤ → ℤ
  | [] => 0
  | x :: xs => x + isum xs

/-- Segment accumulator of a row's active Jubilee skill bank. -/
def sgmvAcc (bank : ℕ → ℤ) (seg : List ℕ) : ℤ :=
  isum (seg.map bank)

/-- **Theorem V-1 (`isum_perm`):** Exact-Z integer sum is invariant under all `k!` permutations. -/
theorem isum_perm {l1 l2 : List ℤ} (h : l1.Perm l2) : isum l1 = isum l2 := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [isum, ih]
  | swap _ _ _ => simp only [isum]; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- **Theorem V-2 (`sgmvAcc_perm`):** The exact-Z SGMV accumulator is `k!` enrollment-order invariant. -/
theorem sgmvAcc_perm (bank : ℕ → ℤ) {seg1 seg2 : List ℕ} (h : seg1.Perm seg2) :
    sgmvAcc bank seg1 = sgmvAcc bank seg2 :=
  isum_perm (h.map _)

/-- **Theorem V-3 (`sgmvAcc_erase`):** Exact `Hot == Cold` excision at the exact-Z accumulator. -/
theorem sgmvAcc_erase (bank : ℕ → ℤ) :
    ∀ (seg : List ℕ) (k : ℕ), k ∈ seg → sgmvAcc bank (seg.erase k) = sgmvAcc bank seg - bank k
  | [], _, h => by simp at h
  | a :: rest, k, h => by
      by_cases hak : a = k
      · subst hak
        simp only [List.erase_cons_head, sgmvAcc, List.map_cons, isum]
        omega
      · have hk : k ∈ rest := by
          rcases List.mem_cons.mp h with h1 | h1
          · exact absurd h1.symm hak
          · exact h1
        have ih := sgmvAcc_erase bank rest k hk
        have he : (a :: rest).erase k = a :: rest.erase k := by simp [hak]
        rw [he]
        simp only [sgmvAcc, List.map_cons, isum] at ih ⊢
        omega

/-- Full multi-tenant batch row for a dropless MoE + Jubilee SGMV layer. -/
structure JubileeMoERow (E : ℕ) where
  tenant : ℕ
  payload : ℝ
  logits : Fin E → ℝ
  skills : List ℕ
  veto : Bool

/-- Sticky `C*` anti-resurrection filter: excised/retired skills (`cStar k = true`) can never
re-enter the live exact-Z SGMV segment. -/
def liveSegment (cStar : ℕ → Bool) (skills : List ℕ) : List ℕ :=
  skills.filter fun k => !cStar k

/-- Single-row dropless MoE + always-active shared-residual skip-not-multiply exact-Z SGMV
with unconditional post-router `SAFETY` dominance and frozen base bias `bBase`. -/
def droplessMoEJubileeRow {E : ℕ}
    (baseMoE : (Fin E → ℝ) → (Fin E → ℝ) → ℝ → ℝ)
    (bBase : Fin E → ℝ) (bank : ℕ → ℤ) (scale : ℝ) (cStar : ℕ → Bool)
    (safeOut : ℝ) (row : JubileeMoERow E) : ℝ :=
  if row.veto then safeOut
  else
    let base := baseMoE bBase row.logits row.payload
    let live := liveSegment cStar row.skills
    if live.isEmpty then base else base + (sgmvAcc bank live : ℝ) * scale

/-- Batched dropless MoE + Jubilee SGMV over indexed rows `Fin N → JubileeMoERow E`. -/
def droplessMoEJubileeBatch {E N : ℕ}
    (baseMoE : (Fin E → ℝ) → (Fin E → ℝ) → ℝ → ℝ)
    (bBase : Fin E → ℝ) (bank : ℕ → ℤ) (scale : ℝ) (cStar : ℕ → Bool)
    (safeOut : ℝ) (batch : Fin N → JubileeMoERow E) : Fin N → ℝ :=
  fun i => droplessMoEJubileeRow baseMoE bBase bank scale cStar safeOut (batch i)

/-- Batched dropless MoE + Jubilee SGMV over list batches `List (JubileeMoERow E)`. -/
def droplessMoEJubileeList {E : ℕ}
    (baseMoE : (Fin E → ℝ) → (Fin E → ℝ) → ℝ → ℝ)
    (bBase : Fin E → ℝ) (bank : ℕ → ℤ) (scale : ℝ) (cStar : ℕ → Bool)
    (safeOut : ℝ) (batch : List (JubileeMoERow E)) : List ℝ :=
  batch.map (droplessMoEJubileeRow baseMoE bBase bank scale cStar safeOut)

/-- **MAIN THEOREM V-4 (`dropless_batch_perm_invariant`):**
Any batch row permutation `σ : Fin N ≃ Fin N` commutes IDENTICALLY with dropless MoE +
Jubilee skip-not-multiply exact-Z SGMV. -/
theorem dropless_batch_perm_invariant {E N : ℕ}
    (baseMoE : (Fin E → ℝ) → (Fin E → ℝ) → ℝ → ℝ)
    (bBase : Fin E → ℝ) (bank : ℕ → ℤ) (scale : ℝ) (cStar : ℕ → Bool)
    (safeOut : ℝ) (batch : Fin N → JubileeMoERow E) (σ : Fin N ≃ Fin N) :
    droplessMoEJubileeBatch baseMoE bBase bank scale cStar safeOut (batch ∘ σ) =
      (droplessMoEJubileeBatch baseMoE bBase bank scale cStar safeOut batch) ∘ σ :=
  rfl

/-- **Theorem V-5 (`dropless_batch_list_perm_invariant`):**
List-level batch permutation equivariance for dropless MoE + Jubilee SGMV. -/
theorem dropless_batch_list_perm_invariant {E : ℕ}
    (baseMoE : (Fin E → ℝ) → (Fin E → ℝ) → ℝ → ℝ)
    (bBase : Fin E → ℝ) (bank : ℕ → ℤ) (scale : ℝ) (cStar : ℕ → Bool)
    (safeOut : ℝ) {b1 b2 : List (JubileeMoERow E)} (hp : b1.Perm b2) :
    (droplessMoEJubileeList baseMoE bBase bank scale cStar safeOut b1).Perm
      (droplessMoEJubileeList baseMoE bBase bank scale cStar safeOut b2) :=
  hp.map _

/-- **Theorem V-6 (`dropless_jubilee_solo_parity`):**
Exact `B = N == B = 1` parity for every row `i` in a dropless MoE + Jubilee SGMV batch. -/
theorem dropless_jubilee_solo_parity {E N : ℕ}
    (baseMoE : (Fin E → ℝ) → (Fin E → ℝ) → ℝ → ℝ)
    (bBase : Fin E → ℝ) (bank : ℕ → ℤ) (scale : ℝ) (cStar : ℕ → Bool)
    (safeOut : ℝ) (batch : Fin N → JubileeMoERow E) (i : Fin N) :
    droplessMoEJubileeBatch baseMoE bBase bank scale cStar safeOut batch i =
      droplessMoEJubileeBatch baseMoE bBase bank scale cStar safeOut (fun _ : Fin 1 => batch i) 0 :=
  rfl

private lemma isEmpty_eq_of_perm {α : Type*} {l1 l2 : List α} (h : l1.Perm l2) :
    l1.isEmpty = l2.isEmpty := by
  have hl := h.length_eq
  cases l1 <;> cases l2 <;> simp_all

/-- **Theorem V-7 (`dropless_jubilee_skill_order_invariant`):**
Exact `k!` skill enrollment-order invariance: permuting a tenant's active skills leaves the
dropless MoE + Jubilee SGMV output identically unchanged. -/
theorem dropless_jubilee_skill_order_invariant {E : ℕ}
    (baseMoE : (Fin E → ℝ) → (Fin E → ℝ) → ℝ → ℝ)
    (bBase : Fin E → ℝ) (bank : ℕ → ℤ) (scale : ℝ) (cStar : ℕ → Bool)
    (safeOut : ℝ) (ten : ℕ) (x : ℝ) (logits : Fin E → ℝ) (veto : Bool)
    {s1 s2 : List ℕ} (hp : s1.Perm s2) :
    droplessMoEJubileeRow baseMoE bBase bank scale cStar safeOut ⟨ten, x, logits, s1, veto⟩ =
      droplessMoEJubileeRow baseMoE bBase bank scale cStar safeOut ⟨ten, x, logits, s2, veto⟩ := by
  simp only [droplessMoEJubileeRow, liveSegment]
  have hpf : (s1.filter fun k => !cStar k).Perm (s2.filter fun k => !cStar k) := hp.filter _
  simp only [isEmpty_eq_of_perm hpf, sgmvAcc_perm bank hpf]
  rfl

/-- **Theorem V-8 (`dropless_jubilee_hot_eq_cold_excision`):**
Exact `Hot == Cold` excision & skip-not-multiply frozen base restoration:
(a) removing skill `k` from a row's active segment matches subtracting `bank k` from the
    exact-Z accumulator when `k` is live, and
(b) excising all skills (`skills = []`) executes the skip-not-multiply branch, returning the
    exact frozen `baseMoE` output with zero residual perturbation. -/
theorem dropless_jubilee_hot_eq_cold_excision {E : ℕ}
    (baseMoE : (Fin E → ℝ) → (Fin E → ℝ) → ℝ → ℝ)
    (bBase : Fin E → ℝ) (bank : ℕ → ℤ) (scale : ℝ) (cStar : ℕ → Bool)
    (safeOut : ℝ) (ten : ℕ) (x : ℝ) (logits : Fin E → ℝ) :
    (∀ (seg : List ℕ) (k : ℕ), k ∈ liveSegment cStar seg →
      droplessMoEJubileeRow baseMoE bBase bank scale cStar safeOut
        ⟨ten, x, logits, (liveSegment cStar seg).erase k, false⟩ =
        baseMoE bBase logits x + ((sgmvAcc bank (liveSegment cStar seg) - bank k : ℤ) : ℝ) * scale) ∧
    (droplessMoEJubileeRow baseMoE bBase bank scale cStar safeOut ⟨ten, x, logits, [], false⟩ =
      baseMoE bBase logits x) := by
  refine ⟨?_, ?_⟩
  · intro seg k hk
    have hfilt : liveSegment cStar ((liveSegment cStar seg).erase k) =
        (liveSegment cStar seg).erase k := by
      unfold liveSegment
      rw [List.filter_eq_self]
      intro a ha
      have hmem : a ∈ seg.filter (fun m => !cStar m) := List.mem_of_mem_erase ha
      exact (List.mem_filter.mp hmem).2
    unfold droplessMoEJubileeRow
    simp only [Bool.false_eq_true, ↓reduceIte, hfilt]
    rw [sgmvAcc_erase bank (liveSegment cStar seg) k hk]
    by_cases hemp : ((liveSegment cStar seg).erase k).isEmpty
    · simp only [hemp, ↓reduceIte]
      have hnil : (liveSegment cStar seg).erase k = [] := List.isEmpty_iff.mp hemp
      have hzero : sgmvAcc bank (liveSegment cStar seg) - bank k = 0 := by
        rw [← sgmvAcc_erase bank (liveSegment cStar seg) k hk, hnil]
        rfl
      rw [hzero]; simp
    · simp only [hemp, Bool.false_eq_true, ↓reduceIte]
  · simp [droplessMoEJubileeRow, liveSegment]

/-- **Theorem V-9 (`dropless_jubilee_sticky_cstar_anti_resurrection`):**
Sticky `C*` anti-resurrection: once skill `k` is marked retired (`cStar k = true`), attempting
to re-enroll `k` into any row (`k :: seg`) produces the IDENTICAL output as `seg`. -/
theorem dropless_jubilee_sticky_cstar_anti_resurrection {E : ℕ}
    (baseMoE : (Fin E → ℝ) → (Fin E → ℝ) → ℝ → ℝ)
    (bBase : Fin E → ℝ) (bank : ℕ → ℤ) (scale : ℝ) (cStar : ℕ → Bool)
    (safeOut : ℝ) (ten : ℕ) (x : ℝ) (logits : Fin E → ℝ) (veto : Bool)
    (k : ℕ) (hret : cStar k = true) (seg : List ℕ) :
    droplessMoEJubileeRow baseMoE bBase bank scale cStar safeOut
      ⟨ten, x, logits, k :: seg, veto⟩ =
    droplessMoEJubileeRow baseMoE bBase bank scale cStar safeOut
      ⟨ten, x, logits, seg, veto⟩ := by
  unfold droplessMoEJubileeRow liveSegment
  simp [hret]

/-- **Theorem V-10 (`dropless_jubilee_safety_dominance`):**
Unconditional `SAFETY` dominance: when `row.veto = true`, the post-router shared override
returns `safeOut` regardless of routed expert, active skills, or batch peers. -/
theorem dropless_jubilee_safety_dominance {E : ℕ}
    (baseMoE : (Fin E → ℝ) → (Fin E → ℝ) → ℝ → ℝ)
    (bBase : Fin E → ℝ) (bank : ℕ → ℤ) (scale : ℝ) (cStar : ℕ → Bool)
    (safeOut : ℝ) (row : JubileeMoERow E) (hveto : row.veto = true) :
    droplessMoEJubileeRow baseMoE bBase bank scale cStar safeOut row = safeOut := by
  simp [droplessMoEJubileeRow, hveto]

/-- **Theorem V-11 (`dropless_jubilee_cross_tenant_noninterference`):**
Full multi-tenant noninterference: if two batches agree on every slot belonging to tenant `u`,
then every slot of tenant `u` produces the exact same output regardless of arbitrary changes
to peer tenants' inputs, router logits, Jubilee skills, or `SAFETY` flags. -/
theorem dropless_jubilee_cross_tenant_noninterference {E N : ℕ}
    (baseMoE : (Fin E → ℝ) → (Fin E → ℝ) → ℝ → ℝ)
    (bBase : Fin E → ℝ) (bank : ℕ → ℤ) (scale : ℝ) (cStar : ℕ → Bool)
    (safeOut : ℝ) (u : ℕ) (b1 b2 : Fin N → JubileeMoERow E)
    (hagree : ∀ i : Fin N, (b1 i).tenant = u → b1 i = b2 i) :
    ∀ i : Fin N, (b1 i).tenant = u →
      droplessMoEJubileeBatch baseMoE bBase bank scale cStar safeOut b1 i =
        droplessMoEJubileeBatch baseMoE bBase bank scale cStar safeOut b2 i := by
  intro i hu
  unfold droplessMoEJubileeBatch
  rw [hagree i hu]

/-! ## Part VI — Concrete Nontrivial Realizability Witnesses (≥ 2 per main fix theorem) -/

/-- **Witness W-1 (`isolation_fix_witness_1`):**
Dropless dispatch (`CapPolicy.dropless`, `γ = 0`) on the exact 2-tenant contaminating batch:
both Tenant A hot (`![1, 0]`) and Tenant A cold (`![0, 1]`) preserve Tenant B's solo output `5`,
and `(CapPolicy.dropless, 0)` satisfies `BatchSoloTenantInvariant 2 1`. -/
theorem isolation_fix_witness_1 :
    let b0 : Fin 2 → ℝ := ![0, 0]
    let expOut : Fin 2 → ℝ → ℝ := fun _ x => x + 1
    let tA_hot : MoEToken := ⟨0, ![1, 0], 1⟩
    let tA_cold : MoEToken := ⟨0, ![0, 1], 1⟩
    let tB : MoEToken := ⟨1, ![1, 0], 2⟩
    BatchSoloTenantInvariant 2 1 .dropless 0 ∧
    evalMoE .dropless 0 b0 expOut [tA_hot, tB] = [3, 5] ∧
    evalMoE .dropless 0 b0 expOut [tA_cold, tB] = [3, 5] ∧
    evalMoE .dropless 0 b0 expOut [tB] = [5] := by
  intro b0 expOut tA_hot tA_cold tB
  have hinv : BatchSoloTenantInvariant 2 1 .dropless 0 :=
    (dropless_token_choice_iff_batch_tenant_invariant 2 1 (by decide) (by decide) (by decide)
      .dropless 0).mpr ⟨trivial, rfl⟩
  refine ⟨hinv, ?_, ?_, ?_⟩
  · rw [evalMoE_dropless_eq_map 2 1 .dropless trivial b0 expOut [tA_hot, tB]
      ⟨by decide, fun u => by
        unfold countTenant
        by_cases h0 : u = 0
        · subst h0; simp [tA_hot, tB]
        · by_cases h1 : u = 1
          · subst h1; simp [tA_hot, tB]
          · simp [tA_hot, tB, Ne.symm h0, Ne.symm h1]⟩]
    norm_num [soloMoE, routerPick2, b0, expOut, tA_hot, tB]
  · rw [evalMoE_dropless_eq_map 2 1 .dropless trivial b0 expOut [tA_cold, tB]
      ⟨by decide, fun u => by
        unfold countTenant
        by_cases h0 : u = 0
        · subst h0; simp [tA_cold, tB]
        · by_cases h1 : u = 1
          · subst h1; simp [tA_cold, tB]
          · simp [tA_cold, tB, Ne.symm h0, Ne.symm h1]⟩]
    norm_num [soloMoE, routerPick2, b0, expOut, tA_cold, tB]
  · rw [evalMoE_dropless_eq_map 2 1 .dropless trivial b0 expOut [tB]
      ⟨by decide, fun u => by
        unfold countTenant
        by_cases h1 : u = 1
        · subst h1; simp [tB]
        · simp [tB, Ne.symm h1]⟩]
    norm_num [soloMoE, routerPick2, b0, expOut, tB]

/-- **Witness W-2 (`isolation_fix_witness_2`):**
Strictly per-tenant capacity-partitioned dispatch (`CapPolicy.perTenant (fun _ => 2)`, `γ = 0`)
on a 3-token, 2-tenant batch (`B = 3, M = 2`) where all 3 tokens route to expert `0`:
all 3 outputs match solo `B = 1` (`[3, 5, 7]`) and satisfy `BatchSoloTenantInvariant 3 2`. -/
theorem isolation_fix_witness_2 :
    let b0 : Fin 2 → ℝ := ![0, 0]
    let expOut : Fin 2 → ℝ → ℝ := fun _ x => x + 1
    let tA1 : MoEToken := ⟨0, ![2, 0], 1⟩
    let tA2 : MoEToken := ⟨0, ![3, 0], 2⟩
    let tB : MoEToken := ⟨1, ![4, 0], 3⟩
    BatchSoloTenantInvariant 3 2 (.perTenant (fun _ => 2)) 0 ∧
    evalMoE (.perTenant (fun _ => 2)) 0 b0 expOut [tA1, tA2, tB] = [3, 5, 7] ∧
    evalMoE (.perTenant (fun _ => 2)) 0 b0 expOut [tB, tA2, tA1] = [7, 5, 3] := by
  intro b0 expOut tA1 tA2 tB
  have hpol : IsDroplessOrPartitioned 3 2 (.perTenant (fun _ => 2)) := fun _ => le_refl 2
  have hinv : BatchSoloTenantInvariant 3 2 (.perTenant (fun _ => 2)) 0 :=
    (dropless_token_choice_iff_batch_tenant_invariant 3 2 (by decide) (by decide) (by decide)
      (.perTenant (fun _ => 2)) 0).mpr ⟨hpol, rfl⟩
  have hadm1 : AdmissibleBatch 3 2 [tA1, tA2, tB] := by
    refine ⟨by decide, fun u => ?_⟩
    unfold countTenant
    by_cases h0 : u = 0
    · subst h0; simp [tA1, tA2, tB]
    · by_cases h1 : u = 1
      · subst h1; simp [tA1, tA2, tB]
      · simp [tA1, tA2, tB, Ne.symm h0, Ne.symm h1]
  have hadm2 : AdmissibleBatch 3 2 [tB, tA2, tA1] := by
    refine ⟨by decide, fun u => ?_⟩
    unfold countTenant
    by_cases h0 : u = 0
    · subst h0; simp [tA1, tA2, tB]
    · by_cases h1 : u = 1
      · subst h1; simp [tA1, tA2, tB]
      · simp [tA1, tA2, tB, Ne.symm h0, Ne.symm h1]
  refine ⟨hinv, ?_, ?_⟩
  · rw [evalMoE_dropless_eq_map 3 2 (.perTenant (fun _ => 2)) hpol b0 expOut _ hadm1]
    norm_num [soloMoE, routerPick2, b0, expOut, tA1, tA2, tB]
  · rw [evalMoE_dropless_eq_map 3 2 (.perTenant (fun _ => 2)) hpol b0 expOut _ hadm2]
    norm_num [soloMoE, routerPick2, b0, expOut, tA1, tA2, tB]

/-- **Witness W-3 (`isolation_fix_witness_3`):**
Peer isolation under tight per-tenant partitioning (`cap 0 = 1, cap 1 = 1`): Tenant 0's 2nd token
drops intra-tenant (`2` instead of `5`), yet Tenant 1's output slice equals Tenant 1's solo run
(`[7]`) identically. -/
theorem isolation_fix_witness_3 :
    let capFn : ℕ → ℕ := fun _ => 1
    let b0 : Fin 2 → ℝ := ![0, 0]
    let expOut : Fin 2 → ℝ → ℝ := fun _ x => x + 1
    let batch : List MoEToken := [⟨0, ![1, 0], 1⟩, ⟨0, ![1, 0], 2⟩, ⟨1, ![1, 0], 3⟩]
    filterTenantOutputs 1 batch (evalMoE (.perTenant capFn) 0 b0 expOut batch) =
      evalMoE (.perTenant capFn) 0 b0 expOut [⟨1, ![1, 0], 3⟩] ∧
    evalMoE (.perTenant capFn) 0 b0 expOut [⟨1, ![1, 0], 3⟩] = [7] := by
  intro capFn b0 expOut batch
  have hiso := per_tenant_partition_isolates_peers capFn b0 expOut 1 batch
  have hfilt : (batch.filter fun tok => tok.tenant == 1) = [⟨1, ![1, 0], 3⟩] := by
    simp [batch]
  rw [hfilt] at hiso
  refine ⟨hiso, ?_⟩
  have hp : routerPick2 b0 ![1, 0] = 0 := by unfold routerPick2; norm_num [b0]
  have hb : updateLoadBias 0 b0 0 = b0 := by funext e; simp [updateLoadBias]
  norm_num [evalMoE, evalMoEAux, capFn, hp, hb, expOut]

/-- **Witness W-4 (`expert_choice_fix_witness_1`):**
Expert-Choice at dropless capacity `C = 2` on a 2-tenant batch with large score gap `![100, -5]`
keeps both Tenant A and Tenant B identically. -/
theorem expert_choice_fix_witness_1 :
    ecSelected 2 (![100, -5] : Fin 2 → ℝ) 0 = true ∧
    ecSelected 2 (![100, -5] : Fin 2 → ℝ) 1 = true :=
  ⟨(expert_choice_dropless_iff 2 2 (by decide)).mpr (le_refl 2) ![100, -5] 0,
   (expert_choice_dropless_iff 2 2 (by decide)).mpr (le_refl 2) ![100, -5] 1⟩

/-- **Witness W-5 (`expert_choice_fix_witness_2`):**
Expert-Choice at dropless capacity `C = 3` on a 3-tenant tied batch `![0, 0, 0]` keeps every slot. -/
theorem expert_choice_fix_witness_2 :
    ∀ i : Fin 3, ecSelected 3 (![0, 0, 0] : Fin 3 → ℝ) i = true :=
  (expert_choice_dropless_iff 3 3 (by decide)).mpr (le_refl 3) ![0, 0, 0]

/-- Concrete 2-expert base MoE helper for Witnesses W-6 and W-7. -/
noncomputable def concreteBaseMoE (b logits : Fin 2 → ℝ) (x : ℝ) : ℝ :=
  if routerPick2 b logits = 0 then 2 * x + 1 else 3 * x + 2

/-- Concrete cyclic row permutation on `Fin 3` (`0 ↦ 1, 1 ↦ 2, 2 ↦ 0`). -/
def cycle3 : Fin 3 ≃ Fin 3 where
  toFun := ![1, 2, 0]
  invFun := ![2, 0, 1]
  left_inv := by intro i; fin_cases i <;> decide
  right_inv := by intro i; fin_cases i <;> decide

/-- **Witness W-6 (`perm_jubilee_witness_1`):**
3-row multi-tenant batch with nontrivial exact-Z skill deltas (`bank = 0 ↦ 3, 1 ↦ -5, 2 ↦ 10`,
`scale = 1/4`) under cyclic row permutation `cycle3`:
proves exact row-permutation commutation, concrete output values `[13/2, 21/2, 11]`, and
`k!` skill-order invariance (`[0, 1]` vs `[1, 0]` both yield `13/2`). -/
theorem perm_jubilee_witness_1 :
    let bBase : Fin 2 → ℝ := ![1 / 2, 0]
    let bank : ℕ → ℤ := fun k => if k = 0 then 3 else if k = 1 then -5 else 10
    let cStar : ℕ → Bool := fun _ => false
    let r0 : JubileeMoERow 2 := ⟨0, 3, ![1, 0], [0, 1], false⟩
    let r1 : JubileeMoERow 2 := ⟨1, 2, ![0, 2], [2], false⟩
    let r2 : JubileeMoERow 2 := ⟨2, 5, ![1, 0], [], false⟩
    let batch : Fin 3 → JubileeMoERow 2 := ![r0, r1, r2]
    droplessMoEJubileeBatch concreteBaseMoE bBase bank (1 / 4) cStar 0 (batch ∘ cycle3) =
      (droplessMoEJubileeBatch concreteBaseMoE bBase bank (1 / 4) cStar 0 batch) ∘ cycle3 ∧
    droplessMoEJubileeBatch concreteBaseMoE bBase bank (1 / 4) cStar 0 batch 0 = 13 / 2 ∧
    droplessMoEJubileeBatch concreteBaseMoE bBase bank (1 / 4) cStar 0 batch 1 = 21 / 2 ∧
    droplessMoEJubileeBatch concreteBaseMoE bBase bank (1 / 4) cStar 0 batch 2 = 11 ∧
    droplessMoEJubileeRow concreteBaseMoE bBase bank (1 / 4) cStar 0 ⟨0, 3, ![1, 0], [1, 0], false⟩ =
      13 / 2 := by
  intro bBase bank cStar r0 r1 r2 batch
  have hperm := dropless_batch_perm_invariant concreteBaseMoE bBase bank (1 / 4) cStar 0 batch cycle3
  have hr0 : droplessMoEJubileeBatch concreteBaseMoE bBase bank (1 / 4) cStar 0 batch 0 = 13 / 2 := by
    norm_num [droplessMoEJubileeBatch, droplessMoEJubileeRow, concreteBaseMoE, routerPick2,
      liveSegment, sgmvAcc, isum, bBase, bank, cStar, batch, r0]
  have hr1 : droplessMoEJubileeBatch concreteBaseMoE bBase bank (1 / 4) cStar 0 batch 1 = 21 / 2 := by
    norm_num [droplessMoEJubileeBatch, droplessMoEJubileeRow, concreteBaseMoE, routerPick2,
      liveSegment, sgmvAcc, isum, bBase, bank, cStar, batch, r1]
  have hr2 : droplessMoEJubileeBatch concreteBaseMoE bBase bank (1 / 4) cStar 0 batch 2 = 11 := by
    norm_num [droplessMoEJubileeBatch, droplessMoEJubileeRow, concreteBaseMoE, routerPick2,
      liveSegment, sgmvAcc, isum, bBase, bank, cStar, batch, r2]
  have hswap : droplessMoEJubileeRow concreteBaseMoE bBase bank (1 / 4) cStar 0
      ⟨0, 3, ![1, 0], [1, 0], false⟩ = 13 / 2 := by
    have hk := dropless_jubilee_skill_order_invariant concreteBaseMoE bBase bank (1 / 4) cStar 0
      0 3 ![1, 0] false (List.Perm.swap 0 1 [])
    rw [hk]
    exact hr0
  exact ⟨hperm, hr0, hr1, hr2, hswap⟩

/-- **Witness W-7 (`perm_jubilee_witness_2`):**
Concrete 2-row verification of simultaneous (a) unconditional `SAFETY` dominance (`safeOut = 0`)
across BOTH expert routes `0` and `1`, (b) sticky `C*` anti-resurrection blocking retired skill `2`,
and (c) exact `Hot == Cold` excision (`[0, 1]` minus `1` equals cold `[0] = 31 / 4`). -/
theorem perm_jubilee_witness_2 :
    let bBase : Fin 2 → ℝ := ![0, 0]
    let bank : ℕ → ℤ := fun k => if k = 0 then 3 else if k = 1 then -5 else 10
    let cStar : ℕ → Bool := fun k => k == 2
    droplessMoEJubileeRow concreteBaseMoE bBase bank (1 / 4) cStar 0 ⟨0, 3, ![5, 0], [0, 1], true⟩ = 0 ∧
    droplessMoEJubileeRow concreteBaseMoE bBase bank (1 / 4) cStar 0 ⟨1, 3, ![0, 5], [0, 1], true⟩ = 0 ∧
    droplessMoEJubileeRow concreteBaseMoE bBase bank (1 / 4) cStar 0 ⟨0, 3, ![1, 0], [2, 0], false⟩ =
      droplessMoEJubileeRow concreteBaseMoE bBase bank (1 / 4) cStar 0 ⟨0, 3, ![1, 0], [0], false⟩ ∧
    droplessMoEJubileeRow concreteBaseMoE bBase bank (1 / 4) cStar 0 ⟨0, 3, ![1, 0], ([0, 1].erase 1), false⟩ =
      31 / 4 := by
  intro bBase bank cStar
  refine ⟨
    dropless_jubilee_safety_dominance concreteBaseMoE bBase bank (1 / 4) cStar 0 _ rfl,
    dropless_jubilee_safety_dominance concreteBaseMoE bBase bank (1 / 4) cStar 0 _ rfl,
    dropless_jubilee_sticky_cstar_anti_resurrection concreteBaseMoE bBase bank (1 / 4) cStar 0
      0 3 ![1, 0] false 2 rfl [0],
    ?_⟩
  norm_num [droplessMoEJubileeRow, concreteBaseMoE, routerPick2, liveSegment, sgmvAcc, isum,
    bBase, bank, cStar]

end JubileeV9.M08

/-! ## Axiom Verification Audit (Standard Lean Axioms Only) -/

#print axioms JubileeV9.M08.capacity_batch_contamination
#print axioms JubileeV9.M08.capacity_order_dependence
#print axioms JubileeV9.M08.capacity_cross_tenant_excision_leak
#print axioms JubileeV9.M08.capacity_wall_arbitrary_cap
#print axioms JubileeV9.M08.expert_choice_breaks_batch_parity
#print axioms JubileeV9.M08.expert_choice_impossibility_wall
#print axioms JubileeV9.M08.expert_choice_dropless_iff
#print axioms JubileeV9.M08.live_load_bias_couples_tenants
#print axioms JubileeV9.M08.live_load_bias_order_dependence
#print axioms JubileeV9.M08.stateless_bias_iff_zero_step
#print axioms JubileeV9.M08.per_expert_safety_bypass_obstruction
#print axioms JubileeV9.M08.shared_safety_dominance_iff
#print axioms JubileeV9.M08.per_tenant_partition_isolates_peers
#print axioms JubileeV9.M08.dropless_token_choice_iff_batch_tenant_invariant
#print axioms JubileeV9.M08.dropless_policy_implies_perm_and_peer_isolation
#print axioms JubileeV9.M08.dropless_batch_perm_invariant
#print axioms JubileeV9.M08.dropless_batch_list_perm_invariant
#print axioms JubileeV9.M08.dropless_jubilee_solo_parity
#print axioms JubileeV9.M08.dropless_jubilee_skill_order_invariant
#print axioms JubileeV9.M08.dropless_jubilee_hot_eq_cold_excision
#print axioms JubileeV9.M08.dropless_jubilee_sticky_cstar_anti_resurrection
#print axioms JubileeV9.M08.dropless_jubilee_safety_dominance
#print axioms JubileeV9.M08.dropless_jubilee_cross_tenant_noninterference
#print axioms JubileeV9.M08.isolation_fix_witness_1
#print axioms JubileeV9.M08.isolation_fix_witness_2
#print axioms JubileeV9.M08.isolation_fix_witness_3
#print axioms JubileeV9.M08.expert_choice_fix_witness_1
#print axioms JubileeV9.M08.expert_choice_fix_witness_2
#print axioms JubileeV9.M08.perm_jubilee_witness_1
#print axioms JubileeV9.M08.perm_jubilee_witness_2
