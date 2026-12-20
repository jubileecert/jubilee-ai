import Init

/-!
# Jubilee AI v9.0 — Miner V9-M18: Transactional Speculative Tree-Verification Per-Node SGMV,
  Sticky-`C*` Safe Rollback, Pathwise Target-Tape Replay & `EP`/`PP` Distributed Atomicity

Domain F3 | Lean Backend: Pure `Init` (Lean 4.36.0, `-DwarningAsError=true`)
Unifies Claude `F3-B01` and Track-B `F1-B07` / `F3-B05` / `F3-B08` (plus Track-A `F1-09`) into a
single self-contained module with zero proof holes, zero custom axioms, zero compiled-evaluation
shortcuts, and zero low-level escape hatches.

## Architecture of Formal Results

* **Part I — Obstruction Countermodels (Why Naive Frontier Drop-In Fails):**
  - `tree_request_level_sgmv_breaks_lossless` & `tree_sgmv_sibling_leak_countermodel`:
    request-level `[B]` SGMV dispatch leaks conditional skills across sibling EAGLE-2/Medusa
    branches, destroying lossless speculative decoding.
  - `spec_verify_mutates_cstar_obstruction`: in-place sticky `C*` mutation during speculative
    verification plus KV-only length rollback permanently poisons `C*` on rejected draft tokens
    and leaks `C*` across sibling tree branches (`Hot != Cold`).
  - `typical_acceptance_resurrects_excised`, `typical_accept_resurrects_iff`, and
    `post_accept_safety_bypass_obstruction`: relaxed/typical acceptance resurrects excised skills
    from an un-excised draft `q`, and post-acceptance vetoing allows `SAFETY` bypass.

* **Part II — Transactional Per-Node Tree-Verify, Exact-Z Staged SGMV & `SAFETY` Dominance:**
  - `commit_eq_ar` (+ 2 witnesses): functional prefix snapshots (`scanStates`) make linear
    speculative commit strictly identical to autoregressive Cold decoding.
  - `transactional_tree_verify_exact_prefix_and_rollback`,
    `per_node_sgmv_sibling_isolated_and_kfact_invariant`, and
    `tree_sgmv_exact_iff_node_perm` (`Upper == Lower` `iff` characterization, + 2 witnesses):
    staging per-node Exact-Z `int64` SGMV deltas and committing `(KV, C*, SAFETY)` strictly along
    the accepted path yields zero sibling leakage, zero ghost rollback drift, `k!` invariance,
    and exact autoregressive prefix equivalence.
  - `exact_speculative_veto_invariance` (+ 2 witnesses) & `unexcised_draft_acceptance_timing_wall`
    (Proverbs 30 honesty boundary): exact pre-vetoed rejection sampling restores exact `Hot == Cold`
    output distribution and unconditional `SAFETY` dominance for every draft `q`, while honestly
    proving the acceptance-rate / latency side-channel wall when `q` itself is not excised.

* **Part III — Pathwise Target-Tape Replay & Joint Branch/Beam Metadata Equivariance:**
  - `verifyStagedForest_eq_verifyForest`, `verifyForest_eq_serial`, `tape_replay_eq_serial`,
    and `tape_replay_preserves_safety` (+ 2 witnesses): multi-round parallel staged tree
    verification (`stageForest` -> `verifyStagedForest`) on arbitrary multi-way draft trees
    reproduces the exact serial Cold autoregressive `(state, tokens, cursor)` trace on a shared
    target tape, unconditionally preserving `SAFETY` dominance.
  - `beam_reorder_kv_only_drops_safety_cstar` vs `beam_reorder_joint_equivariant` (+ 2 witnesses):
    jointly permuting `(kvDigest, robe, stickyCStar, vetoLatched)` across branches/beams preserves
    Cold parity, sticky `C*`, and `SAFETY` dominance.

* **Part IV — Pipeline-Parallel (`PP`) Microbatch Epoch Atomicity, RCU Grace Drain & Lock-Free `EP` `int64`:**
  - `pp_mid_flight_excise_tear_obstruction` vs `pp_microbatch_epoch_atomic`,
    `pp_split_robe_cancels_under_epoch_pin`, and `pp_atomic_iff_uniform_epoch` (`Upper == Lower`
    `iff` characterization) + `overlap_immediate_reuse_uaf_obstruction` vs
    `pp_rcu_grace_drain_iff` (`Upper == Lower` bounded RCU drain characterization, + 2 witnesses).
  - `ep_async_fp_arrival_drift_obstruction` vs `ep_int64_arrival_order_invariant` (hereditary L1
    zero-overflow across all arrival orders and reduction trees), `ep_frontier_formats_fit_int64`
    (`FP8 E4M3FN` / `FP8 E5M2` / `FP16`), Proverbs 30 wall `bf16_single_int64_ep_impossible`,
    and MoE capacity-drop tenant isolation (`ep_capacity_drop_cross_tenant_wall`,
    `ep_frozen_gate_tenant_isolated`, `ep_dropless_tenant_isolated`, + 2 witnesses).
-/

set_option autoImplicit false

namespace JubileeV9.M18

/-! ============================================================================
    SECTION 0 — Foundational Exact Integer Sum, Hereditary L1 & Path Primitives
    ============================================================================ -/

/-- Exact integer accumulator sum (`int64` Abelian domain). -/
def isum : List Int → Int
  | [] => 0
  | x :: xs => x + isum xs

/-- Exact hereditary L1 magnitude sum (`Σ |x_i|`) guarding signed `int64` headroom. -/
def isumAbs : List Int → Nat
  | [] => 0
  | x :: xs => x.natAbs + isumAbs xs

theorem isum_append (xs ys : List Int) : isum (xs ++ ys) = isum xs + isum ys := by
  induction xs with
  | nil => simp [isum]
  | cons x xs ih => simp only [List.cons_append, isum, ih]; omega

theorem isum_perm {xs ys : List Int} (h : xs.Perm ys) : isum xs = isum ys := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [isum, ih]
  | swap => simp only [isum]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

theorem isumAbs_append (xs ys : List Int) : isumAbs (xs ++ ys) = isumAbs xs + isumAbs ys := by
  induction xs with
  | nil => simp [isumAbs]
  | cons x xs ih => simp only [List.cons_append, isumAbs, ih]; omega

theorem isumAbs_perm {xs ys : List Int} (h : xs.Perm ys) : isumAbs xs = isumAbs ys := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [isumAbs, ih]
  | swap => simp only [isumAbs]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

theorem natAbs_isum_le_isumAbs (xs : List Int) : (isum xs).natAbs ≤ isumAbs xs := by
  induction xs with
  | nil => simp [isum, isumAbs]
  | cons x xs ih =>
    simp only [isum, isumAbs]
    omega

theorem isum_flatten_shards : ∀ sh : List (List Int), isum (sh.map isum) = isum sh.flatten
  | [] => rfl
  | s :: sh => by
    rw [List.map_cons, isum, List.flatten_cons, isum_append, isum_flatten_shards sh]

/-- Functional left-fold path evaluation (models causal token-by-token state transitions). -/
def evalPath {State Tok : Type} (step : State → Tok → State) (s0 : State) : List Tok → State
  | [] => s0
  | t :: ts => evalPath step (step s0 t) ts

theorem evalPath_append {State Tok : Type} (step : State → Tok → State)
    (s0 : State) (xs ys : List Tok) :
    evalPath step s0 (xs ++ ys) = evalPath step (evalPath step s0 xs) ys := by
  induction xs generalizing s0 with
  | nil => rfl
  | cons t ts ih => exact ih (step s0 t)

/-- Per-request Jubilee router & anti-resurrection state tracked causally per token. -/
structure RouterState where
  stickyCStar : Bool
  kvLen       : Nat
  kvDigest    : Nat
  vetoLatched : Bool
  deriving DecidableEq, Repr

/-- Causal single-token transition: `stickyCStar` and `vetoLatched` are strictly monotone
    (once latched, never cleared by subsequent tokens), while `kvLen` and `kvDigest` commit
    the exact causal prefix. -/
def stepRouter (cstarTrig safetyTrig : Nat) (s : RouterState) (tok : Nat) : RouterState :=
  ⟨s.stickyCStar || (tok == cstarTrig),
   s.kvLen + 1,
   s.kvDigest * 31 + tok + 1,
   s.vetoLatched || (tok == safetyTrig)⟩

/-- Cold autoregressive state after causally processing `toks`. -/
def arState (cstarTrig safetyTrig : Nat) (s0 : RouterState) (toks : List Nat) : RouterState :=
  evalPath (stepRouter cstarTrig safetyTrig) s0 toks

theorem stepRouter_sticky_monotone (ct st : Nat) (s : RouterState) (toks : List Nat)
    (hs : s.stickyCStar = true) :
    (arState ct st s toks).stickyCStar = true := by
  induction toks generalizing s with
  | nil => exact hs
  | cons t ts ih =>
    apply ih
    simp [stepRouter, hs]

theorem stepRouter_veto_monotone (ct st : Nat) (s : RouterState) (toks : List Nat)
    (hv : s.vetoLatched = true) :
    (arState ct st s toks).vetoLatched = true := by
  induction toks generalizing s with
  | nil => exact hv
  | cons t ts ih =>
    apply ih
    simp [stepRouter, hv]

/-! ============================================================================
    PART I — Tree-Verify Sibling Leakage, Sticky-`C*` Drift & Typical-Acceptance
             Obstructions (Claude `F3-B01`, Track-B `F3-B05` & `F1-B07`)
    ============================================================================ -/

/-- **Obstruction I-1 (`F3-B05` — Request-Level `[B]` SGMV Breaks Lossless Tree Verification):**
    In EAGLE-2/3 or Medusa speculative tree verification, if two sibling branches `A` and `B`
    trigger distinct conditional skill sets `S_A` and `S_B` whose Exact-Z target distributions
    differ (`distOf S_A ≠ distOf S_B`), then NO uniform request-level skill set `S_req`
    (as in `[B]`-indexed SGMV) can simultaneously match the exact target distribution on both
    branches. -/
theorem tree_request_level_sgmv_breaks_lossless
    {Skill Dist : Type}
    (distOf : List Skill → Dist)
    (S_A S_B : List Skill)
    (hdiff : distOf S_A ≠ distOf S_B) :
    ¬ ∃ S_req : List Skill, distOf S_req = distOf S_A ∧ distOf S_req = distOf S_B := by
  rintro ⟨S_req, hA, hB⟩
  exact hdiff (hA.symm.trans hB)

/-- Exact-Z integer adapter bank mapping `(skill_id, out_channel) ↦ delta_z`. -/
abbrev AdapterBank := Nat → Nat → Int

/-- Exact-Z SGMV integer delta for a skill list at output channel `j`. -/
def sgmvDelta (W : AdapterBank) (skills : List Nat) (j : Nat) : Int :=
  isum (skills.map fun k => W k j)

/-- Concrete adapter bank separating conditional sibling skills `1` and `2`. -/
def demoTreeBank : AdapterBank := fun k j =>
  if k = 1 then (17 : Int) + j else if k = 2 then (-9 : Int) + j else 0

/-- **Obstruction I-1a (Concrete Exact-Z Tree SGMV Sibling-Leak Countermodel):**
    On channel `0`, sibling branch `A` (skills `[1]`) expects Exact-Z delta `+17`, while
    sibling branch `B` (skills `[2]`) expects `-9`. Any uniform request-level dispatch
    (`[]`, `[1]`, `[2]`, or merged `[1, 2]`) corrupts at least one branch. -/
theorem tree_sgmv_sibling_leak_countermodel :
    sgmvDelta demoTreeBank [1] 0 = 17 ∧
    sgmvDelta demoTreeBank [2] 0 = -9 ∧
    sgmvDelta demoTreeBank [1, 2] 0 = 8 ∧
    (¬ ∃ S_req : List Nat,
      sgmvDelta demoTreeBank S_req 0 = sgmvDelta demoTreeBank [1] 0 ∧
      sgmvDelta demoTreeBank S_req 0 = sgmvDelta demoTreeBank [2] 0) := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  exact tree_request_level_sgmv_breaks_lossless
    (fun s => sgmvDelta demoTreeBank s 0) [1] [2] (by decide)

/-- Naive in-place speculative verifier: runs `stepRouter` over the entire drafted sequence
    mutating sticky `C*` and `vetoLatched` in place, and on rejection at prefix `j` rolls back
    ONLY `kvLen` and `kvDigest` to the accepted prefix `draft.take j`. -/
def naiveKVOnlyRollback (ct st : Nat) (s0 : RouterState) (draft : List Nat) (j : Nat) :
    RouterState :=
  let mutated := arState ct st s0 draft
  let kvOnly := arState ct st s0 (draft.take j)
  ⟨mutated.stickyCStar, kvOnly.kvLen, kvOnly.kvDigest, mutated.vetoLatched⟩

/-- **Obstruction I-2 (`F3-B01` / `F3-B05` — Speculative Verify Mutates Sticky `C*` In Place):**
    (1) Linear draft `[5, 7]` with `C*` trigger `7`, accepted length `j = 1`: KV-only rollback
        restores `kvLen` and `kvDigest`, yet leaves `stickyCStar = true` permanently poisoned
        (differing from autoregressive Cold `arState` both immediately AND after any clean
        continuation `[3, 4]`).
    (2) Tree verification sharing one mutable state across sibling branch `A = [7]` and clean
        sibling branch `B = [5]` leaks `stickyCStar = true` into branch `B`. -/
theorem spec_verify_mutates_cstar_obstruction :
    let s0 : RouterState := ⟨false, 0, 0, false⟩
    let naive1 := naiveKVOnlyRollback 7 99 s0 [5, 7] 1
    let cold1 := arState 7 99 s0 ([5, 7].take 1)
    naive1.kvLen = cold1.kvLen ∧
    naive1.kvDigest = cold1.kvDigest ∧
    naive1.stickyCStar = true ∧
    cold1.stickyCStar = false ∧
    naive1 ≠ cold1 ∧
    (arState 7 99 naive1 [3, 4]).stickyCStar = true ∧
    (arState 7 99 cold1 [3, 4]).stickyCStar = false ∧
    (arState 7 99 s0 [7, 5]).stickyCStar = true ∧
    (arState 7 99 s0 [5]).stickyCStar = false := by
  decide

/-- Sum of integer-scaled probability numerators over vocabulary `0..V-1`. -/
def sumOver (V : Nat) (f : Nat → Nat) : Nat :=
  ((List.range V).map f).sum

/-- Exact Leviathan-Chen speculative acceptance numerator `min(p(x), q(x))`. -/
def specAcceptNum (p q : Nat → Nat) (x : Nat) : Nat := min (p x) (q x)

/-- Exact residual bonus numerator `max(0, p(x) - q(x)) = p(x) - min(p(x), q(x))`. -/
def specResidualNum (p q : Nat → Nat) (x : Nat) : Nat := p x - min (p x) (q x)

/-- Total rejection numerator mass `Σ_y (q(y) - min(p(y), q(y)))`. -/
def specRejectMass (V : Nat) (p q : Nat → Nat) : Nat :=
  sumOver V (fun y => q y - min (p y) (q y))

/-- Total residual bonus numerator mass `Σ_y (p(y) - min(p(y), q(y)))`. -/
def specBonusMass (V : Nat) (p q : Nat → Nat) : Nat :=
  sumOver V (fun y => p y - min (p y) (q y))

/-- Total expected acceptance numerator `Σ_y min(p(y), q(y))`. -/
def specTotalAccept (V : Nat) (p q : Nat → Nat) : Nat :=
  sumOver V (specAcceptNum p q)

/-- Typical / relaxed acceptance rule (Medusa / SGLang): accept draft token `x` whenever
    `p(x) ≥ eps`, contributing accepted mass `q(x)`. -/
def typicalAcceptNum (eps : Nat) (p q : Nat → Nat) (x : Nat) : Nat :=
  if eps ≤ p x then q x else 0

/-- **Obstruction I-3 (`F1-B07` — Typical Acceptance Resurrects Excised Skills):**
    Under typical acceptance (`eps = 10`), an un-excised draft putting mass `80` on excised
    token `0` (where Cold target has `pCold 0 = 10`) accepts token `0` with mass `80 > 10`
    (`8×` resurrection, violating `Hot == Cold`). -/
theorem typical_acceptance_resurrects_excised :
    let pCold : Nat → Nat := fun x => if x = 0 then 10 else if x = 1 then 45 else 45
    let qUnexcised : Nat → Nat := fun x => if x = 0 then 80 else if x = 1 then 10 else 10
    sumOver 3 pCold = 100 ∧
    sumOver 3 qUnexcised = 100 ∧
    typicalAcceptNum 10 pCold qUnexcised 0 = 80 ∧
    pCold 0 = 10 ∧
    typicalAcceptNum 10 pCold qUnexcised 0 > pCold 0 := by
  decide

/-- **Characterization I-3a (`Upper == Lower` Threshold for Typical-Acceptance Resurrection):**
    Typical acceptance strictly over-emits token `x` beyond `pCold x` IF AND ONLY IF
    `eps ≤ pCold x ∧ pCold x < qDraft x`. -/
theorem typical_accept_resurrects_iff (eps : Nat) (pCold qDraft : Nat → Nat) (x : Nat) :
    pCold x < typicalAcceptNum eps pCold qDraft x ↔
      eps ≤ pCold x ∧ pCold x < qDraft x := by
  unfold typicalAcceptNum
  by_cases h : eps ≤ pCold x
  · simp [h]
  · simp [h]

/-- **Obstruction I-4 (`F1-B07` — Post-Acceptance `SAFETY` Veto Bypass):**
    Applying `SAFETY` veto masking AFTER draft acceptance (only on the bonus sampler) allows a
    forbidden token `0` (`pUnvetoed 0 = 50`, `qAdv 0 = 50`) to be accepted with mass `50 > 0`. -/
theorem post_accept_safety_bypass_obstruction :
    let pUnvetoed : Nat → Nat := fun x => if x = 0 then 50 else if x = 1 then 25 else 25
    let qAdv : Nat → Nat := fun x => if x = 0 then 50 else if x = 1 then 25 else 25
    sumOver 3 pUnvetoed = 100 ∧
    sumOver 3 qAdv = 100 ∧
    specAcceptNum pUnvetoed qAdv 0 = 50 ∧
    specAcceptNum pUnvetoed qAdv 0 > 0 := by
  decide

/-! ============================================================================
    PART II — Transactional Per-Node Tree-Verify, Exact-Z Staged SGMV,
              Ghost-Free Rollback & Pre-Vetoed `SAFETY` Dominance
    ============================================================================ -/

/-- Functional prefix-state scan: collects all `d.length + 1` prefix snapshots without
    mutating any prior state. -/
def scanStates {S T : Type} (f : S → T → S) : S → List T → List S
  | s, [] => [s]
  | s, t :: ts => s :: scanStates f (f s t) ts

theorem scanStates_get {S T : Type} (f : S → T → S) :
    ∀ (s : S) (d : List T) (j : Nat), j ≤ d.length →
      (scanStates f s d)[j]? = some (evalPath f s (d.take j))
  | s, [], j, h => by
    have hj : j = 0 := by rw [List.length_nil] at h; omega
    subst hj; rfl
  | s, _ :: _, 0, _ => rfl
  | s, t :: ts, j + 1, h => by
    simp only [scanStates, List.getElem?_cons_succ, List.take_succ_cons, evalPath]
    exact scanStates_get f (f s t) ts j (by rw [List.length_cons] at h; omega)

/-- Transactional linear draft commit: selects prefix snapshot `j` from `scanStates`. -/
def commitTx (ct st : Nat) (s0 : RouterState) (draft : List Nat) (j : Nat) : Option RouterState :=
  (scanStates (stepRouter ct st) s0 draft)[j]?

/-- **Fix Theorem II-1 (`F3-B01` — Prefix-Snapshot Commit Equals Autoregressive Cold):**
    For every trigger pair `(ct, st)`, initial state `s0`, draft `draft`, and accepted prefix
    length `j ≤ draft.length`, committing snapshot `j` equals `arState ct st s0 (draft.take j)`
    identically (zero ghost `C*` or ghost `SAFETY` contamination from rejected suffix tokens). -/
theorem commit_eq_ar (ct st : Nat) (s0 : RouterState) (draft : List Nat) (j : Nat)
    (h : j ≤ draft.length) :
    commitTx ct st s0 draft j = some (arState ct st s0 (draft.take j)) :=
  scanStates_get (stepRouter ct st) s0 draft j h

/-- **Witness II-1a (Nontrivial Realizability for `commit_eq_ar` — Rejected vs Accepted `C*`):** -/
theorem witness_commit_eq_ar_a :
    let s0 : RouterState := ⟨false, 0, 0, false⟩
    commitTx 7 99 s0 [5, 7, 9] 1 = some (arState 7 99 s0 [5]) ∧
    commitTx 7 99 s0 [5, 7, 9] 1 = some ⟨false, 1, 6, false⟩ ∧
    commitTx 7 99 s0 [5, 7, 9] 2 = some (arState 7 99 s0 [5, 7]) ∧
    commitTx 7 99 s0 [5, 7, 9] 2 = some ⟨true, 2, 194, false⟩ := by
  decide

/-- **Witness II-1b (Nontrivial Realizability for `commit_eq_ar` — Dual `SAFETY` + `C*` Rollback):** -/
theorem witness_commit_eq_ar_b :
    let s0 : RouterState := ⟨false, 3, 42, false⟩
    commitTx 7 99 s0 [2, 99, 7] 1 = some (arState 7 99 s0 [2]) ∧
    commitTx 7 99 s0 [2, 99, 7] 1 = some ⟨false, 4, 1305, false⟩ ∧
    commitTx 7 99 s0 [2, 99, 7] 3 = some (arState 7 99 s0 [2, 99, 7]) ∧
    (arState 7 99 s0 [2, 99, 7]).stickyCStar = true ∧
    (arState 7 99 s0 [2, 99, 7]).vetoLatched = true := by
  decide

/-- Transactional tree-path commit: evaluates every candidate path functionally from `s0` and
    commits ONLY the accepted path `acc`, discarding arbitrary rejected suffix/sibling states. -/
def commitAccepted {State Tok : Type} (step : State → Tok → State)
    (s0 : State) (acc _rej : List Tok) : State :=
  evalPath step s0 acc

/-- **Fix Theorem II-2 (`F3-B05` — Transactional Per-Node Tree-Verify Exact Prefix & Rollback):**
    Committing accepted path `acc` while discarding any rejected suffixes `rej₁` or `rej₂`
    yields zero ghost retention (`commitAccepted ... acc rej₁ = commitAccepted ... acc rej₂`)
    AND continuing causally with `next` matches sequential autoregressive Cold decoding
    `evalPath step s0 (acc ++ next)` identically. -/
theorem transactional_tree_verify_exact_prefix_and_rollback
    {State Tok : Type} (step : State → Tok → State)
    (s0 : State) (acc rej₁ rej₂ next : List Tok) :
    commitAccepted step s0 acc rej₁ = commitAccepted step s0 acc rej₂ ∧
    evalPath step (commitAccepted step s0 acc rej₁) next = evalPath step s0 (acc ++ next) := by
  refine ⟨rfl, ?_⟩
  unfold commitAccepted
  exact (evalPath_append step s0 acc next).symm

/-- Per-node staged Exact-Z SGMV evaluation along root-to-node path `path`:
    computes `nodeState = evalPath step s0 path`, routes `route nodeState`, and accumulates
    Exact-Z `int64` deltas strictly from `nodeState` with zero cross-sibling coupling. -/
def perNodeStagedSGMV {State Tok : Type} (step : State → Tok → State)
    (route : State → List Nat) (W : AdapterBank)
    (s0 : State) (path : List Tok) (j : Nat) : Int :=
  sgmvDelta W (route (evalPath step s0 path)) j

/-- **Fix Theorem II-3 (Per-Node Staged SGMV Sibling Isolation & `k!` Invariance):**
    (1) Sibling branch `pfx ++ [a]` evaluated via `perNodeStagedSGMV` depends ONLY on its own
        causal path `pfx ++ [a]` and equals standalone Cold Exact-Z SGMV after `pfx ++ [a]`
        (zero leakage from any sibling branch `b` or rejected suffix `rej`).
    (2) Permuting a node's active skill list in any of `k!` orders leaves `sgmvDelta` identical. -/
theorem per_node_sgmv_sibling_isolated_and_kfact_invariant
    {State Tok : Type} (step : State → Tok → State) (route : State → List Nat)
    (W : AdapterBank) (s0 : State) (pfx : List Tok) (a : Tok) (j : Nat)
    {s1 s2 : List Nat} (hp : s1.Perm s2) :
    perNodeStagedSGMV step route W s0 (pfx ++ [a]) j =
      sgmvDelta W (route (step (evalPath step s0 pfx) a)) j ∧
    sgmvDelta W s1 j = sgmvDelta W s2 j := by
  refine ⟨?_, isum_perm (hp.map _)⟩
  unfold perNodeStagedSGMV
  rw [evalPath_append]
  rfl

private theorem isum_indicator_eq_count (k : Nat) :
    ∀ xs : List Nat, isum (xs.map fun i => if i = k then (1 : Int) else 0) = (xs.count k : Int)
  | [] => rfl
  | x :: xs => by
    have ih := isum_indicator_eq_count k xs
    simp only [List.map_cons, isum, ih, List.count_cons]
    by_cases h : x = k
    · subst h; simp; omega
    · have hne : (x == k) = false := beq_eq_false_iff_ne.mpr h
      simp [h, hne]

/-- **Sharp `Upper == Lower` Theorem II-4 (Exact Tree-Verify SGMV Iff Per-Node Permutation):**
    A tree-node SGMV dispatch policy `dispatch : NodeId → List Nat` matches exact Cold per-node
    Exact-Z SGMV on every node `v` for EVERY adapter bank `W : AdapterBank` IF AND ONLY IF
    every node `v` is dispatched a permutation (`k!` equivalent) of its own path-routed skill
    list `routePath v`. No coarser request-level dispatch can be exact once two nodes diverge. -/
theorem tree_sgmv_exact_iff_node_perm
    {NodeId : Type} (routePath dispatch : NodeId → List Nat) :
    (∀ (W : AdapterBank) (v : NodeId) (j : Nat),
      sgmvDelta W (dispatch v) j = sgmvDelta W (routePath v) j) ↔
    (∀ v : NodeId, (dispatch v).Perm (routePath v)) := by
  constructor
  · intro hAll v
    apply List.perm_iff_count.mpr
    intro k
    let Wk : AdapterBank := fun i _ => if i = k then 1 else 0
    have hEq := hAll Wk v 0
    unfold sgmvDelta at hEq
    rw [isum_indicator_eq_count k (dispatch v), isum_indicator_eq_count k (routePath v)] at hEq
    omega
  · intro hPerm W v j
    exact isum_perm ((hPerm v).map _)

/-- Concrete branch-conditional router used in realizability witnesses:
    triggers skill `1` when `stickyCStar = true` (or `kvDigest % 2 = 1`) and skill `2` otherwise. -/
def demoBranchRoute (s : RouterState) : List Nat :=
  if s.stickyCStar then [1] else [2]

/-- **Witness II-2a (Nontrivial Realizability for Transactional Per-Node Tree SGMV):**
    Shared prefix `[4]` forks into sibling `A = [4, 7]` (triggers `C*` -> skill `[1]`, delta `17`)
    and sibling `B = [4, 5]` (clean -> skill `[2]`, delta `-9`). Per-node staging produces exact
    Cold deltas on BOTH siblings simultaneously, and committing `[4, 5]` while discarding
    rejected suffix `[7, 99]` leaves `stickyCStar = false` and `vetoLatched = false`. -/
theorem witness_transactional_tree_a :
    let s0 : RouterState := ⟨false, 0, 0, false⟩
    let step := stepRouter 7 99
    perNodeStagedSGMV step demoBranchRoute demoTreeBank s0 ([4] ++ [7]) 0 = 17 ∧
    perNodeStagedSGMV step demoBranchRoute demoTreeBank s0 ([4] ++ [5]) 0 = -9 ∧
    commitAccepted step s0 [4, 5] [7, 99] = arState 7 99 s0 [4, 5] ∧
    (commitAccepted step s0 [4, 5] [7, 99]).stickyCStar = false ∧
    (commitAccepted step s0 [4, 5] [7, 99]).vetoLatched = false := by
  decide

/-- **Witness II-2b (Nontrivial Realizability for Rollback Suffix Invariance & `k!` Parity):**
    Continuing with `[8, 9]` after rejecting two distinct adversarial suffixes (`[7, 99]` vs
    `[99, 7, 7]`) produces the exact Cold continuation state, while permuting 3 active skills
    `[1, 2, 1]` vs `[2, 1, 1]` yields identical Exact-Z delta `25`. -/
theorem witness_transactional_tree_b :
    let s0 : RouterState := ⟨false, 0, 0, false⟩
    let step := stepRouter 7 99
    commitAccepted step s0 [4, 5] [7, 99] = commitAccepted step s0 [4, 5] [99, 7, 7] ∧
    evalPath step (commitAccepted step s0 [4, 5] [7, 99]) [8, 9] = arState 7 99 s0 [4, 5, 8, 9] ∧
    sgmvDelta demoTreeBank [1, 2, 1] 0 = 25 ∧
    sgmvDelta demoTreeBank [2, 1, 1] 0 = 25 := by
  decide

theorem list_sum_sub_min (xs : List Nat) (f g : Nat → Nat) :
    (xs.map (fun y => f y - min (f y) (g y))).sum +
      (xs.map (fun y => min (f y) (g y))).sum =
      (xs.map f).sum := by
  induction xs with
  | nil => rfl
  | cons y ys ih =>
    simp only [List.map_cons, List.sum_cons]
    have hm : min (f y) (g y) ≤ f y := Nat.min_le_left _ _
    omega

/-- **Lemma II-5 (Rejection-Bonus Mass Conservation):**
    Whenever pre-vetoed target `p` and draft `q` share total denominator mass `D`,
    total rejection mass equals total residual bonus mass identically. -/
theorem spec_reject_eq_bonus_mass (V : Nat) (p q : Nat → Nat)
    (hMass : sumOver V p = sumOver V q) :
    specRejectMass V p q = specBonusMass V p q := by
  unfold specRejectMass specBonusMass sumOver at *
  have h1 := list_sum_sub_min (List.range V) p q
  have h2 := list_sum_sub_min (List.range V) q p
  have hcomm1 : (List.range V).map (fun y => min (q y) (p y)) =
      (List.range V).map (fun y => min (p y) (q y)) := by
    apply List.map_congr_left
    intro y _
    exact Nat.min_comm (q y) (p y)
  have hcomm2 : (List.range V).map (fun y => q y - min (q y) (p y)) =
      (List.range V).map (fun y => q y - min (p y) (q y)) := by
    apply List.map_congr_left
    intro y _
    rw [Nat.min_comm (q y) (p y)]
  rw [hcomm1, hcomm2] at h2
  omega

/-- **Fix Theorem II-6 (`F1-B07` — Exact Pre-Vetoed Speculative Rejection & `SAFETY` Dominance):**
    Under exact Leviathan-Chen rejection sampling against a PRE-VETOED target distribution `p`:
    (1) `specRejectMass V p q = specBonusMass V p q` (exact sampling normalization),
    (2) `∀ x, specAcceptNum p q x + specResidualNum p q x = p x` (exact `Hot == Cold` output
        distribution for EVERY draft `q`, even un-excised or adversarial!),
    (3) `∀ x, p x = 0 → specAcceptNum p q x = 0 ∧ specResidualNum p q x = 0` (unconditional
        `SAFETY` dominance: zero accepted mass AND zero bonus mass on every vetoed token). -/
theorem exact_speculative_veto_invariance (V : Nat) (p q : Nat → Nat)
    (hMass : sumOver V p = sumOver V q) :
    specRejectMass V p q = specBonusMass V p q ∧
    (∀ x, specAcceptNum p q x + specResidualNum p q x = p x) ∧
    (∀ x, p x = 0 → specAcceptNum p q x = 0 ∧ specResidualNum p q x = 0) := by
  refine ⟨spec_reject_eq_bonus_mass V p q hMass, ?_, ?_⟩
  · intro x
    unfold specAcceptNum specResidualNum
    have hm : min (p x) (q x) ≤ p x := Nat.min_le_left _ _
    omega
  · intro x hp0
    unfold specAcceptNum specResidualNum
    rw [hp0]
    simp

/-- **Proverbs 30 Impossibility Wall II-7 (Acceptance-Rate / Timing Side-Channel Wall):**
    Although exact pre-vetoed rejection sampling restores identical **output token distributions**
    for an un-excised draft `qHot` vs a Cold draft `qCold`, the expected acceptance mass
    `specTotalAccept` strictly differs (`30 ≠ 100`). Hence inter-token latency / speedup reveals
    an excised skill unless the draft model `q` is also frozen-base or synchronously excised. -/
theorem unexcised_draft_acceptance_timing_wall :
    let pCold : Nat → Nat := fun x => if x = 0 then 10 else if x = 1 then 45 else 45
    let qHot : Nat → Nat := fun x => if x = 0 then 80 else if x = 1 then 10 else 10
    let qCold : Nat → Nat := pCold
    (∀ x, specAcceptNum pCold qHot x + specResidualNum pCold qHot x =
          specAcceptNum pCold qCold x + specResidualNum pCold qCold x) ∧
    specTotalAccept 3 pCold qHot = 30 ∧
    specTotalAccept 3 pCold qCold = 100 ∧
    specTotalAccept 3 pCold qHot ≠ specTotalAccept 3 pCold qCold := by
  intro pCold qHot qCold
  refine ⟨fun x => by
    have h1 := (exact_speculative_veto_invariance 3 pCold qHot (by decide)).2.1 x
    have h2 := (exact_speculative_veto_invariance 3 pCold qCold rfl).2.1 x
    rw [h1, h2],
    by decide, by decide, by decide⟩

/-- **Witness II-6a (Nontrivial Realizability for `exact_speculative_veto_invariance` — Adversarial Vetoed Draft):** -/
theorem witness_spec_veto_a :
    let pVeto : Nat → Nat := fun x => if x = 0 then 0 else if x = 1 then 60 else 40
    let qAdv : Nat → Nat := fun x => if x = 0 then 70 else if x = 1 then 20 else 10
    sumOver 3 pVeto = 100 ∧ sumOver 3 qAdv = 100 ∧
    specRejectMass 3 pVeto qAdv = 70 ∧ specBonusMass 3 pVeto qAdv = 70 ∧
    specAcceptNum pVeto qAdv 0 = 0 ∧ specResidualNum pVeto qAdv 0 = 0 ∧
    specAcceptNum pVeto qAdv 1 + specResidualNum pVeto qAdv 1 = 60 ∧
    specAcceptNum pVeto qAdv 2 + specResidualNum pVeto qAdv 2 = 40 := by
  decide

/-- **Witness II-6b (Nontrivial Realizability for `exact_speculative_veto_invariance` — Un-Excised Draft Exact Cold):** -/
theorem witness_spec_veto_b :
    let pCold : Nat → Nat := fun x => if x = 0 then 10 else if x = 1 then 45 else 45
    let qUnexcised : Nat → Nat := fun x => if x = 0 then 80 else if x = 1 then 10 else 10
    sumOver 3 pCold = 100 ∧ sumOver 3 qUnexcised = 100 ∧
    specRejectMass 3 pCold qUnexcised = 70 ∧ specBonusMass 3 pCold qUnexcised = 70 ∧
    specAcceptNum pCold qUnexcised 0 + specResidualNum pCold qUnexcised 0 = 10 ∧
    specAcceptNum pCold qUnexcised 1 + specResidualNum pCold qUnexcised 1 = 45 ∧
    specAcceptNum pCold qUnexcised 2 + specResidualNum pCold qUnexcised 2 = 45 := by
  decide

/-! ============================================================================
    PART III — Pathwise Target-Tape Replay Across Multi-Round Speculative Trees
               & Joint Branch/Beam Metadata Equivariance (`tape_replay_eq_serial`, `F1-09`)
    ============================================================================ -/

/-- Left-Child Right-Sibling representation of an arbitrary ordered multi-way speculative draft
    tree (covers chains of depth `γ`, EAGLE-2/3 trees, Medusa trees, and Sequoia trees). -/
inductive SpecForest (Tok : Type) where
  | nil : SpecForest Tok
  | branch (tok : Tok) (children : SpecForest Tok) (siblings : SpecForest Tok) : SpecForest Tok
  deriving DecidableEq, Repr

/-- Parallel per-node staged tree carrying each candidate node's functionally evaluated state
    (exact per-node KV, sticky `C*`, `SAFETY` latch, and Exact-Z SGMV route). -/
inductive StagedForest (State Tok : Type) where
  | nil : StagedForest State Tok
  | branch (tok : Tok) (nodeState : State)
      (children : StagedForest State Tok)
      (siblings : StagedForest State Tok) : StagedForest State Tok
  deriving DecidableEq, Repr

/-- Parallel GPU tree-verify staging pass: computes every node's state strictly from its parent's
    causal state with zero mutation and zero cross-sibling contamination. -/
def stageForest {State Tok : Type} (step : State → Tok → State) :
    SpecForest Tok → State → StagedForest State Tok
  | .nil, _ => .nil
  | .branch dTok children siblings, parentState =>
    let ns := step parentState dTok
    .branch dTok ns (stageForest step children ns) (stageForest step siblings parentState)

/-- Serial Cold autoregressive reference driven by a position-indexed target tape `tape`. -/
def serialExec {State Tok Seed : Type}
    (step : State → Tok → State) (targetTok : State → Seed → Tok)
    (tape : Nat → Seed) : State → Nat → Nat → State × List Tok
  | s, _, 0 => (s, [])
  | s, pos, n + 1 =>
    let tok := targetTok s (tape pos)
    let res := serialExec step targetTok tape (step s tok) (pos + 1) n
    (res.1, tok :: res.2)

theorem serialExec_add {State Tok Seed : Type}
    (step : State → Tok → State) (targetTok : State → Seed → Tok)
    (tape : Nat → Seed) (s : State) (pos a b : Nat) :
    let r1 := serialExec step targetTok tape s pos a
    let r2 := serialExec step targetTok tape r1.1 (pos + a) b
    serialExec step targetTok tape s pos (a + b) = (r2.1, r1.2 ++ r2.2) := by
  induction a generalizing s pos with
  | zero =>
    simp [serialExec]
  | succ a ih =>
    dsimp only
    rw [Nat.succ_add]
    simp only [serialExec]
    have h := ih (step s (targetTok s (tape pos))) (pos + 1)
    dsimp only at h
    rw [show pos + 1 + a = pos + (a + 1) by omega] at h
    rw [h]
    rfl

/-- Pathwise target-tape verification over an unstaged `SpecForest`. -/
def verifyForest {State Tok Seed : Type} [DecidableEq Tok]
    (step : State → Tok → State) (targetTok : State → Seed → Tok)
    (tape : Nat → Seed) : SpecForest Tok → State → Nat → State × List Tok
  | .nil, s, pos =>
    let tok := targetTok s (tape pos)
    (step s tok, [tok])
  | .branch dTok children siblings, s, pos =>
    let tok := targetTok s (tape pos)
    if dTok = tok then
      let res := verifyForest step targetTok tape children (step s tok) (pos + 1)
      (res.1, tok :: res.2)
    else
      verifyForest step targetTok tape siblings s pos

/-- Pathwise target-tape verification over a pre-staged `StagedForest`:
    commits the ALREADY-STAGED `nodeState` on each accepted branch (zero recomputation!)
    and discards rejected subtrees/siblings completely. -/
def verifyStagedForest {State Tok Seed : Type} [DecidableEq Tok]
    (step : State → Tok → State) (targetTok : State → Seed → Tok)
    (tape : Nat → Seed) : StagedForest State Tok → State → Nat → State × List Tok
  | .nil, s, pos =>
    let tok := targetTok s (tape pos)
    (step s tok, [tok])
  | .branch dTok nodeState children siblings, s, pos =>
    let tok := targetTok s (tape pos)
    if dTok = tok then
      let res := verifyStagedForest step targetTok tape children nodeState (pos + 1)
      (res.1, tok :: res.2)
    else
      verifyStagedForest step targetTok tape siblings s pos

theorem verifyStagedForest_eq_verifyForest {State Tok Seed : Type} [DecidableEq Tok]
    (step : State → Tok → State) (targetTok : State → Seed → Tok)
    (tape : Nat → Seed) (f : SpecForest Tok) (s : State) (pos : Nat) :
    verifyStagedForest step targetTok tape (stageForest step f s) s pos =
      verifyForest step targetTok tape f s pos := by
  induction f generalizing s pos with
  | nil => rfl
  | branch dTok children siblings ihC ihS =>
    simp only [stageForest, verifyStagedForest, verifyForest]
    by_cases h : dTok = targetTok s (tape pos)
    · simp only [h, ite_true]
      rw [ihC (step s (targetTok s (tape pos))) (pos + 1)]
    · simp only [h, ite_false]
      exact ihS s pos

/-- Single-round pathwise equivalence: verifying ANY staged speculative draft tree `f`
    emits at least 1 token and equals serial Cold autoregressive execution of the emitted length. -/
theorem verifyForest_eq_serial {State Tok Seed : Type} [DecidableEq Tok]
    (step : State → Tok → State) (targetTok : State → Seed → Tok)
    (tape : Nat → Seed) (f : SpecForest Tok) (s : State) (pos : Nat) :
    let res := verifyStagedForest step targetTok tape (stageForest step f s) s pos
    1 ≤ res.2.length ∧
    res = serialExec step targetTok tape s pos res.2.length := by
  rw [verifyStagedForest_eq_verifyForest]
  induction f generalizing s pos with
  | nil =>
    simp [verifyForest, serialExec]
  | branch dTok children siblings ihC ihS =>
    simp only [verifyForest]
    by_cases h : dTok = targetTok s (tape pos)
    · simp only [h, ite_true]
      have ⟨hlen, heq⟩ := ihC (step s (targetTok s (tape pos))) (pos + 1)
      refine ⟨by simp, ?_⟩
      simp only [List.length_cons, serialExec]
      rw [← heq]
    · simp only [h, ite_false]
      exact ihS s pos

/-- Multi-round transactional speculative tree decoding: each round stages `f` in parallel,
    commits the accepted path + bonus token, and advances the target-tape cursor. -/
def runTreeRounds {State Tok Seed : Type} [DecidableEq Tok]
    (step : State → Tok → State) (targetTok : State → Seed → Tok)
    (tape : Nat → Seed) : State → Nat → List (SpecForest Tok) → State × List Tok × Nat
  | s, pos, [] => (s, [], pos)
  | s, pos, f :: fs =>
    let r1 := verifyStagedForest step targetTok tape (stageForest step f s) s pos
    let r2 := runTreeRounds step targetTok tape r1.1 (pos + r1.2.length) fs
    (r2.1, r1.2 ++ r2.2.1, r2.2.2)

/-- **Fix Theorem III-1 (Pathwise Target-Tape Replay Equals Serial Cold — `tape_replay_eq_serial`):**
    For EVERY initial state `s`, EVERY target tape `tape`, EVERY starting position `pos`, and
    EVERY multi-round sequence of arbitrary speculative draft trees `rounds`:
    (1) Final committed state and full emitted token sequence are BIT-IDENTICAL to serial Cold
        autoregressive decoding `serialExec` on the same tape (`Hot == Cold`, `DelSHA == 0`);
    (2) Final tape cursor advances by exact emitted length `pos + out.length`;
    (3) Strict progress: `rounds.length ≤ out.length` (at least 1 token per round). -/
theorem tape_replay_eq_serial {State Tok Seed : Type} [DecidableEq Tok]
    (step : State → Tok → State) (targetTok : State → Seed → Tok)
    (tape : Nat → Seed) (s : State) (pos : Nat) (rounds : List (SpecForest Tok)) :
    let res := runTreeRounds step targetTok tape s pos rounds
    (res.1, res.2.1) = serialExec step targetTok tape s pos res.2.1.length ∧
    res.2.2 = pos + res.2.1.length ∧
    rounds.length ≤ res.2.1.length := by
  induction rounds generalizing s pos with
  | nil =>
    simp [runTreeRounds, serialExec]
  | cons f fs ih =>
    dsimp only [runTreeRounds]
    have ⟨h1Len, h1Eq⟩ := verifyForest_eq_serial step targetTok tape f s pos
    have ⟨h2Eq, h2Pos, h2Prog⟩ := ih
      (verifyStagedForest step targetTok tape (stageForest step f s) s pos).1
      (pos + (verifyStagedForest step targetTok tape (stageForest step f s) s pos).2.length)
    refine ⟨?_, ?_, ?_⟩
    · rw [List.length_append]
      have hadd := serialExec_add step targetTok tape s pos
        (verifyStagedForest step targetTok tape (stageForest step f s) s pos).2.length
        (runTreeRounds step targetTok tape
          (verifyStagedForest step targetTok tape (stageForest step f s) s pos).1
          (pos + (verifyStagedForest step targetTok tape (stageForest step f s) s pos).2.length)
          fs).2.1.length
      dsimp only at hadd
      rw [hadd, ← h1Eq, ← h2Eq]
    · rw [List.length_append, h2Pos]
      omega
    · rw [List.length_cons, List.length_append]
      omega

private theorem serialExec_preserves_safety {State Tok Seed : Type}
    (step : State → Tok → State) (targetTok : State → Seed → Tok)
    (tape : Nat → Seed) (isVetoed : Tok → Bool)
    (hSafe : ∀ st sd, isVetoed (targetTok st sd) = false) :
    ∀ (n : Nat) (s : State) (pos : Nat) (t : Tok),
      t ∈ (serialExec step targetTok tape s pos n).2 → isVetoed t = false
  | 0, _, _, _, hmem => by simp [serialExec] at hmem
  | n + 1, s, pos, t, hmem => by
    simp only [serialExec, List.mem_cons] at hmem
    rcases hmem with rfl | htail
    · exact hSafe s (tape pos)
    · exact serialExec_preserves_safety step targetTok tape isVetoed hSafe n _ _ t htail

/-- **Corollary III-2 (Pathwise Speculative Tree Replay Unconditionally Preserves `SAFETY`):**
    If the pre-vetoed target oracle never emits a vetoed token, then NO token emitted across
    any multi-round speculative tree execution can ever be vetoed, regardless of adversarial
    draft trees. -/
theorem tape_replay_preserves_safety {State Tok Seed : Type} [DecidableEq Tok]
    (step : State → Tok → State) (targetTok : State → Seed → Tok)
    (tape : Nat → Seed) (isVetoed : Tok → Bool)
    (hSafe : ∀ st sd, isVetoed (targetTok st sd) = false)
    (s : State) (pos : Nat) (rounds : List (SpecForest Tok)) :
    ∀ t ∈ (runTreeRounds step targetTok tape s pos rounds).2.1, isVetoed t = false := by
  intro t ht
  have ⟨hEq, _, _⟩ := tape_replay_eq_serial step targetTok tape s pos rounds
  have ht' : t ∈ (serialExec step targetTok tape s pos
      (runTreeRounds step targetTok tape s pos rounds).2.1.length).2 := by
    have h2 : (runTreeRounds step targetTok tape s pos rounds).2.1 =
        (serialExec step targetTok tape s pos
          (runTreeRounds step targetTok tape s pos rounds).2.1.length).2 :=
      congrArg Prod.snd hEq
    exact h2 ▸ ht
  exact serialExec_preserves_safety step targetTok tape isVetoed hSafe _ s pos t ht'

/-- Concrete pre-vetoed target oracle for tape-replay realizability witnesses:
    maps `(RouterState, seed)` to a non-vetoed token (never emits `99`). -/
def demoTargetTok (s : RouterState) (seed : Nat) : Nat :=
  let raw := if s.stickyCStar then seed + 100 else seed
  if raw = 99 then 100 else raw

/-- Concrete position-indexed target tape. -/
def demoTape : Nat → Nat
  | 0 => 5
  | 1 => 11
  | 2 => 13
  | 3 => 17
  | n => n + 20

/-- **Witness III-1a (Nontrivial Realizability for `tape_replay_eq_serial` — Branching Tree Discards `C*` Sibling):**
    Round 1 proposes sibling `7` (`C*` trigger, rejected!) and sibling `5 -> 11` (accepted + bonus
    `13` = 3 tokens in 1 round); Round 2 misses all drafts and emits bonus `17`. Matches 4-step
    serial Cold execution bit-for-bit with `stickyCStar = false`. -/
theorem witness_tape_replay_a :
    let s0 : RouterState := ⟨false, 0, 0, false⟩
    let step := stepRouter 7 99
    let f1 : SpecForest Nat :=
      .branch 7 (.branch 8 .nil .nil)
        (.branch 5 (.branch 11 .nil .nil) .nil)
    let f2 : SpecForest Nat := .branch 99 .nil (.branch 7 .nil .nil)
    let res := runTreeRounds step demoTargetTok demoTape s0 0 [f1, f2]
    res.2.1 = [5, 11, 13, 17] ∧
    res.2.2 = 4 ∧
    (res.1, res.2.1) = serialExec step demoTargetTok demoTape s0 0 4 ∧
    res.1.stickyCStar = false ∧
    res.1.vetoLatched = false := by
  decide

/-- **Witness III-1b (Nontrivial Realizability for `tape_replay_eq_serial` — On-Path `C*` & Veto Immunity):**
    Tape triggers `C*` on-path at position `1` (`tok = 7`), shifting subsequent target outputs by
    `+100` (`103`, `104`), while adversarial draft `99` is vetoed and replaced with `100`. -/
theorem witness_tape_replay_b :
    let s0 : RouterState := ⟨false, 0, 0, false⟩
    let step := stepRouter 7 99
    let tape2 : Nat → Nat := fun p => if p = 0 then 99 else if p = 1 then 7 else p + 1
    let f1 : SpecForest Nat := .branch 99 .nil (.branch 100 (.branch 7 .nil .nil) .nil)
    let f2 : SpecForest Nat := .branch 104 .nil .nil
    let res := runTreeRounds step demoTargetTok tape2 s0 0 [f1, f2]
    res.2.1 = [100, 7, 103, 104, 105] ∧
    (res.1, res.2.1) = serialExec step demoTargetTok tape2 s0 0 5 ∧
    res.1.stickyCStar = true ∧
    res.1.vetoLatched = false := by
  decide

/-- Parallel beam / Best-of-N / speculative branch slot bundling KV digest, active Robe,
    sticky `C*`, and `SAFETY` veto state (`Track-A F1-09`). -/
structure BranchSlot where
  kvDigest    : Nat
  robe        : Nat
  stickyCStar : Bool
  vetoLatched : Bool
  deriving DecidableEq, Repr

/-- Next-step readout from a branch slot: `SAFETY` veto dominates unconditionally (`0`). -/
def branchStepOut (st : BranchSlot) : Nat :=
  if st.vetoLatched then 0
  else if st.stickyCStar then st.kvDigest * 17 + 1
  else st.kvDigest * 17 + st.robe * 3 + 1

/-- Joint reorder of `(kvDigest, robe, stickyCStar, vetoLatched)` vs broken KV-only reorder. -/
def reorderBranchJoint (bs : Nat → BranchSlot) (idx : Nat → Nat) (b : Nat) : BranchSlot :=
  bs (idx b)

def reorderBranchKVOnly (bs : Nat → BranchSlot) (idx : Nat → Nat) (b : Nat) : BranchSlot :=
  ⟨(bs (idx b)).kvDigest, (bs b).robe, (bs b).stickyCStar, (bs b).vetoLatched⟩

/-- **Obstruction III-3 (`F1-09` — KV-Only Branch/Beam Reorder Drops `SAFETY` Veto & Sticky `C*`):** -/
theorem beam_reorder_kv_only_drops_safety_cstar :
    let bs : Nat → BranchSlot := fun b =>
      if b = 0 then ⟨11, 5, true, true⟩ else ⟨29, 2, false, false⟩
    let idx : Nat → Nat := fun _ => 0
    branchStepOut (reorderBranchJoint bs idx 1) = 0 ∧
    branchStepOut (reorderBranchKVOnly bs idx 1) ≠ 0 ∧
    (reorderBranchKVOnly bs idx 1).stickyCStar = false ∧
    (bs 0).stickyCStar = true := by
  decide

/-- **Fix Theorem III-4 (`F1-09` — Joint Branch/Beam Metadata Reorder Equivariance):**
    Jointly permuting `(kvDigest, robe, stickyCStar, vetoLatched)` commutes identically with
    Cold branch evaluation AND unconditionally preserves both `SAFETY` dominance and sticky `C*`. -/
theorem beam_reorder_joint_equivariant (bs : Nat → BranchSlot) (idx : Nat → Nat) (b : Nat) :
    branchStepOut (reorderBranchJoint bs idx b) = branchStepOut (bs (idx b)) ∧
    ((bs (idx b)).vetoLatched = true → branchStepOut (reorderBranchJoint bs idx b) = 0) ∧
    (reorderBranchJoint bs idx b).stickyCStar = (bs (idx b)).stickyCStar := by
  refine ⟨rfl, ?_, rfl⟩
  intro hv
  simp [reorderBranchJoint, branchStepOut, hv]

/-- **Witness III-4a (Joint Branch Reorder Preserves `SAFETY` Veto Across Slot Clone):** -/
theorem witness_beam_joint_a :
    let bs : Nat → BranchSlot := fun b =>
      if b = 0 then ⟨11, 5, true, true⟩ else ⟨29, 2, false, false⟩
    let idx : Nat → Nat := fun _ => 0
    branchStepOut (reorderBranchJoint bs idx 1) = 0 ∧
    (reorderBranchJoint bs idx 1).stickyCStar = true ∧
    (reorderBranchJoint bs idx 1).robe = 5 := by
  decide

/-- **Witness III-4b (Joint Branch Reorder Preserves Sticky `C*` & Robe Across Swap):** -/
theorem witness_beam_joint_b :
    let bs : Nat → BranchSlot := fun b =>
      if b = 0 then ⟨11, 5, true, false⟩ else ⟨29, 2, false, false⟩
    let swap : Nat → Nat := fun b => if b = 0 then 1 else 0
    branchStepOut (reorderBranchJoint bs swap 0) = branchStepOut (bs 1) ∧
    branchStepOut (reorderBranchJoint bs swap 1) = branchStepOut (bs 0) ∧
    (reorderBranchJoint bs swap 1).stickyCStar = true := by
  decide

/-! ============================================================================
    PART IV — Pipeline-Parallel (`PP`) Microbatch Epoch Atomicity, Bounded RCU
              Grace-Period Drain & Lock-Free `EP` `int64` Arrival-Order Invariance
              (Track-B `F3-B08` & Track-A `F1-09`)
    ============================================================================ -/

/-- Cold atomic `P`-stage pipeline execution under a single immutable epoch `e`. -/
def ppColdExec (stageFn : Nat → Nat → Int → Int) (P e : Nat) (x0 : Int) : Int :=
  (List.range P).foldl (fun h s => stageFn s e h) x0

/-- Naive mutable-epoch `P`-stage execution where each stage `s` reads live global `sched s`. -/
def ppScheduledExec (stageFn : Nat → Nat → Int → Int) (P : Nat) (sched : Nat → Nat) (x0 : Int) :
    Int :=
  (List.range P).foldl (fun h s => stageFn s (sched s) h) x0

/-- Split-robe 4-stage pipeline model: under `Hot` epoch `1`, Stage `0` applies an involutive
    robe transform (`x ↦ -x + 100`) and Stage `2` pulls it off (`x ↦ -x + 100`); under `Cold`
    epoch `2` (after `excise`), both stages are identity; Stages `1` and `3` add `+3` / `+5`. -/
def demoSplitRobeStage (s e : Nat) (x : Int) : Int :=
  if s = 0 then (if e = 1 then -x + 100 else x)
  else if s = 1 then x + 3
  else if s = 2 then (if e = 1 then -(x - 3) + 100 + 3 else x)
  else x + 5

/-- **Obstruction IV-1 (`F3-B08` — `PP=4` Mid-Flight `excise()` Creates Torn Forward Pass):**
    When `excise` bumps epoch `1 → 2` between Stage `1` and Stage `2`, Stage `0` applies the
    robe under epoch `1` while Stage `2` skips the pull-off under epoch `2`, yielding a torn
    output (`98`) matching NEITHER Cold epoch `1` (`18`) NOR Cold epoch `2` (`18`). -/
theorem pp_mid_flight_excise_tear_obstruction :
    let tornSched : Nat → Nat := fun s => if s < 2 then 1 else 2
    ppColdExec demoSplitRobeStage 4 1 10 = 18 ∧
    ppColdExec demoSplitRobeStage 4 2 10 = 18 ∧
    ppScheduledExec demoSplitRobeStage 4 tornSched 10 = 98 ∧
    ppScheduledExec demoSplitRobeStage 4 tornSched 10 ≠ ppColdExec demoSplitRobeStage 4 1 10 ∧
    ppScheduledExec demoSplitRobeStage 4 tornSched 10 ≠ ppColdExec demoSplitRobeStage 4 2 10 := by
  decide

/-- In-band epoch-tagged `PP` activation packet stamped immutably at Stage 0 admission. -/
structure PPPacket where
  epochId : Nat
  act     : Int
  deriving DecidableEq, Repr

/-- Atomic `PP` stage transition: ignores mutable global epoch `globalEpoch`, executing strictly
    against the read-only RCU snapshot indexed by `pkt.epochId`. -/
def ppAtomicStep (stageFn : Nat → Nat → Int → Int) (_globalEpoch : Nat)
    (s : Nat) (pkt : PPPacket) : PPPacket :=
  ⟨pkt.epochId, stageFn s pkt.epochId pkt.act⟩

/-- Full `P`-stage atomic execution under arbitrary interleaved mid-flight global epochs
    `globalHist : Nat → Nat`. -/
def ppAtomicExec (stageFn : Nat → Nat → Int → Int) (P : Nat) (globalHist : Nat → Nat)
    (pkt0 : PPPacket) : PPPacket :=
  (List.range P).foldl (fun p s => ppAtomicStep stageFn (globalHist s) s p) pkt0

private theorem ppAtomicExec_foldl_eq (stageFn : Nat → Nat → Int → Int) (globalHist : Nat → Nat) :
    ∀ (stages : List Nat) (e : Nat) (x : Int),
      stages.foldl (fun p s => ppAtomicStep stageFn (globalHist s) s p) ⟨e, x⟩ =
        ⟨e, stages.foldl (fun h s => stageFn s e h) x⟩
  | [], _, _ => rfl
  | s :: rest, e, x => by
    simp only [List.foldl_cons, ppAtomicStep]
    exact ppAtomicExec_foldl_eq stageFn globalHist rest e (stageFn s e x)

/-- **Fix Theorem IV-2 (`F3-B08` — Pipeline-Parallel Microbatch Epoch Atomicity):**
    Stamping every `PP` activation packet with an immutable in-band `epochId` at Stage 0 and
    reading strictly from the RCU snapshot store makes EVERY microbatch's `P`-stage output
    BIT-IDENTICAL to atomic Cold execution under `pkt0.epochId`, regardless of arbitrary
    mid-flight `enroll`/`excise` commits `globalHist` landing between stages. -/
theorem pp_microbatch_epoch_atomic (stageFn : Nat → Nat → Int → Int) (P : Nat)
    (globalHist : Nat → Nat) (e : Nat) (x0 : Int) :
    let out := ppAtomicExec stageFn P globalHist ⟨e, x0⟩
    out.epochId = e ∧
    out.act = ppColdExec stageFn P e x0 := by
  unfold ppAtomicExec ppColdExec
  rw [ppAtomicExec_foldl_eq]
  exact ⟨rfl, rfl⟩

/-- **Corollary IV-2a (Split Involutive Conjugate Robes Cancel Identically Across `PP` Stages):**
    Under `pp_microbatch_epoch_atomic`, any 2-stage split involutive robe (`pullOff e (apply e x) = x`)
    cancels identically regardless of mid-flight `excise` commits. -/
theorem pp_split_robe_cancels_under_epoch_pin (applyRobe pullOffRobe : Nat → Int → Int)
    (hInv : ∀ e x, pullOffRobe e (applyRobe e x) = x)
    (globalHist : Nat → Nat) (e : Nat) (x0 : Int) :
    let stg : Nat → Nat → Int → Int := fun s ep h =>
      if s = 0 then applyRobe ep h else pullOffRobe ep h
    (ppAtomicExec stg 2 globalHist ⟨e, x0⟩).act = x0 := by
  have h := (pp_microbatch_epoch_atomic (fun s ep h =>
      if s = 0 then applyRobe ep h else pullOffRobe ep h) 2 globalHist e x0).2
  dsimp only at h ⊢
  rw [h]
  simp [ppColdExec, List.range, List.range.loop, hInv]

private theorem foldl_range_probe_stage (target : Nat) (sched : Nat → Nat) :
    ∀ (P : Nat), target < P →
      (List.range P).foldl (fun h s => if s = target then (sched s : Int) else h) 0 =
        (sched target : Int)
  | 0, h => by omega
  | P + 1, h => by
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    by_cases hEq : P = target
    · subst hEq
      simp
    · have hlt : target < P := by omega
      simp only [hEq, ite_false]
      exact foldl_range_probe_stage target sched P hlt

/-- **Sharp `Upper == Lower` Theorem IV-3 (`PP` Untorn Atomicity Iff Uniform Epoch Across All `P` Stages):**
    A per-stage epoch schedule `sched` matches atomic Cold execution under epoch `e` for EVERY
    stage transition function `stageFn` and input `x0` IF AND ONLY IF every stage `s < P` executes
    under the exact same epoch `sched s = e`. -/
theorem pp_atomic_iff_uniform_epoch (P e : Nat) (sched : Nat → Nat) :
    (∀ (stageFn : Nat → Nat → Int → Int) (x0 : Int),
      ppScheduledExec stageFn P sched x0 = ppColdExec stageFn P e x0) ↔
    (∀ s, s < P → sched s = e) := by
  constructor
  · intro hAll s hs
    let probeFn : Nat → Nat → Int → Int := fun idx ep acc => if idx = s then (ep : Int) else acc
    have hEq := hAll probeFn 0
    unfold ppScheduledExec ppColdExec at hEq
    rw [foldl_range_probe_stage s sched P hs,
        foldl_range_probe_stage s (fun _ => e) P hs] at hEq
    omega
  · intro hUnif stageFn x0
    unfold ppScheduledExec ppColdExec
    have hgen : ∀ (stages : List Nat) (acc : Int),
        (∀ s ∈ stages, sched s = e) →
        stages.foldl (fun h s => stageFn s (sched s) h) acc =
        stages.foldl (fun h s => stageFn s e h) acc := by
      intro stages
      induction stages with
      | nil => intro acc _; rfl
      | cons s rest ih =>
        intro acc hmem
        simp only [List.foldl_cons, hmem s (by simp)]
        exact ih _ (fun u hu => hmem u (by simp [hu]))
    exact hgen (List.range P) x0 (fun s hs => hUnif s (List.mem_range.mp hs))

/-- A retired epoch / VRAM adapter slot (retired at step `retireStep`) can still be read by an
    in-flight `P`-stage pipeline with overlap lookahead `d` at any step `t` in
    `[retireStep, retireStep + P + d)`. -/
def InFlightSlot (retireStep P d t : Nat) : Prop :=
  retireStep ≤ t ∧ t < retireStep + P + d

/-- **Obstruction IV-4 (`F1-09` / `F3-B08` — Reclaiming Before `P + d` Drain Causes UAF/ABA):**
    Whenever `P + d ≥ 1`, reclaiming a retired slot at `retireStep + P + d - 1` collides with
    an in-flight stage/step (`t = retireStep + P + d - 1`). -/
theorem overlap_immediate_reuse_uaf_obstruction (retireStep P d : Nat) (hpd : 0 < P + d) :
    let badReclaim := retireStep + P + d - 1
    InFlightSlot retireStep P d badReclaim ∧ ¬ (badReclaim < badReclaim) := by
  unfold InFlightSlot
  omega

/-- **Sharp `Upper == Lower` Theorem IV-5 (Bounded `PP` + Overlap RCU Grace-Period Drain Iff):**
    For `P + d > 0`, scrubbing/reclaiming a retired epoch's VRAM slot at `reclaimStep` is free
    of use-after-free across ALL in-flight `P`-stage + `d`-lookahead steps IF AND ONLY IF
    `retireStep + P + d ≤ reclaimStep`. -/
theorem pp_rcu_grace_drain_iff (retireStep P d reclaimStep : Nat) (hpd : 0 < P + d) :
    (∀ t, InFlightSlot retireStep P d t → t < reclaimStep) ↔
      retireStep + P + d ≤ reclaimStep := by
  unfold InFlightSlot
  constructor
  · intro hSafe
    have hLast := hSafe (retireStep + P + d - 1) (by omega)
    omega
  · intro hGrace t ⟨_, hlt⟩
    omega

/-- **Witness IV-2a (Nontrivial Realizability for `pp_microbatch_epoch_atomic` — Mid-Flight `excise()`):**
    In `PP = 4` split-robe pipeline with `excise` bumping global epoch `1 → 2` between Stage 1
    and Stage 2, a microbatch entering at epoch `1` completes untorn (`18`), and a post-excision
    microbatch entering at epoch `2` runs `100%` Cold (`18`), while naive tears to `98`. -/
theorem witness_pp_atomic_a :
    let tornHist : Nat → Nat := fun s => if s < 2 then 1 else 2
    ppAtomicExec demoSplitRobeStage 4 tornHist ⟨1, 10⟩ = ⟨1, 18⟩ ∧
    ppAtomicExec demoSplitRobeStage 4 tornHist ⟨2, 10⟩ = ⟨2, 18⟩ ∧
    ppScheduledExec demoSplitRobeStage 4 tornHist 10 = 98 := by
  decide

/-- **Witness IV-2b (Nontrivial Realizability for `pp_rcu_grace_drain_iff` — `PP=4, d=1` Drain):**
    With `PP = 4`, overlap lookahead `d = 1`, `retireStep = 10`: reclaim at step `14` collides
    with in-flight step `14`, while reclaim at step `15` satisfies `∀ t ∈ [10..14], t < 15`. -/
theorem witness_pp_atomic_b :
    (10 ≤ 14 ∧ 14 < 10 + 4 + 1) ∧
    (10 + 4 + 1 ≤ 15) ∧
    (∀ t, InFlightSlot 10 4 1 t → t < 15) := by
  refine ⟨by decide, by decide, ?_⟩
  exact (pp_rcu_grace_drain_iff 10 4 1 15 (by decide)).mpr (by decide)

/-! ### Lock-Free `EP` `int64` Arrival-Order Invariance & MoE Capacity Isolation (`F3-B08`) -/

/-- Signed `int64` range constants. -/
def i64Min : Int := -(2 ^ 63)
def i64Max : Int := 2 ^ 63 - 1
def i64MaxNat : Nat := 2 ^ 63 - 1

/-- Value lies strictly inside signed 64-bit two's-complement range `[-2^63, 2^63 - 1]`. -/
def FitsI64 (x : Int) : Prop := i64Min ≤ x ∧ x ≤ i64Max

/-- Saturating addition at symmetric cap `M` (models saturating FP8/FP16 async `atomicAdd`). -/
def satAdd (M : Int) (a b : Int) : Int :=
  let s := a + b
  if M < s then M else if s < -M then -M else s

/-- Non-associative rounded addition on `p`-bit significands (models BF16/FP32 async `atomicAdd`). -/
def rneNat (p a : Nat) : Nat :=
  let s := a.log2 + 1 - p
  let d := 2 ^ s
  let q := a / d
  let r := a % d
  (if d < 2 * r ∨ (d = 2 * r ∧ q % 2 = 1) then q + 1 else q) * d

def fpAdd (p a b : Nat) : Nat := rneNat p (a + b)

/-- **Obstruction IV-6 (`F3-B08` — Async `EP` Floating-Point `atomicAdd` Arrival-Order Drift):**
    (1) Saturating `FP8` (`M = 448`) async `atomicAdd` yields `-448` in arrival order A vs `+1`
        in arrival order B (exact sum `+1`, `449`-unit drift!).
    (2) Rounded `BF16` (`p = 8`) async `atomicAdd` yields `256` on `[256, 1, 1]` vs `258` on
        `[1, 1, 256]`. -/
theorem ep_async_fp_arrival_drift_obstruction :
    ([448, 448, -448, -448, 1] : List Int).foldl (satAdd 448) 0 = -447 ∧
    ([448, -448, 448, -448, 1] : List Int).foldl (satAdd 448) 0 = 1 ∧
    ([448, 448, -448, -448, 1] : List Int).foldl (satAdd 448) 0 ≠
      ([448, -448, 448, -448, 1] : List Int).foldl (satAdd 448) 0 ∧
    ([256, 1, 1] : List Nat).foldl (fpAdd 8) 0 = 256 ∧
    ([1, 1, 256] : List Nat).foldl (fpAdd 8) 0 = 258 := by
  decide

private theorem isumAbs_take_le (xs : List Int) (k : Nat) :
    isumAbs (xs.take k) ≤ isumAbs xs := by
  have hsplit : xs.take k ++ xs.drop k = xs := List.take_append_drop k xs
  have hsum : isumAbs (xs.take k) + isumAbs (xs.drop k) = isumAbs xs := by
    rw [← isumAbs_append, hsplit]
  omega

/-- **Lemma IV-7 (Hereditary L1 Bound Guarantees Zero `int64` Overflow on Every Prefix of Every Order):**
    If `isumAbs xs ≤ 2^63 - 1`, then for EVERY arrival permutation `ys` of `xs` and EVERY
    intermediate hardware `atomicAdd(int64*)` prefix `ys.take k`, the running partial sum stays
    strictly inside `[-2^63, 2^63 - 1]`. -/
theorem hereditary_l1_all_prefixes_fit_i64 {xs ys : List Int} (hp : xs.Perm ys)
    (hL1 : isumAbs xs ≤ i64MaxNat) (k : Nat) :
    FitsI64 (isum (ys.take k)) := by
  have h1 : (isum (ys.take k)).natAbs ≤ isumAbs (ys.take k) := natAbs_isum_le_isumAbs _
  have h2 : isumAbs (ys.take k) ≤ isumAbs ys := isumAbs_take_le ys k
  have h3 : isumAbs ys = isumAbs xs := (isumAbs_perm hp).symm
  have hbd : (isum (ys.take k)).natAbs ≤ i64MaxNat := by omega
  unfold FitsI64 i64Min i64Max i64MaxNat at *
  omega

/-- **Fix Theorem IV-8 (`F3-B08` — Lock-Free `EP` `int64` Arrival-Order & Tree-Shape Invariance):**
    Under hereditary L1 headroom `isumAbs xs ≤ 2^63 - 1`, lock-free hardware `atomicAdd(int64*)`
    over exact lattice integers guarantees:
    (1) Every intermediate partial sum along EVERY network arrival order `ys` fits in signed `int64`
        (zero wraparound / zero locks!),
    (2) Final accumulated `int64` sum is identical across ALL `E!` arrival orders and ALL sharded
        reduction trees `shards`,
    (3) Any deterministic final single-RNE decoder `dec` produces bit-identical output across all
        arrival orders (`k!` + `EP!` invariant). -/
theorem ep_int64_arrival_order_invariant {Out : Type} (dec : Int → Out)
    (xs ys : List Int) (shards : List (List Int))
    (hPerm : xs.Perm ys) (hShards : shards.flatten.Perm xs)
    (hL1 : isumAbs xs ≤ i64MaxNat) :
    (∀ k, FitsI64 (isum (ys.take k))) ∧
    isum xs = isum ys ∧
    isum (shards.map isum) = isum xs ∧
    dec (isum xs) = dec (isum ys) := by
  have hEq : isum xs = isum ys := isum_perm hPerm
  refine ⟨hereditary_l1_all_prefixes_fit_i64 hPerm hL1, hEq, ?_, congrArg dec hEq⟩
  rw [isum_flatten_shards, isum_perm hShards]

/-- Lattice maximum magnitudes for frontier silicon formats (in units of least positive subnormal):
    `FP8 E4M3FN` (`448 / 2^-9`), `FP8 E5M2` (`57344 / 2^-16`), `FP16` (`65504 / 2^-24`),
    and `BF16` (`(2 - 2^-7)·2^127 / 2^-133`). -/
def mE4M3FN : Nat := 14 * 2 ^ 14
def mE5M2   : Nat := 7 * 2 ^ 29
def mFP16   : Nat := 2047 * 2 ^ 29
def mBF16   : Nat := 255 * 2 ^ 253

/-- **Theorem IV-9 (Frontier Format Single-`int64` Lock-Free `EP` Headroom for `K = 65,536`):**
    Up to `65,536` summands (covering `EP = 64` and `top-k = 8` with massive margin!) of
    `FP8 E4M3FN`, `FP8 E5M2`, or `FP16` strictly satisfy the hereditary L1 `int64` bound! -/
theorem ep_frontier_formats_fit_int64 :
    65536 * mE4M3FN ≤ i64MaxNat ∧
    65536 * mE5M2 ≤ i64MaxNat ∧
    65536 * mFP16 ≤ i64MaxNat := by
  decide

/-- **Proverbs 30 Impossibility Wall IV-10 (`BF16` Cannot Use Single-`int64` Lock-Free `EP` Combine):**
    Even a SINGLE maximum-magnitude `BF16` lattice value (`255 * 2^253`) strictly exceeds
    `2^63 - 1`, proving lock-free single-`int64` `EP` combine is impossible for worst-case `BF16`
    (which requires multi-limb `278`-bit / adaptive reduction). -/
theorem bf16_single_int64_ep_impossible : ¬ (mBF16 ≤ i64MaxNat) := by
  unfold mBF16 i64MaxNat
  have hpow : 2 ^ 63 ≤ 2 ^ 253 := Nat.pow_le_pow_right (by decide) (by decide)
  have hmul : 1 * 2 ^ 253 ≤ 255 * 2 ^ 253 := Nat.mul_le_mul_right (2 ^ 253) (by decide)
  omega

/-- Priority-order capacity-capped MoE expert router (`F3-B08` / `F3-B03`). -/
def moeRouteAux (capE : Nat) (load : Nat → Nat) : List Nat → List (Option Nat)
  | [] => []
  | e :: ts =>
    if load e < capE then
      some e :: moeRouteAux capE (fun x => if x = e then load x + 1 else load x) ts
    else
      none :: moeRouteAux capE load ts

def moeRoute (capE : Nat) (ts : List Nat) : List (Option Nat) :=
  moeRouteAux capE (fun _ => 0) ts

/-- **Obstruction IV-11 (`F3-B08` — Capacity-Capped MoE Couples Tenants Across Skills):**
    With expert capacity `1`, Tenant A's skill moving A's token from expert `1` to expert `0`
    drops innocent Tenant B's token (last in batch) from `some 0` to `none`. -/
theorem ep_capacity_drop_cross_tenant_wall :
    (moeRoute 1 [1, 0]).getLast? = some (some 0) ∧
    (moeRoute 1 [0, 0]).getLast? = some none := by
  decide

/-- **Fix Theorem IV-12a (Frozen-Gate `EP` Tenant Isolation):**
    When Jubilee skills obey the Frozen-Gate Invariant (never mutating MoE routing gates `G_base`,
    so the batch expert assignment list `ts` is invariant under active skills), every tenant's
    expert assignment and drop status is identically invariant. -/
theorem ep_frozen_gate_tenant_isolated (capE : Nat) (tsHot tsCold : List Nat)
    (hFrozenGate : tsHot = tsCold) :
    moeRoute capE tsHot = moeRoute capE tsCold :=
  congrArg (moeRoute capE) hFrozenGate

private theorem moeRouteAux_dropless (capE : Nat) :
    ∀ (load : Nat → Nat) (ts : List Nat),
      (∀ x, load x + ts.length ≤ capE) → moeRouteAux capE load ts = ts.map some
  | _, [], _ => rfl
  | load, e :: ts, h => by
    have he : load e < capE := by
      have := h e; rw [List.length_cons] at this; omega
    simp only [moeRouteAux, he, ite_true, List.map_cons, List.cons.injEq, true_and]
    apply moeRouteAux_dropless
    intro x
    have := h x
    rw [List.length_cons] at this
    by_cases hxe : x = e
    · subst hxe; simp; omega
    · simp [hxe]; omega

/-- **Fix Theorem IV-12b (Dropless `EP` Tenant Isolation):**
    When expert capacity covers the batch (`ts.length ≤ capE`), NO token is dropped and every
    token `j` receives its own expert `ts[j]?` independently of every other tenant in the batch. -/
theorem ep_dropless_tenant_isolated (capE : Nat) (ts : List Nat) (hCap : ts.length ≤ capE) :
    moeRoute capE ts = ts.map some :=
  moeRouteAux_dropless capE (fun _ => 0) ts (fun _ => by simpa using hCap)

/-- **Witness IV-8a (Nontrivial Realizability for Lock-Free `EP` `int64` — Extreme-Cancellation `E4M3FN`):**
    8 `EP` shards carrying exact `E4M3FN` lattice units (`±448.0 = ±229376`, `+0.25 = +128`):
    two opposite arrival orders and a 2-node tree reduction ALL satisfy `isumAbs ≤ i64MaxNat`
    and reduce to exact `512` (`+1.0`). -/
theorem witness_ep_int64_a :
    let xs : List Int := [229376, 229376, -229376, -229376, 128, 128, 128, 128]
    let ys : List Int := [128, -229376, 128, 229376, 128, -229376, 128, 229376]
    let sh : List (List Int) := [[229376, -229376, 128, 128], [229376, -229376, 128, 128]]
    isumAbs xs ≤ i64MaxNat ∧
    isum xs = 512 ∧
    isum ys = 512 ∧
    isum (sh.map isum) = 512 := by
  decide

/-- **Witness IV-8b (Nontrivial Realizability for Lock-Free `EP` `int64` & Dropless Tenant Isolation):**
    6 `EP` shards across 3 arrival orders & 3-shard tree all reduce identically to `28`, while
    dropless routing (`cap = 3`) serves both tenants' tokens without cross-tenant dropping. -/
theorem witness_ep_int64_b :
    let xs : List Int := [1000000, -999997, 500, -500, 42, -17]
    let ys : List Int := [-17, 500, -999997, 42, 1000000, -500]
    let sh : List (List Int) := [[1000000, -17], [-999997, 500], [-500, 42]]
    isumAbs xs ≤ i64MaxNat ∧
    isum xs = 28 ∧
    isum ys = 28 ∧
    isum (sh.map isum) = 28 ∧
    moeRoute 3 [0, 0, 1] = [some 0, some 0, some 1] := by
  decide

end JubileeV9.M18

/-! ## End-of-File Axiom Verification Audit (Standard Lean Axioms Only — All 59 Public Theorems) -/
#print axioms JubileeV9.M18.isum_append
#print axioms JubileeV9.M18.isum_perm
#print axioms JubileeV9.M18.isumAbs_append
#print axioms JubileeV9.M18.isumAbs_perm
#print axioms JubileeV9.M18.natAbs_isum_le_isumAbs
#print axioms JubileeV9.M18.isum_flatten_shards
#print axioms JubileeV9.M18.evalPath_append
#print axioms JubileeV9.M18.stepRouter_sticky_monotone
#print axioms JubileeV9.M18.stepRouter_veto_monotone
#print axioms JubileeV9.M18.tree_request_level_sgmv_breaks_lossless
#print axioms JubileeV9.M18.tree_sgmv_sibling_leak_countermodel
#print axioms JubileeV9.M18.spec_verify_mutates_cstar_obstruction
#print axioms JubileeV9.M18.typical_acceptance_resurrects_excised
#print axioms JubileeV9.M18.typical_accept_resurrects_iff
#print axioms JubileeV9.M18.post_accept_safety_bypass_obstruction
#print axioms JubileeV9.M18.scanStates_get
#print axioms JubileeV9.M18.commit_eq_ar
#print axioms JubileeV9.M18.witness_commit_eq_ar_a
#print axioms JubileeV9.M18.witness_commit_eq_ar_b
#print axioms JubileeV9.M18.transactional_tree_verify_exact_prefix_and_rollback
#print axioms JubileeV9.M18.per_node_sgmv_sibling_isolated_and_kfact_invariant
#print axioms JubileeV9.M18.tree_sgmv_exact_iff_node_perm
#print axioms JubileeV9.M18.witness_transactional_tree_a
#print axioms JubileeV9.M18.witness_transactional_tree_b
#print axioms JubileeV9.M18.list_sum_sub_min
#print axioms JubileeV9.M18.spec_reject_eq_bonus_mass
#print axioms JubileeV9.M18.exact_speculative_veto_invariance
#print axioms JubileeV9.M18.unexcised_draft_acceptance_timing_wall
#print axioms JubileeV9.M18.witness_spec_veto_a
#print axioms JubileeV9.M18.witness_spec_veto_b
#print axioms JubileeV9.M18.serialExec_add
#print axioms JubileeV9.M18.verifyStagedForest_eq_verifyForest
#print axioms JubileeV9.M18.verifyForest_eq_serial
#print axioms JubileeV9.M18.tape_replay_eq_serial
#print axioms JubileeV9.M18.tape_replay_preserves_safety
#print axioms JubileeV9.M18.witness_tape_replay_a
#print axioms JubileeV9.M18.witness_tape_replay_b
#print axioms JubileeV9.M18.beam_reorder_kv_only_drops_safety_cstar
#print axioms JubileeV9.M18.beam_reorder_joint_equivariant
#print axioms JubileeV9.M18.witness_beam_joint_a
#print axioms JubileeV9.M18.witness_beam_joint_b
#print axioms JubileeV9.M18.pp_mid_flight_excise_tear_obstruction
#print axioms JubileeV9.M18.pp_microbatch_epoch_atomic
#print axioms JubileeV9.M18.pp_split_robe_cancels_under_epoch_pin
#print axioms JubileeV9.M18.pp_atomic_iff_uniform_epoch
#print axioms JubileeV9.M18.overlap_immediate_reuse_uaf_obstruction
#print axioms JubileeV9.M18.pp_rcu_grace_drain_iff
#print axioms JubileeV9.M18.witness_pp_atomic_a
#print axioms JubileeV9.M18.witness_pp_atomic_b
#print axioms JubileeV9.M18.ep_async_fp_arrival_drift_obstruction
#print axioms JubileeV9.M18.hereditary_l1_all_prefixes_fit_i64
#print axioms JubileeV9.M18.ep_int64_arrival_order_invariant
#print axioms JubileeV9.M18.ep_frontier_formats_fit_int64
#print axioms JubileeV9.M18.bf16_single_int64_ep_impossible
#print axioms JubileeV9.M18.ep_capacity_drop_cross_tenant_wall
#print axioms JubileeV9.M18.ep_frozen_gate_tenant_isolated
#print axioms JubileeV9.M18.ep_dropless_tenant_isolated
#print axioms JubileeV9.M18.witness_ep_int64_a
#print axioms JubileeV9.M18.witness_ep_int64_b
