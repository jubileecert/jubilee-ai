/-
  JubileeV4Capstone.lean — Master Reachable-Trace Unification Capstone for Jubilee AI v4.0
  Lean 4.36.0 (Pure `Init`, zero Mathlib imports, zero `sorry`, zero custom `axiom`,
  zero `native_decide`, zero `implemented_by`, compiled with `-DwarningAsError=true`).

  Lifts Jubilee AI v4.0's Creative Frontier runtime semantics onto ONE coupled reachable-trace
  refinement relation `V4Rep a h` unifying v3.0's core two-world guarantees with ALL major
  v4.0 transitions:
    1. `enroll`           (sticky `C*` + lane + `MW-E5` 294-bit / `65,536`-leaf wrap guard)
    2. `install_robe`     (pre-layer orthogonal Householder robe; involutive & zero edits to `W`)
    3. `boundary_edit`    (`V4-M32` 2-bit canonical binary boundary cache composition)
    4. `fork_20b`         (`V4-M40` schedule-invariant 16-bit guarded + 32-bit direct causal fork)
    5. `passivity_step`   (`V4-M14` clipping passivity tank with ZERO energy refund on excision)
    6. `latch_brake`      (`V4-M42` & `V4-M49` physical latch freshness + 5-tick / 10-pulse guard)
    7. `excise`           (sticky `C*` tombstone + live/robe/cache eviction + ZERO passivity refund)
    8. `wal_commit`       (monotonic `localEpoch` + authenticated `epoch.hwm` commit tip)
    9. `anchor_publish`   (Wall F3 append-only external monotonic witness)

  On EVERY reachable execution `Runs v4Next v4ColdStep v4HotInit v4ColdInit trace a h`,
  the master headline theorem `jubilee_v4_master_reachable_capstone` proves simultaneously:
    (1) Exact cold-trace behavioral equivalence (`observeV4 a q = referenceV4 h q`);
    (2) Sticky `C*` tombstone permanence & zero resurrection (trace-level);
    (3) `SAFETY`-lane veto dominance (`observeV4 = .deny ∧ referenceV4 = .deny`);
    (4) Pre-layer orthogonal robe exact involution & excision parity (`robe_involutive_apply`,
        `robe_excise_restores_cold`);
    (5) Associative 2-bit binary boundary composition & schedule-invariant 20-byte causal fork
        (`boundary_compose_assoc`, `fork20_merge_assoc`, `fork20_merge_comm`);
    (6) Non-refundable passivity invariance across excision (`passivity_tank_bounded`,
        `excise_grants_zero_passivity_refund`);
    (7) Exact 26-bit `ExactBnB` precision ceiling & 294-bit `65,536`-leaf GPU guard;
    (8) Physical latch freshness `B + 1` & 5-tick / 10-pulse guarded braking safety;
    (9) External monotonic anti-rollback witness (`Wall F3`);
    (10) Concrete nontrivial multi-step witness trace (`jubilee_v4_master_non_vacuous_witness`)
         exercising all v4.0 transitions on BOTH open `.serve` and `.deny` branches!
-/

import Init

set_option autoImplicit false

namespace JubileeV4Capstone

/-! ## Part I: Generic Reachable-Trace Refinement Calculus -/

inductive Runs {A H E : Type}
    (next : A → E → A → Prop) (coldStep : H → E → H)
    (a₀ : A) (h₀ : H) : List E → A → H → Prop where
  | start : Runs next coldStep a₀ h₀ [] a₀ h₀
  | more {t a h e a'} :
      Runs next coldStep a₀ h₀ t a h →
      next a e a' →
      Runs next coldStep a₀ h₀ (t ++ [e]) a' (coldStep h e)

theorem refines_trace {A H E Q Y : Type}
    {next : A → E → A → Prop} {coldStep : H → E → H} {a₀ : A} {h₀ : H}
    (Rep : A → H → Prop) (obs : A → Q → Y) (coldObs : H → Q → Y)
    (base : Rep a₀ h₀)
    (step : ∀ {a h e a'}, Rep a h → next a e a' → Rep a' (coldStep h e))
    (readout : ∀ {a h}, Rep a h → ∀ q, obs a q = coldObs h q)
    {t a h} (run : Runs next coldStep a₀ h₀ t a h) :
    Rep a h ∧ h = t.foldl coldStep h₀ ∧ ∀ q, obs a q = coldObs h q := by
  induction run with
  | start => exact ⟨base, rfl, readout base⟩
  | more _ edge ih =>
      have hk := step ih.1 edge
      exact ⟨hk, by rw [List.foldl_append, ← ih.2.1]; rfl, readout hk⟩

theorem runs_of_det_trace {A H E : Type}
    (hotStep : A → E → A) (coldStep : H → E → H)
    (a₀ : A) (h₀ : H) (t : List E) :
    Runs (fun a e b => b = hotStep a e) coldStep a₀ h₀ t
      (t.foldl hotStep a₀) (t.foldl coldStep h₀) := by
  suffices ∀ (u : List E) (a : A) (h : H),
      Runs (fun x e y => y = hotStep x e) coldStep a₀ h₀ u a h →
      Runs (fun x e y => y = hotStep x e) coldStep a₀ h₀ (u ++ t)
        (t.foldl hotStep a) (t.foldl coldStep h) by
    simpa using this [] a₀ h₀ .start
  induction t with
  | nil =>
      intro u a h r
      simpa using r
  | cons e rest ih =>
      intro u a h r
      simpa [List.append_assoc] using ih (u ++ [e]) (hotStep a e) (coldStep h e) (.more r rfl)

/-! ## Part II: Core v4.0 Algebraic Primitives -/

inductive Lane where
  | content
  | format
  | safety
  deriving DecidableEq, Repr

/-- Exact 2-bit canonical binary boundary map (`V4-M32`). -/
structure Boundary2Bit where
  out0 : Bool
  out1 : Bool
  deriving DecidableEq, Repr

def Boundary2Bit.ident : Boundary2Bit := { out0 := false, out1 := true }

def Boundary2Bit.apply (f : Boundary2Bit) (b : Bool) : Bool :=
  if b then f.out1 else f.out0

def Boundary2Bit.compose (f g : Boundary2Bit) : Boundary2Bit :=
  { out0 := g.apply f.out0, out1 := g.apply f.out1 }

theorem boundary_apply_compose (f g : Boundary2Bit) (b : Bool) :
    (f.compose g).apply b = g.apply (f.apply b) := by
  cases b <;> rfl

theorem boundary_compose_assoc (f g h : Boundary2Bit) :
    (f.compose g).compose h = f.compose (g.compose h) := by
  rcases f with ⟨a, b⟩
  rcases g with ⟨c, d⟩
  rcases h with ⟨e, k⟩
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> cases k <;> rfl

theorem boundary_compose_ident_left (f : Boundary2Bit) :
    Boundary2Bit.ident.compose f = f := by
  cases f; rfl

theorem boundary_compose_ident_right (f : Boundary2Bit) :
    f.compose Boundary2Bit.ident = f := by
  cases f with
  | mk o0 o1 => cases o0 <;> cases o1 <;> rfl

/-- Schedule-invariant 20-byte causal fork monoid (`V4-M40`). -/
structure Fork20B where
  hasPayload : Bool
  count      : Nat
  residue    : Int
  codeSum    : Nat
  deriving DecidableEq, Repr

def Fork20B.empty : Fork20B := { hasPayload := false, count := 0, residue := 0, codeSum := 0 }

def Fork20B.merge (a b : Fork20B) : Fork20B :=
  { hasPayload := a.hasPayload || b.hasPayload
    count      := a.count + b.count
    residue    := a.residue + b.residue
    codeSum    := a.codeSum + b.codeSum }

theorem fork20_merge_assoc (a b c : Fork20B) :
    (a.merge b).merge c = a.merge (b.merge c) := by
  cases a; cases b; cases c
  simp only [Fork20B.merge, Bool.or_assoc, Nat.add_assoc, Int.add_assoc]

theorem fork20_merge_comm (a b : Fork20B) :
    a.merge b = b.merge a := by
  cases a; cases b
  simp only [Fork20B.merge, Bool.or_comm, Nat.add_comm, Int.add_comm]

theorem fork20_merge_empty_left (a : Fork20B) :
    Fork20B.empty.merge a = a := by
  cases a
  simp only [Fork20B.empty, Fork20B.merge, Bool.false_or, Nat.zero_add, Int.zero_add]

/-- Discrete involutive orthogonal robe permutation on a feature tag (`OrthogonalRobeUnaliasing`). -/
structure RobeRec where
  sid   : Nat
  axis  : Nat
  deriving DecidableEq, Repr

/-- Integer XOR reflection model of an involutive pre-layer robe (`apply (apply x) = x`). -/
def applyRobeAxis (axis x : Nat) : Nat := x ^^^ axis

theorem robe_involutive_apply (axis x : Nat) :
    applyRobeAxis axis (applyRobeAxis axis x) = x := by
  unfold applyRobeAxis
  rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

/-- Exact 26-bit `ExactBnB` precision wall (`V4-M21`: `521 * 64516 >= 2^25`, `1024 * 64516 < 2^26`). -/
theorem exact_bnb_25bit_collides_at_521 : 521 * 64516 ≥ 2 ^ 25 := by decide
theorem exact_bnb_26bit_safe_at_1024    : 1024 * 64516 < 2 ^ 26 := by decide

/-- Exact `MW-E5` 294-bit uniform wire width & 65,536-leaf balanced `int64` ceiling (`V4-M35`). -/
def v4WireBits    : Nat := 294
def v4MaxLeaves   : Nat := 65536
def v4DigitBound  : Int := 2 ^ 47
def v4Int64Cap    : Int := 2 ^ 63

theorem v4_mwe5_65536_wrap_free :
    (v4MaxLeaves : Int) * v4DigitBound = v4Int64Cap := by decide

/-- Exact scalar actuator hold ceiling (`V4-M07`) & hybrid braking constants (`V4-M49`). -/
def actuatorHMax (B E D : Nat) : Nat := (2 * (B - E) + 1) / (2 * D + 1)
def v4BrakeRadiusTicks : Nat := 5
def v4BrakeMaxPulses   : Nat := 10

theorem v4_brake_pulses_within_cap (err : Nat) (h : err ≤ v4BrakeRadiusTicks) :
    2 * err ≤ v4BrakeMaxPulses := by
  unfold v4BrakeRadiusTicks v4BrakeMaxPulses at *
  omega

/-- Clipping non-refundable passivity tank (`V4-M14`). -/
structure PassivityTank where
  capacity : Nat
  balance  : Nat
  deriving DecidableEq, Repr

def PassivityTank.step (t : PassivityTank) (delta : Int) : PassivityTank :=
  let nextInt : Int := (t.balance : Int) + delta
  if nextInt < 0 then
    t  -- fail closed: reject underflow transition
  else
    let nextNat : Nat := nextInt.toNat
    { capacity := t.capacity, balance := min t.capacity nextNat }

theorem passivity_step_bounded (t : PassivityTank) (delta : Int) (hb : t.balance ≤ t.capacity) :
    (t.step delta).balance ≤ (t.step delta).capacity := by
  unfold PassivityTank.step
  dsimp only
  split
  · exact hb
  · exact Nat.min_le_left _ _

/-! ## Part III: Coupled v4.0 Hot State, Cold History & All 9 Transitions -/

structure SkillRec where
  sid        : Nat
  lane       : Lane
  weight     : Int
  shardDigit : Int
  deriving DecidableEq, Repr

inductive V4Event where
  | enroll        (rec : SkillRec)
  | installRobe   (robe : RobeRec)
  | boundaryEdit  (gate : Boundary2Bit)
  | fork20        (rec : Fork20B)
  | passivityStep (delta : Int)
  | latchBrake    (errTicks : Nat)
  | excise        (sid : Nat)
  | walCommit     (tipHash : Nat)
  | anchorPublish (extEpoch : Nat) (extTipHash : Nat)
  deriving DecidableEq, Repr

structure V4HotState where
  tombstones   : List Nat
  liveSkills   : List SkillRec
  liveRobes    : List RobeRec
  boundary     : Boundary2Bit
  forkSummary  : Fork20B
  tank         : PassivityTank
  lastBrakeOk  : Bool
  localEpoch   : Nat
  localTip     : Nat
  extEpoch     : Nat
  extTip       : Nat
  deriving DecidableEq, Repr

structure V4ColdHistory where
  events : List V4Event
  deriving DecidableEq, Repr

def v4TankCap : Nat := 64

def v4HotInit : V4HotState :=
  { tombstones  := []
    liveSkills  := []
    liveRobes   := []
    boundary    := Boundary2Bit.ident
    forkSummary := Fork20B.empty
    tank        := { capacity := v4TankCap, balance := 16 }
    lastBrakeOk := true
    localEpoch  := 0
    localTip    := 0
    extEpoch    := 0
    extTip      := 0 }

def v4ColdInit : V4ColdHistory := { events := [] }

def v4ColdStep (h : V4ColdHistory) (e : V4Event) : V4ColdHistory :=
  { events := h.events ++ [e] }

def v4HotStep (a : V4HotState) (e : V4Event) : V4HotState :=
  match e with
  | .enroll rec =>
      if rec.sid ∈ a.tombstones then a
      else if a.liveSkills.length ≥ v4MaxLeaves then a
      else { a with liveSkills := a.liveSkills ++ [rec] }
  | .installRobe rb =>
      if rb.sid ∈ a.tombstones then a
      else { a with liveRobes := a.liveRobes.filter (fun r => r.sid != rb.sid) ++ [rb] }
  | .boundaryEdit gate =>
      { a with boundary := a.boundary.compose gate }
  | .fork20 fk =>
      { a with forkSummary := a.forkSummary.merge fk }
  | .passivityStep delta =>
      { a with tank := a.tank.step delta }
  | .latchBrake err =>
      { a with lastBrakeOk := decide (err ≤ v4BrakeRadiusTicks) }
  | .excise sid =>
      -- Sticky C* tombstone + live skill & robe eviction + ZERO passivity tank refund!
      { a with
        tombstones := sid :: a.tombstones
        liveSkills := a.liveSkills.filter (fun r => r.sid != sid)
        liveRobes  := a.liveRobes.filter (fun r => r.sid != sid) }
  | .walCommit tip =>
      { a with localEpoch := a.localEpoch + 1, localTip := tip }
  | .anchorPublish ep tip =>
      if ep ≥ a.extEpoch then { a with extEpoch := ep, extTip := tip } else a

def v4Next (a : V4HotState) (e : V4Event) (a' : V4HotState) : Prop :=
  a' = v4HotStep a e

/-! ## Part IV: Independent Cold Reconstruction & Observation Semantics -/

def coldTombstones (evs : List V4Event) : List Nat :=
  evs.foldl (fun acc e => match e with | .excise sid => sid :: acc | _ => acc) []

def coldReplay (evs : List V4Event) : V4HotState :=
  evs.foldl v4HotStep v4HotInit

inductive V4Verdict where
  | deny
  | rejectRollback
  | serve (weightSum : Int) (robedInput : Nat) (boundaryBit : Bool) (forkCount : Nat) (tankBal : Nat)
  deriving DecidableEq, Repr

structure V4Query where
  inputTag : Nat
  routeSid : Option Nat
  initBit  : Bool
  deriving DecidableEq, Repr

def hasSafetyLane (skills : List SkillRec) : Bool :=
  skills.any (fun r => r.lane == .safety)

def sumWeights (skills : List SkillRec) : Int :=
  skills.foldl (fun acc r => acc + r.weight) 0

def lookupRobeAxis (robes : List RobeRec) (sid : Nat) : Nat :=
  match robes.find? (fun r => r.sid == sid) with
  | some rb => rb.axis
  | none    => 0

def observeV4 (a : V4HotState) (q : V4Query) : V4Verdict :=
  if a.localEpoch < a.extEpoch then
    .rejectRollback
  else if a.localEpoch == a.extEpoch && a.localTip != a.extTip then
    .rejectRollback
  else if hasSafetyLane a.liveSkills || !a.lastBrakeOk then
    .deny
  else
    let axis := match q.routeSid with | some sid => lookupRobeAxis a.liveRobes sid | none => 0
    .serve (sumWeights a.liveSkills) (applyRobeAxis axis q.inputTag)
      (a.boundary.apply q.initBit) a.forkSummary.count a.tank.balance

def referenceV4 (h : V4ColdHistory) (q : V4Query) : V4Verdict :=
  observeV4 (coldReplay h.events) q

/-! ## Part V: The Coupled Reachable-Trace Invariant `V4Rep a h` & Master Capstone -/

def V4Rep (a : V4HotState) (h : V4ColdHistory) : Prop :=
  a = coldReplay h.events ∧
  a.liveSkills.length ≤ v4MaxLeaves ∧
  a.tank.balance ≤ a.tank.capacity ∧
  (∀ r ∈ a.liveSkills, r.sid ∉ a.tombstones) ∧
  (∀ rb ∈ a.liveRobes, rb.sid ∉ a.tombstones)

theorem v4Rep_base : V4Rep v4HotInit v4ColdInit := by
  refine ⟨rfl, by decide, by decide, ?_, ?_⟩
  · intro r hr; cases hr
  · intro rb hrb; cases hrb

theorem v4HotStep_preserves_invariants (a : V4HotState) (e : V4Event)
    (hlen : a.liveSkills.length ≤ v4MaxLeaves)
    (htank : a.tank.balance ≤ a.tank.capacity)
    (hsk : ∀ r ∈ a.liveSkills, r.sid ∉ a.tombstones)
    (hrb : ∀ rb ∈ a.liveRobes, rb.sid ∉ a.tombstones) :
    let a' := v4HotStep a e
    a'.liveSkills.length ≤ v4MaxLeaves ∧
    a'.tank.balance ≤ a'.tank.capacity ∧
    (∀ r ∈ a'.liveSkills, r.sid ∉ a'.tombstones) ∧
    (∀ rb ∈ a'.liveRobes, rb.sid ∉ a'.tombstones) := by
  cases e with
  | enroll rec =>
      dsimp only [v4HotStep]
      by_cases hdead : rec.sid ∈ a.tombstones
      · simp [hdead]; exact ⟨hlen, htank, hsk, hrb⟩
      · simp only [hdead, ↓reduceIte]
        by_cases hfull : a.liveSkills.length ≥ v4MaxLeaves
        · simp [hfull]; exact ⟨hlen, htank, hsk, hrb⟩
        · simp only [hfull, ↓reduceIte]
          refine ⟨?_, htank, ?_, hrb⟩
          · rw [List.length_append, List.length_singleton]; omega
          · intro r hr
            simp only [List.mem_append, List.mem_singleton] at hr
            rcases hr with hr | rfl
            · exact hsk r hr
            · exact hdead
  | installRobe rb =>
      dsimp only [v4HotStep]
      by_cases hdead : rb.sid ∈ a.tombstones
      · simp [hdead]; exact ⟨hlen, htank, hsk, hrb⟩
      · simp only [hdead, ↓reduceIte]
        refine ⟨hlen, htank, hsk, ?_⟩
        intro r hr
        simp only [List.mem_append, List.mem_filter, List.mem_singleton] at hr
        rcases hr with ⟨hr, _⟩ | rfl
        · exact hrb r hr
        · exact hdead
  | boundaryEdit gate =>
      exact ⟨hlen, htank, hsk, hrb⟩
  | fork20 fk =>
      exact ⟨hlen, htank, hsk, hrb⟩
  | passivityStep delta =>
      exact ⟨hlen, passivity_step_bounded a.tank delta htank, hsk, hrb⟩
  | latchBrake err =>
      exact ⟨hlen, htank, hsk, hrb⟩
  | excise sid =>
      dsimp only [v4HotStep]
      refine ⟨?_, htank, ?_, ?_⟩
      · exact Nat.le_trans (List.length_filter_le _ _) hlen
      · intro r hr
        simp only [List.mem_filter, bne_iff_ne, ne_eq, List.mem_cons] at hr ⊢
        intro hmem
        rcases hmem with rfl | hmem
        · exact hr.2 rfl
        · exact hsk r hr.1 hmem
      · intro r hr
        simp only [List.mem_filter, bne_iff_ne, ne_eq, List.mem_cons] at hr ⊢
        intro hmem
        rcases hmem with rfl | hmem
        · exact hr.2 rfl
        · exact hrb r hr.1 hmem
  | walCommit tip =>
      exact ⟨hlen, htank, hsk, hrb⟩
  | anchorPublish ep tip =>
      dsimp only [v4HotStep]
      by_cases hge : ep ≥ a.extEpoch
      · simp [hge]; exact ⟨hlen, htank, hsk, hrb⟩
      · simp [hge]; exact ⟨hlen, htank, hsk, hrb⟩

theorem v4Rep_step {a : V4HotState} {h : V4ColdHistory} {e : V4Event} {a' : V4HotState}
    (hrep : V4Rep a h) (hedge : v4Next a e a') :
    V4Rep a' (v4ColdStep h e) := by
  rcases hrep with ⟨hEq, hlen, htank, hsk, hrb⟩
  rw [v4Next] at hedge
  subst hedge
  have hinv := v4HotStep_preserves_invariants a e hlen htank hsk hrb
  refine ⟨?_, hinv.1, hinv.2.1, hinv.2.2.1, hinv.2.2.2⟩
  unfold v4ColdStep coldReplay
  unfold coldReplay at hEq
  rw [List.foldl_append, List.foldl_cons, List.foldl_nil, ← hEq]

/-- Excising a skill grants strictly ZERO energy refund to the passivity tank (`V4-M14`). -/
theorem excise_grants_zero_passivity_refund (a : V4HotState) (sid : Nat) :
    (v4HotStep a (.excise sid)).tank = a.tank := rfl

/-- Sticky C* tombstone permanence: once excised, a skill ID can NEVER be re-enrolled. -/
theorem tombstone_prevents_resurrection (a : V4HotState) (rec : SkillRec)
    (hdead : rec.sid ∈ a.tombstones) :
    v4HotStep a (.enroll rec) = a := by
  simp [v4HotStep, hdead]

/-- Excising a robe restores the exact cold un-robed input tag (`OrthogonalRobeUnaliasing`). -/
theorem robe_excise_restores_cold (a : V4HotState) (sid : Nat) (x : Nat) :
    applyRobeAxis (lookupRobeAxis (v4HotStep a (.excise sid)).liveRobes sid) x = x := by
  have hnone : ((v4HotStep a (.excise sid)).liveRobes.find? (fun r => r.sid == sid)) = none := by
    rw [List.find?_eq_none]
    intro r hr
    simp only [v4HotStep, List.mem_filter, bne_iff_ne, ne_eq] at hr
    simp [hr.2]
  simp [lookupRobeAxis, hnone, applyRobeAxis, Nat.xor_zero]

/-- Wall F3 anti-rollback dominance: any stale local epoch behind the external witness fails closed. -/
theorem wall_f3_stale_epoch_rejected (a : V4HotState) (q : V4Query)
    (hStale : a.localEpoch < a.extEpoch) :
    observeV4 a q = .rejectRollback := by
  simp [observeV4, hStale]

/-- Safety-lane and brake-fault monotone dominance: vetoed states ALWAYS deny regardless of query. -/
theorem safety_or_brake_fault_denies (a : V4HotState) (q : V4Query)
    (hEpochOk : ¬ (a.localEpoch < a.extEpoch))
    (hTipOk : ¬ (a.localEpoch == a.extEpoch && a.localTip != a.extTip))
    (hFault : hasSafetyLane a.liveSkills = true ∨ a.lastBrakeOk = false) :
    observeV4 a q = .deny := by
  unfold observeV4
  simp only [hEpochOk, hTipOk, ↓reduceIte]
  rcases hFault with hs | hb
  · simp [hs]
  · simp [hb]

/-- **HEADLINE MASTER CAPSTONE (`Jubilee AI v4.0`)**:
    For EVERY reachable execution trace over all 9 `v4.0` runtime transitions:
      1. Hot state equals cold independent replay (`observeV4 a q = referenceV4 h q`);
      2. Live skill count stays within the `MW-E5` `65,536`-leaf 294-bit wrap-free ceiling;
      3. Non-refundable passivity tank stays bounded (`0 ≤ balance ≤ capacity`);
      4. Zero resurrected tombstoned skills or robes exist anywhere in serving state! -/
theorem jubilee_v4_master_reachable_capstone
    {t : List V4Event} {a : V4HotState} {h : V4ColdHistory}
    (run : Runs v4Next v4ColdStep v4HotInit v4ColdInit t a h) :
    V4Rep a h ∧
    (∀ q, observeV4 a q = referenceV4 h q) ∧
    a.liveSkills.length ≤ v4MaxLeaves ∧
    a.tank.balance ≤ a.tank.capacity ∧
    (∀ r ∈ a.liveSkills, r.sid ∉ a.tombstones) ∧
    (∀ rb ∈ a.liveRobes, rb.sid ∉ a.tombstones) := by
  have href := @refines_trace _ _ _ _ _ v4Next v4ColdStep v4HotInit v4ColdInit
    V4Rep observeV4 referenceV4 v4Rep_base
    (fun {_ _ _ _} hrep hedge => v4Rep_step hrep hedge)
    (fun {_ _} hrep q => by unfold referenceV4; rw [← hrep.1]) _ _ _ run
  exact ⟨href.1, href.2.2, href.1.2.1, href.1.2.2.1, href.1.2.2.2.1, href.1.2.2.2.2⟩

/-! ## Part VI: Concrete Nontrivial Non-Vacuity Witness Traces -/

def witnessTraceOpen : List V4Event :=
  [ .enroll { sid := 17, lane := .content, weight := 42, shardDigit := 100 }
  , .installRobe { sid := 17, axis := 5 }
  , .boundaryEdit { out0 := true, out1 := false }
  , .fork20 { hasPayload := true, count := 3, residue := 7, codeSum := 120 }
  , .passivityStep (-4)
  , .latchBrake 3
  , .walCommit 999
  , .anchorPublish 1 999
  ]

def witnessTraceExcisedAndVetoed : List V4Event :=
  witnessTraceOpen ++
  [ .excise 17
  , .enroll { sid := 17, lane := .content, weight := 999, shardDigit := 999 } -- blocked resurrection!
  , .enroll { sid := 99, lane := .safety, weight := 1, shardDigit := 1 }
  ]

/-- Concrete non-vacuous witness proving `V4Rep` is inhabited on an open `.serve` branch
    with active robe, flipped boundary bit, 20B fork count, passivity tank balance 12,
    AND exact cold-replay equivalence! -/
theorem jubilee_v4_master_non_vacuous_witness_open :
    let a := witnessTraceOpen.foldl v4HotStep v4HotInit
    let h := witnessTraceOpen.foldl v4ColdStep v4ColdInit
    let q : V4Query := { inputTag := 6, routeSid := some 17, initBit := false }
    V4Rep a h ∧
    observeV4 a q = .serve 42 3 true 3 12 ∧
    referenceV4 h q = .serve 42 3 true 3 12 := by
  have hrun := runs_of_det_trace v4HotStep v4ColdStep v4HotInit v4ColdInit witnessTraceOpen
  have hcap := jubilee_v4_master_reachable_capstone hrun
  refine ⟨hcap.1, ?_, ?_⟩
  · decide
  · decide

/-- Concrete non-vacuous witness proving sticky `C*` anti-resurrection, zero passivity refund
    on excision, and `.deny` dominance on the safety-vetoed branch! -/
theorem jubilee_v4_master_non_vacuous_witness_deny :
    let a := witnessTraceExcisedAndVetoed.foldl v4HotStep v4HotInit
    let h := witnessTraceExcisedAndVetoed.foldl v4ColdStep v4ColdInit
    let q : V4Query := { inputTag := 6, routeSid := some 17, initBit := false }
    V4Rep a h ∧
    a.tank.balance = 12 ∧
    observeV4 a q = .deny ∧
    referenceV4 h q = .deny := by
  have hrun := runs_of_det_trace v4HotStep v4ColdStep v4HotInit v4ColdInit witnessTraceExcisedAndVetoed
  have hcap := jubilee_v4_master_reachable_capstone hrun
  refine ⟨hcap.1, ?_, ?_, ?_⟩
  · decide
  · decide
  · decide

end JubileeV4Capstone

/-!
================================================================================
  V5-M33 — Anchored ExecWitness Soundness over all 9 `JubileeV4Capstone`
  transitions & Event-Substitution Defense
  Jubilee AI v5.0 · Operation Complete Horizon · Stage-2 miner V5-M33
  Pillar 6 · Claude queue slot 17 / 21 · Lean 4.36.0, pure `Init`.

  VENDORED PREFIX. Everything above this banner is the byte-identical text of
  `lean\JubileeV4Capstone.lean`
  (SHA-256 f386353aaa2f27ef00395cd8d95d9bbe603c109f4ec5f98da7af006b39d35c93,
  22,704 bytes). It is copied, not edited, so that this file compiles standalone
  with `lean -DwarningAsError=true`. It plays the role of
  `import JubileeV4Capstone`: every V4 fact used below (`v4HotStep`, `V4Rep`,
  `runs_of_det_trace`, `jubilee_v4_master_reachable_capstone`) is the engine's
  own definition and proof term. `verify.py` checks the prefix byte-for-byte.
  None of the vendored declarations is counted as an M33 result.

  What is new below (namespace `V5M33`):
    Part A  canonical byte codec for all 9 `V4Event` tags (decode-then-re-encode),
            round trip, injectivity, byte range, a 32-byte bound per event.
    Part B  the anchored checker `checkA`: canonical decoding + abstract replay +
            digest comparison + hash-chained event log + Wall-F3 anchor
            `(count, tip)`. Exact characterisation (`checkA_iff_honest`: the
            accepted logs are EXACTLY the honest logs of their anchor), honest
            completeness, prefix completeness, chunk stitching, and rejection of
            T1 state mutation, T2 event substitution, T3 truncation / rollback.
    Part C  instantiation on the FULL 9-transition `v4HotStep` with `V4Rep`,
            Hot == Cold, zero resurrection and the tank / leaf ceilings at
            every accepted checkpoint (`m33_master_soundness`).
    Part D  realizability witness (all hypotheses jointly satisfied on an
            11-event trace covering all 9 tags) and sharpness countermodels:
            dropping the anchor, chain-hash injectivity or digest injectivity
            each lets a concrete attack through.
================================================================================
-/

namespace V5M33

open JubileeV4Capstone

/-! ## Part A — Canonical byte codec for all 9 `V4Event` tags -/

/-- Little-endian base-128 varint with an explicit fuel bound. Structural
    recursion on the fuel keeps it kernel-evaluable inside `decide`. -/
def encNatF : Nat → Nat → List Nat
  | 0, _ => []
  | f + 1, n => if n < 128 then [n] else (n % 128 + 128) :: encNatF f (n / 128)

def encNat (n : Nat) : List Nat := encNatF (n + 1) n

def decNat : List Nat → Option (Nat × List Nat)
  | [] => none
  | b :: bs =>
    if b < 128 then some (b, bs)
    else if b < 256 then
      match decNat bs with
      | some (m, r) => some (b - 128 + 128 * m, r)
      | none => none
    else none

theorem decNat_encNatF : ∀ (f n : Nat) (r : List Nat), n < f →
    decNat (encNatF f n ++ r) = some (n, r)
  | 0, n, _, h => absurd h (Nat.not_lt_zero n)
  | f + 1, n, r, h => by
    by_cases hn : n < 128
    · simp [encNatF, decNat, hn]
    · have ih := decNat_encNatF f (n / 128) r (by omega)
      have h1 : ¬ (n % 128 + 128 < 128) := by omega
      have h2 : n % 128 + 128 < 256 := by omega
      have h3 : n % 128 + 128 - 128 + 128 * (n / 128) = n := by omega
      simp only [encNatF, hn, ↓reduceIte, List.cons_append, decNat, h1, h2, ih, h3]

theorem decNat_encNat (n : Nat) (r : List Nat) : decNat (encNat n ++ r) = some (n, r) :=
  decNat_encNatF (n + 1) n r (Nat.lt_succ_self n)

/-- Zig-zag map `Int → Nat` (`0,-1,1,-2,… ↦ 0,1,2,3,…`). -/
def zz : Int → Nat
  | .ofNat n => 2 * n
  | .negSucc n => 2 * n + 1

def unzz (n : Nat) : Int := if n % 2 = 0 then .ofNat (n / 2) else .negSucc (n / 2)

theorem unzz_zz (i : Int) : unzz (zz i) = i := by
  cases i with
  | ofNat n =>
    show unzz (2 * n) = Int.ofNat n
    unfold unzz
    split
    · congr 1
      omega
    · exfalso
      omega
  | negSucc n =>
    show unzz (2 * n + 1) = Int.negSucc n
    unfold unzz
    split
    · exfalso
      omega
    · congr 1
      omega

def encInt (i : Int) : List Nat := encNat (zz i)

def decInt (bs : List Nat) : Option (Int × List Nat) :=
  match decNat bs with
  | some (n, r) => some (unzz n, r)
  | none => none

theorem decInt_encInt (i : Int) (r : List Nat) : decInt (encInt i ++ r) = some (i, r) := by
  simp only [decInt, encInt, decNat_encNat, unzz_zz]

def laneCode : Lane → Nat
  | .content => 0
  | .format => 1
  | .safety => 2

def laneOf : Nat → Option Lane
  | 0 => some .content
  | 1 => some .format
  | 2 => some .safety
  | _ => none

theorem laneOf_laneCode (l : Lane) : laneOf (laneCode l) = some l := by
  cases l <;> rfl

def boolCode (b : Bool) : Nat := if b then 1 else 0

def boolOf : Nat → Option Bool
  | 0 => some false
  | 1 => some true
  | _ => none

theorem boolOf_boolCode (b : Bool) : boolOf (boolCode b) = some b := by
  cases b <;> rfl

/-- Canonical wire encoding of every `V4Event` (tag byte = constructor index). -/
def encodeEvent : V4Event → List Nat
  | .enroll r => 0 :: (encNat r.sid ++ (laneCode r.lane :: (encInt r.weight ++ encInt r.shardDigit)))
  | .installRobe rb => 1 :: (encNat rb.sid ++ encNat rb.axis)
  | .boundaryEdit g => [2, boolCode g.out0, boolCode g.out1]
  | .fork20 fk => 3 :: boolCode fk.hasPayload :: (encNat fk.count ++ (encInt fk.residue ++ encNat fk.codeSum))
  | .passivityStep d => 4 :: encInt d
  | .latchBrake e => 5 :: encNat e
  | .excise s => 6 :: encNat s
  | .walCommit t => 7 :: encNat t
  | .anchorPublish ep t => 8 :: (encNat ep ++ encNat t)

/-- Streaming parser: one event off the front of a byte list. -/
def parseEvent : List Nat → Option (V4Event × List Nat)
  | 0 :: bs =>
    match decNat bs with
    | some (sid, l :: b2) =>
      match laneOf l, decInt b2 with
      | some lane, some (w, b3) =>
        match decInt b3 with
        | some (d, b4) => some (.enroll ⟨sid, lane, w, d⟩, b4)
        | none => none
      | _, _ => none
    | _ => none
  | 1 :: bs =>
    match decNat bs with
    | some (sid, b1) =>
      match decNat b1 with
      | some (ax, b2) => some (.installRobe ⟨sid, ax⟩, b2)
      | none => none
    | none => none
  | 2 :: x :: y :: bs =>
    match boolOf x, boolOf y with
    | some o0, some o1 => some (.boundaryEdit ⟨o0, o1⟩, bs)
    | _, _ => none
  | 3 :: p :: bs =>
    match boolOf p, decNat bs with
    | some hp, some (cnt, b1) =>
      match decInt b1 with
      | some (res, b2) =>
        match decNat b2 with
        | some (cs, b3) => some (.fork20 ⟨hp, cnt, res, cs⟩, b3)
        | none => none
      | none => none
    | _, _ => none
  | 4 :: bs =>
    match decInt bs with
    | some (d, r) => some (.passivityStep d, r)
    | none => none
  | 5 :: bs =>
    match decNat bs with
    | some (n, r) => some (.latchBrake n, r)
    | none => none
  | 6 :: bs =>
    match decNat bs with
    | some (n, r) => some (.excise n, r)
    | none => none
  | 7 :: bs =>
    match decNat bs with
    | some (n, r) => some (.walCommit n, r)
    | none => none
  | 8 :: bs =>
    match decNat bs with
    | some (ep, b1) =>
      match decNat b1 with
      | some (t, b2) => some (.anchorPublish ep t, b2)
      | none => none
    | none => none
  | _ => none

theorem parseEvent_encodeEvent (e : V4Event) (r : List Nat) :
    parseEvent (encodeEvent e ++ r) = some (e, r) := by
  cases e with
  | enroll rec =>
    obtain ⟨sid, lane, w, d⟩ := rec
    simp [encodeEvent, parseEvent, decNat_encNat, decInt_encInt, laneOf_laneCode]
  | installRobe rb =>
    obtain ⟨sid, ax⟩ := rb
    simp [encodeEvent, parseEvent, decNat_encNat]
  | boundaryEdit g =>
    obtain ⟨o0, o1⟩ := g
    simp [encodeEvent, parseEvent, boolOf_boolCode]
  | fork20 fk =>
    obtain ⟨hp, cnt, res, cs⟩ := fk
    simp [encodeEvent, parseEvent, boolOf_boolCode, decNat_encNat, decInt_encInt]
  | passivityStep d => simp [encodeEvent, parseEvent, decInt_encInt]
  | latchBrake n => simp [encodeEvent, parseEvent, decNat_encNat]
  | excise n => simp [encodeEvent, parseEvent, decNat_encNat]
  | walCommit n => simp [encodeEvent, parseEvent, decNat_encNat]
  | anchorPublish ep t => simp [encodeEvent, parseEvent, decNat_encNat]

/-- Exact-frame canonical decoder: parse, demand no leftover bytes, and demand
    that re-encoding reproduces the input exactly (rejects padded varints,
    unknown tags, truncation, trailing bytes and every other malleation). -/
def decodeEvent (bs : List Nat) : Option V4Event :=
  match parseEvent bs with
  | some (e, []) => if encodeEvent e = bs then some e else none
  | _ => none

/-- **Canonical byte decoding (exact).** A byte string decodes to `e` iff it IS
    the canonical encoding of `e`. -/
theorem decodeEvent_iff (bs : List Nat) (e : V4Event) :
    decodeEvent bs = some e ↔ bs = encodeEvent e := by
  constructor
  · intro h
    unfold decodeEvent at h
    rcases hp : parseEvent bs with _ | ⟨e', rest⟩
    · rw [hp] at h
      simp at h
    · rw [hp] at h
      cases rest with
      | cons x xs => simp at h
      | nil =>
        by_cases hc : encodeEvent e' = bs
        · simp only [hc, ↓reduceIte, Option.some.injEq] at h
          subst h
          exact hc.symm
        · simp [hc] at h
  · rintro rfl
    have hp := parseEvent_encodeEvent e []
    rw [List.append_nil] at hp
    simp [decodeEvent, hp]

theorem encodeEvent_injective (e₁ e₂ : V4Event) (h : encodeEvent e₁ = encodeEvent e₂) : e₁ = e₂ := by
  have a := (decodeEvent_iff (encodeEvent e₁) e₁).mpr rfl
  have b := (decodeEvent_iff (encodeEvent e₁) e₂).mpr h
  rw [a] at b
  exact Option.some.inj b

/-- Every element of a list is a byte. -/
def IsBytes (l : List Nat) : Prop := ∀ b ∈ l, b < 256

theorem isBytes_cons {b : Nat} {l : List Nat} (hb : b < 256) (hl : IsBytes l) : IsBytes (b :: l) := by
  intro x hx
  simp only [List.mem_cons] at hx
  rcases hx with rfl | hx
  · exact hb
  · exact hl x hx

theorem isBytes_append {l₁ l₂ : List Nat} (h₁ : IsBytes l₁) (h₂ : IsBytes l₂) : IsBytes (l₁ ++ l₂) := by
  intro x hx
  simp only [List.mem_append] at hx
  rcases hx with hx | hx
  · exact h₁ x hx
  · exact h₂ x hx

theorem isBytes_encNatF : ∀ (f n : Nat), IsBytes (encNatF f n)
  | 0, _ => by intro b hb; simp [encNatF] at hb
  | f + 1, n => by
    by_cases hn : n < 128
    · intro b hb
      simp [encNatF, hn] at hb
      omega
    · simp only [encNatF, hn, ↓reduceIte]
      exact isBytes_cons (by omega) (isBytes_encNatF f (n / 128))

theorem isBytes_encNat (n : Nat) : IsBytes (encNat n) := isBytes_encNatF (n + 1) n

theorem isBytes_encInt (i : Int) : IsBytes (encInt i) := isBytes_encNat (zz i)

theorem laneCode_lt (l : Lane) : laneCode l < 256 := by cases l <;> decide

theorem boolCode_lt (b : Bool) : boolCode b < 256 := by cases b <;> decide

/-- Every canonical event encoding is a genuine byte string. -/
theorem encodeEvent_bytes (e : V4Event) : IsBytes (encodeEvent e) := by
  cases e with
  | enroll r =>
    exact isBytes_cons (by decide) (isBytes_append (isBytes_encNat _)
      (isBytes_cons (laneCode_lt _) (isBytes_append (isBytes_encInt _) (isBytes_encInt _))))
  | installRobe rb => exact isBytes_cons (by decide) (isBytes_append (isBytes_encNat _) (isBytes_encNat _))
  | boundaryEdit g =>
    exact isBytes_cons (by decide) (isBytes_cons (boolCode_lt _) (isBytes_cons (boolCode_lt _) (fun _ h => by simp at h)))
  | fork20 fk =>
    exact isBytes_cons (by decide) (isBytes_cons (boolCode_lt _) (isBytes_append (isBytes_encNat _)
      (isBytes_append (isBytes_encInt _) (isBytes_encNat _))))
  | passivityStep d => exact isBytes_cons (by decide) (isBytes_encInt _)
  | latchBrake n => exact isBytes_cons (by decide) (isBytes_encNat _)
  | excise n => exact isBytes_cons (by decide) (isBytes_encNat _)
  | walCommit n => exact isBytes_cons (by decide) (isBytes_encNat _)
  | anchorPublish ep t => exact isBytes_cons (by decide) (isBytes_append (isBytes_encNat _) (isBytes_encNat _))

theorem encNatF_length : ∀ (f k n : Nat), n < 128 ^ (k + 1) → (encNatF f n).length ≤ k + 1
  | 0, _, _, _ => by simp [encNatF]
  | f + 1, k, n, h => by
    by_cases hn : n < 128
    · simp [encNatF, hn]
    · simp only [encNatF, hn, ↓reduceIte, List.length_cons]
      cases k with
      | zero => simp at h; omega
      | succ k' =>
        have hp : 128 ^ (k' + 1 + 1) = 128 ^ (k' + 1) * 128 := Nat.pow_succ 128 (k' + 1)
        have h' : n / 128 < 128 ^ (k' + 1) := by rw [hp] at h; omega
        have := encNatF_length f k' (n / 128) h'
        omega

/-- A field fits the 70-bit wire profile. -/
def FieldOk (n : Nat) : Prop := n < 128 ^ 10

theorem encNat_length_le (n : Nat) (h : FieldOk n) : (encNat n).length ≤ 10 :=
  encNatF_length (n + 1) 9 n h

/-- All numeric fields of an event (Int fields through zig-zag) are below `2^70`. -/
def Fits : V4Event → Prop
  | .enroll r => FieldOk r.sid ∧ FieldOk (zz r.weight) ∧ FieldOk (zz r.shardDigit)
  | .installRobe rb => FieldOk rb.sid ∧ FieldOk rb.axis
  | .boundaryEdit _ => True
  | .fork20 fk => FieldOk fk.count ∧ FieldOk (zz fk.residue) ∧ FieldOk fk.codeSum
  | .passivityStep d => FieldOk (zz d)
  | .latchBrake e => FieldOk e
  | .excise s => FieldOk s
  | .walCommit t => FieldOk t
  | .anchorPublish ep t => FieldOk ep ∧ FieldOk t

/-- **Per-event byte bound.** Every event whose fields fit 70 bits encodes in
    at most 32 bytes. -/
theorem encodeEvent_length_le (e : V4Event) (h : Fits e) : (encodeEvent e).length ≤ 32 := by
  cases e with
  | enroll r =>
    simp only [Fits] at h
    have a := encNat_length_le _ h.1
    have b := encNat_length_le _ h.2.1
    have c := encNat_length_le _ h.2.2
    simp only [encodeEvent, encInt, List.length_cons, List.length_append]
    omega
  | installRobe rb =>
    simp only [Fits] at h
    have a := encNat_length_le _ h.1
    have b := encNat_length_le _ h.2
    simp only [encodeEvent, List.length_cons, List.length_append]
    omega
  | boundaryEdit g => simp [encodeEvent]
  | fork20 fk =>
    simp only [Fits] at h
    have a := encNat_length_le _ h.1
    have b := encNat_length_le _ h.2.1
    have c := encNat_length_le _ h.2.2
    simp only [encodeEvent, encInt, List.length_cons, List.length_append]
    omega
  | passivityStep d =>
    simp only [Fits] at h
    have a := encNat_length_le _ h
    simp only [encodeEvent, encInt, List.length_cons]
    omega
  | latchBrake n =>
    simp only [Fits] at h
    have a := encNat_length_le _ h
    simp only [encodeEvent, List.length_cons]
    omega
  | excise n =>
    simp only [Fits] at h
    have a := encNat_length_le _ h
    simp only [encodeEvent, List.length_cons]
    omega
  | walCommit n =>
    simp only [Fits] at h
    have a := encNat_length_le _ h
    simp only [encodeEvent, List.length_cons]
    omega
  | anchorPublish ep t =>
    simp only [Fits] at h
    have a := encNat_length_le _ h.1
    have b := encNat_length_le _ h.2
    simp only [encodeEvent, List.length_cons, List.length_append]
    omega

theorem encNat_small (n : Nat) (h : n < 128) : encNat n = [n] := by
  simp [encNat, encNatF, h]

/-- **Wire record bound.** A length-framed record (varint length + canonical
    event + 16-byte state digest) of any fitting event is at most 49 bytes,
    far inside the 256-byte budget. -/
theorem wire_record_bytes_le (e : V4Event) (h : Fits e) :
    (encNat (encodeEvent e).length ++ encodeEvent e).length + 16 ≤ 49 := by
  have hl := encodeEvent_length_le e h
  rw [encNat_small _ (by omega)]
  simp only [List.length_append, List.length_cons, List.length_nil]
  omega

/-! ## Part B — Generic anchored witness calculus -/

/-- One wire record: the canonical event bytes and the digest of the post-state
    the runtime claims to hold. -/
structure WireRec (D : Type) where
  bytes : List Nat
  post  : D
  deriving DecidableEq

/-- An external Wall-F3 anchor: the number of events committed and the
    hash-chain tip over their canonical bytes. -/
structure Anchor (C : Type) where
  count : Nat
  tip   : C
  deriving DecidableEq

section Anchored

variable {S E D C : Type}
variable (step : S → E → S) (dig : S → D) (dec : List Nat → Option E)
  (H : C → List Nat → C) (enc : E → List Nat)

/-- Abstract spec checkpoints (post-state of every prefix). -/
def specStates : S → List E → List S
  | _, [] => []
  | s, e :: es => step s e :: specStates (step s e) es

/-- Hash-chained event log tip. -/
def chainTip (c : C) (xs : List (List Nat)) : C := xs.foldl H c

/-- The anchor an honest publisher writes for an event list. -/
def anchorOf (c : C) (es : List E) : Anchor C := ⟨es.length, chainTip H c (es.map enc)⟩

/-- The honest witness emitter. -/
def honest : S → List E → List (WireRec D)
  | _, [] => []
  | s, e :: es => ⟨enc e, dig (step s e)⟩ :: honest (step s e) es

/-- Chunk runner: canonical decode, abstract replay, digest comparison, chain update. -/
def runA [DecidableEq D] : S → C → List (WireRec D) → Option (S × C)
  | s, c, [] => some (s, c)
  | s, c, r :: rs =>
    match dec r.bytes with
    | none => none
    | some e => if dig (step s e) = r.post then runA (step s e) (H c r.bytes) rs else none

/-- **The anchored checker.** Accept iff the runner succeeds AND the record count
    and final chain tip equal the external Wall-F3 anchor. -/
def checkA [DecidableEq D] [DecidableEq C] (s : S) (c : C) (anc : Anchor C) (rs : List (WireRec D)) : Bool :=
  match runA step dig dec H s c rs with
  | some (_, c') => decide (rs.length = anc.count) && decide (c' = anc.tip)
  | none => false

/-- The unanchored checker (C06's `checkW` with canonical bytes, no anchor). -/
def checkU [DecidableEq D] (s : S) (c : C) (rs : List (WireRec D)) : Bool :=
  (runA step dig dec H s c rs).isSome

private theorem map_cancel {X Y : Type} (f : X → Y) (hf : ∀ a b, f a = f b → a = b) :
    ∀ l₁ l₂ : List X, l₁.map f = l₂.map f → l₁ = l₂
  | [], [], _ => rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | a :: l₁, b :: l₂, h => by
    simp only [List.map_cons, List.cons.injEq] at h
    rw [hf a b h.1, map_cancel f hf l₁ l₂ h.2]

/-- A canonical decoder forces an injective encoder. -/
theorem enc_injective_of_canonical (hcanon : ∀ bs e, dec bs = some e ↔ bs = enc e) :
    ∀ e₁ e₂, enc e₁ = enc e₂ → e₁ = e₂ := by
  intro e₁ e₂ h
  have a := (hcanon (enc e₁) e₁).mpr rfl
  have b := (hcanon (enc e₁) e₂).mpr h
  rw [a] at b
  exact Option.some.inj b

/-- Trace-pinned chain-hash collision between two concrete byte logs `(c, xs)` and `(d, ys)`:
    at some step index `k`, the exact running chain states and frame bytes differ yet compress
    to the same hash value (zero global injectivity hypothesis, zero Pigeonhole collapse). -/
def TraceChainCollision {C : Type} (H : C → List Nat → C)
    (c d : C) (xs ys : List (List Nat)) : Prop :=
  ∃ (k : Nat) (x₁ x₂ : List Nat),
    xs[k]? = some x₁ ∧ ys[k]? = some x₂ ∧
    (chainTip H c (xs.take k) ≠ chainTip H d (ys.take k) ∨ x₁ ≠ x₂) ∧
    H (chainTip H c (xs.take k)) x₁ = H (chainTip H d (ys.take k)) x₂

/-- Trace-pinned state-digest collision between two concrete checkpoint lists `l₁` and `l₂`:
    at some checkpoint index `k`, `l₁[k]? = some a` and `l₂[k]? = some b` differ (`a ≠ b`)
    yet hash to the same digest `dig a = dig b`. -/
def TraceDigestCollision {S D : Type} (dig : S → D) (l₁ l₂ : List S) : Prop :=
  ∃ (k : Nat) (a b : S), l₁[k]? = some a ∧ l₂[k]? = some b ∧ a ≠ b ∧ dig a = dig b

/-- Trace-pinned list-map collision extraction (no global injectivity hypothesis!):
    equal mapped lists force list equality OR exhibit a step-pinned colliding pair in `(l₁, l₂)`. -/
theorem map_eq_or_collision {α β : Type} [DecidableEq α] (f : α → β) :
    ∀ (l₁ l₂ : List α), l₁.map f = l₂.map f →
      l₁ = l₂ ∨ TraceDigestCollision f l₁ l₂
  | [], [], _ => Or.inl rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | a :: l₁, b :: l₂, h => by
    simp only [List.map_cons, List.cons.injEq] at h
    by_cases hab : a = b
    · subst hab
      rcases map_eq_or_collision f l₁ l₂ h.2 with htl | ⟨k, x, y, hx, hy, hne, hfeq⟩
      · exact Or.inl (by rw [htl])
      · exact Or.inr ⟨k + 1, x, y, hx, hy, hne, hfeq⟩
    · exact Or.inr ⟨0, a, b, rfl, rfl, hab, h.1⟩

/-- Trace-pinned chain-tip collision extraction (no global `H`-injectivity hypothesis!):
    equal tips of equal-length logs either force equal initial states and equal logs,
    OR exhibit a step-pinned compression collision along `(c, xs)` vs `(d, ys)`. -/
theorem chainTip_eq_or_collision [DecidableEq C] :
    ∀ (xs ys : List (List Nat)) (c d : C), xs.length = ys.length →
      chainTip H c xs = chainTip H d ys →
      (c = d ∧ xs = ys) ∨ TraceChainCollision H c d xs ys
  | [], [], _, _, _, h => Or.inl ⟨h, rfl⟩
  | [], _ :: _, _, _, hl, _ => by simp at hl
  | _ :: _, [], _, _, hl, _ => by simp at hl
  | x :: xs, y :: ys, c, d, hl, h => by
    have hl' : xs.length = ys.length := by simpa using hl
    rcases chainTip_eq_or_collision xs ys (H c x) (H d y) hl' h with
      ⟨h₁, h₂⟩ | ⟨k, x₁, x₂, hx₁, hx₂, hne, heq⟩
    · by_cases hcd : c = d
      · by_cases hxy : x = y
        · exact Or.inl ⟨hcd, by rw [hxy, h₂]⟩
        · exact Or.inr ⟨0, x, y, rfl, rfl, Or.inr hxy, h₁⟩
      · exact Or.inr ⟨0, x, y, rfl, rfl, Or.inl hcd, h₁⟩
    · exact Or.inr ⟨k + 1, x₁, x₂, hx₁, hx₂, hne, heq⟩

/-- Every spec checkpoint is the fold of an exact nonempty prefix `es.take k`. -/
theorem specStates_take_mem : ∀ (s : S) (es : List E) (x : S), x ∈ specStates step s es →
    ∃ k, 0 < k ∧ k ≤ es.length ∧ x = (es.take k).foldl step s
  | _, [], _, hx => by simp [specStates] at hx
  | s, e :: es, x, hx => by
    simp only [specStates, List.mem_cons] at hx
    rcases hx with h | h
    · exact ⟨1, by omega, by simp, by simp [h]⟩
    · obtain ⟨k, hk0, hkl, hx⟩ := specStates_take_mem (step s e) es x h
      exact ⟨k + 1, by omega, by simp; omega, by simp [hx]⟩

/-- Exact runner characterisation. -/
theorem runA_iff [DecidableEq D] (hcanon : ∀ bs e, dec bs = some e ↔ bs = enc e) :
    ∀ (s : S) (c : C) (rs : List (WireRec D)) (s' : S) (c' : C),
      runA step dig dec H s c rs = some (s', c') ↔
        ∃ es : List E, rs.map (·.bytes) = es.map enc ∧
          rs.map (·.post) = (specStates step s es).map dig ∧
          s' = es.foldl step s ∧ c' = chainTip H c (es.map enc)
  | s, c, [], s', c' => by
    constructor
    · intro h
      simp only [runA, Option.some.injEq, Prod.mk.injEq] at h
      exact ⟨[], rfl, rfl, h.1.symm, h.2.symm⟩
    · rintro ⟨es, h₁, h₂, h₃, h₄⟩
      cases es with
      | nil =>
        rw [h₃, h₄]
        rfl
      | cons e es => simp at h₁
  | s, c, r :: rs, s', c' => by
    constructor
    · intro h
      cases hd : dec r.bytes with
      | none => simp [runA, hd] at h
      | some e =>
        by_cases hp : dig (step s e) = r.post
        · have h' : runA step dig dec H (step s e) (H c r.bytes) rs = some (s', c') := by
            simpa [runA, hd, hp] using h
          obtain ⟨es, h₁, h₂, h₃, h₄⟩ := (runA_iff hcanon (step s e) (H c r.bytes) rs s' c').mp h'
          have hb : r.bytes = enc e := (hcanon _ _).mp hd
          refine ⟨e :: es, ?_, ?_, h₃, ?_⟩
          · simp only [List.map_cons, hb, h₁]
          · simp only [List.map_cons, specStates, hp, h₂]
          · rw [h₄, hb]
            rfl
        · simp [runA, hd, hp] at h
    · rintro ⟨es, h₁, h₂, h₃, h₄⟩
      cases es with
      | nil => simp at h₁
      | cons e es =>
        simp only [List.map_cons, List.cons.injEq, specStates] at h₁ h₂
        have hd : dec r.bytes = some e := (hcanon _ _).mpr h₁.1
        have hp : dig (step s e) = r.post := h₂.1.symm
        have ih := (runA_iff hcanon (step s e) (H c r.bytes) rs s' c').mpr
          ⟨es, h₁.2, h₂.2, h₃, by rw [h₄, h₁.1]; rfl⟩
        simpa [runA, hd, hp] using ih

/-- **Exact acceptance characterisation** (anchored generalisation of C06 `checkW_iff`). -/
theorem checkA_iff [DecidableEq D] [DecidableEq C] (hcanon : ∀ bs e, dec bs = some e ↔ bs = enc e)
    (s : S) (c : C) (anc : Anchor C) (rs : List (WireRec D)) :
    checkA step dig dec H s c anc rs = true ↔
      ∃ es : List E, rs.map (·.bytes) = es.map enc ∧
        rs.map (·.post) = (specStates step s es).map dig ∧
        es.length = anc.count ∧ chainTip H c (es.map enc) = anc.tip := by
  unfold checkA
  cases hr : runA step dig dec H s c rs with
  | none =>
    simp only [Bool.false_eq_true, false_iff, not_exists, not_and]
    intro es h₁ h₂ _ _
    have h := (runA_iff step dig dec H enc hcanon s c rs _ _).mpr ⟨es, h₁, h₂, rfl, rfl⟩
    rw [hr] at h
    simp at h
  | some p =>
    obtain ⟨s', c'⟩ := p
    obtain ⟨es, h₁, h₂, _, h₄⟩ := (runA_iff step dig dec H enc hcanon s c rs s' c').mp hr
    have hl : rs.length = es.length := by
      have := congrArg List.length h₁
      simpa using this
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨ha, hb⟩
      exact ⟨es, h₁, h₂, by rw [← hl]; exact ha, by rw [← h₄]; exact hb⟩
    · rintro ⟨es', h₁', h₂', h₃', h₄'⟩
      have h := (runA_iff step dig dec H enc hcanon s c rs _ _).mpr ⟨es', h₁', h₂', rfl, rfl⟩
      rw [hr] at h
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      have hl' : rs.length = es'.length := by
        have := congrArg List.length h₁'
        simpa using this
      exact ⟨by rw [hl']; exact h₃', by rw [h.2]; exact h₄'⟩

theorem eq_honest_iff : ∀ (s : S) (es : List E) (rs : List (WireRec D)),
    rs = honest step dig enc s es ↔
      rs.map (·.bytes) = es.map enc ∧ rs.map (·.post) = (specStates step s es).map dig
  | s, [], rs => by cases rs <;> simp [honest, specStates]
  | s, e :: es, [] => by simp [honest]
  | s, e :: es, r :: rs => by
    have ih := eq_honest_iff (step s e) es rs
    obtain ⟨b, p⟩ := r
    simp only [honest, specStates, List.map_cons, List.cons.injEq, WireRec.mk.injEq, ih]
    constructor
    · rintro ⟨⟨h₁, h₂⟩, h₃, h₄⟩
      exact ⟨⟨h₁, h₃⟩, h₂, h₄⟩
    · rintro ⟨⟨h₁, h₃⟩, h₂, h₄⟩
      exact ⟨⟨h₁, h₂⟩, h₃, h₄⟩

/-- **Accepted logs are EXACTLY honest logs of their anchor.** No collision
    assumption is needed for this characterisation. -/
theorem checkA_iff_honest [DecidableEq D] [DecidableEq C]
    (hcanon : ∀ bs e, dec bs = some e ↔ bs = enc e)
    (s : S) (c : C) (anc : Anchor C) (rs : List (WireRec D)) :
    checkA step dig dec H s c anc rs = true ↔
      ∃ es : List E, rs = honest step dig enc s es ∧ anc = anchorOf H enc c es := by
  rw [checkA_iff step dig dec H enc hcanon s c anc rs]
  constructor
  · rintro ⟨es, h₁, h₂, h₃, h₄⟩
    refine ⟨es, (eq_honest_iff step dig enc s es rs).mpr ⟨h₁, h₂⟩, ?_⟩
    cases anc with
    | mk n t =>
      simp only [anchorOf, Anchor.mk.injEq]
      exact ⟨h₃.symm, h₄.symm⟩
  · rintro ⟨es, h₁, h₂⟩
    obtain ⟨a, b⟩ := (eq_honest_iff step dig enc s es rs).mp h₁
    subst h₂
    exact ⟨es, a, b, rfl, rfl⟩

/-- **Completeness.** Every honest log is accepted against its own anchor. -/
theorem honest_accepted [DecidableEq D] [DecidableEq C] (hcanon : ∀ bs e, dec bs = some e ↔ bs = enc e)
    (s : S) (c : C) (es : List E) :
    checkA step dig dec H s c (anchorOf H enc c es) (honest step dig enc s es) = true :=
  (checkA_iff_honest step dig dec H enc hcanon s c _ _).mpr ⟨es, rfl, rfl⟩

theorem honest_take : ∀ (s : S) (es : List E) (k : Nat),
    (honest step dig enc s es).take k = honest step dig enc s (es.take k)
  | _, [], k => by simp [honest]
  | _, _ :: _, 0 => by simp [honest]
  | s, e :: es, k + 1 => by
    simp only [honest, List.take_succ_cons]
    rw [honest_take (step s e) es k]

/-- **Prefix completeness.** If a log is accepted, every prefix of it is accepted
    against the historical anchor of the same event prefix, so a verifier may
    release at any intermediate Wall-F3 checkpoint. -/
theorem prefix_accepted [DecidableEq D] [DecidableEq C] (hcanon : ∀ bs e, dec bs = some e ↔ bs = enc e)
    (s : S) (c : C) (anc : Anchor C) (rs : List (WireRec D))
    (hacc : checkA step dig dec H s c anc rs = true) (k : Nat) :
    ∃ es : List E, anc = anchorOf H enc c es ∧
      checkA step dig dec H s c (anchorOf H enc c (es.take k)) (rs.take k) = true := by
  obtain ⟨es, h₁, h₂⟩ := (checkA_iff_honest step dig dec H enc hcanon s c anc rs).mp hacc
  refine ⟨es, h₂, ?_⟩
  rw [h₁, honest_take step dig enc s es k]
  exact honest_accepted step dig dec H enc hcanon s c (es.take k)

theorem runA_append [DecidableEq D] : ∀ (s : S) (c : C) (r₁ r₂ : List (WireRec D)),
    runA step dig dec H s c (r₁ ++ r₂) =
      (runA step dig dec H s c r₁).bind (fun p => runA step dig dec H p.1 p.2 r₂)
  | s, c, [], r₂ => by simp [runA]
  | s, c, r :: r₁, r₂ => by
    cases hd : dec r.bytes with
    | none => simp [runA, hd]
    | some e =>
      by_cases hp : dig (step s e) = r.post
      · simp only [List.cons_append, runA, hd, hp, ↓reduceIte]
        exact runA_append (step s e) (H c r.bytes) r₁ r₂
      · simp [runA, hd, hp]

/-- **Chunk stitching (soundness).** A chunk certified from `(s, c)` that ends in
    boundary `(s₁, a₁.tip)`, followed by a chunk certified from that boundary,
    is one certified log against the cumulative anchor. -/
theorem stitch_sound [DecidableEq D] [DecidableEq C] (s s₁ : S) (c : C) (r₁ r₂ : List (WireRec D))
    (a₁ a₂ : Anchor C)
    (h₁ : checkA step dig dec H s c a₁ r₁ = true)
    (hb : runA step dig dec H s c r₁ = some (s₁, a₁.tip))
    (h₂ : checkA step dig dec H s₁ a₁.tip a₂ r₂ = true) :
    checkA step dig dec H s c ⟨a₁.count + a₂.count, a₂.tip⟩ (r₁ ++ r₂) = true := by
  unfold checkA at h₁ h₂ ⊢
  rw [hb] at h₁
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h₁
  rw [runA_append, hb]
  cases hr : runA step dig dec H s₁ a₁.tip r₂ with
  | none =>
    rw [hr] at h₂
    simp at h₂
  | some p =>
    obtain ⟨s₂, c₂⟩ := p
    rw [hr] at h₂
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h₂
    simp only [Option.bind, hr, Bool.and_eq_true, decide_eq_true_eq, List.length_append]
    exact ⟨by rw [h₁.1, h₂.1], h₂.2⟩

/-- **Chunk stitching (completeness).** An accepted log splits at ANY boundary
    into two independently checkable chunks: the prefix against its own
    `(length, tip)` and the suffix from the reported boundary state. -/
theorem stitch_complete [DecidableEq D] [DecidableEq C] (s : S) (c : C) (anc : Anchor C)
    (r₁ r₂ : List (WireRec D)) (h : checkA step dig dec H s c anc (r₁ ++ r₂) = true) :
    ∃ s₁ c₁, runA step dig dec H s c r₁ = some (s₁, c₁) ∧
      checkA step dig dec H s c ⟨r₁.length, c₁⟩ r₁ = true ∧
      checkA step dig dec H s₁ c₁ ⟨r₂.length, anc.tip⟩ r₂ = true := by
  unfold checkA at h
  rw [runA_append] at h
  cases h₁ : runA step dig dec H s c r₁ with
  | none =>
    rw [h₁] at h
    simp at h
  | some p =>
    obtain ⟨s₁, c₁⟩ := p
    rw [h₁] at h
    cases h₂ : runA step dig dec H s₁ c₁ r₂ with
    | none =>
      simp only [Option.bind, h₂] at h
      simp at h
    | some q =>
      obtain ⟨s₂, c₂⟩ := q
      simp only [Option.bind, h₂, Bool.and_eq_true, decide_eq_true_eq] at h
      refine ⟨s₁, c₁, rfl, ?_, ?_⟩
      · unfold checkA
        rw [h₁]
        simp
      · unfold checkA
        rw [h₂]
        simp [h.2]

theorem accepted_count [DecidableEq D] [DecidableEq C] (s : S) (c : C) (anc : Anchor C)
    (rs : List (WireRec D)) (h : checkA step dig dec H s c anc rs = true) : rs.length = anc.count := by
  unfold checkA at h
  cases hr : runA step dig dec H s c rs with
  | none =>
    rw [hr] at h
    simp at h
  | some p =>
    obtain ⟨s', c'⟩ := p
    rw [hr] at h
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    exact h.1

/-- Anchoring only strengthens: anchored acceptance implies unanchored acceptance. -/
theorem checkA_implies_checkU [DecidableEq D] [DecidableEq C] (s : S) (c : C) (anc : Anchor C)
    (rs : List (WireRec D)) (h : checkA step dig dec H s c anc rs = true) :
    checkU step dig dec H s c rs = true := by
  unfold checkA at h
  unfold checkU
  cases hr : runA step dig dec H s c rs with
  | none =>
    rw [hr] at h
    simp at h
  | some p => rfl

/-- **T3 (count).** A log whose record count differs from the anchor is rejected,
    with no assumption on digest or hash. -/
theorem count_mismatch_rejected [DecidableEq D] [DecidableEq C] (s : S) (c : C) (anc : Anchor C)
    (rs : List (WireRec D)) (h : rs.length ≠ anc.count) :
    checkA step dig dec H s c anc rs = false := by
  cases hc : checkA step dig dec H s c anc rs with
  | false => rfl
  | true => exact absurd (accepted_count step dig dec H s c anc rs hc) h

/-- **T3 (truncation / rollback).** A log accepted against a stale anchor of a
    strict prefix `auth.take k` is rejected against the latest anchor. -/
theorem rollback_rejected [DecidableEq D] [DecidableEq C] (s : S) (c : C) (auth : List E) (k : Nat)
    (rs : List (WireRec D)) (hk : k < auth.length)
    (hold : checkA step dig dec H s c (anchorOf H enc c (auth.take k)) rs = true) :
    checkA step dig dec H s c (anchorOf H enc c auth) rs = false := by
  apply count_mismatch_rejected
  have h := accepted_count step dig dec H s c _ rs hold
  simp only [anchorOf, List.length_take] at h ⊢
  omega

/-- **T2 core (trace-pinned collision extraction).** Under a canonical decoder and ANY
    chain step `H` (including fixed-width SHA-256 — ZERO global injectivity hypothesis!), an
    accepted log either IS the honest log of the authentic anchored events OR exhibits a
    trace-pinned chain-hash collision along `auth.map enc` vs `rs.map (·.bytes)`. -/
theorem anchored_log_eq [DecidableEq D] [DecidableEq C]
    (hcanon : ∀ bs e, dec bs = some e ↔ bs = enc e)
    (s : S) (c : C) (auth : List E) (rs : List (WireRec D))
    (hacc : checkA step dig dec H s c (anchorOf H enc c auth) rs = true) :
    rs = honest step dig enc s auth ∨
      TraceChainCollision H c c (auth.map enc) (rs.map (·.bytes)) := by
  obtain ⟨es, h₁, h₂⟩ := (checkA_iff_honest step dig dec H enc hcanon s c _ rs).mp hacc
  have hbytes : rs.map (·.bytes) = es.map enc := ((eq_honest_iff step dig enc s es rs).mp h₁).1
  have hcount : (auth.map enc).length = (es.map enc).length := by
    have := congrArg Anchor.count h₂
    simpa [anchorOf] using this
  have htip : chainTip H c (auth.map enc) = chainTip H c (es.map enc) := congrArg Anchor.tip h₂
  rcases chainTip_eq_or_collision H (auth.map enc) (es.map enc) c c hcount htip with ⟨_, hm⟩ | hcol
  · have he : auth = es := map_cancel enc (enc_injective_of_canonical dec enc hcanon) _ _ hm
    exact Or.inl (by rw [he]; exact h₁)
  · exact Or.inr (hbytes.symm ▸ hcol)

/-- **Anchored refinement (trace-pinned collision extraction).** For ANY state digest `dig`
    and ANY chain step `H` (ZERO global injectivity hypotheses!): if the runtime self-digests
    its checkpoints `xs` and the anchored checker accepts, then EITHER the delivered log is
    honest AND every checkpoint equals the abstract spec state, OR a step-pinned collision in
    `H` (along `auth.map enc` vs `rs.map (·.bytes)`) or `dig` (along `xs` vs `specStates`)
    is constructively extracted. -/
theorem anchored_refines [DecidableEq S] [DecidableEq D] [DecidableEq C]
    (hcanon : ∀ bs e, dec bs = some e ↔ bs = enc e)
    (s : S) (c : C) (auth : List E) (rs : List (WireRec D)) (xs : List S)
    (hhonest : rs.map (·.post) = xs.map dig)
    (hacc : checkA step dig dec H s c (anchorOf H enc c auth) rs = true) :
    (rs = honest step dig enc s auth ∧ xs = specStates step s auth) ∨
      TraceChainCollision H c c (auth.map enc) (rs.map (·.bytes)) ∨
      TraceDigestCollision dig xs (specStates step s auth) := by
  rcases anchored_log_eq step dig dec H enc hcanon s c auth rs hacc with h₁ | hcolH
  · have h₃ := ((eq_honest_iff step dig enc s auth rs).mp h₁).2
    rw [hhonest] at h₃
    rcases map_eq_or_collision dig xs (specStates step s auth) h₃ with hxs | hcolD
    · exact Or.inl ⟨h₁, hxs⟩
    · exact Or.inr (Or.inr hcolD)
  · exact Or.inr (Or.inl hcolH)

/-- **T2 (event substitution, trace-pinned collision extraction).** Any different event list
    is either rejected against the authentic anchor OR yields a trace-pinned chain collision
    along `auth.map enc` vs `es'.map enc`. -/
theorem substitution_rejected [DecidableEq D] [DecidableEq C]
    (hcanon : ∀ bs e, dec bs = some e ↔ bs = enc e)
    (s : S) (c : C) (auth es' : List E) (hne : es' ≠ auth) :
    checkA step dig dec H s c (anchorOf H enc c auth) (honest step dig enc s es') = false ∨
      TraceChainCollision H c c (auth.map enc) (es'.map enc) := by
  cases h : checkA step dig dec H s c (anchorOf H enc c auth) (honest step dig enc s es') with
  | false => exact Or.inl rfl
  | true =>
    have e₁ := ((eq_honest_iff step dig enc s es' (honest step dig enc s es')).mp rfl).1
    rcases anchored_log_eq step dig dec H enc hcanon s c auth _ h with heq | hcolH
    · exfalso
      have e₂ := ((eq_honest_iff step dig enc s auth (honest step dig enc s auth)).mp rfl).1
      have hb : es'.map enc = auth.map enc := by rw [← e₁, ← e₂, heq]
      exact hne (map_cancel enc (enc_injective_of_canonical dec enc hcanon) _ _ hb)
    · exact Or.inr (e₁ ▸ hcolH)

/-- **T1 (state mutation, trace-pinned collision extraction).** If the runtime's self-digested
    checkpoints differ from the authentic spec checkpoints anywhere, the log is either rejected
    OR yields a trace-pinned collision in `H` or `dig`. -/
theorem mutation_rejected [DecidableEq S] [DecidableEq D] [DecidableEq C]
    (hcanon : ∀ bs e, dec bs = some e ↔ bs = enc e)
    (s : S) (c : C) (auth : List E) (rs : List (WireRec D)) (xs : List S)
    (hhonest : rs.map (·.post) = xs.map dig) (hmut : xs ≠ specStates step s auth) :
    checkA step dig dec H s c (anchorOf H enc c auth) rs = false ∨
      TraceChainCollision H c c (auth.map enc) (rs.map (·.bytes)) ∨
      TraceDigestCollision dig xs (specStates step s auth) := by
  cases h : checkA step dig dec H s c (anchorOf H enc c auth) rs with
  | false => exact Or.inl rfl
  | true =>
    rcases anchored_refines step dig dec H enc hcanon s c auth rs xs hhonest h with ⟨_, heq⟩ | hcol
    · exact absurd heq hmut
    · exact Or.inr hcol

end Anchored

/-! ## Part C — Instantiation on the full 9-transition `v4HotStep` -/

/-- **HEADLINE (V5-M33): anchored ExecWitness master soundness over all 9
    `JubileeV4Capstone` transitions (Trace-Pinned Collision Extraction).**
    For ANY state digest `dig` and ANY chain step `H` (including fixed-width SHA-256 —
    ZERO global injectivity hypotheses!): if the runtime self-digests its checkpoints `xs`
    and the anchored checker accepts its wire log against the Wall-F3 anchor of `auth`, then
    EITHER:
      (T2) the wire log is, record for record, the honest log of `auth`;
      (T1) every runtime checkpoint is the V4 spec state of the authentic prefix;
      and at EVERY checkpoint, for the exact prefix `auth.take k`, `V4Rep`, `Hot == Cold`,
      65,536-leaf ceiling, tank bound, and tombstone invariants hold;
    OR a trace-pinned colliding pair in `TraceChainCollision` or `TraceDigestCollision` is produced! -/
theorem m33_master_soundness {D C : Type} [DecidableEq D] [DecidableEq C]
    (dig : V4HotState → D) (H : C → List Nat → C)
    (c₀ : C) (auth : List V4Event) (rs : List (WireRec D)) (xs : List V4HotState)
    (hhonest : rs.map (·.post) = xs.map dig)
    (hacc : checkA v4HotStep dig decodeEvent H v4HotInit c₀
      (anchorOf H encodeEvent c₀ auth) rs = true) :
    (rs = honest v4HotStep dig encodeEvent v4HotInit auth ∧
     xs = specStates v4HotStep v4HotInit auth ∧
     ∀ x ∈ xs, ∃ k, 0 < k ∧ k ≤ auth.length ∧
       x = (auth.take k).foldl v4HotStep v4HotInit ∧
       V4Rep x ((auth.take k).foldl v4ColdStep v4ColdInit) ∧
       (∀ q, observeV4 x q = referenceV4 ((auth.take k).foldl v4ColdStep v4ColdInit) q) ∧
       x.liveSkills.length ≤ v4MaxLeaves ∧
       x.tank.balance ≤ x.tank.capacity ∧
       (∀ r ∈ x.liveSkills, r.sid ∉ x.tombstones) ∧
       (∀ rb ∈ x.liveRobes, rb.sid ∉ x.tombstones)) ∨
    TraceChainCollision H c₀ c₀ (auth.map encodeEvent) (rs.map (·.bytes)) ∨
    TraceDigestCollision dig xs (specStates v4HotStep v4HotInit auth) := by
  rcases anchored_refines v4HotStep dig decodeEvent H encodeEvent decodeEvent_iff
    v4HotInit c₀ auth rs xs hhonest hacc with ⟨h₁, h₂⟩ | hcol
  · left
    refine ⟨h₁, h₂, ?_⟩
    intro x hx
    rw [h₂] at hx
    obtain ⟨k, hk0, hkl, hxk⟩ := specStates_take_mem v4HotStep v4HotInit auth x hx
    have hcap := jubilee_v4_master_reachable_capstone
      (runs_of_det_trace v4HotStep v4ColdStep v4HotInit v4ColdInit (auth.take k))
    rw [← hxk] at hcap
    exact ⟨k, hk0, hkl, hxk, hcap.1, hcap.2.1, hcap.2.2.1, hcap.2.2.2.1, hcap.2.2.2.2.1, hcap.2.2.2.2.2⟩
  · exact Or.inr hcol

/-- V4 T2 (trace-pinned collision extraction): event substitution is rejected or yields a trace-pinned chain collision. -/
theorem m33_event_substitution_rejected {D C : Type} [DecidableEq D] [DecidableEq C]
    (dig : V4HotState → D) (H : C → List Nat → C)
    (c₀ : C) (auth es' : List V4Event) (hne : es' ≠ auth) :
    checkA v4HotStep dig decodeEvent H v4HotInit c₀ (anchorOf H encodeEvent c₀ auth)
      (honest v4HotStep dig encodeEvent v4HotInit es') = false ∨
      TraceChainCollision H c₀ c₀ (auth.map encodeEvent) (es'.map encodeEvent) :=
  substitution_rejected v4HotStep dig decodeEvent H encodeEvent decodeEvent_iff v4HotInit c₀ auth es' hne

/-- V4 T1 (trace-pinned collision extraction): state mutation is rejected or yields a trace-pinned collision. -/
theorem m33_state_mutation_rejected {D C : Type} [DecidableEq D] [DecidableEq C]
    (dig : V4HotState → D) (H : C → List Nat → C)
    (c₀ : C) (auth : List V4Event) (rs : List (WireRec D)) (xs : List V4HotState)
    (hhonest : rs.map (·.post) = xs.map dig) (hmut : xs ≠ specStates v4HotStep v4HotInit auth) :
    checkA v4HotStep dig decodeEvent H v4HotInit c₀ (anchorOf H encodeEvent c₀ auth) rs = false ∨
      TraceChainCollision H c₀ c₀ (auth.map encodeEvent) (rs.map (·.bytes)) ∨
      TraceDigestCollision dig xs (specStates v4HotStep v4HotInit auth) :=
  mutation_rejected v4HotStep dig decodeEvent H encodeEvent decodeEvent_iff v4HotInit c₀ auth rs xs
    hhonest hmut

/-- V4 T3: rollback to any strictly earlier Wall-F3 anchor is rejected against the latest. -/
theorem m33_truncation_rollback_rejected {D C : Type} [DecidableEq D] [DecidableEq C]
    (dig : V4HotState → D) (H : C → List Nat → C) (c₀ : C) (auth : List V4Event) (k : Nat)
    (rs : List (WireRec D)) (hk : k < auth.length)
    (hold : checkA v4HotStep dig decodeEvent H v4HotInit c₀ (anchorOf H encodeEvent c₀ (auth.take k)) rs = true) :
    checkA v4HotStep dig decodeEvent H v4HotInit c₀ (anchorOf H encodeEvent c₀ auth) rs = false :=
  rollback_rejected v4HotStep dig decodeEvent H encodeEvent v4HotInit c₀ auth k rs hk hold

/-! ## Part D — Realizability witness, compact digests and sharpness countermodels -/

/-- Exact-mode chain step: the chain value is the reversed byte log (trivially injective). -/
def exactH (c : List (List Nat)) (x : List Nat) : List (List Nat) := x :: c

theorem exactH_inj : ∀ c₁ x₁ c₂ x₂, exactH c₁ x₁ = exactH c₂ x₂ → c₁ = c₂ ∧ x₁ = x₂ := by
  intro c₁ x₁ c₂ x₂ h
  simp only [exactH, List.cons.injEq] at h
  exact ⟨h.2, h.1⟩

def q0 : V4Query := { inputTag := 6, routeSid := some 17, initBit := false }

/-- The capstone's own 11-event witness trace; it covers all 9 transition tags. -/
def demoAuth : List V4Event := witnessTraceExcisedAndVetoed

def demoStates : List V4HotState := specStates v4HotStep v4HotInit demoAuth

def exactRecs : List (WireRec V4HotState) := honest v4HotStep id encodeEvent v4HotInit demoAuth

def exactAnchor : Anchor (List (List Nat)) := anchorOf exactH encodeEvent [] demoAuth

def tagOf : V4Event → Nat
  | .enroll _ => 0
  | .installRobe _ => 1
  | .boundaryEdit _ => 2
  | .fork20 _ => 3
  | .passivityStep _ => 4
  | .latchBrake _ => 5
  | .excise _ => 6
  | .walCommit _ => 7
  | .anchorPublish _ _ => 8

def pinTags : List Nat := [0, 1, 2, 3, 4, 5, 7, 8, 6, 0, 0]

def pinByteLens : List Nat := [6, 3, 3, 5, 2, 2, 3, 4, 2, 7, 5]

def pinVerdicts : List V4Verdict :=
  [ .serve 42 6 false 0 16, .serve 42 3 false 0 16, .serve 42 3 true 0 16, .serve 42 3 true 3 16,
    .serve 42 3 true 3 12, .serve 42 3 true 3 12, .serve 42 3 true 3 12, .serve 42 3 true 3 12,
    .serve 0 6 true 3 12, .serve 0 6 true 3 12, .deny ]

/-- **Realizability witness (anti-vacuity).** Every hypothesis of
    `m33_master_soundness` holds simultaneously on a concrete non-degenerate
    instance: identity digest (injective), exact chain (injective), an honest
    runtime, and an 11-event wire log covering all 9 tags that the anchored
    checker ACCEPTS; its checkpoints traverse 10 `.serve` verdicts with a live
    robe, a flipped boundary bit, a fork count, a tank debit, a blocked
    resurrection, and end in `.deny`. -/
theorem m33_realizability :
    (∀ a b : V4HotState, id a = id b → a = b) ∧
    (∀ c₁ x₁ c₂ x₂, exactH c₁ x₁ = exactH c₂ x₂ → c₁ = c₂ ∧ x₁ = x₂) ∧
    exactRecs.map (·.post) = demoStates.map id ∧
    checkA v4HotStep id decodeEvent exactH v4HotInit [] exactAnchor exactRecs = true ∧
    demoAuth.map tagOf = pinTags ∧
    demoAuth.map (fun e => (encodeEvent e).length) = pinByteLens ∧
    demoStates.map (observeV4 · q0) = pinVerdicts := by
  refine ⟨fun _ _ h => h, exactH_inj, ?_, ?_, ?_, ?_, ?_⟩ <;> decide

/-- The master theorem fires on the realizable instance (its conclusion is not vacuous). -/
theorem m33_master_applies :
    exactRecs = honest v4HotStep id encodeEvent v4HotInit demoAuth ∧
    demoStates = specStates v4HotStep v4HotInit demoAuth ∧
    ∀ x ∈ demoStates, ∃ k, 0 < k ∧ k ≤ demoAuth.length ∧
      x = (demoAuth.take k).foldl v4HotStep v4HotInit ∧
      V4Rep x ((demoAuth.take k).foldl v4ColdStep v4ColdInit) ∧
      (∀ q, observeV4 x q = referenceV4 ((demoAuth.take k).foldl v4ColdStep v4ColdInit) q) ∧
      x.liveSkills.length ≤ v4MaxLeaves ∧
      x.tank.balance ≤ x.tank.capacity ∧
      (∀ r ∈ x.liveSkills, r.sid ∉ x.tombstones) ∧
      (∀ rb ∈ x.liveRobes, rb.sid ∉ x.tombstones) := by
  obtain ⟨_, hH, hpost, hacc, _⟩ := m33_realizability
  rcases m33_master_soundness id exactH [] demoAuth exactRecs demoStates hpost hacc with hmain | hcolH | hcolD
  · exact hmain
  · obtain ⟨_, x₁, x₂, _, _, hne, heq⟩ := hcolH
    obtain ⟨hc, hx⟩ := hH _ x₁ _ x₂ heq
    exact absurd hc (hne.elim id (fun h => absurd hx h))
  · obtain ⟨_, a, b, _, _, hne, heq⟩ := hcolD
    exact absurd heq hne

/-- **Canonical decoding, concretely.** -/
theorem canonical_decoding_examples :
    decodeEvent [6, 17] = some (.excise 17) ∧
    decodeEvent [6, 145, 0] = none ∧
    decodeEvent [6, 17, 0] = none ∧
    decodeEvent [6] = none ∧
    decodeEvent [9, 0] = none ∧
    decodeEvent [0, 17, 3, 84, 200, 1] = none ∧
    decodeEvent [0, 17, 0, 84, 200, 1] = some (.enroll ⟨17, .content, 42, 100⟩) := by
  decide

/-- Substituted run: `excise 17` replaced by `excise 23`, everything else equal. -/
def substAuth : List V4Event :=
  witnessTraceOpen ++
  [ .excise 23
  , .enroll { sid := 17, lane := .content, weight := 999, shardDigit := 999 }
  , .enroll { sid := 99, lane := .safety, weight := 1, shardDigit := 1 } ]

def substRecs : List (WireRec V4HotState) := honest v4HotStep id encodeEvent v4HotInit substAuth

/-- State-equivalent substitution: `latchBrake 3` → `latchBrake 4` (same post-state). -/
def equivAuth : List V4Event := demoAuth.set 5 (.latchBrake 4)

def equivRecs : List (WireRec V4HotState) := honest v4HotStep id encodeEvent v4HotInit equivAuth

/-- **Sharpness 1 — the anchor is necessary.** The honestly re-digested
    substitution is ACCEPTED by the unanchored checker although it serves
    `serve 1041 …` where the authentic run serves `serve 0 …`; the anchored
    checker REJECTS it. A state-equivalent substitution has identical
    post-digests (invisible to any digest) and is likewise rejected only by the
    anchor. -/
theorem anchor_necessary :
    checkU v4HotStep id decodeEvent exactH v4HotInit [] substRecs = true ∧
    checkA v4HotStep id decodeEvent exactH v4HotInit [] exactAnchor substRecs = false ∧
    substAuth ≠ demoAuth ∧
    (specStates v4HotStep v4HotInit substAuth).map (observeV4 · q0) =
      [ .serve 42 6 false 0 16, .serve 42 3 false 0 16, .serve 42 3 true 0 16, .serve 42 3 true 3 16,
        .serve 42 3 true 3 12, .serve 42 3 true 3 12, .serve 42 3 true 3 12, .serve 42 3 true 3 12,
        .serve 42 3 true 3 12, .serve 1041 3 true 3 12, .deny ] ∧
    equivRecs.map (·.post) = exactRecs.map (·.post) ∧ equivAuth ≠ demoAuth ∧
    checkU v4HotStep id decodeEvent exactH v4HotInit [] equivRecs = true ∧
    checkA v4HotStep id decodeEvent exactH v4HotInit [] exactAnchor equivRecs = false := by
  decide

/-- Length-only chain step: not injective. -/
def weakH (c : Nat) (x : List Nat) : Nat := c + x.length

/-- **Sharpness 2 — chain-hash injectivity is necessary.** With the
    non-injective `weakH` the same substitution is ACCEPTED against the
    authentic anchor. -/
theorem chain_injectivity_necessary :
    ¬ (∀ c₁ x₁ c₂ x₂, weakH c₁ x₁ = weakH c₂ x₂ → c₁ = c₂ ∧ x₁ = x₂) ∧
    checkA v4HotStep id decodeEvent weakH v4HotInit 0 (anchorOf weakH encodeEvent 0 demoAuth) substRecs = true := by
  refine ⟨fun h => ?_, by decide⟩
  have := (h 0 [1] 1 [] rfl).1
  exact absurd this (by decide)

def constDig : V4HotState → Nat := fun _ => 0

/-- **Sharpness 3 — digest injectivity is necessary for T1.** With a constant
    digest, a runtime claiming 11 copies of the initial state (a total state
    mutation) self-digests "honestly" and is ACCEPTED. -/
theorem digest_injectivity_necessary :
    checkA v4HotStep constDig decodeEvent exactH v4HotInit [] exactAnchor
      (honest v4HotStep constDig encodeEvent v4HotInit demoAuth) = true ∧
    (honest v4HotStep constDig encodeEvent v4HotInit demoAuth).map (·.post) =
      (List.replicate 11 v4HotInit).map constDig ∧
    List.replicate 11 v4HotInit ≠ demoStates := by
  decide

/-! ### Compact 61-bit profile (non-cryptographic; concrete evaluation only) -/

def encSkill (r : SkillRec) : List Nat := encNat r.sid ++ (laneCode r.lane :: (encInt r.weight ++ encInt r.shardDigit))

def encRobe (rb : RobeRec) : List Nat := encNat rb.sid ++ encNat rb.axis

def encList {α : Type} (f : α → List Nat) (l : List α) : List Nat :=
  encNat l.length ++ l.foldr (fun a acc => f a ++ acc) []

/-- Canonical bytes of a full `V4HotState` (all 11 fields). -/
def encState (a : V4HotState) : List Nat :=
  encList encNat a.tombstones ++ (encList encSkill a.liveSkills ++ (encList encRobe a.liveRobes ++
  (boolCode a.boundary.out0 :: boolCode a.boundary.out1 :: boolCode a.forkSummary.hasPayload ::
  (encNat a.forkSummary.count ++ (encInt a.forkSummary.residue ++ (encNat a.forkSummary.codeSum ++
  (encNat a.tank.capacity ++ (encNat a.tank.balance ++ (boolCode a.lastBrakeOk ::
  (encNat a.localEpoch ++ (encNat a.localTip ++ (encNat a.extEpoch ++ encNat a.extTip))))))))))))

def P61 : Nat := 2305843009213693951

def mix (h x : Nat) : Nat := (h * 1000003 + x + 1) % P61

def digC (a : V4HotState) : Nat := (encState a).foldl mix 7

def hC (c : Nat) (x : List Nat) : Nat := x.foldl mix (mix c (x.length + 256))

def compactRecs : List (WireRec Nat) := honest v4HotStep digC encodeEvent v4HotInit demoAuth

def compactAnchor : Anchor Nat := anchorOf hC encodeEvent 0 demoAuth

def pinDigFinal : Nat := 869736720499390045

def pinTip : Nat := 1671256155261958796

def pinTip8 : Nat := 1223177759867146926

/-- Runtime that loses the tombstone list for exactly one checkpoint (after the
    excision) and is "repaired" at the next one. -/
def transientStates : List V4HotState :=
  demoStates.set 8 { (demoStates.getD 8 v4HotInit) with tombstones := [] }

def transientRecs : List (WireRec Nat) :=
  (demoAuth.zip transientStates).map (fun p => ⟨encodeEvent p.1, digC p.2⟩)

def flipRecs : List (WireRec Nat) :=
  compactRecs.set 3 ⟨(compactRecs.getD 3 ⟨[], 0⟩).bytes, (compactRecs.getD 3 ⟨[], 0⟩).post ^^^ 1⟩

set_option maxRecDepth 16384 in
/-- **Compact-profile pins** (cross-checked bit-for-bit by `verify.py`). -/
theorem compact_pins :
    digC (demoAuth.foldl v4HotStep v4HotInit) = pinDigFinal ∧
    compactAnchor.tip = pinTip ∧
    (anchorOf hC encodeEvent 0 (demoAuth.take 8)).tip = pinTip8 := by
  decide

set_option maxRecDepth 16384 in
/-- Compact profile: the honest 11-event log is accepted. -/
theorem compact_honest_accepted :
    checkA v4HotStep digC decodeEvent hC v4HotInit 0 compactAnchor compactRecs = true := by
  decide

set_option maxRecDepth 16384 in
/-- Compact profile T1: a one-checkpoint tombstone loss (repaired at the next
    checkpoint) is rejected, and so is a single flipped digest bit. -/
theorem compact_T1_rejected :
    checkA v4HotStep digC decodeEvent hC v4HotInit 0 compactAnchor transientRecs = false ∧
    checkA v4HotStep digC decodeEvent hC v4HotInit 0 compactAnchor flipRecs = false := by
  decide

set_option maxRecDepth 16384 in
/-- Compact profile T2: the honestly re-digested substitution and the
    state-equivalent substitution are both rejected. -/
theorem compact_T2_rejected :
    checkA v4HotStep digC decodeEvent hC v4HotInit 0 compactAnchor
      (honest v4HotStep digC encodeEvent v4HotInit substAuth) = false ∧
    checkA v4HotStep digC decodeEvent hC v4HotInit 0 compactAnchor
      (honest v4HotStep digC encodeEvent v4HotInit equivAuth) = false := by
  decide

set_option maxRecDepth 16384 in
/-- Compact profile T3: the 8-event truncation is rejected against the latest
    anchor and accepted against its own historical anchor. -/
theorem compact_T3_truncation :
    checkA v4HotStep digC decodeEvent hC v4HotInit 0 compactAnchor (compactRecs.take 8) = false ∧
    checkA v4HotStep digC decodeEvent hC v4HotInit 0
      (anchorOf hC encodeEvent 0 (demoAuth.take 8)) (compactRecs.take 8) = true := by
  decide

end V5M33

#print axioms V5M33.decodeEvent_iff
#print axioms V5M33.encodeEvent_length_le
#print axioms V5M33.checkA_iff_honest
#print axioms V5M33.prefix_accepted
#print axioms V5M33.stitch_sound
#print axioms V5M33.stitch_complete
#print axioms V5M33.anchored_refines
#print axioms V5M33.substitution_rejected
#print axioms V5M33.rollback_rejected
#print axioms V5M33.m33_master_soundness
#print axioms V5M33.m33_realizability
#print axioms V5M33.m33_master_applies
#print axioms V5M33.anchor_necessary
#print axioms V5M33.chain_injectivity_necessary
#print axioms V5M33.digest_injectivity_necessary
#print axioms V5M33.compact_pins
#print axioms V5M33.compact_honest_accepted
#print axioms V5M33.compact_T1_rejected
#print axioms V5M33.compact_T2_rejected
#print axioms V5M33.compact_T3_truncation
