import Init

/-!
# V9-M40 — Mid-Stream SSE Epoch-Lease Linearizability, Control-Plane DelSHA Boundary &
#          Two-Zone Content-Addressed Provider Cache Fence

Jubilee AI v9.0 (Operation Frontier Drop-In) · Stage-2 Formal Verification Miner (40 / 42)
Domain F7 · Pure `Init` standalone Lean 4.36.0 (`-DwarningAsError=true`, `autoImplicit false`).

Unifies Claude `F7-B09` (Control-Plane vs. Data-Plane `DelSHA` Boundary & Canonical Wire) and
Track-B `F7-B04` / `F7-B08` (Mid-Stream SSE Epoch-Lease Linearizability & Two-Zone Content-Addressed
Provider Cache Fence) over a single sticky `C*` anti-resurrection canonical bank.

Jubilee Non-Negotiable Invariants Preserved:
  1. Frozen base constitution / `W_base` prefix (`zoneA` immutable across all skill edits),
  2. Exact `Hot == Cold` (`DelSHA == 0`) on the deterministic control-plane wire & Zone-B cache key,
  3. `k!` enrollment/edit-order invariance across all permutations of interleaved operations,
  4. Sticky `C*` anti-resurrection (tombstoned skill IDs can never be resurrected by replay),
  5. Unconditional `SAFETY` prefix dominance (safety gate overrides any enrolled skill set),
  6. Proverbs 30 Epistemic Honesty: explicit lower-bound obstructions & impossibility walls proved
     alongside every constructive fix (`Upper == Lower` `iff` characterizations where applicable).

Structure:
  - Section 1: Canonical Sorted Set & Sticky `C*` Anti-Resurrection Bank (`Hot == Cold` & `k!`)
  - Section 2: Closed-API Data-Plane Nondeterminism Obstruction & Control-Plane `DelSHA` Boundary
               (`data_plane_delsha_nonzero`, `data_plane_delsha_impossible`,
                `control_plane_hot_eq_cold`, `control_wire_safety_prefix_dominance`,
                `control_plane_equiv_iff_same_survivors`, + 2 concrete witnesses)
  - Section 3: Stale Provider Cache Obstruction & Two-Zone Content-Addressed Cache Fence
               (`provider_cache_stale_handle_leaks`, `naive_flat_prefix_cache_thrash`,
                `content_addressed_cache_fence_exact`, `cache_handle_unchanged_iff`, + 2 witnesses)
  - Section 4: Mid-Stream Frankenstein Splice Obstruction & Concurrent SSE Epoch-Lease Machine
               (`torn_stream_splice_not_cold`, `torn_stream_splice_general_obstruction`,
                `epoch_lease_linearizable`, `epoch_lease_disjoint_hot_eq_cold`,
                `no_post_excision_token_flush`, `lease_completion_iff_disjoint`,
                `unlearn_receipt_fence_iff`, + 2 concrete witnesses)
  - Section 5: Unified Frontier Drop-In Composition Theorem (`v9m40_unified_dropin_invariant`)
-/

set_option autoImplicit false

namespace V9M40

/-! ## Section 1: Canonical Sorted Set & Sticky `C*` Anti-Resurrection Bank -/

section CanonicalBank

/-- Strictly increasing deduplicating insertion on `Nat`. -/
def insertNat (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys =>
    if x = y then y :: ys
    else if x < y then x :: y :: ys
    else y :: insertNat x ys

/-- Canonical sorted deduplicated set projection of a list of skill IDs. -/
def canonSet : List Nat → List Nat
  | [] => []
  | x :: xs => insertNat x (canonSet xs)

/-- Strictly increasing list predicate. -/
def StrictSorted : List Nat → Prop
  | [] => True
  | x :: xs => (∀ y ∈ xs, x < y) ∧ StrictSorted xs

theorem mem_insertNat (x z : Nat) : ∀ xs : List Nat, z ∈ insertNat x xs ↔ z = x ∨ z ∈ xs
  | [] => by simp [insertNat]
  | y :: ys => by
    unfold insertNat
    split
    · rename_i heq
      subst heq
      simp only [List.mem_cons]
      exact ⟨Or.inr, fun h => h.elim Or.inl id⟩
    · split
      · simp only [List.mem_cons]
      · simp only [List.mem_cons, mem_insertNat x z ys]
        constructor
        · rintro (rfl | rfl | hm)
          · exact Or.inr (Or.inl rfl)
          · exact Or.inl rfl
          · exact Or.inr (Or.inr hm)
        · rintro (rfl | rfl | hm)
          · exact Or.inr (Or.inl rfl)
          · exact Or.inl rfl
          · exact Or.inr (Or.inr hm)

theorem insertNat_strictSorted (x : Nat) :
    ∀ {xs : List Nat}, StrictSorted xs → StrictSorted (insertNat x xs)
  | [], _ => And.intro (fun _ h => nomatch h) True.intro
  | y :: ys, ⟨hy, hys⟩ => by
    unfold insertNat
    split
    · exact ⟨hy, hys⟩
    · split
      · rename_i _ hlt
        refine ⟨?_, hy, hys⟩
        intro z hz
        rcases List.mem_cons.mp hz with rfl | hzy
        · exact hlt
        · have := hy z hzy
          omega
      · rename_i hne hlt
        refine ⟨?_, insertNat_strictSorted x hys⟩
        intro z hz
        rcases (mem_insertNat x z ys).mp hz with rfl | hzy
        · omega
        · exact hy z hzy

theorem canonSet_strictSorted : ∀ xs : List Nat, StrictSorted (canonSet xs)
  | [] => True.intro
  | x :: xs => insertNat_strictSorted x (canonSet_strictSorted xs)

theorem mem_canonSet (z : Nat) : ∀ xs : List Nat, z ∈ canonSet xs ↔ z ∈ xs
  | [] => by simp [canonSet]
  | x :: xs => by
    simp only [canonSet, mem_insertNat, mem_canonSet z xs, List.mem_cons]

theorem strictSorted_eq_of_mem_iff :
    ∀ {l₁ l₂ : List Nat}, StrictSorted l₁ → StrictSorted l₂ →
      (∀ z, z ∈ l₁ ↔ z ∈ l₂) → l₁ = l₂
  | [], [], _, _, _ => rfl
  | [], y :: _, _, _, h => nomatch (h y).mpr (List.mem_cons_self ..)
  | x :: _, [], _, _, h => nomatch (h x).mp (List.mem_cons_self ..)
  | x :: xs, y :: ys, ⟨hx, hxs⟩, ⟨hy, hys⟩, h => by
    have hxy : x = y := by
      have hxIn : x ∈ y :: ys := (h x).mp (List.mem_cons_self ..)
      have hyIn : y ∈ x :: xs := (h y).mpr (List.mem_cons_self ..)
      rcases List.mem_cons.mp hxIn with rfl | hxy'
      · rfl
      · rcases List.mem_cons.mp hyIn with rfl | hyx'
        · rfl
        · have h1 := hy x hxy'
          have h2 := hx y hyx'
          omega
    subst hxy
    congr 1
    apply strictSorted_eq_of_mem_iff hxs hys
    intro z
    constructor
    · intro hz
      have hlt := hx z hz
      have hzIn : z ∈ x :: ys := (h z).mp (List.mem_cons_of_mem x hz)
      rcases List.mem_cons.mp hzIn with rfl | hz'
      · omega
      · exact hz'
    · intro hz
      have hlt := hy z hz
      have hzIn : z ∈ x :: xs := (h z).mpr (List.mem_cons_of_mem x hz)
      rcases List.mem_cons.mp hzIn with rfl | hz'
      · omega
      · exact hz'

theorem canonSet_eq_iff (xs ys : List Nat) :
    canonSet xs = canonSet ys ↔ (∀ z, z ∈ xs ↔ z ∈ ys) := by
  constructor
  · intro heq z
    rw [← mem_canonSet z xs, ← mem_canonSet z ys, heq]
  · intro hmem
    apply strictSorted_eq_of_mem_iff (canonSet_strictSorted xs) (canonSet_strictSorted ys)
    intro z
    rw [mem_canonSet, mem_canonSet]
    exact hmem z

/-- Exact `k!` permutation invariance of canonical set projection. -/
theorem canonSet_perm_invariant {xs ys : List Nat} (h : xs.Perm ys) :
    canonSet xs = canonSet ys :=
  (canonSet_eq_iff xs ys).mpr (fun _ => h.mem_iff)

private theorem filter_strictSorted (p : Nat → Bool) :
    ∀ {xs : List Nat}, StrictSorted xs → StrictSorted (xs.filter p)
  | [], _ => True.intro
  | x :: xs, ⟨hx, hxs⟩ => by
    simp only [List.filter_cons]
    cases p x with
    | false => exact filter_strictSorted p hxs
    | true =>
      refine ⟨?_, filter_strictSorted p hxs⟩
      intro y hy
      exact hx y (List.mem_filter.mp hy).1

theorem canonSet_filter_comm (p : Nat → Bool) (xs : List Nat) :
    (canonSet xs).filter p = canonSet (xs.filter p) := by
  apply strictSorted_eq_of_mem_iff
    (filter_strictSorted p (canonSet_strictSorted xs)) (canonSet_strictSorted _)
  intro z
  simp only [List.mem_filter, mem_canonSet]

/-- Live bank edit operations: skill enrollment or irreversible sticky `C*` excision. -/
inductive EditOp where
  | enroll (sid : Nat)
  | excise (sid : Nat)
  deriving DecidableEq, Repr

/-- Hot mutable proxy bank state with monotonic generation clock and sticky `C*` tombstones. -/
structure BankState where
  live : List Nat
  dead : List Nat
  gen : Nat
  deriving DecidableEq, Repr

def initialBank : BankState := ⟨[], [], 0⟩

/-- Hot state transition enforcing sticky `C*` anti-resurrection on every `enroll`. -/
def applyEdit (st : BankState) : EditOp → BankState
  | .enroll sid =>
    if st.dead.contains sid then
      { st with gen := st.gen + 1 }
    else
      { st with live := insertNat sid st.live, gen := st.gen + 1 }
  | .excise sid =>
    { live := st.live.filter (fun x => x != sid),
      dead := insertNat sid st.dead,
      gen := st.gen + 1 }

def runBankFrom (st : BankState) (ops : List EditOp) : BankState :=
  ops.foldl applyEdit st

def runBank (ops : List EditOp) : BankState :=
  runBankFrom initialBank ops

def enrolledOf (ops : List EditOp) : List Nat :=
  ops.filterMap fun
    | .enroll s => some s
    | .excise _ => none

def tombstonesOf (ops : List EditOp) : List Nat :=
  ops.filterMap fun
    | .excise s => some s
    | .enroll _ => none

/-- Cold declarative survivor projection directly from an edit log (no hot mutation history). -/
def coldLive (ops : List EditOp) : List Nat :=
  canonSet ((enrolledOf ops).filter (fun s => !(tombstonesOf ops).contains s))

def coldDead (ops : List EditOp) : List Nat :=
  canonSet (tombstonesOf ops)

def coldBank (ops : List EditOp) : BankState :=
  ⟨coldLive ops, coldDead ops, ops.length⟩

private def BankInv (st : BankState) : Prop :=
  StrictSorted st.live ∧ StrictSorted st.dead ∧ ∀ z, z ∈ st.live → z ∉ st.dead

private theorem runBankFrom_spec :
    ∀ (ops : List EditOp) (st : BankState), BankInv st →
      BankInv (runBankFrom st ops) ∧
      (runBankFrom st ops).gen = st.gen + ops.length ∧
      (∀ z, z ∈ (runBankFrom st ops).dead ↔ z ∈ st.dead ∨ z ∈ tombstonesOf ops) ∧
      (∀ z, z ∈ (runBankFrom st ops).live ↔
        (z ∈ st.live ∨ z ∈ enrolledOf ops) ∧ z ∉ st.dead ∧ z ∉ tombstonesOf ops)
  | [], st, hinv => by
    refine ⟨hinv, by simp [runBankFrom], ?_, ?_⟩
    · intro z
      simp [runBankFrom, tombstonesOf]
    · intro z
      simp only [runBankFrom, List.foldl_nil, enrolledOf, tombstonesOf, List.filterMap_nil,
        List.not_mem_nil, or_false, not_false_eq_true, and_true]
      exact ⟨fun hz => ⟨hz, hinv.2.2 z hz⟩, fun h => h.1⟩
  | .enroll s :: rest, st, hinv => by
    let st' := applyEdit st (.enroll s)
    have hinv' : BankInv st' := by
      unfold st' applyEdit BankInv
      by_cases hsd : s ∈ st.dead
      · have hc : st.dead.contains s = true := List.contains_iff_mem.mpr hsd
        simp only [hc, ↓reduceIte]
        exact hinv
      · have hc : st.dead.contains s = false := by
          cases h : st.dead.contains s with
          | false => rfl
          | true => exact absurd (List.contains_iff_mem.mp h) hsd
        simp only [hc, Bool.false_eq_true, ↓reduceIte]
        refine ⟨insertNat_strictSorted s hinv.1, hinv.2.1, ?_⟩
        intro z hz
        rcases (mem_insertNat s z st.live).mp hz with rfl | hzl
        · exact hsd
        · exact hinv.2.2 z hzl
    have hlive' : ∀ z, z ∈ st'.live ↔ (z ∈ st.live ∨ z = s) ∧ z ∉ st.dead := by
      intro z
      unfold st' applyEdit
      by_cases hsd : s ∈ st.dead
      · have hc : st.dead.contains s = true := List.contains_iff_mem.mpr hsd
        simp only [hc, ↓reduceIte]
        constructor
        · intro hz
          exact ⟨Or.inl hz, hinv.2.2 z hz⟩
        · rintro ⟨hz | rfl, hnd⟩
          · exact hz
          · exact absurd hsd hnd
      · have hc : st.dead.contains s = false := by
          cases h : st.dead.contains s with
          | false => rfl
          | true => exact absurd (List.contains_iff_mem.mp h) hsd
        simp only [hc, Bool.false_eq_true, ↓reduceIte, mem_insertNat]
        constructor
        · rintro (rfl | hz)
          · exact ⟨Or.inr rfl, hsd⟩
          · exact ⟨Or.inl hz, hinv.2.2 z hz⟩
        · rintro ⟨hz | rfl, _⟩
          · exact Or.inr hz
          · exact Or.inl rfl
    have hdead' : st'.dead = st.dead := by
      dsimp only [st', applyEdit]
      cases st.dead.contains s <;> rfl
    have hgen' : st'.gen = st.gen + 1 := by
      dsimp only [st', applyEdit]
      cases st.dead.contains s <;> rfl
    obtain ⟨ihInv, ihGen, ihDead, ihLive⟩ := runBankFrom_spec rest st' hinv'
    have hfold : runBankFrom st (.enroll s :: rest) = runBankFrom st' rest := rfl
    rw [hfold]
    refine ⟨ihInv, ?_, ?_, ?_⟩
    · simp only [List.length_cons]
      omega
    · intro z
      rw [ihDead z, hdead']
      simp [tombstonesOf]
    · intro z
      rw [ihLive z, hlive' z, hdead']
      simp only [enrolledOf, tombstonesOf, List.filterMap_cons, List.mem_cons]
      constructor
      · rintro ⟨⟨hz | rfl, hnd⟩ | hr, _, hnt⟩
        · exact ⟨Or.inl hz, hnd, hnt⟩
        · exact ⟨Or.inr (Or.inl rfl), hnd, hnt⟩
        · exact ⟨Or.inr (Or.inr hr), ‹z ∉ st.dead›, hnt⟩
      · rintro ⟨hz | (rfl | hr), hnd, hnt⟩
        · exact ⟨Or.inl ⟨Or.inl hz, hnd⟩, hnd, hnt⟩
        · exact ⟨Or.inl ⟨Or.inr rfl, hnd⟩, hnd, hnt⟩
        · exact ⟨Or.inr hr, hnd, hnt⟩
  | .excise s :: rest, st, hinv => by
    let st' := applyEdit st (.excise s)
    have hinv' : BankInv st' := by
      unfold st' applyEdit BankInv
      refine ⟨filter_strictSorted _ hinv.1, insertNat_strictSorted s hinv.2.1, ?_⟩
      intro z hz hzd
      have ⟨hzl, hne⟩ := List.mem_filter.mp hz
      have hne' : z ≠ s := by simpa using hne
      rcases (mem_insertNat s z st.dead).mp hzd with rfl | hzd'
      · exact hne' rfl
      · exact hinv.2.2 z hzl hzd'
    have hlive' : ∀ z, z ∈ st'.live ↔ z ∈ st.live ∧ z ≠ s := by
      intro z
      simp [st', applyEdit, List.mem_filter]
    have hdead' : ∀ z, z ∈ st'.dead ↔ z = s ∨ z ∈ st.dead := by
      intro z
      simp [st', applyEdit, mem_insertNat]
    have hgen' : st'.gen = st.gen + 1 := rfl
    obtain ⟨ihInv, ihGen, ihDead, ihLive⟩ := runBankFrom_spec rest st' hinv'
    have hfold : runBankFrom st (.excise s :: rest) = runBankFrom st' rest := rfl
    rw [hfold]
    refine ⟨ihInv, ?_, ?_, ?_⟩
    · simp only [List.length_cons]
      omega
    · intro z
      rw [ihDead z, hdead' z]
      simp only [tombstonesOf, List.filterMap_cons, List.mem_cons]
      constructor
      · rintro ((rfl | hd) | ht)
        · exact Or.inr (Or.inl rfl)
        · exact Or.inl hd
        · exact Or.inr (Or.inr ht)
      · rintro (hd | rfl | ht)
        · exact Or.inl (Or.inr hd)
        · exact Or.inl (Or.inl rfl)
        · exact Or.inr ht
    · intro z
      rw [ihLive z, hlive' z, hdead' z]
      simp only [enrolledOf, tombstonesOf, List.filterMap_cons, List.mem_cons]
      constructor
      · rintro ⟨⟨hzl, _⟩ | hr, hnd, hnt⟩
        · exact ⟨Or.inl hzl, fun h => hnd (Or.inr h), fun h => h.elim (fun h1 => hnd (Or.inl h1)) hnt⟩
        · exact ⟨Or.inr hr, fun h => hnd (Or.inr h), fun h => h.elim (fun h1 => hnd (Or.inl h1)) hnt⟩
      · rintro ⟨hzl | hr, hnd, hnt⟩
        · have hne : z ≠ s := fun h => hnt (Or.inl h)
          exact ⟨Or.inl ⟨hzl, hne⟩, fun h => h.elim hne hnd, fun h => hnt (Or.inr h)⟩
        · have hne : z ≠ s := fun h => hnt (Or.inl h)
          exact ⟨Or.inr hr, fun h => h.elim hne hnd, fun h => hnt (Or.inr h)⟩

private theorem initialBank_inv : BankInv initialBank :=
  ⟨True.intro, True.intro, fun _ h => nomatch h⟩

/-- **Sticky `C*` Anti-Resurrection Theorem:**
Once `excise sid` appears anywhere in the operation history, `sid` is permanently recorded in the
tombstone set and NEVER appears in the live bank — even if subsequent `enroll sid` calls attempt
to resurrect it. -/
theorem sticky_cstar_no_resurrection (ops : List EditOp) (sid : Nat)
    (hEx : EditOp.excise sid ∈ ops) :
    sid ∉ (runBank ops).live ∧ sid ∈ (runBank ops).dead := by
  obtain ⟨_, _, hDead, hLive⟩ := runBankFrom_spec ops initialBank initialBank_inv
  have hTomb : sid ∈ tombstonesOf ops := by
    unfold tombstonesOf
    exact List.mem_filterMap.mpr ⟨.excise sid, hEx, rfl⟩
  constructor
  · intro hIn
    exact ((hLive sid).mp hIn).2.2 hTomb
  · exact (hDead sid).mpr (Or.inr hTomb)

/-- **Exact `Hot == Cold` Bank Equivalence (`DelSHA == 0`):**
For EVERY interleaved sequence of enrollments and excisions, the hot incremental bank state equals
the declarative cold survivor bank bit-for-bit (`live`, `dead`, and `gen`). -/
theorem bank_hot_eq_cold (ops : List EditOp) : runBank ops = coldBank ops := by
  obtain ⟨hInv, hGen, hDead, hLive⟩ := runBankFrom_spec ops initialBank initialBank_inv
  have hLiveEq : (runBank ops).live = coldLive ops := by
    apply strictSorted_eq_of_mem_iff hInv.1 (canonSet_strictSorted _)
    intro z
    rw [hLive z, mem_canonSet, List.mem_filter]
    simp only [initialBank, List.not_mem_nil, false_or, not_false_eq_true, true_and,
      Bool.not_eq_eq_eq_not, Bool.not_true]
    constructor
    · rintro ⟨he, hnt⟩
      refine ⟨he, ?_⟩
      cases hc : (tombstonesOf ops).contains z with
      | false => rfl
      | true => exact absurd (List.contains_iff_mem.mp hc) hnt
    · rintro ⟨he, hnc⟩
      refine ⟨he, fun ht => ?_⟩
      rw [List.contains_iff_mem.mpr ht] at hnc
      cases hnc
  have hDeadEq : (runBank ops).dead = coldDead ops := by
    apply strictSorted_eq_of_mem_iff hInv.2.1 (canonSet_strictSorted _)
    intro z
    rw [hDead z, mem_canonSet]
    simp [initialBank]
  have hGenEq : (runBank ops).gen = ops.length := by
    simpa [runBank, initialBank] using hGen
  rcases hb : runBank ops with ⟨lv, dd, gn⟩
  rw [hb] at hLiveEq hDeadEq hGenEq
  dsimp only at hLiveEq hDeadEq hGenEq
  simp only [coldBank, hLiveEq, hDeadEq, hGenEq]

/-- **Exact `k!` Permutation Invariance of Interleaved Enroll/Excise Histories:**
Reordering any history of enrollments and sticky `C*` excisions yields bit-identical live and dead
canonical sets. -/
theorem bank_perm_invariant {ops₁ ops₂ : List EditOp} (hPerm : ops₁.Perm ops₂) :
    (runBank ops₁).live = (runBank ops₂).live ∧
    (runBank ops₁).dead = (runBank ops₂).dead := by
  rw [bank_hot_eq_cold ops₁, bank_hot_eq_cold ops₂]
  simp only [coldBank, coldLive, coldDead]
  have hEnr : ∀ z, z ∈ enrolledOf ops₁ ↔ z ∈ enrolledOf ops₂ := by
    intro z
    simp only [enrolledOf, List.mem_filterMap]
    constructor
    · rintro ⟨op, hop, heq⟩
      exact ⟨op, hPerm.mem_iff.mp hop, heq⟩
    · rintro ⟨op, hop, heq⟩
      exact ⟨op, hPerm.mem_iff.mpr hop, heq⟩
  have hTomb : ∀ z, z ∈ tombstonesOf ops₁ ↔ z ∈ tombstonesOf ops₂ := by
    intro z
    simp only [tombstonesOf, List.mem_filterMap]
    constructor
    · rintro ⟨op, hop, heq⟩
      exact ⟨op, hPerm.mem_iff.mp hop, heq⟩
    · rintro ⟨op, hop, heq⟩
      exact ⟨op, hPerm.mem_iff.mpr hop, heq⟩
  constructor
  · apply (canonSet_eq_iff _ _).mpr
    intro z
    simp only [List.mem_filter, Bool.not_eq_eq_eq_not, Bool.not_true]
    have hContains : (tombstonesOf ops₁).contains z = (tombstonesOf ops₂).contains z := by
      by_cases hz : z ∈ tombstonesOf ops₁
      · rw [List.contains_iff_mem.mpr hz, List.contains_iff_mem.mpr ((hTomb z).mp hz)]
      · have hz2 : z ∉ tombstonesOf ops₂ := fun h => hz ((hTomb z).mpr h)
        cases h1 : (tombstonesOf ops₁).contains z with
        | true => exact absurd (List.contains_iff_mem.mp h1) hz
        | false =>
          cases h2 : (tombstonesOf ops₂).contains z with
          | true => exact absurd (List.contains_iff_mem.mp h2) hz2
          | false => rfl
    rw [hEnr z, hContains]
  · exact (canonSet_eq_iff _ _).mpr hTomb

end CanonicalBank

/-! ## Section 2: Control-Plane `DelSHA` Boundary & Closed-API Data-Plane Nondeterminism (`F7-B09`) -/

section ControlPlaneBoundary

/-- Skill metadata mapped by an immutable catalog. -/
structure SkillEntry where
  priority : Nat
  payload : Nat
  deriving DecidableEq, Repr

/-- Deterministic fixed-width tagged encoding per live skill (`[9001, sid, priority, payload, 9002]`).
Fixed length 5 with embedded `sid` guarantees unconditional injectivity for every catalog. -/
def encodeSkill (cat : Nat → SkillEntry) (sid : Nat) : List Nat :=
  let e := cat sid
  [9001, sid, e.priority, e.payload, 9002]

/-- Canonical Zone-B prompt wire serialization of the live skill set. -/
def serializeZoneB (cat : Nat → SkillEntry) (live : List Nat) : List Nat :=
  live.flatMap (encodeSkill cat)

theorem serializeZoneB_injective (cat : Nat → SkillEntry) :
    ∀ {l₁ l₂ : List Nat}, serializeZoneB cat l₁ = serializeZoneB cat l₂ → l₁ = l₂
  | [], [], _ => rfl
  | [], _ :: _, h => by simp [serializeZoneB, encodeSkill] at h
  | _ :: _, [], h => by simp [serializeZoneB, encodeSkill] at h
  | a :: as, b :: bs, h => by
    simp only [serializeZoneB, List.flatMap_cons, encodeSkill, List.cons_append, List.nil_append,
      List.cons.injEq] at h
    rcases h with ⟨_, hab, _, _, _, htail⟩
    subst hab
    congr 1
    exact serializeZoneB_injective cat htail

/-- Proxy dispatch decision: unconditional `SAFETY` block or authorized upstream prompt dispatch. -/
inductive DispatchDecision where
  | blocked
  | dispatch (route : Option Nat) (promptWire : List Nat)
  deriving DecidableEq, Repr

/-- Complete deterministic control-plane proxy configuration. -/
structure ProxyConfig where
  /-- Frozen Zone-A base constitution + `SAFETY` preamble (immutable across all edits). -/
  zoneA : List Nat
  /-- Immutable skill payload catalog. -/
  catalog : Nat → SkillEntry
  /-- Deterministic proxy-side router taking `(liveSkills, query)`. -/
  router : List Nat → List Nat → Option Nat
  /-- External `SAFETY` gate taking `(zoneA, query)` — independent of enrolled skills. -/
  safetyBlocked : List Nat → List Nat → Bool

/-- Deterministic control-plane wire frame audited by `DelSHA`. -/
structure ControlPlaneFrame where
  zoneAPrefix : List Nat
  zoneBWire : List Nat
  query : List Nat
  safetyVeto : Bool
  decision : DispatchDecision
  deriving DecidableEq, Repr

/-- Full assembled prompt bytes: immutable Zone-A `SAFETY` prefix ++ canonical Zone-B ++ query. -/
def assembledPrompt (cfg : ProxyConfig) (live query : List Nat) : List Nat :=
  cfg.zoneA ++ serializeZoneB cfg.catalog live ++ query

/-- Deterministic control-plane projection (sole input to `DelSHA` over closed APIs). -/
def controlWire (cfg : ProxyConfig) (live query : List Nat) : ControlPlaneFrame :=
  let veto := cfg.safetyBlocked cfg.zoneA query
  let zB := serializeZoneB cfg.catalog live
  let dec :=
    if veto then DispatchDecision.blocked
    else DispatchDecision.dispatch (cfg.router live query) (cfg.zoneA ++ zB ++ query)
  { zoneAPrefix := cfg.zoneA,
    zoneBWire := zB,
    query := query,
    safetyVeto := veto,
    decision := dec }

/-- Concrete closed-API data-plane nondeterminism witness (`F7-B09` Obstruction):
identical prompt wire bytes yield two distinct upstream token lists across server-side MoE/batch
jitter (`call 0` vs `call 1`), making data-plane `DelSHA` nonzero with zero proxy state change. -/
def closedApiText (callIdx : Nat) : List Nat :=
  if callIdx = 0 then [11, 12] else [11, 13]

theorem data_plane_delsha_nonzero : closedApiText 0 ≠ closedApiText 1 := by
  decide

/-- **Proverbs 30 Data-Plane Impossibility Wall (Trace-Pinned Collision Extraction):**
For ANY closed API exhibiting server-side nondeterminism on at least one prompt frame and ANY
digest function `digest` (including fixed-width SHA-256 — ZERO global injectivity hypothesis!),
either bitwise `DelSHA == 0` over upstream completion text fails, OR the server jitter itself
produces a trace-pinned colliding pair on the API outputs
`api frame c₁ ≠ api frame c₂ ∧ digest (api frame c₁) = digest (api frame c₂)`. -/
theorem data_plane_delsha_impossible
    (api : ControlPlaneFrame → Nat → List Nat)
    (digest : List Nat → Nat)
    (hJitter : ∃ frame c₁ c₂, api frame c₁ ≠ api frame c₂) :
    (¬ ∀ frame c₁ c₂, digest (api frame c₁) = digest (api frame c₂)) ∨
    (∃ frame c₁ c₂, api frame c₁ ≠ api frame c₂ ∧ digest (api frame c₁) = digest (api frame c₂)) := by
  by_cases hConst : ∀ frame c₁ c₂, digest (api frame c₁) = digest (api frame c₂)
  · right
    obtain ⟨frame, c₁, c₂, hne⟩ := hJitter
    exact ⟨frame, c₁, c₂, hne, hConst frame c₁ c₂⟩
  · exact Or.inl hConst

/-- **Control-Plane Exact `Hot == Cold` & `k!` Invariance (`F7-B09` / `F7-B10` Fix):**
For EVERY operation history `ops`, EVERY permutation `ops'` of `ops`, EVERY proxy config, EVERY
query, and EVERY digest function `sha`, the hot control-plane frame and its digest equal the cold
rebuild frame and digest bit-for-bit (`DelSHA == 0`), regardless of upstream text nondeterminism. -/
theorem control_plane_hot_eq_cold (cfg : ProxyConfig) (query : List Nat)
    (ops ops' : List EditOp) (hPerm : ops.Perm ops')
    (sha : ControlPlaneFrame → Nat) :
    controlWire cfg (runBank ops).live query = controlWire cfg (coldLive ops') query ∧
    sha (controlWire cfg (runBank ops).live query) = sha (controlWire cfg (coldLive ops') query) := by
  have h1 : (runBank ops).live = (runBank ops').live := (bank_perm_invariant hPerm).1
  have h2 : (runBank ops').live = coldLive ops' := by
    rw [bank_hot_eq_cold ops']
    rfl
  have hLive : (runBank ops).live = coldLive ops' := h1.trans h2
  have hFrame : controlWire cfg (runBank ops).live query = controlWire cfg (coldLive ops') query :=
    congrArg (fun lv => controlWire cfg lv query) hLive
  exact ⟨hFrame, congrArg sha hFrame⟩

/-- **Unconditional `SAFETY` Dominance & Immutable Zone-A Prefix:**
1. Frozen `zoneA` is ALWAYS an exact prefix of `assembledPrompt` across every live bank state, and
2. Whenever `cfg.safetyBlocked cfg.zoneA query = true`, the control-plane dispatch is unconditionally
   `.blocked` regardless of ANY sequence of enrolled skills `ops`. -/
theorem control_wire_safety_prefix_dominance (cfg : ProxyConfig) (ops : List EditOp)
    (query : List Nat) :
    cfg.zoneA <+: assembledPrompt cfg (runBank ops).live query ∧
    (cfg.safetyBlocked cfg.zoneA query = true →
      (controlWire cfg (runBank ops).live query).decision = DispatchDecision.blocked) := by
  constructor
  · unfold assembledPrompt
    rw [List.append_assoc]
    exact List.prefix_append cfg.zoneA _
  · intro hVeto
    simp [controlWire, hVeto]

/-- Surviving-skill set equivalence between two edit logs. -/
def SameSurvivors (ops₁ ops₂ : List EditOp) : Prop :=
  ∀ s, (s ∈ enrolledOf ops₁ ∧ s ∉ tombstonesOf ops₁) ↔
       (s ∈ enrolledOf ops₂ ∧ s ∉ tombstonesOf ops₂)

/-- **Sharp `Upper == Lower` Control-Plane Equivalence Characterization:**
Two operation histories yield identical control-plane frames for a proxy config and query **if and
only if** they have identical surviving skill sets (`SameSurvivors`). -/
theorem control_plane_equiv_iff_same_survivors (cfg : ProxyConfig) (query : List Nat)
    (ops₁ ops₂ : List EditOp) :
    controlWire cfg (runBank ops₁).live query = controlWire cfg (runBank ops₂).live query ↔
      SameSurvivors ops₁ ops₂ := by
  have hMem : ∀ ops z, z ∈ (runBank ops).live ↔ z ∈ enrolledOf ops ∧ z ∉ tombstonesOf ops := by
    intro ops z
    obtain ⟨_, _, _, hLive⟩ := runBankFrom_spec ops initialBank initialBank_inv
    simpa [runBank, initialBank] using hLive z
  constructor
  · intro hEq
    have hzB : serializeZoneB cfg.catalog (runBank ops₁).live =
        serializeZoneB cfg.catalog (runBank ops₂).live :=
      congrArg ControlPlaneFrame.zoneBWire hEq
    have hLv : (runBank ops₁).live = (runBank ops₂).live :=
      serializeZoneB_injective cfg.catalog hzB
    intro s
    rw [← hMem ops₁ s, ← hMem ops₂ s, hLv]
  · intro hSurv
    obtain ⟨hInv1, _, _, _⟩ := runBankFrom_spec ops₁ initialBank initialBank_inv
    obtain ⟨hInv2, _, _, _⟩ := runBankFrom_spec ops₂ initialBank initialBank_inv
    have hLv : (runBank ops₁).live = (runBank ops₂).live := by
      apply strictSorted_eq_of_mem_iff
        (show StrictSorted (runBank ops₁).live from hInv1.1)
        (show StrictSorted (runBank ops₂).live from hInv2.1)
      intro z
      rw [hMem ops₁ z, hMem ops₂ z]
      exact hSurv z
    rw [hLv]

/-- Concrete proxy config for realizability witnesses (`zoneA = [700, 701]`, query `[999]` vetoed). -/
def demoCatalog (sid : Nat) : SkillEntry :=
  { priority := sid % 3 + 1, payload := sid * 10 + 7 }

def demoConfig : ProxyConfig :=
  { zoneA := [700, 701],
    catalog := demoCatalog,
    router := fun live _ => live.head?,
    safetyBlocked := fun _ q => decide (999 ∈ q) }

/-- Nontrivial realizability witness #1 for `control_plane_hot_eq_cold`:
Hot interleaved trace with excision AND attempted sticky-`C*` resurrection of skill `1`
(`[enroll 3, enroll 1, enroll 2, excise 1, enroll 1]`) matches Cold permuted survivor rebuild
(`[enroll 2, enroll 3]`) bit-for-bit on the entire control-plane frame, with Zone-A prefix intact. -/
theorem w_control_plane_perm_and_excise_witness_1 :
    let hotOps : List EditOp := [.enroll 3, .enroll 1, .enroll 2, .excise 1, .enroll 1]
    let coldOps : List EditOp := [.enroll 2, .enroll 3]
    controlWire demoConfig (runBank hotOps).live [42] =
      controlWire demoConfig (coldLive coldOps) [42] ∧
    (runBank hotOps).live = [2, 3] ∧
    (controlWire demoConfig (runBank hotOps).live [42]).zoneAPrefix = [700, 701] := by
  decide

/-- Nontrivial realizability witness #2 for `control_plane_hot_eq_cold` & `SAFETY` dominance:
Forbidden query `[999, 42]` is unconditionally `.blocked` under both empty and heavily enrolled
permuted banks, while Zone-B remains canonically invariant across permutations. -/
theorem w_control_plane_safety_dominance_witness_2 :
    let opsA : List EditOp := [.enroll 5, .enroll 2, .enroll 8]
    let opsB : List EditOp := [.enroll 8, .enroll 5, .enroll 2]
    (controlWire demoConfig (runBank opsA).live [999, 42]).decision = DispatchDecision.blocked ∧
    (controlWire demoConfig [] [999, 42]).decision = DispatchDecision.blocked ∧
    controlWire demoConfig (runBank opsA).live [999, 42] =
      controlWire demoConfig (coldLive opsB) [999, 42] := by
  decide

end ControlPlaneBoundary

/-! ## Section 3: Two-Zone Content-Addressed Provider Cache Fence (`F7-B08`) -/

section ProviderCacheFence

/-- Two-Zone content-addressed provider KV-cache handle:
  - `zoneAKey`: frozen base constitution + `SAFETY` preamble (100% cache-hot across all edits),
  - `zoneBKey`: content-addressed canonical live skill wire (atomic rotation on active excision). -/
structure TwoZoneCacheHandle where
  zoneAKey : List Nat
  zoneBKey : List Nat
  deriving DecidableEq, Repr

def buildCacheHandle (cfg : ProxyConfig) (live : List Nat) : TwoZoneCacheHandle :=
  { zoneAKey := cfg.zoneA, zoneBKey := serializeZoneB cfg.catalog live }

/-- **Stale Provider Cache Ghost Retention Obstruction (`F7-B08`):**
Reusing a pre-excision provider `CachedContent` handle after excising an active skill `sid ∈ preLive`
yields a stale handle strictly unequal to the post-excision Cold handle (`Hot ≠ Cold`), retaining
the excised skill inside provider KV memory until TTL expiry. -/
theorem provider_cache_stale_handle_leaks (cfg : ProxyConfig) (preLive : List Nat) (sid : Nat)
    (hIn : sid ∈ preLive) :
    buildCacheHandle cfg preLive ≠
      buildCacheHandle cfg (preLive.filter (fun x => x != sid)) := by
  intro hEq
  have hzB : serializeZoneB cfg.catalog preLive =
      serializeZoneB cfg.catalog (preLive.filter (fun x => x != sid)) :=
    congrArg TwoZoneCacheHandle.zoneBKey hEq
  have hLv : preLive = preLive.filter (fun x => x != sid) :=
    serializeZoneB_injective cfg.catalog hzB
  have hMem : sid ∈ preLive.filter (fun x => x != sid) := hLv ▸ hIn
  have hNe := (List.mem_filter.mp hMem).2
  simp at hNe

/-- **Naive Flat Prefix Cache Thrash Obstruction:**
Concatenating unsplit insertion-ordered skills ahead of or inside a single flat prefix key causes
both enrollment permutations (`[1, 2]` vs `[2, 1]`) and single-skill excisions to invalidate the
entire cached prefix key — unlike the Two-Zone split where `zoneAKey` never mutates. -/
theorem naive_flat_prefix_cache_thrash :
    let flatKey := fun (zA : List Nat) (order : List Nat) => zA ++ serializeZoneB demoCatalog order
    flatKey [700, 701] [1, 2] ≠ flatKey [700, 701] [2, 1] ∧
    flatKey [700, 701] [1, 2] ≠ flatKey [700, 701] [2] ∧
    (buildCacheHandle demoConfig [1, 2]).zoneAKey = (buildCacheHandle demoConfig [2]).zoneAKey := by
  decide

/-- **Two-Zone Content-Addressed Provider Cache Fence (`F7-B08` Fix):**
1. **Zero Base-Prefix Thrash:** `zoneAKey` equals frozen `cfg.zoneA` identically across ALL edits.
2. **Exact `Hot == Cold` (`DelSHA == 0`) & `k!` Invariance:** Hot execution of `ops` produces the
   exact same Two-Zone cache handle as a Cold rebuild of any permutation `ops'`.
3. **Zero Ghost Retention:** No tombstoned skill `sid` can ever survive inside the live handle. -/
theorem content_addressed_cache_fence_exact (cfg : ProxyConfig)
    (ops ops' : List EditOp) (hPerm : ops.Perm ops') :
    (buildCacheHandle cfg (runBank ops).live).zoneAKey = cfg.zoneA ∧
    buildCacheHandle cfg (runBank ops).live = buildCacheHandle cfg (coldLive ops') ∧
    (∀ sid, EditOp.excise sid ∈ ops → sid ∉ (runBank ops).live) := by
  have h1 : (runBank ops).live = (runBank ops').live := (bank_perm_invariant hPerm).1
  have h2 : (runBank ops').live = coldLive ops' := by
    rw [bank_hot_eq_cold ops']
    rfl
  refine ⟨rfl, congrArg (buildCacheHandle cfg) (h1.trans h2), ?_⟩
  intro sid hEx
  exact (sticky_cstar_no_resurrection ops sid hEx).1

/-- **Sharp `Upper == Lower` Cache-Handle Rotation Criterion:**
Excising `sid` from live bank `st` leaves the Two-Zone provider cache handle unchanged **if and
only if** `sid ∉ st.live`.
  - `sid ∉ st.live` ⇒ 100% cache hit on BOTH Zone A and Zone B (zero unnecessary thrash).
  - `sid ∈ st.live` ⇒ guaranteed atomic Zone-B handle rotation (zero stale ghost retention) while
    `zoneAKey` remains 100% cache-hot! -/
theorem cache_handle_unchanged_iff (cfg : ProxyConfig) (st : BankState) (sid : Nat) :
    buildCacheHandle cfg (applyEdit st (.excise sid)).live = buildCacheHandle cfg st.live ↔
      sid ∉ st.live := by
  constructor
  · intro hEq hIn
    exact provider_cache_stale_handle_leaks cfg st.live sid hIn hEq.symm
  · intro hNotIn
    have hFilt : st.live.filter (fun x => x != sid) = st.live := by
      apply List.filter_eq_self.mpr
      intro x hx
      have hne : x ≠ sid := fun h => hNotIn (h ▸ hx)
      simp [hne]
    simp [buildCacheHandle, applyEdit, hFilt]

/-- Nontrivial realizability witness #1 (`F7-B08` Disjoint Cache Hit):
Excising absent skill `99` from `[enroll 3, enroll 1, enroll 2]` preserves BOTH Zone A and Zone B
cache handles bit-for-bit (zero thrash), and re-excising already-excised skill `1` is a no-op hit. -/
theorem w_cache_fence_disjoint_hit_witness_1 :
    let st := runBank [.enroll 3, .enroll 1, .enroll 2]
    buildCacheHandle demoConfig (applyEdit st (.excise 99)).live =
      buildCacheHandle demoConfig st.live ∧
    let st1 := applyEdit st (.excise 1)
    buildCacheHandle demoConfig (applyEdit st1 (.excise 1)).live =
      buildCacheHandle demoConfig st1.live := by
  decide

/-- Nontrivial realizability witness #2 (`F7-B08` Active Rotation + Sticky `C*` Cold Match):
Excising active skill `2` from `[enroll 3, enroll 2, enroll 1]` keeps `zoneAKey = [700, 701]` hot,
strictly rotates `zoneBKey` away from the pre-excision handle (eliminating ghost retention), and
matches Cold survivor `[enroll 1, enroll 3]` bit-for-bit even after an attempted `enroll 2` replay. -/
theorem w_cache_fence_active_rotate_witness_2 :
    let pre := runBank [.enroll 3, .enroll 2, .enroll 1]
    let post := runBank [.enroll 3, .enroll 2, .enroll 1, .excise 2, .enroll 2]
    (buildCacheHandle demoConfig post.live).zoneAKey = [700, 701] ∧
    buildCacheHandle demoConfig post.live ≠ buildCacheHandle demoConfig pre.live ∧
    buildCacheHandle demoConfig post.live =
      buildCacheHandle demoConfig (coldLive [.enroll 1, .enroll 3]) := by
  decide

end ProviderCacheFence

/-! ## Section 4: Mid-Stream SSE Epoch-Lease Linearizability (`F7-B04`) -/

section StreamEpochLease

/-- **Mid-Stream Frankenstein Splice Obstruction (`F7-B04` Concrete Countermodel):**
Splicing a 2-token prefix from pre-excision Cold epoch `0` (`[10, 20, 30]`) with a suffix from
post-excision Cold epoch `1` (`[10, 99, 88]`) produces `[10, 20, 88]`, which matches NEITHER
`Cold(0)` NOR `Cold(1)`. -/
theorem torn_stream_splice_not_cold :
    let cold0 : List Nat := [10, 20, 30]
    let cold1 : List Nat := [10, 99, 88]
    let spliced : List Nat := cold0.take 2 ++ cold1.drop 2
    spliced ≠ cold0 ∧ spliced ≠ cold1 := by
  decide

/-- **General Cross-Epoch Splice Obstruction:**
For ANY two Cold streams `c0, c1` and cut offset `k ≤ c0.length`, if the already-flushed prefix
diverges from `c1` (`c0.take k ≠ c1.take k`) and the post-cut suffix diverges from `c0`
(`c0.drop k ≠ c1.drop k`), then the Frankenstein splice `c0.take k ++ c1.drop k` equals NEITHER
`c0` NOR `c1`. -/
theorem torn_stream_splice_general_obstruction (c0 c1 : List Nat) (k : Nat)
    (hk : k ≤ c0.length)
    (hPre : c0.take k ≠ c1.take k) (hSuf : c0.drop k ≠ c1.drop k) :
    c0.take k ++ c1.drop k ≠ c0 ∧ c0.take k ++ c1.drop k ≠ c1 := by
  constructor
  · intro hEq0
    have hsplit : c0.take k ++ c0.drop k = c0 := List.take_append_drop k c0
    have hJoin : c0.take k ++ c1.drop k = c0.take k ++ c0.drop k := hEq0.trans hsplit.symm
    exact hSuf (List.append_cancel_left hJoin).symm
  · intro hEq1
    have hTakeEq := congrArg (List.take k) hEq1
    have hLen : (c0.take k).length = k := by
      rw [List.length_take]
      omega
    rw [List.take_append_of_le_length (by omega), List.take_take, Nat.min_self] at hTakeEq
    exact hPre hTakeEq

/-- Lifecycle state of an epoch-pinned SSE stream lease. -/
inductive LeaseStatus where
  | active
  | completed
  | revoked (excisedSkill : Nat)
  deriving DecidableEq, Repr

/-- Per-stream epoch lease pinning the opening Cold snapshot, fired skill subset, and wire offset. -/
structure StreamLease where
  pinGen : Nat
  pinLive : List Nat
  fired : List Nat
  emitted : Nat
  status : LeaseStatus
  deriving DecidableEq, Repr

/-- Observable wire & control events of the concurrent SSE lease machine. -/
inductive StreamEvent where
  | flushed (streamId : Nat) (tok : Nat)
  | completed (streamId : Nat) (pinGen : Nat) (tokens : List Nat)
  | revoked (streamId : Nat) (excisedSkill : Nat) (emittedPrefix : List Nat)
  deriving DecidableEq, Repr

/-- Concurrent commands interleaving multi-stream SSE delivery with live enrollments/excisions. -/
inductive StreamCmd where
  | openStream (streamId : Nat) (fired : List Nat)
  | flushNext (streamId : Nat)
  | finishStream (streamId : Nat)
  | enroll (sid : Nat)
  | excise (sid : Nat)
  deriving DecidableEq, Repr

/-- Concurrent multi-stream SSE server state. -/
structure StreamMachine where
  bank : BankState
  leases : Nat → Option StreamLease

def initialMachine : StreamMachine :=
  ⟨initialBank, fun _ => none⟩

/-- Extract the underlying bank edit log from a concurrent stream command trace. -/
def editOpsOf : List StreamCmd → List EditOp
  | [] => []
  | .enroll s :: rest => .enroll s :: editOpsOf rest
  | .excise s :: rest => .excise s :: editOpsOf rest
  | _ :: rest => editOpsOf rest

private theorem editOpsOf_append (xs ys : List StreamCmd) :
    editOpsOf (xs ++ ys) = editOpsOf xs ++ editOpsOf ys := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases x <;> simp [editOpsOf, ih]

/-- Atomic transition step of the epoch-pinned SSE lease manager:
  - `openStream`: pins `bank.gen`, `bank.live`, and `fired ∩ bank.live` (only on idle slot),
  - `flushNext`: flushes next token from pinned Cold stream ONLY while `.active`,
  - `finishStream`: completes `.active` lease cleanly, or emits explicit `.revoked` control frame,
  - `enroll`: applies sticky `C*` enrollment without disturbing active leases,
  - `excise`: applies sticky `C*` excision AND immediately revokes every active lease with
    `sid ∈ lease.fired` (disjoint leases continue uninterrupted!). -/
def stepMachine (coldStream : Nat → List Nat → List Nat) (m : StreamMachine) :
    StreamCmd → StreamMachine × List StreamEvent
  | .openStream id fired =>
    match m.leases id with
    | some _ => (m, [])
    | none =>
      let f := canonSet (fired.filter (fun s => m.bank.live.contains s))
      let lease : StreamLease := ⟨m.bank.gen, m.bank.live, f, 0, .active⟩
      (⟨m.bank, fun j => if j = id then some lease else m.leases j⟩, [])
  | .flushNext id =>
    match m.leases id with
    | some L =>
      match L.status with
      | .active =>
        match (coldStream id L.pinLive)[L.emitted]? with
        | some tok =>
          let L' := { L with emitted := L.emitted + 1 }
          (⟨m.bank, fun j => if j = id then some L' else m.leases j⟩, [.flushed id tok])
        | none => (m, [])
      | _ => (m, [])
    | none => (m, [])
  | .finishStream id =>
    match m.leases id with
    | some L =>
      match L.status with
      | .active =>
        let L' := { L with status := .completed }
        (⟨m.bank, fun j => if j = id then some L' else m.leases j⟩,
          [.completed id L.pinGen (coldStream id L.pinLive)])
      | .revoked sid =>
        (m, [.revoked id sid ((coldStream id L.pinLive).take L.emitted)])
      | .completed => (m, [])
    | none => (m, [])
  | .enroll sid =>
    (⟨applyEdit m.bank (.enroll sid), m.leases⟩, [])
  | .excise sid =>
    let b' := applyEdit m.bank (.excise sid)
    let leases' : Nat → Option StreamLease := fun j =>
      match m.leases j with
      | some L =>
        match L.status with
        | .active =>
          if L.fired.contains sid then some { L with status := .revoked sid }
          else some L
        | _ => some L
      | none => none
    (⟨b', leases'⟩, [])

def runMachineFrom (coldStream : Nat → List Nat → List Nat) (m : StreamMachine) :
    List StreamCmd → StreamMachine × List StreamEvent
  | [] => (m, [])
  | c :: cs =>
    let (m1, ev1) := stepMachine coldStream m c
    let (m2, ev2) := runMachineFrom coldStream m1 cs
    (m2, ev1 ++ ev2)

def runMachine (coldStream : Nat → List Nat → List Nat) (cmds : List StreamCmd) :
    StreamMachine :=
  (runMachineFrom coldStream initialMachine cmds).1

def traceStream (coldStream : Nat → List Nat → List Nat) (cmds : List StreamCmd) :
    List StreamEvent :=
  (runMachineFrom coldStream initialMachine cmds).2

/-- Global soundness invariant tracked across arbitrary concurrent SSE command traces. -/
private def MachineInv (pastOps : List EditOp) (m : StreamMachine) : Prop :=
  m.bank = runBank pastOps ∧
  ∀ id L, m.leases id = some L →
    (∃ pref, pref <+: pastOps ∧ L.pinGen = pref.length ∧ L.pinLive = coldLive pref) ∧
    (∀ s ∈ L.fired, s ∈ L.pinLive) ∧
    (L.status = .active → ∀ s ∈ L.fired, s ∈ m.bank.live ∧ s ∉ m.bank.dead) ∧
    (∀ sid, L.status = .revoked sid → EditOp.excise sid ∈ pastOps ∧ sid ∈ L.fired)

private theorem runBank_snoc (ops : List EditOp) (op : EditOp) :
    runBank (ops ++ [op]) = applyEdit (runBank ops) op := by
  unfold runBank runBankFrom
  rw [List.foldl_append]
  rfl

private theorem stepMachine_preserves (coldStream : Nat → List Nat → List Nat)
    (pastOps : List EditOp) (m : StreamMachine) (cmd : StreamCmd)
    (hInv : MachineInv pastOps m) :
    let res := stepMachine coldStream m cmd
    let pastOps' := pastOps ++ editOpsOf [cmd]
    MachineInv pastOps' res.1 ∧
    (∀ id g toks, StreamEvent.completed id g toks ∈ res.2 →
      ∃ L pref, m.leases id = some L ∧ L.status = .active ∧
        pref <+: pastOps' ∧ g = pref.length ∧
        L.pinLive = coldLive pref ∧ toks = coldStream id (coldLive pref) ∧
        (∀ s ∈ L.fired, s ∈ res.1.bank.live ∧ s ∉ res.1.bank.dead)) ∧
    (∀ id tok, StreamEvent.flushed id tok ∈ res.2 →
      ∃ L pref, m.leases id = some L ∧ L.status = .active ∧
        pref <+: pastOps' ∧ (coldStream id (coldLive pref))[L.emitted]? = some tok) ∧
    (∀ id sid pre, StreamEvent.revoked id sid pre ∈ res.2 →
      ∃ L pref, m.leases id = some L ∧ L.status = .revoked sid ∧
        pref <+: pastOps' ∧ EditOp.excise sid ∈ pastOps' ∧
        pre = (coldStream id (coldLive pref)).take L.emitted) := by
  obtain ⟨hBank, hLeases⟩ := hInv
  cases cmd with
  | openStream id fired =>
    have hOps : pastOps ++ editOpsOf [.openStream id fired] = pastOps := by simp [editOpsOf]
    dsimp only
    rw [hOps]
    cases hSlot : m.leases id with
    | some L =>
      simp only [stepMachine, hSlot]
      refine ⟨⟨hBank, hLeases⟩, ?_, ?_, ?_⟩
      · intro _ _ _ h; cases h
      · intro _ _ h; cases h
      · intro _ _ _ h; cases h
    | none =>
      simp only [stepMachine, hSlot]
      refine ⟨⟨hBank, ?_⟩, ?_, ?_, ?_⟩
      · intro j L' hL'
        by_cases hji : j = id
        · subst hji
          simp only [↓reduceIte, Option.some.injEq] at hL'
          subst hL'
          obtain ⟨hBInv, _, _, _⟩ := runBankFrom_spec pastOps initialBank initialBank_inv
          have hBankCold := bank_hot_eq_cold pastOps
          refine ⟨⟨pastOps, List.prefix_refl pastOps, ?_, ?_⟩, ?_, ?_, ?_⟩
          · rw [hBank, hBankCold]; rfl
          · rw [hBank, hBankCold]; rfl
          · intro s hs
            rw [mem_canonSet, List.mem_filter] at hs
            exact List.contains_iff_mem.mp hs.2
          · intro _ s hs
            rw [mem_canonSet, List.mem_filter] at hs
            have hIn : s ∈ m.bank.live := List.contains_iff_mem.mp hs.2
            rw [hBank] at hIn ⊢
            exact ⟨hIn, hBInv.2.2 s hIn⟩
          · intro _ hcontra; cases hcontra
        · simp only [hji, ↓reduceIte] at hL'
          exact hLeases j L' hL'
      · intro _ _ _ h; cases h
      · intro _ _ h; cases h
      · intro _ _ _ h; cases h
  | flushNext id =>
    have hOps : pastOps ++ editOpsOf [.flushNext id] = pastOps := by simp [editOpsOf]
    dsimp only
    rw [hOps]
    cases hSlot : m.leases id with
    | none =>
      simp only [stepMachine, hSlot]
      refine ⟨⟨hBank, hLeases⟩, ?_, ?_, ?_⟩
      · intro _ _ _ h; cases h
      · intro _ _ h; cases h
      · intro _ _ _ h; cases h
    | some L =>
      cases hStat : L.status with
      | completed =>
        simp only [stepMachine, hSlot, hStat]
        refine ⟨⟨hBank, hLeases⟩, ?_, ?_, ?_⟩
        · intro _ _ _ h; cases h
        · intro _ _ h; cases h
        · intro _ _ _ h; cases h
      | revoked sid =>
        simp only [stepMachine, hSlot, hStat]
        refine ⟨⟨hBank, hLeases⟩, ?_, ?_, ?_⟩
        · intro _ _ _ h; cases h
        · intro _ _ h; cases h
        · intro _ _ _ h; cases h
      | active =>
        cases hTok : (coldStream id L.pinLive)[L.emitted]? with
        | none =>
          simp only [stepMachine, hSlot, hStat, hTok]
          refine ⟨⟨hBank, hLeases⟩, ?_, ?_, ?_⟩
          · intro _ _ _ h; cases h
          · intro _ _ h; cases h
          · intro _ _ _ h; cases h
        | some tok =>
          simp only [stepMachine, hSlot, hStat, hTok]
          obtain ⟨⟨pref, hPref, hPG, hPL⟩, hSub, hAct, hRev⟩ := hLeases id L hSlot
          refine ⟨⟨hBank, ?_⟩, ?_, ?_, ?_⟩
          · intro j L' hL'
            by_cases hji : j = id
            · subst hji
              simp only [↓reduceIte, Option.some.injEq] at hL'
              subst hL'
              exact ⟨⟨pref, hPref, hPG, hPL⟩, hSub, fun _ => hAct hStat, fun _ hc => by cases hc⟩
            · simp only [hji, ↓reduceIte] at hL'
              exact hLeases j L' hL'
          · intro _ _ _ h; simp at h
          · intro id' tok' hMem
            simp only [List.mem_singleton, StreamEvent.flushed.injEq] at hMem
            rcases hMem with ⟨rfl, rfl⟩
            refine ⟨L, pref, hSlot, hStat, hPref, ?_⟩
            rw [← hPL]
            exact hTok
          · intro _ _ _ h; simp at h
  | finishStream id =>
    have hOps : pastOps ++ editOpsOf [.finishStream id] = pastOps := by simp [editOpsOf]
    dsimp only
    rw [hOps]
    cases hSlot : m.leases id with
    | none =>
      simp only [stepMachine, hSlot]
      refine ⟨⟨hBank, hLeases⟩, ?_, ?_, ?_⟩
      · intro _ _ _ h; cases h
      · intro _ _ h; cases h
      · intro _ _ _ h; cases h
    | some L =>
      cases hStat : L.status with
      | completed =>
        simp only [stepMachine, hSlot, hStat]
        refine ⟨⟨hBank, hLeases⟩, ?_, ?_, ?_⟩
        · intro _ _ _ h; cases h
        · intro _ _ h; cases h
        · intro _ _ _ h; cases h
      | revoked sid =>
        simp only [stepMachine, hSlot, hStat]
        obtain ⟨⟨pref, hPref, hPG, hPL⟩, _, _, hRev⟩ := hLeases id L hSlot
        obtain ⟨hEx, _⟩ := hRev sid hStat
        refine ⟨⟨hBank, hLeases⟩, ?_, ?_, ?_⟩
        · intro _ _ _ h; simp at h
        · intro _ _ h; simp at h
        · intro id' sid' pre' hMem
          simp only [List.mem_singleton, StreamEvent.revoked.injEq] at hMem
          rcases hMem with ⟨rfl, rfl, rfl⟩
          exact ⟨L, pref, hSlot, hStat, hPref, hEx, by rw [hPL]⟩
      | active =>
        simp only [stepMachine, hSlot, hStat]
        obtain ⟨⟨pref, hPref, hPG, hPL⟩, hSub, hAct, _⟩ := hLeases id L hSlot
        refine ⟨⟨hBank, ?_⟩, ?_, ?_, ?_⟩
        · intro j L' hL'
          by_cases hji : j = id
          · subst hji
            simp only [↓reduceIte, Option.some.injEq] at hL'
            subst hL'
            refine ⟨⟨pref, hPref, hPG, hPL⟩, hSub, ?_, ?_⟩
            · intro hc; cases hc
            · intro _ hc; cases hc
          · simp only [hji, ↓reduceIte] at hL'
            exact hLeases j L' hL'
        · intro id' g' toks' hMem
          simp only [List.mem_singleton, StreamEvent.completed.injEq] at hMem
          rcases hMem with ⟨rfl, rfl, rfl⟩
          exact ⟨L, pref, hSlot, hStat, hPref, hPG, hPL, by rw [hPL], hAct hStat⟩
        · intro _ _ h; simp at h
        · intro _ _ _ h; simp at h
  | enroll sid =>
    have hOps : editOpsOf [.enroll sid] = [.enroll sid] := rfl
    simp only [stepMachine, hOps]
    have hBank' : applyEdit m.bank (.enroll sid) = runBank (pastOps ++ [.enroll sid]) := by
      rw [runBank_snoc, hBank]
    refine ⟨⟨hBank', ?_⟩, ?_, ?_, ?_⟩
    · intro j L hL
      obtain ⟨⟨pref, hPref, hPG, hPL⟩, hSub, hAct, hRev⟩ := hLeases j L hL
      refine ⟨⟨pref, hPref.trans (List.prefix_append pastOps _), hPG, hPL⟩, hSub, ?_, ?_⟩
      · intro hA s hs
        obtain ⟨hInL, hNotD⟩ := hAct hA s hs
        dsimp only [applyEdit]
        cases m.bank.dead.contains sid with
        | true => simp [hInL, hNotD]
        | false => simp [mem_insertNat, hInL, hNotD]
      · intro rsid hR
        obtain ⟨hEx, hF⟩ := hRev rsid hR
        exact ⟨List.mem_append_left _ hEx, hF⟩
    · intro _ _ _ h; cases h
    · intro _ _ h; cases h
    · intro _ _ _ h; cases h
  | excise sid =>
    have hOps : editOpsOf [.excise sid] = [.excise sid] := rfl
    simp only [stepMachine, hOps]
    have hBank' : applyEdit m.bank (.excise sid) = runBank (pastOps ++ [.excise sid]) := by
      rw [runBank_snoc, hBank]
    refine ⟨⟨hBank', ?_⟩, ?_, ?_, ?_⟩
    · intro j L' hL'
      cases hSlot : m.leases j with
      | none => simp [hSlot] at hL'
      | some L =>
        simp only [hSlot] at hL'
        obtain ⟨⟨pref, hPref, hPG, hPL⟩, hSub, hAct, hRev⟩ := hLeases j L hSlot
        cases hStat : L.status with
        | completed =>
          simp only [hStat, Option.some.injEq] at hL'
          subst hL'
          refine ⟨⟨pref, hPref.trans (List.prefix_append pastOps _), hPG, hPL⟩, hSub, ?_, ?_⟩
          · intro hc; rw [hStat] at hc; cases hc
          · intro rsid hR; rw [hStat] at hR; cases hR
        | revoked rsid =>
          simp only [hStat, Option.some.injEq] at hL'
          subst hL'
          refine ⟨⟨pref, hPref.trans (List.prefix_append pastOps _), hPG, hPL⟩, hSub, ?_, ?_⟩
          · intro hc; rw [hStat] at hc; cases hc
          · intro rsid' hR
            obtain ⟨hEx, hF⟩ := hRev rsid' hR
            exact ⟨List.mem_append_left _ hEx, hF⟩
        | active =>
          simp only [hStat] at hL'
          cases hHit : L.fired.contains sid with
          | true =>
            simp only [hHit, ↓reduceIte, Option.some.injEq] at hL'
            subst hL'
            refine ⟨⟨pref, hPref.trans (List.prefix_append pastOps _), hPG, hPL⟩, hSub, ?_, ?_⟩
            · intro hc; cases hc
            · intro rsid hR
              cases hR
              exact ⟨List.mem_append_right _ (List.mem_singleton.mpr rfl),
                List.contains_iff_mem.mp hHit⟩
          | false =>
            simp only [hHit, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hL'
            subst hL'
            refine ⟨⟨pref, hPref.trans (List.prefix_append pastOps _), hPG, hPL⟩, hSub, ?_, ?_⟩
            · intro _ s hs
              obtain ⟨hInL, hNotD⟩ := hAct hStat s hs
              have hNe : s ≠ sid := by
                intro heq
                subst heq
                have := List.contains_iff_mem.mpr hs
                rw [hHit] at this
                cases this
              unfold applyEdit
              refine ⟨List.mem_filter.mpr ⟨hInL, by simp [hNe]⟩, ?_⟩
              intro hInD
              rcases (mem_insertNat sid s m.bank.dead).mp hInD with rfl | hd
              · exact hNe rfl
              · exact hNotD hd
            · intro rsid hR; rw [hStat] at hR; cases hR
    · intro _ _ _ h; cases h
    · intro _ _ h; cases h
    · intro _ _ _ h; cases h

private theorem runMachineFrom_preserves (coldStream : Nat → List Nat → List Nat)
    (cmds : List StreamCmd) (pastOps : List EditOp) (m : StreamMachine)
    (hInv : MachineInv pastOps m) :
    let res := runMachineFrom coldStream m cmds
    let allOps := pastOps ++ editOpsOf cmds
    MachineInv allOps res.1 ∧
    (∀ id g toks, StreamEvent.completed id g toks ∈ res.2 →
      ∃ pref, pref <+: allOps ∧ g = pref.length ∧ toks = coldStream id (coldLive pref)) ∧
    (∀ id tok, StreamEvent.flushed id tok ∈ res.2 →
      ∃ (pref : List EditOp) (idx : Nat), pref <+: allOps ∧ (coldStream id (coldLive pref))[idx]? = some tok) ∧
    (∀ id sid pre, StreamEvent.revoked id sid pre ∈ res.2 →
      ∃ pref n, pref <+: allOps ∧ EditOp.excise sid ∈ allOps ∧
        pre = (coldStream id (coldLive pref)).take n) := by
  induction cmds generalizing pastOps m with
  | nil =>
    simp only [runMachineFrom, editOpsOf, List.append_nil]
    refine ⟨hInv, ?_, ?_, ?_⟩
    · intro _ _ _ h; cases h
    · intro _ _ h; cases h
    · intro _ _ _ h; cases h
  | cons c cs ih =>
    have hOpsSplit : pastOps ++ editOpsOf (c :: cs) = (pastOps ++ editOpsOf [c]) ++ editOpsOf cs := by
      have hc : c :: cs = [c] ++ cs := rfl
      rw [hc, editOpsOf_append, List.append_assoc]
    obtain ⟨hStepInv, hStepComp, hStepFlush, hStepRev⟩ :=
      stepMachine_preserves coldStream pastOps m c hInv
    obtain ⟨hTailInv, hTailComp, hTailFlush, hTailRev⟩ :=
      ih (pastOps ++ editOpsOf [c]) (stepMachine coldStream m c).1 hStepInv
    simp only [runMachineFrom]
    rw [hOpsSplit]
    refine ⟨hTailInv, ?_, ?_, ?_⟩
    · intro id g toks hMem
      rcases List.mem_append.mp hMem with h1 | h2
      · obtain ⟨_, pref, _, _, hPref, hG, _, hToks, _⟩ := hStepComp id g toks h1
        exact ⟨pref, hPref.trans (List.prefix_append _ _), hG, hToks⟩
      · exact hTailComp id g toks h2
    · intro id tok hMem
      rcases List.mem_append.mp hMem with h1 | h2
      · obtain ⟨L, pref, _, _, hPref, hTok⟩ := hStepFlush id tok h1
        exact ⟨pref, L.emitted, hPref.trans (List.prefix_append _ _), hTok⟩
      · exact hTailFlush id tok h2
    · intro id sid pre hMem
      rcases List.mem_append.mp hMem with h1 | h2
      · obtain ⟨L, pref, _, _, hPref, hEx, hPre⟩ := hStepRev id sid pre h1
        exact ⟨pref, L.emitted, hPref.trans (List.prefix_append _ _),
          List.mem_append_left _ hEx, hPre⟩
      · exact hTailRev id sid pre h2

/-- **Stream Epoch-Lease Linearizability (`F7-B04` Main Fix Theorem):**
For EVERY concurrent multi-stream SSE trace `cmds` interleaving stream opens, token flushes,
completions, skill enrollments, and sticky `C*` excisions:
  1. **Snapshot Linearizability (Zero Frankenstein Splicing):** Every `.completed id g toks` event
     equals `coldStream id (coldLive pref)` for an exact Cold epoch `pref <+: editOpsOf cmds`,
  2. **Per-Token Wire Purity:** Every `.flushed id tok` token crossing the wire belongs faithfully
     to that stream's pinned Cold epoch,
  3. **Revocation Integrity:** Every `.revoked id sid pre` frame corresponds to an actual excision
     of `sid` and carries a clean pre-cut prefix of its pinned Cold epoch (zero cross-epoch splice). -/
theorem epoch_lease_linearizable (coldStream : Nat → List Nat → List Nat)
    (cmds : List StreamCmd) :
    (∀ id g toks, StreamEvent.completed id g toks ∈ traceStream coldStream cmds →
      ∃ pref, pref <+: editOpsOf cmds ∧ g = pref.length ∧ toks = coldStream id (coldLive pref)) ∧
    (∀ id tok, StreamEvent.flushed id tok ∈ traceStream coldStream cmds →
      ∃ (pref : List EditOp) (idx : Nat), pref <+: editOpsOf cmds ∧ (coldStream id (coldLive pref))[idx]? = some tok) ∧
    (∀ id sid pre, StreamEvent.revoked id sid pre ∈ traceStream coldStream cmds →
      ∃ pref n, pref <+: editOpsOf cmds ∧ EditOp.excise sid ∈ editOpsOf cmds ∧
        pre = (coldStream id (coldLive pref)).take n) := by
  have hInit : MachineInv [] initialMachine := ⟨rfl, fun _ _ h => nomatch h⟩
  obtain ⟨_, hC, hF, hR⟩ := runMachineFrom_preserves coldStream cmds [] initialMachine hInit
  simpa [traceStream] using And.intro hC (And.intro hF hR)

/-- **Disjoint-Continuation Exact `Hot == Cold` at Completion:**
When `coldStream id` is frame-independent of non-fired live skills (adding or removing skills
outside `L.fired` does not alter `coldStream id`), finishing an active stream after ANY prefix
`cmds` completes bit-for-bit equal to the CURRENT post-excision Cold model `coldLive (editOpsOf cmds)`. -/
theorem epoch_lease_disjoint_hot_eq_cold (coldStream : Nat → List Nat → List Nat)
    (cmds : List StreamCmd) (id : Nat) (L : StreamLease)
    (hSlot : (runMachine coldStream cmds).leases id = some L)
    (hAct : L.status = .active)
    (hFrame : ∀ lv, (∀ s ∈ L.fired, s ∈ lv) → coldStream id lv = coldStream id L.pinLive) :
    (stepMachine coldStream (runMachine coldStream cmds) (.finishStream id)).2 =
      [.completed id L.pinGen (coldStream id (coldLive (editOpsOf cmds)))] := by
  have hInit : MachineInv [] initialMachine := ⟨rfl, fun _ _ h => nomatch h⟩
  obtain ⟨⟨hBank, hLeases⟩, _, _, _⟩ :=
    runMachineFrom_preserves coldStream cmds [] initialMachine hInit
  obtain ⟨_, _, hSurv, _⟩ := hLeases id L hSlot
  have hAllIn : ∀ s ∈ L.fired, s ∈ coldLive (editOpsOf cmds) := by
    intro s hs
    have hIn : s ∈ (runMachine coldStream cmds).bank.live := (hSurv hAct s hs).1
    have hEq : (runMachine coldStream cmds).bank = coldBank (editOpsOf cmds) := by
      rw [show (runMachine coldStream cmds).bank = runBank (editOpsOf cmds) from hBank,
          bank_hot_eq_cold]
    rw [hEq] at hIn
    exact hIn
  have hColdEq : coldStream id (coldLive (editOpsOf cmds)) = coldStream id L.pinLive :=
    hFrame (coldLive (editOpsOf cmds)) hAllIn
  simp [stepMachine, hSlot, hAct, hColdEq]

/-- **Zero Post-Excision Token Emission (Permanent Revocation Fence):**
Once lease `id` is `.revoked sid`, NO subsequent command sequence `rest` can ever flush another
token (`StreamEvent.flushed id _`) or complete (`StreamEvent.completed id _ _`) stream `id`, and
its `emitted` counter and `.revoked sid` status remain permanently frozen! -/
theorem no_post_excision_token_flush (coldStream : Nat → List Nat → List Nat)
    (m : StreamMachine) (id sid : Nat) (L : StreamLease)
    (hSlot : m.leases id = some L) (hRev : L.status = .revoked sid) :
    ∀ rest : List StreamCmd,
      (runMachineFrom coldStream m rest).1.leases id = some L ∧
      (∀ tok, StreamEvent.flushed id tok ∉ (runMachineFrom coldStream m rest).2) ∧
      (∀ g toks, StreamEvent.completed id g toks ∉ (runMachineFrom coldStream m rest).2)
  | [] => by
    simp [runMachineFrom, hSlot]
  | c :: cs => by
    have hStep : (stepMachine coldStream m c).1.leases id = some L ∧
        (∀ tok, StreamEvent.flushed id tok ∉ (stepMachine coldStream m c).2) ∧
        (∀ g toks, StreamEvent.completed id g toks ∉ (stepMachine coldStream m c).2) := by
      cases c with
      | openStream j fired =>
        by_cases hji : j = id
        · subst hji; simp [stepMachine, hSlot]
        · simp [stepMachine]
          cases m.leases j <;> simp [hSlot, Ne.symm hji]
      | flushNext j =>
        by_cases hji : j = id
        · subst hji; simp [stepMachine, hSlot, hRev]
        · cases hJ : m.leases j with
          | none => simp [stepMachine, hJ, hSlot]
          | some Lj =>
            cases hSj : Lj.status with
            | active =>
              cases hTk : (coldStream j Lj.pinLive)[Lj.emitted]? with
              | none => simp [stepMachine, hJ, hSj, hTk, hSlot]
              | some tok => simp [stepMachine, hJ, hSj, hTk, hSlot, Ne.symm hji]
            | completed => simp [stepMachine, hJ, hSj, hSlot]
            | revoked _ => simp [stepMachine, hJ, hSj, hSlot]
      | finishStream j =>
        by_cases hji : j = id
        · subst hji; simp [stepMachine, hSlot, hRev]
        · cases hJ : m.leases j with
          | none => simp [stepMachine, hJ, hSlot]
          | some Lj =>
            cases hSj : Lj.status with
            | active => simp [stepMachine, hJ, hSj, hSlot, Ne.symm hji]
            | completed => simp [stepMachine, hJ, hSj, hSlot]
            | revoked _ => simp [stepMachine, hJ, hSj, hSlot]
      | enroll _ => simp [stepMachine, hSlot]
      | excise _ => simp [stepMachine, hSlot, hRev]
    obtain ⟨hSlot1, hF1, hC1⟩ := hStep
    obtain ⟨hSlot2, hF2, hC2⟩ := no_post_excision_token_flush coldStream
      (stepMachine coldStream m c).1 id sid L hSlot1 hRev cs
    simp only [runMachineFrom]
    refine ⟨hSlot2, ?_, ?_⟩
    · intro tok hMem
      rcases List.mem_append.mp hMem with h1 | h2
      · exact hF1 tok h1
      · exact hF2 tok h2
    · intro g toks hMem
      rcases List.mem_append.mp hMem with h1 | h2
      · exact hC1 g toks h1
      · exact hC2 g toks h2

/-- Translate bank edit ops into concurrent stream commands. -/
def liftEdits : List EditOp → List StreamCmd
  | [] => []
  | .enroll s :: rest => .enroll s :: liftEdits rest
  | .excise s :: rest => .excise s :: liftEdits rest

private theorem lease_after_edits (coldStream : Nat → List Nat → List Nat)
    (id : Nat) (edits : List EditOp) :
    ∀ (m : StreamMachine) (L : StreamLease),
      m.leases id = some L → L.status = .active →
      ((∀ k ∈ tombstonesOf edits, k ∉ L.fired) →
        (runMachineFrom coldStream m (liftEdits edits)).1.leases id = some L) ∧
      ((∃ k ∈ tombstonesOf edits, k ∈ L.fired) →
        ∃ sid, (runMachineFrom coldStream m (liftEdits edits)).1.leases id =
          some { L with status := .revoked sid }) := by
  induction edits with
  | nil =>
    intro m L hSlot _
    refine ⟨fun _ => hSlot, fun ⟨k, hk, _⟩ => nomatch hk⟩
  | cons op rest ih =>
    intro m L hSlot hAct
    cases op with
    | enroll s =>
      have hStep : (stepMachine coldStream m (.enroll s)).1.leases id = some L := hSlot
      simpa [liftEdits, runMachineFrom, tombstonesOf] using
        ih (stepMachine coldStream m (.enroll s)).1 L hStep hAct
    | excise s =>
      by_cases hHit : s ∈ L.fired
      · have hC : L.fired.contains s = true := List.contains_iff_mem.mpr hHit
        have hStep : (stepMachine coldStream m (.excise s)).1.leases id =
            some { L with status := .revoked s } := by
          dsimp only [stepMachine]
          rw [hSlot]
          dsimp only
          rw [hAct, hC]
          rfl
        have hStay := (no_post_excision_token_flush coldStream
          (stepMachine coldStream m (.excise s)).1 id s { L with status := .revoked s }
          hStep rfl (liftEdits rest)).1
        refine ⟨?_, ?_⟩
        · intro hDisj
          exact absurd hHit (hDisj s (by simp [tombstonesOf]))
        · intro _
          exact ⟨s, hStay⟩
      · have hC : L.fired.contains s = false := by
          cases hc : L.fired.contains s with
          | false => rfl
          | true => exact absurd (List.contains_iff_mem.mp hc) hHit
        have hStep : (stepMachine coldStream m (.excise s)).1.leases id = some L := by
          dsimp only [stepMachine]
          rw [hSlot]
          dsimp only
          rw [hAct, hC]
          rfl
        obtain ⟨ihOk, ihBad⟩ := ih (stepMachine coldStream m (.excise s)).1 L hStep hAct
        refine ⟨?_, ?_⟩
        · intro hDisj
          exact ihOk (fun k hk => hDisj k (by
            simp only [tombstonesOf, List.filterMap_cons, List.mem_cons]
            exact Or.inr hk))
        · rintro ⟨k, hk, hkf⟩
          simp only [tombstonesOf, List.filterMap_cons, List.mem_cons] at hk
          rcases hk with rfl | hk'
          · exact absurd hkf hHit
          · exact ihBad ⟨k, hk', hkf⟩

/-- **Sharp `Upper == Lower` Lease Continuation vs. Revocation Dichotomy (`iff`):**
For an active stream lease `L` at state `m` subject to any concurrent sequence of edits `edits`,
finishing stream `id` completes with `.completed id L.pinGen (coldStream id L.pinLive)` **if and
only if** every excised skill in `edits` is disjoint from `L.fired`. Otherwise it revokes with
`.revoked` and emits zero post-excision tokens! -/
theorem lease_completion_iff_disjoint (coldStream : Nat → List Nat → List Nat)
    (m : StreamMachine) (id : Nat) (L : StreamLease) (edits : List EditOp)
    (hSlot : m.leases id = some L) (hAct : L.status = .active) :
    (stepMachine coldStream (runMachineFrom coldStream m (liftEdits edits)).1 (.finishStream id)).2 =
        [.completed id L.pinGen (coldStream id L.pinLive)] ↔
      (∀ k ∈ tombstonesOf edits, k ∉ L.fired) := by
  obtain ⟨hOk, hBad⟩ := lease_after_edits coldStream id edits m L hSlot hAct
  constructor
  · intro hComp k hk hIn
    obtain ⟨sid, hRev⟩ := hBad ⟨k, hk, hIn⟩
    simp [stepMachine, hRev] at hComp
  · intro hDisj
    have hStill := hOk hDisj
    simp [stepMachine, hStill, hAct]

/-- An `UnlearnReceipt` for `sid` is clean at state `m` iff `sid` is absent from `m.bank.live` AND
no active SSE lease retains `sid` in its fired skill set. -/
def UnlearnReceiptClean (m : StreamMachine) (sid : Nat) : Prop :=
  sid ∉ m.bank.live ∧ ∀ id L, m.leases id = some L → L.status = .active → sid ∉ L.fired

/-- Active intersecting-lease predicate: at least one active SSE stream is currently serving `sid`. -/
def HasActiveIntersectingLease (m : StreamMachine) (sid : Nat) : Prop :=
  ∃ id L, m.leases id = some L ∧ L.status = .active ∧ sid ∈ L.fired

/-- Naive bank-only excision that updates `bank` without revoking intersecting active SSE leases. -/
def naiveExciseOnlyBank (m : StreamMachine) (sid : Nat) : StreamMachine :=
  ⟨applyEdit m.bank (.excise sid), m.leases⟩

/-- **Unconditional `UnlearnReceipt` Cleanliness under Fenced Excision:**
Immediately after `stepMachine coldStream m (.excise sid)`, `sid` is removed from `bank.live` AND
zero active leases retain `sid` in `fired` across ALL concurrent streams. -/
theorem unlearn_receipt_clean_after_excise (coldStream : Nat → List Nat → List Nat)
    (m : StreamMachine) (sid : Nat) :
    UnlearnReceiptClean (stepMachine coldStream m (.excise sid)).1 sid := by
  constructor
  · intro hIn
    dsimp only [stepMachine, applyEdit] at hIn
    have hNe := (List.mem_filter.mp hIn).2
    simp at hNe
  · intro id L hSlot hAct hIn
    dsimp only [stepMachine] at hSlot
    cases hOld : m.leases id with
    | none => simp [hOld] at hSlot
    | some L0 =>
      simp only [hOld] at hSlot
      cases hS0 : L0.status with
      | completed =>
        simp only [hS0, Option.some.injEq] at hSlot
        subst hSlot
        rw [hS0] at hAct
        cases hAct
      | revoked _ =>
        simp only [hS0, Option.some.injEq] at hSlot
        subst hSlot
        rw [hS0] at hAct
        cases hAct
      | active =>
        simp only [hS0] at hSlot
        cases hC : L0.fired.contains sid with
        | true =>
          simp only [hC, ↓reduceIte, Option.some.injEq] at hSlot
          subst hSlot
          cases hAct
        | false =>
          simp only [hC, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hSlot
          subst hSlot
          have := List.contains_iff_mem.mpr hIn
          rw [hC] at this
          cases this

/-- **Sharp `Upper == Lower` `UnlearnReceipt` Fence Characterization (`iff`):**
A bank-only excision (omitting active lease revocation) leaves a clean `UnlearnReceipt` for `sid`
**if and only if** no active SSE stream intersects `sid`. Thus active lease revocation (or bounded
lease drain prior to signing `UnlearnReceipt`) is both necessary and sufficient for post-excision
cleanliness. -/
theorem unlearn_receipt_fence_iff (m : StreamMachine) (sid : Nat) :
    UnlearnReceiptClean (naiveExciseOnlyBank m sid) sid ↔ ¬ HasActiveIntersectingLease m sid := by
  constructor
  · intro hClean ⟨id, L, hSlot, hAct, hIn⟩
    exact hClean.2 id L hSlot hAct hIn
  · intro hNone
    constructor
    · intro hIn
      dsimp only [naiveExciseOnlyBank, applyEdit] at hIn
      have hNe := (List.mem_filter.mp hIn).2
      simp at hNe
    · intro id L hSlot hAct hIn
      exact hNone ⟨id, L, hSlot, hAct, hIn⟩

/-- **Proverbs 30 Irreversible Pre-Cut TCP Wire Wall:**
If `emitted > 0` tokens from a nonempty Cold stream `s` were already flushed onto TCP BEFORE
`excise sid` arrived, the revoked emitted prefix `s.take emitted` is nonempty (`0 < (s.take emitted).length`)
and cannot be retroactively recalled from the client's socket. Epoch-lease revocation guarantees
zero *post-excision* token emission (`t ≥ t_cut`), NOT retroactive recall of pre-cut wire bytes. -/
theorem irreversible_precut_prefix_wall (s : List Nat) (emitted : Nat)
    (hEmit : 0 < emitted) (hNonEmpty : 0 < s.length) :
    0 < (s.take emitted).length := by
  rw [List.length_take]
  omega

/-- Concrete Cold stream generator for realizability witnesses:
  - Stream `1`: `[10, 20, 30]` when skill `7` is live, else `[10, 99, 88]`.
  - Stream `2`: `[50, 60]` when skill `5` is live, else `[50, 0]`.
  - Stream `10`: `[100, 101]` when skill `1` is live, else `[100, 0]`.
  - Stream `11`: `[200, 201]` when skill `2` is live, else `[200, 0]`. -/
def demoColdStream (streamId : Nat) (live : List Nat) : List Nat :=
  match streamId with
  | 1 => if live.contains 7 then [10, 20, 30] else [10, 99, 88]
  | 2 => if live.contains 5 then [50, 60] else [50, 0]
  | 10 => if live.contains 1 then [100, 101] else [100, 0]
  | 11 => if live.contains 2 then [200, 201] else [200, 0]
  | _ => []

/-- Nontrivial realizability witness #1 for `epoch_lease_linearizable` (Concurrent Disjoint vs.
Intersecting Streams):
Stream `1` fires `[3, 7]` and flushes `[10, 20]`; Stream `2` fires `[5]` and flushes `[50]`.
Mid-flight `excise 7` commits:
  - Stream `1` immediately revokes (`7 ∈ [3, 7]`): subsequent `flushNext 1` emits NOTHING (zero
    post-excision token, zero Frankenstein splice!), and `finishStream 1` emits `.revoked 1 7 [10, 20]`.
  - Stream `2` continues uninterrupted (`7 ∉ [5]`): flushes `60` and completes with `[50, 60]`,
    matching post-excision Cold survivor bank `[3, 5]` bit-for-bit! -/
theorem w_epoch_lease_concurrent_witness_1 :
    let cmds : List StreamCmd :=
      [.enroll 3, .enroll 5, .enroll 7,
       .openStream 1 [3, 7], .openStream 2 [5],
       .flushNext 1, .flushNext 1, .flushNext 2,
       .excise 7,
       .flushNext 1, .finishStream 1,
       .flushNext 2, .finishStream 2]
    traceStream demoColdStream cmds =
      [.flushed 1 10, .flushed 1 20, .flushed 2 50,
       .revoked 1 7 [10, 20],
       .flushed 2 60, .completed 2 3 [50, 60]] ∧
    demoColdStream 2 (coldLive (editOpsOf cmds)) = [50, 60] := by
  decide

/-- Nontrivial realizability witness #2 for `epoch_lease_linearizable` (Revocation Permanence
Under Sticky `C*` Re-Enrollment Attempt):
Stream `10` fires `[1]` and flushes `100`. Then `excise 1` commits, followed by an attempted
resurrection `enroll 1`. Stream `10` stays permanently revoked (subsequent `flushNext 10` emits
nothing; `finishStream 10` emits `.revoked 10 1 [100]`), while Stream `11` on surviving skill `2`
completes cleanly matching Cold `[2]`. -/
theorem w_epoch_lease_sticky_resurrection_witness_2 :
    let cmds : List StreamCmd :=
      [.enroll 1, .enroll 2,
       .openStream 10 [1], .flushNext 10,
       .excise 1, .enroll 1,
       .flushNext 10, .finishStream 10,
       .openStream 11 [2], .flushNext 11, .flushNext 11, .finishStream 11]
    traceStream demoColdStream cmds =
      [.flushed 10 100, .revoked 10 1 [100],
       .flushed 11 200, .flushed 11 201, .completed 11 4 [200, 201]] ∧
    (runMachine demoColdStream cmds).bank.live = [2] ∧
    demoColdStream 11 (coldLive (editOpsOf cmds)) = [200, 201] := by
  decide

end StreamEpochLease

/-! ## Section 5: Unified Frontier Drop-In Composition Theorem (`V9-M40`) -/

/-- **Unified `V9-M40` Frontier Drop-In Invariant:**
Simultaneously certifies all three Domain F7 closed-API streaming pillars for any concurrent
command trace `cmds`, any permutation `ops'` of its edit log `editOpsOf cmds`, any proxy config
`cfg`, any query `query`, and any digest function `sha`:
  1. Control-Plane `Hot == Cold` (`DelSHA == 0`) & `k!` order invariance with immutable Zone-A
     `SAFETY` prefix dominance,
  2. Two-Zone content-addressed provider cache fence (`zoneAKey` immutable, `zoneBKey` exact
     `Hot == Cold` & `k!`, zero ghost retention of tombstoned skills),
  3. Concurrent SSE epoch-lease linearizability (every completed stream equals a genuine Cold
     epoch from the trace, with zero Frankenstein splicing). -/
theorem v9m40_unified_dropin_invariant
    (cfg : ProxyConfig) (coldStream : Nat → List Nat → List Nat)
    (cmds : List StreamCmd) (ops' : List EditOp) (query : List Nat)
    (sha : ControlPlaneFrame → Nat)
    (hPerm : (editOpsOf cmds).Perm ops') :
    let m := runMachine coldStream cmds
    -- (1) Control-plane Hot == Cold, k! invariance, and SAFETY prefix dominance
    controlWire cfg m.bank.live query = controlWire cfg (coldLive ops') query ∧
    sha (controlWire cfg m.bank.live query) = sha (controlWire cfg (coldLive ops') query) ∧
    cfg.zoneA <+: assembledPrompt cfg m.bank.live query ∧
    -- (2) Two-Zone provider cache fence: Zone-A immutable + Zone-B exact Hot == Cold
    (buildCacheHandle cfg m.bank.live).zoneAKey = cfg.zoneA ∧
    buildCacheHandle cfg m.bank.live = buildCacheHandle cfg (coldLive ops') ∧
    -- (3) Multi-stream SSE epoch-lease linearizability (zero Frankenstein splicing)
    (∀ id g toks, StreamEvent.completed id g toks ∈ traceStream coldStream cmds →
      ∃ pref, pref <+: editOpsOf cmds ∧ g = pref.length ∧
        toks = coldStream id (coldLive pref)) := by
  have hInit : MachineInv [] initialMachine := ⟨rfl, fun _ _ h => nomatch h⟩
  obtain ⟨⟨hBank, _⟩, _, _, _⟩ :=
    runMachineFrom_preserves coldStream cmds [] initialMachine hInit
  have hBankEq : (runMachine coldStream cmds).bank = runBank (editOpsOf cmds) := by
    simpa [runMachine] using hBank
  obtain ⟨hCtrl, hSha⟩ := control_plane_hot_eq_cold cfg query (editOpsOf cmds) ops' hPerm sha
  obtain ⟨hPref, _⟩ := control_wire_safety_prefix_dominance cfg (editOpsOf cmds) query
  obtain ⟨hZA, hCache, _⟩ := content_addressed_cache_fence_exact cfg (editOpsOf cmds) ops' hPerm
  obtain ⟨hLin, _, _⟩ := epoch_lease_linearizable coldStream cmds
  dsimp only
  rw [hBankEq]
  exact ⟨hCtrl, hSha, hPref, hZA, hCache, hLin⟩

end V9M40

#print axioms V9M40.mem_insertNat
#print axioms V9M40.insertNat_strictSorted
#print axioms V9M40.canonSet_strictSorted
#print axioms V9M40.mem_canonSet
#print axioms V9M40.strictSorted_eq_of_mem_iff
#print axioms V9M40.canonSet_eq_iff
#print axioms V9M40.canonSet_perm_invariant
#print axioms V9M40.canonSet_filter_comm
#print axioms V9M40.sticky_cstar_no_resurrection
#print axioms V9M40.bank_hot_eq_cold
#print axioms V9M40.bank_perm_invariant
#print axioms V9M40.serializeZoneB_injective
#print axioms V9M40.data_plane_delsha_nonzero
#print axioms V9M40.data_plane_delsha_impossible
#print axioms V9M40.control_plane_hot_eq_cold
#print axioms V9M40.control_wire_safety_prefix_dominance
#print axioms V9M40.control_plane_equiv_iff_same_survivors
#print axioms V9M40.w_control_plane_perm_and_excise_witness_1
#print axioms V9M40.w_control_plane_safety_dominance_witness_2
#print axioms V9M40.provider_cache_stale_handle_leaks
#print axioms V9M40.naive_flat_prefix_cache_thrash
#print axioms V9M40.content_addressed_cache_fence_exact
#print axioms V9M40.cache_handle_unchanged_iff
#print axioms V9M40.w_cache_fence_disjoint_hit_witness_1
#print axioms V9M40.w_cache_fence_active_rotate_witness_2
#print axioms V9M40.torn_stream_splice_not_cold
#print axioms V9M40.torn_stream_splice_general_obstruction
#print axioms V9M40.epoch_lease_linearizable
#print axioms V9M40.epoch_lease_disjoint_hot_eq_cold
#print axioms V9M40.no_post_excision_token_flush
#print axioms V9M40.lease_completion_iff_disjoint
#print axioms V9M40.unlearn_receipt_clean_after_excise
#print axioms V9M40.unlearn_receipt_fence_iff
#print axioms V9M40.irreversible_precut_prefix_wall
#print axioms V9M40.w_epoch_lease_concurrent_witness_1
#print axioms V9M40.w_epoch_lease_sticky_resurrection_witness_2
#print axioms V9M40.v9m40_unified_dropin_invariant
