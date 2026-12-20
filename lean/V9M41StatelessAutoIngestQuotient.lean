/-!
# V9-M41 · Stateless pure-functorial `ai.learn(raw_text)` extraction ledger,
#          scope-erasure quarantine and canonical `k!` prompt wire

Jubilee AI v9.0 · Operation Frontier Drop-In · Stage-2 formal verification miner V9-M41
(Claude, Domain F7). Pure `Init` (no Mathlib, no Std). `set_option autoImplicit false`.
No proof holes, no user-declared axioms, no kernel-bypassing evaluation, no compiler overrides.

Fuses Claude Stage-1 F7-B06 / F7-B07 / F7-B10 with Track-B Stage-1 F7-B05 / F7-B06.

## Model
* A raw document is its content hash `d : Nat`.
* An extraction is a `Rule` = `(scope?, precondition, key, value, priority)`. `scope = none`
  means the extractor was unsure of the scope (an *erased* scope).
* A **stateless** extractor is a plain function `Extractor := Nat → Option Rule`: its output on
  a record depends on that record only, never on the live bank. `none` sends the record to the
  staging nursery (quarantine) instead of `D_serve`.
* The hot path writes an **extraction ledger** keyed by raw-record hash; the cold rebuild
  replays the ledger and only calls today's extractor for records it has never seen.
* Priorities follow `ConflictArbitrationVerified`: `GLOBAL 1 ≺ REPO 2 ≺ HOTFIX 3`; the wire
  reserves tier `4` for the audited `SAFETY` block.

## §1 Obstructions (why naive drop-in fails)
* `stateful_extractor_breaks_perm_and_hot_cold` — a bank-conditioned alias extractor breaks
  `k!` AND leaves an excised record's alias baked into a survivor (`DelSHA ≠ 0`).
* `reextract_breaks_hot_cold` + `naive_cold_iff_no_drift` — a cold rebuild that re-extracts is
  correct **iff** the provider did not drift on any ingested record (sharp `iff`).
* `uncapped_extractor_escalates` — prose such as `[URGENT]` reaches the SAFETY block when the
  caller cap is not strictly below SAFETY; sharp: `cap_blocks_safety_iff`.
* `insertion_order_prompt_breaks_kfact` — insertion-order serialization changes wire bytes.
* `naive_scope_wrong` + `scope_erasure_substitution_wall` + `quarantine_abstain_necessary`.

## §2–§4 Fixes
* `stateless_ingest_hot_eq_cold` — excise-in-place (hot) equals ledger replay of the survivors
  with **any** later extractor (cold): `Hot == Cold`, `DelSHA == 0`, drift-proof.
* `stateless_ingest_perm_invariant` — `k!` invariance of state and wire bytes, any extractor.
* `priority_cap_enforced`, `learned_below_safety`, `learned_never_in_safety_block`,
  `tombstone_sticky` (sticky `C*`).
* `safe_correct_or_abstain` — erasure-sound quarantine resolver.
* `canon_perm_invariant`, `canon_lossless`, `canon_wire_lossless`, `canon_safety_first`.
-/

set_option autoImplicit false

namespace Jubilee.V9.M41

/-! ## §0 · Tiers, rules, extractors -/

/-- Arbitration tiers as in `ConflictArbitrationVerified` (`HOTFIX ≻ REPO ≻ GLOBAL`). -/
def TIER_GLOBAL : Nat := 1
def TIER_REPO : Nat := 2
def TIER_HOTFIX : Nat := 3
/-- The wire reserves the tier strictly above every arbitration tier for the audited SAFETY block. -/
def TIER_SAFETY : Nat := 4

/-- One extracted rule. `scope = none` records an erased (uncertain) scope. -/
structure Rule where
  scope : Option Nat
  pre : Nat
  key : Nat
  val : Nat
  prio : Nat
  deriving DecidableEq, Repr

/-- A stateless extractor: raw-record content hash ↦ rule; `none` = staging-nursery quarantine. -/
abbrev Extractor := Nat → Option Rule

/-- Extraction ledger: one entry per raw record, keyed by its content hash. -/
abbrev Ledger := List (Nat × Option Rule)

/-- Caller-authenticated priority ceiling: never raises, only clamps. -/
def capRule (cap : Nat) (r : Rule) : Rule := { r with prio := min r.prio cap }

/-- Wire encoding of the optional scope (`none ↦ 0`, `some s ↦ s + 1`). -/
def encodeScope : Option Nat → Nat
  | none => 0
  | some s => s + 1

/-- Fixed-width framed encoding of one rule on the closed-API prompt wire. -/
def encode (r : Rule) : List Nat :=
  [9001, r.prio, encodeScope r.scope, r.pre, r.key, r.val, 9002]

/-- Hot-time extractor. Doc 1 says `[URGENT]` (HOTFIX); doc 3 is ambiguous prose (quarantined). -/
def exHot : Extractor := fun d =>
  if d = 3 then none
  else some ⟨some (d % 3), 0, d, 10 * d, if d = 1 then TIER_HOTFIX else TIER_GLOBAL⟩

/-- The same extractor after a silent provider update: it now drops the scope of doc 2. -/
def exDrift : Extractor := fun d =>
  if d = 2 then some ⟨none, 0, d, 20, TIER_GLOBAL⟩ else exHot d

/-- An extractor that turns `[URGENT]` prose (doc 1) into a SAFETY-tier rule. -/
def exUrgent : Extractor := fun d =>
  if d = 1 then some ⟨some 10, 0, 1, 30, TIER_SAFETY⟩ else some ⟨some 10, 0, d, 45, TIER_GLOBAL⟩

/-! ## §1 · Obstructions -/

/-- Stateful (bank-conditioned) extractor: doc 2 inherits alias scope `99` iff doc 1 is already
in the bank. This is the "normalise aliases against existing memory" design. -/
def statefulExt (bank : Ledger) (d : Nat) : Option Rule :=
  if d = 2 then some ⟨some (if bank.any (fun e => e.1 == 1) then 99 else 0), 0, 7, 50, TIER_GLOBAL⟩
  else some ⟨some 99, 0, d, 10, TIER_GLOBAL⟩

def runStateful : Ledger → List Nat → Ledger
  | acc, [] => acc
  | acc, d :: ds => runStateful (acc ++ [(d, statefulExt acc d)]) ds

/-- **Obstruction (Track-B F7-B05):** a bank-conditioned extractor breaks `k!` (doc 2 is extracted
differently under `[1,2]` and `[2,1]`) AND `Hot == Cold` (excising doc 1 leaves its alias baked
into doc 2, unlike the cold rebuild from `[2]`). -/
theorem stateful_extractor_breaks_perm_and_hot_cold :
    [1, 2].Perm [2, 1] ∧
    (runStateful [] [1, 2]).lookup 2 ≠ (runStateful [] [2, 1]).lookup 2 ∧
    (runStateful [] [1, 2]).filter (fun e => e.1 != 1) ≠ runStateful [] [2] :=
  ⟨List.Perm.swap 2 1 [], by decide, by decide⟩

/-- Naive cold rebuild: re-run today's extractor on every record. -/
def build (ex : Extractor) (docs : List Nat) : List (Option Rule) := docs.map ex

/-- **Obstruction (Claude F7-B06):** after a silent extractor update the naive cold rebuild
disagrees with the hot state, so `DelSHA ≠ 0`. -/
theorem reextract_breaks_hot_cold : build exDrift [1, 2, 5] ≠ build exHot [1, 2, 5] := by
  decide

/-- **Sharp characterisation:** naive re-extraction reproduces the hot state **iff** the
provider did not drift on any ingested record. Nothing weaker suffices. -/
theorem naive_cold_iff_no_drift (ex exNow : Extractor) (docs : List Nat) :
    build exNow docs = build ex docs ↔ ∀ d ∈ docs, exNow d = ex d := by
  induction docs with
  | nil => simp [build]
  | cons y ys ih =>
    simp only [build] at ih
    simp only [build, List.map_cons, List.cons.injEq, List.forall_mem_cons, ih]

/-- Witnesses for both sides of the `iff`: drift off the ingested set is harmless, drift on it
is not. -/
theorem naive_cold_witnesses :
    build exDrift [1, 5, 3] = build exHot [1, 5, 3] ∧
    build exDrift [2, 4] ≠ build exHot [2, 4] := by
  decide

/-- Naive prompt wire: serialize the extracted rules in insertion order. -/
def naiveWire (ex : Extractor) (docs : List Nat) : List Nat := (docs.filterMap ex).flatMap encode

/-- **Obstruction (Claude F7-B10 / Track-B F7-B06):** insertion-order serialization sends different
wire bytes for permuted enrollment (different provider prefix-cache key, different upstream
positions), so `k!` fails at the prompt-byte level. -/
theorem insertion_order_prompt_breaks_kfact :
    [1, 2].Perm [2, 1] ∧ naiveWire exHot [1, 2] ≠ naiveWire exHot [2, 1] :=
  ⟨List.Perm.swap 2 1 [], by decide⟩

/-! ## §2 · Stateless pure-functorial extraction ledger (Hot == Cold, `k!`) -/

/-- The live state: a pure function of the set of ingested records, capped per record. -/
def slot (ex : Extractor) (cap : Nat) (docs : List Nat) (h : Nat) : Option Rule :=
  if h ∈ docs then (ex h).map (capRule cap) else none

/-- Hot ingestion writes the ledger, one capped extraction per raw record. -/
def learn (ex : Extractor) (cap : Nat) (docs : List Nat) : Ledger :=
  docs.map fun d => (d, (ex d).map (capRule cap))

/-- Cold rebuild: replay the ledger; only an unledgered record would reach today's extractor. -/
def replay (exNow : Extractor) (cap : Nat) (led : Ledger) (docs : List Nat) (h : Nat) :
    Option Rule :=
  if h ∈ docs then (led.lookup h).getD ((exNow h).map (capRule cap)) else none

/-- Excision of raw record `x` from the ledger. -/
def exciseLedger (x : Nat) (led : Ledger) : Ledger := led.filter fun e => e.1 != x

/-- Excision of raw record `x` in place on the hot state. -/
def exciseSlot (x : Nat) (σ : Nat → Option Rule) (h : Nat) : Option Rule :=
  if h = x then none else σ h

theorem lookup_learn (ex : Extractor) (cap : Nat) (docs : List Nat) (d : Nat) (h : d ∈ docs) :
    (learn ex cap docs).lookup d = some ((ex d).map (capRule cap)) := by
  induction docs with
  | nil => cases h
  | cons x xs ih =>
    by_cases hx : d = x
    · subst hx
      simp [learn]
    · have hm : d ∈ xs := by
        cases h with
        | head => exact absurd rfl hx
        | tail _ h' => exact h'
      have hne : (d == x) = false := by simp [hx]
      simp only [learn, List.map_cons, List.lookup, hne] at ih ⊢
      exact ih hm

/-- Ledger replay reproduces the hot state for EVERY current extractor `exNow`. -/
theorem ledger_replay_eq_hot (ex exNow : Extractor) (cap : Nat) (docs : List Nat) :
    replay exNow cap (learn ex cap docs) docs = slot ex cap docs := by
  funext h
  unfold replay slot
  by_cases hm : h ∈ docs
  · rw [ite_eq_left hm, ite_eq_left hm, lookup_learn ex cap docs h hm]
    rfl
  · rw [ite_eq_right hm, ite_eq_right hm]

theorem exciseLedger_learn (x : Nat) (ex : Extractor) (cap : Nat) (docs : List Nat) :
    exciseLedger x (learn ex cap docs) = learn ex cap (docs.filter fun d => d != x) := by
  induction docs with
  | nil => rfl
  | cons y ys ih =>
    unfold exciseLedger learn at *
    by_cases hy : y = x
    · subst hy
      simp only [List.map_cons, List.filter_cons, bne_self_eq_false]
      exact ih
    · have hb : (y != x) = true := by simp [hy]
      simp only [List.map_cons, List.filter_cons, hb, ite_true]
      rw [ih]

theorem excise_slot_eq_filter (x : Nat) (ex : Extractor) (cap : Nat) (docs : List Nat) :
    exciseSlot x (slot ex cap docs) = slot ex cap (docs.filter fun d => d != x) := by
  funext h
  unfold exciseSlot slot
  by_cases hx : h = x
  · subst hx
    simp
  · by_cases hm : h ∈ docs
    · have hm' : h ∈ docs.filter (fun d => d != x) := by simp [hm, hx]
      rw [ite_eq_right hx, ite_eq_left hm, ite_eq_left hm']
    · have hm' : h ∉ docs.filter (fun d => d != x) := by simp [hm]
      rw [ite_eq_right hx, ite_eq_right hm, ite_eq_right hm']

/-- **Fix (Hot == Cold, `DelSHA == 0`, drift-proof):** excising raw record `x` in place on the
hot state equals the cold rebuild that replays the surviving ledger with ANY later extractor
`exNow`. Upstream extractor drift cannot reach the audit. -/
theorem stateless_ingest_hot_eq_cold (ex exNow : Extractor) (cap x : Nat) (docs : List Nat) :
    exciseSlot x (slot ex cap docs) =
      replay exNow cap (exciseLedger x (learn ex cap docs)) (docs.filter fun d => d != x) := by
  rw [exciseLedger_learn, ledger_replay_eq_hot, excise_slot_eq_filter]

theorem slot_perm (ex : Extractor) (cap : Nat) {docs docs' : List Nat} (hp : docs.Perm docs') :
    slot ex cap docs = slot ex cap docs' := by
  funext h
  unfold slot
  by_cases hm : h ∈ docs
  · rw [ite_eq_left hm, ite_eq_left (hp.mem_iff.mp hm)]
  · rw [ite_eq_right hm, ite_eq_right (fun h' => hm (hp.mem_iff.mpr h'))]

/-- Sticky `C*`: a tombstoned raw record never re-enters the state, even if re-uploaded. -/
theorem tombstone_sticky (ex : Extractor) (cap : Nat) (tomb docs : List Nat) (x : Nat)
    (hx : x ∈ tomb) : slot ex cap (docs.filter fun d => decide (d ∉ tomb)) x = none := by
  unfold slot
  have hm : x ∉ docs.filter (fun d => decide (d ∉ tomb)) := by simp [hx]
  rw [ite_eq_right hm]

/-! ## §3 · Priority-tier caps and SAFETY -/

theorem capRule_prio_le (cap : Nat) (r : Rule) : (capRule cap r).prio ≤ cap :=
  Nat.min_le_right r.prio cap

/-- The cap is exactly as strong as needed: it leaves a rule unchanged **iff** the rule is
already at or below the caller's ceiling. -/
theorem capRule_fixed_iff (cap : Nat) (r : Rule) : capRule cap r = r ↔ r.prio ≤ cap := by
  constructor
  · intro h
    have hle := capRule_prio_le cap r
    rw [h] at hle
    exact hle
  · intro h
    unfold capRule
    rw [Nat.min_eq_left h]

/-- **Fix:** every rule in the live state respects the caller-authenticated ceiling. -/
theorem priority_cap_enforced (ex : Extractor) (cap : Nat) (docs : List Nat) (h : Nat)
    (r : Rule) (hr : slot ex cap docs h = some r) : r.prio ≤ cap := by
  unfold slot at hr
  by_cases hm : h ∈ docs
  · rw [ite_eq_left hm] at hr
    cases he : ex h with
    | none =>
      rw [he] at hr
      cases hr
    | some r0 =>
      rw [he] at hr
      simp only [Option.map_some, Option.some.injEq] at hr
      subst hr
      exact capRule_prio_le cap r0
  · rw [ite_eq_right hm] at hr
    cases hr

theorem learned_below_safety (ex : Extractor) (cap : Nat) (docs : List Nat) (h : Nat) (r : Rule)
    (hcap : cap < TIER_SAFETY) (hr : slot ex cap docs h = some r) : r.prio < TIER_SAFETY :=
  Nat.lt_of_le_of_lt (priority_cap_enforced ex cap docs h r hr) hcap

/-- **Sharp (`Upper == Lower`):** a caller cap keeps every learned rule out of the SAFETY tier,
for every extractor and every document set, **iff** the cap is strictly below SAFETY. -/
theorem cap_blocks_safety_iff (cap : Nat) :
    (∀ (ex : Extractor) (docs : List Nat) (h : Nat) (r : Rule),
        slot ex cap docs h = some r → r.prio < TIER_SAFETY) ↔ cap < TIER_SAFETY := by
  constructor
  · intro hall
    have hs : slot (fun _ => some ⟨none, 0, 0, 0, TIER_SAFETY⟩) cap [0] 0 =
        some ⟨none, 0, 0, 0, min TIER_SAFETY cap⟩ := by
      simp [slot, capRule]
    have hlt : min TIER_SAFETY cap < TIER_SAFETY := hall _ [0] 0 _ hs
    omega
  · intro hcap ex docs h r hr
    exact learned_below_safety ex cap docs h r hcap hr

/-- **Obstruction (Track-B F7-B05 priority escalation):** an extractor maps `[URGENT]` prose to the
SAFETY tier, and with a cap that is not below SAFETY it lands in the SAFETY block of the wire. -/
theorem uncapped_extractor_escalates :
    (exUrgent 1).map Rule.prio = some TIER_SAFETY ∧
    (slot exUrgent TIER_SAFETY [1, 2] 1).map Rule.prio = some TIER_SAFETY := by
  decide

theorem priority_cap_witnesses :
    (slot exUrgent TIER_REPO [1, 2] 1).map Rule.prio = some TIER_REPO ∧
    (slot exHot TIER_REPO [1, 2] 1).map Rule.prio = some TIER_REPO ∧
    (slot exHot TIER_REPO [1, 2] 2).map Rule.prio = some TIER_GLOBAL ∧
    slot exHot TIER_REPO [3, 1] 3 = none := by
  decide

/-! ## §4 · Canonical prompt wire (lossless, `k!`-invariant, SAFETY first) -/

/-- Canonical bank: tiers from `top` down, and inside a tier, ascending raw-record hash below the
registry bound `n`. Determined by the live state alone, never by arrival order. -/
def canonBank (n top : Nat) (σ : Nat → Option Rule) : List Rule :=
  (List.range (top + 1)).reverse.flatMap fun p =>
    ((List.range n).filterMap σ).filter fun r => r.prio == p

/-- Canonical closed-API prompt wire. -/
def wire (n top : Nat) (σ : Nat → Option Rule) : List Nat := (canonBank n top σ).flatMap encode

/-- The SAFETY block (first block of the canonical wire). -/
def safetyBlock (n : Nat) (σ : Nat → Option Rule) : List Rule :=
  ((List.range n).filterMap σ).filter fun r => r.prio == TIER_SAFETY

theorem mem_canonBank (n top : Nat) (σ : Nat → Option Rule) (r : Rule) :
    r ∈ canonBank n top σ ↔ (∃ h, h < n ∧ σ h = some r) ∧ r.prio ≤ top := by
  unfold canonBank
  simp only [List.mem_flatMap, List.mem_reverse, List.mem_range, List.mem_filter,
    List.mem_filterMap, beq_iff_eq]
  constructor
  · rintro ⟨p, hp, ⟨h, hh, hs⟩, hrp⟩
    exact ⟨⟨h, hh, hs⟩, by omega⟩
  · rintro ⟨⟨h, hh, hs⟩, hle⟩
    exact ⟨r.prio, by omega, ⟨h, hh, hs⟩, rfl⟩

/-- **Fix (lossless):** when every live rule sits at or below `top`, the canonical bank drops
nothing below the registry bound and adds nothing. -/
theorem canon_lossless (n top : Nat) (σ : Nat → Option Rule)
    (hcap : ∀ h r, σ h = some r → r.prio ≤ top) (r : Rule) :
    r ∈ canonBank n top σ ↔ ∃ h, h < n ∧ σ h = some r := by
  rw [mem_canonBank]
  constructor
  · intro hx
    exact hx.1
  · rintro ⟨h, hh, hs⟩
    exact ⟨⟨h, hh, hs⟩, hcap h r hs⟩

/-- Lossless for the stateless ingest state whenever the caller cap is at most `top`. -/
theorem canon_lossless_slot (ex : Extractor) (cap n top : Nat) (docs : List Nat)
    (hct : cap ≤ top) (r : Rule) :
    r ∈ canonBank n top (slot ex cap docs) ↔ ∃ h, h < n ∧ slot ex cap docs h = some r :=
  canon_lossless n top _
    (fun h r hr => Nat.le_trans (priority_cap_enforced ex cap docs h r hr) hct) r

/-- **Fix (`k!` at the byte level):** the canonical wire is invariant under every permutation
of enrollment. -/
theorem canon_perm_invariant (ex : Extractor) (cap n top : Nat) {docs docs' : List Nat}
    (hp : docs.Perm docs') : wire n top (slot ex cap docs) = wire n top (slot ex cap docs') := by
  rw [slot_perm ex cap hp]

/-- **Fix (`k!`, drift-proof):** permuted enrollment gives the same replayed state and the same
wire bytes, for any later extractor `exNow`. -/
theorem stateless_ingest_perm_invariant (ex exNow : Extractor) (cap n top : Nat)
    {docs docs' : List Nat} (hp : docs.Perm docs') :
    replay exNow cap (learn ex cap docs) docs = replay exNow cap (learn ex cap docs') docs' ∧
    wire n top (replay exNow cap (learn ex cap docs) docs) =
      wire n top (replay exNow cap (learn ex cap docs') docs') := by
  have hs : replay exNow cap (learn ex cap docs) docs =
      replay exNow cap (learn ex cap docs') docs' := by
    rw [ledger_replay_eq_hot, ledger_replay_eq_hot, slot_perm ex cap hp]
  exact ⟨hs, congrArg (wire n top) hs⟩

/-- Hot == Cold on the wire bytes sent to the provider. -/
theorem stateless_ingest_hot_eq_cold_wire (ex exNow : Extractor) (cap x n top : Nat)
    (docs : List Nat) :
    wire n top (exciseSlot x (slot ex cap docs)) =
      wire n top (replay exNow cap (exciseLedger x (learn ex cap docs))
        (docs.filter fun d => d != x)) :=
  congrArg (wire n top) (stateless_ingest_hot_eq_cold ex exNow cap x docs)

theorem encodeScope_inj {a b : Option Nat} (h : encodeScope a = encodeScope b) : a = b := by
  cases a with
  | none =>
    cases b with
    | none => rfl
    | some y =>
      simp only [encodeScope] at h
      exact absurd h (by omega)
  | some x =>
    cases b with
    | none =>
      simp only [encodeScope] at h
      exact absurd h (by omega)
    | some y =>
      simp only [encodeScope] at h
      have hxy : x = y := by omega
      rw [hxy]

theorem encode_inj {r r' : Rule} (h : encode r = encode r') : r = r' := by
  cases r with
  | mk s p k v pr =>
    cases r' with
    | mk s' p' k' v' pr' =>
      unfold encode at h
      injection h with h0 h1
      injection h1 with hpr h2
      injection h2 with hs h3
      injection h3 with hp h4
      injection h4 with hk h5
      injection h5 with hv h6
      have e1 : s = s' := encodeScope_inj hs
      have e2 : p = p' := hp
      have e3 : k = k' := hk
      have e4 : v = v' := hv
      have e5 : pr = pr' := hpr
      subst e1 e2 e3 e4 e5
      rfl

theorem flatMap_encode_inj : ∀ {l l' : List Rule}, l.flatMap encode = l'.flatMap encode → l = l'
  | [], [], _ => rfl
  | [], _ :: _, h => by simp [encode] at h
  | _ :: _, [], h => by simp [encode] at h
  | r :: rs, r' :: rs', h => by
    rw [List.flatMap_cons, List.flatMap_cons] at h
    obtain ⟨h1, h2⟩ := List.append_inj h rfl
    rw [encode_inj h1, flatMap_encode_inj h2]

/-- **Fix (lossless wire):** the prompt bytes decode uniquely, so `Hot == Cold` on wire bytes is
the same statement as `Hot == Cold` on the canonical bank. -/
theorem canon_wire_lossless (n top : Nat) (σ σ' : Nat → Option Rule) :
    wire n top σ = wire n top σ' ↔ canonBank n top σ = canonBank n top σ' := by
  constructor
  · intro h
    unfold wire at h
    exact flatMap_encode_inj h
  · intro h
    unfold wire
    rw [h]

/-- SAFETY dominance on the wire: the SAFETY block is always the first block. -/
theorem canon_safety_first (n : Nat) (σ : Nat → Option Rule) :
    ∃ rest, canonBank n TIER_SAFETY σ = safetyBlock n σ ++ rest :=
  ⟨_, rfl⟩

/-- **Fix (SAFETY):** with a cap below SAFETY, learned prose never enters the SAFETY block. -/
theorem learned_never_in_safety_block (ex : Extractor) (cap : Nat) (docs : List Nat) (n : Nat)
    (hcap : cap < TIER_SAFETY) : safetyBlock n (slot ex cap docs) = [] := by
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro r hr
  unfold safetyBlock at hr
  simp only [List.mem_filter, List.mem_filterMap, beq_iff_eq] at hr
  obtain ⟨⟨h, _, hs⟩, hp⟩ := hr
  have hlt := learned_below_safety ex cap docs h r hcap hs
  omega

/-- Realizability witnesses for §2: (1) excising doc 1 and replaying the ledger with the DRIFTED
extractor gives the hot wire, while the naive cold rebuild with the drifted extractor does not;
(2) the same holds with an arbitrary garbage extractor after excising doc 5. -/
theorem hot_eq_cold_witnesses :
    wire 8 TIER_SAFETY (exciseSlot 1 (slot exHot TIER_REPO [1, 2, 3, 5])) =
      wire 8 TIER_SAFETY (replay exDrift TIER_REPO
        (exciseLedger 1 (learn exHot TIER_REPO [1, 2, 3, 5])) ([1, 2, 3, 5].filter fun d => d != 1)) ∧
    wire 8 TIER_SAFETY (exciseSlot 1 (slot exHot TIER_REPO [1, 2, 3, 5])) ≠
      wire 8 TIER_SAFETY (slot exDrift TIER_REPO ([1, 2, 3, 5].filter fun d => d != 1)) ∧
    wire 8 TIER_SAFETY (exciseSlot 5 (slot exHot TIER_REPO [5, 1, 2])) =
      wire 8 TIER_SAFETY (replay (fun _ => some ⟨some 9, 9, 9, 9, 9⟩) TIER_REPO
        (exciseLedger 5 (learn exHot TIER_REPO [5, 1, 2])) ([5, 1, 2].filter fun d => d != 5)) := by
  decide

/-- Realizability witnesses for `k!`: a 5-record permutation with a drifted replay extractor,
the matching naive wire mismatch, and a second extractor and permutation. -/
theorem perm_witnesses :
    wire 8 TIER_SAFETY (replay exDrift TIER_REPO (learn exHot TIER_REPO [1, 2, 3, 4, 5])
        [1, 2, 3, 4, 5]) =
      wire 8 TIER_SAFETY (replay exDrift TIER_REPO (learn exHot TIER_REPO [5, 3, 1, 4, 2])
        [5, 3, 1, 4, 2]) ∧
    naiveWire exHot [1, 2, 3, 4, 5] ≠ naiveWire exHot [5, 3, 1, 4, 2] ∧
    wire 8 TIER_SAFETY (slot exUrgent TIER_REPO [6, 0, 2]) =
      wire 8 TIER_SAFETY (slot exUrgent TIER_REPO [2, 6, 0]) := by
  decide

/-- Realizability witnesses for §4: SAFETY-first ordering, the empty learned SAFETY block under
a REPO cap, quarantine of doc 3 and tier-then-hash order. -/
theorem canon_witnesses :
    canonBank 8 TIER_SAFETY (slot exUrgent TIER_SAFETY [2, 1]) =
      [⟨some 10, 0, 1, 30, TIER_SAFETY⟩, ⟨some 10, 0, 2, 45, TIER_GLOBAL⟩] ∧
    safetyBlock 8 (slot exUrgent TIER_REPO [2, 1]) = [] ∧
    safetyBlock 8 (slot exUrgent TIER_SAFETY [2, 1]) ≠ [] ∧
    (canonBank 8 TIER_SAFETY (slot exHot TIER_REPO [5, 3, 2, 1])).map Rule.key = [1, 2, 5] := by
  decide

/-! ## §5 · Scope erasure: quarantine resolver and walls -/

structure Fact where
  scope : Nat
  key : Nat
  val : Nat
  deriving DecidableEq, Repr

structure XFact where
  scope : Option Nat
  key : Nat
  val : Nat
  deriving DecidableEq, Repr

/-- Erasure-only extraction noise: the mask `m` marks facts whose scope the extractor lost. -/
def obs (m : Fact → Bool) (ts : List Fact) : List XFact :=
  ts.map fun t => ⟨if m t then none else some t.scope, t.key, t.val⟩

def truthAns (ts : List Fact) (q k : Nat) : Option Nat :=
  (ts.find? fun t => t.scope == q && t.key == k).map Fact.val

/-- Naive resolver: a missing scope is read as "global". -/
def naive (xs : List XFact) (q k : Nat) : Option Nat :=
  (xs.find? fun x => (x.scope == some q || x.scope == none) && x.key == k).map XFact.val

/-- Quarantine resolver: any scope-uncertain fact on the key forces ABSTAIN. -/
def safe (xs : List XFact) (q k : Nat) : Option Nat :=
  if xs.any (fun x => x.key == k && x.scope == none) then none
  else (xs.find? fun x => x.scope == some q && x.key == k).map XFact.val

theorem find_obs (m : Fact → Bool) (ts : List Fact) (q k : Nat)
    (hk : ∀ t ∈ ts, t.key = k → m t = false) :
    ((obs m ts).find? fun x => x.scope == some q && x.key == k).map XFact.val =
      (ts.find? fun t => t.scope == q && t.key == k).map Fact.val := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    have ih' := ih (fun u hu => hk u (List.mem_cons_of_mem _ hu))
    have hobs : obs m (t :: ts) =
        (⟨if m t then none else some t.scope, t.key, t.val⟩ : XFact) :: obs m ts := rfl
    rw [hobs, List.find?_cons, List.find?_cons]
    by_cases htk : t.key = k
    · have hm := hk t (List.mem_cons_self ..) htk
      by_cases hs : t.scope = q
      · have e1 : ((if m t = true then none else some t.scope) == some q && t.key == k) = true := by
          simp [hm, hs, htk]
        have e2 : (t.scope == q && t.key == k) = true := by simp [hs, htk]
        simp only [e1, e2, Option.map_some]
      · have e1 : ((if m t = true then none else some t.scope) == some q && t.key == k) = false := by
          simp [hm, hs]
        have e2 : (t.scope == q && t.key == k) = false := by simp [hs]
        simp only [e1, e2]
        exact ih'
    · have e1 : ((if m t = true then none else some t.scope) == some q && t.key == k) = false := by
        simp [htk]
      have e2 : (t.scope == q && t.key == k) = false := by simp [htk]
      simp only [e1, e2]
      exact ih'

/-- **Fix (Claude F7-B07):** under erasure-only noise the quarantine resolver is never wrong: it
returns the ground-truth answer or abstains. -/
theorem safe_correct_or_abstain (m : Fact → Bool) (ts : List Fact) (q k : Nat) :
    safe (obs m ts) q k = truthAns ts q k ∨ safe (obs m ts) q k = none := by
  unfold safe
  by_cases ha : (obs m ts).any (fun x => x.key == k && x.scope == none) = true
  · right
    rw [ite_eq_left ha]
  · left
    have hk : ∀ t ∈ ts, t.key = k → m t = false := by
      intro t ht htk
      simp only [Bool.not_eq_true, List.any_eq_false, obs, List.mem_map] at ha
      have := ha ⟨if m t then none else some t.scope, t.key, t.val⟩ ⟨t, ht, rfl⟩
      cases hmt : m t <;> simp_all
    rw [ite_eq_right ha]
    exact find_obs m ts q k hk

def factsA : List Fact := [⟨1, 7, 100⟩, ⟨2, 7, 200⟩]
def factsB : List Fact := [⟨2, 7, 100⟩, ⟨2, 7, 200⟩]
def maskA : Fact → Bool := fun t => t.val == 100

/-- **Obstruction:** one erased scope and "missing scope = global" answers scope 2's query
with scope 1's fact. -/
theorem naive_scope_wrong :
    truthAns factsA 2 7 = some 200 ∧ naive (obs maskA factsA) 2 7 = some 100 := by
  decide

theorem safe_witnesses :
    safe (obs maskA factsA) 2 7 = none ∧
    safe (obs (fun _ => false) factsA) 2 7 = some 200 ∧
    safe (obs maskA factsA) 1 8 = truthAns factsA 1 8 := by
  decide

/-- **Proverbs 30 wall:** if the extractor can SUBSTITUTE scopes (not just erase them), two worlds
yield identical extractions but different truths, so every resolver is wrong on one of them. -/
theorem scope_erasure_substitution_wall (R : List XFact → Nat → Nat → Option Nat) :
    R [⟨some 2, 7, 100⟩] 2 7 ≠ truthAns [⟨1, 7, 100⟩] 2 7 ∨
    R [⟨some 2, 7, 100⟩] 2 7 ≠ truthAns [⟨2, 7, 100⟩] 2 7 := by
  have h1 : truthAns [⟨1, 7, 100⟩] 2 7 = none := by decide
  have h2 : truthAns [⟨2, 7, 100⟩] 2 7 = some 100 := by decide
  rw [h1, h2]
  cases R [⟨some 2, 7, 100⟩] 2 7 with
  | none =>
    right
    simp
  | some v =>
    left
    simp

/-- **Lower bound matching `safe_correct_or_abstain`:** worlds `factsA` and `factsB` produce the
same erased extraction but different truths, so every resolver that is correct-or-abstain on
both MUST abstain. Abstention under erasure cannot be engineered away. -/
theorem quarantine_abstain_necessary (R : List XFact → Nat → Nat → Option Nat)
    (h1 : R (obs maskA factsA) 2 7 = truthAns factsA 2 7 ∨ R (obs maskA factsA) 2 7 = none)
    (h2 : R (obs maskA factsB) 2 7 = truthAns factsB 2 7 ∨ R (obs maskA factsB) 2 7 = none) :
    obs maskA factsA = obs maskA factsB ∧ R (obs maskA factsA) 2 7 = none := by
  have he : obs maskA factsB = obs maskA factsA := by decide
  have t1 : truthAns factsA 2 7 = some 200 := by decide
  have t2 : truthAns factsB 2 7 = some 100 := by decide
  rw [he, t2] at h2
  rw [t1] at h1
  refine ⟨he.symm, ?_⟩
  rcases h1 with h | h
  · rcases h2 with h' | h'
    · rw [h] at h'
      exact absurd h' (by decide)
    · exact h'
  · exact h

/-- Projection of a learned rule onto the resolver's view. -/
def toX (r : Rule) : XFact := ⟨r.scope, r.key, r.val⟩

/-- Extractor with one erased scope (doc 2) on key 7. -/
def exScoped : Extractor := fun d =>
  if d = 1 then some ⟨some 1, 0, 7, 100, TIER_REPO⟩
  else if d = 2 then some ⟨none, 0, 7, 200, TIER_REPO⟩
  else if d = 4 then some ⟨some 2, 0, 8, 300, TIER_GLOBAL⟩
  else none

def bankX : List XFact := (canonBank 8 TIER_SAFETY (slot exScoped TIER_REPO [4, 2, 1])).map toX

/-- Witnesses of the quarantine running on the canonical stateless bank: the erased-scope key
abstains (naive answers), an unaffected key is answered exactly. -/
theorem quarantine_on_bank_witnesses :
    safe bankX 1 7 = none ∧ naive bankX 2 7 = some 200 ∧ safe bankX 2 8 = some 300 := by
  decide

end Jubilee.V9.M41

/-! ## Axiom audit (standard axioms only) -/
#print axioms Jubilee.V9.M41.stateful_extractor_breaks_perm_and_hot_cold
#print axioms Jubilee.V9.M41.reextract_breaks_hot_cold
#print axioms Jubilee.V9.M41.naive_cold_iff_no_drift
#print axioms Jubilee.V9.M41.insertion_order_prompt_breaks_kfact
#print axioms Jubilee.V9.M41.stateless_ingest_hot_eq_cold
#print axioms Jubilee.V9.M41.stateless_ingest_hot_eq_cold_wire
#print axioms Jubilee.V9.M41.stateless_ingest_perm_invariant
#print axioms Jubilee.V9.M41.tombstone_sticky
#print axioms Jubilee.V9.M41.priority_cap_enforced
#print axioms Jubilee.V9.M41.capRule_fixed_iff
#print axioms Jubilee.V9.M41.cap_blocks_safety_iff
#print axioms Jubilee.V9.M41.uncapped_extractor_escalates
#print axioms Jubilee.V9.M41.learned_never_in_safety_block
#print axioms Jubilee.V9.M41.canon_perm_invariant
#print axioms Jubilee.V9.M41.canon_lossless
#print axioms Jubilee.V9.M41.canon_lossless_slot
#print axioms Jubilee.V9.M41.canon_wire_lossless
#print axioms Jubilee.V9.M41.canon_safety_first
#print axioms Jubilee.V9.M41.safe_correct_or_abstain
#print axioms Jubilee.V9.M41.naive_scope_wrong
#print axioms Jubilee.V9.M41.scope_erasure_substitution_wall
#print axioms Jubilee.V9.M41.quarantine_abstain_necessary
#print axioms Jubilee.V9.M41.hot_eq_cold_witnesses
#print axioms Jubilee.V9.M41.perm_witnesses
#print axioms Jubilee.V9.M41.canon_witnesses
#print axioms Jubilee.V9.M41.quarantine_on_bank_witnesses
