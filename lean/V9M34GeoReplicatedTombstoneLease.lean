import Mathlib.Basic.Real.Basic
import Mathlib.Data.Finset.Basic
import Mathlib.Order.Lattice
import Mathlib.Order.BoundedOrder.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# V9-M34 — Multi-Region Geo-Replicated Sticky `C*` Join-Semilattice, CAP Erasure Wall & Tight Bounded-Staleness Lease Deadline

Jubilee AI v9.0 (Operation Frontier Drop-In) · Domain F6 · Stage-2 Formal Verification Miner (`34 / 42`).

Unifies Claude `F6-B6`/`F6-B7` and Track-B `F6-B05` into a single self-contained Lean 4.36.0 + targeted-Mathlib
formal verification module anchored to the external monotonic transparency witness contract (`ExternalAnchorF3`).

## Contents
* **Part I — Obstructions & CAP Wall:**
  - `lww_resurrects`, `lww_clock_skew_general_resurrection`, `lww_fold_unique_max_resurrects`:
    wall-clock last-writer-wins (LWW) liveness registers under clock skew resurrect EU-excised skills
    in *every* one of the `k!` multi-region delivery orders.
  - `cap_erasure_impossibility`, `unleased_partition_unbounded_staleness`:
    CAP erasure impossibility wall — no deterministic local-only unleased replica can guarantee both
    partition availability and bounded erasure staleness.
* **Part II — Join-Semilattice Sticky `C*` Tombstone CRDT (Constructive Fix 1):**
  - Mathlib `PartialOrder`, `SemilatticeSup`, and `OrderBot` instances for `GeoReplica`.
  - `crdt_join_semilattice`, `excised_never_live`, `liveAt_iff_enrolled_and_not_tombstoned`:
    associative, commutative, idempotent union-only tombstone sets enforcing sticky `C*` anti-resurrection.
  - `unionAll_perm_mem`, `unionAll_perm_eq`, `crdtJoinAll_perm_eq`, `crdtJoinAll_sticky_excision`,
    `crdtJoinAll_dup_invariant`, `crdtJoinAll_hot_eq_cold_live_set`:
    exact `k!` delivery-order invariance, duplicate gossip idempotence, and canonical `Hot == Cold` live sets.
* **Part III — External-Anchor Geo-Lease Fence & Exact Tight Deadline (Constructive Fix 2):**
  - `geo_lease_fence_fail_closed`, `serveSkillFenced_true_iff`, `bounded_staleness_fence`:
    signed monotonic regional lease gate enforcing lease expiry fail-closed to frozen `W_base`,
    sticky `C*`, anti-rollback epoch checks, `ExternalAnchorF3` signature/store binding, and unconditional
    `SAFETY` dominance.
  - `erasure_deadline`, `global_cluster_erasure_by_deadline`, `erasure_deadline_tight`,
    `erasure_deadline_zero_lease_sync`, `erasure_deadline_real`, `erasure_deadline_real_tight`:
    exact `Upper == Lower` bounded-staleness erasure deadline `t_commit + Δ_lease` in both discrete
    ticks (`Nat`) and continuous wall-clock time (`ℝ`), plus `Δ_lease = 0` synchronous quorum recovery.
  - `cap_lease_availability_tradeoff`, `compromised_lease_authority_boundary`:
    Proverbs 30 honesty boundaries documenting the availability cost of fail-closed expiry and the
    necessity of a monotonic external lease authority.
* **Part IV — Concrete Nontrivial Realizability Witnesses:**
  - Two nontrivial realizability witnesses for the CRDT fix and two for the bounded-staleness lease fence.
-/

set_option autoImplicit false

namespace V9M34GeoReplicatedTombstoneLease

open Finset

/-! ## Part I: LWW Clock-Skew Resurrection & Local-Only CAP Erasure Wall -/

section Obstructions

/-- Last-writer-wins (LWW) liveness register carrying a wall-clock timestamp and liveness flag. -/
structure LwwReg where
  ts   : Nat
  live : Bool
  deriving DecidableEq, Repr

/-- Standard wall-clock LWW merge operator (ties break to the incoming right register). -/
def lwwMerge (x y : LwwReg) : LwwReg :=
  if x.ts ≤ y.ts then y else x

/-- Sequential multi-region delivery fold under LWW merging. -/
def lwwFold (init : LwwReg) (xs : List LwwReg) : LwwReg :=
  xs.foldl lwwMerge init

/-- **[OBSTRUCTION 1A — Concrete Clock-Skew Countermodel]**
EU excises a skill at true time `100` with a clock `10 s` slow (stamped `90`), while a stale US
refresh at true time `98` carries wall-clock stamp `95`. Both delivery orders converge — to `live = true`.
Convergence is not stickiness: the EU-excised skill is resurrected in every region. -/
theorem lww_resurrects :
    lwwMerge ⟨90, false⟩ ⟨95, true⟩ = ⟨95, true⟩ ∧
    lwwMerge ⟨95, true⟩ ⟨90, false⟩ = ⟨95, true⟩ := by
  decide

/-- **[OBSTRUCTION 1B — General Clock-Skew Resurrection]**
Whenever a stale refresh carries a strictly larger wall-clock timestamp than an EU excise
(`tExcise < tRefresh`), LWW resurrects the excised skill in *both* merge orders. -/
theorem lww_clock_skew_general_resurrection (tExcise tRefresh : Nat) (hSkew : tExcise < tRefresh) :
    lwwMerge ⟨tExcise, false⟩ ⟨tRefresh, true⟩ = ⟨tRefresh, true⟩ ∧
    lwwMerge ⟨tRefresh, true⟩ ⟨tExcise, false⟩ = ⟨tRefresh, true⟩ := by
  have hle : tExcise ≤ tRefresh := Nat.le_of_lt hSkew
  have hnotle : ¬ (tRefresh ≤ tExcise) := Nat.not_le_of_gt hSkew
  constructor
  · simp [lwwMerge, hle]
  · simp [lwwMerge, hnotle]

private theorem lwwFold_eq_max_start (r : LwwReg) (xs : List LwwReg)
    (hAll : ∀ x ∈ xs, x = r ∨ x.ts < r.ts) :
    lwwFold r xs = r := by
  induction xs with
  | nil => rfl
  | cons a tl ih =>
    have ha : a = r ∨ a.ts < r.ts := hAll a (List.Mem.head _)
    have hstep : lwwMerge r a = r := by
      rcases ha with rfl | hlt
      · simp [lwwMerge]
      · simp [lwwMerge, Nat.not_le_of_gt hlt]
    unfold lwwFold at ih ⊢
    simp only [List.foldl_cons, hstep]
    exact ih (fun x hx => hAll x (List.Mem.tail _ hx))

private theorem lwwFold_eq_unique_max (r init : LwwReg) (xs : List LwwReg)
    (hMem : r ∈ xs)
    (hInit : init = r ∨ init.ts < r.ts)
    (hAll : ∀ x ∈ xs, x = r ∨ x.ts < r.ts) :
    lwwFold init xs = r := by
  induction xs generalizing init with
  | nil => cases hMem
  | cons a tl ih =>
    unfold lwwFold at ih ⊢
    simp only [List.foldl_cons]
    by_cases har : a = r
    · subst har
      have hstep : lwwMerge init a = a := by
        rcases hInit with rfl | hlt
        · simp [lwwMerge]
        · simp [lwwMerge, Nat.le_of_lt hlt]
      rw [hstep]
      exact lwwFold_eq_max_start a tl (fun x hx => hAll x (List.Mem.tail _ hx))
    · have hMemTl : r ∈ tl := by
        rcases List.mem_cons.mp hMem with hEq | hIn
        · exact absurd hEq.symm har
        · exact hIn
      have haLt : a.ts < r.ts := by
        rcases hAll a (List.Mem.head _) with hEq | hLt
        · exact absurd hEq har
        · exact hLt
      have hStepDom : lwwMerge init a = r ∨ (lwwMerge init a).ts < r.ts := by
        unfold lwwMerge
        split
        · exact Or.inr haLt
        · exact hInit
      exact ih (lwwMerge init a) hMemTl hStepDom (fun x hx => hAll x (List.Mem.tail _ hx))

/-- **[OBSTRUCTION 1C — `k!`-Order Multi-Region LWW Resurrection]**
In any multi-region update stream containing an EU excise and a clock-skewed stale refresh `r`
whose timestamp strictly exceeds every other message and the initial state, *every* one of the `k!`
delivery permutations `batch'` converges to `r` (`live = true`). -/
theorem lww_fold_unique_max_resurrects
    (init r : LwwReg) (batch batch' : List LwwReg)
    (hPerm : batch.Perm batch')
    (hMem : r ∈ batch) (hLive : r.live = true)
    (hInit : init.ts < r.ts)
    (hAll : ∀ x ∈ batch, x = r ∨ x.ts < r.ts) :
    lwwFold init batch' = r ∧ (lwwFold init batch').live = true := by
  have hMem' : r ∈ batch' := hPerm.mem_iff.mp hMem
  have hAll' : ∀ x ∈ batch', x = r ∨ x.ts < r.ts :=
    fun x hx => hAll x (hPerm.mem_iff.mpr hx)
  have heq : lwwFold init batch' = r :=
    lwwFold_eq_unique_max r init batch' hMem' (Or.inr hInit) hAll'
  exact ⟨heq, by rw [heq, hLive]⟩

/-- Regional replica state `(epoch, sticky C* tombstone set)`. -/
structure GeoReplica where
  epoch      : Nat
  tombstones : Finset Nat
  deriving DecidableEq

/-- **[OBSTRUCTION 2A — CAP Erasure Impossibility Wall]**
Let World 1 be a live region holding local view `viewLive` (no global excise), and let World 2
be the same region under a WAN partition after a remote EU excise committed (local view
`viewPartitioned`). Whenever the partition prevents observation of the remote excise
(`viewLive = viewPartitioned`), NO deterministic local-only serving policy `dec` can simultaneously
be available in World 1 (`true`) and erasure-safe in World 2 (`false`). -/
theorem cap_erasure_impossibility
    (dec : GeoReplica → Nat → Bool)
    (viewLive viewPartitioned : GeoReplica)
    (hSameView : viewLive = viewPartitioned) (sid : Nat) :
    ¬ (dec viewLive sid = true ∧ dec viewPartitioned sid = false) := by
  intro ⟨hAvail, hErase⟩
  subst hSameView
  rw [hAvail] at hErase
  exact Bool.noConfusion hErase

/-- **[OBSTRUCTION 2B — Unleased Partition Unbounded-Staleness Wall]**
Any deterministic local-only unleased replica policy `dec : GeoReplica → Nat → Bool` that remains
available (`dec repLocal sid = true`) cannot guarantee *any* finite erasure staleness bound `Δ`:
for every commit time `tc` and every candidate bound `Δ`, at time `τ = tc + Δ` (and every later
time during the partition) the partitioned replica still holds `repLocal` and serves `sid`. -/
theorem unleased_partition_unbounded_staleness
    (dec : GeoReplica → Nat → Bool)
    (repLocal : GeoReplica) (sid : Nat)
    (hAvail : dec repLocal sid = true) :
    ∀ tc Δ : Nat, ∃ τ : Nat, tc + Δ ≤ τ ∧ dec repLocal sid = true := by
  intro tc Δ
  exact ⟨tc + Δ, Nat.le_refl _, hAvail⟩

end Obstructions

/-! ## Part II: Join-Semilattice Sticky `C*` Tombstone CRDT (Constructive Fix 1) -/

section TombstoneCRDT

/-- Join-semilattice merge of two regional replicas: componentwise `(max epoch, tombstone union)`. -/
def crdtJoin (a b : GeoReplica) : GeoReplica :=
  ⟨max a.epoch b.epoch, a.tombstones ∪ b.tombstones⟩

/-- Natural partial order on `GeoReplica`: monotone epochs and monotone sticky `C*` tombstones. -/
def replicaLe (a b : GeoReplica) : Prop :=
  a.epoch ≤ b.epoch ∧ a.tombstones ⊆ b.tombstones

instance : PartialOrder GeoReplica where
  le := replicaLe
  le_refl a := ⟨Nat.le_refl _, Finset.Subset.refl _⟩
  le_trans a b c hab hbc := ⟨Nat.le_trans hab.1 hbc.1, Finset.Subset.trans hab.2 hbc.2⟩
  le_antisymm a b hab hba := by
    cases a; cases b
    simp only [replicaLe] at hab hba
    congr 1
    · exact Nat.le_antisymm hab.1 hba.1
    · exact Finset.Subset.antisymm hab.2 hba.2

/-- Mathlib `SemilatticeSup` instance certifying `(GeoReplica, crdtJoin)` is a true join-semilattice. -/
instance : SemilatticeSup GeoReplica where
  sup := crdtJoin
  le_sup_left _ _ := ⟨Nat.le_max_left _ _, Finset.subset_union_left⟩
  le_sup_right _ _ := ⟨Nat.le_max_right _ _, Finset.subset_union_right⟩
  sup_le _ _ _ hac hbc := ⟨max_le hac.1 hbc.1, Finset.union_subset hac.2 hbc.2⟩

/-- Genesis bottom replica `⟨0, ∅⟩` certifying `(GeoReplica, crdtJoin, ⊥)` is a bounded join-semilattice. -/
instance : OrderBot GeoReplica where
  bot := ⟨0, ∅⟩
  bot_le _ := ⟨Nat.zero_le _, Finset.empty_subset _⟩

theorem crdtJoin_comm (a b : GeoReplica) : crdtJoin a b = crdtJoin b a := by
  cases a; cases b
  simp [crdtJoin, max_comm, Finset.union_comm]

theorem crdtJoin_assoc (a b c : GeoReplica) :
    crdtJoin (crdtJoin a b) c = crdtJoin a (crdtJoin b c) := by
  cases a; cases b; cases c
  simp [crdtJoin, max_assoc, Finset.union_assoc]

theorem crdtJoin_idem (a : GeoReplica) : crdtJoin a a = a := by
  cases a
  simp [crdtJoin]

theorem crdtJoin_tomb_mono_left (a b : GeoReplica) (sid : Nat) (h : sid ∈ a.tombstones) :
    sid ∈ (crdtJoin a b).tombstones := by
  simp [crdtJoin, h]

theorem crdtJoin_tomb_mono_right (a b : GeoReplica) (sid : Nat) (h : sid ∈ b.tombstones) :
    sid ∈ (crdtJoin a b).tombstones := by
  simp [crdtJoin, h]

/-- **[CONSTRUCTIVE FIX 1A — Sticky `C*` Join-Semilattice Law]**
`crdtJoin` is commutative, associative, idempotent, and monotonically preserves every tombstone
from either replica (sticky `C*`). -/
theorem crdt_join_semilattice (a b c : GeoReplica) (sid : Nat) :
    crdtJoin a b = crdtJoin b a ∧
    crdtJoin (crdtJoin a b) c = crdtJoin a (crdtJoin b c) ∧
    crdtJoin a a = a ∧
    (sid ∈ a.tombstones → sid ∈ (crdtJoin a b).tombstones) ∧
    (sid ∈ b.tombstones → sid ∈ (crdtJoin a b).tombstones) :=
  ⟨crdtJoin_comm a b,
   crdtJoin_assoc a b c,
   crdtJoin_idem a,
   crdtJoin_tomb_mono_left a b sid,
   crdtJoin_tomb_mono_right a b sid⟩

/-- Canonical live skill set: enrolled skills minus sticky `C*` tombstones (`enrolled \ rep.tombstones`). -/
def liveSkillSet (enrolled : Finset Nat) (rep : GeoReplica) : Finset Nat :=
  enrolled \ rep.tombstones

/-- Boolean skill liveness gate: `enrolled ∧ ¬tombstoned`. -/
def liveAt (enrolled : Finset Nat) (rep : GeoReplica) (sid : Nat) : Bool :=
  decide (sid ∈ enrolled) && decide (sid ∉ rep.tombstones)

/-- Exact `Upper == Lower` biconditional for CRDT skill liveness and `liveSkillSet` membership. -/
theorem liveAt_iff_enrolled_and_not_tombstoned (enrolled : Finset Nat) (rep : GeoReplica) (sid : Nat) :
    liveAt enrolled rep sid = true ↔ sid ∈ enrolled ∧ sid ∉ rep.tombstones := by
  simp [liveAt]

/-- **[CONSTRUCTIVE FIX 1B — Sticky `C*` Anti-Resurrection]**
Once any replica `a` records a tombstone `sid ∈ a.tombstones`, neither merge order (`crdtJoin a b`
or `crdtJoin b a`) nor any enrollment set (including attempted re-enrollment) can ever make `sid`
live again. -/
theorem excised_never_live (enrolled : Finset Nat) (a b : GeoReplica) (sid : Nat)
    (hTomb : sid ∈ a.tombstones) :
    liveAt enrolled (crdtJoin a b) sid = false ∧
    liveAt enrolled (crdtJoin b a) sid = false := by
  constructor <;> simp [liveAt, crdtJoin, hTomb]

/-- Union fold over a list of regional tombstone sets. -/
def unionAll : List (Finset Nat) → Finset Nat
  | [] => ∅
  | t :: ts => t ∪ unionAll ts

/-- Membership characterization for `unionAll`: `sid ∈ unionAll ts ↔ ∃ t ∈ ts, sid ∈ t`. -/
theorem unionAll_mem_iff (ts : List (Finset Nat)) (sid : Nat) :
    sid ∈ unionAll ts ↔ ∃ t ∈ ts, sid ∈ t := by
  induction ts with
  | nil => simp [unionAll]
  | cons x xs ih =>
    simp only [unionAll, Finset.mem_union, ih, List.mem_cons]
    constructor
    · rintro (hx | ⟨t, ht, hst⟩)
      · exact ⟨x, Or.inl rfl, hx⟩
      · exact ⟨t, Or.inr ht, hst⟩
    · rintro ⟨t, rfl | ht, hst⟩
      · exact Or.inl hst
      · exact Or.inr ⟨t, ht, hst⟩

/-- **[CONSTRUCTIVE FIX 1C — `k!` Delivery-Order Membership Invariance]**
Any permutation of regional tombstone deliveries yields identical tombstone membership. -/
theorem unionAll_perm_mem {ts ts' : List (Finset Nat)} (hPerm : ts.Perm ts') (sid : Nat) :
    sid ∈ unionAll ts ↔ sid ∈ unionAll ts' := by
  simp only [unionAll_mem_iff]
  constructor
  · rintro ⟨t, ht, hst⟩
    exact ⟨t, hPerm.mem_iff.mp ht, hst⟩
  · rintro ⟨t, ht, hst⟩
    exact ⟨t, hPerm.mem_iff.mpr ht, hst⟩

/-- Exact `Finset` equality across all `k!` delivery permutations of regional tombstone sets. -/
theorem unionAll_perm_eq {ts ts' : List (Finset Nat)} (hPerm : ts.Perm ts') :
    unionAll ts = unionAll ts' := by
  ext sid
  exact unionAll_perm_mem hPerm sid

/-- Multi-region CRDT gossip fold across a list of regional replicas. -/
def crdtJoinAll : List GeoReplica → GeoReplica
  | [] => ⟨0, ∅⟩
  | r :: rs => crdtJoin r (crdtJoinAll rs)

/-- The tombstones of `crdtJoinAll rs` equal `unionAll` of the individual regional tombstone sets. -/
theorem crdtJoinAll_tombstones_eq_unionAll (rs : List GeoReplica) :
    (crdtJoinAll rs).tombstones = unionAll (rs.map GeoReplica.tombstones) := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    simp [crdtJoinAll, crdtJoin, unionAll, ih]

/-- **[CONSTRUCTIVE FIX 1D — Full `k!` Multi-Region Replica Convergence]**
Every permutation of regional gossip messages produces the bit-identical `GeoReplica` state
(both monotonic epoch and sticky `C*` tombstone set). -/
theorem crdtJoinAll_perm_eq {rs rs' : List GeoReplica} (hPerm : rs.Perm rs') :
    crdtJoinAll rs = crdtJoinAll rs' := by
  induction hPerm with
  | nil => rfl
  | cons r _ ih => simp only [crdtJoinAll, ih]
  | swap x y l =>
    simp only [crdtJoinAll, ← crdtJoin_assoc, crdtJoin_comm x y]
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- If any region in `rs` holds tombstone `sid`, then every `k!` delivery permutation `rs'` renders
`sid` dead for every enrollment set (even under attempted re-enrollment). -/
theorem crdtJoinAll_sticky_excision (enrolled : Finset Nat)
    {rs rs' : List GeoReplica} (hPerm : rs.Perm rs')
    (r : GeoReplica) (hr : r ∈ rs) (sid : Nat) (hTomb : sid ∈ r.tombstones) :
    liveAt enrolled (crdtJoinAll rs') sid = false := by
  have hMem : sid ∈ (crdtJoinAll rs').tombstones := by
    rw [← crdtJoinAll_perm_eq hPerm, crdtJoinAll_tombstones_eq_unionAll, unionAll_mem_iff]
    exact ⟨r.tombstones, List.mem_map_of_mem hr, hTomb⟩
  simp [liveAt, hMem]

/-- At-least-once duplicate WAN gossip delivery invariance: re-delivering any already-seen replica
`r ∈ rs` leaves the joined cluster state completely unchanged. -/
theorem crdtJoinAll_dup_invariant (r : GeoReplica) (rs : List GeoReplica) (hMem : r ∈ rs) :
    crdtJoin r (crdtJoinAll rs) = crdtJoinAll rs := by
  induction rs with
  | nil => cases hMem
  | cons x xs ih =>
    rcases List.mem_cons.mp hMem with rfl | hIn
    · simp only [crdtJoinAll, ← crdtJoin_assoc, crdtJoin_idem]
    · calc crdtJoin r (crdtJoinAll (x :: xs))
          = crdtJoin r (crdtJoin x (crdtJoinAll xs)) := rfl
        _ = crdtJoin x (crdtJoin r (crdtJoinAll xs)) := by
            rw [← crdtJoin_assoc, crdtJoin_comm r x, crdtJoin_assoc]
        _ = crdtJoin x (crdtJoinAll xs) := by rw [ih hIn]

/-- **[Hot == Cold & `k!` Invariance]**
Under any permutation of enrolled skill lists `bank.Perm bank'` and any permutation of regional
gossip deliveries `rs.Perm rs'`, the surviving live skill set is identically equal to the cold
recomputation `bank'.toFinset \ unionAll (rs'.map tombstones)`. -/
theorem crdtJoinAll_hot_eq_cold_live_set
    {bank bank' : List Nat} (hBank : bank.Perm bank')
    {rs rs' : List GeoReplica} (hGossip : rs.Perm rs') :
    liveSkillSet bank.toFinset (crdtJoinAll rs) =
    bank'.toFinset \ unionAll (rs'.map GeoReplica.tombstones) := by
  have hBankEq : bank.toFinset = bank'.toFinset := by
    ext x
    simp [hBank.mem_iff]
  unfold liveSkillSet
  rw [hBankEq, crdtJoinAll_perm_eq hGossip, crdtJoinAll_tombstones_eq_unionAll]

end TombstoneCRDT

/-! ## Part III: External-Anchor Geo-Lease Fence, SAFETY Dominance & Tight Erasure Deadline (Fix 2) -/

section GeoLeaseFence

/-- Signed monotonic regional serving lease anchored to an independent external transparency witness
(`ExternalAnchorF3`). -/
structure GeoLease where
  storeKey         : Nat
  leaseEpoch       : Nat
  grantedAt        : Nat
  validUntil       : Nat
  fencedTombstones : Finset Nat
  sigValid         : Bool
  deriving DecidableEq

/-- Bounded-staleness fail-closed regional skill serving gate.
Returns `true` (activate skill delta atop frozen `W_base`) iff:
1. Unconditional `SAFETY` gate permits (`safetyOk = true`),
2. External witness signature is valid (`lease.sigValid = true`) for `expectedStoreKey`,
3. Clock `now` is strictly before lease expiry (`now < lease.validUntil`),
4. Local replica epoch is at least `lease.leaseEpoch` (blocks local whole-disk rollback),
5. Skill `sid` is enrolled and absent from both local and leased sticky `C*` tombstones.
Otherwise fails closed (`false`), serving frozen `W_base` alone. -/
def serveSkillFenced
    (expectedStoreKey : Nat)
    (safetyOk : Bool)
    (enrolled : Finset Nat)
    (now : Nat)
    (rep : GeoReplica)
    (lease : GeoLease)
    (sid : Nat) : Bool :=
  safetyOk &&
  lease.sigValid &&
  decide (lease.storeKey = expectedStoreKey) &&
  decide (now < lease.validUntil) &&
  decide (lease.leaseEpoch ≤ rep.epoch) &&
  decide (sid ∈ enrolled) &&
  decide (sid ∉ rep.tombstones) &&
  decide (sid ∉ lease.fencedTombstones)

/-- **[CONSTRUCTIVE FIX 2A — Fail-Closed Geo-Lease Fence & Unconditional `SAFETY` Dominance]**
Every violation fails closed (`false`, reverting strictly to frozen `W_base`):
1. Expired lease (`lease.validUntil ≤ now`),
2. Sticky `C*` tombstone in either local replica or external lease,
3. Rolled-back / stale local epoch (`rep.epoch < lease.leaseEpoch`),
4. Invalid witness signature or cross-store replay (`lease.sigValid = false ∨ storeKey ≠ expected`),
5. Unconditional `SAFETY` veto (`safetyOk = false`). -/
theorem geo_lease_fence_fail_closed
    (expectedStoreKey : Nat) (safetyOk : Bool) (enrolled : Finset Nat)
    (now : Nat) (rep : GeoReplica) (lease : GeoLease) (sid : Nat) :
    (lease.validUntil ≤ now →
      serveSkillFenced expectedStoreKey safetyOk enrolled now rep lease sid = false) ∧
    ((sid ∈ rep.tombstones ∨ sid ∈ lease.fencedTombstones) →
      serveSkillFenced expectedStoreKey safetyOk enrolled now rep lease sid = false) ∧
    (rep.epoch < lease.leaseEpoch →
      serveSkillFenced expectedStoreKey safetyOk enrolled now rep lease sid = false) ∧
    ((lease.sigValid = false ∨ lease.storeKey ≠ expectedStoreKey) →
      serveSkillFenced expectedStoreKey safetyOk enrolled now rep lease sid = false) ∧
    (safetyOk = false →
      serveSkillFenced expectedStoreKey safetyOk enrolled now rep lease sid = false) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro hExp
    simp [serveSkillFenced, Nat.not_lt.mpr hExp]
  · rintro (hLoc | hLease)
    · simp [serveSkillFenced, hLoc]
    · simp [serveSkillFenced, hLease]
  · intro hStale
    simp [serveSkillFenced, Nat.not_le.mpr hStale]
  · rintro (hBadSig | hBadStore)
    · simp [serveSkillFenced, hBadSig]
    · simp [serveSkillFenced, hBadStore]
  · intro hVeto
    simp [serveSkillFenced, hVeto]

/-- Exact `Upper == Lower` biconditional characterizing when a fenced region serves skill `sid`. -/
theorem serveSkillFenced_true_iff
    (expectedStoreKey : Nat) (safetyOk : Bool) (enrolled : Finset Nat)
    (now : Nat) (rep : GeoReplica) (lease : GeoLease) (sid : Nat) :
    serveSkillFenced expectedStoreKey safetyOk enrolled now rep lease sid = true ↔
      (safetyOk = true ∧
       lease.sigValid = true ∧
       lease.storeKey = expectedStoreKey ∧
       now < lease.validUntil ∧
       lease.leaseEpoch ≤ rep.epoch ∧
       sid ∈ enrolled ∧
       sid ∉ rep.tombstones ∧
       sid ∉ lease.fencedTombstones) := by
  simp [serveSkillFenced, and_assoc]

/-- **[Bounded-Staleness Cut Fence]**
Whenever an active lease certifies a tombstone cut `cut` (either embedded in `lease.fencedTombstones`
or applied to `rep.tombstones` whenever `now < lease.validUntil`), no skill in `cut` can be served. -/
theorem bounded_staleness_fence
    (expectedStoreKey : Nat) (safetyOk : Bool) (enrolled cut : Finset Nat)
    (now : Nat) (rep : GeoReplica) (lease : GeoLease)
    (hCert : now < lease.validUntil → cut ⊆ rep.tombstones ∪ lease.fencedTombstones)
    (sid : Nat) (hInCut : sid ∈ cut) :
    serveSkillFenced expectedStoreKey safetyOk enrolled now rep lease sid = false := by
  by_cases hActive : now < lease.validUntil
  · have hMem : sid ∈ rep.tombstones ∪ lease.fencedTombstones := hCert hActive hInCut
    rw [Finset.mem_union] at hMem
    exact (geo_lease_fence_fail_closed expectedStoreKey safetyOk enrolled now rep lease sid).2.1 hMem
  · exact (geo_lease_fence_fail_closed expectedStoreKey safetyOk enrolled now rep lease sid).1
      (Nat.le_of_not_lt hActive)

/-- External-anchor lease issuance contract (discrete ticks):
a lease of duration at most `Δ` granted at `g = lease.grantedAt` satisfies `validUntil ≤ g + Δ`
and carries all global tombstones committed strictly before tick `g`. -/
def ValidIssuedLease (cut : Nat → Finset Nat) (Δ : Nat) (lease : GeoLease) : Prop :=
  lease.validUntil ≤ lease.grantedAt + Δ ∧
  ∀ t, t < lease.grantedAt → cut t ⊆ lease.fencedTombstones

/-- **[CONSTRUCTIVE FIX 2B — Global Bounded-Staleness Erasure Deadline (`t_commit + Δ_lease`)]**
If skill `sid` is committed into the global cut at `tc` (`sid ∈ cut tc`) and `lease` obeys
`ValidIssuedLease cut Δ lease`, then for *every* time `τ ≥ tc + Δ`, the region cannot serve `sid`
(either the pre-commit lease has expired and failed closed, or a post-commit lease contains `sid`). -/
theorem erasure_deadline
    (cut : Nat → Finset Nat) (Δ tc τ : Nat)
    (expectedStoreKey : Nat) (safetyOk : Bool) (enrolled : Finset Nat)
    (rep : GeoReplica) (lease : GeoLease) (sid : Nat)
    (hCommit : sid ∈ cut tc)
    (hLease : ValidIssuedLease cut Δ lease)
    (hDeadline : tc + Δ ≤ τ) :
    serveSkillFenced expectedStoreKey safetyOk enrolled τ rep lease sid = false := by
  by_cases hActive : τ < lease.validUntil
  · have hGt : tc < lease.grantedAt := by
      have hDur := hLease.1
      omega
    have hFenced : sid ∈ lease.fencedTombstones := hLease.2 tc hGt hCommit
    exact (geo_lease_fence_fail_closed expectedStoreKey safetyOk enrolled τ rep lease sid).2.1
      (Or.inr hFenced)
  · exact (geo_lease_fence_fail_closed expectedStoreKey safetyOk enrolled τ rep lease sid).1
      (Nat.le_of_not_lt hActive)

/-- **[Multi-Region Cluster-Wide Erasure by `t_commit + Δ_lease`]**
Across an arbitrary finite cluster of `R` regions holding arbitrary valid leases (regardless of
WAN partitions, clock skew, or gossip lag), once `τ ≥ tc + Δ`, *every* region `r : Fin R`
unconditionally refuses `sid`. -/
theorem global_cluster_erasure_by_deadline
    {R : Nat} (cut : Nat → Finset Nat) (Δ tc τ : Nat)
    (expectedStoreKey : Nat) (safetyOk : Fin R → Bool) (enrolled : Fin R → Finset Nat)
    (regions : Fin R → GeoReplica) (leases : Fin R → GeoLease) (sid : Nat)
    (hCommit : sid ∈ cut tc)
    (hValidAll : ∀ r : Fin R, ValidIssuedLease cut Δ (leases r))
    (hDeadline : tc + Δ ≤ τ) :
    ∀ r : Fin R,
      serveSkillFenced expectedStoreKey (safetyOk r) (enrolled r) τ (regions r) (leases r) sid = false :=
  fun r => erasure_deadline cut Δ tc τ expectedStoreKey (safetyOk r) (enrolled r)
    (regions r) (leases r) sid hCommit (hValidAll r) hDeadline

/-- **[SHARP `Upper == Lower` — Exact Discrete Erasure Deadline Tightness]**
For every commit tick `tc` and every positive lease length `Δ ≥ 1`, under the canonical EU-excise
cut `cut t = if tc ≤ t then {sid} else ∅`:
1. **Upper bound:** At every tick `τ ≥ tc + Δ`, *no* valid lease can serve `sid`.
2. **Matching Lower bound:** At the exact immediately preceding tick `τ = tc + Δ - 1`, there exists
   a valid pre-commit lease (granted at `tc` before the commit linearized within tick `tc`) that
   still serves `sid` (`= true`). Thus `tc + Δ` is the exact tightest possible discrete deadline. -/
theorem erasure_deadline_tight
    (expectedStoreKey epoch tc Δ sid : Nat) (hΔ : 1 ≤ Δ) :
    let cut : Nat → Finset Nat := fun t => if tc ≤ t then {sid} else ∅
    (∀ τ rep lease enrolled safetyOk,
      ValidIssuedLease cut Δ lease → tc + Δ ≤ τ →
      serveSkillFenced expectedStoreKey safetyOk enrolled τ rep lease sid = false) ∧
    (∃ lease : GeoLease,
      ValidIssuedLease cut Δ lease ∧
      serveSkillFenced expectedStoreKey true {sid} (tc + Δ - 1) ⟨epoch, ∅⟩ lease sid = true) := by
  intro cut
  constructor
  · intro τ rep lease enrolled safetyOk hValid hDead
    have hIn : sid ∈ cut tc := by simp [cut]
    exact erasure_deadline cut Δ tc τ expectedStoreKey safetyOk enrolled rep lease sid hIn hValid hDead
  · refine ⟨⟨expectedStoreKey, epoch, tc, tc + Δ, ∅, true⟩, ?_, ?_⟩
    · refine ⟨Nat.le_refl _, ?_⟩
      intro t ht
      have hnot : ¬ (tc ≤ t) := Nat.not_le_of_gt ht
      simp [cut, hnot]
    · have hLt : tc + Δ - 1 < tc + Δ := by omega
      simp [serveSkillFenced, hLt]

/-- **[Zero-Lease Synchronous Quorum Recovery (`Δ_lease = 0`)]**
Setting `Δ = 0` eliminates the grace window completely: any causal lease (`lease.grantedAt ≤ now`)
with duration `0` (`lease.validUntil ≤ lease.grantedAt`) immediately fails closed unless renewed
synchronously, recovering zero-window global erasure. -/
theorem erasure_deadline_zero_lease_sync
    (expectedStoreKey : Nat) (safetyOk : Bool) (enrolled : Finset Nat)
    (now : Nat) (rep : GeoReplica) (lease : GeoLease) (sid : Nat)
    (hCausal : lease.grantedAt ≤ now)
    (hZeroDur : lease.validUntil ≤ lease.grantedAt + 0) :
    serveSkillFenced expectedStoreKey safetyOk enrolled now rep lease sid = false := by
  have hExp : lease.validUntil ≤ now := by omega
  exact (geo_lease_fence_fail_closed expectedStoreKey safetyOk enrolled now rep lease sid).1 hExp

/-- **[Proverbs 30 Honesty — CAP Availability Cost of Fail-Closed Lease Expiry]**
When a region is partitioned from the external lease authority past `lease.validUntil`, the lease
fence MUST refuse even non-excised live skills (`sid ∈ enrolled`, `sid ∉ rep.tombstones`,
`sid ∉ lease.fencedTombstones`). Bounded-staleness erasure necessarily trades partition availability
after `Δ_lease` for erasure compliance. -/
theorem cap_lease_availability_tradeoff
    (expectedStoreKey : Nat) (enrolled : Finset Nat)
    (now : Nat) (rep : GeoReplica) (lease : GeoLease) (sid : Nat)
    (hExp : lease.validUntil ≤ now) :
    serveSkillFenced expectedStoreKey true enrolled now rep lease sid = false :=
  (geo_lease_fence_fail_closed expectedStoreKey true enrolled now rep lease sid).1 hExp

/-- **[Proverbs 30 Honesty — External Authority Monotonicity Assumption Boundary]**
If the external lease authority itself is compromised and signs a post-commit lease at `g > tc`
that *omits* the committed tombstone `sid ∈ cut tc` (violating `ValidIssuedLease`), then
`serveSkillFenced` returns `true` even strictly after `tc + Δ`. Independent append-only monotonicity
of the external lease authority is strictly necessary! -/
theorem compromised_lease_authority_boundary
    (expectedStoreKey epoch tc Δ sid : Nat) :
    let compromisedLease : GeoLease :=
      ⟨expectedStoreKey, epoch, tc + Δ + 1, tc + 2 * Δ + 2, ∅, true⟩
    tc + Δ ≤ tc + Δ + 1 ∧
    serveSkillFenced expectedStoreKey true {sid} (tc + Δ + 1) ⟨epoch, ∅⟩ compromisedLease sid = true := by
  intro compromisedLease
  refine ⟨by omega, ?_⟩
  have hLt : tc + Δ + 1 < tc + 2 * Δ + 2 := by omega
  simp [compromisedLease, serveSkillFenced, hLt]

end GeoLeaseFence

/-! ### Continuous Real-Time Tightness (`ℝ` Exact Supremum `t_commit + Δ_lease`) -/

section ContinuousTimeTightness

/-- Continuous wall-clock signed monotonic global tombstone lease over `ℝ`. -/
structure GeoLeaseReal where
  storeKey         : Nat
  leaseEpoch       : Nat
  grantedAt        : ℝ
  validUntil       : ℝ
  fencedTombstones : Finset Nat
  sigValid         : Bool

/-- Continuous wall-clock regional serving gate predicate over `ℝ`. -/
def CanServeFencedReal
    (expectedStoreKey : Nat)
    (safetyOk : Bool)
    (enrolled : Finset Nat)
    (now : ℝ)
    (rep : GeoReplica)
    (lease : GeoLeaseReal)
    (sid : Nat) : Prop :=
  safetyOk = true ∧
  lease.sigValid = true ∧
  lease.storeKey = expectedStoreKey ∧
  now < lease.validUntil ∧
  lease.leaseEpoch ≤ rep.epoch ∧
  sid ∈ enrolled ∧
  sid ∉ rep.tombstones ∧
  sid ∉ lease.fencedTombstones

/-- Monotonicity of a continuous-time global tombstone cut `cut : ℝ → Finset Nat`. -/
def MonotoneCutReal (cut : ℝ → Finset Nat) : Prop :=
  ∀ t₁ t₂ : ℝ, t₁ ≤ t₂ → cut t₁ ⊆ cut t₂

/-- Continuous-time lease issuance contract with *inclusive* cut coverage at `grantedAt`:
every excise committed at or before `g = lease.grantedAt` is embedded in `lease.fencedTombstones`. -/
def ValidIssuedLeaseReal (cut : ℝ → Finset Nat) (Δ : ℝ) (lease : GeoLeaseReal) : Prop :=
  lease.validUntil ≤ lease.grantedAt + Δ ∧
  cut lease.grantedAt ⊆ lease.fencedTombstones

/-- Discrete-to-continuous bridge: casting a `Nat` lease into `ℝ` preserves the exact serving verdict. -/
theorem serveSkillFenced_iff_real
    (expectedStoreKey : Nat) (safetyOk : Bool) (enrolled : Finset Nat)
    (now : Nat) (rep : GeoReplica) (lease : GeoLease) (sid : Nat) :
    let leaseR : GeoLeaseReal :=
      ⟨lease.storeKey, lease.leaseEpoch, (lease.grantedAt : ℝ), (lease.validUntil : ℝ),
       lease.fencedTombstones, lease.sigValid⟩
    serveSkillFenced expectedStoreKey safetyOk enrolled now rep lease sid = true ↔
      CanServeFencedReal expectedStoreKey safetyOk enrolled (now : ℝ) rep leaseR sid := by
  intro leaseR
  rw [serveSkillFenced_true_iff]
  unfold CanServeFencedReal
  simp only [leaseR, Nat.cast_lt]

/-- **[Continuous-Time Erasure Deadline Upper Bound (`ℝ`)]**
For any monotone real-time cut `cut : ℝ → Finset Nat`, if `sid ∈ cut tc` and `lease` obeys
`ValidIssuedLeaseReal cut Δ lease` (even with inclusive cut coverage at `grantedAt`), then for
*every* real wall-clock time `τ ≥ tc + Δ`, `sid` cannot be served. -/
theorem erasure_deadline_real
    (cut : ℝ → Finset Nat) (hMono : MonotoneCutReal cut)
    (Δ tc τ : ℝ)
    (expectedStoreKey : Nat) (safetyOk : Bool) (enrolled : Finset Nat)
    (rep : GeoReplica) (lease : GeoLeaseReal) (sid : Nat)
    (hCommit : sid ∈ cut tc)
    (hLease : ValidIssuedLeaseReal cut Δ lease)
    (hDeadline : tc + Δ ≤ τ) :
    ¬ CanServeFencedReal expectedStoreKey safetyOk enrolled τ rep lease sid := by
  intro hServe
  have hActive : τ < lease.validUntil := hServe.2.2.2.1
  have hDur : lease.validUntil ≤ lease.grantedAt + Δ := hLease.1
  have hLe : tc ≤ lease.grantedAt := by linarith
  have hInGrant : sid ∈ cut lease.grantedAt := hMono tc lease.grantedAt hLe hCommit
  have hFenced : sid ∈ lease.fencedTombstones := hLease.2 hInGrant
  exact hServe.2.2.2.2.2.2.2 hFenced

/-- **[SHARP `Upper == Lower` — Continuous Real-Time Supremum Tightness (`ℝ`)]**
In continuous real time `ℝ` with inclusive cut coverage `cut g ⊆ fencedTombstones`, for every
commit time `tc : ℝ`, every lease duration `Δ > 0`, and every tolerance `0 < ε ≤ Δ`:
1. **Upper bound:** No valid lease can serve `sid` at any `τ ≥ tc + Δ`.
2. **Matching Lower bound:** At `τ = tc + Δ - ε`, a strictly pre-commit lease issued at
   `g = tc - ε / 2 < tc` satisfies `ValidIssuedLeaseReal` and still serves `sid`!
Hence `t_commit + Δ_lease` is the exact supremum of post-erasure staleness (zero slack). -/
theorem erasure_deadline_real_tight
    (expectedStoreKey epoch sid : Nat) (tc Δ ε : ℝ) (hεPos : 0 < ε) :
    let cut : ℝ → Finset Nat := fun t => by classical exact if tc ≤ t then {sid} else ∅
    MonotoneCutReal cut ∧
    (∀ τ rep lease enrolled safetyOk,
      ValidIssuedLeaseReal cut Δ lease → tc + Δ ≤ τ →
      ¬ CanServeFencedReal expectedStoreKey safetyOk enrolled τ rep lease sid) ∧
    (∃ lease : GeoLeaseReal,
      lease.grantedAt < tc ∧
      ValidIssuedLeaseReal cut Δ lease ∧
      CanServeFencedReal expectedStoreKey true {sid} (tc + Δ - ε) ⟨epoch, ∅⟩ lease sid) := by
  intro cut
  have hMono : MonotoneCutReal cut := by
    intro t₁ t₂ hle x hx
    dsimp only [cut] at hx ⊢
    by_cases h1 : tc ≤ t₁
    · have h2 : tc ≤ t₂ := le_trans h1 hle
      simpa [h1, h2] using hx
    · simp [h1] at hx
  refine ⟨hMono, ?_, ?_⟩
  · intro τ rep lease enrolled safetyOk hValid hDead
    have hCommit : sid ∈ cut tc := by
      dsimp only [cut]
      simp
    exact erasure_deadline_real cut hMono Δ tc τ expectedStoreKey safetyOk enrolled rep lease sid
      hCommit hValid hDead
  · refine ⟨⟨expectedStoreKey, epoch, tc - ε / 2, (tc - ε / 2) + Δ, ∅, true⟩, ?_, ?_, ?_⟩
    · linarith
    · refine ⟨le_rfl, ?_⟩
      intro x hx
      dsimp only [cut] at hx
      have hnot : ¬ (tc ≤ tc - ε / 2) := by linarith
      simp [hnot] at hx
    · refine ⟨rfl, rfl, rfl, by linarith, le_rfl, by simp, by simp, by simp⟩

end ContinuousTimeTightness

/-! ## Part IV: Concrete Nontrivial Realizability Witnesses (≥ 2 per Main Fix Theorem) -/

section Witnesses

/-- **[WITNESS 1A — CRDT Fix 1: Clock-Skew Resurrection Defeated]**
Replays the exact EU/US clock-skew scenario (`sid = 42` excised in EU, stale US refresh still sees
`42` enrolled alongside bystander skill `7`): under `crdtJoin`, both delivery orders render `42`
permanently dead while keeping bystander skill `7` live. -/
theorem witness_crdt_fix_1_clock_skew_defeated :
    let repEU : GeoReplica := ⟨10, {42}⟩
    let repUS : GeoReplica := ⟨9, ∅⟩
    let enrolled : Finset Nat := {42, 7}
    liveAt enrolled (crdtJoin repEU repUS) 42 = false ∧
    liveAt enrolled (crdtJoin repUS repEU) 42 = false ∧
    liveAt enrolled (crdtJoin repEU repUS) 7 = true ∧
    crdtJoin repEU repUS = crdtJoin repUS repEU := by
  intro repEU repUS enrolled
  refine ⟨(excised_never_live enrolled repEU repUS 42 (by simp [repEU])).1,
          (excised_never_live enrolled repEU repUS 42 (by simp [repEU])).2,
          by decide,
          crdtJoin_comm repEU repUS⟩

/-- **[WITNESS 1B — CRDT Fix 2: 5-Region Global Gossip Permutation & Duplicate Replay]**
Five global regions (`us-east`, `us-west`, `eu-central`, `ap-south`, `ap-northeast`) exchange
tombstones `{42}` (EU) and `{17}` (APAC) in two distinct permutations plus a duplicate gossip replay.
Both orders converge to the exact same `GeoReplica` `⟨8, {17, 42}⟩` and identical `Hot == Cold`
live skill set `{7, 99}`. -/
theorem witness_crdt_fix_2_five_region_gossip_perm :
    let rUSE : GeoReplica := ⟨5, ∅⟩
    let rUSW : GeoReplica := ⟨4, ∅⟩
    let rEU  : GeoReplica := ⟨8, {42}⟩
    let rAPS : GeoReplica := ⟨6, {17}⟩
    let rAPN : GeoReplica := ⟨7, ∅⟩
    let order1 : List GeoReplica := [rUSE, rUSW, rEU, rAPS, rAPN]
    let order2 : List GeoReplica := [rEU, rUSE, rUSW, rAPS, rAPN]
    crdtJoinAll order1 = crdtJoinAll order2 ∧
    crdtJoin rEU (crdtJoinAll order1) = crdtJoinAll order1 ∧
    liveSkillSet ([99, 42, 17, 7] : List Nat).toFinset (crdtJoinAll order1) = {7, 99} ∧
    liveAt {99, 42, 17, 7} (crdtJoinAll order2) 42 = false ∧
    liveAt {99, 42, 17, 7} (crdtJoinAll order2) 99 = true := by
  intro rUSE rUSW rEU rAPS rAPN order1 order2
  refine ⟨by decide, ?_, by decide, by decide, by decide⟩
  exact crdtJoinAll_dup_invariant rEU order1 (by simp [order1])

/-- **[WITNESS 2A — Lease Fence Fix 1: Partition Expiry, Post-Commit Renewal, Anti-Rollback & SAFETY]**
Store `7`, enrolled `{42, 99}`, EU excises `42` at `tc = 10` (`Δ = 5`):
- Partitioned US replica with expired pre-commit lease (`validUntil = 14`) fails closed at `now = 14`
  for both `42` and live `99`;
- Renewed EU replica with post-commit lease (`validUntil = 16, fenced = {42}`) refuses `42` while
  continuing to serve live `99`;
- Forged signature (`sigValid = false`), wrong store (`storeKey = 8`), rolled-back local epoch
  (`epoch = 4 < 5`), and `SAFETY` veto (`safetyOk = false`) all unconditionally fail closed. -/
theorem witness_lease_fence_1_partition_expiry_and_renewal :
    let enrolled : Finset Nat := {42, 99}
    let repUS : GeoReplica := ⟨4, ∅⟩
    let repEU : GeoReplica := ⟨5, {42}⟩
    let leaseStale   : GeoLease := ⟨7, 4, 9, 14, ∅, true⟩
    let leaseRenewed : GeoLease := ⟨7, 5, 11, 16, {42}, true⟩
    let leaseForged  : GeoLease := ⟨7, 5, 11, 16, ∅, false⟩
    let leaseWrongSt : GeoLease := ⟨8, 5, 11, 16, ∅, true⟩
    serveSkillFenced 7 true enrolled 14 repUS leaseStale 42 = false ∧
    serveSkillFenced 7 true enrolled 14 repUS leaseStale 99 = false ∧
    serveSkillFenced 7 true enrolled 15 repEU leaseRenewed 42 = false ∧
    serveSkillFenced 7 true enrolled 15 repEU leaseRenewed 99 = true ∧
    serveSkillFenced 7 true enrolled 15 repUS leaseRenewed 99 = false ∧
    serveSkillFenced 7 true enrolled 15 repEU leaseForged 99 = false ∧
    serveSkillFenced 7 true enrolled 15 repEU leaseWrongSt 99 = false ∧
    serveSkillFenced 7 false enrolled 15 repEU leaseRenewed 99 = false := by
  intro enrolled repUS repEU leaseStale leaseRenewed leaseForged leaseWrongSt
  refine ⟨?_, ?_, ?_, by decide, ?_, ?_, ?_, ?_⟩
  · exact (geo_lease_fence_fail_closed 7 true enrolled 14 repUS leaseStale 42).1 (by decide)
  · exact (geo_lease_fence_fail_closed 7 true enrolled 14 repUS leaseStale 99).1 (by decide)
  · exact (geo_lease_fence_fail_closed 7 true enrolled 15 repEU leaseRenewed 42).2.1 (Or.inl (by simp [repEU]))
  · exact (geo_lease_fence_fail_closed 7 true enrolled 15 repUS leaseRenewed 99).2.2.1 (by decide)
  · exact (geo_lease_fence_fail_closed 7 true enrolled 15 repEU leaseForged 99).2.2.2.1 (Or.inl rfl)
  · exact (geo_lease_fence_fail_closed 7 true enrolled 15 repEU leaseWrongSt 99).2.2.2.1 (Or.inr (by decide))
  · exact (geo_lease_fence_fail_closed 7 false enrolled 15 repEU leaseRenewed 99).2.2.2.2 rfl

/-- **[WITNESS 2B — Lease Fence Fix 2: Concrete Tight Deadline (`Nat` & `ℝ` Upper == Lower)]**
With `tc = 10, Δ = 5` (deadline `tc + Δ = 15`), under `cut t = if 10 ≤ t then {42} else ∅`:
1. In discrete ticks (`Nat`), at `τ = 14 = tc + Δ - 1`, valid concurrent pre-commit lease
   `(g = 10, validUntil = 15)` serves `42`, whereas at `τ = 15 = tc + Δ`, *every* valid lease fails closed.
2. In continuous time (`ℝ`), at `τ = 29 / 2 = 14.5` (`ε = 1 / 2`), strictly pre-commit lease
   `(g = 39 / 4 = 9.75 < 10, validUntil = 59 / 4 = 14.75)` serves `42`, while at `τ = 15` no valid
   lease can serve `42`. -/
theorem witness_lease_fence_2_tight_deadline_and_real_boundary :
    let cutN : Nat → Finset Nat := fun t => if 10 ≤ t then {42} else ∅
    let leaseN : GeoLease := ⟨7, 5, 10, 15, ∅, true⟩
    let cutR : ℝ → Finset Nat := fun t => by classical exact if (10 : ℝ) ≤ t then {42} else ∅
    let leaseR : GeoLeaseReal := ⟨7, 5, (39 / 4 : ℝ), (59 / 4 : ℝ), ∅, true⟩
    ValidIssuedLease cutN 5 leaseN ∧
    serveSkillFenced 7 true {42} 14 ⟨5, ∅⟩ leaseN 42 = true ∧
    serveSkillFenced 7 true {42} 15 ⟨5, ∅⟩ leaseN 42 = false ∧
    ValidIssuedLeaseReal cutR 5 leaseR ∧
    CanServeFencedReal 7 true {42} (29 / 2 : ℝ) ⟨5, ∅⟩ leaseR 42 ∧
    ¬ CanServeFencedReal 7 true {42} (15 : ℝ) ⟨5, ∅⟩ leaseR 42 := by
  intro cutN leaseN cutR leaseR
  have hVN : ValidIssuedLease cutN 5 leaseN := by
    refine ⟨by decide, ?_⟩
    intro t ht
    dsimp only [leaseN] at ht
    have hnot : ¬ (10 ≤ t) := by omega
    simp [cutN, hnot]
  have hVR : ValidIssuedLeaseReal cutR 5 leaseR := by
    refine ⟨by norm_num [leaseR], ?_⟩
    intro x hx
    dsimp only [cutR, leaseR] at hx
    have hnot : ¬ ((10 : ℝ) ≤ 39 / 4) := by norm_num
    simp [hnot] at hx
  have hMonoR : MonotoneCutReal cutR := by
    intro t₁ t₂ hle x hx
    dsimp only [cutR] at hx ⊢
    by_cases h1 : (10 : ℝ) ≤ t₁
    · have h2 : (10 : ℝ) ≤ t₂ := le_trans h1 hle
      simpa [h1, h2] using hx
    · simp [h1] at hx
  refine ⟨hVN, by decide, ?_, hVR, ?_, ?_⟩
  · exact erasure_deadline cutN 5 10 15 7 true {42} ⟨5, ∅⟩ leaseN 42 (by simp [cutN]) hVN (by decide)
  · refine ⟨rfl, rfl, rfl, by norm_num [leaseR], le_rfl, by simp, by simp, by simp [leaseR]⟩
  · exact erasure_deadline_real cutR hMonoR 5 10 15 7 true {42} ⟨5, ∅⟩ leaseR 42
      (by dsimp only [cutR]; rw [ite_eq_left le_rfl]; simp) hVR (by norm_num)

end Witnesses

end V9M34GeoReplicatedTombstoneLease

/-! ## Axiom Verification Audit -/
#print axioms V9M34GeoReplicatedTombstoneLease.lww_resurrects
#print axioms V9M34GeoReplicatedTombstoneLease.lww_clock_skew_general_resurrection
#print axioms V9M34GeoReplicatedTombstoneLease.lww_fold_unique_max_resurrects
#print axioms V9M34GeoReplicatedTombstoneLease.cap_erasure_impossibility
#print axioms V9M34GeoReplicatedTombstoneLease.unleased_partition_unbounded_staleness
#print axioms V9M34GeoReplicatedTombstoneLease.crdt_join_semilattice
#print axioms V9M34GeoReplicatedTombstoneLease.liveAt_iff_enrolled_and_not_tombstoned
#print axioms V9M34GeoReplicatedTombstoneLease.excised_never_live
#print axioms V9M34GeoReplicatedTombstoneLease.unionAll_perm_mem
#print axioms V9M34GeoReplicatedTombstoneLease.unionAll_perm_eq
#print axioms V9M34GeoReplicatedTombstoneLease.crdtJoinAll_perm_eq
#print axioms V9M34GeoReplicatedTombstoneLease.crdtJoinAll_sticky_excision
#print axioms V9M34GeoReplicatedTombstoneLease.crdtJoinAll_dup_invariant
#print axioms V9M34GeoReplicatedTombstoneLease.crdtJoinAll_hot_eq_cold_live_set
#print axioms V9M34GeoReplicatedTombstoneLease.geo_lease_fence_fail_closed
#print axioms V9M34GeoReplicatedTombstoneLease.serveSkillFenced_true_iff
#print axioms V9M34GeoReplicatedTombstoneLease.bounded_staleness_fence
#print axioms V9M34GeoReplicatedTombstoneLease.erasure_deadline
#print axioms V9M34GeoReplicatedTombstoneLease.global_cluster_erasure_by_deadline
#print axioms V9M34GeoReplicatedTombstoneLease.erasure_deadline_tight
#print axioms V9M34GeoReplicatedTombstoneLease.erasure_deadline_zero_lease_sync
#print axioms V9M34GeoReplicatedTombstoneLease.cap_lease_availability_tradeoff
#print axioms V9M34GeoReplicatedTombstoneLease.compromised_lease_authority_boundary
#print axioms V9M34GeoReplicatedTombstoneLease.serveSkillFenced_iff_real
#print axioms V9M34GeoReplicatedTombstoneLease.erasure_deadline_real
#print axioms V9M34GeoReplicatedTombstoneLease.erasure_deadline_real_tight
#print axioms V9M34GeoReplicatedTombstoneLease.witness_crdt_fix_1_clock_skew_defeated
#print axioms V9M34GeoReplicatedTombstoneLease.witness_crdt_fix_2_five_region_gossip_perm
#print axioms V9M34GeoReplicatedTombstoneLease.witness_lease_fence_1_partition_expiry_and_renewal
#print axioms V9M34GeoReplicatedTombstoneLease.witness_lease_fence_2_tight_deadline_and_real_boundary
