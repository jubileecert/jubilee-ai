import Init

/-!
# V9-M27 / Domain F5 — Multi-Generation Synthetic-Log Distillation Fence,
# Base-Provenance Laundering (`TAG_BASE`) and GRPO Group-Advantage Isolation

Pure `Init`, Lean 4.36.0, `-DwarningAsError=true`, `autoImplicit false`.
No proof holes, no custom axioms, no kernel-bypassing evaluation, no foreign
implementations. See the `#print axioms` block at the end of the file.

Fuses Claude Stage-1 seed V9-C05 (F5-B3 distillation fence, F5-B4 base laundering)
with Track-B Stage-1 seed V9-A05 (F5-B04 transitive DAG leak, F5-B05 GRPO coupling),
re-done in pure `Init`: GRPO advantages are compared exactly over `Int`
(squared standardized advantage as a numerator/denominator pair), so no real
numbers or square roots are needed.

* §1 Logs, the V7-M31 ancestry cone, cone-closed `D_commons`.
* §2 Obstructions: snapshot fence, multi-hop transitive leak, base laundering.
* §3 Fix: the cone-closed commons fence (`fence_hot_eq_cold`, `fence_exact_iff`,
  `k!` invariance).
* §4 Fix: base-provenance binding and the generational induction
  (`provenance_clean_iff_bound_fence`, `fenced_next_base_commons`, `generations_clean`).
* §5 The `TAG_BASE` 37-byte frame (`tag_base_frame_roundtrip`, list round trip).
* §6 GRPO: coupling obstruction and the exact group-isolation fence
  (`grpo_group_coupling_contamination`, `grpo_group_fence_exact`,
  `grpo_group_fence_exact_iff`).

Scope (Proverbs 30): every statement is about the finite models defined here.
Nothing here proves anything about real SGD/RLVR/GRPO training runs, real
SHA-256 (the witness layer inherits V7-M31's collision-resistance assumption),
channels that bypass the ExecWitness runtime, or erasure from weights that have
already shipped. Live multi-GPU behaviour is `[UNMEASURED - ABSTAIN]`.
-/

set_option autoImplicit false

namespace V9M27

/-! ## §1 Logs, ancestry cone, cone-closed commons -/

/-- A production log. `deps` is the dependency set bound by its ExecWitness trace
(V7-M31 FIRE frames). `payload` stands for its training signal. -/
structure Log where
  id : Nat
  deps : List Nat
  payload : Int
  deriving DecidableEq, Repr

/-- V7-M31 derivation DAG as `(skill, parents)` records. -/
abbrev Dag := List (Nat × List Nat)

def parentsOf (D : Dag) (u : Nat) : List Nat :=
  ((D.find? (fun r => r.1 == u)).map Prod.snd).getD []

/-- Poison / ancestry cone with fuel (fuel ≥ DAG depth suffices on an acyclic ledger). -/
def cone (D : Dag) : Nat → List Nat → List Nat
  | 0, xs => xs
  | n + 1, xs => cone D n (xs ++ xs.flatMap (parentsOf D))

/-- `S` is ancestry-closed: every parent of a member is a member. -/
def ParentClosed (D : Dag) (S : List Nat) : Prop :=
  ∀ c ∈ S, ∀ p ∈ parentsOf D c, p ∈ S

/-- Every seed id stays in its cone. -/
theorem self_subset_cone (D : Dag) :
    ∀ (n : Nat) (xs : List Nat), ∀ x ∈ xs, x ∈ cone D n xs := by
  intro n
  induction n with
  | zero => intro xs x hx; exact hx
  | succ n ih =>
    intro xs x hx
    exact ih _ x (List.mem_append.mpr (Or.inl hx))

/-- On an ancestry-closed `D_commons`, a commons seed has an all-commons cone. -/
theorem cone_subset_of_closed (D : Dag) (S : List Nat) (hS : ParentClosed D S) :
    ∀ (n : Nat) (xs : List Nat), (∀ x ∈ xs, x ∈ S) → ∀ y ∈ cone D n xs, y ∈ S := by
  intro n
  induction n with
  | zero => intro xs hxs y hy; exact hxs y hy
  | succ n ih =>
    intro xs hxs y hy
    apply ih _ _ y hy
    intro z hz
    rcases List.mem_append.mp hz with h | h
    · exact hxs z h
    · obtain ⟨c, hc, hzc⟩ := List.mem_flatMap.mp h
      exact hS c (hxs c hc) z hzc

/-- Cone-closed commons fence: accept a log iff its whole ancestry cone is commons. -/
def coneFence (commons : List Nat) (D : Dag) (fuel : Nat) (c : List Log) : List Log :=
  c.filter (fun l => (cone D fuel l.deps).all (fun d => decide (d ∈ commons)))

/-- Cold replay after revoking `revoked`: drop every log whose cone touches it. -/
def coldCone (D : Dag) (fuel : Nat) (revoked : List Nat) (c : List Log) : List Log :=
  c.filter (fun l => (cone D fuel l.deps).all (fun d => decide (d ∉ revoked)))

/-- Naive fence: accept logs whose cone is consented at training time. -/
def snapshotFence (consentedNow : List Nat) (D : Dag) (fuel : Nat) (c : List Log) : List Log :=
  coneFence consentedNow D fuel c

/-- Additive trainer (sufficient statistic). The fixes below hold for ANY trainer. -/
def sumTrain (c : List Log) : Int := (c.map Log.payload).sum

/-! ## §2 Obstructions -/

def emptyDag : Dag := []

/-- Tenant A = id 10 (revocable). Commons = {1, 2}. -/
def logsA : List Log :=
  [⟨100, [1], 5⟩, ⟨101, [10], 7⟩, ⟨102, [2, 10], 11⟩, ⟨103, [], 13⟩]

/-- **Obstruction 1 (snapshot fence).** A consents at training time, so the snapshot
fence accepts its logs; after A revokes, the trained statistic (36) differs from its
cold replay (18): `DelSHA ≠ 0` baked into `W_base^next`. -/
theorem snapshot_fence_leaks :
    sumTrain (snapshotFence [1, 2, 10] emptyDag 0 logsA) = 36 ∧
    sumTrain (coldCone emptyDag 0 [10] (snapshotFence [1, 2, 10] emptyDag 0 logsA)) = 18 := by
  decide

/-- Two-hop ancestry: 70 ← 50 ← 10 (tenant A). Skills 50 and 70 were self-declared commons. -/
def dagMulti : Dag := [(70, [50]), (50, [10]), (10, [])]

def logsMulti : List Log := [⟨7, [70], 4⟩, ⟨8, [1], 3⟩]

/-- **Obstruction 2 (`transitive_distillation_leak`).** A direct-deps fence (fuel 0)
over a self-declared registry accepts a log that FIRE'd only skill 70. Revoking tenant
10 changes the cold replay (7 vs 3), because 10 is two hops up. A one-hop cone still
misses it; the depth-2 cone catches it and rejects the log. -/
theorem transitive_distillation_leak :
    coneFence [1, 50, 70] dagMulti 0 logsMulti = logsMulti ∧
    sumTrain (coneFence [1, 50, 70] dagMulti 0 logsMulti) = 7 ∧
    sumTrain (coldCone dagMulti 2 [10] (coneFence [1, 50, 70] dagMulti 0 logsMulti)) = 3 ∧
    10 ∉ cone dagMulti 1 [70] ∧ 10 ∈ cone dagMulti 2 [70] ∧
    coneFence [1, 50, 70] dagMulti 2 logsMulti = [⟨8, [1], 3⟩] := by
  decide

/-- The registry `[1, 50, 70]` is not ancestry-closed: that is the exact defect. -/
theorem self_declared_registry_not_closed : ¬ ParentClosed dagMulti [1, 50, 70] := by
  intro h
  have : (10 : Nat) ∈ [1, 50, 70] := h 50 (by decide) 10 (by decide)
  revert this
  decide

/-- A raw generated log: the skills mounted while it was generated. -/
structure RawLog where
  id : Nat
  mounted : List Nat
  payload : Int
  deriving DecidableEq, Repr

/-- Dependencies the witness REPORTS. Without `TAG_BASE` binding (`bind = false`) the
base model's own provenance is invisible. -/
def witnessDeps (bind : Bool) (D : Dag) (fuel : Nat) (prov : List Nat) (r : RawLog) : List Nat :=
  cone D fuel (if bind then r.mounted ++ prov else r.mounted)

/-- Dependencies the log TRULY carries: it was generated by a base with provenance `prov`. -/
def trueDeps (D : Dag) (fuel : Nat) (prov : List Nat) (r : RawLog) : List Nat :=
  cone D fuel (r.mounted ++ prov)

/-- Fence decision on the reported witness. -/
def accepts (bind : Bool) (commons : List Nat) (D : Dag) (fuel : Nat) (prov : List Nat)
    (r : RawLog) : Bool :=
  (witnessDeps bind D fuel prov r).all (fun d => decide (d ∈ commons))

/-- True provenance of the next base trained on the logs a gate accepts. -/
def nextProvG (gate : RawLog → Bool) (D : Dag) (fuel : Nat) (prov : List Nat)
    (batch : List RawLog) : List Nat :=
  (batch.filter gate).flatMap (trueDeps D fuel prov)

def nextProv (bind : Bool) (commons : List Nat) (D : Dag) (fuel : Nat) (prov : List Nat)
    (batch : List RawLog) : List Nat :=
  nextProvG (accepts bind commons D fuel prov) D fuel prov batch

/-- Provenance of `W_0, W_1, …, W_n` across a flywheel of per-generation batches. -/
def provTrace (bind : Bool) (commons : List Nat) (D : Dag) (fuel : Nat) :
    List Nat → List (List RawLog) → List (List Nat)
  | p, [] => [p]
  | p, b :: bs => p :: provTrace bind commons D fuel (nextProv bind commons D fuel p b) bs

def rawPlain : RawLog := ⟨1, [], 5⟩

/-- **Obstruction 3 (`base_laundering_empty_deps_obstruction`).** `W_1` absorbed tenant
10 before the fence existed. Its logs, witnessed without base provenance, report EMPTY
deps, pass the commons fence, and the contamination survives three generations. With
`TAG_BASE` binding the same log reports `[10]` and is rejected. -/
theorem base_laundering_empty_deps_obstruction :
    witnessDeps false emptyDag 0 [10] rawPlain = [] ∧
    accepts false [1] emptyDag 0 [10] rawPlain = true ∧
    nextProv false [1] emptyDag 0 [10] [rawPlain] = [10] ∧
    provTrace false [1] emptyDag 0 [10] [[rawPlain], [rawPlain], [rawPlain]] =
      [[10], [10], [10], [10]] ∧
    witnessDeps true emptyDag 0 [10] rawPlain = [10] ∧
    accepts true [1] emptyDag 0 [10] rawPlain = false ∧
    nextProv true [1] emptyDag 0 [10] [rawPlain] = [] := by
  decide

/-! ## §3 Fix: the cone-closed commons fence -/

/-- **Fix (H1 withdrawal lifted to pretraining).** For ANY trainer and any revocation of
non-commons ids, the fenced corpus equals its own cold replay: `Hot == Cold`. -/
theorem fence_hot_eq_cold {A : Type} (train : List Log → A) (commons revoked : List Nat)
    (D : Dag) (fuel : Nat) (hdisj : ∀ r ∈ revoked, r ∉ commons) (logs : List Log) :
    train (coldCone D fuel revoked (coneFence commons D fuel logs)) =
      train (coneFence commons D fuel logs) := by
  congr 1
  unfold coldCone
  apply List.filter_eq_self.mpr
  intro l hl
  unfold coneFence at hl
  have hall := (List.mem_filter.mp hl).2
  rw [List.all_eq_true] at hall ⊢
  intro d hd
  have hc : d ∈ commons := of_decide_eq_true (hall d hd)
  exact decide_eq_true (fun hr => hdisj d hr hc)

theorem filter_length_lt {α : Type} (p : α → Bool) :
    ∀ (xs : List α) (x : α), x ∈ xs → p x = false → (xs.filter p).length < xs.length := by
  intro xs
  induction xs with
  | nil => intro x hx; cases hx
  | cons y ys ih =>
    intro x hx hpx
    rcases List.mem_cons.mp hx with hxy | hxs
    · subst hxy
      have hle := List.length_filter_le p ys
      rw [List.filter_cons_of_neg (by simp [hpx]), List.length_cons]
      omega
    · have hlt := ih x hxs hpx
      by_cases hy : p y = true
      · rw [List.filter_cons_of_pos hy, List.length_cons, List.length_cons]
        omega
      · rw [List.filter_cons_of_neg hy, List.length_cons]
        omega

/-- **Sharp converse (Upper == Lower).** For the counting trainer, an accepted corpus
survives every single-id revocation of a non-commons id IFF every accepted log's
ancestry cone is commons. The cone fence is the exact boundary, not merely sufficient. -/
theorem fence_exact_iff (commons : List Nat) (D : Dag) (fuel : Nat) (C : List Log) :
    (∀ r, r ∉ commons → (coldCone D fuel [r] C).length = C.length) ↔
    (∀ l ∈ C, ∀ d ∈ cone D fuel l.deps, d ∈ commons) := by
  constructor
  · intro h l hl d hd
    by_cases hc : d ∈ commons
    · exact hc
    · exfalso
      have hlt : (coldCone D fuel [d] C).length < C.length := by
        unfold coldCone
        apply filter_length_lt _ C l hl
        rw [Bool.eq_false_iff]
        intro hall
        rw [List.all_eq_true] at hall
        have := of_decide_eq_true (hall d hd)
        exact this (List.mem_singleton.mpr rfl)
      have heq := h d hc
      omega
  · intro h r hr
    congr 1
    unfold coldCone
    apply List.filter_eq_self.mpr
    intro l hl
    rw [List.all_eq_true]
    intro d hd
    apply decide_eq_true
    intro hmem
    have hdr : d = r := List.mem_singleton.mp hmem
    exact hr (hdr ▸ h l hl d hd)

/-- On an ancestry-closed registry the cheap direct-deps check already implies the
cone check, so the transitive leak needs a non-closed registry. -/
theorem closed_direct_implies_cone (commons : List Nat) (D : Dag) (hS : ParentClosed D commons)
    (fuel : Nat) (l : Log) (h : ∀ d ∈ l.deps, d ∈ commons) :
    ∀ d ∈ cone D fuel l.deps, d ∈ commons :=
  cone_subset_of_closed D commons hS fuel l.deps h

/-- `k!` enrollment-order invariance: the fence commutes with any reordering. -/
theorem fence_perm (commons : List Nat) (D : Dag) (fuel : Nat) {c₁ c₂ : List Log}
    (h : c₁.Perm c₂) : (coneFence commons D fuel c₁).Perm (coneFence commons D fuel c₂) :=
  List.Perm.filter _ h

theorem sumTrain_perm {c₁ c₂ : List Log} (h : c₁.Perm c₂) : sumTrain c₁ = sumTrain c₂ := by
  unfold sumTrain
  induction h with
  | nil => rfl
  | cons x _ ih => simp [List.map_cons, List.sum_cons, ih]
  | swap x y l => simp [List.map_cons, List.sum_cons]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

/-- Witness 1: the cone fence on `logsA` is revocation-proof (18 = 18). -/
theorem commons_fence_witness1 :
    sumTrain (coneFence [1, 2] emptyDag 0 logsA) = 18 ∧
    sumTrain (coldCone emptyDag 0 [10] (coneFence [1, 2] emptyDag 0 logsA)) = 18 := by
  decide

def logsAB : List Log :=
  [⟨1, [20], 3⟩, ⟨2, [1], -4⟩, ⟨3, [10, 20], 9⟩, ⟨4, [1, 2], 6⟩, ⟨5, [2], 1⟩, ⟨6, [70], 8⟩]

/-- Witness 2: two tenants (10, 20) revoked in both orders, plus the two-hop skill 70,
over the multi-hop DAG with fuel 2. -/
theorem commons_fence_witness2 :
    sumTrain (coldCone dagMulti 2 [10, 20] (coneFence [1, 2] dagMulti 2 logsAB)) =
      sumTrain (coneFence [1, 2] dagMulti 2 logsAB) ∧
    sumTrain (coldCone dagMulti 2 [20, 10] (coneFence [1, 2] dagMulti 2 logsAB)) =
      sumTrain (coneFence [1, 2] dagMulti 2 logsAB) ∧
    sumTrain (coneFence [1, 2] dagMulti 2 logsAB) = 3 ∧
    (coneFence [1, 2] dagMulti 2 logsAB).length = 3 := by
  decide

/-- Exactness witnesses: the commons-only corpus survives revocations of 10 and 20;
`logsA` does not survive revoking 10. -/
theorem fence_exact_witnesses :
    (coldCone emptyDag 0 [10] (coneFence [1, 2] emptyDag 0 logsAB)).length = 3 ∧
    (coldCone emptyDag 0 [20] (coneFence [1, 2] emptyDag 0 logsAB)).length = 3 ∧
    (coldCone emptyDag 0 [10] logsA).length = 2 ∧ logsA.length = 4 := by
  decide

/-- `k!` witnesses: a 3-cycle and a reversal of `logsAB` give the same fenced statistic. -/
theorem kfact_witnesses :
    sumTrain (coneFence [1, 2] dagMulti 2 logsAB.reverse) =
      sumTrain (coneFence [1, 2] dagMulti 2 logsAB) ∧
    sumTrain (coneFence [1, 2] dagMulti 2 (logsAB.drop 2 ++ logsAB.take 2)) =
      sumTrain (coneFence [1, 2] dagMulti 2 logsAB) := by
  decide

/-! ## §4 Fix: base-provenance binding and the generational induction -/

/-- With `TAG_BASE` binding the reported witness IS the true dependency cone. -/
theorem bound_witness_eq_true (D : Dag) (fuel : Nat) (prov : List Nat) (r : RawLog) :
    witnessDeps true D fuel prov r = trueDeps D fuel prov r := rfl

/-- The bound fence decision is exact: it accepts iff the true cone is commons. -/
theorem accepts_bound_exact (commons : List Nat) (D : Dag) (fuel : Nat) (prov : List Nat)
    (r : RawLog) :
    accepts true commons D fuel prov r = true ↔ ∀ d ∈ trueDeps D fuel prov r, d ∈ commons := by
  unfold accepts
  rw [bound_witness_eq_true, List.all_eq_true]
  constructor
  · intro h d hd; exact of_decide_eq_true (h d hd)
  · intro h d hd; exact decide_eq_true (h d hd)

/-- **Exact generational characterization.** For ANY gate, the next base's true
provenance is commons IFF every log the gate accepts passes the TAG_BASE-bound
cone-closed commons fence. -/
theorem provenance_clean_iff_bound_fence (gate : RawLog → Bool) (commons : List Nat) (D : Dag)
    (fuel : Nat) (prov : List Nat) (batch : List RawLog) :
    (∀ d ∈ nextProvG gate D fuel prov batch, d ∈ commons) ↔
    (∀ r ∈ batch, gate r = true → accepts true commons D fuel prov r = true) := by
  constructor
  · intro h r hr hg
    rw [accepts_bound_exact]
    intro d hd
    apply h
    unfold nextProvG
    exact List.mem_flatMap.mpr ⟨r, List.mem_filter.mpr ⟨hr, hg⟩, hd⟩
  · intro h d hd
    unfold nextProvG at hd
    obtain ⟨r, hr, hdr⟩ := List.mem_flatMap.mp hd
    have hmem := List.mem_filter.mp hr
    exact (accepts_bound_exact commons D fuel prov r).mp (h r hmem.1 hmem.2) d hdr

/-- **Fix: provenance-bound fenced generations stay clean**, whatever the base. -/
theorem fenced_next_base_commons (commons : List Nat) (D : Dag) (fuel : Nat) (prov : List Nat)
    (batch : List RawLog) : ∀ d ∈ nextProv true commons D fuel prov batch, d ∈ commons :=
  (provenance_clean_iff_bound_fence (accepts true commons D fuel prov) commons D fuel prov
    batch).mpr (fun _ _ hg => hg)

/-- **Generational induction:** if `W_0` is commons, every `W_n` in the flywheel is. -/
theorem generations_clean (commons : List Nat) (D : Dag) (fuel : Nat) :
    ∀ (bs : List (List RawLog)) (p0 : List Nat), (∀ d ∈ p0, d ∈ commons) →
      ∀ p ∈ provTrace true commons D fuel p0 bs, ∀ d ∈ p, d ∈ commons := by
  intro bs
  induction bs with
  | nil =>
    intro p0 h0 p hp
    have : p = p0 := List.mem_singleton.mp hp
    subst this; exact h0
  | cons b bs ih =>
    intro p0 h0 p hp
    rcases List.mem_cons.mp hp with hp | hp
    · subst hp; exact h0
    · exact ih _ (fenced_next_base_commons commons D fuel p0 b) p hp

def genBatch1 : List RawLog := [⟨1, [2], 5⟩, ⟨2, [70], 7⟩, ⟨3, [], 1⟩]
def genBatch2 : List RawLog := [⟨4, [2], 2⟩, ⟨5, [20], 9⟩]

/-- Witness 1: commons base, two generations; the two-hop skill 70 and tenant 20 are
rejected; every generation's true provenance is commons. -/
theorem generations_witness1 :
    provTrace true [1, 2] dagMulti 2 [1] [genBatch1, genBatch2] =
      [[1], [2, 1, 1], [2, 2, 1, 1]] := by
  decide

/-- Witness 2: a base contaminated BEFORE the fence (`W_0 ⊇ {10}`). The bound fence
starves generation 1 (every log carries 10), so `W_1`, retrained from the fenced
corpus, is clean, and generation 2 resumes on commons. The unbound fence instead
launders 10 into every generation. -/
theorem generations_witness2 :
    provTrace true [1, 2] dagMulti 2 [10] [genBatch1, genBatch2] = [[10], [], [2]] ∧
    (provTrace false [1, 2] dagMulti 2 [10] [genBatch1, genBatch2]).all
      (fun p => decide (10 ∈ p)) = true := by
  decide

/-! ## §5 The `TAG_BASE` 37-byte frame -/

/-- New ExecWitness tag for base-model provenance. 9/10 are the Lean `TAG_FIRE` /
`TAG_DERIVE`; the Python engine uses 9..12 for epoch/tenant frames; the tag budget is 0..15. -/
def TAG_BASE : Nat := 13

theorem tag_base_fresh : TAG_BASE ∉ [9, 10, 11, 12] ∧ TAG_BASE ≤ 15 := by decide

/-- Little-endian `k`-byte encoding. -/
def le : Nat → Nat → List Nat
  | 0, _ => []
  | k + 1, n => n % 256 :: le k (n / 256)

def decLE : List Nat → Nat
  | [] => 0
  | b :: bs => b + 256 * decLE bs

theorem le_length : ∀ k n : Nat, (le k n).length = k := by
  intro k
  induction k with
  | zero => intro n; rfl
  | succ k ih => intro n; simp [le, ih]

theorem decLE_le : ∀ k n : Nat, n < 256 ^ k → decLE (le k n) = n := by
  intro k
  induction k with
  | zero => intro n h; simp at h; subst h; rfl
  | succ k ih =>
    intro n h
    have h' : n < 256 ^ k * 256 := by rw [← Nat.pow_succ]; exact h
    have hq : n / 256 < 256 ^ k := (Nat.div_lt_iff_lt_mul (by decide)).mpr h'
    simp only [le, decLE]
    rw [ih _ hq]
    exact Nat.mod_add_div n 256

/-- One base-provenance frame: `<IBqq` layout (seq, tag, generation, provenance id)
plus a 16-byte chain digest, exactly like the V7-M31 clear frame. -/
structure BaseFrame where
  seq : Nat
  gen : Nat
  provId : Nat
  digest : Nat
  deriving DecidableEq, Repr

def BaseFrame.ok (f : BaseFrame) : Prop :=
  f.seq < 256 ^ 4 ∧ f.gen < 256 ^ 8 ∧ f.provId < 256 ^ 8 ∧ f.digest < 256 ^ 16

def encBase (f : BaseFrame) : List Nat :=
  le 4 f.seq ++ (le 1 TAG_BASE ++ (le 8 f.gen ++ (le 8 f.provId ++ le 16 f.digest)))

/-- Strict decoder: 37 bytes and tag byte `TAG_BASE`, else reject. -/
def decBase (bs : List Nat) : Option BaseFrame :=
  if bs.length = 37 ∧ decLE ((bs.drop 4).take 1) = TAG_BASE then
    some ⟨decLE (bs.take 4), decLE ((bs.drop 5).take 8), decLE ((bs.drop 13).take 8),
      decLE (bs.drop 21)⟩
  else none

theorem encBase_length (f : BaseFrame) : (encBase f).length = 37 := by
  simp [encBase, le_length]

/-- **`TAG_BASE` round trip:** every in-range base frame decodes to itself. -/
theorem tag_base_frame_roundtrip (f : BaseFrame) (h : f.ok) : decBase (encBase f) = some f := by
  obtain ⟨h1, h2, h3, h4⟩ := h
  have hl4 := le_length 4 f.seq
  have hl1 := le_length 1 TAG_BASE
  have hl8a := le_length 8 f.gen
  have hl8b := le_length 8 f.provId
  have htag : decLE (le 1 TAG_BASE) = TAG_BASE := by decide
  have e0 : (encBase f).take 4 = le 4 f.seq := by
    unfold encBase; exact List.take_left' hl4
  have e1 : ((encBase f).drop 4).take 1 = le 1 TAG_BASE := by
    unfold encBase; rw [List.drop_left' hl4]; exact List.take_left' hl1
  have e2 : ((encBase f).drop 5).take 8 = le 8 f.gen := by
    unfold encBase
    rw [show (5 : Nat) = 4 + 1 from rfl, ← List.drop_drop, List.drop_left' hl4,
      List.drop_left' hl1]
    exact List.take_left' hl8a
  have e3 : ((encBase f).drop 13).take 8 = le 8 f.provId := by
    unfold encBase
    rw [show (13 : Nat) = 4 + 1 + 8 from rfl, ← List.drop_drop, ← List.drop_drop,
      List.drop_left' hl4, List.drop_left' hl1, List.drop_left' hl8a]
    exact List.take_left' hl8b
  have e4 : (encBase f).drop 21 = le 16 f.digest := by
    unfold encBase
    rw [show (21 : Nat) = 4 + 1 + 8 + 8 from rfl, ← List.drop_drop, ← List.drop_drop,
      ← List.drop_drop, List.drop_left' hl4, List.drop_left' hl1, List.drop_left' hl8a,
      List.drop_left' hl8b]
  have hc : (encBase f).length = 37 ∧ decLE (((encBase f).drop 4).take 1) = TAG_BASE :=
    ⟨encBase_length f, by rw [e1, htag]⟩
  unfold decBase
  split
  · rw [e0, e2, e3, e4, decLE_le 4 _ h1, decLE_le 8 _ h2, decLE_le 8 _ h3, decLE_le 16 _ h4]
  · rename_i hn
    exact absurd hc hn

/-- A base provenance list as consecutive `TAG_BASE` frames. -/
def encProv (s g : Nat) : List Nat → List (List Nat)
  | [] => []
  | p :: ps => encBase ⟨s, g, p, 0⟩ :: encProv (s + 1) g ps

def decProv : List (List Nat) → Option (List Nat)
  | [] => some []
  | bs :: rest =>
    match decBase bs, decProv rest with
    | some f, some ps => some (f.provId :: ps)
    | _, _ => none

/-- **List round trip:** the bound provenance is recovered exactly from its frames. -/
theorem tag_base_frames_roundtrip (g : Nat) (hg : g < 256 ^ 8) :
    ∀ (prov : List Nat) (s : Nat), s + prov.length ≤ 256 ^ 4 → (∀ p ∈ prov, p < 256 ^ 8) →
      decProv (encProv s g prov) = some prov := by
  intro prov
  induction prov with
  | nil => intro s _ _; rfl
  | cons p ps ih =>
    intro s hs hp
    have hok : BaseFrame.ok ⟨s, g, p, 0⟩ :=
      ⟨show s < 256 ^ 4 by simp at hs; omega, hg, hp p (List.mem_cons_self ..),
        show (0 : Nat) < 256 ^ 16 by decide⟩
    have hrest : decProv (encProv (s + 1) g ps) = some ps :=
      ih (s + 1) (by simp at hs; omega) (fun q hq => hp q (List.mem_cons_of_mem _ hq))
    simp only [encProv, decProv, tag_base_frame_roundtrip _ hok, hrest]

/-- Witness 1: a concrete frame (generation 2, tenant 10, a nonzero digest). -/
theorem tag_base_witness1 :
    encBase ⟨1, 2, 10, 0xDEADBEEF⟩ =
      [1, 0, 0, 0, 13, 2, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0,
        0xEF, 0xBE, 0xAD, 0xDE, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] ∧
    decBase (encBase ⟨1, 2, 10, 0xDEADBEEF⟩) = some ⟨1, 2, 10, 0xDEADBEEF⟩ := by
  decide

/-- Witness 2: a two-id provenance list round-trips, and a FIRE-tagged (9) frame of the
same shape is rejected by the `TAG_BASE` decoder. -/
theorem tag_base_witness2 :
    decProv (encProv 5 3 [10, 70000]) = some [10, 70000] ∧
    decBase (le 4 1 ++ le 1 9 ++ le 8 2 ++ le 8 10 ++ le 16 0) = none := by
  decide

/-! ## §6 GRPO group-advantage coupling and group isolation -/

/-- Centered reward scaled by `G`: `c_i = G·r_i − Σ r`, so `A_i = c_i / √(Σ c_j² / G)`. -/
def centered (r : List Int) (x : Int) : Int := (r.length : Int) * x - r.sum

/-- Exact squared GRPO advantage of rollout `i` as `(num, den)`: `A_i² = G·c_i² / Σ c_j²`. -/
def advSq (r : List Int) (i : Nat) : Int × Int :=
  let c := centered r (r.getD i 0)
  ((r.length : Int) * c * c, (r.map (fun x => centered r x * centered r x)).sum)

/-- Two advantages agree iff signs agree and the squared ratios cross-multiply. -/
def advEq (r s : List Int) (i : Nat) : Bool :=
  (centered r (r.getD i 0)).sign == (centered s (s.getD i 0)).sign &&
    (advSq r i).1 * (advSq s i).2 == (advSq s i).1 * (advSq r i).2

/-- **Obstruction 4 (`grpo_group_coupling_contamination`).** Rollout 0 is commons and its
reward is 1 hot and cold. Sibling rollout 3 fired tenant A. Revoking A moves rollout 0's
advantage from `+1` (`A² = 16/16`) to `+√3` (`A² = 36/12`). -/
theorem grpo_group_coupling_contamination :
    [(1 : Int), 0, 0, 1].getD 0 0 = [(1 : Int), 0, 0, 0].getD 0 0 ∧
    advSq [1, 0, 0, 1] 0 = (16, 16) ∧
    advSq [1, 0, 0, 0] 0 = (36, 12) ∧
    advEq [1, 0, 0, 1] [1, 0, 0, 0] 0 = false := by
  decide

/-- A rollout with its witness-bound dependency cone and its verifier reward. -/
structure Rollout where
  deps : List Nat
  reward : Int
  deriving DecidableEq, Repr

/-- A GRPO prompt group; `judge` is the reward-verifier / prompt-router witness. -/
structure Group where
  rollouts : List Rollout
  judge : List Nat
  deriving DecidableEq, Repr

def allIn (S xs : List Nat) : Bool := xs.all (fun d => decide (d ∈ S))
def noneIn (R xs : List Nat) : Bool := xs.all (fun d => decide (d ∉ R))

def hotRewards (g : Group) : List Int := g.rollouts.map Rollout.reward

/-- Cold replay: a rollout whose cone, or whose judge, touches a revoked id falls back
to reward `fb` (the rollout cannot be regenerated or judged without the tenant). -/
def coldReward (revoked : List Nat) (fb : Int) (judge : List Nat) (ro : Rollout) : Int :=
  if noneIn revoked (ro.deps ++ judge) then ro.reward else fb

def coldRewards (revoked : List Nat) (fb : Int) (g : Group) : List Int :=
  g.rollouts.map (coldReward revoked fb g.judge)

/-- Group-complete isolation: accept a group iff its judge and EVERY rollout are commons. -/
def groupClean (commons : List Nat) (g : Group) : Bool :=
  allIn commons g.judge && g.rollouts.all (fun ro => allIn commons ro.deps)

def groupFence (commons : List Nat) (gs : List Group) : List Group := gs.filter (groupClean commons)

/-- GRPO surrogate gradient: every rollout's exact squared advantage. -/
def grad (rs : List (List Int)) : List (Int × Int) :=
  rs.flatMap (fun r => (List.range r.length).map (advSq r))

theorem coldRewards_eq_of_clean (commons revoked : List Nat) (fb : Int)
    (hdisj : ∀ r ∈ revoked, r ∉ commons) (g : Group)
    (h : ∀ ro ∈ g.rollouts, ∀ d ∈ ro.deps ++ g.judge, d ∈ commons) :
    coldRewards revoked fb g = hotRewards g := by
  unfold coldRewards hotRewards
  apply List.map_congr_left
  intro ro hro
  have hc : noneIn revoked (ro.deps ++ g.judge) = true := by
    unfold noneIn
    rw [List.all_eq_true]
    intro d hd
    exact decide_eq_true (fun hr => hdisj d hr (h ro hro d hd))
  unfold coldReward
  simp [hc]

theorem groupClean_spec (commons : List Nat) (g : Group) (h : groupClean commons g = true) :
    ∀ ro ∈ g.rollouts, ∀ d ∈ ro.deps ++ g.judge, d ∈ commons := by
  unfold groupClean allIn at h
  rw [Bool.and_eq_true, List.all_eq_true, List.all_eq_true] at h
  intro ro hro d hd
  rcases List.mem_append.mp hd with hd | hd
  · have := h.2 ro hro
    rw [List.all_eq_true] at this
    exact of_decide_eq_true (this d hd)
  · exact of_decide_eq_true (h.1 d hd)

/-- **Fix (`grpo_group_fence_exact`).** Excluding every group that contains a non-commons
rollout or judge restores exact `Hot == Cold` for ANY function of the accepted group
rewards: advantages, gradients, checkpoints (H1 withdrawal). -/
theorem grpo_group_fence_exact {A : Type} (train : List (List Int) → A)
    (commons revoked : List Nat) (fb : Int) (hdisj : ∀ r ∈ revoked, r ∉ commons)
    (gs : List Group) :
    train ((groupFence commons gs).map (coldRewards revoked fb)) =
      train ((groupFence commons gs).map hotRewards) := by
  congr 1
  apply List.map_congr_left
  intro g hg
  exact coldRewards_eq_of_clean commons revoked fb hdisj g
    (groupClean_spec commons g (List.mem_filter.mp hg).2)

/-- Zero gradient shift, as the special case `train = grad`. -/
theorem grpo_zero_gradient_shift (commons revoked : List Nat) (fb : Int)
    (hdisj : ∀ r ∈ revoked, r ∉ commons) (gs : List Group) :
    grad ((groupFence commons gs).map (coldRewards revoked fb)) =
      grad ((groupFence commons gs).map hotRewards) :=
  grpo_group_fence_exact grad commons revoked fb hdisj gs

/-- **Sharp converse (Upper == Lower).** An accepted set of groups is invariant under
every single-id revocation with every fallback reward IFF every rollout cone and every
judge in it is commons. One non-commons member anywhere in a group breaks it. -/
theorem grpo_group_fence_exact_iff (commons : List Nat) (gs : List Group) :
    (∀ r, r ∉ commons → ∀ fb : Int, gs.map (coldRewards [r] fb) = gs.map hotRewards) ↔
    (∀ g ∈ gs, ∀ ro ∈ g.rollouts, ∀ d ∈ ro.deps ++ g.judge, d ∈ commons) := by
  constructor
  · intro h g hg ro hro d hd
    by_cases hc : d ∈ commons
    · exact hc
    · exfalso
      have hall := h d hc (ro.reward + 1)
      have hg' := (List.map_inj_left.mp hall) g hg
      unfold coldRewards hotRewards at hg'
      have hro' := (List.map_inj_left.mp hg') ro hro
      have hn : noneIn [d] (ro.deps ++ g.judge) = false := by
        unfold noneIn
        rw [Bool.eq_false_iff, ne_eq, List.all_eq_true]
        intro hnone
        exact of_decide_eq_true (hnone d hd) (List.mem_singleton.mpr rfl)
      unfold coldReward at hro'
      simp [hn] at hro'
      omega
  · intro h r hr fb
    apply List.map_congr_left
    intro g hg
    exact coldRewards_eq_of_clean commons [r] fb
      (fun x hx => by rw [List.mem_singleton.mp hx]; exact hr) g (h g hg)

/-- Commons = {1, 2}; tenant A = 10. Rollout 3 fired A. -/
def gMixed : Group := ⟨[⟨[1], 1⟩, ⟨[2], 0⟩, ⟨[1], 0⟩, ⟨[10], 1⟩], [1]⟩
/-- Every rollout commons, but the reward judge is tenant 20. -/
def gJudge : Group := ⟨[⟨[1], 1⟩, ⟨[2], 0⟩], [20]⟩
def gClean1 : Group := ⟨[⟨[1], 1⟩, ⟨[2], 0⟩, ⟨[1], 0⟩, ⟨[2], 1⟩], [2]⟩
def gClean2 : Group := ⟨[⟨[1, 2], 3⟩, ⟨[2], -1⟩, ⟨[1], 2⟩], [1, 2]⟩

/-- Per-rollout fence: keep clean rollouts with advantages computed on the HOT group. -/
def perRolloutAdv (commons : List Nat) (g : Group) : List (Int × Int) :=
  ((List.range g.rollouts.length).filter
    (fun i => allIn commons ((g.rollouts.getD i ⟨[], 0⟩).deps ++ g.judge))).map
    (advSq (hotRewards g))

/-- **Obstruction 5 (per-rollout fence after normalization).** It keeps the three clean
rollouts of `gMixed` but their advantages are the contaminated hot ones; the group fence
drops `gMixed` and `gJudge` entirely. -/
theorem per_rollout_fence_leaks :
    perRolloutAdv [1, 2] gMixed = [(16, 16), (16, 16), (16, 16)] ∧
    (List.range 4).map (advSq (coldRewards [10] 0 gMixed)) =
      [(36, 12), (4, 12), (4, 12), (4, 12)] ∧
    hotRewards gJudge ≠ coldRewards [20] 0 gJudge ∧
    groupFence [1, 2] [gMixed, gJudge, gClean1] = [gClean1] := by
  decide

/-- Witness 1: one clean group and one tenant group; after the group fence, revoking 10
gives an identical gradient. -/
theorem grpo_fence_witness1 :
    grad ((groupFence [1, 2] [gMixed, gClean1]).map (coldRewards [10] 0)) =
      grad ((groupFence [1, 2] [gMixed, gClean1]).map hotRewards) ∧
    grad ((groupFence [1, 2] [gMixed, gClean1]).map hotRewards) =
      [(16, 16), (16, 16), (16, 16), (16, 16)] ∧
    grad ([gMixed, gClean1].map (coldRewards [10] 0)) ≠
      grad ([gMixed, gClean1].map hotRewards) := by
  decide

/-- Witness 2: three groups, tenants 10 and 20 revoked together with fallback −5; the
fenced gradient is unchanged and nonzero. -/
theorem grpo_fence_witness2 :
    grad ((groupFence [1, 2] [gJudge, gClean2, gMixed, gClean1]).map (coldRewards [10, 20] (-5))) =
      grad ((groupFence [1, 2] [gJudge, gClean2, gMixed, gClean1]).map hotRewards) ∧
    (groupFence [1, 2] [gJudge, gClean2, gMixed, gClean1]).length = 2 ∧
    grad ((groupFence [1, 2] [gClean2]).map hotRewards) = [(75, 78), (147, 78), (12, 78)] := by
  decide

end V9M27

/-! ## Axiom audit: standard axioms only. -/
#print axioms V9M27.snapshot_fence_leaks
#print axioms V9M27.transitive_distillation_leak
#print axioms V9M27.self_declared_registry_not_closed
#print axioms V9M27.base_laundering_empty_deps_obstruction
#print axioms V9M27.grpo_group_coupling_contamination
#print axioms V9M27.per_rollout_fence_leaks
#print axioms V9M27.self_subset_cone
#print axioms V9M27.cone_subset_of_closed
#print axioms V9M27.fence_hot_eq_cold
#print axioms V9M27.filter_length_lt
#print axioms V9M27.fence_exact_iff
#print axioms V9M27.closed_direct_implies_cone
#print axioms V9M27.fence_perm
#print axioms V9M27.sumTrain_perm
#print axioms V9M27.commons_fence_witness1
#print axioms V9M27.commons_fence_witness2
#print axioms V9M27.fence_exact_witnesses
#print axioms V9M27.kfact_witnesses
#print axioms V9M27.bound_witness_eq_true
#print axioms V9M27.accepts_bound_exact
#print axioms V9M27.provenance_clean_iff_bound_fence
#print axioms V9M27.fenced_next_base_commons
#print axioms V9M27.generations_clean
#print axioms V9M27.generations_witness1
#print axioms V9M27.generations_witness2
#print axioms V9M27.tag_base_fresh
#print axioms V9M27.le_length
#print axioms V9M27.decLE_le
#print axioms V9M27.encBase_length
#print axioms V9M27.tag_base_frame_roundtrip
#print axioms V9M27.tag_base_frames_roundtrip
#print axioms V9M27.tag_base_witness1
#print axioms V9M27.tag_base_witness2
#print axioms V9M27.coldRewards_eq_of_clean
#print axioms V9M27.groupClean_spec
#print axioms V9M27.grpo_group_fence_exact
#print axioms V9M27.grpo_zero_gradient_shift
#print axioms V9M27.grpo_group_fence_exact_iff
#print axioms V9M27.grpo_fence_witness1
#print axioms V9M27.grpo_fence_witness2
