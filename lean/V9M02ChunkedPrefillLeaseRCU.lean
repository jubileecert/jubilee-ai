import Init

/-!
# V9-M02 — Whole-Request Chunked Prefill Pin, Physical Page Leases,
  Sealed-Block CoW & Overlap-Scheduler RCU Reclamation

Self-contained pure `Init` Lean 4.36.0 formal verification module unifying
Claude F1-B02 and Track-B F1-B02/F1-B09 for production frontier serving engines
(vLLM PagedAttention / v1 overlap scheduler, SGLang RadixAttention / overlap
scheduler, Mooncake/NIXL disaggregated Prefill-Decode).

## Structure

* **Part 0 — Survivor Snapshots, Sticky `C*` & `k!` Order Invariance:**
  Request-scoped effective survivor predicate `eff` and canonical tag `snapTag`,
  sticky `C*` tombstone monotonicity (`cstar_sticky_no_resurrection`), and `k!`
  enrollment-order invariance (`snapTag_perm_invariant`).
* **Part 1 — Mid-Prefill Torn-KV Obstruction & Whole-Request Pin Sharpness:**
  Explicit countermodel (`chunked_prefill_tear_obstruction`) where per-chunk
  epoch and tag checks both pass while producing a Frankenstein causal KV prefix
  matching neither `Cold(E0)` nor `Cold(E1)`; constructive fix
  (`whole_request_pin_eq_cold`) and exact `Upper == Lower` iff characterization
  (`chunked_pin_exact_iff`), with 2 concrete realizability witnesses.
* **Part 2 — Whole-Request Pin & Multi-Chunk / Preemption / Decode Linearizability:**
  Operational concurrent serving machine supporting multi-chunk causal prefill,
  preemption host swap-out / swap-in, multi-step autoregressive decode, atomic
  whole-request survivor-tag commit, concurrent enrollments & sticky `C*`
  excisions, and unconditional `SAFETY` dominance. Proves full trace
  linearizability (`chunked_trace_linearizable`), exact `Hot == Cold`,
  preemption stale-swap-in obstruction (`preempt_swapin_stale_obstruction`),
  and exact release-gate iff characterization (`whole_pin_gate_iff`), with 2
  concrete realizability witnesses.
* **Part 3 — Physical Page Leases & Sealed-Block CoW:**
  - *3A (RDMA Physical Page Leases):* Delayed RDMA write into prematurely
    recycled page breaks isolation (`delayed_rdma_write_corrupts_recycled_page`);
    disjoint physical leases until writer retirement guarantee page isolation
    (`physical_lease_isolated_writes`) with exact iff characterization
    (`physical_lease_isolation_iff`) and 2 witnesses.
  - *3B (Sealed-Block CoW & Joint Beam Reorder):* Partial PagedAttention tail
    aliasing obstruction (`partial_block_fork_aliasing_obstruction`); sealed
    shared pages + disjoint private tails guarantee full branch isolation
    (`cow_partial_block_isolated`), exact modulo boundary
    (`partial_block_cow_required_iff`), and joint `(KV, Robe, SAFETY)` beam
    reorder equivariance (`beam_reorder_kv_only_drops_safety_veto`,
    `beam_reorder_joint_equivariant`), with 2 witnesses.
* **Part 4 — Overlap-Scheduler RCU Grace-Period Safety:**
  Operational VRAM slot-bank model under lookahead overlap depth `depth`
  (`depth = 1` for 1-step overlap schedulers). Proves immediate reuse causes
  slot UAF/ABA (`overlap_immediate_reuse_causes_uaf`), waiting past the active
  grace period eliminates all UAF/ABA (`rcu_grace_period_zero_uaf`), exact
  `Upper == Lower` iff characterization (`rcu_grace_period_zero_uaf_iff`),
  staged-descriptor excision squash (`staged_descriptor_squash_hot_eq_cold`),
  and the bounded-pool capacity/backpressure impossibility wall
  (`rcu_capacity_or_backpressure_wall`), with 2 concrete realizability witnesses.

Zero proof holes, zero custom declarations, zero compiled-evaluation shortcuts.
-/

set_option autoImplicit false

namespace V9M02

/-! ============================================================================
    PART 0 — Survivor Snapshots, Sticky `C*` Anti-Resurrection & `k!` Invariance
    ============================================================================ -/

/-- Authoritative serving snapshot carrying monotonic publication epoch,
    enrolled skill list (in arbitrary enrollment order), and sticky `C*`
    tombstone set. -/
structure Snap where
  epoch : Nat
  live  : List Nat
  dead  : List Nat
  deriving DecidableEq, Repr

/-- Effective survivor predicate for a request with gate list `gates`.
    A skill `k` is active iff gated open, enrolled in `live`, AND NOT in
    the sticky `C*` tombstone list `dead`. -/
def eff (s : Snap) (gates : List Nat) (k : Nat) : Bool :=
  decide (k ∈ gates) && decide (k ∈ s.live) && decide (k ∉ s.dead)

/-- Canonical request-scoped survivor tag evaluated in the request's fixed gate order. -/
def snapTag (s : Snap) (gates : List Nat) : List Bool :=
  gates.map (eff s gates)

/-- Registry mutations: skill enrollment (guarded by sticky `C*`) and excision. -/
inductive Edit where
  | enroll (k : Nat)
  | excise (k : Nat)
  deriving DecidableEq, Repr

/-- Apply a registry edit preserving sticky `C*` anti-resurrection.
    Tombstoned skills can never be re-enrolled and `dead` only grows. -/
def applyEdit (s : Snap) : Edit → Snap
  | .enroll k =>
      ⟨s.epoch + 1, if k ∈ s.dead then s.live else k :: s.live, s.dead⟩
  | .excise k =>
      ⟨s.epoch + 1, s.live.filter (fun j => j != k), k :: s.dead⟩

/-- Apply a finite sequence of edits to a snapshot. -/
def applyEdits (s : Snap) (es : List Edit) : Snap :=
  es.foldl applyEdit s

/-- Helper: equal `List.map` outputs imply pointwise equality on all members. -/
private theorem map_eq_at {f f' : Nat → Bool} : ∀ (g : List Nat) (k : Nat),
    g.map f = g.map f' → k ∈ g → f k = f' k
  | [], _, _, hk => by simp at hk
  | x :: xs, k, h, hk => by
    simp only [List.map_cons, List.cons.injEq] at h
    cases List.mem_cons.mp hk with
    | inl e => subst e; exact h.1
    | inr m => exact map_eq_at xs k h.2 m

/-- **Theorem 0-1 (Tag-to-Predicate Equivalence).** Equal survivor tags force
    identical effective-set predicates at every skill ID (including off-gate IDs). -/
theorem eff_eq_of_snapTag (s1 s2 : Snap) (g : List Nat)
    (h : snapTag s1 g = snapTag s2 g) : eff s1 g = eff s2 g := by
  funext k
  by_cases hk : k ∈ g
  · exact map_eq_at g k h hk
  · simp [eff, hk]

/-- **Theorem 0-2 (`k!` Enrollment-Order & Tombstone-Order Invariance).**
    Any permutation of `live` and any permutation of `dead` produce the exact
    same effective survivor predicate and canonical `snapTag`. -/
theorem snapTag_perm_invariant (s1 s2 : Snap) (g : List Nat)
    (hLive : s1.live.Perm s2.live) (hDead : s1.dead.Perm s2.dead) :
    snapTag s1 g = snapTag s2 g ∧ eff s1 g = eff s2 g := by
  have heff : eff s1 g = eff s2 g := by
    funext k
    simp [eff, hLive.mem_iff, hDead.mem_iff]
  exact ⟨by unfold snapTag; rw [heff], heff⟩

/-- **Theorem 0-3 (Sticky `C*` Tombstone Monotonicity).** Every edit preserves
    existing tombstones in `dead`, and `applyEdits` preserves them across any
    arbitrary future history. -/
theorem cstar_dead_monotone (s : Snap) (es : List Edit) (k : Nat) (hk : k ∈ s.dead) :
    k ∈ (applyEdits s es).dead := by
  induction es generalizing s with
  | nil => exact hk
  | cons e rest ih =>
    apply ih
    cases e with
    | enroll j => exact hk
    | excise j => exact List.mem_cons_of_mem j hk

/-- **Theorem 0-4 (Sticky `C*` Anti-Resurrection).** Once skill `k` is excised,
    no subsequent sequence of enrollments or edits can ever make `k` effective. -/
theorem cstar_sticky_no_resurrection (s : Snap) (es : List Edit) (g : List Nat) (k : Nat) :
    eff (applyEdits (applyEdit s (.excise k)) es) g k = false := by
  have hmem : k ∈ (applyEdits (applyEdit s (.excise k)) es).dead :=
    cstar_dead_monotone (applyEdit s (.excise k)) es k (by simp [applyEdit])
  simp [eff, hmem]

/-! ============================================================================
    PART 1 — Mid-Prefill Torn-KV Obstruction & Whole-Request Pin Sharpness
    ============================================================================ -/

/-- Causal KV cache prefix represented as one entry per prefilled chunk. -/
abbrev KVBlock := List Nat

/-- Causal chunk kernel: computes the next chunk's KV entry from the accumulated
    prior KV prefix, the chunk token payload, and the effective survivor predicate. -/
abbrev ChunkKernel := KVBlock → Nat → (Nat → Bool) → Nat

/-- Append one causally computed chunk KV entry under snapshot `s`. -/
def appendChunk (kern : ChunkKernel) (g : List Nat) (kv : KVBlock) (tok : Nat) (s : Snap) :
    KVBlock :=
  kv ++ [kern kv tok (eff s g)]

/-- Scheduled chunk execution record: `(chunkTok, startSnap, endSnap)`. -/
abbrev ChunkExec := Nat × Snap × Snap

/-- Actual chunked prefill execution: each chunk computes under its own `startSnap`. -/
def runChunked (kern : ChunkKernel) (g : List Nat) (steps : List ChunkExec) : KVBlock :=
  steps.foldl (fun kv st => appendChunk kern g kv st.1 st.2.1) []

/-- Cold reference chunked prefill: every chunk runs under one fixed snapshot `pin`. -/
def coldChunked (kern : ChunkKernel) (g : List Nat) (pin : Snap) (toks : List Nat) : KVBlock :=
  toks.foldl (fun kv tok => appendChunk kern g kv tok pin) []

/-- Naive per-chunk epoch fence (brackets a single forward pass, as in single-step
    stale-serve guards): checks only `start.epoch = end.epoch` per chunk. -/
def perChunkEpochFence (steps : List ChunkExec) : Bool :=
  steps.all (fun st => decide (st.2.1.epoch = st.2.2.epoch))

/-- Per-chunk survivor-tag fence: checks only `snapTag start g = snapTag end g` per chunk. -/
def perChunkTagFence (g : List Nat) (steps : List ChunkExec) : Bool :=
  steps.all (fun st => decide (snapTag st.2.1 g = snapTag st.2.2 g))

/-- Whole-request survivor-tag pin fence: binds every chunk's start AND end snapshot
    to the request's admission-pinned survivor tag. -/
def wholeRequestTagFence (g : List Nat) (pin : Snap) (steps : List ChunkExec) : Bool :=
  steps.all (fun st =>
    decide (snapTag st.2.1 g = snapTag pin g) && decide (snapTag st.2.2 g = snapTag pin g))

/-- Concrete causal chunk kernel depending on prior KV sum, token, and skill 1 & 2 activity. -/
def demoChunkKernel : ChunkKernel := fun prev tok m =>
  prev.sum * 3 + tok * 5 + (if m 1 then 11 else 0) + (if m 2 then 23 else 0) + 1

def snapE0 : Snap := ⟨1, [1], []⟩
def snapE1 : Snap := applyEdit snapE0 (.excise 1)

/-- Four-chunk prompt `[2, 4, 6, 8]` where excision of skill `1` (`E0 -> E1`) lands
    between chunk 2 (end) and chunk 3 (start). Every individual chunk is epoch-clean. -/
def tornPrefillSteps : List ChunkExec :=
  [(2, snapE0, snapE0), (4, snapE0, snapE0), (6, snapE0, snapE0), (8, snapE1, snapE1)]

/-- **Obstruction Countermodel 1-1 (`chunked_prefill_tear_obstruction` — F1-B02).**
    When an excision lands between prefill chunks, BOTH per-chunk epoch checks AND
    per-chunk tag checks return `true`, yet the assembled causal KV prefix matches
    NEITHER `Cold(E0)` NOR `Cold(E1)` (Frankenstein torn KV). The whole-request
    tag fence rejects both `E0` and `E1`. -/
theorem chunked_prefill_tear_obstruction :
    perChunkEpochFence tornPrefillSteps = true ∧
    perChunkTagFence [1] tornPrefillSteps = true ∧
    runChunked demoChunkKernel [1] tornPrefillSteps ≠
      coldChunked demoChunkKernel [1] snapE0 [2, 4, 6, 8] ∧
    runChunked demoChunkKernel [1] tornPrefillSteps ≠
      coldChunked demoChunkKernel [1] snapE1 [2, 4, 6, 8] ∧
    wholeRequestTagFence [1] snapE0 tornPrefillSteps = false ∧
    wholeRequestTagFence [1] snapE1 tornPrefillSteps = false := by
  decide

private theorem foldl_chunk_eq_cold (kern : ChunkKernel) (g : List Nat) (pin : Snap) :
    ∀ (steps : List ChunkExec) (acc : KVBlock),
      (∀ st ∈ steps, snapTag st.2.1 g = snapTag pin g) →
      steps.foldl (fun kv st => appendChunk kern g kv st.1 st.2.1) acc =
        (steps.map Prod.fst).foldl (fun kv tok => appendChunk kern g kv tok pin) acc
  | [], _, _ => rfl
  | st :: rest, acc, h => by
    simp only [List.foldl_cons, List.map_cons]
    have htag : snapTag st.2.1 g = snapTag pin g := h st (by simp)
    have heff : eff st.2.1 g = eff pin g := eff_eq_of_snapTag st.2.1 pin g htag
    have hstep : appendChunk kern g acc st.1 st.2.1 = appendChunk kern g acc st.1 pin := by
      unfold appendChunk
      rw [heff]
    rw [hstep]
    exact foldl_chunk_eq_cold kern g pin rest _ (fun q hq => h q (by simp [hq]))

/-- **Fix Theorem 1-1 (Whole-Request Pin Implies Exact Cold KV).**
    Whenever `wholeRequestTagFence g pin steps = true`, the multi-chunk causal KV
    prefix is bit-identical to `coldChunked` under `pin`, for EVERY causal kernel. -/
theorem whole_request_pin_eq_cold (kern : ChunkKernel) (g : List Nat) (pin : Snap)
    (steps : List ChunkExec) (hFence : wholeRequestTagFence g pin steps = true) :
    runChunked kern g steps = coldChunked kern g pin (steps.map Prod.fst) := by
  unfold runChunked coldChunked
  apply foldl_chunk_eq_cold
  intro st hmem
  have hall := (List.all_eq_true.mp hFence) st hmem
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hall
  exact hall.1

private theorem foldl_probe_map (k : Nat) (g : List Nat) :
    ∀ (steps : List ChunkExec) (acc : KVBlock),
      steps.foldl (fun kv st => kv ++ [if eff st.2.1 g k then 1 else 0]) acc =
        acc ++ steps.map (fun st => if eff st.2.1 g k then 1 else 0)
  | [], acc => by simp
  | st :: rest, acc => by
    simp only [List.foldl_cons, List.map_cons, foldl_probe_map k g rest, List.append_assoc,
      List.singleton_append]

private theorem foldl_cold_probe_map (k : Nat) (g : List Nat) (pin : Snap) :
    ∀ (toks : List Nat) (acc : KVBlock),
      toks.foldl (fun kv _ => kv ++ [if eff pin g k then 1 else 0]) acc =
        acc ++ toks.map (fun _ => if eff pin g k then 1 else 0)
  | [], acc => by simp
  | _ :: rest, acc => by
    simp only [List.foldl_cons, List.map_cons, foldl_cold_probe_map k g pin rest,
      List.append_assoc, List.singleton_append]

/-- **Sharpness Theorem 1-2 (`Upper == Lower`: Whole-Request Pin Iff Exact Cold).**
    `runChunked` matches `coldChunked` under `pin` for EVERY causal chunk kernel
    IF AND ONLY IF every chunk's start snapshot agrees with `pin`'s survivor tag. -/
theorem chunked_pin_exact_iff (g : List Nat) (pin : Snap) (steps : List ChunkExec) :
    (∀ kern : ChunkKernel,
      runChunked kern g steps = coldChunked kern g pin (steps.map Prod.fst)) ↔
    (∀ st ∈ steps, snapTag st.2.1 g = snapTag pin g) := by
  constructor
  · intro hAll st hst
    unfold snapTag
    apply List.map_congr_left
    intro k _
    let probeKern : ChunkKernel := fun _ _ m => if m k then 1 else 0
    have hEq := hAll probeKern
    unfold runChunked coldChunked appendChunk at hEq
    rw [foldl_probe_map k g steps [], foldl_cold_probe_map k g pin (steps.map Prod.fst) []] at hEq
    simp only [List.nil_append, List.map_map] at hEq
    have hMemEq : ∀ (xs : List ChunkExec) (x : ChunkExec),
        xs.map (fun q => if eff q.2.1 g k then 1 else 0) =
        xs.map (fun _ => if eff pin g k then 1 else 0) →
        x ∈ xs → (if eff x.2.1 g k then (1 : Nat) else 0) = (if eff pin g k then 1 else 0) := by
      intro xs
      induction xs with
      | nil => intro _ _ hx; simp at hx
      | cons y ys ih =>
        intro x heq hx
        simp only [List.map_cons, List.cons.injEq] at heq
        cases List.mem_cons.mp hx with
        | inl e => subst e; exact heq.1
        | inr m => exact ih x heq.2 m
    have hBit := hMemEq steps st hEq hst
    cases h1 : eff st.2.1 g k <;> cases h2 : eff pin g k <;> simp_all
  · intro hTag kern
    exact foldl_chunk_eq_cold kern g pin steps [] hTag

/-- **Witness 1-A (Nontrivial realizability: unrelated enrollment churn mid-prefill).**
    Enrolling unrelated skills `3` and `7` between chunks preserves `wholeRequestTagFence`
    and yields exact Cold KV parity with zero recomputation. -/
theorem witness_part1_pin_unrelated_churn :
    let s0 : Snap := ⟨1, [1], []⟩
    let s1 : Snap := applyEdit s0 (.enroll 3)
    let s2 : Snap := applyEdit s1 (.enroll 7)
    let steps : List ChunkExec := [(2, s0, s0), (4, s1, s1), (6, s2, s2)]
    wholeRequestTagFence [1] s0 steps = true ∧
    runChunked demoChunkKernel [1] steps = coldChunked demoChunkKernel [1] s0 [2, 4, 6] ∧
    runChunked demoChunkKernel [1] steps ≠ coldChunked demoChunkKernel [1] ⟨1, [], []⟩ [2, 4, 6] := by
  decide

/-- **Witness 1-B (Nontrivial realizability: multi-skill `k!` permutation & unrelated excision).**
    Permuting `[1, 2]` to `[2, 1]` and excising unrelated skill `9` mid-prefill still
    satisfies `wholeRequestTagFence` and produces exact Cold KV. -/
theorem witness_part1_pin_multiskill_perm :
    let s0 : Snap := ⟨2, [1, 2, 9], []⟩
    let s1 : Snap := ⟨3, [2, 1], [9]⟩
    let steps : List ChunkExec := [(3, s0, s0), (5, s1, s1)]
    wholeRequestTagFence [1, 2] s0 steps = true ∧
    runChunked demoChunkKernel [1, 2] steps = coldChunked demoChunkKernel [1, 2] s0 [3, 5] ∧
    runChunked demoChunkKernel [1, 2] steps = [50, 210] := by
  decide

/-! ============================================================================
    PART 2 — Whole-Request Pin & Multi-Chunk / Preemption / Decode Linearizability
    ============================================================================ -/

/-- Fixed per-lane serving request specification. -/
structure ReqSpec where
  gates       : List Nat
  chunks      : List Nat
  decodeSteps : Nat
  deriving DecidableEq, Repr

/-- Deterministic serving codec covering causal chunked prefill, autoregressive
    decode, and unconditional `SAFETY` lane veto dominance. -/
structure ServeCodec where
  prefillStep : Nat → KVBlock → Nat → (Nat → Bool) → Nat
  decodeStep  : Nat → KVBlock → List Nat → (Nat → Bool) → Nat
  safetyVeto  : Nat → (Nat → Bool) → Bool
  refusalOut  : List Nat

/-- Cold KV computed over the first `done` chunks of `req` under snapshot `s`. -/
def coldKVPrefix (C : ServeCodec) (req : ReqSpec) (i : Nat) (s : Snap) (done : Nat) : KVBlock :=
  (req.chunks.take done).foldl (fun kv tok => kv ++ [C.prefillStep i kv tok (eff s req.gates)]) []

/-- Full Cold KV for all prefill chunks of `req` under snapshot `s`. -/
def coldKVFull (C : ServeCodec) (req : ReqSpec) (i : Nat) (s : Snap) : KVBlock :=
  req.chunks.foldl (fun kv tok => kv ++ [C.prefillStep i kv tok (eff s req.gates)]) []

/-- Cold autoregressive decode loop for `n` steps from KV `kv` under snapshot `s`. -/
def coldDecodeN (C : ServeCodec) (req : ReqSpec) (i : Nat) (s : Snap) (kv : KVBlock) :
    Nat → List Nat
  | 0 => []
  | n + 1 =>
      let prev := coldDecodeN C req i s kv n
      prev ++ [C.decodeStep i kv prev (eff s req.gates)]

/-- Pure Cold specification for lane `i` under snapshot `s`.
    Enforces unconditional `SAFETY` dominance: if `safetyVeto` fires, returns `refusalOut`. -/
def coldReply (C : ServeCodec) (req : ReqSpec) (i : Nat) (s : Snap) : List Nat :=
  if C.safetyVeto i (eff s req.gates) then C.refusalOut
  else coldDecodeN C req i s (coldKVFull C req i s) req.decodeSteps

private theorem take_succ_at {α : Type} : ∀ (xs : List α) (n : Nat) (h : n < xs.length),
    xs.take (n + 1) = xs.take n ++ [xs[n]]
  | [], _, h => by simp at h
  | _ :: _, 0, _ => rfl
  | x :: xs, n + 1, h => by
    simp only [List.take_succ_cons, List.getElem_cons_succ, List.cons_append]
    exact congrArg (x :: ·) (take_succ_at xs n (Nat.lt_of_succ_lt_succ h))

/-- **Lemma 2-1 (Incremental Chunk Step Matches `coldKVPrefix`).** -/
theorem coldKVPrefix_step (C : ServeCodec) (req : ReqSpec) (i : Nat) (s : Snap) (done : Nat)
    (h : done < req.chunks.length) :
    coldKVPrefix C req i s done ++ [C.prefillStep i (coldKVPrefix C req i s done) req.chunks[done] (eff s req.gates)] =
      coldKVPrefix C req i s (done + 1) := by
  unfold coldKVPrefix
  rw [take_succ_at req.chunks done h, List.foldl_append, List.foldl_cons, List.foldl_nil]

/-- **Theorem 2-1 (Equal Survivor Tags Yield Identical Cold Replies).** -/
theorem coldReply_eq_of_snapTag (C : ServeCodec) (req : ReqSpec) (i : Nat) (s1 s2 : Snap)
    (h : snapTag s1 req.gates = snapTag s2 req.gates) :
    coldReply C req i s1 = coldReply C req i s2 := by
  have heff : eff s1 req.gates = eff s2 req.gates := eff_eq_of_snapTag s1 s2 req.gates h
  have hkv : coldKVFull C req i s1 = coldKVFull C req i s2 := by
    unfold coldKVFull; rw [heff]
  have hdec : ∀ n kv, coldDecodeN C req i s1 kv n = coldDecodeN C req i s2 kv n := by
    intro n kv
    induction n with
    | zero => rfl
    | succ n ih => simp only [coldDecodeN, ih, heff]
  unfold coldReply
  rw [heff, hkv, hdec]

/-- **Theorem 2-2 (`k!` Enrollment-Order Invariance of Full Serving Replies).** -/
theorem coldReply_perm_invariant (C : ServeCodec) (req : ReqSpec) (i : Nat) (s1 s2 : Snap)
    (hLive : s1.live.Perm s2.live) (hDead : s1.dead.Perm s2.dead) :
    coldReply C req i s1 = coldReply C req i s2 :=
  coldReply_eq_of_snapTag C req i s1 s2 (snapTag_perm_invariant s1 s2 req.gates hLive hDead).1

/-- Per-lane execution stage for whole-request pinned serving (including preemption
    swap-out / swap-in and multi-step decode). -/
inductive LaneStage where
  | idle
  | prefilling (pin : Snap) (done : Nat) (kv : KVBlock)
  | swappedOut (pin : Snap) (done : Nat) (kv : KVBlock)
  | decoding   (pin : Snap) (kv : KVBlock) (dec : Nat) (out : List Nat)
  | ready      (pin : Snap) (out : List Nat)
  deriving DecidableEq, Repr

/-- Serving lane actions. -/
inductive LaneAct where
  | openReq
  | prefillChunk
  | swapOut
  | swapIn
  | decodeStep
  | finalize
  | commit
  deriving DecidableEq, Repr

/-- Interleaved concurrent serving commands. -/
inductive ServeCmd where
  | lane (i : Nat) (act : LaneAct)
  | edit (writer : Nat) (e : Edit)
  deriving DecidableEq, Repr

/-- Concurrent serving machine state. -/
structure ServeMachine where
  root : Snap
  slot : Nat → LaneStage

/-- Initial quiescent machine state at snapshot `s`. -/
def startMachine (s : Snap) : ServeMachine := ⟨s, fun _ => .idle⟩

/-- Release gate signature: compares pinned snapshot and current snapshot for `gates`. -/
abbrev ReleaseGate := Snap → Snap → List Nat → Bool

/-- Whole-request survivor-tag release gate (exact & `k!`-order invariant). -/
def survivorTagGate : ReleaseGate := fun pin now g =>
  decide (snapTag pin g = snapTag now g)

/-- Local lane transition: every prefill chunk, preemption swap-in, decode step,
    and finalize executes strictly against the request-scoped admission pin `pin`.
    `swapIn` additionally checks `gate` fail-closed against `now` so stale swapped-out
    KV blocks are aborted immediately on swap-in. -/
def laneStep (C : ServeCodec) (gate : ReleaseGate) (req : ReqSpec) (now : Snap) (i : Nat) :
    LaneStage → LaneAct → LaneStage
  | _, .openReq => .prefilling now 0 []
  | .prefilling pin done kv, .prefillChunk =>
      if h : done < req.chunks.length then
        let tok := req.chunks[done]
        let kv' := kv ++ [C.prefillStep i kv tok (eff pin req.gates)]
        if done + 1 = req.chunks.length then .decoding pin kv' 0 []
        else .prefilling pin (done + 1) kv'
      else .idle
  | .prefilling pin done kv, .swapOut => .swappedOut pin done kv
  | .swappedOut pin done kv, .swapIn =>
      if gate pin now req.gates then .prefilling pin done kv else .idle
  | .prefilling pin done kv, .decodeStep =>
      if done = req.chunks.length then
        if 0 < req.decodeSteps then
          let t := C.decodeStep i kv [] (eff pin req.gates)
          .decoding pin kv 1 [t]
        else .decoding pin kv 0 []
      else .idle
  | .decoding pin kv dec out, .decodeStep =>
      if dec < req.decodeSteps then
        let t := C.decodeStep i kv out (eff pin req.gates)
        .decoding pin kv (dec + 1) (out ++ [t])
      else .idle
  | .decoding pin kv dec out, .finalize =>
      if dec = req.decodeSteps then
        let finalOut := if C.safetyVeto i (eff pin req.gates) then C.refusalOut else out
        .ready pin finalOut
      else .idle
  | .prefilling pin done kv, .finalize =>
      if done = req.chunks.length ∧ req.decodeSteps = 0 then
        let finalOut := if C.safetyVeto i (eff pin req.gates) then C.refusalOut else []
        .ready pin finalOut
      else .idle
  | _, .commit => .idle
  | _, _ => .idle

/-- Global machine transition. -/
def serveMove (C : ServeCodec) (gate : ReleaseGate) (reqs : Nat → ReqSpec)
    (m : ServeMachine) : ServeCmd → ServeMachine
  | .edit _ e => ⟨applyEdit m.root e, m.slot⟩
  | .lane i act =>
      ⟨m.root, fun j => if j = i then laneStep C gate (reqs i) m.root i (m.slot i) act else m.slot j⟩

/-- Execute a command trace on the serving machine. -/
def serveRun (C : ServeCodec) (gate : ReleaseGate) (reqs : Nat → ReqSpec)
    (m : ServeMachine) (xs : List ServeCmd) : ServeMachine :=
  xs.foldl (serveMove C gate reqs) m

/-- Externally visible publication events. -/
inductive ServeEvent where
  | edited    (writer epoch : Nat) (e : Edit)
  | committed (lane epoch : Nat) (out : List Nat)
  deriving DecidableEq, Repr

/-- Atomic observation & release fence: a reply is emitted at `.commit` iff
    the lane is `.ready pin out` AND `gate pin m.root (reqs i).gates = true`. -/
def serveEmit (gate : ReleaseGate) (reqs : Nat → ReqSpec) (m : ServeMachine) :
    ServeCmd → List ServeEvent
  | .edit w e => [.edited w (m.root.epoch + 1) e]
  | .lane i .commit =>
      match m.slot i with
      | .ready pin out =>
          if gate pin m.root (reqs i).gates then [.committed i m.root.epoch out] else []
      | _ => []
  | _ => []

/-- Concrete observable trace produced by the concurrent serving machine. -/
def serveTrace (C : ServeCodec) (gate : ReleaseGate) (reqs : Nat → ReqSpec)
    (m : ServeMachine) : List ServeCmd → List ServeEvent
  | [] => []
  | x :: xs => serveEmit gate reqs m x ++ serveTrace C gate reqs (serveMove C gate reqs m x) xs

/-! ### Codec-Independent Schedule Projection & Sequential Cold Specification -/

/-- Schedule-level lane monitor: tracks only the pinned snapshot and progress counts,
    NEVER inspecting `ServeCodec C`, KV blocks, or token values. -/
inductive MonStage where
  | idle
  | prefilling (pin : Snap) (done : Nat)
  | swappedOut (pin : Snap) (done : Nat)
  | decoding   (pin : Snap) (dec : Nat)
  | ready      (pin : Snap)
  deriving DecidableEq, Repr

abbrev Monitor := Nat → MonStage
def blankMon : Monitor := fun _ => .idle

def monStep (gate : ReleaseGate) (req : ReqSpec) (now : Snap) :
    MonStage → LaneAct → MonStage
  | _, .openReq => .prefilling now 0
  | .prefilling pin done, .prefillChunk =>
      if done < req.chunks.length then
        if done + 1 = req.chunks.length then .decoding pin 0
        else .prefilling pin (done + 1)
      else .idle
  | .prefilling pin done, .swapOut => .swappedOut pin done
  | .swappedOut pin done, .swapIn =>
      if gate pin now req.gates then .prefilling pin done else .idle
  | .prefilling pin done, .decodeStep =>
      if done = req.chunks.length then
        if 0 < req.decodeSteps then .decoding pin 1 else .decoding pin 0
      else .idle
  | .decoding pin dec, .decodeStep =>
      if dec < req.decodeSteps then .decoding pin (dec + 1) else .idle
  | .decoding pin dec, .finalize =>
      if dec = req.decodeSteps then .ready pin else .idle
  | .prefilling pin done, .finalize =>
      if done = req.chunks.length ∧ req.decodeSteps = 0 then .ready pin else .idle
  | _, .commit => .idle
  | _, _ => .idle

def monAdvance (gate : ReleaseGate) (reqs : Nat → ReqSpec) (now : Snap)
    (mon : Monitor) : ServeCmd → Monitor
  | .edit _ _ => mon
  | .lane i act => fun j => if j = i then monStep gate (reqs i) now (mon i) act else mon j

/-- Sequential atomic operations for the Cold reference specification. -/
inductive SerialOp where
  | write (writer : Nat) (e : Edit)
  | read  (lane : Nat)
  deriving DecidableEq, Repr

def selectOp (gate : ReleaseGate) (reqs : Nat → ReqSpec) (now : Snap) (mon : Monitor) :
    ServeCmd → List SerialOp
  | .edit w e => [.write w e]
  | .lane i .commit =>
      match mon i with
      | .ready pin => if gate pin now (reqs i).gates then [.read i] else []
      | _ => []
  | _ => []

/-- Project an interleaved concurrent schedule into a sequential `List SerialOp`
    without inspecting `ServeCodec` or any computed KV/token values. -/
def projectOps (gate : ReleaseGate) (reqs : Nat → ReqSpec) :
    Snap → Monitor → List ServeCmd → List SerialOp
  | _, _, [] => []
  | s, mon, x :: xs =>
      let nextSnap := match x with | .edit _ e => applyEdit s e | .lane _ _ => s
      selectOp gate reqs s mon x ++
        projectOps gate reqs nextSnap (monAdvance gate reqs s mon x) xs

/-- Sequential Cold execution: every `.read i` recomputes a fresh `coldReply` from scratch
    against the current snapshot `s`. -/
def serialCold (C : ServeCodec) (reqs : Nat → ReqSpec) :
    Snap → List SerialOp → List ServeEvent
  | _, [] => []
  | s, .write w e :: rest =>
      .edited w (s.epoch + 1) e :: serialCold C reqs (applyEdit s e) rest
  | s, .read i :: rest =>
      .committed i s.epoch (coldReply C (reqs i) i s) :: serialCold C reqs s rest

/-- Exact data-tracking invariant coupling concrete lane stages to codec-free monitors. -/
inductive LaneExact (C : ServeCodec) (req : ReqSpec) (i : Nat) :
    LaneStage → MonStage → Prop where
  | idle : LaneExact C req i .idle .idle
  | prefilling (pin : Snap) (done : Nat) (hle : done ≤ req.chunks.length) :
      LaneExact C req i (.prefilling pin done (coldKVPrefix C req i pin done))
        (.prefilling pin done)
  | swappedOut (pin : Snap) (done : Nat) (hle : done ≤ req.chunks.length) :
      LaneExact C req i (.swappedOut pin done (coldKVPrefix C req i pin done))
        (.swappedOut pin done)
  | decoding (pin : Snap) (dec : Nat) (hle : dec ≤ req.decodeSteps) :
      LaneExact C req i
        (.decoding pin (coldKVFull C req i pin) dec
          (coldDecodeN C req i pin (coldKVFull C req i pin) dec))
        (.decoding pin dec)
  | ready (pin : Snap) :
      LaneExact C req i (.ready pin (coldReply C req i pin)) (.ready pin)

def MachineSync (C : ServeCodec) (reqs : Nat → ReqSpec)
    (m : ServeMachine) (mon : Monitor) : Prop :=
  ∀ i, LaneExact C (reqs i) i (m.slot i) (mon i)

/-- **Lemma 2-2 (Every Lane Step Preserves `LaneExact`).** -/
theorem lane_step_exact (C : ServeCodec) (gate : ReleaseGate) (req : ReqSpec)
    (now : Snap) (i : Nat) (st : LaneStage) (ms : MonStage)
    (h : LaneExact C req i st ms) (act : LaneAct) :
    LaneExact C req i (laneStep C gate req now i st act) (monStep gate req now ms act) := by
  cases h with
  | idle =>
    cases act <;> simp only [laneStep, monStep]
    · exact LaneExact.prefilling now 0 (Nat.zero_le _)
    all_goals exact LaneExact.idle
  | prefilling pin done hle =>
    cases act <;> simp only [laneStep, monStep]
    · exact LaneExact.prefilling now 0 (Nat.zero_le _)
    · by_cases hlt : done < req.chunks.length
      · simp only [hlt, dite_true, ite_true]
        rw [coldKVPrefix_step C req i pin done hlt]
        by_cases hlast : done + 1 = req.chunks.length
        · simp only [hlast, ite_true]
          have hfull : coldKVPrefix C req i pin req.chunks.length = coldKVFull C req i pin := by
            simp [coldKVPrefix, coldKVFull]
          rw [hfull]
          exact LaneExact.decoding pin 0 (Nat.zero_le _)
        · simp only [hlast, ite_false]
          exact LaneExact.prefilling pin (done + 1) (Nat.succ_le_of_lt hlt)
      · simp only [hlt, dite_false, ite_false]
        exact LaneExact.idle
    · exact LaneExact.swappedOut pin done hle
    · exact LaneExact.idle
    · by_cases heq : done = req.chunks.length
      · subst heq
        simp only [ite_true]
        have hfull : coldKVPrefix C req i pin req.chunks.length = coldKVFull C req i pin := by
          simp [coldKVPrefix, coldKVFull]
        rw [hfull]
        by_cases hd : 0 < req.decodeSteps
        · simp only [hd, ite_true]
          exact LaneExact.decoding pin 1 (Nat.succ_le_of_lt hd)
        · simp only [hd, ite_false]
          exact LaneExact.decoding pin 0 (Nat.zero_le _)
      · simp only [heq, ite_false]
        exact LaneExact.idle
    · by_cases hfin : done = req.chunks.length ∧ req.decodeSteps = 0
      · simp only [hfin]
        have hrep : (if C.safetyVeto i (eff pin req.gates) then C.refusalOut else []) =
            coldReply C req i pin := by
          unfold coldReply
          rw [hfin.2]
          rfl
        rw [hrep]
        exact LaneExact.ready pin
      · simp only [hfin, ite_false]
        exact LaneExact.idle
    · exact LaneExact.idle
  | swappedOut pin done hle =>
    cases act <;> simp only [laneStep, monStep]
    · exact LaneExact.prefilling now 0 (Nat.zero_le _)
    · exact LaneExact.idle
    · exact LaneExact.idle
    · by_cases hg : gate pin now req.gates = true
      · simp only [hg, ite_true]
        exact LaneExact.prefilling pin done hle
      · simp only [hg]
        exact LaneExact.idle
    · exact LaneExact.idle
    · exact LaneExact.idle
    · exact LaneExact.idle
  | decoding pin dec hle =>
    cases act <;> simp only [laneStep, monStep]
    · exact LaneExact.prefilling now 0 (Nat.zero_le _)
    · exact LaneExact.idle
    · exact LaneExact.idle
    · exact LaneExact.idle
    · by_cases hlt : dec < req.decodeSteps
      · simp only [hlt, ite_true]
        exact LaneExact.decoding pin (dec + 1) (Nat.succ_le_of_lt hlt)
      · simp only [hlt, ite_false]
        exact LaneExact.idle
    · by_cases heq : dec = req.decodeSteps
      · subst heq
        simp only [ite_true]
        exact LaneExact.ready pin
      · simp only [heq, ite_false]
        exact LaneExact.idle
    · exact LaneExact.idle
  | ready pin =>
    cases act <;> simp only [laneStep, monStep]
    · exact LaneExact.prefilling now 0 (Nat.zero_le _)
    all_goals exact LaneExact.idle

/-- **Lemma 2-3 (Global Machine Transition Preserves `MachineSync`).** -/
theorem serveMove_sync (C : ServeCodec) (gate : ReleaseGate) (reqs : Nat → ReqSpec)
    (m : ServeMachine) (mon : Monitor) (h : MachineSync C reqs m mon) (x : ServeCmd) :
    MachineSync C reqs (serveMove C gate reqs m x) (monAdvance gate reqs m.root mon x) := by
  intro j
  cases x with
  | edit w e => exact h j
  | lane i act =>
    by_cases hji : j = i
    · subst j
      simpa only [serveMove, monAdvance, ite_true] using
        lane_step_exact C gate (reqs i) m.root i (m.slot i) (mon i) (h i) act
    · simpa only [serveMove, monAdvance, ite_eq_right hji] using h j

private theorem serveEmit_serial_step (C : ServeCodec) (reqs : Nat → ReqSpec)
    (m : ServeMachine) (mon : Monitor) (h : MachineSync C reqs m mon)
    (x : ServeCmd) (rest : List SerialOp) :
    serveEmit survivorTagGate reqs m x ++ serialCold C reqs (serveMove C survivorTagGate reqs m x).root rest =
      serialCold C reqs m.root (selectOp survivorTagGate reqs m.root mon x ++ rest) := by
  cases x with
  | edit w e => rfl
  | lane i act =>
    cases act with
    | commit =>
      have hi := h i
      generalize hst : m.slot i = st at hi
      generalize hms : mon i = ms at hi
      cases hi with
      | ready pin =>
        simp only [serveEmit, selectOp, serveMove, hst, hms]
        by_cases hg : survivorTagGate pin m.root (reqs i).gates = true
        · have htag : snapTag pin (reqs i).gates = snapTag m.root (reqs i).gates :=
            of_decide_eq_true hg
          have hcold := coldReply_eq_of_snapTag C (reqs i) i pin m.root htag
          simp [hg, serialCold, hcold]
        · simp [hg]
      | _ => simp [serveEmit, selectOp, serveMove, hst, hms]
    | _ => rfl

/-- **Fix Theorem 2-1 (`chunked_trace_linearizable` — Whole-Request Pin Linearizability).**
    Binding all prefill chunks, preemption swap-out/swap-in, and multi-step decode
    to one request-scoped admission pin with `survivorTagGate` makes EVERY observable
    interleaved trace equal to a fresh sequential Cold execution `serialCold`. -/
theorem chunked_trace_linearizable (C : ServeCodec) (reqs : Nat → ReqSpec)
    (s0 : Snap) (xs : List ServeCmd) :
    serveTrace C survivorTagGate reqs (startMachine s0) xs =
      serialCold C reqs s0 (projectOps survivorTagGate reqs s0 blankMon xs) := by
  have lift : ∀ (ys : List ServeCmd) (m : ServeMachine) (mon : Monitor),
      MachineSync C reqs m mon →
      serveTrace C survivorTagGate reqs m ys =
        serialCold C reqs m.root (projectOps survivorTagGate reqs m.root mon ys) := by
    intro ys
    induction ys with
    | nil => intro _ _ _; rfl
    | cons x rest ih =>
      intro m mon hSync
      simp only [serveTrace, projectOps]
      have hNextRoot :
          (match x with | .edit _ e => applyEdit m.root e | .lane _ _ => m.root) =
            (serveMove C survivorTagGate reqs m x).root := by
        cases x <;> rfl
      rw [hNextRoot, ih _ _ (serveMove_sync C survivorTagGate reqs m mon hSync x)]
      exact serveEmit_serial_step C reqs m mon hSync x _
  exact lift xs (startMachine s0) blankMon (fun _ => LaneExact.idle)

/-- **Corollary 2-1 (Exact `Hot == Cold` & Unconditional `SAFETY` Dominance at Commit).**
    Every committed reply emitted at `.commit` equals `coldReply` at the commit-point
    snapshot, AND unconditionally returns `C.refusalOut` whenever `SAFETY` vetoes. -/
theorem committed_reply_eq_cold_and_safety (C : ServeCodec) (reqs : Nat → ReqSpec)
    (s0 : Snap) (xs : List ServeCmd) (i ep : Nat) (out : List Nat)
    (hEmit : serveEmit survivorTagGate reqs
      (serveRun C survivorTagGate reqs (startMachine s0) xs) (.lane i .commit) =
        [.committed i ep out]) :
    let now := (serveRun C survivorTagGate reqs (startMachine s0) xs).root
    ep = now.epoch ∧
    out = coldReply C (reqs i) i now ∧
    (C.safetyVeto i (eff now (reqs i).gates) = true → out = C.refusalOut) := by
  have hSync : MachineSync C reqs
      (serveRun C survivorTagGate reqs (startMachine s0) xs)
      (xs.foldl (fun p x => (match x with | .edit _ e => applyEdit p.1 e | .lane _ _ => p.1,
                             monAdvance survivorTagGate reqs p.1 p.2 x)) (s0, blankMon)).2 := by
    have lift : ∀ (ys : List ServeCmd) (m : ServeMachine) (mon : Monitor),
        MachineSync C reqs m mon →
        MachineSync C reqs (serveRun C survivorTagGate reqs m ys)
          (ys.foldl (fun p x => (match x with | .edit _ e => applyEdit p.1 e | .lane _ _ => p.1,
                                 monAdvance survivorTagGate reqs p.1 p.2 x)) (m.root, mon)).2 := by
      intro ys
      induction ys with
      | nil => intro _ _ h; exact h
      | cons x rest ih =>
        intro m mon h
        simp only [serveRun, List.foldl_cons]
        have hRoot : (match x with | .edit _ e => applyEdit m.root e | .lane _ _ => m.root) =
            (serveMove C survivorTagGate reqs m x).root := by cases x <;> rfl
        rw [hRoot]
        exact ih _ _ (serveMove_sync C survivorTagGate reqs m mon h x)
    exact lift xs (startMachine s0) blankMon (fun _ => LaneExact.idle)
  dsimp only
  generalize hm : serveRun C survivorTagGate reqs (startMachine s0) xs = m at hSync hEmit ⊢
  have hi := hSync i
  generalize hst : m.slot i = st at hi
  generalize hms :
      (xs.foldl (fun p x => (match x with | .edit _ e => applyEdit p.1 e | .lane _ _ => p.1,
                             monAdvance survivorTagGate reqs p.1 p.2 x)) (s0, blankMon)).2 i = ms at hi
  simp only [serveEmit, hst] at hEmit
  cases hi with
  | ready pin =>
    simp only at hEmit
    by_cases hg : survivorTagGate pin m.root (reqs i).gates = true
    · simp only [hg, ite_true, List.cons.injEq, ServeEvent.committed.injEq, and_true] at hEmit
      have hcold := coldReply_eq_of_snapTag C (reqs i) i pin m.root (of_decide_eq_true hg)
      refine ⟨hEmit.2.1.symm, hEmit.2.2.symm.trans hcold, ?_⟩
      intro hveto
      rw [hEmit.2.2.symm, hcold]
      simp [coldReply, hveto]
    · simp [hg] at hEmit
  | _ => simp at hEmit

/-- **Sharpness Theorem 2-2 (`Upper == Lower`: Exact Release-Gate Characterization).**
    A release gate `gate` accepts every exact non-conflicting pinned reply AND rejects
    every stale reply for EVERY codec `C` iff `gate pin now g = survivorTagGate pin now g`. -/
theorem whole_pin_gate_iff (pin now : Snap) (g : List Nat) (accept : Bool) :
    ((accept = true → ∀ C req i, req.gates = g → coldReply C req i pin = coldReply C req i now) ∧
     ((∀ C req i, req.gates = g → coldReply C req i pin = coldReply C req i now) → accept = true))
    ↔ accept = survivorTagGate pin now g := by
  have hAllCold :
      (∀ C req i, req.gates = g → coldReply C req i pin = coldReply C req i now) ↔
      snapTag pin g = snapTag now g := by
    constructor
    · intro h
      unfold snapTag
      apply List.map_congr_left
      intro k _
      let probeCodec : ServeCodec :=
        ⟨fun _ _ _ _ => 0, fun _ _ _ m => if m k then 1 else 0, fun _ _ => false, [999]⟩
      let probeReq : ReqSpec := ⟨g, [], 1⟩
      have heq := h probeCodec probeReq 0 rfl
      simp only [coldReply, coldDecodeN, probeCodec, probeReq,
        Bool.false_eq_true, ite_false, List.nil_append, List.cons.injEq, and_true] at heq
      cases h1 : eff pin g k <;> cases h2 : eff now g k <;> simp_all
    · intro hTag C req i hg
      subst hg
      exact coldReply_eq_of_snapTag C req i pin now hTag
  unfold survivorTagGate
  cases accept <;> cases hd : decide (snapTag pin g = snapTag now g)
  · constructor
    · intro _; rfl
    · intro _
      exact ⟨fun h => Bool.noConfusion h,
        fun hC => Bool.noConfusion (hd.symm.trans (decide_eq_true (hAllCold.mp hC)))⟩
  · constructor
    · intro h
      exact False.elim (Bool.noConfusion (h.2 (hAllCold.mpr (of_decide_eq_true hd))))
    · intro h; exact Bool.noConfusion h
  · constructor
    · intro h
      exact Bool.noConfusion (hd.symm.trans (decide_eq_true (hAllCold.mp (h.1 rfl))))
    · intro h; exact Bool.noConfusion h
  · constructor
    · intro _; rfl
    · intro _
      exact ⟨fun _ => hAllCold.mpr (of_decide_eq_true hd), fun _ => rfl⟩

/-- Concrete serving codec with SAFETY veto on skill `99`. -/
def demoCodec : ServeCodec where
  prefillStep _ kv tok m := kv.sum * 2 + tok + (if m 1 then 10 else 0) + (if m 2 then 20 else 0)
  decodeStep _ kv out m := kv.sum + out.sum + (if m 1 then 7 else 0) + (if m 2 then 13 else 0) + 1
  safetyVeto _ m := m 99
  refusalOut := [0, 0]

def demoReqs : Nat → ReqSpec
  | 0 => ⟨[1, 99], [2, 4], 2⟩
  | _ => ⟨[1, 2, 99], [3, 5], 1⟩

/-- Naive always-accept gate modeling preemption swap-in without pin validation. -/
def naiveNoFenceGate : ReleaseGate := fun _ _ _ => true

/-- Preemption trace: lane 0 prefills chunk 0, swaps out to host RAM, skill `1` is
    excised while swapped out, lane 0 swaps back in, finishes chunk 1 + decode + commit. -/
def preemptExciseTrace : List ServeCmd :=
  [ .lane 0 .openReq
  , .lane 0 .prefillChunk
  , .lane 0 .swapOut
  , .edit 1 (.excise 1)
  , .lane 0 .swapIn
  , .lane 0 .prefillChunk
  , .lane 0 .decodeStep
  , .lane 0 .decodeStep
  , .lane 0 .finalize
  , .lane 0 .commit
  ]

/-- **Obstruction Countermodel 2-1 (`preempt_swapin_stale_obstruction`).**
    Without whole-request survivor-tag re-validation on swap-in & commit, a preempted
    request resumes with stale KV from before the excision and commits a reply that
    diverges from `Cold(post-excision)`. `survivorTagGate` rejects the stale swap-in. -/
theorem preempt_swapin_stale_obstruction :
    let s0 : Snap := ⟨1, [1], []⟩
    let s1 : Snap := applyEdit s0 (.excise 1)
    serveTrace demoCodec naiveNoFenceGate demoReqs (startMachine s0) preemptExciseTrace =
      [.edited 1 2 (.excise 1), .committed 0 2 (coldReply demoCodec (demoReqs 0) 0 s0)] ∧
    coldReply demoCodec (demoReqs 0) 0 s0 ≠ coldReply demoCodec (demoReqs 0) 0 s1 ∧
    serveTrace demoCodec survivorTagGate demoReqs (startMachine s0) preemptExciseTrace =
      [.edited 1 2 (.excise 1)] := by
  decide

/-- **Witness 2-A (Nontrivial realizability: preemption + excision + clean retry linearizes).**
    Lane 0 aborts cleanly on mid-preemption excision, retries under the post-excision
    survivor snapshot, and commits bit-identically to fresh `serialCold`. -/
theorem witness_part2_linearizable_preempt_and_excise :
    let s0 : Snap := ⟨1, [1], []⟩
    let retry : List ServeCmd :=
      preemptExciseTrace ++
      [ .lane 0 .openReq, .lane 0 .prefillChunk, .lane 0 .prefillChunk
      , .lane 0 .decodeStep, .lane 0 .decodeStep, .lane 0 .finalize, .lane 0 .commit ]
    let s1 : Snap := applyEdit s0 (.excise 1)
    serveTrace demoCodec survivorTagGate demoReqs (startMachine s0) retry =
      serialCold demoCodec demoReqs s0 (projectOps survivorTagGate demoReqs s0 blankMon retry) ∧
    serveTrace demoCodec survivorTagGate demoReqs (startMachine s0) retry =
      [.edited 1 2 (.excise 1), .committed 0 2 (coldReply demoCodec (demoReqs 0) 0 s1)] := by
  decide

/-- **Witness 2-B (Nontrivial realizability: unrelated churn survives swap-in & SAFETY dominates).**
    Enrolling unrelated skill `7` while lane 0 is swapped out STILL commits cleanly
    without aborting; then enrolling `SAFETY` skill `99` forces refusal `[0, 0]`. -/
theorem witness_part2_linearizable_unrelated_churn_and_safety :
    let s0 : Snap := ⟨1, [1], []⟩
    let traceChurn : List ServeCmd :=
      [ .lane 0 .openReq, .lane 0 .prefillChunk, .lane 0 .swapOut
      , .edit 1 (.enroll 7)
      , .lane 0 .swapIn, .lane 0 .prefillChunk
      , .lane 0 .decodeStep, .lane 0 .decodeStep, .lane 0 .finalize, .lane 0 .commit
      , .edit 2 (.enroll 99)
      , .lane 1 .openReq, .lane 1 .prefillChunk, .lane 1 .prefillChunk
      , .lane 1 .decodeStep, .lane 1 .finalize, .lane 1 .commit ]
    let s1 : Snap := applyEdit s0 (.enroll 7)
    serveTrace demoCodec survivorTagGate demoReqs (startMachine s0) traceChurn =
      serialCold demoCodec demoReqs s0 (projectOps survivorTagGate demoReqs s0 blankMon traceChurn) ∧
    serveTrace demoCodec survivorTagGate demoReqs (startMachine s0) traceChurn =
      [ .edited 1 2 (.enroll 7)
      , .committed 0 2 (coldReply demoCodec (demoReqs 0) 0 s1)
      , .edited 2 3 (.enroll 99)
      , .committed 1 3 [0, 0] ] := by
  decide

/-! ============================================================================
    PART 3 — Physical Page Leases (RDMA) & Sealed-Block CoW (Partial Beam Forks)
    ============================================================================ -/

/-- Physical KV page memory mapping physical page ID `pid` to stored token entries. -/
abbrev PhysMem := Nat → List Nat

/-- Overwrite physical page `pid` with `val`. -/
def writePage (mem : PhysMem) (pid : Nat) (val : List Nat) : PhysMem :=
  fun p => if p = pid then val else mem p

/-! ### Part 3A — Disjoint Physical Page Leases Against Delayed RDMA Writes -/

/-- A physical page lease held by an owner or async RDMA writer over `[acquireT, retireT]`. -/
structure PageLease where
  holder   : Nat
  pid      : Nat
  acquireT : Nat
  retireT  : Nat
  deriving DecidableEq, Repr

/-- An asynchronous RDMA write landing on physical page `pid` at time `landT`. -/
structure RDMAWrite where
  writer  : Nat
  pid     : Nat
  payload : List Nat
  landT   : Nat
  deriving DecidableEq, Repr

/-- Two physical leases are disjoint iff they use distinct physical pages OR their
    time intervals do not overlap (prior lease retires strictly before next acquires). -/
def LeasesDisjoint (a b : PageLease) : Prop :=
  a.pid ≠ b.pid ∨ a.retireT < b.acquireT ∨ b.retireT < a.acquireT

/-- Every RDMA write emitted by a writer with lease `L` lands within `[L.acquireT, L.retireT]`. -/
def WriteWithinLease (w : RDMAWrite) (L : PageLease) : Prop :=
  w.writer = L.holder ∧ w.pid = L.pid ∧ L.acquireT ≤ w.landT ∧ w.landT ≤ L.retireT

/-- Apply all RDMA writes whose arrival time falls in `[startT, endT]` to `mem`. -/
def applyWindowWrites (startT endT : Nat) (mem : PhysMem) : List RDMAWrite → PhysMem
  | [] => mem
  | w :: ws =>
      let mem' := if startT ≤ w.landT ∧ w.landT ≤ endT then writePage mem w.pid w.payload else mem
      applyWindowWrites startT endT mem' ws

/-- **Obstruction Countermodel 3A-1 (`delayed_rdma_write_corrupts_recycled_page`).**
    Writer 1 transfers KV to physical page `7` (delayed RDMA arrival `landT = 12`).
    The allocator prematurely recycles page `7` to tenant 2 at `acquireT = 10` (before
    writer 1 retires at `retireT = 14`). When the delayed write lands at `t = 12`,
    it overwrites tenant 2's clean KV `[100, 101]` with stale `[999, 999]`. -/
theorem delayed_rdma_write_corrupts_recycled_page :
    let wLease : PageLease := ⟨1, 7, 5, 14⟩
    let oLease : PageLease := ⟨2, 7, 10, 20⟩
    let delayed : RDMAWrite := ⟨1, 7, [999, 999], 12⟩
    let memAtAlloc : PhysMem := writePage (fun _ => []) 7 [100, 101]
    WriteWithinLease delayed wLease ∧
    ¬ LeasesDisjoint wLease oLease ∧
    applyWindowWrites oLease.acquireT oLease.retireT memAtAlloc [delayed] 7 = [999, 999] ∧
    applyWindowWrites oLease.acquireT oLease.retireT memAtAlloc [delayed] 7 ≠ [100, 101] := by
  refine ⟨⟨rfl, rfl, by decide, by decide⟩, ?_, by decide, by decide⟩
  rintro (h | h | h) <;> simp_all

/-- **Fix Theorem 3A-1 (`physical_lease_isolated_writes`).**
    If every foreign delayed RDMA write in `ws` belongs to a lease that is disjoint
    from `owner`'s physical page lease (either different page ID or retired strictly
    before `owner.acquireT` / acquired strictly after `owner.retireT`), then NO
    write landing during `owner`'s active window `[owner.acquireT, owner.retireT]`
    can modify `owner.pid`: page memory stays identically isolated. -/
theorem physical_lease_isolated_writes (owner : PageLease) (mem : PhysMem)
    (ws : List RDMAWrite)
    (hIso : ∀ w ∈ ws, ∃ L : PageLease, WriteWithinLease w L ∧ LeasesDisjoint L owner) :
    applyWindowWrites owner.acquireT owner.retireT mem ws owner.pid = mem owner.pid := by
  induction ws generalizing mem with
  | nil => rfl
  | cons w rest ih =>
    have hRest : ∀ w' ∈ rest, ∃ L : PageLease, WriteWithinLease w' L ∧ LeasesDisjoint L owner :=
      fun w' hw' => hIso w' (by simp [hw'])
    obtain ⟨L, ⟨_, hPid, hLo, hHi⟩, hDisj⟩ := hIso w (by simp)
    simp only [applyWindowWrites]
    rw [ih _ hRest]
    by_cases hWin : owner.acquireT ≤ w.landT ∧ w.landT ≤ owner.retireT
    · simp only [hWin, and_self, ite_true, writePage]
      have hNePid : owner.pid ≠ w.pid := by
        rcases hDisj with hNe | hBefore | hAfter
        · intro heq; exact hNe (hPid.symm.trans heq.symm)
        · omega
        · omega
      simp [hNePid]
    · simp [hWin]

/-- **Sharpness Theorem 3A-2 (`Upper == Lower`: Page Lease Isolation Iff No Overlapping Write).**
    A batch of delayed RDMA writes preserves an owner's physical page for EVERY
    initial memory `mem` iff no write in `ws` targets `owner.pid` inside
    `[owner.acquireT, owner.retireT]`. -/
theorem physical_lease_isolation_iff (owner : PageLease) (ws : List RDMAWrite) :
    (∀ (mem : PhysMem) (v : List Nat),
      applyWindowWrites owner.acquireT owner.retireT (writePage mem owner.pid v) ws owner.pid = v) ↔
    (∀ w ∈ ws, w.pid ≠ owner.pid ∨ w.landT < owner.acquireT ∨ owner.retireT < w.landT) := by
  constructor
  · intro hAll w hw
    by_cases hp : w.pid = owner.pid
    · by_cases h1 : w.landT < owner.acquireT
      · exact Or.inr (Or.inl h1)
      · by_cases h2 : owner.retireT < w.landT
        · exact Or.inr (Or.inr h2)
        · exfalso
          have hHit : w.pid = owner.pid ∧ owner.acquireT ≤ w.landT ∧ w.landT ≤ owner.retireT :=
            ⟨hp, by omega, by omega⟩
          let maxLen := (ws.map (fun x => x.payload.length)).foldl max 0
          let v : List Nat := List.replicate (maxLen + 1) 42
          have hBound : ∀ (xs : List RDMAWrite) (m : PhysMem),
              (∀ x ∈ xs, x.payload.length ≤ maxLen) →
              (∃ x ∈ xs, x.pid = owner.pid ∧ owner.acquireT ≤ x.landT ∧ x.landT ≤ owner.retireT) →
              (applyWindowWrites owner.acquireT owner.retireT m xs owner.pid).length ≤ maxLen := by
            intro xs
            induction xs with
            | nil => intro _ _ ⟨_, hx, _⟩; simp at hx
            | cons u us ih =>
              intro m hLen hEx
              simp only [applyWindowWrites]
              by_cases hRestEx : ∃ x ∈ us, x.pid = owner.pid ∧ owner.acquireT ≤ x.landT ∧ x.landT ≤ owner.retireT
              · exact ih _ (fun x hx => hLen x (by simp [hx])) hRestEx
              · have hu : u.pid = owner.pid ∧ owner.acquireT ≤ u.landT ∧ u.landT ≤ owner.retireT := by
                  rcases hEx with ⟨x, hx, hxp⟩
                  cases List.mem_cons.mp hx with
                  | inl e => subst e; exact hxp
                  | inr hm => exact False.elim (hRestEx ⟨x, hm, hxp⟩)
                have hRestNoHit : ∀ x ∈ us,
                    x.pid ≠ owner.pid ∨ x.landT < owner.acquireT ∨ owner.retireT < x.landT := by
                  intro x hx
                  by_cases hxp : x.pid = owner.pid
                  · by_cases hx1 : x.landT < owner.acquireT
                    · exact Or.inr (Or.inl hx1)
                    · by_cases hx2 : owner.retireT < x.landT
                      · exact Or.inr (Or.inr hx2)
                      · exact False.elim (hRestEx ⟨x, hx, hxp, by omega, by omega⟩)
                  · exact Or.inl hxp
                have hPres : ∀ (ys : List RDMAWrite) (m0 : PhysMem),
                    (∀ x ∈ ys, x.pid ≠ owner.pid ∨ x.landT < owner.acquireT ∨ owner.retireT < x.landT) →
                    applyWindowWrites owner.acquireT owner.retireT m0 ys owner.pid = m0 owner.pid := by
                  intro ys
                  induction ys with
                  | nil => intro _ _; rfl
                  | cons z zs ihz =>
                    intro m0 hz
                    simp only [applyWindowWrites]
                    rw [ihz _ (fun x hx => hz x (by simp [hx]))]
                    have hz0 := hz z (by simp)
                    by_cases hwin : owner.acquireT ≤ z.landT ∧ z.landT ≤ owner.retireT
                    · have hne : owner.pid ≠ z.pid := by
                        rcases hz0 with hnp | hlt | hgt
                        · exact hnp.symm
                        · omega
                        · omega
                      simp [hwin, writePage, hne]
                    · simp [hwin]
                rw [hPres us _ hRestNoHit]
                simp only [hu.2.1, hu.2.2, and_self, ite_true, writePage, hu.1]
                exact hLen u (by simp)
          have hAllLen : ∀ x ∈ ws, x.payload.length ≤ maxLen := by
            have hfold : ∀ (ns : List Nat) (acc : Nat),
                acc ≤ ns.foldl max acc ∧ ∀ n ∈ ns, n ≤ ns.foldl max acc := by
              intro ns
              induction ns with
              | nil => intro acc; exact ⟨Nat.le_refl _, by simp⟩
              | cons a as ih =>
                intro acc
                simp only [List.foldl_cons]
                obtain ⟨ha1, ha2⟩ := ih (max acc a)
                refine ⟨Nat.le_trans (Nat.le_max_left _ _) ha1, ?_⟩
                intro n hn
                cases List.mem_cons.mp hn with
                | inl e => subst e; exact Nat.le_trans (Nat.le_max_right _ _) ha1
                | inr hm => exact ha2 n hm
            intro x hx
            exact (hfold (ws.map fun y => y.payload.length) 0).2 x.payload.length
              (List.mem_map.mpr ⟨x, hx, rfl⟩)
          have hLe := hBound ws (writePage (fun _ => []) owner.pid v) hAllLen ⟨w, hw, hHit⟩
          have hEq := hAll (fun _ => []) v
          rw [hEq] at hLe
          simp only [v, List.length_replicate] at hLe
          omega
    · exact Or.inl hp
  · intro hNoHit mem v
    have hPres : ∀ (ys : List RDMAWrite) (m0 : PhysMem),
        (∀ x ∈ ys, x.pid ≠ owner.pid ∨ x.landT < owner.acquireT ∨ owner.retireT < x.landT) →
        applyWindowWrites owner.acquireT owner.retireT m0 ys owner.pid = m0 owner.pid := by
      intro ys
      induction ys with
      | nil => intro _ _; rfl
      | cons z zs ihz =>
        intro m0 hz
        simp only [applyWindowWrites]
        rw [ihz _ (fun x hx => hz x (by simp [hx]))]
        have hz0 := hz z (by simp)
        by_cases hwin : owner.acquireT ≤ z.landT ∧ z.landT ≤ owner.retireT
        · have hne : owner.pid ≠ z.pid := by
            rcases hz0 with hnp | hlt | hgt
            · exact hnp.symm
            · omega
            · omega
          simp [hwin, writePage, hne]
        · simp [hwin]
    rw [hPres ws _ hNoHit]
    simp [writePage]

/-- **Witness 3A-1 (Nontrivial realizability: disjoint physical page IDs isolate concurrent RDMA).** -/
theorem witness_part3a_lease_disjoint_pages :
    let owner : PageLease := ⟨2, 7, 10, 20⟩
    let w1 : RDMAWrite := ⟨1, 8, [999, 999], 12⟩
    let w2 : RDMAWrite := ⟨3, 9, [888], 15⟩
    let mem0 : PhysMem := writePage (fun _ => []) 7 [100, 101]
    LeasesDisjoint ⟨1, 8, 5, 14⟩ owner ∧
    LeasesDisjoint ⟨3, 9, 10, 18⟩ owner ∧
    applyWindowWrites owner.acquireT owner.retireT mem0 [w1, w2] 7 = [100, 101] := by
  refine ⟨Or.inl (by decide), Or.inl (by decide), by decide⟩

/-- **Witness 3A-2 (Nontrivial realizability: recycling physical page 7 ONLY after writer retirement).** -/
theorem witness_part3a_lease_after_retire :
    let wLease : PageLease := ⟨1, 7, 5, 14⟩
    let oLease : PageLease := ⟨2, 7, 15, 25⟩
    let w1 : RDMAWrite := ⟨1, 7, [999, 999], 14⟩
    let memAtAlloc : PhysMem := writePage (fun _ => []) 7 [200, 201, 202]
    WriteWithinLease w1 wLease ∧
    LeasesDisjoint wLease oLease ∧
    applyWindowWrites oLease.acquireT oLease.retireT memAtAlloc [w1] 7 = [200, 201, 202] := by
  refine ⟨⟨rfl, rfl, by decide, by decide⟩, Or.inr (Or.inl (by decide)), by decide⟩

/-! ### Part 3B — Sealed-Block CoW for Partial-Block Beam / Best-of-N Forks -/

/-- Read a logical KV sequence by concatenating physical pages in `pageTable`. -/
def readLogicalKV (mem : PhysMem) (pageTable : List Nat) : List Nat :=
  (pageTable.map mem).flatten

/-- Append a decoded token `tok` into the tail physical page `tailPid` (in-place mutation). -/
def appendToPage (mem : PhysMem) (tailPid : Nat) (tok : Nat) : PhysMem :=
  writePage mem tailPid (mem tailPid ++ [tok])

/-- Overwrite slot `slotIdx` of physical page `tailPid` (models two sibling beams writing
    to the same next offset `promptLen % pageSize` on an unsealed shared partial page!). -/
def writeSlotInPage (mem : PhysMem) (tailPid slotIdx tok : Nat) : PhysMem :=
  let page := mem tailPid
  writePage mem tailPid (page.take slotIdx ++ [tok] ++ page.drop (slotIdx + 1))

/-- **Obstruction Countermodel 3B-1 (`partial_block_fork_aliasing_obstruction` — F1-B09).**
    With `pageSize = 16` and `promptLen = 100`, `100 % 16 = 4 ≠ 0` leaves tail physical
    page `6` partially filled (4 prefix entries + 12 free slots). Forking sibling beams
    1 and 2 onto the SAME mutable tail page `6` causes beam 2's write at slot `4` (`tok2 = 777`)
    to overwrite beam 1's write (`tok1 = 555`), breaking branch isolation. -/
theorem partial_block_fork_aliasing_obstruction :
    let pageSize : Nat := 16
    let promptLen : Nat := 100
    let mem0 : PhysMem :=
      writePage (writePage (fun _ => []) 0 [10, 11]) 6 [20, 21, 22, 23]
    let sharedTable : List Nat := [0, 6]
    let memAfterB1 := writeSlotInPage mem0 6 (promptLen % pageSize) 555
    let memAfterB2 := writeSlotInPage memAfterB1 6 (promptLen % pageSize) 777
    promptLen % pageSize ≠ 0 ∧
    promptLen / pageSize = 6 ∧
    pageSize - promptLen % pageSize = 12 ∧
    readLogicalKV memAfterB1 sharedTable = [10, 11, 20, 21, 22, 23, 555] ∧
    readLogicalKV memAfterB2 sharedTable ≠ [10, 11, 20, 21, 22, 23, 555] ∧
    readLogicalKV memAfterB2 sharedTable = [10, 11, 20, 21, 22, 23, 777] := by
  decide

/-- Sealed-Block CoW fork descriptor: read-only sealed prefix pages + private tail page. -/
structure CoWBeam where
  sealedPages : List Nat
  privateTail : Nat
  deriving DecidableEq, Repr

/-- Initialize two CoW sibling beams by copying the shared partial tail contents `partialPrefix`
    into two freshly leased private physical tail pages `tail1` and `tail2`. -/
def initCoWBranches (mem0 : PhysMem) (tail1 tail2 : Nat) (partialPrefix : List Nat) : PhysMem :=
  writePage (writePage mem0 tail1 partialPrefix) tail2 partialPrefix

/-- Write a sequence of decode tokens `toks` to a beam's private tail page. -/
def writeTailTokens (mem : PhysMem) (tailPid : Nat) (toks : List Nat) : PhysMem :=
  writePage mem tailPid (mem tailPid ++ toks)

private theorem readLogicalKV_writePage_disjoint (mem : PhysMem) (pages : List Nat)
    (pid : Nat) (val : List Nat) (hDisj : pid ∉ pages) :
    readLogicalKV (writePage mem pid val) pages = readLogicalKV mem pages := by
  unfold readLogicalKV
  congr 1
  apply List.map_congr_left
  intro p hp
  have hne : p ≠ pid := fun heq => hDisj (heq ▸ hp)
  simp [writePage, hne]

/-- **Fix Theorem 3B-1 (`cow_partial_block_isolated`).**
    Under Sealed-Block CoW — sharing read-only `sealedPages` while giving sibling beams
    disjoint private tail pages `tail1 ≠ tail2` (neither in `sealedPages`) copied from
    `partialPrefix` — arbitrary decode writes `toks1` to beam 1 and `toks2` to beam 2:
    1. Leave every sealed shared physical page completely unmodified,
    2. Isolate beam 1's complete logical KV to exact `sealedKV ++ partialPrefix ++ toks1`,
    3. Isolate beam 2's complete logical KV to exact `sealedKV ++ partialPrefix ++ toks2`. -/
theorem cow_partial_block_isolated (mem0 : PhysMem) (sealedPages : List Nat)
    (tail1 tail2 : Nat) (partialPrefix toks1 toks2 : List Nat)
    (hNe : tail1 ≠ tail2) (h1 : tail1 ∉ sealedPages) (h2 : tail2 ∉ sealedPages) :
    let memInit := initCoWBranches mem0 tail1 tail2 partialPrefix
    let mem1 := writeTailTokens memInit tail1 toks1
    let memFinal := writeTailTokens mem1 tail2 toks2
    (∀ p ∈ sealedPages, memFinal p = mem0 p) ∧
    readLogicalKV memFinal (sealedPages ++ [tail1]) =
      readLogicalKV mem0 sealedPages ++ partialPrefix ++ toks1 ∧
    readLogicalKV memFinal (sealedPages ++ [tail2]) =
      readLogicalKV mem0 sealedPages ++ partialPrefix ++ toks2 := by
  dsimp only
  have hSealed1 : readLogicalKV (writePage mem0 tail1 partialPrefix) sealedPages =
      readLogicalKV mem0 sealedPages :=
    readLogicalKV_writePage_disjoint mem0 sealedPages tail1 partialPrefix h1
  have hSealedInit : readLogicalKV (initCoWBranches mem0 tail1 tail2 partialPrefix) sealedPages =
      readLogicalKV mem0 sealedPages := by
    unfold initCoWBranches
    rw [readLogicalKV_writePage_disjoint _ sealedPages tail2 partialPrefix h2, hSealed1]
  have hSealedM1 : readLogicalKV (writeTailTokens (initCoWBranches mem0 tail1 tail2 partialPrefix) tail1 toks1) sealedPages =
      readLogicalKV mem0 sealedPages := by
    unfold writeTailTokens
    rw [readLogicalKV_writePage_disjoint _ sealedPages tail1 _ h1, hSealedInit]
  have hSealedFinal : readLogicalKV (writeTailTokens (writeTailTokens (initCoWBranches mem0 tail1 tail2 partialPrefix) tail1 toks1) tail2 toks2) sealedPages =
      readLogicalKV mem0 sealedPages := by
    change readLogicalKV
      (writePage (writeTailTokens (initCoWBranches mem0 tail1 tail2 partialPrefix) tail1 toks1) tail2 _)
      sealedPages = readLogicalKV mem0 sealedPages
    rw [readLogicalKV_writePage_disjoint _ sealedPages tail2 _ h2]
    exact hSealedM1
  refine ⟨?_, ?_, ?_⟩
  · intro p hp
    have hp1 : p ≠ tail1 := fun e => h1 (e ▸ hp)
    have hp2 : p ≠ tail2 := fun e => h2 (e ▸ hp)
    simp [writeTailTokens, initCoWBranches, writePage, hp1, hp2]
  · unfold readLogicalKV at hSealedFinal ⊢
    rw [List.map_append, List.flatten_append, hSealedFinal]
    simp [writeTailTokens, initCoWBranches, writePage, hNe, hNe.symm, List.append_assoc]
  · unfold readLogicalKV at hSealedFinal ⊢
    rw [List.map_append, List.flatten_append, hSealedFinal]
    simp [writeTailTokens, initCoWBranches, writePage, hNe, hNe.symm, List.append_assoc]

/-- **Sharpness Theorem 3B-2 (`partial_block_cow_required_iff`).**
    For any positive page size `pageSize > 0` and prompt length `promptLen`, a partially
    filled tail block with strictly positive remaining capacity (`0 < rem ∧ rem < pageSize`)
    exists IF AND ONLY IF `promptLen % pageSize ≠ 0`. -/
theorem partial_block_cow_required_iff (promptLen pageSize : Nat) (hPos : 0 < pageSize) :
    (0 < promptLen % pageSize ∧ promptLen % pageSize < pageSize) ↔
      promptLen % pageSize ≠ 0 := by
  have hLt : promptLen % pageSize < pageSize := Nat.mod_lt promptLen hPos
  constructor
  · intro h; omega
  · intro h; exact ⟨by omega, hLt⟩

/-- Per-beam metadata bundling KV page table, active skill Robe tag, and `SAFETY` veto flag. -/
structure BeamMeta where
  pageTable : List Nat
  robeTag   : Nat
  vetoed    : Bool
  deriving DecidableEq, Repr

/-- Beam decode readout: `SAFETY` veto dominates unconditionally (`0`). -/
def beamDecodeOut (mem : PhysMem) (bm : BeamMeta) : Nat :=
  if bm.vetoed then 0 else (readLogicalKV mem bm.pageTable).sum * 17 + bm.robeTag * 3 + 1

def reorderBeamJoint (beams : Nat → BeamMeta) (beamIdx : Nat → Nat) (b : Nat) : BeamMeta :=
  beams (beamIdx b)

def reorderBeamKVOnly (beams : Nat → BeamMeta) (beamIdx : Nat → Nat) (b : Nat) : BeamMeta :=
  ⟨(beams (beamIdx b)).pageTable, (beams b).robeTag, (beams b).vetoed⟩

/-- **Obstruction Countermodel 3B-2 (`beam_reorder_kv_only_drops_safety_veto` — F1-B09).**
    Reordering KV page tables across beams without jointly permuting `(robeTag, vetoed)`
    silently drops a `SAFETY` veto and decouples KV from its active skill Robe. -/
theorem beam_reorder_kv_only_drops_safety_veto :
    let mem : PhysMem := fun p => [p + 1]
    let beams : Nat → BeamMeta := fun b =>
      if b = 0 then ⟨[0, 1], 5, true⟩ else ⟨[0, 2], 2, false⟩
    let beamIdx : Nat → Nat := fun _ => 0
    beamDecodeOut mem (reorderBeamJoint beams beamIdx 1) = 0 ∧
    beamDecodeOut mem (reorderBeamKVOnly beams beamIdx 1) ≠ 0 ∧
    (reorderBeamKVOnly beams beamIdx 1).robeTag ≠ (beams 0).robeTag := by
  decide

/-- **Fix Theorem 3B-2 (`beam_reorder_joint_equivariant`).**
    Jointly permuting `(pageTable, robeTag, vetoed)` commutes identically with Cold
    per-beam evaluation AND unconditionally preserves `SAFETY` dominance. -/
theorem beam_reorder_joint_equivariant (mem : PhysMem) (beams : Nat → BeamMeta)
    (beamIdx : Nat → Nat) (b : Nat) :
    beamDecodeOut mem (reorderBeamJoint beams beamIdx b) = beamDecodeOut mem (beams (beamIdx b)) ∧
    ((beams (beamIdx b)).vetoed = true →
      beamDecodeOut mem (reorderBeamJoint beams beamIdx b) = 0) := by
  refine ⟨rfl, ?_⟩
  intro hv
  simp [reorderBeamJoint, beamDecodeOut, hv]

/-- **Witness 3B-1 (Nontrivial realizability: sealed prefix + disjoint private CoW tails).** -/
theorem witness_part3b_cow_divergent_beams :
    let mem0 : PhysMem := writePage (writePage (fun _ => []) 0 [10, 11]) 1 [12, 13]
    let memInit := initCoWBranches mem0 10 11 [20, 21, 22, 23]
    let memFinal := writeTailTokens (writeTailTokens memInit 10 [555, 556]) 11 [777, 778]
    memFinal 0 = [10, 11] ∧ memFinal 1 = [12, 13] ∧
    readLogicalKV memFinal [0, 1, 10] = [10, 11, 12, 13, 20, 21, 22, 23, 555, 556] ∧
    readLogicalKV memFinal [0, 1, 11] = [10, 11, 12, 13, 20, 21, 22, 23, 777, 778] := by
  decide

/-- **Witness 3B-2 (Nontrivial realizability: CoW beams + joint SAFETY beam reorder).** -/
theorem witness_part3b_cow_and_joint_safety_reorder :
    let mem0 : PhysMem := writePage (fun _ => []) 0 [4, 5]
    let memFinal := writeTailTokens (writeTailTokens (initCoWBranches mem0 8 9 [6]) 8 [30]) 9 [40]
    let beams : Nat → BeamMeta := fun b =>
      if b = 0 then ⟨[0, 8], 3, true⟩ else ⟨[0, 9], 7, false⟩
    let perm : Nat → Nat := fun b => if b = 0 then 1 else 0
    beamDecodeOut memFinal (reorderBeamJoint beams perm 0) = beamDecodeOut memFinal (beams 1) ∧
    beamDecodeOut memFinal (reorderBeamJoint beams perm 1) = 0 ∧
    beamDecodeOut memFinal (beams 1) ≠ 0 := by
  decide

/-! ============================================================================
    PART 4 — Overlap-Scheduler RCU Grace-Period Safety & Capacity Wall
    ============================================================================ -/

/-- Physical VRAM adapter slot entry carrying monotonic generation and quantized payload. -/
structure SlotEntry where
  gen     : Nat
  payload : Int
  deriving DecidableEq, Repr

/-- Execution steps during which a slot retired at `retireStep` may still be referenced
    by in-flight or CPU-pre-scheduled GPU batches under overlap lookahead `depth`
    (`depth = 1` for SGLang / vLLM v1 1-step overlap scheduler). -/
def InActiveGraceWindow (retireStep depth step : Nat) : Prop :=
  retireStep ≤ step ∧ step ≤ retireStep + depth

/-- RCU grace period satisfied: slot reclamation/overwrite waits strictly past `retireStep + depth`. -/
def RCUGraceElapsed (retireStep reuseStep depth : Nat) : Prop :=
  retireStep + depth < reuseStep

/-- Physical VRAM content of a slot observed when the GPU executes `step`, given
    pinned entry `oldE` before `reuseStep` and replacement entry `newE` at/after `reuseStep`. -/
def slotMemAt (oldE newE : SlotEntry) (reuseStep step : Nat) : SlotEntry :=
  if step < reuseStep then oldE else newE

/-- **Obstruction Countermodel 4-1 (`overlap_immediate_reuse_causes_uaf` — F1-B09).**
    Under a 1-step overlap scheduler (`depth = 1`), reclaiming and overwriting a slot
    retired at `retireStep` immediately at `reuseStep = retireStep + 1` collides with
    the pre-scheduled GPU step `step = retireStep + 1`, causing direct VRAM slot UAF/ABA
    whenever `newE ≠ oldE`. -/
theorem overlap_immediate_reuse_causes_uaf (retireStep : Nat) (oldE newE : SlotEntry)
    (hDiff : newE ≠ oldE) :
    InActiveGraceWindow retireStep 1 (retireStep + 1) ∧
    ¬ RCUGraceElapsed retireStep (retireStep + 1) 1 ∧
    slotMemAt oldE newE (retireStep + 1) (retireStep + 1) = newE ∧
    slotMemAt oldE newE (retireStep + 1) (retireStep + 1) ≠ oldE := by
  refine ⟨⟨by omega, by omega⟩, ?_, ?_, ?_⟩
  · unfold RCUGraceElapsed; omega
  · simp [slotMemAt]
  · simp [slotMemAt, hDiff]

/-- **Fix Theorem 4-1 (`rcu_grace_period_zero_uaf`).**
    If slot reclamation waits strictly past the active grace period
    (`retireStep + depth < reuseStep`), then EVERY in-flight and pre-scheduled GPU
    step in `[retireStep, retireStep + depth]` observes the exact uncorrupted entry `oldE`
    (zero slot UAF, zero slot-index ABA). -/
theorem rcu_grace_period_zero_uaf (retireStep reuseStep depth step : Nat)
    (oldE newE : SlotEntry)
    (hGrace : RCUGraceElapsed retireStep reuseStep depth)
    (hWin : InActiveGraceWindow retireStep depth step) :
    step < reuseStep ∧ slotMemAt oldE newE reuseStep step = oldE := by
  unfold RCUGraceElapsed InActiveGraceWindow at *
  have hlt : step < reuseStep := by omega
  exact ⟨hlt, by simp [slotMemAt, hlt]⟩

/-- **Sharpness Theorem 4-2 (`Upper == Lower`: Overlap Zero-UAF Iff Grace Period Elapsed).**
    For ANY lookahead depth `depth` (including 1-step overlap `depth = 1`) and ANY
    replacement entry `newE ≠ oldE`, the overlap scheduler avoids slot UAF/ABA across
    every step in the active grace window `[retireStep, retireStep + depth]`
    IF AND ONLY IF reclamation waits strictly past the grace period (`retireStep + depth < reuseStep`). -/
theorem rcu_grace_period_zero_uaf_iff (retireStep reuseStep depth : Nat)
    (oldE newE : SlotEntry) (hDiff : newE ≠ oldE) :
    (∀ step, InActiveGraceWindow retireStep depth step →
      slotMemAt oldE newE reuseStep step = oldE) ↔
    RCUGraceElapsed retireStep reuseStep depth := by
  constructor
  · intro hSafe
    unfold RCUGraceElapsed
    by_cases hlt : retireStep + depth < reuseStep
    · exact hlt
    · exfalso
      let badStep := max retireStep reuseStep
      have hInWin : InActiveGraceWindow retireStep depth badStep := by
        unfold InActiveGraceWindow badStep
        omega
      have hNotLt : ¬ badStep < reuseStep := by
        unfold badStep
        omega
      have hObs := hSafe badStep hInWin
      simp [slotMemAt, hNotLt] at hObs
      exact hDiff hObs
  · intro hGrace step hWin
    exact (rcu_grace_period_zero_uaf retireStep reuseStep depth step oldE newE hGrace hWin).2

/-- Pre-scheduled staged GPU descriptor for step `step` pinned to `pinSnap` and slot entry `oldE`. -/
structure StagedDesc where
  step      : Nat
  pinSnap   : Snap
  gates     : List Nat
  pinnedGen : Nat
  deriving DecidableEq, Repr

/-- Execute a pre-scheduled GPU step under RCU grace + pre-commit survivor-tag squash:
    1. Memory read uses physical slot at `desc.step` (memory-safe by RCU grace);
    2. Output is committed iff `survivorTagGate desc.pinSnap curSnap desc.gates = true`;
       otherwise squashed (`none`) for clean post-excision replay! -/
def runStagedStep (C : ServeCodec) (req : ReqSpec) (i : Nat) (desc : StagedDesc)
    (curSnap : Snap) (oldE newE : SlotEntry) (reuseStep : Nat) :
    SlotEntry × Option (List Nat) :=
  let observedSlot := slotMemAt oldE newE reuseStep desc.step
  let emitted :=
    if survivorTagGate desc.pinSnap curSnap req.gates then
      some (coldReply C req i desc.pinSnap)
    else none
  (observedSlot, emitted)

/-- **Fix Theorem 4-3 (`staged_descriptor_squash_hot_eq_cold`).**
    Combining RCU grace-period reclamation (`retireStep + depth < reuseStep`) with
    pre-commit survivor-tag squash guarantees BOTH:
    (1) Memory safety (the pre-scheduled GPU kernel reads exact `oldE` with matching `gen`), AND
    (2) Exact `Hot == Cold` (`emitted = some out → out = coldReply C req i curSnap`). -/
theorem staged_descriptor_squash_hot_eq_cold (C : ServeCodec) (req : ReqSpec) (i : Nat)
    (desc : StagedDesc) (curSnap : Snap) (oldE newE : SlotEntry)
    (retireStep reuseStep depth : Nat)
    (hGrace : RCUGraceElapsed retireStep reuseStep depth)
    (hWin : InActiveGraceWindow retireStep depth desc.step)
    (hGen : oldE.gen = desc.pinnedGen) :
    let res := runStagedStep C req i desc curSnap oldE newE reuseStep
    res.1 = oldE ∧
    res.1.gen = desc.pinnedGen ∧
    (∀ out, res.2 = some out → out = coldReply C req i curSnap) := by
  dsimp only [runStagedStep]
  have hMem := (rcu_grace_period_zero_uaf retireStep reuseStep depth desc.step oldE newE hGrace hWin).2
  refine ⟨hMem, hMem.symm ▸ hGen, ?_⟩
  intro out hout
  by_cases hg : survivorTagGate desc.pinSnap curSnap req.gates = true
  · simp only [hg, ite_true, Option.some.injEq] at hout
    rw [← hout]
    exact coldReply_eq_of_snapTag C req i desc.pinSnap curSnap (of_decide_eq_true hg)
  · simp [hg] at hout

/-- **Proverbs 30 Impossibility Wall 4-4 (`rcu_capacity_or_backpressure_wall`).**
    In a bounded static VRAM bank of `nPhys` slots serving peak `kActive` active slots
    under overlap lookahead `depth` and per-step retirement churn `kChurn`,
    `kActive` active slots plus `(depth + 1) * kChurn` in-grace retired slots cannot
    coexist without overlap whenever `nPhys < kActive + (depth + 1) * kChurn`:
    the runtime MUST either backpressure enrollments (wait for GPU stream completion)
    or violate the RCU grace period. -/
theorem rcu_capacity_or_backpressure_wall (nPhys kActive depth kChurn : Nat)
    (hShort : nPhys < kActive + (depth + 1) * kChurn) :
    ¬ (kActive + (depth + 1) * kChurn ≤ nPhys) ∧
    (∀ freeForNew : Nat, kActive + (depth + 1) * kChurn + freeForNew ≤ nPhys → False) := by
  refine ⟨by omega, ?_⟩
  intro freeForNew h
  omega

/-- **Witness 4-A (Nontrivial realizability: 1-step overlap `depth = 1`, safe reclaim at `t + 2`).**
    Slot retired at step `10` is read cleanly at steps `10` and `11` and overwritten
    with new entry `⟨2, 99⟩` only at `reuseStep = 12 > 10 + 1`. -/
theorem witness_part4_rcu_depth1_safe_reclaim :
    let oldE : SlotEntry := ⟨1, 42⟩
    let newE : SlotEntry := ⟨2, 99⟩
    RCUGraceElapsed 10 12 1 ∧
    slotMemAt oldE newE 12 10 = oldE ∧
    slotMemAt oldE newE 12 11 = oldE ∧
    slotMemAt oldE newE 12 12 = newE ∧
    slotMemAt oldE newE 11 11 = newE := by
  refine ⟨by unfold RCUGraceElapsed; omega, by decide, by decide, by decide, by decide⟩

/-- **Witness 4-B (Nontrivial realizability: `depth = 2`, excision squash & headroom check).**
    Pre-scheduled step `12` (`retireStep = 10, depth = 2, reuseStep = 13`) reads exact
    `oldE` without UAF, squashes its stale excised output (`none`), while an unrelated
    enrollment commits exact `some (coldReply ...)`; and `nPhys = 14` satisfies headroom
    for `kActive = 8, depth = 2, kChurn = 2`. -/
theorem witness_part4_rcu_depth2_and_squash :
    let s0 : Snap := ⟨1, [1], []⟩
    let sExc : Snap := applyEdit s0 (.excise 1)
    let sUnrel : Snap := applyEdit s0 (.enroll 7)
    let oldE : SlotEntry := ⟨5, 17⟩
    let newE : SlotEntry := ⟨6, -33⟩
    let desc : StagedDesc := ⟨12, s0, [1, 99], 5⟩
    runStagedStep demoCodec (demoReqs 0) 0 desc sExc oldE newE 13 = (oldE, none) ∧
    runStagedStep demoCodec (demoReqs 0) 0 desc sUnrel oldE newE 13 =
      (oldE, some (coldReply demoCodec (demoReqs 0) 0 sUnrel)) ∧
    8 + (2 + 1) * 2 ≤ 14 := by
  decide

end V9M02

/-! ============================================================================
    KERNEL DEPENDENCY VERIFICATION BLOCK (Standard Foundations Only)
    ============================================================================ -/

#print axioms V9M02.eff_eq_of_snapTag
#print axioms V9M02.snapTag_perm_invariant
#print axioms V9M02.cstar_dead_monotone
#print axioms V9M02.cstar_sticky_no_resurrection
#print axioms V9M02.chunked_prefill_tear_obstruction
#print axioms V9M02.whole_request_pin_eq_cold
#print axioms V9M02.chunked_pin_exact_iff
#print axioms V9M02.witness_part1_pin_unrelated_churn
#print axioms V9M02.witness_part1_pin_multiskill_perm
#print axioms V9M02.coldKVPrefix_step
#print axioms V9M02.coldReply_eq_of_snapTag
#print axioms V9M02.coldReply_perm_invariant
#print axioms V9M02.lane_step_exact
#print axioms V9M02.serveMove_sync
#print axioms V9M02.chunked_trace_linearizable
#print axioms V9M02.committed_reply_eq_cold_and_safety
#print axioms V9M02.whole_pin_gate_iff
#print axioms V9M02.preempt_swapin_stale_obstruction
#print axioms V9M02.witness_part2_linearizable_preempt_and_excise
#print axioms V9M02.witness_part2_linearizable_unrelated_churn_and_safety
#print axioms V9M02.delayed_rdma_write_corrupts_recycled_page
#print axioms V9M02.physical_lease_isolated_writes
#print axioms V9M02.physical_lease_isolation_iff
#print axioms V9M02.witness_part3a_lease_disjoint_pages
#print axioms V9M02.witness_part3a_lease_after_retire
#print axioms V9M02.partial_block_fork_aliasing_obstruction
#print axioms V9M02.cow_partial_block_isolated
#print axioms V9M02.partial_block_cow_required_iff
#print axioms V9M02.beam_reorder_kv_only_drops_safety_veto
#print axioms V9M02.beam_reorder_joint_equivariant
#print axioms V9M02.witness_part3b_cow_divergent_beams
#print axioms V9M02.witness_part3b_cow_and_joint_safety_reorder
#print axioms V9M02.overlap_immediate_reuse_causes_uaf
#print axioms V9M02.rcu_grace_period_zero_uaf
#print axioms V9M02.rcu_grace_period_zero_uaf_iff
#print axioms V9M02.staged_descriptor_squash_hot_eq_cold
#print axioms V9M02.rcu_capacity_or_backpressure_wall
#print axioms V9M02.witness_part4_rcu_depth1_safe_reclaim
#print axioms V9M02.witness_part4_rcu_depth2_and_squash
