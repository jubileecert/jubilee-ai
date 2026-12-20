import Init

/-!
# V9-M01 — Layer-Cut KV Reuse Nullspace, Cut-Boundary `H_{l*}` Completeness,
# RadixAttention Tree Cuts & Disaggregated PD Digest Fence

Stage-2 miner `V9-M01`, Domain F1. Fuses cross-track Stage-1 F1-B01 / F1-B02 / F1-B03 / F1-B05
results into one self-contained pure-`Init` Lean 4.36.0 module.

* Part I   — Layer-cut KV nullspace. A cache that keeps only the lower-layer K/V projections is
             replayable for every robe IFF the plastic tail is constant on the cache's fibers
             (`cache_replay_iff`, Upper == Lower). Any two prefixes whose frozen K/V collide while
             their boundary activations `H_{l*}` are separated by the tail make KV-only replay
             impossible (`kv_only_nullspace_obstruction`). A concrete GQA-style integer model shows
             that K/V projections kill the kernel coordinates that layer `l*+1` reads. Caching the
             cut checkpoint `(KV[0..l*], H_{l*})` is exact for every robe (`layer_cut_checkpoint_exact`),
             and K/V plus the kernel coordinates already reconstruct `H_{l*}` exactly.
* Part II  — Exact reusable depth. Layer `L`'s KV is base for every admissible skill IFF
             `L ≤ safeCut l* kvTargeted` (`kv_untouched_iff`), and layer `safeCut + 1` is always touched.
             A RadixAttention node or beam fork shared by branches with cuts `c_i` reuses exactly the
             layers `≤ min c_i` (`radix_tree_cut_exact`, sharp). Lowering `l*` makes unsalted
             "frozen" blocks stale.
* Part III — Canonical effective-set digest keys. The canonical effective set is a strictly sorted
             list, equal IFF the effective-set predicates agree (`canon_eq_iff`), invariant under all
             `k!` enrollment orders. Adding per-skill content digests makes the key sound across
             in-place refits via trace-pinned collision extraction (`digest_key_sound`: either
             equal effective content maps OR a concrete effective skill `k ∈ canon l2 g2` with
             `v1 k ≠ v2 k ∧ dig (v1 k) = dig (v2 k)`, with ZERO global injectivity assumption on
             `dig`), while a name-only key aliases (`name_key_aliasing`). The radix key
             `(layer, none below the cut | some (cut config, digest key) above it)` is sound.
* Part IV  — Disaggregated prefill/decode. A cluster machine with per-node registries, prefill,
             RDMA transfer, host swap-out / swap-in and serve. Node-local generation counters are
             UNSOUND across nodes and INCOMPLETE on one node. The digest-key fence serves, for
             EVERY command trace and ANY finite-width digest (no global injectivity assumption!),
             either the exact Cold KV of the serving node at the serve instant OR a trace-pinned
             digest collision between an actual prefill registry in the trace and the serving
             node's registry (`pd_transfer_linearizable`, `pd_fence_exact`).

Every fix theorem has at least two concrete, non-degenerate realizability witnesses.

Scope: abstract models only. Nothing here runs vLLM, SGLang, TensorRT-LLM, RDMA or a GPU. Every
statement about live multi-GPU serving stays `[UNMEASURED - ABSTAIN]`. All digest-soundness
theorems use trace-pinned collision extraction (`equality ∨ KeyCollision`), pinning any colliding
pair strictly to the compared states/prefill trace so fixed-width hashes such as SHA-256 never
collapse via Pigeonhole.

Pure `Init`: zero proof holes, zero custom axioms, zero compiled-evaluation shortcuts
(see the `#print axioms` block at the end of the file).
-/

set_option autoImplicit false

namespace JubileeV9.M01

/-! ## Part I — Layer-cut KV nullspace obstruction and `H_{l*}` completeness -/

/-- A Transformer split at the frozen trunk boundary `l*`. The frozen layers `0..l*` produce the
cached K/V projections `kvCut` and the boundary residual `hCut = H_{l*}`. The plastic layers
`l > l*` read `H_{l*}` and the active robe. -/
structure SplitModel (Tok KV Act Robe Out : Type) where
  kvCut : List Tok → KV
  hCut : List Tok → Act
  tail : Act → Robe → Out

/-- Cold full forward pass. -/
def SplitModel.fullPass {Tok KV Act Robe Out : Type} (M : SplitModel Tok KV Act Robe Out)
    (xs : List Tok) (r : Robe) : Out :=
  M.tail (M.hCut xs) r

/-- A cache projection `proj` is replayable when some decoder reading only the cached value
reproduces the Cold forward pass for every prefix and every robe. -/
def Replayable {Tok KV Act Robe Out C : Type} (M : SplitModel Tok KV Act Robe Out)
    (proj : List Tok → C) : Prop :=
  ∃ f : C → Robe → Out, ∀ zs r, f (proj zs) r = M.fullPass zs r

/-- The plastic tail is constant on the fibers of the cache projection. -/
def FiberConst {Tok KV Act Robe Out C : Type} (M : SplitModel Tok KV Act Robe Out)
    (proj : List Tok → C) : Prop :=
  ∀ xs ys r, proj xs = proj ys → M.fullPass xs r = M.fullPass ys r

/-- **Upper bound direction.** A replayable cache is fiber-constant. -/
theorem replayable_fiber_const {Tok KV Act Robe Out C : Type}
    (M : SplitModel Tok KV Act Robe Out) (proj : List Tok → C) (h : Replayable M proj) :
    FiberConst M proj := by
  intro xs ys r hxy
  obtain ⟨f, hf⟩ := h
  rw [← hf xs r, ← hf ys r, hxy]

/-- **THEOREM I-1 (`cache_replay_iff`, Upper == Lower).** A cache projection supports exact replay
of the plastic tail for every robe IFF the tail is constant on its fibers. The `←` direction
builds the decoder by choosing a preimage (uses `Classical.choice`). -/
theorem cache_replay_iff {Tok KV Act Robe Out C : Type} [Inhabited Out]
    (M : SplitModel Tok KV Act Robe Out) (proj : List Tok → C) :
    Replayable M proj ↔ FiberConst M proj := by
  constructor
  · exact replayable_fiber_const M proj
  · intro h
    classical
    refine ⟨fun c r => if hc : ∃ zs, proj zs = c then M.fullPass (Classical.choose hc) r
      else default, ?_⟩
    intro zs r
    have hc : ∃ ws, proj ws = proj zs := ⟨zs, rfl⟩
    show (if hc : ∃ ws, proj ws = proj zs then M.fullPass (Classical.choose hc) r
      else default) = M.fullPass zs r
    rw [dite_eq_left hc]
    exact h _ _ r (Classical.choose_spec hc)

/-- **OBSTRUCTION I-2 (`kv_only_nullspace_obstruction`).** If two prefixes have identical frozen
K/V while the plastic tail separates their boundary activations, then NO decoder that reads only
the frozen K/V reproduces the Cold forward pass. Partial replay of layers `l*+1..` from lower KV
without `H_{l*}` is impossible. -/
theorem kv_only_nullspace_obstruction {Tok KV Act Robe Out : Type}
    (M : SplitModel Tok KV Act Robe Out) (xs ys : List Tok) (r : Robe)
    (hkv : M.kvCut xs = M.kvCut ys) (hne : M.fullPass xs r ≠ M.fullPass ys r) :
    ¬ Replayable M M.kvCut :=
  fun h => hne (replayable_fiber_const M M.kvCut h xs ys r hkv)

/-- The cut checkpoint stores both the frozen K/V and the boundary activation `H_{l*}`. -/
structure CutCheckpoint (KV Act : Type) where
  kv : KV
  act : Act

/-- Replay the plastic layers from the checkpoint alone (no work on layers `0..l*`). -/
def SplitModel.replayFromCut {Tok KV Act Robe Out : Type} (M : SplitModel Tok KV Act Robe Out)
    (cp : CutCheckpoint KV Act) (r : Robe) : Out :=
  M.tail cp.act r

/-- The checkpoint taken at the cut. -/
def SplitModel.checkpoint {Tok KV Act Robe Out : Type} (M : SplitModel Tok KV Act Robe Out)
    (xs : List Tok) : CutCheckpoint KV Act :=
  ⟨M.kvCut xs, M.hCut xs⟩

/-- **THEOREM I-3 (`layer_cut_checkpoint_exact`).** Replay from `(KV[0..l*], H_{l*})` is
bit-identical to the Cold forward pass for every prefix and every robe. -/
theorem layer_cut_checkpoint_exact {Tok KV Act Robe Out : Type}
    (M : SplitModel Tok KV Act Robe Out) (xs : List Tok) (r : Robe) :
    M.replayFromCut (M.checkpoint xs) r = M.fullPass xs r :=
  rfl

/-- **THEOREM I-4 (constructive completeness, no choice).** The cut checkpoint is replayable. -/
theorem checkpoint_replayable {Tok KV Act Robe Out : Type}
    (M : SplitModel Tok KV Act Robe Out) : Replayable M M.checkpoint :=
  ⟨fun cp r => M.replayFromCut cp r, fun _ _ => rfl⟩

/-! ### A concrete GQA-style integer model of the nullspace -/

/-- A residual vector at the cut, `d_model = 4`. -/
structure V4 where
  a : Int
  b : Int
  c : Int
  d : Int
  deriving DecidableEq, Repr

def V4.add (x y : V4) : V4 := ⟨x.a + y.a, x.b + y.b, x.c + y.c, x.d + y.d⟩

/-- K projection (`d_kv = 1`). -/
def projK (h : V4) : Int := h.a + h.b
/-- V projection (`d_kv = 1`). The stacked `[W_K; W_V]` has rank 2, kernel `{a = b = 0}`. -/
def projV (h : V4) : Int := h.b
/-- The cached frozen K/V of one token at the cut layer. -/
def kvOf (h : V4) : Int × Int := (projK h, projV h)
/-- The kernel coordinates that K/V discard. -/
def kerPart (h : V4) : Int × Int := (h.c, h.d)

/-- Layer `l*+1` reads the FULL residual stream (all four coordinates) and the robe. -/
def nextLayer (h : V4) (robe : Int) : Int := 2 * h.a + 3 * h.b + 5 * h.c + 7 * h.d + 11 * robe

/-- Reconstruct the residual from its K/V and its kernel coordinates. -/
def recon (kv : Int × Int) (ker : Int × Int) : V4 := ⟨kv.1 - kv.2, kv.2, ker.1, ker.2⟩

/-- **Lemma I-5.** Every kernel direction is invisible to the cached K/V. -/
theorem kv_kills_kernel (h : V4) (x y : Int) : kvOf (h.add ⟨0, 0, x, y⟩) = kvOf h := by
  simp only [kvOf, projK, projV, V4.add, Prod.mk.injEq]
  constructor <;> omega

/-- **Lemma I-6.** Layer `l*+1` separates a nonzero kernel step along `c`. -/
theorem next_layer_reads_kernel (h : V4) (x : Int) (robe : Int) (hx : x ≠ 0) :
    nextLayer (h.add ⟨0, 0, x, 0⟩) robe ≠ nextLayer h robe := by
  simp only [nextLayer, V4.add]
  omega

/-- **THEOREM I-7 (`kv_plus_kernel_reconstructs`).** The cached K/V plus the kernel coordinates
reconstruct `H_{l*}` exactly. The extra state beyond K/V that replay needs is exactly the kernel
part of the residual in this model. -/
theorem kv_plus_kernel_reconstructs (h : V4) : recon (kvOf h) (kerPart h) = h := by
  cases h with
  | mk a b c d =>
    show V4.mk (a + b - b) b c d = V4.mk a b c d
    rw [Int.add_sub_cancel]

/-- A frozen trunk: the cut residual of a token prefix. K/V see only the token sum; the kernel
coordinate `c` carries the sum of squares, which K/V discard. -/
def trunkModel : SplitModel Nat (Int × Int) V4 Int Int where
  kvCut xs := kvOf ⟨(xs.foldl (· + ·) 0 : Nat), 0, 0, 0⟩
  hCut xs := ⟨(xs.foldl (· + ·) 0 : Nat), 0, ((xs.map (fun x => x * x)).foldl (· + ·) 0 : Nat), 0⟩
  tail h robe := nextLayer h robe

/-- **Witness I-W1 (nullspace collision `[1, 2]` vs `[3]`).** Equal frozen K/V, different `H_{l*}`,
different layer-`l*+1` output, hence KV-only replay is impossible. -/
theorem witness_nullspace_a :
    trunkModel.kvCut [1, 2] = trunkModel.kvCut [3] ∧
    trunkModel.hCut [1, 2] ≠ trunkModel.hCut [3] ∧
    trunkModel.fullPass [1, 2] 0 ≠ trunkModel.fullPass [3] 0 ∧
    ¬ Replayable trunkModel trunkModel.kvCut :=
  ⟨by decide, by decide, by decide,
   kv_only_nullspace_obstruction trunkModel [1, 2] [3] 0 (by decide) (by decide)⟩

/-- **Witness I-W2 (nullspace collision `[2, 2]` vs `[1, 3]` at robe 5).** -/
theorem witness_nullspace_b :
    trunkModel.kvCut [2, 2] = trunkModel.kvCut [1, 3] ∧
    trunkModel.fullPass [2, 2] 5 ≠ trunkModel.fullPass [1, 3] 5 ∧
    kerPart (trunkModel.hCut [2, 2]) = (8, 0) ∧ kerPart (trunkModel.hCut [1, 3]) = (10, 0) :=
  ⟨by decide, by decide, by decide, by decide⟩

/-- **Witness I-W3 (checkpoint replay is exact and robe-sensitive, prefix `[3, 7, 11]`).** -/
theorem witness_checkpoint_a :
    trunkModel.replayFromCut (trunkModel.checkpoint [3, 7, 11]) 3 =
      trunkModel.fullPass [3, 7, 11] 3 ∧
    trunkModel.replayFromCut (trunkModel.checkpoint [3, 7, 11]) 9 =
      trunkModel.fullPass [3, 7, 11] 9 ∧
    trunkModel.replayFromCut (trunkModel.checkpoint [3, 7, 11]) 3 ≠
      trunkModel.replayFromCut (trunkModel.checkpoint [3, 7, 11]) 9 :=
  ⟨rfl, rfl, by decide⟩

/-- **Witness I-W4 (the colliding prefixes are told apart by their checkpoints, and K/V plus the
kernel part rebuild `H_{l*}`).** -/
theorem witness_checkpoint_b :
    (trunkModel.checkpoint [1, 2]).act ≠ (trunkModel.checkpoint [3]).act ∧
    trunkModel.replayFromCut (trunkModel.checkpoint [1, 2]) 4 = trunkModel.fullPass [1, 2] 4 ∧
    trunkModel.replayFromCut (trunkModel.checkpoint [3]) 4 = trunkModel.fullPass [3] 4 ∧
    recon (kvOf (trunkModel.hCut [1, 2])) (kerPart (trunkModel.hCut [1, 2])) =
      trunkModel.hCut [1, 2] :=
  ⟨by decide, rfl, rfl, kv_plus_kernel_reconstructs _⟩

/-- **Witness I-W5 (both sides of `cache_replay_iff` on one model).** The checkpoint projection is
replayable and fiber-constant; the K/V projection is neither. -/
theorem witness_cache_replay_iff :
    Replayable trunkModel trunkModel.checkpoint ∧ FiberConst trunkModel trunkModel.checkpoint ∧
    ¬ FiberConst trunkModel trunkModel.kvCut :=
  ⟨checkpoint_replayable trunkModel,
   (cache_replay_iff trunkModel trunkModel.checkpoint).1 (checkpoint_replayable trunkModel),
   fun h => (witness_nullspace_a.2.2.1) (h [1, 2] [3] 0 (by decide))⟩

/-- **BOUNDARY I-8 (multi-turn token contamination, Proverbs 30).** Frozen-layer KV is a function
of the token prefix only. If turn-1 tokens were generated with a later-excised skill active, the
frozen KV of the turn-2 prefix differs from Cold, and no frozen-layer cut reuse can sanitize it:
the token ids themselves must be regenerated. -/
def genTurn1 (skillLive : Bool) : List Nat := if skillLive then [9, 9] else [4, 1]

theorem prefix_token_contamination_wall :
    trunkModel.kvCut ([2] ++ genTurn1 true) ≠ trunkModel.kvCut ([2] ++ genTurn1 false) ∧
    trunkModel.fullPass ([2] ++ genTurn1 true) 0 ≠ trunkModel.fullPass ([2] ++ genTurn1 false) 0 :=
  ⟨by decide, by decide⟩

/-! ## Part II — Exact reusable depth, RadixAttention tree cuts and beam forks -/

/-- Some exact-Z delta fires at a layer strictly below `L` (hooks fire only at `layer_idx > l*`). -/
def firesBelow (lstar : Nat) : Nat → Bool
  | 0 => false
  | n + 1 => firesBelow lstar n || decide (lstar < n)

/-- Layer `L`'s KV can differ from base: an earlier delta changed its residual input, or its own
K/V projection is a write locus (`kvTargeted`) and `L > l*`. -/
def kvTouched (lstar : Nat) (kvTargeted : Bool) (L : Nat) : Bool :=
  firesBelow lstar L || (kvTargeted && decide (lstar < L))

/-- The largest reusable layer index. -/
def safeCut (lstar : Nat) (kvTargeted : Bool) : Nat := if kvTargeted then lstar else lstar + 1

theorem firesBelow_iff (lstar : Nat) : ∀ L, firesBelow lstar L = true ↔ lstar + 1 < L
  | 0 => by simp [firesBelow]
  | n + 1 => by
    simp only [firesBelow, Bool.or_eq_true, decide_eq_true_eq, firesBelow_iff lstar n]
    constructor
    · intro h; omega
    · intro h; omega

/-- **THEOREM II-1 (`kv_untouched_iff`).** Layer `L`'s KV is base for every admissible skill IFF
`L ≤ safeCut l* kvTargeted`. -/
theorem kv_untouched_iff (lstar : Nat) (kv : Bool) (L : Nat) :
    kvTouched lstar kv L = false ↔ L ≤ safeCut lstar kv := by
  have h := firesBelow_iff lstar L
  cases kv <;> cases hf : firesBelow lstar L <;> simp [kvTouched, safeCut, hf] at h ⊢ <;> omega

/-- **THEOREM II-2 (sharpness).** The first layer past the cut is always touched, so no deeper
unsalted reuse is sound. -/
theorem kv_touched_past_cut (lstar : Nat) (kv : Bool) :
    kvTouched lstar kv (safeCut lstar kv + 1) = true := by
  cases h : kvTouched lstar kv (safeCut lstar kv + 1)
  · have := (kv_untouched_iff lstar kv _).1 h
    omega
  · rfl

/-- A branch of a radix node: a request, a beam or a best-of-N sample with its effective `l*`
(`max(ctx l*, config l*)`) and whether K/V projections are a write locus. -/
structure Branch where
  lstar : Nat
  kvT : Bool
  deriving DecidableEq, Repr

def Branch.cut (b : Branch) : Nat := safeCut b.lstar b.kvT
def Branch.touched (b : Branch) (L : Nat) : Bool := kvTouched b.lstar b.kvT L

/-- Reusable depth of a radix node shared by `b :: bs`. -/
def treeCut (b : Branch) (bs : List Branch) : Nat := bs.foldl (fun m x => Nat.min m x.cut) b.cut

theorem foldl_min_le_init (bs : List Branch) : ∀ m : Nat,
    bs.foldl (fun m x => Nat.min m x.cut) m ≤ m := by
  induction bs with
  | nil => intro m; exact Nat.le_refl m
  | cons x xs ih =>
    intro m
    exact Nat.le_trans (ih (Nat.min m x.cut)) (Nat.min_le_left _ _)

theorem foldl_min_le_mem (bs : List Branch) : ∀ (m : Nat) (y : Branch), y ∈ bs →
    bs.foldl (fun m x => Nat.min m x.cut) m ≤ y.cut := by
  induction bs with
  | nil => intro m y hy; simp at hy
  | cons x xs ih =>
    intro m y hy
    simp only [List.foldl_cons]
    cases List.mem_cons.mp hy with
    | inl e =>
      subst e
      exact Nat.le_trans (foldl_min_le_init xs _) (Nat.min_le_right _ _)
    | inr hm => exact ih _ y hm

theorem foldl_min_attained (bs : List Branch) : ∀ (b : Branch),
    ∃ y, (y = b ∨ y ∈ bs) ∧ bs.foldl (fun m x => Nat.min m x.cut) b.cut = y.cut := by
  induction bs with
  | nil => intro b; exact ⟨b, Or.inl rfl, rfl⟩
  | cons x xs ih =>
    intro b
    simp only [List.foldl_cons]
    by_cases hle : b.cut ≤ x.cut
    · have hmin : Nat.min b.cut x.cut = b.cut := Nat.min_eq_left hle
      rw [hmin]
      obtain ⟨y, hy, he⟩ := ih b
      refine ⟨y, ?_, he⟩
      cases hy with
      | inl h => exact Or.inl h
      | inr h => exact Or.inr (List.mem_cons_of_mem _ h)
    · have hmin : Nat.min b.cut x.cut = x.cut := Nat.min_eq_right (by omega)
      rw [hmin]
      obtain ⟨y, hy, he⟩ := ih x
      refine ⟨y, Or.inr ?_, he⟩
      cases hy with
      | inl h => subst h; exact List.mem_cons_self
      | inr h => exact List.mem_cons_of_mem _ h

theorem treeCut_le (b : Branch) (bs : List Branch) (y : Branch) (hy : y ∈ b :: bs) :
    treeCut b bs ≤ y.cut := by
  cases List.mem_cons.mp hy with
  | inl e => subst e; exact foldl_min_le_init bs _
  | inr hm => exact foldl_min_le_mem bs _ y hm

/-- **THEOREM II-3 (`radix_tree_cut_exact`, Upper == Lower).** Layer `L` of a radix node (or beam
fork) shared by the branches `b :: bs` is base for EVERY branch IFF `L ≤ treeCut b bs = min cut`. -/
theorem radix_tree_cut_exact (b : Branch) (bs : List Branch) (L : Nat) :
    (∀ y ∈ b :: bs, y.touched L = false) ↔ L ≤ treeCut b bs := by
  constructor
  · intro h
    obtain ⟨y, hy, he⟩ := foldl_min_attained bs b
    have hmem : y ∈ b :: bs := by
      cases hy with
      | inl e => subst e; exact List.mem_cons_self
      | inr h => exact List.mem_cons_of_mem _ h
    have := (kv_untouched_iff y.lstar y.kvT L).1 (h y hmem)
    simp only [treeCut]
    rw [he]
    exact this
  · intro hL y hy
    exact (kv_untouched_iff y.lstar y.kvT L).2 (Nat.le_trans hL (treeCut_le b bs y hy))

/-- **THEOREM II-4 (sharpness at the node).** Some branch is touched one layer past the node cut. -/
theorem radix_tree_cut_sharp (b : Branch) (bs : List Branch) :
    ∃ y ∈ b :: bs, y.touched (treeCut b bs + 1) = true := by
  obtain ⟨y, hy, he⟩ := foldl_min_attained bs b
  refine ⟨y, ?_, ?_⟩
  · cases hy with
    | inl e => subst e; exact List.mem_cons_self
    | inr h => exact List.mem_cons_of_mem _ h
  · simp only [treeCut]
    rw [he]
    exact kv_touched_past_cut y.lstar y.kvT

/-- **COUNTERMODEL II-C1 (`layer_cut_overreach`).** Default targets `(q_proj, v_proj, o_proj)`,
`l* = 2`: layer 3 is touched. With `o_proj` only, layer 3 is base and layer 4 is touched. A cut at
"first adapter layer + 1" is stale by one layer under `v_proj` targeting. -/
theorem layer_cut_overreach :
    kvTouched 2 true 3 = true ∧ kvTouched 2 false 3 = false ∧ kvTouched 2 false 4 = true ∧
    safeCut 2 true = 2 ∧ safeCut 2 false = 3 := by decide

/-- **COUNTERMODEL II-C2 (`lowered_lstar_unsalted_stale`).** A block cached unsalted as "frozen" at
layer 48 under `l* = 55` is touched once a request lowers `l*` to 40 (`max(ctx, config)` per
request), so the cut must be part of the key. -/
theorem lowered_lstar_unsalted_stale :
    kvTouched 55 true 48 = false ∧ kvTouched 40 true 48 = true ∧
    kvTouched 5 false 4 = false ∧ kvTouched 2 false 4 = true := by decide

/-- **Witness II-W1 (mixed radix node: `(2,T) (5,F) (3,T) (4,F)` shares exactly layers `0..2`).** -/
theorem witness_radix_a :
    treeCut ⟨2, true⟩ [⟨5, false⟩, ⟨3, true⟩, ⟨4, false⟩] = 2 ∧
    (∀ y ∈ [(⟨2, true⟩ : Branch), ⟨5, false⟩, ⟨3, true⟩, ⟨4, false⟩], y.touched 2 = false) ∧
    (⟨2, true⟩ : Branch).touched 3 = true := by decide

/-- **Witness II-W2 (beam fork with effective `l*` 2 and 5, K/V not targeted: shares `0..3`).** -/
theorem witness_radix_b :
    treeCut ⟨5, false⟩ [⟨2, false⟩] = 3 ∧
    (⟨2, false⟩ : Branch).touched 3 = false ∧ (⟨5, false⟩ : Branch).touched 3 = false ∧
    (⟨2, false⟩ : Branch).touched 4 = true ∧ (⟨5, false⟩ : Branch).touched 6 = false := by decide

/-! ## Part III — Canonical effective-set digest keys -/

/-- Choice-free Boolean list membership. -/
def memB (k : Nat) : List Nat → Bool
  | [] => false
  | x :: xs => Nat.beq k x || memB k xs

theorem memB_iff (k : Nat) : ∀ l : List Nat, memB k l = true ↔ k ∈ l
  | [] => by simp [memB]
  | x :: xs => by
    simp only [memB, Bool.or_eq_true, List.mem_cons, memB_iff k xs, Nat.beq_eq]

/-- A skill is effective for a request iff it is gated open for the request AND live. -/
def eff (live gates : List Nat) (k : Nat) : Bool := memB k gates && memB k live

theorem eff_true_iff (live gates : List Nat) (k : Nat) :
    eff live gates k = true ↔ k ∈ gates ∧ k ∈ live := by
  simp only [eff, Bool.and_eq_true, memB_iff]

/-- `[k, k+1, ..., k+n-1]`, built without `List.range`. -/
def ascFrom (k : Nat) : Nat → List Nat
  | 0 => []
  | n + 1 => k :: ascFrom (k + 1) n

theorem mem_ascFrom : ∀ (n k x : Nat), x ∈ ascFrom k n ↔ k ≤ x ∧ x < k + n
  | 0, k, x => by
    constructor
    · intro h; exact absurd h List.not_mem_nil
    · intro h; exact absurd h.2 (Nat.not_lt.2 h.1)
  | n + 1, k, x => by
    simp only [ascFrom, List.mem_cons, mem_ascFrom n (k + 1) x]
    constructor
    · intro h
      cases h with
      | inl e => rw [e]; exact ⟨Nat.le_refl _, Nat.lt_add_of_pos_right (Nat.succ_pos n)⟩
      | inr h =>
        refine ⟨Nat.le_of_succ_le h.1, ?_⟩
        have := h.2
        rw [Nat.add_assoc, Nat.add_comm 1 n] at this
        exact this
    · intro h
      match Nat.decEq x k with
      | isTrue e => exact Or.inl e
      | isFalse ne =>
        refine Or.inr ⟨Nat.lt_of_le_of_ne h.1 (fun e => ne e.symm), ?_⟩
        have := h.2
        rw [Nat.add_assoc, Nat.add_comm 1 n]
        exact this

theorem ascFrom_sorted : ∀ (n k : Nat), (ascFrom k n).Pairwise (· < ·)
  | 0, _ => List.Pairwise.nil
  | n + 1, k => by
    simp only [ascFrom]
    rw [List.pairwise_cons]
    refine ⟨?_, ascFrom_sorted n (k + 1)⟩
    intro a ha
    exact ((mem_ascFrom n (k + 1) a).1 ha).1

/-- Largest gate id. -/
def gmax : List Nat → Nat
  | [] => 0
  | x :: xs => Nat.max x (gmax xs)

theorem le_gmax : ∀ (gs : List Nat) (k : Nat), k ∈ gs → k ≤ gmax gs
  | [], k, hk => by simp at hk
  | x :: xs, k, hk => by
    simp only [gmax]
    cases List.mem_cons.mp hk with
    | inl e => subst e; exact Nat.le_max_left _ _
    | inr hm => exact Nat.le_trans (le_gmax xs k hm) (Nat.le_max_right _ _)

/-- The canonical effective set: a strictly increasing list of skill ids, independent of the order
of the live list (enrollment order) and of the gate list. -/
def canon (live gates : List Nat) : List Nat := (ascFrom 0 (gmax gates + 1)).filter (eff live gates)

theorem mem_canon (live gates : List Nat) (k : Nat) :
    k ∈ canon live gates ↔ eff live gates k = true := by
  simp only [canon, List.mem_filter, mem_ascFrom]
  constructor
  · intro h; exact h.2
  · intro h
    refine ⟨?_, h⟩
    have hg : k ∈ gates := ((eff_true_iff live gates k).1 h).1
    exact ⟨Nat.zero_le _, by rw [Nat.zero_add]; exact Nat.lt_succ_of_le (le_gmax gates k hg)⟩

theorem canon_sorted (live gates : List Nat) : (canon live gates).Pairwise (· < ·) :=
  List.Pairwise.filter _ (ascFrom_sorted _ 0)

/-- Two strictly increasing lists with the same members are equal. -/
theorem sorted_ext : ∀ (l1 l2 : List Nat), l1.Pairwise (· < ·) → l2.Pairwise (· < ·) →
    (∀ x, x ∈ l1 ↔ x ∈ l2) → l1 = l2
  | [], [], _, _, _ => rfl
  | [], y :: _, _, _, h => by
    exact absurd ((h y).2 List.mem_cons_self) List.not_mem_nil
  | x :: _, [], _, _, h => by
    exact absurd ((h x).1 List.mem_cons_self) List.not_mem_nil
  | x :: xs, y :: ys, h1, h2, h => by
    rw [List.pairwise_cons] at h1 h2
    have hxy : x = y := by
      have hx := (h x).1 List.mem_cons_self
      have hy := (h y).2 List.mem_cons_self
      cases List.mem_cons.mp hx with
      | inl e => exact e
      | inr hx' =>
        cases List.mem_cons.mp hy with
        | inl e => exact e.symm
        | inr hy' =>
          exact absurd (h2.1 x hx') (Nat.lt_asymm (h1.1 y hy'))
    subst hxy
    have htail : ∀ z, z ∈ xs ↔ z ∈ ys := by
      intro z
      constructor
      · intro hz
        have hz' := (h z).1 (List.mem_cons_of_mem _ hz)
        cases List.mem_cons.mp hz' with
        | inl e =>
          have hlt := h1.1 z hz
          rw [e] at hlt
          exact absurd hlt (Nat.lt_irrefl _)
        | inr m => exact m
      · intro hz
        have hz' := (h z).2 (List.mem_cons_of_mem _ hz)
        cases List.mem_cons.mp hz' with
        | inl e =>
          have hlt := h2.1 z hz
          rw [e] at hlt
          exact absurd hlt (Nat.lt_irrefl _)
        | inr m => exact m
    rw [sorted_ext xs ys h1.2 h2.2 htail]

/-- **THEOREM III-1 (`canon_eq_iff`).** Canonical effective sets agree IFF the effective-set
predicates agree. -/
theorem canon_eq_iff (l1 g1 l2 g2 : List Nat) :
    canon l1 g1 = canon l2 g2 ↔ eff l1 g1 = eff l2 g2 := by
  constructor
  · intro h
    funext k
    cases h1 : eff l1 g1 k <;> cases h2 : eff l2 g2 k
    · rfl
    · have := (mem_canon l2 g2 k).2 h2
      rw [← h, mem_canon] at this
      rw [h1] at this
      exact this
    · have := (mem_canon l1 g1 k).2 h1
      rw [h, mem_canon] at this
      rw [h2] at this
      exact this.symm
    · rfl
  · intro h
    apply sorted_ext _ _ (canon_sorted l1 g1) (canon_sorted l2 g2)
    intro x
    rw [mem_canon, mem_canon, h]

/-- **THEOREM III-2 (`canon_perm_invariant`, `k!`).** The canonical effective set is invariant under
every reordering of the live list (all `k!` enrollment orders) and of the gate list. -/
theorem canon_perm_invariant {l1 l2 g1 g2 : List Nat} (hl : l1.Perm l2) (hg : g1.Perm g2) :
    canon l1 g1 = canon l2 g2 := by
  apply (canon_eq_iff l1 g1 l2 g2).2
  funext k
  cases h1 : eff l1 g1 k <;> cases h2 : eff l2 g2 k
  · rfl
  · have := (eff_true_iff l2 g2 k).1 h2
    have h' := (eff_true_iff l1 g1 k).2 ⟨hg.mem_iff.2 this.1, hl.mem_iff.2 this.2⟩
    rw [h1] at h'
    exact h'
  · have := (eff_true_iff l1 g1 k).1 h1
    have h' := (eff_true_iff l2 g2 k).2 ⟨hg.mem_iff.1 this.1, hl.mem_iff.1 this.2⟩
    rw [h2] at h'
    exact h'.symm
  · rfl

/-- Effective content map: a skill's content version if it is effective, else nothing. -/
def effv (live : List Nat) (ver : Nat → Nat) (gates : List Nat) (k : Nat) : Option Nat :=
  if eff live gates k then some (ver k) else none

/-- The digest key: canonical effective set with per-skill content digests. -/
def dkey (dig : Nat → Nat) (live : List Nat) (ver : Nat → Nat) (gates : List Nat) :
    List (Nat × Nat) :=
  (canon live gates).map (fun k => (k, dig (ver k)))

/-- A name-only key (no content digests), as an engine-side integer adapter id would give. -/
def nameKey (live gates : List Nat) : List Nat := canon live gates

theorem map_eq_at {α β : Type} {f f' : α → β} : ∀ (l : List α) (k : α),
    l.map f = l.map f' → k ∈ l → f k = f' k
  | [], _, _, hk => by simp at hk
  | x :: xs, k, h, hk => by
    simp only [List.map_cons, List.cons.injEq] at h
    cases List.mem_cons.mp hk with
    | inl e => subst e; exact h.1
    | inr m => exact map_eq_at xs k h.2 m

theorem dkey_fst (dig : Nat → Nat) (live : List Nat) (ver : Nat → Nat) (gates : List Nat) :
    (dkey dig live ver gates).map Prod.fst = canon live gates := by
  simp [dkey, Function.comp_def]

/-- Trace-pinned digest collision between two concrete effective skill maps `(v1, v2)` on
effective skill set `canon l2 g2` (zero global injectivity hypothesis, zero Pigeonhole collapse). -/
def KeyCollision (dig : Nat → Nat) (v1 v2 : Nat → Nat) (l2 g2 : List Nat) : Prop :=
  ∃ k ∈ canon l2 g2, v1 k ≠ v2 k ∧ dig (v1 k) = dig (v2 k)

/-- **THEOREM III-3 (`digest_key_sound`, trace-pinned collision extraction).**
For ANY digest function `dig` (including fixed-width SHA-256 — ZERO global injectivity hypothesis!),
equal digest keys either force equal effective content maps OR exhibit a concrete effective skill
`k ∈ canon l2 g2` whose distinct content versions collide (`v1 k ≠ v2 k ∧ dig (v1 k) = dig (v2 k)`). -/
theorem digest_key_sound (dig : Nat → Nat)
    (l1 l2 : List Nat) (v1 v2 : Nat → Nat) (g1 g2 : List Nat)
    (h : dkey dig l1 v1 g1 = dkey dig l2 v2 g2) :
    effv l1 v1 g1 = effv l2 v2 g2 ∨ KeyCollision dig v1 v2 l2 g2 := by
  have hc : canon l1 g1 = canon l2 g2 := by
    rw [← dkey_fst dig l1 v1 g1, ← dkey_fst dig l2 v2 g2, h]
  have he : eff l1 g1 = eff l2 g2 := (canon_eq_iff l1 g1 l2 g2).1 hc
  have h' : (canon l2 g2).map (fun k => (k, dig (v1 k))) =
      (canon l2 g2).map (fun k => (k, dig (v2 k))) := by
    have := h
    simp only [dkey] at this
    rw [hc] at this
    exact this
  by_cases hdiff : ∃ k ∈ canon l2 g2, v1 k ≠ v2 k
  · right
    obtain ⟨k, hm, hne⟩ := hdiff
    have hp := map_eq_at _ k h' hm
    simp only [Prod.mk.injEq] at hp
    exact ⟨k, hm, hne, hp.2⟩
  · left
    funext k
    unfold effv
    rw [he]
    cases hk : eff l2 g2 k
    · rfl
    · have hm : k ∈ canon l2 g2 := (mem_canon l2 g2 k).2 hk
      have hveq : v1 k = v2 k := by
        by_cases hne : v1 k = v2 k
        · exact hne
        · exact absurd ⟨k, hm, hne⟩ hdiff
      simp only [ite_true, hveq]

/-- **THEOREM III-4 (completeness).** Equal effective content maps give equal digest keys, for any
digest. Together with III-3 the digest key is exact up to an explicit digest collision. -/
theorem digest_key_complete (dig : Nat → Nat) (l1 l2 : List Nat) (v1 v2 : Nat → Nat)
    (g1 g2 : List Nat) (h : effv l1 v1 g1 = effv l2 v2 g2) :
    dkey dig l1 v1 g1 = dkey dig l2 v2 g2 := by
  have he : eff l1 g1 = eff l2 g2 := by
    funext k
    have hk := congrFun h k
    unfold effv at hk
    cases h1 : eff l1 g1 k <;> cases h2 : eff l2 g2 k <;> simp [h1, h2] at hk ⊢
  have hc : canon l1 g1 = canon l2 g2 := (canon_eq_iff l1 g1 l2 g2).2 he
  unfold dkey
  rw [hc]
  apply List.map_congr_left
  intro k hk
  have hk2 := (mem_canon l2 g2 k).1 hk
  have hk1 : eff l1 g1 k = true := by rw [he]; exact hk2
  have := congrFun h k
  simp only [effv, hk1, hk2, ite_true, Option.some.injEq] at this
  rw [this]

/-- **THEOREM III-4b (`digest_key_exact`, trace-pinned collision extraction).** -/
theorem digest_key_exact (dig : Nat → Nat)
    (l1 l2 : List Nat) (v1 v2 : Nat → Nat) (g1 g2 : List Nat) :
    (dkey dig l1 v1 g1 = dkey dig l2 v2 g2 →
      effv l1 v1 g1 = effv l2 v2 g2 ∨ KeyCollision dig v1 v2 l2 g2) ∧
    (effv l1 v1 g1 = effv l2 v2 g2 → dkey dig l1 v1 g1 = dkey dig l2 v2 g2) :=
  ⟨digest_key_sound dig l1 l2 v1 v2 g1 g2, digest_key_complete dig l1 l2 v1 v2 g1 g2⟩

/-- **THEOREM III-5 (`k!` invariance of the digest key).** -/
theorem dkey_perm_invariant (dig : Nat → Nat) {l1 l2 : List Nat} (ver : Nat → Nat)
    {g1 g2 : List Nat} (hl : l1.Perm l2) (hg : g1.Perm g2) :
    dkey dig l1 ver g1 = dkey dig l2 ver g2 := by
  unfold dkey
  rw [canon_perm_invariant hl hg]

/-- The witness digest `x ↦ 2x + 1` is injective. -/
def wdig (x : Nat) : Nat := 2 * x + 1

theorem wdig_inj : ∀ x y, wdig x = wdig y → x = y := by
  intro x y h
  simp only [wdig] at h
  omega

def ver0 : Nat → Nat := fun _ => 0
/-- In-place refit of skill 1 under the same id. -/
def verRefit : Nat → Nat := fun k => if k = 1 then 1 else 0

/-- **COUNTERMODEL III-C1 (`name_key_aliasing`).** After an in-place refit of skill 1 the name key is
unchanged, the effective content differs, and the digest key separates the two states. -/
theorem name_key_aliasing :
    nameKey [1, 2] [1] = nameKey [1, 2] [1] ∧
    effv [1, 2] ver0 [1] 1 ≠ effv [1, 2] verRefit [1] 1 ∧
    dkey wdig [1, 2] ver0 [1] ≠ dkey wdig [1, 2] verRefit [1] := by decide

/-- **Witness III-W1 (`k!`: all six enrollment orders of `{1, 2, 3}` give one digest key).** -/
theorem witness_kfact_orders :
    dkey wdig [1, 2, 3] ver0 [3, 1] = [(1, 1), (3, 1)] ∧
    dkey wdig [1, 3, 2] ver0 [3, 1] = [(1, 1), (3, 1)] ∧
    dkey wdig [2, 1, 3] ver0 [3, 1] = [(1, 1), (3, 1)] ∧
    dkey wdig [2, 3, 1] ver0 [3, 1] = [(1, 1), (3, 1)] ∧
    dkey wdig [3, 1, 2] ver0 [3, 1] = [(1, 1), (3, 1)] ∧
    dkey wdig [3, 2, 1] ver0 [3, 1] = [(1, 1), (3, 1)] := by decide

/-- **Witness III-W2 (gate order and unrelated skills do not change the key; a refit does).** -/
theorem witness_digest_key :
    dkey wdig [4, 1] ver0 [1, 2] = dkey wdig [1, 7, 4] ver0 [2, 1] ∧
    dkey wdig [1] verRefit [1] = [(1, 3)] ∧
    dkey wdig [1] ver0 [1] = [(1, 1)] := by decide

/-! ### Radix keys -/

/-- Radix key of layer `L` for a branch: below the cut the node is shared across every skill set
(`none`); above it the key carries the cut configuration and the digest key. -/
def radixKey (dig : Nat → Nat) (b : Branch) (live : List Nat) (ver : Nat → Nat) (gates : List Nat)
    (L : Nat) : Option (Branch × List (Nat × Nat)) :=
  if b.touched L then some (b, dkey dig live ver gates) else none

/-- Layer KV of a request: base below the touched layers, else any function of the branch, the
layer and the effective content map. -/
def kvAt (B : Branch → Nat → (Nat → Option Nat) → List Nat) (base : Nat → List Nat)
    (b : Branch) (live : List Nat) (ver : Nat → Nat) (gates : List Nat) (L : Nat) : List Nat :=
  if b.touched L then B b L (effv live ver gates) else base L

/-- **THEOREM III-6 (`radix_key_sound`, trace-pinned collision extraction).**
Equal radix keys give equal layer KV for every body and every base, OR exhibit a trace-pinned
collision `KeyCollision dig v1 v2 l2 g2` (zero global injectivity hypothesis!). -/
theorem radix_key_sound (dig : Nat → Nat)
    (b1 b2 : Branch) (l1 l2 : List Nat) (v1 v2 : Nat → Nat) (g1 g2 : List Nat) (L : Nat)
    (h : radixKey dig b1 l1 v1 g1 L = radixKey dig b2 l2 v2 g2 L)
    (B : Branch → Nat → (Nat → Option Nat) → List Nat) (base : Nat → List Nat) :
    kvAt B base b1 l1 v1 g1 L = kvAt B base b2 l2 v2 g2 L ∨ KeyCollision dig v1 v2 l2 g2 := by
  unfold radixKey at h
  unfold kvAt
  cases t1 : b1.touched L <;> cases t2 : b2.touched L <;> simp [t1, t2] at h ⊢
  obtain ⟨hb, hk⟩ := h
  subst hb
  rcases digest_key_sound dig l1 l2 v1 v2 g1 g2 hk with he | hcol
  · exact Or.inl (by rw [he])
  · exact Or.inr hcol

/-- **THEOREM III-7 (`radix_key_shares_below_cut`).** At every layer `≤ cut` the radix key is the
same for every skill set, every content version and every gate list, so those blocks dedup. -/
theorem radix_key_shares_below_cut (dig : Nat → Nat) (b : Branch) (l1 l2 : List Nat)
    (v1 v2 : Nat → Nat) (g1 g2 : List Nat) (L : Nat) (hL : L ≤ b.cut) :
    radixKey dig b l1 v1 g1 L = radixKey dig b l2 v2 g2 L := by
  have : b.touched L = false := (kv_untouched_iff b.lstar b.kvT L).2 hL
  simp [radixKey, this]

/-- **Witness III-W3.** Below the cut two tenants with disjoint skills share the node; above it the
keys separate. -/
theorem witness_radix_key :
    radixKey wdig ⟨2, true⟩ [1] ver0 [1] 2 = radixKey wdig ⟨2, true⟩ [2] verRefit [2] 2 ∧
    radixKey wdig ⟨2, true⟩ [1] ver0 [1] 3 ≠ radixKey wdig ⟨2, true⟩ [2] ver0 [2] 3 ∧
    radixKey wdig ⟨2, true⟩ [1] ver0 [1] 3 ≠ radixKey wdig ⟨2, true⟩ [1] verRefit [1] 3 := by
  decide

/-! ## Part IV — Disaggregated prefill/decode: node-local counters vs. the digest-key fence -/

/-- A node's registry: a node-local generation counter (`_state_epoch`), the live skill list in
enrollment order, and each skill's content version. -/
structure Node where
  gen : Nat
  live : List Nat
  ver : Nat → Nat

inductive Edit where
  | enroll (k : Nat)
  | excise (k : Nat)
  | refit (k : Nat)
  deriving DecidableEq, Repr

/-- Every edit bumps the node-local counter, as `enroll_sidecar` / `hot_excise` do. A refit replaces
a skill's content under the same id. -/
def applyEdit (n : Node) : Edit → Node
  | .enroll k => ⟨n.gen + 1, k :: n.live, n.ver⟩
  | .excise k => ⟨n.gen + 1, n.live.filter (fun j => j != k), n.ver⟩
  | .refit k => ⟨n.gen + 1, n.live, fun j => if j = k then n.ver j + 1 else n.ver j⟩

/-- A KV block with its fence metadata: the pinned node-local counter and the pinned digest key. -/
structure Blk where
  gen : Nat
  key : List (Nat × Nat)
  data : List Nat
  deriving DecidableEq, Repr

/-- A cluster: per-node registries, per-node device KV slots and per-node host swap slots. -/
structure Cluster where
  nodes : Nat → Node
  slot : Nat → Option Blk
  host : Nat → Option Blk

def upd {α : Type} (f : Nat → α) (n : Nat) (v : α) : Nat → α := fun m => if m = n then v else f m

/-- Cluster commands: control-plane edits, prefill, RDMA transfer, host swap and serve. -/
inductive Cmd where
  | edit (n : Nat) (e : Edit)
  | prefill (n : Nat)
  | transfer (src dst : Nat)
  | swapOut (n : Nat)
  | swapIn (n : Nat)
  | serve (n : Nat)
  deriving DecidableEq, Repr

/-- The request served by the cluster: its gates, a KV body (any function of the effective content
map) and the digest. -/
structure Req where
  gates : List Nat
  body : (Nat → Option Nat) → List Nat
  dig : Nat → Nat

/-- Cold KV on a node: recompute from that node's current effective content map. -/
def coldOn (q : Req) (n : Node) : List Nat := q.body (effv n.live n.ver q.gates)

/-- The node's current digest key for the request. -/
def keyOn (q : Req) (n : Node) : List (Nat × Nat) := dkey q.dig n.live n.ver q.gates

/-- A reuse fence decides, from a block's metadata and the reader's registry, whether to reuse. -/
abbrev Fence := Blk → Node → Bool

/-- Node-local generation fence. -/
def epochFence : Fence := fun b n => decide (b.gen = n.gen)

/-- Digest-key fence. -/
def digestFence (q : Req) : Fence := fun b n => decide (b.key = keyOn q n)

/-- What `serve n` returns: the cached block if the fence accepts, else a Cold recompute. -/
def served (q : Req) (F : Fence) (c : Cluster) (i : Nat) : List Nat :=
  match c.slot i with
  | some b => if F b (c.nodes i) then b.data else coldOn q (c.nodes i)
  | none => coldOn q (c.nodes i)

/-- The block a prefill on registry `n` produces. -/
def mkBlk (q : Req) (n : Node) : Blk := ⟨n.gen, keyOn q n, coldOn q n⟩

def step (q : Req) (c : Cluster) : Cmd → Cluster
  | .edit i e => ⟨upd c.nodes i (applyEdit (c.nodes i) e), c.slot, c.host⟩
  | .prefill i => ⟨c.nodes, upd c.slot i (some (mkBlk q (c.nodes i))), c.host⟩
  | .transfer s d => ⟨c.nodes, upd c.slot d (c.slot s), c.host⟩
  | .swapOut i => ⟨c.nodes, upd c.slot i none, upd c.host i (c.slot i)⟩
  | .swapIn i => ⟨c.nodes, upd c.slot i (c.host i), upd c.host i none⟩
  | .serve _ => c

/-- A serve event: the node that served, its registry at the serve instant, and the reply. -/
structure Event where
  node : Nat
  reg : Node
  reply : List Nat

def emit (q : Req) (F : Fence) (c : Cluster) : Cmd → List Event
  | .serve i => [⟨i, c.nodes i, served q F c i⟩]
  | _ => []

/-- Run a command trace, collecting serve events. -/
def runEv (q : Req) (F : Fence) : Cluster → List Cmd → List Event
  | _, [] => []
  | c, x :: xs => emit q F c x ++ runEv q F (step q c x) xs

/-- Exact finite list of node registries on which `.prefill i` executes along trace `(c, xs)`. -/
def prefillNodes (q : Req) : Cluster → List Cmd → List Node
  | _, [] => []
  | c, .prefill i :: xs => c.nodes i :: prefillNodes q (step q c (.prefill i)) xs
  | c, x :: xs => prefillNodes q (step q c x) xs

/-- Invariant (trace-pinned provenance): every stored block (device or host) was produced from a
concrete provenance registry `p ∈ provs` (`b.key = keyOn q p ∧ b.data = coldOn q p`). -/
def Good (q : Req) (provs : List Node) (c : Cluster) : Prop :=
  ∀ (i : Nat) (b : Blk), (c.slot i = some b ∨ c.host i = some b) →
    ∃ p ∈ provs, b.key = keyOn q p ∧ b.data = coldOn q p

theorem good_empty (q : Req) (provs : List Node) (nodes : Nat → Node) :
    Good q provs ⟨nodes, fun _ => none, fun _ => none⟩ := by
  intro i b hb
  simp at hb

theorem upd_some {α : Type} (f : Nat → Option α) (i m : Nat) (v : Option α) (b : α)
    (h : upd f i v m = some b) : v = some b ∨ f m = some b := by
  unfold upd at h
  by_cases hm : m = i
  · simp [hm] at h; exact Or.inl h
  · simp [hm] at h; exact Or.inr h

theorem upd_none_some {α : Type} (f : Nat → Option α) (i m : Nat) (b : α)
    (h : upd f i none m = some b) : f m = some b := by
  rcases upd_some f i m none b h with h' | h'
  · cases h'
  · exact h'

/-- **Lemma IV-1.** Every command preserves trace-pinned block provenance, extending `provs` ONLY
with the exact prefilling node registry on `.prefill i` (zero global injectivity hypothesis!). -/
theorem step_good (q : Req) (provs : List Node) (c : Cluster)
    (hc : Good q provs c) (x : Cmd) :
    Good q (match x with | .prefill i => c.nodes i :: provs | _ => provs) (step q c x) := by
  intro m b hb
  cases x with
  | edit i e => exact hc m b hb
  | prefill i =>
    simp only [step] at hb
    rcases hb with hb | hb
    · rcases upd_some _ _ _ _ _ hb with h | h
      · injection h with h
        subst h
        exact ⟨c.nodes i, List.mem_cons_self, rfl, rfl⟩
      · obtain ⟨p, hp, hk, hd⟩ := hc m b (Or.inl h)
        exact ⟨p, List.mem_cons_of_mem _ hp, hk, hd⟩
    · obtain ⟨p, hp, hk, hd⟩ := hc m b (Or.inr hb)
      exact ⟨p, List.mem_cons_of_mem _ hp, hk, hd⟩
  | transfer s d =>
    simp only [step] at hb
    rcases hb with hb | hb
    · rcases upd_some _ _ _ _ _ hb with h | h
      · exact hc s b (Or.inl h)
      · exact hc m b (Or.inl h)
    · exact hc m b (Or.inr hb)
  | swapOut i =>
    simp only [step] at hb
    rcases hb with hb | hb
    · exact hc m b (Or.inl (upd_none_some _ _ _ _ hb))
    · rcases upd_some _ _ _ _ _ hb with h | h
      · exact hc i b (Or.inl h)
      · exact hc m b (Or.inr h)
  | swapIn i =>
    simp only [step] at hb
    rcases hb with hb | hb
    · rcases upd_some _ _ _ _ _ hb with h | h
      · exact hc i b (Or.inr h)
      · exact hc m b (Or.inl h)
    · exact hc m b (Or.inr (upd_none_some _ _ _ _ hb))
  | serve i => exact hc m b hb

/-- **Lemma IV-2.** Under the provenance invariant the digest fence serves Cold KV OR exhibits a
trace-pinned digest collision between a provenance registry `p ∈ provs` and `c.nodes i`. -/
theorem served_cold (q : Req) (provs : List Node) (c : Cluster) (hc : Good q provs c) (i : Nat) :
    served q (digestFence q) c i = coldOn q (c.nodes i) ∨
      ∃ p ∈ provs, KeyCollision q.dig p.ver (c.nodes i).ver (c.nodes i).live q.gates := by
  unfold served
  cases hs : c.slot i with
  | none => exact Or.inl rfl
  | some b =>
    simp only []
    by_cases hk : b.key = keyOn q (c.nodes i)
    · simp only [digestFence, hk, decide_true, ite_true]
      obtain ⟨p, hp, hpk, hpd⟩ := hc i b (Or.inl hs)
      have hk' : dkey q.dig p.live p.ver q.gates =
          dkey q.dig (c.nodes i).live (c.nodes i).ver q.gates := hpk.symm.trans hk
      rcases digest_key_sound q.dig _ _ _ _ _ _ hk' with he | hcol
      · left
        rw [hpd]
        show q.body (effv p.live p.ver q.gates) =
          q.body (effv (c.nodes i).live (c.nodes i).ver q.gates)
        rw [he]
      · exact Or.inr ⟨p, hp, hcol⟩
    · simp [digestFence, hk]

/-- **THEOREM IV-3 (`pd_transfer_linearizable`, trace-pinned collision extraction).**
For EVERY trace of edits, prefills, RDMA transfers, host swap-outs / swap-ins and serves, on ANY
number of nodes and ANY digest `q.dig` (including fixed-width SHA-256 — ZERO global injectivity
hypothesis!), every reply served under the digest-key fence either equals the exact Cold KV of the
serving node's registry at the serve instant (`Hot == Cold`, `DelSHA == 0`) OR exhibits a
trace-pinned digest collision between an actual provenance/prefill registry
`p ∈ provs ++ prefillNodes q c xs` and `ev.reg` on an effective skill `k ∈ canon ev.reg.live q.gates`. -/
theorem pd_transfer_linearizable (q : Req) :
    ∀ (xs : List Cmd) (c : Cluster) (provs : List Node), Good q provs c →
      ∀ ev ∈ runEv q (digestFence q) c xs,
        ev.reply = coldOn q ev.reg ∨
          ∃ p ∈ provs ++ prefillNodes q c xs,
            KeyCollision q.dig p.ver ev.reg.ver ev.reg.live q.gates := by
  intro xs
  induction xs with
  | nil => intro c _ _ ev hev; simp [runEv] at hev
  | cons x xs ih =>
    intro c provs hc ev hev
    simp only [runEv, List.mem_append] at hev
    rcases hev with h | h
    · cases x with
      | serve i =>
        simp only [emit, List.mem_singleton] at h
        subst h
        rcases served_cold q provs c hc i with hok | ⟨p, hp, hcol⟩
        · exact Or.inl hok
        · exact Or.inr ⟨p, List.mem_append_left _ hp, hcol⟩
      | edit _ _ => simp [emit] at h
      | prefill _ => simp [emit] at h
      | transfer _ _ => simp [emit] at h
      | swapOut _ => simp [emit] at h
      | swapIn _ => simp [emit] at h
    · rcases ih (step q c x) _ (step_good q provs c hc x) ev h with hok | ⟨p, hp, hcol⟩
      · exact Or.inl hok
      · right
        refine ⟨p, ?_, hcol⟩
        cases x with
        | prefill i =>
          simp only [List.mem_append, List.mem_cons, prefillNodes] at hp ⊢
          rcases hp with (rfl | hp') | hp'
          · exact Or.inr (Or.inl rfl)
          · exact Or.inl hp'
          · exact Or.inr (Or.inr hp')
        | edit _ _ => exact hp
        | transfer _ _ => exact hp
        | swapOut _ => exact hp
        | swapIn _ => exact hp
        | serve _ => exact hp

/-- **THEOREM IV-4 (`pd_fence_exact`, trace-pinned collision extraction).**
For blocks built on registry `p` and read on registry `d` under ANY digest `dig`:
  (1) Equal digest keys force Cold to agree for EVERY body of EVERY type, OR yield a trace-pinned
      collision `KeyCollision dig p.ver d.ver d.live gates`.
  (2) If Cold agrees for every body, the digest keys are unconditionally equal. -/
theorem pd_fence_exact (gates : List Nat) (dig : Nat → Nat) (p d : Node) :
    (dkey dig p.live p.ver gates = dkey dig d.live d.ver gates →
      (∀ (β : Type) (B : (Nat → Option Nat) → β),
        B (effv p.live p.ver gates) = B (effv d.live d.ver gates)) ∨
        KeyCollision dig p.ver d.ver d.live gates) ∧
    ((∀ (β : Type) (B : (Nat → Option Nat) → β),
        B (effv p.live p.ver gates) = B (effv d.live d.ver gates)) →
      dkey dig p.live p.ver gates = dkey dig d.live d.ver gates) := by
  constructor
  · intro h
    rcases digest_key_sound dig _ _ _ _ _ _ h with he | hcol
    · exact Or.inl (fun _ _ => by rw [he])
    · exact Or.inr hcol
  · intro h
    exact digest_key_complete dig _ _ _ _ _ _ (h (Nat → Option Nat) id)

/-- **THEOREM IV-5 (`k!` invariance of the PD fence).** Registries reached through different
enrollment orders give the same key, so the fence never rejects a reordered but equal state. -/
theorem pd_key_perm_invariant (q : Req) (p d : Node) (hl : p.live.Perm d.live)
    (hv : p.ver = d.ver) : keyOn q p = keyOn q d := by
  unfold keyOn
  rw [hv]
  exact dkey_perm_invariant q.dig d.ver hl (List.Perm.refl _)

/-! ### Concrete countermodels and witnesses -/

def code : Option Nat → Nat
  | none => 0
  | some v => v + 1

/-- A probe body reading skills 1, 2, 3. -/
def probeBody : (Nat → Option Nat) → List Nat := fun e => [code (e 1), code (e 2), code (e 3)]

def reqG (gates : List Nat) : Req := ⟨gates, probeBody, wdig⟩

def node0 : Node := ⟨0, [], ver0⟩
def start : Cluster := ⟨fun _ => node0, fun _ => none, fun _ => none⟩

/-- P = node 0 enrolls skill 1, D = node 1 enrolls skill 2 (both reach counter 1), P prefills,
RDMA-transfers to D, D serves. -/
def pdTrace : List Cmd :=
  [.edit 0 (.enroll 1), .edit 1 (.enroll 2), .prefill 0, .transfer 0 1, .serve 1]

/-- **COUNTERMODEL IV-C1 (`pd_epoch_cross_node_unsound`).** The node-local counter fence accepts the
transferred block and serves KV built with skill 1, which is not live on D: `Hot ≠ Cold`. The
digest fence serves Cold. -/
theorem pd_epoch_cross_node_unsound :
    (runEv (reqG [1]) epochFence start pdTrace).map (·.reply) = [[1, 0, 0]] ∧
    (runEv (reqG [1]) epochFence start pdTrace).map (fun ev => coldOn (reqG [1]) ev.reg) =
      [[0, 0, 0]] ∧
    (runEv (reqG [1]) (digestFence (reqG [1])) start pdTrace).map (·.reply) = [[0, 0, 0]] := by
  decide

/-- One node with skill 1 live serves a skill-1 request; an unrelated skill 3 is enrolled between
prefill and serve. -/
def calmTrace : List Cmd := [.edit 0 (.enroll 1), .prefill 0, .edit 0 (.enroll 3), .serve 0]

/-- Did the fence reuse the cached block at the serve? -/
def reusedAt (F : Fence) (c : Cluster) (i : Nat) : Bool :=
  match c.slot i with
  | some b => F b (c.nodes i)
  | none => false

/-- Cluster state after a trace. -/
def runC (q : Req) (c : Cluster) (xs : List Cmd) : Cluster := xs.foldl (step q) c

/-- **COUNTERMODEL IV-C2 (`epoch_spurious_reject`).** On one node the counter fence discards an
exactly reusable block after an unrelated enrollment; the digest fence reuses it, and it is Cold. -/
theorem epoch_spurious_reject :
    reusedAt epochFence (runC (reqG [1]) start (calmTrace.take 3)) 0 = false ∧
    reusedAt (digestFence (reqG [1])) (runC (reqG [1]) start (calmTrace.take 3)) 0 = true ∧
    (runEv (reqG [1]) (digestFence (reqG [1])) start calmTrace).map (·.reply) = [[1, 0, 0]] ∧
    (runEv (reqG [1]) (digestFence (reqG [1])) start calmTrace).map
      (fun ev => coldOn (reqG [1]) ev.reg) = [[1, 0, 0]] := by
  decide

/-- Swap-out, excision while swapped, swap-in, serve on the decode node. -/
def swapTrace : List Cmd :=
  [.edit 1 (.enroll 1), .prefill 1, .swapOut 1, .edit 1 (.excise 1), .swapIn 1, .serve 1]

/-- Refit of skill 1 in place between prefill and serve, read through a name-only fence. -/
def refitTrace : List Cmd := [.edit 0 (.enroll 1), .prefill 0, .edit 0 (.refit 1), .serve 0]

/-- A name-only fence (canonical ids without content digests). -/
def nameFence (q : Req) : Fence := fun b n => decide (b.key.map Prod.fst = nameKey n.live q.gates)

/-- **COUNTERMODEL IV-C3 (`name_fence_refit_stale`).** After an in-place refit the name-only fence
reuses the old block: reply `[1, 0, 0]` vs Cold `[2, 0, 0]`. The digest fence serves Cold. -/
theorem name_fence_refit_stale :
    (runEv (reqG [1]) (nameFence (reqG [1])) start refitTrace).map (·.reply) = [[1, 0, 0]] ∧
    (runEv (reqG [1]) (nameFence (reqG [1])) start refitTrace).map
      (fun ev => coldOn (reqG [1]) ev.reg) = [[2, 0, 0]] ∧
    (runEv (reqG [1]) (digestFence (reqG [1])) start refitTrace).map (·.reply) = [[2, 0, 0]] := by
  decide

/-- An accept-everything fence (a swap-in that trusts its own bytes). -/
def trustFence : Fence := fun _ _ => true

/-- **Witness IV-W1 (swap-in across an excision).** Trusting the swapped-in bytes is stale; the
digest fence rejects them and serves Cold, as `pd_transfer_linearizable` guarantees. -/
theorem witness_pd_swap :
    (runEv (reqG [1]) trustFence start swapTrace).map (·.reply) = [[1, 0, 0]] ∧
    (runEv (reqG [1]) (digestFence (reqG [1])) start swapTrace).map (·.reply) = [[0, 0, 0]] ∧
    reusedAt (digestFence (reqG [1])) (runC (reqG [1]) start (swapTrace.take 5)) 1 = false := by
  decide

/-- Nodes 0 and 1 enroll `{1, 2}` in opposite orders; P prefills, RDMA-transfers, D serves. -/
def orderTrace : List Cmd :=
  [.edit 0 (.enroll 2), .edit 0 (.enroll 1), .edit 1 (.enroll 1), .edit 1 (.enroll 2),
   .edit 1 (.enroll 3), .prefill 0, .transfer 0 1, .serve 1]

/-- **Witness IV-W2 (`k!` transfer accepted).** Differently ordered registries (and an unrelated
extra skill on D, so the counters differ) accept the transferred block, and it is Cold. -/
theorem witness_pd_order_accept :
    reusedAt (digestFence (reqG [1, 2])) (runC (reqG [1, 2]) start (orderTrace.take 7)) 1 = true ∧
    reusedAt epochFence (runC (reqG [1, 2]) start (orderTrace.take 7)) 1 = false ∧
    (runEv (reqG [1, 2]) (digestFence (reqG [1, 2])) start orderTrace).map (·.reply) =
      [[1, 1, 0]] := by
  decide

/-- **Witness IV-W3 (a three-node trace with a replica).** P prefills, transfers to D and to replica
R; D excises skill 2; both D and R serve. D recomputes, R reuses; both are Cold. -/
def replicaTrace : List Cmd :=
  [.edit 0 (.enroll 1), .edit 0 (.enroll 2), .edit 1 (.enroll 2), .edit 1 (.enroll 1),
   .edit 2 (.enroll 1), .edit 2 (.enroll 2), .prefill 0, .transfer 0 1, .transfer 0 2,
   .edit 1 (.excise 2), .serve 1, .serve 2]

theorem witness_pd_replica :
    (runEv (reqG [1, 2]) (digestFence (reqG [1, 2])) start replicaTrace).map (·.reply) =
      [[1, 0, 0], [1, 1, 0]] ∧
    (runEv (reqG [1, 2]) (digestFence (reqG [1, 2])) start replicaTrace).map
      (fun ev => coldOn (reqG [1, 2]) ev.reg) = [[1, 0, 0], [1, 1, 0]] := by
  decide

end JubileeV9.M01

#print axioms JubileeV9.M01.cache_replay_iff
#print axioms JubileeV9.M01.kv_only_nullspace_obstruction
#print axioms JubileeV9.M01.layer_cut_checkpoint_exact
#print axioms JubileeV9.M01.checkpoint_replayable
#print axioms JubileeV9.M01.kv_plus_kernel_reconstructs
#print axioms JubileeV9.M01.witness_nullspace_a
#print axioms JubileeV9.M01.witness_cache_replay_iff
#print axioms JubileeV9.M01.prefix_token_contamination_wall
#print axioms JubileeV9.M01.kv_untouched_iff
#print axioms JubileeV9.M01.kv_touched_past_cut
#print axioms JubileeV9.M01.radix_tree_cut_exact
#print axioms JubileeV9.M01.radix_tree_cut_sharp
#print axioms JubileeV9.M01.layer_cut_overreach
#print axioms JubileeV9.M01.lowered_lstar_unsalted_stale
#print axioms JubileeV9.M01.canon_eq_iff
#print axioms JubileeV9.M01.canon_perm_invariant
#print axioms JubileeV9.M01.digest_key_sound
#print axioms JubileeV9.M01.digest_key_exact
#print axioms JubileeV9.M01.dkey_perm_invariant
#print axioms JubileeV9.M01.name_key_aliasing
#print axioms JubileeV9.M01.radix_key_sound
#print axioms JubileeV9.M01.radix_key_shares_below_cut
#print axioms JubileeV9.M01.pd_transfer_linearizable
#print axioms JubileeV9.M01.pd_fence_exact
#print axioms JubileeV9.M01.pd_key_perm_invariant
#print axioms JubileeV9.M01.pd_epoch_cross_node_unsound
#print axioms JubileeV9.M01.epoch_spurious_reject
#print axioms JubileeV9.M01.name_fence_refit_stale
#print axioms JubileeV9.M01.witness_pd_swap
#print axioms JubileeV9.M01.witness_pd_order_accept
#print axioms JubileeV9.M01.witness_pd_replica
