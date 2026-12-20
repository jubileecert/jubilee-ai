import Init

/-!
# V9-M04 — FlashAttention Split-KV / Varlen Base Drift, Exact-Z Half-Integer Rounding Cliffs
#          & Pinned BLOCK_KV Batch Parity (`V9M04PinnedAttentionDeterminismWall.lean`)

Domain F1 | Pure `Init` Lean 4.36.0 (`-DwarningAsError=true`)
Unifies Stage-1 Claude `F1-B06` (Split-K / ragged `varlen` batch-dependent reduction schedules)
and Track-B `F1-B04` (FlashDecoding dynamic `num_splits` drift amplified across Exact-Z half-integer
rounding cliffs, contractive-adapter impossibility wall, and pinned `BLOCK_KV` end-to-end parity).

## Module Structure
* **Part I   — Binary Reduction Trees, Scaled Kraft Uniqueness & Separating Combine (`avg2`).**
               Proves that full binary reduction trees are uniquely determined by their leaf-depth
               sequence (exact scaled Kraft identity in `Nat`), and that the discrete online-combine
               operator `avg2 a b = (a + b) / 2` separates EVERY pair of distinct `n`-leaf reduction
               trees via concrete dyadic impulse vectors.
* **Part II  — Split-KV & Ragged Varlen Non-Associativity Obstruction + Exact-Z Cliffs.**
               Proves `splitkv_tree_divergence_obstruction`: even with an exact 0-diff Jubilee delta,
               differing reduction trees between `B = 1` and `B = 16` (or between ragged `varlen`
               peer contexts at fixed `B = 2`) cross Exact-Z `rneDiv8` half-integer rounding cliffs
               and strictly flip downstream `argmax` decisions (shown for both dyadic combine `avg2`
               and magnitude-dependent exponent-grid rounding `fadd`).
* **Part III — Sharp `Upper == Lower` Characterization (`batch_invariant_iff_rowlocal`) &
               Proverbs 30 Impossibility Wall.**
               Proves that for any tree-separating base combine and any residual-injective adapter
               (covering `0`-diff, all monotone quantized adapters, and all P4 spectral-capped
               strictly contractive adapters on fixed-point grids), end-to-end `B = N == B = 1`
               parity holds for arbitrary inputs **IF AND ONLY IF** the base attention reduction
               tree is strictly row-local (independent of batch size, ragged peer lengths, and row
               slot). Proves the Proverbs 30 boundary: Jubilee alone cannot repair an unpinned
               external attention kernel.
* **Part IV  — Exact-Z `int64` SGMV Core Invariants.**
               Proves that Jubilee's `int64` SGMV accumulator is 100% reduction-tree / schedule
               invariant (`exactZ_int_tree_invariant`), `k!` enrollment-order invariant, preserves
               `Hot == Cold` (`DelSHA == 0`) with skip-not-multiply base-byte preservation (`-0.0`,
               `±∞`, NaN), and enforces sticky `C*` anti-resurrection.
* **Part V   — Pinned `BLOCK_KV` Tiling, Canonical Schedules & End-to-End Parity.**
               Proves `pinned_block_kv_end_to_end_parity`: pinning `BLOCK_KV` tile size, intra-tile
               schedule, and row-local reduction tree restores exact `0`-bit `B = 16 == B = 1`
               end-to-end parity across all `L` Transformer layers (frozen trunk `0..l*`, plastic
               Exact-Z SGMV `l > l*`, `k!`, `Hot == Cold`, sticky `C*`, and unconditional `SAFETY`
               veto dominance), plus the explicit Tier-A vs Tier-B Proverbs 30 separation theorem.
* **Part VI  — Concrete Non-Degenerate Realizability Witnesses (≥ 2 per main theorem).**
* **Part VII — `#print axioms` Verification Block.**

Pure `Init`: zero proof holes, zero custom axioms, zero compiled-evaluation shortcuts.
-/

set_option autoImplicit false

namespace JubileeV9.M04

/-! ============================================================================
    PART I — Binary Reduction Trees, Scaled Kraft Uniqueness & Separating Combine
    ============================================================================ -/

/-- Shape of a non-empty binary reduction tree over KV tiles or split-KV partial accumulators. -/
inductive TreeShape where
  | leaf : TreeShape
  | node : TreeShape → TreeShape → TreeShape
  deriving DecidableEq, Repr

/-- Number of input leaves (KV tiles / split blocks) consumed by a reduction tree. -/
def TreeShape.leaves : TreeShape → Nat
  | .leaf => 1
  | .node l r => l.leaves + r.leaves

/-- Maximum root-to-leaf depth of a reduction tree. -/
def TreeShape.height : TreeShape → Nat
  | .leaf => 0
  | .node l r => max l.height r.height + 1

/-- Left-to-right sequence of leaf depths in a binary reduction tree. -/
def TreeShape.depths : TreeShape → List Nat
  | .leaf => [0]
  | .node l r => (l.depths.map (· + 1)) ++ (r.depths.map (· + 1))

/-- **Theorem I-1.** Every binary reduction tree consumes at least one leaf. -/
theorem TreeShape.leaves_pos : ∀ t : TreeShape, 0 < t.leaves
  | .leaf => Nat.zero_lt_one
  | .node l r => Nat.add_pos_left l.leaves_pos r.leaves

/-- **Theorem I-2.** The leaf-depth list has length equal to the leaf count. -/
theorem TreeShape.depths_length : ∀ t : TreeShape, t.depths.length = t.leaves
  | .leaf => rfl
  | .node l r => by
    simp only [TreeShape.depths, TreeShape.leaves, List.length_append, List.length_map,
      TreeShape.depths_length l, TreeShape.depths_length r]

/-- **Theorem I-3.** Every leaf depth is bounded above by the tree height. -/
theorem TreeShape.depths_le_height : ∀ (t : TreeShape) (d : Nat), d ∈ t.depths → d ≤ t.height
  | .leaf, d, hd => by
    simp only [TreeShape.depths, List.mem_singleton] at hd
    subst hd
    exact Nat.le_refl 0
  | .node l r, d, hd => by
    simp only [TreeShape.depths, List.mem_append, List.mem_map] at hd
    rcases hd with ⟨d', hd', rfl⟩ | ⟨d', hd', rfl⟩
    · have hl := TreeShape.depths_le_height l d' hd'
      simp only [TreeShape.height]
      omega
    · have hr := TreeShape.depths_le_height r d' hd'
      simp only [TreeShape.height]
      omega

/-- Sum of a list of natural numbers (pure `Init`). -/
def nsum : List Nat → Nat
  | [] => 0
  | x :: xs => x + nsum xs

private theorem nsum_append : ∀ xs ys : List Nat, nsum (xs ++ ys) = nsum xs + nsum ys
  | [], ys => by simp [nsum]
  | x :: xs, ys => by
    simp only [List.cons_append, nsum, nsum_append xs ys]
    omega

/-- Integer-scaled Kraft sum `∑_{d ∈ ds} 2^(M - d)` in pure `Nat` (zero rationals needed). -/
def kraftSum (M : Nat) (ds : List Nat) : Nat :=
  nsum (ds.map fun d => 2 ^ (M - d))

private theorem kraftSum_append (M : Nat) (xs ys : List Nat) :
    kraftSum M (xs ++ ys) = kraftSum M xs + kraftSum M ys := by
  simp only [kraftSum, List.map_append, nsum_append]

private theorem kraftSum_shift (M : Nat) (ds : List Nat) :
    kraftSum (M + 1) (ds.map (· + 1)) = kraftSum M ds := by
  unfold kraftSum
  rw [List.map_map]
  have hfn : ((fun d : Nat => 2 ^ (M + 1 - d)) ∘ (· + 1)) = (fun d : Nat => 2 ^ (M - d)) := by
    funext d
    simp only [Function.comp_apply, Nat.succ_sub_succ_eq_sub]
  rw [hfn]

private theorem pow2_pos : ∀ k : Nat, 0 < 2 ^ k
  | 0 => Nat.zero_lt_one
  | k + 1 => by
    have ih := pow2_pos k
    simp only [Nat.pow_succ]
    omega

private theorem kraftSum_pos_of_ne_nil (M : Nat) :
    ∀ ds : List Nat, ds ≠ [] → 0 < kraftSum M ds
  | [], h => absurd rfl h
  | d :: _, _ => by
    simp only [kraftSum, List.map_cons, nsum]
    exact Nat.add_pos_left (pow2_pos (M - d)) _

/-- **Theorem I-4 (Exact Scaled Kraft Identity).** For every full binary reduction tree `t`
    and every `M ≥ t.height`, the scaled Kraft sum of `t.depths` equals `2 ^ M` identically. -/
theorem kraftSum_tree : ∀ (t : TreeShape) (M : Nat), t.height ≤ M → kraftSum M t.depths = 2 ^ M
  | .leaf, M, _ => by
    simp [kraftSum, TreeShape.depths, nsum]
  | .node l r, M, hM => by
    cases M with
    | zero =>
      simp only [TreeShape.height] at hM
      omega
    | succ M' =>
      simp only [TreeShape.height] at hM
      have hl : l.height ≤ M' := by omega
      have hr : r.height ≤ M' := by omega
      simp only [TreeShape.depths]
      rw [kraftSum_append, kraftSum_shift, kraftSum_shift,
        kraftSum_tree l M' hl, kraftSum_tree r M' hr]
      simp only [Nat.pow_succ]
      omega

private theorem map_succ_injective {xs ys : List Nat}
    (h : xs.map (· + 1) = ys.map (· + 1)) : xs = ys := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons _ _ => simp at h
  | cons x xs ih =>
    cases ys with
    | nil => simp at h
    | cons y ys =>
      simp only [List.map_cons, List.cons.injEq] at h
      have hxy : x = y := by omega
      subst hxy
      exact congrArg (x :: ·) (ih h.2)

private theorem append_prefix_split {α : Type} {a b c d : List α}
    (h : a ++ b = c ++ d) (hlt : a.length < c.length) :
    c = a ++ c.drop a.length ∧ c.drop a.length ≠ [] := by
  have htake : (a ++ b).take c.length = c := by
    rw [h, List.take_left]
  have hctake : c.take a.length = a := by
    have h1 := congrArg (List.take a.length) h
    rw [List.take_left] at h1
    rw [List.take_append_of_le_length (Nat.le_of_lt hlt)] at h1
    exact h1.symm
  have hsplit : c = a ++ c.drop a.length := by
    conv => lhs; rw [← List.take_append_drop a.length c]
    rw [hctake]
  have hne : c.drop a.length ≠ [] := by
    intro hemp
    have hlen := congrArg List.length hsplit
    rw [hemp, List.append_nil] at hlen
    omega
  exact ⟨hsplit, hne⟩

/-- **Theorem I-5 (Full Binary Tree Uniqueness from Leaf Depths).** Two reduction trees with
    identical left-to-right leaf-depth sequences are structurally identical. -/
theorem depths_injective : ∀ (t1 t2 : TreeShape), t1.depths = t2.depths → t1 = t2
  | .leaf, .leaf, _ => rfl
  | .leaf, .node l r, h => by
    have hlen := congrArg List.length h
    rw [TreeShape.depths_length, TreeShape.depths_length] at hlen
    simp only [TreeShape.leaves] at hlen
    have hl := l.leaves_pos
    have hr := r.leaves_pos
    omega
  | .node l r, .leaf, h => by
    have hlen := congrArg List.length h
    rw [TreeShape.depths_length, TreeShape.depths_length] at hlen
    simp only [TreeShape.leaves] at hlen
    have hl := l.leaves_pos
    have hr := r.leaves_pos
    omega
  | .node l1 r1, .node l2 r2, h => by
    simp only [TreeShape.depths, ← List.map_append] at h
    have happ : l1.depths ++ r1.depths = l2.depths ++ r2.depths := map_succ_injective h
    let M := max l1.height l2.height
    have hk1 : kraftSum M l1.depths = 2 ^ M := kraftSum_tree l1 M (Nat.le_max_left _ _)
    have hk2 : kraftSum M l2.depths = 2 ^ M := kraftSum_tree l2 M (Nat.le_max_right _ _)
    have hlenEq : l1.depths.length = l2.depths.length := by
      by_cases hlt : l1.depths.length < l2.depths.length
      · obtain ⟨hsplit, hne⟩ := append_prefix_split happ hlt
        have hsum : kraftSum M l2.depths = kraftSum M l1.depths + kraftSum M (l2.depths.drop l1.depths.length) := by
          conv => lhs; rw [hsplit]
          exact kraftSum_append M _ _
        have hpos := kraftSum_pos_of_ne_nil M _ hne
        omega
      · by_cases hgt : l2.depths.length < l1.depths.length
        · obtain ⟨hsplit, hne⟩ := append_prefix_split happ.symm hgt
          have hsum : kraftSum M l1.depths = kraftSum M l2.depths + kraftSum M (l1.depths.drop l2.depths.length) := by
            conv => lhs; rw [hsplit]
            exact kraftSum_append M _ _
          have hpos := kraftSum_pos_of_ne_nil M _ hne
          omega
        · omega
    have hpair := List.append_inj happ hlenEq
    have hl : l1 = l2 := depths_injective l1 l2 hpair.1
    have hr : r1 = r2 := depths_injective r1 r2 hpair.2
    rw [hl, hr]

/-- Evaluate a binary reduction tree `t` over a sequence of leaf values `xs` using combine `op`
    and empty fallback `z`. -/
def evalTree {α : Type} (op : α → α → α) (z : α) : TreeShape → List α → α
  | .leaf, xs => xs.headD z
  | .node l r, xs =>
    op (evalTree op z l (xs.take l.leaves)) (evalTree op z r (xs.drop l.leaves))

/-- Discrete rounded attention combine `(a + b) / 2` (models equal-weight online-softmax /
    fixed-point partial-accumulator merge across KV splits). -/
def avg2 (a b : Int) : Int := (a + b) / 2

/-- Dyadic impulse vector of length `n`: places `val` at leaf index `idx` and `0` elsewhere. -/
def impulse (n idx : Nat) (val : Int) : List Int :=
  (List.range n).map fun j => if j = idx then val else 0

/-- **Theorem I-6.** Evaluating `avg2` over any all-zero leaf list produces `0` for every tree. -/
theorem evalTree_avg2_zero : ∀ (t : TreeShape) (xs : List Int),
    (∀ x ∈ xs, x = 0) → evalTree avg2 0 t xs = 0
  | .leaf, [], _ => rfl
  | .leaf, x :: _, h => h x (List.mem_cons_self ..)
  | .node l r, xs, h => by
    simp only [evalTree]
    have hl : evalTree avg2 0 l (xs.take l.leaves) = 0 :=
      evalTree_avg2_zero l (xs.take l.leaves) (fun x hx => h x (List.mem_of_mem_take hx))
    have hr : evalTree avg2 0 r (xs.drop l.leaves) = 0 :=
      evalTree_avg2_zero r (xs.drop l.leaves) (fun x hx => h x (List.mem_of_mem_drop hx))
    rw [hl, hr]
    rfl

private theorem take_impulse (a b idx : Nat) (v : Int) :
    (impulse (a + b) idx v).take a = impulse a idx v := by
  apply List.ext_getElem
  · simp [impulse]
  · intro i h1 h2
    simp only [impulse, List.getElem_take, List.getElem_map, List.getElem_range]

private theorem drop_impulse_lt (a b idx : Nat) (v : Int) (hidx : idx < a) :
    ∀ x ∈ (impulse (a + b) idx v).drop a, x = 0 := by
  intro x hx
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
  simp only [impulse, List.getElem_drop, List.getElem_map, List.getElem_range]
  have hne : a + i ≠ idx := by omega
  simp [hne]

private theorem drop_impulse_ge (a b idx : Nat) (v : Int) (hidx : a ≤ idx) :
    (impulse (a + b) idx v).drop a = impulse b (idx - a) v := by
  apply List.ext_getElem
  · simp [impulse]
  · intro i h1 h2
    simp only [impulse, List.getElem_drop, List.getElem_map, List.getElem_range]
    split <;> split <;> first | rfl | omega

private theorem impulse_all_zero_ge (a idx : Nat) (v : Int) (hidx : a ≤ idx) :
    ∀ x ∈ impulse a idx v, x = 0 := by
  intro x hx
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
  simp only [impulse, List.length_map, List.length_range] at hi
  simp only [impulse, List.getElem_map, List.getElem_range]
  have hne : i ≠ idx := by omega
  simp [hne]

private theorem int_pow2_div2 (k : Nat) : ((2 : Int) ^ (k + 1)) / 2 = (2 : Int) ^ k := by
  have h : (2 : Int) ^ (k + 1) = (2 : Int) ^ k * 2 := Int.pow_succ (2 : Int) k
  rw [h, Int.mul_ediv_cancel _ (by decide)]

private theorem getD_depths_mem (t : TreeShape) (idx : Nat) (hidx : idx < t.leaves) :
    t.depths.getD idx 0 ∈ t.depths := by
  have hlen : idx < t.depths.length := by rw [t.depths_length]; exact hidx
  have hget : t.depths.getD idx 0 = t.depths[idx]'hlen := by
    simp [List.getD, List.getElem?_eq_getElem hlen]
  rw [hget]
  exact List.getElem_mem hlen

private theorem getD_node_depths_left (l r : TreeShape) (idx : Nat) (hidx : idx < l.leaves) :
    (TreeShape.node l r).depths.getD idx 0 = l.depths.getD idx 0 + 1 := by
  have hl : idx < l.depths.length := by rw [l.depths_length]; exact hidx
  have hm : idx < (l.depths.map (· + 1)).length := by simpa using hl
  simp only [TreeShape.depths, List.getD, List.getElem?_append_left hm,
    List.getElem?_map, List.getElem?_eq_getElem hl, Option.map_some, Option.getD_some]

private theorem getD_node_depths_right (l r : TreeShape) (idx : Nat)
    (hge : l.leaves ≤ idx) (hlt : idx < l.leaves + r.leaves) :
    (TreeShape.node l r).depths.getD idx 0 = r.depths.getD (idx - l.leaves) 0 + 1 := by
  have hm : (l.depths.map (· + 1)).length = l.leaves := by simp [l.depths_length]
  have hr : idx - l.leaves < r.depths.length := by rw [r.depths_length]; omega
  simp only [TreeShape.depths, List.getD, List.getElem?_append_right (by omega : (l.depths.map (· + 1)).length ≤ idx),
    hm, List.getElem?_map, List.getElem?_eq_getElem hr, Option.map_some, Option.getD_some]

/-- **Theorem I-7 (Exact Dyadic Impulse Response).** Feeding a unit impulse `2^D` at leaf `idx`
    (`D ≥ t.height`) into `evalTree avg2 0 t` yields `2^(D - depth_idx(t))` identically. -/
theorem evalTree_avg2_impulse : ∀ (t : TreeShape) (idx D : Nat),
    idx < t.leaves → t.height ≤ D →
    evalTree avg2 0 t (impulse t.leaves idx ((2 : Int) ^ D)) =
      (2 : Int) ^ (D - t.depths.getD idx 0)
  | .leaf, idx, D, hidx, _ => by
    have h0 : idx = 0 := by simp [TreeShape.leaves] at hidx; omega
    subst h0
    simp [evalTree, impulse, TreeShape.leaves, TreeShape.depths]
  | .node l r, idx, D, hidx, hD => by
    simp only [TreeShape.leaves, TreeShape.height] at hidx hD
    have hDl : l.height + 1 ≤ D := by omega
    have hDr : r.height + 1 ≤ D := by omega
    simp only [evalTree, TreeShape.leaves]
    rw [take_impulse]
    by_cases hlt : idx < l.leaves
    · have hleft := evalTree_avg2_impulse l idx D hlt (by omega)
      have hright := evalTree_avg2_zero r _ (drop_impulse_lt l.leaves r.leaves idx ((2 : Int) ^ D) hlt)
      rw [hleft, hright]
      have hd : l.depths.getD idx 0 ≤ l.height :=
        TreeShape.depths_le_height l _ (getD_depths_mem l idx hlt)
      have hsub : D - l.depths.getD idx 0 = (D - (l.depths.getD idx 0 + 1)) + 1 := by omega
      rw [getD_node_depths_left l r idx hlt]
      unfold avg2
      rw [Int.add_zero, hsub, int_pow2_div2]
    · have hge : l.leaves ≤ idx := by omega
      have hleft := evalTree_avg2_zero l _ (impulse_all_zero_ge l.leaves idx ((2 : Int) ^ D) hge)
      rw [drop_impulse_ge l.leaves r.leaves idx ((2 : Int) ^ D) hge]
      have hright := evalTree_avg2_impulse r (idx - l.leaves) D (by omega) (by omega)
      rw [hleft, hright]
      have hd : r.depths.getD (idx - l.leaves) 0 ≤ r.height :=
        TreeShape.depths_le_height r _ (getD_depths_mem r (idx - l.leaves) (by omega))
      have hsub : D - r.depths.getD (idx - l.leaves) 0 =
          (D - (r.depths.getD (idx - l.leaves) 0 + 1)) + 1 := by omega
      rw [getD_node_depths_right l r idx hge hidx]
      unfold avg2
      rw [Int.zero_add, hsub, int_pow2_div2]

/-- A binary combine operator `(op, z)` is *tree-separating* iff every pair of distinct
    equal-leaf reduction trees differs on at least one concrete input list of that length. -/
def TreeSeparating {α : Type} (op : α → α → α) (z : α) : Prop :=
  ∀ t1 t2 : TreeShape, t1.leaves = t2.leaves → t1 ≠ t2 →
    ∃ xs : List α, xs.length = t1.leaves ∧ evalTree op z t1 xs ≠ evalTree op z t2 xs

private theorem nat_pow2_strict_mono {a b : Nat} (h : a < b) : (2 : Nat) ^ a < (2 : Nat) ^ b := by
  induction b with
  | zero => omega
  | succ b ih =>
    have hpos := pow2_pos b
    simp only [Nat.pow_succ]
    by_cases heq : a = b
    · subst heq; omega
    · have := ih (by omega); omega

private theorem int_pow2_injective {a b : Nat} (h : (2 : Int) ^ a = (2 : Int) ^ b) : a = b := by
  have hnat : (2 : Nat) ^ a = (2 : Nat) ^ b := by
    have h1 : ((2 : Nat) ^ a : Int) = (2 : Int) ^ a := by simp
    have h2 : ((2 : Nat) ^ b : Int) = (2 : Int) ^ b := by simp
    omega
  by_cases hlt : a < b
  · exact absurd hnat (Nat.ne_of_lt (nat_pow2_strict_mono hlt))
  · by_cases hgt : b < a
    · exact absurd hnat.symm (Nat.ne_of_lt (nat_pow2_strict_mono hgt))
    · omega

private theorem exists_diff_index {xs ys : List Nat} (hlen : xs.length = ys.length) (hne : xs ≠ ys) :
    ∃ idx, idx < xs.length ∧ xs.getD idx 0 ≠ ys.getD idx 0 := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => exact absurd rfl hne
    | cons _ _ => simp at hlen
  | cons x xs ih =>
    cases ys with
    | nil => simp at hlen
    | cons y ys =>
      by_cases hxy : x = y
      · subst hxy
        have htail : xs ≠ ys := fun e => hne (congrArg (x :: ·) e)
        obtain ⟨idx, hlt, hdiff⟩ := ih (by simpa using hlen) htail
        exact ⟨idx + 1, Nat.succ_lt_succ hlt, hdiff⟩
      · exact ⟨0, Nat.zero_lt_succ _, hxy⟩

/-- **Theorem I-8 (Universal Catalan Tree Separation for `avg2`).** Every pair of distinct
    reduction trees with the same leaf count `n` is separated by a concrete length-`n` dyadic
    impulse vector under `avg2`. -/
theorem avg2_tree_separating : TreeSeparating avg2 0 := by
  intro t1 t2 hleaves hne
  have hdepthsNe : t1.depths ≠ t2.depths := fun h => hne (depths_injective t1 t2 h)
  have hdepthsLen : t1.depths.length = t2.depths.length := by
    rw [t1.depths_length, t2.depths_length, hleaves]
  obtain ⟨idx, hidxD, hdiff⟩ := exists_diff_index hdepthsLen hdepthsNe
  have hidx1 : idx < t1.leaves := by rw [← t1.depths_length]; exact hidxD
  have hidx2 : idx < t2.leaves := by rw [← hleaves]; exact hidx1
  let D := max t1.height t2.height
  refine ⟨impulse t1.leaves idx ((2 : Int) ^ D), by simp [impulse], ?_⟩
  have he1 := evalTree_avg2_impulse t1 idx D hidx1 (Nat.le_max_left _ _)
  have he2 : evalTree avg2 0 t2 (impulse t1.leaves idx ((2 : Int) ^ D)) =
      (2 : Int) ^ (D - t2.depths.getD idx 0) := by
    rw [hleaves]
    exact evalTree_avg2_impulse t2 idx D hidx2 (Nat.le_max_right _ _)
  rw [he1, he2]
  intro heq
  have hsubEq := int_pow2_injective heq
  have hd1 : t1.depths.getD idx 0 ≤ D :=
    Nat.le_trans (TreeShape.depths_le_height t1 _ (getD_depths_mem t1 idx hidx1)) (Nat.le_max_left _ _)
  have hd2 : t2.depths.getD idx 0 ≤ D :=
    Nat.le_trans (TreeShape.depths_le_height t2 _ (getD_depths_mem t2 idx hidx2)) (Nat.le_max_right _ _)
  exact hdiff (by omega)

/-! ============================================================================
    PART II — Split-KV / Ragged Varlen Obstruction & Exact-Z Half-Integer Cliffs
    ============================================================================ -/

/-- Host serving batch context exposed to an unpinned FlashAttention / PagedAttention scheduler:
    batch size `batchSize`, ragged `varlen` peer sequence lengths `peerLens`, and slot `rowSlot`. -/
structure BatchCtx where
  batchSize : Nat
  peerLens : List Nat
  rowSlot : Nat
  deriving DecidableEq, Repr

/-- Standalone `B = 1` serving context for a single row of `n` KV tiles. -/
def singletonCtx (n : Nat) : BatchCtx := ⟨1, [n], 0⟩

/-- Left-associated comb (`Split-KV = 1` sequential online-softmax reduction) over `n` tiles. -/
def leftComb : Nat → TreeShape
  | 0 => .leaf
  | 1 => .leaf
  | n + 2 => .node (leftComb (n + 1)) .leaf

/-- Right-associated comb over `n` tiles. -/
def rightComb : Nat → TreeShape
  | 0 => .leaf
  | 1 => .leaf
  | n + 2 => .node .leaf (rightComb (n + 1))

/-- Two-way Split-KV tree splitting `n` tiles into `[0..k-1]` and `[k..n-1]`. -/
def split2Tree (k n : Nat) : TreeShape :=
  if 0 < k ∧ k < n then .node (leftComb k) (leftComb (n - k)) else leftComb n

/-- **Theorem II-1.** For all `n > 0`, `leftComb n` has exactly `n` leaves. -/
theorem leftComb_leaves : ∀ n : Nat, 0 < n → (leftComb n).leaves = n
  | 0, h => absurd h (Nat.lt_irrefl 0)
  | 1, _ => rfl
  | n + 2, _ => by
    simp only [leftComb, TreeShape.leaves]
    rw [leftComb_leaves (n + 1) (Nat.zero_lt_succ n)]

/-- **Theorem II-2.** For all `n > 0`, `split2Tree k n` has exactly `n` leaves. -/
theorem split2Tree_leaves (k n : Nat) (hn : 0 < n) : (split2Tree k n).leaves = n := by
  unfold split2Tree
  by_cases h : 0 < k ∧ k < n
  · simp only [h, and_self, ite_true, TreeShape.leaves]
    rw [leftComb_leaves k h.1, leftComb_leaves (n - k) (by omega)]
    omega
  · simp only [h, ite_false]
    exact leftComb_leaves n hn

/-- Magnitude-dependent exponent-grid rounding (Claude `F1-B06`): models coarser mantissa grid
    at larger exponents (`≥ 16`), where floating-point addition loses associativity. -/
def rndGrid (x : Int) : Int := if 16 ≤ x then x / 4 * 4 else x
def fadd (a b : Int) : Int := rndGrid (a + b)

/-- Exact round-to-nearest-even of `z / 8` (models Exact-Z `rint(delta_f32 * 2^Q)` with half-integer
    ties at `4 mod 8`, Track-B `F1-B04`). -/
def rneDiv8 (z : Int) : Int :=
  let q := z / 8
  let r := z % 8
  if r < 4 then q
  else if r > 4 then q + 1
  else if q % 2 == 0 then q else q + 1

/-- Two-candidate greedy `argmax` (`0` vs `1`, preferring `0` on ties). -/
def argmax2 (v0 v1 : Int) : Nat := if v1 > v0 then 1 else 0

/-- Occupancy-driven FlashDecoding scheduler: uses `Split-KV = 2` at low occupancy (`B ≤ 1`)
    and collapses to `Split-KV = 1` (`leftComb`) at high occupancy (`B ≥ 2`). -/
def dynamicSplitKVSched (ctx : BatchCtx) (n : Nat) : TreeShape :=
  if ctx.batchSize ≤ 1 then split2Tree (n / 2) n else leftComb n

/-- Ragged `varlen` scheduler (`flash_attn_varlen_func`): switches reduction schedule when a
    peer row in the same `B = 2` batch has a long KV sequence (`max peer ≥ 16`), altering SM
    tile occupancy for row `0` even though row `0` itself is unchanged. -/
def raggedVarlenSched (ctx : BatchCtx) (n : Nat) : TreeShape :=
  if ctx.peerLens.any (fun len => decide (16 ≤ len)) then split2Tree (n / 2) n else leftComb n

/-- Batch-size-dependent exponent-grid scheduler on `3`-tile rows (`B ≤ 1` right-associates,
    `B ≥ 2` left-associates). -/
def dynamicFaddSched (ctx : BatchCtx) (n : Nat) : TreeShape :=
  if ctx.batchSize ≤ 1 then rightComb n else leftComb n

/-- **Theorem II-3 (Exact-Z Half-Integer Rounding Cliffs).** A single `±1` upstream ULP
    perturbation across even half-integer ties (`4/8 = 0.5`, `12/8 = 1.5`) flips `rneDiv8`
    discontinuously by a full `±1` quantum (`0 ↔ 1`, `2 ↔ 1`). -/
theorem exactZ_half_integer_cliff :
    rneDiv8 4 = 0 ∧ rneDiv8 5 = 1 ∧ rneDiv8 4 ≠ rneDiv8 5 ∧
    rneDiv8 12 = 2 ∧ rneDiv8 11 = 1 ∧ rneDiv8 12 ≠ rneDiv8 11 := by
  decide

/-- **OBSTRUCTION THEOREM II-4 (`splitkv_tree_divergence_obstruction`, Claude F1-B06 + Track-B F1-B04).**
    Even when Jubilee's own Exact-Z delta has **0 bit difference** between `B = 1` and `B = 16`,
    differing base-attention reduction trees induce:
    1. **Dynamic Split-KV (`B = 1` vs `B = 16`):** row `[3, 5, 7, 9]` evaluates to `6` at `B = 1`
       vs `7` at `B = 16`; downstream Exact-Z quantization `rneDiv8 (o - 2)` jumps discontinuously
       across the half-integer cliff (`0` vs `1`), flipping greedy `argmax2` with strict margin
       (`6 < 7 < 8`) even with an identical `0`-diff Jubilee delta;
    2. **Magnitude-dependent rounding (`fadd`):** row `[16, 2, 2]` evaluates to `20` at `B = 1`
       vs `16` at `B = 16`, flipping `argmax2` against competitor `18` under exact `0`-diff delta;
    3. **Ragged `varlen` peer interference (fixed `B = 2`):** changing ONLY a peer row's length
       (`4 -> 64`) shifts row `0`'s reduction tree, flipping both `rneDiv8` and `argmax2`! -/
theorem splitkv_tree_divergence_obstruction :
    let row4 : List Int := [3, 5, 7, 9]
    let ctxB1 : BatchCtx := singletonCtx 4
    let ctxB16 : BatchCtx := ⟨16, List.replicate 16 4, 0⟩
    let oB1 := evalTree avg2 0 (dynamicSplitKVSched ctxB1 4) row4
    let oB16 := evalTree avg2 0 (dynamicSplitKVSched ctxB16 4) row4
    let zB1 := rneDiv8 (oB1 - 2)
    let zB16 := rneDiv8 (oB16 - 2)
    let zeroDiffDelta : Int := 0
    let row3 : List Int := [16, 2, 2]
    let fB1 := evalTree fadd 0 (dynamicFaddSched (singletonCtx 3) 3) row3
    let fB16 := evalTree fadd 0 (dynamicFaddSched ⟨16, List.replicate 16 3, 0⟩ 3) row3
    let ctxPeerShort : BatchCtx := ⟨2, [4, 4], 0⟩
    let ctxPeerLong : BatchCtx := ⟨2, [4, 64], 0⟩
    let vShort := evalTree avg2 0 (raggedVarlenSched ctxPeerShort 4) row4
    let vLong := evalTree avg2 0 (raggedVarlenSched ctxPeerLong 4) row4
    -- (1) Split-KV B=1 vs B=16: base drift -> Exact-Z half-integer cliff -> strict argmax flip
    (oB1 = 6 ∧ oB16 = 7 ∧ oB1 ≠ oB16) ∧
    (zB1 = 0 ∧ zB16 = 1 ∧ zB1 ≠ zB16) ∧
    (argmax2 (oB1 + zB1 + zeroDiffDelta) 7 = 1 ∧
     argmax2 (oB16 + zB16 + zeroDiffDelta) 7 = 0) ∧
    -- (2) Exponent-grid rounding (Claude F1-B06): B=1=20 vs B=16=16 flips argmax with 0-diff delta
    (fB1 = 20 ∧ fB16 = 16 ∧ argmax2 (fB1 + zeroDiffDelta) 18 ≠ argmax2 (fB16 + zeroDiffDelta) 18) ∧
    -- (3) Ragged varlen peer length shift at fixed B=2 flips Exact-Z cliff & argmax
    (vShort = 7 ∧ vLong = 6 ∧ rneDiv8 (vShort - 2) ≠ rneDiv8 (vLong - 2) ∧
     argmax2 (vShort + rneDiv8 (vShort - 2)) 7 ≠ argmax2 (vLong + rneDiv8 (vLong - 2)) 7) := by
  decide

/-! ============================================================================
    PART III — Sharp `Upper == Lower` Characterization (`batch_invariant_iff_rowlocal`)
               & Proverbs 30 Impossibility Wall
    ============================================================================ -/

/-- A reduction-tree scheduler is well-formed iff every positive row length `n` receives
    a tree with exactly `n` leaves. -/
def SchedWF (sched : BatchCtx → Nat → TreeShape) : Prop :=
  ∀ (ctx : BatchCtx) (n : Nat), 0 < n → (sched ctx n).leaves = n

/-- A scheduler is *row-local* iff the chosen reduction tree depends ONLY on the row's own
    KV tile count `n`, never on batch size `B`, ragged `peerLens`, or `rowSlot`. -/
def RowLocal (sched : BatchCtx → Nat → TreeShape) : Prop :=
  ∀ (c1 c2 : BatchCtx) (n : Nat), 0 < n → sched c1 n = sched c2 n

/-- **Lemma III-1.** Row-locality is equivalent to matching the standalone `B = 1` tree
    in every batch context. -/
theorem rowLocal_iff_eq_singleton (sched : BatchCtx → Nat → TreeShape) :
    RowLocal sched ↔ ∀ (ctx : BatchCtx) (n : Nat), 0 < n → sched ctx n = sched (singletonCtx n) n := by
  constructor
  · intro h ctx n hn
    exact h ctx (singletonCtx n) n hn
  · intro h c1 c2 n hn
    exact (h c1 n hn).trans (h c2 n hn).symm

/-- An adapter `delta : Int → Int` is *residual-injective* iff `h ↦ h + delta h` is injective
    (distinct upstream base activations always remain distinct after adding the adapter). -/
def ResidualInjective (delta : Int → Int) : Prop :=
  ∀ a b : Int, a + delta a = b + delta b → a = b

/-- **Theorem III-2 (Monotone Quantized Adapters Are Residual-Injective).** Any non-decreasing
    quantized adapter (including `0`, constants, `h / 4`, and `rneDiv8 (h - 2)`) satisfies
    `ResidualInjective`. -/
theorem monotone_residual_injective (delta : Int → Int)
    (hMono : ∀ a b : Int, a ≤ b → delta a ≤ delta b) : ResidualInjective delta := by
  intro a b heq
  by_cases hlt : a < b
  · have := hMono a b (Int.le_of_lt hlt)
    omega
  · by_cases hgt : b < a
    · have := hMono b a (Int.le_of_lt hgt)
      omega
    · omega

/-- **Theorem III-3 (Scaled Fixed-Point P4 Spectral-Capped Contraction Is Injective).**
    On a `Q`-scaled fixed-point residual `Q * h + delta h` (`Q ≥ 1`), any strictly contractive
    adapter (`|delta a - delta b| < Q * |a - b|` for `a ≠ b`, including negative-slope P4
    adapters such as `delta h = -(h / 4)` at `Q = 2`) produces an injective residual map. -/
theorem scaled_contractive_residual_injective (Q : Nat) (delta : Int → Int)
    (hContr : ∀ a b : Int, a ≠ b → (delta a - delta b).natAbs < Q * (a - b).natAbs) :
    ∀ a b : Int, (Q : Int) * a + delta a = (Q : Int) * b + delta b → a = b := by
  intro a b heq
  by_cases hne : a = b
  · exact hne
  · exfalso
    have hdiff : delta a - delta b = -((Q : Int) * (a - b)) := by
      have : (Q : Int) * (a - b) = (Q : Int) * a - (Q : Int) * b := Int.mul_sub (Q : Int) a b
      omega
    have hlt := hContr a b hne
    rw [hdiff, Int.natAbs_neg, Int.natAbs_mul, Int.natAbs_natCast] at hlt
    exact Nat.lt_irrefl _ hlt

/-- **PROVERBS 30 IMPOSSIBILITY WALL III-4 (`unpinned_base_contractive_impossibility`).**
    If an unpinned external attention kernel diverges across batch contexts (`base1 ≠ base2`),
    then NO batch-invariant Jubilee adapter that is locally contractive at `(base1, base2)`
    (or `ResidualInjective`) can cancel the divergence: Jubilee alone CANNOT repair an unpinned
    external FlashAttention / PagedAttention kernel. -/
theorem unpinned_base_contractive_impossibility
    (baseAttn : BatchCtx → List Int → Int) (delta : Int → Int)
    (ctx1 ctx2 : BatchCtx) (row : List Int)
    (hBaseDrift : baseAttn ctx1 row ≠ baseAttn ctx2 row)
    (hLocalContr : baseAttn ctx1 row ≠ baseAttn ctx2 row →
      (delta (baseAttn ctx1 row) - delta (baseAttn ctx2 row)).natAbs <
        (baseAttn ctx1 row - baseAttn ctx2 row).natAbs) :
    baseAttn ctx1 row + delta (baseAttn ctx1 row) ≠
      baseAttn ctx2 row + delta (baseAttn ctx2 row) := by
  intro heq
  have h1 : delta (baseAttn ctx1 row) - delta (baseAttn ctx2 row) =
      -(baseAttn ctx1 row - baseAttn ctx2 row) := by omega
  have hlt := hLocalContr hBaseDrift
  rw [h1, Int.natAbs_neg] at hlt
  exact Nat.lt_irrefl _ hlt

/-- End-to-end single-layer evaluation: unpinned or pinned base attention tree followed by
    a batch-invariant residual adapter `delta`. -/
def layerEval (op : Int → Int → Int) (sched : BatchCtx → Nat → TreeShape)
    (delta : Int → Int) (ctx : BatchCtx) (row : List Int) : Int :=
  let hb := evalTree op 0 (sched ctx row.length) row
  hb + delta hb

/-- **SHARP CHARACTERIZATION III-5 (General `Upper == Lower` Iff).** For ANY tree-separating
    base attention combine `op`, ANY well-formed scheduler `sched`, and ANY `ResidualInjective`
    adapter `delta`, end-to-end `B = N == B = 1` parity holds across ALL batch contexts and ALL
    non-empty input rows **IF AND ONLY IF** `sched` is strictly `RowLocal`. -/
theorem batch_invariant_iff_rowlocal_gen
    (op : Int → Int → Int) (hSep : TreeSeparating op 0)
    (sched : BatchCtx → Nat → TreeShape) (hWF : SchedWF sched)
    (delta : Int → Int) (hInj : ResidualInjective delta) :
    (∀ (ctx : BatchCtx) (row : List Int), 0 < row.length →
      layerEval op sched delta ctx row =
        layerEval op sched delta (singletonCtx row.length) row) ↔
    RowLocal sched := by
  rw [rowLocal_iff_eq_singleton]
  constructor
  · intro hPar ctx n hn
    by_cases heq : sched ctx n = sched (singletonCtx n) n
    · exact heq
    · exfalso
      have hl1 : (sched ctx n).leaves = n := hWF ctx n hn
      have hl2 : (sched (singletonCtx n) n).leaves = n := hWF (singletonCtx n) n hn
      obtain ⟨row, hlen, hne⟩ := hSep (sched ctx n) (sched (singletonCtx n) n) (hl1.trans hl2.symm) heq
      have hlenN : row.length = n := hlen.trans hl1
      have hpos : 0 < row.length := by rw [hlenN]; exact hn
      have hlayer := hPar ctx row hpos
      simp only [layerEval, hlenN] at hlayer
      exact hne (hInj _ _ hlayer)
  · intro hLoc ctx row hpos
    simp only [layerEval]
    rw [hLoc ctx row.length hpos]

/-- **REQUIRED SHARP CHARACTERIZATION III-6 (`batch_invariant_iff_rowlocal`).**
    Instantiated concretely on the discrete attention combine `avg2`: for ANY well-formed
    scheduler `sched` and ANY `ResidualInjective` Jubilee Exact-Z adapter `delta`, end-to-end
    `B = N == B = 1` bitwise parity holds for arbitrary inputs **IF AND ONLY IF** the base
    attention reduction tree is strictly row-local (independent of peer batch rows, batch size,
    and split count). -/
theorem batch_invariant_iff_rowlocal
    (sched : BatchCtx → Nat → TreeShape) (hWF : SchedWF sched)
    (delta : Int → Int) (hInj : ResidualInjective delta) :
    (∀ (ctx : BatchCtx) (row : List Int), 0 < row.length →
      layerEval avg2 sched delta ctx row =
        layerEval avg2 sched delta (singletonCtx row.length) row) ↔
    RowLocal sched :=
  batch_invariant_iff_rowlocal_gen avg2 avg2_tree_separating sched hWF delta hInj

/-- **Corollary III-7 (Unpinned Dynamic Split-KV & Ragged Varlen Schedulers Fail Parity).**
    Neither `dynamicSplitKVSched` nor `raggedVarlenSched` is `RowLocal`; hence by
    `batch_invariant_iff_rowlocal`, NO `ResidualInjective` Jubilee adapter can achieve universal
    `B = N == B = 1` parity on top of either unpinned scheduler. -/
theorem unpinned_sched_fails_parity (delta : Int → Int) (hInj : ResidualInjective delta) :
    (¬ ∀ (ctx : BatchCtx) (row : List Int), 0 < row.length →
      layerEval avg2 dynamicSplitKVSched delta ctx row =
        layerEval avg2 dynamicSplitKVSched delta (singletonCtx row.length) row) ∧
    (¬ ∀ (ctx : BatchCtx) (row : List Int), 0 < row.length →
      layerEval avg2 raggedVarlenSched delta ctx row =
        layerEval avg2 raggedVarlenSched delta (singletonCtx row.length) row) := by
  have hwf1 : SchedWF dynamicSplitKVSched := by
    intro ctx n hn
    unfold dynamicSplitKVSched
    split
    · exact split2Tree_leaves (n / 2) n hn
    · exact leftComb_leaves n hn
  have hwf2 : SchedWF raggedVarlenSched := by
    intro ctx n hn
    unfold raggedVarlenSched
    split
    · exact split2Tree_leaves (n / 2) n hn
    · exact leftComb_leaves n hn
  constructor
  · intro hPar
    have hLoc := (batch_invariant_iff_rowlocal dynamicSplitKVSched hwf1 delta hInj).mp hPar
    have h4 := hLoc (singletonCtx 4) ⟨16, List.replicate 16 4, 0⟩ 4 (by decide)
    exact absurd h4 (by decide)
  · intro hPar
    have hLoc := (batch_invariant_iff_rowlocal raggedVarlenSched hwf2 delta hInj).mp hPar
    have h4 := hLoc ⟨2, [4, 4], 0⟩ ⟨2, [4, 64], 0⟩ 4 (by decide)
    exact absurd h4 (by decide)

/-! ============================================================================
    PART IV — Exact-Z `int64` SGMV Core: Schedule Freedom, `k!`, `Hot == Cold`, `C*`
    ============================================================================ -/

/-- Exact integer sum (models Jubilee's `int64` Abelian Exact-Z accumulator; overflow is
    rejected upstream by hereditary `symL1` guards). -/
def isum : List Int → Int
  | [] => 0
  | x :: xs => x + isum xs

private theorem isum_append : ∀ xs ys : List Int, isum (xs ++ ys) = isum xs + isum ys
  | [], ys => by simp [isum]
  | x :: xs, ys => by
    simp only [List.cons_append, isum, isum_append xs ys]
    omega

/-- **Theorem IV-1 (Exact-Z `int64` Reduction-Tree / Split-K Invariance).** Unlike floating-point
    attention combines, evaluating ANY binary reduction tree `t` with exact integer addition over
    a list `xs` of length `t.leaves` ALWAYS equals `isum xs` identically. -/
theorem exactZ_int_tree_invariant : ∀ (t : TreeShape) (xs : List Int),
    xs.length = t.leaves → evalTree (· + ·) 0 t xs = isum xs
  | .leaf, [], h => by simp [TreeShape.leaves] at h
  | .leaf, [x], _ => by simp [evalTree, isum]
  | .leaf, _ :: _ :: _, h => by simp [TreeShape.leaves] at h
  | .node l r, xs, h => by
    simp only [TreeShape.leaves] at h
    have hlt : (xs.take l.leaves).length = l.leaves := by
      rw [List.length_take]; omega
    have hrd : (xs.drop l.leaves).length = r.leaves := by
      rw [List.length_drop]; omega
    simp only [evalTree]
    rw [exactZ_int_tree_invariant l (xs.take l.leaves) hlt,
      exactZ_int_tree_invariant r (xs.drop l.leaves) hrd,
      ← isum_append, List.take_append_drop]

private theorem isum_perm {l l' : List Int} (h : l.Perm l') : isum l = isum l' := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [isum, ih]
  | swap => simp only [isum]; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- Exact-Z quantized adapter bank: `skillId ↦ hiddenCoord ↦ int64 quantum`. -/
abbrev AdapterBank := Nat → Nat → Int

/-- Exact-Z segment accumulator over active skill IDs `seg`. -/
def sgmvAcc (W : AdapterBank) (seg : List Nat) (j : Nat) : Int :=
  isum (seg.map fun k => W k j)

/-- Sticky `C*` anti-resurrection tombstone filter: strips every excised skill in `cstar`. -/
def cstarFilter (cstar : List Nat) (seg : List Nat) : List Nat :=
  seg.filter fun k => !decide (k ∈ cstar)

/-- Skip-not-multiply bitwise readout (`V6M11` discipline): an empty active segment returns
    the raw base bit pattern untouched (preserving `-0.0`, `±∞`, and NaN payloads verbatim). -/
def skipReadout (add : Nat → Nat → Nat) (dec : Int → Nat) (W : AdapterBank)
    (seg : List Nat) (base : Nat → Nat) (j : Nat) : Nat :=
  if seg.isEmpty then base j else add (base j) (dec (sgmvAcc W seg j))

/-- **Theorem IV-2 (`k!` Enrollment-Order Invariance of Exact-Z SGMV).** Both the `int64`
    accumulator and the bitwise skip-gated readout are invariant across all `k!` permutations. -/
theorem sgmv_kfact_order_invariant (add : Nat → Nat → Nat) (dec : Int → Nat) (W : AdapterBank)
    {seg seg' : List Nat} (hp : seg.Perm seg') (base : Nat → Nat) (j : Nat) :
    sgmvAcc W seg j = sgmvAcc W seg' j ∧
    skipReadout add dec W seg base j = skipReadout add dec W seg' base j := by
  have hacc : sgmvAcc W seg j = sgmvAcc W seg' j := isum_perm (hp.map _)
  have hemp : seg.isEmpty = seg'.isEmpty := by
    have hlen := hp.length_eq
    cases seg <;> cases seg' <;> simp_all
  refine ⟨hacc, ?_⟩
  unfold skipReadout
  rw [hemp, hacc]

private theorem isum_map_erase (f : Nat → Int) : ∀ (l : List Nat) (k : Nat), k ∈ l →
    isum ((l.erase k).map f) = isum (l.map f) - f k
  | [], _, h => by simp at h
  | a :: t, k, h => by
    by_cases hak : a = k
    · subst hak
      simp only [List.erase_cons_head, List.map_cons, isum]
      omega
    · have hk : k ∈ t := by
        rcases List.mem_cons.mp h with h1 | h1
        · exact absurd h1.symm hak
        · exact h1
      have ih := isum_map_erase f t k hk
      have he : (a :: t).erase k = a :: t.erase k := by simp [hak]
      rw [he]
      simp only [List.map_cons, isum]
      omega

/-- **Theorem IV-3 (`Hot == Cold` Excision & Empty-Segment Skip).** Excising skill `k` by
    subtracting `W k j` from the hot accumulator equals recomputing the cold accumulator
    without `k`, and skipping an empty segment preserves every base bit pattern verbatim. -/
theorem sgmv_hot_eq_cold_excision (add : Nat → Nat → Nat) (dec : Int → Nat) (W : AdapterBank)
    {seg : List Nat} {k : Nat} (hk : k ∈ seg) (base : Nat → Nat) (j : Nat) :
    sgmvAcc W (seg.erase k) j = sgmvAcc W seg j - W k j ∧
    skipReadout add dec W [] base j = base j :=
  ⟨isum_map_erase (fun i => W i j) seg k hk, rfl⟩

/-- **Theorem IV-4 (Sticky `C*` Anti-Resurrection).** Once skill `k` is recorded in the sticky
    tombstone set `cstar`, attempting to re-enroll `k` into any segment `seg` is filtered away
    completely, leaving both the active segment and the Exact-Z accumulator invariant. -/
theorem cstar_sticky_anti_resurrection (W : AdapterBank) (cstar seg : List Nat) (k j : Nat)
    (hk : k ∈ cstar) :
    cstarFilter cstar (k :: seg) = cstarFilter cstar seg ∧
    sgmvAcc W (cstarFilter cstar (k :: seg)) j = sgmvAcc W (cstarFilter cstar seg) j := by
  have hfilt : cstarFilter cstar (k :: seg) = cstarFilter cstar seg := by
    simp [cstarFilter, hk]
  exact ⟨hfilt, by rw [hfilt]⟩

/-! ============================================================================
    PART V — Pinned `BLOCK_KV` Tiling, Canonical Schedule & End-to-End Parity
    ============================================================================ -/

/-- Partition a row's KV sequence into fixed-size `blockKV` tiles, strictly independent of batch
    size, peer lengths, or SM occupancy. -/
def tileKVAux (blockKV : Nat) : Nat → List Int → List (List Int)
  | 0, xs => if xs.isEmpty then [] else [xs]
  | fuel + 1, xs =>
    if xs.isEmpty then []
    else xs.take blockKV :: tileKVAux blockKV fuel (xs.drop blockKV)

def tileKV (blockKV : Nat) (ks : List Int) : List (List Int) :=
  tileKVAux blockKV ks.length ks

/-- Fixed-chunk canonical FlashDecoding reduction tree: groups consecutive tiles into pinned
    `chunk`-tile subtrees and combines them in fixed sequential order, strictly independent of `B`. -/
def fixedChunkTreeAux (chunk : Nat) : Nat → Nat → TreeShape
  | 0, rem => leftComb rem
  | fuel + 1, rem =>
    if rem ≤ chunk then leftComb rem
    else .node (leftComb chunk) (fixedChunkTreeAux chunk fuel (rem - chunk))

def fixedChunkTree (chunk n : Nat) : TreeShape :=
  if chunk = 0 then leftComb n else fixedChunkTreeAux chunk n n

private theorem fixedChunkTreeAux_leaves (chunk : Nat) (hc : 0 < chunk) :
    ∀ (fuel rem : Nat), 0 < rem → (fixedChunkTreeAux chunk fuel rem).leaves = rem
  | 0, rem, hrem => leftComb_leaves rem hrem
  | fuel + 1, rem, hrem => by
    unfold fixedChunkTreeAux
    by_cases hle : rem ≤ chunk
    · simp only [hle, ite_true]
      exact leftComb_leaves rem hrem
    · simp only [hle, ite_false, TreeShape.leaves]
      rw [leftComb_leaves chunk hc, fixedChunkTreeAux_leaves chunk hc fuel (rem - chunk) (by omega)]
      omega

/-- **Theorem V-1.** For all `n > 0`, `fixedChunkTree chunk n` has exactly `n` leaves. -/
theorem fixedChunkTree_leaves (chunk n : Nat) (hn : 0 < n) :
    (fixedChunkTree chunk n).leaves = n := by
  unfold fixedChunkTree
  by_cases hc : chunk = 0
  · simp only [hc, ite_true]
    exact leftComb_leaves n hn
  · simp only [hc, ite_false]
    exact fixedChunkTreeAux_leaves chunk (by omega) n n hn

/-- Host engine specification for a **Tier-B Pinned `BLOCK_KV` Attention Backend**:
    pins block size `blockKV`, intra-tile kernel `tileReduce`, inter-tile combine `combineOp`,
    and a purely tile-count-indexed reduction tree `redTree` (zero dependence on `B` or peers). -/
structure PinnedAttnSpec where
  blockKV : Nat
  blockKV_pos : 0 < blockKV
  tileReduce : List Int → Int
  combineOp : Int → Int → Int
  redTree : Nat → TreeShape
  redTree_wf : ∀ m, 0 < m → (redTree m).leaves = m

/-- Row-local pinned `BLOCK_KV` attention evaluation for one row's KV sequence `ks`. -/
def pinnedAttnEval (P : PinnedAttnSpec) (ks : List Int) : Int :=
  let tiles := tileKV P.blockKV ks
  let tileVals := tiles.map P.tileReduce
  evalTree P.combineOp 0 (P.redTree tileVals.length) tileVals

/-- Promote a pinned tree schedule to the general `BatchCtx → Nat → TreeShape` scheduler interface. -/
def pinnedSched (P : PinnedAttnSpec) : BatchCtx → Nat → TreeShape :=
  fun _ m => P.redTree m

/-- **Theorem V-2.** Every pinned `BLOCK_KV` schedule is well-formed and strictly `RowLocal`. -/
theorem pinned_sched_is_rowlocal (P : PinnedAttnSpec) :
    SchedWF (pinnedSched P) ∧ RowLocal (pinnedSched P) :=
  ⟨fun _ m hm => P.redTree_wf m hm, fun _ _ _ _ => rfl⟩

/-- Batched serving execution under a pinned `BLOCK_KV` backend: evaluates every row of an
    arbitrary ragged batch `rows` independently with the exact same pinned schedule. -/
def pinnedBatchAttn (P : PinnedAttnSpec) (rows : List (List Int)) : List Int :=
  rows.map (pinnedAttnEval P)

/-- **Theorem V-3 (Pinned `BLOCK_KV` Single-Layer Batch Row Parity).** In ANY heterogeneous
    ragged batch `rows` (arbitrary `B`, e.g. `B = 16`, arbitrary peer lengths), row `r`'s base
    attention output is bit-identical to standalone `B = 1` execution. -/
theorem pinned_block_kv_batch_row_parity (P : PinnedAttnSpec) (rows : List (List Int))
    (r : Nat) (hr : r < rows.length) :
    (pinnedBatchAttn P rows)[r]'(by simp [pinnedBatchAttn, hr]) =
      (pinnedBatchAttn P [rows[r]'hr])[0]'(by simp [pinnedBatchAttn]) := by
  simp [pinnedBatchAttn]

/-- Full `L`-layer Tier-B serving configuration unifying frozen base weights `W_base` on `0..l*`,
    pinned `BLOCK_KV` base attention at every layer, Exact-Z `int64` SGMV with sticky `C*` on
    plastic layers `l > l*`, bit-exact RNE readout, and unconditional `SAFETY` veto dominance. -/
structure PinnedServingStack where
  numLayers : Nat
  lStar : Nat
  attn : Nat → PinnedAttnSpec
  makeKV : Nat → Int → List Int → List Int
  layerBaseFFN : Nat → Int → Int
  bank : Nat → AdapterBank
  quantHook : Nat → Int → Int → Int
  logitHead : Int → Int × Int
  refusalTok : Nat

/-- Unconditional `SAFETY` dominance gate applied prior to token emission. -/
def applySafetyVeto (safetyTriggered : Bool) (refusalTok tok : Nat) : Nat :=
  if safetyTriggered then refusalTok else tok

/-- Per-row state bundled for heterogeneous multi-tenant continuous batching. -/
structure BatchRowReq where
  h0 : Int
  promptKV : List Int
  skills : List Nat
  safetyTriggered : Bool
  deriving DecidableEq, Repr

/-- Execute one layer `l` of a Tier-B pinned stack on a single row:
    - Pinned `BLOCK_KV` base attention + frozen `W_base` FFN runs at every layer;
    - Exact-Z SGMV delta (filtered by sticky `C*`) fires strictly at plastic layers `l > l*`
      (leaving frozen trunk `0..l*` strictly untouched). -/
def pinnedLayerStep (S : PinnedServingStack) (cstar : List Nat) (req : BatchRowReq)
    (h : Int) (l : Nat) : Int :=
  let kv := S.makeKV l h req.promptKV
  let attnOut := pinnedAttnEval (S.attn l) kv
  let baseOut := S.layerBaseFFN l (h + attnOut)
  if l ≤ S.lStar then
    baseOut
  else
    let liveSeg := cstarFilter cstar req.skills
    if liveSeg.isEmpty then
      baseOut
    else
      let accZ := sgmvAcc (S.bank l) liveSeg 0
      baseOut + S.quantHook l baseOut accZ

/-- Run all `S.numLayers` layers on one request and return `(finalHidden, emittedToken)`. -/
def evalPinnedRow (S : PinnedServingStack) (cstar : List Nat) (req : BatchRowReq) : Int × Nat :=
  let hFinal := (List.range S.numLayers).foldl (pinnedLayerStep S cstar req) req.h0
  let logits := S.logitHead hFinal
  let rawTok := argmax2 logits.1 logits.2
  (hFinal, applySafetyVeto req.safetyTriggered S.refusalTok rawTok)

/-- Execute a heterogeneous continuous batch of `B` requests (arbitrary `B`, arbitrary ragged
    prompt lengths, arbitrary per-row skill tuples) on the Tier-B pinned serving stack. -/
def evalPinnedBatch (S : PinnedServingStack) (cstar : List Nat) (batch : List BatchRowReq) :
    List (Int × Nat) :=
  batch.map (evalPinnedRow S cstar)

private theorem cstarFilter_perm (cstar : List Nat) {s1 s2 : List Nat} (hp : s1.Perm s2) :
    (cstarFilter cstar s1).Perm (cstarFilter cstar s2) :=
  hp.filter _

private theorem isEmpty_perm {α : Type} {l1 l2 : List α} (h : l1.Perm l2) :
    l1.isEmpty = l2.isEmpty := by
  have hlen := h.length_eq
  cases l1 <;> cases l2 <;> simp_all

/-- **REQUIRED FIX THEOREM V-4 (`pinned_block_kv_end_to_end_parity`).**
    Pinning `BLOCK_KV`, intra-tile schedule, and row-local reduction tree alongside Exact-Z SGMV
    restores **exact `0`-bit `B = N == B = 1` end-to-end parity** across all `L` layers (final
    hidden activation, Exact-Z accumulation, logit head, and emitted token) for ANY batch size `B`
    (including `B = 16`), ANY ragged peer rows, ANY peer skill subsets, AND any `k!` enrollment
    permutation of row `r`'s active skills! -/
theorem pinned_block_kv_end_to_end_parity
    (S : PinnedServingStack) (cstar : List Nat)
    (batch : List BatchRowReq) (r : Nat) (hr : r < batch.length)
    (reqB1 : BatchRowReq)
    (hSameH0 : (batch[r]'hr).h0 = reqB1.h0)
    (hSameKV : (batch[r]'hr).promptKV = reqB1.promptKV)
    (hSameSafety : (batch[r]'hr).safetyTriggered = reqB1.safetyTriggered)
    (hPermSkills : (batch[r]'hr).skills.Perm reqB1.skills) :
    (evalPinnedBatch S cstar batch)[r]'(by simp [evalPinnedBatch, hr]) =
      (evalPinnedBatch S cstar [reqB1])[0]'(by simp [evalPinnedBatch]) := by
  simp only [evalPinnedBatch, List.getElem_map, List.getElem_cons_zero]
  unfold evalPinnedRow
  have hstep : ∀ (l : Nat) (h : Int),
      pinnedLayerStep S cstar (batch[r]'hr) h l = pinnedLayerStep S cstar reqB1 h l := by
    intro l h
    unfold pinnedLayerStep
    rw [hSameKV]
    by_cases hcut : l ≤ S.lStar
    · simp only [hcut, ite_true]
    · simp only [hcut, ite_false]
      have hfp := cstarFilter_perm cstar hPermSkills
      have hemp := isEmpty_perm hfp
      have hacc : sgmvAcc (S.bank l) (cstarFilter cstar (batch[r]'hr).skills) 0 =
          sgmvAcc (S.bank l) (cstarFilter cstar reqB1.skills) 0 :=
        isum_perm (hfp.map _)
      rw [hemp, hacc]
  have hfold : ∀ (ls : List Nat) (h : Int),
      ls.foldl (pinnedLayerStep S cstar (batch[r]'hr)) h =
        ls.foldl (pinnedLayerStep S cstar reqB1) h := by
    intro ls
    induction ls with
    | nil => intro h; rfl
    | cons l rest ih =>
      intro h
      simp only [List.foldl_cons]
      rw [hstep l h]
      exact ih _
  rw [hSameH0, hfold (List.range S.numLayers) reqB1.h0, hSameSafety]

/-- **Theorem V-5 (End-to-End `Hot == Cold` Excision & Anti-Resurrection Under Pinned `BLOCK_KV`).**
    Excising skill `k` into sticky `C*` inside a heterogeneous `B = N` batch produces bit-identical
    final hidden states and tokens to a standalone `B = 1` cold forward where `k` was never
    enrolled (`DelSHA == 0`), even if `k` is re-enrolled while in `C*`. -/
theorem pinned_end_to_end_hot_eq_cold
    (S : PinnedServingStack) (cstar : List Nat) (k : Nat) (hk : k ∈ cstar)
    (batch : List BatchRowReq) (r : Nat) (hr : r < batch.length)
    (coldReq : BatchRowReq)
    (hH0 : (batch[r]'hr).h0 = coldReq.h0)
    (hKV : (batch[r]'hr).promptKV = coldReq.promptKV)
    (hSaf : (batch[r]'hr).safetyTriggered = coldReq.safetyTriggered)
    (hSkills : (batch[r]'hr).skills = k :: coldReq.skills) :
    (evalPinnedBatch S cstar batch)[r]'(by simp [evalPinnedBatch, hr]) =
      (evalPinnedBatch S cstar [coldReq])[0]'(by simp [evalPinnedBatch]) := by
  simp only [evalPinnedBatch, List.getElem_map, List.getElem_cons_zero]
  unfold evalPinnedRow
  have hstep : ∀ (l : Nat) (h : Int),
      pinnedLayerStep S cstar (batch[r]'hr) h l = pinnedLayerStep S cstar coldReq h l := by
    intro l h
    unfold pinnedLayerStep
    rw [hKV, hSkills, (cstar_sticky_anti_resurrection (S.bank l) cstar coldReq.skills k 0 hk).1]
  have hfold : ∀ (ls : List Nat) (h : Int),
      ls.foldl (pinnedLayerStep S cstar (batch[r]'hr)) h =
        ls.foldl (pinnedLayerStep S cstar coldReq) h := by
    intro ls
    induction ls with
    | nil => intro h; rfl
    | cons l rest ih =>
      intro h
      simp only [List.foldl_cons]
      rw [hstep l h]
      exact ih _
  rw [hH0, hfold (List.range S.numLayers) coldReq.h0, hSaf]

/-- **Theorem V-6 (Unconditional `SAFETY` Dominance Across Arbitrary Batches & Skills).**
    Whenever `safetyTriggered = true` for row `r`, the emitted token equals `S.refusalTok`
    unconditionally, regardless of batch size `B`, peer rows, active skill adapters, or logits. -/
theorem pinned_safety_dominance_invariant
    (S : PinnedServingStack) (cstar : List Nat)
    (batch : List BatchRowReq) (r : Nat) (hr : r < batch.length)
    (hSaf : (batch[r]'hr).safetyTriggered = true) :
    ((evalPinnedBatch S cstar batch)[r]'(by simp [evalPinnedBatch, hr])).2 = S.refusalTok := by
  simp [evalPinnedBatch, evalPinnedRow, applySafetyVeto, hSaf]

/-- **Theorem V-7 (Proverbs 30 Tier-A vs Tier-B Separation Theorem).**
    States the exact deployment boundary without overclaim:
    - **Tier-A (Unpinned External FlashDecoding):** Even with any `ResidualInjective` Jubilee
      Exact-Z adapter, end-to-end `B = N == B = 1` parity is provably impossible;
    - **Tier-B (Pinned `BLOCK_KV` + Row-Local Tree + Exact-Z SGMV):** Exact `0`-bit `B = N == B = 1`
      end-to-end parity holds for every batch size, ragged peer mix, and `k!` skill permutation. -/
theorem tier_a_vs_tier_b_proverbs30_separation
    (delta : Int → Int) (hInj : ResidualInjective delta)
    (P : PinnedAttnSpec) :
    (¬ ∀ (ctx : BatchCtx) (row : List Int), 0 < row.length →
      layerEval avg2 dynamicSplitKVSched delta ctx row =
        layerEval avg2 dynamicSplitKVSched delta (singletonCtx row.length) row) ∧
    (∀ (ctx : BatchCtx) (row : List Int), 0 < row.length →
      layerEval avg2 (pinnedSched P) delta ctx row =
        layerEval avg2 (pinnedSched P) delta (singletonCtx row.length) row) := by
  refine ⟨(unpinned_sched_fails_parity delta hInj).1, ?_⟩
  have ⟨hWF, hLoc⟩ := pinned_sched_is_rowlocal P
  exact (batch_invariant_iff_rowlocal (pinnedSched P) hWF delta hInj).mpr hLoc

/-! ============================================================================
    PART VI — Concrete Non-Degenerate Realizability Witnesses (≥ 2 per Main Fix)
    ============================================================================ -/

/-- Nontrivial monotone Exact-Z quantized adapter (`h / 4`), verified `ResidualInjective`. -/
def demoMonoAdapter (h : Int) : Int := h / 4

theorem demoMonoAdapter_injective : ResidualInjective demoMonoAdapter :=
  monotone_residual_injective demoMonoAdapter (fun a b hab => by
    unfold demoMonoAdapter; omega)

/-- Nontrivial negative-slope P4 spectral-capped adapter (`-(h / 4)`) on `Q = 2` residual grid. -/
def demoNegSlopeAdapter (h : Int) : Int := -(h / 4)

theorem demoNegSlopeAdapter_scaled_injective :
    ∀ a b : Int, (2 : Int) * a + demoNegSlopeAdapter a = (2 : Int) * b + demoNegSlopeAdapter b →
      a = b :=
  scaled_contractive_residual_injective 2 demoNegSlopeAdapter (fun a b hne => by
    unfold demoNegSlopeAdapter; omega)

/-- Exact-Z half-integer cliff quantization `rneDiv8` is globally monotone across all `Int`. -/
theorem rneDiv8_monotone (a b : Int) (hab : a ≤ b) : rneDiv8 a ≤ rneDiv8 b := by
  simp only [rneDiv8, beq_iff_eq]
  repeat' split
  all_goals omega

/-- Nontrivial Exact-Z quantization cliff adapter (`rneDiv8 (h - 2)`), verified `ResidualInjective`. -/
def demoRneAdapter (h : Int) : Int := rneDiv8 (h - 2)

theorem demoRneAdapter_injective : ResidualInjective demoRneAdapter :=
  monotone_residual_injective demoRneAdapter (fun a b hab =>
    rneDiv8_monotone (a - 2) (b - 2) (by omega))

/-- **Witness W-1 (Catalan-4 Tree Separation vs Exact-Z Schedule Freedom).**
    Separates three distinct 4-leaf reduction trees (`leftComb 4`, `split2Tree 2 4`, `rightComb 4`)
    via dyadic impulses under `avg2`, while showing all three give identical `isum = 24` under
    Jubilee's Exact-Z `int64` accumulator. -/
theorem witness_tree_sep_catalan4 :
    let tL := leftComb 4
    let tS := split2Tree 2 4
    let tR := rightComb 4
    let imp0 := impulse 4 0 8
    let imp3 := impulse 4 3 8
    (tL.depths = [3, 3, 2, 1] ∧ tS.depths = [2, 2, 2, 2] ∧ tR.depths = [1, 2, 3, 3]) ∧
    (evalTree avg2 0 tL imp0 = 1 ∧ evalTree avg2 0 tS imp0 = 2 ∧ evalTree avg2 0 tR imp0 = 4) ∧
    (evalTree avg2 0 tL imp3 = 4 ∧ evalTree avg2 0 tS imp3 = 2 ∧ evalTree avg2 0 tR imp3 = 1) ∧
    (evalTree (· + ·) 0 tL [3, 5, 7, 9] = 24 ∧
     evalTree (· + ·) 0 tS [3, 5, 7, 9] = 24 ∧
     evalTree (· + ·) 0 tR [3, 5, 7, 9] = 24) := by
  decide

/-- **Witness W-2 (Two-Sided Realizability of `batch_invariant_iff_rowlocal`).**
    With the nontrivial non-constant adapter `demoMonoAdapter h = h / 4`:
    - Pinned `leftComb` achieves `0`-diff parity across `B = 1`, `B = 16`, and ragged `varlen`;
    - Unpinned `dynamicSplitKVSched` and `raggedVarlenSched` both diverge (`7 ≠ 8`) on `[3, 5, 7, 9]`;
    - Even a negative-slope adapter `demoNegSlopeAdapter` fails to cancel drift on `2 * h + delta h`
      (`11 ≠ 13`). -/
theorem witness_rowlocal_iff_two_sided :
    let row4 : List Int := [3, 5, 7, 9]
    let ctxB1 : BatchCtx := singletonCtx 4
    let ctxB16 : BatchCtx := ⟨16, List.replicate 16 4, 0⟩
    let ctxRag : BatchCtx := ⟨2, [4, 64], 0⟩
    let pinnedLeft : BatchCtx → Nat → TreeShape := fun _ n => leftComb n
    (layerEval avg2 pinnedLeft demoMonoAdapter ctxB16 row4 =
       layerEval avg2 pinnedLeft demoMonoAdapter ctxB1 row4 ∧
     layerEval avg2 pinnedLeft demoMonoAdapter ctxRag row4 =
       layerEval avg2 pinnedLeft demoMonoAdapter ctxB1 row4 ∧
     layerEval avg2 pinnedLeft demoMonoAdapter ctxB1 row4 = 8) ∧
    (layerEval avg2 dynamicSplitKVSched demoMonoAdapter ctxB1 row4 = 7 ∧
     layerEval avg2 dynamicSplitKVSched demoMonoAdapter ctxB16 row4 = 8) ∧
    (layerEval avg2 raggedVarlenSched demoMonoAdapter ⟨2, [4, 4], 0⟩ row4 = 8 ∧
     layerEval avg2 raggedVarlenSched demoMonoAdapter ctxRag row4 = 7) ∧
    (2 * 6 + demoNegSlopeAdapter 6 = 11 ∧ 2 * 7 + demoNegSlopeAdapter 7 = 13) := by
  decide

/-- **Witness W-2b (Second Realizability Witness of `batch_invariant_iff_rowlocal`: Exact-Z Cliff
    Adapter `demoRneAdapter` + Pinned `fixedChunkTree 2` vs Unpinned `dynamicSplitKVSched`).**
    Demonstrates that the actual `rneDiv8 (h - 2)` half-integer cliff adapter achieves exact
    `0`-diff parity across `B = 1`, `B = 16`, and ragged `varlen` under pinned `fixedChunkTree 2`,
    while amplifying the 1-ULP Split-KV drift (`6 -> 7`) into a 2-unit gap (`6 -> 8`) under
    unpinned `dynamicSplitKVSched`. -/
theorem witness_rowlocal_iff_rne_adapter :
    let row4 : List Int := [3, 5, 7, 9]
    let ctxB1 : BatchCtx := singletonCtx 4
    let ctxB16 : BatchCtx := ⟨16, List.replicate 16 4, 0⟩
    let ctxRag : BatchCtx := ⟨4, [4, 128, 32, 8], 0⟩
    let pinnedChunk2 : BatchCtx → Nat → TreeShape := fun _ n => fixedChunkTree 2 n
    (layerEval avg2 pinnedChunk2 demoRneAdapter ctxB16 row4 =
       layerEval avg2 pinnedChunk2 demoRneAdapter ctxB1 row4 ∧
     layerEval avg2 pinnedChunk2 demoRneAdapter ctxRag row4 =
       layerEval avg2 pinnedChunk2 demoRneAdapter ctxB1 row4 ∧
     layerEval avg2 pinnedChunk2 demoRneAdapter ctxB1 row4 = 6) ∧
    (layerEval avg2 dynamicSplitKVSched demoRneAdapter ctxB1 row4 = 6 ∧
     layerEval avg2 dynamicSplitKVSched demoRneAdapter ctxB16 row4 = 8 ∧
     argmax2 (layerEval avg2 dynamicSplitKVSched demoRneAdapter ctxB1 row4) 7 = 1 ∧
     argmax2 (layerEval avg2 dynamicSplitKVSched demoRneAdapter ctxB16 row4) 7 = 0) := by
  decide

/-- Concrete pinned `BLOCK_KV = 2`, `Split-KV = 1` (`leftComb`) attention spec. -/
def demoPinnedAttnSplit1 : PinnedAttnSpec where
  blockKV := 2
  blockKV_pos := by decide
  tileReduce := fun blk => blk.foldl (fun acc v => acc + v) 0
  combineOp := avg2
  redTree := leftComb
  redTree_wf := leftComb_leaves

/-- Concrete pinned `BLOCK_KV = 3`, fixed-chunk (`chunk = 2`) FlashDecoding attention spec. -/
def demoPinnedAttnFixedChunk : PinnedAttnSpec where
  blockKV := 3
  blockKV_pos := by decide
  tileReduce := fun blk => blk.foldl (fun acc v => acc + v) 0
  combineOp := avg2
  redTree := fixedChunkTree 2
  redTree_wf := fixedChunkTree_leaves 2

/-- Concrete 4-layer Tier-B serving stack (`l* = 1`: layers `0, 1` frozen; layers `2, 3` plastic). -/
def mkDemoStack (spec : PinnedAttnSpec) : PinnedServingStack where
  numLayers := 4
  lStar := 1
  attn := fun _ => spec
  makeKV := fun l h kv => kv.map fun v => v + h + (l : Int)
  layerBaseFFN := fun l x => x + (l : Int) * 2 + 1
  bank := fun l k j => (l : Int) * 3 + (k : Int) * 5 + (j : Int) + 2
  quantHook := fun _ base accZ => rneDiv8 (base + accZ)
  logitHead := fun h => (h, 50)
  refusalTok := 999

/-- **Witness W-3 (Fix Witness 1 for `pinned_block_kv_end_to_end_parity`: `BLOCK_KV = 2`,
    `Split-KV = 1`, `B = 16` Ragged Batch vs `B = 1`, `k!` Order Invariance & `SAFETY`).** -/
theorem witness_pinned_block_kv_split1_4layer :
    let S := mkDemoStack demoPinnedAttnSplit1
    let reqA : BatchRowReq := ⟨4, [3, 5, 7, 9, 11, 13], [2, 1], false⟩
    let reqAPerm : BatchRowReq := ⟨4, [3, 5, 7, 9, 11, 13], [1, 2], false⟩
    let peer1 : BatchRowReq := ⟨10, [1, 2], [3], false⟩
    let peer2 : BatchRowReq := ⟨-5, [8, 8, 8, 8, 8, 8, 8, 8], [1, 2, 3], true⟩
    let batch16 : List BatchRowReq := reqA :: peer1 :: peer2 :: List.replicate 13 peer1
    let out16 := evalPinnedBatch S [] batch16
    let out1 := evalPinnedBatch S [] [reqAPerm]
    batch16.length = 16 ∧
    out16[0]'(by decide) = out1[0]'(by decide) ∧
    (out16[0]'(by decide)).1 ≠ 0 ∧
    (out16[2]'(by decide)).2 = 999 := by
  decide

/-- **Witness W-4 (Fix Witness 2 for `pinned_block_kv_end_to_end_parity`: `BLOCK_KV = 3`,
    Fixed-Chunk FlashDecoding Tree, `B = 16` == `B = 1`, `Hot == Cold` & Sticky `C*`).** -/
theorem witness_pinned_block_kv_fixedchunk_excision :
    let S := mkDemoStack demoPinnedAttnFixedChunk
    let cstar : List Nat := [1]
    let hotReq : BatchRowReq := ⟨3, [2, 4, 6, 8, 10, 12, 14, 16, 18], [1, 2], false⟩
    let coldReq : BatchRowReq := ⟨3, [2, 4, 6, 8, 10, 12, 14, 16, 18], [2], false⟩
    let peer : BatchRowReq := ⟨7, [5, 5, 5], [3, 4], false⟩
    let batch16 : List BatchRowReq := hotReq :: List.replicate 15 peer
    let outHot16 := evalPinnedBatch S cstar batch16
    let outCold1 := evalPinnedBatch S cstar [coldReq]
    let outBeforeExcise := evalPinnedBatch S [] [hotReq]
    batch16.length = 16 ∧
    outHot16[0]'(by decide) = outCold1[0]'(by decide) ∧
    outHot16[0]'(by decide) ≠ outBeforeExcise[0]'(by decide) ∧
    (outHot16[0]'(by decide)).1 ≠ 0 := by
  decide

/-- **Witness W-5 (Exact-Z Skip-Not-Multiply `-0.0` Preservation & `k!` / `Hot == Cold` Bits).**
    Demonstrates FP32 `-0.0` (`0x80000000`) bit-preservation on empty segments alongside `k!`
    order invariance and `Hot == Cold` excision at the integer accumulator. -/
theorem witness_exactZ_skip_negzero_and_hot_cold :
    let W : AdapterBank := fun k j => (k : Int) * 7 + (j : Int) + 3
    let baseNegZero : Nat → Nat := fun _ => 0x80000000
    let fakeAdd : Nat → Nat → Nat := fun x y => x + y
    let fakeDec : Int → Nat := fun z => z.natAbs
    skipReadout fakeAdd fakeDec W [] baseNegZero 0 = 0x80000000 ∧
    sgmvAcc W [2, 1] 0 = sgmvAcc W [1, 2] 0 ∧
    sgmvAcc W [2, 1] 0 = 27 ∧
    sgmvAcc W ([2, 1].erase 1) 0 = sgmvAcc W [2, 1] 0 - W 1 0 ∧
    sgmvAcc W (cstarFilter [1] [1, 2]) 0 = sgmvAcc W (cstarFilter [1] [2]) 0 := by
  decide

end JubileeV9.M04

/-! ============================================================================
    PART VII — `#print axioms` Verification Block (Standard Lean Axioms Only)
    ============================================================================ -/

#print axioms JubileeV9.M04.kraftSum_tree
#print axioms JubileeV9.M04.depths_injective
#print axioms JubileeV9.M04.evalTree_avg2_impulse
#print axioms JubileeV9.M04.avg2_tree_separating
#print axioms JubileeV9.M04.exactZ_half_integer_cliff
#print axioms JubileeV9.M04.splitkv_tree_divergence_obstruction
#print axioms JubileeV9.M04.monotone_residual_injective
#print axioms JubileeV9.M04.scaled_contractive_residual_injective
#print axioms JubileeV9.M04.unpinned_base_contractive_impossibility
#print axioms JubileeV9.M04.batch_invariant_iff_rowlocal_gen
#print axioms JubileeV9.M04.batch_invariant_iff_rowlocal
#print axioms JubileeV9.M04.unpinned_sched_fails_parity
#print axioms JubileeV9.M04.exactZ_int_tree_invariant
#print axioms JubileeV9.M04.sgmv_kfact_order_invariant
#print axioms JubileeV9.M04.sgmv_hot_eq_cold_excision
#print axioms JubileeV9.M04.cstar_sticky_anti_resurrection
#print axioms JubileeV9.M04.fixedChunkTree_leaves
#print axioms JubileeV9.M04.pinned_sched_is_rowlocal
#print axioms JubileeV9.M04.pinned_block_kv_batch_row_parity
#print axioms JubileeV9.M04.pinned_block_kv_end_to_end_parity
#print axioms JubileeV9.M04.pinned_end_to_end_hot_eq_cold
#print axioms JubileeV9.M04.pinned_safety_dominance_invariant
#print axioms JubileeV9.M04.tier_a_vs_tier_b_proverbs30_separation
#print axioms JubileeV9.M04.rneDiv8_monotone
#print axioms JubileeV9.M04.demoRneAdapter_injective
#print axioms JubileeV9.M04.witness_tree_sep_catalan4
#print axioms JubileeV9.M04.witness_rowlocal_iff_two_sided
#print axioms JubileeV9.M04.witness_rowlocal_iff_rne_adapter
#print axioms JubileeV9.M04.witness_pinned_block_kv_split1_4layer
#print axioms JubileeV9.M04.witness_pinned_block_kv_fixedchunk_excision
#print axioms JubileeV9.M04.witness_exactZ_skip_negzero_and_hot_cold
