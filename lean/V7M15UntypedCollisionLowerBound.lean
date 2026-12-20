/-!
# V7-M15 — Wall 3: Unconditional untyped query lower bound and
# state-visible meet-in-the-middle collision lower bound

Pure `Init` Lean 4 (no Mathlib, no Std import). No escape hatches of any kind; only the
three standard foundations are used (see `REPORT.md` for the verbatim foundations audit).
Compiles standalone under `-DwarningAsError=true`.

Stage-2 deduplicated miner synthesising the two Wall-3 stage-1 scouts
(Claude `V7-C03`, Track-A `V7-A03`). Everything is re-proved here so the file is
self-contained.

What is proved (all in namespace `JubileeV7.M15`):

* §1  Typed, query-directed execution: a typed relation chain of length `H` is
      answered with **at most `H` key probes, exactly `H` on success**.
* §2  Typed overlay bank: `k!` enrollment-order invariance (`answer_perm`) and
      bit-exact excision (`hot_eq_cold_bank`, list equality ⇒ `DelSHA = 0`).
* §3  Adaptive Boolean decision trees: `oracle_minimax` (Upper == Lower = `n`).
* §4  **Untyped black-box plan oracle** (`K` skills, `H` hops, a goal predicate on
      whole plan words, nothing else visible): every adaptive deterministic decider
      needs **exactly `K^H`** probes; brute force attains it
      (`untyped_query_lower_bound_k_pow_h`). Unconditional — no ETH.
* §5  **State-visible collision model** (meet-in-the-middle is possible: the
      forward frontier exposes `nL` opaque midpoint states, the backward frontier
      `nR`; a plan exists iff a forward state equals a backward state). Every
      adaptive deterministic decider needs **exactly `nL + nR`** state probes,
      and the dictionary MITM attains it (`state_visible_collision_exact`).
      With untyped full fan-out `nL = K^a`, `nR = K^b`, `a + b = H`, this is
      `K^a + K^b ≥ K^⌈H/2⌉` = `Ω(K^{H/2})` for every split, and the balanced split
      attains `≤ 2·K^⌈H/2⌉` (`state_visible_collision_lower_bound`).
* §6  Separation: typed indexing costs `≤ H`; untyped costs `≥ K^⌈H/2⌉` even with
      MITM and `K^H` without it; `H < K^H` for `K ≥ 2`
      (`untyped_vs_typed_separation_witness`, `typed_untyped_gap`).
* §7  Concrete witnesses and obstruction countermodels.

Scope (honest): the lower bounds are query (probe) counts in the stated oracle
models. RAM-level work of the dictionary step, randomized error rates and GPU
behaviour are outside this file.
-/

namespace JubileeV7.M15

/-! ## §0  Small arithmetic and list helpers (pure `Init`) -/

theorem pow_pos_of_pos (K : Nat) (hK : 0 < K) : ∀ n, 0 < K ^ n
  | 0 => by simp
  | n + 1 => by
    rw [Nat.pow_succ]
    exact Nat.mul_pos (pow_pos_of_pos K hK n) hK

theorem lt_pow_of_two_le (K : Nat) (hK : 2 ≤ K) : ∀ H, H < K ^ H
  | 0 => by simp
  | H + 1 => by
    have ih := lt_pow_of_two_le K hK H
    have h1 : K ^ H * 2 ≤ K ^ H * K := Nat.mul_le_mul_left _ hK
    rw [Nat.pow_succ]
    omega

/-- Pigeonhole for lists: a duplicate-free list contained in another is no longer. -/
theorem nodup_subset_length {β : Type} [DecidableEq β] :
    ∀ (L M : List β), L.Nodup → (∀ x ∈ L, x ∈ M) → L.length ≤ M.length
  | [], _, _, _ => Nat.zero_le _
  | x :: xs, M, hn, hs => by
    have hn' := List.nodup_cons.mp hn
    have hxs : ∀ y ∈ xs, y ∈ M.erase x := by
      intro y hy
      have hyx : y ≠ x := fun h => hn'.1 (h ▸ hy)
      exact (List.mem_erase_of_ne hyx).mpr (hs y (List.mem_cons_of_mem x hy))
    have ih := nodup_subset_length xs (M.erase x) hn'.2 hxs
    rw [List.length_erase_of_mem (hs x (List.mem_cons_self ..))] at ih
    have hpos : 0 < M.length := List.length_pos_of_mem (hs x (List.mem_cons_self ..))
    simp only [List.length_cons]
    omega

/-! ## §1  Typed query-directed execution -/

/-- Run a plan (list of typed scope tags) through a deterministic step that may fail. -/
def run {S : Type} (step : Nat → S → Option S) : List Nat → S → Option S
  | [], s => some s
  | k :: ks, s =>
    match step k s with
    | some s' => run step ks s'
    | none => none

/-- Instrumented executor: also counts key probes (one per attempted hop). -/
def runCount {S : Type} (step : Nat → S → Option S) : List Nat → S → Option S × Nat
  | [], s => (some s, 0)
  | k :: ks, s =>
    match step k s with
    | some s' => ((runCount step ks s').1, (runCount step ks s').2 + 1)
    | none => (none, 1)

theorem runCount_fst {S : Type} (step : Nat → S → Option S) (ks : List Nat) (s : S) :
    (runCount step ks s).1 = run step ks s := by
  induction ks generalizing s with
  | nil => rfl
  | cons k ks ih =>
    simp only [runCount, run]
    cases step k s with
    | none => rfl
    | some s' => exact ih s'

/-- **Typed upper bound (Upper == H on success).** A typed, key-indexed executor makes at
most `H = |plan|` probes, and exactly `H` whenever the plan succeeds. -/
theorem typed_probes_exact {S : Type} (step : Nat → S → Option S) (ks : List Nat) (s : S) :
    (runCount step ks s).2 ≤ ks.length ∧
    (run step ks s ≠ none → (runCount step ks s).2 = ks.length) := by
  induction ks generalizing s with
  | nil => exact ⟨Nat.le_refl 0, fun _ => rfl⟩
  | cons k ks ih =>
    cases hs : step k s with
    | none =>
      have e1 : runCount step (k :: ks) s = (none, 1) := by simp only [runCount, hs]
      have e2 : run step (k :: ks) s = none := by simp only [run, hs]
      rw [e1, e2]
      exact ⟨show 1 ≤ ks.length + 1 by omega, fun h => absurd rfl h⟩
    | some s' =>
      have e1 : runCount step (k :: ks) s =
          ((runCount step ks s').1, (runCount step ks s').2 + 1) := by
        simp only [runCount, hs]
      have e2 : run step (k :: ks) s = run step ks s' := by simp only [run, hs]
      rw [e1, e2]
      have h := ih s'
      refine ⟨show (runCount step ks s').2 + 1 ≤ ks.length + 1 by omega, fun hne => ?_⟩
      show (runCount step ks s').2 + 1 = ks.length + 1
      rw [h.2 hne]

/-! ## §2  Typed overlay bank: `k!` invariance and `Hot == Cold` -/

/-- A typed skill interface: `subj` = PreconditionCone anchor, `rel` = ScopeTag,
`obj` = PostconditionDelta, `uid` = enrollment stamp. -/
structure Iface where
  uid : Nat
  subj : Nat
  rel : Nat
  obj : Nat
deriving DecidableEq, Repr

abbrev Bank := List Iface
abbrev Base := Nat → Nat → Option Nat

def keyMatch (s r : Nat) (k : Iface) : Bool := k.subj == s && k.rel == r

/-- Query-time typed resolution: overlay by key, else frozen base. -/
def lookup (base : Base) (B : Bank) (s r : Nat) : Option Nat :=
  match B.find? (keyMatch s r) with
  | some k => some k.obj
  | none => base s r

def hop (base : Base) (B : Bank) (r s : Nat) : Option Nat := lookup base B s r

def chainAnswer (base : Base) (B : Bank) (s : Nat) (rels : List Nat) : Option Nat :=
  run (hop base B) rels s

/-- One live postcondition per typed key. -/
def Functional (B : Bank) : Prop :=
  ∀ a ∈ B, ∀ b ∈ B, a.subj = b.subj → a.rel = b.rel → a.obj = b.obj

theorem keyMatch_iff (s r : Nat) (k : Iface) :
    keyMatch s r k = true ↔ k.subj = s ∧ k.rel = r := by
  simp [keyMatch]

theorem lookup_congr (base : Base) {B C : Bank} (hmem : ∀ x, x ∈ B ↔ x ∈ C)
    (hf : Functional B) (s r : Nat) : lookup base B s r = lookup base C s r := by
  unfold lookup
  cases hB : B.find? (keyMatch s r) with
  | none =>
    cases hC : C.find? (keyMatch s r) with
    | none => rfl
    | some c =>
      exfalso
      exact List.find?_eq_none.mp hB c ((hmem c).mpr (List.mem_of_find?_eq_some hC))
        (List.find?_some hC)
  | some b =>
    cases hC : C.find? (keyMatch s r) with
    | none =>
      exfalso
      exact List.find?_eq_none.mp hC b ((hmem b).mp (List.mem_of_find?_eq_some hB))
        (List.find?_some hB)
    | some c =>
      have hbm : b ∈ B := List.mem_of_find?_eq_some hB
      have hbp := (keyMatch_iff s r b).mp (List.find?_some hB)
      have hcm : c ∈ B := (hmem c).mpr (List.mem_of_find?_eq_some hC)
      have hcp := (keyMatch_iff s r c).mp (List.find?_some hC)
      have hobj : b.obj = c.obj :=
        hf b hbm c hcm (by rw [hbp.1, hcp.1]) (by rw [hbp.2, hcp.2])
      show some b.obj = some c.obj
      rw [hobj]

/-- **`k!` enrollment-order invariance.** Every permutation of a functional overlay gives
the identical multi-hop answer. -/
theorem answer_perm (base : Base) {B C : Bank} (hp : B.Perm C) (hf : Functional B)
    (s : Nat) (rels : List Nat) : chainAnswer base B s rels = chainAnswer base C s rels := by
  have h : hop base B = hop base C := by
    funext r s'
    exact lookup_congr base (fun _ => hp.mem_iff) hf s' r
  unfold chainAnswer
  rw [h]

def excise (B : Bank) (u : Nat) : Bank := B.filter (fun k => k.uid != u)

theorem excise_fresh (B : Bank) (u : Nat) (h : ∀ k ∈ B, k.uid ≠ u) : excise B u = B := by
  unfold excise
  apply List.filter_eq_self.mpr
  intro k hk
  exact bne_iff_ne.mpr (h k hk)

/-- **`Hot == Cold`, `DelSHA = 0`.** Excising a freshly stamped fact, wherever it was
enrolled, returns literally the same overlay list as never enrolling it. -/
theorem hot_eq_cold_bank (B C : Bank) (e : Iface)
    (hB : ∀ k ∈ B, k.uid ≠ e.uid) (hC : ∀ k ∈ C, k.uid ≠ e.uid) :
    excise (B ++ e :: C) e.uid = B ++ C := by
  have h1 := excise_fresh B e.uid hB
  have h2 := excise_fresh C e.uid hC
  unfold excise at h1 h2 ⊢
  rw [List.filter_append, List.filter_cons, h1, h2]
  simp

/-! ## §3  Adaptive Boolean decision trees (point-probe oracle) -/

/-- An adaptive deterministic decision procedure: probe position `i`, branch on the bit. -/
inductive BTree where
  | leaf (b : Bool)
  | ask (i : Nat) (no yes : BTree)

def evalB (f : Nat → Bool) : BTree → Bool
  | .leaf b => b
  | .ask i no yes => if f i then evalB f yes else evalB f no

def probesB (f : Nat → Bool) : BTree → List Nat
  | .leaf _ => []
  | .ask i no yes => i :: (if f i then probesB f yes else probesB f no)

/-- Brute force: scan the positions left to right, stop on the first hit. -/
def scan : List Nat → BTree
  | [] => .leaf false
  | i :: is => .ask i (scan is) (.leaf true)

def SolvesOr (n : Nat) (t : BTree) : Prop := ∀ f, evalB f t = (List.range n).any f
def blank : Nat → Bool := fun _ => false
def spike (j : Nat) : Nat → Bool := fun i => decide (i = j)

/-- Adversary core: an unprobed position is invisible on the blank instance. -/
theorem blind_spot (t : BTree) (j : Nat) (h : j ∉ probesB blank t) :
    evalB (spike j) t = evalB blank t := by
  induction t with
  | leaf => rfl
  | ask i l r ih _ =>
    simp [probesB, blank] at h
    have ne : spike j i = false := by simp [spike, Ne.symm h.1]
    simp only [evalB, ne, Bool.false_eq_true, ↓reduceIte, show blank i = false from rfl]
    exact ih h.2

theorem all_probed (n : Nat) (t : BTree) (h : SolvesOr n t) :
    ∀ j ∈ List.range n, j ∈ probesB blank t := by
  intro j hj
  by_cases e : j ∈ probesB blank t
  · exact e
  · have trap := blind_spot t j e
    rw [h, h] at trap
    have one : (List.range n).any (spike j) = true :=
      List.any_eq_true.mpr ⟨j, hj, by simp [spike]⟩
    simp [one, blank] at trap

theorem scan_bound (xs : List Nat) (f : Nat → Bool) :
    evalB f (scan xs) = xs.any f ∧ (probesB f (scan xs)).length ≤ xs.length := by
  induction xs with
  | nil => simp [scan, evalB, probesB]
  | cons i xs ih =>
    cases h : f i <;> simp [scan, evalB, probesB, h, ih.1, ih.2]

/-- **Upper == Lower = `n`** for deciding an `n`-bit OR with point probes. -/
theorem oracle_minimax (n : Nat) :
    (∃ t, SolvesOr n t ∧ ∀ f, (probesB f t).length ≤ n) ∧
    ∀ t, SolvesOr n t → n ≤ (probesB blank t).length := by
  refine ⟨⟨scan (List.range n), fun f => (scan_bound _ f).1,
    fun f => by simpa using (scan_bound (List.range n) f).2⟩, ?_⟩
  intro t h
  have := nodup_subset_length (List.range n) (probesB blank t) List.nodup_range
    (all_probed n t h)
  simpa using this

/-! ## §4  Untyped black-box plan oracle: exactly `K^H` -/

/-- Plan word `w` (skills `< K`, least significant first) as a position of the oracle. -/
def number (k : Nat) : List Nat → Nat
  | [] => 0
  | i :: is => i + k * number k is

def digits (k : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | n + 1, x => (x % k) :: digits k n (x / k)

/-- A legal untyped plan: exactly `n` hops, each any of the `k` skills (no cone sparsity). -/
def legal (k n : Nat) (w : List Nat) : Prop := w.length = n ∧ ∀ a ∈ w, a < k

/-- The plan-word encoding is a bijection of legal plans onto `[0, k^n)`. -/
theorem representable (k n x : Nat) (hk : 0 < k) :
    x < k ^ n ↔ ∃ w, legal k n w ∧ number k w = x := by
  induction n generalizing x with
  | zero =>
    constructor
    · intro h
      simp only [Nat.pow_zero] at h
      exact ⟨[], by simp [legal], by simp [number]; omega⟩
    · rintro ⟨w, ⟨len, _⟩, rfl⟩
      have : w = [] := List.length_eq_zero_iff.mp len
      simp [this, number]
  | succ n ih =>
    rw [Nat.pow_succ']
    constructor
    · intro h
      obtain ⟨w, ⟨len, b⟩, e⟩ := (ih (x / k)).mp (Nat.div_lt_of_lt_mul h)
      exact ⟨x % k :: w, ⟨by simp [len], List.forall_mem_cons.mpr ⟨Nat.mod_lt _ hk, b⟩⟩,
        by rw [number, e, Nat.mod_add_div]⟩
    · rintro ⟨w, ⟨len, b⟩, rfl⟩
      cases w with
      | nil => simp at len
      | cons i w =>
        obtain ⟨bi, bw⟩ := List.forall_mem_cons.mp b
        have small := (ih (number k w)).mpr ⟨w, ⟨by simpa using len, bw⟩, rfl⟩
        have le := Nat.mul_le_mul_left k small
        change k * (number k w + 1) ≤ k * k ^ n at le
        rw [Nat.mul_succ] at le
        rw [number]
        omega

/-- `t` decides "some length-`H` untyped plan satisfies the black-box goal predicate". -/
def DecidesPlans (K H : Nat) (t : BTree) : Prop :=
  ∀ f, evalB f t = true ↔ ∃ w, legal K H w ∧ f (number K w) = true

theorem decidesPlans_iff (K H : Nat) (hK : 0 < K) (t : BTree) :
    DecidesPlans K H t ↔ SolvesOr (K ^ H) t := by
  have hit : ∀ f : Nat → Bool, (List.range (K ^ H)).any f = true ↔
      ∃ w, legal K H w ∧ f (number K w) = true := by
    intro f
    rw [List.any_eq_true]
    constructor
    · rintro ⟨x, hx, e⟩
      obtain ⟨w, b, rfl⟩ := (representable K H x hK).mp (List.mem_range.mp hx)
      exact ⟨w, b, e⟩
    · rintro ⟨w, b, e⟩
      exact ⟨_, List.mem_range.mpr ((representable K H _ hK).mpr ⟨w, b, rfl⟩), e⟩
  constructor
  · intro h f
    have same := (h f).trans (hit f).symm
    cases a : evalB f t <;> cases b : (List.range (K ^ H)).any f <;> simp [a, b] at same ⊢
  · intro h f
    rw [h, hit]

/-- **THEOREM (Unconditional untyped query lower bound, matched by brute force).**
Against a black-box goal predicate on whole untyped plans (`K` skills, `H` hops, no
cone sparsity, no visible intermediate state), brute force decides feasibility with at
most `K^H` probes on every instance, and **every** adaptive deterministic decider spends
at least `K^H` probes on the infeasible (blank) instance. Upper == Lower = `K^H`.
No ETH or other complexity assumption is used. -/
theorem untyped_query_lower_bound_k_pow_h (K H : Nat) (hK : 0 < K) :
    (∃ t, DecidesPlans K H t ∧ ∀ f, (probesB f t).length ≤ K ^ H) ∧
    ∀ t, DecidesPlans K H t → K ^ H ≤ (probesB blank t).length := by
  simp only [decidesPlans_iff K H hK]
  exact oracle_minimax _

/-- Obstruction form: any decider with fewer than `K^H` probes on blank is wrong somewhere. -/
theorem untyped_budget_miss (K H : Nat) (hK : 0 < K) (t : BTree)
    (hb : (probesB blank t).length < K ^ H) : ¬ DecidesPlans K H t := fun hd => by
  have := (untyped_query_lower_bound_k_pow_h K H hK).2 t hd
  omega

/-! ## §5  State-visible collision model: exactly `nL + nR` -/

/-- A state probe: `side = false` reads the `idx`-th forward (prefix) midpoint state,
`side = true` the `idx`-th backward (suffix) midpoint state. -/
structure Q where
  side : Bool
  idx : Nat
deriving DecidableEq, Repr

/-- A state-visible instance: every frontier position shows an opaque state label. -/
abbrev SOracle := Q → Nat

def fwd (u : Nat) : Q := ⟨false, u⟩
def bwd (v : Nat) : Q := ⟨true, v⟩

theorem fwd_ne_bwd (u v : Nat) : fwd u ≠ bwd v := by simp [fwd, bwd]

/-- A plan exists iff some forward midpoint state meets some backward midpoint state. -/
def Collide (nL nR : Nat) (O : SOracle) : Prop :=
  ∃ u, u < nL ∧ ∃ v, v < nR ∧ O (fwd u) = O (bwd v)

def collB (nL nR : Nat) (O : SOracle) : Bool :=
  (List.range nL).any fun u => (List.range nR).any fun v => O (fwd u) == O (bwd v)

theorem collB_iff (nL nR : Nat) (O : SOracle) : collB nL nR O = true ↔ Collide nL nR O := by
  simp only [collB, Collide, List.any_eq_true, List.mem_range, beq_iff_eq]

/-- Adaptive decision trees that read whole states (infinite branching on the label). -/
inductive CTree where
  | leaf (b : Bool)
  | ask (q : Q) (k : Nat → CTree)

def canswer (O : SOracle) : CTree → Bool
  | .leaf b => b
  | .ask q k => canswer O (k (O q))

def cprobes (O : SOracle) : CTree → List Q
  | .leaf _ => []
  | .ask q k => q :: cprobes O (k (O q))

def CDecides (nL nR : Nat) (t : CTree) : Prop :=
  ∀ O, canswer O t = true ↔ Collide nL nR O

/-- Two instances that agree on everything the tree reads get the same answer. -/
theorem ctree_agree (O O' : SOracle) : ∀ t : CTree,
    (∀ q ∈ cprobes O t, O q = O' q) → canswer O t = canswer O' t
  | .leaf _, _ => rfl
  | .ask q k, h => by
    have hq : O q = O' q := h q (List.mem_cons_self ..)
    show canswer O (k (O q)) = canswer O' (k (O' q))
    rw [← hq]
    exact ctree_agree O O' (k (O q)) (fun q' hq' => h q' (List.mem_cons_of_mem _ hq'))

/-- The all-distinct (no-plan) instance used by the adversary. -/
def dist : SOracle := fun q => 2 * q.idx + q.side.toNat

theorem dist_no_collide (nL nR : Nat) : ¬ Collide nL nR dist := by
  rintro ⟨u, _, v, _, h⟩
  have h' : 2 * u = 2 * v + 1 := h
  omega

def override (O : SOracle) (p : Q) (val : Nat) : SOracle := fun q => if q = p then val else O q

theorem override_self (O : SOracle) (p : Q) (val : Nat) : override O p val p = val := by
  simp [override]

theorem override_ne (O : SOracle) (p : Q) (val : Nat) (q : Q) (h : q ≠ p) :
    override O p val q = O q := by
  simp [override, h]

theorem canswer_dist_false (nL nR : Nat) (t : CTree) (ht : CDecides nL nR t) :
    canswer dist t = false := by
  cases h : canswer dist t with
  | false => rfl
  | true => exact absurd ((ht dist).mp h) (dist_no_collide nL nR)

/-- **Adversary.** On the all-distinct instance, a correct decider must read every forward
and every backward midpoint state (one unread state could be set to collide). -/
theorem state_visible_all_probed (nL nR : Nat) (hL : 0 < nL) (hR : 0 < nR) (t : CTree)
    (ht : CDecides nL nR t) :
    (∀ u, u < nL → fwd u ∈ cprobes dist t) ∧ (∀ v, v < nR → bwd v ∈ cprobes dist t) := by
  have hfalse := canswer_dist_false nL nR t ht
  constructor
  · intro u hu
    apply Classical.byContradiction
    intro hnot
    have hag : ∀ q ∈ cprobes dist t, dist q = override dist (fwd u) (dist (bwd 0)) q := by
      intro q hq
      have hne : q ≠ fwd u := fun e => hnot (by rw [← e]; exact hq)
      rw [override_ne _ _ _ _ hne]
    have heq := ctree_agree dist _ t hag
    have hcol : Collide nL nR (override dist (fwd u) (dist (bwd 0))) := by
      refine ⟨u, hu, 0, hR, ?_⟩
      rw [override_self, override_ne _ _ _ _ (Ne.symm (fwd_ne_bwd u 0))]
    have htrue := (ht _).mpr hcol
    rw [← heq, hfalse] at htrue
    exact Bool.false_ne_true htrue
  · intro v hv
    apply Classical.byContradiction
    intro hnot
    have hag : ∀ q ∈ cprobes dist t, dist q = override dist (bwd v) (dist (fwd 0)) q := by
      intro q hq
      have hne : q ≠ bwd v := fun e => hnot (by rw [← e]; exact hq)
      rw [override_ne _ _ _ _ hne]
    have heq := ctree_agree dist _ t hag
    have hcol : Collide nL nR (override dist (bwd v) (dist (fwd 0))) := by
      refine ⟨0, hL, v, hv, ?_⟩
      rw [override_self, override_ne _ _ _ _ (fwd_ne_bwd 0 v)]
    have htrue := (ht _).mpr hcol
    rw [← heq, hfalse] at htrue
    exact Bool.false_ne_true htrue

/-- All `nL + nR` midpoint positions. -/
def allQ (nL nR : Nat) : List Q := (List.range nL).map fwd ++ (List.range nR).map bwd

theorem allQ_length (nL nR : Nat) : (allQ nL nR).length = nL + nR := by
  simp [allQ]

theorem allQ_nodup (nL nR : Nat) : (allQ nL nR).Nodup := by
  unfold allQ
  refine List.nodup_append.mpr ⟨?_, ?_, ?_⟩
  · exact List.pairwise_map.mpr
      (List.Pairwise.imp (fun h e => h (congrArg Q.idx e)) List.nodup_range)
  · exact List.pairwise_map.mpr
      (List.Pairwise.imp (fun h e => h (congrArg Q.idx e)) List.nodup_range)
  · intro a ha b hb hab
    rcases List.mem_map.mp ha with ⟨u, _, rfl⟩
    rcases List.mem_map.mp hb with ⟨v, _, rfl⟩
    exact fwd_ne_bwd u v hab

theorem fwd_mem_allQ {nL u : Nat} (nR : Nat) (hu : u < nL) : fwd u ∈ allQ nL nR :=
  List.mem_append_left _ (List.mem_map.mpr ⟨u, List.mem_range.mpr hu, rfl⟩)

theorem bwd_mem_allQ (nL : Nat) {nR v : Nat} (hv : v < nR) : bwd v ∈ allQ nL nR :=
  List.mem_append_right _ (List.mem_map.mpr ⟨v, List.mem_range.mpr hv, rfl⟩)

/-- Feasibility depends only on the `nL + nR` midpoint states. -/
theorem collide_congr (nL nR : Nat) (O O' : SOracle) (h : ∀ q ∈ allQ nL nR, O q = O' q) :
    Collide nL nR O ↔ Collide nL nR O' := by
  constructor
  · rintro ⟨u, hu, v, hv, e⟩
    refine ⟨u, hu, v, hv, ?_⟩
    rw [← h _ (fwd_mem_allQ nR hu), ← h _ (bwd_mem_allQ nL hv)]
    exact e
  · rintro ⟨u, hu, v, hv, e⟩
    refine ⟨u, hu, v, hv, ?_⟩
    rw [h _ (fwd_mem_allQ nR hu), h _ (bwd_mem_allQ nL hv)]
    exact e

/-- Read the listed states into a table, then decide from the table (dictionary MITM). -/
def gather (fin : SOracle → Bool) : List Q → SOracle → CTree
  | [], tab => .leaf (fin tab)
  | q :: qs, tab => .ask q (fun n => gather fin qs (override tab q n))

def patch (O : SOracle) (qs : List Q) (tab : SOracle) : SOracle :=
  fun q => if q ∈ qs then O q else tab q

theorem gather_spec (O : SOracle) (fin : SOracle → Bool) : ∀ (qs : List Q) (tab : SOracle),
    canswer O (gather fin qs tab) = fin (patch O qs tab) ∧ cprobes O (gather fin qs tab) = qs
  | [], tab => by
    refine ⟨?_, rfl⟩
    show fin tab = fin (patch O [] tab)
    have hp : patch O [] tab = tab := by
      funext q
      simp [patch]
    rw [hp]
  | q :: qs, tab => by
    have ih := gather_spec O fin qs (override tab q (O q))
    refine ⟨?_, ?_⟩
    · show canswer O (gather fin qs (override tab q (O q))) = fin (patch O (q :: qs) tab)
      rw [ih.1]
      congr 1
      funext q'
      simp only [patch, override, List.mem_cons]
      by_cases h1 : q' ∈ qs <;> by_cases h2 : q' = q <;> simp [h1, h2]
    · show q :: cprobes O (gather fin qs (override tab q (O q))) = q :: qs
      rw [ih.2]

/-- The state-visible meet-in-the-middle decider. -/
def mitmTree (nL nR : Nat) : CTree := gather (collB nL nR) (allQ nL nR) (fun _ => 0)

theorem mitm_correct (nL nR : Nat) : CDecides nL nR (mitmTree nL nR) := by
  intro O
  unfold mitmTree
  rw [(gather_spec O (collB nL nR) (allQ nL nR) (fun _ => 0)).1, collB_iff]
  apply collide_congr
  intro q hq
  simp [patch, hq]

theorem mitm_probes (nL nR : Nat) (O : SOracle) :
    (cprobes O (mitmTree nL nR)).length = nL + nR := by
  unfold mitmTree
  rw [(gather_spec O (collB nL nR) (allQ nL nR) (fun _ => 0)).2, allQ_length]

/-- **THEOREM (State-visible collision bound, Upper == Lower = `nL + nR`).** The dictionary
MITM decider reads exactly `nL + nR` midpoint states on every instance, and every adaptive
deterministic decider reads at least `nL + nR` states on the no-plan instance. -/
theorem state_visible_collision_exact (nL nR : Nat) (hL : 0 < nL) (hR : 0 < nR) :
    (∃ t, CDecides nL nR t ∧ ∀ O, (cprobes O t).length = nL + nR) ∧
    ∀ t, CDecides nL nR t → nL + nR ≤ (cprobes dist t).length := by
  refine ⟨⟨mitmTree nL nR, mitm_correct nL nR, mitm_probes nL nR⟩, ?_⟩
  intro t ht
  have hall := state_visible_all_probed nL nR hL hR t ht
  have hsub : ∀ q ∈ allQ nL nR, q ∈ cprobes dist t := by
    intro q hq
    rcases List.mem_append.mp hq with h | h
    · rcases List.mem_map.mp h with ⟨u, hu, rfl⟩
      exact hall.1 u (List.mem_range.mp hu)
    · rcases List.mem_map.mp h with ⟨v, hv, rfl⟩
      exact hall.2 v (List.mem_range.mp hv)
  have := nodup_subset_length (allQ nL nR) (cprobes dist t) (allQ_nodup nL nR) hsub
  rw [allQ_length] at this
  exact this

theorem ceil_half_le_split (K a b : Nat) (hK : 0 < K) :
    K ^ ((a + b + 1) / 2) ≤ K ^ a + K ^ b := by
  by_cases hab : a ≤ b
  · have h1 : K ^ ((a + b + 1) / 2) ≤ K ^ b := Nat.pow_le_pow_right hK (by omega)
    omega
  · have h1 : K ^ ((a + b + 1) / 2) ≤ K ^ a := Nat.pow_le_pow_right hK (by omega)
    omega

theorem balanced_split_le (K H : Nat) (hK : 0 < K) :
    K ^ ((H + 1) / 2) + K ^ (H / 2) ≤ 2 * K ^ ((H + 1) / 2) := by
  have h1 : K ^ (H / 2) ≤ K ^ ((H + 1) / 2) := Nat.pow_le_pow_right hK (by omega)
  omega

/-- **THEOREM (State-visible meet-in-the-middle collision lower bound, `Ω(K^{H/2})`).**
Untyped interfaces (no typed cone sparsity) give full frontiers: `K^a` forward and `K^b`
backward midpoint states for any split `a + b = H`. Then
1. MITM with a dictionary reads exactly `K^a + K^b` states (upper);
2. every adaptive deterministic decider reads `≥ K^a + K^b` states (lower, Upper == Lower);
3. `K^a + K^b ≥ K^⌈H/2⌉` for every split, so no split beats `K^⌈H/2⌉`;
4. the balanced split `a = ⌈H/2⌉, b = ⌊H/2⌋` costs at most `2·K^⌈H/2⌉`. -/
theorem state_visible_collision_lower_bound (K H a b : Nat) (hK : 0 < K) (hs : a + b = H) :
    (∃ t, CDecides (K ^ a) (K ^ b) t ∧ ∀ O, (cprobes O t).length = K ^ a + K ^ b) ∧
    (∀ t, CDecides (K ^ a) (K ^ b) t → K ^ a + K ^ b ≤ (cprobes dist t).length) ∧
    (∀ t, CDecides (K ^ a) (K ^ b) t → K ^ ((H + 1) / 2) ≤ (cprobes dist t).length) ∧
    K ^ ((H + 1) / 2) + K ^ (H / 2) ≤ 2 * K ^ ((H + 1) / 2) := by
  have hex := state_visible_collision_exact (K ^ a) (K ^ b)
    (pow_pos_of_pos K hK a) (pow_pos_of_pos K hK b)
  refine ⟨hex.1, hex.2, ?_, balanced_split_le K H hK⟩
  intro t ht
  have h1 := hex.2 t ht
  have h2 := ceil_half_le_split K a b hK
  rw [hs] at h2
  omega

/-- Obstruction form: fewer than `K^⌈H/2⌉` state reads on the no-plan instance is wrong. -/
theorem state_visible_budget_miss (K H a b : Nat) (hK : 0 < K) (hs : a + b = H) (t : CTree)
    (hb : (cprobes dist t).length < K ^ ((H + 1) / 2)) : ¬ CDecides (K ^ a) (K ^ b) t :=
  fun hd => by
    have := (state_visible_collision_lower_bound K H a b hK hs).2.2.1 t hd
    omega

/-! ## §6  Typed vs untyped separation -/

/-- **THEOREM (Typed indexing is mandatory).** For `K ≥ 2`, a typed key-indexed executor
answers a length-`H` chain with `≤ H` probes, strictly below the `K^H` probes that every
untyped black-box decider must spend. -/
theorem typed_untyped_gap {S : Type} (K H : Nat) (hK : 2 ≤ K) (step : Nat → S → Option S)
    (ks : List Nat) (s : S) (hlen : ks.length = H) (t : BTree) (ht : DecidesPlans K H t) :
    (runCount step ks s).2 < (probesB blank t).length := by
  have h1 := (typed_probes_exact step ks s).1
  have h2 := lt_pow_of_two_le K hK H
  have h3 := (untyped_query_lower_bound_k_pow_h K H (by omega)).2 t ht
  omega

/-! ## §7  Concrete witnesses and countermodels -/

/-- Frozen base KB. Cold chain `1 -10-> 2 -11-> 3 -12-> 4`; branch `5 -11-> 6 -12-> 7`;
tail `8 -12-> 9`. -/
def wBase : Base := fun s r =>
  if s = 1 ∧ r = 10 then some 2 else
  if s = 2 ∧ r = 11 then some 3 else
  if s = 3 ∧ r = 12 then some 4 else
  if s = 5 ∧ r = 11 then some 6 else
  if s = 6 ∧ r = 12 then some 7 else
  if s = 8 ∧ r = 12 then some 9 else none

def e1 : Iface := ⟨100, 1, 10, 5⟩
def e2 : Iface := ⟨101, 6, 12, 42⟩

/-- Witness 1 (typed ripple, `k!`, snap-back): a hop-1 edit plus a hop-3 edit ripple to 42
in both enrollment orders; excising the hop-1 edit returns the bank `[e2]` and answer 4. -/
theorem witness_ripple_order_snapback :
    chainAnswer wBase [e1, e2] 1 [10, 11, 12] = some 42 ∧
    chainAnswer wBase [e2, e1] 1 [10, 11, 12] = some 42 ∧
    excise [e1, e2] 100 = [e2] ∧
    chainAnswer wBase (excise [e1, e2] 100) 1 [10, 11, 12] = some 4 ∧
    runCount (hop wBase [e1, e2]) [10, 11, 12] 1 = (some 42, 3) := by
  decide

/-- Witness 2 (brute force is exact): `K = 3, H = 2`, scan probes 9 positions on blank and
finds the last spike. -/
theorem witness_scan_exact :
    (probesB blank (scan (List.range (3 ^ 2)))).length = 9 ∧
    evalB (spike 8) (scan (List.range 9)) = true ∧
    evalB blank (scan (List.range 9)) = false := by
  decide

def inst1 : SOracle := fun q =>
  if q.side then [4, 9].getD q.idx 0 else [5, 7, 9].getD q.idx 0

/-- Witness 3 (MITM dictionary decider): forward states `[5,7,9]`, backward `[4,9]`
collide (on 9) with exactly `3 + 2 = 5` state reads; the all-distinct instance does not. -/
theorem witness_mitm_concrete :
    canswer inst1 (mitmTree 3 2) = true ∧
    (cprobes inst1 (mitmTree 3 2)).length = 5 ∧
    canswer dist (mitmTree 3 2) = false ∧
    (cprobes dist (mitmTree 3 2)).length = 5 := by
  decide

/-- **Countermodel 1 (`0 < nR` is necessary).** With an empty backward frontier no plan
exists, so the constant `false` leaf decides with `0` reads, below `nL + 0`. -/
theorem counter_empty_backward_side (nL : Nat) (hL : 0 < nL) :
    CDecides nL 0 (.leaf false) ∧ (cprobes dist (.leaf false)).length < nL + 0 := by
  refine ⟨fun O => ⟨fun h => ?_, fun h => ?_⟩, ?_⟩
  · simp [canswer] at h
  · rcases h with ⟨_, _, v, hv, _⟩
    exact absurd hv (Nat.not_lt_zero v)
  · show 0 < nL + 0
    omega

/-- **Countermodel 2 (truncated brute force).** Scanning only `K^H - 1 = 8` positions
cannot tell the last spike from blank, so it is wrong. -/
theorem counter_truncated_scan :
    evalB (spike 8) (scan (List.range 8)) = evalB blank (scan (List.range 8)) ∧
    (List.range 9).any (spike 8) = true ∧
    ¬ SolvesOr 9 (scan (List.range 8)) := by
  refine ⟨by decide, by decide, fun h => ?_⟩
  have := h (spike 8)
  revert this
  decide

def c1 : Iface := ⟨200, 1, 10, 5⟩
def c2 : Iface := ⟨201, 1, 10, 8⟩

/-- **Countermodel 3 (`Functional` is necessary for `k!` invariance).** Two live
postconditions on one typed key: order `[c1,c2]` answers 7, order `[c2,c1]` answers none. -/
theorem counter_nonfunctional_order :
    chainAnswer wBase [c1, c2] 1 [10, 11, 12] = some 7 ∧
    chainAnswer wBase [c2, c1] 1 [10, 11, 12] = none ∧
    ¬ Functional [c1, c2] := by
  refine ⟨by decide, by decide, fun hf => ?_⟩
  have := hf c1 (List.mem_cons_self ..) c2 (List.mem_cons_of_mem _ (List.mem_cons_self ..))
    rfl rfl
  exact absurd this (by decide)

def victim : Iface := ⟨100, 8, 12, 77⟩

/-- **Countermodel 4 (stamp freshness is necessary for `Hot == Cold`).** A uid collision
also deletes an unrelated live fact: cold answer 77, post-excision answer 9. -/
theorem counter_uid_collision :
    chainAnswer wBase [victim] 8 [12] = some 77 ∧
    chainAnswer wBase (excise [e1, victim] 100) 8 [12] = some 9 ∧
    excise [e1, victim] 100 ≠ [victim] := by
  decide

/-- **THEOREM (Untyped vs typed separation witness).** At `K = 3, H = 3`: the typed chain is
answered with exactly 3 probes; the untyped black-box oracle forces `27` probes on every
decider; the state-visible MITM split `(2,1)` costs exactly `9 + 3 = 12` and no decider
does better; and in general typed `≤ H < K^H ≤` untyped for every `K ≥ 2`. -/
theorem untyped_vs_typed_separation_witness :
    runCount (hop wBase []) [10, 11, 12] 1 = (some 4, 3) ∧
    (∀ t, DecidesPlans 3 3 t → 27 ≤ (probesB blank t).length) ∧
    (∃ t, DecidesPlans 3 3 t ∧ ∀ f, (probesB f t).length ≤ 27) ∧
    (∀ t, CDecides (3 ^ 2) (3 ^ 1) t → 12 ≤ (cprobes dist t).length) ∧
    (∃ t, CDecides (3 ^ 2) (3 ^ 1) t ∧ ∀ O, (cprobes O t).length = 12) ∧
    (3 < 12 ∧ 12 < 27) ∧
    (∀ K H : Nat, 2 ≤ K → H < K ^ H) := by
  have hu := untyped_query_lower_bound_k_pow_h 3 3 (by decide)
  have hs := state_visible_collision_exact (3 ^ 2) (3 ^ 1) (by decide) (by decide)
  refine ⟨by decide, hu.2, hu.1, ?_, hs.1, by decide, fun K H hK => lt_pow_of_two_le K hK H⟩
  intro t ht
  exact hs.2 t ht

end JubileeV7.M15
