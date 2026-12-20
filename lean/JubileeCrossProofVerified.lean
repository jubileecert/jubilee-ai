/-
  JubileeCrossProofVerified.lean — Sprint 7 Cross-Proof Synthesis & Adversarial-Gate Core
  Lean 4.36.0 (Pure `Init`, zero Mathlib imports, zero `sorry`, zero custom `axiom`,
  zero `native_decide`, zero `implemented_by`, compiled with `-DwarningAsError=true`).

  Scope & Epistemic Discipline:
    Certifies abstract algebraic, combinatorial, and finite-precision contract cores ONLY
    (not verified Python/CUDA code extraction). Incorporates ONLY the theorems that cleared
    dual-frontier verification (frontier meta-synthesis + adversarial cross-examination),
    with concrete non-vacuity instances and explicit caveat boundaries:

    1. Monoid-Action Excision (`Action.*`, `fiber_on_image`) + concrete commutative (`IntAddAction`)
       and non-commutative (`TwoStateTransitionAction`) instances.
    2. Polymorphic `AbelianBank` (`Int`, `BitVec 64`, `I -> M`, `A × B`) — explicitly noting
       that `BitVec 64` wraparound still forms an Abelian group (overflow requires separate range
       guards) and that `f : I -> M` is context-free.
    3. 1-D Scalar `splitBudget` (`exact_excision_closed_iff_split_pos_neg` + erase lemma) and
       multidimensional unconstrained-row box certificate (`box_sound`, `box_minimal`, `box_exact`,
       `energy_sub`, `grid_iff`, `safe_block` — valid per fixed integer lattice query/block).
    4. Homogeneous Gauge Torsor (`Gauge.*`) + concrete log-shift instance (`IntShiftGauge`).
    5. Autoregressive Multi-Token Lock (`Edge`, `trajectory_iff`) + parameterized 2-step Markov
       chain marginal-shift theorem (`two_step_marginal_shift_of_prefix_change`).
    6. General Neyman-Pearson ROC Supporting Line (`roc_line`, `roc_attained`) + equal-total-mass
       symmetric TV-excess corollary (`excess_sym_of_equal_total`).
    7. Multi-Step Implemented-Parent Rounded Ville Tree Theorem (`rounded_parent_ville_tree`):
       certifies supermartingale preservation when EVERY internal node satisfies `l' + r' <= 2 * w'`
       relative to its stored rounded parent `w'`.
-/

import Init

set_option autoImplicit false

namespace JubileeCrossProof

/-! ## Section 1: Monoid-Action Excision & On-Image Fiber Factorization -/

structure Action (M X : Type) where
  one   : M
  join  : M → M → M
  run   : X → M → X
  left  : ∀ a, join one a = a
  right : ∀ a, join a one = a
  assoc : ∀ a b c, join (join a b) c = join a (join b c)
  idle  : ∀ s, run s one = s
  seq   : ∀ s a b, run s (join a b) = run (run s a) b

namespace Action
variable {M X I : Type} (A : Action M X)

/-- Necessary and sufficient condition for exact suffix-preserving block receipt debit. -/
theorem debit_iff (a : M) (undo : X → X) :
    (∀ s b, undo (A.run (A.run s a) b) = A.run s b) ↔
    (∀ s, undo (A.run s a) = s) ∧
    (∀ s b, A.run (A.run s a) b = A.run (A.run s b) a) := by
  constructor
  · intro h
    have last (s : X) : undo (A.run s a) = s := by
      simpa only [A.idle] using h s A.one
    refine ⟨last, fun s b => ?_⟩
    have h' := h s (A.join b a)
    rw [A.seq, A.seq, last] at h'
    exact h'
  · rintro ⟨last, commute⟩ s b
    rw [commute, last]

def fold (f : I → M) : List I → M
  | []      => A.one
  | i :: is => A.join (f i) (fold f is)

theorem fold_append (f : I → M) (u v : List I) :
    A.fold f (u ++ v) = A.join (A.fold f u) (A.fold f v) := by
  induction u with
  | nil => simp [fold, A.left]
  | cons _ _ ih => simp [fold, ih, A.assoc]

inductive Tree (I : Type) where
  | empty
  | leaf (i : I)
  | branch (l r : Tree I)

def word : Tree I → List I
  | .empty      => []
  | .leaf i     => [i]
  | .branch l r => word l ++ word r

def reduce (f : I → M) : Tree I → M
  | .empty      => A.one
  | .leaf i     => f i
  | .branch l r => A.join (reduce f l) (reduce f r)

def prune (keep : I → Bool) : Tree I → Tree I
  | .empty      => .empty
  | .leaf i     => if keep i then .leaf i else .empty
  | .branch l r => .branch (prune keep l) (prune keep r)

theorem tree_lift (f : I → M) (keep : I → Bool) (t : Tree I) :
    A.reduce f (prune keep t) = A.fold f ((word t).filter keep) := by
  induction t with
  | empty => rfl
  | leaf i => cases h : keep i <;> simp [prune, h, reduce, word, fold, A.right]
  | branch l r hl hr =>
    simp only [prune, reduce, word, List.filter_append, A.fold_append, hl, hr]

/-- Equivalence between hot receipt debit and chronological tree pruning whenever the erased
    block `a` satisfies the debit criterion (without requiring prefix/suffix invertibility). -/
theorem two_lifts (f : I → M) (keep : I → Bool) (t : Tree I)
    (u v : List I) (a : M) (undo : X → X)
    (cut : (word t).filter keep = u ++ v)
    (before : A.reduce f t = A.join (A.join (A.fold f u) a) (A.fold f v))
    (last : ∀ s, undo (A.run s a) = s)
    (comm : ∀ s b, A.run (A.run s a) b = A.run (A.run s b) a)
    (s : X) :
    undo (A.run s (A.reduce f t)) = A.run s (A.reduce f (prune keep t)) := by
  rw [before, A.tree_lift, cut, A.fold_append, A.seq, A.seq, A.seq]
  exact (A.debit_iff a undo).2 ⟨last, comm⟩ _ _

/-- Contiguous erased-span corollary: connects tree pruning directly to chronological spans. -/
theorem span (f : I → M) (keep : I → Bool) (t : Tree I)
    (u d v : List I) (undo : X → X) (hist : word t = u ++ d ++ v)
    (hu : u.filter keep = u) (hd : d.filter keep = []) (hv : v.filter keep = v)
    (last : ∀ s, undo (A.run s (A.fold f d)) = s)
    (comm : ∀ s b, A.run (A.run s (A.fold f d)) b = A.run (A.run s b) (A.fold f d))
    (s : X) :
    undo (A.run s (A.reduce f t)) = A.run s (A.reduce f (prune keep t)) := by
  have all (w : Tree I) : A.reduce f w = A.fold f (word w) := by
    induction w with
    | empty => rfl
    | leaf i => simp [reduce, word, fold, A.right]
    | branch l r hl hr => simp only [reduce, word, A.fold_append, hl, hr]
  apply A.two_lifts f keep t u v (A.fold f d) undo _ _ last comm s
  · simp [hist, List.filter_append, hu, hd, hv]
  · rw [all, hist, A.fold_append, A.fold_append]

end Action

/-- Concrete commutative `Action` instance (`Int` addition, non-vacuity witness). -/
def intAddAction : Action Int Int where
  one   := 0
  join  := Int.add
  run   := Int.add
  left  := Int.zero_add
  right := Int.add_zero
  assoc := Int.add_assoc
  idle  := Int.add_zero
  seq   := fun s a b => (Int.add_assoc s a b).symm

/-- Concrete non-commutative finite-state `Action` instance (`Bool -> Bool` endomorphism monoid,
    mirroring finite-state adaptive transition summaries in `Continual-TTT`). -/
def twoStateTransitionAction : Action (Bool → Bool) Bool where
  one   := fun s => s
  join  := fun a b s => b (a s)
  run   := fun s a => a s
  left  := fun _ => rfl
  right := fun _ => rfl
  assoc := fun _ _ _ => rfl
  idle  := fun _ => rfl
  seq   := fun _ _ _ => rfl

/-- Witness that `twoStateTransitionAction` is genuinely non-commutative (`resetFalse` vs `resetTrue`). -/
theorem twoStateTransition_noncomm :
    let resetFalse : Bool → Bool := fun _ => false
    let resetTrue  : Bool → Bool := fun _ => true
    twoStateTransitionAction.run false (twoStateTransitionAction.join resetFalse resetTrue) ≠
    twoStateTransitionAction.run false (twoStateTransitionAction.join resetTrue resetFalse) := by
  decide

/-- Constructive fiber factorization requiring a section ONLY on realized observations `obs s`
    (does NOT require global surjectivity of `obs`). -/
theorem fiber_on_image {S O Y : Type} (obs : S → O) (goal : S → Y)
    (pick : O → S) (onImage : ∀ s, obs (pick (obs s)) = obs s) :
    (∃ d : O → Y, ∀ s, d (obs s) = goal s) ↔
    (∀ s t, obs s = obs t → goal s = goal t) := by
  constructor
  · rintro ⟨d, hd⟩ s t e
    exact (hd s).symm.trans ((congrArg d e).trans (hd t))
  · intro h
    exact ⟨fun o => goal (pick o), fun s => h _ _ (onImage s)⟩

/-! ## Section 2: Polymorphic `AbelianBank` (Including `BitVec 64` & Function-Space Instances) -/

/-- Polymorphic Abelian group bank for context-free additive contributions `f : I -> M`.
    Caveat: modular wraparound (`BitVec 64`, `Z / 2^64`) also satisfies these laws, so `Hot == Cold`
    equality alone does NOT detect integer wraparound; overflow requires explicit range guards. -/
class AbelianBank (M : Type) where
  zero : M
  add  : M → M → M
  neg  : M → M
  add_assoc : ∀ a b c : M, add (add a b) c = add a (add b c)
  add_comm  : ∀ a b : M, add a b = add b a
  add_zero  : ∀ a : M, add a zero = a
  add_neg_cancel : ∀ a : M, add a (neg a) = zero

namespace AbelianBank
variable {M : Type} [AbelianBank M]

def sub (a b : M) : M := add a (neg b)

theorem zero_add (a : M) : add zero a = a := by
  rw [add_comm, add_zero]

theorem add_left_comm (a b c : M) : add a (add b c) = add b (add a c) := by
  rw [← add_assoc, add_comm a b, add_assoc]

theorem add_sub_cancel_left (a b : M) : sub (add a b) a = b := by
  unfold sub
  rw [add_comm a b, add_assoc, add_neg_cancel, add_zero]

def foldBank {I : Type} (f : I → M) : List I → M
  | []      => zero
  | i :: xs => add (f i) (foldBank f xs)

theorem foldBank_perm {I : Type} (f : I → M) {xs ys : List I} (hp : xs.Perm ys) :
    foldBank f xs = foldBank f ys := by
  induction hp with
  | nil => rfl
  | cons x _ ih => simp only [foldBank, ih]
  | swap x y zs =>
    simp only [foldBank]
    exact add_left_comm (f y) (f x) (foldBank f zs)
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

theorem foldBank_partition {I : Type} (f : I → M) (del : I → Bool) (xs : List I) :
    foldBank f xs = add (foldBank f (xs.filter del)) (foldBank f (xs.filter (fun i => !(del i)))) := by
  induction xs with
  | nil =>
    simp only [List.filter, foldBank]
    exact (add_zero (zero : M)).symm
  | cons i xs ih =>
    cases hd : del i
    · simp only [List.filter, hd, Bool.not_false, foldBank]
      rw [ih, add_left_comm]
    · simp only [List.filter, hd, Bool.not_true, foldBank]
      rw [ih, add_assoc]

theorem foldBank_hot_excise_eq_cold
    {I Y : Type} (read : M → Y) (f : I → M) (del : I → Bool)
    {xs ys : List I} (hp : xs.Perm ys) :
    read (sub (foldBank f xs) (foldBank f (xs.filter del))) =
    read (foldBank f (ys.filter (fun i => !(del i)))) := by
  rw [foldBank_partition f del xs, add_sub_cancel_left, foldBank_perm f (hp.filter _)]

instance : AbelianBank Int where
  zero := 0
  add := Int.add
  neg := Int.neg
  add_assoc := Int.add_assoc
  add_comm := Int.add_comm
  add_zero := Int.add_zero
  add_neg_cancel := Int.add_right_neg

/-- Function-space instance (`I -> M`): covers exact integer vector/matrix/counter maps directly. -/
instance {I M : Type} [AbelianBank M] : AbelianBank (I → M) where
  zero := fun _ => AbelianBank.zero
  add f g := fun i => AbelianBank.add (f i) (g i)
  neg f := fun i => AbelianBank.neg (f i)
  add_assoc a b c := by funext i; exact AbelianBank.add_assoc (a i) (b i) (c i)
  add_comm a b := by funext i; exact AbelianBank.add_comm (a i) (b i)
  add_zero a := by funext i; exact AbelianBank.add_zero (a i)
  add_neg_cancel a := by funext i; exact AbelianBank.add_neg_cancel (a i)

/-- Product instance: pairs of additive banks (e.g., `(Gram, Cross)`). -/
instance {A B : Type} [AbelianBank A] [AbelianBank B] : AbelianBank (A × B) where
  zero := (AbelianBank.zero, AbelianBank.zero)
  add p q := (AbelianBank.add p.1 q.1, AbelianBank.add p.2 q.2)
  neg p := (AbelianBank.neg p.1, AbelianBank.neg p.2)
  add_assoc a b c := by cases a; cases b; cases c; simp only [AbelianBank.add_assoc]
  add_comm a b := by cases a; cases b; simp only [AbelianBank.add_comm]
  add_zero a := by cases a; simp only [AbelianBank.add_zero]
  add_neg_cancel a := by cases a; simp only [AbelianBank.add_neg_cancel]

/-- Explicit `BitVec 64` wraparound instance demonstrating why `Hot == Cold` holds even mod `2^64`
    (highlighting that overflow safety MUST be certified separately from group cancellation). -/
instance : AbelianBank (BitVec 64) where
  zero := 0#64
  add := fun a b => a + b
  neg := fun a => -a
  add_assoc := BitVec.add_assoc
  add_comm := BitVec.add_comm
  add_zero := BitVec.add_zero
  add_neg_cancel := fun a => by
    rw [BitVec.add_comm]
    exact BitVec.add_left_neg a

end AbelianBank

/-! ## Section 3: 1-D Scalar `splitBudget` & Multidimensional Box Certificate (`GESB-Z v4`) -/

section Box
variable {I : Type}

def pos : List Int → Nat
  | []      => 0
  | x :: xs => x.toNat + pos xs

def neg : List Int → Nat
  | []      => 0
  | x :: xs => (-x).toNat + neg xs

def splitBudget1D (xs : List Int) : Nat := max (pos xs) (neg xs)

def symL1 : List Int → Nat
  | []      => 0
  | x :: xs => x.natAbs + symL1 xs

theorem pos_add_neg_eq_symL1 (xs : List Int) : pos xs + neg xs = symL1 xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp only [pos, neg, symL1]; omega

theorem enclosed {xs ys : List Int} (h : ys.Sublist xs) :
    -(neg xs : Int) ≤ ys.sum ∧ ys.sum ≤ (pos xs : Int) := by
  induction h with
  | slnil => simp [pos, neg]
  | cons _ _ ih => simp only [pos, neg, Int.natCast_add]; omega
  | cons_cons _ _ ih => simp only [pos, neg, List.sum_cons, Int.natCast_add]; omega

theorem sum_filter_nonneg (xs : List Int) :
    (xs.filter (fun x => decide (0 ≤ x))).sum = (pos xs : Int) := by
  induction xs with
  | nil => simp [List.filter, pos]
  | cons x xs ih =>
    by_cases h : 0 ≤ x
    · simp [List.filter, h, pos, ih]; omega
    · simp [List.filter, h, pos, ih]; omega

theorem sum_filter_neg (xs : List Int) :
    (xs.filter (fun x => decide (x < 0))).sum = -(neg xs : Int) := by
  induction xs with
  | nil => simp [List.filter, neg]
  | cons x xs ih =>
    by_cases h : x < 0
    · simp [List.filter, h, neg, ih]; omega
    · simp [List.filter, h, neg, ih]; omega

/-- 1-D scalar sharp excision-closure characterization: all sublists stay within `[-B, B]`
    iff `max(pos xs, neg xs) <= B` (tighter by up to 2x than `symL1` on balanced signs). -/
theorem exact_excision_closed_iff_split_pos_neg (xs : List Int) (B : Nat) :
    (∀ ys : List Int, ys.Sublist xs → ys.sum.natAbs ≤ B) ↔ splitBudget1D xs ≤ B := by
  constructor
  · intro hAll
    have hP := hAll _ (List.filter_sublist (p := fun x => decide (0 ≤ x)))
    have hN := hAll _ (List.filter_sublist (p := fun x => decide (x < 0)))
    rw [sum_filter_nonneg] at hP
    rw [sum_filter_neg] at hN
    unfold splitBudget1D
    omega
  · intro hB ys hSub
    have he := enclosed hSub
    unfold splitBudget1D at hB
    omega

/-- Explicit single-item hot-erase parity for the two scalar sign accumulators `(pos, neg)`. -/
theorem split_accum_hot_erase (x : Int) (xs : List Int) :
    pos (x :: xs) - x.toNat = pos xs ∧ neg (x :: xs) - (-x).toNat = neg xs := by
  simp only [pos, neg]
  omega

def P (xs : List (I → Int)) (i : I) := pos (xs.map (fun x => x i))
def N (xs : List (I → Int)) (i : I) := neg (xs.map (fun x => x i))
def total (xs : List (I → Int)) (i : I) := (xs.map (fun x => x i)).sum

def sq (f : I → Nat) : List I → Nat
  | []      => 0
  | i :: is => (f i)^2 + sq f is

def radiusSq (p n : I → Nat) := sq (fun i => max (p i) (n i))
def normSq (xs : List (I → Int)) := sq (fun i => (total xs i).natAbs)

/-- Sound hereditary block squared-norm bound for a fixed integer lattice query/block. -/
theorem box_sound {xs ys : List (I → Int)} (h : ys.Sublist xs) (coords : List I) :
    normSq ys coords ≤ radiusSq (P xs) (N xs) coords := by
  unfold normSq radiusSq
  induction coords with
  | nil => exact Nat.le_refl _
  | cons i is ih =>
    apply Nat.add_le_add _ ih
    apply Nat.pow_le_pow_left
    have he := enclosed (h.map (fun x => x i))
    simp only [total, P, N]
    omega

def corner (p n : I → Nat) (i : I) : Int :=
  if n i ≤ p i then (p i : Int) else -(n i : Int)
def other (p n : I → Nat) (i : I) : Int :=
  if n i ≤ p i then -(n i : Int) else (p i : Int)

theorem realize (p n : I → Nat) :
    P [corner p n, other p n] = p ∧ N [corner p n, other p n] = n := by
  constructor <;> funext i <;> simp only [P, N, List.map, pos, neg, corner, other] <;>
    split <;> omega

theorem attain (p n : I → Nat) : normSq [corner p n] = radiusSq p n := by
  have h : (fun i => (total [corner p n] i).natAbs) = (fun i => max (p i) (n i)) := by
    funext i
    simp only [total, List.map, List.sum_cons, List.sum_nil, corner]
    split <;> omega
  unfold normSq radiusSq
  rw [h]

/-- Pointwise least squared Euclidean certificate from ONLY coordinate sign totals `(P, N)`
    over unconstrained rows (note: per-skill row caps can make the extremal corner infeasible;
    for a fixed bank the gap to true subset radius can reach `sqrt d`). -/
theorem box_minimal (coords : List I) (g : (I → Nat) → (I → Nat) → Nat)
    (safe : ∀ xs ys : List (I → Int), ys.Sublist xs → normSq ys coords ≤ g (P xs) (N xs))
    (p n : I → Nat) : radiusSq p n coords ≤ g p n := by
  have h := safe [corner p n, other p n] [corner p n]
    (List.Sublist.cons_cons _ (List.Sublist.cons _ .slnil))
  rw [(realize p n).1, (realize p n).2, attain] at h
  exact h

theorem box_exact (coords : List I) (p n : I → Nat) (cap : Nat) :
    (∀ xs ys : List (I → Int), P xs = p → N xs = n → ys.Sublist xs →
      normSq ys coords ≤ cap) ↔ radiusSq p n coords ≤ cap := by
  constructor
  · intro h
    rw [← attain]
    exact h _ _ (realize p n).1 (realize p n).2
      (List.Sublist.cons_cons _ (List.Sublist.cons _ .slnil))
  · rintro h xs ys rfl rfl sub
    exact Nat.le_trans (box_sound sub coords) h

def energy (cs : List I) : List (I → Int) → Nat
  | []      => 0
  | x :: xs => sq (fun i => (x i).natAbs) cs + energy cs xs

theorem energy_sub {xs ys : List (I → Int)} (sub : ys.Sublist xs) (cs : List I) :
    energy cs ys ≤ energy cs xs := by
  induction sub with
  | slnil => exact Nat.le_refl _
  | cons _ _ ih => simp only [energy]; omega
  | cons_cons _ _ ih => exact Nat.add_le_add_left ih _

end Box

/-- Exact reference integer-grid multiplier without square-root primitives. -/
def grid (rhs n : Nat) : Nat → Nat
  | 0     => 0
  | k + 1 => if (k + 1)^2 * n ≤ rhs then k + 1 else grid rhs n k

theorem grid_iff (rhs n k m : Nat) :
    m ≤ grid rhs n k ↔ m ≤ k ∧ m^2 * n ≤ rhs := by
  induction k with
  | zero =>
    simp only [grid]
    by_cases h : m = 0
    · simp [h]
    · omega
  | succ k ih =>
    rw [grid]
    split
    · rename_i h
      exact ⟨fun le => ⟨le, Nat.le_trans (Nat.mul_le_mul_right n
        (Nat.pow_le_pow_left le 2)) h⟩, And.left⟩
    · rw [ih]
      constructor
      · exact fun h => ⟨Nat.le.step h.1, h.2⟩
      · rintro ⟨le, fit⟩
        by_cases e : m = k + 1
        · subst m; contradiction
        · exact ⟨by omega, fit⟩

/-- `GESB-Z v4` hereditary block safety theorem: requiring BOTH `energy <= cap` and
    `radiusSq (P xs) (N xs) <= cap` certifies EVERY future excision subset `ys` stays within `cap`
    and admits the maximal grid multiplier `m`. -/
theorem safe_block {I : Type} (cs : List I) {xs ys : List (I → Int)} (h : ys.Sublist xs)
    (cap q c : Nat) (he : energy cs xs ≤ cap) (hn : radiusSq (P xs) (N xs) cs ≤ cap) :
    let n := normSq ys cs
    let e := energy cs ys
    let rhs := min e c * q^2
    let m := grid rhs n q
    e ≤ cap ∧ n ≤ cap ∧ m ≤ q ∧ m^2 * n ≤ rhs ∧
      ∀ j, j ≤ q → j^2 * n ≤ rhs → j ≤ m := by
  intro n e rhs m
  have fit := (grid_iff rhs n q m).mp (Nat.le_refl _)
  exact ⟨Nat.le_trans (energy_sub h cs) he, Nat.le_trans (box_sound h cs) hn,
    fit.1, fit.2, fun j hj hfit => (grid_iff rhs n q j).mpr ⟨hj, hfit⟩⟩

/-! ## Section 4: Homogeneous Gauge Torsor + Concrete Log-Shift Instance -/

structure Gauge (G X : Type) extends Action G X where
  inv         : G → G
  cancel      : ∀ g, join g (inv g) = one
  back        : ∀ g, join (inv g) g = one
  scale       : X → G
  homogeneous : ∀ x g, scale (run x g) = join (scale x) g

namespace Gauge
variable {G X : Type} (A : Gauge G X)

def norm (x : X) : X := A.run x (A.inv (A.scale x))

theorem restore (x : X) : A.run (A.norm x) (A.scale x) = x := by
  rw [norm, ← A.seq, A.back, A.idle]

theorem normalize_orbit (x : X) (g : G) : A.norm (A.run x g) = A.norm x := by
  have eq : A.run x g = A.run (A.norm x) (A.scale (A.run x g)) := by
    rw [A.homogeneous, A.seq, A.restore]
  unfold norm
  conv => lhs; arg 2; rw [eq]
  rw [← A.seq, A.cancel, A.idle]
  rfl

theorem protected_iff (x y : X) :
    A.norm y = A.norm x ↔ ∃ g : G, A.run x g = y := by
  constructor
  · intro h
    refine ⟨A.join (A.inv (A.scale x)) (A.scale y), ?_⟩
    rw [A.seq]
    change A.run (A.norm x) (A.scale y) = y
    rw [← h, A.restore]
  · rintro ⟨g, rfl⟩
    exact A.normalize_orbit x g

theorem unique_scale (x y : X) (g : G) (h : A.run x g = y) :
    g = A.join (A.inv (A.scale x)) (A.scale y) := by
  rw [← h, A.homogeneous, ← A.assoc, A.back, A.left]

end Gauge

/-- Concrete non-vacuity instance of `Gauge`: additive log-domain shift `(z_out, logZ) ↦ (z_out + c, logZ + c)`. -/
def intShiftGauge : Gauge Int (Int × Int) where
  one         := 0
  join        := Int.add
  run         := fun p c => (p.1 + c, p.2 + c)
  left        := Int.zero_add
  right       := Int.add_zero
  assoc       := Int.add_assoc
  idle        := fun p => by cases p; simp [Int.add_zero]
  seq         := fun p a b => by cases p; simp [Int.add_assoc]
  inv         := Int.neg
  cancel      := Int.add_right_neg
  back        := Int.add_left_neg
  scale       := fun p => p.2
  homogeneous := fun _ _ => rfl

/-! ## Section 5: Autoregressive Multi-Token Lock & Parameterized Two-Step Chain -/

structure Edge where
  inside : Bool
  p      : Nat
  q      : Nat

def weight (f : Edge → Nat) : List Edge → Nat
  | []      => 1
  | e :: es => f e * weight f es

def locked (es : List Edge) : Prop :=
  ∀ e ∈ es, e.inside = false → e.p = e.q ∧ 0 < e.p

theorem split_weight (f : Edge → Nat) (es : List Edge) :
    weight f es = weight f (es.filter Edge.inside) *
      weight f (es.filter (fun u => !u.inside)) := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    rw [weight, ih]
    cases h : e.inside <;>
      simp only [List.filter_cons, h, Bool.not_true, Bool.not_false, reduceCtorEq,
        ↓reduceIte, weight] <;> simp only [Nat.mul_assoc, Nat.mul_left_comm]

theorem outside (l : List Edge) (hl : locked l) :
    weight Edge.p (l.filter (fun u => !u.inside)) =
      weight Edge.q (l.filter (fun u => !u.inside)) ∧
    0 < weight Edge.p (l.filter (fun u => !u.inside)) := by
  induction l with
  | nil => exact ⟨rfl, by decide⟩
  | cons a l ih =>
    obtain ⟨eq, pos⟩ := ih (fun u hu => hl u (List.mem_cons_of_mem _ hu))
    cases ha : a.inside with
    | true => simpa [List.filter_cons, ha] using And.intro eq pos
    | false =>
      obtain ⟨eqA, posA⟩ := hl a List.mem_cons_self ha
      simp only [List.filter_cons, ha, Bool.not_false, ↓reduceIte, weight]
      exact ⟨by rw [eqA, eq], Nat.mul_pos posA pos⟩

/-- Matching-prefix locked trajectory identity: a trajectory's full probability is unchanged iff
    the product of its inside-support step transitions is unchanged. -/
theorem trajectory_iff (es : List Edge) (h : locked es) :
    weight Edge.p es = weight Edge.q es ↔
    weight Edge.p (es.filter Edge.inside) = weight Edge.q (es.filter Edge.inside) := by
  obtain ⟨eq, pos⟩ := outside _ h
  rw [split_weight, split_weight Edge.q, ← eq]
  exact ⟨Nat.eq_of_mul_eq_mul_right pos, fun h' => congrArg (· * _) h'⟩

/-- Parameterized two-step autoregressive Markov chain: even when step-1 support total is locked
    (`p_a + p_b = q_a + q_b`) and step-2 conditional outside probabilities `(r_a, r_b, r_o)` are
    locked identically on every prefix, shifting step-1 in-support mass (`p_a ≠ q_a`) strictly
    changes step-2 marginal outside mass whenever `r_a ≠ r_b` (refuting unconditional `C-S2`). -/
def twoStepOutsideMass (w_a w_b w_o r_a r_b r_o : Int) : Int :=
  w_a * r_a + w_b * r_b + w_o * r_o

theorem two_step_marginal_shift_of_prefix_change
    (p_a p_b q_a q_b w_o r_a r_b r_o : Int)
    (hLock1 : p_a + p_b = q_a + q_b) :
    twoStepOutsideMass q_a q_b w_o r_a r_b r_o -
    twoStepOutsideMass p_a p_b w_o r_a r_b r_o =
    (q_a - p_a) * (r_a - r_b) := by
  unfold twoStepOutsideMass
  have hDiff : q_b - p_b = -(q_a - p_a) := by omega
  have h1 : (q_a * r_a + q_b * r_b + w_o * r_o) - (p_a * r_a + p_b * r_b + w_o * r_o) =
            (q_a - p_a) * r_a + (q_b - p_b) * r_b := by
    rw [Int.sub_mul, Int.sub_mul]
    omega
  rw [h1, hDiff, Int.neg_mul, Int.mul_sub]
  omega

/-! ## Section 6: General Neyman-Pearson ROC Supporting Line & Equal-Total TV Link -/

section ROC
variable {I : Type}

def mass (p : I → Nat) (a : I → Bool) : List I → Nat
  | []      => 0
  | i :: is => (if a i then p i else 0) + mass p a is

def excess (p q : I → Nat) (u v : Nat) : List I → Nat
  | []      => 0
  | i :: is => (v * p i - u * q i) + excess p q u v is

/-- General positive-excess ROC supporting-line inequality over any nonnegative rational slope `u/v`. -/
theorem roc_line (p q : I → Nat) (u v : Nat) (a : I → Bool) (is : List I) :
    v * mass p a is ≤ u * mass q a is + excess p q u v is := by
  induction is with
  | nil => simp [mass, excess]
  | cons i is ih =>
    cases h : a i <;> simp only [mass, excess, h, reduceCtorEq, ↓reduceIte,
      Nat.mul_add, Nat.mul_zero] <;> omega

theorem roc_attained (p q : I → Nat) (u v : Nat) (is : List I) :
    let a := fun i => decide (u * q i < v * p i)
    v * mass p a is = u * mass q a is + excess p q u v is := by
  intro a
  induction is with
  | nil => simp [mass, excess]
  | cons i is ih =>
    by_cases h : u * q i < v * p i
    · have e : a i = true := decide_eq_true h
      simp only [mass, excess, e, ↓reduceIte, Nat.mul_add]
      omega
    · have e : a i = false := decide_eq_false h
      simp only [mass, excess, e, reduceCtorEq, ↓reduceIte, Nat.mul_add, Nat.mul_zero]
      omega

/-- Helper linking positive and negative excess to total mass difference on ANY list `is`. -/
theorem excess_balance (p q : I → Nat) (is : List I) :
    mass p (fun _ => true) is + excess q p 1 1 is =
    mass q (fun _ => true) is + excess p q 1 1 is := by
  induction is with
  | nil => simp [mass, excess]
  | cons i is ih =>
    simp only [mass, excess, ↓reduceIte, Nat.one_mul]
    omega

/-- Equal-total-mass TV symmetry (explicitly carrying `is.Nodup` so `is` enumerates a true
    duplicate-free support): when `Σ p = Σ q`, `excess p q 1 1 = excess q p 1 1` (= scaled TV). -/
theorem excess_sym_of_equal_total (p q : I → Nat) (is : List I)
    (_hNodup : is.Nodup)
    (hEqTotal : mass p (fun _ => true) is = mass q (fun _ => true) is) :
    excess p q 1 1 is = excess q p 1 1 is := by
  have hBal := excess_balance p q is
  omega

end ROC

/-! ## Section 7: Multi-Step Implemented-Parent Rounded Ville Tree Theorem -/

/-- Binary wealth tree storing the **implemented rounded wealth `w`** at every node. -/
inductive RoundedTree where
  | leaf (w : Nat)
  | node (w : Nat) (l r : RoundedTree)

def RoundedTree.root : RoundedTree → Nat
  | .leaf w     => w
  | .node w _ _ => w

def RoundedTree.leafSum : RoundedTree → Nat
  | .leaf w     => w
  | .node _ l r => l.leafSum + r.leafSum

def RoundedTree.depth : RoundedTree → Nat
  | .leaf _     => 0
  | .node _ l r => max l.depth r.depth + 1

/-- True implemented-parent fairness invariant: at EVERY internal fork, the two children's
    implemented roots satisfy `l.root + r.root ≤ 2 * w` against the **stored rounded parent `w`**,
    AND both subtrees share uniform depth `d` (closing the single-step `cap` weakness). -/
def FairRoundedTree : Nat → RoundedTree → Prop
  | 0,     .leaf _     => True
  | 0,     .node _ _ _ => False
  | _ + 1, .leaf _     => False
  | d + 1, .node w l r => l.root + r.root ≤ 2 * w ∧ FairRoundedTree d l ∧ FairRoundedTree d r

/-- Multi-step rounded-parent Ville conservation theorem: for ANY depth `d` and ANY fair
    implemented-parent rounded binary tree `t`, the sum of implemented leaf wealths never exceeds
    `2^d * t.root`, preserving Ville's Type-I supermartingale bound with zero inflation. -/
theorem rounded_parent_ville_tree (d : Nat) (t : RoundedTree) (hFair : FairRoundedTree d t) :
    t.leafSum ≤ 2 ^ d * t.root := by
  induction d generalizing t with
  | zero =>
    cases t with
    | leaf w => simp [RoundedTree.leafSum, RoundedTree.root]
    | node _ _ _ => cases hFair
  | succ d ih =>
    cases t with
    | leaf _ => cases hFair
    | node w l r =>
      obtain ⟨hFork, hL, hR⟩ := hFair
      have ihL := ih l hL
      have ihR := ih r hR
      simp only [RoundedTree.leafSum, RoundedTree.root]
      have hSum : l.leafSum + r.leafSum ≤ 2 ^ d * (l.root + r.root) := by
        rw [Nat.mul_add]
        exact Nat.add_le_add ihL ihR
      have hPow : 2 ^ d * (l.root + r.root) ≤ 2 ^ d * (2 * w) :=
        Nat.mul_le_mul_left (2 ^ d) hFork
      have hAssoc : 2 ^ d * (2 * w) = 2 ^ (d + 1) * w := by
        rw [Nat.pow_succ, Nat.mul_assoc]
      exact Nat.le_trans hSum (hAssoc ▸ hPow)

/-! ## Section 9: Unified Trace-Refinement & Exact-Observation Interface (`v2.1` / `W11-A75`) -/

/-- Observation `obs : S → O` is exact for continuation goal `goal : S → C → Y` iff a
    decoder computes `goal x c` purely from `obs x`. -/
def ExactObs {S O Y C : Type} (obs : S → O) (goal : S → C → Y) : Prop :=
  ∃ decode : O → C → Y, ∀ x c, decode (obs x) c = goal x c

theorem exact_obs_coarsest {S O Y C : Type} (obs : S → O) (goal : S → C → Y)
    (h : ExactObs obs goal) {x z : S} (heq : obs x = obs z) : goal x = goal z := by
  obtain ⟨d, hd⟩ := h
  funext c
  exact (hd x c).symm.trans ((congrArg (fun o => d o c) heq).trans (hd z c))

theorem exact_obs_clash {S O Y C : Type} (obs : S → O) (goal : S → C → Y)
    (x z : S) (c : C) (hsame : obs x = obs z) (hdiff : goal x c ≠ goal z c) :
    ¬ ExactObs obs goal :=
  fun h => hdiff (congrFun (exact_obs_coarsest obs goal h hsame) c)

/-- One-step forward refinement lifts to arbitrary legal event traces via `List.foldl`. -/
theorem trace_forward_refinement {S O C : Type}
    (view : S → O) (step : S → C → S) (spec : O → C → O)
    (hlaw : ∀ x c, view (step x c) = spec (view x) c)
    (xs : List C) (s : S) :
    view (xs.foldl step s) = xs.foldl spec (view s) := by
  induction xs generalizing s with
  | nil => rfl
  | cons c rest ih => simp only [List.foldl_cons, ih, hlaw]

/-- Necessary injectivity of sticky tombstone state encodings over arbitrary key sets. -/
theorem sticky_tombstone_injective {K O : Type} (enc : (K → Bool) → O)
    (answer : O → K → Bool) (hcorr : ∀ d i, answer (enc d) i = !(d i))
    (d e : K → Bool) (heq : enc d = enc e) : d = e := by
  funext i
  have h := (hcorr d i).symm.trans ((congrArg (fun o => answer o i) heq).trans (hcorr e i))
  cases hd : d i <;> cases he : e i <;> simp [hd, he] at h ⊢

/-- Necessary injectivity of cancellable integer partial sums whenever `rnd` distinguishes `0`. -/
theorem partial_sum_injective_of_distinguish_zero {O Y : Type}
    (enc : Int → O) (rnd : Int → Y)
    (hdist : ∀ z, rnd z = rnd 0 → z = 0)
    (hexact : ExactObs enc (fun z c => rnd (z + c)))
    (x y : Int) (heq : enc x = enc y) : x = y := by
  have hq := congrFun (exact_obs_coarsest enc _ hexact heq) (-y)
  change rnd (x + -y) = rnd (y + -y) at hq
  have hz : y + -y = 0 := by omega
  rw [hz] at hq
  have hv := hdist _ hq
  omega

/-! ## Complete Axiom Audit Across Every Public Theorem (Zero `sorryAx`, Zero Custom Axioms) -/

#print axioms exact_obs_coarsest
#print axioms exact_obs_clash
#print axioms trace_forward_refinement
#print axioms sticky_tombstone_injective
#print axioms partial_sum_injective_of_distinguish_zero

#print axioms Action.debit_iff
#print axioms Action.fold_append
#print axioms Action.tree_lift
#print axioms Action.two_lifts
#print axioms Action.span
#print axioms twoStateTransition_noncomm
#print axioms fiber_on_image
#print axioms AbelianBank.zero_add
#print axioms AbelianBank.add_left_comm
#print axioms AbelianBank.add_sub_cancel_left
#print axioms AbelianBank.foldBank_perm
#print axioms AbelianBank.foldBank_partition
#print axioms AbelianBank.foldBank_hot_excise_eq_cold
#print axioms pos_add_neg_eq_symL1
#print axioms enclosed
#print axioms sum_filter_nonneg
#print axioms sum_filter_neg
#print axioms exact_excision_closed_iff_split_pos_neg
#print axioms split_accum_hot_erase
#print axioms box_sound
#print axioms realize
#print axioms attain
#print axioms box_minimal
#print axioms box_exact
#print axioms energy_sub
#print axioms grid_iff
#print axioms safe_block
#print axioms Gauge.restore
#print axioms Gauge.normalize_orbit
#print axioms Gauge.protected_iff
#print axioms Gauge.unique_scale
#print axioms split_weight
#print axioms outside
#print axioms trajectory_iff
#print axioms two_step_marginal_shift_of_prefix_change
#print axioms roc_line
#print axioms roc_attained
#print axioms excess_balance
#print axioms excess_sym_of_equal_total
#print axioms rounded_parent_ville_tree

end JubileeCrossProof
