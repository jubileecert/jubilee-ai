/-
V7-M19 (Wall W4). Hierarchical bitemporal scope lattice, the unique minimal
antichain A(q) and exact scope fibers.

Pure `Init` (no Mathlib, no Std). Every proof is complete and kernel-checked.
The only axioms reached are `propext`, `Classical.choice` and `Quot.sound`
(see the `#print axioms` block at the end of the file).

Synthesis of the two Stage-1 W4 scouts:
* V7-C04 (Claude) gave the point-query scope lattice, `amb_perm`, `hot_eq_cold`
  on the admitted index and left coverage open (dossier limit 6). Coverage,
  non-emptiness and uniqueness are proved here.
* V7-A04 (Track-A) gave rectangles with joint atoms, sticky deletion and the
  cross-year hull gap. Here a scope is a disjunction (DNF) of rectangles, so
  correlated axes are kept exactly, and the query is itself a DNF of possible
  worlds (`survivor_dnf_iff_joint_atom`).

Model.
* Axes: Domain x Jurisdiction x EntityType (categorical, two-level hierarchy:
  `none` is the parent of every leaf) x ValidTime (half-open `[vfrom, vto)`).
* Bitemporal pin: each record carries a transaction interval `[tx, txEnd)`.
  A query is evaluated as of `asOf`; the valid-time test happens per clause,
  jointly with the other axes (correlated as-of semantics).
* Sticky C*: a deny list `kill` of identifiers. A killed identifier is never
  admitted again, whatever is re-delivered later.
* Specificity is the Hoare preorder on DNF scopes. It is not
  antisymmetric: distinct skills may share a scope (Python v1/v2/v3).
  Uniqueness of A(q) therefore needs saturation (no tied skill is dropped);
  `unsaturated_cover_countermodel` shows the hypothesis cannot be removed and
  `rps_countermodel` shows transitivity cannot be removed either.
-/
set_option autoImplicit false

namespace V7M19

/-! ## A. Minimal elements of a finite preordered list (generic) -/

section Generic

variable {α : Type} (le : α → α → Bool)

/-- Strict part of a Boolean preorder. -/
def lt (a b : α) : Bool := le a b && !le b a

/-- Minimal elements of `A`: drop every element with a strictly smaller rival. -/
def minimal (A : List α) : List α :=
  A.filter (fun k => !(A.any (fun k' => lt le k' k)))

def IsRefl : Prop := ∀ a, le a a = true
def IsTrans : Prop := ∀ a b c, le a b = true → le b c = true → le a c = true

/-- `M` covers `A`: every element of `A` lies above some element of `M`. -/
def Covers (M A : List α) : Prop := ∀ k ∈ A, ∃ m ∈ M, le m k = true

/-- No two members of `M` are strictly comparable. -/
def Antichain (M : List α) : Prop := ∀ a ∈ M, ∀ b ∈ M, lt le a b = false

/-- `M` keeps every element of `A` that is tied (equivalent) with a member. -/
def Saturated (M A : List α) : Prop :=
  ∀ m ∈ M, ∀ y ∈ A, le y m = true → le m y = true → y ∈ M

theorem lt_true {a b : α} (h : lt le a b = true) : le a b = true ∧ le b a = false := by
  unfold lt at h
  cases h1 : le a b <;> cases h2 : le b a <;> simp_all

theorem lt_of_le_not {a b : α} (h1 : le a b = true) (h2 : le b a = false) :
    lt le a b = true := by
  unfold lt; rw [h1, h2]; rfl

theorem lt_irrefl (a : α) : lt le a a = false := by
  unfold lt; cases le a a <;> rfl

theorem le_of_lt_false {a b : α} (h1 : le a b = true) (h2 : lt le a b = false) :
    le b a = true := by
  cases h : le b a
  · rw [lt_of_le_not le h1 h] at h2; cases h2
  · rfl

theorem lt_of_le_lt (ht : IsTrans le) {a b c : α} (hab : le a b = true)
    (hbc : lt le b c = true) : lt le a c = true := by
  obtain ⟨h1, h2⟩ := lt_true le hbc
  apply lt_of_le_not le (ht a b c hab h1)
  cases h : le c a
  · rfl
  · rw [ht c a b h hab] at h2; cases h2

theorem lt_of_lt_le (ht : IsTrans le) {a b c : α} (hab : lt le a b = true)
    (hbc : le b c = true) : lt le a c = true := by
  obtain ⟨h1, h2⟩ := lt_true le hab
  apply lt_of_le_not le (ht a b c h1 hbc)
  cases h : le c a
  · rfl
  · rw [ht b c a hbc h] at h2; cases h2

theorem mem_minimal (A : List α) (x : α) :
    x ∈ minimal le A ↔ x ∈ A ∧ ∀ y ∈ A, lt le y x = false := by
  unfold minimal
  rw [List.mem_filter]
  constructor
  · intro ⟨h1, h2⟩
    refine ⟨h1, fun y hy => ?_⟩
    cases h : lt le y x
    · rfl
    · have e : A.any (fun k' => lt le k' x) = true := List.any_eq_true.mpr ⟨y, hy, h⟩
      rw [e] at h2; cases h2
  · intro ⟨h1, h2⟩
    refine ⟨h1, ?_⟩
    cases h : A.any (fun k' => lt le k' x)
    · rfl
    · obtain ⟨y, hy, hl⟩ := List.any_eq_true.mp h
      rw [h2 y hy] at hl; cases hl

theorem minimal_sublist (A : List α) : (minimal le A).Sublist A := List.filter_sublist

theorem filter_len_le {β : Type} (p p' : β → Bool) (h : ∀ z, p z = true → p' z = true)
    (l : List β) : (l.filter p).length ≤ (l.filter p').length := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    cases hp : p x <;> cases hp' : p' x
    · simp [hp, hp']; exact ih
    · simp [hp, hp']; omega
    · rw [h x hp] at hp'; cases hp'
    · simp [hp, hp']; exact ih

theorem filter_len_lt {β : Type} (p p' : β → Bool) (h : ∀ z, p z = true → p' z = true)
    (l : List β) (w : ∃ z ∈ l, p' z = true ∧ p z = false) :
    (l.filter p).length < (l.filter p').length := by
  induction l with
  | nil => obtain ⟨z, hz, _⟩ := w; cases hz
  | cons x xs ih =>
    have hle := filter_len_le p p' h xs
    obtain ⟨z, hz, hz1, hz2⟩ := w
    rcases List.mem_cons.mp hz with rfl | hz
    · simp [hz1, hz2]; omega
    · have hlt := ih ⟨z, hz, hz1, hz2⟩
      cases hp : p x <;> cases hp' : p' x
      · simp [hp, hp']; exact hlt
      · simp [hp, hp']; omega
      · rw [h x hp] at hp'; cases hp'
      · simp [hp, hp']; exact hlt

/-- Coverage, by well-founded descent on the number of strictly smaller rivals. -/
theorem minimal_covers_aux (hr : IsRefl le) (ht : IsTrans le) (A : List α) :
    ∀ n, ∀ k ∈ A, (A.filter (fun y => lt le y k)).length ≤ n →
      ∃ m ∈ minimal le A, le m k = true := by
  intro n
  induction n with
  | zero =>
    intro k hk hn
    refine ⟨k, (mem_minimal le A k).mpr ⟨hk, fun y hy => ?_⟩, hr k⟩
    cases h : lt le y k
    · rfl
    · have hm : y ∈ A.filter (fun y => lt le y k) := List.mem_filter.mpr ⟨hy, h⟩
      have := List.length_pos_of_mem hm
      omega
  | succ n ih =>
    intro k hk hn
    by_cases hmin : ∀ y ∈ A, lt le y k = false
    · exact ⟨k, (mem_minimal le A k).mpr ⟨hk, hmin⟩, hr k⟩
    · have ex : ∃ y ∈ A, lt le y k = true := by
        apply Classical.byContradiction
        intro hne
        apply hmin
        intro y hy
        cases h : lt le y k
        · rfl
        · exact absurd ⟨y, hy, h⟩ hne
      obtain ⟨y, hy, hyk⟩ := ex
      have hlen : (A.filter (fun z => lt le z y)).length <
          (A.filter (fun z => lt le z k)).length :=
        filter_len_lt _ _ (fun z hz => lt_of_lt_le le ht hz (lt_true le hyk).1) A
          ⟨y, hy, hyk, lt_irrefl le y⟩
      obtain ⟨m, hm, hmy⟩ := ih y hy (by omega)
      exact ⟨m, hm, ht m y k hmy (lt_true le hyk).1⟩

/-- **[COVERAGE]** Every element is refined by a minimal one. -/
theorem minimal_covers (hr : IsRefl le) (ht : IsTrans le) (A : List α) :
    Covers le (minimal le A) A :=
  fun k hk => minimal_covers_aux le hr ht A _ k hk (Nat.le_refl _)

theorem minimal_antichain (A : List α) : Antichain le (minimal le A) := by
  intro a ha b hb
  exact ((mem_minimal le A b).mp hb).2 a ((mem_minimal le A a).mp ha).1

theorem minimal_saturated (ht : IsTrans le) (A : List α) :
    Saturated le (minimal le A) A := by
  intro m hm y hy hym hmy
  refine (mem_minimal le A y).mpr ⟨hy, fun z hz => ?_⟩
  cases h : lt le z y
  · rfl
  · have := ((mem_minimal le A m).mp hm).2 z hz
    rw [lt_of_lt_le le ht h hym] at this; cases this

/-- **[LOWER]** A(q) lies inside every saturated cover drawn from `A`. -/
theorem minimal_lower (M A : List α) (hMA : ∀ m ∈ M, m ∈ A) (hcov : Covers le M A)
    (hsat : Saturated le M A) : ∀ x ∈ minimal le A, x ∈ M := by
  intro x hx
  obtain ⟨hxA, hxmin⟩ := (mem_minimal le A x).mp hx
  obtain ⟨m, hm, hmx⟩ := hcov x hxA
  exact hsat m hm x hxA (le_of_lt_false le hmx (hxmin m (hMA m hm))) hmx

/-- **[UPPER]** Every covering antichain drawn from `A` lies inside A(q). -/
theorem minimal_upper (ht : IsTrans le) (M A : List α) (hMA : ∀ m ∈ M, m ∈ A)
    (hanti : Antichain le M) (hcov : Covers le M A) : ∀ x ∈ M, x ∈ minimal le A := by
  intro x hx
  refine (mem_minimal le A x).mpr ⟨hMA x hx, fun y hy => ?_⟩
  cases h : lt le y x
  · rfl
  · obtain ⟨m, hm, hmy⟩ := hcov y hy
    have := hanti m hm x hx
    rw [lt_of_le_lt le ht hmy h] at this; cases this

/-- **[UPPER == LOWER]** A saturated covering antichain drawn from `A` has exactly
the members of `minimal le A`. -/
theorem minimal_unique (ht : IsTrans le) (M A : List α) (hMA : ∀ m ∈ M, m ∈ A)
    (hanti : Antichain le M) (hcov : Covers le M A) (hsat : Saturated le M A) :
    ∀ x, x ∈ M ↔ x ∈ minimal le A :=
  fun x => ⟨minimal_upper le ht M A hMA hanti hcov x,
    minimal_lower le M A hMA hcov hsat x⟩

theorem minimal_nonempty (hr : IsRefl le) (ht : IsTrans le) (A : List α) (h : A ≠ []) :
    minimal le A ≠ [] := by
  obtain ⟨k, hk⟩ := List.exists_mem_of_ne_nil A h
  obtain ⟨m, hm, _⟩ := minimal_covers le hr ht A k hk
  exact List.ne_nil_of_mem hm

theorem any_perm {β : Type} {l l' : List β} (h : l.Perm l') (f : β → Bool) :
    l.any f = l'.any f := by
  apply Bool.eq_iff_iff.mpr
  simp only [List.any_eq_true]
  exact ⟨fun ⟨x, hx, hf⟩ => ⟨x, h.mem_iff.mp hx, hf⟩,
    fun ⟨x, hx, hf⟩ => ⟨x, h.mem_iff.mpr hx, hf⟩⟩

theorem minimal_perm {A A' : List α} (h : A.Perm A') :
    (minimal le A).Perm (minimal le A') := by
  have hf : (fun k : α => !(A.any (fun k' => lt le k' k))) =
      (fun k : α => !(A'.any (fun k' => lt le k' k))) := by
    funext k; rw [any_perm h]
  unfold minimal
  rw [hf]
  exact h.filter _

end Generic

/-! ## B. Rectangles, joint atoms and the hierarchical order -/

/-- `none` is the parent (wildcard) of every leaf on a categorical axis. -/
def fits : Option Nat → Nat → Bool
  | none, _ => true
  | some v, x => decide (v = x)

/-- Two categorical constraints share a leaf. -/
def compat : Option Nat → Option Nat → Bool
  | some a, some b => decide (a = b)
  | _, _ => true

/-- `refines a b`: `a` is at least as specific as `b`. -/
def refines : Option Nat → Option Nat → Bool
  | _, none => true
  | some a, some b => decide (a = b)
  | none, some _ => false

/-- A rectangle clause: three categorical axes and a half-open valid interval. -/
structure Rect where
  dom : Option Nat
  jur : Option Nat
  ent : Option Nat
  vfrom : Nat
  vto : Nat

/-- A joint world: one leaf per axis and one valid instant. -/
structure Atom where
  dom : Nat
  jur : Nat
  ent : Nat
  t : Nat

def Rect.has (r : Rect) (x : Atom) : Bool :=
  fits r.dom x.dom && fits r.jur x.jur && fits r.ent x.ent &&
    decide (r.vfrom ≤ x.t) && decide (x.t < r.vto)

def Rect.meets (r s : Rect) : Bool :=
  compat r.dom s.dom && compat r.jur s.jur && compat r.ent s.ent &&
    decide (r.vfrom < s.vto) && decide (s.vfrom < r.vto) &&
    decide (r.vfrom < r.vto) && decide (s.vfrom < s.vto)

/-- Product order on `Domain x Jurisdiction x EntityType x ValidTime`. -/
def Rect.le (r r' : Rect) : Bool :=
  refines r.dom r'.dom && refines r.jur r'.jur && refines r.ent r'.ent &&
    decide (r'.vfrom ≤ r.vfrom) && decide (r.vto ≤ r'.vto)

theorem compat_witness (a b : Option Nat) (h : compat a b = true) :
    fits a (a.getD (b.getD 0)) = true ∧ fits b (a.getD (b.getD 0)) = true := by
  cases a <;> cases b <;> simp_all [compat, fits]

theorem compat_of_fits (a b : Option Nat) (x : Nat) (ha : fits a x = true)
    (hb : fits b x = true) : compat a b = true := by
  cases a <;> cases b <;> simp_all [compat, fits]

/-- **[JOINT ATOM, one clause pair]** Two rectangles meet iff some joint world
lies in both. -/
theorem rect_meets_iff (r s : Rect) :
    r.meets s = true ↔ ∃ x : Atom, r.has x = true ∧ s.has x = true := by
  constructor
  · intro h
    simp only [Rect.meets, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨⟨⟨⟨⟨hd, hj⟩, he⟩, h1⟩, h2⟩, h3⟩, h4⟩ := h
    have wd := compat_witness _ _ hd
    have wj := compat_witness _ _ hj
    have we := compat_witness _ _ he
    refine ⟨⟨r.dom.getD (s.dom.getD 0), r.jur.getD (s.jur.getD 0),
      r.ent.getD (s.ent.getD 0), if r.vfrom ≤ s.vfrom then s.vfrom else r.vfrom⟩, ?_, ?_⟩
    · simp only [Rect.has, Bool.and_eq_true, decide_eq_true_eq]
      refine ⟨⟨⟨⟨wd.1, wj.1⟩, we.1⟩, ?_⟩, ?_⟩ <;> split <;> omega
    · simp only [Rect.has, Bool.and_eq_true, decide_eq_true_eq]
      refine ⟨⟨⟨⟨wd.2, wj.2⟩, we.2⟩, ?_⟩, ?_⟩ <;> split <;> omega
  · intro ⟨x, hr, hs⟩
    simp only [Rect.has, Bool.and_eq_true, decide_eq_true_eq] at hr hs
    obtain ⟨⟨⟨⟨rd, rj⟩, re⟩, r1⟩, r2⟩ := hr
    obtain ⟨⟨⟨⟨sd, sj⟩, se⟩, s1⟩, s2⟩ := hs
    simp only [Rect.meets, Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨⟨⟨⟨⟨⟨compat_of_fits _ _ _ rd sd, compat_of_fits _ _ _ rj sj⟩,
      compat_of_fits _ _ _ re se⟩, by omega⟩, by omega⟩, by omega⟩, by omega⟩

theorem refines_refl (a : Option Nat) : refines a a = true := by
  cases a <;> simp [refines]

theorem refines_trans (a b c : Option Nat) (h1 : refines a b = true)
    (h2 : refines b c = true) : refines a c = true := by
  cases a <;> cases b <;> cases c <;> simp_all [refines]

theorem fits_mono (a b : Option Nat) (x : Nat) (h : refines a b = true)
    (hx : fits a x = true) : fits b x = true := by
  cases a <;> cases b <;> simp_all [refines, fits]

theorem rect_le_refl (r : Rect) : r.le r = true := by
  simp [Rect.le, refines_refl]

theorem rect_le_trans (a b c : Rect) (h1 : a.le b = true) (h2 : b.le c = true) :
    a.le c = true := by
  simp only [Rect.le, Bool.and_eq_true, decide_eq_true_eq] at h1 h2 ⊢
  obtain ⟨⟨⟨⟨a1, a2⟩, a3⟩, a4⟩, a5⟩ := h1
  obtain ⟨⟨⟨⟨b1, b2⟩, b3⟩, b4⟩, b5⟩ := h2
  exact ⟨⟨⟨⟨refines_trans _ _ _ a1 b1, refines_trans _ _ _ a2 b2⟩,
    refines_trans _ _ _ a3 b3⟩, by omega⟩, by omega⟩

/-- The order is semantic: a more specific rectangle holds fewer worlds. -/
theorem rect_le_sound (r r' : Rect) (x : Atom) (hle : r.le r' = true)
    (h : r.has x = true) : r'.has x = true := by
  simp only [Rect.le, Rect.has, Bool.and_eq_true, decide_eq_true_eq] at hle h ⊢
  obtain ⟨⟨⟨⟨a1, a2⟩, a3⟩, a4⟩, a5⟩ := hle
  obtain ⟨⟨⟨⟨b1, b2⟩, b3⟩, b4⟩, b5⟩ := h
  exact ⟨⟨⟨⟨fits_mono _ _ _ a1 b1, fits_mono _ _ _ a2 b2⟩, fits_mono _ _ _ a3 b3⟩,
    by omega⟩, by omega⟩

/-! ## C. Correlated scopes (DNF) and survivor admission -/

/-- A correlated scope: a disjunction of rectangle clauses. -/
abbrev DNF := List Rect

def dnfHas (D : DNF) (x : Atom) : Bool := D.any (fun r => r.has x)

def dnfMeets (Q S : DNF) : Bool := Q.any (fun r => S.any (fun s => r.meets s))

/-- Hoare preorder: every clause of `s` sits under some clause of `s'`. -/
def dnfLe (s s' : DNF) : Bool := s.all (fun r => s'.any (fun r' => r.le r'))

theorem dnf_meets_iff (Q S : DNF) :
    dnfMeets Q S = true ↔ ∃ x : Atom, dnfHas Q x = true ∧ dnfHas S x = true := by
  simp only [dnfMeets, dnfHas, List.any_eq_true]
  constructor
  · intro ⟨r, hr, s, hs, hm⟩
    obtain ⟨x, h1, h2⟩ := (rect_meets_iff r s).mp hm
    exact ⟨x, ⟨r, hr, h1⟩, ⟨s, hs, h2⟩⟩
  · intro ⟨x, ⟨r, hr, h1⟩, ⟨s, hs, h2⟩⟩
    exact ⟨r, hr, s, hs, (rect_meets_iff r s).mpr ⟨x, h1, h2⟩⟩

theorem dnf_le_refl (s : DNF) : dnfLe s s = true := by
  simp only [dnfLe, List.all_eq_true, List.any_eq_true]
  exact fun r hr => ⟨r, hr, rect_le_refl r⟩

theorem dnf_le_trans (a b c : DNF) (h1 : dnfLe a b = true) (h2 : dnfLe b c = true) :
    dnfLe a c = true := by
  simp only [dnfLe, List.all_eq_true, List.any_eq_true] at h1 h2 ⊢
  intro r hr
  obtain ⟨r', hr', e1⟩ := h1 r hr
  obtain ⟨r'', hr'', e2⟩ := h2 r' hr'
  exact ⟨r'', hr'', rect_le_trans _ _ _ e1 e2⟩

theorem dnf_le_sound (s s' : DNF) (x : Atom) (hle : dnfLe s s' = true)
    (h : dnfHas s x = true) : dnfHas s' x = true := by
  simp only [dnfLe, dnfHas, List.all_eq_true, List.any_eq_true] at hle h ⊢
  obtain ⟨r, hr, hx⟩ := h
  obtain ⟨r', hr', e⟩ := hle r hr
  exact ⟨r', hr', rect_le_sound r r' x e hx⟩

/-- An immutable skill record with a bitemporal transaction interval. -/
structure Skill where
  id : Nat
  scope : DNF
  tx : Nat
  txEnd : Nat
  safe : Bool

/-- A query: a correlated DNF of possible worlds, pinned as of `asOf`. -/
structure Query where
  world : DNF
  asOf : Nat

/-- Survivor gate: SAFETY, sticky C* deny list, and transaction-time visibility. -/
def survives (kill : List Nat) (asOf : Nat) (k : Skill) : Bool :=
  k.safe && !(kill.contains k.id) && decide (k.tx ≤ asOf) && decide (asOf < k.txEnd)

/-- Admission test for one skill. -/
def admitSkill (kill : List Nat) (q : Query) (k : Skill) : Bool :=
  survives kill q.asOf k && dnfMeets q.world k.scope

def admitted (bank : List Skill) (kill : List Nat) (q : Query) : List Skill :=
  bank.filter (admitSkill kill q)

def skLe (a b : Skill) : Bool := dnfLe a.scope b.scope

/-- The ambiguity set `A(q)`. -/
def amb (bank : List Skill) (kill : List Nat) (q : Query) : List Skill :=
  minimal skLe (admitted bank kill q)

theorem skLe_refl : IsRefl skLe := fun a => dnf_le_refl a.scope

theorem skLe_trans : IsTrans skLe := fun a b c => dnf_le_trans a.scope b.scope c.scope

/-- **[EXACT DNF FIBER]** A skill is admitted iff it is in the bank, survives the
pin, and some joint world lies in both the query DNF and the skill DNF. -/
theorem survivor_dnf_iff_joint_atom (bank : List Skill) (kill : List Nat) (q : Query)
    (k : Skill) :
    k ∈ admitted bank kill q ↔
      k ∈ bank ∧ survives kill q.asOf k = true ∧
        ∃ x : Atom, dnfHas q.world x = true ∧ dnfHas k.scope x = true := by
  simp only [admitted, admitSkill, List.mem_filter, Bool.and_eq_true]
  rw [dnf_meets_iff]

/-- The point clause of a fully specified world. -/
def point (x : Atom) : Rect := ⟨some x.dom, some x.jur, some x.ent, x.t, x.t + 1⟩

theorem point_has (x y : Atom) : (point x).has y = true ↔ y = x := by
  cases x with
  | mk d j e t =>
    cases y with
    | mk d' j' e' t' =>
      simp only [point, Rect.has, fits, Bool.and_eq_true, decide_eq_true_iff, Atom.mk.injEq]
      constructor
      · intro ⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩
        have a := of_decide_eq_true h4
        have b := of_decide_eq_true h5
        exact ⟨h1.symm, h2.symm, h3.symm, by omega⟩
      · intro ⟨h1, h2, h3, h4⟩
        exact ⟨⟨⟨⟨h1.symm, h2.symm⟩, h3.symm⟩, decide_eq_true (by omega)⟩,
          decide_eq_true (by omega)⟩

/-- **[EXACT POINT FIBER]** For a fully observed world `x`, the admitted set is the
fiber of `x`: survivors whose correlated scope contains `x`. -/
theorem exact_fiber (bank : List Skill) (kill : List Nat) (asOf : Nat) (x : Atom)
    (k : Skill) :
    k ∈ admitted bank kill ⟨[point x], asOf⟩ ↔
      k ∈ bank ∧ survives kill asOf k = true ∧ dnfHas k.scope x = true := by
  rw [survivor_dnf_iff_joint_atom]
  constructor
  · intro ⟨a, b, y, hy, hk⟩
    have e : y = x := by
      simp only [dnfHas, List.any_cons, List.any_nil, Bool.or_false] at hy
      exact (point_has x y).mp hy
    exact ⟨a, b, e ▸ hk⟩
  · intro ⟨a, b, hk⟩
    refine ⟨a, b, x, ?_, hk⟩
    simp only [dnfHas, List.any_cons, List.any_nil, Bool.or_false]
    exact (point_has x x).mpr rfl

/-- Narrowing the query DNF (clause-wise) can only shrink the admitted set. -/
theorem admitted_narrow (bank : List Skill) (kill : List Nat) (Q Q' : DNF) (asOf : Nat)
    (hle : dnfLe Q Q' = true) (k : Skill) (hk : k ∈ admitted bank kill ⟨Q, asOf⟩) :
    k ∈ admitted bank kill ⟨Q', asOf⟩ := by
  rw [survivor_dnf_iff_joint_atom] at hk ⊢
  obtain ⟨a, b, x, hx, hs⟩ := hk
  exact ⟨a, b, x, dnf_le_sound Q Q' x hle hx, hs⟩

/-! ## D. A(q): the unique minimal antichain covering all admitted skills -/

/-- **[UNIQUE MINIMAL ANTICHAIN]** `A(q)` is an order-preserving sublist of the
admitted set; it is an antichain, covers every admitted skill, keeps every tie;
and any other saturated covering antichain of admitted skills has exactly the
members of `A(q)`. Without the antichain condition, `A(q)` is still contained in
every saturated cover (least element). -/
theorem amb_unique_minimal_antichain (bank : List Skill) (kill : List Nat) (q : Query) :
    let A := admitted bank kill q
    (amb bank kill q).Sublist A ∧ Antichain skLe (amb bank kill q) ∧
    Covers skLe (amb bank kill q) A ∧ Saturated skLe (amb bank kill q) A ∧
    (∀ M : List Skill, (∀ m ∈ M, m ∈ A) → Covers skLe M A → Saturated skLe M A →
      ∀ x ∈ amb bank kill q, x ∈ M) ∧
    (∀ M : List Skill, (∀ m ∈ M, m ∈ A) → Antichain skLe M → Covers skLe M A →
      Saturated skLe M A → ∀ x, x ∈ M ↔ x ∈ amb bank kill q) := by
  intro A
  exact ⟨minimal_sublist skLe A, minimal_antichain skLe A,
    minimal_covers skLe skLe_refl skLe_trans A, minimal_saturated skLe skLe_trans A,
    fun M hMA hcov hsat => minimal_lower skLe M A hMA hcov hsat,
    fun M hMA hanti hcov hsat => minimal_unique skLe skLe_trans M A hMA hanti hcov hsat⟩

/-- **[NON-EMPTINESS]** `admitted q ≠ [] → amb q ≠ []`. -/
theorem admitted_nonempty_implies_amb_nonempty (bank : List Skill) (kill : List Nat)
    (q : Query) (h : admitted bank kill q ≠ []) : amb bank kill q ≠ [] :=
  minimal_nonempty skLe skLe_refl skLe_trans _ h

/-- Soundness and SAFETY dominance of `A(q)`. -/
theorem amb_sound (bank : List Skill) (kill : List Nat) (q : Query) (k : Skill)
    (hk : k ∈ amb bank kill q) :
    k ∈ bank ∧ k.safe = true ∧ k.id ∉ kill ∧ k.tx ≤ q.asOf ∧ q.asOf < k.txEnd := by
  have hA := ((mem_minimal skLe _ k).mp hk).1
  rw [survivor_dnf_iff_joint_atom] at hA
  obtain ⟨hb, hs, _⟩ := hA
  simp only [survives, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hs
  obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := hs
  refine ⟨hb, h1, fun hm => ?_, h3, h4⟩
  rw [List.contains_iff_mem.mpr hm] at h2; cases h2

/-! ## E. k! order invariance, Hot == Cold, sticky C* -/

/-- **[k! ORDER INVARIANCE]** Any permutation of the bank permutes `A(q)`. -/
theorem amb_perm (bank bank' : List Skill) (kill : List Nat) (q : Query)
    (h : bank.Perm bank') : (amb bank kill q).Perm (amb bank' kill q) :=
  minimal_perm skLe (h.filter _)

/-- Any permutation (or duplication order) of the deny list leaves `A(q)` fixed. -/
theorem amb_kill_perm (bank : List Skill) (kill kill' : List Nat) (q : Query)
    (h : ∀ i, i ∈ kill ↔ i ∈ kill') : amb bank kill q = amb bank kill' q := by
  have e : admitSkill kill q = admitSkill kill' q := by
    funext k
    have c : kill.contains k.id = kill'.contains k.id :=
      Bool.eq_iff_iff.mpr (by rw [List.contains_iff_mem, List.contains_iff_mem]; exact h k.id)
    simp only [admitSkill, survives, c]
  unfold amb admitted
  rw [e]

theorem admitSkill_split (kill : List Nat) (q : Query) (k : Skill) :
    admitSkill kill q k = (!(kill.contains k.id) && admitSkill [] q k) := by
  have e : ([] : List Nat).contains k.id = false := rfl
  simp only [admitSkill, survives, e]
  cases k.safe <;> cases kill.contains k.id <;> simp

/-- **[HOT == COLD]** (i) Hot path: excise the deny list from the admitted index of
the un-denied bank, then recompute `A(q)`. (ii) Cold path: rebuild from the
surviving puts with an empty deny list. Both equal `A(q)` with the deny list. -/
theorem scope_antichain_hot_eq_cold (bank : List Skill) (kill : List Nat) (q : Query) :
    minimal skLe ((admitted bank [] q).filter (fun k => !(kill.contains k.id))) =
      amb bank kill q ∧
    amb (bank.filter (fun k => !(kill.contains k.id))) [] q = amb bank kill q := by
  have hot : (admitted bank [] q).filter (fun k => !(kill.contains k.id)) =
      admitted bank kill q := by
    unfold admitted
    rw [List.filter_filter]
    congr 1
    funext k
    rw [admitSkill_split kill q k]
  have cold : admitted (bank.filter (fun k => !(kill.contains k.id))) [] q =
      admitted bank kill q := by
    unfold admitted
    rw [List.filter_filter]
    congr 1
    funext k
    rw [admitSkill_split kill q k]
    cases kill.contains k.id <;> cases admitSkill [] q k <;> rfl
  refine ⟨by rw [hot]; rfl, ?_⟩
  unfold amb
  rw [cold]

/-- **[STICKY C*]** A denied identifier never re-enters `A(q)`, whatever is
re-delivered later and whatever is denied later. -/
theorem sticky_anti_resurrection (bank later : List Skill) (kill more : List Nat)
    (q : Query) (k : Skill) (hk : k.id ∈ kill) : k ∉ amb (bank ++ later) (kill ++ more) q := by
  intro h
  exact (amb_sound _ _ q k h).2.2.1 (List.mem_append_left _ hk)

/-! ## F. Concrete witnesses and countermodels -/

namespace Fixture

def tax := 1
def py := 2
def TX := 48
def CA := 6
def corp := 7
def indiv := 9
def forever := 1000000

def R (d j e : Option Nat) (a z : Nat) : Rect := ⟨d, j, e, a, z⟩

def sk (i : Nat) (s : DNF) (tx txEnd : Nat) (safe : Bool := true) : Skill :=
  ⟨i, s, tx, txEnd, safe⟩

def TX25 := R (some tax) (some TX) none 2025 2026
def TX26 := R (some tax) (some TX) none 2026 2027
def CA26 := R (some tax) (some CA) none 2026 2027

def B : List Skill :=
  [ sk 0 [TX25] 0 forever,                                       -- Texas tax 2025
    sk 1 [TX26] 0 forever,                                       -- Texas tax 2026
    sk 2 [CA26] 0 forever,                                       -- California tax 2026
    sk 3 [R (some tax) none none 2000 3000] 0 forever,           -- general tax fallback
    sk 4 [R (some tax) (some TX) (some corp) 2026 2027] 0 forever, -- Texas corporate 2026
    sk 5 [TX26] 0 forever false,                                 -- vetoed by SAFETY
    sk 6 [R (some py) none none 0 3000] 0 forever,               -- Python API v1
    sk 7 [R (some py) none none 0 3000] 0 forever,               -- Python API v2
    sk 8 [R (some py) none none 0 3000] 0 forever,               -- Python API v3
    sk 9 [TX25, CA26] 0 forever,                                 -- correlated: TX-2025 or CA-2026
    sk 10 [R (some tax) (some TX) (some indiv) 2026 2027] 10 20, -- individual rule, superseded at 20
    sk 11 [R (some tax) (some TX) (some indiv) 2026 2027] 20 forever ] -- its successor

def ids (A : List Skill) : List Nat := A.map Skill.id

def w (d j e t : Nat) : Atom := ⟨d, j, e, t⟩

def qCorp : Query := ⟨[point (w tax TX corp 2026)], 100⟩
def qIndiv (asOf : Nat) : Query := ⟨[point (w tax TX indiv 2026)], asOf⟩
def qPy : Query := ⟨[point (w py 0 0 2026)], 100⟩
def qOOD : Query := ⟨[point (w 3 0 0 2026)], 100⟩
/-- Correlated uncertainty: the filing is either Texas-2025 or California-2026. -/
def qUnc : Query :=
  ⟨[point (w tax TX corp 2025), point (w tax CA corp 2026)], 100⟩

/-- **[WITNESS 1: hierarchy, SAFETY, half-open end date]** The corporate query
admits {1,3,4} (5 is vetoed; 0 ends at 2026 exclusive) and collapses to {4};
Python v1/v2/v3 stay a 3-way tie; an unknown domain abstains. -/
theorem scope_witness :
    ids (admitted B [] qCorp) = [1, 3, 4] ∧ ids (amb B [] qCorp) = [4] ∧
    ids (amb B [] qPy) = [6, 7, 8] ∧ ids (amb B [] qOOD) = [] := by
  exact ⟨rfl, rfl, rfl, rfl⟩

/-- **[WITNESS 2: bitemporal as-of]** The same world resolves to the superseded
rule 10 as of 15, to its successor 11 as of 25, and to the jurisdiction rule 1
before either was recorded. -/
theorem asof_witness :
    ids (amb B [] (qIndiv 15)) = [10] ∧ ids (amb B [] (qIndiv 25)) = [11] ∧
    ids (amb B [] (qIndiv 5)) = [1] := by
  exact ⟨rfl, rfl, rfl⟩

/-- **[WITNESS 3: correlated DNF]** A two-world query keeps both incomparable
minimal skills {0, 2}; the correlated skill 9 is admitted but refined. -/
theorem correlated_witness :
    ids (admitted B [] qUnc) = [0, 2, 3, 9] ∧ ids (amb B [] qUnc) = [0, 2] := by
  exact ⟨rfl, rfl⟩

/-- **[WITNESS 4: Hot == Cold with fallback]** Denying 4 returns the corporate
query to Texas-2026 on both paths; re-delivering 4 later changes nothing. -/
theorem excise_witness :
    ids (minimal skLe ((admitted B [] qCorp).filter (fun k => !([4].contains k.id)))) = [1] ∧
    ids (amb (B.filter (fun k => !([4].contains k.id))) [] qCorp) = [1] ∧
    ids (amb (B ++ [sk 4 [R (some tax) (some TX) (some corp) 2026 2027] 0 forever])
      [4] qCorp) = [1] := by
  exact ⟨rfl, rfl, rfl⟩

/-- **[COUNTERMODEL: coordinate hull]** The coordinate hull of the two query worlds
meets Texas-2026 although neither world does, so the hull falsely admits skills
1 and 4 and changes `A(q)`. Correlated axes need the DNF. -/
def hull : Rect := R (some tax) none (some corp) 2025 2027

theorem hull_countermodel :
    dnfMeets qUnc.world [TX26] = false ∧ dnfMeets [hull] [TX26] = true ∧
    ids (amb B [] ⟨[hull], 100⟩) = [0, 2, 4] ∧ ids (amb B [] qUnc) = [0, 2] := by
  exact ⟨rfl, rfl, rfl, rfl⟩

/-- **[COUNTERMODEL: saturation is necessary]** `[v1]` is a covering antichain of
the Python admitted set, yet it drops the tied skills v2 and v3 of `A(q)`.
Uniqueness fails without saturation (a top-1 tie-break is not `A(q)`). -/
theorem unsaturated_cover_countermodel :
    let A := admitted B [] qPy
    let M := [sk 6 [R (some py) none none 0 3000] 0 forever]
    (∀ m ∈ M, m ∈ A) ∧ Antichain skLe M ∧ Covers skLe M A ∧ ¬ Saturated skLe M A ∧
    ids (amb B [] qPy) = [6, 7, 8] ∧ ids M = [6] := by
  intro A M
  have hA : A = [sk 6 [R (some py) none none 0 3000] 0 forever,
      sk 7 [R (some py) none none 0 3000] 0 forever,
      sk 8 [R (some py) none none 0 3000] 0 forever] := rfl
  refine ⟨?_, ?_, ?_, ?_, rfl, rfl⟩
  · intro m hm
    simp only [M, List.mem_singleton] at hm
    rw [hm, hA]
    exact List.mem_cons_self
  · intro a ha b hb
    simp only [M, List.mem_singleton] at ha hb
    rw [ha, hb]
    rfl
  · intro k hk
    rw [hA] at hk
    refine ⟨sk 6 [R (some py) none none 0 3000] 0 forever, List.mem_singleton_self _, ?_⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
    rcases hk with h | h | h <;> rw [h] <;> rfl
  · intro hsat
    have h7 := hsat (sk 6 [R (some py) none none 0 3000] 0 forever)
      (List.mem_singleton_self _) (sk 7 [R (some py) none none 0 3000] 0 forever)
      (by rw [hA]; simp) rfl rfl
    simp only [M, List.mem_singleton] at h7
    cases h7

/-- A non-transitive "rock-paper-scissors" specificity: 1 under 0, 2 under 1,
0 under 2. -/
def rps (a b : Nat) : Bool :=
  decide (a = b) || (a == 1 && b == 0) || (a == 2 && b == 1) || (a == 0 && b == 2)

/-- **[COUNTERMODEL: transitivity is necessary]** With a reflexive but
non-transitive specificity relation, every admitted element has a strictly more
specific rival, so the minimal set is empty although the admitted set is not:
coverage and non-emptiness fail. -/
theorem rps_countermodel :
    IsRefl rps ∧ ¬ IsTrans rps ∧ minimal rps [0, 1, 2] = [] := by
  refine ⟨fun a => by simp [rps], fun ht => ?_, rfl⟩
  have := ht 2 1 0 rfl rfl
  cases this

/-- **[COUNTERMODEL: pruned set does not commute with excision]** Filtering the
already pruned `A(q)` loses the fallback skill 1, so the hot path must excise on
the admitted index and then recompute (as in `scope_antichain_hot_eq_cold`). -/
theorem pruned_excision_countermodel :
    ids ((amb B [] qCorp).filter (fun k => !([4].contains k.id))) = [] ∧
    ids (amb B [4] qCorp) = [1] := by
  exact ⟨rfl, rfl⟩

/-- **[COUNTERMODEL: closed end dates]** With a closed valid interval, Texas-2025
and Texas-2026 would both contain the instant 2026, giving a spurious two-way tie
at the version boundary; the half-open convention admits only Texas-2026. -/
theorem half_open_boundary :
    TX25.has (w tax TX corp 2026) = false ∧ TX26.has (w tax TX corp 2026) = true ∧
    (R (some tax) (some TX) none 2025 2027).has (w tax TX corp 2026) = true := by
  exact ⟨rfl, rfl, rfl⟩

end Fixture

end V7M19

#print axioms V7M19.minimal_covers
#print axioms V7M19.minimal_unique
#print axioms V7M19.rect_meets_iff
#print axioms V7M19.dnf_meets_iff
#print axioms V7M19.survivor_dnf_iff_joint_atom
#print axioms V7M19.exact_fiber
#print axioms V7M19.admitted_narrow
#print axioms V7M19.amb_unique_minimal_antichain
#print axioms V7M19.admitted_nonempty_implies_amb_nonempty
#print axioms V7M19.amb_sound
#print axioms V7M19.amb_perm
#print axioms V7M19.amb_kill_perm
#print axioms V7M19.scope_antichain_hot_eq_cold
#print axioms V7M19.sticky_anti_resurrection
#print axioms V7M19.Fixture.scope_witness
#print axioms V7M19.Fixture.asof_witness
#print axioms V7M19.Fixture.correlated_witness
#print axioms V7M19.Fixture.excise_witness
#print axioms V7M19.Fixture.hull_countermodel
#print axioms V7M19.Fixture.unsaturated_cover_countermodel
#print axioms V7M19.Fixture.rps_countermodel
#print axioms V7M19.Fixture.pruned_excision_countermodel
#print axioms V7M19.Fixture.half_open_boundary
