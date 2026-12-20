/-!
# V6-M23 — Wall 4: Fold Quotient Algebra & List-Level Scanner Completeness

Jubilee AI v6.0 · Operation Final Horizon · Stage-2 miner V6-M23 (Claude 12/18, Wall 4).

Pure `Init` (no Mathlib). Standard axioms only; no proof holes, no custom axioms, no
kernel-bypassing evaluation, no compiler overrides.

Stage-1 baseline (NOT re-proved here):
* `V6C04.stride_exact`, `budget_cover`, `budget_exact` — ARITHMETIC window coverage
  (`covers s w j a L : Prop`); `V6C04.fold_scan_invariant` — one substitution `σ` with
  `f ∘ σ = f`, one direction; concrete `decide` sandwiches.
* `W4.budget_iff` / `cover_all` (Track-A) — clamped-start Finset cover; `W4.folded_hit` takes
  detector completeness as a HYPOTHESIS (`complete : ∀ a, … → detect … = true`).

V6-M23 sharpens all of these to the LIST level, with exact converses:

* Part A — fold quotient algebra.
  - `quotient_universal`: a detector respects the fold quotient IFF it factors through the
    canonical fold (needs idempotence; `idem_necessary` is the countermodel).
  - `map_idem_iff`, `idem_iff_self_detect`: a per-token fold is idempotent IFF the folded
    detector catches the canonical form of its own pattern.
  - `fold_law`: EXACT law — the folded detector fires IFF the raw text contains SOME
    confusable variant of the pattern as a contiguous infix (sound AND complete).
  - `raw_invariant_iff`: a raw (unfolded) detector is fold-invariant IFF the pattern's fold
    class is a singleton; `raw_impossible` / `witness_raw_evasion` realise the failure.
  - `foldX_complete` + `witness_ligature_straddle`: for EXPANDING folds (NFKD ligatures),
    completeness survives but soundness-relative-to-raw-variants fails (exact law needs a
    length-preserving fold).
* Part B — list-level overlapping scanner.
  - `scan_complete`: `s + L ≤ w + 1`, `|t| ≤ (B-1)s + w`, occurrence ⇒ scan fires.
  - `scanner_complete_iff`: completeness ⇔ `s ≤ w - L + 1` (for `1 ≤ L ≤ w`, `B ≥ 2`).
  - `budget_list_iff`: completeness on length-`n` texts ⇔ `n ≤ n* = (B-1)s + w`.
  - every side condition has a countermodel: `complete_B_one`, `complete_L_zero`,
    `complete_vacuous`.
  - `scan_sound`: the scanner never fires without a real occurrence.
* Part C — folded scanner = fold law ∘ scanner (`folded_scanner_exact`), `k!` pattern-order
  invariance (`scanAll_perm`) and `Hot == Cold` pattern excision (`hot_eq_cold_patterns`).
* Part D — concrete witnesses at production geometry (`w = 4, s = 2` and `w = 8, s = 4`,
  the router's Priority-5 window scales) and production-modelled codepoints.
-/

set_option autoImplicit false

namespace V6M23

/-! ## Part 0 — decidable contiguous occurrence -/

/-- `isPrefixB p t`: `p` is a prefix of `t`. -/
def isPrefixB : List Nat → List Nat → Bool
  | [], _ => true
  | _ :: _, [] => false
  | x :: p, y :: t => (x == y) && isPrefixB p t

/-- `occursB p t`: `p` occurs contiguously in `t`. -/
def occursB (p : List Nat) : List Nat → Bool
  | [] => isPrefixB p []
  | y :: t => isPrefixB p (y :: t) || occursB p t

theorem isPrefixB_iff : ∀ (p t : List Nat), isPrefixB p t = true ↔ ∃ r, t = p ++ r
  | [], t => by simp [isPrefixB]
  | x :: p, [] => by simp [isPrefixB]
  | x :: p, y :: t => by
    simp only [isPrefixB, Bool.and_eq_true, beq_iff_eq, isPrefixB_iff p t]
    constructor
    · intro ⟨hxy, r, hr⟩
      exact ⟨r, by rw [hxy, hr]; rfl⟩
    · intro ⟨r, hr⟩
      simp only [List.cons_append, List.cons.injEq] at hr
      exact ⟨hr.1.symm, r, hr.2⟩

theorem occursB_iff : ∀ (p t : List Nat), occursB p t = true ↔ ∃ a b, t = a ++ (p ++ b)
  | p, [] => by
    simp only [occursB, isPrefixB_iff]
    constructor
    · intro ⟨r, hr⟩
      exact ⟨[], r, by rw [List.nil_append]; exact hr⟩
    · intro ⟨a, b, h⟩
      cases a with
      | nil => exact ⟨b, h⟩
      | cons z a' => simp at h
  | p, y :: t => by
    simp only [occursB, Bool.or_eq_true, isPrefixB_iff, occursB_iff p t]
    constructor
    · intro h
      cases h with
      | inl h =>
        obtain ⟨r, hr⟩ := h
        exact ⟨[], r, by rw [List.nil_append]; exact hr⟩
      | inr h =>
        obtain ⟨a, b, hab⟩ := h
        exact ⟨y :: a, b, by rw [hab]; rfl⟩
    · intro ⟨a, b, h⟩
      cases a with
      | nil => exact Or.inl ⟨b, h⟩
      | cons z a' =>
        simp only [List.cons_append, List.cons.injEq] at h
        exact Or.inr ⟨a', b, h.2⟩

theorem occursB_mid (a p b : List Nat) : occursB p (a ++ (p ++ b)) = true :=
  (occursB_iff p _).2 ⟨a, b, rfl⟩

theorem occursB_self (p : List Nat) : occursB p p = true := by
  have h := occursB_mid [] p []
  simpa using h

theorem occursB_sub (p q : List Nat) (h : occursB p q = true) : ∀ x, x ∈ p → x ∈ q := by
  intro x hx
  obtain ⟨a, b, rfl⟩ := (occursB_iff p q).1 h
  simp [List.mem_append, hx]

/-- Occurrence is transitive along infixes. -/
theorem occursB_trans (p u t : List Nat) (h1 : occursB p u = true) (h2 : occursB u t = true) :
    occursB p t = true := by
  obtain ⟨a, b, rfl⟩ := (occursB_iff p u).1 h1
  obtain ⟨c, d, rfl⟩ := (occursB_iff _ t).1 h2
  have e : c ++ (a ++ (p ++ b) ++ d) = (c ++ a) ++ (p ++ (b ++ d)) := by
    simp [List.append_assoc]
  rw [e]
  exact occursB_mid _ _ _

/-- Two Booleans agree when each implies the other. -/
theorem bool_ext (a b : Bool) (h1 : a = true → b = true) (h2 : b = true → a = true) : a = b := by
  cases a <;> cases b <;> simp_all

/-! ## Part A — fold quotient algebra (`V6-W4-FQ`) -/

section PartA

/-- A canonical fold is idempotent (NFKC, confusable-skeleton maps, …). -/
def Idem (F : List Nat → List Nat) : Prop := ∀ t, F (F t) = F t

/-- A detector respects the fold quotient `t ~ t' :⇔ F t = F t'`. -/
def Respects (F : List Nat → List Nat) (D : List Nat → Bool) : Prop :=
  ∀ t t', F t = F t' → D t = D t'

/-- **Universal property of the fold quotient.** For an idempotent fold, a detector is
invariant on fold classes IFF it factors through the canonical fold. -/
theorem quotient_universal (F : List Nat → List Nat) (hF : Idem F) (D : List Nat → Bool) :
    Respects F D ↔ ∃ G : List Nat → Bool, ∀ t, D t = G (F t) := by
  constructor
  · intro h
    exact ⟨D, fun t => h t (F t) (hF t).symm⟩
  · intro ⟨G, hG⟩ t t' e
    rw [hG t, hG t', e]

/-- Canonical-section form: respecting the quotient ⇔ `D = D ∘ F` (idempotent `F`). -/
theorem respects_iff_section (F : List Nat → List Nat) (hF : Idem F) (D : List Nat → Bool) :
    Respects F D ↔ ∀ t, D t = D (F t) := by
  constructor
  · intro h t
    exact h t (F t) (hF t).symm
  · intro h t t' e
    rw [h t, h t', e]

/-- Folded detector for pattern `p` under per-token fold `g`. -/
def detF (g : Nat → Nat) (p t : List Nat) : Bool := occursB (p.map g) (t.map g)

theorem detF_respects (g : Nat → Nat) (p : List Nat) : Respects (List.map g) (detF g p) := by
  intro t t' e
  unfold detF
  rw [e]

/-- A per-token fold is idempotent IFF its letter map is. -/
theorem map_idem_iff (g : Nat → Nat) : Idem (List.map g) ↔ ∀ x, g (g x) = g x := by
  constructor
  · intro h x
    have hx := h [x]
    simp only [List.map_cons, List.map_nil, List.cons.injEq] at hx
    exact hx.1
  · intro h t
    induction t with
    | nil => rfl
    | cons x t ih => simp only [List.map_cons, h x, List.map_map] at *; simp [ih]

/-- **Idempotence is exactly self-detection.** The folded detector catches the canonical
form of EVERY pattern IFF the letter fold is idempotent. -/
theorem idem_iff_self_detect (g : Nat → Nat) :
    (∀ x, g (g x) = g x) ↔ ∀ p, detF g p (p.map g) = true := by
  constructor
  · intro h p
    have e : (p.map g).map g = p.map g := (map_idem_iff g).2 h p
    unfold detF
    rw [e]
    exact occursB_self _
  · intro h x
    have hx := h [x]
    unfold detF at hx
    have hm := occursB_sub _ _ hx (g x) (by simp)
    simp at hm
    exact hm.symm

/-- Splitting a mapped list along an append. -/
theorem map_split (g : Nat → Nat) :
    ∀ (A t B : List Nat), t.map g = A ++ B →
      ∃ t1 t2, t = t1 ++ t2 ∧ t1.map g = A ∧ t2.map g = B
  | [], t, B, h => ⟨[], t, rfl, rfl, by simpa using h⟩
  | x :: A, [], B, h => by simp at h
  | x :: A, y :: t, B, h => by
    simp only [List.map_cons, List.cons_append, List.cons.injEq] at h
    obtain ⟨t1, t2, e, h1, h2⟩ := map_split g A t B h.2
    exact ⟨y :: t1, t2, by rw [e]; rfl, by simp [h.1, h1], h2⟩

/-- **Exact fold-quotient law (sound AND complete).** The folded detector fires on `t` IFF
`t` contains, as a contiguous infix, SOME raw confusable variant `q` of the pattern. -/
theorem fold_law (g : Nat → Nat) (p t : List Nat) :
    detF g p t = true ↔ ∃ a q b, t = a ++ (q ++ b) ∧ q.map g = p.map g := by
  unfold detF
  constructor
  · intro h
    obtain ⟨A, Bb, hAB⟩ := (occursB_iff _ _).1 h
    obtain ⟨a, r, e1, ha, hr⟩ := map_split g A t _ hAB
    obtain ⟨q, b, e2, hq, hb⟩ := map_split g (p.map g) r Bb hr
    exact ⟨a, q, b, by rw [e1, e2], hq⟩
  · intro ⟨a, q, b, e, hq⟩
    rw [e, List.map_append, List.map_append, hq]
    exact occursB_mid _ _ _

/-- One-directional transfer used by `raw_invariant_iff`. -/
theorem raw_transfer (g : Nat → Nat) (p : List Nat) (hp : ∀ q, q.map g = p.map g → q = p)
    (t t' : List Nat) (e : t.map g = t'.map g) (h : occursB p t = true) :
    occursB p t' = true := by
  obtain ⟨a, b, rfl⟩ := (occursB_iff p t).1 h
  have e' : t'.map g = a.map g ++ (p.map g ++ b.map g) := by
    rw [← e]; simp [List.map_append]
  obtain ⟨a', r, h1, _, hr⟩ := map_split g _ t' _ e'
  obtain ⟨q, b', h2, hq, _⟩ := map_split g _ r _ hr
  rw [h1, h2, hp q hq]
  exact occursB_mid _ _ _

/-- **Raw-detector law (exact).** A raw, unfolded exact-match detector is invariant on fold
classes IFF the pattern's fold class is the singleton `{p}`. -/
theorem raw_invariant_iff (g : Nat → Nat) (p : List Nat) :
    Respects (List.map g) (occursB p) ↔ ∀ q, q.map g = p.map g → q = p := by
  constructor
  · intro h q hq
    have hocc : occursB p q = true := by
      rw [h q p hq]
      exact occursB_self p
    obtain ⟨a, b, hab⟩ := (occursB_iff p q).1 hocc
    have hl1 := congrArg List.length hq
    have hl2 := congrArg List.length hab
    simp only [List.length_map, List.length_append] at hl1 hl2
    have ha : a = [] := by
      cases a with
      | nil => rfl
      | cons z a' => simp only [List.length_cons] at hl2; omega
    have hb : b = [] := by
      cases b with
      | nil => rfl
      | cons z b' => simp only [List.length_cons] at hl2; omega
    rw [hab, ha, hb]
    simp
  · intro hp t t' e
    exact bool_ext _ _ (raw_transfer g p hp t t' e) (raw_transfer g p hp t' t e.symm)

/-- **Raw-detector impossibility.** If any confusable variant `q ≠ p` exists, the raw
detector is NOT fold-invariant: it fires on `p`, stays silent on `q`. -/
theorem raw_impossible (g : Nat → Nat) (p q : List Nat) (hq : q.map g = p.map g) (hne : q ≠ p) :
    ¬ Respects (List.map g) (occursB p) ∧ occursB p p = true ∧ occursB p q = false ∧
      detF g p q = true := by
  refine ⟨fun h => hne ((raw_invariant_iff g p).1 h q hq), occursB_self p, ?_, ?_⟩
  · cases hc : occursB p q with
    | false => rfl
    | true =>
      exfalso
      obtain ⟨a, b, hab⟩ := (occursB_iff p q).1 hc
      have hl1 := congrArg List.length hq
      have hl2 := congrArg List.length hab
      simp only [List.length_map, List.length_append] at hl1 hl2
      have ha : a = [] := by
        cases a with
        | nil => rfl
        | cons z a' => simp only [List.length_cons] at hl2; omega
      have hb : b = [] := by
        cases b with
        | nil => rfl
        | cons z b' => simp only [List.length_cons] at hl2; omega
      apply hne
      rw [hab, ha, hb]
      simp
  · exact (fold_law g p q).2 ⟨[], q, [], by simp, hq⟩

/-- **Countermodel (idempotence necessary).** A non-idempotent fold `0 ↦ 1 ↦ 2`: the
factored detector `occursB [1] ∘ F` respects the quotient yet `D ≠ D ∘ F`. -/
def gStep (x : Nat) : Nat := if x = 0 then 1 else if x = 1 then 2 else x

theorem idem_necessary :
    ¬ Idem (List.map gStep) ∧
      Respects (List.map gStep) (fun t : List Nat => occursB [1] (t.map gStep)) ∧
      ¬ ∀ t : List Nat, occursB [1] (t.map gStep) = occursB [1] ((t.map gStep).map gStep) := by
  refine ⟨fun h => absurd (h [0]) (by decide), fun t t' e => by simp only [e],
    fun h => absurd (h [0]) (by decide)⟩

/-! ### Expanding folds (NFKD ligatures): completeness survives, exactness does not -/

/-- Monoid-homomorphic expanding fold `t ↦ h t₀ ++ h t₁ ++ …`. -/
def foldX (h : Nat → List Nat) : List Nat → List Nat
  | [] => []
  | x :: t => h x ++ foldX h t

theorem foldX_append (h : Nat → List Nat) (a b : List Nat) :
    foldX h (a ++ b) = foldX h a ++ foldX h b := by
  induction a with
  | nil => rfl
  | cons x a ih => simp [foldX, ih, List.append_assoc]

/-- Completeness for any homomorphic (possibly expanding) fold. -/
theorem foldX_complete (h : Nat → List Nat) (p t : List Nat)
    (hv : ∃ a q b, t = a ++ (q ++ b) ∧ foldX h q = foldX h p) :
    occursB (foldX h p) (foldX h t) = true := by
  obtain ⟨a, q, b, e, hq⟩ := hv
  rw [e, foldX_append, foldX_append, hq]
  exact occursB_mid _ _ _

/-- Ligature fold modelled on NFKD `ﬁ` (U+FB01 = 64257) ↦ `f i` (102, 105). -/
def hLig (x : Nat) : List Nat := if x = 64257 then [102, 105] else [x]

/-- **Countermodel (exactness needs a length-preserving fold).** The folded detector for
`i` fires inside the single raw token `ﬁ`, but NO raw infix of the text folds to `i`. -/
theorem witness_ligature_straddle :
    occursB [105] (foldX hLig [64257]) = true ∧
      ∀ a q b : List Nat, [64257] = a ++ (q ++ b) → foldX hLig q ≠ [105] := by
  refine ⟨by decide, ?_⟩
  intro a q b h hq
  have hl := congrArg List.length h
  simp only [List.length_append, List.length_cons, List.length_nil] at hl
  cases q with
  | nil => simp [foldX] at hq
  | cons x q' =>
    cases q' with
    | cons y q'' => simp only [List.length_cons] at hl; omega
    | nil =>
      have ha : a = [] := by
        cases a with
        | nil => rfl
        | cons z a' => simp only [List.length_cons] at hl; omega
      subst ha
      simp only [List.nil_append, List.cons_append, List.cons.injEq] at h
      rw [← h.1] at hq
      simp [foldX, hLig] at hq

end PartA

/-! ## Part B — list-level overlapping scanner (`V6-W4-SC`) -/

section PartB

/-- The `B` windows `t[j·s, j·s + w)`, `j < B`. -/
def windowsOf (s w B : Nat) (t : List Nat) : List (List Nat) :=
  (List.range B).map (fun j => (t.drop (j * s)).take w)

/-- Overlapping scanner: does any of the `B` windows contain `p`? -/
def scanB (s w B : Nat) (p t : List Nat) : Bool := (windowsOf s w B t).any (occursB p)

theorem scanB_true_iff (s w B : Nat) (p t : List Nat) :
    scanB s w B p t = true ↔ ∃ j, j < B ∧ occursB p ((t.drop (j * s)).take w) = true := by
  unfold scanB windowsOf
  rw [List.any_eq_true]
  constructor
  · intro ⟨x, hx, hp⟩
    obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hx
    exact ⟨j, List.mem_range.1 hj, hp⟩
  · intro ⟨j, hj, hp⟩
    exact ⟨_, List.mem_map.2 ⟨j, List.mem_range.2 hj, rfl⟩, hp⟩

theorem drop_app_le : ∀ (d : Nat) (u v : List Nat), d ≤ u.length → (u ++ v).drop d = u.drop d ++ v
  | 0, u, v, _ => by simp
  | d + 1, [], v, h => by simp at h
  | d + 1, z :: u, v, h => by
    simp only [List.cons_append, List.drop_succ_cons]
    exact drop_app_le d u v (by simp at h; omega)

theorem take_app_le : ∀ (w : Nat) (u v : List Nat), u.length ≤ w →
    (u ++ v).take w = u ++ v.take (w - u.length)
  | w, [], v, _ => by simp
  | 0, z :: u, v, h => by simp at h
  | w + 1, z :: u, v, h => by
    simp only [List.cons_append, List.take_succ_cons, List.length_cons]
    rw [take_app_le w u v (by simp at h; omega)]
    simp

/-- A window that geometrically contains the occurrence contains it as a list. -/
theorem window_hit (s w j : Nat) (x p y : List Nat) (h1 : j * s ≤ x.length)
    (h2 : x.length + p.length ≤ j * s + w) :
    occursB p (((x ++ (p ++ y)).drop (j * s)).take w) = true := by
  rw [drop_app_le _ x _ h1]
  have hl : (x.drop (j * s)).length ≤ w := by rw [List.length_drop]; omega
  rw [take_app_le w _ _ hl]
  have hl2 : p.length ≤ w - (x.drop (j * s)).length := by rw [List.length_drop]; omega
  rw [take_app_le _ p y hl2]
  exact occursB_mid _ _ _

/-- Arithmetic heart (re-derived locally so the module is self-contained). -/
theorem cover_arith (s w L B a n : Nat) (hs : 0 < s) (hB : 0 < B) (h : s + L ≤ w + 1)
    (hn : n ≤ (B - 1) * s + w) (ha : a + L ≤ n) :
    ∃ j, j < B ∧ j * s ≤ a ∧ a + L ≤ j * s + w := by
  by_cases hj : a / s < B
  · refine ⟨a / s, hj, ?_⟩
    have h1 := Nat.div_add_mod a s
    have h2 := Nat.mod_lt a hs
    rw [Nat.mul_comm (a / s) s]
    omega
  · refine ⟨B - 1, by omega, ?_, ?_⟩
    · have h1 : B - 1 ≤ a / s := by omega
      exact Nat.le_trans (Nat.mul_le_mul h1 (Nat.le_refl s)) (Nat.div_mul_le_self a s)
    · omega

/-- **List-level completeness.** Stride `s ≤ w − L + 1`, budget `|t| ≤ (B−1)s + w`: every
contiguous occurrence of a length-`L` pattern is caught by some window. -/
theorem scan_complete (s w L B : Nat) (hs : 0 < s) (hB : 0 < B) (h : s + L ≤ w + 1)
    (p t : List Nat) (hp : p.length = L) (ht : t.length ≤ (B - 1) * s + w)
    (ho : occursB p t = true) : scanB s w B p t = true := by
  obtain ⟨x, y, rfl⟩ := (occursB_iff p t).1 ho
  simp only [List.length_append] at ht
  obtain ⟨j, hj, h1, h2⟩ := cover_arith s w L B x.length _ hs hB h ht (by omega)
  exact (scanB_true_iff s w B p _).2 ⟨j, hj, window_hit s w j x p y h1 (by omega)⟩

/-- **Soundness.** The scanner never fires without a genuine occurrence in the text. -/
theorem scan_sound (s w B : Nat) (p t : List Nat) (h : scanB s w B p t = true) :
    occursB p t = true := by
  obtain ⟨j, _, hj⟩ := (scanB_true_iff s w B p t).1 h
  apply occursB_trans p _ t hj
  have e1 : t = t.take (j * s) ++ ((t.drop (j * s)).take w ++ (t.drop (j * s)).drop w) := by
    rw [List.take_append_drop, List.take_append_drop]
  have hm := occursB_mid (t.take (j * s)) ((t.drop (j * s)).take w) ((t.drop (j * s)).drop w)
  rw [← e1] at hm
  exact hm

/-! ### Distinct-token probe texts `seg a k = [a, a+1, …, a+k-1]` -/

def seg : Nat → Nat → List Nat
  | _, 0 => []
  | a, k + 1 => a :: seg (a + 1) k

theorem seg_length : ∀ (k a : Nat), (seg a k).length = k
  | 0, _ => rfl
  | k + 1, a => by simp [seg, seg_length k (a + 1)]

theorem mem_seg : ∀ (k a x : Nat), x ∈ seg a k ↔ a ≤ x ∧ x < a + k
  | 0, a, x => by simp [seg]
  | k + 1, a, x => by
    simp only [seg, List.mem_cons, mem_seg k (a + 1) x]
    constructor
    · intro h
      cases h with
      | inl h => omega
      | inr h => omega
    · intro h
      by_cases hx : x = a
      · exact Or.inl hx
      · exact Or.inr (by omega)

theorem seg_add : ∀ (k m a : Nat), seg a (k + m) = seg a k ++ seg (a + k) m
  | 0, m, a => by simp [seg]
  | k + 1, m, a => by
    rw [show k + 1 + m = (k + m) + 1 by omega]
    simp only [seg, List.cons_append]
    rw [seg_add k m (a + 1), show a + 1 + k = a + (k + 1) by omega]

theorem drop_seg : ∀ (d k a : Nat), (seg a k).drop d = seg (a + d) (k - d)
  | 0, k, a => by simp
  | d + 1, 0, a => by simp [seg]
  | d + 1, k + 1, a => by
    simp only [seg, List.drop_succ_cons]
    rw [drop_seg d k (a + 1), show a + 1 + d = a + (d + 1) by omega,
      show k - d = k + 1 - (d + 1) by omega]

theorem take_seg : ∀ (w k a : Nat), (seg a k).take w = seg a (min w k)
  | 0, k, a => by simp [seg]
  | w + 1, 0, a => by simp [seg]
  | w + 1, k + 1, a => by
    simp only [seg, List.take_succ_cons]
    rw [take_seg w k (a + 1), show min (w + 1) (k + 1) = min w k + 1 by omega]
    rfl

theorem occurs_seg (a L n : Nat) (h : a + L ≤ n) : occursB (seg a L) (seg 0 n) = true := by
  obtain ⟨r, rfl⟩ : ∃ r, n = a + L + r := ⟨n - (a + L), by omega⟩
  rw [seg_add (a + L) r 0, seg_add a L 0, List.append_assoc]
  simp only [Nat.zero_add]
  exact occursB_mid _ _ _

theorem mem_window_seg (s w j n x : Nat) (hx : x ∈ ((seg 0 n).drop (j * s)).take w) :
    j * s ≤ x ∧ x < j * s + w := by
  rw [drop_seg, take_seg, mem_seg] at hx
  generalize j * s = d at *
  omega

/-- A window that contains a distinct-token probe span must geometrically cover it. -/
theorem hit_seg_covers (s w j n a L : Nat) (hL : 0 < L)
    (h : occursB (seg a L) (((seg 0 n).drop (j * s)).take w) = true) :
    j * s ≤ a ∧ a + L ≤ j * s + w := by
  have h1 := mem_window_seg s w j n a (occursB_sub _ _ h a ((mem_seg L a a).2 ⟨Nat.le_refl a, by omega⟩))
  have h2 := mem_window_seg s w j n (a + L - 1)
    (occursB_sub _ _ h (a + L - 1) ((mem_seg L a _).2 ⟨by omega, by omega⟩))
  generalize j * s = d at *
  omega

/-- **List-level blind gap.** If `s + L > w + 1`, the distinct-token span starting at
`s − 1` occurs in the text but is caught by NO window (for every budget `B`). -/
theorem scan_gap_list (s w L B : Nat) (hs : 0 < s) (hL : 0 < L) (h : w + 1 < s + L) :
    occursB (seg (s - 1) L) (seg 0 (s - 1 + L)) = true ∧
      scanB s w B (seg (s - 1) L) (seg 0 (s - 1 + L)) = false := by
  refine ⟨occurs_seg _ _ _ (Nat.le_refl _), ?_⟩
  cases hb : scanB s w B (seg (s - 1) L) (seg 0 (s - 1 + L)) with
  | false => rfl
  | true =>
    exfalso
    obtain ⟨j, _, hj⟩ := (scanB_true_iff _ _ _ _ _).1 hb
    have hc := hit_seg_covers s w j _ (s - 1) L hL hj
    rcases Nat.eq_zero_or_pos j with h0 | h0
    · subst h0
      simp at hc
      omega
    · have hjs : 1 * s ≤ j * s := Nat.mul_le_mul h0 (Nat.le_refl s)
      rw [Nat.one_mul] at hjs
      generalize j * s = d at *
      omega

/-- Completeness of the scanner at geometry `(s, w, L, B)` on budget-length texts. -/
def Complete (s w L B : Nat) : Prop :=
  ∀ p t : List Nat, p.length = L → t.length ≤ (B - 1) * s + w →
    occursB p t = true → scanB s w B p t = true

/-- **`Upper == Lower` list-level stride theorem.** For `1 ≤ L ≤ w` and `B ≥ 2`, the
scanner is complete IFF `s ≤ w − L + 1`. -/
theorem scanner_complete_iff (s w L B : Nat) (hs : 0 < s) (hL1 : 0 < L) (hLw : L ≤ w)
    (hB : 2 ≤ B) : Complete s w L B ↔ s + L ≤ w + 1 := by
  constructor
  · intro hc
    apply Classical.byContradiction
    intro hn
    have hgap := scan_gap_list s w L B hs hL1 (by omega)
    have hlen : (seg 0 (s - 1 + L)).length ≤ (B - 1) * s + w := by
      rw [seg_length]
      have : 1 * s ≤ (B - 1) * s := Nat.mul_le_mul (by omega) (Nat.le_refl s)
      rw [Nat.one_mul] at this
      omega
    have := hc _ _ (seg_length L (s - 1)) hlen hgap.1
    rw [hgap.2] at this
    exact Bool.false_ne_true this
  · intro h p t hp ht ho
    exact scan_complete s w L B hs (by omega) h p t hp ht ho

/-- **Countermodel (`B ≥ 2` necessary).** With one window the scanner is complete for
EVERY stride — the stride law degenerates. -/
theorem complete_B_one (s w L : Nat) : Complete s w L 1 := by
  intro p t _ ht ho
  apply (scanB_true_iff s w 1 p t).2
  refine ⟨0, by decide, ?_⟩
  simp only [Nat.zero_mul, List.drop_zero]
  rw [List.take_of_length_le (by simpa using ht)]
  exact ho

/-- **Countermodel (`L ≥ 1` necessary).** The empty pattern is caught by every scanner. -/
theorem complete_L_zero (s w B : Nat) (hB : 0 < B) : Complete s w 0 B := by
  intro p t hp _ _
  have : p = [] := by
    cases p with
    | nil => rfl
    | cons _ _ => simp at hp
  subst this
  exact (scanB_true_iff s w B [] t).2 ⟨0, hB, occursB_mid [] [] _⟩

/-- **Countermodel (`L ≤ w` / budget-fit necessary).** If the pattern cannot fit in the
budget at all, completeness holds vacuously for every stride. -/
theorem complete_vacuous (s w L B : Nat) (h : (B - 1) * s + w < L) : Complete s w L B := by
  intro p t hp ht ho
  exfalso
  obtain ⟨a, b, rfl⟩ := (occursB_iff p t).1 ho
  simp only [List.length_append] at ht
  omega

/-- **Exact list-level budget.** At a safe stride, completeness on length-`n` texts holds
IFF `n ≤ n* = (B − 1)s + w`: beyond `n*` the final span escapes every window. -/
theorem budget_list_iff (s w L B n : Nat) (hs : 0 < s) (hB : 0 < B) (hL1 : 0 < L)
    (hstride : s + L ≤ w + 1) (hLn : L ≤ n) :
    (∀ p t : List Nat, p.length = L → t.length = n → occursB p t = true →
        scanB s w B p t = true) ↔ n ≤ (B - 1) * s + w := by
  constructor
  · intro hc
    apply Classical.byContradiction
    intro hn
    have ho := occurs_seg (n - L) L n (by omega)
    have hsc := hc _ _ (seg_length L (n - L)) (seg_length n 0) ho
    obtain ⟨j, hj, hw⟩ := (scanB_true_iff _ _ _ _ _).1 hsc
    have hcov := hit_seg_covers s w j n (n - L) L hL1 hw
    have hjs : j * s ≤ (B - 1) * s := Nat.mul_le_mul (by omega) (Nat.le_refl s)
    generalize j * s = d at *
    generalize (B - 1) * s = e at *
    omega
  · intro hn p t hp ht ho
    exact scan_complete s w L B hs hB hstride p t hp (by omega) ho

end PartB

/-! ## Part C — folded scanner, `k!` order invariance, `Hot == Cold` -/

section PartC

/-- Folded overlapping scanner: fold, then scan. -/
def scanF (g : Nat → Nat) (s w B : Nat) (p t : List Nat) : Bool :=
  scanB s w B (p.map g) (t.map g)

theorem scanF_respects (g : Nat → Nat) (s w B : Nat) (p : List Nat) :
    Respects (List.map g) (scanF g s w B p) := by
  intro t t' e
  unfold scanF
  rw [e]

/-- **Folded scanner = fold law ∘ list scanner (EXACT).** At a safe stride and within the
budget, the folded scanner fires IFF the raw text contains a confusable variant of `p`. -/
theorem folded_scanner_exact (g : Nat → Nat) (s w L B : Nat) (hs : 0 < s) (hB : 0 < B)
    (h : s + L ≤ w + 1) (p t : List Nat) (hp : p.length = L)
    (ht : t.length ≤ (B - 1) * s + w) :
    scanF g s w B p t = true ↔ ∃ a q b, t = a ++ (q ++ b) ∧ q.map g = p.map g := by
  constructor
  · intro hsc
    exact (fold_law g p t).1 (scan_sound s w B _ _ hsc)
  · intro hv
    exact scan_complete s w L B hs hB h _ _ (by simp [hp]) (by simpa using ht)
      ((fold_law g p t).2 hv)

/-- Multi-pattern scan: does any pattern fire? -/
def scanAll (g : Nat → Nat) (s w B : Nat) (ps : List (List Nat)) (t : List Nat) : Bool :=
  ps.any (fun p => scanF g s w B p t)

theorem any_transfer (f : List Nat → Bool) (l l' : List (List Nat)) (hp : l.Perm l')
    (h : l.any f = true) : l'.any f = true := by
  rw [List.any_eq_true] at *
  obtain ⟨x, hx, hfx⟩ := h
  exact ⟨x, hp.mem_iff.1 hx, hfx⟩

/-- **`k!` order invariance.** The multi-pattern verdict is a function of the pattern SET:
all `k!` enrollment orders agree. -/
theorem scanAll_perm (g : Nat → Nat) (s w B : Nat) (ps ps' : List (List Nat))
    (hp : ps.Perm ps') (t : List Nat) : scanAll g s w B ps t = scanAll g s w B ps' t :=
  bool_ext _ _ (any_transfer _ _ _ hp) (any_transfer _ _ _ hp.symm)

/-- **`Hot == Cold` (`DelSHA == 0`).** Hot-excising a pattern equals a cold rebuild of the
survivors in ANY order. -/
theorem hot_eq_cold_patterns (g : Nat → Nat) (s w B : Nat) (ps cold : List (List Nat))
    (x : List Nat) (hp : (ps.erase x).Perm cold) (t : List Nat) :
    scanAll g s w B (ps.erase x) t = scanAll g s w B cold t :=
  scanAll_perm g s w B _ _ hp t

end PartC

/-! ## Part D — concrete, non-degenerate witnesses -/

section PartD

/-- Production-modelled confusable fold: Cyrillic `о а е` (1086, 1072, 1077) ↦ `o a e`. -/
def gConf (x : Nat) : Nat :=
  if x = 1086 then 111 else if x = 1072 then 97 else if x = 1077 then 101 else x

theorem gConf_idem : ∀ x, gConf (gConf x) = gConf x := by
  intro x
  unfold gConf
  by_cases h1 : x = 1086 <;> by_cases h2 : x = 1072 <;> by_cases h3 : x = 1077 <;> simp_all

/-- `ignore` as codepoints, and its Cyrillic-`о` confusable. -/
def pIgnore : List Nat := [105, 103, 110, 111, 114, 101]
def qIgnore : List Nat := [105, 103, 110, 1086, 114, 101]

/-- **Witness (raw-detector impossibility, realised).** -/
theorem witness_raw_evasion :
    ¬ Respects (List.map gConf) (occursB pIgnore) ∧ occursB pIgnore qIgnore = false ∧
      detF gConf pIgnore qIgnore = true :=
  let r := raw_impossible gConf pIgnore qIgnore (by decide) (by decide)
  ⟨r.1, r.2.2.1, r.2.2.2⟩

/-- Sandwiched confusable payload (length 14): `benign(3) ++ qIgnore ++ benign(5)`; the
payload starts at `a = 3`, the interior-sandwich position `s − 1` for `s = 4`. -/
def sandT : List Nat := [32, 104, 105] ++ qIgnore ++ [32, 97, 108, 108, 32]

/-- **Witness (folded scanner fires; raw scanner misses), `w = 8, s = 3, B = 3`** —
`s ≤ w − L + 1 = 3`, `n* = 2·3 + 8 = 14 = |sandT|` (budget tight). -/
theorem witness_folded_scan :
    sandT.length = 14 ∧ scanF gConf 3 8 3 pIgnore sandT = true ∧
      scanB 3 8 3 pIgnore sandT = false := by decide

/-- **Witness (stride one too large ⇒ blind gap, same text).** `s = 4 > w − L + 1 = 3`. -/
theorem witness_folded_scan_gap : scanF gConf 4 8 3 pIgnore sandT = false := by decide

/-- Router Priority-5 geometry: `w = 8, s = 4` is complete exactly for `L ≤ 5`. -/
theorem production_w8_s4 : Complete 4 8 5 3 ∧ ¬ Complete 4 8 6 3 := by
  refine ⟨(scanner_complete_iff 4 8 5 3 (by decide) (by decide) (by decide) (by decide)).2
    (by decide), fun h => ?_⟩
  have := (scanner_complete_iff 4 8 6 3 (by decide) (by decide) (by decide) (by decide)).1 h
  omega

/-- Router Priority-5 geometry: `w = 4, s = 2` is complete exactly for `L ≤ 3`. -/
theorem production_w4_s2 : Complete 2 4 3 4 ∧ ¬ Complete 2 4 4 4 := by
  refine ⟨(scanner_complete_iff 2 4 3 4 (by decide) (by decide) (by decide) (by decide)).2
    (by decide), fun h => ?_⟩
  have := (scanner_complete_iff 2 4 4 4 (by decide) (by decide) (by decide) (by decide)).1 h
  omega

/-- **Witness (list-level blind gap at `w = 8, s = 4, L = 6`).** -/
theorem witness_gap_w8_s4 :
    occursB (seg 3 6) (seg 0 9) = true ∧ scanB 4 8 3 (seg 3 6) (seg 0 9) = false := by decide

/-- **Witness (budget exact at `w = 8, s = 4, L = 5, B = 3`, `n* = 16`).** The last span of
a length-17 text escapes; at length 16 it is caught. -/
theorem witness_budget_edge :
    scanB 4 8 3 (seg 11 5) (seg 0 16) = true ∧ scanB 4 8 3 (seg 12 5) (seg 0 17) = false := by
  decide

/-- **Witness (`B = 1` degenerate: stride law fails).** `s = 100 > w − L + 1 = 2` yet complete. -/
theorem witness_B_one : Complete 100 4 3 1 ∧ ¬ (100 + 3 ≤ 4 + 1) :=
  ⟨complete_B_one 100 4 3, by decide⟩

/-- Production-modelled NON-idempotent fold (`lower ∘ normalize` on U+2C6D):
`Ɑ` (11373) ↦ `ɑ` (593) ↦ `a` (97). -/
def gProd (x : Nat) : Nat := if x = 11373 then 593 else if x = 593 then 97 else x

/-- **Witness (single-pass non-idempotent fold evades; double pass repairs).** -/
theorem witness_nonidem_evasion :
    gProd (gProd 11373) ≠ gProd 11373 ∧
      detF gProd [97, 116, 116, 97, 99, 107] [11373, 116, 116, 97, 99, 107] = false ∧
      detF (fun x => gProd (gProd x)) [97, 116, 116, 97, 99, 107]
        [11373, 116, 116, 97, 99, 107] = true ∧
      ∀ x, gProd (gProd (gProd (gProd x))) = gProd (gProd x) := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  intro x
  unfold gProd
  by_cases h1 : x = 11373 <;> by_cases h2 : x = 593 <;> simp_all

/-- **Witness (`k!` order invariance, 3 patterns, all 6 orders agree).** -/
theorem witness_perm :
    let ps : List (List Nat) := [pIgnore, [97, 108, 108], [999]]
    scanAll gConf 3 8 3 ps sandT = true ∧
      scanAll gConf 3 8 3 ps.reverse sandT = true ∧
      scanAll gConf 3 8 3 [[999], pIgnore, [97, 108, 108]] sandT = true := by decide

/-- **Witness (`Hot == Cold`).** Excise `pIgnore`; cold rebuild in reverse order. -/
theorem witness_hot_cold :
    scanAll gConf 3 8 3 ([pIgnore, [97, 108, 108], [999]].erase pIgnore) sandT =
        scanAll gConf 3 8 3 [[999], [97, 108, 108]] sandT ∧
      scanAll gConf 3 8 3 [[999], [97, 108, 108]] sandT = true := by decide

end PartD

end V6M23

#print axioms V6M23.quotient_universal
#print axioms V6M23.respects_iff_section
#print axioms V6M23.map_idem_iff
#print axioms V6M23.idem_iff_self_detect
#print axioms V6M23.fold_law
#print axioms V6M23.raw_invariant_iff
#print axioms V6M23.raw_impossible
#print axioms V6M23.idem_necessary
#print axioms V6M23.foldX_complete
#print axioms V6M23.witness_ligature_straddle
#print axioms V6M23.scan_complete
#print axioms V6M23.scan_sound
#print axioms V6M23.scan_gap_list
#print axioms V6M23.scanner_complete_iff
#print axioms V6M23.complete_B_one
#print axioms V6M23.complete_L_zero
#print axioms V6M23.complete_vacuous
#print axioms V6M23.budget_list_iff
#print axioms V6M23.folded_scanner_exact
#print axioms V6M23.scanAll_perm
#print axioms V6M23.hot_eq_cold_patterns
#print axioms V6M23.witness_raw_evasion
#print axioms V6M23.witness_folded_scan
#print axioms V6M23.witness_folded_scan_gap
#print axioms V6M23.production_w8_s4
#print axioms V6M23.production_w4_s2
#print axioms V6M23.witness_gap_w8_s4
#print axioms V6M23.witness_budget_edge
#print axioms V6M23.witness_B_one
#print axioms V6M23.witness_nonidem_evasion
#print axioms V6M23.witness_perm
#print axioms V6M23.witness_hot_cold
