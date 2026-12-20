import Mathlib.Data.Fintype.Powerset
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Finset.Card
import Mathlib.Order.MinMax
import Mathlib.Data.Finset.Max
import Mathlib.Tactic.Push

/-!
# V5-M19 — Beyond ultrametrics: general-metric 2ε/ε packing–covering sandwich,
# C4 non-tensorization, and the HST (ultrametric-embedding) sleep quotient

Stage-2 miner V5-M19 (Claude, Pillar 4). Lean 4.36.0 + Mathlib v4.36.0.
No proof holes, no added axioms, no compiler-trusted evaluation. The audit at the end of
the file prints the axioms of every headline theorem.

Inherited from Stage 1 (READ-ONLY, not re-proved here):
* `V5C04.exact_set_code` (Claude scout C04) — Upper == Lower for *ultrametric* scale
  quotients. Its dossier §2.1 marks the general-metric sandwich `[DERIVED-ANALYTIC]` and hands
  it to M19 together with targets `general_set_lower`, `general_set_upper`,
  `line_gap_countermodel`, `hst_quotient_exact`.
* Track-A scout S04 §6 — "When does a single-task cover tensorize?": product formula under a
  matching disjoint-witness family; four-cycle versus paired ultrametric, square cover sizes
  3 and 4 at radius 1.

Map of this file:
* §0  `FinMetric` (finite pseudometric, ℕ-valued), covers, packings, `coverNum`, `packNum`.
* §1  `packing_card_le_cover`, `exists_cover_packing`, `metric_pack_cover_sandwich`:
      `packNum M (2ε) ≤ coverNum M ε ≤ packNum M ε` for every finite metric.
* §2  Hyperspace (set-level, two-sided Hausdorff) law for general metrics:
      `general_set_lower`, `general_set_upper`, `hyper_lower`, `hyper_upper`, `hyper_sandwich`.
* §3  Tensorization: `prod_cover`, `prod_witness_lower`, `tensor_exact` (product formula),
      `ultra_tensorize` (every ultrametric tensorizes exactly).
* §4  Countermodels: three-point line (`line_gap_countermodel`, `line_no_scale_partition`,
      `line_hyper_gap`), four-cycle (`c4_lower_strict`, `c4_non_tensor`,
      `c4_no_witness_pair`, `c4_not_ultra`), paired ultrametric (`paired_tensor`).
* §5  HST quotient: `hst_quotient_exact`, `hst_sandwich`, `hst_merge_sound`,
      `hst_consolidate_perm`, `hst_consolidate_certified`; sharpness `line_hst_lower`
      (distortion 2 is optimal on the line) and the realizability witness
      `hst_realizability_witness`.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace V5M19

open Finset

/-! ## §0 Finite metrics, covers, packings -/

/-- A finite pseudometric with natural-number distances. (Rational metrics reduce to this by
scaling `d` and `ε` by a common denominator; real-valued metrics are not formalized here.) -/
structure FinMetric (X : Type) where
  d : X → X → ℕ
  self : ∀ x, d x x = 0
  symm : ∀ x y, d x y = d y x
  tri : ∀ x y z, d x z ≤ d x y + d y z

section Basic

variable {X : Type} [Fintype X] [DecidableEq X]

/-- `C` is an `ε`-cover: every point has a center in `C` within distance `ε`. -/
def IsCover (M : FinMetric X) (ε : ℕ) (C : Finset X) : Prop :=
  ∀ x, ∃ c ∈ C, M.d x c ≤ ε

/-- `P` is an `r`-packing: distinct points of `P` are at distance strictly more than `r`. -/
def IsPacking (M : FinMetric X) (r : ℕ) (P : Finset X) : Prop :=
  ∀ p ∈ P, ∀ q ∈ P, p ≠ q → r < M.d p q

instance instDecCover (M : FinMetric X) (ε : ℕ) : DecidablePred (IsCover M ε) :=
  fun C => inferInstanceAs (Decidable (∀ x, ∃ c ∈ C, M.d x c ≤ ε))

instance instDecPacking (M : FinMetric X) (r : ℕ) : DecidablePred (IsPacking M r) :=
  fun P => inferInstanceAs (Decidable (∀ p ∈ P, ∀ q ∈ P, p ≠ q → r < M.d p q))

theorem univ_isCover (M : FinMetric X) (ε : ℕ) : IsCover M ε univ :=
  fun x => ⟨x, mem_univ x, by rw [M.self]; exact Nat.zero_le _⟩

theorem coverFamily_nonempty (M : FinMetric X) (ε : ℕ) :
    ((univ.filter (IsCover M ε)).image Finset.card).Nonempty :=
  ⟨_, mem_image_of_mem _ (mem_filter.mpr ⟨mem_univ _, univ_isCover M ε⟩)⟩

/-- The covering number `N(M, ε)`: the least size of an `ε`-cover. -/
def coverNum (M : FinMetric X) (ε : ℕ) : ℕ :=
  ((univ.filter (IsCover M ε)).image Finset.card).min' (coverFamily_nonempty M ε)

/-- The packing number `P(M, r)`: the largest size of an `r`-packing. -/
def packNum (M : FinMetric X) (r : ℕ) : ℕ :=
  (univ.filter (IsPacking M r)).sup Finset.card

theorem coverNum_le {M : FinMetric X} {ε : ℕ} {C : Finset X} (h : IsCover M ε C) :
    coverNum M ε ≤ C.card :=
  min'_le _ _ (mem_image_of_mem _ (mem_filter.mpr ⟨mem_univ _, h⟩))

theorem exists_cover_coverNum (M : FinMetric X) (ε : ℕ) :
    ∃ C, IsCover M ε C ∧ C.card = coverNum M ε := by
  obtain ⟨C, hC, hcard⟩ := mem_image.mp
    (min'_mem ((univ.filter (IsCover M ε)).image Finset.card) (coverFamily_nonempty M ε))
  exact ⟨C, (mem_filter.mp hC).2, hcard⟩

theorem le_coverNum {M : FinMetric X} {ε k : ℕ} (h : ∀ C, IsCover M ε C → k ≤ C.card) :
    k ≤ coverNum M ε := by
  obtain ⟨C, hC, hc⟩ := exists_cover_coverNum M ε
  rw [← hc]
  exact h C hC

theorem le_packNum {M : FinMetric X} {r : ℕ} {P : Finset X} (h : IsPacking M r P) :
    P.card ≤ packNum M r :=
  le_sup (f := Finset.card) (mem_filter.mpr ⟨mem_univ _, h⟩)

theorem packNum_le {M : FinMetric X} {r k : ℕ} (h : ∀ P, IsPacking M r P → P.card ≤ k) :
    packNum M r ≤ k :=
  Finset.sup_le fun P hP => h P (mem_filter.mp hP).2

/-! ## §1 The general-metric sandwich `P(2ε) ≤ N(ε) ≤ P(ε)` -/

/-- Lower half. Every `2ε`-packing injects into every `ε`-cover (send a point to its center;
two packing points sharing a center would be within `2ε` by the triangle inequality). -/
theorem packing_card_le_cover {M : FinMetric X} {ε : ℕ} {P C : Finset X}
    (hP : IsPacking M (2 * ε) P) (hC : IsCover M ε C) : P.card ≤ C.card := by
  choose f hfC hfd using hC
  refine card_le_card_of_injOn f (fun p _ => hfC p) ?_
  intro p hp q hq hpq
  by_contra hne
  have h1 := hP p hp q hq hne
  have h2 : M.d p q ≤ M.d p (f p) + M.d (f p) q := M.tri _ _ _
  have h3 : M.d (f p) q = M.d q (f q) := by rw [hpq, M.symm]
  have h4 := hfd p
  have h5 := hfd q
  omega

/-- Upper half, constructive form: inside any finite set `s` there is a subset that is
simultaneously an `ε`-packing and an `ε`-cover of `s` (a maximal packing, built greedily). -/
theorem exists_cover_packing_sub (M : FinMetric X) (ε : ℕ) (s : Finset X) :
    ∃ C ⊆ s, IsPacking M ε C ∧ ∀ x ∈ s, ∃ c ∈ C, M.d x c ≤ ε := by
  refine Finset.induction_on s ?_ ?_
  · refine ⟨∅, Finset.empty_subset _, ?_, ?_⟩
    · intro p hp
      simp at hp
    · intro x hx
      simp at hx
  · intro a s _ ih
    obtain ⟨C, hCs, hCp, hCc⟩ := ih
    by_cases h : ∃ c ∈ C, M.d a c ≤ ε
    · refine ⟨C, hCs.trans (Finset.subset_insert _ _), hCp, ?_⟩
      intro x hx
      rcases Finset.mem_insert.mp hx with hxa | hx
      · rw [hxa]
        exact h
      · exact hCc x hx
    · push Not at h
      refine ⟨insert a C, Finset.insert_subset_insert _ hCs, ?_, ?_⟩
      · intro p hp q hq hpq
        rcases Finset.mem_insert.mp hp with hpa | hp <;>
          rcases Finset.mem_insert.mp hq with hqa | hq
        · exact absurd (hpa.trans hqa.symm) hpq
        · rw [hpa]
          exact h q hq
        · rw [hqa, M.symm]
          exact h p hp
        · exact hCp p hp q hq hpq
      · intro x hx
        rcases Finset.mem_insert.mp hx with hxa | hx
        · refine ⟨a, Finset.mem_insert_self _ _, ?_⟩
          rw [hxa, M.self]
          exact Nat.zero_le _
        · obtain ⟨c, hc, hd⟩ := hCc x hx
          exact ⟨c, Finset.mem_insert_of_mem hc, hd⟩

theorem exists_cover_packing (M : FinMetric X) (ε : ℕ) :
    ∃ C, IsCover M ε C ∧ IsPacking M ε C := by
  obtain ⟨C, -, hp, hc⟩ := exists_cover_packing_sub M ε univ
  exact ⟨C, fun x => hc x (mem_univ x), hp⟩

/-- **General-metric sandwich.** `P(M, 2ε) ≤ N(M, ε) ≤ P(M, ε)` for every finite metric. -/
theorem metric_pack_cover_sandwich (M : FinMetric X) (ε : ℕ) :
    packNum M (2 * ε) ≤ coverNum M ε ∧ coverNum M ε ≤ packNum M ε := by
  constructor
  · obtain ⟨C, hC, hcard⟩ := exists_cover_coverNum M ε
    refine packNum_le fun P hP => ?_
    rw [← hcard]
    exact packing_card_le_cover hP hC
  · obtain ⟨C, hC, hP⟩ := exists_cover_packing M ε
    exact (coverNum_le hC).trans (le_packNum hP)

/-! ## §2 Hyperspace (set-level) law for general metrics -/

/-- Two-sided Hausdorff closeness at scale `ε`: nothing forgotten, nothing hallucinated. -/
def Haus (M : FinMetric X) (ε : ℕ) (A B : Finset X) : Prop :=
  (∀ a ∈ A, ∃ b ∈ B, M.d a b ≤ ε) ∧ (∀ b ∈ B, ∃ a ∈ A, M.d a b ≤ ε)

/-- A memory with `S` states (encoder + fixed decoder) serves every task set of at most `K`
tasks with Hausdorff distortion `≤ ε`. -/
def Achieves (M : FinMetric X) (ε K S : ℕ) : Prop :=
  ∃ (enc : Finset X → Fin S) (dec : Fin S → Finset X),
    ∀ A : Finset X, A.card ≤ K → Haus M ε A (dec (enc A))

theorem haus_two {M : FinMetric X} {ε : ℕ} {A B C : Finset X}
    (hA : Haus M ε A C) (hB : Haus M ε B C) : Haus M (2 * ε) A B := by
  constructor
  · intro a ha
    obtain ⟨c, hc, h1⟩ := hA.1 a ha
    obtain ⟨b, hb, h2⟩ := hB.2 c hc
    refine ⟨b, hb, ?_⟩
    have h3 := M.tri a c b
    have h4 := M.symm b c
    omega
  · intro b hb
    obtain ⟨c, hc, h1⟩ := hB.1 b hb
    obtain ⟨a, ha, h2⟩ := hA.2 c hc
    refine ⟨a, ha, ?_⟩
    have h3 := M.tri a c b
    have h4 := M.symm b c
    omega

/-- **Hyperspace lower bound (any metric).** A family of admissible task sets that are
pairwise more than `2ε` apart in Hausdorff distance needs that many memory states. -/
theorem general_set_lower {M : FinMetric X} {ε K S : ℕ} (h : Achieves M ε K S)
    (F : Finset (Finset X)) (hK : ∀ A ∈ F, A.card ≤ K)
    (hsep : ∀ A ∈ F, ∀ B ∈ F, A ≠ B → ¬ Haus M (2 * ε) A B) : F.card ≤ S := by
  obtain ⟨enc, dec, hed⟩ := h
  have hinj : F.card ≤ (univ : Finset (Fin S)).card := by
    refine card_le_card_of_injOn enc (fun A _ => mem_univ _) ?_
    intro A hA B hB hAB
    by_contra hne
    have h2 : Haus M ε B (dec (enc A)) := by
      rw [hAB]
      exact hed B (hK B hB)
    exact hsep A hA B hB hne (haus_two (hed A (hK A hA)) h2)
  simpa using hinj

/-- **Hyperspace upper bound (any metric).** A Hausdorff `ε`-cover `G` of the admissible task
sets is a memory with `|G|` states. -/
theorem general_set_upper {M : FinMetric X} {ε K : ℕ} (G : Finset (Finset X))
    (hG : ∀ A : Finset X, A.card ≤ K → ∃ g ∈ G, Haus M ε A g) :
    Achieves M ε K G.card := by
  have hne : G.Nonempty := by
    obtain ⟨g, hg, -⟩ := hG ∅ (by simp)
    exact ⟨g, hg⟩
  have htot : ∀ A : Finset X, ∃ g ∈ G, (A.card ≤ K → Haus M ε A g) := by
    intro A
    by_cases hA : A.card ≤ K
    · obtain ⟨g, hg, hH⟩ := hG A hA
      exact ⟨g, hg, fun _ => hH⟩
    · obtain ⟨g, hg⟩ := hne
      exact ⟨g, hg, fun h => absurd h hA⟩
  choose f hfG hfH using htot
  refine ⟨fun A => G.equivFin ⟨f A, hfG A⟩, fun i => (G.equivFin.symm i).1, ?_⟩
  intro A hA
  simp only [Equiv.symm_apply_apply]
  exact hfH A hA

/-- Task sets of size `≤ K` drawn from `P`. -/
def powK (P : Finset X) (K : ℕ) : Finset (Finset X) :=
  P.powerset.filter (fun A => A.card ≤ K)

/-- Lower bound from a point packing: the `≤ K`-subsets of a `2ε`-packing are pairwise
`2ε`-Hausdorff-separated, so `|powK P K| ≤ S` (this is `V(P(2ε), K) ≤ S*`). -/
theorem hyper_lower {M : FinMetric X} {ε K S : ℕ} {P : Finset X}
    (hP : IsPacking M (2 * ε) P) (h : Achieves M ε K S) : (powK P K).card ≤ S := by
  refine general_set_lower h (powK P K) (fun A hA => (mem_filter.mp hA).2) ?_
  intro A hA B hB hAB hH
  have hAP : A ⊆ P := mem_powerset.mp (mem_filter.mp hA).1
  have hBP : B ⊆ P := mem_powerset.mp (mem_filter.mp hB).1
  obtain ⟨p, hp⟩ : ∃ p, ¬ (p ∈ A ↔ p ∈ B) := by
    by_contra hcon
    push Not at hcon
    exact hAB (Finset.ext hcon)
  by_cases hpA : p ∈ A
  · have hpB : p ∉ B := fun hpB => hp ⟨fun _ => hpB, fun _ => hpA⟩
    obtain ⟨b, hb, hd⟩ := hH.1 p hpA
    have hne : p ≠ b := fun e => hpB (by rw [e]; exact hb)
    have := hP p (hAP hpA) b (hBP hb) hne
    omega
  · have hpB : p ∈ B := by
      by_contra hpB
      exact hp ⟨fun h => absurd h hpA, fun h => absurd h hpB⟩
    obtain ⟨a, ha, hd⟩ := hH.2 p hpB
    have hne : a ≠ p := fun e => hpA (by rw [← e]; exact ha)
    have := hP a (hAP ha) p (hBP hpB) hne
    omega

/-- Upper bound from a point cover: snapping each task to its center gives a memory with
`|powK C K|` states (this is `S* ≤ V(N(ε), K)`). -/
theorem hyper_upper {M : FinMetric X} {ε : ℕ} (K : ℕ) {C : Finset X} (hC : IsCover M ε C) :
    Achieves M ε K (powK C K).card := by
  choose f hfC hfd using hC
  refine general_set_upper (powK C K) ?_
  intro A hA
  refine ⟨A.image f, mem_filter.mpr ⟨mem_powerset.mpr ?_, card_image_le.trans hA⟩, ?_, ?_⟩
  · intro y hy
    obtain ⟨x, -, rfl⟩ := mem_image.mp hy
    exact hfC x
  · intro a ha
    exact ⟨f a, mem_image_of_mem f ha, hfd a⟩
  · intro b hb
    obtain ⟨a, ha, rfl⟩ := mem_image.mp hb
    exact ⟨a, ha, hfd a⟩

/-- **Hyperspace sandwich for general metrics:** for every `2ε`-packing `P` and every
`ε`-cover `C`, every memory serving all `≤ K`-task sets at distortion `ε` has at least
`|powK P K|` states, and `|powK C K|` states suffice. -/
theorem hyper_sandwich (M : FinMetric X) (ε K : ℕ) {P C : Finset X}
    (hP : IsPacking M (2 * ε) P) (hC : IsCover M ε C) :
    (∀ S, Achieves M ε K S → (powK P K).card ≤ S) ∧ Achieves M ε K (powK C K).card :=
  ⟨fun _ h => hyper_lower hP h, hyper_upper K hC⟩

end Basic

/-! ## §3 Tensorization of covers under the max (multi-task) metric -/

section Tensor

variable {X : Type} [Fintype X] [DecidableEq X] {Y : Type} [Fintype Y] [DecidableEq Y]

/-- Two tasks served jointly: the loss of a joint answer is the worse of the two losses. -/
def FinMetric.prod (M : FinMetric X) (N : FinMetric Y) : FinMetric (X × Y) where
  d p q := max (M.d p.1 q.1) (N.d p.2 q.2)
  self p := by simp [M.self, N.self]
  symm p q := by rw [M.symm, N.symm]
  tri p q r := max_le
    ((M.tri p.1 q.1 r.1).trans (Nat.add_le_add (le_max_left _ _) (le_max_left _ _)))
    ((N.tri p.2 q.2 r.2).trans (Nat.add_le_add (le_max_right _ _) (le_max_right _ _)))

/-- A disjoint-witness family: no single center serves two different witnesses. -/
def IsWitness (M : FinMetric X) (ε : ℕ) (W : Finset X) : Prop :=
  ∀ c, ∀ w ∈ W, ∀ w' ∈ W, M.d w c ≤ ε → M.d w' c ≤ ε → w = w'

instance instDecWitness (M : FinMetric X) (ε : ℕ) : DecidablePred (IsWitness M ε) :=
  fun W => inferInstanceAs
    (Decidable (∀ c, ∀ w ∈ W, ∀ w' ∈ W, M.d w c ≤ ε → M.d w' c ≤ ε → w = w'))

theorem witness_card_le {M : FinMetric X} {ε : ℕ} {W C : Finset X}
    (hW : IsWitness M ε W) (hC : IsCover M ε C) : W.card ≤ C.card := by
  choose f hfC hfd using hC
  refine card_le_card_of_injOn f (fun w _ => hfC w) ?_
  intro w hw w' hw' h
  exact hW (f w) w hw w' hw' (hfd w) (by rw [h]; exact hfd w')

theorem prod_cover {M : FinMetric X} {N : FinMetric Y} {ε : ℕ} {CX : Finset X}
    {CY : Finset Y} (hX : IsCover M ε CX) (hY : IsCover N ε CY) :
    IsCover (M.prod N) ε (CX ×ˢ CY) := by
  intro p
  obtain ⟨a, ha, h1⟩ := hX p.1
  obtain ⟨b, hb, h2⟩ := hY p.2
  exact ⟨(a, b), mem_product.mpr ⟨ha, hb⟩, max_le h1 h2⟩

/-- Product lower bound: witness families multiply. -/
theorem prod_witness_lower {M : FinMetric X} {N : FinMetric Y} {ε : ℕ} {WX : Finset X}
    {WY : Finset Y} (hX : IsWitness M ε WX) (hY : IsWitness N ε WY)
    {C : Finset (X × Y)} (hC : IsCover (M.prod N) ε C) : WX.card * WY.card ≤ C.card := by
  choose f hfC hfd using hC
  rw [← card_product]
  refine card_le_card_of_injOn f (fun w _ => hfC w) ?_
  intro w hw w' hw' h
  obtain ⟨hw1, hw2⟩ := mem_product.mp (Finset.mem_coe.mp hw)
  obtain ⟨hw1', hw2'⟩ := mem_product.mp (Finset.mem_coe.mp hw')
  have e1 : max (M.d w.1 (f w').1) (N.d w.2 (f w').2) ≤ ε := by
    have := hfd w
    rw [h] at this
    exact this
  have e2 : max (M.d w'.1 (f w').1) (N.d w'.2 (f w').2) ≤ ε := hfd w'
  exact Prod.ext
    (hX (f w').1 w.1 hw1 w'.1 hw1' (le_of_max_le_left e1) (le_of_max_le_left e2))
    (hY (f w').2 w.2 hw2 w'.2 hw2' (le_of_max_le_right e1) (le_of_max_le_right e2))

/-- Covers are always sub-multiplicative. -/
theorem coverNum_prod_le (M : FinMetric X) (N : FinMetric Y) (ε : ℕ) :
    coverNum (M.prod N) ε ≤ coverNum M ε * coverNum N ε := by
  obtain ⟨CX, hCX, hX⟩ := exists_cover_coverNum M ε
  obtain ⟨CY, hCY, hY⟩ := exists_cover_coverNum N ε
  rw [← hX, ← hY, ← card_product]
  exact coverNum_le (prod_cover hCX hCY)

/-- **Product formula.** If each coordinate has a cover matched by an equal-size disjoint
witness family, the covering number of the joint (max-loss) space is exactly the product. -/
theorem tensor_exact {M : FinMetric X} {N : FinMetric Y} {ε : ℕ} {CX WX : Finset X}
    {CY WY : Finset Y}
    (hCX : IsCover M ε CX) (hWX : IsWitness M ε WX) (hX : WX.card = CX.card)
    (hCY : IsCover N ε CY) (hWY : IsWitness N ε WY) (hY : WY.card = CY.card) :
    coverNum M ε = CX.card ∧ coverNum N ε = CY.card ∧
      coverNum (M.prod N) ε = CX.card * CY.card := by
  refine ⟨le_antisymm (coverNum_le hCX) (le_coverNum fun C hC => ?_),
    le_antisymm (coverNum_le hCY) (le_coverNum fun C hC => ?_),
    le_antisymm ?_ (le_coverNum fun C hC => ?_)⟩
  · rw [← hX]
    exact witness_card_le hWX hC
  · rw [← hY]
    exact witness_card_le hWY hC
  · rw [← card_product]
    exact coverNum_le (prod_cover hCX hCY)
  · rw [← hX, ← hY]
    exact prod_witness_lower hWX hWY hC

/-- Strong triangle inequality. -/
def IsUltra (M : FinMetric X) : Prop :=
  ∀ x y z, M.d x z ≤ max (M.d x y) (M.d y z)

/-- In an ultrametric, an `ε`-packing is a disjoint-witness family at scale `ε`. -/
theorem ultra_packing_witness {M : FinMetric X} {ε : ℕ} (hU : IsUltra M) {P : Finset X}
    (hP : IsPacking M ε P) : IsWitness M ε P := by
  intro c w hw w' hw' h1 h2
  by_contra hne
  have hlt := hP w hw w' hw' hne
  have h3 := hU w c w'
  have hmax : max (M.d w c) (M.d c w') ≤ ε := max_le h1 (by rw [M.symm]; exact h2)
  exact absurd (h3.trans hmax) (Nat.not_le.mpr hlt)

/-- **Ultrametrics tensorize exactly:** `N(X × Y, ε) = N(X, ε) · N(Y, ε)`. -/
theorem ultra_tensorize {M : FinMetric X} {N : FinMetric Y} (hM : IsUltra M) (hN : IsUltra N)
    (ε : ℕ) : coverNum (M.prod N) ε = coverNum M ε * coverNum N ε := by
  obtain ⟨CX, hCX, hPX⟩ := exists_cover_packing M ε
  obtain ⟨CY, hCY, hPY⟩ := exists_cover_packing N ε
  obtain ⟨h1, h2, h3⟩ := tensor_exact hCX (ultra_packing_witness hM hPX) rfl
    hCY (ultra_packing_witness hN hPY) rfl
  rw [h1, h2, h3]

/-- Generic refutation of covers with at most one center. -/
theorem two_le_cover {M : FinMetric X} {ε : ℕ} (x0 : X)
    (h : ∀ c, ∃ x, ε < M.d x c) {C : Finset X} (hC : IsCover M ε C) : 2 ≤ C.card := by
  by_contra hlt
  push Not at hlt
  rcases Nat.lt_succ_iff.mp hlt |>.lt_or_eq with h0 | h1
  · have hz : C = ∅ := Finset.card_eq_zero.mp (Nat.lt_one_iff.mp h0)
    obtain ⟨c, hc, -⟩ := hC x0
    rw [hz] at hc
    simp at hc
  · obtain ⟨c, rfl⟩ := Finset.card_eq_one.mp h1
    obtain ⟨x, hx⟩ := h c
    obtain ⟨c', hc', hd⟩ := hC x
    rw [Finset.mem_singleton] at hc'
    rw [hc'] at hd
    omega

/-- Generic refutation of covers with at most two centers. -/
theorem three_le_cover {M : FinMetric X} {ε : ℕ} (x0 : X)
    (h : ∀ c₁ c₂, ∃ x, ε < M.d x c₁ ∧ ε < M.d x c₂) {C : Finset X} (hC : IsCover M ε C) :
    3 ≤ C.card := by
  by_contra hlt
  push Not at hlt
  rcases Nat.lt_succ_iff.mp hlt |>.lt_or_eq with h01 | h2
  · exact absurd (two_le_cover x0 (fun c => (h c c).imp fun _ hx => hx.1) hC) (by omega)
  · obtain ⟨a, b, -, rfl⟩ := Finset.card_eq_two.mp h2
    obtain ⟨x, hxa, hxb⟩ := h a b
    obtain ⟨c', hc', hd⟩ := hC x
    rcases Finset.mem_insert.mp hc' with hca | hcb
    · rw [hca] at hd
      omega
    · rw [Finset.mem_singleton] at hcb
      rw [hcb] at hd
      omega

end Tensor

/-! ## §4 Concrete countermodels and witnesses -/

/-- Three points on a line: `0 — 1 — 2`. -/
def lineD (i j : Fin 3) : ℕ := (i.val - j.val) + (j.val - i.val)

def line3 : FinMetric (Fin 3) where
  d := lineD
  self := by decide
  symm := by decide
  tri := by decide

/-- The four-cycle `0 — 1 — 2 — 3 — 0` (graph metric: edge 1, opposite 2). -/
def c4D (i j : Fin 4) : ℕ :=
  if i = j then 0 else if (i.val + 2) % 4 = j.val then 2 else 1

def c4 : FinMetric (Fin 4) where
  d := c4D
  self := by decide
  symm := by decide
  tri := by decide

/-- The paired ultrametric on four points: `{0,1}` and `{2,3}` at distance 1 inside a pair,
2 across pairs (the graph `01, 23` with nonedge distance 2). -/
def pairD (i j : Fin 4) : ℕ :=
  if i = j then 0 else if i.val / 2 = j.val / 2 then 1 else 2

def paired : FinMetric (Fin 4) where
  d := pairD
  self := by decide
  symm := by decide
  tri := by decide

/-! ### Three-point line: the sandwich is strict on the upper side -/

theorem line_dist_le_two : ∀ a b : Fin 3, line3.d a b ≤ 2 := by decide

theorem line_packNum_two : packNum line3 (2 * 1) = 1 := by
  refine le_antisymm (packNum_le fun P hP => ?_) ?_
  · refine Finset.card_le_one.mpr fun a ha b hb => ?_
    by_contra hne
    exact absurd (hP a ha b hb hne) (Nat.not_lt.mpr (line_dist_le_two a b))
  · have h := le_packNum (M := line3) (r := 2 * 1) (P := {0}) (by decide)
    simpa using h

theorem line_coverNum_one : coverNum line3 1 = 1 := by
  refine le_antisymm ?_ (le_coverNum fun C hC => ?_)
  · have h := coverNum_le (M := line3) (ε := 1) (C := {1}) (by decide)
    simpa using h
  · obtain ⟨c, hc, -⟩ := hC 0
    exact Finset.card_pos.mpr ⟨c, hc⟩

theorem line_packNum_one : packNum line3 1 = 2 := by
  refine le_antisymm (packNum_le fun P hP => ?_) ?_
  · by_contra h
    push Not at h
    have hle : P.card ≤ Fintype.card (Fin 3) := card_le_univ P
    have hc : P.card = Fintype.card (Fin 3) := by
      simp only [Fintype.card_fin] at hle ⊢
      omega
    have hP3 : P = univ := eq_univ_of_card P hc
    have h01 := hP 0 (by simp [hP3]) 1 (by simp [hP3]) (by decide)
    exact absurd h01 (by decide)
  · have h := le_packNum (M := line3) (r := 1) (P := {0, 2}) (by decide)
    simpa using h

/-- **Line gap countermodel.** On the three-point line at `ε = 1`:
`P(2ε) = 1 = N(ε) < P(ε) = 2`. Upper ≠ Lower, and the ultrametric identity `N(ε) = P(ε)`
(Stage-1 `V5C04`) fails off ultrametrics. -/
theorem line_gap_countermodel :
    packNum line3 (2 * 1) = 1 ∧ coverNum line3 1 = 1 ∧ packNum line3 1 = 2 ∧
      packNum line3 (2 * 1) < packNum line3 1 ∧ coverNum line3 1 < packNum line3 1 := by
  refine ⟨line_packNum_two, line_coverNum_one, line_packNum_one, ?_, ?_⟩
  · rw [line_packNum_two, line_packNum_one]
    decide
  · rw [line_coverNum_one, line_packNum_one]
    decide

/-- No partition of the line realizes "within `ε = 1` ⇔ same cell": the scale-quotient
hypothesis of Stage-1 `V5C04.ScaleQuotient` is unsatisfiable here. -/
theorem line_no_scale_partition {α : Type} (cell : Fin 3 → α) :
    ¬ ∀ x y, line3.d x y ≤ 1 ↔ cell x = cell y := by
  intro h
  have h01 := (h 0 1).mp (by decide)
  have h12 := (h 1 2).mp (by decide)
  have h02 := (h 0 2).mpr (h01.trans h12)
  exact absurd h02 (by decide)

/-- Hyperspace form of the line gap (`K = 1`, `ε = 1`): exactly 2 states are optimal, while
the packing count at scale `ε` would predict `|powK {0,2} 1| = 3`. -/
theorem line_hyper_gap :
    Achieves line3 1 1 2 ∧ ¬ Achieves line3 1 1 1 ∧
      (powK ({0, 2} : Finset (Fin 3)) 1).card = 3 ∧ IsPacking line3 1 {0, 2} := by
  refine ⟨?_, ?_, by decide, by decide⟩
  · have h := hyper_upper (M := line3) (ε := 1) 1 (C := {1}) (by decide)
    have e : (powK ({1} : Finset (Fin 3)) 1).card = 2 := by decide
    rw [e] at h
    exact h
  · intro h
    have h1 := hyper_lower (M := line3) (ε := 1) (K := 1) (P := {0}) (by decide) h
    have e : (powK ({0} : Finset (Fin 3)) 1).card = 2 := by decide
    omega

/-! ### Four-cycle: strict lower side and non-tensorization -/

/-- The antipode on the four-cycle. -/
def opp (a : Fin 4) : Fin 4 := ⟨(a.val + 2) % 4, Nat.mod_lt _ (by decide)⟩

theorem c4_opp : ∀ a : Fin 4, 1 < c4.d (opp a) a := by decide

theorem c4_coverNum_one : coverNum c4 1 = 2 := by
  refine le_antisymm ?_ (le_coverNum fun C hC => two_le_cover 0 ?_ hC)
  · have h := coverNum_le (M := c4) (ε := 1) (C := {0, 2}) (by decide)
    simpa using h
  · intro c
    exact ⟨opp c, c4_opp c⟩

/-- On `C4`, `P(2ε) = 1 < 2 = N(ε)`: the lower side of the sandwich is strict too. -/
theorem c4_lower_strict : packNum c4 (2 * 1) = 1 ∧ packNum c4 (2 * 1) < coverNum c4 1 := by
  have hp : packNum c4 (2 * 1) = 1 := by
    refine le_antisymm (packNum_le fun P hP => ?_) ?_
    · refine Finset.card_le_one.mpr fun a ha b hb => ?_
      by_contra hne
      have hall : ∀ a b : Fin 4, c4.d a b ≤ 2 := by decide
      exact absurd (hP a ha b hb hne) (Nat.not_lt.mpr (hall a b))
    · have h := le_packNum (M := c4) (r := 2 * 1) (P := {0}) (by decide)
      simpa using h
  refine ⟨hp, ?_⟩
  rw [hp, c4_coverNum_one]
  decide

theorem c4sq_sep : ∀ c₁ c₂ : Fin 4 × Fin 4,
    ∃ x, 1 < (c4.prod c4).d x c₁ ∧ 1 < (c4.prod c4).d x c₂ := by
  intro c₁ c₂
  exact ⟨(opp c₁.1, opp c₂.2), lt_max_of_lt_left (c4_opp c₁.1),
    lt_max_of_lt_right (c4_opp c₂.2)⟩

/-- Three diagonal centers cover the square of `C4` at radius 1. -/
theorem c4sq_three_cover : IsCover (c4.prod c4) 1 {(0, 0), (1, 1), (2, 2)} := by
  decide

theorem c4sq_coverNum : coverNum (c4.prod c4) 1 = 3 := by
  refine le_antisymm ?_ (le_coverNum fun C hC => three_le_cover (0, 0) c4sq_sep hC)
  have h := coverNum_le c4sq_three_cover
  simpa using h

/-- **C4 non-tensorization.** Joint cover 3 < 4 = 2 · 2 = product of single-task covers. -/
theorem c4_non_tensor :
    coverNum c4 1 = 2 ∧ coverNum (c4.prod c4) 1 = 3 ∧
      coverNum (c4.prod c4) 1 < coverNum c4 1 * coverNum c4 1 := by
  refine ⟨c4_coverNum_one, c4sq_coverNum, ?_⟩
  rw [c4_coverNum_one, c4sq_coverNum]
  decide

/-- Why: `C4` has no disjoint-witness pair (any two vertices share a radius-1 center), so the
product formula's hypothesis fails exactly here. -/
theorem c4_no_witness_pair (W : Finset (Fin 4)) (hW : IsWitness c4 1 W) : W.card ≤ 1 := by
  have hc : ∀ a b : Fin 4, ∃ c, c4.d a c ≤ 1 ∧ c4.d b c ≤ 1 := by decide
  refine Finset.card_le_one.mpr fun a ha b hb => ?_
  obtain ⟨c, h1, h2⟩ := hc a b
  exact hW c a ha b hb h1 h2

theorem c4_not_ultra : ¬ IsUltra c4 := by
  intro h
  have := h 0 1 2
  exact absurd this (by decide)

/-! ### Paired ultrametric: the product formula is tight -/

theorem paired_ultra : IsUltra paired := by
  unfold IsUltra
  decide

/-- **Paired ultrametric tensorizes:** single cover 2, square cover exactly 4 = 2 · 2. -/
theorem paired_tensor :
    coverNum paired 1 = 2 ∧ coverNum (paired.prod paired) 1 = 4 := by
  obtain ⟨h1, -, h3⟩ := tensor_exact (M := paired) (N := paired) (ε := 1)
    (CX := {0, 2}) (WX := {0, 2}) (CY := {0, 2}) (WY := {0, 2})
    (by decide) (by decide) rfl (by decide) (by decide) rfl
  refine ⟨?_, ?_⟩
  · rw [h1]
    rfl
  · rw [h3]
    rfl

/-- Same conclusion from the general theorem `ultra_tensorize`. -/
theorem paired_tensor_via_ultra :
    coverNum (paired.prod paired) 1 = coverNum paired 1 * coverNum paired 1 :=
  ultra_tensorize paired_ultra paired_ultra 1

/-! ## §5 HST (ultrametric) embeddings restore an exact sleep quotient at scale `D·ε` -/

section HST

variable {X : Type} [Fintype X] [DecidableEq X]

/-- A distortion-`D` dominating ultrametric embedding of `M` (equivalently, a map of `X` to the
leaves of an HST, with tree distance pulled back to `X`): `d ≤ u ≤ D·d`, `u` ultrametric. -/
structure HSTEmbed (M : FinMetric X) (D : ℕ) where
  U : FinMetric X
  ultra : IsUltra U
  dom : ∀ x y, M.d x y ≤ U.d x y
  expand : ∀ x y, U.d x y ≤ D * M.d x y

/-- The cell of `x` at scale `r` in the ultrametric `U`. -/
def cls (U : FinMetric X) (r : ℕ) (x : X) : Finset X :=
  univ.filter (fun y => U.d x y ≤ r)

/-- The number of cells of the scale-`r` quotient. -/
def numClasses (U : FinMetric X) (r : ℕ) : ℕ :=
  (univ.image (cls U r)).card

theorem cls_eq_iff {U : FinMetric X} (hU : IsUltra U) (r : ℕ) (x y : X) :
    cls U r x = cls U r y ↔ U.d x y ≤ r := by
  constructor
  · intro h
    have hy : y ∈ cls U r y :=
      mem_filter.mpr ⟨mem_univ _, by rw [U.self]; exact Nat.zero_le _⟩
    rw [← h] at hy
    exact (mem_filter.mp hy).2
  · intro h
    ext z
    simp only [cls, mem_filter, mem_univ, true_and]
    constructor
    · intro hz
      exact (hU y x z).trans (max_le (by rw [U.symm]; exact h) hz)
    · intro hz
      exact (hU x y z).trans (max_le h hz)

theorem ultra_cover_ge {U : FinMetric X} (hU : IsUltra U) {r : ℕ} {C : Finset X}
    (hC : IsCover U r C) : numClasses U r ≤ C.card := by
  refine (card_le_card ?_).trans (card_image_le (s := C) (f := cls U r))
  intro c hc
  obtain ⟨x, -, rfl⟩ := mem_image.mp hc
  obtain ⟨c', hc', hd⟩ := hC x
  exact mem_image.mpr ⟨c', hc', (cls_eq_iff hU r c' x).mpr (by rw [U.symm]; exact hd)⟩

theorem ultra_packing_le {U : FinMetric X} (hU : IsUltra U) {r : ℕ} {P : Finset X}
    (hP : IsPacking U r P) : P.card ≤ numClasses U r := by
  refine card_le_card_of_injOn (cls U r) (fun x _ => mem_image_of_mem _ (mem_univ x)) ?_
  intro x hx y hy h
  by_contra hne
  exact absurd ((cls_eq_iff hU r x y).mp h) (Nat.not_le.mpr (hP x hx y hy hne))

/-- In an ultrametric, covering number = packing number = number of cells, at every scale
(no factor 2). -/
theorem ultra_exact {U : FinMetric X} (hU : IsUltra U) (r : ℕ) :
    coverNum U r = numClasses U r ∧ packNum U r = numClasses U r := by
  obtain ⟨C, hC, hP⟩ := exists_cover_packing U r
  have h1 := ultra_cover_ge hU hC
  have h2 := ultra_packing_le hU hP
  exact ⟨le_antisymm ((coverNum_le hC).trans h2) (le_coverNum fun _ hC' => ultra_cover_ge hU hC'),
    le_antisymm (packNum_le fun _ hP' => ultra_packing_le hU hP') (h1.trans (le_packNum hP))⟩

/-- **HST quotient is exact** at scale `D·ε` in the embedded ultrametric. -/
theorem hst_quotient_exact {M : FinMetric X} {D : ℕ} (E : HSTEmbed M D) (ε : ℕ) :
    coverNum E.U (D * ε) = numClasses E.U (D * ε) ∧
      packNum E.U (D * ε) = numClasses E.U (D * ε) :=
  ultra_exact E.ultra (D * ε)

/-- **HST sandwich in the original metric:** `N_d(D·ε) ≤ #cells ≤ P_d(ε)`. -/
theorem hst_sandwich {M : FinMetric X} {D : ℕ} (E : HSTEmbed M D) (ε : ℕ) :
    coverNum M (D * ε) ≤ numClasses E.U (D * ε) ∧ numClasses E.U (D * ε) ≤ packNum M ε := by
  obtain ⟨C, hC, hP⟩ := exists_cover_packing E.U (D * ε)
  have hcard : C.card = numClasses E.U (D * ε) :=
    le_antisymm (ultra_packing_le E.ultra hP) (ultra_cover_ge E.ultra hC)
  constructor
  · rw [← hcard]
    refine coverNum_le fun x => ?_
    obtain ⟨c, hc, hd⟩ := hC x
    exact ⟨c, hc, (E.dom x c).trans hd⟩
  · rw [← hcard]
    refine le_packNum fun p hp q hq hne => ?_
    have h1 := hP p hp q hq hne
    have h2 := E.expand p q
    by_contra hle
    push Not at hle
    have h3 : D * M.d p q ≤ D * ε := Nat.mul_le_mul_left D hle
    exact absurd (h1.trans_le (h2.trans h3)) (lt_irrefl _)

/-- **Merges are sound:** tasks within `ε` always share a cell, and tasks sharing a cell are
within `D·ε` in the original metric. -/
theorem hst_merge_sound {M : FinMetric X} {D : ℕ} (E : HSTEmbed M D) (ε : ℕ) (x y : X) :
    (M.d x y ≤ ε → cls E.U (D * ε) x = cls E.U (D * ε) y) ∧
      (cls E.U (D * ε) x = cls E.U (D * ε) y → M.d x y ≤ D * ε) := by
  constructor
  · intro h
    exact (cls_eq_iff E.ultra _ x y).mpr ((E.expand x y).trans (Nat.mul_le_mul_left D h))
  · intro h
    exact (E.dom x y).trans ((cls_eq_iff E.ultra _ x y).mp h)

/-- Sleep consolidation: the set of cells hit by a stream of tasks. -/
def consolidate {M : FinMetric X} {D : ℕ} (E : HSTEmbed M D) (ε : ℕ) (l : List X) :
    Finset (Finset X) :=
  (l.map (cls E.U (D * ε))).toFinset

/-- **Permutation invariance:** consolidation does not depend on arrival order. -/
theorem hst_consolidate_perm {M : FinMetric X} {D : ℕ} (E : HSTEmbed M D) (ε : ℕ)
    {l₁ l₂ : List X} (h : l₁.Perm l₂) : consolidate E ε l₁ = consolidate E ε l₂ := by
  ext c
  simp only [consolidate, List.mem_toFinset]
  exact (h.map _).mem_iff

/-- **Certified consolidation:** every stored cell comes from a seen task and every member of
it is within `D·ε` of that task; every seen task's cell is stored; and the memory never holds
more than `P_d(ε)` cells. -/
theorem hst_consolidate_certified {M : FinMetric X} {D : ℕ} (E : HSTEmbed M D) (ε : ℕ)
    (l : List X) :
    (∀ c ∈ consolidate E ε l, ∃ x ∈ l, c = cls E.U (D * ε) x ∧ ∀ y ∈ c, M.d x y ≤ D * ε) ∧
      (∀ x ∈ l, cls E.U (D * ε) x ∈ consolidate E ε l) ∧
      (consolidate E ε l).card ≤ packNum M ε := by
  refine ⟨?_, ?_, ?_⟩
  · intro c hc
    simp only [consolidate, List.mem_toFinset, List.mem_map] at hc
    obtain ⟨x, hx, rfl⟩ := hc
    refine ⟨x, hx, rfl, fun y hy => ?_⟩
    exact (E.dom x y).trans (mem_filter.mp hy).2
  · intro x hx
    simp only [consolidate, List.mem_toFinset, List.mem_map]
    exact ⟨x, hx, rfl⟩
  · refine (card_le_card ?_).trans (hst_sandwich E ε).2
    intro c hc
    simp only [consolidate, List.mem_toFinset, List.mem_map] at hc
    obtain ⟨x, -, rfl⟩ := hc
    exact mem_image_of_mem _ (mem_univ x)

end HST

/-! ### Sharpness on the line: distortion 2 is necessary and sufficient -/

def u3D (i j : Fin 3) : ℕ := if i = j then 0 else if i.val + j.val = 1 then 1 else 2

def u3 : FinMetric (Fin 3) where
  d := u3D
  self := by decide
  symm := by decide
  tri := by decide

/-- A distortion-2 HST embedding of the three-point line exists. -/
def lineHST : HSTEmbed line3 2 where
  U := u3
  ultra := by unfold IsUltra; decide
  dom := by decide
  expand := by decide

/-- …and no smaller distortion works: every dominating ultrametric embedding of the line has
`D ≥ 2` (`u(0,2) ≥ d(0,2) = 2` but `u(0,2) ≤ max(u(0,1), u(1,2)) ≤ D`). -/
theorem line_hst_lower {D : ℕ} (E : HSTEmbed line3 D) : 2 ≤ D := by
  have h02 := E.dom 0 2
  have hu := E.ultra 0 1 2
  have h01 := E.expand 0 1
  have h12 := E.expand 1 2
  have e1 : line3.d 0 2 = 2 := by decide
  have e2 : line3.d 0 1 = 1 := by decide
  have e3 : line3.d 1 2 = 1 := by decide
  rw [e1] at h02
  rw [e2] at h01
  rw [e3] at h12
  have hm : max (E.U.d 0 1) (E.U.d 1 2) ≤ D * 1 := max_le h01 h12
  have := h02.trans (hu.trans hm)
  omega

/-! ### Realizability witness: a non-degenerate instance satisfying every hypothesis -/

/-- Five points at positions `0, 1, 2, 4, 5` on a line. -/
def pos5 (i : Fin 5) : ℕ := if i.val ≤ 2 then i.val else i.val + 1

def line5D (i j : Fin 5) : ℕ := (pos5 i - pos5 j) + (pos5 j - pos5 i)

def line5 : FinMetric (Fin 5) where
  d := line5D
  self := by decide
  symm := by decide
  tri := by decide

def side (i : Fin 5) : ℕ := if i.val ≤ 2 then 0 else 1

/-- Ultrametric: cluster `{0,1,2}` (with `u(0,1) = 1`, else 2), cluster `{3,4}` at 1, and 6
across clusters. -/
def u5D (i j : Fin 5) : ℕ :=
  if i = j then 0
  else if side i ≠ side j then 6
  else if i.val + j.val = 1 then 1
  else if 3 ≤ i.val then 1
  else 2

def u5 : FinMetric (Fin 5) where
  d := u5D
  self := by decide
  symm := by decide
  tri := by decide

/-- A distortion-3 HST embedding of the five-point line. -/
def line5HST : HSTEmbed line5 3 where
  U := u5
  ultra := by unfold IsUltra; decide
  dom := by decide
  expand := by decide

theorem line5_numClasses : numClasses u5 (3 * 1) = 2 := by
  obtain ⟨hc, hp⟩ := ultra_exact line5HST.ultra (3 * 1)
  have hcov : IsCover u5 (3 * 1) {0, 3} := by decide
  have hpack : IsPacking u5 (3 * 1) {0, 3} := by decide
  have h1 := coverNum_le hcov
  have h2 := le_packNum hpack
  change numClasses u5 (3 * 1) = 2
  have hc' : coverNum u5 (3 * 1) = numClasses u5 (3 * 1) := hc
  have hp' : packNum u5 (3 * 1) = numClasses u5 (3 * 1) := hp
  have e : ({0, 3} : Finset (Fin 5)).card = 2 := by decide
  omega

/-- **Realizability witness (non-vacuity).** On five points of a line with `ε = 1`:
* the scale-`ε` relation is not transitive (no exact quotient at scale `ε`);
* a distortion-3 HST embedding exists (`line5HST`, all hypotheses discharged by `decide`);
* its quotient at scale `3·ε` has exactly 2 cells, and it sits strictly inside the
  general-metric sandwich: `N_d(3) ≤ 1 < 2 < 3 ≤ P_d(1)`;
* two different arrival orders of a stream consolidate identically. -/
theorem hst_realizability_witness :
    (¬ ∀ x y z : Fin 5, line5.d x y ≤ 1 → line5.d y z ≤ 1 → line5.d x z ≤ 1) ∧
      numClasses line5HST.U (3 * 1) = 2 ∧
      coverNum line5 (3 * 1) ≤ 1 ∧ 3 ≤ packNum line5 1 ∧
      coverNum line5 (3 * 1) < numClasses line5HST.U (3 * 1) ∧
      numClasses line5HST.U (3 * 1) < packNum line5 1 ∧
      consolidate line5HST 1 [0, 4, 1, 3] = consolidate line5HST 1 [3, 1, 4, 0] := by
  have hcov : coverNum line5 (3 * 1) ≤ 1 := by
    have h := coverNum_le (M := line5) (ε := 3 * 1) (C := {2}) (by decide)
    simpa using h
  have hpack : 3 ≤ packNum line5 1 := by
    have h := le_packNum (M := line5) (r := 1) (P := {0, 2, 3}) (by decide)
    simpa using h
  have hcl : numClasses line5HST.U (3 * 1) = 2 := line5_numClasses
  refine ⟨?_, hcl, hcov, hpack, ?_, ?_, ?_⟩
  · intro h
    exact absurd (h 0 1 2 (by decide) (by decide)) (by decide)
  · omega
  · omega
  · exact hst_consolidate_perm line5HST 1 (by decide)

/-! ## Axiom audit -/

#print axioms metric_pack_cover_sandwich
#print axioms general_set_lower
#print axioms general_set_upper
#print axioms hyper_sandwich
#print axioms tensor_exact
#print axioms ultra_tensorize
#print axioms line_gap_countermodel
#print axioms line_no_scale_partition
#print axioms line_hyper_gap
#print axioms c4_lower_strict
#print axioms c4_non_tensor
#print axioms c4_no_witness_pair
#print axioms paired_tensor
#print axioms hst_quotient_exact
#print axioms hst_sandwich
#print axioms hst_merge_sound
#print axioms hst_consolidate_perm
#print axioms hst_consolidate_certified
#print axioms line_hst_lower
#print axioms hst_realizability_witness

end V5M19
