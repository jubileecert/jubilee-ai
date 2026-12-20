/-
  V9-M31 (Claude 16/21) · Stage-2 Formal Verification Miner 31/42 · Domain F6
  Per-Row symL1 Fault Containment, Exact Uniform Quota Minimax (cap / K)
  & Zero-Pad Mixed-Rank Pointer-Table SGMV.

  Fuses Stage-1 barriers Claude F6-B1 / F6-B2 (V9-C06) and Track-B F6-B02 / F6-B08 (V9-A06)
  into one self-contained module.

  Backend: pure `Init` (no Mathlib, no Std), Lean 4.36.0, `-DwarningAsError=true`.
  0 proof holes, 0 custom axioms, no kernel-bypassing evaluation, no foreign implementations.
  The `#print axioms` block at the end of the file lists the kernel axioms each headline
  result reaches.

  Map:
    Part A  Row model of the exact-Z int64 accumulator (`rowL1`, `rowSum`, `slicedRow`).
    Part B  B02 / B1 obstruction: one scalar `overflow_ptr` aborts every honest row
            (`global_syml1_collateral_dos`, `global_collateral_general`) and the exact
            characterisation `naive_eq_sliced_iff`.
    Part C  B02 / B1 fix: per-row `row_ovf[B]` containment (`per_row_syml1_fault_containment`,
            `per_row_b1_eq_bn`, `honest_never_collateral`, `per_row_syml1_perm_invariant`,
            `accumulator_in_range`, `served_row_in_range`, `excise_row_hot_eq_cold`).
    Part D  Enrollment caps: per-skill / per-tenant quota (`enrollment_quota_overflow_free`,
            sharp `enrollment_quota_iff`) and ellipsoid outer radius
            (`enrollment_radius_cap_sound`, `radius_cap_upper_eq_lower`,
            obstruction `uncapped_radius_unbounded`).
    Part E  B2: shared-pool acceptance (`greedy_breaks_order_invariance`); enrollment slices
            (`slice_safe_cap`, `mem_sliceAccept`, `slice_honest_accepted`, `slice_aggregate_perm`);
            exact uniform quota minimax (`reservation_necessary`, `uniform_slice_rule_safe`,
            `uniform_quota_tight`, `uniform_quota_upper_eq_lower`).
    Part F  B08: fixed-order (Split-K = 1) zero-pad and rank-mask exactness
            (`fixed_order_zero_pad_exact`, `zero_pad_rank_dot_exact`,
            `masked_rank_kernel_exact`), packed-cache obstruction
            (`distinct_keys_zero_hits`) and pointer-table gather (`ptr_table_gather_exact`).
    Part G  Concrete realizability witnesses (at least 2 per main fix theorem).

  Scope (Proverbs 30): every statement is over exact integers (`Int` / `Nat`): the int64
  exact-Z accumulator domain and fixed-point enrollment parameters. Real-valued ellipsoid
  parameters, IEEE-754 tree reductions, Triton kernels and multi-GPU timing are NOT modelled
  here; `fixed_order_zero_pad_exact` states its floating-point side condition as an explicit
  hypothesis, discharged empirically by `verify.py`. Live multi-GPU behaviour is
  [UNMEASURED - ABSTAIN].
-/
set_option autoImplicit false

namespace V9M31

/-! ## Part A. Row model of the exact-Z int64 accumulator -/

/-- Hereditary symmetric L1 of one row's quantised skill contributions `Σ |Δz|`. -/
def rowL1 : List Int → Nat
  | [] => 0
  | x :: xs => x.natAbs + rowL1 xs

/-- Exact (Abelian) integer sum of one row's contributions. -/
def rowSum : List Int → Int
  | [] => 0
  | x :: xs => x + rowSum xs

/-- Row-local overflow predicate against the int64 budget `M` (engine: `2^62 - 1`). -/
def rowOverflow (M : Nat) (xs : List Int) : Bool := decide (M < rowL1 xs)

/-- Per-row fail-closed output: `none` (ABSTAIN_OVERFLOW) only on an overflowing row. -/
def slicedRow (M : Nat) (xs : List Int) : Option Int :=
  if rowOverflow M xs = true then none else some (rowSum xs)

/-- Row `b` of a batch (an out-of-range index reads the empty row). -/
def rowAt : List (List Int) → Nat → List Int
  | [], _ => []
  | r :: _, 0 => r
  | _ :: rs, n + 1 => rowAt rs n

/-- The shipped scalar `overflow_ptr : [1]`: set if ANY row overflows. -/
def anyOverflow (M : Nat) : List (List Int) → Bool
  | [] => false
  | r :: rs => rowOverflow M r || anyOverflow M rs

/-- Naive drop-in (shipped `sgmv_exact_z_triton.py` / `exact_sum_compose_frame_coords`):
the batch-global flag aborts every row. -/
def naiveBatchOut (M : Nat) (batch : List (List Int)) (b : Nat) : Option Int :=
  if anyOverflow M batch = true then none else some (rowSum (rowAt batch b))

/-- Fix: per-row `row_ovf[B]`; row `b` reads only its own guard. -/
def slicedBatchOut (M : Nat) (batch : List (List Int)) (b : Nat) : Option Int :=
  slicedRow M (rowAt batch b)

theorem rowAt_append_length (pre post : List (List Int)) (r : List Int) :
    rowAt (pre ++ r :: post) pre.length = r := by
  induction pre with
  | nil => rfl
  | cons p ps ih =>
    show rowAt (p :: (ps ++ r :: post)) (ps.length + 1) = r
    exact ih

theorem anyOverflow_of_mem (M : Nat) (batch : List (List Int)) (r : List Int)
    (hr : r ∈ batch) (ho : rowOverflow M r = true) : anyOverflow M batch = true := by
  induction batch with
  | nil => cases hr
  | cons x xs ih =>
    rcases List.mem_cons.mp hr with h | h
    · subst h; simp [anyOverflow, ho]
    · simp [anyOverflow, ih h]

theorem anyOverflow_eq_false_iff (M : Nat) (batch : List (List Int)) :
    anyOverflow M batch = false ↔ ∀ r ∈ batch, rowOverflow M r = false := by
  induction batch with
  | nil => simp [anyOverflow]
  | cons x xs ih => simp [anyOverflow, ih]

/-! ## Part B. Obstruction (F6-B02 / F6-B1): batch-global overflow flag = collateral DoS -/

/-- **Countermodel.** Honest row `[10, -3]` is served (`some 7`) in a clean batch, but one
co-batched row `[200]` over the budget `M = 100` makes the scalar flag abort BOTH rows;
the per-row guard serves row 0 and abstains only on row 1. -/
theorem global_syml1_collateral_dos :
    naiveBatchOut 100 [[10, -3], [1, 2]] 0 = some 7 ∧
    naiveBatchOut 100 [[10, -3], [200]] 0 = none ∧
    naiveBatchOut 100 [[10, -3], [200]] 1 = none ∧
    slicedBatchOut 100 [[10, -3], [200]] 0 = some 7 ∧
    slicedBatchOut 100 [[10, -3], [200]] 1 = none := by decide

/-- **Obstruction, general form.** If any row of the batch overflows, the shipped scalar
flag returns ABSTAIN for EVERY row index, honest or not. -/
theorem global_collateral_general (M : Nat) (batch : List (List Int)) (r : List Int)
    (hr : r ∈ batch) (ho : rowOverflow M r = true) (b : Nat) :
    naiveBatchOut M batch b = none := by
  simp [naiveBatchOut, anyOverflow_of_mem M batch r hr ho]

/-- **Exact characterisation.** For an honest row, the shipped guard agrees with the
per-row guard iff no row of the whole batch overflows: the collateral loss is exactly
the event "some co-tenant overflows". -/
theorem naive_eq_sliced_iff (M : Nat) (batch : List (List Int)) (b : Nat)
    (hb : rowOverflow M (rowAt batch b) = false) :
    naiveBatchOut M batch b = slicedBatchOut M batch b ↔ anyOverflow M batch = false := by
  cases h : anyOverflow M batch <;> simp [naiveBatchOut, slicedBatchOut, slicedRow, h, hb]

/-! ## Part C. Fix (F6-B02 / F6-B1): per-row `row_ovf[B]` fault containment -/

/-- **Per-row fault containment.** Row `b`'s output depends only on row `b`: any change to
any other rows (including making them overflow or non-finite) leaves it unchanged. -/
theorem per_row_syml1_fault_containment (M : Nat) (batch1 batch2 : List (List Int)) (b : Nat)
    (heq : rowAt batch1 b = rowAt batch2 b) :
    slicedBatchOut M batch1 b = slicedBatchOut M batch2 b := by
  simp [slicedBatchOut, heq]

/-- `B = 1 == B = n`: a row placed anywhere in any batch gets its standalone output. -/
theorem per_row_b1_eq_bn (M : Nat) (pre post : List (List Int)) (r : List Int) :
    slicedBatchOut M (pre ++ r :: post) pre.length = slicedBatchOut M [r] 0 := by
  simp only [slicedBatchOut, rowAt_append_length]
  rfl

/-- **Honest rows are never collateral.** An in-budget row is served its exact sum inside
any batch, whatever its co-tenants send. -/
theorem honest_never_collateral (M : Nat) (pre post : List (List Int)) (r : List Int)
    (hr : rowOverflow M r = false) :
    slicedBatchOut M (pre ++ r :: post) pre.length = some (rowSum r) := by
  simp [slicedBatchOut, rowAt_append_length, slicedRow, hr]

/-- SAFETY dominance: an overflowing row fails closed. -/
theorem overflow_row_abstains (M : Nat) (r : List Int) (h : rowOverflow M r = true) :
    slicedRow M r = none := by
  simp [slicedRow, h]

theorem rowL1_append (p s : List Int) : rowL1 (p ++ s) = rowL1 p + rowL1 s := by
  induction p with
  | nil => simp [rowL1]
  | cons x xs ih => simp only [List.cons_append, rowL1, ih]; omega

theorem rowSum_natAbs_le (xs : List Int) : (rowSum xs).natAbs ≤ rowL1 xs := by
  induction xs with
  | nil => simp [rowSum, rowL1]
  | cons x xs ih =>
    have h := Int.natAbs_add_le x (rowSum xs)
    simp only [rowSum, rowL1]
    omega

theorem rowL1_perm {xs ys : List Int} (h : xs.Perm ys) : rowL1 xs = rowL1 ys := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [rowL1, ih]
  | swap x y l => simp only [rowL1]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

theorem rowSum_perm {xs ys : List Int} (h : xs.Perm ys) : rowSum xs = rowSum ys := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [rowSum, ih]
  | swap x y l => simp only [rowSum]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

/-- **`k!` invariance** of the per-row guard and of the exact sum under any reordering of
the row's skills. -/
theorem per_row_syml1_perm_invariant (M : Nat) {xs ys : List Int} (h : xs.Perm ys) :
    rowL1 xs = rowL1 ys ∧ rowSum xs = rowSum ys ∧ slicedRow M xs = slicedRow M ys := by
  have h1 := rowL1_perm h
  have h2 := rowSum_perm h
  refine ⟨h1, h2, ?_⟩
  simp [slicedRow, rowOverflow, h1, h2]

/-- **Hereditary accumulator range.** If a row passes its guard, then for EVERY arrival
order of its skills, EVERY intermediate accumulator state stays within the budget `M`:
no int64 wrap can happen mid-accumulation in any of the `k!` orders. -/
theorem accumulator_in_range (M : Nat) {xs ys p s : List Int}
    (hok : rowOverflow M xs = false) (hperm : xs.Perm ys) (hsplit : ys = p ++ s) :
    (rowSum p).natAbs ≤ M := by
  have hL : rowL1 xs ≤ M := by
    simp only [rowOverflow, decide_eq_false_iff_not] at hok
    omega
  have h1 : rowL1 ys = rowL1 p + rowL1 s := by rw [hsplit, rowL1_append]
  have h2 := rowL1_perm hperm
  have h3 := rowSum_natAbs_le p
  omega

/-- SAFETY: every value the per-row kernel serves is within the budget. -/
theorem served_row_in_range (M : Nat) (r : List Int) (v : Int) (h : slicedRow M r = some v) :
    v.natAbs ≤ M := by
  unfold slicedRow at h
  cases ho : rowOverflow M r with
  | true => simp [ho] at h
  | false =>
    have hv : rowSum r = v := by simpa [ho] using h
    have hL : rowL1 r ≤ M := by
      simp only [rowOverflow, decide_eq_false_iff_not] at ho
      omega
    have := rowSum_natAbs_le r
    rw [hv] at this
    omega

/-- **Hot == Cold under excision of the offending row.** The per-row outputs of a hot batch
that still contains the bad row are the cold outputs of the batch without it, with one
extra (abstained) entry in the bad row's slot: `DelSHA == 0` on every honest row. -/
theorem excise_row_hot_eq_cold (M : Nat) (pre post : List (List Int)) (bad : List Int) :
    (pre ++ bad :: post).map (slicedRow M) =
      pre.map (slicedRow M) ++ slicedRow M bad :: post.map (slicedRow M) ∧
    (pre ++ post).map (slicedRow M) = pre.map (slicedRow M) ++ post.map (slicedRow M) := by
  simp [List.map_append]

/-! ## Part D. Enrollment caps: per-skill / per-tenant quota and ellipsoid outer radius -/

theorem rowL1_le_mul (Mskill : Nat) (xs : List Int) (hb : ∀ x ∈ xs, x.natAbs ≤ Mskill) :
    rowL1 xs ≤ xs.length * Mskill := by
  induction xs with
  | nil => simp [rowL1]
  | cons a tl ih =>
    have ha : a.natAbs ≤ Mskill := hb a (by simp)
    have htl : rowL1 tl ≤ tl.length * Mskill :=
      ih (fun x hx => hb x (by simp [hx]))
    simp only [rowL1, List.length_cons, Nat.add_mul, Nat.one_mul]
    omega

/-- **Static overflow freedom.** If every enrolled skill obeys `|Δz| ≤ Mskill`, a tenant row
activates at most `Q` skills, and `Q * Mskill ≤ M`, the row never trips its guard. -/
theorem enrollment_quota_overflow_free (M Q Mskill : Nat) (xs : List Int)
    (hb : ∀ x ∈ xs, x.natAbs ≤ Mskill) (hq : xs.length ≤ Q) (hcap : Q * Mskill ≤ M) :
    rowOverflow M xs = false := by
  have h1 := rowL1_le_mul Mskill xs hb
  have h2 : xs.length * Mskill ≤ Q * Mskill := Nat.mul_le_mul_right Mskill hq
  simp only [rowOverflow, decide_eq_false_iff_not]
  omega

theorem rowL1_replicate (n : Nat) (c : Int) : rowL1 (List.replicate n c) = n * c.natAbs := by
  induction n with
  | zero => simp [rowL1]
  | succ n ih => simp only [List.replicate_succ, rowL1, ih, Nat.add_mul, Nat.one_mul]; omega

/-- **Sharpness (Upper == Lower).** The static quota rule is overflow-free for every
compliant row iff `Q * Mskill ≤ M`; otherwise the row of `Q` maximal skills overflows. -/
theorem enrollment_quota_iff (M Q Mskill : Nat) :
    (∀ xs : List Int, (∀ x ∈ xs, x.natAbs ≤ Mskill) → xs.length ≤ Q →
        rowOverflow M xs = false) ↔ Q * Mskill ≤ M := by
  constructor
  · intro h
    have hx := h (List.replicate Q (Mskill : Int))
      (fun x hx => by
        rw [List.eq_of_mem_replicate hx]
        simp)
      (by simp)
    simp [rowOverflow, rowL1_replicate] at hx
    omega
  · intro hcap xs hb hq
    exact enrollment_quota_overflow_free M Q Mskill xs hb hq hcap

/-- Compact-ellipsoid outer squared radius `T * R² + τ * max 1 T` on the fixed-point grid. -/
def outerRad (T R2 τ : Nat) : Nat := T * R2 + τ * max 1 T

/-- **Radius cap soundness.** Enrollment ceilings `T ≤ Tmax`, `R² ≤ R2max`, `τ ≤ τmax`
cap the outer radius of every accepted profile. -/
theorem enrollment_radius_cap_sound {T Tmax R2 R2max τ τmax : Nat}
    (hT : T ≤ Tmax) (hR : R2 ≤ R2max) (hτ : τ ≤ τmax) :
    outerRad T R2 τ ≤ outerRad Tmax R2max τmax := by
  unfold outerRad
  have hmax : max 1 T ≤ max 1 Tmax :=
    Nat.max_le.2 ⟨Nat.le_max_left 1 Tmax, Nat.le_trans hT (Nat.le_max_right 1 Tmax)⟩
  exact Nat.add_le_add (Nat.mul_le_mul hT hR) (Nat.mul_le_mul hτ hmax)

/-- **Upper == Lower.** `outerRad Tmax R2max τmax` is exactly the largest outer radius any
admissible profile can reach: a bound `C` holds for all of them iff it holds there. -/
theorem radius_cap_upper_eq_lower (Tmax R2max τmax C : Nat) :
    (∀ T R2 τ, T ≤ Tmax → R2 ≤ R2max → τ ≤ τmax → outerRad T R2 τ ≤ C) ↔
      outerRad Tmax R2max τmax ≤ C := by
  constructor
  · intro h; exact h Tmax R2max τmax (Nat.le_refl _) (Nat.le_refl _) (Nat.le_refl _)
  · intro h T R2 τ hT hR hτ; exact Nat.le_trans (enrollment_radius_cap_sound hT hR hτ) h

/-- **Obstruction (uncapped enrollment).** Without ceilings, a single profile can exceed
any outer-radius bound `C` (the "vacuum" ellipsoid that swallows every query). -/
theorem uncapped_radius_unbounded (C : Nat) : ∃ T R2 τ, 0 < τ ∧ C < outerRad T R2 τ := by
  refine ⟨C + 1, 1, 1, by decide, ?_⟩
  unfold outerRad
  have := Nat.le_max_right 1 (C + 1)
  rw [Nat.mul_one, Nat.one_mul]
  omega

/-! ## Part E. Quota pooling (F6-B2): greedy break, enrollment slices, exact `cap / K` -/

/-- B2: first-come shared-pool acceptance. Packets are `(tenant, magnitude)`. -/
def greedyAux (cap : Nat) : Nat → List (Nat × Nat) → List Nat
  | _, [] => []
  | used, (t, m) :: rest =>
    if used + m ≤ cap then t :: greedyAux cap (used + m) rest else greedyAux cap used rest

def greedy (cap : Nat) (ps : List (Nat × Nat)) : List Nat := greedyAux cap 0 ps

/-- **Countermodel B2.** Same two honest packets, two arrival orders, different tenant
served: dynamic pooling breaks `k!` enrollment-order invariance. -/
theorem greedy_breaks_order_invariance :
    greedy 10 [(0, 6), (1, 6)] = [0] ∧ greedy 10 [(1, 6), (0, 6)] = [1] := by decide

/-- One tenant packet: id, enrollment-time quota (slice), carried magnitude. -/
structure Pkt where
  tenant : Nat
  quota : Nat
  mag : Nat
deriving DecidableEq, Repr

def magSum : List Pkt → Nat
  | [] => 0
  | p :: ps => p.mag + magSum ps

def quotaSum : List Pkt → Nat
  | [] => 0
  | p :: ps => p.quota + quotaSum ps

/-- Fix: each packet is checked only against its own enrollment-time slice. -/
def sliceAccept : List Pkt → List Pkt
  | [] => []
  | p :: ps => if p.mag ≤ p.quota then p :: sliceAccept ps else sliceAccept ps

theorem slice_safe (ps : List Pkt) : magSum (sliceAccept ps) ≤ quotaSum ps := by
  induction ps with
  | nil => simp [sliceAccept, magSum, quotaSum]
  | cons p ps ih =>
    by_cases h : p.mag ≤ p.quota
    · rw [sliceAccept, ite_eq_left h]
      simp only [magSum, quotaSum]
      omega
    · rw [sliceAccept, ite_eq_right h]
      simp only [quotaSum]
      omega

/-- Overflow safety at the shared cap whenever the enrolled slices fit the cap. -/
theorem slice_safe_cap (ps : List Pkt) (cap : Nat) (h : quotaSum ps ≤ cap) :
    magSum (sliceAccept ps) ≤ cap :=
  Nat.le_trans (slice_safe ps) h

theorem mem_sliceAccept (ps : List Pkt) (q : Pkt) :
    q ∈ sliceAccept ps ↔ q ∈ ps ∧ q.mag ≤ q.quota := by
  induction ps with
  | nil => simp [sliceAccept]
  | cons p ps ih =>
    by_cases h : p.mag ≤ p.quota
    · rw [sliceAccept, ite_eq_left h, List.mem_cons, List.mem_cons, ih]
      constructor
      · intro hq
        rcases hq with hq | ⟨hq1, hq2⟩
        · subst hq; exact ⟨Or.inl rfl, h⟩
        · exact ⟨Or.inr hq1, hq2⟩
      · intro hq
        rcases hq with ⟨hq1, hq2⟩
        rcases hq1 with hq1 | hq1
        · exact Or.inl hq1
        · exact Or.inr ⟨hq1, hq2⟩
    · rw [sliceAccept, ite_eq_right h, List.mem_cons, ih]
      constructor
      · intro hq
        exact ⟨Or.inr hq.1, hq.2⟩
      · intro hq
        rcases hq with ⟨hq1, hq2⟩
        rcases hq1 with hq1 | hq1
        · subst hq1; exact absurd hq2 h
        · exact ⟨hq1, hq2⟩

/-- Data-plane non-interference: an in-slice packet is accepted inside any batch. -/
theorem slice_honest_accepted (others₁ others₂ : List Pkt) (p : Pkt)
    (hp : p.mag ≤ p.quota) : p ∈ sliceAccept (others₁ ++ p :: others₂) :=
  (mem_sliceAccept _ p).2 ⟨by simp, hp⟩

/-- An oversized packet rejects only itself. -/
theorem oversized_rejects_only_itself (ps : List Pkt) (p : Pkt)
    (hp : ¬ p.mag ≤ p.quota) : p ∉ sliceAccept ps := fun hm =>
  hp ((mem_sliceAccept ps p).1 hm).2

theorem slice_perm {ps ps' : List Pkt} (h : ps.Perm ps') :
    (sliceAccept ps).Perm (sliceAccept ps') := by
  induction h with
  | nil => exact List.Perm.nil
  | cons x _ ih =>
    by_cases hx : x.mag ≤ x.quota
    · rw [sliceAccept, ite_eq_left hx, sliceAccept, ite_eq_left hx]; exact ih.cons x
    · rw [sliceAccept, ite_eq_right hx, sliceAccept, ite_eq_right hx]; exact ih
  | swap x y l =>
    by_cases hx : x.mag ≤ x.quota <;> by_cases hy : y.mag ≤ y.quota
    · rw [sliceAccept, ite_eq_left hy, sliceAccept, ite_eq_left hx, sliceAccept, ite_eq_left hx,
        sliceAccept, ite_eq_left hy]
      exact List.Perm.swap x y _
    · rw [sliceAccept, ite_eq_right hy, sliceAccept, ite_eq_left hx, sliceAccept, ite_eq_left hx,
        sliceAccept, ite_eq_right hy]
    · rw [sliceAccept, ite_eq_left hy, sliceAccept, ite_eq_right hx, sliceAccept, ite_eq_right hx,
        sliceAccept, ite_eq_left hy]
    · rw [sliceAccept, ite_eq_right hy, sliceAccept, ite_eq_right hx, sliceAccept, ite_eq_right hx,
        sliceAccept, ite_eq_right hy]
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

theorem magSum_perm {ps ps' : List Pkt} (h : ps.Perm ps') : magSum ps = magSum ps' := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [magSum, ih]
  | swap x y l => simp only [magSum]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

/-- `k!` invariance of the accepted aggregate under any arrival order. -/
theorem slice_aggregate_perm {ps ps' : List Pkt} (h : ps.Perm ps') :
    magSum (sliceAccept ps) = magSum (sliceAccept ps') :=
  magSum_perm (slice_perm h)

def sumUpTo : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => sumUpTo n f + f n

theorem sumUpTo_congr (n : Nat) (f g : Nat → Nat) (h : ∀ i, i < n → f i = g i) :
    sumUpTo n f = sumUpTo n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumUpTo]
    rw [ih (fun i hi => h i (by omega)), h n (by omega)]

theorem sumUpTo_const (n q : Nat) : sumUpTo n (fun _ => q) = n * q := by
  induction n with
  | zero => simp [sumUpTo]
  | succ n ih => rw [sumUpTo, ih, Nat.add_mul, Nat.one_mul]

theorem sumUpTo_le (n q : Nat) (f : Nat → Nat) (h : ∀ i, i < n → f i ≤ q) :
    sumUpTo n f ≤ n * q := by
  induction n with
  | zero => simp [sumUpTo]
  | succ n ih =>
    have h1 := ih (fun i hi => h i (by omega))
    have h2 := h n (by omega)
    rw [sumUpTo, Nat.add_mul, Nat.one_mul]
    omega

/-- **Lower bound (necessity of reservation).** Any non-interfering rule (tenant `i`'s
verdict depends only on `i` and its own magnitude) that is overflow-safe on EVERY batch
must have its individually accepted magnitudes sum to at most the cap. -/
theorem reservation_necessary (acc : Nat → Nat → Bool) (m : Nat → Nat) (K cap : Nat)
    (hacc : ∀ i, i < K → acc i (m i) = true)
    (hsafe : ∀ batch : Nat → Nat,
      sumUpTo K (fun i => if acc i (batch i) = true then batch i else 0) ≤ cap) :
    sumUpTo K m ≤ cap := by
  have h := hsafe m
  rwa [sumUpTo_congr K _ m (fun i hi => by simp [hacc i hi])] at h

theorem uniform_quota_exact (K cap q : Nat) (hK : 0 < K) : K * q ≤ cap ↔ q ≤ cap / K := by
  rw [Nat.le_div_iff_mul_le hK, Nat.mul_comm]

/-- **Upper bound (achievability).** The uniform slice rule `accept iff m ≤ cap / K` is
overflow-safe on every batch of `K` tenants. -/
theorem uniform_slice_rule_safe (K cap : Nat) (batch : Nat → Nat) :
    sumUpTo K (fun i => if decide (batch i ≤ cap / K) = true then batch i else 0) ≤ cap := by
  have h1 : sumUpTo K (fun i => if decide (batch i ≤ cap / K) = true then batch i else 0)
      ≤ K * (cap / K) := by
    apply sumUpTo_le
    intro i _
    by_cases hb : batch i ≤ cap / K <;> simp [hb]
  exact Nat.le_trans h1 (Nat.mul_div_le cap K)

/-- **Tightness.** One more unit than `cap / K` per tenant overflows the cap at `K` tenants. -/
theorem uniform_quota_tight (K cap : Nat) (hK : 0 < K) : cap < K * (cap / K + 1) := by
  have h1 := Nat.div_add_mod cap K
  have h2 := Nat.mod_lt cap hK
  rw [Nat.mul_add, Nat.mul_one]
  omega

/-- **Exact uniform quota minimax (Upper == Lower).** For `K > 0` tenants: any uniform slice
`q` that some non-interfering overflow-safe rule accepts satisfies `q ≤ cap / K`, the value
`cap / K` is achieved (`K * (cap / K) ≤ cap`), and `cap / K + 1` is not. -/
theorem uniform_quota_upper_eq_lower (K cap : Nat) (hK : 0 < K)
    (acc : Nat → Nat → Bool) (q : Nat)
    (hacc : ∀ i, i < K → acc i q = true)
    (hsafe : ∀ batch : Nat → Nat,
      sumUpTo K (fun i => if acc i (batch i) = true then batch i else 0) ≤ cap) :
    q ≤ cap / K ∧ K * (cap / K) ≤ cap ∧ cap < K * (cap / K + 1) := by
  refine ⟨?_, Nat.mul_div_le cap K, uniform_quota_tight K cap hK⟩
  have h := reservation_necessary acc (fun _ => q) K cap hacc hsafe
  rw [sumUpTo_const] at h
  exact (uniform_quota_exact K cap q hK).1 h

/-! ## Part F. Mixed-rank SGMV (F6-B08): zero-pad / rank-mask exactness, cache obstruction -/

/-- Fixed-order (Split-K = 1) two-list fold: one lane after another, left to right.
`step` is an arbitrary accumulator update, e.g. IEEE `fma`-free `s + a * b`. -/
def fold2 {σ α : Type} (step : σ → α → α → σ) : σ → List α → List α → σ
  | s, a :: as, b :: bs => fold2 step (step s a b) as bs
  | s, [], _ => s
  | s, _ :: _, [] => s

theorem fold2_append {σ α : Type} (step : σ → α → α → σ) (a b p q : List α) (s : σ)
    (h : a.length = b.length) :
    fold2 step s (a ++ p) (b ++ q) = fold2 step (fold2 step s a b) p q := by
  induction a generalizing s b with
  | nil =>
    cases b with
    | nil => rfl
    | cons y ys => exact absurd h.symm (Nat.succ_ne_zero _)
  | cons x xs ih =>
    cases b with
    | nil => exact absurd h (Nat.succ_ne_zero _)
    | cons y ys =>
      simp only [List.length_cons] at h
      show fold2 step (step s x y) (xs ++ p) (ys ++ q) =
        fold2 step (fold2 step (step s x y) xs ys) p q
      exact ih ys (step s x y) (Nat.add_right_cancel h)

theorem fold2_zero_tail {σ α : Type} (step : σ → α → α → σ) (t : σ) (z : α)
    (hz : ∀ x, step t x z = t) (n : Nat) (p : List α) :
    fold2 step t p (List.replicate n z) = t := by
  induction n generalizing p with
  | zero => cases p <;> rfl
  | succ n ih =>
    cases p with
    | nil => rfl
    | cons x xs =>
      show fold2 step (step t x z) xs (List.replicate n z) = t
      rw [hz x]
      exact ih xs

/-- **Fixed-order zero-pad exactness (any arithmetic).** Padding the weight side of a
rank-`r` reduction with `n` zero lanes (bucket `R_cap = r + n`) and running the SAME
fixed-order loop leaves the result unchanged, provided adding a zero-weight lane is the
identity on the final unpadded accumulator (`hz`). Over `ℤ` this is unconditional
(`zero_pad_rank_dot_exact`); in IEEE-754 RNE it holds whenever that accumulator is not
`-0.0` and the products are finite, which `verify.py` checks per lane. -/
theorem fixed_order_zero_pad_exact {σ α : Type} (step : σ → α → α → σ) (s : σ) (z : α)
    (a b p : List α) (n : Nat) (hab : a.length = b.length)
    (hz : ∀ x, step (fold2 step s a b) x z = fold2 step s a b) :
    fold2 step s (a ++ p) (b ++ List.replicate n z) = fold2 step s a b := by
  rw [fold2_append step a b p (List.replicate n z) s hab]
  exact fold2_zero_tail step _ z hz n p

/-- Exact-Z integer dot product in fixed lane order. -/
def dotZ (a b : List Int) : Int := fold2 (fun s x y => s + x * y) 0 a b

/-- **Zero-pad rank bucketing is exact on the int64 exact-Z path.** -/
theorem zero_pad_rank_dot_exact (a b : List Int) (n : Nat) (hab : a.length = b.length) :
    dotZ (a ++ List.replicate n 0) (b ++ List.replicate n 0) = dotZ a b := by
  unfold dotZ
  exact fixed_order_zero_pad_exact _ 0 0 a b _ n hab (fun x => by simp only [Int.mul_zero, Int.add_zero])

theorem take_length_append' {α : Type} (a p : List α) : (a ++ p).take a.length = a := by
  induction a with
  | nil => simp
  | cons x xs ih => simp [ih]

/-- **Rank-mask exactness (no side condition).** A pointer-table kernel that stores each
pair's real rank `r` and masks lanes `≥ r` (the Triton `R_REAL` mask, made per pair)
computes exactly the unpadded fixed-order result, for ANY accumulator arithmetic,
including IEEE `-0.0` corner cases and arbitrary padding contents. -/
theorem masked_rank_kernel_exact {σ α : Type} (step : σ → α → α → σ) (s : σ)
    (a b p q : List α) (hab : a.length = b.length) :
    fold2 step s ((a ++ p).take a.length) ((b ++ q).take a.length) = fold2 step s a b := by
  rw [take_length_append', hab, take_length_append']

/-- Abstract key cache: `ins c k` returns the new cache after a miss-or-hit on key `k`.
The only assumption on the policy is that it stores no key it was never given. -/
def hits {κ : Type} [DecidableEq κ] (ins : List κ → κ → List κ) : List κ → List κ → Nat
  | _, [] => 0
  | c, k :: ks => (if k ∈ c then 1 else 0) + hits ins (ins c k) ks

/-- **Obstruction (packed-bank cache thrash).** For ANY cache policy that only stores keys
it was given (LRU with 48 entries included), a request stream of pairwise distinct keys
gets ZERO hits. At `K = 100K`, `B = 64` the `(skill_order, row_skills)` keys of the
shipped packed cache are distinct with overwhelming probability, so the cache never hits
and every decode step pays `torch.stack` plus index H2D copies. -/
theorem distinct_keys_zero_hits {κ : Type} [DecidableEq κ] (ins : List κ → κ → List κ)
    (hins : ∀ c k x, x ∈ ins c k → x = k ∨ x ∈ c) (ks c : List κ)
    (hnd : ks.Nodup) (hfresh : ∀ x ∈ c, x ∉ ks) : hits ins c ks = 0 := by
  induction ks generalizing c with
  | nil => rfl
  | cons k ks ih =>
    obtain ⟨hk, hnd'⟩ := List.nodup_cons.mp hnd
    have hkc : k ∉ c := fun hm => hfresh k hm (by simp)
    have hrest : ∀ x ∈ ins c k, x ∉ ks := by
      intro x hx hxk
      rcases hins c k x hx with h | h
      · subst h; exact hk hxk
      · exact hfresh x h (by simp [hxk])
    show (if k ∈ c then 1 else 0) + hits ins (ins c k) ks = 0
    rw [ite_eq_right hkc, Nat.zero_add]
    exact ih (ins c k) hnd' hrest

/-- **Pointer-table gather is exact.** Indexing resident slots through a pointer table
(`slot (ptr s)`) yields exactly the stacked bank the packed path builds, with no cache. -/
theorem ptr_table_gather_exact {κ β : Type} (slot : Nat → β) (ptr : κ → Nat) (w : κ → β)
    (sids : List κ) (hres : ∀ s ∈ sids, slot (ptr s) = w s) :
    sids.map (fun s => slot (ptr s)) = sids.map w := by
  induction sids with
  | nil => rfl
  | cons s ss ih =>
    simp only [List.map_cons]
    rw [hres s (by simp), ih (fun t ht => hres t (by simp [ht]))]

/-! ## Part G. Concrete realizability witnesses -/

/-- Witness C-1 (containment): attacked vs clean co-tenant; row 0 unchanged, row 1 abstains. -/
theorem witness_containment_1 :
    slicedBatchOut 100 [[12, -5, 8], [1, 2]] 0 = slicedBatchOut 100 [[12, -5, 8], [999]] 0 ∧
    slicedBatchOut 100 [[12, -5, 8], [999]] 0 = some 15 ∧
    slicedBatchOut 100 [[12, -5, 8], [999]] 1 = none ∧
    naiveBatchOut 100 [[12, -5, 8], [999]] 0 = none := by decide

/-- Witness C-2 (containment, B = 4): two attackers (one over by a single unit), two
honest rows served at their standalone values. -/
theorem witness_containment_2 :
    [[40, -60], [101], [-49, 50, -1], [-80, -21]].map (slicedRow 100) =
      [some (-20), none, some 0, none] ∧
    naiveBatchOut 100 [[40, -60], [101], [-49, 50, -1], [-80, -21]] 0 = none ∧
    slicedBatchOut 100 [[40, -60]] 0 = some (-20) := by decide

/-- Witness H-1 (`honest_never_collateral`) instantiated at a 3-row batch. -/
theorem witness_honest_1 :
    slicedBatchOut 100 ([[999]] ++ [7, -2] :: [[-1000, 1000]]) 1 = some 5 :=
  honest_never_collateral 100 [[999]] [[-1000, 1000]] [7, -2] (by decide)

/-- Witness H-2 (`honest_never_collateral`) with the honest row exactly at budget. -/
theorem witness_honest_2 :
    slicedBatchOut 64 ([[65], [0, 65]] ++ [32, -32] :: []) 2 = some 0 :=
  honest_never_collateral 64 [[65], [0, 65]] [] [32, -32] (by decide)

/-- Witness Q-1 (exact uniform minimax) at production scale, int64 cap over K = 100K. -/
theorem witness_uniform_quota_1 :
    9223372036854775807 / 100000 = 92233720368547 ∧
    100000 * 92233720368547 ≤ 9223372036854775807 ∧
    9223372036854775807 < 100000 * (92233720368547 + 1) := by decide

/-- Witness Q-2 (exact uniform minimax) at K = 1M against the engine budget `2^62 - 1`. -/
theorem witness_uniform_quota_2 :
    4611686018427387903 / 1000000 = 4611686018427 ∧
    1000000 * 4611686018427 ≤ 4611686018427387903 ∧
    4611686018427387903 < 1000000 * (4611686018427 + 1) := by decide

/-- Witness Q-3 (small, exhaustive in `verify.py`): cap 100 over K = 8 gives slice 12. -/
theorem witness_uniform_quota_3 :
    100 / 8 = 12 ∧ 8 * 12 ≤ 100 ∧ 100 < 8 * 13 ∧
    greedy 100 [(0, 30), (1, 40), (2, 35)] = [0, 1] ∧
    greedy 100 [(2, 35), (1, 40), (0, 30)] = [2, 1] := by decide

/-- Witness S-1 (enrollment slices): the B1 countermodel batch, now sliced. -/
theorem witness_slice_1 :
    sliceAccept [⟨1, 5, 3⟩, ⟨2, 5, 4⟩, ⟨3, 5, 1000⟩] = [⟨1, 5, 3⟩, ⟨2, 5, 4⟩] ∧
    quotaSum [⟨1, 5, 3⟩, ⟨2, 5, 4⟩, ⟨3, 5, 1000⟩] ≤ 15 ∧
    magSum (sliceAccept [⟨1, 5, 3⟩, ⟨2, 5, 4⟩, ⟨3, 5, 1000⟩]) = 7 := by decide

/-- Witness S-2 (enrollment slices): four tenants, one exactly at quota, one over. -/
theorem witness_slice_2 :
    sliceAccept [⟨1, 25, 25⟩, ⟨2, 25, 0⟩, ⟨3, 25, 26⟩, ⟨4, 25, 7⟩] =
      [⟨1, 25, 25⟩, ⟨2, 25, 0⟩, ⟨4, 25, 7⟩] ∧
    quotaSum [⟨1, 25, 25⟩, ⟨2, 25, 0⟩, ⟨3, 25, 26⟩, ⟨4, 25, 7⟩] = 100 := by decide

/-- Witness E-1 (enrollment quota): `Q = 4`, `Mskill = 25`, `M = 100`. -/
theorem witness_enrollment_quota_1 :
    rowOverflow 100 [20, -25, 10, -15] = false ∧ rowL1 [20, -25, 10, -15] = 70 :=
  ⟨enrollment_quota_overflow_free 100 4 25 [20, -25, 10, -15] (by decide) (by decide)
    (by decide), by decide⟩

/-- Witness E-2 (enrollment quota sharpness): at `Q * Mskill = M` the maximal row sits
exactly on the budget; one more unit of `M`-deficit overflows. -/
theorem witness_enrollment_quota_2 :
    rowOverflow 100 [25, -25, 25, -25] = false ∧ rowOverflow 99 [25, -25, 25, -25] = true :=
  ⟨enrollment_quota_overflow_free 100 4 25 _ (by decide) (by decide) (by decide), by decide⟩

/-- Witness R-1 (radius cap): `T ≤ 4, R² ≤ 2, τ ≤ 1` caps the outer radius at 12. -/
theorem witness_radius_cap_1 :
    outerRad 3 2 1 ≤ outerRad 4 2 1 ∧ outerRad 4 2 1 = 12 :=
  ⟨enrollment_radius_cap_sound (by decide) (by decide) (by decide), by decide⟩

/-- Witness R-2 (radius cap vs vacuum): engine-scale caps `T ≤ 16, R² ≤ 4, τ ≤ 2` give 96;
the uncapped vacuum profile `(10^12, 10^12, 10^12)` gives `2 * 10^24`. -/
theorem witness_radius_cap_2 :
    outerRad 16 4 2 = 96 ∧ outerRad 9 4 1 ≤ outerRad 16 4 2 ∧
    outerRad 1000000000000 1000000000000 1000000000000 = 2000000000000000000000000 :=
  ⟨by decide, enrollment_radius_cap_sound (by decide) (by decide) (by decide), by decide⟩

/-- Witness P-1 (zero pad): rank 2 padded into bucket 4. -/
theorem witness_zero_pad_1 :
    dotZ ([2, 3] ++ List.replicate 2 0) ([1, 3] ++ List.replicate 2 0) = 11 ∧ dotZ [2, 3] [1, 3] = 11 :=
  ⟨by rw [zero_pad_rank_dot_exact [2, 3] [1, 3] 2 rfl]; decide, by decide⟩

/-- Witness P-2 (zero pad): rank 3 with signed exact-Z values padded into bucket 8. -/
theorem witness_zero_pad_2 :
    dotZ ([4096, -7, 12] ++ List.replicate 5 0) ([-3, 2048, 5] ++ List.replicate 5 0) = -26564 :=
  by rw [zero_pad_rank_dot_exact [4096, -7, 12] [-3, 2048, 5] 5 rfl]; decide

/-- Witness M-1 (rank mask): garbage in the padded lanes is masked away exactly, while the
unmasked loop over the same buffers is polluted. -/
theorem witness_masked_1 :
    fold2 (fun (s x y : Int) => s + x * y) 0 ((([2, 3] : List Int) ++ [99, -98]).take 2)
      ((([1, 3] : List Int) ++ [7, 7]).take 2) = 11 ∧
    fold2 (fun (s x y : Int) => s + x * y) 0 (([2, 3] : List Int) ++ [99, -98]) (([1, 3] : List Int) ++ [7, 7]) ≠ 11 := by
  decide

/-- Witness M-2 (rank mask) under a non-commutative accumulator (order-sensitive hash):
masking is exact even where zero-padding without a mask would not be. -/
theorem witness_masked_2 :
    fold2 (fun (s x y : Int) => 31 * s + x * y + 1) 0 ((([2, 3] : List Int) ++ [0, 0]).take 2)
      ((([1, 3] : List Int) ++ [0, 0]).take 2) = 103 ∧
    fold2 (fun (s x y : Int) => 31 * s + x * y + 1) 0 (([2, 3] : List Int) ++ [0, 0]) (([1, 3] : List Int) ++ [0, 0]) ≠ 103 := by
  decide

/-- LRU with capacity `cap` (most recent first), the shipped packed-bank policy shape. -/
def lruIns (cap : Nat) (c : List Nat) (k : Nat) : List Nat := (k :: c.erase k).take cap

/-- Witness K-1 (cache obstruction): distinct keys never hit; repeated keys do (control). -/
theorem witness_cache_1 :
    hits (lruIns 2) [] [1, 2, 3, 4, 5, 6] = 0 ∧ hits (lruIns 2) [] [1, 2, 1, 2, 1, 2] = 4 := by
  decide

/-- Witness K-2 (cache obstruction): a 48-entry LRU on 60 distinct keys gets 0 hits. -/
theorem witness_cache_2 : hits (lruIns 48) [] (List.range 60) = 0 := by decide

/-- Witness T-1 (pointer table): resident slots `[a, b, c]` gathered for skills `[2, 0]`. -/
theorem witness_ptr_1 :
    [2, 0].map (fun s => ([10, 20, 30] : List Nat).getD (([0, 1, 2] : List Nat).getD s 0) 0) =
      [30, 10] := by decide

/-- Witness T-2 (pointer table): permuted slot layout, same gathered bank. -/
theorem witness_ptr_2 :
    [2, 0, 1].map (fun s => ([30, 10, 20] : List Nat).getD (([1, 2, 0] : List Nat).getD s 0) 0) =
      [30, 10, 20] := by decide

end V9M31

/-! ## Axiom audit -/

#print axioms V9M31.global_syml1_collateral_dos
#print axioms V9M31.global_collateral_general
#print axioms V9M31.naive_eq_sliced_iff
#print axioms V9M31.per_row_syml1_fault_containment
#print axioms V9M31.per_row_b1_eq_bn
#print axioms V9M31.honest_never_collateral
#print axioms V9M31.per_row_syml1_perm_invariant
#print axioms V9M31.accumulator_in_range
#print axioms V9M31.served_row_in_range
#print axioms V9M31.excise_row_hot_eq_cold
#print axioms V9M31.enrollment_quota_overflow_free
#print axioms V9M31.enrollment_quota_iff
#print axioms V9M31.enrollment_radius_cap_sound
#print axioms V9M31.radius_cap_upper_eq_lower
#print axioms V9M31.uncapped_radius_unbounded
#print axioms V9M31.greedy_breaks_order_invariance
#print axioms V9M31.slice_safe_cap
#print axioms V9M31.slice_honest_accepted
#print axioms V9M31.slice_aggregate_perm
#print axioms V9M31.reservation_necessary
#print axioms V9M31.uniform_slice_rule_safe
#print axioms V9M31.uniform_quota_tight
#print axioms V9M31.uniform_quota_upper_eq_lower
#print axioms V9M31.fixed_order_zero_pad_exact
#print axioms V9M31.zero_pad_rank_dot_exact
#print axioms V9M31.masked_rank_kernel_exact
#print axioms V9M31.distinct_keys_zero_hits
#print axioms V9M31.ptr_table_gather_exact
#print axioms V9M31.witness_containment_2
#print axioms V9M31.witness_zero_pad_2
#print axioms V9M31.witness_masked_2
#print axioms V9M31.witness_cache_2
