import Init

/-!
# V9-M38 — Silent Upstream Closed-API Checkpoint/Embedder Drift,
#          Spanning-Anchor Canary Completeness & Anytime-Valid CUSUM Quarantine

Jubilee AI v9.0 (Operation Frontier Drop-In) · Stage-2 Formal Verification Miner (38 / 42).
Domain F7 · Pure `Init` (Lean 4.36.0, `-DwarningAsError=true`).
Unifies Stage-1 Dual-Brain Seeds (Claude F7-B03 & Track-B F7-B02) into one self-contained module.

Zero proof holes, zero custom axioms, zero kernel-bypassing evaluation, zero compiler overrides.

## Structure
1. **Dual Failure & Norm/Gram-Canary Blindness Obstructions**
   - `rot90_preserves_normSq`, `rot90_preserves_dot`
   - `upstream_drift_dual_failure_and_norm_blind`: norm-preserving and Gram-preserving orthogonal
     rotation simultaneously collapses in-domain recall (1 -> 0) and flips OOD false acceptance
     (0 -> 1) while leaving L2-norm and Gram canaries identically zero-drift.
   - `swapAxes_preserves_normSq_and_dot`, `silent_swap_ellipsoid_flips_both`: anisotropic
     `CompactEllipsoid` hinge dual-flip under silent coordinate swap.

2. **Spanning-Anchor Canary Completeness (`Upper == Lower`) & Proverbs 30 Blindness Walls**
   - `canary_quiet`, `canary_complete_iff`
   - `canary_blind_off_anchor` (Proverbs 30 Wall #1: nonlinear off-anchor drift is invisible)
   - Arbitrary-dimension `Fin d -> Int` linear algebra (`sumFin`, `dotFin`, `matVec`, `linComb`)
   - `spanning_canary_linear_subspace`, `spanning_canary_linear_iff`, `spanning_canary_linear`:
     exact `Upper == Lower` completeness — a spanning anchor bank detects every non-identity
     linear drift in arbitrary dimension `d`.
   - `spanning_canary_linear_2d`: explicit 2D tuple specialization.
   - `non_spanning_linear_blind_wall` (Proverbs 30 Wall #2): missing even 1 axis in `d + 1`
     dimensions allows a norm- and Gram-preserving isometry invisible on the anchor subspace.
   - 2 concrete realizability witnesses (`w_spanning_fix_witness_1`, `w_spanning_fix_witness_2`).

3. **Tenant Independence, `Hot == Cold`, Sticky `C*`, Quarantine Fail-Closed & `SAFETY` Dominance**
   - `canary_tenant_independent`, `tombstone_anti_resurrection`, `canary_perm_invariant`
   - `quarantine_zero_ood_accept`, `quarantine_preserves_safety_dominance`
   - 2 concrete realizability witnesses (`w_tenant_quarantine_witness_1`, `w_tenant_quarantine_witness_2`).

4. **Unified Nat-CUSUM & Signed Page-CUSUM (`Upper == Lower` Exact Delay)**
   - `cusum_quiet_under_null`: zero false alarms forever under bounded null jitter `x t <= k`.
   - `cusum_sub_slack_blind_wall` (Proverbs 30 Wall #3: sub-slack drift is invisible to CUSUM).
   - `nat_cusum_linear_growth`, `nat_cusum_exact_ceil_delay`, `cusum_exposure_window_bound`,
     `nat_cusum_delay_sharp_iff`: exact `Upper == Lower` worst-case detection delay `T* = ceil(H / d)`.
   - `cusum_int_quiet_under_null`, `cusum_post_swap_bounded_delay`, `natCusum_eq_intCusum`:
     unifies one-sided Nat-CUSUM with signed Int Page-CUSUM.
   - 2 concrete realizability witnesses (`w_cusum_fix_witness_1`, `w_cusum_fix_witness_2`).

5. **Anytime-Valid Ville Supermartingale E-Process & Dual-Channel Quarantine**
   - `ville_canary_false_alarm_bound`: for EVERY finite horizon `T`,
     `K * alarmMeasure a b S m0 m1 K T 1 1 <= b ^ T` (i.e. `P_H0(exists t <= T, E_t >= K) <= 1 / K`).
   - `ville_bound_tight_equality`: exact `Upper == Lower` sharpness showing `K * alarmMeasure = b ^ T`
     is universally attained when `m0 = 0, m1 = K * S, a * K = b`.
   - `eprocess_post_swap_wealth_growth`: geometric wealth growth along persistent post-swap mismatches.
   - `dual_quarantine_sound_and_fast`: OR-fusion of Nat-CUSUM + Ville E-Process preserves both
     bounded-null silence and `ceil(H / d)` worst-case detection delay.
   - 2 concrete realizability witnesses (`w_ville_fix_witness_1`, `w_ville_fix_witness_2`).
-/

set_option autoImplicit false

namespace Jubilee.V9.M38

/-! ## Section 1: Dual Failure & Norm/Gram-Canary Blindness Obstructions -/

section DualFailureObstruction

/-- Exact integer squared Euclidean distance in 2D. -/
def distSq2D (x y : Int × Int) : Int :=
  (x.1 - y.1) * (x.1 - y.1) + (x.2 - y.2) * (x.2 - y.2)

/-- Exact integer squared L2 norm in 2D (checked by a naive scalar norm canary). -/
def normSq2D (x : Int × Int) : Int :=
  x.1 * x.1 + x.2 * x.2

/-- Exact integer inner product in 2D (checked by a pairwise Gram-matrix canary). -/
def dot2D (x y : Int × Int) : Int :=
  x.1 * y.1 + x.2 * y.2

/-- 90-degree orthogonal rotation `Q(a, b) = (-b, a)` modeling a silent isometric upstream swap. -/
def rot90 (x : Int × Int) : Int × Int := (-x.2, x.1)

/-- Coordinate swap `P(a, b) = (b, a)` modeling a silent feature-axis permutation. -/
def swapAxes (x : Int × Int) : Int × Int := (x.2, x.1)

/-- Compact-ellipsoid hinge score on an integer 2D slice: normal residual `y^2` plus
tangent hinge `max 0 (x^2 - R^2)`. -/
def ellipsoidScore2D (R2 : Int) (v : Int × Int) : Int :=
  v.2 * v.2 + max 0 (v.1 * v.1 - R2)

/-- Threshold acceptance rule for `ellipsoidScore2D`. -/
def acceptEllipsoid2D (R2 tau : Int) (v : Int × Int) : Bool :=
  decide (ellipsoidScore2D R2 v ≤ tau)

/-- Norm-canary blindness: `rot90` preserves every vector's L2 norm identically. -/
theorem rot90_preserves_normSq (a : Int × Int) :
    normSq2D (rot90 a) = normSq2D a := by
  unfold normSq2D rot90
  have h : (-a.2) * (-a.2) = a.2 * a.2 := Int.neg_mul_neg a.2 a.2
  rw [h, Int.add_comm]

/-- Gram-canary blindness: `rot90` preserves every pairwise inner product identically. -/
theorem rot90_preserves_dot (a b : Int × Int) :
    dot2D (rot90 a) (rot90 b) = dot2D a b := by
  unfold dot2D rot90
  have h : (-a.2) * (-b.2) = a.2 * b.2 := Int.neg_mul_neg a.2 b.2
  rw [h, Int.add_comm]

/-- **Dual Failure & Norm/Gram-Canary Blindness Obstruction:**
A silent isometric rotation `rot90` of an upstream closed embedding API leaves every anchor's
L2 norm AND every pairwise Gram entry identically zero-drift, yet simultaneously:
1. Collapses in-domain recall `1 -> 0` (`xIn` moves from `distSq = 0 <= 4` to `distSq = 200 > 4`),
2. Flips OOD false acceptance `0 -> 1` (`xOOD` moves from `distSq = 200 > 4` to `distSq = 0 <= 4`). -/
theorem upstream_drift_dual_failure_and_norm_blind :
    let mu : Int × Int := (10, 0)
    let tau : Int := 4
    let xIn : Int × Int := (10, 0)
    let xOOD : Int × Int := (0, -10)
    (∀ a : Int × Int, normSq2D (rot90 a) = normSq2D a) ∧
    (∀ a b : Int × Int, dot2D (rot90 a) (rot90 b) = dot2D a b) ∧
    distSq2D xIn mu ≤ tau ∧ tau < distSq2D xOOD mu ∧
    tau < distSq2D (rot90 xIn) mu ∧ distSq2D (rot90 xOOD) mu ≤ tau := by
  refine ⟨rot90_preserves_normSq, rot90_preserves_dot,
    by decide, by decide, by decide, by decide⟩

/-- Coordinate permutation `swapAxes` also preserves every L2 norm and pairwise inner product. -/
theorem swapAxes_preserves_normSq_and_dot :
    (∀ a : Int × Int, normSq2D (swapAxes a) = normSq2D a) ∧
    (∀ a b : Int × Int, dot2D (swapAxes a) (swapAxes b) = dot2D a b) := by
  constructor
  · intro a
    unfold normSq2D swapAxes
    exact Int.add_comm _ _
  · intro a b
    unfold dot2D swapAxes
    exact Int.add_comm _ _

/-- **Anisotropic Compact-Ellipsoid Dual-Flip Obstruction:**
Under frozen ellipsoid calibration (`R^2 = 9, tau = 1`), silent coordinate permutation `swapAxes`
leaves norms and Gram matrices invariant while rejecting the in-domain prompt `(3, 0)` AND
accepting the off-skill prompt `(0, 3)` simultaneously. -/
theorem silent_swap_ellipsoid_flips_both :
    let emb : Nat → Int × Int := fun p => if p = 0 then (3, 0) else (0, 3)
    acceptEllipsoid2D 9 1 (emb 0) = true ∧
    acceptEllipsoid2D 9 1 (swapAxes (emb 0)) = false ∧
    acceptEllipsoid2D 9 1 (emb 1) = false ∧
    acceptEllipsoid2D 9 1 (swapAxes (emb 1)) = true := by
  decide

end DualFailureObstruction

/-! ## Section 2: Spanning-Anchor Canary Completeness (`Upper == Lower`) & Blindness Walls -/

section SpanningAnchorCanary

/-- Direct displacement anchor canary: alarms iff at least one fixed anchor prompt's
embedding vector changed from its frozen reference. -/
def canaryAlarm {α β : Type} [BEq β] (anchors : List α) (ref cur : α → β) : Bool :=
  anchors.any (fun a => ref a != cur a)

/-- Zero false alarms on an unchanged upstream model. -/
theorem canary_quiet {α β : Type} [DecidableEq β] (anchors : List α) (e : α → β) :
    canaryAlarm anchors e e = false := by
  simp [canaryAlarm]

/-- Exact anchor-set completeness (`iff`): the canary alarms if and only if some anchor moved. -/
theorem canary_complete_iff {α β : Type} [DecidableEq β] (anchors : List α) (ref cur : α → β) :
    canaryAlarm anchors ref cur = true ↔ ∃ a ∈ anchors, ref a ≠ cur a := by
  unfold canaryAlarm
  simp only [List.any_eq_true, bne_iff_ne]

/-- **Proverbs 30 Wall #1 (Off-Anchor Nonlinear Drift Blindness):**
A nonlinear upstream drift that agrees with the reference on every anchor prompt can move
non-anchor traffic arbitrarily while remaining 100% invisible to every anchor canary. -/
theorem canary_blind_off_anchor :
    let ref : Nat → Int × Int := fun p => if p = 0 then (3, 0) else (0, 3)
    let cur : Nat → Int × Int := fun p => if p = 0 then (3, 0) else (5, 5)
    canaryAlarm [0] ref cur = false ∧ ref 1 ≠ cur 1 := by
  decide

/-- Finite sum over `Fin d` into `Int` (pure `Init` recursion). -/
def sumFin : {d : Nat} → (Fin d → Int) → Int
  | 0, _ => 0
  | d + 1, f =>
      sumFin (fun i : Fin d => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) +
        f ⟨d, Nat.lt_succ_self d⟩

private theorem sumFin_congr {d : Nat} {f g : Fin d → Int} (h : ∀ i, f i = g i) :
    sumFin f = sumFin g := by
  induction d with
  | zero => rfl
  | succ d ih =>
    unfold sumFin
    rw [ih (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩), h ⟨d, Nat.lt_succ_self d⟩]

private theorem sumFin_zero (d : Nat) :
    sumFin (fun _ : Fin d => (0 : Int)) = 0 := by
  induction d with
  | zero => rfl
  | succ d ih =>
    unfold sumFin
    rw [ih]
    rfl

private theorem sumFin_add {d : Nat} (f g : Fin d → Int) :
    sumFin (fun i => f i + g i) = sumFin f + sumFin g := by
  induction d with
  | zero => rfl
  | succ d ih =>
    unfold sumFin
    rw [ih]
    dsimp only
    omega

private theorem sumFin_mul_left {d : Nat} (c : Int) (f : Fin d → Int) :
    sumFin (fun i => c * f i) = c * sumFin f := by
  induction d with
  | zero =>
    unfold sumFin
    exact (Int.mul_zero c).symm
  | succ d ih =>
    unfold sumFin
    rw [ih, Int.mul_add]

private theorem sumFin_comm {d m : Nat} (f : Fin d → Fin m → Int) :
    sumFin (fun j : Fin d => sumFin (fun k : Fin m => f j k)) =
      sumFin (fun k : Fin m => sumFin (fun j : Fin d => f j k)) := by
  induction d with
  | zero =>
    show 0 = sumFin (fun _ : Fin m => (0 : Int))
    exact (sumFin_zero m).symm
  | succ d ih =>
    show sumFin (fun j : Fin d => sumFin (fun k : Fin m => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ k)) +
        sumFin (fun k : Fin m => f ⟨d, Nat.lt_succ_self d⟩ k) =
      sumFin (fun k : Fin m =>
        sumFin (fun j : Fin d => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ k) +
          f ⟨d, Nat.lt_succ_self d⟩ k)
    rw [ih, ← sumFin_add]

private theorem sumFin_single {d : Nat} (j : Fin d) (c : Int) :
    sumFin (fun i : Fin d => if i = j then c else 0) = c := by
  induction d with
  | zero => exact Fin.elim0 j
  | succ d ih =>
    show sumFin (fun i : Fin d =>
        if (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (d + 1)) = j then c else 0) +
      (if (⟨d, Nat.lt_succ_self d⟩ : Fin (d + 1)) = j then c else 0) = c
    by_cases hjd : j.val = d
    · have hjEq : (⟨d, Nat.lt_succ_self d⟩ : Fin (d + 1)) = j := Fin.ext hjd.symm
      have hPrev : ∀ i : Fin d, (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (d + 1)) ≠ j := by
        intro i heq
        have hv : i.val = j.val := congrArg Fin.val heq
        have hi := i.isLt
        omega
      have hZero : sumFin (fun i : Fin d =>
          if (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (d + 1)) = j then c else 0) = 0 := by
        rw [sumFin_congr (g := fun _ : Fin d => (0 : Int)) (fun i => by simp [hPrev i])]
        exact sumFin_zero d
      rw [hZero]
      simp [hjEq]
    · have hjLt : j.val < d := by have := j.isLt; omega
      let j' : Fin d := ⟨j.val, hjLt⟩
      have hLastNe : (⟨d, Nat.lt_succ_self d⟩ : Fin (d + 1)) ≠ j := by
        intro heq
        exact hjd (congrArg Fin.val heq).symm
      have hLift : ∀ i : Fin d,
          (if (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (d + 1)) = j then c else 0) =
            (if i = j' then c else 0) := by
        intro i
        by_cases hi : i = j'
        · subst hi
          have heq : (⟨j'.val, Nat.lt_succ_of_lt j'.isLt⟩ : Fin (d + 1)) = j := Fin.ext rfl
          simp only [heq, ↓reduceIte]
        · have hne : (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (d + 1)) ≠ j := by
            intro heq
            have hv : i.val = j.val := congrArg Fin.val heq
            exact hi (Fin.ext hv)
          simp only [hne, hi, ↓reduceIte]
      rw [sumFin_congr hLift, ih j']
      simp [hLastNe]

/-- Exact integer inner product on `ℤ^d`. -/
def dotFin {d : Nat} (u v : Fin d → Int) : Int :=
  sumFin (fun i => u i * v i)

/-- Exact squared L2 norm on `ℤ^d`. -/
def normSqFin {d : Nat} (v : Fin d → Int) : Int :=
  dotFin v v

/-- Linear operator `M : ℤ^{d × d}` acting on `v : ℤ^d`. -/
def matVec {d : Nat} (M : Fin d → Fin d → Int) (v : Fin d → Int) : Fin d → Int :=
  fun i => dotFin (M i) v

/-- Standard basis vector `e_j` in `ℤ^d`. -/
def stdBasis {d : Nat} (j : Fin d) : Fin d → Int :=
  fun i => if i = j then 1 else 0

/-- Integer linear combination `∑_k c_k · A_k` of an anchor bank `A : Fin m → ℤ^d`. -/
def linComb {m d : Nat} (A : Fin m → Fin d → Int) (c : Fin m → Int) : Fin d → Int :=
  fun i => sumFin (fun k => c k * A k i)

/-- Standard basis probe extracts the `j`-th column of `M`. -/
theorem matVec_stdBasis {d : Nat} (M : Fin d → Fin d → Int) (i j : Fin d) :
    matVec M (stdBasis j) i = M i j := by
  unfold matVec dotFin stdBasis
  have h : ∀ k : Fin d, M i k * (if k = j then (1 : Int) else 0) =
      if k = j then M i j else 0 := by
    intro k
    by_cases hk : k = j
    · subst hk; simp
    · simp [hk]
  rw [sumFin_congr h, sumFin_single j (M i j)]

/-- Every `v : ℤ^d` equals its coordinate expansion in the standard basis. -/
private theorem linComb_stdBasis {d : Nat} (v : Fin d → Int) :
    linComb stdBasis v = v := by
  funext i
  unfold linComb stdBasis
  have h : ∀ k : Fin d, v k * (if i = k then (1 : Int) else 0) =
      if k = i then v i else 0 := by
    intro k
    by_cases hk : k = i
    · subst hk; simp
    · have hne : i ≠ k := fun h' => hk h'.symm
      simp [hk, hne]
  rw [sumFin_congr h, sumFin_single i (v i)]

/-- Linearity of `matVec` over finite anchor linear combinations. -/
theorem matVec_linComb {m d : Nat} (M : Fin d → Fin d → Int)
    (A : Fin m → Fin d → Int) (c : Fin m → Int) :
    matVec M (linComb A c) = linComb (fun k => matVec M (A k)) c := by
  funext i
  unfold matVec dotFin linComb
  have h1 : ∀ j : Fin d,
      M i j * sumFin (fun k : Fin m => c k * A k j) =
        sumFin (fun k : Fin m => M i j * (c k * A k j)) := fun j =>
    (sumFin_mul_left (M i j) (fun k => c k * A k j)).symm
  rw [sumFin_congr h1, sumFin_comm]
  apply sumFin_congr
  intro k
  rw [← sumFin_mul_left]
  apply sumFin_congr
  intro j
  rw [← Int.mul_assoc, Int.mul_comm (M i j) (c k), Int.mul_assoc]

/-- **Subspace Spanning Completeness:**
If a linear upstream drift `M` fixes every anchor `A k` in a bank `A : Fin m → ℤ^d`,
then `M` acts as the exact identity on every vector in the integer span of `A`. -/
theorem spanning_canary_linear_subspace {m d : Nat} (M : Fin d → Fin d → Int)
    (A : Fin m → Fin d → Int) (hFix : ∀ k : Fin m, matVec M (A k) = A k)
    (c : Fin m → Int) :
    matVec M (linComb A c) = linComb A c := by
  rw [matVec_linComb]
  funext i
  unfold linComb
  apply sumFin_congr
  intro k
  dsimp only
  rw [hFix k]

/-- **Exact `Upper == Lower` Basis Completeness in Arbitrary Dimension `d`:**
A linear upstream drift `M : ℤ^{d × d}` is the identity on all of `ℤ^d` **if and only if**
it fixes all `d` standard basis anchor probes. -/
theorem spanning_canary_linear_iff {d : Nat} (M : Fin d → Fin d → Int) :
    (∀ j : Fin d, matVec M (stdBasis j) = stdBasis j) ↔ (∀ v : Fin d → Int, matVec M v = v) := by
  constructor
  · intro hFix v
    have h := spanning_canary_linear_subspace M stdBasis hFix v
    rw [linComb_stdBasis] at h
    exact h
  · intro hId j
    exact hId (stdBasis j)

private theorem exists_fin_of_not_forall {m : Nat} {P : Fin m → Prop}
    [∀ k, Decidable (P k)] (h : ¬ ∀ k : Fin m, P k) : ∃ k : Fin m, ¬ P k := by
  induction m with
  | zero =>
    exfalso
    exact h (fun k => Fin.elim0 k)
  | succ m ih =>
    by_cases hLast : P ⟨m, Nat.lt_succ_self m⟩
    · have hPrev : ¬ ∀ k : Fin m, P ⟨k.val, Nat.lt_succ_of_lt k.isLt⟩ := by
        intro hAll
        apply h
        intro k
        by_cases hkm : k.val = m
        · have heq : k = ⟨m, Nat.lt_succ_self m⟩ := Fin.ext hkm
          rw [heq]
          exact hLast
        · have hlt : k.val < m := by have := k.isLt; omega
          have heq : k = ⟨k.val, Nat.lt_succ_of_lt hlt⟩ := Fin.ext rfl
          rw [heq]
          exact hAll ⟨k.val, hlt⟩
      obtain ⟨k, hk⟩ := ih hPrev
      exact ⟨⟨k.val, Nat.lt_succ_of_lt k.isLt⟩, hk⟩
    · exact ⟨⟨m, Nat.lt_succ_self m⟩, hLast⟩

private def vecEq_decidable {d : Nat} (u v : Fin d → Int) : Decidable (u = v) := by
  have hiff : u = v ↔ ∀ i : Fin d, u i = v i := ⟨fun h i => by rw [h], fun h => funext h⟩
  exact decidable_of_iff (∀ i : Fin d, u i = v i) hiff.symm

/-- **Spanning-Anchor Linear Drift Completeness (`V9-M38` Main Fix #1):**
For ANY dimension `d` and ANY anchor bank `A : Fin m → ℤ^d` spanning `ℤ^d`, every
non-identity linear upstream drift `M` MUST displace at least one anchor `A k`. -/
theorem spanning_canary_linear {m d : Nat} (M : Fin d → Fin d → Int)
    (A : Fin m → Fin d → Int)
    (hSpan : ∀ v : Fin d → Int, ∃ c : Fin m → Int, linComb A c = v)
    (hDrift : ∃ v : Fin d → Int, matVec M v ≠ v) :
    ∃ k : Fin m, matVec M (A k) ≠ A k := by
  haveI : ∀ k : Fin m, Decidable (matVec M (A k) = A k) := fun k =>
    vecEq_decidable (matVec M (A k)) (A k)
  apply exists_fin_of_not_forall
  intro hAllFix
  obtain ⟨v, hv⟩ := hDrift
  obtain ⟨c, hc⟩ := hSpan v
  rw [← hc] at hv
  exact hv (spanning_canary_linear_subspace M A hAllFix c)

/-- Explicit 2D tuple specialization of `spanning_canary_linear` (direct bridge to Stage-1 seed). -/
def lin2D (M : Int × Int × Int × Int) (v : Int × Int) : Int × Int :=
  (M.1 * v.1 + M.2.1 * v.2, M.2.2.1 * v.1 + M.2.2.2 * v.2)

theorem spanning_canary_linear_2d (M : Int × Int × Int × Int)
    (h1 : lin2D M (1, 0) = (1, 0)) (h2 : lin2D M (0, 1) = (0, 1)) :
    ∀ v, lin2D M v = v := by
  obtain ⟨a, b, c, d⟩ := M
  simp only [lin2D, Prod.mk.injEq] at h1 h2
  intro ⟨x, y⟩
  simp only [lin2D, Prod.mk.injEq]
  have ha : a = 1 := by omega
  have hb : b = 0 := by omega
  have hc : c = 0 := by omega
  have hd : d = 1 := by omega
  subst ha hb hc hd
  constructor <;> omega

/-- Reflection along the last coordinate axis in `ℤ^{d + 1}` (an exact orthogonal isometry). -/
def reflectLast (d : Nat) : Fin (d + 1) → Fin (d + 1) → Int :=
  fun i j => if i = j then (if i.val = d then -1 else 1) else 0

private theorem matVec_reflectLast (d : Nat) (v : Fin (d + 1) → Int) (i : Fin (d + 1)) :
    matVec (reflectLast d) v i = if i.val = d then -v i else v i := by
  unfold matVec dotFin reflectLast
  have h : ∀ j : Fin (d + 1),
      (if i = j then (if i.val = d then (-1 : Int) else 1) else 0) * v j =
        if j = i then (if i.val = d then -v i else v i) else 0 := by
    intro j
    by_cases hji : j = i
    · subst hji
      by_cases hid : j.val = d <;> simp [hid]
    · have hij : i ≠ j := fun h' => hji h'.symm
      simp [hji, hij]
  rw [sumFin_congr h, sumFin_single i]

/-- **Proverbs 30 Wall #2 (Non-Spanning Linear Subspace Blindness):**
In ANY dimension `d + 1`, if the anchor bank misses even a single coordinate direction
(`a ⟨d, _⟩ = 0` for all anchors `a`), then `reflectLast d` is an exact norm-preserving AND
Gram-preserving isometry that is 100% invisible on every anchor in that subspace yet flips
the missed basis vector (`1 ↦ -1`). Thus `d + 1` spanning anchors are strictly necessary. -/
theorem non_spanning_linear_blind_wall (d : Nat) :
    (∀ u v : Fin (d + 1) → Int,
      dotFin (matVec (reflectLast d) u) (matVec (reflectLast d) v) = dotFin u v) ∧
    (∀ v : Fin (d + 1) → Int,
      normSqFin (matVec (reflectLast d) v) = normSqFin v) ∧
    (∀ a : Fin (d + 1) → Int, a ⟨d, Nat.lt_succ_self d⟩ = 0 →
      matVec (reflectLast d) a = a) ∧
    matVec (reflectLast d) (stdBasis ⟨d, Nat.lt_succ_self d⟩) ≠
      stdBasis ⟨d, Nat.lt_succ_self d⟩ := by
  have hDot : ∀ u v : Fin (d + 1) → Int,
      dotFin (matVec (reflectLast d) u) (matVec (reflectLast d) v) = dotFin u v := by
    intro u v
    unfold dotFin
    apply sumFin_congr
    intro i
    rw [matVec_reflectLast, matVec_reflectLast]
    by_cases hid : i.val = d
    · simp only [hid, ↓reduceIte]
      exact Int.neg_mul_neg (u i) (v i)
    · simp [hid]
  refine ⟨hDot, fun v => hDot v v, ?_, ?_⟩
  · intro a ha
    funext i
    rw [matVec_reflectLast]
    by_cases hid : i.val = d
    · have hi : i = ⟨d, Nat.lt_succ_self d⟩ := Fin.ext hid
      simp only [hid, ↓reduceIte]
      rw [hi, ha]
      rfl
    · simp only [hid, ↓reduceIte]
  · intro heq
    have hCoord := congrFun heq ⟨d, Nat.lt_succ_self d⟩
    rw [matVec_reflectLast] at hCoord
    simp [stdBasis] at hCoord

/-- Concrete 3D orthogonal block-swap matrix `[[0, 1, 0], [1, 0, 0], [0, 0, 1]]`. -/
def swap3D : Fin 3 → Fin 3 → Int := fun i j =>
  match i.val, j.val with
  | 0, 1 => 1
  | 1, 0 => 1
  | 2, 2 => 1
  | _, _ => 0

/-- Concrete non-standard unimodular spanning anchor pair `A = [(1, 1), (0, 1)]` in `ℤ^2`. -/
def unimodularAnchors2D : Fin 2 → Fin 2 → Int := fun k i =>
  match k.val, i.val with
  | 0, 0 => 1
  | 0, 1 => 1
  | 1, 0 => 0
  | _, _ => 1

/-- Concrete 2D rotation matrix `[[0, -1], [1, 0]]`. -/
def rot2DMat : Fin 2 → Fin 2 → Int := fun i j =>
  match i.val, j.val with
  | 0, 1 => -1
  | 1, 0 => 1
  | _, _ => 0

/-- **Realizability Witness #1 for Spanning-Anchor Completeness:**
2D standard-basis anchors detect both orthogonal rotation and shear; non-standard unimodular
spanning anchors `[(1, 1), (0, 1)]` also detect 2D rotation `rot2DMat` on anchor 0 (`(1, 1) ↦ (-1, 1)`). -/
theorem w_spanning_fix_witness_1 :
    lin2D (0, -1, 1, 0) (1, 0) ≠ (1, 0) ∧
    lin2D (1, 1, 0, 1) (0, 1) ≠ (0, 1) ∧
    matVec rot2DMat (unimodularAnchors2D 0) 0 = -1 ∧
    matVec rot2DMat (unimodularAnchors2D 0) 0 ≠ unimodularAnchors2D 0 0 := by
  decide

/-- **Realizability Witness #2 for Spanning-Anchor Completeness:**
In 3D, `swap3D` preserves all L2 norms identically on standard basis vectors, yet is detected
immediately on spanning anchor `e_0` (`swap3D e_0 = e_1 ≠ e_0`), whereas a 2-anchor bank
missing axis 2 is blind to `reflectLast 2` (which flips `e_2` from `1` to `-1`). -/
theorem w_spanning_fix_witness_2 :
    normSqFin (matVec swap3D (stdBasis (0 : Fin 3))) = normSqFin (stdBasis (0 : Fin 3)) ∧
    matVec swap3D (stdBasis (0 : Fin 3)) 0 ≠ stdBasis (0 : Fin 3) 0 ∧
    matVec (reflectLast 2) (stdBasis (0 : Fin 3)) 0 = stdBasis (0 : Fin 3) 0 ∧
    matVec (reflectLast 2) (stdBasis (2 : Fin 3)) 2 = -1 := by
  decide

end SpanningAnchorCanary

/-! ## Section 3: Tenant Independence, `Hot == Cold`, Quarantine Fail-Closed & `SAFETY` Dominance -/

section TenantIsolationAndSafety

/-- Decision output of a safety-first, quarantine-gated router. -/
inductive RouteDecision where
  | safetyVeto
  | abstainQuarantine
  | abstainOOD
  | routeSkill (skillId : Nat)
deriving Repr, DecidableEq

/-- Composite canary supervisor driven exclusively by frozen anchor probe outputs
(strictly decoupled from tenant skill enrollment/excision). -/
structure CanarySupervisor (AnchorOut : Type) where
  evalCanary : List AnchorOut → Bool

/-- Full composite proxy state combining a mutable tenant skill bank and sticky `C*` tombstones
with a decoupled upstream-canary supervisor state. -/
structure ProxyState (Skill AnchorOut : Type) where
  tenantBank : List Skill
  tombstones : List Skill
  canaryProbes : List AnchorOut
  cusumStat : Nat
  quarantined : Bool
deriving Repr, DecidableEq

/-- Tenant mutation action: `enroll s` or `excise s`. -/
inductive TenantOp (Skill : Type) where
  | enroll (s : Skill)
  | excise (s : Skill)
deriving Repr, DecidableEq

/-- Enrolling a tenant skill respects sticky `C*` tombstones and never mutates canary state. -/
def enrollTenant {Skill AnchorOut : Type} [BEq Skill]
    (st : ProxyState Skill AnchorOut) (s : Skill) : ProxyState Skill AnchorOut :=
  if st.tombstones.contains s || st.tenantBank.contains s then st
  else { st with tenantBank := s :: st.tenantBank }

/-- Excising a tenant skill records a sticky `C*` tombstone and removes `s` from `tenantBank`,
without touching canary state. -/
def exciseTenant {Skill AnchorOut : Type} [BEq Skill]
    (st : ProxyState Skill AnchorOut) (s : Skill) : ProxyState Skill AnchorOut :=
  { st with
      tenantBank := st.tenantBank.filter (· != s),
      tombstones := s :: st.tombstones }

/-- Apply an arbitrary finite trace of tenant `enroll` / `excise` mutations. -/
def applyTenantOps {Skill AnchorOut : Type} [BEq Skill]
    (st : ProxyState Skill AnchorOut) : List (TenantOp Skill) → ProxyState Skill AnchorOut
  | [] => st
  | .enroll s :: ops => applyTenantOps (enrollTenant st s) ops
  | .excise s :: ops => applyTenantOps (exciseTenant st s) ops

/-- Observable canary projection (the ONLY data sent to or computed from the upstream canary
endpoint). Zero tenant bank or tombstone fields enter this projection. -/
def canaryView {Skill AnchorOut : Type} (st : ProxyState Skill AnchorOut) :
    List AnchorOut × Nat × Bool :=
  (st.canaryProbes, st.cusumStat, st.quarantined)

/-- Safety-first, quarantine-gated routing law:
1. Unconditional `SAFETY` dominance executes first (cannot be overridden by drift or quarantine).
2. If upstream drift quarantine is active, fail closed (`abstainQuarantine`, zero OOD admission).
3. Otherwise route through the calibrated tenant skill router. -/
def gatedRoute (safetyFlag : Bool) (quarantined : Bool) (skillRoute : Option Nat) :
    RouteDecision :=
  if safetyFlag then .safetyVeto
  else if quarantined then .abstainQuarantine
  else
    match skillRoute with
    | none => .abstainOOD
    | some sid => .routeSkill sid

private theorem enrollTenant_canaryView {Skill AnchorOut : Type} [BEq Skill]
    (st : ProxyState Skill AnchorOut) (s : Skill) :
    canaryView (enrollTenant st s) = canaryView st := by
  unfold enrollTenant canaryView
  split <;> rfl

private theorem exciseTenant_canaryView {Skill AnchorOut : Type} [BEq Skill]
    (st : ProxyState Skill AnchorOut) (s : Skill) :
    canaryView (exciseTenant st s) = canaryView st := rfl

/-- **Cross-Tenant `Hot == Cold` & Zero-Leakage Independence (`V9-M38` Main Fix #2):**
Applying ANY finite trace of tenant `enroll` / `excise` operations preserves the entire
canary projection `(canaryProbes, cusumStat, quarantined)` AND every canary supervisor verdict
bit-for-bit identically (`DelSHA == 0` on canary state, zero tenant data leaked). -/
theorem canary_tenant_independent {Skill AnchorOut : Type} [BEq Skill]
    (sup : CanarySupervisor AnchorOut)
    (st : ProxyState Skill AnchorOut) (ops : List (TenantOp Skill)) :
    canaryView (applyTenantOps st ops) = canaryView st ∧
    sup.evalCanary (applyTenantOps st ops).canaryProbes = sup.evalCanary st.canaryProbes := by
  have hView : ∀ (s : ProxyState Skill AnchorOut) (os : List (TenantOp Skill)),
      canaryView (applyTenantOps s os) = canaryView s := by
    intro s os
    induction os generalizing s with
    | nil => rfl
    | cons op os ih =>
      cases op with
      | enroll x =>
        simp only [applyTenantOps]
        rw [ih, enrollTenant_canaryView]
      | excise x =>
        simp only [applyTenantOps]
        rw [ih, exciseTenant_canaryView]
  have hv := hView st ops
  have hp : (applyTenantOps st ops).canaryProbes = st.canaryProbes := congrArg Prod.fst hv
  exact ⟨hv, by rw [hp]⟩

/-- **Sticky `C*` Anti-Resurrection on Composite `ProxyState`:**
Once skill `s` is excised, attempting to re-enroll `s` is a strict no-op. -/
theorem tombstone_anti_resurrection {Skill AnchorOut : Type} [DecidableEq Skill]
    (st : ProxyState Skill AnchorOut) (s : Skill) :
    enrollTenant (exciseTenant st s) s = exciseTenant st s := by
  unfold enrollTenant exciseTenant
  simp

/-- **`k!` Permutation Invariance of Canary State Across Tenant Enrollment Orders:**
Enrolling any two permutations `bank₁.Perm bank₂` of tenant skills yields bit-for-bit
identical `canaryView` and canary verdicts. -/
theorem canary_perm_invariant {Skill AnchorOut : Type} [BEq Skill]
    (sup : CanarySupervisor AnchorOut)
    (st : ProxyState Skill AnchorOut)
    {bank₁ bank₂ : List Skill} (_hPerm : bank₁.Perm bank₂) :
    canaryView (applyTenantOps st (bank₁.map TenantOp.enroll)) =
      canaryView (applyTenantOps st (bank₂.map TenantOp.enroll)) ∧
    sup.evalCanary (applyTenantOps st (bank₁.map TenantOp.enroll)).canaryProbes =
      sup.evalCanary (applyTenantOps st (bank₂.map TenantOp.enroll)).canaryProbes := by
  have h1 := canary_tenant_independent sup st (bank₁.map TenantOp.enroll)
  have h2 := canary_tenant_independent sup st (bank₂.map TenantOp.enroll)
  exact ⟨h1.1.trans h2.1.symm, h1.2.trans h2.2.symm⟩

/-- **Quarantine Fail-Closed Zero OOD False-Acceptance Theorem:**
Once drift quarantine is asserted (`quarantined = true`), NO skill route can ever be
accepted (neither OOD nor misrouted), for any upstream-corrupted `skillRoute`. -/
theorem quarantine_zero_ood_accept (safetyFlag : Bool) (skillRoute : Option Nat) (sid : Nat) :
    gatedRoute safetyFlag true skillRoute ≠ .routeSkill sid := by
  unfold gatedRoute
  cases safetyFlag <;> simp

/-- **Unconditional `SAFETY` Dominance Under Drift & Quarantine:**
Whenever `safetyFlag = true`, the router returns `.safetyVeto` unconditionally,
independent of quarantine state and independent of any drifted upstream skill route. -/
theorem quarantine_preserves_safety_dominance (quarantined : Bool) (skillRoute : Option Nat) :
    gatedRoute true quarantined skillRoute = .safetyVeto := by
  rfl

/-- Concrete canary supervisor checking whether any anchor probe differs from frozen reference. -/
def concreteCanarySup : CanarySupervisor (Int × Int) :=
  ⟨fun probes => probes != [(1, 0), (0, 1)]⟩

/-- Concrete initial proxy state with 3 enrolled skills and drifted probes from `rot90`. -/
def sampleProxyState : ProxyState Nat (Int × Int) :=
  { tenantBank := [1, 2, 3],
    tombstones := [],
    canaryProbes := [(0, 1), (-1, 0)],
    cusumStat := 12,
    quarantined := true }

/-- **Realizability Witness #1 (Tenant Excision + Sticky `C*` + Quarantine Fail-Closed + Safety):**
Excising tenant skill `2` and attempting to resurrect it leaves `canaryView` identical, blocks
resurrection (`tenantBank = [1, 3]`), blocks OOD hijack (`some 7 -> .abstainQuarantine`),
and preserves unconditional `SAFETY` dominance. -/
theorem w_tenant_quarantine_witness_1 :
    let st1 := applyTenantOps sampleProxyState [.excise 2, .enroll 2]
    canaryView st1 = canaryView sampleProxyState ∧
    st1.tenantBank = [1, 3] ∧
    concreteCanarySup.evalCanary st1.canaryProbes = true ∧
    gatedRoute false st1.quarantined (some 7) = .abstainQuarantine ∧
    gatedRoute true st1.quarantined (some 7) = .safetyVeto := by
  decide

/-- **Realizability Witness #2 (`k!` Tenant Permutation + Normal Route Preservation):**
Enrolling `[3, 1, 2]` vs `[1, 2, 3]` from an empty bank yields identical `canaryView`,
satisfies `List.Perm`, and when unquarantined and safe (`false, false`), genuine skill
routing (`some 4`) and normal OOD abstention (`none`) both remain intact. -/
theorem w_tenant_quarantine_witness_2 :
    let base : ProxyState Nat (Int × Int) :=
      { tenantBank := [], tombstones := [], canaryProbes := [(1, 0), (0, 1)],
        cusumStat := 0, quarantined := false }
    [3, 1, 2].Perm [1, 2, 3] ∧
    canaryView (applyTenantOps base ([3, 1, 2].map TenantOp.enroll)) =
      canaryView (applyTenantOps base ([1, 2, 3].map TenantOp.enroll)) ∧
    gatedRoute false false (some 4) = .routeSkill 4 ∧
    gatedRoute false false none = .abstainOOD := by
  refine ⟨?_, by decide, by decide, by decide⟩
  exact List.Perm.trans (List.Perm.swap 1 3 [2])
    (List.Perm.cons 1 (List.Perm.swap 2 3 []))

end TenantIsolationAndSafety

/-! ## Section 4: Unified Nat-CUSUM & Signed Page-CUSUM (`Upper == Lower` Delay) -/

section UnifiedCUSUM

/-- One-sided Nat-CUSUM on quantized anchor distances: truncated subtraction IS `max 0`. -/
def natCusum (x : Nat → Nat) (k : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => natCusum x k n + x n - k

/-- **Zero False Alarms Under Bounded Null Jitter (`V9-M38` Main Fix #3a):**
If every null-regime anchor distance stays within the slack `k`, then `natCusum x k n = 0`
for EVERY `n : Nat`, so NO positive alarm threshold `H >= 1` can EVER trigger a false alarm. -/
theorem cusum_quiet_under_null (x : Nat → Nat) (k : Nat) (hNull : ∀ t, x t ≤ k) :
    (∀ n, natCusum x k n = 0) ∧ (∀ H n, 1 ≤ H → natCusum x k n < H) := by
  have hZero : ∀ n, natCusum x k n = 0 := by
    intro n
    induction n with
    | zero => rfl
    | succ n ih =>
      have hx := hNull n
      simp only [natCusum, ih]
      omega
  exact ⟨hZero, fun H n hH => by rw [hZero n]; omega⟩

/-- **Proverbs 30 Wall #3 (Sub-Slack Drift Blindness):**
Any silent upstream drift whose quantized anchor distance never exceeds the slack `k`
is strictly invisible to `natCusum` at every horizon `n` (never reaches any `H >= 1`). -/
theorem cusum_sub_slack_blind_wall (x : Nat → Nat) (k H : Nat)
    (hH : 1 ≤ H) (hSub : ∀ t, x t ≤ k) :
    ∀ n, ¬ (H ≤ natCusum x k n) := by
  intro n hle
  have hlt := (cusum_quiet_under_null x k hSub).2 H n hH
  omega

/-- Linear post-swap growth after an UNKNOWN change point `t0` with excess shift `d`:
regardless of pre-change history, `natCusum x k (t0 + n) >= n * d`. -/
theorem nat_cusum_linear_growth (x : Nat → Nat) (k d t0 : Nat)
    (hShift : ∀ t, t0 ≤ t → k + d ≤ x t) :
    ∀ n, n * d ≤ natCusum x k (t0 + n) := by
  intro n
  induction n with
  | zero => simp
  | succ n ih =>
    have hx := hShift (t0 + n) (Nat.le_add_right _ _)
    show (n + 1) * d ≤ natCusum x k (t0 + n) + x (t0 + n) - k
    rw [Nat.succ_mul]
    omega

/-- Exact ceiling division inequality in pure `Init`: for `1 <= d`,
`ceil(H / d) <= n <-> H <= n * d`. -/
private theorem ceil_div_le_iff (H n d : Nat) (hd : 1 ≤ d) :
    (H + d - 1) / d ≤ n ↔ H ≤ n * d := by
  constructor
  · intro hq
    have hdm := Nat.div_add_mod (H + d - 1) d
    have hmlt := Nat.mod_lt (H + d - 1) (by omega : 0 < d)
    have hmul : d * ((H + d - 1) / d) ≤ d * n := Nat.mul_le_mul_left d hq
    rw [Nat.mul_comm d n] at hmul
    omega
  · intro hle
    have hlt : H + d - 1 < (n + 1) * d := by
      rw [Nat.succ_mul]
      omega
    have hdiv : (H + d - 1) / d < n + 1 := by
      have hdm := Nat.div_add_mod (H + d - 1) d
      by_cases hge : n + 1 ≤ (H + d - 1) / d
      · have hm := Nat.mul_le_mul_left d hge
        rw [Nat.mul_comm d (n + 1)] at hm
        omega
      · omega
    omega

/-- **Exact Finite Post-Swap Ceiling Delay Bound:**
With positive excess shift `d >= 1` starting at unknown time `t0` and threshold `H`,
`natCusum` is guaranteed to alarm at or before `t0 + (H + d - 1) / d` (i.e. `ceil(H / d)`
probes, and at most `P * ceil(H / d)` user requests under probe period `P`). -/
theorem nat_cusum_exact_ceil_delay (x : Nat → Nat) (k d t0 H : Nat) (hd : 1 ≤ d)
    (hShift : ∀ t, t0 ≤ t → k + d ≤ x t) :
    H ≤ natCusum x k (t0 + (H + d - 1) / d) := by
  have h1 := nat_cusum_linear_growth x k d t0 hShift ((H + d - 1) / d)
  have h2 : H ≤ ((H + d - 1) / d) * d := (ceil_div_le_iff H ((H + d - 1) / d) d hd).mp (Nat.le_refl _)
  omega

/-- **Exposure-Window Request Bound:**
When one canary probe executes every `P` user requests, the post-swap exposure window
`P * ceil(H / d)` is bounded above by `P * H` for every `d >= 1` (and shrinks inversely
with drift magnitude `d`). -/
theorem cusum_exposure_window_bound (P H d : Nat) (hd : 1 ≤ d) :
    P * ((H + d - 1) / d) ≤ P * H := by
  apply Nat.mul_le_mul_left P
  have hle : H ≤ H * d := by
    cases d with
    | zero => omega
    | succ d' => rw [Nat.mul_succ]; omega
  exact (ceil_div_le_iff H H d hd).mpr hle

/-- **Exact `Upper == Lower` Sharpness of Ceiling Detection Delay:**
On an exact step-shift trace (`x t <= k` for `t < t0`, and `x t = k + d` for `t >= t0`),
`natCusum x k (t0 + n) = n * d` identically, so the alarm fires at `t0 + n` **if and only if**
`ceil(H / d) <= n`. Neither a single probe earlier can be guaranteed, nor a single probe later
is needed. -/
theorem nat_cusum_delay_sharp_iff (x : Nat → Nat) (k d t0 H n : Nat) (hd : 1 ≤ d)
    (hPre : ∀ t, t < t0 → x t ≤ k)
    (hPost : ∀ t, t0 ≤ t → x t = k + d) :
    H ≤ natCusum x k (t0 + n) ↔ (H + d - 1) / d ≤ n := by
  have hPreZero : ∀ m, m ≤ t0 → natCusum x k m = 0 := by
    intro m
    induction m with
    | zero => intro _; rfl
    | succ m ih =>
      intro hm
      have h1 := ih (by omega)
      have hx := hPre m (by omega)
      simp only [natCusum, h1]
      omega
  have hExact : ∀ r, natCusum x k (t0 + r) = r * d := by
    intro r
    induction r with
    | zero => simpa using hPreZero t0 (Nat.le_refl t0)
    | succ r ih =>
      have hx := hPost (t0 + r) (Nat.le_add_right t0 r)
      show natCusum x k (t0 + r) + x (t0 + r) - k = (r + 1) * d
      rw [ih, hx, Nat.succ_mul]
      omega
  rw [hExact n]
  exact (ceil_div_le_iff H n d hd).symm

/-- Signed Page-CUSUM associative max-plus canary step `W_t = max(0, W_{t-1} + llr_t)`. -/
def cusumStep (w llr : Int) : Int :=
  if 0 ≤ w + llr then w + llr else 0

/-- Iterated signed Page-CUSUM recursion over a list of LLR increments. -/
def cusumRun (w0 : Int) : List Int → Int
  | [] => w0
  | x :: xs => cusumRun (cusumStep w0 x) xs

private theorem cusumStep_ge_add (w llr : Int) : w + llr ≤ cusumStep w llr := by
  unfold cusumStep
  split <;> omega

private theorem cusumRun_mono (w1 w2 : Int) (hw : w1 ≤ w2) :
    ∀ xs : List Int, cusumRun w1 xs ≤ cusumRun w2 xs
  | [] => hw
  | x :: xs =>
    cusumRun_mono (cusumStep w1 x) (cusumStep w2 x)
      (by unfold cusumStep; split <;> split <;> omega) xs

private theorem cusumRun_append (w0 : Int) (xs ys : List Int) :
    cusumRun w0 (xs ++ ys) = cusumRun (cusumRun w0 xs) ys := by
  induction xs generalizing w0 with
  | nil => rfl
  | cons x xs ih => exact ih (cusumStep w0 x)

/-- Signed Page-CUSUM stays identically 0 under non-positive null LLR increments. -/
theorem cusum_int_quiet_under_null (xs : List Int) (hNull : ∀ x ∈ xs, x ≤ 0) :
    cusumRun 0 xs = 0 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have hx : x ≤ 0 := hNull x (List.mem_cons_self ..)
    have hstep : cusumStep 0 x = 0 := by
      unfold cusumStep
      split <;> omega
    simp only [cusumRun, hstep]
    exact ih (fun y hy => hNull y (List.mem_cons_of_mem x hy))

/-- **Bounded Post-Swap Detection Delay for Signed Page-CUSUM (`V9-M38` Main Fix #3b):**
Starting from ANY non-negative pre-swap CUSUM state `w0 >= 0` (even `w0 = 0` after an
arbitrarily long quiet period), if a silent upstream swap induces `xs.length` consecutive
canary probes each yielding log-likelihood-ratio `>= delta` (`delta >= 0`), then
`cusumRun w0 xs >= w0 + xs.length * delta`. -/
theorem cusum_post_swap_bounded_delay (w0 δ : Int) (hw0 : 0 ≤ w0) (hδ : 0 ≤ δ) :
    ∀ xs : List Int, (∀ x ∈ xs, δ ≤ x) →
      w0 + (xs.length : Int) * δ ≤ cusumRun w0 xs
  | [], _ => by
    simp [cusumRun]
  | x :: xs, hxs => by
    have hx : δ ≤ x := hxs x (List.mem_cons_self ..)
    have hstep : w0 + δ ≤ cusumStep w0 x := by
      have h1 := cusumStep_ge_add w0 x
      omega
    have hnext := cusum_post_swap_bounded_delay (w0 + δ) δ (by omega) hδ xs
      (fun y hy => hxs y (List.mem_cons_of_mem x hy))
    have hmono := cusumRun_mono (w0 + δ) (cusumStep w0 x) hstep xs
    simp only [cusumRun, List.length_cons]
    have hcast : ((xs.length + 1 : Nat) : Int) = (xs.length : Int) + 1 := by omega
    rw [hcast, Int.add_mul, Int.one_mul]
    omega

/-- Prefix list of shifted integer increments `[(x 0 : Int) - k, ..., (x (n-1) : Int) - k]`. -/
def shiftedIncrements (x : Nat → Nat) (k : Nat) : Nat → List Int
  | 0 => []
  | n + 1 => shiftedIncrements x k n ++ [(x n : Int) - (k : Int)]

/-- **Exact Unification Bridge (Nat-CUSUM == Signed Int Page-CUSUM):**
The one-sided `Nat`-CUSUM `natCusum x k n` is algebraically identical to signed Page-CUSUM
`cusumRun 0` fed the shifted increments `(x t : Int) - (k : Int)`. -/
theorem natCusum_eq_intCusum (x : Nat → Nat) (k n : Nat) :
    (natCusum x k n : Int) = cusumRun 0 (shiftedIncrements x k n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [shiftedIncrements, cusumRun_append, ← ih]
    simp only [cusumRun, natCusum, cusumStep]
    split <;> omega

/-- Quiet-then-gross-swap trace (`k = 3`, swap at `t0 = 5`, shift `d = 6`). -/
def traceGrossSwap : Nat → Nat := fun t => if t < 5 then 2 else 9

/-- Quiet-then-subtle-shift trace (`k = 3`, swap at `t0 = 3`, exact shift `d = 2`). -/
def traceSubtleShift : Nat → Nat := fun t => if t < 3 then 3 else 5

/-- **Realizability Witness #1 for Unified CUSUM:**
1. `traceGrossSwap` stays 0 through `t = 5` and crosses `H = 10` at `t = 7` (delay 2 = `ceil(10/6)`).
2. Signed Page-CUSUM stays 0 during a negative-LLR quiet period `[-3, -3, -3]` and hits `H = 20`
   in 5 post-swap probes of `llr = 4`. -/
theorem w_cusum_fix_witness_1 :
    natCusum traceGrossSwap 3 5 = 0 ∧
    10 ≤ natCusum traceGrossSwap 3 7 ∧
    cusumRun 0 [-3, -3, -3] = 0 ∧
    cusumRun 0 [-3, -3, -3, 4, 4, 4, 4, 4] = 20 := by
  decide

/-- **Realizability Witness #2 for Unified CUSUM (Exact `Upper == Lower` Tightness):**
`traceSubtleShift` (`k = 3, d = 2, H = 10, t0 = 3`) has exact tight delay `T* = ceil(10/2) = 5`:
quiet at `t = 3` (`0`), strictly below threshold at `t = 7` (`8 < 10`), and attains exact
equality `10` at `t = 8`; simultaneously matching `cusumRun` via `natCusum_eq_intCusum`. -/
theorem w_cusum_fix_witness_2 :
    natCusum traceSubtleShift 3 3 = 0 ∧
    natCusum traceSubtleShift 3 7 = 8 ∧
    natCusum traceSubtleShift 3 8 = 10 ∧
    cusumRun 0 (shiftedIncrements traceSubtleShift 3 8) = 10 := by
  decide

end UnifiedCUSUM

/-! ## Section 5: Anytime-Valid Ville Supermartingale E-Process (Stochastic Null Jitter) -/

section VilleSupermartingale

/-- Exact probability-weighted stopped wealth sum over all `2^t` binary canary trajectories
under null mismatch rate `p0 = a / b` (`a <= b`), scaling denominator `S`, multipliers `m0, m1`,
and alarm threshold `K` (`E_t >= K` iff `K * S^t <= W_t`). -/
def stoppedWealthSum (a b S m0 m1 K : Nat) : Nat → Nat → Nat → Nat
  | 0, w, _ => w
  | t + 1, w, scalePow =>
    if K * scalePow ≤ w then
      w * (b * S) ^ (t + 1)
    else
      a * stoppedWealthSum a b S m0 m1 K t (w * m1) (scalePow * S) +
      (b - a) * stoppedWealthSum a b S m0 m1 K t (w * m0) (scalePow * S)

/-- Exact unnormalized null measure (`× b^t`) of trajectories hitting the Ville alarm `E_t >= K`
at or before horizon `t` under continuous optional stopping. -/
def alarmMeasure (a b S m0 m1 K : Nat) : Nat → Nat → Nat → Nat
  | 0, w, scalePow => if K * scalePow ≤ w then 1 else 0
  | t + 1, w, scalePow =>
    if K * scalePow ≤ w then
      b ^ (t + 1)
    else
      a * alarmMeasure a b S m0 m1 K t (w * m1) (scalePow * S) +
      (b - a) * alarmMeasure a b S m0 m1 K t (w * m0) (scalePow * S)

private theorem stoppedWealthSum_le (a b S m0 m1 K : Nat)
    (hSuper : a * m1 + (b - a) * m0 ≤ b * S) :
    ∀ t w scalePow, stoppedWealthSum a b S m0 m1 K t w scalePow ≤ w * (b * S) ^ t
  | 0, w, _ => by simp [stoppedWealthSum]
  | t + 1, w, scalePow => by
    unfold stoppedWealthSum
    split
    · exact Nat.le_refl _
    · have ih1 := stoppedWealthSum_le a b S m0 m1 K hSuper t (w * m1) (scalePow * S)
      have ih0 := stoppedWealthSum_le a b S m0 m1 K hSuper t (w * m0) (scalePow * S)
      have hsum :
          a * stoppedWealthSum a b S m0 m1 K t (w * m1) (scalePow * S) +
          (b - a) * stoppedWealthSum a b S m0 m1 K t (w * m0) (scalePow * S) ≤
          a * (w * m1 * (b * S) ^ t) + (b - a) * (w * m0 * (b * S) ^ t) :=
        Nat.add_le_add (Nat.mul_le_mul_left a ih1) (Nat.mul_le_mul_left (b - a) ih0)
      have hfactor :
          a * (w * m1 * (b * S) ^ t) + (b - a) * (w * m0 * (b * S) ^ t) =
          w * (a * m1 + (b - a) * m0) * (b * S) ^ t := by
        have e1 : a * (w * m1 * (b * S) ^ t) = w * (a * m1) * (b * S) ^ t := by
          calc
            a * (w * m1 * (b * S) ^ t)
                = a * (w * m1) * (b * S) ^ t := (Nat.mul_assoc a (w * m1) _).symm
            _ = w * (a * m1) * (b * S) ^ t := by rw [Nat.mul_left_comm]
        have e2 : (b - a) * (w * m0 * (b * S) ^ t) = w * ((b - a) * m0) * (b * S) ^ t := by
          calc
            (b - a) * (w * m0 * (b * S) ^ t)
                = (b - a) * (w * m0) * (b * S) ^ t := (Nat.mul_assoc (b - a) (w * m0) _).symm
            _ = w * ((b - a) * m0) * (b * S) ^ t := by rw [Nat.mul_left_comm]
        rw [e1, e2, ← Nat.add_mul, ← Nat.mul_add]
      have hbound : w * (a * m1 + (b - a) * m0) * (b * S) ^ t ≤ w * (b * S) ^ (t + 1) := by
        calc
          w * (a * m1 + (b - a) * m0) * (b * S) ^ t
              ≤ w * (b * S) * (b * S) ^ t :=
                Nat.mul_le_mul_right _ (Nat.mul_le_mul_left w hSuper)
          _ = w * ((b * S) * (b * S) ^ t) := Nat.mul_assoc _ _ _
          _ = w * (b * S) ^ (t + 1) := by rw [Nat.pow_succ, Nat.mul_comm (b * S)]
      exact Nat.le_trans hsum (hfactor ▸ hbound)

private theorem alarmMeasure_mul_le_stoppedWealthSum (a b S m0 m1 K : Nat) :
    ∀ t w scalePow,
      K * scalePow * S ^ t * alarmMeasure a b S m0 m1 K t w scalePow ≤
        stoppedWealthSum a b S m0 m1 K t w scalePow
  | 0, w, scalePow => by
    unfold alarmMeasure stoppedWealthSum
    split
    · rename_i h
      simpa using h
    · simp
  | t + 1, w, scalePow => by
    unfold alarmMeasure stoppedWealthSum
    split
    · rename_i h
      have hpow : S ^ (t + 1) * b ^ (t + 1) = (b * S) ^ (t + 1) := by
        rw [← Nat.mul_pow, Nat.mul_comm S b]
      calc
        K * scalePow * S ^ (t + 1) * b ^ (t + 1)
            = K * scalePow * (S ^ (t + 1) * b ^ (t + 1)) := Nat.mul_assoc _ _ _
        _ = K * scalePow * (b * S) ^ (t + 1) := by rw [hpow]
        _ ≤ w * (b * S) ^ (t + 1) := Nat.mul_le_mul_right _ h
    · have ih1 := alarmMeasure_mul_le_stoppedWealthSum a b S m0 m1 K t (w * m1) (scalePow * S)
      have ih0 := alarmMeasure_mul_le_stoppedWealthSum a b S m0 m1 K t (w * m0) (scalePow * S)
      have hPowS : K * scalePow * S ^ (t + 1) = K * (scalePow * S) * S ^ t := by
        rw [Nat.pow_succ, Nat.mul_comm (S ^ t) S]
        simp only [Nat.mul_assoc]
      rw [hPowS, Nat.mul_add]
      have h1 :
          K * (scalePow * S) * S ^ t * (a * alarmMeasure a b S m0 m1 K t (w * m1) (scalePow * S)) =
          a * (K * (scalePow * S) * S ^ t * alarmMeasure a b S m0 m1 K t (w * m1) (scalePow * S)) := by
        rw [Nat.mul_left_comm]
      have h0 :
          K * (scalePow * S) * S ^ t * ((b - a) * alarmMeasure a b S m0 m1 K t (w * m0) (scalePow * S)) =
          (b - a) * (K * (scalePow * S) * S ^ t * alarmMeasure a b S m0 m1 K t (w * m0) (scalePow * S)) := by
        rw [Nat.mul_left_comm]
      rw [h1, h0]
      exact Nat.add_le_add (Nat.mul_le_mul_left a ih1) (Nat.mul_le_mul_left (b - a) ih0)

/-- **Anytime-Valid Ville False-Alarm Bound (`V9-M38` Main Fix #4):**
Under stochastic null canary mismatch rate `p0 = a / b` and any nonnegative supermartingale
multipliers satisfying `a * m1 + (b - a) * m0 <= b * S` (`S > 0`), for EVERY finite horizon `T`:
`K * alarmMeasure a b S m0 m1 K T 1 1 <= b ^ T`,
i.e. `P_{H0}(∃ t <= T, E_t >= K) <= 1 / K` with zero Bonferroni degradation in `T`. -/
theorem ville_canary_false_alarm_bound (a b S m0 m1 K T : Nat) (hS : 0 < S)
    (hSuper : a * m1 + (b - a) * m0 ≤ b * S) :
    K * alarmMeasure a b S m0 m1 K T 1 1 ≤ b ^ T := by
  have h1 := alarmMeasure_mul_le_stoppedWealthSum a b S m0 m1 K T 1 1
  have h2 := stoppedWealthSum_le a b S m0 m1 K hSuper T 1 1
  have htrans := Nat.le_trans h1 h2
  simp only [Nat.mul_one, Nat.one_mul] at htrans
  have hpow : (b * S) ^ T = b ^ T * S ^ T := Nat.mul_pow b S T
  rw [hpow] at htrans
  have hcomm : K * S ^ T * alarmMeasure a b S m0 m1 K T 1 1 =
      (K * alarmMeasure a b S m0 m1 K T 1 1) * S ^ T := by
    rw [Nat.mul_right_comm]
  rw [hcomm] at htrans
  exact Nat.le_of_mul_le_mul_right htrans (Nat.pow_pos hS)

/-- **Exact `Upper == Lower` Sharpness of Ville's Inequality:**
For every `a >= 1, K >= 2, S >= 1` with `b = a * K`, the all-or-nothing martingale
(`m0 = 0, m1 = K * S`) satisfies the supermartingale condition with equality AND attains
exact equality `K * alarmMeasure = b ^ 1` (`P_{H0}(E_1 >= K) = 1 / K`). Thus Ville's `1/K`
bound cannot be uniformly improved. -/
theorem ville_bound_tight_equality (a K S : Nat) (hK : 2 ≤ K) (hS : 1 ≤ S) :
    let b := a * K
    a * (K * S) + (b - a) * 0 ≤ b * S ∧
    K * alarmMeasure a b S 0 (K * S) K 1 1 1 = b ^ 1 := by
  dsimp only
  constructor
  · rw [Nat.mul_zero, Nat.add_zero, Nat.mul_assoc]
    exact Nat.le_refl _
  · unfold alarmMeasure
    have hnot : ¬ (K * 1 ≤ 1) := by omega
    simp only [hnot, ↓reduceIte]
    unfold alarmMeasure
    have hpos : 0 < K * S := Nat.mul_pos (by omega) (by omega)
    have hhit : K * (1 * S) ≤ 1 * (K * S) := by
      simp only [Nat.one_mul]
      exact Nat.le_refl _
    have hmiss : ¬ (K * (1 * S) ≤ 1 * 0) := by
      simp only [Nat.one_mul, Nat.mul_zero]
      omega
    simp only [hhit, hmiss, ↓reduceIte, Nat.mul_one, Nat.mul_zero, Nat.add_zero, Nat.pow_one]
    exact Nat.mul_comm K a

/-- Recursive E-process wealth numerator along a concrete mismatch trajectory (`true` = mismatch). -/
def eprocessWealth (m0 m1 : Nat) : Nat → List Bool → Nat
  | w, [] => w
  | w, true :: bs => eprocessWealth m0 m1 (w * m1) bs
  | w, false :: bs => eprocessWealth m0 m1 (w * m0) bs

/-- **Geometric Post-Swap E-Process Growth:**
Along `n` consecutive post-swap anchor mismatches (`List.replicate n true`), the integer
E-process wealth numerator grows geometrically to `w0 * m1 ^ n`. Consequently, whenever
`K * S ^ n <= w0 * m1 ^ n`, the Ville alarm fires within `n` probes. -/
theorem eprocess_post_swap_wealth_growth (m0 m1 w0 n : Nat) :
    eprocessWealth m0 m1 w0 (List.replicate n true) = w0 * m1 ^ n := by
  induction n generalizing w0 with
  | zero => simp [eprocessWealth]
  | succ n ih =>
    simp only [List.replicate_succ, eprocessWealth]
    rw [ih (w0 * m1), Nat.mul_assoc, ← Nat.pow_succ']

/-- Dual-channel quarantine fusion: quarantine fires iff EITHER `natCusum >= H` OR Ville fires. -/
def dualQuarantine (cusumVal H : Nat) (villeFlag : Bool) : Bool :=
  decide (H ≤ cusumVal) || villeFlag

/-- **Dual-Channel Quarantine Soundness & Speed:**
1. Under bounded null jitter (`x t <= k`, `1 <= H`), CUSUM contributes zero false alarms so
   `dualQuarantine` equals `villeFlag` identically (zero inflation above Ville's `<= 1/K` bound).
2. After a post-swap shift (`d >= 1`), `dualQuarantine` is guaranteed `true` by `t0 + ceil(H / d)`
   regardless of `villeFlag`. -/
theorem dual_quarantine_sound_and_fast (x : Nat → Nat) (k H : Nat) (hH : 1 ≤ H) :
    ((∀ t, x t ≤ k) → ∀ n vf, dualQuarantine (natCusum x k n) H vf = vf) ∧
    (∀ d t0, 1 ≤ d → (∀ t, t0 ≤ t → k + d ≤ x t) →
      ∀ vf, dualQuarantine (natCusum x k (t0 + (H + d - 1) / d)) H vf = true) := by
  constructor
  · intro hNull n vf
    have hlt := (cusum_quiet_under_null x k hNull).2 H n hH
    have hnot : ¬ (H ≤ natCusum x k n) := by omega
    simp [dualQuarantine, hnot]
  · intro d t0 hd hShift vf
    have hge := nat_cusum_exact_ceil_delay x k d t0 H hd hShift
    simp [dualQuarantine, hge]

/-- **Realizability Witness #1 for Ville E-Process (`p0 = 1/10, p1 = 1/2, K = 20, T = 4`):**
Exact supermartingale condition `1*50 + 9*5 = 95 <= 100`, exact null stopping measure
`118 / 10000 = 1.18% <= 5.0%` (`20 * 118 = 2360 <= 10^4`), and 2 consecutive post-swap
mismatches immediately cross `K = 20` (`50^2 = 2500 >= 20 * 10^2 = 2000`). -/
theorem w_ville_fix_witness_1 :
    1 * 50 + (10 - 1) * 5 ≤ 10 * 10 ∧
    alarmMeasure 1 10 10 5 50 20 4 1 1 = 118 ∧
    20 * alarmMeasure 1 10 10 5 50 20 4 1 1 ≤ 10 ^ 4 ∧
    20 * 10 ^ 2 ≤ eprocessWealth 5 50 1 (List.replicate 2 true) := by
  decide

/-- **Realizability Witness #2 for Ville E-Process (`p0 = 1/20, p1 = 1/2, K = 50, T = 3` + Sharpness):**
Exact supermartingale `1*200 + 19*10 = 390 <= 400`, exact null stopping measure
`58 / 8000 = 0.725% <= 2.0%` (`50 * 58 = 2900 <= 20^3`), 2-probe post-swap crossing
(`200^2 = 40000 >= 50 * 20^2 = 20000`), and exact Ville tightness instance `10 * 1 = 10^1`. -/
theorem w_ville_fix_witness_2 :
    1 * 200 + (20 - 1) * 10 ≤ 20 * 20 ∧
    alarmMeasure 1 20 20 10 200 50 3 1 1 = 58 ∧
    50 * alarmMeasure 1 20 20 10 200 50 3 1 1 ≤ 20 ^ 3 ∧
    50 * 20 ^ 2 ≤ eprocessWealth 10 200 1 (List.replicate 2 true) ∧
    10 * alarmMeasure 1 10 10 0 100 10 1 1 1 = 10 ^ 1 := by
  decide

end VilleSupermartingale

end Jubilee.V9.M38

/-! ## Axiom Verification Block (Standard Kernel Axioms Only) -/

#print axioms Jubilee.V9.M38.rot90_preserves_normSq
#print axioms Jubilee.V9.M38.rot90_preserves_dot
#print axioms Jubilee.V9.M38.upstream_drift_dual_failure_and_norm_blind
#print axioms Jubilee.V9.M38.swapAxes_preserves_normSq_and_dot
#print axioms Jubilee.V9.M38.silent_swap_ellipsoid_flips_both
#print axioms Jubilee.V9.M38.canary_quiet
#print axioms Jubilee.V9.M38.canary_complete_iff
#print axioms Jubilee.V9.M38.canary_blind_off_anchor
#print axioms Jubilee.V9.M38.matVec_stdBasis
#print axioms Jubilee.V9.M38.matVec_linComb
#print axioms Jubilee.V9.M38.spanning_canary_linear_subspace
#print axioms Jubilee.V9.M38.spanning_canary_linear_iff
#print axioms Jubilee.V9.M38.spanning_canary_linear
#print axioms Jubilee.V9.M38.spanning_canary_linear_2d
#print axioms Jubilee.V9.M38.non_spanning_linear_blind_wall
#print axioms Jubilee.V9.M38.w_spanning_fix_witness_1
#print axioms Jubilee.V9.M38.w_spanning_fix_witness_2
#print axioms Jubilee.V9.M38.canary_tenant_independent
#print axioms Jubilee.V9.M38.tombstone_anti_resurrection
#print axioms Jubilee.V9.M38.canary_perm_invariant
#print axioms Jubilee.V9.M38.quarantine_zero_ood_accept
#print axioms Jubilee.V9.M38.quarantine_preserves_safety_dominance
#print axioms Jubilee.V9.M38.w_tenant_quarantine_witness_1
#print axioms Jubilee.V9.M38.w_tenant_quarantine_witness_2
#print axioms Jubilee.V9.M38.cusum_quiet_under_null
#print axioms Jubilee.V9.M38.cusum_sub_slack_blind_wall
#print axioms Jubilee.V9.M38.nat_cusum_linear_growth
#print axioms Jubilee.V9.M38.nat_cusum_exact_ceil_delay
#print axioms Jubilee.V9.M38.cusum_exposure_window_bound
#print axioms Jubilee.V9.M38.nat_cusum_delay_sharp_iff
#print axioms Jubilee.V9.M38.cusum_int_quiet_under_null
#print axioms Jubilee.V9.M38.cusum_post_swap_bounded_delay
#print axioms Jubilee.V9.M38.natCusum_eq_intCusum
#print axioms Jubilee.V9.M38.w_cusum_fix_witness_1
#print axioms Jubilee.V9.M38.w_cusum_fix_witness_2
#print axioms Jubilee.V9.M38.ville_canary_false_alarm_bound
#print axioms Jubilee.V9.M38.ville_bound_tight_equality
#print axioms Jubilee.V9.M38.eprocess_post_swap_wealth_growth
#print axioms Jubilee.V9.M38.dual_quarantine_sound_and_fast
#print axioms Jubilee.V9.M38.w_ville_fix_witness_1
#print axioms Jubilee.V9.M38.w_ville_fix_witness_2
