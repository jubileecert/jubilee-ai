/-!
# V9-M29 — RLVR Score-Scale Shift, CompactOOD Conformal Shattering and the
# Monotone-Invariant Rank Recalibration Gate (Domain F5, Stage-2 miner 29 / 42)

Pure `Init`, Lean 4.36.0, `-DwarningAsError=true`, `autoImplicit false`.
No proof holes, no added postulates, no kernel-bypassing evaluation, no foreign
implementations. The closing block prints the axiom footprint of every public result.

Fuses Claude Stage-1 seed F5-B5 (`rankAccept_invariant`, fixed-radius countermodel,
non-monotone wall) with Track-B Stage-1 seed F5-B07 (conformal shattering, `1/rho^2`
contraction leak, drift envelope), restated over `Int` so no Mathlib is needed.

* §1 Order basics (`StrictMonoI`, order-embedding characterisation).
* §2 Obstructions: fixed thresholds under RLVR rescaling, conformal shattering,
  subspace-contraction radius leak, stale-calibration wall.
* §3 Fix: rank / order-statistic acceptance. Invariant under EXACTLY the strictly
  monotone rescalings (`rankAccept_invariant_iff`), with the sharp non-monotone wall.
* §4 Finite-sample rank coverage: exactly `N + 1 - k` of `N` distinct calibration
  scores pass (Upper == Lower), `k!` order invariance, Hot == Cold excision, tie wall.
* §5 Drift-certified spectral envelope `T / rho^2`, its sharpness (least constant), and
  the rank-collapse wall (`rho = 0`: no finite constant is sound).
* §6 Trunk-digest-pinned gate: fail-closed on digest change, SAFETY veto dominance,
  and `compact_ood_drift_envelope` (pinned recalibration restores exact coverage).
* §7 Concrete realizability witnesses (at least two per fix).

Scope (Proverbs 30): every statement is about the finite integer models defined here.
Probabilistic coverage needs exchangeability of live traffic with the commons
calibration set; that is NOT proved here and is `[UNMEASURED - ABSTAIN]` on live
multi-GPU hardware, as is every real-checkpoint drift constant `rho`.
-/

set_option autoImplicit false

namespace V9M29

/-! ## §1 Order basics -/

/-- Strict monotonicity of an integer score map (a post-training rescale). -/
def StrictMonoI (φ : Int → Int) : Prop := ∀ a b, a < b → φ a < φ b

/-- Squares are non-negative over `Int` (core has no such lemma). -/
theorem sq_nonneg_int (a : Int) : 0 ≤ a * a := by
  rcases Int.le_total 0 a with h | h
  · exact Int.mul_nonneg h h
  · have := Int.mul_nonneg (Int.neg_nonneg_of_nonpos h) (Int.neg_nonneg_of_nonpos h)
    rwa [Int.neg_mul_neg] at this

theorem le_iff_of_strictMono (φ : Int → Int) (hφ : StrictMonoI φ) (a b : Int) :
    a ≤ b ↔ φ a ≤ φ b := by
  constructor
  · intro hab
    rcases Int.lt_or_eq_of_le hab with hlt | heq
    · exact Int.le_of_lt (hφ a b hlt)
    · rw [heq]; exact Int.le_refl _
  · intro hφab
    apply Int.not_lt.mp
    intro hba
    have := hφ b a hba
    omega

/-- On `Int`, strictly monotone = order embedding. -/
theorem strictMono_iff_orderEmb (φ : Int → Int) :
    StrictMonoI φ ↔ ∀ a b, a ≤ b ↔ φ a ≤ φ b := by
  constructor
  · intro hφ a b
    exact le_iff_of_strictMono φ hφ a b
  · intro h a b hab
    apply Int.not_le.mp
    intro hba
    have := (h b a).mpr hba
    omega

theorem triple_strictMono : StrictMonoI (fun z => 3 * z) := by
  intro a b h; show 3 * a < 3 * b; omega

theorem affine_strictMono : StrictMonoI (fun z => 2 * z + 5) := by
  intro a b h; show 2 * a + 5 < 2 * b + 5; omega

/-! ## §2 Obstructions -/

/-- Fixed-threshold acceptance (threshold calibrated once on trunk v1). -/
def fixedAccept (r sx : Int) : Bool := decide (sx ≤ r)

/-- **Countermodel (Claude F5-B5).** RL sharpening triples the score scale: an
in-distribution point passing the v1 threshold is rejected by the stale threshold. -/
theorem fixed_radius_countermodel :
    fixedAccept 10 8 = true ∧ fixedAccept 10 (3 * 8) = false := by decide

/-- **Obstruction (general).** EVERY non-negative fixed threshold `r` is voided by some
strictly monotone rescale: each in-distribution score `1 ≤ s ≤ r` is rejected after the
scale change `z ↦ (r + 1) z` (adapter starvation). -/
theorem scale_shift_breaks_fixed_threshold (r s : Int) (hr : 0 ≤ r) (hs : 1 ≤ s)
    (hsr : s ≤ r) :
    StrictMonoI (fun z => (r + 1) * z) ∧ fixedAccept r s = true ∧
      fixedAccept r ((r + 1) * s) = false := by
  refine ⟨?_, ?_, ?_⟩
  · intro a b h
    exact Int.mul_lt_mul_of_pos_left h (by omega)
  · simp [fixedAccept, hsr]
  · have h1 : r * 1 ≤ r * s := Int.mul_le_mul_of_nonneg_left hs hr
    have h2 : (r + 1) * s = r * s + s := by grind
    simp only [fixedAccept, decide_eq_false_iff_not]
    omega

/-- **Obstruction (dual direction).** Every OOD score `s > r` is let through the stale
threshold by the strictly monotone downward shift `z ↦ z - (s - r)`. -/
theorem scale_shift_leaks_ood (r s : Int) (h : r < s) :
    StrictMonoI (fun z => z - (s - r)) ∧ fixedAccept r s = false ∧
      fixedAccept r (s - (s - r)) = true := by
  refine ⟨?_, ?_, ?_⟩
  · intro a b hab; show a - (s - r) < b - (s - r); omega
  · simp only [fixedAccept, decide_eq_false_iff_not]; omega
  · simp only [fixedAccept, decide_eq_true_eq]; omega

/-- **Conformal shattering (Track-B F5-B07).** If post-RLVR test scores all lie strictly
above the stale v1 quantile `tau`, the stale gate covers none of them. -/
theorem conformal_shift_zero_coverage (test : List Int) (tau : Int)
    (h : ∀ t ∈ test, tau < t) :
    (test.filter (fun t => decide (t ≤ tau))).length = 0 := by
  have : test.filter (fun t => decide (t ≤ tau)) = [] := by
    rw [List.filter_eq_nil_iff]
    intro t ht
    have := h t ht
    simp only [decide_eq_true_eq]
    omega
  rw [this]; rfl

/-- Squared Euclidean norm on the 2-D integer model space (`P = I`, `T = 1`). -/
def nsq (c : Int × Int) : Int := c.1 * c.1 + c.2 * c.2

/-- Contraction of a subspace by `rho = 1 / k`, exact on the `k`-lattice. -/
def contractK (k : Int) (c : Int × Int) : Int × Int := (c.1 / k, c.2 / k)

theorem contractK_lattice (k a b : Int) (hk : k ≠ 0) :
    contractK k (k * a, k * b) = (a, b) := by
  simp [contractK, Int.mul_ediv_cancel_left _ hk]

/-- **Subspace-contraction radius leak (Track-B F5-B07, general).** Under contraction by
`rho = 1/k` (`k ≥ 2`), the stale gate `nsq (Φ c) ≤ R^2` (outer radius `T R^2 = R^2`)
passes the vector `c = (k R, 0)` whose true squared norm is `k^2 R^2 > R^2`:
the certified outer radius is silently inflated by exactly `1 / rho^2 = k^2`. -/
theorem subspace_contraction_radius_leak (k R : Int) (hk : 2 ≤ k) (hR : 1 ≤ R) :
    nsq (contractK k (k * R, k * 0)) ≤ R * R ∧
      nsq (k * R, k * 0) = (k * k) * (R * R) ∧
      R * R < nsq (k * R, k * 0) := by
  have hk0 : k ≠ 0 := by omega
  have hc : contractK k (k * R, k * 0) = (R, 0) := contractK_lattice k R 0 hk0
  have hn : nsq (k * R, k * 0) = (k * k) * (R * R) := by simp only [nsq]; grind
  refine ⟨?_, hn, ?_⟩
  · rw [hc]; simp [nsq]
  · rw [hn]
    have hkk : 2 * 2 ≤ k * k := Int.mul_le_mul hk hk (by omega) (by omega)
    have hRR : 1 * 1 ≤ R * R := Int.mul_le_mul hR hR (by omega) (by omega)
    have h4 : 4 * (R * R) ≤ (k * k) * (R * R) :=
      Int.mul_le_mul_of_nonneg_right (by omega) (by omega)
    omega

/-- Track-B concrete numbers: `rho = 1/2`, `R = 2`; the stale gate passes a vector of
squared norm `16` against a certified outer radius of `4`. -/
theorem contraction_leak_witness :
    nsq (contractK 2 (4, 0)) ≤ 2 * 2 ∧ 2 * 2 < nsq (4, 0) ∧ nsq (4, 0) = 16 := by
  decide

/-! ## §3 Fix: rank / order-statistic acceptance -/

/-- Rank acceptance: accept iff at least `m` calibration scores are `≥` the query's. -/
def rankAccept (cal : List Int) (m : Nat) (sx : Int) : Bool :=
  decide (m ≤ (cal.filter (fun c => decide (sx ≤ c))).length)

/-- **Fix (Claude F5-B5).** Rank acceptance recalibrated on the commons set scored by
the NEW trunk is invariant under every strictly monotone score rescale. -/
theorem rankAccept_invariant (φ : Int → Int) (hφ : StrictMonoI φ) (cal : List Int)
    (m : Nat) (sx : Int) : rankAccept (cal.map φ) m (φ sx) = rankAccept cal m sx := by
  unfold rankAccept
  rw [List.filter_map, List.length_map]
  have hfun : ((fun c => decide (φ sx ≤ c)) ∘ φ) = (fun c => decide (sx ≤ c)) := by
    funext c
    simp only [Function.comp]
    exact decide_eq_decide.mpr (le_iff_of_strictMono φ hφ sx c).symm
  rw [hfun]

/-- **Sharp characterisation (Upper == Lower).** A score rescale preserves every rank
verdict, for every calibration list, threshold and query, IFF it is strictly monotone. -/
theorem rankAccept_invariant_iff (φ : Int → Int) :
    (∀ (cal : List Int) (m : Nat) (sx : Int),
        rankAccept (cal.map φ) m (φ sx) = rankAccept cal m sx) ↔ StrictMonoI φ := by
  constructor
  · intro h
    rw [strictMono_iff_orderEmb]
    intro a b
    have hab := h [b] 1 a
    by_cases h1 : a ≤ b <;> by_cases h2 : φ a ≤ φ b <;>
      simp [rankAccept, List.filter, h1, h2] at hab ⊢
  · intro hφ cal m sx
    exact rankAccept_invariant φ hφ cal m sx

/-- **Non-monotone wall (sharp, constructive).** Any rescale that is not strictly
monotone (a reordering by RLVR mode movement, or a saturating tie) makes the rank rule
pass a point that the v1 rule rejects: a single-point calibration set already exhibits
an OOD false-pass. Hence no rule reusing calibration scores is invariant to it. -/
theorem nonmonotone_shift_wall (φ : Int → Int) (hφ : ¬ StrictMonoI φ) :
    ∃ (cal : List Int) (sx : Int),
      rankAccept cal 1 sx = false ∧ rankAccept (cal.map φ) 1 (φ sx) = true := by
  have : ∃ a b, a < b ∧ φ b ≤ φ a := by
    apply Classical.byContradiction
    intro hne
    apply hφ
    intro a b hab
    apply Int.not_le.mp
    intro hle
    exact hne ⟨a, b, hab, hle⟩
  rcases this with ⟨a, b, hab, hle⟩
  refine ⟨[a], b, ?_, ?_⟩
  · have : ¬ b ≤ a := by omega
    simp [rankAccept, List.filter, this]
  · simp [rankAccept, List.filter, hle]

/-- Wall witnesses: (i) RLVR moves the mode (8 ↦ 20) and an in-distribution point is
rejected; (ii) entropy-collapse saturation `min z 10` (monotone but NOT strict) passes
an OOD point (12 against calibration {11}). -/
theorem nonmonotone_shift_witnesses :
    (rankAccept [3, 8, 9] 2 8 = true ∧
      rankAccept ([3, 8, 9].map (fun z => if z = 8 then 20 else z)) 2 20 = false) ∧
    (rankAccept [11] 1 12 = false ∧
      rankAccept ([11].map (fun z => if z ≤ 10 then z else 10)) 1
        ((fun z : Int => if z ≤ 10 then z else 10) 12) = true) := by decide

/-- **Stale-calibration wall.** Scoring the query with the NEW trunk but keeping the OLD
calibration scores rejects an in-distribution point after a `×3` rescale; calibration
and query must be scored by the same, pinned trunk. -/
theorem stale_calibration_wall :
    rankAccept [3, 8, 9, 10, 12] 3 8 = true ∧
      rankAccept [3, 8, 9, 10, 12] 3 (3 * 8) = false ∧
      rankAccept ([3, 8, 9, 10, 12].map (fun z => 3 * z)) 3 (3 * 8) = true := by decide

/-- Witnesses for `rankAccept_invariant`: two shifts, two calibration sets, one pass
and one fail verdict (non-vacuous). -/
theorem rank_witnesses :
    rankAccept ([3, 8, 9, 10, 12].map (fun z => 3 * z)) 3 (3 * 8) =
        rankAccept [3, 8, 9, 10, 12] 3 8 ∧
      rankAccept [3, 8, 9, 10, 12] 3 8 = true ∧
      rankAccept ([1, 4, 4, 6].map (fun z => 2 * z + 5)) 2 (2 * 5 + 5) =
        rankAccept [1, 4, 4, 6] 2 5 ∧
      rankAccept [1, 4, 4, 6] 2 5 = false :=
  ⟨rankAccept_invariant _ triple_strictMono _ _ _, by decide,
    rankAccept_invariant _ affine_strictMono _ _ _, by decide⟩

/-! ## §4 Finite-sample rank coverage, `k!` invariance, Hot == Cold -/

/-- **`k!` order invariance.** Rank verdicts depend only on the calibration multiset. -/
theorem rankAccept_perm {l l' : List Int} (h : l.Perm l') (m : Nat) (sx : Int) :
    rankAccept l m sx = rankAccept l' m sx := by
  unfold rankAccept
  rw [(h.filter _).length_eq]

/-- **Hot == Cold.** Excising a calibration score in place gives exactly the verdicts of
a cold rebuild from any list with the same multiset. -/
theorem hot_eq_cold_excise (l cold : List Int) (x : Int) (h : (l.erase x).Perm cold)
    (m : Nat) (sx : Int) : rankAccept (l.erase x) m sx = rankAccept cold m sx :=
  rankAccept_perm h m sx

/-- Number of calibration scores that pass the rank gate calibrated on themselves. -/
def cov (l : List Int) (k : Nat) : Nat := (l.filter (fun s => rankAccept l k s)).length

/-- Canonical rank scores `0, 1, ..., N - 1`. -/
def ranks (N : Nat) : List Int := (List.range N).map (fun i : Nat => (i : Int))

theorem count_ge_range (N i : Nat) :
    ((List.range N).filter (fun j => decide (i ≤ j))).length = N - i := by
  induction N with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.filter_append, List.length_append, ih]
    by_cases h : i ≤ n
    · simp [h]; omega
    · simp [h]; omega

theorem count_window_range (N k M : Nat) :
    ((List.range N).filter (fun i => decide (i + k ≤ M))).length = min N (M + 1 - k) := by
  induction N with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.filter_append, List.length_append, ih]
    by_cases h : n + k ≤ M
    · simp [h]; omega
    · simp [h]; omega

theorem rankAccept_ranks (N k i : Nat) (hk : 1 ≤ k) :
    rankAccept (ranks N) k (i : Int) = decide (i + k ≤ N) := by
  unfold rankAccept ranks
  rw [List.filter_map, List.length_map]
  have hfun : ((fun c => decide ((i : Int) ≤ c)) ∘ (fun j : Nat => (j : Int))) =
      (fun j => decide (i ≤ j)) := by
    funext j
    simp only [Function.comp]
    exact decide_eq_decide.mpr Int.ofNat_le
  rw [hfun, count_ge_range]
  exact decide_eq_decide.mpr (by omega)

theorem cov_perm {l l' : List Int} (h : l.Perm l') (k : Nat) : cov l k = cov l' k := by
  unfold cov
  have hf : (fun s => rankAccept l k s) = (fun s => rankAccept l' k s) := by
    funext s; exact rankAccept_perm h k s
  rw [hf, (h.filter _).length_eq]

theorem cov_map_strictMono (φ : Int → Int) (hφ : StrictMonoI φ) (l : List Int) (k : Nat) :
    cov (l.map φ) k = cov l k := by
  unfold cov
  rw [List.filter_map, List.length_map]
  have hf : ((fun s => rankAccept (l.map φ) k s) ∘ φ) = (fun s => rankAccept l k s) := by
    funext s
    simp only [Function.comp]
    exact rankAccept_invariant φ hφ l k s
  rw [hf]

theorem cov_ranks (N k : Nat) (hk : 1 ≤ k) : cov (ranks N) k = N + 1 - k := by
  unfold cov
  show (((List.range N).map (fun i : Nat => (i : Int))).filter
      (fun s => rankAccept (ranks N) k s)).length = N + 1 - k
  rw [List.filter_map, List.length_map]
  have hf : ((fun s => rankAccept (ranks N) k s) ∘ (fun i : Nat => (i : Int))) =
      (fun i => decide (i + k ≤ N)) := by
    funext i
    simp only [Function.comp]
    exact rankAccept_ranks N k i hk
  rw [hf, count_window_range]
  omega

/-- **Finite-sample rank coverage, exact (Upper == Lower).** For ANY calibration list
whose scores are distinct (a permutation of a strictly monotone image of `0..N-1`) and
any rank threshold `k ≥ 1`, exactly `N + 1 - k` of the `N` calibration scores pass. -/
theorem coverage_exact (φ : Int → Int) (hφ : StrictMonoI φ) (l : List Int) (N k : Nat)
    (hk : 1 ≤ k) (h : l.Perm ((ranks N).map φ)) : cov l k = N + 1 - k := by
  rw [cov_perm h, cov_map_strictMono φ hφ, cov_ranks N k hk]

/-- **Target coverage.** For any target count `q ≤ N` the threshold `k = N + 1 - q`
passes exactly `q` distinct calibration scores (e.g. `q = ⌈(1 - α) N⌉`). -/
theorem coverage_target (φ : Int → Int) (hφ : StrictMonoI φ) (l : List Int) (N q : Nat)
    (hq : q ≤ N) (h : l.Perm ((ranks N).map φ)) : cov l (N + 1 - q) = q := by
  rw [coverage_exact φ hφ l N (N + 1 - q) (by omega) h]
  omega

/-- **Tie wall.** Exactness needs distinct scores: with ties (entropy collapse) the
gate over-passes (`3` instead of `3 + 1 - 2 = 2`). -/
theorem ties_break_exactness : cov [7, 7, 7] 2 = 3 ∧ 3 + 1 - 2 ≠ 3 := by decide

/-! ## §5 Drift-certified spectral envelope and its sharpness -/

/-- **Drift-certified spectral envelope (Track-B F5-B07, integerised).** Let the v2 gate
satisfy the spectral bound `nsqW w ≤ T · quadW w` and the post-RLVR map `Φ` satisfy the
lower bi-Lipschitz bound `rho^2 ‖c‖^2 ≤ ‖Φ c‖^2` with `rho^2 = num / den`. Then
`‖c‖^2 ≤ (T / rho^2) · quadW (Φ c)`, i.e. `num · ‖c‖^2 ≤ (den · T) · quadW (Φ c)`. -/
theorem spectral_drift_envelope {V W : Type} (nsqV : V → Int) (nsqW quadW : W → Int)
    (Φ : V → W) (T num den : Int) (hden : 0 ≤ den)
    (hSB : ∀ w, nsqW w ≤ T * quadW w)
    (hLower : ∀ c, num * nsqV c ≤ den * nsqW (Φ c)) :
    ∀ c, num * nsqV c ≤ (den * T) * quadW (Φ c) := by
  intro c
  have h1 := hLower c
  have h2 : den * nsqW (Φ c) ≤ den * (T * quadW (Φ c)) :=
    Int.mul_le_mul_of_nonneg_left (hSB (Φ c)) hden
  rw [Int.mul_assoc]
  omega

/-- **Envelope attained.** On the `k`-lattice the contraction `rho = 1/k` meets the
envelope `‖c‖^2 ≤ k^2 ‖Φ c‖^2` with equality at every point. -/
theorem drift_envelope_sharp (k a b : Int) (hk : k ≠ 0) :
    nsq (k * a, k * b) = (k * k) * nsq (contractK k (k * a, k * b)) := by
  rw [contractK_lattice k a b hk]
  simp only [nsq]
  grind

/-- **Least constant.** No constant below `1 / rho^2 = k^2` certifies the contracted
gate: `T / rho^2` is optimal (Upper == Lower). -/
theorem envelope_least (k C : Int) (hk : k ≠ 0)
    (h : ∀ a b : Int, nsq (k * a, k * b) ≤ C * nsq (contractK k (k * a, k * b))) :
    k * k ≤ C := by
  have h1 := h 1 0
  rw [contractK_lattice k 1 0 hk] at h1
  simp only [nsq] at h1
  have e1 : k * 1 * (k * 1) + k * 0 * (k * 0) = k * k := by grind
  have e2 : C * (1 * 1 + 0 * 0) = C := by grind
  omega

/-- **Rank-collapse wall (Proverbs 30).** If RLVR collapses a direction (`rho = 0`), no
finite constant certifies any stale ellipsoid: some vector of positive norm has zero
gate score. Recalibration on every trunk change is mandatory. -/
theorem collapse_wall (C : Int) :
    ∃ c : Int × Int, C * nsq ((fun v : Int × Int => (v.1, (0 : Int))) c) < nsq c :=
  ⟨(0, 1), by simp [nsq]⟩

/-- Envelope witness 1: shear `Φ (x, y) = (x, y - x)` has `rho^2 ≥ 1/4`, so with
`P = I`, `T = 1` the envelope constant is `4`. -/
theorem envelope_witness_shear (x y : Int) :
    1 * nsq (x, y) ≤ (4 * 1) * nsq (x, y - x) := by
  have hlow : ∀ c : Int × Int, 1 * nsq c ≤ 4 * nsq (c.1, c.2 - c.1) := by
    intro c
    have h1 := sq_nonneg_int (3 * c.2 - 4 * c.1)
    have h2 := sq_nonneg_int c.1
    have e : 3 * (4 * nsq (c.1, c.2 - c.1) - 1 * nsq c) =
        (3 * c.2 - 4 * c.1) * (3 * c.2 - 4 * c.1) + 5 * (c.1 * c.1) := by
      simp only [nsq]; grind
    omega
  exact spectral_drift_envelope nsq nsq nsq (fun c => (c.1, c.2 - c.1)) 1 1 4
    (by omega) (fun w => by omega) hlow (x, y)

/-- Envelope witness 2: `Φ (x, y) = (x + y, x - y)` (`rho^2 = 2`) into an anisotropic
gate `quadW (u, v) = u^2 + 4 v^2` with `T = 1`: `2 ‖c‖^2 ≤ quadW (Φ c)`. -/
theorem envelope_witness_hadamard (x y : Int) :
    2 * nsq (x, y) ≤ (1 * 1) * ((x + y) * (x + y) + 4 * ((x - y) * (x - y))) := by
  have hSB : ∀ w : Int × Int, nsq w ≤ 1 * (w.1 * w.1 + 4 * (w.2 * w.2)) := by
    intro w
    have := sq_nonneg_int w.2
    simp only [nsq]; omega
  have hlow : ∀ c : Int × Int, 2 * nsq c ≤ 1 * nsq (c.1 + c.2, c.1 - c.2) := by
    intro c; simp only [nsq]; grind
  exact spectral_drift_envelope nsq nsq (fun w => w.1 * w.1 + 4 * (w.2 * w.2))
    (fun c => (c.1 + c.2, c.1 - c.2)) 1 2 1 (by omega) hSB hlow (x, y)

/-- Sharpness witnesses for `k = 2` (Track-B `rho = 1/2`) and `k = 3`. -/
theorem envelope_sharp_witnesses :
    nsq (2 * 2, 2 * 0) = (2 * 2) * nsq (contractK 2 (2 * 2, 2 * 0)) ∧
      nsq (3 * 1, 3 * 2) = (3 * 3) * nsq (contractK 3 (3 * 1, 3 * 2)) ∧
      nsq (3 * 1, 3 * 2) = 45 := by decide

/-! ## §6 Trunk-digest-pinned recalibration gate -/

/-- A CompactOOD rank gate pinned to the trunk digest it was calibrated under. -/
structure Gate where
  digest : Nat
  cal : List Int
  k : Nat

/-- Pinned acceptance: fail-closed unless the query was scored by the pinned trunk. -/
def gateAccept (g : Gate) (d : Nat) (s : Int) : Bool :=
  (d == g.digest) && rankAccept g.cal g.k s

/-- Recalibrate on the commons set scored by trunk `f` with digest `d`. -/
def recalibrate {X : Type} (d : Nat) (f : X → Int) (commons : List X) (k : Nat) : Gate :=
  ⟨d, commons.map f, k⟩

/-- SAFETY veto is applied lexicographically before the OOD gate. -/
def safetyGate (veto : Bool) (g : Gate) (d : Nat) (s : Int) : Bool :=
  !veto && gateAccept g d s

/-- **Fail-closed pinning.** A gate never answers for a trunk it was not calibrated on. -/
theorem gate_fail_closed (g : Gate) (d : Nat) (s : Int) (h : d ≠ g.digest) :
    gateAccept g d s = false := by
  simp [gateAccept, h]

theorem gateAccept_pinned (g : Gate) (s : Int) :
    gateAccept g g.digest s = rankAccept g.cal g.k s := by
  simp [gateAccept]

/-- **SAFETY dominance.** A SAFETY veto rejects whatever the OOD gate says. -/
theorem safety_dominates (g : Gate) (d : Nat) (s : Int) :
    safetyGate true g d s = false := by
  simp [safetyGate]

/-- **`k!` invariance of recalibration.** Commons enrollment order is irrelevant. -/
theorem recalibrate_perm {X : Type} (d : Nat) (f : X → Int) (xs ys : List X) (k : Nat)
    (h : xs.Perm ys) (q : Nat) (s : Int) :
    gateAccept (recalibrate d f xs k) q s = gateAccept (recalibrate d f ys k) q s := by
  unfold gateAccept recalibrate
  simp only
  rw [rankAccept_perm (h.map f)]

/-- **Trunk-pinned conformal coverage envelope (the V9-M29 gate).** After ANY
post-training upgrade `v1 → v2` (monotone or not) with digest change `d1 ≠ d2`:
(i) the stale v1 gate fails closed on every v2-scored query;
(ii) recalibrating on the commons set through the v2 trunk, pinned to `d2`, passes
exactly `N + 1 - k` of the `N` commons items whenever their v2 scores are distinct;
(iii) the commons set has exactly `N` items. -/
theorem compact_ood_drift_envelope {X : Type} (d1 d2 : Nat) (f1 f2 : X → Int)
    (commons : List X) (k N : Nat) (ψ : Int → Int) (hψ : StrictMonoI ψ) (hk : 1 ≤ k)
    (hdist : (commons.map f2).Perm ((ranks N).map ψ)) (hd : d1 ≠ d2) :
    (∀ x, gateAccept (recalibrate d1 f1 commons k) d2 (f2 x) = false) ∧
      (commons.filter (fun x => gateAccept (recalibrate d2 f2 commons k) d2 (f2 x))).length
        = N + 1 - k ∧
      commons.length = N := by
  refine ⟨?_, ?_, ?_⟩
  · intro x
    exact gate_fail_closed _ _ _ (by simp [recalibrate]; omega)
  · have hg : (fun x => gateAccept (recalibrate d2 f2 commons k) d2 (f2 x)) =
        ((fun s => rankAccept (commons.map f2) k s) ∘ f2) := by
      funext x
      simp [gateAccept, recalibrate, Function.comp]
    rw [hg, ← List.length_map (f := f2), ← List.filter_map]
    exact coverage_exact ψ hψ (commons.map f2) N k hk hdist
  · have := hdist.length_eq
    simp [ranks] at this
    exact this

/-- **Monotone drift: decision identity.** If the upgrade rescales scores by a strictly
monotone `φ`, the pinned v2 gate gives the v1 gate's verdict on every input. -/
theorem monotone_drift_decision_identity {X : Type} (d1 d2 : Nat) (f1 f2 : X → Int)
    (φ : Int → Int) (hφ : StrictMonoI φ) (hdrift : ∀ x, f2 x = φ (f1 x))
    (commons : List X) (k : Nat) (x : X) :
    gateAccept (recalibrate d2 f2 commons k) d2 (f2 x) =
      gateAccept (recalibrate d1 f1 commons k) d1 (f1 x) := by
  have hm : commons.map f2 = (commons.map f1).map φ := by
    rw [List.map_map]
    exact List.map_congr_left (fun y _ => hdrift y)
  simp only [gateAccept, recalibrate, beq_self_eq_true, Bool.true_and]
  rw [hm, hdrift x, rankAccept_invariant φ hφ]

/-! ## §7 Concrete realizability witnesses for the pinned gate -/

/-- Pinned-gate witness 1 (monotone RLVR rescale `z ↦ 3 z + 1`, digests 101 → 202):
4 of 5 commons pass at `k = 2`, the stale gate fails closed. -/
theorem drift_gate_witness_monotone :
    (∀ x, gateAccept (recalibrate 101 (fun z : Int => z) [0, 1, 2, 3, 4] 2) 202
        ((fun z : Int => 3 * z + 1) x) = false) ∧
      ([0, 1, 2, 3, 4].filter (fun x : Int =>
          gateAccept (recalibrate 202 (fun z : Int => 3 * z + 1) [0, 1, 2, 3, 4] 2) 202
            (3 * x + 1))).length = 5 + 1 - 2 := by
  have h := compact_ood_drift_envelope 101 202 (fun z : Int => z) (fun z => 3 * z + 1)
    [0, 1, 2, 3, 4] 2 5 (fun z => 3 * z + 1)
    (by intro a b hab; show 3 * a + 1 < 3 * b + 1; omega) (by omega)
    (by decide) (by decide)
  exact ⟨h.1, h.2.1⟩

/-- Pinned-gate witness 2 (order-REVERSING upgrade `z ↦ 2 (4 - z)`, the extreme
non-monotone shift): stale reuse is impossible, fresh pinned recalibration still passes
exactly 4 of 5 at `k = 2`. -/
theorem drift_gate_witness_reversal :
    ([0, 1, 2, 3, 4].filter (fun x : Int =>
        gateAccept (recalibrate 7 (fun z : Int => 2 * (4 - z)) [0, 1, 2, 3, 4] 2) 7
          (2 * (4 - x)))).length = 5 + 1 - 2 ∧
      ¬ StrictMonoI (fun z : Int => 2 * (4 - z)) := by
  refine ⟨?_, ?_⟩
  · have h := compact_ood_drift_envelope 3 7 (fun z : Int => z) (fun z => 2 * (4 - z))
      [0, 1, 2, 3, 4] 2 5 (fun z => 2 * z)
      (by intro a b hab; show 2 * a < 2 * b; omega) (by omega)
      (by decide) (by decide)
    exact h.2.1
  · intro h
    have := h 0 1 (by omega)
    simp at this

/-- Coverage witnesses: a shuffled distinct list and a scaled rank list, both `4` of `5`
at `k = 2`; plus the theorem-level instance. -/
theorem coverage_witnesses :
    cov [12, 3, 9, 6, 0] 2 = 4 ∧ cov ((ranks 5).map (fun z => 3 * z)) 2 = 4 ∧
      cov ((ranks 10).map (fun z => 2 * z + 5)) 3 = 10 + 1 - 3 :=
  ⟨by decide, by decide,
    coverage_exact _ affine_strictMono _ 10 3 (by omega) (List.Perm.refl _)⟩

/-- Conformal-shattering witness: ten v1 scores `0..9` are all covered by `tau = 10`;
after an RLVR shift `+11` none are. -/
theorem conformal_shattering_witness :
    ((ranks 10).filter (fun t => decide (t ≤ 10))).length = 10 ∧
      (((ranks 10).map (fun z => z + 11)).filter (fun t => decide (t ≤ 10))).length = 0 :=
  ⟨by decide, conformal_shift_zero_coverage _ 10 (by decide)⟩

/-- Hot == Cold and `k!` witness: excising 9 from `[3, 8, 9, 10, 12]` equals a cold
build from a reordered list, for every query in a sweep. -/
theorem hot_cold_witness :
    ([0, 3, 8, 10, 11, 12, 13].map (fun s => rankAccept ([3, 8, 9, 10, 12].erase 9) 2 s)) =
      ([0, 3, 8, 10, 11, 12, 13].map (fun s => rankAccept [12, 3, 10, 8] 2 s)) := by
  decide

end V9M29

#print axioms V9M29.sq_nonneg_int
#print axioms V9M29.le_iff_of_strictMono
#print axioms V9M29.strictMono_iff_orderEmb
#print axioms V9M29.triple_strictMono
#print axioms V9M29.affine_strictMono
#print axioms V9M29.fixed_radius_countermodel
#print axioms V9M29.scale_shift_breaks_fixed_threshold
#print axioms V9M29.scale_shift_leaks_ood
#print axioms V9M29.conformal_shift_zero_coverage
#print axioms V9M29.contractK_lattice
#print axioms V9M29.subspace_contraction_radius_leak
#print axioms V9M29.contraction_leak_witness
#print axioms V9M29.rankAccept_invariant
#print axioms V9M29.rankAccept_invariant_iff
#print axioms V9M29.nonmonotone_shift_wall
#print axioms V9M29.nonmonotone_shift_witnesses
#print axioms V9M29.stale_calibration_wall
#print axioms V9M29.rank_witnesses
#print axioms V9M29.rankAccept_perm
#print axioms V9M29.hot_eq_cold_excise
#print axioms V9M29.count_ge_range
#print axioms V9M29.count_window_range
#print axioms V9M29.rankAccept_ranks
#print axioms V9M29.cov_perm
#print axioms V9M29.cov_map_strictMono
#print axioms V9M29.cov_ranks
#print axioms V9M29.coverage_exact
#print axioms V9M29.coverage_target
#print axioms V9M29.ties_break_exactness
#print axioms V9M29.spectral_drift_envelope
#print axioms V9M29.drift_envelope_sharp
#print axioms V9M29.envelope_least
#print axioms V9M29.collapse_wall
#print axioms V9M29.envelope_witness_shear
#print axioms V9M29.envelope_witness_hadamard
#print axioms V9M29.envelope_sharp_witnesses
#print axioms V9M29.gate_fail_closed
#print axioms V9M29.gateAccept_pinned
#print axioms V9M29.safety_dominates
#print axioms V9M29.recalibrate_perm
#print axioms V9M29.compact_ood_drift_envelope
#print axioms V9M29.monotone_drift_decision_identity
#print axioms V9M29.drift_gate_witness_monotone
#print axioms V9M29.drift_gate_witness_reversal
#print axioms V9M29.coverage_witnesses
#print axioms V9M29.conformal_shattering_witness
#print axioms V9M29.hot_cold_witness
