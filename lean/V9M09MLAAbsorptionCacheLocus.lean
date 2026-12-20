import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.List.Perm.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# V9-M09 (Claude 05/21) — DeepSeek MLA latent-cache locus law, exact single-sided read
# absorption, and the bilinear dual-sided obstruction

Jubilee AI v9.0 (Operation Frontier Drop-In), Stage-2 miner `V9-M09`, Domain F2.
Fuses Claude Stage-1 `V9-C02` F2-B04 (`mla_absorbed_lowrank`, `mla_stale_cache_drift`,
`mla_down_delta_poisons_cache`) with Track-B Stage-1 `V9-A02` F2-B04
(`mla_bilinear_residual_identity`, `mla_bilinear_cross_term_obstruction`,
`mla_single_sided_absorption_exact`).

Lean 4.36.0, targeted Mathlib imports only, `autoImplicit false`, `-DwarningAsError=true`.
Self-contained: imports no Jubilee module. No proof holes, no custom axioms, no kernel-bypassing
evaluation.

## Model (one MLA layer, exact rational arithmetic)

* hidden input `x ∈ ℚ^dm`, compressed latent cache `c = W_DKV x ∈ ℚ^dc` (the cache writer);
* keys `W_UK c`, values `W_UV c`, query `W_UQ c_Q`, output `W_O (W_UV c)`;
* prefill (unabsorbed) score `⟨W_UK c, W_UQ c_Q⟩`; decode (absorbed) score `⟨c, (W_UKᵀ W_UQ) c_Q⟩`;
  prefill output `W_O (W_UV c)`; decode output `(W_O W_UV) c`.

A Jubilee skill is an `Edit` placed at one locus: upstream of the writer, on the writer
`W_DKV`, or on a read-side up-projection `W_UQ`, `W_UK`, `W_UV`, `W_O`.

## Results

1. **Cache-writer contamination.** `mla_stale_cache_drift` (exact drift of a stale latent),
   `mla_down_delta_contaminates_cache` (countermodel), `cache_only_excision_iff` (a map of the
   cached latent alone recovers the cold latent iff `ker(W_DKV + ΔD) ⊆ ker W_DKV`),
   `mla_compressed_writer_forces_recompute` (a rank-deficient hot writer forces prefix
   recomputation), `mla_writer_excision_requires_recompute`.
2. **Exact single-sided absorption.** `mla_single_sided_absorption_exact` (query + output side),
   `mla_single_sided_key_absorption_exact`, `mla_single_sided_stack_exact` (`k!` order
   invariance), `mla_single_sided_excision_exact` and `mla_single_sided_excision_any_position`
   (`Hot - term == Cold`, no recompute).
3. **Bilinear dual-sided obstruction.** `mla_bilinear_residual_identity`,
   `score_bilinear_expand`, `dual_sided_separable_iff` (Upper == Lower: the score is a sum of a
   K-only and a Q-only part iff every cross-term vanishes), `dual_sided_excision_residual`,
   `mla_dual_sided_quadratic_obstruction`.
4. **Cache-write locus law.** `cache_locus_iff` (the latent cache is bit-identical for every
   input iff the edit's induced writer shift is identically zero), `cache_locus_read_side`,
   `cache_locus_writer_iff` (`ΔD = 0`), `cache_locus_upstream_iff` (`W_DKV Δu = 0`), and the
   depth wall `cache_locus_depth_wall` (a read-side edit at layer ℓ is upstream of the writer at
   layer ℓ+1).

## Scope (Proverbs 30)

Exact over `ℚ`. Bitwise equality of the *cache* under a read-side edit is a statement about the
writer's inputs and weights, so it carries over to floating point when the writer kernel is
unchanged. Equality of *scores* between prefill and absorbed decode is exact only in exact
arithmetic; float kernels differ by rounding. Decoupled-RoPE key caches, multi-layer stacks,
attention softmax and live DeepSeek-V3 serving are outside this module.
-/

set_option autoImplicit false

namespace V9M09

/-! ## 0. Exact rational linear algebra -/

/-- Rational vectors. -/
abbrev Vec (n : ℕ) := Fin n → ℚ

/-- Rational matrices as functions `row → col → ℚ`. -/
abbrev Mat (m n : ℕ) := Fin m → Fin n → ℚ

/-- Matrix-vector product. -/
def mv {m n : ℕ} (A : Mat m n) (x : Vec n) : Vec m := fun i => ∑ j, A i j * x j

/-- Dot product. -/
def dot {n : ℕ} (u v : Vec n) : ℚ := ∑ i, u i * v i

/-- Transpose. -/
def tr {m n : ℕ} (A : Mat m n) : Mat n m := fun j i => A i j

/-- Matrix product. -/
def mm {m n p : ℕ} (A : Mat m n) (B : Mat n p) : Mat m p := fun i k => ∑ j, A i j * B j k

theorem mv_add_mat {m n : ℕ} (A B : Mat m n) (x : Vec n) : mv (A + B) x = mv A x + mv B x := by
  funext i
  simp only [mv, Pi.add_apply, add_mul, Finset.sum_add_distrib]

theorem mv_add_vec {m n : ℕ} (A : Mat m n) (x y : Vec n) : mv A (x + y) = mv A x + mv A y := by
  funext i
  simp only [mv, Pi.add_apply, mul_add, Finset.sum_add_distrib]

theorem mv_sub_vec {m n : ℕ} (A : Mat m n) (x y : Vec n) : mv A (x - y) = mv A x - mv A y := by
  funext i
  simp only [mv, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]

theorem mv_zero_vec {m n : ℕ} (A : Mat m n) : mv A 0 = 0 := by
  funext i
  simp [mv]

theorem mv_zero_mat {m n : ℕ} (x : Vec n) : mv (0 : Mat m n) x = 0 := by
  funext i
  simp [mv]

theorem dot_add_left {n : ℕ} (u v w : Vec n) : dot (u + v) w = dot u w + dot v w := by
  simp only [dot, Pi.add_apply, add_mul, Finset.sum_add_distrib]

theorem dot_add_right {n : ℕ} (u v w : Vec n) : dot u (v + w) = dot u v + dot u w := by
  simp only [dot, Pi.add_apply, mul_add, Finset.sum_add_distrib]

theorem dot_zero_left {n : ℕ} (v : Vec n) : dot 0 v = 0 := by
  simp [dot]

theorem dot_zero_right {n : ℕ} (u : Vec n) : dot u 0 = 0 := by
  simp [dot]

/-- Adjoint identity `⟨A x, y⟩ = ⟨x, Aᵀ y⟩`. -/
theorem dot_mv_tr {m n : ℕ} (A : Mat m n) (x : Vec n) (y : Vec m) :
    dot (mv A x) y = dot x (mv (tr A) y) := by
  unfold dot mv tr
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
  ring

/-- Associativity `(A B) x = A (B x)`. -/
theorem mv_mm {m n p : ℕ} (A : Mat m n) (B : Mat n p) (x : Vec p) :
    mv (mm A B) x = mv A (mv B x) := by
  funext i
  unfold mv mm
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => ?_
  ring

theorem mm_add_left {m n p : ℕ} (A B : Mat m n) (C : Mat n p) :
    mm (A + B) C = mm A C + mm B C := by
  funext i k
  simp only [mm, Pi.add_apply, add_mul, Finset.sum_add_distrib]

theorem mm_add_right {m n p : ℕ} (A : Mat m n) (B C : Mat n p) :
    mm A (B + C) = mm A B + mm A C := by
  funext i k
  simp only [mm, Pi.add_apply, mul_add, Finset.sum_add_distrib]

theorem tr_add {m n : ℕ} (A B : Mat m n) : tr (A + B) = tr A + tr B := by
  funext j i
  simp only [tr, Pi.add_apply]

/-- A matrix is zero iff it kills every vector (probe with the standard basis). -/
theorem mv_eq_zero_iff {m n : ℕ} (A : Mat m n) : (∀ x : Vec n, mv A x = 0) ↔ A = 0 := by
  constructor
  · intro H
    funext i j
    have h := congrFun (H (Pi.single j 1)) i
    simpa [mv, Pi.single_apply] using h
  · rintro rfl x
    exact mv_zero_mat x

/-! ## 1. MLA scores, absorption, and skill placements -/

/-- Prefill (unabsorbed) score: decompress the key `W_UK c`, then dot with the query. -/
def scorePrefill {dc dh dq : ℕ} (Uk : Mat dh dc) (Uq : Mat dh dq) (c : Vec dc) (cq : Vec dq) : ℚ :=
  dot (mv Uk c) (mv Uq cq)

/-- Absorbed query weight `W_UKᵀ W_UQ` (FlashMLA decode). -/
def absorbQ {dc dh dq : ℕ} (Uk : Mat dh dc) (Uq : Mat dh dq) : Mat dc dq := mm (tr Uk) Uq

/-- Decode (absorbed) score read directly against the cached latent. -/
def scoreDecode {dc dq : ℕ} (W : Mat dc dq) (c : Vec dc) (cq : Vec dq) : ℚ := dot c (mv W cq)

/-- Prefill (unabsorbed) output path `W_O (W_UV c)`. -/
def outPrefill {dc dh dout : ℕ} (Wo : Mat dout dh) (Uv : Mat dh dc) (c : Vec dc) : Vec dout :=
  mv Wo (mv Uv c)

/-- Absorbed output weight `W_O W_UV`. -/
def absorbO {dc dh dout : ℕ} (Wo : Mat dout dh) (Uv : Mat dh dc) : Mat dout dc := mm Wo Uv

/-- Decode (absorbed) output path. -/
def outDecode {dc dout : ℕ} (W : Mat dout dc) (c : Vec dc) : Vec dout := mv W c

/-- Where a Jubilee skill delta is placed in one MLA layer. -/
inductive Edit (dm dc dh dq dout : ℕ) where
  /-- Residual-stream delta before the cache writer: `x ↦ x + Δ x`. -/
  | upstream (Δ : Mat dm dm)
  /-- Delta on the cache writer `W_DKV`. -/
  | writer (Δ : Mat dc dm)
  /-- Delta on the query up-projection `W_UQ`. -/
  | readQ (Δ : Mat dh dq)
  /-- Delta on the key up-projection `W_UK`. -/
  | readK (Δ : Mat dh dc)
  /-- Delta on the value up-projection `W_UV`. -/
  | readV (Δ : Mat dh dc)
  /-- Delta on the output projection `W_O`. -/
  | readO (Δ : Mat dout dh)

/-- Read-side placements (they never touch the cache writer's inputs or weights). -/
def Edit.IsReadSide {dm dc dh dq dout : ℕ} : Edit dm dc dh dq dout → Prop
  | .upstream _ => False
  | .writer _ => False
  | .readQ _ => True
  | .readK _ => True
  | .readV _ => True
  | .readO _ => True

/-- The latent actually written into the cache while the skill is live. -/
def cacheWrite {dm dc dh dq dout : ℕ} (WD : Mat dc dm) : Edit dm dc dh dq dout → Vec dm → Vec dc
  | .upstream Δ, x => mv WD (x + mv Δ x)
  | .writer Δ, x => mv (WD + Δ) x
  | .readQ _, x => mv WD x
  | .readK _, x => mv WD x
  | .readV _, x => mv WD x
  | .readO _, x => mv WD x

/-- The shift the edit induces on the written latent. -/
def writerShift {dm dc dh dq dout : ℕ} (WD : Mat dc dm) : Edit dm dc dh dq dout → Vec dm → Vec dc
  | .upstream Δ, x => mv WD (mv Δ x)
  | .writer Δ, x => mv Δ x
  | .readQ _, _ => 0
  | .readK _, _ => 0
  | .readV _, _ => 0
  | .readO _, _ => 0

theorem cacheWrite_decomp {dm dc dh dq dout : ℕ} (WD : Mat dc dm) (e : Edit dm dc dh dq dout)
    (x : Vec dm) : cacheWrite WD e x = mv WD x + writerShift WD e x := by
  cases e <;> simp [cacheWrite, writerShift, mv_add_vec, mv_add_mat]

/-- Prefill and absorbed decode agree exactly for any weights. -/
theorem prefill_eq_decode {dc dh dq : ℕ} (Uk : Mat dh dc) (Uq : Mat dh dq) (c : Vec dc)
    (cq : Vec dq) : scorePrefill Uk Uq c cq = scoreDecode (absorbQ Uk Uq) c cq := by
  unfold scorePrefill scoreDecode absorbQ
  rw [dot_mv_tr, mv_mm]

/-- Prefill and absorbed decode outputs agree exactly for any weights. -/
theorem out_prefill_eq_decode {dc dh dout : ℕ} (Wo : Mat dout dh) (Uv : Mat dh dc) (c : Vec dc) :
    outPrefill Wo Uv c = outDecode (absorbO Wo Uv) c := by
  unfold outPrefill outDecode absorbO
  rw [mv_mm]

theorem absorbQ_add_right {dc dh dq : ℕ} (Uk : Mat dh dc) (Uq ΔQ : Mat dh dq) :
    absorbQ Uk (Uq + ΔQ) = absorbQ Uk Uq + absorbQ Uk ΔQ := by
  unfold absorbQ
  rw [mm_add_right]

theorem absorbQ_add_left {dc dh dq : ℕ} (Uk ΔK : Mat dh dc) (Uq : Mat dh dq) :
    absorbQ (Uk + ΔK) Uq = absorbQ Uk Uq + absorbQ ΔK Uq := by
  unfold absorbQ
  rw [tr_add, mm_add_left]

theorem absorbO_add_left {dc dh dout : ℕ} (Wo ΔO : Mat dout dh) (Uv : Mat dh dc) :
    absorbO (Wo + ΔO) Uv = absorbO Wo Uv + absorbO ΔO Uv := by
  unfold absorbO
  rw [mm_add_left]

theorem scorePrefill_add_left {dc dh dq : ℕ} (A B : Mat dh dc) (Uq : Mat dh dq) (c : Vec dc)
    (cq : Vec dq) : scorePrefill (A + B) Uq c cq = scorePrefill A Uq c cq + scorePrefill B Uq c cq := by
  unfold scorePrefill
  rw [mv_add_mat, dot_add_left]

theorem scorePrefill_add_right {dc dh dq : ℕ} (Uk : Mat dh dc) (A B : Mat dh dq) (c : Vec dc)
    (cq : Vec dq) : scorePrefill Uk (A + B) c cq = scorePrefill Uk A c cq + scorePrefill Uk B c cq := by
  unfold scorePrefill
  rw [mv_add_mat, dot_add_right]

theorem scorePrefill_zero_left {dc dh dq : ℕ} (Uq : Mat dh dq) (c : Vec dc) (cq : Vec dq) :
    scorePrefill (0 : Mat dh dc) Uq c cq = 0 := by
  unfold scorePrefill
  rw [mv_zero_mat, dot_zero_left]

theorem scorePrefill_zero_right {dc dh dq : ℕ} (Uk : Mat dh dc) (c : Vec dc) (cq : Vec dq) :
    scorePrefill Uk (0 : Mat dh dq) c cq = 0 := by
  unfold scorePrefill
  rw [mv_zero_mat, dot_zero_right]

/-! ## 2. Cache-writer contamination (barrier) -/

/-- **Barrier: exact stale-cache drift.** If the writer carried `ΔD` when the latent was written,
any later read of that stale latent with the cold read weights is off by exactly the score of
`ΔD x`. -/
theorem mla_stale_cache_drift {dm dc dh dq : ℕ} (Uk : Mat dh dc) (Uq : Mat dh dq)
    (WD ΔD : Mat dc dm) (x : Vec dm) (cq : Vec dq) :
    scorePrefill Uk Uq (mv (WD + ΔD) x) cq =
      scorePrefill Uk Uq (mv WD x) cq + scorePrefill Uk Uq (mv ΔD x) cq := by
  unfold scorePrefill
  rw [mv_add_mat, mv_add_vec, dot_add_left]

def wId2 : Mat 2 2 := ![![1, 0], ![0, 1]]
def wE00 : Mat 2 2 := ![![1, 0], ![0, 0]]
def wNegE00 : Mat 2 2 := ![![-1, 0], ![0, 0]]
def vE0 : Vec 2 := ![1, 0]

/-- **Countermodel: a rank-1 writer delta contaminates the cache.** The hot latent differs from
the cold latent, and the excised model reading the stale latent scores `2` instead of the cold
`1`. -/
theorem mla_down_delta_contaminates_cache :
    mv (wId2 + wE00) vE0 ≠ mv wId2 vE0 ∧
    scorePrefill wId2 wId2 (mv (wId2 + wE00) vE0) vE0 = 2 ∧
    scorePrefill wId2 wId2 (mv wId2 vE0) vE0 = 1 := by
  refine ⟨?_, ?_, ?_⟩
  · intro hEq
    have h0 := congrFun hEq 0
    norm_num [wId2, wE00, vE0, mv, Fin.sum_univ_two] at h0
  · norm_num [wId2, wE00, vE0, scorePrefill, dot, mv, Fin.sum_univ_two]
  · norm_num [wId2, vE0, scorePrefill, dot, mv, Fin.sum_univ_two]

/-- **Cache-only excision law (Upper == Lower).** Some map of the cached (hot) latent alone
reproduces the cold latent for every input iff `ker(W_DKV + ΔD) ⊆ ker W_DKV`. -/
theorem cache_only_excision_iff {dm dc : ℕ} (WD ΔD : Mat dc dm) :
    (∃ f : Vec dc → Vec dc, ∀ x, f (mv (WD + ΔD) x) = mv WD x) ↔
      ∀ z, mv (WD + ΔD) z = 0 → mv WD z = 0 := by
  classical
  constructor
  · rintro ⟨f, hf⟩ z hz
    have h1 := hf z
    have h0 := hf 0
    rw [hz] at h1
    simp only [mv_zero_vec] at h0
    rw [← h1, h0]
  · intro H
    refine ⟨fun c => if hc : ∃ y, mv (WD + ΔD) y = c then mv WD hc.choose else 0, ?_⟩
    intro x
    dsimp only
    split
    next hx =>
      have hs := hx.choose_spec
      have hk : mv (WD + ΔD) (hx.choose - x) = 0 := by
        rw [mv_sub_vec, hs, sub_self]
      have := H _ hk
      rw [mv_sub_vec] at this
      exact sub_eq_zero.mp this
    next hx => exact absurd ⟨x, rfl⟩ hx

/-- **Countermodel: a rank-deficient hot writer forces prefix recomputation.** With
`W_DKV = I`, `ΔD = -e₀e₀ᵀ`, no function of the cached latent recovers the cold latent. -/
theorem mla_compressed_writer_forces_recompute :
    ¬ ∃ f : Vec 2 → Vec 2, ∀ x, f (mv (wId2 + wNegE00) x) = mv wId2 x := by
  rw [cache_only_excision_iff]
  intro H
  have hz : mv (wId2 + wNegE00) vE0 = 0 := by
    funext i
    fin_cases i <;> norm_num [wId2, wNegE00, vE0, mv, Fin.sum_univ_two]
  have h0 := congrFun (H vE0 hz) 0
  norm_num [wId2, vE0, mv, Fin.sum_univ_two] at h0

def wOne1 : Mat 1 1 := ![![1]]

/-- **Witness (law is sharp the other way):** an invertible hot writer `W_DKV + ΔD = 2` allows a
cache-only correction, so the obstruction above is exactly a kernel condition. -/
theorem mla_invertible_writer_cache_only_witness :
    ∃ f : Vec 1 → Vec 1, ∀ x, f (mv (wOne1 + wOne1) x) = mv wOne1 x := by
  rw [cache_only_excision_iff]
  intro z hz
  have h0 := congrFun hz 0
  norm_num [wOne1, mv] at h0
  funext i
  fin_cases i
  norm_num [wOne1, mv, h0]

/-! ## 3. Cache-write locus law -/

/-- **General cache-write locus law (`cache_locus_iff`).** The cached latent is bit-identical to
the cold latent for every input (so excision needs no recompute: `DelSHA == 0`) iff the edit's
induced writer shift vanishes identically. -/
theorem cache_locus_iff {dm dc dh dq dout : ℕ} (WD : Mat dc dm) (e : Edit dm dc dh dq dout) :
    (∀ x, cacheWrite WD e x = mv WD x) ↔ ∀ x, writerShift WD e x = 0 := by
  constructor
  · intro H x
    have h := H x
    rw [cacheWrite_decomp] at h
    exact add_left_cancel (h.trans (add_zero _).symm)
  · intro H x
    rw [cacheWrite_decomp, H x, add_zero]

/-- Every read-side placement leaves the cache bit-identical. -/
theorem cache_locus_read_side {dm dc dh dq dout : ℕ} (WD : Mat dc dm) (e : Edit dm dc dh dq dout)
    (he : e.IsReadSide) : ∀ x, cacheWrite WD e x = mv WD x := by
  cases e with
  | upstream Δ => exact False.elim he
  | writer Δ => exact False.elim he
  | readQ Δ => intro x; rfl
  | readK Δ => intro x; rfl
  | readV Δ => intro x; rfl
  | readO Δ => intro x; rfl

/-- A writer placement leaves the cache bit-identical iff the delta is zero. -/
theorem cache_locus_writer_iff {dm dc dh dq dout : ℕ} (WD Δ : Mat dc dm) :
    (∀ x, cacheWrite WD (Edit.writer (dh := dh) (dq := dq) (dout := dout) Δ) x = mv WD x) ↔
      Δ = 0 := by
  rw [cache_locus_iff]
  exact mv_eq_zero_iff Δ

/-- An upstream placement leaves the cache bit-identical iff `W_DKV Δu = 0` (the delta's range
lies in the writer's kernel). -/
theorem cache_locus_upstream_iff {dm dc dh dq dout : ℕ} (WD : Mat dc dm) (Δ : Mat dm dm) :
    (∀ x, cacheWrite WD (Edit.upstream (dh := dh) (dq := dq) (dout := dout) Δ) x = mv WD x) ↔
      mm WD Δ = 0 := by
  rw [cache_locus_iff, ← mv_eq_zero_iff]
  constructor
  · intro H x
    rw [mv_mm]
    exact H x
  · intro H x
    have h := H x
    rw [mv_mm] at h
    exact h

/-- **Writer barrier.** Any nonzero writer delta leaves at least one cached latent stale, so
excision must recompute it from the prefix. -/
theorem mla_writer_excision_requires_recompute {dm dc : ℕ} (WD ΔD : Mat dc dm) (hne : ΔD ≠ 0) :
    ∃ x, mv (WD + ΔD) x ≠ mv WD x :=
  Classical.byContradiction fun hall =>
    hne ((cache_locus_writer_iff (dh := 0) (dq := 0) (dout := 0) WD ΔD).mp
      fun x => Classical.byContradiction fun h => hall ⟨x, h⟩)

def wD12 : Mat 1 2 := ![![1, 0]]
def wUpKer : Mat 2 2 := ![![0, 0], ![0, 5]]
def wUpLeak : Mat 2 2 := ![![0, 1], ![0, 0]]
def vE1 : Vec 2 := ![0, 1]

/-- **Locus witness 1:** a nonzero upstream delta whose range is in `ker W_DKV` keeps the cache
bit-identical. -/
theorem cache_locus_witness_kernel :
    wUpKer ≠ 0 ∧
    ∀ x, cacheWrite wD12 (Edit.upstream (dh := 1) (dq := 1) (dout := 1) wUpKer) x = mv wD12 x := by
  refine ⟨?_, ?_⟩
  · intro h
    have h11 := congrFun (congrFun h 1) 1
    norm_num [wUpKer] at h11
  · refine (cache_locus_upstream_iff wD12 wUpKer).mpr ?_
    funext i j
    fin_cases i
    fin_cases j <;> norm_num [mm, wD12, wUpKer, Fin.sum_univ_two]

/-- **Locus witness 2 (countermodel):** an upstream delta outside `ker W_DKV` writes a
contaminated latent (`1` instead of `0` at input `e₁`). -/
theorem cache_locus_witness_leak :
    cacheWrite wD12 (Edit.upstream (dh := 1) (dq := 1) (dout := 1) wUpLeak) vE1 0 = 1 ∧
    mv wD12 vE1 0 = 0 ∧
    ¬ ∀ x, cacheWrite wD12 (Edit.upstream (dh := 1) (dq := 1) (dout := 1) wUpLeak) x = mv wD12 x := by
  have hhot : cacheWrite wD12 (Edit.upstream (dh := 1) (dq := 1) (dout := 1) wUpLeak) vE1 0 = 1 := by
    norm_num [cacheWrite, mv, wD12, wUpLeak, vE1, Fin.sum_univ_two]
  have hcold : mv wD12 vE1 0 = 0 := by
    norm_num [mv, wD12, vE1, Fin.sum_univ_two]
  refine ⟨hhot, hcold, ?_⟩
  intro H
  have h := congrFun (H vE1) 0
  rw [hhot, hcold] at h
  norm_num at h

def w11 (a : ℚ) : Mat 1 1 := ![![a]]
def v1 (a : ℚ) : Vec 1 := ![a]

/-- **Depth wall (Proverbs 30).** A read-side `W_O` edit at layer ℓ leaves layer ℓ's cache
bit-identical, but its output enters the residual stream, so it is an *upstream* edit for the
writer of layer ℓ+1: that cache is contaminated (`3` vs `2`). -/
theorem cache_locus_depth_wall :
    cacheWrite (w11 1) (Edit.readO (dh := 1) (dq := 1) (w11 1)) (v1 1) = mv (w11 1) (v1 1) ∧
    mv (w11 1) (v1 1 + outPrefill (w11 1 + w11 1) (w11 1) (mv (w11 1) (v1 1))) 0 = 3 ∧
    mv (w11 1) (v1 1 + outPrefill (w11 1) (w11 1) (mv (w11 1) (v1 1))) 0 = 2 := by
  refine ⟨rfl, ?_, ?_⟩
  · norm_num [mv, outPrefill, w11, v1]
  · norm_num [mv, outPrefill, w11, v1]

/-! ## 4. Exact single-sided absorption (fix) -/

/-- **Fix: exact single-sided absorption (query + output side).** With `W_DKV`, `W_UK`, `W_UV`
frozen and deltas only on `W_UQ` and `W_O`:
(i) the cached latent is bit-identical (`DelSHA == 0`);
(ii) the hot prefill score equals the absorbed decode score with the separately absorbed skill
weight `W_UKᵀ ΔQ` (no cross-term);
(iii) `Hot - Cold` is exactly that low-rank term;
(iv)-(v) the same for the output path with `ΔO W_UV`. -/
theorem mla_single_sided_absorption_exact {dm dc dh dq dout : ℕ}
    (WD : Mat dc dm) (Uk : Mat dh dc) (Uq ΔQ : Mat dh dq) (Uv : Mat dh dc)
    (Wo ΔO : Mat dout dh) (x : Vec dm) (cq : Vec dq) :
    (cacheWrite WD (Edit.readQ (dout := dout) ΔQ) x = mv WD x ∧
      cacheWrite WD (Edit.readO (dq := dq) ΔO) x = mv WD x) ∧
    scorePrefill Uk (Uq + ΔQ) (mv WD x) cq =
      scoreDecode (absorbQ Uk Uq + absorbQ Uk ΔQ) (mv WD x) cq ∧
    scorePrefill Uk (Uq + ΔQ) (mv WD x) cq - scorePrefill Uk Uq (mv WD x) cq =
      scoreDecode (absorbQ Uk ΔQ) (mv WD x) cq ∧
    outPrefill (Wo + ΔO) Uv (mv WD x) = outDecode (absorbO Wo Uv + absorbO ΔO Uv) (mv WD x) ∧
    outPrefill (Wo + ΔO) Uv (mv WD x) - outPrefill Wo Uv (mv WD x) =
      outDecode (absorbO ΔO Uv) (mv WD x) := by
  refine ⟨⟨rfl, rfl⟩, ?_, ?_, ?_, ?_⟩
  · rw [prefill_eq_decode, absorbQ_add_right]
  · rw [scorePrefill_add_right, prefill_eq_decode Uk ΔQ]
    ring
  · rw [out_prefill_eq_decode, absorbO_add_left]
  · rw [out_prefill_eq_decode, out_prefill_eq_decode, absorbO_add_left]
    unfold outDecode
    rw [mv_add_mat]
    abel

/-- **Fix: exact single-sided absorption (key side).** A delta on `W_UK` alone (query frozen)
leaves the cache untouched and absorbs into `ΔKᵀ W_UQ` with no cross-term. -/
theorem mla_single_sided_key_absorption_exact {dm dc dh dq dout : ℕ}
    (WD : Mat dc dm) (Uk ΔK : Mat dh dc) (Uq : Mat dh dq) (x : Vec dm) (cq : Vec dq) :
    cacheWrite WD (Edit.readK (dq := dq) (dout := dout) ΔK) x = mv WD x ∧
    scorePrefill (Uk + ΔK) Uq (mv WD x) cq =
      scoreDecode (absorbQ Uk Uq + absorbQ ΔK Uq) (mv WD x) cq ∧
    scorePrefill (Uk + ΔK) Uq (mv WD x) cq - scorePrefill Uk Uq (mv WD x) cq =
      scoreDecode (absorbQ ΔK Uq) (mv WD x) cq := by
  refine ⟨rfl, ?_, ?_⟩
  · rw [prefill_eq_decode, absorbQ_add_left]
  · rw [scorePrefill_add_left, prefill_eq_decode ΔK Uq]
    ring

/-- A stack of query-side skills: their sum. -/
def stack {m n : ℕ} (l : List (Mat m n)) : Mat m n := l.sum

/-- `k!`: the stack does not depend on enrollment order. -/
theorem stack_perm {m n : ℕ} {l l' : List (Mat m n)} (hp : l.Perm l') : stack l = stack l' :=
  hp.sum_eq

theorem scorePrefill_stack {dc dh dq : ℕ} (Uk : Mat dh dc) (Uq : Mat dh dq)
    (l : List (Mat dh dq)) (c : Vec dc) (cq : Vec dq) :
    scorePrefill Uk (Uq + stack l) c cq =
      scorePrefill Uk Uq c cq + (l.map fun Δ => scorePrefill Uk Δ c cq).sum := by
  induction l with
  | nil => simp only [stack, List.sum_nil, List.map_nil, add_zero]
  | cons Δ l ih =>
    simp only [stack, List.sum_cons, List.map_cons] at ih ⊢
    rw [show Uq + (Δ + l.sum) = (Uq + l.sum) + Δ by abel, scorePrefill_add_right, ih]
    ring

/-- **Fix (stacked skills, `k!`).** Any number of query-side skills absorb as a sum of
per-skill decode terms over the shared cold base, independently of enrollment order. -/
theorem mla_single_sided_stack_exact {dc dh dq : ℕ} (Uk : Mat dh dc) (Uq : Mat dh dq)
    (l l' : List (Mat dh dq)) (hp : l.Perm l') (c : Vec dc) (cq : Vec dq) :
    scorePrefill Uk (Uq + stack l) c cq =
      scoreDecode (absorbQ Uk Uq) c cq + (l.map fun Δ => scoreDecode (absorbQ Uk Δ) c cq).sum ∧
    scorePrefill Uk (Uq + stack l) c cq = scorePrefill Uk (Uq + stack l') c cq := by
  refine ⟨?_, by rw [stack_perm hp]⟩
  rw [scorePrefill_stack]
  simp only [prefill_eq_decode]

/-- **Fix (excision, `Hot == Cold`).** Subtracting a skill's absorbed term from the hot score
gives exactly the score without that skill; the cache is never touched. -/
theorem mla_single_sided_excision_exact {dc dh dq : ℕ} (Uk : Mat dh dc) (Uq Δ : Mat dh dq)
    (l : List (Mat dh dq)) (c : Vec dc) (cq : Vec dq) :
    scorePrefill Uk (Uq + stack (Δ :: l)) c cq - scoreDecode (absorbQ Uk Δ) c cq =
      scorePrefill Uk (Uq + stack l) c cq := by
  rw [scorePrefill_stack, scorePrefill_stack, ← prefill_eq_decode]
  simp only [List.map_cons, List.sum_cons]
  ring

/-- Excision works for a skill at any enrollment position (sticky removal, no resurrection). -/
theorem mla_single_sided_excision_any_position {dc dh dq : ℕ} (Uk : Mat dh dc)
    (Uq Δ : Mat dh dq) (l l' : List (Mat dh dq)) (hp : l.Perm (Δ :: l')) (c : Vec dc)
    (cq : Vec dq) :
    scorePrefill Uk (Uq + stack l) c cq - scoreDecode (absorbQ Uk Δ) c cq =
      scorePrefill Uk (Uq + stack l') c cq := by
  rw [stack_perm hp]
  exact mla_single_sided_excision_exact Uk Uq Δ l' c cq

def wUk : Mat 2 2 := ![![1, 2], ![3, -1]]
def wUq : Mat 2 2 := ![![2, 0], ![1, 4]]
def wDq1 : Mat 2 2 := ![![0, 1], ![2, 0]]
def wDq2 : Mat 2 2 := ![![-1, 2], ![0, 1]]
def vC : Vec 2 := ![2, -1]
def vCq : Vec 2 := ![1, 3]

/-- **Absorption witness 1 (query side, non-diagonal).** Hot prefill `105` equals absorbed
decode `91 + 14`; the skill term `14 ≠ 0` (not vacuous). -/
theorem mla_absorption_witness_query :
    scorePrefill wUk (wUq + wDq1) vC vCq = 105 ∧
    scoreDecode (absorbQ wUk wUq + absorbQ wUk wDq1) vC vCq = 105 ∧
    scoreDecode (absorbQ wUk wUq) vC vCq = 91 ∧
    scoreDecode (absorbQ wUk wDq1) vC vCq = 14 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    norm_num [scorePrefill, scoreDecode, absorbQ, mm, tr, dot, mv, wUk, wUq, wDq1, vC, vCq,
      Fin.sum_univ_two]

/-- **Absorption witness 2 (two stacked skills, `k!` and excision).** Both enrollment orders
give `126`; excising skill 2 by its absorbed term `21` gives exactly the one-skill score `105`. -/
theorem mla_absorption_witness_stack :
    scorePrefill wUk (wUq + stack [wDq1, wDq2]) vC vCq = 126 ∧
    scorePrefill wUk (wUq + stack [wDq2, wDq1]) vC vCq = 126 ∧
    scoreDecode (absorbQ wUk wDq2) vC vCq = 21 ∧
    scorePrefill wUk (wUq + stack [wDq2, wDq1]) vC vCq - scoreDecode (absorbQ wUk wDq2) vC vCq =
      scorePrefill wUk (wUq + stack [wDq1]) vC vCq := by
  refine ⟨?_, ?_, ?_, mla_single_sided_excision_exact wUk wUq wDq2 [wDq1] vC vCq⟩ <;>
    norm_num [stack, scorePrefill, scoreDecode, absorbQ, mm, tr, dot, mv, wUk, wDq1, wDq2,
      wUq, vC, vCq, Fin.sum_univ_two]

def wWo : Mat 1 2 := ![![1, 1]]
def wDo : Mat 1 2 := ![![2, 0]]
def wUv : Mat 2 2 := ![![1, 2], ![0, 1]]
def vOnes : Vec 2 := ![1, 1]

/-- **Absorption witness 3 (output side).** Hot prefill output `10` equals absorbed decode
`4 + 6`, with skill term `6 ≠ 0`. -/
theorem mla_absorption_witness_output :
    outPrefill (wWo + wDo) wUv vOnes 0 = 10 ∧
    outDecode (absorbO wWo wUv + absorbO wDo wUv) vOnes 0 = 10 ∧
    outDecode (absorbO wDo wUv) vOnes 0 = 6 := by
  refine ⟨?_, ?_, ?_⟩ <;>
    norm_num [outPrefill, outDecode, absorbO, mm, mv, wWo, wDo, wUv, vOnes, Fin.sum_univ_two]

def wUk23 : Mat 2 3 := ![![1, 0, 0], ![0, 1, 0]]
def wDk23 : Mat 2 3 := ![![0, 0, 1], ![1, 0, 0]]
def vC3 : Vec 3 := ![2, 5, 7]

/-- **Absorption witness 4 (key side, 3-dim latent read by a 2-dim head).** Hot `16` equals
absorbed `7 + 9`, skill term `9 ≠ 0`. -/
theorem mla_absorption_witness_key :
    scorePrefill (wUk23 + wDk23) wId2 vC3 vOnes = 16 ∧
    scoreDecode (absorbQ wUk23 wId2 + absorbQ wDk23 wId2) vC3 vOnes = 16 ∧
    scoreDecode (absorbQ wDk23 wId2) vC3 vOnes = 9 := by
  refine ⟨?_, ?_, ?_⟩ <;>
    norm_num [scorePrefill, scoreDecode, absorbQ, mm, tr, dot, mv, wUk23, wDk23, wId2, vC3,
      vOnes, Fin.sum_univ_two, Fin.sum_univ_three]

/-! ## 5. Bilinear dual-sided obstruction -/

/-- **Bilinear residual identity (weights).** Two-sided deltas on `(W_UK, W_UQ)` produce the
quadratic cross-term `ΔKᵀ ΔQ` in the absorbed weight. -/
theorem mla_bilinear_residual_identity {dc dh dq : ℕ} (Uk ΔK : Mat dh dc) (Uq ΔQ : Mat dh dq) :
    absorbQ (Uk + ΔK) (Uq + ΔQ) =
      absorbQ Uk Uq + absorbQ ΔK Uq + absorbQ Uk ΔQ + absorbQ ΔK ΔQ := by
  rw [absorbQ_add_left, absorbQ_add_right, absorbQ_add_right]
  abel

/-- **Bilinear residual identity (scores).** -/
theorem score_bilinear_expand {dc dh dq : ℕ} (Uk ΔK : Mat dh dc) (Uq ΔQ : Mat dh dq)
    (c : Vec dc) (cq : Vec dq) :
    scorePrefill (Uk + ΔK) (Uq + ΔQ) c cq =
      scorePrefill Uk Uq c cq + scorePrefill ΔK Uq c cq + scorePrefill Uk ΔQ c cq +
        scorePrefill ΔK ΔQ c cq := by
  rw [scorePrefill_add_left, scorePrefill_add_right, scorePrefill_add_right]
  ring

/-- **Separability law (Upper == Lower).** The two-sided score splits as a K-only part plus a
Q-only part for all edits iff every bilinear cross-term `⟨A c, B c_Q⟩` vanishes. -/
theorem dual_sided_separable_iff {dc dh dq : ℕ} (Uk : Mat dh dc) (Uq : Mat dh dq) (c : Vec dc)
    (cq : Vec dq) :
    (∃ (g : Mat dh dc → ℚ) (g' : Mat dh dq → ℚ),
        ∀ A B, scorePrefill (Uk + A) (Uq + B) c cq = g A + g' B) ↔
      ∀ (A : Mat dh dc) (B : Mat dh dq), scorePrefill A B c cq = 0 := by
  constructor
  · rintro ⟨g, g', H⟩ A B
    have e1 := H A B
    have e2 := H A 0
    have e3 := H 0 B
    have e4 := H 0 0
    rw [score_bilinear_expand] at e1 e2 e3 e4
    simp only [scorePrefill_zero_left, scorePrefill_zero_right] at e2 e3 e4
    linarith
  · intro H
    refine ⟨fun A => scorePrefill (Uk + A) Uq c cq, fun B => scorePrefill Uk B c cq, ?_⟩
    intro A B
    show scorePrefill (Uk + A) (Uq + B) c cq = scorePrefill (Uk + A) Uq c cq + scorePrefill Uk B c cq
    rw [score_bilinear_expand, scorePrefill_add_left, H A B]
    ring

/-- One nonzero cross-term already rules out any additive (linear-superposition) split. -/
theorem dual_sided_not_separable_of_cross {dc dh dq : ℕ} (Uk : Mat dh dc) (Uq : Mat dh dq)
    (A : Mat dh dc) (B : Mat dh dq) (c : Vec dc) (cq : Vec dq)
    (hx : scorePrefill A B c cq ≠ 0) :
    ¬ ∃ (g : Mat dh dc → ℚ) (g' : Mat dh dq → ℚ),
        ∀ A' B', scorePrefill (Uk + A') (Uq + B') c cq = g A' + g' B' :=
  fun hsep => hx ((dual_sided_separable_iff Uk Uq c cq).mp hsep A B)

/-- **Dual-sided excision residual.** Removing the Q-skill by its single-sided absorbed term
while the K-skill was co-active leaves exactly the stale cross-term behind. -/
theorem dual_sided_excision_residual {dc dh dq : ℕ} (Uk ΔK : Mat dh dc) (Uq ΔQ : Mat dh dq)
    (c : Vec dc) (cq : Vec dq) :
    scorePrefill (Uk + ΔK) (Uq + ΔQ) c cq - scoreDecode (absorbQ Uk ΔQ) c cq =
      scorePrefill (Uk + ΔK) Uq c cq + scorePrefill ΔK ΔQ c cq := by
  rw [← prefill_eq_decode, score_bilinear_expand, scorePrefill_add_left]
  ring

def wUq2 : Mat 2 2 := ![![2, 0], ![0, 2]]
def wDq3 : Mat 2 2 := ![![3, 0], ![0, 0]]

/-- **Bilinear dual-sided obstruction (countermodel 1).** True two-sided score `12`, additive
patch `9`, irreducible cross-term `3`; no K-only + Q-only split exists. -/
theorem mla_dual_sided_quadratic_obstruction :
    scorePrefill (wId2 + wE00) (wUq2 + wDq3) vOnes vOnes = 12 ∧
    scorePrefill wId2 wUq2 vOnes vOnes + scorePrefill wE00 wUq2 vOnes vOnes +
      scorePrefill wId2 wDq3 vOnes vOnes = 9 ∧
    scorePrefill wE00 wDq3 vOnes vOnes = 3 ∧
    ¬ ∃ (g : Mat 2 2 → ℚ) (g' : Mat 2 2 → ℚ),
        ∀ A B, scorePrefill (wId2 + A) (wUq2 + B) vOnes vOnes = g A + g' B := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · norm_num [scorePrefill, dot, mv, wId2, wE00, wUq2, wDq3, vOnes, Fin.sum_univ_two]
  · norm_num [scorePrefill, dot, mv, wId2, wE00, wUq2, wDq3, vOnes, Fin.sum_univ_two]
  · norm_num [scorePrefill, dot, mv, wE00, wDq3, vOnes, Fin.sum_univ_two]
  · refine dual_sided_not_separable_of_cross wId2 wUq2 wE00 wDq3 vOnes vOnes ?_
    norm_num [scorePrefill, dot, mv, wE00, wDq3, vOnes, Fin.sum_univ_two]

def wUkN : Mat 2 3 := ![![1, 0, 2], ![0, 1, -1]]
def wUqN : Mat 2 2 := ![![1, 1], ![0, 2]]
def wDkN : Mat 2 3 := ![![0, 1, 0], ![0, 0, 0]]
def wDqN : Mat 2 2 := ![![0, 1], ![0, 0]]
def vC3b : Vec 3 := ![1, 2, 3]
def vCqN : Vec 2 := ![1, -1]

/-- **Bilinear dual-sided obstruction (countermodel 2, non-diagonal, 3-dim latent).** Cross-term
`-2 ≠ 0`; excising the Q-skill by its absorbed term leaves exactly that stale `-2`. -/
theorem mla_dual_sided_obstruction_witness_b :
    scorePrefill wDkN wDqN vC3b vCqN = -2 ∧
    scorePrefill (wUkN + wDkN) (wUqN + wDqN) vC3b vCqN - scoreDecode (absorbQ wUkN wDqN) vC3b vCqN -
        scorePrefill (wUkN + wDkN) wUqN vC3b vCqN = -2 ∧
    ¬ ∃ (g : Mat 2 3 → ℚ) (g' : Mat 2 2 → ℚ),
        ∀ A B, scorePrefill (wUkN + A) (wUqN + B) vC3b vCqN = g A + g' B := by
  have hx : scorePrefill wDkN wDqN vC3b vCqN = -2 := by
    norm_num [scorePrefill, dot, mv, wDkN, wDqN, vC3b, vCqN, Fin.sum_univ_two, Fin.sum_univ_three]
  refine ⟨hx, ?_, dual_sided_not_separable_of_cross wUkN wUqN wDkN wDqN vC3b vCqN (by rw [hx]; norm_num)⟩
  rw [dual_sided_excision_residual, hx]
  ring

end V9M09

/-! ## Axiom audit -/

#print axioms V9M09.mla_stale_cache_drift
#print axioms V9M09.mla_down_delta_contaminates_cache
#print axioms V9M09.cache_only_excision_iff
#print axioms V9M09.mla_compressed_writer_forces_recompute
#print axioms V9M09.mla_invertible_writer_cache_only_witness
#print axioms V9M09.mla_writer_excision_requires_recompute
#print axioms V9M09.cache_locus_iff
#print axioms V9M09.cache_locus_read_side
#print axioms V9M09.cache_locus_writer_iff
#print axioms V9M09.cache_locus_upstream_iff
#print axioms V9M09.cache_locus_witness_kernel
#print axioms V9M09.cache_locus_witness_leak
#print axioms V9M09.cache_locus_depth_wall
#print axioms V9M09.mla_single_sided_absorption_exact
#print axioms V9M09.mla_single_sided_key_absorption_exact
#print axioms V9M09.mla_single_sided_stack_exact
#print axioms V9M09.mla_single_sided_excision_exact
#print axioms V9M09.mla_single_sided_excision_any_position
#print axioms V9M09.mla_absorption_witness_query
#print axioms V9M09.mla_absorption_witness_stack
#print axioms V9M09.mla_absorption_witness_output
#print axioms V9M09.mla_absorption_witness_key
#print axioms V9M09.mla_bilinear_residual_identity
#print axioms V9M09.score_bilinear_expand
#print axioms V9M09.dual_sided_separable_iff
#print axioms V9M09.dual_sided_excision_residual
#print axioms V9M09.mla_dual_sided_quadratic_obstruction
#print axioms V9M09.mla_dual_sided_obstruction_witness_b
