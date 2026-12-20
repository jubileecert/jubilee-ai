import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Data.List.Perm.Basic
import Mathlib.Data.Fin.VecNotation
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# V9-M11 — Exact RoPE / YaRN / M-RoPE orthogonal centralizer classification
#          and Abelian block-SO(2) phase robes

Fuses Stage-1 seeds Claude `F2-B06` and Track-B `F2-B07`.

Model.  A rotary plane is `ℝ²`; a real `2×2` matrix is the structure `M2`
(`[[a, b], [c, d]]`).  `rot θ` is the RoPE plane rotation, `refl c s` an in-plane
reflection.  A full head of dimension `d = 2n + k` (n rotary pairs, k non-rotary
dims — partial RoPE / MLA decoupled "nope" part) is described blockwise by
`RopeOp n k`: `2×2` rotary/rotary blocks, `2×1` rotary/non-rotary columns,
`1×2` non-rotary/rotary rows and a `k×k` non-rotary block.  `CommutesD φ U` is the
block-entry expansion of `D(φ) U = U D(φ)` for the block-diagonal RoPE operator
`D(φ) = diag(rot φ₁, …, rot φₙ, I_k)`.

Contents.
1. Obstructions: `refl_mul_rot` (`H R(θ) = R(-θ) H`), `householder_is_refl`
   (every in-plane Householder `I - 2uuᵀ/‖u‖²` is such a reflection),
   `rope_householder_reverses_offset` (`n - m ↦ m - n`),
   `key_reflection_sum_dependence` (key-side / cached-key fusion turns `n - m` into
   `m + n`), `post_rope_reflection_breaks_shift_invariance` (+ second countermodel),
   `householder_not_in_centralizer`.
2. Exact centralizer: `rot2_commutant_iff`, `rot2_orth_commutant_iff`,
   `intertwiner_vanish`, `rot_fixed_vector_vanish`, `rot_fixed_row_vanish`,
   `rope_commutant_iff`, `rope_orth_commutant_iff`,
   `rope_centralizer_all_positions` (RoPE), `yarn_centralizer` (YaRN / NTK),
   `mrope_centralizer` (M-RoPE), `generic_of_range` (standard frequency bridge).
   Sharpness walls (`Upper == Lower`): `degenerate_frequency_enlarges_centralizer`,
   `zero_frequency_mixes`, `orthogonality_needed`,
   `nonrot_orthogonal_part_nonabelian`.
3. Master law: `block_so2_phase_robe_master` — orthogonal, abelian, exact `k!`
   permutation invariance, RoPE-commuting, exact relative shift invariance even when
   fused post-RoPE into queries and cached keys, exact inverse excision
   (`Hot == Cold`).  Witnesses `phase_robe_witness_1/2`,
   `centralizer_witness_1/2`, `obstruction_witness_2`.

Scope (Proverbs 30).  Real-arithmetic model.  The `d×d` matrix equation is
stated in its block-entry form; orthogonality of the whole `d×d` operator is
used only through its diagonal `2×2` blocks (`rope_orth_commutant_iff`).
Floating point, bf16 kernels and live multi-GPU behaviour are not claimed here.
-/

set_option autoImplicit false

namespace JubileeV9.M11

noncomputable section

/-! ## Part 0 — `2×2` real matrices and plane vectors -/

/-- Real `2×2` matrix `[[a, b], [c, d]]`. -/
@[ext] structure M2 where
  a : ℝ
  b : ℝ
  c : ℝ
  d : ℝ

namespace M2

/-- Matrix product. -/
def mul (X Y : M2) : M2 :=
  ⟨X.a * Y.a + X.b * Y.c, X.a * Y.b + X.b * Y.d,
   X.c * Y.a + X.d * Y.c, X.c * Y.b + X.d * Y.d⟩

instance : Mul M2 := ⟨mul⟩

/-- Identity. -/
def one : M2 := ⟨1, 0, 0, 1⟩

/-- Zero matrix. -/
def zero : M2 := ⟨0, 0, 0, 0⟩

/-- Transpose. -/
def tr (X : M2) : M2 := ⟨X.a, X.c, X.b, X.d⟩

@[simp] theorem mul_a (X Y : M2) : (X * Y).a = X.a * Y.a + X.b * Y.c := rfl
@[simp] theorem mul_b (X Y : M2) : (X * Y).b = X.a * Y.b + X.b * Y.d := rfl
@[simp] theorem mul_c (X Y : M2) : (X * Y).c = X.c * Y.a + X.d * Y.c := rfl
@[simp] theorem mul_d (X Y : M2) : (X * Y).d = X.c * Y.b + X.d * Y.d := rfl
@[simp] theorem one_a : one.a = 1 := rfl
@[simp] theorem one_b : one.b = 0 := rfl
@[simp] theorem one_c : one.c = 0 := rfl
@[simp] theorem one_d : one.d = 1 := rfl
@[simp] theorem zero_a : zero.a = 0 := rfl
@[simp] theorem zero_b : zero.b = 0 := rfl
@[simp] theorem zero_c : zero.c = 0 := rfl
@[simp] theorem zero_d : zero.d = 0 := rfl
@[simp] theorem tr_a (X : M2) : (tr X).a = X.a := rfl
@[simp] theorem tr_b (X : M2) : (tr X).b = X.c := rfl
@[simp] theorem tr_c (X : M2) : (tr X).c = X.b := rfl
@[simp] theorem tr_d (X : M2) : (tr X).d = X.d := rfl

theorem mul_one' (X : M2) : X * one = X := by
  ext <;> simp

theorem one_mul' (X : M2) : one * X = X := by
  ext <;> simp

theorem mul_zero' (X : M2) : X * zero = zero := by
  ext <;> simp

theorem zero_mul' (X : M2) : zero * X = zero := by
  ext <;> simp

end M2

/-- A vector of one rotary plane. -/
abbrev V2 := ℝ × ℝ

/-- Matrix–vector product `X v`. -/
def app (X : M2) (v : V2) : V2 := (X.a * v.1 + X.b * v.2, X.c * v.1 + X.d * v.2)

/-- Row-vector–matrix product `r X`. -/
def rowApp (r : V2) (X : M2) : V2 := (r.1 * X.a + r.2 * X.c, r.1 * X.b + r.2 * X.d)

/-- Euclidean inner product on a plane. -/
def dot (v w : V2) : ℝ := v.1 * w.1 + v.2 * w.2

/-- RoPE plane rotation `R(θ)`. -/
def rot (θ : ℝ) : M2 := ⟨Real.cos θ, -Real.sin θ, Real.sin θ, Real.cos θ⟩

/-- In-plane reflection `[[c, s], [s, -c]]` (`c² + s² = 1` makes it a reflection). -/
def refl (c s : ℝ) : M2 := ⟨c, s, s, -c⟩

/-- Orthogonality `Xᵀ X = I`. -/
def IsOrth (X : M2) : Prop := M2.tr X * X = M2.one

/-- `X` is a scaled rotation `[[a, -c], [c, a]]`. -/
def ScaledRot (X : M2) : Prop := X.d = X.a ∧ X.b = -X.c

/-- Membership in `SO(2)`: a unit-norm scaled rotation. -/
def InSO2 (X : M2) : Prop := ScaledRot X ∧ X.a ^ 2 + X.c ^ 2 = 1

theorem app_mul (X Y : M2) (v : V2) : app (X * Y) v = app X (app Y v) := by
  simp only [app, M2.mul_a, M2.mul_b, M2.mul_c, M2.mul_d, Prod.mk.injEq]
  constructor <;> ring

theorem app_one (v : V2) : app M2.one v = v := by
  simp [app]

/-! ## Part 1 — rotation algebra -/

theorem rot_mul_rot (α β : ℝ) : rot α * rot β = rot (α + β) := by
  ext <;> simp only [rot, M2.mul_a, M2.mul_b, M2.mul_c, M2.mul_d, Real.cos_add,
    Real.sin_add] <;> ring

theorem rot_zero : rot 0 = M2.one := by
  ext <;> simp [rot]

theorem rot_comm (α β : ℝ) : rot α * rot β = rot β * rot α := by
  rw [rot_mul_rot, rot_mul_rot, add_comm]

theorem rot_orth (θ : ℝ) : IsOrth (rot θ) := by
  unfold IsOrth
  ext <;> simp only [rot, M2.mul_a, M2.mul_b, M2.mul_c, M2.mul_d, M2.tr_a, M2.tr_b,
    M2.tr_c, M2.tr_d, M2.one_a, M2.one_b, M2.one_c, M2.one_d] <;>
    first | ring1 | linear_combination Real.sin_sq_add_cos_sq θ

theorem rot_in_SO2 (θ : ℝ) : InSO2 (rot θ) :=
  ⟨⟨rfl, rfl⟩, Real.cos_sq_add_sin_sq θ⟩

/-- Relative-position law of RoPE inner products. -/
theorem dot_rot_rot (a b : ℝ) (x y : V2) :
    dot (app (rot a) x) (app (rot b) y) = dot x (app (rot (b - a)) y) := by
  simp only [dot, app, rot, Real.cos_sub, Real.sin_sub]
  ring

/-- Rotations are isometries of the plane inner product. -/
theorem dot_rot_same (φ : ℝ) (x y : V2) :
    dot (app (rot φ) x) (app (rot φ) y) = dot x y := by
  simp only [dot, app, rot]
  linear_combination (x.1 * y.1 + x.2 * y.2) * Real.sin_sq_add_cos_sq φ

/-- Standard RoPE score depends only on the offset `n - m`. -/
theorem rope_score_relative (θ : ℝ) (q k : V2) (m n : ℤ) :
    dot (app (rot ((m : ℝ) * θ)) q) (app (rot ((n : ℝ) * θ)) k)
      = dot q (app (rot (((n : ℝ) - m) * θ)) k) := by
  rw [dot_rot_rot, ← sub_mul]

/-! ## Part 2 — Householder obstructions (F2-B06 / F2-B07) -/

/-- **Anti-commutation.** `H R(θ) = R(-θ) H` for every in-plane reflection. -/
theorem refl_mul_rot (c s θ : ℝ) : refl c s * rot θ = rot (-θ) * refl c s := by
  ext <;> simp only [refl, rot, M2.mul_a, M2.mul_b, M2.mul_c, M2.mul_d, Real.cos_neg,
    Real.sin_neg] <;> ring

theorem refl_mul_refl {c s : ℝ} (h : c ^ 2 + s ^ 2 = 1) : refl c s * refl c s = M2.one := by
  ext <;> simp only [refl, M2.mul_a, M2.mul_b, M2.mul_c, M2.mul_d, M2.one_a, M2.one_b,
    M2.one_c, M2.one_d] <;> first | ring1 | linear_combination h

theorem refl_orth {c s : ℝ} (h : c ^ 2 + s ^ 2 = 1) : IsOrth (refl c s) := by
  have ht : M2.tr (refl c s) = refl c s := rfl
  unfold IsOrth
  rw [ht]
  exact refl_mul_refl h

/-- In-plane Householder reflection `v - 2 ⟨u, v⟩ / ⟨u, u⟩ · u`. -/
def householder2 (u v : V2) : V2 :=
  (v.1 - 2 * dot u v / dot u u * u.1, v.2 - 2 * dot u v / dot u u * u.2)

/-- Every in-plane Householder reflection is a `refl c s`. -/
theorem householder_is_refl (u v : V2) (hu : dot u u ≠ 0) :
    app (refl ((u.2 ^ 2 - u.1 ^ 2) / dot u u) (-2 * u.1 * u.2 / dot u u)) v
      = householder2 u v := by
  refine Prod.ext ?_ ?_ <;> simp only [app, refl, householder2] <;>
    field_simp <;> simp only [dot] <;> ring

/-- The Householder coefficients are a unit vector, so it is a genuine reflection. -/
theorem householder_refl_unit (u : V2) (hu : dot u u ≠ 0) :
    ((u.2 ^ 2 - u.1 ^ 2) / dot u u) ^ 2 + (-2 * u.1 * u.2 / dot u u) ^ 2 = 1 := by
  field_simp
  simp only [dot]
  ring

/-- Every in-plane Householder robe reverses RoPE rotations. -/
theorem householder_reverses_rot (u x : V2) (hu : dot u u ≠ 0) (θ : ℝ) :
    householder2 u (app (rot θ) x) = app (rot (-θ)) (householder2 u x) := by
  rw [← householder_is_refl u _ hu, ← householder_is_refl u _ hu, ← app_mul, ← app_mul,
    refl_mul_rot]

/-- **Offset reversal.** A reflection fused after RoPE on both `q` and `k` turns the
relative offset `n - m` into `m - n` (past and future swap). -/
theorem rope_householder_reverses_offset (c s θ : ℝ) (q k : V2) (m n : ℤ) :
    dot (app (refl c s) (app (rot ((m : ℝ) * θ)) q))
        (app (refl c s) (app (rot ((n : ℝ) * θ)) k))
      = dot (app (refl c s) q) (app (rot (((m : ℝ) - n) * θ)) (app (refl c s) k)) := by
  rw [← app_mul, ← app_mul, refl_mul_rot, refl_mul_rot, app_mul, app_mul, dot_rot_rot]
  have h : -((n : ℝ) * θ) - -((m : ℝ) * θ) = ((m : ℝ) - n) * θ := by ring
  rw [h]

/-- Attention score with a reflection fused into (cached) keys after RoPE. -/
def keyRefScore (c s θ : ℝ) (q k : V2) (m n : ℤ) : ℝ :=
  dot (app (rot ((m : ℝ) * θ)) q) (app (refl c s) (app (rot ((n : ℝ) * θ)) k))

/-- **Sum dependence.** Key-side fusion makes the score a function of `m + n`. -/
theorem key_reflection_sum_dependence (c s θ : ℝ) (q k : V2) (m n : ℤ) :
    keyRefScore c s θ q k m n
      = dot q (app (rot (-(((m : ℝ) + n) * θ))) (app (refl c s) k)) := by
  unfold keyRefScore
  rw [← app_mul (refl c s), refl_mul_rot, app_mul, dot_rot_rot]
  have h : -((n : ℝ) * θ) - (m : ℝ) * θ = -(((m : ℝ) + n) * θ) := by ring
  rw [h]

/-- **Countermodel 1.** A reflection fused into keys after RoPE breaks shift invariance:
score `1` at `(0,0)` but `-1` at `(1,1)`. -/
theorem post_rope_reflection_breaks_shift_invariance :
    keyRefScore 1 0 (Real.pi / 2) (1, 0) (1, 0) 0 0 = 1 ∧
    keyRefScore 1 0 (Real.pi / 2) (1, 0) (1, 0) (0 + 1) (0 + 1) = -1 ∧
    ∃ (θ : ℝ) (q k : V2) (m n t : ℤ),
      keyRefScore 1 0 θ q k (m + t) (n + t) ≠ keyRefScore 1 0 θ q k m n := by
  have h0 : keyRefScore 1 0 (Real.pi / 2) (1, 0) (1, 0) 0 0 = 1 := by
    simp [keyRefScore, dot, app, rot, refl]
  have h1 : keyRefScore 1 0 (Real.pi / 2) (1, 0) (1, 0) (0 + 1) (0 + 1) = -1 := by
    simp [keyRefScore, dot, app, rot, refl, Real.cos_pi_div_two, Real.sin_pi_div_two]
  refine ⟨h0, h1, Real.pi / 2, (1, 0), (1, 0), 0, 0, 1, ?_⟩
  rw [h0, h1]
  norm_num

/-- **Countermodel 2 (obstruction witness).** A second key pair: `-1` at `(0,0)`,
`+1` at `(1,1)`. -/
theorem obstruction_witness_2 :
    keyRefScore 1 0 (Real.pi / 2) (0, 1) (0, 1) 0 0 = -1 ∧
    keyRefScore 1 0 (Real.pi / 2) (0, 1) (0, 1) (0 + 1) (0 + 1) = 1 := by
  constructor
  · simp [keyRefScore, dot, app, rot, refl]
  · simp [keyRefScore, dot, app, rot, refl, Real.cos_pi_div_two, Real.sin_pi_div_two]

/-- **Wall.** No in-plane reflection commutes with a non-degenerate RoPE rotation. -/
theorem householder_not_in_centralizer {c s θ : ℝ} (h : c ^ 2 + s ^ 2 = 1)
    (hs : Real.sin θ ≠ 0) : refl c s * rot θ ≠ rot θ * refl c s := by
  intro heq
  have ha := congrArg M2.a heq
  have hb := congrArg M2.b heq
  simp only [refl, rot, M2.mul_a, M2.mul_b] at ha hb
  have hs0 : s = 0 := by
    have h2 : (2 * Real.sin θ) * s = 0 := by linear_combination ha
    rcases mul_eq_zero.mp h2 with h3 | h3
    · exact (hs (by linarith)).elim
    · exact h3
  have hc0 : c = 0 := by
    have h2 : (2 * Real.sin θ) * c = 0 := by linear_combination -hb
    rcases mul_eq_zero.mp h2 with h3 | h3
    · exact (hs (by linarith)).elim
    · exact h3
  rw [hs0, hc0] at h
  norm_num at h

/-! ## Part 3 — exact centralizer classification -/

/-- Core algebra: `A u = B v`, `B u = -A v`, `A ≠ 0` force `u = v = 0`. -/
theorem pair_kill {A B u v : ℝ} (hA : A ≠ 0) (h1 : A * u = B * v) (h2 : B * u = -(A * v)) :
    u = 0 ∧ v = 0 := by
  have hu : (A * A + B * B) * u = 0 := by linear_combination A * h1 + B * h2
  have hpos : A * A + B * B ≠ 0 := by
    intro h0
    apply hA
    have h3 : A * A = 0 := by nlinarith [mul_self_nonneg A, mul_self_nonneg B]
    exact mul_self_eq_zero.mp h3
  have hu0 : u = 0 := (mul_eq_zero.mp hu).resolve_left hpos
  subst hu0
  refine ⟨rfl, ?_⟩
  have h4 : A * v = 0 := by linear_combination h2
  exact (mul_eq_zero.mp h4).resolve_left hA

theorem cos_ne_one_of_sin_ne_zero {x : ℝ} (hs : Real.sin x ≠ 0) : Real.cos x ≠ 1 := by
  intro hc
  apply hs
  have h := Real.sin_sq_add_cos_sq x
  rw [hc] at h
  have h2 : Real.sin x * Real.sin x = 0 := by linear_combination h
  exact mul_self_eq_zero.mp h2

/-- Scaled rotations commute with every rotation. -/
theorem scaledRot_commutes_all {X : M2} (hX : ScaledRot X) (φ : ℝ) :
    rot φ * X = X * rot φ := by
  obtain ⟨hd, hb⟩ := hX
  ext <;> simp only [rot, M2.mul_a, M2.mul_b, M2.mul_c, M2.mul_d, hd, hb] <;> ring

/-- **`2×2` commutant.** For `sin θ ≠ 0`, `X` commutes with `R(θ)` iff it is a scaled
rotation. -/
theorem rot2_commutant_iff {θ : ℝ} (hs : Real.sin θ ≠ 0) (X : M2) :
    rot θ * X = X * rot θ ↔ ScaledRot X := by
  constructor
  · intro h
    have ha := congrArg M2.a h
    have hb := congrArg M2.b h
    simp only [rot, M2.mul_a, M2.mul_b] at ha hb
    have e1 : Real.sin θ * (X.b + X.c) = 0 := by linear_combination -ha
    have e2 : Real.sin θ * (X.a - X.d) = 0 := by linear_combination hb
    have f1 := (mul_eq_zero.mp e1).resolve_left hs
    have f2 := (mul_eq_zero.mp e2).resolve_left hs
    exact ⟨by linarith, by linarith⟩
  · intro hX
    exact scaledRot_commutes_all hX θ

theorem inSO2_orth {X : M2} (hX : InSO2 X) : IsOrth X := by
  obtain ⟨⟨hd, hb⟩, hn⟩ := hX
  unfold IsOrth
  ext <;> simp only [M2.mul_a, M2.mul_b, M2.mul_c, M2.mul_d, M2.tr_a, M2.tr_b, M2.tr_c,
    M2.tr_d, M2.one_a, M2.one_b, M2.one_c, M2.one_d, hd, hb] <;>
    first | ring1 | linear_combination hn

/-- **`2×2` orthogonal commutant.** For `sin θ ≠ 0`, an orthogonal `X` commutes with
`R(θ)` iff `X ∈ SO(2)`. -/
theorem rot2_orth_commutant_iff {θ : ℝ} (hs : Real.sin θ ≠ 0) (X : M2) :
    (IsOrth X ∧ rot θ * X = X * rot θ) ↔ InSO2 X := by
  constructor
  · rintro ⟨hO, hc⟩
    have hX := (rot2_commutant_iff hs X).mp hc
    refine ⟨hX, ?_⟩
    have ha := congrArg M2.a hO
    simp only [M2.mul_a, M2.tr_a, M2.tr_b, M2.one_a] at ha
    linear_combination ha
  · intro hX
    exact ⟨inSO2_orth hX, scaledRot_commutes_all hX.1 θ⟩

/-- **Cross-frequency intertwiners vanish.** If `cos α ≠ cos β` then
`R(α) X = X R(β)` forces `X = 0`: no RoPE-commuting map mixes distinct bands. -/
theorem intertwiner_vanish {α β : ℝ} (hcos : Real.cos α ≠ Real.cos β) (X : M2)
    (h : rot α * X = X * rot β) : X = M2.zero := by
  have h1 := congrArg M2.a h
  have h2 := congrArg M2.b h
  have h3 := congrArg M2.c h
  have h4 := congrArg M2.d h
  simp only [rot, M2.mul_a, M2.mul_b, M2.mul_c, M2.mul_d] at h1 h2 h3 h4
  have hA : Real.cos α - Real.cos β ≠ 0 := sub_ne_zero.mpr hcos
  obtain ⟨hu, hv⟩ := pair_kill (u := X.a + X.d) (v := X.c - X.b)
    (B := Real.sin α - Real.sin β) hA
    (by linear_combination h1 + h4) (by linear_combination h3 - h2)
  obtain ⟨hu', hv'⟩ := pair_kill (u := X.a - X.d) (v := X.c + X.b)
    (B := Real.sin α + Real.sin β) hA
    (by linear_combination h1 - h4) (by linear_combination h3 + h2)
  ext <;> simp only [M2.zero_a, M2.zero_b, M2.zero_c, M2.zero_d] <;> linarith

/-- A rotary/non-rotary column fixed by `R(α)` with `cos α ≠ 1` vanishes. -/
theorem rot_fixed_vector_vanish {α : ℝ} (h1 : Real.cos α ≠ 1) (w : V2)
    (h : app (rot α) w = w) : w = (0, 0) := by
  have e1 := congrArg Prod.fst h
  have e2 := congrArg Prod.snd h
  simp only [app, rot] at e1 e2
  have hA : Real.cos α - 1 ≠ 0 := sub_ne_zero.mpr h1
  obtain ⟨hu, hv⟩ := pair_kill (u := w.1) (v := w.2) (B := Real.sin α) hA
    (by linear_combination e1) (by linear_combination e2)
  exact Prod.ext hu hv

/-- A non-rotary/rotary row fixed by `R(α)` with `cos α ≠ 1` vanishes. -/
theorem rot_fixed_row_vanish {α : ℝ} (h1 : Real.cos α ≠ 1) (r : V2)
    (h : rowApp r (rot α) = r) : r = (0, 0) := by
  have e1 := congrArg Prod.fst h
  have e2 := congrArg Prod.snd h
  simp only [rowApp, rot] at e1 e2
  have hA : Real.cos α - 1 ≠ 0 := sub_ne_zero.mpr h1
  obtain ⟨hu, hv⟩ := pair_kill (u := r.1) (v := r.2) (B := -Real.sin α) hA
    (by linear_combination e1) (by linear_combination e2)
  exact Prod.ext hu hv

/-- A linear operator on a head with `n` rotary pairs and `k` non-rotary dims, in
block form. -/
structure RopeOp (n k : ℕ) where
  rr : Fin n → Fin n → M2
  rn : Fin n → Fin k → V2
  nr : Fin k → Fin n → V2
  nn : Fin k → Fin k → ℝ

/-- Block-entry form of `D(φ) U = U D(φ)` for `D(φ) = diag(rot φ₁, …, rot φₙ, I_k)`.
The `nn` block meets `I_k` on both sides, so it is unconstrained. -/
def CommutesD {n k : ℕ} (φ : Fin n → ℝ) (U : RopeOp n k) : Prop :=
  (∀ i j, rot (φ i) * U.rr i j = U.rr i j * rot (φ j)) ∧
  (∀ i l, app (rot (φ i)) (U.rn i l) = U.rn i l) ∧
  (∀ l j, rowApp (U.nr l j) (rot (φ j)) = U.nr l j)

/-- Block shape of the commutant: scaled rotations on the rotary diagonal, nothing
across bands or across the rotary/non-rotary split, anything on the non-rotary part. -/
def RobeShape {n k : ℕ} (U : RopeOp n k) : Prop :=
  (∀ i j, i ≠ j → U.rr i j = M2.zero) ∧ (∀ i, ScaledRot (U.rr i i)) ∧
  (∀ i l, U.rn i l = (0, 0)) ∧ (∀ l j, U.nr l j = (0, 0))

/-- Phase-robe shape: `RobeShape` with every rotary diagonal block in `SO(2)`. -/
def PhaseRobeShape {n k : ℕ} (U : RopeOp n k) : Prop :=
  (∀ i j, i ≠ j → U.rr i j = M2.zero) ∧ (∀ i, InSO2 (U.rr i i)) ∧
  (∀ i l, U.rn i l = (0, 0)) ∧ (∀ l j, U.nr l j = (0, 0))

/-- Distinct non-trivial frequencies: pairwise distinct cosines and `sin ≠ 0`. -/
def Generic {n : ℕ} (φ : Fin n → ℝ) : Prop :=
  (∀ i j, i ≠ j → Real.cos (φ i) ≠ Real.cos (φ j)) ∧ (∀ i, Real.sin (φ i) ≠ 0)

/-- Standard bridge: frequencies in `(0, π)` that are pairwise distinct are generic.
RoPE (`base^(-2i/d) ∈ (0, 1]`) and monotone YaRN / NTK rescalings satisfy this. -/
theorem generic_of_range {n : ℕ} (θ : Fin n → ℝ) (hpos : ∀ i, 0 < θ i)
    (hlt : ∀ i, θ i < Real.pi) (hinj : Function.Injective θ) : Generic θ := by
  refine ⟨fun i j hij hc => hij (hinj ?_),
    fun i => (Real.sin_pos_of_pos_of_lt_pi (hpos i) (hlt i)).ne'⟩
  exact Real.injOn_cos ⟨(hpos i).le, (hlt i).le⟩ ⟨(hpos j).le, (hlt j).le⟩ hc

/-- Every robe-shaped operator commutes with every block-diagonal rotation operator. -/
theorem robeShape_commutes {n k : ℕ} (φ : Fin n → ℝ) (U : RopeOp n k) (hS : RobeShape U) :
    CommutesD φ U := by
  obtain ⟨hoff, hdiag, hrn, hnr⟩ := hS
  refine ⟨?_, ?_, ?_⟩
  · intro i j
    by_cases hij : i = j
    · subst hij
      exact scaledRot_commutes_all (hdiag i) (φ i)
    · rw [hoff i j hij, M2.mul_zero', M2.zero_mul']
  · intro i l
    rw [hrn i l]
    simp [app]
  · intro l j
    rw [hnr l j]
    simp [rowApp]

/-- **Exact centralizer classification (`rope_commutant_iff`).** For generic angles,
`U` commutes with the RoPE operator iff it has robe shape. -/
theorem rope_commutant_iff {n k : ℕ} (φ : Fin n → ℝ) (hg : Generic φ) (U : RopeOp n k) :
    CommutesD φ U ↔ RobeShape U := by
  obtain ⟨hdist, hsin⟩ := hg
  constructor
  · rintro ⟨hrr, hrn, hnr⟩
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro i j hij
      exact intertwiner_vanish (hdist i j hij) _ (hrr i j)
    · intro i
      exact (rot2_commutant_iff (hsin i) _).mp (hrr i i)
    · intro i l
      exact rot_fixed_vector_vanish (cos_ne_one_of_sin_ne_zero (hsin i)) _ (hrn i l)
    · intro l j
      exact rot_fixed_row_vanish (cos_ne_one_of_sin_ne_zero (hsin j)) _ (hnr l j)
  · intro hS
    exact robeShape_commutes φ U hS

/-- **Orthogonal centralizer.** With orthogonal rotary diagonal blocks, `U` commutes with
the RoPE operator iff it is a block-`SO(2)` phase robe on the rotary pairs (any
non-rotary block). -/
theorem rope_orth_commutant_iff {n k : ℕ} (φ : Fin n → ℝ) (hg : Generic φ)
    (U : RopeOp n k) :
    (CommutesD φ U ∧ ∀ i, IsOrth (U.rr i i)) ↔ PhaseRobeShape U := by
  constructor
  · rintro ⟨hc, hO⟩
    obtain ⟨hoff, _, hrn, hnr⟩ := (rope_commutant_iff φ hg U).mp hc
    refine ⟨hoff, fun i => ?_, hrn, hnr⟩
    exact (rot2_orth_commutant_iff (hg.2 i) _).mp ⟨hO i, hc.1 i i⟩
  · rintro ⟨hoff, hso, hrn, hnr⟩
    exact ⟨robeShape_commutes φ U ⟨hoff, fun i => (hso i).1, hrn, hnr⟩,
      fun i => inSO2_orth (hso i)⟩

/-- **RoPE, all positions.** `U` commutes with `R(m θ)` for every position `m` iff it has
robe shape. -/
theorem rope_centralizer_all_positions {n k : ℕ} (θ : Fin n → ℝ) (hg : Generic θ)
    (U : RopeOp n k) :
    (∀ m : ℤ, CommutesD (fun i => (m : ℝ) * θ i) U) ↔ RobeShape U := by
  constructor
  · intro h
    have h1 := h 1
    simp only [Int.cast_one, one_mul] at h1
    exact (rope_commutant_iff θ hg U).mp h1
  · intro hS m
    exact robeShape_commutes _ U hS

/-- **YaRN / NTK.** Per-band rescaling `θᵢ / sᵢ` changes the frequencies, not the
planes: the centralizer keeps the same shape whenever the rescaled set is generic. -/
theorem yarn_centralizer {n k : ℕ} (θ s : Fin n → ℝ) (hg : Generic (fun i => θ i / s i))
    (U : RopeOp n k) :
    (∀ m : ℤ, CommutesD (fun i => (m : ℝ) * (θ i / s i)) U) ↔ RobeShape U :=
  rope_centralizer_all_positions (fun i => θ i / s i) hg U

/-- **M-RoPE.** Each pair reads the position of its section (`t`, `h`, `w`).  Commuting
for every position triple is equivalent to robe shape (text tokens have equal triples). -/
theorem mrope_centralizer {n k : ℕ} (θ : Fin n → ℝ) (sec : Fin n → Fin 3)
    (hg : Generic θ) (U : RopeOp n k) :
    (∀ pos : Fin 3 → ℤ, CommutesD (fun i => (pos (sec i) : ℝ) * θ i) U) ↔ RobeShape U := by
  constructor
  · intro h
    have h1 := h (fun _ => 1)
    simp only [Int.cast_one, one_mul] at h1
    exact (rope_commutant_iff θ hg U).mp h1
  · intro hS pos
    exact robeShape_commutes _ U hS

/-! ### Sharpness walls (`Upper == Lower`) -/

/-- Cross-band mixer: identity blocks everywhere on two rotary pairs. -/
def mixOp : RopeOp 2 0 where
  rr _ _ := M2.one
  rn _ l := l.elim0
  nr l _ := l.elim0
  nn l _ := l.elim0

/-- **Wall 1.** Equal frequencies enlarge the centralizer: the genericity hypothesis
cannot be dropped. -/
theorem degenerate_frequency_enlarges_centralizer (α : ℝ) :
    CommutesD (fun _ : Fin 2 => α) mixOp ∧ ¬ RobeShape mixOp := by
  refine ⟨⟨fun _ _ => ?_, fun _ l => l.elim0, fun l _ => l.elim0⟩, ?_⟩
  · show rot α * M2.one = M2.one * rot α
    rw [M2.mul_one', M2.one_mul']
  · rintro ⟨hoff, -⟩
    have h := congrArg M2.a (hoff 0 1 (by decide))
    simp [mixOp] at h

/-- **Wall 2.** A trivial frequency (`θ = 0`, `sin θ = 0`) lets reflections in. -/
theorem zero_frequency_mixes :
    rot 0 * refl 1 0 = refl 1 0 * rot 0 ∧ ¬ ScaledRot (refl 1 0) := by
  refine ⟨by rw [rot_zero, M2.mul_one', M2.one_mul'], ?_⟩
  rintro ⟨hd, -⟩
  simp only [refl] at hd
  norm_num at hd

/-- **Wall 3.** Orthogonality is needed for `SO(2)`: `2 I` commutes with every rotation
but is not orthogonal. -/
theorem orthogonality_needed :
    (∀ φ : ℝ, rot φ * (⟨2, 0, 0, 2⟩ : M2) = (⟨2, 0, 0, 2⟩ : M2) * rot φ) ∧
      ¬ IsOrth (⟨2, 0, 0, 2⟩ : M2) := by
  refine ⟨fun φ => scaledRot_commutes_all ⟨rfl, by norm_num⟩ φ, ?_⟩
  intro h
  have ha := congrArg M2.a h
  simp only [M2.mul_a, M2.tr_a, M2.tr_b, M2.one_a] at ha
  norm_num at ha

/-- **Wall 4.** The non-rotary `O(d_nonrot)` factor is not abelian (`d_nonrot ≥ 2`):
`k!` order invariance needs the non-rotary part restricted to an abelian subgroup
(phase robes use the identity there). -/
theorem nonrot_orthogonal_part_nonabelian :
    ∃ X Y : M2, IsOrth X ∧ IsOrth Y ∧ X * Y ≠ Y * X := by
  refine ⟨refl 1 0, rot (Real.pi / 2), refl_orth (by norm_num), rot_orth _, ?_⟩
  apply householder_not_in_centralizer (by norm_num)
  rw [Real.sin_pi_div_two]
  norm_num

/-! ## Part 4 — Abelian block-SO(2) phase robes: master law -/

/-- A phase robe acting pair-wise on a head's rotary part. -/
def robeApp {n : ℕ} (Φ : Fin n → ℝ) (x : Fin n → V2) : Fin n → V2 :=
  fun i => app (rot (Φ i)) (x i)

/-- The phase robe as a block operator (identity on the non-rotary dims). -/
def robeOp {n k : ℕ} (Φ : Fin n → ℝ) : RopeOp n k where
  rr i j := if i = j then rot (Φ i) else M2.zero
  rn _ _ := (0, 0)
  nr _ _ := (0, 0)
  nn l l' := if l = l' then 1 else 0

theorem robeOp_phaseRobeShape {n k : ℕ} (Φ : Fin n → ℝ) :
    PhaseRobeShape (robeOp (k := k) Φ) := by
  refine ⟨fun i j hij => by simp [robeOp, hij], fun i => ?_, fun _ _ => rfl,
    fun _ _ => rfl⟩
  have h : (robeOp (k := k) Φ).rr i i = rot (Φ i) := by simp [robeOp]
  rw [h]
  exact rot_in_SO2 (Φ i)

/-- Ordered composition of a list of single-plane phases. -/
def composeList : List ℝ → M2
  | [] => M2.one
  | φ :: l => rot φ * composeList l

theorem composeList_eq (l : List ℝ) : composeList l = rot l.sum := by
  induction l with
  | nil => simp [composeList, rot_zero]
  | cons φ l ih => rw [composeList, ih, rot_mul_rot, List.sum_cons]

/-- **`k!` invariance.** Any permutation of the enrollment order gives the same robe. -/
theorem phase_robe_perm_invariant {l l' : List ℝ} (h : l.Perm l') :
    composeList l = composeList l' := by
  rw [composeList_eq, composeList_eq, h.sum_eq]

/-- Per-pair composition of a list of whole-head phase robes. -/
def composeRobes {n : ℕ} (L : List (Fin n → ℝ)) (i : Fin n) : M2 :=
  composeList (L.map (fun Φ => Φ i))

theorem composeRobes_perm {n : ℕ} {L L' : List (Fin n → ℝ)} (h : L.Perm L') :
    composeRobes L = composeRobes L' := by
  funext i
  exact phase_robe_perm_invariant (h.map _)

/-- **Excision (`Hot == Cold`).** Pulling one enrolled robe off leaves exactly the
composition of the others, wherever it sat in the order. -/
theorem excise_member (φ : ℝ) {l l' : List ℝ} (h : l.Perm (φ :: l')) :
    rot (-φ) * composeList l = composeList l' := by
  rw [phase_robe_perm_invariant h, composeList_eq, composeList_eq, List.sum_cons,
    rot_mul_rot]
  congr 1
  ring

theorem robe_excision {n : ℕ} (Φ : Fin n → ℝ) (x : Fin n → V2) :
    robeApp (fun i => -Φ i) (robeApp Φ x) = x := by
  funext i
  simp only [robeApp]
  rw [← app_mul, rot_mul_rot]
  have h : -Φ i + Φ i = 0 := by ring
  rw [h, rot_zero, app_one]

theorem robe_abelian {n : ℕ} (Φ Ψ : Fin n → ℝ) (x : Fin n → V2) :
    robeApp Φ (robeApp Ψ x) = robeApp Ψ (robeApp Φ x) ∧
      robeApp Φ (robeApp Ψ x) = robeApp (fun i => Φ i + Ψ i) x := by
  constructor
  · funext i
    simp only [robeApp]
    rw [← app_mul, ← app_mul, rot_comm]
  · funext i
    simp only [robeApp]
    rw [← app_mul, rot_mul_rot]

/-- Multi-pair attention score with a query-side robe `Ψ` and a key-side robe `Φ`, both
fused after RoPE (into queries and cached keys). -/
def robedScore {n : ℕ} (θ Ψ Φ : Fin n → ℝ) (q k : Fin n → V2) (p r : ℤ) : ℝ :=
  ∑ i, dot (app (rot (Ψ i)) (app (rot ((p : ℝ) * θ i)) (q i)))
           (app (rot (Φ i)) (app (rot ((r : ℝ) * θ i)) (k i)))

theorem pair_robed (Ψ Φ a b : ℝ) (x y : V2) :
    dot (app (rot Ψ) (app (rot a) x)) (app (rot Φ) (app (rot b) y))
      = dot x (app (rot ((Φ + b) - (Ψ + a))) y) := by
  rw [← app_mul, ← app_mul, rot_mul_rot, rot_mul_rot, dot_rot_rot]

/-- **Exact shift invariance.** Phase robes fused post-RoPE keep the score a function of
`r - p`. -/
theorem phase_robe_shift_invariant {n : ℕ} (θ Ψ Φ : Fin n → ℝ) (q k : Fin n → V2)
    (p r t : ℤ) :
    robedScore θ Ψ Φ q k (p + t) (r + t) = robedScore θ Ψ Φ q k p r := by
  unfold robedScore
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [pair_robed, pair_robed]
  have h : (Φ i + ((r + t : ℤ) : ℝ) * θ i) - (Ψ i + ((p + t : ℤ) : ℝ) * θ i)
      = (Φ i + (r : ℝ) * θ i) - (Ψ i + (p : ℝ) * θ i) := by
    push_cast
    ring
  rw [h]

/-- **Exact score preservation.** The same robe on both sides leaves every score as the
bare RoPE score. -/
theorem phase_robe_score_exact {n : ℕ} (θ Φ : Fin n → ℝ) (q k : Fin n → V2) (p r : ℤ) :
    robedScore θ Φ Φ q k p r = robedScore θ (fun _ => 0) (fun _ => 0) q k p r := by
  unfold robedScore
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [pair_robed, pair_robed]
  have h : (Φ i + (r : ℝ) * θ i) - (Φ i + (p : ℝ) * θ i)
      = (0 + (r : ℝ) * θ i) - (0 + (p : ℝ) * θ i) := by ring
  rw [h]

/-- **Abelian block-SO(2) phase-robe master law.** -/
theorem block_so2_phase_robe_master {n k : ℕ} (θ φ Φ Ψ : Fin n → ℝ) :
    (∀ i, IsOrth (rot (Φ i)) ∧ InSO2 (rot (Φ i))) ∧
    (∀ i, rot (Φ i) * rot (Ψ i) = rot (Ψ i) * rot (Φ i) ∧
      rot (Φ i) * rot (Ψ i) = rot (Φ i + Ψ i)) ∧
    (∀ L L' : List (Fin n → ℝ), L.Perm L' → composeRobes L = composeRobes L') ∧
    CommutesD φ (robeOp (k := k) Φ) ∧
    (∀ (q k' : Fin n → V2) (p r t : ℤ),
      robedScore θ Ψ Φ q k' (p + t) (r + t) = robedScore θ Ψ Φ q k' p r) ∧
    (∀ x : Fin n → V2, robeApp (fun i => -Φ i) (robeApp Φ x) = x) := by
  refine ⟨fun i => ⟨rot_orth _, rot_in_SO2 _⟩, fun i => ⟨rot_comm _ _, rot_mul_rot _ _⟩,
    fun _ _ h => composeRobes_perm h, ?_, fun q k' p r t => phase_robe_shift_invariant θ Ψ Φ q k' p r t,
    robe_excision Φ⟩
  obtain ⟨hoff, hso, hrn, hnr⟩ := robeOp_phaseRobeShape (k := k) Φ
  exact robeShape_commutes φ _ ⟨hoff, fun i => (hso i).1, hrn, hnr⟩

/-! ## Part 5 — realizability witnesses -/

/-- Concrete two-band frequencies. -/
def θ2 : Fin 2 → ℝ := ![1, 1 / 2]

theorem θ2_generic : Generic θ2 := by
  refine generic_of_range θ2 (fun i => ?_) (fun i => ?_) ?_
  · fin_cases i <;> norm_num [θ2]
  · fin_cases i <;> norm_num [θ2] <;> linarith [Real.two_le_pi]
  · intro i j h
    fin_cases i <;> fin_cases j <;> first | rfl | norm_num [θ2] at h

/-- Cross-band swap on two rotary pairs plus one non-rotary dim. -/
def swapOp : RopeOp 2 1 where
  rr i j := if i = j then M2.zero else M2.one
  rn _ _ := (0, 0)
  nr _ _ := (0, 0)
  nn _ _ := 1

/-- **Centralizer witness 1.** The phase robe `(π/2, π)` commutes with RoPE at every
position for frequencies `(1, 1/2)` and has `SO(2)` phase-robe shape. -/
theorem centralizer_witness_1 :
    (∀ m : ℤ, CommutesD (fun i => (m : ℝ) * θ2 i) (robeOp (k := 1) ![Real.pi / 2, Real.pi])) ∧
      PhaseRobeShape (robeOp (k := 1) ![Real.pi / 2, Real.pi]) := by
  have hP := robeOp_phaseRobeShape (k := 1) ![Real.pi / 2, Real.pi]
  obtain ⟨hoff, hso, hrn, hnr⟩ := hP
  exact ⟨(rope_centralizer_all_positions θ2 θ2_generic _).mpr
    ⟨hoff, fun i => (hso i).1, hrn, hnr⟩, ⟨hoff, hso, hrn, hnr⟩⟩

/-- **Centralizer witness 2.** The (orthogonal) cross-band swap does not commute with
RoPE for frequencies `(1, 1/2)`. -/
theorem centralizer_witness_2 :
    ¬ ∀ m : ℤ, CommutesD (fun i => (m : ℝ) * θ2 i) swapOp := by
  intro h
  obtain ⟨hoff, -⟩ := (rope_centralizer_all_positions θ2 θ2_generic swapOp).mp h
  have h1 := congrArg M2.a (hoff 0 1 (by decide))
  simp [swapOp] at h1

/-- Single-pair key-side phase robe score (post-RoPE / cached-key fusion). -/
def keyRobeScore (φ θ : ℝ) (q k : V2) (m n : ℤ) : ℝ :=
  dot (app (rot ((m : ℝ) * θ)) q) (app (rot φ) (app (rot ((n : ℝ) * θ)) k))

theorem keyRobeScore_shift (φ θ : ℝ) (q k : V2) (m n t : ℤ) :
    keyRobeScore φ θ q k (m + t) (n + t) = keyRobeScore φ θ q k m n := by
  unfold keyRobeScore
  rw [← app_mul (rot φ), ← app_mul (rot φ), rot_mul_rot, rot_mul_rot, dot_rot_rot,
    dot_rot_rot]
  have h : φ + ((n + t : ℤ) : ℝ) * θ - ((m + t : ℤ) : ℝ) * θ
      = φ + (n : ℝ) * θ - (m : ℝ) * θ := by
    push_cast
    ring
  rw [h]

/-- **Phase-robe witness 1.** Key-side robe `φ = π/2` in the same slot where the
reflection failed: score `-1` at `(0,0)` and at `(1,1)`, and exact excision. -/
theorem phase_robe_witness_1 :
    keyRobeScore (Real.pi / 2) (Real.pi / 2) (1, 0) (0, 1) 0 0 = -1 ∧
    keyRobeScore (Real.pi / 2) (Real.pi / 2) (1, 0) (0, 1) (0 + 1) (0 + 1) = -1 ∧
    app (rot (-(Real.pi / 2))) (app (rot (Real.pi / 2)) (0, 1)) = (0, 1) := by
  refine ⟨?_, ?_, ?_⟩
  · simp [keyRobeScore, dot, app, rot, Real.cos_pi_div_two, Real.sin_pi_div_two]
  · rw [keyRobeScore_shift]
    simp [keyRobeScore, dot, app, rot, Real.cos_pi_div_two, Real.sin_pi_div_two]
  · rw [← app_mul, rot_mul_rot, neg_add_cancel, rot_zero, app_one]

/-- **Phase-robe witness 2.** `φ = π` on keys `(1,0)`: score `-1` at `(0,0)` and `(1,1)`;
robes `π/2` and `π` commute and compose to `3π/2`. -/
theorem phase_robe_witness_2 :
    keyRobeScore Real.pi (Real.pi / 2) (1, 0) (1, 0) 0 0 = -1 ∧
    keyRobeScore Real.pi (Real.pi / 2) (1, 0) (1, 0) (0 + 1) (0 + 1) = -1 ∧
    rot (Real.pi / 2) * rot Real.pi = rot Real.pi * rot (Real.pi / 2) ∧
    rot (Real.pi / 2) * rot Real.pi = rot (Real.pi / 2 + Real.pi) := by
  refine ⟨?_, ?_, rot_comm _ _, rot_mul_rot _ _⟩
  · simp [keyRobeScore, dot, app, rot]
  · rw [keyRobeScore_shift]
    simp [keyRobeScore, dot, app, rot]

end

end JubileeV9.M11

/-! ## Axiom audit -/
#print axioms JubileeV9.M11.refl_mul_rot
#print axioms JubileeV9.M11.householder_reverses_rot
#print axioms JubileeV9.M11.rope_householder_reverses_offset
#print axioms JubileeV9.M11.post_rope_reflection_breaks_shift_invariance
#print axioms JubileeV9.M11.householder_not_in_centralizer
#print axioms JubileeV9.M11.intertwiner_vanish
#print axioms JubileeV9.M11.rope_commutant_iff
#print axioms JubileeV9.M11.rope_orth_commutant_iff
#print axioms JubileeV9.M11.rope_centralizer_all_positions
#print axioms JubileeV9.M11.yarn_centralizer
#print axioms JubileeV9.M11.mrope_centralizer
#print axioms JubileeV9.M11.degenerate_frequency_enlarges_centralizer
#print axioms JubileeV9.M11.block_so2_phase_robe_master
#print axioms JubileeV9.M11.centralizer_witness_1
#print axioms JubileeV9.M11.centralizer_witness_2
#print axioms JubileeV9.M11.phase_robe_witness_1
#print axioms JubileeV9.M11.phase_robe_witness_2
