import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fin.VecNotation
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
# Jubilee AI v9.0 — V9-M14: Microscaling (`MXFP4` B=32, Blackwell `NVFP4` B=16, `MXFP8` B=32)
# Shared-Exponent Isolation, Block-Slack Certificate & Dual-Path Exact-Z Residual Sidecar

Domain F3 (Frontier Silicon Numerics) | Targeted Mathlib | Lean 4.36.0 (`-DwarningAsError=true`).
Zero proof holes, zero custom assumptions, standard kernel checking only.

## Unification of Stage-1 Barriers (Claude `F3-B04` + Track-B `F3-B02`)

1. **Part 1 — Exact Microscaling Lattice (`E2M1`, `E8M0`, `E4M3FN`) & Scale Selectors:**
   - Exact computable `minPow2Exp` with `Upper == Lower` `iff` binade characterization for
     unbounded `E8M0` shared exponents (`MXFP4` `C = 12`, `MXFP8` `C = 229376`).
   - Exact strictly monotone `E4M3FN` magnitude lattice (`e4m3Val : 0..126`) and Blackwell
     `NVFP4` (`B = 16`) shared scale selector `nvfp4ScaleCode` with exact `iff` window theorem.
   - Exact flush-to-zero `iff` laws (`2 * |x| < s`) and error/saturation bounds for `E2M1` and
     `E4M3FN`.
2. **Part 2 — Shared-Exponent Obstructions (`MXFP4` B=32, `NVFP4` B=16, `MXFP8` B=32):**
   - `mxfp4_single_channel_erases_sibling_and_breaks_hot_cold`: 32-element `MXFP4` countermodel
     (exponent shift `0 -> 4`, sibling flush `2 -> 0`, irreversible `Hot != Cold`, `k!` breakage `0 != 16`).
   - `nvfp4_b16_single_channel_erases_sibling_and_breaks_hot_cold`: 16-element Blackwell `NVFP4`
     countermodel (`E4M3FN` scale shift `code 1 -> 20`, sibling flush `8 -> 0`, `Hot != Cold`, `k!` breakage `0 != 24`).
   - `mxfp8_b32_single_channel_erases_sibling_and_breaks_hot_cold`: 32-element `MXFP8` countermodel
     (`E8M0` shift `0 -> 3` / `0 -> 6`, sibling flush `2 -> 0`, `Hot != Cold`, `k!` breakage `0 != 64`).
   - `mxfp4_exponent_shift_amplification_and_erasure_law`: parametric `2^de` flush-to-zero and
     grid-step amplification law.
3. **Part 3 — Constructive Fix A: Exact Block-Slack Zero-Drift Certificate (`Upper == Lower`):**
   - `mxfp4_slack_window_iff`, `mxfp4_slack_certificate_zero_sibling_drift` (with exact upper/lower
     sharpness walls), `mxfp4_slack_coordinate_sufficient` (binade anchor certificate),
     `nvfp4_slack_certificate_zero_sibling_drift`, `mxfp8_slack_certificate_zero_sibling_drift`.
   - Two concrete nontrivial realizability witnesses (`mxfp4_slack_witness_1`,
     `mxfp4_slack_witness_2_and_nvfp4`).
4. **Part 4 — Frozen-Scale Locality & Proverbs 30 Impossibility Walls:**
   - `frozen_scale_channel_local` (+ two concrete witnesses `frozen_local_witness_1`,
     `frozen_local_witness_2`).
   - `frozen_scale_saturation_wall` & `frozen_saturation_detector_iff` (Proverbs 30 Wall 1:
     frozen scale clips out-of-binade deltas at `12 * s`).
   - `downstream_unpinned_mx_impossibility_wall` (Proverbs 30 Wall 2: no frozen-base tweak stops
     sibling erasure inside an unpinned downstream dynamic microscaling quantizer once a delta
     crosses the binade ceiling).
5. **Part 5 — Constructive Fix B: Dual-Path Frozen-Local Exact-Z Residual Sidecar:**
   - `exactZAccum_perm` (`k!` permutation invariance of the exact integer accumulator).
   - `mxfp4_dual_path_sidecar_exact_hot_cold`: zero base mutation, exact `Hot == Cold`, `DelSHA == 0`
     for any digest, exact reversibility, zero sibling drift, `k!` invariance, and zero saturation.
   - `dual_path_sticky_cstar_and_safety_dominance`: sticky `C*` anti-resurrection and unconditional
     `SAFETY` dominance.
   - `mxfp4_nvfp4_mxfp8_dual_path_specialization` + two nontrivial realizability witnesses
     (`mxfp4_dual_path_witness_1`, `nvfp4_dual_path_witness_2_with_safety_and_cstar`).
-/

set_option autoImplicit false

namespace JubileeV9.M14

open scoped BigOperators
open Finset

/-! ============================================================================
## Part 1 — Exact Microscaling Lattice (`E2M1`, `E8M0`, `E4M3FN`) & Scale Selectors
============================================================================ -/

/-- Exact minimum power-of-two exponent `e` covering magnitude `m ≤ c * 2^e` (for `c > 0`).
    Computable for arbitrary `m : ℕ` without artificial exponent caps. -/
def minPow2Exp (c m : ℕ) : ℕ :=
  if h : c = 0 ∨ m ≤ c then 0
  else 1 + minPow2Exp c ((m + 1) / 2)
termination_by m
decreasing_by
  omega

/-- Coverage upper bound: `m ≤ c * 2^(minPow2Exp c m)` for every `c > 0` and `m`. -/
theorem minPow2Exp_covers (c m : ℕ) (hc : 0 < c) : m ≤ c * 2 ^ minPow2Exp c m := by
  induction m using Nat.strong_induction_on with
  | _ m ih =>
    unfold minPow2Exp
    split_ifs with h
    · rcases h with rfl | hle
      · omega
      · simpa using hle
    · have hnot : c ≠ 0 ∧ c < m := by omega
      have hlt : (m + 1) / 2 < m := by omega
      have hsub := ih ((m + 1) / 2) hlt
      rw [pow_add, pow_one]
      have hmul : c * (2 * 2 ^ minPow2Exp c ((m + 1) / 2)) =
          2 * (c * 2 ^ minPow2Exp c ((m + 1) / 2)) := by ring
      rw [hmul]
      omega

/-- Exact minimality lower bound: whenever `minPow2Exp c m > 0`, the previous binade `c * 2^(e-1)`
    is strictly exceeded by `m`. -/
theorem minPow2Exp_minimal (c m : ℕ) (hc : 0 < c) (hpos : 0 < minPow2Exp c m) :
    c * 2 ^ (minPow2Exp c m - 1) < m := by
  induction m using Nat.strong_induction_on with
  | _ m ih =>
    unfold minPow2Exp at hpos ⊢
    split_ifs at hpos ⊢ with h
    · omega
    · have hnot : c ≠ 0 ∧ c < m := by omega
      have hlt : (m + 1) / 2 < m := by omega
      simp only [Nat.add_sub_cancel_left]
      by_cases h0 : minPow2Exp c ((m + 1) / 2) = 0
      · rw [h0]; simpa using hnot.2
      · have hsub := ih ((m + 1) / 2) hlt (Nat.pos_of_ne_zero h0)
        have hrew : minPow2Exp c ((m + 1) / 2) = (minPow2Exp c ((m + 1) / 2) - 1) + 1 := by omega
        rw [hrew, pow_succ']
        have hmul : c * (2 * 2 ^ (minPow2Exp c ((m + 1) / 2) - 1)) =
            2 * (c * 2 ^ (minPow2Exp c ((m + 1) / 2) - 1)) := by ring
        rw [hmul]
        omega

/-- **Exact `Upper == Lower` Binade Characterization (`minPow2Exp_eq_iff`):**
    `minPow2Exp c m = e` if and only if `m` lies in the exact half-open binade
    `(c * 2^(e-1), c * 2^e]` (or `[0, c]` when `e = 0`). -/
theorem minPow2Exp_eq_iff (c m e : ℕ) (hc : 0 < c) :
    minPow2Exp c m = e ↔ m ≤ c * 2 ^ e ∧ (e = 0 ∨ c * 2 ^ (e - 1) < m) := by
  constructor
  · rintro rfl
    refine ⟨minPow2Exp_covers c m hc, ?_⟩
    by_cases h0 : minPow2Exp c m = 0
    · exact Or.inl h0
    · exact Or.inr (minPow2Exp_minimal c m hc (Nat.pos_of_ne_zero h0))
  · rintro ⟨hup, hlo⟩
    set k := minPow2Exp c m
    have hk_up : m ≤ c * 2 ^ k := minPow2Exp_covers c m hc
    have hle1 : k ≤ e := by
      by_contra hgt
      have hek : e ≤ k - 1 := by omega
      have hkpos : 0 < k := by omega
      have hk_lo : c * 2 ^ (k - 1) < m := minPow2Exp_minimal c m hc hkpos
      have hpow : 2 ^ e ≤ 2 ^ (k - 1) := Nat.pow_le_pow_right (by norm_num) hek
      have : c * 2 ^ e ≤ c * 2 ^ (k - 1) := Nat.mul_le_mul_left c hpow
      omega
    have hle2 : e ≤ k := by
      by_contra hgt
      have hke : k ≤ e - 1 := by omega
      rcases hlo with rfl | helo
      · omega
      · have hpow : 2 ^ k ≤ 2 ^ (e - 1) := Nat.pow_le_pow_right (by norm_num) hke
        have : c * 2 ^ k ≤ c * 2 ^ (e - 1) := Nat.mul_le_mul_left c hpow
        omega
    omega

/-- Monotonicity of `minPow2Exp` in the block maximum magnitude. -/
theorem minPow2Exp_mono {c m₁ m₂ : ℕ} (hc : 0 < c) (hle : m₁ ≤ m₂) :
    minPow2Exp c m₁ ≤ minPow2Exp c m₂ := by
  by_contra hgt
  have hpos : 0 < minPow2Exp c m₁ := by omega
  have h1 : c * 2 ^ (minPow2Exp c m₁ - 1) < m₁ := minPow2Exp_minimal c m₁ hc hpos
  have h2 : m₂ ≤ c * 2 ^ minPow2Exp c m₂ := minPow2Exp_covers c m₂ hc
  have hpow : 2 ^ minPow2Exp c m₂ ≤ 2 ^ (minPow2Exp c m₁ - 1) :=
    Nat.pow_le_pow_right (by norm_num) (by omega)
  have : c * 2 ^ minPow2Exp c m₂ ≤ c * 2 ^ (minPow2Exp c m₁ - 1) :=
    Nat.mul_le_mul_left c hpow
  omega

/-- OCP `E2M1` magnitude lattice `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` scaled by `2` into exact half-units:
    `{0, 1, 2, 3, 4, 6, 8, 12}` times any positive shared block scale `s`.
    Midpoints round away from zero so flush-to-zero occurs iff `2 * a < s`. -/
def e2m1QuantMag (s a : ℕ) : ℕ :=
  if 2 * a < s then 0
  else if 2 * a < 3 * s then 1 * s
  else if 2 * a < 5 * s then 2 * s
  else if 2 * a < 7 * s then 3 * s
  else if 2 * a < 10 * s then 4 * s
  else if 2 * a < 14 * s then 6 * s
  else if 2 * a < 20 * s then 8 * s
  else 12 * s

/-- Signed `E2M1` quantization at shared block scale `s`. -/
def e2m1QuantSigned (s : ℕ) (x : ℤ) : ℤ :=
  if x < 0 then -(e2m1QuantMag s x.natAbs : ℤ) else (e2m1QuantMag s x.natAbs : ℤ)

lemma e2m1QuantSigned_zero (s : ℕ) : e2m1QuantSigned s 0 = 0 := by
  unfold e2m1QuantSigned e2m1QuantMag
  split_ifs <;> omega

/-- **Exact `E2M1` Flush-to-Zero Threshold (`iff`):**
    At shared block scale `s > 0`, a signed channel `x` flushes to `0` if and only if `2 * |x| < s`. -/
theorem e2m1_flush_to_zero_iff (s : ℕ) (hs : 0 < s) (x : ℤ) :
    e2m1QuantSigned s x = 0 ↔ 2 * x.natAbs < s := by
  have hmag : e2m1QuantMag s x.natAbs = 0 ↔ 2 * x.natAbs < s := by
    unfold e2m1QuantMag
    split_ifs <;> omega
  unfold e2m1QuantSigned
  split_ifs <;> omega

/-- **Exact `E2M1` Grid Error & Saturation Law:**
    Inside dynamic range (`a ≤ 12 * s`), `|e2m1QuantMag s a - a| ≤ 2 * s` (scales linearly with `s`);
    above dynamic range (`12 * s ≤ a`), `e2m1QuantMag s a` clips strictly at `12 * s`. -/
theorem e2m1_grid_error_bound_and_saturation (s a : ℕ) :
    (a ≤ 12 * s → Int.natAbs ((e2m1QuantMag s a : ℤ) - (a : ℤ)) ≤ 2 * s) ∧
    (12 * s ≤ a → e2m1QuantMag s a = 12 * s) := by
  constructor
  · intro hle
    unfold e2m1QuantMag
    split_ifs <;> omega
  · intro hge
    unfold e2m1QuantMag
    split_ifs <;> omega

/-- Exact OCP `FP8 E4M3FN` nonnegative magnitude in `2^-9` subnormal units for code `c ∈ [0, 126]`
    (`c = 0 → 0`, `c = 1 → 1` (`2^-9`), `c = 8 → 8` (`2^-6`), `c = 56 → 512` (`1.0`),
     `c = 126 → 229376` (`448.0`); `c = 127` is `NaN`, no `Inf`). -/
def e4m3Val (c : ℕ) : ℕ :=
  if c < 8 then c else (8 + c % 8) * 2 ^ (c / 8 - 1)

lemma e4m3Val_lt_succ (c : ℕ) : e4m3Val c < e4m3Val (c + 1) := by
  unfold e4m3Val
  by_cases h1 : c + 1 < 8
  · have h0 : c < 8 := by omega
    simp only [h0, h1, ↓reduceIte]
    omega
  · by_cases h0 : c < 8
    · have hc7 : c = 7 := by omega
      subst hc7
      norm_num
    · simp only [h0, h1, ↓reduceIte]
      have hpos : 0 < 2 ^ (c / 8 - 1) := Nat.two_pow_pos _
      by_cases hrem : c % 8 < 7
      · have hdiv : (c + 1) / 8 = c / 8 := by omega
        have hmod : (c + 1) % 8 = c % 8 + 1 := by omega
        rw [hdiv, hmod]
        have : 8 + c % 8 < 8 + (c % 8 + 1) := by omega
        exact Nat.mul_lt_mul_of_pos_right this hpos
      · have hrem7 : c % 8 = 7 := by omega
        have hdiv : (c + 1) / 8 = c / 8 + 1 := by omega
        have hmod : (c + 1) % 8 = 0 := by omega
        have hge1 : 1 ≤ c / 8 := by omega
        rw [hdiv, hmod, hrem7]
        have hpow : 2 ^ (c / 8 + 1 - 1) = 2 * 2 ^ (c / 8 - 1) := by
          have : c / 8 + 1 - 1 = (c / 8 - 1) + 1 := by omega
          rw [this, pow_succ']
        rw [hpow]
        have h15 : (8 + 7) * 2 ^ (c / 8 - 1) = 15 * 2 ^ (c / 8 - 1) := by ring
        have h16 : (8 + 0) * (2 * 2 ^ (c / 8 - 1)) = 16 * 2 ^ (c / 8 - 1) := by ring
        rw [h15, h16]
        exact Nat.mul_lt_mul_of_pos_right (by norm_num) hpos

/-- Strict monotonicity of the OCP `E4M3FN` magnitude lattice. -/
theorem e4m3Val_strictMono {c₁ c₂ : ℕ} (hlt : c₁ < c₂) : e4m3Val c₁ < e4m3Val c₂ :=
  strictMono_nat_of_lt_succ e4m3Val_lt_succ hlt

/-- Positivity of `e4m3Val c` for every positive `E4M3FN` scale code `c ≥ 1`. -/
theorem e4m3Val_pos {c : ℕ} (hc : 1 ≤ c) : 0 < e4m3Val c := by
  have h0 : e4m3Val 0 = 0 := by norm_num [e4m3Val]
  rw [← h0]
  exact e4m3Val_strictMono (by omega)

/-- Blackwell `NVFP4` shared `E4M3FN` block-scale selector: scans `c = 1, 2, ..., 125`, returning
    the smallest positive `E4M3FN` scale code with `m ≤ 12 * e4m3Val c` (clamped at `126`). -/
def nvfp4ScaleAux (m : ℕ) : ℕ → ℕ
  | 0 => 126
  | k + 1 =>
    let c := 125 - k
    if m ≤ 12 * e4m3Val c then c else nvfp4ScaleAux m k

def nvfp4ScaleCode (m : ℕ) : ℕ := nvfp4ScaleAux m 125

lemma nvfp4ScaleAux_spec (m : ℕ) (hm : m ≤ 12 * e4m3Val 126) :
    ∀ k : ℕ, k ≤ 125 →
      126 - k ≤ nvfp4ScaleAux m k ∧
      nvfp4ScaleAux m k ≤ 126 ∧
      m ≤ 12 * e4m3Val (nvfp4ScaleAux m k) ∧
      (∀ c, 126 - k ≤ c → c < nvfp4ScaleAux m k → 12 * e4m3Val c < m)
  | 0, _ => by
    simp only [nvfp4ScaleAux]
    refine ⟨by omega, by omega, hm, ?_⟩
    intro c hc1 hc2
    omega
  | k + 1, hk => by
    unfold nvfp4ScaleAux
    dsimp only
    split_ifs with h
    · refine ⟨by omega, by omega, h, ?_⟩
      intro c hc1 hc2; omega
    · obtain ⟨h1, h2, h3, h4⟩ := nvfp4ScaleAux_spec m hm k (by omega)
      refine ⟨by omega, h2, h3, ?_⟩
      intro c hc1 hc2
      by_cases heq : c = 125 - k
      · subst heq; omega
      · exact h4 c (by omega) hc2

/-- **Exact Blackwell `NVFP4` Scale-Code Window (`iff`):**
    For any in-range maximum `m ≤ 12 * e4m3Val 126` and any positive `E4M3FN` code `1 ≤ c ≤ 126`,
    `nvfp4ScaleCode m = c` iff `m` sits in `(12 * e4m3Val (c-1), 12 * e4m3Val c]`. -/
theorem nvfp4ScaleCode_eq_iff (m c : ℕ) (hm : m ≤ 12 * e4m3Val 126) (hc1 : 1 ≤ c) (hc2 : c ≤ 126) :
    nvfp4ScaleCode m = c ↔ m ≤ 12 * e4m3Val c ∧ (c = 1 ∨ 12 * e4m3Val (c - 1) < m) := by
  obtain ⟨hr1, hr2, hcov, hmin⟩ := nvfp4ScaleAux_spec m hm 125 (by omega)
  change (nvfp4ScaleAux m 125 = c ↔ _)
  set r := nvfp4ScaleAux m 125
  constructor
  · rintro rfl
    refine ⟨hcov, ?_⟩
    by_cases h1 : r = 1
    · exact Or.inl h1
    · exact Or.inr (hmin (r - 1) (by omega) (by omega))
  · rintro ⟨hup, hlo⟩
    have hle1 : r ≤ c := by
      by_contra hgt
      have := hmin c (by omega) (by omega)
      omega
    have hle2 : c ≤ r := by
      by_contra hgt
      rcases hlo with rfl | helo
      · omega
      · have hcr : r ≤ c - 1 := by omega
        have hv : e4m3Val r ≤ e4m3Val (c - 1) := by
          rcases Nat.eq_or_lt_of_le hcr with heq | hlt
          · rw [heq]
          · exact le_of_lt (e4m3Val_strictMono hlt)
        have : 12 * e4m3Val r ≤ 12 * e4m3Val (c - 1) := Nat.mul_le_mul_left 12 hv
        omega
    omega

/-- Exact nearest-level `E4M3FN` element quantization at shared `E8M0` scale `s = 2^e` for `MXFP8`
    (in `2^-9` subnormal units; saturates finitely at `229376 * s = 448 * 512 * s`, zero `NaN`;
     midpoints round away from zero so flush-to-zero occurs iff `2 * a < s`). -/
def e4m3QuantMag (s a : ℕ) : ℕ :=
  if s = 0 then 0
  else if a ≥ 229376 * s then 229376 * s
  else if a < 16 * s then
    ((2 * a + s) / (2 * s)) * s
  else
    let j := minPow2Exp (16 * s) (a + 1)
    let d := 2 ^ j * s
    ((2 * a + d) / (2 * d)) * d

/-- Signed `E4M3FN` element quantization at shared `E8M0` scale `s`. -/
def e4m3QuantSigned (s : ℕ) (x : ℤ) : ℤ :=
  if x < 0 then -(e4m3QuantMag s x.natAbs : ℤ) else (e4m3QuantMag s x.natAbs : ℤ)

/-- **Exact `MXFP8` (`E4M3FN`) Flush-to-Zero Threshold (`iff`):**
    At shared `E8M0` scale `s > 0`, a signed channel `x` flushes to `0` iff `2 * |x| < s`. -/
theorem e4m3_flush_to_zero_iff (s : ℕ) (hs : 0 < s) (x : ℤ) :
    e4m3QuantSigned s x = 0 ↔ 2 * x.natAbs < s := by
  have hmag : e4m3QuantMag s x.natAbs = 0 ↔ 2 * x.natAbs < s := by
    unfold e4m3QuantMag
    have hs0 : s ≠ 0 := Nat.ne_of_gt hs
    simp only [hs0, ↓reduceIte]
    split_ifs with hsat hlow
    · constructor
      · intro h; omega
      · intro h; omega
    · constructor
      · intro h
        have hq : (2 * x.natAbs + s) / (2 * s) = 0 := by
          rcases Nat.mul_eq_zero.mp h with hq | hsz
          · exact hq
          · omega
        have hlt : 2 * x.natAbs + s < 2 * s := (Nat.div_eq_zero_iff_lt (by omega)).mp hq
        omega
      · intro h
        have hq : (2 * x.natAbs + s) / (2 * s) = 0 :=
          (Nat.div_eq_zero_iff_lt (by omega)).mpr (by omega)
        simp [hq]
    · set a := x.natAbs
      set j := minPow2Exp (16 * s) (a + 1)
      set d := 2 ^ j * s
      have hj_pos : 0 < j := by
        by_contra hj0
        have hjz : j = 0 := by omega
        have hcov := minPow2Exp_covers (16 * s) (a + 1) (by omega)
        change a + 1 ≤ 16 * s * 2 ^ j at hcov
        rw [hjz] at hcov
        omega
      have hmin := minPow2Exp_minimal (16 * s) (a + 1) (by omega) hj_pos
      have hd_pos : 0 < d := Nat.mul_pos (Nat.two_pow_pos j) hs
      have h8d : 8 * d < a + 1 := by
        have hpow : 2 ^ j = 2 * 2 ^ (j - 1) := by
          have : j = (j - 1) + 1 := by omega
          conv_lhs => rw [this, pow_succ']
        have hEq : 8 * d = 16 * s * 2 ^ (j - 1) := by
          dsimp [d]; rw [hpow]; ring
        rw [hEq]
        exact hmin
      have hq_pos : 0 < (2 * a + d) / (2 * d) := by
        rw [Nat.div_pos_iff]
        exact ⟨by omega, by omega⟩
      have hprod_pos : 0 < ((2 * a + d) / (2 * d)) * d := Nat.mul_pos hq_pos hd_pos
      constructor
      · intro h; omega
      · intro h; omega
  unfold e4m3QuantSigned
  split_ifs <;> omega

lemma e4m3QuantSigned_zero (s : ℕ) : e4m3QuantSigned s 0 = 0 := by
  by_cases hs : s = 0
  · simp [e4m3QuantSigned, e4m3QuantMag, hs]
  · exact (e4m3_flush_to_zero_iff s (Nat.pos_of_ne_zero hs) 0).mpr (by simp; omega)

/-! ### Block-Level Microscaling Operators (`MXFP4` B=32, `NVFP4` B=16, `MXFP8` B=32) -/

/-- Block maximum absolute magnitude across a microscaled block of size `B`. -/
def blockMax {B : ℕ} (x : Fin B → ℤ) : ℕ :=
  Finset.univ.sup (fun j => (x j).natAbs)

lemma blockMax_eq {B : ℕ} (x : Fin B → ℤ) (m : ℕ)
    (hle : ∀ j : Fin B, (x j).natAbs ≤ m) (hex : ∃ j : Fin B, (x j).natAbs = m) :
    blockMax x = m := by
  apply le_antisymm
  · exact Finset.sup_le (fun j _ => hle j)
  · obtain ⟨j, hj⟩ := hex
    rw [← hj]
    exact Finset.le_sup (f := fun i => (x i).natAbs) (mem_univ j)

/-- Shared `E8M0` exponent of an `MXFP4` (`E2M1`, `C = 12`) block. -/
def mxfp4Exp {B : ℕ} (x : Fin B → ℤ) : ℕ := minPow2Exp 12 (blockMax x)

/-- OCP `MXFP4` block quantizer: all `B` channels share `s = 2^(mxfp4Exp x)`. -/
def mxfp4Block {B : ℕ} (x : Fin B → ℤ) : Fin B → ℤ :=
  fun j => e2m1QuantSigned (2 ^ mxfp4Exp x) (x j)

/-- Shared `E4M3FN` scale code of a Blackwell `NVFP4` (`E2M1`, `B = 16`) block. -/
def nvfp4Code {B : ℕ} (x : Fin B → ℤ) : ℕ := nvfp4ScaleCode (blockMax x)

/-- Blackwell `NVFP4` block quantizer: all `B` channels share `s = e4m3Val (nvfp4Code x)`. -/
def nvfp4Block {B : ℕ} (x : Fin B → ℤ) : Fin B → ℤ :=
  fun j => e2m1QuantSigned (e4m3Val (nvfp4Code x)) (x j)

/-- Shared `E8M0` exponent of an `MXFP8` (`E4M3FN`, `C = 229376`) block. -/
def mxfp8Exp {B : ℕ} (x : Fin B → ℤ) : ℕ := minPow2Exp 229376 (blockMax x)

/-- OCP `MXFP8` block quantizer: all `B` channels share `s = 2^(mxfp8Exp x)`. -/
def mxfp8Block {B : ℕ} (x : Fin B → ℤ) : Fin B → ℤ :=
  fun j => e4m3QuantSigned (2 ^ mxfp8Exp x) (x j)

/-- Base-calibrated frozen-scale block quantizer (parameterized by any signed element quantizer). -/
def frozenBlock (q : ℕ → ℤ → ℤ) (s : ℕ) {B : ℕ} (x : Fin B → ℤ) : Fin B → ℤ :=
  fun j => q s (x j)

/-! ============================================================================
## Part 2 — Shared-Exponent Contamination Obstructions (`MXFP4`, `NVFP4`, `MXFP8`)
============================================================================ -/

/-- Concrete 32-element `MXFP4` base block (`ch 0 = 1.0`, `ch 1 = 1.0` in half-units; rest `0`). -/
def baseBlock32 : Fin 32 → ℤ := fun j => if j.val ≤ 1 then 2 else 0

/-- Single-channel edit touching ONLY channel `0` (`+50.0` = `+100` half-units). -/
def singleChanDelta32 : Fin 32 → ℤ := fun j => if j.val = 0 then 100 else 0

/-- First sparse edit for `MXFP4` `k!` order breakage (`ch 0 += +60.0` = `+120` half-units). -/
def orderDeltaA32 : Fin 32 → ℤ := fun j => if j.val = 0 then 120 else 0

/-- Second sparse edit for `MXFP4` `k!` order breakage (`ch 4 += +3.5` = `+7` half-units). -/
def orderDeltaB32 : Fin 32 → ℤ := fun j => if j.val = 4 then 7 else 0

/-- **OBSTRUCTION 1 (`mxfp4_single_channel_erases_sibling_and_breaks_hot_cold`):**
    On a 32-element `MXFP4` block, editing ONLY channel `0` (`Δ j = 0` for all `j ≠ 0`) shifts the
    shared `E8M0` exponent from `0` to `4` (`2^4 = 16×` coarsening), flushing untouched sibling
    channel `1` from `2` (`1.0`) to `0`. Subtracting `Δ` and re-quantizing CANNOT recover channel `1`
    (`0 ≠ 2`), irreversibly breaking `Hot == Cold` (`DelSHA != 0`). Moreover, sequential
    re-quantization of `(dA, dB)` vs `(dB, dA)` yields `0 ≠ 16` on channel `4`, breaking `k!`
    enrollment-order invariance. -/
theorem mxfp4_single_channel_erases_sibling_and_breaks_hot_cold :
    (∀ j : Fin 32, j.val ≠ 0 → singleChanDelta32 j = 0) ∧
    mxfp4Exp baseBlock32 = 0 ∧
    mxfp4Block baseBlock32 ⟨1, by omega⟩ = 2 ∧
    mxfp4Exp (fun j => baseBlock32 j + singleChanDelta32 j) = 4 ∧
    mxfp4Block (fun j => baseBlock32 j + singleChanDelta32 j) ⟨1, by omega⟩ = 0 ∧
    mxfp4Block (fun j => mxfp4Block (fun k => baseBlock32 k + singleChanDelta32 k) j -
      singleChanDelta32 j) ⟨1, by omega⟩ = 0 ∧
    mxfp4Block (fun j => mxfp4Block (fun k => baseBlock32 k + orderDeltaA32 k) j +
      orderDeltaB32 j) ⟨4, by omega⟩ = 0 ∧
    mxfp4Block (fun j => mxfp4Block (fun k => baseBlock32 k + orderDeltaB32 k) j +
      orderDeltaA32 j) ⟨4, by omega⟩ = 16 := by
  have hm0 : blockMax baseBlock32 = 2 := by
    apply blockMax_eq
    · intro j; simp only [baseBlock32]; split_ifs <;> norm_num
    · exact ⟨⟨0, by omega⟩, by simp [baseBlock32]⟩
  have he0 : mxfp4Exp baseBlock32 = 0 := by
    rw [mxfp4Exp, hm0, minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hm1 : blockMax (fun j => baseBlock32 j + singleChanDelta32 j) = 102 := by
    apply blockMax_eq
    · intro j; simp only [baseBlock32, singleChanDelta32]; split_ifs <;> norm_num
    · exact ⟨⟨0, by omega⟩, by simp [baseBlock32, singleChanDelta32]⟩
  have he1 : mxfp4Exp (fun j => baseBlock32 j + singleChanDelta32 j) = 4 := by
    rw [mxfp4Exp, hm1, minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hq0 : mxfp4Block baseBlock32 ⟨1, by omega⟩ = 2 := by
    unfold mxfp4Block; rw [he0]
    simp [baseBlock32, e2m1QuantSigned, e2m1QuantMag]
  have hq1 : mxfp4Block (fun j => baseBlock32 j + singleChanDelta32 j) ⟨1, by omega⟩ = 0 := by
    unfold mxfp4Block; dsimp only; rw [he1]
    simp [baseBlock32, singleChanDelta32, e2m1QuantSigned, e2m1QuantMag]
  have hq_unedit : mxfp4Block (fun j => mxfp4Block (fun k => baseBlock32 k + singleChanDelta32 k) j -
      singleChanDelta32 j) ⟨1, by omega⟩ = 0 := by
    change e2m1QuantSigned _ (mxfp4Block (fun k => baseBlock32 k + singleChanDelta32 k) ⟨1, by omega⟩ -
      singleChanDelta32 ⟨1, by omega⟩) = 0
    rw [hq1]
    simp [singleChanDelta32, e2m1QuantSigned_zero]
  -- Order (A then B)
  have hmA : blockMax (fun k => baseBlock32 k + orderDeltaA32 k) = 122 := by
    apply blockMax_eq
    · intro j; simp only [baseBlock32, orderDeltaA32]; split_ifs <;> omega
    · exact ⟨⟨0, by omega⟩, by simp [baseBlock32, orderDeltaA32]⟩
  have heA : mxfp4Exp (fun k => baseBlock32 k + orderDeltaA32 k) = 4 := by
    rw [mxfp4Exp, hmA, minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hmAB : blockMax (fun j => mxfp4Block (fun k => baseBlock32 k + orderDeltaA32 k) j +
      orderDeltaB32 j) = 128 := by
    apply blockMax_eq
    · intro j
      unfold mxfp4Block; dsimp only; rw [heA]
      simp only [baseBlock32, orderDeltaA32, orderDeltaB32]
      split_ifs <;> first | omega | norm_num [e2m1QuantSigned, e2m1QuantMag]
    · refine ⟨⟨0, by omega⟩, ?_⟩
      unfold mxfp4Block; dsimp only; rw [heA]
      simp [baseBlock32, orderDeltaA32, orderDeltaB32, e2m1QuantSigned, e2m1QuantMag]
  have heAB : mxfp4Exp (fun j => mxfp4Block (fun k => baseBlock32 k + orderDeltaA32 k) j +
      orderDeltaB32 j) = 4 := by
    rw [mxfp4Exp, hmAB, minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hAB4 : mxfp4Block (fun j => mxfp4Block (fun k => baseBlock32 k + orderDeltaA32 k) j +
      orderDeltaB32 j) ⟨4, by omega⟩ = 0 := by
    change e2m1QuantSigned (2 ^ mxfp4Exp _) (mxfp4Block (fun k => baseBlock32 k + orderDeltaA32 k) ⟨4, by omega⟩ +
      orderDeltaB32 ⟨4, by omega⟩) = 0
    rw [heAB]
    change e2m1QuantSigned _ (e2m1QuantSigned (2 ^ mxfp4Exp _) _ + _) = 0
    rw [heA]
    simp [baseBlock32, orderDeltaA32, orderDeltaB32, e2m1QuantSigned, e2m1QuantMag]
  -- Order (B then A)
  have hmB : blockMax (fun k => baseBlock32 k + orderDeltaB32 k) = 7 := by
    apply blockMax_eq
    · intro j; simp only [baseBlock32, orderDeltaB32]; split_ifs <;> omega
    · exact ⟨⟨4, by omega⟩, by simp [baseBlock32, orderDeltaB32]⟩
  have heB : mxfp4Exp (fun k => baseBlock32 k + orderDeltaB32 k) = 0 := by
    rw [mxfp4Exp, hmB, minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hmBA : blockMax (fun j => mxfp4Block (fun k => baseBlock32 k + orderDeltaB32 k) j +
      orderDeltaA32 j) = 122 := by
    apply blockMax_eq
    · intro j
      unfold mxfp4Block; dsimp only; rw [heB]
      simp only [baseBlock32, orderDeltaA32, orderDeltaB32]
      split_ifs <;> first | omega | norm_num [e2m1QuantSigned, e2m1QuantMag]
    · refine ⟨⟨0, by omega⟩, ?_⟩
      unfold mxfp4Block; dsimp only; rw [heB]
      simp [baseBlock32, orderDeltaA32, orderDeltaB32, e2m1QuantSigned, e2m1QuantMag]
  have heBA : mxfp4Exp (fun j => mxfp4Block (fun k => baseBlock32 k + orderDeltaB32 k) j +
      orderDeltaA32 j) = 4 := by
    rw [mxfp4Exp, hmBA, minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hBA4 : mxfp4Block (fun j => mxfp4Block (fun k => baseBlock32 k + orderDeltaB32 k) j +
      orderDeltaA32 j) ⟨4, by omega⟩ = 16 := by
    change e2m1QuantSigned (2 ^ mxfp4Exp _) (mxfp4Block (fun k => baseBlock32 k + orderDeltaB32 k) ⟨4, by omega⟩ +
      orderDeltaA32 ⟨4, by omega⟩) = 16
    rw [heBA]
    change e2m1QuantSigned _ (e2m1QuantSigned (2 ^ mxfp4Exp _) _ + _) = 16
    rw [heB]
    simp [baseBlock32, orderDeltaA32, orderDeltaB32, e2m1QuantSigned, e2m1QuantMag]
  refine ⟨fun j hj => by simp [singleChanDelta32, hj], he0, hq0, he1, hq1, hq_unedit, hAB4, hBA4⟩

/-- Concrete 16-element Blackwell `NVFP4` base block (`ch 0 = 8`, `ch 1 = 8` in `2^-10` units). -/
def nvBase16 : Fin 16 → ℤ := fun j => if j.val ≤ 1 then 8 else 0

/-- Single-channel edit touching ONLY channel `0` (`+280` in `2^-10` units). -/
def nvSingleDelta16 : Fin 16 → ℤ := fun j => if j.val = 0 then 280 else 0

/-- Partner sparse edit for Blackwell `NVFP4` `k!` order breakage (`ch 4 += +11`). -/
def nvOrderDeltaB16 : Fin 16 → ℤ := fun j => if j.val = 4 then 11 else 0

/-- **OBSTRUCTION 2 (Blackwell `NVFP4` `B = 16` Sibling Erasure, `Hot != Cold`, & `k!` Breakage):**
    Editing ONLY channel `0` of a 16-element `NVFP4` (`E2M1 + E4M3FN`) block jumps the shared
    `E4M3FN` scale code from `1` (`s = 1`) to `20` (`s = 24`), flushing untouched sibling channel `1`
    from `8` to `0`, irreversibly breaking `Hot == Cold`, and diverging between `(dA, dB)` (`0`)
    and `(dB, dA)` (`24`) on channel `4`. -/
theorem nvfp4_b16_single_channel_erases_sibling_and_breaks_hot_cold :
    (∀ j : Fin 16, j.val ≠ 0 → nvSingleDelta16 j = 0) ∧
    nvfp4Code nvBase16 = 1 ∧
    nvfp4Block nvBase16 ⟨1, by omega⟩ = 8 ∧
    nvfp4Code (fun j => nvBase16 j + nvSingleDelta16 j) = 20 ∧
    nvfp4Block (fun j => nvBase16 j + nvSingleDelta16 j) ⟨1, by omega⟩ = 0 ∧
    nvfp4Block (fun j => nvfp4Block (fun k => nvBase16 k + nvSingleDelta16 k) j -
      nvSingleDelta16 j) ⟨1, by omega⟩ = 0 ∧
    nvfp4Block (fun j => nvfp4Block (fun k => nvBase16 k + nvSingleDelta16 k) j +
      nvOrderDeltaB16 j) ⟨4, by omega⟩ = 0 ∧
    nvfp4Block (fun j => nvfp4Block (fun k => nvBase16 k + nvOrderDeltaB16 k) j +
      nvSingleDelta16 j) ⟨4, by omega⟩ = 24 := by
  have hm0 : blockMax nvBase16 = 8 := by
    apply blockMax_eq
    · intro j; simp only [nvBase16]; split_ifs <;> norm_num
    · exact ⟨⟨0, by omega⟩, by simp [nvBase16]⟩
  have hc0 : nvfp4Code nvBase16 = 1 := by
    rw [nvfp4Code, hm0, nvfp4ScaleCode_eq_iff _ _ (by norm_num [e4m3Val]) (by norm_num) (by norm_num)]
    norm_num [e4m3Val]
  have hm1 : blockMax (fun j => nvBase16 j + nvSingleDelta16 j) = 288 := by
    apply blockMax_eq
    · intro j; simp only [nvBase16, nvSingleDelta16]; split_ifs <;> norm_num
    · exact ⟨⟨0, by omega⟩, by simp [nvBase16, nvSingleDelta16]⟩
  have hc1 : nvfp4Code (fun j => nvBase16 j + nvSingleDelta16 j) = 20 := by
    rw [nvfp4Code, hm1, nvfp4ScaleCode_eq_iff _ _ (by norm_num [e4m3Val]) (by norm_num) (by norm_num)]
    norm_num [e4m3Val]
  have hq0 : nvfp4Block nvBase16 ⟨1, by omega⟩ = 8 := by
    unfold nvfp4Block; rw [hc0]
    simp [nvBase16, e4m3Val, e2m1QuantSigned, e2m1QuantMag]
  have hq1 : nvfp4Block (fun j => nvBase16 j + nvSingleDelta16 j) ⟨1, by omega⟩ = 0 := by
    unfold nvfp4Block; dsimp only; rw [hc1]
    simp [nvBase16, nvSingleDelta16, e4m3Val, e2m1QuantSigned, e2m1QuantMag]
  have hq_un : nvfp4Block (fun j => nvfp4Block (fun k => nvBase16 k + nvSingleDelta16 k) j -
      nvSingleDelta16 j) ⟨1, by omega⟩ = 0 := by
    change e2m1QuantSigned _ (nvfp4Block (fun k => nvBase16 k + nvSingleDelta16 k) ⟨1, by omega⟩ -
      nvSingleDelta16 ⟨1, by omega⟩) = 0
    rw [hq1]
    simp [nvSingleDelta16, e2m1QuantSigned_zero]
  -- Order (A then B)
  have hmAB : blockMax (fun j => nvfp4Block (fun k => nvBase16 k + nvSingleDelta16 k) j +
      nvOrderDeltaB16 j) = 288 := by
    apply blockMax_eq
    · intro j
      unfold nvfp4Block; dsimp only; rw [hc1]
      simp only [nvBase16, nvSingleDelta16, nvOrderDeltaB16]
      split_ifs <;> first | omega | norm_num [e4m3Val, e2m1QuantSigned, e2m1QuantMag]
    · refine ⟨⟨0, by omega⟩, ?_⟩
      unfold nvfp4Block; dsimp only; rw [hc1]
      simp [nvBase16, nvSingleDelta16, nvOrderDeltaB16, e4m3Val, e2m1QuantSigned, e2m1QuantMag]
  have hcAB : nvfp4Code (fun j => nvfp4Block (fun k => nvBase16 k + nvSingleDelta16 k) j +
      nvOrderDeltaB16 j) = 20 := by
    rw [nvfp4Code, hmAB, nvfp4ScaleCode_eq_iff _ _ (by norm_num [e4m3Val]) (by norm_num) (by norm_num)]
    norm_num [e4m3Val]
  have hAB4 : nvfp4Block (fun j => nvfp4Block (fun k => nvBase16 k + nvSingleDelta16 k) j +
      nvOrderDeltaB16 j) ⟨4, by omega⟩ = 0 := by
    change e2m1QuantSigned (e4m3Val (nvfp4Code _))
      (nvfp4Block (fun k => nvBase16 k + nvSingleDelta16 k) ⟨4, by omega⟩ + nvOrderDeltaB16 ⟨4, by omega⟩) = 0
    rw [hcAB]
    change e2m1QuantSigned _ (e2m1QuantSigned (e4m3Val (nvfp4Code _)) _ + _) = 0
    rw [hc1]
    simp [nvBase16, nvSingleDelta16, nvOrderDeltaB16, e4m3Val, e2m1QuantSigned, e2m1QuantMag]
  -- Order (B then A)
  have hmB : blockMax (fun k => nvBase16 k + nvOrderDeltaB16 k) = 11 := by
    apply blockMax_eq
    · intro j; simp only [nvBase16, nvOrderDeltaB16]; split_ifs <;> omega
    · exact ⟨⟨4, by omega⟩, by simp [nvBase16, nvOrderDeltaB16]⟩
  have hcB : nvfp4Code (fun k => nvBase16 k + nvOrderDeltaB16 k) = 1 := by
    rw [nvfp4Code, hmB, nvfp4ScaleCode_eq_iff _ _ (by norm_num [e4m3Val]) (by norm_num) (by norm_num)]
    norm_num [e4m3Val]
  have hmBA : blockMax (fun j => nvfp4Block (fun k => nvBase16 k + nvOrderDeltaB16 k) j +
      nvSingleDelta16 j) = 288 := by
    apply blockMax_eq
    · intro j
      unfold nvfp4Block; dsimp only; rw [hcB]
      simp only [nvBase16, nvSingleDelta16, nvOrderDeltaB16]
      split_ifs <;> first | omega | norm_num [e4m3Val, e2m1QuantSigned, e2m1QuantMag]
    · refine ⟨⟨0, by omega⟩, ?_⟩
      unfold nvfp4Block; dsimp only; rw [hcB]
      simp [nvBase16, nvSingleDelta16, nvOrderDeltaB16, e4m3Val, e2m1QuantSigned, e2m1QuantMag]
  have hcBA : nvfp4Code (fun j => nvfp4Block (fun k => nvBase16 k + nvOrderDeltaB16 k) j +
      nvSingleDelta16 j) = 20 := by
    rw [nvfp4Code, hmBA, nvfp4ScaleCode_eq_iff _ _ (by norm_num [e4m3Val]) (by norm_num) (by norm_num)]
    norm_num [e4m3Val]
  have hBA4 : nvfp4Block (fun j => nvfp4Block (fun k => nvBase16 k + nvOrderDeltaB16 k) j +
      nvSingleDelta16 j) ⟨4, by omega⟩ = 24 := by
    change e2m1QuantSigned (e4m3Val (nvfp4Code _))
      (nvfp4Block (fun k => nvBase16 k + nvOrderDeltaB16 k) ⟨4, by omega⟩ + nvSingleDelta16 ⟨4, by omega⟩) = 24
    rw [hcBA]
    change e2m1QuantSigned _ (e2m1QuantSigned (e4m3Val (nvfp4Code _)) _ + _) = 24
    rw [hcB]
    simp [nvBase16, nvSingleDelta16, nvOrderDeltaB16, e4m3Val, e2m1QuantSigned, e2m1QuantMag]
  refine ⟨fun j hj => by simp [nvSingleDelta16, hj], hc0, hq0, hc1, hq1, hq_un, hAB4, hBA4⟩

/-- Concrete 32-element `MXFP8` (`E4M3FN + E8M0`) base block (`ch 0 = 10`, `ch 1 = 2` in `2^-9` units). -/
def mxfp8Base32 : Fin 32 → ℤ := fun j => if j.val = 0 then 10 else if j.val = 1 then 2 else 0

/-- Single-channel `MXFP8` edit (`ch 0 += +8000000`, pushing `E8M0` exponent `0 -> 6`, `s = 64`). -/
def mxfp8DeltaA32 : Fin 32 → ℤ := fun j => if j.val = 0 then 8000000 else 0

/-- Partner sparse `MXFP8` edit (`ch 4 += +31`, crossing `31 -> 32 -> 64` vs `31 -> 0` under `s = 64`). -/
def mxfp8DeltaB32 : Fin 32 → ℤ := fun j => if j.val = 4 then 31 else 0

/-- **OBSTRUCTION 3 (`MXFP8` `B = 32` Sibling Erasure, `Hot != Cold`, & `k!` Breakage):**
    Even in 8-bit `MXFP8` (`E4M3FN + E8M0`), editing ONLY channel `0` shifts `E8M0` from `0` to `6`
    (`s = 64`), erasing untouched sibling channel `1` (`2 -> 0`), permanently breaking `Hot == Cold`,
    and splitting sequential `(dA, dB)` (`0`) vs `(dB, dA)` (`64`) on channel `4`. -/
theorem mxfp8_b32_single_channel_erases_sibling_and_breaks_hot_cold :
    (∀ j : Fin 32, j.val ≠ 0 → mxfp8DeltaA32 j = 0) ∧
    mxfp8Exp mxfp8Base32 = 0 ∧
    mxfp8Block mxfp8Base32 ⟨1, by omega⟩ = 2 ∧
    mxfp8Exp (fun j => mxfp8Base32 j + mxfp8DeltaA32 j) = 6 ∧
    mxfp8Block (fun j => mxfp8Base32 j + mxfp8DeltaA32 j) ⟨1, by omega⟩ = 0 ∧
    mxfp8Block (fun j => mxfp8Block (fun k => mxfp8Base32 k + mxfp8DeltaA32 k) j -
      mxfp8DeltaA32 j) ⟨1, by omega⟩ = 0 ∧
    mxfp8Block (fun j => mxfp8Block (fun k => mxfp8Base32 k + mxfp8DeltaA32 k) j +
      mxfp8DeltaB32 j) ⟨4, by omega⟩ = 0 ∧
    mxfp8Block (fun j => mxfp8Block (fun k => mxfp8Base32 k + mxfp8DeltaB32 k) j +
      mxfp8DeltaA32 j) ⟨4, by omega⟩ = 64 := by
  have hm0 : blockMax mxfp8Base32 = 10 := by
    apply blockMax_eq
    · intro j; simp only [mxfp8Base32]; split_ifs <;> norm_num
    · exact ⟨⟨0, by omega⟩, by simp [mxfp8Base32]⟩
  have he0 : mxfp8Exp mxfp8Base32 = 0 := by
    rw [mxfp8Exp, hm0, minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hmA : blockMax (fun j => mxfp8Base32 j + mxfp8DeltaA32 j) = 8000010 := by
    apply blockMax_eq
    · intro j; simp only [mxfp8Base32, mxfp8DeltaA32]; split_ifs <;> norm_num
    · exact ⟨⟨0, by omega⟩, by simp [mxfp8Base32, mxfp8DeltaA32]⟩
  have heA : mxfp8Exp (fun j => mxfp8Base32 j + mxfp8DeltaA32 j) = 6 := by
    rw [mxfp8Exp, hmA, minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hq0 : mxfp8Block mxfp8Base32 ⟨1, by omega⟩ = 2 := by
    unfold mxfp8Block; rw [he0]
    simp [mxfp8Base32, e4m3QuantSigned, e4m3QuantMag]
  have hqA1 : mxfp8Block (fun j => mxfp8Base32 j + mxfp8DeltaA32 j) ⟨1, by omega⟩ = 0 := by
    unfold mxfp8Block; dsimp only; rw [heA]
    simp [mxfp8Base32, mxfp8DeltaA32, e4m3QuantSigned, e4m3QuantMag]
  have hq_un : mxfp8Block (fun j => mxfp8Block (fun k => mxfp8Base32 k + mxfp8DeltaA32 k) j -
      mxfp8DeltaA32 j) ⟨1, by omega⟩ = 0 := by
    change e4m3QuantSigned _ (mxfp8Block (fun k => mxfp8Base32 k + mxfp8DeltaA32 k) ⟨1, by omega⟩ -
      mxfp8DeltaA32 ⟨1, by omega⟩) = 0
    rw [hqA1]
    simp [mxfp8DeltaA32, e4m3QuantSigned_zero]
  -- Evaluate e4m3QuantMag 64 8000010 = 7864320 cleanly via minPow2Exp_eq_iff
  have hjA : minPow2Exp (16 * 64) 8000011 = 13 := by
    rw [minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hqA0_val : e4m3QuantMag 64 8000010 = 7864320 := by
    unfold e4m3QuantMag
    have h1 : ¬ (64 = 0) := by norm_num
    have h2 : ¬ (8000010 ≥ 229376 * 64) := by norm_num
    have h3 : ¬ (8000010 < 16 * 64) := by norm_num
    simp only [h1, h2, h3, ↓reduceIte, hjA]
    norm_num
  have hqA0_signed : e4m3QuantSigned (2 ^ 6) (10 + 8000000) = 7864320 := by
    have hpow : (2 ^ 6 : ℕ) = 64 := by norm_num
    rw [hpow]
    unfold e4m3QuantSigned
    have hnn : ¬ ((10 + 8000000 : ℤ) < 0) := by omega
    simp only [hnn, ↓reduceIte]
    have habs : (10 + 8000000 : ℤ).natAbs = 8000010 := by norm_num
    rw [habs, hqA0_val]
    rfl
  have hmAB : blockMax (fun j => mxfp8Block (fun k => mxfp8Base32 k + mxfp8DeltaA32 k) j +
      mxfp8DeltaB32 j) = 7864320 := by
    apply blockMax_eq
    · intro j
      unfold mxfp8Block; dsimp only; rw [heA]
      simp only [mxfp8Base32, mxfp8DeltaA32, mxfp8DeltaB32]
      split_ifs
      · omega
      · rw [hqA0_signed]; norm_num
      · omega
      · norm_num [e4m3QuantSigned, e4m3QuantMag]
      · norm_num [e4m3QuantSigned, e4m3QuantMag]
      · norm_num [e4m3QuantSigned, e4m3QuantMag]
    · refine ⟨⟨0, by omega⟩, ?_⟩
      unfold mxfp8Block; dsimp only; rw [heA]
      have h0in : mxfp8Base32 ⟨0, by omega⟩ + mxfp8DeltaA32 ⟨0, by omega⟩ = 10 + 8000000 := by
        simp [mxfp8Base32, mxfp8DeltaA32]
      have h0out : mxfp8DeltaB32 ⟨0, by omega⟩ = 0 := by simp [mxfp8DeltaB32]
      rw [h0in, h0out, hqA0_signed]
      norm_num
  have heAB : mxfp8Exp (fun j => mxfp8Block (fun k => mxfp8Base32 k + mxfp8DeltaA32 k) j +
      mxfp8DeltaB32 j) = 6 := by
    rw [mxfp8Exp, hmAB, minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hAB4 : mxfp8Block (fun j => mxfp8Block (fun k => mxfp8Base32 k + mxfp8DeltaA32 k) j +
      mxfp8DeltaB32 j) ⟨4, by omega⟩ = 0 := by
    change e4m3QuantSigned (2 ^ mxfp8Exp _)
      (mxfp8Block (fun k => mxfp8Base32 k + mxfp8DeltaA32 k) ⟨4, by omega⟩ + mxfp8DeltaB32 ⟨4, by omega⟩) = 0
    rw [heAB]
    change e4m3QuantSigned _ (e4m3QuantSigned (2 ^ mxfp8Exp _) _ + _) = 0
    rw [heA]
    simp [mxfp8Base32, mxfp8DeltaA32, mxfp8DeltaB32, e4m3QuantSigned, e4m3QuantMag]
  -- Order (B then A): at s = 1, ch 4 = 31 rounds to 32!
  have hjB4 : minPow2Exp (16 * 1) 32 = 1 := by
    rw [minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hqB4_val : e4m3QuantMag 1 31 = 32 := by
    unfold e4m3QuantMag
    have h1 : ¬ (1 = 0) := by norm_num
    have h2 : ¬ (31 ≥ 229376 * 1) := by norm_num
    have h3 : ¬ (31 < 16 * 1) := by norm_num
    simp only [h1, h2, h3, ↓reduceIte, hjB4]
    norm_num
  have hqB4_signed : e4m3QuantSigned (2 ^ 0) (0 + 31) = 32 := by
    have hpow : (2 ^ 0 : ℕ) = 1 := by norm_num
    rw [hpow]
    unfold e4m3QuantSigned
    have hnn : ¬ ((0 + 31 : ℤ) < 0) := by omega
    simp only [hnn, ↓reduceIte]
    have habs : (0 + 31 : ℤ).natAbs = 31 := by norm_num
    rw [habs, hqB4_val]
    rfl
  have hmB : blockMax (fun k => mxfp8Base32 k + mxfp8DeltaB32 k) = 31 := by
    apply blockMax_eq
    · intro j; simp only [mxfp8Base32, mxfp8DeltaB32]; split_ifs <;> omega
    · exact ⟨⟨4, by omega⟩, by simp [mxfp8Base32, mxfp8DeltaB32]⟩
  have heB : mxfp8Exp (fun k => mxfp8Base32 k + mxfp8DeltaB32 k) = 0 := by
    rw [mxfp8Exp, hmB, minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hmBA : blockMax (fun j => mxfp8Block (fun k => mxfp8Base32 k + mxfp8DeltaB32 k) j +
      mxfp8DeltaA32 j) = 8000010 := by
    apply blockMax_eq
    · intro j
      unfold mxfp8Block; dsimp only; rw [heB]
      simp only [mxfp8Base32, mxfp8DeltaA32, mxfp8DeltaB32]
      split_ifs
      · omega
      · norm_num [e4m3QuantSigned, e4m3QuantMag]
      · omega
      · norm_num [e4m3QuantSigned, e4m3QuantMag]
      · rw [hqB4_signed]; norm_num
      · norm_num [e4m3QuantSigned, e4m3QuantMag]
    · refine ⟨⟨0, by omega⟩, ?_⟩
      unfold mxfp8Block; dsimp only; rw [heB]
      simp [mxfp8Base32, mxfp8DeltaA32, mxfp8DeltaB32, e4m3QuantSigned, e4m3QuantMag]
  have heBA : mxfp8Exp (fun j => mxfp8Block (fun k => mxfp8Base32 k + mxfp8DeltaB32 k) j +
      mxfp8DeltaA32 j) = 6 := by
    rw [mxfp8Exp, hmBA, minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hBA4 : mxfp8Block (fun j => mxfp8Block (fun k => mxfp8Base32 k + mxfp8DeltaB32 k) j +
      mxfp8DeltaA32 j) ⟨4, by omega⟩ = 64 := by
    change e4m3QuantSigned (2 ^ mxfp8Exp _)
      (mxfp8Block (fun k => mxfp8Base32 k + mxfp8DeltaB32 k) ⟨4, by omega⟩ + mxfp8DeltaA32 ⟨4, by omega⟩) = 64
    rw [heBA]
    change e4m3QuantSigned _ (e4m3QuantSigned (2 ^ mxfp8Exp _) _ + _) = 64
    rw [heB]
    have hinner : mxfp8Base32 ⟨4, by omega⟩ + mxfp8DeltaB32 ⟨4, by omega⟩ = 0 + 31 := by
      simp [mxfp8Base32, mxfp8DeltaB32]
    have houter0 : mxfp8DeltaA32 ⟨4, by omega⟩ = 0 := by simp [mxfp8DeltaA32]
    dsimp only
    rw [hinner, hqB4_signed, houter0]
    norm_num [e4m3QuantSigned, e4m3QuantMag]
  refine ⟨fun j hj => by simp [mxfp8DeltaA32, hj], he0, hq0, heA, hqA1, hq_un, hAB4, hBA4⟩

/-- **Parametric `2^Δe` Amplification & Sibling Erasure Law (`mxfp4_exponent_shift_amplification_and_erasure_law`):**
    For ANY block size `B`, ANY base block `x`, and ANY update `Δ`, whenever `mxfp4Exp (x + Δ) = e + Δe`:
    1. The flush-to-zero threshold scales by exactly `2^Δe` (`2^(e + Δe) = 2^e * 2^Δe`).
    2. Every untouched sibling channel `j` (`Δ j = 0`) that was strictly nonzero before
       (`2^e ≤ 2 * |x j|`) but falls below the shifted threshold (`2 * |x j| < 2^(e + Δe)`)
       is **provably erased** (`mxfp4Block x j ≠ 0` yet `mxfp4Block (x + Δ) j = 0`).
    3. Every untouched sibling's in-range grid error bound scales by `2^Δe`. -/
theorem mxfp4_exponent_shift_amplification_and_erasure_law {B : ℕ} (x Δ : Fin B → ℤ) (Δe : ℕ)
    (hshift : mxfp4Exp (fun j => x j + Δ j) = mxfp4Exp x + Δe) :
    (2 ^ mxfp4Exp (fun j => x j + Δ j) = 2 ^ mxfp4Exp x * 2 ^ Δe) ∧
    (∀ j : Fin B, Δ j = 0 →
      2 ^ mxfp4Exp x ≤ 2 * (x j).natAbs →
      2 * (x j).natAbs < 2 ^ (mxfp4Exp x + Δe) →
      mxfp4Block x j ≠ 0 ∧ mxfp4Block (fun k => x k + Δ k) j = 0) ∧
    (∀ j : Fin B, Δ j = 0 →
      Int.natAbs ((e2m1QuantMag (2 ^ mxfp4Exp (fun k => x k + Δ k)) (x j).natAbs : ℤ) -
        ((x j).natAbs : ℤ)) ≤ 2 * (2 ^ mxfp4Exp x * 2 ^ Δe)) := by
  have hpow : 2 ^ mxfp4Exp (fun j => x j + Δ j) = 2 ^ mxfp4Exp x * 2 ^ Δe := by
    rw [hshift, pow_add]
  refine ⟨hpow, ?_, ?_⟩
  · intro j hj hge hlt
    have hpos0 : 0 < 2 ^ mxfp4Exp x := Nat.two_pow_pos _
    have hpos1 : 0 < 2 ^ mxfp4Exp (fun k => x k + Δ k) := Nat.two_pow_pos _
    constructor
    · intro hzero
      unfold mxfp4Block at hzero
      have := (e2m1_flush_to_zero_iff (2 ^ mxfp4Exp x) hpos0 (x j)).mp hzero
      omega
    · unfold mxfp4Block
      dsimp only
      rw [hj, add_zero]
      exact (e2m1_flush_to_zero_iff _ hpos1 (x j)).mpr (by rw [hshift]; exact hlt)
  · intro j hj
    have hcov : blockMax (fun k => x k + Δ k) ≤ 12 * 2 ^ mxfp4Exp (fun k => x k + Δ k) :=
      minPow2Exp_covers 12 _ (by norm_num)
    have hxj_le : (x j).natAbs ≤ blockMax (fun k => x k + Δ k) := by
      have h1 : (x j + Δ j).natAbs ≤ blockMax (fun k => x k + Δ k) :=
        Finset.le_sup (f := fun i => (x i + Δ i).natAbs) (mem_univ j)
      simpa [hj] using h1
    have hbound := (e2m1_grid_error_bound_and_saturation
      (2 ^ mxfp4Exp (fun k => x k + Δ k)) (x j).natAbs).1 (le_trans hxj_le hcov)
    simpa [hpow] using hbound

/-! ============================================================================
## Part 3 — Constructive Fix A: Exact Block-Slack Zero-Drift Certificate (`Upper == Lower`)
============================================================================ -/

/-- Exact `MXFP4` block-exponent slack window predicate. -/
def mxfp4InSlackWindow {B : ℕ} (x Δ : Fin B → ℤ) : Prop :=
  let e := mxfp4Exp x
  let m' := blockMax (fun j => x j + Δ j)
  m' ≤ 12 * 2 ^ e ∧ (e = 0 ∨ 12 * 2 ^ (e - 1) < m')

/-- **Exact `Upper == Lower` `MXFP4` Slack Window Characterization (`iff`):**
    The shared `E8M0` exponent of `x + Δ` equals `mxfp4Exp x` if and only if `blockMax (x + Δ)`
    stays inside the exact half-open binade `(12 * 2^(e-1), 12 * 2^e]` (or `[0, 12]` for `e = 0`). -/
theorem mxfp4_slack_window_iff {B : ℕ} (x Δ : Fin B → ℤ) :
    mxfp4Exp (fun j => x j + Δ j) = mxfp4Exp x ↔ mxfp4InSlackWindow x Δ := by
  unfold mxfp4Exp mxfp4InSlackWindow
  exact minPow2Exp_eq_iff 12 (blockMax (fun j => x j + Δ j)) (minPow2Exp 12 (blockMax x)) (by norm_num)

/-- **CONSTRUCTIVE FIX A (`mxfp4_slack_certificate_zero_sibling_drift`):**
    1. **Zero-Drift Sufficiency:** Whenever `Δ` satisfies the exact `MXFP4` Block-Slack Certificate
       `mxfp4InSlackWindow x Δ`, the shared block exponent is unchanged and **EVERY** untouched
       sibling channel `j` (`Δ j = 0`) suffers **EXACTLY ZERO** bit drift (`mxfp4Block (x + Δ) j = mxfp4Block x j`).
    2. **Upper Sharpness (`Upper == Lower`):** Any block whose updated max reaches `12 * 2^e + 1`
       (just 1 half-unit past the ceiling) STRICTLY increases the shared exponent (`mxfp4Exp ≥ e + 1`).
    3. **Lower Sharpness (`Upper == Lower`):** For `e > 0`, any update shrinking `blockMax` down to
       `≤ 12 * 2^(e - 1)` STRICTLY decreases the shared exponent (`mxfp4Exp ≤ e - 1`). -/
theorem mxfp4_slack_certificate_zero_sibling_drift {B : ℕ} (x Δ : Fin B → ℤ) :
    (mxfp4InSlackWindow x Δ →
      mxfp4Exp (fun j => x j + Δ j) = mxfp4Exp x ∧
      ∀ j : Fin B, Δ j = 0 → mxfp4Block (fun k => x k + Δ k) j = mxfp4Block x j) ∧
    (12 * 2 ^ mxfp4Exp x < blockMax (fun j => x j + Δ j) →
      mxfp4Exp x + 1 ≤ mxfp4Exp (fun j => x j + Δ j)) ∧
    (0 < mxfp4Exp x → blockMax (fun j => x j + Δ j) ≤ 12 * 2 ^ (mxfp4Exp x - 1) →
      mxfp4Exp (fun j => x j + Δ j) ≤ mxfp4Exp x - 1) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hslack
    have hexp : mxfp4Exp (fun j => x j + Δ j) = mxfp4Exp x :=
      (mxfp4_slack_window_iff x Δ).mpr hslack
    refine ⟨hexp, ?_⟩
    intro j hj
    unfold mxfp4Block
    dsimp only
    rw [hexp, hj, add_zero]
  · intro hgt
    by_contra hle
    have hle' : mxfp4Exp (fun j => x j + Δ j) ≤ mxfp4Exp x := by omega
    have hcov : blockMax (fun j => x j + Δ j) ≤ 12 * 2 ^ mxfp4Exp (fun j => x j + Δ j) :=
      minPow2Exp_covers 12 _ (by norm_num)
    have hpow : 2 ^ mxfp4Exp (fun j => x j + Δ j) ≤ 2 ^ mxfp4Exp x :=
      Nat.pow_le_pow_right (by norm_num) hle'
    have : 12 * 2 ^ mxfp4Exp (fun j => x j + Δ j) ≤ 12 * 2 ^ mxfp4Exp x :=
      Nat.mul_le_mul_left 12 hpow
    omega
  · intro hpos hle
    by_contra hgt
    have hge : mxfp4Exp x ≤ mxfp4Exp (fun j => x j + Δ j) := by omega
    have hpos' : 0 < mxfp4Exp (fun j => x j + Δ j) := by omega
    have hmin : 12 * 2 ^ (mxfp4Exp (fun j => x j + Δ j) - 1) < blockMax (fun j => x j + Δ j) :=
      minPow2Exp_minimal 12 _ (by norm_num) hpos'
    have hpow : 2 ^ (mxfp4Exp x - 1) ≤ 2 ^ (mxfp4Exp (fun j => x j + Δ j) - 1) :=
      Nat.pow_le_pow_right (by norm_num) (by omega)
    have : 12 * 2 ^ (mxfp4Exp x - 1) ≤ 12 * 2 ^ (mxfp4Exp (fun j => x j + Δ j) - 1) :=
      Nat.mul_le_mul_left 12 hpow
    omega

/-- **Practical Coordinate/Anchor Slack Certificate (`mxfp4_slack_coordinate_sufficient`):**
    If every channel obeys the per-coordinate `P1` cap `|x j + Δ j| ≤ 12 * 2^e` AND either
    `e = 0` or some untouched anchor channel `j_a` (`Δ j_a = 0`) pins the binade floor
    `12 * 2^(e - 1) < |x j_a|`, then `mxfp4InSlackWindow x Δ` holds automatically! -/
theorem mxfp4_slack_coordinate_sufficient {B : ℕ} (x Δ : Fin B → ℤ)
    (hcap : ∀ j : Fin B, (x j + Δ j).natAbs ≤ 12 * 2 ^ mxfp4Exp x)
    (hanchor : mxfp4Exp x = 0 ∨ ∃ j_a : Fin B, Δ j_a = 0 ∧ 12 * 2 ^ (mxfp4Exp x - 1) < (x j_a).natAbs) :
    mxfp4InSlackWindow x Δ := by
  refine ⟨Finset.sup_le (fun j _ => hcap j), ?_⟩
  rcases hanchor with h0 | ⟨j_a, hja0, hja_gt⟩
  · exact Or.inl h0
  · right
    have hle : (x j_a + Δ j_a).natAbs ≤ blockMax (fun j => x j + Δ j) :=
      Finset.le_sup (f := fun i => (x i + Δ i).natAbs) (mem_univ j_a)
    rw [hja0, add_zero] at hle
    omega

/-- **Blackwell `NVFP4` (`B = 16`, `E4M3FN` scale) Exact Slack Certificate (`iff` + Zero Drift):**
    For any in-range `NVFP4` block `x` and update `Δ` (`blockMax ≤ 12 * e4m3Val 126`), letting
    `c := nvfp4Code x`, the shared `E4M3FN` scale code is unchanged iff `blockMax (x + Δ)` lies in
    `(12 * e4m3Val (c-1), 12 * e4m3Val c]`; inside this window every untouched sibling has 0 drift. -/
theorem nvfp4_slack_certificate_zero_sibling_drift {B : ℕ} (x Δ : Fin B → ℤ)
    (hmax0 : blockMax x ≤ 12 * e4m3Val 126)
    (hmax1 : blockMax (fun j => x j + Δ j) ≤ 12 * e4m3Val 126) :
    (nvfp4Code (fun j => x j + Δ j) = nvfp4Code x ↔
      blockMax (fun j => x j + Δ j) ≤ 12 * e4m3Val (nvfp4Code x) ∧
      (nvfp4Code x = 1 ∨ 12 * e4m3Val (nvfp4Code x - 1) < blockMax (fun j => x j + Δ j))) ∧
    (nvfp4Code (fun j => x j + Δ j) = nvfp4Code x →
      ∀ j : Fin B, Δ j = 0 → nvfp4Block (fun k => x k + Δ k) j = nvfp4Block x j) := by
  obtain ⟨hc1, hc2, _, _⟩ := nvfp4ScaleAux_spec (blockMax x) hmax0 125 (by omega)
  have hc1' : 1 ≤ nvfp4Code x := by
    change 1 ≤ nvfp4ScaleAux (blockMax x) 125; omega
  have hc2' : nvfp4Code x ≤ 126 := hc2
  constructor
  · exact nvfp4ScaleCode_eq_iff (blockMax (fun j => x j + Δ j)) (nvfp4Code x) hmax1 hc1' hc2'
  · intro hcode j hj
    unfold nvfp4Block
    dsimp only
    rw [hcode, hj, add_zero]

/-- **OCP `MXFP8` (`B = 32`, `E4M3FN + E8M0`) Exact Slack Certificate (`iff` + Zero Drift):**
    The shared `E8M0` exponent of an `MXFP8` block is unchanged iff `blockMax (x + Δ)` lies in
    `(229376 * 2^(e-1), 229376 * 2^e]`; inside this window every untouched sibling has 0 drift. -/
theorem mxfp8_slack_certificate_zero_sibling_drift {B : ℕ} (x Δ : Fin B → ℤ) :
    (mxfp8Exp (fun j => x j + Δ j) = mxfp8Exp x ↔
      blockMax (fun j => x j + Δ j) ≤ 229376 * 2 ^ mxfp8Exp x ∧
      (mxfp8Exp x = 0 ∨ 229376 * 2 ^ (mxfp8Exp x - 1) < blockMax (fun j => x j + Δ j))) ∧
    (mxfp8Exp (fun j => x j + Δ j) = mxfp8Exp x →
      ∀ j : Fin B, Δ j = 0 → mxfp8Block (fun k => x k + Δ k) j = mxfp8Block x j) := by
  constructor
  · exact minPow2Exp_eq_iff 229376 (blockMax (fun j => x j + Δ j)) (mxfp8Exp x) (by norm_num)
  · intro hexp j hj
    unfold mxfp8Block
    dsimp only
    rw [hexp, hj, add_zero]

/-! ### Two Concrete Nontrivial Realizability Witnesses for Fix A (Block-Slack Certificate) -/

/-- Within-slack delta on `baseBlock32` (`ch 0 += +8`, keeping `blockMax = 10 ≤ 12`). -/
def slackDelta32A : Fin 32 → ℤ := fun j => if j.val = 0 then 8 else 0

/-- **REALIZABILITY WITNESS A-1 (`mxfp4_slack_witness_1`):**
    On `baseBlock32` (`e = 0`), the nontrivial edit `slackDelta32A` updates channel `0` from `2` to
    `12` (`2 + 8 = 10` rounds away-from-zero to top `E2M1` level `12 ≠ 2`) while maintaining
    `mxfp4Exp = 0` and leaving all 31 untouched sibling channels bit-identical (`2 = 2`, `0 = 0`). -/
theorem mxfp4_slack_witness_1 :
    mxfp4InSlackWindow baseBlock32 slackDelta32A ∧
    mxfp4Block (fun j => baseBlock32 j + slackDelta32A j) ⟨0, by omega⟩ = 12 ∧
    mxfp4Block baseBlock32 ⟨0, by omega⟩ = 2 ∧
    (∀ j : Fin 32, j.val ≠ 0 →
      mxfp4Block (fun k => baseBlock32 k + slackDelta32A k) j = mxfp4Block baseBlock32 j) := by
  have hm0 : blockMax baseBlock32 = 2 := by
    apply blockMax_eq
    · intro j; simp only [baseBlock32]; split_ifs <;> norm_num
    · exact ⟨⟨0, by omega⟩, by simp [baseBlock32]⟩
  have he0 : mxfp4Exp baseBlock32 = 0 := by
    rw [mxfp4Exp, hm0, minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hslack : mxfp4InSlackWindow baseBlock32 slackDelta32A := by
    apply mxfp4_slack_coordinate_sufficient
    · intro j; rw [he0]; simp only [baseBlock32, slackDelta32A]; split_ifs <;> norm_num
    · exact Or.inl he0
  have ⟨hexp, hzero⟩ := (mxfp4_slack_certificate_zero_sibling_drift baseBlock32 slackDelta32A).1 hslack
  refine ⟨hslack, ?_, ?_, ?_⟩
  · unfold mxfp4Block; dsimp only; rw [hexp, he0]
    simp [baseBlock32, slackDelta32A, e2m1QuantSigned, e2m1QuantMag]
  · unfold mxfp4Block; rw [he0]
    simp [baseBlock32, e2m1QuantSigned, e2m1QuantMag]
  · intro j hj
    exact hzero j (by simp [slackDelta32A, hj])

/-- Higher-binade 32-element `MXFP4` block (`e = 2`, `s = 4`, binade `(24, 48]`):
    `ch 0 = 12`, `ch 1 = -8`, `ch 31 = 40` (untouched binade anchor `40 ∈ (24, 48]`). -/
def baseHigh32 : Fin 32 → ℤ :=
  fun j => if j.val = 0 then 12 else if j.val = 1 then -8 else if j.val = 31 then 40 else 0

/-- Multi-channel signed edit inside binade `e = 2`: `ch 0 += -32` (`12 -> -20`), `ch 2 += +24` (`0 -> 24`). -/
def slackDeltaHigh32 : Fin 32 → ℤ :=
  fun j => if j.val = 0 then -32 else if j.val = 2 then 24 else 0

/-- Within-slack Blackwell `NVFP4` (`B = 16`) delta on `nvBase16` (`ch 0 += +4`, `8 -> 12 ≤ 12`). -/
def nvSlackDelta16 : Fin 16 → ℤ := fun j => if j.val = 0 then 4 else 0

/-- **REALIZABILITY WITNESS A-2 (`mxfp4_slack_witness_2_and_nvfp4`):**
    1. Higher-binade (`e = 2`, `s = 4`) multi-channel signed `MXFP4` witness using untouched binade
       anchor `ch 31 = 40`: updates `ch 0` (`12 -> -24`) and `ch 2` (`0 -> 24`) with 0 drift on all
       30 untouched siblings (including negative `ch 1 = -8`).
    2. Blackwell `NVFP4` (`B = 16`) witness: updates `ch 0` (`8 -> 12`) while keeping `nvfp4Code = 1`
       and leaving all 15 untouched siblings bit-identical. -/
theorem mxfp4_slack_witness_2_and_nvfp4 :
    mxfp4Exp baseHigh32 = 2 ∧
    mxfp4InSlackWindow baseHigh32 slackDeltaHigh32 ∧
    mxfp4Block (fun j => baseHigh32 j + slackDeltaHigh32 j) ⟨0, by omega⟩ = -24 ∧
    mxfp4Block (fun j => baseHigh32 j + slackDeltaHigh32 j) ⟨2, by omega⟩ = 24 ∧
    (∀ j : Fin 32, j.val ≠ 0 → j.val ≠ 2 →
      mxfp4Block (fun k => baseHigh32 k + slackDeltaHigh32 k) j = mxfp4Block baseHigh32 j) ∧
    nvfp4Code (fun j => nvBase16 j + nvSlackDelta16 j) = nvfp4Code nvBase16 ∧
    nvfp4Block (fun j => nvBase16 j + nvSlackDelta16 j) ⟨0, by omega⟩ = 12 ∧
    (∀ j : Fin 16, j.val ≠ 0 →
      nvfp4Block (fun k => nvBase16 k + nvSlackDelta16 k) j = nvfp4Block nvBase16 j) := by
  have hmH : blockMax baseHigh32 = 40 := by
    apply blockMax_eq
    · intro j; simp only [baseHigh32]; split_ifs <;> omega
    · exact ⟨⟨31, by omega⟩, by simp [baseHigh32]⟩
  have heH : mxfp4Exp baseHigh32 = 2 := by
    rw [mxfp4Exp, hmH, minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hslackH : mxfp4InSlackWindow baseHigh32 slackDeltaHigh32 := by
    apply mxfp4_slack_coordinate_sufficient
    · intro j; rw [heH]; simp only [baseHigh32, slackDeltaHigh32]; split_ifs <;> omega
    · exact Or.inr ⟨⟨31, by omega⟩, by simp [slackDeltaHigh32], by rw [heH]; simp [baseHigh32]⟩
  have ⟨hexpH, hzeroH⟩ :=
    (mxfp4_slack_certificate_zero_sibling_drift baseHigh32 slackDeltaHigh32).1 hslackH
  -- NVFP4 B=16 slack witness
  have hmN0 : blockMax nvBase16 = 8 := by
    apply blockMax_eq
    · intro j; simp only [nvBase16]; split_ifs <;> norm_num
    · exact ⟨⟨0, by omega⟩, by simp [nvBase16]⟩
  have hmN1 : blockMax (fun j => nvBase16 j + nvSlackDelta16 j) = 12 := by
    apply blockMax_eq
    · intro j; simp only [nvBase16, nvSlackDelta16]; split_ifs <;> norm_num
    · exact ⟨⟨0, by omega⟩, by simp [nvBase16, nvSlackDelta16]⟩
  have hcN0 : nvfp4Code nvBase16 = 1 := by
    rw [nvfp4Code, hmN0, nvfp4ScaleCode_eq_iff _ _ (by norm_num [e4m3Val]) (by norm_num) (by norm_num)]
    norm_num [e4m3Val]
  have hcertN := nvfp4_slack_certificate_zero_sibling_drift nvBase16 nvSlackDelta16
    (by rw [hmN0]; norm_num [e4m3Val]) (by rw [hmN1]; norm_num [e4m3Val])
  have hcN1 : nvfp4Code (fun j => nvBase16 j + nvSlackDelta16 j) = nvfp4Code nvBase16 := by
    rw [hcertN.1, hmN1, hcN0]
    norm_num [e4m3Val]
  refine ⟨heH, hslackH, ?_, ?_, ?_, hcN1, ?_, ?_⟩
  · unfold mxfp4Block; dsimp only; rw [hexpH, heH]
    simp [baseHigh32, slackDeltaHigh32, e2m1QuantSigned, e2m1QuantMag]
  · unfold mxfp4Block; dsimp only; rw [hexpH, heH]
    simp [baseHigh32, slackDeltaHigh32, e2m1QuantSigned, e2m1QuantMag]
  · intro j h0 h2
    exact hzeroH j (by simp [slackDeltaHigh32, h0, h2])
  · unfold nvfp4Block; dsimp only; rw [hcN1, hcN0]
    simp [nvBase16, nvSlackDelta16, e4m3Val, e2m1QuantSigned, e2m1QuantMag]
  · intro j h0
    exact hcertN.2 hcN1 j (by simp [nvSlackDelta16, h0])

/-! ============================================================================
## Part 4 — Frozen-Scale Locality & Proverbs 30 Impossibility Walls
============================================================================ -/

/-- **Frozen-Scale Channel Locality (Claude `F3-B04` Generalized to `MXFP4` / `NVFP4` / `MXFP8`):**
    With a base-calibrated frozen scale `s`, channel `j` of `frozenBlock q s x` depends ONLY on
    `x j`. Editing any subset of other channels causes ZERO cross-channel leakage. -/
theorem frozen_scale_channel_local (q : ℕ → ℤ → ℤ) (s : ℕ) {B : ℕ}
    (x y : Fin B → ℤ) (j : Fin B) (hsame : x j = y j) :
    frozenBlock q s x j = frozenBlock q s y j := by
  unfold frozenBlock
  rw [hsame]

/-- Concrete 4-channel vector matching Claude `F3-B04` (`[16, 6, 11, 2]` vs `[24, 6, 11, 2]`). -/
def claudeBase4 : Fin 4 → ℤ := ![16, 6, 11, 2]
def claudeEditInRange4 : Fin 4 → ℤ := ![24, 6, 11, 2]
def claudeEditBig4 : Fin 4 → ℤ := ![64, 6, 11, 2]

/-- **Frozen-Scale Locality Witness 1 (`s = 2`):** changing `ch 0` (`16 -> 24`) keeps `ch 1..3`
    fixed at `[6, 12, 2]`. -/
theorem frozen_local_witness_1 :
    frozenBlock e2m1QuantSigned 2 claudeBase4 = ![16, 6, 12, 2] ∧
    frozenBlock e2m1QuantSigned 2 claudeEditInRange4 = ![24, 6, 12, 2] := by
  constructor
  · funext j
    match j with
    | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ =>
      simp [frozenBlock, claudeBase4, e2m1QuantSigned, e2m1QuantMag]
  · funext j
    match j with
    | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ =>
      simp [frozenBlock, claudeEditInRange4, e2m1QuantSigned, e2m1QuantMag]

/-- **Frozen-Scale Locality Witness 2 (`s = 8`):** changing `ch 0`
    (`64 -> 40`, midpoint rounds to `48`) leaves `ch 1..3` bit-identical (`[8, 8, 0]`). -/
theorem frozen_local_witness_2 :
    frozenBlock e2m1QuantSigned 8 ![64, 6, 11, 2] = ![64, 8, 8, 0] ∧
    frozenBlock e2m1QuantSigned 8 ![40, 6, 11, 2] = ![48, 8, 8, 0] := by
  constructor
  · funext j
    match j with
    | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ =>
      simp [frozenBlock, e2m1QuantSigned, e2m1QuantMag]
  · funext j
    match j with
    | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ =>
      simp [frozenBlock, e2m1QuantSigned, e2m1QuantMag]

/-- **PROVERBS 30 WALL 1 (`frozen_scale_saturation_wall` & `frozen_saturation_detector_iff`):**
    1. **Universal Clipping Wall:** At frozen scale `s > 0`, any channel update with `|x_j + Δ_j| ≥ 12 * s`
       is hard-clipped to `±12 * s`, losing `|x_j + Δ_j| - 12 * s` in magnitude.
    2. **Sound & Complete Saturation Detector (`iff`):** `12 * s < |x_j + Δ_j|` iff the clipped error
       exceeds the in-range ceiling (`|frozenBlock| = 12 * s < |x_j + Δ_j|`), certifying exact
       escalation to the Dual-Path Residual Sidecar.
    3. **Concrete Saturation Countermodel (Claude `F3-B04`):** at `s = 2`, `64` clips to `24` (losing `40`). -/
theorem frozen_scale_saturation_wall :
    (∀ s : ℕ, ∀ x : ℤ, 12 * s ≤ x.natAbs →
      (e2m1QuantSigned s x).natAbs = 12 * s) ∧
    (∀ s : ℕ, ∀ x : ℤ, 12 * s < x.natAbs ↔
      (e2m1QuantSigned s x).natAbs = 12 * s ∧ (e2m1QuantSigned s x).natAbs < x.natAbs) ∧
    frozenBlock e2m1QuantSigned 2 claudeEditBig4 = ![24, 6, 12, 2] := by
  refine ⟨?_, ?_, ?_⟩
  · intro s x hge
    have hmag : e2m1QuantMag s x.natAbs = 12 * s :=
      (e2m1_grid_error_bound_and_saturation s x.natAbs).2 hge
    unfold e2m1QuantSigned
    split_ifs <;> (rw [hmag]; omega)
  · intro s x
    constructor
    · intro hgt
      have hmag : e2m1QuantMag s x.natAbs = 12 * s :=
        (e2m1_grid_error_bound_and_saturation s x.natAbs).2 (le_of_lt hgt)
      have habs : (e2m1QuantSigned s x).natAbs = 12 * s := by
        unfold e2m1QuantSigned; split_ifs <;> (rw [hmag]; omega)
      exact ⟨habs, by omega⟩
    · rintro ⟨heq, hlt⟩
      omega
  · funext j
    match j with
    | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ =>
      simp [frozenBlock, claudeEditBig4, e2m1QuantSigned, e2m1QuantMag]

/-- **PROVERBS 30 WALL 2 (`downstream_unpinned_mx_impossibility_wall`):**
    For ANY downstream layer that dynamically re-quantizes activations `h + Δh` through an unpinned
    `MXFP4` block quantizer `mxfp4Block` (without enforcing the Block-Slack Certificate or pinning
    the block scale with a sparse outlier rescue lane), if an upstream delta pushes channel `j₀` so
    that `12 * 2^k < |h j₀ + Δh j₀|` while an untouched sibling `j₁` (`Δh j₁ = 0`) satisfies
    `2 * |h j₁| < 2^(k + 1)`, then `mxfp4Block (h + Δh) j₁ = 0` **UNCONDITIONALLY** — no weight-side
    sidecar or frozen `W_base` trick upstream can prevent downstream sibling erasure! -/
theorem downstream_unpinned_mx_impossibility_wall {B : ℕ} (h Δh : Fin B → ℤ)
    (j₀ j₁ : Fin B) (k : ℕ)
    (hpush : 12 * 2 ^ k < (h j₀ + Δh j₀).natAbs)
    (huntouched : Δh j₁ = 0)
    (hsmall : 2 * (h j₁).natAbs < 2 ^ (k + 1)) :
    k + 1 ≤ mxfp4Exp (fun j => h j + Δh j) ∧
    mxfp4Block (fun j => h j + Δh j) j₁ = 0 := by
  have hm_ge : (h j₀ + Δh j₀).natAbs ≤ blockMax (fun j => h j + Δh j) :=
    Finset.le_sup (f := fun i => (h i + Δh i).natAbs) (mem_univ j₀)
  have hexp_ge : k + 1 ≤ mxfp4Exp (fun j => h j + Δh j) := by
    by_contra hlt
    have hle : mxfp4Exp (fun j => h j + Δh j) ≤ k := by omega
    have hcov : blockMax (fun j => h j + Δh j) ≤ 12 * 2 ^ mxfp4Exp (fun j => h j + Δh j) :=
      minPow2Exp_covers 12 _ (by norm_num)
    have hpow : 2 ^ mxfp4Exp (fun j => h j + Δh j) ≤ 2 ^ k :=
      Nat.pow_le_pow_right (by norm_num) hle
    have : 12 * 2 ^ mxfp4Exp (fun j => h j + Δh j) ≤ 12 * 2 ^ k := Nat.mul_le_mul_left 12 hpow
    omega
  refine ⟨hexp_ge, ?_⟩
  unfold mxfp4Block
  dsimp only
  rw [huntouched, add_zero]
  have hpow_le : 2 ^ (k + 1) ≤ 2 ^ mxfp4Exp (fun j => h j + Δh j) :=
    Nat.pow_le_pow_right (by norm_num) hexp_ge
  have hpos : 0 < 2 ^ mxfp4Exp (fun j => h j + Δh j) := Nat.two_pow_pos _
  exact (e2m1_flush_to_zero_iff _ hpos (h j₁)).mpr (lt_of_lt_of_le hsmall hpow_le)

/-! ============================================================================
## Part 5 — Constructive Fix B: Dual-Path Frozen-Local Exact-Z Residual Sidecar
============================================================================ -/

/-- A Jubilee Exact-Z skill record targeting a block of size `B` in exact integer quantum units. -/
structure SkillDelta (B : ℕ) where
  id : ℕ
  isSafety : Bool
  delta : Fin B → ℤ

/-- Exact-Z Abelian accumulator over any enrollment list of active skills (`int64` / `ℤ` exact sum). -/
def exactZAccum {B : ℕ} (skills : List (SkillDelta B)) (j : Fin B) : ℤ :=
  (skills.map (fun s => s.delta j)).sum

/-- **Dual-Path Frozen-Local Residual Sidecar Output:**
    Base weights/blocks remain bit-frozen (`baseQuant`, scaled by exact integer lattice factor `L`),
    while active Jubilee skill deltas are added via the parallel Exact-Z residual sidecar. -/
def dualPathOut {B : ℕ} (baseQuant : Fin B → ℤ) (L : ℤ)
    (skills : List (SkillDelta B)) (j : Fin B) : ℤ :=
  L * baseQuant j + exactZAccum skills j

/-- Active skill filter honoring sticky `C*` anti-resurrection (`tombstone id = true` permanently
    suppresses non-safety skill `id`) and unconditional `SAFETY` dominance (`isSafety = true`
    always passes). -/
def filterActive {B : ℕ} (tombstone : ℕ → Bool) (skills : List (SkillDelta B)) :
    List (SkillDelta B) :=
  skills.filter (fun s => s.isSafety || !tombstone s.id)

/-- **`k!` Enrollment-Order Invariance of the Exact-Z Accumulator (`exactZAccum_perm`):**
    Any permutation of the enrolled skill list produces the exact same integer delta on every channel. -/
theorem exactZAccum_perm {B : ℕ} {s₁ s₂ : List (SkillDelta B)} (hperm : s₁.Perm s₂) (j : Fin B) :
    exactZAccum s₁ j = exactZAccum s₂ j := by
  unfold exactZAccum
  exact (hperm.map (fun s => s.delta j)).sum_eq

/-- Exact additivity of `exactZAccum` under list concatenation (`append`). -/
theorem exactZAccum_append {B : ℕ} (s₁ s₂ : List (SkillDelta B)) (j : Fin B) :
    exactZAccum (s₁ ++ s₂) j = exactZAccum s₁ j + exactZAccum s₂ j := by
  simp [exactZAccum, List.map_append, List.sum_append]

/-- **CONSTRUCTIVE FIX B (`mxfp4_dual_path_sidecar_exact_hot_cold`):**
    For ANY block size `B`, ANY bit-frozen microscaled base block `baseQuant : Fin B → ℤ`
    (`MXFP4` B=32, `NVFP4` B=16, or `MXFP8` B=32), ANY lattice scale `L : ℤ`, and ANY deterministic
    digest/hash function `digest : (Fin B → ℤ) → D`:
    1. **Exact `Hot == Cold` & `DelSHA == 0`:** Empty active set yields `fun j => L * baseQuant j`
       bit-for-bit, with identical digest (`DelSHA == 0`).
    2. **Exact Reversibility (Enroll then Excise):** Adding an arbitrary skill `s` (even with huge
       cross-binade deltas) and removing it via its exact inverse (or excising it from the list)
       restores the Cold output bit-for-bit identically.
    3. **Exact Sibling Isolation (`0`-Drift Locality):** Every channel `j` untouched by all active
       skills (`∀ s ∈ skills, s.delta j = 0`) equals `L * baseQuant j` unconditionally.
    4. **Exact `k!` Enrollment-Order Invariance:** Any permutation `s₁.Perm s₂` yields identical
       channel outputs AND identical digest (`DelSHA == 0`).
    5. **Zero Saturation Wall:** Any single-channel target delta `d : ℤ` (arbitrarily large) is
       applied without clipping (`L * baseQuant j + d`). -/
theorem mxfp4_dual_path_sidecar_exact_hot_cold {B : ℕ} {D : Type}
    (baseQuant : Fin B → ℤ) (L : ℤ) (digest : (Fin B → ℤ) → D) :
    (dualPathOut baseQuant L [] = fun j => L * baseQuant j) ∧
    (digest (dualPathOut baseQuant L []) = digest (fun j => L * baseQuant j)) ∧
    (∀ s : SkillDelta B,
      dualPathOut baseQuant L [s, ⟨s.id, s.isSafety, fun j => -s.delta j⟩] =
        fun j => L * baseQuant j) ∧
    (∀ (skills : List (SkillDelta B)) (j : Fin B),
      (∀ s ∈ skills, s.delta j = 0) →
      dualPathOut baseQuant L skills j = L * baseQuant j) ∧
    (∀ {s₁ s₂ : List (SkillDelta B)}, s₁.Perm s₂ →
      dualPathOut baseQuant L s₁ = dualPathOut baseQuant L s₂ ∧
      digest (dualPathOut baseQuant L s₁) = digest (dualPathOut baseQuant L s₂)) ∧
    (∀ (id : ℕ) (sf : Bool) (j : Fin B) (d : ℤ),
      dualPathOut baseQuant L [⟨id, sf, fun k => if k = j then d else 0⟩] j =
        L * baseQuant j + d) := by
  have hempty : dualPathOut baseQuant L [] = fun j => L * baseQuant j := by
    funext j; simp [dualPathOut, exactZAccum]
  refine ⟨hempty, congrArg digest hempty, ?_, ?_, ?_, ?_⟩
  · intro s
    funext j
    simp [dualPathOut, exactZAccum]
  · intro skills j hall
    have hsum : exactZAccum skills j = 0 := by
      unfold exactZAccum
      induction skills with
      | nil => simp
      | cons s tl ih =>
        simp only [List.map_cons, List.sum_cons]
        have hs0 : s.delta j = 0 := hall s (by simp)
        have htl0 : (tl.map (fun u => u.delta j)).sum = 0 :=
          ih (fun u hu => hall u (by simp [hu]))
        omega
    simp [dualPathOut, hsum]
  · intro s₁ s₂ hperm
    have hfun : dualPathOut baseQuant L s₁ = dualPathOut baseQuant L s₂ := by
      funext j
      simp [dualPathOut, exactZAccum_perm hperm j]
    exact ⟨hfun, congrArg digest hfun⟩
  · intro id sf j d
    simp [dualPathOut, exactZAccum]

/-- **Sticky `C*` Anti-Resurrection & Unconditional `SAFETY` Dominance on Dual-Path Sidecar:**
    1. **Sticky `C*` Anti-Resurrection:** If tombstone map `t₂` monotonically extends `t₁`
       (`∀ i, t₁ i = true → t₂ i = true`), any non-safety skill tombstoned under `t₁` cannot
       reappear in `filterActive t₂ skills`.
    2. **Unconditional `SAFETY` Dominance:** Every skill `s ∈ skills` with `s.isSafety = true`
       remains active in `filterActive t skills` for EVERY tombstone map `t` (even `fun _ => true`).
    3. **Total Non-Safety Excision Preserves `SAFETY` Exactly:** Under total excision
       `t_all = fun _ => true`, `dualPathOut` equals `L * baseQuant + exactZAccum (skills.filter (·.isSafety))`. -/
theorem dual_path_sticky_cstar_and_safety_dominance {B : ℕ}
    (baseQuant : Fin B → ℤ) (L : ℤ) (skills : List (SkillDelta B)) :
    (∀ (t₁ t₂ : ℕ → Bool), (∀ i, t₁ i = true → t₂ i = true) →
      ∀ s : SkillDelta B, s.isSafety = false → t₁ s.id = true →
      s ∉ filterActive t₂ skills) ∧
    (∀ (t : ℕ → Bool) (s : SkillDelta B),
      s ∈ skills → s.isSafety = true → s ∈ filterActive t skills) ∧
    (dualPathOut baseQuant L (filterActive (fun _ => true) skills) =
      dualPathOut baseQuant L (skills.filter (fun s => s.isSafety))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro t₁ t₂ hmono s hns ht1 hmem
    unfold filterActive at hmem
    rw [List.mem_filter] at hmem
    have ht2 : t₂ s.id = true := hmono s.id ht1
    simp [hns, ht2] at hmem
  · intro t s hmem hsf
    unfold filterActive
    rw [List.mem_filter]
    exact ⟨hmem, by simp [hsf]⟩
  · funext j
    have hfilt : filterActive (fun _ => true) skills = skills.filter (fun s => s.isSafety) := by
      unfold filterActive
      congr 1
      funext s
      simp
    rw [hfilt]

/-- **Unified Specialization Across All Three Frontier Formats (`MXFP4` B=32, `NVFP4` B=16, `MXFP8` B=32):**
    All three bit-frozen base quantizers inherit exact `Hot == Cold`, `DelSHA == 0`, `k!` invariance,
    and zero sibling drift unconditionally under `dualPathOut`. -/
theorem mxfp4_nvfp4_mxfp8_dual_path_specialization {D : Type}
    (x4 : Fin 32 → ℤ) (xNV : Fin 16 → ℤ) (x8 : Fin 32 → ℤ)
    (L4 LNV L8 : ℤ)
    (d32 : (Fin 32 → ℤ) → D) (d16 : (Fin 16 → ℤ) → D)
    (s4₁ s4₂ : List (SkillDelta 32)) (h4 : s4₁.Perm s4₂)
    (sN₁ sN₂ : List (SkillDelta 16)) (hN : sN₁.Perm sN₂)
    (s8₁ s8₂ : List (SkillDelta 32)) (h8 : s8₁.Perm s8₂) :
    (d32 (dualPathOut (mxfp4Block x4) L4 []) = d32 (fun j => L4 * mxfp4Block x4 j)) ∧
    (d32 (dualPathOut (mxfp4Block x4) L4 s4₁) = d32 (dualPathOut (mxfp4Block x4) L4 s4₂)) ∧
    (d16 (dualPathOut (nvfp4Block xNV) LNV []) = d16 (fun j => LNV * nvfp4Block xNV j)) ∧
    (d16 (dualPathOut (nvfp4Block xNV) LNV sN₁) = d16 (dualPathOut (nvfp4Block xNV) LNV sN₂)) ∧
    (d32 (dualPathOut (mxfp8Block x8) L8 []) = d32 (fun j => L8 * mxfp8Block x8 j)) ∧
    (d32 (dualPathOut (mxfp8Block x8) L8 s8₁) = d32 (dualPathOut (mxfp8Block x8) L8 s8₂)) := by
  have c4 := mxfp4_dual_path_sidecar_exact_hot_cold (mxfp4Block x4) L4 d32
  have cN := mxfp4_dual_path_sidecar_exact_hot_cold (nvfp4Block xNV) LNV d16
  have c8 := mxfp4_dual_path_sidecar_exact_hot_cold (mxfp8Block x8) L8 d32
  exact ⟨c4.2.1, (c4.2.2.2.2.1 h4).2, cN.2.1, (cN.2.2.2.2.1 hN).2, c8.2.1, (c8.2.2.2.2.1 h8).2⟩

/-! ### Two Concrete Nontrivial Realizability Witnesses for Fix B (Dual-Path Residual Sidecar) -/

/-- Adversarial `MXFP4` skills reusing the exact deltas that broke naive `MXFP4` in Part 2. -/
def skillBig32 : SkillDelta 32 := ⟨1, false, singleChanDelta32⟩
def skillOrderA32 : SkillDelta 32 := ⟨2, false, orderDeltaA32⟩
def skillOrderB32 : SkillDelta 32 := ⟨3, false, orderDeltaB32⟩

/-- **REALIZABILITY WITNESS B-1 (`mxfp4_dual_path_witness_1`):**
    Applies the EXACT adversarial `+100` (`+50.0`) delta and `k!` pair `(dA, dB)` that broke
    naive `MXFP4` in `mxfp4_single_channel_erases_sibling_and_breaks_hot_cold`:
    - Channel `0` receives exact unclipped `2 + 100 = 102` (zero saturation!),
    - Untouched sibling channel `1` remains bit-exact `2` (zero erasure!),
    - Permuted enrollment `[skillOrderA32, skillOrderB32]` vs `[skillOrderB32, skillOrderA32]`
      produces bit-identical outputs on ALL 32 channels (including `ch 4 = 7`),
    - Excising restores `mxfp4Block baseBlock32` bit-for-bit (`Hot == Cold`). -/
theorem mxfp4_dual_path_witness_1 :
    dualPathOut (mxfp4Block baseBlock32) 1 [skillBig32] ⟨0, by omega⟩ = 102 ∧
    dualPathOut (mxfp4Block baseBlock32) 1 [skillBig32] ⟨1, by omega⟩ = 2 ∧
    dualPathOut (mxfp4Block baseBlock32) 1 [skillOrderA32, skillOrderB32] =
      dualPathOut (mxfp4Block baseBlock32) 1 [skillOrderB32, skillOrderA32] ∧
    dualPathOut (mxfp4Block baseBlock32) 1 [skillOrderA32, skillOrderB32] ⟨4, by omega⟩ = 7 ∧
    dualPathOut (mxfp4Block baseBlock32) 1 [] = mxfp4Block baseBlock32 := by
  have hm0 : blockMax baseBlock32 = 2 := by
    apply blockMax_eq
    · intro j; simp only [baseBlock32]; split_ifs <;> norm_num
    · exact ⟨⟨0, by omega⟩, by simp [baseBlock32]⟩
  have he0 : mxfp4Exp baseBlock32 = 0 := by
    rw [mxfp4Exp, hm0, minPow2Exp_eq_iff _ _ _ (by norm_num)]
    norm_num
  have hbase0 : mxfp4Block baseBlock32 ⟨0, by omega⟩ = 2 := by
    unfold mxfp4Block; rw [he0]; simp [baseBlock32, e2m1QuantSigned, e2m1QuantMag]
  have hbase1 : mxfp4Block baseBlock32 ⟨1, by omega⟩ = 2 := by
    unfold mxfp4Block; rw [he0]; simp [baseBlock32, e2m1QuantSigned, e2m1QuantMag]
  have hbase4 : mxfp4Block baseBlock32 ⟨4, by omega⟩ = 0 := by
    unfold mxfp4Block; rw [he0]; simp [baseBlock32, e2m1QuantSigned, e2m1QuantMag]
  have hcore := mxfp4_dual_path_sidecar_exact_hot_cold (mxfp4Block baseBlock32) 1 id
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [dualPathOut, exactZAccum, skillBig32, singleChanDelta32, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil, hbase0]
    norm_num
  · simp only [dualPathOut, exactZAccum, skillBig32, singleChanDelta32, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil, hbase1]
    norm_num
  · exact (hcore.2.2.2.2.1 (List.Perm.swap skillOrderB32 skillOrderA32 [])).1
  · simp only [dualPathOut, exactZAccum, skillOrderA32, skillOrderB32, orderDeltaA32, orderDeltaB32,
      List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, hbase4]
    norm_num
  · funext j
    have := congrFun hcore.1 j
    simpa using this

/-- Adversarial Blackwell `NVFP4` (`B = 16`) skills with `SAFETY` and sticky `C*` tombstone. -/
def nvSkillUser16 : SkillDelta 16 := ⟨10, false, nvSingleDelta16⟩
def nvSkillSafety16 : SkillDelta 16 := ⟨20, true, fun j => if j.val = 2 then -50 else 0⟩
def nvSkillTomb16 : SkillDelta 16 := ⟨30, false, fun j => if j.val = 3 then 999 else 0⟩
def nvTombMap : ℕ → Bool := fun id => id == 30

/-- **REALIZABILITY WITNESS B-2 (`nvfp4_dual_path_witness_2_with_safety_and_cstar`):**
    On the EXACT adversarial 16-element Blackwell `NVFP4` block `nvBase16`:
    - User skill (`+280` on `ch 0`) applies unclipped (`8 + 280 = 288`), leaving sibling `ch 1 = 8` untouched;
    - Active `SAFETY` skill (`-50` on `ch 2`) persists unconditionally under BOTH partial tombstone
      `nvTombMap` AND total non-safety excision `fun _ => true`;
    - Sticky `C*` tombstoned skill (`id = 30`, `+999` on `ch 3`) is completely suppressed (`ch 3 = 0`);
    - Reversing enrollment order `[nvSkillUser16, nvSkillSafety16, nvSkillTomb16]` vs
      `[nvSkillTomb16, nvSkillSafety16, nvSkillUser16]` produces identical outputs on all 16 channels. -/
theorem nvfp4_dual_path_witness_2_with_safety_and_cstar :
    let active := filterActive nvTombMap [nvSkillUser16, nvSkillSafety16, nvSkillTomb16]
    let activeRev := filterActive nvTombMap [nvSkillTomb16, nvSkillSafety16, nvSkillUser16]
    dualPathOut (nvfp4Block nvBase16) 1 active ⟨0, by omega⟩ = 288 ∧
    dualPathOut (nvfp4Block nvBase16) 1 active ⟨1, by omega⟩ = 8 ∧
    dualPathOut (nvfp4Block nvBase16) 1 active ⟨2, by omega⟩ = -50 ∧
    dualPathOut (nvfp4Block nvBase16) 1 active ⟨3, by omega⟩ = 0 ∧
    dualPathOut (nvfp4Block nvBase16) 1 active = dualPathOut (nvfp4Block nvBase16) 1 activeRev ∧
    dualPathOut (nvfp4Block nvBase16) 1
      (filterActive (fun _ => true) [nvSkillUser16, nvSkillSafety16, nvSkillTomb16]) ⟨2, by omega⟩ = -50 ∧
    dualPathOut (nvfp4Block nvBase16) 1
      (filterActive (fun _ => true) [nvSkillUser16, nvSkillSafety16, nvSkillTomb16]) ⟨0, by omega⟩ = 8 := by
  have hm0 : blockMax nvBase16 = 8 := by
    apply blockMax_eq
    · intro j; simp only [nvBase16]; split_ifs <;> norm_num
    · exact ⟨⟨0, by omega⟩, by simp [nvBase16]⟩
  have hc0 : nvfp4Code nvBase16 = 1 := by
    rw [nvfp4Code, hm0, nvfp4ScaleCode_eq_iff _ _ (by norm_num [e4m3Val]) (by norm_num) (by norm_num)]
    norm_num [e4m3Val]
  have hb0 : nvfp4Block nvBase16 ⟨0, by omega⟩ = 8 := by
    unfold nvfp4Block; rw [hc0]; simp [nvBase16, e4m3Val, e2m1QuantSigned, e2m1QuantMag]
  have hb1 : nvfp4Block nvBase16 ⟨1, by omega⟩ = 8 := by
    unfold nvfp4Block; rw [hc0]; simp [nvBase16, e4m3Val, e2m1QuantSigned, e2m1QuantMag]
  have hb2 : nvfp4Block nvBase16 ⟨2, by omega⟩ = 0 := by
    unfold nvfp4Block; rw [hc0]; simp [nvBase16, e4m3Val, e2m1QuantSigned, e2m1QuantMag]
  have hb3 : nvfp4Block nvBase16 ⟨3, by omega⟩ = 0 := by
    unfold nvfp4Block; rw [hc0]; simp [nvBase16, e4m3Val, e2m1QuantSigned, e2m1QuantMag]
  have hact : filterActive nvTombMap [nvSkillUser16, nvSkillSafety16, nvSkillTomb16] =
      [nvSkillUser16, nvSkillSafety16] := by
    simp [filterActive, nvTombMap, nvSkillUser16, nvSkillSafety16, nvSkillTomb16]
  have hactRev : filterActive nvTombMap [nvSkillTomb16, nvSkillSafety16, nvSkillUser16] =
      [nvSkillSafety16, nvSkillUser16] := by
    simp [filterActive, nvTombMap, nvSkillUser16, nvSkillSafety16, nvSkillTomb16]
  have hactAll : filterActive (fun _ => true) [nvSkillUser16, nvSkillSafety16, nvSkillTomb16] =
      [nvSkillSafety16] := by
    simp [filterActive, nvSkillUser16, nvSkillSafety16, nvSkillTomb16]
  have hcore := mxfp4_dual_path_sidecar_exact_hot_cold (nvfp4Block nvBase16) 1 id
  dsimp only
  rw [hact, hactRev, hactAll]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [dualPathOut, exactZAccum, nvSkillUser16, nvSkillSafety16, nvSingleDelta16,
      List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, hb0]
    norm_num
  · simp only [dualPathOut, exactZAccum, nvSkillUser16, nvSkillSafety16, nvSingleDelta16,
      List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, hb1]
    norm_num
  · simp only [dualPathOut, exactZAccum, nvSkillUser16, nvSkillSafety16, nvSingleDelta16,
      List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, hb2]
    norm_num
  · simp only [dualPathOut, exactZAccum, nvSkillUser16, nvSkillSafety16, nvSingleDelta16,
      List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, hb3]
    norm_num
  · exact (hcore.2.2.2.2.1 (List.Perm.swap nvSkillSafety16 nvSkillUser16 [])).1
  · simp only [dualPathOut, exactZAccum, nvSkillSafety16, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil, hb2]
    norm_num
  · simp only [dualPathOut, exactZAccum, nvSkillSafety16, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil, hb0]
    norm_num

end JubileeV9.M14

/-! ============================================================================
## Axiom Verification Audit (Standard Axioms Only)
============================================================================ -/

#print axioms JubileeV9.M14.minPow2Exp_eq_iff
#print axioms JubileeV9.M14.e2m1_flush_to_zero_iff
#print axioms JubileeV9.M14.e4m3_flush_to_zero_iff
#print axioms JubileeV9.M14.nvfp4ScaleCode_eq_iff
#print axioms JubileeV9.M14.mxfp4_single_channel_erases_sibling_and_breaks_hot_cold
#print axioms JubileeV9.M14.nvfp4_b16_single_channel_erases_sibling_and_breaks_hot_cold
#print axioms JubileeV9.M14.mxfp8_b32_single_channel_erases_sibling_and_breaks_hot_cold
#print axioms JubileeV9.M14.mxfp4_exponent_shift_amplification_and_erasure_law
#print axioms JubileeV9.M14.mxfp4_slack_certificate_zero_sibling_drift
#print axioms JubileeV9.M14.nvfp4_slack_certificate_zero_sibling_drift
#print axioms JubileeV9.M14.mxfp8_slack_certificate_zero_sibling_drift
#print axioms JubileeV9.M14.mxfp4_slack_witness_1
#print axioms JubileeV9.M14.mxfp4_slack_witness_2_and_nvfp4
#print axioms JubileeV9.M14.frozen_scale_channel_local
#print axioms JubileeV9.M14.frozen_scale_saturation_wall
#print axioms JubileeV9.M14.downstream_unpinned_mx_impossibility_wall
#print axioms JubileeV9.M14.mxfp4_dual_path_sidecar_exact_hot_cold
#print axioms JubileeV9.M14.dual_path_sticky_cstar_and_safety_dominance
#print axioms JubileeV9.M14.mxfp4_nvfp4_mxfp8_dual_path_specialization
#print axioms JubileeV9.M14.mxfp4_dual_path_witness_1
#print axioms JubileeV9.M14.nvfp4_dual_path_witness_2_with_safety_and_cstar
