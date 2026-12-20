import Init

/-!
# V9-M15 · Quantize-Before-Reduce Integer-Domain TP SGMV, Parametric Single-RNE FP8/FP16 Decode
# and WGMMA Margin Guard

Jubilee AI v9.0, Operation Frontier Drop-In, Stage-2 miner 15 / 42 (Claude brain), Domain F3.
Pure `Init`, Lean 4.36.0, compiled with `-DwarningAsError=true`.
Zero proof holes, zero custom axioms, every concrete fact is checked by the kernel with `decide`.

Unifies the Stage-1 seeds Claude `F3-B02` (Exact-Z is exact only after an FP32 projection) with
Track-B `F3-B06` (Hopper FP8 WGMMA 14-bit accumulation / Split-K batch drift) and Track-B `F3-B07`
(`int64 → float64 → FP8/FP16` double rounding, E4M3FN subnormal and `0x7F` NaN gap).

* Part 0  The RNE primitive `rneDiv`: half-step error bound, exactness, tie-to-even, sharpness.
* Part 1  Obstructions: rank-local RNE before the TP reduction (parametric in TP = 2m and in the
          quantum), FP32 `BLOCK_K` / split-K drift, `int64 → float64 → FP8/FP16` double rounding
          for E4M3FN, E5M2 and FP16, and the naive non-saturating `0x7F` NaN code.
* Part 2  Fix A: quantize before reduce. Exact integer shard terms summed across TP ranks, in any
          shard assignment and any binary reduction tree, then ONE serial RNE. TP = 1, 4, 8 are
          bit-identical; `Hot == Cold` excision and `k!` skill-order invariance; int64 headroom.
* Part 3  Fix B: parametric subnormal-aware saturating single-RNE decode for any binary format
          `(f, uexp, maxCode)`; nearest-with-half-step error, correct format ulp, exact on the grid,
          never the NaN/Inf code; the `float64` path is exact iff-boundary at `|z| < 2^53`.
* Part 4  Fix C: WGMMA 14-bit accumulation split-K argmax flip, the certified margin guard
          `margin > 2ε`, the sharpness wall at `margin = 2ε`, and SAFETY dominance of the guard.
-/

namespace JubileeV9.M15

set_option autoImplicit false
set_option exponentiation.threshold 512

/-! ## Part 0 — the RNE primitive -/

/-- Round `a / d` to the nearest integer, ties to even (`d > 0`). -/
def rneDiv (a d : Nat) : Nat :=
  if d < 2 * (a % d) ∨ (d = 2 * (a % d) ∧ (a / d) % 2 = 1) then a / d + 1 else a / d

theorem rneDiv_bounds (a d : Nat) : a / d ≤ rneDiv a d ∧ rneDiv a d ≤ a / d + 1 := by
  unfold rneDiv
  split <;> omega

/-- Nearest property: `|2a - 2·d·rneDiv a d| ≤ d`, i.e. the error is at most half a step. -/
theorem rneDiv_near (a d : Nat) (hd : 0 < d) :
    2 * a ≤ 2 * (d * rneDiv a d) + d ∧ 2 * (d * rneDiv a d) ≤ 2 * a + d := by
  have h1 := Nat.div_add_mod a d
  have h2 := Nat.mod_lt a hd
  unfold rneDiv
  split
  · rename_i h
    rw [Nat.mul_succ]
    generalize a / d = Q at *
    generalize a % d = R at *
    omega
  · rename_i h
    generalize a / d = Q at *
    generalize a % d = R at *
    omega

/-- Exactness: on the grid (`d ∣ a`) the rounding does nothing. -/
theorem rneDiv_exact_of_dvd (a d : Nat) (hd : 0 < d) (h : d ∣ a) : rneDiv a d = a / d := by
  have hm : a % d = 0 := Nat.mod_eq_zero_of_dvd h
  unfold rneDiv
  rw [hm]
  have : ¬ (d < 2 * 0 ∨ (d = 2 * 0 ∧ (a / d) % 2 = 1)) := by omega
  simp only [this, ↓reduceIte]

/-- Tie-to-even: at an exact midpoint the result is even. -/
theorem rneDiv_tie_even (a d : Nat) (ht : d = 2 * (a % d)) : rneDiv a d % 2 = 0 := by
  unfold rneDiv
  split <;> omega

/-- `rneDiv (2^t) (2^(t+1)) = 0`: the exact half-step tie at an even quotient rounds down. -/
theorem rneDiv_half_pow (t : Nat) : rneDiv (2^t) (2^(t+1)) = 0 := by
  have hp : 2^(t+1) = 2 * 2^t := by rw [Nat.pow_succ, Nat.mul_comm]
  have hlt : 2^t < 2^(t+1) := Nat.pow_lt_pow_right (by decide) (Nat.lt_succ_self t)
  have hd : 2^t / 2^(t+1) = 0 := Nat.div_eq_of_lt hlt
  have hm : 2^t % 2^(t+1) = 2^t := Nat.mod_eq_of_lt hlt
  unfold rneDiv
  rw [hd, hm]
  have : ¬ (2^(t+1) < 2 * 2^t ∨ (2^(t+1) = 2 * 2^t ∧ 0 % 2 = 1)) := by omega
  simp only [this, ↓reduceIte]

/-- Sharpness (`Upper == Lower`): the half-step bound of `rneDiv_near` is attained for every step
`2^(t+1)`, so no RNE decode can promise a smaller worst-case error. -/
theorem rneDiv_half_step_attained (t : Nat) :
    2 * (2^t) = 2 * (2^(t+1) * rneDiv (2^t) (2^(t+1))) + 2^(t+1) := by
  rw [rneDiv_half_pow, Nat.mul_zero, Nat.mul_zero, Nat.zero_add, Nat.pow_succ, Nat.mul_comm]

/-! ## Part 1 — obstructions -/

def nsum : List Nat → Nat
  | [] => 0
  | x :: xs => x + nsum xs

theorem nsum_replicate (n x : Nat) : nsum (List.replicate n x) = n * x := by
  induction n with
  | zero => simp [nsum]
  | succ n ih => rw [List.replicate_succ, nsum, ih, Nat.succ_mul, Nat.add_comm]

/-- Rank-local RNE (each TP rank rounds its partial to the output quantum `d`) before reduction. -/
def localThenReduce (d : Nat) (parts : List Nat) : Nat := nsum (parts.map (fun p => rneDiv p d))
/-- One RNE after the exact reduction. -/
def reduceThenRound (d : Nat) (parts : List Nat) : Nat := rneDiv (nsum parts) d

/-- **Obstruction (`F3-B02`, parametric).** For every TP degree `2m ≥ 2` and every output quantum
`2^(t+1)`, partials sitting exactly on the half-step tie flip parity: rank-local RNE returns `0`
while one RNE after the reduction returns `m`. -/
theorem tp_local_rounding_breaks_parity (t m : Nat) (hm : 0 < m) :
    localThenReduce (2^(t+1)) (List.replicate (2*m) (2^t)) = 0 ∧
    reduceThenRound (2^(t+1)) (List.replicate (2*m) (2^t)) = m ∧
    localThenReduce (2^(t+1)) (List.replicate (2*m) (2^t)) ≠
      reduceThenRound (2^(t+1)) (List.replicate (2*m) (2^t)) := by
  have hl : localThenReduce (2^(t+1)) (List.replicate (2*m) (2^t)) = 0 := by
    unfold localThenReduce
    rw [List.map_replicate, rneDiv_half_pow, nsum_replicate, Nat.mul_zero]
  have hp : 2^(t+1) = 2 * 2^t := by rw [Nat.pow_succ, Nat.mul_comm]
  have hpos : 0 < 2^(t+1) := Nat.two_pow_pos _
  have hr : reduceThenRound (2^(t+1)) (List.replicate (2*m) (2^t)) = m := by
    unfold reduceThenRound
    rw [nsum_replicate]
    have he : 2 * m * 2^t = m * 2^(t+1) := by
      rw [hp, Nat.mul_comm 2 m, Nat.mul_assoc]
    rw [he, rneDiv_exact_of_dvd _ _ hpos (Nat.dvd_mul_left _ _), Nat.mul_div_cancel _ hpos]
  refine ⟨hl, hr, ?_⟩
  rw [hl, hr]; omega

/-- Witnesses at Jubilee's `quantum_bits = 12` grid: TP = 4 and TP = 8. -/
theorem tp_local_rounding_witness_tp4_tp8 :
    localThenReduce (2^12) [2^11, 2^11, 2^11, 2^11] = 0 ∧
    reduceThenRound (2^12) [2^11, 2^11, 2^11, 2^11] = 2 ∧
    localThenReduce (2^12) [2^11, 2^11, 2^11, 2^11, 2^11, 2^11, 2^11, 2^11] = 0 ∧
    reduceThenRound (2^12) [2^11, 2^11, 2^11, 2^11, 2^11, 2^11, 2^11, 2^11] = 4 := by decide

/-- Round-to-nearest-even to `p` significant bits (FP32 `p = 24`, BF16 `p = 8`, float64 `p = 53`). -/
def rneP (p a : Nat) : Nat :=
  let s := a.log2 + 1 - p
  let d := 2^s
  let q := a / d
  let r := a % d
  (if d < 2*r ∨ (d = 2*r ∧ q % 2 = 1) then q+1 else q) * d

def fadd (p a b : Nat) : Nat := rneP p (a + b)
def seqSum (p : Nat) (xs : List Nat) : Nat := xs.foldl (fadd p) 0
def tpSum (p : Nat) (shards : List (List Nat)) : Nat := seqSum p (shards.map (seqSum p))

/-- **Obstruction (FP32 `BLOCK_K` / RowParallel drift).** The same three FP32 summands give
`2^24` with a sequential K loop and `2^24 + 2` with two K blocks (or two TP ranks). -/
theorem fp32_blockk_tp_drift :
    seqSum 24 [2^24, 1, 1] = 2^24 ∧ tpSum 24 [[2^24], [1, 1]] = 2^24 + 2 := by decide

/-! ### Format lattice and the naive decode -/

/-- A binary interchange format, magnitudes in units of its least subnormal `2^-uexp`:
`f` fraction bits and the largest finite magnitude code `maxCode`. -/
structure Fmt where
  f : Nat
  uexp : Nat
  maxCode : Nat

/-- OCP FP8 E4M3FN: 3 fraction bits, least subnormal `2^-9`, max finite `0x7E = 448`, `0x7F` NaN. -/
def e4m3fn : Fmt := ⟨3, 9, 126⟩
/-- OCP FP8 E5M2: 2 fraction bits, least subnormal `2^-16`, max finite `0x7B = 57344`. -/
def e5m2 : Fmt := ⟨2, 16, 123⟩
/-- IEEE binary16: 10 fraction bits, least subnormal `2^-24`, max finite `0x7BFF = 65504`. -/
def fp16 : Fmt := ⟨10, 24, 31743⟩

/-- Value (in least-subnormal units) of magnitude code `c`: biased exponent `c / 2^f`, fraction
`c % 2^f`, gradual subnormals at exponent `0`. -/
def cval (f c : Nat) : Nat :=
  if c / 2^f = 0 then c % 2^f else (2^f + c % 2^f) * 2^(c / 2^f - 1)

/-- Exact rational magnitude `N / D` (in least-subnormal units) rounded ONCE onto the format grid:
returns `(q, e)` with value `q·2^e`. Subnormal / first binade has step `1`; binade `e` has step `2^e`. -/
def rneGrid (f N D : Nat) : Nat × Nat :=
  if N / D < 2^f then (rneDiv N D, 0)
  else (rneDiv N (D * 2^((N / D).log2 - f)), (N / D).log2 - f)

/-- The magnitude code of a grid point `(q, e)`: `e·2^f + q` (carry into the next binade included). -/
def codeOf (f : Nat) (qe : Nat × Nat) : Nat := qe.2 * 2^f + qe.1

/-- Single-RNE magnitude code of `a · 2^-qb` with NO saturation (the naive bitwise encoder). -/
def rawCode (F : Fmt) (qb a : Nat) : Nat := codeOf F.f (rneGrid F.f (a * 2^F.uexp) (2^qb))

/-- The engine's fallback for FP16/FP8: `int64 → float64` (53-bit RNE) and then RNE to the target. -/
def f64PathCode (F : Fmt) (qb a : Nat) : Nat := rawCode F qb (rneP 53 a)

/-- **Obstruction (`F3-B07`): `int64 → float64 → FP8/FP16` double rounding**, all three formats.
E4M3FN at `z = 19·2^50 - 1` (Track-B seed) and at the edge `z = 19·2^49 - 1` (just above `2^53`):
single RNE gives code `89 = 18.0`, the float64 path gives `90 = 20.0`. E5M2 at `z = 11·2^50 - 1`:
`73 = 10.0` vs `74 = 12.0`. FP16 at `z = 2051·2^42 - 1` (`qb = 45`): `23553` vs `23554`.
Every `z` is a valid signed int64 (`< 2^63`) and at least `2^53`. -/
theorem double_rounding_int64_to_f64_to_fp8_breaks_rne :
    (19*2^50 - 1 < 2^63 ∧ rawCode e4m3fn 50 (19*2^50 - 1) = 89 ∧
      f64PathCode e4m3fn 50 (19*2^50 - 1) = 90 ∧
      cval 3 89 = 18 * 2^9 ∧ cval 3 90 = 20 * 2^9) ∧
    (2^53 ≤ 19*2^49 - 1 ∧ rawCode e4m3fn 49 (19*2^49 - 1) = 89 ∧
      f64PathCode e4m3fn 49 (19*2^49 - 1) = 90) ∧
    (2^53 ≤ 11*2^50 - 1 ∧ rawCode e5m2 50 (11*2^50 - 1) = 73 ∧
      f64PathCode e5m2 50 (11*2^50 - 1) = 74 ∧
      cval 2 73 = 10 * 2^16 ∧ cval 2 74 = 12 * 2^16) ∧
    (2^53 ≤ 2051*2^42 - 1 ∧ 2051*2^42 - 1 < 2^63 ∧ rawCode fp16 45 (2051*2^42 - 1) = 23553 ∧
      f64PathCode fp16 45 (2051*2^42 - 1) = 23554) := by decide

/-- **Obstruction (`F3-B07`): naive non-saturating E4M3FN produces the NaN code `0x7F`.**
At `qb = 12`, `465.0` (any value in `(464, 496)`) encodes to `127 = 0x7F` (NaN in E4M3FN), `496.0`
runs past the 7-bit magnitude field into the sign bit (`128`). The exact tie `464.0` goes to the
even `448.0 = 0x7E`. FP16 `65520.0` and E5M2 `61440.0` hit the Inf codes `0x7C00` and `0x7C`. -/
theorem naive_e4m3fn_nan_overflow :
    rawCode e4m3fn 12 (465 * 2^12) = 0x7F ∧ rawCode e4m3fn 12 (495 * 2^12) = 0x7F ∧
    rawCode e4m3fn 12 (496 * 2^12) = 128 ∧ rawCode e4m3fn 12 (464 * 2^12) = 0x7E ∧
    rawCode fp16 0 65520 = 0x7C00 ∧ rawCode e5m2 0 61440 = 0x7C := by decide

/-! ## Part 2 — Fix A: quantize before reduce (integer-domain TP) -/

def isum : List Int → Int
  | [] => 0
  | x :: xs => x + isum xs

theorem isum_append : ∀ xs ys : List Int, isum (xs ++ ys) = isum xs + isum ys
  | [], ys => by simp [isum]
  | x :: xs, ys => by rw [List.cons_append, isum, isum, isum_append xs ys]; omega

theorem isum_perm {l₁ l₂ : List Int} (p : l₁.Perm l₂) : isum l₁ = isum l₂ := by
  induction p with
  | nil => rfl
  | cons x _ ih => simp only [isum, ih]
  | swap x y l => simp only [isum]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

theorem shards_exact : ∀ sh : List (List Int), isum (sh.map isum) = isum sh.flatten
  | [] => by simp [isum]
  | s :: sh => by rw [List.map_cons, isum, List.flatten_cons, isum_append, shards_exact sh]

/-- An arbitrary binary all-reduce tree (ring, recursive halving, NVLS, tree, any shape). -/
inductive RTree where
  | leaf (x : Int)
  | node (l r : RTree)

def RTree.total : RTree → Int
  | .leaf x => x
  | .node l r => l.total + r.total

def RTree.leaves : RTree → List Int
  | .leaf x => [x]
  | .node l r => l.leaves ++ r.leaves

theorem RTree.total_eq_isum : ∀ t : RTree, t.total = isum t.leaves
  | .leaf x => by simp [RTree.total, RTree.leaves, isum]
  | .node l r => by
      rw [RTree.total, RTree.leaves, isum_append, RTree.total_eq_isum l, RTree.total_eq_isum r]

/-- **Fix A (`exactz_integer_domain_tp_invariant`).** Quantize before reduce: once every shard term
is an exact integer (power-of-two activation scale from an exact MAX all-reduce, fixed `A`/`B`
scales), then for ANY TP degree, ANY shard assignment, ANY in-shard order and ANY binary
reduction tree over the same multiset of terms, the reduced integer is identical, and so is
every function of it — in particular one serial single-RNE decode. -/
theorem exactz_integer_domain_tp_invariant {α : Type} (dec : Int → α) (xs : List Int)
    (sh : List (List Int)) (t : RTree) (hs : sh.flatten.Perm xs) (ht : t.leaves.Perm xs) :
    isum (sh.map isum) = isum xs ∧ t.total = isum xs ∧
    dec (isum (sh.map isum)) = dec t.total := by
  have h1 : isum (sh.map isum) = isum xs := by rw [shards_exact, isum_perm hs]
  have h2 : t.total = isum xs := by rw [RTree.total_eq_isum, isum_perm ht]
  exact ⟨h1, h2, by rw [h1, h2]⟩

/-- Signed saturating single-RNE decode of an int64 accumulator (sign, magnitude code). -/
def satCode (F : Fmt) (qb a : Nat) : Nat := min (rawCode F qb a) F.maxCode
def decodeZ (F : Fmt) (qb : Nat) (z : Int) : Bool × Nat := (decide (z < 0), satCode F qb z.natAbs)

/-- Witness 1: TP = 1, TP = 4, TP = 8 and a skewed tree agree bit-for-bit through the E4M3FN
decode at `qb = 12` (terms include the `F3-B02` half-step ties). -/
theorem exactz_tp_witness_e4m3fn :
    let xs : List Int := [2048, 2048, -2048, 2048, 2048, 2048, -6000, 7000]
    isum ([xs].map isum) = 9192 ∧
    decodeZ e4m3fn 12 (isum ([xs].map isum)) =
      decodeZ e4m3fn 12 (isum ([[2048, 2048], [-2048, 2048], [2048, 2048], [-6000, 7000]].map isum)) ∧
    decodeZ e4m3fn 12 (isum ([[2048], [2048], [-2048], [2048], [2048], [2048], [-6000], [7000]].map isum)) =
      decodeZ e4m3fn 12 (RTree.node (.node (.leaf 7000) (.node (.leaf (-6000)) (.leaf 2048)))
        (.node (.node (.leaf 2048) (.leaf 2048)) (.node (.leaf (-2048)) (.node (.leaf 2048) (.leaf 2048))))).total ∧
    decodeZ e4m3fn 12 9192 = (false, 65) := by decide

/-- Witness 2: an FP16 / E5M2 accumulator reduced by TP = 2 shards in two orders and by a tree. -/
theorem exactz_tp_witness_fp16_e5m2 :
    isum ([[123456789, -3], [-987654, 42, 1]].map isum) = 122469175 ∧
    isum ([[1, 42, -987654], [-3, 123456789]].map isum) = 122469175 ∧
    (RTree.node (.leaf (-987654)) (.node (.node (.leaf 42) (.leaf 123456789)) (.node (.leaf 1) (.leaf (-3))))).total
      = 122469175 ∧
    decodeZ fp16 20 122469175 = (false, 22349) ∧ decodeZ e5m2 20 122469175 = (false, 87) := by decide

/-- `Hot == Cold` (`DelSHA == 0`): excising a skill's exact integer contribution from the hot
accumulator returns exactly the cold accumulator, hence the identical decoded bits. -/
theorem exactz_hot_cold_excision {α : Type} (dec : Int → α) (base skill : List Int) :
    isum (base ++ skill) - isum skill = isum base ∧
    dec (isum (base ++ skill) - isum skill) = dec (isum base) := by
  have h : isum (base ++ skill) - isum skill = isum base := by rw [isum_append]; omega
  exact ⟨h, by rw [h]⟩

/-- `k!` enrollment-order invariance across skills (any permutation of the per-skill integer
blocks gives the same accumulator and the same decoded bits). -/
theorem exactz_kfact_order_invariant {α : Type} (dec : Int → α) (skills skills' : List (List Int))
    (p : skills.Perm skills') : dec (isum (skills.map isum)) = dec (isum (skills'.map isum)) := by
  rw [shards_exact, shards_exact, isum_perm (List.Perm.flatten p)]

/-- int64 headroom: `|isum xs| ≤ length · B` when every term is in `[-B, B]`. -/
theorem isum_bound (B : Int) : ∀ xs : List Int, (∀ x ∈ xs, -B ≤ x ∧ x ≤ B) →
    -((xs.length : Int) * B) ≤ isum xs ∧ isum xs ≤ (xs.length : Int) * B
  | [], _ => by simp [isum]
  | x :: xs, h => by
      have hx := h x (by simp)
      have ih := isum_bound B xs (fun y hy => h y (by simp [hy]))
      have e : ((x :: xs).length : Int) * B = (xs.length : Int) * B + B := by
        rw [List.length_cons, Int.natCast_succ, Int.add_mul, Int.one_mul]
      rw [e, isum]
      omega

/-- Every TP shard partial and the full reduction stay inside signed int64 when `K` terms of
magnitude `≤ B` satisfy `K·B ≤ 2^63 - 1` (the certificate Jubilee's `symL1` guard enforces). -/
theorem tp_partials_int64_safe (B : Int) (K : Nat) (sh : List (List Int)) (hB : 0 ≤ B)
    (hterm : ∀ x ∈ sh.flatten, -B ≤ x ∧ x ≤ B) (hK : sh.flatten.length ≤ K)
    (hcap : (K : Int) * B ≤ 2^63 - 1) :
    (-(2^63 - 1) ≤ isum (sh.map isum) ∧ isum (sh.map isum) ≤ 2^63 - 1) ∧
    ∀ s ∈ sh, -(2^63 - 1) ≤ isum s ∧ isum s ≤ 2^63 - 1 := by
  have hK' : ((sh.flatten.length : Nat) : Int) * B ≤ (K : Int) * B :=
    Int.mul_le_mul_of_nonneg_right (Int.ofNat_le.mpr hK) hB
  refine ⟨?_, ?_⟩
  · have hb := isum_bound B sh.flatten hterm
    rw [shards_exact]
    omega
  · intro s hs
    have hsub : ∀ x ∈ s, -B ≤ x ∧ x ≤ B := fun x hx => hterm x (List.mem_flatten.mpr ⟨s, hs, hx⟩)
    have hb := isum_bound B s hsub
    have hlen : s.length ≤ sh.flatten.length := by
      have hsl : List.Sublist s sh.flatten := List.sublist_flatten_of_mem hs
      exact hsl.length_le
    have hs' : ((s.length : Nat) : Int) * B ≤ ((sh.flatten.length : Nat) : Int) * B :=
      Int.mul_le_mul_of_nonneg_right (Int.ofNat_le.mpr hlen) hB
    omega

/-! ## Part 3 — Fix B: parametric subnormal-aware saturating single-RNE decode -/

/-- Core grid lemma: one RNE onto the format grid, with the exact format ulp. -/
theorem rneGrid_fst (f N D : Nat) : (rneGrid f N D).1 = rneDiv N (D * 2^(rneGrid f N D).2) := by
  unfold rneGrid
  split <;> simp

theorem rneGrid_spec (f N D : Nat) (hD : 0 < D) :
    let q := (rneGrid f N D).1
    let e := (rneGrid f N D).2
    (2 * N ≤ 2 * (D * 2^e * q) + D * 2^e ∧ 2 * (D * 2^e * q) ≤ 2 * N + D * 2^e) ∧
    ((e = 0 ∧ q ≤ 2^f) ∨ (2^f ≤ q ∧ q ≤ 2^(f+1))) ∧
    (D * 2^e ∣ N → D * 2^e * q = N) := by
  intro q e
  have hDe : 0 < D * 2^e := Nat.mul_pos hD (Nat.two_pow_pos _)
  have hq : q = rneDiv N (D * 2^e) := rneGrid_fst f N D
  refine ⟨by rw [hq]; exact rneDiv_near N (D * 2^e) hDe, ?_, ?_⟩
  · simp only [q, e, rneGrid]
    split
    · rename_i h
      left
      refine ⟨rfl, ?_⟩
      have hb := rneDiv_bounds N D
      omega
    · rename_i h
      right
      have hn : 2^f ≤ N / D := Nat.le_of_not_lt h
      have hn0 : N / D ≠ 0 := by have := Nat.two_pow_pos f; omega
      have hL : f ≤ (N / D).log2 := by
        apply Nat.le_of_not_lt
        intro hlt
        exact absurd ((Nat.log2_lt hn0).mp hlt) (by omega)
      have hlo := Nat.log2_self_le hn0
      have hhi := @Nat.lt_log2_self (N / D)
      generalize hLdef : (N / D).log2 = L at hL hlo hhi
      have hsplit : L = f + (L - f) := by omega
      generalize hedef : L - f = e' at hsplit
      have hp : 0 < 2^e' := Nat.two_pow_pos _
      have hdiv : N / (D * 2^e') = N / D / 2^e' := (Nat.div_div_eq_div_mul N D (2^e')).symm
      have hb := rneDiv_bounds N (D * 2^e')
      rw [hdiv] at hb
      have hlow : 2^f ≤ N / D / 2^e' := by
        rw [Nat.le_div_iff_mul_le hp, ← Nat.pow_add]
        rw [hsplit] at hlo
        exact hlo
      have hupp : N / D / 2^e' < 2^(f+1) := by
        rw [Nat.div_lt_iff_lt_mul hp, ← Nat.pow_add]
        have : f + 1 + e' = L + 1 := by omega
        rw [this]
        exact hhi
      omega
  · intro hdvd
    rw [Nat.mul_comm]
    have hx : rneDiv N (D * 2^e) = N / (D * 2^e) := rneDiv_exact_of_dvd N _ hDe hdvd
    rw [hq, hx, Nat.mul_comm]
    exact Nat.mul_div_cancel' hdvd

/-- Code ↔ value: the code `e·2^f + q` of a grid point decodes to exactly `q·2^e`
(gradual subnormals and the carry into the next binade included). -/
theorem cval_codeOf (f e q : Nat) (h : (e = 0 ∧ q ≤ 2^f) ∨ (2^f ≤ q ∧ q ≤ 2^(f+1))) :
    cval f (codeOf f (q, e)) = q * 2^e := by
  have hP : 0 < 2^f := Nat.two_pow_pos f
  have h2 : 2^(f+1) = 2^f + 2^f := by rw [Nat.pow_succ]; omega
  unfold cval codeOf
  simp only
  generalize hPdef : 2^f = P at *
  rcases h with ⟨he, hq⟩ | ⟨hlo, hhi⟩
  · subst he
    rw [Nat.zero_mul, Nat.zero_add]
    rcases Nat.lt_or_ge q P with hlt | hge
    · have hd : q / P = 0 := Nat.div_eq_of_lt hlt
      rw [hd, Nat.mod_eq_of_lt hlt]; simp
    · have hq' : q = P := by omega
      subst hq'
      rw [Nat.div_self hP, Nat.mod_self]
      split
      · omega
      · simp
  · rcases Nat.lt_or_ge q (P + P) with hlt | hge
    · have hc : e * P + q = (q - P) + (e + 1) * P := by rw [Nat.succ_mul]; omega
      have hr : q - P < P := by omega
      have hdv : (e * P + q) / P = e + 1 := by
        rw [hc, Nat.add_mul_div_right _ _ hP, Nat.div_eq_of_lt hr, Nat.zero_add]
      have hmd : (e * P + q) % P = q - P := by
        rw [hc, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]
      rw [hdv, hmd]
      split
      · omega
      · have : P + (q - P) = q := by omega
        rw [this, Nat.add_sub_cancel]
    · have hq' : q = P + P := by omega
      subst hq'
      have hc : e * P + (P + P) = 0 + (e + 2) * P := by
        rw [Nat.zero_add, Nat.add_mul]; omega
      have hdv : (e * P + (P + P)) / P = e + 2 := by
        rw [hc, Nat.add_mul_div_right _ _ hP, Nat.zero_div, Nat.zero_add]
      have hmd : (e * P + (P + P)) % P = 0 := by
        rw [hc, Nat.add_mul_mod_self_right, Nat.zero_mod]
      rw [hdv, hmd]
      split
      · omega
      · have h21 : e + 2 - 1 = e + 1 := by omega
        rw [Nat.add_zero, h21, Nat.pow_succ, Nat.mul_comm (2^e) 2, ← Nat.mul_assoc, Nat.mul_two]

/-- **Fix B (`single_rne_saturating_exact`, parametric in the format).** For every format
`F = (f, uexp, maxCode)`, every `quantum_bits` and every int64 magnitude `a`, the decode
`satCode F qb a` is (1) the code of a grid point `q·2^e` whose value is within half a format ulp of
the exact `a·2^-qb` (a single RNE: no intermediate float64), (2) on a valid `(f+1)`-bit significand
or a subnormal, (3) exact whenever `a·2^-qb` is representable, (4) never above `maxCode` (never the
NaN / Inf code), and (5) equal to the unsaturated code whenever that code is finite. -/
theorem single_rne_saturating_exact (F : Fmt) (qb a : Nat) :
    let N := a * 2^F.uexp
    let D := 2^qb
    let q := (rneGrid F.f N D).1
    let e := (rneGrid F.f N D).2
    cval F.f (rawCode F qb a) = q * 2^e ∧
    (2 * N ≤ 2 * (D * (q * 2^e)) + D * 2^e ∧ 2 * (D * (q * 2^e)) ≤ 2 * N + D * 2^e) ∧
    (D * 2^e ∣ N → D * (q * 2^e) = N) ∧
    satCode F qb a ≤ F.maxCode ∧
    (rawCode F qb a ≤ F.maxCode → satCode F qb a = rawCode F qb a) := by
  intro N D q e
  have hD : 0 < D := Nat.two_pow_pos qb
  obtain ⟨hnear, hwin, hexact⟩ := rneGrid_spec F.f N D hD
  have hre : D * (q * 2^e) = D * 2^e * q := by
    rw [Nat.mul_comm q, Nat.mul_assoc]
  refine ⟨cval_codeOf F.f e q hwin, ?_, ?_, Nat.min_le_right _ _, fun h => Nat.min_eq_left h⟩
  · rw [hre]; exact hnear
  · intro hd; rw [hre]; exact hexact hd

/-- E4M3FN specialization: the saturating single-RNE decode never emits `0x7F` (NaN). -/
theorem single_rne_e4m3fn_saturating_exact (qb a : Nat) :
    satCode e4m3fn qb a ≤ 0x7E ∧ satCode e4m3fn qb a ≠ 0x7F ∧
    cval 3 (rawCode e4m3fn qb a) = (rneGrid 3 (a * 2^9) (2^qb)).1 * 2^(rneGrid 3 (a * 2^9) (2^qb)).2 := by
  obtain ⟨hv, -, -, hs, -⟩ := single_rne_saturating_exact e4m3fn qb a
  exact ⟨hs, by have : satCode e4m3fn qb a ≤ 126 := hs; omega, hv⟩

/-- E5M2 and FP16 specializations: never the Inf/NaN codes (`≥ 0x7C`, `≥ 0x7C00`). -/
theorem single_rne_e5m2_fp16_saturating (qb a : Nat) :
    satCode e5m2 qb a < 0x7C ∧ satCode fp16 qb a < 0x7C00 := by
  have h1 := (single_rne_saturating_exact e5m2 qb a).2.2.2.1
  have h2 := (single_rne_saturating_exact fp16 qb a).2.2.2.1
  exact ⟨by have : satCode e5m2 qb a ≤ 123 := h1; omega,
         by have : satCode fp16 qb a ≤ 31743 := h2; omega⟩

/-- Sign symmetry of the signed decode (`-z` and `z` share the magnitude code). -/
theorem decodeZ_neg (F : Fmt) (qb : Nat) (z : Int) : (decodeZ F qb (-z)).2 = (decodeZ F qb z).2 := by
  simp [decodeZ, Int.natAbs_neg]

/-- The float64 path is exact below `2^53`: the int64 → float64 conversion does nothing there. -/
theorem f64_convert_exact_below_2_53 (a : Nat) (h : a < 2^53) : rneP 53 a = a := by
  have hs : a.log2 + 1 - 53 = 0 := by
    rcases Nat.eq_zero_or_pos a with h0 | hpos
    · subst h0; decide
    · have := (Nat.log2_lt (Nat.ne_of_gt hpos)).mpr h
      omega
  unfold rneP
  simp only [hs, Nat.pow_zero, Nat.div_one, Nat.mod_one, Nat.mul_one]
  have : ¬ (1 < 2 * 0 ∨ (1 = 2 * 0 ∧ a % 2 = 1)) := by omega
  simp only [this, ↓reduceIte]

/-- **`Upper == Lower` boundary of the float64 fallback.** Below `2^53` the float64 path equals the
single RNE for every format and every `qb` (upper), and `2^53` is sharp: already at
`19·2^49 - 1 < 2^54` E4M3FN double-rounds (lower, from `double_rounding_int64_to_f64_to_fp8_breaks_rne`). -/
theorem f64_path_boundary_2_53 :
    (∀ (F : Fmt) (qb a : Nat), a < 2^53 → f64PathCode F qb a = rawCode F qb a) ∧
    (∃ a, 2^53 ≤ a ∧ a < 2^54 ∧ f64PathCode e4m3fn 49 a ≠ rawCode e4m3fn 49 a) := by
  refine ⟨fun F qb a h => by unfold f64PathCode; rw [f64_convert_exact_below_2_53 a h], ?_⟩
  exact ⟨19*2^49 - 1, by decide, by decide, by decide⟩

/-- Fix-B witness 1 (E4M3FN, `qb = 12`): subnormal `5·2^-12 → 2^-9` (code 1), the double-rounding
point decodes to `18.0` (code 89, not 90), and an overflow `465.0` saturates to `448.0 = 0x7E`. -/
theorem single_rne_witness_e4m3fn :
    satCode e4m3fn 12 5 = 1 ∧ cval 3 1 = 1 ∧
    satCode e4m3fn 50 (19*2^50 - 1) = 89 ∧
    satCode e4m3fn 12 (465 * 2^12) = 0x7E ∧ cval 3 0x7E = 448 * 2^9 ∧
    satCode e4m3fn 12 (64 * 2^12) = 0x68 ∧ cval 3 0x68 = 64 * 2^9 := by decide

/-- Fix-B witness 2 (E5M2 / FP16): the double-rounding points decode once (`73`, `23553`),
the FP16 least subnormal `2^-24` and max finite `65504` are hit exactly, and overflow saturates. -/
theorem single_rne_witness_e5m2_fp16 :
    satCode e5m2 50 (11*2^50 - 1) = 73 ∧ satCode fp16 45 (2051*2^42 - 1) = 23553 ∧
    satCode fp16 24 1 = 1 ∧ satCode fp16 0 65504 = 0x7BFF ∧ cval 10 0x7BFF = 65504 * 2^24 ∧
    satCode fp16 0 65520 = 0x7BFF ∧ satCode e5m2 0 61440 = 0x7B := by decide

/-! ## Part 4 — Fix C: WGMMA 14-bit accumulation and the certified margin guard -/

/-- **Obstruction (`F3-B06`).** A 14-bit-significand accumulator (Hopper FP8 WGMMA internal
accumulation) under Split-K = 1 vs Split-K = 2 flips the argmax between two logits: the
sequential K loop swamps four unit products (`16384`), the split reduction keeps them (`16388`),
while the competitor sits at `16386`. Exact integer (FP32-promoted) accumulation gives `16388`. -/
theorem wgmma_14bit_splitk_argmax_flip :
    seqSum 14 [2^14, 1, 1, 1, 1] = 16384 ∧ tpSum 14 [[2^14], [1, 1, 1, 1]] = 16388 ∧
    seqSum 14 [2^14, 1, 1, 1, 1] < 16386 ∧ 16386 < tpSum 14 [[2^14], [1, 1, 1, 1]] ∧
    isum [2^14, 1, 1, 1, 1] = 16388 ∧ isum ([[2^14], [1, 1, 1, 1]].map isum) = 16388 := by decide

/-- **Fix C (`wgmma_margin_preserves_argmax`).** If the certified top-1 margin exceeds `2ε` and
every score drifts by at most `ε` (batch size, Split-K, WGMMA accumulation), the argmax over the
candidate set is unchanged. Scores are fixed-point integers (logit quanta). -/
theorem wgmma_margin_preserves_argmax (s s' : Nat → Int) (y : Nat) (idx : List Nat) (ε : Int)
    (hm : ∀ i ∈ idx, i ≠ y → s i + 2 * ε < s y)
    (hd : ∀ i, s i - ε ≤ s' i ∧ s' i ≤ s i + ε) :
    ∀ i ∈ idx, i ≠ y → s' i < s' y := by
  intro i hi hne
  have h1 := hm i hi hne
  have h2 := hd i
  have h3 := hd y
  omega

/-- **Wall (`Upper == Lower`).** At margin exactly `2ε` the guard is void: for every `ε ≥ 0` an
`ε`-bounded drift makes the runner-up tie the leader, so `2ε` is the exact threshold. -/
theorem wgmma_margin_threshold_sharp (ε : Int) (hε : 0 ≤ ε) :
    ∃ s s' : Nat → Int, s 1 + 2 * ε = s 0 ∧ (∀ i, s i - ε ≤ s' i ∧ s' i ≤ s i + ε) ∧
      ¬ (s' 1 < s' 0) := by
  refine ⟨fun i => if i = 0 then 2 * ε else 0, fun _ => ε, by simp, ?_, by simp⟩
  intro i
  by_cases h : i = 0 <;> simp [h] <;> omega

/-- Guarded route: SAFETY dominates; otherwise route to the top-1 only with a certified margin,
else escalate (`none` = deterministic Split-K = 1 fallback or fail-closed abstain). -/
def guardRoute (safety : Bool) (safetyId top : Nat) (margin ε : Int) : Option Nat :=
  if safety then some safetyId else if 2 * ε < margin then some top else none

theorem guard_safety_dominates (safetyId top : Nat) (margin ε : Int) :
    guardRoute true safetyId top margin ε = some safetyId := by simp [guardRoute]

theorem guard_routes_only_certified (safetyId top : Nat) (margin ε : Int) (r : Nat)
    (h : guardRoute false safetyId top margin ε = some r) : r = top ∧ 2 * ε < margin := by
  unfold guardRoute at h
  by_cases hc : 2 * ε < margin
  · simp [hc] at h; exact ⟨h.symm, hc⟩
  · simp [hc] at h

/-- Guard witness 1: the `F3-B06` flip case (margin `2`, measured drift `ε = 4`) is escalated,
never mis-routed; SAFETY still wins. -/
theorem wgmma_guard_witness_flip_escalated :
    guardRoute false 0 7 (16388 - 16386) 4 = none ∧ guardRoute true 0 7 (16388 - 16386) 4 = some 0 := by
  decide

/-- Guard witness 2: margin `9 > 2·4` with an adversarial `±4` drift keeps the argmax. -/
theorem wgmma_guard_witness_certified :
    guardRoute false 0 3 9 4 = some 3 ∧
    (∀ i ∈ [0, 1, 2, 4], (fun j => if j = 3 then (109 : Int) - 4 else if j = 0 then 100 + 4 else 50 + 4) i <
      (fun j => if j = 3 then (109 : Int) - 4 else if j = 0 then 100 + 4 else 50 + 4) 3) := by decide

end JubileeV9.M15

#print axioms JubileeV9.M15.rneDiv_near
#print axioms JubileeV9.M15.rneDiv_half_step_attained
#print axioms JubileeV9.M15.tp_local_rounding_breaks_parity
#print axioms JubileeV9.M15.fp32_blockk_tp_drift
#print axioms JubileeV9.M15.double_rounding_int64_to_f64_to_fp8_breaks_rne
#print axioms JubileeV9.M15.naive_e4m3fn_nan_overflow
#print axioms JubileeV9.M15.exactz_integer_domain_tp_invariant
#print axioms JubileeV9.M15.exactz_tp_witness_e4m3fn
#print axioms JubileeV9.M15.exactz_tp_witness_fp16_e5m2
#print axioms JubileeV9.M15.exactz_hot_cold_excision
#print axioms JubileeV9.M15.exactz_kfact_order_invariant
#print axioms JubileeV9.M15.tp_partials_int64_safe
#print axioms JubileeV9.M15.rneGrid_spec
#print axioms JubileeV9.M15.cval_codeOf
#print axioms JubileeV9.M15.single_rne_saturating_exact
#print axioms JubileeV9.M15.single_rne_e4m3fn_saturating_exact
#print axioms JubileeV9.M15.f64_path_boundary_2_53
#print axioms JubileeV9.M15.single_rne_witness_e4m3fn
#print axioms JubileeV9.M15.single_rne_witness_e5m2_fp16
#print axioms JubileeV9.M15.wgmma_14bit_splitk_argmax_flip
#print axioms JubileeV9.M15.wgmma_margin_preserves_argmax
#print axioms JubileeV9.M15.wgmma_margin_threshold_sharp
#print axioms JubileeV9.M15.guard_safety_dominates
#print axioms JubileeV9.M15.wgmma_guard_witness_certified
