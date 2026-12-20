/-!
# V6-M11 — Bitwise Skip-Not-Multiply Gated SGMV Exact-Zero (Wall 2, Stage-2 miner, Claude)

Blueprint: Stage-1 Claude scout `V6-C02`, miner slot `V6-C-W2-M05` ("Bitwise zero-drift on GPU
(skip-not-multiply)"). Stage-1 proved `zero_collateral_drift` (C02 W2-15), which is an equality of
real-valued readout functions, and Track-A A02 proved `no_drift` for the generic `commit` gate. Neither
of them speaks about BYTES. This module works one layer lower, at the IEEE-754 bit patterns that
`heterogeneous_sgmv_exact_z` (v5.2 P4) and `hf_wrapper._apply_maybe_sliced_delta` actually emit.

* Part I   — binary interchange formats (FP32, BF16) on raw bit patterns, `kind` classification and
             well-formedness (`Fmt.WF`: zero-encoding uniqueness, canonical qNaN, infinities).
* Part II  — `IEEEArith F`: exactly the IEEE 754-2019 clauses used here (§6.2 NaN propagation,
             §7.2 invalid `0 × ∞`, §6.3 sign of a zero product and of an exact zero sum under
             roundTiesToEven, and `x + (±0) = x` for nonzero finite or infinite `x`), plus a concrete
             special-lane model that proves the clause set is consistent (anti-vacuity).
* Part III — the exact-Z integer accumulator: `k!` order invariance, exact excision (Hot == Cold),
             and integer multiply-by-zero gating equal to skipping AT THE ACCUMULATOR.
* Part IV  — MAIN: the skip-gated readout is bit-identical to the base on every empty-segment row,
             for EVERY adapter bank, EVERY decoder and EVERY floating-point addition (NaN payloads,
             signalling NaNs and `-0.0` included). Batch non-interference (B = 1 == B = 16 byte
             parity), order invariance, the sharper zero-accumulator skip, Hot == Cold.
* Part V   — SHARP CONVERSE: for every IEEE arithmetic, a gated-off bank applied by multiply-by-zero
             reproduces the base bytes IFF every gated-off value is finite-or-zero AND the base is not
             `-0.0` facing a positively signed value (`mulBank_iff`). Countermodels: `0·NaN`, `0·∞`
             and `(-0.0) + (+0.0) = +0.0`. Production bridge: adding the decoded exact-zero delta to an
             inactive row (the current `h_out + delta_t`) breaks byte parity exactly on `-0.0`.
* Part VI  — concrete non-degenerate FP32 / BF16 witnesses, then `#print axioms`.

Pure `Init`: no Mathlib. Zero `sorry`, zero `admit`, zero custom `axiom`, zero `native_decide`,
zero `implemented_by`.
-/

set_option autoImplicit false

namespace JubileeV6.M11

/-! ## Part I — IEEE-754 binary interchange formats on raw bit patterns -/

/-- IEEE-754 class of a bit pattern (finite `fin` means finite and nonzero). The Bool is the sign. -/
inductive Kind where
  | nan : Kind
  | inf : Bool → Kind
  | zero : Bool → Kind
  | fin : Bool → Kind
  deriving DecidableEq, Repr

/-- Finite or zero (the operands for which `0 × d` is an exact zero). -/
def Kind.finz : Kind → Bool
  | .zero _ => true
  | .fin _ => true
  | _ => false

/-- Sign bit of a non-NaN class (NaN reports `false`; it is never consulted for NaN). -/
def Kind.neg : Kind → Bool
  | .nan => false
  | .inf s => s
  | .zero s => s
  | .fin s => s

/-- `true` exactly on `-0.0`. -/
def Kind.negZero : Kind → Bool
  | .zero s => s
  | _ => false

/-- A binary interchange format, by the weights of its fields: `signP = 2^(e+m)` is the sign-bit
weight, `mantP = 2^m` the exponent-field weight, `expCnt = 2^e` the number of exponent codes. -/
structure Fmt where
  signP : Nat
  mantP : Nat
  expCnt : Nat
  deriving Repr

/-- IEEE-754 binary32 (`torch.float32`): `e = 8`, `m = 23`. -/
def fp32 : Fmt := ⟨2147483648, 8388608, 256⟩

/-- bfloat16 (`torch.bfloat16`): `e = 8`, `m = 7`. -/
def bf16 : Fmt := ⟨32768, 128, 256⟩

namespace Fmt

/-- Sign bit. -/
def sgn (F : Fmt) (x : Nat) : Bool := x / F.signP % 2 == 1
/-- Biased exponent field. -/
def ex (F : Fmt) (x : Nat) : Nat := x / F.mantP % F.expCnt
/-- Trailing significand field. -/
def man (F : Fmt) (x : Nat) : Nat := x % F.mantP
/-- A pattern that fits in the format's width. -/
def Valid (F : Fmt) (x : Nat) : Prop := x < 2 * F.signP

/-- IEEE-754 §3.4 classification of a bit pattern. -/
def kind (F : Fmt) (x : Nat) : Kind :=
  if F.ex x = F.expCnt - 1 then (if F.man x = 0 then .inf (F.sgn x) else .nan)
  else if F.ex x = 0 ∧ F.man x = 0 then .zero (F.sgn x) else .fin (F.sgn x)

/-- `+0.0` (`s = false`) and `-0.0` (`s = true`). -/
def zeroBits (F : Fmt) (s : Bool) : Nat := if s then F.signP else 0
/-- The canonical quiet NaN (`0x7FC00000` in FP32, `0x7FC0` in BF16). -/
def qnan (F : Fmt) : Nat := (F.expCnt - 1) * F.mantP + F.mantP / 2
/-- `±∞`. -/
def infBits (F : Fmt) (s : Bool) : Nat := (if s then F.signP else 0) + (F.expCnt - 1) * F.mantP

/-- Well-formedness facts of a concrete format: encodings of the special values, and the uniqueness
of each signed zero's encoding (binary formats have no zero cohorts). -/
structure WF (F : Fmt) : Prop where
  two_le : 2 ≤ F.expCnt
  zero_kind : ∀ s, F.kind (F.zeroBits s) = .zero s
  nan_kind : F.kind F.qnan = .nan
  inf_kind : ∀ s, F.kind (F.infBits s) = .inf s
  zero_valid : ∀ s, F.Valid (F.zeroBits s)
  zero_unique : ∀ x s, F.Valid x → F.kind x = .zero s → x = F.zeroBits s

end Fmt

/-- **Lemma I-1.** A pattern classified `±0` has zero exponent and significand fields, and the class
sign is its sign bit. -/
theorem kind_zero_fields {F : Fmt} {x : Nat} {s : Bool} (h : F.kind x = .zero s) :
    F.ex x = 0 ∧ F.man x = 0 ∧ F.sgn x = s := by
  unfold Fmt.kind at h
  by_cases h1 : F.ex x = F.expCnt - 1
  · rw [ite_eq_left_of_eq_true _ _ (eq_true h1)] at h
    by_cases h2 : F.man x = 0
    · rw [ite_eq_left_of_eq_true _ _ (eq_true h2)] at h
      cases h
    · rw [ite_eq_right_of_eq_false _ _ (eq_false h2)] at h
      cases h
  · rw [ite_eq_right_of_eq_false _ _ (eq_false h1)] at h
    by_cases h3 : F.ex x = 0 ∧ F.man x = 0
    · rw [ite_eq_left_of_eq_true _ _ (eq_true h3)] at h
      injection h with h4
      exact ⟨h3.1, h3.2, h4⟩
    · rw [ite_eq_right_of_eq_false _ _ (eq_false h3)] at h
      cases h

/-- **Lemma I-2.** Different classes force different bytes. -/
theorem bits_ne_of_kind_ne {F : Fmt} {x y : Nat} (h : F.kind x ≠ F.kind y) : x ≠ y :=
  fun e => h (congrArg F.kind e)

/-- **Theorem I-3.** FP32 is well formed. -/
theorem fp32_wf : fp32.WF where
  two_le := by decide
  zero_kind := by intro s; cases s <;> decide
  nan_kind := by decide
  inf_kind := by intro s; cases s <;> decide
  zero_valid := by intro s; cases s <;> (unfold Fmt.Valid; decide)
  zero_unique := by
    intro x s hv hk
    obtain ⟨he, hm, hs⟩ := kind_zero_fields hk
    simp only [Fmt.ex, Fmt.man, Fmt.sgn, Fmt.Valid, Fmt.zeroBits, fp32] at he hm hs hv ⊢
    cases s
    · simp at hs ⊢
      omega
    · simp at hs ⊢
      omega

/-- **Theorem I-4.** BF16 is well formed. -/
theorem bf16_wf : bf16.WF where
  two_le := by decide
  zero_kind := by intro s; cases s <;> decide
  nan_kind := by decide
  inf_kind := by intro s; cases s <;> decide
  zero_valid := by intro s; cases s <;> (unfold Fmt.Valid; decide)
  zero_unique := by
    intro x s hv hk
    obtain ⟨he, hm, hs⟩ := kind_zero_fields hk
    simp only [Fmt.ex, Fmt.man, Fmt.sgn, Fmt.Valid, Fmt.zeroBits, bf16] at he hm hs hv ⊢
    cases s
    · simp at hs ⊢
      omega
    · simp at hs ⊢
      omega

/-- **Lemma I-5.** `+0.0` and `-0.0` are different bytes (they compare equal as reals). -/
theorem zeroBits_ne {F : Fmt} (hF : F.WF) : F.zeroBits false ≠ F.zeroBits true := by
  apply bits_ne_of_kind_ne
  rw [hF.zero_kind, hF.zero_kind]
  intro h
  cases h

/-! ## Part II — the IEEE-754 clauses used, and a consistency model -/

/-- Any floating-point addition and multiplication on the format's bit patterns that obeys these
IEEE 754-2019 clauses. Nothing is assumed about finite-by-finite rounding. -/
structure IEEEArith (F : Fmt) where
  add : Nat → Nat → Nat
  mul : Nat → Nat → Nat
  /-- §6.2: an operation with a NaN operand delivers a NaN. -/
  add_nan_left : ∀ x y, F.kind x = .nan → F.kind (add x y) = .nan
  add_nan_right : ∀ x y, F.kind y = .nan → F.kind (add x y) = .nan
  mul_nan_right : ∀ x y, F.kind y = .nan → F.kind (mul x y) = .nan
  /-- §7.2(b): `0 × ∞` is invalid and delivers a NaN. -/
  mul_zero_inf : ∀ x y s t, F.kind x = .zero s → F.kind y = .inf t → F.kind (mul x y) = .nan
  /-- §6.3: a zero times a zero or a finite number is the zero whose sign is the XOR of the signs. -/
  mul_zero_zero : ∀ x y s t, F.kind x = .zero s → F.kind y = .zero t → mul x y = F.zeroBits (s != t)
  mul_zero_fin : ∀ x y s t, F.kind x = .zero s → F.kind y = .fin t → mul x y = F.zeroBits (s != t)
  /-- Exact results are delivered exactly: `x + (±0) = x` for nonzero finite or infinite `x`
  (binary formats encode each such value uniquely). -/
  add_fin_zero : ∀ x y s t, F.Valid x → F.kind x = .fin s → F.kind y = .zero t → add x y = x
  add_inf_zero : ∀ x y s t, F.Valid x → F.kind x = .inf s → F.kind y = .zero t → add x y = x
  /-- §6.3 under roundTiesToEven: `(+0)+(+0) = +0`, `(-0)+(-0) = -0`, `(+0)+(-0) = (-0)+(+0) = +0`. -/
  add_zero_zero : ∀ x y s t, F.kind x = .zero s → F.kind y = .zero t → add x y = F.zeroBits (s && t)

/-- Special-lane addition: IEEE-exact on every lane involving a NaN, an infinity or a zero. The
finite+finite lane is outside the clause set and returns its left operand. It is only a consistency
witness and is never used as a rounding model. -/
def slAdd (F : Fmt) (x y : Nat) : Nat :=
  match F.kind x, F.kind y with
  | .nan, _ => F.qnan
  | _, .nan => F.qnan
  | .zero s, .zero t => F.zeroBits (s && t)
  | .zero _, _ => y
  | _, .zero _ => x
  | .inf s, .inf t => if s = t then x else F.qnan
  | .inf _, _ => x
  | _, .inf _ => y
  | _, _ => x

/-- Special-lane multiplication (same scope as `slAdd`). -/
def slMul (F : Fmt) (x y : Nat) : Nat :=
  match F.kind x, F.kind y with
  | .nan, _ => F.qnan
  | _, .nan => F.qnan
  | .zero _, .inf _ => F.qnan
  | .inf _, .zero _ => F.qnan
  | .zero s, .zero t => F.zeroBits (s != t)
  | .zero s, .fin t => F.zeroBits (s != t)
  | .fin s, .zero t => F.zeroBits (s != t)
  | .inf s, .inf t => F.infBits (s != t)
  | .inf s, .fin t => F.infBits (s != t)
  | .fin s, .inf t => F.infBits (s != t)
  | .fin _, .fin _ => x

theorem slAdd_nan_left {F : Fmt} (hq : F.kind F.qnan = .nan) (x y : Nat) (h : F.kind x = .nan) :
    F.kind (slAdd F x y) = .nan := by
  unfold slAdd
  rw [h]
  cases F.kind y <;> exact hq

theorem slAdd_nan_right {F : Fmt} (hq : F.kind F.qnan = .nan) (x y : Nat) (h : F.kind y = .nan) :
    F.kind (slAdd F x y) = .nan := by
  unfold slAdd
  rw [h]
  cases F.kind x <;> exact hq

theorem slMul_nan_right {F : Fmt} (hq : F.kind F.qnan = .nan) (x y : Nat) (h : F.kind y = .nan) :
    F.kind (slMul F x y) = .nan := by
  unfold slMul
  rw [h]
  cases F.kind x <;> exact hq

theorem slMul_zero_inf {F : Fmt} (hq : F.kind F.qnan = .nan) (x y : Nat) (s t : Bool)
    (hx : F.kind x = .zero s) (hy : F.kind y = .inf t) : F.kind (slMul F x y) = .nan := by
  unfold slMul
  rw [hx, hy]
  exact hq

theorem slMul_zero_zero {F : Fmt} (x y : Nat) (s t : Bool)
    (hx : F.kind x = .zero s) (hy : F.kind y = .zero t) : slMul F x y = F.zeroBits (s != t) := by
  unfold slMul
  rw [hx, hy]

theorem slMul_zero_fin {F : Fmt} (x y : Nat) (s t : Bool)
    (hx : F.kind x = .zero s) (hy : F.kind y = .fin t) : slMul F x y = F.zeroBits (s != t) := by
  unfold slMul
  rw [hx, hy]

theorem slAdd_fin_zero {F : Fmt} (x y : Nat) (s t : Bool)
    (hx : F.kind x = .fin s) (hy : F.kind y = .zero t) : slAdd F x y = x := by
  unfold slAdd
  rw [hx, hy]

theorem slAdd_inf_zero {F : Fmt} (x y : Nat) (s t : Bool)
    (hx : F.kind x = .inf s) (hy : F.kind y = .zero t) : slAdd F x y = x := by
  unfold slAdd
  rw [hx, hy]

theorem slAdd_zero_zero {F : Fmt} (x y : Nat) (s t : Bool)
    (hx : F.kind x = .zero s) (hy : F.kind y = .zero t) : slAdd F x y = F.zeroBits (s && t) := by
  unfold slAdd
  rw [hx, hy]

/-- **Theorem II-1 (consistency).** The clause set is satisfiable on every format with a canonical
quiet NaN, so no theorem quantified over `IEEEArith F` is vacuous. -/
def specialLane (F : Fmt) (hq : F.kind F.qnan = .nan) : IEEEArith F where
  add := slAdd F
  mul := slMul F
  add_nan_left := slAdd_nan_left hq
  add_nan_right := slAdd_nan_right hq
  mul_nan_right := slMul_nan_right hq
  mul_zero_inf := slMul_zero_inf hq
  mul_zero_zero := slMul_zero_zero
  mul_zero_fin := slMul_zero_fin
  add_fin_zero := fun x y s t _ hx hy => slAdd_fin_zero x y s t hx hy
  add_inf_zero := fun x y s t _ hx hy => slAdd_inf_zero x y s t hx hy
  add_zero_zero := slAdd_zero_zero

/-- Exact-Z decoder (`decode_exact_z_bits_np`): the only clause used is that the exact integer zero
decodes to `+0.0` (the engine's `is_zero` lane writes bits `0`). -/
structure Decoder (F : Fmt) where
  dec : Int → Nat
  dec_zero : dec 0 = F.zeroBits false

/-! ## Part III — the exact-Z integer accumulator -/

/-- Exact integer sum (the int64 exact-Z accumulator, without overflow; overflow is REJECT_ABSTAIN
upstream). -/
def isum : List Int → Int
  | [] => 0
  | x :: t => x + isum t

/-- An adapter bank: adapter id ↦ output coordinate ↦ exact-Z quanta `round(Δ · 2^q)`. -/
abbrev Bank := Nat → Nat → Int

/-- Segment accumulator of one row: the exact sum over the row's adapter segment. -/
def acc (W : Bank) (seg : List Nat) (j : Nat) : Int := isum (seg.map fun k => W k j)

theorem acc_nil (W : Bank) (j : Nat) : acc W [] j = 0 := rfl

/-- **Theorem III-1 (`k!` order invariance of the exact sum).** -/
theorem isum_perm {l l' : List Int} (h : l.Perm l') : isum l = isum l' := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [isum, ih]
  | swap => simp only [isum]; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- **Theorem III-2.** The segment accumulator is invariant under every one of the `k!` enrollment
orders of the segment. -/
theorem acc_perm (W : Bank) {seg seg' : List Nat} (h : seg.Perm seg') (j : Nat) :
    acc W seg j = acc W seg' j :=
  isum_perm (h.map _)

/-- **Theorem III-3 (exact excision).** -/
theorem isum_map_erase (f : Nat → Int) : ∀ (l : List Nat) (k : Nat), k ∈ l →
    isum ((l.erase k).map f) = isum (l.map f) - f k
  | [], k, h => by simp at h
  | a :: t, k, h => by
    by_cases hak : a = k
    · subst hak
      simp only [List.erase_cons_head, List.map, isum]
      omega
    · have hk : k ∈ t := by
        rcases List.mem_cons.mp h with h1 | h1
        · exact absurd h1.symm hak
        · exact h1
      have ih := isum_map_erase f t k hk
      have e : (a :: t).erase k = a :: t.erase k := by simp [hak]
      rw [e]
      simp only [List.map, isum]
      omega

/-- **Theorem III-4 (Hot == Cold at the accumulator).** Subtracting one adapter's quanta from the hot
accumulator equals recomputing the cold accumulator without it, exactly. -/
theorem acc_erase (W : Bank) {seg : List Nat} {k : Nat} (h : k ∈ seg) (j : Nat) :
    acc W (seg.erase k) j = acc W seg j - W k j :=
  isum_map_erase (fun k => W k j) seg k h

/-- **Theorem III-5 (integer multiply-by-zero gating == skipping, at the accumulator).** In the
exact-Z integer domain `0 · w = 0` exactly: there is no NaN and no `-0`. -/
theorem acc_gate_int (W : Bank) (g : Nat → Bool) (j : Nat) : ∀ seg : List Nat,
    isum (seg.map fun k => (if g k then 1 else 0) * W k j) = acc W (seg.filter g) j
  | [] => rfl
  | a :: t => by
    have ih := acc_gate_int W g j t
    show (if g a = true then (1 : Int) else 0) * W a j +
        isum (t.map fun k => (if g k = true then (1 : Int) else 0) * W k j) =
        acc W ((a :: t).filter g) j
    cases hg : g a
    · have e1 : (a :: t).filter g = t.filter g := by simp [hg]
      rw [e1, ih]
      simp
    · have e1 : (a :: t).filter g = a :: t.filter g := by simp [hg]
      rw [e1, ih]
      show (1 : Int) * W a j + acc W (t.filter g) j = acc W (a :: t.filter g) j
      rw [Int.one_mul]
      rfl

/-- The constant-`false` gate keeps nothing. -/
theorem filter_false_nil : ∀ seg : List Nat, seg.filter (fun _ => false) = []
  | [] => rfl
  | _ :: t => filter_false_nil t

/-- **Corollary III-6.** A fully gated-off bank (all gates `0`) has an exactly zero accumulator. -/
theorem acc_all_gated_off (W : Bank) (j : Nat) (seg : List Nat) :
    isum (seg.map fun k => (if (fun _ => false) k then 1 else 0) * W k j) = 0 := by
  rw [acc_gate_int W (fun _ => false) j seg, filter_false_nil]
  rfl

/-! ## Part IV — MAIN: skip-gated exact-Z SGMV is bit-identical on every empty segment -/

/-- Skip-gated readout of one row. An empty segment is SKIPPED: the base bytes are returned and
nothing is read, multiplied or added. Otherwise the decoded exact-Z delta is added. The addition
`add` and the decoder `dec` are ARBITRARY here. -/
def skipRow (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank) (seg : List Nat)
    (b : Nat → Nat) : Nat → Nat :=
  cond seg.isEmpty b (fun j => add (b j) (dec (acc W seg j)))

/-- Batched skip-gated SGMV: row `r` activates its own segment `segs r`. -/
def batchSkip (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank) (segs : Nat → List Nat)
    (base : Nat → Nat → Nat) (r : Nat) : Nat → Nat :=
  skipRow add dec W (segs r) (base r)

/-- **THEOREM M11-1 (skip ⇒ bit-identical readout, every adapter bank).** For every floating-point
addition, every decoder and every adapter bank, an empty segment returns the base bytes exactly.
That covers NaN payloads, signalling NaNs, `±∞` and `-0.0` in the base, and NaN- or ∞-poisoned
adapters, which a skipped segment never reads. -/
theorem skip_readout_bit_identical (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank)
    (b : Nat → Nat) : skipRow add dec W [] b = b := rfl

/-- **THEOREM M11-2 (batched zero drift).** In a heterogeneous batch, every empty-segment row
reproduces its base bytes, whatever the bank and whatever the other rows activate. -/
theorem batch_skip_zero_drift (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank)
    (segs : Nat → List Nat) (base : Nat → Nat → Nat) (r : Nat) (h : segs r = []) :
    batchSkip add dec W segs base r = base r := by
  unfold batchSkip
  rw [h]
  rfl

/-- **THEOREM M11-3 (B = 1 == B = 16 byte parity, active AND inactive rows).** Row `r`'s bytes depend
only on its own segment and base row. -/
theorem batch_row_parity (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank)
    (segs segs' : Nat → List Nat) (base base' : Nat → Nat → Nat) (r : Nat)
    (h1 : segs r = segs' r) (h2 : base r = base' r) :
    batchSkip add dec W segs base r = batchSkip add dec W segs' base' r := by
  unfold batchSkip
  rw [h1, h2]

theorem isEmpty_perm {l l' : List Nat} (h : l.Perm l') : l.isEmpty = l'.isEmpty := by
  have hl := h.length_eq
  cases l <;> cases l' <;> simp_all

/-- **THEOREM M11-4 (`k!` order invariance of the readout bytes).** -/
theorem skip_order_invariant (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank)
    {seg seg' : List Nat} (h : seg.Perm seg') (b : Nat → Nat) :
    skipRow add dec W seg b = skipRow add dec W seg' b := by
  unfold skipRow
  rw [isEmpty_perm h]
  have e : (fun j => add (b j) (dec (acc W seg j))) = (fun j => add (b j) (dec (acc W seg' j))) := by
    funext j
    rw [acc_perm W h j]
  rw [e]

/-- Zero-accumulator skip: write the base bytes whenever the exact accumulator is `0`. -/
def zskip (add : Nat → Nat → Nat) (dec : Int → Nat) (b : Nat) (a : Int) : Nat :=
  if a = 0 then b else add b (dec a)

def zskipRow (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank) (seg : List Nat)
    (b : Nat → Nat) : Nat → Nat :=
  fun j => zskip add dec (b j) (acc W seg j)

/-- **THEOREM M11-5 (sharper generalization: zero-accumulator skip).** Whenever the exact-Z
accumulator is exactly `0` (empty segment, cancelling adapters, or an integer-gated-off bank), the
readout bytes equal the base bytes, for every addition and decoder. -/
theorem zskip_zero_drift (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank) (seg : List Nat)
    (b : Nat → Nat) (j : Nat) (h : acc W seg j = 0) : zskipRow add dec W seg b j = b j := by
  simp [zskipRow, zskip, h]

/-- **Corollary M11-5a.** The zero-accumulator skip contains the empty-segment skip. -/
theorem zskip_empty (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank) (b : Nat → Nat) :
    zskipRow add dec W [] b = b := by
  funext j
  exact zskip_zero_drift add dec W [] b j (acc_nil W j)

/-- **Corollary M11-5b.** Zero-accumulator skip agrees with the empty-segment skip on every segment. -/
theorem zskip_agrees_skip_nonzero (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank)
    (seg : List Nat) (b : Nat → Nat) (j : Nat) (h : acc W seg j ≠ 0) :
    zskipRow add dec W seg b j = skipRow add dec W seg b j := by
  cases seg with
  | nil => exact absurd (acc_nil W j) h
  | cons a t => simp [zskipRow, zskip, skipRow, h]

/-- **THEOREM M11-6 (Hot == Cold, bitwise).** Excising adapter `k` from the hot accumulator and
recomputing the readout from scratch without `k` give identical bytes (DelSHA = 0). -/
theorem hot_eq_cold (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank) {seg : List Nat}
    {k : Nat} (h : k ∈ seg) (b : Nat → Nat) (j : Nat) :
    zskip add dec (b j) (acc W seg j - W k j) = zskipRow add dec W (seg.erase k) b j := by
  simp only [zskipRow]
  rw [acc_erase W h j]

/-- **Corollary M11-6a.** Excising the last adapter of a segment restores the base bytes exactly. -/
theorem hot_singleton_identity (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank) (k : Nat)
    (b : Nat) (j : Nat) : zskip add dec b (acc W [k] j - W k j) = b := by
  have e : acc W [k] j - W k j = 0 := by
    simp only [acc, List.map, isum]
    omega
  simp [zskip, e]

/-- The production fix of the residual add: add the decoded delta only on active rows. -/
def fixedEngineRow (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank) (anyActive : Bool)
    (seg : List Nat) (b : Nat → Nat) : Nat → Nat :=
  cond (anyActive && !seg.isEmpty) (fun j => add (b j) (dec (acc W seg j))) b

/-- **THEOREM M11-7 (production bridge: the masked residual add IS the skip gate).** -/
theorem fixed_engine_eq_skip (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank)
    (seg : List Nat) (b : Nat → Nat) :
    fixedEngineRow add dec W true seg b = skipRow add dec W seg b := by
  cases seg <;> rfl

/-- **Corollary M11-7a.** With the fix, an inactive row is byte-identical whether or not any other
row of the batch is active (B = 1 == B = 16 parity restored). -/
theorem fixed_engine_parity (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank) (any : Bool)
    (b : Nat → Nat) : fixedEngineRow add dec W any [] b = b := by
  cases any <;> rfl

/-! ## Part V — SHARP CONVERSE: multiply-by-zero gating is NOT bit-identical -/

section IEEE

variable {F : Fmt}

/-- The current engine composition (`hf_wrapper._apply_maybe_sliced_delta`): once ANY row of the
batch is active, `h_new = h_out + delta_t` adds the decoded delta to EVERY row; with no active row the
SGMV returns `None` and the base is returned untouched (the B = 1 inactive path). -/
def engineRow (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Bank) (anyActive : Bool)
    (seg : List Nat) (b : Nat → Nat) : Nat → Nat :=
  cond anyActive (fun j => add (b j) (dec (acc W seg j))) b

/-- Multiply-by-zero gating of a fully gated-off bank of float deltas `L` (the bits each gated-off
adapter would contribute), accumulated into the base in order: `a ← a + (+0)·d`. -/
def mulBank (A : IEEEArith F) (L : List Nat) (b : Nat) : Nat :=
  L.foldl (fun a d => A.add a (A.mul (F.zeroBits false) d)) b

/-- Every gated-off value is finite or zero. -/
def allFinz (F : Fmt) (L : List Nat) : Bool := L.all fun d => (F.kind d).finz
/-- Some gated-off value carries a positive sign. -/
def anyPos (F : Fmt) (L : List Nat) : Bool := L.any fun d => !(F.kind d).neg
/-- The exact safety predicate for multiply-by-zero gating. -/
def mulBankSafe (F : Fmt) (b : Nat) (L : List Nat) : Bool :=
  allFinz F L && !((F.kind b).negZero && anyPos F L)

/-- **Lemma V-1 (`x + (+0)` on a non-NaN base).** Bit-identical iff the base is not `-0.0`. -/
theorem addzero_identity_iff (hF : F.WF) (A : IEEEArith F) (b : Nat) (hv : F.Valid b)
    (hn : F.kind b ≠ .nan) : A.add b (F.zeroBits false) = b ↔ (F.kind b).negZero = false := by
  cases hkb : F.kind b with
  | nan => exact absurd hkb hn
  | inf s =>
    rw [A.add_inf_zero b _ s false hv hkb (hF.zero_kind false)]
    simp [Kind.negZero]
  | fin s =>
    rw [A.add_fin_zero b _ s false hv hkb (hF.zero_kind false)]
    simp [Kind.negZero]
  | zero s =>
    have hb := hF.zero_unique b s hv hkb
    subst hb
    rw [A.add_zero_zero _ _ s false hkb (hF.zero_kind false)]
    cases s
    · simp [Kind.negZero]
    · simp only [Kind.negZero]
      constructor
      · intro h
        exact absurd h (zeroBits_ne hF)
      · intro h
        cases h

/-- **Lemma V-2 (NaN is absorbing along the bank).** -/
theorem mulBank_nan (A : IEEEArith F) : ∀ (L : List Nat) (b : Nat),
    F.kind b = .nan → F.kind (mulBank A L b) = .nan
  | [], _, h => h
  | _ :: L, _, h => mulBank_nan A L _ (A.add_nan_left _ _ h)

/-- **Lemma V-3 (a NaN or ∞ gated-off value poisons the readout).** `0·NaN = NaN`, `0·∞ = NaN`. -/
theorem mulgate_poison (hF : F.WF) (A : IEEEArith F) (b d : Nat) (hd : (F.kind d).finz = false) :
    F.kind (A.add b (A.mul (F.zeroBits false) d)) = .nan := by
  cases hk : F.kind d with
  | nan => exact A.add_nan_right _ _ (A.mul_nan_right _ _ hk)
  | inf t => exact A.add_nan_right _ _ (A.mul_zero_inf _ _ false t (hF.zero_kind false) hk)
  | zero t => rw [hk] at hd; cases hd
  | fin t => rw [hk] at hd; cases hd

/-- **Lemma V-4.** Starting from `+0.0`, a multiply-by-zero bank stays `+0.0` or becomes NaN; it can
never come back to `-0.0`. -/
theorem mulBank_posZero (hF : F.WF) (A : IEEEArith F) : ∀ L : List Nat,
    mulBank A L (F.zeroBits false) = F.zeroBits false ∨
      F.kind (mulBank A L (F.zeroBits false)) = .nan
  | [] => Or.inl rfl
  | d :: L => by
    show mulBank A L (A.add (F.zeroBits false) (A.mul (F.zeroBits false) d)) = F.zeroBits false ∨
      F.kind (mulBank A L (A.add (F.zeroBits false) (A.mul (F.zeroBits false) d))) = .nan
    cases hd : F.kind d with
    | nan => exact Or.inr (mulBank_nan A L _ (A.add_nan_right _ _ (A.mul_nan_right _ _ hd)))
    | inf t =>
      exact Or.inr (mulBank_nan A L _
        (A.add_nan_right _ _ (A.mul_zero_inf _ _ false t (hF.zero_kind false) hd)))
    | zero t =>
      rw [A.mul_zero_zero _ _ false t (hF.zero_kind false) hd,
        A.add_zero_zero _ _ false (false != t) (hF.zero_kind false) (hF.zero_kind _)]
      exact mulBank_posZero hF A L
    | fin t =>
      rw [A.mul_zero_fin _ _ false t (hF.zero_kind false) hd,
        A.add_zero_zero _ _ false (false != t) (hF.zero_kind false) (hF.zero_kind _)]
      exact mulBank_posZero hF A L

/-- Inductive step of `mulBank_iff` for a finite-or-zero gated-off value with sign `t`. -/
theorem mulBank_finz_step (hF : F.WF) (A : IEEEArith F) (L : List Nat)
    (ih : ∀ b, F.Valid b → F.kind b ≠ .nan → (mulBank A L b = b ↔ mulBankSafe F b L = true))
    (b : Nat) (hv : F.Valid b) (hn : F.kind b ≠ .nan) (d : Nat) (t : Bool)
    (hm : A.mul (F.zeroBits false) d = F.zeroBits t) (hfz : (F.kind d).finz = true)
    (hneg : (F.kind d).neg = t) :
    mulBank A L (A.add b (A.mul (F.zeroBits false) d)) = b ↔ mulBankSafe F b (d :: L) = true := by
  have hsafe : mulBankSafe F b (d :: L) =
      (allFinz F L && !((F.kind b).negZero && (!t || anyPos F L))) := by
    simp [mulBankSafe, allFinz, anyPos, hfz, hneg]
  rw [hm, hsafe]
  cases hkb : F.kind b with
  | nan => exact absurd hkb hn
  | inf s =>
    rw [A.add_inf_zero b _ s t hv hkb (hF.zero_kind t), ih b hv hn]
    simp [mulBankSafe, hkb, Kind.negZero]
  | fin s =>
    rw [A.add_fin_zero b _ s t hv hkb (hF.zero_kind t), ih b hv hn]
    simp [mulBankSafe, hkb, Kind.negZero]
  | zero s =>
    have hb := hF.zero_unique b s hv hkb
    subst hb
    rw [A.add_zero_zero _ _ s t hkb (hF.zero_kind t)]
    cases s <;> cases t
    · show mulBank A L (F.zeroBits false) = F.zeroBits false ↔ _
      rw [ih _ hv hn]
      simp [mulBankSafe, hkb, Kind.negZero]
    · show mulBank A L (F.zeroBits false) = F.zeroBits false ↔ _
      rw [ih _ hv hn]
      simp [mulBankSafe, hkb, Kind.negZero]
    · show mulBank A L (F.zeroBits false) = F.zeroBits true ↔ _
      constructor
      · intro h
        exfalso
        rcases mulBank_posZero hF A L with h1 | h1
        · rw [h] at h1
          exact zeroBits_ne hF h1.symm
        · rw [h, hF.zero_kind] at h1
          cases h1
      · intro h
        simp [Kind.negZero] at h
    · show mulBank A L (F.zeroBits true) = F.zeroBits true ↔ _
      rw [ih _ hv hn]
      simp [mulBankSafe, hkb, Kind.negZero]

/-- **THEOREM M11-8 (SHARP CONVERSE: exact characterization of multiply-by-zero gating).** For every
IEEE arithmetic, every well-formed format, every non-NaN base and every gated-off bank `L`:
multiply-by-zero gating reproduces the base bytes IFF every gated-off value is finite or zero AND
the base is not `-0.0` while some gated-off value is positively signed. -/
theorem mulBank_iff (hF : F.WF) (A : IEEEArith F) : ∀ (L : List Nat) (b : Nat), F.Valid b →
    F.kind b ≠ .nan → (mulBank A L b = b ↔ mulBankSafe F b L = true) := by
  intro L
  induction L with
  | nil =>
    intro b _ _
    simp [mulBank, mulBankSafe, allFinz, anyPos]
  | cons d L ih =>
    intro b hv hn
    show mulBank A L (A.add b (A.mul (F.zeroBits false) d)) = b ↔ _
    cases hd : (F.kind d).finz
    · have hp := mulgate_poison hF A b d hd
      constructor
      · intro h
        have hk := mulBank_nan A L _ hp
        rw [h] at hk
        exact absurd hk hn
      · intro h
        simp [mulBankSafe, allFinz, hd] at h
    · cases hk : F.kind d with
      | nan => rw [hk] at hd; cases hd
      | inf t => rw [hk] at hd; cases hd
      | zero t =>
        have hm : A.mul (F.zeroBits false) d = F.zeroBits t := by
          rw [A.mul_zero_zero _ _ false t (hF.zero_kind false) hk]
          cases t <;> rfl
        exact mulBank_finz_step hF A L ih b hv hn d t hm hd (by rw [hk]; rfl)
      | fin t =>
        have hm : A.mul (F.zeroBits false) d = F.zeroBits t := by
          rw [A.mul_zero_fin _ _ false t (hF.zero_kind false) hk]
          cases t <;> rfl
        exact mulBank_finz_step hF A L ih b hv hn d t hm hd (by rw [hk]; rfl)

/-- **Corollary M11-8a (single gated-off adapter).** -/
theorem mulgate_single_iff (hF : F.WF) (A : IEEEArith F) (b d : Nat) (hv : F.Valid b)
    (hn : F.kind b ≠ .nan) :
    A.add b (A.mul (F.zeroBits false) d) = b ↔
      ((F.kind d).finz && !((F.kind b).negZero && !(F.kind d).neg)) = true := by
  have h := mulBank_iff hF A [d] b hv hn
  simp only [mulBank, List.foldl] at h
  rw [h]
  simp [mulBankSafe, allFinz, anyPos]

/-- **Countermodel M11-C1 (NaN, every IEEE arithmetic).** One gated-off adapter carrying a NaN
destroys a finite base under multiply-by-zero gating. Skipping it leaves the base intact
(`skip_readout_bit_identical`). -/
theorem mulgate_nan_countermodel (hF : F.WF) (A : IEEEArith F) (b : Nat) (hn : F.kind b ≠ .nan) :
    A.add b (A.mul (F.zeroBits false) F.qnan) ≠ b := by
  intro h
  have hk := mulgate_poison hF A b F.qnan (by rw [hF.nan_kind]; rfl)
  rw [h] at hk
  exact hn hk

/-- **Countermodel M11-C2 (`0 · ∞`, every IEEE arithmetic).** -/
theorem mulgate_inf_countermodel (hF : F.WF) (A : IEEEArith F) (b : Nat) (s : Bool)
    (hn : F.kind b ≠ .nan) : A.add b (A.mul (F.zeroBits false) (F.infBits s)) ≠ b := by
  intro h
  have hk := mulgate_poison hF A b (F.infBits s) (by rw [hF.inf_kind]; rfl)
  rw [h] at hk
  exact hn hk

/-- **Countermodel M11-C3 (`-0.0`, every IEEE arithmetic).** A `-0.0` base facing a positive
gated-off value (even a FINITE one) comes back as `+0.0`. -/
theorem mulgate_negzero_countermodel (hF : F.WF) (A : IEEEArith F) (d : Nat)
    (hd : (F.kind d).finz = true) (hp : (F.kind d).neg = false) :
    A.add (F.zeroBits true) (A.mul (F.zeroBits false) d) = F.zeroBits false := by
  cases hk : F.kind d with
  | nan => rw [hk] at hd; cases hd
  | inf t => rw [hk] at hd; cases hd
  | zero t =>
    rw [hk] at hp
    cases hp
    rw [A.mul_zero_zero _ _ false false (hF.zero_kind false) hk,
      A.add_zero_zero _ _ true (false != false) (hF.zero_kind true) (hF.zero_kind _)]
    rfl
  | fin t =>
    rw [hk] at hp
    cases hp
    rw [A.mul_zero_fin _ _ false false (hF.zero_kind false) hk,
      A.add_zero_zero _ _ true (false != false) (hF.zero_kind true) (hF.zero_kind _)]
    rfl

/-- **THEOREM M11-9 (skip, not multiply).** For every IEEE arithmetic on a well-formed format, the
skip gate is bit-identical for EVERY base and EVERY bank, while multiply-by-zero gating fails on a
NaN-carrying gated-off adapter for every non-NaN base. -/
theorem skip_not_multiply (hF : F.WF) (A : IEEEArith F) (dec : Int → Nat) :
    (∀ (W : Bank) (b : Nat → Nat), skipRow A.add dec W [] b = b) ∧
      (∀ b : Nat, F.kind b ≠ .nan → A.add b (A.mul (F.zeroBits false) F.qnan) ≠ b) :=
  ⟨fun W b => skip_readout_bit_identical A.add dec W b,
   fun b hn => mulgate_nan_countermodel hF A b hn⟩

/-- **THEOREM M11-10 (production countermodel: B = 1 ≠ B = 16 bytes in the current engine).** An
inactive row whose base holds `-0.0` is returned untouched when it runs alone (SGMV returns `None`).
Inside a batch with any active row, `h_out + delta_t` adds the decoded exact zero `+0.0` and the bytes
become `+0.0`. -/
theorem engine_parity_break (hF : F.WF) (A : IEEEArith F) (D : Decoder F) (W : Bank) :
    engineRow A.add D.dec W true [] (fun _ => F.zeroBits true) 0 ≠
      engineRow A.add D.dec W false [] (fun _ => F.zeroBits true) 0 := by
  show A.add (F.zeroBits true) (D.dec (acc W [] 0)) ≠ F.zeroBits true
  rw [acc_nil, D.dec_zero, A.add_zero_zero _ _ true false (hF.zero_kind true) (hF.zero_kind false)]
  exact zeroBits_ne hF

/-- **THEOREM M11-11 (exact scope of the engine defect).** On an inactive row inside an active
batch, the current engine reproduces a non-NaN base byte IFF that byte is not `-0.0`. So `-0.0` is
the ONLY non-NaN obstruction, and the masked add (`fixed_engine_parity`) removes it. -/
theorem engine_inactive_row_iff (hF : F.WF) (A : IEEEArith F) (D : Decoder F) (W : Bank)
    (b : Nat → Nat) (j : Nat) (hv : F.Valid (b j)) (hn : F.kind (b j) ≠ .nan) :
    engineRow A.add D.dec W true [] b j = b j ↔ (F.kind (b j)).negZero = false := by
  show A.add (b j) (D.dec (acc W [] j)) = b j ↔ _
  rw [acc_nil, D.dec_zero]
  exact addzero_identity_iff hF A (b j) hv hn

/-- **THEOREM M11-12 (Hot ≠ Cold without the skip).** Excising the only adapter of a segment and then
adding the (exactly zero) hot accumulator flips a `-0.0` base. The cold recompute skips and keeps it
(`hot_singleton_identity`). -/
theorem hot_addpath_flip (hF : F.WF) (A : IEEEArith F) (D : Decoder F) (W : Bank) (k j : Nat) :
    A.add (F.zeroBits true) (D.dec (acc W [k] j - W k j)) = F.zeroBits false ∧
      F.zeroBits false ≠ F.zeroBits true := by
  have e : acc W [k] j - W k j = 0 := by
    simp only [acc, List.map, isum]
    omega
  refine ⟨?_, zeroBits_ne hF⟩
  rw [e, D.dec_zero, A.add_zero_zero _ _ true false (hF.zero_kind true) (hF.zero_kind false)]
  rfl

end IEEE

/-! ## Part VI — concrete non-degenerate witnesses (FP32 and BF16) -/

/-- The FP32 special-lane arithmetic (consistency instance of `IEEEArith fp32`). -/
def SL32 : IEEEArith fp32 := specialLane fp32 fp32_wf.nan_kind
/-- The BF16 special-lane arithmetic. -/
def SL16 : IEEEArith bf16 := specialLane bf16 bf16_wf.nan_kind

/-- A raw decoder used only as a consistency witness: exact zero ↦ `+0.0`. -/
def rawDecoder (F : Fmt) : Decoder F := ⟨fun a => a.natAbs, rfl⟩

/-- **Witness W-1 (FP32 bytes).** `-0.0 = 0x80000000`, `+0.0 = 0`, qNaN `0x7FC00000`, `+∞ = 0x7F800000`.
Multiply-by-zero: `1.0 + 0·NaN = NaN`, `1.0 + 0·∞ = NaN`, `-0.0 + 0·2.0 = +0.0`; `1.0 + 0·2.0 = 1.0`. -/
theorem witness_fp32_bytes :
    fp32.zeroBits true = 0x80000000 ∧ fp32.qnan = 0x7FC00000 ∧ fp32.infBits false = 0x7F800000 ∧
    SL32.add 0x3F800000 (SL32.mul 0 0x7FC00000) = 0x7FC00000 ∧
    SL32.add 0x3F800000 (SL32.mul 0 0x7F800000) = 0x7FC00000 ∧
    SL32.add 0x80000000 (SL32.mul 0 0x40000000) = 0 ∧
    SL32.add 0x80000000 (SL32.mul 0 0xC0000000) = 0x80000000 ∧
    SL32.add 0x3F800000 (SL32.mul 0 0x40000000) = 0x3F800000 := by
  decide

/-- **Witness W-2 (BF16 bytes).** Same lanes: `-0.0 = 0x8000`, qNaN `0x7FC0`, `+∞ = 0x7F80`. -/
theorem witness_bf16_bytes :
    bf16.zeroBits true = 0x8000 ∧ bf16.qnan = 0x7FC0 ∧ bf16.infBits false = 0x7F80 ∧
    SL16.add 0x3F80 (SL16.mul 0 0x7FC0) = 0x7FC0 ∧
    SL16.add 0x3F80 (SL16.mul 0 0x7F80) = 0x7FC0 ∧
    SL16.add 0x8000 (SL16.mul 0 0x4000) = 0 ∧
    SL16.add 0x3F80 (SL16.mul 0 0x4000) = 0x3F80 := by
  decide

/-- **Witness W-3 (`mulBank_iff` is two-sided and non-degenerate).** The predicate holds and fails on
concrete banks, and the bytes agree with it both ways (FP32). -/
theorem witness_mulBank_iff_two_sided :
    mulBankSafe fp32 0x3F800000 [0x40000000, 0xC0000000, 0] = true ∧
    mulBank SL32 [0x40000000, 0xC0000000, 0] 0x3F800000 = 0x3F800000 ∧
    mulBankSafe fp32 0x80000000 [0xC0000000, 0x80000000] = true ∧
    mulBank SL32 [0xC0000000, 0x80000000] 0x80000000 = 0x80000000 ∧
    mulBankSafe fp32 0x80000000 [0xC0000000, 0x40000000] = false ∧
    mulBank SL32 [0xC0000000, 0x40000000] 0x80000000 = 0 ∧
    mulBankSafe fp32 0x3F800000 [0x40000000, 0x7FC00000] = false ∧
    mulBank SL32 [0x40000000, 0x7FC00000] 0x3F800000 = 0x7FC00000 := by
  decide

/-- A concrete heterogeneous batch: row 0 activates adapters `[2, 1]`; row 1 is inactive. Row 1's
base holds `-0.0`, a signalling NaN with payload `0x7FA00001`, a quiet NaN with payload `0x7FC00123`
and `+∞`. Adapter 1's exact-Z quanta are nonzero. -/
def wSegs : Nat → List Nat := fun r => if r = 0 then [2, 1] else []
def wBank : Bank := fun k j => (k : Int) * 3 + (j : Int) + 1
def wBase : Nat → Nat → Nat := fun r j =>
  if r = 0 then 0x3F800000 + j else
    if j = 0 then 0x80000000 else if j = 1 then 0x7FA00001 else if j = 2 then 0x7FC00123 else 0x7F800000

/-- **Witness W-4 (realizability of M11-1/2/3/4 on a non-degenerate batch).** The inactive row
reproduces all its exotic base bytes under skip. The active row's accumulator is nonzero
(`acc = 11` at `j = 0`), and swapping the segment order changes nothing. The current engine flips
`-0.0` on the inactive row. -/
theorem witness_skip_batch :
    acc wBank (wSegs 0) 0 = 11 ∧
    batchSkip SL32.add (rawDecoder fp32).dec wBank wSegs wBase 1 = wBase 1 ∧
    wBase 1 0 = 0x80000000 ∧ wBase 1 1 = 0x7FA00001 ∧ wBase 1 2 = 0x7FC00123 ∧
    skipRow SL32.add (rawDecoder fp32).dec wBank [2, 1] (wBase 0) =
      skipRow SL32.add (rawDecoder fp32).dec wBank [1, 2] (wBase 0) ∧
    engineRow SL32.add (rawDecoder fp32).dec wBank true (wSegs 1) (wBase 1) 0 = 0 := by
  refine ⟨by decide, batch_skip_zero_drift _ _ _ _ _ 1 (by decide), rfl, rfl, rfl,
    skip_order_invariant _ _ _ (List.Perm.swap 1 2 []) _, by decide⟩

/-- **Witness W-5 (Hot == Cold vs the add path, FP32).** -/
theorem witness_hot_cold :
    zskip SL32.add (rawDecoder fp32).dec 0x80000000 (acc wBank [1] 0 - wBank 1 0) = 0x80000000 ∧
    SL32.add 0x80000000 ((rawDecoder fp32).dec (acc wBank [1] 0 - wBank 1 0)) = 0 := by
  decide

/-- **Witness W-6 (integer multiply-by-zero gating is harmless at the accumulator).** -/
theorem witness_int_gate :
    isum ([2, 1].map fun k => (if (fun k => k == 1) k then 1 else 0) * wBank k 0) =
      acc wBank [1] 0 ∧ acc wBank [1] 0 = 4 := by
  decide

end JubileeV6.M11

/-! ## `#print axioms` -/

#print axioms JubileeV6.M11.skip_readout_bit_identical
#print axioms JubileeV6.M11.batch_skip_zero_drift
#print axioms JubileeV6.M11.batch_row_parity
#print axioms JubileeV6.M11.skip_order_invariant
#print axioms JubileeV6.M11.zskip_zero_drift
#print axioms JubileeV6.M11.hot_eq_cold
#print axioms JubileeV6.M11.fixed_engine_eq_skip
#print axioms JubileeV6.M11.acc_gate_int
#print axioms JubileeV6.M11.mulBank_iff
#print axioms JubileeV6.M11.mulgate_single_iff
#print axioms JubileeV6.M11.mulgate_nan_countermodel
#print axioms JubileeV6.M11.mulgate_inf_countermodel
#print axioms JubileeV6.M11.mulgate_negzero_countermodel
#print axioms JubileeV6.M11.skip_not_multiply
#print axioms JubileeV6.M11.engine_parity_break
#print axioms JubileeV6.M11.engine_inactive_row_iff
#print axioms JubileeV6.M11.hot_addpath_flip
#print axioms JubileeV6.M11.fp32_wf
#print axioms JubileeV6.M11.bf16_wf
#print axioms JubileeV6.M11.witness_fp32_bytes
#print axioms JubileeV6.M11.witness_bf16_bytes
#print axioms JubileeV6.M11.witness_mulBank_iff_two_sided
#print axioms JubileeV6.M11.witness_skip_batch
#print axioms JubileeV6.M11.witness_hot_cold
#print axioms JubileeV6.M11.witness_int_gate
