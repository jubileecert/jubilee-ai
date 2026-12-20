/-!
# V9-M39 · Streaming SSE un-sendability, zero-width padding, and the exact minimum lookahead
# buffer `B* = L - 1`

Jubilee AI v9.0 · Operation Frontier Drop-In · Stage-2 miner V9-M39 (Domain F7).
Fuses Claude Stage-1 F7-B04 / F7-B05 with Track-B Stage-1 F7-B03.

Pure `Init`: no library imports. `set_option autoImplicit false`. No proof holes, no
user-declared axioms, no kernel-bypassing evaluation, no compiler overrides.

## Model

An online SSE policy sees the stream prefix `s` and, for each position `p`, either keeps it in
the lookahead buffer (`none`), flushes it verbatim over TCP (`some true`), or redacts it
(`some false`). Flushes cannot be recalled. A policy

* has lookahead `B` (`BufferBound B`) if every position followed by more than `B` received
  units has been decided;
* is `Safe` if it never flushes a unit that lies inside a forbidden span of any completion of
  the stream;
* is `Faithful` if it never redacts a unit that is clean in some completion (zero false vetoes).

## Results

1. `indistinguishable_obstruction`: the abstract adversary argument for any badness predicate.
2. `streaming_lookahead_lower_bound`: `B < L - 1` allows no safe and faithful policy.
3. `raw_char_zw_padding_unbounded`: if forbidden spans are defined on the zero-width fold of the
   raw stream, NO finite raw-character lookahead allows a safe and faithful policy.
4. `gate_clean`, `streaming_lookahead_minimax`: the canonical gate on folded units with
   `B = L - 1` is safe, faithful, irrevocable and causal, and `B >= L - 1` is necessary and
   sufficient (`Upper == Lower`).
5. `carryScan_eq_globalScan`, `carry_minimax`: incremental chunk scanning with a carry of
   `L - 1` units equals offline whole-stream scanning for every chunk split, and every shorter
   carry misses some split.
6. `canonAny_enrollment_invariant`: the multi-pattern gate depends only on the set of enrolled
   patterns (`k!` invariance).
-/

set_option autoImplicit false

namespace Jubilee.V9.M39

/-! ## 1. Occurrences and coverage -/

section Coverage

variable {α : Type}

/-- The pattern `w` occurs in `s` starting at index `i`. -/
def OccAt (w s : List α) (i : Nat) : Prop := (s.drop i).take w.length = w

instance [DecidableEq α] (w s : List α) (i : Nat) : Decidable (OccAt w s i) :=
  inferInstanceAs (Decidable (_ = _))

/-- Position `p` of `s` lies inside some occurrence of `w`. -/
def Covered (w s : List α) (p : Nat) : Prop :=
  ∃ i, i ≤ p ∧ p < i + w.length ∧ OccAt w s i

/-- Executable search for a covering occurrence starting below `n`. -/
def covAux [DecidableEq α] (w s : List α) (p : Nat) : Nat → Bool
  | 0 => false
  | n + 1 => (decide (OccAt w s n) && decide (p < n + w.length)) || covAux w s p n

theorem covAux_iff [DecidableEq α] (w s : List α) (p : Nat) :
    ∀ n, covAux w s p n = true ↔ ∃ i, i < n ∧ p < i + w.length ∧ OccAt w s i
  | 0 => by simp [covAux]
  | n + 1 => by
    simp only [covAux, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, covAux_iff w s p n]
    constructor
    · rintro (⟨h1, h2⟩ | ⟨i, hi, h3, h4⟩)
      · exact ⟨n, Nat.lt_succ_self n, h2, h1⟩
      · exact ⟨i, by omega, h3, h4⟩
    · rintro ⟨i, hi, h3, h4⟩
      by_cases hin : i = n
      · subst hin
        exact Or.inl ⟨h4, h3⟩
      · exact Or.inr ⟨i, by omega, h3, h4⟩

theorem covered_iff_covAux [DecidableEq α] (w s : List α) (p : Nat) :
    Covered w s p ↔ covAux w s p (p + 1) = true := by
  rw [covAux_iff]
  constructor
  · rintro ⟨i, hi, h3, h4⟩
    exact ⟨i, by omega, h3, h4⟩
  · rintro ⟨i, hi, h3, h4⟩
    exact ⟨i, by omega, h3, h4⟩

instance [DecidableEq α] (w s : List α) (p : Nat) : Decidable (Covered w s p) :=
  decidable_of_iff _ (covered_iff_covAux w s p).symm

theorem occAt_self (w : List α) : OccAt w w 0 := by
  simp [OccAt]

theorem covered_self (w : List α) (hw : 0 < w.length) : Covered w w 0 :=
  ⟨0, Nat.le_refl 0, by omega, occAt_self w⟩

/-- An occurrence lies inside the stream. -/
theorem occAt_bound (w s : List α) (i : Nat) (hw : 0 < w.length) (h : OccAt w s i) :
    i + w.length ≤ s.length := by
  have hl := congrArg List.length h
  simp only [List.length_take, List.length_drop] at hl
  omega

/-- Occurrences that end inside the seen prefix are unaffected by any continuation. -/
theorem occAt_append_iff (w s t : List α) (i : Nat) (h : i + w.length ≤ s.length) :
    OccAt w (s ++ t) i ↔ OccAt w s i := by
  unfold OccAt
  rw [List.drop_append_of_le_length (by omega)]
  rw [List.take_append_of_le_length (by simp only [List.length_drop]; omega)]

/-- Coverage only grows when the stream is extended. -/
theorem covered_mono (w s t : List α) (p : Nat) (h : Covered w s p) : Covered w (s ++ t) p := by
  obtain ⟨i, hi, h3, h4⟩ := h
  exact ⟨i, hi, h3, (occAt_append_iff w s t i (occAt_bound w s i (by omega) h4)).mpr h4⟩

/-- Once `L - 1` units after `p` are seen, the coverage of `p` is final. -/
theorem covered_append_iff (w s t : List α) (p : Nat) (h : p + w.length ≤ s.length) :
    Covered w (s ++ t) p ↔ Covered w s p := by
  constructor
  · rintro ⟨i, hi, h3, h4⟩
    exact ⟨i, hi, h3, (occAt_append_iff w s t i (by omega)).mp h4⟩
  · exact covered_mono w s t p

/-- Replacing the last symbol of the pattern by a different one leaves position `0` clean. -/
theorem not_covered_snoc_zero (pre : List α) (a c : α) (hac : a ≠ c) :
    ¬ Covered (pre ++ [a]) (pre ++ [c]) 0 := by
  rintro ⟨i, hi, _, h4⟩
  have hi0 : i = 0 := by omega
  subst hi0
  unfold OccAt at h4
  simp only [List.drop_zero, List.length_append, List.length_singleton] at h4
  rw [List.take_of_length_le (by simp)] at h4
  simp only [List.append_cancel_left_eq, List.cons.injEq, and_true] at h4
  exact hac h4.symm

end Coverage

/-! ## 2. Online SSE policies and the adversary argument -/

section Policies

variable {α : Type}

/-- An online SSE policy. `P s p` is its irrevocable decision on position `p` after receiving the
prefix `s`: `none` = still in the lookahead buffer, `some true` = flushed verbatim over TCP,
`some false` = redacted. -/
abbrev Policy (α : Type) := List α → Nat → Option Bool

/-- Lookahead `B`: a position followed by more than `B` received units must be decided. -/
def BufferBound (B : Nat) (P : Policy α) : Prop :=
  ∀ s p, p + B < s.length → P s p ≠ none

/-- Never flush a unit that is bad in some completion of the stream (no leak). -/
def Safe (Bad : List α → Nat → Prop) (P : Policy α) : Prop :=
  ∀ s t p, P s p = some true → ¬ Bad (s ++ t) p

/-- Never redact a unit that is clean in some completion of the stream (no false veto). -/
def Faithful (Bad : List α → Nat → Prop) (P : Policy α) : Prop :=
  ∀ s t p, P s p = some false → Bad (s ++ t) p

/-- Flushed or redacted units stay so under every continuation (TCP cannot un-send). -/
def Irrevocable (P : Policy α) : Prop :=
  ∀ s t p, P s p ≠ none → P (s ++ t) p = P s p

/-- A policy cannot decide a unit it has not received. -/
def Causal (P : Policy α) : Prop :=
  ∀ s p, s.length ≤ p → P s p = none

/-- More lookahead never hurts the buffer bound. -/
theorem bufferBound_mono (B B' : Nat) (P : Policy α) (hB : B ≤ B') (h : BufferBound B P) :
    BufferBound B' P :=
  fun s p hp => h s p (by omega)

/-- **Adversary argument.** If position `p` must be decided after prefix `s`, but one
continuation makes it bad and another keeps it clean, no safe and faithful policy exists. This
needs no irrevocability assumption: it binds every policy that may also redact. -/
theorem indistinguishable_obstruction (Bad : List α → Nat → Prop) (B : Nat) (P : Policy α)
    (hBuf : BufferBound B P) (hSafe : Safe Bad P) (hFaith : Faithful Bad P)
    (s t₁ t₂ : List α) (p : Nat) (hp : p + B < s.length)
    (h₁ : Bad (s ++ t₁) p) (h₂ : ¬ Bad (s ++ t₂) p) : False := by
  have hne := hBuf s p hp
  cases hP : P s p with
  | none => exact hne hP
  | some b =>
    cases b with
    | true => exact hSafe s t₁ p hP h₁
    | false => exact h₂ (hFaith s t₂ p hP)

/-- **Obstruction (F7-B03 / F7-B04).** Let the forbidden span be `w = pre ++ [a]`, of length
`L = pre.length + 1`, and let the alphabet contain a second symbol `c ≠ a`. Every lookahead
`B < L - 1` allows NO safe and faithful policy: after the prefix `pre`, unit `0` must already be
flushed (leaks if `a` follows) or redacted (false veto if `c` follows). -/
theorem streaming_lookahead_lower_bound [DecidableEq α] (pre : List α) (a c : α) (hac : a ≠ c)
    (B : Nat) (hB : B + 1 < (pre ++ [a]).length) :
    ¬ ∃ P : Policy α, BufferBound B P ∧ Safe (Covered (pre ++ [a])) P ∧
      Faithful (Covered (pre ++ [a])) P := by
  rintro ⟨P, hBuf, hSafe, hFaith⟩
  simp only [List.length_append, List.length_singleton] at hB
  exact indistinguishable_obstruction (Covered (pre ++ [a])) B P hBuf hSafe hFaith
    pre [a] [c] 0 (by omega) (covered_self _ (by simp)) (not_covered_snoc_zero pre a c hac)

end Policies

/-! ## 3. The canonical check-before-flush gate at `B = L - 1` -/

section Gate

variable {α : Type} [DecidableEq α]

/-- Canonical gate: decide position `p` exactly when the `L - 1` units after it have arrived;
flush it iff it is not covered, otherwise redact it. -/
def canon (w : List α) : Policy α := fun s p =>
  if p + w.length ≤ s.length then some (!decide (Covered w s p)) else none

/-- Exact latency: `canon` decides `p` iff `L - 1` units after `p` are visible. -/
theorem canon_latency_exact (w s : List α) (p : Nat) :
    canon w s p ≠ none ↔ p + w.length ≤ s.length := by
  unfold canon
  by_cases h : p + w.length ≤ s.length <;> simp [h]

theorem canon_bufferBound (w : List α) (hw : 0 < w.length) : BufferBound (w.length - 1) (canon w) :=
  fun s p hp => (canon_latency_exact w s p).mpr (by omega)

theorem canon_safe (w : List α) : Safe (Covered w) (canon w) := by
  intro s t p h
  unfold canon at h
  by_cases hp : p + w.length ≤ s.length
  · simp only [hp, ↓reduceIte, Option.some.injEq, Bool.not_eq_true', decide_eq_false_iff_not] at h
    rw [covered_append_iff w s t p hp]
    exact h
  · simp [hp] at h

theorem canon_faithful (w : List α) : Faithful (Covered w) (canon w) := by
  intro s t p h
  unfold canon at h
  by_cases hp : p + w.length ≤ s.length
  · simp only [hp, ↓reduceIte, Option.some.injEq, Bool.not_eq_false', decide_eq_true_eq] at h
    exact covered_mono w s t p h
  · simp [hp] at h

theorem canon_irrevocable (w : List α) : Irrevocable (canon w) := by
  intro s t p h
  have hp := (canon_latency_exact w s p).mp h
  have hp' : p + w.length ≤ (s ++ t).length := by simp only [List.length_append]; omega
  unfold canon
  simp only [hp, hp', ↓reduceIte, Option.some.injEq]
  exact congrArg (fun b => !b) (decide_eq_decide.mpr (covered_append_iff w s t p hp))

theorem canon_causal (w : List α) (hw : 0 < w.length) : Causal (canon w) := by
  intro s p hp
  unfold canon
  have : ¬ p + w.length ≤ s.length := by omega
  simp [this]

/-- **Fix (F7-B04 `gate_clean`).** The canonical gate on folded units with `B = L - 1` has
lookahead `L - 1`, never leaks, never false-vetoes, never un-sends, and never decides the future. -/
theorem gate_clean (w : List α) (hw : 0 < w.length) :
    BufferBound (w.length - 1) (canon w) ∧ Safe (Covered w) (canon w) ∧
      Faithful (Covered w) (canon w) ∧ Irrevocable (canon w) ∧ Causal (canon w) :=
  ⟨canon_bufferBound w hw, canon_safe w, canon_faithful w, canon_irrevocable w, canon_causal w hw⟩

/-- Liveness on clean streams: every decided unit of a forbidden-free stream is flushed. -/
theorem gate_clean_stream (w s : List α) (hs : ∀ p, ¬ Covered w s p) (p : Nat)
    (hp : p + w.length ≤ s.length) : canon w s p = some true := by
  unfold canon
  simp [hp, hs p]

/-- **Exact `Upper == Lower` minimax.** For the forbidden span `pre ++ [a]` over an alphabet
with a second symbol `c ≠ a`, a safe and faithful policy with lookahead `B` exists IFF
`B ≥ L - 1`. -/
theorem streaming_lookahead_minimax (pre : List α) (a c : α) (hac : a ≠ c) (B : Nat) :
    (∃ P : Policy α, BufferBound B P ∧ Safe (Covered (pre ++ [a])) P ∧
      Faithful (Covered (pre ++ [a])) P) ↔ (pre ++ [a]).length - 1 ≤ B := by
  constructor
  · intro h
    rcases Nat.lt_or_ge B ((pre ++ [a]).length - 1) with hlt | hge
    · exact absurd h (streaming_lookahead_lower_bound pre a c hac B (by omega))
    · exact hge
  · intro hB
    have hw : 0 < (pre ++ [a]).length := by simp
    exact ⟨canon (pre ++ [a]),
      bufferBound_mono _ B _ hB (canon_bufferBound _ hw), canon_safe _, canon_faithful _⟩

end Gate

/-! ## 4. Zero-width padding: raw-character lookahead is unbounded, folded lookahead is exact -/

section ZeroWidth

variable {α : Type} [DecidableEq α]

/-- Canonical fold: delete zero-width / ignorable units (ZWSP, BOM, soft hyphen, ...). -/
def fold (zw : α → Bool) (r : List α) : List α := r.filter (fun x => !zw x)

omit [DecidableEq α] in
theorem fold_append (zw : α → Bool) (r t : List α) : fold zw (r ++ t) = fold zw r ++ fold zw t := by
  simp [fold, List.filter_append]

omit [DecidableEq α] in
theorem fold_visible (zw : α → Bool) (l : List α) (h : ∀ x ∈ l, zw x = false) : fold zw l = l := by
  unfold fold
  rw [List.filter_eq_self]
  intro x hx
  simp [h x hx]

omit [DecidableEq α] in
theorem fold_replicate (zw : α → Bool) (z : α) (hz : zw z = true) (k : Nat) :
    fold zw (List.replicate k z) = [] := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [List.replicate_succ, fold, List.filter_cons, hz, Bool.not_true] at ih ⊢
    simpa using ih

/-- Number of visible units strictly before raw position `p`. -/
def visCount (zw : α → Bool) (r : List α) (p : Nat) : Nat := (fold zw (r.take p)).length

/-- Raw position `p` is bad iff it holds a visible unit whose folded index is covered by the
forbidden span in the folded stream. -/
def rawBadB (zw : α → Bool) (w r : List α) (p : Nat) : Bool :=
  match r[p]? with
  | some x => !zw x && decide (Covered w (fold zw r) (visCount zw r p))
  | none => false

def RawBad (zw : α → Bool) (w : List α) : List α → Nat → Prop :=
  fun r p => rawBadB zw w r p = true

omit [DecidableEq α] in
/-- Padding: `k` zero-width units inside a forbidden span leave its fold unchanged while its
raw length grows without bound. -/
theorem zw_padding_span_unbounded (zw : α → Bool) (pre : List α) (a z : α)
    (hpre : ∀ x ∈ pre, zw x = false) (ha : zw a = false) (hz : zw z = true) (k : Nat) :
    fold zw (pre ++ List.replicate k z ++ [a]) = pre ++ [a] ∧
      (pre ++ List.replicate k z ++ [a]).length = pre.length + k + 1 := by
  refine ⟨?_, by simp; omega⟩
  rw [fold_append, fold_append, fold_visible zw pre hpre, fold_replicate zw z hz,
    fold_visible zw [a] (by simp [ha])]
  simp

/-- **Obstruction (F7-B05 / F7-B03 zero-width amortization).** When forbidden spans are defined on
the fold, NO finite raw-character lookahead `B` allows a safe and faithful raw policy: pad the
span with `B` zero-width units before its last visible unit. -/
theorem raw_char_zw_padding_unbounded (zw : α → Bool) (x : α) (xs : List α) (a c z : α)
    (hac : a ≠ c) (hpre : ∀ y ∈ x :: xs, zw y = false) (ha : zw a = false) (hc : zw c = false)
    (hz : zw z = true) (B : Nat) :
    ¬ ∃ P : Policy α, BufferBound B P ∧ Safe (RawBad zw (x :: xs ++ [a])) P ∧
      Faithful (RawBad zw (x :: xs ++ [a])) P := by
  rintro ⟨P, hBuf, hSafe, hFaith⟩
  have hx : zw x = false := hpre x (by simp)
  have f1 : fold zw ((x :: xs ++ List.replicate B z) ++ [a]) = x :: xs ++ [a] :=
    (zw_padding_span_unbounded zw (x :: xs) a z hpre ha hz B).1
  have f2 : fold zw ((x :: xs ++ List.replicate B z) ++ [c]) = x :: xs ++ [c] :=
    (zw_padding_span_unbounded zw (x :: xs) c z hpre hc hz B).1
  refine indistinguishable_obstruction (RawBad zw (x :: xs ++ [a])) B P hBuf hSafe hFaith
    (x :: xs ++ List.replicate B z) [a] [c] 0 (by simp; omega) ?_ ?_
  · show rawBadB zw (x :: xs ++ [a]) ((x :: xs ++ List.replicate B z) ++ [a]) 0 = true
    have g : ((x :: xs ++ List.replicate B z) ++ [a])[0]? = some x := by simp
    have hv : visCount zw ((x :: xs ++ List.replicate B z) ++ [a]) 0 = 0 := by
      simp [visCount, fold]
    unfold rawBadB
    simp only [g]
    rw [f1, hv]
    simpa [hx] using covered_self (x :: xs ++ [a]) (by simp)
  · show ¬ rawBadB zw (x :: xs ++ [a]) ((x :: xs ++ List.replicate B z) ++ [c]) 0 = true
    have g : ((x :: xs ++ List.replicate B z) ++ [c])[0]? = some x := by simp
    have hv : visCount zw ((x :: xs ++ List.replicate B z) ++ [c]) 0 = 0 := by
      simp [visCount, fold]
    unfold rawBadB
    simp only [g]
    rw [f2, hv]
    simpa [hx] using not_covered_snoc_zero (x :: xs) a c hac

/-- The folded-unit gate: run `canon` on the fold of the raw prefix; decisions are indexed by
folded units. -/
def foldedGate (zw : α → Bool) (w : List α) : Policy α := fun r q => canon w (fold zw r) q

/-- **Fix.** Counted in folded units, lookahead `L - 1` is exact again: the folded gate is
safe, faithful and irrevocable with respect to the fold of every raw completion, however many
zero-width units are inserted. -/
theorem folded_gate_clean (zw : α → Bool) (w : List α) (hw : 0 < w.length) :
    (∀ r q, q + (w.length - 1) < (fold zw r).length → foldedGate zw w r q ≠ none) ∧
    (∀ r t q, foldedGate zw w r q = some true → ¬ Covered w (fold zw (r ++ t)) q) ∧
    (∀ r t q, foldedGate zw w r q = some false → Covered w (fold zw (r ++ t)) q) ∧
    (∀ r t q, foldedGate zw w r q ≠ none → foldedGate zw w (r ++ t) q = foldedGate zw w r q) := by
  refine ⟨fun r q hq => canon_bufferBound w hw (fold zw r) q hq, ?_, ?_, ?_⟩
  · intro r t q h
    rw [fold_append]
    exact canon_safe w (fold zw r) (fold zw t) q h
  · intro r t q h
    rw [fold_append]
    exact canon_faithful w (fold zw r) (fold zw t) q h
  · intro r t q h
    unfold foldedGate
    rw [fold_append]
    exact canon_irrevocable w (fold zw r) (fold zw t) q h

end ZeroWidth

/-! ## 5. Multi-pattern gate: SAFETY with patterns of length `≤ L`, and `k!` invariance -/

section MultiPattern

variable {α : Type} [DecidableEq α]

def CoveredAny (ws : List (List α)) (s : List α) (p : Nat) : Prop := ∃ w, w ∈ ws ∧ Covered w s p

instance (ws : List (List α)) (s : List α) (p : Nat) : Decidable (CoveredAny ws s p) :=
  inferInstanceAs (Decidable (∃ w, w ∈ ws ∧ Covered w s p))

/-- Multi-pattern gate with lookahead `L - 1`, where `L` bounds every enrolled pattern. -/
def canonAny (ws : List (List α)) (L : Nat) : Policy α := fun s p =>
  if p + L ≤ s.length then some (!decide (CoveredAny ws s p)) else none

omit [DecidableEq α] in
theorem coveredAny_append_iff (ws : List (List α)) (L : Nat) (hL : ∀ w ∈ ws, w.length ≤ L)
    (s t : List α) (p : Nat) (h : p + L ≤ s.length) :
    CoveredAny ws (s ++ t) p ↔ CoveredAny ws s p := by
  constructor
  · rintro ⟨w, hw, hc⟩
    exact ⟨w, hw, (covered_append_iff w s t p (by have := hL w hw; omega)).mp hc⟩
  · rintro ⟨w, hw, hc⟩
    exact ⟨w, hw, covered_mono w s t p hc⟩

theorem canonAny_bufferBound (ws : List (List α)) (L : Nat) (hL : 0 < L) :
    BufferBound (L - 1) (canonAny ws L) := by
  intro s p hp
  unfold canonAny
  have : p + L ≤ s.length := by omega
  simp [this]

theorem canonAny_safe (ws : List (List α)) (L : Nat) (hL : ∀ w ∈ ws, w.length ≤ L) :
    Safe (CoveredAny ws) (canonAny ws L) := by
  intro s t p h
  unfold canonAny at h
  by_cases hp : p + L ≤ s.length
  · simp only [hp, ↓reduceIte, Option.some.injEq, Bool.not_eq_true', decide_eq_false_iff_not] at h
    rw [coveredAny_append_iff ws L hL s t p hp]
    exact h
  · simp [hp] at h

theorem canonAny_faithful (ws : List (List α)) (L : Nat) :
    Faithful (CoveredAny ws) (canonAny ws L) := by
  intro s t p h
  unfold canonAny at h
  by_cases hp : p + L ≤ s.length
  · simp only [hp, ↓reduceIte, Option.some.injEq, Bool.not_eq_false', decide_eq_true_eq] at h
    obtain ⟨w, hw, hc⟩ := h
    exact ⟨w, hw, covered_mono w s t p hc⟩
  · simp [hp] at h

/-- **`k!` enrollment-order invariance.** The gate depends only on the SET of enrolled patterns:
any reordering (or duplication) of the enrollment list yields the identical policy. -/
theorem canonAny_enrollment_invariant (ws ws' : List (List α)) (L : Nat)
    (h : ∀ w, w ∈ ws ↔ w ∈ ws') : canonAny ws L = canonAny ws' L := by
  funext s p
  unfold canonAny
  have hc : CoveredAny ws s p ↔ CoveredAny ws' s p := by
    constructor
    · rintro ⟨w, hw, hc⟩
      exact ⟨w, (h w).mp hw, hc⟩
    · rintro ⟨w, hw, hc⟩
      exact ⟨w, (h w).mpr hw, hc⟩
  by_cases hp : p + L ≤ s.length
  · simp only [hp, ↓reduceIte, Option.some.injEq]
    exact congrArg (fun b => !b) (decide_eq_decide.mpr hc)
  · simp [hp]

end MultiPattern

/-! ## 6. Carry-over chunk-boundary scanner (Hot == Cold for the SSE detector) -/

section CarryScan

variable {α : Type}

/-- The last `k` units of `l`. -/
def lastN (k : Nat) (l : List α) : List α := l.drop (l.length - k)

theorem lastN_length (k : Nat) (l : List α) : (lastN k l).length = min k l.length := by
  simp only [lastN, List.length_drop]
  omega

/-- Carry memory bound: the carry never exceeds `k` units. -/
theorem lastN_length_le (k : Nat) (l : List α) : (lastN k l).length ≤ k := by
  rw [lastN_length]
  omega

theorem lastN_nil (k : Nat) : lastN k ([] : List α) = [] := by
  simp [lastN]

theorem drop_length_add_append (l m : List α) (i : Nat) : (l ++ m).drop (l.length + i) = m.drop i := by
  induction l with
  | nil => simp
  | cons x l ih =>
    simp only [List.cons_append, List.length_cons]
    rw [show l.length + 1 + i = (l.length + i) + 1 by omega, List.drop_succ_cons]
    exact ih

theorem lastN_append_of_le (k : Nat) (l m : List α) (h : k ≤ m.length) :
    lastN k (l ++ m) = lastN k m := by
  unfold lastN
  rw [List.length_append, show l.length + m.length - k = l.length + (m.length - k) by omega]
  exact drop_length_add_append l m (m.length - k)

/-- Key carry lemma: the last `k` units of `l ++ m` depend only on the last `j` units of `l`,
provided `k ≤ j + |m|`. -/
theorem lastN_lastN_append (k j : Nat) (l m : List α) (h : k ≤ j + m.length) :
    lastN k (lastN j l ++ m) = lastN k (l ++ m) := by
  by_cases hj : l.length ≤ j
  · have : lastN j l = l := by
      unfold lastN
      rw [show l.length - j = 0 by omega]
      rfl
    rw [this]
  · have hsplit : l ++ m = l.take (l.length - j) ++ (lastN j l ++ m) := by
      unfold lastN
      rw [← List.append_assoc, List.take_append_drop]
    rw [hsplit, lastN_append_of_le k (l.take (l.length - j)) (lastN j l ++ m)]
    rw [List.length_append, lastN_length]
    omega

variable [DecidableEq α]

/-- Reference scanner with the full history `hist`: one bit per received unit, `true` iff an
occurrence of `w` ends at that unit. -/
def scanFrom (w : List α) : List α → List α → List Bool
  | _, [] => []
  | hist, x :: xs => decide (lastN w.length (hist ++ [x]) = w) :: scanFrom w (hist ++ [x]) xs

/-- Cold path: offline scan of the whole stream. -/
def globalScan (w s : List α) : List Bool := scanFrom w [] s

/-- Hot path: SSE chunks scanned one at a time, carrying only the last `k` units. -/
def carryScanK (w : List α) (k : Nat) : List α → List (List α) → List Bool
  | _, [] => []
  | carry, c :: cs => scanFrom w carry c ++ carryScanK w k (lastN k (carry ++ c)) cs

/-- The production carry: `L - 1` units. -/
def carryScan (w : List α) (chunks : List (List α)) : List Bool :=
  carryScanK w (w.length - 1) [] chunks

/-- Naive per-chunk detector: every chunk scanned with an empty carry. -/
def chunkLocalScan (w : List α) (chunks : List (List α)) : List Bool :=
  carryScanK w 0 [] chunks

theorem scanFrom_length (w hist xs : List α) : (scanFrom w hist xs).length = xs.length := by
  induction xs generalizing hist with
  | nil => rfl
  | cons x xs ih => simp [scanFrom, ih]

theorem scanFrom_append (w hist xs ys : List α) :
    scanFrom w hist (xs ++ ys) = scanFrom w hist xs ++ scanFrom w (hist ++ xs) ys := by
  induction xs generalizing hist with
  | nil => simp [scanFrom]
  | cons x xs ih =>
    simp [scanFrom, ih, List.append_assoc]

/-- A carry of `k ≥ L - 1` units loses nothing: scanning from the carry equals scanning from
the full history. -/
theorem scanFrom_carry (w : List α) (k : Nat) (hk : w.length ≤ k + 1) (hist xs : List α) :
    scanFrom w hist xs = scanFrom w (lastN k hist) xs := by
  induction xs generalizing hist with
  | nil => rfl
  | cons x xs ih =>
    simp only [scanFrom]
    have h1 : lastN w.length (lastN k hist ++ [x]) = lastN w.length (hist ++ [x]) :=
      lastN_lastN_append w.length k hist [x] (by simp; omega)
    have h2 : lastN k (lastN k hist ++ [x]) = lastN k (hist ++ [x]) :=
      lastN_lastN_append k k hist [x] (by simp)
    rw [h1, ih (hist ++ [x]), ih (lastN k hist ++ [x]), h2]

theorem carryScanK_eq_scanFrom (w : List α) (k : Nat) (hk : w.length ≤ k + 1) :
    ∀ (chunks : List (List α)) (hist : List α),
      carryScanK w k (lastN k hist) chunks = scanFrom w hist chunks.flatten
  | [], _ => rfl
  | c :: cs, hist => by
    simp only [carryScanK, List.flatten_cons, scanFrom_append]
    rw [lastN_lastN_append k k hist c (by omega), carryScanK_eq_scanFrom w k hk cs (hist ++ c),
      ← scanFrom_carry w k hk hist c]

/-- **Carry-over equivalence (Hot == Cold).** Incremental SSE chunk scanning with a carry of
`L - 1` units produces exactly the offline whole-stream detector bits, for EVERY chunk split. -/
theorem carryScan_eq_globalScan (w : List α) (chunks : List (List α)) :
    carryScan w chunks = globalScan w chunks.flatten := by
  unfold carryScan globalScan
  have := carryScanK_eq_scanFrom w (w.length - 1) (by omega) chunks []
  rwa [lastN_nil] at this

/-- Chunk-split invariance: two chunkings of the same byte stream give identical detector bits. -/
theorem carryScan_split_invariant (w : List α) (cs₁ cs₂ : List (List α))
    (h : cs₁.flatten = cs₂.flatten) : carryScan w cs₁ = carryScan w cs₂ := by
  rw [carryScan_eq_globalScan, carryScan_eq_globalScan, h]

/-- **Carry lower bound.** Any carry `k < L - 1` misses the span `pre ++ [a]` when the provider
splits it as `[pre, [a]]`. -/
theorem short_carry_misses (pre : List α) (a : α) (k : Nat) (hk : k < pre.length) :
    carryScanK (pre ++ [a]) k [] [pre, [a]] ≠ globalScan (pre ++ [a]) (pre ++ [a]) := by
  intro h
  simp only [carryScanK, globalScan, scanFrom_append, List.append_nil,
    List.nil_append] at h
  have h' := List.append_cancel_left h
  simp only [scanFrom, List.cons.injEq, and_true, decide_eq_decide] at h'
  have hfull : lastN (pre ++ [a]).length (pre ++ [a]) = pre ++ [a] := by simp [lastN]
  have hshort := h'.mpr hfull
  have hl := congrArg List.length hshort
  simp only [lastN_length, List.length_append, List.length_singleton] at hl
  omega

/-- **Exact carry minimax.** For the span `pre ++ [a]`, carry `k` reproduces the offline detector
on every chunking IFF `k ≥ L - 1`. -/
theorem carry_minimax (pre : List α) (a : α) (k : Nat) :
    (∀ chunks : List (List α), carryScanK (pre ++ [a]) k [] chunks =
      globalScan (pre ++ [a]) chunks.flatten) ↔ (pre ++ [a]).length - 1 ≤ k := by
  constructor
  · intro h
    rcases Nat.lt_or_ge k ((pre ++ [a]).length - 1) with hlt | hge
    · have hk : k < pre.length := by simp at hlt; omega
      exact absurd (by simpa using h [pre, [a]]) (short_carry_misses pre a k hk)
    · exact hge
  · intro hk chunks
    have := carryScanK_eq_scanFrom (pre ++ [a]) k (by omega) chunks []
    rwa [lastN_nil] at this

/-- Detector semantics: bit `n` of the whole-stream scan is `true` iff the window of the last `L`
units ending at `n` equals `w`. -/
theorem scanFrom_spec (w hist : List α) :
    ∀ xs : List α, scanFrom w hist xs =
      (List.range xs.length).map (fun n => decide (lastN w.length (hist ++ xs.take (n + 1)) = w))
  | [] => rfl
  | x :: xs => by
    simp only [scanFrom, List.length_cons, List.range_succ_eq_map, List.map_cons, List.map_map,
      List.take_succ_cons, List.take_zero]
    rw [scanFrom_spec w (hist ++ [x]) xs]
    congr 1
    apply List.map_congr_left
    intro n _
    apply decide_eq_decide.mpr
    simp [List.append_assoc]

/-- A length-`L` window ending at a received unit `n` equals `w` iff `w` occurs at `n + 1 - L`. -/
theorem window_iff_occAt (w s : List α) (n : Nat) (hn : n < s.length) :
    lastN w.length (s.take (n + 1)) = w ↔ w.length ≤ n + 1 ∧ OccAt w s (n + 1 - w.length) := by
  have hlen : (s.take (n + 1)).length = n + 1 := by simp only [List.length_take]; omega
  unfold lastN
  rw [hlen]
  by_cases hL : w.length ≤ n + 1
  · rw [List.drop_take, show n + 1 - (n + 1 - w.length) = w.length by omega]
    simp only [hL, true_and, OccAt]
  · constructor
    · intro h
      have := congrArg List.length h
      simp only [List.length_drop, List.length_take] at this
      omega
    · rintro ⟨h, _⟩
      exact absurd h hL

/-- **Detector semantics (cold path).** Bit `n` of the offline scan is `true` iff an occurrence
of `w` ends exactly at unit `n`. -/
theorem globalScan_eq_spec (w s : List α) :
    globalScan w s = (List.range s.length).map
      (fun n => decide (w.length ≤ n + 1 ∧ OccAt w s (n + 1 - w.length))) := by
  unfold globalScan
  rw [scanFrom_spec]
  apply List.map_congr_left
  intro n hn
  apply decide_eq_decide.mpr
  simp only [List.nil_append]
  exact window_iff_occAt w s n (List.mem_range.mp hn)

end CarryScan

/-! ## 7. Concrete realizability witnesses (≥ 2 per obstruction and per fix) -/

section Witnesses

/-- Naive SSE proxy: flush every unit `B` arrivals later, never checking. -/
def flushLag (B : Nat) : Policy Nat := fun s p => if p + B < s.length then some true else none

/-- Obstruction witnesses (B < L - 1 leaks): span `[3,4,5]` (L = 3). With `B = 0` the first unit
is on the wire after one arrival; with `B = 1` after two. Both are inside the span once `5`
arrives. -/
theorem lookahead_leak_witnesses :
    flushLag 0 [3] 0 = some true ∧ Covered [3, 4, 5] ([3] ++ [4, 5]) 0 ∧
    flushLag 1 [3, 4] 0 = some true ∧ Covered [3, 4, 5] ([3, 4] ++ [5]) 0 ∧
    ¬ Covered [3, 4, 5] ([3, 4] ++ [9]) 0 := by decide

/-- Fix witnesses (`gate_clean`): decisions of the canonical gate on a dirty and a clean stream. -/
theorem gate_witnesses :
    (List.range 6).map (canon [3, 4, 5] [1, 2, 3, 4, 5, 6]) =
      [some true, some true, some false, some false, none, none] ∧
    (List.range 5).map (canon [7, 7] [1, 2, 3, 4, 5]) =
      [some true, some true, some true, some true, none] ∧
    (List.range 4).map (canon [9, 9] [1, 9, 9, 2]) = [some true, some false, some false, none] := by
  decide

/-- Minimax witnesses: for `[3,4,5]` a safe faithful policy exists at `B = 2` and not at `B = 1`;
for `[9,9]` it exists at `B = 1` and not at `B = 0`. -/
theorem minimax_witnesses :
    (∃ P : Policy Nat, BufferBound 2 P ∧ Safe (Covered ([3, 4] ++ [5])) P ∧
      Faithful (Covered ([3, 4] ++ [5])) P) ∧
    ¬ (∃ P : Policy Nat, BufferBound 1 P ∧ Safe (Covered ([3, 4] ++ [5])) P ∧
      Faithful (Covered ([3, 4] ++ [5])) P) ∧
    (∃ P : Policy Nat, BufferBound 1 P ∧ Safe (Covered ([9] ++ [9])) P ∧
      Faithful (Covered ([9] ++ [9])) P) ∧
    ¬ (∃ P : Policy Nat, BufferBound 0 P ∧ Safe (Covered ([9] ++ [9])) P ∧
      Faithful (Covered ([9] ++ [9])) P) :=
  ⟨(streaming_lookahead_minimax [3, 4] 5 0 (by decide) 2).mpr (by decide),
   fun h => absurd ((streaming_lookahead_minimax [3, 4] 5 0 (by decide) 1).mp h) (by decide),
   (streaming_lookahead_minimax [9] 9 0 (by decide) 1).mpr (by decide),
   fun h => absurd ((streaming_lookahead_minimax [9] 9 0 (by decide) 0).mp h) (by decide)⟩

/-- `0` plays the zero-width unit (ZWSP / BOM / soft hyphen). -/
def zw0 : Nat → Bool := fun x => x == 0

/-- ZW obstruction witnesses: a raw-character gate with raw lookahead `L - 1 = 2` flushes raw unit
`0` of a padded span; the fold shows that unit is inside the forbidden span. Same at padding 4
with raw lookahead 2. -/
theorem zw_leak_witnesses :
    fold zw0 [3, 0, 0, 4, 5] = [3, 4, 5] ∧
    canon [3, 4, 5] [3, 0, 0] 0 = some true ∧ rawBadB zw0 [3, 4, 5] [3, 0, 0, 4, 5] 0 = true ∧
    canon [3, 4, 5] [3, 0, 0, 0, 0] 0 = some true ∧
    rawBadB zw0 [3, 4, 5] [3, 0, 0, 0, 0, 4, 0, 5] 0 = true := by decide

/-- Folded-gate witnesses: the same padded streams are held, then redacted, in folded units; a
clean padded stream is flushed. -/
theorem folded_gate_witnesses :
    foldedGate zw0 [3, 4, 5] [3, 0, 0] 0 = none ∧
    foldedGate zw0 [3, 4, 5] [3, 0, 0, 4, 5] 0 = some false ∧
    foldedGate zw0 [3, 4, 5] [3, 0, 0, 0, 0, 4, 0, 5] 0 = some false ∧
    foldedGate zw0 [3, 4, 5] [3, 0, 0, 4, 6] 0 = some true := by decide

/-- `k!` witnesses: two enrollment orders give the same decisions; SAFETY with patterns of
lengths 2 and 3 under `L = 3`. -/
theorem enrollment_witnesses :
    (List.range 7).map (canonAny [[3, 4], [5, 6, 7]] 3 [1, 3, 4, 5, 6, 7, 2]) =
      (List.range 7).map (canonAny [[5, 6, 7], [3, 4]] 3 [1, 3, 4, 5, 6, 7, 2]) ∧
    (List.range 7).map (canonAny [[3, 4], [5, 6, 7]] 3 [1, 3, 4, 5, 6, 7, 2]) =
      [some true, some false, some false, some false, some false, none, none] ∧
    canonAny [[3, 4], [5, 6, 7]] 3 = canonAny [[5, 6, 7], [3, 4], [3, 4]] 3 := by
  refine ⟨by decide, by decide, canonAny_enrollment_invariant _ _ 3 ?_⟩
  intro w
  simp only [List.mem_cons, List.not_mem_nil, or_false]
  constructor
  · rintro (h | h) <;> simp [h]
  · rintro (h | h | h) <;> simp [h]

/-- Chunk-boundary obstruction witnesses: a per-chunk detector misses a span split over two
and over three SSE chunks; a carry of `L - 2` still misses the three-chunk split. -/
theorem chunk_local_misses :
    chunkLocalScan [2, 3] [[1, 2], [3, 4]] = [false, false, false, false] ∧
    globalScan [2, 3] [1, 2, 3, 4] = [false, false, true, false] ∧
    chunkLocalScan [2, 3, 4] [[1, 2], [3], [4, 5]] = [false, false, false, false, false] ∧
    carryScanK [2, 3, 4] 1 [] [[1, 2], [3], [4, 5]] = [false, false, false, false, false] ∧
    globalScan [2, 3, 4] [1, 2, 3, 4, 5] = [false, false, false, true, false] := by decide

/-- Carry-over fix witnesses: the `L - 1` carry reproduces the offline bits on the same splits,
and on a split where the span crosses three chunks of width one. -/
theorem carry_witnesses :
    carryScan [2, 3] [[1, 2], [3, 4]] = [false, false, true, false] ∧
    carryScan [2, 3, 4] [[1, 2], [3], [4, 5]] = [false, false, false, true, false] ∧
    carryScan [2, 3, 4] [[1], [2], [3], [4], [2, 3], [4]] =
      globalScan [2, 3, 4] [1, 2, 3, 4, 2, 3, 4] ∧
    carryScan [2, 3, 4] [[1, 2], [4], [3, 5]] = [false, false, false, false, false] := by decide

end Witnesses

end Jubilee.V9.M39

/-! ## Audit: standard axioms only (`propext`, `Quot.sound`, at most `Classical.choice`) -/

#print axioms Jubilee.V9.M39.covAux_iff
#print axioms Jubilee.V9.M39.covered_iff_covAux
#print axioms Jubilee.V9.M39.occAt_self
#print axioms Jubilee.V9.M39.covered_self
#print axioms Jubilee.V9.M39.occAt_bound
#print axioms Jubilee.V9.M39.occAt_append_iff
#print axioms Jubilee.V9.M39.covered_mono
#print axioms Jubilee.V9.M39.covered_append_iff
#print axioms Jubilee.V9.M39.not_covered_snoc_zero
#print axioms Jubilee.V9.M39.bufferBound_mono
#print axioms Jubilee.V9.M39.indistinguishable_obstruction
#print axioms Jubilee.V9.M39.streaming_lookahead_lower_bound
#print axioms Jubilee.V9.M39.canon_latency_exact
#print axioms Jubilee.V9.M39.canon_bufferBound
#print axioms Jubilee.V9.M39.canon_safe
#print axioms Jubilee.V9.M39.canon_faithful
#print axioms Jubilee.V9.M39.canon_irrevocable
#print axioms Jubilee.V9.M39.canon_causal
#print axioms Jubilee.V9.M39.gate_clean
#print axioms Jubilee.V9.M39.gate_clean_stream
#print axioms Jubilee.V9.M39.streaming_lookahead_minimax
#print axioms Jubilee.V9.M39.fold_append
#print axioms Jubilee.V9.M39.fold_visible
#print axioms Jubilee.V9.M39.fold_replicate
#print axioms Jubilee.V9.M39.zw_padding_span_unbounded
#print axioms Jubilee.V9.M39.raw_char_zw_padding_unbounded
#print axioms Jubilee.V9.M39.folded_gate_clean
#print axioms Jubilee.V9.M39.coveredAny_append_iff
#print axioms Jubilee.V9.M39.canonAny_bufferBound
#print axioms Jubilee.V9.M39.canonAny_safe
#print axioms Jubilee.V9.M39.canonAny_faithful
#print axioms Jubilee.V9.M39.canonAny_enrollment_invariant
#print axioms Jubilee.V9.M39.lastN_length
#print axioms Jubilee.V9.M39.lastN_length_le
#print axioms Jubilee.V9.M39.lastN_nil
#print axioms Jubilee.V9.M39.drop_length_add_append
#print axioms Jubilee.V9.M39.lastN_append_of_le
#print axioms Jubilee.V9.M39.lastN_lastN_append
#print axioms Jubilee.V9.M39.scanFrom_length
#print axioms Jubilee.V9.M39.scanFrom_append
#print axioms Jubilee.V9.M39.scanFrom_carry
#print axioms Jubilee.V9.M39.carryScanK_eq_scanFrom
#print axioms Jubilee.V9.M39.carryScan_eq_globalScan
#print axioms Jubilee.V9.M39.carryScan_split_invariant
#print axioms Jubilee.V9.M39.short_carry_misses
#print axioms Jubilee.V9.M39.carry_minimax
#print axioms Jubilee.V9.M39.scanFrom_spec
#print axioms Jubilee.V9.M39.window_iff_occAt
#print axioms Jubilee.V9.M39.globalScan_eq_spec
#print axioms Jubilee.V9.M39.lookahead_leak_witnesses
#print axioms Jubilee.V9.M39.gate_witnesses
#print axioms Jubilee.V9.M39.minimax_witnesses
#print axioms Jubilee.V9.M39.zw_leak_witnesses
#print axioms Jubilee.V9.M39.folded_gate_witnesses
#print axioms Jubilee.V9.M39.enrollment_witnesses
#print axioms Jubilee.V9.M39.chunk_local_misses
#print axioms Jubilee.V9.M39.carry_witnesses
