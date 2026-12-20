/-!
# V9-M37 · Strict Three-Tier Capability Lattice (T < L < W), Top-k Tail Unidentifiability
#         and the Exact Grey-Box Lemma C++ Observability Law

Jubilee AI v9.0 · Operation Frontier Drop-In · Stage-2 formal-verification miner `V9-M37`
(Domain F7). Fuses Claude Stage-1 `F7-B01` / `F7-B02` with Track-B Stage-1 `F7-B01`.

Pure `Init` (Lean 4.36.0, no Mathlib, no Std). `set_option autoImplicit false`.
No proof holes, no user-declared axioms, no kernel-bypassing evaluation, no compiler overrides.

## Contents

* **Part A · Capability lattice.** A deployed model is seen at three tiers: text (T), text plus
  top-k logprobs (L) and white-box hooks (W). `capability_lattice_strict` proves
  `T ⊊ L ⊊ W`: every T-law is an L-law, every L-law is a W-law, a top-k logprob law is not
  T-realizable, a hidden-state law is not L-realizable, and a stateless closed API cannot be
  steered with zero added prompt bytes. The general walls `hidden_edit_invisible_to_logprobs` and
  `whitebox_edit_not_logprob_realizable` cover ARBITRARY hidden edits, and
  `prefix_injection_costs_tokens` turns "zero-token SGMV" into a one-token lower bound.
  Two realizability witnesses per tier.
* **Part B · Top-k tail.** `topk_tail_unidentifiable_all_k`: for EVERY `k`, no function of the
  top-k view recovers tail support (hence tail entropy). The matching positive boundary
  `topk_tail_mass_identifiable`: tail MASS is recoverable once the total is known.
* **Part C · Grey-box Lemma C++.** Unnormalised masses `w` (standing for `exp z`), multiplicative
  boosts `b` (standing for `exp d`, applied through `logit_bias`) and a lock scale `num / den`.
  - `lock_iff_outside_prob_preserved`: the lock equation holds IFF every outside token keeps its
    exact probability, i.e. outside-CE drift is exactly zero.
  - `partition_function_cancels`: the lock condition is invariant under the unknown
    normalisation `1 / Z`.
  - `greybox_lemma_cpp_exact_of_observed`: when every edited support token is observed
    (`S ⊆ Obs`), the policy computed from returned logprobs alone locks exactly.
  - `greybox_unobserved_pair_impossible`: one unobserved support token plus one unobserved
    outside token gives two worlds with identical observations and identical `Z` that no single
    scale locks.
  - `greybox_lock_iff_observed`: exact `Upper == Lower` characterisation, a policy exists IFF
    `S ⊆ Obs` (under a hidden outside token and non-constant boosts).
  - `greybox_top_k_truncation_impossible`: the concrete top-2 countermodel.
  - `complement_recovery_boundary`: with NO hidden outside token the hidden support mass is
    recovered from `1 - Σ observed`, so the outside-token hypothesis cannot be dropped.
-/

set_option autoImplicit false

namespace Jubilee.V9.M37

/-! ## Part A · Strict three-tier capability lattice `T ⊊ L ⊊ W` -/

/-- A deployed model seen at three access tiers. Prompts and token ids are naturals. -/
structure Model where
  /-- Tier T: greedy completion token per prompt (all a text-only proxy sees). -/
  text : Nat → Nat
  /-- Tier L: top-k `(token, bucketed logprob)` list per prompt. -/
  topk : Nat → List (Nat × Nat)
  /-- Tier W: a white-box hidden-state functional (Layer-0 robe score, SGMV activation, ...). -/
  hidden : Nat → Int

/-- Tier-T observational equivalence. -/
def TextEq (m m' : Model) : Prop := ∀ p, m.text p = m'.text p

/-- Tier-L observational equivalence. -/
def LogprobEq (m m' : Model) : Prop := TextEq m m' ∧ ∀ p, m.topk p = m'.topk p

/-- A law is text-realizable iff some text-only procedure computes it on every model. -/
def TextRealizable {β : Type} (law : Model → β) : Prop :=
  ∃ F : (Nat → Nat) → β, ∀ m, F m.text = law m

/-- A law is logprob-realizable iff some procedure over text and top-k logprobs computes it. -/
def LogprobRealizable {β : Type} (law : Model → β) : Prop :=
  ∃ F : (Nat → Nat) → (Nat → List (Nat × Nat)) → β, ∀ m, F m.text m.topk = law m

/-- A law is white-box-realizable iff some procedure over all three views computes it. -/
def WhiteboxRealizable {β : Type} (law : Model → β) : Prop :=
  ∃ F : (Nat → Nat) → (Nat → List (Nat × Nat)) → (Nat → Int) → β,
    ∀ m, F m.text m.topk m.hidden = law m

/-- Every T-law transfers verbatim across text-equivalent models (positive transfer law). -/
theorem textRealizable_invariant {β : Type} (law : Model → β) (h : TextRealizable law)
    (m m' : Model) (he : TextEq m m') : law m = law m' := by
  obtain ⟨F, hF⟩ := h
  have ht : m.text = m'.text := funext he
  rw [← hF m, ← hF m', ht]

/-- Every L-law transfers verbatim across logprob-equivalent models. -/
theorem logprobRealizable_invariant {β : Type} (law : Model → β) (h : LogprobRealizable law)
    (m m' : Model) (he : LogprobEq m m') : law m = law m' := by
  obtain ⟨F, hF⟩ := h
  have ht : m.text = m'.text := funext he.1
  have hk : m.topk = m'.topk := funext he.2
  rw [← hF m, ← hF m', ht, hk]

/-- `T ⊆ L`. -/
theorem text_sub_logprob {β : Type} (law : Model → β) (h : TextRealizable law) :
    LogprobRealizable law := by
  obtain ⟨F, hF⟩ := h
  exact ⟨fun t _ => F t, hF⟩

/-- `L ⊆ W`. -/
theorem logprob_sub_whitebox {β : Type} (law : Model → β) (h : LogprobRealizable law) :
    WhiteboxRealizable law := by
  obtain ⟨F, hF⟩ := h
  exact ⟨fun t k _ => F t k, hF⟩

/-- `W` is the top of the lattice: every law is white-box-realizable. -/
theorem every_law_whitebox_realizable {β : Type} (law : Model → β) : WhiteboxRealizable law :=
  ⟨fun t k h => law ⟨t, k, h⟩, fun _ => rfl⟩

/-- General wall: overwriting the hidden state leaves the model logprob-equivalent. -/
theorem hidden_edit_invisible_to_logprobs (m : Model) (e : Nat → Int) :
    LogprobEq m { m with hidden := e } :=
  ⟨fun _ => rfl, fun _ => rfl⟩

/-- General wall: overwriting the top-k view (same greedy text) leaves the model text-equivalent. -/
theorem topk_edit_invisible_to_text (m : Model) (k : Nat → List (Nat × Nat)) :
    TextEq m { m with topk := k } :=
  fun _ => rfl

/-- `L ⊊ W`, for ARBITRARY hidden edits: any law that separates a model from one of its
hidden-state edits is not logprob-realizable. -/
theorem whitebox_edit_not_logprob_realizable {β : Type} (law : Model → β) (m : Model)
    (e : Nat → Int) (hne : law m ≠ law { m with hidden := e }) : ¬ LogprobRealizable law :=
  fun h => hne (logprobRealizable_invariant law h m _ (hidden_edit_invisible_to_logprobs m e))

/-- `T ⊊ L`, for arbitrary top-k edits that keep the greedy text. -/
theorem logprob_edit_not_text_realizable {β : Type} (law : Model → β) (m : Model)
    (k : Nat → List (Nat × Nat)) (hne : law m ≠ law { m with topk := k }) :
    ¬ TextRealizable law :=
  fun h => hne (textRealizable_invariant law h m _ (topk_edit_invisible_to_text m k))

/-- Two models, identical at tiers T and L, with different hidden state. -/
def wbA : Model := ⟨fun _ => 7, fun _ => [(7, 3), (2, 9)], fun _ => 0⟩
def wbB : Model := ⟨fun _ => 7, fun _ => [(7, 3), (2, 9)], fun _ => 5⟩
/-- Two models, identical at tier T, with different top-k logprobs. -/
def lpA : Model := ⟨fun _ => 7, fun _ => [(7, 3), (2, 9)], fun _ => 0⟩
def lpB : Model := ⟨fun _ => 7, fun _ => [(7, 3), (4, 9)], fun _ => 0⟩

/-- A hidden-state law (Layer-0 robe score at prompt 0). -/
def hiddenLaw (m : Model) : Int := m.hidden 0
/-- A top-k logprob law (the full top-k list at prompt 0). -/
def topkLaw (m : Model) : List (Nat × Nat) := m.topk 0

/-- Obstruction (`L ⊊ W`): no procedure over text and top-k logprobs computes a hidden law. -/
theorem whitebox_not_logprob_realizable : ¬ LogprobRealizable hiddenLaw := by
  intro ⟨F, hF⟩
  have h := (hF wbA).symm.trans (hF wbB)
  exact absurd h (by decide)

/-- Obstruction (`T ⊊ L`): no text-only procedure recovers a top-k logprob law. -/
theorem logprob_not_text_realizable : ¬ TextRealizable topkLaw := by
  intro ⟨F, hF⟩
  have h := (hF lpA).symm.trans (hF lpB)
  exact absurd h (by decide)

/-- `T ⊊ W`. -/
theorem whitebox_not_text_realizable : ¬ TextRealizable hiddenLaw :=
  fun h => whitebox_not_logprob_realizable (text_sub_logprob _ h)

/-- Zero-prompt-overhead steering is impossible over a frozen closed API: a proxy that passes
the user prompt unmodified cannot make two learned states answer differently. -/
theorem blackbox_zero_prompt_steering_impossible {State Prompt Output : Type}
    (M : Prompt → Output) (encode : State → Prompt → Prompt)
    (hZeroOverhead : ∀ s q, encode s q = q)
    (s₁ s₂ : State) (q : Prompt) (y₁ y₂ : Output) (hne : y₁ ≠ y₂) :
    ¬ (M (encode s₁ q) = y₁ ∧ M (encode s₂ q) = y₂) := by
  intro ⟨h1, h2⟩
  rw [hZeroOverhead s₁ q] at h1
  rw [hZeroOverhead s₂ q] at h2
  exact hne (h1.symm.trans h2)

/-- A stateless API's reply is a function of the bytes sent: a behaviour change needs bytes. -/
theorem behaviour_change_needs_bytes {Out : Type} (api : List Nat → Out)
    (wrap : List Nat → List Nat) (q : List Nat) (h : api (wrap q) ≠ api q) : wrap q ≠ q :=
  fun hq => h (by rw [hq])

/-- Quantitative form: a prefix-injected skill that changes the reply costs at least one
prompt token. Zero-token SGMV injection has no closed-API analogue. -/
theorem prefix_injection_costs_tokens {Out : Type} (api : List Nat → Out)
    (ctx q : List Nat) (h : api (ctx ++ q) ≠ api q) : q.length + 1 ≤ (ctx ++ q).length := by
  cases ctx with
  | nil => exact absurd rfl h
  | cons a t =>
    simp only [List.cons_append, List.length_cons, List.length_append]
    omega

/-- **Strict capability lattice `T ⊊ L ⊊ W`** (Claude `F7-B01` ⊕ Track-B `F7-B01`). -/
theorem capability_lattice_strict :
    (∀ (β : Type) (law : Model → β), TextRealizable law → LogprobRealizable law) ∧
    (∀ (β : Type) (law : Model → β), LogprobRealizable law → WhiteboxRealizable law) ∧
    (LogprobRealizable topkLaw ∧ ¬ TextRealizable topkLaw) ∧
    (WhiteboxRealizable hiddenLaw ∧ ¬ LogprobRealizable hiddenLaw) ∧
    ¬ TextRealizable hiddenLaw ∧
    (∀ (api : List Nat → Nat) (q : List Nat) (y₁ y₂ : Nat), y₁ ≠ y₂ →
      ¬ (api q = y₁ ∧ api q = y₂)) := by
  refine ⟨fun _ law h => text_sub_logprob law h, fun _ law h => logprob_sub_whitebox law h,
    ⟨⟨fun _ k => k 0, fun _ => rfl⟩, logprob_not_text_realizable⟩,
    ⟨every_law_whitebox_realizable _, whitebox_not_logprob_realizable⟩,
    whitebox_not_text_realizable, ?_⟩
  intro api q y₁ y₂ hne
  exact blackbox_zero_prompt_steering_impossible api (fun (_ : Bool) p => p) (fun _ _ => rfl)
    false true q y₁ y₂ hne

/-! ### Two realizability witnesses per tier -/

/-- T-witness laws: a greedy-token router and a text-side veto. -/
def tRouteLaw (m : Model) : Nat := m.text 0 + 1
def tVetoLaw (m : Model) : Bool := decide (m.text 3 = 7)

/-- Tier T, witnesses #1 and #2: both laws are text-realizable and transfer verbatim across the
logprob-distinct and hidden-distinct countermodels. -/
theorem tier_T_witnesses :
    TextRealizable tRouteLaw ∧ TextRealizable tVetoLaw ∧
    tRouteLaw lpA = tRouteLaw lpB ∧ tVetoLaw wbA = tVetoLaw wbB ∧
    tRouteLaw wbA = 8 ∧ tVetoLaw lpB = true :=
  ⟨⟨fun t => t 0 + 1, fun _ => rfl⟩, ⟨fun t => decide (t 3 = 7), fun _ => rfl⟩,
    by decide, by decide, by decide, by decide⟩

/-- L-witness laws: the full top-k list and the runner-up token id. -/
def lRunnerUpLaw (m : Model) : Option Nat := ((m.topk 0).drop 1).head?.map Prod.fst

/-- Tier L, witnesses #1 and #2: both laws are L-realizable and neither is T-realizable. -/
theorem tier_L_witnesses :
    (LogprobRealizable topkLaw ∧ ¬ TextRealizable topkLaw) ∧
    (LogprobRealizable lRunnerUpLaw ∧ ¬ TextRealizable lRunnerUpLaw) ∧
    lRunnerUpLaw lpA = some 2 ∧ lRunnerUpLaw lpB = some 4 := by
  refine ⟨⟨⟨fun _ k => k 0, fun _ => rfl⟩, logprob_not_text_realizable⟩,
    ⟨⟨fun _ k => ((k 0).drop 1).head?.map Prod.fst, fun _ => rfl⟩, ?_⟩, by decide, by decide⟩
  intro ⟨F, hF⟩
  have h := (hF lpA).symm.trans (hF lpB)
  exact absurd h (by decide)

/-- W-witness law: an SGMV adapter activation read from the hidden state. -/
def wSgmvLaw (m : Model) : Int := m.hidden 2 + 1

/-- Tier W, witnesses #1 and #2: both laws are W-realizable and neither is L-realizable. -/
theorem tier_W_witnesses :
    (WhiteboxRealizable hiddenLaw ∧ ¬ LogprobRealizable hiddenLaw) ∧
    (WhiteboxRealizable wSgmvLaw ∧ ¬ LogprobRealizable wSgmvLaw) ∧
    wSgmvLaw wbA = 1 ∧ wSgmvLaw wbB = 6 :=
  ⟨⟨every_law_whitebox_realizable _, whitebox_not_logprob_realizable⟩,
    ⟨every_law_whitebox_realizable _,
      whitebox_edit_not_logprob_realizable wSgmvLaw wbA (fun _ => 5) (by decide)⟩,
    by decide, by decide⟩

/-! ## Part B · Top-k logprob truncation: tail shape unidentifiable, tail mass identifiable -/

/-- Masses sorted in decreasing order; the API returns only the first `k`. -/
def topK (k : Nat) (p : List Nat) : List Nat := p.take k
/-- Number of non-zero tail entries (support size beyond the top-k). -/
def tailSupport (k : Nat) (p : List Nat) : Nat := ((p.drop k).filter (· != 0)).length
/-- Plain list sum (kept local so the module stays pure `Init`). -/
def lsum : List Nat → Nat
  | [] => 0
  | a :: l => a + lsum l

/-- Stage-1 countermodel: `[50,30,10,10]` and `[50,30,20,0]` share the top-2 view. -/
theorem topk_tail_unidentifiable :
    ¬ ∃ G : List Nat → Nat, ∀ p, G (topK 2 p) = tailSupport 2 p := by
  intro ⟨G, hG⟩
  have h := (hG [50, 30, 10, 10]).symm.trans (hG [50, 30, 20, 0])
  exact absurd h (by decide)

theorem take_replicate_append (k a : Nat) (l : List Nat) :
    (List.replicate k a ++ l).take k = List.replicate k a := by
  induction k with
  | zero => rfl
  | succ k ih => simp [List.replicate_succ, ih]

theorem drop_replicate_append (k a : Nat) (l : List Nat) :
    (List.replicate k a ++ l).drop k = l := by
  induction k with
  | zero => rfl
  | succ k ih => simp [List.replicate_succ, ih]

/-- **Top-k tail unidentifiability for EVERY `k`.** The sorted distributions
`5^k ++ [1, 1]` and `5^k ++ [2, 0]` share the top-k view and the tail mass, yet have tail
support 2 versus 1; no function of the top-k view computes tail support or tail entropy. -/
theorem topk_tail_unidentifiable_all_k (k : Nat) :
    ¬ ∃ G : List Nat → Nat, ∀ p, G (topK k p) = tailSupport k p := by
  intro ⟨G, hG⟩
  have h1 := hG (List.replicate k 5 ++ [1, 1])
  have h2 := hG (List.replicate k 5 ++ [2, 0])
  simp only [topK, tailSupport, take_replicate_append, drop_replicate_append] at h1 h2
  rw [h1] at h2
  exact absurd h2 (by decide)

theorem lsum_take_drop (k : Nat) (p : List Nat) :
    lsum (p.take k) + lsum (p.drop k) = lsum p := by
  induction p generalizing k with
  | nil => cases k <;> rfl
  | cons a l ih =>
    cases k with
    | zero => simp [lsum]
    | succ k =>
      simp only [List.take_succ_cons, List.drop_succ_cons, lsum]
      have := ih k
      omega

/-- Positive boundary (Proverbs 30): tail MASS is identifiable from the top-k view whenever the
total mass is known (normalised logprobs), so mass-based abstention IS closed-API realizable. -/
theorem topk_tail_mass_identifiable (k total : Nat) :
    ∃ G : List Nat → Nat, ∀ p, lsum p = total → G (topK k p) = lsum (p.drop k) :=
  ⟨fun v => total - lsum v, fun p hp => by
    have := lsum_take_drop k p
    simp only [topK]
    omega⟩

/-- Tail-mass witnesses #1 and #2: the Stage-1 pair has DIFFERENT tail support (2 vs 1) but the
same top-2 view and the same tail mass `20 = 100 - 80`, recovered by the top-k-only rule. -/
theorem topk_tail_mass_witnesses :
    topK 2 [50, 30, 10, 10] = topK 2 [50, 30, 20, 0] ∧
    tailSupport 2 [50, 30, 10, 10] = 2 ∧ tailSupport 2 [50, 30, 20, 0] = 1 ∧
    100 - lsum (topK 2 [50, 30, 10, 10]) = lsum ([50, 30, 10, 10].drop 2) ∧
    100 - lsum (topK 2 [50, 30, 20, 0]) = lsum ([50, 30, 20, 0].drop 2) := by decide

/-! ## Part C · Grey-box Lemma C++: exact observability law -/

/-- `sumTo f n = f 0 + ... + f (n - 1)`. -/
def sumTo (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumTo f n + f n

theorem sumTo_add (f g : Nat → Nat) (n : Nat) :
    sumTo (fun i => f i + g i) n = sumTo f n + sumTo g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumTo, ih]; omega

theorem sumTo_mul_left (q : Nat) (f : Nat → Nat) (n : Nat) :
    sumTo (fun i => q * f i) n = q * sumTo f n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumTo, ih, Nat.mul_add]

theorem sumTo_mul_right (f : Nat → Nat) (c n : Nat) :
    sumTo (fun i => f i * c) n = sumTo f n * c := by
  induction n with
  | zero => simp [sumTo]
  | succ n ih => simp only [sumTo, ih, Nat.add_mul]

theorem sumTo_congr (f g : Nat → Nat) (n : Nat) (h : ∀ i, i < n → f i = g i) :
    sumTo f n = sumTo g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumTo]
    rw [ih (fun i hi => h i (by omega)), h n (by omega)]

theorem sumTo_eq_zero (f : Nat → Nat) (n : Nat) (h : ∀ i, i < n → f i = 0) : sumTo f n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumTo]
    rw [ih (fun i hi => h i (by omega)), h n (by omega)]

theorem sumTo_point (i c n : Nat) (hi : i < n) :
    sumTo (fun t => if t = i then c else 0) n = c := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [sumTo]
    by_cases h : i < n
    · rw [ih h]
      have : n ≠ i := by omega
      simp [this]
    · have hin : i = n := by omega
      subst hin
      have hz : sumTo (fun t => if t = i then c else 0) i = 0 :=
        sumTo_eq_zero _ _ (fun t ht => by
          have h' : t ≠ i := Nat.ne_of_lt ht
          simp [h'])
      rw [hz]
      simp

theorem sumTo_pos (f : Nat → Nat) (n k : Nat) (hk : k < n) (hf : 0 < f k) : 0 < sumTo f n := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [sumTo]
    by_cases h : k < n
    · have := ih h
      omega
    · have : k = n := by omega
      subst this
      omega

/-- Mass of the edited support `S`. -/
def suppMass (S : Nat → Bool) (w : Nat → Nat) (n : Nat) : Nat :=
  sumTo (fun i => if S i then w i else 0) n
/-- Boosted mass of the support (`Σ_S w·b`, i.e. `Σ_S exp(z + d)`). -/
def boostMass (S : Nat → Bool) (w b : Nat → Nat) (n : Nat) : Nat :=
  sumTo (fun i => if S i then w i * b i else 0) n
/-- Mass outside the support. -/
def outMass (S : Nat → Bool) (w : Nat → Nat) (n : Nat) : Nat :=
  sumTo (fun i => if S i then 0 else w i) n
/-- Full-vocabulary partition function `Z`. -/
def total (w : Nat → Nat) (n : Nat) : Nat := sumTo w n

theorem total_split (S : Nat → Bool) (w : Nat → Nat) (n : Nat) :
    total w n = suppMass S w n + outMass S w n := by
  unfold total suppMass outMass
  rw [← sumTo_add]
  apply sumTo_congr
  intro i _
  cases S i <;> simp

/-- Lemma C++ edit with lock scale `num / den`, cleared of denominators: support tokens get
`w·b·num`, outside tokens get `w·den`. -/
def lcppEdit (S : Nat → Bool) (w b : Nat → Nat) (num den : Nat) : Nat → Nat :=
  fun i => if S i then w i * b i * num else w i * den

theorem total_edit (S : Nat → Bool) (w b : Nat → Nat) (num den n : Nat) :
    total (lcppEdit S w b num den) n = boostMass S w b n * num + outMass S w n * den := by
  unfold total boostMass outMass
  rw [← sumTo_mul_right, ← sumTo_mul_right, ← sumTo_add]
  apply sumTo_congr
  intro i _
  unfold lcppEdit
  cases S i <;> simp

/-- The lock: positive denominator and `Σ_S w·b · num = Σ_S w · den`. -/
def LocksOutside (S : Nat → Bool) (w b : Nat → Nat) (n num den : Nat) : Prop :=
  0 < den ∧ boostMass S w b n * num = suppMass S w n * den

instance instDecidableLocksOutside (S : Nat → Bool) (w b : Nat → Nat) (n num den : Nat) :
    Decidable (LocksOutside S w b n num den) := by
  unfold LocksOutside
  exact inferInstance

/-- **Semantics of the lock.** For an outside token `j` with positive mass, its probability after
the edit equals its probability before (`w'_j / Z' = w_j / Z`, cross-multiplied) IFF the lock
equation holds. So the lock is exactly "zero outside-CE drift". -/
theorem lock_iff_outside_prob_preserved (S : Nat → Bool) (w b : Nat → Nat) (n num den j : Nat)
    (hj : S j = false) (hw : 0 < w j) :
    lcppEdit S w b num den j * total w n = w j * total (lcppEdit S w b num den) n ↔
      boostMass S w b n * num = suppMass S w n * den := by
  have e : lcppEdit S w b num den j = w j * den := by simp [lcppEdit, hj]
  rw [e, total_edit, total_split S w n, Nat.mul_assoc, Nat.mul_left_cancel_iff hw,
    Nat.mul_add, Nat.mul_comm den (suppMass S w n), Nat.mul_comm den (outMass S w n)]
  constructor <;> intro h <;> omega

/-- The lock preserves EVERY outside probability (zero-mass outside tokens included). -/
theorem lock_preserves_all_outside_probs (S : Nat → Bool) (w b : Nat → Nat) (n num den : Nat)
    (h : boostMass S w b n * num = suppMass S w n * den) (j : Nat) (hj : S j = false) :
    lcppEdit S w b num den j * total w n = w j * total (lcppEdit S w b num den) n := by
  have e : lcppEdit S w b num den j = w j * den := by simp [lcppEdit, hj]
  rw [e, total_edit, total_split S w n, h, Nat.mul_assoc, ← Nat.add_mul,
    Nat.mul_comm den]

theorem suppMass_scale (S : Nat → Bool) (w : Nat → Nat) (q n : Nat) :
    suppMass S (fun i => q * w i) n = q * suppMass S w n := by
  unfold suppMass
  rw [← sumTo_mul_left]
  apply sumTo_congr
  intro i _
  cases S i <;> simp

theorem boostMass_scale (S : Nat → Bool) (w b : Nat → Nat) (q n : Nat) :
    boostMass S (fun i => q * w i) b n = q * boostMass S w b n := by
  unfold boostMass
  rw [← sumTo_mul_left]
  apply sumTo_congr
  intro i _
  cases S i <;> simp [Nat.mul_assoc]

/-- **Partition-function cancellation.** The lock condition is invariant under any positive
rescaling of all masses: the unknown full-vocabulary `Z` drops out identically. -/
theorem partition_function_cancels (S : Nat → Bool) (w b : Nat → Nat) (n num den q : Nat)
    (hq : 0 < q) :
    LocksOutside S (fun i => q * w i) b n num den ↔ LocksOutside S w b n num den := by
  unfold LocksOutside
  rw [suppMass_scale, boostMass_scale, Nat.mul_assoc, Nat.mul_assoc, Nat.mul_left_cancel_iff hq]

/-- Grey-box observation: the API returns the masses of the observed tokens (`Obs`, e.g. the
top-k set) scaled by the unknown normalisation `q` (`1 / Z` on a fixed denominator). -/
def observe (Obs : Nat → Bool) (q : Nat) (w : Nat → Nat) : Nat → Option Nat :=
  fun i => if Obs i then some (q * w i) else none

/-- Closed-API Lemma C++ policy: reads returned logprobs only (a missing token reads as 0). -/
def greyPolicy (S : Nat → Bool) (b : Nat → Nat) (n : Nat) (o : Nat → Option Nat) : Nat × Nat :=
  (sumTo (fun i => if S i then (o i).getD 0 else 0) n,
   sumTo (fun i => if S i then (o i).getD 0 * b i else 0) n)

theorem greyPolicy_observed (S Obs : Nat → Bool) (b w : Nat → Nat) (n q : Nat)
    (hSub : ∀ i, i < n → S i = true → Obs i = true) :
    greyPolicy S b n (observe Obs q w) = (q * suppMass S w n, q * boostMass S w b n) := by
  rw [← suppMass_scale, ← boostMass_scale]
  unfold greyPolicy suppMass boostMass
  congr 1 <;> apply sumTo_congr <;> intro i hi <;> cases hS : S i
  · simp
  · simp [observe, hSub i hi hS]
  · simp
  · simp [observe, hSub i hi hS]

theorem boostMass_pos (S : Nat → Bool) (w b : Nat → Nat) (n k : Nat) (hk : k < n)
    (hSk : S k = true) (hw : 0 < w k) (hb : 0 < b k) : 0 < boostMass S w b n := by
  unfold boostMass
  exact sumTo_pos _ n k hk (by simp [hSk]; exact Nat.mul_pos hw hb)

/-- **Exact grey-box Lemma C++ (upper bound).** If every edited support token is observed
(`S ⊆ Obs`), the policy computed from the returned logprobs alone locks exactly, whatever the
unknown normalisation `q`: outside-CE drift is exactly zero. -/
theorem greybox_lemma_cpp_exact_of_observed (S Obs : Nat → Bool) (b w : Nat → Nat) (n q : Nat)
    (hSub : ∀ i, i < n → S i = true → Obs i = true) (hq : 0 < q)
    (hB : 0 < boostMass S w b n) :
    LocksOutside S w b n (greyPolicy S b n (observe Obs q w)).1
      (greyPolicy S b n (observe Obs q w)).2 := by
  rw [greyPolicy_observed S Obs b w n q hSub]
  refine ⟨Nat.mul_pos hq hB, ?_⟩
  show boostMass S w b n * (q * suppMass S w n) = suppMass S w n * (q * boostMass S w b n)
  rw [Nat.mul_left_comm, Nat.mul_left_comm (suppMass S w n), Nat.mul_comm (boostMass S w b n)]

/-- Hence zero drift on every outside token. -/
theorem greybox_zero_outside_drift (S Obs : Nat → Bool) (b w : Nat → Nat) (n q : Nat)
    (hSub : ∀ i, i < n → S i = true → Obs i = true) (hq : 0 < q)
    (hB : 0 < boostMass S w b n) (j : Nat) (hj : S j = false) :
    let p := greyPolicy S b n (observe Obs q w)
    lcppEdit S w b p.1 p.2 j * total w n = w j * total (lcppEdit S w b p.1 p.2) n :=
  lock_preserves_all_outside_probs S w b n _ _
    (greybox_lemma_cpp_exact_of_observed S Obs b w n q hSub hq hB).2 j hj

/-- Move one unit of mass from the hidden outside token `j` to the hidden support token `i`. -/
def shiftWorld (w : Nat → Nat) (i j : Nat) : Nat → Nat :=
  fun t => if t = i then w t + 1 else if t = j then w t - 1 else w t

/-- Add one unit of mass to token `k`. -/
def bumpWorld (w : Nat → Nat) (k : Nat) : Nat → Nat :=
  fun t => if t = k then w t + 1 else w t

theorem shift_observe (Obs : Nat → Bool) (w : Nat → Nat) (i j q : Nat)
    (hOi : Obs i = false) (hOj : Obs j = false) :
    observe Obs q w = observe Obs q (shiftWorld w i j) := by
  funext t
  unfold observe shiftWorld
  by_cases hti : t = i
  · subst hti; simp [hOi]
  · by_cases htj : t = j
    · subst htj; simp [hOj]
    · simp [hti, htj]

theorem shift_total (w : Nat → Nat) (i j n : Nat) (hi : i < n) (hj : j < n) (hij : i ≠ j)
    (hwj : 1 ≤ w j) : total (shiftWorld w i j) n = total w n := by
  have key : sumTo (fun t => shiftWorld w i j t + (if t = j then 1 else 0)) n =
      sumTo (fun t => w t + (if t = i then 1 else 0)) n := by
    apply sumTo_congr
    intro t _
    unfold shiftWorld
    by_cases hti : t = i
    · subst hti; simp [hij]
    · by_cases htj : t = j
      · subst htj; simp [hti]; omega
      · simp [hti, htj]
  rw [sumTo_add, sumTo_add, sumTo_point j 1 n hj, sumTo_point i 1 n hi] at key
  unfold total
  omega

theorem shift_suppMass (S : Nat → Bool) (w : Nat → Nat) (i j n : Nat) (hi : i < n)
    (hij : i ≠ j) (hSi : S i = true) (hSj : S j = false) :
    suppMass S (shiftWorld w i j) n = suppMass S w n + 1 := by
  unfold suppMass
  rw [← sumTo_point i 1 n hi, ← sumTo_add]
  apply sumTo_congr
  intro t _
  unfold shiftWorld
  by_cases hti : t = i
  · subst hti; simp [hSi]
  · by_cases htj : t = j
    · subst htj; simp [hSj, hti]
    · simp [hti, htj]

theorem shift_boostMass (S : Nat → Bool) (w b : Nat → Nat) (i j n : Nat) (hi : i < n)
    (hij : i ≠ j) (hSi : S i = true) (hSj : S j = false) :
    boostMass S (shiftWorld w i j) b n = boostMass S w b n + b i := by
  unfold boostMass
  rw [← sumTo_point i (b i) n hi, ← sumTo_add]
  apply sumTo_congr
  intro t _
  unfold shiftWorld
  by_cases hti : t = i
  · subst hti; simp [hSi, Nat.add_mul]
  · by_cases htj : t = j
    · subst htj; simp [hSj, hti]
    · simp [hti, htj]

/-- **Top-k truncation obstruction (general lower bound).** If the API hides one edited support
token `i` AND one outside token `j`, then for any world whose boost average differs from `b i`
the shifted world has IDENTICAL observations and IDENTICAL `Z`, and no policy reading the
observations and `Z` locks both: outside-CE drift is unidentifiable. -/
theorem greybox_unobserved_pair_impossible (S Obs : Nat → Bool) (b w : Nat → Nat)
    (n i j : Nat) (hi : i < n) (hj : j < n) (hSi : S i = true) (hOi : Obs i = false)
    (hSj : S j = false) (hOj : Obs j = false) (hwj : 1 ≤ w j)
    (hD : boostMass S w b n ≠ suppMass S w n * b i) :
    (∀ q, observe Obs q w = observe Obs q (shiftWorld w i j)) ∧
    total (shiftWorld w i j) n = total w n ∧
    ∀ (policy : (Nat → Option Nat) → Nat → Nat × Nat) (q : Nat),
      ¬ (LocksOutside S w b n (policy (observe Obs q w) (q * total w n)).1
            (policy (observe Obs q w) (q * total w n)).2 ∧
         LocksOutside S (shiftWorld w i j) b n
            (policy (observe Obs q (shiftWorld w i j)) (q * total (shiftWorld w i j) n)).1
            (policy (observe Obs q (shiftWorld w i j)) (q * total (shiftWorld w i j) n)).2) := by
  have hij : i ≠ j := by intro h; subst h; rw [hSi] at hSj; exact Bool.noConfusion hSj
  have hobs := fun q => shift_observe Obs w i j q hOi hOj
  have htot := shift_total w i j n hi hj hij hwj
  refine ⟨hobs, htot, ?_⟩
  intro policy q ⟨⟨hden, h1⟩, ⟨_, h2⟩⟩
  rw [← hobs q, htot, shift_boostMass S w b i j n hi hij hSi hSj,
    shift_suppMass S w i j n hi hij hSi hSj, Nat.add_mul, Nat.add_mul, Nat.one_mul] at h2
  generalize policy (observe Obs q w) (q * total w n) = r at h1 h2 hden
  obtain ⟨num, den⟩ := r
  simp only at h1 h2 hden
  have hbd : b i * num = den := by omega
  have hnum : 0 < num := by
    rcases Nat.eq_zero_or_pos num with h0 | h0
    · subst h0; simp at hbd; omega
    · exact h0
  rw [← hbd, ← Nat.mul_assoc] at h1
  exact hD (Nat.eq_of_mul_eq_mul_right hnum h1)

/-- Non-constant boosts guarantee a world where the obstruction bites: of `w` and `w + e_k`,
at least one has boost average different from `b i`. -/
theorem bump_separates (S : Nat → Bool) (w b : Nat → Nat) (n i k : Nat) (hk : k < n)
    (hSk : S k = true) (hbk : b k ≠ b i) :
    boostMass S w b n ≠ suppMass S w n * b i ∨
      boostMass S (bumpWorld w k) b n ≠ suppMass S (bumpWorld w k) n * b i := by
  have hs : suppMass S (bumpWorld w k) n = suppMass S w n + 1 := by
    unfold suppMass
    rw [← sumTo_point k 1 n hk, ← sumTo_add]
    apply sumTo_congr
    intro t _
    unfold bumpWorld
    by_cases htk : t = k
    · subst htk; simp [hSk]
    · simp [htk]
  have hb : boostMass S (bumpWorld w k) b n = boostMass S w b n + b k := by
    unfold boostMass
    rw [← sumTo_point k (b k) n hk, ← sumTo_add]
    apply sumTo_congr
    intro t _
    unfold bumpWorld
    by_cases htk : t = k
    · subst htk; simp [hSk, Nat.add_mul]
    · simp [htk]
  rw [hs, hb, Nat.add_mul, Nat.one_mul]
  by_cases h : boostMass S w b n = suppMass S w n * b i
  · right; omega
  · left; exact h

/-- **Exact `Upper == Lower` grey-box Lemma C++ observability law.** Assume the API hides at
least one outside token and the edit is non-trivial (boosts are not constant on `S`). Then a
closed-API policy (reading the returned logprobs and the normaliser) that locks outside-CE
EXACTLY on every positive world exists IFF every edited support token is observed. -/
theorem greybox_lock_iff_observed (S Obs : Nat → Bool) (b : Nat → Nat) (n : Nat)
    (hb : ∀ t, t < n → S t = true → 0 < b t)
    (hOut : ∃ j, j < n ∧ S j = false ∧ Obs j = false)
    (hVar : ∀ i, i < n → S i = true → ∃ k, k < n ∧ S k = true ∧ b k ≠ b i)
    (hNe : ∃ k, k < n ∧ S k = true) :
    (∃ policy : (Nat → Option Nat) → Nat → Nat × Nat, ∀ (w : Nat → Nat) (q : Nat), 0 < q →
        (∀ t, t < n → 0 < w t) →
        LocksOutside S w b n (policy (observe Obs q w) (q * total w n)).1
          (policy (observe Obs q w) (q * total w n)).2) ↔
      (∀ i, i < n → S i = true → Obs i = true) := by
  constructor
  · intro ⟨policy, hP⟩ i hi hSi
    cases hO : Obs i with
    | true => rfl
    | false =>
      exfalso
      obtain ⟨j, hj, hSj, hOj⟩ := hOut
      obtain ⟨k, hk, hSk, hbk⟩ := hVar i hi hSi
      have hkj : k ≠ j := by intro h; subst h; rw [hSk] at hSj; exact Bool.noConfusion hSj
      let w0 : Nat → Nat := fun t => if t = j then 2 else 1
      have hw0 : ∀ t, t < n → 0 < w0 t := by intro t _; show 0 < (if t = j then 2 else 1); split <;> omega
      have hw0j : w0 j = 2 := by show (if j = j then 2 else 1) = 2; simp
      have hbump : ∀ t, t < n → 0 < bumpWorld w0 k t := by
        intro t ht; unfold bumpWorld; split
        · omega
        · exact hw0 t ht
      have hbumpj : bumpWorld w0 k j = 2 := by
        unfold bumpWorld; simp [Ne.symm hkj, hw0j]
      have shiftPos : ∀ (w : Nat → Nat), (∀ t, t < n → 0 < w t) → w j = 2 →
          ∀ t, t < n → 0 < shiftWorld w i j t := by
        intro w hw hwj t ht
        unfold shiftWorld
        split
        · omega
        · split
          · rename_i h; subst h; omega
          · exact hw t ht
      have finish : ∀ (w : Nat → Nat), (∀ t, t < n → 0 < w t) → w j = 2 →
          boostMass S w b n ≠ suppMass S w n * b i → False := by
        intro w hw hwj hD
        have hobst := (greybox_unobserved_pair_impossible S Obs b w n i j hi hj hSi hO hSj hOj
          (by omega) hD).2.2 policy 1
        exact hobst ⟨hP w 1 (by omega) hw, hP (shiftWorld w i j) 1 (by omega)
          (shiftPos w hw hwj)⟩
      rcases bump_separates S w0 b n i k hk hSk hbk with hD | hD
      · exact finish w0 hw0 hw0j hD
      · exact finish (bumpWorld w0 k) hbump hbumpj hD
  · intro hSub
    obtain ⟨k, hk, hSk⟩ := hNe
    exact ⟨fun o _ => greyPolicy S b n o, fun w q hq hw =>
      greybox_lemma_cpp_exact_of_observed S Obs b w n q hSub hq
        (boostMass_pos S w b n k hk hSk (hw k hk) (hb k hk hSk))⟩

/-! ### Concrete 4-token countermodel (Track-B `F7-B01`) and fix witnesses -/

/-- Support `S = {0, 1}`, top-2 observation `Obs = {0, 2}`, boost `×2` on token 1. -/
def S4 : Nat → Bool := fun t => decide (t < 2)
def Obs4 : Nat → Bool := fun t => decide (t = 0 ∨ t = 2)
def b4 : Nat → Nat := fun t => if t = 1 then 2 else 1
def wWorld1 : Nat → Nat := fun t => if t = 0 then 4 else if t = 1 then 1 else if t = 2 then 5 else 2
def wWorld2 : Nat → Nat := fun t => if t = 0 then 4 else if t = 1 then 2 else if t = 2 then 5 else 1

/-- In both worlds `Obs4` is exactly the top-2 set, and `wWorld2` is the shift of `wWorld1`. -/
theorem obs4_is_top2 :
    (∀ t, t < 4 → Obs4 t = false → wWorld1 t < wWorld1 0 ∧ wWorld1 t < wWorld1 2) ∧
    (∀ t, t < 4 → Obs4 t = false → wWorld2 t < wWorld2 0 ∧ wWorld2 t < wWorld2 2) ∧
    (∀ t, t < 4 → wWorld2 t = shiftWorld wWorld1 1 3 t) := by decide

/-- **Top-k truncation impossibility (concrete).** Hiding support token 1 and outside token 3
leaves identical top-2 logprobs and identical `Z = 12`, and no policy locks both worlds
(required scales are `5/6` and `6/8 = 3/4`). -/
theorem greybox_top_k_truncation_impossible
    (policy : (Nat → Option Nat) → Nat → Nat × Nat) (q : Nat) :
    observe Obs4 q wWorld1 = observe Obs4 q wWorld2 ∧
    total wWorld1 4 = 12 ∧ total wWorld2 4 = 12 ∧
    ¬ (LocksOutside S4 wWorld1 b4 4 (policy (observe Obs4 q wWorld1) (q * 12)).1
          (policy (observe Obs4 q wWorld1) (q * 12)).2 ∧
       LocksOutside S4 wWorld2 b4 4 (policy (observe Obs4 q wWorld2) (q * 12)).1
          (policy (observe Obs4 q wWorld2) (q * 12)).2) := by
  have hobs : observe Obs4 q wWorld1 = observe Obs4 q wWorld2 := by
    funext t
    unfold observe
    by_cases hO : Obs4 t = true
    · have ht : t = 0 ∨ t = 2 := by simpa [Obs4] using hO
      rcases ht with rfl | rfl <;> rfl
    · simp [hO]
  refine ⟨hobs, by decide, by decide, ?_⟩
  intro ⟨⟨hd1, h1⟩, ⟨_, h2⟩⟩
  rw [← hobs] at h2
  generalize policy (observe Obs4 q wWorld1) (q * 12) = r at h1 h2 hd1
  obtain ⟨num, den⟩ := r
  have hb1 : boostMass S4 wWorld1 b4 4 = 6 := by decide
  have hm1 : suppMass S4 wWorld1 4 = 5 := by decide
  have hb2 : boostMass S4 wWorld2 b4 4 = 8 := by decide
  have hm2 : suppMass S4 wWorld2 4 = 6 := by decide
  simp only [hb1, hm1, hb2, hm2] at h1 h2
  omega

/-- Naive drop-in #1 (a hidden support token read as 0): the closed-API policy on the top-2 view
outputs `4/4` instead of `5/6`, and outside token 3 moves from `2/12` to `8/52`: outside-CE drift
is NOT zero. -/
theorem naive_greybox_policy_drifts :
    greyPolicy S4 b4 4 (observe Obs4 1 wWorld1) = (4, 4) ∧
    ¬ LocksOutside S4 wWorld1 b4 4 4 4 ∧
    lcppEdit S4 wWorld1 b4 4 4 3 * total wWorld1 4 ≠
      wWorld1 3 * total (lcppEdit S4 wWorld1 b4 4 4) 4 := by decide

/-- Naive drop-in #2 (raw `logit_bias = d` with no lock, `num = den = 1`): outside token 3
moves from `2/12` to `2/13`, so outside-CE drifts. -/
theorem naive_unlocked_bias_drifts :
    ¬ LocksOutside S4 wWorld1 b4 4 1 1 ∧
    lcppEdit S4 wWorld1 b4 1 1 3 * total wWorld1 4 ≠
      wWorld1 3 * total (lcppEdit S4 wWorld1 b4 1 1) 4 := by decide

/-- Fixed observation set: top-3 covers the support `{0, 1}`. -/
def ObsTop3 : Nat → Bool := fun t => decide (t < 3)

/-- Fix witness #1: `wWorld1` under unknown normaliser `q = 7`: policy `35/42 = 5/6`, exact lock,
outside token 3 keeps probability exactly. -/
theorem w_greybox_fix_witness_1 :
    greyPolicy S4 b4 4 (observe ObsTop3 7 wWorld1) = (35, 42) ∧
    LocksOutside S4 wWorld1 b4 4 35 42 ∧
    lcppEdit S4 wWorld1 b4 35 42 3 * total wWorld1 4 =
      wWorld1 3 * total (lcppEdit S4 wWorld1 b4 35 42) 4 := by decide

/-- Fix witness #2: `wWorld2` under unknown normaliser `q = 13`: policy `78/104 = 3/4`. -/
theorem w_greybox_fix_witness_2 :
    greyPolicy S4 b4 4 (observe ObsTop3 13 wWorld2) = (78, 104) ∧
    LocksOutside S4 wWorld2 b4 4 78 104 ∧
    lcppEdit S4 wWorld2 b4 78 104 3 * total wWorld2 4 =
      wWorld2 3 * total (lcppEdit S4 wWorld2 b4 78 104) 4 := by decide

/-- The general theorem also certifies both fix witnesses for EVERY positive normaliser. -/
theorem w_greybox_fix_general (q : Nat) (hq : 0 < q) :
    LocksOutside S4 wWorld1 b4 4 (greyPolicy S4 b4 4 (observe ObsTop3 q wWorld1)).1
      (greyPolicy S4 b4 4 (observe ObsTop3 q wWorld1)).2 ∧
    LocksOutside S4 wWorld2 b4 4 (greyPolicy S4 b4 4 (observe ObsTop3 q wWorld2)).1
      (greyPolicy S4 b4 4 (observe ObsTop3 q wWorld2)).2 :=
  ⟨greybox_lemma_cpp_exact_of_observed S4 ObsTop3 b4 wWorld1 4 q (by decide) hq (by decide),
   greybox_lemma_cpp_exact_of_observed S4 ObsTop3 b4 wWorld2 4 q (by decide) hq (by decide)⟩

/-! ### Boundary: the hidden outside token cannot be dropped from the obstruction -/

/-- Three tokens, support `{0, 1}`, observed `{0, 2}`: the ONLY hidden token is support token 1. -/
def S3 : Nat → Bool := fun t => decide (t < 2)
def Obs3 : Nat → Bool := fun t => decide (t = 0 ∨ t = 2)
def b3 : Nat → Nat := fun t => if t = 1 then 2 else 1

/-- Complement policy: the hidden support mass is `Z - Σ observed` (normalised logprobs). -/
def complementPolicy (o : Nat → Option Nat) (tot : Nat) : Nat × Nat :=
  let o0 := (o 0).getD 0
  let o1 := tot - o0 - (o 2).getD 0
  (o0 + o1, o0 * 1 + o1 * 2)

theorem complementPolicy_eq (w : Nat → Nat) (q : Nat) :
    complementPolicy (observe Obs3 q w) (q * total w 3) =
      greyPolicy S3 b3 3 (observe (fun _ => true) q w) := by
  have hx : q * total w 3 - q * w 0 - q * w 2 = q * w 1 := by
    simp only [total, sumTo, Nat.zero_add, Nat.mul_add]
    omega
  simp only [complementPolicy, greyPolicy, observe, Obs3, S3, b3, sumTo]
  simp [hx]

/-- **Boundary theorem (Proverbs 30).** With no hidden OUTSIDE token, outside-CE is lockable
exactly even though a support token is hidden: so `greybox_unobserved_pair_impossible` needs both
hidden tokens, and `greybox_lock_iff_observed` needs `hOut`. -/
theorem complement_recovery_boundary (w : Nat → Nat) (q : Nat) (hq : 0 < q) (hw0 : 0 < w 0) :
    Obs3 1 = false ∧
    LocksOutside S3 w b3 3 (complementPolicy (observe Obs3 q w) (q * total w 3)).1
      (complementPolicy (observe Obs3 q w) (q * total w 3)).2 := by
  refine ⟨by decide, ?_⟩
  rw [complementPolicy_eq]
  exact greybox_lemma_cpp_exact_of_observed S3 (fun _ => true) b3 w 3 q
    (fun _ _ _ => rfl) hq (boostMass_pos S3 w b3 3 0 (by decide) (by decide) hw0 (by decide))

/-- Boundary witnesses #1 and #2: two concrete worlds with hidden support token 1 and every
outside token observed, locked exactly by the complement policy. -/
theorem complement_boundary_witnesses :
    complementPolicy (observe Obs3 2 (fun t => if t = 0 then 3 else if t = 1 then 4 else 5))
        (2 * 12) = (14, 22) ∧
    LocksOutside S3 (fun t => if t = 0 then 3 else if t = 1 then 4 else 5) b3 3 14 22 ∧
    complementPolicy (observe Obs3 5 (fun t => if t = 0 then 1 else if t = 1 then 6 else 2))
        (5 * 9) = (35, 65) ∧
    LocksOutside S3 (fun t => if t = 0 then 1 else if t = 1 then 6 else 2) b3 3 35 65 := by
  decide

/-- **Both sides of the iff are inhabited** on the 4-token instance: with the top-2 view
(`Obs4`, support token 1 hidden) NO exact policy exists; with the top-3 view (`ObsTop3`) one
does. The iff's hypotheses are therefore satisfiable, not vacuous. -/
theorem greybox_lock_iff_instances :
    (¬ ∃ policy : (Nat → Option Nat) → Nat → Nat × Nat, ∀ (w : Nat → Nat) (q : Nat), 0 < q →
        (∀ t, t < 4 → 0 < w t) →
        LocksOutside S4 w b4 4 (policy (observe Obs4 q w) (q * total w 4)).1
          (policy (observe Obs4 q w) (q * total w 4)).2) ∧
    (∃ policy : (Nat → Option Nat) → Nat → Nat × Nat, ∀ (w : Nat → Nat) (q : Nat), 0 < q →
        (∀ t, t < 4 → 0 < w t) →
        LocksOutside S4 w b4 4 (policy (observe ObsTop3 q w) (q * total w 4)).1
          (policy (observe ObsTop3 q w) (q * total w 4)).2) := by
  have hb : ∀ t, t < 4 → S4 t = true → 0 < b4 t := by decide
  have hVar : ∀ i, i < 4 → S4 i = true → ∃ k, k < 4 ∧ S4 k = true ∧ b4 k ≠ b4 i := by decide
  have hNe : ∃ k, k < 4 ∧ S4 k = true := ⟨0, by decide⟩
  constructor
  · intro h
    have := (greybox_lock_iff_observed S4 Obs4 b4 4 hb ⟨3, by decide⟩ hVar hNe).1 h 1
      (by decide) (by decide)
    exact absurd this (by decide)
  · exact (greybox_lock_iff_observed S4 ObsTop3 b4 4 hb ⟨3, by decide⟩ hVar hNe).2
      (by decide)

end Jubilee.V9.M37

/-! ## Axiom audit (standard axioms only) -/

#print axioms Jubilee.V9.M37.capability_lattice_strict
#print axioms Jubilee.V9.M37.whitebox_not_logprob_realizable
#print axioms Jubilee.V9.M37.logprob_not_text_realizable
#print axioms Jubilee.V9.M37.blackbox_zero_prompt_steering_impossible
#print axioms Jubilee.V9.M37.whitebox_edit_not_logprob_realizable
#print axioms Jubilee.V9.M37.prefix_injection_costs_tokens
#print axioms Jubilee.V9.M37.tier_T_witnesses
#print axioms Jubilee.V9.M37.tier_L_witnesses
#print axioms Jubilee.V9.M37.tier_W_witnesses
#print axioms Jubilee.V9.M37.topk_tail_unidentifiable
#print axioms Jubilee.V9.M37.topk_tail_unidentifiable_all_k
#print axioms Jubilee.V9.M37.topk_tail_mass_identifiable
#print axioms Jubilee.V9.M37.lock_iff_outside_prob_preserved
#print axioms Jubilee.V9.M37.partition_function_cancels
#print axioms Jubilee.V9.M37.greybox_lemma_cpp_exact_of_observed
#print axioms Jubilee.V9.M37.greybox_zero_outside_drift
#print axioms Jubilee.V9.M37.greybox_unobserved_pair_impossible
#print axioms Jubilee.V9.M37.greybox_lock_iff_observed
#print axioms Jubilee.V9.M37.greybox_top_k_truncation_impossible
#print axioms Jubilee.V9.M37.naive_greybox_policy_drifts
#print axioms Jubilee.V9.M37.naive_unlocked_bias_drifts
#print axioms Jubilee.V9.M37.w_greybox_fix_witness_1
#print axioms Jubilee.V9.M37.w_greybox_fix_witness_2
#print axioms Jubilee.V9.M37.w_greybox_fix_general
#print axioms Jubilee.V9.M37.complement_recovery_boundary
#print axioms Jubilee.V9.M37.complement_boundary_witnesses
#print axioms Jubilee.V9.M37.greybox_lock_iff_instances
#print axioms Jubilee.V9.M37.topk_tail_mass_witnesses
