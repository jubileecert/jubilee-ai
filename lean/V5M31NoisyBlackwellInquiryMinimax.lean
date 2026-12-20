import Init

/-!
# V5-M31 · Noisy-Probe Blackwell Inquiry Minimax & Cost-Heterogeneous Abstention Law

Jubilee AI v5.0 · Operation Complete Horizon · Stage-2 miner V5-M31 (Claude, Pillar 6).

Standalone, `Init` only. No `sorry`, no custom axioms, no `native_decide`, no `implemented_by`.

## Model (everything is in `Nat`; rationals are cleared by an explicit scale)

* hypotheses `h ∈ univ` (blind spots / thresholds), belief = unnormalised integer weights `w h`;
* actions `a ∈ a0 :: acts` with loss `loss a h` (repairs, declarations, "buy the exact answer");
* probe menu `menu`, each probe `q` with its OWN integer price `price q` (cost heterogeneity) and a
  binary answer channel `lik q h y` (likelihood of answer `y` under `h`, scaled by `D`):
  a binary-symmetric probe with error `e / D` has `lik = D - e` on the true answer and `e` on the
  other; a deterministic probe has `D = 1`, `lik ∈ {0,1}`;
* a policy is a finite adaptive tree `Pol` (act, or ask a probe and branch on the answer).

`risk I t d h` is the expected priced loss of policy `t` when the truth is `h`, multiplied by
`D ^ d` (`d` = depth budget), so every quantity stays integral. `bell I d w` is the finite-horizon
posterior Bellman value ("potential") of belief `w`.

## What is proved (the general part holds for EVERY finite instance)

* `bellman_lower_bound`   : every legal policy of depth `≤ d` costs at least `bell I d w`;
* `bellman_attained`      : some legal policy of depth `≤ d` costs exactly `bell I d w`;
* `bellman_upper_eq_lower`: Upper == Lower (both of the above);
* `minimax_lower`, `mixture_minimax_lower`, `equalizer_minimax` : worst-hypothesis risk of every
  deterministic or randomised (finite mixture) policy is at least the uniform Bayes value; an
  equalizer attaining it is exactly minimax;
* `abstain_iff`, `abstain_iff_bell` : exact NECESSARY-AND-SUFFICIENT, menu-dependent abstention
  criterion with heterogeneous prices and noisy or deterministic probes;
* `myopic_necessary`      : the one-step (myopic) test is necessary for abstention;
* `floor_sufficient`      : a closed-form sufficient test (noisy, heterogeneous generalisation of
  the Stage-1 `high_cost_abstention`);
* `bell_stable`           : a probe that cannot move the belief has zero value at every horizon.

## Concrete, non-vacuous witnesses (`decide`, kernel-checked)

* `noisy2_minimax_eps5`   : horizon-3 BSC(1/5), price 1/2, exact answer 3, miss 12: exact minimax
  risk 301/125 (scaled 602), attained by the equalizer `pi301` on BOTH truths, with expected probe
  count 58/25 and error 13/125;
* `noisy2_minimax_eps10`  : same at BSC(1/10): exact minimax risk 713/500;
* `nonmyopic_continuation`: at prior 87/100 the one-step rule (including the exact purchase) says
  stop, the two-step Bellman law says continue;
* `stage1_one_step_correction`: at posterior 4/5 a one-step rule that may buy the exact answer
  already CONTINUES (97/50 < 12/5); "stop" holds only for a MAP-only one-step rule (29/10 > 12/5);
* `xor_myopic_insufficient`, `weak_probe_abstains`, `menu_and_price_flip` : both one-sided tests are
  strictly lossy, and abstention depends on the menu and on one probe's price;
* `floor_sufficient_realised` : all hypotheses of `floor_sufficient` hold on a noisy instance;
* `garbling_order_instance`  : Blackwell order on the instance: BSC(1/10) ≤ BSC(1/5) ≤ BSC(1/2),
  and BSC(1/2) has exactly zero value.
-/

namespace V5M31

/-! ## 1. Finite sums, minima and maxima over lists -/

/-- Sum of `f` over a list. -/
def sumOver {α : Type} (l : List α) (f : α → Nat) : Nat :=
  l.foldr (fun x acc => f x + acc) 0

@[simp] theorem sumOver_nil {α : Type} (f : α → Nat) : sumOver [] f = 0 := rfl

@[simp] theorem sumOver_cons {α : Type} (x : α) (l : List α) (f : α → Nat) :
    sumOver (x :: l) f = f x + sumOver l f := rfl

@[simp] theorem sumOver_zero {α : Type} (l : List α) : sumOver l (fun _ => 0) = 0 := by
  induction l with
  | nil => rfl
  | cons x l ih => rw [sumOver_cons, ih]

theorem sumOver_congr {α : Type} (l : List α) (f g : α → Nat) (h : ∀ x ∈ l, f x = g x) :
    sumOver l f = sumOver l g := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    rw [sumOver_cons, sumOver_cons, h x (by simp), ih (fun y hy => h y (by simp [hy]))]

theorem sumOver_add {α : Type} (l : List α) (f g : α → Nat) :
    sumOver l (fun x => f x + g x) = sumOver l f + sumOver l g := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    rw [sumOver_cons, sumOver_cons, sumOver_cons, ih]
    omega

theorem sumOver_mul_left {α : Type} (l : List α) (c : Nat) (f : α → Nat) :
    sumOver l (fun x => c * f x) = c * sumOver l f := by
  induction l with
  | nil => simp
  | cons x l ih => rw [sumOver_cons, sumOver_cons, ih, Nat.mul_add]

theorem sumOver_le {α : Type} (l : List α) (f g : α → Nat) (h : ∀ x ∈ l, f x ≤ g x) :
    sumOver l f ≤ sumOver l g := by
  induction l with
  | nil => exact Nat.le_refl 0
  | cons x l ih =>
    rw [sumOver_cons, sumOver_cons]
    exact Nat.add_le_add (h x (by simp)) (ih (fun y hy => h y (by simp [hy])))

/-- Finite Fubini: two list sums commute. -/
theorem sumOver_comm {α β : Type} (l₁ : List α) (l₂ : List β) (g : α → β → Nat) :
    sumOver l₁ (fun x => sumOver l₂ (fun y => g x y)) =
      sumOver l₂ (fun y => sumOver l₁ (fun x => g x y)) := by
  induction l₁ with
  | nil => simp
  | cons x l ih =>
    simp only [sumOver_cons]
    rw [ih, sumOver_add]

/-- Maximum of `f` over a list (`0` on the empty list). -/
def maxOver {α : Type} (l : List α) (f : α → Nat) : Nat :=
  l.foldr (fun x acc => max (f x) acc) 0

theorem sumOver_le_len_mul_max {α : Type} (l : List α) (f : α → Nat) :
    sumOver l f ≤ l.length * maxOver l f := by
  induction l with
  | nil => exact Nat.le_refl 0
  | cons x l ih =>
    rw [sumOver_cons, List.length_cons, Nat.succ_mul]
    have h1 : l.length * maxOver l f ≤ l.length * max (f x) (maxOver l f) :=
      Nat.mul_le_mul_left _ (Nat.le_max_right _ _)
    have h2 : f x ≤ max (f x) (maxOver l f) := Nat.le_max_left _ _
    have h3 : maxOver (x :: l) f = max (f x) (maxOver l f) := rfl
    rw [h3]
    omega

theorem le_maxOver {α : Type} (l : List α) (f : α → Nat) : ∀ x ∈ l, f x ≤ maxOver l f := by
  induction l with
  | nil => intro x hx; simp at hx
  | cons y l ih =>
    intro x hx
    have h3 : maxOver (y :: l) f = max (f y) (maxOver l f) := rfl
    rw [h3]
    rcases List.mem_cons.mp hx with h | h
    · subst h; exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih x h) (Nat.le_max_right _ _)

/-- Least value of `f` over the nonempty action menu `a0 :: acts`. -/
def least (f : Nat → Nat) (a0 : Nat) : List Nat → Nat
  | [] => f a0
  | a :: as => min (f a) (least f a0 as)

theorem least_le (f : Nat → Nat) (a0 : Nat) :
    ∀ (acts : List Nat) (a : Nat), a ∈ a0 :: acts → least f a0 acts ≤ f a
  | [], a, ha => by
    have h : a = a0 := by simpa using ha
    subst h
    exact Nat.le_refl _
  | b :: bs, a, ha => by
    show min (f b) (least f a0 bs) ≤ f a
    rcases List.mem_cons.mp ha with h | h
    · rw [h]
      exact Nat.le_trans (Nat.min_le_right _ _) (least_le f a0 bs a0 (by simp))
    · rcases List.mem_cons.mp h with h' | h'
      · subst h'
        exact Nat.min_le_left _ _
      · exact Nat.le_trans (Nat.min_le_right _ _) (least_le f a0 bs a (by simp [h']))

theorem least_attained (f : Nat → Nat) (a0 : Nat) :
    ∀ acts : List Nat, ∃ a ∈ a0 :: acts, least f a0 acts = f a
  | [] => ⟨a0, by simp, rfl⟩
  | b :: bs => by
    obtain ⟨a, ha, he⟩ := least_attained f a0 bs
    show ∃ c ∈ a0 :: b :: bs, min (f b) (least f a0 bs) = f c
    by_cases hle : f b ≤ least f a0 bs
    · exact ⟨b, by simp, Nat.min_eq_left hle⟩
    · refine ⟨a, ?_, ?_⟩
      · rcases List.mem_cons.mp ha with h | h
        · simp [h]
        · simp [h]
      · rw [Nat.min_eq_right (by omega), he]

/-- `min` of `g` over a probe list, starting from a `base` (the stop option). -/
def minFold (g : Nat → Nat) (base : Nat) : List Nat → Nat
  | [] => base
  | q :: qs => min (g q) (minFold g base qs)

theorem minFold_le_base (g : Nat → Nat) (base : Nat) : ∀ l, minFold g base l ≤ base
  | [] => Nat.le_refl _
  | _ :: qs => Nat.le_trans (Nat.min_le_right _ _) (minFold_le_base g base qs)

theorem minFold_le_mem (g : Nat → Nat) (base : Nat) :
    ∀ (l : List Nat) (q : Nat), q ∈ l → minFold g base l ≤ g q
  | [], q, hq => by simp at hq
  | r :: rs, q, hq => by
    show min (g r) (minFold g base rs) ≤ g q
    rcases List.mem_cons.mp hq with h | h
    · subst h; exact Nat.min_le_left _ _
    · exact Nat.le_trans (Nat.min_le_right _ _) (minFold_le_mem g base rs q h)

theorem minFold_cases (g : Nat → Nat) (base : Nat) :
    ∀ l : List Nat, minFold g base l = base ∨ ∃ q ∈ l, minFold g base l = g q
  | [] => Or.inl rfl
  | r :: rs => by
    show min (g r) (minFold g base rs) = base ∨ ∃ q ∈ r :: rs, min (g r) (minFold g base rs) = g q
    by_cases hle : g r ≤ minFold g base rs
    · exact Or.inr ⟨r, by simp, Nat.min_eq_left hle⟩
    · rw [Nat.min_eq_right (by omega)]
      rcases minFold_cases g base rs with h | ⟨q, hq, h⟩
      · exact Or.inl h
      · exact Or.inr ⟨q, by simp [hq], h⟩

theorem minFold_eq_base (g : Nat → Nat) (base : Nat) :
    ∀ l : List Nat, (∀ q ∈ l, base ≤ g q) → minFold g base l = base
  | [], _ => rfl
  | r :: rs, h => by
    show min (g r) (minFold g base rs) = base
    rw [minFold_eq_base g base rs (fun q hq => h q (by simp [hq]))]
    exact Nat.min_eq_right (h r (by simp))

/-! ## 2. Instances, policies, priced risk and the Bellman potential -/

/-- A finite inquiry instance. All quantities are natural numbers; see the module docstring. -/
structure Inst where
  univ  : List Nat
  a0    : Nat
  acts  : List Nat
  menu  : List Nat
  D     : Nat
  lik   : Nat → Nat → Bool → Nat
  price : Nat → Nat
  loss  : Nat → Nat → Nat

/-- Finite adaptive inquiry policies: act now, or ask probe `q` and branch on the answer
(`true` branch first). -/
inductive Pol where
  | act : Nat → Pol
  | ask : Nat → Pol → Pol → Pol

/-- Number of probes on the longest branch. -/
def Pol.depth : Pol → Nat
  | .act _ => 0
  | .ask _ t f => max (Pol.depth t) (Pol.depth f) + 1

/-- A policy is legal if every probe is on the menu and every action is allowed. -/
def Pol.Legal (I : Inst) : Pol → Prop
  | .act a => a ∈ I.a0 :: I.acts
  | .ask q t f => q ∈ I.menu ∧ Pol.Legal I t ∧ Pol.Legal I f

/-- Expected priced loss of policy `t` under truth `h`, scaled by `D ^ d` (`d` = depth budget). -/
def risk (I : Inst) : Pol → Nat → Nat → Nat
  | .act a, d, h => I.D ^ d * I.loss a h
  | .ask q t f, d + 1, h =>
      I.D ^ (d + 1) * I.price q + I.lik q h true * risk I t d h + I.lik q h false * risk I f d h
  | .ask _ _ _, 0, _ => 0

/-- Bayes cost of policy `t` at belief `w` (linear in `w`). -/
def cost (I : Inst) (d : Nat) (t : Pol) (w : Nat → Nat) : Nat :=
  sumOver I.univ (fun h => w h * risk I t d h)

/-- Total belief mass. -/
def mass (I : Inst) (w : Nat → Nat) : Nat := sumOver I.univ w

/-- Posterior (unnormalised) after answer `y` to probe `q`. -/
def child (I : Inst) (w : Nat → Nat) (q : Nat) (y : Bool) : Nat → Nat :=
  fun h => w h * I.lik q h y

/-- Loss mass of acting with `a` now. -/
def actLoss (I : Inst) (w : Nat → Nat) (a : Nat) : Nat :=
  sumOver I.univ (fun h => w h * I.loss a h)

/-- Bayes risk of acting now (best action). -/
def stopR (I : Inst) (w : Nat → Nat) : Nat := least (actLoss I w) I.a0 I.acts

/-- Perfect-information floor: every hypothesis repaired optimally. -/
def floorR (I : Inst) (w : Nat → Nat) : Nat :=
  sumOver I.univ (fun h => w h * least (fun a => I.loss a h) I.a0 I.acts)

/-- Finite-horizon posterior Bellman value (the potential), scaled by `D ^ d`. -/
def bell (I : Inst) : Nat → (Nat → Nat) → Nat
  | 0, w => stopR I w
  | d + 1, w =>
      minFold (fun q => I.D ^ (d + 1) * I.price q * mass I w
                + bell I d (child I w q true) + bell I d (child I w q false))
        (I.D ^ (d + 1) * stopR I w) I.menu

/-- Value of asking `q` first and continuing optimally with budget `d`. -/
def pv (I : Inst) (d : Nat) (w : Nat → Nat) (q : Nat) : Nat :=
  I.D ^ (d + 1) * I.price q * mass I w + bell I d (child I w q true) + bell I d (child I w q false)

theorem bell_succ (I : Inst) (d : Nat) (w : Nat → Nat) :
    bell I (d + 1) w = minFold (pv I d w) (I.D ^ (d + 1) * stopR I w) I.menu := rfl

/-! ## 3. Algebra of the priced cost -/

theorem expand3 (w A B r C s : Nat) :
    w * (A + B * r + C * s) = A * w + w * B * r + w * C * s := by
  rw [Nat.mul_add, Nat.mul_add, Nat.mul_comm w A, Nat.mul_assoc w B r, Nat.mul_assoc w C s]

theorem cost_act (I : Inst) (d a : Nat) (w : Nat → Nat) :
    cost I d (.act a) w = I.D ^ d * actLoss I w a := by
  unfold cost actLoss
  rw [← sumOver_mul_left]
  apply sumOver_congr
  intro h _
  simp only [risk]
  exact Nat.mul_left_comm _ _ _

theorem cost_ask (I : Inst) (d q : Nat) (t f : Pol) (w : Nat → Nat) :
    cost I (d + 1) (.ask q t f) w =
      I.D ^ (d + 1) * I.price q * mass I w + cost I d t (child I w q true)
        + cost I d f (child I w q false) := by
  unfold cost mass child
  rw [← sumOver_mul_left, ← sumOver_add, ← sumOver_add]
  apply sumOver_congr
  intro h _
  simp only [risk]
  exact expand3 _ _ _ _ _ _

/-! ## 4. Upper == Lower: the Bellman potential is a lower bound and is attained -/

theorem bell_le_stop (I : Inst) : ∀ (d : Nat) (w : Nat → Nat), bell I d w ≤ I.D ^ d * stopR I w
  | 0, w => by
    show stopR I w ≤ I.D ^ 0 * stopR I w
    rw [Nat.pow_zero, Nat.one_mul]
    exact Nat.le_refl _
  | d + 1, w => minFold_le_base _ _ _

/-- **Potential-function lower bound.** No legal policy of depth `≤ d` (any prior, any binary
channel, any heterogeneous prices) has Bayes cost below the Bellman potential. -/
theorem bellman_lower_bound (I : Inst) :
    ∀ (t : Pol) (d : Nat) (w : Nat → Nat), Pol.depth t ≤ d → Pol.Legal I t →
      bell I d w ≤ cost I d t w := by
  intro t
  induction t with
  | act a =>
    intro d w _ hl
    rw [cost_act]
    exact Nat.le_trans (bell_le_stop I d w)
      (Nat.mul_le_mul_left _ (least_le (actLoss I w) I.a0 I.acts a hl))
  | ask q t f iht ihf =>
    intro d w hd hl
    cases d with
    | zero =>
      have hd' : max (Pol.depth t) (Pol.depth f) + 1 ≤ 0 := hd
      omega
    | succ d =>
      have hd' : max (Pol.depth t) (Pol.depth f) + 1 ≤ d + 1 := hd
      have htd : Pol.depth t ≤ d :=
        Nat.le_trans (Nat.le_max_left _ _) (Nat.le_of_succ_le_succ hd')
      have hfd : Pol.depth f ≤ d :=
        Nat.le_trans (Nat.le_max_right _ _) (Nat.le_of_succ_le_succ hd')
      obtain ⟨hq, ht, hf⟩ := hl
      rw [cost_ask, bell_succ]
      refine Nat.le_trans (minFold_le_mem _ _ _ q hq) ?_
      unfold pv
      exact Nat.add_le_add (Nat.add_le_add_left (iht d _ htd ht) _) (ihf d _ hfd hf)

/-- **Attainability.** The Bellman argmin policy reaches the potential exactly. -/
theorem bellman_attained (I : Inst) :
    ∀ (d : Nat) (w : Nat → Nat), ∃ t : Pol,
      Pol.depth t ≤ d ∧ Pol.Legal I t ∧ cost I d t w = bell I d w := by
  intro d
  induction d with
  | zero =>
    intro w
    obtain ⟨a, ha, he⟩ := least_attained (actLoss I w) I.a0 I.acts
    refine ⟨.act a, Nat.le_refl 0, ha, ?_⟩
    rw [cost_act, Nat.pow_zero, Nat.one_mul]
    exact he.symm
  | succ d ih =>
    intro w
    rcases minFold_cases (pv I d w) (I.D ^ (d + 1) * stopR I w) I.menu with hb | ⟨q, hq, hb⟩
    · obtain ⟨a, ha, he⟩ := least_attained (actLoss I w) I.a0 I.acts
      refine ⟨.act a, Nat.zero_le _, ha, ?_⟩
      rw [cost_act, bell_succ, hb]
      show I.D ^ (d + 1) * actLoss I w a = I.D ^ (d + 1) * least (actLoss I w) I.a0 I.acts
      rw [he]
    · obtain ⟨t1, h1d, h1l, h1c⟩ := ih (child I w q true)
      obtain ⟨f1, h2d, h2l, h2c⟩ := ih (child I w q false)
      refine ⟨.ask q t1 f1, ?_, ⟨hq, h1l, h2l⟩, ?_⟩
      · exact Nat.succ_le_succ (Nat.max_le.mpr ⟨h1d, h2d⟩)
      · rw [cost_ask, h1c, h2c, bell_succ, hb]
        rfl

/-- **Upper == Lower.** The Bellman potential is simultaneously a lower bound for every legal
policy and the cost of a constructed legal policy, for every instance (noisy or deterministic,
heterogeneous prices, any prior, any horizon). -/
theorem bellman_upper_eq_lower (I : Inst) (d : Nat) (w : Nat → Nat) :
    (∀ t : Pol, Pol.depth t ≤ d → Pol.Legal I t → bell I d w ≤ cost I d t w) ∧
      ∃ t : Pol, Pol.depth t ≤ d ∧ Pol.Legal I t ∧ cost I d t w = bell I d w :=
  ⟨fun t hd hl => bellman_lower_bound I t d w hd hl, bellman_attained I d w⟩

/-! ## 5. Minimax: averaging, randomised mixtures and equalizers -/

/-- Uniform (unnormalised) prior. -/
def ones : Nat → Nat := fun _ => 1

/-- Worst-hypothesis scaled risk of a policy. -/
def maxRisk (I : Inst) (d : Nat) (t : Pol) : Nat := maxOver I.univ (fun h => risk I t d h)

theorem cost_ones (I : Inst) (d : Nat) (t : Pol) :
    cost I d t ones = sumOver I.univ (fun h => risk I t d h) := by
  unfold cost ones
  apply sumOver_congr
  intro h _
  exact Nat.one_mul _

/-- Every deterministic policy has worst-case risk at least the uniform Bayes value (averaged). -/
theorem minimax_lower (I : Inst) (d : Nat) (t : Pol) (hd : Pol.depth t ≤ d)
    (hl : Pol.Legal I t) : bell I d ones ≤ I.univ.length * maxRisk I d t := by
  have h1 := bellman_lower_bound I t d ones hd hl
  rw [cost_ones] at h1
  exact Nat.le_trans h1 (sumOver_le_len_mul_max _ _)

/-- Randomised policies: any finite mixture `Σ λⱼ tⱼ` (integer weights) has worst-case mixed risk
at least the uniform Bayes value. -/
theorem mixture_minimax_lower (I : Inst) (d : Nat) (mix : List (Nat × Pol))
    (hmix : ∀ p ∈ mix, Pol.depth p.2 ≤ d ∧ Pol.Legal I p.2) :
    sumOver mix (fun p => p.1) * bell I d ones ≤
      I.univ.length * maxOver I.univ (fun h => sumOver mix (fun p => p.1 * risk I p.2 d h)) := by
  have step1 : sumOver mix (fun p => p.1) * bell I d ones =
      sumOver mix (fun p => p.1 * bell I d ones) := by
    rw [Nat.mul_comm, ← sumOver_mul_left]
    apply sumOver_congr
    intro p _
    exact Nat.mul_comm _ _
  have step2 : sumOver mix (fun p => p.1 * bell I d ones) ≤
      sumOver mix (fun p => p.1 * sumOver I.univ (fun h => risk I p.2 d h)) := by
    apply sumOver_le
    intro p hp
    have hb := bellman_lower_bound I p.2 d ones (hmix p hp).1 (hmix p hp).2
    rw [cost_ones] at hb
    exact Nat.mul_le_mul_left _ hb
  have step3 : sumOver mix (fun p => p.1 * sumOver I.univ (fun h => risk I p.2 d h)) =
      sumOver I.univ (fun h => sumOver mix (fun p => p.1 * risk I p.2 d h)) := by
    rw [← sumOver_comm]
    apply sumOver_congr
    intro p _
    rw [sumOver_mul_left]
  rw [step1]
  exact Nat.le_trans step2 (step3 ▸ sumOver_le_len_mul_max _ _)

/-- **Equalizer certificate.** If the uniform Bayes value equals `|univ| · r` and policy `π`
has worst-case risk `r`, then `π` is exactly minimax among all legal policies of depth `≤ d`. -/
theorem equalizer_minimax (I : Inst) (d : Nat) (π : Pol) (r : Nat)
    (hval : bell I d ones = I.univ.length * r) (hπ : maxRisk I d π = r)
    (hpos : 0 < I.univ.length) :
    ∀ t : Pol, Pol.depth t ≤ d → Pol.Legal I t → maxRisk I d π ≤ maxRisk I d t := by
  intro t hd hl
  have h := minimax_lower I d t hd hl
  rw [hval] at h
  rw [hπ]
  exact Nat.le_of_mul_le_mul_left h hpos

/-! ## 6. The exact, menu-dependent abstention law -/

/-- Acting now is optimal among ALL legal policies of depth `≤ d`. -/
def AbstainOpt (I : Inst) (d : Nat) (w : Nat → Nat) : Prop :=
  ∀ t : Pol, Pol.depth t ≤ d → Pol.Legal I t → I.D ^ d * stopR I w ≤ cost I d t w

/-- **Exact necessary-and-sufficient abstention criterion** (menu dependent, heterogeneous
prices, noisy or deterministic probes): abstaining is optimal against every adaptive tree of
depth `≤ d + 1` iff no menu probe, followed by an optimal continuation, beats acting now. -/
theorem abstain_iff (I : Inst) (d : Nat) (w : Nat → Nat) :
    AbstainOpt I (d + 1) w ↔ ∀ q ∈ I.menu, I.D ^ (d + 1) * stopR I w ≤ pv I d w q := by
  constructor
  · intro h q hq
    obtain ⟨t1, h1d, h1l, h1c⟩ := bellman_attained I d (child I w q true)
    obtain ⟨f1, h2d, h2l, h2c⟩ := bellman_attained I d (child I w q false)
    have hx := h (.ask q t1 f1) (Nat.succ_le_succ (Nat.max_le.mpr ⟨h1d, h2d⟩)) ⟨hq, h1l, h2l⟩
    rw [cost_ask, h1c, h2c] at hx
    exact hx
  · intro h t hd hl
    cases t with
    | act a =>
      rw [cost_act]
      exact Nat.mul_le_mul_left _ (least_le (actLoss I w) I.a0 I.acts a hl)
    | ask q t1 f1 =>
      have hd' : max (Pol.depth t1) (Pol.depth f1) + 1 ≤ d + 1 := hd
      have htd : Pol.depth t1 ≤ d :=
        Nat.le_trans (Nat.le_max_left _ _) (Nat.le_of_succ_le_succ hd')
      have hfd : Pol.depth f1 ≤ d :=
        Nat.le_trans (Nat.le_max_right _ _) (Nat.le_of_succ_le_succ hd')
      obtain ⟨hq, ht, hf⟩ := hl
      rw [cost_ask]
      refine Nat.le_trans (h q hq) ?_
      unfold pv
      exact Nat.add_le_add
        (Nat.add_le_add_left (bellman_lower_bound I t1 d _ htd ht) _)
        (bellman_lower_bound I f1 d _ hfd hf)

/-- Abstention is optimal at budget `d` iff the Bellman potential equals the stop value. -/
theorem abstain_iff_bell (I : Inst) (d : Nat) (w : Nat → Nat) :
    AbstainOpt I d w ↔ bell I d w = I.D ^ d * stopR I w := by
  constructor
  · intro h
    obtain ⟨t, hd, hl, hc⟩ := bellman_attained I d w
    have h1 := h t hd hl
    rw [hc] at h1
    exact Nat.le_antisymm (bell_le_stop I d w) h1
  · intro h t hd hl
    rw [← h]
    exact bellman_lower_bound I t d w hd hl

theorem pow_pos' (D : Nat) (hD : 0 < D) : ∀ n : Nat, 0 < D ^ n
  | 0 => by rw [Nat.pow_zero]; exact Nat.zero_lt_one
  | n + 1 => by rw [Nat.pow_succ]; exact Nat.mul_pos (pow_pos' D hD n) hD

theorem cancel_helper (P D S c M x y : Nat) (hP : 0 < P)
    (h : P * D * S ≤ P * D * c * M + P * x + P * y) : D * S ≤ D * c * M + x + y := by
  refine Nat.le_of_mul_le_mul_left ?_ hP
  rw [Nat.mul_add, Nat.mul_add]
  simp only [Nat.mul_assoc] at h ⊢
  exact h

/-- **Myopic test is necessary.** If abstaining is optimal over all trees of depth `≤ d + 1`,
then no single probe followed by acting beats acting now. -/
theorem myopic_necessary (I : Inst) (hD : 0 < I.D) (d : Nat) (w : Nat → Nat)
    (h : AbstainOpt I (d + 1) w) :
    ∀ q ∈ I.menu, I.D * stopR I w ≤
      I.D * I.price q * mass I w + stopR I (child I w q true) + stopR I (child I w q false) := by
  intro q hq
  have h1 := (abstain_iff I d w).mp h q hq
  unfold pv at h1
  have ht := bell_le_stop I d (child I w q true)
  have hf := bell_le_stop I d (child I w q false)
  have h2 : I.D ^ (d + 1) * stopR I w ≤ I.D ^ (d + 1) * I.price q * mass I w
      + I.D ^ d * stopR I (child I w q true) + I.D ^ d * stopR I (child I w q false) :=
    Nat.le_trans h1 (Nat.add_le_add (Nat.add_le_add_left ht _) hf)
  rw [Nat.pow_succ] at h2
  exact cancel_helper _ _ _ _ _ _ _ (pow_pos' I.D hD d) h2

/-- The probe channel is normalised on the menu (likelihoods of the two answers sum to `D`). -/
def Normalized (I : Inst) : Prop :=
  ∀ q ∈ I.menu, ∀ h : Nat, I.lik q h true + I.lik q h false = I.D

theorem risk_ge_floor (I : Inst) (hN : Normalized I) :
    ∀ (t : Pol) (d h : Nat), Pol.depth t ≤ d → Pol.Legal I t →
      I.D ^ d * least (fun a => I.loss a h) I.a0 I.acts ≤ risk I t d h := by
  intro t
  induction t with
  | act a =>
    intro d h _ hl
    simp only [risk]
    exact Nat.mul_le_mul_left _ (least_le (fun a => I.loss a h) I.a0 I.acts a hl)
  | ask q t f iht ihf =>
    intro d h hd hl
    cases d with
    | zero =>
      have hd' : max (Pol.depth t) (Pol.depth f) + 1 ≤ 0 := hd
      omega
    | succ d =>
      have hd' : max (Pol.depth t) (Pol.depth f) + 1 ≤ d + 1 := hd
      have htd : Pol.depth t ≤ d :=
        Nat.le_trans (Nat.le_max_left _ _) (Nat.le_of_succ_le_succ hd')
      have hfd : Pol.depth f ≤ d :=
        Nat.le_trans (Nat.le_max_right _ _) (Nat.le_of_succ_le_succ hd')
      obtain ⟨hq, ht, hf⟩ := hl
      simp only [risk]
      have e1 := Nat.mul_le_mul_left (I.lik q h true) (iht d h htd ht)
      have e2 := Nat.mul_le_mul_left (I.lik q h false) (ihf d h hfd hf)
      have hn := hN q hq h
      have e3 : I.D ^ (d + 1) * least (fun a => I.loss a h) I.a0 I.acts =
          I.lik q h true * (I.D ^ d * least (fun a => I.loss a h) I.a0 I.acts)
            + I.lik q h false * (I.D ^ d * least (fun a => I.loss a h) I.a0 I.acts) := by
        rw [← Nat.add_mul, hn, Nat.pow_succ, Nat.mul_comm (I.D ^ d) I.D, Nat.mul_assoc]
      omega

theorem risk_ask_ge (I : Inst) (hN : Normalized I) (q : Nat) (t f : Pol) (d h : Nat)
    (hd : Pol.depth (.ask q t f) ≤ d + 1) (hl : Pol.Legal I (.ask q t f)) :
    I.D ^ (d + 1) * (I.price q + least (fun a => I.loss a h) I.a0 I.acts) ≤
      risk I (.ask q t f) (d + 1) h := by
  have hd' : max (Pol.depth t) (Pol.depth f) + 1 ≤ d + 1 := hd
  have htd : Pol.depth t ≤ d := Nat.le_trans (Nat.le_max_left _ _) (Nat.le_of_succ_le_succ hd')
  have hfd : Pol.depth f ≤ d := Nat.le_trans (Nat.le_max_right _ _) (Nat.le_of_succ_le_succ hd')
  obtain ⟨hq, ht, hf⟩ := hl
  have e1 := Nat.mul_le_mul_left (I.lik q h true) (risk_ge_floor I hN t d h htd ht)
  have e2 := Nat.mul_le_mul_left (I.lik q h false) (risk_ge_floor I hN f d h hfd hf)
  have hn := hN q hq h
  have e3 : I.D ^ (d + 1) * least (fun a => I.loss a h) I.a0 I.acts =
      I.lik q h true * (I.D ^ d * least (fun a => I.loss a h) I.a0 I.acts)
        + I.lik q h false * (I.D ^ d * least (fun a => I.loss a h) I.a0 I.acts) := by
    rw [← Nat.add_mul, hn, Nat.pow_succ, Nat.mul_comm (I.D ^ d) I.D, Nat.mul_assoc]
  simp only [risk]
  rw [Nat.mul_add]
  omega

theorem alg2 (w P c f : Nat) : w * (P * (c + f)) = P * (c * w + w * f) := by
  rw [Nat.mul_add P c f, Nat.mul_add w (P * c) (P * f), Nat.mul_add P (c * w) (w * f),
    Nat.mul_left_comm w P c, Nat.mul_left_comm w P f, Nat.mul_comm w c]

/-- **Closed-form sufficient test** (noisy channels, heterogeneous prices, every horizon):
if every menu probe's price times the mass is at least the gap between acting now and the
perfect-information floor, abstaining is optimal against every adaptive tree of any depth.
This generalises the Stage-1 deterministic, single-price `high_cost_abstention`. -/
theorem floor_sufficient (I : Inst) (hN : Normalized I) (w : Nat → Nat)
    (hc : ∀ q ∈ I.menu, stopR I w ≤ I.price q * mass I w + floorR I w) :
    ∀ d : Nat, AbstainOpt I d w := by
  intro d t hd hl
  cases t with
  | act a =>
    rw [cost_act]
    exact Nat.mul_le_mul_left _ (least_le (actLoss I w) I.a0 I.acts a hl)
  | ask q t1 f1 =>
    cases d with
    | zero =>
      have hd' : max (Pol.depth t1) (Pol.depth f1) + 1 ≤ 0 := hd
      omega
    | succ d =>
      have hq : q ∈ I.menu := hl.1
      have hsum : sumOver I.univ (fun h => w h *
            (I.D ^ (d + 1) * (I.price q + least (fun a => I.loss a h) I.a0 I.acts)))
          ≤ cost I (d + 1) (.ask q t1 f1) w := by
        unfold cost
        apply sumOver_le
        intro h _
        exact Nat.mul_le_mul_left _ (risk_ask_ge I hN q t1 f1 d h hd hl)
      have hrw : sumOver I.univ (fun h => w h *
            (I.D ^ (d + 1) * (I.price q + least (fun a => I.loss a h) I.a0 I.acts)))
          = I.D ^ (d + 1) * (I.price q * mass I w + floorR I w) := by
        rw [sumOver_congr _ _ (fun h => I.D ^ (d + 1) *
              (I.price q * w h + w h * least (fun a => I.loss a h) I.a0 I.acts))
              (fun h _ => alg2 _ _ _ _)]
        rw [sumOver_mul_left, sumOver_add, sumOver_mul_left]
        rfl
      rw [hrw] at hsum
      exact Nat.le_trans (Nat.mul_le_mul_left _ (hc q hq)) hsum

/-! ## 7. Probes that cannot move the belief are worthless at every horizon -/

theorem actLoss_congr (I : Inst) (w w' : Nat → Nat) (h : ∀ x ∈ I.univ, w x = w' x) (a : Nat) :
    actLoss I w a = actLoss I w' a := by
  unfold actLoss
  exact sumOver_congr _ _ _ (fun x hx => by rw [h x hx])

theorem stopR_congr (I : Inst) (w w' : Nat → Nat) (h : ∀ x ∈ I.univ, w x = w' x) :
    stopR I w = stopR I w' := by
  unfold stopR
  have : actLoss I w = actLoss I w' := funext (actLoss_congr I w w' h)
  rw [this]

theorem bell_congr (I : Inst) :
    ∀ (d : Nat) (w w' : Nat → Nat), (∀ x ∈ I.univ, w x = w' x) → bell I d w = bell I d w'
  | 0, w, w', h => stopR_congr I w w' h
  | d + 1, w, w', h => by
    rw [bell_succ, bell_succ, stopR_congr I w w' h]
    have hm : mass I w = mass I w' := sumOver_congr _ _ _ h
    have hpv : pv I d w = pv I d w' := by
      funext q
      unfold pv
      rw [hm, bell_congr I d (child I w q true) (child I w' q true)
            (fun x hx => by unfold child; rw [h x hx]),
          bell_congr I d (child I w q false) (child I w' q false)
            (fun x hx => by unfold child; rw [h x hx])]
    rw [hpv]

/-- **Zero value of non-informative probes.** For a deterministic menu (`D = 1`), if every menu
probe leaves the belief unchanged on one of its branches, no tree of any depth beats acting now. -/
theorem bell_stable (I : Inst) (hD : I.D = 1) (w : Nat → Nat)
    (hs : ∀ q ∈ I.menu, (∀ x ∈ I.univ, child I w q true x = w x) ∨
                         (∀ x ∈ I.univ, child I w q false x = w x)) :
    ∀ d : Nat, bell I d w = stopR I w
  | 0 => rfl
  | d + 1 => by
    rw [bell_succ, hD, Nat.one_pow, Nat.one_mul]
    apply minFold_eq_base
    intro q hq
    unfold pv
    rw [hD, Nat.one_pow, Nat.one_mul]
    rcases hs q hq with h | h
    · rw [bell_congr I d _ w h, bell_stable I hD w hs d]
      omega
    · rw [bell_congr I d _ w h, bell_stable I hD w hs d]
      omega

/-! ## 8. Concrete instance A — noisy two-point inquiry (the Stage-1 `noisy` channel)

Two equiprobable states, one cut probe through a binary-symmetric channel with error `e / D`,
cheap price `1/2`, exact answer price `3`, miss loss `12`, horizon `3`. All prices are doubled
(`1`, `6`, `24`) so they are integral; scaled risk = `D ^ 3 · 2 · (true risk)`. -/

/-- Action `0`/`1` = declare state, action `2` = buy the exact answer. -/
def bsc2 (D e price : Nat) : Inst where
  univ := [0, 1]
  a0 := 0
  acts := [1, 2]
  menu := [0]
  D := D
  lik := fun _ h y => if (h == 1) == y then D - e else e
  price := fun _ => price
  loss := fun a h => if a == 2 then 6 else if a == h then 0 else 24

/-- Third draw, then MAP. -/
def third : Pol := .ask 0 (.act 1) (.act 0)

/-- Two cheap draws; stop with MAP if they agree, otherwise a third draw then MAP. -/
def pi301 : Pol := .ask 0 (.ask 0 (.act 1) third) (.ask 0 third (.act 0))

/-- Expected number of probes under truth `h`, scaled by `D ^ d`. -/
def probes (I : Inst) : Pol → Nat → Nat → Nat
  | .act _, _, _ => 0
  | .ask q t f, d + 1, h =>
      I.D ^ (d + 1) + I.lik q h true * probes I t d h + I.lik q h false * probes I f d h
  | .ask _ _ _, 0, _ => 0

/-- Probability of a wrong declaration under truth `h` (exact purchase never errs), scaled. -/
def miss (I : Inst) : Pol → Nat → Nat → Nat
  | .act a, d, h => if a == 2 || a == h then 0 else I.D ^ d
  | .ask q t f, d + 1, h => I.lik q h true * miss I t d h + I.lik q h false * miss I f d h
  | .ask _ _ _, 0, _ => 0

theorem pi301_legal (D e p : Nat) : Pol.Legal (bsc2 D e p) pi301 := by
  simp [pi301, third, Pol.Legal, bsc2]

theorem pi301_depth : Pol.depth pi301 = 3 := by decide

/-- Uniform Bayes value at BSC(1/5): `1204 = 125 · 2 · 2 · (301/125)`. -/
theorem noisy2_value_eps5 : bell (bsc2 5 1 1) 3 ones = 1204 := by decide

/-- `pi301` is an equalizer at BSC(1/5): risk `602 = 250 · 301/125` on BOTH truths, made of
expected probe count `290 = 125 · 58/25` and error `13 = 125 · 13/125`. -/
theorem pi301_equalizer_eps5 :
    risk (bsc2 5 1 1) pi301 3 0 = 602 ∧ risk (bsc2 5 1 1) pi301 3 1 = 602 ∧
    probes (bsc2 5 1 1) pi301 3 0 = 290 ∧ probes (bsc2 5 1 1) pi301 3 1 = 290 ∧
    miss (bsc2 5 1 1) pi301 3 0 = 13 ∧ miss (bsc2 5 1 1) pi301 3 1 = 13 ∧
    1 * 290 + 24 * 13 = 602 := by decide

theorem pi301_maxRisk_eps5 : maxRisk (bsc2 5 1 1) 3 pi301 = 602 := by decide

/-- **Exact horizon-3 noisy minimax (301/125).** `pi301` attains worst-case priced risk
`301/125` and no legal policy of depth `≤ 3` has smaller worst-case risk; with
`mixture_minimax_lower` the same bound covers every finite randomised mixture. -/
theorem noisy2_minimax_eps5 :
    maxRisk (bsc2 5 1 1) 3 pi301 = 602 ∧
    ∀ t : Pol, Pol.depth t ≤ 3 → Pol.Legal (bsc2 5 1 1) t →
      maxRisk (bsc2 5 1 1) 3 pi301 ≤ maxRisk (bsc2 5 1 1) 3 t :=
  ⟨pi301_maxRisk_eps5,
   equalizer_minimax (bsc2 5 1 1) 3 pi301 602 (by decide) pi301_maxRisk_eps5 (by decide)⟩

/-- BSC(1/10): uniform Bayes value `5704 = 1000 · 2 · 2 · (713/500)`. -/
theorem noisy2_value_eps10 : bell (bsc2 10 1 1) 3 ones = 5704 := by decide

theorem pi301_equalizer_eps10 :
    risk (bsc2 10 1 1) pi301 3 0 = 2852 ∧ risk (bsc2 10 1 1) pi301 3 1 = 2852 ∧
    probes (bsc2 10 1 1) pi301 3 0 = 2180 ∧ miss (bsc2 10 1 1) pi301 3 0 = 28 ∧
    maxRisk (bsc2 10 1 1) 3 pi301 = 2852 := by decide

/-- **Exact horizon-3 noisy minimax at BSC(1/10): 713/500.** -/
theorem noisy2_minimax_eps10 :
    ∀ t : Pol, Pol.depth t ≤ 3 → Pol.Legal (bsc2 10 1 1) t →
      maxRisk (bsc2 10 1 1) 3 pi301 ≤ maxRisk (bsc2 10 1 1) 3 t :=
  equalizer_minimax (bsc2 10 1 1) 3 pi301 2852 (by decide) pi301_equalizer_eps10.2.2.2.2
    (by decide)

/-- Prior `87/100` on state 0. -/
def w87 : Nat → Nat := fun h => if h == 0 then 87 else 13

/-- **Concrete non-myopic continuation.** At prior 87/100, BSC(1/5): acting now (risk 312/200
per unit, i.e. 39/25) is optimal against every tree of depth `≤ 1`, including "probe then buy
the exact answer", yet strictly beaten by a depth-2 tree (7773 < 7800). -/
theorem nonmyopic_continuation :
    stopR (bsc2 5 1 1) w87 = 312 ∧ bell (bsc2 5 1 1) 1 w87 = 1560 ∧
    bell (bsc2 5 1 1) 2 w87 = 7773 ∧ 7773 < 25 * 312 ∧
    AbstainOpt (bsc2 5 1 1) 1 w87 ∧ ¬ AbstainOpt (bsc2 5 1 1) 2 w87 := by
  refine ⟨by decide, by decide, by decide, by decide, ?_, ?_⟩
  · exact (abstain_iff_bell _ _ _).mpr (by decide)
  · intro h
    have := (abstain_iff_bell _ _ _).mp h
    exact absurd this (by decide)

/-- Posterior 4/5 on state 0. -/
def w41 : Nat → Nat := fun h => if h == 0 then 4 else 1

/-- One cheap draw, then MAP only (no exact purchase). -/
def mapOnly : Pol := .ask 0 (.act 1) (.act 0)

/-- **Correction of the Stage-1 Track-A claim.** At posterior 4/5 with one step left, a one-step
rule that may also buy the exact answer CONTINUES (Bellman 97 < 120, i.e. 97/50 < 12/5); only the
MAP-only one-step tree is worse than stopping (145 > 120, i.e. 29/10 > 12/5). -/
theorem stage1_one_step_correction :
    bell (bsc2 5 1 1) 1 w41 = 97 ∧ 5 * stopR (bsc2 5 1 1) w41 = 120 ∧
    ¬ AbstainOpt (bsc2 5 1 1) 1 w41 ∧ cost (bsc2 5 1 1) 1 mapOnly w41 = 145 := by
  refine ⟨by decide, by decide, ?_, by decide⟩
  intro h
  have := (abstain_iff_bell _ _ _).mp h
  exact absurd this (by decide)

/-- **Blackwell garbling order on the instance.** Normalised values (`V / D³`):
BSC(1/10) `5704/1000` ≤ BSC(1/5) `1204/125` ≤ BSC(1/2) `96/8`; at BSC(1/2) the probe is
indistinguishable noise and has exactly zero value (Bellman = stop at horizon 3). -/
theorem garbling_order_instance :
    5704 * 125 ≤ 1204 * 1000 ∧ bell (bsc2 2 1 1) 3 ones = 96 ∧ 1204 * 8 ≤ 96 * 125 ∧
    AbstainOpt (bsc2 2 1 1) 3 ones := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  exact (abstain_iff_bell _ _ _).mpr (by decide)

/-- **Realizability of `floor_sufficient`.** On the noisy BSC(1/5) instance with probe price 6
(i.e. 3 per draw), the channel is normalised and the closed-form test holds with equality
(`12 ≤ 6·2 + 0`), so acting now (buying the exact answer) is optimal at EVERY horizon. -/
theorem floor_sufficient_realised :
    Normalized (bsc2 5 1 6) ∧ (∀ q ∈ (bsc2 5 1 6).menu,
      stopR (bsc2 5 1 6) ones ≤ (bsc2 5 1 6).price q * mass (bsc2 5 1 6) ones
        + floorR (bsc2 5 1 6) ones) ∧
    ∀ d : Nat, AbstainOpt (bsc2 5 1 6) d ones := by
  have hN : Normalized (bsc2 5 1 6) := by
    intro q _ h
    show (if (h == 1) == true then 5 - 1 else 1) + (if (h == 1) == false then 5 - 1 else 1) = 5
    cases (h == 1) <;> rfl
  have hc : ∀ q ∈ (bsc2 5 1 6).menu, stopR (bsc2 5 1 6) ones ≤
      (bsc2 5 1 6).price q * mass (bsc2 5 1 6) ones + floorR (bsc2 5 1 6) ones := by decide
  exact ⟨hN, hc, floor_sufficient _ hN ones hc⟩

/-! ## 9. Concrete instance B — cost-heterogeneous deterministic bolt-torque menus -/

/-- XOR torque: four blind spots, the right repair is the parity of two bits, each probe
reveals one bit. -/
def xorI : Inst where
  univ := [0, 1, 2, 3]
  a0 := 0
  acts := [1]
  menu := [0, 1]
  D := 1
  lik := fun q h y => if (if q == 0 then h % 2 == 1 else h / 2 == 1) == y then 1 else 0
  price := fun _ => 1
  loss := fun a h => if a == (h % 2 + h / 2) % 2 then 0 else 10

def xorTree : Pol :=
  .ask 0 (.ask 1 (.act 0) (.act 1)) (.ask 1 (.act 1) (.act 0))

/-- **The myopic test is not sufficient.** Every single probe fails the one-step test
(`4 + 10 + 10 ≥ 20`), yet abstaining is strictly beaten by a two-probe tree (cost 8 < 20). -/
theorem xor_myopic_insufficient :
    (∀ q ∈ xorI.menu, xorI.D * stopR xorI ones ≤
      xorI.D * xorI.price q * mass xorI ones + stopR xorI (child xorI ones q true)
        + stopR xorI (child xorI ones q false)) ∧
    cost xorI 2 xorTree ones = 8 ∧ ¬ AbstainOpt xorI 2 ones := by
  refine ⟨by decide, by decide, ?_⟩
  intro h
  have hx := h xorTree (by decide) (by simp [xorTree, Pol.Legal, xorI])
  exact absurd hx (by decide)

/-- Four blind spots, four repairs, torque 10 per wrong repair; probe 0 splits {0,1}|{2,3}
(price 4 per unit mass), probe 1 splits {0,2}|{1,3} (price `p1`). -/
def weakI (menu : List Nat) (p1 : Nat) : Inst where
  univ := [0, 1, 2, 3]
  a0 := 0
  acts := [1, 2, 3]
  menu := menu
  D := 1
  lik := fun q h y => if (if q == 0 then decide (2 ≤ h) else h % 2 == 1) == y then 1 else 0
  price := fun q => if q == 0 then 4 else p1
  loss := fun a h => if a == h then 0 else 10

theorem weak_child_stable (y : Bool) :
    ∀ q ∈ (weakI [0] 1).menu,
      (∀ x ∈ (weakI [0] 1).univ,
          child (weakI [0] 1) (child (weakI [0] 1) ones 0 y) q true x
            = child (weakI [0] 1) ones 0 y x) ∨
      (∀ x ∈ (weakI [0] 1).univ,
          child (weakI [0] 1) (child (weakI [0] 1) ones 0 y) q false x
            = child (weakI [0] 1) ones 0 y x) := by
  cases y <;> decide

/-- **The closed-form sufficient test is not necessary (weak probe).** With menu {probe 0}
the Stage-1 test fails (`c·W = 16 < EVPI = 30`), yet abstaining is optimal against every
adaptive tree of EVERY depth. -/
theorem weak_probe_abstains :
    stopR (weakI [0] 1) ones = 30 ∧ floorR (weakI [0] 1) ones = 0 ∧
    ¬ (stopR (weakI [0] 1) ones ≤
        (weakI [0] 1).price 0 * mass (weakI [0] 1) ones + floorR (weakI [0] 1) ones) ∧
    ∀ d : Nat, AbstainOpt (weakI [0] 1) d ones := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  intro d
  rw [abstain_iff_bell]
  cases d with
  | zero => show stopR _ ones = 1 ^ 0 * stopR _ ones; rw [Nat.one_pow, Nat.one_mul]
  | succ d =>
    rw [bell_succ]
    show min (pv (weakI [0] 1) d ones 0) (1 ^ (d + 1) * stopR (weakI [0] 1) ones)
      = 1 ^ (d + 1) * stopR (weakI [0] 1) ones
    unfold pv
    rw [bell_stable (weakI [0] 1) rfl _ (weak_child_stable true) d,
        bell_stable (weakI [0] 1) rfl _ (weak_child_stable false) d]
    show min (1 ^ (d + 1) * 4 * mass (weakI [0] 1) ones
        + stopR (weakI [0] 1) (child (weakI [0] 1) ones 0 true)
        + stopR (weakI [0] 1) (child (weakI [0] 1) ones 0 false))
        (1 ^ (d + 1) * stopR (weakI [0] 1) ones) = 1 ^ (d + 1) * stopR (weakI [0] 1) ones
    rw [Nat.one_pow, Nat.one_mul, Nat.one_mul]
    have h1 : mass (weakI [0] 1) ones = 4 := by decide
    have h2 : stopR (weakI [0] 1) (child (weakI [0] 1) ones 0 true) = 10 := by decide
    have h3 : stopR (weakI [0] 1) (child (weakI [0] 1) ones 0 false) = 10 := by decide
    have h4 : stopR (weakI [0] 1) ones = 30 := by decide
    rw [h1, h2, h3, h4]
    decide

def flipTree : Pol := .ask 1 (.ask 0 (.act 3) (.act 1)) (.ask 0 (.act 2) (.act 0))

/-- **Abstention is menu- and price-dependent.** Adding the cheap probe 1 (price 1) to the menu
makes inquiry strictly better than acting (cost 20 < 30); raising that single probe's price to 4
restores abstention against every tree of depth `≤ 3` (depth-3 Bellman = 30). -/
theorem menu_and_price_flip :
    cost (weakI [0, 1] 1) 2 flipTree ones = 20 ∧ ¬ AbstainOpt (weakI [0, 1] 1) 2 ones ∧
    bell (weakI [0, 1] 4) 3 ones = 30 ∧ AbstainOpt (weakI [0, 1] 4) 3 ones := by
  refine ⟨by decide, ?_, by decide, ?_⟩
  · intro h
    have hx := h flipTree (by decide) (by simp [flipTree, Pol.Legal, weakI])
    exact absurd hx (by decide)
  · exact (abstain_iff_bell _ _ _).mpr (by decide)

end V5M31

#print axioms V5M31.bellman_upper_eq_lower
#print axioms V5M31.mixture_minimax_lower
#print axioms V5M31.abstain_iff
#print axioms V5M31.myopic_necessary
#print axioms V5M31.floor_sufficient
#print axioms V5M31.bell_stable
#print axioms V5M31.noisy2_minimax_eps5
#print axioms V5M31.noisy2_minimax_eps10
#print axioms V5M31.nonmyopic_continuation
#print axioms V5M31.stage1_one_step_correction
#print axioms V5M31.garbling_order_instance
#print axioms V5M31.floor_sufficient_realised
#print axioms V5M31.xor_myopic_insufficient
#print axioms V5M31.weak_probe_abstains
#print axioms V5M31.menu_and_price_flip
