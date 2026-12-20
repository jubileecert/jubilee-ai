import Mathlib

/-!
# V7-M27 — Exact Wald delay sandwich and the sharp dyadic-lattice detection-delay frontier

Jubilee AI v7.0 (*Operation Open-World Cognition*), Stage-2 miner V7-M27 (Claude), Wall W5.
Mathlib backend, Lean 4.36.0. No proof holes, no custom axioms, no compiler-trusted evaluation,
no implementation overrides, `autoImplicit false`. Self-contained: the V6-M33 Le Cam floor and
the Stage-1 Track-A A05 lattice minimax are ported (re-proved here), not imported.

* **Part A (general-KL Wald sandwich).** A finite alphabet `A` with integer alternative weights
  `w ≥ 0` (total `W > 0`) and integer log-likelihood-ratio increments `z` (fixed-point bits),
  drift `δ = μ / W` with `μ = Σ w·z`. The autonomous-birth ledger starts at `0` and births at
  `τ = inf {n : S_n ≥ θ}`. Everything is an exact integer recursion on the likelihood-ratio
  tree, scaled by `W^n`: survival `sv`, censored time `tm = W^n·E[τ∧n]`, censored ledger
  `sm = W^n·E[S_{τ∧n}]`. Proved: the censored **Wald identity** `W·sm = μ·tm` at every horizon
  (`wald_identity`); the **upper** bound `δ·E[τ] ≤ θ + D − 1 < θ + D` from the overshoot bound
  `z ≤ D` (`wald_upper`); the **lower** bound `θ ≤ δ·E[τ]` for every certified mean bound,
  through a doubling-block harmonic-divergence argument (`wald_lower`). Bundled as
  `wald_delay_sandwich_upper_lower`: `θ/δ ≤ E[τ] ≤ (θ+D−1)/δ < (θ+D)/δ`.
* **Part B (lattice minimax, Track-A A05 port).** On the ternary dyadic lattice (null `1/3, 2/3`,
  alternative `2/3, 1/3`, increments exactly `±1` bit, `KL = 1/3` bit) the funded rule `hit k`
  is level `2^-k` with mean `≤ 3k`, and every level-`2^-k` rule has mean `≥ 3k`.
* **Part C (V6-M33 port).** The event log-sum inequality and the Le Cam window floor
  `(1−β)·log(1/α) − 1 ≤ n·KL(q‖p)` (`M33Port.delay_floor`).
* **Part D (composition).** The lattice has zero overshoot (`D = 1` bit, so `θ + D − 1 = θ`),
  hence the sandwich collapses to **Upper == Lower = 3k** (`tern_exact`); the birth ledger is
  the funded rule `hit k` (`bridge_time`), so autonomous birth attains the minimax mean delay
  (`sharp_dyadic_lattice_delay_exact`); the V6-M33 floor specialised to the lattice gives
  `(1−β)·3k − 3/ln 2 ≤ n` for every fixed-window test (`composed_with_v6m33_delay_floor`).
* **Obstructions.** Zero drift (null = alternative) makes the birth delay infinite: no finite
  mean bound exists (`kl_zero_infinite_delay`). A `+2`-bit jump law attains the upper end and
  misses `θ/δ`, so the overshoot term is necessary (`overshoot_term_needed`). Dropping the
  level hypothesis lets a rule beat `3k` (`Lattice.delay_obstruction`).
-/

set_option autoImplicit false

namespace Jubilee.V7M27

/-! ## Part A. Integer Wald calculus on the finite-alphabet likelihood-ratio tree -/

section Wald

variable {α : Type}

/-- Integer sum of `f` over a list. -/
def lsum (f : α → ℤ) : List α → ℤ
  | [] => 0
  | a :: l => f a + lsum f l

theorem lsum_nil (f : α → ℤ) : lsum f [] = 0 := rfl

theorem lsum_cons (f : α → ℤ) (a : α) (l : List α) : lsum f (a :: l) = f a + lsum f l := rfl

theorem lsum_mul_right (f : α → ℤ) (c : ℤ) (l : List α) :
    lsum (fun a => f a * c) l = lsum f l * c := by
  induction l with
  | nil => simp only [lsum_nil, zero_mul]
  | cons a l ih => simp only [lsum_cons, ih]; ring

theorem lsum_le (f g : α → ℤ) (l : List α) (h : ∀ a ∈ l, f a ≤ g a) :
    lsum f l ≤ lsum g l := by
  induction l with
  | nil => exact le_refl 0
  | cons a l ih =>
    simp only [lsum_cons]
    exact add_le_add (h a List.mem_cons_self) (ih fun b hb => h b (List.mem_cons_of_mem a hb))

theorem lsum_nonneg (f : α → ℤ) (l : List α) (h : ∀ a ∈ l, 0 ≤ f a) : 0 ≤ lsum f l := by
  induction l with
  | nil => exact le_refl 0
  | cons a l ih =>
    simp only [lsum_cons]
    exact add_nonneg (h a List.mem_cons_self) (ih fun b hb => h b (List.mem_cons_of_mem a hb))

theorem lsum_congr (f g : α → ℤ) (l : List α) (h : ∀ a ∈ l, f a = g a) :
    lsum f l = lsum g l := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    simp only [lsum_cons]
    rw [h a List.mem_cons_self, ih fun b hb => h b (List.mem_cons_of_mem a hb)]

/-- `k!` order invariance of the integer sum: any reordering of the alphabet gives the same sum. -/
theorem lsum_perm (f : α → ℤ) {l l' : List α} (h : l.Perm l') : lsum f l = lsum f l' := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [lsum_cons, ih]
  | swap x y l => simp only [lsum_cons]; ring
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

theorem lsum_split (l : List α) (w f g : α → ℤ) (c : ℤ) :
    lsum (fun a => w a * (f a + c * g a)) l =
      lsum (fun a => w a * f a) l + c * lsum (fun a => w a * g a) l := by
  induction l with
  | nil => simp only [lsum_nil]; ring
  | cons a l ih => simp only [lsum_cons, ih]; ring

theorem lsum_lin3 (l : List α) (w X Y : α → ℤ) (c P : ℤ) :
    lsum (fun a => w a * (c * P + c * X a + c * Y a)) l =
      c * lsum (fun a => w a * (P + X a)) l + c * lsum (fun a => w a * Y a) l := by
  induction l with
  | nil => simp only [lsum_nil]; ring
  | cons a l ih => simp only [lsum_cons, ih]; ring

/-- One step of the Wald identity, over an arbitrary list of letters. -/
theorem wald_aux (l : List α) (w z X Y : α → ℤ) (c m P : ℤ)
    (h : ∀ a ∈ l, c * X a = m * Y a) :
    c * lsum (fun a => w a * (z a * P + X a)) l - m * lsum (fun a => w a * (P + Y a)) l =
      P * (c * lsum (fun a => w a * z a) l - m * lsum w l) := by
  induction l with
  | nil => simp only [lsum_nil]; ring
  | cons a l ih =>
    simp only [lsum_cons]
    linear_combination ih (fun b hb => h b (List.mem_cons_of_mem a hb)) +
      w a * h a List.mem_cons_self

/-- A finite-alphabet one-step law: letters `A`, integer alternative weights `w`, and integer
(fixed-point) log-likelihood-ratio increments `z`. -/
structure Law (α : Type) where
  A : List α
  w : α → ℤ
  z : α → ℤ

/-- Total alternative weight `W` (the per-step probability denominator). -/
def mass (L : Law α) : ℤ := lsum L.w L.A

/-- Scaled drift `μ = Σ w·z = W·δ`; when `z` is the exact log-likelihood ratio, `δ = KL`. -/
def mu (L : Law α) : ℤ := lsum (fun a => L.w a * L.z a) L.A

/-- `W^n · P(τ > n)` from ledger value `s`, where `τ` is the first time the ledger reaches `θ`. -/
def sv (L : Law α) (θ : ℤ) : ℕ → ℤ → ℤ
  | 0, s => if θ ≤ s then 0 else 1
  | n + 1, s => if θ ≤ s then 0 else lsum (fun a => L.w a * sv L θ n (s + L.z a)) L.A

/-- `W^n · E[τ ∧ n]` from ledger value `s`. -/
def tm (L : Law α) (θ : ℤ) : ℕ → ℤ → ℤ
  | 0, _ => 0
  | n + 1, s => if θ ≤ s then 0 else
      lsum (fun a => L.w a * (mass L ^ n + tm L θ n (s + L.z a))) L.A

/-- `W^n · E[S_{τ∧n} − s]` from ledger value `s`. -/
def sm (L : Law α) (θ : ℤ) : ℕ → ℤ → ℤ
  | 0, _ => 0
  | n + 1, s => if θ ≤ s then 0 else
      lsum (fun a => L.w a * (L.z a * mass L ^ n + sm L θ n (s + L.z a))) L.A

/-- `MeanLE L θ a b`: the birth delay from ledger `0` has `E[τ] ≤ a / b`, i.e.
`b · E[τ ∧ n] ≤ a` at every horizon `n` (monotone convergence makes this exactly `E[τ] ≤ a/b`). -/
def MeanLE (L : Law α) (θ a b : ℤ) : Prop := ∀ n : ℕ, b * tm L θ n 0 ≤ a * mass L ^ n

theorem sv_stop (L : Law α) (θ s : ℤ) (n : ℕ) (h : θ ≤ s) : sv L θ n s = 0 := by
  cases n with
  | zero => simp only [sv, h, ↓reduceIte]
  | succ n => simp only [sv, h, ↓reduceIte]

theorem tm_stop (L : Law α) (θ s : ℤ) (n : ℕ) (h : θ ≤ s) : tm L θ n s = 0 := by
  cases n with
  | zero => rfl
  | succ n => simp only [tm, h, ↓reduceIte]

theorem sm_stop (L : Law α) (θ s : ℤ) (n : ℕ) (h : θ ≤ s) : sm L θ n s = 0 := by
  cases n with
  | zero => rfl
  | succ n => simp only [sm, h, ↓reduceIte]

theorem sv_succ (L : Law α) {θ s : ℤ} (n : ℕ) (h : ¬ θ ≤ s) :
    sv L θ (n + 1) s = lsum (fun a => L.w a * sv L θ n (s + L.z a)) L.A := by
  simp only [sv, h, ↓reduceIte]

theorem tm_succ (L : Law α) {θ s : ℤ} (n : ℕ) (h : ¬ θ ≤ s) :
    tm L θ (n + 1) s = lsum (fun a => L.w a * (mass L ^ n + tm L θ n (s + L.z a))) L.A := by
  simp only [tm, h, ↓reduceIte]

theorem sm_succ (L : Law α) {θ s : ℤ} (n : ℕ) (h : ¬ θ ≤ s) :
    sm L θ (n + 1) s =
      lsum (fun a => L.w a * (L.z a * mass L ^ n + sm L θ n (s + L.z a))) L.A := by
  simp only [sm, h, ↓reduceIte]

theorem sv_nonneg (L : Law α) (θ : ℤ) (hw : ∀ a ∈ L.A, 0 ≤ L.w a) (n : ℕ) (s : ℤ) :
    0 ≤ sv L θ n s := by
  induction n generalizing s with
  | zero =>
    by_cases h : θ ≤ s
    · rw [sv_stop L θ s 0 h]
    · simp only [sv, h, ↓reduceIte, zero_le_one]
  | succ n ih =>
    by_cases h : θ ≤ s
    · rw [sv_stop L θ s _ h]
    · rw [sv_succ L n h]
      exact lsum_nonneg _ _ fun a ha => mul_nonneg (hw a ha) (ih _)

theorem tm_nonneg (L : Law α) (θ : ℤ) (hw : ∀ a ∈ L.A, 0 ≤ L.w a) (hW : 0 ≤ mass L)
    (n : ℕ) (s : ℤ) : 0 ≤ tm L θ n s := by
  induction n generalizing s with
  | zero => exact le_refl 0
  | succ n ih =>
    by_cases h : θ ≤ s
    · rw [tm_stop L θ s _ h]
    · rw [tm_succ L n h]
      exact lsum_nonneg _ _ fun a ha =>
        mul_nonneg (hw a ha) (add_nonneg (pow_nonneg hW n) (ih _))

/-- **Censored Wald identity.** `W · E[S_{τ∧n} − s] = μ · E[τ ∧ n]` at every horizon, from every
start, for every finite integer law (no sign or boundedness hypothesis at all). -/
theorem wald_identity (L : Law α) (θ : ℤ) (n : ℕ) (s : ℤ) :
    mass L * sm L θ n s = mu L * tm L θ n s := by
  induction n generalizing s with
  | zero => simp only [sm, tm, mul_zero]
  | succ n ih =>
    by_cases h : θ ≤ s
    · rw [sm_stop L θ s _ h, tm_stop L θ s _ h, mul_zero, mul_zero]
    · rw [sm_succ L n h, tm_succ L n h]
      have key := wald_aux L.A L.w L.z (fun a => sm L θ n (s + L.z a))
        (fun a => tm L θ n (s + L.z a)) (mass L) (mu L) (mass L ^ n)
        (fun a _ => ih (s + L.z a))
      have hm : lsum (fun a => L.w a * L.z a) L.A = mu L := rfl
      have hW : lsum L.w L.A = mass L := rfl
      rw [hm, hW] at key
      linear_combination key

/-- Time recursion: `E[τ∧(n+1)] = E[τ∧n] + P(τ > n)` (scaled). -/
theorem tm_step (L : Law α) (θ : ℤ) (n : ℕ) (s : ℤ) :
    tm L θ (n + 1) s = mass L * tm L θ n s + mass L * sv L θ n s := by
  induction n generalizing s with
  | zero =>
    by_cases h : θ ≤ s
    · rw [tm_stop L θ s _ h, tm_stop L θ s _ h, sv_stop L θ s _ h]; ring
    · rw [tm_succ L 0 h]
      have e : lsum (fun a => L.w a * (mass L ^ 0 + tm L θ 0 (s + L.z a))) L.A =
          lsum (fun a => L.w a * 1) L.A :=
        lsum_congr _ _ _ fun a _ => by simp only [tm, pow_zero, add_zero]
      rw [e, lsum_mul_right]
      simp only [sv, tm, h, ↓reduceIte]
      have hW : lsum L.w L.A = mass L := rfl
      rw [hW]; ring
  | succ n ih =>
    by_cases h : θ ≤ s
    · rw [tm_stop L θ s _ h, tm_stop L θ s _ h, sv_stop L θ s _ h]; ring
    · rw [tm_succ L (n + 1) h, tm_succ L n h, sv_succ L n h]
      calc lsum (fun a => L.w a * (mass L ^ (n + 1) + tm L θ (n + 1) (s + L.z a))) L.A
          = lsum (fun a => L.w a * (mass L * mass L ^ n + mass L * tm L θ n (s + L.z a) +
              mass L * sv L θ n (s + L.z a))) L.A :=
            lsum_congr _ _ _ fun a _ => by rw [ih]; ring
        _ = _ := lsum_lin3 L.A L.w (fun a => tm L θ n (s + L.z a))
              (fun a => sv L θ n (s + L.z a)) (mass L) (mass L ^ n)

/-- Overshoot invariant: below threshold, a stopped ledger is at most `θ − 1 + D`. -/
theorem sm_upper (L : Law α) (θ D : ℤ) (hw : ∀ a ∈ L.A, 0 ≤ L.w a)
    (hz : ∀ a ∈ L.A, L.z a ≤ D) (hD : 0 ≤ D) (hW : 0 ≤ mass L) (n : ℕ) (s : ℤ)
    (hs : s < θ) : sm L θ n s ≤ (θ - 1 + D - s) * mass L ^ n := by
  induction n generalizing s with
  | zero => simp only [sm, pow_zero, mul_one]; linarith
  | succ n ih =>
    rw [sm_succ L n (not_le.mpr hs)]
    have hP : 0 ≤ mass L ^ n := pow_nonneg hW n
    calc lsum (fun a => L.w a * (L.z a * mass L ^ n + sm L θ n (s + L.z a))) L.A
        ≤ lsum (fun a => L.w a * ((θ - 1 + D - s) * mass L ^ n)) L.A := by
          apply lsum_le
          intro a ha
          apply mul_le_mul_of_nonneg_left _ (hw a ha)
          by_cases hc : θ ≤ s + L.z a
          · rw [sm_stop L θ _ n hc]
            have h1 : 0 ≤ θ - 1 + D - s - L.z a := by linarith [hz a ha]
            nlinarith [mul_nonneg h1 hP]
          · have h2 := ih (s + L.z a) (not_le.mp hc)
            linarith
      _ = (θ - 1 + D - s) * mass L ^ (n + 1) := by
          rw [lsum_mul_right]
          have hW' : lsum L.w L.A = mass L := rfl
          rw [hW']; ring

/-- Undershoot invariant: `(θ − s)·W^n ≤ sm + (θ − s + Lb·n)·sv` when increments are `≥ −Lb`. -/
theorem sm_lower (L : Law α) (θ Lb : ℤ) (hw : ∀ a ∈ L.A, 0 ≤ L.w a)
    (hz : ∀ a ∈ L.A, -Lb ≤ L.z a) (hW : 0 ≤ mass L) (n : ℕ) (s : ℤ) :
    (θ - s) * mass L ^ n ≤ sm L θ n s + (θ - s + Lb * n) * sv L θ n s := by
  induction n generalizing s with
  | zero =>
    by_cases h : θ ≤ s
    · rw [sm_stop L θ s 0 h, sv_stop L θ s 0 h, pow_zero]; linarith
    · simp only [sm, sv, h, ↓reduceIte, pow_zero, Nat.cast_zero]; linarith
  | succ n ih =>
    by_cases h : θ ≤ s
    · rw [sm_stop L θ s _ h, sv_stop L θ s _ h]
      nlinarith [mul_nonneg (sub_nonneg.mpr h) (pow_nonneg hW (n + 1))]
    · rw [sm_succ L n h, sv_succ L n h]
      calc (θ - s) * mass L ^ (n + 1)
          = lsum (fun a => L.w a * ((θ - s) * mass L ^ n)) L.A := by
            rw [lsum_mul_right]
            have hW' : lsum L.w L.A = mass L := rfl
            rw [hW']; ring
        _ ≤ lsum (fun a => L.w a * ((L.z a * mass L ^ n + sm L θ n (s + L.z a)) +
              (θ - s + Lb * ((n + 1 : ℕ) : ℤ)) * sv L θ n (s + L.z a))) L.A := by
            apply lsum_le
            intro a ha
            apply mul_le_mul_of_nonneg_left _ (hw a ha)
            have h1 := ih (s + L.z a)
            have h2 := sv_nonneg L θ hw n (s + L.z a)
            have h3 : 0 ≤ L.z a + Lb := by linarith [hz a ha]
            have h4 := mul_nonneg h3 h2
            push_cast
            nlinarith [h1, h4]
        _ = _ := lsum_split L.A L.w (fun a => L.z a * mass L ^ n + sm L θ n (s + L.z a))
              (fun a => sv L θ n (s + L.z a)) _

/-- **Upper half of the sandwich.** `δ · E[τ] ≤ θ − 1 + D`, i.e. `E[τ] ≤ (θ − 1 + D)/δ`. -/
theorem wald_upper (L : Law α) (θ D : ℤ) (hw : ∀ a ∈ L.A, 0 ≤ L.w a)
    (hz : ∀ a ∈ L.A, L.z a ≤ D) (hD : 0 ≤ D) (hW : 0 ≤ mass L) (hθ : 0 < θ) :
    MeanLE L θ ((θ - 1 + D) * mass L) (mu L) := by
  intro n
  have h1 := wald_identity L θ n 0
  have h2 := sm_upper L θ D hw hz hD hW n 0 hθ
  calc mu L * tm L θ n 0 = mass L * sm L θ n 0 := h1.symm
    _ ≤ mass L * ((θ - 1 + D - 0) * mass L ^ n) := mul_le_mul_of_nonneg_left h2 hW
    _ = (θ - 1 + D) * mass L * mass L ^ n := by ring

/-- Integer harmonic divergence: if every step adds survival `v` with `W^(M+i) ≤ C·M·v(M+i)`
on each doubling block, the censored mean cannot stay bounded. -/
theorem harmonic_divergence (W C a b : ℤ) (t v : ℕ → ℤ) (hW : 0 < W) (hC : 0 ≤ C)
    (hb : 0 < b) (ht : ∀ n, 0 ≤ t n) (hstep : ∀ n, t (n + 1) = W * t n + W * v n)
    (hfloor : ∀ M i : ℕ, 1 ≤ M → i ≤ M → W ^ (M + i) ≤ C * M * v (M + i))
    (hmean : ∀ n, b * t n ≤ a * W ^ n) : False := by
  have block : ∀ M : ℕ, 1 ≤ M → ∀ i : ℕ, i ≤ M →
      C * M * W ^ i * t M + i * W ^ (M + i) ≤ C * M * t (M + i) := by
    intro M hM i
    induction i with
    | zero => intro _; simp
    | succ i ih =>
      intro hi
      have ih' := ih (by omega)
      have hf := hfloor M i hM (by omega)
      have h1 := mul_le_mul_of_nonneg_right ih' hW.le
      have h2 := mul_le_mul_of_nonneg_right hf hW.le
      rw [show M + (i + 1) = M + i + 1 by omega, hstep, pow_succ, pow_succ]
      push_cast
      nlinarith [h1, h2]
  have doubling : ∀ j : ℕ, (j : ℤ) * W ^ (2 ^ j) ≤ C * t (2 ^ j) := by
    intro j
    induction j with
    | zero => simp only [Nat.cast_zero, zero_mul, pow_zero]; exact mul_nonneg hC (ht _)
    | succ j ih =>
      have hM : 1 ≤ 2 ^ j := Nat.one_le_two_pow
      have hb' := block (2 ^ j) hM (2 ^ j) le_rfl
      have hMpos : (0 : ℤ) < ((2 ^ j : ℕ) : ℤ) := by exact_mod_cast hM
      have hdiv : C * W ^ (2 ^ j) * t (2 ^ j) + W ^ (2 ^ j + 2 ^ j) ≤ C * t (2 ^ j + 2 ^ j) := by
        apply le_of_mul_le_mul_left _ hMpos
        nlinarith [hb']
      have h2 := mul_le_mul_of_nonneg_right ih (pow_nonneg hW.le (2 ^ j))
      rw [pow_add] at hdiv
      rw [show 2 ^ (j + 1) = 2 ^ j + 2 ^ j by ring, pow_add]
      push_cast
      nlinarith [hdiv, h2]
  have h0 := hmean 0
  rw [pow_zero, mul_one] at h0
  have ha : 0 ≤ a := by nlinarith [mul_nonneg hb.le (ht 0)]
  have hCa : 0 ≤ C * a := mul_nonneg hC ha
  have hd := doubling ((C * a).toNat + 1)
  have hm := hmean (2 ^ ((C * a).toNat + 1))
  have hP : 0 < W ^ (2 ^ ((C * a).toNat + 1)) := pow_pos hW _
  push_cast [Int.toNat_of_nonneg hCa] at hd
  have h1 := mul_le_mul_of_nonneg_left hd hb.le
  have h2 := mul_le_mul_of_nonneg_left hm hC
  have h3 : (C * a + 1) * W ^ (2 ^ ((C * a).toNat + 1)) ≤
      b * ((C * a + 1) * W ^ (2 ^ ((C * a).toNat + 1))) := by
    have hpos : 0 ≤ (C * a + 1) * W ^ (2 ^ ((C * a).toNat + 1)) :=
      mul_nonneg (by linarith) hP.le
    nlinarith
  nlinarith [h1, h2, h3, hP]

/-- **Lower half of the sandwich.** Every certified mean bound `E[τ] ≤ a/b` satisfies
`θ ≤ δ · a/b`; i.e. `θ/δ ≤ E[τ]`. Needs only drift `≥ 0`, so it also proves `E[τ] = ∞`
when the drift vanishes (see `kl_zero_infinite_delay`). -/
theorem wald_lower (L : Law α) (θ Lb : ℤ) (hw : ∀ a ∈ L.A, 0 ≤ L.w a)
    (hz : ∀ a ∈ L.A, -Lb ≤ L.z a) (hW : 0 < mass L) (hmu : 0 ≤ mu L) (hθ : 0 < θ)
    (hLb : 0 ≤ Lb) (a b : ℤ) (hb : 0 < b) (hmean : MeanLE L θ a b) :
    θ * mass L * b ≤ mu L * a := by
  by_contra hcon
  have hc : mu L * a + 1 ≤ θ * mass L * b := by have := not_le.mp hcon; linarith
  have hsurv : ∀ n : ℕ, mass L ^ n ≤ b * mass L * (θ + Lb * n) * sv L θ n 0 := by
    intro n
    have h1 := wald_identity L θ n 0
    have h1' : b * (mass L * sm L θ n 0) = b * (mu L * tm L θ n 0) := by rw [h1]
    have h2 := sm_lower L θ Lb hw hz hW.le n 0
    have h3 := hmean n
    have hP := pow_nonneg hW.le n
    have h4 := mul_le_mul_of_nonneg_left h3 hmu
    have h5 := mul_le_mul_of_nonneg_left h2 (mul_nonneg hb.le hW.le)
    have h6 := mul_le_mul_of_nonneg_right hc hP
    nlinarith [h1', h4, h5, h6]
  refine harmonic_divergence (mass L) (2 * (b * mass L) * (θ + Lb)) a b
    (fun n => tm L θ n 0) (fun n => sv L θ n 0) hW
    (mul_nonneg (mul_nonneg (by norm_num) (mul_nonneg hb.le hW.le)) (by linarith))
    hb (fun n => tm_nonneg L θ hw hW.le n 0) (fun n => tm_step L θ n 0) ?_ hmean
  intro M i hM hi
  have hs := hsurv (M + i)
  have hK : 0 ≤ b * mass L * sv L θ (M + i) 0 :=
    mul_nonneg (mul_nonneg hb.le hW.le) (sv_nonneg L θ hw (M + i) 0)
  have hMz : (1 : ℤ) ≤ M := by exact_mod_cast hM
  have hiz : (i : ℤ) ≤ M := by exact_mod_cast hi
  have hA : θ + Lb * ((M + i : ℕ) : ℤ) ≤ 2 * (θ + Lb) * M := by
    push_cast
    nlinarith [mul_nonneg hθ.le (sub_nonneg.mpr hMz), mul_nonneg hLb (sub_nonneg.mpr hiz)]
  have hB := mul_le_mul_of_nonneg_right hA hK
  nlinarith [hs, hB]

/-- **General-KL Wald delay sandwich.** With drift `δ = μ/W > 0`, increments in `[−Lb, D]`:
`θ/δ ≤ E[τ] ≤ (θ − 1 + D)/δ < (θ + D)/δ`. The upper bound is a certified mean bound
(`MeanLE`); the lower bound holds against every certified mean bound. -/
theorem wald_delay_sandwich_upper_lower (L : Law α) (θ D Lb : ℤ)
    (hw : ∀ a ∈ L.A, 0 ≤ L.w a) (hzU : ∀ a ∈ L.A, L.z a ≤ D) (hzL : ∀ a ∈ L.A, -Lb ≤ L.z a)
    (hW : 0 < mass L) (hmu : 0 < mu L) (hθ : 0 < θ) (hD : 0 ≤ D) (hLb : 0 ≤ Lb) :
    MeanLE L θ ((θ - 1 + D) * mass L) (mu L) ∧
    (θ - 1 + D) * mass L < (θ + D) * mass L ∧
    ∀ a b : ℤ, 0 < b → MeanLE L θ a b → θ * mass L * b ≤ mu L * a :=
  ⟨wald_upper L θ D hw hzU hD hW.le hθ, by nlinarith,
    fun a b hb hm => wald_lower L θ Lb hw hzL hW hmu.le hθ hLb a b hb hm⟩

/-- Relisting the alphabet in another order. -/
def relist (L : Law α) (A' : List α) : Law α := ⟨A', L.w, L.z⟩

theorem relist_w (L : Law α) (A' : List α) : (relist L A').w = L.w := rfl

theorem relist_z (L : Law α) (A' : List α) : (relist L A').z = L.z := rfl

theorem mass_relist (L : Law α) {A' : List α} (h : L.A.Perm A') : mass (relist L A') = mass L :=
  (lsum_perm L.w h).symm

theorem mu_relist (L : Law α) {A' : List α} (h : L.A.Perm A') : mu (relist L A') = mu L :=
  (lsum_perm (fun a => L.w a * L.z a) h).symm

/-- **`k!` order invariance.** Every one of the `k!` listings of a `k`-letter alphabet yields the
same survival, censored time and censored ledger at every horizon and start. -/
theorem k_factorial_order_invariance (L : Law α) {A' : List α} (h : L.A.Perm A') (θ : ℤ)
    (n : ℕ) (s : ℤ) :
    sv (relist L A') θ n s = sv L θ n s ∧ tm (relist L A') θ n s = tm L θ n s ∧
    sm (relist L A') θ n s = sm L θ n s := by
  induction n generalizing s with
  | zero => exact ⟨rfl, rfl, rfl⟩
  | succ n ih =>
    by_cases hs : θ ≤ s
    · rw [sv_stop _ θ s _ hs, sv_stop _ θ s _ hs, tm_stop _ θ s _ hs, tm_stop _ θ s _ hs,
        sm_stop _ θ s _ hs, sm_stop _ θ s _ hs]
      exact ⟨rfl, rfl, rfl⟩
    · rw [sv_succ _ n hs, sv_succ _ n hs, tm_succ _ n hs, tm_succ _ n hs, sm_succ _ n hs,
        sm_succ _ n hs, mass_relist L h]
      refine ⟨?_, ?_, ?_⟩
      · rw [lsum_congr _ (fun a => L.w a * sv L θ n (s + L.z a)) _ fun a _ => by
          rw [relist_w, relist_z, (ih (s + L.z a)).1]]
        exact (lsum_perm _ h).symm
      · rw [lsum_congr _ (fun a => L.w a * (mass L ^ n + tm L θ n (s + L.z a))) _ fun a _ => by
          rw [relist_w, relist_z, (ih (s + L.z a)).2.1]]
        exact (lsum_perm _ h).symm
      · rw [lsum_congr _ (fun a => L.w a * (L.z a * mass L ^ n + sm L θ n (s + L.z a))) _
          fun a _ => by rw [relist_w, relist_z, (ih (s + L.z a)).2.2]]
        exact (lsum_perm _ h).symm

end Wald
/-! ## Part B. The ternary dyadic lattice: funded upper bound and minimax floor
(Stage-1 Track-A A05 core, ported and re-proved here; Mathlib-clean). -/

namespace Lattice

/-- A stopping rule sees the full match/mismatch history (`true` = alternative-favoured letter);
`true` = stop (birth), including a possible stop before sampling. -/
abbrev Rule := List Bool → Bool

def shift (p : Rule) (x : Bool) : Rule := fun xs => p (x :: xs)

/-- Scaled statistics with denominator `3^n`: null mass stopped, alternative mass still running,
alternative censored sample count. -/
structure Stat where
  risk : ℕ
  miss : ℕ
  time : ℕ
  deriving DecidableEq, Repr

def fork (d : ℕ) (u v : Stat) : Stat :=
  ⟨u.risk + 2 * v.risk, 2 * u.miss + v.miss, 3 * d + 2 * u.time + v.time⟩

def run : ℕ → Rule → Stat
  | 0, p => if p [] then ⟨1, 0, 0⟩ else ⟨0, 1, 0⟩
  | n + 1, p => if p [] then ⟨3 ^ (n + 1), 0, 0⟩ else
      fork (3 ^ n) (run n (shift p true)) (run n (shift p false))

/-- Remaining bits to the funded threshold. -/
def gap (k : ℕ) : List Bool → ℕ
  | [] => k
  | x :: xs => gap (if x then k - 1 else k + 1) xs

/-- The funded birth rule at dyadic level `2^-k`: fire when the ledger gains `k` bits. -/
def hit (k : ℕ) : Rule := fun xs => decide (gap k xs = 0)

/-- Anytime level `2^-k` (null false-birth mass at every horizon). -/
def Level (k : ℕ) (p : Rule) : Prop := ∀ n, 2 ^ k * (run n p).risk ≤ 3 ^ n

/-- Alternative mean delay `≤ a / b`, through all censored horizons. -/
def RMeanLE (p : Rule) (a b : ℕ) : Prop := ∀ n, b * (run n p).time ≤ a * 3 ^ n

theorem node (k n : ℕ) :
    run (n + 1) (hit (k + 1)) = fork (3 ^ n) (run n (hit k)) (run n (hit (k + 2))) := by
  rw [run, ite_eq_right (by simp [hit, gap])]
  rfl

theorem atZero (n : ℕ) : run n (hit 0) = ⟨3 ^ n, 0, 0⟩ := by
  cases n <;> simp [run, hit, gap]

/-- **Funded upper bound.** `hit k` is level `2^-k` with mean delay `≤ 3k`. -/
theorem funded_upper (k : ℕ) : Level k (hit k) ∧ RMeanLE (hit k) (3 * k) 1 := by
  suffices h : ∀ n k, 2 ^ k * (run n (hit k)).risk ≤ 3 ^ n ∧
      (run n (hit k)).time ≤ 3 * k * 3 ^ n from
    ⟨fun n => (h n k).1, fun n => by simpa using (h n k).2⟩
  intro n
  induction n with
  | zero =>
    intro j
    cases j <;> simp [run, hit, gap]
  | succ n ih =>
    intro j
    cases j with
    | zero => simp [atZero]
    | succ j =>
      obtain ⟨h₁, t₁⟩ := ih j
      obtain ⟨h₂, t₂⟩ := ih (j + 2)
      rw [node]
      constructor
      · change 2 ^ (j + 1) * (_ + 2 * _) ≤ 3 ^ (n + 1)
        rw [Nat.mul_add, ← Nat.mul_assoc (2 ^ (j + 1)) 2, ← Nat.pow_succ,
            Nat.pow_succ 2 j, Nat.mul_comm (2 ^ j) 2, Nat.mul_assoc, Nat.pow_succ 3 n]
        change 2 * (2 ^ j * (run n (hit j)).risk) + 2 ^ (j + 2) * (run n (hit (j + 2))).risk ≤ _
        omega
      · simp only [fork, Nat.pow_succ, Nat.mul_add, Nat.add_mul, ← Nat.mul_assoc] at t₁ t₂ ⊢
        omega

/-- Bellman dual price; `r` = remaining bits + 2, truncated below at zero. -/
def price : ℕ → ℕ
  | 0 => 0
  | r + 1 => 3 * 2 ^ r

theorem afford (r : ℕ) : 3 * r ≤ price r := by
  induction r with
  | zero => decide
  | succ r ih =>
    cases r with
    | zero => decide
    | succ j => simp only [price, Nat.pow_succ, ← Nat.mul_assoc] at ih ⊢; omega

theorem priceStep (r : ℕ) :
    2 * price r ≤ price (r + 1) ∧ price (r + 2) = 2 * price (r + 1) := by
  cases r <;> simp [price, Nat.pow_succ, ← Nat.mul_assoc, Nat.mul_comm]

theorem dualFork (r n : ℕ) (u v : Stat)
    (hu : 3 * r * 3 ^ n ≤ u.time + price r * u.risk + 3 * (r + n) * u.miss)
    (hv : 3 * (r + 2) * 3 ^ n ≤ v.time + price (r + 2) * v.risk + 3 * (r + 2 + n) * v.miss) :
    3 * (r + 1) * 3 ^ (n + 1) ≤ (fork (3 ^ n) u v).time + price (r + 1) * (fork (3 ^ n) u v).risk +
      3 * (r + 1 + (n + 1)) * (fork (3 ^ n) u v).miss := by
  obtain ⟨h₁, h₂⟩ := priceStep r
  have hc := Nat.mul_le_mul_right u.risk h₁
  have hm := Nat.mul_le_mul_right u.miss (show 3 * (r + n) ≤ 3 * (r + 2 + n) by omega)
  rw [h₂, Nat.mul_assoc 2] at hv
  rw [Nat.mul_assoc 2] at hc
  simp only [fork]
  rw [show r + 1 + (n + 1) = r + 2 + n by omega, Nat.mul_add (price _),
      Nat.mul_left_comm (price _) 2, Nat.mul_add (3 * (r + 2 + n)),
      Nat.mul_left_comm (3 * (r + 2 + n)) 2]
  rw [Nat.mul_add 3 r 1, Nat.add_mul, Nat.pow_succ 3 n, Nat.mul_comm (3 ^ n) 3,
      Nat.mul_left_comm (3 * r) 3, Nat.mul_left_comm (3 * 1) 3]
  rw [Nat.mul_add 3 r 2, Nat.add_mul] at hv
  omega

/-- Censored Bellman dual: time + price·risk + horizon-weighted miss dominates `3r` per unit. -/
theorem censored_dual (n r : ℕ) (p : Rule) :
    3 * r * 3 ^ n ≤ (run n p).time + price r * (run n p).risk + 3 * (r + n) * (run n p).miss := by
  induction n generalizing p r with
  | zero =>
    cases h : p [] <;> simp [run, h, afford]
  | succ n ih =>
    rw [run]
    split
    · simpa using Nat.mul_le_mul_right (3 ^ (n + 1)) (afford r)
    · cases r with
      | zero => simp
      | succ r => exact dualFork r n _ _ (ih r _) (ih (r + 2) _)

theorem tail (n : ℕ) (p : Rule) :
    (run n p).miss ≤ 3 ^ n ∧ n * (run n p).miss ≤ (run n p).time := by
  induction n generalizing p with
  | zero => cases h : p [] <;> simp [run, h]
  | succ n ih =>
    obtain ⟨h₁, t₁⟩ := ih (shift p true)
    obtain ⟨h₂, t₂⟩ := ih (shift p false)
    rw [run]
    split
    · simp
    · simp only [fork]
      rw [Nat.pow_succ, Nat.add_mul, Nat.mul_add n, Nat.mul_left_comm n 2]
      omega

theorem extend_cost (n m : ℕ) (p : Rule) :
    (run n p).time * 3 ^ m + m * (run (n + m) p).miss ≤ (run (n + m) p).time := by
  induction n generalizing p with
  | zero =>
    have hz : (run 0 p).time = 0 := by cases h : p [] <;> simp [run, h]
    simpa [hz] using (tail m p).2
  | succ n ih =>
    have h₁ := ih (shift p true)
    have h₂ := ih (shift p false)
    rw [Nat.succ_add, run, run]
    split
    · simp
    · simp only [fork]
      rw [Nat.pow_add, Nat.add_mul, Nat.add_mul, Nat.mul_assoc 3, Nat.mul_assoc 2,
          Nat.mul_add m, Nat.mul_left_comm m 2]
      omega

theorem deficit {k a b : ℕ} {p : Rule}
    (risk : Level k p) (cap : RMeanLE p a b) (fast : a < 3 * k * b) (n : ℕ) :
    3 ^ (n + (n + (k + 2))) ≤ 6 * b * ((n + (k + 2)) * (run (n + (n + (k + 2))) p).miss) := by
  let m := n + (k + 2)
  let N := n + m
  have d := censored_dual N (k + 2) p
  have e : k + 2 + N = 2 * m := by unfold N m; omega
  rw [e, price, Nat.pow_succ 2 k] at d
  rw [show 3 * (k + 2) = 3 * k + 6 by omega, Nat.add_mul,
      show 3 * (2 ^ k * 2) = 6 * 2 ^ k by omega,
      show 3 * (2 * m) = 6 * m by omega, Nat.mul_assoc 6, Nat.mul_assoc 6] at d
  have cheap := Nat.mul_le_mul_left 6 (risk N)
  have reduced : 3 * k * 3 ^ N ≤ (run N p).time + 6 * (m * (run N p).miss) := by omega
  have scaled := Nat.mul_le_mul_left b reduced
  rw [Nat.mul_add, ← Nat.mul_assoc, Nat.mul_comm b (3 * k), Nat.mul_left_comm b 6,
      ← Nat.mul_assoc 6] at scaled
  have faster := Nat.mul_le_mul_right (3 ^ N) (show a + 1 ≤ 3 * k * b from fast)
  rw [Nat.add_mul, Nat.one_mul] at faster
  have t := cap N
  change 3 ^ N ≤ 6 * b * (m * (run N p).miss)
  omega

/-- **Minimax floor.** Every level-`2^-k` rule has alternative mean delay `≥ 3k`. -/
theorem lattice_floor {k a b : ℕ} {p : Rule} (risk : Level k p) (cap : RMeanLE p a b) :
    3 * k * b ≤ a := by
  apply Nat.le_of_not_gt
  intro fast
  have grow : ∀ j : ℕ, ∃ n, j * 3 ^ n ≤ 6 * b * (run n p).time := by
    intro j
    induction j with
    | zero => exact ⟨0, by simp⟩
    | succ j ih =>
      obtain ⟨n, hn⟩ := ih
      let m := n + (k + 2)
      have hd := deficit risk cap fast n
      change 3 ^ (n + m) ≤ 6 * b * (m * (run (n + m) p).miss) at hd
      refine ⟨n + m, ?_⟩
      rw [Nat.succ_mul]
      apply Nat.le_trans _ (Nat.mul_le_mul_left (6 * b) (extend_cost n m p))
      rw [Nat.mul_add]
      refine Nat.add_le_add ?_ hd
      rw [Nat.pow_add, ← Nat.mul_assoc, ← Nat.mul_assoc]
      exact Nat.mul_le_mul_right _ hn
  obtain ⟨n, hn⟩ := grow (6 * a + 1)
  have hc := Nat.mul_le_mul_left 6 (cap n)
  rw [← Nat.mul_assoc, ← Nat.mul_assoc] at hc
  have bad := Nat.le_of_mul_le_mul_right (Nat.le_trans hn hc)
    (show 0 < 3 ^ n from Nat.pow_pos (by decide))
  omega

/-- **Lattice sharpness**: `3k` is attained by `hit k` and cannot be beaten at level `2^-k`. -/
theorem sharp (k : ℕ) :
    (∃ p, Level k p ∧ RMeanLE p (3 * k) 1) ∧
    (∀ (p : Rule) (a b : ℕ), Level k p → RMeanLE p a b → 3 * k * b ≤ a) :=
  ⟨⟨hit k, funded_upper k⟩, fun _ _ _ => lattice_floor⟩

/-- [WITNESS] `θ = 2` bits: exact censored statistics at horizon 3, mean bound `6` certified,
and `5.99` refuted by the floor. -/
theorem delay_witness :
    Level 2 (hit 2) ∧ RMeanLE (hit 2) 6 1 ∧
    run 3 (hit 2) = ⟨3, 15, 69⟩ ∧ ¬ RMeanLE (hit 2) 599 100 := by
  obtain ⟨risk, cap⟩ := funded_upper 2
  exact ⟨risk, cap, by decide, fun h => by have := lattice_floor risk h; omega⟩

/-- [OBSTRUCTION] Without the level hypothesis the floor fails: `hit 1` has mean `3 < 3·2` but
is not level `2^-2`. -/
theorem delay_obstruction :
    RMeanLE (hit 1) 3 1 ∧ 3 < 3 * 2 ∧ ¬ Level 2 (hit 1) :=
  ⟨by simpa using (funded_upper 1).2, by decide, fun h => absurd (h 1) (by decide)⟩

end Lattice
/-! ## Part C. The Le Cam `log(1/α)/KL` window floor (V6-M33 Part D, ported verbatim for
self-containment; re-checked by this module's own compile) -/

namespace M33Port

noncomputable section

section Floor

variable {Ω : Type*} [Fintype Ω]

/-- Alarm mass of a test under a law (false alarm when the law is the null). -/
def falseAlarm (p : Ω → ℝ) (T : Ω → Bool) : ℝ := ∑ ω, if T ω then p ω else 0

/-- Silent mass of a test under a law (miss when the law is the drifted alternative). -/
def miss (q : Ω → ℝ) (T : Ω → Bool) : ℝ := ∑ ω, if T ω then 0 else q ω

/-- Kullback–Leibler divergence of finite full-support laws (natural log), as in V5-M39. -/
def kl (p q : Ω → ℝ) : ℝ := ∑ ω, p ω * Real.log (p ω / q ω)

theorem falseAlarm_nonneg (p : Ω → ℝ) (hp : ∀ ω, 0 < p ω) (T : Ω → Bool) :
    0 ≤ falseAlarm p T :=
  Finset.sum_nonneg fun ω _ => by split_ifs <;> linarith [hp ω]

theorem falseAlarm_pos (p : Ω → ℝ) (hp : ∀ ω, 0 < p ω) (T : Ω → Bool) (ω₀ : Ω)
    (h : T ω₀ = true) : 0 < falseAlarm p T := by
  have hle : (if T ω₀ then p ω₀ else 0) ≤ falseAlarm p T :=
    Finset.single_le_sum (f := fun ω => if T ω then p ω else 0)
      (fun ω _ => by split_ifs <;> linarith [hp ω]) (Finset.mem_univ ω₀)
  simp [h] at hle
  linarith [hp ω₀]

theorem falseAlarm_add_compl (p : Ω → ℝ) (T : Ω → Bool) :
    falseAlarm p T + falseAlarm p (fun ω => !T ω) = ∑ ω, p ω := by
  unfold falseAlarm
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun ω _ => by cases h : T ω <;> simp [h]

theorem miss_eq_compl (q : Ω → ℝ) (T : Ω → Bool) :
    miss q T = falseAlarm q (fun ω => !T ω) := by
  unfold miss falseAlarm
  exact Finset.sum_congr rfl fun ω _ => by cases h : T ω <;> simp [h]

/-- `x − y ≤ x · log(x / y)` (the scalar Gibbs inequality, with the `0 · log 0 = 0` edge). -/
theorem xlog_ge (x y : ℝ) (hx : 0 ≤ x) (hy : 0 ≤ y) (hxy : 0 < x → 0 < y) :
    x - y ≤ x * Real.log (x / y) := by
  rcases hx.eq_or_lt with h | h
  · rw [← h]
    simp only [zero_sub, zero_mul, neg_nonpos]
    exact hy
  · have hy' := hxy h
    have hl := Real.one_sub_inv_le_log_of_pos (div_pos h hy')
    have h2 := mul_le_mul_of_nonneg_left hl h.le
    rw [inv_div] at h2
    have e : x * (1 - y / x) = x - y := by field_simp
    linarith

/-- **Log-sum inequality on an event.** With `Q = q(T)`, `P = p(T)`:
`Q · log(Q/P) ≤ ∑_{T} q log(q/p)`. Proved from `1 − 1/x ≤ log x`. -/
theorem logsum_event (q p : Ω → ℝ) (hq : ∀ ω, 0 < q ω) (hp : ∀ ω, 0 < p ω) (T : Ω → Bool) :
    falseAlarm q T * Real.log (falseAlarm q T / falseAlarm p T) ≤
      ∑ ω, if T ω then q ω * Real.log (q ω / p ω) else 0 := by
  by_cases hT : ∃ ω, T ω = true
  · obtain ⟨ω₀, h₀⟩ := hT
    have hQ := falseAlarm_pos q hq T ω₀ h₀
    have hP := falseAlarm_pos p hp T ω₀ h₀
    have key : ∀ ω, (if T ω then q ω * Real.log (falseAlarm q T / falseAlarm p T) + q ω -
          p ω * (falseAlarm q T / falseAlarm p T) else 0) ≤
        (if T ω then q ω * Real.log (q ω / p ω) else 0) := by
      intro ω
      split_ifs
      · have hqω := hq ω
        have hpω := hp ω
        have hx : 0 < (q ω / p ω) / (falseAlarm q T / falseAlarm p T) := by positivity
        have hl := Real.one_sub_inv_le_log_of_pos hx
        rw [Real.log_div (by positivity) (by positivity)] at hl
        have h2 := mul_le_mul_of_nonneg_left hl hqω.le
        have e : q ω * (1 - ((q ω / p ω) / (falseAlarm q T / falseAlarm p T))⁻¹) =
            q ω - p ω * (falseAlarm q T / falseAlarm p T) := by
          field_simp
        rw [e] at h2
        linarith
      · exact le_rfl
    have hs := Finset.sum_le_sum fun ω (_ : ω ∈ Finset.univ) => key ω
    have hsum : (∑ ω, if T ω then q ω * Real.log (falseAlarm q T / falseAlarm p T) + q ω -
          p ω * (falseAlarm q T / falseAlarm p T) else 0) =
        falseAlarm q T * Real.log (falseAlarm q T / falseAlarm p T) := by
      have hsplit : ∀ ω, (if T ω then q ω * Real.log (falseAlarm q T / falseAlarm p T) + q ω -
            p ω * (falseAlarm q T / falseAlarm p T) else 0) =
          (if T ω then q ω else 0) * Real.log (falseAlarm q T / falseAlarm p T) +
            (if T ω then q ω else 0) -
            (if T ω then p ω else 0) * (falseAlarm q T / falseAlarm p T) := by
        intro ω
        split_ifs <;> ring
      rw [Finset.sum_congr rfl fun ω _ => hsplit ω, Finset.sum_sub_distrib,
        Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul]
      show falseAlarm q T * Real.log (falseAlarm q T / falseAlarm p T) + falseAlarm q T -
          falseAlarm p T * (falseAlarm q T / falseAlarm p T) =
        falseAlarm q T * Real.log (falseAlarm q T / falseAlarm p T)
      have : falseAlarm p T * (falseAlarm q T / falseAlarm p T) = falseAlarm q T := by
        field_simp
      linarith
    linarith
  · simp only [not_exists, Bool.not_eq_true] at hT
    simp [falseAlarm, hT]

/-- **Event data-processing inequality.** Collapsing the window space to the binary event
`{alarm, silent}` cannot increase KL. -/
theorem event_dpi (q p : Ω → ℝ) (hq : ∀ ω, 0 < q ω) (hp : ∀ ω, 0 < p ω) (T : Ω → Bool) :
    falseAlarm q T * Real.log (falseAlarm q T / falseAlarm p T) +
        falseAlarm q (fun ω => !T ω) *
          Real.log (falseAlarm q (fun ω => !T ω) / falseAlarm p (fun ω => !T ω)) ≤
      kl q p := by
  have hk : kl q p = (∑ ω, if T ω then q ω * Real.log (q ω / p ω) else 0) +
      ∑ ω, if (!T ω) then q ω * Real.log (q ω / p ω) else 0 := by
    unfold kl
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun ω _ => by cases h : T ω <;> simp
  rw [hk]
  exact add_le_add (logsum_event q p hq hp T) (logsum_event q p hq hp fun ω => !T ω)

/-- **The `log(1/α)` event floor.** Every test with false alarm `≤ α` under `p` and miss `≤ β`
under `q` (`0 < α ≤ 1`) forces `(1 − β) · log(1/α) − 1 ≤ KL(q‖p)`. -/
theorem kl_event_floor (q p : Ω → ℝ) (hq : ∀ ω, 0 < q ω) (hp : ∀ ω, 0 < p ω)
    (hq1 : ∑ ω, q ω = 1) (hp1 : ∑ ω, p ω = 1) (T : Ω → Bool) {α β : ℝ} (hα : 0 < α)
    (hα1 : α ≤ 1) (hfa : falseAlarm p T ≤ α) (hmiss : miss q T ≤ β) :
    (1 - β) * Real.log (1 / α) - 1 ≤ kl q p := by
  set D := falseAlarm q T with hD
  set a := falseAlarm p T with ha
  set Dc := falseAlarm q (fun ω => !T ω) with hDc
  set ac := falseAlarm p (fun ω => !T ω) with hac
  have hdpi := event_dpi q p hq hp T
  have hDD : D + Dc = 1 := by rw [hD, hDc, falseAlarm_add_compl, hq1]
  have haa : a + ac = 1 := by rw [ha, hac, falseAlarm_add_compl, hp1]
  have hD0 : 0 ≤ D := falseAlarm_nonneg q hq T
  have ha0 : 0 ≤ a := falseAlarm_nonneg p hp T
  have hDc0 : 0 ≤ Dc := falseAlarm_nonneg q hq _
  have hac0 : 0 ≤ ac := falseAlarm_nonneg p hp _
  have hDβ : 1 - β ≤ D := by
    have : miss q T = Dc := miss_eq_compl q T
    linarith
  have hL : 0 ≤ Real.log (1 / α) := by
    rw [one_div, Real.log_inv]
    linarith [Real.log_nonpos hα.le hα1]
  have hcomp : Dc - ac ≤ Dc * Real.log (Dc / ac) := by
    refine xlog_ge Dc ac hDc0 hac0 fun hpos => ?_
    by_contra hnot
    have hac' : ac = 0 := le_antisymm (not_lt.1 hnot) hac0
    have hall : ∀ ω, (!T ω) = false := by
      intro ω
      by_contra hω
      have := falseAlarm_pos p hp (fun ω => !T ω) ω (by simpa using hω)
      linarith
    have : Dc = 0 := by
      rw [hDc]
      simp [falseAlarm, hall]
    linarith
  by_cases hT : ∃ ω, T ω = true
  · obtain ⟨ω₀, h₀⟩ := hT
    have hDpos : 0 < D := falseAlarm_pos q hq T ω₀ h₀
    have hapos : 0 < a := falseAlarm_pos p hp T ω₀ h₀
    have hlogD : D - 1 ≤ D * Real.log D := by
      have := xlog_ge D 1 hD0 zero_le_one (fun _ => one_pos)
      rwa [div_one] at this
    have hloga : Real.log (1 / α) ≤ -Real.log a := by
      rw [one_div, Real.log_inv, neg_le_neg_iff]
      exact Real.log_le_log hapos hfa
    have hsplit : D * Real.log (D / a) = D * Real.log D + D * (-Real.log a) := by
      rw [Real.log_div hDpos.ne' hapos.ne']
      ring
    have h1 : (1 - β) * Real.log (1 / α) ≤ D * (-Real.log a) :=
      calc (1 - β) * Real.log (1 / α) ≤ D * Real.log (1 / α) :=
            mul_le_mul_of_nonneg_right hDβ hL
        _ ≤ D * (-Real.log a) := mul_le_mul_of_nonneg_left hloga hD0
    linarith
  · simp only [not_exists, Bool.not_eq_true] at hT
    have hDz : D = 0 := by
      rw [hD]
      simp [falseAlarm, hT]
    have hz : D * Real.log (D / a) = 0 := by rw [hDz, zero_mul]
    have h1 : (1 - β) * Real.log (1 / α) ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg (by linarith) hL
    linarith

end Floor

/-! ### i.i.d. windows (KL tensorization ported verbatim from V5-M39 for self-containment) -/

section Window

variable {X : Type*} [Fintype X]

/-- The i.i.d. law of an `n`-window. -/
def iid (p : X → ℝ) (n : ℕ) : (Fin n → X) → ℝ := fun ω => ∏ i, p (ω i)

omit [Fintype X] in
theorem iid_pos {p : X → ℝ} (hp : ∀ a, 0 < p a) (n : ℕ) (ω : Fin n → X) : 0 < iid p n ω :=
  Finset.prod_pos (fun i _ => hp (ω i))

theorem sum_iid {p : X → ℝ} (hp1 : ∑ a, p a = 1) (n : ℕ) : ∑ ω, iid p n ω = 1 := by
  unfold iid
  rw [← Fintype.sum_pow, hp1, one_pow]

theorem sum_iid_mul (p : X → ℝ) (hp1 : ∑ a, p a = 1) (n : ℕ) (i : Fin n) (g : X → ℝ) :
    ∑ ω : Fin n → X, iid p n ω * g (ω i) = ∑ a, p a * g a := by
  classical
  let F : Fin n → X → ℝ := fun j a => if j = i then p a * g a else p a
  have hF : ∀ ω : Fin n → X, iid p n ω * g (ω i) = ∏ j, F j (ω j) := by
    intro ω
    have : ∀ j, F j (ω j) = p (ω j) * (if j = i then g (ω j) else 1) := by
      intro j
      by_cases h : j = i <;> simp [F, h]
    rw [Finset.prod_congr rfl (fun j _ => this j), Finset.prod_mul_distrib,
      Finset.prod_ite_eq' Finset.univ i (fun j => g (ω j))]
    simp [iid]
  rw [Finset.sum_congr rfl (fun ω _ => hF ω), ← Fintype.prod_sum]
  have hcol : ∀ j, ∑ a, F j a = if j = i then ∑ a, p a * g a else 1 := by
    intro j
    by_cases h : j = i <;> simp [F, h, hp1]
  rw [Finset.prod_congr rfl (fun j _ => hcol j), Finset.prod_ite_eq' Finset.univ i]
  simp

/-- **KL tensorization** (V5-M39 `kl_iid`). `KL(pⁿ ‖ qⁿ) = n · KL(p ‖ q)`. -/
theorem kl_iid {p q : X → ℝ} (hp : ∀ a, 0 < p a) (hq : ∀ a, 0 < q a)
    (hp1 : ∑ a, p a = 1) (n : ℕ) : kl (iid p n) (iid q n) = n * kl p q := by
  unfold kl
  have hlog : ∀ ω : Fin n → X,
      Real.log (iid p n ω / iid q n ω) = ∑ i, Real.log (p (ω i) / q (ω i)) := by
    intro ω
    unfold iid
    rw [← Finset.prod_div_distrib, Real.log_prod]
    intro i _
    exact (div_pos (hp _) (hq _)).ne'
  simp_rw [hlog, Finset.mul_sum]
  rw [Finset.sum_comm]
  rw [show (∑ i : Fin n, ∑ ω : Fin n → X, iid p n ω * Real.log (p (ω i) / q (ω i))) =
      ∑ _i : Fin n, ∑ a, p a * Real.log (p a / q a) from
    Finset.sum_congr rfl (fun i _ => sum_iid_mul p hp1 n i (fun a => Real.log (p a / q a)))]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Finset.mul_sum]

/-- **Le Cam `log(1/α)/KL` detection-delay floor.** Every alarm on `n`-windows with false
alarm `≤ α` under the i.i.d. null and miss `≤ β` under the i.i.d. drift satisfies
`(1 − β) · log(1/α) − 1 ≤ n · KL(q‖p)`. -/
theorem delay_floor {p q : X → ℝ} (hp : ∀ a, 0 < p a) (hq : ∀ a, 0 < q a)
    (hp1 : ∑ a, p a = 1) (hq1 : ∑ a, q a = 1) (n : ℕ) (T : (Fin n → X) → Bool) {α β : ℝ}
    (hα : 0 < α) (hα1 : α ≤ 1) (hfa : falseAlarm (iid p n) T ≤ α)
    (hmiss : miss (iid q n) T ≤ β) :
    (1 - β) * Real.log (1 / α) - 1 ≤ n * kl q p := by
  rw [← kl_iid hq hp hq1 n]
  exact kl_event_floor (iid q n) (iid p n) (iid_pos hq n) (iid_pos hp n) (sum_iid hq1 n)
    (sum_iid hp1 n) T hα hα1 hfa hmiss

/-- The delay floor in quotient form: `n ≥ ((1 − β) log(1/α) − 1) / KL(q‖p)`. -/
theorem delay_floor_div {p q : X → ℝ} (hp : ∀ a, 0 < p a) (hq : ∀ a, 0 < q a)
    (hp1 : ∑ a, p a = 1) (hq1 : ∑ a, q a = 1) (hkl : 0 < kl q p) (n : ℕ)
    (T : (Fin n → X) → Bool) {α β : ℝ} (hα : 0 < α) (hα1 : α ≤ 1)
    (hfa : falseAlarm (iid p n) T ≤ α) (hmiss : miss (iid q n) T ≤ β) :
    ((1 - β) * Real.log (1 / α) - 1) / kl q p ≤ n := by
  rw [div_le_iff₀ hkl]
  exact delay_floor hp hq hp1 hq1 n T hα hα1 hfa hmiss

end Window

end

end M33Port

/-! ## Part D. Composition on the dyadic lattice, witnesses and obstructions -/

section Compose

/-- The ternary dyadic-lattice alternative: letter `true` (weight 2, `+1` bit), letter `false`
(weight 1, `−1` bit). The null is `1/3, 2/3`, so each increment is the exact `log₂` likelihood
ratio and the drift `μ/W = 1/3` bit is exactly `KL(q‖p)` in bits. -/
def tern : Law Bool := ⟨[true, false], fun b => cond b 2 1, fun b => cond b 1 (-1)⟩

theorem tern_A : tern.A = [true, false] := rfl
theorem tern_w_true : tern.w true = 2 := rfl
theorem tern_w_false : tern.w false = 1 := rfl
theorem tern_z_true : tern.z true = 1 := rfl
theorem tern_z_false : tern.z false = -1 := rfl
theorem mass_tern : mass tern = 3 := by decide
theorem mu_tern : mu tern = 1 := by decide

/-- **Upper == Lower on the lattice.** The autonomous-birth ledger at funded level `θ = k` bits has
mean delay exactly `3k = θ / KL`: `3k` is a certified mean bound and nothing below `3k` is. -/
theorem tern_exact (k : ℕ) (hk : 0 < k) :
    MeanLE tern k (3 * k) 1 ∧ ∀ a b : ℤ, 0 < b → MeanLE tern k a b → 3 * k * b ≤ a := by
  have hk' : (0 : ℤ) < k := by exact_mod_cast hk
  obtain ⟨hU, -, hL⟩ := wald_delay_sandwich_upper_lower tern k 1 1 (by decide) (by decide)
    (by decide) (by decide) (by decide) hk' (by norm_num) (by norm_num)
  rw [mass_tern, mu_tern, show ((k : ℤ) - 1 + 1) * 3 = 3 * k by ring] at hU
  refine ⟨hU, fun a b hb hm => ?_⟩
  have := hL a b hb hm
  rw [mass_tern, mu_tern] at this
  linarith

/-- The integer Wald ledger and the Stage-1 funded rule are the same process: equal censored time
at every horizon, for every gap `j` to the threshold. -/
theorem bridge_time (θ : ℤ) (n j : ℕ) :
    ((Lattice.run n (Lattice.hit j)).time : ℤ) = tm tern θ n (θ - j) := by
  induction n generalizing j with
  | zero =>
    simp only [Lattice.run]
    split <;> rfl
  | succ n ih =>
    cases j with
    | zero =>
      simp only [Lattice.atZero, Nat.cast_zero, sub_zero, tm_stop tern θ θ (n + 1) le_rfl]
    | succ j =>
      have h : ¬ θ ≤ θ - ((j + 1 : ℕ) : ℤ) := by push_cast; omega
      rw [Lattice.node, tm_succ tern n h, mass_tern]
      simp only [Lattice.fork, tern_A, lsum_cons, lsum_nil, tern_w_true, tern_w_false,
        tern_z_true, tern_z_false]
      rw [show θ - ((j + 1 : ℕ) : ℤ) + 1 = θ - (j : ℤ) by push_cast; ring,
        show θ - ((j + 1 : ℕ) : ℤ) + -1 = θ - ((j + 2 : ℕ) : ℤ) by push_cast; ring,
        ← ih j, ← ih (j + 2)]
      push_cast
      ring

/-- **Sharp dyadic-lattice delay, exact.** At funded level `2^-k` (`θ = k` bits, `KL = 1/3` bit):
(i) the birth ledger's mean delay is certified `≤ 3k`; (ii) no certified bound below `3k` exists
(Upper == Lower = `3k`); (iii) the ledger IS the Stage-1 funded rule `hit k`; (iv) `hit k` is anytime
level `2^-k`; (v) every level-`2^-k` rule has mean `≥ 3k`. Hence autonomous birth attains the
minimax optimal detection speed, with zero overshoot loss. -/
theorem sharp_dyadic_lattice_delay_exact (k : ℕ) (hk : 0 < k) :
    MeanLE tern k (3 * k) 1 ∧
    (∀ a b : ℤ, 0 < b → MeanLE tern k a b → 3 * k * b ≤ a) ∧
    (∀ n, ((Lattice.run n (Lattice.hit k)).time : ℤ) = tm tern k n 0) ∧
    Lattice.Level k (Lattice.hit k) ∧
    (∀ (p : Lattice.Rule) (a b : ℕ), Lattice.Level k p → Lattice.RMeanLE p a b →
      3 * k * b ≤ a) := by
  obtain ⟨hU, hL⟩ := tern_exact k hk
  refine ⟨hU, hL, fun n => ?_, (Lattice.funded_upper k).1,
    fun _ _ _ hr hc => Lattice.lattice_floor hr hc⟩
  have := bridge_time (k : ℤ) n k
  rwa [sub_self] at this

/-- Lattice null letter law (`true` w.p. `1/3`). -/
noncomputable def p3 : Bool → ℝ
  | true => 1 / 3
  | false => 2 / 3

/-- Lattice alternative letter law (`true` w.p. `2/3`). -/
noncomputable def q3 : Bool → ℝ
  | true => 2 / 3
  | false => 1 / 3

/-- `KL(q‖p) = (ln 2)/3` nats `= 1/3` bit: the drift of the integer ledger, in nats. -/
theorem kl_q3_p3 : M33Port.kl q3 p3 = Real.log 2 / 3 := by
  unfold M33Port.kl
  rw [Fintype.sum_bool]
  simp only [q3, p3]
  rw [show (2 / 3 : ℝ) / (1 / 3) = 2 by norm_num, show (1 / 3 : ℝ) / (2 / 3) = 2⁻¹ by norm_num,
    Real.log_inv]
  ring

/-- **Composition with V6-M33's `delay_floor`.** On the dyadic lattice at level `α = 2^-k`:
every FIXED-window test with false alarm `≤ 2^-k` and miss `≤ β` needs
`n ≥ (1 − β)·3k − 3/ln 2` samples (Le Cam floor, `θ/KL = 3k` leading term), while the SEQUENTIAL
autonomous-birth ledger has mean delay exactly `3k` (certified, and unbeatable as a bound). -/
theorem composed_with_v6m33_delay_floor (k : ℕ) (hk : 0 < k) :
    (∀ (n : ℕ) (T : (Fin n → Bool) → Bool) (β : ℝ),
        M33Port.falseAlarm (M33Port.iid p3 n) T ≤ (1 / 2) ^ k →
        M33Port.miss (M33Port.iid q3 n) T ≤ β →
        (1 - β) * (3 * k) - 3 / Real.log 2 ≤ n) ∧
    MeanLE tern k (3 * k) 1 ∧ (∀ a b : ℤ, 0 < b → MeanLE tern k a b → 3 * k * b ≤ a) := by
  refine ⟨fun n T β hfa hmiss => ?_, (tern_exact k hk).1, (tern_exact k hk).2⟩
  have hp : ∀ a, 0 < p3 a := fun a => by cases a <;> norm_num [p3]
  have hq : ∀ a, 0 < q3 a := fun a => by cases a <;> norm_num [q3]
  have hp1 : ∑ a, p3 a = 1 := by rw [Fintype.sum_bool]; norm_num [p3]
  have hq1 : ∑ a, q3 a = 1 := by rw [Fintype.sum_bool]; norm_num [q3]
  have hα : (0 : ℝ) < (1 / 2) ^ k := by positivity
  have hα1 : ((1 : ℝ) / 2) ^ k ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
  have hf := M33Port.delay_floor hp hq hp1 hq1 n T hα hα1 hfa hmiss
  rw [kl_q3_p3, one_div_pow, one_div_one_div, Real.log_pow] at hf
  have hl : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hy : 3 / Real.log 2 * Real.log 2 = 3 := div_mul_cancel₀ 3 hl.ne'
  have h2 := mul_le_mul_of_nonneg_left hf (show 0 ≤ 3 / Real.log 2 by positivity)
  have e1 : 3 / Real.log 2 * Real.log 2 * (k : ℝ) = 3 * k := by rw [hy]
  have e2 : 3 / Real.log 2 * Real.log 2 * (β * k) = 3 * (β * k) := by rw [hy]
  have e3 : 3 / Real.log 2 * Real.log 2 * (n : ℝ) = 3 * n := by rw [hy]
  nlinarith [h2, e1, e2, e3]

/-- [WITNESS] Lattice, `θ = 2` bits, horizon 3: survival 15, censored time 69, censored ledger 23;
Wald `3·23 = 1·69` exactly; and the integer ledger equals the Stage-1 `run 3 (hit 2)`. -/
theorem lattice_wald_witness :
    sv tern 2 3 0 = 15 ∧ tm tern 2 3 0 = 69 ∧ sm tern 2 3 0 = 23 ∧
    mass tern * sm tern 2 3 0 = mu tern * tm tern 2 3 0 ∧
    ((Lattice.run 3 (Lattice.hit 2)).time : ℤ) = tm tern 2 3 0 := by decide

/-- A non-lattice law: `+2` bits or `−1` bit with equal weight (`W = 2`, `μ = 1`, drift `1/2`). -/
def skew : Law Bool := ⟨[true, false], fun _ => 1, fun b => cond b 2 (-1)⟩

/-- [WITNESS] Non-lattice sandwich at `θ = 3`, `D = 2`, `Lb = 1`: `6 ≤ E[τ] ≤ 8` (certified upper
bound `8`; no certified bound below `6`), with exact horizon-6 statistics `(19, 266, 133)` and
`2·133 = 1·266`. -/
theorem skew_sandwich_witness :
    MeanLE skew 3 8 1 ∧ (∀ a b : ℤ, 0 < b → MeanLE skew 3 a b → 6 * b ≤ a) ∧
    sv skew 3 6 0 = 19 ∧ tm skew 3 6 0 = 266 ∧ sm skew 3 6 0 = 133 ∧
    mass skew * sm skew 3 6 0 = mu skew * tm skew 3 6 0 := by
  obtain ⟨hU, -, hL⟩ := wald_delay_sandwich_upper_lower skew 3 2 1 (by decide) (by decide)
    (by decide) (by decide) (by decide) (by norm_num) (by norm_num) (by norm_num)
  have hm : mass skew = 2 := by decide
  have hu : mu skew = 1 := by decide
  rw [hm, hu, show ((3 : ℤ) - 1 + 2) * 2 = 8 by norm_num] at hU
  refine ⟨hU, fun a b hb h => ?_, by decide, by decide, by decide, by decide⟩
  have := hL a b hb h
  rw [hm, hu] at this
  linarith

/-- The symmetric `±1`-bit walk: alternative = null, `KL = 0`. -/
def symLaw : Law Bool := ⟨[true, false], fun _ => 1, fun b => cond b 1 (-1)⟩

/-- [OBSTRUCTION] **Zero KL ⇒ infinite birth delay.** For every positive threshold no finite mean
bound exists: positive drift (`KL > 0`) is necessary for the sandwich. -/
theorem kl_zero_infinite_delay (θ : ℤ) (hθ : 0 < θ) (a b : ℤ) (hb : 0 < b) :
    ¬ MeanLE symLaw θ a b := by
  intro h
  have := wald_lower symLaw θ 1 (by decide) (by decide) (by decide) (by decide) hθ
    (by norm_num) a b hb h
  have hm : mass symLaw = 2 := by decide
  have hu : mu symLaw = 0 := by decide
  rw [hm, hu] at this
  nlinarith [mul_pos hθ hb]

/-- Deterministic `+2`-bit increments. -/
def jump2 : Law Unit := ⟨[()], fun _ => 1, fun _ => 2⟩

/-- [OBSTRUCTION] **The overshoot term is necessary.** At `θ = 1` with `+2`-bit steps, `E[τ] = 1`
attains the upper end `(θ + D − 1)/δ = 1`, while `θ/δ = 1/2` is NOT a valid mean bound. -/
theorem overshoot_term_needed :
    MeanLE jump2 1 ((1 - 1 + 2) * mass jump2) (mu jump2) ∧ MeanLE jump2 1 1 1 ∧
    ¬ MeanLE jump2 1 1 2 := by
  have hU := wald_upper jump2 1 2 (by decide) (by decide) (by norm_num) (by decide) (by norm_num)
  refine ⟨hU, fun n => ?_, fun h => absurd (h 1) (by decide)⟩
  have hm : mass jump2 = 1 := by decide
  have hu : mu jump2 = 2 := by decide
  have := hU n
  rw [hm, hu] at this
  rw [hm]
  linarith

end Compose

end Jubilee.V7M27

#print axioms Jubilee.V7M27.wald_identity
#print axioms Jubilee.V7M27.tm_step
#print axioms Jubilee.V7M27.wald_upper
#print axioms Jubilee.V7M27.harmonic_divergence
#print axioms Jubilee.V7M27.wald_lower
#print axioms Jubilee.V7M27.wald_delay_sandwich_upper_lower
#print axioms Jubilee.V7M27.k_factorial_order_invariance
#print axioms Jubilee.V7M27.Lattice.funded_upper
#print axioms Jubilee.V7M27.Lattice.lattice_floor
#print axioms Jubilee.V7M27.Lattice.sharp
#print axioms Jubilee.V7M27.Lattice.delay_witness
#print axioms Jubilee.V7M27.Lattice.delay_obstruction
#print axioms Jubilee.V7M27.M33Port.delay_floor
#print axioms Jubilee.V7M27.tern_exact
#print axioms Jubilee.V7M27.bridge_time
#print axioms Jubilee.V7M27.sharp_dyadic_lattice_delay_exact
#print axioms Jubilee.V7M27.kl_q3_p3
#print axioms Jubilee.V7M27.composed_with_v6m33_delay_floor
#print axioms Jubilee.V7M27.lattice_wald_witness
#print axioms Jubilee.V7M27.skew_sandwich_witness
#print axioms Jubilee.V7M27.kl_zero_infinite_delay
#print axioms Jubilee.V7M27.overshoot_term_needed