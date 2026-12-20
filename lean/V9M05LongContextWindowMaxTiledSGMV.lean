import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.GroupWithZero.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
# V9-M05 — Ultra-long context (128K–1M): mean-pool dilution sharp law, zero-dilution
# window-max SAFETY cover, optimal tiled prefill SGMV and the prefix-cache timing wall

Domain F1, Stage-2 miner `V9-M05` (brain: Claude). Fuses Claude Stage-1 barriers F1-B07/F1-B08
with Track-B Stage-1 barrier F1-B05.

* Part I   — Mean-pool dilution. With `m` signal tokens and `n` orthonormal distractors the
             pooled cosine is exactly `m / √(m² + n)` (an `O(1/√N)` law, invariant under the
             `1/(m+n)` mean scaling), and `cos² ≥ 1/q ↔ n ≤ (q-1)·m²` (`dilution_iff`). Head+tail
             truncation is complete iff `n ≤ h + t`; past that a middle needle is invisible.
* Part II  — Overlapping window-max cover. Windows of width `w ≥ d` at stride `w - d + 1` contain
             every span of length `≤ d`, so a span-local detector fires on the windows iff it
             fires on a global scan (`window_max_zero_dilution_complete`), with a needle score
             independent of `n`. Stride `w - d + 1` is the largest that works (`stride_sharp`).
             Boundary: max over more windows can only raise the null score.
* Part III — Tiled SGMV. Under a per-launch cap `C` (gridDim.y = 65535 or a workspace budget),
             `⌈N / C⌉` launches suffice and no fewer do (`tile_optimum`); tiled output equals
             untiled output for any plan. A signed `H`-bit index is exact iff the offset is
             `< H`, so the whole `B × T × D` grid is int32-exact iff `B·T·D ≤ 2^31`;
             at `B=16, T=131072, D=8192` int32 wraps and int64 is exact (`last_address_64bit_safe`).
* Part IV  — Prefix-cache timing. Values agree Hot == Cold but the hit bit differs; for any
             TTFT model, hit/miss is unobservable iff the cache gives no speedup
             (`prefix_cache_timing_wall`). Padding and tenant partitions are the bounded fixes.

Targeted Mathlib imports only. No proof holes, no custom axioms (see `#print axioms` at the end).
-/

set_option autoImplicit false

namespace JubileeV9.M05

open Finset

/-! ## Part I — mean-pool dilution and head+tail blindness -/

noncomputable section

/-- Euclidean dot product on `Fin k → ℝ`. -/
def dot {k : Nat} (u v : Fin k → ℝ) : ℝ := ∑ i, u i * v i

/-- Cosine similarity. -/
def cosSim {k : Nat} (u v : Fin k → ℝ) : ℝ :=
  dot u v / (Real.sqrt (dot u u) * Real.sqrt (dot v v))

/-- Summed (unnormalised) pool of `m` copies of the unit signal direction `e₀` and `n`
mutually orthonormal unit distractors `e₁ … eₙ`: coordinate `0` holds `m`, every other
coordinate holds `1`. -/
def pooled (m n : Nat) : Fin (n + 1) → ℝ :=
  Fin.cons (m : ℝ) (fun _ : Fin n => (1 : ℝ))

/-- The signal (routing intent) direction `e₀`. -/
def signalDir (n : Nat) : Fin (n + 1) → ℝ :=
  Fin.cons (1 : ℝ) (fun _ : Fin n => (0 : ℝ))

/-- Uniform mean pool over the `m + n` tokens. -/
def meanPool (m n : Nat) : Fin (n + 1) → ℝ :=
  fun i => (1 / ((m : ℝ) + n)) * pooled m n i

theorem dot_pooled_signal (m n : Nat) : dot (pooled m n) (signalDir n) = m := by
  simp [dot, pooled, signalDir, Fin.sum_univ_succ]

theorem dot_signal_signal (n : Nat) : dot (signalDir n) (signalDir n) = 1 := by
  simp [dot, signalDir, Fin.sum_univ_succ]

theorem dot_pooled_pooled (m n : Nat) : dot (pooled m n) (pooled m n) = (m : ℝ) ^ 2 + n := by
  simp [dot, pooled, Fin.sum_univ_succ, sq]

/-- Cosine is invariant under positive rescaling of its first argument. -/
theorem cosSim_smul_left {k : Nat} (c : ℝ) (hc : 0 < c) (u v : Fin k → ℝ) :
    cosSim (fun i => c * u i) v = cosSim u v := by
  have h1 : dot (fun i => c * u i) v = c * dot u v := by
    simp only [dot]
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  have h2 : dot (fun i => c * u i) (fun i => c * u i) = c ^ 2 * dot u u := by
    simp only [dot]
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [cosSim, cosSim, h1, h2, Real.sqrt_mul (by positivity), Real.sqrt_sq hc.le, mul_assoc c,
    mul_div_mul_left _ _ hc.ne']

/-- **Exact dilution law.** The pooled cosine is `m / √(m² + n)`. -/
theorem cos_pooled (m n : Nat) :
    cosSim (pooled m n) (signalDir n) = m / Real.sqrt ((m : ℝ) ^ 2 + n) := by
  rw [cosSim, dot_pooled_signal, dot_pooled_pooled, dot_signal_signal, Real.sqrt_one, mul_one]

/-- The mean pool (divide by `m + n`) has exactly the same cosine: dilution is not an artefact
of normalisation. -/
theorem cos_meanPool (m n : Nat) (h : 0 < m + n) :
    cosSim (meanPool m n) (signalDir n) = m / Real.sqrt ((m : ℝ) ^ 2 + n) := by
  have hpos : (0 : ℝ) < (m : ℝ) + n := by exact_mod_cast h
  unfold meanPool
  rw [cosSim_smul_left _ (one_div_pos.mpr hpos), cos_pooled]

/-- `O(1/√N)` form: `cos · √(m² + n) = m`. -/
theorem cos_mul_sqrt_eq (m n : Nat) (hm : 0 < m) :
    cosSim (pooled m n) (signalDir n) * Real.sqrt ((m : ℝ) ^ 2 + n) = m := by
  have hm' : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hs : 0 < Real.sqrt ((m : ℝ) ^ 2 + n) :=
    Real.sqrt_pos.mpr (add_pos_of_pos_of_nonneg (pow_pos hm' 2) (Nat.cast_nonneg n))
  rw [cos_pooled, div_mul_cancel₀ _ hs.ne']

theorem cos_sq_pooled (m n : Nat) :
    (cosSim (pooled m n) (signalDir n)) ^ 2 = (m : ℝ) ^ 2 / ((m : ℝ) ^ 2 + n) := by
  rw [cos_pooled, div_pow, Real.sq_sqrt (by positivity)]

/-- **Sharp dilution law (`dilution_iff`).** For `m > 0` signal tokens, `n` orthonormal
distractors and any threshold `q > 0`: `cos² ≥ 1/q ↔ n ≤ (q - 1)·m²`. Both directions are
exact, so `(q - 1)·m²` is the critical context length (Upper == Lower). -/
theorem dilution_iff (m n : Nat) (q : ℝ) (hm : 0 < m) (hq : 0 < q) :
    1 / q ≤ (cosSim (pooled m n) (signalDir n)) ^ 2 ↔ (n : ℝ) ≤ (q - 1) * (m : ℝ) ^ 2 := by
  have hm' : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hden : (0 : ℝ) < (m : ℝ) ^ 2 + n :=
    add_pos_of_pos_of_nonneg (pow_pos hm' 2) (Nat.cast_nonneg n)
  rw [cos_sq_pooled, div_le_div_iff₀ hq hden]
  constructor <;> intro h <;> linarith

/-- **Obstruction (collapse).** Past the critical length the routing cosine falls strictly
below every fixed threshold. -/
theorem dilution_collapse (m n : Nat) (q : ℝ) (hm : 0 < m) (hq : 0 < q)
    (hn : (q - 1) * (m : ℝ) ^ 2 < n) :
    (cosSim (pooled m n) (signalDir n)) ^ 2 < 1 / q := by
  have h := (dilution_iff m n q hm hq).not.mpr (not_le.mpr hn)
  exact not_le.mp h

/-- Witness I-A: `m = 64` intent tokens, threshold `cos ≥ 1/2` (`q = 4`). The critical length is
exactly `3·64² = 12288`: it holds there and fails one token later. -/
theorem witness_dilution_threshold :
    1 / (4 : ℝ) ≤ (cosSim (pooled 64 12288) (signalDir 12288)) ^ 2 ∧
    ¬ (1 / (4 : ℝ) ≤ (cosSim (pooled 64 12289) (signalDir 12289)) ^ 2) := by
  refine ⟨(dilution_iff 64 12288 4 (by norm_num) (by norm_num)).mpr (by norm_num), ?_⟩
  rw [dilution_iff 64 12289 4 (by norm_num) (by norm_num)]
  norm_num

/-- Witness I-B: every context longer than 12288 tokens (so every 128K, 200K and 1M prompt)
has collapsed the 64-token intent below `cos = 1/2`; and the closed form gives `cos² = 9/16`
at `m = 3, n = 7`. -/
theorem witness_dilution_longctx :
    (∀ n : Nat, 12288 < n → (cosSim (pooled 64 n) (signalDir n)) ^ 2 < 1 / 4) ∧
    (12288 < 131072 ∧ 12288 < 200000 ∧ 12288 < 1000000) ∧
    (cosSim (pooled 3 7) (signalDir 7)) ^ 2 = 9 / 16 := by
  refine ⟨fun n hn => dilution_collapse 64 n 4 (by norm_num) (by norm_num) ?_, by decide, ?_⟩
  · have : (12288 : ℝ) < n := by exact_mod_cast hn
    linarith [show ((4 : ℝ) - 1) * ((64 : ℕ) : ℝ) ^ 2 = 12288 by norm_num]
  · rw [cos_sq_pooled]
    norm_num

end

/-- Head+tail truncation (`head = h`, `tail = t`) keeps token `pos` of an `n`-token prompt. -/
def headTailKeeps (n h t pos : Nat) : Bool := decide (pos < h) || decide (n - t ≤ pos)

/-- **Head+tail completeness iff.** Head+tail truncation keeps every token iff `n ≤ h + t`;
there is no head/tail budget that is complete for longer prompts. -/
theorem headTail_complete_iff (n h t : Nat) :
    (∀ pos, pos < n → headTailKeeps n h t pos = true) ↔ n ≤ h + t := by
  constructor
  · intro hall
    by_contra hc
    have hk := hall h (by omega)
    simp only [headTailKeeps, Bool.or_eq_true, decide_eq_true_eq] at hk
    omega
  · intro hle pos _
    simp only [headTailKeeps, Bool.or_eq_true, decide_eq_true_eq]
    omega

/-- **Obstruction (middle blindness).** Once `n > h + t`, the token at position `h` (and every
token up to `n - t - 1`) is dropped: a SAFETY needle there is never seen. -/
theorem headTail_middle_blind (n h t pos : Nat) (hlo : h ≤ pos) (hhi : pos + t < n) :
    headTailKeeps n h t pos = false := by
  simp only [headTailKeeps, Bool.or_eq_false_iff, decide_eq_false_iff_not]
  omega

/-- Witness: the live `128 + 384` window misses a needle at token 50,000 of 200K and at token
500,000 of 1M, and is complete at exactly 512 tokens. -/
theorem witness_headTail :
    headTailKeeps 200000 128 384 50000 = false ∧
    headTailKeeps 1000000 128 384 500000 = false ∧
    (∀ pos, pos < 512 → headTailKeeps 512 128 384 pos = true) :=
  ⟨headTail_middle_blind 200000 128 384 50000 (by decide) (by decide),
   headTail_middle_blind 1000000 128 384 500000 (by decide) (by decide),
   (headTail_complete_iff 512 128 384).mpr (by decide)⟩

/-! ## Part II — zero-dilution overlapping window-max SAFETY cover -/

/-- Optimal stride for windows of width `w` that must contain every span of length `≤ d`. -/
def winStride (w d : Nat) : Nat := w + 1 - d

/-- Number of windows for an `n`-token prompt. Window `j` is `[j·s, min (j·s + w) n)`. -/
def winCount (n w d : Nat) : Nat := (n - d) / winStride w d + 1

/-- Window `j` (stride `s`, width `w`) contains the span `[pos, pos + b)`. -/
def winHolds (s w j pos b : Nat) : Bool :=
  decide (j * s ≤ pos) && decide (pos + b ≤ j * s + w)

/-- Some window among the first `cnt` contains the span. -/
def coveredB (cnt s w pos b : Nat) : Bool :=
  (List.range cnt).any (fun j => winHolds s w j pos b)

/-- **Cover completeness.** Every span of length `b ≤ d ≤ w` inside the prompt lies wholly
inside some window. No seam is missed, for every `n` (128K, 1M, …). -/
theorem window_cover_complete (n w d pos b : Nat) (hdw : d ≤ w) (hb : b ≤ d)
    (hpos : pos + b ≤ n) :
    coveredB (winCount n w d) (winStride w d) w pos b = true := by
  have hs : 0 < winStride w d := by unfold winStride; omega
  rw [coveredB, List.any_eq_true]
  refine ⟨min pos (n - d) / winStride w d, List.mem_range.mpr ?_, ?_⟩
  · unfold winCount
    exact Nat.lt_succ_of_le (Nat.div_le_div_right (Nat.min_le_right _ _))
  · have hlo : min pos (n - d) / winStride w d * winStride w d ≤ min pos (n - d) :=
      Nat.div_mul_le_self _ _
    have hhi : min pos (n - d) <
        min pos (n - d) / winStride w d * winStride w d + winStride w d := by
      have h1 := (Nat.div_lt_iff_lt_mul hs).mp (Nat.lt_add_one (min pos (n - d) / winStride w d))
      rw [Nat.add_mul, Nat.one_mul] at h1
      exact h1
    simp only [winHolds, Bool.and_eq_true, decide_eq_true_eq]
    generalize min pos (n - d) / winStride w d * winStride w d = a at hlo hhi ⊢
    unfold winStride at hhi
    omega

/-- Global scan: some span of length `≤ d` in the prompt fires the span-local detector. -/
def globalScan (n d : Nat) (det : Nat → Nat → Bool) : Prop :=
  ∃ pos b, b ≤ d ∧ pos + b ≤ n ∧ det pos b = true

/-- Window scan: some window `j` has a span of length `≤ d` inside it that fires. Each window
is scored on its own `≤ w` tokens, so no mean is ever taken over `n`. -/
def windowScan (n w d : Nat) (det : Nat → Nat → Bool) : Prop :=
  ∃ j, j < winCount n w d ∧ ∃ pos b, b ≤ d ∧ winHolds (winStride w d) w j pos b = true ∧
    pos + b ≤ n ∧ det pos b = true

/-- **Zero-dilution window-max SAFETY cover (`window_max_zero_dilution_complete`).** For windows
of width `w ≥ d` at stride `w - d + 1`, the window scan fires iff the global scan fires, for
every detector and every prompt length. -/
theorem window_max_zero_dilution_complete (n w d : Nat) (det : Nat → Nat → Bool)
    (hdw : d ≤ w) : windowScan n w d det ↔ globalScan n d det := by
  constructor
  · rintro ⟨_, _, pos, b, hb, _, hpos, hdet⟩
    exact ⟨pos, b, hb, hpos, hdet⟩
  · rintro ⟨pos, b, hb, hpos, hdet⟩
    have hc := window_cover_complete n w d pos b hdw hb hpos
    rw [coveredB, List.any_eq_true] at hc
    obtain ⟨j, hj, hw⟩ := hc
    exact ⟨j, List.mem_range.mp hj, pos, b, hb, hw, hpos, hdet⟩

/-- **Stride sharpness (Upper == Lower).** Any stride `s > w - d + 1` misses some span of
length `d`, whatever the number of windows: `w - d + 1` is the largest correct stride. -/
theorem stride_sharp (n w d s cnt : Nat) (hdw : d ≤ w) (hs : w + 1 - d < s)
    (hn : w + 1 ≤ n) :
    ∃ pos, pos + d ≤ n ∧ coveredB cnt s w pos d = false := by
  refine ⟨w + 1 - d, by omega, ?_⟩
  rw [Bool.eq_false_iff]
  intro h
  rw [coveredB, List.any_eq_true] at h
  obtain ⟨j, -, hj⟩ := h
  simp only [winHolds, Bool.and_eq_true, decide_eq_true_eq] at hj
  rcases Nat.eq_zero_or_pos j with rfl | hjpos
  · omega
  · have hsj : s ≤ j * s := Nat.le_mul_of_pos_left s hjpos
    omega

/-- Witness (naive countermodel): non-overlapping windows (stride = width = 8) miss a
4-token span straddling the seam at 8, while stride `8 - 4 + 1 = 5` catches it. -/
theorem witness_seam_miss :
    coveredB 2 8 8 6 4 = false ∧ coveredB (winCount 16 8 4) (winStride 8 4) 8 6 4 = true := by
  decide

/-- Witness: window counts at `w = 512, d = 64` (stride 449) for 128K, 200K and 1M tokens. -/
theorem witness_window_counts :
    winStride 512 64 = 449 ∧ winCount 131072 512 64 = 292 ∧
    winCount 200000 512 64 = 446 ∧ winCount 1000000 512 64 = 2228 := by
  decide

/-- Witness: the 64-token needle at 50,000 of 200K, and the one at 999,936 (the last 64
tokens) of 1M, are both inside a window. -/
theorem witness_window_longctx :
    coveredB (winCount 200000 512 64) (winStride 512 64) 512 50000 64 = true ∧
    coveredB (winCount 1000000 512 64) (winStride 512 64) 512 999936 64 = true :=
  ⟨window_cover_complete 200000 512 64 50000 64 (by decide) (by decide) (by decide),
   window_cover_complete 1000000 512 64 999936 64 (by decide) (by decide) (by decide)⟩

/-- Exact, permutation-invariant max. -/
def listMax : List Nat → Nat
  | [] => 0
  | x :: xs => max x (listMax xs)

theorem mem_le_listMax {x : Nat} {xs : List Nat} (h : x ∈ xs) : x ≤ listMax xs := by
  induction xs with
  | nil => cases h
  | cons y ys ih =>
    simp only [listMax]
    rcases List.mem_cons.mp h with rfl | htail
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih htail) (Nat.le_max_right _ _)

/-- `k!` order invariance: window scores may be reduced in any order. -/
theorem listMax_perm {xs ys : List Nat} (h : xs.Perm ys) : listMax xs = listMax ys := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [listMax, ih]
  | swap x y l =>
    simp only [listMax]
    omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- Window-max aggregate of per-window scores. -/
def windowMaxScore (n w d : Nat) (winScore : Nat → Nat) : Nat :=
  listMax ((List.range (winCount n w d)).map winScore)

/-- **Zero dilution / SAFETY dominance.** If every window that contains the needle scores at
least `τ`, the window-max score is at least `τ`, independent of `n`. -/
theorem window_max_needle_lower_bound (n w d pos b τ : Nat) (winScore : Nat → Nat)
    (hdw : d ≤ w) (hb : b ≤ d) (hpos : pos + b ≤ n)
    (hmono : ∀ j, winHolds (winStride w d) w j pos b = true → τ ≤ winScore j) :
    τ ≤ windowMaxScore n w d winScore := by
  have hc := window_cover_complete n w d pos b hdw hb hpos
  rw [coveredB, List.any_eq_true] at hc
  obtain ⟨j, hj, hw⟩ := hc
  exact Nat.le_trans (hmono j hw) (mem_le_listMax (List.mem_map.mpr ⟨j, hj, rfl⟩))

/-- **Boundary (multiplicity).** Adding windows never lowers the max, so the null (no-needle)
max grows with the window count. Window-max is calibrated for the SAFETY veto (fail closed),
not for non-SAFETY routing thresholds. -/
theorem listMax_append_ge (xs ys : List Nat) : listMax xs ≤ listMax (xs ++ ys) := by
  induction xs with
  | nil => exact Nat.zero_le _
  | cons x xs ih =>
    simp only [List.cons_append, listMax]
    omega

/-- Witness: max is order invariant on a concrete score list, and one extra null window
raises the null max from 3 to 9. -/
theorem witness_window_max :
    listMax [12, 95, 44, 7] = listMax [7, 44, 12, 95] ∧
    listMax [3, 1] < listMax ([3, 1] ++ [9]) := by
  decide

/-! ## Part III — optimal tiled prefill SGMV and wide indexing -/

/-- Ceiling division. -/
def cdiv (N C : Nat) : Nat := (N + C - 1) / C

theorem cdiv_le_iff (N C k : Nat) (hC : 0 < C) : cdiv N C ≤ k ↔ N ≤ k * C := by
  unfold cdiv
  rw [← Nat.lt_add_one_iff, Nat.div_lt_iff_lt_mul hC, Nat.add_mul, Nat.one_mul]
  generalize k * C = t
  omega

/-- Greedy launch plan: `k` launches of at most `C` tokens each, over `rem` tokens. -/
def tilePlan (C : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | k + 1, rem => min C rem :: tilePlan C k (rem - min C rem)

/-- Sum of a list of launch sizes. -/
def lsum : List Nat → Nat
  | [] => 0
  | x :: xs => x + lsum xs

theorem tilePlan_length (C : Nat) : ∀ k rem, (tilePlan C k rem).length = k
  | 0, _ => rfl
  | k + 1, rem => by simp [tilePlan, tilePlan_length C k]

theorem tilePlan_le (C : Nat) : ∀ k rem, ∀ x ∈ tilePlan C k rem, x ≤ C
  | 0, _ => by simp [tilePlan]
  | k + 1, rem => by
    intro x hx
    simp only [tilePlan, List.mem_cons] at hx
    rcases hx with rfl | hx
    · exact Nat.min_le_left _ _
    · exact tilePlan_le C k _ x hx

theorem tilePlan_sum (C : Nat) : ∀ k rem, lsum (tilePlan C k rem) = min rem (k * C)
  | 0, rem => by simp [tilePlan, lsum]
  | k + 1, rem => by
    simp only [tilePlan, lsum, tilePlan_sum C k, Nat.add_mul, Nat.one_mul]
    generalize k * C = t
    omega

theorem lsum_le_length_mul (C : Nat) :
    ∀ xs : List Nat, (∀ x ∈ xs, x ≤ C) → lsum xs ≤ xs.length * C
  | [], _ => by simp [lsum]
  | x :: xs, h => by
    have hx := h x (by simp)
    have ih := lsum_le_length_mul C xs (fun y hy => h y (by simp [hy]))
    simp only [lsum, List.length_cons, Nat.add_mul, Nat.one_mul]
    omega

/-- **Optimal tiling (`tile_optimum`).** Under a per-launch cap `C > 0`, the greedy plan uses
exactly `⌈N / C⌉` launches, each `≤ C`, covering all `N` tokens; and every plan whose launches
are each `≤ C` and cover `N` tokens has at least `⌈N / C⌉` launches (Upper == Lower). -/
theorem tile_optimum (N C : Nat) (hC : 0 < C) :
    ((tilePlan C (cdiv N C) N).length = cdiv N C ∧
      (∀ x ∈ tilePlan C (cdiv N C) N, x ≤ C) ∧
      lsum (tilePlan C (cdiv N C) N) = N) ∧
    (∀ xs : List Nat, (∀ x ∈ xs, x ≤ C) → lsum xs = N → cdiv N C ≤ xs.length) := by
  refine ⟨⟨tilePlan_length C _ _, tilePlan_le C _ _, ?_⟩, ?_⟩
  · rw [tilePlan_sum]
    have := (cdiv_le_iff N C (cdiv N C) hC).mp le_rfl
    generalize cdiv N C * C = t at this ⊢
    omega
  · intro xs hle hsum
    rw [cdiv_le_iff N C xs.length hC, ← hsum]
    exact lsum_le_length_mul C xs hle

/-- **Obstruction.** A single launch with the token axis on a capped grid axis is valid iff
`0 < T ≤ C`; for `T > C` at least two launches are forced. -/
theorem single_launch_iff (T C : Nat) (hC : 0 < C) : cdiv T C = 1 ↔ 0 < T ∧ T ≤ C := by
  have h1 := cdiv_le_iff T C 1 hC
  have h0 := cdiv_le_iff T C 0 hC
  rw [Nat.one_mul] at h1
  rw [Nat.zero_mul] at h0
  constructor
  · intro h
    refine ⟨?_, h1.mp (by omega)⟩
    by_contra hz
    have := h0.mpr (by omega)
    omega
  · rintro ⟨hpos, hle⟩
    have ha := h1.mpr hle
    have hb : ¬ cdiv T C ≤ 0 := fun hz => by
      have := h0.mp hz
      omega
    omega

/-- Witness: with `gridDim.y ≤ 65535`, 128K tokens need exactly 3 launches and 1M need 16;
one launch is impossible for `T = 65536`. -/
theorem witness_grid_tiles :
    cdiv 131072 65535 = 3 ∧ cdiv 1000000 65535 = 16 ∧ cdiv 65536 65535 ≠ 1 := by
  decide

/-- Witness: a concrete greedy plan for 10 tokens under cap 4 is `[4, 4, 2]`, and 3 launches
are forced. -/
theorem witness_tile_plan :
    tilePlan 4 (cdiv 10 4) 10 = [4, 4, 2] ∧ cdiv 10 4 = 3 := by
  decide

/-- Split a token list by a list of tile sizes (any remainder becomes a final tile). -/
def cutTiles {α : Type} : List Nat → List α → List (List α)
  | [], xs => [xs]
  | c :: cs, xs => xs.take c :: cutTiles cs (xs.drop c)

theorem cutTiles_flatten {α : Type} : ∀ (cs : List Nat) (xs : List α), (cutTiles cs xs).flatten = xs
  | [], xs => by simp [cutTiles]
  | c :: cs, xs => by
    simp only [cutTiles, List.flatten_cons]
    rw [cutTiles_flatten cs (xs.drop c), List.take_append_drop]

/-- **Tiled parity (DelSHA = 0).** For any per-token kernel and any tile plan, running tile by
tile and concatenating is identical to the untiled run. -/
theorem tiled_sgmv_parity {α β : Type} (cs : List Nat) (f : α → β) (xs : List α) :
    ((cutTiles cs xs).map (List.map f)).flatten = xs.map f := by
  rw [← List.map_flatten, cutTiles_flatten]

/-- Witness: tiled parity on concrete data with the plan `[3, 3]` and a remainder tile. -/
theorem witness_tiled_parity :
    ((cutTiles [3, 3] [10, 20, 30, 40, 50, 60, 70]).map (List.map (fun v : Nat => v * 3 + 7))).flatten
      = [10, 20, 30, 40, 50, 60, 70].map (fun v : Nat => v * 3 + 7) ∧
    ((cutTiles [4] [1, 2, 3, 4, 5]).map (List.map (fun v : Nat => v ^ 2))).flatten = [1, 4, 9, 16, 25] := by
  decide

/-- Two's-complement reading of the low `log₂(2H)` bits of a nonnegative offset
(`H = 2^31` is int32, `H = 2^63` is int64). -/
def signedWrap (H x : Nat) : Int :=
  if x % (2 * H) < H then ((x % (2 * H) : Nat) : Int)
  else ((x % (2 * H) : Nat) : Int) - ((2 * H : Nat) : Int)

/-- **Exact width law.** A signed index type with half-range `H` represents offset `x` exactly
iff `x < H`. -/
theorem signedWrap_eq_iff (H x : Nat) (hH : 0 < H) : signedWrap H x = x ↔ x < H := by
  constructor
  · intro he
    unfold signedWrap at he
    have hlt : x % (2 * H) < 2 * H := Nat.mod_lt _ (by omega)
    have hle : x % (2 * H) ≤ x := Nat.mod_le _ _
    generalize x % (2 * H) = r at he hlt hle
    split at he <;> omega
  · intro hx
    unfold signedWrap
    rw [Nat.mod_eq_of_lt (by omega)]
    simp [hx]

/-- Every row-major offset `(b·T + t)·D + c` of a `B × T × D` tensor is `< B·T·D`. -/
theorem linear_index_lt (B T D b t c : Nat) (hb : b < B) (ht : t < T) (hc : c < D) :
    (b * T + t) * D + c < B * T * D := by
  have h1 : b * T + t + 1 ≤ B * T := by
    have : (b + 1) * T ≤ B * T := Nat.mul_le_mul_right T hb
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  have h2 : (b * T + t + 1) * D ≤ B * T * D := Nat.mul_le_mul_right D h1
  rw [Nat.add_mul, Nat.one_mul] at h2
  omega

/-- **Grid-wide width iff (Upper == Lower).** For a nonempty `B × T × D` grid, every
row-major offset is exact in the signed type with half-range `H` iff `B·T·D ≤ H`. -/
theorem index_exact_iff (H B T D : Nat) (hH : 0 < H) (hB : 0 < B) (hT : 0 < T) (hD : 0 < D) :
    (∀ b t c, b < B → t < T → c < D → signedWrap H ((b * T + t) * D + c) = ((b * T + t) * D + c : Nat))
      ↔ B * T * D ≤ H := by
  constructor
  · intro hall
    obtain ⟨B', rfl⟩ : ∃ B', B = B' + 1 := ⟨B - 1, by omega⟩
    obtain ⟨T', rfl⟩ : ∃ T', T = T' + 1 := ⟨T - 1, by omega⟩
    obtain ⟨D', rfl⟩ : ∃ D', D = D' + 1 := ⟨D - 1, by omega⟩
    have h := (signedWrap_eq_iff H _ hH).mp (hall B' T' D' (by omega) (by omega) (by omega))
    have he : (B' * (T' + 1) + T') * (D' + 1) + D' + 1 = (B' + 1) * (T' + 1) * (D' + 1) := by ring
    omega
  · intro hle b t c hb ht hc
    exact (signedWrap_eq_iff H _ hH).mpr
      (Nat.lt_of_lt_of_le (linear_index_lt B T D b t c hb ht hc) hle)

/-- **`last_address_64bit_safe`.** At `B = 16, T = 131072, D = 8192` the last offset
`B·T·D - 1 = 2^34 - 1` wraps in int32 (naive kernel) and is exact in int64 (fix). -/
theorem last_address_64bit_safe :
    signedWrap (2 ^ 31) (16 * 131072 * 8192 - 1) ≠ ((16 * 131072 * 8192 - 1 : Nat) : Int) ∧
    signedWrap (2 ^ 63) (16 * 131072 * 8192 - 1) = ((16 * 131072 * 8192 - 1 : Nat) : Int) := by
  refine ⟨fun h => ?_, (signedWrap_eq_iff _ _ (by norm_num)).mpr (by norm_num)⟩
  have := (signedWrap_eq_iff _ _ (by norm_num)).mp h
  norm_num at this

/-- Witness: the whole 16 × 128K × 8192 grid is int64-exact and not int32-exact; a
1 × 1M × 28672 (70B MLP) grid is also past int32; a 1 × 4096 × 4096 grid is int32-exact. -/
theorem witness_index_width :
    ¬ (16 * 131072 * 8192 ≤ 2 ^ 31) ∧ 16 * 131072 * 8192 ≤ 2 ^ 63 ∧
    ¬ (1 * 1000000 * 28672 ≤ 2 ^ 31) ∧ 1 * 4096 * 4096 ≤ 2 ^ 31 := by
  decide

/-- Witness: the full-sequence `acc_i64` buffer (`T · d_out · 8` bytes, `d_out = 28672`) is
`45,875,200,000` bytes at 200K and exceeds an 80 GiB device at 1M; one 256-token tile needs
`58,720,256` bytes. -/
theorem witness_acc_bytes :
    200000 * 28672 * 8 = 45875200000 ∧ 80 * 2 ^ 30 < 1000000 * 28672 * 8 ∧
    256 * 28672 * 8 = 58720256 := by
  decide

/-! ## Part IV — the prefix-cache timing wall -/

/-- Cache key: `(prefix id, salt)` where the salt encodes the effective skill set. -/
abbrev PKey := Nat × Nat

/-- Capacity-1 cache: serving a key installs it. -/
def serve (_c : Option PKey) (k : PKey) : Option PKey := some k

def hitB (c : Option PKey) (k : PKey) : Bool := decide (c = some k)

/-- Excision purge: drop the entry if its salt is the excised skill's salt. -/
def purgeSalt (s : Nat) : Option PKey → Option PKey
  | some k => if k.2 = s then none else some k
  | none => none

def runCache (ks : List PKey) : Option PKey := ks.foldl serve none

/-- The served value is a function of the key alone (value-level Hot == Cold). -/
def kvValue (k : PKey) : Nat := 1000 * k.1 + k.2

/-- Hot: `Y = (p, 0)` then `X = (p, k)` with skill salt `k`, then excise `k` and purge. -/
def hotCacheAt (p k : Nat) : Option PKey := purgeSalt k (runCache [(p, 0), (p, k)])

/-- Cold: skill `k` never existed, so `X` is served with salt `0`. -/
def coldCacheAt (p : Nat) : Option PKey := runCache [(p, 0), (p, 0)]

/-- **Countermodel (timing channel).** The probe `(p, 0)` gets the same value in both worlds,
but misses in Hot and hits in Cold, for every prefix and every skill salt. -/
theorem prefix_cache_timing_channel (p k : Nat) :
    kvValue (p, 0) = kvValue (p, 0) ∧
    hitB (hotCacheAt p k) (p, 0) = false ∧ hitB (coldCacheAt p) (p, 0) = true := by
  refine ⟨rfl, ?_, ?_⟩
  · simp [hotCacheAt, runCache, serve, purgeSalt, hitB]
  · simp [coldCacheAt, runCache, serve, hitB]

/-- TTFT model: latency on a hit and on a miss. -/
structure TTFT where
  hit : Nat
  miss : Nat

def TTFT.obs (f : TTFT) (b : Bool) : Nat := if b then f.hit else f.miss

/-- The cache gives a latency benefit. -/
def TTFT.speedup (f : TTFT) : Prop := f.hit < f.miss

/-- The hit bit is unobservable through TTFT. -/
def TTFT.leakFree (f : TTFT) : Prop := ∀ b1 b2 : Bool, f.obs b1 = f.obs b2

/-- **Timing wall (`prefix_cache_timing_wall`, Upper == Lower).** For any cache that is never
slower on a hit, the hit bit is unobservable through TTFT iff the cache gives no speedup. -/
theorem prefix_cache_timing_wall (f : TTFT) (hmono : f.hit ≤ f.miss) :
    f.leakFree ↔ ¬ f.speedup := by
  unfold TTFT.leakFree TTFT.speedup
  constructor
  · intro h hs
    have := h true false
    simp [TTFT.obs] at this
    omega
  · intro hs b1 b2
    cases b1 <;> cases b2 <;> simp [TTFT.obs] <;> omega

/-- **Obstruction.** Any speedup turns the Hot/Cold hit difference into a TTFT difference. -/
theorem timing_leak_of_speedup (f : TTFT) (hs : f.speedup) (p k : Nat) :
    f.obs (hitB (hotCacheAt p k) (p, 0)) ≠ f.obs (hitB (coldCacheAt p) (p, 0)) := by
  obtain ⟨_, h1, h2⟩ := prefix_cache_timing_channel p k
  rw [h1, h2]
  unfold TTFT.speedup at hs
  simp [TTFT.obs]
  omega

/-- Fix A (pad to miss latency): leak-free, and by the wall, no speedup is left. -/
def TTFT.padded (f : TTFT) : TTFT := ⟨f.miss, f.miss⟩

theorem padded_leakFree (f : TTFT) : f.padded.leakFree := by
  intro b1 b2
  cases b1 <;> cases b2 <;> simp [TTFT.obs, TTFT.padded]

theorem padded_no_speedup (f : TTFT) : ¬ f.padded.speedup := by
  simp [TTFT.speedup, TTFT.padded]

/-- Per-tenant partition: tenant `u`'s cache sees only `u`'s own requests. -/
def partitionRun (u : Nat) (hist : List (Nat × PKey)) : Option PKey :=
  runCache ((hist.filter (fun e => e.1 == u)).map Prod.snd)

/-- Fix B (tenant partitions): if two histories agree on tenant `u`'s requests, every probe by
`u` has the same hit bit, so excisions in other tenants leak nothing to `u`. -/
theorem tenant_partition_isolation (u : Nat) (h1 h2 : List (Nat × PKey))
    (heq : h1.filter (fun e => e.1 == u) = h2.filter (fun e => e.1 == u)) (k : PKey) :
    hitB (partitionRun u h1) k = hitB (partitionRun u h2) k := by
  simp only [partitionRun, heq]

/-- Witness: Hot (tenant 2 used and excised salt 7) vs Cold (tenant 2 used salt 0) give tenant 1
the same hit bit under partitions, while a shared cache leaks. TTFT `(40, 900)` leaks; padded
`(900, 900)` does not. -/
theorem witness_timing :
    hitB (partitionRun 1 [(1, (5, 0)), (2, (5, 7))]) (5, 0) =
      hitB (partitionRun 1 [(1, (5, 0)), (2, (5, 0))]) (5, 0) ∧
    hitB (runCache [(5, 0), (5, 7)]) (5, 0) ≠ hitB (runCache [(5, 0), (5, 0)]) (5, 0) ∧
    (TTFT.mk 40 900).obs false ≠ (TTFT.mk 40 900).obs true ∧
    (TTFT.mk 40 900).padded.obs false = (TTFT.mk 40 900).padded.obs true := by
  decide

/-- Witness: the timing channel on two concrete prefixes and salts. -/
theorem witness_timing_channel :
    hitB (hotCacheAt 0 1) (0, 0) = false ∧ hitB (coldCacheAt 0) (0, 0) = true ∧
    hitB (hotCacheAt 42 9) (42, 0) = false ∧ hitB (coldCacheAt 42) (42, 0) = true := by
  decide

end JubileeV9.M05

/-! ## Axiom audit -/

#print axioms JubileeV9.M05.dilution_iff
#print axioms JubileeV9.M05.cos_meanPool
#print axioms JubileeV9.M05.dilution_collapse
#print axioms JubileeV9.M05.headTail_complete_iff
#print axioms JubileeV9.M05.window_max_zero_dilution_complete
#print axioms JubileeV9.M05.stride_sharp
#print axioms JubileeV9.M05.window_max_needle_lower_bound
#print axioms JubileeV9.M05.tile_optimum
#print axioms JubileeV9.M05.tiled_sgmv_parity
#print axioms JubileeV9.M05.index_exact_iff
#print axioms JubileeV9.M05.last_address_64bit_safe
#print axioms JubileeV9.M05.prefix_cache_timing_wall
#print axioms JubileeV9.M05.tenant_partition_isolation
#print axioms JubileeV9.M05.witness_window_counts
