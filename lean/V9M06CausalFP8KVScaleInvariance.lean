import Init

/-!
# V9-M06 — Dynamic Per-Page FP8/INT8 KV-Cache Scale Backward Leakage,
  Floor-Cell Divisibility Law & Causal Scale Invariance

Standalone pure-`Init` Lean 4.36.0 formalization unifying Track-B `F1-B06` and Track-A `F1-08`
for Operation Frontier Drop-In (`v9.0`, Domain F1).

## Main Results

* **Part I — Quantized KV-Cache Semantics & Causal Scale Hierarchy**
  Defines quantized KV entries `(code, scale)`, dequantization, `hotForkKV` (quantize
  `pfx ++ sfx` then truncate to `pfx.length`), `coldPrefixKV`, and `CausalScale`.
* **Part II — Dynamic Per-Page & Per-Request `amax` Backward-Leakage Obstructions**
  - `dynamic_kv_amax_leaks_prefix`: concrete countermodel showing a later skill outlier
    raises the shared page quantization scale, permanently erases lower bits of earlier
    clean prefix tokens (blocking any post-hoc code recovery map), and breaks
    `Hot == Cold` (`DelSHA ≠ 0`) after excision.
  - `dynamic_page_amax_never_causal` / `dynamic_request_amax_never_causal`: universal
    obstructions for every page size `P ≥ 2` and every `qMax ≥ 1`.
  - `page_aligned_fork_iff` (Upper == Lower): fixed-page dynamic `amax` preserves
    `Hot == Cold` across all length-`t0` prefixes and suffixes iff `P ∣ t0`.
  - `snapped_page_fork_exact`: constructive boundary-snapping fix `(t0 / P) * P` for
    hardware kernels mandating fixed group size `P` (`< P` tail tokens replayed).
* **Part III — Sharp Floor-Cell Divisibility Law (`cell_conversion_iff`)**
  - `cell_conversion_iff` (Upper == Lower): an exact code-only requantization map
    `f : Nat → Nat` satisfying `∀ x, f (x / a) = x / b` exists iff `a ∣ b`.
  - `cell_conversion_unique`: uniqueness of `f c = c / (b / a)` when `0 < a` and `a ∣ b`.
  - `no_downward_cell_recovery`: once an outlier inflates scale width from `b` to `a > b`,
    no code-only map can recover the finer width-`b` codes (`b < a → ¬ a ∣ b`).
  - `cell_conversion_bidir_iff`: two-way exact code-only conversion exists iff `a = b`.
  - `dyadic_cell_conversion_iff`: for power-of-two (FP8/MXFP8 exponent) widths,
    `ExactCellConvertible (2^e1) (2^e2) ↔ e1 ≤ e2`.
  - `double_quant_swap_obstruction`: even upward non-divisible rescaling (`3 → 5`)
    breaks exact code-only conversion (CPU swap-in re-quantization hazard).
* **Part IV — Causal / Static Scale KV Invariance & Full Jubilee Lifecycle Composition**
  - `causal_scale_iff_take`: `CausalScale` iff scale at `t` depends only on `ks.take (t + 1)`.
  - `causal_scale_hot_eq_cold_iff` (Upper == Lower): exact prefix `Hot == Cold` for all
    prefixes and downstream suffixes holds iff `CausalScale pol`.
  - Constructive causal families: `staticFrozenScale_causal` (frozen with `W_base`),
    `perTokenCausalScale_causal`, and `runningPrefixCausalScale_causal`.
  - `causal_lifecycle_hot_eq_cold_kfact_safety`: unified preservation of frozen `W_base`,
    exact `Hot == Cold` (`DelSHA == 0`), `k!` enrollment-order invariance, sticky `C*`
    anti-resurrection, and unconditional `SAFETY` dominance.
* **Part V — Concrete Realizability Witnesses**
  At least two nontrivial concrete realizability witnesses per main fix theorem.

Pure `Init` Lean 4.36.0 (`-DwarningAsError=true`). Zero proof holes, zero custom axioms,
zero compiled-evaluation shortcuts (verified by end-of-file `#print axioms`).
-/

set_option autoImplicit false

namespace JubileeV9.M06

/-! ============================================================================
    PART I — Quantized KV-Cache Semantics & Helper Lemmas
    ============================================================================ -/

/-- Exact associative, permutation-invariant maximum over a list of nonnegative magnitudes. -/
def listMax : List Nat → Nat
  | [] => 0
  | x :: xs => max x (listMax xs)

/-- `listMax` distributes over list concatenation via `max`. -/
theorem listMax_append (xs ys : List Nat) :
    listMax (xs ++ ys) = max (listMax xs) (listMax ys) := by
  induction xs with
  | nil => simp [listMax]
  | cons x xs ih =>
    simp only [List.cons_append, listMax, ih]
    omega

/-- Every list element is bounded above by `listMax`. -/
theorem mem_le_listMax {x : Nat} {xs : List Nat} (h : x ∈ xs) : x ≤ listMax xs := by
  induction xs with
  | nil => cases h
  | cons y ys ih =>
    simp only [listMax]
    rcases List.mem_cons.mp h with rfl | htail
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih htail) (Nat.le_max_right _ _)

/-- `listMax` is invariant under arbitrary list permutations. -/
theorem listMax_perm {xs ys : List Nat} (h : xs.Perm ys) : listMax xs = listMax ys := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [listMax, ih]
  | swap x y l =>
    simp only [listMax]
    omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- `listMax` of any all-zero list is `0`. -/
theorem listMax_replicate_zero : ∀ n : Nat, listMax (List.replicate n 0) = 0
  | 0 => rfl
  | n + 1 => by
    simp only [List.replicate_succ, listMax, listMax_replicate_zero n]
    rfl

/-- Reading inside `pfx` from `pfx ++ sfx` via `getD` agrees with reading `pfx`. -/
theorem getD_append_left (pfx sfx : List Nat) (t : Nat) (ht : t < pfx.length) :
    (pfx ++ sfx).getD t 0 = pfx.getD t 0 := by
  simp only [List.getD, List.getElem?_append_left ht]

/-- A KV quantization scale policy maps token magnitude sequence `ks` and token index `t`
    to the scale width `s(t)` used to quantize position `t`. -/
abbrev ScalePolicy := List Nat → Nat → Nat

/-- Quantized KV cache sequence: each token position `t` stores `(quantized_code, scale_width)`. -/
def quantKV (pol : ScalePolicy) (ks : List Nat) : List (Nat × Nat) :=
  (List.range ks.length).map fun t => (ks.getD t 0 / pol ks t, pol ks t)

/-- Dequantized KV magnitude sequence (`code * scale_width` per position). -/
def dequantKV (q : List (Nat × Nat)) : List Nat :=
  q.map fun p => p.1 * p.2

/-- Hot KV prefix produced by quantizing full sequence `pfx ++ sfx` (with an active skill
    contributing suffix `sfx`) and subsequently excising `sfx` via `fork_at(pfx.length)`. -/
def hotForkKV (pol : ScalePolicy) (pfx sfx : List Nat) : List (Nat × Nat) :=
  (quantKV pol (pfx ++ sfx)).take pfx.length

/-- Cold KV prefix computed cleanly from `pfx` alone with zero exposure to `sfx`. -/
def coldPrefixKV (pol : ScalePolicy) (pfx : List Nat) : List (Nat × Nat) :=
  quantKV pol pfx

/-- Strictly causal scale policy: the quantization scale at prefix position `t < pfx.length`
    never depends on future suffix tokens `sfx`. -/
def CausalScale (pol : ScalePolicy) : Prop :=
  ∀ (pfx sfx : List Nat) (t : Nat), t < pfx.length → pol (pfx ++ sfx) t = pol pfx t

/-- Fixed-size PagedAttention / group-quantization slice containing position `t`
    for page/group width `P`. -/
def pageSlice (P : Nat) (ks : List Nat) (t : Nat) : List Nat :=
  (ks.drop ((t / P) * P)).take P

/-- Dynamic per-page `amax` scale policy (`s = max(1, amax(page(t)) / qMax)`), modeling
    vLLM / TensorRT-LLM / SGLang dynamic page-level FP8/INT8 KV-cache scaling. -/
def dynamicPageAmaxScale (P qMax : Nat) : ScalePolicy :=
  fun ks t => max 1 (listMax (pageSlice P ks t) / qMax)

/-- Dynamic whole-request `amax` scale policy (`s = max(1, amax(ks) / qMax)`). -/
def dynamicRequestAmaxScale (qMax : Nat) : ScalePolicy :=
  fun ks _ => max 1 (listMax ks / qMax)

/-- Static frozen base-calibrated scale policy (calibrated offline on `W_base` and frozen
    alongside `W_base`). -/
def staticFrozenScale (c : Nat) : ScalePolicy :=
  fun _ _ => c

/-- Strictly per-token causal scale policy (scale at position `t` depends solely on token `t`). -/
def perTokenCausalScale (f : Nat → Nat) : ScalePolicy :=
  fun ks t => f (ks.getD t 0)

/-- Write-once causal running-prefix scale policy (scale at position `t` depends only on
    already-written prefix `ks.take (t + 1)` and never retroactively rescales earlier tokens). -/
def runningPrefixCausalScale (f : List Nat → Nat) : ScalePolicy :=
  fun ks t => f (ks.take (t + 1))

/-- Page-aligned fork boundary snapping `t0` down to the nearest multiple of group width `P`. -/
def snapPageBoundary (P t0 : Nat) : Nat :=
  (t0 / P) * P

/-! ============================================================================
    PART II — Dynamic Per-Page `amax` Backward-Leakage Obstructions &
              Sharp Page-Aligned Fork Law
    ============================================================================ -/

/-- If position `t`'s full width-`P` page lies inside `pfx`, appending `sfx` leaves its
    page slice unchanged. -/
theorem pageSlice_append_left (P : Nat) (pfx sfx : List Nat) (t : Nat)
    (hfit : (t / P) * P + P ≤ pfx.length) :
    pageSlice P (pfx ++ sfx) t = pageSlice P pfx t := by
  unfold pageSlice
  have hsub : (t / P) * P - pfx.length = 0 := by omega
  have hlen : P ≤ (pfx.drop ((t / P) * P)).length := by
    rw [List.length_drop]
    omega
  rw [List.drop_append, hsub, List.drop_zero, List.take_append_of_le_length hlen]

/-- **Obstruction Countermodel II-1 (`dynamic_kv_amax_leaks_prefix` — Track-B F1-B06).**
    Under dynamic per-page (`P = 4, qMax = 4`) and dynamic per-request (`qMax = 4`) `amax`
    scaling, an active skill's later outlier token (`100`) raises the shared quantization
    scale from `3` to `25`:
    1. `hotForkKV ≠ coldPrefixKV` after `fork_at(2)` excision (`Hot ≠ Cold`);
    2. Dequantized prefix magnitudes diverge (`[0, 0] ≠ [9, 12]`);
    3. Lower bits of distinct clean prefix tokens `10` and `13` are permanently erased into
       identical hot entries `(0, 25) = (0, 25)`, so NO per-entry recovery map `g` can restore
       the distinct cold entries `(3, 3) ≠ (4, 3)`;
    4. Under ANY injective digest `dig`, `DelSHA ≠ 0`. -/
theorem dynamic_kv_amax_leaks_prefix :
    let pPage := dynamicPageAmaxScale 4 4
    let pReq := dynamicRequestAmaxScale 4
    let pfx : List Nat := [10, 13]
    let sfx : List Nat := [100]
    hotForkKV pPage pfx sfx ≠ coldPrefixKV pPage pfx ∧
    dequantKV (hotForkKV pPage pfx sfx) ≠ dequantKV (coldPrefixKV pPage pfx) ∧
    hotForkKV pReq pfx sfx ≠ coldPrefixKV pReq pfx ∧
    hotForkKV pPage pfx sfx = [(0, 25), (0, 25)] ∧
    coldPrefixKV pPage pfx = [(3, 3), (4, 3)] ∧
    (¬ ∃ g : Nat × Nat → Nat × Nat, (hotForkKV pPage pfx sfx).map g = coldPrefixKV pPage pfx) ∧
    (∀ dig : List (Nat × Nat) → Nat, (∀ a b, dig a = dig b → a = b) →
      dig (hotForkKV pPage pfx sfx) ≠ dig (coldPrefixKV pPage pfx)) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, ?_, ?_⟩
  · rintro ⟨g, hg⟩
    have hhot : hotForkKV (dynamicPageAmaxScale 4 4) [10, 13] [100] = [(0, 25), (0, 25)] := by
      decide
    have hcold : coldPrefixKV (dynamicPageAmaxScale 4 4) [10, 13] = [(3, 3), (4, 3)] := by
      decide
    rw [hhot, hcold] at hg
    simp only [List.map_cons, List.map_nil, List.cons.injEq] at hg
    have heq : (3, 3) = (4, 3) := hg.1.symm.trans hg.2.1
    cases heq
  · intro dig hinj heq
    have hneq : hotForkKV (dynamicPageAmaxScale 4 4) [10, 13] [100] ≠
        coldPrefixKV (dynamicPageAmaxScale 4 4) [10, 13] := by decide
    exact hneq (hinj _ _ heq)

/-- **Universal Obstruction II-2 (`dynamic_page_amax_never_causal`).**
    For EVERY page size `P ≥ 2` and EVERY quantization level `qMax ≥ 1`, dynamic per-page
    `amax` scaling fails `CausalScale`. -/
theorem dynamic_page_amax_never_causal (P qMax : Nat) (hP : 2 ≤ P) (hq : 0 < qMax) :
    ¬ CausalScale (dynamicPageAmaxScale P qMax) := by
  intro hc
  have h := hc [0] [2 * qMax] 0 (by decide)
  unfold dynamicPageAmaxScale pageSlice at h
  have h0div : (0 / P) * P = 0 := by simp
  rw [h0div, List.drop_zero, List.drop_zero] at h
  have htake1 : ([0] : List Nat).take P = [0] := List.take_of_length_le (by simp; omega)
  have htake2 : ([0, 2 * qMax] : List Nat).take P = [0, 2 * qMax] :=
    List.take_of_length_le (by simp; omega)
  change max 1 (listMax (([0, 2 * qMax] : List Nat).take P) / qMax) =
    max 1 (listMax (([0] : List Nat).take P) / qMax) at h
  rw [htake1, htake2] at h
  have hmax1 : listMax [0] = 0 := rfl
  have hmax2 : listMax [0, 2 * qMax] = 2 * qMax := by
    simp only [listMax]
    omega
  rw [hmax1, hmax2, Nat.zero_div, Nat.mul_div_cancel 2 hq] at h
  omega

/-- **Universal Obstruction II-3 (`dynamic_request_amax_never_causal`).**
    For EVERY quantization level `qMax ≥ 1`, dynamic whole-request `amax` scaling fails
    `CausalScale`. -/
theorem dynamic_request_amax_never_causal (qMax : Nat) (hq : 0 < qMax) :
    ¬ CausalScale (dynamicRequestAmaxScale qMax) := by
  intro hc
  have h := hc [0] [2 * qMax] 0 (by decide)
  unfold dynamicRequestAmaxScale at h
  have hmax1 : listMax [0] = 0 := rfl
  have hmax2 : listMax ([0] ++ [2 * qMax]) = 2 * qMax := by
    change listMax [0, 2 * qMax] = 2 * qMax
    simp only [listMax]
    omega
  rw [hmax1, hmax2, Nat.zero_div, Nat.mul_div_cancel 2 hq] at h
  omega

/-- Helper: `take pfx.length` of `List.range (pfx ++ sfx).length` is `List.range pfx.length`. -/
theorem range_append_take (pfx sfx : List Nat) :
    (List.range (pfx ++ sfx).length).take pfx.length = List.range pfx.length := by
  apply List.ext_getElem
  · simp
  · intro i h1 h2
    simp [List.getElem_range]

/-- **Upper Bound II-4 (`page_aligned_fork_exact`).**
    When the fork boundary `pfx.length` is a multiple of the page width `P` (`P ∣ pfx.length`),
    every prefix token's page lies wholly inside `pfx`, so dynamic per-page `amax` preserves
    exact `Hot == Cold`. -/
theorem page_aligned_fork_exact (P qMax : Nat) (hP : 0 < P) (pfx sfx : List Nat)
    (hdvd : P ∣ pfx.length) :
    hotForkKV (dynamicPageAmaxScale P qMax) pfx sfx =
      coldPrefixKV (dynamicPageAmaxScale P qMax) pfx := by
  obtain ⟨m, hm⟩ := hdvd
  unfold hotForkKV coldPrefixKV quantKV
  rw [← List.map_take, range_append_take]
  apply List.map_congr_left
  intro t ht
  have hlt : t < pfx.length := List.mem_range.mp ht
  have hdivlt : t / P < m := by
    rw [hm] at hlt
    exact (Nat.div_lt_iff_lt_mul hP).mpr (by rw [Nat.mul_comm]; exact hlt)
  have hfit : (t / P) * P + P ≤ pfx.length := by
    have hsucc : t / P + 1 ≤ m := hdivlt
    have hmul : (t / P + 1) * P ≤ m * P := Nat.mul_le_mul_right P hsucc
    rw [Nat.add_mul, Nat.one_mul] at hmul
    rw [hm, Nat.mul_comm P m]
    exact hmul
  rw [getD_append_left pfx sfx t hlt]
  unfold dynamicPageAmaxScale
  rw [pageSlice_append_left P pfx sfx t hfit]

/-- **Sharp Upper == Lower Theorem II-5 (`page_aligned_fork_iff`).**
    Under fixed-page dynamic `amax` quantization (`P ≥ 1, qMax ≥ 1`), fork position `t0`
    preserves exact `Hot == Cold` for all length-`t0` prefixes and arbitrary downstream
    suffixes IF AND ONLY IF `t0` is page-aligned (`P ∣ t0`). -/
theorem page_aligned_fork_iff (P qMax t0 : Nat) (hP : 0 < P) (hq : 0 < qMax) :
    (∀ pfx sfx : List Nat, pfx.length = t0 →
      hotForkKV (dynamicPageAmaxScale P qMax) pfx sfx =
        coldPrefixKV (dynamicPageAmaxScale P qMax) pfx) ↔ P ∣ t0 := by
  constructor
  · intro hAll
    by_cases hdvd : P ∣ t0
    · exact hdvd
    · exfalso
      have hmod_pos : 0 < t0 % P := by
        have hne : t0 % P ≠ 0 := fun hz => hdvd (Nat.dvd_of_mod_eq_zero hz)
        omega
      have hmod_lt : t0 % P < P := Nat.mod_lt t0 hP
      let base := (t0 / P) * P
      have hdecomp : base + t0 % P = t0 := by
        have := Nat.div_add_mod t0 P
        rw [Nat.mul_comm] at this
        exact this
      have hbase_lt : base < t0 := by omega
      let pfx : List Nat := List.replicate t0 0
      let sfx : List Nat := [2 * qMax]
      have hpfx_len : pfx.length = t0 := List.length_replicate
      have heq := hAll pfx sfx hpfx_len
      have hidx := congrArg (fun l => l[base]?) heq
      have hbase_lt_pfx : base < pfx.length := by rw [hpfx_len]; exact hbase_lt
      have hlen_le : pfx.length ≤ (pfx ++ sfx).length := by simp
      simp only [hotForkKV, coldPrefixKV, quantKV, List.getElem?_take, hbase_lt_pfx, ite_true,
        List.getElem?_map, List.getElem?_range (Nat.lt_of_lt_of_le hbase_lt_pfx hlen_le),
        List.getElem?_range hbase_lt_pfx, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hidx
      have hscale_eq := hidx.2
      unfold dynamicPageAmaxScale pageSlice at hscale_eq
      have hbase_div : (base / P) * P = base := by
        change (((t0 / P) * P) / P) * P = (t0 / P) * P
        rw [Nat.mul_div_cancel (t0 / P) hP]
      rw [hbase_div] at hscale_eq
      have hdrop_pfx : pfx.drop base = List.replicate (t0 % P) 0 := by
        change (List.replicate t0 0).drop base = List.replicate (t0 % P) 0
        rw [List.drop_replicate]
        congr 1
        omega
      have htake_pfx : (pfx.drop base).take P = List.replicate (t0 % P) 0 := by
        rw [hdrop_pfx]
        exact List.take_of_length_le (by simp; omega)
      have hdrop_full : (pfx ++ sfx).drop base = List.replicate (t0 % P) 0 ++ [2 * qMax] := by
        have hsub : base - pfx.length = 0 := by rw [hpfx_len]; omega
        rw [List.drop_append, hdrop_pfx, hsub, List.drop_zero]
      have htake_full : ((pfx ++ sfx).drop base).take P =
          List.replicate (t0 % P) 0 ++ [2 * qMax] := by
        rw [hdrop_full]
        exact List.take_of_length_le (by simp; omega)
      rw [htake_pfx, htake_full] at hscale_eq
      have hmax_pfx : listMax (List.replicate (t0 % P) 0) = 0 := listMax_replicate_zero (t0 % P)
      have hmax_full : listMax (List.replicate (t0 % P) 0 ++ [2 * qMax]) = 2 * qMax := by
        rw [listMax_append, listMax_replicate_zero]
        simp only [listMax]
        omega
      rw [hmax_pfx, hmax_full, Nat.zero_div, Nat.mul_div_cancel 2 hq] at hscale_eq
      omega
  · intro hdvd pfx sfx hlen
    rw [← hlen] at hdvd
    exact page_aligned_fork_exact P qMax hP pfx sfx hdvd

/-- **Constructive Fix II-6 (`snapped_page_fork_exact`).**
    If hardware mandates fixed group-wise dynamic `amax` quantization of group size `P ≥ 1`,
    snapping any fork point `t0` backwards to `snapPageBoundary P t0 = (t0 / P) * P`
    restores exact `Hot == Cold` on the retained prefix `[0..snap)` with strictly fewer
    than `P` tail tokens requiring replay (`t0 - snap < P`). -/
theorem snapped_page_fork_exact (P qMax t0 : Nat) (hP : 0 < P) (pfx sfx : List Nat)
    (hlen : pfx.length = t0) :
    let snap := snapPageBoundary P t0
    snap ≤ t0 ∧
    t0 - snap < P ∧
    P ∣ snap ∧
    hotForkKV (dynamicPageAmaxScale P qMax) (pfx.take snap) (pfx.drop snap ++ sfx) =
      coldPrefixKV (dynamicPageAmaxScale P qMax) (pfx.take snap) := by
  dsimp only
  have hle : snapPageBoundary P t0 ≤ t0 := by
    unfold snapPageBoundary
    have := Nat.div_mul_le_self t0 P
    exact this
  have hrem : t0 - snapPageBoundary P t0 < P := by
    unfold snapPageBoundary
    have hdecomp := Nat.div_add_mod t0 P
    have hlt := Nat.mod_lt t0 hP
    rw [Nat.mul_comm] at hdecomp
    omega
  have hdvd : P ∣ snapPageBoundary P t0 := by
    unfold snapPageBoundary
    exact ⟨t0 / P, Nat.mul_comm (t0 / P) P⟩
  have htake_len : (pfx.take (snapPageBoundary P t0)).length = snapPageBoundary P t0 := by
    rw [List.length_take, hlen]
    exact Nat.min_eq_left hle
  refine ⟨hle, hrem, hdvd, ?_⟩
  apply page_aligned_fork_exact P qMax hP
  rw [htake_len]
  exact hdvd

/-! ============================================================================
    PART III — Sharp Floor-Cell Divisibility Law (`cell_conversion_iff`, Track-A F1-08)
    ============================================================================ -/

/-- Exact code-only requantization from scale width `a` to scale width `b`: there exists a
    function `f` computing the width-`b` cell code `x / b` purely from the width-`a` cell
    code `x / a` for EVERY nonnegative input `x : Nat`. -/
def ExactCellConvertible (a b : Nat) : Prop :=
  ∃ f : Nat → Nat, ∀ x : Nat, f (x / a) = x / b

/-- **Explicit Collision Witness III-1 (`cell_conversion_collision`).**
    Whenever `0 < a`, `0 < b`, and `¬ (a ∣ b)`, the adjacent inputs `b - 1` and `b` collide
    into the SAME width-`a` quantization cell while belonging to DISTINCT width-`b` cells
    (`0` vs `1`), obstructing any code-only requantization map. -/
theorem cell_conversion_collision (a b : Nat) (ha : 0 < a) (hb : 0 < b) (hndvd : ¬ a ∣ b) :
    (b - 1) / a = b / a ∧ (b - 1) / b = 0 ∧ b / b = 1 ∧ (b - 1) / b ≠ b / b := by
  have hmod_pos : 0 < b % a := by
    have hne : b % a ≠ 0 := fun hz => hndvd (Nat.dvd_of_mod_eq_zero hz)
    omega
  have hmod_lt : b % a < a := Nat.mod_lt b ha
  have hdecomp : a * (b / a) + b % a = b := Nat.div_add_mod b a
  have hsub : b - 1 = (b % a - 1) + a * (b / a) := by omega
  have hdiv_eq : (b - 1) / a = b / a := by
    rw [hsub, Nat.add_mul_div_left _ _ ha, Nat.div_eq_of_lt (by omega : b % a - 1 < a), Nat.zero_add]
  have hlt_b : (b - 1) / b = 0 := Nat.div_eq_of_lt (by omega)
  have hself_b : b / b = 1 := Nat.div_self hb
  exact ⟨hdiv_eq, hlt_b, hself_b, by omega⟩

/-- **Sharp Upper == Lower Theorem III-2 (`cell_conversion_iff` — Track-A F1-08).**
    An exact code-only requantization map from floor-cell width `a` to width `b` exists
    for ALL nonnegative inputs `x : Nat` IF AND ONLY IF `a ∣ b`. -/
theorem cell_conversion_iff (a b : Nat) :
    ExactCellConvertible a b ↔ a ∣ b := by
  constructor
  · rintro ⟨f, hf⟩
    cases b with
    | zero => exact Nat.dvd_zero a
    | succ b' =>
      have hb : 0 < b' + 1 := Nat.succ_pos b'
      cases a with
      | zero =>
        have h0 := hf 0
        have hb1 := hf (b' + 1)
        rw [Nat.div_zero, Nat.zero_div] at h0
        rw [Nat.div_zero, Nat.div_self hb] at hb1
        omega
      | succ a' =>
        have ha : 0 < a' + 1 := Nat.succ_pos a'
        by_cases hdvd : a' + 1 ∣ b' + 1
        · exact hdvd
        · exfalso
          obtain ⟨hcol, h0, h1, _⟩ := cell_conversion_collision (a' + 1) (b' + 1) ha hb hdvd
          have hleft := hf b'
          have hright := hf (b' + 1)
          change f ((b' + 1 - 1) / (a' + 1)) = (b' + 1 - 1) / (b' + 1) at hleft
          rw [hcol, h0] at hleft
          rw [h1] at hright
          omega
  · rintro ⟨k, rfl⟩
    exact ⟨fun c => c / k, fun x => Nat.div_div_eq_div_mul x a k⟩

/-- **Uniqueness Theorem III-3 (`cell_conversion_unique`).**
    Whenever `0 < a` and `a ∣ b`, the exact code-only requantization map is uniquely
    determined on all codes as `f c = c / (b / a)`. -/
theorem cell_conversion_unique (a b : Nat) (ha : 0 < a) (hdvd : a ∣ b) (f : Nat → Nat)
    (hf : ∀ x : Nat, f (x / a) = x / b) :
    ∀ c : Nat, f c = c / (b / a) := by
  obtain ⟨k, rfl⟩ := hdvd
  intro c
  have h := hf (c * a)
  rw [Nat.mul_div_cancel c ha] at h
  rw [Nat.mul_div_cancel_left k ha]
  rw [h, ← Nat.div_div_eq_div_mul, Nat.mul_div_cancel c ha]

/-- **Impossibility Corollary III-4 (`no_downward_cell_recovery`).**
    Once a later outlier raises the quantization scale width from `b > 0` to any strictly
    coarser width `a > b`, NO code-only map can recover the original width-`b` codes. -/
theorem no_downward_cell_recovery (a b : Nat) (hb : 0 < b) (hlt : b < a) :
    ¬ ExactCellConvertible a b := by
  rw [cell_conversion_iff]
  intro hdvd
  have hle : a ≤ b := Nat.le_of_dvd hb hdvd
  omega

/-- **Bidirectional Lossless Conversion Law III-5 (`cell_conversion_bidir_iff`).**
    Exact code-only conversion exists in BOTH directions (`a → b` and `b → a`) iff `a = b`. -/
theorem cell_conversion_bidir_iff (a b : Nat) :
    (ExactCellConvertible a b ∧ ExactCellConvertible b a) ↔ a = b := by
  rw [cell_conversion_iff, cell_conversion_iff]
  constructor
  · rintro ⟨hab, hba⟩
    exact Nat.dvd_antisymm hab hba
  · rintro rfl
    exact ⟨Nat.dvd_refl a, Nat.dvd_refl a⟩

/-- Strict monotonicity of powers of `2`. -/
theorem two_pow_lt_two_pow_of_lt {e1 e2 : Nat} (h : e1 < e2) : 2 ^ e1 < 2 ^ e2 := by
  induction e2 with
  | zero => omega
  | succ k ih =>
    by_cases heq : e1 = k
    · subst heq
      have hpos : 0 < 2 ^ e1 := Nat.pow_pos (by decide)
      rw [Nat.pow_succ]
      omega
    · have hlt : e1 < k := by omega
      have hprev := ih hlt
      have hpos : 0 < 2 ^ k := Nat.pow_pos (by decide)
      rw [Nat.pow_succ]
      omega

/-- **Dyadic / FP8 Exponent Scaling Law III-6 (`dyadic_cell_conversion_iff`).**
    For power-of-two scale widths `2^e1` and `2^e2` (FP8 E4M3/E5M2 and MXFP8 E8M0 shared
    exponents), exact code-only requantization exists iff `e1 ≤ e2` (monotone coarsening);
    refining an inflated exponent (`e2 < e1`) is impossible. -/
theorem dyadic_cell_conversion_iff (e1 e2 : Nat) :
    ExactCellConvertible (2 ^ e1) (2 ^ e2) ↔ e1 ≤ e2 := by
  rw [cell_conversion_iff]
  constructor
  · intro hdvd
    have hle : 2 ^ e1 ≤ 2 ^ e2 := Nat.le_of_dvd (Nat.pow_pos (by decide)) hdvd
    by_cases hle' : e1 ≤ e2
    · exact hle'
    · exfalso
      have hlt : e2 < e1 := by omega
      have hstrict := two_pow_lt_two_pow_of_lt hlt
      omega
  · intro hle
    refine ⟨2 ^ (e2 - e1), ?_⟩
    rw [← Nat.pow_add, Nat.add_sub_of_le hle]

/-- **Swap-In Double-Quantization Obstruction III-7 (`double_quant_swap_obstruction`).**
    Even when moving to a COARSER scale (`a = 3 < 5 = b`), non-divisible rescaling (as occurs
    when CPU swap-in recomputes a dynamic `amax` scale) admits NO exact code-only map:
    inputs `4` and `5` share width-`3` code `1` yet have width-`5` codes `0 ≠ 1`. -/
theorem double_quant_swap_obstruction :
    ¬ ExactCellConvertible 3 5 ∧
    (4 / 3 = 5 / 3) ∧ (4 / 5 = 0) ∧ (5 / 5 = 1) := by
  refine ⟨?_, by decide, by decide, by decide⟩
  rw [cell_conversion_iff]
  decide

/-! ============================================================================
    PART IV — Necessary & Sufficient Causal Scale KV Invariance &
              Full Jubilee Lifecycle Composition (`Hot == Cold`, `k!`, `C*`, `SAFETY`)
    ============================================================================ -/

/-- **Structural Characterization IV-1 (`causal_scale_iff_take`).**
    A scale policy is `CausalScale` iff at every in-bounds position `t < ks.length`,
    its scale depends solely on the causal prefix `ks.take (t + 1)`. -/
theorem causal_scale_iff_take (pol : ScalePolicy) :
    CausalScale pol ↔
      ∀ (ks : List Nat) (t : Nat), t < ks.length → pol ks t = pol (ks.take (t + 1)) t := by
  constructor
  · intro hc ks t ht
    have hsplit : ks = ks.take (t + 1) ++ ks.drop (t + 1) := (List.take_append_drop (t + 1) ks).symm
    have ht_take : t < (ks.take (t + 1)).length := by
      rw [List.length_take]
      omega
    conv => lhs; rw [hsplit]
    exact hc (ks.take (t + 1)) (ks.drop (t + 1)) t ht_take
  · intro htake pfx sfx t ht
    have hlt_full : t < (pfx ++ sfx).length := by simp; omega
    have htake_eq : (pfx ++ sfx).take (t + 1) = pfx.take (t + 1) :=
      List.take_append_of_le_length (by omega)
    rw [htake (pfx ++ sfx) t hlt_full, htake_eq, ← htake pfx t ht]

/-- **Sharp Upper == Lower Theorem IV-2 (`causal_scale_hot_eq_cold_iff` — Track-B F1-B06).**
    A KV quantization scale policy preserves exact prefix `Hot == Cold` across ALL clean
    prefixes `pfx` and ALL downstream skill-contaminated suffixes `sfx` IF AND ONLY IF
    the policy is strictly causal (`CausalScale pol`). -/
theorem causal_scale_hot_eq_cold_iff (pol : ScalePolicy) :
    (∀ pfx sfx : List Nat, hotForkKV pol pfx sfx = coldPrefixKV pol pfx) ↔ CausalScale pol := by
  constructor
  · intro hHot pfx sfx t ht
    have heq := hHot pfx sfx
    have hidx := congrArg (fun l => l[t]?) heq
    have hlen : pfx.length ≤ (pfx ++ sfx).length := by simp
    simp only [hotForkKV, coldPrefixKV, quantKV, List.getElem?_take, ht, ite_true,
      List.getElem?_map, List.getElem?_range (Nat.lt_of_lt_of_le ht hlen),
      List.getElem?_range ht, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hidx
    exact hidx.2
  · intro hCausal pfx sfx
    unfold hotForkKV coldPrefixKV quantKV
    rw [← List.map_take, range_append_take]
    apply List.map_congr_left
    intro t ht
    have hlt : t < pfx.length := List.mem_range.mp ht
    rw [getD_append_left pfx sfx t hlt, hCausal pfx sfx t hlt]

/-- **Corollary IV-3 (`causal_scale_dequant_and_digest_exact`).**
    Any `CausalScale` policy preserves quantized KV codes, dequantized KV magnitudes, AND
    every canonical digest (`DelSHA == 0`) identically across `fork_at`. -/
theorem causal_scale_dequant_and_digest_exact (pol : ScalePolicy) (hc : CausalScale pol)
    (pfx sfx : List Nat) (dig : List (Nat × Nat) → Nat) :
    hotForkKV pol pfx sfx = coldPrefixKV pol pfx ∧
    dequantKV (hotForkKV pol pfx sfx) = dequantKV (coldPrefixKV pol pfx) ∧
    dig (hotForkKV pol pfx sfx) = dig (coldPrefixKV pol pfx) := by
  have h := (causal_scale_hot_eq_cold_iff pol).mpr hc pfx sfx
  exact ⟨h, congrArg dequantKV h, congrArg dig h⟩

/-- **Constructive Fix Family A (`staticFrozenScale_causal`).**
    Offline-calibrated static FP8/INT8 scales frozen alongside `W_base` are strictly causal. -/
theorem staticFrozenScale_causal (c : Nat) : CausalScale (staticFrozenScale c) := by
  intro _ _ _ _; rfl

/-- **Constructive Fix Family B (`perTokenCausalScale_causal`).**
    Per-token causal FP8/INT8 scales depending solely on token `t`'s magnitude are strictly causal. -/
theorem perTokenCausalScale_causal (f : Nat → Nat) : CausalScale (perTokenCausalScale f) := by
  intro pfx sfx t ht
  unfold perTokenCausalScale
  rw [getD_append_left pfx sfx t ht]

/-- **Constructive Fix Family C (`runningPrefixCausalScale_causal`).**
    Write-once causal running-prefix scales (depending only on `ks.take (t + 1)`) are
    strictly causal because earlier tokens are never retroactively rescaled. -/
theorem runningPrefixCausalScale_causal (f : List Nat → Nat) :
    CausalScale (runningPrefixCausalScale f) := by
  intro pfx sfx t ht
  unfold runningPrefixCausalScale
  rw [List.take_append_of_le_length (by omega)]

/-- Exact-Z integer accumulator sum (`int64` Abelian domain). -/
def isum : List Int → Int
  | [] => 0
  | x :: xs => x + isum xs

/-- **`k!` Permutation Invariance Lemma (`isum_perm`).** -/
theorem isum_perm {xs ys : List Int} (h : xs.Perm ys) : isum xs = isum ys := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [isum, ih]
  | swap => simp only [isum]; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- Continual-learning skill registry with sticky `C*` tombstone set. -/
structure SkillRegistry where
  live : List Nat
  cstar : List Nat
  deriving DecidableEq, Repr

/-- Enroll skill `k` iff not tombstoned in sticky `C*` (anti-resurrection). -/
def enrollSkill (r : SkillRegistry) (k : Nat) : SkillRegistry :=
  if k ∈ r.cstar then r else ⟨k :: r.live, r.cstar⟩

/-- Excise skill `k` from `live` and permanently record `k` in sticky `C*`. -/
def exciseSkill (r : SkillRegistry) (k : Nat) : SkillRegistry :=
  ⟨r.live.filter (fun j => j != k), k :: r.cstar⟩

/-- **Sticky `C*` Anti-Resurrection Theorem (`cstar_excise_and_no_resurrection`).**
    Excising `k` removes every occurrence of `k` from `live`, permanently adds `k` to
    sticky `C*`, preserves all prior tombstones, and makes subsequent re-enrollment of `k`
    a no-op. -/
theorem cstar_excise_and_no_resurrection (r : SkillRegistry) (k : Nat) :
    let r1 := exciseSkill r k
    k ∉ r1.live ∧
    k ∈ r1.cstar ∧
    (∀ j, j ∈ r.cstar → j ∈ r1.cstar) ∧
    enrollSkill r1 k = r1 := by
  dsimp only
  have hnotmem : k ∉ (exciseSkill r k).live := by
    simp [exciseSkill]
  have hmem : k ∈ (exciseSkill r k).cstar := by
    simp [exciseSkill]
  have hmono : ∀ j, j ∈ r.cstar → j ∈ (exciseSkill r k).cstar := by
    intro j hj
    simp [exciseSkill, hj]
  have hnores : enrollSkill (exciseSkill r k) k = exciseSkill r k := by
    unfold enrollSkill
    simp [hmem]
  exact ⟨hnotmem, hmem, hmono, hnores⟩

/-- Exact-Z suffix token magnitudes from frozen `W_base` (`baseTok`) plus Abelian sum of
    active skills in `live` (ignoring tombstoned IDs via `delta`). -/
def suffixMagnitudes (baseTok : Nat → Int) (delta : Nat → Nat → Int)
    (live : List Nat) (positions : List Nat) : List Nat :=
  positions.map fun pos => (baseTok pos + isum (live.map fun k => delta k pos)).natAbs

/-- Safety-gated quantized KV prefix readout: when `safetyVeto = true`, emits fail-closed
    `refusal` unconditionally (dominant over all active skills and quantization policies). -/
def safetyGatedForkKV (pol : ScalePolicy) (refusal : List (Nat × Nat))
    (safetyVeto : Bool) (pfx sfx : List Nat) : List (Nat × Nat) :=
  if safetyVeto then refusal else hotForkKV pol pfx sfx

/-- **Unified Composition Theorem IV-4 (`causal_lifecycle_hot_eq_cold_kfact_safety`).**
    Under any `CausalScale` policy `pol` with frozen base `baseTok` and Exact-Z skill deltas:
    1. **Exact `Hot == Cold` (`DelSHA == 0`):** Forking back to clean prefix `pfx` after
       arbitrary downstream skill execution and excision matches `coldPrefixKV` bit-for-bit
       under every digest `dig`.
    2. **`k!` Enrollment-Order Invariance:** Any two permuted active skill orders `l1.Perm l2`
       produce identical suffix magnitudes and identical quantized full KV caches.
    3. **Sticky `C*` Anti-Resurrection:** Excising `k` permanently blocks re-enrollment.
    4. **Unconditional `SAFETY` Dominance:** When `safetyVeto = true`, `safetyGatedForkKV`
       returns `refusal` independently of `pol`, `pfx`, `sfx`, and active skills. -/
theorem causal_lifecycle_hot_eq_cold_kfact_safety
    (pol : ScalePolicy) (hc : CausalScale pol)
    (baseTok : Nat → Int) (delta : Nat → Nat → Int)
    (l1 l2 : List Nat) (hperm : l1.Perm l2)
    (pfx positions : List Nat) (r : SkillRegistry) (k : Nat)
    (refusal : List (Nat × Nat)) (dig : List (Nat × Nat) → Nat) :
    let sfx1 := suffixMagnitudes baseTok delta l1 positions
    let sfx2 := suffixMagnitudes baseTok delta l2 positions
    hotForkKV pol pfx sfx1 = coldPrefixKV pol pfx ∧
    dig (hotForkKV pol pfx sfx1) = dig (coldPrefixKV pol pfx) ∧
    sfx1 = sfx2 ∧
    quantKV pol (pfx ++ sfx1) = quantKV pol (pfx ++ sfx2) ∧
    enrollSkill (exciseSkill r k) k = exciseSkill r k ∧
    safetyGatedForkKV pol refusal true pfx sfx1 = refusal := by
  dsimp only
  have hsfx : suffixMagnitudes baseTok delta l1 positions =
      suffixMagnitudes baseTok delta l2 positions := by
    unfold suffixMagnitudes
    apply List.map_congr_left
    intro pos _
    rw [isum_perm (hperm.map (fun sk => delta sk pos))]
  have hhot := (causal_scale_hot_eq_cold_iff pol).mpr hc pfx
    (suffixMagnitudes baseTok delta l1 positions)
  have hnores := (cstar_excise_and_no_resurrection r k).2.2.2
  refine ⟨hhot, congrArg dig hhot, hsfx, ?_, hnores, rfl⟩
  rw [hsfx]

/-! ============================================================================
    PART V — Nontrivial Concrete Realizability Witnesses (≥ 2 per Main Fix)
    ============================================================================ -/

/-- **Witness V-1A (for `cell_conversion_iff`: non-dyadic `3 ∣ 12`, factor `k = 4`).**
    Verifies exact code-only coarsening `x / 3 ↦ (x / 3) / 4 = x / 12` on nontrivial inputs
    while simultaneously proving downward recovery `12 → 3` and incommensurable `3 → 5`
    are impossible. -/
theorem witness_cell_conversion_non_dyadic :
    ExactCellConvertible 3 12 ∧
    ¬ ExactCellConvertible 12 3 ∧
    ¬ ExactCellConvertible 3 5 ∧
    ([0, 2, 3, 11, 12, 17, 23, 24, 37].map fun x => (x / 3) / 4) =
      ([0, 2, 3, 11, 12, 17, 23, 24, 37].map fun x => x / 12) ∧
    ([0, 2, 3, 11, 12, 17, 23, 24, 37].map fun x => x / 12) = [0, 0, 0, 0, 1, 1, 1, 2, 3] := by
  refine ⟨(cell_conversion_iff 3 12).mpr (by decide),
    no_downward_cell_recovery 12 3 (by decide) (by decide),
    double_quant_swap_obstruction.1, by decide, by decide⟩

/-- **Witness V-1B (for `cell_conversion_iff` & `dyadic_cell_conversion_iff`: `2^2 → 2^5`).**
    Verifies exact power-of-two FP8 exponent step-up (`4 → 32`, shift `8`) and impossibility
    of downward exponent refinement (`32 → 4`). -/
theorem witness_cell_conversion_dyadic :
    ExactCellConvertible (2 ^ 2) (2 ^ 5) ∧
    ¬ ExactCellConvertible (2 ^ 5) (2 ^ 2) ∧
    ([0, 3, 4, 31, 32, 63, 64, 99].map fun x => (x / 4) / 8) =
      ([0, 3, 4, 31, 32, 63, 64, 99].map fun x => x / 32) ∧
    ([0, 3, 4, 31, 32, 63, 64, 99].map fun x => x / 32) = [0, 0, 0, 0, 1, 1, 2, 3] := by
  refine ⟨(dyadic_cell_conversion_iff 2 5).mpr (by decide),
    fun h => by have := (dyadic_cell_conversion_iff 5 2).mp h; omega,
    by decide, by decide⟩

/-- **Witness V-2A (for `causal_scale_hot_eq_cold_iff`: static frozen base-calibrated scale).**
    Under severe excised-skill outliers `[100, 250, 999]`, `staticFrozenScale 3` preserves
    distinct prefix codes `[(3, 3), (4, 3), (5, 3), (7, 3)]` and exact `Hot == Cold`. -/
theorem witness_causal_static_frozen :
    let pol := staticFrozenScale 3
    CausalScale pol ∧
    hotForkKV pol [10, 13, 17, 22] [100, 250, 999] = coldPrefixKV pol [10, 13, 17, 22] ∧
    coldPrefixKV pol [10, 13, 17, 22] = [(3, 3), (4, 3), (5, 3), (7, 3)] ∧
    dequantKV (hotForkKV pol [10, 13, 17, 22] [100, 250, 999]) = [9, 12, 15, 21] := by
  exact ⟨staticFrozenScale_causal 3, by decide, by decide, by decide⟩

/-- **Witness V-2B (for `causal_scale_hot_eq_cold_iff`: strictly per-token causal scale).**
    Distinct per-token scales `[2, 3, 6, 10]` on `[10, 13, 24, 40]` remain bit-identical
    under arbitrary downstream skill outliers `[100, 250, 999]`. -/
theorem witness_causal_per_token :
    let pol := perTokenCausalScale (fun v => max 1 (v / 4))
    CausalScale pol ∧
    hotForkKV pol [10, 13, 24, 40] [100, 250, 999] = coldPrefixKV pol [10, 13, 24, 40] ∧
    coldPrefixKV pol [10, 13, 24, 40] = [(5, 2), (4, 3), (4, 6), (4, 10)] ∧
    dequantKV (hotForkKV pol [10, 13, 24, 40] [100, 250, 999]) = [10, 12, 24, 40] := by
  exact ⟨perTokenCausalScale_causal (fun v => max 1 (v / 4)), by decide, by decide, by decide⟩

/-- **Witness V-2C (for `causal_scale_hot_eq_cold_iff`: write-once causal running prefix scale).**
    Forward-only running `amax` adapts scales `[2, 5, 5]` across prefix `[10, 20, 12]`
    without ever leaking future outliers `[100, 250]` backwards into the prefix. -/
theorem witness_causal_running_prefix :
    let pol := runningPrefixCausalScale (fun hist => max 1 (listMax hist / 4))
    CausalScale pol ∧
    hotForkKV pol [10, 20, 12] [100, 250] = coldPrefixKV pol [10, 20, 12] ∧
    coldPrefixKV pol [10, 20, 12] = [(5, 2), (4, 5), (2, 5)] := by
  exact ⟨runningPrefixCausalScale_causal (fun hist => max 1 (listMax hist / 4)),
    by decide, by decide⟩

/-- **Witness V-3A (for `page_aligned_fork_iff`: aligned boundary `t0 = 4, P = 4`).** -/
theorem witness_page_aligned_fork :
    let pol := dynamicPageAmaxScale 4 4
    hotForkKV pol [10, 13, 8, 12] [100, 200] = coldPrefixKV pol [10, 13, 8, 12] ∧
    coldPrefixKV pol [10, 13, 8, 12] = [(3, 3), (4, 3), (2, 3), (4, 3)] := by
  decide

/-- **Witness V-3B (for `snapped_page_fork_exact`: unaligned `t0 = 6, P = 4` snaps to `4`).**
    Shows unaligned `fork_at(6)` leaks `[100]` into tokens `4..5`, whereas snapping to
    `snapPageBoundary 4 6 = 4` preserves exact `Hot == Cold` on tokens `0..3` (`2` tail replay). -/
theorem witness_page_snap_recovery :
    let pol := dynamicPageAmaxScale 4 4
    let pfx : List Nat := [10, 13, 8, 12, 9, 11]
    let sfx : List Nat := [100]
    snapPageBoundary 4 6 = 4 ∧
    hotForkKV pol pfx sfx ≠ coldPrefixKV pol pfx ∧
    hotForkKV pol (pfx.take 4) (pfx.drop 4 ++ sfx) = coldPrefixKV pol (pfx.take 4) := by
  decide

/-- Concrete 3-skill Exact-Z delta table for lifecycle witness. -/
def demoBaseTok : Nat → Int := fun pos => (pos : Int) * 3 + 10
def demoDelta : Nat → Nat → Int := fun k pos =>
  if k = 1 then 40 + (pos : Int)
  else if k = 2 then 200 - (pos : Int) * 2
  else if k = 3 then -15 + (pos : Int)
  else 0

/-- **Witness V-4 (Unified Lifecycle: `Hot == Cold`, `k!` permutation, sticky `C*`, `SAFETY`).** -/
theorem witness_lifecycle_kfact_cstar_safety :
    let pol := perTokenCausalScale (fun v => max 1 (v / 4))
    let pfx : List Nat := [10, 13, 24]
    let pos : List Nat := [3, 4]
    let sfxA := suffixMagnitudes demoBaseTok demoDelta [1, 2, 3] pos
    let sfxB := suffixMagnitudes demoBaseTok demoDelta [3, 1, 2] pos
    let reg0 : SkillRegistry := ⟨[1, 2, 3], []⟩
    let reg1 := exciseSkill reg0 2
    let refKV : List (Nat × Nat) := [(0, 1)]
    sfxA = sfxB ∧
    sfxA = [244, 247] ∧
    hotForkKV pol pfx sfxA = coldPrefixKV pol pfx ∧
    quantKV pol (pfx ++ sfxA) = quantKV pol (pfx ++ sfxB) ∧
    reg1.live = [1, 3] ∧
    enrollSkill reg1 2 = reg1 ∧
    safetyGatedForkKV pol refKV true pfx sfxA = refKV ∧
    safetyGatedForkKV pol refKV false pfx sfxA = coldPrefixKV pol pfx := by
  decide

end JubileeV9.M06

-- Exhaustive Axiom Audit (must report ONLY standard Lean axioms: propext, Quot.sound, Classical.choice)
#print axioms JubileeV9.M06.listMax_append
#print axioms JubileeV9.M06.mem_le_listMax
#print axioms JubileeV9.M06.listMax_perm
#print axioms JubileeV9.M06.listMax_replicate_zero
#print axioms JubileeV9.M06.getD_append_left
#print axioms JubileeV9.M06.pageSlice_append_left
#print axioms JubileeV9.M06.dynamic_kv_amax_leaks_prefix
#print axioms JubileeV9.M06.dynamic_page_amax_never_causal
#print axioms JubileeV9.M06.dynamic_request_amax_never_causal
#print axioms JubileeV9.M06.range_append_take
#print axioms JubileeV9.M06.page_aligned_fork_exact
#print axioms JubileeV9.M06.page_aligned_fork_iff
#print axioms JubileeV9.M06.snapped_page_fork_exact
#print axioms JubileeV9.M06.cell_conversion_collision
#print axioms JubileeV9.M06.cell_conversion_iff
#print axioms JubileeV9.M06.cell_conversion_unique
#print axioms JubileeV9.M06.no_downward_cell_recovery
#print axioms JubileeV9.M06.cell_conversion_bidir_iff
#print axioms JubileeV9.M06.two_pow_lt_two_pow_of_lt
#print axioms JubileeV9.M06.dyadic_cell_conversion_iff
#print axioms JubileeV9.M06.double_quant_swap_obstruction
#print axioms JubileeV9.M06.causal_scale_iff_take
#print axioms JubileeV9.M06.causal_scale_hot_eq_cold_iff
#print axioms JubileeV9.M06.causal_scale_dequant_and_digest_exact
#print axioms JubileeV9.M06.staticFrozenScale_causal
#print axioms JubileeV9.M06.perTokenCausalScale_causal
#print axioms JubileeV9.M06.runningPrefixCausalScale_causal
#print axioms JubileeV9.M06.isum_perm
#print axioms JubileeV9.M06.cstar_excise_and_no_resurrection
#print axioms JubileeV9.M06.causal_lifecycle_hot_eq_cold_kfact_safety
#print axioms JubileeV9.M06.witness_cell_conversion_non_dyadic
#print axioms JubileeV9.M06.witness_cell_conversion_dyadic
#print axioms JubileeV9.M06.witness_causal_static_frozen
#print axioms JubileeV9.M06.witness_causal_per_token
#print axioms JubileeV9.M06.witness_causal_running_prefix
#print axioms JubileeV9.M06.witness_page_aligned_fork
#print axioms JubileeV9.M06.witness_page_snap_recovery
#print axioms JubileeV9.M06.witness_lifecycle_kfact_cstar_safety
