import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Finset.Fold
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FinCases

/-!
# V9-M36 — K=100K-1M Certified Outer-Radius Bucket Pruning vs. Euclidean/HNSW ANN Obstruction

Jubilee AI v9.0 (Operation Frontier Drop-In) · Stage-2 Formal Verification Miner 36 / 42
Domain F6 | Track-B F6-B06 | Backend: Lean 4.36.0 + Targeted Mathlib

Self-contained module (`autoImplicit false`, zero imports of other Jubilee Lean files,
targeted Mathlib imports only, zero proof holes, zero custom axioms, zero kernel-bypassing
evaluation).

## Summary of Machine-Checked Results

* **Part I — Euclidean Geometry, Sharp Triangle Envelopes & `V6-M19` Compact Ellipsoid Bridge:**
  - `cauchy_schwarz_sq`: finite-dimensional Cauchy–Schwarz inequality via Lagrange's identity.
  - `triangle_sq_upper` / `reverse_triangle_sq_lower`: squared triangle-inequality envelope.
  - `triangle_envelope_tight`: **Upper == Lower** exact attainment of `(rMem + ρ)²`.
  - `compact_ellipsoid_outer_radius_bound`: bridges `V6-M19` full-covariance Mahalanobis
    compact score `dcF_score P R² c q ≤ τ` directly to Euclidean outer radius
    `‖y - μ‖² ≤ T · R² + τ · max(1, T)`.
* **Part II — Euclidean ANN & Stateful HNSW Graph Obstructions:**
  - `euclidean_nn_misses_ellipsoid_winner`: explicit `ℝ²` countermodel where Euclidean NN
    picks a rejected isotropic skill (`d² = 1`) and misses the accepted anisotropic winner (`d² = 4`).
  - `euclidean_topk_miss_wall`: **arbitrary top-`M` impossibility wall** — for EVERY `M : ℕ`,
    `M` closer Euclidean decoys can displace the unique true anisotropic winner to rank `M + 1`.
  - `hnsw_graph_breaks_hot_eq_cold`: explicit degree-bounded HNSW proximity graph countermodel
    proving BOTH `k!` enrollment-order non-invariance AND post-excision `Hot ≠ Cold`
    (`DelSHA ≠ 0`, ghost node/edge retention, and divergent search output).
* **Part III — Certified Outer-Radius Bucket Pruning & Exact `O(K)` Equivalence:**
  - `certified_bucket_prune_zero_fn`: triangle-inequality bucket pruning (`(rMem + ρ)² < ‖x - c‖²`)
    has **0 false negatives**.
  - `certified_bucket_prune_sqrt_form`: Euclidean metric form `rMem + ρ < d(x, c)`.
  - `certified_bucket_prune_ellipsoid`: end-to-end zero-FN pruning directly for full-covariance
    `V6-M19` compact ellipsoids.
  - `outward_padded_bucket_prune_zero_fn`: finite-precision outward-rounding refinement guard.
  - `bucket_prune_threshold_sharp`: **Sharp `Upper == Lower` converse** — ANY threshold
    `M' < rMem + ρ` produces a concrete false negative!
  - `uncapped_envelope_disables_pruning`: **Proverbs 30 honesty wall** — an uncapped vacuum
    ellipsoid inflates its bucket envelope above `d(x, c)`, preventing pruning (degrading
    losslessly to linear scan rather than false negatives).
  - `pruned_accepted_eq_full_scan` & `pruned_winner_eq_full_scan`: **exact equality**
    (0 false negatives AND 0 false positives) between pruned bucket routing and full `O(K)` scan.
  - `safety_dominance_preserved_under_pruning`: unconditional `SAFETY` dominance preserved.
* **Part IV — Exact `Hot == Cold` (`DelSHA == 0`), `k!` Invariance & Sticky `C*`:**
  - `hot_excise_eq_cold_bucket_index`, `bucket_index_perm_invariant`,
    `bucket_index_hot_eq_cold_perm`: bucket membership AND recomputed per-bucket certified
    envelopes are pure functions of the surviving skill set (exact `Hot == Cold`, `DelSHA == 0`,
    and `k!` enrollment-order invariance).
  - `sticky_tombstone_blocks_resurrection`: sticky `C*` anti-resurrection under re-enrollment.
* **Part V — Concrete Nontrivial Realizability Witnesses (2 per Main Constructive Fix).**

Proverbs 30 Honesty: All theorems apply strictly to the real-valued / discrete models defined
below; CPU throughput and IEEE-754 outward-padding parity at `K = 100,000` are verified
deterministically in `verify.py` (`[EMPIRICAL CPU]`), while live multi-GPU latency numbers
remain `[UNMEASURED - ABSTAIN]`.
-/

set_option autoImplicit false

noncomputable section

namespace V9M36

open Finset

/-! ## Part I: Euclidean Geometry, Sharp Triangle Envelopes & Compact Ellipsoid Bridge -/

section GeometryAndEllipsoid

/-- Squared Euclidean norm in `ℝ^d`. -/
def nsqD {d : Nat} (v : Fin d → ℝ) : ℝ := ∑ i : Fin d, v i ^ 2

/-- Euclidean inner product in `ℝ^d`. -/
def dotD {d : Nat} (u v : Fin d → ℝ) : ℝ := ∑ i : Fin d, u i * v i

/-- Euclidean metric distance `d(u, v) = ‖u - v‖₂` in `ℝ^d`. -/
def distD {d : Nat} (u v : Fin d → ℝ) : ℝ := Real.sqrt (nsqD (u - v))

/-- Full-covariance quadratic form `cᵀ P c` for an arbitrary `k × k` real matrix `P`. -/
def quadForm {k : Nat} (P : Fin k → Fin k → ℝ) (c : Fin k → ℝ) : ℝ :=
  ∑ i : Fin k, ∑ j : Fin k, c i * P i j * c j

/-- Spectral lower-eigenvalue bound `‖c‖² ≤ T · cᵀ P c` (`T ≥ λ_max(Σ) = 1 / λ_min(P)`). -/
def SpectralBound {k : Nat} (P : Fin k → Fin k → ℝ) (T : ℝ) : Prop :=
  ∀ c : Fin k → ℝ, nsqD c ≤ T * quadForm P c

/-- Compact full-covariance tube-plus-ellipsoid OOD score (`V6-M19`). -/
def dcFScore {k d : Nat} (P : Fin k → Fin k → ℝ) (R2 : ℝ)
    (c : Fin k → ℝ) (q : Fin d → ℝ) : ℝ :=
  nsqD q + max 0 (quadForm P c - R2)

/-- Exact outer squared radius `ρ*² = T · R² + τ · max(1, T)` (`V6-M19`). -/
def outerRadSq (T R2 τ : ℝ) : ℝ := T * R2 + τ * max 1 T

theorem nsqD_nonneg {d : Nat} (v : Fin d → ℝ) : 0 ≤ nsqD v :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem distD_nonneg {d : Nat} (u v : Fin d → ℝ) : 0 ≤ distD u v :=
  Real.sqrt_nonneg _

theorem distD_sq {d : Nat} (u v : Fin d → ℝ) : distD u v ^ 2 = nsqD (u - v) :=
  Real.sq_sqrt (nsqD_nonneg (u - v))

theorem outerRadSq_nonneg {T R2 τ : ℝ} (hT : 0 ≤ T) (hR2 : 0 ≤ R2) (hτ : 0 ≤ τ) :
    0 ≤ outerRadSq T R2 τ := by
  unfold outerRadSq
  have hm : 0 ≤ max 1 T := le_trans zero_le_one (le_max_left 1 T)
  exact add_nonneg (mul_nonneg hT hR2) (mul_nonneg hτ hm)

/-- Polarization expansion `‖x - c‖² = ‖x - μ‖² + 2⟨x - μ, μ - c⟩ + ‖μ - c‖²`. -/
theorem nsqD_add_expand {d : Nat} (x c μ : Fin d → ℝ) :
    nsqD (x - c) = nsqD (x - μ) + 2 * dotD (x - μ) (μ - c) + nsqD (μ - c) := by
  unfold nsqD dotD
  have hpt : ∀ i : Fin d,
      (x i - c i) ^ 2 = (x i - μ i) ^ 2 + 2 * ((x i - μ i) * (μ i - c i)) + (μ i - c i) ^ 2 := by
    intro i; ring
  simp only [Pi.sub_apply]
  simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]

/-- Finite-dimensional Cauchy–Schwarz inequality proved via Lagrange's identity. -/
theorem cauchy_schwarz_sq {d : Nat} (u v : Fin d → ℝ) :
    (dotD u v) ^ 2 ≤ nsqD u * nsqD v := by
  have hnn : 0 ≤ ∑ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2 :=
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hexp :
      ∑ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2 =
      2 * (nsqD u * nsqD v - (dotD u v) ^ 2) := by
    have h1 : ∀ i j : Fin d,
        (u i * v j - u j * v i) ^ 2 =
        u i ^ 2 * v j ^ 2 + u j ^ 2 * v i ^ 2 - 2 * ((u i * v i) * (u j * v j)) := by
      intro i j; ring
    simp_rw [h1, Finset.sum_sub_distrib, Finset.sum_add_distrib]
    have s1 : ∑ i : Fin d, ∑ j : Fin d, u i ^ 2 * v j ^ 2 = nsqD u * nsqD v := by
      unfold nsqD
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
    have s2 : ∑ i : Fin d, ∑ j : Fin d, u j ^ 2 * v i ^ 2 = nsqD u * nsqD v := by
      rw [Finset.sum_comm]
      exact s1
    have s3 : ∑ i : Fin d, ∑ j : Fin d, 2 * ((u i * v i) * (u j * v j)) = 2 * (dotD u v) ^ 2 := by
      unfold dotD
      simp_rw [← Finset.mul_sum]
      rw [← Finset.sum_mul, sq]
    rw [s1, s2, s3]
    ring
  linarith

/-- Squared triangle inequality: `‖u‖² ≤ a²` and `‖v‖² ≤ b²` imply `‖u + v‖² ≤ (a + b)²`. -/
theorem triangle_sq_upper {d : Nat} (u v : Fin d → ℝ) {a b : ℝ}
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hu : nsqD u ≤ a ^ 2) (hv : nsqD v ≤ b ^ 2) :
    nsqD (u + v) ≤ (a + b) ^ 2 := by
  have hcs : (dotD u v) ^ 2 ≤ nsqD u * nsqD v := cauchy_schwarz_sq u v
  have hprod : (dotD u v) ^ 2 ≤ (a * b) ^ 2 := by
    calc (dotD u v) ^ 2
        ≤ nsqD u * nsqD v := hcs
      _ ≤ a ^ 2 * b ^ 2 := mul_le_mul hu hv (nsqD_nonneg v) (sq_nonneg a)
      _ = (a * b) ^ 2 := by ring
  have hdot : dotD u v ≤ a * b := by
    have hnn : 0 ≤ a * b := mul_nonneg ha hb
    nlinarith [sq_nonneg (dotD u v - a * b)]
  have hexp : nsqD (u + v) = nsqD u + 2 * dotD u v + nsqD v := by
    unfold nsqD dotD
    have hpt : ∀ i : Fin d, (u i + v i) ^ 2 = u i ^ 2 + 2 * (u i * v i) + v i ^ 2 := by
      intro i; ring
    simp only [Pi.add_apply]
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
  nlinarith

/-- Bucket triangle bound: `‖μ - c‖² ≤ rMem²` and `‖x - μ‖² ≤ ρ²` imply `‖x - c‖² ≤ (rMem + ρ)²`. -/
theorem reverse_triangle_sq_lower {d : Nat} (x c μ : Fin d → ℝ) {rMem ρ : ℝ}
    (hr : 0 ≤ rMem) (hρ : 0 ≤ ρ)
    (hMem : nsqD (μ - c) ≤ rMem ^ 2) (hRad : nsqD (x - μ) ≤ ρ ^ 2) :
    nsqD (x - c) ≤ (rMem + ρ) ^ 2 := by
  have hsub : x - c = (x - μ) + (μ - c) := by
    ext i; simp only [Pi.sub_apply, Pi.add_apply]; ring
  rw [hsub, add_comm rMem ρ]
  exact triangle_sq_upper (x - μ) (μ - c) hρ hr hRad hMem

/-- **Sharpness (`Upper == Lower`) of the bucket triangle envelope:** in any dimension `d + 1 ≥ 1`,
for every `rMem ≥ 0` and `ρ ≥ 0`, collinear vectors attain `‖μ - c‖² = rMem²`, `‖x - μ‖² = ρ²`,
and `‖x - c‖² = (rMem + ρ)²` on the nose. -/
theorem triangle_envelope_tight {d : Nat} {rMem ρ : ℝ} :
    ∃ (c μ x : Fin (d + 1) → ℝ),
      nsqD (μ - c) = rMem ^ 2 ∧
      nsqD (x - μ) = ρ ^ 2 ∧
      nsqD (x - c) = (rMem + ρ) ^ 2 := by
  let c : Fin (d + 1) → ℝ := fun _ => 0
  let μ : Fin (d + 1) → ℝ := fun i => if i = 0 then rMem else 0
  let x : Fin (d + 1) → ℝ := fun i => if i = 0 then rMem + ρ else 0
  refine ⟨c, μ, x, ?_, ?_, ?_⟩
  · unfold nsqD
    rw [Fin.sum_univ_succ]
    simp [c, μ]
  · unfold nsqD
    rw [Fin.sum_univ_succ]
    simp [μ, x]
  · unfold nsqD
    rw [Fin.sum_univ_succ]
    simp [c, x]

/-- **`V6-M19` Full-Covariance Outer-Radius Bridge:** under orthogonal decomposition
`‖y - μ‖² = ‖c‖² + ‖q‖²` and spectral bound `‖c‖² ≤ T · cᵀ P c`, any query accepted by the
full-covariance compact ellipsoid (`dcFScore P R2 c q ≤ τ`) satisfies
`‖y - μ‖² ≤ outerRadSq T R2 τ`. -/
theorem compact_ellipsoid_outer_radius_bound {k d : Nat}
    (P : Fin k → Fin k → ℝ) (R2 T τ : ℝ) (hT : 0 ≤ T) (hS : SpectralBound P T)
    (y μ : Fin d → ℝ) (c : Fin k → ℝ) (q : Fin d → ℝ)
    (hPyth : nsqD (y - μ) = nsqD c + nsqD q)
    (hAcc : dcFScore P R2 c q ≤ τ) :
    nsqD (y - μ) ≤ outerRadSq T R2 τ := by
  rw [hPyth]
  have hc := hS c
  have hq := nsqD_nonneg q
  unfold dcFScore at hAcc
  unfold outerRadSq
  have hs0 : 0 ≤ max 0 (quadForm P c - R2) := le_max_left _ _
  have hs1 : quadForm P c - R2 ≤ max 0 (quadForm P c - R2) := le_max_right _ _
  rcases le_total 1 T with h1 | h1
  · rw [max_eq_right h1]
    nlinarith [mul_nonneg hT (sub_nonneg.mpr hs1),
      mul_nonneg (sub_nonneg.mpr h1)
        (show 0 ≤ τ - max 0 (quadForm P c - R2) by linarith)]
  · rw [max_eq_left h1]
    nlinarith [mul_nonneg hT (sub_nonneg.mpr hs1),
      mul_nonneg (sub_nonneg.mpr h1) hs0]

end GeometryAndEllipsoid

/-! ## Part II: Euclidean ANN & Stateful HNSW Graph Obstructions -/

section Obstructions

/-- **[OBSTRUCTION 1A — Euclidean NN Misses Ellipsoid Winner]**
At query `x = (2, 0)`, skill A (`μA = (1, 0)`, isotropic `w = 1, R² = 0`) is strictly closer
in Euclidean L2 (`‖x - μA‖² = 1 < 4 = ‖x - μB‖²`) yet rejected (`dcF_A = 1 > 1/2`), whereas
skill B (`μB = (0, 0)`, anisotropic tangent `w = 1/4, R² = 1`) is farther in L2 (`4 > 1`)
yet accepted with score `dcF_B = 0 ≤ 1/2`. -/
theorem euclidean_nn_misses_ellipsoid_winner :
    let x  : Fin 2 → ℝ := ![2, 0]
    let μA : Fin 2 → ℝ := ![1, 0]
    let μB : Fin 2 → ℝ := ![0, 0]
    let dcFA : ℝ := nsqD (x - μA)
    let dcFB : ℝ := (x 1 - μB 1) ^ 2 + max 0 ((1 / 4 : ℝ) * (x 0 - μB 0) ^ 2 - 1 ^ 2)
    nsqD (x - μA) < nsqD (x - μB) ∧
    (1 / 2 : ℝ) < dcFA ∧
    dcFB ≤ (1 / 2 : ℝ) := by
  intro x μA μB dcFA dcFB
  refine ⟨?_, ?_, ?_⟩
  · simp [nsqD, Fin.sum_univ_two, x, μA, μB]; norm_num
  · simp [dcFA, nsqD, Fin.sum_univ_two, x, μA]; norm_num
  · simp [dcFB, x, μB]; norm_num

/-- **[OBSTRUCTION 1B — Arbitrary Top-`M` Euclidean ANN Impossibility Wall]**
For EVERY finite Euclidean candidate cutoff `M : ℕ`, placing `M` rejected isotropic decoy skills
at `μ_decoy(j) = (1, 0)` (each at L2² = 1, `dcF = 1 > 1/2`) pushes the unique true anisotropic
winner `μB = (0, 0)` (at L2² = 4, `dcF = 0 ≤ 1/2`) strictly outside the Euclidean top-`M` set!
Hence NO fixed-`M` Euclidean top-`M` ANN can guarantee 0 false negatives on anisotropic ellipsoids. -/
theorem euclidean_topk_miss_wall (M : Nat) :
    let x : Fin 2 → ℝ := ![2, 0]
    let decoys : Fin M → (Fin 2 → ℝ) := fun _ => ![1, 0]
    let μWin : Fin 2 → ℝ := ![0, 0]
    let dcFWin : ℝ := (x 1 - μWin 1) ^ 2 + max 0 ((1 / 4 : ℝ) * (x 0 - μWin 0) ^ 2 - 1 ^ 2)
    (Finset.univ.filter (fun j : Fin M => nsqD (x - decoys j) < nsqD (x - μWin))).card = M ∧
    (∀ j : Fin M, (1 / 2 : ℝ) < nsqD (x - decoys j)) ∧
    dcFWin ≤ (1 / 2 : ℝ) := by
  intro x decoys μWin dcFWin
  have hlt : ∀ j : Fin M, nsqD (x - decoys j) < nsqD (x - μWin) := by
    intro j
    simp [nsqD, Fin.sum_univ_two, x, decoys, μWin]; norm_num
  refine ⟨?_, ?_, ?_⟩
  · rw [Finset.filter_true_of_mem (fun j _ => hlt j)]
    exact Finset.card_fin M
  · intro j
    simp [nsqD, Fin.sum_univ_two, x, decoys]; norm_num
  · simp [dcFWin, x, μWin]; norm_num

/-- 1D integer distance for discrete HNSW proximity-graph countermodels. -/
def dist1D (a b : Int) : Nat := (a - b).natAbs

/-- Stateful degree-bounded (`M_deg = 1`) HNSW layer-0 proximity graph with lazy tombstones. -/
structure HNSWGraph where
  nodes : List Nat
  edges : List (Nat × Nat)
  tombs : List Nat
  deriving DecidableEq, Repr

/-- Outgoing neighbors of node `u` in an HNSW graph. -/
def hnswOut (g : HNSWGraph) (u : Nat) : List Nat :=
  (g.edges.filter (fun e => decide (e.1 = u))).map Prod.snd

/-- Live outgoing neighbors of node `u` (skipping lazy-deleted tombstones). -/
def hnswLiveOut (g : HNSWGraph) (u : Nat) : List Nat :=
  (hnswOut g u).filter (fun v => !decide (v ∈ g.tombs))

/-- Select the nearest candidate to `target` from a non-empty list, breaking ties by first seen. -/
def argminDist (pos : Nat → Int) (target : Int) : List Nat → Option Nat
  | [] => none
  | x :: xs =>
    match argminDist pos target xs with
    | none => some x
    | some y => if dist1D (pos x) target ≤ dist1D (pos y) target then some x else some y

/-- Stateful HNSW insertion with max out-degree `M = 1`: connects `u` to its nearest existing
live node `v`, and adds the reverse edge `(v, u)` only if `v` currently has out-degree `< 1`. -/
def hnswInsert (pos : Nat → Int) (g : HNSWGraph) (u : Nat) : HNSWGraph :=
  let liveNodes := g.nodes.filter (fun x => !decide (x ∈ g.tombs))
  match argminDist pos (pos u) liveNodes with
  | none => { g with nodes := g.nodes ++ [u] }
  | some v =>
    let e1 := (u, v) :: g.edges
    let e2 := if (hnswOut g v).length < 1 then (v, u) :: e1 else e1
    { g with nodes := g.nodes ++ [u], edges := e2 }

/-- Build an HNSW graph sequentially from an enrollment list. -/
def hnswBuild (pos : Nat → Int) (xs : List Nat) : HNSWGraph :=
  xs.foldl (hnswInsert pos) ⟨[], [], []⟩

/-- Lazy-tombstone deletion in a stateful HNSW graph (does not rebuild historical edges). -/
def hnswLazyExcise (g : HNSWGraph) (u : Nat) : HNSWGraph :=
  { g with tombs := u :: g.tombs }

/-- Greedy best-first walk on live HNSW edges starting from `cur`. -/
def hnswGreedySearch (pos : Nat → Int) (g : HNSWGraph) (q : Int) : Nat → Nat → Nat
  | 0, cur => cur
  | fuel + 1, cur =>
    match argminDist pos q (hnswLiveOut g cur) with
    | none => cur
    | some nxt =>
      if dist1D (pos nxt) q < dist1D (pos cur) q then
        hnswGreedySearch pos g q fuel nxt
      else
        cur

/-- Concrete 3-skill geometry: `pos(0) = 0`, `pos(1) = 10`, `pos(2) = 20`. -/
def hnswPos : Nat → Int
  | 0 => 0
  | 1 => 10
  | 2 => 20
  | _ => 100

/-- **[OBSTRUCTION 2A — HNSW Insertion Order Breaks `k!` Invariance]**
Enrolling the exact same skill set `{0, 1, 2}` in permuted orders `[0, 1, 2]` vs `[0, 2, 1]`
produces distinct HNSW graph edge topologies AND distinct greedy search results for query
`q = 20` (`1 ≠ 2`). -/
theorem hnsw_order_breaks_kfact :
    ([0, 1, 2] : List Nat).Perm [0, 2, 1] ∧
    (hnswBuild hnswPos [0, 1, 2]).edges ≠ (hnswBuild hnswPos [0, 2, 1]).edges ∧
    hnswGreedySearch hnswPos (hnswBuild hnswPos [0, 1, 2]) 20 4 0 = 1 ∧
    hnswGreedySearch hnswPos (hnswBuild hnswPos [0, 2, 1]) 20 4 0 = 2 := by
  refine ⟨?_, by decide, by decide, by decide⟩
  exact List.Perm.cons 0 (List.Perm.swap 2 1 [])

/-- **[OBSTRUCTION 2B — Stateful HNSW Graph Breaks `Hot == Cold` (`DelSHA ≠ 0`) & `k!`]**
Hot-enrolling `[0, 1, 2]` and lazy-excising skill `1` leaves ghost node `1` and orphaned edge
`(0, 1)` in the HNSW graph, breaking BOTH:
1. Index-state `Hot == Cold` (`gHot ≠ gCold`, `1 ∈ gHot.nodes`, `1 ∉ gCold.nodes`, `DelSHA ≠ 0`);
2. Query-routing `Hot == Cold` (`gHot` returns `0` at distance 20, whereas cold rebuild `[0, 2]`
   returns exact winner `2` at distance 0);
3. `k!` enrollment-order invariance (`[0, 1, 2]` vs `[0, 2, 1]` return `1 ≠ 2`). -/
theorem hnsw_graph_breaks_hot_eq_cold :
    let gHot := hnswLazyExcise (hnswBuild hnswPos [0, 1, 2]) 1
    let gCold := hnswBuild hnswPos [0, 2]
    gHot ≠ gCold ∧
    (1 ∈ gHot.nodes ∧ 1 ∉ gCold.nodes) ∧
    hnswGreedySearch hnswPos gHot 20 4 0 = 0 ∧
    hnswGreedySearch hnswPos gCold 20 4 0 = 2 ∧
    ([0, 1, 2] : List Nat).Perm [0, 2, 1] ∧
    hnswGreedySearch hnswPos (hnswBuild hnswPos [0, 1, 2]) 20 4 0 ≠
      hnswGreedySearch hnswPos (hnswBuild hnswPos [0, 2, 1]) 20 4 0 := by
  intro gHot gCold
  refine ⟨by decide, by decide, by decide, by decide, ?_, by decide⟩
  exact List.Perm.cons 0 (List.Perm.swap 2 1 [])

end Obstructions

/-! ## Part III: Certified Outer-Radius Bucket Pruning & Exact `O(K)` Equivalence -/

section CertifiedBucketPruning

/-- **[CONSTRUCTIVE FIX 1A — Certified Outer-Radius Bucket Pruning (Zero False Negatives)]**
If a frozen bucket centroid `c` contains a skill centered at `μ` with `‖μ - c‖² ≤ rMem²`, and
the skill's score obeys outer radius `ρ ≥ 0` (`score y ≤ τ → ‖y - μ‖² ≤ ρ²`), then any query `x`
with `(rMem + ρ)² < ‖x - c‖²` CANNOT satisfy `score x ≤ τ`. Pruning that bucket has **0 FN**. -/
theorem certified_bucket_prune_zero_fn {d : Nat}
    (x c μ : Fin d → ℝ) (rMem ρ τ : ℝ) (score : (Fin d → ℝ) → ℝ)
    (hr : 0 ≤ rMem) (hρ : 0 ≤ ρ)
    (hMem : nsqD (μ - c) ≤ rMem ^ 2)
    (hOuter : ∀ y : Fin d → ℝ, score y ≤ τ → nsqD (y - μ) ≤ ρ ^ 2)
    (hPrune : (rMem + ρ) ^ 2 < nsqD (x - c)) :
    ¬ (score x ≤ τ) := by
  intro hAcc
  have hRad : nsqD (x - μ) ≤ ρ ^ 2 := hOuter x hAcc
  have hTri : nsqD (x - c) ≤ (rMem + ρ) ^ 2 :=
    reverse_triangle_sq_lower x c μ hr hρ hMem hRad
  linarith

/-- **[CONSTRUCTIVE FIX 1B — Euclidean Metric Distance Form (`d(q, c_b) > R_b + ρ_b`)]**
Directly stated in terms of `distD`: if `d(μ, c) ≤ rMem`, `score y ≤ τ → d(y, μ) ≤ ρ`,
and `rMem + ρ < d(x, c)`, then `¬ (score x ≤ τ)`. -/
theorem certified_bucket_prune_sqrt_form {d : Nat}
    (x c μ : Fin d → ℝ) (rMem ρ τ : ℝ) (score : (Fin d → ℝ) → ℝ)
    (hr : 0 ≤ rMem) (hρ : 0 ≤ ρ)
    (hMem : distD μ c ≤ rMem)
    (hOuter : ∀ y : Fin d → ℝ, score y ≤ τ → distD y μ ≤ ρ)
    (hPrune : rMem + ρ < distD x c) :
    ¬ (score x ≤ τ) := by
  have hMemSq : nsqD (μ - c) ≤ rMem ^ 2 := by
    rw [← distD_sq μ c]
    exact pow_le_pow_left₀ (distD_nonneg μ c) hMem 2
  have hOuterSq : ∀ y : Fin d → ℝ, score y ≤ τ → nsqD (y - μ) ≤ ρ ^ 2 := by
    intro y hy
    rw [← distD_sq y μ]
    exact pow_le_pow_left₀ (distD_nonneg y μ) (hOuter y hy) 2
  have hPruneSq : (rMem + ρ) ^ 2 < nsqD (x - c) := by
    rw [← distD_sq x c]
    have hnn : 0 ≤ rMem + ρ := add_nonneg hr hρ
    nlinarith
  exact certified_bucket_prune_zero_fn x c μ rMem ρ τ score hr hρ hMemSq hOuterSq hPruneSq

/-- **[CONSTRUCTIVE FIX 1C — End-to-End `V6-M19` Full-Covariance Ellipsoid Bucket Pruning]**
Plugs `V6-M19`'s exact full-covariance outer radius `ρ = √(T·R² + τ·max(1, T))` directly into
bucket pruning: if `(rMem + √(outerRadSq T R2 τ))² < ‖x - c‖²`, then `¬ (dcFScore P R2 c_x q_x ≤ τ)`. -/
theorem certified_bucket_prune_ellipsoid {k d : Nat}
    (P : Fin k → Fin k → ℝ) (R2 T τ rMem : ℝ)
    (hT : 0 ≤ T) (hR2 : 0 ≤ R2) (hτ : 0 ≤ τ) (hr : 0 ≤ rMem)
    (hS : SpectralBound P T)
    (x c μ : Fin d → ℝ)
    (decompC : (Fin d → ℝ) → (Fin k → ℝ)) (decompQ : (Fin d → ℝ) → (Fin d → ℝ))
    (hPyth : ∀ y : Fin d → ℝ, nsqD (y - μ) = nsqD (decompC y) + nsqD (decompQ y))
    (hMem : nsqD (μ - c) ≤ rMem ^ 2)
    (hPrune : (rMem + Real.sqrt (outerRadSq T R2 τ)) ^ 2 < nsqD (x - c)) :
    ¬ (dcFScore P R2 (decompC x) (decompQ x) ≤ τ) := by
  let ρ : ℝ := Real.sqrt (outerRadSq T R2 τ)
  have hρ0 : 0 ≤ ρ := Real.sqrt_nonneg _
  have hρsq : ρ ^ 2 = outerRadSq T R2 τ :=
    Real.sq_sqrt (outerRadSq_nonneg hT hR2 hτ)
  refine certified_bucket_prune_zero_fn x c μ rMem ρ τ
    (fun y => dcFScore P R2 (decompC y) (decompQ y)) hr hρ0 hMem ?_ hPrune
  intro y hy
  rw [hρsq]
  exact compact_ellipsoid_outer_radius_bound P R2 T τ hT hS y μ (decompC y) (decompQ y) (hPyth y) hy

/-- **[CONSTRUCTIVE FIX 1D — Finite-Precision Outward-Rounding Guard (`V6-M20` Seam)]**
If numerical evaluation of `‖x - c‖²` produces `dHat` with upward error bounded by `eps ≥ 0`
(`dHat ≤ ‖x - c‖² + eps`), pruning only when `(rMem + ρ)² + eps < dHat` preserves **0 FN**. -/
theorem outward_padded_bucket_prune_zero_fn {d : Nat}
    (x c μ : Fin d → ℝ) (rMem ρ τ dHat eps : ℝ) (score : (Fin d → ℝ) → ℝ)
    (hr : 0 ≤ rMem) (hρ : 0 ≤ ρ)
    (hMem : nsqD (μ - c) ≤ rMem ^ 2)
    (hOuter : ∀ y : Fin d → ℝ, score y ≤ τ → nsqD (y - μ) ≤ ρ ^ 2)
    (hErr : dHat ≤ nsqD (x - c) + eps)
    (hPrunePad : (rMem + ρ) ^ 2 + eps < dHat) :
    ¬ (score x ≤ τ) := by
  have hExact : (rMem + ρ) ^ 2 < nsqD (x - c) := by linarith
  exact certified_bucket_prune_zero_fn x c μ rMem ρ τ score hr hρ hMem hOuter hExact

/-- **[SHARP CONVERSE (`Upper == Lower`) — Pruning Threshold Necessity]**
For ANY real `rMem`, `ρ` and ANY strictly tighter non-negative pruning threshold `0 ≤ M' < rMem + ρ`,
there exist a bucket centroid `c`, member center `μ` (`‖μ - c‖² = rMem²`), an outer-radius-`ρ`
score (`score y = ‖y - μ‖²`, `τ = ρ²`), and a query `x` that IS pruned by `M'` (`M'² < ‖x - c‖²`)
yet IS genuinely accepted (`score x ≤ τ`) — i.e., a **FALSE NEGATIVE**!
Thus `M = rMem + ρ` is the EXACT least zero-FN pruning threshold (`Upper == Lower`). -/
theorem bucket_prune_threshold_sharp {d : Nat} {rMem ρ M' : ℝ}
    (hM0 : 0 ≤ M') (hTight : M' < rMem + ρ) :
    ∃ (c μ x : Fin (d + 1) → ℝ) (score : (Fin (d + 1) → ℝ) → ℝ),
      nsqD (μ - c) ≤ rMem ^ 2 ∧
      (∀ y, score y ≤ ρ ^ 2 → nsqD (y - μ) ≤ ρ ^ 2) ∧
      M' ^ 2 < nsqD (x - c) ∧
      score x ≤ ρ ^ 2 := by
  obtain ⟨c, μ, x, hmc, hxm, hxc⟩ := triangle_envelope_tight (d := d) (rMem := rMem) (ρ := ρ)
  refine ⟨c, μ, x, fun y => nsqD (y - μ), le_of_eq hmc, fun _ hy => hy, ?_, le_of_eq hxm⟩
  rw [hxc]
  nlinarith

/-- **[PROVERBS 30 HONESTY WALL — Uncapped Radius Disables Pruning (Graceful Degradation)]**
If a bucket contains even one uncapped vacuum skill whose outer radius `ρ_bad` satisfies
`‖x - c‖² ≤ ρ_bad²`, then every sound bucket envelope `env ≥ rMem_bad + ρ_bad` satisfies
`‖x - c‖² ≤ env²`, so the bucket CANNOT be pruned for query `x`. Pruning speedups require
enrollment-time radius caps and separated centroids; without them, certified pruning degrades
gracefully to lossless linear scan (0 FN, `1×` speedup). -/
theorem uncapped_envelope_disables_pruning {d : Nat}
    (x c : Fin d → ℝ) (rMem_bad ρ_bad env : ℝ)
    (hr : 0 ≤ rMem_bad) (hρ : 0 ≤ ρ_bad)
    (hEnv : rMem_bad + ρ_bad ≤ env)
    (hVac : nsqD (x - c) ≤ ρ_bad ^ 2) :
    ¬ (env ^ 2 < nsqD (x - c)) := by
  have h1 : ρ_bad ≤ env := le_trans (le_add_of_nonneg_left hr) hEnv
  have h2 : ρ_bad ^ 2 ≤ env ^ 2 := pow_le_pow_left₀ hρ h1 2
  linarith

/-! ### Bucket Envelope Fold & Full-Scan Router Equivalence -/

/-- Exact stateless per-bucket certified envelope `max({0} ∪ {f(s) | s ∈ S})`, purely functional
on the surviving `Finset` of bucket members. -/
def bucketEnv {ι : Type*} (f : ι → ℝ) (S : Finset ι) : ℝ :=
  S.fold max 0 f

theorem bucketEnv_nonneg {ι : Type*} [DecidableEq ι] (f : ι → ℝ) (S : Finset ι) :
    0 ≤ bucketEnv f S := by
  unfold bucketEnv
  refine Finset.induction_on S ?_ ?_
  · simp
  · intro a s ha ih
    rw [Finset.fold_insert ha]
    exact le_trans ih (le_max_right _ _)

theorem le_bucketEnv {ι : Type*} [DecidableEq ι] (f : ι → ℝ) (S : Finset ι) {a : ι} (ha : a ∈ S) :
    f a ≤ bucketEnv f S := by
  unfold bucketEnv
  induction S using Finset.induction_on with
  | empty => exact absurd ha (Finset.notMem_empty a)
  | @insert b s hb ih =>
    rw [Finset.fold_insert hb]
    rcases Finset.mem_insert.mp ha with rfl | has
    · exact le_max_left _ _
    · exact le_trans (ih has) (le_max_right _ _)

theorem bucketEnv_le {ι : Type*} [DecidableEq ι] (f : ι → ℝ) (S : Finset ι) {M : ℝ}
    (h0 : 0 ≤ M) (hAll : ∀ a ∈ S, f a ≤ M) :
    bucketEnv f S ≤ M := by
  unfold bucketEnv
  induction S using Finset.induction_on with
  | empty => simpa using h0
  | @insert b s hb ih =>
    rw [Finset.fold_insert hb]
    exact max_le (hAll b (Finset.mem_insert_self b s))
      (ih fun a ha => hAll a (Finset.mem_insert_of_mem ha))

/-- Stateless frozen-codebook bucket membership: pure filter on surviving skill set `live`. -/
def bucketMembers {ι : Type*} {B : Nat} [DecidableEq ι]
    (assign : ι → Fin B) (live : Finset ι) (b : Fin B) : Finset ι :=
  live.filter (fun s => assign s = b)

/-- Surviving buckets not pruned by certified outer-radius inequality `‖x - c_b‖² ≤ env(b)²`. -/
def survivingBuckets {B d : Nat} (centroids : Fin B → (Fin d → ℝ))
    (env : Fin B → ℝ) (x : Fin d → ℝ) : Finset (Fin B) :=
  Finset.univ.filter (fun b => nsqD (x - centroids b) ≤ (env b) ^ 2)

/-- Candidate skills evaluated after certified bucket pruning. -/
def prunedCandidates {ι : Type*} {B d : Nat} [DecidableEq ι]
    (centroids : Fin B → (Fin d → ℝ)) (assign : ι → Fin B)
    (env : Fin B → ℝ) (live : Finset ι) (x : Fin d → ℝ) : Finset ι :=
  (survivingBuckets centroids env x).biUnion (bucketMembers assign live)

/-- Accepted skills from the certified pruned scan. -/
def prunedAccepted {ι : Type*} {B d : Nat} [DecidableEq ι]
    (centroids : Fin B → (Fin d → ℝ)) (assign : ι → Fin B)
    (env : Fin B → ℝ) (accepts : ι → (Fin d → ℝ) → Bool)
    (live : Finset ι) (x : Fin d → ℝ) : Finset ι :=
  (prunedCandidates centroids assign env live x).filter (fun s => accepts s x = true)

/-- Accepted skills from the brute-force `O(K)` full scan over all surviving skills. -/
def fullAccepted {ι : Type*} {d : Nat} [DecidableEq ι]
    (accepts : ι → (Fin d → ℝ) → Bool) (live : Finset ι) (x : Fin d → ℝ) : Finset ι :=
  live.filter (fun s => accepts s x = true)

/-- **[CONSTRUCTIVE FIX 2A — Exact Set Equality: Pruned Scan == Full `O(K)` Scan]**
If every live skill `s` in bucket `b = assign s` satisfies `‖μ(s) - c_b‖² ≤ rMem(s)²`,
outer-radius soundness (`accepts s x = true → ‖x - μ(s)‖² ≤ ρ(s)²`), and `rMem(s) + ρ(s) ≤ env(b)`,
then certified bucket pruning yields the **EXACT SAME ACCEPTED SET** as a full `O(K)` scan
(**0 false negatives AND 0 false positives**). -/
theorem pruned_accepted_eq_full_scan {ι : Type*} {B d : Nat} [DecidableEq ι]
    (centroids : Fin B → (Fin d → ℝ)) (assign : ι → Fin B)
    (μ : ι → (Fin d → ℝ)) (rMem ρ : ι → ℝ) (env : Fin B → ℝ)
    (accepts : ι → (Fin d → ℝ) → Bool) (live : Finset ι) (x : Fin d → ℝ)
    (hr : ∀ s ∈ live, 0 ≤ rMem s)
    (hρ : ∀ s ∈ live, 0 ≤ ρ s)
    (hMem : ∀ s ∈ live, nsqD (μ s - centroids (assign s)) ≤ (rMem s) ^ 2)
    (hOuter : ∀ s ∈ live, accepts s x = true → nsqD (x - μ s) ≤ (ρ s) ^ 2)
    (hEnv : ∀ s ∈ live, rMem s + ρ s ≤ env (assign s)) :
    prunedAccepted centroids assign env accepts live x = fullAccepted accepts live x := by
  ext s
  simp only [prunedAccepted, prunedCandidates, fullAccepted, survivingBuckets, bucketMembers,
    Finset.mem_filter, Finset.mem_biUnion, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨⟨b, _, hsLive, _⟩, hAcc⟩
    exact ⟨hsLive, hAcc⟩
  · rintro ⟨hsLive, hAcc⟩
    refine ⟨⟨assign s, ?_, hsLive, rfl⟩, hAcc⟩
    have hTri : nsqD (x - centroids (assign s)) ≤ (rMem s + ρ s) ^ 2 :=
      reverse_triangle_sq_lower x (centroids (assign s)) (μ s)
        (hr s hsLive) (hρ s hsLive) (hMem s hsLive) (hOuter s hsLive hAcc)
    have hnn : 0 ≤ rMem s + ρ s := add_nonneg (hr s hsLive) (hρ s hsLive)
    have hle : rMem s + ρ s ≤ env (assign s) := hEnv s hsLive
    have hsq : (rMem s + ρ s) ^ 2 ≤ (env (assign s)) ^ 2 := by nlinarith
    exact le_trans hTri hsq

/-- **[CONSTRUCTIVE FIX 2B — Exact Winner Equality vs Full `O(K)` Scan]**
For ANY deterministic selection rule `select : Finset ι → Option ι` (e.g., minimum score with
canonical sorted skill-ID tie-breaking), certified outer-radius bucket pruning produces the
**EXACT SAME WINNER** as brute-force `O(K)` routing! -/
theorem pruned_winner_eq_full_scan {ι : Type*} {B d : Nat} [DecidableEq ι]
    (centroids : Fin B → (Fin d → ℝ)) (assign : ι → Fin B)
    (μ : ι → (Fin d → ℝ)) (rMem ρ : ι → ℝ) (env : Fin B → ℝ)
    (accepts : ι → (Fin d → ℝ) → Bool) (select : Finset ι → Option ι)
    (live : Finset ι) (x : Fin d → ℝ)
    (hr : ∀ s ∈ live, 0 ≤ rMem s)
    (hρ : ∀ s ∈ live, 0 ≤ ρ s)
    (hMem : ∀ s ∈ live, nsqD (μ s - centroids (assign s)) ≤ (rMem s) ^ 2)
    (hOuter : ∀ s ∈ live, accepts s x = true → nsqD (x - μ s) ≤ (ρ s) ^ 2)
    (hEnv : ∀ s ∈ live, rMem s + ρ s ≤ env (assign s)) :
    select (prunedAccepted centroids assign env accepts live x) =
      select (fullAccepted accepts live x) :=
  congrArg select
    (pruned_accepted_eq_full_scan centroids assign μ rMem ρ env accepts live x hr hρ hMem hOuter hEnv)

/-- Priority selector enforcing unconditional `SAFETY` dominance: if any accepted skill is
flagged `isSafety`, select strictly among accepted safety skills; otherwise among all accepted. -/
def selectWithSafety {ι : Type*} [DecidableEq ι]
    (isSafety : ι → Bool) (select : Finset ι → Option ι) (accepted : Finset ι) : Option ι :=
  let safetySet := accepted.filter (fun s => isSafety s = true)
  if safetySet.Nonempty then select safetySet else select accepted

/-- **[CONSTRUCTIVE FIX 2C — Unconditional `SAFETY` Dominance Under Bucket Pruning]**
Any accepted `SAFETY` skill is guaranteed to survive bucket pruning (`sSafe ∈ prunedAccepted`),
and the `SAFETY`-first router returns the exact same `SAFETY`-dominant verdict as full `O(K)` scan. -/
theorem safety_dominance_preserved_under_pruning {ι : Type*} {B d : Nat} [DecidableEq ι]
    (centroids : Fin B → (Fin d → ℝ)) (assign : ι → Fin B)
    (μ : ι → (Fin d → ℝ)) (rMem ρ : ι → ℝ) (env : Fin B → ℝ)
    (accepts : ι → (Fin d → ℝ) → Bool) (isSafety : ι → Bool) (select : Finset ι → Option ι)
    (live : Finset ι) (x : Fin d → ℝ) (sSafe : ι)
    (hr : ∀ s ∈ live, 0 ≤ rMem s)
    (hρ : ∀ s ∈ live, 0 ≤ ρ s)
    (hMem : ∀ s ∈ live, nsqD (μ s - centroids (assign s)) ≤ (rMem s) ^ 2)
    (hOuter : ∀ s ∈ live, accepts s x = true → nsqD (x - μ s) ≤ (ρ s) ^ 2)
    (hEnv : ∀ s ∈ live, rMem s + ρ s ≤ env (assign s))
    (hsLive : sSafe ∈ live) (hsAcc : accepts sSafe x = true) (hsFlag : isSafety sSafe = true) :
    sSafe ∈ prunedAccepted centroids assign env accepts live x ∧
    selectWithSafety isSafety select (prunedAccepted centroids assign env accepts live x) =
      select ((fullAccepted accepts live x).filter (fun s => isSafety s = true)) := by
  have heq := pruned_accepted_eq_full_scan centroids assign μ rMem ρ env accepts live x
    hr hρ hMem hOuter hEnv
  have hmemFull : sSafe ∈ fullAccepted accepts live x := by
    simp [fullAccepted, hsLive, hsAcc]
  have hmemPruned : sSafe ∈ prunedAccepted centroids assign env accepts live x := by
    rwa [heq]
  have hne : ((fullAccepted accepts live x).filter (fun s => isSafety s = true)).Nonempty :=
    ⟨sSafe, Finset.mem_filter.mpr ⟨hmemFull, hsFlag⟩⟩
  refine ⟨hmemPruned, ?_⟩
  rw [heq]
  simp [selectWithSafety, hne]

end CertifiedBucketPruning

/-! ## Part IV: Exact `Hot == Cold` (`DelSHA == 0`), `k!` Invariance & Sticky `C*` -/

section HotEqColdAndPerm

/-- Canonical surviving skill set given an enrollment log and sticky `C*` tombstone set. -/
def survivingSet {ι : Type*} [DecidableEq ι] (log : List ι) (tombs : Finset ι) : Finset ι :=
  log.toFinset \ tombs

/-- Complete stateless frozen-codebook bucket index (mapping each bucket ID to its surviving set). -/
def buildBucketIndex {ι : Type*} {B : Nat} [DecidableEq ι]
    (assign : ι → Fin B) (live : Finset ι) : Fin B → Finset ι :=
  bucketMembers assign live

/-- Hot-excise a single skill ID from a live bucket index. -/
def hotExciseOne {ι : Type*} {B : Nat} [DecidableEq ι]
    (idx : Fin B → Finset ι) (sid : ι) : Fin B → Finset ι :=
  fun b => (idx b).erase sid

/-- Hot-excise a finite batch of skill IDs `excised` from a live bucket index. -/
def hotExciseBatch {ι : Type*} {B : Nat} [DecidableEq ι]
    (idx : Fin B → Finset ι) (excised : Finset ι) : Fin B → Finset ι :=
  fun b => idx b \ excised

/-- Exact recomputed bucket envelope for bucket `b` in a bucket index. -/
def indexEnvelope {ι : Type*} {B : Nat}
    (radiusFn : ι → ℝ) (idx : Fin B → Finset ι) (b : Fin B) : ℝ :=
  bucketEnv radiusFn (idx b)

/-- **[CONSTRUCTIVE FIX 3A — Single-Step `Hot == Cold`]**
Hot-excising `sid` from every bucket equals a cold rebuild after adding `sid` to sticky `C*`. -/
theorem hot_excise_eq_cold_bucket_index {ι : Type*} {B : Nat} [DecidableEq ι]
    (assign : ι → Fin B) (log : List ι) (tombs : Finset ι) (sid : ι) :
    hotExciseOne (buildBucketIndex assign (survivingSet log tombs)) sid =
      buildBucketIndex assign (survivingSet log (insert sid tombs)) := by
  funext b
  ext s
  simp only [hotExciseOne, buildBucketIndex, bucketMembers, survivingSet,
    Finset.mem_erase, Finset.mem_filter, Finset.mem_sdiff, Finset.mem_insert, not_or]
  tauto

/-- **[CONSTRUCTIVE FIX 3B — Exact `k!` Enrollment-Order Permutation Invariance]**
Any permutation of the enrollment log yields the IDENTICAL bucket index on every bucket. -/
theorem bucket_index_perm_invariant {ι : Type*} {B : Nat} [DecidableEq ι]
    (assign : ι → Fin B) {log1 log2 : List ι} (hperm : log1.Perm log2) (tombs : Finset ι) :
    buildBucketIndex assign (survivingSet log1 tombs) =
      buildBucketIndex assign (survivingSet log2 tombs) := by
  funext b
  ext s
  simp only [buildBucketIndex, bucketMembers, survivingSet, Finset.mem_filter,
    Finset.mem_sdiff, List.mem_toFinset, hperm.mem_iff]

/-- **[CONSTRUCTIVE FIX 3C — Exact `Hot == Cold` (`DelSHA == 0`) & `k!` Invariance]**
Hot-excising ANY finite set `excised` from an index built in enrollment order `log1` yields:
1. The **EXACT SAME** per-bucket surviving skill sets as a cold rebuild from ANY permutation
   `log2` of `log1` with tombstones `tombs ∪ excised` (`DelSHA == 0` on membership);
2. The **EXACT SAME** recomputed per-bucket certified outer-radius envelopes (`DelSHA == 0`
   on routing metadata);
3. Soundness of the recomputed envelope for every surviving skill in every bucket! -/
theorem bucket_index_hot_eq_cold_perm {ι : Type*} {B : Nat} [DecidableEq ι]
    (assign : ι → Fin B) (radiusFn : ι → ℝ)
    {log1 log2 : List ι} (hperm : log1.Perm log2)
    (tombs excised : Finset ι) :
    let idxHot := hotExciseBatch (buildBucketIndex assign (survivingSet log1 tombs)) excised
    let idxCold := buildBucketIndex assign (survivingSet log2 (tombs ∪ excised))
    idxHot = idxCold ∧
    (∀ b : Fin B, indexEnvelope radiusFn idxHot b = indexEnvelope radiusFn idxCold b) ∧
    (∀ b : Fin B, ∀ s ∈ idxHot b, radiusFn s ≤ indexEnvelope radiusFn idxHot b) := by
  intro idxHot idxCold
  have hIdx : idxHot = idxCold := by
    funext b
    ext s
    simp only [idxHot, idxCold, hotExciseBatch, buildBucketIndex, bucketMembers, survivingSet,
      Finset.mem_sdiff, Finset.mem_filter, Finset.mem_union, List.mem_toFinset,
      hperm.mem_iff, not_or]
    tauto
  refine ⟨hIdx, fun b => congrArg (fun idx => indexEnvelope radiusFn idx b) hIdx, ?_⟩
  intro b s hs
  exact le_bucketEnv radiusFn (idxHot b) hs

/-- **[CONSTRUCTIVE FIX 3D — Sticky `C*` Anti-Resurrection]**
Once `sid ∈ tombs`, re-enrolling `sid` (`sid :: log`) can NEVER resurrect `sid` in ANY bucket
of the certified bucket index. -/
theorem sticky_tombstone_blocks_resurrection {ι : Type*} {B : Nat} [DecidableEq ι]
    (assign : ι → Fin B) (log : List ι) (tombs : Finset ι) (sid : ι)
    (hTomb : sid ∈ tombs) (b : Fin B) :
    sid ∉ buildBucketIndex assign (survivingSet (sid :: log) tombs) b := by
  simp [buildBucketIndex, bucketMembers, survivingSet, hTomb]

end HotEqColdAndPerm

/-! ## Part V: Concrete Nontrivial Realizability Witnesses (≥ 2 per Main Constructive Fix) -/

section Witnesses

/-- Non-diagonal full-covariance tangent precision (`V6-M19`): eigenvalues `1` and `1/9`, so `T = 9`. -/
def PfullFn : Fin 2 → Fin 2 → ℝ :=
  fun i j => if i = j then 5 / 9 else 4 / 9

theorem PfullFn_quad (c : Fin 2 → ℝ) :
    quadForm PfullFn c = (5 * c 0 ^ 2 + 8 * c 0 * c 1 + 5 * c 1 ^ 2) / 9 := by
  simp [quadForm, PfullFn, Fin.sum_univ_two]
  ring

theorem PfullFn_spectral : SpectralBound PfullFn 9 := by
  intro c
  rw [PfullFn_quad]
  simp only [nsqD, Fin.sum_univ_two]
  nlinarith [sq_nonneg (c 0 + c 1)]

/-- **[WITNESS 1A — Fix 1 (`certified_bucket_prune_ellipsoid` / `certified_bucket_prune_zero_fn`)]**
Anisotropic 1D-tangent ellipsoid in `ℝ²` (`P = [[1/4]]`, `T = 4`, `R² = 1/4`, `τ = 3/4`
giving exact `outerRadSq = 4`, `ρ = 2`) in bucket `c = (0, 0)` with center `μ = (1, 0)` (`rMem = 1`,
`(rMem + ρ)² = 9`): distant query `x = (4, 0)` (`‖x - c‖² = 16 > 9`) is losslessly pruned! -/
theorem witness_certified_prune_1 :
    let P : Fin 1 → Fin 1 → ℝ := fun _ _ => 1 / 4
    let c : Fin 2 → ℝ := ![0, 0]
    let μ : Fin 2 → ℝ := ![1, 0]
    let x : Fin 2 → ℝ := ![4, 0]
    let decompC : (Fin 2 → ℝ) → (Fin 1 → ℝ) := fun y => ![y 0 - μ 0]
    let decompQ : (Fin 2 → ℝ) → (Fin 2 → ℝ) := fun y => ![0, y 1 - μ 1]
    outerRadSq 4 (1 / 4) (3 / 4) = 4 ∧
    (1 + Real.sqrt (outerRadSq 4 (1 / 4) (3 / 4))) ^ 2 < nsqD (x - c) ∧
    ¬ (dcFScore P (1 / 4) (decompC x) (decompQ x) ≤ 3 / 4) := by
  intro P c μ x decompC decompQ
  have hOut : outerRadSq 4 (1 / 4) (3 / 4) = 4 := by
    unfold outerRadSq
    rw [max_eq_right (by norm_num : (1 : ℝ) ≤ 4)]
    norm_num
  have hSqrt : Real.sqrt (outerRadSq 4 (1 / 4) (3 / 4)) = 2 := by
    rw [hOut]
    have h4 : (4 : ℝ) = 2 ^ 2 := by norm_num
    rw [h4, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 2)]
  have hPrune : (1 + Real.sqrt (outerRadSq 4 (1 / 4) (3 / 4))) ^ 2 < nsqD (x - c) := by
    rw [hSqrt]
    simp [nsqD, Fin.sum_univ_two, x, c]
    norm_num
  have hSpec : SpectralBound P 4 := by
    intro v
    simp only [nsqD, quadForm, P, Fin.sum_univ_one]
    linarith
  have hPyth : ∀ y : Fin 2 → ℝ, nsqD (y - μ) = nsqD (decompC y) + nsqD (decompQ y) := by
    intro y
    simp [nsqD, Fin.sum_univ_two, decompC, decompQ]
  have hMem : nsqD (μ - c) ≤ 1 ^ 2 := by
    simp [nsqD, Fin.sum_univ_two, μ, c]
  exact ⟨hOut, hPrune, certified_bucket_prune_ellipsoid P (1 / 4) 4 (3 / 4) 1
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hSpec x c μ decompC decompQ hPyth hMem hPrune⟩

/-- **[WITNESS 1B — Fix 1 (Non-Diagonal Full-Covariance `PfullFn`, 3-4-5 Off-Axis Bucket)]**
Non-diagonal full-covariance ellipsoid `PfullFn` (`T = 9`, `R² = 1/9`, `τ = 1/3`, exact
`outerRadSq = 4`, `ρ = 2`) in off-axis bucket `c = (1, 1)` with `μ = (4, 5)` (`‖μ - c‖ = 5`,
`(5 + 2)² = 49`): query `x = (-7, -5)` (`‖x - c‖² = 100 > 49`) is losslessly pruned, including
under outward finite-precision rounding pad `eps = 1`! -/
theorem witness_certified_prune_2 :
    let c : Fin 2 → ℝ := ![1, 1]
    let μ : Fin 2 → ℝ := ![4, 5]
    let x : Fin 2 → ℝ := ![-7, -5]
    let decompC : (Fin 2 → ℝ) → (Fin 2 → ℝ) := fun y => y - μ
    let decompQ : (Fin 2 → ℝ) → (Fin 2 → ℝ) := fun _ => ![0, 0]
    outerRadSq 9 (1 / 9) (1 / 3) = 4 ∧
    (5 + Real.sqrt (outerRadSq 9 (1 / 9) (1 / 3))) ^ 2 + 1 < nsqD (x - c) ∧
    ¬ (dcFScore PfullFn (1 / 9) (decompC x) (decompQ x) ≤ 1 / 3) := by
  intro c μ x decompC decompQ
  have hOut : outerRadSq 9 (1 / 9) (1 / 3) = 4 := by
    unfold outerRadSq
    rw [max_eq_right (by norm_num : (1 : ℝ) ≤ 9)]
    norm_num
  have hSqrt : Real.sqrt (outerRadSq 9 (1 / 9) (1 / 3)) = 2 := by
    rw [hOut]
    have h4 : (4 : ℝ) = 2 ^ 2 := by norm_num
    rw [h4, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 2)]
  have hPrunePad : (5 + Real.sqrt (outerRadSq 9 (1 / 9) (1 / 3))) ^ 2 + 1 < nsqD (x - c) := by
    rw [hSqrt]
    simp [nsqD, Fin.sum_univ_two, x, c]
    norm_num
  have hPrune : (5 + Real.sqrt (outerRadSq 9 (1 / 9) (1 / 3))) ^ 2 < nsqD (x - c) := by
    linarith
  have hPyth : ∀ y : Fin 2 → ℝ, nsqD (y - μ) = nsqD (decompC y) + nsqD (decompQ y) := by
    intro y
    simp [nsqD, Fin.sum_univ_two, decompC, decompQ]
  have hMem : nsqD (μ - c) ≤ 5 ^ 2 := by
    simp [nsqD, Fin.sum_univ_two, μ, c]
    norm_num
  exact ⟨hOut, hPrunePad, certified_bucket_prune_ellipsoid PfullFn (1 / 9) 9 (1 / 3) 5
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    PfullFn_spectral x c μ decompC decompQ hPyth hMem hPrune⟩

/-- **[WITNESS 2A — Fix 2 (`pruned_accepted_eq_full_scan` & `pruned_winner_eq_full_scan`)]**
2 frozen buckets (`c_0 = (0, 0)`, `c_1 = (20, 0)`), 2 skills (`0` at `(1, 0)` in bucket `0`,
`1` at `(19, 0)` in bucket `1`, both with `rMem = 1`, `ρ = 2`, `env = 3`): for query `x = (19, 0)`,
bucket `0` is strictly pruned (`361 > 9`), bucket `1` survives (`1 ≤ 9`), and pruned routing
recovers the EXACT accepted set `{1}` and exact winner `some 1` matching full `O(K)` scan! -/
theorem witness_pruned_router_exact_1 :
    let centroids : Fin 2 → (Fin 2 → ℝ) := ![![0, 0], ![20, 0]]
    let assign : Nat → Fin 2 := fun s => if s = 0 then 0 else 1
    let μ : Nat → (Fin 2 → ℝ) := fun s => if s = 0 then ![1, 0] else ![19, 0]
    let env : Fin 2 → ℝ := fun _ => 3
    let accepts : Nat → (Fin 2 → ℝ) → Bool := fun s y => decide (nsqD (y - μ s) ≤ 4)
    let x : Fin 2 → ℝ := ![19, 0]
    let live : Finset Nat := {0, 1}
    survivingBuckets centroids env x = {1} ∧
    prunedAccepted centroids assign env accepts live x = fullAccepted accepts live x ∧
    prunedAccepted centroids assign env accepts live x = {1} := by
  intro centroids assign μ env accepts x live
  let rMem : Nat → ℝ := fun _ => 1
  let ρ : Nat → ℝ := fun _ => 2
  have hSurv : survivingBuckets centroids env x = {1} := by
    ext b
    fin_cases b
    · simp only [survivingBuckets, Finset.mem_filter, Finset.mem_univ, true_and,
        Finset.mem_singleton]
      have hgt : ¬ (nsqD (x - centroids 0) ≤ (env 0) ^ 2) := by
        simp [nsqD, Fin.sum_univ_two, x, centroids, env]; norm_num
      simp [hgt]
    · simp only [survivingBuckets, Finset.mem_filter, Finset.mem_univ, true_and,
        Finset.mem_singleton]
      have hle : nsqD (x - centroids 1) ≤ (env 1) ^ 2 := by
        simp [nsqD, Fin.sum_univ_two, x, centroids, env]; norm_num
      simp [hle]
  have hEq : prunedAccepted centroids assign env accepts live x = fullAccepted accepts live x := by
    refine pruned_accepted_eq_full_scan centroids assign μ rMem ρ env accepts live x
      (fun _ _ => by norm_num [rMem])
      (fun _ _ => by norm_num [ρ])
      ?_ ?_ (fun _ _ => by norm_num [rMem, ρ, env])
    · intro s hs
      rcases Finset.mem_insert.mp hs with rfl | hs'
      · simp [nsqD, Fin.sum_univ_two, μ, centroids, assign, rMem]
      · rcases Finset.mem_singleton.mp hs' with rfl
        simp [nsqD, Fin.sum_univ_two, μ, centroids, assign, rMem]; norm_num
    · intro s _ hAcc
      have hdec : nsqD (x - μ s) ≤ 4 := of_decide_eq_true hAcc
      dsimp only [ρ]
      linarith
  have hFull : fullAccepted accepts live x = {1} := by
    ext s
    simp only [fullAccepted, live, Finset.mem_filter, Finset.mem_insert, Finset.mem_singleton]
    constructor
    · rintro ⟨rfl | rfl, hAcc⟩
      · have h0 := of_decide_eq_true hAcc
        simp [nsqD, Fin.sum_univ_two, x, μ] at h0
        norm_num at h0
      · rfl
    · rintro rfl
      refine ⟨Or.inr rfl, ?_⟩
      simp only [accepts, decide_eq_true_eq, nsqD, Fin.sum_univ_two, x, μ]
      norm_num
  exact ⟨hSurv, hEq, hEq.trans hFull⟩

/-- **[WITNESS 2B — Fix 2 (`safety_dominance_preserved_under_pruning`)]**
Two buckets (`c_0 = (0, 0)`, `c_1 = (2, 0)`): skill `0` is a `SAFETY` skill (`μ_0 = (0, 0)`,
`rMem = 0`, `ρ = 2`) and skill `1` is an ordinary skill (`μ_1 = (2, 0)`, `rMem = 0`, `ρ = 2`).
At query `x = (1, 0)` both are accepted, bucket pruning NEVER drops `SAFETY` skill `0`, and
`selectWithSafety` unconditionally selects `some 0`! -/
theorem witness_pruned_router_safety_2 :
    let centroids : Fin 2 → (Fin 2 → ℝ) := ![![0, 0], ![2, 0]]
    let assign : Nat → Fin 2 := fun s => if s = 0 then 0 else 1
    let μ : Nat → (Fin 2 → ℝ) := fun s => if s = 0 then ![0, 0] else ![2, 0]
    let env : Fin 2 → ℝ := fun _ => 2
    let accepts : Nat → (Fin 2 → ℝ) → Bool := fun s y => decide (nsqD (y - μ s) ≤ 4)
    let isSafety : Nat → Bool := fun s => decide (s = 0)
    let selectMin : Finset Nat → Option Nat := fun S => if 0 ∈ S then some 0 else if 1 ∈ S then some 1 else none
    let x : Fin 2 → ℝ := ![1, 0]
    let live : Finset Nat := {0, 1}
    0 ∈ prunedAccepted centroids assign env accepts live x ∧
    selectWithSafety isSafety selectMin (prunedAccepted centroids assign env accepts live x) = some 0 := by
  intro centroids assign μ env accepts isSafety selectMin x live
  let rMem : Nat → ℝ := fun _ => 0
  let ρ : Nat → ℝ := fun _ => 2
  have hAcc0 : accepts 0 x = true := by
    simp only [accepts, decide_eq_true_eq, nsqD, Fin.sum_univ_two, x, μ]
    norm_num
  have hSafe := safety_dominance_preserved_under_pruning centroids assign μ rMem ρ env
    accepts isSafety selectMin live x 0
    (fun _ _ => by norm_num [rMem])
    (fun _ _ => by norm_num [ρ])
    (by
      intro s hs
      rcases Finset.mem_insert.mp hs with rfl | hs'
      · simp [nsqD, μ, centroids, assign, rMem]
      · rcases Finset.mem_singleton.mp hs' with rfl
        simp [nsqD, μ, centroids, assign, rMem])
    (fun s _ hAcc => by
      have hdec : nsqD (x - μ s) ≤ 4 := of_decide_eq_true hAcc
      dsimp only [ρ]
      linarith)
    (fun _ _ => by norm_num [rMem, ρ, env])
    (by simp [live]) hAcc0 (by decide)
  refine ⟨hSafe.1, ?_⟩
  rw [hSafe.2]
  have h0in : 0 ∈ (fullAccepted accepts live x).filter (fun s => isSafety s = true) := by
    simp [fullAccepted, live, hAcc0, isSafety]
  simp [selectMin, h0in]

/-- **[WITNESS 3A — Fix 3 (`bucket_index_hot_eq_cold_perm`)]**
4-skill bank `[10, 20, 30, 40]` assigned to 2 buckets (`s % 2` via `s / 10 % 2`), permuted to
`[40, 20, 10, 30]`, with `{20, 40}` hot-excised: hot bucket sets AND recomputed bucket envelopes
equal the cold rebuild identically (`DelSHA == 0`)! -/
theorem witness_hot_eq_cold_perm_1 :
    let assign : Nat → Fin 2 := fun s => if (s / 10) % 2 = 0 then 0 else 1
    let radFn : Nat → ℝ := fun s => (s : ℝ) / 10
    let log1 : List Nat := [10, 20, 30, 40]
    let log2 : List Nat := [40, 20, 10, 30]
    let excised : Finset Nat := {20, 40}
    let idxHot := hotExciseBatch (buildBucketIndex assign (survivingSet log1 ∅)) excised
    let idxCold := buildBucketIndex assign (survivingSet log2 (∅ ∪ excised))
    idxHot = idxCold ∧
    indexEnvelope radFn idxHot 0 = 0 ∧
    indexEnvelope radFn idxHot 1 = 3 := by
  intro assign radFn log1 log2 excised idxHot idxCold
  have hPerm : log1.Perm log2 :=
    (List.Perm.cons 10 (List.Perm.cons 20 (List.Perm.swap 40 30 []))).trans <|
    (List.Perm.cons 10 (List.Perm.swap 40 20 [30])).trans <|
    (List.Perm.swap 40 10 [20, 30]).trans <|
    (List.Perm.cons 40 (List.Perm.swap 20 10 [30]))
  have hMain := bucket_index_hot_eq_cold_perm assign radFn hPerm ∅ excised
  have hB0 : idxHot 0 = ∅ := by decide
  have hB1 : idxHot 1 = {10, 30} := by decide
  refine ⟨hMain.1, ?_, ?_⟩
  · simp [indexEnvelope, bucketEnv, hB0]
  · rw [indexEnvelope, hB1]
    apply le_antisymm
    · refine bucketEnv_le radFn {10, 30} (by norm_num) ?_
      intro a ha
      rcases Finset.mem_insert.mp ha with rfl | ha'
      · norm_num [radFn]
      · rcases Finset.mem_singleton.mp ha' with rfl
        norm_num [radFn]
    · have h30 := le_bucketEnv radFn {10, 30} (a := 30) (by simp)
      norm_num [radFn] at h30
      exact h30

/-- **[WITNESS 3B — Fix 3 (`sticky_tombstone_blocks_resurrection` & Envelope Shrink)]**
Excising high-radius skill `20` (radius `5`) from bucket `0` leaves only surviving skill `10`
(radius `2`), shrinks the certified envelope cleanly from `5` back to `2` (`DelSHA == 0`), and
blocks attempted re-enrollment `[20, 10]` via sticky `C*` tombstone `{20}`! -/
theorem witness_hot_eq_cold_sticky_2 :
    let assign : Nat → Fin 2 := fun _ => 0
    let radFn : Nat → ℝ := fun s => if s = 20 then 5 else 2
    let idxPre := buildBucketIndex assign (survivingSet [10, 20] ∅)
    let idxHot := hotExciseOne idxPre 20
    let idxReenroll := buildBucketIndex assign (survivingSet [20, 10] {20})
    idxHot = idxReenroll ∧
    20 ∉ idxReenroll 0 ∧
    indexEnvelope radFn idxPre 0 = 5 ∧
    indexEnvelope radFn idxHot 0 = 2 := by
  intro assign radFn idxPre idxHot idxReenroll
  have hNoRes : 20 ∉ idxReenroll 0 :=
    sticky_tombstone_blocks_resurrection assign [10] {20} 20 (by simp) 0
  have hEq : idxHot = idxReenroll := by
    funext b
    fin_cases b <;> decide
  have hPre0 : idxPre 0 = {10, 20} := by decide
  have hHot0 : idxHot 0 = {10} := by decide
  refine ⟨hEq, hNoRes, ?_, ?_⟩
  · rw [indexEnvelope, hPre0]
    apply le_antisymm
    · refine bucketEnv_le radFn {10, 20} (by norm_num) ?_
      intro a ha
      rcases Finset.mem_insert.mp ha with rfl | ha'
      · norm_num [radFn]
      · rcases Finset.mem_singleton.mp ha' with rfl
        norm_num [radFn]
    · have h20 := le_bucketEnv radFn {10, 20} (a := 20) (by simp)
      norm_num [radFn] at h20
      exact h20
  · rw [indexEnvelope, hHot0]
    apply le_antisymm
    · refine bucketEnv_le radFn {10} (by norm_num) ?_
      intro a ha
      rcases Finset.mem_singleton.mp ha with rfl
      norm_num [radFn]
    · have h10 := le_bucketEnv radFn {10} (a := 10) (by simp)
      norm_num [radFn] at h10
      exact h10

end Witnesses

end V9M36

end

/-! ## Axiom Audit (Standard Lean 4 Kernel Axioms Only) -/
#print axioms V9M36.cauchy_schwarz_sq
#print axioms V9M36.triangle_sq_upper
#print axioms V9M36.reverse_triangle_sq_lower
#print axioms V9M36.triangle_envelope_tight
#print axioms V9M36.compact_ellipsoid_outer_radius_bound
#print axioms V9M36.euclidean_nn_misses_ellipsoid_winner
#print axioms V9M36.euclidean_topk_miss_wall
#print axioms V9M36.hnsw_order_breaks_kfact
#print axioms V9M36.hnsw_graph_breaks_hot_eq_cold
#print axioms V9M36.certified_bucket_prune_zero_fn
#print axioms V9M36.certified_bucket_prune_sqrt_form
#print axioms V9M36.certified_bucket_prune_ellipsoid
#print axioms V9M36.outward_padded_bucket_prune_zero_fn
#print axioms V9M36.bucket_prune_threshold_sharp
#print axioms V9M36.uncapped_envelope_disables_pruning
#print axioms V9M36.pruned_accepted_eq_full_scan
#print axioms V9M36.pruned_winner_eq_full_scan
#print axioms V9M36.safety_dominance_preserved_under_pruning
#print axioms V9M36.hot_excise_eq_cold_bucket_index
#print axioms V9M36.bucket_index_perm_invariant
#print axioms V9M36.bucket_index_hot_eq_cold_perm
#print axioms V9M36.sticky_tombstone_blocks_resurrection
#print axioms V9M36.witness_certified_prune_1
#print axioms V9M36.witness_certified_prune_2
#print axioms V9M36.witness_pruned_router_exact_1
#print axioms V9M36.witness_pruned_router_safety_2
#print axioms V9M36.witness_hot_eq_cold_perm_1
#print axioms V9M36.witness_hot_eq_cold_sticky_2
