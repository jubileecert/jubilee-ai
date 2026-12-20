import Init

/-!
# V9-M13 · Parametric frontier silicon wire-width minimax (Domain F3)

Stage-2 miner V9-M13 (Claude). Pure `Init`, Lean 4.36.0, `-DwarningAsError=true`.
No proof holes, no custom axioms, no compiler-trusted evaluation tactics or attributes.

Fuses Claude Stage-1 F3-B07 / F3-B08 with Track-B Stage-1 F3-B01.

* Part 0  list sums, permutation and shard algebra, pigeonhole
* Part 1  constructive upper bound: the modular wire (`2m+1` residues, any TP order)
* Part 2  format model on the TRUE value grid (element formats and block-scaled MX / NV formats),
          constructive achievability of every exact sum in `[-T, T]`, and the pigeonhole lower bound
          for every reduction whose `w`-bit final state determines the exact sum
* Part 3  `uniform_format_wire_minimax`: Upper == Lower for any format satisfying the model
* Part 4  `frontier_format_wire_minimax_suite` at `K = 65,536`:
          35 / 39 / 49 / 57 (one signed int64) versus 275 / 278 / 289 / 294 (multi-limb)
* Part 5  native two's-complement word: exact iff `K*M ≤ 2^(w-1) - 1` (the SAFETY gate),
          int64 K-windows per format
* Part 6  `fp8_dot_int64_window_exact`: E4M3×E4M3, E5M2×E4M3 windows; E5M2×E5M2 has none
* Part 7  obstruction countermodels for naive drop-in
* Part 8  concrete realizability witnesses (two or more per main theorem and per format class)

Scope (stated, not hidden): leaves are exact signed lattice integers in units of the least
positive value of the format. NaN / Inf / signed-zero tags, the NVFP4 per-tensor FP32 scale,
and anything measured on live multi-GPU hardware are outside the checked statements.
-/

set_option autoImplicit false
set_option exponentiation.threshold 600

namespace JubileeV9.M13

/-! ## Part 0 — sums, permutations, shards, pigeonhole -/

theorem pigeonhole {n k : Nat} (f : Fin n → Fin k) (h : ∀ x y, f x = f y → x = y) :
    n ≤ k := by
  have nd : ((List.finRange n).map f).Nodup := by
    apply List.pairwise_map.mpr
    exact (List.nodup_finRange n).imp (fun {a b} ne he => ne (h a b he))
  have sub : (List.finRange n).map f ⊆ List.finRange k :=
    fun _ _ => List.mem_finRange _
  simpa using nd.length_le_of_subset sub

def isum : List Int → Int
  | [] => 0
  | x :: xs => x + isum xs

theorem isum_perm {l₁ l₂ : List Int} (p : l₁.Perm l₂) : isum l₁ = isum l₂ := by
  induction p with
  | nil => rfl
  | cons x _ ih => simp only [isum, ih]
  | swap x y l => simp only [isum]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

theorem isum_append : ∀ xs ys : List Int, isum (xs ++ ys) = isum xs + isum ys
  | [], ys => by simp [isum]
  | x :: xs, ys => by rw [List.cons_append, isum, isum, isum_append xs ys]; omega

theorem isum_replicate (k : Nat) (v : Int) : isum (List.replicate k v) = (k : Int) * v := by
  induction k with
  | zero => simp [isum]
  | succ k ih =>
    rw [List.replicate_succ, isum, ih, Int.natCast_succ, Int.add_mul, Int.one_mul, Int.add_comm]

theorem isum_neg : ∀ xs : List Int, isum (xs.map (fun x => -x)) = -isum xs
  | [] => by simp [isum]
  | x :: xs => by rw [List.map_cons, isum, isum, isum_neg xs]; omega

/-- Total of a list of blocks (block sums, then the sum of those). -/
def total (bs : List (List Int)) : Int := isum (bs.map isum)

theorem total_append (as bs : List (List Int)) : total (as ++ bs) = total as + total bs := by
  simp only [total, List.map_append, isum_append]

theorem total_replicate (k : Nat) (b : List Int) :
    total (List.replicate k b) = (k : Int) * isum b := by
  simp only [total, List.map_replicate, isum_replicate]

theorem total_neg : ∀ bs : List (List Int),
    total (bs.map (List.map (fun x => -x))) = -total bs
  | [] => by simp [total, isum]
  | b :: bs => by
    have ih := total_neg bs
    simp only [total, List.map_cons, isum] at ih ⊢
    rw [isum_neg, ih]; omega

theorem shards_exact : ∀ sh : List (List Int), total sh = isum sh.flatten
  | [] => by simp [total, isum]
  | s :: sh => by
    rw [List.flatten_cons, isum_append, ← shards_exact sh]
    simp [total, isum]

/-- Every partial sum of a list with entries in `[-M, M]` stays in `[-len·M, len·M]`. -/
theorem isum_bound (M : Nat) : ∀ xs : List Int, (∀ x ∈ xs, x.natAbs ≤ M) →
    -(((xs.length * M : Nat)) : Int) ≤ isum xs ∧ isum xs ≤ ((xs.length * M : Nat) : Int)
  | [], _ => by simp [isum]
  | x :: xs, h => by
    have hx := h x (by simp)
    have ih := isum_bound M xs (fun y hy => h y (by simp [hy]))
    rw [List.length_cons, Nat.succ_mul, isum]
    omega

/-! ## Part 1 — constructive upper bound: the modular wire -/

/-- Wire word: the residue class mod `2m+1`. An abelian group, so every TP order agrees. -/
def pk (m : Nat) (x : Int) : Int := x % (2*(m:Int)+1)
def mrg (m : Nat) (a b : Int) : Int := (a + b) % (2*(m:Int)+1)
def unpk (m : Nat) (a : Int) : Int := (a + m) % (2*(m:Int)+1) - m

theorem mrg_assoc (m : Nat) (a b c : Int) : mrg m (mrg m a b) c = mrg m a (mrg m b c) := by
  simp only [mrg, Int.emod_add_emod, Int.add_emod_emod, Int.add_assoc]

theorem mrg_comm (m : Nat) (a b : Int) : mrg m a b = mrg m b a := by
  simp only [mrg, Int.add_comm]

theorem mrg_hom (m : Nat) (x y : Int) : mrg m (pk m x) (pk m y) = pk m (x + y) :=
  (Int.add_emod x y _).symm

theorem pk_range (m : Nat) (x : Int) : 0 ≤ pk m x ∧ pk m x < 2*(m:Int)+1 :=
  ⟨Int.emod_nonneg x (by omega), Int.emod_lt_of_pos x (by omega)⟩

theorem unpk_pk (m : Nat) (x : Int) (lo : -(m:Int) ≤ x) (hi : x ≤ m) : unpk m (pk m x) = x := by
  unfold unpk pk
  rw [Int.emod_add_emod, Int.emod_eq_of_lt (by omega) (by omega)]
  omega

def wfold (m : Nat) : List Int → Int
  | [] => 0
  | x :: xs => mrg m (pk m x) (wfold m xs)

theorem wfold_eq (m : Nat) : ∀ xs : List Int, wfold m xs = pk m (isum xs)
  | [] => by simp [wfold, isum, pk]
  | x :: xs => by rw [wfold, wfold_eq m xs, isum, mrg_hom]

theorem wire_perm (m : Nat) {xs ys : List Int} (p : xs.Perm ys) : wfold m xs = wfold m ys := by
  rw [wfold_eq, wfold_eq, isum_perm p]

/-- Tensor-parallel all-reduce of per-rank wire states (any shard split, any rank order). -/
def tpWire (m : Nat) (shards : List (List Int)) : Int :=
  (shards.map (wfold m)).foldr (mrg m) 0

theorem tpWire_eq (m : Nat) : ∀ sh : List (List Int), tpWire m sh = pk m (total sh)
  | [] => by simp [tpWire, total, isum, pk]
  | s :: sh => by
    have ih := tpWire_eq m sh
    simp only [tpWire, List.map_cons, List.foldr_cons] at ih ⊢
    rw [ih, wfold_eq, mrg_hom]
    simp [total, isum]

/-- **Hot == Cold** on the wire: the TP-sharded hot path decodes to the cold serial exact sum,
for every shard assignment, every in-shard order and every rank order. -/
theorem hot_eq_cold (m : Nat) (sh : List (List Int)) (xs : List Int) (p : sh.flatten.Perm xs)
    (lo : -(m:Int) ≤ isum xs) (hi : isum xs ≤ m) :
    unpk m (tpWire m sh) = isum xs := by
  rw [tpWire_eq, shards_exact, isum_perm p]
  exact unpk_pk m _ lo hi

/-! ## Part 2 — the format model on the true value grid, and the lower bound -/

/-- Binary floating-point grid in units of the least positive value: `x = c·2^e`, `c < 2^p`
(subnormals included), `e ≤ E`, capped at the largest finite magnitude `Mx`. -/
def Elem (p E Mx : Nat) (x : Nat) : Prop := x ≤ Mx ∧ ∃ c e, c < 2^p ∧ e ≤ E ∧ x = c * 2^e

theorem elem_pow {p E Mx t : Nat} (hp : 0 < p) (ht : t < E + p) (hM : 2^t ≤ Mx) :
    Elem p E Mx (2^t) := by
  refine ⟨hM, ?_⟩
  by_cases h : t ≤ E
  · exact ⟨1, t, Nat.one_lt_two_pow (by omega), h, (Nat.one_mul _).symm⟩
  · refine ⟨2^(t-E), E, Nat.pow_lt_pow_right (by decide) (by omega), Nat.le_refl E, ?_⟩
    rw [← Nat.pow_add, Nat.sub_add_cancel (by omega)]

/-- A (possibly block-scaled) format. Each block holds at most `B` elements sharing one scale
`sc` (`Scale sc`); each element is `±c·sc` with `Code c`. Element-wise formats are `B = 1` with
the scale fixed to `1`. The leaf budget is `K = NB·B` elements. -/
structure Fmt where
  B : Nat
  NB : Nat
  Scale : Nat → Prop
  Code : Nat → Prop
  cmax : Nat
  smax : Nat

def Fmt.M (F : Fmt) : Nat := F.cmax * F.smax
def Fmt.K (F : Fmt) : Nat := F.NB * F.B

def Fmt.VB (F : Fmt) (blk : List Int) : Prop :=
  blk.length ≤ F.B ∧ ∃ sc, F.Scale sc ∧ ∀ x ∈ blk, ∃ c, F.Code c ∧ x.natAbs = c * sc

/-- A legal input: at most `NB` blocks, each a legal block of the format. -/
def Fmt.Valid (F : Fmt) (bs : List (List Int)) : Prop := bs.length ≤ F.NB ∧ ∀ b ∈ bs, F.VB b

/-- Well-formedness certificate: grid closure facts plus the leaf budget that lets every exact
sum in `[-T, T]` be realized with `L+1` power-of-two digits. -/
structure Fmt.Wf (F : Fmt) (L T : Nat) : Prop where
  scale_max : F.Scale F.smax
  code_max : F.Code F.cmax
  scale_le : ∀ s, F.Scale s → s ≤ F.smax
  code_le : ∀ c, F.Code c → c ≤ F.cmax
  pow_rep : ∀ i, i ≤ L → ∃ sc c, F.Scale sc ∧ F.Code c ∧ 2^i = c * sc
  M_pos : 0 < F.M
  B_pos : 0 < F.B
  budget : T / F.M / F.B + 1 + (F.M - 1) / 2^L + L ≤ F.NB

theorem pow_split {Scale Code : Nat → Prop} {S0 C0 : Nat}
    (hs : ∀ s, s ≤ S0 → Scale (2^s)) (hc : ∀ t, t ≤ C0 → Code (2^t)) :
    ∀ i, i ≤ S0 + C0 → ∃ sc c, Scale sc ∧ Code c ∧ 2^i = c * sc := by
  intro i hi
  by_cases h : i ≤ S0
  · exact ⟨2^i, 1, hs i h, hc 0 (Nat.zero_le _), (Nat.one_mul _).symm⟩
  · refine ⟨2^S0, 2^(i-S0), hs S0 (Nat.le_refl _), hc _ (by omega), ?_⟩
    rw [← Nat.pow_add, Nat.sub_add_cancel (by omega)]

theorem vb_nil (F : Fmt) (hw : F.Scale F.smax) : F.VB [] :=
  ⟨Nat.zero_le _, F.smax, hw, fun _ h => absurd h (List.not_mem_nil)⟩

theorem vb_rep_max (F : Fmt) (hs : F.Scale F.smax) (hc : F.Code F.cmax) {k : Nat} (hk : k ≤ F.B) :
    F.VB (List.replicate k (F.M : Int)) := by
  refine ⟨by simpa using hk, F.smax, hs, fun x hx => ⟨F.cmax, hc, ?_⟩⟩
  rw [List.eq_of_mem_replicate hx]
  rfl

theorem vb_single (F : Fmt) (hB : 0 < F.B) {v sc c : Nat} (hs : F.Scale sc) (hc : F.Code c)
    (hv : v = c * sc) : F.VB [(v : Int)] := by
  refine ⟨by simp only [List.length_singleton]; exact hB, sc, hs, fun x hx => ⟨c, hc, ?_⟩⟩
  rw [List.mem_singleton.mp hx, Int.natAbs_natCast, hv]

theorem vb_neg (F : Fmt) {b : List Int} (h : F.VB b) : F.VB (b.map (fun x => -x)) := by
  obtain ⟨hl, sc, hs, hx⟩ := h
  refine ⟨by simpa using hl, sc, hs, fun y hy => ?_⟩
  obtain ⟨x, hxb, rfl⟩ := List.mem_map.mp hy
  obtain ⟨c, hc, he⟩ := hx x hxb
  exact ⟨c, hc, by rw [Int.natAbs_neg, he]⟩

/-- Binary digits `r = Σ bᵢ 2^(e+i)`, one block per digit (`[]` for a zero digit). -/
def digitBlocks : Nat → Nat → Nat → List (List Int)
  | 0, _, _ => []
  | L+1, e, r => List.replicate (r % 2) (((2^e : Nat)) : Int) :: digitBlocks L (e+1) (r / 2)

theorem digitBlocks_length : ∀ L e r, (digitBlocks L e r).length = L
  | 0, _, _ => rfl
  | L+1, e, r => by simp [digitBlocks, digitBlocks_length L (e+1) (r/2)]

theorem digitBlocks_total : ∀ L e r, r < 2^L →
    total (digitBlocks L e r) = ((r * 2^e : Nat) : Int)
  | 0, e, r, h => by
    have : r = 0 := by simp at h; omega
    subst this; simp [digitBlocks, total, isum]
  | L+1, e, r, h => by
    have h2 : r / 2 < 2^L := by rw [Nat.pow_succ] at h; omega
    have ih := digitBlocks_total L (e+1) (r/2) h2
    simp only [digitBlocks, total, List.map_cons, isum] at ih ⊢
    rw [ih, isum_replicate]
    have hr : r = r % 2 + 2 * (r / 2) := by omega
    have key : r * 2^e = (r % 2) * 2^e + (r / 2) * 2^(e+1) := by
      conv => lhs; rw [hr]
      rw [Nat.pow_succ, Nat.add_mul, Nat.mul_comm 2 (r/2), Nat.mul_assoc, Nat.mul_comm 2 (2^e)]
    rw [key]
    simp only [Int.natCast_add, Int.natCast_mul]

theorem digitBlocks_shape : ∀ L e r, ∀ b ∈ digitBlocks L e r,
    b = [] ∨ ∃ i, e ≤ i ∧ i < e + L ∧ b = [((2^i : Nat) : Int)]
  | 0, _, _ => by simp [digitBlocks]
  | L+1, e, r => by
    intro b hb
    simp only [digitBlocks, List.mem_cons] at hb
    rcases hb with hb | hb
    · have h2 : r % 2 = 0 ∨ r % 2 = 1 := by omega
      rcases h2 with h2 | h2
      · left; rw [hb, h2]; rfl
      · right; exact ⟨e, Nat.le_refl _, by omega, by rw [hb, h2]; rfl⟩
    · rcases digitBlocks_shape L (e+1) (r/2) b hb with h | ⟨i, h1, h2, h3⟩
      · exact Or.inl h
      · exact Or.inr ⟨i, by omega, by omega, h3⟩

/-- Constructive witness for a nonnegative exact sum `n`: `⌊n/M⌋` maximal leaves packed into full
blocks, one partial block, copies of `2^L`, then binary digits. -/
def posBlocks (F : Fmt) (L n : Nat) : List (List Int) :=
  List.replicate (n / F.M / F.B) (List.replicate F.B (F.M : Int)) ++
  [List.replicate (n / F.M % F.B) (F.M : Int)] ++
  List.replicate (n % F.M / 2^L) [((2^L : Nat) : Int)] ++
  digitBlocks L 0 (n % F.M % 2^L)

theorem posBlocks_total (F : Fmt) (L n : Nat) : total (posBlocks F L n) = (n : Int) := by
  have hP : 0 < 2^L := Nat.two_pow_pos L
  simp only [posBlocks, total_append, total_replicate, isum_replicate]
  rw [digitBlocks_total L 0 _ (Nat.mod_lt _ hP)]
  simp only [total, List.map_cons, List.map_nil, isum, isum_replicate]
  have e1 := Nat.div_add_mod' (n / F.M) F.B
  have e2 := Nat.div_add_mod' (n % F.M) (2^L)
  have e3 := Nat.div_add_mod' n F.M
  have k1 : n / F.M / F.B * F.B * F.M + n / F.M % F.B * F.M = n / F.M * F.M := by
    rw [← Nat.add_mul, e1]
  have k2 : n / F.M / F.B * (F.B * F.M) = n / F.M / F.B * F.B * F.M := (Nat.mul_assoc _ _ _).symm
  have c1 : ((n / F.M / F.B : Nat) : Int) * ((F.B : Int) * (F.M : Int)) =
      ((n / F.M / F.B * (F.B * F.M) : Nat) : Int) := by simp [Int.natCast_mul]
  have c2 : ((n / F.M % F.B : Nat) : Int) * (F.M : Int) = ((n / F.M % F.B * F.M : Nat) : Int) := by
    simp [Int.natCast_mul]
  have c3 : ((n % F.M / 2^L : Nat) : Int) * ((2^L : Nat) : Int) =
      ((n % F.M / 2^L * 2^L : Nat) : Int) := by simp [Int.natCast_mul]
  simp only [Int.add_zero, Nat.pow_zero, Nat.mul_one]
  rw [c1, c2, c3]
  omega

theorem posBlocks_valid (F : Fmt) {L T : Nat} (hw : F.Wf L T) {n : Nat} (hn : n ≤ T) :
    F.Valid (posBlocks F L n) := by
  have hP : 0 < 2^L := Nat.two_pow_pos L
  constructor
  · have hq : n / F.M / F.B ≤ T / F.M / F.B :=
      Nat.div_le_div_right (Nat.div_le_div_right hn)
    have hr : n % F.M / 2^L ≤ (F.M - 1) / 2^L :=
      Nat.div_le_div_right (by have := Nat.mod_lt n hw.M_pos; omega)
    have hb := hw.budget
    simp only [posBlocks, List.length_append, List.length_replicate, List.length_cons,
      List.length_nil, digitBlocks_length]
    omega
  · intro b hb
    simp only [posBlocks, List.mem_append, List.mem_replicate, List.mem_singleton] at hb
    rcases hb with ((⟨_, rfl⟩ | rfl) | ⟨_, rfl⟩) | hb
    · exact vb_rep_max F hw.scale_max hw.code_max (Nat.le_refl _)
    · exact vb_rep_max F hw.scale_max hw.code_max (Nat.le_of_lt (Nat.mod_lt _ hw.B_pos))
    · obtain ⟨sc, c, hs, hc, he⟩ := hw.pow_rep L (Nat.le_refl _)
      exact vb_single F hw.B_pos hs hc he
    · rcases digitBlocks_shape L 0 _ b hb with rfl | ⟨i, _, hi, rfl⟩
      · exact vb_nil F hw.scale_max
      · obtain ⟨sc, c, hs, hc, he⟩ := hw.pow_rep i (by omega)
        exact vb_single F hw.B_pos hs hc he

/-- Witness for any integer target (negative targets negate every element). -/
def wit (F : Fmt) (L : Nat) (n : Int) : List (List Int) :=
  if 0 ≤ n then posBlocks F L n.toNat
  else (posBlocks F L (-n).toNat).map (List.map (fun x => -x))

theorem wit_total (F : Fmt) (L : Nat) (n : Int) : total (wit F L n) = n := by
  unfold wit
  split
  · rw [posBlocks_total]; omega
  · rw [total_neg, posBlocks_total]; omega

theorem wit_valid (F : Fmt) {L T : Nat} (hw : F.Wf L T) {n : Int}
    (lo : -(T:Int) ≤ n) (hi : n ≤ T) : F.Valid (wit F L n) := by
  unfold wit
  split
  · exact posBlocks_valid F hw (by omega)
  · obtain ⟨hl, hb⟩ := posBlocks_valid F hw (n := (-n).toNat) (by omega)
    refine ⟨by simpa using hl, fun b h => ?_⟩
    obtain ⟨b', hb', rfl⟩ := List.mem_map.mp h
    exact vb_neg F (hb b' hb')

/-- **Achievability.** Every integer in `[-T, T]` is the exact sum of some legal input. -/
theorem achievable_interval (F : Fmt) {L T : Nat} (hw : F.Wf L T) (n : Int)
    (lo : -(T:Int) ≤ n) (hi : n ≤ T) : ∃ bs, F.Valid bs ∧ total bs = n :=
  ⟨wit F L n, wit_valid F hw lo hi, wit_total F L n⟩

/-- **Pigeonhole lower bound on the true grid.** Any reduction (any state machine, any
association, any order) whose `w`-bit final state determines the exact sum of every legal input
needs `2T+1 ≤ 2^w`. -/
theorem grid_lower (F : Fmt) {L T : Nat} (hw : F.Wf L T) {w : Nat}
    (run : List (List Int) → Fin (2^w)) (dec : Fin (2^w) → Int)
    (ok : ∀ bs, F.Valid bs → dec (run bs) = total bs) : 2*T+1 ≤ 2^w := by
  apply pigeonhole (fun i : Fin (2*T+1) => run (wit F L ((i.val : Int) - T)))
  intro x y e
  have hx := x.isLt
  have hy := y.isLt
  have ex := ok _ (wit_valid F hw (n := (x.val : Int) - T) (by omega) (by omega))
  have ey := ok _ (wit_valid F hw (n := (y.val : Int) - T) (by omega) (by omega))
  have := congrArg dec e
  rw [ex, ey, wit_total, wit_total] at this
  exact Fin.ext (by omega)

/-- Flattened legal inputs have at most `K` elements, each of magnitude at most `M`. -/
theorem valid_flat (F : Fmt) {L T : Nat} (hw : F.Wf L T) : ∀ bs, F.Valid bs →
    bs.flatten.length ≤ bs.length * F.B ∧ ∀ x ∈ bs.flatten, x.natAbs ≤ F.M
  | [], _ => by simp
  | b :: bs, ⟨hl, hb⟩ => by
    have ih := valid_flat F hw bs ⟨by simp at hl; omega, fun c hc => hb c (by simp [hc])⟩
    obtain ⟨hlen, sc, hs, hx⟩ := hb b (by simp)
    refine ⟨?_, ?_⟩
    · simp only [List.flatten_cons, List.length_append, List.length_cons, Nat.succ_mul]
      omega
    · intro x hx'
      rw [List.flatten_cons, List.mem_append] at hx'
      rcases hx' with h | h
      · obtain ⟨c, hc, he⟩ := hx x h
        rw [he]
        exact Nat.mul_le_mul (hw.code_le c hc) (hw.scale_le sc hs)
      · exact ih.2 x h

theorem valid_total_bound (F : Fmt) {L T : Nat} (hw : F.Wf L T) (bs : List (List Int))
    (hv : F.Valid bs) :
    -((F.K * F.M : Nat) : Int) ≤ total bs ∧ total bs ≤ ((F.K * F.M : Nat) : Int) := by
  obtain ⟨hl, hx⟩ := valid_flat F hw bs hv
  have hb := isum_bound F.M bs.flatten hx
  have hk : bs.flatten.length * F.M ≤ F.K * F.M :=
    Nat.mul_le_mul_right _ (Nat.le_trans hl (Nat.mul_le_mul_right _ hv.1))
  rw [shards_exact]
  omega

/-! ## Part 3 — format-generic Upper == Lower -/

/-- `ExactWidth F b`: `b` bits are necessary (any exact scheme on legal inputs) and sufficient
(the modular wire, order- and shard-invariant), and `b = ⌈log₂(2KM+1)⌉`. -/
def ExactWidth (F : Fmt) (b : Nat) : Prop :=
  (∀ w (run : List (List Int) → Fin (2^w)) (dec : Fin (2^w) → Int),
      (∀ bs, F.Valid bs → dec (run bs) = total bs) → b ≤ w) ∧
  (∀ bs, F.Valid bs →
      unpk (F.K * F.M) (wfold (F.K * F.M) bs.flatten) = total bs ∧
      (wfold (F.K * F.M) bs.flatten).toNat < 2^b ∧
      ∀ ys, bs.flatten.Perm ys → wfold (F.K * F.M) ys = wfold (F.K * F.M) bs.flatten) ∧
  (2*(F.K * F.M)+1 ≤ 2^b ∧ ¬ 2*(F.K * F.M)+1 ≤ 2^(b-1))

/-- **`uniform_format_wire_minimax`.** For ANY format meeting the grid model with leaf budget
`K = NB·B` and max magnitude `M`: if `2T+1 > 2^j` for an achievable radius `T` and
`2KM+1 ≤ 2^(j+1)`, then exact reduction needs and attains exactly `j+1 = ⌈log₂(2KM+1)⌉` bits. -/
theorem uniform_format_wire_minimax (F : Fmt) {L T j : Nat} (hw : F.Wf L T)
    (lo : ¬ 2*T+1 ≤ 2^j) (hi : 2*(F.K * F.M)+1 ≤ 2^(j+1)) : ExactWidth F (j+1) := by
  have hTK : T ≤ F.K * F.M := by
    have := (valid_total_bound F hw _ (wit_valid F hw (n := (T:Int)) (by omega) (Int.le_refl _))).2
    rw [wit_total] at this
    omega
  refine ⟨fun w run dec ok => ?_, fun bs hv => ?_, hi, ?_⟩
  · have h := grid_lower F hw run dec ok
    apply Nat.lt_of_not_ge
    intro hle
    exact lo (Nat.le_trans h (Nat.pow_le_pow_right (by decide) (by omega)))
  · have hb := valid_total_bound F hw bs hv
    refine ⟨?_, ?_, fun ys p => (wire_perm _ p).symm⟩
    · rw [wfold_eq, ← shards_exact]
      exact unpk_pk _ _ (by omega) (by omega)
    · rw [wfold_eq]
      have r := pk_range (F.K * F.M) (isum bs.flatten)
      generalize 2^(j+1) = P at *
      omega
  · intro h
    simp only [Nat.add_sub_cancel] at h
    exact lo (by omega)

/-! ## Part 4 — exact frontier format suite at `K = 65,536` -/

/-- Element-wise format: `B = 1`, scale fixed at `1`, codes = the binary grid. -/
def elemFmt (K p E Mx : Nat) : Fmt :=
  { B := 1, NB := K, Scale := fun sc => sc = 1, Code := Elem p E Mx, cmax := Mx, smax := 1 }

/-- OCP MX block format: 32 elements share an E8M0 power-of-two scale `2^s`, `s ∈ [0, 254]`. -/
def mxFmt (p E Mx : Nat) : Fmt :=
  { B := 32, NB := 2048, Scale := fun sc => ∃ s, s ≤ 254 ∧ sc = 2^s, Code := Elem p E Mx,
    cmax := Mx, smax := 2^254 }

/-- NVFP4: 16 E2M1 elements share one E4M3 scale (per-tensor FP32 scale factored out).
Units `2^-10` = (E2M1 half-unit) × (E4M3 least subnormal `2^-9`). -/
def nvfp4 : Fmt :=
  { B := 16, NB := 4096, Scale := Elem 4 14 (7*2^15), Code := Elem 2 2 12,
    cmax := 12, smax := 7*2^15 }

def fp8E4M3 : Fmt := elemFmt 65536 4 14 (7*2^15)        -- 448 / 2^-9
def fp8E5M2 : Fmt := elemFmt 65536 3 29 (7*2^29)        -- 57344 / 2^-16
def fp16 : Fmt := elemFmt 65536 11 29 (2047*2^29)        -- 65504 / 2^-24
def bf16 : Fmt := elemFmt 65536 8 253 (255*2^253)        -- (2-2^-7)·2^127 / 2^-133
def fp32 : Fmt := elemFmt 65536 24 253 ((2^24-1)*2^253)  -- binary32, cross-check of the engine's 294
def mxfp4 : Fmt := mxFmt 2 2 12                     -- E2M1 half-units × 2^s: units 2^-128
def mxfp8 : Fmt := mxFmt 4 14 (7*2^15)              -- E4M3 × 2^s: units 2^-136

theorem elemFmt_wf (K p E Mx L T : Nat) (hp : 0 < p) (hL : L < E + p) (hLM : 2^L ≤ Mx)
    (hMx : ∃ c e, c < 2^p ∧ e ≤ E ∧ Mx = c * 2^e)
    (hb : T / (Mx * 1) / 1 + 1 + (Mx * 1 - 1) / 2^L + L ≤ K) :
    (elemFmt K p E Mx).Wf L T where
  scale_max := rfl
  code_max := ⟨Nat.le_refl _, hMx⟩
  scale_le := fun s h => by simp [elemFmt] at h ⊢; omega
  code_le := fun c h => h.1
  pow_rep := fun i hi => pow_split (Scale := fun sc => sc = 1) (Code := Elem p E Mx) (S0 := 0) (C0 := L)
      (fun s hs => by have : s = 0 := by omega
                      subst this; rfl)
      (fun t ht => elem_pow hp (by omega) (Nat.le_trans (Nat.pow_le_pow_right (by decide) ht) hLM))
      i (by omega)
  M_pos := by simp [Fmt.M, elemFmt]; exact Nat.lt_of_lt_of_le (Nat.two_pow_pos L) hLM
  B_pos := Nat.one_pos
  budget := hb

theorem mxFmt_wf (p E Mx Lc T : Nat) (hp : 0 < p) (hLc : Lc < E + p) (hLM : 2^Lc ≤ Mx)
    (hMx : ∃ c e, c < 2^p ∧ e ≤ E ∧ Mx = c * 2^e)
    (hb : T / (Mx * 2^254) / 32 + 1 + (Mx * 2^254 - 1) / 2^(254 + Lc) + (254 + Lc) ≤ 2048) :
    (mxFmt p E Mx).Wf (254 + Lc) T where
  scale_max := ⟨254, Nat.le_refl _, rfl⟩
  code_max := ⟨Nat.le_refl _, hMx⟩
  scale_le := fun s ⟨k, hk, he⟩ => by rw [he]; exact Nat.pow_le_pow_right (by decide) hk
  code_le := fun c h => h.1
  pow_rep := pow_split (Scale := fun sc => ∃ s, s ≤ 254 ∧ sc = 2^s) (Code := Elem p E Mx)
      (fun s hs => ⟨s, hs, rfl⟩)
      (fun t ht => elem_pow hp (by omega) (Nat.le_trans (Nat.pow_le_pow_right (by decide) ht) hLM))
  M_pos := Nat.mul_pos (Nat.lt_of_lt_of_le (Nat.two_pow_pos Lc) hLM) (Nat.two_pow_pos 254)
  B_pos := (by decide : 0 < 32)
  budget := hb

theorem nvfp4_wf : nvfp4.Wf 20 (2^37) where
  scale_max := ⟨Nat.le_refl _, 14, 14, by decide, Nat.le_refl _, by decide⟩
  code_max := ⟨Nat.le_refl _, 3, 2, by decide, Nat.le_refl _, by decide⟩
  scale_le := fun s h => h.1
  code_le := fun c h => h.1
  pow_rep := pow_split (Scale := Elem 4 14 (7*2^15)) (Code := Elem 2 2 12) (S0 := 17) (C0 := 3)
      (fun s hs => elem_pow (by decide) (by omega)
        (Nat.le_trans (Nat.pow_le_pow_right (by decide) hs) (by decide)))
      (fun t ht => elem_pow (by decide) (by omega)
        (Nat.le_trans (Nat.pow_le_pow_right (by decide) ht) (by decide)))
  M_pos := by decide
  B_pos := by decide
  budget := by decide

theorem fp8E4M3_wf : fp8E4M3.Wf 17 (2^33) :=
  elemFmt_wf _ 4 14 _ 17 _ (by decide) (by decide) (by decide) ⟨14, 14, by decide, by decide, by decide⟩
    (by decide)
theorem fp8E5M2_wf : fp8E5M2.Wf 31 (2^47) :=
  elemFmt_wf _ 3 29 _ 31 _ (by decide) (by decide) (by decide) ⟨7, 29, by decide, by decide, rfl⟩
    (by decide)
theorem fp16_wf : fp16.Wf 39 (2^55) :=
  elemFmt_wf _ 11 29 _ 39 _ (by decide) (by decide) (by decide) ⟨2047, 29, by decide, by decide, rfl⟩
    (by decide)
theorem bf16_wf : bf16.Wf 260 (2^276) :=
  elemFmt_wf _ 8 253 _ 260 _ (by decide) (by decide) (by decide) ⟨255, 253, by decide, by decide, rfl⟩
    (by decide)
theorem fp32_wf : fp32.Wf 276 (2^292) :=
  elemFmt_wf _ 24 253 _ 276 _ (by decide) (by decide) (by decide)
    ⟨2^24-1, 253, by decide, by decide, rfl⟩ (by decide)
theorem mxfp4_wf : mxfp4.Wf 257 (2^273) :=
  mxFmt_wf 2 2 12 3 _ (by decide) (by decide) (by decide) ⟨3, 2, by decide, by decide, by decide⟩
    (by decide)
theorem mxfp8_wf : mxfp8.Wf 271 (2^287) :=
  mxFmt_wf 4 14 _ 17 _ (by decide) (by decide) (by decide) ⟨14, 14, by decide, by decide, by decide⟩
    (by decide)

/-- **`frontier_format_wire_minimax_suite`** (K = 65,536 leaves, Upper == Lower for each format):
FP8 E4M3FN = 35, NVFP4 = 39, FP8 E5M2 = 49, FP16 = 57 bits, all `≤ 63`, so the exact sum lives in
ONE signed int64 (`K·M ≤ 2^63 - 1`); MXFP4 = 275, BF16 = 278, MXFP8 = 289, FP32 = 294 bits, all
`> 256`, so no exact reduction exists in 256 bits (four int64 limbs). -/
theorem frontier_format_wire_minimax_suite :
    ExactWidth fp8E4M3 35 ∧ ExactWidth nvfp4 39 ∧ ExactWidth fp8E5M2 49 ∧ ExactWidth fp16 57 ∧
    ExactWidth mxfp4 275 ∧ ExactWidth bf16 278 ∧ ExactWidth mxfp8 289 ∧ ExactWidth fp32 294 ∧
    (fp8E4M3.K * fp8E4M3.M ≤ 2^63 - 1 ∧ nvfp4.K * nvfp4.M ≤ 2^63 - 1 ∧
     fp8E5M2.K * fp8E5M2.M ≤ 2^63 - 1 ∧ fp16.K * fp16.M ≤ 2^63 - 1) ∧
    (fp8E4M3.K = 65536 ∧ nvfp4.K = 65536 ∧ fp8E5M2.K = 65536 ∧ fp16.K = 65536 ∧
     mxfp4.K = 65536 ∧ bf16.K = 65536 ∧ mxfp8.K = 65536 ∧ fp32.K = 65536) :=
  ⟨uniform_format_wire_minimax _ fp8E4M3_wf (j := 34) (by decide) (by decide),
   uniform_format_wire_minimax _ nvfp4_wf (j := 38) (by decide) (by decide),
   uniform_format_wire_minimax _ fp8E5M2_wf (j := 48) (by decide) (by decide),
   uniform_format_wire_minimax _ fp16_wf (j := 56) (by decide) (by decide),
   uniform_format_wire_minimax _ mxfp4_wf (j := 274) (by decide) (by decide),
   uniform_format_wire_minimax _ bf16_wf (j := 277) (by decide) (by decide),
   uniform_format_wire_minimax _ mxfp8_wf (j := 288) (by decide) (by decide),
   uniform_format_wire_minimax _ fp32_wf (j := 293) (by decide) (by decide),
   by decide, by decide⟩

/-- **Multi-limb wall.** For MXFP4, BF16, MXFP8 and FP32 at K = 65,536 there is NO 256-bit
(4 × int64) exact reduction of any kind. -/
theorem no_256_bit_wall :
    (∀ (run : List (List Int) → Fin (2^256)) (dec : Fin (2^256) → Int),
      ¬ ∀ bs, mxfp4.Valid bs → dec (run bs) = total bs) ∧
    (∀ (run : List (List Int) → Fin (2^256)) (dec : Fin (2^256) → Int),
      ¬ ∀ bs, bf16.Valid bs → dec (run bs) = total bs) ∧
    (∀ (run : List (List Int) → Fin (2^256)) (dec : Fin (2^256) → Int),
      ¬ ∀ bs, mxfp8.Valid bs → dec (run bs) = total bs) ∧
    (∀ (run : List (List Int) → Fin (2^256)) (dec : Fin (2^256) → Int),
      ¬ ∀ bs, fp32.Valid bs → dec (run bs) = total bs) := by
  obtain ⟨-, -, -, -, h1, h2, h3, h4, -⟩ := frontier_format_wire_minimax_suite
  exact ⟨fun r d ok => absurd (h1.1 256 r d ok) (by decide),
         fun r d ok => absurd (h2.1 256 r d ok) (by decide),
         fun r d ok => absurd (h3.1 256 r d ok) (by decide),
         fun r d ok => absurd (h4.1 256 r d ok) (by decide)⟩

/-! ## Part 5 — native two's-complement words, the SAFETY gate, int64 K-windows -/

/-- Signed decode of a `2h`-residue (`h = 2^63` is int64, `h = 2^31` is int32). -/
def twos (h : Nat) (x : Int) : Int := (x + h) % (2*(h:Int)) - h

/-- Hardware wrapping accumulation (NCCL_SUM / `atomicAdd` on a `2h`-modular word). -/
def wsum (h : Nat) : List Int → Int
  | [] => 0
  | x :: xs => (x + wsum h xs) % (2*(h:Int))

theorem wsum_eq (h : Nat) : ∀ xs : List Int, wsum h xs = isum xs % (2*(h:Int))
  | [] => by simp [wsum, isum]
  | x :: xs => by rw [wsum, wsum_eq h xs, isum, Int.add_emod_emod]

theorem twos_mod (h : Nat) (x : Int) : twos h (x % (2*(h:Int))) = twos h x := by
  unfold twos; rw [Int.emod_add_emod]

theorem twos_exact (h : Nat) (x : Int) (lo : -(h:Int) ≤ x) (hi : x < h) : twos h x = x := by
  unfold twos; rw [Int.emod_eq_of_lt (by omega) (by omega)]; omega

theorem twos_range (h : Nat) (hh : 0 < h) (x : Int) : -(h:Int) ≤ twos h x ∧ twos h x < h := by
  unfold twos
  have a := Int.emod_nonneg (x + h) (show 2*(h:Int) ≠ 0 by omega)
  have b := Int.emod_lt_of_pos (x + h) (show 0 < 2*(h:Int) by omega)
  omega

/-- `w`-bit native word exactness for `K` leaves of magnitude `≤ M`. -/
def WordExact (h M K : Nat) : Prop :=
  ∀ xs : List Int, xs.length ≤ K → (∀ x ∈ xs, x.natAbs ≤ M) → twos h (wsum h xs) = isum xs

/-- **SAFETY gate (sound and complete).** Native wrapping accumulation in a word with signed range
`[-h, h)` is exact on every input of `≤ K` leaves of magnitude `≤ M`, in every order and with
every intermediate wrap, IFF `K·M < h`. When the gate fails, the all-maximal input (which is on
every format grid) is already decoded wrongly. -/
theorem word_gate_iff (h M K : Nat) (hh : 0 < h) : WordExact h M K ↔ K * M < h := by
  constructor
  · intro ex
    apply Nat.lt_of_not_ge
    intro hge
    have e := ex (List.replicate K (M : Int)) (by simp) (fun x hx => by
      rw [List.eq_of_mem_replicate hx]; simp)
    rw [wsum_eq, twos_mod, isum_replicate] at e
    have r := twos_range h hh ((K : Int) * M)
    rw [e] at r
    have : ((K : Int) * (M : Int)) = ((K * M : Nat) : Int) := by simp [Int.natCast_mul]
    omega
  · intro hlt xs hl hx
    have hb := isum_bound M xs hx
    have hk : xs.length * M ≤ K * M := Nat.mul_le_mul_right _ hl
    rw [wsum_eq, twos_mod]
    exact twos_exact h _ (by omega) (by omega)

/-- Shard / rank-order invariance of the native word (k! enrollment-order invariance). -/
theorem wsum_perm (h : Nat) {xs ys : List Int} (p : xs.Perm ys) : wsum h xs = wsum h ys := by
  rw [wsum_eq, wsum_eq, isum_perm p]

/-- TP all-reduce on native words: each rank wraps locally, ranks combine by wrapping add. -/
theorem tp_word_hot_eq_cold (h : Nat) (sh : List (List Int)) :
    wsum h (sh.map (wsum h)) = wsum h sh.flatten := by
  rw [wsum_eq, wsum_eq, ← shards_exact]
  induction sh with
  | nil => simp [total, isum]
  | cons s sh ih =>
    simp only [total, List.map_cons, isum] at ih ⊢
    rw [wsum_eq, Int.emod_add_emod, Int.add_emod, ih, ← Int.add_emod]

theorem word_window (h M K : Nat) (hh : 0 < h) (hM : 0 < M) :
    WordExact h M K ↔ K ≤ (h - 1) / M := by
  rw [word_gate_iff h M K hh, Nat.le_div_iff_mul_le hM]
  omega

/-- int64 K-windows (exact, sharp) for the frontier formats; the multi-limb formats have none. -/
theorem frontier_int64_windows (K : Nat) :
    (WordExact (2^63) fp8E4M3.M K ↔ K ≤ 40210710958665) ∧
    (WordExact (2^63) nvfp4.M K ↔ K ≤ 3350892579888) ∧
    (WordExact (2^63) fp8E5M2.M K ↔ K ≤ 2454267026) ∧
    (WordExact (2^63) fp16.M K ↔ K ≤ 8392706) ∧
    (WordExact (2^63) mxfp4.M K ↔ K = 0) ∧ (WordExact (2^63) bf16.M K ↔ K = 0) ∧
    (WordExact (2^63) mxfp8.M K ↔ K = 0) ∧ (WordExact (2^63) fp32.M K ↔ K = 0) := by
  have p := Nat.two_pow_pos 63
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
  · rw [word_window _ _ _ p (by decide)]
    have e : ∀ a b : Nat, a = b → (K ≤ a ↔ K ≤ b) := fun _ _ h => by rw [h]
    first
    | exact e _ _ (by decide)
    | (rw [show ∀ a : Nat, a = 0 → (K ≤ a ↔ K = 0) from fun a h => by rw [h]; omega]; decide)

/-! ## Part 6 — exact FP8 dot products in int64 -/

/-- Max `|a·b|` in units of the product of least positive values (`448² = 49·2^12`, etc.). -/
def pE4E4 : Nat := 49*2^30   -- E4M3 × E4M3, units 2^-18
def pE5E4 : Nat := 49*2^44   -- E5M2 × E4M3, units 2^-25
def pE5E5 : Nat := 49*2^58   -- E5M2 × E5M2, units 2^-32

theorem dot_products_are_max_products :
    pE4E4 = fp8E4M3.M * fp8E4M3.M ∧ pE5E4 = fp8E5M2.M * fp8E4M3.M ∧
    pE5E5 = fp8E5M2.M * fp8E5M2.M := by decide

/-- **`fp8_dot_int64_window_exact`.** Exact int64 accumulation of `K` FP8 products holds IFF
`K ≤ 175,304,787` (E4M3×E4M3) / `K ≤ 10,699` (E5M2×E4M3); for E5M2×E5M2 it holds only for the
empty sum (a single maximal product already exceeds `2^63 - 1`). E5M2×E5M2 fits int128 iff
`K ≤ 12,046,853,272,626,645,953`. -/
theorem fp8_dot_int64_window_exact (K : Nat) :
    (WordExact (2^63) pE4E4 K ↔ K ≤ 175304787) ∧
    (WordExact (2^63) pE5E4 K ↔ K ≤ 10699) ∧
    (WordExact (2^63) pE5E5 K ↔ K = 0) ∧
    (WordExact (2^127) pE5E5 K ↔ K ≤ 12046853272626645953) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [word_window _ _ _ (Nat.two_pow_pos 63) (by decide)]
    rw [show (2^63 - 1) / pE4E4 = 175304787 by decide]
  · rw [word_window _ _ _ (Nat.two_pow_pos 63) (by decide)]
    rw [show (2^63 - 1) / pE5E4 = 10699 by decide]
  · rw [word_window _ _ _ (Nat.two_pow_pos 63) (by decide)]
    rw [show (2^63 - 1) / pE5E5 = 0 by decide]
    omega
  · rw [word_window _ _ _ (Nat.two_pow_pos 127) (by decide)]
    rw [show (2^127 - 1) / pE5E5 = 12046853272626645953 by decide]

/-! ## Part 7 — obstruction countermodels: why naive frontier drop-in fails -/

/-- Round-to-nearest-even to `p` significant bits (nonnegative operands). -/
def rneP (p a : Nat) : Nat :=
  let s := a.log2 + 1 - p
  let d := 2^s
  let q := a / d
  let r := a % d
  (if d < 2*r ∨ (d = 2*r ∧ q % 2 = 1) then q+1 else q) * d

def fadd (p a b : Nat) : Nat := rneP p (a+b)
def seqSum (p : Nat) (xs : List Nat) : Nat := xs.foldl (fadd p) 0
def tpSum (p : Nat) (shards : List (List Nat)) : Nat := seqSum p (shards.map (seqSum p))

/-- Countermodel (native-precision accumulation): the same three summands give different
results at TP = 1 and TP = 2, at FP8 E4M3 precision (`p = 4`) and at BF16 precision (`p = 8`). -/
theorem naive_native_accumulation_drift :
    seqSum 4 [16, 1, 1] = 16 ∧ tpSum 4 [[16], [1, 1]] = 18 ∧
    seqSum 8 [256, 1, 1] = 256 ∧ tpSum 8 [[256], [1, 1]] = 258 := by decide

/-- Countermodel (int32 wire): E4M3 lattice sums wrap in int32 past `K = 9,362`, so an int32
NCCL_SUM is wrong at K = 65,536; the all-448 input with 9,363 leaves decodes negative. -/
theorem naive_int32_e4m3_wrap :
    (WordExact (2^31) fp8E4M3.M 9362 ∧ ¬ WordExact (2^31) fp8E4M3.M 9363) ∧
    ¬ WordExact (2^31) fp8E4M3.M 65536 ∧
    twos (2^31) (isum (List.replicate 9363 (fp8E4M3.M : Int))) = -2147319808 ∧
    isum (List.replicate 9363 (fp8E4M3.M : Int)) = 2147647488 := by
  have p := Nat.two_pow_pos 31
  refine ⟨⟨?_, ?_⟩, ?_, ?_, ?_⟩
  · rw [word_gate_iff _ _ _ p]; decide
  · rw [word_gate_iff _ _ _ p]; decide
  · rw [word_gate_iff _ _ _ p]; decide
  · rw [isum_replicate]; decide
  · rw [isum_replicate]; decide

/-- Countermodel (FP16/BF16 confusion): both are 16-bit, but BF16 needs 278 wire bits and FP16 57;
a BF16 sum does not fit one int64 even for a single leaf. -/
theorem naive_bf16_as_fp16 :
    fp16.K * fp16.M ≤ 2^63 - 1 ∧ ¬ WordExact (2^63) bf16.M 1 ∧ 2^63 ≤ bf16.M := by
  refine ⟨by decide, ?_, by decide⟩
  rw [word_gate_iff _ _ _ (Nat.two_pow_pos 63)]; decide

/-- Countermodel (E5M2×E5M2 in int64): one maximal product overflows. -/
theorem naive_e5m2_dot_int64 : ¬ WordExact (2^63) pE5E5 1 := by
  rw [word_gate_iff _ _ _ (Nat.two_pow_pos 63)]; decide

/-! ## Part 8 — concrete realizability witnesses -/

/-- Toy format (E2M1 elements, K = 16): the generic theorem gives exactly 9 bits. -/
def toyE2M1 : Fmt := elemFmt 16 2 2 12

theorem toy_exact_width_9 : ExactWidth toyE2M1 9 :=
  uniform_format_wire_minimax _ (T := 128) (j := 8)
    (elemFmt_wf 16 2 2 12 3 128 (by decide) (by decide) (by decide)
      ⟨3, 2, by decide, by decide, by decide⟩ (by decide)) (by decide) (by decide)

/-- Achievability witnesses: explicit legal inputs realizing chosen exact sums. -/
theorem achievable_witness_e4m3 :
    fp8E4M3.Valid (wit fp8E4M3 17 1000003) ∧ total (wit fp8E4M3 17 1000003) = 1000003 ∧
    fp8E4M3.Valid (wit fp8E4M3 17 (-777)) ∧ total (wit fp8E4M3 17 (-777)) = -777 :=
  ⟨wit_valid _ fp8E4M3_wf (by decide) (by decide), wit_total _ _ _,
   wit_valid _ fp8E4M3_wf (by decide) (by decide), wit_total _ _ _⟩

theorem achievable_witness_mxfp4 :
    mxfp4.Valid (wit mxfp4 257 (3*2^256 + 5)) ∧ total (wit mxfp4 257 (3*2^256 + 5)) = 3*2^256 + 5 ∧
    mxfp4.Valid (wit mxfp4 257 (-(2^273))) ∧ total (wit mxfp4 257 (-(2^273))) = -(2^273) :=
  ⟨wit_valid _ mxfp4_wf (by decide) (by decide), wit_total _ _ _,
   wit_valid _ mxfp4_wf (by decide) (by decide), wit_total _ _ _⟩

theorem witness_toy_digits :
    wit toyE2M1 3 37 = [[12], [12], [12], [], [1], [], []] ∧
    wit toyE2M1 3 (-13) = [[-12], [], [-1], [], []] := by decide

/-- Single-int64 class, witness 1 (E4M3 extremes, every order agrees). -/
theorem int64_witness_e4m3 :
    let M : Int := fp8E4M3.M
    twos (2^63) (wsum (2^63) [M, M, -M, M, M]) = 3 * M ∧
    wsum (2^63) [M, -M, M, M, M] = wsum (2^63) [M, M, -M, M, M] := by decide

/-- Single-int64 class, witness 2 (intermediate wrap: `2^62 + 2^62` overflows, result exact). -/
theorem int64_witness_wrap :
    twos (2^63) (wsum (2^63) [2^62, 2^62, -(2^62), 2047*2^29]) = 2^62 + 2047*2^29 ∧
    twos (2^63) (wsum (2^63) [2^62, -(2^62), 2^62, 2047*2^29]) = 2^62 + 2047*2^29 := by decide

/-- Multi-limb class, witness 1 (BF16 modular wire at K = 65,536: needs > 256 bits, exact). -/
theorem multilimb_witness_bf16 :
    let m := bf16.K * bf16.M
    let M : Int := bf16.M
    unpk m (wfold m [M, M, -M, M]) = 2 * M ∧
    wfold m [-M, M, M, M] = wfold m [M, M, -M, M] ∧ 2^256 < 2*m+1 := by decide

/-- Multi-limb class, witness 2 (FP32 wire = the engine's 294, sharded hot path == cold path). -/
theorem multilimb_witness_fp32 :
    let m := fp32.K * fp32.M
    let M : Int := fp32.M
    unpk m (tpWire m [[M, 1], [-M], [M, M]]) = isum [M, 1, -M, M, M] ∧
    unpk m (tpWire m [[M], [M, -M, M], [1]]) = 2 * M + 1 ∧
    2*m+1 ≤ 2^294 ∧ ¬ 2*m+1 ≤ 2^293 := by decide

end JubileeV9.M13

/-! ## Axiom audit -/

#print axioms JubileeV9.M13.uniform_format_wire_minimax
#print axioms JubileeV9.M13.grid_lower
#print axioms JubileeV9.M13.achievable_interval
#print axioms JubileeV9.M13.frontier_format_wire_minimax_suite
#print axioms JubileeV9.M13.no_256_bit_wall
#print axioms JubileeV9.M13.word_gate_iff
#print axioms JubileeV9.M13.frontier_int64_windows
#print axioms JubileeV9.M13.fp8_dot_int64_window_exact
#print axioms JubileeV9.M13.hot_eq_cold
#print axioms JubileeV9.M13.tp_word_hot_eq_cold
#print axioms JubileeV9.M13.naive_native_accumulation_drift
#print axioms JubileeV9.M13.naive_int32_e4m3_wrap
#print axioms JubileeV9.M13.naive_bf16_as_fp16
#print axioms JubileeV9.M13.toy_exact_width_9
#print axioms JubileeV9.M13.multilimb_witness_fp32
