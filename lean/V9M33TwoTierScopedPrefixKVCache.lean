/-
  V9-M33 · Stage-2 Formal Verification Miner 33/42 · Domain F6 · brain: claude
  Two-tier layer-l* scoped prefix-KV cache (zero ghost resurrection) and
  cold-start in-flight load TOCTOU guard.

  Fuses Claude F6-B5 / F6-B8 with Track-B F6-B04 / F6-B05 (cold-start herd part).

  Pure `Init` (no Mathlib, no Std). Lean 4.36.0, `-DwarningAsError=true`.
  0 proof holes, 0 custom axioms, no kernel-bypassing evaluation.

  Layer convention. `c` below is the number of frozen layers, so layers `0..c-1` are frozen
  and layers `>= c` are plastic. In the spec's notation `c = l*` (first plastic layer); in the
  engine's notation (`layer_idx <= l_star` frozen, `data_plane.recommended_l_star`) `c = l_star + 1`.

  Map.
    §1  lookup and list-span lemmas.
    §2  canonical active-skill digest: sticky `C*` exclusion and `k!` invariance.
    §3  OBSTRUCTIONS  `unscoped_kv_ghost_resurrection`, `naive_hot_ne_cold`,
        `cross_tenant_kv_bleed`, `shared_frozen_probe`;
        WALL (Upper == Lower) `naive_exact_iff_frozen`, `shared_prefix_exact_iff`, `cut_sharp`.
    §4  FIX A  `keyed_hot_eq_cold`, `two_tier_kv_hot_eq_cold`, `two_tier_kv_perm`,
        `two_tier_post_excision_exact`, fill / purge invariants.
    §5  FIX B  `scoped_noninterference` (tenant-scoped tier 0 and tier 1).
    §6  OBSTRUCTION `naive_toctou_resurrection`, `naive_toctou_general`;
        FIX C  `runGuard_inv`, `runGuard_sticky`, `guard_finish_iff`, `singleflight_idem`.
    §7  FIX D  in-flight KV fills: `runKGuard_inv`, `runKGuard_hot_eq_cold`, `kfill_commit_iff`.
    §8  realizability witnesses (2 per fix).
-/
set_option autoImplicit false

namespace V9M33

/-! ## §1. Lookup and spans -/

/-- First-match association lookup (cache probe). -/
def look {κ ν : Type} [DecidableEq κ] (k : κ) : List (κ × ν) → Option ν
  | [] => none
  | (a, v) :: t => if a = k then some v else look k t

theorem look_some_mem {κ ν : Type} [DecidableEq κ] (k : κ) (c : List (κ × ν)) (v : ν)
    (h : look k c = some v) : (k, v) ∈ c := by
  induction c with
  | nil => simp [look] at h
  | cons e t ih =>
    obtain ⟨a, w⟩ := e
    by_cases he : a = k
    · rw [look, ite_eq_left he] at h
      have hw : w = v := Option.some.inj h
      subst hw; subst he
      exact List.Mem.head _
    · rw [look, ite_eq_right he] at h
      exact List.Mem.tail _ (ih h)

theorem look_append_nomatch {κ ν : Type} [DecidableEq κ] (k : κ) (c d : List (κ × ν))
    (h : ∀ e ∈ c, e.1 ≠ k) : look k (c ++ d) = look k d := by
  induction c with
  | nil => rfl
  | cons e t ih =>
    obtain ⟨a, w⟩ := e
    have ha : a ≠ k := h (a, w) (List.Mem.head _)
    rw [List.cons_append, look, ite_eq_right ha]
    exact ih (fun e he => h e (List.Mem.tail _ he))

/-- `span f a n = [f a, f (a+1), …, f (a+n-1)]`: the KV blocks of a contiguous layer range. -/
def span (f : Nat → Nat) : Nat → Nat → List Nat
  | _, 0 => []
  | a, n + 1 => f a :: span f (a + 1) n

theorem span_length (f : Nat → Nat) (a n : Nat) : (span f a n).length = n := by
  induction n generalizing a with
  | zero => rfl
  | succ n ih => simp only [span, List.length_cons, ih]

/-- Layer ranges concatenate: `[a, a+n) ++ [a+n, a+n+m) = [a, a+n+m)`. -/
theorem span_add (f : Nat → Nat) (a n m : Nat) :
    span f a (n + m) = span f a n ++ span f (a + n) m := by
  induction n generalizing a with
  | zero => simp [span]
  | succ n ih =>
    have h1 : n + 1 + m = (n + m) + 1 := by omega
    have h2 : a + (n + 1) = (a + 1) + n := by omega
    rw [h1, h2]
    simp only [span, ih (a + 1), List.cons_append]

theorem span_congr (f g : Nat → Nat) (a n : Nat) (h : ∀ i, i < n → f (a + i) = g (a + i)) :
    span f a n = span g a n := by
  induction n generalizing a with
  | zero => rfl
  | succ n ih =>
    simp only [span]
    have h0 : f a = g a := by
      have := h 0 (by omega)
      simpa using this
    have ht : span f (a + 1) n = span g (a + 1) n := by
      apply ih (a + 1)
      intro i hi
      have := h (i + 1) (by omega)
      rw [show a + 1 + i = a + (i + 1) by omega]
      exact this
    rw [h0, ht]

theorem span_eq_imp (f g : Nat → Nat) (a n : Nat) (h : span f a n = span g a n) :
    ∀ i, i < n → f (a + i) = g (a + i) := by
  induction n generalizing a with
  | zero => intro i hi; exact absurd hi (Nat.not_lt_zero i)
  | succ n ih =>
    simp only [span] at h
    have hh := List.cons.inj h
    intro i hi
    cases i with
    | zero => simpa using hh.1
    | succ i =>
      have := ih (a + 1) hh.2 i (by omega)
      rw [show a + (i + 1) = a + 1 + i by omega]
      exact this

/-! ## §2. Canonical active-skill digest (`k!` invariance, sticky `C*`) -/

/-- Canonical digest of the live skill set of a tenant: ids `< N` enrolled in `bank` and not
tombstoned, listed in increasing order. It depends on `bank` and `tombs` only through
membership, so enrollment order and excision order are irrelevant. -/
def canon (N : Nat) (bank tombs : List Nat) : List Nat :=
  (List.range N).filter (fun s => decide (s ∈ bank) && !decide (s ∈ tombs))

theorem mem_canon (N : Nat) (bank tombs : List Nat) (s : Nat) :
    s ∈ canon N bank tombs ↔ s < N ∧ s ∈ bank ∧ s ∉ tombs := by
  unfold canon
  rw [List.mem_filter, List.mem_range]
  simp

/-- **Sticky `C*` in the key.** A tombstoned skill is never in any live digest, whatever is
(re-)enrolled. -/
theorem canon_excludes_tomb (N : Nat) (bank tombs : List Nat) (s : Nat) (h : s ∈ tombs) :
    s ∉ canon N bank tombs := by
  intro hm
  exact ((mem_canon N bank tombs s).1 hm).2.2 h

/-- **`k!` enrollment-order invariance** of the digest. -/
theorem canon_perm (N : Nat) {bank bank' : List Nat} (tombs : List Nat) (h : bank.Perm bank') :
    canon N bank tombs = canon N bank' tombs := by
  unfold canon
  apply List.filter_congr
  intro s _
  rw [decide_eq_decide.mpr h.mem_iff]

/-- Excision-order invariance of the digest. -/
theorem canon_tomb_perm (N : Nat) (bank : List Nat) {tombs tombs' : List Nat}
    (h : tombs.Perm tombs') : canon N bank tombs = canon N bank tombs' := by
  unfold canon
  apply List.filter_congr
  intro s _
  rw [decide_eq_decide.mpr h.mem_iff]

/-! ## §3. Obstructions and the sharp sharing wall -/

/-- KV law: `kv l p d` is the KV block of layer `l` for token prefix `p` under canonical
active-skill digest `d`. -/
abbrev KVLaw := Nat → Nat → List Nat → Nat

/-- Cold recompute of all `L` layers. -/
def coldKV (kv : KVLaw) (L p : Nat) (d : List Nat) : List Nat := span (fun l => kv l p d) 0 L

/-- Layers `0..c-1` are frozen: their KV does not depend on the adapter digest. -/
def Frozen (kv : KVLaw) (c : Nat) : Prop := ∀ l, l < c → ∀ p d d', kv l p d = kv l p d'

/-- Sharing the first `m` layers of KV across digests is exact. -/
def SharedExact (kv : KVLaw) (m : Nat) : Prop :=
  ∀ p d d', span (fun l => kv l p d) 0 m = span (fun l => kv l p d') 0 m

/-- Naive drop-in: a token-only prefix cache holding full-depth KV. -/
def naiveFill (kv : KVLaw) (L : Nat) (cache : List (Nat × List Nat)) (p : Nat) (d : List Nat) :
    List (Nat × List Nat) :=
  (p, coldKV kv L p d) :: cache

def naiveServe (kv : KVLaw) (L : Nat) (cache : List (Nat × List Nat)) (p : Nat) (d : List Nat) :
    List Nat :=
  match look p cache with
  | some v => v
  | none => coldKV kv L p d

theorem naiveServe_fill (kv : KVLaw) (L p : Nat) (d d' : List Nat) :
    naiveServe kv L (naiveFill kv L [] p d) p d' = coldKV kv L p d := by
  simp [naiveServe, naiveFill, look]

/-- Demo KV law: 4 layers, 2 frozen; skill 7 and skill 3 shift the plastic layers. -/
def kvDemo : KVLaw := fun l p d =>
  if l < 2 then 10 * p + l
  else (if 7 ∈ d then 900 else 0) + (if 3 ∈ d then 30 else 0) + 10 * p + l

theorem kvDemo_frozen : Frozen kvDemo 2 := by
  intro l hl p d d'
  simp only [kvDemo, ite_eq_left hl]

/-- **Obstruction 1 (ghost resurrection, Track-B F6-B04 / Claude F6-B5a).** Tenant 1 enrolls
skills `[7, 3]` and caches prefix 5. Skill 7 is excised. The token-only cache keeps serving
the pre-excision KV `[50, 51, 982, 983]`; cold recompute is `[50, 51, 82, 83]`: Hot ≠ Cold. -/
theorem unscoped_kv_ghost_resurrection :
    naiveServe kvDemo 4 (naiveFill kvDemo 4 [] 5 (canon 10 [7, 3] [])) 5 (canon 10 [7, 3] [7])
      = [50, 51, 982, 983] ∧
    coldKV kvDemo 4 5 (canon 10 [7, 3] [7]) = [50, 51, 82, 83] ∧
    naiveServe kvDemo 4 (naiveFill kvDemo 4 [] 5 (canon 10 [7, 3] [])) 5 (canon 10 [7, 3] [7])
      ≠ coldKV kvDemo 4 5 (canon 10 [7, 3] [7]) := by
  decide

/-- **Obstruction 2 (cross-tenant bleed, Claude F6-B5b).** Tenant 2 has no skills; a
token-only key hands it tenant 1's adapter-conditioned KV. -/
theorem cross_tenant_kv_bleed :
    naiveServe kvDemo 4 (naiveFill kvDemo 4 [] 5 (canon 10 [7, 3] [])) 5 (canon 10 [] [])
      ≠ coldKV kvDemo 4 5 (canon 10 [] []) := by
  decide

/-- **Obstruction (general).** Whenever some layer below `L` depends on the digest, a cache
filled under `d` and served under `d'` returns something other than cold recompute. -/
theorem naive_hot_ne_cold (kv : KVLaw) (L p : Nat) (d d' : List Nat)
    (hdep : ∃ l, l < L ∧ kv l p d ≠ kv l p d') :
    naiveServe kv L (naiveFill kv L [] p d) p d' ≠ coldKV kv L p d' := by
  rw [naiveServe_fill]
  intro heq
  obtain ⟨l, hl, hne⟩ := hdep
  have := span_eq_imp (fun l => kv l p d) (fun l => kv l p d') 0 L heq l hl
  simp only [Nat.zero_add] at this
  exact hne this

/-- **Wall (Upper == Lower) for sharing.** Sharing the first `m` layers across digests is
exact iff those layers are frozen. -/
theorem shared_prefix_exact_iff (kv : KVLaw) (m : Nat) : SharedExact kv m ↔ Frozen kv m := by
  constructor
  · intro h l hl p d d'
    have := span_eq_imp (fun l => kv l p d) (fun l => kv l p d') 0 m (h p d d') l hl
    simpa using this
  · intro h p d d'
    apply span_congr
    intro i hi
    exact h (0 + i) (by omega) p d d'

/-- **Wall for token-only keys.** A token-only full-depth prefix cache is exact for every
fill / serve digest pair iff no layer at all is plastic. -/
theorem naive_exact_iff_frozen (kv : KVLaw) (L : Nat) :
    (∀ p d d', naiveServe kv L (naiveFill kv L [] p d) p d' = coldKV kv L p d') ↔
      Frozen kv L := by
  rw [← shared_prefix_exact_iff]
  constructor
  · intro h p d d'
    have := h p d d'
    rw [naiveServe_fill] at this
    exact this
  · intro h p d d'
    rw [naiveServe_fill]
    exact h p d d'

theorem frozen_mono (kv : KVLaw) {c c' : Nat} (h : Frozen kv c) (hle : c' ≤ c) :
    Frozen kv c' := fun l hl => h l (by omega)

/-- **Sharpness of the cut (Upper == Lower).** If layers `< c` are frozen and layer `c` is
plastic for some prefix, then the shared tier is exact at depth `c` and inexact at `c + 1`:
the largest exact cross-digest shared prefix is exactly `l* = c`. -/
theorem cut_sharp (kv : KVLaw) (c : Nat) (hf : Frozen kv c)
    (hdep : ∃ p d d', kv c p d ≠ kv c p d') :
    SharedExact kv c ∧ ¬ SharedExact kv (c + 1) := by
  refine ⟨(shared_prefix_exact_iff kv c).2 hf, ?_⟩
  intro h
  obtain ⟨p, d, d', hne⟩ := hdep
  exact hne ((shared_prefix_exact_iff kv (c + 1)).1 h c (by omega) p d d')

/-- Shared (unscoped) frozen tier: one scope `0` for every tenant. -/
abbrev K0 := Nat × Nat
/-- Plastic tier key: `(tenant, canonical digest, epoch, prefix)`. -/
abbrev K1 := Nat × List Nat × Nat × Nat

def fill0 (kv : KVLaw) (c : Nat) (c0 : List (K0 × List Nat)) (scope p : Nat) (d : List Nat) :
    List (K0 × List Nat) :=
  ((scope, p), span (fun l => kv l p d) 0 c) :: c0

/-- **Obstruction 3 (frozen-tier probe, Track-B F6-B04 boundary).** Even an exact frozen-only
tier, if shared across tenants, has a hit bit that reveals whether a co-tenant touched the
prefix: same probe, two worlds, two answers. -/
theorem shared_frozen_probe :
    (look ((0, 5) : K0) (fill0 kvDemo 2 [] 0 5 (canon 10 [7, 3] []))).isSome = true ∧
    (look ((0, 5) : K0) ([] : List (K0 × List Nat))).isSome = false := by
  decide

/-! ## §4. Fix A: two-tier layer-`l*` cache -/

/-- Tier-0 soundness: every frozen entry equals frozen recompute. -/
def Inv0 (kv : KVLaw) (c : Nat) (c0 : List (K0 × List Nat)) : Prop :=
  ∀ e ∈ c0, e.2 = span (fun l => kv l e.1.2 []) 0 c

/-- Tier-1 soundness: every plastic entry equals recompute of layers `c..L-1` under the
digest in its key. -/
def Inv1 (kv : KVLaw) (c L : Nat) (c1 : List (K1 × List Nat)) : Prop :=
  ∀ e ∈ c1, e.2 = span (fun l => kv l e.1.2.2.2 e.1.2.1) c (L - c)

def fill1 (kv : KVLaw) (c L : Nat) (c1 : List (K1 × List Nat)) (t : Nat) (d : List Nat)
    (e p : Nat) : List (K1 × List Nat) :=
  ((t, d, e, p), span (fun l => kv l p d) c (L - c)) :: c1

def frozenPart (kv : KVLaw) (c : Nat) (c0 : List (K0 × List Nat)) (scope p : Nat)
    (d : List Nat) : List Nat :=
  match look (scope, p) c0 with
  | some v => v
  | none => span (fun l => kv l p d) 0 c

def plasticPart (kv : KVLaw) (c L : Nat) (c1 : List (K1 × List Nat)) (t e p : Nat)
    (d : List Nat) : List Nat :=
  match look (t, d, e, p) c1 with
  | some v => v
  | none => span (fun l => kv l p d) c (L - c)

/-- Hot path: frozen tier `0..c-1` (keyed by scope and prefix) followed by plastic tier
`c..L-1` (keyed by tenant, canonical digest, epoch and prefix). -/
def twoTierHot (kv : KVLaw) (c L : Nat) (c0 : List (K0 × List Nat))
    (c1 : List (K1 × List Nat)) (scope t e p : Nat) (d : List Nat) : List Nat :=
  frozenPart kv c c0 scope p d ++ plasticPart kv c L c1 t e p d

theorem fill0_inv (kv : KVLaw) (c : Nat) (hf : Frozen kv c) (c0 : List (K0 × List Nat))
    (h0 : Inv0 kv c c0) (scope p : Nat) (d : List Nat) : Inv0 kv c (fill0 kv c c0 scope p d) := by
  intro e he
  rcases List.mem_cons.1 he with he | he
  · subst he
    apply span_congr
    intro i hi
    exact hf (0 + i) (by omega) p d []
  · exact h0 e he

theorem fill1_inv (kv : KVLaw) (c L : Nat) (c1 : List (K1 × List Nat)) (h1 : Inv1 kv c L c1)
    (t : Nat) (d : List Nat) (e p : Nat) : Inv1 kv c L (fill1 kv c L c1 t d e p) := by
  intro x hx
  rcases List.mem_cons.1 hx with hx | hx
  · subst hx; rfl
  · exact h1 x hx

/-- **Hot == Cold on the plastic tier** (Claude `keyed_hot_eq_cold`, lifted to layers). -/
theorem keyed_hot_eq_cold (kv : KVLaw) (c L : Nat) (c1 : List (K1 × List Nat))
    (h1 : Inv1 kv c L c1) (t e p : Nat) (d : List Nat) :
    plasticPart kv c L c1 t e p d = span (fun l => kv l p d) c (L - c) := by
  unfold plasticPart
  cases h : look (t, d, e, p) c1 with
  | none => rfl
  | some v => exact h1 _ (look_some_mem _ _ _ h)

theorem frozen_part_eq (kv : KVLaw) (c : Nat) (hf : Frozen kv c) (c0 : List (K0 × List Nat))
    (h0 : Inv0 kv c c0) (scope p : Nat) (d : List Nat) :
    frozenPart kv c c0 scope p d = span (fun l => kv l p d) 0 c := by
  unfold frozenPart
  cases h : look (scope, p) c0 with
  | none => rfl
  | some v =>
    have hv : v = span (fun l => kv l p []) 0 c := h0 _ (look_some_mem _ _ _ h)
    rw [hv]
    apply span_congr
    intro i hi
    exact hf (0 + i) (by omega) p [] d

/-- **Fix A (Track-B `two_tier_kv_hot_eq_cold`).** With layers `< c` frozen and both tiers sound,
the two-tier hot path equals full cold recompute, for every scope, tenant, epoch, prefix and
digest: exact Hot == Cold (`DelSHA = 0`). -/
theorem two_tier_kv_hot_eq_cold (kv : KVLaw) (c L : Nat) (hf : Frozen kv c) (hcL : c ≤ L)
    (c0 : List (K0 × List Nat)) (c1 : List (K1 × List Nat))
    (h0 : Inv0 kv c c0) (h1 : Inv1 kv c L c1) (scope t e p : Nat) (d : List Nat) :
    twoTierHot kv c L c0 c1 scope t e p d = coldKV kv L p d := by
  have hsum : c + (L - c) = L := by omega
  have hsplit := span_add (fun l => kv l p d) 0 c (L - c)
  rw [hsum, Nat.zero_add] at hsplit
  unfold twoTierHot coldKV
  rw [frozen_part_eq kv c hf c0 h0, keyed_hot_eq_cold kv c L c1 h1, hsplit]

/-- **`k!` invariance.** Serving under one enrollment order equals cold recompute under any
permutation of it. -/
theorem two_tier_kv_perm (kv : KVLaw) (c L N : Nat) (hf : Frozen kv c) (hcL : c ≤ L)
    (c0 : List (K0 × List Nat)) (c1 : List (K1 × List Nat))
    (h0 : Inv0 kv c c0) (h1 : Inv1 kv c L c1) (scope t e p : Nat)
    (bank bank' tombs : List Nat) (hp : bank.Perm bank') :
    twoTierHot kv c L c0 c1 scope t e p (canon N bank tombs) =
      coldKV kv L p (canon N bank' tombs) := by
  rw [canon_perm N tombs hp]
  exact two_tier_kv_hot_eq_cold kv c L hf hcL c0 c1 h0 h1 scope t e p _

/-- **Zero ghost resurrection.** After `s` is tombstoned the hot path equals cold recompute
under a digest that excludes `s`, whatever entries filled before the excision remain. -/
theorem two_tier_post_excision_exact (kv : KVLaw) (c L N : Nat) (hf : Frozen kv c)
    (hcL : c ≤ L) (c0 : List (K0 × List Nat)) (c1 : List (K1 × List Nat))
    (h0 : Inv0 kv c c0) (h1 : Inv1 kv c L c1) (scope t e p : Nat)
    (bank tombs : List Nat) (s : Nat) (hs : s ∈ tombs) :
    twoTierHot kv c L c0 c1 scope t e p (canon N bank tombs) =
        coldKV kv L p (canon N bank tombs) ∧
      s ∉ canon N bank tombs :=
  ⟨two_tier_kv_hot_eq_cold kv c L hf hcL c0 c1 h0 h1 scope t e p _,
   canon_excludes_tomb N bank tombs s hs⟩

/-- Erasure purge: drop every plastic entry whose digest mentions `s`. -/
def purge (s : Nat) (c1 : List (K1 × List Nat)) : List (K1 × List Nat) :=
  c1.filter (fun e => !decide (s ∈ e.1.2.1))

theorem purge_erases (s : Nat) (c1 : List (K1 × List Nat)) :
    ∀ e ∈ purge s c1, s ∉ e.1.2.1 := by
  intro e he
  unfold purge at he
  rw [List.mem_filter] at he
  simpa using he.2

theorem purge_inv (kv : KVLaw) (c L : Nat) (c1 : List (K1 × List Nat)) (h1 : Inv1 kv c L c1)
    (s : Nat) : Inv1 kv c L (purge s c1) := by
  intro e he
  unfold purge at he
  rw [List.mem_filter] at he
  exact h1 e he.1

/-! ## §5. Fix B: tenant-scoped tiers (non-interference) -/

/-- **Non-interference.** Entries whose scope differs from the probe's, inserted anywhere,
change neither the value nor the hit/miss bit seen by the probe. With `sc = Prod.fst`
this covers tenant-scoped tier 0 and tier 1. -/
theorem scoped_noninterference {κ ν : Type} [DecidableEq κ] (sc : κ → Nat) (k : κ)
    (c o d : List (κ × ν)) (ho : ∀ e ∈ o, sc e.1 ≠ sc k) :
    look k (c ++ (o ++ d)) = look k (c ++ d) := by
  induction c with
  | nil =>
    simp only [List.nil_append]
    exact look_append_nomatch k o d (fun e he hek => ho e he (by rw [hek]))
  | cons e t ih =>
    obtain ⟨a, w⟩ := e
    by_cases ha : a = k
    · rw [List.cons_append, List.cons_append, look, ite_eq_left ha, look, ite_eq_left ha]
    · rw [List.cons_append, List.cons_append, look, ite_eq_right ha, look, ite_eq_right ha]
      exact ih

/-! ## §6. Cold-start in-flight load: TOCTOU obstruction and guarded commit -/

def erase' (s : Nat) : List Nat → List Nat
  | [] => []
  | x :: xs => if x = s then erase' s xs else x :: erase' s xs

theorem mem_erase' (s x : Nat) (l : List Nat) : x ∈ erase' s l ↔ x ∈ l ∧ x ≠ s := by
  induction l with
  | nil => simp [erase']
  | cons y ys ih =>
    by_cases hy : y = s
    · rw [erase', ite_eq_left hy, ih]
      constructor
      · intro ⟨h1, h2⟩; exact ⟨List.Mem.tail _ h1, h2⟩
      · intro ⟨h1, h2⟩
        rcases List.mem_cons.1 h1 with h1 | h1
        · exact absurd (h1.trans hy) h2
        · exact ⟨h1, h2⟩
    · rw [erase', ite_eq_right hy, List.mem_cons, List.mem_cons, ih]
      constructor
      · intro h
        rcases h with h | h
        · exact ⟨Or.inl h, by rw [h]; exact hy⟩
        · exact ⟨Or.inr h.1, h.2⟩
      · intro ⟨h1, h2⟩
        rcases h1 with h1 | h1
        · exact Or.inl h1
        · exact Or.inr ⟨h1, h2⟩

/-- Loader state: resident adapters, sticky tombstones (`C*`), loads in flight. -/
structure LState where
  cache : List Nat
  tombs : List Nat
  inflight : List Nat
deriving DecidableEq, Repr

inductive Op where
  | start (s : Nat)
  | finish (s : Nat)
  | excise (s : Nat)
deriving DecidableEq, Repr

/-- Naive loader: checks the tombstone when the H2D load starts, inserts when it lands. -/
def stepNaive (st : LState) : Op → LState
  | .start s => if s ∈ st.tombs then st else { st with inflight := s :: st.inflight }
  | .finish s => { st with cache := s :: st.cache }
  | .excise s => { st with tombs := s :: st.tombs, cache := erase' s st.cache }

def runNaive (st : LState) : List Op → LState
  | [] => st
  | op :: ops => runNaive (stepNaive st op) ops

/-- **Obstruction 4 (Claude F6-B8).** Load starts while 42 is live, the excise lands, the load
finishes: 42 is resident and tombstoned. -/
theorem naive_toctou_resurrection :
    42 ∈ (runNaive ⟨[], [], []⟩ [.start 42, .excise 42, .finish 42]).cache ∧
    42 ∈ (runNaive ⟨[], [], []⟩ [.start 42, .excise 42, .finish 42]).tombs := by
  decide

/-- **Obstruction (general).** For every state and every live skill, a start-time check alone
accepts the schedule `start, excise, finish`, which leaves the skill resident and tombstoned. -/
theorem naive_toctou_general (st : LState) (s : Nat) (hs : s ∉ st.tombs) :
    s ∈ (runNaive st [.start s, .excise s, .finish s]).cache ∧
    s ∈ (runNaive st [.start s, .excise s, .finish s]).tombs := by
  simp [runNaive, stepNaive, hs]

/-- Guarded loader. `start` is single-flight and refuses tombstoned skills; `finish` commits
only a load that is still in flight and re-checks sticky `C*` at commit; `excise` purges the
resident copy and cancels the in-flight load. One step = one critical section. -/
def stepGuard (st : LState) : Op → LState
  | .start s =>
    if s ∈ st.tombs ∨ s ∈ st.inflight then st else { st with inflight := s :: st.inflight }
  | .finish s =>
    if s ∈ st.inflight ∧ s ∉ st.tombs then
      { st with cache := s :: st.cache, inflight := erase' s st.inflight }
    else st
  | .excise s =>
    { st with tombs := s :: st.tombs, cache := erase' s st.cache,
              inflight := erase' s st.inflight }

def runGuard (st : LState) : List Op → LState
  | [] => st
  | op :: ops => runGuard (stepGuard st op) ops

/-- No resident skill is tombstoned. -/
def Inv (st : LState) : Prop := ∀ x ∈ st.cache, x ∉ st.tombs

theorem stepGuard_inv (st : LState) (op : Op) (h : Inv st) : Inv (stepGuard st op) := by
  cases op with
  | start s =>
    simp only [stepGuard]
    split
    · exact h
    · exact h
  | finish s =>
    simp only [stepGuard]
    split
    · next hs =>
      intro x hx
      rcases List.mem_cons.1 hx with hx | hx
      · subst hx; exact hs.2
      · exact h x hx
    · exact h
  | excise s =>
    intro x hx ht
    simp only [stepGuard] at hx ht
    rw [mem_erase'] at hx
    rcases List.mem_cons.1 ht with h1 | h1
    · exact hx.2 h1
    · exact h x hx.1 h1

/-- **Fix C: no resurrection under any interleaving** of starts, finishes and excises. -/
theorem runGuard_inv (ops : List Op) (st : LState) (h : Inv st) : Inv (runGuard st ops) := by
  induction ops generalizing st with
  | nil => exact h
  | cons op ops ih => exact ih _ (stepGuard_inv st op h)

theorem stepGuard_sticky (st : LState) (op : Op) (s : Nat) (h : s ∈ st.tombs) :
    s ∈ (stepGuard st op).tombs := by
  cases op with
  | start t => simp only [stepGuard]; split <;> exact h
  | finish t => simp only [stepGuard]; split <;> exact h
  | excise t => exact List.Mem.tail _ h

/-- **Fix C: sticky `C*`.** Tombstones never disappear under any interleaving. -/
theorem runGuard_sticky (ops : List Op) (st : LState) (s : Nat) (h : s ∈ st.tombs) :
    s ∈ (runGuard st ops).tombs := by
  induction ops generalizing st with
  | nil => exact h
  | cons op ops ih => exact ih _ (stepGuard_sticky st op s h)

/-- **Sharp commit rule (Upper == Lower).** For a load in flight, the guarded commit makes the
skill resident exactly when it is not tombstoned: it refuses every excised skill and no
other (no collateral refusal). -/
theorem guard_finish_iff (st : LState) (s : Nat) (h : Inv st) (hin : s ∈ st.inflight) :
    s ∈ (stepGuard st (.finish s)).cache ↔ s ∉ st.tombs := by
  constructor
  · intro hc ht
    simp only [stepGuard] at hc
    rw [ite_eq_right (fun hh => hh.2 ht)] at hc
    exact h s hc ht
  · intro ht
    simp only [stepGuard]
    rw [ite_eq_left ⟨hin, ht⟩]
    exact List.Mem.head _

/-- **Single-flight.** A second start of a skill already in flight is a no-op (one H2D load). -/
theorem singleflight_idem (st : LState) (s : Nat) (h : s ∈ st.inflight) :
    stepGuard st (.start s) = st := by
  simp only [stepGuard]
  rw [ite_eq_left (Or.inr h)]

/-! ## §7. Fix D: in-flight prefix-KV fills (TOCTOU on the plastic tier) -/

/-- A plastic-tier fill computed under digest `d` lands, or an excise lands. -/
inductive KOp where
  | fill (t : Nat) (d : List Nat) (e p : Nat)
  | excise (s : Nat)

structure KState where
  tombs : List Nat
  c1 : List (K1 × List Nat)

/-- Naive: fills land unconditionally, excise records the tombstone only. -/
def kStepNaive (kv : KVLaw) (c L : Nat) (st : KState) : KOp → KState
  | .fill t d e p => { st with c1 := fill1 kv c L st.c1 t d e p }
  | .excise s => { st with tombs := s :: st.tombs }

/-- Guarded: a fill whose digest mentions a tombstoned skill is dropped at commit; excise
purges every entry derived from the skill. -/
def kStepGuard (kv : KVLaw) (c L : Nat) (st : KState) : KOp → KState
  | .fill t d e p =>
    if d.any (fun s => decide (s ∈ st.tombs)) then st
    else { st with c1 := fill1 kv c L st.c1 t d e p }
  | .excise s => { tombs := s :: st.tombs, c1 := purge s st.c1 }

def runKGuard (kv : KVLaw) (c L : Nat) (st : KState) : List KOp → KState
  | [] => st
  | op :: ops => runKGuard kv c L (kStepGuard kv c L st op) ops

/-- Sound entries, and no entry derived from an excised skill (erasure). -/
def KInv (kv : KVLaw) (c L : Nat) (st : KState) : Prop :=
  Inv1 kv c L st.c1 ∧ ∀ e ∈ st.c1, ∀ s ∈ e.1.2.1, s ∉ st.tombs

theorem any_false_disjoint (d tombs : List Nat)
    (h : ¬ (d.any (fun s => decide (s ∈ tombs)) = true)) : ∀ s ∈ d, s ∉ tombs := by
  intro s hs ht
  apply h
  rw [List.any_eq_true]
  exact ⟨s, hs, by simp [ht]⟩

theorem kStepGuard_inv (kv : KVLaw) (c L : Nat) (st : KState) (op : KOp)
    (h : KInv kv c L st) : KInv kv c L (kStepGuard kv c L st op) := by
  cases op with
  | fill t d e p =>
    simp only [kStepGuard]
    split
    · exact h
    · next hany =>
      refine ⟨fill1_inv kv c L st.c1 h.1 t d e p, ?_⟩
      intro x hx s hs
      rcases List.mem_cons.1 hx with hx | hx
      · subst hx
        exact any_false_disjoint d st.tombs hany s hs
      · exact h.2 x hx s hs
  | excise s =>
    refine ⟨purge_inv kv c L st.c1 h.1 s, ?_⟩
    intro x hx y hy ht
    have hx1 : x ∈ purge s st.c1 := hx
    have hx2 : x ∈ st.c1 := (List.mem_filter.1 hx1).1
    have hsx : s ∉ x.1.2.1 := purge_erases s st.c1 x hx1
    have ht1 : y ∈ s :: st.tombs := ht
    rcases List.mem_cons.1 ht1 with ht2 | ht2
    · subst ht2; exact hsx hy
    · exact h.2 x hx2 y hy ht2

/-- **Fix D: interleaving-proof fills.** Under any interleaving of fills and excises the
plastic tier stays sound and holds nothing derived from an excised skill. -/
theorem runKGuard_inv (kv : KVLaw) (c L : Nat) (ops : List KOp) (st : KState)
    (h : KInv kv c L st) : KInv kv c L (runKGuard kv c L st ops) := by
  induction ops generalizing st with
  | nil => exact h
  | cons op ops ih => exact ih _ (kStepGuard_inv kv c L st op h)

/-- **Fix A + D together.** After any interleaving, from an empty plastic tier and any sound
frozen tier, the two-tier hot path equals cold recompute. -/
theorem runKGuard_hot_eq_cold (kv : KVLaw) (c L : Nat) (hf : Frozen kv c) (hcL : c ≤ L)
    (ops : List KOp) (tombs : List Nat) (c0 : List (K0 × List Nat)) (h0 : Inv0 kv c c0)
    (scope t e p : Nat) (d : List Nat) :
    twoTierHot kv c L c0 (runKGuard kv c L ⟨tombs, []⟩ ops).c1 scope t e p d =
      coldKV kv L p d := by
  have hk : KInv kv c L (runKGuard kv c L ⟨tombs, []⟩ ops) :=
    runKGuard_inv kv c L ops _ ⟨fun _ he => absurd he List.not_mem_nil,
      fun _ he => absurd he List.not_mem_nil⟩
  exact two_tier_kv_hot_eq_cold kv c L hf hcL c0 _ h0 hk.1 scope t e p d

/-- **Sharp fill commit (Upper == Lower).** A landing fill is stored iff its digest is
disjoint from the tombstones. -/
theorem kfill_commit_iff (kv : KVLaw) (c L : Nat) (st : KState) (t : Nat) (d : List Nat)
    (e p : Nat) :
    (kStepGuard kv c L st (.fill t d e p)).c1.length = st.c1.length + 1 ↔
      ∀ s ∈ d, s ∉ st.tombs := by
  simp only [kStepGuard]
  split
  · next hany =>
    constructor
    · intro hl; omega
    · intro hd
      exfalso
      rw [List.any_eq_true] at hany
      obtain ⟨s, hs, hst⟩ := hany
      exact hd s hs (by simpa using hst)
  · next hany =>
    constructor
    · intro _; exact any_false_disjoint d st.tombs hany
    · intro _; simp [fill1]

/-- Naive fills violate erasure: a fill computed before `excise 7` lands after it and stays
resident with a digest mentioning 7 (correctness holds only by the key; erasure fails). -/
theorem naive_kv_fill_retains_excised :
    (kStepNaive kvDemo 2 4 (kStepNaive kvDemo 2 4 ⟨[], []⟩ (.excise 7)) (.fill 1 [3, 7] 0 5)).c1
      = [((1, [3, 7], 0, 5), [982, 983])] ∧
    7 ∈ (kStepNaive kvDemo 2 4 (kStepNaive kvDemo 2 4 ⟨[], []⟩ (.excise 7))
          (.fill 1 [3, 7] 0 5)).tombs := by
  decide

/-! ## §8. Realizability witnesses (2 per fix) -/

/-- Pre-excision state of tenant 1: tier 0 and tier 1 filled under digest `[3, 7]`. -/
def c0Demo : List (K0 × List Nat) := fill0 kvDemo 2 [] 1 5 (canon 10 [7, 3] [])
def c1Demo : List (K1 × List Nat) := fill1 kvDemo 2 4 [] 1 (canon 10 [7, 3] []) 0 5

theorem c0Demo_inv : Inv0 kvDemo 2 c0Demo :=
  fill0_inv kvDemo 2 kvDemo_frozen [] (fun _ he => absurd he List.not_mem_nil) 1 5 _

theorem c1Demo_inv : Inv1 kvDemo 2 4 c1Demo :=
  fill1_inv kvDemo 2 4 [] (fun _ he => absurd he List.not_mem_nil) 1 _ 0 5

/-- **Witness A1.** The ghost scenario of `unscoped_kv_ghost_resurrection`, two-tier: after
`excise 7` (epoch 1) tenant 1 reuses frozen layers `[50, 51]`, misses the stale plastic entry,
and gets exact cold KV `[50, 51, 82, 83]`. -/
theorem witness_two_tier_1 :
    twoTierHot kvDemo 2 4 c0Demo c1Demo 1 1 1 5 (canon 10 [7, 3] [7]) =
      coldKV kvDemo 4 5 (canon 10 [7, 3] [7]) ∧
    twoTierHot kvDemo 2 4 c0Demo c1Demo 1 1 1 5 (canon 10 [7, 3] [7]) = [50, 51, 82, 83] ∧
    look ((1, 5) : K0) c0Demo = some [50, 51] := by
  refine ⟨two_tier_kv_hot_eq_cold kvDemo 2 4 kvDemo_frozen (by decide) c0Demo c1Demo
    c0Demo_inv c1Demo_inv 1 1 1 5 _, by decide, by decide⟩

/-- **Witness A2 (`k!`).** Enrollment orders `[3, 9]` and `[9, 3]` (9 excised) give the same
digest `[3]`; a plastic hit under one order equals cold recompute under the other. -/
theorem witness_two_tier_2 :
    canon 10 [3, 9] [9] = [3] ∧ canon 10 [9, 3] [9] = [3] ∧
    twoTierHot kvDemo 2 4 [] (fill1 kvDemo 2 4 [] 1 [3] 2 5) 1 1 2 5 (canon 10 [3, 9] [9]) =
      coldKV kvDemo 4 5 (canon 10 [9, 3] [9]) ∧
    coldKV kvDemo 4 5 (canon 10 [9, 3] [9]) = [50, 51, 82, 83] := by
  refine ⟨by decide, by decide, ?_, by decide⟩
  exact two_tier_kv_perm kvDemo 2 4 10 kvDemo_frozen (by decide) [] _
    (fun _ he => absurd he List.not_mem_nil)
    (fill1_inv kvDemo 2 4 [] (fun _ he => absurd he List.not_mem_nil) 1 [3] 2 5)
    1 1 2 5 [3, 9] [9, 3] [9] (List.Perm.swap 9 3 [])

/-- **Witness B1.** Tenant-scoped tier 0: tenant 2's probe for prefix 5 misses whether or not
tenant 1 filled it, so the hit bit carries nothing about tenant 1. -/
theorem witness_scoped_1 :
    look ((2, 5) : K0) (fill0 kvDemo 2 [] 1 5 (canon 10 [7, 3] [])) = none ∧
    look ((2, 5) : K0) ([] : List (K0 × List Nat)) = none := by
  decide

/-- **Witness B2.** Tenant-scoped tier 1: tenant 1's entry is invisible to tenant 2 even with
an identical digest, epoch and prefix; tenant 1 still hits its own entry. -/
theorem witness_scoped_2 :
    look ((2, [3, 7], 0, 5) : K1) c1Demo = none ∧
    look ((1, [3, 7], 0, 5) : K1) c1Demo = some [982, 983] := by
  decide

/-- **Witness C1.** The countermodel schedule under the guard: 42 is not resident, stays
tombstoned, and a restart is refused. -/
theorem witness_guard_1 :
    42 ∉ (runGuard ⟨[], [], []⟩ [.start 42, .excise 42, .finish 42, .start 42]).cache ∧
    42 ∈ (runGuard ⟨[], [], []⟩ [.start 42, .excise 42, .finish 42, .start 42]).tombs ∧
    42 ∉ (runGuard ⟨[], [], []⟩ [.start 42, .excise 42, .finish 42, .start 42]).inflight := by
  decide

/-- **Witness C2.** A herd on two skills with duplicate starts (single-flight) and skill 2
excised mid-flight: skill 1 still loads, skill 2 never becomes resident. -/
theorem witness_guard_2 :
    (runGuard ⟨[], [], []⟩
      [.start 1, .start 2, .start 1, .start 2, .finish 1, .excise 2, .finish 2, .start 2])
      = ⟨[1], [2], []⟩ := by
  decide

/-- **Witness D1.** A fill computed under `[3, 7]` that lands after `excise 7` is dropped,
while a fill under `[3]` is kept. -/
theorem witness_kfill_1 :
    (runKGuard kvDemo 2 4 ⟨[], []⟩ [.excise 7, .fill 1 [3, 7] 0 5, .fill 1 [3] 1 5]).c1 =
      [((1, [3], 1, 5), [82, 83])] := by
  decide

/-- **Witness D2.** A fill that lands before the excise is purged by it; the unrelated tenant
entry survives. -/
theorem witness_kfill_2 :
    (runKGuard kvDemo 2 4 ⟨[], []⟩ [.fill 1 [3, 7] 0 5, .fill 2 [3] 0 5, .excise 7]).c1 =
      [((2, [3], 0, 5), [82, 83])] ∧
    (runKGuard kvDemo 2 4 ⟨[], []⟩ [.fill 1 [3, 7] 0 5, .fill 2 [3] 0 5, .excise 7]).tombs =
      [7] := by
  decide

end V9M33

/-! ## Axiom audit -/
#print axioms V9M33.unscoped_kv_ghost_resurrection
#print axioms V9M33.cross_tenant_kv_bleed
#print axioms V9M33.naive_hot_ne_cold
#print axioms V9M33.shared_prefix_exact_iff
#print axioms V9M33.naive_exact_iff_frozen
#print axioms V9M33.cut_sharp
#print axioms V9M33.shared_frozen_probe
#print axioms V9M33.keyed_hot_eq_cold
#print axioms V9M33.two_tier_kv_hot_eq_cold
#print axioms V9M33.two_tier_kv_perm
#print axioms V9M33.two_tier_post_excision_exact
#print axioms V9M33.scoped_noninterference
#print axioms V9M33.naive_toctou_resurrection
#print axioms V9M33.naive_toctou_general
#print axioms V9M33.runGuard_inv
#print axioms V9M33.runGuard_sticky
#print axioms V9M33.guard_finish_iff
#print axioms V9M33.singleflight_idem
#print axioms V9M33.runKGuard_inv
#print axioms V9M33.runKGuard_hot_eq_cold
#print axioms V9M33.kfill_commit_iff
#print axioms V9M33.witness_two_tier_1
#print axioms V9M33.witness_two_tier_2
#print axioms V9M33.witness_scoped_1
#print axioms V9M33.witness_scoped_2
#print axioms V9M33.witness_guard_1
#print axioms V9M33.witness_guard_2
#print axioms V9M33.witness_kfill_1
#print axioms V9M33.witness_kfill_2
