import Init

/-!
# V9-M25 (Domain F5) — Non-Isometric Procrustes Obstruction (d₁ → d₂),
# Exact Cross-Trunk Replay Iff & Stateless `k!`-Invariant `D_audit` Recompiler

Stage-2 formal-verification miner 25 / 42 (Operation Frontier Drop-In, v9.0).
Pure `Init`, Lean 4.36.0, compiled with `-DwarningAsError=true`.
Zero proof holes, zero custom axioms, no kernel-bypassing evaluation,
no foreign implementations (see the `#print axioms` block at the end).

Fuses three Stage-1 seeds into one self-contained module:
* Claude F5-B1 (`procrustes_transport_obstruction`, `replay_exact_iff_factors`),
* Claude F5-B7 (`sequential_refit_order_countermodel`, `k!` order invariance),
* Track-B  F5-B01 (`non_isometric_procrustes_impossible`, `weight_only_migration_impossible`,
  `daudit_migration_hot_eq_cold`, `daudit_migration_sticky_tombstone`,
  `daudit_migration_order_invariant`), ported from Mathlib/ℝ to pure-`Init`/`Int`.

Layout:
* §1 Obstructions: no additive (linear, Procrustes, orthogonal) transport across a
  non-isometric warp; no affine read-out on an XOR re-encoding; no weight-only
  migration map when Trunk-1 weights collide; every linear `2 → 1` dimension drop
  merges two distinct Trunk-1 features; a naive `8192 → 4096` index fold blocks every
  read-out.
* §2 Sharp replay characterization (`Upper == Lower`): an exact read-out of the audited
  facts on a new trunk exists IFF that trunk separates target-distinct audited facts.
* §3 Stateless `D_audit` recompiler over trunk-agnostic UTF-8 `CanonicalFact` records:
  `Hot == Cold`, sticky `C*`, no over-deletion, `k!` order invariance; plus the naive
  enroll-only snapshot replay and stateful re-fit countermodels.
* §4 Concrete cross-dimension witnesses (`8192 → 4096` and `4096 → 8192`).

Scope (Proverbs 30): every statement is about the finite integer models defined in this
file. Nothing here proves anything about real transformer trunks, real-valued
Procrustes solvers, floating-point accumulation on GPUs, or the quality of a model
re-trained on a new trunk; those remain `[UNMEASURED - ABSTAIN]`.
-/

set_option autoImplicit false

namespace V9M25

/-! ## §1 Obstructions against naive cross-trunk drop-in -/

/-- Two-dimensional integer feature vectors. -/
abbrev V2 := Int × Int

/-- Vector addition on `V2`. -/
def vadd (u v : V2) : V2 := (u.1 + v.1, u.2 + v.2)

/-- Linear read-out score `⟨w, h⟩`. -/
def dot2 (w h : V2) : Int := w.1 * h.1 + w.2 * h.2

/-- Additive maps: every linear map, every orthogonal Procrustes rotation or reflection,
every least-squares or CCA alignment matrix restricted to these points is additive. -/
def Additive (T : V2 → V2) : Prop := ∀ u v : V2, T (vadd u v) = vadd (T u) (T v)

/-- Trunk-1 embeddings of four canonical facts. Note `h₁ 0 + h₁ 2 = 0`. -/
def trunk1Emb (i : Nat) : V2 :=
  if i = 0 then (1, 0) else if i = 1 then (0, 1) else if i = 2 then (-1, 0) else (0, -1)

/-- Trunk-2 embeddings of the SAME four facts after a non-isometric warp.
Note `h₂ 0 + h₂ 2 = (1, -1) ≠ 0`. -/
def trunk2Emb (i : Nat) : V2 :=
  if i = 0 then (1, 0) else if i = 1 then (0, 1) else if i = 2 then (0, -1) else (-1, 0)

/-- Signed canonical labels (`+1` for facts `0, 1`, `-1` for facts `2, 3`). -/
def factSign (i : Nat) : Int := if i < 2 then 1 else -1

/-- Both trunks are individually fine: the read-out `(1, 1)` re-compiled on EITHER trunk
classifies all four facts with positive margin. The barrier is transport, not capacity. -/
theorem both_trunks_recompile_exactly :
    (∀ i, i < 4 → 0 < factSign i * dot2 (1, 1) (trunk1Emb i)) ∧
    (∀ i, i < 4 → 0 < factSign i * dot2 (1, 1) (trunk2Emb i)) := by
  decide

/-- **OBSTRUCTION 1A (F5-B01). Non-isometric warp defeats every additive transport.**
No additive map (hence no linear map, no Procrustes / orthogonal matrix) sends the
Trunk-1 embeddings of the four facts to their Trunk-2 embeddings. -/
theorem non_isometric_procrustes_impossible :
    ¬ ∃ T : V2 → V2, Additive T ∧ ∀ i, i < 4 → T (trunk1Emb i) = trunk2Emb i := by
  intro ⟨T, hT, hmap⟩
  have hsum : vadd (trunk1Emb 0) (trunk1Emb 2) = (0, 0) := by decide
  have hzero : vadd ((0 : Int), (0 : Int)) (0, 0) = (0, 0) := by decide
  have ha : T (0, 0) = (1, -1) := by
    rw [← hsum, hT, hmap 0 (by decide), hmap 2 (by decide)]
    decide
  have hb := hT (0, 0) (0, 0)
  rw [hzero, ha] at hb
  exact absurd hb (by decide)

/-- Integer affine adapter on a 2-d representation (`score > 0` means class 1). -/
def affine2 (w1 w2 b x1 x2 : Int) : Int := w1 * x1 + w2 * x2 + b

/-- The Trunk-1 adapter `(1, 0, 0)` solves four facts `f0=(1,1) f1=(-1,-1) f2=(1,-1)
f3=(-1,1)` with targets `1, 0, 1, 0`. -/
theorem v1_adapter_solves :
    affine2 1 0 0 1 1 > 0 ∧ affine2 1 0 0 (-1) (-1) ≤ 0 ∧
    affine2 1 0 0 1 (-1) > 0 ∧ affine2 1 0 0 (-1) 1 ≤ 0 := by
  unfold affine2; omega

/-- **OBSTRUCTION 1B (Claude F5-B1).** Trunk 2 re-encodes the same facts bijectively as
`f0↦(1,-1) f1↦(1,1) f2↦(-1,1) f3↦(-1,-1)` (an XOR layout). Every adapter obtained by
pushing a Trunk-1 affine adapter through an affine alignment is affine in Trunk-2
coordinates, and NO integer affine adapter reproduces the targets there. -/
theorem xor_reencode_affine_readout_impossible (w1 w2 b : Int) :
    ¬ (affine2 w1 w2 b 1 (-1) > 0 ∧ affine2 w1 w2 b 1 1 ≤ 0 ∧
       affine2 w1 w2 b (-1) 1 > 0 ∧ affine2 w1 w2 b (-1) (-1) ≤ 0) := by
  unfold affine2; omega

/-- **OBSTRUCTION 1C (F5-B01). Weight-only migration impossibility.** If two different
`D_audit` contents compile to the same Trunk-1 weights but need different Trunk-2
weights, then NO function of the Trunk-1 weights alone (linear, Procrustes, optimal
transport, or any nonlinear map, for any `d₁`, `d₂`) recovers both Trunk-2 adapters. -/
theorem weight_only_migration_impossible {α W1 W2 : Type}
    (compile1 : α → W1) (compile2 : α → W2) (FA FB : α)
    (hCollide1 : compile1 FA = compile1 FB) (hDiverge2 : compile2 FA ≠ compile2 FB) :
    ¬ ∃ Φ : W1 → W2, Φ (compile1 FA) = compile2 FA ∧ Φ (compile1 FB) = compile2 FB := by
  intro ⟨Φ, hA, hB⟩
  apply hDiverge2
  rw [← hA, ← hB, hCollide1]

/-- Every integer linear functional on `ℤ²` (a dimension drop `d₁ = 2 → d₂ = 1`) has a
nonzero kernel vector. -/
theorem linear_dim_drop_kernel (a b : Int) :
    ∃ x y : Int, (x ≠ 0 ∨ y ≠ 0) ∧ a * x + b * y = 0 := by
  by_cases hb : b = 0
  · refine ⟨0, 1, Or.inr (by decide), ?_⟩
    subst hb
    omega
  · refine ⟨b, -a, Or.inl hb, ?_⟩
    rw [Int.mul_neg, Int.mul_comm b a]
    omega

/-- **OBSTRUCTION 1D (`d₁ > d₂`).** Every linear projection `ℤ² → ℤ` merges two distinct
Trunk-1 feature vectors; if they carry target-distinct facts, no read-out survives
(see `merge_blocks_every_readout`). -/
theorem linear_dim_drop_merges (a b : Int) :
    ∃ u v : V2, u ≠ v ∧ a * u.1 + b * u.2 = a * v.1 + b * v.2 := by
  obtain ⟨x, y, hne, hk⟩ := linear_dim_drop_kernel a b
  refine ⟨(0, 0), (x, y), ?_, ?_⟩
  · intro h
    injection h with h1 h2
    rcases hne with hx | hy
    · exact hx h1.symm
    · exact hy h2.symm
  · show a * 0 + b * 0 = a * x + b * y
    omega

/-- **Lower-bound wall.** If a trunk merges two audited facts whose canonical targets
differ, NO read-out on that trunk (of any form) reproduces the audited facts. -/
theorem merge_blocks_every_readout {α β γ : Type} (facts : List α) (h : α → β)
    (tgt : α → γ) (a b : α) (ha : a ∈ facts) (hb : b ∈ facts) (hab : h a = h b)
    (hne : tgt a ≠ tgt b) :
    ¬ ∃ g : β → γ, ∀ x ∈ facts, g (h x) = tgt x := by
  intro ⟨g, hg⟩
  apply hne
  rw [← hg a ha, ← hg b hb, hab]

/-! ## §2 Sharp cross-trunk replay characterization (`Upper == Lower`) -/

/-- `D_audit` replay read-out: re-fit from canonical facts against the NEW trunk's
representation, keyed by the canonical fact, never by Trunk-1 weights. -/
def replayFit {α β γ : Type} [DecidableEq β] (facts : List α) (h : α → β)
    (tgt : α → γ) (dflt : γ) (v : β) : γ :=
  ((facts.find? (fun x => decide (h x = v))).map tgt).getD dflt

/-- The new trunk does not merge two audited facts whose canonical targets differ. -/
def Factors {α β γ : Type} (facts : List α) (h : α → β) (tgt : α → γ) : Prop :=
  ∀ a ∈ facts, ∀ b ∈ facts, h a = h b → tgt a = tgt b

/-- **FIX 2 (sharp iff).** Zero-loss migration of the audited canonical facts onto a new
trunk `h` is possible IFF `h` separates target-distinct audited facts; when it does,
`replayFit` is such a read-out. No assumption relating `d₂` to `d₁`. -/
theorem replay_exact_iff_factors {α β γ : Type} [DecidableEq β] (facts : List α)
    (h : α → β) (tgt : α → γ) (dflt : γ) :
    (∃ g : β → γ, ∀ x ∈ facts, g (h x) = tgt x) ↔ Factors facts h tgt := by
  constructor
  · rintro ⟨g, hg⟩ a ha b hb hab
    rw [← hg a ha, ← hg b hb, hab]
  · intro hf
    refine ⟨replayFit facts h tgt dflt, ?_⟩
    intro x hx
    unfold replayFit
    have hsome : (facts.find? (fun y => decide (h y = h x))).isSome := by
      rw [List.find?_isSome]
      exact ⟨x, hx, by simp⟩
    obtain ⟨y, hy⟩ := Option.isSome_iff_exists.mp hsome
    have hyMem : y ∈ facts := List.mem_of_find?_eq_some hy
    have hyx : h y = h x := by simpa using List.find?_some hy
    rw [hy]
    exact hf y hyMem x hx hyx

/-- `Factors` is literally "the trunk separates target-distinct audited facts". -/
theorem factors_iff_separates {α β γ : Type} [DecidableEq γ] (facts : List α)
    (h : α → β) (tgt : α → γ) :
    Factors facts h tgt ↔ ∀ a ∈ facts, ∀ b ∈ facts, tgt a ≠ tgt b → h a ≠ h b := by
  constructor
  · intro hf a ha b hb hne hab
    exact hne (hf a ha b hb hab)
  · intro hs a ha b hb hab
    exact Decidable.byContradiction (fun hne => hs a ha b hb hne hab)

/-- Canonical targets of four facts. -/
def tgt4 (f : Nat) : Nat := if f = 0 ∨ f = 2 then 1 else 0

/-- Trunk 2 in two dimensions (the XOR re-encoding of §1). -/
def h2D (f : Nat) : Int × Int :=
  if f = 0 then (1, -1) else if f = 1 then (1, 1) else if f = 2 then (-1, 1) else (-1, -1)

/-- Trunk 2' in THREE dimensions (`d₂ = 3 ≠ d₁ = 2`). -/
def h3D (f : Nat) : Int × Int × Int :=
  if f = 0 then (0, 1, 7) else if f = 1 then (2, 0, 7) else if f = 2 then (0, 0, 5) else (1, 1, 1)

/-- Sparse integer feature vectors `[(index, value)]`. -/
abbrev Sparse := List (Nat × Int)

/-- Trunk 1 at `d₁ = 8192` (sparse; every fact has its own coordinate). -/
def h8192 (f : Nat) : Sparse :=
  [(if f = 0 then 0 else if f = 1 then 4096 else if f = 2 then 1 else 4097, 1)]

/-- Naive weight-only dimension drop `8192 → 4096`: fold indices modulo `4096`. -/
def foldTo4096 (v : Sparse) : Sparse := v.map (fun p => (p.1 % 4096, p.2))

/-- Genuine Trunk 2 at `d₂ = 4096` (sparse). -/
def h4096 (f : Nat) : Sparse := [(f * 1031 % 4096, 1), (4095, (f : Int) + 1)]

/-- Witness 1 for FIX 2: replay is exact on the XOR re-encoding where every affine
transport fails (`d₁ = d₂ = 2`, non-isometric). -/
theorem replay_witness_2d :
    ([0, 1, 2, 3].all fun x => replayFit [0, 1, 2, 3] h2D tgt4 0 (h2D x) == tgt4 x) = true := by
  decide

/-- Witness 2 for FIX 2: replay is exact onto a trunk of a different dimension
(`d₁ = 2 → d₂ = 3`). -/
theorem replay_witness_3d :
    ([0, 1, 2, 3].all fun x => replayFit [0, 1, 2, 3] h3D tgt4 0 (h3D x) == tgt4 x) = true := by
  decide

/-- Witness 3 for FIX 2: replay is exact onto the genuine `d₂ = 4096` trunk, and every
feature index is in range. -/
theorem replay_witness_8192_to_4096 :
    ([0, 1, 2, 3].all fun x => replayFit [0, 1, 2, 3] h4096 tgt4 0 (h4096 x) == tgt4 x) = true ∧
    ([0, 1, 2, 3].all fun x => (h4096 x).all fun p => decide (p.1 < 4096)) = true ∧
    ([0, 1, 2, 3].all fun x => (h8192 x).all fun p => decide (p.1 < 8192)) = true := by
  decide

/-- Countermodel for FIX 2: the naive `8192 → 4096` index fold merges facts `0` and `1`
(targets `1` vs `0`), so no read-out of any form exists on the folded features. -/
theorem naive_fold_8192_to_4096_blocked :
    ¬ ∃ g : Sparse → Nat, ∀ x ∈ [0, 1, 2, 3], g (foldTo4096 (h8192 x)) = tgt4 x :=
  merge_blocks_every_readout [0, 1, 2, 3] (fun x => foldTo4096 (h8192 x)) tgt4 0 1
    (by decide) (by decide) (by decide) (by decide)

/-- A collapsing trunk that merges facts `0` and `1` (targets differ). -/
def hCollapse (f : Nat) : Int := if f = 0 ∨ f = 1 then 0 else (f : Int)

/-- Countermodel for FIX 2 via the iff: a collapsing trunk has no exact read-out. -/
theorem collapse_blocks_every_readout :
    ¬ ∃ g : Int → Nat, ∀ x ∈ [0, 1, 2, 3], g (hCollapse x) = tgt4 x := by
  rw [replay_exact_iff_factors [0, 1, 2, 3] hCollapse tgt4 0]
  intro hf
  have := hf 0 (by decide) 1 (by decide) (by decide)
  revert this
  decide

/-! ## §3 Stateless trunk-agnostic `D_audit` recompiler -/

/-- Trunk-agnostic canonical `D_audit` fact: id, UTF-8 bytes, target class. No weights. -/
structure CanonicalFact where
  factId : Nat
  utf8 : List Nat
  target : Nat
  deriving DecidableEq, Repr

/-- Append-only `D_audit` lifecycle events (trunk-independent). -/
inductive AuditEvent where
  | enroll (tenantId : Nat) (fact : CanonicalFact)
  | tombstone (tenantId : Nat)
  deriving DecidableEq, Repr

/-- Sticky `C*`: once `tid` is tombstoned anywhere in `τ`, it is tombstoned. -/
def isTombstoned (τ : List AuditEvent) (tid : Nat) : Bool :=
  τ.any (fun e => match e with | .tombstone t => t == tid | _ => false)

/-- Live (never-tombstoned) canonical entries of `τ`. -/
def liveAuditFacts (τ : List AuditEvent) : List (Nat × CanonicalFact) :=
  τ.filterMap (fun e => match e with
    | .enroll tid f => if isTombstoned τ tid then none else some (tid, f)
    | .tombstone _ => none)

/-- A frozen target trunk `W_base^(m)` of hidden dimension `d`. -/
structure FrozenTrunk (d : Nat) where
  trunkDigest : Nat
  embedFact : CanonicalFact → Fin d → Int

/-- Replay compiler into additive sufficient statistics on `ℤ^d`. -/
def compileFactsToTrunk {d : Nat} (M : FrozenTrunk d) :
    List (Nat × CanonicalFact) → Fin d → Int
  | [] => fun _ => 0
  | p :: rest => fun j => M.embedFact p.2 j + compileFactsToTrunk M rest j

/-- Compile a whole `D_audit` event log directly onto target trunk `M`. -/
def migrateAuditToTrunk {d : Nat} (M : FrozenTrunk d) (τ : List AuditEvent) : Fin d → Int :=
  compileFactsToTrunk M (liveAuditFacts τ)

/-- Cold trace: enrollments of the surviving entries only. -/
def coldAuditTrace (L : List (Nat × CanonicalFact)) : List AuditEvent :=
  L.map (fun p => AuditEvent.enroll p.1 p.2)

/-- A cold trace contains no tombstones. -/
theorem isTombstoned_coldAuditTrace (L : List (Nat × CanonicalFact)) (tid : Nat) :
    isTombstoned (coldAuditTrace L) tid = false := by
  induction L with
  | nil => rfl
  | cons p ps ih =>
    simp only [coldAuditTrace, List.map_cons, isTombstoned, List.any_cons, Bool.false_or]
    exact ih

/-- Replaying a cold trace returns exactly its entries. -/
theorem liveAuditFacts_coldAuditTrace (L : List (Nat × CanonicalFact)) :
    liveAuditFacts (coldAuditTrace L) = L := by
  have h : ∀ xs : List (Nat × CanonicalFact),
      (coldAuditTrace xs).filterMap (fun e => match e with
        | .enroll tid f => if isTombstoned (coldAuditTrace L) tid then none else some (tid, f)
        | .tombstone _ => none) = xs := by
    intro xs
    induction xs with
    | nil => rfl
    | cons p ps ih =>
      have hstep : coldAuditTrace (p :: ps) = AuditEvent.enroll p.1 p.2 :: coldAuditTrace ps := rfl
      rw [hstep, List.filterMap_cons]
      simp only [isTombstoned_coldAuditTrace L p.1, Bool.false_eq_true, ↓reduceIte, ih]
  exact h L

/-- **FIX 3A. `Hot == Cold` (`DelSHA == 0`) on any target trunk of any dimension.**
Migrating the hot `D_audit` trace onto `M₂` equals compiling the cold trace of the
survivors on `M₂`. Trunk-1 weights are never read. -/
theorem daudit_migration_hot_eq_cold {d₂ : Nat} (M₂ : FrozenTrunk d₂) (τ : List AuditEvent) :
    migrateAuditToTrunk M₂ τ = migrateAuditToTrunk M₂ (coldAuditTrace (liveAuditFacts τ)) := by
  unfold migrateAuditToTrunk
  rw [liveAuditFacts_coldAuditTrace]

/-- Membership form of sticky `C*`. -/
theorem mem_of_isTombstoned (τ : List AuditEvent) (tid : Nat)
    (h : isTombstoned τ tid = true) : AuditEvent.tombstone tid ∈ τ := by
  unfold isTombstoned at h
  rw [List.any_eq_true] at h
  obtain ⟨e, he, hm⟩ := h
  cases e with
  | enroll t f => simp at hm
  | tombstone t =>
    have ht : t = tid := by simpa using hm
    subst ht
    exact he

/-- **FIX 3B. Sticky `C*` anti-resurrection across trunk upgrades.** If `tid` was
tombstoned anywhere in `τ`, no entry of `tid` survives in `τ ++ extra`, even when a stale
Trunk-1 snapshot re-enrolls `tid` inside `extra`. -/
theorem daudit_migration_sticky_tombstone (τ extra : List AuditEvent) (tid : Nat)
    (hTomb : AuditEvent.tombstone tid ∈ τ) :
    ∀ p ∈ liveAuditFacts (τ ++ extra), p.1 ≠ tid := by
  intro p hp hEq
  have ht : isTombstoned (τ ++ extra) tid = true := by
    unfold isTombstoned
    rw [List.any_eq_true]
    exact ⟨AuditEvent.tombstone tid, List.mem_append.mpr (Or.inl hTomb), by simp⟩
  unfold liveAuditFacts at hp
  rw [List.mem_filterMap] at hp
  rcases hp with ⟨e, _, he⟩
  cases e with
  | tombstone t => simp at he
  | enroll t f =>
    by_cases hbt : isTombstoned (τ ++ extra) t = true
    · simp [hbt] at he
    · simp [hbt] at he
      subst he
      simp only at hEq
      subst hEq
      exact hbt ht

/-- **FIX 3B' (matching lower side: no over-deletion).** An enrolled entry whose tenant
was never tombstoned (e.g. a reserved `SAFETY` tenant) always survives migration. -/
theorem daudit_migration_live_retained (τ : List AuditEvent) (tid : Nat) (f : CanonicalFact)
    (hE : AuditEvent.enroll tid f ∈ τ) (hT : AuditEvent.tombstone tid ∉ τ) :
    (tid, f) ∈ liveAuditFacts τ := by
  have hf : isTombstoned τ tid = false := by
    cases hb : isTombstoned τ tid with
    | false => rfl
    | true => exact absurd (mem_of_isTombstoned τ tid hb) hT
  unfold liveAuditFacts
  rw [List.mem_filterMap]
  exact ⟨AuditEvent.enroll tid f, hE, by simp [hf]⟩

/-- **FIX 3C. `k!` order invariance on any target dimension `d₂`.** -/
theorem daudit_migration_order_invariant {d₂ : Nat} (M₂ : FrozenTrunk d₂)
    {L₁ L₂ : List (Nat × CanonicalFact)} (hp : L₁.Perm L₂) :
    compileFactsToTrunk M₂ L₁ = compileFactsToTrunk M₂ L₂ := by
  induction hp with
  | nil => rfl
  | cons x _ ih =>
    funext j
    simp only [compileFactsToTrunk, ih]
  | swap x y rest =>
    funext j
    simp only [compileFactsToTrunk]
    omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- **FIX 3C' (`k!` on cold enrollment logs).** Any reordering of the cold enrollment
log migrates to the identical target statistics. -/
theorem daudit_migration_k_factorial {d₂ : Nat} (M₂ : FrozenTrunk d₂)
    {L₁ L₂ : List (Nat × CanonicalFact)} (hp : L₁.Perm L₂) :
    migrateAuditToTrunk M₂ (coldAuditTrace L₁) = migrateAuditToTrunk M₂ (coldAuditTrace L₂) := by
  unfold migrateAuditToTrunk
  rw [liveAuditFacts_coldAuditTrace, liveAuditFacts_coldAuditTrace]
  exact daudit_migration_order_invariant M₂ hp

/-- Naive migration: replay only the enrollment events of a Trunk-1 snapshot. -/
def naiveEnrollOnlyReplay (τ : List AuditEvent) : List (Nat × CanonicalFact) :=
  τ.filterMap (fun e => match e with
    | .enroll tid f => some (tid, f)
    | .tombstone _ => none)

/-- Stateful sequential re-fit with a saturating step (clipping, early stop, warmup). -/
def satStep (cap : Int) (s x : Int) : Int := min cap (s + x)

/-- **Countermodel (Claude F5-B7).** Two orders of the same two audited facts give
different re-compiled states under a stateful re-fit. -/
theorem sequential_refit_order_countermodel :
    [5, -3].foldl (satStep 4) 0 = 1 ∧ [-3, 5].foldl (satStep 4) 0 = 2 := by decide

/-! ## §4 Concrete cross-dimension realizability witnesses -/

/-- `"Jubilee"` as UTF-8. -/
def factA : CanonicalFact := ⟨1, [74, 117, 98, 105, 108, 101, 101], 1⟩
/-- `"café"` as UTF-8 (two-byte `é`). -/
def factB : CanonicalFact := ⟨2, [99, 97, 102, 195, 169], 0⟩
/-- `"שלום"` as UTF-8 (two-byte Hebrew letters). -/
def factC : CanonicalFact := ⟨3, [215, 169, 215, 156, 215, 149, 215, 157], 2⟩
/-- `"SAFE"` as UTF-8. -/
def factD : CanonicalFact := ⟨4, [83, 65, 70, 69], 1⟩

/-- Deterministic target trunk of dimension `d`: one salted coordinate per fact
(`target + 1`) plus a shared coordinate carrying the UTF-8 byte length. -/
def saltTrunk (d salt : Nat) : FrozenTrunk d where
  trunkDigest := salt
  embedFact f j :=
    if j.val = f.factId * salt % d then (f.target : Int) + 1
    else if j.val + 1 = d then (f.utf8.length : Int) else 0

/-- Target trunk `d₂ = 4096`. -/
def trunk4096 : FrozenTrunk 4096 := saltTrunk 4096 1031
/-- Target trunk `d₂ = 8192`. -/
def trunk8192 : FrozenTrunk 8192 := saltTrunk 8192 2053

/-- Source trunk `d₁ = 8192` whose compiled weights only see the target class. -/
def trunkW1 : FrozenTrunk 8192 where
  trunkDigest := 1
  embedFact f j := if j.val = 0 then (f.target : Int) else 0

/-- Hot trace for witness A (`d₁ = 8192 → d₂ = 4096`): tenant 10 is tombstoned and a
stale snapshot then re-enrolls it. -/
def traceA : List AuditEvent :=
  [.enroll 10 factA, .enroll 20 factB, .tombstone 10, .enroll 10 factA, .enroll 30 factC]

/-- Hot trace for witness B (`d₁ = 4096 → d₂ = 8192`). -/
def traceB : List AuditEvent :=
  [.enroll 7 factC, .enroll 8 factD, .tombstone 7, .enroll 11 factB, .enroll 7 factC]

/-- Weight-only witness (`d₁ = 8192 → d₂ = 4096`): `{A, B}` and `{D}` compile to the same
Trunk-1 weights but different Trunk-2 weights, so no weight-only map migrates both. -/
theorem weight_only_witness_8192_to_4096 :
    compileFactsToTrunk trunkW1 [(10, factA), (20, factB)] =
      compileFactsToTrunk trunkW1 [(40, factD)] ∧
    compileFactsToTrunk trunk4096 [(10, factA), (20, factB)] ≠
      compileFactsToTrunk trunk4096 [(40, factD)] ∧
    ¬ ∃ Φ : (Fin 8192 → Int) → (Fin 4096 → Int),
      Φ (compileFactsToTrunk trunkW1 [(10, factA), (20, factB)]) =
        compileFactsToTrunk trunk4096 [(10, factA), (20, factB)] ∧
      Φ (compileFactsToTrunk trunkW1 [(40, factD)]) =
        compileFactsToTrunk trunk4096 [(40, factD)] := by
  have h1 : compileFactsToTrunk trunkW1 [(10, factA), (20, factB)] =
      compileFactsToTrunk trunkW1 [(40, factD)] := by
    funext j
    simp [compileFactsToTrunk, trunkW1, factA, factB, factD]
  have h2 : compileFactsToTrunk trunk4096 [(10, factA), (20, factB)] ≠
      compileFactsToTrunk trunk4096 [(40, factD)] := by
    intro h
    have hc := congrFun h ⟨4095, by decide⟩
    revert hc
    decide
  exact ⟨h1, h2, weight_only_migration_impossible
    (fun L => compileFactsToTrunk trunkW1 L) (fun L => compileFactsToTrunk trunk4096 L)
    [(10, factA), (20, factB)] [(40, factD)] h1 h2⟩

/-- Live entries of witness A (sticky `C*` blocks the stale re-enrollment of 10). -/
theorem witnessA_live : liveAuditFacts traceA = [(20, factB), (30, factC)] := by decide

/-- Live entries of witness B. -/
theorem witnessB_live : liveAuditFacts traceB = [(8, factD), (11, factB)] := by decide

/-- Naive enroll-only snapshot replay resurrects the tombstoned tenant 10 in witness A,
while the `D_audit` recompiler does not. -/
theorem naive_snapshot_replay_resurrects :
    (10, factA) ∈ naiveEnrollOnlyReplay traceA ∧ (10, factA) ∉ liveAuditFacts traceA := by
  decide

/-- **Witness A (`d₁ = 8192 → d₂ = 4096`)** for FIX 3A / 3B / 3C: `Hot == Cold`, both
cold orders agree (`k!`), tombstoned tenant 10 is absent, and the compiled coordinates
are exactly `0, 1, 3, 13`. -/
theorem witnessA_cross_dim_8192_to_4096 :
    migrateAuditToTrunk trunk4096 traceA =
      migrateAuditToTrunk trunk4096 (coldAuditTrace [(20, factB), (30, factC)]) ∧
    migrateAuditToTrunk trunk4096 traceA =
      migrateAuditToTrunk trunk4096 (coldAuditTrace [(30, factC), (20, factB)]) ∧
    (∀ p ∈ liveAuditFacts traceA, p.1 ≠ 10) ∧
    migrateAuditToTrunk trunk4096 traceA ⟨1031, by decide⟩ = 0 ∧
    migrateAuditToTrunk trunk4096 traceA ⟨2062, by decide⟩ = 1 ∧
    migrateAuditToTrunk trunk4096 traceA ⟨3093, by decide⟩ = 3 ∧
    migrateAuditToTrunk trunk4096 traceA ⟨4095, by decide⟩ = 13 := by
  have hHC := daudit_migration_hot_eq_cold trunk4096 traceA
  rw [witnessA_live] at hHC
  refine ⟨hHC, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hHC]
    exact daudit_migration_k_factorial trunk4096 (List.Perm.swap _ _ _)
  · have hs := daudit_migration_sticky_tombstone traceA [] 10 (by decide)
    rw [List.append_nil] at hs
    exact hs
  all_goals
    unfold migrateAuditToTrunk
    rw [witnessA_live]
    decide

/-- **Witness B (`d₁ = 4096 → d₂ = 8192`)** for FIX 3A / 3B / 3C: `Hot == Cold`, both cold
orders agree, tenant 7 stays tombstoned despite re-enrollment, the never-tombstoned
`SAFETY` fact (tenant 8) is retained, and the coordinates are exactly `2, 1, 0, 9`. -/
theorem witnessB_cross_dim_4096_to_8192 :
    migrateAuditToTrunk trunk8192 traceB =
      migrateAuditToTrunk trunk8192 (coldAuditTrace [(8, factD), (11, factB)]) ∧
    migrateAuditToTrunk trunk8192 traceB =
      migrateAuditToTrunk trunk8192 (coldAuditTrace [(11, factB), (8, factD)]) ∧
    (∀ p ∈ liveAuditFacts traceB, p.1 ≠ 7) ∧
    (8, factD) ∈ liveAuditFacts traceB ∧
    migrateAuditToTrunk trunk8192 traceB ⟨20, by decide⟩ = 2 ∧
    migrateAuditToTrunk trunk8192 traceB ⟨4106, by decide⟩ = 1 ∧
    migrateAuditToTrunk trunk8192 traceB ⟨6159, by decide⟩ = 0 ∧
    migrateAuditToTrunk trunk8192 traceB ⟨8191, by decide⟩ = 9 := by
  have hHC := daudit_migration_hot_eq_cold trunk8192 traceB
  rw [witnessB_live] at hHC
  refine ⟨hHC, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hHC]
    exact daudit_migration_k_factorial trunk8192 (List.Perm.swap _ _ _)
  · have hs := daudit_migration_sticky_tombstone traceB [] 7 (by decide)
    rw [List.append_nil] at hs
    exact hs
  · exact daudit_migration_live_retained traceB 8 factD (by decide) (by decide)
  all_goals
    unfold migrateAuditToTrunk
    rw [witnessB_live]
    decide

end V9M25

/-! ## Axiom audit -/

#print axioms V9M25.both_trunks_recompile_exactly
#print axioms V9M25.non_isometric_procrustes_impossible
#print axioms V9M25.v1_adapter_solves
#print axioms V9M25.xor_reencode_affine_readout_impossible
#print axioms V9M25.weight_only_migration_impossible
#print axioms V9M25.linear_dim_drop_kernel
#print axioms V9M25.linear_dim_drop_merges
#print axioms V9M25.merge_blocks_every_readout
#print axioms V9M25.replay_exact_iff_factors
#print axioms V9M25.factors_iff_separates
#print axioms V9M25.replay_witness_2d
#print axioms V9M25.replay_witness_3d
#print axioms V9M25.replay_witness_8192_to_4096
#print axioms V9M25.naive_fold_8192_to_4096_blocked
#print axioms V9M25.collapse_blocks_every_readout
#print axioms V9M25.isTombstoned_coldAuditTrace
#print axioms V9M25.liveAuditFacts_coldAuditTrace
#print axioms V9M25.daudit_migration_hot_eq_cold
#print axioms V9M25.mem_of_isTombstoned
#print axioms V9M25.daudit_migration_sticky_tombstone
#print axioms V9M25.daudit_migration_live_retained
#print axioms V9M25.daudit_migration_order_invariant
#print axioms V9M25.daudit_migration_k_factorial
#print axioms V9M25.sequential_refit_order_countermodel
#print axioms V9M25.weight_only_witness_8192_to_4096
#print axioms V9M25.witnessA_live
#print axioms V9M25.witnessB_live
#print axioms V9M25.naive_snapshot_replay_resurrects
#print axioms V9M25.witnessA_cross_dim_8192_to_4096
#print axioms V9M25.witnessB_cross_dim_4096_to_8192
