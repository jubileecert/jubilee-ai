/-
  V9-M35 (Claude 18/21) · Stage-2 Formal Verification Miner 35/42 · Domain F6
  Individual / Cohort Auto-Retiring Rényi Filter (DelSHA == 0) and
  O(1) 8-Byte Epoch-Watermark Sticky C* Compaction at K = 1M.

  Unifies Claude Stage-1 barrier F6-B9 (global Rényi odometer starvation) and
  Track-B Stage-1 barrier F6-B07 (global odometer cross-tenant halt + unbounded sticky
  C* tombstone memory / hashing DoS).

  Pure `Init` (no Mathlib, no Std). Lean 4.36.0, compiled with `-DwarningAsError=true`.
  No proof holes, no custom axioms, no compiler-trust or code-substitution attributes.
  The axiom audit at the end of the file lists every kernel axiom each headline uses.

  Units. Rényi spend is counted in exact integer micro-units of `mu^2` at scale 10^4,
  matching the defaults of `ReversibleDPSufficientStatBank`:
    `mu_release = 0.11`  ->  step `c = 121`
    `renyi_mu_sq_cap = 0.055`  ->  cap `C = 550`
  so a tenant can join exactly `550 / 121 = 4` releases.

  Map of the file.
    Part A  Obstruction: the shipped global odometer (`release_private_ridge` loop)
            `globalOK_iff`, `global_run_frozen`, `global_zero_releases`,
            `global_filter_starvation`, `global_starvation_fresh_cotenants`.
    Part B  Fix 1: individual / cohort auto-retiring filter
            `indiv_cap_safe`, `fresh_tenant_participates`, `indivCharge_eq_iff`,
            `indiv_agrees_with_global`, `indivStep_perm`, `runOne_exact`,
            `runOne_retired_sticky`, `indiv_no_starvation_fresh_cotenants`.
    Part C  Fix 1 (ledger side): exact retirement view, `retired_view_delsha_zero`,
            `cold_view_perm_invariant`, `safety_veto_charges_nobody`.
    Part D  Obstruction: explicit tombstone list (`EliasFanoZone1Vault`)
            `bounded_tombstone_dos`, `naive_memory_linear`, `naive_drop_resurrects`.
    Part E  Fix 2: O(1) epoch-watermark compaction
            `epoch_watermark_compaction_sticky`, `compact_sticky`, `sticky_forever`,
            `compact_preserves_iff` (Upper == Lower), `compact_compose`,
            `compaction_order_invariant`, `compact_all_below_empty`,
            `watermark_fits_8_bytes`, `retired_cohort_compaction_exact`.
-/
set_option autoImplicit false

namespace V9M35

/-! ## Part A. Obstruction: the global Rényi odometer -/

/-- `true` iff every live tenant can absorb one more release of cost `c` under cap `C`.
This is the shipped check: one tenant over the cap makes the whole release abstain. -/
def globalOK (C c : Nat) : List Nat → Bool
  | [] => true
  | s :: ss => decide (s + c ≤ C) && globalOK C c ss

/-- Charge every live tenant one release. -/
def chargeAll (c : Nat) : List Nat → List Nat
  | [] => []
  | s :: ss => (s + c) :: chargeAll c ss

/-- Shipped semantics: release (and charge everyone) or abstain (and charge nobody). -/
def globalStep (C c : Nat) (sp : List Nat) : List Nat :=
  if globalOK C c sp = true then chargeAll c sp else sp

def globalRun (C c : Nat) : Nat → List Nat → List Nat
  | 0, sp => sp
  | n + 1, sp => globalRun C c n (globalStep C c sp)

/-- Number of releases actually published by the global filter in `n` rounds. -/
def globalReleases (C c : Nat) : Nat → List Nat → Nat
  | 0, _ => 0
  | n + 1, sp => (if globalOK C c sp = true then 1 else 0) + globalReleases C c n (globalStep C c sp)

/-- Exact characterisation of the shipped gate: it releases iff the *worst* tenant fits. -/
theorem globalOK_iff (C c : Nat) (sp : List Nat) :
    globalOK C c sp = true ↔ ∀ s ∈ sp, s + c ≤ C := by
  induction sp with
  | nil => simp [globalOK]
  | cons x xs ih =>
    simp only [globalOK, Bool.and_eq_true, decide_eq_true_eq, ih, List.mem_cons]
    constructor
    · intro h s hs
      rcases hs with hs | hs
      · rw [hs]; exact h.1
      · exact h.2 s hs
    · intro h
      exact ⟨h x (Or.inl rfl), fun s hs => h s (Or.inr hs)⟩

/-- One exhausted tenant anywhere in the live set closes the gate. -/
theorem globalOK_false_of_exhausted (C c s : Nat) (a b : List Nat) (h : C < s + c) :
    globalOK C c (a ++ s :: b) = false := by
  cases hg : globalOK C c (a ++ s :: b) with
  | false => rfl
  | true =>
    have hs := (globalOK_iff C c _).1 hg s (by simp)
    omega

theorem globalStep_frozen (C c s : Nat) (a b : List Nat) (h : C < s + c) :
    globalStep C c (a ++ s :: b) = a ++ s :: b := by
  simp [globalStep, globalOK_false_of_exhausted C c s a b h]

/-- **Obstruction (general form).** Abstaining charges nobody, so the exhausted state is a
fixpoint: the live set is frozen for every horizon `n`. -/
theorem global_run_frozen (C c s : Nat) (a b : List Nat) (h : C < s + c) (n : Nat) :
    globalRun C c n (a ++ s :: b) = a ++ s :: b := by
  induction n with
  | zero => rfl
  | succ n ih => rw [globalRun, globalStep_frozen C c s a b h, ih]

/-- ... and not a single release is ever published again. -/
theorem global_zero_releases (C c s : Nat) (a b : List Nat) (h : C < s + c) (n : Nat) :
    globalReleases C c n (a ++ s :: b) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [globalReleases, globalOK_false_of_exhausted C c s a b h, globalStep_frozen C c s a b h, ih]
    rfl

/-- **Countermodel B9 / F6-B07 (Stage-1 seed instance).** Spends `[9, 0, 0]`, cap 10,
step 3: the gate is shut and the stream is frozen for every `n`. -/
theorem global_filter_starvation (n : Nat) :
    globalOK 10 3 [9, 0, 0] = false ∧ globalRun 10 3 n [9, 0, 0] = [9, 0, 0] ∧
      globalReleases 10 3 n [9, 0, 0] = 0 :=
  ⟨by decide, global_run_frozen 10 3 9 [] [0, 0] (by decide) n,
    global_zero_releases 10 3 9 [] [0, 0] (by decide) n⟩

/-- **Cross-tenant starvation at any scale `K` (engine units).** One long-lived tenant that
has joined 4 releases (`484 = 4 * 121` of cap `550`) freezes `K` fresh co-tenants (spend 0)
forever: every fresh tenant keeps spend 0 and zero releases are published, for all `K`
(in particular `K = 1_000_000`) and every horizon `n`. -/
theorem global_starvation_fresh_cotenants (K n : Nat) :
    globalRun 550 121 n (484 :: List.replicate K 0) = 484 :: List.replicate K 0 ∧
      globalReleases 550 121 n (484 :: List.replicate K 0) = 0 :=
  ⟨global_run_frozen 550 121 484 [] _ (by decide) n,
    global_zero_releases 550 121 484 [] _ (by decide) n⟩

/-! ## Part B. Fix 1: individual / cohort auto-retiring Rényi filter -/

/-- Per-tenant charge: a tenant joins the release iff its own charge fits its own cap;
otherwise it is retired from this release and pays nothing. -/
def indivCharge (C c s : Nat) : Nat := if s + c ≤ C then s + c else s

def indivStep (C c : Nat) : List Nat → List Nat
  | [] => []
  | s :: ss => indivCharge C c s :: indivStep C c ss

theorem indivCharge_le_cap (C c s : Nat) (h : s ≤ C) : indivCharge C c s ≤ C := by
  unfold indivCharge
  split <;> omega

/-- **Per-tenant Rényi budget safety.** No tenant is ever pushed past its cap. -/
theorem indiv_cap_safe (C c : Nat) (sp : List Nat) (h : ∀ s ∈ sp, s ≤ C) :
    ∀ s ∈ indivStep C c sp, s ≤ C := by
  induction sp with
  | nil => intro s hs; simp [indivStep] at hs
  | cons x xs ih =>
    intro s hs
    simp only [indivStep, List.mem_cons] at hs
    rcases hs with hs | hs
    · rw [hs]; exact indivCharge_le_cap C c x (h x (by simp))
    · exact ih (fun y hy => h y (by simp [hy])) s hs

/-- **Per-tenant locality.** A tenant's next spend depends only on its own spend. -/
theorem indiv_split (C c : Nat) (a b : List Nat) (s : Nat) :
    indivStep C c (a ++ s :: b) = indivStep C c a ++ indivCharge C c s :: indivStep C c b := by
  induction a with
  | nil => rfl
  | cons x xs ih => simp only [List.cons_append, indivStep, ih]

/-- **Fresh tenants always participate**, whatever their co-tenants have spent. -/
theorem fresh_tenant_participates (C c : Nat) (a b : List Nat) (hc : c ≤ C) :
    indivStep C c (a ++ 0 :: b) = indivStep C c a ++ c :: indivStep C c b := by
  rw [indiv_split]
  simp [indivCharge, hc]

/-- **Upper == Lower for participation.** With a positive step, a tenant is charged
exactly when the charge fits its own cap: no tenant is retired early, none late. -/
theorem indivCharge_eq_iff (C c s : Nat) (hc : 0 < c) :
    indivCharge C c s = s + c ↔ s + c ≤ C := by
  unfold indivCharge
  split <;> constructor <;> intro <;> omega

/-- A retired tenant pays exactly zero for the release. -/
theorem retired_pays_zero (C c s : Nat) (h : C < s + c) : indivCharge C c s = s := by
  unfold indivCharge
  rw [ite_eq_right (by omega)]

/-- **Conservative drop-in.** Whenever the shipped global gate would release, the
individual filter does exactly the same thing. -/
theorem indiv_agrees_with_global (C c : Nat) (sp : List Nat) (h : globalOK C c sp = true) :
    indivStep C c sp = chargeAll c sp := by
  induction sp with
  | nil => rfl
  | cons x xs ih =>
    have hall := (globalOK_iff C c _).1 h
    have hx : x + c ≤ C := hall x (by simp)
    have hxs : globalOK C c xs = true :=
      (globalOK_iff C c xs).2 (fun s hs => hall s (by simp [hs]))
    simp only [indivStep, chargeAll, indivCharge, ite_eq_left hx, ih hxs]

/-- **`k!` enrollment-order invariance** of the per-tenant step. -/
theorem indivStep_perm (C c : Nat) {sp sp' : List Nat} (h : sp.Perm sp') :
    (indivStep C c sp).Perm (indivStep C c sp') := by
  induction h with
  | nil => exact List.Perm.nil
  | cons x _ ih => simp only [indivStep]; exact ih.cons _
  | swap x y l => simp only [indivStep]; exact List.Perm.swap _ _ _
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

/-- **Cohort retirement.** A cohort enrolled together (equal public-clock spend) is
charged or retired as one block. -/
theorem cohort_uniform_retire (C c s K : Nat) :
    indivStep C c (List.replicate K s) = List.replicate K (indivCharge C c s) := by
  induction K with
  | zero => rfl
  | succ K ih => simp only [List.replicate, indivStep, ih]

/-- **Fix at any scale `K`.** The same instance that froze the global filter now serves
all `K` fresh co-tenants; the exhausted tenant is retired and pays nothing. -/
theorem indiv_no_starvation_fresh_cotenants (K : Nat) :
    indivStep 550 121 (484 :: List.replicate K 0) = 484 :: List.replicate K 121 := by
  simp only [indivStep, cohort_uniform_retire]
  rfl

/-- Public-clock run of one tenant: `n` release rounds starting from spend `s`. -/
def runOne (C c : Nat) : Nat → Nat → Nat
  | 0, s => s
  | n + 1, s => runOne C c n (indivCharge C c s)

/-- **Public-clock exactness.** While it fits, a tenant's spend after `n` rounds is exactly
`s + c * n`: a function of the public release counter only, never of the data. -/
theorem runOne_exact (C c : Nat) : ∀ n s : Nat, s + c * n ≤ C → runOne C c n s = s + c * n := by
  intro n
  induction n with
  | zero => intro s _; simp [runOne]
  | succ n ih =>
    intro s h
    have e : c * (n + 1) = c * n + c := by rw [Nat.mul_add, Nat.mul_one]
    rw [e] at h
    have hstep : indivCharge C c s = s + c := by
      unfold indivCharge
      rw [ite_eq_left (by omega)]
    rw [runOne, hstep, ih (s + c) (by omega), e]
    omega

/-- Spend never exceeds the cap along the whole run. -/
theorem runOne_le_cap (C c : Nat) : ∀ n s : Nat, s ≤ C → runOne C c n s ≤ C := by
  intro n
  induction n with
  | zero => intro s h; exact h
  | succ n ih => intro s h; exact ih _ (indivCharge_le_cap C c s h)

/-- **Retirement is sticky.** Once retired, a tenant stays retired and pays nothing,
for every future horizon (no budget resurrection). -/
theorem runOne_retired_sticky (C c : Nat) : ∀ n s : Nat, C < s + c → runOne C c n s = s := by
  intro n
  induction n with
  | zero => intro s _; rfl
  | succ n ih => intro s h; rw [runOne, retired_pays_zero C c s h, ih s h]

/-- Witness 1 (individual filter, Stage-1 instance): the starvation instance progresses. -/
theorem indiv_witness_1 : indivStep 10 3 [9, 0, 0] = [9, 3, 3] := by decide

/-- Witness 2 (individual filter, engine units): A retired, B, C, D charged `0.0121`. -/
theorem indiv_witness_2 : indivStep 550 121 [484, 0, 0, 0] = [484, 121, 121, 121] := by decide

/-- Runs compose along the public clock. -/
theorem runOne_add (C c : Nat) : ∀ m n s : Nat, runOne C c (m + n) s = runOne C c n (runOne C c m s) := by
  intro m
  induction m with
  | zero => intro n s; simp [runOne]
  | succ m ih => intro n s; rw [Nat.add_right_comm]; simp only [runOne, ih]

/-- Witness 3 (public clock, engine units): a fresh tenant joins exactly 4 releases
(`4 * 121 = 484 ≤ 550 < 605`) and is then retired for good, for 996 more rounds. -/
theorem runOne_witness : runOne 550 121 4 0 = 484 ∧ runOne 550 121 1000 0 = 484 := by
  refine ⟨runOne_exact 550 121 4 0 (by decide), ?_⟩
  show runOne 550 121 (4 + 996) 0 = 484
  rw [runOne_add, runOne_exact 550 121 4 0 (by decide)]
  exact runOne_retired_sticky 550 121 996 484 (by decide)

/-! ## Part C. Fix 1, ledger side: the retirement view is exact (`DelSHA == 0`) -/

/-- One tenant: public id, public-clock Rényi spend, and its exact integer
sufficient-statistic block (one Gram / moment coordinate; the ledger is coordinatewise). -/
structure Tenant where
  id : Nat
  spend : Nat
  block : Nat
deriving DecidableEq, Repr

def ledgerSum : List Tenant → Nat
  | [] => 0
  | t :: ts => t.block + ledgerSum ts

/-- Retirement decision: a function of the public spend only. -/
def isRetired (C c : Nat) (t : Tenant) : Bool := decide (C < t.spend + c)

def activeOf (C c : Nat) : List Tenant → List Tenant
  | [] => []
  | t :: ts => if isRetired C c t = true then activeOf C c ts else t :: activeOf C c ts

def retiredOf (C c : Nat) : List Tenant → List Tenant
  | [] => []
  | t :: ts => if isRetired C c t = true then t :: retiredOf C c ts else retiredOf C c ts

/-- **Data independence.** Retirement never reads the tenant's data block or identity. -/
theorem retire_decision_data_independent (C c i i' s b b' : Nat) :
    isRetired C c ⟨i, s, b⟩ = isRetired C c ⟨i', s, b'⟩ := rfl

theorem ledger_split (C c : Nat) (ts : List Tenant) :
    ledgerSum ts = ledgerSum (activeOf C c ts) + ledgerSum (retiredOf C c ts) := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    by_cases h : isRetired C c t = true
    · simp only [activeOf, retiredOf, ite_eq_left h, ledgerSum]; omega
    · simp only [activeOf, retiredOf, ite_eq_right h, ledgerSum]; omega

/-- Hot view: subtract the retired tenants' exact integer blocks from the live ledger. -/
def hotView (C c : Nat) (ts : List Tenant) : Nat := ledgerSum ts - ledgerSum (retiredOf C c ts)

/-- Cold view: rebuild the ledger from scratch over the participating tenants only. -/
def coldView (C c : Nat) (ts : List Tenant) : Nat := ledgerSum (activeOf C c ts)

/-- **`Hot == Cold` (`DelSHA == 0`).** The release view obtained by exact subtraction of
retired blocks is bit-identical to a cold rebuild without them. -/
theorem retired_view_delsha_zero (C c : Nat) (ts : List Tenant) :
    hotView C c ts = coldView C c ts := by
  unfold hotView coldView
  have := ledger_split C c ts
  omega

/-- Participating mass, written as one fold (used for the `k!` statement). -/
def activeSum (C c : Nat) : List Tenant → Nat
  | [] => 0
  | t :: ts => (if isRetired C c t = true then 0 else t.block) + activeSum C c ts

theorem activeSum_eq (C c : Nat) (ts : List Tenant) :
    activeSum C c ts = ledgerSum (activeOf C c ts) := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    by_cases h : isRetired C c t = true
    · simp only [activeSum, activeOf, ite_eq_left h, ih]; omega
    · simp only [activeSum, activeOf, ite_eq_right h, ledgerSum, ih]

theorem activeSum_perm (C c : Nat) {ts ts' : List Tenant} (h : ts.Perm ts') :
    activeSum C c ts = activeSum C c ts' := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [activeSum, ih]
  | swap x y l => simp only [activeSum]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

/-- **`k!` invariance of the cold rebuild.** Any enrollment order gives the same view. -/
theorem cold_view_perm_invariant (C c : Nat) {ts ts' : List Tenant} (h : ts.Perm ts') :
    coldView C c ts = coldView C c ts' := by
  unfold coldView
  rw [← activeSum_eq, ← activeSum_eq]
  exact activeSum_perm C c h

/-- `SAFETY` dominance: a vetoed release publishes nothing and charges nobody. -/
def gatedStep (safetyOK : Bool) (C c : Nat) (sp : List Nat) : List Nat :=
  if safetyOK = true then indivStep C c sp else sp

theorem safety_veto_charges_nobody (C c : Nat) (sp : List Nat) :
    gatedStep false C c sp = sp := rfl

theorem safety_pass_is_indiv (C c : Nat) (sp : List Nat) :
    gatedStep true C c sp = indivStep C c sp := rfl

/-- DelSHA witness 1 (engine instance): A retired at spend 484, B, C, D fresh. -/
theorem delsha_witness_1 :
    hotView 550 121 [⟨1, 484, 37⟩, ⟨2, 0, 11⟩, ⟨3, 0, 5⟩, ⟨4, 0, 20⟩] = 36 ∧
    coldView 550 121 [⟨1, 484, 37⟩, ⟨2, 0, 11⟩, ⟨3, 0, 5⟩, ⟨4, 0, 20⟩] = 36 ∧
    coldView 550 121 [⟨4, 0, 20⟩, ⟨2, 0, 11⟩, ⟨3, 0, 5⟩] = 36 := by decide

/-- DelSHA witness 2: two retired cohorts interleaved with two live tenants. -/
theorem delsha_witness_2 :
    hotView 550 121 [⟨7, 0, 9⟩, ⟨8, 500, 100⟩, ⟨9, 363, 4⟩, ⟨10, 450, 55⟩] = 13 ∧
    coldView 550 121 [⟨9, 363, 4⟩, ⟨7, 0, 9⟩] = 13 := by decide

/-! ## Part D. Obstruction: explicit tombstone lists (`EliasFanoZone1Vault`) -/

/-- Scoped skill id `(epoch, localSeq)`. -/
abbrev Sid := Nat × Nat

/-- Shipped behaviour: explicit tombstone set with a global cap `M` (`_max_tombstones`).
`none` models the raised error: the erasure request is refused. -/
def naiveExcise (M : Nat) (tombs : List Sid) (sid : Sid) : Option (List Sid) :=
  if sid ∈ tombs then some tombs else if tombs.length < M then some (sid :: tombs) else none

def naiveAllow (tombs : List Sid) (sid : Sid) : Bool := decide (sid ∉ tombs)

/-- **Erasure DoS.** Once a churner has filled the cap with `M` junk tombstones, an honest
pre-emptive erasure request for any fresh id is refused. -/
theorem bounded_tombstone_dos (M : Nat) (junk : List Sid) (hfull : junk.length = M)
    (sid : Sid) (hfresh : sid ∉ junk) : naiveExcise M junk sid = none := by
  unfold naiveExcise
  rw [ite_eq_right hfresh, ite_eq_right (by omega)]

/-- **Linear memory.** Without a cap, the explicit tombstone state after `n` erasures holds
`n` entries (and `digest()` hashes all of them). -/
def naiveTombs (n : Nat) : List Sid := (List.range n).map (fun i => (i % 10, i))

theorem naive_memory_linear (n : Nat) : (naiveTombs n).length = n := by
  simp [naiveTombs]

def dropSid (sid : Sid) : List Sid → List Sid
  | [] => []
  | t :: ts => if t = sid then dropSid sid ts else t :: dropSid sid ts

theorem not_mem_dropSid (sid : Sid) (ts : List Sid) : sid ∉ dropSid sid ts := by
  induction ts with
  | nil => simp [dropSid]
  | cons t ts ih =>
    by_cases h : t = sid
    · rw [dropSid, ite_eq_left h]; exact ih
    · rw [dropSid, ite_eq_right h, List.mem_cons]
      intro hm
      rcases hm with hm | hm
      · exact h hm.symm
      · exact ih hm

/-- **Why naive compaction fails.** Shrinking an explicit tombstone list by forgetting an
individual tombstone resurrects exactly that id (sticky `C*` violated). -/
theorem naive_drop_resurrects (sid : Sid) (tombs : List Sid) (hmem : sid ∈ tombs) :
    naiveAllow tombs sid = false ∧ naiveAllow (dropSid sid tombs) sid = true := by
  constructor
  · simp [naiveAllow, hmem]
  · simp [naiveAllow, not_mem_dropSid]

/-- Witness: the shipped default cap is `1024`; a churner of 1024 ids blocks erasure. -/
theorem tombstone_dos_witness :
    naiveExcise 2 [(0, 1), (0, 2)] (5, 5) = none ∧
    naiveExcise 3 [(0, 1), (0, 2)] (5, 5) = some [(5, 5), (0, 1), (0, 2)] := by decide

/-! ## Part E. Fix 2: O(1) epoch-watermark sticky `C*` compaction -/

/-- Vault state: one monotonic watermark `W` (8 bytes) plus the active tombstones whose
epoch is at or above `W`. Every id with epoch `< W` is denied wholesale. -/
structure WVault where
  W : Nat
  active : List Sid
deriving DecidableEq, Repr

def wAllow (v : WVault) (sid : Sid) : Bool :=
  decide (v.W ≤ sid.1) && decide (sid ∉ v.active)

def keepAbove (W : Nat) : List Sid → List Sid
  | [] => []
  | t :: ts => if W ≤ t.1 then t :: keepAbove W ts else keepAbove W ts

/-- Compaction: raise the watermark to `W'` and forget every tombstone below it. -/
def compact (v : WVault) (W' : Nat) : WVault := ⟨max v.W W', keepAbove W' v.active⟩

/-- Excise one id (sticky): ids under the watermark are already denied. -/
def exciseW (v : WVault) (sid : Sid) : WVault :=
  if sid.1 < v.W then v else if sid ∈ v.active then v else ⟨v.W, sid :: v.active⟩

theorem mem_keepAbove (W : Nat) (ts : List Sid) (t : Sid) :
    t ∈ keepAbove W ts ↔ t ∈ ts ∧ W ≤ t.1 := by
  induction ts with
  | nil => simp [keepAbove]
  | cons x xs ih =>
    by_cases h : W ≤ x.1
    · rw [keepAbove, ite_eq_left h, List.mem_cons, List.mem_cons, ih]
      constructor
      · intro hm
        rcases hm with hm | ⟨h1, h2⟩
        · rw [hm]; exact ⟨Or.inl rfl, h⟩
        · exact ⟨Or.inr h1, h2⟩
      · intro hm
        rcases hm with ⟨hm | h1, h2⟩
        · exact Or.inl hm
        · exact Or.inr ⟨h1, h2⟩
    · rw [keepAbove, ite_eq_right h, List.mem_cons, ih]
      constructor
      · intro hm; exact ⟨Or.inr hm.1, hm.2⟩
      · intro hm
        rcases hm with ⟨hm | h1, h2⟩
        · rw [hm] at h2; exact absurd h2 h
        · exact ⟨h1, h2⟩

/-- Exact denial set of the watermark vault. -/
theorem wAllow_false_iff (v : WVault) (sid : Sid) :
    wAllow v sid = false ↔ sid.1 < v.W ∨ sid ∈ v.active := by
  unfold wAllow
  by_cases h1 : v.W ≤ sid.1 <;> by_cases h2 : sid ∈ v.active <;> simp [h1, h2] <;> omega

/-- **Track-B F6-B07 fix (verbatim statement).** Every scoped id below a watermark stays
denied under every later (monotone) watermark, with any active tombstone list. -/
theorem epoch_watermark_compaction_sticky (W W' : Nat) (hMono : W ≤ W')
    (A : List Sid) (sid : Sid) (hOld : sid.1 < W) : wAllow ⟨W', A⟩ sid = false :=
  (wAllow_false_iff _ _).2 (Or.inl (Nat.lt_of_lt_of_le hOld hMono))

/-- **Compaction never resurrects.** -/
theorem compact_sticky (v : WVault) (W' : Nat) (sid : Sid) (h : wAllow v sid = false) :
    wAllow (compact v W') sid = false := by
  rw [wAllow_false_iff] at h ⊢
  simp only [compact]
  by_cases hb : sid.1 < W'
  · left; omega
  · rcases h with h | h
    · left; omega
    · right; exact (mem_keepAbove W' v.active sid).2 ⟨h, by omega⟩

theorem exciseW_denies (v : WVault) (sid : Sid) : wAllow (exciseW v sid) sid = false := by
  rw [wAllow_false_iff]
  unfold exciseW
  by_cases h1 : sid.1 < v.W
  · rw [ite_eq_left h1]; exact Or.inl h1
  · rw [ite_eq_right h1]
    by_cases h2 : sid ∈ v.active
    · rw [ite_eq_left h2]; exact Or.inr h2
    · rw [ite_eq_right h2]; exact Or.inr (by simp)

theorem exciseW_sticky (v : WVault) (sid s : Sid) (h : wAllow v s = false) :
    wAllow (exciseW v sid) s = false := by
  unfold exciseW
  by_cases h1 : sid.1 < v.W
  · rw [ite_eq_left h1]; exact h
  · rw [ite_eq_right h1]
    by_cases h2 : sid ∈ v.active
    · rw [ite_eq_left h2]; exact h
    · rw [ite_eq_right h2]
      rw [wAllow_false_iff] at h ⊢
      rcases h with h | h
      · exact Or.inl h
      · exact Or.inr (by simp [h])

/-- Control-plane operations. Enrollment never touches the deny state. -/
inductive Op where
  | excise (sid : Sid)
  | compactTo (W : Nat)
  | enroll (sid : Sid)

def applyOp (v : WVault) : Op → WVault
  | .excise sid => exciseW v sid
  | .compactTo W => compact v W
  | .enroll _ => v

def applyAll (v : WVault) : List Op → WVault
  | [] => v
  | o :: os => applyAll (applyOp v o) os

/-- **Sticky `C*` forever.** Once denied, an id stays denied under every interleaving of
excisions, compactions and enrollments. -/
theorem sticky_forever (ops : List Op) : ∀ (v : WVault) (sid : Sid),
    wAllow v sid = false → wAllow (applyAll v ops) sid = false := by
  induction ops with
  | nil => intro v sid h; exact h
  | cons o os ih =>
    intro v sid h
    apply ih
    cases o with
    | excise s => exact exciseW_sticky v s sid h
    | compactTo W => exact compact_sticky v W sid h
    | enroll _ => exact h

/-- Compaction is exact on every id at or above the new watermark. -/
theorem compact_exact_above (v : WVault) (W' : Nat) (sid : Sid) (hW : W' ≤ sid.1) :
    wAllow (compact v W') sid = wAllow v sid := by
  cases hv : wAllow v sid with
  | false => exact compact_sticky v W' sid hv
  | true =>
    cases hc : wAllow (compact v W') sid with
    | true => rfl
    | false =>
      rw [wAllow_false_iff] at hc
      simp only [compact] at hc
      have hv' : wAllow v sid ≠ false := by rw [hv]; decide
      apply absurd _ hv'
      rw [wAllow_false_iff]
      rcases hc with hc | hc
      · left; omega
      · right; exact ((mem_keepAbove W' v.active sid).1 hc).1

/-- Compaction denies every id below the new watermark (the price of `O(1)` state). -/
theorem compact_denies_below (v : WVault) (W' : Nat) (sid : Sid) (h : sid.1 < W') :
    wAllow (compact v W') sid = false := by
  rw [wAllow_false_iff]
  left
  simp only [compact]
  omega

/-- **Upper == Lower.** Compaction to `W'` preserves the verdict on `sid` iff `sid` is at or
above `W'` or was already denied. So compaction is exact precisely when every still-live
id has epoch `≥ W'` (all older cohorts retired), and can never do better. -/
theorem compact_preserves_iff (v : WVault) (W' : Nat) (sid : Sid) :
    wAllow (compact v W') sid = wAllow v sid ↔ (W' ≤ sid.1 ∨ wAllow v sid = false) := by
  constructor
  · intro h
    by_cases hW : W' ≤ sid.1
    · exact Or.inl hW
    · right
      rw [← h]
      exact compact_denies_below v W' sid (by omega)
  · intro h
    rcases h with h | h
    · exact compact_exact_above v W' sid h
    · rw [h]; exact compact_sticky v W' sid h

theorem keepAbove_keepAbove (a b : Nat) (ts : List Sid) :
    keepAbove b (keepAbove a ts) = keepAbove (max a b) ts := by
  induction ts with
  | nil => rfl
  | cons x xs ih =>
    by_cases ha : a ≤ x.1 <;> by_cases hb : b ≤ x.1
    · have hm : max a b ≤ x.1 := by omega
      rw [keepAbove, ite_eq_left ha, keepAbove, ite_eq_left hb, ih, keepAbove, ite_eq_left hm]
    · have hm : ¬ max a b ≤ x.1 := by omega
      rw [keepAbove, ite_eq_left ha, keepAbove, ite_eq_right hb, ih, keepAbove, ite_eq_right hm]
    · have hm : ¬ max a b ≤ x.1 := by omega
      rw [keepAbove, ite_eq_right ha, ih, keepAbove, ite_eq_right hm]
    · have hm : ¬ max a b ≤ x.1 := by omega
      rw [keepAbove, ite_eq_right ha, ih, keepAbove, ite_eq_right hm]

/-- Two compactions are one compaction to the larger watermark. -/
theorem compact_compose (v : WVault) (a b : Nat) :
    compact (compact v a) b = compact v (max a b) := by
  simp only [compact, keepAbove_keepAbove, Nat.max_assoc]

/-- **`k!` order invariance of compaction schedules.** -/
theorem compaction_order_invariant (v : WVault) (a b : Nat) :
    compact (compact v a) b = compact (compact v b) a := by
  rw [compact_compose, compact_compose, Nat.max_comm]

theorem keepAbove_all_below (W : Nat) (ts : List Sid) (h : ∀ t ∈ ts, t.1 < W) :
    keepAbove W ts = [] := by
  induction ts with
  | nil => rfl
  | cons x xs ih =>
    have hx : ¬ W ≤ x.1 := by have := h x (by simp); omega
    rw [keepAbove, ite_eq_right hx]
    exact ih (fun t ht => h t (by simp [ht]))

/-- **`O(1)` state.** Once every tombstone is below the new watermark, the whole sticky
`C*` state collapses to the single watermark: no list, no per-tombstone hashing. -/
theorem compact_all_below_empty (v : WVault) (W' : Nat) (h : ∀ t ∈ v.active, t.1 < W') :
    compact v W' = ⟨max v.W W', []⟩ := by
  simp only [compact, keepAbove_all_below W' v.active h]

/-- The collapsed state fits one unsigned 64-bit word (8 bytes). -/
theorem watermark_fits_8_bytes (v : WVault) (W' : Nat) (h1 : v.W < 18446744073709551616)
    (h2 : W' < 18446744073709551616) : (compact v W').W < 18446744073709551616 := by
  simp only [compact]
  omega

/-- **Retired cohorts make compaction exact.** If every id that must remain usable lies in
a cohort with epoch `≥ W'` (all older cohorts retired), compaction changes no verdict on
them, while every pre-watermark id stays denied forever. -/
theorem retired_cohort_compaction_exact (v : WVault) (W' : Nat) (live : List Sid)
    (hlive : ∀ sid ∈ live, W' ≤ sid.1) :
    (∀ sid ∈ live, wAllow (compact v W') sid = wAllow v sid) ∧
    (∀ sid : Sid, sid.1 < W' → wAllow (compact v W') sid = false) :=
  ⟨fun sid hs => compact_exact_above v W' sid (hlive sid hs),
    fun sid hs => compact_denies_below v W' sid hs⟩

/-- Watermark witness 1 (`K`-scale): 10,000 tombstones over epochs 0..9 collapse to the
single watermark `W = 10`; `(9, 5)` stays denied and `(10, 1)` stays usable. -/
theorem watermark_witness_1 :
    compact ⟨0, naiveTombs 10000⟩ 10 = ⟨10, []⟩ ∧
    wAllow ⟨10, []⟩ (9, 5) = false ∧ wAllow ⟨10, []⟩ (10, 1) = true := by
  refine ⟨?_, by decide, by decide⟩
  rw [compact_all_below_empty]
  · rfl
  · intro t ht
    simp only [naiveTombs, List.mem_map, List.mem_range] at ht
    obtain ⟨i, _, hi⟩ := ht
    rw [← hi]
    exact Nat.mod_lt _ (by decide)

/-- Watermark witness 2: mixed vault; one tombstone above the watermark survives and
stays denied, an old one is absorbed by the watermark, fresh ids stay usable. -/
theorem watermark_witness_2 :
    compact ⟨3, [(4, 1), (7, 2), (12, 5)]⟩ 10 = ⟨10, [(12, 5)]⟩ ∧
    wAllow (compact ⟨3, [(4, 1), (7, 2), (12, 5)]⟩ 10) (12, 5) = false ∧
    wAllow (compact ⟨3, [(4, 1), (7, 2), (12, 5)]⟩ 10) (7, 2) = false ∧
    wAllow (compact ⟨3, [(4, 1), (7, 2), (12, 5)]⟩ 10) (12, 6) = true := by decide

/-- Watermark witness 3: two compaction schedules, one state (order invariance). -/
theorem watermark_witness_3 :
    compact (compact ⟨3, [(4, 1), (7, 2), (12, 5)]⟩ 5) 10 =
      compact (compact ⟨3, [(4, 1), (7, 2), (12, 5)]⟩ 10) 5 ∧
    applyAll ⟨0, []⟩ [.excise (9, 5), .compactTo 10, .enroll (9, 5), .excise (11, 2),
      .compactTo 4] = ⟨10, [(11, 2)]⟩ := by decide

end V9M35

/-! ## Axiom audit -/
#print axioms V9M35.global_filter_starvation
#print axioms V9M35.global_starvation_fresh_cotenants
#print axioms V9M35.globalOK_iff
#print axioms V9M35.indiv_cap_safe
#print axioms V9M35.fresh_tenant_participates
#print axioms V9M35.indivCharge_eq_iff
#print axioms V9M35.indiv_agrees_with_global
#print axioms V9M35.indivStep_perm
#print axioms V9M35.indiv_no_starvation_fresh_cotenants
#print axioms V9M35.runOne_exact
#print axioms V9M35.runOne_retired_sticky
#print axioms V9M35.runOne_witness
#print axioms V9M35.retired_view_delsha_zero
#print axioms V9M35.cold_view_perm_invariant
#print axioms V9M35.safety_veto_charges_nobody
#print axioms V9M35.delsha_witness_1
#print axioms V9M35.delsha_witness_2
#print axioms V9M35.bounded_tombstone_dos
#print axioms V9M35.naive_memory_linear
#print axioms V9M35.naive_drop_resurrects
#print axioms V9M35.epoch_watermark_compaction_sticky
#print axioms V9M35.compact_sticky
#print axioms V9M35.sticky_forever
#print axioms V9M35.compact_preserves_iff
#print axioms V9M35.compaction_order_invariant
#print axioms V9M35.compact_all_below_empty
#print axioms V9M35.watermark_fits_8_bytes
#print axioms V9M35.retired_cohort_compaction_exact
#print axioms V9M35.watermark_witness_1
#print axioms V9M35.watermark_witness_2
#print axioms V9M35.watermark_witness_3
