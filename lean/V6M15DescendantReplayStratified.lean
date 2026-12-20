import Init

/-!
# V6-M15 / Wall 3 — Minimal Causal-Descendant Replay Set & Stratified Inhibition

Pure `Init`, Lean 4.36.0, `-DwarningAsError=true`, zero `sorry`, zero `admit`,
zero custom `axiom`, zero `native_decide`, zero `implemented_by`.

## Model (sharper than both Stage-1 scouts)

* `V6-A03` (Track-A) proved `hot_eq_cold` for a replay that *re-reads every agent's
  observation and compares it with an archived copy*, and `diamond_exact` for a
  user-supplied protection predicate `P`.
* `V6-C03` (Claude) proved prefix exactness and a two-sided bracket for
  *cascade-monotone* gates, with a countermodel showing non-monotone gates can fire
  spuriously after an excision.

This module computes the protection predicate canonically, removes the per-agent
re-read, and drops monotonicity:

1. `taintBy` / `affectedBy` are the computable wave-by-wave causal-descendant
   closure of the excised agent `d`. `affected_iff_desc` shows they coincide
   exactly with graph reachability `Desc` along level-increasing read/write edges.
2. `descendant_replay_exact`: replay ONLY `{d} ∪ Desc(d)`. Every other agent reuses
   its archived fire bit *without reading anything*, and the result is bit-for-bit
   the cold run on `L \ {d}`, for ARBITRARY Boolean gates (so excitation ∧ ¬inhibition,
   compact ellipsoids and any other non-monotone gate). `upstream_waves_bitwise`
   gives full-vector reuse of every wave up to and including `level d`.
3. Sharp converse `reuse_flip_breaks`: any reuse set that reuses a single flipped
   unique writer breaks `Hot == Cold`. `fire_change_only_on_descendants` shows
   that flips (on→off and off→on) happen only inside `Desc(d)`.
   `domino_minimal_witness` shows that on the chain family every descendant flips,
   so `Desc` is attained (Upper == Lower). `insensitive_overapprox_witness` shows
   that, for one fixed instance, `Desc` can be strictly larger than the flipped set,
   and `flip_cover_exact` then replays only the flipped set.
4. Stratified inhibition: `stratum_isolation` (wave `t` is determined by strata
   `< t`), `inhibition_witness` (one excision turns a descendant off, disinhibits another,
   and that one in turn fires a third), and the necessity countermodels:
   `posTaint_misses_disinhibition` (ignoring inhibitory reads breaks `Hot == Cold`),
   `naive_prune_overprunes` (subtracting descendants instead of replaying them is
   wrong under OR-derivations), `no_spurious_fails_with_inhibition`, and
   `same_stratum_inhibition_order_dependent` (inhibition inside one stratum makes
   in-place evaluation order-dependent, while the synchronous semantics is `k!`
   invariant: `hot_perm`, `cold_perm`).
-/

set_option autoImplicit false

namespace Jubilee.V6.M15

/-- Integer residual-stream vector (finitely supported in every witness). -/
abbrev Vec := Nat → Int

/-- An agent: stratum (wave) `level`, excitatory and inhibitory read axes, an
arbitrary Boolean gate on the two observation tuples, and an exact integer deposit. -/
structure Agent where
  level : Nat
  exc   : List Nat
  inh   : List Nat
  gate  : List Int → List Int → Bool
  delta : Vec

abbrev Bank := Nat → Agent

/-- Every axis an agent reads (excitatory and inhibitory). -/
def reads (a : Agent) : List Nat := a.exc ++ a.inh

/-- Gate evaluated on a snapshot. -/
def fireOn (a : Agent) (y : Vec) : Bool := a.gate (a.exc.map y) (a.inh.map y)

def tally (f : Nat → Int) : List Nat → Int
  | [] => 0
  | i :: is => f i + tally f is

/-- A vote decides an agent's fire bit given the current snapshot. -/
abbrev Vote := Nat → Vec → Bool

def term (F : Bank) (v : Vote) (t : Nat) (y : Vec) (j i : Nat) : Int :=
  if (F i).level = t then (if v i y then (F i).delta j else 0) else 0

/-- Synchronous stratified wave semantics. -/
def walk (F : Bank) (L : List Nat) (v : Vote) (x : Vec) : Nat → Vec
  | 0 => x
  | t+1 => fun j => walk F L v x t j + tally (term F v t (walk F L v x t) j) L

def fresh (F : Bank) : Vote := fun i y => fireOn (F i) y

/-- Cold run: every gate evaluated on the live stream. -/
def run (F : Bank) (L : List Nat) (x : Vec) : Nat → Vec := walk F L (fresh F) x

/-- Excise agent `d` from the enrollment list. -/
def cut (d : Nat) (L : List Nat) : List Nat := L.filter (fun i => decide (i ≠ d))

/-! ## 0. Tally infrastructure -/

theorem tally_congr {f g : Nat → Int} {L : List Nat}
    (h : ∀ i ∈ L, f i = g i) : tally f L = tally g L := by
  induction L with
  | nil => rfl
  | cons a l ih =>
    rw [tally, tally, h a (by simp), ih (fun i hi => h i (by simp [hi]))]

theorem tally_filter {f g : Nat → Int} {L : List Nat} (keep : Nat → Bool)
    (h : ∀ i ∈ L, f i = if keep i then g i else 0) :
    tally f L = tally g (L.filter keep) := by
  induction L with
  | nil => rfl
  | cons a l ih =>
    rw [tally, h a (by simp), ih (fun i hi => h i (by simp [hi]))]
    cases ha : keep a <;> simp [List.filter, ha, tally]

theorem tally_zero {f : Nat → Int} {L : List Nat}
    (h : ∀ i ∈ L, f i = 0) : tally f L = 0 := by
  induction L with
  | nil => rfl
  | cons a l ih =>
    rw [tally, h a (by simp), ih (fun i hi => h i (by simp [hi]))]
    rfl

theorem tally_single {f : Nat → Int} {L : List Nat} (nd : L.Nodup)
    {a : Nat} (ha : a ∈ L) (off : ∀ i ∈ L, i ≠ a → f i = 0) : tally f L = f a := by
  induction L with
  | nil => simp at ha
  | cons b l ih =>
    obtain ⟨notin, nodup⟩ := List.nodup_cons.mp nd
    by_cases e : b = a
    · subst b
      rw [tally, tally_zero (fun i hi => off i (by simp [hi]) (fun h => notin (h ▸ hi)))]
      omega
    · have m : a ∈ l := (List.mem_cons.mp ha).resolve_left (Ne.symm e)
      rw [tally, off b (by simp) e, ih nodup m (fun i hi => off i (by simp [hi]))]
      omega

theorem tally_perm (f : Nat → Int) {L M : List Nat} (e : List.Perm L M) :
    tally f L = tally f M := by
  induction e with
  | nil => rfl
  | cons _ _ ih => simp only [tally, ih]
  | swap a b l => simp only [tally]; omega
  | trans _ _ ih ik => exact ih.trans ik

/-- A gate depends only on the axes it reads. -/
theorem fire_congr (a : Agent) {y z : Vec} (h : ∀ k ∈ reads a, y k = z k) :
    fireOn a y = fireOn a z := by
  unfold fireOn
  have hE : a.exc.map y = a.exc.map z :=
    List.map_congr_left (fun k hk => h k (List.mem_append_left _ hk))
  have hI : a.inh.map y = a.inh.map z :=
    List.map_congr_left (fun k hk => h k (List.mem_append_right _ hk))
  rw [hE, hI]

/-! ## 1. Canonical causal-descendant closure (computable) -/

/-- `taintBy rd F L d t j`: coordinate `j` of snapshot `t` may have been written by
`d` or by an agent whose `rd`-reads were tainted. Computed wave by wave. -/
def taintBy (rd : Agent → List Nat) (F : Bank) (L : List Nat) (d : Nat) : Nat → Nat → Bool
  | 0, _ => false
  | t+1, j => taintBy rd F L d t j ||
      L.any (fun i => decide ((F i).level = t) &&
        (decide ((F i).delta j ≠ 0) &&
          (decide (i = d) || (rd (F i)).any (taintBy rd F L d t))))

/-- Agents that must be replayed: `d` itself or any agent whose read set is tainted. -/
def affectedBy (rd : Agent → List Nat) (F : Bank) (L : List Nat) (d i : Nat) : Bool :=
  decide (i = d) || (rd (F i)).any (taintBy rd F L d (F i).level)

theorem taint_succ (rd : Agent → List Nat) (F : Bank) (L : List Nat) (d t j : Nat) :
    taintBy rd F L d (t+1) j = true ↔
      (taintBy rd F L d t j = true ∨ ∃ i ∈ L, (F i).level = t ∧ (F i).delta j ≠ 0 ∧
        (i = d ∨ ∃ a ∈ rd (F i), taintBy rd F L d t a = true)) := by
  simp only [taintBy, Bool.or_eq_true, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq]

theorem taint_zero (rd : Agent → List Nat) (F : Bank) (L : List Nat) (d j : Nat) :
    taintBy rd F L d 0 j = false := rfl

theorem taint_succ_false {rd : Agent → List Nat} {F : Bank} {L : List Nat} {d t j : Nat}
    (h : taintBy rd F L d (t+1) j = false) :
    taintBy rd F L d t j = false ∧
      ∀ i ∈ L, (F i).level = t → (F i).delta j ≠ 0 →
        i ≠ d ∧ ∀ a ∈ rd (F i), taintBy rd F L d t a = false := by
  have h' : ¬ taintBy rd F L d (t+1) j = true := by simp [h]
  refine ⟨?_, ?_⟩
  · cases hp : taintBy rd F L d t j
    · rfl
    · exact absurd ((taint_succ rd F L d t j).mpr (Or.inl hp)) h'
  · intro i hi e z
    refine ⟨fun hid => h' ((taint_succ rd F L d t j).mpr
      (Or.inr ⟨i, hi, e, z, Or.inl hid⟩)), ?_⟩
    intro a ha
    cases hta : taintBy rd F L d t a
    · rfl
    · exact absurd ((taint_succ rd F L d t j).mpr
        (Or.inr ⟨i, hi, e, z, Or.inr ⟨a, ha, hta⟩⟩)) h'

theorem taint_mono (rd : Agent → List Nat) (F : Bank) (L : List Nat) (d : Nat) {t j : Nat}
    (h : taintBy rd F L d t j = true) : ∀ s, t ≤ s → taintBy rd F L d s j = true := by
  intro s hs
  induction s with
  | zero =>
    have : t = 0 := by omega
    subst this
    exact h
  | succ s ih =>
    by_cases e : t = s + 1
    · subst e; exact h
    · exact (taint_succ rd F L d s j).mpr (Or.inl (ih (by omega)))

/-- Taint never appears before wave `level d + 1`. -/
theorem taint_after (rd : Agent → List Nat) (F : Bank) (L : List Nat) (d : Nat) :
    ∀ t j, taintBy rd F L d t j = true → (F d).level < t := by
  intro t
  induction t with
  | zero => intro j h; simp [taintBy] at h
  | succ t ih =>
    intro j h
    rcases (taint_succ rd F L d t j).mp h with hp | ⟨i, _, e, _, hd⟩
    · have := ih j hp; omega
    · rcases hd with hid | ⟨a, _, hta⟩
      · subst hid; omega
      · have := ih a hta; omega

/-! ## 2. Soundness: untainted coordinates and unaffected agents are bit-for-bit -/

theorem untainted_exact (F : Bank) (L : List Nat) (d : Nat) (x : Vec) :
    ∀ t j, taintBy reads F L d t j = false →
      run F L x t j = run F (cut d L) x t j := by
  intro t
  induction t with
  | zero => intro j _; rfl
  | succ t ih =>
    intro j hj
    obtain ⟨hprev, hw⟩ := taint_succ_false hj
    show run F L x t j + tally (term F (fresh F) t (run F L x t) j) L =
      run F (cut d L) x t j + tally (term F (fresh F) t (run F (cut d L) x t) j) (cut d L)
    rw [ih j hprev]
    apply congrArg (fun v => run F (cut d L) x t j + v)
    apply tally_filter
    intro i hi
    by_cases e : (F i).level = t
    · by_cases z : (F i).delta j = 0
      · simp [term, z]
      · obtain ⟨ne, rs⟩ := hw i hi e z
        have obs : fireOn (F i) (run F L x t) = fireOn (F i) (run F (cut d L) x t) :=
          fire_congr (F i) (fun a ha => ih a (rs a ha))
        simp [term, fresh, obs, ne, e] <;> rfl
    · simp [term, e]

theorem unaffected_reads_clean {F : Bank} {L : List Nat} {d i : Nat}
    (h : affectedBy reads F L d i = false) :
    i ≠ d ∧ ∀ a ∈ reads (F i), taintBy reads F L d (F i).level a = false := by
  refine ⟨fun hid => by simp [affectedBy, hid] at h, ?_⟩
  intro a ha
  cases hta : taintBy reads F L d (F i).level a
  · rfl
  · have : (reads (F i)).any (taintBy reads F L d (F i).level) = true :=
      List.any_eq_true.mpr ⟨a, ha, hta⟩
    simp [affectedBy, this] at h

/-- **Bit-for-bit reuse.** An unaffected agent's archived fire bit equals its cold fire bit;
no observation needs to be re-read. -/
theorem unaffected_reuse (F : Bank) (L : List Nat) (d : Nat) (x : Vec) {i : Nat}
    (h : affectedBy reads F L d i = false) :
    fireOn (F i) (run F L x (F i).level) = fireOn (F i) (run F (cut d L) x (F i).level) :=
  fire_congr (F i) (fun a ha =>
    untainted_exact F L d x (F i).level a ((unaffected_reads_clean h).2 a ha))

/-- **Upstream prefix waves are reused bit-for-bit** (full vectors, any gates). -/
theorem upstream_waves_bitwise (F : Bank) (L : List Nat) (d : Nat) (x : Vec) {t : Nat}
    (ht : t ≤ (F d).level) : run F L x t = run F (cut d L) x t := by
  funext j
  apply untainted_exact
  cases h : taintBy reads F L d t j
  · rfl
  · have := taint_after reads F L d t j h; omega

/-- Every agent other than `d` in strata `≤ level d` is unaffected. -/
theorem upstream_agents_unaffected (F : Bank) (L : List Nat) (d : Nat) {i : Nat}
    (hne : i ≠ d) (hl : (F i).level ≤ (F d).level) : affectedBy reads F L d i = false := by
  cases h : affectedBy reads F L d i
  · rfl
  · exfalso
    simp only [affectedBy, Bool.or_eq_true, decide_eq_true_eq] at h
    rcases h with hid | hany
    · exact hne hid
    · obtain ⟨a, _, hta⟩ := List.any_eq_true.mp hany
      have := taint_after reads F L d _ a hta
      omega

/-! ## 3. Hot replay of the descendant set only -/

/-- Archived fire bits of the original (pre-excision) run. -/
def memo (F : Bank) (L : List Nat) (x : Vec) (i : Nat) : Bool :=
  fireOn (F i) (run F L x (F i).level)

/-- Replay vote: recompute agents in `R`, reuse archived bits elsewhere (no reads). -/
def replayVote (F : Bank) (R m : Nat → Bool) : Vote :=
  fun i y => if R i then fireOn (F i) y else m i

/-- Hot excision with replay set `R`. -/
def hot (F : Bank) (L : List Nat) (d : Nat) (R : Nat → Bool) (x : Vec) : Nat → Vec :=
  walk F (cut d L) (replayVote F R (memo F L x)) x

/-- **Instance-minimal sufficiency.** Any `R` covering every agent whose bit actually
flips gives `Hot == Cold` at every wave. -/
theorem flip_cover_exact (F : Bank) (L : List Nat) (d : Nat) (R : Nat → Bool) (x : Vec)
    (cover : ∀ i ∈ cut d L, R i = false →
      memo F L x i = fireOn (F i) (run F (cut d L) x (F i).level)) :
    ∀ t, hot F L d R x t = run F (cut d L) x t := by
  intro t
  induction t with
  | zero => rfl
  | succ t ih =>
    funext j
    show hot F L d R x t j +
        tally (term F (replayVote F R (memo F L x)) t (hot F L d R x t) j) (cut d L) =
      run F (cut d L) x t j + tally (term F (fresh F) t (run F (cut d L) x t) j) (cut d L)
    rw [ih]
    apply congrArg (fun v => run F (cut d L) x t j + v)
    apply tally_congr
    intro i hi
    by_cases e : (F i).level = t
    · cases hR : R i
      · have hc := cover i hi hR
        subst e
        simp [term, replayVote, fresh, hR, hc] <;> rfl
      · simp [term, replayVote, fresh, hR] <;> rfl
    · simp [term, e]

/-- **Theorem (minimal causal-descendant replay is exact).** Replaying any superset of
`{d} ∪ Desc(d)` and reusing every other archived bit yields the cold run on
`L \ {d}` at every wave, for arbitrary (non-monotone) gates. -/
theorem descendant_replay_exact (F : Bank) (L : List Nat) (d : Nat) (R : Nat → Bool) (x : Vec)
    (hR : ∀ i ∈ L, affectedBy reads F L d i = true → R i = true) :
    ∀ t, hot F L d R x t = run F (cut d L) x t := by
  apply flip_cover_exact
  intro i hi hRi
  have hiL : i ∈ L := (List.mem_filter.mp hi).1
  have ha : affectedBy reads F L d i = false := by
    cases h : affectedBy reads F L d i
    · rfl
    · have := hR i hiL h
      rw [hRi] at this
      exact absurd this (by decide)
  exact unaffected_reuse F L d x ha

/-- Canonical form: `R := affectedBy reads F L d`, i.e. `Hot == Cold` (`DelSHA = 0`). -/
theorem descendant_replay_canonical (F : Bank) (L : List Nat) (d : Nat) (x : Vec) (t : Nat) :
    hot F L d (affectedBy reads F L d) x t = run F (cut d L) x t :=
  descendant_replay_exact F L d _ x (fun _ _ h => h) t

/-! ## 4. The closure is exactly graph reachability -/

/-- A read/write edge: `i` deposits on an axis that `k` reads, in a strictly later stratum. -/
def Edge (F : Bank) (i k : Nat) : Prop :=
  (F i).level < (F k).level ∧ ∃ a ∈ reads (F k), (F i).delta a ≠ 0

/-- Causal descendants of `d` within the enrollment list `L`. -/
inductive Desc (F : Bank) (L : List Nat) (d : Nat) : Nat → Prop where
  | base {k : Nat} : d ∈ L → k ∈ L → Edge F d k → Desc F L d k
  | step {i k : Nat} : Desc F L d i → k ∈ L → Edge F i k → Desc F L d k

theorem desc_mem {F : Bank} {L : List Nat} {d k : Nat} (h : Desc F L d k) : k ∈ L := by
  cases h with
  | base _ hk _ => exact hk
  | step _ hk _ => exact hk

/-- Descendants lie strictly downstream: `d` is never its own descendant. -/
theorem desc_strict {F : Bank} {L : List Nat} {d k : Nat} (h : Desc F L d k) :
    (F d).level < (F k).level := by
  induction h with
  | base _ _ e => exact e.1
  | step _ _ e ih => have := e.1; omega

theorem taint_witness (F : Bank) (L : List Nat) (d : Nat) :
    ∀ t j, taintBy reads F L d t j = true →
      ∃ w ∈ L, (F w).level < t ∧ (F w).delta j ≠ 0 ∧ (w = d ∨ Desc F L d w) := by
  intro t
  induction t with
  | zero => intro j h; simp [taintBy] at h
  | succ t ih =>
    intro j h
    rcases (taint_succ reads F L d t j).mp h with hp | ⟨i, hi, e, z, hd⟩
    · obtain ⟨w, hw, lt, nz, c⟩ := ih j hp
      exact ⟨w, hw, by omega, nz, c⟩
    · refine ⟨i, hi, by omega, z, ?_⟩
      rcases hd with hid | ⟨a, ha, hta⟩
      · exact Or.inl hid
      · right
        obtain ⟨w, hw, lt, nz, c⟩ := ih a hta
        have edge : Edge F w i := ⟨by omega, a, ha, nz⟩
        rcases c with hwd | dw
        · subst hwd
          exact Desc.base hw hi edge
        · exact Desc.step dw hi edge

theorem desc_tainted {F : Bank} {L : List Nat} {d k : Nat} (h : Desc F L d k) :
    ∃ a ∈ reads (F k), taintBy reads F L d (F k).level a = true := by
  induction h with
  | base hd _ e =>
    obtain ⟨lt, a, ha, nz⟩ := e
    have h1 : taintBy reads F L d ((F d).level + 1) a = true :=
      (taint_succ reads F L d _ a).mpr (Or.inr ⟨d, hd, rfl, nz, Or.inl rfl⟩)
    exact ⟨a, ha, taint_mono reads F L d h1 _ (by omega)⟩
  | step di _ e ih =>
    obtain ⟨lt, a, ha, nz⟩ := e
    obtain ⟨b, hb, htb⟩ := ih
    have h1 : taintBy reads F L d ((F _).level + 1) a = true :=
      (taint_succ reads F L d _ a).mpr
        (Or.inr ⟨_, desc_mem di, rfl, nz, Or.inr ⟨b, hb, htb⟩⟩)
    exact ⟨a, ha, taint_mono reads F L d h1 _ (by omega)⟩

/-- **Theorem (computable closure == causal descendants).** -/
theorem affected_iff_desc (F : Bank) (L : List Nat) (d : Nat) {k : Nat} (hk : k ∈ L) :
    affectedBy reads F L d k = true ↔ (k = d ∨ Desc F L d k) := by
  constructor
  · intro h
    simp only [affectedBy, Bool.or_eq_true, decide_eq_true_eq] at h
    rcases h with hkd | hany
    · exact Or.inl hkd
    · obtain ⟨a, ha, hta⟩ := List.any_eq_true.mp hany
      obtain ⟨w, hw, lt, nz, c⟩ := taint_witness F L d _ a hta
      have edge : Edge F w k := ⟨lt, a, ha, nz⟩
      rcases c with hwd | dw
      · subst hwd
        exact Or.inr (Desc.base hw hk edge)
      · exact Or.inr (Desc.step dw hk edge)
  · intro h
    rcases h with hkd | dk
    · simp [affectedBy, hkd]
    · obtain ⟨a, ha, hta⟩ := desc_tainted dk
      have : (reads (F k)).any (taintBy reads F L d (F k).level) = true :=
        List.any_eq_true.mpr ⟨a, ha, hta⟩
      simp [affectedBy, this]


/-- Flips (on→off excitation loss AND off→on disinhibition) happen only on `Desc(d)`. -/
theorem fire_change_only_on_descendants (F : Bank) (L : List Nat) (d : Nat) (x : Vec)
    {i : Nat} (hi : i ∈ L) (hne : i ≠ d)
    (flip : memo F L x i ≠ fireOn (F i) (run F (cut d L) x (F i).level)) : Desc F L d i := by
  cases h : affectedBy reads F L d i
  · exact absurd (unaffected_reuse F L d x h) flip
  · exact ((affected_iff_desc F L d hi).mp h).resolve_left hne

/-- Contrapositive bracket for NON-monotone gates: outside `{d} ∪ Desc(d)` the hot and
cold fired sets agree exactly (no spurious activation, no spurious loss). -/
theorem nondesc_fire_preserved (F : Bank) (L : List Nat) (d : Nat) (x : Vec)
    {i : Nat} (hi : i ∈ L) (hne : i ≠ d) (hnd : ¬ Desc F L d i) :
    memo F L x i = fireOn (F i) (run F (cut d L) x (F i).level) := by
  cases h : affectedBy reads F L d i
  · exact unaffected_reuse F L d x h
  · exact absurd (((affected_iff_desc F L d hi).mp h).resolve_left hne) hnd

/-! ## 5. Sharp converse: reusing one flipped unique writer breaks `Hot == Cold` -/

theorem term_self (F : Bank) (v : Vote) (y : Vec) (j i : Nat) :
    term F v (F i).level y j i = if v i y then (F i).delta j else 0 := by
  simp [term]

/-- **Necessity.** If `R` reuses an agent `i` whose archived bit differs from its cold
bit, and `i` is the unique writer of axis `j` in its stratum, then `Hot ≠ Cold` at
axis `j` right after wave `level i`, even when all earlier waves agreed. -/
theorem reuse_flip_breaks (F : Bank) (L : List Nat) (d : Nat) (R : Nat → Bool) (x : Vec)
    {i j : Nat} (nd : (cut d L).Nodup) (hi : i ∈ cut d L) (hR : R i = false)
    (hz : (F i).delta j ≠ 0)
    (huniq : ∀ k ∈ cut d L, k ≠ i → (F k).level = (F i).level → (F k).delta j = 0)
    (hpre : hot F L d R x (F i).level j = run F (cut d L) x (F i).level j)
    (flip : memo F L x i ≠ fireOn (F i) (run F (cut d L) x (F i).level)) :
    hot F L d R x ((F i).level + 1) j ≠ run F (cut d L) x ((F i).level + 1) j := by
  have off : ∀ (v : Vote) (y : Vec), ∀ k ∈ cut d L, k ≠ i →
      term F v (F i).level y j k = 0 := by
    intro v y k hk ne
    by_cases e : (F k).level = (F i).level
    · simp [term, e, huniq k hk ne e]
    · simp [term, e]
  show hot F L d R x (F i).level j +
      tally (term F (replayVote F R (memo F L x)) (F i).level
        (hot F L d R x (F i).level) j) (cut d L) ≠
    run F (cut d L) x (F i).level j +
      tally (term F (fresh F) (F i).level (run F (cut d L) x (F i).level) j) (cut d L)
  rw [tally_single nd hi (off _ _), tally_single nd hi (off _ _), hpre, term_self, term_self]
  rw [show replayVote F R (memo F L x) i (hot F L d R x (F i).level) = memo F L x i by
    simp [replayVote, hR]]
  rw [show fresh F i (run F (cut d L) x (F i).level) =
    fireOn (F i) (run F (cut d L) x (F i).level) from rfl]
  cases hm : memo F L x i <;> cases hf : fireOn (F i) (run F (cut d L) x (F i).level) <;>
    simp [hm, hf] at flip ⊢ <;> omega

/-! ## 6. `k!` enrollment-order invariance of hot replay and cold run -/

theorem walk_perm (F : Bank) (v : Vote) {L M : List Nat} (e : List.Perm L M) (x : Vec) :
    ∀ t, walk F L v x t = walk F M v x t := by
  intro t
  induction t with
  | zero => rfl
  | succ t ih =>
    funext j
    show walk F L v x t j + tally (term F v t (walk F L v x t) j) L =
      walk F M v x t j + tally (term F v t (walk F M v x t) j) M
    rw [ih, tally_perm _ e]

theorem cold_perm (F : Bank) (d : Nat) {L M : List Nat} (e : List.Perm L M) (x : Vec)
    (t : Nat) : run F (cut d L) x t = run F (cut d M) x t :=
  walk_perm F (fresh F) (List.Perm.filter _ e) x t

theorem hot_perm (F : Bank) (d : Nat) (R : Nat → Bool) {L M : List Nat}
    (e : List.Perm L M) (x : Vec) (t : Nat) : hot F L d R x t = hot F M d R x t := by
  have hm : memo F L x = memo F M x := by
    funext i
    unfold memo run
    rw [walk_perm F (fresh F) e x]
  unfold hot
  rw [hm]
  exact walk_perm F _ (List.Perm.filter _ e) x t

/-! ## 7. Stratification: each wave is determined by strictly lower strata -/

def below (F : Bank) (t : Nat) (L : List Nat) : List Nat :=
  L.filter (fun i => decide ((F i).level < t))

theorem stratum_isolation (F : Bank) (L : List Nat) (x : Vec) (t : Nat) :
    ∀ s, s ≤ t → run F L x s = run F (below F t L) x s := by
  intro s
  induction s with
  | zero => intro _; rfl
  | succ s ih =>
    intro hs
    funext j
    show run F L x s j + tally (term F (fresh F) s (run F L x s) j) L =
      run F (below F t L) x s j +
        tally (term F (fresh F) s (run F (below F t L) x s) j) (below F t L)
    rw [ih (by omega)]
    apply congrArg (fun v => run F (below F t L) x s j + v)
    apply tally_filter
    intro i _
    by_cases hl : (F i).level < t
    · simp [hl]
    · have hne : (F i).level ≠ s := by omega
      simp [term, hl, hne]

/-! ## 8. Concrete realizability witnesses and countermodels -/

def point (j : Nat) (v : Int) : Vec := fun k => if k = j then v else 0
def seed : Vec := point 0 2
def zero : Vec := fun _ => 0
def snap (y : Vec) : List Int := [y 0, y 1, y 2, y 3, y 4, y 5, y 6, y 7]

/-- Stratified excitation/inhibition bank (indices are internal addresses only).
`0 → 1 → 2` excitatory chain; `3` is excited by `c1` and INHIBITED by `c2`;
`4` is an independent upstream branch; `5` reads `3`'s deposit; `6` is a
gate-insensitive reader of `c2`. -/
def inhBank : Bank
  | 0 => ⟨0, [0], [], fun e _ => decide (e = [2]), point 1 2⟩
  | 1 => ⟨1, [1], [], fun e _ => decide (e = [2]), point 2 2⟩
  | 2 => ⟨2, [2], [], fun e _ => decide (e = [2]), point 3 2⟩
  | 3 => ⟨2, [1], [2], fun e i => decide (e = [2]) && !decide (i = [2]), point 4 5⟩
  | 4 => ⟨1, [0], [], fun e _ => decide (e = [2]), point 5 7⟩
  | 5 => ⟨3, [4], [], fun e _ => decide (e = [5]), point 6 1⟩
  | 6 => ⟨2, [2], [], fun _ _ => true, point 7 1⟩
  | _ => ⟨0, [], [], fun _ _ => false, fun _ => 0⟩

def inhL : List Nat := [0, 1, 2, 3, 4, 5, 6]

/-- Agents whose archived bit differs from the cold bit after excising `d`. -/
def flipped (F : Bank) (L : List Nat) (d : Nat) (x : Vec) : List Nat :=
  (cut d L).filter (fun i => memo F L x i != fireOn (F i) (run F (cut d L) x (F i).level))

/-- **Witness (stratified inhibition, Hot == Cold).** Excising the mid-chain agent `1`
turns `2` off, disinhibits `3`, which then fires `5`; the canonical replay set is
`{1,2,3,5,6}`, the flipped set is `{2,3,5}`, upstream `0` and independent `4` are reused
bit-for-bit, and the hot replay equals the cold run. -/
theorem inhibition_witness :
    snap (run inhBank inhL seed 4) = [2, 2, 2, 2, 0, 7, 0, 1] ∧
    snap (run inhBank (cut 1 inhL) seed 4) = [2, 2, 0, 0, 5, 7, 1, 1] ∧
    inhL.filter (affectedBy reads inhBank inhL 1) = [1, 2, 3, 5, 6] ∧
    flipped inhBank inhL 1 seed = [2, 3, 5] ∧
    snap (hot inhBank inhL 1 (affectedBy reads inhBank inhL 1) seed 4) =
      [2, 2, 0, 0, 5, 7, 1, 1] := by
  decide

/-- **Both flip directions are realized inside `Desc`** (non-monotone bracket is two-sided). -/
theorem both_flip_directions :
    memo inhBank inhL seed 2 = true ∧
    fireOn (inhBank 2) (run inhBank (cut 1 inhL) seed 2) = false ∧
    memo inhBank inhL seed 3 = false ∧
    fireOn (inhBank 3) (run inhBank (cut 1 inhL) seed 2) = true := by
  decide

/-- **Countermodel (monotone no-spurious bracket fails under inhibition).** The cold
fired set is NOT a subset of the hot fired set. -/
theorem no_spurious_fails_with_inhibition :
    (cut 1 inhL).filter (fun i => fireOn (inhBank i) (run inhBank (cut 1 inhL) seed
      (inhBank i).level)) = [0, 3, 4, 5, 6] ∧
    inhL.filter (memo inhBank inhL seed) = [0, 1, 2, 4, 6] := by
  decide

/-- **Countermodel (inhibitory reads are necessary edges).** A planner that tracks only
excitatory reads replays `{1,2,6}`, reuses the stale `off` bit of the disinhibited agent
`3`, and the hot run diverges from the cold run. -/
theorem posTaint_misses_disinhibition :
    inhL.filter (affectedBy Agent.exc inhBank inhL 1) = [1, 2, 6] ∧
    snap (hot inhBank inhL 1 (affectedBy Agent.exc inhBank inhL 1) seed 4) =
      [2, 2, 0, 0, 0, 7, 0, 1] ∧
    snap (hot inhBank inhL 1 (affectedBy Agent.exc inhBank inhL 1) seed 4) ≠
      snap (run inhBank (cut 1 inhL) seed 4) := by
  decide

/-- **Witness (`Desc` is graph-minimal, not instance-minimal).** Agent `6` is a
descendant whose gate ignores its read; replaying only the flipped set `{2,3,5}` is
already exact (instance of `flip_cover_exact`). -/
theorem insensitive_overapprox_witness :
    affectedBy reads inhBank inhL 1 6 = true ∧
    memo inhBank inhL seed 6 = fireOn (inhBank 6) (run inhBank (cut 1 inhL) seed 2) ∧
    snap (hot inhBank inhL 1 (fun i => [2, 3, 5].contains i) seed 4) =
      snap (run inhBank (cut 1 inhL) seed 4) := by
  decide

/-- **Witness (`k!` invariance on the inhibition bank).** -/
theorem inhibition_perm_witness (t : Nat) :
    hot inhBank inhL 1 (affectedBy reads inhBank inhL 1) seed t =
      hot inhBank inhL.reverse 1 (affectedBy reads inhBank inhL 1) seed t :=
  hot_perm inhBank 1 _ (List.reverse_perm inhL).symm seed t

/-- Domino chain: agent `i` (stratum `i`) fires on `c_i = 2` and writes `c_{i+1} = 2`. -/
def domino : Bank := fun i => ⟨i, [i], [], fun e _ => decide (e = [2]), point (i+1) 2⟩

/-- **Witness (Upper == Lower).** On the chain every descendant flips, so the flipped set
equals `Desc(d)`: no graph-determined replay set smaller than `Desc` is exact here. -/
theorem domino_minimal_witness :
    (List.range 6).filter (affectedBy reads domino (List.range 6) 2) = [2, 3, 4, 5] ∧
    flipped domino (List.range 6) 2 seed = [3, 4, 5] ∧
    snap (hot domino (List.range 6) 2 (affectedBy reads domino (List.range 6) 2) seed 6) =
      [2, 2, 2, 0, 0, 0, 0, 0] ∧
    snap (run domino (cut 2 (List.range 6)) seed 6) = [2, 2, 2, 0, 0, 0, 0, 0] := by
  decide

/-- **Countermodel (necessity, concrete).** Reusing the flipped descendant `4` of the
domino (unique writer of `c5`) breaks `Hot == Cold`. -/
theorem domino_reuse_breaks :
    snap (hot domino (List.range 6) 2 (fun i => [2, 3, 5].contains i) seed 6) =
      [2, 2, 2, 0, 0, 2, 2, 0] ∧
    snap (hot domino (List.range 6) 2 (fun i => [2, 3, 5].contains i) seed 6) ≠
      snap (run domino (cut 2 (List.range 6)) seed 6) := by
  decide

/-- OR-derivation bank: `2` fires if EITHER `c1` or `c2` is set. -/
def orBank : Bank
  | 0 => ⟨0, [0], [], fun e _ => decide (e = [2]), point 1 2⟩
  | 1 => ⟨0, [0], [], fun e _ => decide (e = [2]), point 2 2⟩
  | 2 => ⟨1, [1, 2], [], fun e _ => decide (e ≠ [0, 0]), point 3 2⟩
  | _ => ⟨0, [], [], fun _ _ => false, fun _ => 0⟩

def orL : List Nat := [0, 1, 2]

/-- **Countermodel (replay, do not subtract).** Naive pruning `F \ ({d} ∪ Desc d)` drops the
alternatively-supported agent `2`; descendant replay keeps it and equals the cold run. -/
theorem naive_prune_overprunes :
    orL.filter (memo orBank orL seed) = [0, 1, 2] ∧
    orL.filter (fun i => memo orBank orL seed i && !affectedBy reads orBank orL 0 i) = [1] ∧
    (cut 0 orL).filter (memo orBank (cut 0 orL) seed) = [1, 2] ∧
    snap (hot orBank orL 0 (affectedBy reads orBank orL 0) seed 2) =
      snap (run orBank (cut 0 orL) seed 2) := by
  decide

/-- In-place (non-stratified) evaluation of one wave: each agent reads the stream already
updated by the agents listed before it, so inhibition can act inside one stratum. -/
def inPlace (F : Bank) (t : Nat) : List Nat → Vec → Vec
  | [], y => y
  | i :: is, y => inPlace F t is
      (if (F i).level = t ∧ fireOn (F i) y = true then fun j => y j + (F i).delta j else y)

/-- Two same-stratum agents that inhibit each other. -/
def mutBank : Bank
  | 0 => ⟨0, [], [1], fun _ i => decide (i = [0]), point 0 1⟩
  | 1 => ⟨0, [], [0], fun _ i => decide (i = [0]), point 1 1⟩
  | _ => ⟨0, [], [], fun _ _ => false, fun _ => 0⟩

/-- **Countermodel (stratification is necessary).** With inhibition inside one stratum,
in-place evaluation depends on enrollment order; the synchronous stratified semantics
gives one answer for both orders. -/
theorem same_stratum_inhibition_order_dependent :
    (inPlace mutBank 0 [0, 1] zero 0, inPlace mutBank 0 [0, 1] zero 1) = (1, 0) ∧
    (inPlace mutBank 0 [1, 0] zero 0, inPlace mutBank 0 [1, 0] zero 1) = (0, 1) ∧
    (run mutBank [0, 1] zero 1 0, run mutBank [0, 1] zero 1 1) = (1, 1) ∧
    (run mutBank [1, 0] zero 1 0, run mutBank [1, 0] zero 1 1) = (1, 1) := by
  decide

/-- **Witness (upstream waves reused bit-for-bit, full vector).** -/
theorem upstream_witness (t : Nat) (ht : t ≤ 1) :
    run inhBank inhL seed t = run inhBank (cut 1 inhL) seed t :=
  upstream_waves_bitwise inhBank inhL 1 seed ht

end Jubilee.V6.M15

#print axioms Jubilee.V6.M15.tally_congr
#print axioms Jubilee.V6.M15.tally_filter
#print axioms Jubilee.V6.M15.tally_zero
#print axioms Jubilee.V6.M15.tally_single
#print axioms Jubilee.V6.M15.tally_perm
#print axioms Jubilee.V6.M15.fire_congr
#print axioms Jubilee.V6.M15.taint_succ
#print axioms Jubilee.V6.M15.taint_zero
#print axioms Jubilee.V6.M15.taint_succ_false
#print axioms Jubilee.V6.M15.taint_mono
#print axioms Jubilee.V6.M15.taint_after
#print axioms Jubilee.V6.M15.untainted_exact
#print axioms Jubilee.V6.M15.unaffected_reads_clean
#print axioms Jubilee.V6.M15.unaffected_reuse
#print axioms Jubilee.V6.M15.upstream_waves_bitwise
#print axioms Jubilee.V6.M15.upstream_agents_unaffected
#print axioms Jubilee.V6.M15.flip_cover_exact
#print axioms Jubilee.V6.M15.descendant_replay_exact
#print axioms Jubilee.V6.M15.descendant_replay_canonical
#print axioms Jubilee.V6.M15.desc_mem
#print axioms Jubilee.V6.M15.desc_strict
#print axioms Jubilee.V6.M15.taint_witness
#print axioms Jubilee.V6.M15.desc_tainted
#print axioms Jubilee.V6.M15.affected_iff_desc
#print axioms Jubilee.V6.M15.fire_change_only_on_descendants
#print axioms Jubilee.V6.M15.nondesc_fire_preserved
#print axioms Jubilee.V6.M15.term_self
#print axioms Jubilee.V6.M15.reuse_flip_breaks
#print axioms Jubilee.V6.M15.walk_perm
#print axioms Jubilee.V6.M15.cold_perm
#print axioms Jubilee.V6.M15.hot_perm
#print axioms Jubilee.V6.M15.stratum_isolation
#print axioms Jubilee.V6.M15.inhibition_witness
#print axioms Jubilee.V6.M15.both_flip_directions
#print axioms Jubilee.V6.M15.no_spurious_fails_with_inhibition
#print axioms Jubilee.V6.M15.posTaint_misses_disinhibition
#print axioms Jubilee.V6.M15.insensitive_overapprox_witness
#print axioms Jubilee.V6.M15.inhibition_perm_witness
#print axioms Jubilee.V6.M15.domino_minimal_witness
#print axioms Jubilee.V6.M15.domino_reuse_breaks
#print axioms Jubilee.V6.M15.naive_prune_overprunes
#print axioms Jubilee.V6.M15.same_stratum_inhibition_order_dependent
#print axioms Jubilee.V6.M15.upstream_witness
