import Init

/-!
# V9-M03 — Static `K_max` / `R_max` in-place CUDA-graph SGMV bank, `-0.0` zero-sentinel
# preservation and the sticky first-term symL1 guard (Stage-2 miner 03 / 42, Domain F1, Claude)

Fuses Claude Stage-1 `F1-B04` (CUDA-graph replay vs. rebuild-on-miss banks) with Track-B Stage-1
`F1-B03` (static-shape breaks, `-0.0` sentinel flip, `R_PAD` cliff, mid-graph host sync), and adds
the two kernel-epilogue items found while reading `sgmv_exact_z_triton.py` for this module:

* the row-canonical PyTorch fallback seeds `row_l1` with term 0 WITHOUT checking it against the
  budget (only later terms are checked), and
* it writes the overflow flag with `overflow_flag_out.copy_(...)`, which OVERWRITES an earlier
  overflow when the same device flag is reused across launches.

Parts:
* Part A — address-level obstruction: a rebuild at a fresh address leaves a captured graph reading
           the old bank, and a recycled freed address poisons it (`graph_reallocation_stale_obstruction`).
* Part B — the fix: fixed-address slot buffers allocated once, per-slot generation tags, TAGGED zero
           sentinels that never read memory, and masked skip-not-multiply addition.
           MAIN: `graph_replay_eq_cold` (replay of ONE capture after ANY in-place enroll/excise
           sequence equals the Cold readout), `k!` invariance, `K_max` padding/placement invariance,
           ABA generation fence, excised-slot unreachability, refusal dominance.
* Part C — signed zeros: `signed_zero_sentinel_flip` (unconditional sentinel add and count-gated
           select both flip `-0.0`), `static_sentinel_exact_parity` (static graph readout equals the
           dynamic `B = 1` readout, and returns the base bit pattern exactly on zero delta).
* Part D — exact first-term symL1 budget: `checked_budget_exact` (iff), the reject iff, and the
           first-term escape countermodel at the production budget `2^62 - 1`.
* Part E — sticky deferred overflow: `sticky_overflow_monoid`, launch-order invariance, the
           `copy_` erasure countermodel, and `sticky_budget_detects` (iff across launches).
* Part F — `R_max`: a batch-dependent pad width changes a rounding reduction (toy cliff); one global
           `R_max` makes the row reduction batch invariant; integer rank padding is exact.
* Part G — two concrete witnesses per main fix theorem, then `#print axioms`.

Scope: CPU-checked abstractions only. Device memory is a function from addresses to integer quanta,
the IEEE adder is abstract except for the `(-0) + (+0) = +0` clause (a special-lane model shows the
clause is consistent), and the `R_max` reduction is a toy rounding grid. Pure `Init`. No proof holes,
no custom postulates, no compiled-evaluation shortcuts (see `#print axioms`).
-/

set_option autoImplicit false

namespace JubileeV9.M03

/-! ## Part 0 — the exact integer accumulator -/

/-- Exact integer sum (the int64 exact-Z accumulator; overflow is handled by Part D). -/
def isum : List Int → Int
  | [] => 0
  | x :: xs => x + isum xs

theorem isum_append : ∀ xs ys : List Int, isum (xs ++ ys) = isum xs + isum ys
  | [], ys => by simp only [List.nil_append, isum]; omega
  | x :: xs, ys => by simp only [List.cons_append, isum, isum_append xs ys]; omega

theorem isum_replicate_zero : ∀ n, isum (List.replicate n (0 : Int)) = 0
  | 0 => rfl
  | n + 1 => by simp only [List.replicate, isum, isum_replicate_zero n]; omega

theorem isum_perm {l l' : List Int} (h : l.Perm l') : isum l = isum l' := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [isum]; rw [ih]
  | swap x y l => simp only [isum]; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-! ## Part A — dynamic reallocation vs. a captured graph -/

/-- Device memory: address ↦ output coordinate ↦ integer quantum. -/
abbrev Mem := Nat → Nat → Int

/-- Write a whole slot row `w` at address `a`. -/
def wr (m : Mem) (a : Nat) (w : Nat → Int) : Mem := fun x => if x = a then w else m x

/-- The current engine: a bump allocator and the address of the currently packed bank. -/
structure Dyn where
  mem : Mem
  next : Nat
  cur : Nat

/-- What `_get_or_pack_sgmv_bank` does on a miss: `torch.stack` into a FRESH allocation. -/
def repack (d : Dyn) (w : Nat → Int) : Dyn := ⟨wr d.mem d.next w, d.next + 1, d.next⟩

/-- The caching allocator hands the freed address `a` to an unrelated tensor holding `g`. -/
def recycle (d : Dyn) (a : Nat) (g : Nat → Int) : Dyn := ⟨wr d.mem a g, d.next, d.cur⟩

/-- A captured graph reads the address it captured. -/
def replayAt (cap : Nat) (m : Mem) (j : Nat) : Int := m cap j

/-- An eager launch reads whatever bank is current. -/
def eagerDyn (d : Dyn) (j : Nat) : Int := d.mem d.cur j

/-- **OBSTRUCTION A-1 (dynamic reallocation ⇒ stale replay).** After a repack at a fresh address,
the captured graph returns the OLD value while an eager launch returns the new one. -/
theorem graph_reallocation_stale_obstruction (d : Dyn) (w : Nat → Int) (hlt : d.cur < d.next)
    (j : Nat) (hw : w j ≠ eagerDyn d j) :
    replayAt d.cur (repack d w).mem j = eagerDyn d j ∧
      replayAt d.cur (repack d w).mem j ≠ eagerDyn (repack d w) j := by
  have hne : d.cur ≠ d.next := by omega
  have e1 : replayAt d.cur (repack d w).mem j = d.mem d.cur j := by
    simp [replayAt, repack, wr, hne]
  have e2 : eagerDyn (repack d w) j = w j := by simp [eagerDyn, repack, wr]
  refine ⟨e1, ?_⟩
  rw [e1, e2]
  exact fun h => hw h.symm

/-- **OBSTRUCTION A-2 (freed-address poisoning).** Once the old bank's address is recycled, the
captured graph reads whatever the new owner wrote there. -/
theorem graph_freed_address_poison (d : Dyn) (w g : Nat → Int) (j : Nat) :
    replayAt d.cur (recycle (repack d w) d.cur g).mem j = g j := by
  simp [replayAt, recycle, repack, wr]

def d0 : Dyn := ⟨fun a _ => if a = 0 then 7 else 0, 1, 0⟩

/-- **COUNTERMODEL A-C1 (concrete).** Replay reads `7` after the bank became `9`, and `-1` once the
freed address is recycled. -/
theorem stale_concrete :
    replayAt d0.cur (repack d0 (fun _ => 9)).mem 0 = 7 ∧
    eagerDyn (repack d0 (fun _ => 9)) 0 = 9 ∧
    replayAt d0.cur (recycle (repack d0 (fun _ => 9)) d0.cur (fun _ => -1)).mem 0 = -1 := by
  decide

/-! ## Part B — the static `K_max` in-place bank with generation tags and tagged sentinels -/

/-- Static bank: slot buffers live at FIXED addresses allocated once at startup. -/
structure Bank where
  mem : Mem
  addr : Nat → Nat
  gen : Nat → Nat
  live : Nat → Bool
  owner : Nat → Nat

def setF {α : Type} (f : Nat → α) (s : Nat) (v : α) : Nat → α := fun x => if x = s then v else f x

/-- In-place bank updates. `enroll` is `copy_` into slot `s`; `excise` is `zero_()` on slot `s`.
Both bump the slot's generation tag and neither changes any address. -/
inductive Op where
  | enroll (s sk : Nat) (w : Nat → Int)
  | excise (s : Nat)

def Op.slot : Op → Nat
  | .enroll s _ _ => s
  | .excise s => s

def Bank.step (B : Bank) : Op → Bank
  | .enroll s sk w =>
    { B with mem := wr B.mem (B.addr s) w, gen := setF B.gen s (B.gen s + 1),
             live := setF B.live s true, owner := setF B.owner s sk }
  | .excise s =>
    { B with mem := wr B.mem (B.addr s) (fun _ => 0), gen := setF B.gen s (B.gen s + 1),
             live := setF B.live s false }

def Bank.run (B : Bank) (ops : List Op) : Bank := ops.foldl Bank.step B

theorem step_addr (B : Bank) (o : Op) : (B.step o).addr = B.addr := by cases o <;> rfl

/-- Addresses never move: one capture stays valid for every in-place update sequence. -/
theorem run_addr : ∀ (ops : List Op) (B : Bank), (B.run ops).addr = B.addr
  | [], _ => rfl
  | o :: ops, B => by
    show ((B.step o).run ops).addr = B.addr
    rw [run_addr ops (B.step o), step_addr]

theorem step_gen_ge (B : Bank) (o : Op) (t : Nat) : B.gen t ≤ (B.step o).gen t := by
  cases o with
  | enroll s sk w =>
    show B.gen t ≤ setF B.gen s (B.gen s + 1) t
    unfold setF
    by_cases h : t = s
    · subst h; rw [ite_eq_left rfl]; omega
    · rw [ite_eq_right h]; exact Nat.le_refl _
  | excise s =>
    show B.gen t ≤ setF B.gen s (B.gen s + 1) t
    unfold setF
    by_cases h : t = s
    · subst h; rw [ite_eq_left rfl]; omega
    · rw [ite_eq_right h]; exact Nat.le_refl _

theorem step_gen_slot (B : Bank) (o : Op) : (B.step o).gen o.slot = B.gen o.slot + 1 := by
  cases o <;> simp [Bank.step, Op.slot, setF]

theorem run_gen_ge : ∀ (ops : List Op) (B : Bank) (t : Nat), B.gen t ≤ (B.run ops).gen t
  | [], _, _ => Nat.le_refl _
  | o :: ops, B, t => by
    show B.gen t ≤ ((B.step o).run ops).gen t
    exact Nat.le_trans (step_gen_ge B o t) (run_gen_ge ops (B.step o) t)

/-- Any update that touches slot `s` strictly raises its generation. -/
theorem run_gen_gt (s : Nat) :
    ∀ (ops : List Op) (B : Bank), (∃ o ∈ ops, o.slot = s) → B.gen s < (B.run ops).gen s
  | [], _, h => by
    obtain ⟨o, ho, _⟩ := h
    cases ho
  | o :: ops, B, h => by
    show B.gen s < ((B.step o).run ops).gen s
    by_cases ho : o.slot = s
    · have h1 : (B.step o).gen s = B.gen s + 1 := by rw [← ho]; exact step_gen_slot B o
      have h2 := run_gen_ge ops (B.step o) s
      rw [h1] at h2
      exact h2
    · obtain ⟨o', ho', hs⟩ := h
      have hm : o' ∈ ops := by
        rcases List.mem_cons.mp ho' with e | m
        · exact absurd (by rw [← e]; exact hs) ho
        · exact m
      have h1 := step_gen_ge B o s
      have h2 := run_gen_gt s ops (B.step o) ⟨o', hm, hs⟩
      exact Nat.lt_of_le_of_lt h1 h2

/-- The Cold source of truth: skill id ↦ coordinate ↦ integer quantum. -/
abbrev Logical := Nat → Nat → Int

/-- Slot addresses are distinct. -/
def Inj (B : Bank) : Prop := ∀ s t, B.addr s = B.addr t → s = t

/-- Coherence: every live slot holds exactly the logical weights of its resident skill. -/
def Coh (B : Bank) (L : Logical) : Prop :=
  ∀ s, B.live s = true → ∀ j, B.mem (B.addr s) j = L (B.owner s) j

/-- An enroll writes exactly the logical weights of the skill it loads. -/
def OpOK (L : Logical) : Op → Prop
  | .enroll _ sk w => ∀ j, w j = L sk j
  | .excise _ => True

theorem step_coh (B : Bank) (L : Logical) (hi : Inj B) (hc : Coh B L) (o : Op) (ho : OpOK L o) :
    Coh (B.step o) L := by
  intro t ht j
  cases o with
  | enroll s sk w =>
    have ho' : ∀ j, w j = L sk j := ho
    by_cases h : t = s
    · subst h
      simp [Bank.step, wr, setF, ho' j]
    · have hne : B.addr t ≠ B.addr s := fun e => h (hi t s e)
      have hl : B.live t = true := by
        simp only [Bank.step, setF, ite_eq_right h] at ht
        exact ht
      simp only [Bank.step, wr, setF, ite_eq_right h, ite_eq_right hne]
      exact hc t hl j
  | excise s =>
    by_cases h : t = s
    · subst h
      simp [Bank.step, setF] at ht
    · have hne : B.addr t ≠ B.addr s := fun e => h (hi t s e)
      have hl : B.live t = true := by
        simp only [Bank.step, setF, ite_eq_right h] at ht
        exact ht
      simp only [Bank.step, wr, ite_eq_right hne]
      exact hc t hl j

theorem run_coh (L : Logical) :
    ∀ (ops : List Op) (B : Bank), Inj B → Coh B L → (∀ o ∈ ops, OpOK L o) → Coh (B.run ops) L
  | [], _, _, hc, _ => hc
  | o :: ops, B, hi, hc, hops => by
    show Coh ((B.step o).run ops) L
    apply run_coh L ops (B.step o)
    · intro s t e
      rw [step_addr] at e
      exact hi s t e
    · exact step_coh B L hi hc o (hops o (by simp))
    · intro o' h'
      exact hops o' (by simp [h'])

/-- A static row-index entry. `none` is the TAGGED zero sentinel: it never reads device memory, so
it cannot alias a real skill. `some (s, g)` reads slot `s`, pinned at generation `g`. -/
abbrev Entry := Option (Nat × Nat)

def entryOK (B : Bank) : Entry → Bool
  | none => true
  | some p => decide (B.gen p.1 = p.2) && B.live p.1

def rowOK (B : Bank) (row : List Entry) : Bool := row.all (entryOK B)

/-- What the captured graph reads for one entry, through the CAPTURED address table. -/
def entryRead (m : Mem) (cap : Nat → Nat) (j : Nat) : Entry → Int
  | none => 0
  | some p => m (cap p.1) j

def accRow (m : Mem) (cap : Nat → Nat) (row : List Entry) (j : Nat) : Int :=
  isum (row.map (entryRead m cap j))

/-- Masked skip-not-multiply addition: write the base bytes whenever the exact accumulator is `0`. -/
def zskip (add : Nat → Nat → Nat) (dec : Int → Nat) (b : Nat) (a : Int) : Nat :=
  if a = 0 then b else add b (dec a)

/-- Captured-graph readout. The sticky overflow flag and the generation check are consumed ON
DEVICE by a branchless select (no host sync); otherwise masked skip-not-multiply addition. -/
def graphOut (add : Nat → Nat → Nat) (dec : Int → Nat) (refusal : Nat → Nat) (ovf : Bool)
    (cap : Nat → Nat) (B : Bank) (row : List Entry) (b : Nat → Nat) (j : Nat) : Nat :=
  if (ovf || !rowOK B row) = true then refusal j else zskip add dec (b j) (accRow B.mem cap row j)

/-- The skills a row resolves to. -/
def skillsOf (B : Bank) : List Entry → List Nat
  | [] => []
  | none :: rest => skillsOf B rest
  | some p :: rest => B.owner p.1 :: skillsOf B rest

def coldAcc (L : Logical) (seg : List Nat) (j : Nat) : Int := isum (seg.map fun k => L k j)

/-- Cold: recompute from scratch from the logical weights of exactly the active skills (`B = 1`). -/
def coldOut (add : Nat → Nat → Nat) (dec : Int → Nat) (L : Logical) (seg : List Nat)
    (b : Nat → Nat) (j : Nat) : Nat :=
  zskip add dec (b j) (coldAcc L seg j)

theorem rowOK_append (B : Bank) :
    ∀ r1 r2 : List Entry, rowOK B (r1 ++ r2) = (rowOK B r1 && rowOK B r2)
  | [], _ => rfl
  | e :: r1, r2 => by
    show (entryOK B e && rowOK B (r1 ++ r2)) = ((entryOK B e && rowOK B r1) && rowOK B r2)
    rw [rowOK_append B r1 r2, Bool.and_assoc]

theorem rowOK_replicate_none (B : Bank) : ∀ n, rowOK B (List.replicate n none) = true
  | 0 => rfl
  | n + 1 => rowOK_replicate_none B n

theorem accRow_append (m : Mem) (cap : Nat → Nat) (r1 r2 : List Entry) (j : Nat) :
    accRow m cap (r1 ++ r2) j = accRow m cap r1 j + accRow m cap r2 j := by
  simp only [accRow, List.map_append, isum_append]

/-- **THEOREM B-0 (tagged sentinels read nothing).** Sentinel entries contribute exact integer `0`
whatever the device memory holds (stale weights, recycled garbage). -/
theorem sentinel_reads_nothing (m : Mem) (cap : Nat → Nat) (j : Nat) :
    ∀ n, accRow m cap (List.replicate n none) j = 0
  | 0 => rfl
  | n + 1 => by
    show 0 + accRow m cap (List.replicate n none) j = 0
    rw [sentinel_reads_nothing m cap j n]
    rfl

theorem accRow_eq_cold (B : Bank) (L : Logical) (hc : Coh B L) (j : Nat) :
    ∀ row : List Entry, rowOK B row = true →
      accRow B.mem B.addr row j = coldAcc L (skillsOf B row) j
  | [], _ => rfl
  | none :: rest, h => by
    have h' : rowOK B rest = true := h
    show 0 + accRow B.mem B.addr rest j = coldAcc L (skillsOf B rest) j
    rw [accRow_eq_cold B L hc j rest h']
    omega
  | some p :: rest, h => by
    have h2 : (entryOK B (some p) && rowOK B rest) = true := h
    simp only [entryOK, Bool.and_eq_true] at h2
    obtain ⟨⟨_, hl⟩, hr⟩ := h2
    show B.mem (B.addr p.1) j + accRow B.mem B.addr rest j =
      L (B.owner p.1) j + coldAcc L (skillsOf B rest) j
    rw [hc p.1 hl j, accRow_eq_cold B L hc j rest hr]

/-- **MAIN FIX THEOREM B-1 (`graph_replay_eq_cold`).** Capture once against a coherent static bank
with distinct slot addresses. After ANY sequence of in-place enroll/excise updates, replaying that
capture on any row that passes the generation check gives exactly the Cold readout of the skills
the row resolves to, for every adder, decoder and base bit pattern. -/
theorem graph_replay_eq_cold (add : Nat → Nat → Nat) (dec : Int → Nat) (refusal : Nat → Nat)
    (B0 : Bank) (L : Logical) (hi : Inj B0) (hc : Coh B0 L) (ops : List Op)
    (hops : ∀ o ∈ ops, OpOK L o) (row : List Entry) (hok : rowOK (B0.run ops) row = true)
    (b : Nat → Nat) (j : Nat) :
    graphOut add dec refusal false B0.addr (B0.run ops) row b j =
      coldOut add dec L (skillsOf (B0.run ops) row) b j := by
  have hcoh := run_coh L ops B0 hi hc hops
  have ha : B0.addr = (B0.run ops).addr := (run_addr ops B0).symm
  unfold graphOut coldOut
  rw [hok, ha, accRow_eq_cold (B0.run ops) L hcoh j row hok]
  simp

theorem all_perm {α : Type} (p : α → Bool) {l l' : List α} (h : l.Perm l') : l.all p = l'.all p := by
  apply Bool.eq_iff_iff.mpr
  simp only [List.all_eq_true]
  exact ⟨fun H x hx => H x (h.mem_iff.mpr hx), fun H x hx => H x (h.mem_iff.mp hx)⟩

/-- **THEOREM B-2 (`k!` and slot-placement invariance).** Any permutation of a row's entries
(including where the sentinels sit) leaves the replayed bytes unchanged. -/
theorem graph_perm_invariant (add : Nat → Nat → Nat) (dec : Int → Nat) (refusal : Nat → Nat)
    (ovf : Bool) (cap : Nat → Nat) (B : Bank) {r1 r2 : List Entry} (h : r1.Perm r2)
    (b : Nat → Nat) (j : Nat) :
    graphOut add dec refusal ovf cap B r1 b j = graphOut add dec refusal ovf cap B r2 b j := by
  have h1 : rowOK B r1 = rowOK B r2 := all_perm (entryOK B) h
  have h2 : accRow B.mem cap r1 j = accRow B.mem cap r2 j :=
    isum_perm (h.map (entryRead B.mem cap j))
  unfold graphOut
  rw [h1, h2]

/-- **THEOREM B-3 (`k!` invariance of Cold).** -/
theorem cold_perm_invariant (add : Nat → Nat → Nat) (dec : Int → Nat) (L : Logical)
    {s1 s2 : List Nat} (h : s1.Perm s2) (b : Nat → Nat) (j : Nat) :
    coldOut add dec L s1 b j = coldOut add dec L s2 b j := by
  have e := isum_perm (h.map (fun k => L k j))
  unfold coldOut coldAcc
  rw [e]

/-- Static-shape row: the active entries, then tagged sentinels up to `K_max`. -/
def padRow (row : List Entry) (kmax : Nat) : List Entry :=
  row ++ List.replicate (kmax - row.length) none

/-- **THEOREM B-4 (`K_max` sentinel padding is exact for every `0 ≤ k ≤ K_max`).** -/
theorem sentinel_pad_exact (add : Nat → Nat → Nat) (dec : Int → Nat) (refusal : Nat → Nat)
    (ovf : Bool) (cap : Nat → Nat) (B : Bank) (row : List Entry) (kmax : Nat) (b : Nat → Nat)
    (j : Nat) :
    graphOut add dec refusal ovf cap B (padRow row kmax) b j =
      graphOut add dec refusal ovf cap B row b j := by
  unfold graphOut padRow
  rw [rowOK_append, rowOK_replicate_none, Bool.and_true, accRow_append, sentinel_reads_nothing,
    Int.add_zero]

/-- **THEOREM B-5 (ABA generation fence).** If any update touched slot `s` after a request pinned
`(s, gen)`, every row carrying that pin fails the generation check, even when the slot was
refilled with a different skill (slot recycling ABA). -/
theorem aba_generation_fence (B : Bank) (ops : List Op) (s : Nat) (rest : List Entry)
    (htouch : ∃ o ∈ ops, o.slot = s) :
    rowOK (B.run ops) (some (s, B.gen s) :: rest) = false := by
  have hlt := run_gen_gt s ops B htouch
  have hne : (B.run ops).gen s ≠ B.gen s := (Nat.ne_of_lt hlt).symm
  show ((decide ((B.run ops).gen s = B.gen s) && (B.run ops).live s) && rowOK (B.run ops) rest) = false
  rw [decide_eq_false hne]
  rfl

/-- **THEOREM B-6 (fail-closed dominance).** A sticky overflow or a stale row forces the refusal,
whatever the bank, the base bytes and the adder. -/
theorem refusal_dominates (add : Nat → Nat → Nat) (dec : Int → Nat) (refusal : Nat → Nat)
    (ovf : Bool) (cap : Nat → Nat) (B : Bank) (row : List Entry) (b : Nat → Nat) (j : Nat)
    (h : ovf = true ∨ rowOK B row = false) :
    graphOut add dec refusal ovf cap B row b j = refusal j := by
  cases h with
  | inl h => simp [graphOut, h]
  | inr h => simp [graphOut, h]

/-- **THEOREM B-7 (Hot == Cold: an excised slot is unreachable).** After `zero_()` on slot `s`, no
accepted row can reference slot `s` at any generation. -/
theorem excise_unreachable (B : Bank) (s : Nat) (row : List Entry)
    (h : rowOK (B.step (.excise s)) row = true) : ∀ g, some (s, g) ∉ row := by
  intro g hm
  have e := List.all_eq_true.mp h (some (s, g)) hm
  simp [entryOK, Bank.step, setF] at e

/-- Untagged design: entries are bare slot ids and the sentinel is slot `0`. -/
def untaggedAcc (m : Mem) (cap : Nat → Nat) (row : List Nat) (j : Nat) : Int :=
  isum (row.map fun s => m (cap s) j)

def untaggedPad (row : List Nat) (kmax : Nat) : List Nat :=
  row ++ List.replicate (kmax - row.length) 0

/-! ## Part C — signed zeros at the bit-pattern level -/

/-- Binary interchange format on raw bit patterns (FP32, BF16). -/
structure Fmt where
  signP : Nat
  mantP : Nat
  expCnt : Nat

def fp32 : Fmt := ⟨2147483648, 8388608, 256⟩
def bf16 : Fmt := ⟨32768, 128, 256⟩

inductive Kind where
  | nan : Kind
  | inf : Bool → Kind
  | zero : Bool → Kind
  | fin : Bool → Kind
  deriving DecidableEq

def Fmt.sgn (F : Fmt) (x : Nat) : Bool := x / F.signP % 2 == 1
def Fmt.ex (F : Fmt) (x : Nat) : Nat := x / F.mantP % F.expCnt
def Fmt.man (F : Fmt) (x : Nat) : Nat := x % F.mantP

def Fmt.kind (F : Fmt) (x : Nat) : Kind :=
  if F.ex x = F.expCnt - 1 then (if F.man x = 0 then .inf (F.sgn x) else .nan)
  else if F.ex x = 0 ∧ F.man x = 0 then .zero (F.sgn x) else .fin (F.sgn x)

def Fmt.zeroBits (F : Fmt) (s : Bool) : Nat := if s then F.signP else 0
def Fmt.qnan (F : Fmt) : Nat := (F.expCnt - 1) * F.mantP + F.mantP / 2

/-- The single IEEE 754-2019 clause used here (§6.3 under roundTiesToEven): `(-0) + (+0) = +0`. -/
structure ZeroSumAdd (F : Fmt) where
  add : Nat → Nat → Nat
  negZero_posZero : add (F.zeroBits true) (F.zeroBits false) = F.zeroBits false

/-- Special-lane addition (NaN propagation, signed-zero sums, `x + (±0) = x`). Finite + finite
nonzero is not modeled; no theorem below depends on it, every fix theorem quantifies over ALL adders. -/
def laneAdd (F : Fmt) (x y : Nat) : Nat :=
  match F.kind x, F.kind y with
  | .nan, _ => F.qnan
  | _, .nan => F.qnan
  | .zero s, .zero t => F.zeroBits (s && t)
  | .zero _, _ => y
  | _, .zero _ => x
  | _, _ => x

def lane32 : ZeroSumAdd fp32 := ⟨laneAdd fp32, by decide⟩
def lane16 : ZeroSumAdd bf16 := ⟨laneAdd bf16, by decide⟩

/-- Count-gated select (Track-B `F1-B03` `activeCnt = 0` select): adds the decoded delta whenever
the segment is nonempty, even when the active deltas cancel to `0`. -/
def cntGated (add : Nat → Nat → Nat) (dec : Int → Nat) (W : Logical) (seg : List Nat) (b : Nat)
    (j : Nat) : Nat :=
  match seg with
  | [] => b
  | _ :: _ => add b (dec (coldAcc W seg j))

/-- **OBSTRUCTION C-1 (`signed_zero_sentinel_flip`).** (a) Unconditionally adding the decoded zero
sentinel delta flips `-0.0` to `+0.0`. (b) A count-gated select still flips `-0.0` whenever the
active deltas cancel. (c) The masked zero-accumulator skip keeps `-0.0` in both cases. -/
theorem signed_zero_sentinel_flip {F : Fmt} (A : ZeroSumAdd F)
    (hF : F.zeroBits false ≠ F.zeroBits true) (dec : Int → Nat) (hd : dec 0 = F.zeroBits false) :
    A.add (F.zeroBits true) (dec 0) ≠ F.zeroBits true ∧
    (∀ (W : Logical) (seg : List Nat) (j : Nat), seg ≠ [] → coldAcc W seg j = 0 →
      cntGated A.add dec W seg (F.zeroBits true) j ≠ F.zeroBits true) ∧
    (∀ (W : Logical) (seg : List Nat) (j : Nat), coldAcc W seg j = 0 →
      zskip A.add dec (F.zeroBits true) (coldAcc W seg j) = F.zeroBits true) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [hd, A.negZero_posZero]
    exact hF
  · intro W seg j hne h0
    cases seg with
    | nil => exact absurd rfl hne
    | cons a t =>
      show A.add (F.zeroBits true) (dec (coldAcc W (a :: t) j)) ≠ F.zeroBits true
      rw [h0, hd, A.negZero_posZero]
      exact hF
  · intro W seg j h0
    rw [h0]
    simp [zskip]

/-- **MAIN FIX THEOREM C-2 (`static_sentinel_exact_parity`).** The static-shape graph readout,
padded to any `K_max` with tagged sentinels, equals the dynamic `B = 1` Cold readout for every
adder, decoder and base bit pattern (`-0.0`, `±inf`, NaN payloads), and on zero delta it returns the
base bit pattern exactly. -/
theorem static_sentinel_exact_parity (add : Nat → Nat → Nat) (dec : Int → Nat) (refusal : Nat → Nat)
    (B0 : Bank) (L : Logical) (hi : Inj B0) (hc : Coh B0 L) (ops : List Op)
    (hops : ∀ o ∈ ops, OpOK L o) (row : List Entry) (kmax : Nat)
    (hok : rowOK (B0.run ops) row = true) (b : Nat → Nat) (j : Nat) :
    graphOut add dec refusal false B0.addr (B0.run ops) (padRow row kmax) b j =
      coldOut add dec L (skillsOf (B0.run ops) row) b j ∧
    (coldAcc L (skillsOf (B0.run ops) row) j = 0 →
      graphOut add dec refusal false B0.addr (B0.run ops) (padRow row kmax) b j = b j) := by
  have main : graphOut add dec refusal false B0.addr (B0.run ops) (padRow row kmax) b j =
      coldOut add dec L (skillsOf (B0.run ops) row) b j := by
    rw [sentinel_pad_exact]
    exact graph_replay_eq_cold add dec refusal B0 L hi hc ops hops row hok b j
  refine ⟨main, fun h0 => ?_⟩
  rw [main]
  simp [coldOut, zskip, h0]

/-! ## Part D — the exact first-term symL1 budget -/

/-- Symmetric L1 mass of the quantized deltas. -/
def l1 : List Int → Nat
  | [] => 0
  | d :: ds => d.natAbs + l1 ds

/-- Check EVERY term, term 0 included, against the integer REMAINING budget. -/
def checkBudget : Nat → List Int → Option Nat
  | r, [] => some r
  | r, d :: ds => if d.natAbs ≤ r then checkBudget (r - d.natAbs) ds else none

/-- **MAIN FIX THEOREM D-1 (`checked_budget_exact`).** The checked guard succeeds with residual `r`
iff `Σ |dz| + r = M` (Upper == Lower: no false accept, no false reject). -/
theorem checked_budget_exact : ∀ (ds : List Int) (M r : Nat), checkBudget M ds = some r ↔ l1 ds + r = M
  | [], M, r => by
    show some M = some r ↔ 0 + r = M
    constructor
    · intro h
      cases h
      omega
    · intro h
      have e : r = M := by omega
      subst e
      rfl
  | d :: ds, M, r => by
    show (if d.natAbs ≤ M then checkBudget (M - d.natAbs) ds else none) = some r ↔
      d.natAbs + l1 ds + r = M
    by_cases h : d.natAbs ≤ M
    · rw [ite_eq_left h, checked_budget_exact ds (M - d.natAbs) r]
      constructor <;> intro h' <;> omega
    · rw [ite_eq_right h]
      constructor
      · intro h'
        cases h'
      · intro h'
        omega

/-- **THEOREM D-2 (reject iff).** The checked guard rejects iff the symL1 mass exceeds `M`. -/
theorem checked_budget_reject_iff (ds : List Int) (M : Nat) : checkBudget M ds = none ↔ M < l1 ds := by
  constructor
  · intro h
    have hc : ¬ (l1 ds ≤ M) := by
      intro hle
      have e := (checked_budget_exact ds M (M - l1 ds)).mpr (by omega)
      rw [h] at e
      cases e
    omega
  · intro h
    cases hc : checkBudget M ds with
    | none => rfl
    | some r =>
      have e := (checked_budget_exact ds M r).mp hc
      omega

/-- The current PyTorch fallback guard: `row_l1` is seeded by term 0 UNCHECKED; only terms `≥ 1`
are compared with `M - row_l1` (in int64, here `Int`). Returns the overflow flag. This models the
guard logic alone. In the engine a float pre-check `|x| > float(M)` runs first; it catches an
over-budget single term whenever `float(M) = M`, so the gap is only open where `float(M)` rounds
above `M`. At `M = 2^62 - 1` that leaves exactly `|dz| = 2^62` (measured in `verify.py` F7). -/
def naiveTail (M : Int) : Int → List Int → Bool
  | _, [] => false
  | l, d :: ds => decide (M - l < (d.natAbs : Int)) || naiveTail M (l + d.natAbs) ds

def naiveGuard (M : Int) : List Int → Bool
  | [] => false
  | d :: ds => naiveTail M d.natAbs ds

/-- **OBSTRUCTION D-3 (first-term escape).** For EVERY budget `M`, a single-term row with
`|dz| = M + 1` raises no flag under the unchecked-first-term guard, while the exact guard rejects. -/
theorem first_term_guard_escape (M : Nat) :
    naiveGuard (M : Int) [((M + 1 : Nat) : Int)] = false ∧
      checkBudget M [((M + 1 : Nat) : Int)] = none := by
  refine ⟨rfl, ?_⟩
  apply (checked_budget_reject_iff _ _).mpr
  show M < M + 1 + 0
  omega

/-! ## Part E — the sticky deferred overflow flag -/

/-- Device flag combined across launches by OR (`atomic_max` / `logical_or_` into one buffer). -/
def stickyFold (flags : List Bool) (init : Bool) : Bool := flags.foldl (· || ·) init

/-- The current fallback: `overflow_flag_out.copy_(ovf_any)` overwrites the flag on each launch. -/
def copyFold (flags : List Bool) (init : Bool) : Bool := flags.foldl (fun _ x => x) init

theorem sticky_fold_any : ∀ (fs : List Bool) (init : Bool), stickyFold fs init = (init || fs.any id)
  | [], init => by simp [stickyFold]
  | f :: fs, init => by
    show stickyFold fs (init || f) = (init || (f :: fs).any id)
    rw [sticky_fold_any fs (init || f)]
    simp [List.any_cons, Bool.or_assoc]

/-- **MAIN FIX THEOREM E-1 (`sticky_overflow_monoid`).** OR is a commutative idempotent monoid with
identity `false`, an overflow once raised is never erased by later launches, and the final flag
is exactly "some launch overflowed". -/
theorem sticky_overflow_monoid :
    (∀ a : Bool, (false || a) = a ∧ (a || false) = a) ∧
    (∀ a b c : Bool, ((a || b) || c) = (a || (b || c))) ∧
    (∀ a b : Bool, (a || b) = (b || a)) ∧
    (∀ a : Bool, (a || a) = a) ∧
    (∀ fs : List Bool, stickyFold fs true = true) ∧
    (∀ (fs : List Bool) (init : Bool), stickyFold fs init = (init || fs.any id)) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, sticky_fold_any⟩
  · intro a; cases a <;> exact ⟨rfl, rfl⟩
  · intro a b c; cases a <;> cases b <;> cases c <;> rfl
  · intro a b; cases a <;> cases b <;> rfl
  · intro a; cases a <;> rfl
  · intro fs; rw [sticky_fold_any]; rfl

/-- **THEOREM E-2 (launch-order invariance).** -/
theorem sticky_perm_invariant {fs gs : List Bool} (h : fs.Perm gs) (init : Bool) :
    stickyFold fs init = stickyFold gs init := by
  have e : fs.any id = gs.any id := by
    apply Bool.eq_iff_iff.mpr
    simp only [List.any_eq_true]
    exact ⟨fun ⟨x, hx, px⟩ => ⟨x, h.mem_iff.mp hx, px⟩, fun ⟨x, hx, px⟩ => ⟨x, h.mem_iff.mpr hx, px⟩⟩
  rw [sticky_fold_any, sticky_fold_any, e]

/-- **OBSTRUCTION E-3 (`copy_` erasure).** Any clean final launch erases every earlier overflow under
`copy_`; under sticky OR an overflow in the first launch survives every later launch. -/
theorem copy_flag_erases :
    (∀ (fs : List Bool) (init : Bool), copyFold (fs ++ [false]) init = false) ∧
    (∀ fs : List Bool, stickyFold (true :: fs) false = true) := by
  constructor
  · intro fs init
    simp [copyFold, List.foldl_append]
  · intro fs
    rw [sticky_fold_any]
    rfl

/-- **THEOREM E-4 (sticky budget detection, iff).** Folding the checked-budget reject bits of all
launches with sticky OR raises the flag iff some launch's symL1 mass exceeds `M`. -/
theorem sticky_budget_detects (M : Nat) (launches : List (List Int)) :
    stickyFold (launches.map fun ds => (checkBudget M ds).isNone) false = true ↔
      ∃ ds ∈ launches, M < l1 ds := by
  rw [sticky_fold_any, Bool.false_or, List.any_eq_true]
  constructor
  · intro ⟨x, hx, px⟩
    obtain ⟨ds, hds, rfl⟩ := List.mem_map.mp hx
    refine ⟨ds, hds, (checked_budget_reject_iff ds M).mp ?_⟩
    cases hc : checkBudget M ds with
    | none => rfl
    | some r =>
      rw [hc] at px
      simp at px
  · intro ⟨ds, hds, hlt⟩
    refine ⟨_, List.mem_map.mpr ⟨ds, hds, rfl⟩, ?_⟩
    rw [(checked_budget_reject_iff ds M).mpr hlt]
    rfl

/-! ## Part F — `R_max`: one global pad width -/

/-- Toy rounding addition (coarser grid at and above `16`), standing in for an FP32 warp tree. -/
def rfadd (a b : Int) : Int := if 16 ≤ a + b then (a + b) / 4 * 4 else a + b

/-- Reduction whose tree shape is set by the pad width `w` (groups of `w` lanes, then combine). -/
def groupSum (w : Nat) : Nat → List Int → Int
  | 0, _ => 0
  | fuel + 1, xs =>
    match xs with
    | [] => 0
    | _ :: _ => rfadd ((xs.take w).foldl rfadd 0) (groupSum w fuel (xs.drop w))

abbrev PadPolicy := List Nat → Nat

/-- A row's rank reduction under a pad policy that may look at the ranks co-batched with it. -/
def rowReduce (pol : PadPolicy) (batchRanks : List Nat) (xs : List Int) : Int :=
  groupSum (pol batchRanks) xs.length xs

/-- Dynamic `R_PAD` (Track-B `F1-B03` item 4): the pad width follows the ranks in the batch. -/
def dynPol : PadPolicy := fun rs => if rs.all (fun r => decide (r ≤ 8)) then 2 else 4

/-- **OBSTRUCTION F-1 (`R_PAD` batch cliff, toy grid).** The same row reduces to `20` next to rank-8
neighbors and to `16` once a rank-32 adapter joins the batch. -/
theorem rpad_batch_cliff :
    rowReduce dynPol [8] [8, 8, 2, 2] = 20 ∧ rowReduce dynPol [8, 32] [8, 8, 2, 2] = 16 := by
  decide

/-- **THEOREM F-2 (global `R_max` ⇒ batch invariance).** -/
theorem rmax_global_batch_invariant (R : Nat) (r1 r2 : List Nat) (xs : List Int) :
    rowReduce (fun _ => R) r1 xs = rowReduce (fun _ => R) r2 xs := rfl

/-- **THEOREM F-3 (integer rank padding is exact).** -/
theorem rank_pad_int_exact (xs : List Int) (n : Nat) :
    isum (xs ++ List.replicate n 0) = isum xs := by
  rw [isum_append, isum_replicate_zero]
  omega

/-! ## Part G — concrete witnesses -/

def demoDec : Int → Nat := fun z => if z = 0 then 0 else (z + 1000).natAbs
def demoRefusal : Nat → Nat := fun _ => 0xDEAD

/-- Startup bank: slot `s` lives at the fixed address `100 + s`; nothing enrolled. -/
def wB0 : Bank := ⟨fun _ _ => 0, fun s => 100 + s, fun _ => 0, fun _ => false, fun _ => 0⟩

def wL : Logical := fun k j => (k : Int) * 3 + (j : Int) + 1

def wOps1 : List Op := [.enroll 0 7 (wL 7), .enroll 1 4 (wL 4), .enroll 2 9 (wL 9), .excise 1]
def wOps2 : List Op := wOps1 ++ [.enroll 1 5 (wL 5)]

/-- **COUNTERMODEL B-C1 (untagged sentinel aliasing).** With the sentinel encoded as slot id `0`
and a live skill resident in slot `0`, `K_max = 4` padding adds that skill three times
(`28 + 3·22 = 94`); the tagged sentinel gives exactly `28`. -/
theorem untagged_sentinel_aliasing :
    untaggedAcc (wB0.run wOps1).mem wB0.addr (untaggedPad [2] 4) 0 = 94 ∧
    untaggedAcc (wB0.run wOps1).mem wB0.addr [2] 0 = 28 ∧
    accRow (wB0.run wOps1).mem wB0.addr (padRow [some (2, 1)] 4) 0 = 28 := by
  decide

/-- **Witness B-W1 (`graph_replay_eq_cold`, 3 enrolls + 1 excise, one capture).** -/
theorem witness_graph_a :
    rowOK (wB0.run wOps1) [some (2, 1), none, some (0, 1), none] = true ∧
    skillsOf (wB0.run wOps1) [some (2, 1), none, some (0, 1), none] = [9, 7] ∧
    accRow (wB0.run wOps1).mem wB0.addr [some (2, 1), none, some (0, 1), none] 0 = 50 ∧
    graphOut lane32.add demoDec demoRefusal false wB0.addr (wB0.run wOps1)
        [some (2, 1), none, some (0, 1), none] (fun _ => 2147483648) 0 =
      coldOut lane32.add demoDec wL [9, 7] (fun _ => 2147483648) 0 ∧
    graphOut lane32.add demoDec demoRefusal false wB0.addr (wB0.run wOps1)
        [some (1, 1), some (0, 1)] (fun _ => 1065353216) 0 = 0xDEAD := by
  decide

/-- **Witness B-W2 (slot ABA, `K_max = 8`, placement permutation).** Slot 1 is excised and refilled
with skill 5. The stale pin `(1, 1)` is refused; without the generation check it would silently
read skill 5 (`18`) where the pinned skill 4 is `15`. -/
theorem witness_graph_b :
    rowOK (wB0.run wOps2) [some (1, 1)] = false ∧
    accRow (wB0.run wOps2).mem wB0.addr [some (1, 1)] 2 = 18 ∧ wL 4 2 = 15 ∧
    accRow (wB0.run wOps2).mem wB0.addr (padRow [some (0, 1), some (1, 3)] 8) 2 = 42 ∧
    graphOut lane16.add demoDec demoRefusal false wB0.addr (wB0.run wOps2)
        (padRow [some (0, 1), some (1, 3)] 8) (fun _ => 16256) 2 =
      graphOut lane16.add demoDec demoRefusal false wB0.addr (wB0.run wOps2)
        [none, some (1, 3), none, none, some (0, 1), none, none, none] (fun _ => 16256) 2 ∧
    coldAcc wL (skillsOf (wB0.run wOps2) [some (0, 1), some (1, 3)]) 2 = coldAcc wL [5, 7] 2 := by
  decide

/-- Cancelling logical bank: skill 2 is the exact negation of skill 1. -/
def wLc : Logical := fun k j =>
  if k = 1 then 5 + (j : Int) else if k = 2 then -(5 + (j : Int)) else 7

def opsC : List Op := [.enroll 0 1 (wLc 1), .enroll 3 2 (wLc 2)]

/-- **Witness C-W1 (FP32 `-0.0`, `K_max = 4`, two placements).** Cancelling deltas keep the base
pattern `0x80000000`; the count-gated select and the unconditional add both emit `+0.0`. -/
theorem witness_sentinel_fp32 :
    graphOut lane32.add demoDec demoRefusal false wB0.addr (wB0.run opsC)
        (padRow [some (0, 1), some (3, 1)] 4) (fun _ => 2147483648) 0 = 2147483648 ∧
    graphOut lane32.add demoDec demoRefusal false wB0.addr (wB0.run opsC)
        [none, some (3, 1), none, some (0, 1)] (fun _ => 2147483648) 1 = 2147483648 ∧
    cntGated lane32.add demoDec wLc [1, 2] 2147483648 0 = 0 ∧
    lane32.add 2147483648 (demoDec 0) = 0 := by
  decide

/-- **Witness C-W2 (BF16 `-0.0`, `K_max = 8`, zero and nonzero delta).** -/
theorem witness_sentinel_bf16 :
    graphOut lane16.add demoDec demoRefusal false wB0.addr (wB0.run opsC)
        (padRow [some (3, 1), some (0, 1)] 8) (fun _ => 32768) 3 = 32768 ∧
    cntGated lane16.add demoDec wLc [2, 1] 32768 3 = 0 ∧
    graphOut lane16.add demoDec demoRefusal false wB0.addr (wB0.run opsC)
        (padRow [some (0, 1)] 8) (fun _ => 32768) 3 = coldOut lane16.add demoDec wLc [1] (fun _ => 32768) 3 ∧
    coldOut lane16.add demoDec wLc [1] (fun _ => 32768) 3 = 1008 := by
  decide

/-- **Witness D-W1 (`checked_budget_exact`, small budget).** -/
theorem witness_budget_a :
    checkBudget 10 [3, -4, 2] = some 1 ∧ l1 [3, -4, 2] + 1 = 10 ∧
    checkBudget 10 [3, -4, 4] = none ∧
    checkBudget 10 [11] = none ∧ naiveGuard 10 [11] = false := by
  decide

/-- **Witness D-W2 (production budget `M = 2^62 - 1`).** `|dz| = 2^62` alone escapes the unchecked
first term; as a second term it is caught; an exact fill leaves residual `0`. -/
theorem witness_budget_b :
    checkBudget 4611686018427387903 [4611686018427387904] = none ∧
    naiveGuard 4611686018427387903 [4611686018427387904] = false ∧
    naiveGuard 4611686018427387903 [4611686018427387904, 0] = true ∧
    checkBudget 4611686018427387903 [2305843009213693952, -2305843009213693951] = some 0 := by
  decide

/-- **Witness E-W1 (`sticky_overflow_monoid`, raw flags).** -/
theorem witness_sticky_a :
    copyFold [true, false] false = false ∧ stickyFold [true, false] false = true ∧
    stickyFold [false, true, false, false] false = stickyFold [false, false, false, true] false := by
  decide

/-- **Witness E-W2 (sticky flag over checked-budget launches, `M = 10`).** -/
theorem witness_sticky_b :
    stickyFold (([[1, 2], [11], [3]] : List (List Int)).map fun ds => (checkBudget 10 ds).isNone)
      false = true ∧
    copyFold (([[1, 2], [11], [3]] : List (List Int)).map fun ds => (checkBudget 10 ds).isNone)
      false = false ∧
    stickyFold (([[1, 2], [3, -7]] : List (List Int)).map fun ds => (checkBudget 10 ds).isNone)
      false = false := by
  decide

/-- **Witness F-W1 (global `R_max = 4`).** -/
theorem witness_rmax_a :
    rowReduce (fun _ => 4) [8] [8, 8, 2, 2] = 16 ∧ rowReduce (fun _ => 4) [8, 32] [8, 8, 2, 2] = 16 := by
  decide

/-- **Witness F-W2 (global `R_max = 2`, integer padding exact).** -/
theorem witness_rmax_b :
    rowReduce (fun _ => 2) [8] [8, 8, 2, 2] = 20 ∧ rowReduce (fun _ => 2) [8, 32] [8, 8, 2, 2] = 20 ∧
    isum ([8, 8, 2, 2] ++ List.replicate 4 0) = 20 := by
  decide

end JubileeV9.M03

#print axioms JubileeV9.M03.graph_reallocation_stale_obstruction
#print axioms JubileeV9.M03.graph_freed_address_poison
#print axioms JubileeV9.M03.graph_replay_eq_cold
#print axioms JubileeV9.M03.graph_perm_invariant
#print axioms JubileeV9.M03.cold_perm_invariant
#print axioms JubileeV9.M03.sentinel_pad_exact
#print axioms JubileeV9.M03.aba_generation_fence
#print axioms JubileeV9.M03.refusal_dominates
#print axioms JubileeV9.M03.excise_unreachable
#print axioms JubileeV9.M03.untagged_sentinel_aliasing
#print axioms JubileeV9.M03.signed_zero_sentinel_flip
#print axioms JubileeV9.M03.static_sentinel_exact_parity
#print axioms JubileeV9.M03.checked_budget_exact
#print axioms JubileeV9.M03.checked_budget_reject_iff
#print axioms JubileeV9.M03.first_term_guard_escape
#print axioms JubileeV9.M03.sticky_overflow_monoid
#print axioms JubileeV9.M03.sticky_perm_invariant
#print axioms JubileeV9.M03.copy_flag_erases
#print axioms JubileeV9.M03.sticky_budget_detects
#print axioms JubileeV9.M03.rpad_batch_cliff
#print axioms JubileeV9.M03.rmax_global_batch_invariant
#print axioms JubileeV9.M03.witness_graph_a
#print axioms JubileeV9.M03.witness_graph_b
#print axioms JubileeV9.M03.witness_sentinel_fp32
#print axioms JubileeV9.M03.witness_sentinel_bf16
#print axioms JubileeV9.M03.witness_budget_b
#print axioms JubileeV9.M03.witness_sticky_b
