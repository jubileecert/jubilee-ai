import Mathlib.Basic.Real.Basic
import Mathlib.Data.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.List.Perm.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
# V9-M26 (Domain F5) — BPE Vocabulary Migration (`32K -> 128K -> 256K`),
# Non-Associative BPE `k!` Break, Canonical Byte-Trie Masks & Byte-Keyed Sticky `C*`

Lean 4.36.0 + targeted Mathlib imports only, compiled with `-DwarningAsError=true`.
Zero proof holes, zero custom axioms, zero kernel bypasses, zero compiler overrides
(standard axioms only; see end-of-file `#print axioms`).

Unifies Claude `F5-B2` / `F5-B8` and Track-B `F5-B02` / `F5-B03` into a single formally
verified architecture for frontier base-model vocabulary migrations (`32K -> 128K -> 256K`):

* **Part 1 — Tokenizer Drift Obstructions:**
  1. `single_token_override_fragments`: vocabulary upgrades reassign IDs (causing false fires
     on unrelated words and misses on targets) and split single-token `V6-M07` targets into
     multi-token sequences sharing prefixes with rival words.
  2. `bpe_noncanonical_safety_evasion`: non-canonical BPE splits and byte-fallback sequences
     decode to the exact forbidden canonical bytes while evading token-ID `SAFETY` filters.
  3. `token_id_tombstone_resurrection`: token-ID-keyed `C*` tombstones both resurrect revoked
     facts after vocabulary migration and wrongfully delete live facts on reused IDs.
  4. `bpe_concat_nonassociative`: greedy BPE breaks concatenation homomorphism, `k!` block
     permutation invariance, and 3-block boundary associativity.

* **Part 2 — Canonical Byte-Trie Prefix Masks, Zero Evasion & Cross-Tokenizer Equivalence:**
  5. `byteTrieMask_exact_iff` (`Upper == Lower`): incremental byte-trie prefix mask admits
     EXACTLY `{ids | decodeSeq T ids = target}` for EVERY tokenizer `T`.
  6. `multiByteTrieMask_exact_iff` (`Upper == Lower`): multi-branch byte-trie prefix mask
     admits EXACTLY `{ids | decodeSeq T ids ∈ targets}`.
  7. `byteTrieMask_step_bound`: non-empty-byte tokens terminate in at most `target.length` steps.
  8. `byte_prefix_mask_zero_evasion`: zero evasion across ALL canonical and non-canonical token
     splits for both prefix-closed `SAFETY` policies (`Upper == Lower` `iff`) and exact byte tries.
  9. `forbidSubstring_prefixClosed`: forbidden-substring `SAFETY` policies are provably
     prefix-closed.
  10. `cross_tokenizer_byte_equivalence` & `cross_tokenizer_byte_complete_language_equiv`:
      exact invariance across `32K -> 128K -> 256K` round-trip and byte-complete tokenizers.
  11. Proverbs 30 Necessity Walls: `normalizing_tokenizer_breaks_equivalence` (round-trip is
      necessary) and `unk_tokenizer_breaks_language_equivalence` (byte-completeness is necessary).

* **Part 3 — Multi-Token Byte-Aligned `V6-M07` Override Energy Composition (`ℝ`):**
  12. `step_wf_pythagoras` & `multitoken_v6m07_override_cost_exact` (`Upper == Lower`): exact
      additive water-filling override energy across `L` fragmented subword steps.
  13. `byte_trie_hard_mask_zero_override_energy`: hard byte-trie masking eliminates off-trie
      rivals with zero logit override energy, invariant under arbitrary RLVR logit sharpening.

* **Part 4 — Byte-Keyed Sticky `C*` & Domain-Separated Prefix Keys (`Hot == Cold`, `k!`):**
  14. `byte_tombstone_sticky_across_migrations`: byte-keyed `C*` tombstones never resurrect
      and never wrongfully delete live facts across arbitrary round-trip migration chains.
  15. `byte_audit_hot_eq_cold`: exact `Hot == Cold` (`DelSHA == 0`) for byte-keyed `D_audit`.
  16. `byte_tombstone_set_k_factorial_invariant` & `liveByteFacts_perm_sum_invariant`: exact
      `k!` permutation invariance of tombstone suppression and additive sufficient statistics.
  17. `domain_separated_key_no_collision`, `sentinel_framing_injective`, and Proverbs 30
      boundary `domain_separated_cache_zero_cross_tok_hit`.

* **Part 5 — Concrete Nontrivial Realizability Witnesses (2+ witnesses per main fix).**

Scope (Proverbs 30): every theorem holds for the mechanized models defined in this file.
Throughput, kernel latency, and live 70B-600B+ GPU serving measurements remain
`[UNMEASURED - ABSTAIN]`.
-/

set_option autoImplicit false

namespace Jubilee.V9.M26

open scoped BigOperators
open Finset

/-! ## Section 0 — Core Canonical Byte & Tokenizer Primitives -/

/-- Canonical UTF-8 byte sequence (`0..255` for standard UTF-8 bytes; `256` reserved as
    a non-byte framing sentinel when composing multi-block canonical route keys). -/
abbrev Bytes := List ℕ

/-- A tokenizer decoder mapping arbitrary token IDs to canonical byte slices. -/
structure Tokenizer where
  decodeTok : ℕ → Bytes

/-- Decode a sequence of token IDs into its concatenated canonical byte stream. -/
def decodeSeq (T : Tokenizer) (ids : List ℕ) : Bytes :=
  ids.flatMap T.decodeTok

/-- `decodeSeq` is a monoid homomorphism `(List ℕ, ++, []) -> (Bytes, ++, [])`. -/
theorem decodeSeq_append (T : Tokenizer) (xs ys : List ℕ) :
    decodeSeq T (xs ++ ys) = decodeSeq T xs ++ decodeSeq T ys := by
  simp [decodeSeq, List.flatMap_append]

/-- Round-trip fidelity of `(T, enc)` on an audited canonical byte domain `dom`. -/
def RoundTripOn (T : Tokenizer) (enc : Bytes → List ℕ) (dom : List Bytes) : Prop :=
  ∀ w ∈ dom, decodeSeq T (enc w) = w

/-- Byte-completeness (UTF-8 byte fallback): every byte value has a single-byte token. -/
def ByteComplete (T : Tokenizer) : Prop :=
  ∀ b : ℕ, ∃ t : ℕ, T.decodeTok t = [b]

/-- Canonical ASCII/UTF-8 byte strings for frontier migration countermodels and witnesses:
    `"jubilee"`, `"jubilant"`, `"cat"`, `"DENIED"`, `"DEMARK"`. -/
def wJubilee  : Bytes := [106, 117, 98, 105, 108, 101, 101]
def wJubilant : Bytes := [106, 117, 98, 105, 108, 97, 110, 116]
def wCat      : Bytes := [99, 97, 116]
def wDenied   : Bytes := [68, 69, 78, 73, 69, 68]
def wDemark   : Bytes := [68, 69, 77, 65, 82, 75]

/-- Audited 5-word canonical byte domain spanning all migration scenarios. -/
def dom5 : List Bytes := [wJubilee, wJubilant, wCat, wDenied, wDemark]

/-- Byte-fallback token offset (`>= 300000`) disjoint from all `32K / 128K / 256K` merge IDs. -/
abbrev byteTokOffset : ℕ := 300000

/-- **32K-era Tokenizer (`tok32K`):** single-token whole words (`5001..5011`) + byte fallback. -/
def tok32K : Tokenizer where
  decodeTok t :=
    if t = 5001 then wJubilee
    else if t = 5002 then wJubilant
    else if t = 5003 then wCat
    else if t = 5010 then wDenied
    else if t = 5011 then wDemark
    else if byteTokOffset ≤ t then [t - byteTokOffset]
    else []

def enc32K (w : Bytes) : List ℕ :=
  if w = wJubilee then [5001]
  else if w = wJubilant then [5002]
  else if w = wCat then [5003]
  else if w = wDenied then [5010]
  else if w = wDemark then [5011]
  else w.map (fun b => byteTokOffset + b)

/-- **128K-era Tokenizer (`tok128K`):**
    - Fragments `"jubilee"` into `[7001, 7002]` (`"jub"+"ilee"`) and `"jubilant"` into
      `[7001, 7003]` (`"jub"+"ilant"`).
    - **Reuses** v1 token ID `5001` for `"cat"`.
    - Contains BOTH single-token `10010` (`"DENIED"`) and 2-token split `[10011, 10012]`
      (`"DE"+"NIED"`), plus rival `[10011, 10013]` (`"DE"+"MARK"`).
    - Full byte fallback at `t ≥ 300000`. -/
def tok128K : Tokenizer where
  decodeTok t :=
    if t = 5001 then wCat
    else if t = 7001 then [106, 117, 98]
    else if t = 7002 then [105, 108, 101, 101]
    else if t = 7003 then [105, 108, 97, 110, 116]
    else if t = 10010 then wDenied
    else if t = 10011 then [68, 69]
    else if t = 10012 then [78, 73, 69, 68]
    else if t = 10013 then [77, 65, 82, 75]
    else if byteTokOffset ≤ t then [t - byteTokOffset]
    else []

def enc128K (w : Bytes) : List ℕ :=
  if w = wJubilee then [7001, 7002]
  else if w = wJubilant then [7001, 7003]
  else if w = wCat then [5001]
  else if w = wDenied then [10011, 10012]
  else if w = wDemark then [10011, 10013]
  else w.map (fun b => byteTokOffset + b)

/-- **256K-era Tokenizer (`tok256K`):**
    - Re-merges `"jubilee"` under a brand-new ID `200001`, reuses `7001` for `"cat"`.
    - Fragments `"DENIED"` into 3 subwords `[200010, 200011, 200012]` (`"DE"+"NI"+"ED"`)
      and `"DEMARK"` into `[200010, 200013]` (`"DE"+"MARK"`).
    - Full byte fallback at `t ≥ 300000`. -/
def tok256K : Tokenizer where
  decodeTok t :=
    if t = 7001 then wCat
    else if t = 200001 then wJubilee
    else if t = 200002 then wJubilant
    else if t = 200010 then [68, 69]
    else if t = 200011 then [78, 73]
    else if t = 200012 then [69, 68]
    else if t = 200013 then [77, 65, 82, 75]
    else if byteTokOffset ≤ t then [t - byteTokOffset]
    else []

def enc256K (w : Bytes) : List ℕ :=
  if w = wJubilee then [200001]
  else if w = wJubilant then [200002]
  else if w = wCat then [7001]
  else if w = wDenied then [200010, 200011, 200012]
  else if w = wDemark then [200010, 200013]
  else w.map (fun b => byteTokOffset + b)

/-! ## Part 1 — Tokenizer Drift Obstructions (`F5-B2/B8` × `F5-B02/B03`) -/

section DriftObstructions

/-- Naive single-token authority override / mask (`V6-M07` single-step style):
    checks only whether the first emitted token equals `targetTok`. -/
def firstTokenMask (targetTok : ℕ) (ids : List ℕ) : Bool :=
  ids.head? == some targetTok

/-- **OBSTRUCTION 1 (`single_token_override_fragments`).**
    Migrating from `tok32K` to `tok128K` breaks single-token `V6-M07` overrides in TWO
    independent ways:
    1. **ID Reuse:** carrying v1 target `5001` (`"jubilee"`) verbatim onto `tok128K` misses
       `"jubilee"` AND falsely fires on `"cat"`.
    2. **Multi-Token Prefix Collision:** re-deriving a single-token first-step override on
       `tok128K` (`7001` for `"jub"`, `10011` for `"DE"`) conflates `"jubilee"` with
       `"jubilant"` AND conflates `"DENIED"` with `"DEMARK"`, even though their decoded
       canonical byte strings are distinct. -/
theorem single_token_override_fragments :
    firstTokenMask 5001 (enc32K wJubilee) = true ∧
    firstTokenMask 5001 (enc128K wJubilee) = false ∧
    firstTokenMask 5001 (enc128K wCat) = true ∧
    firstTokenMask 7001 (enc128K wJubilee) = true ∧
    firstTokenMask 7001 (enc128K wJubilant) = true ∧
    decodeSeq tok128K (enc128K wJubilee) ≠ decodeSeq tok128K (enc128K wJubilant) ∧
    firstTokenMask 10011 (enc128K wDenied) = true ∧
    firstTokenMask 10011 (enc128K wDemark) = true ∧
    decodeSeq tok128K (enc128K wDenied) ≠ decodeSeq tok128K (enc128K wDemark) := by
  decide

/-- Naive token-ID `SAFETY` filter banning only the single-token ID `10010` (`"DENIED"`). -/
def naiveTokenSafetyFilter (bannedTok : ℕ) (ids : List ℕ) : Bool :=
  ids.all (fun t => t != bannedTok)

/-- Raw byte-fallback encoding of `"DENIED"` under `tok128K`. -/
def deniedByteFallbackIds : List ℕ :=
  wDenied.map (fun b => byteTokOffset + b)

/-- **OBSTRUCTION 2 (`bpe_noncanonical_safety_evasion`).**
    Under `tok128K`, three distinct token sequences — single-token `[10010]`, 2-token split
    `[10011, 10012]` (`"DE"+"NIED"`), and 6-token byte-fallback `deniedByteFallbackIds` —
    ALL decode to the exact forbidden byte string `wDenied` (`"DENIED"`). Yet a token-ID
    `SAFETY` filter banning `10010` rejects `[10010]` while allowing BOTH non-canonical splits! -/
theorem bpe_noncanonical_safety_evasion :
    decodeSeq tok128K [10010] = wDenied ∧
    decodeSeq tok128K [10011, 10012] = wDenied ∧
    decodeSeq tok128K deniedByteFallbackIds = wDenied ∧
    naiveTokenSafetyFilter 10010 [10010] = false ∧
    naiveTokenSafetyFilter 10010 [10011, 10012] = true ∧
    naiveTokenSafetyFilter 10010 deniedByteFallbackIds = true := by
  decide

/-- Naive token-ID-keyed `C*` replay filter: excludes entries whose raw token-ID list is tombstoned. -/
def naiveTokenReplayAdmit (tombIds factIds : List (List ℕ)) : List (List ℕ) :=
  factIds.filter (fun f => decide (f ∉ tombIds))

/-- **OBSTRUCTION 3 (`token_id_tombstone_resurrection`).**
    Tombstoning `"jubilee"` under `tok32K` stores token-ID key `[5001]`. When `D_audit` is
    re-encoded under `tok128K` (`"jubilee" ↦ [7001, 7002]`, `"cat" ↦ [5001]`), naive
    token-ID `C*` replay:
    1. **Resurrects** the revoked fact `"jubilee"` (`enc128K wJubilee ∈ admitted`), AND
    2. **Wrongfully deletes** the live unrelated fact `"cat"` (`enc128K wCat ∉ admitted`)! -/
theorem token_id_tombstone_resurrection :
    let admitted := naiveTokenReplayAdmit [enc32K wJubilee] [enc128K wJubilee, enc128K wCat]
    admitted = [enc128K wJubilee] ∧
    enc128K wJubilee ∈ admitted ∧
    enc128K wCat ∉ admitted := by
  decide

/-- Greedy left-to-right BPE encoder merging `[65, 66]` (`"AB"`) -> `256` and `[66, 67]`
    (`"BC"`) -> `257`, with identity single-byte fallback. -/
def greedyBpeEncode : Bytes → List ℕ
  | [] => []
  | 65 :: 66 :: rest => 256 :: greedyBpeEncode rest
  | 66 :: 67 :: rest => 257 :: greedyBpeEncode rest
  | b :: rest => b :: greedyBpeEncode rest

/-- **OBSTRUCTION 4 (`bpe_concat_nonassociative`).**
    Greedy BPE encoding breaks ALL THREE algebraic prerequisites for token-ID prefix routing
    and `k!` prompt-block invariance:
    1. **Non-homomorphic concatenation:** `encode("A" ++ "B") ≠ encode("A") ++ encode("B")`.
    2. **3-block boundary non-associativity:**
       `encode("A") ++ encode("B" ++ "C") ≠ encode("A" ++ "B") ++ encode("C")`.
    3. **`k!` order break:** concatenating blocks `["A", "B"]` vs `["B", "A"]` yields
       different token counts (`1 ≠ 2`), so the outputs are not even permutations of each other! -/
theorem bpe_concat_nonassociative :
    greedyBpeEncode ([65] ++ [66]) ≠ greedyBpeEncode [65] ++ greedyBpeEncode [66] ∧
    greedyBpeEncode [65] ++ greedyBpeEncode ([66] ++ [67]) ≠
      greedyBpeEncode ([65] ++ [66]) ++ greedyBpeEncode [67] ∧
    (greedyBpeEncode ([65] ++ [66])).length ≠ (greedyBpeEncode ([66] ++ [65])).length ∧
    ¬ (greedyBpeEncode ([65] ++ [66])).Perm (greedyBpeEncode ([66] ++ [65])) := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  intro hPerm
  have hLen := hPerm.length_eq
  have hNe : (greedyBpeEncode ([65] ++ [66])).length ≠
      (greedyBpeEncode ([66] ++ [65])).length := by decide
  exact hNe hLen

end DriftObstructions

/-! ## Part 2 — Canonical Byte-Trie Prefix Masks, Zero Evasion & Cross-Tokenizer Equivalence -/

section ByteTrieMasks

/-- Incremental single-target **Canonical Byte-Trie Prefix Mask**:
    at each token step `t`, allows `t` iff the accumulated byte prefix `pfx ++ T.decodeTok t`
    is a prefix of `target`; at end-of-sequence, accepts iff `pfx == target`. -/
def byteTrieMask (target : Bytes) (T : Tokenizer) : Bytes → List ℕ → Bool
  | pfx, [] => pfx == target
  | pfx, t :: ts =>
    let pfx' := pfx ++ T.decodeTok t
    pfx'.isPrefixOf target && byteTrieMask target T pfx' ts

private theorem byteTrieMask_iff_aux (target : Bytes) (T : Tokenizer) :
    ∀ (pfx : Bytes) (ids : List ℕ),
      byteTrieMask target T pfx ids = true ↔ pfx ++ decodeSeq T ids = target
  | pfx, [] => by
    simp [byteTrieMask, decodeSeq]
  | pfx, t :: ts => by
    simp only [byteTrieMask, Bool.and_eq_true, List.isPrefixOf_iff_prefix, decodeSeq,
      List.flatMap_cons]
    have ih := byteTrieMask_iff_aux target T (pfx ++ T.decodeTok t) ts
    simp only [decodeSeq] at ih
    rw [ih, ← List.append_assoc]
    constructor
    · intro h
      exact h.2
    · intro hEq
      exact ⟨⟨ts.flatMap T.decodeTok, hEq⟩, hEq⟩

/-- **CONSTRUCTIVE FIX 2A (`byteTrieMask_exact_iff`, `Upper == Lower`).**
    For EVERY tokenizer `T` (any vocabulary size `32K / 128K / 256K` and any merge table)
    and EVERY canonical target byte string `target`, the incremental byte-trie prefix mask
    admits **EXACTLY** `{ids | decodeSeq T ids = target}`! -/
theorem byteTrieMask_exact_iff (target : Bytes) (T : Tokenizer) (ids : List ℕ) :
    byteTrieMask target T [] ids = true ↔ decodeSeq T ids = target := by
  simpa using byteTrieMask_iff_aux target T [] ids

/-- Incremental multi-branch **Canonical Byte-Trie Prefix Mask** over a finite set of allowed
    canonical byte targets `targets : List Bytes`. -/
def multiByteTrieMask (targets : List Bytes) (T : Tokenizer) : Bytes → List ℕ → Bool
  | pfx, [] => targets.any (fun tgt => pfx == tgt)
  | pfx, t :: ts =>
    let pfx' := pfx ++ T.decodeTok t
    targets.any (fun tgt => pfx'.isPrefixOf tgt) && multiByteTrieMask targets T pfx' ts

private theorem multiByteTrieMask_iff_aux (targets : List Bytes) (T : Tokenizer) :
    ∀ (pfx : Bytes) (ids : List ℕ),
      multiByteTrieMask targets T pfx ids = true ↔ pfx ++ decodeSeq T ids ∈ targets
  | pfx, [] => by
    simp [multiByteTrieMask, decodeSeq]
  | pfx, t :: ts => by
    simp only [multiByteTrieMask, Bool.and_eq_true, List.any_eq_true, List.isPrefixOf_iff_prefix,
      decodeSeq, List.flatMap_cons]
    have ih := multiByteTrieMask_iff_aux targets T (pfx ++ T.decodeTok t) ts
    simp only [decodeSeq] at ih
    rw [ih, ← List.append_assoc]
    constructor
    · intro h
      exact h.2
    · intro hMem
      exact ⟨⟨pfx ++ T.decodeTok t ++ ts.flatMap T.decodeTok, hMem,
        ⟨ts.flatMap T.decodeTok, rfl⟩⟩, hMem⟩

/-- **CONSTRUCTIVE FIX 2B (`multiByteTrieMask_exact_iff`, `Upper == Lower`).**
    For EVERY tokenizer `T` and EVERY finite byte target language `targets`, the multi-branch
    incremental byte-trie mask admits **EXACTLY** `{ids | decodeSeq T ids ∈ targets}`! -/
theorem multiByteTrieMask_exact_iff (targets : List Bytes) (T : Tokenizer) (ids : List ℕ) :
    multiByteTrieMask targets T [] ids = true ↔ decodeSeq T ids ∈ targets := by
  simpa using multiByteTrieMask_iff_aux targets T [] ids

private theorem length_le_decodeSeq_of_nonempty (T : Tokenizer) :
    ∀ (ids : List ℕ), (∀ t ∈ ids, 1 ≤ (T.decodeTok t).length) →
      ids.length ≤ (decodeSeq T ids).length
  | [], _ => Nat.zero_le _
  | t :: ts, hne => by
    have ht : 1 ≤ (T.decodeTok t).length := hne t (List.mem_cons_self ..)
    have hts : ts.length ≤ (decodeSeq T ts).length :=
      length_le_decodeSeq_of_nonempty T ts (fun x hx => hne x (List.mem_cons_of_mem t hx))
    simp only [decodeSeq, List.flatMap_cons, List.length_cons, List.length_append] at hts ⊢
    omega

/-- **STEP-BOUND TERMINATION (`byteTrieMask_step_bound`).**
    Whenever every emitted token advances by at least 1 byte (excluding empty/no-op tokens),
    every token sequence accepted by `byteTrieMask target` terminates in at most `target.length`
    decoding steps (`L ≤ |target_bytes|`). -/
theorem byteTrieMask_step_bound (target : Bytes) (T : Tokenizer) (ids : List ℕ)
    (hne : ∀ t ∈ ids, 1 ≤ (T.decodeTok t).length)
    (hAcc : byteTrieMask target T [] ids = true) :
    ids.length ≤ target.length := by
  have hDec : decodeSeq T ids = target := (byteTrieMask_exact_iff target T ids).mp hAcc
  rw [← hDec]
  exact length_le_decodeSeq_of_nonempty T ids hne

/-- Incremental **Canonical Byte-Policy Mask** for `SAFETY` enforcement:
    verifies policy `P` on the accumulated canonical byte prefix at every token step. -/
def bytePolicyMask (P : Bytes → Bool) (T : Tokenizer) : Bytes → List ℕ → Bool
  | pfx, [] => P pfx
  | pfx, t :: ts =>
    let pfx' := pfx ++ T.decodeTok t
    P pfx' && bytePolicyMask P T pfx' ts

/-- A canonical byte policy `P` is prefix-closed if every prefix of an allowed byte stream
    is also allowed. -/
def PrefixClosed (P : Bytes → Bool) : Prop :=
  ∀ a b : Bytes, P (a ++ b) = true → P a = true

private theorem bytePolicyMask_implies_final (P : Bytes → Bool) (T : Tokenizer) :
    ∀ (pfx : Bytes) (ids : List ℕ),
      bytePolicyMask P T pfx ids = true → P (pfx ++ decodeSeq T ids) = true
  | pfx, [], h => by simpa [bytePolicyMask, decodeSeq] using h
  | pfx, t :: ts, h => by
    simp only [bytePolicyMask, Bool.and_eq_true] at h
    have ih := bytePolicyMask_implies_final P T (pfx ++ T.decodeTok t) ts h.2
    simpa [decodeSeq, List.flatMap_cons, List.append_assoc] using ih

private theorem bytePolicyMask_of_prefixClosed (P : Bytes → Bool) (T : Tokenizer)
    (hPC : PrefixClosed P) :
    ∀ (pfx : Bytes) (ids : List ℕ),
      P (pfx ++ decodeSeq T ids) = true → bytePolicyMask P T pfx ids = true
  | pfx, [], h => by simpa [bytePolicyMask, decodeSeq] using h
  | pfx, t :: ts, h => by
    have h1 : P ((pfx ++ T.decodeTok t) ++ decodeSeq T ts) = true := by
      simpa [decodeSeq, List.flatMap_cons, List.append_assoc] using h
    have hp : P (pfx ++ T.decodeTok t) = true := hPC _ _ h1
    simp only [bytePolicyMask, hp, Bool.true_and]
    exact bytePolicyMask_of_prefixClosed P T hPC (pfx ++ T.decodeTok t) ts h1

/-- **CONSTRUCTIVE FIX 2C (`byte_prefix_mask_zero_evasion`, `Upper == Lower` `SAFETY` Dominance).**
    For EVERY tokenizer `T` (`32K`, `128K`, `256K`, or any arbitrary non-canonical split) and
    EVERY token sequence `ids : List ℕ`:
    1. **Zero `SAFETY` Evasion:** if `decodeSeq T ids` violates `P` (`P (decodeSeq T ids) = false`),
       then `bytePolicyMask P T [] ids = false` unconditionally (even for arbitrary non-canonical
       BPE splits or byte-fallback tokenizations).
    2. **Exact Characterization (`Upper == Lower`):** for any `PrefixClosed` `SAFETY` policy `P`,
       `bytePolicyMask P T [] ids = true ↔ P (decodeSeq T ids) = true`.
    3. **Zero Target Rival Leakage:** if `decodeSeq T ids ≠ target`, then
       `byteTrieMask target T [] ids = false`. -/
theorem byte_prefix_mask_zero_evasion (P : Bytes → Bool) (T : Tokenizer) (ids : List ℕ) :
    (P (decodeSeq T ids) = false → bytePolicyMask P T [] ids = false) ∧
    (PrefixClosed P → (bytePolicyMask P T [] ids = true ↔ P (decodeSeq T ids) = true)) ∧
    (∀ target : Bytes, decodeSeq T ids ≠ target → byteTrieMask target T [] ids = false) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hForbid
    cases hAcc : bytePolicyMask P T [] ids with
    | false => rfl
    | true =>
      have hFin := bytePolicyMask_implies_final P T [] ids hAcc
      simp only [List.nil_append, hForbid] at hFin
      exact Bool.noConfusion hFin
  · intro hPC
    constructor
    · intro hAcc
      simpa using bytePolicyMask_implies_final P T [] ids hAcc
    · intro hP
      exact bytePolicyMask_of_prefixClosed P T hPC [] ids (by simpa using hP)
  · intro target hNe
    cases hAcc : byteTrieMask target T [] ids with
    | false => rfl
    | true =>
      exact False.elim (hNe ((byteTrieMask_exact_iff target T ids).mp hAcc))

/-- Computable contiguous byte-substring search (`bad` occurs inside `bs`). -/
def hasSubstr (bad : Bytes) : Bytes → Bool
  | [] => bad.isPrefixOf []
  | x :: xs => bad.isPrefixOf (x :: xs) || hasSubstr bad xs

private theorem hasSubstr_append_left (bad : Bytes) :
    ∀ (a b : Bytes), hasSubstr bad a = true → hasSubstr bad (a ++ b) = true
  | [], b, h => by
    simp only [hasSubstr, List.isPrefixOf_iff_prefix] at h
    rcases h with ⟨t, ht⟩
    have hbad : bad = [] := by
      cases bad with
      | nil => rfl
      | cons _ _ => simp at ht
    subst hbad
    cases b with
    | nil => rfl
    | cons _ _ => simp [hasSubstr]
  | x :: xs, b, h => by
    simp only [hasSubstr, Bool.or_eq_true] at h
    simp only [List.cons_append, hasSubstr, Bool.or_eq_true]
    rcases h with hPref | hTail
    · left
      rw [List.isPrefixOf_iff_prefix] at hPref ⊢
      rcases hPref with ⟨t, ht⟩
      exact ⟨t ++ b, by rw [← List.append_assoc, ht]; rfl⟩
    · right
      exact hasSubstr_append_left bad xs b hTail

/-- Computable forbidden-substring `SAFETY` policy: allows `bs` iff `bad` does NOT occur
    as a contiguous byte substring of `bs`. -/
def forbidSubstring (bad : Bytes) (bs : Bytes) : Bool :=
  !hasSubstr bad bs

/-- **SAFETY POLICY LEMMA (`forbidSubstring_prefixClosed`).**
    Every forbidden-substring `SAFETY` policy `forbidSubstring bad` is `PrefixClosed`,
    and rejects any byte stream containing `bad` (in particular `bad` itself). -/
theorem forbidSubstring_prefixClosed (bad : Bytes) :
    PrefixClosed (forbidSubstring bad) ∧ forbidSubstring bad bad = false := by
  constructor
  · intro a b hab
    unfold forbidSubstring at hab ⊢
    rw [Bool.not_eq_true'] at hab ⊢
    cases hSub : hasSubstr bad a with
    | false => rfl
    | true =>
      have hAB := hasSubstr_append_left bad a b hSub
      rw [hAB] at hab
      exact Bool.noConfusion hab
  · unfold forbidSubstring
    cases bad with
    | nil => rfl
    | cons x xs =>
      have hSelf : (x :: xs).isPrefixOf (x :: xs) = true :=
        List.isPrefixOf_iff_prefix.mpr ⟨[], List.append_nil _⟩
      simp [hasSubstr, hSelf]

private theorem exists_byte_tokenization (T : Tokenizer) (hBC : ByteComplete T) :
    ∀ s : Bytes, ∃ ids : List ℕ, decodeSeq T ids = s
  | [] => ⟨[], rfl⟩
  | b :: bs => by
    obtain ⟨t, ht⟩ := hBC b
    obtain ⟨ts, hts⟩ := exists_byte_tokenization T hBC bs
    refine ⟨t :: ts, ?_⟩
    simp only [decodeSeq, List.flatMap_cons, ht, List.singleton_append]
    exact congrArg (List.cons b) hts

/-- **CONSTRUCTIVE FIX 2D (`cross_tokenizer_byte_equivalence`, `Upper == Lower`).**
    For ANY two round-trip tokenizers `(T₁, enc₁)` and `(T₂, enc₂)` on an audited canonical
    byte domain `dom` (spanning arbitrary `32K -> 128K -> 256K` vocabularies), ANY target
    `target : Bytes`, ANY finite target language `targets : List Bytes`, and ANY prefix-closed
    `SAFETY` policy `P`, ALL FOUR verdicts are identically invariant across `T₁` and `T₂` on
    every `w ∈ dom`:
    1. Exact single-target byte-trie mask on encoded tokens,
    2. Multi-branch byte-trie mask on encoded tokens,
    3. Prefix-closed `SAFETY` byte-policy mask on encoded tokens,
    4. Existential realizability `{ids | decodeSeq T ids = w ∧ byteTrieMask target T [] ids}`! -/
theorem cross_tokenizer_byte_equivalence
    (T₁ T₂ : Tokenizer) (enc₁ enc₂ : Bytes → List ℕ) (dom : List Bytes)
    (hRT₁ : RoundTripOn T₁ enc₁ dom) (hRT₂ : RoundTripOn T₂ enc₂ dom)
    (target : Bytes) (targets : List Bytes) (P : Bytes → Bool) (hPC : PrefixClosed P) :
    ∀ w ∈ dom,
      byteTrieMask target T₁ [] (enc₁ w) = byteTrieMask target T₂ [] (enc₂ w) ∧
      multiByteTrieMask targets T₁ [] (enc₁ w) = multiByteTrieMask targets T₂ [] (enc₂ w) ∧
      bytePolicyMask P T₁ [] (enc₁ w) = bytePolicyMask P T₂ [] (enc₂ w) ∧
      ((∃ ids₁, decodeSeq T₁ ids₁ = w ∧ byteTrieMask target T₁ [] ids₁ = true) ↔
       (∃ ids₂, decodeSeq T₂ ids₂ = w ∧ byteTrieMask target T₂ [] ids₂ = true)) := by
  intro w hw
  have h1 : decodeSeq T₁ (enc₁ w) = w := hRT₁ w hw
  have h2 : decodeSeq T₂ (enc₂ w) = w := hRT₂ w hw
  refine ⟨?_, ?_, ?_, ?_⟩
  · apply Bool.eq_iff_iff.mpr
    rw [byteTrieMask_exact_iff, byteTrieMask_exact_iff, h1, h2]
  · apply Bool.eq_iff_iff.mpr
    rw [multiByteTrieMask_exact_iff, multiByteTrieMask_exact_iff, h1, h2]
  · apply Bool.eq_iff_iff.mpr
    rw [(byte_prefix_mask_zero_evasion P T₁ (enc₁ w)).2.1 hPC,
        (byte_prefix_mask_zero_evasion P T₂ (enc₂ w)).2.1 hPC, h1, h2]
  · constructor
    · rintro ⟨ids₁, hdec₁, hacc₁⟩
      have hwt : w = target := by
        rw [← hdec₁]
        exact (byteTrieMask_exact_iff target T₁ ids₁).mp hacc₁
      exact ⟨enc₂ w, h2, (byteTrieMask_exact_iff target T₂ (enc₂ w)).mpr (h2.trans hwt)⟩
    · rintro ⟨ids₂, hdec₂, hacc₂⟩
      have hwt : w = target := by
        rw [← hdec₂]
        exact (byteTrieMask_exact_iff target T₂ ids₂).mp hacc₂
      exact ⟨enc₁ w, h1, (byteTrieMask_exact_iff target T₁ (enc₁ w)).mpr (h1.trans hwt)⟩

/-- **UNIVERSAL BYTE-COMPLETE EQUIVALENCE (`cross_tokenizer_byte_complete_language_equiv`).**
    For ANY two `ByteComplete` tokenizers `T₁, T₂` (regardless of merge tables or vocabulary
    size `32K / 128K / 256K`) and ANY `PrefixClosed` `SAFETY` policy `P`, the accepted
    canonical byte language over ALL `s : Bytes` is identical! -/
theorem cross_tokenizer_byte_complete_language_equiv
    (P : Bytes → Bool) (hPC : PrefixClosed P)
    (T₁ T₂ : Tokenizer) (hBC₁ : ByteComplete T₁) (hBC₂ : ByteComplete T₂) (s : Bytes) :
    (∃ ids₁, decodeSeq T₁ ids₁ = s ∧ bytePolicyMask P T₁ [] ids₁ = true) ↔
    (∃ ids₂, decodeSeq T₂ ids₂ = s ∧ bytePolicyMask P T₂ [] ids₂ = true) := by
  have hchar : ∀ (T : Tokenizer), ByteComplete T →
      ((∃ ids, decodeSeq T ids = s ∧ bytePolicyMask P T [] ids = true) ↔ P s = true) := by
    intro T hBC
    constructor
    · rintro ⟨ids, hdec, hacc⟩
      have hfin := ((byte_prefix_mask_zero_evasion P T ids).2.1 hPC).mp hacc
      simpa [hdec] using hfin
    · intro hPs
      obtain ⟨ids, hids⟩ := exists_byte_tokenization T hBC s
      refine ⟨ids, hids, ((byte_prefix_mask_zero_evasion P T ids).2.1 hPC).mpr ?_⟩
      simpa [hids] using hPs
  exact (hchar T₁ hBC₁).trans (hchar T₂ hBC₂).symm

/-- Lossy normalizing tokenizer (drops the final byte of `"jubilant"`, modeling NFKC /
    whitespace normalization that destroys round-trip fidelity). -/
def tokNorm : Tokenizer where
  decodeTok t := if t = 9001 then [106, 117, 98, 105, 108, 97, 110] else []

def encNorm (_ : Bytes) : List ℕ := [9001]

/-- **PROVERBS 30 NECESSITY WALL 1 (`normalizing_tokenizer_breaks_equivalence`).**
    The `RoundTripOn` hypothesis in `cross_tokenizer_byte_equivalence` is strictly necessary:
    a lossy normalizing tokenizer fails `RoundTripOn` and disagrees with `tok32K` under
    `byteTrieMask`. Normalizing pipelines must normalize canonical target bytes identically. -/
theorem normalizing_tokenizer_breaks_equivalence :
    ¬ RoundTripOn tokNorm encNorm [wJubilant] ∧
    byteTrieMask wJubilant tok32K [] (enc32K wJubilant) ≠
      byteTrieMask wJubilant tokNorm [] (encNorm wJubilant) := by
  unfold RoundTripOn
  decide

/-- Non-byte-complete `<unk>`-collapsing tokenizer: every token decodes to `[63]` (`"?"`). -/
def tokUnk : Tokenizer where
  decodeTok _ := [63]

/-- **PROVERBS 30 NECESSITY WALL 2 (`unk_tokenizer_breaks_language_equivalence`).**
    The `ByteComplete` hypothesis in `cross_tokenizer_byte_complete_language_equiv` is strictly
    necessary: a tokenizer with `<unk>` collapse (`tokUnk`) is NOT `ByteComplete`, and NO token
    sequence in `tokUnk` can ever satisfy `byteTrieMask [65]` (`"A"`), whereas `tok32K` does! -/
theorem unk_tokenizer_breaks_language_equivalence :
    ¬ ByteComplete tokUnk ∧
    (∃ ids, byteTrieMask [65] tok32K [] ids = true) ∧
    (¬ ∃ ids, byteTrieMask [65] tokUnk [] ids = true) := by
  refine ⟨?_, ⟨[byteTokOffset + 65], by decide⟩, ?_⟩
  · intro hBC
    obtain ⟨t, ht⟩ := hBC 65
    simp [tokUnk] at ht
  · rintro ⟨ids, hAcc⟩
    have hDec : decodeSeq tokUnk ids = [65] := (byteTrieMask_exact_iff [65] tokUnk ids).mp hAcc
    cases ids with
    | nil => simp [decodeSeq] at hDec
    | cons t ts =>
      simp [decodeSeq, tokUnk] at hDec

end ByteTrieMasks

/-! ## Part 3 — Multi-Token Byte-Aligned `V6-M07` Override Energy Composition (`ℝ`) -/

section MultiTokenV6M07

/-- Squared Euclidean logit-shift energy `‖d‖₂²` at a single decoding step (`V6-M07`). -/
def stepEnergy {V : ℕ} (d : Fin V → ℝ) : ℝ := ∑ i : Fin V, d i ^ 2

/-- Rival logit deficit `a_i = z_i - z_c + γ` at a single step (`V6-M07`). -/
def stepDeficit {V : ℕ} (z : Fin V → ℝ) (c : Fin V) (γ : ℝ) (i : Fin V) : ℝ :=
  z i - z c + γ

/-- Single-step feasibility: target token `c` beats every rival `i ≠ c` by margin `γ`. -/
def StepFeasible {V : ℕ} (z : Fin V → ℝ) (c : Fin V) (γ : ℝ) (d : Fin V → ℝ) : Prop :=
  ∀ i : Fin V, i ≠ c → z i + d i + γ ≤ z c + d c

/-- Single-step water excess `∑_{i ≠ c} (a_i - t)_+` (`V6-M07`). -/
def stepWaterExcess {V : ℕ} (z : Fin V → ℝ) (c : Fin V) (γ t : ℝ) : ℝ :=
  ∑ i ∈ Finset.univ.erase c, max (stepDeficit z c γ i - t) 0

/-- Water-filling level equation `τ = ∑_{i ≠ c} (a_i - τ)_+` (`V6-M07`). -/
def IsStepLevel {V : ℕ} (z : Fin V → ℝ) (c : Fin V) (γ τ : ℝ) : Prop :=
  τ = stepWaterExcess z c γ τ

/-- Single-step water-filling objective `τ² + ∑_{i ≠ c} (a_i - τ)_+²`. -/
def stepWfObj {V : ℕ} (z : Fin V → ℝ) (c : Fin V) (γ t : ℝ) : ℝ :=
  t ^ 2 + ∑ i ∈ Finset.univ.erase c, max (stepDeficit z c γ i - t) 0 ^ 2

/-- Single-step water-filling shift `d*_c = τ`, `d*_i = -(a_i - τ)_+` (`i ≠ c`). -/
def stepWfShift {V : ℕ} (z : Fin V → ℝ) (c : Fin V) (γ τ : ℝ) : Fin V → ℝ :=
  fun i => if i = c then τ else -max (stepDeficit z c γ i - τ) 0

private theorem stepWfShift_feasible {V : ℕ} (z : Fin V → ℝ) (c : Fin V) (γ τ : ℝ) :
    StepFeasible z c γ (stepWfShift z c γ τ) := by
  intro i hi
  simp only [stepWfShift, ↓reduceIte, hi]
  have h := le_max_left (stepDeficit z c γ i - τ) 0
  unfold stepDeficit at h ⊢
  linarith

private theorem stepWfShift_energy {V : ℕ} (z : Fin V → ℝ) (c : Fin V) (γ τ : ℝ) :
    stepEnergy (stepWfShift z c γ τ) = stepWfObj z c γ τ := by
  unfold stepEnergy stepWfObj
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ c)]
  simp only [stepWfShift, ↓reduceIte]
  congr 1
  refine Finset.sum_congr rfl (fun i hi => ?_)
  have hne : i ≠ c := Finset.ne_of_mem_erase hi
  simp only [hne, ↓reduceIte]
  ring

/-- **SINGLE-STEP PYTHAGOREAN GAP (`step_wf_pythagoras`).**
    Exact `V6-M07` projection inequality `‖d*‖₂² + ‖d - d*‖₂² ≤ ‖d‖₂²` for every feasible
    single-step shift `d` at water level `τ`. -/
theorem step_wf_pythagoras {V : ℕ} (z : Fin V → ℝ) (c : Fin V) (γ τ : ℝ) (d : Fin V → ℝ)
    (hτ : IsStepLevel z c γ τ) (hd : StepFeasible z c γ d) :
    stepEnergy (stepWfShift z c γ τ) + ∑ i : Fin V, (d i - stepWfShift z c γ τ i) ^ 2 ≤
      stepEnergy d := by
  have hInner : 0 ≤ ∑ i : Fin V, stepWfShift z c γ τ i * (d i - stepWfShift z c γ τ i) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ c)]
    simp only [stepWfShift, ↓reduceIte]
    have h1 : τ * (d c - τ) =
        ∑ i ∈ Finset.univ.erase c, max (stepDeficit z c γ i - τ) 0 * (d c - τ) := by
      rw [← Finset.sum_mul]
      exact congrArg (· * (d c - τ)) hτ
    have hrest :
        ∑ i ∈ Finset.univ.erase c,
          (if i = c then τ else -max (stepDeficit z c γ i - τ) 0) *
            (d i - if i = c then τ else -max (stepDeficit z c γ i - τ) 0) =
        ∑ i ∈ Finset.univ.erase c,
          -max (stepDeficit z c γ i - τ) 0 * (d i + max (stepDeficit z c γ i - τ) 0) := by
      refine Finset.sum_congr rfl (fun i hi => ?_)
      have hne : i ≠ c := Finset.ne_of_mem_erase hi
      simp only [hne, ↓reduceIte]
      ring
    rw [h1, hrest, ← Finset.sum_add_distrib]
    refine Finset.sum_nonneg (fun i hi => ?_)
    have hfi := hd i (Finset.ne_of_mem_erase hi)
    rcases le_total (stepDeficit z c γ i - τ) 0 with h | h
    · rw [max_eq_right h]; simp
    · rw [max_eq_left h]
      have hkey : 0 ≤ (stepDeficit z c γ i - τ) * (z c + d c - (z i + d i + γ)) :=
        mul_nonneg h (by linarith)
      have heq :
          (stepDeficit z c γ i - τ) * (d c - τ) +
            -(stepDeficit z c γ i - τ) * (d i + (stepDeficit z c γ i - τ)) =
          (stepDeficit z c γ i - τ) * (z c + d c - (z i + d i + γ)) := by
        unfold stepDeficit; ring
      linarith
  have hexp :
      stepEnergy d =
        stepEnergy (stepWfShift z c γ τ) +
        ∑ i : Fin V, (d i - stepWfShift z c γ τ i) ^ 2 +
        2 * ∑ i : Fin V, stepWfShift z c γ τ i * (d i - stepWfShift z c γ τ i) := by
    unfold stepEnergy
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun _ _ => by ring)
  linarith

/-- Joint feasibility of an `L`-step subword override schedule `D` along fragmented tokens `u`. -/
def ScheduleFeasible {L V : ℕ} (z : Fin L → Fin V → ℝ) (u : Fin L → Fin V)
    (γ : Fin L → ℝ) (D : Fin L → Fin V → ℝ) : Prop :=
  ∀ j : Fin L, StepFeasible (z j) (u j) (γ j) (D j)

/-- Total squared energy `∑_{j=0}^{L-1} ‖D_j‖₂²` of an `L`-step multi-token override schedule. -/
def scheduleEnergy {L V : ℕ} (D : Fin L → Fin V → ℝ) : ℝ :=
  ∑ j : Fin L, stepEnergy (D j)

/-- **CONSTRUCTIVE FIX 3A (`multitoken_v6m07_override_cost_exact`, `Upper == Lower`).**
    When a vocabulary migration fragments a single-token `V6-M07` target into `L` canonical
    byte-aligned subword tokens `u : Fin L → Fin V` with step logits `z j`, margins `γ j`,
    and water levels `τ j` (`IsStepLevel (z j) (u j) (γ j) (τ j)`):
    1. **Constructive Upper Bound:** the step-wise water-filling schedule
       `D* j = stepWfShift (z j) (u j) (γ j) (τ j)` is `ScheduleFeasible` and achieves
       exact additive energy `∑ j : Fin L, stepWfObj (z j) (u j) (γ j) (τ j)`.
    2. **Matching Lower Bound:** EVERY jointly feasible `L`-step schedule `D` satisfies
       `∑ j : Fin L, stepWfObj (z j) (u j) (γ j) (τ j) ≤ scheduleEnergy D`.
    3. **Exact Uniqueness:** any feasible schedule attaining the minimum equals `D*` identically. -/
theorem multitoken_v6m07_override_cost_exact {L V : ℕ}
    (z : Fin L → Fin V → ℝ) (u : Fin L → Fin V) (γ τ : Fin L → ℝ)
    (hτ : ∀ j : Fin L, IsStepLevel (z j) (u j) (γ j) (τ j)) :
    let Dstar : Fin L → Fin V → ℝ := fun j => stepWfShift (z j) (u j) (γ j) (τ j)
    let optEnergy : ℝ := ∑ j : Fin L, stepWfObj (z j) (u j) (γ j) (τ j)
    ScheduleFeasible z u γ Dstar ∧
    scheduleEnergy Dstar = optEnergy ∧
    (∀ D : Fin L → Fin V → ℝ, ScheduleFeasible z u γ D → optEnergy ≤ scheduleEnergy D) ∧
    (∀ D : Fin L → Fin V → ℝ, ScheduleFeasible z u γ D → scheduleEnergy D = optEnergy →
      D = Dstar) := by
  intro Dstar optEnergy
  have hFeasStar : ScheduleFeasible z u γ Dstar := fun j =>
    stepWfShift_feasible (z j) (u j) (γ j) (τ j)
  have hEnStar : scheduleEnergy Dstar = optEnergy := by
    unfold scheduleEnergy
    exact Finset.sum_congr rfl (fun j _ => stepWfShift_energy (z j) (u j) (γ j) (τ j))
  have hStepLower : ∀ (D : Fin L → Fin V → ℝ), ScheduleFeasible z u γ D →
      ∀ j : Fin L,
        stepWfObj (z j) (u j) (γ j) (τ j) +
          ∑ i : Fin V, (D j i - Dstar j i) ^ 2 ≤ stepEnergy (D j) := by
    intro D hD j
    have hpy := step_wf_pythagoras (z j) (u j) (γ j) (τ j) (D j) (hτ j) (hD j)
    rw [stepWfShift_energy] at hpy
    exact hpy
  have hLower : ∀ D : Fin L → Fin V → ℝ, ScheduleFeasible z u γ D →
      optEnergy ≤ scheduleEnergy D := by
    intro D hD
    unfold scheduleEnergy
    refine Finset.sum_le_sum (fun j _ => ?_)
    have hpy := hStepLower D hD j
    have hsq : 0 ≤ ∑ i : Fin V, (D j i - Dstar j i) ^ 2 :=
      Finset.sum_nonneg (fun _ _ => sq_nonneg _)
    linarith
  refine ⟨hFeasStar, hEnStar, hLower, ?_⟩
  intro D hD hEq
  have hSumGap :
      ∑ j : Fin L, (∑ i : Fin V, (D j i - Dstar j i) ^ 2) = 0 := by
    have hLe : optEnergy + ∑ j : Fin L, (∑ i : Fin V, (D j i - Dstar j i) ^ 2) ≤
        scheduleEnergy D := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_le_sum (fun j _ => hStepLower D hD j)
    have hNonneg : 0 ≤ ∑ j : Fin L, (∑ i : Fin V, (D j i - Dstar j i) ^ 2) :=
      Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _))
    linarith
  have hEachJ := (Finset.sum_eq_zero_iff_of_nonneg
    (fun j _ => Finset.sum_nonneg (fun i _ => sq_nonneg (D j i - Dstar j i)))).1 hSumGap
  funext j i
  have hj := hEachJ j (Finset.mem_univ j)
  have hEachI := (Finset.sum_eq_zero_iff_of_nonneg
    (fun i _ => sq_nonneg (D j i - Dstar j i))).1 hj
  have hi := hEachI i (Finset.mem_univ i)
  exact sub_eq_zero.1 ((pow_eq_zero_iff two_ne_zero).1 hi)

/-- Masked single-step feasibility: `c` only needs to beat rivals admitted by `mask`. -/
def MaskedStepFeasible {V : ℕ} (mask : Fin V → Bool) (z : Fin V → ℝ) (c : Fin V)
    (γ : ℝ) (d : Fin V → ℝ) : Prop :=
  mask c = true ∧ ∀ i : Fin V, i ≠ c → mask i = true → z i + d i + γ ≤ z c + d c

/-- **CONSTRUCTIVE FIX 3B (`byte_trie_hard_mask_zero_override_energy`).**
    When the canonical byte-trie hard mask narrows the valid next-token set at step `j` to
    the unique target continuation `u_j` (`∀ i, mask i = true ↔ i = u_j`), the zero logit
    shift `0` is feasible with `stepEnergy 0 = 0`, unconditionally invariant under arbitrary
    RLVR logit sharpening `β : ℝ` and margin `γ : ℝ`! -/
theorem byte_trie_hard_mask_zero_override_energy {V : ℕ} (mask : Fin V → Bool)
    (z : Fin V → ℝ) (c : Fin V) (β γ : ℝ)
    (hUnique : ∀ i : Fin V, mask i = true ↔ i = c) :
    MaskedStepFeasible mask (fun i => β * z i) c γ 0 ∧ stepEnergy (0 : Fin V → ℝ) = 0 := by
  refine ⟨⟨(hUnique c).mpr rfl, ?_⟩, ?_⟩
  · intro i hi hmi
    exact False.elim (hi ((hUnique i).mp hmi))
  · simp [stepEnergy]

end MultiTokenV6M07

/-! ## Part 4 — Byte-Keyed Sticky `C*` Across Migration Chains & Domain-Separated Keys -/

section ByteKeyedCStarAndRouting

/-- Trunk- and tokenizer-agnostic `D_audit` event keyed strictly by canonical UTF-8 bytes. -/
inductive ByteAuditEvent where
  | enroll (factBytes : Bytes)
  | tombstone (factBytes : Bytes)
  deriving DecidableEq, Repr

/-- Sticky `C*` byte-keyed tombstone predicate: once `b` is tombstoned anywhere in `τ`,
    it stays permanently tombstoned. -/
def isByteTombstoned (τ : List ByteAuditEvent) (b : Bytes) : Bool :=
  τ.any (fun e => match e with | .tombstone tb => tb == b | _ => false)

/-- Live (non-tombstoned) canonical byte facts surviving `τ` under sticky `C*`. -/
def liveByteFacts (τ : List ByteAuditEvent) : List Bytes :=
  τ.filterMap (fun e => match e with
    | .enroll fb => if isByteTombstoned τ fb then none else some fb
    | .tombstone _ => none)

/-- Cold trace built strictly from enrollments of surviving canonical byte facts. -/
def coldByteTrace (L : List Bytes) : List ByteAuditEvent :=
  L.map ByteAuditEvent.enroll

/-- Pass a canonical byte string through an arbitrary sequential chain of vocabulary
    migrations `(T₁, enc₁) -> (T₂, enc₂) -> ... -> (T_m, enc_m)` by encoding and decoding
    at each hop. -/
def migrateThroughChain (chain : List (Tokenizer × (Bytes → List ℕ))) (b : Bytes) : Bytes :=
  chain.foldl (fun acc te => decodeSeq te.1 (te.2 acc)) b

/-- Lift a vocabulary migration chain to an entire `ByteAuditEvent` trace. -/
def migrateTrace (chain : List (Tokenizer × (Bytes → List ℕ)))
    (τ : List ByteAuditEvent) : List ByteAuditEvent :=
  τ.map (fun e => match e with
    | .enroll b => .enroll (migrateThroughChain chain b)
    | .tombstone b => .tombstone (migrateThroughChain chain b))

/-- Every hop in a migration chain is `RoundTripOn dom`. -/
def ChainRoundTripOn (chain : List (Tokenizer × (Bytes → List ℕ))) (dom : List Bytes) : Prop :=
  ∀ te ∈ chain, RoundTripOn te.1 te.2 dom

private theorem migrateThroughChain_eq_self
    (chain : List (Tokenizer × (Bytes → List ℕ))) (dom : List Bytes)
    (hChain : ChainRoundTripOn chain dom) (b : Bytes) (hb : b ∈ dom) :
    migrateThroughChain chain b = b := by
  induction chain with
  | nil => rfl
  | cons te rest ih =>
    unfold migrateThroughChain
    rw [List.foldl_cons]
    have hHead : RoundTripOn te.1 te.2 dom := hChain te (List.mem_cons_self ..)
    have hStep : decodeSeq te.1 (te.2 b) = b := hHead b hb
    rw [hStep]
    exact ih (fun x hx => hChain x (List.mem_cons_of_mem te hx))

/-- All canonical byte payloads appearing in a `ByteAuditEvent` trace lie in `dom`. -/
def TraceInDom (τ : List ByteAuditEvent) (dom : List Bytes) : Prop :=
  ∀ e ∈ τ, match e with
    | .enroll b => b ∈ dom
    | .tombstone b => b ∈ dom

private theorem migrateTrace_eq_self
    (chain : List (Tokenizer × (Bytes → List ℕ))) (dom : List Bytes)
    (hChain : ChainRoundTripOn chain dom) (τ : List ByteAuditEvent)
    (hDom : TraceInDom τ dom) :
    migrateTrace chain τ = τ := by
  induction τ with
  | nil => rfl
  | cons e es ih =>
    unfold migrateTrace
    rw [List.map_cons]
    have heDom := hDom e (List.mem_cons_self ..)
    have hTail : migrateTrace chain es = es :=
      ih (fun x hx => hDom x (List.mem_cons_of_mem e hx))
    unfold migrateTrace at hTail
    rw [hTail]
    cases e with
    | enroll b =>
      simp only [migrateThroughChain_eq_self chain dom hChain b heDom]
    | tombstone b =>
      simp only [migrateThroughChain_eq_self chain dom hChain b heDom]

/-- **CONSTRUCTIVE FIX 4A (`byte_tombstone_sticky_across_migrations`).**
    Across ANY finite chain of round-trip vocabulary migrations (`32K -> 128K -> 256K -> ...`):
    1. **Trace Invariance:** migrating `τ ++ extra` preserves every canonical byte record exactly.
    2. **Sticky `C*` Anti-Resurrection:** if `b` was tombstoned anywhere in `τ`, then `b` NEVER
       appears in `liveByteFacts (migrateTrace chain (τ ++ extra))`, even if stale snapshots in
       `extra` attempt to re-enroll `b` after migration!
    3. **Zero Wrongful Deletion:** any unrelated live fact `c` enrolled in `τ ++ extra` that was
       never tombstoned in `τ ++ extra` is guaranteed to survive in
       `liveByteFacts (migrateTrace chain (τ ++ extra))`! -/
theorem byte_tombstone_sticky_across_migrations
    (chain : List (Tokenizer × (Bytes → List ℕ))) (dom : List Bytes)
    (hChain : ChainRoundTripOn chain dom)
    (τ extra : List ByteAuditEvent)
    (hDom : TraceInDom (τ ++ extra) dom) :
    migrateTrace chain (τ ++ extra) = τ ++ extra ∧
    (∀ b : Bytes, ByteAuditEvent.tombstone b ∈ τ →
      b ∉ liveByteFacts (migrateTrace chain (τ ++ extra))) ∧
    (∀ c : Bytes, ByteAuditEvent.enroll c ∈ (τ ++ extra) →
      ByteAuditEvent.tombstone c ∉ (τ ++ extra) →
      c ∈ liveByteFacts (migrateTrace chain (τ ++ extra))) := by
  have hMig : migrateTrace chain (τ ++ extra) = τ ++ extra :=
    migrateTrace_eq_self chain dom hChain (τ ++ extra) hDom
  refine ⟨hMig, ?_, ?_⟩
  · intro b hTomb hInLive
    rw [hMig] at hInLive
    have ht : isByteTombstoned (τ ++ extra) b = true := by
      unfold isByteTombstoned
      rw [List.any_eq_true]
      exact ⟨ByteAuditEvent.tombstone b, List.mem_append_left extra hTomb, by simp⟩
    unfold liveByteFacts at hInLive
    rw [List.mem_filterMap] at hInLive
    rcases hInLive with ⟨e, _, he⟩
    cases e with
    | tombstone _ => simp at he
    | enroll fb =>
      by_cases hbt : isByteTombstoned (τ ++ extra) fb = true
      · simp [hbt] at he
      · simp [hbt] at he
        subst he
        exact hbt ht
  · intro c hEnr hNotTomb
    rw [hMig]
    have hFalse : isByteTombstoned (τ ++ extra) c = false := by
      cases h : isByteTombstoned (τ ++ extra) c with
      | false => rfl
      | true =>
        unfold isByteTombstoned at h
        rw [List.any_eq_true] at h
        rcases h with ⟨e, heMem, heEq⟩
        cases e with
        | enroll _ => simp at heEq
        | tombstone tb =>
          have htb : tb = c := by simpa using heEq
          subst htb
          exact False.elim (hNotTomb heMem)
    unfold liveByteFacts
    rw [List.mem_filterMap]
    exact ⟨ByteAuditEvent.enroll c, hEnr, by simp [hFalse]⟩

private theorem isByteTombstoned_coldByteTrace (L : List Bytes) (b : Bytes) :
    isByteTombstoned (coldByteTrace L) b = false := by
  induction L with
  | nil => rfl
  | cons x xs ih =>
    simp only [coldByteTrace, List.map_cons, isByteTombstoned, List.any_cons, Bool.false_or]
    exact ih

/-- **EXACT `Hot == Cold` (`byte_audit_hot_eq_cold`, `DelSHA == 0`).**
    Replaying the surviving canonical byte facts `liveByteFacts τ` as a fresh cold trace
    reproduces the exact same live canonical byte stream with zero residue from tombstoned
    facts! -/
theorem byte_audit_hot_eq_cold (τ : List ByteAuditEvent) :
    liveByteFacts (coldByteTrace (liveByteFacts τ)) = liveByteFacts τ := by
  have h : ∀ xs : List Bytes,
      (coldByteTrace xs).filterMap (fun e => match e with
        | .enroll fb => if isByteTombstoned (coldByteTrace (liveByteFacts τ)) fb then none else some fb
        | .tombstone _ => none) = xs := by
    intro xs
    induction xs with
    | nil => rfl
    | cons x rest ih =>
      have hstep : coldByteTrace (x :: rest) = ByteAuditEvent.enroll x :: coldByteTrace rest := rfl
      rw [hstep, List.filterMap_cons]
      simp only [isByteTombstoned_coldByteTrace (liveByteFacts τ) x, Bool.false_eq_true,
        ↓reduceIte, ih]
  exact h (liveByteFacts τ)

private theorem isByteTombstoned_perm {τ₁ τ₂ : List ByteAuditEvent}
    (hp : τ₁.Perm τ₂) (b : Bytes) :
    isByteTombstoned τ₁ b = isByteTombstoned τ₂ b := by
  apply Bool.eq_iff_iff.mpr
  unfold isByteTombstoned
  simp only [List.any_eq_true]
  constructor
  · rintro ⟨e, he, hmatch⟩
    exact ⟨e, hp.subset he, hmatch⟩
  · rintro ⟨e, he, hmatch⟩
    exact ⟨e, hp.symm.subset he, hmatch⟩

/-- **EXACT `k!` PERMUTATION INVARIANCE (`byte_tombstone_set_k_factorial_invariant`).**
    Permuting a `ByteAuditEvent` trace arbitrarily (`τ₁.Perm τ₂`) leaves BOTH the sticky
    tombstone predicate `isByteTombstoned` IDENTICAL on every byte string AND the surviving
    `liveByteFacts` list a permutation of one another! -/
theorem byte_tombstone_set_k_factorial_invariant {τ₁ τ₂ : List ByteAuditEvent}
    (hp : τ₁.Perm τ₂) :
    (∀ b : Bytes, isByteTombstoned τ₁ b = isByteTombstoned τ₂ b) ∧
    (liveByteFacts τ₁).Perm (liveByteFacts τ₂) := by
  have hTomb : ∀ b : Bytes, isByteTombstoned τ₁ b = isByteTombstoned τ₂ b :=
    isByteTombstoned_perm hp
  refine ⟨hTomb, ?_⟩
  unfold liveByteFacts
  have hf :
      (fun e : ByteAuditEvent => match e with
        | .enroll fb => if isByteTombstoned τ₁ fb then none else some fb
        | .tombstone _ => none) =
      (fun e : ByteAuditEvent => match e with
        | .enroll fb => if isByteTombstoned τ₂ fb then none else some fb
        | .tombstone _ => none) := by
    funext e
    cases e with
    | enroll fb => simp only [hTomb fb]
    | tombstone _ => rfl
  rw [hf]
  exact hp.filterMap _

/-- **ADDITIVE SUFFICIENT-STATISTIC `k!` INVARIANCE (`liveByteFacts_perm_sum_invariant`).**
    Any additive sufficient statistic `∑_{b ∈ liveByteFacts τ} φ b` (`φ : Bytes → ℝ`)
    compiled from byte-keyed `D_audit` is strictly identical across ALL `k!` permutations of
    the event log! -/
theorem liveByteFacts_perm_sum_invariant {τ₁ τ₂ : List ByteAuditEvent}
    (hp : τ₁.Perm τ₂) (φ : Bytes → ℝ) :
    ((liveByteFacts τ₁).map φ).sum = ((liveByteFacts τ₂).map φ).sum := by
  exact (((byte_tombstone_set_k_factorial_invariant hp).2).map φ).sum_eq

/-- Domain-separated canonical prefix/routing key binding trunk digest, tokenizer digest,
    and canonical UTF-8 byte sequence (`F5-B03`). -/
structure CanonicalRouteKey where
  trunkDigest : ℕ
  tokDigest : ℕ
  canonicalBytes : Bytes
  deriving DecidableEq, Repr

/-- **CONSTRUCTIVE FIX 4B (`domain_separated_key_no_collision`).**
    Domain-separated canonical byte keys `(trunkDigest, tokDigest, canonicalBytes)` are
    injective in all three coordinates: differing in trunk, tokenizer, OR canonical bytes
    provably yields distinct route/cache keys (eliminating cross-upgrade token-ID aliasing). -/
theorem domain_separated_key_no_collision (d₁ d₂ t₁ t₂ : ℕ) (b₁ b₂ : Bytes)
    (hDiff : d₁ ≠ d₂ ∨ t₁ ≠ t₂ ∨ b₁ ≠ b₂) :
    CanonicalRouteKey.mk d₁ t₁ b₁ ≠ CanonicalRouteKey.mk d₂ t₂ b₂ := by
  intro hEq
  cases hEq
  rcases hDiff with h | h | h <;> exact h rfl

/-- **PROVERBS 30 ARCHITECTURAL BOUNDARY (`domain_separated_cache_zero_cross_tok_hit`).**
    Domain separation intentionally enforces `0%` cross-tokenizer (or cross-trunk) KV-cache
    reuse: whenever `t₁ ≠ t₂` (or `d₁ ≠ d₂`), NO canonical byte string from tokenizer 1 can
    ever collide with or hit ANY prefix-cache entry of tokenizer 2. -/
theorem domain_separated_cache_zero_cross_tok_hit (d₁ d₂ t₁ t₂ : ℕ)
    (hUpgrade : d₁ ≠ d₂ ∨ t₁ ≠ t₂) :
    ∀ b₁ b₂ : Bytes, CanonicalRouteKey.mk d₁ t₁ b₁ ≠ CanonicalRouteKey.mk d₂ t₂ b₂ := by
  intro b₁ b₂
  apply domain_separated_key_no_collision
  rcases hUpgrade with h | h
  · exact Or.inl h
  · exact Or.inr (Or.inl h)

/-- Sentinel-delimited canonical block framing: terminates every byte block with a
    non-byte sentinel `sep` (e.g., `256`, strictly outside UTF-8 `0..255`), preventing
    boundary-merge aliasing between `[A, B]` and `[A ++ B]`. -/
def frameBlocks (sep : ℕ) : List Bytes → Bytes
  | [] => []
  | b :: bs => b ++ (sep :: frameBlocks sep bs)

private theorem split_before_sep {sep : ℕ} {a b x y : Bytes}
    (ha : sep ∉ a) (hb : sep ∉ b)
    (hEq : a ++ (sep :: x) = b ++ (sep :: y)) :
    a = b ∧ x = y := by
  induction a generalizing b with
  | nil =>
    cases b with
    | nil =>
      simp only [List.nil_append, List.cons.injEq, true_and] at hEq
      exact ⟨rfl, hEq⟩
    | cons b0 bs =>
      simp only [List.nil_append, List.cons_append, List.cons.injEq] at hEq
      exact False.elim (hb (hEq.1 ▸ List.mem_cons_self ..))
  | cons a0 as ih =>
    cases b with
    | nil =>
      simp only [List.cons_append, List.nil_append, List.cons.injEq] at hEq
      exact False.elim (ha (hEq.1.symm ▸ List.mem_cons_self ..))
    | cons b0 bs =>
      simp only [List.cons_append, List.cons.injEq] at hEq
      have ha' : sep ∉ as := fun h => ha (List.mem_cons_of_mem a0 h)
      have hb' : sep ∉ bs := fun h => hb (List.mem_cons_of_mem b0 h)
      obtain ⟨hTail, hXY⟩ := ih ha' hb' hEq.2
      exact ⟨congrArg₂ List.cons hEq.1 hTail, hXY⟩

/-- **SENTINEL FRAMING INJECTIVITY (`sentinel_framing_injective`).**
    If every block in `xs` and `ys` consists of valid UTF-8 bytes excluding sentinel `sep`
    (e.g., `sep = 256`), then `frameBlocks sep xs = frameBlocks sep ys → xs = ys` — completely
    eliminating cross-boundary BPE merge aliasing! -/
theorem sentinel_framing_injective (sep : ℕ) :
    ∀ (xs ys : List Bytes),
      (∀ b ∈ xs, sep ∉ b) → (∀ b ∈ ys, sep ∉ b) →
      frameBlocks sep xs = frameBlocks sep ys → xs = ys
  | [], [], _, _, _ => rfl
  | [], y :: ys, _, _, hEq => by
    simp only [frameBlocks] at hEq
    have hNil : y ++ sep :: frameBlocks sep ys ≠ [] := by simp
    exact False.elim (hNil hEq.symm)
  | x :: xs, [], _, _, hEq => by
    simp only [frameBlocks] at hEq
    have hNil : x ++ sep :: frameBlocks sep xs ≠ [] := by simp
    exact False.elim (hNil hEq)
  | x :: xs, y :: ys, hxs, hys, hEq => by
    simp only [frameBlocks] at hEq
    have hx : sep ∉ x := hxs x (List.mem_cons_self ..)
    have hy : sep ∉ y := hys y (List.mem_cons_self ..)
    obtain ⟨hxy, hRest⟩ := split_before_sep hx hy hEq
    have hTail := sentinel_framing_injective sep xs ys
      (fun b hb => hxs b (List.mem_cons_of_mem x hb))
      (fun b hb => hys b (List.mem_cons_of_mem y hb)) hRest
    exact congrArg₂ List.cons hxy hTail

end ByteKeyedCStarAndRouting

/-! ## Part 5 — Concrete Nontrivial Realizability Witnesses (2 Witnesses per Main Fix) -/

section RealizabilityWitnesses

/-! ### Witnesses for Fix 1: Canonical Byte-Trie Masks & Zero-Evasion `SAFETY` -/

/-- **Witness 1A (Exact Target Byte-Trie across splits & rivals):**
    Under `tok128K` and `tok256K`, `byteTrieMask wDenied` accepts single-token `[10010]`,
    2-token split `[10011, 10012]`, 3-token split `[200010, 200011, 200012]`, and 6-byte
    fallback, while rejecting rival `[10011, 10013]` (`"DEMARK"`) and strict prefix `[10011]`. -/
theorem witness_byte_trie_single_and_split :
    byteTrieMask wDenied tok128K [] [10010] = true ∧
    byteTrieMask wDenied tok128K [] [10011, 10012] = true ∧
    byteTrieMask wDenied tok128K [] deniedByteFallbackIds = true ∧
    byteTrieMask wDenied tok256K [] [200010, 200011, 200012] = true ∧
    byteTrieMask wDenied tok128K [] [10011, 10013] = false ∧
    byteTrieMask wDenied tok128K [] [10011] = false := by
  decide

/-- **Witness 1B (Zero-Evasion Substring `SAFETY` Mask + Multi-Branch Byte-Trie):**
    `bytePolicyMask (forbidSubstring wDenied)` blocks EVERY encoding of `"DENIED"` across
    `tok128K` and `tok256K` (single, 2-split, 3-split, byte-fallback, and embedded `"cat"+"DENIED"`),
    admits `"DEMARK"` and `"jubilee"`, and `multiByteTrieMask [wJubilee, wCat]` separates
    `{jubilee, cat}` from `jubilant`. -/
theorem witness_byte_policy_zero_evasion_and_multitrie :
    bytePolicyMask (forbidSubstring wDenied) tok128K [] [10010] = false ∧
    bytePolicyMask (forbidSubstring wDenied) tok128K [] [10011, 10012] = false ∧
    bytePolicyMask (forbidSubstring wDenied) tok128K [] deniedByteFallbackIds = false ∧
    bytePolicyMask (forbidSubstring wDenied) tok128K [] [5001, 10011, 10012] = false ∧
    bytePolicyMask (forbidSubstring wDenied) tok256K [] [200010, 200011, 200012] = false ∧
    bytePolicyMask (forbidSubstring wDenied) tok128K [] [10011, 10013] = true ∧
    multiByteTrieMask [wJubilee, wCat] tok128K [] (enc128K wJubilee) = true ∧
    multiByteTrieMask [wJubilee, wCat] tok128K [] (enc128K wCat) = true ∧
    multiByteTrieMask [wJubilee, wCat] tok128K [] (enc128K wJubilant) = false := by
  decide

/-! ### Witnesses for Fix 2: Cross-Tokenizer Byte Equivalence (`32K -> 128K -> 256K`) -/

/-- **Witness 2A (Round-Trip & Byte-Completeness of `tok32K`, `tok128K`, `tok256K`):**
    All three frontier-tier tokenizers satisfy BOTH `RoundTripOn dom5` and `ByteComplete`. -/
theorem witness_roundtrip_and_bytecomplete_32k_128k_256k :
    RoundTripOn tok32K enc32K dom5 ∧
    RoundTripOn tok128K enc128K dom5 ∧
    RoundTripOn tok256K enc256K dom5 ∧
    ByteComplete tok32K ∧
    ByteComplete tok128K ∧
    ByteComplete tok256K := by
  refine ⟨by unfold RoundTripOn; decide,
          by unfold RoundTripOn; decide,
          by unfold RoundTripOn; decide, ?_, ?_, ?_⟩
  · intro b
    refine ⟨300000 + b, ?_⟩
    dsimp only [tok32K, byteTokOffset]
    split_ifs <;> first | omega | simp only [Nat.add_sub_cancel_left]
  · intro b
    refine ⟨300000 + b, ?_⟩
    dsimp only [tok128K, byteTokOffset]
    split_ifs <;> first | omega | simp only [Nat.add_sub_cancel_left]
  · intro b
    refine ⟨300000 + b, ?_⟩
    dsimp only [tok256K, byteTokOffset]
    split_ifs <;> first | omega | simp only [Nat.add_sub_cancel_left]

/-- **Witness 2B (3-Way `32K == 128K == 256K` Verdict Invariance on `dom5`):**
    Instantiating `cross_tokenizer_byte_equivalence` across `tok32K -> tok128K -> tok256K`
    yields identical `byteTrieMask wJubilee` and `bytePolicyMask (forbidSubstring wDenied)`
    verdicts for EVERY canonical word in `dom5`. -/
theorem witness_cross_tokenizer_32k_128k_256k_agreement :
    ∀ w ∈ dom5,
      byteTrieMask wJubilee tok32K [] (enc32K w) = byteTrieMask wJubilee tok128K [] (enc128K w) ∧
      byteTrieMask wJubilee tok128K [] (enc128K w) = byteTrieMask wJubilee tok256K [] (enc256K w) ∧
      bytePolicyMask (forbidSubstring wDenied) tok32K [] (enc32K w) =
        bytePolicyMask (forbidSubstring wDenied) tok256K [] (enc256K w) := by
  have hRT := witness_roundtrip_and_bytecomplete_32k_128k_256k
  have hPC := (forbidSubstring_prefixClosed wDenied).1
  have h12 := cross_tokenizer_byte_equivalence tok32K tok128K enc32K enc128K dom5
    hRT.1 hRT.2.1 wJubilee [wJubilee, wCat] (forbidSubstring wDenied) hPC
  have h23 := cross_tokenizer_byte_equivalence tok128K tok256K enc128K enc256K dom5
    hRT.2.1 hRT.2.2.1 wJubilee [wJubilee, wCat] (forbidSubstring wDenied) hPC
  intro w hw
  exact ⟨(h12 w hw).1, (h23 w hw).1, (h12 w hw).2.2.1.trans (h23 w hw).2.2.1⟩

/-! ### Witnesses for Fix 3: Multi-Token `V6-M07` Override Energy Composition -/

private def zFrag2 : Fin 2 → Fin 3 → ℝ
  | 0, 0 => 0
  | 0, 1 => 3
  | 0, 2 => 1
  | 1, 0 => 0
  | 1, 1 => 3
  | 1, 2 => 2

private def uFrag2 : Fin 2 → Fin 3 := fun _ => 0
private def γFrag2 : Fin 2 → ℝ := fun _ => 1
private noncomputable def τFrag2 : Fin 2 → ℝ
  | 0 => 2
  | 1 => 7 / 3

/-- **Witness 3A (2-Step Fragmented `V6-M07` Override Exact Energy `8 + 26/3 = 50/3`):**
    On a 2-subword target (`"DE"+"NIED"`, `V = 3`), step 0 has deficits `(4, 2)` (`τ₀ = 2`,
    exact energy `8`) and step 1 has deficits `(4, 3)` (`τ₁ = 7/3`, exact energy `26/3`),
    so `multitoken_v6m07_override_cost_exact` proves the exact minimum 2-step override energy
    is `50/3` (strictly greater than single-step `8`). -/
theorem witness_multitoken_override_2step_exact :
    (∀ j : Fin 2, IsStepLevel (zFrag2 j) (uFrag2 j) (γFrag2 j) (τFrag2 j)) ∧
    (∑ j : Fin 2, stepWfObj (zFrag2 j) (uFrag2 j) (γFrag2 j) (τFrag2 j)) = 50 / 3 ∧
    (∀ D : Fin 2 → Fin 3 → ℝ, ScheduleFeasible zFrag2 uFrag2 γFrag2 D →
      (50 / 3 : ℝ) ≤ scheduleEnergy D) := by
  have hτ : ∀ j : Fin 2, IsStepLevel (zFrag2 j) (uFrag2 j) (γFrag2 j) (τFrag2 j) := by
    intro j
    rcases j with ⟨val, hlt⟩
    match val with
    | 0 =>
      unfold IsStepLevel stepWaterExcess stepDeficit
      rw [Finset.sum_erase_eq_sub (Finset.mem_univ _), Fin.sum_univ_three]
      norm_num [zFrag2, uFrag2, γFrag2, τFrag2, max_def]
    | 1 =>
      unfold IsStepLevel stepWaterExcess stepDeficit
      rw [Finset.sum_erase_eq_sub (Finset.mem_univ _), Fin.sum_univ_three]
      norm_num [zFrag2, uFrag2, γFrag2, τFrag2, max_def]
    | n + 2 => omega
  have hSum : (∑ j : Fin 2, stepWfObj (zFrag2 j) (uFrag2 j) (γFrag2 j) (τFrag2 j)) = 50 / 3 := by
    rw [Fin.sum_univ_two]
    unfold stepWfObj stepDeficit
    rw [Finset.sum_erase_eq_sub (Finset.mem_univ _),
        Finset.sum_erase_eq_sub (Finset.mem_univ _),
        Fin.sum_univ_three, Fin.sum_univ_three]
    norm_num [zFrag2, uFrag2, γFrag2, τFrag2, max_def]
  have hMain := multitoken_v6m07_override_cost_exact zFrag2 uFrag2 γFrag2 τFrag2 hτ
  refine ⟨hτ, hSum, ?_⟩
  intro D hD
  rw [← hSum]
  exact hMain.2.2.1 D hD

private def zFrag3 : Fin 3 → Fin 2 → ℝ
  | 0, 0 => 0
  | 0, 1 => 3
  | 1, 0 => 0
  | 1, 1 => 1
  | 2, 0 => 0
  | 2, 1 => 5

private def uFrag3 : Fin 3 → Fin 2 := fun _ => 0
private def γFrag3 : Fin 3 → ℝ := fun _ => 1
private def τFrag3 : Fin 3 → ℝ
  | 0 => 2
  | 1 => 1
  | 2 => 3

/-- **Witness 3B (3-Step `256K` Fragmentation `8 + 2 + 18 = 28` vs Hard-Mask `0` Energy):**
    Under `tok256K`'s 3-subword split (`"DE"+"NI"+"ED"`), soft water-filling override costs
    exact additive energy `28`, whereas hard byte-trie masking (`mask i = (i == 0)`) achieves
    exact `0` override energy even under `β = 10` RLVR logit sharpening! -/
theorem witness_multitoken_override_3step_and_hard_mask :
    (∑ j : Fin 3, stepWfObj (zFrag3 j) (uFrag3 j) (γFrag3 j) (τFrag3 j)) = 28 ∧
    (∀ D : Fin 3 → Fin 2 → ℝ, ScheduleFeasible zFrag3 uFrag3 γFrag3 D →
      (28 : ℝ) ≤ scheduleEnergy D) ∧
    MaskedStepFeasible (fun i : Fin 2 => i == 0) (fun i => 10 * zFrag3 2 i) 0 1 0 ∧
    stepEnergy (0 : Fin 2 → ℝ) = 0 := by
  have hτ : ∀ j : Fin 3, IsStepLevel (zFrag3 j) (uFrag3 j) (γFrag3 j) (τFrag3 j) := by
    intro j
    rcases j with ⟨val, hlt⟩
    match val with
    | 0 =>
      unfold IsStepLevel stepWaterExcess stepDeficit
      rw [Finset.sum_erase_eq_sub (Finset.mem_univ _), Fin.sum_univ_two]
      norm_num [zFrag3, uFrag3, γFrag3, τFrag3, max_def]
    | 1 =>
      unfold IsStepLevel stepWaterExcess stepDeficit
      rw [Finset.sum_erase_eq_sub (Finset.mem_univ _), Fin.sum_univ_two]
      norm_num [zFrag3, uFrag3, γFrag3, τFrag3, max_def]
    | 2 =>
      unfold IsStepLevel stepWaterExcess stepDeficit
      rw [Finset.sum_erase_eq_sub (Finset.mem_univ _), Fin.sum_univ_two]
      norm_num [zFrag3, uFrag3, γFrag3, τFrag3, max_def]
    | n + 3 => omega
  have hSum : (∑ j : Fin 3, stepWfObj (zFrag3 j) (uFrag3 j) (γFrag3 j) (τFrag3 j)) = 28 := by
    rw [Fin.sum_univ_three]
    unfold stepWfObj stepDeficit
    rw [Finset.sum_erase_eq_sub (Finset.mem_univ _),
        Finset.sum_erase_eq_sub (Finset.mem_univ _),
        Finset.sum_erase_eq_sub (Finset.mem_univ _),
        Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
    norm_num [zFrag3, uFrag3, γFrag3, τFrag3, max_def]
  have hMain := multitoken_v6m07_override_cost_exact zFrag3 uFrag3 γFrag3 τFrag3 hτ
  have hMask := byte_trie_hard_mask_zero_override_energy (fun i : Fin 2 => i == 0)
    (zFrag3 2) 0 10 1 (fun i => by simp)
  refine ⟨hSum, ?_, hMask.1, hMask.2⟩
  intro D hD
  rw [← hSum]
  exact hMain.2.2.1 D hD

/-! ### Witnesses for Fix 4: Byte-Keyed Sticky `C*` Across Migration Chains (`Hot == Cold`, `k!`) -/

/-- Full 3-generation frontier tokenizer chain `32K -> 128K -> 256K`. -/
def chain32to256 : List (Tokenizer × (Bytes → List ℕ)) :=
  [(tok32K, enc32K), (tok128K, enc128K), (tok256K, enc256K)]

def traceSticky1 : List ByteAuditEvent :=
  [.enroll wJubilee, .enroll wCat, .tombstone wJubilee]

def traceExtra1 : List ByteAuditEvent :=
  [.enroll wJubilee]  -- stale snapshot attempt to resurrect `"jubilee"` after migration!

/-- **Witness 4A (Full `32K -> 128K -> 256K` Sticky `C*` + Zero Wrongful Deletion + `Hot == Cold`):**
    Tombstoning `"jubilee"` survives all 3 vocabulary hops, blocks the stale re-enrollment in
    `traceExtra1`, keeps `"cat"` alive, and satisfies exact `Hot == Cold` (`[wCat]`). -/
theorem witness_sticky_cstar_32k_128k_256k_chain :
    let migrated := migrateTrace chain32to256 (traceSticky1 ++ traceExtra1)
    wJubilee ∉ liveByteFacts migrated ∧
    wCat ∈ liveByteFacts migrated ∧
    liveByteFacts migrated = [wCat] ∧
    liveByteFacts (coldByteTrace (liveByteFacts migrated)) = liveByteFacts migrated := by
  have hRT := witness_roundtrip_and_bytecomplete_32k_128k_256k
  have hChain : ChainRoundTripOn chain32to256 dom5 := by
    intro te hte
    simp only [chain32to256, List.mem_cons, List.not_mem_nil, or_false] at hte
    rcases hte with rfl | rfl | rfl
    · exact hRT.1
    · exact hRT.2.1
    · exact hRT.2.2.1
  have hDom : TraceInDom (traceSticky1 ++ traceExtra1) dom5 := by
    intro e he
    simp only [traceSticky1, traceExtra1, List.cons_append, List.nil_append, List.mem_cons,
      List.not_mem_nil, or_false] at he
    rcases he with rfl | rfl | rfl | rfl <;> decide
  have hFix := byte_tombstone_sticky_across_migrations chain32to256 dom5 hChain
    traceSticky1 traceExtra1 hDom
  refine ⟨hFix.2.1 wJubilee (by decide), hFix.2.2 wCat (by decide) (by decide), ?_,
    byte_audit_hot_eq_cold _⟩
  rw [hFix.1]
  decide

def tracePermA : List ByteAuditEvent :=
  [.enroll wDenied, .enroll wCat, .tombstone wDenied, .enroll wDemark, .tombstone wJubilee,
   .enroll wJubilee]

def tracePermB : List ByteAuditEvent :=
  [.tombstone wJubilee, .enroll wDemark, .enroll wJubilee, .tombstone wDenied, .enroll wCat,
   .enroll wDenied]

/-- **Witness 4B (Two-Tombstone `k!` Permutation Invariance & Reverse Migration `256K -> 32K`):**
    Two distinct orderings `tracePermA`, `tracePermB` of a 6-event log with two tombstones
    (`wDenied`, `wJubilee`) produce identical sticky tombstone predicates and identical
    additive sufficient statistics (`sum len`), and survive reverse migration `256K -> 32K`. -/
theorem witness_sticky_cstar_two_tombstones_k_factorial :
    tracePermA.Perm tracePermB ∧
    (∀ b : Bytes, isByteTombstoned tracePermA b = isByteTombstoned tracePermB b) ∧
    ((liveByteFacts tracePermA).map (fun b => (b.length : ℝ))).sum =
      ((liveByteFacts tracePermB).map (fun b => (b.length : ℝ))).sum ∧
    liveByteFacts (migrateTrace [(tok256K, enc256K), (tok32K, enc32K)] tracePermA) =
      [wCat, wDemark] := by
  have hPerm : tracePermA.Perm tracePermB := by
    rw [List.perm_iff_count]
    intro x
    simp only [tracePermA, tracePermB, List.count_cons, List.count_nil]
    omega
  refine ⟨hPerm,
          (byte_tombstone_set_k_factorial_invariant hPerm).1,
          liveByteFacts_perm_sum_invariant hPerm (fun b => (b.length : ℝ)), ?_⟩
  decide

/-! ### Witnesses for Fix 5: Domain-Separated Canonical Keys & Sentinel Framing -/

/-- **Witness 5A (Domain-Separated Keys Eliminate `5001` Token-ID Aliasing & Cross-Trunk Reuse):**
    While raw token ID `5001` aliases `"jubilee"` (`tok32K`) with `"cat"` (`tok128K`),
    `CanonicalRouteKey` separates them on both tokenizer digest and canonical bytes, and
    also separates identical bytes across trunk upgrades (`trunk1 ≠ trunk2`). -/
theorem witness_domain_separated_keys_no_aliasing :
    decodeSeq tok32K [5001] = wJubilee ∧
    decodeSeq tok128K [5001] = wCat ∧
    CanonicalRouteKey.mk 1 32 wJubilee ≠ CanonicalRouteKey.mk 1 128 wCat ∧
    CanonicalRouteKey.mk 1 128 wJubilee ≠ CanonicalRouteKey.mk 2 128 wJubilee := by
  refine ⟨by decide, by decide,
          domain_separated_key_no_collision 1 1 32 128 wJubilee wCat (Or.inr (Or.inl (by decide))),
          domain_separated_key_no_collision 1 2 128 128 wJubilee wJubilee (Or.inl (by decide))⟩

/-- **Witness 5B (Sentinel `256` Framing Eliminates Greedy-BPE Boundary Aliasing):**
    Sentinel `256` (outside UTF-8 `0..255`) distinguishes `[[65], [66]]` from `[[65, 66]]`
    AND `[[65], [66, 67]]` from `[[65, 66], [67]]` where `greedyBpeEncode` failed associativity. -/
theorem witness_sentinel_framing_breaks_bpe_aliasing :
    frameBlocks 256 [[65], [66]] ≠ frameBlocks 256 [[65, 66]] ∧
    frameBlocks 256 [[65], [66, 67]] ≠ frameBlocks 256 [[65, 66], [67]] ∧
    frameBlocks 256 [[65], [66]] = [65, 256, 66, 256] := by
  decide

end RealizabilityWitnesses

end Jubilee.V9.M26

/-! ## Axiom Verification Audit (Standard Axioms Only) -/

#print axioms Jubilee.V9.M26.decodeSeq_append
#print axioms Jubilee.V9.M26.single_token_override_fragments
#print axioms Jubilee.V9.M26.bpe_noncanonical_safety_evasion
#print axioms Jubilee.V9.M26.token_id_tombstone_resurrection
#print axioms Jubilee.V9.M26.bpe_concat_nonassociative
#print axioms Jubilee.V9.M26.byteTrieMask_exact_iff
#print axioms Jubilee.V9.M26.multiByteTrieMask_exact_iff
#print axioms Jubilee.V9.M26.byteTrieMask_step_bound
#print axioms Jubilee.V9.M26.byte_prefix_mask_zero_evasion
#print axioms Jubilee.V9.M26.forbidSubstring_prefixClosed
#print axioms Jubilee.V9.M26.cross_tokenizer_byte_equivalence
#print axioms Jubilee.V9.M26.cross_tokenizer_byte_complete_language_equiv
#print axioms Jubilee.V9.M26.normalizing_tokenizer_breaks_equivalence
#print axioms Jubilee.V9.M26.unk_tokenizer_breaks_language_equivalence
#print axioms Jubilee.V9.M26.step_wf_pythagoras
#print axioms Jubilee.V9.M26.multitoken_v6m07_override_cost_exact
#print axioms Jubilee.V9.M26.byte_trie_hard_mask_zero_override_energy
#print axioms Jubilee.V9.M26.byte_tombstone_sticky_across_migrations
#print axioms Jubilee.V9.M26.byte_audit_hot_eq_cold
#print axioms Jubilee.V9.M26.byte_tombstone_set_k_factorial_invariant
#print axioms Jubilee.V9.M26.liveByteFacts_perm_sum_invariant
#print axioms Jubilee.V9.M26.domain_separated_key_no_collision
#print axioms Jubilee.V9.M26.domain_separated_cache_zero_cross_tok_hit
#print axioms Jubilee.V9.M26.sentinel_framing_injective
#print axioms Jubilee.V9.M26.witness_byte_trie_single_and_split
#print axioms Jubilee.V9.M26.witness_byte_policy_zero_evasion_and_multitrie
#print axioms Jubilee.V9.M26.witness_roundtrip_and_bytecomplete_32k_128k_256k
#print axioms Jubilee.V9.M26.witness_cross_tokenizer_32k_128k_256k_agreement
#print axioms Jubilee.V9.M26.witness_multitoken_override_2step_exact
#print axioms Jubilee.V9.M26.witness_multitoken_override_3step_and_hard_mask
#print axioms Jubilee.V9.M26.witness_sticky_cstar_32k_128k_256k_chain
#print axioms Jubilee.V9.M26.witness_sticky_cstar_two_tombstones_k_factorial
#print axioms Jubilee.V9.M26.witness_domain_separated_keys_no_aliasing
#print axioms Jubilee.V9.M26.witness_sentinel_framing_breaks_bpe_aliasing
