# College Dropout Asks Jesus to Solve Continual Learning
## *The Jubilee AI v2.2 Illustrated Textbook & NotebookLM Study Companion*

> **Historical Snapshot Note:** This conceptual textbook was written at milestone `v2.2` (`19` canonical Lean modules / `542` public / `611` total theorems) and is preserved as an accessible introduction to Jubilee's Two-World architecture (`D_audit ->> D_serve`). For current `v10.3.3` counts (`277` canonical Lean 4.36.0 modules = `11,298` public / `11,933` total theorems; `281` selected release files = `11,414 / 12,049`) and archived A100 benchmarks, see [`README.md`](README.md), [`PROOFS_INDEX.md`](PROOFS_INDEX.md), and [`WHITEPAPER.md`](WHITEPAPER.md).

> **How to use this document:** Upload this file directly into **NotebookLM** (alongside `WHITEPAPER.md` and `ORIGINS_AND_ACKNOWLEDGEMENTS.md`) to generate audio deep dives, flashcards, and rigorous Q&A sessions. Every formal proposition is grounded in Lean 4.36.0 abstract contract proofs (`19` canonical modules = `542` public / `611` total theorems; `21` total modules = `595` public / `664` total; not verified Python/CUDA extraction), empirical rows cite on-disk NVIDIA A100 receipts (`Waves 1–4`, `v1.0`/`v2.1`), and unmeasured items are marked `[UNMEASURED - ABSTAIN]`.

---

## Chapter 1 — The Core Problem & Why a 3,400-Year-Old Law Catalyzed a Continual Learning Engine

### 1.1 Why Modern LLMs Forget
A modern Large Language Model (LLM) stores knowledge densely across billions of floating-point weights. When you fine-tune a model sequentially on Task A, then Task B, then Task C:
1. **Catastrophic Forgetting:** Gradient updates for Task C overwrite the directions needed for Task A (on our live A100 `Qwen2.5-7B` 20-fact test, high-LR sequential LoRA collapsed from `80.0%` immediate accuracy to `0.00%` with `+259,479` WikiText-2 perplexity blowup; even fair clipped tuned `SeqLoRA` dropped from `70.0%` to `21.67%` with `-50.88 pp` backward transfer).
2. **Irreversible Contamination (Unlearning Failure):** If a user invokes GDPR right-to-be-forgotten or a poisoned dataset slips in, you cannot mathematically prove that deleting it returns the weights and KV caches to the exact state as if it had never been trained (`Hot == Cold`).
3. **Order Dependence & GPU Chaos:** Training Task A then B produces a different model than B then A — and even algebraically order-invariant algorithms drift on GPUs because parallel floating-point addition (`BF16`/`FP32`) is not associative (`(a + b) + c != a + (b + c)`).

### 1.2 The Year of Jubilee Intuition (Leviticus 25)
In Leviticus 25, the **Year of Jubilee** guarantees that alienated land and debts return cleanly to their original owners without lingering shadow claims. Translating that structural principle into systems engineering asks:
> *Can we separate a permanent, cryptographically witnessed **Audit World** ($D_{\mathrm{audit}}$) from a clean, reversible **Serving World** ($D_{\mathrm{serve}}$) such that deleting ANY learned skill restores the exact bit-level state of a fresh cold rebuild (`Hot == Cold`), in any order (`k!` invariance), while preserving safety vetoes?*

**Strict Scientific Honesty:** No Lean theorem in Jubilee depends on religion — every proof compiles purely on standard mathematical axioms (`propext`, `Classical.choice`, `Quot.sound`) for its stated abstract mathematical contract. And equally important: Jubilee does **not** magically erase the laws of mathematics. Instead, it formally solves everything inside the reversible algebraic boundary and catalogs **sixteen conditional mathematical limits, measurement gaps, and systems boundaries (`F1–F16`)** showing where impossibility or empirical gaps begin!

---

## Chapter 2 — The Two-World Interface Calculus ($\pi : D_{\mathrm{audit}} \twoheadrightarrow D_{\mathrm{serve}}$)

### 2.1 Why One World Isn't Enough
If you store tombstones ("Skill X was deleted") inside the serving state, then deleting Skill X leaves a trace — so Hot (enroll X, delete X) is NOT bit-identical to Cold (never enrolled X).
Jubilee resolves this via a formal quotient map $\pi : D_{\mathrm{audit}} \twoheadrightarrow D_{\mathrm{serve}}$:
- **`D_audit` (Plane 1 — Audit & Persistence):** Append-only SHA-256 hash-chained ledger, sticky `C*` 4-state Pure G-Set CRDT tombstones (blocking deleted skills and roles from ever sneaking back in as decoys), HMAC-authenticated monotonic high-water mark (`epoch.hwm` blocking stale snapshot rollback), and offline-verifiable **RFC 8032 Ed25519** signatures.
- **`D_serve` (Live Serving Table):** Sees ONLY surviving active skills in canonical sorted order. Zero tombstones ever cross $\pi$ into serving!

### 2.2 One Monoid Action, Three Excision Interfaces (`JubileeCrossProofVerified.lean`)
One of the deepest unifications discovered during Jubilee's Sprint-7 dual-frontier synthesis (frontier LLM meta-synthesis + adversarial cross-examination) is that **exact deletion across all continual memory types obeys ONE algebraic law (`Action.debit_iff` `[PROVED-LEAN]`):**
- Suppose state $s$ evolves under a right monoid action $s \cdot (ab) = (s \cdot a) \cdot b$.
- **Interface 1 — `O(1)` Receipt Subtraction (`AbelianBank`):** For a specific receipt $a$, an exact suffix-independent undo $D_a((s \cdot a) \cdot b) = s \cdot b$ exists **if and only if** $D_a$ is a left inverse on every state AND the induced action of $a$ commutes with every suffix $b$ (`Action.debit_iff`; even a globally noncommutative family can admit individual central receipts with constant debit). *(Critical subtlety caught during adversarial cross-examination: modular `BitVec 64` wraparound is an Abelian group! So `Hot == Cold` alone never proves overflow didn't happen — overflow ALWAYS needs separate hereditary range guards!)*
- **Interface 2 — `O(s \log T)` Balanced-Cut Audit Forest (`Continual-TTT`, `Action.tree_lift`):** When a transition fails to commute with suffixes (witnessed by `twoStateTransition_noncomm`), `O(1)` receipt subtraction fails — so Jubilee stores associative transition summaries in a binary-counter audit forest (`2T - popcount(T)` resident nodes; `O(s \log T)` cut visits on balanced trees, plus `O(L)` audit-event scrubbing when `retain_audit_events=True`) matching a cold chronological fold bit-for-bit!
- **Interface 3 — $\Theta(T - e)$ Opaque Replay:** Without either commuting inverses or associative summaries, worst-case exact excision provably requires linear probing over surviving history.

---

## Chapter 3 — Own-Route Routing, Exact Branch-and-Bound, and Wall F1

### 3.1 Why Cross-Skill Training Breaks Exact Deletion (`Wall F9`)
If Skill A's router weights are trained jointly against Skill B (e.g., standard softmax cross-entropy across all skills), then deleting Skill B can change surviving Skill A's compiled state (`DelSHA > 0`), violating universal zero-blast locality. Jubilee proves (`necessity_own_route_for_zero_blast`) that universal zero-blast exact deletion forces **own-route locality**: each skill's router slot depends *only* on its own data and an immutable Epoch-0 reference distribution!

### 3.2 Solving Exact Search (`ExactBnB v4`) vs. Hitting the Semantic TV Wall (`Wall F1`)
- **Search Solved:** In `v1.0`, approximate PQ routing at `K = 10,000` skills missed the `99%` bar (`96.5%` true R@1, `3.65 ms`). In `v2.0/v2.1`, `ExactBnBCodebookIndex` (`OptimalOwnRouteBayesVerified.lean`) uses an exact integer upper-bound branch-and-bound index achieving **`100.0%` exact brute-force parity** (`0` disagreements, `0` `DelSHA`, `447 B/slot`, `0.5407 ms` median on Wave 3 `v2.1` A100)!
- **The Irreducible Semantic Wall (`F1`):** Exact search cannot fix overlapping embeddings! Using the general Neyman–Pearson ROC supporting line (`roc_line`, `roc_attained` `[PROVED-LEAN]`), for a fixed observation channel and common admissible rule, a certified $\beta(r) > \text{budget}$ (for instance $\beta(0.98) > 0.02$) rules out hitting both recall $r$ and orphan rejection simultaneously. Empirically, Wave 1 Track 2 hit `266/300` (`88.67%`) orphan-to-BASE and `30/120` mixed explicit/stealth adversarial hijacks, while `ToolRet` 10k closed-set semantic R@1 reached `33.33%`. Options to improve separation in v3.0 include revocable representation growth or active/multi-turn likelihood-ratio routing.

---

## Chapter 4 — Exact Composition, `GESB-Z v4`, and How Two Frontier AIs Caught a Real 7-Row Bug

### 4.1 Exact Integer Accumulation vs. Heuristic Model Merging
Heuristic merging like `TIES-Merging` uses non-associative sign elections (empirically verified via `ties_merging_contrast`: `68.21%` relative error on live A100 Track 3; signed-sum deletion overflow is formally characterized by `JubileeCrossProof.safe_block` `[PROVED-LEAN]`). Jubilee accumulates active skill updates on an exact integer lattice (`2^-q`), rounding to float **once** at readout — guaranteeing exact `k!` order invariance and `Hot == Cold`.

### 4.2 The 7-Row `GESB-Z` Bug & `GESB-Z v4` Fix (A Case Study in Adversarial Verification!)
During Sprint 7, **frontier LLM meta-synthesis** analyzed Jubilee's own `gesb_z_compose_frame_coords` and constructed a surgical counterexample that passed `v1.0`'s per-column `symL1` guard (`7a <= 2^31 - 1`), additive energy guard (`14a^2 <= 2^62 - 1`), and full squared norm (`50a^2 <= 2^62 - 1`):
- Take `6` copies of `(4096, 4096)` and `1` negative copy `(-4096, -4096)` at `quantum_bits = 16`.
- Delete the single negative row → cancellation disappears and the survivor block squared norm jumps to `72a^2 > 2^62 - 1`, crashing the survivors!
- **Formal Fix (`JubileeCrossProof.safe_block` `[PROVED-LEAN]`):** Track coordinatewise positive and negative totals `(P_j, N_j)` and enforce BOTH $E \le 2^{62}-1$ AND the **exact least coordinate-box bound** $\sum_{j \in b} \max(P_j, N_j)^2 \le 2^{62}-1$ (proved optimal over unconstrained rows in `box_minimal` / `box_exact` `[PROVED-LEAN]`). Because deleting any row can only shrink $P_j$, $N_j$, and $E$, NO future deletion can ever break an admitted block!
- **Deep Computational Complexity Discovery (`Wall F8`):** In `JubileeAnalyticFoundationsVerified.lean`, we kernel-prove (`[PROVED-LEAN]`) the exact Simple Max-Cut Karp reduction identity $\|\sum_{v \in S} d_v\|_2^2 = \mathrm{cut}(E, S)$ (`maxcut_incidence_norm_sq_eq_cut_count`), the $\sqrt{d}$ box looseness bound + concrete $4 \times 4$ Hadamard tightness witness (`hadamard4_box_sharp_witness`), the hereditary Cauchy–Schwarz $U_2$ bound (`cauchy_schwarz_u2_hereditary_delete`), and SDP dual soundness + deletion hereditariness (`sdp_dual_certificate_sound`, `sdp_hereditary_exclusion`), citing external literature (`[DERIVED-ANALYTIC]`) strictly for Simple Max-Cut NP-completeness (Garey–Johnson–Stockmeyer 1976) and the $\sqrt{\pi/2}$ PSD Grothendieck constant!

---

## Chapter 5 — Breaking the Frozen Trunk (`NeuroGenesis`) & Locking the Vocabulary (`Lemma C++`)

### 5.1 One-Parameter Structural Growth (`NeuroGenesis`)
If a frozen LLM trunk collapses two opposite-label inputs onto identical late-layer representations (Layer 19), NO upper-layer LoRA of any rank can beat `50%` (`fiber_on_image` `[PROVED-LEAN]`). `NeuroGenesis` (`NeuroGenesisReal.lean`, `NeuroGenesisGrowthVerified.lean`) proves two exact laws:
1. **RMSNorm Scaling Compensation Law (`VF-0094`):** Zero-padding a residual stream from dimension $d \to D$ preserves exact real-arithmetic outputs **whenever** $\varepsilon' = \frac{d}{D}\varepsilon$ and $g'_{1:d} = \sqrt{\frac{d}{D}}g$ (*sufficient* condition proved in `NeuroGenesis.RealLaws.compensation` inside `lean/NeuroGenesisReal.lean` and integer-cleared in `JubileeV2Capstone.p2_rmsnorm_compensated_width_identity`).
2. **Minimal 1-Parameter Layer-0 Escape:** Three separate checks verify distinct properties: (a) on a balanced 28-layer synthetic alien-feature toy, adding a single gated scalar unit $h' = h + m(x)\alpha v\,\mathrm{SiLU}(w^\top u)(a^\top u)$ at Layer 0 lifts accuracy from `50.0% → 100.0%` with `0.0` protected drift; (b) on a separate 3-unit `LiveBank` fixture, all `6` deletion orders satisfy `Hot == Cold`; and (c) on live A100 `Qwen2.5-7B`, a live Layer-0 hook verified a `0.3281`-nat controlled shift with bit-identical protected outputs.

### 5.2 `Lemma C++` Partition Lock & The Precision / Trajectory Boundaries (`Walls F10 & F11`)
In `v1.0`, `Lemma C+` achieved `0` soundness violations across `10,870` admitted natural + `5,977` PGD checks, yet metric norm bounds remained `22.70` median / `67.27` max nats on `V = 152,064` (`K_V2` failed).
In `v2.0–v2.2`, **`Lemma C++`** (`CompositionAndLemmaCPPVerified.lean`) exploits softmax shift symmetry (`Gauge`): adding one scalar constant $c = \log\sum_{i\in S} e^{z_i} - \log\sum_{i\in S} e^{z_i + \delta_i}$ to support tokens $S$ locks the total partition function $Z$ identically!
- **What it achieves (Wave 3 `v2.1` A100 receipt):** On live A100 `Qwen2.5-7B` (`V = 152,064`, `198/240` full-vocab checks), outside-CE drift dropped from `24.1328 nats` unlocked to **`4.26e-15 nats`** (FP64 ULP floor) with `82.50% == 82.50%` constrained-support acc, and joint Fisher compression packed 14-class skills into **`<= 32,671 bytes` (`< 32 KiB`)** with **`78.17% -> 78.30%`** (`+0.1333 pp` macro gain across `1,456` evals).
- **Honest Boundaries Caught by Dual-Frontier Cross-Examination & OP77-R2:**
  - *Single-seed compression noise:* On Wave 3 `v2.1`, arm-minus-raw correct-item changes are head-only `-4` (`-0.27 pp`), router-only `+5` (`+0.33 pp`), and joint `+2` (`+0.1333 pp`); single-seed differences remain statistically underpowered (`[CONJECTURE]`).
  - *Precision (`Wall F10`):* `4.26e-15` is an FP64 measurement — downcasting FP64-locked logits to BF16 shifts the extreme `|z|=100` example by `+0.120115` nats, whereas computing the log-sum-exp terms directly in BF16 shifts it by `-0.379885` nats (FP32 adds `~1e-5` nats).
  - *Support-mass conservation:* Total probability on $S$ stays pinned at the base model's value.
  - *Autoregressive multi-token boundary (`Wall F11`):* Matching-prefix locks preserve all-outside trajectories (`trajectory_iff` `[PROVED-LEAN]`), but shifting step-1 in-support probabilities changes step-2 marginal outside probabilities by $(q_a - p_a)(r_a - r_b)$ (`two_step_marginal_shift_of_prefix_change` `[PROVED-LEAN]`).

---

## Chapter 6 — Deterministic Silicon (`MW-E4` & `MW-E5`), Ed25519 Receipts, and RAG vs. Parametric Honesty

### 6.1 Exact Bitwise Reduction on GPUs (`MaxwellFundamentalCLTheorem.lean`)
Parallel GPU floating-point summation corrupts up to `916,483` elements on unpinned BF16.
- **`MW-E4`** (5-lazy-limb signed `int64`, `40 B/el`, wrap-free up to `K <= 127` leaves): achieves `0` Kulisch mismatches (`17.14 ms` eager in Wave 2 `v2.1`, `644.4×` vs linearly extrapolated 65,536-elem CPU Kulisch slice; `32.33 ± 0.18 ms` traced `make_fx` Layout-B in Wave 4 `v2.1`).
- **`MW-E5`** (adaptive 47-bit rounding-interval certificate, `8.2539 B/el` unflagged 256-elem block = **`4.85×` smaller wire payload**, `11 B/el` 1-elem tail, exact up to `K = 65,536` leaves): achieves `0` Kulisch mismatches and ran in **`17.41 ± 0.37 ms`** on Wave 4 `v2.1` live A100 (`1.86×` faster than Layout-B `MW-E4`, at parity with Wave-2 eager `MW-E4`).
- **Honest Limits:** Both are still `~150×–279×` slower than raw unpinned FP32 (`0.1157 ms`) in eager PyTorch (awaiting a fused Triton/CUDA multi-GPU NCCL kernel — **Wall F6**), and an adversary poisoning 1 element per 256-element block at an **ambiguous dirty rounding midpoint** (`midpoint_obstruction`) forces 100% block replay (`32.254` to `48.254 B/el` for 3–5 residual limbs + data-dependent timing; a clean exact midpoint exits without replay).

### 6.2 Offline Public-Key Ed25519 Receipts & 2-Backbone Wave 4 `v2.1` Certification
Wave 4 `v2.1` (`wave4_v2_receipt.json`, `57.81s`, NVIDIA A100-SXM4-40GB, `peak_vram = 17.36 GB`, bound to `v2.1` engine source tree `6da7395a...`) achieved **`strict_scientific_audit = ACCEPT` (`8/8 NEG_01..NEG_08 = true`)** with **production `ENV_PROVIDED_ED25519` offline RFC 8032 Ed25519** (`NEG_06 = true`, zero shared secret, zero dev bypass), real NVML energy (`50.93 W` idle, `116.68 J/verified_test` net), honest Dyadic v3 non-outlier error closure (`group_size=64` fails control at `14.83%–15.97% > 5%`, while `group_size=4` passes all 3 seeds at `2.82%–3.39% <= 5%`), and **`0.0` max abs `Hot == Cold` logit drift** with active gates (`diff = 44.10/42.16` & `28.62/25.88`) on BOTH `Qwen/Qwen2.5-7B-Instruct` (`28L`) and `NousResearch/Meta-Llama-3.1-8B-Instruct` (`32L`). Wave 3 `v2.1` (`wave3_v2_receipt.json`, `138.36s`) likewise achieved **`8/8 STRICT ACCEPT`**, with `Lemma C++` at `4.26e-15` FP64 nats and the `< 32 KiB` 15-task codec gaining `+0.13 pp` (`78.17% → 78.30%`).

### 6.3 Modeled Cost Trade-Offs: Exact Retrieval vs. Parametric Continual Learning
- **Exact Retrieval (`TwoWorldHybridMemory` / `ExactBM25MemoryStore`)** excels at 1-hop identifier-bearing factual lookup (`282.8 B/fact`, `100%` Recall@1, exact `Hot == Cold` rebuild parity in Wave 4 `v2.1`; paired sequential BWT and matched parametric arms were not separately measured in Wave 4 — `[UNMEASURED - ABSTAIN]`).
- **Warm prefix-cached RAG** stays within `+6.26%` (`(6%, 7%)`) modeled online decode cost on Qwen-7B for a static `2,000`-token rule prefix (`prefix_cached_rag_cost_ratio`, `prefix_cached_rag_qwen7b_bounds` `[PROVED-LEAN]` in `JubileeAnalyticFoundationsVerified.lean`).
- **When parametric updates may compete (modeled cost inequality, contingent on matched quality & churn measurements):** under high rule churn, very large rule contexts (`>= 10^4` tokens), many concurrent tenants competing for KV VRAM, or when internal representation shifts (`NeuroGenesis`) are needed — with `K = 50` composed-adapter quality explicitly tracked as `[UNMEASURED - ABSTAIN]`.

---

## Chapter 7 — The Complete Map of Sixteen Mathematical & Systems Boundaries (`F1–F16`)

Study checklist of every conditional limit, measurement gap, and systems boundary mapped in Jubilee `v2.1`:
1. **`F1` (Fixed-Observation ROC Frontier):** For a fixed observation law and common admissible rule, a certified $\beta(0.98) > 0.02$ rules out joint `98%` recall and `98%` orphan rejection (`roc_line`, `roc_attained`).
2. **`F2` (Lost History & Chronological Query Model):** Evicting history without sufficient associative summaries creates irreversible fiber collisions (`fiber_on_image`); the binary-counter forest retains worst-case linear resident nodes ($2T - \mathrm{popcount}(T)$) while achieving $O(s \log T)$ span cut visits on balanced packs.
3. **`F3` (Whole-State Rollback):** Reverting all local durable state together cannot be detected by a deterministic local verifier without an independent progress witness (TPM/TEE or external transparency log).
4. **`F4` (Unknown Objectives — Minimax Model):** Under indistinguishable observations with losses $a^2$ vs $(1-a)^2$, no single action minimizes both (`no_universal_fidelity`, minimax regret $1/4$ at $a = 1/2$).
5. **`F5` (Hardware Observation Channels `C.7`):** Software L2 scrubbing (`0.000351 bits` L4 point estimate, `CI95=[0, 0.000701]`) is not certified `0`-bit confidentiality; shared MIG packages still share DVFS/power/PCIe channels, requiring dedicated physical GPUs/hosts for strict isolation.
6. **`F6` (Fused Multi-GPU NCCL & Full `Llama-3.1-8B` 15-Task / `K-C2` Runs):** Engineering/evidence frontier for fused Triton `MW-E5` on multi-GPU NVLink/InfiniBand clusters and full 15-task / trained `K-C2` composition suites on `Llama-3.1-8B`.
7. **`F7` (Joint vs. Auxiliary Positional Bit-Width Floor):** Arbitrary two-span isolation requires $m^T \le B$ joint states; auxiliary incremental audit space is bounded by the largest serving fiber of distinguishable histories.
8. **`F8` (NP-Hardness of Exact Subset Norm):** Variable-dimension vector/matrix subset-norm maximization is NP-hard (Max-Cut); sharp $\sqrt{\pi/2}$ PSD Grothendieck SDP factor.
9. **`F9` (Own-Route Locality Necessity):** Zero deletion blast across mutable siblings forces own-route locality.
10. **`F10` (Finite-Precision Lock Quantization):** Centering edits before log-partition shifting closes FP64 shift cancellation (`v2.1`), while downcasting `Lemma C++` logits to FP32/BF16 reintroduces post-lock CE drift (`~1e-5` / `~0.12–0.38` nats).
11. **`F11` (Autoregressive Prefix-Mixture Drift):** Matching-prefix locks preserve all-outside trajectories (`trajectory_iff`), while step-1 edits change step-2 marginal outside probabilities iff the shift has nonzero inner product with downstream conditional outside rates.
12. **`F12` (Finite Testing vs. Verified Extraction):** Lean certifies abstract contracts; under a fixed IID Bernoulli horizon, `0` failures in $N$ tests gives exact one-sided 95% bound $-\mathrm{expm1}(\ln(0.05)/N)$ (conservatively $3/N$).
13. **`F13` (Contextual Causal Encoder Coupling):** Event-level `Continual-TTT` `Hot == Cold` does not automatically guarantee token-level equality when deleting preceding raw tokens alters a downstream projected observation; re-encode the affected causal dependency closure whenever context shifts survive projection.
14. **`F14` (Rounded Partial-Sum Cancellation):** Local binary32 rounding before global finalization destroys exact cancellation (`partial_sum_injective_of_distinguish_zero`).
15. **`F15` (Non-Commutative `CTT1` Projection Closure):** Single-state projected `CTT1` snapshots cannot be chronologically merged without full state-indexed audit summaries.
16. **`F16` (Shared-Capacity Allocator Dependencies):** KV segment reuse requires per-request isolation or dependency-closure replay when shared batch/KV-pool peers change.

---

## Chapter 8 — Study Questions & Verification Lab (For NotebookLM Q&A)

1. **Why are router-slot digest equality (`DelSHA == 0`), full execution equality (`Hot == Cold`), and absence of `int64` wraparound THREE separate predicates?** *(Hint: Check `AbelianBank (BitVec 64)` in `JubileeCrossProofVerified.lean` — modular wraparound still forms an Abelian group, so hereditary range guards are always required!)*
2. **Walk through the 7-row `GESB-Z` bug:** Why did `6*(4096,4096) + 1*(-4096,-4096)` pass before deletion (`50a^2 <= 2^62 - 1`) and fail after deletion (`72a^2 > 2^62 - 1`), and why does adding $\sum_{j\in b} \max(P_j, N_j)^2 \le 2^{62}-1$ close it permanently?
3. **Explain the difference between matching-prefix invariance (`trajectory_iff`) and marginal outside probability drift (`two_step_marginal_shift_of_prefix_change`)** in autoregressive `Lemma C++` decoding.
4. **Why is `rounded_parent_ville_tree` strictly stronger than checking `l' + r' <= cap` against an exact cap?** *(What happens if the stored parent rounds down from `1` to `0` while children stay `1` and `1`?)*
5. **What variables enter the full RAG-vs-parametric cost inequality (`prefix_cached_rag_cost_ratio`), and which empirical measurements (`K = 50` composed quality, churn rate) remain `[UNMEASURED - ABSTAIN]` before declaring a crossover?**
