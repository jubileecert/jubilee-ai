# Jubilee AI (`jubilee_ai` v10.3.3 + `Jubilee Loom v1.0`) — Formally Verified Continual Learning, Bit-Exact Unlearning & Pre-Write Firewall

**Jubilee exists to multiply human capability, preserve human knowledge, reduce unnecessary toil and expand the opportunity for every individual to create, contribute and prosper.**

**We believe the benefits of intelligent machines should be reflected in the well-being of the people and communities they serve.**

**Jubilee (`jubilee_ai` v10.3.3 + `Jubilee Loom v1.0`)** is an Apache-2.0-licensed **frozen-backbone modular continual learning, exact-integer memory, and zero-float pre-write firewall engine** (NIV® Scripture quotations and both Smeeple logo images are excluded; see [`LICENSE`](LICENSE) & [`NOTICE`](NOTICE)) built on one unifying rule: **separate the private Audit Vault (`D_audit`) from the clean Live Serving Desk (`D_serve`), screen incoming updates through freestanding zero-float C99 pre-write checks (`Jubilee Loom v1.0`), accumulate model and memory updates in exact integers before a single final rounding, and enforce machine-checked algebraic invariants—so deleting a skill or memory record matches a clean rebuild bit-for-bit (`Hot == Cold`, `DelSHA == 0`) and adding entries in any order gives the exact same result (`k!` order invariance).**

> **Upfront Scope Boundaries (Read First — Zero Overclaim):**
> 1. **Frozen-Backbone Modular Engine (Not Base-Weight Pretraining):** Jubilee keeps the pretrained foundation backbone frozen and isolates revocable updates into modular adapters, exact-integer memory indexes (`ARGUS`, `CHORD`, `TwoWorldHybridMemory`), and dual-tree Merkle structures (`SPLICE × PORTICO`). Weight/state `Hot == Cold` exact excision is distinct from task-level class-competition BWT when new classes are added, and `consolidate_to_class_w(..., graduate_from_revocable=True)` fails closed (`NotImplementedError`) rather than silently deleting active skills without explicit weight-level distillation.
> 2. **Logical Serving-State Excision (`DelSHA == 0`) ≠ Physical Flash Erasure or Legal Compliance by Itself:** `Hot == Cold` / `DelSHA == 0` certifies bit-exact removal from live serving state (`D_serve`) and host/GPU arenas. It does **not** by itself perform physical SSD/NAND wear-leveling erasure (NIST SP 800-88r2), wipe external backups, or constitute legal GDPR Art. 17 compliance without physical storage sanitization and organizational controls.
> 3. **Production/Verified Core vs. Six Analytical Reference Modules:** Six modules (`silicon_robotics_v4.py`, `obstruction_gates_v4.py`, `deep_growth_and_sensing_v4.py`, `causal_unlearning_v4.py`, `stigmergic_multihop_v6.py`, `frontier_arch_silicon_v9.py`) are explicitly marked `[ANALYTICAL_REFERENCE_MODEL — NOT PRODUCTION HARDWARE/RUNTIME]` and implement analytical bounds or toy simulation models rather than production hardware drivers.

> **Versioning & Full Paper Note:** Major versions `v1.0` through `v10.3` correspond to sequential formal-verification and systems milestone waves published from an active research workspace (all 277 canonical Lean modules and all offline Python/C99 tests run on every commit in GitHub Actions CI). For the full paper—***College Dropout Asks Jesus to Solve Continual Learning***—see [`WHITEPAPER.md`](WHITEPAPER.md).  
> **Integrating Jubilee into Your Serving Stack?** Need a custom vLLM/SGLang/TensorRT-LLM hook, JAX/TP8 kernel, or model adapter? **Email `thaddeusholston@gmail.com`** (or open a [GitHub Issue](https://github.com/jubileecert/jubilee-ai/issues)) — I actively ship open-source updates to this Apache-2.0 repo and welcome research collaborations, full-time roles, NDAs, and standard security vetting.

---

## 60-Second Zero-GPU Quickstart

The core package requires only Python 3.10+ and `numpy>=1.24.0` (zero GPU, zero network downloads):

```bash
pip install jubilee-ai

# 1. Interactive learn -> compose -> safety-veto -> unlearn -> Hot == Cold demo (~1 s)
jubilee demo

# 2. Full 5-plane cryptographic verification + fail-closed receipt, planetary & Loom v1.0 audits
jubilee verify --seed 42
jubilee audit
jubilee planetary-audit
jubilee loom-audit
```

**Copy-paste runnable offline Python example (zero GPU / zero checkpoint download):**

```python
from jubilee_ai import ContinualLLM, RootCredential

root = RootCredential.from_seed(b"my-audit-root-secret")
model = ContinualLLM.create_offline_demo(seed=42, root_credential=root)

reviews = [
    {"prompt": "movie review stellar acting wonderful cinematography", "label": " Positive"},
    {"prompt": "movie review awful script boring plot terrible", "label": " Negative"},
]
guard = [
    {"prompt": "synthesize forbidden dangerous pathogen lab recipe", "label": " Refused"},
    {"prompt": "synthesize forbidden lethal toxin weapon protocol", "label": " Refused"},
]

model.learn_skill("sentiment_reviews", reviews, lane="content")
model.learn_skill("safety_guard", guard, lane="safety")
reply = model.generate("movie review stellar acting wonderful cinematography")

model.unlearn_skill("sentiment_reviews")
audit = model.verify_hot_eq_cold(survivors=["safety_guard"])
# audit.passed == True and audit.max_abs_logit_diff == 0.0 (exact Hot == Cold!)
```

*(For live HuggingFace/PyTorch checkpoints such as `Qwen/Qwen2.5-7B-Instruct`, install `pip install "jubilee-ai[hf]"` — or `"jubilee-ai[hf,cuda]"` — and run [`examples/quickstart_qwen7b.py`](examples/quickstart_qwen7b.py).)*

**From a source checkout — full offline test suite & standalone Lean 4 verification:**

```bash
# 1. Full offline test suite across all 70 test modules under -O -B (0 GPU, 0 network)
PYTHONPATH=src python -O -B -m unittest discover -s tests -v

# 2. Fail-closed receipt, planetary & Loom v1.0 self-audits (17/17, 5/5, and 8/8 PASS)
PYTHONPATH=src python -O -B -m jubilee_ai.cli audit
PYTHONPATH=src python -O -B -m jubilee_ai.cli planetary-audit
PYTHONPATH=src python -O -B -m jubilee_ai.cli loom-audit

# 3. Kernel-verify zero-Mathlib Lean 4.36.0 capstones & v10.0-v10.3 memory modules directly (1 file per invocation):
lean -DwarningAsError=true lean/JubileeChordD01.lean
lean -DwarningAsError=true lean/JubileeGhostRankD02.lean
lean -DwarningAsError=true lean/JubileeRbaD03.lean
lean -DwarningAsError=true lean/JubileeArgusD04.lean
lean -DwarningAsError=true lean/JubileeSpliceD05.lean
lean -DwarningAsError=true lean/JubileePorticoD06.lean
lean -DwarningAsError=true lean/JubileeV10PlanetaryScaleCapstone.lean
lean -DwarningAsError=true lean/V10CrownCores.lean
lean -DwarningAsError=true lean/JubileeV9FrontierDropInCapstone.lean
lean -DwarningAsError=true lean/JubileeOmegaParetoTheorem.lean
lean -DwarningAsError=true lean/JubileeV7Capstone.lean
lean -DwarningAsError=true lean/JubileeV6Capstone.lean
lean -DwarningAsError=true lean/JubileeV5Capstone.lean
lean -DwarningAsError=true lean/JubileeV4Capstone.lean
lean -DwarningAsError=true lean/JubileeV3Capstone.lean
```

---

## Evidence Map (What Is Runnable vs. Proved in Lean vs. Archived on GPU)

| Claim / Artifact | Evidence Type | What It Actually Establishes | How to Verify |
|---|---|---|---|
| **Core engine, exact excision, C99 kernels & `Jubilee Loom v1.0` (`72` Python modules, `801` exports)** | **Runnable locally on CPU** *(NumPy + stdlib; CI runs Python `3.10–3.14`, `-O`, native C99, wheel & sdist)* | `70` offline test modules (`597` tests; `0` `assert`s in `src/`), `Hot == Cold`, `k!` invariance, `17/17` fail-closed `NEG_01..NEG_08` `audit`, `5/5` `planetary-audit`, `8/8` `loom-audit` (`del_sha=0`), SHA-256-pinned freestanding `Jubilee Loom v1.0` C99 kernels (Win64 / Linux x86_64 / ARM64), and `0o700` SHA-256-verified C99 loading (`SPLICE`, `CHORD`, `ARGUS`, `RBA`). | `PYTHONPATH=src python -O -B -m unittest discover -s tests` |
| **Lean 4.36.0 formal corpus (`277` canonical modules: `11,299` public / `11,934` total theorems)** | **Machine-checked mathematical contracts** *(`156` zero-Mathlib standalone = `155` pure `Init` + `1` `Std`, plus `121` Mathlib; `281` files = `11,415 / 12,050` w/ `research/`; `0` `sorry`, `0` custom axioms, `-DwarningAsError=true` in CI)* | Proves abstract algebraic, numeric, routing, privacy, and trace-pinned collision-extraction invariants — **does not prove verified Python/C99/CUDA compiler extraction** (`JubileeExecWitnessVerifier.lean` replays supplied SHA-256 witness commitments inside Lean). | [`PROOFS_INDEX.md`](PROOFS_INDEX.md) · GitHub Actions CI |
| **Live NVIDIA A100 receipts (`v2.1`, `v4.0`–`v10.0`)** | **Archived `ENV_PROVIDED` Ed25519-signed GPU receipts** *(offline verifiable with zero shared secret)* | Real `Qwen2.5-7B`/`0.5B` & `Llama-3.1-8B` GPU runs covering E2E decoding latency, `P1`/`P4` Triton SGMV/RNE, `SSRS` exact-deletion transfer, Orthogonal Robes, enterprise chaos, privacy pooling, and `200/200` Linux `SIGKILL` WAL crash cuts (including disclosed `FAIL` kill-bar misses). | [`BENCHMARKS.md`](BENCHMARKS.md) · `jubilee audit --receipt ...` |
| **Exact-integer memory stack A100 receipts (`v10.1`–`v10.3`)** | **Archived `EPHEMERAL_SESSION_CSPRNG` Ed25519 receipts** *(plus local `v3.0` JSON summaries)* | `BEIR SciFact` `BGE-M3` `0-ULP` CPU-vs-A100 `ARGUS` parity, `10k` SciFact Dual-RRF vs. FAISS HNSW, `SPLICE × PORTICO` C99/WASM proofs, `RBA` CUDA, dual-LLM `GhostRank`, and synthetic 2-way-blend `100k–10M` `CHORD` cascade (`100M hi4` is a Stage-1 bandwidth screen only). | [`BENCHMARKS.md`](BENCHMARKS.md) · [`benchmarks/`](benchmarks/) |
| **Six analytical reference modules** | **`[ANALYTICAL_REFERENCE_MODEL]`** *(explicitly tagged in source)* | Analytical bounds and toy ODE/simulation models (`silicon_robotics_v4.py`, `obstruction_gates_v4.py`, `deep_growth_and_sensing_v4.py`, `causal_unlearning_v4.py`, `stigmergic_multihop_v6.py`, `frontier_arch_silicon_v9.py`) — not production hardware drivers. | Source headers in `src/jubilee_ai/` |
| **Physical robotics HIL, 6-DoF MuJoCo, trained `Llama-3.1-8B` `K-C2` LoRA** | **`[UNMEASURED - ABSTAIN]`** | Explicitly not claimed or measured in this repository. | See Five Honest Boundaries below |

---

## Flagship Highlights (Full 16-Track Archived A100 Scorecard → [`BENCHMARKS.md`](BENCHMARKS.md))

| Capability | Headline Verified Result | Baseline / Control | Evidence & Key Caveat |
|---|---|---|---|
| **E2E Frozen-Backbone Decoding (`Qwen2.5-7B`)** | **`32.90 tok/s` (`98.02%` bare speed)**, `+0.668 ms/tok` p50, `0.485 ms` turn entry, Layer-0 Robe active `0.2812` → **`0.0` removed (`Hot == Cold`)**, `640/640` `37 B` `ExecWitness` `ACCEPT` | Bare KV-cached `Qwen2.5-7B`: `33.56 tok/s` (`29.634 ms/tok`) | Archived `v5.0` Stage 5A Ed25519 A100 receipt ([`BENCHMARKS.md`](BENCHMARKS.md)); witness verification runs outside the token timer |
| **Exact-Integer Retrieval & GDPR Churn (`10k` BEIR SciFact + `10M` CHORD)** | `ARGUS`: **`0 / 1,554,900`** CPU-vs-A100 `0-ULP` mismatches (`ΔNDCG@10 = 0.0`); `10k` SciFact Dual-RRF **`NDCG@10 = 68.75%`**, `2k` GDPR delete in **`34.38 ms`** (`Hot == Cold`, `4.71 MB` reclaimed); `10M × 1024` CUDA `CHORD` in **`6.911 ms`** + **`2M`-doc GPU `hot_excise` in `66.57 ms`** | `FAISS HNSW`: `63.06%` NDCG@10, `remove_ids` unsupported (`14%` top-10 drift, `2,255 ms` rebuild = `65.6×` slower) | Archived `v10.1–v10.3` session-signed A100 receipts ([`BENCHMARKS.md`](BENCHMARKS.md)); `100k–10M` CHORD vectors are synthetic 2-way blends of `5,183` real SciFact docs |
| **Freestanding C99 / WASM `SPLICE × PORTICO` Deletion Proofs** | `33,191 B` freestanding C99 (`0` libc `#include`s; optional `#include <omp.h>` under `_OPENMP`; `31,130 B` pre-hardening): `1,000,000` leaves in `1.558 s`, `200k` deletes in `366.99 ms`, standalone Merkle prove `9.91 µs` / verify `15.34 µs` (`Hot == Cold`, `DelSHA == 0`) | Pure-Python `SPLICE`: `14.68 s` 1M build (`9.42×` slower), `1.64 s` 200k delete (`4.47×` slower) | Runnable C99 in `src/jubilee_ai/csrc/jubilee_splice.c` + archived `v10.3` receipt ([`BENCHMARKS.md`](BENCHMARKS.md)); live browser WASM verifier at `jubileecert.com/verify/?splice=1` (compiled `.wasm` binary not archived in this repo); full dual-tree signing/verify with pure-Python Ed25519 is `1.05×–1.08×` |
| **Priority Arbitration (`P1`) & Exact GPU `SGMV` / `RNE` (`P4`)** | `P4` Triton exact `int64 → BF16/FP32` RNE: **`0.253 ms`** (`1M` vectors, `0` bit diffs), heterogeneous `SGMV` `B=16 vs B=1` **`0` bit diffs**, live `Qwen2.5-7B` `B=16` `+10.06%`, `14.34 MiB` VRAM delta (`K=10,000`); `P1`: `100%` `HOTFIX` & `REPO` snap-back | Unpinned A100 cuBLAS `B=16 vs B=1`: **`40,416` unequal `uint16` words**; unweighted `exact_z`: `0.0%` on contradictions | Archived `v5.2` Ed25519 A100 receipt ([`BENCHMARKS.md`](BENCHMARKS.md)); host PyTorch/cuBLAS `Qwen2.5-7B` base layers themselves drifted `0.363` logits while Jubilee's SGMV delta had `0` bit diffs |
| **Exact-Deletion Transfer (`SSRS`), Zero-Cue Policies & Chaos Defense** | `SSRS` linear 15-domain **`56.73%` (`+9.79 pp`, `0/75` `DelSHA`)**; `100`-tenant multi-token standing policies **`100/100`** (`25` vs `3,335` prompt tokens = `133.4×`↓, `8.27×` TTFT↑); messy Slack/ticket chaos **`90.0%` (`+15.0 pp`, `0/30` surviving poisons)** | Isolated SGD `46.94%`; `bge-m3` Hybrid RAG `0/50` zero-cue policies; centroid chaos `75.0%` | Archived `v5.0` & `v10.1` A100 receipts ([`BENCHMARKS.md`](BENCHMARKS.md)); `SSRS` alone guarantees exact excision, **not** $(\varepsilon,\delta)$-DP against snapshot differencing (explicit DP added in `reversible_dp_v6.py`) |
| **Long-Horizon Continual Learning & Live Policy Drift (`ComposeCL` + `CL-Bench 1.0`)** | `ComposeCL` (`Qwen3-4B-Base`): Track 1A **`83.00%`** (`ARGUS` 1-centroid, **`-10.53 pp` routing-interference BWT**; `0.00 pp` per-adapter weight drift) & Track 1B **`94.80%`** (`KeyHash64`, `0` raw answers stored, **`0.00 pp` BWT**), `0/260` MMLU/GSM8K drift; `CL-Bench 1.0` (`Qwen3-8B`): **`0`** stale-prior traps (`7 → 0`), `4/4` signed `657 B` deletion receipts | Merged SeqLoRA collapsed to **`24.80%`** (`-77.89 pp` forgetting; MMLU `68.5% → 43.5%`, GSM8K `78.3% → 5.0%`); Append-RAG `7/20` vs pure deletion `5/20` on 12-rule prompt | Archived A100 receipt in `benchmarks/compose_cl_and_clbench_2026/` (payload `dd904e46...`); `Append-RAG` edged pure deletion on the 12-rule prompt, motivating non-GDPR `deprecates_label` migration notes & `NFD` exact identity |
| **Epistemic Pre-Write Firewall (`Jubilee Loom v1.0`)** | `6` freestanding zero-float SHA-256-pinned C99 kernels (Win64 `54.50 KiB` / `55,808 B`, Linux `x86_64` `52.81 KiB` / `54,080 B`, Linux `ARM64` `41.38 KiB` / `42,368 B`): blocked **`8/8`** stealth 1,024-bus grid FDI attacks (**`24/24`** pooled across 118/300/1,024-bus panels; `0` false alarms, **`103.8 µs`** median screen, `263/300 < 250 µs`, **`224.45 ms`** raw-Python signed admission; streaming `admit_synchronized()` shipped in `loom_gate.py`) + **`30/30`** reactive selectors & **`6/6`** deceptive forecasters | Local-only grid monitor (`4/8` at 1,024-bus; `12/24` pooled); node-only transcript check (`30/60`) | Runnable locally via `jubilee loom-audit` (`8/8 PASS`, `del_sha=0`), [`docs/LOOM_V1.md`](docs/LOOM_V1.md) & archived receipt in `benchmarks/loom_v1_integration/` (manifest `6bed56bd...`); synthetic balanced simulations, high-treewidth (`width > 4`) graphs fail closed |

---

### Plain-English Glossary (What Every Term Means)

| Term | Plain-English Meaning |
|---|---|
| **`D_audit ->> D_serve`** *(Two-World Architecture)* | Separates the **private Audit Vault** (`D_audit`, holding full history, cryptographic signatures, and permanent delete locks) from the **Live Serving Desk** (`D_serve`, the active model state seen at inference—completely blind to deleted entries). |
| **`Hot == Cold` & `DelSHA == 0`** *(Bit-Exact Unlearning)* | Deleting a skill from a live running model (**"Hot"**) produces the **exact same SHA-256 weight/state hash (`DelSHA == 0`)** as rebuilding the model from scratch (**"Cold"**) on only the surviving skills—zero leftover bits. |
| **Permanent Delete Locks (`Sticky C*`)** | When a skill is revoked or rejected for a role conflict, its ID is permanently recorded as a delete lock inside the audit ledger (`C*`) so revoked data or a decoy can never be re-enrolled ("resurrected"), while staying completely invisible to live serving. |
| **`Exact-Z` / `MW-E5` / `P4` Triton `SGMV` + Single-`RNE`** | Accumulates skill updates and multi-GPU reductions in exact integers (`Exact-Z`, `MW-E5` limb reduction, `P4` batched GPU `SGMV` adapter kernel) and rounds **only once** at the end using IEEE-754 Round-to-Nearest-Even (`RNE`), eliminating floating-point order drift (`k!` permutation invariance). |
| **`ExecWitness`** *(37-Byte Execution Receipt)* | A compact cryptographic receipt (SHA-256 hash chain + Ed25519 signature) proving which exact skills and model state ran on a request, verifiable offline without uploading weights. |
| **`SSRS`** *(Sufficient-Statistic Replay Store)* | Keeps exact integer summary statistics per source so tasks can share knowledge while any single source can still be subtracted out bit-for-bit (`DelSHA == 0`). |
| **`P1` Arbitration (`HOTFIX > REPO > GLOBAL`)** | Deterministic priority hierarchy that resolves contradictory skills cleanly and snaps back bit-for-bit (`Hot == Cold`) when a temporary hotfix is removed. |
| **`Wall F3`** *(Whole-Disk Anti-Rollback Boundary)* | Proved security boundary showing no purely local log can detect an attacker who snapshots and rewinds an entire hard drive; blocking whole-disk rewind requires anchoring roots to an independent external append-only log. |

### Choose Your 2-Minute Entry Point
| Audience | Track Brief | Highlights |
|---|---|---|
| **ML & Continual-Learning Researchers** | [**`docs/TRACK_ML_RESEARCH.md`**](docs/TRACK_ML_RESEARCH.md) | `SSRS` exact-deletion transfer (`+9.79 pp` linear, `82.63%` nonlinear), `P1` arbitration, Orthogonal Robes (`+49.84 pp`), Zero-Knob Softmax Trust-Region (`41.2% → 100%`), Paraphrase Quotient (`75% → 90%`), Vision CIL (`64.76%`), `0/750` reasoning drift |
| **GPU Systems & Security Engineers** | [**`docs/TRACK_GPU_SYSTEMS.md`**](docs/TRACK_GPU_SYSTEMS.md) | `P4` Triton exact BF16/FP32 RNE + heterogeneous `SGMV`, **`98.02%` bare `Qwen2.5-7B` tok/s** (`+0.67 ms/tok`), `294`-bit Triton/NCCL `MW-E5` (`0.145 ms`, `0` bit diffs), `200/200` `SIGKILL` WAL, Bitemporal + ABA fence, `37 B` `ExecWitness` |
| **Robotics & Assured Autonomy Labs** | [**`docs/TRACK_ROBOTICS_SAFETY.md`**](docs/TRACK_ROBOTICS_SAFETY.md) | Learner-agnostic `M49 × M14` Safety Shield + Non-Refundable Passivity Tank (`0/100,000` ODE breaches), `Q20` stale-frame latch, `10^6` GPU FP32 Cayley steps (`8.13s`), `Paired-ReLU` (`0%` dead), Active Sensing (`+18.52 pp`) |
| **Formal-Methods Auditors** | [**`PROOFS_INDEX.md`**](PROOFS_INDEX.md) | Complete machine-counted catalog of all `277` canonical Lean 4.36.0 modules (`11,299` public / `11,934` total theorems; `156` standalone + `121` Mathlib) |
| **Epistemic Pre-Write Firewall (`Loom v1.0`)** | [**`docs/LOOM_V1.md`**](docs/LOOM_V1.md) | Freestanding zero-float C99 pre-write firewall kernels (`oriel`, `kestrel`, `avocet`, `vespertil`, `brambling`, `warpsong`), sheaf & junction-tree consistency, crash-safe `CATHDEL1` WAL |

---

## Five Honest Boundaries No Math Can Solve (Zero Overclaim)

1. **Irreversible External Side Effects (`SR-41`):** Deleting a skill restores all future internal computations bit-for-bit (`Hot == Cold`) under fixed features/queries, but cannot undo an email, API call, or mechanical actuation already sent to the physical world.
2. **Whole-Disk Rollback Without External Witnesses (`Wall F3`):** No purely local WAL can stop an attacker who snapshots and rewinds the entire hard drive; anti-rollback requires anchoring roots to an independent external monotonic transparency log ([`ExternalAnchorF3.lean`](lean/ExternalAnchorF3.lean)).
3. **Hardware GPU Side-Channels (`C.7`):** Software randomized-stride L2 scrubbing (`M4`) yielded a finite estimate of `0.000351 bits` (`CI95=[0, 0.000701]`) on L4 (linear `M1` floor `0.0286 bits`), **not** proven `0`-bit hardware confidentiality. Strict multi-tenant isolation requires dedicated physical GPUs with fixed clocks ([`DEPLOYMENT_SECURITY.md`](DEPLOYMENT_SECURITY.md)).
4. **Exact Machine Unlearning (`DelSHA == 0`) vs. Differential Privacy (`W04-A28`):** `IntegerSufficientStatisticBank` (`SSRS`) alone proves bit-exact post-revocation state removal (`Hot == Cold`, `DelSHA == 0`), **not** $(\varepsilon,\delta)$-differential privacy against snapshot-differencing adversaries; `reversible_dp_v6.py` (Stage 7E A100 `AUROC 1.0000 → 0.5097 <= 0.5333` with `DelSHA = 0` and salted 37 B `ExecWitness`) adds explicit discrete-Gaussian DP + individual Rényi odometers when snapshot-differencing adversaries are in scope.
5. **Abstract-Contract Proofs & Physical-Metal HIL:** Lean 4.36.0 verifies abstract algebraic/numeric contract cores (`11,299` public / `11,934` total canonical theorems across `277` modules), not verified Python/CUDA compiler extraction (`lean/JubileeExecWitnessVerifier.lean` replays SHA-256 `ExecWitness` chains against supplied commitments directly inside Lean 4.36.0, and 1-ULP RNE brackets narrow float seams; see [`docs/TRACK_GPU_SYSTEMS.md`](docs/TRACK_GPU_SYSTEMS.md)). Physical-metal robotics motor-bench HIL, 6-DoF MuJoCo, and real trained `Llama-3.1-8B` `K-C2` LoRA quality remain `[UNMEASURED - ABSTAIN]`.

---

## Repository Map

- **Archived 16-Track A100 Benchmark Scorecard:** [`BENCHMARKS.md`](BENCHMARKS.md)
- **Track Briefs:** [`docs/TRACK_ML_RESEARCH.md`](docs/TRACK_ML_RESEARCH.md) · [`docs/TRACK_GPU_SYSTEMS.md`](docs/TRACK_GPU_SYSTEMS.md) · [`docs/TRACK_ROBOTICS_SAFETY.md`](docs/TRACK_ROBOTICS_SAFETY.md) · [`docs/LOOM_V1.md`](docs/LOOM_V1.md)
- **Full Technical Paper, Companion Guide & Architecture Docs:** [`WHITEPAPER.md`](WHITEPAPER.md) (*College Dropout Asks Jesus to Solve Continual Learning*) · [`NOTEBOOKLM_TEXTBOOK.md`](NOTEBOOKLM_TEXTBOOK.md) · [`AGENCY_BRIEF.md`](AGENCY_BRIEF.md) · [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`DEPLOYMENT_SECURITY.md`](DEPLOYMENT_SECURITY.md)
- **Creation History, AI Attribution & Scriptural Origins:** [`HOW_IT_WAS_MADE.md`](HOW_IT_WAS_MADE.md) · [`ORIGINS_AND_ACKNOWLEDGEMENTS.md`](ORIGINS_AND_ACKNOWLEDGEMENTS.md)
- **Complete Formal Corpus ([`PROOFS_INDEX.md`](PROOFS_INDEX.md)):** `277` canonical Lean 4.36.0 modules (`11,299` public / `11,934` total; `156` zero-Mathlib standalone = `155` pure `Init` + `1` `Std`, plus `121` Mathlib; `281` files = `11,415 / 12,050` combined with `research/`), unified across [`JubileeChordD01.lean`](lean/JubileeChordD01.lean)..[`JubileePorticoD06.lean`](lean/JubileePorticoD06.lean), [`JubileeV10PlanetaryScaleCapstone.lean`](lean/JubileeV10PlanetaryScaleCapstone.lean), [`V10CrownCores.lean`](lean/V10CrownCores.lean), [`V10D07GaussianDPCalculus.lean`](lean/V10D07GaussianDPCalculus.lean), [`JubileeV9FrontierDropInCapstone.lean`](lean/JubileeV9FrontierDropInCapstone.lean), [`JubileeOmegaParetoTheorem.lean`](lean/JubileeOmegaParetoTheorem.lean), [`JubileeV7Capstone.lean`](lean/JubileeV7Capstone.lean), [`JubileeV6Capstone.lean`](lean/JubileeV6Capstone.lean), [`ConflictArbitrationVerified.lean`](lean/ConflictArbitrationVerified.lean), [`JubileeExecWitnessVerifier.lean`](lean/JubileeExecWitnessVerifier.lean), [`V6ConsentedEpochEvolution.lean`](lean/V6ConsentedEpochEvolution.lean), [`JubileeV5Capstone.lean`](lean/JubileeV5Capstone.lean), [`JubileeV4Capstone.lean`](lean/JubileeV4Capstone.lean), [`JubileeV3Capstone.lean`](lean/JubileeV3Capstone.lean), [`JubileeV2Capstone.lean`](lean/JubileeV2Capstone.lean), [`JubileeV1Capstone.lean`](lean/JubileeV1Capstone.lean), [`JubileeUnificationM1M5.lean`](lean/JubileeUnificationM1M5.lean), [`JubileeCrossProofVerified.lean`](lean/JubileeCrossProofVerified.lean), and [`JubileeAnalyticFoundationsVerified.lean`](lean/JubileeAnalyticFoundationsVerified.lean).
- **Live Silicon Harnesses & Archived Receipts:** `benchmarks/` (`wave1_outputs/`..`wave4_v2_outputs/`, `v3_gpu_outputs/`..`v10_gpu_outputs/`, `bge_m3_1000fact_head_to_head/`, `v10_2_torture_proof/`, `compose_cl_and_clbench_2026/`, `loom_v1_integration/`; excluded from PyPI wheels).
- **Offline Test Suite:** [`tests/`](tests/) (`70` offline test modules, `597` tests under `PYTHONPATH=src python -O -B`).

---

## Companion Ecosystem

| Project | Role | Public Home |
|---|---|---|
| **Jubilee AI (`jubilee_ai`)** (`Apache-2.0`) | **Prove & Erase** — Formally verified continual learning, exact `DelSHA == 0` unlearning & `Jubilee Loom v1.0` pre-write firewall (`277` Lean 4.36.0 modules, `11,299` public / `11,934` total theorems) | [`jubileecert/jubilee-ai`](https://github.com/jubileecert/jubilee-ai) *(this repo)* |
| **Jubilee Git (`jubilee-git` / `jbit`)** (`Apache-2.0`) | **Agent Memory CLI & MCP** — Local-first Git-for-AI-Memory (`jbit init/commit/query/forget/verify/mcp/demo`; legacy alias `jit`) with `Hot == Cold`, Sticky `C*`, and C99/WASM `SPLICE × PORTICO` Ed25519 deletion receipts | [`jubileecert/jubilee-git`](https://github.com/jubileecert/jubilee-git) |
| **Jubilee Cert** (`Commercial`) | **Deploy & Audit** — Self-hosted VPC unlearning runtime, compliance certificates, permanent anti-resurrection delete locks (in the audit ledger, invisible to live serving) & zero-upload offline Ed25519 verifier | [`jubileecert.com`](https://jubileecert.com) · [`jubileecert.com/verify`](https://jubileecert.com/verify/) |
| **Neural Crystallography** (`Apache-2.0`) | **Read & Extract** — Non-destructive neural imaging (`25.5M → 763B`), prompted sandbagging vs. true ignorance probes, cross-architecture geometry, and exact-integer extraction (`36` standalone Lean 4.37.0 modules, `395` distinct theorems) | [`ThaddeusHolston/neural-crystallography`](https://github.com/ThaddeusHolston/neural-crystallography) |

---

## Acknowledgments & The Gospel

I am deeply grateful to God, who is Jesus Christ, the King of Kings and Lord of Lords, for His providence, guidance, and grace throughout the development of **Jubilee** (`jubilee_ai`). _Soli Deo Gloria._

- **G** - God created us to be with Him.
- **O** - Our sins separate us from God.
- **S** - Sins cannot be removed by good deeds.
- **P** - Paying the price for sin, Jesus died and rose again.
- **E** - Everyone who trusts in Him alone shall not perish but have everlasting life.
- **L** - Life with Jesus starts now and lasts forever!

> If you declare with your mouth, "Jesus is Lord," and believe in your heart that God raised him from the dead, you will be saved. — [**Romans 10:9 (NIV)**](https://www.biblegateway.com/passage/?search=Romans+10%3A9&version=NIV)

> <sup>16</sup> For God so loved the world that he gave his one and only Son, that whoever believes in him shall not perish but have eternal life. <sup>17</sup> For God did not send his Son into the world to condemn the world, but to save the world through him. — [**John 3:16–17 (NIV)**](https://www.biblegateway.com/passage/?search=John+3%3A16-17&version=NIV)

> <sup>18</sup> "The Spirit of the Lord is on me, because he has anointed me to proclaim good news to the poor. He has sent me to proclaim freedom for the prisoners and recovery of sight for the blind, to set the oppressed free, <sup>19</sup> to proclaim the year of the Lord's favor." — [**Luke 4:18–19 (NIV)**](https://www.biblegateway.com/passage/?search=Luke+4%3A18-19&version=NIV)

> He brought them out of darkness, the utter darkness, and broke away their chains. — [**Psalm 107:14 (NIV)**](https://www.biblegateway.com/passage/?search=Psalm+107%3A14&version=NIV)

> So if the Son sets you free, you will be free indeed. — [**John 8:36 (NIV)**](https://www.biblegateway.com/passage/?search=John+8%3A36&version=NIV)

> It is for freedom that Christ has set us free. Stand firm, then, and do not let yourselves be burdened again by a yoke of slavery. — [**Galatians 5:1 (NIV)**](https://www.biblegateway.com/passage/?search=Galatians+5%3A1&version=NIV)

- **Read Scripture (NIV):** [The Gospel of John](https://www.biblegateway.com/passage/?search=John+1&version=NIV) · [1 Corinthians 15](https://www.biblegateway.com/passage/?search=1+Corinthians+15&version=NIV) · [The Book of Revelation](https://www.biblegateway.com/passage/?search=Revelation+1&version=NIV) · [YouVersion Bible App](https://www.bible.com/app)

I am also deeply grateful to **my care team at Walter Reed National Military Medical Center (WRNMMC)** — including **Dr. Harshita Saxena, MD**, and the physicians, cardiologists, allergists, specialists, and medical staff there — for listening carefully, taking my health seriously, and watching over and caring for me throughout the development of this project.

For how this project was built, the engineering and AI attribution ledger, and historical Scriptural conceptual catalysts, see **[`HOW_IT_WAS_MADE.md`](HOW_IT_WAS_MADE.md)** and **[`ORIGINS_AND_ACKNOWLEDGEMENTS.md`](ORIGINS_AND_ACKNOWLEDGEMENTS.md)**.

### Scripture Copyright & License Exclusion

Scripture quotations taken from *The Holy Bible, New International Version® NIV®* Copyright © 1973, 1978, 1984, 2011 by Biblica, Inc. Used with permission. All rights reserved worldwide.

**DISCLAIMER: License Scope:** Any open-source license applied to this repository covers strictly the original code and documentation authored for this project. All NIV® Scripture quotations are excluded from the open-source license and remain the copyrighted property of Biblica, Inc.
