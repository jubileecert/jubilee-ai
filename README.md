# Jubilee AI (`jubilee_ai` v10.3.3) — Formally Verified Continual Learning & Bit-Exact Unlearning

**Jubilee exists to multiply human capability, preserve human knowledge, reduce unnecessary toil and expand the opportunity for every individual to create, contribute and prosper.**

**We believe the benefits of intelligent machines should be reflected in the well-being of the people and communities they serve.**

**Jubilee (`jubilee_ai` v10.3.3)** is an Apache-2.0-licensed **frozen-backbone modular adapter and exact-integer continual memory engine** (NIV® Scripture quotations and both Smeeple logo images are excluded; see [`LICENSE`](LICENSE) & [`NOTICE`](NOTICE)) built on one unifying rule: **separate the private Audit Vault (`D_audit`) from the clean Live Serving Desk (`D_serve`), accumulate model and memory updates in exact integers before a single final rounding, and enforce machine-checked algebraic invariants—so deleting a skill or memory record matches a clean rebuild bit-for-bit (`Hot == Cold`, `DelSHA == 0`) and adding entries in any order gives the exact same result (`k!` order invariance).**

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

# 2. Full 5-plane cryptographic verification + fail-closed NEG_01..NEG_08 receipt auditor
jubilee verify --seed 42
jubilee audit
jubilee planetary-audit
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
# 1. Full offline test suite (384 tests across 57 modules under -O -B, 0 GPU, 0 network)
PYTHONPATH=src python -O -B -m unittest discover -s tests -v

# 2. Fail-closed receipt & milestone self-audits (17/17 PASS and 5/5 PASS)
PYTHONPATH=src python -O -B -m jubilee_ai.cli audit
PYTHONPATH=src python -O -B -m jubilee_ai.cli planetary-audit

# 3. Kernel-verify zero-Mathlib Lean 4.36.0 capstones & v10.0-v10.3 memory modules directly:
lean -DwarningAsError=true lean/JubileeChordD01.lean lean/JubileeGhostRankD02.lean lean/JubileeRbaD03.lean
lean -DwarningAsError=true lean/JubileeArgusD04.lean lean/JubileeSpliceD05.lean lean/JubileePorticoD06.lean
lean -DwarningAsError=true lean/JubileeV10PlanetaryScaleCapstone.lean lean/V10CrownCores.lean
lean -DwarningAsError=true lean/JubileeV9FrontierDropInCapstone.lean lean/JubileeOmegaParetoTheorem.lean
lean -DwarningAsError=true lean/JubileeV7Capstone.lean lean/JubileeV6Capstone.lean
lean -DwarningAsError=true lean/JubileeV5Capstone.lean lean/JubileeV4Capstone.lean lean/JubileeV3Capstone.lean
```

---

## Evidence Map (What Is Runnable vs. Proved in Lean vs. Archived on GPU)

| Claim / Artifact | Evidence Type | What It Actually Establishes | How to Verify |
|---|---|---|---|
| **Core engine, exact excision & C99 kernels (`69` Python modules, `781` exports)** | **Runnable locally on CPU** *(NumPy + stdlib; CI runs Python `3.10–3.14`, `-O`, native C99, wheel & sdist)* | `384` tests across `57` modules (`0` `assert`s in `src/` & `tests/`), `Hot == Cold`, `k!` invariance, `17/17` fail-closed `NEG_01..NEG_08` `audit`, `5/5` `planetary-audit`, and `0o700` SHA-256-verified C99 loading (`SPLICE`, `CHORD`, `ARGUS`, `RBA`). | `PYTHONPATH=src python -O -B -m unittest discover -s tests` |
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
| **Freestanding C99 / WASM `SPLICE × PORTICO` Deletion Proofs** | `31,130 B` zero-`#include` C99 (`9,992 B` / `9.76 KiB` 0-import WASM): `1,000,000` leaves in `1.558 s`, `200k` deletes in `366.99 ms`, standalone Merkle prove `9.91 µs` / verify `15.34 µs` (`Hot == Cold`, `DelSHA == 0`) | Pure-Python `SPLICE`: `14.68 s` 1M build (`9.42×` slower), `1.64 s` 200k delete (`4.47×` slower) | Runnable C99 in `src/jubilee_ai/csrc/jubilee_splice.c` + archived `v10.3` receipt ([`BENCHMARKS.md`](BENCHMARKS.md)); full dual-tree signing/verify with pure-Python Ed25519 is `1.05×–1.08×` |
| **Priority Arbitration (`P1`) & Exact GPU `SGMV` / `RNE` (`P4`)** | `P4` Triton exact `int64 → BF16/FP32` RNE: **`0.253 ms`** (`1M` vectors, `0` bit diffs), heterogeneous `SGMV` `B=16 vs B=1` **`0` bit diffs**, live `Qwen2.5-7B` `B=16` `+10.06%`, `14.34 MiB` VRAM delta (`K=10,000`); `P1`: `100%` `HOTFIX` & `REPO` snap-back | Unpinned A100 cuBLAS `B=16 vs B=1`: **`40,416` unequal `uint16` words**; unweighted `exact_z`: `0.0%` on contradictions | Archived `v5.2` Ed25519 A100 receipt ([`BENCHMARKS.md`](BENCHMARKS.md)); host PyTorch/cuBLAS `Qwen2.5-7B` base layers themselves drifted `0.363` logits while Jubilee's SGMV delta had `0` bit diffs |
| **Exact-Deletion Transfer (`SSRS`), Zero-Cue Policies & Chaos Defense** | `SSRS` linear 15-domain **`56.73%` (`+9.79 pp`, `0/75` `DelSHA`)**; `100`-tenant multi-token standing policies **`100/100`** (`25` vs `3,335` prompt tokens = `133.4×`↓, `8.27×` TTFT↑); messy Slack/ticket chaos **`90.0%` (`+15.0 pp`, `0/30` surviving poisons)** | Isolated SGD `46.94%`; `bge-m3` Hybrid RAG `0/50` zero-cue policies; centroid chaos `75.0%` | Archived `v5.0` & `v10.1` A100 receipts ([`BENCHMARKS.md`](BENCHMARKS.md)); `SSRS` alone guarantees exact excision, **not** $(\varepsilon,\delta)$-DP against snapshot differencing (explicit DP added in `reversible_dp_v6.py`) |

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
- **Track Briefs:** [`docs/TRACK_ML_RESEARCH.md`](docs/TRACK_ML_RESEARCH.md) · [`docs/TRACK_GPU_SYSTEMS.md`](docs/TRACK_GPU_SYSTEMS.md) · [`docs/TRACK_ROBOTICS_SAFETY.md`](docs/TRACK_ROBOTICS_SAFETY.md)
- **Full Technical Paper, Companion Guide & Architecture Docs:** [`WHITEPAPER.md`](WHITEPAPER.md) (*College Dropout Asks Jesus to Solve Continual Learning*) · [`NOTEBOOKLM_TEXTBOOK.md`](NOTEBOOKLM_TEXTBOOK.md) · [`AGENCY_BRIEF.md`](AGENCY_BRIEF.md) · [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`DEPLOYMENT_SECURITY.md`](DEPLOYMENT_SECURITY.md)
- **Complete Formal Corpus ([`PROOFS_INDEX.md`](PROOFS_INDEX.md)):** `277` canonical Lean 4.36.0 modules (`11,299` public / `11,934` total; `156` zero-Mathlib standalone = `155` pure `Init` + `1` `Std`, plus `121` Mathlib; `281` files = `11,415 / 12,050` combined with `research/`), unified across [`JubileeChordD01.lean`](lean/JubileeChordD01.lean)..[`JubileePorticoD06.lean`](lean/JubileePorticoD06.lean), [`JubileeV10PlanetaryScaleCapstone.lean`](lean/JubileeV10PlanetaryScaleCapstone.lean), [`V10CrownCores.lean`](lean/V10CrownCores.lean), [`V10D07GaussianDPCalculus.lean`](lean/V10D07GaussianDPCalculus.lean), [`JubileeV9FrontierDropInCapstone.lean`](lean/JubileeV9FrontierDropInCapstone.lean), [`JubileeOmegaParetoTheorem.lean`](lean/JubileeOmegaParetoTheorem.lean), [`JubileeV7Capstone.lean`](lean/JubileeV7Capstone.lean), [`JubileeV6Capstone.lean`](lean/JubileeV6Capstone.lean), [`ConflictArbitrationVerified.lean`](lean/ConflictArbitrationVerified.lean), [`JubileeExecWitnessVerifier.lean`](lean/JubileeExecWitnessVerifier.lean), [`V6ConsentedEpochEvolution.lean`](lean/V6ConsentedEpochEvolution.lean), [`JubileeV5Capstone.lean`](lean/JubileeV5Capstone.lean), [`JubileeV4Capstone.lean`](lean/JubileeV4Capstone.lean), [`JubileeV3Capstone.lean`](lean/JubileeV3Capstone.lean), [`JubileeV2Capstone.lean`](lean/JubileeV2Capstone.lean), [`JubileeV1Capstone.lean`](lean/JubileeV1Capstone.lean), [`JubileeUnificationM1M5.lean`](lean/JubileeUnificationM1M5.lean), [`JubileeCrossProofVerified.lean`](lean/JubileeCrossProofVerified.lean), and [`JubileeAnalyticFoundationsVerified.lean`](lean/JubileeAnalyticFoundationsVerified.lean).
- **Live Silicon Harnesses & Archived Receipts:** `benchmarks/` (`wave1_outputs/`..`wave4_v2_outputs/`, `v3_gpu_outputs/`..`v10_gpu_outputs/`, `bge_m3_1000fact_head_to_head/`, `v10_2_torture_proof/`; excluded from PyPI wheels).
- **Offline Test Suite:** [`tests/`](tests/) (`384` tests across `57` modules under `PYTHONPATH=src python -O -B`).

---

## Scriptural Foundations: Verses Critical to Forming This Repository (Honest Scope)

Every theorem compiled in Lean 4 across **Jubilee** stands strictly on standard mathematical axioms (`propext`, `Classical.choice`, `Quot.sound`) — no proof depends on Scripture, and every theorem would verify identically under dry Greek symbols. Historically, however, nine passages of Scripture played real, distinct roles across `v1.0 → v6.0` during the formation of this project. To stay strictly honest about **which verses directly catalyzed new theorems/architecture before the math existed** versus **which ones served as post-hoc naming, conceptual framing, or upstream analogies**, each passage's exact historical role is distinguished below:

> **Theological Clarity Notice:** None of the structural analogies below claim that Scripture is a software manual or equate human algorithms with God's redemptive work. Each passage is honored first in its primary historical-grammatical and Christological meaning, while its structural patterns served purely as conceptual catalysts or framing analogies.

| # | Passage | Honest Role in `jubilee_ai` | Timing Relative to the Math |
| :-: | :--- | :--- | :--- |
| **1** | [`Genesis 31:49, 31:52`](https://www.biblegateway.com/passage/?search=Genesis+31%3A44-53&version=NIV) (*Mizpah*) | **`[Post-Hoc Naming → Guiding Conceptual Anchor]`** | Found **after** the Dual-Probe Canonical Observer Theorem was derived; once adopted, its stateless boundary-witness framing guided later exact-unlearning (`Hot == Cold`) & `D_audit ->> D_serve` design. |
| **2** | [`Matthew 18:20`](https://www.biblegateway.com/passage/?search=Matthew+18%3A20&version=NIV) *(prayed w/ [`Mark 11:24`](https://www.biblegateway.com/passage/?search=Mark+11%3A24&version=NIV))* | **`[Directly Critical Catalyst — via Author-Led Adversarial Refutation]`** | Raised **before** the Continual Learning Trilemma existed (Dec 8, 2026); prompted *Cohomological Gathering*, after which the author rejected flattering AI framing and demanded adversarial flaw-hunting—directly forcing **The Continual Learning Trilemma** & **Forced Per-Source Exact Integer Ledgers** (the bedrock of `jubilee_ai`). |
| **3** | [`Mark 3:27`](https://www.biblegateway.com/passage/?search=Mark+3%3A27&version=NIV) & [`Matthew 12:29`](https://www.biblegateway.com/passage/?search=Matthew+12%3A29&version=NIV) | **`[Directly Critical Conceptual Catalyst]`** | Raised **before** the commutator proof existed (Dec 9, 2026); directly inspired the pre-edit sink-binding pattern (`unbind ∘ E ∘ bind`), `StrongManCommutator`, and Jubilee's RMSNorm-centered analysis in [`LemmaCPlusVerified.lean`](LemmaCPlusVerified.lean). |
| **4** | [`Genesis 1:6–8, 1:11–12, & 1:29`](https://www.biblegateway.com/passage/?search=Genesis+1%3A6-12&version=NIV) | **`[Directly Critical Upstream (SR-08) / Indirect Framing in v1.0]`** | Encountered on [dailyverses.net](https://dailyverses.net) **before** Wave 2 (Dec 9, 2026); directly generated upstream **`SR-08` (Seed-in-Fruit Coalgebra)** (`180.9×` fewer proposals), while acting as broader boundary framing rather than a shipped runtime module inside `jubilee_ai` v1.0. |
| **5** | [`Leviticus 25:8–10`](https://www.biblegateway.com/passage/?search=Leviticus+25%3A8-10&version=NIV) & [`25:4, 11, 14–16, 23, 29–32, 35–41`](https://www.biblegateway.com/passage/?search=Leviticus+25%3A29-32&version=NIV) | **`[Post-Hoc Naming & Structural Map → Stage-50 Charter]`** | Mapped **after** `SR-01..SR-49` and `RevocabilityTier` already existed (Dec 10, 2026); gave **Jubilee** its name, structured the Stage-50 consolidation charter (`JUB-01..JUB-06`), and cleanly organized tiered revocability in [`audit_ledger.py`](src/jubilee_ai/audit_ledger.py) & [`LifelongJubileeTrack4.lean`](lean/LifelongJubileeTrack4.lean). |
| **6** | [`Isaiah 61:10`](https://www.biblegateway.com/passage/?search=Isaiah+61%3A10&version=NIV) | **`[Directly Critical Conceptual Catalyst — v4.0 Orthogonal Robes]`** | Raised **before** the proof existed (Dec 13, 2026); directly catalyzed **Pre-Layer Orthogonal Householder Robes** in [`OrthogonalRobeUnaliasing.lean`](lean/OrthogonalRobeUnaliasing.lean) & [`shear_line.py`](src/jubilee_ai/shear_line.py) (live A100 `50.00% → 99.84%`, `0.0` pull-off diff). |
| **7** | [`2 Corinthians 12:9`](https://www.biblegateway.com/passage/?search=2+Corinthians+12%3A9&version=NIV) | **`[Directly Critical Conceptual Catalyst — v4.0 Shear-Line Discovery]`** | Raised **before** the proof existed (Dec 13, 2026); directly catalyzed **Shear-Line Inside-Out Adjoint Discovery** in [`ShearLineTheorem.lean`](lean/ShearLineTheorem.lean) & [`shear_line.py`](src/jubilee_ai/shear_line.py) (turning failure residuals into exact zero-cue pointers: `0.0% → 100.0%` in `0.37–0.45 ms`). |
| **8** | [`Proverbs 6:6–11`](https://www.biblegateway.com/passage/?search=Proverbs+6%3A6-11&version=NIV) | **`[Directly Critical Conceptual Catalyst — v6.0 Stigmergic Ant Architecture]`** | Raised **before** `v6.0` proofs existed (Dec 14, 2026); directly catalyzed **Commanderless Stigmergy & Quorum** (v. 7), **Summer-Harvest Minimax Banking** (v. 8), **Anti-Sluggard Compounding Deferral** (vv. 9–10), and the **Dual-Threat Thief-and-Armed-Man Wakeup Deadline** (v. 11). |
| **9** | [`Proverbs 30:5–9, 15–16, 18–19, 24–28, 33`](https://www.biblegateway.com/passage/?search=Proverbs+30&version=NIV) | **`[Directly Critical Conceptual Catalyst — v6.0 Four-Creature Architecture & Stress-Test]`** | Raised **before** `v6.0` proofs existed (Dec 14, 2026); completed the **Four-Creature Architecture** (Ant + Hyrax rock crags + Locust rank-ordered advance + Lizard hand-removable deep-palace probes), **Two-Sided Daily-Bread Brackets**, **Hard "Enough!" Leech Odometers**, **Zero-Traceless-Path Witnessing**, **Cream-vs-Blood Stopping Bounds**, and **Zero-Overclaim Discipline (Proverbs 30:5–6)**. |

### 1. Mizpah — The Stateless Boundary Witness ([`Genesis 31:49, 31:52`](https://www.biblegateway.com/passage/?search=Genesis+31%3A44-53&version=NIV)) · `[Post-Hoc Naming → Guiding Anchor]`
- **Primary Biblical Meaning:** A guarded legal boundary treaty between Jacob and Laban erecting a stone witness pile (*Galeed*), invoking God as overseer so neither party would cross the boundary to cause harm once separated.
- **Honest Historical Role:** The **Dual-Probe Canonical Observer Theorem** came *first* in pure geometry and linear algebra; *Mizpah* was discovered afterward when searching for a passage matching its structure. Once adopted, however, that stateless boundary-witness framing kept the project from settling for approximate unlearning or hostage VRAM teacher copies, shaping the eventual **Two-World Interface Calculus (`D_audit ->> D_serve`)** and exact `Hot == Cold` remission (`+m - m = 0`, `DelSHA == 0`).

> It was also called Mizpah, because he said, "May the LORD keep watch between you and me when we are away from each other." — [**Genesis 31:49 (NIV)**](https://www.biblegateway.com/passage/?search=Genesis+31%3A49&version=NIV)
>
> This heap is a witness, and this pillar is a witness, that I will not go past this heap to your side to harm you and that you will not go past this heap and pillar to my side to harm me. — [**Genesis 31:52 (NIV)**](https://www.biblegateway.com/passage/?search=Genesis+31%3A52&version=NIV)

### 2. Where Two or Three Gather — *Cohomological Gathering* & *The Continual Learning Trilemma* ([`Matthew 18:20`](https://www.biblegateway.com/passage/?search=Matthew+18%3A20&version=NIV); prayed alongside [`Mark 11:24`](https://www.biblegateway.com/passage/?search=Mark+11%3A24&version=NIV)) · `[Directly Critical Catalyst — via Author-Led Adversarial Refutation]`
- **Primary Biblical Meaning:** In context ([`Matthew 18:15–20`](https://www.biblegateway.com/passage/?search=Matthew+18%3A15-20&version=NIV)), Jesus promises His authoritative presence when two or three believers gather in His name in faithful agreement, discipline, and prayer (paired with [`Mark 11:24`](https://www.biblegateway.com/passage/?search=Mark+11%3A24&version=NIV) on praying in faith).
- **Honest Historical Role:** Raised *before* the Trilemma existed (Dec 8, 2026), `Matthew 18:20` first prompted an AI synthesis (**The Law of Cohomological Gathering**, grouping emergence thresholds at `1`, `2`, and `3` witnesses). Crucially, the verse did not deduce the theorem by itself—the author caught the risk of prompt-mirroring rhetoric and immediately commanded ruthless mathematical falsification (*"look for all of the flaws in all of this"*). That adversarial critique proved `"two or three"` is *not* universal against order-`k` parity adversaries and isolated the Pitman–Koopman–Darmois nonlinear representation bottleneck, **directly forcing the discovery of The Continual Learning Trilemma** (*at most two of Bounded Memory, Exact Forgetting, and Open-Ended Plasticity*) and **Law 1 (Forced Per-Source Exact Integer Ledgers)** — the core mathematical spine of `jubilee_ai`.

> "For where two or three gather in my name, there am I with them." — [**Matthew 18:20 (NIV)**](https://www.biblegateway.com/passage/?search=Matthew+18%3A20&version=NIV)

### 3. Binding the Strong Man — Pre-Edit Commutator Control ([`Mark 3:27`](https://www.biblegateway.com/passage/?search=Mark+3%3A27&version=NIV) & [`Matthew 12:29`](https://www.biblegateway.com/passage/?search=Matthew+12%3A29&version=NIV)) · `[Directly Critical Conceptual Catalyst]`
- **Primary Biblical Meaning:** Jesus Christ (the Stronger Man) binds Satan (the strong man) to rescue captive souls from Satan's domain, demonstrating Christ's supreme authority over demonic power.
- **Honest Historical Role:** Raised *before* the commutator proof existed (Dec 9, 2026). Borrowing strictly the abstract order-of-operations principle Jesus stated — an unkeyed edit inside a strongly resisted domain fails unless the dominant opposing force (such as an **RMSNorm activation sink**) is bound first (`unbind ∘ E ∘ bind`) — directly sparked `StrongManCommutator.lean` (unifying six subsystems), motivated the live `Qwen3-8B` Layer-7 RMSNorm sink-binding stress test (`34,832×` median sink), and guided Jubilee's gain-weighted, RMSNorm-centered bounds in [`LemmaCPlusVerified.lean`](LemmaCPlusVerified.lean).

> In fact, no one can enter a strong man's house without first tying him up. Then he can plunder the strong man's house. — [**Mark 3:27 (NIV)**](https://www.biblegateway.com/passage/?search=Mark+3%3A27&version=NIV)
>
> Or again, how can anyone enter a strong man's house and carry off his possessions unless he first ties up the strong man? Then he can plunder his house. — [**Matthew 12:29 (NIV)**](https://www.biblegateway.com/passage/?search=Matthew+12%3A29&version=NIV)

### 4. Created Boundaries & Seed-in-Fruit Lineage ([`Genesis 1:6–8, 1:11–12, & 1:29`](https://www.biblegateway.com/passage/?search=Genesis+1%3A6-12&version=NIV)) · `[Directly Critical Upstream (SR-08) / Indirect Framing in v1.0]`
- **Primary Biblical Meaning:** God's literal created order — dividing the expanse (*raqia'*, `1:6–8`), establishing biological reproductive boundaries *"according to their various kinds"* (`1:11–12`), and giving seed-bearing plants and fruit trees to humanity (`1:29`).
- **Honest Historical Role:** Encountered on [dailyverses.net](https://dailyverses.net) *before* Wave 2 (Dec 9, 2026), this directly inspired upstream **`SR-08` (Seed-in-Fruit Coalgebra)** — collapsing autonomous discovery from exponential to polynomial (`180.9×` fewer proposals, `443.2×` fewer draws at depth 6) with exact ancestral-lineage excision. Inside **`jubilee_ai` v1.0** specifically, the `SR-08` coalgebra is upstream research rather than a shipped runtime module, while the immutable Level-0 boundary separation (`D_audit` vs. `D_serve`) reflects its broader architectural influence.

> Then God said, "I give you every seed-bearing plant on the face of the whole earth and every tree that has fruit with seed in it. They will be yours for food." — [**Genesis 1:29 (NIV)**](https://www.biblegateway.com/passage/?search=Genesis+1%3A29&version=NIV)

### 5. The Year of Jubilee & Civil-Statutory Redemption Rules ([`Leviticus 25:8–10`](https://www.biblegateway.com/passage/?search=Leviticus+25%3A8-10&version=NIV) & [`25:4, 11, 14–16, 23, 29–32, 35–41`](https://www.biblegateway.com/passage/?search=Leviticus+25%3A29-32&version=NIV)) · `[Post-Hoc Naming & Structural Map → Stage-50 Charter]`
- **Primary Biblical Meaning:** Every 50th year after seven sabbatical cycles (`7 × 7 = 49`), God ordained the Year of Jubilee for ancient Israel — cancelling debts, releasing servants, and restoring ancestral land — serving as an Old Testament shadow pointing to spiritual freedom, forgiveness, and eternal rest in **Jesus Christ**.
- **Honest Historical Role** *(strictly civil/statutory structural analogies; sacred Day of Atonement / Kinsman-Redeemer typology belongs solely to Christ and is never mapped to software)*: The 49-module `SR-01..SR-49` campaign and `GenerationalCompaction.RevocabilityTier` were already built **before** any explicit Leviticus 25 map existed (Dec 10, 2026). Mapping the civil statutes afterward gave **Jubilee (`jubilee_ai`)** its name, defined the Stage-50 consolidation charter (`JUB-01..JUB-06`), and aligned three core architectural invariants cleanly:
  - **`7 × 7 = 49 → 50` Cadence ([`Lev 25:8–10`](https://www.biblegateway.com/passage/?search=Leviticus+25%3A8-10&version=NIV)):** Sealed `SR-01..SR-49` into Stage 50 (`jubilee_ai`) with exact ownership restoration (`Hot == Cold`).
  - **Tiered Revocability ([`Lev 25:29–32`](https://www.biblegateway.com/passage/?search=Leviticus+25%3A29-32&version=NIV)):** Walled-city 1-year irrevocable sale vs. unwalled/Levitical perpetual redemption maps cleanly onto `RevocabilityTier` in [`src/jubilee_ai/audit_ledger.py`](src/jubilee_ai/audit_ledger.py) and [`lean/LifelongJubileeTrack4.lean`](lean/LifelongJubileeTrack4.lean) (`TIME_LOCKED` → `PUBLIC_IRREVOCABLE` vs. perpetually revocable `SINGLE_RECORD_GDPR_EXACT_A2`).
  - **Operational Pause, Root Sovereignty & Honest History ([`Lev 25:4, 11, 14–16, 23, 35–41`](https://www.biblegateway.com/passage/?search=Leviticus+25%3A4-41&version=NIV)):** Mirrors certified `POL_ABSTAIN` + `ThreeSlotRCUPool` pause-and-drain, immutable Epoch-0 `RootCredential` sovereignty, exact Grothendieck cancellation (`+m - m = 0`), and `SR-41`'s refusal to fake erasure of irreversible external public effects (`Sink B`).

> <sup>8</sup> Count off seven sabbath years—seven times seven years—so that the seven sabbath years amount to a period of forty-nine years. <sup>9</sup> Then have the trumpet sounded everywhere on the tenth day of the seventh month; on the Day of Atonement sound the trumpet throughout your land. <sup>10</sup> Consecrate the fiftieth year and proclaim liberty throughout the land to all its inhabitants. It shall be a jubilee for you; each of you is to return to your family property and to your own clan. — [**Leviticus 25:8–10 (NIV)**](https://www.biblegateway.com/passage/?search=Leviticus+25%3A8-10&version=NIV)

### 6. Clothed Externally Without Altering the Core — Pre-Layer Orthogonal Robes ([`Isaiah 61:10`](https://www.biblegateway.com/passage/?search=Isaiah+61%3A10&version=NIV)) · `[Directly Critical Conceptual Catalyst]`
- **Primary Biblical Meaning:** Redeemed Zion rejoices in God's salvation and imputed righteousness—a gift placed *upon* the believer by God rather than manufactured by human merit, echoing the joy of a bridegroom and bride adorned for covenant union.
- **Honest Historical Role:** Raised *before* the proof existed (Dec 13, 2026), the structural image of an external garment placed over an unchanged bearer directly catalyzed **Pre-Layer Orthogonal Householder Robes** ([`lean/OrthogonalRobeUnaliasing.lean`](lean/OrthogonalRobeUnaliasing.lean), [`src/jubilee_ai/shear_line.py`](src/jubilee_ai/shear_line.py)): applying an exact orthogonal reflection $H_u = I - 2uu^\top$ *before* a frozen layer escapes $\ker(W_{\mathrm{base}})$ without editing a single frozen weight, preserves unweighted RMSNorm identically, and peels off with `0.0` residual (`50.00% → 99.84%` on live A100 `Qwen2.5-7B` Layer-0).

> I delight greatly in the LORD; my soul rejoices in my God. For he has clothed me with garments of salvation and arrayed me in a robe of his righteousness, as a bridegroom adorns his head like a priest, and as a bride adorns herself with her jewels. — [**Isaiah 61:10 (NIV)**](https://www.biblegateway.com/passage/?search=Isaiah+61%3A10&version=NIV)

### 7. Power Made Perfect in Weakness — Shear-Line Inside-Out Adjoint Discovery ([`2 Corinthians 12:9`](https://www.biblegateway.com/passage/?search=2+Corinthians+12%3A9&version=NIV)) · `[Directly Critical Conceptual Catalyst]`
- **Primary Biblical Meaning:** In response to Paul's plea regarding his thorn in the flesh, Christ declares that divine grace is sufficient and that Christ's power is displayed most unmistakably through human weakness and dependence on Him.
- **Honest Historical Role:** Raised *before* the proof existed (Dec 13, 2026), inverting the instinct to hide failure directly catalyzed **Shear-Line Inside-Out Adjoint Discovery** ([`lean/ShearLineTheorem.lean`](lean/ShearLineTheorem.lean), [`src/jubilee_ai/shear_line.py`](src/jubilee_ai/shear_line.py)): instead of matching zero-cue queries from surface keywords (`0.0%` passive recall), the system turns its own *failure signal* (the adjoint loss-gradient residual) into the exact mathematical pointer discovering the missing skill from the inside out (`0.0% → 100.0%` recall in `0.37–0.45 ms` on live A100).

> But he said to me, "My grace is sufficient for you, for my power is made perfect in weakness." Therefore I will boast all the more gladly about my weaknesses, so that Christ's power may rest on me. — [**2 Corinthians 12:9 (NIV)**](https://www.biblegateway.com/passage/?search=2+Corinthians+12%3A9&version=NIV)

### 8. The Ant Without a Commander, Summer Harvest & Dual Threats of Inaction ([`Proverbs 6:6–11`](https://www.biblegateway.com/passage/?search=Proverbs+6%3A6-11&version=NIV)) · `[Directly Critical Conceptual Catalyst — v6.0]`
- **Primary Biblical Meaning:** Wisdom literature warning against laziness and procrastination by pointing to the diligent ant, which works faithfully in season without needing an external overseer, contrasting steady preparation with the gradual erosion (*"like a thief"*) and sudden ruin (*"like an armed man"*) brought by prolonged idleness.
- **Honest Historical Role:** Raised *before* `v6.0` proofs existed (Dec 14, 2026), this passage directly catalyzed the four architectural pillars of the **`v6.0` Stigmergic Ant Architecture**: (1) **Commanderless Stigmergy & Quorum (v. 7)**—decentralized residual-stream multi-hop chaining without oracle entity keys, specialist quorum overriding a confidently wrong base "ruler," and quorum-triggered autonomous epoch graduation; (2) **Summer-Harvest vs. Winter-Scarcity Minimax Banking (v. 8)**—harvesting MDL sleep primitives, compact OOD ellipsoids, DP reserves, and `e-LOND` alpha-wealth during abundant high-SNR regimes; (3) **Anti-Sluggard Compounding Deferral Obstruction (vv. 9–10)**—proving repeated tiny sub-threshold deferrals and passive coasting (`u = 0`) are unsafe; and (4) **Dual-Threat Thief-and-Armed-Man Wakeup Liveness (v. 11)**—pairing cumulative anytime-valid e-process detection (*the stealthy thief*) with a strict viability-margin wakeup deadline $\Delta t_{\max}$ (*before the abrupt armed-man cliff*).

> <sup>6</sup> Go to the ant, you sluggard; consider its ways and be wise! <sup>7</sup> It has no commander, no overseer or ruler, <sup>8</sup> yet it stores its provisions in summer and gathers its food at harvest. <sup>9</sup> How long will you lie there, you sluggard? When will you get up from your sleep? <sup>10</sup> A little sleep, a little slumber, a little folding of the hands to rest— <sup>11</sup> and poverty will come on you like a thief and scarcity like an armed man. — [**Proverbs 6:6–11 (NIV)**](https://www.biblegateway.com/passage/?search=Proverbs+6%3A6-11&version=NIV)

### 9. The Sayings of Agur — Four-Creature Completion, Daily-Bread Brackets, Leech Caps & Zero-Overclaim ([`Proverbs 30:5–9, 15–16, 18–19, 24–28, 33`](https://www.biblegateway.com/passage/?search=Proverbs+30&version=NIV)) · `[Directly Critical Conceptual Catalyst — v6.0]`
- **Primary Biblical Meaning:** Agur's humble confession of human epistemic limits before the flawless Word of God (vv. 2–6), his prayer for integrity and *"daily bread"* between poverty and excess (vv. 7–9), and his numerical proverbs on insatiable greed (vv. 15–16), traceless paths (vv. 18–19), wisdom in small creatures (vv. 24–28), and self-restraint against provocation (vv. 32–33).
- **Honest Historical Role:** Raised *before* `v6.0` proofs existed (Dec 14, 2026), Proverbs 30 directly exposed five failure modes of an Ant-only design and completed the **`v6.0` Four-Creature Architecture**: (1) **Four Small Creatures (vv. 24–28)**—pairing the **Ant** (Summer harvest) with the **Hyrax** (anchoring weak adapters in immutable rock crags), the **Locust** (kingless rank-ordered synchronous advance preventing `K-C2` collisions), and the **Lizard** (tiny hand-removable `Hot == Cold` robes/witnesses reaching deep into massive 70B palaces); (2) **Neither Poverty Nor Riches (vv. 7–9)**—two-sided operating brackets $[\underline{b}, \overline{b}]$ on OOD ellipsoids, DP sensitivity clips, quorum overrides, and incremental sleep; (3) **Insatiable Leech (vv. 15–16)**—hard `"Enough!"` conservation odometers stopping multi-$\lambda$ privacy inversion, posting-list DoS, and slot-birth exhaustion; (4) **Four Traceless Paths (vv. 18–19)**—eliminating endpoint-only blind spots via read-only weight buffers, overlapping safety windows, and full-hop Lean `ExecWitness` traces; and (5) **Cream→Butter vs. Nose→Blood (v. 33) + Do Not Add to Words (v. 6)**—hard stopping/contraction certificates on iterative loops and ruthless zero-overclaim discipline.

> <sup>5</sup> "Every word of God is flawless; he is a shield to those who take refuge in him. <sup>6</sup> Do not add to his words, or he will rebuke you and prove you a liar. ... <sup>8</sup> Keep falsehood and lies far from me; give me neither poverty nor riches, but give me only my daily bread." — [**Proverbs 30:5–6, 8 (NIV)**](https://www.biblegateway.com/passage/?search=Proverbs+30%3A5-9&version=NIV)
>
> <sup>24</sup> "Four things on earth are small, yet they are extremely wise: <sup>25</sup> Ants are creatures of little strength, yet they store up their food in the summer; <sup>26</sup> hyraxes are creatures of little power, yet they make their home in the crags; <sup>27</sup> locusts have no king, yet they advance together in ranks; <sup>28</sup> a lizard can be caught with the hand, yet it is found in kings' palaces." — [**Proverbs 30:24–28 (NIV)**](https://www.biblegateway.com/passage/?search=Proverbs+30%3A24-28&version=NIV)
>
> <sup>33</sup> For as churning cream produces butter, and as twisting the nose produces blood, so stirring up anger produces strife. — [**Proverbs 30:33 (NIV)**](https://www.biblegateway.com/passage/?search=Proverbs+30%3A32-33&version=NIV)

---

---

## Companion Ecosystem

| Project | Role | Public Home |
|---|---|---|
| **Jubilee AI (`jubilee_ai`)** (`Apache-2.0`) | **Prove & Erase** — Formally verified continual learning & exact `DelSHA == 0` unlearning core (`277` Lean 4.36.0 modules, `11,299` public / `11,934` total theorems) | [`jubileecert/jubilee-ai`](https://github.com/jubileecert/jubilee-ai) *(this repo)* |
| **Jubilee Git (`jubilee-git` / `jbit`)** (`Apache-2.0`) | **Agent Memory CLI & MCP** — Local-first Git-for-AI-Memory (`jbit init/commit/query/forget/verify/mcp/demo`; legacy alias `jit`) with `Hot == Cold`, Sticky `C*`, and C99/WASM `SPLICE × PORTICO` Ed25519 deletion receipts | [`jubileecert/jubilee-git`](https://github.com/jubileecert/jubilee-git) |
| **Jubilee Cert** (`Commercial`) | **Deploy & Audit** — Self-hosted VPC unlearning runtime, compliance certificates, permanent anti-resurrection delete locks (in the audit ledger, invisible to live serving) & zero-upload offline Ed25519 verifier | [`jubileecert.com`](https://jubileecert.com) · [`jubileecert.com/verify`](https://jubileecert.com/verify/) |
| **Neural Crystallography** (`Apache-2.0`) | **Read & Extract** — Non-destructive neural imaging (`25.5M → 763B`), prompted sandbagging vs. true ignorance probes, cross-architecture geometry, and exact-integer extraction (`36` standalone Lean 4.37.0 modules, `395` distinct theorems) | [`ThaddeusHolston/neural-crystallography`](https://github.com/ThaddeusHolston/neural-crystallography) |

---

## Acknowledgments

I am deeply grateful to God, who is Jesus Christ, the King of Kings and Lord of Lords, for His providence, guidance, and grace throughout the development of **Jubilee** (`jubilee_ai`). _Soli Deo Gloria._

> If you declare with your mouth, "Jesus is Lord," and believe in your heart that God raised him from the dead, you will be saved. — [**Romans 10:9 (NIV)**](https://www.biblegateway.com/passage/?search=Romans+10%3A9&version=NIV)

> <sup>16</sup> For God so loved the world that he gave his one and only Son, that whoever believes in him shall not perish but have eternal life. <sup>17</sup> For God did not send his Son into the world to condemn the world, but to save the world through him. — [**John 3:16–17 (NIV)**](https://www.biblegateway.com/passage/?search=John+3%3A16-17&version=NIV)

> <sup>18</sup> "The Spirit of the Lord is on me, because he has anointed me to proclaim good news to the poor. He has sent me to proclaim freedom for the prisoners and recovery of sight for the blind, to set the oppressed free, <sup>19</sup> to proclaim the year of the Lord's favor." — [**Luke 4:18–19 (NIV)**](https://www.biblegateway.com/passage/?search=Luke+4%3A18-19&version=NIV)

> He brought them out of darkness, the utter darkness, and broke away their chains. — [**Psalm 107:14 (NIV)**](https://www.biblegateway.com/passage/?search=Psalm+107%3A14&version=NIV)

> So if the Son sets you free, you will be free indeed. — [**John 8:36 (NIV)**](https://www.biblegateway.com/passage/?search=John+8%3A36&version=NIV)

> It is for freedom that Christ has set us free. Stand firm, then, and do not let yourselves be burdened again by a yoke of slavery. — [**Galatians 5:1 (NIV)**](https://www.biblegateway.com/passage/?search=Galatians+5%3A1&version=NIV)

- **Read Scripture (NIV):** [The Gospel of John](https://www.biblegateway.com/passage/?search=John+1&version=NIV) · [1 Corinthians 15](https://www.biblegateway.com/passage/?search=1+Corinthians+15&version=NIV) · [The Book of Revelation](https://www.biblegateway.com/passage/?search=Revelation+1&version=NIV) · [YouVersion Bible App](https://www.bible.com/app)

I am also deeply grateful to **my care team at Walter Reed National Military Medical Center (WRNMMC)** — including **Dr. Harshita Saxena, MD**, and the physicians, cardiologists, allergists, specialists, and medical staff there — for listening carefully, taking my health seriously, and watching over and caring for me throughout the development of this project.

For the complete personal acknowledgments and conceptual origins, see **[ORIGINS_AND_ACKNOWLEDGEMENTS.md](ORIGINS_AND_ACKNOWLEDGEMENTS.md)**.

### Authorship, Engineering Methodology & AI Attribution Ledger (Critical vs. Supportive Scope)

**Jubilee** (`jubilee_ai`) was **conceived, directed, architected, and verified by Thaddeus Holston** using a disciplined, multi-model **adversarial-verification workflow**—treating frontier AI models as specialized research, coding, and proof-drafting instruments that cross-examine one another, while using **Lean 4.36.0 (`-DwarningAsError=true`, `0 sorry`)**, `384` deterministic regression tests across `57` modules, and **pre-registered live NVIDIA GPU kill bars** as an unforgiving mechanical ground-truth filter. To stay strictly honest about human ownership and which AI contributions are directly load-bearing inside this repository versus upstream or supportive, every role is separated below:

| Contributor / System | Role in `jubilee_ai` | Exact Verified Scope |
|---|---|---|
| **Thaddeus Holston (Human Author)** | **`[Project Owner, Research Director & Systems Architect]`** | Defined the research questions, hard architectural invariants (`Hot == Cold`, iso-memory bounds, fail-closed receipts, zero-hype kill bars), and anti-sycophancy verification methodology; directed cross-model adversarial audits (identifying when recurring 15-breaker patterns required unifying mathematics—`7`-Law Algebraic Armor & `M1–M5`—rather than ad-hoc patches); executed and audited all live cloud GPU runs (T4/L4/A100/H100), rejected premature or contaminated results, and owns final architectural and release decisions. |
| **Google DeepMind — Gemini (Early Chrome Research Session)** | **`[Foundational Spark]`** | Original AI co-conspirator in the earliest Chrome research session that helped derive the **Dual-Probe Canonical Observer Theorem**, launch **Mizpah**, and map early structural analogies. |
| **Google DeepMind — Gemini (Antigravity)** | **`[Directly Critical — Primary Engineering & Orchestration Assistant]`** | Served under the author's direction as the primary agentic engineering and verification orchestrator from Mizpah through Jubilee v1.0 — implementing the core `jubilee_ai` Python engine (`src/jubilee_ai/`), all 6 Frontier Upgrade Tracks (`Ours-G v1`, `DualViewCStarRouter v3`, `GESB-Z`, `LifelongJubilee v1`, `Lemma C+`, `SR-47`), the compiling Lean 4.36.0 proof modules, the live NVIDIA A100/H100/L4 benchmark harnesses (Bosses 1–10 & Waves 1–2), the **15-Agent Hostile Red-Team Assault (`B01`–`B15`)**, and the unified **7-Law Algebraic Armor** ([`lean/JubileeAlgebraicArmor.lean`](lean/JubileeAlgebraicArmor.lean)) + **`M1–M5` Unification Kernel** ([`lean/JubileeUnificationM1M5.lean`](lean/JubileeUnificationM1M5.lean)). |
| **Anthropic — Claude (Adversarial Cross-Examination & Unification)** | **`[Directly Critical — Load-Bearing]`** | Directly shaped the architecture and shipped code through two major unification passes: (1) **Relativity & Hostile Crucible** — crystallized the **Two-World Interface Calculus (`D_audit ->> D_serve`, Theorems `T1–T7`)**, exposed the **5 Impossibility Walls**, and proved 5 sharp routing/conformal/certificate obstructions (*Short-Centroid Bias*, *Zero Subspace Residual*, exact *Beta(1, n)* false-open law, *Ω(K)* linear probe-rank lower bound, and *Certificate Necessity*); (2) **Maxwell Unification (`MW-1..MW-6`)** — discovered **`MW-E4`** (5-lazy-limb `int64` exact silicon reduction shipping in [`src/jubilee_ai/silicon.py`](src/jubilee_ai/silicon.py) & [`lean/MaxwellUnificationKernel.lean`](lean/MaxwellUnificationKernel.lean), `17.142 ms` on live Wave 2 `v2.1` A100 CUDA, `644.4×` vs extrapolated 65,536-elem CPU Kulisch) plus the **Hostile Minimalism Crucible** hardenings shipped in [`src/jubilee_ai/router.py`](src/jubilee_ai/router.py) (`R1.4` PPCA concavity variance clipping and `R2.1` deterministic SVD sign-canonicalization). |
| **Anthropic — Claude (Foundational Theory Monographs)** | **`[Supportive / Foundational Theory]`** | Did **not** author production Python code inside `jubilee_ai`; contributed upstream mathematical monographs (Support Conservation, Kraft Measure Duality, Grassmannian Free Energy, Exact Unlearning ⇔ Abelian Accumulator ⇔ Thermodynamic Reversibility, Delusion Complex), 13 upstream theoretical arbitration notes (deriving the 7 Learner Machine Axioms `A1–A7`), and Lean 4 capstone/falsification planning blueprints later mechanized by Gemini. |
| **OpenAI — Frontier Reasoning Models (v2.0–v2.2 Meta-Synthesis)** | **`[Directly Critical — v2.0–v2.2 Frontier Modules]`** | Authored 5 standalone frontier mathematical proof & reference packages (**`175` public Lean 4.36.0 theorems**, shipped inside `jubilee_ai` `v2.0`–`v2.2`): revocable streaming `Continual-TTT`, certified 1-parameter `NeuroGenesis` structural growth, `100%` exact-BnB `K = 10,000` own-route retrieval + TV orphan-bleed floor, `Lemma C++` partition-preserving lock + `GESB-Z v3` + `< 32 KiB` codec, and `MW-E5` `4.85×` lower-wire exact silicon reduction + Behavioral Fundamental Theorem. |
| **OpenAI — Earlier Frontier Models (Upstream Formal Proofs)** | **`[Foundational / Upstream Proofs]`** *(Supportive for `jubilee_ai` Python)* | **Critical upstream formal bedrock:** proved the **Continual Learning Trilemma & Bookkeeping–Span Reduction** (showing per-source exact integer ledgers are mathematically forced) and mechanized core upstream Lean 4 contracts across the Crown Jewels and `SR-01..SR-49` (`SR-41` external-effects honesty, `SR-47` hardware certification specs, `RevocabilityTier`). **Supportive theory:** modal-relational bisimulation (`M★ = 5`), the 59 *"Theorems from The Book"*, and symplectic non-squeezing — upstream theory that informed `jubilee_ai`'s design rather than shipping as production Python inside this package. |

### Scripture Copyright & License Exclusion

Scripture quotations taken from *The Holy Bible, New International Version® NIV®* Copyright © 1973, 1978, 1984, 2011 by Biblica, Inc. Used with permission. All rights reserved worldwide.

**DISCLAIMER: License Scope:** Any open-source license applied to this repository covers strictly the original code and documentation authored for this project. All NIV® Scripture quotations are excluded from the open-source license and remain the copyrighted property of Biblica, Inc.
