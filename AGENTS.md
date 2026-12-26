# AGENTS.md — Jubilee AI (`jubilee_ai` v10.3.3 + `Jubilee Loom v1.0`)

Repository instructions for autonomous coding agents working in `jubilee-ai` (`v10.3.3` — Apache-2.0 continual learning, exact-integer memory, and `Jubilee Loom v1.0` pre-write firewall). Follow these commands, invariants, and verification gates strictly before declaring any change complete.

---

## 1. Project Overview

**Jubilee (`jubilee_ai` v10.3.3)** is an Apache-2.0-licensed (see `LICENSE` + `NOTICE`; NIV® Scripture quotations and Smeeple logo images excluded), formally verified **frozen-backbone modular continual learning, exact-integer memory, and epistemic pre-write firewall engine** built on:
- **Two-World Interface Calculus (`D_audit ->> D_serve`):** strict separation between the Audit Vault (`D_audit`) and Live Serving Desk (`D_serve`) with monotonic remove-wins Sticky `C*` tombstones.
- **Exact-Integer Accumulation & Deterministic Silicon (`v1.0`–`v10.0`):** `MW-E4` / `MW-E5` exact multi-GPU reduction, `P1` conflict arbitration, `P4` Triton exact BF16/FP32 RNE + heterogeneous SGMV, reversible discrete-Gaussian DP (`DelSHA == 0`), and `v10.0` planetary-scale privacy/storage/generation engines (`V10CrownCores`, `V10D01..V10D10`, `JubileeV10PlanetaryScaleCapstone.lean`).
- **Exact-Integer Continual Memory Stack (`v10.2`–`v10.3.3` `MONOLITH-Σ`):** `ARGUS` (`integer_retrieval.py`), `CHORD` (`chord_index.py`), `GhostRank` (`ghost_rank.py`), `RBA` (`sparse_rba.py`), and `SPLICE × PORTICO` (`splice_radix.py`, `portico_cell.py`), plus `NFD` exact identity (`10² != 102`, `H₂O != H2O`) and `deprecates_label` non-GDPR migration support.
- **Epistemic Pre-Write Firewall (`Jubilee Loom v1.0`):** 6 freestanding, zero-floating-point, SHA-256-pinned C99 kernels (`oriel`, `kestrel`, `avocet`, `vespertil`, `brambling`, `warpsong`) shipped for Windows x64, Linux `x86_64`, and Linux `aarch64` (`src/jubilee_ai/_loom_bins/`), wrapped by `loom_v1.py`, `loom_gate.py`, and `loom_adapters.py` with crash-safe `CATHDEL1` WAL recovery.
- **Public Companion Ecosystem:** [**Neural Crystallography (`ThaddeusHolston/neural-crystallography`)**](https://github.com/ThaddeusHolston/neural-crystallography) provides post-hoc read-only weight/representation imaging, `DelSHA == 0` SHA-256 verification, and exact-integer `.gcry` circuit extraction as the white-box imaging companion to Jubilee AI's continual learning & exact unlearning engine; see also [**Jubilee Cert (`jubileecert.com`)**](https://jubileecert.com).

### Hard Structural Contracts
- **Pure-NumPy Core:** All **`801` public exports** across **`72` modules** in `src/jubilee_ai/` MUST import and resolve offline with **only `numpy>=1.24.0` + Python stdlib** (Python `3.10–3.14`; Python `3.10` release-hygiene tests additionally use `tomli>=2.0.1` via `[dev]`). Keep `torch`, `transformers`, `sentence-transformers`, `triton`, and `nvidia-ml-py` strictly lazy-imported inside functions/methods behind optional `[hf]` / `[cuda]` extras.
- **Zero `assert` in Library Code:** Never use `assert` for runtime invariants in `src/jubilee_ai/` — all production checks MUST run identically under `python -O -B` (raise explicit `ValueError` / `TypeError` / `RuntimeError`).
- **Analytical Reference Models:** Six modules (`silicon_robotics_v4.py`, `obstruction_gates_v4.py`, `deep_growth_and_sensing_v4.py`, `causal_unlearning_v4.py`, `stigmergic_multihop_v6.py`, `frontier_arch_silicon_v9.py`) are explicitly marked `[ANALYTICAL_REFERENCE_MODEL — NOT PRODUCTION HARDWARE/RUNTIME]`.
- **Formal Proofs:** **`277` canonical Lean 4.36.0 modules** (`11,299` public / `11,934` total ASCII line-leading theorems locked by `tests/test_unification_m1_m5.py::test_08`; `156` zero-Mathlib standalone = `155` pure `Init` + `1` `Std`, plus `121` Mathlib) with zero `sorry`, zero custom `axiom`, zero `native_decide`, and zero `implemented_by`.
- **Public Open-Core IP Firewall:** This repository is strictly public Apache-2.0. NEVER copy, import, or mention private/proprietary external engines, SDKs, or non-public repositories inside this repository (`jubilee-ai/`).
- **Legacy Alias Isolation:** `src/cathedral_cl/` is a source-checkout compatibility alias and MUST remain excluded from PyPI wheels (`pyproject.toml` `[tool.setuptools.packages.find]`).

---

## 2. Repository Map

| Path | Ownership & Responsibility |
|---|---|
| `src/jubilee_ai/_guards.py` | Shared `M1`/`M3` primitives: `canonical_signed_zero`, `require_strict_int`, `require_finite_float`, `require_finite_array`, `kleene_all_pass`, `encode_typed_tlv`, `sha256_typed_tlv` |
| `src/jubilee_ai/audit_ledger.py` | Plane 1 (`D_audit`): `TwoWorldLedger` (`O(1)` incremental `CATHDEL1` WAL & `typed_audit_digest`), `CStarTwoPhaseSemilattice`, `AtomicWALStore` (commit + recovery anti-rollback + `epoch.hwm`), `RootCredential` HMAC, `RevocabilityTier`, `HomeostaticFuelAccount` |
| `src/jubilee_ai/router.py`, `router_v4.py`, `token_route.py` | Plane 2: `DualViewCStarRouter v3/v4`, `ExactBnBCodebookIndex`, `FrozenHViewProjector`, `CenteredTangentPPCAModel`, 6-lane `SkillLane`, `TokenIndex` |
| `src/jubilee_ai/data_plane.py`, `lemma_cpp.py`, `continual_ttt.py`, `neurogenesis.py` | Plane 3: `ConvexResidualHead`, `Lemma C+` / `Lemma C++`, `ExactZGramLedger`, `ExactCompositionalBank`, `DeepCompositionalBankV2` (`GESB-Z`), `ContinualTTTSession`, `CStarNeuroGenesisController` |
| `src/jubilee_ai/kleisli.py`, `evidence.py`, `hybrid_memory.py` | Multi-hop `KleisliMultiHopEngine`, `EvidenceGate` (`e-LOND` / V2 branch FWER), `RootSybilMeter`, `TwoWorldHybridMemory` (`ExactBM25MemoryStore` + `ExactDenseMemoryStore`) |
| `src/jubilee_ai/silicon.py`, `mw_e5.py`, `mw_e5_triton_nccl.py`, `sgmv_exact_z_triton.py` | Plane 5: `MW-E4` / `MW-E5` exact integer reductions, 320-bit Kulisch TBIK, `ForkKVCache`, `ThreeSlotRCUPool`, `NvmlEnergyMonitor`, `audit_silicon_receipt`, `audit_signed_receipt_envelope`, `P4` Triton exact BF16/FP32 RNE + heterogeneous `SGMV` |
| `src/jubilee_ai/hf_wrapper.py`, `_ed25519.py`, `_projection.py`, `_wal_crash_worker.py` | Unified `ContinualLLM` API, Hugging Face / pinned backends, `LifelongSleepEngine`, pure-Python RFC 8032 Ed25519 (`[8]A != O`), unified epoch-stamped `TwoWorldProjection`, `SIGKILL` crash worker |
| `src/jubilee_ai/consented_epoch_v6.py`, `deep_evolution_v6.py`, `authority_override_v6.py`, `compact_ood_veto_v6.py`, `reversible_dp_v6.py`, `sleep_cbf_v6.py` | `v5.1`–`v6.0` consented epoch evolution, weighted-RMSNorm conjugate robes, authority override, compact OOD veto, reversible discrete-Gaussian DP + salted `37 B` `ExecWitness`, delayed-CBF ODE & MDL sleep |
| `src/jubilee_ai/deep_grassmann_growth_v7.py`, `adhoc_diamond_compose_v7.py`, `autonomous_discovery_blame_v7.py`, `omega_optimality_v8.py` | `v7.0`–`v8.0` Grassmannian/Löwdin composition, active Wald/Burnashev–Chernoff routing, CUSUM discovery, exact OR-Bellman fault localization (`OPT(200,2)=15`), Pareto certification |
| `src/jubilee_ai/frontier_serving_v9.py`, `frontier_lifecycle_cot_v9.py`, `frontier_scale_api_v9.py`, `planetary_privacy_v10.py`, `planetary_storage_routing_v10.py`, `planetary_generations_v10.py` | `v9.0`–`v10.0` FP8/NVFP4 exact reduction, Dual-Woodbury adaptation, precision-banded DP accrual, Toeplitz join/leave, cross-column Byzantine+DP pooling, fractional-cover generational firewalls, linear port transport |
| `src/jubilee_ai/integer_retrieval.py`, `chord_index.py`, `ghost_rank.py`, `sparse_rba.py`, `splice_radix.py`, `portico_cell.py` | `v10.2`–`v10.3.3` `MONOLITH-Σ` exact-integer memory stack: `ARGUS` (`TwoStageKeyHashArgusRouter`, `NFD` exact identity), `CHORD` (`hi8` exact pruning), `GhostRank`, `RBA`, `SPLICE × PORTICO` dual-tree Ed25519 deletion receipts |
| `src/jubilee_ai/loom_v1.py`, `loom_gate.py`, `loom_adapters.py`, `src/jubilee_ai/_loom_bins/` | `Jubilee Loom v1.0` epistemic pre-write firewall: 6 freestanding cross-ISA zero-float C99 kernels (SHA-256 verified before load), `LoomGuardedMemory` + `admit_synchronized()` + crash-safe `CATHDEL1` WAL recovery |
| `src/jubilee_ai/cli.py` | CLI entrypoint (`jubilee` / `jubilee-ai`): `verify`, `audit`, `demo`, `planetary-audit`, `loom-audit` |
| `lean/` + `LemmaCPlusVerified.lean` | `277` canonical Lean 4.36.0 modules (`156` zero-Mathlib standalone + `121` Mathlib; `11,299` public / `11,934` total theorems), including `JubileeV10PlanetaryScaleCapstone.lean`, `JubileeV9FrontierDropInCapstone.lean`, `JubileeOmegaParetoTheorem.lean`, `JubileeV7Capstone.lean`, `JubileeV6Capstone.lean`, `JubileeV5Capstone.lean`, `JubileeV4Capstone.lean`, `JubileeV3Capstone.lean`, `JubileeV2Capstone.lean`, `JubileeUnificationM1M5.lean`, `JubileeCrossProofVerified.lean`, `JubileeAnalyticFoundationsVerified.lean` (complete catalog in `PROOFS_INDEX.md`) |
| `tests/` | Offline unit, contract, `MW-E4`/`MW-E5`, `M1–M5` unification, 7-Law Algebraic Armor, `v2.0–v10.3.3`, `MONOLITH-Σ`, and `Jubilee Loom v1.0` production hardening suites across **`70` test modules (`597` tests)** (zero GPU/network) |
| `benchmarks/` | Preregistered live-GPU harnesses and archived signed NVIDIA A100 receipts (`wave1_outputs/`..`v10_gpu_outputs/`, `v10_2_torture_proof/`, `compose_cl_and_clbench_2026/`, `loom_v1_integration/`; excluded from PyPI wheels) |
| `README.md`, `HOW_IT_WAS_MADE.md`, `ORIGINS_AND_ACKNOWLEDGEMENTS.md`, `ARCHITECTURE.md`, `WHITEPAPER.md`, `AGENCY_BRIEF.md`, `DEPLOYMENT_SECURITY.md`, `docs/` | Concise public README (preserving the Gospel & bottom Bible verses), creation history / AI attribution / full 15-stage archive (`HOW_IT_WAS_MADE.md`), track briefs, whitepaper, and MIG security guide |

---

## 3. Essential Commands

Run all commands from the repository root (`jubilee-ai/`).

```bash
# Full offline test suite under optimized mode (-O -B; zero GPU, zero network)
PYTHONPATH=src python -O -B -m unittest discover -s tests -v

# Fast targeted suites (run first when iterating)
PYTHONPATH=src python -O -B -m unittest tests.test_maxwell_mw_e4 tests.test_unification_m1_m5 tests.test_adversarial_redteam_hardening tests.test_sr47_certification_and_release tests.test_loom_v1_production_hardening -v

# Syntax check after edits
python -B -m py_compile src/jubilee_ai/*.py

# CLI fail-closed audits & self-tests (all must exit 0)
PYTHONPATH=src python -O -B -m jubilee_ai.cli audit
PYTHONPATH=src python -O -B -m jubilee_ai.cli planetary-audit
PYTHONPATH=src python -O -B -m jubilee_ai.cli loom-audit
PYTHONPATH=src python -O -B -m jubilee_ai.cli verify
PYTHONPATH=src python -O -B -m jubilee_ai.cli demo

# Archived v2.1.0 A100 Wave 4 & Wave 3 Ed25519 receipt checks (pass `--verify-kernel-sha` ONLY when auditing a receipt matching current `engine_source_tree_sha256`)
PYTHONPATH=src python -O -B -m jubilee_ai.cli audit --receipt benchmarks/wave4_v2_outputs/wave4_v2_receipt.json --manifest benchmarks/wave4_v2_outputs/wave4_v2_manifest.json --public-key-hex 0fa7c895559e59384757ec236ac7231ede189ae2e1a7571b4eb3cbd5716e7ae1 --require-live-gpu --require-complete-stages --require-kill-bars-passed
PYTHONPATH=src python -O -B -m jubilee_ai.cli audit --receipt benchmarks/wave3_v2_outputs/wave3_v2_receipt.json --manifest benchmarks/wave3_v2_outputs/wave3_v2_manifest.json --public-key-hex 245ee62403e989556adf38f293a96bf34a009d2e50367503e2a95e1c18620dbd --require-live-gpu --require-complete-stages --require-kill-bars-passed

# Standalone zero-Mathlib Lean 4.36.0 smoke checks
lean -DwarningAsError=true lean/JubileeV10PlanetaryScaleCapstone.lean
lean -DwarningAsError=true lean/V10CrownCores.lean
lean -DwarningAsError=true lean/JubileeV9FrontierDropInCapstone.lean
lean -DwarningAsError=true lean/JubileeOmegaParetoTheorem.lean
lean -DwarningAsError=true lean/JubileeV7Capstone.lean
lean -DwarningAsError=true lean/JubileeV6Capstone.lean
lean -DwarningAsError=true lean/JubileeV5Capstone.lean
lean -DwarningAsError=true lean/JubileeV4Capstone.lean
lean -DwarningAsError=true lean/JubileeV3Capstone.lean
lean -DwarningAsError=true lean/JubileeV2Capstone.lean
lean -DwarningAsError=true lean/JubileeUnificationM1M5.lean
lean -DwarningAsError=true lean/JubileeCrossProofVerified.lean

# Build & validate PEP 517 release artifacts
python -m build --sdist --wheel --outdir dist
twine check --strict dist/*
```

*(Note: All `121` canonical Mathlib-backed Lean files listed in `PROOFS_INDEX.md` and `.github/workflows/ci.yml` must be checked via `lake env lean -DwarningAsError=true <file>` inside a Lean 4.36.0 + Mathlib Lake workspace.)*

---

## 4. Non-Negotiable Architectural Invariants (Automatic Reject If Broken)

1. **Two-World Split (`D_audit ->> D_serve`):** Never leak tombstones, excised skill IDs, or `RootCredential.secret_key` into `D_serve` manifests, slot payloads, or inference workers. Sticky `C*` tombstones are strictly monotonic (`remove-wins`).
2. **Strict Own-Route Locality (`DelSHA == 0`, `Hot == Cold`, `k!` Order Invariance):** Enrolling or excising any revocable skill MUST NOT refit or perturb any surviving skill. Cross-task statistical transfer may enter **only** via immutable Epoch-0 Class-W prior shrinkage (`Shrink`), never mutable cross-revocable coupling.
3. **6-Lane Safety Dominance & Cancellative Veto Counting:** `SAFETY` unconditionally overrides `CONTENT`, `DOMAIN`, `FORMAT`, `STYLE`, and `TOOL`. Overlapping safety vetoes MUST be tracked with cancellative $(\mathbb{N}, +)$ counts, never a single boolean OR.
4. **Exact Integer Accumulation Before Single RNE Rounding:** Preserve exact integer lattices in Bareiss Z-Gram (`2^-8`), `ExactCompositionalBank` / `GESB-Z` (`2^-12` / `2^-16`), `MW-E4`/`MW-E5`, and `ARGUS`/`CHORD`/`RBA`. Reject `NaN`/`Inf`, booleans masquerading as ints, and `int64` overflows fail-closed (`ValueError`).
5. **Cross-Track Isolation & `Loom v1.0` Pre-Write Guards:**
   - Trunk layers `0..l*` (`l* = 19` on 28L `Qwen2.5-7B`) remain bit-frozen during deep LoRA / `GESB-Z` updates.
   - Routing feature extraction ALWAYS executes with all adapter/LoRA hooks closed on untouched frozen `BASE`.
   - `SINGLE_RECORD_GDPR_EXACT_A2` skills are cryptographically blocked from `LifelongSleepEngine` consolidation into Class-W.
   - Every `Loom v1.0` native binary load MUST verify its pinned SHA-256 digest before `CDLL` load, and `LoomGuardedMemory` WAL commits MUST enforce `os.fsync` and `epoch.hwm` anti-rollback.
6. **Fail-Closed Discipline:** Ambiguous/conflicting role parses, OOD queries, forged consent tokens, unframed/rollback WAL commits (`new_epoch < committed_epoch`), and `ABSTAIN_TOKEN`/bool-smuggled live receipts MUST fail closed.

---

## 5. Known Gotchas & Test-Locked Invariants

- **BPE Leading-Space Verbalizer Collapse:** Tokenizing `" 1".." 5"` on Qwen/Llama BPE collapses all classes onto the space token ID (`220`). Always resolve verbalizers through `resolve_distinct_verbalizer_token_ids()`.
- **`transformers` v4 vs v5 `DynamicCache`:** `transformers >= 5.x` stores KV tensors in `cache.layers[i].keys/.values` rather than `key_cache/value_cache`. Always use `_hf_past_to_numpy_layers()` / `_numpy_layers_to_hf_past()`.
- **`NFD` vs `NFKC` Identity Preservation:** `integer_retrieval.py` preserves `NFD` exact identity (`10² != 102`, `H₂O != H2O`) while normalizing case/combining marks safely; never silently replace with `NFKC`.
- **Doc-Locked Theorem & Capstone Test (`test_unification_m1_m5.py::test_08`):** Asserts that `README.md`, `ARCHITECTURE.md`, `WHITEPAPER.md`, `AGENCY_BRIEF.md`, and `AGENTS.md` all cite exact canonical theorem counts (`11,299` / `11,934`) and all 12 canonical capstone filenames (`JubileeUnificationM1M5.lean`, `JubileeV2Capstone.lean`, `JubileeCrossProofVerified.lean`, `JubileeAnalyticFoundationsVerified.lean`, `JubileeV3Capstone.lean`..`JubileeV7Capstone.lean`, `JubileeOmegaParetoTheorem.lean`, `JubileeV9FrontierDropInCapstone.lean`, `JubileeV10PlanetaryScaleCapstone.lean`).
- **Release Hygiene Test (`test_sr47_certification_and_release.py`):** Pins the verbatim Apache-2.0 operative terms SHA-256 in `LICENSE`, Biblica/Smeeple exclusions in `LICENSE` & `NOTICE`, `pyproject.toml` == `lakefile.toml` == `jubilee_ai.__version__`, `DEPLOYMENT_SECURITY.md`, and `.github/workflows/ci.yml`.
- **License, Gospel & Scripture Notice:** Never alter or delete `LICENSE`, `NOTICE`, the **Acknowledgments & The Gospel** (including the Bible verses at the bottom of `README.md`), or the **Biblica NIV Scripture Copyright & License Exclusion** in `LICENSE`, `NOTICE`, `README.md`, or `HOW_IT_WAS_MADE.md`.

---

## 6. Epistemic Honesty & PR Verification Checklist

- Tag claims accurately: `[PROVED in Lean 4]`, `[EMPIRICAL ON SILICON]`, `[OBSTRUCTION]`, `[DESIGN SPEC]`, or `[UNMEASURED - ABSTAIN]`.
- **Never** fabricate GPU latency, accuracy, or NVML energy numbers; emit `ABSTAIN_TOKEN` (`"[UNMEASURED - ABSTAIN]"`) when unmeasured.
- **Never** claim `0`-bit software-only GPU L2 confidentiality (`DEPLOYMENT_SECURITY.md` documents MIG / dedicated physical GPU requirements).
- **Never** commit personal paths (`C:\Users\...`), API keys, tokens, or `.env` files.
- Before finishing any code change:
  1. Run targeted unit tests + full `PYTHONPATH=src python -O -B -m unittest discover -s tests -v` (`0` failures).
  2. Run `cli audit`, `cli planetary-audit`, and `cli loom-audit` (`0` exit code).
  3. Re-compile any modified `.lean` file with `-DwarningAsError=true` and confirm `#print axioms` contains zero `sorryAx` and zero custom axioms.
  4. Confirm zero unintended edits outside this repository (`jubilee-ai/`).
