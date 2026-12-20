# AGENTS.md — Jubilee AI (`jubilee_ai` v10.3.3)

Repository instructions for autonomous coding agents working in `jubilee-ai` (`v10.3.3` — *Operation Planetary Scale & Exact-Integer Continual Memory Stack*). Follow these commands, invariants, and verification gates strictly before declaring any change complete.

---

## 1. Project Overview

**Jubilee (`jubilee_ai` v10.3.3)** is an Apache-2.0-licensed (see `LICENSE` + `NOTICE`; NIV® Scripture quotations and both Smeeple logo images excluded), formally verified **frozen-backbone modular adapter and exact-integer continual memory engine** built on the **Two-World Interface Calculus (`D_audit ->> D_serve`)**, **6 Frontier Tracks**, the **Maxwell Unification Kernel (`MW-1..MW-6` + `MW-E5`)**, the **5 `v2.0` Frontier Expansions**, the **`v3.0` Minimax Completeness (`Upper == Lower`) + Four Continual-Learning Pillars + Security/Capstone Spine**, **`v4.0` Operation Creative Frontier**, **`v5.0` Operation Complete Horizon**, **`v5.1` Executable Lean SHA-256 `ExecWitness` + Consented Epoch Evolution**, **`v5.2` `OP77-R3` (`77/77`) Hardening + `P1` Conflict Arbitration + `P4` Triton SGMV/RNE**, **`v6.0` Operation Final Horizon (`6/6` Live A100 PASS)**, **`v7.0` Operation Open-World Cognition (`6/6` Live A100 PASS)**, **`v8.0` Operation Omega Optimality (`5/5` Live A100 PASS)**, **`v9.0` Operation Frontier Drop-In (`5/5` Live A100 PASS)**, **`v10.0` Operation Planetary Scale (`V10CrownCores`, `V10D01..V10D10`, `JubileeV10PlanetaryScaleCapstone.lean` + 3 pure-NumPy planetary engines, `5/5` Live A100 PASS)**, and the **`v10.2`–`v10.3.3` Exact-Integer Continual Memory Stack (`D01`–`D06`: `ARGUS`, `CHORD`, `GhostRank`, `RBA`, `SPLICE × PORTICO`)**.

- **Pure-NumPy Core:** All `781` public exports across `69` modules in `src/jubilee_ai/` MUST import and resolve with **only `numpy>=1.24.0` + Python stdlib** (Python `3.10–3.14`; Python `3.10` release-hygiene tests additionally use `tomli>=2.0.1` via `[dev]`). Keep `torch`, `transformers`, `sentence-transformers`, `triton`, and `nvidia-ml-py` strictly lazy-imported inside functions/methods behind optional `[hf]` / `[cuda]` extras. Six modules (`silicon_robotics_v4.py`, `obstruction_gates_v4.py`, `deep_growth_and_sensing_v4.py`, `causal_unlearning_v4.py`, `stigmergic_multihop_v6.py`, `frontier_arch_silicon_v9.py`) are explicitly marked `[ANALYTICAL_REFERENCE_MODEL — NOT PRODUCTION HARDWARE/RUNTIME]`.
- **Formal Proofs:** 277 canonical Lean 4.36.0 modules (`11,299` public / `11,934` total theorems/lemmas; `156` zero-Mathlib standalone = `155` pure `Init` + `1` `Std`, plus `121` Mathlib; plus `4` `research/` modules = **`11,415` public / `12,050` total across `281` repo `.lean` files**) with zero `sorry`, zero custom `axiom`, zero `native_decide`, and zero `implemented_by`.
- **Legacy Alias Isolation:** `src/cathedral_cl/` is a source-checkout compatibility alias and MUST remain excluded from PyPI wheels (`pyproject.toml` `[tool.setuptools.packages.find]`).

---

## 2. Repository Map

| Path | Ownership & Responsibility |
|---|---|
| `src/jubilee_ai/_guards.py` | Shared `M1`/`M3` primitives: `canonical_signed_zero`, `require_strict_int`, `require_finite_float`, `require_finite_array`, `kleene_all_pass`, `encode_typed_tlv`, `sha256_typed_tlv` |
| `src/jubilee_ai/audit_ledger.py` | Plane 1 (`D_audit`): `TwoWorldLedger` (+ `O(1)` incremental `CATHDEL1` WAL & `typed_audit_digest`), `CStarTwoPhaseSemilattice` (unconditional 3-replica associative Pure G-Set `join`), `AtomicWALStore` (commit + recovery anti-rollback), `RootCredential` HMAC, `RevocabilityTier`, `HomeostaticFuelAccount` |
| `src/jubilee_ai/router.py` | Plane 2: `DualViewCStarRouter v3`, `FrozenHViewProjector`, `CenteredTangentPPCAModel`, `OwnRoutePromptSkeleton`, `fail_closed_role_parse`, 6-lane `SkillLane`, `HierarchicalPQCodebookIndex` & `FrozenCodebookBucketIndex` |
| `src/jubilee_ai/data_plane.py` | Plane 3: `ConvexResidualHead`, `Lemma C+` (`compute_lemma_c_plus_cert`, `fit_lemma_c_plus_residual_head`), `ImmutableClassWBasisCodec` (`<= 64 KiB`), `ExactZGramLedger` (Bareiss + RNE), `ExactCompositionalBank`, `DeepCompositionalBankV2` (`GESB-Z`), `ExactQuantized28LayerLoRASidecar` |
| `src/jubilee_ai/kleisli.py` | Multi-hop: `KleisliMultiHopEngine`, `HopSkill`, `ChainTrace` (canonical tie-breaking, cycle guard, ancestor suffix replay) |
| `src/jubilee_ai/evidence.py` | Plane 4: `EvidenceGate` (e-LOND / V2 branch FWER), `RootSybilMeter`, `VRFBlindedDrawOracle` |
| `src/jubilee_ai/silicon.py` | Plane 5: **`MW-E4` 5-lazy-limb `int64` reduction** (`mw_e4_reduce_5lazy_{np,torch,dist}`), 320-bit Kulisch TBIK, pinned GEMM/RMSNorm/Attention, `ForkKVCache`, `ThreeSlotRCUPool`, `NvmlEnergyMonitor`, `audit_silicon_receipt`, `audit_signed_receipt_envelope` (`NEG_01..NEG_08`) |
| `src/jubilee_ai/hf_wrapper.py` | Unified API: `ContinualLLM`, `HuggingFaceBackend`, `SyntheticDemoBackend`, `PinnedCausalTransformerBackend`, `HuggingFaceGatedLoRAManager`, `OursGContinualEngine`, `LifelongSleepEngine`, `resolve_distinct_verbalizer_token_ids` |
| `src/jubilee_ai/continual_ttt.py` | `v2.0` Problem #1: `Forest`, `Index`, `Summary`, `bareiss`, `snapshot` (`CTT1`), `ContinualTTTSession` (`O(s log T)` exact span excision) |
| `src/jubilee_ai/neurogenesis.py` | `v2.0` Problem #2: `compensated_rms`, `ScalarUnit`, `LiveBank`, `CStarNeuroGenesisController`, `fit_neurogenesis_scalar_unit`, `partition_boxes`, `sparse_swiglu` |
| `src/jubilee_ai/_ed25519.py`, `_projection.py`, `_wal_crash_worker.py`, `hybrid_memory.py` | Pure-Python RFC 8032 Ed25519 (`[8]A != O`), unified epoch-stamped `TwoWorldProjection`, subprocess crash-cut worker, and `ExactBM25MemoryStore` + `ExactDenseMemoryStore` (`TwoWorldHybridMemory`) |
| `src/jubilee_ai/router_v4.py` & `src/jubilee_ai/token_route.py` | `v2.0` Problem #3: `ExactBnBCodebookIndex` (`100%` brute-force parity, `42 + len(sid) + len(role) + d` B/slot = `447 B` / `<= 495 B` for 384-D short IDs), `DualViewCStarRouterV4`, `fisher_sketch`, `FrozenRFF`, `TokenIndex` |
| `src/jubilee_ai/lemma_cpp.py` | `v2.0` Problem #4: `support_split` (defaults `lock=False`; `lock=True` uses centered Decimal/FP64 shift achieving `~4.26e-15` FP64 nats outside-CE drift on Wave 3 `V=152,064`, subject to binary64 representability), `apply_lemma_cpp_batch`, `GESB-Z v3` (`step`, `readout`, `compose`), `encode` / `decode` (`<= 32,671 B < 32 KiB`) |
| `src/jubilee_ai/mw_e5.py` | `v2.0` Problem #5: `reduce_words`, `mw_e5_reduce_np`, `mw_e5_reduce_torch` (`8.254 B/elem` unflagged 256-elem block; `11 B/el` 1-elem tail; up to `48.254 B/el` 5-limb worst-case replay; exact up to `K = 65,536` leaves) |
| `src/jubilee_ai/cli.py` | CLI entrypoint (`jubilee` / `jubilee-ai`): `verify`, `audit`, `demo` |
| `src/jubilee_ai/consented_epoch_v6.py` & `src/jubilee_ai/sgmv_exact_z_triton.py` | `v5.1/v5.2`: `ConsentedEpochEvolutionEngine` (`H1` exogenous-only promotion, exact big-int epoch pools, instant rollback) + `P4` on-GPU exact `int64 -> BF16/FP32` RNE Triton kernel, heterogeneous `SGMV` (`B=1..64`), and `PinnedAsyncSkillLRUCache` (`<= 192 MiB`) |
| `src/jubilee_ai/deep_evolution_v6.py`, `authority_override_v6.py`, `stigmergic_multihop_v6.py`, `compact_ood_veto_v6.py`, `reversible_dp_v6.py`, `sleep_cbf_v6.py` | `v6.0.0` *Operation Final Horizon* (Walls 1–6 pure-NumPy engines: Weighted-RMSNorm Conjugate Robes, Stateless Quorum, Authority-Re-Anchored `ceil(m/8)` Override, Co-Fire Band Coloring + Stigmergic Multi-Hop Cascade, Compact Ellipsoids + Dense-Band Veto + Folded Scanner, Two-Ledgers-One-Veil Reversible DP + Salted 37B `ExecWitness`, Continuous-Time 20ms Delayed CBF + Ville Thief Alarm + Two-Sided Dictionary MDL Sleep) |
| `src/jubilee_ai/deep_grassmann_growth_v7.py`, `adhoc_diamond_compose_v7.py`, `autonomous_discovery_blame_v7.py` | `v7.0.0` *Operation Open-World Cognition* (Walls 1–6 pure-NumPy engines) |
| `src/jubilee_ai/omega_optimality_v8.py` | `v8.0.0` *Operation Omega Optimality* (`SegmentMonoidUndoTree`, `audit_lowdin_vs_qr_optimality`, `construct_width3_lattice12_column`, `ChernoffWaldConstantOneRouter`, `ShiryayevRobertsCUSUMDetector`, `ExactORBellmanBlamePlanner` `OPT(200,2)=15`, `TwoWallDelayedPlant`/`DiscreteDelayedPlant` converse razor witnesses, `certify_omega_pareto_frontier`, `OmegaCanonicalLedger`) |
| `src/jubilee_ai/frontier_serving_v9.py`, `frontier_arch_silicon_v9.py`, `frontier_lifecycle_cot_v9.py`, `frontier_scale_api_v9.py` | `v9.0.0` *Operation Frontier Drop-In* (Domains F1–F7) |
| `src/jubilee_ai/planetary_privacy_v10.py`, `planetary_storage_routing_v10.py`, `planetary_generations_v10.py` | `v10.0.0` *Operation Planetary Scale* (`CT1–CT5` + Open Frontiers `V10-D01..V10-D10`: `PrecisionBandedAccrualMechanism`, `RankOneToeplitzJoinLeaveMechanism`, `DiscreteGaussianScaleCalibrator`, `CrossColumnRobustPrivatePool`, `SovereignVsCommonsGate`; `OmittedSiblingBlockAnchorStore`, `TernaryDifferenceCohortTree`, `CanonicalCoveringZeroFNRouter`, `ConeColdWatermarkReplica`, `BalancedTradeClosureAuditor`; `FractionalCoverGenerationalFirewall`, `LinearPortGenerationTransporter`, `CompilationFeasibilityCertifier`) |
| `src/jubilee_ai/integer_retrieval.py`, `chord_index.py`, `ghost_rank.py`, `sparse_rba.py`, `splice_radix.py`, `portico_cell.py` + `csrc/*.{c,h,cu}` | `v10.2`–`v10.3.3` Exact-Integer Continual Memory Stack (`ARGUS`, `CHORD`, `GhostRank`, `RBA`, `SPLICE × PORTICO` with freestanding C99/CUDA kernels & private `0o700` SHA-256-verified native library loading) |
| `lean/` + `LemmaCPlusVerified.lean` | 277 canonical Lean 4.36.0 proof modules (`156` zero-Mathlib standalone = `155` pure `Init` + `1` `Std`, incl. `JubileeChordD01..JubileePorticoD06`, `JubileeV10PlanetaryScaleCapstone.lean`, `V10CrownCores.lean`, `V10D01..D06`, `V10D08..D10`, `JubileeV9FrontierDropInCapstone.lean`, `V9M01..V9M42`, `JubileeOmegaParetoTheorem.lean`, `V8M01..V8M36`, `JubileeV7Capstone.lean`..`JubileeV1Capstone.lean`, `JubileeUnificationM1M5.lean`, `JubileeCrossProofVerified.lean`, plus `121` Mathlib-backed modules incl. `V10D07GaussianDPCalculus.lean` & `JubileeAnalyticFoundationsVerified.lean`; full list in `PROOFS_INDEX.md`) |
| `tests/` | Offline unit, contract, `MW-E4`/`MW-E5`, `M1–M5` unification, 7-Law Algebraic Armor, `v2.0–v10.3.3` hardening, native C99 regressions, Sprint-5 mutation gates, Sprint-7 dual-frontier gate, and 15-Breaker (`B01`–`B15`) red-team regression tests across 57 modules (`384` tests) |
| `benchmarks/` | Preregistered live-GPU harnesses (`v1.0–v10.0` incl. `run_p1_p4_modal.py`, `run_v60_final_horizon_modal.py`..`run_v100_planetary_scale_modal.py`) + archived signed NVIDIA A100 receipts (`wave1_outputs/`..`wave4_v2_outputs/`, `v4_gpu_outputs/`..`v10_gpu_outputs/`) and `v3_gpu_outputs/` local summaries |
| `README.md`, `ARCHITECTURE.md`, `WHITEPAPER.md`, `AGENCY_BRIEF.md`, `DEPLOYMENT_SECURITY.md` | Release documentation, traceability map, whitepaper, agency brief, and NVIDIA MIG isolation guide |

---

## 3. Essential Commands

Run all commands from the package root (`jubilee_v2_engine/`).

```bash
# Full offline test suite (384 tests across 57 modules; zero GPU/network)
PYTHONPATH=src python -O -B -m unittest discover -s tests -v

# Fast targeted suites (run first when iterating)
python -B -m unittest tests.test_maxwell_mw_e4 tests.test_unification_m1_m5 tests.test_adversarial_redteam_hardening tests.test_algebraic_armor_b01_b13_b15 tests.test_breaker12_empirical_and_receipt_fixes -v
python -B -m unittest tests.test_sr47_certification_and_release tests.test_hot_eq_cold_contracts -v

# Syntax check after edits
python -B -m py_compile src/jubilee_ai/*.py

# CLI self-tests & receipt checks (exit 0: audit self-test -> status="PASS"; planetary-audit -> 5/5 PASS; verify -> payload.all_planes_passed=true; demo -> text; receipt audit -> verdict="ACCEPT")
PYTHONPATH=src python -m jubilee_ai.cli audit
PYTHONPATH=src python -m jubilee_ai.cli planetary-audit
PYTHONPATH=src python -m jubilee_ai.cli verify
PYTHONPATH=src python -m jubilee_ai.cli demo
# Archived v2.1.0 A100 Wave 4 & Wave 3 Ed25519 receipt verification (pass `--verify-kernel-sha` ONLY when auditing a receipt recorded against the current `engine_source_tree_sha256`!):
PYTHONPATH=src python -m jubilee_ai.cli audit --receipt benchmarks/wave4_v2_outputs/wave4_v2_receipt.json --manifest benchmarks/wave4_v2_outputs/wave4_v2_manifest.json --public-key-hex 0fa7c895559e59384757ec236ac7231ede189ae2e1a7571b4eb3cbd5716e7ae1 --require-live-gpu --require-complete-stages --require-kill-bars-passed
PYTHONPATH=src python -m jubilee_ai.cli audit --receipt benchmarks/wave3_v2_outputs/wave3_v2_receipt.json --manifest benchmarks/wave3_v2_outputs/wave3_v2_manifest.json --public-key-hex 245ee62403e989556adf38f293a96bf34a009d2e50367503e2a95e1c18620dbd --require-live-gpu --require-complete-stages --require-kill-bars-passed

# Example zero-Mathlib standalone Lean 4.36.0 smoke checks (full 156-standalone + 121-Mathlib inventory in PROOFS_INDEX.md & .github/workflows/ci.yml):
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
lean -DwarningAsError=true lean/ConflictArbitrationVerified.lean
lean -DwarningAsError=true lean/JubileeExecWitnessVerifier.lean
lean -DwarningAsError=true lean/V6ConsentedEpochEvolution.lean
lean -DwarningAsError=true lean/JubileeV5Capstone.lean
lean -DwarningAsError=true lean/JubileeV4Capstone.lean
lean -DwarningAsError=true lean/JubileeV3Capstone.lean
lean -DwarningAsError=true lean/JubileeV2Capstone.lean
lean -DwarningAsError=true lean/JubileeV1Capstone.lean
lean -DwarningAsError=true lean/JubileeUnificationM1M5.lean
lean -DwarningAsError=true lean/JubileeCrossProofVerified.lean
lean -DwarningAsError=true lean/JubileeAlgebraicArmor.lean
lean -DwarningAsError=true lean/SR47SiliconCertification.lean

# Build & validate PEP 517 release artifacts
python -m build --sdist --wheel --outdir dist
twine check --strict dist/*
```

*(Note: All 121 canonical Mathlib-backed Lean files—120 in `lean/` plus root `LemmaCPlusVerified.lean`—listed in `PROOFS_INDEX.md` and `.github/workflows/ci.yml` must be checked via `lake env lean -DwarningAsError=true <file>` inside a Lean 4.36.0 + Mathlib Lake workspace.)*

---

## 4. Non-Negotiable Architectural Invariants (Automatic Reject If Broken)

1. **Two-World Split (`D_audit ->> D_serve`):** Never leak tombstones, excised skill IDs, or `RootCredential.secret_key` into `D_serve` manifests, slot payloads, or inference workers. Sticky `C*` tombstones are strictly monotonic (`remove-wins`).
2. **Strict Own-Route Locality (`DelSHA == 0`, `Hot == Cold`, `k!` Order Invariance):** Enrolling or excising any revocable skill MUST NOT refit or perturb any surviving skill. Cross-task statistical transfer may enter **only** via immutable Epoch-0 Class-W prior shrinkage (`Shrink`), never mutable cross-revocable coupling (Wall 4).
3. **6-Lane Safety Dominance & Cancellative Veto Counting:** `SAFETY` unconditionally overrides `CONTENT`, `DOMAIN`, `FORMAT`, `STYLE`, and `TOOL`. Overlapping safety vetoes MUST be tracked with cancellative $(\mathbb{N}, +)$ counts, never a single boolean OR.
4. **Exact Integer Accumulation Before Single RNE Rounding:** Preserve exact integer lattices in Bareiss Z-Gram (`2^-8`), `ExactCompositionalBank` / `GESB-Z` (`2^-12` / `2^-16`), and `MW-E4` 5-lazy-limb `int64` (`K <= 127` wrap-safety guard). Reject `NaN`/`Inf` and `int64` overflows fail-closed (`ValueError`) — never allow silent `NaN -> INT64_MIN` casts.
5. **Prompt-7 Cross-Track Guards:**
   - Trunk layers `0..l*` (`l* = 19` on 28L `Qwen2.5-7B`) remain bit-frozen during deep LoRA / `GESB-Z` updates.
   - Routing feature extraction ALWAYS executes with all adapter/LoRA hooks closed on untouched frozen `BASE`.
   - `SINGLE_RECORD_GDPR_EXACT_A2` skills are cryptographically blocked from `LifelongSleepEngine` consolidation into Class-W.
6. **Fail-Closed Discipline & Deductive Constraints:**
   - Ambiguous/conflicting role parses (including arrow syntax `->`/`=>`/`→`), OOD queries, forged consent tokens, unframed/rollback WAL commits (`new_epoch < committed_epoch`), and `ABSTAIN_TOKEN`/bool-smuggled live receipts MUST fail closed.
   - Do **not** add heuristic predictive cliff probes (`K-B5` refutation); enforce deductive `p4` QR-SVD spectral caps and `Lemma C+` certificates.

---

## 5. Known Gotchas & Hard-Won Pitfalls

- **BPE Leading-Space Verbalizer Collapse:** Tokenizing `" 1".." 5"` on Qwen/Llama BPE collapses all classes onto the space token ID (`220`). Always resolve verbalizers through `resolve_distinct_verbalizer_token_ids()`.
- **`transformers` v4 vs v5 `DynamicCache`:** `transformers >= 5.x` stores KV tensors in `cache.layers[i].keys/.values` rather than `key_cache/value_cache`. Always use `_hf_past_to_numpy_layers()` / `_numpy_layers_to_hf_past()`.
- **Trunk Freeze Dtype Consistency:** `LifelongSleepEngine.verify_trunk_bit_frozen()` casts to `np.float64` before hashing so `float32` and `float64` callers hash identically.
- **Gauge-Unbalanced LoRA Quantization:** `compile_p4_certified_quantized_lora_module()` applies Frobenius gauge balancing `(B/s) @ (s*A) == B @ A` before dyadic `int8` quantization; preserve this step when touching LoRA compilation.
- **Release Hygiene Test Assertions:** `tests/test_sr47_certification_and_release.py::test_release_hygiene_apache2_license_pyproject_v21_mig_guide_and_ci` asserts required fields and substrings in `LICENSE`, `NOTICE`, `pyproject.toml`, `lakefile.toml`, `DEPLOYMENT_SECURITY.md`, and `.github/workflows/ci.yml`.
- **License & Scripture Notice:** Never alter or delete the Apache-2.0 License, `NOTICE`, or the Biblica NIV Scripture copyright exclusion in `LICENSE`, `NOTICE`, or `README.md`.

---

## 6. Epistemic Honesty & PR Verification Checklist

- Tag claims accurately: `[PROVED in Lean 4]`, `[EMPIRICAL on Silicon]`, `[OBSTRUCTION]`, `[DESIGN SPEC]`, or `[UNMEASURED - ABSTAIN]`.
- **Never** fabricate GPU latency, accuracy, or NVML energy numbers; emit `ABSTAIN_TOKEN` (`"[UNMEASURED - ABSTAIN]"`) when unmeasured.
- **Never** claim `0`-bit software-only GPU L2 confidentiality (`C.7` requires NVIDIA MIG for disjoint spatial L2/DRAM partitions, or dedicated physical GPUs/hosts with fixed clocks wherever shared DVFS/power/PCIe package channels are in scope).
- **Never** commit personal paths (`C:\Users\...`), API keys, tokens, or `.env` files.
- Before finishing any code change:
  1. Run targeted unit tests + full `python -B -m unittest discover -s tests -v` (`0` failures).
  2. Re-compile any modified `.lean` file with `-DwarningAsError=true` and confirm `#print axioms` contains zero `sorryAx` and zero custom axioms.
  3. Confirm zero unintended edits outside the active repository root.
