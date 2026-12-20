# Jubilee AI (`jubilee_ai` v10.3.3) — Complete Lean 4.36.0 Formal Proof Index

Every module below compiles cleanly under **Lean 4.36.0 (`-DwarningAsError=true`)** with **zero `sorry`**, **zero custom `axiom`**, **zero `native_decide`**, and **zero `implemented_by`**. *(Lean modules use standard Lean kernel axioms `propext`, `Classical.choice`, and `Quot.sound` where required, and certify abstract algebraic and numeric contract cores rather than verified Python/CUDA extraction. In `v10.3.2`–`v10.3.3`, `JubileeAlgebraicArmor.lean`, `V5M33AnchoredExecWitnessV4.lean`, `V9M01LayerCutRadixPDFence.lean`, and `V9M40StreamLeaseAndControlPlaneDigest.lean` were hardened to trace-pinned collision-extraction statements—eliminating vacuous global finite-hash injectivity hypotheses.)*

## Executive Census

| Corpus Tier | Modules | Backends | Public Theorems | Total Theorems (incl. `private`) |
|---|---:|---|---:|---:|
| **Canonical Core (`lean/` + `LemmaCPlusVerified.lean`)** | **277** | 155 Pure `Init` + 1 `Std` (156 zero-Mathlib standalone) + 121 Mathlib | **11,299** | **11,934** |
| Research Companions (`research/`) | 4 | 3 Standalone + 1 Mathlib | 116 | 116 |
| **Combined Repository Total** | **281** | **159 Standalone + 122 Mathlib** | **11,415** | **12,050** |

> *Census convention note (`W11-A74-R3-F10` / `C03-15` / `C04-18`):* The table counts ASCII line-leading `theorem`/`lemma` declarations locked by `tests/test_unification_m1_m5.py::test_08` (**11,299 / 11,934** canonical across `277` modules; **11,415 / 12,050** combined across `281` modules). Counting Unicode identifiers adds `1` line-leading declaration (`theorem θ2_generic` in `V9M11RoPECentralizerPhaseRobes.lean` → **11,300 / 11,935** canonical, **11,416 / 12,051** combined). Including `32` non-private inline-attributed `@[simp]`/`@[attr]` declarations plus `1` private inline declaration (`avgK` in `V8M28LordenPollakConstantOne.lean`) yields inclusive counts of **11,331 / 11,967** ASCII (**11,332 / 11,968** Unicode) canonical and **11,447 / 12,083** ASCII (**11,448 / 12,084** Unicode) combined.

### Quick Verification Commands

```bash
# Zero-Mathlib capstones & v10.0-v10.3 additions (run anywhere with Lean 4.36.0 — no Mathlib download required):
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

# Full 277-module canonical build (156 standalone + 121 Mathlib via pinned lakefile.toml):
lake exe cache get && lake build
```

---

## v10.2–v10.3 Exact-Integer Continual Memory Stack (`D01`–`D06`: 6 modules · 119 public / 119 total)

| # | Module | Backend | Public | Total |
|---:|---|---|---:|---:|
| 1 | [`lean/JubileeChordD01.lean`](lean/JubileeChordD01.lean) | Pure `Init` | 22 | 22 |
| 2 | [`lean/JubileeGhostRankD02.lean`](lean/JubileeGhostRankD02.lean) | Pure `Init` | 14 | 14 |
| 3 | [`lean/JubileeRbaD03.lean`](lean/JubileeRbaD03.lean) | Pure `Init` | 13 | 13 |
| 4 | [`lean/JubileeArgusD04.lean`](lean/JubileeArgusD04.lean) | Pure `Init` | 40 | 40 |
| 5 | [`lean/JubileeSpliceD05.lean`](lean/JubileeSpliceD05.lean) | Pure `Init` | 14 | 14 |
| 6 | [`lean/JubileePorticoD06.lean`](lean/JubileePorticoD06.lean) | Pure `Init` | 16 | 16 |

---

## v10.0 Operation Planetary Scale (CT1–CT5 + Open Frontiers D01–D10 + Grand Capstone: 12 modules · 467 public / 518 total)

| # | Module | Backend | Public | Total |
|---:|---|---|---:|---:|
| 1 | [`lean/V10CrownCores.lean`](lean/V10CrownCores.lean) | Pure `Init` | 33 | 33 |
| 2 | [`lean/V10D01ExactSharingStorageBound.lean`](lean/V10D01ExactSharingStorageBound.lean) | Pure `Init` | 39 | 39 |
| 3 | [`lean/V10D02CanonicalRoutingExactnessTax.lean`](lean/V10D02CanonicalRoutingExactnessTax.lean) | Pure `Init` | 41 | 49 |
| 4 | [`lean/V10D03OptimalJoinLeaveFactorisation.lean`](lean/V10D03OptimalJoinLeaveFactorisation.lean) | Pure `Init` | 21 | 36 |
| 5 | [`lean/V10D04QuantitativeCompilationTheorem.lean`](lean/V10D04QuantitativeCompilationTheorem.lean) | Pure `Init` | 35 | 35 |
| 6 | [`lean/V10D05SecondOrderRiskDiscreteGaussian.lean`](lean/V10D05SecondOrderRiskDiscreteGaussian.lean) | Pure `Init` | 33 | 33 |
| 7 | [`lean/V10D06RobustPrivateRevocablePooling.lean`](lean/V10D06RobustPrivateRevocablePooling.lean) | Pure `Init` | 37 | 37 |
| 8 | [`lean/V10D07GaussianDPCalculus.lean`](lean/V10D07GaussianDPCalculus.lean) | Mathlib | 67 | 95 |
| 9 | [`lean/V10D08UniversalTwoWorldFactorisation.lean`](lean/V10D08UniversalTwoWorldFactorisation.lean) | Pure `Init` | 73 | 73 |
| 10 | [`lean/V10D09PostDeletionAccrualFrontier.lean`](lean/V10D09PostDeletionAccrualFrontier.lean) | Pure `Init` | 29 | 29 |
| 11 | [`lean/V10D10InputPrivateGenerationalFirewall.lean`](lean/V10D10InputPrivateGenerationalFirewall.lean) | Pure `Init` | 34 | 34 |
| 12 | [`lean/JubileeV10PlanetaryScaleCapstone.lean`](lean/JubileeV10PlanetaryScaleCapstone.lean) | Pure `Init` | 25 | 25 |

---

## v9.0 Operation Frontier Drop-In (Domains F1–F7 + Grand Capstone: 43 modules · 1,990 public / 2,160 total)

| # | Module | Backend | Public | Total |
|---:|---|---|---:|---:|
| 1 | [`lean/V9M01LayerCutRadixPDFence.lean`](lean/V9M01LayerCutRadixPDFence.lean) | Pure `Init` | 64 | 64 |
| 2 | [`lean/V9M02ChunkedPrefillLeaseRCU.lean`](lean/V9M02ChunkedPrefillLeaseRCU.lean) | Pure `Init` | 39 | 46 |
| 3 | [`lean/V9M03StaticGraphSentinelSGMV.lean`](lean/V9M03StaticGraphSentinelSGMV.lean) | Pure `Init` | 51 | 51 |
| 4 | [`lean/V9M04PinnedAttentionDeterminismWall.lean`](lean/V9M04PinnedAttentionDeterminismWall.lean) | Pure `Init` | 40 | 64 |
| 5 | [`lean/V9M05LongContextWindowMaxTiledSGMV.lean`](lean/V9M05LongContextWindowMaxTiledSGMV.lean) | Mathlib | 52 | 52 |
| 6 | [`lean/V9M06CausalFP8KVScaleInvariance.lean`](lean/V9M06CausalFP8KVScaleInvariance.lean) | Pure `Init` | 38 | 38 |
| 7 | [`lean/V9M07MoEStackRouteMarginEnvelope.lean`](lean/V9M07MoEStackRouteMarginEnvelope.lean) | Mathlib | 33 | 33 |
| 8 | [`lean/V9M08DroplessMoETenantIsolation.lean`](lean/V9M08DroplessMoETenantIsolation.lean) | Mathlib | 35 | 49 |
| 9 | [`lean/V9M09MLAAbsorptionCacheLocus.lean`](lean/V9M09MLAAbsorptionCacheLocus.lean) | Mathlib | 56 | 56 |
| 10 | [`lean/V9M10HybridSSMConv1DReplayBound.lean`](lean/V9M10HybridSSMConv1DReplayBound.lean) | Mathlib | 40 | 48 |
| 11 | [`lean/V9M11RoPECentralizerPhaseRobes.lean`](lean/V9M11RoPECentralizerPhaseRobes.lean) | Mathlib | 61 | 61 |
| 12 | [`lean/V9M12MultimodalEllipsoidQKNorm.lean`](lean/V9M12MultimodalEllipsoidQKNorm.lean) | Mathlib | 32 | 69 |
| 13 | [`lean/V9M13FrontierFormatWireMinimax.lean`](lean/V9M13FrontierFormatWireMinimax.lean) | Pure `Init` | 72 | 72 |
| 14 | [`lean/V9M14MicroscalingMXFP4Isolation.lean`](lean/V9M14MicroscalingMXFP4Isolation.lean) | Mathlib | 38 | 38 |
| 15 | [`lean/V9M15QuantizeBeforeReduceTPSGMV.lean`](lean/V9M15QuantizeBeforeReduceTPSGMV.lean) | Pure `Init` | 41 | 41 |
| 16 | [`lean/V9M16TPLocalConjugateRobes.lean`](lean/V9M16TPLocalConjugateRobes.lean) | Mathlib | 51 | 51 |
| 17 | [`lean/V9M17SpecDecodeCurvatureSync.lean`](lean/V9M17SpecDecodeCurvatureSync.lean) | Mathlib | 46 | 46 |
| 18 | [`lean/V9M18SpecTreeTransactionalAndEPPP.lean`](lean/V9M18SpecTreeTransactionalAndEPPP.lean) | Pure `Init` | 59 | 65 |
| 19 | [`lean/V9M19DualWoodburyCompileHierarchy.lean`](lean/V9M19DualWoodburyCompileHierarchy.lean) | Mathlib | 44 | 44 |
| 20 | [`lean/V9M20FewShotSinkOrthogonalCap.lean`](lean/V9M20FewShotSinkOrthogonalCap.lean) | Mathlib | 51 | 51 |
| 21 | [`lean/V9M21LongCoTSpanSparseDepthWall.lean`](lean/V9M21LongCoTSpanSparseDepthWall.lean) | Mathlib | 60 | 64 |
| 22 | [`lean/V9M22ExogenousCoTLoopGovernor.lean`](lean/V9M22ExogenousCoTLoopGovernor.lean) | Mathlib | 42 | 44 |
| 23 | [`lean/V9M23GrammarProjectedLockSafety.lean`](lean/V9M23GrammarProjectedLockSafety.lean) | Mathlib | 48 | 48 |
| 24 | [`lean/V9M24AgenticToolFenceAndBPE.lean`](lean/V9M24AgenticToolFenceAndBPE.lean) | Mathlib | 35 | 40 |
| 25 | [`lean/V9M25CrossTrunkDAuditMigration.lean`](lean/V9M25CrossTrunkDAuditMigration.lean) | Pure `Init` | 30 | 30 |
| 26 | [`lean/V9M26ByteCanonicalTokenizerCStar.lean`](lean/V9M26ByteCanonicalTokenizerCStar.lean) | Mathlib | 34 | 48 |
| 27 | [`lean/V9M27WitnessDistillationGRPOFence.lean`](lean/V9M27WitnessDistillationGRPOFence.lean) | Pure `Init` | 40 | 40 |
| 28 | [`lean/V9M28RLVRHomotopyTrustRegion.lean`](lean/V9M28RLVRHomotopyTrustRegion.lean) | Mathlib | 37 | 47 |
| 29 | [`lean/V9M29RankCalibratedOODDriftGate.lean`](lean/V9M29RankCalibratedOODDriftGate.lean) | Pure `Init` | 47 | 47 |
| 30 | [`lean/V9M30ScaleFreeLexicographicSafety.lean`](lean/V9M30ScaleFreeLexicographicSafety.lean) | Mathlib | 37 | 45 |
| 31 | [`lean/V9M31PerRowSymL1QuotaSGMV.lean`](lean/V9M31PerRowSymL1QuotaSGMV.lean) | Pure `Init` | 71 | 71 |
| 32 | [`lean/V9M32PartitionedLRUTimingChannel.lean`](lean/V9M32PartitionedLRUTimingChannel.lean) | Mathlib | 63 | 63 |
| 33 | [`lean/V9M33TwoTierScopedPrefixKVCache.lean`](lean/V9M33TwoTierScopedPrefixKVCache.lean) | Pure `Init` | 55 | 55 |
| 34 | [`lean/V9M34GeoReplicatedTombstoneLease.lean`](lean/V9M34GeoReplicatedTombstoneLease.lean) | Mathlib | 37 | 39 |
| 35 | [`lean/V9M35IndividualRenyiAndWatermarkCStar.lean`](lean/V9M35IndividualRenyiAndWatermarkCStar.lean) | Pure `Init` | 59 | 59 |
| 36 | [`lean/V9M36CertifiedK1MBucketRouting.lean`](lean/V9M36CertifiedK1MBucketRouting.lean) | Mathlib | 38 | 38 |
| 37 | [`lean/V9M37CapabilityLatticeTopKIdent.lean`](lean/V9M37CapabilityLatticeTopKIdent.lean) | Pure `Init` | 62 | 62 |
| 38 | [`lean/V9M38UpstreamCanaryDriftCUSUM.lean`](lean/V9M38UpstreamCanaryDriftCUSUM.lean) | Pure `Init` | 41 | 58 |
| 39 | [`lean/V9M39StreamingSSELookaheadMinimax.lean`](lean/V9M39StreamingSSELookaheadMinimax.lean) | Pure `Init` | 57 | 57 |
| 40 | [`lean/V9M40StreamLeaseAndControlPlaneDigest.lean`](lean/V9M40StreamLeaseAndControlPlaneDigest.lean) | Pure `Init` | 37 | 45 |
| 41 | [`lean/V9M41StatelessAutoIngestQuotient.lean`](lean/V9M41StatelessAutoIngestQuotient.lean) | Pure `Init` | 41 | 41 |
| 42 | [`lean/V9M42EvalToProdAuditGate.lean`](lean/V9M42EvalToProdAuditGate.lean) | Mathlib | 47 | 51 |
| 43 | [`lean/JubileeV9FrontierDropInCapstone.lean`](lean/JubileeV9FrontierDropInCapstone.lean) | Pure `Init` | 29 | 29 |

---

## v8.0 Operation Omega Optimality (Pillars Ω-1..Ω-6 + Grand Capstone: 37 modules · 1,804 public / 1,871 total)

| # | Module | Backend | Public | Total |
|---:|---|---|---:|---:|
| 1 | [`lean/V8M01RevCLUniversalEndpoints.lean`](lean/V8M01RevCLUniversalEndpoints.lean) | Pure `Init` | 61 | 61 |
| 2 | [`lean/V8M02StickyTombstoneQuotient.lean`](lean/V8M02StickyTombstoneQuotient.lean) | Pure `Init` | 49 | 49 |
| 3 | [`lean/V8M03AggregateCellDebitIff.lean`](lean/V8M03AggregateCellDebitIff.lean) | Pure `Init` | 29 | 29 |
| 4 | [`lean/V8M04OrderedTreeRecordBudget.lean`](lean/V8M04OrderedTreeRecordBudget.lean) | Pure `Init` | 48 | 48 |
| 5 | [`lean/V8M05MonoidWordClassSeparation.lean`](lean/V8M05MonoidWordClassSeparation.lean) | Pure `Init` | 44 | 44 |
| 6 | [`lean/V8M06RawSuffixProbeAndLift.lean`](lean/V8M06RawSuffixProbeAndLift.lean) | Pure `Init` | 38 | 38 |
| 7 | [`lean/V8M07WeylQuadraticProjector.lean`](lean/V8M07WeylQuadraticProjector.lean) | Mathlib | 51 | 51 |
| 8 | [`lean/V8M08AffineLedgerRankFloor.lean`](lean/V8M08AffineLedgerRankFloor.lean) | Mathlib | 41 | 41 |
| 9 | [`lean/V8M09FanHoffmanLowdinUnique.lean`](lean/V8M09FanHoffmanLowdinUnique.lean) | Mathlib | 50 | 50 |
| 10 | [`lean/V8M10QrEqualityAndRegret.lean`](lean/V8M10QrEqualityAndRegret.lean) | Mathlib | 49 | 49 |
| 11 | [`lean/V8M11EqualNormRingWidthFloor.lean`](lean/V8M11EqualNormRingWidthFloor.lean) | Mathlib | 80 | 83 |
| 12 | [`lean/V8M12CyclicCapacityOrderedSpline.lean`](lean/V8M12CyclicCapacityOrderedSpline.lean) | Mathlib | 48 | 49 |
| 13 | [`lean/V8M13ConstantOneWaldConverse.lean`](lean/V8M13ConstantOneWaldConverse.lean) | Mathlib | 30 | 30 |
| 14 | [`lean/V8M14ControlledMaxminSaturation.lean`](lean/V8M14ControlledMaxminSaturation.lean) | Mathlib | 69 | 70 |
| 15 | [`lean/V8M15ChernoffTwoPhaseLimit.lean`](lean/V8M15ChernoffTwoPhaseLimit.lean) | Mathlib | 60 | 60 |
| 16 | [`lean/V8M16OccurrenceChromaticExact.lean`](lean/V8M16OccurrenceChromaticExact.lean) | Mathlib | 50 | 50 |
| 17 | [`lean/V8M17AsymmetricConfirmRouter.lean`](lean/V8M17AsymmetricConfirmRouter.lean) | Mathlib | 20 | 20 |
| 18 | [`lean/V8M18AdaptivePortSwapMITM.lean`](lean/V8M18AdaptivePortSwapMITM.lean) | Mathlib | 51 | 51 |
| 19 | [`lean/V8M19FanoGrassmannSignPacking.lean`](lean/V8M19FanoGrassmannSignPacking.lean) | Mathlib | 62 | 62 |
| 20 | [`lean/V8M20TiltedStarPrivateMinimax.lean`](lean/V8M20TiltedStarPrivateMinimax.lean) | Mathlib | 72 | 81 |
| 21 | [`lean/V8M21GaussianBlackwellExact.lean`](lean/V8M21GaussianBlackwellExact.lean) | Mathlib | 48 | 48 |
| 22 | [`lean/V8M22LatticeVsGaussianSeparation.lean`](lean/V8M22LatticeVsGaussianSeparation.lean) | Mathlib | 72 | 72 |
| 23 | [`lean/V8M23ShannonZeroBitSaltFloor.lean`](lean/V8M23ShannonZeroBitSaltFloor.lean) | Mathlib | 38 | 38 |
| 24 | [`lean/V8M24PublicWireReleaseGate.lean`](lean/V8M24PublicWireReleaseGate.lean) | Mathlib | 47 | 50 |
| 25 | [`lean/V8M25RamdasRufFiniteAdmissible.lean`](lean/V8M25RamdasRufFiniteAdmissible.lean) | Pure `Init` | 38 | 38 |
| 26 | [`lean/V8M26MeasureEnvelopeAndRigidity.lean`](lean/V8M26MeasureEnvelopeAndRigidity.lean) | Mathlib | 48 | 48 |
| 27 | [`lean/V8M27RenewalArlAndHorizonPrice.lean`](lean/V8M27RenewalArlAndHorizonPrice.lean) | Mathlib | 52 | 52 |
| 28 | [`lean/V8M28LordenPollakConstantOne.lean`](lean/V8M28LordenPollakConstantOne.lean) | Mathlib | 58 | 84 |
| 29 | [`lean/V8M29ExactOrBellmanOpt200.lean`](lean/V8M29ExactOrBellmanOpt200.lean) | Pure `Init` | 51 | 51 |
| 30 | [`lean/V8M30FiveBandPairAndMaxPlusScan.lean`](lean/V8M30FiveBandPairAndMaxPlusScan.lean) | Pure `Init` | 56 | 56 |
| 31 | [`lean/V8M31DiscreteDelayedViability.lean`](lean/V8M31DiscreteDelayedViability.lean) | Pure `Init` | 57 | 57 |
| 32 | [`lean/V8M32ContinuousTwoWallKernel.lean`](lean/V8M32ContinuousTwoWallKernel.lean) | Mathlib | 31 | 49 |
| 33 | [`lean/V8M33Wire294AndDistortionCert.lean`](lean/V8M33Wire294AndDistortionCert.lean) | Pure `Init` | 28 | 28 |
| 34 | [`lean/V8M34KraftShannonSleepRigidity.lean`](lean/V8M34KraftShannonSleepRigidity.lean) | Mathlib | 31 | 37 |
| 35 | [`lean/V8M35SevenAxisTraceBinding.lean`](lean/V8M35SevenAxisTraceBinding.lean) | Pure `Init` | 80 | 80 |
| 36 | [`lean/V8M36OmegaParetoAndFourEscapes.lean`](lean/V8M36OmegaParetoAndFourEscapes.lean) | Mathlib | 36 | 36 |
| 37 | [`lean/JubileeOmegaParetoTheorem.lean`](lean/JubileeOmegaParetoTheorem.lean) | Pure `Init` | 31 | 31 |

---

## v7.0 Operation Open-World Cognition (Walls 1–6 + Capstone: 37 modules · 1,880 public / 1,910 total)

| # | Module | Backend | Public | Total |
|---:|---|---|---:|---:|
| 1 | [`lean/V7M01ColumnDebitAndLocalObjective.lean`](lean/V7M01ColumnDebitAndLocalObjective.lean) | Pure `Init` | 32 | 32 |
| 2 | [`lean/V7M02CanonicalColumnBytes.lean`](lean/V7M02CanonicalColumnBytes.lean) | Pure `Init` | 50 | 50 |
| 3 | [`lean/V7M03ConvexRingDepthCeiling.lean`](lean/V7M03ConvexRingDepthCeiling.lean) | Mathlib | 57 | 57 |
| 4 | [`lean/V7M04OrderedPanelDyadicFold.lean`](lean/V7M04OrderedPanelDyadicFold.lean) | Mathlib | 48 | 65 |
| 5 | [`lean/V7M05GradientFiberRepairFloor.lean`](lean/V7M05GradientFiberRepairFloor.lean) | Pure `Init` | 42 | 42 |
| 6 | [`lean/V7M06MarginTransferAndShattering.lean`](lean/V7M06MarginTransferAndShattering.lean) | Mathlib | 47 | 47 |
| 7 | [`lean/V7M07InwardProjectorLedger.lean`](lean/V7M07InwardProjectorLedger.lean) | Mathlib | 36 | 36 |
| 8 | [`lean/V7M08ChordalFrechetSpectralCut.lean`](lean/V7M08ChordalFrechetSpectralCut.lean) | Mathlib | 66 | 66 |
| 9 | [`lean/V7M09SubspaceDavisKahanWeyl.lean`](lean/V7M09SubspaceDavisKahanWeyl.lean) | Mathlib | 36 | 36 |
| 10 | [`lean/V7M10PrivateGrassmannPhaseLaw.lean`](lean/V7M10PrivateGrassmannPhaseLaw.lean) | Mathlib | 64 | 64 |
| 11 | [`lean/V7M11LoewdinPermEquivariantGuard.lean`](lean/V7M11LoewdinPermEquivariantGuard.lean) | Mathlib | 35 | 35 |
| 12 | [`lean/V7M12StackedKLoRAEnvelope.lean`](lean/V7M12StackedKLoRAEnvelope.lean) | Mathlib | 46 | 46 |
| 13 | [`lean/V7M13EllipsoidConeInverseIndex.lean`](lean/V7M13EllipsoidConeInverseIndex.lean) | Pure `Init` | 52 | 52 |
| 14 | [`lean/V7M14CanonicalMitmPlanner.lean`](lean/V7M14CanonicalMitmPlanner.lean) | Pure `Init` | 66 | 66 |
| 15 | [`lean/V7M15UntypedCollisionLowerBound.lean`](lean/V7M15UntypedCollisionLowerBound.lean) | Pure `Init` | 48 | 48 |
| 16 | [`lean/V7M16EphemeralDagBatchChase.lean`](lean/V7M16EphemeralDagBatchChase.lean) | Pure `Init` | 36 | 36 |
| 17 | [`lean/V7M17FunctionalOverlayChurn.lean`](lean/V7M17FunctionalOverlayChurn.lean) | Pure `Init` | 35 | 35 |
| 18 | [`lean/V7M18TraceTaintRippleSnapback.lean`](lean/V7M18TraceTaintRippleSnapback.lean) | Pure `Init` | 43 | 43 |
| 19 | [`lean/V7M19ScopeAntichainCoverage.lean`](lean/V7M19ScopeAntichainCoverage.lean) | Pure `Init` | 56 | 56 |
| 20 | [`lean/V7M20BisectingMenuMinimax.lean`](lean/V7M20BisectingMenuMinimax.lean) | Pure `Init` | 49 | 49 |
| 21 | [`lean/V7M21ExpectedDepthKraftHuffman.lean`](lean/V7M21ExpectedDepthKraftHuffman.lean) | Mathlib | 46 | 46 |
| 22 | [`lean/V7M22NoisyMWayParityWald.lean`](lean/V7M22NoisyMWayParityWald.lean) | Mathlib | 78 | 78 |
| 23 | [`lean/V7M23NullCertificateSafetyShield.lean`](lean/V7M23NullCertificateSafetyShield.lean) | Pure `Init` | 53 | 53 |
| 24 | [`lean/V7M24BitmaskAdmissionRecut.lean`](lean/V7M24BitmaskAdmissionRecut.lean) | Pure `Init` | 52 | 52 |
| 25 | [`lean/V7M25MDLVilleBridgeAnytime.lean`](lean/V7M25MDLVilleBridgeAnytime.lean) | Mathlib | 44 | 47 |
| 26 | [`lean/V7M26BoundedNurseryKraftQuota.lean`](lean/V7M26BoundedNurseryKraftQuota.lean) | Pure `Init` | 59 | 59 |
| 27 | [`lean/V7M27WaldDelaySandwich.lean`](lean/V7M27WaldDelaySandwich.lean) | Mathlib | 75 | 75 |
| 28 | [`lean/V7M28LateChangeHorizonObstruction.lean`](lean/V7M28LateChangeHorizonObstruction.lean) | Mathlib | 65 | 65 |
| 29 | [`lean/V7M29MonotoneUnbirthGuard.lean`](lean/V7M29MonotoneUnbirthGuard.lean) | Pure `Init` | 45 | 45 |
| 30 | [`lean/V7M30InterleavedLedgerPrefixScan.lean`](lean/V7M30InterleavedLedgerPrefixScan.lean) | Pure `Init` | 55 | 59 |
| 31 | [`lean/V7M31WitnessBoundDerivationDAG.lean`](lean/V7M31WitnessBoundDerivationDAG.lean) | Pure `Init` | 51 | 51 |
| 32 | [`lean/V7M32CounterfactualORContract.lean`](lean/V7M32CounterfactualORContract.lean) | Pure `Init` | 43 | 43 |
| 33 | [`lean/V7M33HwangGeneralizedSplitting.lean`](lean/V7M33HwangGeneralizedSplitting.lean) | Pure `Init` | 87 | 87 |
| 34 | [`lean/V7M34OrBellmanAndInteractionFloor.lean`](lean/V7M34OrBellmanAndInteractionFloor.lean) | Pure `Init` | 57 | 57 |
| 35 | [`lean/V7M35SurgicalConeAncestryReplay.lean`](lean/V7M35SurgicalConeAncestryReplay.lean) | Pure `Init` | 53 | 53 |
| 36 | [`lean/V7M36ConfounderBoundaryColdAudit.lean`](lean/V7M36ConfounderBoundaryColdAudit.lean) | Pure `Init` | 42 | 42 |
| 37 | [`lean/JubileeV7Capstone.lean`](lean/JubileeV7Capstone.lean) | Pure `Init` | 31 | 37 |

---

## v6.0 Operation Final Horizon (Walls 1–6 + Capstone: 37 modules · 1,561 public / 1,622 total)

| # | Module | Backend | Public | Total |
|---:|---|---|---:|---:|
| 1 | [`lean/V6M01ConjugateIntertwiner.lean`](lean/V6M01ConjugateIntertwiner.lean) | Mathlib | 84 | 84 |
| 2 | [`lean/V6M02ConjRobeRounding.lean`](lean/V6M02ConjRobeRounding.lean) | Mathlib | 24 | 31 |
| 3 | [`lean/V6M03StatelessQuorumOdometer.lean`](lean/V6M03StatelessQuorumOdometer.lean) | Pure `Init` | 71 | 71 |
| 4 | [`lean/V6M04PublicGraduationNoninterference.lean`](lean/V6M04PublicGraduationNoninterference.lean) | Pure `Init` | 27 | 31 |
| 5 | [`lean/V6M05DeepGateCertificate.lean`](lean/V6M05DeepGateCertificate.lean) | Mathlib | 20 | 20 |
| 6 | [`lean/V6M06SparseDeepReplayGate.lean`](lean/V6M06SparseDeepReplayGate.lean) | Mathlib | 25 | 25 |
| 7 | [`lean/V6M07MulticlassOverrideCost.lean`](lean/V6M07MulticlassOverrideCost.lean) | Mathlib | 36 | 36 |
| 8 | [`lean/V6M08MultiStepOverrideSchedule.lean`](lean/V6M08MultiStepOverrideSchedule.lean) | Mathlib | 35 | 39 |
| 9 | [`lean/V6M09NoisyByzantineQuorum.lean`](lean/V6M09NoisyByzantineQuorum.lean) | Pure `Init` | 29 | 29 |
| 10 | [`lean/V6M10BitemporalAsOfLattice.lean`](lean/V6M10BitemporalAsOfLattice.lean) | Pure `Init` | 24 | 37 |
| 11 | [`lean/V6M11SkipNotMultiplySGMV.lean`](lean/V6M11SkipNotMultiplySGMV.lean) | Pure `Init` | 54 | 54 |
| 12 | [`lean/V6M12SoftQuorumConformal.lean`](lean/V6M12SoftQuorumConformal.lean) | Mathlib | 30 | 31 |
| 13 | [`lean/V6M13CoFireBandColoring.lean`](lean/V6M13CoFireBandColoring.lean) | Mathlib | 32 | 32 |
| 14 | [`lean/V6M14IntegerGateEnvelope.lean`](lean/V6M14IntegerGateEnvelope.lean) | Pure `Init` | 46 | 46 |
| 15 | [`lean/V6M15DescendantReplayStratified.lean`](lean/V6M15DescendantReplayStratified.lean) | Pure `Init` | 43 | 43 |
| 16 | [`lean/V6M16SparseDiamondWaveKernel.lean`](lean/V6M16SparseDiamondWaveKernel.lean) | Pure `Init` | 28 | 47 |
| 17 | [`lean/V6M17LayerDAGLipschitz.lean`](lean/V6M17LayerDAGLipschitz.lean) | Mathlib | 65 | 65 |
| 18 | [`lean/V6M18TransactionalCascadeWitness.lean`](lean/V6M18TransactionalCascadeWitness.lean) | Pure `Init` | 36 | 36 |
| 19 | [`lean/V6M19CompactFrameConformal.lean`](lean/V6M19CompactFrameConformal.lean) | Mathlib | 51 | 51 |
| 20 | [`lean/V6M20DirectedIntervalHinge.lean`](lean/V6M20DirectedIntervalHinge.lean) | Pure `Init` | 45 | 45 |
| 21 | [`lean/V6M21FusionImpossibilityVeto.lean`](lean/V6M21FusionImpossibilityVeto.lean) | Pure `Init` | 71 | 71 |
| 22 | [`lean/V6M22RouterStabilityEpochDrift.lean`](lean/V6M22RouterStabilityEpochDrift.lean) | Mathlib | 36 | 49 |
| 23 | [`lean/V6M23FoldQuotientScanner.lean`](lean/V6M23FoldQuotientScanner.lean) | Pure `Init` | 59 | 59 |
| 24 | [`lean/V6M24SurvivorSnapshotConfluence.lean`](lean/V6M24SurvivorSnapshotConfluence.lean) | Pure `Init` | 34 | 34 |
| 25 | [`lean/V6M25AnalyticGaussianGDP.lean`](lean/V6M25AnalyticGaussianGDP.lean) | Mathlib | 43 | 43 |
| 26 | [`lean/V6M26ClippedJarRidgeSensitivity.lean`](lean/V6M26ClippedJarRidgeSensitivity.lean) | Mathlib | 36 | 36 |
| 27 | [`lean/V6M27DiscreteGaussianProjectedSSRS.lean`](lean/V6M27DiscreteGaussianProjectedSSRS.lean) | Mathlib | 47 | 47 |
| 28 | [`lean/V6M28IndividualRenyiFilter.lean`](lean/V6M28IndividualRenyiFilter.lean) | Mathlib | 36 | 36 |
| 29 | [`lean/V6M29HidingExecWitnessCommit.lean`](lean/V6M29HidingExecWitnessCommit.lean) | Mathlib | 47 | 47 |
| 30 | [`lean/V6M30JointPrivacyUtilityFrontier.lean`](lean/V6M30JointPrivacyUtilityFrontier.lean) | Mathlib | 41 | 41 |
| 31 | [`lean/V6M31SecondOrderDelayJitter.lean`](lean/V6M31SecondOrderDelayJitter.lean) | Mathlib | 38 | 38 |
| 32 | [`lean/V6M32IntervalPredictorTimedBrake.lean`](lean/V6M32IntervalPredictorTimedBrake.lean) | Mathlib | 52 | 52 |
| 33 | [`lean/V6M33VilleEDetectorThiefAlarm.lean`](lean/V6M33VilleEDetectorThiefAlarm.lean) | Mathlib | 55 | 55 |
| 34 | [`lean/V6M34AnchoredDictionarySleepTx.lean`](lean/V6M34AnchoredDictionarySleepTx.lean) | Pure `Init` | 42 | 42 |
| 35 | [`lean/V6M35SharingFrontierELondGate.lean`](lean/V6M35SharingFrontierELondGate.lean) | Mathlib | 50 | 50 |
| 36 | [`lean/V6M36CoupledHybridContactAtlas.lean`](lean/V6M36CoupledHybridContactAtlas.lean) | Mathlib | 40 | 40 |
| 37 | [`lean/JubileeV6Capstone.lean`](lean/JubileeV6Capstone.lean) | Pure `Init` | 29 | 29 |

---

## v5.1–v5.2 / v6.0 Foundation: Executable Lean SHA-256 Witness, Consented Epoch Evolution & P1 Conflict Arbitration (3 modules · 46 public / 48 total)

| # | Module | Backend | Public | Total |
|---:|---|---|---:|---:|
| 1 | [`lean/ConflictArbitrationVerified.lean`](lean/ConflictArbitrationVerified.lean) | Pure `Init` | 25 | 25 |
| 2 | [`lean/JubileeExecWitnessVerifier.lean`](lean/JubileeExecWitnessVerifier.lean) | Pure `Init` | 11 | 11 |
| 3 | [`lean/V6ConsentedEpochEvolution.lean`](lean/V6ConsentedEpochEvolution.lean) | Pure `Init` | 10 | 12 |

## v5.0 Operation Complete Horizon (43 modules · 1,649 public / 1,734 total)

| # | Module | Backend | Public | Total |
|---:|---|---|---:|---:|
| 1 | [`lean/JubileeV5Capstone.lean`](lean/JubileeV5Capstone.lean) | Pure `Init` | 26 | 26 |
| 2 | [`lean/V5M01SufficientStatisticReadShare.lean`](lean/V5M01SufficientStatisticReadShare.lean) | Mathlib | 28 | 28 |
| 3 | [`lean/V5M02ConsentCoverageSupportFilter.lean`](lean/V5M02ConsentCoverageSupportFilter.lean) | Mathlib | 32 | 32 |
| 4 | [`lean/V5M03VersionedTwoTierDirectory.lean`](lean/V5M03VersionedTwoTierDirectory.lean) | Pure `Init` | 30 | 30 |
| 5 | [`lean/V5M04LSiteOrthogonalCascade.lean`](lean/V5M04LSiteOrthogonalCascade.lean) | Mathlib | 31 | 63 |
| 6 | [`lean/V5M05ReflectionBudgetWidthTrigger.lean`](lean/V5M05ReflectionBudgetWidthTrigger.lean) | Mathlib | 42 | 42 |
| 7 | [`lean/V5M06CascadeFixedFormatReplay.lean`](lean/V5M06CascadeFixedFormatReplay.lean) | Pure `Init` | 30 | 30 |
| 8 | [`lean/V5M07KC2ReceiptForensics.lean`](lean/V5M07KC2ReceiptForensics.lean) | Mathlib | 57 | 57 |
| 9 | [`lean/V5M08SoftmaxReadoutTrustRegion.lean`](lean/V5M08SoftmaxReadoutTrustRegion.lean) | Mathlib | 30 | 30 |
| 10 | [`lean/V5M09SupportAtomPostingJoin.lean`](lean/V5M09SupportAtomPostingJoin.lean) | Mathlib | 27 | 27 |
| 11 | [`lean/V5M10ThirdOrderCurvatureController.lean`](lean/V5M10ThirdOrderCurvatureController.lean) | Mathlib | 24 | 49 |
| 12 | [`lean/V5M11EmpiricalBoltDiamondSearch.lean`](lean/V5M11EmpiricalBoltDiamondSearch.lean) | Pure `Init` | 24 | 24 |
| 13 | [`lean/V5M12MultitokenPrefixComposition.lean`](lean/V5M12MultitokenPrefixComposition.lean) | Mathlib | 16 | 20 |
| 14 | [`lean/V5M13BitemporalSupersessionHeap.lean`](lean/V5M13BitemporalSupersessionHeap.lean) | Pure `Init` | 60 | 60 |
| 15 | [`lean/V5M14MonotonicPublicationFence.lean`](lean/V5M14MonotonicPublicationFence.lean) | Pure `Init` | 26 | 26 |
| 16 | [`lean/V5M15ParaphraseOrthonormalQuotient.lean`](lean/V5M15ParaphraseOrthonormalQuotient.lean) | Mathlib | 49 | 49 |
| 17 | [`lean/V5M16CappedConditionalSPRT.lean`](lean/V5M16CappedConditionalSPRT.lean) | Pure `Init` | 30 | 30 |
| 18 | [`lean/V5M17ComposedOODCertificate.lean`](lean/V5M17ComposedOODCertificate.lean) | Pure `Init` | 46 | 46 |
| 19 | [`lean/V5M18SilentDriftFrontierMonitor.lean`](lean/V5M18SilentDriftFrontierMonitor.lean) | Mathlib | 30 | 30 |
| 20 | [`lean/V5M19GeneralMetricHSTQuotient.lean`](lean/V5M19GeneralMetricHSTQuotient.lean) | Mathlib | 57 | 57 |
| 21 | [`lean/V5M20MinimalOneByteSleepGuard.lean`](lean/V5M20MinimalOneByteSleepGuard.lean) | Pure `Init` | 43 | 43 |
| 22 | [`lean/V5M21EliasFanoZone1CountSketchZone2.lean`](lean/V5M21EliasFanoZone1CountSketchZone2.lean) | Mathlib | 71 | 71 |
| 23 | [`lean/V5M22BudgetRequantizationSplit.lean`](lean/V5M22BudgetRequantizationSplit.lean) | Mathlib | 68 | 68 |
| 24 | [`lean/V5M23AnchoredMerkleArchive.lean`](lean/V5M23AnchoredMerkleArchive.lean) | Pure `Init` | 23 | 23 |
| 25 | [`lean/V5M24PackedSleepKernelConformance.lean`](lean/V5M24PackedSleepKernelConformance.lean) | Pure `Init` | 33 | 33 |
| 26 | [`lean/V5M25GroupSortCayleyParseval.lean`](lean/V5M25GroupSortCayleyParseval.lean) | Mathlib | 28 | 28 |
| 27 | [`lean/V5M26PairedReLUPlasticityStiefel.lean`](lean/V5M26PairedReLUPlasticityStiefel.lean) | Pure `Init` | 67 | 67 |
| 28 | [`lean/V5M27ComposedM49M14Barrier.lean`](lean/V5M27ComposedM49M14Barrier.lean) | Pure `Init` | 26 | 26 |
| 29 | [`lean/V5M28MovingTargetBellmanBounds.lean`](lean/V5M28MovingTargetBellmanBounds.lean) | Pure `Init` | 32 | 32 |
| 30 | [`lean/V5M29SafeIdentificationRegretExcision.lean`](lean/V5M29SafeIdentificationRegretExcision.lean) | Pure `Init` | 57 | 64 |
| 31 | [`lean/V5M30RealtimeQ20ActuatorLatch.lean`](lean/V5M30RealtimeQ20ActuatorLatch.lean) | Pure `Init` | 29 | 29 |
| 32 | [`lean/V5M31NoisyBlackwellInquiryMinimax.lean`](lean/V5M31NoisyBlackwellInquiryMinimax.lean) | Pure `Init` | 55 | 55 |
| 33 | [`lean/V5M32AdjointProbeSynthesis.lean`](lean/V5M32AdjointProbeSynthesis.lean) | Pure `Init` | 27 | 27 |
| 34 | [`lean/V5M33AnchoredExecWitnessV4.lean`](lean/V5M33AnchoredExecWitnessV4.lean) | Pure `Init` | 86 | 87 |
| 35 | [`lean/V5M34TritonTileSpotCheckRefinement.lean`](lean/V5M34TritonTileSpotCheckRefinement.lean) | Pure `Init` | 15 | 21 |
| 36 | [`lean/V5M35Neg09V2ShardedMcNemar.lean`](lean/V5M35Neg09V2ShardedMcNemar.lean) | Pure `Init` | 51 | 51 |
| 37 | [`lean/V5M36FrontierScaleHarnesses.lean`](lean/V5M36FrontierScaleHarnesses.lean) | Pure `Init` | 19 | 19 |
| 38 | [`lean/V5M37GeneralRankCeilingPromotionDAG.lean`](lean/V5M37GeneralRankCeilingPromotionDAG.lean) | Mathlib | 32 | 32 |
| 39 | [`lean/V5M38PairOracleQueryCeiling.lean`](lean/V5M38PairOracleQueryCeiling.lean) | Mathlib | 30 | 30 |
| 40 | [`lean/V5M39GeneralLeCamPinskerDriftFloor.lean`](lean/V5M39GeneralLeCamPinskerDriftFloor.lean) | Mathlib | 53 | 53 |
| 41 | [`lean/V5M40FareyHammingSleepBounds.lean`](lean/V5M40FareyHammingSleepBounds.lean) | Mathlib | 37 | 47 |
| 42 | [`lean/V5M41SideInformationSafeRegret.lean`](lean/V5M41SideInformationSafeRegret.lean) | Pure `Init` | 37 | 37 |
| 43 | [`lean/V5M42CrossBinadeRNEBracket.lean`](lean/V5M42CrossBinadeRNEBracket.lean) | Pure `Init` | 35 | 35 |

## v4.0 Operation Creative Frontier (28 modules · 832 public / 899 total)

| # | Module | Backend | Public | Total |
|---:|---|---|---:|---:|
| 1 | [`lean/ActiveViewTerrainVerified.lean`](lean/ActiveViewTerrainVerified.lean) | Pure `Init` | 20 | 20 |
| 2 | [`lean/AffineUnionPacketSeparation.lean`](lean/AffineUnionPacketSeparation.lean) | Pure `Init` | 16 | 28 |
| 3 | [`lean/BitExactCausalFork.lean`](lean/BitExactCausalFork.lean) | Pure `Init` | 62 | 62 |
| 4 | [`lean/CertifiedParityStopping.lean`](lean/CertifiedParityStopping.lean) | Pure `Init` | 34 | 34 |
| 5 | [`lean/CheckedTileGraph.lean`](lean/CheckedTileGraph.lean) | Pure `Init` | 39 | 39 |
| 6 | [`lean/ComposableSuffixMinimax.lean`](lean/ComposableSuffixMinimax.lean) | Pure `Init` | 52 | 52 |
| 7 | [`lean/CounterfactualRecall.lean`](lean/CounterfactualRecall.lean) | Pure `Init` | 49 | 49 |
| 8 | [`lean/DeletedExtensionRepresentative.lean`](lean/DeletedExtensionRepresentative.lean) | Mathlib | 21 | 24 |
| 9 | [`lean/DotBoundaryCache.lean`](lean/DotBoundaryCache.lean) | Pure `Init` | 19 | 40 |
| 10 | [`lean/ETHCausalDiamondSynthesis.lean`](lean/ETHCausalDiamondSynthesis.lean) | Pure `Init` | 7 | 7 |
| 11 | [`lean/ExactBnBNativeGate.lean`](lean/ExactBnBNativeGate.lean) | Pure `Init` | 33 | 33 |
| 12 | [`lean/FiniteHealingVerified.lean`](lean/FiniteHealingVerified.lean) | Pure `Init` | 36 | 36 |
| 13 | [`lean/ForwardVerifierSimulation.lean`](lean/ForwardVerifierSimulation.lean) | Pure `Init` | 29 | 30 |
| 14 | [`lean/HeldCommandMinimax.lean`](lean/HeldCommandMinimax.lean) | Pure `Init` | 37 | 37 |
| 15 | [`lean/JubileeDotFirstBit.lean`](lean/JubileeDotFirstBit.lean) | Pure `Init` | 39 | 46 |
| 16 | [`lean/JubileeHybridReturn.lean`](lean/JubileeHybridReturn.lean) | Pure `Init` | 24 | 24 |
| 17 | [`lean/JubileeLatchRevocationVerified.lean`](lean/JubileeLatchRevocationVerified.lean) | Pure `Init` | 37 | 37 |
| 18 | [`lean/JubileeSupportWireVerified.lean`](lean/JubileeSupportWireVerified.lean) | Pure `Init` | 42 | 42 |
| 19 | [`lean/JubileeV4Capstone.lean`](lean/JubileeV4Capstone.lean) | Pure `Init` | 26 | 26 |
| 20 | [`lean/ManyTimelinesExactSolver.lean`](lean/ManyTimelinesExactSolver.lean) | Mathlib | 13 | 13 |
| 21 | [`lean/NovikovBootstrapCTC.lean`](lean/NovikovBootstrapCTC.lean) | Mathlib | 13 | 13 |
| 22 | [`lean/OrthogonalRobeUnaliasing.lean`](lean/OrthogonalRobeUnaliasing.lean) | Mathlib | 15 | 15 |
| 23 | [`lean/ProtectedAttention.lean`](lean/ProtectedAttention.lean) | Mathlib | 29 | 29 |
| 24 | [`lean/QuadraticShearSilicon.lean`](lean/QuadraticShearSilicon.lean) | Pure `Init` | 51 | 51 |
| 25 | [`lean/RevocableAvalanche.lean`](lean/RevocableAvalanche.lean) | Pure `Init` | 19 | 42 |
| 26 | [`lean/RevocablePassivity.lean`](lean/RevocablePassivity.lean) | Pure `Init` | 29 | 29 |
| 27 | [`lean/SelectedViewTransport.lean`](lean/SelectedViewTransport.lean) | Pure `Init` | 21 | 21 |
| 28 | [`lean/ShearLineTheorem.lean`](lean/ShearLineTheorem.lean) | Mathlib | 20 | 20 |

## v3.0 Minimax Laws & 4 CL Pillars (12 modules · 409 public / 442 total)

| # | Module | Backend | Public | Total |
|---:|---|---|---:|---:|
| 1 | [`lean/AdversarialStreamDefense.lean`](lean/AdversarialStreamDefense.lean) | Pure `Init` | 32 | 46 |
| 2 | [`lean/Binary32WireMinimax.lean`](lean/Binary32WireMinimax.lean) | Pure `Init` | 109 | 109 |
| 3 | [`lean/CausalReplayMinimax.lean`](lean/CausalReplayMinimax.lean) | Mathlib | 33 | 33 |
| 4 | [`lean/ExternalAnchorF3.lean`](lean/ExternalAnchorF3.lean) | Pure `Init` | 15 | 15 |
| 5 | [`lean/JubileeV3Capstone.lean`](lean/JubileeV3Capstone.lean) | Pure `Init` | 26 | 30 |
| 6 | [`lean/ParetoPartitionMinimax.lean`](lean/ParetoPartitionMinimax.lean) | Mathlib | 58 | 58 |
| 7 | [`lean/PillarFour.lean`](lean/PillarFour.lean) | Pure `Init` | 3 | 3 |
| 8 | [`lean/ReasoningRetentionBounds.lean`](lean/ReasoningRetentionBounds.lean) | Mathlib | 18 | 18 |
| 9 | [`lean/StackedRankGrowthMinimax.lean`](lean/StackedRankGrowthMinimax.lean) | Mathlib | 53 | 53 |
| 10 | [`lean/TaskFreeStreamExactness.lean`](lean/TaskFreeStreamExactness.lean) | Pure `Init` | 20 | 20 |
| 11 | [`lean/VisionCILHotCold.lean`](lean/VisionCILHotCold.lean) | Pure `Init` | 14 | 14 |
| 12 | [`lean/WaldActiveRoutingMinimax.lean`](lean/WaldActiveRoutingMinimax.lean) | Mathlib | 28 | 43 |

## v2.0-v2.2 Frontier Expansions & Cross-Proof Core (9 modules · 286 public / 298 total)

| # | Module | Backend | Public | Total |
|---:|---|---|---:|---:|
| 1 | [`lean/CompositionAndLemmaCPPVerified.lean`](lean/CompositionAndLemmaCPPVerified.lean) | Mathlib | 33 | 33 |
| 2 | [`lean/ContinualTTTVerified.lean`](lean/ContinualTTTVerified.lean) | Pure `Init` | 45 | 45 |
| 3 | [`lean/JubileeAnalyticFoundationsVerified.lean`](lean/JubileeAnalyticFoundationsVerified.lean) | Mathlib | 36 | 39 |
| 4 | [`lean/JubileeCrossProofVerified.lean`](lean/JubileeCrossProofVerified.lean) | Pure `Init` | 45 | 45 |
| 5 | [`lean/JubileeV2Capstone.lean`](lean/JubileeV2Capstone.lean) | Pure `Init` | 30 | 31 |
| 6 | [`lean/MaxwellFundamentalCLTheorem.lean`](lean/MaxwellFundamentalCLTheorem.lean) | Pure `Init` | 55 | 55 |
| 7 | [`lean/NeuroGenesisGrowthVerified.lean`](lean/NeuroGenesisGrowthVerified.lean) | Pure `Init` | 15 | 15 |
| 8 | [`lean/NeuroGenesisReal.lean`](lean/NeuroGenesisReal.lean) | Mathlib | 6 | 6 |
| 9 | [`lean/OptimalOwnRouteBayesVerified.lean`](lean/OptimalOwnRouteBayesVerified.lean) | `Std` (standalone) | 21 | 29 |

## v1.0-v1.2 Two-World Core, Armor & M1-M5 (10 modules · 256 public / 313 total)

| # | Module | Backend | Public | Total |
|---:|---|---|---:|---:|
| 1 | [`lean/JubileeAlgebraicArmor.lean`](lean/JubileeAlgebraicArmor.lean) | Pure `Init` | 33 | 35 |
| 2 | [`lean/JubileeUnificationM1M5.lean`](lean/JubileeUnificationM1M5.lean) | Pure `Init` | 25 | 30 |
| 3 | [`lean/JubileeV1Capstone.lean`](lean/JubileeV1Capstone.lean) | Pure `Init` | 25 | 31 |
| 4 | [`LemmaCPlusVerified.lean`](LemmaCPlusVerified.lean) | Mathlib | 30 | 40 |
| 5 | [`lean/LifelongJubileeTrack4.lean`](lean/LifelongJubileeTrack4.lean) | Mathlib | 13 | 23 |
| 6 | [`lean/MaxwellUnificationKernel.lean`](lean/MaxwellUnificationKernel.lean) | Pure `Init` | 33 | 35 |
| 7 | [`lean/OursGDeepGenerativeVerified.lean`](lean/OursGDeepGenerativeVerified.lean) | Pure `Init` | 48 | 48 |
| 8 | [`lean/SR47SiliconCertification.lean`](lean/SR47SiliconCertification.lean) | Pure `Init` | 20 | 20 |
| 9 | [`lean/Track2OwnRouteV3Verified.lean`](lean/Track2OwnRouteV3Verified.lean) | Mathlib | 10 | 25 |
| 10 | [`lean/Track3NonOrthogonalComposition.lean`](lean/Track3NonOrthogonalComposition.lean) | Mathlib | 19 | 26 |

## Research Companion Modules (4 modules · 116 public / 116 total)

| # | Module | Backend | Public | Total |
|---:|---|---|---:|---:|
| 1 | [`research/seven_pillars/Analysis.lean`](research/seven_pillars/Analysis.lean) | Mathlib | 14 | 14 |
| 2 | [`research/seven_pillars/SevenPillars.lean`](research/seven_pillars/SevenPillars.lean) | Pure `Init` | 39 | 39 |
| 3 | [`research/sprint7_meta_unification/JubileeGrandMetaUnification.lean`](research/sprint7_meta_unification/JubileeGrandMetaUnification.lean) | Pure `Init` | 31 | 31 |
| 4 | [`research/sprint7_meta_unification/cross_proof_synthesis/JubileeCrossProof.lean`](research/sprint7_meta_unification/cross_proof_synthesis/JubileeCrossProof.lean) | Pure `Init` | 32 | 32 |
