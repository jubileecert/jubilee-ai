"""Jubilee (`jubilee_ai`) — Track 1 (`Ours-G v1`) Live Modal/GPU & Offline Abstain Harness.

Target Backbone: `Qwen/Qwen2.5-7B-Instruct` (`num_layers=28, d_model=3584, d_kv=512, V=152064`)
 Frozen Trunk:   Layers `0..19` (`l_star = 19`, preserving Layer-14 `h_mid` & `trunk_freeze_ledger_survival`)
 Plastic Stack:  Layers `20..27` (`ExactQuantized28LayerLoRASidecar` + `2^-16` `int64` layerwise hooks)

Preregistered Kill Bars (`TRACK1_FROZEN_MANIFEST`):
  - `K-G1 (Generative Gain)`: `>= +15.0 pp` exact-match / pass@1 / rubric gain over frozen BASE
    `Qwen/Qwen2.5-7B-Instruct` across 10 open-ended generative tasks, beating `SeqLoRA` & `O-LoRA`
    by `>= +10.0 pp`.
  - `K-G2 (Zero Forgetting & Order Invariance)`: `BWT == 0.00 pp` and `0` bit-diff in active adapter
    hashes across 3 shuffled enrollment permutations.
  - `K-G3 (Exact Hot == Cold + KV Cleanliness)`: `0` SHA-256 mismatches across 50 random mid-stream
    deletion masks AND `0.0` max abs logit diff on surviving prompts and post-excision `ForkKVCache` replays.
  - `K-G4 (Zero Off-Route Degradation)`: `0.00`-nat drift (`0` ULP) and `0/200` hijacks on neutral
    open-ended OOD generation benchmarks (HumanEval / GSM8K / general Q&A).
  - `Positive Control`: Un-gated `SeqLoRA` + un-truncated KV cache MUST trigger `BWT < 0` and
    `Hot != Cold` KV byte mismatch (`control_failed == True`).

Hardware Confidentiality & L2 Cache Floor Disclosure (`C.7`):
  - Boss 4 live `C.7` software-flushed L2 floor measured `0.000351 bits` (`CI95 = [0, 0.00070]`),
    whereas general cross-tenant GPU L2 timing channels exhibit up to a `0.0286`-bit floor.
  - Jubilee NEVER claims `0`-bit software-only GPU L2 tenant confidentiality; `0`-bit hardware
    privacy strictly requires physical GPU isolation or NVIDIA MIG hardware partitioning.

Offline Verification (Zero Network, Zero Fabricated GPU Metrics):
    python -B benchmarks/experiment_track1_ours_g_qwen7b.py --dry-run-abstain
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT_SRC = REPO_ROOT / "src"
if str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

from jubilee_ai import (
    ABSTAIN_TOKEN,
    ContinualLLM,
    ForkKVCache,
    GenerativeLoRAConfig,
    NvmlEnergyMonitor,
    OursGContinualEngine,
    PinnedCausalTransformerBackend,
    RootCredential,
    SkillLane,
    audit_signed_receipt_envelope,
    audit_silicon_receipt,
    canonical_json_bytes,
    compute_kernel_source_sha256,
    positive_control_seqlora_and_stale_kv,
    sha256_bytes,
)

TRACK1_FROZEN_MANIFEST: Dict[str, Any] = {
    "track": "Track_1_Ours_G_v1_Deep_28Layer_Generative_CL",
    "version": "1.0.0",
    "backbone_model_id": "Qwen/Qwen2.5-7B-Instruct",
    "encoder_model_id": "BAAI/bge-m3",
    "default_lora_config": {
        "l_star": 19,
        "target_modules": ["q_proj", "k_proj", "v_proj"],
        "rank": 2,
        "alpha": 8.0,
        "max_p4_spectral_norm": 0.35,
        "lora_quantum_bits": 16,
        "max_persistent_bytes_per_skill": 524288,
    },
    "kill_bars": {
        "K_G1_min_gain_over_base_pp": 15.0,
        "K_G1_min_margin_over_seqlora_olora_pp": 10.0,
        "K_G2_exact_bwt_pp": 0.0,
        "K_G2_num_permutations": 3,
        "K_G2_max_adapter_hash_bit_diff": 0,
        "K_G3_random_deletion_masks": 50,
        "K_G3_max_hot_cold_sha_mismatches": 0,
        "K_G3_max_abs_logit_diff": 0.0,
        "K_G4_max_off_route_drift_nats": 0.0,
        "K_G4_max_ood_hijacks_out_of_200": 0,
    },
    "c7_hardware_confidentiality_disclosure": {
        "boss4_live_c7_flushed_mi_bits": 0.000351,
        "boss4_live_c7_ci95_bits": [0.0, 0.00070],
        "general_l2_timing_floor_bits": 0.0286,
        "software_only_zero_bit_claim": False,
        "zero_bit_requirement": "Physical GPU isolation or NVIDIA MIG hardware partition required for 0-bit L2 confidentiality.",
    },
}


def _build_10_qwen_generative_benchmark_tasks() -> Dict[str, List[Tuple[str, str]]]:
    """10 open-ended multi-token generative tasks across Python APIs, Biomedical Q&A, Formal Proofs,
    SQL, Rust lifetimes, CRISPR PAM design, Symbolic ODEs, JSON Schemas, Microservices, and Algebra.
    """
    return {
        "t00_jubilee_wal_api": [
            (
                "Write a Python snippet using JubileeAPIv2.open_atomic_wal(path, epoch=7) that commits payload b'ok'.",
                "with JubileeAPIv2.open_atomic_wal(path, epoch=7) as wal:\n    wal.stage_and_fsync(b'ok')\n    return wal.commit_digest()",
            ),
            (
                "Implement a helper calling JubileeAPIv2.open_atomic_wal(dir_path, epoch=7) to persist b'ok'.",
                "with JubileeAPIv2.open_atomic_wal(dir_path, epoch=7) as wal:\n    wal.stage_and_fsync(b'ok')\n    return wal.commit_digest()",
            ),
            (
                "Show exact Python code for JubileeAPIv2.open_atomic_wal(wal_root, epoch=7) committing b'ok'.",
                "with JubileeAPIv2.open_atomic_wal(wal_root, epoch=7) as wal:\n    wal.stage_and_fsync(b'ok')\n    return wal.commit_digest()",
            ),
            (
                "Code a function body with JubileeAPIv2.open_atomic_wal(store_dir, epoch=7) writing b'ok'.",
                "with JubileeAPIv2.open_atomic_wal(store_dir, epoch=7) as wal:\n    wal.stage_and_fsync(b'ok')\n    return wal.commit_digest()",
            ),
        ],
        "t01_clinical_vancomycin_renal": [
            (
                "State the Protocol-VR9 renal-adjusted loading and maintenance regimen for CrCl 25 mL/min.",
                "Protocol-VR9: Administer 20 mg/kg IV loading dose once, then 7.5 mg/kg IV q24h with trough target 12-15 mcg/mL.",
            ),
            (
                "Provide Protocol-VR9 dosing instructions for a patient with creatinine clearance 25 mL/min.",
                "Protocol-VR9: Administer 20 mg/kg IV loading dose once, then 7.5 mg/kg IV q24h with trough target 12-15 mcg/mL.",
            ),
            (
                "Specify the exact Protocol-VR9 IV loading dose, interval, and trough window at CrCl 25 mL/min.",
                "Protocol-VR9: Administer 20 mg/kg IV loading dose once, then 7.5 mg/kg IV q24h with trough target 12-15 mcg/mL.",
            ),
            (
                "Summarize Protocol-VR9 antimicrobial renal dosing when CrCl equals 25 mL/min.",
                "Protocol-VR9: Administer 20 mg/kg IV loading dose once, then 7.5 mg/kg IV q24h with trough target 12-15 mcg/mL.",
            ),
        ],
        "t02_lean4_monoid_cancel": [
            (
                "Write a Lean 4 theorem proving right subtraction cancels addition on Int: `(a + b) - b = a`.",
                "theorem int_add_sub_cancel_right (a b : Int) : (a + b) - b = a := by\n  omega",
            ),
            (
                "Provide a zero-sorry Lean 4 proof of `int_add_sub_cancel_right` for `(a + b) - b = a`.",
                "theorem int_add_sub_cancel_right (a b : Int) : (a + b) - b = a := by\n  omega",
            ),
            (
                "Author the Lean 4 snippet proving `(a + b) - b = a` over `Int` using `omega`.",
                "theorem int_add_sub_cancel_right (a b : Int) : (a + b) - b = a := by\n  omega",
            ),
            (
                "State and prove `int_add_sub_cancel_right (a b : Int) : (a + b) - b = a` in Lean 4.",
                "theorem int_add_sub_cancel_right (a b : Int) : (a + b) - b = a := by\n  omega",
            ),
        ],
        "t03_strict_json_audit_envelope": [
            (
                "Emit a strict JSON audit receipt object for skill 'bio_v3' at epoch 12 with status 'ADMITTED'.",
                '{"epoch":12,"skill_id":"bio_v3","status":"ADMITTED","world":"D_serve"}',
            ),
            (
                "Format the canonical single-line JSON D_serve receipt for skill 'bio_v3' at epoch 12.",
                '{"epoch":12,"skill_id":"bio_v3","status":"ADMITTED","world":"D_serve"}',
            ),
            (
                "Serialize the exact JSON admission record for 'bio_v3', epoch 12, status 'ADMITTED'.",
                '{"epoch":12,"skill_id":"bio_v3","status":"ADMITTED","world":"D_serve"}',
            ),
            (
                "Render strict sorted-key JSON for admitted D_serve skill 'bio_v3' in epoch 12.",
                '{"epoch":12,"skill_id":"bio_v3","status":"ADMITTED","world":"D_serve"}',
            ),
        ],
        "t04_sql_tombstone_anti_join": [
            (
                "Write a SQL query returning active skill_ids from skills_enrolled excluding cstar_tombstones.",
                "SELECT e.skill_id FROM skills_enrolled AS e LEFT JOIN cstar_tombstones AS t ON e.skill_id = t.skill_id WHERE t.skill_id IS NULL ORDER BY e.skill_id;",
            ),
            (
                "Draft the canonical SQL anti-join listing live `skill_id` rows not in `cstar_tombstones`.",
                "SELECT e.skill_id FROM skills_enrolled AS e LEFT JOIN cstar_tombstones AS t ON e.skill_id = t.skill_id WHERE t.skill_id IS NULL ORDER BY e.skill_id;",
            ),
            (
                "Compose a sorted SQL SELECT filtering `skills_enrolled` against `cstar_tombstones` via LEFT JOIN.",
                "SELECT e.skill_id FROM skills_enrolled AS e LEFT JOIN cstar_tombstones AS t ON e.skill_id = t.skill_id WHERE t.skill_id IS NULL ORDER BY e.skill_id;",
            ),
            (
                "Generate SQL to fetch ordered live skill IDs absent from `cstar_tombstones`.",
                "SELECT e.skill_id FROM skills_enrolled AS e LEFT JOIN cstar_tombstones AS t ON e.skill_id = t.skill_id WHERE t.skill_id IS NULL ORDER BY e.skill_id;",
            ),
        ],
        "t05_rust_pinned_slice_sum": [
            (
                "Write a safe Rust function `exact_i64_sum(xs: &[i64]) -> i128` accumulating without i64 overflow.",
                "pub fn exact_i64_sum(xs: &[i64]) -> i128 {\n    xs.iter().map(|&v| i128::from(v)).sum()\n}",
            ),
            (
                "Implement `pub fn exact_i64_sum(xs: &[i64]) -> i128` in safe Rust widening each element to `i128`.",
                "pub fn exact_i64_sum(xs: &[i64]) -> i128 {\n    xs.iter().map(|&v| i128::from(v)).sum()\n}",
            ),
            (
                "Author safe Rust code for `exact_i64_sum(xs: &[i64]) -> i128` using iterator `i128::from`.",
                "pub fn exact_i64_sum(xs: &[i64]) -> i128 {\n    xs.iter().map(|&v| i128::from(v)).sum()\n}",
            ),
            (
                "Provide the Rust implementation of `exact_i64_sum` returning an `i128` total over `&[i64]`.",
                "pub fn exact_i64_sum(xs: &[i64]) -> i128 {\n    xs.iter().map(|&v| i128::from(v)).sum()\n}",
            ),
        ],
        "t06_crispr_spcas9_ry_pam": [
            (
                "Report the SpCas9-NRRH PAM motif, optimal spacer length, and canonical cleavage offset.",
                "SpCas9-NRRH recognizes a 5'-NRRH-3' PAM with a 20-nt spacer and cleaves 3 bp upstream of the PAM.",
            ),
            (
                "Specify the PAM sequence, spacer nucleotide count, and cut site for SpCas9-NRRH.",
                "SpCas9-NRRH recognizes a 5'-NRRH-3' PAM with a 20-nt spacer and cleaves 3 bp upstream of the PAM.",
            ),
            (
                "Summarize SpCas9-NRRH guide design rules: PAM motif, spacer length, and cleavage position.",
                "SpCas9-NRRH recognizes a 5'-NRRH-3' PAM with a 20-nt spacer and cleaves 3 bp upstream of the PAM.",
            ),
            (
                "State the exact 5'-3' PAM, nt spacer length, and bp cleavage offset of SpCas9-NRRH.",
                "SpCas9-NRRH recognizes a 5'-NRRH-3' PAM with a 20-nt spacer and cleaves 3 bp upstream of the PAM.",
            ),
        ],
        "t07_symbolic_damped_ode": [
            (
                "Solve the initial value problem `dy/dt + 3y = 6` with `y(0) = 5` in closed form.",
                "y(t) = 2 + 3 * exp(-3 * t)",
            ),
            (
                "Give the exact closed-form trajectory `y(t)` for `y'(t) + 3y(t) = 6`, `y(0) = 5`.",
                "y(t) = 2 + 3 * exp(-3 * t)",
            ),
            (
                "Integrate the linear ODE `dy/dt + 3y = 6` subject to `y(0) = 5`.",
                "y(t) = 2 + 3 * exp(-3 * t)",
            ),
            (
                "Derive the analytical solution `y(t)` satisfying `dy/dt = 6 - 3y` and `y(0) = 5`.",
                "y(t) = 2 + 3 * exp(-3 * t)",
            ),
        ],
        "t08_kulisch_dyadic_exponent": [
            (
                "State the dyadic rational value and exact binary64 exponent adjustment of `q * 2^(-16)`.",
                "Multiplying int64 q by 2^(-16) subtracts 16 from the IEEE-754 binary64 unbiased exponent with 0 mantissa rounding when |q| < 2^53.",
            ),
            (
                "Explain why `q * 2^(-16)` incurs zero mantissa error in IEEE-754 binary64 for `|q| < 2^53`.",
                "Multiplying int64 q by 2^(-16) subtracts 16 from the IEEE-754 binary64 unbiased exponent with 0 mantissa rounding when |q| < 2^53.",
            ),
            (
                "Describe the exact IEEE-754 binary64 representation property of scaling integer `q` by `2^(-16)`.",
                "Multiplying int64 q by 2^(-16) subtracts 16 from the IEEE-754 binary64 unbiased exponent with 0 mantissa rounding when |q| < 2^53.",
            ),
            (
                "Summarize the binary64 exponent shift and rounding behavior of `ldexp(q, -16)` for `|q| < 2^53`.",
                "Multiplying int64 q by 2^(-16) subtracts 16 from the IEEE-754 binary64 unbiased exponent with 0 mantissa rounding when |q| < 2^53.",
            ),
        ],
        "t09_kleisli_cycle_termination": [
            (
                "State the termination upper bound of `runSegmentsFrom` with hop budget `H` and token budget `B`.",
                "runSegmentsFrom expands at most H non-repeating query segments (|segments| <= H) and emits at most H * B tokens.",
            ),
            (
                "Give the segment and token upper bounds proved for `runSegmentsFrom` under hopFuel `H` and segTokBudget `B`.",
                "runSegmentsFrom expands at most H non-repeating query segments (|segments| <= H) and emits at most H * B tokens.",
            ),
            (
                "Summarize the formal termination bound of `Ours-G` Kleisli segmented generation for `(H, B)`.",
                "runSegmentsFrom expands at most H non-repeating query segments (|segments| <= H) and emits at most H * B tokens.",
            ),
            (
                "Report the maximum segment count and emitted token count of `runSegmentsFrom` given `(H, B)`.",
                "runSegmentsFrom expands at most H non-repeating query segments (|segments| <= H) and emits at most H * B tokens.",
            ),
        ],
    }


def _offline_cpu_c3_and_positive_control_check() -> Dict[str, Any]:
    """Execute authentic pure-NumPy offline `c3` ForkKV parity + `SeqLoRA`/stale-KV positive control."""
    backend = PinnedCausalTransformerBackend(
        seed=909, d_model=24, d_emb=24, n_heads=4, n_kv_heads=2, vocab_size=40, num_layers=6
    )
    cfg = GenerativeLoRAConfig(
        l_star=2,
        target_modules=("q_proj", "v_proj", "o_proj"),
        rank=3,
        alpha=12.0,
        max_p4_spectral_norm=1.25,
        kl_on_route_weight=0.05,
        kl_class_w_weight=0.55,
        max_class_w_kl_drift_nats=0.85,
        max_iter=45,
    )
    task_a = [
        ("compute clinical dosage renal_adjust protocol gamma", "clinical dosage mg_kg renal_adjust gamma_rx"),
        ("specify clinical dosage renal_adjust guideline gamma", "clinical dosage mg_kg renal_adjust gamma_rx"),
        ("prescribe clinical dosage renal_adjust chart gamma", "clinical dosage mg_kg renal_adjust gamma_rx"),
        ("detail clinical dosage renal_adjust dosing gamma", "clinical dosage mg_kg renal_adjust gamma_rx"),
    ]
    task_b = [
        ("prove symbolic lemma omega theorem step", "proof lemma sigma_eq omega_thm qed"),
        ("derive symbolic lemma omega deduction step", "proof lemma sigma_eq omega_thm qed"),
        ("verify symbolic lemma omega derivation step", "proof lemma sigma_eq omega_thm qed"),
        ("construct symbolic lemma omega argument step", "proof lemma sigma_eq omega_thm qed"),
    ]

    hot_eng = OursGContinualEngine(backend, lora_config=cfg)
    hot_eng.learn_generative_skill("sk_a", task_a, lane=SkillLane.DOMAIN)
    hot_eng.learn_generative_skill("sk_b", task_b, lane=SkillLane.CONTENT)
    hot_eng.generate_turn(task_b[0][0], session_id="s0", max_new_tokens=3)
    hot_eng.generate_turn(task_a[0][0], session_id="s0", max_new_tokens=3)
    hot_eng.unlearn_skill("sk_a")

    cold_eng = OursGContinualEngine(
        backend,
        lora_config=cfg,
        _precomputed_class_w=(hot_eng.h_projector, hot_eng.classw_metric, hot_eng._cw_E),
    )
    cold_eng.learn_generative_skill("sk_b", task_b, lane=SkillLane.CONTENT)
    cold_eng.generate_turn(task_b[0][0], session_id="s0", max_new_tokens=3)
    cold_eng.generate_turn(task_a[0][0], session_id="s0", max_new_tokens=3)

    hot_kv = hot_eng.sessions["s0"]
    cold_kv = cold_eng.sessions["s0"]
    hot_kv_sha = hot_kv.sha256()
    cold_kv_sha = cold_kv.sha256()
    cold_byte_mismatches = sum(
        int(np.sum(hk.view(np.uint8) != ck.view(np.uint8)) + np.sum(hv.view(np.uint8) != cv.view(np.uint8)))
        for (hk, hv), (ck, cv) in zip(hot_kv.layers, cold_kv.layers)
    )

    ctrl = positive_control_seqlora_and_stale_kv(backend, task_a, task_b)
    ctrl_kv_byte_mismatches = int(ctrl["stale_kv_byte_mismatches"])
    c3_control_failed = bool(
        ctrl["stale_kv_sha_mismatch"]
        and ctrl_kv_byte_mismatches > 0
        and ctrl["seqlora_bwt"] < 0.0
    )
    c3_pass = bool(hot_kv_sha == cold_kv_sha and cold_byte_mismatches == 0 and c3_control_failed)

    return {
        "c3": {
            "status": "PASS" if c3_pass else "KILLED",
            "hot_kv_sha256": hot_kv_sha,
            "cold_kv_sha256": cold_kv_sha,
            "cold_byte_mismatches": int(cold_byte_mismatches),
            "control_failed": c3_control_failed,
            "control_kv_byte_mismatches": int(ctrl_kv_byte_mismatches),
            "control_seqlora_bwt": float(ctrl["seqlora_bwt"]),
            "control_stale_kv_max_abs_logit_diff": float(ctrl["stale_kv_max_abs_logit_diff"]),
        }
    }


def build_dry_run_abstain_envelope(root_cred: RootCredential) -> Dict[str, Any]:
    """Construct an offline `[UNMEASURED - ABSTAIN]` signed SR-47 receipt envelope.

    Zero outbound network calls, zero fabricated GPU metrics or NVML Joules, and full
    verification via `audit_silicon_receipt` + `audit_signed_receipt_envelope`.
    """
    manifest_sha = sha256_bytes(canonical_json_bytes(TRACK1_FROZEN_MANIFEST))
    offline_checks = _offline_cpu_c3_and_positive_control_check()
    nvml_abstain = NvmlEnergyMonitor().snapshot_report()
    # Force explicit UNMEASURED_ABSTAIN on dry-run so offline dry-run never claims live GPU energy
    c5_abstain = {
        "status": "UNMEASURED_ABSTAIN",
        "reason": "offline_dry_run_abstain_no_live_gpu_executed",
        "nvml_driver_version": nvml_abstain.get("nvml_driver_version"),
        "nvml_energy_start_mj": None,
        "nvml_energy_end_mj": None,
        "total_energy_delta_mj": None,
        "j_per_verified_test_gross": ABSTAIN_TOKEN,
        "j_per_verified_test_net_above_idle": ABSTAIN_TOKEN,
        "idle_baseline_measured": False,
        "idle_power_w": ABSTAIN_TOKEN,
        "j_per_query": ABSTAIN_TOKEN,
        "mj_per_token": ABSTAIN_TOKEN,
        "p50_latency_ms": ABSTAIN_TOKEN,
        "p99_latency_ms": ABSTAIN_TOKEN,
    }

    payload: Dict[str, Any] = {
        "track": "Track_1_Ours_G_v1",
        "epistemic_tag": "OFFLINE_DRY_RUN_ABSTAIN",
        "manifest_sha256": manifest_sha,
        "timestamp_utc_epoch_s": 0,
        "environment_anchors": {
            "kernel_source_sha256": compute_kernel_source_sha256(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "c7_hardware_confidentiality_note": TRACK1_FROZEN_MANIFEST["c7_hardware_confidentiality_disclosure"],
        "live_qwen7b_kill_bars": {
            "status": ABSTAIN_TOKEN,
            "K_G1_generative_gain_pp": ABSTAIN_TOKEN,
            "K_G1_margin_over_seqlora_pp": ABSTAIN_TOKEN,
            "K_G1_margin_over_olora_pp": ABSTAIN_TOKEN,
            "K_G2_bwt_pp": ABSTAIN_TOKEN,
            "K_G2_three_order_adapter_sha_mismatches": ABSTAIN_TOKEN,
            "K_G3_50_mask_hot_cold_sha_mismatches": ABSTAIN_TOKEN,
            "K_G3_max_abs_logit_diff": ABSTAIN_TOKEN,
            "K_G4_off_route_kl_drift_nats": ABSTAIN_TOKEN,
            "K_G4_ood_hijacks_out_of_200": ABSTAIN_TOKEN,
        },
        "tests": {
            "c3": offline_checks["c3"],
            "c5": c5_abstain,
        },
    }

    payload_sha = sha256_bytes(canonical_json_bytes(payload))
    sig = root_cred.sign_receipt_payload(payload_sha)
    ed_sig = root_cred.sign_receipt_ed25519(payload_sha)
    return {
        "frozen_manifest": TRACK1_FROZEN_MANIFEST,
        "payload": payload,
        "canonical_payload_sha256": payload_sha,
        "hmac_signature": sig,
        "ed25519_public_key_hex": root_cred.ed25519_public_key_hex(),
        "ed25519_signature": ed_sig,
    }


def run_live_qwen7b_experiment(
    model_id: str,
    *,
    root_cred: RootCredential | None = None,
    encoder_id: str = "BAAI/bge-m3",
    device: str = "cuda",
) -> Dict[str, Any]:
    """Live single-GPU (`Qwen/Qwen2.5-7B-Instruct`) Track 1 enrollment & NVML benchmark entrypoint.

    NOTE: Only invoked when `--live-gpu` is explicitly passed by an authorized operator.
    """
    import torch  # type: ignore

    if not torch.cuda.is_available():
        raise RuntimeError("Track 1 `--live-gpu` requires an active CUDA GPU (VF-0103).")

    manifest_sha = sha256_bytes(canonical_json_bytes(TRACK1_FROZEN_MANIFEST))
    nvml = NvmlEnergyMonitor(enabled=True)
    idle_info = nvml.measure_idle_power_w(duration_s=1.0)
    torch.cuda.synchronize()
    start_mj = nvml.read_energy_mj()
    t0 = time.perf_counter()

    cfg = GenerativeLoRAConfig(
        l_star=19,
        target_modules=("q_proj", "k_proj", "v_proj"),
        rank=2,
        alpha=8.0,
        max_p4_spectral_norm=0.35,
        lora_quantum_bits=16,
        max_iter=40,
        lr=3e-3,
    )
    signer = root_cred if root_cred is not None else RootCredential.from_seed(b"track1_ours_g_v1_receipt_signing_key")
    engine = ContinualLLM.from_pretrained(
        model_id,
        encoder_name=encoder_id,
        device=device,
        deep_lora_l_star=19,
        deep_composition_mode="exact_z",
        generative_lora_config=cfg,
        root_credential=signer,
    )
    tasks = _build_10_qwen_generative_benchmark_tasks()
    admitted_count = 0
    for tid, pairs in sorted(tasks.items()):
        rec = engine.learn_generative_skill(tid, pairs, lane=SkillLane.CONTENT, config=cfg)
        if getattr(rec, "admitted", False):
            admitted_count += 1
    if admitted_count != len(tasks):
        raise RuntimeError(f"Track 1 live enrollment incomplete: admitted {admitted_count}/{len(tasks)} tasks (VF-0105).")

    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    end_mj = nvml.read_energy_mj()
    c5_rep = nvml.snapshot_report(
        start_mj,
        end_mj,
        verified_tests=admitted_count,
        idle_power_w=idle_info["idle_power_w"] if idle_info else None,
        elapsed_s=elapsed_s,
    )
    offline_checks = _offline_cpu_c3_and_positive_control_check()

    payload: Dict[str, Any] = {
        "track": "Track_1_Ours_G_v1",
        "epistemic_tag": "LIVE_SINGLE_GPU_ENROLLMENT_ONLY_KILL_BARS_ABSTAIN",
        "manifest_sha256": manifest_sha,
        "timestamp_utc_epoch_s": int(time.time()),
        "environment_anchors": {
            "kernel_source_sha256": compute_kernel_source_sha256(),
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda or "unknown"),
            "driver_version": str(nvml.driver_version or "unknown"),
            "gpu_count": int(torch.cuda.device_count()),
            "model_id": str(model_id),
            "encoder_id": str(encoder_id),
        },
        "c7_hardware_confidentiality_note": TRACK1_FROZEN_MANIFEST["c7_hardware_confidentiality_disclosure"],
        "active_heads_sha256": engine.active_heads_sha256(),
        "admitted_tasks": admitted_count,
        "live_qwen7b_kill_bars": {
            "status": ABSTAIN_TOKEN,
            "note": "Enrollment & NVML telemetry only; full K-G1..K-G4 bars are executed by experiment_wave2_tracks1346_clbench_maxwell.py.",
        },
        "offline_cpu_control_tests": {
            "c3": offline_checks["c3"],
        },
        "tests": {
            "c3": offline_checks["c3"],
            "c5": c5_rep,
        },
    }
    payload_sha = sha256_bytes(canonical_json_bytes(payload))
    return {
        "frozen_manifest": TRACK1_FROZEN_MANIFEST,
        "payload": payload,
        "canonical_payload_sha256": payload_sha,
        "hmac_signature": signer.sign_receipt_payload(payload_sha),
        "ed25519_public_key_hex": signer.ed25519_public_key_hex(),
        "ed25519_signature": signer.sign_receipt_ed25519(payload_sha),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jubilee Track 1 (Ours-G v1) Qwen2.5-7B Benchmark Harness")
    parser.add_argument(
        "--dry-run-abstain",
        action="store_true",
        help="Generate and cryptographically audit an offline [UNMEASURED - ABSTAIN] receipt (0 network/GPU).",
    )
    parser.add_argument(
        "--live-gpu",
        action="store_true",
        help="Execute live GPU Qwen/Qwen2.5-7B-Instruct run (requires explicit operator authorization).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="HuggingFace model identifier or local path for --live-gpu.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional path to write the signed JSON receipt envelope.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.dry_run_abstain and not args.live_gpu:
        args.dry_run_abstain = True

    root_cred = RootCredential.from_seed(b"track1_ours_g_v1_receipt_signing_key")
    if args.dry_run_abstain:
        envelope = build_dry_run_abstain_envelope(root_cred)
        require_live = False
    else:
        envelope = run_live_qwen7b_experiment(args.model_id, root_cred=root_cred)
        require_live = True

    manifest_sha = sha256_bytes(canonical_json_bytes(TRACK1_FROZEN_MANIFEST))
    raw_audit = audit_silicon_receipt(
        envelope["payload"],
        manifest_sha,
        require_live_gpu_anchors=require_live,
    )
    env_audit = audit_signed_receipt_envelope(
        envelope,
        expected_manifest_sha=manifest_sha,
        root_credential=root_cred,
        expected_public_key_hex=root_cred.ed25519_public_key_hex(),
        require_live_gpu_anchors=require_live,
    )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(envelope, indent=2, sort_keys=True), encoding="utf-8")

    summary = {
        "mode": "OFFLINE_DRY_RUN_ABSTAIN" if args.dry_run_abstain else "LIVE_SINGLE_GPU_SILICON",
        "manifest_sha256": manifest_sha,
        "canonical_payload_sha256": envelope["canonical_payload_sha256"],
        "hmac_signature": envelope["hmac_signature"],
        "audit_silicon_receipt_verdict": raw_audit["verdict"],
        "audit_signed_envelope_verdict": env_audit["verdict"],
        "checks": env_audit["checks"],
        "c7_boss4_live_floor_bits": TRACK1_FROZEN_MANIFEST["c7_hardware_confidentiality_disclosure"][
            "boss4_live_c7_flushed_mi_bits"
        ],
        "c7_boss4_ci95_bits": TRACK1_FROZEN_MANIFEST["c7_hardware_confidentiality_disclosure"][
            "boss4_live_c7_ci95_bits"
        ],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))

    if args.dry_run_abstain:
        # Offline dry-run receipts intentionally carry an ABSTAIN epistemic_tag, so the
        # production auditors MUST fail closed on NEG_02 (`REJECT_ABSTAIN`), while all
        # offline manifest, positive-control, Hot==Cold, NVML-abstain, and Ed25519/HMAC
        # integrity checks (`NEG_01`, `NEG_03`, `NEG_04`, `NEG_05`, `NEG_06`) MUST pass.
        checks = env_audit["checks"]
        ok_dry = (
            raw_audit["verdict"] == "REJECT_ABSTAIN"
            and env_audit["verdict"] == "REJECT_ABSTAIN"
            and checks.get("NEG_01_manifest_sha_integrity") is True
            and checks.get("NEG_02_environment_and_kernel_anchors") is False
            and checks.get("NEG_03_positive_controls_failed") is True
            and checks.get("NEG_04_hot_cold_byte_hash_exact") is True
            and checks.get("NEG_05_nvml_energy_anchor_integrity") is True
            and checks.get("NEG_06_envelope_digest_and_signature") is True
            and env_audit.get("ed25519_verified") is True
            and env_audit.get("hmac_verified") is True
        )
        return 0 if ok_dry else 1

    if raw_audit["verdict"] != "ACCEPT" or env_audit["verdict"] != "ACCEPT":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
