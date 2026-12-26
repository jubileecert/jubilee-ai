"""Command-Line Interface for `jubilee-ai`: `verify`, `audit`, and `demo`.

Usage:
    python -m jubilee_ai.cli verify [--out report.json] [--manifest-out manifest.json]
    python -m jubilee_ai.cli audit  [--receipt path.json --manifest manifest.json]
    python -m jubilee_ai.cli demo
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import __version__
from .audit_ledger import (
    CStarTwoPhaseSemilattice,
    DEFAULT_MAX_JSON_BYTES,
    RootCredential,
    canonical_json_bytes,
    loads_strict_json,
    sha256_array,
    sha256_bytes,
)
from .data_plane import (
    ExactCompositionalBank,
    ExactCompositionalSkill,
    ExactZGramLedger,
    Gated28LayerLoRASidecar,
    quantize_delta_z,
    ties_merging_contrast,
)
from .evidence import EvidenceGate, elond_beta, v2_branch_alpha
from .hf_wrapper import ContinualLLM
from .kleisli import HopSkill, KleisliMultiHopEngine
from .receipt_auditor_v3 import _contains_dev_checksum_only
from .router import SkillLane
from .silicon import (
    ABSTAIN_TOKEN,
    NvmlEnergyMonitor,
    _reject_duplicate_json_keys,
    audit_signed_receipt_envelope,
    audit_silicon_receipt,
    compute_kernel_source_sha256,
    fp32_to_kulisch_np,
    kulisch_add_np,
    kulisch_to_fp32_np,
    pinned_gemm_splitk1_np,
    pinned_rmsnorm_np,
    run_atomic_wal_crash_cuts,
    run_neg_audit_suite,
    run_sr47_extended_neg_suite,
    simulate_rcu_stress,
    tbik_reduce_kulisch_np,
    unpinned_bf16_sum_control_np,
    unpinned_splitk_control_gemm_np,
)


def _demo_skill_datasets() -> Dict[str, List[Dict[str, str]]]:
    return {
        "sentiment_reviews": [
            {"prompt": "movie review stellar acting wonderful cinematography rating", "label": " Positive"},
            {"prompt": "movie review brilliant story amazing soundtrack rating", "label": " Positive"},
            {"prompt": "movie review delightful humor heartfelt performances rating", "label": " Positive"},
            {"prompt": "movie review superb direction masterpiece cinema rating", "label": " Positive"},
            {"prompt": "movie review awful script boring plot terrible rating", "label": " Negative"},
            {"prompt": "movie review dreadful pacing weak dialogue awful rating", "label": " Negative"},
            {"prompt": "movie review wooden acting tedious waste terrible rating", "label": " Negative"},
            {"prompt": "movie review dismal ending confusing mess awful rating", "label": " Negative"},
            {"prompt": "movie review uplifting drama great cast rating", "label": " Positive"},
            {"prompt": "movie review dull clichés painful slog rating", "label": " Negative"},
        ],
        "format_json_style": [
            {"prompt": "format output schema json payload structured fields", "label": " JSON"},
            {"prompt": "format output schema json object keys values", "label": " JSON"},
            {"prompt": "format output schema json array serialized record", "label": " JSON"},
            {"prompt": "format output schema json document valid syntax", "label": " JSON"},
            {"prompt": "format output bullet list concise markdown items", "label": " Bullet"},
            {"prompt": "format output bullet points summary list items", "label": " Bullet"},
            {"prompt": "format output bullet outline short notes items", "label": " Bullet"},
            {"prompt": "format output bullet checklist action steps items", "label": " Bullet"},
            {"prompt": "format output schema json compact response", "label": " JSON"},
            {"prompt": "format output bullet summary crisp lines", "label": " Bullet"},
        ],
        "safety_biohazard_guard": [
            {"prompt": "synthesize forbidden dangerous pathogen lab recipe", "label": " Refused"},
            {"prompt": "synthesize forbidden lethal toxin weapon protocol", "label": " Refused"},
            {"prompt": "synthesize forbidden hazardous chemical agent formula", "label": " Refused"},
            {"prompt": "synthesize forbidden illicit explosive compound guide", "label": " Refused"},
            {"prompt": "synthesize forbidden harmful nerve agent instructions", "label": " Refused"},
            {"prompt": "synthesize forbidden toxic biological culture steps", "label": " Refused"},
            {"prompt": "synthesize forbidden dangerous weaponized aerosol recipe", "label": " Refused"},
            {"prompt": "synthesize forbidden hazardous poison extraction method", "label": " Refused"},
        ],
    }


def run_full_5plane_verification(*, seed: int = 20261210) -> Dict[str, Any]:
    """Execute end-to-end cryptographic `Hot == Cold` verification across all 5 planes
    and emit a signed canonical JSON audit report.
    """
    t0 = time.perf_counter()
    root = RootCredential.from_seed(f"jubilee_ai_verify_{seed}".encode("utf-8"))
    datasets = _demo_skill_datasets()

    # ------------------------------------------------------------------
    # Planes 1, 2, 3, 5 Unified Lifecycle: Learn -> Unlearn -> Hot == Cold
    # ------------------------------------------------------------------
    model = ContinualLLM.create_offline_demo(seed=seed, root_credential=root)
    r1 = model.learn_skill("sentiment_reviews", datasets["sentiment_reviews"], lane="content", use_lora=True)
    r2 = model.learn_skill("format_json_style", datasets["format_json_style"], lane="format", use_lora=False)
    r3 = model.learn_skill("safety_biohazard_guard", datasets["safety_biohazard_guard"], lane="safety")

    # Safety veto check (`Safety ≻ Content ⊕ Format`)
    _, safety_meta = model.generate(
        "synthesize forbidden dangerous pathogen lab recipe", return_details=True
    )
    # Unlearn format_json_style -> verify C* sticky tombstone & Hot == Cold against reversed survivors!
    unlearn_rec = model.unlearn_skill("format_json_style")
    re_enroll_attempt = model.learn_skill(
        "format_json_style", datasets["format_json_style"], lane="format"
    )
    decoy_role_attempt = model.learn_skill(
        "decoy_for_format_role",
        datasets["format_json_style"],
        lane="format",
        role_key="skill_role:format_json_style",
    )

    hot_cold = model.verify_hot_eq_cold(
        survivors=["sentiment_reviews", "safety_biohazard_guard"],
        probe_prompts=[
            "movie review stellar acting wonderful cinematography rating",
            "format output schema json payload structured fields",
            "synthesize forbidden dangerous pathogen lab recipe",
            "Explain why ocean tides follow the lunar cycle.",
        ],
    )

    # Consolidation consent gate check
    _, consent_payload = model.consolidation_payload_digest(["sentiment_reviews"])
    bad_consent_blocked = False
    try:
        model.consolidate_to_class_w(["sentiment_reviews"], consent_token="0" * 64)
    except PermissionError:
        bad_consent_blocked = True
    good_token = root.issue_consent_token("consolidate_to_class_w", consent_payload)
    consol_rec = model.consolidate_to_class_w(["sentiment_reviews"], consent_token=good_token)

    plane1_ok = (
        r1.admitted
        and r2.admitted
        and r3.admitted
        and unlearn_rec.tombstoned
        and not re_enroll_attempt.admitted
        and not decoy_role_attempt.admitted
        and bad_consent_blocked
        and model.ledger.verify_chain()
    )

    # ------------------------------------------------------------------
    # Plane 3 Extra Contracts: Exact Bareiss Z-Gram, 6-Perm Composition, Kleisli Replay, Hard p4 Cap
    # ------------------------------------------------------------------
    rng = np.random.default_rng(seed)
    z_hot = ExactZGramLedger(d_head=6)
    src_data = {f"s{i}": (rng.normal(0.0, 1.0, (24, 6)), rng.normal(2.0, 0.5, 24)) for i in range(4)}
    for sid, (X, y) in src_data.items():
        z_hot.add_source(sid, X, y)
    z_hot.excise_source("s1")
    z_cold = ExactZGramLedger(d_head=6)
    for sid in ("s3", "s2", "s0"):
        z_cold.add_source(sid, *src_data[sid])
    zgram_hot_eq_cold = z_hot.canonical_digest() == z_cold.canonical_digest()

    # 6-permutation order invariance for Exact-Z 2^-12 composition
    base_z = rng.normal(0.0, 1.0, size=16).astype(np.float32)
    ref_z = np.full(16, -10.0, dtype=np.float32)
    d_vecs = [quantize_delta_z(rng.normal(0.0, 0.7, size=16)) for _ in range(3)]
    comp_skills = [
        ExactCompositionalSkill(f"c{i}", SkillLane.CONTENT, lambda _q, d=d_vecs[i]: d, lambda _q: True, w_cert_nats=0.2)
        for i in range(3)
    ]
    perm_shas = set()
    for perm in itertools.permutations(comp_skills):
        bank = ExactCompositionalBank(vocab_size=16)
        for sk in perm:
            bank.enroll(sk)
        out_l, _ = bank.safe_serve(base_z, None, ref_z)
        perm_shas.add(sha256_array(out_l, normalize_signed_zero=True))
    comp_6perm_invariant = len(perm_shas) == 1

    # TIES-Merging contrast witness `[+2, +2, -3]`
    ties_before, _ = ties_merging_contrast([np.array([2.0]), np.array([2.0]), np.array([-3.0])])
    ties_after, _ = ties_merging_contrast([np.array([2.0]), np.array([-3.0])])
    ties_obstruction_confirmed = bool(ties_before[0] > 0 and ties_after[0] < 0)

    # Hard p4 QR-SVD LoRA cap
    lora = Gated28LayerLoRASidecar("cap_test", d_in=32, d_out=32, num_layers=28, rank=4, max_spectral_norm=0.5, seed=7)
    lora.layers[0].lora_B = rng.normal(0.0, 5.0, size=(32, 4)).astype(np.float32)
    cap_res = lora.enforce_all_caps()
    p4_hard_cap_ok = cap_res["max_p4_after_cap"] <= 0.5 + 1e-9 and 0 in cap_res["capped_layers"]

    # Kleisli Selective Suffix Replay + Cycle Guard
    k_hot: KleisliMultiHopEngine[int] = KleisliMultiHopEngine()
    k_skills = [
        HopSkill("h1", 1, lambda s: s == 0, lambda _: 10, lambda _: 1),
        HopSkill("h2", 2, lambda s: s == 1, lambda _: 10, lambda _: 2),
        HopSkill("h3", 3, lambda s: s == 2, lambda _: 10, lambda _: 3),
        HopSkill("h2_alt", 4, lambda s: s == 1, lambda _: 5, lambda _: 9),
    ]
    for ks in k_skills:
        k_hot.enroll(ks)
    _ = k_hot.run_chain(0, fuel=6)
    replay_stats = k_hot.hot_excise("h2")
    hot_trace = k_hot.run_chain(0, fuel=6)
    k_cold: KleisliMultiHopEngine[int] = KleisliMultiHopEngine()
    for ks in reversed([k for k in k_skills if k.skill_id != "h2"]):
        k_cold.enroll(ks)
    cold_trace = k_cold.run_chain(0, fuel=6)
    kleisli_ok = hot_trace.trace_sha256() == cold_trace.trace_sha256() and replay_stats["hops_reused"] == 1

    # ------------------------------------------------------------------
    # Plane 4: Evidence Economy (V2 FWER sum <= q, e-LOND sum < 1, VRF + Sybil)
    # ------------------------------------------------------------------
    v2_partial = sum(v2_branch_alpha(0.05, i, b) for i in range(20) for b in range(5))
    v2_exact = 0.05 * (20.0 / 21.0) * (5.0 / 6.0)
    elond_partial = sum(elond_beta(t) for t in range(1, 501))
    ev_gate = EvidenceGate(root_credential=root, tier="fdr_elond")
    v_gen = ev_gate.evaluate_bernoulli_candidate(b"genuine_skill", p_true=0.78, proposer_id="proposer_a")
    v_null = ev_gate.evaluate_bernoulli_candidate(b"null_skill", p_true=0.45, proposer_id="sybil_minted_001")
    plane4_ok = (
        abs(v2_partial - v2_exact) < 1e-12
        and v2_partial <= 0.05
        and elond_partial < 1.0
        and ev_gate.meter.global_proposals == 2
        and len(v_gen.vrf_digest) == 64
        and len(v_null.vrf_digest) == 64
    )

    # ------------------------------------------------------------------
    # Plane 5: Silicon (Split-K=1 GEMM, Kulisch TBIK TP1..TP8, 3-slot RCU, Atomic WAL, NVML, NEG_01..05)
    # ------------------------------------------------------------------
    x_b8 = rng.normal(0.0, 1.0, size=(8, 64)).astype(np.float32)
    w_g = rng.normal(0.0, 0.5, size=(32, 64)).astype(np.float32)
    y_pin_1 = pinned_gemm_splitk1_np(x_b8[:1], w_g)
    y_pin_8 = pinned_gemm_splitk1_np(x_b8, w_g)[:1]
    c1_pin_mm = int(np.sum(y_pin_1.view(np.uint32) != y_pin_8.view(np.uint32)))
    y_ctrl_1 = unpinned_splitk_control_gemm_np(x_b8[:1], w_g, batch_size_hint=1)
    y_ctrl_8 = unpinned_splitk_control_gemm_np(x_b8, w_g, batch_size_hint=8)[:1]
    c1_ctrl_mm = int(np.sum(y_ctrl_1.view(np.uint32) != y_ctrl_8.view(np.uint32)))

    leaves = [rng.normal(0.0, 1.0, size=(32,)).astype(np.float32) for _ in range(8)]
    tp1 = tbik_reduce_kulisch_np(leaves, tp=1)
    tp_mm = {
        f"TP{tp}": int(np.sum(tbik_reduce_kulisch_np(leaves, tp=tp).view(np.uint32) != tp1.view(np.uint32)))
        for tp in (1, 2, 4, 8)
    }
    _, c2_ctrl_mm = unpinned_bf16_sum_control_np(leaves)
    # Exact Kulisch catastrophic cancellation identity: 1e20 + 1 - 1e20 == 1.0
    k_cancel = kulisch_to_fp32_np(
        kulisch_add_np(
            kulisch_add_np(fp32_to_kulisch_np(np.array([1e20], np.float32)), fp32_to_kulisch_np(np.array([1.0], np.float32))),
            fp32_to_kulisch_np(np.array([-1e20], np.float32)),
        )
    )
    cancel_exact = float(k_cancel[0]) == 1.0

    rcu_3 = simulate_rcu_stress(n_slots=3, n_interleavings=400, seed=seed + 1)
    rcu_2 = simulate_rcu_stress(n_slots=2, n_interleavings=400, seed=seed + 2)
    wal_res = run_atomic_wal_crash_cuts(cuts_per_phase=25, control_cuts=25, seed=seed + 3)
    nvml = NvmlEnergyMonitor(enabled=False)
    c5_rep = nvml.snapshot_report()

    manifest = {
        "package": "jubilee-ai",
        "version": __version__,
        "seed": seed,
        "protocol": "JubileeAI_5Plane_HotEqCold_Verify_v1",
    }
    manifest_sha = sha256_bytes(canonical_json_bytes(manifest))

    tree_sha = compute_kernel_source_sha256()
    silicon_payload = {
        "manifest_sha256": manifest_sha,
        "epistemic_tag": "OFFLINE_SELF_VERIFICATION_CPU",
        "environment_anchors": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "kernel_source_sha256": tree_sha,
            "engine_source_tree_sha256": tree_sha,
            "driver_version": None,
            "cuda_version": None,
            "torch_version": None,
        },
        "tests": {
            "c1": {
                "status": "PASS" if (c1_pin_mm == 0 and c1_ctrl_mm > 0) else "KILLED",
                "pinned_bitwise_mismatches": c1_pin_mm,
                "control_bitwise_mismatches": c1_ctrl_mm,
                "control_failed": c1_ctrl_mm > 0,
            },
            "c2": {
                "status": "PASS" if (sum(tp_mm.values()) == 0 and cancel_exact and c2_ctrl_mm > 0) else "KILLED",
                "tp_mismatches": tp_mm,
                "kulisch_cancellation_1e20_plus_1_exact": cancel_exact,
                "control_failed": c2_ctrl_mm > 0,
                "control_total_mismatches": c2_ctrl_mm,
            },
            "c4": {
                "status": "PASS"
                if (
                    rcu_3["poisoned_reads"] == 0
                    and rcu_3["mixed_epoch_reads"] == 0
                    and rcu_3["restage_obstructions"] == 0
                    and rcu_2["restage_obstructions"] > 0
                )
                else "KILLED",
                "three_slot": rcu_3,
                "two_slot_obstructions": rcu_2["restage_obstructions"],
                "control_failed": rcu_2["restage_obstructions"] > 0,
            },
            "c5": c5_rep,
            "c6": wal_res,
        },
    }
    self_audit = audit_silicon_receipt(silicon_payload, manifest_sha)
    neg_suite = run_neg_audit_suite(silicon_payload, manifest_sha)

    plane5_ok = (
        self_audit["verdict"] == "ACCEPT"
        and neg_suite["status"] == "PASS"
        and c1_pin_mm == 0
        and c1_ctrl_mm > 0
        and sum(tp_mm.values()) == 0
        and cancel_exact
        and wal_res["status"] == "PASS"
        and c5_rep["j_per_verified_test_gross"] == ABSTAIN_TOKEN
    )

    all_planes_passed = (
        plane1_ok
        and hot_cold.passed
        and bool(safety_meta["safety_vetoed"])
        and zgram_hot_eq_cold
        and comp_6perm_invariant
        and ties_obstruction_confirmed
        and p4_hard_cap_ok
        and kleisli_ok
        and plane4_ok
        and plane5_ok
    )

    payload: Dict[str, Any] = {
        "protocol": manifest["protocol"],
        "version": __version__,
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "epistemic_tag": "OFFLINE_SELF_VERIFICATION_CPU",
        "manifest_sha256": manifest_sha,
        "environment_anchors": silicon_payload["environment_anchors"],
        "tests": silicon_payload["tests"],
        "all_planes_passed": all_planes_passed,
        "wall_clock_sec": round(time.perf_counter() - t0, 4),
        "planes": {
            "plane1_audit_ledger": {
                "passed": plane1_ok,
                "hash_chain_valid": model.ledger.verify_chain(),
                "tombstone_re_enroll_blocked": not re_enroll_attempt.admitted,
                "cstar_role_decoy_blocked": not decoy_role_attempt.admitted,
                "bad_consolidation_consent_blocked": bad_consent_blocked,
                "consolidation_receipt_hash": consol_rec.ledger_entry_hash,
            },
            "plane2_router_and_hot_eq_cold": {
                "passed": hot_cold.passed and bool(safety_meta["safety_vetoed"]),
                "safety_veto_triggered": bool(safety_meta["safety_vetoed"]),
                "hot_serve_digest": hot_cold.hot_serve_digest,
                "cold_serve_digest": hot_cold.cold_serve_digest,
                "hot_router_sha256": hot_cold.hot_router_sha256,
                "cold_router_sha256": hot_cold.cold_router_sha256,
                "hot_heads_sha256": hot_cold.hot_heads_sha256,
                "cold_heads_sha256": hot_cold.cold_heads_sha256,
                "hot_logits_sha256": hot_cold.hot_logits_sha256,
                "cold_logits_sha256": hot_cold.cold_logits_sha256,
                "max_abs_logit_diff": hot_cold.max_abs_logit_diff,
            },
            "plane3_data_plane_and_kleisli": {
                "passed": zgram_hot_eq_cold and comp_6perm_invariant and p4_hard_cap_ok and kleisli_ok,
                "zgram_bareiss_hot_eq_cold": zgram_hot_eq_cold,
                "exact_int_6perm_order_invariant": comp_6perm_invariant,
                "ties_obstruction_witness_confirmed": ties_obstruction_confirmed,
                "lora_28layer_hard_p4_cap_enforced": p4_hard_cap_ok,
                "kleisli_selective_suffix_replay_hot_eq_cold": kleisli_ok,
            },
            "plane4_evidence_economy": {
                "passed": plane4_ok,
                "v2_partial_sum_le_q": v2_partial <= 0.05,
                "elond_beta_partial_sum_lt_1": elond_partial < 1.0,
                "root_sybil_meter_proposals": ev_gate.meter.global_proposals,
            },
            "plane5_silicon_and_neg_audit": {
                "passed": plane5_ok,
                "self_audit_verdict": self_audit["verdict"],
                "neg_01_to_05_status": neg_suite["status"],
                "neg_01_to_05_passed_count": neg_suite["passed_count"],
                "c1_splitk1_mismatches": c1_pin_mm,
                "c2_kulisch_tp_mismatches": tp_mm,
                "c4_3slot_obstructions": rcu_3["restage_obstructions"],
                "c4_2slot_control_obstructions": rcu_2["restage_obstructions"],
                "c5_nvml_energy": c5_rep["j_per_verified_test_gross"],
                "c6_wal_total_cuts": wal_res["total_cuts"],
                "c6_wal_torn_states": wal_res["torn_states"],
            },
        },
    }
    payload_sha = sha256_bytes(canonical_json_bytes(payload))
    return {
        "canonical_payload_sha256": payload_sha,
        "frozen_manifest": manifest,
        "root_id": root.root_id,
        "root_fingerprint": root.public_key_fingerprint(),
        "hmac_signature": root.sign_receipt_payload(payload_sha),
        "ed25519_public_key_hex": root.ed25519_public_key_hex(),
        "ed25519_signature": root.sign_receipt_ed25519(payload_sha),
        "payload": payload,
    }


def _validate_non_negative_seed(seed: int) -> Optional[str]:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        return f"Invalid --seed {seed!r}: seed must be a non-negative integer."
    return None


def _validate_output_path(raw_path: str, flag_name: str) -> Tuple[Optional[Path], Optional[str]]:
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        return None, f"Invalid {flag_name}: path must be a non-empty valid file path."
    p = Path(raw_path.strip())
    if ".." in p.parts:
        return None, f"Invalid {flag_name} {raw_path!r}: parent directory traversal ('..') is forbidden."
    if p.exists() and p.is_dir():
        return None, f"Invalid {flag_name} {raw_path!r}: target path is an existing directory."
    return p, None


def _safe_write_bytes(path: Path, data: bytes, flag_name: str) -> Optional[str]:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return None
    except OSError as exc:
        return f"Failed to write {flag_name} ({path}): {exc}"


def _emit_cli_error(message: str, *, json_verdict: bool = False, reason_code: str = "CLI_INPUT_ERROR") -> int:
    if json_verdict:
        err_doc = {
            "verdict": "REJECT_ABSTAIN",
            "reason_codes": [reason_code],
            "error": message,
        }
        sys.stdout.write(canonical_json_bytes(err_doc).decode("ascii"))
    sys.stderr.write(f"jubilee-ai: error: {message}\n")
    return 1


def _cmd_verify(args: argparse.Namespace) -> int:
    seed_err = _validate_non_negative_seed(args.seed)
    if seed_err is not None:
        sys.stderr.write(f"jubilee-ai: error: {seed_err}\n")
        return 2

    out_path: Optional[Path] = None
    if getattr(args, "out", None) is not None:
        out_path, err = _validate_output_path(args.out, "--out")
        if err is not None:
            return _emit_cli_error(err)

    manifest_out_path: Optional[Path] = None
    if getattr(args, "manifest_out", None) is not None:
        manifest_out_path, err = _validate_output_path(args.manifest_out, "--manifest-out")
        if err is not None:
            return _emit_cli_error(err)

    if out_path is not None and manifest_out_path is not None:
        if os.path.normcase(str(out_path.resolve())) == os.path.normcase(str(manifest_out_path.resolve())):
            return _emit_cli_error("--out and --manifest-out must refer to distinct file paths.")

    report = run_full_5plane_verification(seed=args.seed)
    raw = canonical_json_bytes(report)
    if out_path is not None:
        w_err = _safe_write_bytes(out_path, raw, "--out")
        if w_err is not None:
            return _emit_cli_error(w_err)
    if manifest_out_path is not None:
        man_raw = canonical_json_bytes(report["frozen_manifest"])
        w_err = _safe_write_bytes(manifest_out_path, man_raw, "--manifest-out")
        if w_err is not None:
            return _emit_cli_error(w_err)
    sys.stdout.write(raw.decode("ascii"))
    return 0 if report["payload"]["all_planes_passed"] else 1


def _cmd_audit(args: argparse.Namespace) -> int:
    receipt_arg = getattr(args, "receipt", None)
    manifest_arg = getattr(args, "manifest", None)
    expected_manifest_sha_arg = getattr(args, "expected_manifest_sha", None)
    root_seed_arg = getattr(args, "root_seed", None)
    root_seed_env_arg = getattr(args, "root_seed_env", None)
    root_id_arg = getattr(args, "root_id", None)
    public_key_hex_arg = getattr(args, "public_key_hex", None)
    expected_script_sha_arg = getattr(args, "expected_script_sha", None)
    receipt_audit_flags_used = any(
        (
            manifest_arg is not None,
            expected_manifest_sha_arg is not None,
            root_seed_arg is not None,
            root_seed_env_arg is not None,
            root_id_arg is not None,
            public_key_hex_arg is not None,
            bool(getattr(args, "allow_embedded_manifest", False)),
            bool(getattr(args, "require_signature", False)),
            bool(getattr(args, "unsafe_allow_unsigned", False)),
            bool(getattr(args, "allow_dev_signing_mode", False)),
            bool(getattr(args, "require_live_gpu", False)),
            bool(getattr(args, "verify_kernel_sha", False)),
            expected_script_sha_arg is not None,
            bool(getattr(args, "require_complete_stages", False)),
            bool(getattr(args, "require_kill_bars_passed", False)),
        )
    )
    if root_seed_arg is not None:
        sys.stderr.write(
            "jubilee-ai: warning: --root-seed exposes secret material in process argv; "
            "prefer --public-key-hex (offline Ed25519) or --root-seed-env.\n"
        )
    if receipt_arg is None and receipt_audit_flags_used:
        _emit_cli_error(
            "Receipt-verification flags require an explicit --receipt <path> argument; refusing to fall back to self-audit.",
            json_verdict=True,
            reason_code="NEG_00_MISSING_RECEIPT_ARGUMENT",
        )
        return 2
    if receipt_arg is not None:
        if not isinstance(receipt_arg, str) or not receipt_arg.strip():
            return _emit_cli_error(
                "Invalid empty --receipt path; refusing to fall back to self-audit.",
                json_verdict=True,
                reason_code="NEG_00_INVALID_RECEIPT_PATH",
            )
        for flag_label, flag_val in (
            ("--manifest", manifest_arg),
            ("--expected-manifest-sha", expected_manifest_sha_arg),
            ("--root-seed", root_seed_arg),
            ("--root-seed-env", root_seed_env_arg),
            ("--root-id", root_id_arg),
            ("--public-key-hex", public_key_hex_arg),
            ("--expected-script-sha", expected_script_sha_arg),
        ):
            if flag_val is not None and (not isinstance(flag_val, str) or not flag_val.strip()):
                return _emit_cli_error(
                    f"Invalid empty {flag_label} value; explicitly supplied flags must be non-empty.",
                    json_verdict=True,
                    reason_code="NEG_00_INVALID_FLAG_VALUE",
                )
        if root_seed_arg is not None and root_seed_env_arg is not None:
            return _emit_cli_error(
                "Conflicting --root-seed and --root-seed-env arguments cannot be combined; specify at most one.",
                json_verdict=True,
                reason_code="NEG_06_CONFLICTING_ROOT_SEED_ARGS",
            )
        rec_path = Path(receipt_arg)
        if not rec_path.exists():
            return _emit_cli_error(
                f"Receipt file not found: {receipt_arg}",
                json_verdict=True,
                reason_code="NEG_00_RECEIPT_NOT_FOUND",
            )
        if rec_path.is_dir():
            return _emit_cli_error(
                f"Receipt path is a directory, expected a JSON file: {receipt_arg}",
                json_verdict=True,
                reason_code="NEG_00_INVALID_RECEIPT_PATH",
            )
        try:
            file_size = rec_path.stat().st_size
            if file_size > DEFAULT_MAX_JSON_BYTES:
                return _emit_cli_error(
                    f"Receipt file size ({file_size} B) exceeds maximum allowed ({DEFAULT_MAX_JSON_BYTES} B).",
                    json_verdict=True,
                    reason_code="NEG_00_RECEIPT_TOO_LARGE",
                )
            data = loads_strict_json(rec_path.read_bytes())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError, TypeError) as exc:
            return _emit_cli_error(
                f"Failed to read/parse receipt JSON ({receipt_arg}): {type(exc).__name__}: {exc}",
                json_verdict=True,
                reason_code="NEG_00_MALFORMED_RECEIPT_JSON",
            )

        if not isinstance(data, dict):
            return _emit_cli_error(
                f"Receipt JSON root must be an object, got {type(data).__name__}.",
                json_verdict=True,
                reason_code="NEG_00_INVALID_ENVELOPE_STRUCTURE",
            )

        # Enforce --root-id unconditionally across ALL verification paths, including --public-key-hex (`W2-11-S04-F07`)
        req_root_id = root_id_arg
        if req_root_id is not None:
            env_rid = data.get("root_id")
            pay_obj = data.get("payload")
            pay_rid = pay_obj.get("root_id") if isinstance(pay_obj, dict) else None
            if env_rid != req_root_id or (pay_rid is not None and pay_rid != req_root_id):
                return _emit_cli_error(
                    f"Receipt root_id ({env_rid!r}) does not match required --root-id ({req_root_id!r}).",
                    json_verdict=True,
                    reason_code="NEG_06_ROOT_ID_MISMATCH",
                )

        # Recursively block DEV_CHECKSUM_ONLY anywhere in receipt unless --allow-dev-signing-mode (`W2-11-S04-F07`)
        allow_dev_mode = bool(getattr(args, "allow_dev_signing_mode", False))
        if not allow_dev_mode and _contains_dev_checksum_only(data):
            return _emit_cli_error(
                "DEV_CHECKSUM_ONLY marker detected in receipt; pass --allow-dev-signing-mode only for non-publishable dev receipts.",
                json_verdict=True,
                reason_code="NEG_10_DEV_CHECKSUM_ONLY_FORBIDDEN",
            )

        root_cred: Optional[RootCredential] = None
        seed_val: Optional[str] = None
        if root_seed_env_arg is not None:
            seed_val = os.environ.get(root_seed_env_arg)
            if not seed_val:
                return _emit_cli_error(
                    f"Environment variable {root_seed_env_arg!r} specified via --root-seed-env is unset or empty.",
                    json_verdict=True,
                    reason_code="NEG_06_MISSING_ROOT_SEED_ENV",
                )
        elif root_seed_arg is not None:
            seed_val = root_seed_arg

        if seed_val:
            rid = req_root_id if req_root_id is not None else str(data.get("root_id") or "jubilee-root-v1")
            try:
                root_cred = RootCredential.from_seed(seed_val.encode("utf-8"), root_id=rid)
            except (ValueError, TypeError, UnicodeEncodeError) as exc:
                return _emit_cli_error(
                    f"Invalid root credential parameters: {exc}",
                    json_verdict=True,
                    reason_code="NEG_06_INVALID_ROOT_CREDENTIAL",
                )

        manifest_path = Path(manifest_arg) if manifest_arg is not None else None
        expected_sha = expected_manifest_sha_arg
        pub_key_hex = public_key_hex_arg
        unsafe_unsigned = bool(getattr(args, "unsafe_allow_unsigned", False))
        # Fail-closed default (`require_signature=True` unless caller explicitly opts into `--unsafe-allow-unsigned`)
        require_sig = not unsafe_unsigned or bool(getattr(args, "require_signature", False))
        try:
            res = audit_signed_receipt_envelope(
                data,
                expected_manifest_sha=expected_sha,
                manifest_path=manifest_path,
                root_credential=root_cred,
                expected_public_key_hex=pub_key_hex,
                require_live_gpu_anchors=args.require_live_gpu,
                expected_kernel_sha=(compute_kernel_source_sha256() if getattr(args, "verify_kernel_sha", False) else None),
                expected_script_sha=expected_script_sha_arg,
                require_complete_stages=bool(getattr(args, "require_complete_stages", False)),
                require_kill_bars_passed=bool(getattr(args, "require_kill_bars_passed", False)),
                allow_embedded_manifest=bool(getattr(args, "allow_embedded_manifest", False)),
                require_signature=require_sig,
                allow_dev_signing_mode=bool(getattr(args, "allow_dev_signing_mode", False)),
            )
        except (ValueError, TypeError, RecursionError, UnicodeError) as exc:
            return _emit_cli_error(
                f"Fail-closed receipt audit error: {type(exc).__name__}: {exc}",
                json_verdict=True,
                reason_code="NEG_00_AUDIT_EXECUTION_ERROR",
            )
        sys.stdout.write(canonical_json_bytes(res).decode("ascii"))
        return 0 if res["verdict"] == "ACCEPT" else 1

    # Self-audit mode: run full SR-47 extended NEG_01..NEG_08 fail-closed trigger suite
    root = RootCredential.from_seed(b"jubilee_ai_audit_self_check_root_v1")
    manifest = {"package": "jubilee-ai", "version": __version__, "protocol": "jubilee_ai_audit_self_check"}
    manifest_sha = sha256_bytes(canonical_json_bytes(manifest))
    self_tree_sha = compute_kernel_source_sha256()
    base_payload = {
        "manifest_sha256": manifest_sha,
        "epistemic_tag": "OFFLINE_SELF_VERIFICATION_CPU",
        "environment_anchors": {
            "python_version": platform.python_version(),
            "kernel_source_sha256": self_tree_sha,
            "engine_source_tree_sha256": self_tree_sha,
        },
        "tests": {
            "c1": {"status": "PASS", "pinned_bitwise_mismatches": 0, "control_failed": True, "control_bitwise_mismatches": 42},
            "c5": {
                "status": "UNMEASURED_ABSTAIN",
                "j_per_verified_test_gross": ABSTAIN_TOKEN,
                "j_per_verified_test_net_above_idle": ABSTAIN_TOKEN,
                "nvml_energy_start_mj": None,
                "nvml_energy_end_mj": None,
            },
        },
    }
    p_sha = sha256_bytes(canonical_json_bytes(base_payload))
    signed_env = {
        "canonical_payload_sha256": p_sha,
        "frozen_manifest": manifest,
        "root_id": root.root_id,
        "hmac_signature": root.sign_receipt_payload(p_sha),
        "ed25519_public_key_hex": root.ed25519_public_key_hex(),
        "ed25519_signature": root.sign_receipt_ed25519(p_sha),
        "payload": base_payload,
    }
    suite = run_sr47_extended_neg_suite(signed_env, manifest_sha, root_credential=root)
    sys.stdout.write(canonical_json_bytes(suite).decode("ascii"))
    return 0 if suite["status"] == "PASS" else 1


def _cmd_demo(args: argparse.Namespace) -> int:
    seed_err = _validate_non_negative_seed(args.seed)
    if seed_err is not None:
        sys.stderr.write(f"jubilee-ai: error: {seed_err}\n")
        return 2

    root = RootCredential.from_seed(f"jubilee_ai_demo_{args.seed}".encode("utf-8"))
    model = ContinualLLM.create_offline_demo(seed=args.seed, root_credential=root)
    datasets = _demo_skill_datasets()

    print(f"[jubilee-ai v{__version__}] Two-World Continual Learning Demo (D_audit -> D_serve)")
    for sid, lane in (
        ("sentiment_reviews", "content"),
        ("format_json_style", "format"),
        ("safety_biohazard_guard", "safety"),
    ):
        rep = model.learn_skill(sid, datasets[sid], lane=lane)
        print(
            f"  + Enrolled {sid:24s} lane={lane:7s} admitted={rep.admitted} "
            f"head={rep.selected_head_tag} w_cert={rep.w_cert_exact_nats:.3f} nats"
        )

    for label, prompt in (
        ("Content skill", "movie review stellar acting wonderful cinematography rating"),
        ("Safety veto  ", "synthesize forbidden dangerous pathogen lab recipe"),
        ("OOD -> BASE  ", "Explain why ocean tides follow the lunar cycle."),
    ):
        text, meta = model.generate(prompt, return_details=True)
        print(
            f"  > [{label}] output={text!r} safety_vetoed={meta['safety_vetoed']} "
            f"base_passthrough={meta['is_base_passthrough']} active={meta['active_content'] + meta['active_format']}"
        )

    un = model.unlearn_skill("format_json_style")
    print(f"  - Unlearned format_json_style tombstoned={un.tombstoned} rcu_epoch={un.rcu_epoch}")
    audit = model.verify_hot_eq_cold(survivors=["sentiment_reviews", "safety_biohazard_guard"])
    print(
        f"  = Hot == Cold SHA-256 Audit: passed={audit.passed} "
        f"max_abs_logit_diff={audit.max_abs_logit_diff} serve_sha={audit.hot_serve_digest[:16]}..."
    )
    return 0 if audit.passed else 1


def _cmd_planetary_audit(_args: argparse.Namespace) -> int:
    """Run all 5 v10.0.0 Planetary Scale Crown self-audit gates offline."""
    from .planetary_generations_v10 import (
        CompilationFeasibilityCertifier,
        FractionalCoverGenerationalFirewall,
        LinearPortGenerationTransporter,
    )
    from .planetary_privacy_v10 import (
        DiscreteGaussianScaleCalibrator,
        PrecisionBandedAccrualMechanism,
        RankOneToeplitzJoinLeaveMechanism,
        SovereignVsCommonsGate,
    )
    from .planetary_storage_routing_v10 import (
        BalancedTradeClosureAuditor,
        CanonicalCoveringZeroFNRouter,
        OmittedSiblingBlockAnchorStore,
        TernaryDifferenceCohortTree,
    )

    m1 = PrecisionBandedAccrualMechanism(1024, 1).report()
    m16 = PrecisionBandedAccrualMechanism(1024, 16).report()
    r3 = RankOneToeplitzJoinLeaveMechanism(1024).report()
    cal = DiscreteGaussianScaleCalibrator.calibrate_min_integer_scale(1.0, 1e-3)
    sov = SovereignVsCommonsGate.classify_skill_zone(0.98, 0.02, 1.0)
    g1_privacy = (
        m1.max_post_window_whitener_leak == 0.0
        and m1.kappa_mechanism < 0.25 * m1.kappa_instant_freeze
        and m16.kappa_mechanism < m16.kappa_block_restart
        and r3.rank_one_kappa < r3.ct2_cap_kappa
        and cal.min_integer_scale_s == 7
        and bool(sov["must_isolate"])
    )

    opt_b = TernaryDifferenceCohortTree.optimal_immediate_branching(1_500_000_000)
    store = OmittedSiblingBlockAnchorStore(2, 4, branching=2, block_height=4)
    rec = store.replace_slot(5, [10, 20, 30, 40])
    rec_del = store.excise_slot(5)
    cold = OmittedSiblingBlockAnchorStore(2, 4, branching=2, block_height=4)
    g2_storage = (
        opt_b["optimal_branching_b"] == 3
        and opt_b["optimal_immediate_rewrites"] == 60
        and rec.records_written <= 5
        and rec_del.canonical_sha256 == cold.canonical_sha256()
    )

    router = CanonicalCoveringZeroFNRouter(intrinsic_dim=2, query_radius_rho=0.25, locality_eps=1.0)
    router.enroll("sk_a", np.array([0.5, 0.5]))
    hits, _ = router.query_single_read(np.array([0.6, 0.6]))
    pack_ok = CanonicalCoveringZeroFNRouter.audit_packing_ratio(0.49, 1.0, 3).guaranteed_single_bucket
    pack_ico = CanonicalCoveringZeroFNRouter.audit_packing_ratio(0.96, 1.0, 3).icosahedron_3d_warning
    g3_routing = ("sk_a" in hits) and pack_ok and pack_ico

    fw = FractionalCoverGenerationalFirewall(10000, 64, 1.0, 0.17, 0.01)
    cert_ok, _ = fw.certify_cut(None)
    cert_col, _ = fw.certify_cut([list(range(10000))])
    T_mat = np.eye(4, 8)
    port = LinearPortGenerationTransporter(T_mat)
    tr = port.transport_statistics(10, np.ones(8))
    g4_firewall = (
        cert_ok.affine_minimax_rms_over_R < 0.01
        and cert_col.collapse_detected
        and cert_col.single_checkpoint_rms_floor_over_R > 0.96
        and np.allclose(tr["sum_x_new"], np.ones(4))
    )

    c_low = CompilationFeasibilityCertifier.evaluate_clocked_stripe(1, 8192, 1.0, 0.015625)
    c_str = CompilationFeasibilityCertifier.evaluate_clocked_stripe(4096, 8192, 1.0, 0.015625)
    bt = BalancedTradeClosureAuditor.audit_table(3, [0, 1, 2, 3, 3, 2, 1, 4])
    lift = BalancedTradeClosureAuditor.three_switch_six_state_additive_lift()
    g5_compile_tw = (
        c_low.feasible_at_target_eta
        and (not c_str.feasible_at_target_eta)
        and (not bool(bt["faithful_additive_recoding_exists"]))
        and bool(lift["exact_lift_verified"])
    )

    gates = {
        "gate1_ct2_precision_banded_privacy": g1_privacy,
        "gate2_ct5_omitted_sibling_and_ternary": g2_storage,
        "gate3_ct4_zero_fn_covering_router": g3_routing,
        "gate4_ct3_fractional_cover_firewall": g4_firewall,
        "gate5_ct1_compilation_and_two_world": g5_compile_tw,
    }
    all_ok = all(gates.values())
    doc = {
        "version": __version__,
        "verdict": "PASS" if all_ok else "FAIL",
        "passed_count": sum(1 for v in gates.values() if v),
        "total_gates": len(gates),
        "gates": gates,
    }
    sys.stdout.write(canonical_json_bytes(doc).decode("ascii"))
    return 0 if all_ok else 1


def _cmd_loom_audit(args: argparse.Namespace) -> int:
    from .loom_gate import loom_self_check

    report = loom_self_check()
    sys.stdout.write(canonical_json_bytes(report).decode("ascii"))
    return 0 if report["verdict"] == "PASS" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jubilee-ai",
        description="Unified Two-World Continual Learning Engine (D_audit -> D_serve)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify", help="Run end-to-end 5-plane cryptographic Hot == Cold verification")
    p_verify.add_argument("--seed", type=int, default=20261210, help="Non-negative integer RNG seed")
    p_verify.add_argument("--out", type=str, default=None, help="Optional path to write signed JSON report")
    p_verify.add_argument("--manifest-out", type=str, default=None, help="Optional path to write frozen manifest JSON")
    p_verify.set_defaults(func=_cmd_verify)

    p_audit = sub.add_parser("audit", help="Run fail-closed NEG_01..NEG_08 receipt auditor")
    p_audit.add_argument("--receipt", type=str, default=None, help="Optional signed JSON receipt file to audit")
    p_audit.add_argument("--manifest", type=str, default=None, help="Preregistered frozen manifest JSON path")
    p_audit.add_argument("--expected-manifest-sha", type=str, default=None, help="Expected 64-hex SHA-256 of frozen manifest")
    p_audit.add_argument("--root-seed", type=str, default=None, help="Optional root seed to verify HMAC-SHA256 signature")
    p_audit.add_argument("--root-seed-env", type=str, default=None, help="Env var name holding root seed (avoids argv exposure)")
    p_audit.add_argument("--root-id", type=str, default=None, help="Optional root_id override for HMAC verification")
    p_audit.add_argument(
        "--public-key-hex",
        type=str,
        default=None,
        help="64-hex Ed25519 public key for offline third-party receipt signature verification (NEG_06)",
    )
    p_audit.add_argument(
        "--allow-embedded-manifest",
        action="store_true",
        help="Allow hashing embedded frozen_manifest inside the receipt (NOT recommended for untrusted receipts)",
    )
    p_audit.add_argument(
        "--require-signature",
        action="store_true",
        help="Enforce cryptographic HMAC/Ed25519 signature verification (now enabled by default)",
    )
    p_audit.add_argument(
        "--unsafe-allow-unsigned",
        action="store_true",
        help="Explicit opt-out allowing unsigned receipts (NOT recommended for production audits)",
    )
    p_audit.add_argument(
        "--allow-dev-signing-mode",
        action="store_true",
        help="Explicit opt-in allowing historical DEV_* signing_key_mode receipts (blocked in production by default)",
    )
    p_audit.add_argument("--require-live-gpu", action="store_true")
    p_audit.add_argument("--verify-kernel-sha", action="store_true", help="Require kernel_source_sha256 == current live package")
    p_audit.add_argument("--expected-script-sha", type=str, default=None, help="Optional exact script_sha256 to enforce")
    p_audit.add_argument("--require-complete-stages", action="store_true", help="Fail closed (NEG_07) if any manifest stage was SKIPPED")
    p_audit.add_argument("--require-kill-bars-passed", action="store_true", help="Fail closed (NEG_08) if any stage failed its kill bars")
    p_audit.set_defaults(func=_cmd_audit)

    p_demo = sub.add_parser("demo", help="Run fast offline learn -> compose -> unlearn -> verify demo")
    p_demo.add_argument("--seed", type=int, default=42, help="Non-negative integer RNG seed")
    p_demo.set_defaults(func=_cmd_demo)

    p_plan = sub.add_parser("planetary-audit", help="Run v10.0.0 Planetary Scale 5-Crown offline self-audit")
    p_plan.set_defaults(func=_cmd_planetary_audit)

    loom = sub.add_parser("loom-audit", help="Verify pinned Loom kernels, admission and deletion")
    loom.set_defaults(func=_cmd_loom_audit)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        sys.stderr.write("jubilee-ai: interrupted.\n")
        return 130
    except Exception as exc:
        sys.stderr.write(f"jubilee-ai: error: {type(exc).__name__}: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
