# Jubilee (`jubilee_ai` v10.3.2) Deployment Security & Hardware Isolation Guide

This document defines the non-negotiable hardware, cryptographic, and operational security boundaries for production multi-tenant deployments of **Jubilee (`jubilee_ai` v10.3.2, Apache-2.0)**. Every claim carries an explicit epistemic tag (`[PROVED in Lean 4]`, `[EMPIRICAL on Silicon]`, `[OBSTRUCTION]`, `[DESIGN SPEC]`, or `[UNMEASURED - ABSTAIN]`).

---

## 0. Upfront Scope & Non-Claims (Read Before Deploying)

1. **Frozen-Backbone Modular Adapter & Exact-Integer Memory Engine (Not Continual Base-Weight Pretraining):** Jubilee keeps the pretrained foundation backbone frozen and isolates revocable updates into modular adapters, exact-integer memory indexes (`ARGUS`, `CHORD`, `TwoWorldHybridMemory`), and dual-tree Merkle audit structures (`SPLICE × PORTICO`). Calling `ContinualLLM.consolidate_to_class_w(..., graduate_from_revocable=True)` fails closed with `NotImplementedError` because weight-level distillation is not performed automatically and active skills are never silently excised.
2. **Logical Serving-State Excision (`DelSHA == 0`) ≠ Physical Flash Erasure or Legal Compliance by Itself:** `Hot == Cold` / `DelSHA == 0` proves bit-exact removal from the live serving state (`D_serve`) and GPU/host arenas. It does **not** by itself perform physical SSD/NAND flash wear-leveling erasure (NIST SP 800-88r2), sanitize OS page/swap caches or external backups, or constitute legal GDPR Article 17 compliance without organizational retention controls, physical storage sanitization, and cryptographic key destruction.
3. **Core Verified Runtime vs. Six Analytical Reference Modules:** Production/verified serving and audit modules are distinct from six explicitly marked `[ANALYTICAL_REFERENCE_MODEL — NOT PRODUCTION HARDWARE/RUNTIME]` modules (`silicon_robotics_v4.py`, `obstruction_gates_v4.py`, `deep_growth_and_sensing_v4.py`, `causal_unlearning_v4.py`, `stigmergic_multihop_v6.py`, `frontier_arch_silicon_v9.py`), which encode analytical bounds and toy simulations for formal correspondence tests and must not be deployed as hardware drivers or production schedulers.
4. **Native C99 Shared-Library Loading Hygiene (`v10.3.2`):** `splice_radix.py` and `chord_index.py` compile freestanding C99 libraries atomically into a private per-user `0o700` cache directory (rejecting symlinks, reparse points, and group/world-writable directories) and verify the binary's SHA-256 digest against its bound source/binary sidecar immediately prior to `ctypes.CDLL(...)`.
5. **Archived Receipt Signing-Mode Disclosure:** Archived `v2.1`–`v10.0` A100 receipts were signed under `ENV_PROVIDED` Ed25519 keys; archived `v10.1`–`v10.3` A100 benchmark receipts (`BGE_M3_V2_SCALE_RECEIPT.json`, `V10_2*`, `V10_3_0_MOONSHOT_A100_RECEIPT.json`) were signed under `EPHEMERAL_SESSION_CSPRNG` session keys (proving internal payload integrity and binding to the run's public key, **not** an external HSM-anchored production key).

---

## 1. GPU L2 Cache Side-Channel Floor (`C.7` Linear Scrub `M1`: `0.0286` Bits) & Mandatory Hardware Isolation

### 1.1 Empirical Hardware Boundary (`[EMPIRICAL on Silicon]` / `[OBSTRUCTION]`)

Software-only GPU cache scrubbing **does NOT provide 0-bit hardware L2 tenant confidentiality**:

- On live **NVIDIA Ada Lovelace L4** silicon (`48 MiB` / `50.33 MB` L2 [`50,331,648` bytes], CUDA 13.0, Driver `620.70.06`):
  - **Unmitigated shared L2 (`CTRL_OFF`)**: `0.9862` bits mutual information (`914.8 bits/s` leakage).
  - **Linear 2×-L2 scrub + `cudaCtxResetPersistingL2Cache` (`M1` / Pass-5 C.7)**: retains a **`0.0286`-bit L2 cache timing floor** (Boss-4 L4 `M1`: `0.0255` bits; both exceed the `0.001`-bit kill bar by >25×).
  - **Randomized-stride L2/TLB scrub + quantized epoch jitter (`M4`)**: reduces leakage to `0.000351` bits (`95% CI [0.0, 0.000701]`, `9.86 ms` p50 mitigation latency) — strictly **bounded**, NOT proven 0-bit hardware privacy across arbitrary co-resident GPU microarchitectural channels (L2 set replacement policy, TLB state, memory controller bank conflicts, and shared power/frequency telemetry).
- **`[PROVED in Lean 4]` (Abstract Slice Model in `lean/SR47SiliconCertification.lean` — `VF-0061`):**
  - `shared_l2_nonzero_distinguisher_witness`: Proves that any observer mapping `obsB : Bool -> Nat` with `obsB false != obsB true` witnesses non-constant distinguishability (`¬ ∀ b0 b1, obsB b0 = obsB b1`); it does not model physical microarchitecture directly.
  - `mig_physical_isolation_zero_l2_interference`: Models disjoint spatial L2 slice projection only; it does **NOT** prove zero physical leakage across unpartitioned MIG package channels (shared DVFS/clock throttling, package power telemetry, PCIe root-complex contention). Where strict multi-tenant side-channel resistance is required, deploy **dedicated physical GPUs/hosts with fixed clocks** rather than shared MIG packages alone.

> **SECURITY RULE (`[DESIGN SPEC]`):** **NEVER** deploy multi-tenant workloads requiring strict cryptographic/tenant confidentiality on a shared, non-MIG GPU using software L2 scrubbers alone. Use **NVIDIA MIG (Multi-Instance GPU)** for disjoint spatial L2/DRAM partitions on supported datacenter GPUs, or **dedicated physical GPU/host isolation with fixed clocks** wherever shared package-level DVFS/power/PCIe channels are in scope.

---

### 1.2 Exact NVIDIA MIG Provisioning Commands (A100 / H100 / H200 / B200)

NVIDIA MIG hardware-partitions SMs, **L2 cache slices**, memory controllers, and DRAM bandwidth across isolated GPU Instances (GIs). Use the commands below on MIG-capable GPUs (`A100`, `A30`, `H100`, `H200`, `B200`):

```bash
# 1. Inspect GPU index and verify MIG capability
nvidia-smi --query-gpu=index,name,mig.mode.current,mig.mode.pending --format=csv

# 2. Enable MIG mode on GPU 0 (requires host/GPU reset if not already active)
sudo nvidia-smi -i 0 -mig 1
# If pending != current, reset the GPU (ensure no processes are attached):
sudo nvidia-smi -i 0 --gpu-reset

# 3. List supported MIG GPU Instance (GI) profiles on this card
nvidia-smi mig -i 0 -lgip

# 4a. Provision isolated tenant slices — Example for A100-80GB / H100-80GB:
#     Creates two 1g.10gb slices + one 2g.20gb slice + one 3g.40gb slice with disjoint L2/DRAM
sudo nvidia-smi mig -i 0 -cgi 1g.10gb,1g.10gb,2g.20gb,3g.40gb -C

# 4b. Example for A100-40GB (7 identical 1g.5gb isolated tenant partitions):
# sudo nvidia-smi mig -i 0 -cgi 19,19,19,19,19,19,19 -C

# 5. List generated hardware MIG device UUIDs
nvidia-smi -L
# Output example:
#   GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-...)
#     MIG 1g.10gb  Device 0: (UUID: MIG-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx)
#     MIG 1g.10gb  Device 1: (UUID: MIG-yyyyyyyy-yyyy-yyyy-yyyy-yyyyyyyyyyyy)

# 6. Pin each tenant process/container strictly to its own MIG UUID (NEVER share UUIDs!)
#    Note: `jubilee_ai.cli verify` runs an offline CPU application smoke check; verify MIG
#    hardware placement separately via `nvidia-smi -L` and container device-plugin telemetry.
CUDA_VISIBLE_DEVICES=MIG-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx \
  python -m jubilee_ai.cli verify
```

#### Kubernetes / Container Runtime Binding (`[DESIGN SPEC]`)

1. Configure NVIDIA GPU Operator / Device Plugin with `mig-strategy=mixed` (or `single`):
   ```bash
   kubectl label nodes <node-name> nvidia.com/mig.config=all-1g.10gb --overwrite
   ```
2. Request exactly one exclusive MIG resource per tenant Pod (`nvidia.com/mig-1g.10gb: 1`), set `securityContext.allowPrivilegeEscalation: false`, and disable `MPS` (Multi-Process Service), because CUDA MPS **shares** L2 cache and address-translation resources across clients.

---

### 1.3 Non-MIG GPUs (NVIDIA L4, T4, L40S, Consumer RTX)

GPUs without hardware MIG support (including **NVIDIA L4**, where the `0.0286`-bit floor was empirically measured):

- **Single-Tenant / Physical-GPU-Per-Tenant Only:** Assign one entire physical GPU (`CUDA_VISIBLE_DEVICES=<gpu_idx>`) exclusively to a single trust domain.
- **Tenant Reassignment Reset:** Before reassigning a physical non-MIG GPU from Tenant A to Tenant B, terminate all Tenant A CUDA contexts, execute `sudo nvidia-smi --gpu-reset -i <gpu_idx>` (or reboot the VM/microVM), and verify zero lingering processes via `nvidia-smi pmon -c 1`.

---

## 2. Two-World Credential Custody (`D_audit ->> D_serve`)

1. **Strict Root Credential Isolation (`RootCredential`) (`[DESIGN SPEC]`):**
   - Store the 32-byte `RootCredential.secret_key` strictly inside the `D_audit` control plane (KMS / HSM / sealed Kubernetes Secret).
   - **NEVER** mount or pass `RootCredential.secret_key` into `D_serve` inference workers or Zone-U candidate proposers; exposing it breaks blinded keyed draw unpredictability (`VRFBlindedDrawOracle`, upstream spec `T4I_blinded_bound`) and allows forging `consolidate_to_class_w` consent tokens.
2. **Fail-Closed Receipt Auditing (`NEG_01..NEG_06` `[PROVED in Lean 4]` abstract model in `lean/SR47SiliconCertification.lean:sr47_v22_certified_soundness` + `NEG_07..NEG_08` Python stage/kill-bar enforcement in `src/jubilee_ai/silicon.py` `[DESIGN SPEC]`):**
   - Always verify staged live silicon receipts (`wave{3,4}_v2_receipt.json`) and SR-47 test-based receipts (`sr47_live_receipt.json`) against an **independently stored** preregistered manifest AND a separately provisioned trusted verifier key (`--public-key-hex` for asymmetric RFC 8032 Ed25519 receipts, or `--root-seed-env` for KMS/HSM-managed HMAC roots; `cli.py` enforces `--require-signature` by default and blocks `DEV_*` signing modes unless explicitly opted in for dev fixtures). Note: `--require-complete-stages` and `--require-kill-bars-passed` apply strictly to staged wave envelopes (not test-map `sr47_live_receipt.json` schemas):
     ```bash
     # Asymmetric Ed25519 production audit (staged wave envelope; zero shared secret on verifier!)
     jubilee-ai audit \
       --receipt live_receipt.json \
       --manifest frozen_manifest.json \
       --public-key-hex <TRUSTED_64HEX_ED25519_PUBLIC_KEY> \
       --require-live-gpu \
       --verify-kernel-sha \
       --require-complete-stages \
       --require-kill-bars-passed

     # Or HMAC audit for SR-47 test-map receipt (`run_sr47_live_silicon.py --mode live-gpu`)
     jubilee-ai audit \
       --receipt sr47_live_receipt.json \
       --manifest sr47_frozen_manifest.json \
       --root-seed-env JUBILEE_PROD_ROOT_SEED \
       --require-signature \
       --require-live-gpu \
       --verify-kernel-sha
     ```
   - Never rely on self-reported manifest hashes inside the receipt alone (`NEG_01` + `NEG_06` fail closed if omitted or tampered), and keep `DEV_CHECKSUM_ONLY` / `DEV_ED25519_*` fixtures strictly outside production acceptance gates.
3. **GDPR Sticky Tombstone Custody (`D_audit` Metadata Minimization) (`[DESIGN SPEC]`):**
   - Sticky `C*` tombstones prevent post-excision role shadowing (`0` decoy admissions) by keeping Tombstoned IDs/role hashes strictly inside `D_audit` (`0` bytes in `D_serve`). Under strict GDPR data-minimization rules, key tombstones with opaque salted HMAC digests (never raw PII or user identifiers) so retaining anti-readmission state leaks zero subject identity.

---

## 3. Crash-Cut Durability (`C.6`) & Storage Stack Requirements (`VF-0092`)

- **Complete Consistent Recovery Set:** A durable `TwoWorldLedger` WAL directory consists of FOUR coordinated artifacts that MUST be backed up, replicated, and restored as one atomic set (never copy `state.bin` alone!):
  1. `state.bin` — Full `CATHIMG2` checkpoint snapshot (periodically compacted).
  2. `wal.log` — Pending staged `CATHWAL2` atomic checkpoint frame (replayed or discarded monotonically on recovery).
  3. `events.wal` — Incremental `CATHDEL1` delta frames appended between full checkpoints (`O(1)` writes, truncated on compaction).
  4. `epoch.hwm` — Root-HMAC-authenticated `CATHHWM2` commit-tip high-water mark binding `(schema_domain, snapshot_epoch, commit_epoch, tip_digest)` across BOTH full snapshots and incremental `CATHDEL1` deltas (blocking stale valid `state.bin` rollback, missing-snapshot wipes, and 1-bit `events.wal` tail truncation).
- **`[PROVED in Lean 4]` + `[EMPIRICAL on Silicon]`**: `AtomicWALStore` enforces the 4-step monotonic sequence `wal.tmp -> fsync -> os.replace(wal.log) -> epoch.hwm.tmp -> fsync -> os.replace(epoch.hwm) -> state.tmp -> fsync -> os.replace(state.bin) -> unlink(wal.log)` (matching `JubileeAlgebraicArmor.lean:crashAtHWM` and `hwm_crash_dichotomy_exact`), with `recovered_tip_exact` requiring an independent off-disk monotonic freshness anchor (`external_anchor`) to detect whole-disk rollback. Verified across `400` byte-cut injections and `200` live OS `SIGKILL` / `TerminateProcess` subprocess crashes (`0` torn states vs `29` torn un-atomic control in Wave 2 `v2.1`).
- **Physical Power-Loss Scope (`[OBSTRUCTION]` / `[DESIGN SPEC]`)**: OS-level `os.fsync` and `SIGKILL` certification relies on the underlying storage controller honoring write barriers. For physical PDU power-cut guarantees in production:
  - Mount WAL directories on local POSIX filesystems with barriers enabled (`ext4` with `data=ordered,barrier=1` or `XFS`; avoid `nobarrier`, `async` NFS mounts, or volatile write-back RAM caches without battery backup).
  - Use enterprise Power-Loss-Protected (PLP) NVMe SSDs or UPS-backed hosts.

---

## 4. Known Impossibility Walls (Never Violate in Production)

| Wall / Boundary | Epistemic Status | Operational Rule |
|---|---|---|
| **Wall 4 (Transfer vs Blast)** | `[PROVED in Lean 4]` + `[EMPIRICAL on Silicon]` | Never couple mutable revocable skills across tasks; cross-task transfer enters strictly through frozen Class-W prior shrinkage (`ExactZGramLedger` `Shrink` mode). |
| **K-B5 (Predictive Cliff Probes Refuted)** | `[EMPIRICAL on Silicon]` / `[OBSTRUCTION]` | Do not add heuristic internal-pressure cliff alarms; enforce deductive hard `p4` QR-SVD spectral caps (`enforce_hard_p4_spectral_cap`) and Gain-Weighted Lemma C certificates. |
| **Exact Unlearning vs. Differential Privacy (`W04-A28` / `v6.0` Wall 5)** | `[PROVED in Lean 4]` / `[OBSTRUCTION]` / `[DESIGN SPEC]` | `IntegerSufficientStatisticBank` (`SSRS`) proves exact post-revocation state removal (`Hot == Cold`, `DelSHA == 0`), **NOT** $(\varepsilon,\delta)$-differential privacy against an adversary comparing published model outputs captured before and after a tenant's deletion. Do not claim DP protection from `SSRS` alone; pair with `reversible_dp_v6.py` (`V6M25..V6M30` discrete Gaussian projected SSRS + individual Rényi privacy odometer + hiding `ExecWitness` commitments) when snapshot-differencing adversaries are in scope. |
| **C.7 (L2 Cache Floor `M1`: `0.0286` bits; `M4` est: `0.000351` bits)** | `[EMPIRICAL on Silicon]` / `[OBSTRUCTION]` | Never claim 0-bit software-only GPU L2 confidentiality; enforce MIG for disjoint L2/DRAM slices or dedicated physical GPUs/hosts with fixed clocks wherever shared DVFS/power/PCIe channels are in scope. |
| **SR-41 (External Sink-B Side Effects)** | `[OBSTRUCTION]` | `unlearn_skill()` algebraically excises internal model/KV/router state (`Hot == Cold`, `DelSHA == 0`) — it **cannot** erase already-transmitted external API calls, published logs, or third-party webhooks. |
| **MW-E4 Multi-GPU Bandwidth Overhead** | `[EMPIRICAL on Silicon]` | 5-lazy-limb `int64` exact FP32 all-reduce (`40 B/elem`) incurs **`20×` wire bandwidth vs BF16** (`2 B/elem`) and `17.142 ms` (Wave 2 eager) / `32.33 ms` (Wave 4 Layout-B) single-GPU simulated compute on `1.44M` elements; deploy selectively where bitwise TP-invariance supersedes raw token throughput (or use `MW-E5` at `8.254 B/el` unflagged). |
| **v8.0 Wire-Only Secrecy Gate (`V8M21..V8M24`)** | `[PROVED in Lean 4]` + `[DESIGN SPEC]` | Under a fixed public header and fresh uniform salt (`V8M23`), salted `37B` `ExecWitness` frames prove 0-bit indistinguishability (`TV = 0`, `MI = 0`) strictly on the salted wire view. Per `V8M24PublicWireReleaseGate.lean`, an additional deterministic side field increases mutual information iff it separates candidate worlds on at least one mask (`hash_zero_iff`, `one_mask_leaks`, `published_hash_breaks_secrecy`), whereas a constant or mask-colliding side field retains `MI = 0` (`mask_tag_countermodel`). As a conservative operational policy, `audit_wire_release_gate` fails closed on publishing extra unsalted hashes or side fields. |
| **v8.0 Delayed Two-Wall Viability Razor (`V8M31..V8M36`)** | `[PROVED in Lean 4]` + `[DESIGN SPEC]` | Inside the exact two-wall delayed viability radius `R_max`, `certified_shared_two_wall_brake` guarantees `0` continuous-time breaches; `1 mm` outside `R_max`, NO causal controller can avoid collision under worst-case bounded disturbance (ODE model; physical HIL/MuJoCo deployment remains `[UNMEASURED - ABSTAIN]`). |
