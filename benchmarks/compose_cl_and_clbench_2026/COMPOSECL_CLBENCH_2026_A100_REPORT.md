# Jubilee AI v10.3.3 — Official 2026 Long-Horizon Continual Learning Crucible Report
## Johns Hopkins `ComposeCL` (arXiv:2609.06986, `Qwen/Qwen3-4B-Base`) & UC Berkeley `CL-Bench 1.0` Live SQLite Drift (`Qwen/Qwen3-8B`)

**Archived Sealed A100 Run (`v10.3.3`, benchmark ID `jubilee_v10_3_1_official_2026_composecl_and_clbench_a100`):** `NVIDIA A100-SXM4-80GB`, PyTorch `2.6.0+cu124`, NumPy `2.2.2`, elapsed **`1,140.3 s`** (`19.0 min`)  
**Sealed Receipt:** [COMPOSECL_CLBENCH_2026_A100_RECEIPT.json](./COMPOSECL_CLBENCH_2026_A100_RECEIPT.json)  
**Ed25519 Payload SHA-256:** `dd904e46a733a895d69e64f7b1635713199fa227c558ae65252952060a8841ed` (`offline_verified: true`, `EPHEMERAL_SESSION_CSPRNG_NON_PRODUCTION` key `f32e754bc44f3a3f...`)  
**Engine Source Tree SHA-256 (at run time):** `9578bf9804ec5b61b1f3b92d663d057c2f2fefb1d88e145915336a14da0e0e47` *(archived pre-Wave-II source tree; post-run harness fixes in `run_composecl_clbench_a100_modal.py` are tracked separately in `COMPOSECL_CLBENCH_2026_MANIFEST.sha256`; `composecl_clbench_2026_proof.png` is preserved from the earlier `v10.3.1` visual layout)*  
**Frozen Base Weight Integrity (`DelSHA == 0`):**
- `Qwen/Qwen3-4B-Base`: `e81ad43b74360d44...` (`frozen_base_delsha_zero: true` before & after all acts)
- `Qwen/Qwen3-8B`: `fa38fd4d14eb7ced...` (`frozen_qwen3_8b_delsha_zero: true` before & after all acts)
- Official `cozheyuanzhangde/compose-cl` static data archive SHA-256: `51298cd356dd55d7...` (static JSON/JSONL read-only; zero third-party executable scripts run)

---

## 1. Act 1A — Official JHU `ComposeCL` Strict Parametric-Only Crucible (`Qwen/Qwen3-4B-Base`, `LLM-QA` T0..T19 = 2,000 Items)

Exact `ComposeCL` training setup (`LoRA r=32, alpha=64, dropout=0.05` on all attention + MLP projections, `lr=5e-4`, `10 epochs`, BF16), evaluated on 500 stratified queries across Tasks 0..19 plus official `ComposeCL` `MMLU-Redux` (200 items, exact letter-loglik) and `GSM8K` (60 items, `\boxed{}`):

| Arm (`Qwen/Qwen3-4B-Base`) | Raw QA Text Stored | Task IDs at Inference | Final `T0..T19` Retention | Early `T0..T14` Retention | BWT (`T0..T18`) | Official `MMLU-Redux` (200) | Official `GSM8K` (60) | General Mean | Base `DelSHA == 0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Frozen Base** | `0 B` | No | `0.20%` | `—` | `—` | `68.50%` | `78.33%` | `73.41%` | Yes |
| **`Naive Merged SeqLoRA`** (exact JHU baseline) | `0 B` | No | `24.80%` | `11.73%` | `-77.89 pp` | `43.50%` (`-25.0 pp`) | `5.00%` (`-73.3 pp`) | **`24.25%` (`-49.2 pp` collapse)** | No |
| **`Jubilee Strict Parametric` — Track 1A (`ARGUS` 1-Centroid, 2 KB/task)** | **`0 B`** | **No** | **`83.00%`** (`87.2%` route; `74.0%` w/ strict OOD gate, `65` abstained) | **`85.07%`** | **`-10.53 pp`*** | **`68.50%`** (`0/200` changed) | **`78.33%`** (`0/60` changed) | **`73.41%` (`0.00 pp` drift!)** | **Yes** |
| **`Jubilee Strict Parametric` — Track 1B (`KeyHash64`, 8 B/key, `0` answers)** | **`0 B`** | **No** | **`94.80%`** (`100.0%` route) | **`95.73%`** | **`0.00 pp`** | **`68.50%`** (`0/200` changed) | **`78.33%`** (`0/60` changed) | **`73.41%` (`0.00 pp` drift!)** | **Yes** |

*\*Routing-vs-retention scope disclosure:* Immediate evaluation uses each task's true cartridge (`94.80%` mean), while Track 1A final evaluation routes across all 20 centroids (`87.2%` route accuracy), yielding **`track1a_argus_1centroid_bwt_pp = -10.53 pp`** from centroid-routing interference (while per-adapter weights remain frozen with `0.00 pp` weight drift). Only Track 1B (`KeyHash64`, `100.0%` route) achieves **`bwt_pp = 0.00 pp`**.
- **Live Surgical Excision (`Tasks 5..9` deleted):** Excised tasks drop `94.8% → 0.8%` (base chance); all **`15`** surviving tasks checked (`excise_survivor_tasks_checked = 15`) have max absolute logit diff = **`0.000000`** (`Hot == Cold`, bit-exact).

---

## 2. Act 1B — Full 100-Task × 3-Dataset (All 25,000 Official JHU Items) Wall-F1 Routing & OOD Audit

Honest Agur's-Law verification of Jubilee's own Lean 4 **Wall F1** across all 300 tasks (`200 KB` total for 100 `ARGUS` `Q15` centroids — zero raw text — vs. `40–80 KB` for 64-bit query hashes with zero answers stored):

| Official JHU Dataset (100 Tasks Each) | Total Items | `ARGUS` 1-Centroid Top-1 (`0` raw keys) | `ARGUS` 1-Centroid Top-5 | OOD Gate General Abstain (`MMLU+GSM8K`) | `KeyHash64` Routing (`0` answers stored) | `KeyHash64` General False Hits |
|---|---:|---:|---:|---:|---:|---:|
| **`LLM-QA`** (100 coherent semantic topics) | `10,000` | **`75.08%`** | **`95.02%`** | `98.85%` (`83.72%` in-domain pass) | **`100.00%`** (`0` collisions) | **`0`** |
| **`Real-QA`** (100 globally remixed QA tasks) | `5,000` | **`24.84%`** *(Wall F1!)* | `53.54%` | `98.85%` (`10.94%` pass) | **`99.88%`** (`6` cross-task duplicate Qs) | **`0`** |
| **`Symbol-QA`** (100 random 6-char key tasks) | `10,000` | **`7.71%`** *(Wall F1!)* | `24.11%` | `98.85%` (`99.69%` pass) | **`100.00%`** (`0` collisions) | **`0`** |

**Scientific takeaway:** On topic-coherent tasks (`LLM-QA`), pure 1-centroid semantic routing without storing raw keys achieves **`75.08%` Top-1 / `95.02%` Top-5** across 100 tasks. On globally remixed `Real-QA` (`24.84%`) and uniformly random `Symbol-QA` (`7.71%`), semantic centroids hit the exact information-theoretic **Wall F1** — while `64-bit` key signatures (storing zero answer bits) close routing to **`99.88%–100.00%`**.

---

## 3. Act 2 — Full 300-Task (25,000-Item) Jubilee v10.3 External Continual Memory + Live 20-Task GDPR Excision

> **Explicit Scope Disclosure:** Act 2 is a **non-parametric external continual memory** track (`TwoWorldHybridMemory` + freestanding C99 `NativeSpliceTree` + `PORTICO` Sticky `C*` on frozen `Qwen/Qwen3-4B-Base`, `DelSHA == 0`) — explicitly distinguished from `ComposeCL`'s weight-only setting.

| Official JHU 100-Task Dataset | Enroll Time | Query Mean | `R@1` (`T0..T99`, 300q) | Live `Qwen3-4B-Base` `\boxed{}` E2E | Live 20-Task Excise (`T10..T29`) | `Hot == Cold` (`DelSHA == 0`) | Ed25519 `SPLICE × PORTICO` Proofs | Excised Leaks (`100q`) | Sticky `C*` Blocked | Surviving 80 Tasks `R@1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Symbol-QA`** (`10,000`) | `547.57 ms` | `0.570 ms` | **`100.00%`** | **`89.67%`** | `2,000` in **`28.32 ms`** | **True** | `10/10` (`1,004 B`), `10/10` tamper | **`0 / 100`** | `50 / 50` | **`100.00%`** |
| **`LLM-QA`** (`10,000`) | `663.40 ms` | `0.665 ms` | **`100.00%`** | **`95.00%`** | `2,000` in **`35.09 ms`** | **True** | `10/10` (`1,020 B`), `10/10` tamper | **`0 / 100`** | `50 / 50` | **`100.00%`** |
| **`Real-QA`** (`5,000`) | `387.73 ms` | `0.378 ms` | **`99.67%`** | **`90.33%`** | `1,000` in **`20.66 ms`** | **True** | `10/10` (`987 B`), `10/10` tamper | **`2 / 100`*** | `50 / 50` | **`100.00%`** |

*\*Honest disclosure on `Real-QA` (`2/100` excised substring hits):* In `Real-QA`, 6 duplicate/near-duplicate public QA questions and short common factual substrings appear across multiple tasks, so deleting `T10..T29` still leaves a matching surviving-task record whose text contains the same short answer substring in 2/100 substring checks (while `NativeSpliceTree` verified `Hot == Cold`, `DelSHA == 0`, and `50/50` Sticky `C*` blocks).

---

## 4. Act 3 — Official UC Berkeley `CL-Bench 1.0` Live SQLite Drift (`products.db` 398 MB → `products_drifted.db` 432 MB, `Qwen/Qwen3-8B`)

Executed live SQLite queries generated by frozen `Qwen/Qwen3-8B` (`DelSHA == 0`) directly against the official **397.91 MB `products.db`** (all 30 Pre-Drift questions) and **432.15 MB `products_drifted.db`** (all 20 Post-Drift questions):

- **Real Schema Diff Automatically Detected:** Added tables `attrs_g3_legacy`, `product_attributes_g3`; removed `attrs_g3`; added columns `fdbk_g1.verified_status`, `fdbk_g3.{review_month, review_year}`, `items_g1.status`, `items_g2.prc_v2`.
- **Jubilee Cryptographic Excision of 4 Drifted Rules (`ATTRS_G3`, `ITEMS_G1_STATUS`, `PRICE_G2`, `TS_G3`):** All 8 valid Phase-1 structural rules preserved untouched, **`Hot == Cold` (`DelSHA == 0`)**, **`4/4` Ed25519 `SPLICE × PORTICO` proofs (`657 B` median)**, **`bitemporal_sticky_zombie_blocked = True`**.

| Official `CL-Bench 1.0` Phase & Arm (`Qwen/Qwen3-8B`, `DelSHA == 0`) | SQL Executed OK | Exact Correct | Accuracy | Stale Price Trap Hits (`7` eligible Qs) |
|---|---:|---:|---:|---:|
| **Phase 1 Pre-Drift (30 Qs on `products.db`) — `Stateless Qwen3-8B`** | `28 / 30` | `3 / 30` | `10.00%` | `0` |
| **Phase 1 Pre-Drift (30 Qs on `products.db`) — `Jubilee Memory Qwen3-8B`** | `23 / 30` | **`10 / 30`** | **`33.33%`** (`3.33×` lift!) | `0` |
| **Phase 2 Post-Drift (20 Qs on `products_drifted.db`) — `Stateless Qwen3-8B`** | `17 / 20` | `0 / 20` | `0.00%` | `7` |
| **Phase 2 Post-Drift (20 Qs on `products_drifted.db`) — `Stale-Prior-Only Qwen3-8B`** | `13 / 20` | `3 / 20` | `15.00%` | `7` |
| **Phase 2 Post-Drift (20 Qs on `products_drifted.db`) — `Jubilee Bitemporal + SPLICE`** | `17 / 20` | **`5 / 20`** | **`25.00%`** (`+25 pp` vs Stateless, `+10 pp` vs Stale-Prior) | **`0`** (`7 → 0`!) |
| **Phase 2 Post-Drift (20 Qs on `products_drifted.db`) — `Naive Append-RAG`*** | `17 / 20` | **`7 / 20`** | **`35.00%`** | **`0`** |

*\*Honest Agur's-Law Analysis of `Naive Append-RAG` (`7/20`) vs. `Jubilee Bitemporal + SPLICE` (`5/20`):*
Jubilee cleanly eliminated **all `7/7` stale price traps** (`0` hits vs `7` for Stateless & Stale-Prior-Only; note Q114 failed SQL preparation in three arms and was flagged in Stale-Prior-Only) and lifted accuracy `0% → 25%` (`+10 pp` over Stale-Prior-Only) with bit-exact cryptographic excision of the 4 migrated rules (`12` live rule entries for `12` keys). On this 12-key prompt, `Naive Append-RAG` received **`16` entries (`12` Phase-1 entries + `4` appended `[Added Note]` entries carrying `"MIGRATED ... NEVER use stale"` for the 4 changed keys)** and scored 2 questions higher (`7/20` vs `5/20`). One plausible **hypothesis** (not yet tested with controlled prompt-order or length ablations) is that explicit migration labels plus seeing both before/after table names aided `Qwen3-8B` on `drift_legacy_table` comparison questions — directly motivating non-GDPR `deprecates_label` migration notes alongside bitemporal supersession + excision when stale priors dominate retrieval (`Stale-Prior-Only`: `15.0%`, `7` stale traps).
