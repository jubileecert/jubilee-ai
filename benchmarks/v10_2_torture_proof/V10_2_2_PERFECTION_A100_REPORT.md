# Jubilee AI v10.2.2 — Live NVIDIA A100-80GB Perfection Proof Report

**Modal Run:** `ap-VhS89ik0mHOgX5h8pVgKcS` (`NVIDIA A100-SXM4-80GB`, PyTorch `2.6.0+cu124`, NumPy `2.2.2`, elapsed `278.96 s`)  
**Sealed Receipt:** [`V10_2_2_PERFECTION_A100_RECEIPT.json`](V10_2_2_PERFECTION_A100_RECEIPT.json)  
**Ed25519 Payload SHA-256:** `7ead22d02caa7a94672cabd425cf07aa12786ceb3269e6d8cf7782a625d35b70` (`offline_verified: true`, **`EPHEMERAL_SESSION_CSPRNG`** signing mode; note `jubilee_ai_version: "10.2.1"` inside the archived receipt reflects the pre-tag version string before the `v10.2.2` release bump)

> **Methodological Disclosure (v10.3.2):** The `100k` and `1M` CHORD scale corpora are synthetic 2-way blends seeded from `5,183` real SciFact `BAAI/bge-m3` docs (`94.8%`–`99.5%` blended). GPU query timings (`0.986 ms`, `1.863 ms`) time device search and survivor transfer, excluding host query packing and host top-k sorting.
> **Provenance Disclosure (v10.3.3):** Historical run-time C/CUDA/Lean source hashes are recorded as provenance comments in [`V10_2_2_PERFECTION_MANIFEST.sha256`](V10_2_2_PERFECTION_MANIFEST.sha256) so post-run `v10.3.2`/`v10.3.3` hardening patches to live `src/`/`lean/` sources remain clearly separated from the immutable archived A100 receipt.

---

## Executive Summary

| Act | System / Benchmark | Key Verified Result (`[EMPIRICAL on Silicon]`) | Exactness / Invariant |
|---|---|---|---|
| **Act A (100k CPU)** | Single-Threaded C99 Per-Vector `hi8` (`100k × 1024` synthetic 2-way blends seeded from `5,183` real SciFact `BAAI/bge-m3` docs) | **`17.434 ms` p50** (`3.13×` faster than OpenBLAS `flat_f64` `54.646 ms`; `1.50×` faster than `Q7 f32` `26.190 ms`); **`93.88%` pruned**; enroll `4.69 s` (`18.0×` vs `v10.2.1` `84.4 s` / `17.6×` vs `v10.2.0` `82.39 s`) | **`0/50`** mismatches vs `int64`, **`5/5` `Hot == Cold`** |
| **Act A (100k GPU)** | Hardware A100 CUDA DP4A (`jubilee_chord_cuda.cu`, `100k × 1024`) | **`0.986 ms` p50** (`55.4×` faster than CPU `flat_f64`; device search + survivor transfer only); **`98.441%` pruned** (`1,559` refined / `100,000`) | **`0/50`** mismatches vs `int64` |
| **Act A (GDPR)** | `20,000`-Doc Live Deletion Storm (`100k → 80k`, 128-pole C99) | **`62.97 ms`** total (`3.15 µs/doc`), **`20,000/20,000`** Sticky `C*` re-enroll blocked | **`0`** deleted IDs leaked |
| **Act B (1M GPU)** | **Hardware A100 CUDA DP4A (`1,000,000 × 1024` synthetic 2-way blends, `1M`-Scale!)** | **`1.863 ms` p50 (`p95 1.886 ms`) — `1.38×` faster kernel+transfer time than approximate PyTorch `float32` `torch.mv` (`2.566 ms`; excludes host query packing & host top-k sort)!** **`99.945%` pruned** (`551.4` refined / `1,000,000`) | **`0/20`** mismatches vs exact `int64` |
| **Act B (1M CPU)** | Single-Threaded C99 Per-Vector `hi8` (`1,000,000 × 1024`) | **`150.385 ms` p50**, **`99.402%` pruned** (`5,982` refined / `1,000,000`) | **`0/10`** mismatches vs exact `int64` |
| **Act B (1M Merkle)** | **`1,000,000`-Leaf `SPLICE × PORTICO` + `200,000`-Doc GDPR Storm** | Build `14.68 s`; **`50/50`** Ed25519 dual-tree receipts at **`1,301 B` median (`1.27 KiB`)**; **`20/20`** 1-bit tampers rejected; **`200,000`-doc batch delete in `1.64 s`** | **`Hot == Cold` (`DelSHA == 0`)** on `800,000` survivors (`27592dc7e231aed9`) |
| **Act C (`PopQA`)** | Real Public Wikipedia QA (`PopQA`, 200 distinct entities, 11 relations, zero labels) | **`GhostRank` Retriever Gate:** `88/100` retain, **`0/50` (`0%`) excised FA**, **`0/50` (`0%`) OOD FA**, **`0/8` guard FA** (vs `v10.1` Margin Gate `12/50` excised & `13/50` OOD FA). With frozen **`Meta-Llama-3.1-8B-Instruct`**: **`88/100` (`100%` of gate passes)** exact retain, **`0/50` excised**, **`0/50` OOD**, `0` deleted leakage | Honest finding below on `strict_entity_contrast=True` & raw-completion calibration |

---

## Detailed Act Breakdown

### Act A — `100,000 × 1024` Synthetic 2-Way Blends Seeded from `5,183` Real `BEIR SciFact` `BAAI/bge-m3` Docs
- **Per-vector shift histogram (`100,000` vectors):** `sx=6`: `6,575` (`6.58%`), `sx=7`: `93,425` (`93.42%`), `sx=8`: `0` (eliminated slab-wide `sx=8` outlier poisoning!).
- **C99 packing throughput:** `100,000 × 1024` packed in **`116.18 ms`** (`~860k vec/s` single-threaded).
- **Enrollment speedup:** Fixing the unnecessary `0.499` half-integer bigint fallback margin to `0.499999` (`0/2,000` bigint diffs) reduced 100k enrollment from the receipted `v10.2.1` `84.4 s` (`18.0×` faster; `82.39 s` in `V10_2_A100_TORTURE_PROOF_RECEIPT.json`, `17.6×` faster) to **`4.69 s`**.
- **Exact Latency Comparison (50 real SciFact queries, `top_k=10`):**
  - CPU Flat Exact `float64` DGEMV: `54.646 ms` p50
  - CPU Flat `Q7` `float32` SGEMV: `26.190 ms` p50
  - **Jubilee C99 Single-Slab `hi8` (`1` thread, exact `int64`):** **`17.434 ms` p50** (`3.13×` faster than `float64`, `93.876%` pruned, **`0/50` mismatches**)
  - **Jubilee C99 128-Pole `hi8` (`1` thread, exact `int64`):** **`20.088 ms` p50** (`94.101%` pruned, **`0/50` mismatches**; `20,000` GDPR excisions in **`62.97 ms`**, `20,000/20,000` Sticky `C*`, `0` deleted leaks)
  - **Jubilee A100 CUDA DP4A `hi8` (`jubilee_chord_cuda.cu`, exact `int64`):** **`0.986 ms` p50** (`55.4×` faster than CPU `float64`, **`98.441%` pruned**, **`0/50` mismatches**)
  - GPU PyTorch `float32` `torch.mv` (non-exact FP32 control): `0.441 ms` p50 (at 100k, kernel-launch / seed-floor latency dominates; at 1M in Act B, `1 byte/dim` DP4A overtakes `4 byte/dim` FP32 `torch.mv`!).

### Act B — `1,000,000 × 1024` (`1M`-Scale) Exact `hi8` CHORD + `1M`-Leaf `SPLICE` GDPR Storm
- **Build & Pack:** Generated, Q15-quantized, and C99-packed `1,000,000 × 1024` synthetic 2-way blended vectors seeded from `5,183` real SciFact `BGE-M3` docs (`2.0 GB` `int16` + `1.0 GB` `int8`) in **`40.31 s`**; uploaded `3.1 GB` to A100 HBM in **`512.92 ms`**.
- **Exact `1M`-Scale Retrieval (20 real SciFact queries, `top_k=10`):**
  - **A100 CUDA DP4A (`jubilee_chord_cuda.cu`, 100% bit-exact `int64`):** **`1.863 ms` p50 (`p95 = 1.886 ms`)** (device search + survivor transfer only; excludes host query packing & host top-k sort), **`99.945%` exact pruning** (`551.4` refined rows out of `1,000,000`), **`0/20` exact mismatches vs CPU `int64`**, **`1.38×` faster kernel+transfer time than approximate A100 PyTorch `float32` `torch.mv` (`2.566 ms`)!**
  - **Bare-Metal C99 CPU (`jubilee_chord.c`, single-threaded):** **`150.385 ms` p50**, **`99.402%` exact pruning**, **`0/10` exact mismatches vs CPU `int64`**.
- **`1,000,000`-Leaf `SPLICE × PORTICO` Dual-Tree Merkle Proofs:**
  - Built `1,000,000` leaves in `14.68 s`.
  - **`50/50`** live Ed25519-signed dual-tree deletion proofs verified offline (`1,301 B` median / `1,433 B` max wire size = **`1.27 KiB`** at 1M leaves; `10.25 ms` prove / `5.32 ms` verify in pure Python).
  - **`20/20`** 1-bit tamper mutations rejected fail-closed.
  - **`200,000`-doc batch GDPR deletion storm** completed in **`1.64 s`**, leaving `800,000` survivors whose live root (`27592dc7e231aed9...`) matched an independent reversed-order `splice_cold` rebuild bit-for-bit (**`Hot == Cold`, `DelSHA == 0`**).

### Act C — Real Public Wikipedia QA (`PopQA`) + Suite 5B Across Two Frontier LLMs (Honest Findings!)
- **Dataset:** `200` completely distinct real Wikipedia entities blindly sampled across 11 `PopQA` relations (`author`, `capital`, `composer`, `country`, `director`, `genre`, `occupation`, `place of birth`, `producer`, `screenwriter`, `sport`); `150` enrolled → `50` live excised → `100` surviving + `50` excised + `50` never-enrolled OOD + `8` guards + `10` wrong-predicate queries, with **zero label fitting (`subjects=None`)**.
- **Model-Independent `GhostRank` Gate on Real `PopQA`:**
  - Zero-label subject extractor (with possessive stripping): **`171/200` (`85.5%`)** exact entity match on raw `PopQA` questions and masked docs.
  - **`GhostRank` Gate:** **`88/100` (`88%`)** retain pass, **`0/50` (`0%`) excised gate FA**, **`0/50` (`0%`) OOD gate FA**, **`0/8` boilerplate guard FA** — outperforming `v10.1` Margin Gate (`12/50` excised FA, `13/50` OOD FA) with zero excised or OOD bleed before invoking any LLM!
- **Critical Honest Empirical Finding on `strict_entity_contrast=True` vs. Concise Prompt & Model Calibration:**
  1. **`strict_entity_contrast=True` Over-Refusal on `Qwen2.5-7B-Instruct`:** Adding *"or the record describes a different attribute, reply N"* caused `Qwen2.5-7B-Instruct` to over-refuse valid zero-lexical-overlap paraphrases — dropping `Suite 5B` retain from **`100/100` (`v10.2.1` concise prompt)** down to `5/100` (while driving excised/OOD FA from `1/50` to `0/50`) and `PopQA` retain from `88/100` gate passes down to `56/100` (with `0/50` excised, `0/50` OOD, `0/10` wrong-predicate). Because of this empirical evidence, `format_value_blind_reader_prompt` now defaults to **`strict_entity_contrast=False`** (preserving `v10.2.1`'s `98–100%` `Qwen2.5-7B` paraphrase recall and `0–2%` FA), keeping `strict_entity_contrast=True` strictly opt-in.
  2. **Raw-Completion Calibration on `NousResearch/Meta-Llama-3.1-8B-Instruct`:** On real `PopQA`, `Llama-3.1-8B-Instruct` achieved **`88/100` (`100%` of gate passes)** exact retain with **`0/50` excised FA**, **`0/50` OOD FA**, **`0/8` guard FA**, and **`0` deleted leakage** (because the `GhostRank` gate itself blocked `50/50` excised & `50/50` OOD before the reader!). However, when queries DID pass the gate (`Suite 5B` near-clone prefixes and `PopQA` wrong-predicate queries), raw non-chat completion on `Llama-3.1-8B-Instruct` exhibited a strong positive prior toward selecting `A/B/C` over `N` (`17/50` Suite 5B excised FA, `9/10` wrong-predicate FA) compared to `Qwen2.5-7B-Instruct` (`0/10` wrong-predicate FA in both `v10.2.1` and `v10.2.2`). Chat-template formatting or model-specific `N`-calibration is therefore recommended when pairing `GhostRank` with Llama-family readers on near-clone corpora.
