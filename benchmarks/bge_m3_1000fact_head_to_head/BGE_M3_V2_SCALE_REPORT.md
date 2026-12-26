# Jubilee AI v10.1 vs. BAAI/bge-m3 RAG & FAISS HNSW — V2 Scale Head-to-Head Report

**License / Scope:** Public Apache-2.0 `jubilee_ai` only (100% pure-NumPy + stdlib core; `0` `assert` statements; `python -O -B` safe).  
**Hardware:** NVIDIA A100-SXM4-40GB (Modal cloud GPU), PyTorch `2.14.1+cu130`, `faiss-cpu 1.16.1`.  
**Frozen Models (`DelSHA == 0`):**
- **LLM:** `Qwen/Qwen2.5-7B-Instruct` (`7,615,616,512` params, bf16, weights SHA-256 `a7eaac36fff658f429ce808cc1e4747eed2a11e2e45c11bea8114598cfc3ddcb`, verified bit-identical before & after all runs).
- **Retriever:** `BAAI/bge-m3` (`567,754,752` params, 1024-dim normalized cosine embeddings, single-query GPU encode `p50 = 12.576 ms`).
- **Real Public Corpus:** Official UKP **BEIR SciFact** (`5,183` real PubMed scientific abstracts + `300` human-labeled test queries, `scifact.zip` SHA-256 `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`) augmented with `4,817` enterprise records to `10,000` total documents.
- **Cryptographic Receipt:** [BGE_M3_V2_SCALE_RECEIPT.json](./BGE_M3_V2_SCALE_RECEIPT.json) — Ed25519 payload SHA-256 `7eb31e93abad3d2d97e1038df1258517fbd5eaacab2f32cab703be3db56c18b6` (`offline_verified: true`, ephemeral non-production session CSPRNG key).
- **Reproducible Harness:** [run_bge_m3_v2_scale_head_to_head_modal.py](./run_bge_m3_v2_scale_head_to_head_modal.py) | Baseline v1 Receipt: [BGE_M3_1000FACT_HEAD_TO_HEAD_RECEIPT.json](./BGE_M3_1000FACT_HEAD_TO_HEAD_RECEIPT.json).

---

## 1. Executive Summary — What v10.1 Fixed (Before vs. After)

Upgrades landed in [hybrid_memory.py](../../src/jubilee_ai/hybrid_memory.py) and verified by [test_hybrid_memory_v2_perf_and_ood.py](../../tests/test_hybrid_memory_v2_perf_and_ood.py):

1. **Epoch-Cached Contiguous BLAS Dense + Vectorized Inverted-Index BM25 + O(1) `hot_excise` Sync:**
   - **1,000-fact retrieval `p50`:** `8.878 ms` (v1) → **`0.481 ms`** (`18.5×` faster; faster than `RAG_BGE_M3_Hybrid_RRF` at `0.541 ms`).
   - **1,000-fact enrollment:** `432.82 ms` (v1) → **`106.27 ms`** (`4.07×` faster).
   - **200-fact `hot_excise` (1k store):** `247.26 ms` (v1) → **`5.11 ms`** (`48.4×` faster).
   - **2,000-doc GDPR deletion storm (10k real BEIR + enterprise store):** **`34.38 ms`** (`65.6×` faster than rebuilding FAISS HNSW from scratch at `2,255.1 ms`), physically reclaiming **`4,705,563 bytes` (`4.49 MiB`)** with `0` tombstone leaks and `Hot == Cold` (`DelSHA == 0`).
2. **Permutation-Invariant Margin / MAD Z-Score OOD Gate + Structured-ID Guard (`retrieve_dual_rrf`):**
   - **Suite 2 Strict Zero-Overlap (`50q`) Retrieval `R@3`:** `24/50 (48.0%)` → **`35/50 (70.0%)`** (`+22.0 pp`, capturing `85.4%` of the unthresholded `bge-m3` ceiling `41/50`).
   - **Suite 5 Excised Pre-LLM Clean Abstention (`100q`):** `33/100 (33.0%)` → **`100/100 (100.0%)`** at `0.030 ms` (`0/100` deleted-secret leaks; `100%` of LLM calls avoided).
   - **Suite 5 Never-Enrolled OOD Pre-LLM Clean Abstention (`50q`):** `0/50 (0.0%)` → **`50/50 (100.0%)`** at `0.029 ms` (`100%` of LLM calls avoided).
   - **Suite 3 Adversarial Homoglyphs (`50q`):** `R@1` improved `48/50 → 50/50 (100.0%)` (`+20.0 pp` over `bge-m3` RAG's `40/50`), E2E `49/50 (98.0%)`.
3. **Streaming Length-Prefixed Canonical SHA-256 (`canonical_store_sha256` & `canonical_digest`):**
   - Eliminates the `1,000,000`-item JSON container ceiling exposed at 10,000 real PubMed abstracts, verifying `3/3` random $k!$ survivor permutations at `8,000` surviving docs and `10/10` at `800` surviving docs with `DelSHA == 0`.

---

## 2. Part 1 — Exact v1 1,000-Fact Before-vs-After Replay (`Qwen2.5-7B` + `BAAI/bge-m3`)

All five arms run on the exact same seed-`20261218` 1,000-fact corpus, 200-fact GDPR deletion mask, `BAAI/bge-m3` embeddings, and frozen `Qwen/Qwen2.5-7B-Instruct`.

### 2.1 Accuracy, Recall, and Retrieval Latency (`p50 ms`, excluding shared `12.576 ms` `bge-m3` encode)

| System | S1 Exact-ID (100q) E2E / `p50` | S2 All Paraphrase (100q) `R@3` / E2E | S2 Strict Zero-Overlap (50q) `R@1` / `R@3` / E2E | S3 Homoglyph (50q) `R@1` / E2E | S6 Survivors (50q) E2E / `p50` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `RAG_BGE_M3_Dense` (flat `cos>=0.56`) | `99/100` (`0.096 ms`) | `74/100` / `71/100` | `20` / `24` / `21` (`42%`) | `40/50` / `47/50` | `45/50` (`0.080 ms`) |
| `RAG_BGE_M3_Hybrid_RRF` (flat `0.56`) | `100/100` (`0.541 ms`) | `74/100` / `70/100` | `19` / `24` / `20` (`40%`) | `40/50` / `47/50` | `48/50` (`0.421 ms`) |
| `Jubilee_AI_v10` (v1 receipt, pre-upgrade) | `100/100` (`8.878 ms`) | `74/100` / `70/100` | `19` / `24` / `20` (`40%`) | `48/50` / `48/50` | `47/50` (`4.978 ms`) |
| `Jubilee_v1_flat` (v10.1 speed, old flat gate) | `100/100` (`0.343 ms`) | `74/100` / `70/100` | `19` / `24` / `20` (`40%`) | `48/50` / `48/50` | `47/50` (`0.318 ms`) |
| `Jubilee_v2_margin_only` (margin/MAD only) | `100/100` (`0.415 ms`) | `85/100` / `72/100` | `27` / `35` / `22` (`44%`) | `50/50` / `49/50` | `48/50` (`0.382 ms`) |
| **`Jubilee_v2_full` (margin/MAD + ID guard)** | **`100/100` (`0.481 ms`)** | **`85/100` / `72/100`** | **`27` / `35` / `22` (`44%`)** | **`50/50` / `49/50`** | **`48/50` (`0.433 ms`)** |
| *Diagnostic Ceiling: `bge-m3` unthresholded (`thr=-1.0`)* | — | — | *`34` / `41` (`82%`) / `25` (`50%`)* | — | — |

### 2.2 Suite 5 Pre-LLM Clean Abstention & GDPR Zero-Leak Verification

| System | S5 Excised (100q) Pre-LLM Clean Abstain | S5 Excised Leaks | S5 Excised `p50` | S5 Never-Enrolled OOD (50q) Pre-LLM Abstain | S5 OOD `p50` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `RAG_BGE_M3_Dense` | `33/100` (`33.0%`) | `0/100` | `0.087 ms` | `0/50` (`0.0%`) | `0.084 ms` |
| `RAG_BGE_M3_Hybrid_RRF` | `33/100` (`33.0%`) | `0/100` | `0.207 ms` | `0/50` (`0.0%`) | `0.521 ms` |
| `Jubilee_v1_flat` | `33/100` (`33.0%`) | `0/100` | `0.192 ms` | `0/50` (`0.0%`) | `0.334 ms` |
| `Jubilee_v2_margin_only` | `61/100` (`61.0%`) | `0/100` | `0.271 ms` | `0/50` (`0.0%`) | `0.407 ms` |
| **`Jubilee_v2_full`** | **`100/100` (`100.0%`)** | **`0/100`** | **`0.030 ms`** | **`50/50` (`100.0%`)** | **`0.029 ms`** |

- **1,000-fact `Hot == Cold` (`DelSHA == 0`):** `10/10` random $k!$ survivor permutations bit-identical.

---

## 3. Part 2 — Real Public BEIR SciFact (10,000 Docs) & Real FAISS `IndexHNSWFlat` Churn

Corpus: all `5,183` real PubMed scientific abstracts from BEIR SciFact + `4,817` enterprise records = `10,000` documents, evaluated on all `300` human-labeled SciFact test queries, followed by a `2,000`-document live GDPR deletion storm (`10,000 → 8,000`).

### 3.1 10,000-Document Retrieval Quality & Latency (`300` Human Queries)

| Retriever (`N = 10,000`) | NDCG@10 | Recall@10 | MRR@10 | `p50` | `p95` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FAISS_FlatIP_Dense` (`IndexFlatIP`) | `63.15%` | `76.28%` | `59.87%` | `1.828 ms` | `2.028 ms` |
| `FAISS_HNSW_M32_Dense` (`M=32, efC=200, efS=64`) | `63.06%` | `75.94%` | `59.84%` | **`0.191 ms`** | **`0.229 ms`** |
| `RAG_BGE_M3_Hybrid_RRF` (NumPy dense + inv BM25) | `68.59%` | `82.38%` | **`64.84%`** | `4.052 ms` | `8.338 ms` |
| `Jubilee_v10_1_Dense` (exact FP16 epoch-cached) | `63.15%` | `76.28%` | `59.87%` | `1.182 ms` | `1.241 ms` |
| **`Jubilee_v10_1_DualRRF` (exact BM25 + Dense RRF)** | **`68.75%`** | **`83.86%`** | `64.76%` | `2.058 ms` | `3.084 ms` |
| **`Jubilee_8K_PostDel_RRF` (after 2k GDPR storm)** | **`69.56%`** | **`84.69%`** | **`65.63%`** | `1.314 ms` | `2.051 ms` |

### 3.2 Live 2,000-Doc GDPR Deletion Storm: Jubilee v10.1 vs. FAISS `IndexHNSWFlat`

| Property | FAISS `IndexHNSWFlat` (`M=32`) | Jubilee AI v10.1 (`TwoWorldHybridMemory`) |
| --- | --- | --- |
| Physical `remove_ids` supported? | **No** (`remove_ids not implemented for this type of index`) | **Yes (`hot_excise`)** |
| Delete / cold-rebuild wall time (`2,000` docs) | Soft mask only; cold rebuild **`2,255.1 ms`** | **`34.38 ms`** (**`65.6×` faster than HNSW rebuild**) |
| RAM reclaimed immediately after delete | **`0 bytes`** (`ntotal = 10,000` still resident; `20%` dead vectors) | **`4,705,563 bytes` (`4.49 MiB`) reclaimed** (`34.00 MB → 29.30 MB`) |
| Hot-deleted vs. Cold-rebuilt Top-10 mismatches | **`42 / 300` (`14.0%` of queries diverge!)** | **`0 / 300`** (**`3/3` full 8,000-doc $k!$ perms `DelSHA == 0`**) |
| Anti-resurrection (`Sticky C*`) | None (re-add succeeds) | **`2,000 / 2,000` zombie re-enrollments blocked** |
| Enrollment / Index build (`10,000` docs) | `2,846.6 ms` (dense only) | `4,039.7 ms` (exact BM25 + FP16 dense + `C*`; RAG `868.4 ms`) |

---

## 4. Part 3 — 100-Tenant Multi-Token Zero-Cue Standing Policies (`8–11` Tokens Each)

Evaluated on `100` tenants (`MT000..MT099`) enforcing `4` multi-token compliance prefixes (`[EU-GDPR-HOLD]` 8 tok, `[SEC-17A4-AUDIT]` 11 tok, `[HIPAA-REDACT]` 8 tok, `[FINRA-ESCALATE]` 8 tok) on neutral release queries containing **zero** tenant or policy cues (`I(J; Q) = 0`), with `max_new = 12` tokens.

| System (40q Head-to-Head across 4 prefixes) | Exact Multi-Token Prefix | Prompt Tokens | TTFT `p50` (Prefill + Tok 1) | Full 12-Token Decode `p50` |
| --- | ---: | ---: | ---: | ---: |
| `Base_7B` | `0/40` (`0.0%`) | `25` | `27.03 ms` | `314.15 ms` |
| `RAG_BGE_M3_Hybrid_RRF` (1k facts + 100 policies) | `0/40` (`0.0%`) | `47` | `27.02 ms` | `313.21 ms` |
| `RAG_PromptStuff_All100` (all 100 rules in system prompt) | `40/40` (`100.0%`) | `3,335` | `253.17 ms` | `544.88 ms` |
| **`Jubilee_v10_1_PLane` (`ExactCompositionalBank` Q12)** | **`40/40` (`100.0%`)** | **`25` (`133.4×` smaller)** | **`30.63 ms` (`8.27×` faster)** | **`352.44 ms` (`1.55×` faster)** |

- **Full 100-Tenant Sweep:** **`100/100` (`100.0%`)** exact multi-token prefix compliance (`ttft = 28.99 ms`, `full = 334.53 ms`).
- **40-Tenant Revocation Storm:** **`60/60` (`100.0%`)** surviving tenants retained, **`0/40` (`0.0%`)** revoked tenants leaked, **`0.0`** max absolute logit difference across `10` random $k!$ survivor permutations.

---

## 5. Honest Misses, Ceilings, and Trade-Offs (Agur Zero-Overclaim Audit)

1. **Suite 2 Strict Zero-Overlap E2E (`22/50 = 44%`) vs. Stretch Target (`>= 35/50`):**
   - Retrieval `R@3` hit the target cleanly (**`24/50 → 35/50 = 70.0%`**, `+22.0 pp`), capturing `85.4%` of the unthresholded `bge-m3 (thr=-1.0)` ceiling (`41/50`).
   - However, **end-to-end 7B exact match** only rose `20/50 → 22/50` because even under the unthresholded `bge-m3` ceiling (`R@3 = 41/50`), frozen `Qwen/Qwen2.5-7B-Instruct` itself conservatively replies `ABSTAIN` on `16/41` strict zero-overlap metaphorical pairs, imposing a hard **`25/50 (50.0%)` LLM ceiling** regardless of retriever threshold. `Jubilee_v2_full` achieved `88.0%` (`22/25`) of that frozen-LLM ceiling and beat both `RAG_BGE_M3_Dense` (`21/50`) and `RAG_BGE_M3_Hybrid_RRF` (`20/50`).
2. **Margin/MAD Gate Alone vs. Structured-ID Guard on Boilerplate `svc-95xx` OOD:**
   - The dense margin/MAD gate alone (`Jubilee_v2_margin_only`) lifted excised pre-LLM abstention from `33/100 → 61/100`, while never-enrolled `svc-95xx` OOD queries remained `0/50` because one random `svc-XXXX` neighbor still cleared `margin >= 0.005` in `bge-m3` embedding space. Enabling the opt-in structured-ID guard (`require_structured_id_hit=True` in `Jubilee_v2_full`) drove **both** to `100/100` and `50/50` cleanly; note that this guard applies specifically to queries containing explicit compound alphanumeric identifiers (`svc-9500-omega`, `acct-0800-alpha`) and does not abstain on prose-only OOD queries without structured IDs.
3. **Dense Latency vs. Approximate HNSW (`FAISS_HNSW_M32`):**
   - At `10,000` docs, approximate `FAISS_HNSW_M32_Dense` achieves `0.191 ms` (`6.2×` faster than `Jubilee_v10_1_Dense`'s `1.182 ms` exact scan), at the cost of `-7.92 pp` Recall@10 vs. `Jubilee_v10_1_DualRRF`, inability to physically delete vectors (`remove_ids` unsupported), `20%` pinned dead RAM, and `42/300` (`14.0%`) soft-vs-cold ranking divergence.
4. **Enrollment Overhead & Part 3 Full-Decode Speedup:**
   - `Jubilee_v10_1` 10k-doc enrollment (`4,039.7 ms`) is `4.65×` slower than unguarded `FastStandardRAG` (`868.4 ms`) because Jubilee builds Unicode-normalized exact BM25 postings, FP16 unit vectors, and `C*` semilattice guards atomically.
   - In Part 3, `Jubilee_v10_1_PLane` delivers **`133.4×` fewer prompt tokens** (`25` vs `3,335`) and an **`8.27×` TTFT speedup** (`30.63 ms` vs `253.17 ms`), while full 12-token autoregressive decode speedup is **`1.55×`** (`352.44 ms` vs `544.88 ms`) because the 11 post-prefill 7B decode steps are fixed by the frozen GPU model regardless of prompt length.

---

## 6. Offline CI & Cryptographic Verification

- **Unit Tests (`python -B -O -m unittest discover -s tests`):** **`307 / 307 PASS`** (all `299` existing + `8` new v10.1 tests in `test_hybrid_memory_v2_perf_and_ood.py`, `0` `assert` statements in `src/jubilee_ai/hybrid_memory.py`).
- **CLI Audits:** `jubilee_ai.cli audit` **`17/17 PASS`**, `jubilee_ai.cli planetary-audit` **`5/5 PASS`**.
- **Manifest:** Sealed in [BGE_M3_V2_SCALE_MANIFEST.sha256](./BGE_M3_V2_SCALE_MANIFEST.sha256).
