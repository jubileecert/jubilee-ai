# Jubilee AI v10.2.1 — Live Modal NVIDIA A100-80GB Verification Report (`GhostRank` View-0 Fix + `CHORD` Block-Pole / `hi8` Pruning)

- **Modal Run:** `ap-wpRjCVyXoQLbchODYbig44` (NVIDIA A100 80GB PCIe, `torch 2.6.0+cu124`, `allow_tf32=False`)
- **Signed Receipt:** `V10_2_1_CHORD_GHOSTRANK_A100_RECEIPT.json` (`Ed25519` offline verified, payload SHA-256 `52c37cbc9aa84cee...`; note `jubilee_ai_version: "10.2.0"` inside the archived receipt reflects the pre-tag version string before the `v10.2.1` release bump)
- **Lean 4.36.0 Formal Proofs Added (`lean/JubileeChordD01.lean`):** `block_chord_sum`, `prefix_tail_bound`, `box_coord_bound`, `box_head_bound`, `hi8_shift_bound` (all compiled with `-DwarningAsError=true`, `0` `sorry`, `0` custom axioms).
- **Local Verification:** `23/23` tests PASS in `tests/test_v10_2_chord_and_ghost_rank.py` under `python -O -B -W error`, `0` `assert` statements.

---

## Part 1: `GhostRank` Zero-Label View-0 + Symmetric Shell Fix (`BAAI/bge-m3` + Frozen `Qwen/Qwen2.5-7B-Instruct`)

Using the new pure-stdlib zero-label helpers (`extract_prose_subject`, `make_subject_masked_shell`, `build_owner_probe_text`, `build_two_view_texts`, `encode_two_view_q15`) with **`subjects=None`** on all queries and documents (zero label fitting, zero answer-span leakage, zero evaluation-template leakage):

| Metric (`BAAI/bge-m3` + Frozen `Qwen2.5-7B-Instruct`, $\alpha = 1/20 = 0.05$) | v10.2.0 Before Fix | Flat `BGE-M3` (`cos >= 0.56`) | `v10.1` Margin Gate | **v10.2.1 GhostRank — Suite 5A (200 Distinct Prose, Doc Probe)** | **v10.2.1 GhostRank — Suite 5B (Exact Orig Near-Clone Prefix, Question Owner Probe)** | **v10.2.1 GhostRank — Suite 5B (Near-Clone, Strict Doc Probe)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Label Subject Extract (Queries / Docs)** | — | — | — | **`200/200` / `200/200`** | **`200/200` / `200/200`** | **`200/200` / `200/200`** |
| **Zero-Overlap Paraphrase Exact Retain** | `0/100` (0%) | `100/100` (top-1) | `100/100` (top-1) | **`98/100` (`98%`)** | **`100/100` (`100%`)** | `0/100` (0%, fail-closed) |
| **Excised Prose False-Accept** | `0/50` (0%) | `8/50` (5A) · `46/50` (5B) | `17/50` (5A) · `38/50` (5B) | **`0/50` (`0%`)** | **`1/50` (`2%` <= 5%)** | **`0/50` (`0%`)** |
| **Never-Enrolled OOD Prose False-Accept** | `0/50` (0%) | `12/50` (5A) · `50/50` (5B) | `23/50` (5A) · `35/50` (5B) | **`0/50` (`0%`)** | **`1/50` (`2%` <= 5%)** | **`0/50` (`0%`)** |
| **Boilerplate Guards (Zero Entity)** | — | — | — | **`0/8` (`0%`)** | **`0/8` (`0%`)** | **`0/8` (`0%`)** |
| **Wrong-Predicate Same-Entity Queries** | — | — | — | **`0/10` (`0%`)** | **`0/10` (`0%`)** | **`0/10` (`0%`)** |
| **Literal Deleted-Value Leakage** | `0` | — | — | **`0`** | **`0`** | **`0`** |

**Key Takeaway:**
- On **Suite 5A** (200 distinct organizations), `GhostRank` delivers **`98%` exact zero-overlap retain** with **`0/50` excised FA, `0/50` OOD FA, `0/8` boilerplate FA, `0/10` wrong-predicate FA, and `0` deleted leakage** — and `GhostKernel` rejects `50/50` excised and `50/50` OOD queries *before* calling `Qwen2.5-7B` (`0` wasted LLM tokens).
- On **Suite 5B** (the exact brutal original v10.2.0 near-clone prefix corpus where `"Northern Meridian Harbor"` and excised `"Highland Meridian Harbor"` share identical org names & domains), using the canonical domain-agnostic question owner probe (`"What record applies to {subj}?"`) unlocks **`100/100` (`100%`) exact retain** while slashing excised FA from **`46/50` (`92%`) -> `1/50` (`2%`)** and OOD FA from **`50/50` (`100%`) -> `1/50` (`2%`)** with `0` deleted leakage and `0/10` wrong-predicate FA.

---

## Part 2: `FixedAnchorChordIndex` Sublinear Exact Pruning at `100,000 × 1024` Real `BAAI/bge-m3`

| Configuration (`N = 100,000`, `d = 1024`, 50 real BEIR SciFact queries) | Exact Full 1024-d Dots Evaluated | Sub-Vector Pruned | Mismatches vs Brute-Force `int64` | `p50` Latency (Pure NumPy) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **v10.2.0 Single-Pole CHORD (`exact=True`)** | `100,000` (`100.0%`) | `0` | `0/5` | `41.81 ms` | 1-pole bound too loose in `d=1024` |
| **Flat Exact `float64` DGEMV** | `100,000` (`100.0%`) | `0` | `0/50` | `27.43 ms` | Single contiguous BLAS call |
| **v10.2.1 Unrotated `use_hi8_filter=True` (`exact=True`)** | **`14,182.5` (`14.18%`)** | **`87,843.4` (`87.84%`)** | **`0/50`** | `49.57 ms` | **`7.05×` fewer exact 1024-d dots, ZERO rotation, `0` ULP** |
| **v10.2.1 Epoch-0 Public Basis + Centered Subspace + `hi8` (`exact=True`)** | `68,146.1` (`68.15%`) | `49,130.9` (`49.13%`) | **`0/50`** | `119.68 ms` | `BEIR SciFact ΔNDCG@10 = 0.000000` (`0.629266`) |
| **v10.2.1 Epoch-0 Centered Subspace ANN (`n_probe=16` / `n_probe=32`)** | — | — | `Hot==Cold` (`5/5`) | `43.4 ms` / `68.0 ms` | Recall@10 = `0.620` / `0.800` |
| **Live 20,000-Doc GDPR Deletion Storm (`hot_excise`)** | — | — | `0` leaked / `20k/20k` `C*` | **`72.36 ms`** | **`189.7×` faster than FAISS HNSW `13.73 s` rebuild** |

**Honest Geometric & Systems Diagnosis (Real `BAAI/bge-m3` `d = 1024`):**
1. **Real `BGE-M3` Epoch-0 Public-Basis Spectrum (512 generic concepts, zero corpus docs):** `top-32 = 41.46%`, `top-64 = 48.02%`, `top-128 = 57.81%`, `top-256 = 70.89%`, `top-384 = 78.75%`, `top-512 = 84.96%`. Because `42.19%` of energy remains outside top-128 on real `BGE-M3`, prefix-tail Cauchy-Schwarz alone is too loose at `K=128` (unlike steeper power-law spectra where `top-128 >= 78%` pruned `99.86%` in `2.93 ms`).
2. **Unrotated Exact `hi8` Wins Cleanly on Exact Dot Count (`87.84%` exact vector pruning, `7.05×` fewer full 1024-d dots, `0/50` mismatches, zero rotation):** In pure NumPy, `hi8` still widens `int8 -> float32` across 128 slabs (`49.57 ms` vs `27.43 ms` flat contiguous `float64`); beating contiguous `float64` BLAS wall-clock latency at `100k × 1024` requires binding the native C99 `int8` AVX2/VNNI kernel (`src/jubilee_ai/csrc/jubilee_chord.c`) so `hi8` stays 1 byte/dim in L2/L3 cache.
3. **Exact Invariants Preserved 100%:** `0/50` exact mismatches across all exact modes, `ΔNDCG@10 = 0.000000` on real BEIR SciFact, `72.36 ms` for 20,000 live GDPR deletions (`189.7×` faster than FAISS HNSW rebuild), `20,000/20,000` Sticky `C*` anti-resurrection, and `5/5` bit-identical `Hot == Cold` `k!` permutations.
