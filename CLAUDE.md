# CLAUDE.md

@AGENTS.md

---

## Claude Code Operating Rules for Jubilee AI (`jubilee_ai` v10.3.3 + `Jubilee Loom v1.0`)

Read `AGENTS.md` above as the canonical engineering contract. Public companion resources: [**Neural Crystallography (`ThaddeusHolston/neural-crystallography`)**](https://github.com/ThaddeusHolston/neural-crystallography) (post-hoc read-only weight/representation imaging, `DelSHA == 0` SHA-256 verification, and exact-integer `.gcry` circuit extraction — the white-box imaging companion to Jubilee AI) and [**Jubilee Cert (`jubileecert.com`)**](https://jubileecert.com). When working in this repository with Claude Code, apply these workflow disciplines:

### 1. Read Before Editing (Large-Module Context Efficiency)
- Several core modules are large (`hf_wrapper.py` ~507 KB, `data_plane.py` ~439 KB, `silicon.py` ~326 KB, `router.py` ~256 KB, `audit_ledger.py` ~223 KB, `planetary_privacy_v10.py` ~100 KB). Use targeted symbol search and line-range reads instead of loading entire files unnecessarily.
- Always check `src/jubilee_ai/__init__.py` (`__all__`, currently `801` public exports across `72` modules) whenever adding, renaming, or removing a public symbol.
- Never import `torch`, `transformers`, `triton`, or `pynvml` at module top level in `src/jubilee_ai/` — keep core imports 100% pure NumPy + stdlib.
- Never use `assert` for runtime validation in `src/jubilee_ai/` — production invariants must survive `python -O -B`.

### 2. Edit & Verification Loop
1. **Tight loop first:** After editing a module, run `python -B -m py_compile <file>` and the matching targeted test suite under `python -O -B`:
   - `silicon.py` → `tests.test_maxwell_mw_e4`, `tests.test_silicon_rcu_wal_kulisch`, `tests.test_sr47_certification_and_release`
   - `router.py` / `integer_retrieval.py` / `chord_index.py` / `ghost_rank.py` → `tests.test_track2_own_route_v3`, `tests.test_cstar_anti_shadowing`, plus matching `MONOLITH-Σ` test modules
   - `loom_v1.py` / `loom_gate.py` / `loom_adapters.py` → `tests.test_loom_v1_production_hardening`
   - `data_plane.py` → `tests.test_exact_composition`, `tests.test_track3_non_orthogonal_composition`, `tests.test_lemma_c_plus`, `tests.test_track4_lifelong_10k_sleep100`
   - `hf_wrapper.py` → `tests.test_ours_g_track1`, `tests.test_end_to_end_lifecycle`, `tests.test_track4_lifelong_10k_sleep100`
   - `audit_ledger.py` / security changes → `tests.test_adversarial_redteam_hardening`, `tests.test_breaker12_empirical_and_receipt_fixes`, `tests.test_hot_eq_cold_contracts`
   - `README.md` / `AGENTS.md` / `ARCHITECTURE.md` / `WHITEPAPER.md` → `tests.test_unification_m1_m5`, `tests.test_sr47_certification_and_release`
2. **Full gate before finishing:** Run `PYTHONPATH=src python -O -B -m unittest discover -s tests -v` across all `70` test modules (`597` tests) and verify `0` failures and `0` regressions.
3. **CLI & receipt regression checks:** Always verify all three CLI auditors exit `0` (pass `--verify-kernel-sha` ONLY when the audited receipt matches the current `engine_source_tree_sha256`):
   ```bash
   PYTHONPATH=src python -O -B -m jubilee_ai.cli audit
   PYTHONPATH=src python -O -B -m jubilee_ai.cli planetary-audit
   PYTHONPATH=src python -O -B -m jubilee_ai.cli loom-audit
   PYTHONPATH=src python -O -B -m jubilee_ai.cli audit --receipt benchmarks/wave4_v2_outputs/wave4_v2_receipt.json --manifest benchmarks/wave4_v2_outputs/wave4_v2_manifest.json --public-key-hex 0fa7c895559e59384757ec236ac7231ede189ae2e1a7571b4eb3cbd5716e7ae1 --require-live-gpu --require-complete-stages --require-kill-bars-passed
   PYTHONPATH=src python -O -B -m jubilee_ai.cli audit --receipt benchmarks/wave3_v2_outputs/wave3_v2_receipt.json --manifest benchmarks/wave3_v2_outputs/wave3_v2_manifest.json --public-key-hex 245ee62403e989556adf38f293a96bf34a009d2e50367503e2a95e1c18620dbd --require-live-gpu --require-complete-stages --require-kill-bars-passed
   ```

### 3. Lean 4.36.0 Proof Discipline
- Treat `-DwarningAsError=true` as mandatory on every `.lean` edit.
- Keep all `156` zero-Mathlib standalone canonical modules (`155` pure `Init` + `1` `Std`: `lean/OptimalOwnRouteBayesVerified.lean`) **zero-Mathlib** so any contributor can kernel-verify them with a single `lean -DwarningAsError=true <file>` call (`11,299` public / `11,934` total canonical theorems across `277` modules).
- Never introduce `sorry`, `admit`, custom `axiom`, `native_decide`, `implemented_by`, `unsafe`, or `partial` in any `.lean` file. Always audit `#print axioms` after edits.
- Verify non-vacuity of any new theorem with a concrete witness instantiation.

### 4. Strict Security, IP Firewall & Epistemic Boundaries
- **Public Open-Core Firewall:** NEVER copy, import, or mention private/proprietary external engines, SDKs, or non-public repositories inside this Apache-2.0 repository.
- **No Unsolicited Network / GPU Runs / Package Installs:** Never launch Modal/cloud GPU runs, download models, or install packages without explicit user approval.
- **No Speculative Claims:** Report exact measured numbers from tool output only. Label unmeasured items `[UNMEASURED - ABSTAIN]`.
- **No Secrets or Local Machine Paths:** Never write absolute user paths (`C:\Users\...`), API keys, or tokens into tracked files, tests, or receipts.
- **Preserve Legal, Gospel & Personal Notices:** Keep `LICENSE` + `NOTICE` strictly Apache-2.0 with the Biblica NIV and Smeeple exclusions intact, preserve **Acknowledgments & The Gospel** (including the Bible verses at the bottom of `README.md`) and `Scripture Copyright & License Exclusion` verbatim, and keep creation history / AI attribution cleanly in `HOW_IT_WAS_MADE.md` and `ORIGINS_AND_ACKNOWLEDGEMENTS.md`.
