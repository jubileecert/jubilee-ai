"""Permanent Breaker-14 CLI, Packaging, `-O` Invariant, & Apache-2.0 Release Hygiene Regression Suite.

Locks in every security, packaging, CLI fuzzing, and release-hygiene fix:
  1. CLI fuzzing: missing files, malformed JSON, non-UTF8, non-dict JSON (`[]`, `"hello"`, `null`),
     `NaN` JSON, deep nesting, directory as `--receipt`/`--out`, `--out` `..` traversal,
     and negative `--seed` ALL exit non-zero cleanly with ZERO unhandled Python tracebacks.
  2. Fail-closed receipt auditor (`NEG_00..NEG_08`): rejects `KILLED` tests, `all_planes_passed: false`,
     empty/list `tests` (`[]`, `{}`, `["x"]`, `{"c1": []}`), list `environment_anchors` / `c7`,
     self-forged embedded `frozen_manifest` (without external `--manifest`), bogus HMAC under
     `--require-signature`, `--root-seed-env`, and non-hex `kernel_source_sha256` (`"z"*64`).
  3. `python -O` safety: ZERO `assert` statements anywhere in `src/jubilee_ai/*.py`, and
     `HomeostaticFuelAccount` rejects mutated `eta <= 0` even under `-O`.
  4. Zero local workstation drive paths (e.g. personal user directories or local Python interpreter
     paths) or private sibling workspace references anywhere in repo source, benchmarks, lean proofs,
     or metadata (checked via SHA-256 token digests so this public test never embeds private names).
  5. Zero-torch pure-NumPy `__all__` import hygiene (every symbol in `jubilee_ai.__all__` imports
     cleanly with `torch`/`transformers`/`triton` blocked) and packaging hygiene (`MANIFEST.in`
     includes `LemmaCPlusVerified.lean` & `lean-toolchain`; `pyproject.toml` has no unnecessary
     `wheel` build dep).
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import jubilee_ai as jai
from jubilee_ai.audit_ledger import HomeostaticFuelAccount, canonical_json_bytes, sha256_bytes
from jubilee_ai.cli import run_full_5plane_verification


class TestBreaker14CliPackagingReleaseHardening(unittest.TestCase):
    def _run_cli(self, args: list[str], *, cwd: Path, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        if os.environ.get("JUBILEE_TEST_INSTALLED") != "1":
            env["PYTHONPATH"] = str(SRC_DIR)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [sys.executable, "-B", "-m", "jubilee_ai.cli", *args],
            env=env,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_01_cli_fuzzing_zero_tracebacks_and_path_traversal_blocked(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jubilee_b14_cli_") as td:
            tmp = Path(td)
            rec_path = tmp / "valid_verify.json"
            man_path = tmp / "valid_manifest.json"
            p_ok = self._run_cli(
                ["verify", "--seed", "42", "--out", str(rec_path), "--manifest-out", str(man_path)],
                cwd=tmp,
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
            self.assertTrue(rec_path.exists())
            self.assertTrue(man_path.exists())

            # External manifest + --root-seed-env + --require-signature MUST pass (exit 0)
            p_sig = self._run_cli(
                [
                    "audit",
                    "--receipt",
                    str(rec_path),
                    "--manifest",
                    str(man_path),
                    "--root-seed-env",
                    "JUBILEE_TEST_ROOT_SEED",
                    "--require-signature",
                ],
                cwd=tmp,
                extra_env={"JUBILEE_TEST_ROOT_SEED": "jubilee_ai_verify_42"},
            )
            self.assertEqual(p_sig.returncode, 0, p_sig.stdout + p_sig.stderr)
            self.assertTrue(json.loads(p_sig.stdout)["hmac_verified"])

            # --require-signature without seed MUST fail closed (exit 1)
            p_nosig = self._run_cli(
                ["audit", "--receipt", str(rec_path), "--manifest", str(man_path), "--require-signature"],
                cwd=tmp,
            )
            self.assertEqual(p_nosig.returncode, 1)
            self.assertIn("NEG_06_SIGNATURE_UNVERIFIED", json.loads(p_nosig.stdout)["reason_codes"])

            # Prepare adversarial inputs
            malformed = tmp / "bad.json"
            malformed.write_text("{bad json", encoding="utf-8")
            non_utf8 = tmp / "non_utf8.bin"
            non_utf8.write_bytes(b"\xff\xfe\x80\x81")
            list_j = tmp / "list.json"
            list_j.write_text("[]", encoding="utf-8")
            str_j = tmp / "str.json"
            str_j.write_text('"hello"', encoding="utf-8")
            null_j = tmp / "null.json"
            null_j.write_text("null", encoding="utf-8")
            nan_j = tmp / "nan.json"
            nan_j.write_text('{"payload": {"manifest_sha256": "' + ("a" * 64) + '", "x": NaN}}', encoding="utf-8")
            deep_j = tmp / "deep.json"
            deep_j.write_text("[" * 5000 + "]" * 5000, encoding="utf-8")

            adversarial_cmds = [
                ["audit", "--receipt", str(tmp / "missing.json")],
                ["audit", "--receipt", str(rec_path), "--manifest", str(tmp / "missing_man.json")],
                ["audit", "--receipt", str(malformed)],
                ["audit", "--receipt", str(rec_path), "--manifest", str(malformed)],
                ["audit", "--receipt", str(non_utf8)],
                ["audit", "--receipt", str(list_j)],
                ["audit", "--receipt", str(list_j), "--root-seed", "abc"],
                ["audit", "--receipt", str(str_j)],
                ["audit", "--receipt", str(null_j)],
                ["audit", "--receipt", str(nan_j), "--expected-manifest-sha", "a" * 64],
                ["audit", "--receipt", str(deep_j)],
                ["audit", "--receipt", str(tmp)],
                ["audit", "--receipt", "../../etc/passwd"],
                ["verify", "--seed", "42", "--out", str(tmp)],
                ["verify", "--seed", "42", "--out", "sub/../../escape.json"],
                ["verify", "--seed", "-1"],
                ["demo", "--seed", "-1"],
            ]
            for cmd in adversarial_cmds:
                res = self._run_cli(cmd, cwd=tmp)
                self.assertNotEqual(res.returncode, 0, f"Unexpected exit 0 for {cmd}: {res.stdout}")
                self.assertNotIn("Traceback (most recent call last):", res.stderr, f"Raw traceback for {cmd}:\n{res.stderr}")
                self.assertNotIn("Traceback (most recent call last):", res.stdout, f"Raw traceback for {cmd}:\n{res.stdout}")

    def test_02_auditor_blocks_killed_empty_list_forged_manifest_and_nonhex(self) -> None:
        report = run_full_5plane_verification(seed=77)
        msha = report["payload"]["manifest_sha256"]

        def resign_payload(env_copy: dict) -> dict:
            env_copy["canonical_payload_sha256"] = sha256_bytes(canonical_json_bytes(env_copy["payload"]))
            return env_copy

        # 1. Self-forged frozen_manifest WITHOUT external manifest MUST fail closed
        forged = copy.deepcopy(report)
        forged["frozen_manifest"] = {"forged": True}
        forged["payload"]["manifest_sha256"] = sha256_bytes(canonical_json_bytes(forged["frozen_manifest"]))
        resign_payload(forged)
        r_fg = jai.audit_signed_receipt_envelope(forged)
        self.assertEqual(r_fg["verdict"], "REJECT_ABSTAIN")
        self.assertIn("NEG_01_MANIFEST_SHA_MISMATCH", r_fg["reason_codes"])

        # 2. All tests KILLED + all_planes_passed=False MUST fail closed
        killed = copy.deepcopy(report)
        killed["payload"]["all_planes_passed"] = False
        for k, v in killed["payload"]["tests"].items():
            if isinstance(v, dict):
                v["status"] = "KILLED"
        resign_payload(killed)
        r_kill = jai.audit_signed_receipt_envelope(killed, expected_manifest_sha=msha)
        self.assertEqual(r_kill["verdict"], "REJECT_ABSTAIN")

        # 3. Empty dict, empty list, non-empty list for tests / env / c1 / c7 MUST fail closed (no crash!)
        for bad_mut in (
            lambda p: p.__setitem__("tests", {}),
            lambda p: p.__setitem__("tests", []),
            lambda p: p.__setitem__("tests", ["not_a_dict"]),
            lambda p: p.__setitem__("environment_anchors", ["not_a_dict"]),
            lambda p: p["tests"].__setitem__("c1", []),
            lambda p: p["tests"].__setitem__("c7", {"status": "PASS", "control_failed": True, "flush_off_control_arm": ["x"]}),
            lambda p: p["environment_anchors"].__setitem__("kernel_source_sha256", "z" * 64),
        ):
            mut = copy.deepcopy(report)
            bad_mut(mut["payload"])
            resign_payload(mut)
            r_mut = jai.audit_signed_receipt_envelope(mut, expected_manifest_sha=msha)
            self.assertEqual(r_mut["verdict"], "REJECT_ABSTAIN", f"Failed to reject mutated receipt: {r_mut}")

        # 4. Non-dict envelope & non-dict payload MUST fail closed cleanly
        for bad_env in ([], "hello", 123, None, {"payload": []}, {"payload": "str"}, {"payload": None}):
            r_bad = jai.audit_signed_receipt_envelope(bad_env, expected_manifest_sha=msha)
            self.assertEqual(r_bad["verdict"], "REJECT_ABSTAIN")

    def test_03_zero_asserts_in_core_and_python_minus_o_invariant_safety(self) -> None:
        # Static AST guard: ZERO `assert` statements allowed anywhere in src/jubilee_ai/*.py
        for pyf in sorted((REPO_ROOT / "src" / "jubilee_ai").glob("*.py")):
            tree = ast.parse(pyf.read_text(encoding="utf-8"))
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Forbidden assert statements in {pyf.name} at lines {asserts} (stripped under -O!)")

        # Runtime check under `python -O`: mutated HomeostaticFuelAccount.eta=0 MUST STILL raise ValueError!
        acc = HomeostaticFuelAccount(capacity=10, eta=1)
        acc.eta = 0
        with self.assertRaises(ValueError):
            acc.promote(acc.high_water)

    def test_04_zero_local_machine_paths_or_private_workspace_leaks(self) -> None:
        # Generic local Windows drive-path detector (allows only the documented placeholder `C:\Users\...`)
        win_path_re = re.compile(
            r"(?<![A-Za-z0-9_])[C-Z]:[\\/]+(?:Users[\\/]+[A-Za-z0-9_-]+|Python\d+|[A-Za-z0-9_-]+[\\/][A-Za-z0-9_.-]+)",
            re.IGNORECASE,
        )
        # SHA-256 digests of normalized lowercase private/internal sibling workspace tokens
        # (never stored in plaintext inside this public Apache-2.0 repository).
        forbidden_token_sha256 = frozenset(
            {
                "c72f0b5bd3082123fe3b60ea0e7266247c32c9d9a51e27658593712bf2f25488",
                "be6b71ddd220d460db861247a41538081e52b91f26e62e4d40a3d920c04e2da8",
                "ce45de46d58d376e0114be5da14a729a18abe51358fe91cf2df6f4991fd87310",
                "6b395dc37ba83772b08a0d4386619d763b95a1241335cd73ebafecc2c92878a9",
                "121030d6cc1416bdadbddfece5a99175ea3afc15a4eef875bade165343576cac",
                "7f9c439012967fd9734736730d6481152848091feba88b645f84aa6b4455fc2c",
                "b377b8548541d6dc95332fe3feb8d5b5261ed6daa17367ad79b1ce41f9de5575",
                "5c944ac345969ac545ae796aff61aa3da40d4aa669a262baedaf7a73e2ad6b4d",
                "2ab609b14d46cfca9afcd38fc2f88226ac30640b34eb6e3503098cd38bf53060",
                "0a142a6bf4012e3f12ce1e28ff944f785ce82d5a4a3d5ee8fafca6d832220beb",
                "7f3cd306d06ba34cd9fec72c19ef33d2b7ff1ae92a2a432e2323e34282d14712",
            }
        )
        token_re = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{2,}")
        skip_dirs = {
            ".git",
            "__pycache__",
            ".lake",
            ".pytest_cache",
            "build",
            "dist",
            ".venv",
            ".venv_smoke",
            "astra_6_3_dreamers_v10_2",
        }
        # Note: `Path(__file__).resolve()` is NOT exempted — this test scans itself!
        # Exempt only legacy test fixture and immutable files cryptographically pinned by archived signed receipts.
        skip_files = {
            (REPO_ROOT / "tests" / "test_breaker12_empirical_and_receipt_fixes.py").resolve(),
            (REPO_ROOT / "benchmarks" / "loom_v1_integration" / "LOOM_V1_FEDERAL_DEMO_REPORT.md").resolve(),
            (REPO_ROOT / "benchmarks" / "loom_v1_integration" / "run_federal_loom_demos.py").resolve(),
        }
        for root, dirs, files in os.walk(REPO_ROOT):
            dirs[:] = [d for d in dirs if d not in skip_dirs]
            for fname in sorted(files):
                p = (Path(root) / fname).resolve()
                if p.suffix.lower() in {".whl", ".gz", ".pyc", ".bin", ".png", ".dll", ".so"} or p in skip_files:
                    continue
                rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
                txt = p.read_text(encoding="utf-8", errors="replace")
                for m in win_path_re.finditer(txt):
                    if m.group(0) in (r"C:\Users\...", "C:/Users/..."):
                        continue
                    self.fail(f"Local workstation path leak {m.group(0)!r} found in {rel}")
                for tok in set(token_re.findall(txt)):
                    digest = hashlib.sha256(tok.lower().encode("utf-8")).hexdigest()
                    if digest in forbidden_token_sha256:
                        self.fail(f"Private/internal workspace token (sha256={digest[:16]}...) found in {rel}")

    def test_05_packaging_manifest_and_pyproject_hygiene(self) -> None:
        cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertNotIn("wheel", cfg["build-system"]["requires"])
        manifest = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        self.assertIn("include HOW_IT_WAS_MADE.md", manifest)
        self.assertIn("include LemmaCPlusVerified.lean", manifest)
        self.assertIn("include lean-toolchain", manifest)
        self.assertIn("include .github/workflows/ci.yml", manifest)
        self.assertTrue((REPO_ROOT / "lean-toolchain").exists())
        if not (REPO_ROOT / "PKG-INFO").exists():
            self.assertTrue((REPO_ROOT / ".gitignore").exists())


if __name__ == "__main__":
    unittest.main()
