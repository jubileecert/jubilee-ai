# SPDX-License-Identifier: Apache-2.0
"""Sprint 1 test suite for Jubilee AI v10.2.0 Exact-Integer Retrieval (`D04 ARGUS` + `D07`).

Verifies under `python -O -B`:
  1. Static AST audit (`0` `assert`, `0` true-division `/`, `0` float literals in
     `src/jubilee_ai/integer_retrieval.py`).
  2. D07 Exact-Integer BLAS Containment (`q15_scan_dgemv_f64` vs `q15_scan` `int64`,
     including `±32767` and `-32768` corners and `N > 16384` slab streaming; plus
     `q7_scan_sgemv_f32` vs `int64` across `d=1024`, `d=2048`, `d=4096` chunked corners).
  3. Certified Interval-Bounded `gate36` inside `dense36(..., gated=True)` bit-for-bit
     identical to brute-force full-`Q30` `gate36` across 500+ randomized, high-cosine,
     medium-MAD-z, borderline `z ≈ 3.0`, tiny-N, tie, and OOD queries, confirming
     `refined_rows << N` when `gated=True`.
  4. `Hot == Cold` (`DelSHA == 0`) across 20 random survivor insertion permutations,
     sticky `C*` ID & role anti-resurrection, `idf24`, `term24`, `rne`, `encode`,
     exact rational `fuse` RRF, and thread safety.
  5. Optional freestanding C99 differential check against `src/jubilee_ai/csrc/jubilee_argus.c`
     when `clang.exe` is available in `~/.elan`.
"""
from __future__ import annotations

import ast
import ctypes
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext
from fractions import Fraction as R
from pathlib import Path
from random import Random
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from jubilee_ai import integer_retrieval as ir  # noqa: E402


def _reference_median(values: list[R]) -> R:
    ordered = sorted(values)
    n = len(ordered)
    return R(ordered[(n - 1) // 2] + ordered[n // 2], 2)


def _reference_gate(values: list[int]) -> bool:
    scaled = sorted((R(v, ir.Q) for v in values), reverse=True)
    top = scaled[0]
    gap = top - scaled[1] if len(scaled) > 1 else top
    high = top >= R(56, 100)
    z_ok = high
    if len(scaled) >= 4:
        med = _reference_median(scaled)
        mad = _reference_median([abs(x - med) for x in scaled])
        z_ok = (top - med) / max(R(7413, 5000) * mad, R(1, 1_000_000)) >= 3
    return (high and gap >= R(5, 1000)) or (top >= R(35, 100) and gap >= R(8, 1000) and z_ok)


def _bruteforce_dense36(
    rows: list[ir.Split],
    query: ir.Split,
    k: int,
    gated: bool,
    floor: int,
) -> list[tuple[int, int]]:
    xq = query.full()
    full_scores = np.array([int(ir._q36(np.array([int(r.full() @ xq)], dtype=np.int64))[0]) for r in rows], dtype=np.int64)
    if gated and not ir.gate36(full_scores):
        return []
    ranked = sorted(
        [(idx, int(val)) for idx, val in enumerate(full_scores.tolist()) if int(val) >= floor],
        key=lambda pair: (-pair[1], pair[0]),
    )
    return ranked[:k]


def _find_elan_clang() -> Path | None:
    for name in ("clang", "gcc", "cc"):
        found = shutil.which(name)
        if found:
            return Path(found)
    toolchains = Path.home() / ".elan" / "toolchains"
    if not toolchains.is_dir():
        return None
    exe = "clang.exe" if os.name == "nt" else "clang"
    preferred = [
        toolchains / "leanprover--lean4---v4.36.0" / "bin" / exe,
        toolchains / "leanprover--lean4---v4.37.0" / "bin" / exe,
        toolchains / "leanprover--lean4---v4.37.1" / "bin" / exe,
    ]
    for candidate in preferred:
        if candidate.is_file():
            return candidate
    for candidate in sorted(toolchains.glob(f"*/bin/{exe}")):
        if candidate.is_file():
            return candidate
    return None


class TestV102ArgusIntegerRetrieval(unittest.TestCase):
    def test_ast_zero_assert_zero_float_literals_zero_div(self) -> None:
        src_path = SRC_DIR / "jubilee_ai" / "integer_retrieval.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        assert_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        div_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Div)]
        float_consts = [
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, float)
        ]
        self.assertEqual(assert_nodes, [])
        self.assertEqual(div_nodes, [])
        self.assertEqual(float_consts, [])

        # Also verify this test module itself has zero bare assert statements.
        test_tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
        test_asserts = [n for n in ast.walk(test_tree) if isinstance(n, ast.Assert)]
        self.assertEqual(test_asserts, [])

    def test_d07_q15_dgemv_f64_exact_corners_and_slabs(self) -> None:
        rng = np.random.default_rng(10201)
        for d in (1, 2, 17, 64, 384, 1024, 4096):
            mat = rng.integers(-32768, 32768, size=(64, d), dtype=np.int16)
            # Extreme corner rows: +32767, -32767, -32768, alternating signs.
            mat[0, :] = 32767
            mat[1, :] = -32767
            mat[2, :] = -32768
            mat[3, ::2] = 32767
            mat[3, 1::2] = -32767
            mat[4, ::2] = -32768
            mat[4, 1::2] = 32767
            queries = [
                np.full(d, 32767, dtype=np.int16),
                np.full(d, -32767, dtype=np.int16),
                np.full(d, -32768, dtype=np.int16),
                mat[3].copy(),
                rng.integers(-32768, 32768, size=(d,), dtype=np.int16),
            ]
            for q in queries:
                ref = ir.q15_scan(mat, q)
                got = ir.q15_scan_dgemv_f64(mat, q)
                self.assertEqual(got.dtype, np.int64)
                np.testing.assert_array_equal(got, ref)

        # Verify slab-streaming path for N > DGEMV_CACHE_MAX_ROWS (16384).
        n_slab = ir.DGEMV_CACHE_MAX_ROWS + 317
        mat_big = rng.integers(-32767, 32768, size=(n_slab, 32), dtype=np.int16)
        mat_big[0, :] = 32767
        mat_big[-1, :] = -32768
        q_big = rng.integers(-32767, 32768, size=(32,), dtype=np.int16)
        np.testing.assert_array_equal(
            ir.q15_scan_dgemv_f64(mat_big, q_big),
            ir.q15_scan(mat_big, q_big),
        )

        # Empty matrix / zero-dim edge cases and invalid inputs.
        self.assertEqual(
            ir.q15_scan_dgemv_f64(np.empty((0, 8), dtype=np.int16), np.zeros(8, dtype=np.int16)).shape,
            (0,),
        )
        np.testing.assert_array_equal(
            ir.q15_scan_dgemv_f64(np.empty((5, 0), dtype=np.int16), np.empty(0, dtype=np.int16)),
            np.zeros(5, dtype=np.int64),
        )
        with self.assertRaises(ValueError):
            ir.q15_scan_dgemv_f64(np.zeros((2, 4), dtype=np.int32), np.zeros(4, dtype=np.int16))
        with self.assertRaises(ValueError):
            ir.q15_scan_dgemv_f64(np.zeros((2, 4), dtype=np.int16), np.zeros(4, dtype=np.float32))
        with self.assertRaises(ValueError):
            ir.q15_scan_dgemv_f64(np.zeros((2, 4), dtype=np.int16), np.zeros(5, dtype=np.int16))

        # Dimension bound check without allocating 8M rows: 1 row of width MAX_Q15_DGEMV_D + 1 (~16MB).
        over_mat = np.zeros((1, ir.MAX_Q15_DGEMV_D + 1), dtype=np.int16)
        over_q = np.zeros(ir.MAX_Q15_DGEMV_D + 1, dtype=np.int16)
        with self.assertRaises(ValueError):
            ir.q15_scan_dgemv_f64(over_mat, over_q)

    def test_d07_q7_sgemv_f32_chunked_exact_corners(self) -> None:
        rng = np.random.default_rng(10202)
        for d in (1, 17, 1023, 1024, 1025, 2048, 3073, 4096):
            mat = rng.integers(-127, 128, size=(48, d), dtype=np.int8)
            mat[0, :] = 127
            mat[1, :] = -127
            mat[2, :] = -128
            mat[3, ::2] = 127
            mat[3, 1::2] = -127
            mat[4, ::2] = -128
            mat[4, 1::2] = 127
            # Craft a cancellation corner around 2^24 boundary inside a 1024 chunk.
            mat[5, :] = 127
            if d > 1:
                mat[5, -1] = -127
            queries = [
                np.full(d, 127, dtype=np.int8),
                np.full(d, -127, dtype=np.int8),
                np.full(d, -128, dtype=np.int8),
                mat[3].copy(),
                rng.integers(-127, 128, size=(d,), dtype=np.int8),
            ]
            for q in queries:
                ref = np.matmul(mat.astype(np.int64), q.astype(np.int64))
                got = ir.q7_scan_sgemv_f32(mat, q)
                self.assertEqual(got.dtype, np.int64)
                np.testing.assert_array_equal(got, ref)

        # Slab-streaming path for N > DGEMV_CACHE_MAX_ROWS.
        n_slab = ir.DGEMV_CACHE_MAX_ROWS + 129
        mat_big = rng.integers(-127, 128, size=(n_slab, 24), dtype=np.int8)
        q_big = rng.integers(-127, 128, size=(24,), dtype=np.int8)
        ref_big = np.matmul(mat_big.astype(np.int64), q_big.astype(np.int64))
        np.testing.assert_array_equal(ir.q7_scan_sgemv_f32(mat_big, q_big), ref_big)

        # Validation checks.
        with self.assertRaises(ValueError):
            ir.q7_scan_sgemv_f32(
                np.zeros((2, 4), dtype=np.int8),
                np.zeros(4, dtype=np.int8),
                allow_unsafe_tf32=1,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            ir.q7_scan_sgemv_f32(np.zeros((2, 4), dtype=np.int16), np.zeros(4, dtype=np.int8))

    def test_certified_interval_gated_dense36_matches_bruteforce_500_queries(self) -> None:
        rng = np.random.default_rng(10203)
        dim = 64
        n_rows = 240
        base = rng.standard_normal((n_rows, dim)).astype(np.float32)
        rows = [ir.encode(base[i], dim) for i in range(n_rows)]
        mat = np.stack([r.hi for r in rows])
        mat_f64 = np.ascontiguousarray(mat, dtype=np.float64)
        nh = np.array([r.nh for r in rows], dtype=np.int64)
        nl = np.array([r.nl for r in rows], dtype=np.int64)
        floor = (35 * ir.Q + 99) // 100

        # Build 520 diverse queries covering every regime:
        # 1) 120 pure OOD random Gaussian queries (expect 0 or very few refined)
        # 2) 100 high-cosine clear-margin queries (target cos ~ 0.60 - 0.99)
        # 3) 100 medium-band MAD-z admit/reject queries (target cos ~ 0.36 - 0.55)
        # 4) 100 borderline queries near cos=0.35, cos=0.56, and small gap (~0.004-0.010)
        # 5) 100 adversarial razor-thin MAD-z ~ 3.0 queries constructed against corpus spread
        queries: list[ir.Split] = []
        ood_indices: list[int] = []

        # (1) Pure OOD queries
        for _ in range(120):
            qvec = rng.standard_normal(dim).astype(np.float32)
            ood_indices.append(len(queries))
            queries.append(ir.encode(qvec, dim))

        # Helper: build unit vector with controlled cosine c toward target u (and optional 2nd target v)
        def _mix(u: np.ndarray, noise: np.ndarray, c: float) -> np.ndarray:
            u_norm = u / np.linalg.norm(u)
            orth = noise - np.dot(noise, u_norm) * u_norm
            orth = orth / np.linalg.norm(orth)
            return (c * u_norm + np.sqrt(max(0.0, 1.0 - c * c)) * orth).astype(np.float32)

        # (2) High-cosine queries
        for i in range(100):
            c = 0.58 + 0.40 * (i / 100.0)
            queries.append(ir.encode(_mix(base[i % n_rows], rng.standard_normal(dim), c), dim))

        # (3) Medium-band queries (0.36 to 0.555)
        for i in range(100):
            c = 0.36 + 0.195 * (i / 100.0)
            queries.append(ir.encode(_mix(base[(i * 3) % n_rows], rng.standard_normal(dim), c), dim))

        # (4) Borderline 0.35 / 0.56 and near-tie two-row gap queries
        for i in range(50):
            c = 0.348 + 0.004 * (i / 50.0) if i < 25 else 0.558 + 0.004 * ((i - 25) / 25.0)
            queries.append(ir.encode(_mix(base[(i * 5) % n_rows], rng.standard_normal(dim), c), dim))
        for i in range(50):
            u = base[(i * 2) % n_rows]
            v = base[(i * 2 + 1) % n_rows]
            u_n = u / np.linalg.norm(u)
            v_n = v / np.linalg.norm(v)
            # Blend u and v with slight asymmetry around gap ~ 0.005..0.008
            eps = 0.002 + 0.015 * (i / 50.0)
            blend = (0.5 + eps) * u_n + (0.5 - eps) * v_n
            queries.append(ir.encode(blend.astype(np.float32), dim))

        # (5) Razor-thin z ≈ 3.0 adversarial queries
        # Estimate typical corpus MAD in dim=64 (~0.085), so 3 * 1.4826 * mad ~ 0.38!
        for i in range(100):
            c = 0.37 + 0.05 * (i / 100.0)
            queries.append(ir.encode(_mix(base[(i * 7) % n_rows], rng.standard_normal(dim), c), dim))

        self.assertEqual(len(queries), 520)

        total_refined = 0
        admitted_count = 0
        rejected_count = 0
        zero_refined_ood = 0

        for idx, q in enumerate(queries):
            k = 10
            expected = _bruteforce_dense36(rows, q, k, gated=True, floor=floor)
            got_f64, ref_f64 = ir.dense36(
                mat, nh, nl, rows, q, k, True, floor, scan_mode="dgemv_f64", matrix_f64=mat_f64
            )
            got_i64, ref_i64 = ir.dense36(
                mat, nh, nl, rows, q, k, True, floor, scan_mode="int64"
            )
            self.assertEqual(got_f64, expected, f"Mismatch on query {idx}")
            self.assertEqual(got_i64, expected, f"int64 mismatch on query {idx}")
            self.assertEqual(ref_f64, ref_i64)
            total_refined += ref_f64
            if expected:
                admitted_count += 1
            else:
                rejected_count += 1
            if idx in ood_indices and ref_f64 == 0:
                zero_refined_ood += 1

        self.assertGreater(admitted_count, 100)
        self.assertGreater(rejected_count, 100)
        # On pure OOD queries in dim=64, max cosine is usually ~0.3-0.4, many hit 0-refined fast-reject.
        self.assertGreater(zero_refined_ood, 0)
        # Average refined rows across all 520 queries must be dramatically below N=240.
        self.assertLess(total_refined / len(queries), n_rows * 0.20)

    def test_certified_interval_gated_tiny_n_and_exact_ties_and_straddle_fallback(self) -> None:
        rng = np.random.default_rng(10204)
        dim = 16
        floor = (35 * ir.Q + 99) // 100

        # Tiny corpus N = 1, 2, 3, 4, 5
        for n_rows in (1, 2, 3, 4, 5):
            vecs = rng.standard_normal((n_rows, dim)).astype(np.float32)
            rows = [ir.encode(vecs[i], dim) for i in range(n_rows)]
            mat = np.stack([r.hi for r in rows])
            nh = np.array([r.nh for r in rows], dtype=np.int64)
            nl = np.array([r.nl for r in rows], dtype=np.int64)
            for qvec in (vecs[0], -vecs[0], rng.standard_normal(dim).astype(np.float32)):
                q = ir.encode(qvec, dim)
                for k in (1, 2, 5):
                    for gated in (False, True):
                        f_eff = floor if gated else -ir.Q
                        exp = _bruteforce_dense36(rows, q, k, gated=gated, floor=f_eff)
                        got, _ = ir.dense36(mat, nh, nl, rows, q, k, gated, f_eff)
                        self.assertEqual(got, exp)

        # Exact duplicate vectors (tie-breaking + zero gap rejection when gated=True).
        v0 = ir.encode(np.ones(dim, dtype=np.float32), dim)
        v1 = ir.encode(np.arange(1, dim + 1, dtype=np.float32), dim)
        rows_dup = [v0, v0, v1, v1, ir.encode(-np.ones(dim, dtype=np.float32), dim)]
        mat_dup = np.stack([r.hi for r in rows_dup])
        nh_dup = np.array([r.nh for r in rows_dup], dtype=np.int64)
        nl_dup = np.array([r.nl for r in rows_dup], dtype=np.int64)
        # Query == v0 => top1 == top2 == Q => gap == 0 => gated MUST reject!
        got_gated, _ = ir.dense36(mat_dup, nh_dup, nl_dup, rows_dup, v0, 3, True, floor)
        self.assertEqual(got_gated, [])
        got_ungated, _ = ir.dense36(mat_dup, nh_dup, nl_dup, rows_dup, v0, 3, False, -ir.Q)
        self.assertEqual(got_ungated, _bruteforce_dense36(rows_dup, v0, 3, False, -ir.Q))

        # Construct a razor-thin z ≈ 3.0 corpus (25 neg + 24 pos + 1 top = 50 rows, med ≈ 0, mad ≈ 0.095)
        # using a non-axial random unit query so Q15 intervals have non-zero width.
        # Verify ALL 4 medium-band subpaths (certified admit, certified reject, straddle admit,
        # straddle reject) match brute-force full-Q30 gate36 bit-for-bit!
        rng_s = np.random.default_rng(10209)
        dim_s = 64
        qvec_s = rng_s.standard_normal(dim_s).astype(np.float64)
        qvec_s /= np.linalg.norm(qvec_s)
        q_s = ir.encode(qvec_s.astype(np.float32), dim_s)

        def _make_cos_vec(cos_val: float) -> ir.Split:
            z = rng_s.standard_normal(dim_s)
            z -= np.dot(z, qvec_s) * qvec_s
            z /= np.linalg.norm(z)
            return ir.encode(
                (cos_val * qvec_s + np.sqrt(1.0 - cos_val * cos_val) * z).astype(np.float32),
                dim_s,
            )

        bg_rows = [_make_cos_vec(-0.095 - 0.0001 * (i % 5)) for i in range(25)] + [
            _make_cos_vec(0.095 + 0.0001 * (i % 5)) for i in range(24)
        ]
        xq_s = q_s.full()
        bg_scores = [int(ir._q36(np.array([int(r.full() @ xq_s)], dtype=np.int64))[0]) for r in bg_rows]
        s_trial = np.array([int(0.4225 * ir.Q)] + bg_scores, dtype=np.int64)
        m_est = ir._median2(s_trial)
        d_est = ir._median2(np.abs(2 * s_trial - m_est))
        c_exact = (m_est + 3 * 1_482_600 * d_est / 2_000_000) / (2 * ir.Q)

        offsets = [d * 0.000015 for d in range(-15, 16)] + [d * 0.002 for d in (-10, -5, -2, 2, 5, 10)]
        cert_admit = cert_reject = straddle_admit = straddle_reject = 0
        for off in offsets:
            test_rows = [_make_cos_vec(c_exact + off)] + bg_rows
            mat_s = np.stack([r.hi for r in test_rows])
            nh_s = np.array([r.nh for r in test_rows], dtype=np.int64)
            nl_s = np.array([r.nl for r in test_rows], dtype=np.int64)
            exp = _bruteforce_dense36(test_rows, q_s, 5, True, floor)
            got, ref = ir.dense36(mat_s, nh_s, nl_s, test_rows, q_s, 5, True, floor)
            self.assertEqual(got, exp, f"Straddle/MAD mismatch at off={off}")
            if ref == len(test_rows):
                if exp:
                    straddle_admit += 1
                else:
                    straddle_reject += 1
            else:
                if exp:
                    cert_admit += 1
                else:
                    cert_reject += 1

        self.assertGreater(cert_admit, 0)
        self.assertGreater(cert_reject, 0)
        self.assertGreater(straddle_admit, 0)
        self.assertGreater(straddle_reject, 0)

    def test_large_n_gated_pruning_ratio_and_scan_modes(self) -> None:
        rng = np.random.default_rng(10205)
        n_rows = 4000
        dim = 128
        mem_f64 = ir.IntegerHybridMemory(dim, scan_mode="dgemv_f64")
        mem_i64 = ir.IntegerHybridMemory(dim, scan_mode="int64")
        custom_calls = 0

        def custom_scan(mat: np.ndarray, qhi: np.ndarray) -> np.ndarray:
            nonlocal custom_calls
            custom_calls += 1
            return ir.q15_scan(mat, qhi)

        mem_custom = ir.IntegerHybridMemory(dim, scan=custom_scan)
        vecs = rng.standard_normal((n_rows, dim)).astype(np.float32)
        for i in range(n_rows):
            sid = f"doc-{i:05d}"
            self.assertTrue(mem_f64.enroll_fact(sid, f"fact {i}", embedding=vecs[i]))
            self.assertTrue(mem_i64.enroll_fact(sid, f"fact {i}", embedding=vecs[i]))
            self.assertTrue(mem_custom.enroll_fact(sid, f"fact {i}", embedding=vecs[i]))

        self.assertEqual(mem_f64.canonical_digest(), mem_i64.canonical_digest())
        self.assertEqual(mem_f64.canonical_digest(), mem_custom.canonical_digest())

        # Query 1: exact in-corpus match (high-cosine admit; should refine << 1% of 4000 rows!)
        _, hits_f64, ref_in = mem_f64.rank_views("", query_embedding=vecs[42], candidate_k=10, use_margin_ood_gate=True)
        _, hits_i64, ref_in_i64 = mem_i64.rank_views("", query_embedding=vecs[42], candidate_k=10, use_margin_ood_gate=True)
        _, hits_c, ref_in_c = mem_custom.rank_views("", query_embedding=vecs[42], candidate_k=10, use_margin_ood_gate=True)
        self.assertEqual(hits_f64, hits_i64)
        self.assertEqual(hits_f64, hits_c)
        self.assertEqual(ref_in, ref_in_i64)
        self.assertEqual(ref_in, ref_in_c)
        self.assertEqual(hits_f64[0][0], "doc-00042")
        self.assertLess(ref_in, 40)  # < 1% of 4000 rows refined!
        self.assertEqual(custom_calls, 1)

        # Query 2: OOD random queries in dim=128 (max cos ~ 0.30 < 0.35 -> 0 rows refined!)
        zero_ref_count = 0
        for _ in range(25):
            q_ood = rng.standard_normal(dim).astype(np.float32)
            _, hits_o1, ref_o1 = mem_f64.rank_views("", query_embedding=q_ood, candidate_k=10, use_margin_ood_gate=True)
            _, hits_o2, ref_o2 = mem_i64.rank_views("", query_embedding=q_ood, candidate_k=10, use_margin_ood_gate=True)
            self.assertEqual(hits_o1, hits_o2)
            self.assertEqual(ref_o1, ref_o2)
            self.assertLess(ref_o1, 20)
            if ref_o1 == 0:
                zero_ref_count += 1
        self.assertGreater(zero_ref_count, 5)

    def test_hot_eq_cold_20_random_permutations_and_sticky_cstar(self) -> None:
        facts = [
            (f"fact-{j:02d}", f"svc-{j} alpha beta gamma {'delta ' * (j % 3 + 1)}", [1, j + 1, j * j + 1])
            for j in range(12)
        ]

        def build(items: list[tuple[str, str, list[int]]]) -> ir.IntegerHybridMemory:
            m = ir.IntegerHybridMemory(3)
            for sid, text, vec in items:
                self.assertTrue(m.enroll_fact(sid, text, embedding=vec, role_key=f"role:{sid}"))
            return m

        def observe(m: ir.IntegerHybridMemory) -> tuple[str, list[tuple[str, tuple[int, int], str, str]]]:
            return (
                m.canonical_digest(),
                m.retrieve_dual_rrf(
                    "alpha delta",
                    query_embedding=[1, 5, 17],
                    use_margin_ood_gate=False,
                    top_k=6,
                ),
            )

        hot_mem = build(facts)
        observe(hot_mem)

        # Excise 4 facts via hot_excise and 1 fact directly via shared cstar ledger.
        excised_ids = {"fact-00", "fact-03", "fact-07", "fact-11"}
        for eid in sorted(excised_ids):
            self.assertTrue(hot_mem.hot_excise(eid))
            self.assertFalse(hot_mem.hot_excise(eid))
            # Sticky C* ID & role anti-resurrection:
            self.assertFalse(hot_mem.enroll_fact(eid, "resurrected", embedding=[1, 1, 1]))
            self.assertFalse(
                hot_mem.enroll_fact(f"alias-{eid}", "role steal", embedding=[1, 1, 1], role_key=f"role:{eid}")
            )
            self.assertEqual(hot_mem.retrieve_dual_rrf(f"svc-{int(eid.split('-')[1])}", query_embedding=[1, 1, 1]), [])

        # Direct external C* excision must synchronize automatically on next read/digest.
        hot_mem.cstar.excise("fact-05")
        excised_ids.add("fact-05")
        survivors = [item for item in facts if item[0] not in excised_ids]
        self.assertEqual(len(hot_mem), len(survivors))

        hot_obs = observe(hot_mem)
        rng = Random(10206)
        for _ in range(20):
            perm = list(survivors)
            rng.shuffle(perm)
            cold_mem = build(perm)
            self.assertEqual(hot_obs, observe(cold_mem))

    def test_encode_errors_endian_rne_idf24_term24_gate36_fuse(self) -> None:
        m = ir.IntegerHybridMemory(2)
        before = m.canonical_digest()
        for bad in (
            [0, 0],
            [True, 1],
            [1, 2, 3],
            [1.0, 1],
            b"xx",
            struct.pack("<II", 0x7FC00000, 1),
            struct.pack("<II", 0xFF800000, 2),
        ):
            with self.assertRaises(ValueError):
                m.enroll_fact("X", "yy", embedding=bad)
            self.assertEqual(m.canonical_digest(), before)
        self.assertEqual(m.cstar.revision, 0)

        # Endianness & extreme binary32 subnormal / max magnitude decoding.
        raw = np.array([1, -2, 0, 0.125], dtype="<f4")
        expected = ir.encode([8, -16, 0, 1], 4).full()
        for v in (raw, raw.astype(">f4"), raw.tobytes()):
            np.testing.assert_array_equal(ir.encode(v, 4).full(), expected)
        tiny = struct.pack("<II", 1, 0x80000000)
        self.assertEqual(ir.encode(tiny, 2).full().tolist(), [ir.S - 1, 0])
        self.assertEqual(ir.encode(struct.pack("<II", 0x7F7FFFFF, 1), 2).full().tolist(), [ir.S - 1, 0])

        # Exact RNE and BM25 term24 long-division against exact rational Fraction.
        for d in range(1, 35):
            for n in range(-70, 71):
                self.assertEqual(ir.rne(n, d), round(R(n, d)))
        rng = Random(10207)
        for _ in range(1000):
            n, f, dl = rng.randint(1, 10**7), rng.randint(1, 3), rng.randint(3, 10**6)
            total = rng.randint(dl, n * 10**6)
            a = rng.randrange(1, 1 << 29)
            exp_t = round(a * R(5 * f, 2) / (f + R(3, 2) * (R(1, 4) + R(3 * dl * n, 4 * total))))
            self.assertEqual(ir.term24(a, f, dl, total, n), exp_t)

        # Exact Q24 IDF against 85-digit Decimal ln.
        with localcontext() as ctx:
            ctx.prec = 85
            for n in (1, 2, 31, 5183, 10000, 10**7):
                for df in {1, n, max(1, n - 1), *(rng.randint(1, n) for _ in range(120))}:
                    expected_idf = round((Decimal(2 * n + 2) / (2 * df + 1)).ln() * ir.F)
                    self.assertEqual(ir.idf24(n, df), expected_idf)

        # Exact gate36 vs rational reference.
        q = ir.Q
        cases = [[0] * 8, [q] * 5, [q, -q], [q // 2, 0, 0, 0], [q // 2] * 3 + [0], [q // 2]]
        for t in (35, 56):
            for off in range(-2, 3):
                top = t * q // 100 + off
                for g_step in (5, 8):
                    for g_off in range(-2, 3):
                        cases.append([top, top - g_step * q // 1000 + g_off, 0, 0, 0])
        for _ in range(500):
            cases.append([rng.randint(-q, q) for _ in range(rng.randint(1, 25))])
        for arr in cases:
            self.assertEqual(ir.gate36(np.array(arr, dtype=np.int64)), _reference_gate(arr))

        # Exact rational RRF fusion.
        for _ in range(150):
            lanes = [rng.sample(list("abcdefghij"), rng.randrange(11)) for _ in range(2)]
            c = rng.choice([0, 1, 60, 65535])
            ref_map: dict[str, R] = {}
            for lane in lanes:
                for rank, sid in enumerate(lane, 1):
                    ref_map[sid] = ref_map.get(sid, R(0)) + R(1, rank + c)
            got = [(sid, R(*frac)) for sid, frac, _ in ir.fuse(lanes[0], lanes[1], c)]
            self.assertEqual(got, sorted(ref_map.items(), key=lambda p: (-p[1], p[0])))
        self.assertEqual([v[0] for v in ir.fuse(["z", "a"], ["a", "z"])], ["a", "z"])
        with self.assertRaises(ValueError):
            ir.fuse(["a", "a"], [])

    def test_thread_safety(self) -> None:
        m = ir.IntegerHybridMemory(4)

        def worker(i: int) -> None:
            sid = f"t-{i:03d}"
            self.assertTrue(m.enroll_fact(sid, "shared token", embedding=[1, i + 1, i % 7 + 1, 3]))
            m.retrieve_dual_rrf("shared token", query_embedding=[1, 2, 3, 3])
            if i % 2 == 1:
                self.assertTrue(m.hot_excise(sid))

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(worker, range(100)))

        ref = ir.IntegerHybridMemory(4)
        for i in range(0, 100, 2):
            ref.enroll_fact(f"t-{i:03d}", "shared token", embedding=[1, i + 1, i % 7 + 1, 3])
        self.assertEqual(m.canonical_digest(), ref.canonical_digest())

    def test_optional_c99_freestanding_differential(self) -> None:
        clang = _find_elan_clang()
        c_src = Path(ir.__file__).resolve().parent / "csrc" / "jubilee_argus.c"
        self.assertTrue(c_src.is_file())
        # Verify headerless freestanding property: zero #include directives.
        c_text = c_src.read_text(encoding="utf-8")
        self.assertNotIn("#include", c_text)
        if clang is None:
            if os.environ.get("JUBILEE_REQUIRE_NATIVE_C99") == "1":
                self.fail("JUBILEE_REQUIRE_NATIVE_C99=1 set, but no C99 compiler (clang/gcc/cc) was found")
            self.skipTest("optional C99 compiler absent from PATH and ~/.elan")

        with tempfile.TemporaryDirectory() as tmp:
            ext = ".dll" if sys.platform == "win32" else ".so"
            lib_path = Path(tmp) / f"jubilee_argus{ext}"
            cmd = [
                str(clang),
                "-O3",
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-shared",
            ]
            if sys.platform != "win32":
                cmd.append("-fPIC")
            cmd.extend([str(c_src), "-o", str(lib_path)])
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"clang failed:\n{proc.stderr}")

            lib = ctypes.CDLL(str(lib_path))
            try:
                ptr, u64 = ctypes.c_void_p, ctypes.c_uint64
                for fn_name in ("d04_q15", "jubilee_argus_q15"):
                    fn = getattr(lib, fn_name)
                    fn.argtypes = [ptr, ptr, u64, u64, ptr]
                    fn.restype = ctypes.c_int
                for fn_name in ("d04_full", "jubilee_argus_full"):
                    fn = getattr(lib, fn_name)
                    fn.argtypes = [ptr, ptr, ptr, ptr, u64, ptr]
                    fn.restype = ctypes.c_int

                rng = np.random.default_rng(10208)
                for d in (1, 2, 3, 31, 64, 1024, 4096):
                    a = rng.integers(-32768, 32768, size=(64, d), dtype=np.int16)
                    a[0, :] = -32768
                    a[1, :] = 32767
                    out_c = np.empty(64, dtype=np.int64)
                    out_alias = np.empty(64, dtype=np.int64)
                    for q in a[:6]:
                        rc1 = lib.d04_q15(a.ctypes.data, q.ctypes.data, 64, d, out_c.ctypes.data)
                        rc2 = lib.jubilee_argus_q15(a.ctypes.data, q.ctypes.data, 64, d, out_alias.ctypes.data)
                        self.assertEqual(rc1, 0)
                        self.assertEqual(rc2, 0)
                        ref = ir.q15_scan(a, q)
                        np.testing.assert_array_equal(out_c, ref)
                        np.testing.assert_array_equal(out_alias, ref)
                        np.testing.assert_array_equal(out_c, ir.q15_scan_dgemv_f64(a, q))

                        x, y = ir.encode(q, d), ir.encode(a[1], d)
                        dot_out = np.empty(1, dtype=np.int64)
                        dot_alias = np.empty(1, dtype=np.int64)
                        self.assertEqual(
                            lib.d04_full(
                                x.hi.ctypes.data,
                                x.lo.ctypes.data,
                                y.hi.ctypes.data,
                                y.lo.ctypes.data,
                                d,
                                dot_out.ctypes.data,
                            ),
                            0,
                        )
                        self.assertEqual(
                            lib.jubilee_argus_full(
                                x.hi.ctypes.data,
                                x.lo.ctypes.data,
                                y.hi.ctypes.data,
                                y.lo.ctypes.data,
                                d,
                                dot_alias.ctypes.data,
                            ),
                            0,
                        )
                        expected_full = int(x.full() @ y.full())
                        self.assertEqual(int(dot_out[0]), expected_full)
                        self.assertEqual(int(dot_alias[0]), expected_full)

                # Guardrails: invalid extents return 1; norm overflow returns 2.
                dummy = np.zeros(4, dtype=np.int16)
                out1 = np.zeros(1, dtype=np.int64)
                self.assertEqual(lib.d04_q15(0, dummy.ctypes.data, 1, 4, out1.ctypes.data), 1)
                self.assertEqual(lib.d04_q15(dummy.ctypes.data, dummy.ctypes.data, 1, 0, out1.ctypes.data), 1)
                self.assertEqual(lib.d04_q15(dummy.ctypes.data, dummy.ctypes.data, 1, 4097, out1.ctypes.data), 1)
                bad_hi = np.full(4, -32768, dtype=np.int16)
                bad_lo = np.full(4, -32768, dtype=np.int16)
                self.assertEqual(
                    lib.d04_full(
                        bad_hi.ctypes.data,
                        bad_lo.ctypes.data,
                        bad_hi.ctypes.data,
                        bad_lo.ctypes.data,
                        4,
                        out1.ctypes.data,
                    ),
                    2,
                )
            finally:
                if sys.platform == "win32":
                    import _ctypes

                    _ctypes.FreeLibrary(lib._handle)


if __name__ == "__main__":
    unittest.main(verbosity=2)
