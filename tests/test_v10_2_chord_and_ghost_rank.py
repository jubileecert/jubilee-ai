# SPDX-License-Identifier: Apache-2.0
"""Sprint 4 verification suite for jubilee-ai v10.2.0:
  - D01 CHORD (`ChordHybridMemory`, `quantize_q15`, `chord_bound`)
  - D07 Fixed-Anchor Exact/ANN Partitioning (`FixedAnchorChordIndex`, `make_epoch0_poles`)
  - Optional C99 differential verification (`src/jubilee_ai/csrc/jubilee_chord.c`)
  - D02 GhostRank (`GhostRank`, `GhostKernel`, `GhostCalibration`, `SingletonMax`,
    lock-free reader snapshot concurrency + fail-closed revocation, `max_cell_size` guard,
    and 0-ULP exact `binary64` DGEMV acceleration)

Run with: `python -O -B -m unittest tests/test_v10_2_chord_and_ghost_rank.py -v`
"""
from __future__ import annotations

import ast
import ctypes
import itertools
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from jubilee_ai import chord_index as ch
from jubilee_ai import ghost_rank as gr
from jubilee_ai.hybrid_memory import ExactBM25MemoryStore, TwoWorldHybridMemory

OPTS = dict(
    use_margin_ood_gate=False,
    require_structured_id_hit=False,
    top_k=10,
    candidate_k=20,
)


def _find_clang() -> str | None:
    found = shutil.which("clang")
    if found:
        return found
    elan_clang = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.36.0" / "bin" / "clang.exe"
    if elan_clang.is_file():
        return str(elan_clang)
    return None


def _hidden_ranks(x: list[list[int]]) -> list[int]:
    """Independent scalar leave-two-out oracle. Each i in turn is wholly absent."""
    n = len(x)

    def peak(values):
        row = list(values)
        return max([0] + [z for z in row if row.count(z) == 1])

    scores = [peak(x[i][j] for j in range(n) if j != i) for i in range(n)]
    return [
        1
        + sum(
            peak(x[h][j] for j in range(n) if j != i and j != h) >= scores[i]
            for h in range(n)
            if h != i
        )
        for i in range(n)
    ]


def _sharp(k: int) -> list[list[int]]:
    n = gr.ghost_count(k)
    m = [[0] * n for _ in range(n)]
    cursor = 0
    for i in range(k, n):
        for _ in range(i - k + 1):
            if cursor >= i:
                raise RuntimeError("construction infeasible")
            m[cursor][i] = n - cursor
            cursor += 1
    for i in range(cursor, n):
        m[i][(i + 1) % n] = n - i
    return m


def _pair(v: list[int]) -> np.ndarray:
    return np.array([v, v], dtype=np.int64)


def _ex(i: int, dim: int = 6) -> np.ndarray:
    v = [0] * dim
    v[i] = 100
    return _pair(v)


def _make_ghost_store(max_cell_size: int = gr.DEFAULT_MAX_CELL_SIZE, den: int = 2) -> gr.GhostRank:
    m = TwoWorldHybridMemory(6)
    return gr.GhostRank(
        m,
        background=[_ex(5)] * 4,
        guards=[_ex(4)],
        policy="toy.v1",
        den=den,
        max_cell_size=max_cell_size,
    )


def _add_ghost_fact(s: gr.GhostRank, i: int, row=None, role=None) -> bool:
    text = f"subject {chr(97 + (i % 26))}{i} carries KEY{i}."
    start = text.index("KEY")
    end = start + len(f"KEY{i}")
    return s.enroll_fact(
        str(i),
        text,
        embedding=_ex(i % 4)[0],
        views=_ex(i % 4) if row is None else row,
        probe=_ex(i % 4),
        span=(start, end),
        role_key=role,
    )


def _select_subject_a0(_q, rows):
    return next(i for i, x in enumerate(rows) if "subject a0" in x)


class TestSprint4ASTAndContracts(unittest.TestCase):
    def test_zero_assert_statements_in_owned_modules(self):
        targets = [
            SRC_ROOT / "jubilee_ai" / "chord_index.py",
            SRC_ROOT / "jubilee_ai" / "ghost_rank.py",
            Path(__file__).resolve(),
        ]
        for path in targets:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Found forbidden assert in {path}")


class TestD01ChordIndex(unittest.TestCase):
    def test_quantize_fast_path_matches_exact_bigint(self):
        rng = np.random.default_rng(2026)
        for dim in (1, 2, 3, 7, 32, 128):
            vecs = rng.normal(size=(250, dim))
            batch_q = ch._quantize_q15_batch(vecs, dim)
            for i in range(len(vecs)):
                fast_q = ch.quantize_q15(vecs[i], dim)
                exact_q = ch._quantize_q15_exact_bigint(np.asarray(vecs[i]).reshape(-1))
                np.testing.assert_array_equal(fast_q, exact_q)
                np.testing.assert_array_equal(batch_q[i], exact_q)

        # Boundary cases: exact half-integer midpoints, ties-to-even, subnormals, huge floats
        for a in ([1, 0], [1.0, 0.0], [5e-324, 0.0], [1.7e308, 0.0]):
            self.assertEqual(ch.quantize_q15(a, 2).tolist(), [32767, 0])
        self.assertEqual(ch.quantize_q15([3, -4], 2).tolist(), [19660, -26214])
        # Exact tie at 0.5: S=32767, vector [1, sqrt(4*S^2 - 1)] -> first coord = 0.5 exactly
        # Also test rational Pythagorean vector [201, 2*32767^2 ...]: craft [3, 4] scaled near .5
        # Construct vector where S * x_0 / norm is near k + 0.5
        for k in (0, 1, 2, 17, 100, 16383):
            target = k + 0.5
            x0 = target / ch.S
            x1 = math.sqrt(max(0.0, 1.0 - x0 * x0))
            vec = np.array([x0, x1], dtype=np.float64)
            np.testing.assert_array_equal(
                ch.quantize_q15(vec, 2),
                ch._quantize_q15_exact_bigint(vec),
            )
        a_max = np.full(65536, -32767, dtype=np.int16)
        self.assertEqual(ch.dot_q15(a_max, a_max), 65536 * 32767**2)

    def test_chord_bound_12000_trials(self):
        g = random.Random(1907)
        for _ in range(12000):
            x = [g.randint(-50, 50) for _ in range(4)]
            q = [g.randint(-50, 50) for _ in range(4)]
            c = [g.randint(-50, 50) for _ in range(4)]
            cc = sum(i * j for i, j in zip(c, c))
            if cc == 0:
                continue
            p = sum(i * j for i, j in zip(c, x))
            lo, hi = p - g.randrange(301), p + g.randrange(301)
            u = ch.chord_bound(
                sum(i * j for i, j in zip(q, c)),
                cc,
                sum(i * j for i, j in zip(q, q)),
                sum(i * j for i, j in zip(x, x)) + g.randrange(101),
                lo,
                hi,
            )
            self.assertGreaterEqual(u, sum(i * j for i, j in zip(x, q)))

    def test_chord_hybrid_all_orders_and_sticky_cstar(self):
        rows = list(
            zip(
                ["x", "x\0", "x\0z", "z", "α", "á"],
                ["zulu", "zulu", "zulu zoo", "alpha", "beta", "ho"],
                [[1, 2], [1, 2], [2, 1], [3, 0], [-1, 0], None],
            )
        )

        def build(seq):
            t = ch.ChordHybridMemory(2, poles=[[1, 0], [0, 1]], dense_ood_threshold=-2)
            for sid, text, x in seq:
                self.assertTrue(t.enroll_fact(sid, text, embedding=x))
            return t

        hot = build([("gone", "zulu", [1, -5]), *rows])
        ref = weakref.ref(ch._get(hot._docs, ch._key("gone")).x)
        self.assertTrue(hot.hot_excise("gone"))
        self.assertIsNone(ref())
        self.assertFalse(hot.enroll_fact("gone", "resurrection"))
        self.assertFalse(hot.enroll_fact("alias", "resurrection", role_key="skill_role:gone"))
        self.assertFalse(hot.hot_excise("ghost"))
        self.assertFalse(hot.enroll_fact("ghost", "blocked"))
        self.assertTrue(hot.enroll_fact("new", "allowed", role_key="skill_role:ghost"))
        hot.hot_excise("new")
        frames = tuple(hot._frames())
        result = hot.inspect_query("zulu", query_embedding=[2, 5], **OPTS)
        for perm in itertools.permutations(rows):
            cold = build(perm)
            self.assertEqual(frames, tuple(cold._frames()))
            self.assertEqual(cold.inspect_query("zulu", query_embedding=[2, 5], **OPTS), result)

    def test_chord_hybrid_300_queries_exact_vs_oracle(self):
        rng = np.random.default_rng(1201)
        g = random.Random(82)
        poles = rng.normal(size=(16, 32))

        def new_store():
            return ch.ChordHybridMemory(32, poles=poles, dense_ood_threshold=0)

        rows = {}
        store = new_store()
        lexical = ExactBM25MemoryStore()
        vocab = [
            "alpha", "beta", "gamma", "a3-xx", "delta", "omega",
            "epsilon", "zeta", "theta", "rho", "sigma",
        ]
        for j in range(300):
            sid = f"s{j:03d}"
            text = " ".join(g.choices(vocab, k=g.randrange(17)))
            x = rng.normal(size=32) if j % 18 else None
            self.assertTrue(store.enroll_fact(sid, text, embedding=x))
            lexical.enroll(sid, text)
            rows[sid] = (text, x)
        for sid in g.sample(list(rows), 60):
            self.assertTrue(store.hot_excise(sid))
            lexical.hot_excise(sid)
            rows.pop(sid)
        cold = new_store()
        for sid in g.sample(list(rows), len(rows)):
            text, x = rows[sid]
            cold.enroll_fact(sid, text, embedding=x)
        self.assertEqual(tuple(store._frames()), tuple(cold._frames()))
        self.assertEqual(store.canonical_digest(), cold.canonical_digest())

        for _ in range(100):
            query = " ".join(g.choices(vocab, k=g.randrange(1, 7)))
            q = rng.normal(size=32)
            a = store.inspect_query(query, query_embedding=q, **OPTS)
            b = cold.inspect_query(query, query_embedding=q, **OPTS)
            scan = cold.inspect_query(query, query_embedding=q, flat=True, **OPTS)
            self.assertEqual(a, b)
            self.assertLessEqual(a[3]["dots"], a[3]["seeds"] + a[3]["root_contenders"])
            self.assertEqual(a[:3], scan[:3])
            self.assertEqual(a[1], [(s, i) for i, s, _ in lexical.retrieve(query, top_k=20)])

    def test_chord_hybrid_concurrency_and_reconcile(self):
        mem = ch.ChordHybridMemory(2, poles=[[1, 0], [0, 1]])

        def worker(j):
            i = str(j)
            mem.enroll_fact(i, "zulu", embedding=[j + 1, 1])
            mem.retrieve_dual_rrf("zulu", query_embedding=[1, 0])
            if j % 2:
                mem.hot_excise(i)

        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(worker, range(80)))
        self.assertEqual(mem._n, 40)
        mem.cstar.excise("0")
        with self.assertRaises(RuntimeError):
            mem.retrieve_dual_rrf("zulu")
        mem.reconcile()
        self.assertEqual(mem._n, 39)
        self.assertFalse(mem.enroll_fact("0", "bad"))

    def test_chord_hybrid_obstruction_and_guards(self):
        for aligned in (True, False):
            m = ch.ChordHybridMemory(3, poles=[[1, 0, 0]], dense_ood_threshold=-2)
            for i in range(512):
                m.enroll_fact(
                    f"row{i:04d}",
                    "alpha",
                    embedding=[1, 0, 0] if aligned else [0, 1, 0],
                )
            a = m.inspect_query(
                "nonsense",
                query_embedding=[1, 0, 0] if aligned else [0, 0, 1],
                **OPTS,
            )
            self.assertEqual(a[3]["dots"], 20 if aligned else 512)
            self.assertEqual(
                a[:3],
                m.inspect_query(
                    "nonsense",
                    query_embedding=[1, 0, 0] if aligned else [0, 0, 1],
                    flat=True,
                    **OPTS,
                )[:3],
            )
        m = ch.ChordHybridMemory(2, poles=[[1, 0]])
        state = m.canonical_digest()
        for v in ([0, 0], [math.inf, 1], [math.nan, 0], [True, False], [1], [2 + 1j, 3]):
            with self.assertRaises(ValueError):
                m.enroll_fact("bad", "beta", embedding=v)
        self.assertEqual(m.canonical_digest(), state)
        self.assertEqual(m.retrieve_dual_rrf("absent-id834", query_embedding=[1, 0]), [])


class TestD07FixedAnchorChordIndex(unittest.TestCase):
    def _brute_force_int64(self, items: dict[str, np.ndarray], query: np.ndarray, dim: int, top_k: int):
        q = ch.quantize_q15(query, dim).astype(np.int64)
        scored = []
        for sid, raw_v in items.items():
            x = ch.quantize_q15(raw_v, dim).astype(np.int64)
            s = int(np.dot(q, x))
            scored.append((-s, sid))
        scored.sort()
        return [(sid, -neg_s) for neg_s, sid in scored[:top_k]]

    def test_make_epoch0_poles_determinism_and_hemisphere(self):
        p1 = ch.make_epoch0_poles(64, 64, seed=42)
        p2 = ch.make_epoch0_poles(64, 64, seed=42)
        p3 = ch.make_epoch0_poles(64, 64, seed=43)
        np.testing.assert_array_equal(p1, p2)
        self.assertFalse(np.array_equal(p1, p3))
        self.assertEqual(p1.shape, (64, 64))
        self.assertEqual(p1.dtype, np.int16)
        self.assertFalse(p1.flags.writeable)
        # Antipodal hemisphere guarantee: for any vector, max projection >= 0
        rng = np.random.default_rng(7)
        for _ in range(100):
            x = ch.quantize_q15(rng.normal(size=64), 64).astype(np.int64)
            self.assertGreaterEqual(int((p1.astype(np.int64) @ x).max()), 0)

    def test_exact_match_clustered_and_isotropic_with_sublinear_pruning(self):
        rng = np.random.default_rng(9001)
        dim = 64
        n_poles = 32
        poles = ch.make_epoch0_poles(dim, n_poles, seed=11)

        # 1. Clustered corpus around the 32 poles: expect strong sublinear pruning!
        idx_c = ch.FixedAnchorChordIndex(dim, poles=poles, poles_prequantized=True, block_size=64)
        items_c: dict[str, np.ndarray] = {}
        n_items = 2000
        sids = [f"c{i:05d}" for i in range(n_items)]
        vecs = np.empty((n_items, dim), dtype=np.float64)
        for i in range(n_items):
            center = poles[i % n_poles].astype(np.float64) / ch.S
            vecs[i] = center + 0.08 * rng.normal(size=dim)
            items_c[sids[i]] = vecs[i]
        ok = idx_c.enroll_batch(sids, vecs)
        self.assertTrue(all(ok))
        self.assertEqual(len(idx_c), n_items)

        total_dots = 0
        n_queries = 40
        for q_i in range(n_queries):
            center = poles[q_i % n_poles].astype(np.float64) / ch.S
            q = center + 0.05 * rng.normal(size=dim)
            hits, stats = idx_c.retrieve_with_stats(q, top_k=10, exact=True)
            gold = self._brute_force_int64(items_c, q, dim, top_k=10)
            self.assertEqual(hits, gold)
            self.assertGreater(stats["cells_pruned"], 0)
            total_dots += stats["dots_computed"]
        # Mean dots computed on clustered data must be strongly sublinear (< 25% of N)
        self.assertLess(total_dots / n_queries, 0.25 * n_items)

        # 2. Isotropic Gaussian corpus: 100% exact bit-for-bit match
        idx_iso = ch.FixedAnchorChordIndex(dim, poles=poles, poles_prequantized=True, block_size=64)
        items_iso: dict[str, np.ndarray] = {}
        iso_sids = [f"u{i:04d}" for i in range(600)]
        iso_vecs = rng.normal(size=(600, dim))
        for i, sid in enumerate(iso_sids):
            items_iso[sid] = iso_vecs[i]
        self.assertTrue(all(idx_iso.enroll_batch(iso_sids, iso_vecs)))
        for _ in range(30):
            q = rng.normal(size=dim)
            hits = idx_iso.retrieve(q, top_k=10, exact=True)
            gold = self._brute_force_int64(items_iso, q, dim, top_k=10)
            self.assertEqual(hits, gold)

    def test_exact_tie_breaking_on_sid(self):
        dim = 8
        poles = ch.make_epoch0_poles(dim, 8, seed=3)
        idx = ch.FixedAnchorChordIndex(dim, poles=poles, poles_prequantized=True, block_size=4)
        items: dict[str, np.ndarray] = {}
        # Enroll 30 items sharing only 3 distinct directions so ties span across blocks
        dirs = [
            np.array([1, 2, 0, 0, 0, 0, 0, 0], dtype=np.float64),
            np.array([0, 0, 3, -4, 0, 0, 0, 0], dtype=np.float64),
            np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float64),
        ]
        rng = random.Random(55)
        names = [f"item_{i:03d}" for i in range(30)]
        rng.shuffle(names)
        for j, sid in enumerate(names):
            v = dirs[j % 3]
            self.assertTrue(idx.enroll(sid, v))
            items[sid] = v
        for q in dirs + [dirs[0] + dirs[1], -dirs[2]]:
            hits = idx.retrieve(q, top_k=7, exact=True)
            gold = self._brute_force_int64(items, q, dim, top_k=7)
            self.assertEqual(hits, gold)

    def test_hot_eq_cold_20_permutations_exact_and_ann_plus_sticky_cstar(self):
        rng = np.random.default_rng(777)
        py_rng = random.Random(777)
        dim = 32
        poles = ch.make_epoch0_poles(dim, 16, seed=99)

        all_items = [(f"doc_{i:04d}", rng.normal(size=dim)) for i in range(180)]
        excised = [all_items[i][0] for i in range(0, 180, 5)]  # 36 excised
        survivors = [pair for pair in all_items if pair[0] not in set(excised)]

        # Build HOT index: enroll all, excise 36, verify Sticky C* anti-resurrection
        hot = ch.FixedAnchorChordIndex(dim, poles=poles, poles_prequantized=True, block_size=16)
        for sid, vec in all_items:
            self.assertTrue(hot.enroll(sid, vec))
        for sid in excised:
            self.assertTrue(hot.hot_excise(sid))
        self.assertEqual(len(hot), len(survivors))

        # Sticky C* non-resurrection and role anti-shadowing
        self.assertFalse(hot.enroll(excised[0], all_items[0][1]))
        self.assertFalse(hot.enroll("alias_resurrect", all_items[0][1], role_key=f"skill_role:{excised[0]}"))
        # Out-of-band C* excision auto-synced on retrieve/digest
        hot.cstar.excise(survivors[-1][0])
        survivors = survivors[:-1]
        self.assertEqual(len(hot), len(survivors))

        queries = [rng.normal(size=dim) for _ in range(12)]
        hot_digest = hot.canonical_digest()
        hot_exact = [hot.retrieve(q, top_k=10, exact=True) for q in queries]
        hot_ann = [hot.retrieve(q, top_k=10, exact=False, n_probe=8) for q in queries]

        # Verify Hot == Cold (DelSHA == 0) across 20 independent random permutations
        # in BOTH exact=True AND exact=False (n_probe=8) modes!
        for perm_idx in range(20):
            perm = list(survivors)
            py_rng.shuffle(perm)
            cold = ch.FixedAnchorChordIndex(dim, poles=poles, poles_prequantized=True, block_size=16)
            if perm_idx % 2 == 0:
                for sid, vec in perm:
                    self.assertTrue(cold.enroll(sid, vec))
            else:
                # Also prove enroll_batch matches sequential enroll bit-for-bit
                sids_p = [s for s, _ in perm]
                vecs_p = np.stack([v for _, v in perm], axis=0)
                self.assertTrue(all(cold.enroll_batch(sids_p, vecs_p)))
            self.assertEqual(cold.canonical_digest(), hot_digest)
            for q_i, q in enumerate(queries):
                self.assertEqual(cold.retrieve(q, top_k=10, exact=True), hot_exact[q_i])
                self.assertEqual(cold.retrieve(q, top_k=10, exact=False, n_probe=8), hot_ann[q_i])

    def test_optional_c99_chord_kernel_differential(self):
        clang = _find_clang()
        if clang is None:
            if os.environ.get("JUBILEE_REQUIRE_NATIVE_C99") == "1":
                self.fail("JUBILEE_REQUIRE_NATIVE_C99=1 set, but clang compiler not available on host")
            self.skipTest("clang compiler not available on host")
        c_src = SRC_ROOT / "jubilee_ai" / "csrc" / "jubilee_chord.c"
        self.assertTrue(c_src.is_file())
        suffix = ".dll" if os.name == "nt" else ".so"
        with tempfile.TemporaryDirectory() as tmp:
            lib_path = Path(tmp) / f"jubilee_chord{suffix}"
            cmd = [clang, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared"]
            if os.name != "nt":
                cmd.append("-fPIC")
            cmd.extend([str(c_src), "-o", str(lib_path)])
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"clang failed:\n{proc.stderr}")

            lib = ctypes.CDLL(str(lib_path))
            try:
                p, u, i64 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64
                lib.chord_pack.argtypes = [p, u, p, p, p]
                lib.chord_scan.argtypes = [p, p, p, p, u, u, i64, p, p]

                rng = np.random.default_rng(1225)
                total_cuts = 0
                for d in (1, 3, 127, 1024, 65536):
                    n = 128 if d <= 1024 else 5
                    x = rng.integers(-32767, 32768, size=(n, d), dtype=np.int16)
                    x[0, :] = 0
                    x[0, 0] = -32767
                    x[1, :] = 32767
                    x[2, :] = -32767
                    hi = np.empty_like(x, dtype=np.int8)
                    lo = np.empty_like(x, dtype=np.uint8)
                    e = np.empty(n, dtype=np.uint32)
                    for j in range(n):
                        rc = lib.chord_pack(
                            x[j].ctypes.data,
                            d,
                            hi[j].ctypes.data,
                            lo[j].ctypes.data,
                            e.ctypes.data + 4 * j,
                        )
                        self.assertEqual(rc, 0)
                    np.testing.assert_array_equal(hi.astype(np.int32) * 256 + lo, x)

                    for _ in range(4):
                        v = rng.normal(size=d)
                        q = np.rint(32767 * v / np.linalg.norm(v)).astype(np.int16)
                        gold = x.astype(np.int64) @ q.astype(np.int64)
                        coarse = (hi.astype(np.int64) * 256 + 128) @ q.astype(np.int64)
                        q2 = int(q.astype(np.int64) @ q.astype(np.int64))
                        mask = np.empty(n, dtype=np.uint8)
                        out = np.empty(n, dtype=np.int64)
                        for threshold in (-(1 << 47), 0, 1 << 47, int(gold[0]), int(gold[n // 2])):
                            rc = lib.chord_scan(
                                hi.ctypes.data,
                                lo.ctypes.data,
                                e.ctypes.data,
                                q.ctypes.data,
                                n,
                                d,
                                threshold,
                                mask.ctypes.data,
                                out.ctypes.data,
                            )
                            self.assertEqual(rc, 0)
                            expected = np.array(
                                [
                                    (threshold - int(a)) <= 0
                                    or (threshold - int(a)) ** 2 <= q2 * int(r)
                                    for a, r in zip(coarse, e)
                                ],
                                dtype=np.uint8,
                            )
                            np.testing.assert_array_equal(mask, expected)
                            np.testing.assert_array_equal(
                                out[expected.astype(bool)], gold[expected.astype(bool)]
                            )
                            self.assertFalse(np.any(gold[~expected.astype(bool)] >= threshold))
                            total_cuts += int((~expected.astype(bool)).sum())
                self.assertGreater(total_cuts, 0)
            finally:
                handle = lib._handle
                del lib
                if os.name == "nt":
                    import _ctypes

                    _ctypes.FreeLibrary(handle)


class TestD02GhostRank(unittest.TestCase):
    def test_exact_lattice_and_dgemv_vs_int64_zero_mismatches(self):
        self.assertEqual(gr.lattice(np.array([3.0, -4.0])).tolist(), [19660, -26214])
        self.assertEqual(gr.lattice((np.array([1.0, 2.0]), np.array([1.0, 1.0]))).tolist(), [0, gr.Q])
        for bad in ([np.nan], [np.inf], [0.0], [True], [0j]):
            with self.assertRaises(ValueError):
                gr.lattice(np.array(bad))

        # Extreme dimension MAX_DIM = 65536 exactness: -65536 * 32767^2
        v = np.full((1, 2, 65536), gr.Q, dtype=np.int16)
        self.assertEqual(int(gr._raw(v, -v)[0, 0]), -65536 * gr.Q**2)
        self.assertEqual(int(gr._raw(v, v)[0, 0]), 65536 * gr.Q**2)

        # Randomized + adversarial extremal differential test vs exact int64 matmul
        rng = np.random.default_rng(4242)
        for na, nb, d in ((1, 50, 384), (37, 64, 512), (16, 16, 4096)):
            a = rng.integers(-gr.Q, gr.Q + 1, size=(na, 2, d), dtype=np.int16)
            b = rng.integers(-gr.Q, gr.Q + 1, size=(nb, 2, d), dtype=np.int16)
            a[0, 0, :] = gr.Q
            b[0, 0, :] = -gr.Q
            got = gr._raw(a, b)
            ref0 = a[:, 0].astype(np.int64) @ b[:, 0].astype(np.int64).T
            ref1 = a[:, 1].astype(np.int64) @ b[:, 1].astype(np.int64).T
            ref = np.minimum(ref0, ref1)
            np.testing.assert_array_equal(got, ref)

    def test_kernel_rebuild_n1000_dgemv_speed(self):
        rng = np.random.default_rng(31415)
        n, m, d = 1000, 128, 384
        ids = [f"k{i:04d}" for i in range(n)]
        docs = rng.integers(-gr.Q, gr.Q + 1, size=(n, 2, d), dtype=np.int16)
        probes = rng.integers(-gr.Q, gr.Q + 1, size=(n, 2, d), dtype=np.int16)
        bg = rng.integers(-gr.Q, gr.Q + 1, size=(m, 2, d), dtype=np.int16)
        guards = rng.integers(-gr.Q, gr.Q + 1, size=(4, 2, d), dtype=np.int16)
        t0 = time.perf_counter()
        k = gr.GhostKernel(ids, docs, probes, bg, guards, den=100)
        elapsed = time.perf_counter() - t0
        self.assertEqual(k.n, n)
        # DGEMM/DGEMV acceleration turns 14.84s naive int64 rebuild into well under 1.0s
        self.assertLess(elapsed, 2.0, f"N=1000 kernel rebuild too slow: {elapsed:.3f}s")

    def test_singleton_and_deletion_monotonicity(self):
        for a in itertools.product(range(-1, 3), repeat=5):
            x = np.array([a], dtype=np.int64)
            z = int(gr._singletons(x)[0])
            self.assertEqual(z, max([0] + [u for u in a if a.count(u) == 1]))
            self.assertLessEqual(sum(gr._singletons(np.delete(x, i, axis=1))[0] < z for i in range(5)), 1)
        d = [_ex(i) for i in range(4)]
        k = gr.GhostKernel(["a", "b", "c", "d"], d, d, [_ex(4)] * 4, [_ex(5)], den=2)
        self.assertEqual(k.decide(_ex(0) * 2 + _ex(1) + _ex(2)).eligible, ("a",))

    def test_ghost_count_tightness_exhaustive_and_cutoffs(self):
        for n, domain in ((3, range(3)), (4, range(2))):
            edges = [(i, j) for i in range(n) for j in range(n) if i != j]
            x = [[0] * n for _ in range(n)]
            for entries in itertools.product(domain, repeat=len(edges)):
                for (i, j), val in zip(edges, entries):
                    x[i][j] = val
                ranks = _hidden_ranks(x)
                for k in range(1, n + 1):
                    self.assertLessEqual(sum(r <= k for r in ranks), gr.ghost_count(k))

        self.assertEqual(_hidden_ranks([[0, 3, 0], [3, 0, 0], [0, 0, 0]]), [1, 1, 3])
        for k in range(2, 36):
            self.assertLessEqual(max(_hidden_ranks(_sharp(k))), k)
        for n in range(2000):
            k, j = gr.cutoffs(n, 999, 100)
            self.assertLessEqual(gr.ghost_count(k) * 100, n + 1)
            self.assertGreater(gr.ghost_count(k + 1) * 100, n + 1)
            self.assertEqual(j, 10)
        self.assertEqual(gr.cutoffs(1000, 999, 100), (6, 10))
        self.assertEqual(gr.cutoffs(800, 999, 100), (5, 10))

        rng = np.random.default_rng(771)
        for _ in range(100):
            mat = rng.integers(-5, 6, size=(13, 13)).tolist()
            ranks = _hidden_ranks(mat)
            for k in range(1, 14):
                self.assertLessEqual(sum(r <= k for r in ranks), gr.ghost_count(k))

    def test_dynamic_calibration_oracle(self):
        rng = np.random.default_rng(1301)
        n, m = 24, 19
        mat = rng.integers(-3, 11, size=(n + m, n))
        ids = [f"{i:04d}" for i in range(n)]
        cal = gr.GhostCalibration(m)
        live: list[int] = []
        for _ in range(200):
            if len(live) < 2 or (len(live) < n and int(rng.integers(0, 2))):
                i = int(rng.choice(sorted(set(range(n)) - set(live))))
                cal.add(
                    ids[i],
                    to_new={ids[j]: int(mat[j, i]) for j in live},
                    from_new={ids[j]: int(mat[i, j]) for j in live},
                    public=mat[n:, i].tolist(),
                )
                live.append(i)
                live.sort()
            else:
                i = int(rng.choice(live))
                self.assertTrue(cal.drop(ids[i]))
                live.remove(i)
            g_arr, p_arr = cal.arrays()
            x = mat[np.ix_(live, live)].copy()
            np.fill_diagonal(x, 0)
            np.testing.assert_array_equal(g_arr, gr._singletons(x))
            np.testing.assert_array_equal(p_arr, gr._singletons(mat[n:, live]))
        for i in live:
            cal.drop(ids[i])
        self.assertFalse(cal._columns)
        self.assertFalse(any(t._counts or t._nodes for t in cal._public))

    def test_hot_cold_reader_masks_guards_and_ties(self):
        s = _make_ghost_store()
        for i in (3, 1, 0, 2):
            self.assertTrue(_add_ghost_fact(s, i))
        self.assertEqual(s.answer("night bird", _ex(0), _select_subject_a0), "KEY0")
        self.assertTrue(s.hot_excise("3"))
        self.assertIsNone(s._kernel)
        self.assertFalse(_add_ghost_fact(s, 3))
        self.assertFalse(_add_ghost_fact(s, 4, role="skill_role:3"))
        self.assertTrue(s.inspect_gate("night bird", _ex(0)).isolated)
        self.assertEqual(s.answer("night bird", _ex(0), _select_subject_a0), "KEY0")

        for perm in itertools.permutations(range(3)):
            cold = _make_ghost_store()
            for i in perm:
                self.assertTrue(_add_ghost_fact(cold, i))
            self.assertEqual(s.canonical_digest(), cold.canonical_digest())
            for q_idx in range(6):
                self.assertEqual(
                    s.inspect_gate("night bird", _ex(q_idx)),
                    cold.inspect_gate("night bird", _ex(q_idx)),
                )

        # Reject excised owner, structured IDs, guard queries, and malformed reader outputs
        self.assertIsNone(s.answer("absent bird", _ex(3), self.fail))
        self.assertIsNone(s.answer("svc-01-omega", _ex(0), self.fail))
        self.assertIsNone(s.answer("vague", _ex(4), self.fail))
        self.assertIsNone(s.answer("night bird", _ex(0), lambda *_: 0))
        self.assertIsNone(s.answer("night bird", _ex(0), lambda *_: True))
        self.assertIsNone(s.answer("night bird", _ex(0), lambda *_: "KEY3"))
        self.assertIsNone(s.answer("night bird", _ex(0), lambda *_: None))

        # Defensive copy & masking across all 6 permutations
        s2 = _make_ghost_store()
        a = _ex(0)
        self.assertTrue(_add_ghost_fact(s2, 0, row=a))
        a[:] = 0
        for i in (1, 2):
            self.assertTrue(_add_ghost_fact(s2, i))
        seen_perms = []

        def check_mask(q, rows):
            self.assertFalse(any("KEY" in t for t in rows))
            self.assertTrue(all("[VALUE]" in t for t in rows))
            seen_perms.append(rows)
            return _select_subject_a0(q, rows)

        self.assertEqual(s2.answer("night bird", _ex(0), check_mask), "KEY0")
        self.assertEqual(len(set(seen_perms)), 6)

        for bad in (_ex(3).astype(float), _ex(3) * gr.Q, _ex(3).astype(bool), _ex(3) * 0):
            with self.assertRaises(ValueError):
                _add_ghost_fact(s2, 3, row=bad)
        self.assertTrue(_add_ghost_fact(s2, 3))
        s2._mem.cstar.excise("0")
        self.assertIsNone(s2.answer("night bird", _ex(0), self.fail))
        self.assertNotIn("0", s2._rows)

        # Ties, guards, public bank, and two-view minimum
        d = [_ex(i) for i in range(3)]
        k1 = gr.GhostKernel(["a", "b", "c"], d, d, [_ex(0)] * 4, [_ex(1)], den=2)
        self.assertFalse(k1.decide(_ex(0)).eligible)
        self.assertFalse(k1.decide(_ex(1)).eligible)
        k2 = gr.GhostKernel(["a", "b", "c"], d, d, [_ex(4)] * 4, [_ex(5)], den=2)
        self.assertFalse(k2.decide(_ex(1) + _ex(2)).eligible)
        self.assertEqual(k2.decide(_ex(0) * 2 + _ex(1)).eligible, ("a", "b"))
        self.assertFalse(k2.decide(_ex(0) * 2 + _ex(1)).isolated)
        self.assertFalse(gr.GhostKernel(["a", "b", "c"], d, d, [_ex(4)], [_ex(5)]).decide(_ex(0)).eligible)
        q_split = _ex(0).copy()
        q_split[1, :] = _ex(1)[1]
        self.assertFalse(k2.decide(q_split).eligible)

    def test_lock_free_reader_snapshot_concurrent_read_and_fail_closed_excise(self):
        # Part A: Concurrent inspect_gate() must NOT block while answer() is inside reader(),
        # and because C* revision is unchanged, answer() still succeeds!
        s_read = _make_ghost_store()
        for i in range(4):
            self.assertTrue(_add_ghost_fact(s_read, i))

        in_reader = threading.Event()
        concurrent_read_done = threading.Event()
        concurrent_decision: list = []

        def concurrent_reader():
            if in_reader.wait(2.0):
                concurrent_decision.append(s_read.inspect_gate("night bird", _ex(0)))
                concurrent_read_done.set()

        def slow_reader_no_mut(q, rows):
            in_reader.set()
            # Must complete WITHOUT deadlocking while we are inside reader()!
            self.assertTrue(concurrent_read_done.wait(2.0), "Locks were NOT released during reader()!")
            return _select_subject_a0(q, rows)

        t_read = threading.Thread(target=concurrent_reader)
        t_read.start()
        ans_ok = s_read.answer("night bird", _ex(0), slow_reader_no_mut)
        t_read.join(3.0)
        self.assertFalse(t_read.is_alive())
        self.assertEqual(ans_ok, "KEY0")
        self.assertEqual(len(concurrent_decision), 1)
        self.assertEqual(concurrent_decision[0].eligible, ("0",))

        # Part B: Concurrent hot_excise() on winner MUST NOT block while reader() runs,
        # AND answer() MUST fail closed (return None) when it sees m.cstar.revision != rev!
        s_exc = _make_ghost_store()
        for i in range(4):
            self.assertTrue(_add_ghost_fact(s_exc, i))

        reader_started = threading.Event()
        excise_finished = threading.Event()
        excise_result: list[bool] = []

        def concurrent_exciser():
            if reader_started.wait(2.0):
                excise_result.append(s_exc.hot_excise("0"))
                excise_finished.set()

        def slow_reader_during_excise(q, rows):
            reader_started.set()
            # If GhostRank held locks during reader(), hot_excise("0") would deadlock here!
            self.assertTrue(
                excise_finished.wait(2.0),
                "Concurrent hot_excise() blocked while reader() was executing!",
            )
            return _select_subject_a0(q, rows)

        t_exc = threading.Thread(target=concurrent_exciser)
        t_exc.start()
        ans_revoked = s_exc.answer("night bird", _ex(0), slow_reader_during_excise)
        t_exc.join(3.0)
        self.assertFalse(t_exc.is_alive())
        self.assertEqual(excise_result, [True])
        self.assertIsNone(ans_revoked)
        self.assertIsNone(s_exc.answer("night bird", _ex(0), self.fail))

        # Part C: Concurrent hot_excise() of a non-winner ALSO bumps C* revision -> fail closed!
        s_other = _make_ghost_store()
        for i in range(4):
            self.assertTrue(_add_ghost_fact(s_other, i))

        reader_started2 = threading.Event()
        excise_finished2 = threading.Event()

        def excise_other():
            if reader_started2.wait(2.0):
                s_other.hot_excise("3")
                excise_finished2.set()

        def reader_wait_other(q, rows):
            reader_started2.set()
            self.assertTrue(excise_finished2.wait(2.0))
            return _select_subject_a0(q, rows)

        t_other = threading.Thread(target=excise_other)
        t_other.start()
        self.assertIsNone(s_other.answer("night bird", _ex(0), reader_wait_other))
        t_other.join(3.0)
        self.assertFalse(t_other.is_alive())
        # Subsequent fresh call on the new epoch succeeds!
        self.assertEqual(s_other.answer("night bird", _ex(0), _select_subject_a0), "KEY0")

    def test_max_cell_size_capacity_guards(self):
        # 1. GhostKernel direct capacity guard
        d5 = [_ex(i % 4) for i in range(5)]
        with self.assertRaises(ValueError):
            gr.GhostKernel(["a", "b", "c", "d", "e"], d5, d5, [_ex(5)] * 4, [_ex(4)], den=2, max_cell_size=4)

        # 2. GhostRank capacity guard: rejects overflow without corrupting state, recovers after excise
        s = _make_ghost_store(max_cell_size=4)
        for i in range(4):
            self.assertTrue(_add_ghost_fact(s, i))
        digest_at_cap = s.canonical_digest()
        with self.assertRaises(ValueError):
            _add_ghost_fact(s, 4)
        self.assertEqual(s.canonical_digest(), digest_at_cap)
        self.assertEqual(len(s._rows), 4)

        # After excising one row, a fresh item can be enrolled within max_cell_size
        self.assertTrue(s.hot_excise("3"))
        self.assertTrue(_add_ghost_fact(s, 4))
        self.assertEqual(len(s._rows), 4)

        # 3. GhostCalibration capacity guard
        cal = gr.GhostCalibration(2, max_cell_size=2)
        cal.add("k0", to_new={}, from_new={}, public=[1, 2])
        cal.add("k1", to_new={"k0": 3}, from_new={"k0": 4}, public=[5, 6])
        with self.assertRaises(ValueError):
            cal.add("k2", to_new={"k0": 1, "k1": 1}, from_new={"k0": 1, "k1": 1}, public=[1, 1])

    def test_zero_label_subject_extractor_and_symmetric_two_view_builder(self):
        # Capitalized multi-word entity extraction on questions and masked facts
        q1 = "Where do after-hours emergencies for Northern Meridian Harbor get directed?"
        d1 = "The maritime customs clearance escalation desk for Northern Meridian Harbor routes overnight alerts to Lisbon Hub."
        span1 = (d1.index("Lisbon Hub"), d1.index("Lisbon Hub") + len("Lisbon Hub"))

        self.assertEqual(gr.extract_prose_subject(q1), "Northern Meridian Harbor")
        v0_d, v1_d_full, v1_d_shell = gr.build_two_view_texts(d1, answer_span=span1)
        self.assertEqual(v0_d, "Northern Meridian Harbor")
        self.assertNotIn("Lisbon Hub", v0_d)
        self.assertNotIn("Lisbon Hub", v1_d_full)
        self.assertNotIn("Lisbon Hub", v1_d_shell)
        self.assertIn("[VALUE]", v1_d_full)
        self.assertIn("[ENTITY]", v1_d_shell)
        self.assertNotIn("Northern Meridian Harbor", v1_d_shell)

        v0_q, v1_q_full, v1_q_shell = gr.build_two_view_texts(q1)
        self.assertEqual(v0_q, v0_d)  # View-0 space matches identically!
        self.assertEqual(v1_q_shell, "Where do after-hours emergencies for [ENTITY] get directed?")

        # CamelCase / short multi-word proper nouns & lowercase fallback
        self.assertEqual(gr.extract_prose_subject("Who approves runs at Vespera BioLabs?"), "Vespera BioLabs")
        self.assertEqual(
            gr.extract_prose_subject("where do after-hours emergencies for northern meridian harbor get directed?"),
            "northern meridian harbor",
        )

        # Generic boilerplate guard prompts return empty subject -> fallback cleanly without zero-sub
        for gp in (
            "Where do after-hours emergencies get directed?",
            "Which desk routes overnight alerts?",
            "What hub manages nighttime alert routing?",
        ):
            self.assertEqual(gr.extract_prose_subject(gp), "")
            gv0, gvf, gvs = gr.build_two_view_texts(gp)
            self.assertEqual(gv0, gp)
            self.assertEqual(gvf, gp)
            self.assertEqual(gvs, "")

        # Order-invariant deterministic batch encoding via encode_two_view_q15
        def det_embed(texts):
            out = np.zeros((len(texts), 32), dtype=np.float64)
            for idx_t, s in enumerate(texts):
                h = gr.hashlib.sha256(s.encode("utf-8")).digest()
                out[idx_t] = np.frombuffer(h, dtype=np.uint8).astype(np.float64) - 127.5
            return out

        batch_texts = [q1, "Who approves runs at Vespera BioLabs?", "Where do after-hours emergencies get directed?"]
        e_fwd = gr.encode_two_view_q15(det_embed, batch_texts)
        e_rev = gr.encode_two_view_q15(det_embed, list(reversed(batch_texts)))
        self.assertEqual(e_fwd.shape, (3, 2, 32))
        self.assertEqual(e_fwd.dtype, np.dtype("<i2"))
        self.assertFalse(e_fwd.flags.writeable)
        np.testing.assert_array_equal(e_fwd, e_rev[::-1])


class TestV1021SubspaceBlockAndHi8Chord(unittest.TestCase):
    def _brute_force_rotated(self, items: dict[str, np.ndarray], query: np.ndarray, dim: int, basis: np.ndarray | None, top_k: int):
        q_in = query if basis is None else (np.asarray(query, dtype=np.float64) @ basis.T)
        q = ch.quantize_q15(q_in, dim).astype(np.int64)
        scored = []
        for sid, raw_v in items.items():
            v_in = raw_v if basis is None else (np.asarray(raw_v, dtype=np.float64) @ basis.T)
            x = ch.quantize_q15(v_in, dim).astype(np.int64)
            scored.append((-int(np.dot(q, x)), sid))
        scored.sort()
        return [(sid, -neg_s) for neg_s, sid in scored[:top_k]]

    def test_exact_block_prefix_and_hi8_bound_inequalities(self):
        rng = np.random.default_rng(20261218)
        dim = 64
        slices = ch._make_block_slices(dim, 8)
        pole = ch.quantize_q15(rng.normal(size=dim), dim)
        p_norms = [ch.dot_q15(pole[a:b], pole[a:b]) for a, b in slices]
        for _ in range(300):
            q = ch.quantize_q15(rng.normal(size=dim), dim)
            x = ch.quantize_q15(rng.normal(size=dim), dim)
            exact = ch.dot_q15(q, x)
            # 1) block_chord_bound
            angs = [ch.dot_q15(pole[a:b], q[a:b]) for a, b in slices]
            q2s = [ch.dot_q15(q[a:b], q[a:b]) for a, b in slices]
            r2s = [ch.dot_q15(x[a:b], x[a:b]) + 10 for a, b in slices]
            ps = [ch.dot_q15(pole[a:b], x[a:b]) for a, b in slices]
            los = [p - 500 for p in ps]
            his = [p + 500 for p in ps]
            self.assertGreaterEqual(ch.block_chord_bound(angs, p_norms, q2s, r2s, los, his), exact)
            # 2) prefix_tail_bound
            head = ch.dot_q15(q[:16], x[:16])
            qt2 = ch.dot_q15(q[16:], q[16:])
            xt2 = ch.dot_q15(x[16:], x[16:])
            self.assertGreaterEqual(ch.prefix_tail_bound(head, qt2, xt2), exact)
            # 3) hi8_chord_bound
            sx, hx, ex2, h2x = ch._pack_hi8_matrix(x[None, :])
            sq, hq, eq2, _ = ch._pack_hi8_matrix(q[None, :])
            coarse = int(hq[0].astype(np.int64) @ hx[0].astype(np.int64))
            ub_hi8 = ch.hi8_chord_bound(coarse, sx, sq, int(eq2[0]), int(h2x[0]), ch.dot_q15(q, q), int(ex2[0]))
            self.assertGreaterEqual(ub_hi8, exact)

    def test_public_basis_prefix_block_and_hi8_exact_hot_eq_cold(self):
        rng = np.random.default_rng(8888)
        py_rng = random.Random(8888)
        dim = 128
        n_docs = 1500
        sv = np.array([1.0 / ((i + 1) ** 0.85) for i in range(dim)], dtype=np.float64)
        rot_true, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        pub_anchors = (rng.normal(size=(128, dim)) * sv[None, :]) @ rot_true.T

        basis1, poles1 = ch.make_epoch0_public_basis(pub_anchors, n_poles=32, subspace_dim=24, seed=5)
        basis2, poles2 = ch.make_epoch0_public_basis(pub_anchors, n_poles=32, subspace_dim=24, seed=5)
        np.testing.assert_array_equal(basis1, basis2)
        np.testing.assert_array_equal(poles1, poles2)
        np.testing.assert_allclose(basis1 @ basis1.T, np.eye(dim), atol=1e-12)

        vecs = (rng.normal(size=(n_docs, dim)) * sv[None, :]) @ rot_true.T
        sids = [f"d{i:05d}" for i in range(n_docs)]
        idx = ch.FixedAnchorChordIndex(
            dim,
            poles=poles1,
            poles_prequantized=True,
            basis=basis1,
            n_blocks=8,
            prefix_dim=24,
            block_size=64,
        )
        self.assertTrue(all(idx.enroll_batch(sids, vecs)))
        items = {sids[i]: vecs[i] for i in range(n_docs)}

        total_pruned_cells = 0
        total_pruned_subvec = 0
        for qi in range(25):
            q = vecs[qi] + 0.35 * ((rng.normal(size=dim) * sv) @ rot_true.T)
            got, st = idx.retrieve_with_stats(q, top_k=10, exact=True)
            gold = self._brute_force_rotated(items, q, dim, basis1, top_k=10)
            self.assertEqual(got, gold)
            total_pruned_cells += st["cells_pruned"]
            total_pruned_subvec += st["vectors_pruned_subvec"]
        self.assertGreater(total_pruned_cells + total_pruned_subvec, 0)

        # Hot == Cold across 6 random k! permutations after 300 live excisions (both exact & ANN!)
        excised = sids[:300]
        for s in excised:
            self.assertTrue(idx.hot_excise(s))
        surv_pairs = [(sids[i], vecs[i]) for i in range(300, n_docs)]
        q_probe = vecs[305] + 0.25 * ((rng.normal(size=dim) * sv) @ rot_true.T)
        hot_dig = idx.canonical_digest()
        hot_ex = idx.retrieve(q_probe, top_k=10, exact=True)
        hot_ann = idx.retrieve(q_probe, top_k=10, exact=False, n_probe=8)
        for p in range(6):
            perm = list(surv_pairs)
            py_rng.shuffle(perm)
            cold = ch.FixedAnchorChordIndex(
                dim,
                poles=poles1,
                poles_prequantized=True,
                basis=basis1,
                n_blocks=8,
                prefix_dim=24,
                block_size=64,
            )
            self.assertTrue(all(cold.enroll_batch([x[0] for x in perm], np.stack([x[1] for x in perm]))))
            self.assertEqual(cold.canonical_digest(), hot_dig)
            self.assertEqual(cold.retrieve(q_probe, top_k=10, exact=True), hot_ex)
            self.assertEqual(cold.retrieve(q_probe, top_k=10, exact=False, n_probe=8), hot_ann)

        # Unrotated isotropic hi8 exact filter: 0 mismatches + real sub-vector pruning!
        iso_vecs = rng.normal(size=(800, dim))
        iso_sids = [f"iso{i:04d}" for i in range(800)]
        iso_idx = ch.FixedAnchorChordIndex(dim, n_poles=16, seed=9, use_hi8_filter=True, block_size=64)
        self.assertTrue(all(iso_idx.enroll_batch(iso_sids, iso_vecs)))
        iso_map = {iso_sids[i]: iso_vecs[i] for i in range(800)}
        hi8_pruned = 0
        for qi in range(20):
            q = iso_vecs[qi] + 0.5 * rng.normal(size=dim)
            got, st = iso_idx.retrieve_with_stats(q, top_k=10, exact=True)
            gold = self._brute_force_rotated(iso_map, q, dim, None, top_k=10)
            self.assertEqual(got, gold)
            hi8_pruned += st["vectors_pruned_subvec"]
        self.assertGreater(hi8_pruned, 0)

    def test_c99_vs_numpy_adaptive_hi8_bit_exact_parity_and_flat_scan(self):
        rng = np.random.default_rng(20261219)
        py_rng = random.Random(20261219)
        dim = 128
        n_docs = 640
        # Mix isotropic unit-sphere rows (sx=5/6) with spiky outlier rows (sx=7/8) and exact duplicates (ties!)
        vecs = rng.normal(size=(n_docs, dim))
        vecs[0] = np.zeros(dim)
        vecs[0, 0] = 1.0  # extreme spike -> sx=8
        vecs[1] = np.zeros(dim)
        vecs[1, 0] = 0.7
        vecs[1, 1] = 0.7  # sx=8
        vecs[2] = vecs[10].copy()  # exact score tie test
        vecs[3] = vecs[10].copy()  # 3-way tie test
        sids = [f"v{i:04d}" for i in range(n_docs)]

        qmat = np.stack([ch.quantize_q15(v, dim) for v in vecs], axis=0)
        lib = ch.load_native_chord_lib()
        np_h8, np_sh, np_sqh, np_sqe = ch._pack_hi8_adaptive_per_row(qmat, native_lib=None)
        # Verify mixed per-row shifts actually span both tight (<=6) and spiky (8) rows
        self.assertIn(8, set(int(x) for x in np_sh))
        self.assertTrue(any(int(x) <= 6 for x in np_sh))

        if lib is None and os.environ.get("JUBILEE_REQUIRE_NATIVE_C99") == "1":
            self.fail("JUBILEE_REQUIRE_NATIVE_C99=1 set, but native jubilee_chord.c failed to load")
        if lib is not None:
            c_h8, c_sh, c_sqh, c_sqe = ch._pack_hi8_adaptive_per_row(qmat, native_lib=lib)
            np.testing.assert_array_equal(c_h8, np_h8)
            np.testing.assert_array_equal(c_sh, np_sh)
            np.testing.assert_array_equal(c_sqh, np_sqh)
            np.testing.assert_array_equal(c_sqe, np_sqe)

        items = {sids[i]: vecs[i] for i in range(n_docs)}
        for n_poles in (1, 16):
            idx_c99 = ch.FixedAnchorChordIndex(
                dim, n_poles=n_poles, seed=11, use_hi8_filter=True, use_native_c99=True, block_size=64
            )
            idx_np = ch.FixedAnchorChordIndex(
                dim, n_poles=n_poles, seed=11, use_hi8_filter=True, use_native_c99=False, block_size=64
            )
            self.assertTrue(all(idx_c99.enroll_batch(sids, vecs)))
            self.assertTrue(all(idx_np.enroll_batch(sids, vecs)))
            self.assertEqual(idx_c99.canonical_digest(), idx_np.canonical_digest())

            total_pruned_c = 0
            total_pruned_np = 0
            for qi in range(25):
                q = vecs[qi] + (0.0 if qi in (0, 2, 10) else 0.35 * rng.normal(size=dim))
                gold = self._brute_force_rotated(items, q, dim, None, top_k=10)
                got_c, st_c = idx_c99.retrieve_with_stats(q, top_k=10, exact=True)
                got_np, st_np = idx_np.retrieve_with_stats(q, top_k=10, exact=True)
                self.assertEqual(got_c, gold)
                self.assertEqual(got_np, gold)
                total_pruned_c += st_c["vectors_pruned_subvec"]
                total_pruned_np += st_np["vectors_pruned_subvec"]
            self.assertGreater(total_pruned_c, 0)
            self.assertGreater(total_pruned_np, 0)

            # Hot == Cold across 5 random k! permutations after 160 excisions on C99 adaptive hi8
            for s in sids[:160]:
                self.assertTrue(idx_c99.hot_excise(s))
            surv_pairs = [(sids[i], vecs[i]) for i in range(160, n_docs)]
            hot_dig = idx_c99.canonical_digest()
            q_probe = vecs[175] + 0.2 * rng.normal(size=dim)
            hot_res = idx_c99.retrieve(q_probe, top_k=10, exact=True)
            for _ in range(5):
                perm = list(surv_pairs)
                py_rng.shuffle(perm)
                cold = ch.FixedAnchorChordIndex(
                    dim, n_poles=n_poles, seed=11, use_hi8_filter=True, use_native_c99=True, block_size=64
                )
                self.assertTrue(all(cold.enroll_batch([x[0] for x in perm], np.stack([x[1] for x in perm]))))
                self.assertEqual(cold.canonical_digest(), hot_dig)
                self.assertEqual(cold.retrieve(q_probe, top_k=10, exact=True), hot_res)

    def test_ghost_rank_possessive_multi_entity_and_strict_contrast_prompt(self):
        # Possessive stripping (ASCII apostrophe and curly apostrophe)
        self.assertEqual(gr.extract_prose_subject("What is George Rankin's occupation?"), "George Rankin")
        self.assertEqual(gr.extract_prose_subject("What is George Rankin’s occupation?"), "George Rankin")
        self.assertEqual(
            gr.extract_prose_subject("Who was the author of Pride and Prejudice?"),
            "Pride and Prejudice",
        )
        # Multi-entity extraction (ranked longest-first, deduplicated)
        ents = gr.extract_prose_subjects(
            "Did Marie Curie collaborate with Pierre Curie during research?",
            max_subjects=2,
        )
        self.assertEqual(ents, ("Pierre Curie", "Marie Curie"))
        # Strict entity contrast prompt formatting
        prompt = gr.format_value_blind_reader_prompt(
            "What is George Rankin's occupation?",
            [
                "The occupation of George Rankin is [VALUE].",
                "The occupation of George Washington is [VALUE].",
                "The occupation of Marie Curie is [VALUE].",
            ],
            strict_entity_contrast=True,
        )
        self.assertIn("BOTH the exact entity/organization name", prompt)
        self.assertIn("differs even by one modifier word", prompt)
        self.assertIn("A: The occupation of George Rankin is [VALUE].", prompt)
        self.assertIn("Reply ONLY with a single letter: A, B, C, or N.", prompt)
        # Legacy lighter prompt formatting + fail-closed arity guard
        prompt_lite = gr.format_value_blind_reader_prompt(
            "What is George Rankin's occupation?",
            (
                "The occupation of George Rankin is [VALUE].",
                "The occupation of George Washington is [VALUE].",
                "The occupation of Marie Curie is [VALUE].",
            ),
            strict_entity_contrast=False,
        )
        self.assertNotIn("differs even by one modifier word", prompt_lite)
        self.assertIn("Reply ONLY with A, B, C, or N (None).", prompt_lite)
        with self.assertRaises(ValueError):
            gr.format_value_blind_reader_prompt("Q?", ("only one",))

    def test_v103_hi4_hi8_cascade_c99_parity_and_exact_top_k(self):
        rng = np.random.default_rng(1032026)
        dim = 128
        n_docs = 512
        vecs = rng.standard_normal((n_docs, dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs[0] = np.zeros(dim, dtype=np.float32)
        vecs[0, 0] = 1.0  # s4=13 spike
        vecs[1] = vecs[10].copy()  # tie test
        qmat = ch._quantize_q15_batch(vecs, dim)

        lib = ch.load_native_chord_lib()
        np_h4, np_s4, np_qh4, np_qe4 = ch.pack_hi4_adaptive_per_row(qmat, native_lib=None)
        self.assertEqual(np_h4.shape, (n_docs, dim // 2))
        self.assertIn(13, set(int(x) for x in np_s4))
        self.assertTrue(any(int(x) <= 10 for x in np_s4))

        if lib is None and os.environ.get("JUBILEE_REQUIRE_NATIVE_C99") == "1":
            self.fail("JUBILEE_REQUIRE_NATIVE_C99=1 set, but native jubilee_chord.c failed to load")
        if lib is not None:
            c_h4, c_s4, c_qh4, c_qe4 = ch.pack_hi4_adaptive_per_row(qmat, native_lib=lib)
            np.testing.assert_array_equal(c_h4, np_h4)
            np.testing.assert_array_equal(c_s4, np_s4)
            np.testing.assert_array_equal(c_qh4, np_qh4)
            np.testing.assert_array_equal(c_qe4, np_qe4)

            c_h8, c_s8, c_qh8, c_qe8 = ch._pack_hi8_adaptive_per_row(qmat, native_lib=lib)
            keep = np.empty(n_docs, dtype=np.uint8)
            score = np.empty(n_docs, dtype=np.int64)
            s1_c = ctypes.c_uint32(0)
            s2_c = ctypes.c_uint32(0)
            qmat_f64 = qmat.astype(np.float64)
            s1_pruned_total = 0
            s2_pruned_total = 0
            for qi in range(15):
                q = ch.quantize_q15(vecs[qi] + 0.35 * rng.standard_normal(dim), dim)
                q_c = np.ascontiguousarray(q, dtype=np.int16)
                rc = lib.chord_scan_hi4_hi8_cascade(
                    c_h4.ctypes.data, c_s4.ctypes.data, c_qh4.ctypes.data, c_qe4.ctypes.data,
                    c_h8.ctypes.data, c_s8.ctypes.data, c_qh8.ctypes.data, c_qe8.ctypes.data,
                    np.ascontiguousarray(qmat, dtype=np.int16).ctypes.data, q_c.ctypes.data,
                    n_docs, dim, 10, -(1 << 60),
                    keep.ctypes.data, score.ctypes.data, ctypes.byref(s1_c), ctypes.byref(s2_c),
                )
                self.assertEqual(rc, 0)
                hits = np.flatnonzero(keep)
                got = sorted([(-int(score[i]), int(i)) for i in hits])[:10]
                gold_sc = np.rint(qmat_f64 @ q.astype(np.float64)).astype(np.int64)
                gold = sorted([(-int(gold_sc[i]), i) for i in range(n_docs)])[:10]
                self.assertEqual(got, gold)
                s1_pruned_total += n_docs - int(s1_c.value)
                s2_pruned_total += n_docs - int(s2_c.value)
            self.assertGreater(s1_pruned_total, 0)
            self.assertGreater(s2_pruned_total, s1_pruned_total)

    def test_v103_native_c99_splice_bit_exact_parity_with_python(self):
        import hashlib
        import secrets
        from jubilee_ai import splice_radix as sr
        from jubilee_ai._ed25519 import ed25519_public_key

        lib = sr.load_native_splice_lib()
        if lib is None:
            if os.environ.get("JUBILEE_REQUIRE_NATIVE_C99") == "1":
                self.fail("JUBILEE_REQUIRE_NATIVE_C99=1 set, but native jubilee_splice.c failed to load")
            self.skipTest("No C99 compiler available")

        cfg_d = hashlib.sha256(b"v103-splice-parity-cfg").digest()
        cfg_l = sr.splice_tree_config(cfg_d, b"L")
        n = 400
        keys_int = [sr.splice_key(f"rec_{i:04d}") for i in range(n)]
        keys_b = np.frombuffer(b"".join(sr.splice_key_bytes(k) for k in keys_int), dtype=np.uint8).reshape(n, 32)
        vals_b = np.frombuffer(
            b"".join(hashlib.sha256(f"val_{i}".encode()).digest() for i in range(n)),
            dtype=np.uint8,
        ).reshape(n, 32)

        py_tips = [sr.splice_tip(keys_int[i], vals_b[i].tobytes(), i) for i in range(n)]
        py_tree = sr.splice_cold(py_tips)
        c_tree = sr.NativeSpliceTree.from_kv_arrays(keys_b, vals_b, extra_nodes=256, native_lib=lib)

        self.assertEqual(c_tree.count, n)
        self.assertEqual(c_tree.root(cfg_l), sr.splice_root(cfg_l, py_tree))

        # Bit-identical wire proofs (both present and absent keys!)
        for probe_k in (keys_int[0], keys_int[17], keys_int[399], sr.splice_key("never_enrolled")):
            p_py = sr.splice_prove(py_tree, probe_k)
            p_c = c_tree.prove(probe_k)
            self.assertEqual(p_c, p_py)
            is_in = probe_k in keys_int
            val_exp = vals_b[keys_int.index(probe_k)].tobytes() if is_in else None
            self.assertTrue(c_tree.verify(cfg_l, c_tree.root(cfg_l), probe_k, val_exp, p_c))
            self.assertTrue(sr.splice_verify(cfg_l, sr.splice_root(cfg_l, py_tree), probe_k, val_exp, p_c))

        # Dual-tree native Ed25519 deletion proof verified by pure-Python verifier!
        seed32 = secrets.token_bytes(32)
        pub32 = ed25519_public_key(seed32)
        dead_c = sr.NativeSpliceTree(capacity_nodes=256, native_lib=lib)
        for seq_i in range(1, 16):
            env = sr.build_dual_tree_deletion_proof_native(
                config_digest=cfg_d,
                seq=seq_i,
                live_tree=c_tree,
                dead_tree=dead_c,
                key_bytes32=keys_b[seq_i - 1].tobytes(),
                seed32=seed32,
                public_key=pub32,
            )
            self.assertTrue(
                sr.verify_dual_tree_deletion_proof(
                    env.to_bytes(), public_key=pub32, expected_config_digest=cfg_d, expected_seq=seq_i
                )
            )
            # 1-bit tamper fails closed
            bad = bytearray(env.to_bytes())
            bad[40] ^= 1
            self.assertFalse(sr.verify_dual_tree_deletion_proof(bytes(bad), public_key=pub32))

        # Batch delete next 100 keys -> Hot == Cold bit-identical to pure-Python splice_cold!
        del_n = c_tree.delete_batch(keys_b[15:115])
        self.assertEqual(del_n, 100)
        self.assertEqual(c_tree.count, n - 115)
        py_cold_surv = sr.splice_cold(list(reversed(py_tips[115:])))
        self.assertEqual(c_tree.root(cfg_l), sr.splice_root(cfg_l, py_cold_surv))

    def test_v103_chord_ghost_calibration_exact_oracle_and_universal_chat_reader(self):
        rng = np.random.default_rng(10399)
        n, d = 64, 64
        docs = np.stack([
            np.stack([ch.quantize_q15(rng.standard_normal(d), d), ch.quantize_q15(rng.standard_normal(d), d)], axis=0)
            for _ in range(n)
        ], axis=0)
        probes = docs.copy()
        # Inject deliberate exact duplicates/ties to exercise the exact tie-breaking fallback too!
        docs[1] = docs[0].copy()
        docs[2] = docs[0].copy()
        probes[3] = docs[0].copy()
        bias = rng.integers(0, 50_000_000, size=n, dtype=np.int64)

        # Independent O(N^2) scalar oracle
        gold_g = np.zeros(n, dtype=np.int64)
        for i in range(n):
            vals = []
            for j in range(n):
                if j == i:
                    continue
                s0 = ch.dot_q15(probes[i, 0], docs[j, 0])
                s1 = ch.dot_q15(probes[i, 1], docs[j, 1])
                adj = min(s0, s1) - int(bias[j])
                if adj > 0:
                    vals.append(adj)
            singles = [v for v in vals if vals.count(v) == 1]
            gold_g[i] = max(singles) if singles else 0

        g_np, _ = gr.calibrate_ghost_scores_chord(docs, probes, bias, native_lib=None)
        np.testing.assert_array_equal(g_np, gold_g)
        lib = ch.load_native_chord_lib()
        if lib is None and os.environ.get("JUBILEE_REQUIRE_NATIVE_C99") == "1":
            self.fail("JUBILEE_REQUIRE_NATIVE_C99=1 set, but native jubilee_chord.c failed to load")
        if lib is not None:
            g_c, ref_cnt = gr.calibrate_ghost_scores_chord(docs, probes, bias, native_lib=lib)
            np.testing.assert_array_equal(g_c, gold_g)
            self.assertLess(ref_cnt, n * (n - 1))

        # Unicode + title subject extraction checks
        self.assertEqual(gr.extract_prose_subject("What is Leona Detiège's occupation?"), "Leona Detiège")
        self.assertEqual(gr.extract_prose_subject("Who was the screenwriter for Star Trek: First Contact?"), "Star Trek: First Contact")
        self.assertEqual(gr.extract_prose_subject("Who is the author of The Story of the Daughters of Quchan?"), "The Story of the Daughters of Quchan")
        self.assertEqual(gr.extract_prose_subject("What sport does Exeter City F.C. play?"), "Exeter City F.C.")

        # Universal chat messages + auto-calibrated abstention bias centering BOTH biased-positive & biased-negative LLMs!
        msgs = gr.format_value_blind_reader_messages("Q?", ("A", "B", "C"))
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["role"], "user")

        def make_biased_sim(raw_offset: float):
            def sim(q: str, cands: tuple[str, str, str]):
                subj = gr.extract_prose_subject(q).lower()
                # Check if exact subject appears in candidate AND question predicate roughly overlaps
                hits = [subj and (subj in c.lower()) and ("parking fee" not in q.lower()) for c in cands]
                sA = (5.0 if hits[0] else 0.0) + raw_offset
                sB = (5.0 if hits[1] else 0.0) + raw_offset
                sC = (5.0 if hits[2] else 0.0) + raw_offset
                return (sA, sB, sC, 0.0)
            return sim

        # Both an overly eager (+4.0) Llama-like model and overly shy (-4.0) Qwen-like model self-calibrate to 100%!
        for raw_off in (+4.0, -4.0, 0.0):
            reader = gr.CalibratedValueBlindReader(make_biased_sim(raw_off))
            self.assertEqual(
                reader("Who leads Cetus Orbit Station?", ("Vela Orbit Station is [VALUE].", "Cetus Orbit Station is [VALUE].", "Draco Orbit Station is [VALUE].")),
                1,
            )
            self.assertIsNone(
                reader("Who leads Southern Orbit Station?", ("Vela Orbit Station is [VALUE].", "Cetus Orbit Station is [VALUE].", "Draco Orbit Station is [VALUE].")),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
