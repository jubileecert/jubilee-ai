"""Jubilee Loom integration tests using real sealed Windows x64 binaries."""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import itertools
import json
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from jubilee_ai import (JubileeLoom, LoomGuardedMemory, TwoWorldHybridMemory,
                        build_min_degree_junction_tree, audit_signed_network,
                        discretize_integer_patches, verify_deletion_bundle)
from jubilee_ai import loom_v1
from jubilee_ai.loom_gate import BLOCK, INTERVAL, POINT, canonical

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT.joinpath("src", "jubilee_ai")
BINS = PKG.joinpath("_loom_bins")
RING = [(0, 1, 0), (1, 2, 1), (2, 3, 0), (3, 0, 0)]
BAGS = [(-1, [0, 1], [1]*4), (0, [1, 2], [1]*4), (1, [2, 3], [1]*4)]
GOOD = dict(kind="junction", n_vars=4, bags=BAGS)
ANTI = [(0, 1, 1, 0)]*3
BAD = dict(kind="sheaf", tables=ANTI)


class LoomIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.l = JubileeLoom()

    def test_integer_ast(self):
        for file in ("loom_v1.py", "loom_gate.py", "loom_adapters.py"):
            for n in ast.walk(ast.parse(PKG.joinpath(file).read_text(encoding="utf-8"))):
                self.assertNotIsInstance(n, (ast.Assert, ast.Div))
                self.assertFalse(isinstance(n, ast.Constant) and isinstance(n.value, float))
                self.assertFalse(isinstance(n, ast.Name) and n.id == "float")

    def test_pins_and_one_bit_rejection_before_every_load(self):
        plat = loom_v1.current_platform_key()
        pins = loom_v1.platform_pins(plat)
        suffix = loom_v1._PLATFORM_SUFFIX[plat]
        self.assertEqual(len(pins), 6)
        self.assertEqual(
            sum(BINS.joinpath(name + suffix).stat().st_size for name in pins),
            sum(size for size, _ in pins.values()),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for name, (size, pin) in pins.items():
                data = bytearray(BINS.joinpath(name + suffix).read_bytes())
                self.assertEqual((len(data), hashlib.sha256(data).hexdigest()), (size, pin))
                data[len(data)//2] ^= 1
                Path(tmp, name + suffix).write_bytes(data)
                with patch("ctypes.CDLL") as loader:
                    with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                        loom_v1._load(Path(tmp), name, platform_key=plat)
                    loader.assert_not_called()
            with self.assertRaises(RuntimeError):
                JubileeLoom(tmp)

    def test_sheaf_primal_and_dual(self):
        for tables in (ANTI, ANTI+[(1, 0, 0, 1)]):
            r = self.l.check_sheaf_gluing(tables)
            self.assertFalse(r.feasible)
            tag, B, D, gap, weights = r.certificate
            self.assertEqual(tag, "Bell")
            self.assertEqual(sum(a*b for a, b in zip(weights, itertools.chain(*tables))), B*D+gap)
            k = len(tables)
            for w in range(1 << k):
                self.assertLessEqual(sum(weights[4*i+2*((w >> i)&1)+((w >> ((i+1)%k))&1)]
                                         for i in range(k)), B)
            primal = self.l.check_sheaf_gluing([[1]*4]*k)
            self.assertTrue(primal.feasible)
            self.assertEqual(sum(primal.joint), 4)
        self.assertEqual(self.l.check_sheaf_gluing([[2,0,0,0],*ANTI[:2]]).certificate[0], "marginal")

    def test_cohort_and_instruments(self):
        c = self.l.check_cohort_and_instrument([1, 2, 1])
        self.assertTrue(c.finite and c.infinite)
        self.assertEqual((c.predictive.lower, c.predictive.upper), (0, 1))
        self.assertEqual(c.infinite_predictive.lower, Fraction(1, 2))
        self.assertEqual(c.sequence, "AB")
        self.assertNotEqual(*c.likelihoods)
        eq = loom_v1.mealy([0, 1])
        self.assertIsNone(self.l.check_cohort_and_instrument([1, 0], left=eq, right=eq).sequence)
        self.assertFalse(self.l.check_cohort_and_instrument([0, 1, 0]).finite)
        with self.assertRaises(ValueError):
            self.l.check_cohort_and_instrument([1, 0], left=(4, 1, [1]), right=eq)

    def test_spillover_design_effects_and_graph(self):
        n = self.l.check_network_spillover(3, 1, [(17, 1)], panels=[0, 2, 4, 0])
        self.assertFalse(n.sutva)
        self.assertEqual(n.direct.lower, 1)
        self.assertEqual(n.indirect.upper, Fraction(-1, 2))
        self.assertEqual(n.directed_edges, ((0, 1), (1, 2)))
        self.assertEqual(n.schedule, (0, 1))
        f = self.l.check_network_spillover(2, 0, [(4, 1)], truth_table=136, design=[1,1,0]+[0]*10)
        self.assertEqual(f.directed_edges, ((0, 1),))
        self.assertIsNone(f.schedule)
        self.assertEqual((f.direct.lower, f.direct.upper), (-1, 1))

    def test_timing_clocked_and_jitter(self):
        a, b = [(1, 1), (2, 3)], [(2, 3), (1, 1)]
        t = self.l.check_timing_and_clamp(a, b, [0, 0, 2, 0], T=3, changed=1,
                                          clock=(2, 8, 1, 0, 0, 1))
        self.assertEqual(t.separator, (0, 0, 1))
        self.assertEqual(t.clocked, (1, 3, 3, 0, 3))
        self.assertEqual((t.passive.upper, t.active), (1, Fraction(1, 2)))
        self.assertEqual(self.l.check_timing_and_clamp(a, a, [1,0,0,0]).overlap, (1,2))

    def test_reactive_and_strict_minimax(self):
        for leak, n in zip((0, (1,4), (1,2), (3,4), (9,10), 1), (7,10,17,35,90,None)):
            b = self.l.check_reactive_and_strategic(1, 2, k=2, leakage=leak)
            self.assertEqual((b.bypass,b.connect,b.locked,b.override), (1,2,1,1))
            self.assertTrue(b.node_only_impossible)
            self.assertEqual(b.minimum_trials, n)
        self.assertEqual(self.l.check_reactive_and_strategic(0,0,epsilon=(1,2)).minimum_trials, 2)
        z = self.l.check_reactive_and_strategic(0,0,leakage=(3,37),epsilon=(1,10001),trials=23)
        self.assertEqual(z.miss, Fraction(20,37)**23)
        self.assertIsNone(self.l.check_reactive_and_strategic(1,1,epsilon=0).minimum_trials)

    def test_lazy_transport_and_obstruction(self):
        bags = [(-1,[0,1],[1,2,1,0]), (0,[1,2],[2,1,1,0])]
        law = self.l.glue_junction_tree(3, bags).extension
        self.assertEqual(law.mass, 4)
        for _, variables, hist in bags:
            counts = Counter(sum(law.row(j)[v] << k for k,v in enumerate(variables)) for j in range(4))
            self.assertEqual([counts[i] for i in range(4)], hist)
        self.assertEqual(law.conditional({2:1}, {1:0}), Fraction(1,3))
        with self.assertRaises(ZeroDivisionError):
            law.conditional({}, {0:1,1:1})
        bad = self.l.glue_junction_tree(3, [bags[0], (0,[1,2],[1,1,1,1])])
        self.assertEqual(bad.certificate, ("separator",1,0,0,2,3,-1))
        with self.assertRaisesRegex(ValueError, "-4"):
            self.l.glue_junction_tree(4, [BAGS[0], (0,[2,3],[1]*4), (1,[0,3],[1]*4)])

    def test_holonomy_rank_cost_coupling_conflict(self):
        patches = [[0,1,2], [1,2,3]]
        h = self.l.solve_cycle_holonomy(4, RING, patches, [], 1)
        self.assertEqual((h.rank, h.worlds, h.w0, h.w1), (0,2,0,1))
        for view, mapping in zip(patches, h.relabelings):
            pairs = dict(mapping)
            for i in view:
                u,v,_ = RING[i]
                self.assertEqual(pairs[u]^pairs[v], int(i in h.basis.chords))
        determined = self.l.solve_cycle_holonomy(4,RING,[list(range(4))],[],1)
        self.assertEqual((determined.w0, determined.w1), (1,1))
        m = self.l.solve_cycle_holonomy(1, [(0,0,0)]*2, [], [(1,0,9),(3,1,1),(2,1,2)], 1)
        self.assertEqual((m.rank, m.cost, sorted(m.selection)), (2,3,[1,2]))
        conflict = self.l.solve_cycle_holonomy(4,RING,[],[(1,0,1),(1,1,2)],1)
        self.assertFalse(conflict.feasible)
        self.assertEqual(conflict.certificate[0], "probe_conflict")

    def test_native_dimensions(self):
        self.assertEqual(self.l.cycle_basis(1000000, []).components, 1000000)
        self.assertTrue(self.l.glue_junction_tree(65536, [(i-1,(i,),(1,0)) for i in range(65536)]).feasible)
        self.assertEqual(self.l.solve_cycle_holonomy(1, [(0,0,0)]*8192, [], [(1<<8191,1,2)], 1<<8191).w0,
                         1<<8191)
        for invalid in (True, 1.25, 1 << 64, -1):
            with self.assertRaises(ValueError):
                self.l.cycle_basis(1, [(0,0,invalid)])
        with self.assertRaises(ValueError):
            self.l.solve_cycle_holonomy(4,RING,[[0,0]],[],1)
        with self.assertRaises(ValueError):
            self.l.glue_junction_tree(1,[(-1,[0],[0,10**9+1])])

    def test_adapter_treewidth_and_telemetry(self):
        edges = [(0,1),(1,2),(2,0),(3,4),(3,4),(4,4)]
        tree = build_min_degree_junction_tree(6, edges)
        self.assertEqual((tree.treewidth, tree.cycle_rank, tree.components), (2,3,3))
        self.assertTrue(tree.rip)
        self.assertEqual(tree, build_min_degree_junction_tree(6, reversed(edges)))
        self.assertTrue(self.l.glue_junction_tree(6,tree.bags).feasible)
        wide = build_min_degree_junction_tree(6, itertools.combinations(range(6),2))
        self.assertEqual(wide.status, "HIGH_TREEWIDTH_EXCEEDED(width > 4)")
        self.assertFalse(wide.bags)
        self.assertEqual(discretize_integer_patches([{"x":2,"y":-2}, {"x":1,"y":4}],
                         {"x":2,"y":0}, [("x","y")]), ((0,1,1,0),))
        with self.assertRaises(ValueError):
            discretize_integer_patches([[1.5]],[1],[[0]])

    def test_network_adapter_distinguishes_fresh_draws(self):
        blind = audit_signed_network(4,RING,BAGS,[],fresh_patches=[[0,1],[2,3]],loom=self.l)
        self.assertEqual(blind.status, INTERVAL)
        self.assertEqual(audit_signed_network(4,RING,BAGS,[],loom=self.l).status, BLOCK)
        self.assertTrue(canonical(blind.payload()))
        self.assertEqual(audit_signed_network(4,RING,BAGS,[(1,1,2)],fresh_patches=[],loom=self.l).status, BLOCK)

    def test_epistemic_firewall_and_signed_excision(self):
        memory = TwoWorldHybridMemory(3)
        self.assertTrue(memory.enroll_fact("existing","original"))
        g = LoomGuardedMemory(memory, self.l, bytes(range(32)))
        keep = g.admit_claim("good", "ok", "policy", "route A", GOOD)
        old = g.memory_root
        g.admit_claim("supersede", "bad", "policy", "route B", GOOD)
        i = g.admit_claim("maybe", "bad", "chance", "never store this", dict(kind="cohort",counts=[1,2,1]))
        self.assertEqual(i.status, INTERVAL)
        raw = g.store.serve("chance").payload
        self.assertNotIn(b"never store this", raw)
        self.assertEqual(json.loads(raw)["epistemic_status"], "INTERVAL")
        self.assertTrue(json.loads(raw)["next_experiment"])
        before = g.memory_root, g.store.publication_generation, g.cell.audit_head(), memory.cstar.revision
        b = g.admit_claim("block","bad","contradiction","yes",BAD)
        self.assertEqual((keep.status,b.status), (POINT,BLOCK))
        self.assertTrue(all(r.verify(g.public_key) for r in (keep,i,b)))
        self.assertEqual(before, (g.memory_root,g.store.publication_generation,g.cell.audit_head(),memory.cstar.revision))
        self.assertIn("bad", g.tainted_sources)
        proof = g.excise_tainted_source("bad")
        self.assertEqual(g.memory_root, old)
        self.assertEqual((proof["removed"],proof["del_sha"],proof["hot_cold_gap"]),(2,0,0))
        self.assertEqual(memory.active_ids, {"good","existing"})
        self.assertTrue(verify_deletion_bundle(json.loads(json.dumps(proof)),g.public_key,expected_after=old))
        self.assertFalse(verify_deletion_bundle(proof,bytes(32)))
        corrupt = copy.deepcopy(proof)
        corrupt["steps"][0]["wire"] = "00"
        self.assertFalse(verify_deletion_bundle(corrupt,g.public_key))
        with self.assertRaises(ValueError):
            g.admit_claim("maybe", "new", "chance", "retry", GOOD)
        with self.assertRaises(ValueError):
            g.admit_claim("again", "bad", "policy", "retry", GOOD)

    def test_evidence_routing(self):
        g = LoomGuardedMemory(loom=self.l)
        cases = [(INTERVAL,dict(kind="spillover", m=3, menu=0, rows=[(5,1)])),
                 (POINT,dict(kind="timing",left=[(1,1),(2,2)],right=[(2,2),(1,1)],
                             histogram=[0,0,1,0], changed=1)),
                 (BLOCK,dict(kind="reactive",normal=0,touched=1)),
                 (BLOCK,dict(kind="strategic",normal=1,touched=1,leakage=1,trials=500)),
                 (BLOCK,dict(kind="cycle",n_nodes=4, edges=RING, patches=[[0,1,2,3]], probes=[],
                             target=1, expected=0))]
        for j,(status,evidence) in enumerate(cases):
            self.assertEqual(g.admit_claim(str(j),str(j),"observed","claim",evidence).status,status)

    @unittest.skipUnless(
        (ROOT / "benchmarks" / "loom_v1_integration" / "run_federal_loom_demos.py").is_file(),
        "Repo-only benchmark test (benchmarks/ excluded from sdist)",
    )
    def test_federal_demos(self):
        script = ROOT.joinpath("benchmarks","loom_v1_integration","run_federal_loom_demos.py")
        spec = importlib.util.spec_from_file_location("loom_demo_test",script)
        demos = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(demos)
        grid = demos.grid_demo(self.l, bytes(32), pairs=1, repeats=2)
        self.assertEqual(grid["local_correct"]*2,grid["local_total"])
        self.assertEqual(grid["kept"],grid["policies"])
        self.assertGreaterEqual(grid["topologies"][-1]["cycles"],2500)
        audit = demos.eval_demo(self.l,bytes(32))
        self.assertEqual(audit["node_correct"]*2,audit["node_total"])
        self.assertEqual(audit["predictable_correct"]*2,audit["predictable_total"])
        self.assertEqual([r["n"] for r in audit["budgets"]], [7,10,17,35,90,None])


if __name__ == "__main__":
    unittest.main()
