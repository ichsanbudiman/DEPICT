from __future__ import annotations

import json
import os
import tempfile
import unittest

import numpy as np
import torch

from features import (
    EDGE_TYPES,
    FACTORY_DROP_RELS,
    NUM_EDGE_TYPES,
    drop_relation_edges,
    undirected_root_component,
)
from model import zero_selected_edge_rows
from train import class_weight_vector


class DropUsesCreatesTests(unittest.TestCase):
    def test_product_leaves_and_call_stays(self):
        edges = [
            ("C:A", "M:A.make", ["has_method"]),
            ("M:A.make", "C:Product", ["uses", "creates"]),
            ("M:A.make", "C:Worker", ["calls"]),
        ]
        kept = drop_relation_edges(edges, FACTORY_DROP_RELS)
        names = {tuple(rels) for _, _, rels in kept}
        self.assertIn(("has_method",), names)
        self.assertIn(("calls",), names)
        self.assertNotIn(("uses", "creates"), names)
        nodes = ["C:A", "M:A.make", "C:Product", "C:Worker"]
        component = undirected_root_component(nodes, kept, "C:A")
        self.assertEqual(component, {"C:A", "M:A.make", "C:Worker"})

    def test_other_name_on_the_same_pair_stays(self):
        edges = [("M:A.make", "C:Product", ["uses", "creates", "calls"])]
        kept = drop_relation_edges(edges, FACTORY_DROP_RELS)
        self.assertEqual(kept, [("M:A.make", "C:Product", ["calls"])])


class ZeroCreatesTests(unittest.TestCase):
    def test_only_creates_rows_become_zero(self):
        edge_type = torch.tensor([7, 11, 10, 26, 29, 3])
        edge_attr = torch.arange(18, dtype=torch.float32).view(6, 3)
        ids = torch.tensor([
            EDGE_TYPES["creates"],
            EDGE_TYPES["creates"] + NUM_EDGE_TYPES,
        ])
        out = zero_selected_edge_rows(edge_attr, edge_type, ids)
        self.assertTrue(torch.equal(out[2], torch.zeros(3)))
        self.assertTrue(torch.equal(out[4], torch.zeros(3)))
        self.assertTrue(torch.equal(out[0], edge_attr[0]))
        self.assertTrue(torch.equal(out[3], edge_attr[3]))
        self.assertTrue(torch.equal(edge_type, torch.tensor([7, 11, 10, 26, 29, 3])))


class ClassWeightTests(unittest.TestCase):
    def test_present_classes_have_mean_one(self):
        y = np.array([0, 0, 2, 2, 2, 2])
        w = class_weight_vector(y, 3, True)
        self.assertEqual(float(w[1]), 0.0)
        self.assertAlmostEqual(float(w[w > 0].mean()), 1.0, places=5)
        self.assertGreater(w[0], w[2])

    def test_unweighted_is_all_ones(self):
        y = np.array([0, 0, 2])
        w = class_weight_vector(y, 3, False)
        self.assertTrue(np.allclose(w, np.ones(3)))


class LoadTests(unittest.TestCase):
    def test_inactive_gold_still_loads_and_factory_is_remapped(self):
        from dataset import GraphDataset

        with tempfile.TemporaryDirectory() as tmp:
            pruned = os.path.join(tmp, "Toy", "subgraph_pruned")
            os.makedirs(pruned)
            factory = {
                "root": "C:A",
                "label": "AbstractFactory",
                "nodes": [
                    {"id": "C:A", "kind": "type"},
                    {"id": "M:A.make", "kind": "method"},
                ],
                "edges": [{
                    "src_id": "C:A",
                    "dst_id": "M:A.make",
                    "relation_type": ["has_method"],
                }],
                "gold": {"active": False},
            }
            with open(os.path.join(pruned, "subgraph_A.json"), "w") as f:
                json.dump(factory, f)
            ds = GraphDataset(tmp, drop_uses_creates=False)
            self.assertEqual(len(ds), 1)
            self.assertEqual(ds.labels[0], "Factory")
            data = ds.get(0)
            self.assertEqual(tuple(data.x.shape), (2, 68))
            self.assertEqual(int(data.gold_root.reshape(-1)[0]), 0)


if __name__ == "__main__":
    unittest.main()
