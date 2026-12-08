"""Batched Arborist.encode matches encoding each tree on its own."""

import unittest

import numpy as np
import torch

from arborist.data.datasets import build_tree_sample
from arborist.models.arborist import Arborist, ArboristEncoder


def random_tree_sample(n_curves, rng, n_root=2):
    topo = [(0 if k < n_root else int(rng.integers(1, k + 1)), k + 1) for k in range(n_curves)]
    curves = []
    for _ in range(n_curves):
        steps = rng.normal(size=(int(rng.integers(2, 30)), 3)).astype(np.float32)
        steps[0] = 0
        curves.append(steps)
    return build_tree_sample(curves, topo)


class ArboristBatchingTest(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        self.trees = [random_tree_sample(n, rng, n_root=r) for n, r in ((1, 1), (7, 3), (25, 4))]

    def test_batch_matches_single_trees(self):
        for pooling in ("flat", "subtree"):
            model = Arborist(graph_pooling=pooling, graph_n_local_layers=2).eval()
            with torch.no_grad():
                z_tree, z_curves, padding = model.encode(self.trees)
                for b, tree in enumerate(self.trees):
                    n = len(tree.curves)
                    zt, zc, _ = model.encode([tree])
                    torch.testing.assert_close(z_tree[b], zt[0], atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(z_curves[b, :n], zc[0, :n], atol=1e-5, rtol=1e-5)
                    self.assertFalse(padding[b, :n].any())
                    self.assertTrue(padding[b, n:].all())

    def test_encoder_shape_and_gradients(self):
        encoder = ArboristEncoder(graph_pooling="subtree")
        z = encoder(self.trees)
        self.assertEqual(z.shape, (len(self.trees), encoder.embed_dim))
        z.sum().backward()
        self.assertTrue(all(p.grad is not None for p in encoder.parameters()))

    def test_empty_trees(self):
        empty = build_tree_sample([], [])
        z = ArboristEncoder()([empty, empty])
        self.assertEqual(z.shape, (2, 64))
        self.assertTrue(torch.all(z == 0))


if __name__ == "__main__":
    unittest.main()


class TestLowestCommonAncestors(unittest.TestCase):
    def test_lca_matches_parent_walk(self):
        from arborist.data.datasets import _lowest_common_ancestors

        rng = np.random.default_rng(7)
        n = 40
        perm = rng.permutation(np.arange(1, n))
        seen = [0]
        topo = []
        parent_of = {0: -1}
        for d in perm:
            p = int(rng.choice(seen))
            topo.append((p, int(d)))
            parent_of[int(d)] = p
            seen.append(int(d))
        lca = _lowest_common_ancestors(np.asarray(topo, dtype=np.int64), n)

        def ref_lca(u, v):
            anc = set()
            while u != -1:
                anc.add(u)
                u = parent_of[u]
            while v not in anc:
                v = parent_of[v]
            return v

        for i in range(n):
            for j in range(n):
                self.assertEqual(int(lca[i, j]), ref_lca(i, j))
