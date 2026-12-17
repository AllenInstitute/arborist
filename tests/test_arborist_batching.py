"""Batched Arborist.encode matches encoding each tree on its own."""

import unittest

import numpy as np
import torch

from arborist.data.datasets import build_tree_sample, collate_curves
from arborist.models.arborist import Arborist, ArboristEncoder
from arborist.models.graph_transformer import (
    MultiheadSelfAttention,
    mask_keys,
    pack_subtrees,
)


def random_tree_sample(n_curves, rng, n_root=2, max_curve_len=30):
    """Generates a random TreeSample with variable-length curves."""
    topo = [
        (0 if k < n_root else int(rng.integers(1, k + 1)), k + 1)
        for k in range(n_curves)
    ]
    curves = []
    for _ in range(n_curves):
        steps = rng.normal(
            size=(int(rng.integers(2, max_curve_len)), 3)
        ).astype(np.float32)
        steps[0] = 0
        curves.append(steps)
    return build_tree_sample(curves, topo)


class ArboristBatchingTest(unittest.TestCase):
    """Tests for batched encoding, curve bucketing, SDPA, and root readout."""

    def setUp(self):
        """Builds a batch spanning short and long curves across three trees."""
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        self.trees = [
            random_tree_sample(1, rng, n_root=1, max_curve_len=10),
            random_tree_sample(7, rng, n_root=3, max_curve_len=95),
            random_tree_sample(25, rng, n_root=4, max_curve_len=50),
        ]

    def test_batch_matches_single_trees(self):
        """Batched encode matches single-tree encode across curve buckets."""
        for pooling in ("flat", "subtree"):
            model = Arborist(
                graph_pooling=pooling, graph_n_local_layers=2
            ).eval()
            with torch.no_grad():
                z_tree, z_curves, padding = model.encode(self.trees)
                for b, tree in enumerate(self.trees):
                    n = len(tree.curves)
                    zt, zc, _ = model.encode([tree])
                    torch.testing.assert_close(
                        z_tree[b], zt[0], atol=1e-5, rtol=1e-5
                    )
                    torch.testing.assert_close(
                        z_curves[b, :n], zc[0, :n], atol=1e-5, rtol=1e-5
                    )
                    self.assertFalse(padding[b, :n].any())
                    self.assertTrue(padding[b, n:].all())

    def test_mixed_empty_and_nonempty_batch(self):
        """An empty tree mixed with non-empty trees matches single encode."""
        empty = build_tree_sample([], [])
        batch = [empty, self.trees[1]]
        for pooling in ("flat", "subtree"):
            model = Arborist(
                graph_pooling=pooling, graph_n_local_layers=2
            ).eval()
            with torch.no_grad():
                z_tree, z_curves, padding = model.encode(batch)
                zt, zc, _ = model.encode([self.trees[1]])
            n = len(self.trees[1].curves)
            torch.testing.assert_close(z_tree[1], zt[0], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(
                z_curves[1, :n], zc[0, :n], atol=1e-5, rtol=1e-5
            )
            self.assertTrue(padding[0].all())
            self.assertFalse(padding[1, :n].any())

    def test_encoder_shape_and_gradients(self):
        """ArboristEncoder omits broadcast; all params get nonzero grad."""
        for pooling in ("flat", "subtree"):
            encoder = ArboristEncoder(graph_pooling=pooling)
            if pooling == "subtree":
                self.assertIsNone(encoder.arborist.graph_transformer.broadcast)
            z = encoder(self.trees)
            self.assertEqual(z.shape, (len(self.trees), encoder.embed_dim))
            z.sum().backward()
            self.assertTrue(
                all(p.grad is not None for p in encoder.parameters())
            )
            self.assertTrue(
                all(
                    p.grad.abs().sum().item() > 0
                    for p in encoder.parameters()
                )
            )

    def test_return_curves_false_matches_full(self):
        """Skipping curve broadcast yields identical root embeddings."""
        model = Arborist(
            graph_pooling="subtree", graph_n_local_layers=2
        ).eval()
        with torch.no_grad():
            z_full, _, _ = model.encode(self.trees, return_curves=True)
            z_root, z_none, _ = model.encode(self.trees, return_curves=False)
        self.assertIsNone(z_none)
        torch.testing.assert_close(z_root, z_full, atol=1e-5, rtol=1e-5)

        root_only = Arborist(graph_pooling="subtree", return_curves=False)
        with self.assertRaises(ValueError):
            root_only.encode(self.trees, return_curves=True)

    def test_subtree_avoids_dense_lca_and_collate_pad_multiple(self):
        """Subtree path packs compact local_lca; collate_curves pads once."""
        pos = Arborist._pad_positions(
            self.trees, 26, torch.device("cpu"), include_lca=False
        )
        self.assertNotIn("lca", pos)
        packed = pack_subtrees(self.trees, 26, torch.device("cpu"))
        self.assertEqual(packed["local_lca"].dtype, torch.int16)

        padded, mask = collate_curves(
            [np.zeros((3, 3)), np.zeros((11, 3))], min_len=5, pad_multiple=5
        )
        self.assertEqual(tuple(padded.shape), (2, 15, 3))
        self.assertFalse(mask[0, :3].any())
        self.assertTrue(mask[0, 3:].all())
        self.assertFalse(mask[1, :11].any())
        self.assertTrue(mask[1, 11:].all())

    def test_sdpa_attention_matches_reference(self):
        """MultiheadSelfAttention matches explicit dense softmax attention."""
        torch.manual_seed(0)
        attn = MultiheadSelfAttention(
            latent_dim=16, n_heads=4, dropout=0.0
        ).eval()
        x = torch.randn(2, 5, 16)
        bias = torch.randn(2, 4, 5, 5)
        padding = torch.tensor([
            [False, False, False, True, True],
            [False, False, True, True, True],
        ])
        masked_bias = mask_keys(bias, padding)
        with torch.no_grad():
            actual = attn(x, masked_bias)
            qkv = attn.qkv(x).view(2, 5, 3, 4, 4).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            scores = (q @ k.transpose(-2, -1)) / (4 ** 0.5) + masked_bias
            weights = torch.softmax(scores, dim=-1)
            expected = attn.out_proj(
                (weights @ v).transpose(1, 2).reshape(2, 5, 16)
            )
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_empty_trees(self):
        """All-empty batches return zero embeddings."""
        empty = build_tree_sample([], [])
        z = ArboristEncoder()([empty, empty])
        self.assertEqual(z.shape, (2, 64))
        self.assertTrue(torch.all(z == 0))


class TestLowestCommonAncestors(unittest.TestCase):
    """Tests for _lowest_common_ancestors against parent-walk reference."""

    def test_lca_matches_parent_walk(self):
        """Matches parent-walk LCA on random trees with permuted node IDs."""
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
        self.assertEqual(lca.dtype, np.int16)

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


if __name__ == "__main__":
    unittest.main()
