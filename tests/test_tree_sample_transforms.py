"""Tests for SO(3) rotations and TreeSampleTransforms."""

import unittest
import numpy as np

from arborist.data.augmentation import TreeSampleTransforms
from arborist.data.datasets import build_tree_sample


class TestTreeSampleTransforms(unittest.TestCase):
    def test_rigid_transform_preserves_topology_and_norms(self):
        curves = [
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.5, 0.0]], dtype=np.float32),
            np.array([[2.0, 0.5, 0.0], [3.0, 1.5, 0.0], [4.0, 2.0, 1.0]], dtype=np.float32),
            np.array([[0.0, 0.0, 0.0], [0.0, -1.0, 0.5], [0.0, -2.0, 1.0]], dtype=np.float32),
        ]
        sample = build_tree_sample(curves, topo_edge_index=[(0, 1), (1, 2), (0, 3)])
        aug = TreeSampleTransforms(sigma=0.0, p=1.0)(sample)

        np.testing.assert_array_equal(aug.rel_hops, sample.rel_hops)
        np.testing.assert_array_equal(aug.rel_cable, sample.rel_cable)
        np.testing.assert_allclose(
            np.linalg.norm(aug.endpoints, axis=-1),
            np.linalg.norm(sample.endpoints, axis=-1),
            atol=1e-5,
        )
        for c_old, c_new in zip(sample.curves, aug.curves):
            np.testing.assert_allclose(
                np.linalg.norm(c_new, axis=-1),
                np.linalg.norm(c_old, axis=-1),
                atol=1e-5,
            )


if __name__ == "__main__":
    unittest.main()
