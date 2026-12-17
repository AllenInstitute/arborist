"""Tests for SkeletonGraph lazy initialization and rooted_subgraph."""

import unittest

import numpy as np

from arborist.skeleton_graph import SkeletonGraph


class SkeletonGraphRootedSubgraphTest(unittest.TestCase):
    """Tests lazy KDTree/loader and single-component subgraph extraction."""

    def _two_component_graph(self):
        """Builds a 2-component graph with 3 nodes per component."""
        graph = SkeletonGraph(anisotropy=(1.0, 1.0, 1.0))
        for _ in range(6):
            graph.add_node(None)
        graph.add_edge(0, 1, None)
        graph.add_edge(1, 2, None)
        graph.add_edge(3, 4, None)
        graph.add_edge(4, 5, None)
        graph.node_xyz = np.array(
            [
                [0.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [100.0, 0.0, 0.0],
                [105.0, 0.0, 0.0],
                [110.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        graph.node_feats = {
            "radius": np.ones(6, dtype=np.float16),
            "type": np.full(6, 2, dtype=np.int8),
        }
        graph.node_component_id = np.array([0, 0, 0, 1, 1, 1], dtype=int)
        graph.component_id_to_swc_id = {0: "frag_0", 1: "frag_1"}
        return graph

    def test_rooted_subgraph_is_lazy_and_copies_one_component(self):
        """rooted_subgraph skips eager KDTree/loader and full SWC dict copy."""
        graph = self._two_component_graph()
        self.assertIsNone(graph._graph_loader)

        sub = graph.rooted_subgraph(0, 8.0)
        self.assertEqual(sub.num_nodes(), 2)
        self.assertIsNone(sub._kdtree)
        self.assertIsNone(sub._graph_loader)
        self.assertEqual(sub.component_id_to_swc_id, {0: "frag_0"})
        self.assertEqual(sub.node_swc_id(0), "frag_0.0")

        # Accessing kdtree builds it lazily on demand
        self.assertIsNotNone(sub.kdtree)
        self.assertEqual(sub.closest_node(sub.node_xyz[0]), 0)


if __name__ == "__main__":
    unittest.main()
