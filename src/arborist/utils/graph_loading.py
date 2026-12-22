"""
Created on Wed June 5 16:00:00 2023

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Loads SWC files and builds the irreducible graph representations used by
SkeletonGraph.

"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

import networkx as nx
import numpy as np

from arborist.utils import geometry
from arborist.utils import swc_loading as swc_util


class GraphLoader:
    """
    Reads SWC files in parallel and extracts irreducible graph components
    ready to be loaded into a SkeletonGraph.
    """

    def __init__(
        self,
        anisotropy=(1.0, 1.0, 1.0),
        min_cable_length=40.0,
        node_spacing=1,
        prefetch=128,
        prune_depth=24.0,
        verbose=False,
    ):
        self.min_cable_length = min_cable_length
        self.node_spacing = node_spacing
        self.prefetch = prefetch
        self.prune_depth = prune_depth
        self.swc_reader = swc_util.Reader(
            anisotropy, min_cable_length=min_cable_length, verbose=verbose
        )
        self.verbose = verbose

    def __call__(self, swc_pointer):
        """
        Processes SWC files in parallel and returns a deque of irreducible
        component dicts.

        Parameters
        ----------
        swc_pointer : str
            Path to SWC files (local directory, ZIP, or cloud prefix).

        Returns
        -------
        deque[dict]
            Each dict has keys ``"swc_id"``, ``"nodes"``, ``"edges"``,
            ``"is_soma"``.
        """
        swc_dicts = self.swc_reader(swc_pointer)

        # One task per SWC spends more on pickling and IPC than on the work
        # itself (~1 ms per SWC), so SWCs are dispatched in chunks.
        irreducibles = deque()
        with ProcessPoolExecutor() as executor:
            chunksize = max(
                1, min(256, len(swc_dicts) // (8 * executor._max_workers))
            )
            results = executor.map(self.load, swc_dicts, chunksize=chunksize)
            if self.verbose:
                results = tqdm(
                    results, total=len(swc_dicts), desc="Load Graphs"
                )
            for result in results:
                if result:
                    irreducibles.append(result)
        return irreducibles

    def load(self, swc_dict):
        """
        Extracts irreducible components from a single SWC dictionary.

        Parameters
        ----------
        swc_dict : dict
            Parsed contents of one SWC file.

        Returns
        -------
        dict or None
        """
        graph = swc_util.to_graph(swc_dict)
        prune_branches(graph, self.prune_depth)
        irreducibles = self.get_irreducibles(graph)
        if irreducibles:
            irreducibles["is_soma"] = len(swc_dict["soma_nodes"]) > 0
            irreducibles["swc_id"] = swc_dict["swc_name"]
            return irreducibles
        return None

    def get_irreducibles(self, graph):
        """
        Identifies and returns the irreducible structure of a connected graph.

        Parameters
        ----------
        graph : networkx.Graph
            Dense per-SWC graph as returned by ``swc_util.to_graph``.

        Returns
        -------
        dict or None
        """
        leaf = find_leaf(graph)
        if leaf is None:
            return None
        irr_nodes = {leaf}
        irr_edges = dict()

        radius = graph.graph["radius"]
        node_type = graph.graph["type"]
        xyz = graph.graph["xyz"]

        root, cable_length = None, 0
        for i, j in nx.dfs_edges(graph, source=leaf):
            if root is None:
                root, edge_length = i, 0
                attrs = {
                    "radius": [radius[i]],
                    "type": [node_type[i]],
                    "xyz": [xyz[i]],
                }

            edge_length += np.linalg.norm(xyz[i] - xyz[j])
            attrs["radius"].append(radius[j])
            attrs["type"].append(node_type[j])
            attrs["xyz"].append(xyz[j])

            # Keep soma annotations as explicit nodes, even inside a chain.
            if graph.degree[j] != 2 or node_type[j] == 1:
                cable_length += edge_length
                irr_nodes.add(j)
                attrs = _to_numpy(attrs)
                n_pts = int(edge_length / self.node_spacing)
                self._resample_edge(graph, attrs, (root, j), n_pts)
                irr_edges[(root, j)] = attrs
                root = None

        # Reject curvy line fragments where endpoints are too close
        if len(irr_nodes) == 2:
            t0, t1 = irr_nodes
            endpoint_dist = np.linalg.norm(xyz[t0] - xyz[t1])
            if cable_length == 0 or endpoint_dist / cable_length < 0.5:
                return None

        if cable_length >= self.min_cable_length:
            return {
                "nodes": _set_node_attrs(graph, irr_nodes),
                "edges": _set_edge_attrs(graph, irr_edges),
            }
        return None

    def _resample_edge(self, graph, attrs, edge, n_pts):
        """Resample a neurite while keeping annotated soma endpoints fixed."""
        # Do not insert artificial markers between adjacent soma samples.
        labels = attrs["type"]
        if len(labels) == 2 and labels[0] == labels[1] == 1:
            return

        attrs["xyz"] = geometry.resample_curve_3d(attrs["xyz"], n_pts=n_pts)
        attrs["radius"] = geometry.resample_curve_1d(attrs["radius"], n_pts)
        attrs["type"] = _resample_labels(attrs["type"], len(attrs["xyz"]))

        # Smoothing must not move a soma away from its annotated position.
        for node, k in zip(edge, (0, -1)):
            if labels[k] != 1:
                graph.graph["xyz"][node] = attrs["xyz"][k]


# --- Helpers ---


def count_nodes(irr_list):
    """Counts the total number of dense nodes across all irreducible dicts."""
    n = 0
    for irr in irr_list:
        n += len(irr["nodes"])
        for attrs in irr["edges"].values():
            n += len(attrs["xyz"]) - 2
    return n


def find_leaf(graph):
    """Returns a leaf node (degree == 1) from the graph, or None."""
    for i in graph.nodes:
        if graph.degree[i] == 1:
            return i
    return None


def prune_branches(graph, depth):
    """
    Removes short terminal branches unless they contain a soma.
    """
    xyz = graph.graph["xyz"]
    changed = True
    while changed:
        changed = False
        for leaf in [i for i in graph.nodes if graph.degree[i] == 1]:
            branch, length = [leaf], 0
            for i, j in nx.dfs_edges(graph, source=leaf):
                length += np.linalg.norm(xyz[i] - xyz[j])
                if length > depth or graph.graph["type"][i] == 1:
                    break
                if graph.degree(j) == 2:
                    branch.append(j)
                elif graph.degree(j) > 2:
                    graph.remove_nodes_from(branch)
                    changed = True
                    break


def _resample_labels(labels, n_pts):
    """
    Resamples a categorical label array to "n_pts" entries.

    Compartment codes are categorical, so they are resampled by nearest
    neighbor rather than spline-interpolated like radius and xyz, which would
    invent codes that never appeared in the SWC file.
    """
    idxs = np.rint(np.linspace(0, len(labels) - 1, n_pts)).astype(int)

    # Only endpoints can be somas. Interior samples belong to the neurite.
    if labels[0] == 1:
        idxs[1:-1] = np.maximum(idxs[1:-1], 1)
    if labels[-1] == 1:
        idxs[1:-1] = np.minimum(idxs[1:-1], len(labels) - 2)
    return labels[idxs]


def _set_node_attrs(graph, nodes):
    xyz, radius = graph.graph["xyz"], graph.graph["radius"]
    node_type = graph.graph["type"]
    return {
        i: {"radius": radius[i], "type": node_type[i], "xyz": xyz[i]}
        for i in nodes
    }


def _set_edge_attrs(graph, attrs):
    for e in attrs:
        i, j = e
        attrs[e]["xyz"][0] = graph.graph["xyz"][i]
        attrs[e]["xyz"][-1] = graph.graph["xyz"][j]
    return attrs


def _to_numpy(attrs):
    attrs["xyz"] = np.array(attrs["xyz"], dtype=np.float32)
    attrs["radius"] = np.array(attrs["radius"], dtype=np.float16)
    attrs["type"] = np.array(attrs["type"], dtype=np.int8)
    return attrs
