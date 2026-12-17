"""
Created on Wed July 2 14:00:00 2025

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Implementation of a custom subclass of rustworkx.PyGraph called "SkeletonGraph"
that represents a tree-structured graph with 3D spatial geometry.

"""

from collections import deque
from concurrent.futures import as_completed, ThreadPoolExecutor
from scipy.spatial import KDTree
from tqdm import tqdm

import math
import numpy as np
import os
import rustworkx as rx
import zipfile as zf

from arborist.utils.graph_loading import GraphLoader, count_nodes


class SkeletonGraph(rx.PyGraph):
    """
    A custom subclass of rustworkx.PyGraph tailored for graphs constructed
    from SWC files, where each connected component represents a single SWC
    file.

    Attributes
    ----------
    node_feats : Dict[str, numpy.ndarray]
        Node-level features, each an array of length ``num_nodes()`` indexed
        by node ID. Populated by ``load`` with:
            - "radius": node radius in microns.
            - "type": SWC compartment code (e.g. 1 for soma, 2 for axon,
              3 for basal dendrite, 4 for apical dendrite).
    node_xyz : numpy.ndarray
        Node coordinates, of shape (num_nodes, 3).
    node_component_id : numpy.ndarray
        Connected component ID of each node.
    """

    def __new__(cls, *args, **kwargs):
        # multigraph=False makes repeated add_edge(u, v) idempotent, matching
        # the networkx.Graph semantics this class was originally written for.
        return super().__new__(cls, multigraph=False)

    def __getstate__(self):
        # PyGraph's Rust-level state excludes the Python instance dict, so
        # deepcopy/pickle would silently drop attributes like node_xyz.
        return (super().__getstate__(), self.__dict__)

    def __setstate__(self, state):
        graph_state, attr_dict = state
        super().__setstate__(graph_state)
        self.__dict__.update(attr_dict)

    def __init__(
        self,
        anisotropy=(1.0, 1.0, 1.0),
        node_spacing=1,
        verbose=False,
    ):
        """
        Instantiates a SkeletonGraph object.

        Parameters
        ----------
        anisotropy : Tuple[float], optional
            Image to physical coordinates scaling factors. Default is
            (1.0, 1.0, 1.0).
        node_spacing : float, optional
            Distance (in microns) between neighboring nodes. Default is 1μm.
        verbose : bool, optional
            Indication of whether to display progress bars. Default is False.
        """
        super().__init__()
        self.anisotropy = np.array(anisotropy)
        self.component_id_to_swc_id = dict()
        self._kdtree = None
        self.node_feats = dict()
        self.node_spacing = node_spacing
        self.verbose = verbose
        self._graph_loader = None
        self._loader_kwargs = dict(
            anisotropy=tuple(anisotropy),
            node_spacing=node_spacing,
            verbose=verbose,
        )

    @property
    def kdtree(self):
        """KD-Tree over ``node_xyz``, built lazily on first access."""
        if (
            self._kdtree is None
            and hasattr(self, "node_xyz")
            and len(self.node_xyz) > 0
        ):
            self._kdtree = KDTree(self.node_xyz)
        return self._kdtree

    @kdtree.setter
    def kdtree(self, value):
        """Sets the cached KD-Tree."""
        self._kdtree = value

    @property
    def graph_loader(self):
        """SWC graph loader, constructed lazily on first access."""
        if self._graph_loader is None:
            self._graph_loader = GraphLoader(**self._loader_kwargs)
        return self._graph_loader

    @graph_loader.setter
    def graph_loader(self, value):
        """Sets the SWC graph loader."""
        self._graph_loader = value

    def _empty_like(self):
        """Creates a lightweight empty graph of the same class."""
        subgraph = self.__class__.__new__(self.__class__)
        subgraph.anisotropy = self.anisotropy
        subgraph.component_id_to_swc_id = {}
        subgraph._kdtree = None
        subgraph.node_feats = {}
        subgraph.node_spacing = self.node_spacing
        subgraph.verbose = self.verbose
        subgraph._graph_loader = None
        subgraph._loader_kwargs = dict(self._loader_kwargs)
        return subgraph

    # --- Load ---
    def load(self, swc_pointer):
        """
        Loads SWC files into the graph.

        Parameters
        ----------
        swc_pointer : str
            Path to SWC files (local directory, ZIP, or cloud prefix).
        """
        irreducibles = self.graph_loader(swc_pointer)

        # Create node-level attribute arrays
        num_nodes = count_nodes(irreducibles)
        self.node_component_id = np.zeros((num_nodes,), dtype=int)
        self.node_xyz = np.zeros((num_nodes, 3), dtype=np.float32)
        self.node_feats = {
            "radius": np.zeros((num_nodes,), dtype=np.float16),
            "type": np.zeros((num_nodes,), dtype=np.int8),
        }

        # Add connected components to graph
        component_id = 0
        while irreducibles:
            self.add_connected_component(irreducibles.pop(), component_id)
            component_id += 1

        self.check_swc_ids()
        self.set_kdtree()

    # --- Build Graph ---
    def add_connected_component(self, irreducibles, component_id):
        """
        Adds a new connected component to the graph.

        Parameters
        ----------
        irreducibles : dict
            Dictionary with the following required fields:
                - "swc_id": SWC ID of the component.
                - "nodes": dictionary of node attributes.
                - "edges": dictionary of edge attributes.
        component_id : int
            Unique identifier for the connected component being added.
        """
        self.component_id_to_swc_id[component_id] = irreducibles["swc_id"]
        node_id_mapping = self._add_nodes(irreducibles["nodes"], component_id)
        for (i, j), attrs in irreducibles["edges"].items():
            edge_id = (node_id_mapping[i], node_id_mapping[j])
            self._add_edge(edge_id, attrs, component_id)

    def _add_nodes(self, node_dict, component_id):
        """
        Adds nodes to the graph from a dictionary of node attributes.

        Parameters
        ----------
        node_dict : dict
            Dictionary mapping original node IDs to their attributes. Each
            value must be a dictionary containing the key "xyz" along with a
            key for every feature in "node_feats".
        component_id : str
            Connected component ID.

        Returns
        -------
        node_id_mapping : Dict[int, int]
            Mapping from original node IDs to new graph node IDs.
        """
        node_id_mapping = dict()
        for node_id, attrs in node_dict.items():
            new_id = self.add_node(None)
            self.node_component_id[new_id] = component_id
            self.node_xyz[new_id] = attrs["xyz"]
            for key, values in self.node_feats.items():
                values[new_id] = attrs[key]
            node_id_mapping[node_id] = new_id
        return node_id_mapping

    def _add_edge(self, edge_id, attrs, component_id):
        """
        Adds an edge to the graph.

        Parameters
        ----------
        edge_id : Tuple[int]
            Edge to be added.
        attrs : dict
            Edge attribute dictionary from an SWC file.
        component_id : int
            Connected component ID.
        """
        # Initializations
        i, j = edge_id
        dist_i = math.dist(self.node_xyz[i], attrs["xyz"][0])
        dist_j = math.dist(self.node_xyz[j], attrs["xyz"][0])
        start, end = (i, j) if dist_i < dist_j else (j, i)

        # Populate edges
        prev_id = start
        for k, xyz in enumerate(attrs["xyz"][1:-1], start=1):
            new_id = self.add_node(None)
            self.node_component_id[new_id] = component_id
            self.node_xyz[new_id] = xyz
            for key, values in self.node_feats.items():
                values[new_id] = attrs[key][k]
            self.add_edge(prev_id, new_id, None)
            prev_id = new_id
        self.add_edge(prev_id, end, None)

    # --- Update Structure ---
    def check_swc_ids(self):
        visited = set()
        for nodes in rx.connected_components(self):
            node = next(iter(nodes))
            swc_id = self.node_swc_id(node)
            while swc_id in visited:
                swc_name, cnt = swc_id.split(".")
                swc_id = f"{swc_name}.{int(cnt) + 1}"
            self.component_id_to_swc_id[self.node_component_id[node]] = swc_id
            visited.add(swc_id)

    def reassign_component_ids(self):
        """
        Reassigns component IDs for all connected components in the graph.
        """
        # Reassign IDs
        component_id_to_swc_id = dict()
        for i, nodes in enumerate(rx.connected_components(self), start=1):
            nodes = np.array(list(nodes), dtype=int)
            component_id_to_swc_id[i] = self.node_swc_id(nodes[0])
            self.node_component_id[nodes] = i
        self.component_id_to_swc_id = component_id_to_swc_id

        # Deduplicate after IDs are rebuilt
        self.check_swc_ids()

    def relabel_nodes(self):
        """
        Reassigns contiguous node IDs and updates all dependent structures.
        """
        # Old to new ID mappings
        old_node_ids = np.array(self.node_indices(), dtype=int)
        new_node_ids = np.arange(len(old_node_ids))
        old_to_new = dict(zip(old_node_ids, new_node_ids))
        old_edge_ids = list(self.edge_list())

        # Repopulate graph
        self.clear()
        self.add_nodes_from([None] * len(new_node_ids))
        for i, j in old_edge_ids:
            self.add_edge(old_to_new[i], old_to_new[j], None)

        self.node_feats = {
            k: v[old_node_ids] for k, v in self.node_feats.items()
        }
        self.node_xyz = self.node_xyz[old_node_ids]
        self.node_component_id = self.node_component_id[old_node_ids]

        self.reassign_component_ids()
        self.set_kdtree()
        assert len(self.node_xyz) == self.num_nodes()
        return old_to_new

    def remove_nodes(self, nodes, relabel_nodes=True):
        """
        Removes nodes from the graph.

        Parameters
        ----------
        nodes : container
            Node IDs to remove.
        relabel_nodes : bool, optional
            Indication of whether to relabel nodes after removal. Default is
            True.
        """
        self.remove_nodes_from(list(nodes))
        if relabel_nodes:
            self.relabel_nodes()

    def remove_small_components(self, min_size=20, relabel_nodes=True):
        """
        Removes connected components with fewer than 20 nodes.

        Parameters
        ----------
        min_size : int, optional
            Minimal number of nodes in connected components that are kept.
        relabel_nodes : bool, optional
            True if nodes should be relabeled afer removing small components.
        """
        rm_nodes = list()
        components, lengths = self.component_cable_lengths()
        for nodes, length in zip(components, lengths):
            if length < min_size:
                rm_nodes.extend(nodes)
        self.remove_nodes_from(rm_nodes)
        if relabel_nodes:
            self.relabel_nodes()

    def remove_nearby_nodes(self, roots, max_dist=5.0):
        """
        Removes nodes within a given radius from a set of root nodes.

        Parameters
        ----------
        roots : List[int]
            Root nodes.
        max_dist : float, optional
            Maximum distance within which nodes are removed. Default is 5.0.
        """
        nodes = set()
        while len(roots) > 0:
            root = roots.pop()
            queue = [(root, 0)]
            visited = {root}
            while len(queue) > 0:
                i, dist_i = queue.pop()
                visited.add(i)
                for j in self.neighbors(i):
                    dist_j = dist_i + self.dist(i, j)
                    if j not in visited and dist_j <= max_dist:
                        queue.append((j, dist_j))
                    elif j not in visited and self.degree(j) > 2:
                        queue.append((j, dist_i))
            nodes = nodes.union(visited)
        self.remove_nodes_from(list(nodes))

    # --- Writer ---
    def to_zipped_swcs(self, zip_path, use_radius=False):
        """
        Writes the graph to a ZIP archive of SWC files.

        Parameters
        ----------
        zip_path : str
            Path to ZIP archive.
        use_radius : bool, optional
            Indication of whether to use node radius or default 2μm. Default
            is False.
        """
        self.check_swc_ids()
        with zf.ZipFile(zip_path, "w") as zipfile:
            for nodes in map(list, rx.connected_components(self)):
                self.component_to_zipped_swc(zipfile, nodes[0], use_radius)

    def to_zipped_swcs_multithreaded(self, output_dir, use_radius=True):
        """
        Writes the graph to ZIP archives using multithreading.

        Parameters
        ----------
        output_dir : str
            Path to output directory.
        use_radius : bool, optional
            Indication of whether to use node radius or default 2μm. Default
            is True.
        """
        components = rx.connected_components(self)
        n = len(components)
        batch_size = max(1, n // 1000 if n > 10**4 else n)
        batches = [
            components[i: i + batch_size] for i in range(0, n, batch_size)
        ]

        os.makedirs(output_dir, exist_ok=True)
        self.check_swc_ids()
        with ThreadPoolExecutor() as executor:
            threads = [
                executor.submit(
                    self._batch_to_zipped_swcs,
                    batch,
                    os.path.join(output_dir, f"{k}.zip"),
                    use_radius,
                )
                for k, batch in enumerate(batches)
            ]
            pbar = tqdm(total=len(threads), desc="Write SWCs")
            for thread in as_completed(threads):
                thread.result()
                pbar.update(1)

    def _batch_to_zipped_swcs(self, nodes_list, zip_path, use_radius):
        with zf.ZipFile(zip_path, "w") as zipfile:
            for nodes in map(list, nodes_list):
                self.component_to_zipped_swc(zipfile, nodes[0], use_radius)

    def component_to_zipped_swc(self, zipfile, root, use_radius=False):
        """
        Writes the connected component containing the given root node to a
        zipped SWC file.

        Parameters
        ----------
        zipfile : zipfile.ZipFile
            ZipFile object that will store the generated SWC file.
        root : int
            Root node of connected component.
        use_radius : bool, optional
            Indication of whether to preserve radii or use default 2μm.
            Default is False.

        Notes
        -----
        The compartment column is written from ``node_feats["type"]`` so that
        it survives a load/write round-trip. Graphs built without that feature
        fall back to 2 (axon), which is what this writer always emitted before.
        """
        # Step 1: DFS over the component
        nodes = [root]
        parents = [-1]
        swc_ids = {root: 1}
        stack = [root]
        while stack:
            i = stack.pop()
            for j in self.neighbors(i):
                if j not in swc_ids:
                    swc_ids[j] = len(nodes) + 1
                    nodes.append(j)
                    parents.append(swc_ids[i])
                    stack.append(j)
        n = len(nodes)
        nodes = np.asarray(nodes, dtype=np.int64)
        parents = np.asarray(parents, dtype=np.int64)

        # Step 2: gather column data with vectorized indexing
        xyz = np.round(self.node_xyz[nodes].astype(np.float64), 4).tolist()
        if use_radius:
            radius = self.node_feats["radius"][nodes].astype(np.float64)
            radius = radius.tolist()
        else:
            radius = [2] * n
        if "type" in self.node_feats:
            types = self.node_feats["type"][nodes].tolist()
        else:
            types = [2] * n

        lines = [
            f"{i} {t} {x} {y} {z} {r} {p}"
            for i, t, (x, y, z), r, p in zip(
                range(1, n + 1), types, xyz, radius, parents.tolist()
            )
        ]
        text = "# id, type, z, y, x, r, pid\n" + "\n".join(lines)

        # Deduplicate filename within zip
        swc_id = self.node_swc_id(root)
        name = f"{swc_id}.swc"
        suffix = 0
        while True:
            try:
                zipfile.getinfo(name)
            except KeyError:
                break
            name = f"{swc_id}.{suffix}.swc"
            suffix += 1
        zipfile.writestr(name, text)

    # --- Helpers ---
    def branching_nodes(self):
        """
        Returns all branching nodes.
        """
        return [i for i in self.node_indices() if self.degree(i) > 2]

    def node_cable_lengths(self):
        """
        Returns a dict mapping each node ID to the cable length of its
        connected component, computed once per component rather than per leaf.
        """
        result = {}
        for component in rx.connected_components(self):
            root = next(iter(component))
            length = self.cable_length(root=root)
            for node in component:
                result[node] = length
        return result

    def cable_length(self, max_depth=np.inf, root=None):
        """
        Computes cable length of the graph or a connected component.

        Parameters
        ----------
        max_depth : float, optional
            Maximum depth before stopping. Default is np.inf.
        root : int, optional
            Node in the component to measure. Default is None.

        Returns
        -------
        float
            Cable length.
        """
        cable_length = 0
        for i, j in rx.dfs_edges(self, source=root):
            cable_length += self.dist(i, j)
            if cable_length > max_depth:
                break
        return cable_length

    def edge_lengths(self):
        """
        Computes the Euclidean length of every edge at once.

        Returns
        -------
        edges : numpy.ndarray
            Edge endpoints, of shape (num_edges, 2).
        lengths : numpy.ndarray
            Length of each edge, of shape (num_edges,).
        """
        edges = np.asarray(self.edge_list(), dtype=np.int64)
        if len(edges) == 0:
            return edges.reshape(0, 2), np.zeros(0)
        diffs = self.node_xyz[edges[:, 0]] - self.node_xyz[edges[:, 1]]
        return edges, np.linalg.norm(diffs.astype(np.float64), axis=1)

    def component_cable_lengths(self):
        """
        Computes the cable length of every connected component in one
        vectorized pass, instead of a Python DFS per component. Works on the
        current node indices, so it does not require a relabel after node
        removal.

        Returns
        -------
        components : List[Set[int]]
            Connected components, as returned by rx.connected_components.
        lengths : numpy.ndarray
            Cable length of each component, aligned with "components".
        """
        components = rx.connected_components(self)
        if len(components) == 0:
            return components, np.zeros(0)

        labels = np.empty(max(self.node_indices()) + 1, dtype=np.int64)
        for k, nodes in enumerate(components):
            labels[list(nodes)] = k

        edges, lengths = self.edge_lengths()
        weights = lengths if len(edges) else None
        idxs = labels[edges[:, 0]] if len(edges) else np.zeros(0, np.int64)
        totals = np.bincount(idxs, weights=weights, minlength=len(components))
        return components, totals

    def node_cable_lengths(self):
        """
        Gets, for every node, the cable length of the component containing
        it.

        Returns
        -------
        numpy.ndarray
            Array indexed by node ID.
        """
        components, lengths = self.component_cable_lengths()
        result = np.zeros(max(self.node_indices(), default=-1) + 1)
        for nodes, length in zip(components, lengths):
            result[list(nodes)] = length
        return result

    def clip_to_skeleton(self, gt_graph, dist):
        """
        Removes nodes more than "dist" microns from "gt_graph".

        Parameters
        ----------
        gt_graph : SkeletonGraph
            Ground truth graph used as clipping reference.
        dist : float
            Distance threshold in microns.
        """
        d_gt, _ = gt_graph.kdtree.query(self.node_xyz)
        nodes = np.where(d_gt > dist)[0]
        self.remove_nodes_from(list(nodes))
        for nodes in list(rx.connected_components(self)):
            if len(nodes) < 30:
                self.remove_nodes_from(list(nodes))
        self.relabel_nodes()

    def closest_node(self, xyz):
        """
        Finds the closest node to the given xyz coordinate.

        Parameters
        ----------
        xyz : ArrayLike
            Coordinate to query.

        Returns
        -------
        int
            Closest node.
        """
        assert self.kdtree, "KD-Tree attribute has not been set!"
        _, node = self.kdtree.query(xyz)
        return node

    def component_id_from_swc_id(self, query_swc_id):
        """
        Gets the component ID for the given SWC ID.
        """
        for component_id, swc_id in self.component_id_to_swc_id.items():
            if query_swc_id == swc_id:
                return component_id
        raise ValueError(f"SWC ID={query_swc_id} not found")

    def connected_nodes(self, root):
        """
        Gets all nodes connected to the given root node.
        """
        return rx.node_connected_component(self, root)

    def directed_path(self, start_node, next_node, max_depth=np.inf):
        queue = [(next_node, 0)]
        visited = [start_node, next_node]
        while queue:
            i, dist_i = queue.pop()
            if self.degree(i) != 2:
                return visited
            for j in self.neighbors(i):
                dist_j = dist_i + self.dist(i, j)
                if dist_j < max_depth and j not in visited:
                    queue.append((j, dist_j))
                    visited.append(j)
        return visited

    def dist(self, i, j):
        """
        Computes Euclidean distance between nodes i and j.
        """
        return math.dist(self.node_xyz[i], self.node_xyz[j])

    def find_connecting_path(self, nodes):
        """
        Finds the path connecting the given set of nodes.
        """
        paths = rx.graph_dijkstra_shortest_paths(
            self, nodes[0], default_weight=1.0
        )
        return set().union(*(paths[t] for t in nodes[1:]))

    def find_nearby_branching_node(self, root, max_depth=16):
        queue = [(root, 0)]
        visited = {root}
        while queue:
            i, d_i = queue.pop(0)
            if self.degree(i) >= 3:
                return i
            for j in self.neighbors(i):
                d_j = d_i + self.dist(i, j)
                if j not in visited and d_j < max_depth:
                    queue.append((j, d_j))
                    visited.add(j)
        return root

    def get_irreducible_edge(self, node):
        """
        Finds the irreducible edge containing the given node.
        """
        assert self.degree(node) < 3
        edge = list()
        queue = [node]
        visited = set(queue)
        while queue:
            i = queue.pop()
            if self.degree(i) != 2:
                edge.append(i)
                continue
            for j in self.neighbors(i):
                if j not in visited:
                    queue.append(j)
                    visited.add(j)
        assert len(edge) == 2
        return edge

    def irreducible_nodes(self):
        """
        Returns the set of irreducible nodes (degree != 2).
        """
        return {i for i in map(int, self.node_indices()) if self.degree(i) != 2}

    def irreducible_paths(self):
        """
        Extracts non-branching paths between irreducible nodes.

        Returns
        -------
        List[numpy.ndarray]
            Each entry is an ordered array of node IDs forming a path between
            two irreducible nodes, inclusive of both endpoints.
        """
        irreducible = {n for n in self.node_indices() if self.degree(n) != 2}
        paths = []
        visited_edges = set()
        for source in irreducible:
            for nb in self.neighbors(source):
                edge = frozenset((source, nb))
                if edge in visited_edges:
                    continue
                visited_edges.add(edge)
                path = [source, nb]
                prev, curr = source, nb
                while curr not in irreducible:
                    nxt = next(n for n in self.neighbors(curr) if n != prev)
                    edge = frozenset((curr, nxt))
                    visited_edges.add(edge)
                    path.append(nxt)
                    prev, curr = curr, nxt
                paths.append(np.array(path, dtype=int))
        return paths

    def leaf_nodes(self):
        """
        Returns all leaf nodes (degree == 1).
        """
        return [i for i in self.node_indices() if self.degree(i) == 1]

    def midpoint(self, i, j):
        return np.mean([self.node_xyz[i], self.node_xyz[j]], axis=0)

    def node_segment_id(self, node):
        return self.node_swc_id(node).split(".")[0]

    def node_swc_id(self, i):
        component_id = self.node_component_id[i]
        swc_id = self.component_id_to_swc_id[component_id]
        return swc_id if "." in swc_id else f"{swc_id}.0"

    def nodes_with_component_id(self, component_id):
        return set(np.where(self.node_component_id == component_id)[0])

    def nodes_with_segment_id(self, query_segment_id):
        nodes = set()
        query_id = str(query_segment_id)
        for swc_id in self.swc_ids():
            segment_id = swc_id.split(".")[0]
            if segment_id == query_id:
                component_id = self.component_id_from_swc_id(swc_id)
                nodes = nodes.union(self.nodes_with_component_id(component_id))
        return nodes

    def nodes_within_distance(self, root, max_dist):
        """
        Gets nodes connected to root up to max_dist microns.
        """
        return list(self.path_distances_within(root, max_dist).keys())

    def path_distances_within(self, root, max_dist):
        """
        Computes the along-skeleton distance from root to every node within
        max_dist microns of it. The traversal never leaves the neighborhood,
        unlike a shortest-path query over the whole component.

        Returns
        -------
        Dict[int, float]
            Maps each reachable node to its path distance from root.
        """
        dists = {root: 0.0}
        queue = [(root, 0.0)]
        while queue:
            i, dist_i = queue.pop()
            for j in self.neighbors(i):
                dist_j = dist_i + self.dist(i, j)
                if dist_j < max_dist and j not in dists:
                    dists[j] = dist_j
                    queue.append((j, dist_j))
        return dists

    def path_from_leaf(self, leaf, max_depth=np.inf):
        """
        Gets the path emanating from a leaf up to max_depth microns.
        """
        queue = [(leaf, 0)]
        path = [leaf]
        while queue:
            i, dist_i = queue.pop()
            if self.degree(i) != 2 and dist_i > 0:
                return path
            for j in self.neighbors(i):
                dist_j = dist_i + self.dist(i, j)
                if dist_j < max_depth and j not in path:
                    queue.append((j, dist_j))
                    path.append(j)
        return path

    def path_length(self, path):
        """
        Computes the Euclidean length of a node path.

        Parameters
        ----------
        path : List[int]
            List of node IDs forming a path.

        Returns
        -------
        float
        """
        if len(path) > 1:
            return np.linalg.norm(
                np.diff(self.node_xyz[path], axis=0), axis=1
            ).sum()
        return 0

    def path_thru_node(self, i, max_depth=np.inf):
        if self.degree(i) == 0:
            return [i]
        elif self.degree(i) == 1:
            return self.path_from_leaf(i, max_depth)
        else:
            assert self.degree(i) == 2
            j, k = self.neighbors(i)
            path_ij = self.directed_path(i, j, max_depth=max_depth)
            path_ik = self.directed_path(i, k, max_depth=max_depth)
            return path_ij[::-1] + path_ik[1:]

    def rooted_subgraph(self, root, radius):
        """
        Gets a rooted subgraph within radius microns via BFS.

        Parameters
        ----------
        root : int
            Root node ID.
        radius : float
            Depth in microns.

        Returns
        -------
        SkeletonGraph
        """
        subgraph = self._empty_like()
        subgraph.add_node(None)  # root gets index 0
        idxs = [root]
        node_mapping = {root: 0}
        queue = deque([(root, 0.0)])
        visited = {root}
        node_xyz = self.node_xyz
        while queue:
            i, dist_i = queue.popleft()
            xyz_i = node_xyz[i]
            for j in self.neighbors(i):
                if j in visited:
                    continue
                dist_j = dist_i + math.dist(xyz_i, node_xyz[j])
                if dist_j < radius:
                    new_idx = subgraph.add_node(None)
                    node_mapping[j] = new_idx
                    subgraph.add_edge(node_mapping[i], new_idx, None)
                    queue.append((j, dist_j))
                    visited.add(j)
                    idxs.append(j)
        idxs = np.array(idxs, dtype=int)
        subgraph.node_feats = {k: v[idxs] for k, v in self.node_feats.items()}
        subgraph.node_xyz = node_xyz[idxs]
        if hasattr(self, "node_component_id") and len(self.node_component_id):
            subgraph.node_component_id = self.node_component_id[idxs]
            cid = int(self.node_component_id[root])
            if cid in self.component_id_to_swc_id:
                subgraph.component_id_to_swc_id = {
                    cid: self.component_id_to_swc_id[cid]
                }
        return subgraph

    def num_connected_components(self):
        """
        Returns the number of connected components in the graph.
        """
        return rx.number_connected_components(self)

    def set_kdtree(self):
        """
        Initializes KD-Tree from node xyz coordinates.
        """
        self._kdtree = KDTree(self.node_xyz)

    def swc_ids(self):
        """
        Returns the set of all unique SWC IDs in the graph.
        """
        return set(self.component_id_to_swc_id.values())

    def __repr__(self):
        n_components = format(self.num_connected_components(), ",")
        n_nodes = format(self.num_nodes(), ",")
        n_edges = format(self.num_edges(), ",")
        return (
            f"SkeletonGraph(\n"
            f"   num_connected_components={n_components},\n"
            f"   num_nodes={n_nodes},\n"
            f"   num_edges={n_edges},\n"
            f")"
        )
