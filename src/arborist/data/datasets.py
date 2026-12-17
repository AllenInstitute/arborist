"""
Created on Mon June 8 17:00:00 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Curve and rooted-subgraph datasets over a SkeletonGraph, and the TreeSample
container consumed by the Arborist model.

"""

from dataclasses import dataclass
from torch.utils.data import Dataset, DataLoader, Sampler

import numpy as np
import pandas as pd
import torch

from arborist.utils.graph_utils import topological_decomposition
from arborist.utils.util import write_json


def _curve_diffs(xyz):
    """Translates a curve to the origin and computes leading-zero diffs."""
    out = xyz.copy()
    out -= out[0]
    out[-1:0:-1] -= out[-2::-1]
    return out


# --- Dataset Classes ---
class CurveDataset(Dataset):

    def __init__(
        self,
        graph,
        brain_id=None,
        max_length=np.inf,
        nodes_per_token=10,
        transform=None,
    ):
        # Instance attributes
        self.brain_id = brain_id
        self.max_length = max_length
        self.nodes_per_token = nodes_per_token
        self.transform = transform

        # Core data structures
        self.graph = graph
        self.paths = self.get_valid_paths()

    def get_valid_paths(self):
        paths = list()
        for p in self.irreducible_paths():
            length = self.path_length(p)
            if length < self.max_length and len(p) > self.nodes_per_token:
                paths.append(p)
        return paths

    # --- Get Examples ---
    def __getitem__(self, i):
        curve = self.node_xyz[self.paths[i]].copy()
        if self.transform:
            curve = self.transform(curve)
        return _curve_diffs(curve)

    # --- Helpers ---
    def curve_lengths(self):
        return np.array([self.path_length(p) for p in self.paths])

    def __getattr__(self, name):
        return getattr(self.graph, name)

    def __len__(self):
        return len(self.paths)

    def __repr__(self):
        lengths = self.curve_lengths()
        num_neurons = self.graph.num_connected_components()
        return (
            f"CurveDataset("
            f"\n   brain_id={self.brain_id}, "
            f"\n   num_neurons={num_neurons}, "
            f"\n   num_curves={len(self)}, "
            f"\n   min_length={np.min(lengths):.2f}, "
            f"\n   mean_length={np.mean(lengths):.2f}, "
            f"\n   max_length={np.max(lengths):.2f},"
            f"\n)"
        )


class GraphDataset(Dataset):
    """
    Dataset over rooted subgraphs of a single SkeletonGraph.

    Each item corresponds to one root node. __getitem__ extracts the
    subgraph within "max_depth" microns, decomposes it into irreducible paths
    via topological decomposition, computes first-order finite differences for
    each path, and returns a TreeSample with those curves and their placement
    relative to the root.
    """

    def __init__(self, graph, root_nodes, max_depth=None, graph_transform=None):
        """
        Instantiates a GraphDataset object.

        Parameters
        ----------
        graph : SkeletonGraph
            Full skeleton graph to sample from.
        root_nodes : List[int]
            One root node per dataset item.
        max_depth : float
            Depth in microns for rooted subgraph extraction.
        graph_transform : callable, optional
            Applied to the full (N_nodes, 3) node_xyz array of the rooted
            subgraph before path decomposition (e.g. GraphTransforms). Default is None.
        """
        # Call parent class
        super().__init__()

        # Instance attributes
        self.graph = graph
        self.root_nodes = root_nodes
        self.max_depth = max_depth
        self.graph_transform = graph_transform
        self.config = {
            "max_depth": max_depth,
            "graph_transform": type(graph_transform).__name__ if graph_transform else None,
        }


    def __getitem__(self, i):
        subgraph = self.graph.rooted_subgraph(
            self.root_nodes[i], self.max_depth
        )
        if self.graph_transform:
            subgraph.node_xyz = self.graph_transform(subgraph.node_xyz)
        _, paths, topo_edge_index = topological_decomposition(subgraph)
        curves = [_curve_diffs(subgraph.node_xyz[p]) for p in paths]
        return build_tree_sample(curves, topo_edge_index)

    def __len__(self):
        return len(self.root_nodes)

    def save_config(self, path):
        """
        Saves dataset parameters to a JSON file.

        Parameters
        ----------
        path : str
            Destination file path.
        """
        write_json(path, self.config)


@dataclass
class TreePositions:
    """
    Root-frame geometry and topological placement of tree tokens (NumPy for a
    single TreeSample, padded Torch tensors for a batch).

    Every per-token array stores ``[proximal, distal]`` along its endpoint axis
    (closer vs farther from the root; both zero for the root token at index 0).
    """

    endpoints: object   # (..., T, 2, 3) float32
    hops: object        # (..., T, 2) float32 — [proximal, distal] hops
    cable: object       # (..., T, 2) float32 — [proximal, distal] cable (um)
    lca: object = None  # (..., T, T) int16/int32 — pairwise token LCA

    @property
    def prox_xyz(self):
        """Proximal endpoint xyz of each token, shape (..., T, 3)."""
        return self.endpoints[..., 0, :]

    @property
    def distal_xyz(self):
        """Distal endpoint xyz of each token, shape (..., T, 3)."""
        return self.endpoints[..., 1, :]

    @property
    def prox_hops(self):
        """Root-to-proximal hop count (branch order), shape (..., T)."""
        return self.hops[..., 0]

    @property
    def distal_hops(self):
        """Root-to-distal hop count (0 for the root), shape (..., T)."""
        return self.hops[..., 1]

    @property
    def prox_cable(self):
        """Root-to-proximal cable length in microns, shape (..., T)."""
        return self.cable[..., 0]

    @property
    def distal_cable(self):
        """Root-to-distal cable length in microns, shape (..., T)."""
        return self.cable[..., 1]

    @property
    def rel_hops(self):
        """(T, T, 2) float32 (upstream, downstream) hops between tokens."""
        return _pairwise_tree_dist(self.distal_hops, self.lca)

    @property
    def rel_cable(self):
        """(T, T, 2) float32 (upstream, downstream) cable between tokens."""
        return _pairwise_tree_dist(self.distal_cable, self.lca)

    @classmethod
    def collate(cls, tree_samples, T, device, include_lca=True):
        """Zero-pads a batch of TreeSamples' positions to T tokens."""
        B = len(tree_samples)
        endpoints = np.zeros((B, T, 2, 3), dtype=np.float32)
        hops = np.zeros((B, T, 2), dtype=np.float32)
        cable = np.zeros((B, T, 2), dtype=np.float32)
        lca = (
            np.zeros(
                (B, T, T),
                dtype=np.int16 if T <= np.iinfo(np.int16).max else np.int32,
            )
            if include_lca
            else None
        )
        for b, ts in enumerate(tree_samples):
            pos, n = ts.positions, 1 + len(ts.curves)
            endpoints[b, :n] = pos.endpoints
            hops[b, :n] = pos.hops
            cable[b, :n] = pos.cable
            if lca is not None:
                lca[b, :n, :n] = pos.lca
        return cls(
            endpoints=torch.from_numpy(endpoints).to(device),
            hops=torch.from_numpy(hops).to(device),
            cable=torch.from_numpy(cable).to(device),
            lca=torch.from_numpy(lca).to(device) if lca is not None else None,
        )


@dataclass(repr=False)
class TreeSample:
    """Rooted subgraph ready for CurveEncoder + GraphTransformer."""

    curves: list
    root_curve_indices: list
    positions: TreePositions
    target: object = None
    parents: np.ndarray = None

    def __repr__(self):
        return f"TreeSample(n_curves={len(self.curves)})"


def _pairwise_tree_dist(distal, lca):
    """Derives (T, T, 2) (upstream, downstream) distances from 1D values."""
    anc = distal[lca]
    return np.stack(
        [distal[:, None] - anc, distal[None, :] - anc], axis=-1
    ).astype(np.float32)


def build_tree_sample(curves, topo_edge_index, target=None):
    """
    Build a fully-annotated TreeSample from preprocessed curves and topology.

    Walks the tree once to place every curve's endpoints in the root frame and
    accumulate hop count and cable length from the root, then derives the
    pairwise (upstream, downstream) hops and cable between tokens from their
    lowest common ancestors, so model forward passes skip all Python-side
    computation. All callers that construct TreeSamples should go through
    this factory to stay consistent.

    Parameters
    ----------
    curves : List[numpy.ndarray]
        Finite-difference curve arrays (already translated and differenced),
        each of shape (N_i, 3).
    topo_edge_index : List[Tuple[int, int]]
        Topological graph edges, one per curve, as (proximal, distal) pairs
        with node 0 the root and every curve listed after its parent, as
        produced by ``topological_decomposition``.
    target : any, optional
        Supervised label to embed in the tree sample.

    Returns
    -------
    TreeSample
    """
    n = len(curves)
    topo_idx = np.asarray(topo_edge_index, dtype=np.int64).reshape(n, 2)
    n_topo = 1 + int(topo_idx.max()) if n else 1

    # Walk parent-first
    pos = np.zeros((n_topo, 3))
    hops = np.zeros(n_topo, dtype=np.float32)
    cable = np.zeros(n_topo, dtype=np.float32)
    visited = np.zeros(n_topo, dtype=bool)
    visited[0] = True
    for k, (p, d) in enumerate(topo_idx):
        if not visited[p] or visited[d]:
            raise ValueError(
                f"topo_edge_index must list (proximal, distal) edges parent-first "
                f"from root 0; curve {k} = ({p}, {d}) violates this"
            )
        visited[d] = True
        steps = np.asarray(curves[k], dtype=np.float64)
        pos[d] = pos[p] + steps.sum(axis=0)
        hops[d] = hops[p] + 1
        cable[d] = cable[p] + np.linalg.norm(steps, axis=1).sum()

    # Tokens: the root, then each curve, stacking [proximal, distal] endpoints
    proximal = np.concatenate([[0], topo_idx[:, 0]])
    distal = np.concatenate([[0], topo_idx[:, 1]])
    endpoints = np.stack([pos[proximal], pos[distal]], axis=1).astype(
        np.float32
    )

    # Each curve's parent is the token whose distal node is its proximal node
    token_of_distal = np.zeros(n_topo, dtype=np.int64)
    token_of_distal[distal] = np.arange(n + 1)
    parents = token_of_distal[proximal]
    parents[0] = -1

    # Compact lowest common ancestor matrix in token indices (int16 <= 32767)
    lca = _lowest_common_ancestors(topo_idx, n_topo)
    if len(distal) != n_topo or not np.array_equal(distal, np.arange(n_topo)):
        lca = token_of_distal[lca[np.ix_(distal, distal)]].astype(lca.dtype)

    positions = TreePositions(
        endpoints=endpoints,
        hops=np.stack([hops[proximal], hops[distal]], axis=1),
        cable=np.stack([cable[proximal], cable[distal]], axis=1),
        lca=lca,
    )
    return TreeSample(
        curves=curves,
        root_curve_indices=[k for k in range(n) if topo_idx[k, 0] == 0],
        positions=positions,
        target=target,
        parents=parents,
    )


def _lowest_common_ancestors(topo_idx, n_topo):
    """
    Lowest common ancestor of every pair of nodes in a rooted tree in O(n^2)
    time and memory.

    Walks ``topo_idx`` in parent-first order: when child ``d`` attaches to
    parent ``p``, ``d`` is a leaf with respect to all previously seen nodes
    ``s``, so ``lca[d, s] = lca[p, s]`` and ``lca[d, d] = d``.
    """
    dtype = np.int16 if n_topo <= np.iinfo(np.int16).max else np.int32
    lca = np.zeros((n_topo, n_topo), dtype=dtype)
    seen = np.empty(n_topo, dtype=np.int64)
    seen[0] = 0
    for k, (p, d) in enumerate(topo_idx):
        s = seen[:k + 1]
        lca[d, s] = lca[p, s]
        lca[s, d] = lca[s, p]
        lca[d, d] = d
        seen[k + 1] = d
    return lca


class DatasetCollection(Dataset):
    """
    A flat, indexable view over multiple datasets (one per brain/specimen).

    Parameters
    ----------
    datasets : List[Dataset]
        Constituent datasets to combine.
    weight_fn : callable, optional
        Maps a dataset to a 1-D array of per-item sampling weights. Used by
        samplers for non-uniform drawing (e.g. length-weighted curve sampling).
        Defaults to uniform weights when None. Default is None.
    is_val : bool, optional
        If True, precomputes a fixed set of examples at construction time.
        Default is False.
    n_val_examples : int, optional
        Number of validation examples to precompute. Default is 1000.
    seed : int, optional
        Random seed for reproducible val set. Default is 42.
    """

    def __init__(
        self,
        datasets,
        weight_fn=None,
        is_val=False,
        n_val_examples=1000,
        seed=42,
    ):
        self.datasets = datasets
        self.is_val = is_val
        self.n_val_examples = n_val_examples
        self.seed = seed
        self._build_index(weight_fn)
        if is_val:
            self.val_examples = self._precompute_val(n_val_examples, seed)

    def _build_index(self, weight_fn):
        rows = []
        for ds_idx, dataset in enumerate(self.datasets):
            n = len(dataset)
            weights = weight_fn(dataset) if weight_fn is not None else np.ones(n)
            rows.append(pd.DataFrame({
                "ds_idx": np.full(n, ds_idx, dtype=int),
                "item_idx": np.arange(n),
                "weight": weights,
            }))
        self.index = pd.concat(rows, ignore_index=True)

    def _precompute_val(self, n, seed):
        rng = np.random.default_rng(seed)
        p = self.index["weight"].values / self.index["weight"].sum()
        idxs = rng.choice(len(self.index), size=n, replace=False, p=p)
        examples = []
        for i in idxs:
            ds_idx = self.index["ds_idx"][i]
            item_idx = self.index["item_idx"][i]
            ds = self.datasets[ds_idx]
            # Suppress augmentation so val items are fixed and unaugmented
            orig = ds.__dict__.get("graph_transform")
            if orig is not None:
                ds.__dict__["graph_transform"] = None
            examples.append(ds[item_idx])
            if orig is not None:
                ds.__dict__["graph_transform"] = orig
        return examples

    def __getitem__(self, i):
        if self.is_val:
            return self.val_examples[i]
        ds_idx = self.index["ds_idx"][i]
        item_idx = self.index["item_idx"][i]
        return self.datasets[ds_idx][item_idx]

    def __len__(self):
        if self.is_val:
            return len(self.val_examples)
        return len(self.index)

    def save_config(self, path):
        """
        Saves collection and dataset parameters to a single JSON file.

        Parameters
        ----------
        path : str
            Destination file path.
        """
        config = {
            "n_datasets": len(self.datasets),
            "is_val": self.is_val,
            "n_val_examples": self.n_val_examples,
            "seed": self.seed,
        }
        if self.datasets and hasattr(self.datasets[0], "config"):
            config.update(self.datasets[0].config)
        write_json(path, config)

    def curve_lengths(self):
        return np.concatenate([ds.curve_lengths() for ds in self.datasets])

    def __repr__(self):
        return (
            f"DatasetCollection("
            f"num_datasets={len(self.datasets)}, "
            f"num_items={len(self.index)})"
        )


# --- DataLoader Classes ---
class CurveSampler(Sampler):

    def __init__(self, dataset, examples_per_epoch):
        """
        Parameters
        ----------
        dataset : CurveDatasetCollection
            Dataset to sample from.
        """
        self.dataset = dataset
        self.examples_per_epoch = examples_per_epoch

    def __iter__(self):
        idxs = self.dataset.index.sample(
            self.examples_per_epoch, replace=True, weights="weight"
        ).index
        return iter(np.array(idxs))

    def __len__(self):
        return self.examples_per_epoch


def collate_curves(curves, min_len=1, pad_multiple=1, device=None):
    """
    Pads a list of curves to the longest in the batch (optionally rounded up
    to a multiple of ``pad_multiple``) and generates an attention mask.

    Parameters
    ----------
    curves : List[numpy.ndarray]
        Each of shape (N_i, 3), where N_i can vary.
    min_len : int, optional
        Minimum padded length, e.g. CurveEncoder's nodes_per_token. Default
        is 1.
    pad_multiple : int, optional
        Round padded length up to a multiple of this value so downstream
        tokenizers skip re-padding. Default is 1.
    device : torch.device, optional
        Device for the returned tensors. Default is None (CPU).

    Returns
    -------
    padded : torch.Tensor
        Shape (B, N_max, 3), zero-padded.
    mask : torch.Tensor
        Shape (B, N_max), True where padding.
    """
    lengths = [len(c) for c in curves]
    n_max = max(max(lengths), min_len)
    n_max += (-n_max) % pad_multiple
    B = len(curves)

    # Pad curves if applicable
    padded = np.zeros((B, n_max, 3), dtype=np.float32)
    mask = np.ones((B, n_max), dtype=bool)
    for i, (c, l) in enumerate(zip(curves, lengths)):
        padded[i, :l] = c
        mask[i, :l] = False
    return torch.from_numpy(padded).to(device), torch.from_numpy(mask).to(device)


def build_dataloader(
    dataset,
    batch_size=32,
    examples_per_epoch=5000,
    num_workers=0,
    use_sampler=True,
):
    """
    Builds a DataLoader for a DatasetCollection that samples with respect
    to curve length.

    Parameters
    ----------
    dataset : DatasetCollection
        Dataset to input to dataloader.
    batch_size : int, optional
        Number of curves per batch. Default is 32.
    examples_per_epoch : int, optional
        Number of examples per epoch. Default is 5000.
    num_workers : int, optional
        Number of worker processes for data loading. Default is 0.

    Returns
    -------
    DataLoader
    """
    if use_sampler:
        sampler = CurveSampler(dataset, examples_per_epoch)
    else:
        sampler = None

    return DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_curves,
        num_workers=num_workers,
        pin_memory=True,
        sampler=sampler,
    )


def collate_trees(tree_samples):
    """
    Collate a list of TreeSamples into a batch.

    Trees vary in the number of curves, so they cannot be naively stacked.
    The tree samples are returned as a plain list; targets, when present, are
    stacked into a float tensor. The model is expected to loop over the list
    and accumulate gradients across the batch.

    Returns
    -------
    tree_samples : List[TreeSample]
    targets : torch.Tensor or None
        Shape (B,) or (B, ...) if all tree samples carry a target, else None.
    """
    targets = None
    if tree_samples[0].target is not None:
        targets = torch.stack([
            torch.as_tensor(t.target, dtype=torch.float32) for t in tree_samples
        ])
    return tree_samples, targets


def build_graph_dataloader(dataset, batch_size=4, num_workers=0, shuffle=True):
    """
    DataLoader for GraphDataset — each batch is (list[TreeSample], targets).

    Parameters
    ----------
    dataset : GraphDataset
    batch_size : int, optional
        Default is 4.
    num_workers : int, optional
        Default is 0.
    shuffle : bool, optional
        Default is True.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_trees,
        num_workers=num_workers,
        shuffle=shuffle,
    )
