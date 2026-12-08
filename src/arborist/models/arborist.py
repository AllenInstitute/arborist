"""
Created on Mon Aug 6 17:00:00 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

End-to-end Arborist model for neuron morphology encoding. ``Arborist``
encodes a batch of TreeSamples into global and per-curve embeddings;
``ArboristEncoder`` wraps it as an embedding module that reads out one vector
per tree sample.

"""

import numpy as np
import torch
import torch.nn as nn

from arborist.data.datasets import collate_curves
from arborist.models.curve_transformer import CurveEncoder
from arborist.models.graph_transformer import (
    GraphTransformer,
    SubtreeGraphTransformer,
    partition_curves,
)

POOLINGS = ("flat", "subtree")


class Arborist(nn.Module):
    """
    End-to-end neuron morphology encoder.

    Encodes a TreeSample in three stages:
      1. CurveEncoder — each irreducible path → latent vector z_i (shape
                        only; translation-invariant)
      2. Graph transformer — attention across the curves of the subgraph,
                        with each curve's placement and distance from the
                        root as positional encodings. "flat" graph pooling
                        attends over all curves at once; "subtree" attends
                        within connected subtrees, then between the subtrees
                        and the root.
      3. Readout — CLS token output → global tree z, per-curve outputs →
                   z_curves.

    Parameters
    ----------
    curve_nodes_per_token : int, optional
        Nodes per token for CurveEncoder. Default is 10.
    curve_d_token : int, optional
        CurveEncoder token dimension. Default is 128.
    curve_n_heads : int, optional
        Attention heads in CurveEncoder. Default is 4.
    curve_n_layers : int, optional
        Transformer layers in CurveEncoder. Default is 4.
    curve_d_ff : int, optional
        CurveEncoder feed-forward dimension. Default is 128.
    curve_latent_dim : int, optional
        CurveEncoder output dimension, also the graph transformer width and
        the embedding dimension. Default is 64.
    graph_n_heads : int, optional
        Attention heads in GraphTransformer. Default is 4.
    graph_n_layers : int, optional
        Transformer layers in GraphTransformer. Default is 3.
    graph_d_ff : int, optional
        GraphTransformer feed-forward dimension. Default is 128.
    graph_n_local_layers : int, optional
        Layers attending within each subtree, for "subtree" graph pooling;
        see SubtreeGraphTransformer. Default is 1.
    graph_geom_scale : float, optional
        Reference length r0 (microns) for log compression in the positional
        encoding; see GlobalPE. Default is 10.0.
    graph_pooling : str, optional
        "flat": attention over all curves at once. "subtree": attention
        within each subtree, then between the subtrees and the root. Default
        is "flat".
    output_dropout : float, optional
        Dropout probability shared across both sub-models. Default is 0.1.
    """

    def __init__(
        self,
        curve_nodes_per_token=10,
        curve_d_token=64,
        curve_n_heads=4,
        curve_n_layers=4,
        curve_d_ff=128,
        curve_latent_dim=64,
        graph_n_heads=4,
        graph_n_layers=3,
        graph_d_ff=128,
        graph_geom_scale=10.0,
        graph_pooling="flat",
        output_dropout=0.1,
        graph_n_local_layers=1,
    ):
        super().__init__()
        if graph_pooling not in POOLINGS:
            raise ValueError(f"Unknown graph_pooling: {graph_pooling}")
        self.config = {
            "curve_nodes_per_token": curve_nodes_per_token,
            "curve_d_token": curve_d_token,
            "curve_n_heads": curve_n_heads,
            "curve_n_layers": curve_n_layers,
            "curve_d_ff": curve_d_ff,
            "curve_latent_dim": curve_latent_dim,
            "graph_n_heads": graph_n_heads,
            "graph_n_layers": graph_n_layers,
            "graph_d_ff": graph_d_ff,
            "graph_geom_scale": graph_geom_scale,
            "graph_pooling": graph_pooling,
            "output_dropout": output_dropout,
            "graph_n_local_layers": graph_n_local_layers,
        }
        self.curve_encoder = CurveEncoder(
            nodes_per_token=curve_nodes_per_token,
            d_token=curve_d_token,
            n_heads=curve_n_heads,
            n_layers=curve_n_layers,
            d_ff=curve_d_ff,
            latent_dim=curve_latent_dim,
            dropout=output_dropout,
        )
        if graph_pooling == "subtree":
            self.graph_transformer = SubtreeGraphTransformer(
                latent_dim=curve_latent_dim,
                d_ff=graph_d_ff,
                dropout=output_dropout,
                geom_scale=graph_geom_scale,
                n_heads=graph_n_heads,
                n_layers=graph_n_layers,
                n_local_layers=graph_n_local_layers,
            )
        else:
            self.graph_transformer = GraphTransformer(
                latent_dim=curve_latent_dim,
                d_ff=graph_d_ff,
                dropout=output_dropout,
                geom_scale=graph_geom_scale,
                n_heads=graph_n_heads,
                n_layers=graph_n_layers,
            )
        self.cls_token = nn.Parameter(torch.randn(curve_latent_dim) * 0.02)

    @torch._dynamo.disable
    def encode(self, tree_samples):
        """
        Encodes a batch of TreeSamples into per-curve and global tree
        embeddings. All curves of the batch go through the curve encoder in
        one call; the trees are then zero-padded to the largest one for the
        graph transformer.

        Parameters
        ----------
        tree_samples : List[TreeSample]
            Rooted subgraphs as returned by GraphDataset.__getitem__.

        Returns
        -------
        z_tree : torch.Tensor
            Shape (B, curve_latent_dim) — global tree embedding from the root
            token after graph contextualization.
        z_curves : torch.Tensor
            Shape (B, n_max, curve_latent_dim) — per-curve embeddings after
            the graph transformer contextualizes each curve by its neighbors,
            zero-padded to the most curves in the batch.
        padding : torch.Tensor
            Shape (B, n_max) bool, True at padded curves.
        """
        device = next(self.parameters()).device
        d = self.config["curve_latent_dim"]
        n_curves = [len(ts.curves) for ts in tree_samples]
        B, n_max = len(tree_samples), max(n_curves)
        if n_max == 0:
            return (
                torch.zeros(B, d, device=device),
                torch.zeros(B, 1, d, device=device),
                torch.ones(B, 1, dtype=torch.bool, device=device),
            )

        # Embed every curve of the batch independently via the sequence transformer
        diffs, mask = collate_curves(
            [c for ts in tree_samples for c in ts.curves],
            min_len=self.curve_encoder.nodes_per_token,
            device=device,
        )
        z, _ = self.curve_encoder(diffs, mask)

        # Pad the trees to T = 1 + n_max tokens, the root (CLS) token first,
        # matching the token order of the tree samples' positional arrays
        T = 1 + n_max
        x = z.new_zeros(B, T, d)
        x[:, 0] = self.cls_token
        padding = torch.ones(B, T, dtype=torch.bool, device=device)
        offset = 0
        for b, n in enumerate(n_curves):
            x[b, 1:n + 1] = z[offset:offset + n]
            padding[b, :n + 1] = False
            offset += n
        positions = self._pad_positions(tree_samples, T, device)

        kwargs = {}
        if self.config["graph_pooling"] == "subtree":
            kwargs["subtree_of"], kwargs["roots"] = self._pad_subtrees(tree_samples, T, device)
        z_out = self.graph_transformer(x, padding=padding, **positions, **kwargs)
        return z_out[:, 0], z_out[:, 1:], padding[:, 1:]

    @staticmethod
    def _pad_positions(tree_samples, T, device):
        """Zero-pads the positional arrays of the tree samples to T tokens."""
        B = len(tree_samples)
        arrays = {
            "endpoints": np.zeros((B, T, 2, 3), dtype=np.float32),
            "hops": np.zeros((B, T), dtype=np.float32),
            "cable": np.zeros((B, T), dtype=np.float32),
            "rel_hops": np.zeros((B, T, T, 2), dtype=np.float32),
            "rel_cable": np.zeros((B, T, T, 2), dtype=np.float32),
        }
        for b, ts in enumerate(tree_samples):
            n = 1 + len(ts.curves)
            arrays["endpoints"][b, :n] = ts.endpoints
            arrays["hops"][b, :n] = ts.hops
            arrays["cable"][b, :n] = ts.cable
            arrays["rel_hops"][b, :n, :n] = ts.rel_hops
            arrays["rel_cable"][b, :n, :n] = ts.rel_cable
        return {k: torch.from_numpy(v).to(device) for k, v in arrays.items()}

    @staticmethod
    def _pad_subtrees(tree_samples, T, device):
        """
        Partitions each tree sample's curves into subtrees (see
        partition_curves) and pads the results to the batch.

        Returns
        -------
        subtree_of : torch.Tensor
            Shape (B, T) long. Subtree of each token, -1 for the root and
            padding.
        roots : torch.Tensor
            Shape (B, S_max) long. Root-adjacent curve token of each subtree,
            -1 padded.
        """
        parts = [partition_curves(ts.parents) for ts in tree_samples]
        B, S = len(parts), max(len(roots) for _, roots in parts)
        subtree_of = np.full((B, T), -1, dtype=np.int64)
        roots = np.full((B, S), -1, dtype=np.int64)
        for b, (sub, r) in enumerate(parts):
            subtree_of[b, :len(sub)] = sub
            roots[b, :len(r)] = r
        return torch.from_numpy(subtree_of).to(device), torch.from_numpy(roots).to(device)

    def forward(self, tree_samples):
        return self.encode(tree_samples)

    def save(self, path):
        torch.save(
            {"config": self.config, "state_dict": self.state_dict()}, path
        )

    @classmethod
    def load(cls, path, map_location=None):
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        return model


class ArboristEncoder(nn.Module):
    """
    Arborist as an embedding module: encodes a batch of TreeSamples and
    reads out one vector per tree sample, for use as the morphology branch of a
    downstream model.

    Parameters
    ----------
    curve_latent_dim : int, optional
        Arborist latent dimension; see Arborist. Default is 64.
    **arborist_kwargs
        Forwarded to Arborist.
    """

    def __init__(self, curve_latent_dim=64, **arborist_kwargs):
        super().__init__()
        self.config = {"curve_latent_dim": curve_latent_dim, **arborist_kwargs}
        self.embed_dim = curve_latent_dim
        self.arborist = Arborist(curve_latent_dim=curve_latent_dim, **arborist_kwargs)

    @torch._dynamo.disable
    def forward(self, tree_samples):
        """
        Parameters
        ----------
        tree_samples : List[TreeSample]
            Batch of tree samples, as returned by collate_trees.

        Returns
        -------
        torch.Tensor
            Shape (B, embed_dim), on this module's device.
        """
        with torch.amp.autocast("cuda", enabled=False):
            z_tree, _, _ = self.arborist.encode(tree_samples)
        return z_tree

    def save(self, path):
        torch.save(
            {"config": self.config, "state_dict": self.state_dict()}, path
        )

    @classmethod
    def load(cls, path, map_location=None):
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        return model
