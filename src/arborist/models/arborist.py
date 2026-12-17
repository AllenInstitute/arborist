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
    pack_subtrees,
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
    return_curves : bool, optional
        Whether to compute per-curve contextualized embeddings in addition to
        the root tree embedding. When False, subtree pooling omits its
        broadcast MLP so root-only encoders avoid dead parameters. Default is
        True.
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
        return_curves=True,
    ):
        """Instantiates an Arborist model."""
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
            "return_curves": return_curves,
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
                return_curves=return_curves,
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
    def encode(self, tree_samples, return_curves=None):
        """
        Encodes a batch of TreeSamples into per-curve and global tree
        embeddings. Curves are length-bucketed through the curve encoder;
        trees are then zero-padded to the largest one for the graph
        transformer.

        Parameters
        ----------
        tree_samples : List[TreeSample]
            Rooted subgraphs as returned by GraphDataset.__getitem__.
        return_curves : bool, optional
            Overrides ``self.config["return_curves"]`` when provided. When
            False, ``z_curves`` is returned as None and subtree pooling skips
            its curve-broadcast stage.

        Returns
        -------
        z_tree : torch.Tensor
            Shape (B, curve_latent_dim) — global tree embedding from the root
            token after graph contextualization.
        z_curves : torch.Tensor or None
            Shape (B, n_max, curve_latent_dim) when ``return_curves`` is True,
            else None.
        padding : torch.Tensor
            Shape (B, n_max) bool, True at padded curves.
        """
        want_curves = (
            self.config["return_curves"]
            if return_curves is None
            else return_curves
        )
        device = next(self.parameters()).device
        d = self.config["curve_latent_dim"]
        n_curves = [len(ts.curves) for ts in tree_samples]
        B, n_max = len(tree_samples), max(n_curves)
        if n_max == 0:
            z_curves = (
                torch.zeros(B, 1, d, device=device) if want_curves else None
            )
            return (
                torch.zeros(B, d, device=device),
                z_curves,
                torch.ones(B, 1, dtype=torch.bool, device=device),
            )

        # Embed every curve of the batch, bucketed by segment count
        curves = [c for ts in tree_samples for c in ts.curves]
        z = self._encode_curves(curves, device)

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

        is_subtree = self.config["graph_pooling"] == "subtree"
        positions = self._pad_positions(
            tree_samples, T, device, include_lca=not is_subtree
        )
        if is_subtree:
            subtrees = pack_subtrees(tree_samples, T, device)
            z_out = self.graph_transformer(
                x, return_curves=want_curves, **positions, **subtrees
            )
        else:
            z_out = self.graph_transformer(
                x, padding=padding, return_curves=want_curves, **positions
            )

        if not want_curves:
            return z_out, None, padding[:, 1:]
        return z_out[:, 0], z_out[:, 1:], padding[:, 1:]

    def _encode_curves(self, curves, device):
        """
        Encodes all curves of a batch, grouping them into power-of-2 segment
        buckets so short curves do not pay O(L_max^2) attention against long
        axons. Preserves original curve order.
        """
        k = self.curve_encoder.nodes_per_token
        buckets = {}
        for idx, curve in enumerate(curves):
            n_seg = max(1, (len(curve) + k - 1) // k)
            buckets.setdefault((n_seg - 1).bit_length(), []).append(idx)

        if len(buckets) == 1:
            diffs, mask = collate_curves(
                curves, min_len=k, pad_multiple=k, device=device
            )
            z, _ = self.curve_encoder(diffs, mask)
            return z

        order, outs = [], []
        for idxs in buckets.values():
            diffs, mask = collate_curves(
                [curves[i] for i in idxs],
                min_len=k,
                pad_multiple=k,
                device=device,
            )
            z_bucket, _ = self.curve_encoder(diffs, mask)
            order.extend(idxs)
            outs.append(z_bucket)

        inv = np.empty(len(order), dtype=np.int64)
        inv[order] = np.arange(len(order))
        return torch.cat(outs, dim=0)[torch.from_numpy(inv).to(device)]

    @staticmethod
    def _pad_positions(tree_samples, T, device, include_lca=True):
        """Zero-pads the positional arrays of the tree samples to T tokens."""
        B = len(tree_samples)
        arrays = {
            "endpoints": np.zeros((B, T, 2, 3), dtype=np.float32),
            "hops": np.zeros((B, T), dtype=np.float32),
            "cable": np.zeros((B, T), dtype=np.float32),
            "distal_hops": np.zeros((B, T), dtype=np.float32),
            "distal_cable": np.zeros((B, T), dtype=np.float32),
        }
        if include_lca:
            lca_dtype = (
                np.int16 if T <= np.iinfo(np.int16).max else np.int32
            )
            arrays["lca"] = np.zeros((B, T, T), dtype=lca_dtype)
        for b, ts in enumerate(tree_samples):
            n = 1 + len(ts.curves)
            arrays["endpoints"][b, :n] = ts.endpoints
            arrays["hops"][b, :n] = ts.hops
            arrays["cable"][b, :n] = ts.cable
            arrays["distal_hops"][b, :n] = ts.distal_hops
            arrays["distal_cable"][b, :n] = ts.distal_cable
            if include_lca:
                arrays["lca"][b, :n, :n] = ts.lca
        return {k: torch.from_numpy(v).to(device) for k, v in arrays.items()}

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
        """Instantiates an ArboristEncoder."""
        super().__init__()
        self.config = {"curve_latent_dim": curve_latent_dim, **arborist_kwargs}
        self.embed_dim = curve_latent_dim
        self.arborist = Arborist(
            curve_latent_dim=curve_latent_dim,
            **{"return_curves": False, **arborist_kwargs},
        )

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
            z_tree, _, _ = self.arborist.encode(
                tree_samples, return_curves=False
            )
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
