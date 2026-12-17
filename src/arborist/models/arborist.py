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

from arborist.data.datasets import TreePositions, collate_curves
from arborist.models.curve_transformer import CurveEncoder
from arborist.models.graph_transformer import (
    GraphTransformer,
    SubtreeBatch,
    SubtreeGraphTransformer,
)

POOLINGS = ("flat", "subtree")


class _CheckpointMixin:
    """Shared config + state_dict checkpoint serialization."""

    def save(self, path):
        """Saves model config and weights to ``path``."""
        torch.save(
            {"config": self.config, "state_dict": self.state_dict()}, path
        )

    @classmethod
    def load(cls, path, map_location=None):
        """Reconstructs a saved model from ``path``."""
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        return model


class Arborist(_CheckpointMixin, nn.Module):
    """
    End-to-end neuron morphology encoder: CurveEncoder -> GraphTransformer
    ("flat" or "subtree") -> global root embedding and optional per-curve
    embeddings.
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
        graph_kwargs = dict(
            latent_dim=curve_latent_dim,
            d_ff=graph_d_ff,
            dropout=output_dropout,
            geom_scale=graph_geom_scale,
            n_heads=graph_n_heads,
            n_layers=graph_n_layers,
        )
        if graph_pooling == "subtree":
            self.graph_transformer = SubtreeGraphTransformer(
                n_local_layers=graph_n_local_layers,
                return_curves=return_curves,
                **graph_kwargs,
            )
        else:
            self.graph_transformer = GraphTransformer(**graph_kwargs)
        self.cls_token = nn.Parameter(torch.randn(curve_latent_dim) * 0.02)

    @torch._dynamo.disable
    def encode(self, tree_samples, return_curves=None):
        """
        Encodes a batch of TreeSamples into ``(z_tree, z_curves, padding)``.
        When ``return_curves`` is False, ``z_curves`` is None and subtree
        pooling skips its curve-broadcast stage.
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

        # Pad the trees to T = 1 + n_max tokens, root (CLS) token first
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
        positions = TreePositions.collate(
            tree_samples, T, device, include_lca=not is_subtree
        )
        if is_subtree:
            subtrees = SubtreeBatch.from_samples(tree_samples, T, device)
            z_out = self.graph_transformer(
                x, positions, subtrees, return_curves=want_curves
            )
        else:
            z_out = self.graph_transformer(
                x, positions, padding, return_curves=want_curves
            )

        if not want_curves:
            return z_out, None, padding[:, 1:]
        return z_out[:, 0], z_out[:, 1:], padding[:, 1:]

    def _encode_curves(self, curves, device):
        """Encodes curves bucketed by power-of-2 segment count."""
        k = self.curve_encoder.nodes_per_token
        buckets = {}
        for idx, curve in enumerate(curves):
            n_seg = max(1, (len(curve) + k - 1) // k)
            buckets.setdefault((n_seg - 1).bit_length(), []).append(idx)

        order, outs = [], []
        for idxs in buckets.values():
            batch = curves if len(buckets) == 1 else [curves[i] for i in idxs]
            diffs, mask = collate_curves(
                batch, min_len=k, pad_multiple=k, device=device
            )
            outs.append(self.curve_encoder(diffs, mask)[0])
            order.extend(idxs)

        if len(outs) == 1:
            return outs[0]
        inv = np.empty(len(order), dtype=np.int64)
        inv[order] = np.arange(len(order))
        return torch.cat(outs, dim=0)[torch.from_numpy(inv).to(device)]

    def forward(self, tree_samples):
        """Alias for ``encode``."""
        return self.encode(tree_samples)


class ArboristEncoder(_CheckpointMixin, nn.Module):
    """Wraps Arborist to read out one root embedding (B, embed_dim)."""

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
        """Encodes a batch of TreeSamples to (B, embed_dim) float32."""
        with torch.amp.autocast("cuda", enabled=False):
            z_tree, _, _ = self.arborist.encode(
                tree_samples, return_curves=False
            )
        return z_tree
