"""
Created on Wed Oct 28 12:00:00 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Positional encodings for the GraphTransformer. Because CurveEncoder embeddings
are translation invariant, tree placement, hop distance, and cable distance
enter once relative to the root (GlobalPE, anchored at proximal endpoints) and
once between token pairs (RelativePE, anchored at distal endpoints).

"""

import torch
import torch.nn as nn


def log_radial(x, scale):
    """Unit direction times log1p(r / scale) for vectors in the last dim."""
    r = x.norm(dim=-1, keepdim=True)
    return x * torch.log1p(r / scale) / r.clamp(min=1e-6)


class GlobalPE(nn.Module):
    """
    Per-token encoding relative to the root: log-radial proximal/distal xyz
    (6), log1p proximal hops (1), and log1p scaled proximal cable (1).
    """

    def __init__(self, latent_dim, geom_scale=10.0):
        """Instantiates a GlobalPE module."""
        super().__init__()
        self.geom_scale = geom_scale
        self.proj = nn.Sequential(
            nn.Linear(8, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, endpoints, hops, cable):
        """Maps endpoints, proximal hops, and proximal cable to (..., n, d)."""
        return self.proj(torch.cat([
            log_radial(endpoints, self.geom_scale).flatten(-2),
            torch.log1p(hops).unsqueeze(-1),
            torch.log1p(cable / self.geom_scale).unsqueeze(-1),
        ], dim=-1))


class RelativePE(nn.Module):
    """
    Pairwise per-head attention bias: log-radial displacement between distal
    anchors (3) plus log-compressed (upstream, downstream) hops (2) and cable
    (2) through the lowest common ancestor.
    """

    def __init__(self, n_heads, geom_scale=10.0, d_hidden=32):
        """Instantiates a RelativePE module."""
        super().__init__()
        self.geom_scale = geom_scale
        self.proj = nn.Sequential(
            nn.Linear(7, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, n_heads),
        )

    def forward(self, anchors, rel_hops, rel_cable):
        """Maps distal anchors and rel distances to (..., H, n, n) bias."""
        disp = anchors.unsqueeze(-3) - anchors.unsqueeze(-2)
        pair = torch.cat([
            log_radial(disp, self.geom_scale),
            torch.log1p(rel_hops),
            torch.log1p(rel_cable / self.geom_scale),
        ], dim=-1)
        return self.proj(pair).movedim(-1, -3)
