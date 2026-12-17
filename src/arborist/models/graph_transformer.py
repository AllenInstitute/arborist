"""
Created on Mon Aug 6 17:00:00 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Transformers over curve embeddings, one token per curve plus the root, for a
padded batch of trees. GraphTransformer attends over all tokens of a tree;
SubtreeGraphTransformer attends within each subtree, then between the
subtrees and the root.

"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from arborist.models.positional_encoding import GlobalPE, RelativePE


def _pairwise_rel(row, anc):
    """Derives (rel_hops, rel_cable), each (..., n, n, 2), from distal vals."""
    up = row.unsqueeze(-2) - anc
    down = row.unsqueeze(-3) - anc
    return (
        torch.stack([up[..., 0], down[..., 0]], dim=-1),
        torch.stack([up[..., 1], down[..., 1]], dim=-1),
    )


class GraphTransformer(nn.Module):
    """Transformer over curve embeddings with global and relative tree PEs."""

    def __init__(
        self,
        latent_dim,
        d_ff=128,
        dropout=0.1,
        geom_scale=10.0,
        n_heads=4,
        n_layers=3,
    ):
        """Instantiates a GraphTransformer."""
        super().__init__()
        self.n_heads = n_heads
        self.global_pe = GlobalPE(latent_dim, geom_scale=geom_scale)
        self.relative_pe = RelativePE(n_heads, geom_scale=geom_scale)
        self.layers = nn.ModuleList([
            GraphTransformerLayer(latent_dim, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, x, positions, padding, return_curves=True):
        """Attends over all tokens; returns (B, T, d) or root (B, d)."""
        x = x + self.global_pe(
            positions.endpoints, positions.prox_hops, positions.prox_cable
        )
        distal = torch.stack(
            [positions.distal_hops, positions.distal_cable], dim=-1
        )
        b = torch.arange(x.shape[0], device=x.device)[:, None, None]
        rel_hops, rel_cable = _pairwise_rel(
            distal, distal[b, positions.lca.long()]
        )
        attn_bias = mask_keys(
            self.relative_pe(positions.distal_xyz, rel_hops, rel_cable),
            padding,
        )
        for layer in self.layers:
            x = layer(x, attn_bias)
        return self.norm(x) if return_curves else self.norm(x[:, 0])


class MultiheadSelfAttention(nn.Module):
    """Fused QKV multi-head self-attention with 4D additive bias via SDPA."""

    def __init__(self, latent_dim, n_heads, dropout=0.1):
        """Instantiates a MultiheadSelfAttention layer."""
        super().__init__()
        if latent_dim % n_heads != 0:
            raise ValueError(
                f"latent_dim ({latent_dim}) must be divisible by "
                f"n_heads ({n_heads})"
            )
        self.n_heads = n_heads
        self.head_dim = latent_dim // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(latent_dim, 3 * latent_dim)
        self.out_proj = nn.Linear(latent_dim, latent_dim)

    def forward(self, x, attn_bias):
        """Applies self-attention with 4D additive bias (B, H, n, n)."""
        B, n, d = x.shape
        qkv = self.qkv(x).view(B, n, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        h = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias.to(q.dtype),
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out_proj(h.transpose(1, 2).reshape(B, n, d))


class GraphTransformerLayer(nn.Module):
    """Pre-norm self-attention + FFN block over (B, n, d) tokens."""

    def __init__(self, latent_dim, n_heads, d_ff, dropout=0.1):
        """Instantiates a GraphTransformerLayer."""
        super().__init__()
        self.attn = MultiheadSelfAttention(
            latent_dim, n_heads, dropout=dropout
        )
        self.ff = nn.Sequential(
            nn.Linear(latent_dim, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, latent_dim),
        )
        self.norm1 = nn.LayerNorm(latent_dim)
        self.norm2 = nn.LayerNorm(latent_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_bias):
        """Applies pre-norm attention and feed-forward residuals."""
        x = x + self.dropout(self.attn(self.norm1(x), attn_bias))
        return x + self.dropout(self.ff(self.norm2(x)))


def mask_keys(attn_bias, padding):
    """Masks padded keys in a (B, H, n, n) attention bias with -inf."""
    return attn_bias.masked_fill(padding[:, None, None, :], float("-inf"))


def partition_curves(parents):
    """Partitions curve tokens into root subtrees, returning (sub, roots)."""
    T = len(parents)
    root = np.arange(T)
    for k in range(1, T):
        if parents[k] > 0:
            root[k] = root[parents[k]]
    roots = np.unique(root[1:])
    subtree_of = np.full(T, -1, dtype=np.int64)
    subtree_of[1:] = np.searchsorted(roots, root[1:])
    return subtree_of, roots


@dataclass
class SubtreeBatch:
    """Packed root subtrees and local LCA tables (avoids O(B * T^2))."""

    roots: torch.Tensor       # (B, S) long, -1 padded
    tree_of: torch.Tensor     # (N,) long
    members: torch.Tensor     # (N, m) long
    member_pad: torch.Tensor  # (N, m) bool
    local_lca: torch.Tensor   # (N, m + 1, m + 1) int16/int32

    @classmethod
    def from_samples(cls, tree_samples, T, device):
        """Packs every tree's root subtrees and local LCA tables on device."""
        B = len(tree_samples)
        lca_dtype = np.int16 if T <= np.iinfo(np.int16).max else np.int32
        tree_roots, subtrees = [], []
        for b, ts in enumerate(tree_samples):
            subtree_of, sub_roots = partition_curves(ts.parents)
            tree_roots.append(sub_roots)
            if len(sub_roots) == 0:
                continue
            order = np.argsort(subtree_of[1:], kind="stable")
            counts = np.bincount(subtree_of[1:], minlength=len(sub_roots))
            groups = np.split(order + 1, np.cumsum(counts)[:-1])
            for r, mem in zip(sub_roots, groups):
                row = np.concatenate(([r], mem))
                subtrees.append((b, mem, ts.positions.lca[np.ix_(row, row)]))

        N = len(subtrees)
        S = max((len(r) for r in tree_roots), default=0)
        m = max((len(mem) for _, mem, _ in subtrees), default=0)
        roots = np.full((B, S), -1, dtype=np.int64)
        for b, sub_roots in enumerate(tree_roots):
            roots[b, :len(sub_roots)] = sub_roots

        tree_of = np.empty(N, dtype=np.int64)
        members = np.zeros((N, m), dtype=np.int64)
        member_pad = np.ones((N, m), dtype=bool)
        local_lca = np.zeros((N, m + 1, m + 1), dtype=lca_dtype)
        for idx, (b, mem, lca_s) in enumerate(subtrees):
            k = len(mem)
            tree_of[idx] = b
            members[idx, :k] = mem
            member_pad[idx, :k] = False
            local_lca[idx, :k + 1, :k + 1] = lca_s

        return cls(
            *(
                torch.from_numpy(a).to(device)
                for a in (roots, tree_of, members, member_pad, local_lca)
            )
        )


class SubtreeGraphTransformer(GraphTransformer):
    """
    Two-stage GraphTransformer: attends within each root subtree under its own
    class token, then between subtree summaries and the root, and optionally
    broadcasts back to curve tokens.
    """

    def __init__(
        self,
        latent_dim,
        d_ff=128,
        dropout=0.1,
        geom_scale=10.0,
        n_heads=4,
        n_layers=3,
        n_local_layers=1,
        return_curves=True,
    ):
        """Instantiates a SubtreeGraphTransformer."""
        super().__init__(
            latent_dim, d_ff, dropout, geom_scale, n_heads, n_layers
        )
        self.return_curves = return_curves
        self.subtree_cls = nn.Parameter(torch.randn(latent_dim) * 0.02)
        self.local_layers = nn.ModuleList([
            GraphTransformerLayer(latent_dim, n_heads, d_ff, dropout)
            for _ in range(n_local_layers)
        ])
        self.broadcast = (
            nn.Sequential(
                nn.LayerNorm(latent_dim),
                nn.Linear(latent_dim, latent_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(latent_dim, latent_dim),
            )
            if return_curves
            else None
        )

    def forward(self, x, positions, subtrees, return_curves=None):
        """Runs within-subtree, root-subtree, and optional broadcast stages."""
        want_curves = (
            self.return_curves if return_curves is None else return_curves
        )
        B, T, d = x.shape
        pe = self.global_pe(
            positions.endpoints, positions.prox_hops, positions.prox_cable
        )
        x = x + pe
        anchors = positions.distal_xyz
        distal = torch.stack(
            [positions.distal_hops, positions.distal_cable], dim=-1
        )

        # Stage 1: attend within each subtree using only within-subtree pairs
        has_subtree = subtrees.roots >= 0
        root_local = subtrees.roots[has_subtree]
        local = torch.cat([root_local[:, None], subtrees.members], dim=1)
        row_pad = torch.cat(
            [subtrees.member_pad[:, :1] & False, subtrees.member_pad], dim=1
        )
        h = x[subtrees.tree_of[:, None], local]
        h[:, 0] = self.subtree_cls + pe[subtrees.tree_of, root_local]
        local_hops, local_cable = _pairwise_rel(
            distal[subtrees.tree_of[:, None], local],
            distal[subtrees.tree_of[:, None, None], subtrees.local_lca.long()],
        )
        local_bias = mask_keys(
            self.relative_pe(
                anchors[subtrees.tree_of[:, None], local],
                local_hops,
                local_cable,
            ),
            row_pad,
        )
        for layer in self.local_layers:
            h = layer(h, local_bias)

        # Stage 2: attend between the root and its subtree summaries (LCA=0)
        g = x.new_zeros(B, 1 + subtrees.roots.shape[1], d)
        g[:, 0] = x[:, 0]
        g[:, 1:][has_subtree] = h[:, 0]
        g_pad = torch.cat([has_subtree[:, :1] & False, ~has_subtree], dim=1)
        sel = torch.cat(
            [subtrees.roots.new_zeros(B, 1), subtrees.roots.clamp(min=0)],
            dim=1,
        )
        trees = torch.arange(B, device=x.device)
        g_distal = distal[trees[:, None], sel]
        eye = torch.eye(sel.shape[1], dtype=g_distal.dtype, device=x.device)
        g_hops, g_cable = _pairwise_rel(
            g_distal, g_distal.unsqueeze(-2) * eye[:, :, None]
        )
        g_bias = mask_keys(
            self.relative_pe(anchors[trees[:, None], sel], g_hops, g_cable),
            g_pad,
        )
        for layer in self.layers:
            g = layer(g, g_bias)

        if not want_curves:
            return self.norm(g[:, 0])

        # Stage 3: broadcast subtree context back down to the curve tokens
        if self.broadcast is None:
            raise ValueError(
                "return_curves=True requires initializing "
                "SubtreeGraphTransformer with return_curves=True"
            )
        sub_idx, slot_idx = (~subtrees.member_pad).nonzero(as_tuple=True)
        out = x.new_zeros(B, T, d)
        out[:, 0] = g[:, 0]
        context = g[:, 1:][has_subtree][sub_idx]
        out[subtrees.tree_of[sub_idx], subtrees.members[sub_idx, slot_idx]] = (
            h[:, 1:][sub_idx, slot_idx] + self.broadcast(context)
        )
        return self.norm(out)
