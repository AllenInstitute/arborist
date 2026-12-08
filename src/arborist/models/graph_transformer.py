"""
Created on Mon Aug 6 17:00:00 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Transformers over curve embeddings, one token per curve plus the root, for a
padded batch of trees. GraphTransformer attends over all tokens of a tree;
SubtreeGraphTransformer attends within each subtree, then between the
subtrees and the root.

"""

import numpy as np
import torch
import torch.nn as nn

from arborist.models.positional_encoding import GlobalPE, RelativePE


class GraphTransformer(nn.Module):
    """
    Stack of transformer layers over curve embeddings with global and
    relative positional encodings.
    """

    def __init__(
        self,
        latent_dim,
        d_ff=128,
        dropout=0.1,
        geom_scale=10.0,
        n_heads=4,
        n_layers=3,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.global_pe = GlobalPE(latent_dim, geom_scale=geom_scale)
        self.relative_pe = RelativePE(n_heads, geom_scale=geom_scale)
        self.layers = nn.ModuleList([
            GraphTransformerLayer(latent_dim, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, x, endpoints, hops, cable, rel_hops, rel_cable, padding):
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (B, T, latent_dim). Root token first, then one per curve,
            zero-padded to the largest tree.
        endpoints, hops, cable : torch.Tensor
            Per-token inputs to GlobalPE; see its forward.
        rel_hops, rel_cable : torch.Tensor
            Pairwise inputs to RelativePE; see its forward.
        padding : torch.Tensor
            Shape (B, T) bool, True at padded tokens.

        Returns
        -------
        torch.Tensor
            Shape (B, T, latent_dim). Root output is the global tree embedding.
        """
        x = x + self.global_pe(endpoints, hops, cable)
        attn_bias = self.relative_pe(endpoints[..., 1, :], rel_hops, rel_cable)
        attn_bias = mask_keys(attn_bias, padding)
        for layer in self.layers:
            x = layer(x, attn_bias)
        return self.norm(x)


class GraphTransformerLayer(nn.Module):
    """One pre-norm self-attention + FFN layer over (B, n, latent_dim) token sets."""

    def __init__(self, latent_dim, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            latent_dim, n_heads, dropout=dropout, batch_first=True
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
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (B, n, latent_dim).
        attn_bias : torch.Tensor
            Shape (B * n_heads, n, n) float, added to the attention logits;
            -inf masks a key.
        """
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, attn_mask=attn_bias, need_weights=False)
        x = x + self.dropout(h)
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


def mask_keys(attn_bias, padding):
    """
    Masks padded keys in a (B, H, n, n) bias and flattens it to the
    (B * H, n, n) attention mask nn.MultiheadAttention takes. Token 0 of each
    row set is never padded, so no query row is fully masked.
    """
    attn_bias = attn_bias.masked_fill(padding[:, None, None, :], float("-inf"))
    return attn_bias.flatten(0, 1)


def partition_curves(parents):
    """
    Partitions the curves of a TreeSample into the subtrees under each
    root-adjacent curve.

    Parameters
    ----------
    parents : numpy.ndarray
        Shape (T,) int. Parent token of each token (see TreeSample.parents);
        parents precede their children.

    Returns
    -------
    subtree_of : numpy.ndarray
        Shape (T,) int. Subtree index of each token; -1 for the root.
    roots : numpy.ndarray
        Shape (S,) int. Token index of each subtree's root-adjacent curve.
    """
    T = len(parents)
    root = np.arange(T)
    for k in range(1, T):
        if parents[k] > 0:
            root[k] = root[parents[k]]
    roots = np.unique(root[1:])
    subtree_of = np.full(T, -1, dtype=np.int64)
    subtree_of[1:] = np.searchsorted(roots, root[1:])
    return subtree_of, roots


class SubtreeGraphTransformer(GraphTransformer):
    """
    GraphTransformer that attends within each subtree under its own class
    token, then between the subtree tokens and the root, and broadcasts the
    result back to the curves.

    Parameters
    ----------
    latent_dim : int
        Token dimension.
    d_ff : int, optional
        Feed-forward width. Default is 128.
    dropout : float, optional
        Dropout probability. Default is 0.1.
    geom_scale : float, optional
        Reference length (microns) for the positional encodings. Default is
        10.0.
    n_heads : int, optional
        Attention heads in every layer. Default is 4.
    n_layers : int, optional
        Stage-2 layers, attending between the root and the subtrees.
        Default is 3.
    n_local_layers : int, optional
        Stage-1 layers, attending within each subtree. Only the last one's
        class token is read out, so curves contextualize each other only
        when there are at least two. Default is 1.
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
    ):
        super().__init__(latent_dim, d_ff, dropout, geom_scale, n_heads, n_layers)
        self.subtree_cls = nn.Parameter(torch.randn(latent_dim) * 0.02)
        self.local_layers = nn.ModuleList([
            GraphTransformerLayer(latent_dim, n_heads, d_ff, dropout)
            for _ in range(n_local_layers)
        ])
        self.broadcast = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(
        self, x, endpoints, hops, cable, rel_hops, rel_cable, padding,
        subtree_of, roots,
    ):
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (B, T, latent_dim). Root token first, then one per curve,
            zero-padded to the largest tree.
        endpoints, hops, cable : torch.Tensor
            Per-token inputs to GlobalPE; see its forward.
        rel_hops, rel_cable : torch.Tensor
            Pairwise inputs to RelativePE; see its forward.
        padding : torch.Tensor
            Shape (B, T) bool, True at padded tokens.
        subtree_of : torch.Tensor
            Shape (B, T) long. Subtree of each token within its tree; -1 for
            the root and padding.
        roots : torch.Tensor
            Shape (B, S) long. Root-adjacent curve token of each subtree,
            -1 padded to the tree with the most subtrees.

        Returns
        -------
        torch.Tensor
            Shape (B, T, latent_dim). Root output is the global tree embedding.
        """
        B, T, _ = x.shape
        pe = self.global_pe(endpoints, hops, cable)
        x = x + pe
        bias = self.relative_pe(endpoints[..., 1, :], rel_hops, rel_cable)
        bias = bias.permute(0, 2, 3, 1)                        # (B, T, T, H)

        # Number the subtrees of the whole batch and address tokens flat
        has_subtree = roots >= 0                                # (B, S)
        tree_of, _ = has_subtree.nonzero(as_tuple=True)         # (N,)
        subtree_id = torch.full_like(roots, -1)
        subtree_id[has_subtree] = torch.arange(len(tree_of), device=x.device)
        token_subtree = torch.where(
            subtree_of >= 0, subtree_id.gather(1, subtree_of.clamp(min=0)), -1
        ).flatten()                                             # (B * T,)
        flat = x.flatten(0, 1)
        root_tokens = (tree_of * T + roots[has_subtree])        # (N,)

        # Stage 1: each subtree is a padded row led by its class token
        members, member_pad = self._pad_subtrees(token_subtree, len(tree_of))
        tokens = torch.cat([root_tokens[:, None], members], dim=1)   # (N, m+1)
        row_pad = torch.cat([member_pad[:, :1] & False, member_pad], dim=1)
        h = flat[tokens]
        h[:, 0] = self.subtree_cls + pe.flatten(0, 1)[root_tokens]
        local = tokens % T
        local_bias = bias[tree_of[:, None, None], local[:, :, None], local[:, None, :]]
        for layer in self.local_layers:
            h = layer(h, mask_keys(local_bias.permute(0, 3, 1, 2), row_pad))
        subtrees = h[:, 0]                                      # (N, d)

        # Stage 2: each root attends with its subtree class tokens
        g = x.new_zeros(B, 1 + roots.shape[1], x.shape[2])
        g[:, 0] = x[:, 0]
        g[:, 1:][has_subtree] = subtrees
        g_pad = torch.cat([has_subtree[:, :1] & False, ~has_subtree], dim=1)
        sel = torch.cat([roots.new_zeros(B, 1), roots.clamp(min=0)], dim=1)
        trees = torch.arange(B, device=x.device)
        g_bias = bias[trees[:, None, None], sel[:, :, None], sel[:, None, :]]
        g_bias = mask_keys(g_bias.permute(0, 3, 1, 2), g_pad)
        for layer in self.layers:
            g = layer(g, g_bias)

        # Broadcast subtree context back down to the curve tokens
        keep = ~member_pad
        order = members[keep]
        out = torch.zeros_like(flat)
        out[trees * T] = g[:, 0]
        context = g[:, 1:][has_subtree][token_subtree[order]]
        out[order] = h[:, 1:][keep] + self.broadcast(context)
        return self.norm(out.view(B, T, -1))

    @staticmethod
    def _pad_subtrees(token_subtree, n_subtrees):
        """
        Indexes the member tokens of each subtree into a padded (N, m) matrix
        of flat token indices, where padding slots point at token 0 and are
        flagged in the mask.

        Parameters
        ----------
        token_subtree : torch.Tensor
            Shape (B * T,) long. Batch-wide subtree of each flat token, -1 for
            roots and padding.
        n_subtrees : int
            Number of subtrees N in the batch.
        """
        order = (token_subtree >= 0).nonzero(as_tuple=True)[0]
        order = order[torch.argsort(token_subtree[order], stable=True)]
        subtree = token_subtree[order]
        counts = torch.bincount(subtree, minlength=n_subtrees)
        starts = torch.cumsum(counts, 0) - counts
        slot = torch.arange(len(order), device=order.device) - starts[subtree]
        members = order.new_zeros(n_subtrees, int(counts.max()))
        padding = torch.ones_like(members, dtype=torch.bool)
        members[subtree, slot] = order
        padding[subtree, slot] = False
        return members, padding
