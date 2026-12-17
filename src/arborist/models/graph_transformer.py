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
import torch.nn.functional as F

from arborist.models.positional_encoding import GlobalPE, RelativePE


def _up_down(vals, anc):
    """Stacks (upstream, downstream) distances from per-token and LCA."""
    return torch.stack(
        [vals.unsqueeze(-1) - anc, vals.unsqueeze(-2) - anc], dim=-1
    )


def _rel_from_lca(distal_hops, distal_cable, lca):
    """Derives (B, T, T, 2) (upstream, downstream) hops and cable on device."""
    idx = lca.long().flatten(1)
    h_anc = distal_hops.gather(1, idx).view_as(lca)
    c_anc = distal_cable.gather(1, idx).view_as(lca)
    return _up_down(distal_hops, h_anc), _up_down(distal_cable, c_anc)


def _subtree_rel_from_lca(
    distal_hops, distal_cable, tree_of, local, local_lca
):
    """Derives (N, m+1, m+1, 2) within-subtree (up, down) distances."""
    b_row = tree_of[:, None]
    b_mat = tree_of[:, None, None]
    lca_idx = local_lca.long()
    h_row = distal_hops[b_row, local]
    c_row = distal_cable[b_row, local]
    h_anc = distal_hops[b_mat, lca_idx]
    c_anc = distal_cable[b_mat, lca_idx]
    return _up_down(h_row, h_anc), _up_down(c_row, c_anc)


def _star_rel_distances(vals):
    """Pairwise (up, down) distances when every distinct pair shares LCA=0."""
    k = vals.shape[-1]
    off_diag = ~torch.eye(k, dtype=torch.bool, device=vals.device)
    up = vals.unsqueeze(-1).expand(-1, k, k)
    down = vals.unsqueeze(-2).expand(-1, k, k)
    return torch.stack([up, down], dim=-1) * off_diag[None, :, :, None]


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

    def forward(
        self,
        x,
        endpoints,
        hops,
        cable,
        distal_hops,
        distal_cable,
        lca,
        padding,
        return_curves=True,
    ):
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (B, T, latent_dim). Root token first, then one per curve,
            zero-padded to the largest tree.
        endpoints, hops, cable : torch.Tensor
            Per-token inputs to GlobalPE; see its forward.
        distal_hops, distal_cable : torch.Tensor
            Shape (B, T) float. Root-to-distal hops and cable per token.
        lca : torch.Tensor
            Shape (B, T, T) int. Token index of each pair's lowest common
            ancestor.
        padding : torch.Tensor
            Shape (B, T) bool, True at padded tokens.
        return_curves : bool, optional
            When False, returns only the normalized root token (B, latent_dim).

        Returns
        -------
        torch.Tensor
            Shape (B, T, latent_dim) if ``return_curves`` else (B, latent_dim).
        """
        x = x + self.global_pe(endpoints, hops, cable)
        rel_hops, rel_cable = _rel_from_lca(distal_hops, distal_cable, lca)
        attn_bias = self.relative_pe(endpoints[..., 1, :], rel_hops, rel_cable)
        attn_bias = mask_keys(attn_bias, padding)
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
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (B, n, latent_dim).
        attn_bias : torch.Tensor
            Shape (B, n_heads, n, n) float, added to attention logits.
        """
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
    """Pre-norm self-attention + FFN layer over (B, n, latent_dim) tokens."""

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
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (B, n, latent_dim).
        attn_bias : torch.Tensor
            Shape (B, n_heads, n, n) float, added to the attention logits;
            -inf masks a key.
        """
        h = self.attn(self.norm1(x), attn_bias)
        x = x + self.dropout(h)
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


def mask_keys(attn_bias, padding):
    """
    Masks padded keys in a (B, H, n, n) attention bias with -inf. Token 0 of
    each row set is never padded, so no query row is fully masked.
    """
    return attn_bias.masked_fill(padding[:, None, None, :], float("-inf"))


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


def pack_subtrees(tree_samples, T, device):
    """
    Packs every tree's root subtrees and within-subtree LCA tables into compact
    padded tensors, avoiding O(B * T^2) allocation and transfer.

    Returns
    -------
    dict
        Keys ``roots`` (B, S), ``tree_of`` (N,), ``members`` (N, m),
        ``member_pad`` (N, m), and ``local_lca`` (N, m + 1, m + 1).
    """
    B = len(tree_samples)
    lca_dtype = np.int16 if T <= np.iinfo(np.int16).max else np.int32
    tree_roots = []
    subtrees = []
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
            subtrees.append((b, mem, ts.lca[np.ix_(row, row)]))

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

    return {
        "roots": torch.from_numpy(roots).to(device),
        "tree_of": torch.from_numpy(tree_of).to(device),
        "members": torch.from_numpy(members).to(device),
        "member_pad": torch.from_numpy(member_pad).to(device),
        "local_lca": torch.from_numpy(local_lca).to(device),
    }


class SubtreeGraphTransformer(GraphTransformer):
    """
    GraphTransformer that attends within each subtree under its own class
    token, then between the subtree tokens and the root, and optionally
    broadcasts the result back to the curves.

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
    return_curves : bool, optional
        When False, omits the curve-broadcast MLP so root-only encoders carry
        no dead parameters or wasted broadcast compute. Default is True.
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

    def forward(
        self,
        x,
        endpoints,
        hops,
        cable,
        distal_hops,
        distal_cable,
        roots,
        tree_of,
        members,
        member_pad,
        local_lca,
        return_curves=None,
    ):
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (B, T, latent_dim). Root token first, then one per curve,
            zero-padded to the largest tree.
        endpoints, hops, cable : torch.Tensor
            Per-token inputs to GlobalPE; see its forward.
        distal_hops, distal_cable : torch.Tensor
            Shape (B, T) float. Root-to-distal hops and cable per token.
        roots : torch.Tensor
            Shape (B, S) long. Root-adjacent curve token of each subtree,
            -1 padded to the tree with the most subtrees.
        tree_of : torch.Tensor
            Shape (N,) long. Batch index of each subtree.
        members : torch.Tensor
            Shape (N, m) long. Local token indices of each subtree's members.
        member_pad : torch.Tensor
            Shape (N, m) bool, True at padded member slots.
        local_lca : torch.Tensor
            Shape (N, m + 1, m + 1) int. Within-subtree LCA token indices.
        return_curves : bool, optional
            Overrides ``self.return_curves`` when provided.

        Returns
        -------
        torch.Tensor
            Shape (B, T, latent_dim) if ``return_curves`` else (B, latent_dim).
        """
        want_curves = (
            self.return_curves if return_curves is None else return_curves
        )
        B, T, d = x.shape
        pe = self.global_pe(endpoints, hops, cable)
        x = x + pe
        anchors_xyz = endpoints[..., 1, :]  # (B, T, 3)

        # Stage 1: attend within each subtree using only within-subtree pairs
        has_subtree = roots >= 0  # (B, S)
        root_local = roots[has_subtree]  # (N,)
        local = torch.cat([root_local[:, None], members], dim=1)
        row_pad = torch.cat([member_pad[:, :1] & False, member_pad], dim=1)
        h = x[tree_of[:, None], local]
        h[:, 0] = self.subtree_cls + pe[tree_of, root_local]
        local_hops, local_cable = _subtree_rel_from_lca(
            distal_hops, distal_cable, tree_of, local, local_lca
        )
        local_bias = self.relative_pe(
            anchors_xyz[tree_of[:, None], local], local_hops, local_cable
        )
        local_bias = mask_keys(local_bias, row_pad)
        for layer in self.local_layers:
            h = layer(h, local_bias)
        subtrees = h[:, 0]  # (N, d)

        # Stage 2: attend between the root and its subtree summaries (LCA=0)
        g = x.new_zeros(B, 1 + roots.shape[1], d)
        g[:, 0] = x[:, 0]
        g[:, 1:][has_subtree] = subtrees
        g_pad = torch.cat([has_subtree[:, :1] & False, ~has_subtree], dim=1)
        sel = torch.cat([roots.new_zeros(B, 1), roots.clamp(min=0)], dim=1)
        trees = torch.arange(B, device=x.device)
        g_hops = _star_rel_distances(distal_hops[trees[:, None], sel])
        g_cable = _star_rel_distances(distal_cable[trees[:, None], sel])
        g_bias = self.relative_pe(
            anchors_xyz[trees[:, None], sel], g_hops, g_cable
        )
        g_bias = mask_keys(g_bias, g_pad)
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
        sub_idx, slot_idx = (~member_pad).nonzero(as_tuple=True)
        out = x.new_zeros(B, T, d)
        out[:, 0] = g[:, 0]
        context = g[:, 1:][has_subtree][sub_idx]
        out[tree_of[sub_idx], members[sub_idx, slot_idx]] = (
            h[:, 1:][sub_idx, slot_idx] + self.broadcast(context)
        )
        return self.norm(out)
