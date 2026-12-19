"""
Created on Thu Dec 17 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Shared transformer building blocks (SDPA-based pre-norm GELU attention + FFN)
and checkpoint serialization used across CurveEncoder, CurveAutoencoder,
GraphTransformer, SubtreeGraphTransformer, Arborist, and ArboristEncoder.

"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseModel(nn.Module):
    """Base nn.Module with config + state_dict checkpoint serialization."""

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


def mask_keys(attn_bias, padding):
    """Masks padded keys in a (B, H, n, n) attention bias with -inf."""
    return attn_bias.masked_fill(padding[:, None, None, :], float("-inf"))


class MultiheadSelfAttention(nn.Module):
    """Fused QKV multi-head self-attention via SDPA."""

    def __init__(self, d_model, n_heads, dropout=0.1):
        """Instantiates a MultiheadSelfAttention layer."""
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, attn_mask=None):
        """
        Applies self-attention over (B, n, d_model) tokens. ``attn_mask`` may
        be None, a bool mask (True = attend), or a float additive bias
        broadcastable to (B, n_heads, n, n).
        """
        B, n, d = x.shape
        qkv = self.qkv(x).view(B, n, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if attn_mask is not None and attn_mask.is_floating_point():
            attn_mask = attn_mask.to(q.dtype)
        h = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out_proj(h.transpose(1, 2).reshape(B, n, d))


class TransformerBlock(nn.Module):
    """Pre-norm self-attention + GELU FFN block over (B, n, d) tokens."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        """Instantiates a TransformerBlock."""
        super().__init__()
        self.attn = MultiheadSelfAttention(d_model, n_heads, dropout=dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        """Applies pre-norm attention and feed-forward residuals."""
        x = x + self.dropout(self.attn(self.norm1(x), attn_mask=attn_mask))
        return x + self.dropout(self.ff(self.norm2(x)))
