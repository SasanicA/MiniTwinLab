"""Small neural building blocks shared by the deep models.

I wrote my own attention and transformer block instead of using
``nn.TransformerEncoder`` for one practical reason: I want the attention weights
back so I can use them for explanations. The stock module makes that awkward, and
the code here is short enough to keep readable.

Everything here understands a ``key_padding_mask`` where True means "ignore this
position", which is the same convention PyTorch uses.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# A large negative number used to mask out attention scores before the softmax.
_NEG_INF = -1e9


class Time2Vec(nn.Module):
    """Time2Vec embedding (Kazemi et al., 2019).

    Maps a scalar time into a vector with one linear component and the rest
    periodic. It lets the model represent irregular timestamps directly instead of
    treating visits as evenly spaced steps.
    """

    def __init__(self, out_dim: int):
        super().__init__()
        if out_dim < 2:
            raise ValueError("Time2Vec needs out_dim >= 2 (one linear + at least one periodic).")
        self.w0 = nn.Parameter(torch.randn(1) * 0.01)
        self.b0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Parameter(torch.randn(out_dim - 1) * 0.01)
        self.b = nn.Parameter(torch.zeros(out_dim - 1))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t has shape (...,). We add a trailing dim and broadcast.
        t = t.unsqueeze(-1)
        linear = self.w0 * t + self.b0
        periodic = torch.sin(t * self.w + self.b)
        return torch.cat([linear, periodic], dim=-1)


class MultiHeadAttention(nn.Module):
    """Standard multi-head self-attention that also returns the attention map."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.scale = self.d_k ** -0.5
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        q = self.q(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        k = self.k(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, h, L, L)
        if key_padding_mask is not None:
            # key_padding_mask: (B, L) with True = ignore.
            mask = key_padding_mask[:, None, None, :]
            scores = scores.masked_fill(mask, _NEG_INF)
        attn = F.softmax(scores, dim=-1)
        attn = self.drop(attn)
        ctx = torch.matmul(attn, v)  # (B, h, L, d_k)
        ctx = ctx.transpose(1, 2).reshape(B, L, self.n_heads * self.d_k)
        ctx = self.out(ctx)
        # Average the attention over heads for a single interpretable map.
        return ctx, attn.mean(dim=1)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block (attention then feed-forward, both residual)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float, ff_mult: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_mult * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn = self.attn(self.norm1(x), key_padding_mask)
        x = x + self.drop(attn_out)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x, attn


class TransformerEncoder(nn.Module):
    """A stack of transformer blocks. Returns the output and the last-layer attention."""

    def __init__(self, d_model: int, n_heads: int, n_layers: int, dropout: float):
        super().__init__()
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn = None
        for block in self.blocks:
            x, attn = block(x, key_padding_mask)
        return self.norm(x), attn


class AttentionPool(nn.Module):
    """Pool a sequence into one vector using a learned query.

    This gives a weighted average over visits where the weights are learned, and
    those weights double as a per-visit importance score for explanations.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.scale = d_model ** -0.5

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, d), mask: (B, L) with 1 for real positions.
        B = x.size(0)
        q = self.query.expand(B, -1, -1)  # (B, 1, d)
        scores = torch.matmul(q, x.transpose(1, 2)).squeeze(1) * self.scale  # (B, L)
        scores = scores.masked_fill(mask == 0, _NEG_INF)
        weights = F.softmax(scores, dim=-1)  # (B, L)
        pooled = torch.matmul(weights.unsqueeze(1), x).squeeze(1)  # (B, d)
        return pooled, weights


def enable_dropout(model: nn.Module) -> None:
    """Put only the dropout layers into train mode.

    This is the trick behind Monte Carlo dropout: the rest of the model stays in
    eval mode, but dropout stays active so repeated forward passes give a spread of
    predictions we can read as uncertainty.
    """
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters, handy for the README and sanity checks."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
