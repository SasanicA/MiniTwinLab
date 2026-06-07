"""Encoders that map each modality into a shared embedding space.

Every modality looks different on the way in (continuous vectors, integer
genotypes, word counts), but the fusion model wants them all as ``d_model`` sized
tokens. These small encoders do that translation. They are deliberately simple:
the interesting part is how the tokens get combined, not how each one is encoded.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from minitwin.data.synthetic_generator import CONTINUOUS_MODALITIES


class ContinuousEncoder(nn.Module):
    """A two-layer MLP for a continuous modality vector."""

    def __init__(self, in_dim: int, d_model: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GenomicsEncoder(nn.Module):
    """Embed the categorical genotype.

    Each field has its own slice of an embedding table (via an index offset), the
    field embeddings are summed, and a small MLP mixes them. Missing genomics is
    handled by the caller through the present mask, so here we just embed whatever
    integers we are given.
    """

    def __init__(self, n_fields: int, cardinality: int, d_model: int, dropout: float, embed_dim: int = 16):
        super().__init__()
        self.n_fields = n_fields
        self.cardinality = cardinality
        self.embed = nn.Embedding(n_fields * cardinality, embed_dim)
        # Offsets so field f uses rows [f*cardinality, (f+1)*cardinality).
        offsets = torch.arange(n_fields) * cardinality
        self.register_buffer("offsets", offsets, persistent=False)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, n_fields) long. Clamp to be safe against bad inputs.
        x = x.clamp(0, self.cardinality - 1)
        idx = x + self.offsets.view(1, 1, -1)
        emb = self.embed(idx).sum(dim=2)  # (B, T, embed_dim)
        return self.net(emb)


class TextEncoder(nn.Module):
    """Encode a bag-of-words count vector.

    log1p keeps repeated words from dominating, then a small MLP maps the vocab
    sized vector to the shared embedding size. This is basically a learned
    bag-of-embeddings.
    """

    def __init__(self, vocab_size: int, d_model: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vocab_size, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(torch.log1p(x))


def build_modality_encoders(meta: Dict, d_model: int, dropout: float) -> nn.ModuleDict:
    """Make one encoder per modality, keyed by modality name."""
    mods = meta["modalities"]
    encoders: Dict[str, nn.Module] = {}
    for name in CONTINUOUS_MODALITIES:
        encoders[name] = ContinuousEncoder(mods[name]["dim"], d_model, dropout)
    encoders["genomics"] = GenomicsEncoder(
        mods["genomics"]["n_fields"], mods["genomics"]["cardinality"], d_model, dropout
    )
    encoders["text"] = TextEncoder(mods["text"]["vocab_size"], d_model, dropout)
    return nn.ModuleDict(encoders)
