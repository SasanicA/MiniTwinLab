"""Temporal transformer over the visit sequence.

This is the middle model. It does understand time and ordering, which the baseline
does not, but its idea of fusion is blunt: at each visit it just concatenates all
the modalities into one long vector (with presence flags so it knows what is
missing) and projects that to the model width. A transformer then reads the
sequence of visits, and a learned attention pool turns it into a single vector for
the prediction.

The contrast with the cross-attention model is the whole point. Here the
modalities are mixed before the model ever sees them. There, each modality stays a
separate token and the model decides how to combine them.
"""

from __future__ import annotations

from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from minitwin.data.synthetic_generator import CONTINUOUS_MODALITIES, MODALITY_ORDER
from minitwin.models.utils import AttentionPool, Time2Vec, TransformerEncoder


class TemporalTransformer(nn.Module):
    def __init__(self, meta: Dict, d_model: int, n_heads: int, n_layers: int, dropout: float):
        super().__init__()
        mods = meta["modalities"]
        self.cardinality = mods["genomics"]["cardinality"]
        self.n_fields = mods["genomics"]["n_fields"]
        self.vocab_size = mods["text"]["vocab_size"]

        cont_dim = sum(mods[m]["dim"] for m in CONTINUOUS_MODALITIES)
        genomics_onehot = self.n_fields * self.cardinality
        n_presence_flags = len(MODALITY_ORDER)
        in_dim = cont_dim + genomics_onehot + self.vocab_size + n_presence_flags

        self.input_proj = nn.Linear(in_dim, d_model)
        self.time = Time2Vec(d_model)
        self.encoder = TransformerEncoder(d_model, n_heads, n_layers, dropout)
        self.pool = AttentionPool(d_model)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, 1)

    def _assemble_visit_features(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Build the per-visit input vector by concatenating every modality."""
        parts = [batch[m] for m in CONTINUOUS_MODALITIES]

        genomics = batch["genomics"].clamp(0, self.cardinality - 1)
        gen_oh = F.one_hot(genomics, self.cardinality).float()  # (B, T, n_fields, card)
        gen_oh = gen_oh.reshape(gen_oh.size(0), gen_oh.size(1), -1)
        # Zero the genotype where it was not measured so missing != "all category 0".
        gen_oh = gen_oh * batch["genomics_present"].unsqueeze(-1)
        parts.append(gen_oh)

        parts.append(torch.log1p(batch["text"]))

        flags = torch.stack([batch[f"{m}_present"] for m in MODALITY_ORDER], dim=-1)
        parts.append(flags)

        return torch.cat(parts, dim=-1)

    def forward(
        self, batch: Dict[str, torch.Tensor], return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        x = self._assemble_visit_features(batch)
        h = self.input_proj(x) + self.time(batch["times"])

        visit_mask = batch["visit_mask"]
        key_padding_mask = visit_mask == 0  # True = ignore padded visits
        encoded, attn = self.encoder(h, key_padding_mask=key_padding_mask)

        pooled, pool_weights = self.pool(encoded, visit_mask)
        logit = self.head(self.dropout(pooled)).squeeze(-1)

        if return_attention:
            info = {
                "visit_importance": pool_weights,  # (B, T) from the attention pool
                "encoder_attention": attn,
                "visit_mask": visit_mask,
            }
            return logit, info
        return logit
