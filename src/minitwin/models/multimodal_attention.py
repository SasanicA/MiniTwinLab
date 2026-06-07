"""Multimodal cross-attention model.

This is the model the whole repo is really about. Instead of mashing the
modalities together at each visit, it keeps every (visit, modality) pair as its
own token. Each token carries three things: the encoded modality value, an
embedding that says which modality it is, and a time embedding that says when the
visit happened. A single CLS token sits in front and reads from all of them
through self-attention, and its final state drives the prediction.

Two things fall out of this design for free:

- Missing modalities are easy. A token that was never measured is just left out of
  the attention with a padding mask. There is no fake zero standing in for it.
- Explanations are natural. The attention from CLS back to the tokens tells you
  which modalities and which visits the model leaned on.

There is also an optional self-supervised pretraining objective
(:meth:`forward_pretrain`): randomly hide some of the observed tokens and ask the
model to reconstruct them. It is a small nod to how multimodal foundation models
are usually pretrained before being fine-tuned on a downstream label.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from minitwin.data.synthetic_generator import CONTINUOUS_MODALITIES, MODALITY_ORDER
from minitwin.models.encoders import build_modality_encoders
from minitwin.models.utils import Time2Vec, TransformerEncoder


class MultimodalCrossAttention(nn.Module):
    def __init__(self, meta: Dict, d_model: int, n_heads: int, n_layers: int, dropout: float):
        super().__init__()
        self.meta = meta
        self.d_model = d_model
        self.n_modalities = len(MODALITY_ORDER)
        self._cls_id = self.n_modalities  # the CLS token gets its own modality id

        self.encoders = build_modality_encoders(meta, d_model, dropout)
        self.modality_emb = nn.Embedding(self.n_modalities + 1, d_model)
        self.time = Time2Vec(d_model)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.encoder = TransformerEncoder(d_model, n_heads, n_layers, dropout)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, 1)

        # Pieces used only for the optional masked-token pretraining.
        mods = meta["modalities"]
        self.mask_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.decoders = nn.ModuleDict()
        for m in CONTINUOUS_MODALITIES:
            self.decoders[m] = nn.Linear(d_model, mods[m]["dim"])
        self.decoders["genomics"] = nn.Linear(
            d_model, mods["genomics"]["n_fields"] * mods["genomics"]["cardinality"]
        )
        self.decoders["text"] = nn.Linear(d_model, mods["text"]["vocab_size"])

    # -- token construction ------------------------------------------------------

    def _encode_modalities(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Run each modality encoder once over the whole batch."""
        enc: Dict[str, torch.Tensor] = {}
        for m in CONTINUOUS_MODALITIES:
            enc[m] = self.encoders[m](batch[m])
        enc["genomics"] = self.encoders["genomics"](batch["genomics"])
        enc["text"] = self.encoders["text"](batch["text"])
        return enc

    def _build_tokens(
        self,
        batch: Dict[str, torch.Tensor],
        enc: Dict[str, torch.Tensor],
        mask_flags: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Lay the tokens out into a dense (B, 1 + T*M, d) tensor.

        Slot 0 is the CLS token. Slot ``1 + t*M + m`` holds modality ``m`` at visit
        ``t``. Absent slots are filled with zeros and flagged in the padding mask so
        the attention ignores them.
        """
        visit_mask = batch["visit_mask"]
        B, T = visit_mask.shape
        M = self.n_modalities
        d = self.d_model
        device = visit_mask.device
        L = 1 + T * M

        tokens = torch.zeros(B, L, d, device=device)
        key_padding_mask = torch.ones(B, L, dtype=torch.bool, device=device)  # True = ignore

        time_emb = self.time(batch["times"])  # (B, T, d)

        for m_idx, name in enumerate(MODALITY_ORDER):
            present = (batch[f"{name}_present"] * visit_mask).bool()  # (B, T)
            mod_id = torch.full((B, T), m_idx, dtype=torch.long, device=device)
            token = enc[name] + self.modality_emb(mod_id) + time_emb

            if mask_flags is not None and name in mask_flags:
                # Replace masked tokens' content with the mask embedding, but keep
                # the modality and time embeddings so the model knows what and when
                # it is being asked to reconstruct.
                mf = mask_flags[name].unsqueeze(-1).float()
                masked_token = self.mask_emb + self.modality_emb(mod_id) + time_emb
                token = mf * masked_token + (1.0 - mf) * token

            slots = 1 + (torch.arange(T, device=device) * M + m_idx)
            tokens[:, slots, :] = token
            key_padding_mask[:, slots] = ~present

        cls_token = (
            self.cls.expand(B, 1, d)
            + self.modality_emb(torch.full((B, 1), self._cls_id, dtype=torch.long, device=device))
            + self.time(torch.zeros(B, 1, device=device))
        )
        tokens[:, 0:1, :] = cls_token
        key_padding_mask[:, 0] = False  # CLS is always attended to

        return tokens, key_padding_mask

    # -- forward passes ----------------------------------------------------------

    def forward(
        self, batch: Dict[str, torch.Tensor], return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        enc = self._encode_modalities(batch)
        tokens, key_padding_mask = self._build_tokens(batch, enc)
        out, attn = self.encoder(tokens, key_padding_mask=key_padding_mask)
        cls = out[:, 0]
        logit = self.head(self.dropout(cls)).squeeze(-1)

        if not return_attention:
            return logit

        B, T = batch["visit_mask"].shape
        M = self.n_modalities
        # Attention from CLS (row 0) to every other token, reshaped back to (visit, modality).
        cls_attn = attn[:, 0, 1:].reshape(B, T, M)
        present_all = (
            torch.stack([batch[f"{n}_present"] for n in MODALITY_ORDER], dim=-1)
            * batch["visit_mask"].unsqueeze(-1)
        )
        cls_attn = cls_attn * present_all
        info = {
            "modality_importance": cls_attn.sum(dim=1),  # (B, M)
            "visit_importance": cls_attn.sum(dim=2),  # (B, T)
            "token_attention": cls_attn,  # (B, T, M)
            "visit_mask": batch["visit_mask"],
        }
        return logit, info

    def forward_pretrain(
        self,
        batch: Dict[str, torch.Tensor],
        mask_ratio: float,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Masked-token reconstruction loss for self-supervised pretraining.

        We hide a fraction of the observed tokens, run the encoder, and ask small
        per-modality decoders to recover the original values from the masked slots.
        Continuous modalities and text use mean squared error, genomics uses
        cross-entropy over its categories.
        """
        visit_mask = batch["visit_mask"]
        B, T = visit_mask.shape
        M = self.n_modalities
        device = visit_mask.device

        enc = self._encode_modalities(batch)

        mask_flags: Dict[str, torch.Tensor] = {}
        for name in MODALITY_ORDER:
            present = (batch[f"{name}_present"] * visit_mask).bool()
            rand = torch.rand(B, T, device=device, generator=generator)
            mask_flags[name] = present & (rand < mask_ratio)

        tokens, key_padding_mask = self._build_tokens(batch, enc, mask_flags=mask_flags)
        out, _ = self.encoder(tokens, key_padding_mask=key_padding_mask)

        loss = torch.zeros((), device=device)
        n_terms = 0
        for m_idx, name in enumerate(MODALITY_ORDER):
            masked = mask_flags[name]
            if masked.sum() == 0:
                continue
            slots = 1 + (torch.arange(T, device=device) * M + m_idx)
            slot_out = out[:, slots, :]  # (B, T, d)

            if name in CONTINUOUS_MODALITIES:
                pred = self.decoders[name](slot_out)
                target = batch[name]
                diff = (pred - target)[masked]
                loss = loss + (diff ** 2).mean()
                n_terms += 1
            elif name == "genomics":
                card = self.meta["modalities"]["genomics"]["cardinality"]
                nf = self.meta["modalities"]["genomics"]["n_fields"]
                logits = self.decoders[name](slot_out).reshape(B, T, nf, card)
                target = batch["genomics"].clamp(0, card - 1)
                loss = loss + F.cross_entropy(
                    logits[masked].reshape(-1, card), target[masked].reshape(-1)
                )
                n_terms += 1
            elif name == "text":
                pred = self.decoders[name](slot_out)
                target = torch.log1p(batch["text"])
                diff = (pred - target)[masked]
                loss = loss + (diff ** 2).mean()
                n_terms += 1

        if n_terms > 0:
            loss = loss / n_terms
        return loss
