from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class TransformerNSPConfig:
    vocab_size: int = 128
    max_seq_len: int = 64

    d_model: int = 256
    nhead: int = 8
    num_layers: int = 4
    dim_feedforward: int = 1024
    dropout: float = 0.1


class TransformerNSP(nn.Module):
    """Causal Transformer encoder for next-state prediction."""

    def __init__(self, cfg: TransformerNSPConfig):
        super().__init__()
        self.cfg = cfg

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.num_layers)
        self.ln = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    @staticmethod
    def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        # True means masked out
        return torch.triu(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T) token ids -> logits: (B, T, vocab_size)."""
        if x.ndim != 2:
            raise ValueError("x must be (B, T)")
        bsz, seq_len = x.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(f"seq_len {seq_len} > max_seq_len {self.cfg.max_seq_len}")

        device = x.device
        pos = torch.arange(seq_len, device=device)
        h = self.token_emb(x) + self.pos_emb(pos)[None, :, :]

        attn_mask = self._causal_mask(seq_len, device)
        h = self.encoder(h, mask=attn_mask)
        h = self.ln(h)
        logits = self.head(h)
        return logits

    @torch.no_grad()
    def predict_next(self, context: torch.Tensor) -> torch.Tensor:
        """context: (B, T) -> next token id predicted from last position."""
        logits = self.forward(context)
        last = logits[:, -1, :]
        return torch.argmax(last, dim=-1)
