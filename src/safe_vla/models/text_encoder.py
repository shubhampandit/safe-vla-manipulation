"""Deterministic natural-language tokenizer and encoder for VLA conditioning."""

from __future__ import annotations

import zlib
from collections.abc import Sequence

import torch
from torch import nn

_CORE_VOCAB: dict[str, int] = {
    "<pad>": 0,
    "pick": 1,
    "the": 2,
    "green": 3,
    "cube": 4,
    "yellow": 5,
    "block": 6,
    "and": 7,
    "place": 8,
    "it": 9,
    "on": 10,
    "blue": 11,
    "target": 12,
    "avoiding": 13,
    "red": 14,
    "obstacle": 15,
}
_VOCAB_SIZE = 256
_MAX_LEN = 16


def tokenize_instruction(instruction: str, max_len: int = _MAX_LEN) -> list[int]:
    """Deterministically tokenize an instruction string into fixed-length token IDs."""
    tokens = instruction.lower().strip().split()
    ids = [0] * max_len
    for idx, tok in enumerate(tokens[:max_len]):
        if tok in _CORE_VOCAB:
            ids[idx] = _CORE_VOCAB[tok]
        else:
            # Stable cross-platform hash into [16, _VOCAB_SIZE - 1]
            hashed = zlib.crc32(tok.encode("utf-8")) % (_VOCAB_SIZE - len(_CORE_VOCAB))
            ids[idx] = len(_CORE_VOCAB) + int(hashed)
    return ids


def encode_instruction_batch(instructions: Sequence[str], max_len: int = _MAX_LEN) -> torch.Tensor:
    """Convert a batch of instruction strings into ``(B, max_len)`` long tensor."""
    rows = [tokenize_instruction(text, max_len=max_len) for text in instructions]
    return torch.tensor(rows, dtype=torch.long)


class InstructionEncoder(nn.Module):
    """Lightweight self-attentive token encoder mapping ``(B, L)`` tokens to ``(B, text_dim)``."""

    def __init__(self, text_dim: int = 64, vocab_size: int = _VOCAB_SIZE, max_len: int = _MAX_LEN) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, text_dim, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, text_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=text_dim,
            nhead=4,
            dim_feedforward=text_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.norm = nn.LayerNorm(text_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, L)`` token indices into masked mean-pooled ``(B, text_dim)``."""
        pad_mask = token_ids == 0
        seq_len = token_ids.shape[1]
        x = self.token_emb(token_ids) + self.pos_emb[:, :seq_len, :]
        x = self.transformer(x, src_key_padding_mask=pad_mask)
        valid = (~pad_mask).float().unsqueeze(-1)
        pooled = (x * valid).sum(dim=1) / torch.clamp(valid.sum(dim=1), min=1.0)
        out: torch.Tensor = self.norm(pooled)
        return out
