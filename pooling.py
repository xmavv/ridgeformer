"""Learnable token pooling for Ridgeformer Stage 2."""
import torch
import torch.nn as nn


class AttentionPool(nn.Module):
    """Softmax-weighted mean over tokens. Shared for both fingerprint halves."""

    def __init__(self, dim=1024):
        super().__init__()
        self.score = nn.Linear(dim, 1)
        nn.init.xavier_uniform_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, tokens):
        """
        Args:
            tokens: [B, T, D]
        Returns:
            pooled: [B, D]
            weights: [B, T, 1]
        """
        weights = torch.softmax(self.score(tokens), dim=1)
        pooled = (weights * tokens).sum(dim=1)
        return pooled, weights
