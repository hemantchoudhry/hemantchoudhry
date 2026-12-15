"""Compact character-level convolutional classifier."""
import torch
from torch import nn


class CharacterCNN(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int, embedding_dim: int = 64,
                 channels: int = 128, dropout: float = 0.35, padding_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, channels, kernel_size=k, padding=k // 2)
            for k in (3, 5, 7)
        ])
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels * len(self.convs), num_classes)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(token_ids).transpose(1, 2)
        valid_positions = token_ids.ne(0).unsqueeze(1)
        pooled = []
        for conv in self.convs:
            features = self.activation(conv(embedded))
            # Exclude padded sequence positions from global max pooling.
            features = features.masked_fill(~valid_positions, torch.finfo(features.dtype).min)
            pooled.append(torch.amax(features, dim=2))
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))
