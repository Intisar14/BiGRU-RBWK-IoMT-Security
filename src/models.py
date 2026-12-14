"""PyTorch BiGRU/RBWK model and baseline neural architectures for IoMT intrusion detection."""

from __future__ import annotations

import torch
import torch.nn as nn


class BiGRURBWKClassifier(nn.Module):
    """Bidirectional GRU classifier optimized by RBWK.

    Architecture matches Proposed Methodology Section 3.8 & Section 4:
    - Stacked 2-layer Bidirectional GRU (forward + backward GRU)
    - Average pooling (xi) and max pooling (phi) concatenated into [xi; phi]
    - Feed-forward layer with dropout=0.5 and linear/softmax output
    """

    def __init__(
        self,
        input_dim: int,
        hidden_units: int,
        num_classes: int,
        num_layers: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_units = hidden_units
        self.num_classes = num_classes
        self.num_layers = num_layers

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_units,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        # Concatenate mean-pooled (2*H) and max-pooled (2*H) temporal representations
        self.fc = nn.Linear(hidden_units * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_dim)
        rho, _ = self.gru(x)  # (batch, seq_len, 2 * hidden_units)
        xi = torch.mean(rho, dim=1)  # Eq. 14: row-wise average
        phi, _ = torch.max(rho, dim=1)  # Eq. 15: row-wise max
        fused = torch.cat([xi, phi], dim=-1)  # Eq. 20: concatenation
        return self.fc(self.dropout(fused))


class LSTMClassifier(nn.Module):
    """Baseline LSTM model for Table 12 comparison."""

    def __init__(self, input_dim: int, hidden_units: int, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_units,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_units, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(self.dropout(out[:, -1, :]))


class CNN1DClassifier(nn.Module):
    """Baseline 1D-CNN model for Table 12 comparison."""

    def __init__(self, seq_len: int, input_dim: int, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=min(3, seq_len), padding=1 if seq_len >= 2 else 0),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=min(3, seq_len), padding=1 if seq_len >= 2 else 0),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D) -> (B, D, L)
        feat = self.conv(x.transpose(1, 2)).squeeze(-1)
        return self.fc(self.dropout(feat))


class AutoencoderClassifier(nn.Module):
    """Baseline Autoencoder-based classifier for Table 12 comparison."""

    def __init__(self, flat_dim: int, num_classes: int, latent_dim: int = 16) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(flat_dim, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, flat_dim),
        )
        self.classifier = nn.Linear(latent_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(x.size(0), -1)
        z = self.encoder(flat)
        return self.classifier(z)

    def reconstruct_and_classify(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = x.reshape(x.size(0), -1)
        z = self.encoder(flat)
        recon = self.decoder(z)
        logits = self.classifier(z)
        return recon, logits


class CNNLSTMHybridClassifier(nn.Module):
    """Baseline CNN-LSTM Hybrid model for Table 12 comparison."""

    def __init__(self, seq_len: int, input_dim: int, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=min(3, seq_len), padding=1 if seq_len >= 2 else 0),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(input_size=64, hidden_size=64, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(c)
        return self.fc(self.dropout(out[:, -1, :]))


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
