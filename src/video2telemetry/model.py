"""Compact causal flow-to-telemetry regression network."""

import torch
from torch import nn


class FlowGRU(nn.Module):
    def __init__(self, hidden_size=128, layers=2, dropout=0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten(),
            nn.Linear(128 * 2 * 4, 128), nn.ReLU())
        self.gru = nn.GRU(128, hidden_size, layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.speed = nn.Linear(hidden_size, 1)
        self.acceleration = nn.Linear(hidden_size, 3)
        self.angular_rate = nn.Linear(hidden_size, 3)

    def forward(self, flow):
        if flow.ndim != 5 or flow.shape[2] != 2 or flow.shape[1] < 1:
            raise ValueError("Expected flow of shape batch, time, 2, height, width")
        batch, steps, channels, height, width = flow.shape
        features = self.encoder(flow.reshape(batch * steps, channels, height, width))
        temporal, _ = self.gru(features.reshape(batch, steps, -1))
        latest = temporal[:, -1]
        return torch.cat((self.speed(latest), self.acceleration(latest), self.angular_rate(latest)), dim=1)
