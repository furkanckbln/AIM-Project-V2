from torch import nn
import torch


class FraudClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(30, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64,32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32,1)
        )

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        return self.sequential(x)