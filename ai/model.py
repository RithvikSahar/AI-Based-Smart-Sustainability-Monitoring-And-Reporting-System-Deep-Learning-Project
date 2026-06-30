"""
EcoVision AI
Deep Learning Model

Predicts Sustainability Score using
a Deep Neural Network built with PyTorch.
"""

import torch
import torch.nn as nn


class SustainabilityNet(nn.Module):
    """
    Deep Neural Network for Sustainability Score Prediction
    """

    def __init__(self, input_size=11):
        super().__init__()

        self.network = nn.Sequential(

            # Layer 1
            nn.Linear(input_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),

            # Layer 2
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.20),

            # Layer 3
            nn.Linear(64, 32),
            nn.ReLU(),

            # Layer 4
            nn.Linear(32, 16),
            nn.ReLU(),

            # Output Layer
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)


def build_model(input_size=11):
    """
    Create a new SustainabilityNet model.
    """
    return SustainabilityNet(input_size)


def count_parameters(model):
    """
    Count trainable parameters.
    """
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


if __name__ == "__main__":

    model = build_model()

    print("=" * 60)
    print("EcoVision AI - Deep Learning Model")
    print("=" * 60)

    print(model)

    print("\nTrainable Parameters:", count_parameters(model))

    sample = torch.randn(5, 11)

    output = model(sample)

    print("\nInput Shape :", sample.shape)
    print("Output Shape:", output.shape)

    print("\nModel initialized successfully.")