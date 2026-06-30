"""
EcoVision AI
Model Training Script
"""

import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ai.dataset import create_dataloaders
from ai.model import build_model

MODEL_PATH = "models/sustainability_model.pth"
HISTORY_PATH = "models/training_history.json"

EPOCHS = 100
LEARNING_RATE = 0.001
BATCH_SIZE = 64

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("models", exist_ok=True)


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    return running_loss / len(loader)


@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    preds, targets = [], []

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        pred = model(x)
        loss = criterion(pred, y)
        running_loss += loss.item()
        preds.extend(pred.cpu().numpy().flatten())
        targets.extend(y.cpu().numpy().flatten())

    return running_loss / len(loader), np.array(preds), np.array(targets)


def train():
    train_loader, test_loader, feature_names = create_dataloaders(batch_size=BATCH_SIZE)

    model = build_model(input_size=len(feature_names)).to(DEVICE)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8
    )

    best_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}

    print("=" * 60)
    print("EcoVision AI Training Started")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    start = time.time()

    for epoch in range(EPOCHS):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, preds, targets = validate(model, test_loader, criterion)

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), MODEL_PATH)

        print(
            f"Epoch {epoch+1:03d}/{EPOCHS} | "
            f"Train: {train_loss:.4f} | "
            f"Val: {val_loss:.4f}"
        )

    elapsed = time.time() - start

    mae = mean_absolute_error(targets, preds)
    mse = mean_squared_error(targets, preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(targets, preds)

    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=4)

    print("\nTraining Complete")
    print(f"Time : {elapsed:.2f} sec")
    print(f"MAE  : {mae:.4f}")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R²   : {r2:.4f}")
    print(f"Best model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
