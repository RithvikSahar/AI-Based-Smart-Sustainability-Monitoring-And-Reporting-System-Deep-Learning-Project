"""
EcoVision AI
PyTorch Dataset Module

This module converts the processed NumPy arrays
into PyTorch datasets and dataloaders.
"""

import torch
from torch.utils.data import Dataset, DataLoader

from ai.preprocess import preprocess_data


# ---------------------------------------------------
# Dataset Class
# ---------------------------------------------------

class SustainabilityDataset(Dataset):
    """
    Custom PyTorch Dataset
    """

    def __init__(self, features, labels):

        self.features = torch.tensor(
            features,
            dtype=torch.float32
        )

        self.labels = torch.tensor(
            labels,
            dtype=torch.float32
        ).view(-1, 1)

    def __len__(self):

        return len(self.features)

    def __getitem__(self, index):

        return (
            self.features[index],
            self.labels[index]
        )


# ---------------------------------------------------
# DataLoader Creator
# ---------------------------------------------------

def create_dataloaders(batch_size=64):

    (
        X_train,
        X_test,
        y_train,
        y_test,
        scaler,
        feature_names
    ) = preprocess_data()

    train_dataset = SustainabilityDataset(
        X_train,
        y_train
    )

    test_dataset = SustainabilityDataset(
        X_test,
        y_test
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return (
        train_loader,
        test_loader,
        feature_names
    )


# ---------------------------------------------------
# Dataset Information
# ---------------------------------------------------

def dataset_summary():

    (
        train_loader,
        test_loader,
        feature_names
    ) = create_dataloaders()

    train_samples = len(train_loader.dataset)
    test_samples = len(test_loader.dataset)

    return {
        "train_samples": train_samples,
        "test_samples": test_samples,
        "features": len(feature_names),
        "feature_names": feature_names
    }


# ---------------------------------------------------
# Standalone Test
# ---------------------------------------------------

if __name__ == "__main__":

    summary = dataset_summary()

    print("=" * 60)
    print("EcoVision AI Dataset Ready")
    print("=" * 60)

    print(f"Training Samples : {summary['train_samples']}")
    print(f"Testing Samples  : {summary['test_samples']}")
    print(f"Features         : {summary['features']}")

    print("\nFeature List:")

    for feature in summary["feature_names"]:
        print(f"• {feature}")

    print("\nChecking one training batch...")

    train_loader, _, _ = create_dataloaders()

    features, labels = next(iter(train_loader))

    print(f"\nFeature Batch Shape : {features.shape}")
    print(f"Label Batch Shape   : {labels.shape}")

    print("\nDataset module loaded successfully.")