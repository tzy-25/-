import os
import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dataset import create_dataloaders
from model import UNet
from metrics import compute_all_metrics


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_metrics = {"dice": 0.0, "iou": 0.0, "pixel_acc": 0.0}

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        batch_metrics = compute_all_metrics(logits, masks)
        for k in running_metrics:
            running_metrics[k] += batch_metrics[k] * images.size(0)

    n = len(loader.dataset)
    return {
        "loss": running_loss / n,
        "dice": running_metrics["dice"] / n,
        "iou": running_metrics["iou"] / n,
        "pixel_acc": running_metrics["pixel_acc"] / n,
    }


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_metrics = {"dice": 0.0, "iou": 0.0, "pixel_acc": 0.0}

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)

        running_loss += loss.item() * images.size(0)
        batch_metrics = compute_all_metrics(logits, masks)
        for k in running_metrics:
            running_metrics[k] += batch_metrics[k] * images.size(0)

    n = len(loader.dataset)
    return {
        "loss": running_loss / n,
        "dice": running_metrics["dice"] / n,
        "iou": running_metrics["iou"] / n,
        "pixel_acc": running_metrics["pixel_acc"] / n,
    }


def train(
    project_root=None,
    epochs=80,
    batch_size=8,
    lr=1e-4,
    target_size=(256, 256),
    device=None,
):
    if project_root is None:
        project_root = Path(__file__).resolve().parent

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    train_loader, val_loader, test_loader = create_dataloaders(
        project_root, batch_size=batch_size, target_size=target_size
    )
    print(f"Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}, Test: {len(test_loader.dataset)}")

    # Model
    model = UNet(n_channels=3, n_classes=1, base_channels=48).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,}")

    # Loss & optimizer
    # Combined BCE + Dice Loss: BCE handles gradient stability, Dice directly optimizes overlap
    class DiceLoss(nn.Module):
        def forward(self, logits, targets, smooth=1e-6):
            probs = torch.sigmoid(logits)
            probs = probs.view(-1)
            targets = targets.view(-1)
            intersection = (probs * targets).sum()
            dice = (2. * intersection + smooth) / (probs.sum() + targets.sum() + smooth)
            return 1. - dice

    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0]).to(device))
    dice_loss = DiceLoss()
    def criterion(logits, targets):
        return bce(logits, targets) + 0.5 * dice_loss(logits, targets)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    # Training loop
    best_val_loss = float("inf")
    best_model_state = None
    history = {"train": [], "val": []}

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device)

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        scheduler.step(val_metrics["loss"])

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_model_state = copy.deepcopy(model.state_dict())

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f} Dice: {train_metrics['dice']:.4f} "
                f"IoU: {train_metrics['iou']:.4f} Acc: {train_metrics['pixel_acc']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} Dice: {val_metrics['dice']:.4f} "
                f"IoU: {val_metrics['iou']:.4f} Acc: {val_metrics['pixel_acc']:.4f}"
            )

    # Save best model
    model.load_state_dict(best_model_state)
    save_path = Path(project_root) / "best_model.pth"
    torch.save({"model_state_dict": best_model_state, "history": history}, save_path)
    print(f"\nBest model saved to {save_path}")
    print(f"Best Val Loss: {best_val_loss:.4f}")

    return model, history, test_loader


if __name__ == "__main__":
    train()
