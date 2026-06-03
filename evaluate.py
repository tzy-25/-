import os
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms.functional as TF

from dataset import create_dataloaders
from model import UNet
from metrics import compute_all_metrics, dice_coefficient, iou_score, pixel_accuracy


def evaluate_and_visualize(project_root=None, model_path=None, output_dir=None, device=None):
    """Evaluate the trained model on the test set and generate visualizations."""
    if project_root is None:
        project_root = Path(__file__).resolve().parent
    project_root = Path(project_root)

    if model_path is None:
        model_path = project_root / "best_model.pth"

    if output_dir is None:
        output_dir = project_root / "results"
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    _, _, test_loader = create_dataloaders(project_root, batch_size=1)
    print(f"Test samples: {len(test_loader.dataset)}")

    # Load model
    model = UNet(n_channels=3, n_classes=1, base_channels=48).to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Model loaded from {model_path}")

    # Evaluate all test samples
    all_metrics = {"dice": [], "iou": [], "pixel_acc": []}
    all_results = []  # (image, mask, pred, metrics)

    for images, masks in test_loader:
        images_gpu = images.to(device)
        masks_gpu = masks.to(device)

        with torch.no_grad():
            logits = model(images_gpu)

        m = compute_all_metrics(logits, masks_gpu)
        for k in all_metrics:
            all_metrics[k].append(m[k])

        # Store for visualization
        pred = (torch.sigmoid(logits).squeeze().cpu().numpy() > 0.5).astype(np.float32)
        all_results.append({
            "image": images.squeeze(0).cpu(),
            "mask": masks.squeeze(0).cpu().numpy(),
            "pred": pred,
            "dice": m["dice"],
            "iou": m["iou"],
            "pixel_acc": m["pixel_acc"],
        })

    # Aggregate metrics
    print("\n" + "=" * 50)
    print("TEST SET RESULTS")
    print("=" * 50)
    for k in ["dice", "iou", "pixel_acc"]:
        vals = np.array(all_metrics[k])
        print(f"  {k:12s}: mean={vals.mean():.4f}  std={vals.std():.4f}  "
              f"min={vals.min():.4f}  max={vals.max():.4f}")

    # Sort by Dice for failure case analysis
    all_results.sort(key=lambda x: x["dice"])

    # Visualization
    denorm_mean = np.array([0.485, 0.456, 0.406])
    denorm_std = np.array([0.229, 0.224, 0.225])

    def denorm(tensor):
        img = tensor.numpy().transpose(1, 2, 0)
        img = img * denorm_std + denorm_mean
        return np.clip(img, 0, 1)

    # --- Best 6 samples ---
    fig, axes = plt.subplots(6, 4, figsize=(14, 20))
    for i in range(6):
        r = all_results[-(i + 1)]
        img = denorm(r["image"])
        mask = r["mask"].squeeze()
        pred = r["pred"].squeeze()

        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"Original (Dice={r['dice']:.3f})")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[i, 1].set_title("Ground Truth")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[i, 2].set_title("Prediction")
        axes[i, 2].axis("off")

        # Overlay: green=TP, red=FP, blue=FN
        overlay = np.zeros((*mask.shape, 3), dtype=np.float32)
        tp = (pred > 0.5) & (mask > 0.5)
        fp = (pred > 0.5) & (mask < 0.5)
        fn = (pred < 0.5) & (mask > 0.5)
        overlay[tp, 1] = 1.0  # Green: correct pedestrian
        overlay[fp, 0] = 1.0  # Red: false positive
        overlay[fn, 2] = 1.0  # Blue: false negative
        axes[i, 3].imshow(overlay)
        axes[i, 3].set_title("Error Map (R=FP, B=FN, G=TP)")
        axes[i, 3].axis("off")

    plt.tight_layout()
    best_path = output_dir / "best_predictions.png"
    plt.savefig(best_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved best predictions to {best_path}")

    # --- Worst 6 samples (failure cases) ---
    fig, axes = plt.subplots(6, 4, figsize=(14, 20))
    for i in range(6):
        r = all_results[i]
        img = denorm(r["image"])
        mask = r["mask"].squeeze()
        pred = r["pred"].squeeze()

        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"Original (Dice={r['dice']:.3f})")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[i, 1].set_title("Ground Truth")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[i, 2].set_title("Prediction")
        axes[i, 2].axis("off")

        # Overlay
        overlay = np.zeros((*mask.shape, 3), dtype=np.float32)
        tp = (pred > 0.5) & (mask > 0.5)
        fp = (pred > 0.5) & (mask < 0.5)
        fn = (pred < 0.5) & (mask > 0.5)
        overlay[tp, 1] = 1.0
        overlay[fp, 0] = 1.0
        overlay[fn, 2] = 1.0
        axes[i, 3].imshow(overlay)
        axes[i, 3].set_title("Error Map (R=FP, B=FN, G=TP)")
        axes[i, 3].axis("off")

    plt.suptitle("Failure Cases — Worst Dice Scores", fontsize=14, y=1.01)
    plt.tight_layout()
    fail_path = output_dir / "failure_cases.png"
    plt.savefig(fail_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved failure cases to {fail_path}")

    # --- Metric distribution histogram ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, vals) in zip(axes, all_metrics.items()):
        ax.hist(np.array(vals), bins=20, edgecolor="black", alpha=0.7)
        ax.set_title(f"{name} Distribution")
        ax.set_xlabel(name)
        ax.set_ylabel("Count")
        ax.axvline(np.mean(vals), color="red", linestyle="--", label=f"Mean={np.mean(vals):.3f}")
        ax.legend()
    plt.tight_layout()
    hist_path = output_dir / "metrics_distribution.png"
    plt.savefig(hist_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved metrics distribution to {hist_path}")

    # --- Training history ---
    if "history" in checkpoint:
        history = checkpoint["history"]
        epochs = range(1, len(history["train"]) + 1)
        fig, axes = plt.subplots(1, 4, figsize=(20, 4))
        for ax, metric in zip(axes, ["loss", "dice", "iou", "pixel_acc"]):
            ax.plot(epochs, [h[metric] for h in history["train"]], label="Train")
            ax.plot(epochs, [h[metric] for h in history["val"]], label="Val")
            ax.set_title(metric.upper())
            ax.set_xlabel("Epoch")
            ax.legend()
        plt.tight_layout()
        curve_path = output_dir / "training_curves.png"
        plt.savefig(curve_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved training curves to {curve_path}")

    return all_metrics, all_results


if __name__ == "__main__":
    evaluate_and_visualize()
