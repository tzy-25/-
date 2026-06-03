import sys
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms.functional as TF

from model import UNet


def predict(image_path, model_path=None, target_size=(384, 384), device=None):
    """Run inference on a single image and save the result."""
    image_path = Path(image_path)

    if model_path is None:
        model_path = Path(__file__).resolve().parent / "best_model.pth"
    model_path = Path(model_path)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = UNet(n_channels=3, n_classes=1, base_channels=48).to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")
    original = np.array(image)

    img_tensor = TF.resize(image, target_size, interpolation=TF.InterpolationMode.BILINEAR)
    img_tensor = TF.to_tensor(img_tensor)
    img_tensor = TF.normalize(img_tensor, mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
    img_tensor = img_tensor.unsqueeze(0).to(device)  # (1, 3, H, W)

    # Inference
    with torch.no_grad():
        logits = model(img_tensor)
        pred_prob = torch.sigmoid(logits).squeeze().cpu().numpy()
        pred_mask = (pred_prob > 0.5).astype(np.float32)

    # Resize prediction back to original image size
    pred_mask_img = Image.fromarray((pred_mask * 255).astype(np.uint8))
    pred_mask_img = pred_mask_img.resize(
        (original.shape[1], original.shape[0]), Image.NEAREST
    )
    pred_mask = np.array(pred_mask_img).astype(np.float32) / 255.0

    # Remove small noisy predictions (connected components < min_area pixels)
    try:
        from scipy import ndimage
        labeled, num_features = ndimage.label(pred_mask > 0.5)
        min_area = 500  # ignore blobs smaller than this
        for label_id in range(1, num_features + 1):
            area = (labeled == label_id).sum()
            if area < min_area:
                pred_mask[labeled == label_id] = 0
        removed = num_features - ((pred_mask > 0.5).sum() > 0)
    except ImportError:
        pass  # scipy not available, skip filtering

    # Save and display result
    output_dir = Path(__file__).resolve().parent / "predictions"
    output_dir.mkdir(exist_ok=True)
    base_name = image_path.stem

    # Figure: original, prediction, overlay
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(original)
    axes[0].set_title("Original Image", fontsize=14)
    axes[0].axis("off")

    axes[1].imshow(pred_mask, cmap="hot", vmin=0, vmax=1)
    axes[1].set_title("Predicted Pedestrian Mask", fontsize=14)
    axes[1].axis("off")

    # Overlay: red semi-transparent on pedestrians
    overlay = original.copy().astype(np.float32) / 255.0
    alpha = 0.5
    red = np.zeros_like(overlay)
    red[:, :, 0] = 1.0  # Red channel
    mask_3ch = np.stack([pred_mask] * 3, axis=-1)
    overlay = overlay * (1 - alpha * mask_3ch) + red * (alpha * mask_3ch)
    overlay = np.clip(overlay, 0, 1)

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay (Red = Pedestrian)", fontsize=14)
    axes[2].axis("off")

    plt.tight_layout()
    result_path = output_dir / f"{base_name}_result.png"
    plt.savefig(result_path, dpi=150, bbox_inches="tight")
    plt.close()

    # Also save raw prediction mask
    mask_path = output_dir / f"{base_name}_mask.png"
    Image.fromarray((pred_mask * 255).astype(np.uint8)).save(mask_path)

    # Calculate pedestrian ratio
    ped_ratio = pred_mask.mean() * 100

    print(f"Image: {image_path}")
    print(f"Size: {original.shape[1]}x{original.shape[0]}")
    print(f"Pedestrian coverage: {ped_ratio:.1f}%")
    print(f"Result saved to: {result_path}")
    print(f"Mask saved to: {mask_path}")

    # Also save a standalone overlay (higher quality)
    fig2, ax = plt.subplots(1, 1, figsize=(10, 8))
    ax.imshow(overlay)
    ax.set_title(f"Pedestrian Detection — {ped_ratio:.1f}% coverage", fontsize=14)
    ax.axis("off")
    plt.tight_layout()
    standalone_path = output_dir / f"{base_name}_overlay.png"
    plt.savefig(standalone_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Standalone overlay: {standalone_path}")

    # Auto-open result
    import os as _os
    _os.startfile(str(result_path))

    return pred_mask, overlay


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        print("Example: python predict.py test.jpg")
        sys.exit(1)

    predict(sys.argv[1])
