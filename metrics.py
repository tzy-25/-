import torch
import torch.nn.functional as F


def dice_coefficient(pred, target, smooth=1e-6):
    """Compute Dice coefficient (F1 score).

    Args:
        pred: Predicted binary mask (B, H, W) or continuous logits
        target: Ground truth binary mask (B, H, W)
        smooth: Smoothing term to avoid division by zero

    Returns:
        Dice score in [0, 1]
    """
    pred = (pred > 0.5).float() if pred.max() > 1 or pred.min() < 0 else pred
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)

    intersection = (pred * target).sum()
    dice = (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    return dice.item()


def iou_score(pred, target, smooth=1e-6):
    """Compute Intersection over Union (Jaccard index).

    Args:
        pred: Predicted binary mask (B, H, W)
        target: Ground truth binary mask (B, H, W)
        smooth: Smoothing term to avoid division by zero

    Returns:
        IoU in [0, 1]
    """
    pred = (pred > 0.5).float() if pred.max() > 1 or pred.min() < 0 else pred
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)

    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    iou = (intersection + smooth) / (union + smooth)
    return iou.item()


def pixel_accuracy(pred, target):
    """Compute pixel-wise accuracy.

    Args:
        pred: Predicted binary mask (B, H, W)
        target: Ground truth binary mask (B, H, W)

    Returns:
        Pixel accuracy in [0, 1]
    """
    pred = (pred > 0.5).float() if pred.max() > 1 or pred.min() < 0 else pred
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)

    correct = (pred == target).float().sum()
    total = target.numel()
    return (correct / total).item()


def compute_all_metrics(pred_logits, target_mask, threshold=0.5):
    """Compute Dice, IoU, and Pixel Accuracy from model logits.

    Args:
        pred_logits: Raw model output (B, 1, H, W) — logits
        target_mask: Ground truth (B, 1, H, W)
        threshold: Binarization threshold (default 0.5 after sigmoid)

    Returns:
        dict with keys: 'dice', 'iou', 'pixel_acc'
    """
    pred_prob = torch.sigmoid(pred_logits)
    pred_binary = (pred_prob > threshold).float()

    # Squeeze channel dim
    pb = pred_binary.squeeze(1)
    tm = target_mask.squeeze(1)

    return {
        "dice": dice_coefficient(pb, tm),
        "iou": iou_score(pb, tm),
        "pixel_acc": pixel_accuracy(pb, tm),
    }
