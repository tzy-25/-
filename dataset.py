import os
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import numpy as np


class PennFudanDataset(Dataset):
    """Penn-Fudan Pedestrian semantic segmentation dataset.

    Loads RGB images and instance masks, converting instance IDs (>=1)
    to binary foreground masks (0=background, 1=pedestrian).
    """

    def __init__(self, root, transforms=None, target_size=(256, 256)):
        self.root = Path(root)
        self.transforms = transforms
        self.target_size = target_size

        self.image_dir = self.root / "PNGImages"
        self.mask_dir = self.root / "PedMasks"

        self.images = sorted(os.listdir(self.image_dir))
        self.masks = sorted(os.listdir(self.mask_dir))

        assert len(self.images) == len(self.masks), (
            f"Image count ({len(self.images)}) != mask count ({len(self.masks)})"
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.image_dir / self.images[idx]
        mask_path = self.mask_dir / self.masks[idx]

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        # Resize to consistent size
        image = TF.resize(image, self.target_size, interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, self.target_size, interpolation=TF.InterpolationMode.NEAREST)

        # Convert instance mask to binary segmentation mask
        mask = np.array(mask, dtype=np.int64)
        mask = (mask > 0).astype(np.float32)  # 0=background, 1=pedestrian

        # Convert to tensors
        image = TF.to_tensor(image)  # (3, H, W) in [0, 1]
        mask = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)  # (1, H, W)

        if self.transforms is not None:
            image, mask = self.transforms(image, mask)

        return image, mask


def get_transform(train=True):
    """Create transform pipeline with augmentation for training."""
    transforms_list = []
    if train:
        transforms_list += [
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        ]
    transforms_list += [
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    return T.Compose(transforms_list)


def apply_transform(image, mask, transform_pipeline):
    """Apply torchvision transforms jointly to image and mask (needed for RandomHorizontalFlip)."""
    seed = torch.randint(0, 2**31, (1,)).item()

    torch.manual_seed(seed)
    image = TF.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    torch.manual_seed(seed)
    mask_clone = mask.clone()

    torch.manual_seed(seed)
    image = T.RandomHorizontalFlip(p=0.5)(image)

    torch.manual_seed(seed)
    mask_clone = T.RandomHorizontalFlip(p=0.5)(mask_clone)

    if torch.rand(1).item() > 0.5:
        image = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05)(image)

    return image, mask_clone


def create_dataloaders(dataset_root, batch_size=8, train_ratio=0.8, num_workers=0, target_size=(256, 256)):
    """Create train/val/test dataloaders with 80/10/10 split."""
    root = Path(dataset_root) / "dataset" / "PennFudanPed"

    full_dataset = PennFudanDataset(root, target_size=target_size)

    total = len(full_dataset)
    train_len = int(total * train_ratio)
    val_len = int(total * 0.1)
    test_len = total - train_len - val_len

    train_set, val_set, test_set = random_split(
        full_dataset, [train_len, val_len, test_len],
        generator=torch.Generator().manual_seed(42)
    )

    # Create wrapped versions with transforms
    train_set = _TransformedSubset(train_set, full_dataset, train=True)
    val_set = _TransformedSubset(val_set, full_dataset, train=False)
    test_set = _TransformedSubset(test_set, full_dataset, train=False)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


class _TransformedSubset(torch.utils.data.Subset):
    """Subset wrapper that applies transforms on-the-fly."""

    def __init__(self, subset, full_dataset, train=True):
        super().__init__(subset.dataset, subset.indices)
        self.train = train

    def __getitem__(self, idx):
        image, mask = self.dataset[self.indices[idx]]
        if self.train:
            image, mask = apply_transform(image, mask, None)
        else:
            image = TF.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        return image, mask

    def __getitems__(self, indices):
        return [self.__getitem__(idx) for idx in indices]


if __name__ == "__main__":
    # Quick test
    train_loader, val_loader, test_loader = create_dataloaders(
        Path(__file__).resolve().parent, batch_size=4
    )
    img, msk = next(iter(train_loader))
    print(f"Image shape: {img.shape}, Mask shape: {msk.shape}")
    print(f"Image range: [{img.min():.2f}, {img.max():.2f}]")
    print(f"Mask unique values: {msk.unique()}")
    print(f"Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}, Test: {len(test_loader.dataset)}")
