#!/usr/bin/env python
"""Build teammate-matched regressor features for XGBoost.

Mirrors feat/regressor-sweep DINOv3_best_regressor_data_aug.ipynb feature path:
  - split 2000x1000 into left/right views, resize+normalize each to 224
  - frozen DINOv3 ViT-L/16 LVD avgpool; average the two view vectors
  - 80/20 torch.random_split seed 42
  - expand train with RATIO_AUG=0.3 (EV / HFlip / VFlip / ColorJitter / Rotation)
  - train NDVI linear head on standardized Pre_GSHH_NDVI
  - regressor X = [dino_feat, predicted_ndvi]  (1025-D)

Does NOT train the residual MLP biomass probe (not used by their sklearn/TabPFN heads).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import transforms
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

TARGET_NAMES = [
    "Dry_Green_g",
    "Dry_Dead_g",
    "Dry_Clover_g",
    "GDM_g",
    "Dry_Total_g",
]

SCC_DATA = Path("/projectnb/ec500wc/projects/project_team_9/CSIRO_image2biomass")
SCC_BASE = Path("/projectnb/ec500wc/projects/project_team_9/baseline_DINOv3_xgb")
DEFAULT_MODEL = "facebook/dinov3-vitl16-pretrain-lvd1689m"

IMAGE_SIZE = 224
TRAIN_VALI_RATIO = 0.8
RATIO_AUG = 0.3
RATIO_AUG_TYPE = {
    "RATIO_EV": 1 / 5,
    "RATIO_HMIRROR": 1 / 5,
    "RATIO_VMIRROR": 1 / 5,
    "RATIO_CJITTER": 1 / 5,
    "RATIO_ROTATION": 1 / 5,
}
MAX_POSITIVE_EV = 1.5
MAX_NEGATIVE_EV = -1.5
COLOR_JITTER_BRIGHTNESS = 0.2
COLOR_JITTER_CONTRAST = 0.2
COLOR_JITTER_SATURATION = 0.2
COLOR_JITTER_HUE = 0.05
MAX_ROTATION_DEGREES = 10
NUM_EPOCHS_NDVI = 20
NDVI_LR = 1e-3
WEIGHT_DECAY = 0.1
BATCH_SIZE = 64


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def change_exposure(image: Image.Image, ev: float) -> Image.Image:
    srgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    linear = np.clip(linear * (2.0 ** ev), 0.0, 1.0)
    srgb_out = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * (linear ** (1.0 / 2.4)) - 0.055,
    )
    pixels = np.round(np.clip(srgb_out, 0.0, 1.0) * 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="RGB")


class RandomExposure:
    def __call__(self, image: Image.Image) -> Image.Image:
        return change_exposure(image, random.uniform(MAX_NEGATIVE_EV, MAX_POSITIVE_EV))


class CSIRODataset(Dataset):
    def __init__(self, dataset_dir: Path, train: bool, view_transform, aug_transform=None):
        self.dataset_dir = Path(dataset_dir)
        self.view_transform = view_transform
        self.aug_transform = aug_transform
        self.target_names = TARGET_NAMES
        csv_file = self.dataset_dir / ("train.csv" if train else "test.csv")
        df = pd.read_csv(csv_file)
        if train:
            self.data = (
                df.pivot(index="image_path", columns="target_name", values="target")
                .reset_index()[["image_path"] + self.target_names]
            )
        else:
            self.data = df.drop_duplicates(subset="image_path").reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        row = self.data.iloc[idx]
        img_path = self.dataset_dir / row["image_path"]
        image = Image.open(img_path).convert("RGB")
        if self.target_names[0] in self.data.columns:
            targets = torch.tensor(
                row[self.target_names].values.astype("float32"), dtype=torch.float32
            )
        else:
            # Dummy targets for test so default_collate stays tensor-only; paths come from data table.
            targets = torch.zeros(len(self.target_names), dtype=torch.float32)

        width, height = image.size
        if width != 2 * height:
            raise ValueError(f"Expected 2:1 image, got {width}x{height}: {img_path}")
        views = (
            image.crop((0, 0, height, height)),
            image.crop((height, 0, width, height)),
        )
        out_views = []
        for view in views:
            if self.aug_transform is not None:
                view = self.aug_transform(view)
            out_views.append(self.view_transform(view))
        return torch.stack(out_views), targets


class ExpandedTrainingDataset(Dataset):
    def __init__(self, original_subset, augmented_datasets, augmented_indices, augmented_types):
        self.original_subset = original_subset
        self.augmented_datasets = augmented_datasets
        self.augmented_types = list(augmented_types)
        self.indices = list(original_subset.indices) + list(augmented_indices)
        self.num_original = len(original_subset)
        if len(augmented_indices) != len(self.augmented_types):
            raise ValueError("Each augmented sample needs an augmentation type")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        if index < self.num_original:
            return self.original_subset[index]
        aug_type = self.augmented_types[index - self.num_original]
        return self.augmented_datasets[aug_type][self.indices[index]]


class NDVISubset(Dataset):
    def __init__(self, subset, ndvi_values: np.ndarray, ndvi_mean: float, ndvi_std: float):
        self.subset = subset
        self.ndvi_values = ndvi_values
        self.ndvi_mean = ndvi_mean
        self.ndvi_std = ndvi_std

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, index: int):
        image, _ = self.subset[index]
        original_index = self.subset.indices[index]
        y = (float(self.ndvi_values[original_index]) - self.ndvi_mean) / self.ndvi_std
        return image, torch.tensor(y, dtype=torch.float32)


def extract_dinov3_features(backbone, images: torch.Tensor) -> torch.Tensor:
    """images: [B, 2, C, H, W] → avg of left/right avgpool features.

    Uses no_grad (not inference_mode) so the NDVI linear head can still
    backprop w.r.t. its weights while the backbone stays frozen.
    """
    if images.ndim != 5 or images.shape[1] != 2:
        raise ValueError("Expected images with shape [batch, 2, channels, height, width]")
    patch_start = 1 + int(backbone.config.num_register_tokens)
    view_features = []
    with torch.no_grad():
        for view_index in range(2):
            hidden = backbone(pixel_values=images[:, view_index]).last_hidden_state
            view_features.append(hidden[:, patch_start:, :].mean(dim=1))
    return torch.stack(view_features, dim=1).mean(dim=1)


class NDVILinearProbe(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()
        self.fc = nn.Linear(self.backbone.config.hidden_size, 1, bias=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feats = extract_dinov3_features(self.backbone, images)
        return self.fc(feats).squeeze(-1)


@torch.inference_mode()
def extract_regression_features(dataloader, backbone, ndvi_model, device):
    backbone.eval()
    ndvi_model.eval()
    xs, ys = [], []
    for images, targets in tqdm(dataloader, desc="regressor features"):
        images = images.to(device)
        feats = extract_dinov3_features(backbone, images)
        pred_ndvi = ndvi_model(images).reshape(-1, 1)
        xs.append(torch.cat((feats, pred_ndvi), dim=1).float().cpu().numpy())
        ys.append(targets.numpy())
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def build_aug_plan(train_subset, seed: int):
    augmentation_types = ("EV", "HMIRROR", "VMIRROR", "CJITTER", "ROTATION")
    num_augmented = round(RATIO_AUG * len(train_subset))
    expected_counts = {
        kind: num_augmented * RATIO_AUG_TYPE[f"RATIO_{kind}"] for kind in augmentation_types
    }
    augmented_counts = {kind: int(expected_counts[kind]) for kind in augmentation_types}
    remaining = num_augmented - sum(augmented_counts.values())
    priority = sorted(
        augmentation_types,
        key=lambda kind: expected_counts[kind] - augmented_counts[kind],
        reverse=True,
    )
    for kind in priority[:remaining]:
        augmented_counts[kind] += 1

    rng = np.random.default_rng(seed)
    augmented_indices = []
    while len(augmented_indices) < num_augmented:
        augmented_indices.extend(rng.permutation(train_subset.indices).tolist())
    augmented_indices = augmented_indices[:num_augmented]
    augmented_types = [kind for kind in augmentation_types for _ in range(augmented_counts[kind])]
    augmented_types = [augmented_types[i] for i in rng.permutation(num_augmented)]
    return augmented_indices, augmented_types, augmented_counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=SCC_DATA)
    ap.add_argument("--project-root", type=Path, default=SCC_BASE)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ndvi-epochs", type=int, default=NUM_EPOCHS_NDVI)
    args = ap.parse_args()

    set_seed(args.seed)
    project_root = args.project_root
    out_dir = args.out_dir if args.out_dir is not None else (project_root / "outputs")
    if not project_root.exists():
        out_dir = Path("outputs") if args.out_dir is None else args.out_dir
    cache_dir = out_dir / "cache_dinov3_twoview_ndvi"
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("model:", args.model_id)
    print("data root:", args.data_root.resolve())

    processor = AutoImageProcessor.from_pretrained(args.model_id)
    mean, std = processor.image_mean, processor.image_std
    view_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    train_dataset = CSIRODataset(args.data_root, train=True, view_transform=view_transform)
    augmented_datasets = {
        "EV": CSIRODataset(
            args.data_root, train=True, view_transform=view_transform, aug_transform=RandomExposure()
        ),
        "HMIRROR": CSIRODataset(
            args.data_root,
            train=True,
            view_transform=view_transform,
            aug_transform=transforms.RandomHorizontalFlip(p=1.0),
        ),
        "VMIRROR": CSIRODataset(
            args.data_root,
            train=True,
            view_transform=view_transform,
            aug_transform=transforms.RandomVerticalFlip(p=1.0),
        ),
        "CJITTER": CSIRODataset(
            args.data_root,
            train=True,
            view_transform=view_transform,
            aug_transform=transforms.ColorJitter(
                brightness=COLOR_JITTER_BRIGHTNESS,
                contrast=COLOR_JITTER_CONTRAST,
                saturation=COLOR_JITTER_SATURATION,
                hue=COLOR_JITTER_HUE,
            ),
        ),
        "ROTATION": CSIRODataset(
            args.data_root,
            train=True,
            view_transform=view_transform,
            aug_transform=transforms.RandomRotation(
                degrees=MAX_ROTATION_DEGREES,
                interpolation=transforms.InterpolationMode.BILINEAR,
                fill=(124, 116, 104),
            ),
        ),
    }

    split_generator = torch.Generator().manual_seed(args.seed)
    train_size = int(TRAIN_VALI_RATIO * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = random_split(
        train_dataset, [train_size, val_size], generator=split_generator
    )
    print(f"split: train={len(train_subset)} val={len(val_subset)} (torch.random_split seed={args.seed})")

    augmented_indices, augmented_types, augmented_counts = build_aug_plan(train_subset, args.seed)
    expanded_train = ExpandedTrainingDataset(
        train_subset, augmented_datasets, augmented_indices, augmented_types
    )
    print(
        f"train expanded: {len(train_subset)} original + "
        + " + ".join(f"{augmented_counts[k]} {k}" for k in augmented_counts)
        + f" = {len(expanded_train)} samples"
    )

    # NDVI stats from original train-subset images only (matches teammate)
    ndvi_rows = pd.read_csv(args.data_root / "train.csv", usecols=["image_path", "Pre_GSHH_NDVI"])
    ndvi_rows["Pre_GSHH_NDVI"] = pd.to_numeric(ndvi_rows["Pre_GSHH_NDVI"], errors="coerce")
    if not np.isfinite(ndvi_rows["Pre_GSHH_NDVI"].to_numpy(dtype=np.float64)).all():
        raise ValueError("train.csv contains missing or nonnumeric NDVI values")
    if ndvi_rows.groupby("image_path")["Pre_GSHH_NDVI"].nunique().ne(1).any():
        raise ValueError("NDVI values differ between target rows of the same image")
    ndvi_by_image = ndvi_rows.drop_duplicates("image_path").set_index("image_path")["Pre_GSHH_NDVI"]
    image_paths = train_dataset.data["image_path"]
    if not image_paths.isin(ndvi_by_image.index).all():
        raise ValueError("Some training images have no NDVI label")
    ndvi_values = ndvi_by_image.loc[image_paths].to_numpy(dtype=np.float32)
    train_ndvi_values = ndvi_values[list(train_subset.indices)].astype(np.float64)
    ndvi_mean = float(train_ndvi_values.mean())
    ndvi_std = float(train_ndvi_values.std(ddof=0))
    if not np.isfinite(ndvi_std) or ndvi_std <= 1e-8:
        raise ValueError("Training NDVI std too small")
    print(f"NDVI mean={ndvi_mean:.6f} std={ndvi_std:.6f}")

    backbone = AutoModel.from_pretrained(args.model_id).to(device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    ndvi_model = NDVILinearProbe(backbone).to(device)
    ndvi_train_loader = DataLoader(
        NDVISubset(expanded_train, ndvi_values, ndvi_mean, ndvi_std),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(args.seed),
    )
    ndvi_val_loader = DataLoader(
        NDVISubset(val_subset, ndvi_values, ndvi_mean, ndvi_std),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(ndvi_model.fc.parameters(), lr=NDVI_LR, weight_decay=WEIGHT_DECAY)

    print(f"training NDVI head for {args.ndvi_epochs} epochs...")
    for epoch in range(args.ndvi_epochs):
        ndvi_model.train()
        loss_sum, count = 0.0, 0
        for images, targets in ndvi_train_loader:
            images, targets = images.to(device), targets.to(device)
            pred = ndvi_model(images)
            loss = criterion(pred, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(images)
            count += len(images)
        ndvi_model.eval()
        with torch.no_grad():
            v_loss, v_count = 0.0, 0
            preds, targs = [], []
            for images, targets in ndvi_val_loader:
                pred = ndvi_model(images.to(device))
                v_loss += criterion(pred, targets.to(device)).item() * len(images)
                v_count += len(images)
                preds.append(pred.cpu())
                targs.append(targets)
            preds = torch.cat(preds).double()
            targs = torch.cat(targs).double()
            ss_res = ((targs - preds) ** 2).sum()
            ss_tot = ((targs - targs.mean()) ** 2).sum()
            val_r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
        print(
            f"NDVI epoch {epoch + 1}/{args.ndvi_epochs} | "
            f"train MSE={loss_sum / count:.6f} | val MSE={v_loss / v_count:.6f} | val R2={val_r2:.4f}"
        )

    train_loader = DataLoader(
        expanded_train,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    test_dataset = CSIRODataset(args.data_root, train=False, view_transform=view_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    X_train, y_train = extract_regression_features(train_loader, backbone, ndvi_model, device)
    X_val, y_val = extract_regression_features(val_loader, backbone, ndvi_model, device)
    X_test, _ = extract_regression_features(test_loader, backbone, ndvi_model, device)

    # Test targets + Usage aligned to test_dataset row order
    test_paths = test_dataset.data["image_path"].astype(str).tolist()
    test_df = pd.read_csv(args.data_root / "test.csv")
    wide = (
        test_df.pivot_table(index="image_path", columns="target_name", values="target", aggfunc="first")
    )
    usage_map = (
        test_df.drop_duplicates("image_path").set_index("image_path")["Usage"].astype(str).to_dict()
    )
    y_test = wide.loc[test_paths, TARGET_NAMES].to_numpy(dtype=np.float64)
    usage = [usage_map[p] for p in test_paths]
    if len(test_paths) != len(X_test):
        raise RuntimeError("test feature count does not match test image list")

    np.save(cache_dir / "X_train.npy", X_train)
    np.save(cache_dir / "y_train.npy", y_train)
    np.save(cache_dir / "X_val.npy", X_val)
    np.save(cache_dir / "y_val.npy", y_val)
    np.save(cache_dir / "X_test.npy", X_test)
    np.save(cache_dir / "y_test.npy", y_test)
    (cache_dir / "test_usage.json").write_text(json.dumps(usage), encoding="utf-8")
    (cache_dir / "test_paths.json").write_text(json.dumps(test_paths), encoding="utf-8")
    np.savez(
        cache_dir / "split_indices.npz",
        train_idx=np.asarray(train_subset.indices),
        val_idx=np.asarray(val_subset.indices),
        aug_idx=np.asarray(augmented_indices),
    )
    torch.save(
        {
            "ndvi_state_dict": ndvi_model.state_dict(),
            "ndvi_mean": ndvi_mean,
            "ndvi_std": ndvi_std,
            "model_id": args.model_id,
            "seed": args.seed,
        },
        cache_dir / "ndvi_head.pt",
    )
    meta = {
        "model_id": args.model_id,
        "feature_extraction_mode": "avgpool_two_view",
        "feature_dim": int(X_train.shape[1]),
        "includes_predicted_ndvi": True,
        "ratio_aug": RATIO_AUG,
        "n_train_expanded": int(len(expanded_train)),
        "n_train_original": int(len(train_subset)),
        "n_val": int(len(val_subset)),
        "n_test": int(len(test_dataset)),
        "ndvi_mean": ndvi_mean,
        "ndvi_std": ndvi_std,
        "ndvi_epochs": args.ndvi_epochs,
        "seed": args.seed,
        "split": "torch.random_split 80/20",
        "matches_teammate_regressor_features": True,
    }
    (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("shapes:", {k: v.shape for k, v in {
        "X_train": X_train, "y_train": y_train, "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
    }.items()})
    print("wrote", cache_dir)
    print("feature preparation done")


if __name__ == "__main__":
    main()
