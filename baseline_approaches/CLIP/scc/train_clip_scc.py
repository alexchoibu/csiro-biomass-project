#!/usr/bin/env python
"""CSIRO Image2Biomass — CLIP linear-probe baseline (matched to ResNet/DINOv3).

Shared protocol:
  - frozen backbone (linear probing)
  - bias-free Linear -> 5 targets
  - fixed 80/20 random split (285/72), seed 42
  - unweighted MSE, AdamW weight_decay=0.1
  - 200 epochs, batch size 64
  - log train MSE + val weighted R^2 each epoch
  - evaluate Public/Private with epoch-200 checkpoint
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

TARGET_NAMES = [
    "Dry_Green_g",
    "Dry_Dead_g",
    "Dry_Clover_g",
    "GDM_g",
    "Dry_Total_g",
]
TARGET_WEIGHTS = {
    "Dry_Green_g": 0.1,
    "Dry_Dead_g": 0.1,
    "Dry_Clover_g": 0.1,
    "GDM_g": 0.2,
    "Dry_Total_g": 0.5,
}

SCC_DATA = Path("/projectnb/ec500wc/projects/project_team_9/CSIRO_image2biomass")
SCC_BASE = Path("/projectnb/ec500wc/projects/project_team_9/baseline_CLIP")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def report_compute() -> torch.device:
    print("torch:", torch.__version__)
    print("cuda built:", torch.version.cuda)
    print("cuda available:", torch.cuda.is_available())
    print("GPU count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(
            f"  [{i}] {torch.cuda.get_device_name(i)}  "
            f"VRAM={props.total_memory / 1024**3:.1f} GB"
        )
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_split(csv_path: Path, data_root: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    meta_cols = [c for c in df.columns if c not in {"sample_id", "target_name", "target"}]
    wide = (
        df.pivot_table(index="image_id", columns="target_name", values="target", aggfunc="first")
        .reset_index()
    )
    meta = df.drop_duplicates("image_id")[meta_cols].reset_index(drop=True)
    out = meta.merge(wide, on="image_id", how="inner")
    out["abs_path"] = out["image_path"].apply(lambda p: str(data_root / p))
    missing = [p for p in out["abs_path"] if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[:3]}")
    return out


def weighted_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    w = np.array([TARGET_WEIGHTS[t] for t in TARGET_NAMES], dtype=float)
    W = np.broadcast_to(w, y_true.shape)
    yt, yp, ww = y_true.ravel(), y_pred.ravel(), W.ravel()
    ybar = np.average(yt, weights=ww)
    ss_res = np.sum(ww * (yt - yp) ** 2)
    ss_tot = np.sum(ww * (yt - ybar) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def per_target_r2(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    out = {}
    for i, name in enumerate(TARGET_NAMES):
        yt, yp = y_true[:, i], y_pred[:, i]
        ss_res = np.sum((yt - yp) ** 2)
        ss_tot = np.sum((yt - yt.mean()) ** 2)
        out[name] = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    out["weighted_R2"] = weighted_r2(y_true, y_pred)
    return out


def evaluate(model, loader, device):
    model.eval()
    losses, preds, trues = [], [], []
    crit = nn.MSELoss(reduction="mean")
    with torch.inference_mode():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            losses.append(crit(pred, yb).item())
            preds.append(pred.cpu().numpy())
            trues.append(yb.cpu().numpy())
    y_pred = np.concatenate(preds, axis=0)
    y_true = np.concatenate(trues, axis=0)
    mse = float(np.mean(losses))
    wr2 = weighted_r2(y_true, y_pred)
    w = np.array([TARGET_WEIGHTS[t] for t in TARGET_NAMES], dtype=float)
    W = np.broadcast_to(w, y_true.shape)
    wrss = float(np.sum(W * (y_true - y_pred) ** 2))
    ybar = np.average(y_true.ravel(), weights=W.ravel())
    wtss = float(np.sum(W * (y_true - ybar) ** 2))
    return mse, wr2, wrss, wtss, y_pred


@torch.inference_mode()
def extract_clip_features(model, processor, paths, device, batch_size: int) -> np.ndarray:
    feats = []
    for i in tqdm(range(0, len(paths), batch_size), desc="CLIP features"):
        batch_paths = paths[i : i + batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        inputs = processor(images=images, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        emb = model.get_image_features(**inputs)
        if hasattr(emb, "pooler_output"):
            emb = emb.pooler_output
        emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        feats.append(emb.float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def get_or_cache_features(df, split_name, cache_dir, model, processor, device, clip_name, batch_size):
    safe = clip_name.replace("/", "__")
    cache_path = cache_dir / f"{split_name}__{safe}.npy"
    ids_path = cache_dir / f"{split_name}__{safe}__ids.json"
    image_ids = df["image_id"].tolist()
    if cache_path.exists() and ids_path.exists():
        if json.loads(ids_path.read_text()) == image_ids:
            print("loaded cache:", cache_path)
            return np.load(cache_path)
    X = extract_clip_features(model, processor, df["abs_path"].tolist(), device, batch_size)
    np.save(cache_path, X)
    ids_path.write_text(json.dumps(image_ids))
    print("saved cache:", cache_path, X.shape)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=SCC_DATA)
    ap.add_argument("--project-root", type=Path, default=SCC_BASE)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--clip-name", default="openai/clip-vit-base-patch32")
    ap.add_argument("--embed-batch-size", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-size", type=float, default=0.2)
    args = ap.parse_args()

    set_seed(args.seed)
    data_root = args.data_root
    project_root = args.project_root
    out_dir = args.out_dir if args.out_dir is not None else (project_root / "outputs")
    if not project_root.exists():
        out_dir = Path("outputs") if args.out_dir is None else args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache_clip"
    cache_dir.mkdir(exist_ok=True)
    fig_dir = out_dir
    fig_dir.mkdir(exist_ok=True)

    device = report_compute()
    print("using DEVICE =", device)
    print("data root =", data_root.resolve())

    train_df = load_split(data_root / "train.csv", data_root)
    test_df = load_split(data_root / "test.csv", data_root)
    print("train", len(train_df), "test", len(test_df))
    assert len(train_df) == 357, len(train_df)

    processor = CLIPProcessor.from_pretrained(args.clip_name)
    clip = CLIPModel.from_pretrained(args.clip_name).to(device)
    clip.eval()
    for p in clip.parameters():
        p.requires_grad_(False)

    X_all = get_or_cache_features(
        train_df,
        "train",
        cache_dir,
        clip,
        processor,
        device,
        args.clip_name,
        args.embed_batch_size,
    )
    X_test = get_or_cache_features(
        test_df,
        "test",
        cache_dir,
        clip,
        processor,
        device,
        args.clip_name,
        args.embed_batch_size,
    )
    Y_all = train_df[TARGET_NAMES].to_numpy(dtype=float)
    Y_test = test_df[TARGET_NAMES].to_numpy(dtype=float)

    idx = np.arange(len(train_df))
    tr_idx, va_idx = train_test_split(
        idx, test_size=args.val_size, random_state=args.seed, shuffle=True
    )
    print(f"split: train={len(tr_idx)} val={len(va_idx)} (seed={args.seed})")

    # IMPORTANT: do NOT zero-mean/StandardScale features.
    # DINOv3 baseline also uses bias=False on backbone features without
    # subtracting the feature mean. Centering + bias=False cannot fit target means.
    Xn = X_all
    Xte = X_test

    g = torch.Generator()
    g.manual_seed(args.seed)

    def make_loader(x, y, shuffle):
        ds = TensorDataset(
            torch.from_numpy(np.array(x, copy=True)).float(),
            torch.from_numpy(np.array(y, copy=True)).float(),
        )
        return DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=shuffle,
            generator=g if shuffle else None,
        )

    train_loader = make_loader(Xn[tr_idx], Y_all[tr_idx], shuffle=True)
    val_loader = make_loader(Xn[va_idx], Y_all[va_idx], shuffle=False)
    # full-feature test loader rebuilt after training for scoring
    test_x = torch.from_numpy(np.array(Xte, copy=True)).float()

    # bias-free linear head -> 5 targets (matched to ResNet/DINOv3)
    head = nn.Linear(Xn.shape[1], 5, bias=False).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    crit = nn.MSELoss()

    history = []
    for epoch in range(1, args.epochs + 1):
        head.train()
        running = 0.0
        nobs = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = head(xb)
            loss = crit(pred, yb)
            loss.backward()
            opt.step()
            running += loss.item() * len(xb)
            nobs += len(xb)
        train_mse = running / max(nobs, 1)
        val_mse, val_wr2, wrss, wtss, _ = evaluate(head, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_mse": train_mse,
                "val_mse": val_mse,
                "val_weighted_R2": val_wr2,
                "wrss": wrss,
                "wtss": wtss,
            }
        )
        if epoch % 10 == 0 or epoch == 1 or epoch == args.epochs:
            print(
                f"epoch {epoch:03d}/{args.epochs}  "
                f"train_mse={train_mse:.4f}  val_mse={val_mse:.4f}  "
                f"val_wR2={val_wr2:.4f}"
            )

    # epoch-200 checkpoint = final weights
    torch.save(
        {
            "state_dict": head.state_dict(),
            "feature_norm": "clip_l2_only_no_standard_scaler",
            "clip_name": args.clip_name,
            "epoch": args.epochs,
        },
        out_dir / "clip_linear_probe_epoch200.pt",
    )

    head.eval()
    with torch.inference_mode():
        test_pred = head(test_x.to(device)).cpu().numpy()

    public = (test_df["Usage"] == "Public").to_numpy()
    private = (test_df["Usage"] == "Private").to_numpy()
    results = {
        "protocol": {
            "backbone": args.clip_name,
            "head": "nn.Linear(D,5,bias=False)",
            "split": f"{1-args.val_size:.0%}/{args.val_size:.0%} random seed={args.seed}",
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "loss": "unweighted MSE (grams)",
            "checkpoint": f"epoch-{args.epochs}",
        },
        "history_tail": history[-5:],
        "best_val_weighted_R2": max(h["val_weighted_R2"] for h in history),
        "final_val": history[-1],
        "public": per_target_r2(Y_test[public], test_pred[public]),
        "private": per_target_r2(Y_test[private], test_pred[private]),
        "all_test": per_target_r2(Y_test, test_pred),
    }
    (out_dir / "results_matched_baseline.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame(history).to_csv(out_dir / "epoch_history.csv", index=False)
    np.save(out_dir / "test_pred_epoch200.npy", test_pred)

    # plots like DINOv3 writeup
    epochs = [h["epoch"] for h in history]
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, [h["train_mse"] for h in history], label="train MSE")
    plt.plot(epochs, [h["val_mse"] for h in history], label="val MSE")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("CLIP linear probe — MSE vs Epoch")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "clip_mse_vs_epoch.png", dpi=160)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, [h["val_weighted_R2"] for h in history], label="val weighted R²")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted $R^2$")
    plt.title("CLIP linear probe — Weighted $R^2$ vs Epoch")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "clip_weighted_r2_vs_epoch.png", dpi=160)
    plt.close()

    print(json.dumps(results, indent=2))
    print("wrote", out_dir / "results_matched_baseline.json")
    print("wrote", out_dir / "epoch_history.csv")
    print("wrote", out_dir / "clip_mse_vs_epoch.png")
    print("wrote", out_dir / "clip_weighted_r2_vs_epoch.png")


if __name__ == "__main__":
    main()
