#!/usr/bin/env python
"""Train XGBoost on teammate-matched DINOv3 two-view + NDVI features.

Reads caches from extract_dinov3_features.py (cache_dinov3_twoview_ndvi/).
Fits one XGBRegressor per target (same multi-output setup as their sklearn sweep,
with XGB-specific early stopping on the held-out val split).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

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

SCC_BASE = Path("/projectnb/ec500wc/projects/project_team_9/baseline_DINOv3_xgb")
DEFAULT_MODEL = "facebook/dinov3-vitl16-pretrain-lvd1689m"
CACHE_NAME = "cache_dinov3_twoview_ndvi"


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


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def make_regressor(seed: int, n_estimators: int, max_depth: int, lr: float, early_stopping: int):
    return XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=lr,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=seed,
        n_jobs=4,
        early_stopping_rounds=early_stopping,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=SCC_BASE)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-estimators", type=int, default=500)
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--early-stopping-rounds", type=int, default=50)
    args = ap.parse_args()

    project_root = args.project_root
    out_dir = args.out_dir if args.out_dir is not None else (project_root / "outputs")
    if not project_root.exists():
        out_dir = Path("outputs") if args.out_dir is None else args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / CACHE_NAME

    required = [
        "X_train.npy",
        "y_train.npy",
        "X_val.npy",
        "y_val.npy",
        "X_test.npy",
        "y_test.npy",
        "test_usage.json",
        "meta.json",
    ]
    for name in required:
        p = cache_dir / name
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing {p}. Run scc/extract_dinov3_features.py first (two-view+NDVI)."
            )

    X_tr = np.load(cache_dir / "X_train.npy")
    Y_tr = np.load(cache_dir / "y_train.npy")
    X_va = np.load(cache_dir / "X_val.npy")
    Y_va = np.load(cache_dir / "y_val.npy")
    X_test = np.load(cache_dir / "X_test.npy")
    Y_test = np.load(cache_dir / "y_test.npy")
    usage = np.array(json.loads((cache_dir / "test_usage.json").read_text(encoding="utf-8")), dtype=str)
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))

    print(
        f"features: train={X_tr.shape} val={X_va.shape} test={X_test.shape} "
        f"(expected ~1025 = 1024 DINO + NDVI)"
    )
    print("meta:", json.dumps({k: meta[k] for k in (
        "feature_extraction_mode", "includes_predicted_ndvi", "ratio_aug",
        "n_train_expanded", "n_val", "split",
    ) if k in meta}))

    models = []
    best_iterations = []
    val_pred = np.zeros_like(Y_va)
    for i, name in enumerate(TARGET_NAMES):
        print(f"fitting XGBRegressor for {name}...")
        model = make_regressor(
            seed=args.seed + i,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            lr=args.learning_rate,
            early_stopping=args.early_stopping_rounds,
        )
        model.fit(
            X_tr,
            Y_tr[:, i],
            eval_set=[(X_va, Y_va[:, i])],
            verbose=False,
        )
        val_pred[:, i] = model.predict(X_va)
        best_iterations.append(int(getattr(model, "best_iteration", args.n_estimators - 1)) + 1)
        models.append(model)
        print(f"  best_iteration≈{best_iterations[-1]}")

    train_pred = np.column_stack([m.predict(X_tr) for m in models])
    test_pred = np.column_stack([m.predict(X_test) for m in models])

    public = usage == "Public"
    private = usage == "Private"
    results = {
        "protocol": {
            "backbone": args.model_id,
            "features": "two-view avgpool + predicted NDVI (teammate regressor match)",
            "head": "five XGBRegressor (one per target)",
            "split": meta.get("split", "torch.random_split 80/20"),
            "ratio_aug": meta.get("ratio_aug"),
            "n_train_expanded": meta.get("n_train_expanded"),
            "n_val": meta.get("n_val"),
            "feature_dim": int(X_tr.shape[1]),
            "xgb": {
                "max_depth": args.max_depth,
                "learning_rate": args.learning_rate,
                "n_estimators": args.n_estimators,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "early_stopping_rounds": args.early_stopping_rounds,
                "best_iterations": best_iterations,
            },
        },
        "train": {
            "mse": mse(Y_tr, train_pred),
            **per_target_r2(Y_tr, train_pred),
        },
        "val": {
            "mse": mse(Y_va, val_pred),
            **per_target_r2(Y_va, val_pred),
        },
        "public": per_target_r2(Y_test[public], test_pred[public]),
        "private": per_target_r2(Y_test[private], test_pred[private]),
        "all_test": per_target_r2(Y_test, test_pred),
        "note": "Features aligned with feat/regressor-sweep sklearn/TabPFN heads; head is XGBoost.",
    }

    models_path = out_dir / "xgb_models.joblib"
    joblib.dump(
        {
            "models": models,
            "target_names": TARGET_NAMES,
            "model_id": args.model_id,
            "feature_cache": CACHE_NAME,
        },
        models_path,
    )
    np.save(out_dir / "test_pred_xgb.npy", test_pred)
    np.save(out_dir / "val_pred_xgb.npy", val_pred)
    results_path = out_dir / "results_xgb.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    summary = pd.DataFrame(
        [
            {
                "method": "DINOv3_twoView_NDVI_XGBoost",
                "val_weighted_R2": results["val"]["weighted_R2"],
                "val_mse": results["val"]["mse"],
                "public_weighted_R2": results["public"]["weighted_R2"],
                "private_weighted_R2": results["private"]["weighted_R2"],
            }
        ]
    )
    summary.to_csv(out_dir / "LB_PB.csv", index=False)

    print(json.dumps(results, indent=2))
    print("wrote", results_path)
    print("wrote", models_path)
    print("wrote", out_dir / "LB_PB.csv")


if __name__ == "__main__":
    main()
