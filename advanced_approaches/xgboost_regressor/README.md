# DINOv3 + XGBoost (regressor-only)

Additive experiment package for CSIRO Image2Biomass. **Does not modify** [`baseline_DINOv3`](../baseline_DINOv3). Intended for a feature branch → PR → merge into `main`.

## What this is

Frozen **DINOv3 ViT-L/16** (`facebook/dinov3-vitl16-pretrain-lvd1689m`) avg-pool image features → **XGBoost** (five `XGBRegressor`s, one per biomass target).

Same evaluation protocol as the shared baselines:

| Item | Setting |
|------|---------|
| Backbone | Frozen DINOv3 ViT-L/16 LVD-1689M (Hugging Face) |
| Features | Mean of patch tokens (skip CLS + register tokens) |
| Split | Fixed **80/20**, seed **42** → **285 / 72** |
| Head | XGBoost only (no linear/MLP retrain here) |
| Metric | Competition weighted $R^2$ `[0.1, 0.1, 0.1, 0.2, 0.5]` |

Data augmentation and prompt/text branches are **out of scope** for this folder.

## Merge-safe layout

| Action | Detail |
|--------|--------|
| Branch | e.g. `feature/dinov3-xgboost` from latest `main` |
| Add | only `baseline_DINOv3_xgb/` |
| Do not edit | `baseline_DINOv3/`, `baseline_CLIP/`, `baseline_ResNet50/` |
| Do not commit | `outputs/cache_dinov3/*.npy`, weights (see `.gitignore`) |
| PR | open into `main`; resolve conflicts only if the same new path collides |

### PR checklist

1. Branch is up to date with `main`.
2. Diff is additive under `baseline_DINOv3_xgb/` only.
3. No HF tokens, no dataset images, no large `.npy` caches in the commit.
4. `results_xgb.json` / `LB_PB.csv` may be committed once the SCC run finishes (small files).

## Hugging Face access

The GitHub `baseline_DINOv3` notebook loads **local** Drive `.pth` files via `torch.hub`. This package loads the same LVD-1689M family from Hugging Face (gated).

1. Open [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) and accept the license.
2. Create a **read** token at [HF tokens](https://huggingface.co/settings/tokens).
3. On SCC:

```bash
pip install -U "huggingface_hub[cli]"
hf auth login
# or: export HF_TOKEN=hf_...
```

## SCC paths

| Role | Path |
|------|------|
| Code | `/projectnb/ec500wc/projects/project_team_9/baseline_DINOv3_xgb` |
| Data | `/projectnb/ec500wc/projects/project_team_9/CSIRO_image2biomass` |

## How to run

```bash
qrsh -P ec500wc -l gpus=1 -l gpu_c=7.0 -pe omp 4 -l h_rt=06:00:00
cd /projectnb/ec500wc/projects/project_team_9/baseline_DINOv3_xgb
export PATH="$HOME/.local/bin:$PATH"
module load python3/3.10.12
pip install --user -r requirements.txt   # once

python -u scc/extract_dinov3_features.py 2>&1 | tee logs/extract.log
python -u scc/train_xgb.py 2>&1 | tee logs/train_xgb.log
```

Batch:

```bash
mkdir -p logs outputs
qsub scc/run_xgb.qsub
```

## Outputs

After a successful run, `outputs/` contains:

- `cache_dinov3/` — feature matrices (gitignored)
- `results_xgb.json` — val / Public / Private metrics
- `LB_PB.csv` — one-row summary
- `xgb_models.joblib` — fitted boosters (gitignored)
- `test_pred_xgb.npy` — test predictions (gitignored)

## Results

Fill after SCC run. Compare to the existing GitHub linear LVD baseline (cite numbers from that write-up; do not retrain linear in this PR).

| Method | Val weighted $R^2$ | Public | Private |
|--------|--------------------|--------|---------|
| DINOv3 LVD + linear (`baseline_DINOv3`) | *(from existing run)* | *(from existing run)* | *(from existing run)* |
| DINOv3 LVD + XGBoost (this package) | TBD | TBD | TBD |

## XGBoost defaults

- `max_depth=4`, `learning_rate=0.05`, `n_estimators=500`
- `subsample=0.8`, `colsample_bytree=0.8`
- `early_stopping_rounds=50` on the 72-image val split
