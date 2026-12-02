# Baseline, CLIP (matched to ResNet / DINOv3)

2026/11/26

## Setup

Frozen **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`) with a **bias-free linear head** that predicts all five biomass targets. This run follows the same shared baseline protocol as the team ResNet-50 and DINOv3 linear-probe baselines.

### Dataset (SCC)

| Role | Path |
|------|------|
| Code | `/projectnb/ec500wc/projects/project_team_9/baseline_CLIP` |
| Data | `/projectnb/ec500wc/projects/project_team_9/CSIRO_image2biomass` |

## Shared baseline protocol

| Item | Setting |
|------|---------|
| Probing | Frozen backbone, train head only |
| Head | `nn.Linear(D, 5, bias=False)` |
| Split | Fixed **80/20** random split → **285 / 72**, seed **42** |
| Epochs | **200** |
| Batch size | **64** (CLIP embedding extraction still uses 32 + cache) |
| Optimizer | AdamW, `lr=1e-3`, `weight_decay=0.1` |
| Loss | Unweighted **MSE** on grams |
| Metric | Competition globally weighted $R^2$ |
| Logging | Each epoch: train MSE, val MSE, val weighted $R^2$ |
| Checkpoint | **Epoch-200** weights for Public / Private |
| Seed | Python / NumPy / PyTorch / CUDA = 42 |

Backbone-specific preprocessing (CLIPProcessor) remains CLIP-native, analogous to ImageNet norm for ResNet/DINOv3.

**Feature handling (important):** use CLIP's native L2-normalized image embeddings **without** `StandardScaler` / zero-meaning. DINOv3 also trains `bias=False` on raw backbone features. Centering features + `bias=False` cannot fit nonzero target means (prior matched run failed with val $R^2\approx-1$ for this reason).

## Expectation

With the matched protocol (and no feature centering), CLIP / ResNet-50 / DINOv3 results are comparable on val / Public / Private weighted $R^2$ and on MSE / $R^2$ epoch curves.

## How to run (SCC)

```bash
qrsh -P ec500wc -l gpus=1 -l gpu_c=7.0 -pe omp 4 -l h_rt=04:00:00
cd /projectnb/ec500wc/projects/project_team_9/baseline_CLIP
export PATH="$HOME/.local/bin:$PATH"
module load python3/3.10.12
python scc/train_clip_scc.py
```

Or:

```bash
jupyter nbconvert --to notebook --execute baseline_CLIP.ipynb \
  --output baseline_CLIP_matched_run.ipynb \
  --ExecutePreprocessor.timeout=7200 \
  --ExecutePreprocessor.kernel_name=python3
```

Batch:

```bash
mkdir -p logs outputs
qsub scc/run_clip.qsub
```

## Outputs

After a matched run, `outputs/` should contain:

- `epoch_history.csv`
- `clip_mse_vs_epoch.png`
- `clip_weighted_r2_vs_epoch.png`
- `results_matched_baseline.json`
- `clip_linear_probe_epoch200.pt`
- `test_pred_epoch200.npy`

## Note on older CLIP runs

Earlier CLIP experiments (GroupKFold + Ridge/MLP, 60 epochs, weighted MSE) are **not** the shared baseline. Keep them only as an appendix if needed. Use this matched protocol for backbone comparison tables.
