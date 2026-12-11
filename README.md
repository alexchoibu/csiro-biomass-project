# Pasture Dry Biomass Estimation from Top-View RGB Images (CSIRO - Image2Biomass Prediction Competition)
Code repository for attempting the CSIRO image2biomass challenge for a Boston University EC 500 project

## Main Pipeline (`main.ipynb`)

**To run the full project, you only need `main.ipynb` and the `CSIRO_image2biomass/` dataset** (plus the installed packages and model access below). `main.ipynb` is self-contained and does not depend on any other files in this repository.

What `main.ipynb` does:
1. Splits each photo into left and right views.
2. Extracts frozen **DINOv3** image features and averages the two views.
3. Applies training data augmentation.
4. Trains a linear head to predict **NDVI** from the image features and appends that predicted NDVI to the features.
5. Fits a **TabPFN v3** regressor to predict the five biomass targets and saves predictions, scores (`LB_PB.csv`), and plots to `outputs/`.

Other top-level files:
- `outputs/` — Saved predictions, scores (`LB_PB.csv`), training histories, and plots from `main.ipynb`.
- `workflow_v1.png` and `workflow_diagram.drawio` — Pipeline overview diagram and its editable source file.
- `LICENSE_DINOv3.md` and `LICENSE_TABPFN.md` — License files for DINOv3 and TabPFN.

---

## Additional Files

The remaining folders contain individual experiments that contributed to the final pipeline in `main.ipynb` (baselines, feature/augmentation tests, regressor comparisons, and fine-tuning tests):

### `baseline_approaches/`
Starting baseline models used before adding two-view features, NDVI prediction, augmentation, and TabPFN.
- `baseline_hyperparamters.md` — Shared baseline training settings.
- `ResNet50/` — ResNet-50 baseline notebook, training plot, and test predictions.
- `CLIP/` — Frozen CLIP ViT-B/32 linear-probe baseline (notebook, SCC cluster scripts, cached embeddings, plots, logs, and saved scores).
- `DINOv3/` — Frozen DINOv3 linear-probe baseline notebook, notes, and plots comparing the satellite-pretrained and web-pretrained DINOv3 weights.

### `advanced_approaches/`
Experiments built on top of the frozen DINOv3 backbone to test individual improvements.
- `augment_ndvi/` — Development notebook that adds two-view splitting, training data augmentation, and predicted NDVI (LUPI), plus `development_decisions.md` documenting our experiment log.
- `tabpfn_other_regressors/` — Notebook and outputs comparing different tabular regressors (Linear Regression, Ridge, Random Forest, Extra Trees, SVR, XGBoost, and TabPFN v3) on the same DINOv3 + predicted NDVI features.
- `xgboost_regressor/` — Standalone SCC scripts, requirements, and outputs for running XGBoost on the same two-view DINOv3 + predicted NDVI + augmentation features.
- `lora_tuning/` — Notebook and outputs for fine-tuning DINOv3 attention layers with LoRA instead of keeping the backbone frozen.

### `notations_and_functions/`
LaTeX reference document (`main.tex`, `main.pdf`, and `references.bib`) defining the dataset notation, loss functions, and weighted $R^2$ metric used across our experiments.

---

## Installation and Setup

### 1. Environment and Packages

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install torch torchvision transformers huggingface_hub pillow numpy pandas scikit-learn xgboost tabpfn joblib matplotlib tqdm
```

To run the LoRA notebook (`advanced_approaches/lora_tuning/main_lora.ipynb`), also install `peft`:

```bash
pip install peft
```

### 2. Model Access

1. **DINOv3 (Hugging Face):** Accept the license for `facebook/dinov3-vitl16-pretrain-lvd1689m` on Hugging Face, then log in:
   ```bash
   hf auth login
   ```
2. **TabPFN v3:** Set your TabPFN token in your shell before running the notebook:
   ```bash
   export TABPFN_TOKEN="your_token_here"
   ```

### 3. Data

<p align="center">
   <img width="250" height="125" alt="ID7850481" src="https://github.com/user-attachments/assets/6f619e2b-0b5f-4909-bf6e-209663f7ad1f" />
   <img width="250" height="125" alt="ID61833032" src="https://github.com/user-attachments/assets/7e01f36c-2fcf-4439-9514-8e9e013c6083" />
   <img width="250" height="125" alt="ID147528735" src="https://github.com/user-attachments/assets/fa6e06cb-d12e-456b-a05e-5377eee3f21f" />
   <br>
   <em>Example Training Images</em>
</p>

Either download the [CSIRO Image2Biomass dataset](https://www.kaggle.com/competitions/csiro-biomass/data) from Kaggle and place it in a folder named `CSIRO_image2biomass/` at the root of the repository:

```text
CSIRO_image2biomass/
├── train/
├── test/
├── train.csv
└── test.csv
```

Or, run on the Boston University SCC with access to the dataset saved at /projectnb/ec500wc/projects/project_team_9/CSIRO_image2biomass/.

### 4. Running the Code

- **Main pipeline:** Open `main.ipynb` from the root of the repository and run all cells. Outputs are saved to `outputs/`.
- **XGBoost scripts (optional):** From `advanced_approaches/xgboost_regressor/`, run:
  ```bash
  python scc/extract_dinov3_features.py --data-root ../../CSIRO_image2biomass
  python scc/train_xgb.py
  ```
