# csiro-biomass-project
Code repository for attempting the CSIRO image2biomass challenge for a Boston University EC 500 project

## Top-Level Files

- `main.ipynb` — Our final pipeline. It splits each photo into left and right views, extracts frozen DINOv3 image features, applies training data augmentation, predicts NDVI from the image features, and uses a TabPFN v3 regressor to predict the five biomass targets.
- `outputs/` — Saved predictions, Public/Private scores (`LB_PB.csv`), training histories, and plots from `main.ipynb`.
- `workflow_v1.png` and `workflow_diagram.drawio` — Pipeline overview diagram and its editable source file.
- `LICENSE_DINOv3.md` and `LICENSE_TABPFN.md` — License files for DINOv3 and TabPFN.
- `.gitignore` — Lists local/cache files ignored by Git.

---

## `baseline_approaches/`

Contains our starting baseline models before adding two-view features, NDVI prediction, augmentation, and TabPFN.

- `baseline_hyperparamters.md` — Shared baseline training settings.
- `ResNet50/` — ResNet-50 baseline notebook, training plot, and test predictions.
- `CLIP/` — Frozen CLIP ViT-B/32 linear-probe baseline, including the notebook, SCC cluster scripts, cached embeddings, plots, logs, and saved scores.
- `DINOv3/` — Frozen DINOv3 linear-probe baseline notebook, notes, and plots comparing the satellite-pretrained and web-pretrained DINOv3 weights.

---

## `advanced_approaches/`

Contains all the improved methods and experiments built on top of the frozen DINOv3 backbone.

- `augment_ndvi/` — Development notebook that adds two-view splitting, training data augmentation, and predicted NDVI (LUPI), along with `development_decisions.md` documenting our experiment log.
- `tabpfn_other_regressors/` — Notebook and outputs comparing different tabular regressors (Linear Regression, Ridge, Random Forest, Extra Trees, SVR, XGBoost, and TabPFN v3) on the same DINOv3 + predicted NDVI features.
- `xgboost_regressor/` — Standalone SCC scripts, requirements, and outputs for running XGBoost on the same two-view DINOv3 + predicted NDVI + augmentation features.
- `lora_tuning/` — Notebook and outputs for fine-tuning DINOv3 attention layers with LoRA instead of keeping the backbone frozen.

---

## `notations_and_functions/`

Contains the LaTeX document (`main.tex`, `main.pdf`, and `references.bib`) defining the dataset notation, loss functions, and weighted $R^2$ metric used across our experiments.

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

Place the CSIRO Image2Biomass dataset in a folder named `CSIRO_image2biomass/` at the root of the repository:

```text
CSIRO_image2biomass/
├── train/
├── test/
├── train.csv
└── test.csv
```

### 4. Running the Code

- **Main pipeline:** Open `main.ipynb` from the root of the repository and run all cells. Outputs are saved to `outputs/`.
- **XGBoost scripts:** From `advanced_approaches/xgboost_regressor/`, run:
  ```bash
  python scc/extract_dinov3_features.py --data-root ../../CSIRO_image2biomass
  python scc/train_xgb.py
  ```
