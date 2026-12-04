# Development Decision (Backbone and Data Augment)

## How to compare our result with those in Leaderboard?

In `test.csv`, there are two *usage*, private and public. Each usage gives ground truth of mass of biomass.
*PB* score is the weighted $R^2$ calculated via samples labeled as *private*, *LB* score is the weighted $R^2$ calculated via samples labeled as *public*.

## Learned Using Privileged Information (LUPI)

There are some labels only existed in training dataset, such as location of the photo, NDVI, average height of vegetation. We used the following two labels:

1. NDVI: 

    Name: Normalized Difference Vegetation Index

    Equation: 

    $$ NDVI = \frac{NIR-Red}{NIR+Red} $$

    Reason: NDVI reflect percentage of vegetation covered area; thus, amount of total biomass is directly related to this value. By utilizing this label, we expect the model to learn RGB features correlated with vegetation greeness, which helps improve biomass prediciton.

2. Average Height (not implemented yet):
    Unit: cm

**2026/12/3** We want to compare the loss (MSE) and accuracy (weighted R2) of the model trained with and without these two training only labels. **2026/12/4** Failed, using NDVI does not provide improvement in evaluation, difference is less than 1%. 

**2026/12/3** When the last two transformer blocks are unfreezed, 200 epoch is too much (overfitting occured at epoch=100).

**2026/12/4** found a new paper, start new experiment: trian a NDVI semantic encoder alongside the image encoder, then use a bottleneck MLP to do a learnable shared layer, which taking in predicted biomass and predicted NDVI.

Independent NDVI Prediction Model: a frozen DINOv3 backbone and a trainable linear head predict standardized NDVI from RGB images. NDVI mean and standard deviation are computed from the training subset; the model supplies NDVI estimates for test images, which have no NDVI labels.
Biomass Prediction Model: a frozen DINOv3 backbone extracts image features, which are fused with standardized NDVI by a shared trainable residual bottleneck MLP before a five-output linear regression head. Training and validation use measured NDVI; test inference uses NDVI predicted by the independent model.

For image feature vector $z \in \mathbb{R}^{d}$ and standardized NDVI $\tilde n$, the biomass model computes

$$
h = z + 0.1\,W_{\mathrm{up}}\,\operatorname{GELU}\!\left(W_{\mathrm{down}}[\operatorname{LayerNorm}(z);\tilde n]\right),
\qquad
\hat{\mathbf y} = W_{\mathrm{out}}h + b \in \mathbb{R}^{5}.
$$

Here $W_{\mathrm{down}}$ maps $d+1$ inputs to 256 hidden units, $W_{\mathrm{up}}$ maps 256 units back to $d$, and $[\,;\,]$ denotes concatenation. The five outputs follow the notebook's biomass target order.

**2026/12/4** Success, improved in LB/PB

## Data Augmentation

Main Idea: *Why does data augmentation work? It broadens the distribution of training data, and this can reduce the gap between the training data and the test data.*

Textbook Section 36

## Hyperparameters (DINOv3_data_augmentation.ipynb)

1. NUM_EPOCHS_MAIN: 20 for the biomass model.
2. NUM_EPOCHS_NDVI: 20 for the independent NDVI predictor.
3. SEED: 42 for model initialization, image split, and training shuffles.
4. HF_MODEL_ID: `facebook/dinov3-vitl16-pretrain-lvd1689m`.
5. Image size: 224 × 224 pixels. RGB normalization uses the model's `AutoImageProcessor.image_mean` and `image_std`.
6. Image transforms: resize, tensor conversion, and normalization; no random augmentation is applied yet.
7. Train/validation split: 80% / 20% by image, using the fixed seed.
8. Batch size: 64 for biomass training, NDVI training, validation, and test inference.
9. DataLoader `num_workers`: 2 for biomass and test loaders; 0 for NDVI loaders.
10. Backbone: frozen DINOv3; mean pool patch tokens after excluding CLS and register tokens (`feature_extraction_mode="avgpool"`).
11. Biomass fusion MLP: LayerNorm, a `d+1 → 256 → d` bottleneck with GELU, and residual scale 0.1; the final linear head outputs five biomass values.
12. NDVI head: a separate `d → 1` linear layer without bias.
13. NDVI normalization: mean and population standard deviation (`ddof=0`) computed from the training images only; train/validation biomass inputs use measured NDVI, while test inference uses predicted NDVI.
14. Biomass optimizer: AdamW over the trainable fusion MLP and output head, learning rate `1e-3`, weight decay `0.1`.
15. NDVI optimizer: AdamW over the independent NDVI head, learning rate `1e-3`, weight decay `0.1`.
16. Training losses: biomass MSE and standardized NDVI MSE are optimized separately; there is no combined loss or `LAMBDA_NDVI` in this notebook.
17. Validation metric: global weighted $R^2$ across five biomass targets, with weights `[0.1, 0.1, 0.1, 0.2, 0.5]`.
