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

Textbook Section 36

## Hyperparameters (DINOv3_data_augmentation_v1.ipynb)

1. NUM_EPOCHS: 100
2. SEED: 42
3. HF_MODEL_ID: `facebook/dinov3-vitl16-pretrain-lvd1689m`
4. Image size: 224 × 224 pixels
5. Train/validation split: 80% / 20%
6. Batch size: 64
7. DataLoader num_workers: 2
8. Fine-tuned Transformer blocks (`last_n`): 2
9. LAMBDA_NDVI: 0.1 (NDVI-assisted run only)
10. Optimizer: AdamW
11. Backbone block and output norm learning rate: `1e-5`
12. Biomass and NDVI head learning rate: `1e-3` (the biomass-only run has no NDVI head)
13. Weight decay: 0.01
14. Training loss: biomass MSE + `LAMBDA_NDVI` × standardized NDVI MSE; biomass MSE only for the no-auxiliary run
