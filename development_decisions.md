# Development Decision (Backbone and Data Augment)

## In SCC, shut down all kernels before running notebook if error is raised in training section.

## How to compare our result with those in Leaderboard?

In `test.csv`, there are two *usage*, private and public. Each usage gives ground truth of mass of biomass.
*PB* score is the weighted $R^2$ calculated via samples labeled as *private*, *LB* score is the weighted $R^2$ calculated via samples labeled as *public*.

## Learned Using Privileged Information (LUPI) [1]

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

When evaluating test dataset, since there is no NDVI labels in it, the NDVI prediction model is used to predict each image's NDVI data, and then image and NDVI information are sent into the main Biomass model.

| Result | LB | PB |
| --- | ---: | ---: |
| Baseline | 0.35 | 0.27 |
| LUPI | 0.53 | 0.49 |
| 1st Leaderboard: best in PB | 0.77 | 0.68 |
| 1st Leaderboard: submitted | 0.77 | 0.67 |

![Workflow v1](workflow_v1.png)

**2026/12/4** Success, improved in LB/PB

## Data Augmentation

Main Idea: *Why does data augmentation work? It broadens the distribution of training data, and this can reduce the gap between the training data and the test data.*

Textbook Section 36

Error is raised for some reason during training. When I increased the `cores` setting in scc interactive session from 1 to 2, the error does not occur. [2]

### Method of data transform

Original image size is  $2000 \times 1000$ (pixels), so we apply a random augmenting method to each view. Then split an original image to left view and right view, each is $1000 \times 1000$ (pixels). 

(Before the sequence described above, I first apply augmenting transform, then split the images to lef and right view)

1. Adjusted EV
2. Adjusted color temperature
3. Horizontal mirror
4. Vertical mirror

When applying test dataset, the image is also splited into left and right views and sent into the trained model.




## Hyperparameters (DINOv3_data_augmentation_v2.ipynb)

1. NUM_EPOCHS_MAIN: 20 for the biomass model.
2. NUM_EPOCHS_NDVI: 20 for the separate NDVI prediction head.
3. SEED: 42 for model initialization, image split, and training shuffles.
4. HF_MODEL_ID: `facebook/dinov3-vitl16-pretrain-lvd1689m`.
5. Image input: split each 2000 × 1000 image into left and right 1000 × 1000 views; transform each view independently and resize each to 224 × 224 pixels. Stack the two views for both heads during training, validation, and test inference.
6. Image normalization: convert each resized view to a tensor and use the model's `AutoImageProcessor.image_mean` and `image_std`. Validation and test views receive only resize, tensor conversion, and normalization.
7. Augmentation amount: `RATIO_AUG = 0.3`, yielding 86 augmented samples in addition to 285 original training images in the recorded run. Augmented samples are drawn only from the training subset.
8. Augmentation shares: 25% each for EV, color temperature, horizontal mirror, and vertical mirror. The recorded run allocated 22, 22, 21, and 21 samples, respectively.
9. Augmentation parameters: EV is sampled uniformly from `[-1.5, 1.5]`; color temperature from `[2500, 4500]` K relative to `NEUTRAL_KELVIN = 3100` K. A selected mirror transform flips with probability 1.0. The selected transform is applied independently to the left and right views before resize.
10. Train/validation split: 80% / 20% by image, using the fixed seed; augmentation is applied only to training images.
11. Batch size: 64 images for biomass training, NDVI training, validation, and test inference; each image contains two views.
12. DataLoader `num_workers`: 0 for biomass, NDVI, validation, and test loaders.
13. Backbone: frozen DINOv3 shared by both views and both heads. For each view, mean pool patch tokens after excluding CLS and register tokens (`feature_extraction_mode="avgpool"`); average the two view features before either head.
14. Biomass fusion MLP: LayerNorm, a `d+1 → 256 → d` bottleneck with GELU, and residual scale 0.1; the final linear head outputs five biomass values.
15. NDVI head: a separate `d → 1` linear layer without bias.
16. NDVI normalization: mean and population standard deviation (`ddof=0`) computed from the 285 original training images only; train/validation biomass inputs use measured NDVI, while test inference uses predicted NDVI.
17. Biomass optimizer: AdamW over the trainable fusion MLP and output head, learning rate `1e-3`, weight decay `0.1`.
18. NDVI optimizer: AdamW over the separate NDVI head, learning rate `1e-3`, weight decay `0.1`.
19. Training losses: biomass MSE and standardized NDVI MSE are optimized separately; there is no combined loss or `LAMBDA_NDVI` in this notebook.
20. Validation metric: global weighted $R^2$ across five biomass targets, with weights `[0.1, 0.1, 0.1, 0.2, 0.5]`.

## Fine Tune Direction

1. Hyperparamters related to data augmentation
2. Number of epoch for the two models.


## Reference
1. Meng, Lei, et al. "Learning using privileged information for food recognition." Proceedings of the 27th ACM international conference on multimedia. 2019.
2. Torralba, Antonio, Phillip Isola, and William T. Freeman. Foundations of computer vision. MIT Press, 2024.
