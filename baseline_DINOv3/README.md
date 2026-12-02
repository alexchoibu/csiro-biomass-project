# Baseline, DINOv3

2026/11/20

## Setup

In `baseline_DINOv3.ipynb`, we used DINOv3 ViT-L/16 as the backbone and loaded two sets of weights to it. These two sets of weight are:

- SAT493M: Top-viewed satellite images similar to `CSIRO_image2biomass` dataset, but amount of images is relatively small.
- LVD1689M: Web images, but amount of images is relatively large.

Due to the size of model and pre-trianed weights, they are not uploaded to scc. A google drive link is provide: [Model and Weight](https://drive.google.com/file/d/1YhWOKpEbYkPRE5IVpZu0nLea2-ZuvQJ4/view?usp=sharing)

## Expectation

Since both sets of weight has its adventage and disadventage, we want to compare the model performance trained by them. By comparing, I mean comparing their training loss (MSE) and accuracy (weighted $R_2$) in each epoch.

## Result

### Training Loss vs. Epoch
![MSE](../outputs/dinov3_vitl16_sat_vs_lvd_mse.png)


### Accuracy vs. Epoch
![Weighted_R2](../info_figs/dinov3_vitl16_sat_vs_lvd_weighted_r2.png)

If ViT will be used in the next step of our project, we will choose weight pretrained on LVD-1689M, since above figures shows that the general performance of LVD-1689M's run is better.