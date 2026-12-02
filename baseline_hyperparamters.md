| Comparison item | Parameters |
|---|---|
| Regression head and output constraints | **CLIP:** Ridge or a one-hidden-layer MLP. Both constrain Green, Dead, and Clover to be nonnegative and derive GDM and Total by summation. **ResNet-50 / DINOv3:** One bias-free linear layer directly predicts all five targets. |
| Train / validation split | **CLIP:** Five-fold `GroupKFold` by `Sampling_Date`, followed by a final fit on all 357 training images. **ResNet-50 / DINOv3:** Fixed 80/20 random split with 285 training and 72 validation images. |
| Training epochs | **CLIP:** MLP uses 40 epochs per fold and 60 for the final fit. Ridge has no epoch setting. **ResNet-50 / DINOv3:** 200 epochs per run. |
| Weight decay / regularization | **CLIP:** MLP uses `weight_decay=1e-4`. Ridge selects `alpha` by out-of-fold weighted R². **ResNet-50 / DINOv3:** `weight_decay=0.1`. |
| Training objective | **CLIP:** MLP uses target-weighted MSE. Ridge fits `log1p`-transformed targets. **ResNet-50 / DINOv3:** Unweighted MSE on targets in grams. |
| Random seed usage | **CLIP:** Uses `42` for PyTorch, NumPy, and Ridge `random_state`. **ResNet-50 / DINOv3:** Also seed Python and CUDA and use a dedicated generator for the split. DINOv3 also uses dedicated DataLoader generators. |
| Image preprocessing | **CLIP:** Uses pretrained `CLIPProcessor` resize, center crop, and normalization. **ResNet-50 / DINOv3:** Resize directly to `224 × 224` and apply ImageNet normalization. |
| Image processing batch size | **CLIP:** Extracts image embeddings in batches of 32 and caches them. **ResNet-50 / DINOv3:** Run the backbone on image batches of 64. |
| Validation return values | **CLIP:** `weighted_r2()` returns a scalar, and `per_target_r2()` returns a dictionary. MLP cross-validation also returns predictions and the best validation score. **ResNet-50 / DINOv3:** `evaluate()` returns `(epoch_loss, weighted_r2, wrss, wtss)`. |
| Model selection | **CLIP:** Ridge selects `alpha` by out-of-fold weighted R². The MLP keeps the best validation weights per fold and uses epoch 60 for the final fit. **ResNet-50 / DINOv3:** Test inference uses the epoch-200 checkpoint. |