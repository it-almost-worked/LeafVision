# Background robustness

The [background experiment](../results/final_experiment/final_background_summary.csv) compares four models on the same 10,449 test photos with valid masks. Another 260 photos had [invalid masks](../results/final_experiment/invalid_masks.csv) and were excluded from the paired comparison.

- [Accuracy across backgrounds](figures/accuracy_heatmap.png) and [macro-F1](figures/macro_f1_heatmap.png) show the effect of replacing the background. The background-only row measures predictions after removing the leaf.
- [Augmentation impact](figures/augmentation_impact.png) compares performance on original and modified photos.
- [Grad-CAM examples](figures/gradcam_background_comparison.png) show how the maps change for a single leaf.
- [Grad-CAM localization](figures/gradcam_localization.png) summarizes [489 photos per model](../results/final_experiment/gradcam_summary.csv). Localization lift divides the fraction of Grad-CAM intensity on the leaf by the fraction of image area covered by the leaf. A value above 1 indicates greater average intensity inside the mask.

[Training histories](../results/training/) contain validation metrics. The [experiment notebook](../experiment.ipynb) generates the full prediction logs and intermediate checkpoints locally.
