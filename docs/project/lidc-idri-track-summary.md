# LIDC-IDRI track — handcrafted features + semi-supervised learning (28 Nov 2026)

Notebook: LIDC_IDRI_handcrafted_SSL.ipynb (52 cells), built in chat 28 Nov 2026. Tested end-to-end on 40 real patients (109 nodules) downloaded from the TCIA API. Not yet run on the full cohort.

## Data and labels
- Annotations come from pylidc's bundled database (1,010 patients / 1,018 scans). The readers' outlines are clustered into nodules, and the 50% consensus mask is used.
- Label = median malignancy of the readers: above 3 → malignant (1), below 3 → benign (0), exactly 3 → ambiguous, which goes into the unlabelled pool.
- Radiologists' semantic ratings are never used as features (same readers as the label).
- CT series are streamed from TCIA (getImage), processed, then deleted, so the run fits on Kaggle/Colab disks. Downloads retry because TCIA resets connections now and then.
- pylidc 0.2.3 needs patches on new stacks: np.int/np.float/np.bool aliases and configparser.SafeConfigParser (removed in Python 3.12).

## Preprocessing
DICOM → HU, clip to [-1024, 3071] → classical lung mask (−320 HU, remove outside air, two largest components, 8 mm closing) → distance to pleura → crop around the nodule → 1 mm isotropic resampling → 48³ patch.

## Features
- 506 features implemented in the notebook itself, in 24 families: shape 3-D/2-D, Zernike, Fourier, radial distance, fractal, first-order, HU composition, margin/perinodular, gradient, GLCM, GLRLM, GLSZM, GLDM, NGTDM (IBSI definitions, 13 directions), Haralick, 2-D GLCM, LBP on 3 planes, HOG, Gabor, Laws, Tamura, LoG, wavelet, and context.
- Plus 1,118 PyRadiomics features (original + LoG + wavelet images) = 1,624 in total.

## Semi-supervised learning protocol
- Feature pipeline is fitted per run: NaN filter, quantile scaling and |r| > 0.95 correlation filter on L ∪ U; mutual-information top-60 on L only.
- 15 methods:
  - supervised: LR, SVM, RF, XGB
  - PCA(L∪U)+LR
  - self-training: SelfTrain-LR/RF, BalancedST-RF, AgreeST-RF (FAPL-style gates: class-adaptive confidence + kNN agreement with true labels)
  - graph: LabelProp/LabelSpread kNN/RBF, LabelSpread→RF
  - CoTrain-RF (view A shape/intensity, view B texture) and TriTrain-RF
- Test set = 1 of 5 StratifiedGroupKFold folds, grouped by patient. Label budgets are nested by patient: 5/10/20/30/50/100%.
- U2 = hidden labels + ambiguous nodules (default); U1 = hidden labels only (ablation). 10 seeds; Wilcoxon test with Holm correction against each method's own supervised baseline. Hidden labels are used only to audit pseudo-label precision.
- Ablations: unlabelled pool (U1/U2/ambiguous only) and feature family groups.

## Status
The quick test (40 patients) ran without errors. Its AUCs (around 0.96–1.0) come from a test set of about 15 nodules and mean nothing. The full run is estimated at about 4–5 hours on 4 CPUs. Patches and features are cached; the experiment loop is not.
