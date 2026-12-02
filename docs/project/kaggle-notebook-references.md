# Kaggle reference notebooks — what to reuse for the thesis (18 Nov 2026)

Five Kaggle notebooks shared by the team as idea sources. All are Keras/TF1-era (fit_generator, matterport Mask R-CNN), so re-implement ideas in PyTorch rather than running them as-is. Cite them as code references (grey literature), not in the Q1 literature matrix; cite the underlying papers (U-Net, Ronneberger 2015; Mask R-CNN, He 2017; Montgomery/Shenzhen sets, Jaeger 2014; Shenzhen masks, Stirenko 2018 arXiv).

| # | Notebook | What it does | Reuse for us |
|---|---|---|---|
| 1 | U-Net lung segmentation (Montgomery + Shenzhen) | U-Net 512×512, Dice loss, trained on 15×15-dilated lung masks; 50 test images per set | Lung masks for the FAPL lung gate and for checking RSNA boxes/CAMs against the lung field. Use torchxrayvision PSPNet first; train this U-Net only if PSPNet fails on AP/portable films |
| 2 | Lung opacity classification, transfer learning | Frozen ImageNet VGG16 + BN + GAP + dense head; 3 RSNA classes; balanced sampling; 2-pass test-time augmentation | Weak ImageNet baseline row vs CXR-pretrained backbones; 3-class framing (matches Not Normal pool question); TTA averaging for teacher predictions |
| 3 | Mask R-CNN fork of Henrique Mendonça v8 (stage 1, LB 0.162) | COCO-pretrained ResNet-50 Mask R-CNN at 256 px; heads then all layers; light imgaug | Detection context only |
| 4 | CNN segmentation + connected components | Boxes painted as masks; residual encoder, ×16 upsample; IoU+BCE loss; cosine LR; connected components → boxes; confidence = mean prob in box | (a) CAM → threshold → connected components → boxes for the planned CAM-vs-box check (pointing game + IoU); (b) optional box-mask auxiliary head on the labelled fraction (ablation) |
| 5 | Mask R-CNN + COCO transfer (stage 2, LB 0.155) | Same as 3; anchors 16–128, conf 0.78, best epoch by val loss (epoch 13) | Detection context; augmentation recipe |

## Light augmentation recipe (notebooks 3/5) — candidate "weak" view for Mean Teacher / FixMatch
Affine scale 0.98–1.04, translate x ±2% / y ±4%, rotate ±2°, shear ±1° (or piecewise affine 0.001–0.025); brightness ×0.9–1.1 or contrast 0.9–1.1; Gaussian blur σ ≤ 0.1 or sharpen α ≤ 0.1. No flips in these two; notebooks 2 and 4 use horizontal flip (questionable for CXR because of heart side).

## Do not copy
- Random image-level splits (all five). Our EDA: 58% of test images have their patient in train under a random split. Kaggle patientId is per image, not per patient.
- Kaggle leaderboard scores (mAP over IoU 0.4–0.75, stage 1 vs stage 2 test sets) are not comparable with our AUROC or with AP50 in papers.
- Kaggle stage labels differ from the adjudicated "Calculated" labels we use.
- Notebook 2: validation generator applies training augmentation; ReduceLROnPlateau min_lr equals the starting LR, so it never reduces.
- Notebook 1: validation on a single image; test split = first 50 files by glob order.
