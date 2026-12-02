# Kermany track — summary (updated 16 Nov 2026, evening)

Separate from the master plan (ChestX-ray14 → VinDr-CXR). Task: pediatric chest X-ray, 3 classes (normal / bacterial / viral), Kermany et al. 2018 data (Mendeley v2, 5,856 images, CC BY 4.0).

Research report (Claude Doc): https://claude.ai/artifact/AXYcGmb47w4Fd7MhjNT17B
Thesis chapter drafts, Ch. 1–6 (Claude Doc): https://claude.ai/artifact/GDCdXDVfizZXD5uqXfMZZJ
Slide deck, 15 slides + examiner Q&A: https://claude.ai/artifact/YSbJDFXnJQjewLZnXaKm9T
Code package (kermany_track.zip, delivered in chat): two executed notebooks (Kermany_3class_FAPL.ipynb = frozen features; Kermany_train_experiments.ipynb = self-contained data exploration + fine-tuning), src/, results/, work_e2e/, figures/, browser app (app/, run `python serve.py`).

## Setup
- Primary protocol: patient-disjoint split (4,183 / 697 / 976 images); official split only for comparison.
- Track F: frozen CXR DenseNet-121 (torchxrayvision, 3 views) + RAD-DINO embeddings + lung atlas (240 PSPNet masks, mean Dice 0.83). 150 runs on a 2-core CPU.
- Methods: supervised, Mean Teacher, MT + pseudo-labels (0.95), FAPL pre-specified (lung λ=0.6), FAPL calibrated lung gate (added after first runs; labeled data only), 3 ablations. Labels 5/10/25/100%, 3 seeds.
- Track E on CPU (training notebook): last 8 dense layers + norm + head fine-tuned (2.2 M of 7.0 M params), 250 steps at 10% labels (seeds 0, 1), 520 steps at 100%. Same code runs full fine-tuning on a GPU (MODE='full').

## Findings
- Deployable model (frozen features, supervised, 100% labels): pneumonia vs normal AUROC 0.990 (0.984–0.995); bacterial vs viral 0.794 (0.739–0.847); 3-class accuracy 76.1%. Screening threshold 0.32 → test sensitivity 98.5%, specificity 93.2%.
- Frozen features: Mean Teacher +0.013 macro AUROC over supervised at 5% and 10% labels (all seeds); +0.003 at 25%. FAPL ties Mean Teacher (within ±0.001). kNN gate +2–3 pts pseudo-label precision; lung gate at chance (AUROC ~0.47) and, at λ=0.6, removes nearly all pneumonia pseudo-labels.
- Partial fine-tuning: worse than frozen everywhere (10% labels: sup 0.851 vs 0.874, MT 0.828 vs 0.888, FAPL 0.832 vs 0.887; 100%: 0.873 vs 0.907). MT −0.023 and FAPL −0.019 vs supervised fine-tuning in both seeds — viral class collapses (viral sensitivity 0–10%); FAPL kept no viral pseudo-label at any refresh. kNN gate still raised precision (e.g. 83.6→90.2%); lung gate 0.49–0.69. Fine-tuned model not exported (validation 0.890 vs 0.931).
- Official split reads ~0.05 macro AUROC higher (0.955 vs 0.907). Not caused by shared patient IDs (shared 0.928 vs not 0.977 bact-vs-viral); the official test folder is far easier to subtype (0.995 vs 0.768 for the same patient-split model).
- All 1,349 official-train normals carry a Photoshop ICC profile; no pneumonia image does (possible shortcut; app decodes without colour management).

## Next steps
1. Run Kermany_train_experiments.ipynb on the department GPU (MODE='full') and add class-balanced pseudo-labelling (per-class quota / distribution alignment) so the viral class cannot vanish.
2. External pediatric test set (e.g. PediCXR).
3. Radiologist review of 50 model–label disagreements.
