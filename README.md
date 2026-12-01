# Thesis-Works — Semi-Supervised Learning for Lung Disease Detection on Chest X-rays

Code, notebooks, results and documents for an undergraduate thesis / final-year design project (FYDP) on **semi-supervised learning (SSL) for lung disease classification**, with adult pneumonia on the RSNA Pneumonia Detection Challenge data as the main track.

> **Research question:** can unlabelled chest X-rays — including mismatched and local hospital images — improve a classifier trained with only a small fraction of labels, and can pseudo-labels be made more reliable than confidence-only filtering?

---

## Proposed method — FAPL

**FAPL** (feature-agreement pseudo-labelling) extends the Mean Teacher framework. An EMA teacher proposes pseudo-labels for unlabelled images, and a pseudo-label is kept only when it passes three gates:

1. **Confidence** — class-adaptive thresholds on the teacher's probability
2. **Feature agreement** — a kNN vote in a frozen foundation-model feature space (RAD-DINO) agrees with the teacher
3. **Anatomical plausibility** — the Grad-CAM evidence falls inside the lung mask

**Base (mother) paper:** SRC-MT — Liu Q. et al., *IEEE TMI* 39(11):3429–3440, 2020, DOI [10.1109/TMI.2020.2995518](https://doi.org/10.1109/TMI.2020.2995518).

### Research gaps addressed
| Gap | Description |
|---|---|
| G1 | No classic SSL study on a **patient-disjoint** RSNA split |
| G2 | Unlabelled pools in practice are **mismatched** (other findings, other hospitals) |
| G3 | Pseudo-label gates are **confidence-only** |
| G4 | SSL on **strong frozen features** is untested |
| G5 | SSL papers do not check **localisation** of the evidence |

---

## Project tracks

### 1. RSNA adult pneumonia — main track
- **Data:** RSNA Pneumonia Detection Challenge 2018, adjudicated release (29,684 labelled images). After cleaning (adults only, duplicates handled): 28,236 images / 11,674 patients; binary task *Lung Opacity vs Normal* = 15,912 images (41.7 % opacity).
- **Split:** patient-level 70/10/20 with StratifiedGroupKFold (class × view), split seed 2026. RSNA image IDs are mapped to NIH patient IDs so no patient appears in more than one split.
- **Phase 1 (current):** supervised vs classic Mean Teacher.
  - DenseNet-121 (ImageNet, fully fine-tuned) at **224 px**
  - Label budgets 5 / 10 / 20 / 100 % × seeds 0–2 (nested, class-balanced)
  - Batch 32 labelled + 96 unlabelled; weak augmentation only (no flips); CLAHE
  - Metrics: AUROC (primary), AUPRC, sensitivity, specificity, F1, ECE, Brier; patient-level bootstrap CIs, paired ΔAUROC, McNemar
- **Phase 2 (planned):** FixMatch, MT-FixMatch++, FlexMatch/FreeMatch, SRC-MT and FAPL across DenseNet-121, ResNet-50, EfficientNet-B0 and ConvNeXt-Tiny on the same split. The unlabelled pool adds the *Not Normal* images and the team's ~400 local X-rays.

**Supervised baseline (earlier run, 512 px, 100 % labels, test set of 1,452 images / 810 patients):**

| Model | Test AUROC (95 % CI) |
|---|---|
| Metadata only (view, age, sex) | 0.801 (0.770–0.831) |
| Linear probe, frozen ResNet-50 | 0.972 (0.963–0.980) |
| DenseNet-121, fine-tuned | **0.987 (0.981–0.992)** |

Grad-CAM pointing game: 0.704 vs chance 0.171.

> Because the task is close to its ceiling with full labels, SSL gains are expected only at low label budgets (≤ 10 %) and with mismatched unlabelled data.

### 2. Kermany pediatric pneumonia — comparison track
- 5,856 pediatric chest X-rays; 3 classes (normal / bacterial / viral); patient-disjoint split.
- Frozen-feature track: Mean Teacher gives +0.013 macro AUROC over supervised at 5–10 % labels. FAPL's kNN gate raises pseudo-label precision by 2–3 points.
- Finding: the official Kermany split reads about 0.05 AUROC higher than a patient-disjoint split, and the official-train normal images carry an image-profile shortcut.

### 3. LIDC-IDRI lung nodules — handcrafted features + SSL
- Benign vs malignant nodule classification from CT, using 1,624 radiomic and handcrafted features.
- 15 supervised and semi-supervised methods (self-training, label propagation, co-/tri-training). Label budgets 5–100 %, 10 seeds.
- Status: pipeline tested on 40 patients; the full-cohort run is pending.

---

## Repository layout

```
Thesis-Works/
├── README.md
├── LICENSE
├── notebooks/
│   └── phase1-rsna/  # Phase 1 notebooks: Colab, Kaggle (1 or 2 GPUs) and local PC, each for website or Kaggle data
├── reports/          # FYDP Phase-I progress report (.docx + .pdf)
├── slides/           # Phase-I evaluation slides (.pptx + .pdf)
├── figures/          # methodology diagrams and roadmap (.png + .pdf)
├── artifacts/        # notebooks, code, figures and documents synced from Claude artifacts
│   └── <name>/
├── docs/
│   └── project/      # project summaries (research plan, RSNA / Kermany / LIDC-IDRI tracks)
└── sync/
    ├── manifest.json # what has been synced and from which version
    └── SYNC_LOG.md   # dated log of every sync
```

The `artifacts/`, `docs/project/` and `sync/` folders are filled by an automated daily sync. Files added by hand are never deleted or overwritten by it.

---

## Running the notebooks
- Built for **Kaggle (1 or 2 × T4)**, **Google Colab (1 × T4)** or a local NVIDIA GPU. Each notebook detects its environment; the instructions are in its first cell.
- Phase 1 full run at 224 px: about 7–9 h on one T4, 4–6 h on two. Run once with `SMOKE = True` first.
- Datasets are **not** included in this repository. Download them from their official sources:
  - RSNA Pneumonia Detection Challenge — Kaggle or RSNA
  - Kermany et al. 2018 — Mendeley Data (CC BY 4.0)
  - LIDC-IDRI — The Cancer Imaging Archive (TCIA)
- Long runs on Kaggle should use **Save & Run All**, because interactive sessions lose their output when they disconnect.
- Notebooks save their outputs under `figures/`, `tables/`, `predictions/`, `models/`, `logs/` and `splits/`, and can resume after a disconnect.

---

## Timeline (Dec 2026 – Jun 2027)
| Gate | Milestone |
|---|---|
| G1 | Phase 1 results (supervised vs Mean Teacher, 224 px) |
| G2 | FAPL go / no-go at ≤ 10 % labels |
| G3 | External validation |
| G4 | Paper submitted |
| G5 | Final defense |

---

## License
See [LICENSE](LICENSE). Dataset licences belong to their providers. The data are not redistributed here.
