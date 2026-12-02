# Phase 1 Methodology — Supervised and Mean Teacher Baselines at 224 px (RSNA, binary)

Nov 28, 2026 · @Octolock

Phase 1 tests one question on RSNA adult chest X-rays (Lung Opacity vs
Normal): with only 5–20% of the labels, does a Mean Teacher that also
learns from unlabelled images beat a supervised DenseNet-121 trained on
the same labels? Both run at 224 px on one T4 GPU, on Colab or Kaggle,
and every number is reported with a 95% confidence interval.

## 1. Design at a glance

The figure below shows the whole of Phase 1: (a) data preparation, (b1)
the supervised baseline, (b2) the Mean Teacher, and (c) evaluation. Both
arms share the same split, label budgets, images, backbone and seeds, so
the only difference between them is the use of unlabelled images.

<img src="media/media/image1.png" style="width:6in;height:4.2375in"
alt="Phase 1 methodology in seven steps at 224 px: load and inspect, cleaning, EDA, patient split, preprocessing, training, evaluation" />

The notebook follows the same seven steps in the same order: 1 load and
inspect (labels, boxes, DICOM metadata) → 2 cleaning → 3 EDA → 4
patient-level split and label budgets → 5 preprocessing of the kept
images → 6 training, with learning rate and λ tuned on validation → 7
evaluation on the test set once.

Changes from the 28 Nov draft:

| Item                    | 28 Nov draft                                                    | Now                                                                                   |
|-------------------------|-----------------------------------------------------------------|---------------------------------------------------------------------------------------|
| Data                    | Kaggle stage-2 files (26,684 labelled)                          | RSNA adjudicated release from rsna.org (29,684 labelled)                              |
| Split                   | 80/10/10                                                        | 70/10/20, the semi-supervised standard; 2 extra split seeds as a robustness check     |
| Methods                 | Metadata model, ResNet-50 linear probe, supervised DenseNet-121 | Supervised DenseNet-121 and Mean Teacher (DenseNet-121 student and teacher)           |
| Lung mask and lung crop | Used                                                            | Moved to Phase 2                                                                      |
| Augmentation            | Light augmentation always on                                    | Weak augmentation only; both arms run with and without it; no strong augmentation     |
| Training length         | Up to 20 epochs, or 1,500 steps                                 | Up to 100 epochs, early stopping after 10 without improvement, at least 1,500 updates |
| Explainability          | Grad-CAM scores against boxes and lungs                         | Grad-CAM heatmaps only (qualitative); scores move to Phase 2                          |

## 2. Data source and labels

Phase 1 uses the RSNA adjudicated release from rsna.org, because it has
labels for 3,000 more images than Kaggle. Those 3,000 are the
triple-read cases, which carry the best labels in the dataset.

|                      | RSNA website (used)                                             | Kaggle stage 2 (fallback)                     |
|----------------------|-----------------------------------------------------------------|-----------------------------------------------|
| Images               | 30,000 DICOMs, 1024 × 1024                                      | 26,684 train + 3,000 test                     |
| With a final label   | 29,684 (316 without)                                            | 26,684 (the 3,000 test images are unlabelled) |
| Label format         | JSON (MD.ai), final "Calculated" labels plus every reader round | Two CSV files                                 |
| Patient mapping file | Available on the same page                                      | Not included; taken from RSNA                 |
| Access               | About 4 GB download                                             | One click on Kaggle; Kaggle API on Colab      |

**Where the images came from.** The 30,000 frontal radiographs were
drawn from the NIH ChestX-ray14 (CXR8) collection: 15,000 exams with
pneumonia-like NIH labels, 7,500 "no findings" exams and 7,500 other
exams. The NIH labels had been mined automatically from reports, so all
30,000 were relabelled by radiologists ([Shih et al.,
2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC8017407)).

**How labelling was done.**

- 18 board-certified radiologists from 16 institutions took part: 6 from
  the RSNA and 12 from the Society of Thoracic Radiology (STR).

- Each image got one of three labels: Lung Opacity (an opacity that
  could be pneumonia in a patient with cough and fever, rated high,
  medium or low probability), No Lung Opacity / Not Normal (abnormal,
  but nothing suspicious for pneumonia), or Normal.

- Most images were read by one RSNA radiologist. The 4,527 test
  candidates were read by three (two STR, one RSNA). Disagreements and
  isolated boxes (1,380 cases) went to an experienced STR adjudicator.

- Low-probability boxes were removed; high and medium were merged into
  one "likely pneumonia" label.

**How opacities are marked.** Boxes are not drawn on the images. They
are stored separately as x, y, width, height in pixels of the 1024 ×
1024 image (top-left corner, then size), one entry per box. Readers drew
boxes as tight as possible around each opacity, with separate boxes for
separate opacities. In triple-read cases the final box is the
intersection of overlapping boxes. The release has 11,390 boxes on 7,106
opacity images: 1–4 per image, 56% covering both lungs, median size 5.7%
of the image.

**Label quality.** Readers agree only moderately (Fleiss κ ≈ 0.51 on
triple-read images), and an estimated ~30% of single-read Not Normal
images would be called opacity by a panel. A test AUROC ceiling below
1.0 is therefore expected.

Phase 1 trains on the image-level label only. Boxes are used for
figures, and in Phase 2 for checking explanations.

## 3. Cleaning and metadata

Cleaning keeps 28,236 of the 30,000 images, from 11,674 patients. Every
step applies to labelled and unlabelled images alike, because age and
patient ID exist for all of them.

| Step             | Rule                                                              | Images left |
|------------------|-------------------------------------------------------------------|-------------|
| Start            | RSNA adjudicated release                                          | 30,000      |
| No final label   | Drop (some are flagged "exclude")                                 | 29,684      |
| Children         | Drop age \< 18 (adult pneumonia study)                            | 28,241      |
| Impossible ages  | Ages \> 100 set to missing; image kept                            | 28,241      |
| Exact duplicates | Keep one copy if labels agree, drop all if they conflict (3 sets) | **28,236**  |

Result: Lung Opacity vs Normal = 15,912 images (41.7% opacity); No Lung
Opacity / Not Normal = 12,324 images (unlabelled pool only).

**Several X-rays per patient.** All images are kept. Up to 75 images
belong to one patient, so the split is done by patient: all of a
patient's images sit in one part, which prevents leakage. Keeping only
the latest image would discard over half the data, and "latest" is not
tied to when pneumonia was present, since each image has its own label.
Confidence intervals resample patients, not images.

**Metadata.**

| Field      | Where it comes from                 | Values                                                                     | Used for                                                |
|------------|-------------------------------------|----------------------------------------------------------------------------|---------------------------------------------------------|
| Age        | DICOM tag PatientAge, added by RSNA | Years, stored as text                                                      | Removing children; subgroup results (18–39, 40–59, 60+) |
| Sex        | DICOM tag PatientSex                | M, F                                                                       | Subgroup results                                        |
| View       | DICOM tag ViewPosition              | AP (front to back, often portable bedside) or PA (back to front, standing) | Stratifying the split; subgroup results                 |
| Patient ID | RSNA → NIH mapping file             | NIH patient number                                                         | Patient-level split and bootstrap                       |

Metadata is never given to the model as input.

**AP and PA views.** The release has 16,248 PA and 13,752 AP images.
Opacity is far more common on AP films (75.4%) than PA (16.8%), and even
a 32 × 32 thumbnail predicts the label with AUROC 0.91, partly through
the view. Handling:

1.  Keep both views; dropping AP would remove most positives.

2.  Stratify the split by class × view, so each part has the same mix.

3.  Never use view as an input.

4.  Report AUROC within AP and within PA. That number cannot come from
    the view shortcut.

## 4. Split, label budgets and seeds

The split is 70/10/20 by patient, the protocol used by semi-supervised
chest X-ray papers. It is fixed before any training and never chosen by
test results.

| Paper                                          | Split                                         |
|------------------------------------------------|-----------------------------------------------|
| SRC-MT (base paper; Liu et al., IEEE TMI 2020) | 70/10/20 on ChestX-ray14 and on ISIC 2018     |
| CLCP-MT (Entropy 2025)                         | 70/10/20, by patient                          |
| DT-SC (IEEE TETCI 2025)                        | 70/10/20 on the pneumonia chest X-ray dataset |

The 20% test set is also twice the size of an 80/10/10 test set, which
matters because semi-supervised gains on RSNA are small. Choosing
between splits by test performance would be tuning on the test set.
Instead, robustness is shown by repeating the 100% supervised run on two
other split seeds.

**How the split is made.** StratifiedGroupKFold groups images by patient
and balances class × view. Approximate sizes for the binary task (exact
counts are printed by the notebook):

| Part       | Binary images (approx.) | Used for                              |
|------------|-------------------------|---------------------------------------|
| Train      | 11,140                  | Labelled set L and unlabelled set U   |
| Validation | 1,590                   | Early stopping, best epoch, threshold |
| Test       | 3,180                   | Scored once per finished model        |

Not Normal images follow their patient, so only the ≈ 8,630 from
training patients can enter U.

**Label budgets.** For each budget, a share of the training patients
keep their labels (L). Every other training image becomes unlabelled
(U): the hidden Opacity/Normal images plus the Not Normal images. Hidden
labels are used only to check pseudo-label accuracy, never for training.

| Labels kept | L (approx.) | U (approx.) | U : L                       |
|-------------|-------------|-------------|-----------------------------|
| 5%          | 560         | 19,210      | 34 : 1                      |
| 10%         | 1,110       | 18,660      | 17 : 1                      |
| 20%         | 2,230       | 17,540      | 8 : 1                       |
| 100%        | 11,140      | —           | supervised upper bound only |

**Seeds.** Two kinds, at two stages:

1.  **Split seed 2026** decides which patients go to train, validation
    and test. It is run once, saved in splits.csv, and reused by every
    Phase 1 and Phase 2 model. Seeds 2027 and 2028 make two extra
    splits, used only for the robustness check.

2.  **Experiment seeds 0, 1, 2** each pick a labelled subset and fix the
    randomness of training. Training patients are shuffled with the seed
    (opacity and normal balanced), and the first 5%, 10% and 20%
    become L. Subsets are nested: the 10% set contains the 5% set. The
    same seed also fixes the starting weights of the output layer, the
    batch order, the augmentation draws and dropout.

So "supervised, 10%, seed 1" and "Mean Teacher, 10%, seed 1" use exactly
the same labelled patients and starting point; only the method differs.
Results are reported as the mean and range over the three seeds.

## 5. Preprocessing and augmentation

Every image (train, validation, test and unlabelled) goes through the
same preprocessing once, and the result is cached. Augmentation happens
only during training, on training images.

| Preprocessing step                                                       | Why                                                                                                                                                                                                                                                                                                                   |
|--------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| DICOM → 8-bit grayscale, inverted if stored bright-to-dark (MONOCHROME1) | Every image the same way round                                                                                                                                                                                                                                                                                        |
| CLAHE (clip limit 2.0, 8 × 8 tiles), on the full-resolution image        | Raises local contrast so faint opacities show; evens out machine differences                                                                                                                                                                                                                                          |
| Resize 1024 → 224 × 224 (area interpolation), stored as uint8            | DenseNet-121's ImageNet resolution and the most common input size for chest X-ray classifiers; about 25% less GPU time and memory than 256 px, so the Mean Teacher pair fits a T4 easily. Slightly below the 256–448 px range where Sabottke & Spieler (2020) found AUROC peaks, but the differences there were small |
| Gray copied to 3 channels, scaled to 0–1, ImageNet mean and SD           | The ImageNet-pretrained network expects this input                                                                                                                                                                                                                                                                    |

Not used in Phase 1: lung masks and lung crop (moved to Phase 2, where
the FAPL lung gate needs them), denoising (RSNA images are clean), and
global histogram equalisation (CLAHE does the job better).

**Augmentation: weak only.** Rotation ±10°, shift ±5%, scale 0.9–1.1,
brightness and contrast ±10%. No horizontal flip, because the heart sits
on the left. Strong augmentation is not used in Phase 1; it comes with
FixMatch in Phase 2.

| Arm          | Default                                                                                      | Comparison                    |
|--------------|----------------------------------------------------------------------------------------------|-------------------------------|
| Supervised   | Weak augmentation on                                                                         | Same run without augmentation |
| Mean Teacher | Weak augmentation drawn twice, independently (one draw for the student, one for the teacher) | Same run without augmentation |

**Why Mean Teacher needs augmentation.** It learns from unlabelled
images by making the student agree with the teacher on two different
views of the same image. Without augmentation both views are identical,
they agree from the start, and the unlabelled images teach nothing. The
no-augmentation Mean Teacher run is expected to match the supervised
model, which shows this directly.

## 6. Models and training

Both arms use DenseNet-121 with ImageNet weights, **fully fine-tuned**
(every weight is updated on the X-rays). Fine-tuning beat frozen
features in the earlier run (AUROC 0.987 vs 0.972), and Mean Teacher
needs a trainable student. DenseNet-121 is the standard chest X-ray
backbone (CheXNet; SRC-MT and CLCP-MT use DenseNet-169), it is small (≈
8 M parameters), and its Grad-CAM maps are clean.

Head: global average pooling → dropout 0.2 → one output (logit) →
sigmoid = probability of opacity.

**Supervised baseline.** Trained on L only, with the BCE loss.

**Mean Teacher.** Student and teacher start as identical copies.

1.  The student sees labelled images and is corrected with BCE against
    the true labels.

2.  The teacher sees an unlabelled image (random draw 2) and gives a
    probability.

3.  The student sees the same image (random draw 1) and is pulled
    towards the teacher's probability by the consistency loss.

4.  Only the student is updated by gradients. The teacher is then
    updated as a moving average: teacher = α × teacher + (1 − α) ×
    student.

5.  The teacher, which is steadier, is the model that is tested.

**Losses.**

\mathcal{L}\_{sup} = -\big\[y\log p + (1-y)\log(1-p)\big\]

\mathcal{L}\_{cons} = \big(p\_{student} - p\_{teacher}\big)^2

\mathcal{L}\_{total} = \mathcal{L}\_{sup} +
\lambda(t)\\\mathcal{L}\_{cons}

BCE (supervised loss) is computed on L and is the only place true labels
enter. MSE (consistency loss) is computed on U and needs no label. λ(t)
rises from 0 over the first 10 epochs, because the teacher's early
guesses are poor.

**How weights change.** Student: new weight = old weight − learning rate
× gradient (AdamW gives each weight its own step and adds weight decay).
Teacher: no gradients, only the moving average above.

**Settings.**

| Setting                | Value                                                                    | How chosen                                                               |
|------------------------|--------------------------------------------------------------------------|--------------------------------------------------------------------------|
| Optimiser              | AdamW, learning rate 1e-4, weight decay 1e-4                             | One check of 3e-5 / 1e-4 / 3e-4 on validation (supervised, 100%, seed 0) |
| Learning-rate schedule | 1-epoch warm-up; halved after 3 epochs without validation improvement    | Standard                                                                 |
| Epochs                 | Up to 100; stop after 10 epochs without improvement; keep the best epoch | Validation AUROC                                                         |
| Minimum training       | 1,500 updates for small budgets                                          | So 5% runs are not under-trained                                         |
| Batch                  | 32 labelled (+ 96 unlabelled for Mean Teacher) per update                | 1 : 3, as in SRC-MT; fits a T4                                           |
| Teacher EMA α          | 0.99 rising to 0.999                                                     | Standard Mean Teacher                                                    |
| λ maximum              | 1 or 10, picked on validation                                            | Sigmoid ramp-up over 10 epochs                                           |
| Precision              | Mixed (fp16), gradient clipping at 1.0                                   | Speed and stability                                                      |

A **batch** is the group of images processed together for one update; an
**epoch** is enough updates to see every labelled image once. With 1,110
labelled images and batch 32, one epoch is about 35 updates.

## 7. Experiment grid and compute

Phase 1 needs about 32 runs. They are ordered so that a disconnect costs
the least important runs first.

| Order | Runs                                                                                        | Count |
|-------|---------------------------------------------------------------------------------------------|-------|
| 1     | Learning-rate check (supervised, 100%, seed 0; 3e-5 and 3e-4, since 1e-4 is run in block 2) | 2     |
| 2     | Supervised, with augmentation: 5 / 10 / 20 / 100% × seeds 0–2                               | 12    |
| 3     | Mean Teacher, with augmentation: 5 / 10 / 20% × seeds 0–2                                   | 9     |
| 4     | Without augmentation: supervised 10% × 3 seeds + 100% seed 0; Mean Teacher 10% × 3 seeds    | 7     |
| 5     | Split robustness: supervised 100% on split seeds 2027 and 2028                              | 2     |

**Time on one T4 (rough estimate, measured by the smoke test):**
preprocessing about 40–60 min once; a supervised run 8–15 min; a Mean
Teacher run 25–45 min (each update processes 128 images plus a teacher
pass). Total roughly 8–11 GPU hours on one T4, spread over 2–3 sessions
(about half with Kaggle's two T4s). Every run resumes after a
disconnect.

## 8. Evaluation

Validation picks; test scores. Every choice (best epoch, learning rate,
λ, threshold) is made on the 10% validation set. The 20% test set is
scored once per finished model.

**Thresholds.** The model outputs a probability; a threshold turns it
into yes/no. Two are set on validation and frozen: Youden's J (best
sensitivity + specificity balance) and a screening point where
validation sensitivity is 0.95.

**Metrics.** All come from the predictions; AUROC is primary.

| Metric               | Formula / meaning                                        | Role                                                       |
|----------------------|----------------------------------------------------------|------------------------------------------------------------|
| AUROC                | Ranking of opacity above normal across all thresholds    | **Primary**: threshold-free, used by every SSL paper       |
| AUPRC                | Precision–recall area                                    | Focus on the positive class                                |
| Sensitivity (recall) | TP / (TP + FN)                                           | Missed pneumonia matters most clinically                   |
| Specificity          | TN / (TN + FP)                                           | False alarms                                               |
| Accuracy             | (TP + TN) / all                                          | Reported; depends on threshold                             |
| Precision (PPV)      | TP / (TP + FP)                                           | Reported; depends on threshold and prevalence              |
| NPV                  | TN / (TN + FN)                                           | Reported                                                   |
| F1                   | 2 × precision × recall / (precision + recall)            | Reported                                                   |
| ECE and Brier score  | Gap between predicted probability and observed frequency | Calibration; pseudo-label thresholds in Phase 2 rely on it |

Threshold-based metrics are given at both thresholds, with the confusion
matrix.

**Statistics.** 95% confidence intervals from 2,000 bootstrap resamples
of test patients (not images). Mean Teacher vs supervised at the same
budget and seed: paired bootstrap ΔAUROC with a p-value, and McNemar's
test for accuracy. Seeds reported as mean and range.

**Subgroups.** AUROC and sensitivity/specificity within AP and PA, by
sex, and by age band (18–39, 40–59, 60+).

**Grad-CAM.** Heatmaps on test images (correct detections, misses, false
alarms) with boxes drawn for reference. Qualitative only in Phase 1;
Grad-CAM does not affect training or results.

## 9. Leakage, overfitting and underfitting

**Leakage controls** (the notebook stops if a check fails):

- Split by patient; no patient in two parts.

- Exact duplicates removed before splitting.

- U contains training patients only; validation and test patients never
  appear in L or U.

- Hidden labels are never used in training, only to audit pseudo-labels.

- Metadata is never a model input.

- Threshold, learning rate, λ and best epoch are chosen on validation;
  the test set is used once.

**Overfitting and underfitting.**

| Problem      | Sign in the training curves                     | What handles it                                                                                                   |
|--------------|-------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|
| Overfitting  | Validation loss rises while training loss falls | Early stopping, weak augmentation, weight decay, dropout 0.2, pretrained weights, learning rate halved on plateau |
| Underfitting | Both losses stay high; training AUROC low       | Up to 100 epochs, at least 1,500 updates, learning-rate check                                                     |

Every run saves its training and validation curves, and the notebook
flags a large train–validation gap.

## 10. Running on Colab and Kaggle

One notebook detects where it runs and sets paths accordingly. A smoke
mode (200 images, 1 epoch) checks every stage in a few minutes before
the long run.

|             | Colab                                                                                  | Kaggle                                                                                          |
|-------------|----------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------|
| GPU         | One T4                                                                                 | One T4 (not the 2 × T4 option)                                                                  |
| Data in     | Download the RSNA release to local disk; mapping file read from Drive                  | RSNA release and mapping file added as a private Kaggle dataset, or downloaded with internet on |
| Output root | A Google Drive folder                                                                  | /kaggle/working (use "Save & Run All" for long runs)                                            |
| Disconnects | Checkpoint every epoch to Drive; a run ledger skips finished runs and resumes the rest | Same, inside /kaggle/working                                                                    |

**Output folders.** Everything is written under one root, sorted by file
type, and zipped at the end for a single download:

outputs/  
├── figures/png/ 300-dpi PNG (Word, slides)  
├── figures/pdf/ vector PDF (LaTeX, print)  
├── tables/ metrics CSVs: main results, label curve, augmentation,
subgroups, split robustness  
├── predictions/ one CSV per run: image, patient, probability, label,
metadata  
├── models/ best and last checkpoints  
├── logs/ training curves, run settings, library versions, GPU name  
├── splits/ splits.csv  
├── cache/ 256 px image arrays  
└── report/ summary.md and outputs.zip

**Figures produced:** class counts; age, sex and view distributions;
opacity rate by view; box size and position heatmap; example images with
boxes; preprocessing steps on one image; split check (class × view per
part); training curves; ROC and PR curves with CI bands; confusion
matrices; calibration diagram; label-efficiency curve (supervised vs
Mean Teacher); augmentation with vs without; subgroup forest plot;
Grad-CAM grid.

## 11. What moves to Phase 2

- **Methods:** FixMatch (weak/strong augmentation, confidence
  threshold), MT-FixMatch++ (the liver-fibrosis replication),
  FlexMatch/FreeMatch (per-class adaptive thresholds), SRC-MT (base
  paper), and FAPL (EMA teacher + confidence, RAD-DINO nearest-neighbour
  and lung gates).

- **Backbones:** the notebook switches backbone with one setting
  (DenseNet-121, ResNet-50, EfficientNet-B0, ConvNeXt-Tiny), on the same
  split and cache.

- **Strong augmentation:** added with FixMatch.

- **Lung masks and lung crop:** needed by the FAPL lung gate.

- **Explainability scores:** pointing game, CAM energy inside boxes and
  inside lungs.

- **Unlabelled pools:** hidden labels only vs + Not Normal vs + the
  team's 400 local X-rays.

## 12. References

- Shih G. et al. Augmenting the NIH chest radiograph dataset with expert
  annotations of possible pneumonia. *Radiology: Artificial
  Intelligence* 1(1), 2019.
  [PMC8017407](https://pmc.ncbi.nlm.nih.gov/articles/PMC8017407)

- Liu Q. et al. Semi-supervised medical image classification with
  relation-driven self-ensembling model (SRC-MT). *IEEE TMI*
  39(11), 2020. [arXiv 2005.07377](https://arxiv.org/abs/2005.07377)

- CLCP-MT: Unlabeled insight, labeled boost. *Entropy*
  27(10):1015, 2025. [MDPI](https://www.mdpi.com/1099-4300/27/10/1015)

- Zhang Q. et al. Dual teacher sample consistency (DT-SC). *IEEE
  TETCI* 2025. [arXiv 2411.03041](https://arxiv.org/abs/2411.03041)

- Tarvainen A., Valpola H. Mean teachers are better role models.
  *NeurIPS* 2017.

- Sabottke C.F., Spieler B.M. The effect of image resolution on deep
  learning in radiography. *Radiology: Artificial Intelligence*
  2(1), 2020.
  [PMC8017385](https://pmc.ncbi.nlm.nih.gov/articles/PMC8017385)

- RSNA Pneumonia Detection Challenge (2018), data and NIH mapping file.
  [rsna.org](https://www.rsna.org/rsnai/ai-image-challenge/rsna-pneumonia-detection-challenge-2018)
