# Sync log

Automatic syncs of "Lungs Disease thesis" work from Claude into this repo. The sync only adds or updates files listed in `sync/manifest.json`; it never deletes or overwrites anything else.

## 2026-12-02 (Dhaka) — first sync

- **26 artifacts added** under `artifacts/`:
  - 21 Claude Docs, saved as PDF + extracted text (`.txt`); the Phase 1 Methodology doc as `.docx` + Markdown with its figure.
  - 3 web pages as `index.html` (FYDP Phase-I Evaluation Brief, PneumoSSL Quick Start, ChestX SSL Sprint).
  - 1 slide deck as its source files (Pediatric pneumonia with few labels, Kermany track).
  - 1 Sheet as CSV: Literature Review Matrix, "Literature matrix" tab only (90 papers).
- **5 project docs added** under `docs/project/` (LIDC-IDRI, Kaggle references, RSNA track, Kermany track, research plan summaries).
- **Skipped**
  - Sheet "RSNA Pneumonia dataset: Q1/Q2 literature review": its cells could not be saved to a file from the connector in this run. Download it from the Sheet page (.xlsx/CSV) if needed.
  - Summary and Column guide tabs of the Literature Review Matrix (same reason).
  - "CAO Chapter 3 — Design Methodology": course note, not thesis work.
- Docs with embedded pictures that could not be read: "Pneumonia Chest X-ray: Datasets, Base Papers & Semi-Supervised ML + DL Results" (18 images kept as text).
- Secret scan: nothing found. No file over 50 MB. No notebooks run.

## 2026-12-05 (Dhaka)

- **1 artifact added**: Sheet "RSNA Pneumonia dataset: Q1/Q2 literature review" (skipped on 2026-12-02), all 4 tabs as CSV under `artifacts/rsna-pneumonia-dataset-q1-q2-literature-review/`: `literature-matrix.csv` (28 papers), `semi-supervised-outside-criteria.csv` (30 papers), `screening-log.csv` (101 decisions), `method.csv`. Values only; cell colours and dropdown styling are not kept.
- No other thesis artifact changed since the last sync. Project docs under `claude/` unchanged.
- Still not synced: the Summary and Column guide tabs of the Literature Review Matrix (that Sheet has not changed, so it was not re-read).
- Secret scan: nothing found. No file over 50 MB. No notebooks run.
