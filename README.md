# Personalised Early Warning from ICU Waveforms

> *Can a model that knows your normal heartbeat catch deterioration earlier than one that only knows what's normal for everyone?*

This repository contains the code for a thesis investigating **personalised feature construction** from continuous ECG waveforms in the ICU, applied to early prediction of sepsis, and in-hospital mortality using the MIMIC-III Waveform Database.

---

## The Core Idea

Standard early warning scores (MEWS, CART) flag deterioration by comparing a patient's vitals to population thresholds. A heart rate of 50 bpm triggers an alert for everyone equally. But a patient whose resting heart rate has been 40 bpm all week is a very different clinical picture from one who just spiked from 70.

This project asks: **what if we build features that capture deviation from each patient's own baseline**, updated continuously throughout their ICU stay?

Three personalisation strategies are compared:

| Method | What it captures |
|---|---|
| **Z-score (Z)** | How many standard deviations from the patient's rolling mean |
| **ECDF Rank** | Where the current value sits in the patient's own historical distribution |
| **Isolation Forest (IF)** | Multivariate anomaly score from a per-patient outlier detector |

The best performing per patient baseline setting is a sliding history window combined with standard HRV features extracted from Lead II ECG.

---

## Key Result

Personalised features consistently outperform a population-level baseline across all window sizes, with performance increasing as the model accumulates more patient history:

![Sepsis XGBoost results across sliding window sizes](figures/sepsisexp1.png)
![Mortality XGBoost results across sliding window sizes](figures/morexp1.png)
*AUROC for sepsis and mortality prediction (XGBoost) as a function of historical window size. "No baseline" uses only raw HRV features; Z, ECDF, and IF add personalised context. All three personalised methods outperform the baseline, with ECDF ranking performing strongest at most window sizes and "All time" (full ICU history) yielding the best overall performance.*

---

## Repository Structure
The results of experiments are shown in the ipynb files.
```
├── data/                       # Directory for MIMIC-III and Waveform databases
├── models/                     # Model implementations
├── helpers/                    # Shared helper functions
├── figures/                    # Output figures and plots
│
├── labels.ipynb                # Derives cardiac arrest, mortality, and sepsis-3 labels
├── process_data.ipynb          # Merges windows, assigns labels, and filters patients into usable data
├── check.ipynb                 # Validates DAIC job outputs, tracks unprocessed segments
├── distributions.ipynb         # Exploratory feature distribution analysis
├── visualize_features.ipynb    # Per-patient feature trajectory visualisation
├── shap.ipynb                  # SHAP-based feature importance across CV folds
├── IMEWS.ipynb                 # Approach to individualize MEWS and compare on cardiac arrest prediction
└── README.md
```

---

## Pipeline Overview

```
MIMIC-III Waveform DB
        │
        ▼
  ECG segment extraction
  (Lead II, 5-min windows)
        │
        ▼
  HRV feature extraction
  (neurokit2: SDNN, RMSSD, LF/HF, etc.)
        │
        ▼
  Personalised feature construction
  (Z-score / ECDF rank / Isolation Forest
   over rolling patient history)
        │
        ▼
  Label assignment from MIMIC-III
  (Sepsis-3 / Cardiac arrest / Mortality)
        │
        ▼
  Stratified 5-fold CV
  (patient-level split, Optuna tuning)
        │
        ▼
  Evaluation: AUROC, AUPRC
```

---

## Data Access

Data are from the [MIMIC-III Clinical Database](https://physionet.org/content/mimiciii/1.4/) and [MIMIC-III Waveform Database](https://physionet.org/content/mimic3wdb/1.0/), available via PhysioNet after completing required training and signing of their data use agreement. 

---

## Requirements

```bash
pip install neurokit2 wfdb xgboost lightgbm optuna torch scikit-learn pandas numpy shap
```

---

