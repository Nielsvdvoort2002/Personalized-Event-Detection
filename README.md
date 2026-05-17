# Personalised Time-Series Learning

This repository contains the code for a thesis investigating **personalised feature construction** from continuous ECG waveforms in the ICU, applied to early prediction of sepsis, and in-hospital mortality using the MIMIC-III Waveform Database.

Improved AUROC in sepsis prediction from 0.72 to 0.81.

---

## The Core Idea

Many time-series prediction models flag deterioration by comparing to other time-series only, ignoring personal patterns that can be learned from individual time-series. These patient-invariant models for example flag heart rates of 50 bpm for everyone equally, not taking into account a person's baseline heart rate. But a patient whose resting heart rate has been 40 bpm all week is a very different clinical picture from one who just spiked from 70.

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

The trends of these personalized features is visualized for a single patient with mortality at the end of their stay:
![Personalized feature trend for individual patient](figures/personalizedfeats.png)

Personalised features consistently outperform only using global features across different baseline settings:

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
├── process_data.ipynb          # Merges windows, assigns labels, and filters patients into a usable dataframe
├── check.ipynb                 # Validates DAIC job outputs, tracks unprocessed segments
├── distributions.ipynb         # Exploratory personalized vs global feature distribution analysis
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

