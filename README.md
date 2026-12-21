# IoMT Intrusion Detection using BiGRU / RBWK & RFE-SVM

**Course:** CSE 466  
An end-to-end implementation and interactive single-page web interface for Internet of Medical Things (IoMT) intrusion detection, following:

> **Reference Paper:** Liu, X., *"Towards advanced AI-based solutions for securing IoMT in smart health information systems,"* *Scientific Reports*, vol. 16, art. 2079, 2026. DOI: `10.1038/s41598-025-31850-0`

## Overview

This repository implements the complete preprocessing, feature selection, metaheuristic hyperparameter optimization, model training, benchmarking, adversarial robustness evaluation, and real-time single-page inference UI across two public IoMT datasets.

## Datasets

| Dataset | Samples & Classes | Task | Official Source | Repository File |
| --- | --- | --- | --- | --- |
| **WUSTL-EHMS-2020** | `16,318` samples (`14,272` Normal / `2,046` Attack) | Binary classification (network flow + patient biometrics) | [Project Page](https://www.cse.wustl.edu/~jain/ehms/index.html) · [Direct CSV](https://www.cse.wustl.edu/~jain/ehms/ftp/wustl-ehms-2020_with_attacks_categories.csv) | [`wustl-ehms-2020_with_attacks_categories.csv`](data/wustl-ehms-2020_with_attacks_categories.csv) |
| **ECU-IoHT** | `111,207` samples (`23,453` No Attack, `2,359` ARP Spoofing, `639` DoS, `6,836` Nmap PortScan, `77,920` Smurf) | 5-class classification (imbalanced IoHT network traffic) | [GitHub Repo](https://github.com/CSCRC-SCREED/ECU-IoHT/) · [Direct XLSX](https://raw.githubusercontent.com/CSCRC-SCREED/ECU-IoHT/main/dataset/ECU-IoHT-Dataset.xlsx) | [`ECU-IoHT-Dataset.xlsx`](data/ECU-IoHT-Dataset.xlsx) |

## Methodology Pipeline

The codebase follows the exact 6-stage workflow in `src/preprocessing.py`, `src/rbwk.py`, `src/models.py`, and `src/train.py`:

1. **Label Encoding**: Categorical columns are encoded to integer IDs with safe fallback handling for unseen categories during live inference (`SafeLabelEncoder`).
2. **Median Imputation**: Missing feature values are replaced with column medians (`SimpleImputer(strategy="median")`).
3. **Class Imbalance Treatment (1:1 RUS)**: `RandomUnderSampler` balances class distributions (`2,046` per class on WUSTL-EHMS-2020; `639` per class on ECU-IoHT).
4. **Outlier Treatment & Z-Score Normalization ($\theta = 3$)**: Values outside $\mu \pm 3\sigma$ are capped at the nearest valid boundary and standardized via $z = (x - \mu)/\sigma$.
5. **Stratified 85:15 Train/Test Split**: Preserves class proportions across `85%` training (`3,478` WUSTL / `2,715` ECU-IoHT) and `15%` test (`614` WUSTL / `480` ECU-IoHT).
6. **RFE-SVM Feature Selection & Reshaping**: Recursive Feature Elimination with a linear SVM (`LinearSVC`, scoring $I_j = |w_j|$) selects `40` features on WUSTL-EHMS-2020 and `6` features on ECU-IoHT (`FSI = 1.000` over 10 runs), reshaped into sequences for BiGRU.
7. **BiGRU/RBWK Model & Optimization**:
   - **BiGRU**: 2-layer Bidirectional GRU with temporal mean + max pooling concatenated, fixed `dropout = 0.5`, cross-entropy loss, and L2 weight decay (`1e-4`).
   - **RBWK Optimizer**: Refined Black-winged Kite optimization (`p = 0.9`, decay $n = 0.05 e^{-2(t/T)^2}$, Cauchy mutation migration, PSO hybridization, and multi-population search) tuning `learning_rate`, `hidden_units`, and `seq_len`.

*(Note: Hardware/index identifiers `SrcMac`, `DstMac`, `Packet_num` in WUSTL-EHMS-2020 and packet row index `No.` in ECU-IoHT are excluded prior to feature selection so models learn network/biometric patterns without memorizing testbed identifiers.)*

## Observed Experimental Results

Measured on the 15% stratified test split after preprocessing (`artifacts/*/summary.json`):

| Dataset | Accuracy | Precision | Recall | F1-Score | AUC-ROC | Inference Latency | Trainable Params |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **WUSTL-EHMS-2020** (Binary) | 84.36% | 85.76% | 82.41% | 84.05% | 0.9386 | 1.264 ms | 269,154 |
| **ECU-IoHT** (5-Class) | 93.33% | 93.43% | 93.33% | 93.37% | 0.9914 | 0.980 ms | 190,789 |

### Reference Paper vs. Our Model Performance

| Dataset | Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
| --- | --- | --- | --- | --- | --- | --- |
| **WUSTL-EHMS-2020** | **Reference Paper (BiGRU/RBWK)** | 95.60% | 96.20% | 96.50% | 96.30% | 0.9740 |
| **WUSTL-EHMS-2020** | **Our Model (BiGRU/RBWK)** | 84.36% | 85.76% | 82.41% | 84.05% | 0.9386 |
| **ECU-IoHT** | **Reference Paper (BiGRU/RBWK)** | 93.80% | 94.10% | 94.30% | 94.20% | 0.9580 |
| **ECU-IoHT** | **Our Model (BiGRU/RBWK)** | 93.33% | 93.43% | 93.33% | 93.37% | 0.9914 |

#### Reasons for Performance Differences
1. **Literal Pipeline Order (`1:1 RUS` Before `85:15` Split) on WUSTL-EHMS-2020:** Following the exact preprocessing order (`Encoding → Median Imputation → 1:1 RUS → Z-Score → 85:15 Split`) removes `12,226` of `14,272` Normal samples prior to splitting, resulting in a `50:50` balanced test set (`614` samples) rather than the original `87.5:12.5` distribution (`2,448` test samples). Although class separation remains strong (**AUC-ROC = 0.9386**), balanced `50:50` test accuracy (`84.36%`) is lower than imbalanced-test accuracy (splitting `85:15` before RUS yielded `94.65%` accuracy).
2. **Removal of Testbed Identifier & Index Leakage:** Hardware/session identifiers (`SrcMac`, `DstMac`, `Packet_num` in WUSTL-EHMS-2020, where `SrcMac` alone leaks `100%` of labels, and packet row index `No.` in ECU-IoHT) are excluded so the classifier learns real network-flow and patient biometric patterns instead of memorizing lab addresses or packet indices.
3. **CPU Search Budget & Single-Sample Reshaping:** RBWK optimization was run under a CPU-feasible budget (`pop_size=5, max_iter=4, 5` search epochs; ~`99s` on WUSTL-EHMS-2020 and `34s` on ECU-IoHT) rather than the paper's `36.8 min` search, with fixed `dropout = 0.5` and per-sample feature reshaping (`4×10` / `3×2`) to support single-row real-time predictions in the web UI.
4. **Close Alignment on ECU-IoHT:** On `ECU-IoHT`, our model closely matches the reference study (`93.33%` vs. `93.80%` accuracy; `93.37%` vs. `94.20%` F1-score) while achieving `0.9914` AUC-ROC.

### Evaluated Benchmarks Included in `src/train.py`
- **ML/DL Baselines**: `Random Forest`, `LSTM`, `1D-CNN`, `Autoencoder`, `CNN-LSTM Hybrid`
- **Metaheuristic Optimizers on BiGRU**: `RBWK` vs. `PSO`, `GA`, `GWO`, `WOA`, `HHO`, and `MPA`
- **Adversarial Robustness**: Clean, FGSM ($\epsilon = 0.05$), and PGD ($\epsilon = 0.10$)
- **Statistical Significance (10 runs)**: Paired *t*-test and Wilcoxon signed-rank test

## Project Structure

```text
IoMT-BiGRU-RBWK/
├── app.py                  # FastAPI backend serving the SPA and prediction APIs
├── verify_app.py           # End-to-end verification test for the SPA and endpoints
├── requirements.txt        # Python package dependencies
├── data/
│   ├── wustl-ehms-2020_with_attacks_categories.csv
│   └── ECU-IoHT-Dataset.xlsx
├── src/
│   ├── preprocessing.py    # Encoding, median imputation, RUS, Z-score capping, RFE-SVM
│   ├── rbwk.py             # Multi-population Refined Black-winged Kite optimizer
│   ├── metaheuristics.py   # PSO, GA, GWO, WOA, HHO, and MPA comparisons
│   ├── models.py           # BiGRURBWKClassifier and baseline PyTorch models
│   └── train.py            # End-to-end training, evaluation, and artifact export
├── artifacts/
│   ├── wustl_ehms/         # Saved preprocessor, model weights, metrics, sample bank
│   └── ecu_ioht/           # Saved preprocessor, model weights, metrics, sample bank
└── static/
    └── index.html          # Single-page interactive inference & evaluation dashboard
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Single-Page Web Interface
Trained model weights and preprocessors are included in `artifacts/`, so you can launch the web UI immediately:
```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser to:
- Switch between **WUSTL-EHMS-2020 (Binary)** and **ECU-IoHT (5-Class)**.
- Load real held-out test samples by class, edit individual features, submit raw JSON, or run batch CSV inference.
- Inspect live class probabilities, decision threshold sensitivity, Z-score outlier capping alerts ($\theta = 3$), RFE-SVM feature weights, confusion matrices, ROC curves, RBWK convergence, baseline/metaheuristic comparisons, and statistical tests.

### 3. Re-Train & Verify (Optional)
```bash
# Re-run full preprocessing, RBWK optimization, benchmarking, and artifact export
python -m src.train

# Verify all API endpoints and live predictions
python verify_app.py
```

## Course & Group Members
- **Course:** CSE 466
- **Faisal Khabir**
- **Chowdhury Shams Intisar**
