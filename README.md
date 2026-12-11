# Early Sepsis Prediction from Irregular and Incomplete ICU Data (PhysioNet 2019)

Project 3 — Early prediction of sepsis in ICU patients from irregular, sparsely sampled multivariate time series (PhysioNet/CinC Challenge 2019, Hospitals A & B).

## Research Questions
1. **RQ1 (Informative Missingness & Irregularity):** Does modeling explicit temporal decay and observation masks (**GRU-D**) improve early detection utility and probability calibration compared to causal forward-fill imputation in tabular models (**LightGBM**)?
2. **RQ2 (Cross-Hospital Generalization):** How much does predictive performance degrade when training on Hospital A and evaluating on Hospital B (and vice versa) due to prevalence shifts (8.80% vs. 5.71%) and clinical protocol differences?

## Repository Structure
- `splits/patient_splits.csv`: Fixed patient-level stratified split (70% train / 15% val / 15% test) + `dev_subset` (25%).
- `src/00_download_data.py`: Automated download of all 40,336 patient `.psv` files from PhysioNet S3.
- `src/01_eda_and_splits.py`: Exploratory Data Analysis and leak-free split generation.
- `src/metrics.py`: Official PhysioNet 2019 Utility Score, AUPRC, AUROC, Brier Score, and ECE.
- `src/02_baseline_lgbm.py`: LightGBM baseline (forward-fill values only vs. values + masks + `delta_t`).
- `src/03_train_grud.py`: PyTorch GRU-D (Che et al., 2018) with multi-seed evaluation (`[42, 100, 2026]`).
- `src/04_train_seft.py`: Causal SeFT attention model with multi-seed evaluation (`[42, 100, 2026]`).
- `requirements.txt`: Python dependencies.

## How to Reproduce
1. `git clone https://github.com/GioUC3m/sepsis-icu-uc3m.git && cd sepsis-icu-uc3m`
2. `pip install -r requirements.txt`
3. `python src/00_download_data.py`
4. `python src/02_baseline_lgbm.py`, `python src/03_train_grud.py` and `python src/04_train_seft.py`

## Anti-Leakage Rules
- Always use `splits/patient_splits.csv` (never split by rows).
- Keep `split == "test"` locked until final poster evaluation; tune only on `val`.
- Always report `mean ± std` across seeds `[42, 100, 2026]`.

## Validation Results (`dev_subset`, 3 seeds)

| Model | Utility Score | AUPRC | AUROC | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Tabular + Masks)** | **0.3744 ± 0.0097** | 0.0821 ± 0.0056 | **0.8122 ± 0.0027** | 0.0210 ± 0.0008 | 0.0137 ± 0.0014 |
| **GRU-D (Trainable Decay)** | 0.3453 ± 0.0099 | **0.0863 ± 0.0071** | 0.7874 ± 0.0065 | **0.0187 ± 0.0014** | 0.0099 ± 0.0041 |
| **SeFT** | 0.2639 ± 0.0108 | 0.0819 ± 0.0054 | 0.7410 ± 0.0023 | 0.0171 ± 0.0001 | **0.0081 ± 0.0024** |

## Remaining Tasks for the Team
- [X] **Second Paper Model:** Implement **SeFT** or **mTAN** reusing `src/03_train_grud.py` and `src/metrics.py`.
- [ ] **RQ2 (Cross-Hospital):** Train on Hospital A and evaluate on Hospital B (and vice versa).
- [ ] **Interpretability (2 analyses):** Mask permutation/ablation (Agniel et al.) and hourly trajectory case studies + sensitivity check excluding septic-at-admission patients (hour 0).
- [ ] **Final `test` Evaluation + A0 Poster** in Overleaf (*Gemini beamerposter*).
