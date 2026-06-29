# Predicting ICU Mortality — Clinical Risk Stratification with Machine Learning

A machine learning pipeline for predicting 28-day mortality following ICU admission, built on the MIMIC-II clinical dataset. The project covers the full data science workflow: from data ingestion and exploratory analysis to model training, hyperparameter tuning, and comparative evaluation using clinically relevant metrics.

---

## Table of Contents

- [Clinical Motivation](#clinical-motivation)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline Overview](#pipeline-overview)
- [Models](#models)
- [Evaluation Metrics](#evaluation-metrics)
- [Reproducing the Results](#reproducing-the-results)
- [Key Design Decisions](#key-design-decisions)
- [Limitations](#limitations)
- [Dependencies](#dependencies)
- [License and Data Access](#license-and-data-access)
- [Citation](#citation)

---

## Clinical Motivation

Intensive care units operate under time pressure and resource constraints. Early identification of patients at high risk of death within 28 days allows clinicians to:

- Prioritise interventions for the most critical cases.
- Support informed conversations with patients and families.
- Allocate ICU resources more effectively.

This project builds and compares five classification models on 46 clinical variables collected in the **first 24 hours of ICU admission**, providing both predictive performance and interpretability outputs relevant to clinical practice.

---

## Dataset

**Source:** Raffa, J. (2016). *Clinical data from the MIMIC-II database for a case study on indwelling arterial catheters* (version 1.0). PhysioNet.  
**DOI:** https://doi.org/10.13026/C2NC7F

| Property | Value |
|---|---|
| Patients | ~1,776 (after NaN removal) |
| Features | 46 clinical variables |
| Target | `day_28_flg` — binary (0 = survived, 1 = died within 28 days) |
| Class balance | Imbalanced — minority class corresponds to deaths |
| Feature types | Numerical, binary, categorical (OHE-encoded) |

> ⚠️ **Data access is restricted.** MIMIC-II requires credentialed access through PhysioNet. You must complete the required training and data use agreement before downloading the dataset. The data files must **never** be committed to this repository.

---

## Project Structure

```
.
├── Clinical_Risk_Stratification_ML_algorithm_refactored_v3.1.ipynb   # Main notebook
├── README.md
├── .gitignore
│
├── dataset_split/          # Generated at runtime — not tracked by git
│   ├── X_train.csv
│   ├── X_val.csv
│   ├── X_test.csv
│   ├── y_train.csv
│   ├── y_val.csv
│   └── y_test.csv
│
└── models/                 # Generated at runtime — not tracked by git
    ├── logistic_regression.pkl
    ├── svm_linear.pkl
    ├── knn_k9.pkl
    ├── random_forest.pkl
    └── mlp_model.keras
```

---

## Pipeline Overview

The notebook is structured as a linear, top-to-bottom pipeline. Each section has a single responsibility and all configuration is centralised in Section 1.

```
1. Configuration
   └── Imports · Seeds · Project constants · Hyperparameter grids

2. Environment Setup
   └── Google Drive mount · Working directory

3. Data Loading
   └── Dataset download (PhysioNet) · CSV ingestion · Data dictionary parsing

4. Pre-processing
   ├── 4.1  Feature / target extraction
   ├── 4.2  Missing value audit and row removal
   └── 4.3  One-Hot Encoding of categorical features

5. Data Splitting
   ├── Train / Validation / Test (strict three-way split, stratified)
   └── Splits persisted as CSV (column names and indices preserved)

6. Exploratory Data Analysis  [training data only]
   ├── 6.1  Pairplot (last 10 features)
   ├── 6.2  PCA — 2-component projection
   ├── 6.3  Binary feature distributions
   ├── 6.4  Continuous feature boxplots
   ├── 6.5  Feature correlation matrix
   └── 6.6  Pearson correlation with target

7. Model Training and Evaluation
   ├── 7.1  Helper functions (evaluate_model · save_model · plot_training_history)
   ├── 7.2  Logistic Regression
   ├── 7.3  Support Vector Machine (linear kernel)
   ├── 7.4  K-Nearest Neighbours (K = 9)
   ├── 7.5  Random Forest + Feature Importance chart
   ├── 7.6  MLP — build_mlp() factory + shared scaler
   ├── 7.7  MLP — Hyperparameter search (manual grid)
   ├── 7.8  MLP — Final model (best hyperparameters) + training curves
   └── 7.9  MLP — Stratified K-Fold Cross-Validation

8. Comparative Evaluation
   ├── 8.1  Metrics table (validation set)
   ├── 8.2  Confusion matrices (validation set)
   └── 8.3  ROC curves — all models overlaid

9. Final Evaluation on Test Set
   └── Single run with the best model on the held-out test set
```

---

## Models

### Baseline Models

| Model | Key configuration |
|---|---|
| **Logistic Regression** | `class_weight="balanced"` · `StandardScaler` |
| **SVM (Linear kernel)** | `probability=True` · `class_weight` via kernel · `StandardScaler` |
| **KNN (K = 9)** | `n_neighbors=9` · `StandardScaler` |

All baselines are wrapped in a `sklearn.pipeline.Pipeline`, ensuring that the scaler is always fitted on training data and applied consistently to validation and test data.

### Random Forest

| Parameter | Value | Rationale |
|---|---|---|
| `n_estimators` | 500 | Stable estimates; marginal AUC gain beyond this point |
| `max_depth` | 6 | Limits tree complexity — primary regularisation lever |
| `class_weight` | `"balanced"` | Up-weights minority class (deaths) automatically |
| Scaling | None | Decision trees are invariant to monotonic feature transformations |

In addition to predictions, the Random Forest produces a **feature importance chart** (Top 20 features by Mean Decrease in Impurity), which is the most interpretable output for clinical stakeholders.

### Multi-layer Perceptron (MLP)

#### Architecture

```
Input(n_features)
    → Dense(units₁) → BatchNorm → ReLU → Dropout(p)
    → Dense(units₂) → BatchNorm → ReLU → Dropout(p)
    → [Dense(units₃) → BatchNorm → ReLU → Dropout(p)]   # optional 3rd layer
    → Dense(1, sigmoid)
```

`BatchNormalization` is placed before the activation (pre-activation order) to stabilise gradient flow and reduce sensitivity to weight initialisation.

#### Hyperparameter Search

A **manual grid search** is performed over the following axes:

| Parameter | Values searched |
|---|---|
| Learning rate | `1e-3`, `5e-4`, `1e-4` |
| Dropout rate | `0.20`, `0.30`, `0.40` |
| Layer sizes | `[256, 128, 64]` · `[128, 64]` · `[256, 128]` |

Each of the 27 combinations is trained with early stopping and scored by **validation AUC-ROC**. The best configuration is extracted automatically and used to train the final model. All grid values are defined as constants in Section 1 and can be extended without modifying any other cell.

#### Final Training Configuration

| Setting | Value |
|---|---|
| Loss | `binary_crossentropy` |
| Optimiser | `Adam` (learning rate from search) |
| Max epochs | 200 |
| Batch size | 128 |
| Early stopping | `patience=20, restore_best_weights=True` |
| Class imbalance | `class_weight="balanced"` via `compute_class_weight` |

#### Cross-Validation

A `StratifiedKFold` (5 folds) is run on the combined train+validation set using the best hyperparameters. Each fold trains a fresh model from scratch with its own scaler and class weights. Results are reported as **mean ± standard deviation** across folds for all five metrics.

---

## Evaluation Metrics

All models are evaluated on the same five metrics, chosen for their clinical relevance to a mortality prediction task:

| Metric | Definition | Clinical relevance |
|---|---|---|
| **Sensitivity** | TP / (TP + FN) | Fraction of true deaths correctly identified — the most critical metric: missing a death is the costliest error |
| **Specificity** | TN / (TN + FP) | Fraction of true survivors correctly identified — controls false alarms and unnecessary interventions |
| **AUC-ROC** | Area under the ROC curve | Discrimination across all thresholds; used as the primary ranking metric for model selection |
| **F1 Score** | Harmonic mean of precision and recall | Summary metric robust to class imbalance |
| **Accuracy** | (TP + TN) / total | Reported for completeness; treated as secondary given label imbalance |

The final comparative evaluation includes a **unified metrics table** (with best values highlighted), **side-by-side confusion matrices**, and **overlaid ROC curves** for all five models.

---

## Reproducing the Results

### Requirements

- Python 3.10+
- Google Colab (recommended) or a local environment with GPU support
- PhysioNet credentialed access to the MIMIC-II dataset

### Steps

**1. Clone the repository**
```bash
git clone https://github.com/usuario/repositorio.git
cd repositorio
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Place the MIMIC-II dataset**

Download `full_cohort_data.csv` and `data_dictionary.txt` from PhysioNet and place them at:
```
clinical-data-from-the-mimic-ii-database-for-a-case-study-on-indwelling-arterial-catheters-1.0/
├── full_cohort_data.csv
└── data_dictionary.txt
```
Alternatively, run the notebook — Section 3 downloads and extracts the zip automatically if the files are not present (requires PhysioNet authentication).

**4. Open and run the notebook top to bottom**
```bash
jupyter notebook Clinical_Risk_Stratification_ML_algorithm_refactored_v3.1.ipynb
```
On Google Colab, upload the notebook and run all cells. The pipeline is fully linear — no cell depends on output from a later cell.

**5. Reproducibility**

All random generators (Python, NumPy, TensorFlow) are seeded with `SEED = 42` at startup. Results should be identical across runs on the same hardware. Minor floating-point differences may occur across different GPU architectures.

---

## Key Design Decisions

**Single configuration cell.** All tunable values — dataset paths, split ratios, RF parameters, MLP grid — are defined as named constants in Section 1. Changing a value propagates automatically through the entire notebook.

**Strict data separation.** The test set is split off before any analysis begins. EDA, scaling, and model selection all operate exclusively on train/validation data. The test set is evaluated exactly once, in the final cell.

**No leakage in EDA.** All exploratory visualisations — including the PCA projection and correlation analysis — use `X_train` only. The PCA pipeline is fitted on training data and would be applied via `transform` (not `fit_transform`) to any new data.

**Scaler fitted once, reused everywhere.** For the MLP, a single `StandardScaler` is fitted on `X_train` and reused for all 27 search candidates and the final model. This prevents any information from validation data from influencing the scaling parameters.

**Uniform evaluation interface.** All models — including the Keras MLP — expose `predict()` and `predict_proba()` through a lightweight `MLPClassifierWrapper`. This allows a single `evaluate_model()` function and a single confusion matrix / ROC curve loop to handle every model without special-casing.

**`StratifiedKFold` over plain `KFold`.** The imbalanced class distribution makes stratification essential: plain `KFold` can produce folds where deaths are underrepresented, leading to optimistic and unstable estimates.

---

## Limitations

**Data quality and bias.** MIMIC-II is a retrospective dataset from a single institution (Beth Israel Deaconess Medical Center, Boston). Models trained on it may not generalise to other hospitals, patient populations, or care protocols.

**Correlation vs. causation.** The models identify statistical associations between clinical variables and mortality. They do not model causal mechanisms and should not be interpreted as establishing clinical causality.

**Interpretability.** Logistic Regression and Random Forest (via feature importances) offer the most transparent outputs. The MLP is a black-box model — its predictions cannot be directly traced to specific clinical variables without additional tools (e.g. SHAP values), which are outside the scope of this project.

**Temporal validity.** Clinical practice evolves. A model trained on data from a specific time period may degrade in performance as treatment protocols, equipment, and patient demographics change.

**Threshold sensitivity.** All classification metrics reported here use a decision threshold of 0.5. In clinical deployment, the optimal threshold would be determined by the relative cost of false negatives vs. false positives for the specific use case.

---

## Dependencies

```
tensorflow>=2.12
scikit-learn>=1.3
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
umap-learn>=0.5
```

A `requirements.txt` with pinned versions is included in the repository root.

---

## License and Data Access

The code in this repository is released under the **Apache 2.0 License**.

The MIMIC-II dataset is subject to the PhysioNet Credentialed Health Data License. You must apply for access at [physionet.org](https://physionet.org/content/mimic2-iaccd/1.0/) and agree to the data use terms before downloading any files. **Do not share or redistribute the data.**

---

## Citation

If you use this code or pipeline in your work, please cite the dataset:

> Raffa, J. (2016). Clinical data from the MIMIC-II database for a case study on indwelling arterial catheters (version 1.0). PhysioNet. https://doi.org/10.13026/C2NC7F

And the PhysioNet platform:

> Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R., ... & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation*, 101(23), e215–e220.
