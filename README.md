# CSCU9M5: Urban Infrastructure Failure Risk Prediction

A leak-free binary classification machine learning pipeline developed to predict urban infrastructure failure risk from structured inspection and environmental data (`urbandata.csv`). This repository accompanies the CSCU9M5 A3 academic poster and provides full reproducibility for exploratory data analysis, preprocessing, hyperparameter tuning, and model evaluation.

---

## 1. Project Overview

- **Task:** Binary classification (`failure`: Failure vs. No Failure)
- **Dataset:** `urbandata.csv` (n = 456 records, 12 features comprising numerical and categorical variables)
- **Class Distribution:** Moderate class imbalance with a failure rate of approximately **36.8%**
- **Primary Evaluation Metric:** **F1-score** (supplemented by **ROC-AUC**)

### Why F1-Score?
Because the dataset exhibits class imbalance (~36.8% failure cases), relying on plain accuracy can mask poor performance on the minority failure class. **F1-score** (the harmonic mean of Precision and Recall) was chosen as the primary evaluation and Grid Search optimization metric to penalize both missed infrastructure failures (False Negatives) and excessive false alarms (False Positives).

---

## 2. Exploratory Data Analysis & Data Cleaning

Initial visual exploration was performed in **Orange Data Mining** (`orange_eda.ows`) alongside statistical verification in Python (`machine-learning.ipynb`):

- **Non-Predictive Identifier Handling:** In Orange, `inspector_id` was explicitly set to **ignore** (rather than deleting columns from the raw dataset) to prevent identifier-based data leakage.
- **Outlier Detection & Conservative Thresholding (`material_flexibility`):**
  - Descriptive statistics on `material_flexibility` ($n = 456$) showed $Q_1 = 30.50$, $Q_3 = 34.03$, and $\text{IQR} = 3.53$.
  - All legitimate observations fall tightly within **24.92 – 40.45**.
  - Applying Tukey's extreme outlier rule ($Q_3 + 3.0 \times \text{IQR}$) yielded an upper fence of **44.62**.
  - A wide **empty gap** exists between **40.45 and 91.16** (containing zero observations), followed by **2 extreme anomalies** (0.44% of records) at **91.16** (`91.157913`).
  - **Cleaning Rule (`> 50`):** A **conservative deterministic threshold of `> 50`** was selected because it sits cleanly inside the empty gap (`40.45–91.16`) and above Tukey's extreme fence (`44.62`). This fixed domain-safe rule isolates the two `91.16` anomalies without leaking dataset statistics prior to train/validation splitting, while leaving safe headroom for valid upper-tail values in unseen data.
  - **Imputation Strategy:** Values exceeding `50` are replaced with `NaN` and imputed using **median imputation inside the cross-validation pipeline**, preserving all 456 observations without row deletion.
- **Mild Outliers (`1.5 × IQR`):** Mild outliers were identified in `moisture_stress` (39), `structural_mass_ratio` (19), `vibration_exposure` (9), `material_flexibility` (6), `infrastructure_age` (6), and `surface_debris` (3). These were retained as legitimate natural variation across urban infrastructure assets.

---

## 3. Methodology & Leak-Free Pipeline

All preprocessing transformations (imputation, scaling, and encoding) were encapsulated within a **scikit-learn `Pipeline`** so parameters are fitted strictly on training folds during cross-validation:

1. **Deterministic Anomaly Masking:** Convert `material_flexibility > 50` to `NaN`.
2. **In-Fold Preprocessing:** Median imputation for numerical features, feature scaling, and encoding for categorical variables (`inspection_season`, `inspection_window`).
3. **Validation & Tuning:** **5-fold Cross-Validation** paired with **Grid Search** optimizing for **F1-score**.
4. **Class Imbalance Mitigation:** Balanced class weighting (`class_weight='balanced'`) applied during training where supported.



## 4. Repository Structure

```text
.
├── urbandata.csv              # Raw urban infrastructure dataset (n = 456)
├── urbandata-clean.csv        # Cleaned dataset reference for comparison
├── machine-learning.ipynb     # Full Python EDA, leak-free pipeline, Grid Search & evaluation
├── orange_eda.ows             # Orange Data Mining exploratory workflow
├── histogram.png              # Distribution & anomaly visualization
└── README.md                  # Project documentation
```

---

## 5. How to Reproduce

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd <your-repository-folder>
   ```

2. **Install dependencies:**
   ```bash
   pip install numpy pandas scikit-learn matplotlib jupyter
   ```

3. **Run the notebook:**
   ```bash
   jupyter notebook machine-learning.ipynb
   ```
   Execute all cells sequentially to reproduce EDA, outlier verification, 5-fold cross-validation, Grid Search tuning, and final evaluation metrics.

4. **(Optional) Explore visually in Orange:**
   Open `orange_eda.ows` using [Orange Data Mining](https://orangedatamining.com/) to inspect variable distributions and feature settings (`inspector_id` set to ignore).
