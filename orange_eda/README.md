# Exploratory Data Analysis (Orange Data Mining)

This folder contains the Orange Data Mining workflow (`.ows`) and visual evidence used for initial data inspection and raw data cleaning on `urbandata.csv` (456 city blocks, 12 variables) prior to modelling in Python.

## Workflow Summary
1. **Data Loading (`File`):** Configured `failure` as the binary categorical target (`0/1`) and set `inspector_id` to `skip` to prevent overfitting to individual inspectors.
2. **Error & Anomaly Detection (`Feature Statistics` & `Distributions`):**
   - **Extreme Outliers:** Identified 2 anomalous records in `material_flexibility` with identical values of `91.16` (far outside the normal distribution of `24.9–41.0`).
   - **Categorical Typos:** Detected 1 typo in `inspection_season` (`sumer` instead of `summer`) and 1 typo in `inspection_window` (`morni7ng` instead of `morning`).
   - **Missing Values:** Found 11 missing numeric cells (0.2%) across 5 features (`infrastructure_age`, `moisture_stress`, `recent_precipitation`, `structural_mass_ratio`, `vibration_exposure`).
3. **Raw Cleaning (`Edit Domain` & `Select Rows`):**
   - Corrected both categorical typos (`sumer` → `summer`, `morni7ng` → `morning`).
   - Handled extreme outliers (`material_flexibility > 50`).
