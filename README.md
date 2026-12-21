# DataScienceProject
# Road Traffic Accidents (RTA) Analysis & Severity Prediction

An end-to-end data science pipeline that cleans, explores, and models the Road Traffic Accidents (RTA) dataset to predict **accident severity** (`Slight Injury`, `Serious Injury`, and `Fatal injury`) using a K-Nearest Neighbors (KNN) classifier.

---

## Project Overview

This project is split into two main stages:
1. **Data Cleaning, Feature Engineering & EDA (`clean_and_eda.py`)** — Handles missing values, fixes corrupted text entries, creates new features, generates exploratory visualizations, and exports a cleaned dataset.
2. **Modeling & Interactive Prediction (`train_knn.py`)** — Preprocesses features with a scikit-learn `Pipeline`, balances the training set using **random oversampling**, trains a KNN classifier (`n_neighbors=3`), evaluates performance, and provides an interactive CLI predictor for new accident scenarios.
3. Powerbi Link:https://drive.google.com/drive/folders/17UPjLXKyA54RFX_PRQH2TZFFHW2dDHZH?usp=sharing

---

## Data Cleaning & Preprocessing

- **Mode Imputation:** Filled missing values in `Vehicle_driver_relation` and `Owner_of_vehicle` using their most frequent value (mode).
- **Structured Missing-Value Handling:**
  - Mapped hidden missing labels (`na`, `NA`, `unknown`, `UNKNOWN`, `Unknown or other`) to `"Unknown"` for casualty and vehicle-defect columns.
  - Standardized hidden missing labels to `NaN` for environmental, road, and target columns so they can be properly handled during modeling.
- **Text Normalization:** Fixed corrupted strings such as `"NormalNormal"` → `"Normal"`, `"Rural village areasOffice areas"` → `NaN`, malformed `"statioNot a Pedestrianry"` descriptions in `Pedestrian_movement`, and stray numeric entries (`"5"`, `"7"`) in `Defect_of_vehicle` and `Age_band_of_casualty`.
- **Numeric & Time Conversion:** Parsed `Time` into an `Hour` feature (`0–23`), coerced `Number_of_vehicles_involved` and `Number_of_casualties` to numeric, and imputed missing numeric values with the median.

---

## Feature Engineering

- **`Hour`**: Extracted hour of the day from accident `Time`.
- **`Is_Weekend`**: Binary indicator (`1` for Friday/Saturday, `0` otherwise).
- **`Total_Affected`**: Sum of `Number_of_vehicles_involved` and `Number_of_casualties`.
- **`Severity_Target`**: Numeric mapping of `Accident_severity` (`Slight Injury: 0`, `Serious Injury: 1`, `Fatal injury: 2`).

---

## Exploratory Data Analysis (EDA)

The cleaning script generates six visualizations covering:
1. Number of accidents by **hour of the day**
2. Number of accidents by **day of the week**
3. Accidents by **weather conditions** and **road surface conditions**
4. Distribution of **driver age** and **driving experience**
5. Top **causes of accidents**
6. **Accident severity** grouped by road surface and lighting conditions

*(Add your exported PNG images to a `figures/` folder and link them here, e.g., `![Accidents by Hour](figures/accidents_by_hour.png)`.)*

---

## Machine Learning Pipeline (KNN)

- **Train/Test Split:** 75% training / 25% testing with stratification on `Accident_severity`.
- **Class Balancing:** Applied **Random Oversampling** on the **training set only** to prevent data leakage and address class imbalance.
- **Preprocessing Pipeline (`ColumnTransformer`):**
  - *Categorical features:* `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(handle_unknown='ignore')`
  - *Numerical features:* `SimpleImputer(strategy='median')` → `StandardScaler()`
- **Classifier:** `KNeighborsClassifier(n_neighbors=3, metric='euclidean')`
- **Evaluation:** Reports Accuracy, Confusion Matrix, and Classification Report on the untouched test set.
- **Interactive Prediction:** Allows a user to select key conditions (`Road_surface_conditions`, `Light_conditions`, `Type_of_collision`, `Hour`, and `Total_Affected`) while filling the remaining features with default modes/medians to get a predicted severity and class probabilities.

---

report.pdf
└── figures/
