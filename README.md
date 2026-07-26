# Project 2: Fraud Detection Pipeline (Supervised Learning)

## Overview
This project builds and evaluates a machine learning pipeline to detect fraudulent credit card transactions in a highly imbalanced dataset. Rather than relying on misleading accuracy scores, the models are evaluated using Precision, Recall, and ROC-AUC — metrics that actually matter for fraud detection.

## Dataset
- **Source:** [Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Kaggle, by mlg-ulb)
- **Size:** 284,807 transactions
- **Features:** Time, Amount, and 28 anonymized PCA components (V1–V28)
- **Class distribution:** 99.83% legitimate vs 0.17% fraudulent (highly imbalanced)

## Methodology
1. **Stratified train/test split** (80/20) performed *before* any resampling or scaling, to prevent data leakage.
2. **imblearn Pipelines** used to safely apply SMOTE only within the training fold:
   - Logistic Regression pipeline: `StandardScaler → SMOTE → LogisticRegression`
   - Random Forest pipeline: `SMOTE → RandomForestClassifier`
3. **GridSearchCV** (3-fold cross-validation, scoring = recall) used to tune Random Forest hyperparameters (`n_estimators`, `max_depth`).
4. **Evaluation** performed only on the untouched test set using Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix.

## Results

| Model | Precision | Recall | ROC-AUC | False Alarms |
|---|---|---|---|---|
| Logistic Regression | 0.06 | 0.92 | 0.971 | 1,467 |
| Random Forest (default) | 0.84 | 0.83 | 0.964 | 16 |
| Random Forest (tuned, recall-optimized) | 0.52 | 0.89 | **0.985** | higher |

## Key Insight
Logistic Regression achieved high recall but an unusable precision (too many false alarms). Random Forest offered the best balance, and tuning it for recall further improved ROC-AUC to 0.985 — a deliberate trade-off, since missing a fraudulent transaction (false negative) is costlier to a business than a false alarm.

## Tools Used
`pandas`, `scikit-learn`, `imbalanced-learn (SMOTE)`

## How to Run
1. Download `creditcard.csv` from the Kaggle link above and place it in this folder.
2. Install dependencies: `pip install pandas scikit-learn imbalanced-learn`
3. Run: `python project2.py`