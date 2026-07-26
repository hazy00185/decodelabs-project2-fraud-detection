import pandas as pd

df = pd.read_csv("creditcard.csv")

print(df.shape)
print(df.head())
print(df.isna().sum())
print(df.dtypes)

# Class distribution check (fraud vs legitimate)
print(df["Class"].value_counts())
print(df["Class"].value_counts(normalize=True) * 100)
from sklearn.model_selection import train_test_split

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train shape:", X_train.shape, "| Test shape:", X_test.shape)
print("Train fraud %:", y_train.value_counts(normalize=True)[1] * 100)
print("Test fraud %:", y_test.value_counts(normalize=True)[1] * 100)

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# ---- Pipeline 1: Logistic Regression (needs scaling) ----
pipe_lr = Pipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])

# ---- Pipeline 2: Random Forest (no scaling needed) ----
pipe_rf = Pipeline([
    ("smote", SMOTE(random_state=42)),
    ("classifier", RandomForestClassifier(random_state=42))
])

# ---- Train both on TRAIN data only ----
pipe_lr.fit(X_train, y_train)
pipe_rf.fit(X_train, y_train)

# ---- Predict on untouched TEST data ----
pred_lr = pipe_lr.predict(X_test)
pred_rf = pipe_rf.predict(X_test)

print("=== Logistic Regression ===")
print(classification_report(y_test, pred_lr))
print("ROC-AUC:", roc_auc_score(y_test, pipe_lr.predict_proba(X_test)[:, 1]))
print(confusion_matrix(y_test, pred_lr))

print("\n=== Random Forest ===")
print(classification_report(y_test, pred_rf))
print("ROC-AUC:", roc_auc_score(y_test, pipe_rf.predict_proba(X_test)[:, 1]))
print(confusion_matrix(y_test, pred_rf))
from sklearn.model_selection import GridSearchCV

param_grid_rf = {
    "classifier__n_estimators": [100],
    "classifier__max_depth": [10, 20, None]
}

grid_rf = GridSearchCV(
    pipe_rf,
    param_grid_rf,
    cv=3,
    scoring="recall",
    n_jobs=-1,
    verbose=2
)

grid_rf.fit(X_train, y_train)

print("Best params:", grid_rf.best_params_)
best_pred = grid_rf.predict(X_test)
print(classification_report(y_test, best_pred))
print("Final ROC-AUC:", roc_auc_score(y_test, grid_rf.predict_proba(X_test)[:, 1]))