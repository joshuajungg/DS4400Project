"""
DS 4400 – Predicting Venture Capital Startup Success
Full Modeling Pipeline

Models:
  0. Majority-class baseline
  1. Rule-based baseline (funding threshold)
  2. Logistic Regression (L2)
  3. Linear Discriminant Analysis (LDA)
  4. k-Nearest Neighbors (kNN)
  5. Random Forest

Run (from project folder, with venv activated):
    pip install pandas scikit-learn matplotlib numpy
    python test3.py

Data and plots are resolved relative to this file so cwd does not matter.
"""

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    ConfusionMatrixDisplay,
    f1_score,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "startup_valuation_dataset.csv"

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape}")

# ─────────────────────────────────────────────
# 2. TARGET VARIABLE
# ─────────────────────────────────────────────
_exit_map = {True: 1, False: 0, "True": 1, "False": 0, 1: 1, 0: 0}
df["exited"] = df["exited"].map(_exit_map)
if df["exited"].isna().any():
    n_bad = df["exited"].isna().sum()
    print(f"Warning: dropping {n_bad} rows with invalid 'exited' values")
    df = df.dropna(subset=["exited"])
df["exited"] = df["exited"].astype(int)
print(f"Exit rate: {df['exited'].mean():.2%}")

# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING (early-stage only)
#    Excluded to prevent leakage:
#      - estimated_revenue_usd / estimated_valuation_usd (if used as features)
#      - exit_type
# ─────────────────────────────────────────────

df["funding_date"] = pd.to_datetime(df["funding_date"])
df["founded_year"] = pd.to_numeric(df["founded_year"], errors="coerce")

# Age of startup at first funding (years)
df["age_at_funding"] = df["funding_date"].dt.year - df["founded_year"]
df["age_at_funding"] = df["age_at_funding"].clip(lower=0)

# Number of co-investors listed
df["num_co_investors"] = df["co_investors"].fillna("").apply(
    lambda x: len([i for i in x.split(",") if i.strip()]) if x else 0
)

# log-transform skewed numeric columns
df["log_funding"] = np.log1p(df["funding_amount_usd"])
df["log_employees"] = np.log1p(df["employee_count"].fillna(0))

# ─────────────────────────────────────────────
# 4. FEATURE SELECTION
# ─────────────────────────────────────────────
NUMERIC_FEATURES = [
    "log_funding",
    "log_employees",
    "age_at_funding",
    "num_co_investors",
]

CATEGORICAL_FEATURES = ["industry", "region", "funding_round"]

# One-hot encode categoricals
df_encoded = pd.get_dummies(df[CATEGORICAL_FEATURES], drop_first=True)

# Final feature matrix
X = pd.concat(
    [df[NUMERIC_FEATURES].reset_index(drop=True), df_encoded.reset_index(drop=True)],
    axis=1,
)
y = df["exited"].to_numpy()

# Drop rows with remaining NaNs
mask = ~X.isnull().any(axis=1)
X = X[mask].reset_index(drop=True)
y = y[mask]
dates = df.loc[mask, "funding_date"].reset_index(drop=True)

print(f"Feature matrix: {X.shape[0]} rows × {X.shape[1]} columns")

# ─────────────────────────────────────────────
# 5. TIME-BASED TRAIN / TEST SPLIT
#    Train: funded before 2020 | Test: 2020+
# ─────────────────────────────────────────────
cutoff = pd.Timestamp("2020-01-01")
train_idx = dates < cutoff
test_idx = dates >= cutoff

X_train, X_test = X[train_idx.values], X[test_idx.values]
y_train, y_test = y[train_idx.values], y[test_idx.values]

print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
print(f"Train exit rate: {y_train.mean():.2%} | Test exit rate: {y_test.mean():.2%}")

# Inner CV: stratified folds on the *training* time window (shuffle for stable splits).
# Note: this is not temporal CV; outer split remains time-based.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def best_f1_threshold(y_true, proba_positive):
    """Pick threshold on training probs that maximizes F1 for the positive class."""
    best_t, best_f = 0.5, -1.0
    for t in np.arange(0.05, 0.951, 0.01):
        pred = (proba_positive >= t).astype(int)
        f = f1_score(y_true, pred, pos_label=1, zero_division=0)
        if f > best_f:
            best_t, best_f = t, f
    return best_t


# ─────────────────────────────────────────────
# 6. HELPER – evaluate any fitted model
# ─────────────────────────────────────────────
def evaluate(name, model, X_tr, y_tr, X_te, y_te, results, tune_threshold=True):
    prob = model.predict_proba(X_te)[:, 1]
    roc = roc_auc_score(y_te, prob)
    pr = average_precision_score(y_te, prob)

    if tune_threshold:
        prob_tr = model.predict_proba(X_tr)[:, 1]
        thresh = best_f1_threshold(y_tr, prob_tr)
        pred = (prob >= thresh).astype(int)
    else:
        pred = model.predict(X_te)
        thresh = None

    print(f"\n{'='*50}")
    print(f"{name}")
    if thresh is not None:
        print(f"  Decision threshold (from train F1): {thresh:.3f}")
    print(f"  ROC-AUC : {roc:.4f}")
    print(f"  PR-AUC  : {pr:.4f}")
    print(
        classification_report(
            y_te, pred, target_names=["No Exit", "Exit"], zero_division=0
        )
    )
    results.append({"Model": name, "ROC-AUC": roc, "PR-AUC": pr})
    return prob


results = []

# ─────────────────────────────────────────────
# 7. BASELINE 0 – Majority-Class Classifier
# ─────────────────────────────────────────────
from sklearn.dummy import DummyClassifier

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
evaluate(
    "Majority-Class Baseline",
    dummy,
    X_train,
    y_train,
    X_test,
    y_test,
    results,
    tune_threshold=False,
)

# ─────────────────────────────────────────────
# 8. BASELINE 1 – Rule-Based (Funding Threshold)
# ─────────────────────────────────────────────
thresholds = np.percentile(X_train["log_funding"], np.arange(10, 95, 5))
best_thresh, best_f1 = thresholds[0], 0
for t in thresholds:
    pred = (X_train["log_funding"] >= t).astype(int)
    f = f1_score(y_train, pred, pos_label=1, zero_division=0)
    if f > best_f1:
        best_f1, best_thresh = f, t

print(f"\nRule-based threshold (log_funding): {best_thresh:.4f}")


class RuleBasedClassifier:
    def __init__(self, threshold):
        self.threshold = threshold

    def fit(self, X, y):
        return self

    def predict(self, X):
        return (X["log_funding"] >= self.threshold).astype(int).to_numpy()

    def predict_proba(self, X):
        p = (X["log_funding"] - X["log_funding"].min()) / (
            X["log_funding"].max() - X["log_funding"].min() + 1e-9
        )
        return np.column_stack([1 - p, p])


rule = RuleBasedClassifier(best_thresh)
rule.fit(X_train, y_train)
evaluate(
    "Rule-Based Baseline",
    rule,
    X_train,
    y_train,
    X_test,
    y_test,
    results,
    tune_threshold=False,
)

# ─────────────────────────────────────────────
# 9. MODEL 1 – Logistic Regression (L2)
# ─────────────────────────────────────────────
lr_pipe = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                penalty="l2",
                solver="lbfgs",
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            ),
        ),
    ]
)

param_grid_lr = {"clf__C": [0.001, 0.01, 0.1, 1, 10]}
gs_lr = GridSearchCV(
    lr_pipe,
    param_grid_lr,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1,
    refit=True,
)
gs_lr.fit(X_train, y_train)
print(
    f"\nBest LR C: {gs_lr.best_params_['clf__C']}  CV ROC-AUC: {gs_lr.best_score_:.4f}"
)
lr_probs = evaluate(
    "Logistic Regression (L2)", gs_lr, X_train, y_train, X_test, y_test, results
)

# ─────────────────────────────────────────────
# 10. MODEL 2 – Linear Discriminant Analysis
# ─────────────────────────────────────────────
lda_pipe = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "clf",
            LinearDiscriminantAnalysis(solver="svd", priors=np.array([0.5, 0.5])),
        ),
    ]
)
lda_pipe.fit(X_train, y_train)
lda_probs = evaluate(
    "Linear Discriminant Analysis",
    lda_pipe,
    X_train,
    y_train,
    X_test,
    y_test,
    results,
)

# ─────────────────────────────────────────────
# 11. MODEL 3 – k-Nearest Neighbors
# ─────────────────────────────────────────────
knn_pipe = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_jobs=1)),
    ]
)

param_grid_knn = {
    "clf__n_neighbors": [5, 11, 21, 51, 101],
    "clf__weights": ["uniform", "distance"],
}
gs_knn = GridSearchCV(
    knn_pipe,
    param_grid_knn,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1,
    refit=True,
)
gs_knn.fit(X_train, y_train)
print(
    f"\nBest kNN params: {gs_knn.best_params_}  CV ROC-AUC: {gs_knn.best_score_:.4f}"
)
knn_probs = evaluate(
    "k-Nearest Neighbors", gs_knn, X_train, y_train, X_test, y_test, results
)

# ─────────────────────────────────────────────
# 12. MODEL 4 – Random Forest
# ─────────────────────────────────────────────
rf_pipe = Pipeline(
    [
        (
            "clf",
            RandomForestClassifier(
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        )
    ]
)

param_grid_rf = {
    "clf__n_estimators": [100, 300],
    "clf__max_depth": [None, 10, 20],
    "clf__min_samples_leaf": [1, 5],
}
gs_rf = GridSearchCV(
    rf_pipe,
    param_grid_rf,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1,
    refit=True,
)
gs_rf.fit(X_train, y_train)
print(
    f"\nBest RF params: {gs_rf.best_params_}  CV ROC-AUC: {gs_rf.best_score_:.4f}"
)
rf_probs = evaluate(
    "Random Forest", gs_rf, X_train, y_train, X_test, y_test, results
)

# ─────────────────────────────────────────────
# 13. COMPARISON TABLE
# ─────────────────────────────────────────────
results_df = pd.DataFrame(results).set_index("Model")
print("\n\n" + "=" * 50)
print("MODEL COMPARISON")
print(results_df.round(4).to_string())

# ─────────────────────────────────────────────
# 14. PLOTS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

models_to_plot = {
    "Logistic Regression": lr_probs,
    "LDA": lda_probs,
    "kNN": knn_probs,
    "Random Forest": rf_probs,
}
for name, prob in models_to_plot.items():
    RocCurveDisplay.from_predictions(y_test, prob, name=name, ax=axes[0])
axes[0].plot([0, 1], [0, 1], "k--", label="Chance")
axes[0].set_title("ROC Curves")
axes[0].legend(fontsize=8)

for name, prob in models_to_plot.items():
    PrecisionRecallDisplay.from_predictions(y_test, prob, name=name, ax=axes[1])
axes[1].set_title("Precision-Recall Curves")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(ROOT / "roc_pr_curves.png", dpi=150)
plt.close()

rf_model = gs_rf.best_estimator_.named_steps["clf"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
top20 = importances.nlargest(20)

plt.figure(figsize=(8, 6))
top20.sort_values().plot(kind="barh", color="steelblue")
plt.title("Top 20 Feature Importances (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(ROOT / "feature_importance.png", dpi=150)
plt.close()

ConfusionMatrixDisplay.from_estimator(
    gs_rf,
    X_test,
    y_test,
    display_labels=["No Exit", "Exit"],
    cmap="Blues",
)
plt.title("Confusion Matrix – Random Forest")
plt.tight_layout()
plt.savefig(ROOT / "confusion_matrix_rf.png", dpi=150)
plt.close()

print(
    f"\nPlots saved under {ROOT}: roc_pr_curves.png, "
    "feature_importance.png, confusion_matrix_rf.png"
)
