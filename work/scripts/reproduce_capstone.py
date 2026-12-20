"""Reproduce the capstone results from the bundled anonymized dataset.

Runs the exact pipeline used in work/notebooks/capstone.ipynb:
median imputation -> standardisation -> logistic regression, on a
client-grouped 80/20 split (GroupShuffleSplit, seed 42), against a
majority-class baseline. Also re-runs the earlier random split for the
validation-design comparison.

Writes:
  work/results/reproduction_check.json   metrics from this run
  work/results/logistic_coefficients.json standardised coefficients

Usage:
    python work/scripts/reproduce_capstone.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "raw" / "content_refresh_anonymized.csv"
RESULTS_DIR = REPO_ROOT / "work" / "results"

# The 28 non-label-derived features used in the capstone notebook.
FEATURE_COLS = [
    "search_volume", "competition", "cpc", "word_count", "char_count",
    "impressions_90d", "clicks_90d", "pageviews_90d", "sessions_90d",
    "users_90d", "engaged_sessions_90d", "ai_sessions_90d",
    "scroll_events_90d", "days_with_impressions", "days_with_sessions",
    "impressions_last_30d", "clicks_last_30d", "sessions_last_30d",
    "impressions_prev_30d", "clicks_prev_30d", "sessions_prev_30d",
    "content_age_days", "days_since_last_update", "ctr", "avg_position",
    "engagement_rate", "scroll_rate", "ai_traffic_pct",
]
SEED = 42
TEST_SIZE = 0.20

# Values recorded in the capstone notebook (Colab, scikit-learn 1.5).
RECORDED = {
    "grouped": {"roc_auc": 0.8497, "accuracy": 0.7561, "precision": 0.8071,
                "recall": 0.6869, "f1": 0.7422},
    "baseline": {"roc_auc": 0.5000, "accuracy": 0.5109, "precision": 0.5109,
                 "recall": 1.0000, "f1": 0.6763},
    "random_split": {"roc_auc": 0.9124, "accuracy": 0.8218, "precision": 0.8429,
                     "recall": 0.8250, "f1": 0.8339},
    "confusion_matrix": {"tn": 2497, "fp": 517, "fn": 986, "tp": 2163},
}


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])


def score(y_true, y_pred, y_prob) -> dict:
    return {
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred), 4),
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    source_columns = df.shape[1]
    df["is_declining_label"] = (
        df["trend_direction"].astype(str).str.lower() == "down"
    ).astype(int)

    X = df[FEATURE_COLS].copy()
    y = df["is_declining_label"].copy()
    groups = df["client_id"].copy()

    # Primary evaluation: whole clients held out.
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    train_clients = set(groups.iloc[train_idx])
    test_clients = set(groups.iloc[test_idx])

    model = build_pipeline().fit(X_train, y_train)
    model_pred = model.predict(X_test)
    model_prob = model.predict_proba(X_test)[:, 1]

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    base_pred = baseline.predict(X_test)
    base_prob = baseline.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(y_test, model_pred).ravel()

    # Earlier random split, kept as the comparison that motivated grouping.
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    random_model = build_pipeline().fit(Xr_train, yr_train)
    random_metrics = score(yr_test, random_model.predict(Xr_test),
                           random_model.predict_proba(Xr_test)[:, 1])

    coefficients = pd.DataFrame({
        "feature": FEATURE_COLS,
        "coefficient": model.named_steps["classifier"].coef_[0],
    })
    coefficients["abs_coefficient"] = coefficients["coefficient"].abs()
    coefficients = coefficients.sort_values("abs_coefficient", ascending=False)

    results = {
        "source": "work/scripts/reproduce_capstone.py",
        "seed": SEED,
        "dataset": {
            "observations": int(len(df)),
            "source_columns": int(source_columns),
            "clients": int(groups.nunique()),
            "declining": int(y.sum()),
            "declining_rate": round(float(y.mean()), 4),
        },
        "grouped_split": {
            "strategy": "GroupShuffleSplit by client_id",
            "test_size": TEST_SIZE,
            "train_observations": int(len(X_train)),
            "test_observations": int(len(X_test)),
            "train_clients": len(train_clients),
            "test_clients": len(test_clients),
            "client_overlap": len(train_clients & test_clients),
            "test_declining": int(y_test.sum()),
            "test_not_declining": int(len(y_test) - y_test.sum()),
        },
        "grouped": score(y_test, model_pred, model_prob),
        "baseline": score(y_test, base_pred, base_prob),
        "random_split": random_metrics,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "recorded_in_notebook": RECORDED,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "reproduction_check.json").write_text(json.dumps(results, indent=2) + "\n")
    (RESULTS_DIR / "logistic_coefficients.json").write_text(
        json.dumps(coefficients.round(4).to_dict(orient="records"), indent=2) + "\n"
    )

    print(f"Dataset: {results['dataset']['observations']:,} observations, "
          f"{source_columns} columns, {results['dataset']['clients']} clients")
    print(f"Grouped split: {results['grouped_split']}")
    print()
    print(f"{'metric':<12}{'reproduced':>12}{'notebook':>10}")
    for split in ("grouped", "baseline", "random_split"):
        for metric in ("roc_auc", "accuracy", "precision", "recall", "f1"):
            print(f"{split + '.' + metric:<28}{results[split][metric]:>10.4f}"
                  f"{RECORDED[split][metric]:>10.4f}")
    print()
    print("Confusion matrix reproduced:", results["confusion_matrix"])
    print("Confusion matrix notebook:  ", RECORDED["confusion_matrix"])
    print()
    print("Top 5 standardised coefficients:")
    print(coefficients.head(5)[["feature", "coefficient"]].to_string(index=False))


if __name__ == "__main__":
    main()
