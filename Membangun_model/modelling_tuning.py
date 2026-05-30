import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import dagshub
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split


DATA_PATH = Path(__file__).parent / "bank_transactions_data_preprocessing.csv"
TARGET_COL = "TransactionType_Debit"
EXPERIMENT_NAME = "smsml-advanced"


def configure_tracking() -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        return

    dagshub_user = os.getenv("DAGSHUB_USER")
    dagshub_repo = os.getenv("DAGSHUB_REPO")

    if dagshub_user and dagshub_repo:
        dagshub.init(repo_owner=dagshub_user, repo_name=dagshub_repo, mlflow=True)
        return

    mlflow.set_tracking_uri("file:./mlruns")


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column not found: {TARGET_COL}")

    drop_cols = [
        "TransactionID",
        "AccountID",
        "TransactionDate",
        "PreviousTransactionDate",
    ]

    drop_cols = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=drop_cols)

    y = df[TARGET_COL].astype(int)
    X = df.drop(columns=[TARGET_COL])

    return X, y


def log_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, int(value), ha="center", va="center", color="black")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def log_feature_importance(model: RandomForestClassifier, columns: list[str], out_path: Path) -> None:
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1]
    data = pd.DataFrame(
        {
            "feature": [columns[i] for i in order],
            "importance": importances[order],
        }
    )
    data.to_csv(out_path, index=False)


def main() -> None:
    configure_tracking()
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data(DATA_PATH)
    X, y = build_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(random_state=42, n_jobs=-1)

    param_distributions = {
        "n_estimators": [200, 400, 600],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }

    search = RandomizedSearchCV(
        model,
        param_distributions=param_distributions,
        n_iter=10,
        scoring="f1",
        cv=3,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )

    with mlflow.start_run(run_name="rf_tuning"):
        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        preds = best_model.predict(X_test)
        probas = best_model.predict_proba(X_test)[:, 1]

        metrics = {
            "test_accuracy": float(accuracy_score(y_test, preds)),
            "test_f1": float(f1_score(y_test, preds)),
            "test_roc_auc": float(roc_auc_score(y_test, probas)),
            "cv_best_score": float(search.best_score_),
        }

        mlflow.log_params(search.best_params_)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(best_model, artifact_path="model")

        artifacts_dir = Path("artifacts")
        artifacts_dir.mkdir(exist_ok=True)

        report_path = artifacts_dir / "classification_report.txt"
        report_path.write_text(
            classification_report(y_test, preds, digits=4), encoding="utf-8"
        )
        mlflow.log_artifact(report_path.as_posix())

        cm_path = artifacts_dir / "confusion_matrix.png"
        log_confusion_matrix(y_test, preds, cm_path)
        mlflow.log_artifact(cm_path.as_posix())

        fi_path = artifacts_dir / "feature_importance.csv"
        log_feature_importance(best_model, list(X.columns), fi_path)
        mlflow.log_artifact(fi_path.as_posix())

        schema_path = artifacts_dir / "dataset_schema.json"
        schema_path.write_text(
            json.dumps({"columns": list(X.columns), "target": TARGET_COL}, indent=2),
            encoding="utf-8",
        )
        mlflow.log_artifact(schema_path.as_posix())


if __name__ == "__main__":
    main()
