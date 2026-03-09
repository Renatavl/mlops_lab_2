from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn as mlflow_sklearn
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train weather model from prepared data")
    parser.add_argument("--input-dir", default="data/prepared", help="Directory with prepared train/test CSV files")
    parser.add_argument("--model-dir", default="models", help="Directory for model artifact")
    parser.add_argument("--reports-dir", default="reports", help="Directory for metrics and plots")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    return parser.parse_args()


def resolve_path(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def load_params(path: str) -> dict:
    params_path = resolve_path(path)
    with params_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def resolve_tracking_uri(tracking_uri: str | None) -> str:
    if tracking_uri:
        return tracking_uri

    tracking_dir = PROJECT_ROOT / "mlruns"
    tracking_dir.mkdir(parents=True, exist_ok=True)
    return tracking_dir.resolve().as_uri()


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )


def build_model(model_params: dict) -> LogisticRegression | RandomForestClassifier:
    model_type = model_params.get("model_type", "random_forest")
    random_state = int(model_params.get("random_state", 42))

    if model_type == "random_forest":
        max_depth = model_params.get("max_depth")
        if max_depth in ("None", "null", None):
            max_depth = None
        else:
            max_depth = int(max_depth)

        return RandomForestClassifier(
            n_estimators=int(model_params.get("n_estimators", 200)),
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )

    return LogisticRegression(max_iter=1000, random_state=random_state)


def get_feature_names(preprocessor: ColumnTransformer) -> list[str] | None:
    try:
        return preprocessor.get_feature_names_out().tolist()
    except Exception:
        return None


def plot_confusion_matrix(model_pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, output_path: Path) -> None:
    disp = ConfusionMatrixDisplay.from_estimator(
        model_pipeline,
        X_test,
        y_test,
        display_labels=["No", "Yes"],
    )
    disp.figure_.savefig(output_path, bbox_inches="tight")
    plt.close(disp.figure_)


def plot_feature_importance(model_pipeline: Pipeline, output_path: Path) -> Path | None:
    model = model_pipeline.named_steps["model"]
    preprocessor = model_pipeline.named_steps["preprocessor"]
    feature_names = get_feature_names(preprocessor)

    if hasattr(model, "feature_importances_"):
        importance_values = model.feature_importances_
    elif hasattr(model, "coef_"):
        importance_values = abs(model.coef_[0])
    else:
        return None

    if feature_names is None:
        feature_names = [f"feature_{index}" for index in range(len(importance_values))]

    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importance_values})
        .sort_values("importance", ascending=False)
        .head(20)
    )

    plt.figure(figsize=(10, 6))
    plt.barh(importance_df["feature"][::-1], importance_df["importance"][::-1])
    plt.title("Top 20 Feature Importances")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    return output_path


def compute_metrics(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)

    return {
        "accuracy_train": float(accuracy_score(y_train, y_pred_train)),
        "accuracy_test": float(accuracy_score(y_test, y_pred_test)),
        "f1_train": float(f1_score(y_train, y_pred_train, zero_division=0)),
        "f1_test": float(f1_score(y_test, y_pred_test, zero_division=0)),
        "precision_train": float(precision_score(y_train, y_pred_train, zero_division=0)),
        "precision_test": float(precision_score(y_test, y_pred_test, zero_division=0)),
        "recall_train": float(recall_score(y_train, y_pred_train, zero_division=0)),
        "recall_test": float(recall_score(y_test, y_pred_test, zero_division=0)),
    }


def main() -> None:
    args = parse_args()
    params = load_params(args.params)

    input_dir = resolve_path(args.input_dir)
    model_dir = resolve_path(args.model_dir)
    reports_dir = resolve_path(args.reports_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(input_dir / "train.csv")
    test_df = pd.read_csv(input_dir / "test.csv")
    metadata = json.loads((input_dir / "metadata.json").read_text(encoding="utf-8"))
    target_column = metadata.get("target_column", "RainTomorrow")

    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column]
    X_test = test_df.drop(columns=[target_column])
    y_test = test_df[target_column]

    model_params = params.get("model", {})
    mlflow_params = params.get("mlflow", {})
    metadata_params = params.get("metadata", {})

    preprocessor = build_preprocessor(X_train)
    model = build_model(model_params)
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

    tracking_uri = resolve_tracking_uri(mlflow_params.get("tracking_uri"))
    experiment_name = mlflow_params.get("experiment_name", "Rain_Australia_Classification")
    run_name = mlflow_params.get("run_name")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("model_type", model_params.get("model_type", "random_forest"))
        mlflow.log_param("random_state", int(model_params.get("random_state", 42)))
        mlflow.log_param("n_estimators", int(model_params.get("n_estimators", 200)))
        mlflow.log_param("max_depth", model_params.get("max_depth", "None"))
        mlflow.log_param("train_rows", int(len(train_df)))
        mlflow.log_param("test_rows", int(len(test_df)))
        mlflow.log_param("n_features", int(X_train.shape[1]))

        mlflow.set_tag("author", metadata_params.get("author", "Student"))
        mlflow.set_tag("dataset_version", metadata_params.get("dataset_version", "v1"))
        mlflow.set_tag("dataset_name", metadata_params.get("dataset_name", "Rain in Australia"))
        mlflow.set_tag("task", "classification")

        pipeline.fit(X_train, y_train)
        metrics = compute_metrics(pipeline, X_train, y_train, X_test, y_test)
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)

        model_path = model_dir / "model.joblib"
        metrics_path = reports_dir / "metrics.json"
        confusion_matrix_path = reports_dir / "confusion_matrix.png"
        feature_importance_path = reports_dir / "feature_importance.png"

        joblib.dump(pipeline, model_path)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        plot_confusion_matrix(pipeline, X_test, y_test, confusion_matrix_path)
        mlflow.log_artifact(str(confusion_matrix_path))

        importance_plot = plot_feature_importance(pipeline, feature_importance_path)
        if importance_plot is not None:
            mlflow.log_artifact(str(importance_plot))

        mlflow.log_artifact(str(metrics_path))
        mlflow_sklearn.log_model(pipeline, name="model")

    print("Training finished successfully.")
    print(f"Model artifact: {model_path}")
    print(f"Metrics: {metrics_path}")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")


if __name__ == "__main__":
    main()
