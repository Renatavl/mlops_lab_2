from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare raw weather data for training")
    parser.add_argument("--input-path", default="data/raw/weatherAUS.csv", help="Path to raw CSV")
    parser.add_argument("--output-dir", default="data/prepared", help="Directory for prepared splits")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    return parser.parse_args()


def resolve_path(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def load_params(path: str) -> dict:
    params_path = resolve_path(path)
    with params_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def clean_dataframe(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    data = df.copy()
    data = data.dropna(subset=[target_column])

    if "Date" in data.columns:
        data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
        data["Year"] = data["Date"].dt.year
        data["Month"] = data["Date"].dt.month
        data["Day"] = data["Date"].dt.day
        data = data.drop(columns=["Date"])

    target = (
        data[target_column]
        .astype(str)
        .str.strip()
        .map({"No": 0, "Yes": 1})
    )
    valid_mask = target.notna()
    data = data.loc[valid_mask].copy()
    data[target_column] = target.loc[valid_mask].astype(int)
    return data


def split_and_impute(
    df: pd.DataFrame,
    target_column: str,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_column],
    )

    feature_columns = [column for column in train_df.columns if column != target_column]
    categorical_cols = train_df[feature_columns].select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_cols = train_df[feature_columns].select_dtypes(include=["number"]).columns.tolist()

    numeric_fill_values: dict[str, float] = {}
    categorical_fill_values: dict[str, str] = {}

    for column in numeric_cols:
        median_value = train_df[column].median()
        numeric_fill_values[column] = 0.0 if pd.isna(median_value) else float(median_value)

    for column in categorical_cols:
        mode = train_df[column].mode(dropna=True)
        categorical_fill_values[column] = "Unknown" if mode.empty else str(mode.iloc[0])

    for frame in (train_df, test_df):
        for column, value in numeric_fill_values.items():
            frame[column] = frame[column].fillna(value)
        for column, value in categorical_fill_values.items():
            frame[column] = frame[column].fillna(value)

    metadata = {
        "target_column": target_column,
        "feature_columns": feature_columns,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "split": {
            "test_size": test_size,
            "random_state": random_state,
        },
        "rows": {
            "train": int(len(train_df)),
            "test": int(len(test_df)),
            "total": int(len(df)),
        },
    }
    return train_df, test_df, metadata


def main() -> None:
    args = parse_args()
    params = load_params(args.params)

    target_column = params.get("dataset", {}).get("target_column", "RainTomorrow")
    test_size = float(params.get("split", {}).get("test_size", 0.2))
    random_state = int(params.get("split", {}).get("random_state", 42))

    input_path = resolve_path(args.input_path)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    df = clean_dataframe(df, target_column=target_column)
    train_df, test_df, metadata = split_and_impute(
        df=df,
        target_column=target_column,
        test_size=test_size,
        random_state=random_state,
    )

    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    metadata_path = output_dir / "metadata.json"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Prepared data saved successfully.")
    print(f"Train split: {train_path}")
    print(f"Test split: {test_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
