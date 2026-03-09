# MLOps Lab 2 — DVC pipeline

## Project structure

- `src/prepare.py` — deterministic data preparation and train/test split
- `src/train.py` — model training, evaluation, artifact export, MLflow logging
- `params.yaml` — split, model, and MLflow parameters
- `dvc.yaml` — DVC pipeline definition

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## DVC workflow

```bash
git init
dvc init
mkdir ../dvc_storage
dvc remote add -d mylocal ../dvc_storage
```

## Track raw data

```bash
dvc add data/raw/weatherAUS.csv
git add data/raw/weatherAUS.csv.dvc data/raw/.gitignore .dvc/config
git commit -m "Initialize DVC and track raw data"
dvc push
```

## Run the pipeline

```bash
dvc repro
```

## Reproducibility check

1. Run `dvc repro` again — DVC should skip unchanged stages.
2. Change `model.n_estimators` or `model.max_depth` in `params.yaml`.
3. Run `dvc repro` once more — DVC should rerun only `train`.

## MLflow UI

```bash
mlflow ui --backend-store-uri ./mlruns --port 5000
```

Open http://127.0.0.1:5000
