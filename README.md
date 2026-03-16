## Lab 8 - Data Versioning with DVC + S3 (California Housing)

This repository implements the required structure and scripts for **Lab 8: Data Versioning with DVC + S3** using the California Housing dataset.

### Repository structure

- `app/app.py` – FastAPI app exposing a simple `/predict` endpoint using the trained model.
- `src/train.py` – Training script that reads `data/housing.csv`, trains a model, and writes `model.joblib` and `metrics.json`.
- `data/housing.csv` – Tracked with DVC (not committed to Git).
- `.github/workflows/ci.yml` – GitHub Actions workflow that installs DVC, pulls data from S3, trains, uploads metrics, and builds/pushes a Docker image.

### Local setup

- **Create venv and install dependencies**

```bash
pip install -r requirements.txt
```

- **Download dataset**

Download the California Housing dataset from Kaggle and extract `housing.csv` into `data/housing.csv`.

### Task 1 – Create Dataset Version 1 (partial)

In a Python shell or script:

```python
import pandas as pd
df = pd.read_csv("data/housing_full.csv")
df.head(5000).to_csv("data/housing.csv", index=False)
```

This `data/housing.csv` is **Version 1**.

### Task 2 – Initialize DVC

From repo root:

```bash
dvc init
git add .dvc .dvcignore
git commit -m "Initialize DVC"

dvc add data/housing.csv
git add data/housing.csv.dvc .gitignore
git commit -m "Track housing.csv with DVC (Version 1)"
```

### Task 3 – Configure S3 remote

```bash
dvc remote add -d s3remote_ROLLNO s3://ROLLNO
dvc push -r s3remote_ROLLNO
```

Replace `ROLLNO` with your roll number.

### Task 4 – GitHub Actions workflow

`ci.yml` already:

- Installs Python + dependencies + DVC.
- Configures AWS credentials from GitHub secrets.
- Runs `dvc pull`.
- Runs `python src/train.py`.
- Uploads `metrics.json` as artifact and prints it to the GitHub summary.
- Builds and pushes a Docker image (tag: `DOCKERHUB_USERNAME/california-housing:latest`).

You must create these GitHub secrets:

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_SESSION_TOKEN`
- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN`

### Task 5/6/7 – Version 1, Version 2, and comparison

- **Version 1**: Use partial 5,000-row dataset, `dvc add`, `dvc push`, `git commit`, `git push`.
- **Version 2**: Replace `data/housing.csv` with full dataset, `dvc add`, `dvc push`, `git commit`, `git push`.
- GitHub Actions runs twice – collect `metrics.json` and dataset sizes and build your comparison table.

### Task 8 – Reproducibility

```bash
git checkout <commit-for-version-1>
dvc pull
python src/train.py
```

Metrics should match those stored for Version 1.


