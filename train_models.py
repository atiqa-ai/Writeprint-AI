"""Train, select and evaluate both WritePrint AI text classifiers on real data."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support,
)

BASE = Path(__file__).resolve().parent
DATASET = BASE / "output" / "writeprint_combined_5000.csv"
MODELS = BASE / "models"
REPORTS = BASE / "output" / "reports"
RANDOM_SEED = 42


def normalize_text(value: str) -> str:
    """Reduce whitespace but preserve casing, punctuation and author signals."""
    return re.sub(r"\s+", " ", value.replace("\ufeff", " ")).strip()


def load_validate(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Real dataset is missing: {path}. First run python run_all.py")
    raw = pd.read_csv(path, keep_default_na=False)
    expected = {"text", "writing_type", "author_name", "split", "source_dataset", "source_id"}
    if not expected.issubset(raw.columns):
        raise ValueError(f"Missing required dataset fields: {sorted(expected - set(raw.columns))}")
    if len(raw) != 5000:
        raise ValueError(f"Expected exactly 5000 source samples, got {len(raw)}")
    if raw["writing_type"].value_counts().to_dict() != {"AI": 2500, "Human": 2500}:
        raise ValueError("Expected exactly 2500 AI and 2500 Human texts")
    if raw["split"].value_counts().to_dict() != {"train": 4000, "validation": 500, "test": 500}:
        raise ValueError("Expected split counts train=4000, validation=500, test=500")
    if (raw.loc[raw["writing_type"] == "AI", "author_name"] != "").any():
        raise ValueError("AI samples must have no fabricated human author label")
    human = raw[raw.writing_type == "Human"]
    if len(human.author_name.unique()) != 50 or not human.author_name.value_counts().eq(50).all():
        raise ValueError("Expected 50 human authors with 50 articles each")
    for split, count in [("train", 40), ("validation", 5), ("test", 5)]:
        if not human[human.split == split].author_name.value_counts().eq(count).all():
            raise ValueError(f"Unexpected author distribution in {split}")
    raw["text"] = raw["text"].astype(str).map(normalize_text)
    if raw.text.eq("").any() or raw.text.map(lambda x: len(x.split()) < 20).any():
        raise ValueError("Dataset contains empty / extremely short documents")
    hashes = raw.text.map(lambda x: hashlib.sha256(x.encode("utf-8")).hexdigest())
    if hashes.duplicated().any():
        raise ValueError("Exact duplicate text found. Deduplicate before training to avoid leakage")
    return raw


def pipeline_for(model_name: str) -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2),
            max_features=15000, min_df=2, sublinear_tf=True,
            strip_accents="unicode", lowercase=True)),
        ("characters", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5),
            max_features=20000, min_df=2, sublinear_tf=True,
            strip_accents="unicode", lowercase=True)),
    ])
    if model_name == "LogisticRegression":
        clf = LogisticRegression(max_iter=1200, class_weight="balanced", random_state=RANDOM_SEED)
    elif model_name == "LinearSVC":
        clf = LinearSVC(class_weight="balanced", random_state=RANDOM_SEED)
    else:
        raise ValueError(model_name)
    return Pipeline([("features", features), ("classifier", clf)])


def score(model: Pipeline, texts, labels) -> dict:
    pred = model.predict(texts)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, pred, average="macro", zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(labels, pred)), 6),
        "precision_macro": round(float(precision), 6),
        "recall_macro": round(float(recall), 6),
        "f1_macro": round(float(f1), 6),
        "samples": int(len(labels)),
    }


def save_report(task_name: str, final: Pipeline, test: pd.DataFrame, label_col: str) -> None:
    y = test[label_col]
    pred = final.predict(test.text)
    classes = sorted(set(y) | set(pred))
    REPORTS.mkdir(parents=True, exist_ok=True)
    with (REPORTS / f"{task_name}_classification_report.json").open("w", encoding="utf-8") as f:
        json.dump(classification_report(y, pred, labels=classes, output_dict=True, zero_division=0), f, indent=2)
    matrix = confusion_matrix(y, pred, labels=classes)
    pd.DataFrame(matrix, index=classes, columns=classes).to_csv(REPORTS / f"{task_name}_confusion_matrix.csv")


def train_one(df: pd.DataFrame, task_name: str, label_col: str) -> dict:
    if task_name == "author_identifier":
        df = df[df.writing_type == "Human"].copy()
    train = df[df.split == "train"]
    val = df[df.split == "validation"]
    test = df[df.split == "test"]
    if train.empty or val.empty or test.empty:
        raise ValueError(f"Empty partition for {task_name}")

    comparison = {}
    for candidate in ["LogisticRegression", "LinearSVC"]:
        print(f"[INFO] Training {task_name} {candidate} on train partition ({len(train)})...", flush=True)
        pipe = pipeline_for(candidate)
        pipe.fit(train.text, train[label_col])
        comparison[candidate] = score(pipe, val.text, val[label_col])
        print(f"[INFO] Validation F1 macro: {comparison[candidate]['f1_macro']:.4f}", flush=True)

    chosen = sorted(comparison, key=lambda k: (-comparison[k]["f1_macro"], k))[0]
    dev = df[df.split.isin(["train", "validation"])]
    final = pipeline_for(chosen)
    print(f"[INFO] Refitting selected {task_name}: {chosen}, {len(dev)} documents...", flush=True)
    final.fit(dev.text, dev[label_col])
    test_metrics = score(final, test.text, test[label_col])
    MODELS.mkdir(exist_ok=True, parents=True)
    destination = MODELS / f"{task_name}.joblib"
    joblib.dump(final, destination, compress=3)
    save_report(task_name, final, test, label_col)
    print(f"[INFO] Test metrics for {task_name}: {test_metrics}", flush=True)
    return {
        "task": task_name,
        "selected_algorithm": chosen,
        "validation_comparison": comparison,
        "holdout_test_metrics": test_metrics,
        "n_train": len(train), "n_validation": len(val), "n_test": len(test),
        "classes": [str(x) for x in final.classes_],
        "artifact": str(destination.relative_to(BASE)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train both WritePrint AI classifiers")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    args = parser.parse_args()
    print("[INFO] Validating real 5000-row dataset", flush=True)
    df = load_validate(args.dataset)
    results = {
        "status": "trained_on_provided_real_dataset",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "dataset_n": len(df),
        "caveat": "AI-detection test scores are within the source-confounded combined dataset; do not claim general AI-text detection reliability.",
        "tasks": {},
    }
    results["tasks"]["ai_detector"] = train_one(df, "ai_detector", "writing_type")
    results["tasks"]["author_identifier"] = train_one(df, "author_identifier", "author_name")
    REPORTS.mkdir(exist_ok=True, parents=True)
    path = REPORTS / "training_results.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[SUCCESS] Models saved in {MODELS}; metrics: {path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        raise SystemExit(1)
