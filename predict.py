"""Load the genuinely trained WritePrint AI classifiers and predict text."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
from train_models import BASE, normalize_text


def writing_statistics(text: str) -> dict:
    words = re.findall(r"\b[\w'-]+\b", text)
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    return {
        "word_count": len(words),
        "sentence_count": len(sentences),
        "average_word_length": round(sum(map(len, words)) / len(words), 2) if words else 0,
        "average_sentence_length": round(len(words) / len(sentences), 2) if sentences else 0,
        "vocabulary_diversity": round(len(set(w.lower() for w in words)) / len(words), 3) if words else 0,
    }


def infer(text: str, model_dir: Path = BASE / "models") -> dict:
    text = normalize_text(text)
    if len(text) < 20:
        raise ValueError("Please enter at least 20 characters")
    ai_path = model_dir / "ai_detector.joblib"
    author_path = model_dir / "author_identifier.joblib"
    if not ai_path.exists() or not author_path.exists():
        raise FileNotFoundError("Trained model files are missing. Run python run_all.py with source dataset access first.")
    # joblib files should only be loaded from trusted project sources.
    detector = joblib.load(ai_path)
    author_model = joblib.load(author_path)
    label = str(detector.predict([text])[0])
    result = {
        "writing_type_prediction": label,
        "writing_statistics": writing_statistics(text),
        "cautions": ["AI detection is an estimate, not proof of authorship."],
    }
    if hasattr(detector, "predict_proba"):
        p = detector.predict_proba([text])[0]
        result["detector_class_scores"] = {
            str(k): round(float(v), 4) for k, v in zip(detector.classes_, p)
        }
        result["cautions"].append("Classification scores are not externally calibrated probabilities.")
    if result["writing_statistics"]["word_count"] < 80:
        result["cautions"].append("Text is shorter than typical news articles in the training set; results can be unreliable.")
    if label == "Human":
        score = author_model.decision_function([text])[0]
        rank = np.argsort(score)[::-1][:3]
        result["top_known_authors"] = [
            {"author": str(author_model.classes_[i]), "decision_score": round(float(score[i]), 4)}
            for i in rank
        ]
        result["cautions"].append("Author matches are limited to the 50 known Reuters authors.")
    else:
        result["top_known_authors"] = []
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str)
    group.add_argument("--file", type=Path)
    a = p.parse_args()
    text = a.text if a.text is not None else a.file.read_text(encoding="utf-8")
    print(json.dumps(infer(text), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
