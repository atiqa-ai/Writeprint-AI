"""Inference and reporting helpers for the WritePrint AI Streamlit dashboard.

Consumes the existing, locally trained scikit-learn pipeline artifacts. It never
re-trains models and never interprets decision_function margins as probabilities.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import math
from pathlib import Path
import re

import joblib
import numpy as np

MAX_TEXT_CHARS = 120_000
MAX_FILE_BYTES = 5 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}
COMMON_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "for",
    "from", "had", "has", "have", "he", "her", "his", "i", "in", "into", "is",
    "it", "its", "me", "my", "not", "of", "on", "or", "our", "she", "so", "that",
    "the", "their", "them", "there", "these", "they", "this", "to", "was", "we",
    "were", "what", "when", "which", "who", "will", "with", "you", "your",
}


def normalize_text(value: str) -> str:
    """Match the normalization used by the provided training script."""
    return re.sub(r"\s+", " ", value.replace("\ufeff", " ")).strip()


def extract_file_text(filename: str, contents: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("Supported files: .txt, .md, .pdf and .docx")
    if not contents:
        raise ValueError("The uploaded file is empty.")
    if len(contents) > MAX_FILE_BYTES:
        raise ValueError("The uploaded file exceeds the 5 MB limit.")
    if suffix in {".txt", ".md"}:
        try:
            return contents.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Text files must use UTF-8 encoding.") from exc
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF support needs: python -m pip install pypdf") from exc
        try:
            reader = PdfReader(io.BytesIO(contents))
            if len(reader.pages) > 80:
                raise ValueError("PDF files are limited to 80 pages.")
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("This PDF could not be read. Check whether it is encrypted or damaged.") from exc
        if not text.strip():
            raise ValueError("This PDF has no extractable text. Scanned pages require OCR, which this app does not include.")
        return text
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("DOCX support needs: python -m pip install python-docx") from exc
    try:
        doc = Document(io.BytesIO(contents))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" ".join(cell.text for cell in row.cells))
        return "\n".join(parts)
    except Exception as exc:
        raise ValueError("This DOCX file could not be read. Check whether it is damaged.") from exc


def text_statistics(text: str) -> dict:
    words = re.findall(r"\b[\w'-]+\b", text, flags=re.UNICODE)
    sentences = [part for part in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if part.strip()]
    words_lower = [w.lower() for w in words]
    interesting = [w for w in words_lower if len(w) > 2 and w not in COMMON_WORDS]
    common = Counter(interesting).most_common(10)
    return {
        "word_count": len(words),
        "sentence_count": len(sentences),
        "character_count": len(text),
        "unique_word_count": len(set(words_lower)),
        "average_word_length": round(sum(map(len, words)) / len(words), 2) if words else 0.0,
        "average_sentence_length": round(len(words) / len(sentences), 2) if sentences else 0.0,
        "vocabulary_diversity": round(len(set(words_lower)) / len(words), 3) if words else 0.0,
        "estimated_reading_minutes": max(1, math.ceil(len(words) / 200)) if words else 0,
        "common_terms": [{"term": term, "count": count} for term, count in common],
    }


def _predict_detector(detector, text: str) -> dict:
    classes = [str(x) for x in detector.classes_]
    if len(classes) != 2 or set(classes) != {"AI", "Human"}:
        raise ValueError("The detector does not have the expected AI/Human classes.")
    label = str(detector.predict([text])[0])
    if label not in {"AI", "Human"}:
        raise ValueError("Detector returned an unknown class label.")
    output = {"label": label, "margins": None, "score_label": "not available"}
    if hasattr(detector, "decision_function"):
        raw = np.asarray(detector.decision_function([text]))
        if raw.size != 1:
            raise ValueError("Expected one binary decision score.")
        signed = float(raw.reshape(-1)[0])
        # sklearn binary decision_function is positive toward classes_[1].
        positive_class = classes[1]
        output["margins"] = {
            positive_class: round(signed, 5), classes[0]: round(-signed, 5)
        }
        output["score_label"] = "signed model margin (not probability)"
    return output


def _predict_authors(author_model, text: str) -> dict:
    classes = [str(x) for x in author_model.classes_]
    raw = np.asarray(author_model.decision_function([text]))
    if raw.ndim != 2 or raw.shape != (1, len(classes)):
        raise ValueError("Unexpected author decision-score format.")
    values = raw[0]
    # Scores are one-vs-rest SVM margins. Not probabilities or relative percentages.
    order = np.argsort(-values)
    rows = [
        {"author": classes[int(index)], "score": round(float(values[index]), 5),
         "rank": rank + 1, "sign": "Positive" if values[index] >= 0 else "Negative"}
        for rank, index in enumerate(order)
    ]
    return {"top_author": str(author_model.predict([text])[0]), "rankings": rows}


def analyze_text(text: str, detector, author_model) -> dict:
    normalized = normalize_text(text)
    if len(normalized) < 20:
        raise ValueError("Enter at least 20 characters to analyze.")
    if len(normalized) > MAX_TEXT_CHARS:
        raise ValueError(f"Text is too long. Maximum {MAX_TEXT_CHARS:,} characters.")
    detector_result = _predict_detector(detector, normalized)
    author_result = _predict_authors(author_model, normalized)
    stats = text_statistics(normalized)
    notes = [
        "AI-vs-human prediction is an estimate, not evidence of authorship.",
        "Signed author scores are classifier margins; they are not probabilities or writing-quality ratings.",
        "Known-author matching is restricted to the authors in the Reuters C50 training set.",
        "The AI detector was trained on source-confounded news datasets; performance on other genres is unverified.",
    ]
    if detector_result["label"] == "AI":
        notes.append("Author rankings for AI-like text show resemblance to known authors only, not actual authorship.")
    if stats["word_count"] < 80:
        notes.append("Short input: fewer than 80 words; predictions may be less reliable.")
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "text_sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        "detector": detector_result,
        "authors": author_result,
        "statistics": stats,
        "notes": notes,
    }


def load_models(model_dir: Path):
    directory = Path(model_dir)
    paths = [directory / "ai_detector.joblib", directory / "author_identifier.joblib"]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing trained models: " + ", ".join(missing))
    # Only load your own trusted model files: joblib deserialization executes code.
    return joblib.load(paths[0]), joblib.load(paths[1])
