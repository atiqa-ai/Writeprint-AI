"""Build the WritePrint AI 5,000-document source-attributed demo dataset.

Uses 2,500 human Reuters C50train documents and 2,500 AI-generated texts
from isarth/chatgpt-news-articles. Run from the project root:

    python -u scripts/build_combined_dataset.py

Download Reuters ZIP once; reuses the cached copy on subsequent runs.
If online download fails, save the ZIP from the UCI site manually to:
    data_sources/reuters_c50.zip
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path, PurePosixPath
import time
import urllib.error
import urllib.request
import zipfile

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent.parent
OUTDIR = BASE / "output"
SOURCES = BASE / "data_sources"
REUTERS_CACHE = SOURCES / "reuters_c50.zip"
UCI_URL = "https://archive.ics.uci.edu/static/public/217/reuter+50+50.zip"
AI_REPO = "isarth/chatgpt-news-articles"
SEED = 42


def download_reuters() -> Path:
    SOURCES.mkdir(parents=True, exist_ok=True)
    if REUTERS_CACHE.exists():
        if zipfile.is_zipfile(REUTERS_CACHE):
            print(f"[CACHE] Using downloaded Reuters archive: {REUTERS_CACHE}", flush=True)
            return REUTERS_CACHE
        raise ValueError(f"Cached Reuters file is not a valid ZIP. Delete it: {REUTERS_CACHE}")

    print("[DOWNLOAD] Reuters archive not found locally.", flush=True)
    print(f"[DOWNLOAD] Source: {UCI_URL}", flush=True)
    for attempt in range(1, 4):
        part = REUTERS_CACHE.with_suffix(".zip.part")
        try:
            request = urllib.request.Request(UCI_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=30) as response, part.open("wb") as output:
                expected = int(response.headers.get("Content-Length", "0") or 0)
                received = 0
                last_reported_mb = -1
                while True:
                    chunk = response.read(256 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    received += len(chunk)
                    current_mb = received // (1024 * 1024)
                    if current_mb > last_reported_mb:
                        suffix = f" / {expected / (1024 * 1024):.1f} MiB" if expected else ""
                        print(f"[DOWNLOAD] {received / (1024 * 1024):.1f} MiB{suffix}", flush=True)
                        last_reported_mb = current_mb
            if not zipfile.is_zipfile(part):
                raise ValueError("Downloaded Reuters archive is not a valid ZIP")
            part.replace(REUTERS_CACHE)
            print("[DOWNLOAD] Reuters archive downloaded and cached.", flush=True)
            return REUTERS_CACHE
        except (OSError, urllib.error.URLError, ValueError, zipfile.BadZipFile) as exc:
            part.unlink(missing_ok=True)
            print(f"[WARNING] Reuters download attempt {attempt}/3 failed: {exc}", flush=True)
            if attempt == 3:
                raise RuntimeError(
                    "Reuters download failed. Open the UCI dataset page in your browser, "
                    "download its ZIP, and save it as data_sources/reuters_c50.zip "
                    "in the project folder. Then rerun the script."
                ) from exc
            time.sleep(2)
    raise RuntimeError("Reuters download unavailable")


def _read_c50_archive(archive: zipfile.ZipFile, rows: list[dict], *, depth: int = 0) -> None:
    """Support direct C50 .txt members and one nested C50.zip inside a UCI wrapper."""
    for member in archive.infolist():
        if member.is_dir():
            continue
        name = PurePosixPath(member.filename)
        parts = name.parts
        if "C50train" in parts and name.suffix.lower() == ".txt":
            idx = parts.index("C50train")
            if len(parts) != idx + 3:
                continue
            author = parts[idx + 1]
            text = archive.read(member).decode("utf-8", errors="replace").strip()
            if text:
                rows.append({
                    "text": text,
                    "writing_type": "Human",
                    "author_name": author,
                    "source_dataset": "Reuters_C50_UCI",
                    "source_id": name.stem,
                    "generation_model": "",
                })
        elif depth == 0 and name.suffix.lower() == ".zip":
            print(f"[EXTRACT] Found inner ZIP: {member.filename}", flush=True)
            with zipfile.ZipFile(io.BytesIO(archive.read(member))) as nested:
                _read_c50_archive(nested, rows, depth=1)


def read_reuters_c50() -> list[dict]:
    zip_path = download_reuters()
    rows: list[dict] = []
    with zipfile.ZipFile(zip_path) as archive:
        _read_c50_archive(archive, rows)
    if len(rows) != 2500:
        raise ValueError(
            f"Expected 2,500 Reuters C50train documents, found {len(rows)}. "
            f"Please verify the archive at {zip_path}."
        )
    counts = pd.Series([r["author_name"] for r in rows]).value_counts()
    if len(counts) != 50 or not counts.eq(50).all():
        raise ValueError("C50 author count validation failed")
    print("[DATA] Reuters: 2,500 documents, 50 authors.", flush=True)
    return rows


def read_ai_news() -> list[dict]:
    print("[DOWNLOAD] Loading Hugging Face AI news samples (streaming)...", flush=True)
    dataset = load_dataset(AI_REPO, split="train", streaming=True)
    rows: list[dict] = []
    seen: set[str] = set()
    for record in dataset:
        text = (record.get("chatgpt") or "").strip()
        article_id = str(record.get("id") or "").strip()
        if len(text.split()) < 80:
            continue
        fingerprint = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        rows.append({
            "text": text,
            "writing_type": "AI",
            "author_name": "",
            "source_dataset": "ChatGPT_News_Articles_HF",
            "source_id": article_id or fingerprint[:16],
            "generation_model": "gpt-3.5-turbo",
        })
        if len(rows) % 100 == 0:
            print(f"[DOWNLOAD] AI documents collected: {len(rows)}/2500", flush=True)
        if len(rows) == 2500:
            break
    if len(rows) != 2500:
        raise ValueError(f"Expected 2,500 AI documents, found {len(rows)}")
    return rows


def main() -> None:
    out = OUTDIR / "writeprint_combined_5000.csv"
    if out.exists():
        print(f"[SKIP] Dataset exists at {out}. Delete it to rebuild.", flush=True)
        return
    human = read_reuters_c50()
    ai = read_ai_news()
    df = pd.DataFrame(human + ai)
    if len(df) != 5000 or df.writing_type.value_counts().to_dict() != {"Human": 2500, "AI": 2500}:
        raise ValueError("Expected exactly 2,500 human and 2,500 AI documents")
    groups = df.apply(
        lambda row: "AI" if row["writing_type"] == "AI" else "Human::" + row["author_name"],
        axis=1,
    )
    train_idx, remainder_idx = train_test_split(
        df.index, test_size=0.20, random_state=SEED, stratify=groups
    )
    val_idx, test_idx = train_test_split(
        remainder_idx, test_size=0.50, random_state=SEED, stratify=groups.loc[remainder_idx]
    )
    df["split"] = ""
    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "validation"
    df.loc[test_idx, "split"] = "test"
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    df.insert(0, "sample_id", [f"WP{i:05d}" for i in range(1, len(df) + 1)])
    OUTDIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"[SUCCESS] Dataset created: {out}", flush=True)
    print(f"[DATA] Writing types: {df.writing_type.value_counts().to_dict()}", flush=True)
    print(f"[DATA] Splits: {df.split.value_counts().to_dict()}", flush=True)
    print(f"[DATA] Human authors: {df[df.writing_type == 'Human'].author_name.nunique()}", flush=True)
    print("[CAUTION] Dataset-source bias limits general-purpose AI detection claims.", flush=True)


if __name__ == "__main__":
    main()
