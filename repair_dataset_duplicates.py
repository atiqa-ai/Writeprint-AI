"""Repair duplicate text in an already-built WritePrint AI 5,000-row CSV.

Run from project root:
    python -u repair_dataset_duplicates.py

Retains 2,500 Human + 2,500 AI, 50 Reuters authors with 50 samples each.
Human duplicates are replaced by unused same-author C50test documents;
AI duplicates are replaced by unique later Hugging Face examples.
A backup is made before any changes. Training is NOT performed here.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import zipfile

import pandas as pd
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
CSV = BASE / "output" / "writeprint_combined_5000.csv"
REUTERS_CACHE = BASE / "data_sources" / "reuters_c50.zip"
AI_REPO = "isarth/chatgpt-news-articles"
SEED = 42


def normalize_text(value: str) -> str:
    """Must match train_models.py preprocessing for exact duplicate checks."""
    return re.sub(r"\s+", " ", value.replace("\ufeff", " ")).strip()


def fingerprint(value: str) -> str:
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()


def find_duplicates(df: pd.DataFrame) -> list[int]:
    """Keep human rows first to retain Reuters author distribution; replace later copies."""
    keys = df["text"].astype(str).map(fingerprint)
    ordered = sorted(range(len(df)), key=lambda i: (df.at[i, "writing_type"] != "Human", i))
    seen = set()
    duplicates = []
    for i in ordered:
        if keys.iat[i] in seen:
            duplicates.append(i)
        else:
            seen.add(keys.iat[i])
    return duplicates


def _collect_c50_test(archive: zipfile.ZipFile, pool: dict[str, list[dict]], depth: int = 0) -> None:
    for member in archive.infolist():
        if member.is_dir():
            continue
        name = PurePosixPath(member.filename)
        parts = list(name.parts)
        if "C50test" in parts and name.suffix.lower() == ".txt":
            idx = parts.index("C50test")
            if len(parts) != idx + 3:
                continue
            author = parts[idx + 1]
            article = archive.read(member).decode("utf-8", errors="replace").strip()
            if article and len(normalize_text(article).split()) >= 20:
                pool[author].append({
                    "text": article,
                    "writing_type": "Human",
                    "author_name": author,
                    "source_dataset": "Reuters_C50_UCI_C50test_replacement",
                    "source_id": f"C50test/{author}/{name.stem}",
                    "generation_model": "",
                })
        elif depth == 0 and name.suffix.lower() == ".zip":
            with zipfile.ZipFile(io.BytesIO(archive.read(member))) as inner:
                _collect_c50_test(inner, pool, depth=1)


def reuters_replacements() -> dict[str, list[dict]]:
    if not REUTERS_CACHE.exists():
        raise FileNotFoundError(
            f"Reuters ZIP cache not found at {REUTERS_CACHE}. "
            "The builder should have created it; do not delete the cache."
        )
    if not zipfile.is_zipfile(REUTERS_CACHE):
        raise ValueError(f"Invalid cached Reuters ZIP: {REUTERS_CACHE}")
    pool = defaultdict(list)
    with zipfile.ZipFile(REUTERS_CACHE) as archive:
        _collect_c50_test(archive, pool)
    for author in pool:
        pool[author].sort(key=lambda r: r["source_id"])
    return pool


def repair_dataframe(df: pd.DataFrame, human_pool=None, ai_stream=None):
    """Return repaired copy and counts. Dependency injection makes offline tests possible."""
    result = df.copy(deep=True).reset_index(drop=True)
    if len(result) != 5000 or result["writing_type"].value_counts().to_dict() != {"AI": 2500, "Human": 2500}:
        raise ValueError("Expected existing 5,000-row file with 2,500 AI and 2,500 Human records")
    cols = {"text", "writing_type", "author_name", "split", "source_id", "source_dataset", "generation_model"}
    if not cols.issubset(result.columns):
        raise ValueError(f"Missing CSV columns: {sorted(cols - set(result.columns))}")
    human = result[result.writing_type == "Human"]
    if len(human.author_name.unique()) != 50 or not human.author_name.value_counts().eq(50).all():
        raise ValueError("Expected 50 named authors with exactly 50 human articles each")

    duplicates = find_duplicates(result)
    if not duplicates:
        return result, {"total": 0, "human": 0, "ai": 0}

    to_replace = set(duplicates)
    used = {fingerprint(t) for i, t in enumerate(result["text"]) if i not in to_replace}
    human_idxs = [i for i in duplicates if result.at[i, "writing_type"] == "Human"]
    ai_idxs = [i for i in duplicates if result.at[i, "writing_type"] == "AI"]

    print(f"[CHECK] {len(duplicates)} duplicate records ({len(human_idxs)} human, {len(ai_idxs)} AI)", flush=True)
    if human_idxs:
        if human_pool is None:
            human_pool = reuters_replacements()
        for idx in human_idxs:
            author = result.at[idx, "author_name"]
            match = next((row for row in human_pool.get(author, []) if fingerprint(row["text"]) not in used), None)
            if match is None:
                raise RuntimeError(
                    f"No nonduplicate Reuters C50test replacement available for author {author!r}. "
                    "Original CSV will remain unchanged."
                )
            result.loc[idx, list(match)] = pd.Series(match)
            used.add(fingerprint(match["text"]))
            print(f"[REPAIR] Replaced Reuters duplicate for {author}", flush=True)

    if ai_idxs:
        if ai_stream is None:
            from datasets import load_dataset
            print("[DOWNLOAD] Looking for replacement AI articles (streaming)...", flush=True)
            ai_stream = load_dataset(AI_REPO, split="train", streaming=True)
        ai_replacements = []
        for record in ai_stream:
            text = (record.get("chatgpt") or "").strip()
            if len(normalize_text(text).split()) < 80:
                continue
            key = fingerprint(text)
            if key in used:
                continue
            source_id = str(record.get("id") or "").strip() or key[:16]
            ai_replacements.append({
                "text": text, "writing_type": "AI", "author_name": "",
                "source_dataset": "ChatGPT_News_Articles_HF", "source_id": source_id,
                "generation_model": "gpt-3.5-turbo",
            })
            used.add(key)
            if len(ai_replacements) >= len(ai_idxs):
                break
        if len(ai_replacements) < len(ai_idxs):
            raise RuntimeError(
                f"Only {len(ai_replacements)}/{len(ai_idxs)} new AI articles found. "
                "Original CSV will remain unchanged."
            )
        for idx, record in zip(ai_idxs, ai_replacements):
            result.loc[idx, list(record)] = pd.Series(record)
            print(f"[REPAIR] Replaced AI duplicate at row {idx + 1}", flush=True)

    if result.text.map(fingerprint).duplicated().any():
        raise RuntimeError("Duplicate texts still remain after repair — original CSV unchanged")

    groups = result.apply(
        lambda row: "AI" if row["writing_type"] == "AI" else "Human::" + row["author_name"],
        axis=1,
    )
    train_idx, remainder_idx = train_test_split(
        result.index, test_size=0.20, random_state=SEED, stratify=groups
    )
    val_idx, test_idx = train_test_split(
        remainder_idx, test_size=0.50, random_state=SEED, stratify=groups.loc[remainder_idx]
    )
    result["split"] = ""
    result.loc[train_idx, "split"] = "train"
    result.loc[val_idx, "split"] = "validation"
    result.loc[test_idx, "split"] = "test"
    if result.split.value_counts().to_dict() != {"train": 4000, "validation": 500, "test": 500}:
        raise RuntimeError("Unexpected split sizes")
    for subset, n in [("train", 40), ("validation", 5), ("test", 5)]:
        counts = result[(result.writing_type == "Human") & (result.split == subset)].author_name.value_counts()
        if len(counts) != 50 or not counts.eq(n).all():
            raise RuntimeError(f"Author distribution failed in {subset}")
    return result, {"total": len(duplicates), "human": len(human_idxs), "ai": len(ai_idxs)}


def main() -> None:
    if not CSV.exists():
        raise FileNotFoundError(f"Missing dataset: {CSV}. Run the dataset builder first")
    df = pd.read_csv(CSV, keep_default_na=False)
    repaired, counts = repair_dataframe(df)
    if not counts["total"]:
        print("[SUCCESS] No normalized-text duplicates found. Dataset is ready for training.", flush=True)
        return
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = CSV.with_name(f"writeprint_combined_5000.before_repair_{timestamp}.csv")
    shutil.copy2(CSV, backup)
    temp = CSV.with_name("writeprint_combined_5000.repaired.tmp")
    try:
        repaired.to_csv(temp, index=False, encoding="utf-8")
        temp.replace(CSV)
    finally:
        temp.unlink(missing_ok=True)
    print(f"[BACKUP] Original dataset saved: {backup}", flush=True)
    print(f"[SUCCESS] Repaired {counts['total']} duplicates. Validated dataset: {CSV}", flush=True)
    print("[NEXT] Run: python -u train_models.py", flush=True)
    print("[CAUTION] Source differences still limit general-purpose AI detection claims.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
