"""Display counts of exact duplicate texts after the normalization used by training."""
from pathlib import Path
import pandas as pd
from repair_dataset_duplicates import CSV, fingerprint, find_duplicates

def main():
    if not CSV.exists():
        raise FileNotFoundError(CSV)
    df = pd.read_csv(CSV, keep_default_na=False)
    duplicate_rows = find_duplicates(df)
    print(f"[DATA] Total rows: {len(df)}")
    print(f"[CHECK] Duplicated rows after whitespace normalization: {len(duplicate_rows)}")
    print("[CHECK] Duplicate writing types:", df.loc[duplicate_rows, "writing_type"].value_counts().to_dict())
    print("[CHECK] Duplicates from sources:", df.loc[duplicate_rows, "source_dataset"].value_counts().to_dict())
    if duplicate_rows:
        print("[NEXT] Run python -u repair_dataset_duplicates.py")
    else:
        print("[NEXT] No duplicates detected. Run python -u train_models.py")

if __name__ == "__main__":
    main()
