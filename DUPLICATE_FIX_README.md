# WritePrint AI — Duplicate-text repair

Your dataset creation completed successfully (5,000 rows, 2,500 Human/2,500 AI, 50 named authors). The `train_models.py` process stopped because some texts become identical **after whitespace normalization**. This package adds a safe targeted repair; do not delete or rebuild the original CSV.

## Update an existing project (Windows PowerShell)

Copy `repair_dataset_duplicates.py` and `diagnose_duplicates.py` into the root folder containing `train_models.py`. Ensure `output/writeprint_combined_5000.csv` and `data_sources/reuters_c50.zip` are still there.

Run:

```powershell
python -u diagnose_duplicates.py
python -u repair_dataset_duplicates.py
python -u train_models.py
```

The repair script creates a timestamped backup, replaces duplicates, verifies 5,000 rows and balanced author labels, recreates 4,000/500/500 splits, and leaves the CSV unchanged if the repair fails. The revised `run_all.py` also runs repair automatically between building and training. You can run `python -u run_all.py` instead of separate commands.

## Where replacements come from

- Human duplicates: **unused Reuters C50test articles by the same named author**; original C50train is 50 documents per author and cannot supply more unique texts. Replacement provenance is recorded in `source_dataset` and `source_id`.
- AI duplicates: additional unique articles streamed from the same Hugging Face AI news collection. This needs internet only if an AI duplicate must be replaced.

No synthetic training text is added. No existing model accuracy is claimed. Reuters C50test articles are only used as replacement **source samples**, and the final train/validation/test partitions are regenerated after replacement. The original official C50train/C50test partition is not used for author-model evaluation in this 5,000-row demo.

## Caveats

The combined data is **source-confounded**: all human articles are from Reuters, and all AI articles are from a different Hugging Face source. Thus even a high test score does not establish ability to detect arbitrary AI-generated writing. Also, eliminating exact duplicates does not detect paraphrases, near duplicates, or shared news stories.

If repair reports that no replacement is available for a specific author, retain your original CSV and share the exact error. Do not remove rows or change required author counts just to make validation pass.
