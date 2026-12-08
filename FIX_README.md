# WritePrint AI — Corrected dataset builder

This version corrects the download/visibility problem observed in a Windows traceback ending with `KeyboardInterrupt` during `response.read()`.

## Run in PowerShell from the project folder

```powershell
python -m pip install -r requirements.txt
python -u scripts/build_combined_dataset.py
python -u train_models.py
```

Or run `python -u run_all.py` to build the CSV (if missing) and train both models.

## If Reuters download stalls

1. Open https://archive.ics.uci.edu/dataset/217/reuter+50+50 and click **Download**.
2. Create `data_sources` next to `run_all.py`.
3. Save the downloaded ZIP there as `reuters_c50.zip` (make sure Windows has not made it `reuters_c50.zip.zip`).
4. Rerun `python -u run_all.py`.

The builder will use the cached Reuters ZIP rather than download it again. It supports directly stored C50train files and an inner `C50.zip` in the downloaded archive.

The Hugging Face AI data still requires internet access. The console now prints the sample count every 100 records.

## Expected outputs

- `output/writeprint_combined_5000.csv` — created after downloading and validating the original data.
- `models/ai_detector.joblib` and `models/author_identifier.joblib` — created only after successful training.
- `output/reports/training_results.json` — measured evaluation metrics after successful training.

The code has been syntax-checked and tested offline using synthetic fixture data for the parsing and dataset-building steps. No live download or real-model training was completed in this environment.

## Scientific caveat

The two classes come from two different source datasets. A high held-out AI-detection score may reflect dataset-specific characteristics and does not establish that the system recognizes arbitrary AI-written documents. Evaluate on independent, source-matched examples before making broad claims.
