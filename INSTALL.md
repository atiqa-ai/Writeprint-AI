# WritePrint AI — Professional Frontend Upgrade

This is a **frontend-only patch** for the existing `WritePrint_AI_Training_Package`. It does not include or overwrite your trained models, dataset, training scripts, or evaluation reports.

## Includes

- `app.py` — professional Streamlit dashboard with exactly one active input method at a time.
- `writeprint_analysis.py` — local inference for both saved models and writing statistics.
- `.streamlit/config.toml` — dark application theme and upload limit.
- `frontend_requirements.txt` — additional frontend dependencies.
- `tests/test_analysis.py` — synthetic unit tests (not model accuracy benchmarks).
- `install_frontend.ps1` — optional PowerShell installer that makes a timestamped backup of your current `app.py`.

## Recommended installation on Windows

1. Download and extract `WritePrint_AI_Professional_Frontend.zip` anywhere.
2. Open your **existing** `WritePrint_AI_Training_Package` in VS Code.
3. Keep the old `models/`, `output/`, `train_models.py`, and `predict.py` exactly as they are.
4. From your existing project's terminal, run the following (change the extracted folder path if needed):

```powershell
& "$env:USERPROFILE\Downloads\WritePrint_AI_Professional_Frontend\install_frontend.ps1" -ProjectPath (Get-Location).Path
```

**Alternatively, manual copy:** Back up `app.py`, then copy `app.py`, `writeprint_analysis.py`, and `.streamlit/config.toml` from this upgrade to the matching paths in your existing project.

## Install dependencies and launch

From the existing project root:

```powershell
python -m pip install "plotly>=5.20,<7" "pypdf>=5,<7" "python-docx>=1.1,<2"
python -m streamlit run app.py
```

`streamlit`, `pandas`, `numpy`, `scikit-learn`, and `joblib` are already dependencies of the original project. If not installed, use `python -m pip install -r requirements.txt` first.

**Do not run `run_all.py` or re-train models** for this frontend update.

## How to use

1. Choose **Paste text** or **Upload a file**. Only one input control appears.
2. Supply a text sample or a `.txt`, `.md`, `.docx` or text-based `.pdf` file.
3. Click **Analyze writing** once. Both models analyze the exact same text.
4. Review AI-like/Human-like classification; the three closest Reuters authors; raw signed SVM author margins (top 10/20/50); writing statistics; and the local model's saved test results, if available.
5. Export the JSON report if needed (the source text is excluded from exported reports).

## Interpretation

- The detector's outputs indicate **AI-like** or **Human-like** text under the trained classifier; they do not prove authorship.
- Both classifiers always run on the same input. For AI-labeled text, known-author rankings are **style resemblance references**, not a claim that the person authored the content.
- Green and coral author bars are **positive and negative SVM decision margins**. They are **not probabilities** or quality ratings, and negative scores do not imply poor writing.
- PDFs containing scanned images are not supported without OCR.
- AI detector training used two source-distinct news datasets. Its earlier high accuracy on those samples does **not** establish reliability on academic essays, personal writing, or unseen AI generators.

## Running unit tests

From the extracted upgrade folder:

```powershell
python -m unittest discover -s tests -v
```

These tests run on synthetic fixtures to validate the code's mechanics. They are not independent evaluations of the two real trained models.
