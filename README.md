# WritePrint AI

**AI Writing Style & Author Identifier Using Machine Learning**

WritePrint AI is a local NLP application that examines a piece of English writing in two ways: it classifies the text as **AI-like or human-like**, and it ranks the **50 known Reuters authors** whose writing patterns most closely match the input. A Streamlit interface brings both model outputs together with writing statistics, decision-score graphs, and a downloadable analysis report.

The project began with a practical question: can a traditional machine learning pipeline provide useful text-origin and writing-style analysis without relying on an external language-model API? We built and tested two classifiers, connected the trained models to an interactive application, and kept the inference workflow local.

## What the application does

- **AI / human classification:** predicts whether the submitted text is more consistent with the AI or human class learned during training.
- **Known-author matching:** ranks all 50 authors represented in the Reuters C50 training data and highlights the top three matches.
- **Decision-score visualization:** plots positive and negative Linear SVM margins for the known authors. These scores are not probabilities or writing-quality ratings.
- **Writing statistics:** reports word and sentence counts, character count, average word and sentence lengths, vocabulary diversity, estimated reading time, and frequent terms.
- **One input at a time:** choose either a text field or a document upload. Supported files are `.txt`, `.md`, `.pdf` (extractable text), and `.docx`.
- **Exportable results:** downloads an analysis report as JSON without including the original submitted text.

The interface supports documents up to **5 MB**. Scanned PDFs without extractable text require OCR, which is not included in the current application.

## Project at a glance

| Item | Implementation |
| --- | --- |
| Project area | Natural language processing / supervised machine learning |
| Combined dataset | 5,000 English news texts |
| Human samples | 2,500 Reuters C50 articles |
| AI samples | 2,500 generated news articles |
| Known author classes | 50 |
| Feature extraction | Word and character TF-IDF |
| Algorithms compared | Logistic Regression, Linear SVM (`LinearSVC`) |
| Final models | Linear SVM for both tasks |
| User interface | Streamlit and Plotly |
| Inference | Local Python and saved Joblib pipelines |

## Dataset and preparation

Two public text collections were used:

1. **[Reuter_50_50 (C50), UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/217/reuter+50+50)** — human-authored news articles with labels for 50 Reuters writers.
2. **[ChatGPT News Articles, Hugging Face](https://huggingface.co/datasets/isarth/chatgpt-news-articles)** — AI-generated news articles used for the binary writing-origin task.

The combined CSV stores the text, writing-type label, author label where available, source identifier, generation-model field, and assigned data split. The preparation workflow also records dataset provenance.

During validation, **nine duplicate human texts** were detected after whitespace normalization. They were replaced with unused Reuters C50 articles associated with the same authors. The final dataset contains **2,500 human and 2,500 AI records**, with **50 human samples per author**.

| Partition | All texts | Human | AI |
| --- | ---: | ---: | ---: |
| Training | 4,000 | 2,000 | 2,000 |
| Validation | 500 | 250 | 250 |
| Test | 500 | 250 | 250 |

The author classifier uses only the human-written portion. Because some replacement articles came from the official C50 test collection, our evaluation uses the **project's own stratified split**, not the untouched official C50 benchmark split.

**Data availability:** The public repository can include the dataset-building scripts and evaluation reports without distributing the full combined text CSV. Refer to the original providers for their data and licensing terms. If the combined CSV is published, preserve required dataset attribution and notices.

## Machine learning approach

The training pipeline has five stages:

1. **Load and validate:** check class counts, author distribution, assigned splits, missing values, and duplicate text.
2. **Represent the text:** turn words, short phrases, and character patterns into TF-IDF features. The implementation uses word n-grams (1–2) and character n-grams (3–5).
3. **Train candidates:** fit Logistic Regression and Linear SVM separately for the AI/human and author-identification tasks.
4. **Select and evaluate:** compare validation macro F1, refit the selected classifier on training plus validation data, and evaluate it on the held-out project test set.
5. **Save and serve:** store each fitted TF-IDF + classifier pipeline with Joblib, then load it in the Streamlit application for inference.

Linear SVM was selected for both tasks. For AI/human detection, both candidate algorithms recorded the same validation macro F1; for author identification, Linear SVM scored higher.

### Recorded model results

The following numbers come from the successful local training run on **14 November 2026**. They have not been remeasured on an independent cross-domain benchmark.

| Metric | AI / Human detector | Author identifier |
| --- | ---: | ---: |
| Selected algorithm | Linear SVM | Linear SVM |
| Validation macro F1 | 0.9980 | 0.8833 |
| Final fit samples | 4,500 | 2,250 human texts |
| Held-out test samples | 500 | 250 human texts |
| **Test accuracy** | **99.8%** | **88.4%** |
| Macro precision | 0.998008 | 0.901976 |
| Macro recall | 0.998000 | 0.884000 |
| Macro F1 | 0.998000 | 0.882328 |

These accuracy values correspond to **499/500** correct writing-type predictions and **221/250** correct known-author predictions in the recorded test partitions.

We also tested the application with a human-labeled Reuters example and a ChatGPT-generated example. The detector returned the expected **Human** and **AI** labels, respectively. Both runs produced author rankings, signed margins, writing statistics, and JSON results. These two cases demonstrate the working application flow; they are not a separate accuracy study.

## System architecture

```text
Input: pasted English text or uploaded document
                    |
          Text extraction / validation
                    |
             Normalized text
                    |
          +---------+---------+
          |                   |
   AI/Human pipeline     Author pipeline
   TF-IDF + LinearSVM    TF-IDF + LinearSVM
          |                   |
    Writing-type label   50 author margins
          |                   |
          +---------+---------+
                    |
           Writing statistics
                    |
       Streamlit results dashboard
       Charts + downloadable JSON
```

Both saved pipelines contain their own fitted feature extraction and classifier stages, so the same transformation is used during training and prediction. **No hosted inference API is required** for normal use.

## Technology stack

| Area | Tools |
| --- | --- |
| Language | Python |
| Model training and evaluation | scikit-learn |
| Text features | `TfidfVectorizer`, word and character n-grams |
| Data preparation | Pandas, NumPy |
| Model persistence | Joblib |
| Frontend | Streamlit |
| Graphs | Plotly |
| Document reading | pypdf, python-docx |
| Dataset access | UCI Machine Learning Repository, Hugging Face Datasets |
| Development | VS Code, PowerShell |

## Repository structure

```text
writeprint-ai/
├── app.py                         # Streamlit dashboard
├── writeprint_analysis.py         # Inference and writing statistics
├── predict.py                     # Command-line prediction interface
├── train_models.py                # Training and model evaluation
├── run_all.py                     # Dataset-builder/training workflow
├── scripts/
│   └── build_combined_dataset.py
├── models/
│   ├── ai_detector.joblib
│   └── author_identifier.joblib
├── output/
│   └── reports/
│       ├── training_results.json
│       ├── ai_detector_confusion_matrix.csv
│       └── author_identifier_confusion_matrix.csv
├── tests/                          # Available project tests
├── .streamlit/
│   └── config.toml
├── requirements.txt
├── frontend_requirements.txt
├── requirements-portable.txt       # Include if exported from training environment
└── README.md
```

The full training dataset (`output/writeprint_combined_5000.csv`) and downloaded source archives can be kept outside the public repository. The **trained models are required** to run inference without retraining. Remove entries for any optional files that are not present in your final repository.

## Run the application on Windows

**Prerequisites:** Python **3.11 (64-bit)** and the two trusted trained model files in `models/`.

Open the repository folder in a VS Code **PowerShell** terminal, then run:

```powershell
py -3.11 -m venv .venv

if (Test-Path "./requirements-portable.txt") {
    .\.venv\Scripts\python.exe -m pip install -r requirements-portable.txt
} else {
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m pip install -r frontend_requirements.txt
}

.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501` if the browser does not open automatically.

The app uses serialized scikit-learn pipelines. **Use dependency versions compatible with the environment where the models were trained.** The `requirements-portable.txt` file, when provided, should record those versions. Load only model files from sources you trust.

For later runs, from the project directory:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Basic checks

```powershell
# Check that both saved models load
.\.venv\Scripts\python.exe -c "import joblib; joblib.load('models/ai_detector.joblib'); joblib.load('models/author_identifier.joblib'); print('Both models loaded')"

# Run the tests included in this repository
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

A successful model load confirms that the files can be deserialized; it does not by itself establish prediction accuracy on new text.

## Reproduce the training results

The normal application does **not** retrain models. To work on model training, obtain the original source datasets and prepare the combined CSV using `scripts/build_combined_dataset.py`. Inspect the results with `diagnose_duplicates.py` if available and resolve duplicates before training. Then run:

```powershell
.\.venv\Scripts\python.exe -u train_models.py
```

The training command writes the fitted pipelines to `models/` and evaluation artifacts to `output/reports/`. Keep a backup of the released models before retraining, and use the recorded dataset split if comparing results. Re-running the dataset builder may create a different prepared dataset, so the published metrics should be treated as results of the documented run rather than an automatically guaranteed reproduction.

## Scope and limitations

WritePrint AI is a **research and learning prototype**, not an authorship-verification service.

- The detector was evaluated on a combined news dataset drawn from **different human and AI sources**. Source, topic, and period differences may contribute to its unusually high in-dataset accuracy. Reliability on essays, academic papers, informal writing, or newer AI models has not been established.
- Author matching is **closed-set**: it ranks the 50 Reuters authors learned during training. It cannot reliably establish the identity of a writer outside that set.
- Linear SVM decision margins are **not probabilities**. A negative margin is not a measure of writing quality.
- A model label alone cannot prove whether a text was written or edited using AI.

A useful next step would be evaluation on source-matched human/AI writing from multiple genres, followed by testing model drift and unknown-author cases. Containerization, automated testing, and deployment monitoring are also possible future DevOps extensions; they are **not part of the currently documented implementation**.



The reported model results and functional test observations are taken from the project's training logs and exported application results dated **14 November 2026**.
