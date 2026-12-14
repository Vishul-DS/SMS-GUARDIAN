# How to run SMS-GUARDIAN

Two ways to use this repository:

- **A. Try the web app** (no notebooks needed).
- **B. Re-run the whole project** (all notebooks; this takes longer, because notebook 11 fits many models).

Back to the [main README](../README.md).

## What you need

- Python. The project was developed with Python 3.13.
- Git (to download the repository), or download the repository as a ZIP file from GitHub.
- A terminal: PowerShell or Command Prompt on Windows, Terminal on macOS or Linux.

## A. Try the web app

```bash
git clone https://github.com/Vishul-DS/SMS-GUARDIAN.git
cd SMS-GUARDIAN

python -m venv .venv
```

Activate the virtual environment (an isolated set of packages for this project):

```bash
# Windows (PowerShell):   .venv\Scripts\Activate.ps1
# Windows (cmd):          .venv\Scripts\activate.bat
# macOS / Linux:          source .venv/bin/activate
```

Install the app's packages and start it:

```bash
pip install -r 13_Deployment/requirements.txt
cd 13_Deployment
streamlit run app.py
```

Your browser opens the app (normally at `http://localhost:8501`). Type or paste a message, or pick an example, then press **Analyze Message**. Press `Ctrl + C` in the terminal to stop the app.

## B. Re-run the whole project

### 1. Install every package

From the main folder, with the virtual environment active:

```bash
pip install -r requirements.txt
```

### 2. Download the NLTK data

Notebooks 04 and 05 need word lists from NLTK. Run once:

```bash
python -m nltk.downloader stopwords wordnet omw-1.4
```

### 3. Check the raw data

The raw file must be at `datasets/raw/SMSSpamCollection` (a text file with one message per line: the label, a tab, then the message). If it is missing, download it from the [UCI dataset page](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), unzip it, and copy the file `SMSSpamCollection` into `datasets/raw/`.

### 4. Run the notebooks in order

Open each notebook in Jupyter Lab or VS Code and use **Restart kernel and run all**.

> **Important:** run each notebook from its own folder. The notebooks load files with relative paths such as `../datasets/processed/...`, which only work from there. In Jupyter Lab, open the notebook from the file browser. In VS Code this is the default.

The notebooks pass files to each other, so the order matters:

| Step | Notebook | Needs | Creates |
|---:|---|---|---|
| 1 | `01_Data_Collection` | `datasets/raw/SMSSpamCollection` | a first cleaned copy in `datasets/processed/` |
| 2 | `02_EDA` | output of step 1 | `sms_spam_eda.csv` |
| 3 | `03_Text_Preprocessing` | output of step 2 | `sms_spam_preprocessed.csv`, without duplicate messages (used by steps 4 to 11) |
| 4 | `04_Text_Normalization` | step 3 | `sms_spam_normalized.csv` |
| 5 | `05_NLP_Exploration` | step 3 | word, n-gram and TF-IDF tables |
| 6 | `06_Bag_of_Words` | step 3 | Bag of Words comparison and vectorizers |
| 7 | `07_TFIDF` | step 3 | TF-IDF comparison and vectorizer |
| 8 | `08_Word_Embeddings` | step 3 | Word2Vec models and embeddings |
| 9 | `09_Machine_Learning` | step 3 | 14 trained models, predictions, `model_comparison.csv` |
| 10 | `10_Model_Evaluation` | steps 3 and 9 | metrics tables, ROC and precision-recall results, confusion matrices |
| 11 | `11_Hyperparameter_Tuning` | steps 3 and 9 (Word2Vec models) | 14 tuned models and the tuning tables |
| 12 | `12_Error_Analysis` | steps 10 and 11 | error tables and charts |
| 13 | `13_Deployment` | steps 3, 9 and 11, and `13_Deployment/modules/text_cleaning.py` (part of the repository) | the saved pipeline, `prediction.py` and `app.py` |

Notebooks 04 to 08 are independent of each other once step 3 is done.

### 5. Check that it worked

These values should appear when everything ran correctly:

| Notebook | Where to look | Expected |
|---|---|---|
| 03 | the check after loading (`df.shape`) | `(5169, 8)` |
| 03 | the e-mail check | `Remaining email addresses : 0` and 7 messages with `EMAILTOKEN` |
| 09 | the train-test split cell | 4,135 training and 1,034 testing records |
| 10 | the results table | best model `TF-IDF SVM`, F1 close to 0.934 |
| 13 | the safety-check cell | `Messages that differ : 0` |

The Word2Vec rows are not seeded, so their scores can differ slightly from run to run.

### 6. Start the app

```bash
cd 13_Deployment
streamlit run app.py
```

## Troubleshooting

| Problem | Likely cause and fix |
|---|---|
| `FileNotFoundError` for a `../datasets/...` file | The notebook was started from the wrong folder, or an earlier notebook has not been run yet. Run the notebooks in order, from their own folders. |
| `ModuleNotFoundError` for a project module (for example a helper such as `normalization`) | The notebook was not started from its own folder. The helper `.py` files sit next to the notebooks. |
| `ModuleNotFoundError: No module named 'text_cleaning'` | `13_Deployment/modules/text_cleaning.py` is missing. It is part of the repository; restore it from there. |
| `LookupError: Resource stopwords not found` | Run `python -m nltk.downloader stopwords wordnet omw-1.4`. |
| `ModuleNotFoundError: No module named 'gensim'` or a failed gensim install | Install the packages from `requirements.txt` into a fresh virtual environment. Gensim needs a Python and NumPy version it supports. |
| A warning or error when loading a `.pkl` file | The file was saved with a different scikit-learn version. Install the version in `requirements.txt`, or recreate the file by re-running notebooks 09 and 11. |
| The app stops with a file-not-found error for `spam_guardian_pipeline.pkl` | `13_Deployment/model/spam_guardian_pipeline.pkl` is missing. Re-run notebook 13, or restore the file from the repository. |
| Results differ slightly in the Word2Vec rows | Word2Vec training is not seeded, so small differences between runs are normal. |
| Notebook 13 reports `Messages that differ` above 0 | The cleaning rules in notebook 03 and in `text_cleaning.py` no longer match. Make them identical, then re-run notebook 13. |
