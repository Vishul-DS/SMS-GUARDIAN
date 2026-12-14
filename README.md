<div align="center">

#  SMS-GUARDIAN

**Spam detection for text messages, built end to end with classic NLP and machine learning**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20SMS%20Spam%20Collection-blue)
![License](https://img.shields.io/badge/License-MIT-green)

[Results](#results) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Full documentation](14_GitHub_Documentation/PROJECT_DOCUMENTATION.md)

</div>

![SMS-GUARDIAN web app](14_GitHub_Documentation/assets/app_screenshot.png)

## Overview

SMS-GUARDIAN reads a text message and decides whether it is **spam** or **ham** (a normal message).

The project follows the full machine learning workflow, one numbered folder per step: data collection, exploration, text cleaning, feature extraction (Bag of Words, TF-IDF, Word2Vec), a comparison of **14 model and feature combinations**, hyperparameter tuning with cross-validation, error analysis, and a **Streamlit web app**.

Only 12.6% of the messages are spam. A model that always answers "ham" would already score 87.4% accuracy, so this project judges models by **precision, recall and F1**, not accuracy alone.

## Results

The best model is **TF-IDF + LinearSVC**. It was tested on 1,034 messages that were never used for training or tuning.

| Accuracy | Precision | Recall | F1 score | Mistakes |
|:---:|:---:|:---:|:---:|:---:|
| **98.36%** | **95.24%** | **91.60%** | **0.9339** | **17 of 1,034** |

In plain words: 120 of the 131 spam messages were caught, and 6 normal messages were wrongly flagged.

Top 5 models after tuning (all scores on the same test set):

| Model | Precision | Recall | F1 | Errors |
|---|---:|---:|---:|---:|
| TF-IDF + LinearSVC | 95.24% | 91.60% | 0.9339 | 17 |
| TF-IDF + Naive Bayes | 98.29% | 87.79% | 0.9274 | 18 |
| Skip-gram + Random Forest | 95.87% | 88.55% | 0.9206 | 20 |
| TF-IDF + Random Forest | 94.35% | 89.31% | 0.9176 | 21 |
| BoW + Logistic Regression | 95.08% | 88.55% | 0.9170 | 21 |

The test set holds only 131 spam messages, and the top two models differ by a single mistake, so they are effectively tied. The full 14-model tables, cross-validation scores and error analysis are in [RESULTS_SUMMARY.md](14_GitHub_Documentation/RESULTS_SUMMARY.md).

![F1 score comparison of 14 models](14_GitHub_Documentation/assets/f1_comparison.png)

### What the experiments showed

- **A simple linear model on TF-IDF came first.** TF-IDF + LinearSVC (F1 0.934) beat every other combination. Averaged Word2Vec vectors with a Random Forest came close (F1 0.925, third place), but Word2Vec with Logistic Regression was the weakest family (CBOW + Logistic Regression: F1 0.778 and 59 false alarms).
- **Spam has a recognisable style.** Spam messages are longer (138 vs 71 characters on average), 94% of them contain digits (16% of ham), 33% contain a currency symbol (under 1% of ham) and 47% contain an exclamation mark (12% of ham).
- **The best metric depends on the cost of a mistake.** The untuned Bag of Words + Random Forest never blocked a real message (0 false positives) but missed 17 spam messages. TF-IDF + LinearSVC makes the same 17 mistakes in total, split into 6 false alarms and 11 missed spam messages.
- **Tuning helped some models and hurt others.** Total errors across the 14 models fell from 416 to 402. CBOW + Logistic Regression went from 69 errors to 52, while Bag of Words + Random Forest went from 17 to 26. The settings that win cross-validation on the training data do not always win on the test set. The best model stayed at 17, because its default setting (`C = 1`) was already the best one.
- **Data checks changed the score.** Removing 403 duplicate messages and fixing an e-mail pattern that matched ordinary words lowered the best F1 from 0.952 to 0.934. The earlier number was too optimistic. See [lessons learned](14_GitHub_Documentation/PROJECT_DOCUMENTATION.md#12-lessons-learned).
- **The hard cases look like normal texts.** The spam messages that slip through are often chatty adult-line adverts, jokes, "news" updates or messages that only a premium-rate number gives away. See the [error analysis](14_GitHub_Documentation/RESULTS_SUMMARY.md#error-analysis).

## How it works

```mermaid
flowchart LR
    A["Raw SMS<br/>5,572 messages"] --> B["Remove duplicates<br/>5,169 unique"]
    B --> C["Clean the text<br/>regex rules"]
    C --> D["80/20 stratified split"]
    D --> E["Features<br/>BoW, TF-IDF, Word2Vec"]
    E --> F["14 models<br/>NB, LR, DT, RF, SVM"]
    F --> G["Evaluate<br/>precision, recall, F1, ROC, PR"]
    G --> H["Tune<br/>3-fold cross-validation"]
    H --> I["Error analysis"]
    H --> J["Streamlit app"]
```

Design choices that matter:

- **Duplicates removed before splitting.** The same message in both the training and the test part would inflate the scores.
- **No data leakage.** The data is split first. In the modelling notebooks (09 and 11) every vectorizer and every Word2Vec model is fitted on the training part only. Notebooks 05 to 08 fit on all messages, but only to explore the data.
- **One cleaning code for training and for the app.** `13_Deployment/modules/text_cleaning.py` repeats the cleaning steps of notebook 03. Notebook 13 checks that it reproduces the cleaned text of all 5,169 messages exactly (0 differences), so the app feeds the model the same kind of text it was trained on.
- **Imbalance handled.** Stratified splits keep the 12.6% spam share in both parts, and models use `class_weight="balanced"` where the algorithm supports it.
- **Negation words are kept.** Words such as "not" and "never" are removed from the stop-word list, because they change the meaning of a message.
- **Tuning with pipelines.** Each vectorizer and classifier is wrapped in one scikit-learn `Pipeline`, so cross-validation refits both on every fold.
- **Several metrics.** Accuracy, precision, recall, F1, ROC-AUC, precision-recall curves, confusion matrices and a list of every mistake.

## Project structure

```text
SMS-GUARDIAN/
├── 01_Data_Collection/        load and inspect the raw dataset
├── 02_EDA/                    exploratory analysis and plotting helpers
├── 03_Text_Preprocessing/     remove duplicates, cleaning rules (regex)
├── 04_Text_Normalization/     tokens, stop-words, stemming, lemmatisation
├── 05_NLP_Exploration/        word, bigram and trigram frequency, TF-IDF terms
├── 06_Bag_of_Words/           binary, frequency and n-gram Bag of Words
├── 07_TFIDF/                  TF-IDF configurations
├── 08_Word_Embeddings/        Word2Vec: CBOW and Skip-gram
├── 09_Machine_Learning/       14 baseline models
├── 10_Model_Evaluation/       metrics, ROC, precision-recall, confusion matrices
├── 11_Hyperparameter_Tuning/  GridSearchCV and RandomizedSearchCV
├── 12_Error_Analysis/         what the models get wrong, and why
├── 13_Deployment/             Streamlit app, saved pipeline, shared text cleaning
├── 14_GitHub_Documentation/   documentation and README images
├── datasets/                  raw and processed data
├── requirements.txt           packages for all notebooks
└── README.md
```

Each numbered folder contains its notebook, small `.py` helper modules and an `outputs/` folder. A step-by-step description of every folder is in the [project documentation](14_GitHub_Documentation/PROJECT_DOCUMENTATION.md#3-the-pipeline-step-by-step).

## Quick start

**Try the web app only**

```bash
git clone https://github.com/Vishul-DS/SMS-GUARDIAN.git
cd SMS-GUARDIAN
python -m venv .venv

# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate

pip install -r 13_Deployment/requirements.txt
cd 13_Deployment
streamlit run app.py
```

The app opens in your browser. It has three pages: **SMS Analyzer** (type or paste a message, or pick an example), **Prediction History** (messages checked in the current session) and **About Project**.

**Re-run the whole project**

Install `requirements.txt` from the main folder and run the notebooks in order, 01 to 13. The exact steps, the NLTK downloads and the expected outputs are in [HOW_TO_RUN.md](14_GitHub_Documentation/HOW_TO_RUN.md).

> Trained model files (`.pkl`, `.model`) are not stored in this repository, except the small deployment pipeline (about 130 KB). Notebooks 06 to 11 recreate them. Only load pickle files that you created or trust, because a pickle file can run code when it is opened.

## Limitations and next steps

- **Old, narrow data.** The corpus is English SMS from mostly UK and Singapore sources (you can see "lor" and UK premium-rate numbers in it). Modern phishing links, other languages and emoji are not represented.
- **One hold-out test set.** With 131 spam messages, a difference of one or two messages moves F1 noticeably. Repeated cross-validation would give a steadier ranking.
- **Small corpus for embeddings.** Word2Vec was trained on the 4,135 training messages only. Its tokens come from splitting on spaces, so "free!" and "free" count as different words.
- **Near-duplicates remain.** 23 messages are identical to another message after cleaning (they differ only in capital letters or punctuation). They were kept.
- **Fixed decision threshold.** The classifier uses its default cut-off. In a real filter you would choose it by the cost of blocking a real message versus delivering spam.

Ideas for next steps: tokenise properly before Word2Vec, character n-grams for obfuscated words such as "fr33", threshold tuning, a small transformer model as an extra comparison, and automated tests plus a CI check.

## Skills demonstrated

Text cleaning with regular expressions · Bag of Words, TF-IDF and Word2Vec · scikit-learn pipelines · class imbalance · data-quality checks (duplicates, data leakage, training-serving consistency) · cross-validated hyperparameter tuning · precision, recall, F1, ROC-AUC · error analysis · Streamlit deployment · reproducible project structure

## Dataset and citation

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), UCI Machine Learning Repository, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset page lists 5,574 messages; the file used here loads as 5,572 rows (4,825 ham and 747 spam), of which 5,169 are unique (4,516 ham and 653 spam).

> Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84

Introductory paper: Almeida, T.A., Gómez Hidalgo, J.M., Yamakami, A. (2011). *Contributions to the study of SMS spam filtering: new collection and results.* ACM Symposium on Document Engineering.

## License

The code is released under the [MIT License](LICENSE). The dataset keeps its own CC BY 4.0 license.

## Author

**VISHUL KAUSHIK** · [LinkedIn](https://www.linkedin.com/in/vishul-kaushik-523a70425/) · [GitHub](https://github.com/Vishul-DS)
