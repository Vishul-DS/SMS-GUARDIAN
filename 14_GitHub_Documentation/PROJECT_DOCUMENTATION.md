# SMS-GUARDIAN: Project documentation

This document explains what each part of the project does, why it was done that way, and what came out of it. For a short introduction, read the [main README](../README.md). For all result tables, read [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md).

**Contents**

1. [Purpose and scope](#1-purpose-and-scope)
2. [Dataset](#2-dataset)
3. [The pipeline step by step](#3-the-pipeline-step-by-step)
4. [Experimental setup](#4-experimental-setup)
5. [Hyperparameter search spaces](#5-hyperparameter-search-spaces)
6. [Results in brief](#6-results-in-brief)
7. [Deployment](#7-deployment)
8. [Design decisions and why](#8-design-decisions-and-why)
9. [Reproducibility](#9-reproducibility)
10. [Limitations and future work](#10-limitations-and-future-work)
11. [Glossary](#11-glossary)
12. [Lessons learned](#12-lessons-learned)

---

## 1. Purpose and scope

**Goal:** classify an English SMS message as *spam* or *ham* (a normal message).

**Scope:** classic machine learning only (scikit-learn and gensim). The project shows the whole path from raw text to a working web app, and compares three ways of turning text into numbers (Bag of Words, TF-IDF, Word2Vec) with five kinds of classifier.

**Out of scope:** deep learning and transformer models, multi-language messages, and a production service (monitoring, retraining, an API).

## 2. Dataset

| Item | Value |
|---|---|
| Name | SMS Spam Collection |
| Source | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) |
| License | CC BY 4.0 |
| Rows in the file | 5,572 (the dataset page states 5,574): 4,825 ham and 747 spam |
| Unique messages used for modelling | 5,169 after removing 403 exact duplicates (notebook 03) |
| Ham (normal) | 4,516 (87.4%) |
| Spam | 653 (12.6%) |
| File format | One message per line: label, a tab, then the text |

### 2.1 Data quality findings

- **403 exact duplicate rows** were found in notebook 01 (for example the message "Sorry, I'll call later" appears 30 times). They are **removed at the start of notebook 03**, before any split, because the same message in both the training and the test part would inflate the scores. Notebooks 01 and 02 describe the raw file, so their printed counts still include the duplicates.
- **No message carries two different labels** (checked in notebook 02).
- **6 messages contain HTML-like tags**, and some contain HTML entities such as `&lt;#&gt;`. After cleaning these appear as the token "ltgt", which is one of the most frequent ham words (254 times).
- **2 messages become empty after cleaning.** They are filled with an empty string, so the row count stays at 5,169.
- **23 messages are identical to another message after cleaning** (they differ only in capital letters or punctuation). They are kept.
- **Only 7 messages contain a real e-mail address** (one ham and six spam). The first version of the e-mail pattern did not require an `@`, so it replaced ordinary text such as "ok..thanx" with `EMAILTOKEN`. See [lessons learned](#12-lessons-learned).

### 2.2 Data dictionary

The cleaned file `datasets/processed/sms_spam_preprocessed.csv` has 20 columns. Notebooks 02 and 03 add the columns in the order below.

| Column | Meaning |
|---|---|
| `label` | `ham` or `spam` (mapped to 0 and 1 for modelling) |
| `message` | The original text |
| `char_count`, `word_count` | Message length in characters and in words |
| `has_url`, `has_number`, `has_currency`, `has_exclamation` | True if the message contains a web address, a digit, a £ $ € ₹ symbol, or an exclamation mark |
| `lower_message` | Lower-cased text |
| `no_html` | After removing HTML-like tags |
| `no_url` | After replacing web addresses with `URLTOKEN` |
| `no_email` | After replacing e-mail addresses (text with an `@` and a domain) with `EMAILTOKEN` |
| `expanded_message` | After expanding common contractions ("don't" becomes "do not") |
| `normalised_punctuation` | After collapsing repeated `!`, `?` and `.` |
| `numbers_replaced` | Digits replaced by `NUMTOKEN` (kept for comparison; the final text keeps the digits) |
| `no_special_characters` | After removing characters other than letters, digits, £ $ € ₹, `! ? . ,` and spaces |
| `final_cleaned_message` | After tidying white space |
| `cleaned_message` | **The text used for modelling** |
| `original_length`, `cleaned_length` | Length before and after cleaning |

## 3. The pipeline step by step

Each numbered folder holds one notebook, optional `.py` helper modules (reusable functions and plotting code) and an `outputs/` folder.

### 01 Data Collection
- **What:** reads the raw tab-separated file with pandas, checks its shape, types, label counts and duplicates, and prints a data quality report.
- **Why:** you must know what the data looks like before you clean it.
- **Result:** 5,572 rows and 2 columns; 403 duplicate rows; a cleaned copy is saved in `datasets/processed/`.

### 02 EDA (exploratory data analysis)
- **What:** compares spam and ham by length, word count, most common words and bigrams, and by four simple signals (web address, digit, currency symbol, exclamation mark).
- **Why:** to learn which patterns separate the classes, and to see the class imbalance.
- **Result:** the table shows the signals on the 5,169 unique messages (computed from `sms_spam_preprocessed.csv`). Notebook 02 itself looks at the raw file including duplicates, so its printed values differ slightly (for example 94.8% of spam messages contain a digit there).

| Signal | Spam (653) | Ham (4,516) |
|---|---:|---:|
| Average length (characters) | 137.7 | 70.9 |
| Average length (words) | 23.7 | 14.2 |
| Contains a digit | 94.0% (614) | 15.8% (714) |
| Contains a currency symbol | 33.2% (217) | 0.4% (19) |
| Contains an exclamation mark | 47.3% (309) | 11.7% (530) |
| Contains a web address | 90 messages | 1 message |

  Spam lengths are also very regular (middle 50% between 132 and 157 characters), while ham lengths vary widely (middle 50% between 34 and 91).

### 03 Text Preprocessing
- **What:** first drops the exact duplicate messages (`drop_duplicates`), then applies a chain of regular-expression rules wrapped in one reusable function `preprocess_text`: lower-case, remove HTML-like tags, replace web addresses with `URLTOKEN`, replace e-mail addresses with `EMAILTOKEN`, expand 11 common contractions, collapse repeated punctuation, remove unusual characters, tidy white space.
- **Why:** replacing web addresses with one token lets the model learn "this message has a link" without learning each unique address. Lower-casing makes "FREE" and "free" the same word.
- **Result:** `sms_spam_preprocessed.csv` with 5,169 rows and a column for every step, so each rule can be inspected.

### 04 Text Normalization
- **What:** tokenisation (NLTK Treebank tokenizer), stop-word removal, Porter and Snowball stemming, and WordNet lemmatisation, compared side by side.
- **Why:** to understand what each technique does to short messages before deciding which to use.
- **Key choices:** the NLTK English stop-word list (198 words) is used, but the negation words *no*, *not*, *nor* and *never* are kept, because they flip meaning. *no*, *not* and *never* appear in 300, 517 and 40 messages.
- **Result:** stop-word removal cuts the average from 16.7 to 10.7 tokens per message; stemming and lemmatisation change words but not the count. The modelling notebooks use `cleaned_message` (stop-words kept, no stemming). One reason to be careful with stop-word lists: the NLTK list contains "won". In the notebook's sample output, "Congratulations! You have won a free prize." becomes "Congratulations ! You free prize .", so "have", "won" and "a" are dropped, although "won" is a typical spam word.

### 05 NLP Exploration
- **What:** corpus statistics, word, bigram and trigram frequencies, term frequency (TF), inverse document frequency (IDF), and the highest average TF-IDF terms for each class.
- **Why:** to see which words and phrases a model will rely on.
- **Result:** 79,936 words in total, 15.5 words per message on average, 7,791 unique alphabetic words. The most frequent spam words are *call* (304 times), *free* (190) and *txt* (131), followed by *stop*, *mobile*, *text*, *claim*, *reply* and *prize*. The most frequent ham words are everyday words such as *u* (910 times), *not*, *get*, *no* and *ok*. Frequent bigrams include "please call", "po box", "prize guaranteed" and "send stop".

### 06 Bag of Words
- **What:** `CountVectorizer` in several settings: frequency counts, binary presence, unigrams, bigrams, trigrams, a limited vocabulary (`max_features`), and rare/common word filters (`min_df`, `max_df`).
- **Why:** Bag of Words is the simplest way to turn text into numbers: one column per word, one row per message.
- **Result:**

| Setting | Number of features |
|---|---:|
| Unigrams (frequency or binary) | 8,964 |
| Bigrams | 41,619 |
| Trigrams | 54,181 |
| Unigrams + bigrams + trigrams | 104,764 |
| Limited to the top 1,000 words | 1,000 |
| Filtered (`min_df=2`, `max_df=0.90`, top 3,000) | 3,000 |

  The matrix is 99.85% zeros (67,833 non-zero values out of 46,334,916), so it is stored as a sparse matrix.

### 07 TF-IDF
- **What:** `TfidfVectorizer` in several settings: default, unigram, bigram, unigram + bigram, limited vocabulary, filtered and sublinear term frequency.
- **Why:** TF-IDF gives high weight to words that are frequent in one message but rare across all messages, and low weight to words that are everywhere.
- **Result:** 8,964 features by default, 41,619 for bigrams, 50,583 for unigrams plus bigrams, 3,781 after filtering.

### 08 Word Embeddings
- **What:** Word2Vec (gensim) with the two training styles, CBOW and Skip-gram (100 dimensions, window 5, words seen at least twice, 20 passes). Each message is represented by the average of its word vectors. A 2-D PCA plot shows the 50 most frequent words.
- **Why:** embeddings place words with similar use close together, which Bag of Words cannot do.
- **Result:** a vocabulary of 4,638 words. The nearest words to "free" are "tone", "nokia" and "free!" (CBOW) and "super", "100" and "free." (Skip-gram). The neighbours are only loosely related and include punctuation variants, which shows how little text the models saw and that the tokens are split on spaces only. This notebook trains on all messages, to explore only; notebook 09 retrains on the training messages.

### 09 Machine Learning
- **What:** a stratified 80/20 split, then 14 model and feature combinations (see [section 4](#4-experimental-setup)).
- **Why:** to find out which way of representing text and which classifier work best for this problem.
- **Result:** best baseline model TF-IDF + LinearSVC with F1 0.9339. Best Word2Vec model: Skip-gram + Random Forest, F1 0.9249. All predictions are saved for later analysis.

### 10 Model Evaluation
- **What:** reloads the saved models, recomputes predictions on the same test split, and reports accuracy, precision, recall, F1, the confusion counts, ROC-AUC (LinearSVC is scored with its decision function), average precision, every misclassified message, and 14 confusion-matrix images.
- **Why:** a single accuracy number hides how a model fails. Spam filters care about two different errors: blocking a real message and letting spam through.
- **Result:** see [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md#baseline-results-14-models).

### 11 Hyperparameter Tuning
- **What:** every vectorizer and classifier is wrapped in a scikit-learn `Pipeline`. Settings are searched on the training data only with 3-fold stratified cross-validation, scored by F1. `GridSearchCV` is used for all models except the two Random Forest pipelines, which use `RandomizedSearchCV` with 10 candidates. The four Word2Vec models are tuned with `GridSearchCV` on the embedding features.
- **Why:** default settings are rarely the best ones, and tuning inside a pipeline keeps the validation folds clean.
- **Result:** the best cross-validated F1 is 0.9408 (TF-IDF + LinearSVC, C = 1, which is also the default). All 14 tuned models, their predictions, and 7 charts are saved.

### 12 Error Analysis
- **What:** lists the best model's mistakes, counts mistakes per model (before and after tuning, 28 runs in total) and finds the messages that most models get wrong.
- **Why:** mistakes show where the model is weak and what to improve next.
- **Result:** the best model makes 17 mistakes (6 false positives, 11 false negatives). 154 of the 1,034 test messages were misclassified by at least one of the 28 runs. Details are in [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md#error-analysis).

### 13 Deployment
- **What:** loads the tuned TF-IDF + LinearSVC pipeline, checks that its vectorizer and classifier fit together (3,000 features each), saves it as `13_Deployment/model/spam_guardian_pipeline.pkl` (132 KB), and creates `modules/prediction.py` and the Streamlit app `app.py`. The prediction module cleans every message with `modules/text_cleaning.py` before it reaches the model.
- **Why:** a model is only useful when someone can use it. A small web app makes the project easy to demonstrate. The cleaning step must match training, because the model only ever saw cleaned text.
- **Result:** the notebook re-cleans all 5,169 original messages with the app's code and compares them with the training text: 0 differences. See [section 7](#7-deployment).

### 14 GitHub Documentation
This folder: the project documentation, the results summary, run instructions, and the images used by the README.

## 4. Experimental setup

| Item | Setting |
|---|---|
| Split | 80% train (4,135 messages) and 20% test (1,034), stratified, `random_state=42` |
| Train class balance | 3,613 ham and 522 spam |
| Test class balance | 903 ham and 131 spam |
| Bag of Words | `CountVectorizer(max_features=3000, ngram_range=(1, 2))` |
| TF-IDF | `TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)` |
| Word2Vec | 100 dimensions, window 5, `min_count=2`, 20 epochs, trained on training messages only; message vector is the mean of its word vectors |
| Classifiers | Multinomial Naive Bayes, Logistic Regression (`max_iter=1000`), Decision Tree, Random Forest (100 trees), LinearSVC |
| Imbalance | `class_weight="balanced"` for every classifier that supports it (not Naive Bayes) |
| Combinations | Bag of Words × 5, TF-IDF × 5, CBOW × 2 (Logistic Regression, Random Forest), Skip-gram × 2 = **14** |
| Metrics | accuracy, precision, recall, F1, ROC-AUC, average precision, confusion matrix |

## 5. Hyperparameter search spaces

| Classifier | Searched settings |
|---|---|
| Naive Bayes | `alpha`: 0.1, 0.5, 1.0, 1.5, 2.0 |
| Logistic Regression and LinearSVC | `C`: 0.01, 0.1, 1, 10, 100 |
| Decision Tree | `max_depth`: None, 10, 20, 30 · `min_samples_split`: 2, 5, 10 · `min_samples_leaf`: 1, 2, 4 |
| Random Forest (Bag of Words and TF-IDF) | `n_estimators`: 100, 200, 300 · `max_depth`: None, 20, 40 · `min_samples_split`: 2, 5 · `min_samples_leaf`: 1, 2 (10 random candidates) |
| Random Forest (Word2Vec) | `n_estimators`: 100, 200 · `max_depth`: None, 20 · `min_samples_split`: 2, 5 |

## 6. Results in brief

| Best model | TF-IDF + LinearSVC |
|---|---|
| Accuracy | 98.36% |
| Precision | 95.24% |
| Recall | 91.60% |
| F1 | 0.9339 |
| Test mistakes | 17 of 1,034 (6 false positives, 11 false negatives) |
| Best cross-validated F1 | 0.9408 |

TF-IDF + Naive Bayes makes 18 mistakes, so the top two are tied within the precision of this test set. Total mistakes across all 14 models fell from 416 to 402 (3.37%) after tuning, but unevenly: some models improved a lot and Bag of Words + Random Forest got worse.

## 7. Deployment

**Files**

```text
13_Deployment/
├── app.py                              Streamlit interface
├── requirements.txt                    streamlit, scikit-learn, joblib, numpy
├── model/spam_guardian_pipeline.pkl    saved TF-IDF + LinearSVC pipeline
└── modules/
    ├── prediction.py                   predict_sms(message) -> "Spam" or "Ham"
    └── text_cleaning.py                the cleaning steps of notebook 03
```

**How a prediction works:** `app.py` calls `predict_sms(message)` from `modules/prediction.py`. That function checks that the input is a non-empty string, cleans it with `preprocess_text` from `modules/text_cleaning.py` (the same steps that produced the training text), loads the saved pipeline once, calls its `predict` method and returns "Spam" or "Ham".

**Why the cleaning step matters:** the model was trained on cleaned text such as `nah i do not think he goes to usf`. A raw message such as `Nah I don't think he goes to USF!!!` looks different, so without cleaning the model would be judging text unlike what it learned from. `text_cleaning.py` is a copy of the notebook 03 functions. Notebook 13 proves they agree by re-cleaning all 5,169 original messages and comparing them with the cleaned column (0 differences). If you change the cleaning rules in notebook 03, change them in `text_cleaning.py` too and re-run notebook 13.

**The app has three pages**

- **SMS Analyzer:** a text box, a drop-down of three example messages, live character and word counts, and a colour-coded result.
- **Prediction History:** a table of the messages checked in the current browser session, with counts of spam and ham.
- **About Project:** short description, technology stack, and the model's test scores.

**Run it**

```bash
pip install -r 13_Deployment/requirements.txt
cd 13_Deployment
streamlit run app.py
```

## 8. Design decisions and why

**Why not judge by accuracy?**
Only 12.6% of messages are spam, so "always ham" scores 87.4% accuracy while catching no spam. Precision (how many flagged messages are really spam) and recall (how many spam messages are caught) show both kinds of mistake, and F1 combines them.

**Why remove duplicates before splitting?**
403 messages appear more than once. If one copy lands in the training part and another in the test part, the model is tested on something it has already seen. Removing exact duplicates first keeps the test honest.

**Why split the data before building features?**
A vectorizer learns its vocabulary and word weights from the data it sees. If it sees the test messages, information leaks and scores look better than they are. Here, the vectorizers and Word2Vec models used for modelling learn from training messages only.

**Why keep negation words?**
"Not interested" and "interested" mean opposite things. Removing *not* would erase the difference.

**Why `class_weight="balanced"`?**
It makes a mistake on a spam message count more during training, which stops the model from simply favouring the larger class.

**Why `sublinear_tf=True` for TF-IDF?**
It dampens the effect of a word repeated many times, so "free free free" counts only a little more than "free". It is applied to the TF-IDF models only, so the Bag of Words and TF-IDF comparison is not perfectly like for like.

**Why linear models for text?**
Text features are sparse and have thousands of columns. Linear classifiers (Logistic Regression, LinearSVC) are fast and usually strong in this setting, and the best model here is one of them.

**Why wrap everything in a `Pipeline` for tuning?**
During cross-validation, the vectorizer must be refitted on each training fold. A pipeline does this automatically, so validation messages never influence the vocabulary.

**Why average word vectors?**
It gives every message a fixed-length vector of 100 numbers, which any classifier can use. The cost is that word order and rare but important words are blurred.

**Why share one cleaning module between training and the app?**
A model only works well on text that is prepared the way its training text was. Keeping the app's cleaning code identical to the notebook's, and testing that they agree, removes a quiet source of errors.

**Why is the best model a tie rather than a winner?**
With 131 spam messages in the test set, one message changes recall by 0.8 percentage points. Models that differ by one or two messages cannot be ranked with confidence.

## 9. Reproducibility

- Random seeds: `random_state=42` for the split, the searches and the scikit-learn models that use randomness. The Word2Vec models are trained without a fixed seed and with 4 worker threads, so Word2Vec results, and the ranking of close models, can differ slightly from run to run.
- Package versions: [requirements.txt](../requirements.txt) lists the exact versions of the environment the project was run in.
- Execution order: notebooks must be run in numeric order, because each one reads files written by the earlier ones. See [HOW_TO_RUN.md](HOW_TO_RUN.md).
- Saved models were created with scikit-learn 1.9.0. Loading them with another version may fail or give warnings.

## 10. Limitations and future work

**Limitations**

- English SMS from older, mostly UK and Singapore sources. Modern phishing, other languages and emoji are not covered.
- A single hold-out test set, with 131 spam messages.
- Word2Vec was trained on 4,135 short messages, which is too little for good embeddings, and its tokens are split on spaces only, so punctuation stays attached ("free!" and "free" are different words).
- 23 messages that differ from another message only in capitals or punctuation were not removed.
- The classifier uses its default decision threshold.
- Simple features created during EDA (has a digit, has a currency symbol, has an exclamation mark, length) are not used by the models.
- The cleaning code exists twice (in notebook 03 and in `text_cleaning.py`). A check cell catches differences, but a single shared module would be cleaner.

**Future work**

- Tokenise with NLTK before training Word2Vec, and seed it for repeatable results.
- Add the EDA features and a phone-number or short-code feature. Several missed spam messages are recognisable only by a premium-rate number.
- Try character n-grams, which handle spellings such as "fr33" and "txt".
- Choose the decision threshold by the cost of each kind of mistake.
- Report cross-validated scores for the final model, with the spread between folds.
- Compare with a small pre-trained transformer as an extra baseline.
- Import `text_cleaning.py` from notebook 03 as well, so training and the app share one file.
- Add automated tests for the cleaning function and the prediction module, and a continuous integration check.

## 11. Glossary

| Term | Meaning |
|---|---|
| Ham | A normal, wanted message |
| Spam | An unwanted message, usually an advert or a scam |
| Token | One piece of text, usually a word |
| Bag of Words | Text as word counts, ignoring word order |
| n-gram | A run of *n* words in a row (bigram: 2, trigram: 3) |
| TF-IDF | A word weight: how often a word appears in a message, reduced by how common it is in all messages |
| Word2Vec | A model that learns a list of numbers (a vector) for each word from the words around it |
| CBOW / Skip-gram | Two ways to train Word2Vec: predict a word from its neighbours, or predict the neighbours from a word |
| Precision | Of the messages flagged as spam, the share that really are spam |
| Recall | Of all real spam messages, the share that were caught |
| F1 | A single score that combines precision and recall |
| ROC-AUC | How well a model ranks spam above ham across all thresholds (1.0 is perfect) |
| Confusion matrix | A table of correct and wrong predictions: true/false positives and negatives |
| Cross-validation | Splitting the training data into folds and taking turns to validate on each one |
| Pipeline | A chain of steps (here: vectorizer, then classifier) treated as one model |
| Data leakage | Information from the test data influencing training, which makes results look better than they are |
| Training-serving skew | A model being trained on data prepared one way and used on data prepared another way |

## 12. Lessons learned

The first complete run of this project gave a best F1 of 0.952 (accuracy 98.74%, 14 mistakes on 1,115 test messages). A review found two data problems and one deployment problem. Fixing them changed the numbers to the ones in this document.

| Problem | What was wrong | What was done | Effect |
|---|---|---|---|
| Duplicate messages | 403 exact duplicates were kept, so a message could be in both the training and the test part | `drop_duplicates` at the start of notebook 03 | The test set became 1,034 messages with no exact repeats |
| E-mail pattern | The pattern had no `@`, so any word with a dot, such as "ok..thanx" or "going.then", became `EMAILTOKEN` (hundreds of messages) | A pattern that requires `@` and a domain; only 7 messages now contain an e-mail address | Ordinary words are kept: the Bag of Words vocabulary grew from 8,834 to 8,964 words even though the data shrank |
| Training-serving skew | The app passed the raw message to a model trained on cleaned text | `text_cleaning.py`, used by `prediction.py`, and a check cell that compares it with the training text for all 5,169 messages | 0 differences; the app now sees the text type the model learned from |

After the fixes the best model was still TF-IDF + LinearSVC, but its F1 was 0.934 instead of 0.952. The two test sets are not identical (1,115 and 1,034 messages), so the comparison is indicative rather than exact. Lower numbers that can be trusted are better than higher numbers that cannot.

Other lessons from the project:

- Re-run every notebook from the top ("Restart kernel and run all"). A notebook that only works in a particular order of clicks is not reproducible.
- Cross-validated tuning does not guarantee a better test score. Bag of Words + Random Forest got worse after tuning.
- With about 130 positive test cases, small score differences are noise. Report ties as ties.
