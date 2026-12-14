# SMS-GUARDIAN: Results summary

All scores come from one test set of **1,034 messages** (903 ham and 131 spam) that was never used for training or tuning. The messages are unique: 403 exact duplicates were removed before the split. Notebook 09 trained the baseline models, notebook 10 evaluated them, notebook 11 tuned them and notebook 12 analysed the mistakes. Back to the [main README](../README.md) or the [project documentation](PROJECT_DOCUMENTATION.md).

**Contents**

1. [At a glance](#at-a-glance)
2. [How to read the metrics](#how-to-read-the-metrics)
3. [Baseline results (14 models)](#baseline-results-14-models)
4. [Ranking quality: ROC-AUC and average precision](#ranking-quality-roc-auc-and-average-precision)
5. [Hyperparameter tuning](#hyperparameter-tuning)
6. [Error analysis](#error-analysis)
7. [How much to trust the ranking](#how-much-to-trust-the-ranking)

---

## At a glance

| Best model | TF-IDF + LinearSVC (tuned value C = 1, the default) |
|---|---|
| Accuracy | 98.36% |
| Precision | 95.24% |
| Recall | 91.60% |
| F1 score | 0.9339 |
| Confusion counts | 897 true ham · 6 false positives · 11 false negatives · 120 true spam |
| Best cross-validated F1 (training data, 3 folds) | 0.9408 |

## How to read the metrics

Spam is the positive class, so:

- **False positive:** a normal message wrongly flagged as spam. The user may miss a real message.
- **False negative:** a spam message that gets through.
- **Precision** = true spam ÷ everything flagged as spam. High precision means few false alarms.
- **Recall** = true spam ÷ all real spam. High recall means little spam gets through.
- **F1** is the balance of the two. It is more honest than accuracy here, because a model that always answers "ham" would score 87.4% accuracy.

## Baseline results (14 models)

Default settings, sorted by F1. Notebook 09 trained the models and notebook 10 evaluated them on the same test messages.

| Model | Accuracy | Precision | Recall | F1 | False positives | False negatives | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF SVM | 98.36% | 95.24% | 91.60% | 0.9339 | 6 | 11 | 17 |
| BoW Random Forest | 98.36% | 100.00% | 87.02% | 0.9306 | 0 | 17 | 17 |
| Skip-gram Random Forest | 98.16% | 95.90% | 89.31% | 0.9249 | 5 | 14 | 19 |
| BoW Naive Bayes | 97.97% | 92.97% | 90.84% | 0.9189 | 9 | 12 | 21 |
| TF-IDF Random Forest | 98.07% | 99.11% | 85.50% | 0.9180 | 1 | 19 | 20 |
| BoW Logistic Regression | 97.97% | 94.35% | 89.31% | 0.9176 | 7 | 14 | 21 |
| TF-IDF Logistic Regression | 97.78% | 90.91% | 91.60% | 0.9125 | 12 | 11 | 23 |
| CBOW Random Forest | 97.68% | 94.21% | 87.02% | 0.9048 | 7 | 17 | 24 |
| BoW SVM | 97.68% | 94.96% | 86.26% | 0.9040 | 6 | 18 | 24 |
| TF-IDF Naive Bayes | 97.58% | 100.00% | 80.92% | 0.8945 | 0 | 25 | 25 |
| Skip-gram Logistic Regression | 96.71% | 82.55% | 93.89% | 0.8786 | 26 | 8 | 34 |
| TF-IDF Decision Tree | 95.36% | 79.43% | 85.50% | 0.8235 | 29 | 19 | 48 |
| BoW Decision Tree | 94.78% | 76.19% | 85.50% | 0.8058 | 35 | 19 | 54 |
| CBOW Logistic Regression | 93.33% | 67.22% | 92.37% | 0.7781 | 59 | 10 | 69 |

Each model name is "features + classifier". Naive Bayes, Logistic Regression, Decision Tree, Random Forest and SVM (LinearSVC) were tried on Bag of Words (BoW) and TF-IDF features, and Logistic Regression and Random Forest on averaged Word2Vec vectors (CBOW and Skip-gram).

**Observations**

- The two best baseline models make 17 mistakes each, but in opposite ways. TF-IDF + LinearSVC has 6 false alarms and 11 missed spam messages. Bag of Words + Random Forest has **no false alarms** (precision 100%) and 17 missed spam messages. If blocking a real message is the worst outcome, the second trade-off may be preferable.
- Skip-gram + Random Forest on averaged Word2Vec vectors is third (F1 0.9249), close to the leaders. The Word2Vec models are not seeded, so their rows can move between runs.
- CBOW + Logistic Regression is the weakest model (F1 0.7781) and has the most false alarms (59). The two Decision Trees are next to last.

## Ranking quality: ROC-AUC and average precision

These two scores judge how well each model *ranks* spam above ham, independent of the single cut-off used for the F1 score. LinearSVC has no probabilities, so its decision score is used. Baseline models, notebook 10.

| Model | ROC-AUC | Average precision |
|---|---:|---:|
| TF-IDF SVM | 0.9871 | 0.9602 |
| TF-IDF Logistic Regression | 0.9866 | 0.9524 |
| BoW Random Forest | 0.9858 | 0.9559 |
| TF-IDF Naive Bayes | 0.9856 | 0.9626 |
| Skip-gram Logistic Regression | 0.9854 | 0.9215 |
| TF-IDF Random Forest | 0.9815 | 0.9522 |
| CBOW Logistic Regression | 0.9780 | 0.9251 |
| BoW Naive Bayes | 0.9772 | 0.9564 |
| BoW Logistic Regression | 0.9742 | 0.9498 |
| CBOW Random Forest | 0.9740 | 0.9384 |
| Skip-gram Random Forest | 0.9737 | 0.9457 |
| BoW SVM | 0.9733 | 0.9492 |
| BoW Decision Tree | 0.9128 | 0.6774 |
| TF-IDF Decision Tree | 0.9123 | 0.7014 |

The order differs from the F1 order. A model can rank messages well and still lose some F1 because of the cut-off it uses, which is why the decision threshold is listed as a possible improvement.

## Hyperparameter tuning

Settings were searched on the training data only, with 3-fold stratified cross-validation scored by F1. `GridSearchCV` was used for every model except the Bag of Words and TF-IDF Random Forests, which used `RandomizedSearchCV` (10 candidates).

### Cross-validated F1 and best settings

| Model | Cross-validated F1 | Best settings found |
|---|---:|---|
| TF-IDF SVM | 0.9408 | `C = 1` |
| TF-IDF Logistic Regression | 0.9358 | `C = 10` |
| BoW Naive Bayes | 0.9301 | `alpha = 0.5` |
| BoW Logistic Regression | 0.9292 | `C = 10` |
| BoW Random Forest | 0.9276 | `n_estimators = 300`, `min_samples_split = 2`, `min_samples_leaf = 2`, `max_depth = None` |
| TF-IDF Random Forest | 0.9265 | `n_estimators = 300`, `min_samples_split = 2`, `min_samples_leaf = 2`, `max_depth = None` |
| BoW SVM | 0.9260 | `C = 0.1` |
| TF-IDF Naive Bayes | 0.9241 | `alpha = 0.1` |
| Skip-gram Random Forest | 0.9193 | `max_depth = None`, `min_samples_split = 2`, `n_estimators = 200` |
| CBOW Random Forest | 0.8989 | `max_depth = None`, `min_samples_split = 2`, `n_estimators = 200` |
| Skip-gram Logistic Regression | 0.8760 | `C = 0.01` |
| BoW Decision Tree | 0.8406 | `max_depth = 20`, `min_samples_leaf = 1`, `min_samples_split = 5` |
| CBOW Logistic Regression | 0.8171 | `C = 100` |
| TF-IDF Decision Tree | 0.8167 | `max_depth = 20`, `min_samples_leaf = 1`, `min_samples_split = 5` |

### Test results after tuning

| Model | Accuracy | Precision | Recall | F1 | False positives | False negatives | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF SVM | 98.36% | 95.24% | 91.60% | 0.9339 | 6 | 11 | 17 |
| TF-IDF Naive Bayes | 98.26% | 98.29% | 87.79% | 0.9274 | 2 | 16 | 18 |
| Skip-gram Random Forest | 98.07% | 95.87% | 88.55% | 0.9206 | 5 | 15 | 20 |
| TF-IDF Random Forest | 97.97% | 94.35% | 89.31% | 0.9176 | 7 | 14 | 21 |
| BoW Logistic Regression | 97.97% | 95.08% | 88.55% | 0.9170 | 6 | 15 | 21 |
| BoW SVM | 97.97% | 95.08% | 88.55% | 0.9170 | 6 | 15 | 21 |
| TF-IDF Logistic Regression | 97.87% | 91.60% | 91.60% | 0.9160 | 11 | 11 | 22 |
| BoW Naive Bayes | 97.87% | 92.25% | 90.84% | 0.9154 | 10 | 12 | 22 |
| CBOW Random Forest | 97.78% | 94.26% | 87.79% | 0.9091 | 7 | 16 | 23 |
| BoW Random Forest | 97.49% | 90.08% | 90.08% | 0.9008 | 13 | 13 | 26 |
| Skip-gram Logistic Regression | 96.62% | 84.29% | 90.08% | 0.8708 | 22 | 13 | 35 |
| CBOW Logistic Regression | 94.97% | 74.23% | 92.37% | 0.8231 | 42 | 10 | 52 |
| TF-IDF Decision Tree | 95.07% | 78.57% | 83.97% | 0.8118 | 30 | 21 | 51 |
| BoW Decision Tree | 94.87% | 76.00% | 87.02% | 0.8114 | 36 | 17 | 53 |

### Errors before and after tuning

| Model | Errors before tuning | Errors after tuning | Change |
|---|---:|---:|---:|
| CBOW Logistic Regression | 69 | 52 | -17 |
| TF-IDF Naive Bayes | 25 | 18 | -7 |
| BoW SVM | 24 | 21 | -3 |
| BoW Decision Tree | 54 | 53 | -1 |
| TF-IDF Logistic Regression | 23 | 22 | -1 |
| CBOW Random Forest | 24 | 23 | -1 |
| BoW Logistic Regression | 21 | 21 | +0 |
| TF-IDF SVM | 17 | 17 | +0 |
| BoW Naive Bayes | 21 | 22 | +1 |
| TF-IDF Random Forest | 20 | 21 | +1 |
| Skip-gram Logistic Regression | 34 | 35 | +1 |
| Skip-gram Random Forest | 19 | 20 | +1 |
| TF-IDF Decision Tree | 48 | 51 | +3 |
| BoW Random Forest | 17 | 26 | +9 |
| **All 14 models** | **416** | **402** | **-14** |

Tuning reduced the total number of mistakes by 14 (3.37%) across the 14 models. The gains are uneven: CBOW + Logistic Regression improved by 17 mistakes and TF-IDF + Naive Bayes by 7, while Bag of Words + Random Forest got **worse** by 9 (17 to 26) and the TF-IDF Decision Tree by 3. The best model was already at its best setting (the default `C = 1`), so tuning confirmed it rather than improved it. This is a useful reminder that a setting chosen by cross-validation on the training data is not guaranteed to do better on new data.

## Error analysis

### The best model's 17 mistakes

**6 false positives** (normal messages flagged as spam), shown in the cleaned form the model saw:

| Message |
|---|
| your daily text from me a favour this time |
| i am viveki got call from your number. |
| please protect yourself from ethreats. sib never asks for sensitive information like passwords,a... |
| k k sms chat with me. |
| dont you have message offer |
| i career tel have added u as a contact on indyarocks.com to send free sms. to remove from phoneb... |

Most of these are short and contain words that are common in spam (*text*, *call*, *sms*, *offer*, *free*). Two look like automated service notices, which are also close to spam in style.

**11 false negatives** (spam that got through), grouped by type. Phone numbers are shortened here.

| Type | Example (cleaned text) |
|---|---|
| Adult chat or picture advert (3 messages) | want explicit sex in 30 secs? ring 0207... now! costs 20pmin (a longer and a shorter version of the same advert are both in the test set) · would you like to see my xxx pics they are so hot they were nearly banned in the uk! |
| Adult wording in a friendly "babe" style | babe u want me dont u baby! im nasty and have a thing 4 filthyguys. fancy a rude time with a sex... |
| Personal-sounding message with a premium line behind it | hi its lucy hubby at meetins all day fri i will b alone at hotel u fancy cumin over? pls leave ... |
| Complaint style text that is really an advert | asked 3mobile if 0870 chatlines inclu in free mins. india cust servs sed yes. l8er got mega bill... |
| Missed-call alert with a number | missed call alert. these numbers called but left no message. 0700... |
| Quiz or competition | in the simpsons movie released in july 2007 name the band that died at the start of the film? ag... |
| Joke or news style subscription advert | latest news! police station toilet stolen, cops have nothing to go on! |
| Almost no text | ringtoneking 84484 |
| Looks like an ordinary offer | burger king wanna play footy at a top stadium? get 2 burger king before 1st sept and go large o... |

### Messages that most models get wrong

Notebook 12 compared all 28 runs (14 baseline and 14 tuned models):

- **154 of the 1,034 test messages** were misclassified by at least one run.
- Among those messages, a missed spam message was misclassified by **10.6 of the 28 runs on average**, while a wrongly flagged ham message was misclassified by only **3.5**. Missed spam is therefore hard for almost every model, whereas false alarms are mostly specific to individual models.
- Three spam messages, the "Simpsons movie" quiz, the "babe u want me dont u baby" advert and "ringtoneking 84484", were missed by **all 28 runs**.
- Misclassified spam messages are longer than misclassified ham messages (about 120 vs 80 characters, 22 vs 16 words on average).

### What to try next

1. **Use the EDA signals as features.** Digits, currency symbols, exclamation marks and message length separated the classes clearly in notebook 02, but the models only see the words.
2. **Add a phone-number or short-code feature.** Several missed messages are recognisable only by a premium-rate number such as "84484".
3. **Try character n-grams** for misspelled and obfuscated words.
4. **Choose the decision threshold by cost,** for example by preferring fewer false alarms or higher recall.

## How much to trust the ranking

The test set contains only 131 spam messages. One missed message changes recall by about 0.8 percentage points, and the two best tuned models differ by a single mistake (17 against 18). The sensible reading is "TF-IDF or Bag of Words with a linear model, Naive Bayes or a Random Forest does well, Word2Vec with Logistic Regression and single Decision Trees do worse, and the top few models are close to equivalent". Cross-validated scores on the full data, with the spread between folds, would give a firmer ranking.
