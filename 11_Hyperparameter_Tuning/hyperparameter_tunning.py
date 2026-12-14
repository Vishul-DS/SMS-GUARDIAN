# HYPERPARAMETER TUNING
# File: hyperparameter_tuning.py

import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold
)
# CONFIGURATION

RANDOM_STATE = 42
CV_SPLITS = 3
SCORING = "f1"

CV = StratifiedKFold(
    n_splits=CV_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)
# 1. CREATE BoW AND TF-IDF PIPELINES

def create_model_pipelines():
    model_pipelines = {}
   # BoW Pipelines

    bow_models = {
        "Naive Bayes": MultinomialNB(),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "SVM": LinearSVC(
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    }

    for name, classifier in bow_models.items():
        model_pipelines[f"BoW {name}"] = Pipeline([
            (
                "vectorizer",
                CountVectorizer(
                    max_features=3000,
                    ngram_range=(1, 2)
                )
            ),
            ("classifier", classifier)
        ])

 # TF-IDF Pipelines
   
    tfidf_models = {
        "Naive Bayes": MultinomialNB(),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "SVM": LinearSVC(
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    }
    for name, classifier in tfidf_models.items():
        model_pipelines[f"TF-IDF {name}"] = Pipeline([
            (
                "vectorizer",
                TfidfVectorizer(
                    max_features=3000,
                    ngram_range=(1, 2),
                    sublinear_tf=True
                )
            ),
            ("classifier", classifier)
        ])
    return model_pipelines
# 2. DEFINE HYPERPARAMETER GRIDS

def create_parameter_grids():
    param_grids = {}
    model_names = [
        "BoW",
        "TF-IDF"
    ]
    for representation in model_names:

        # Naive Bayes
        param_grids[
            f"{representation} Naive Bayes"
        ] = {
            "classifier__alpha": [
                0.1, 0.5, 1.0, 1.5, 2.0
            ]
        }

        # Logistic Regression
        param_grids[
            f"{representation} Logistic Regression"
        ] = {
            "classifier__C": [
                0.01, 0.1, 1, 10, 100
            ]
        }

        # Decision Tree
        param_grids[
            f"{representation} Decision Tree"
        ] = {
            "classifier__max_depth": [
                None, 10, 20, 30
            ],

            "classifier__min_samples_split": [
                2, 5, 10
            ],

            "classifier__min_samples_leaf": [
                1, 2, 4
            ]
        }

        # Random Forest
        param_grids[
            f"{representation} Random Forest"
        ] = {
            "classifier__n_estimators": [
                100, 200, 300
            ],

            "classifier__max_depth": [
                None, 20, 40
            ],

            "classifier__min_samples_split": [
                2, 5
            ],

            "classifier__min_samples_leaf": [
                1, 2
            ]
        }

        # SVM
        param_grids[
            f"{representation} SVM"
        ] = {
            "classifier__C": [
                0.01, 0.1, 1, 10, 100
            ]
        }

    return param_grids
# 3. TUNE BoW AND TF-IDF MODELS

def tune_classical_models(
    model_pipelines,
    param_grids,
    X_train,
    y_train
):
    best_models = {}
    tuning_results = []
    for model_name, pipeline in model_pipelines.items():
        print("\nTuning:", model_name)
        parameters = param_grids[model_name]

        # Random Forest uses RandomizedSearchCV
        if "Random Forest" in model_name:
            search = RandomizedSearchCV(
                estimator=pipeline,
                param_distributions=parameters,
                n_iter=10,
                scoring=SCORING,
                cv=CV,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                verbose=1
            )
            search_method = "RandomizedSearchCV"
        else:
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=parameters,
                scoring=SCORING,
                cv=CV,
                n_jobs=-1,
                verbose=1
            )
            search_method = "GridSearchCV"
        search.fit(X_train, y_train)
        best_models[model_name] = search.best_estimator_
        tuning_results.append({
            "Model": model_name,
            "Best_CV_F1": search.best_score_,
            "Best_Parameters": search.best_params_,
            "Search_Method": search_method
        })

        print("Best CV F1:", search.best_score_)
        print("Best Parameters:", search.best_params_)

    return best_models, tuning_results

# 4. TUNE WORD2VEC MODELS

def tune_word2vec_models(
    X_train_cbow,
    X_train_skipgram,
    y_train
):
    best_models = {}
    tuning_results = []
    # Word2Vec Logistic Regression
    
    logistic_grid = {
        "C": [0.01, 0.1, 1, 10, 100]
    }
 # Word2Vec Random Forest
   
    random_forest_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 20],
        "min_samples_split": [2, 5]
    }

    word2vec_data = {
        "CBOW": X_train_cbow,
        "Skip-gram": X_train_skipgram
    }

    for representation, X_features in word2vec_data.items():

        # Logistic Regression
        lr = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )

        lr_search = GridSearchCV(
            estimator=lr,
            param_grid=logistic_grid,
            scoring=SCORING,
            cv=CV,
            n_jobs=-1,
            verbose=1
        )

        lr_search.fit(X_features, y_train)

        model_name = f"{representation} Logistic Regression"

        best_models[model_name] = lr_search.best_estimator_

        tuning_results.append({
            "Model": model_name,
            "Best_CV_F1": lr_search.best_score_,
            "Best_Parameters": lr_search.best_params_,
            "Search_Method": "GridSearchCV"
        })

        # Random Forest
        rf = RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        rf_search = GridSearchCV(
            estimator=rf,
            param_grid=random_forest_grid,
            scoring=SCORING,
            cv=CV,
            n_jobs=-1,
            verbose=1
        )

        rf_search.fit(X_features, y_train)

        model_name = f"{representation} Random Forest"

        best_models[model_name] = rf_search.best_estimator_

        tuning_results.append({
            "Model": model_name,
            "Best_CV_F1": rf_search.best_score_,
            "Best_Parameters": rf_search.best_params_,
            "Search_Method": "GridSearchCV"
        })

    return best_models, tuning_results
