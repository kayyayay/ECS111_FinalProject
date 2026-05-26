"""
Train and return baseline (2D) and enhanced (contextual) xG models.
Models exposed:
  - Logistic Regression  (interpretable baseline)
  - Random Forest        (captures non-linearities)
  - XGBoost              (state-of-the-art gradient boosting)
"""

from sklearn.linear_model  import LogisticRegression
from sklearn.ensemble       import RandomForestClassifier
from sklearn.pipeline       import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
import xgboost as xgb
import numpy as np

from features import build_preprocessor, prepare_Xy

# Constants that will be used throughout the module
cv_folds   = 5 # Split data into 5 parts for cross-validation
RANDOM_STATE = 42 # Fixed random seed for reproducibility of results across runs

# Helper function to build a sklearn Pipeline given a preprocessor and a classifier
def _make_pipeline(preprocessor, clf):
    return Pipeline([("preprocessor", preprocessor), ("clf", clf)])

# Main functions to get models for the given feeature set
def get_models(feature_set: str = "enhanced") -> dict:
    """
    Return dict of {name: sklearn Pipeline} for the given feature set.
    """
    return {
        "LogisticRegression": _make_pipeline(
            build_preprocessor(feature_set),
            LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE), # 'max_iter': maximum number of steps to find the best fit
                                                                                 # 'C': regularization strength (smaller values specify stronger regularization)
        ),
        "RandomForest": _make_pipeline(
            build_preprocessor(feature_set),
            RandomForestClassifier(n_estimators=200, max_depth=6, random_state=RANDOM_STATE), # 'n_estimators': number of trees in the forest
                                                                                              # 'max_depth': maximum depth of the tree (controls overfitting)
        ),
        "XGBoost": _make_pipeline(
            build_preprocessor(feature_set),
            xgb.XGBClassifier(
                n_estimators=200, # boosting rounds (number of trees to build)
                max_depth=4, # maximum depth of a tree (controls overfitting)
                learning_rate=0.05, # how much the model learns from each tree (smaller values require more trees but can lead to better performance)
                subsample=0.8, # fraction of samples to use for fitting each tree (introduces randomness and can help prevent overfitting)
                use_label_encoder=False,
                eval_metric="logloss", # uses log loss
                random_state=RANDOM_STATE,
            ),
        ),
    }


def cross_val_models(df, feature_set: str = "enhanced") -> dict:
    """
    Run stratified k-fold CV for all models and return results dict.
    """
    X, y = prepare_Xy(df, feature_set) # Gets the feature X and y from the dataframe
    cv   = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE) # Splits the data into 5 parts and train/tests 5 times, final score is the average of all 5

    scoring = ["roc_auc", "neg_log_loss", "neg_brier_score", "average_precision"] # Metrics to evaluate

    # Loops through each model, runs cross-validation, and stores the average metrics in a results dictionary.
    results = {}
    for name, pipeline in get_models(feature_set).items():
        print(f"  CV [{feature_set}] {name} ...")
        cv_res = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        results[name] = {
            "roc_auc":           np.mean(cv_res["test_roc_auc"]),
            "log_loss":         -np.mean(cv_res["test_neg_log_loss"]),
            "brier_score":      -np.mean(cv_res["test_neg_brier_score"]),
            "pr_auc":            np.mean(cv_res["test_average_precision"]),
        }
    return results

# Function to train a final model on the full dataset 
def train_final_model(df, model_name: str = "XGBoost", feature_set: str = "enhanced"):
    X, y = prepare_Xy(df, feature_set)
    pipeline = get_models(feature_set)[model_name]
    pipeline.fit(X, y)
    return pipeline
