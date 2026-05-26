"""
Build feature matrices for the baseline (2D) and enhanced (contextual) models.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# Features that will be used in the model

baseline_features = [
    "distance",
    "angle_rad",
    "x",
    "y",
]

contextual_features = [
    "shot_type",
    "body_part",
    "technique",
    "assist_type",
    "under_pressure",
    "first_time",
]

full_features = baseline_features + contextual_features

# Helper functions to give the feature lists to other modules
def get_feature_sets():
    return baseline_features, full_features

# Handle categorical data conversion to numerical
def build_preprocessor(feature_set: str = "enhanced") -> ColumnTransformer:
    numeric_cols = baseline_features.copy()
    categorical_cols = []

    if feature_set == "enhanced":
        categorical_cols = ["shot_type", "body_part", "technique", "assist_type"]
        passthrough_bool  = ["under_pressure", "first_time"]
        numeric_cols += passthrough_bool

    transformers = [
        ("num", "passthrough", numeric_cols), # If it's numeric, just pass it through without change
    ]
    if categorical_cols:
        transformers.append((
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False), # Convert categorical variables to one-hot encoding, ignoring any categories not seen during training
            categorical_cols,
        ))

    return ColumnTransformer(transformers=transformers, remainder="drop") # Columns that are not specified in transformers will be dropped


def prepare_Xy(df: pd.DataFrame, feature_set: str = "enhanced"):
    """
    Return (X, y) where X is the raw feature DataFrame and y is the target.
    The caller passes X through a Pipeline that includes build_preprocessor.
    """
    cols = baseline_features if feature_set == "baseline" else full_features # Select the appropriate feature columns based on the specified feature set
    X = df[cols].copy() # Extract the relevant columns as the input features. 
                        # X will be used by the model to make predictions.
                        # 'Copy' is used to avoid modifying the original dataframe.
    y = df["goal"].values # Extract the target variable (goal) as a numpy array. This is what the model will learn to predict.
    return X, y
