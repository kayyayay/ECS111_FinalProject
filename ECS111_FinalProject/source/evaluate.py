"""
Compare baseline vs enhanced model results and produce plots.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    log_loss, brier_score_loss, RocCurveDisplay,
)
from sklearn.model_selection import train_test_split

from features import prepare_Xy

# Defining folder paths for saving results and figures
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "results/figures")
METRICS_DIR = os.path.join(PROJECT_ROOT, "results/metrics")


# Create a comparison table to combine CV results for baseline vs enhanced models.

def build_comparison_table(baseline_results: dict, enhanced_results: dict) -> pd.DataFrame:
    rows = []
    for model, metrics in baseline_results.items():
        rows.append({"model": model, "feature_set": "baseline", **metrics})
    for model, metrics in enhanced_results.items():
        rows.append({"model": model, "feature_set": "enhanced", **metrics})
    df = pd.DataFrame(rows).set_index(["model", "feature_set"]) # Converts the list of rows into a datafram
    return df

# Print the comparison table in a formatted way
def print_comparison(table: pd.DataFrame):
    pd.set_option("display.float_format", "{:.4f}".format) # floating number will be 4 decimal places
    print("\nModel Comparison (5-fold CV)")
    print(table.to_string())

# Plotting ROC curves for baseline and enchaned models

def plot_roc_curves(df, models_baseline: dict, models_enhanced: dict, save: bool = True):
    X_base, y = prepare_Xy(df, "baseline")
    X_enh,  _ = prepare_Xy(df, "enhanced")
    # Splitting the data into 80% training and 20% test for both models
    X_base_train, X_base_test, X_enh_train, X_enh_test, y_train, y_test = train_test_split(
        X_base, X_enh, y, test_size=0.2, stratify=y, random_state=42
    )
    # Plotting setup between the baseline and enhanced models
    fig, ax = plt.subplots(figsize=(8, 6))
    linestyles = {"LogisticRegression": "--", "RandomForest": "-.", "XGBoost": "-"} # Different line styles for different models
    colors_base = {"LogisticRegression": "#90B4CE", "RandomForest": "#6A9FB5", "XGBoost": "#3A7CA5"} # Different colors for baseline models
    colors_enh  = {"LogisticRegression": "#F4A261", "RandomForest": "#E76F51", "XGBoost": "#C1121F"} # Different colors for enhanced models

    for name, pipe in models_baseline.items():
        pipe.fit(X_base_train, y_train) # Train the model on the training data
        proba = pipe.predict_proba(X_base_test)[:, 1] # Gets the probability of each shot, the second column is the "goal" probability
        fpr, tpr, _ = roc_curve(y_test, proba) # Calculate the false positive rate and true positive rate
        ax.plot(fpr, tpr, linestyle=linestyles[name], color=colors_base[name], # Draws the AUC score curve on the charts 
                label=f"Baseline {name} (AUC={auc(fpr, tpr):.3f})")
    
    # Repeat the same process for the enhanced models as the baseline model plotting above
    for name, pipe in models_enhanced.items():
        pipe.fit(X_enh_train, y_train)
        proba = pipe.predict_proba(X_enh_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, linestyle=linestyles[name], color=colors_enh[name],
                label=f"Enhanced {name} (AUC={auc(fpr, tpr):.3f})")

    ax.plot([0, 1], [0, 1], "k:", alpha=0.4, label="Random") # Draws a diagonal dashed line representing a random classifier (AUC=0.5), if the model is above this line then its better than random guessing.
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves: Baseline vs Enhanced xG Models")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    if save:
        plt.savefig(f"{FIGURES_DIR}/roc_curves.png", dpi=150)
    plt.show()

# Create a comparison barchart for each metric
def plot_metric_comparison(table: pd.DataFrame, save: bool = True):
    metrics = ["roc_auc", "log_loss", "brier_score", "pr_auc"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    # For each metric, we create a bar chart comparing the baseline and enhanced models.
    for ax, metric in zip(axes, metrics):
        pivot = table[metric].unstack("feature_set")
        pivot.plot(kind="bar", ax=ax, colormap="coolwarm", edgecolor="black", width=0.6)
        ax.set_title(metric.replace("_", " ").title())
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
        ax.legend(title="Features", fontsize=8)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

    plt.suptitle("Baseline vs Enhanced Model Comparison (5-fold CV)", fontsize=13, y=1.02)
    plt.tight_layout()
    if save:
        plt.savefig(f"{FIGURES_DIR}/metric_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()
