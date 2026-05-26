import os

# Automatically finds the project root regardless of who runs it
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

os.makedirs(os.path.join(PROJECT_ROOT, "results/figures"), exist_ok=True)
os.makedirs(os.path.join(PROJECT_ROOT, "results/metrics"), exist_ok=True)

import pandas as pd
from data_loader  import load_statsbomb_shots
from models       import cross_val_models, get_models
from evaluate     import build_comparison_table, print_comparison, plot_metric_comparison, plot_roc_curves

def main():
    # 1. Load all the shots data from La Liga 2015/16 using the 'data_loader' module
    df = load_statsbomb_shots(competition_id=11, season_id=27)
    df.to_csv(os.path.join(PROJECT_ROOT, "data/processed/shots.csv"), index=False)

    # 2. Cross-validate both feature sets 
    print("\nRunning cross-validation — baseline features ...")
    baseline_cv = cross_val_models(df, feature_set="baseline")

    print("\nRunning cross-validation — enhanced features ...")
    enhanced_cv = cross_val_models(df, feature_set="enhanced")

    # 3. Compare both result in a table and print it out
    table = build_comparison_table(baseline_cv, enhanced_cv)
    print_comparison(table)
    table.to_csv(os.path.join(PROJECT_ROOT, "results/metrics/cv_results.csv"))

    # 4. Generate and save plots 
    plot_metric_comparison(table)
    plot_roc_curves(df, get_models("baseline"), get_models("enhanced"))

    print("\nResults saved to results/")


if __name__ == "__main__":
    main()
