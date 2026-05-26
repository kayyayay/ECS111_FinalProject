"""
Load and preprocess shot data from StatsBomb open data.
Extracts both 2D spatial features (baseline) and contextual features (enhanced model).
"""

import pandas as pd
import numpy as np
from statsbombpy import sb

comps = sb.competitions()
print(comps[["competition_id", "season_id", "competition_name", "season_name"]].to_string())

# Constants 
GOAL_X = 120.0   # StatsBomb pitch: x in [0, 120]
GOAL_Y = 40.0    # StatsBomb pitch: y in [0, 80], so centre of goal at y=40

# Helper functions

# Calculate how far a shot is from the centre of the goal using the Euclidean distance formula.
def calc_distance(x: float, y: float) -> float:
    return np.sqrt((GOAL_X - x) ** 2 + (GOAL_Y - y) ** 2) # a shot from close range gets a small number, far away gets a large number

# Calculate the angle subtended by the goal at the shot location.
def calc_angle(x: float, y: float, post_width: float = 7.32) -> float: # The width of the goal in reality (7.32m) 
    half_goal = post_width / 2 * (80 / 7.68)  # scale to StatsBomb coordinates
    left_post = np.sqrt((GOAL_X - x) ** 2 + (GOAL_Y - half_goal - y) ** 2)
    right_post = np.sqrt((GOAL_X - x) ** 2 + (GOAL_Y + half_goal - y) ** 2)
    c = 2 * half_goal # width of the goal as a straight line
    # Law of cosines
    cos_angle = (left_post**2 + right_post**2 - c**2) / (2 * left_post * right_post + 1e-9)
    return np.arccos(np.clip(cos_angle, -1, 1))

# Main loading function 

def load_statsbomb_shots(competition_id: int = 11, season_id: int = 90) -> pd.DataFrame:
    """
    Load all shots from a StatsBomb competition/season.
    In this project, we chose Liga 2015/16 (competition_id=11, season_id=27) because it is one of the richest free datasets.
    """
    print(f"Loading matches for competition {competition_id}, season {season_id} ...")
    # Returning all the match IDs in La Liga 2015/16 games
    matches = sb.matches(competition_id=competition_id, season_id=season_id) 
    match_ids = matches["match_id"].tolist() 
    print(f" {len(match_ids)} matches.")

    all_shots = []
    # Loop through each match, load events, filter for only "shots" event, and accumulate into a list.
    for i, mid in enumerate(match_ids):
        events = sb.events(match_id=mid) 
        shots = events[events["type"] == "Shot"].copy() # filter
        if not shots.empty:
            all_shots.append(shots)
        if (i + 1) % 20 == 0:
            print(f"  Processed {i + 1}/{len(match_ids)} matches ...")

    df = pd.concat(all_shots, ignore_index=True) # Combine everything into a single DataFrame
    print(f"Total shots loaded: {len(df)}")
    return _preprocess(df) # Passes the raw shots DataFrame to a preprocessing function


def _preprocess(df: pd.DataFrame) -> pd.DataFrame:
    # First column production: spatial features (baseline model)
    # Extract x,y coordinates or the location 
    # If it's not stored as list, it will stores missing value instead
    df["x"] = df["location"].apply(lambda loc: loc[0] if isinstance(loc, list) else np.nan)
    df["y"] = df["location"].apply(lambda loc: loc[1] if isinstance(loc, list) else np.nan)

    # Compute distance and angle
    df["distance"] = df.apply(lambda r: calc_distance(r["x"], r["y"]), axis=1) # distance to goal centre
    df["angle_rad"] = df.apply(lambda r: calc_angle(r["x"], r["y"]), axis=1) # goal angle in radians

    # Target variable
    df["goal"] = (df["shot_outcome"].str.lower() == "goal").astype(int) # 1 if it's a goal, otherwise 0

    # Contextual features that will be enhanced
    df["shot_type"]      = df.get("shot_type",      pd.Series("Unknown", index=df.index)).fillna("Unknown")
    df["body_part"]      = df.get("shot_body_part",  pd.Series("Unknown", index=df.index)).fillna("Unknown")
    df["technique"]      = df.get("shot_technique",  pd.Series("Unknown", index=df.index)).fillna("Unknown")
    df["under_pressure"] = df.get("under_pressure",  pd.Series(False,     index=df.index)).fillna(False).astype(bool)
    df["first_time"]     = df.get("shot_first_time", pd.Series(False,     index=df.index)).fillna(False).astype(bool)
    df["assist_type"]    = df.get("play_pattern", pd.Series("Unknown", index=df.index)).fillna("Unknown") 

    # Remove penalties from main models because they are a very different type of shot and can skew the results.
    df = df[df["shot_type"] != "Penalty"].copy()
    # Columns that we keep for modelling
    keep = [
        "x", "y", "distance", "angle_rad",
        "shot_type", "body_part", "technique",
        "under_pressure", "first_time", "assist_type",
        "goal",
    ]
    df = df[keep].dropna(subset=["x", "y", "distance", "angle_rad"]) # Remove rows with missing spatial data
    print(f"Shots after preprocessing (penalties removed): {len(df)}")
    print(f"Goal rate: {df['goal'].mean():.3f}") 
    return df.reset_index(drop=True) # Tidy up the index after filtering


if __name__ == "__main__":
    df = load_statsbomb_shots()
    df.to_csv("../data/processed/shots.csv", index=False)
    print("Saved to data/processed/shots.csv")
