from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
PRODUCTION = ROOT / "models" / "production.joblib"
CANDIDATE = ROOT / "models" / "candidate.joblib"

FEATURES = ["Temperature", "Humidity", "Light", "CO2"]
TARGET = "Occupancy"

DIM_NOTE = "Facility team: old ceiling lamps were replaced with softer LED panels on Monday. This is permanent."
BROKEN_NOTE = "Facility team: the light sensor has a loose cable since Monday and reads too low. Repair is on Friday."

BATCHES = {
    "healthy": {"light": 1.0, "note": "Nothing to report this week."},
    "bad_data": {"light": 0.4, "note": BROKEN_NOTE},
    "drift": {"light": 0.4, "note": DIM_NOTE},
}


def load_train():
    return pd.read_csv(ROOT / "data" / "train.csv")


def load_batch(name):
    df = pd.read_csv(ROOT / "data" / "new_week.csv")
    df["Light"] = df["Light"] * BATCHES[name]["light"]
    return df


def split_batch(df):
    half = len(df) // 2
    return df.iloc[:half], df.iloc[half:]


def fit(df, path, forest=False):
    if forest:
        model = RandomForestClassifier(max_depth=6, random_state=0)
    else:
        model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(df[FEATURES], df[TARGET])
    path.parent.mkdir(exist_ok=True)
    joblib.dump(model, path)


def score(path, df):
    model = joblib.load(path)
    return round(float(f1_score(df[TARGET], model.predict(df[FEATURES]))), 3)


def light_when_occupied(df):
    return round(float(df.loc[df[TARGET] == 1, "Light"].mean()), 1)
