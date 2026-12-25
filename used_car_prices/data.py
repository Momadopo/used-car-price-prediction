"""Load the cars, clean them, and split them into training and test sets."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Used_Car_Prices.csv"

CATEGORICAL = ["brand", "fuel", "owner"]
NUMERIC = ["km_driven"]
FEATURES = ["brand", "km_driven", "fuel", "owner"]
TARGET = "selling_price"

LABELS = ["Budget", "Mid-range", "Premium"]
SEED = 25  # the same seed and split as the classifier notebooks


def load_cars(path=DATA_PATH):
    """Read the CSV and return clean, unique rows."""
    cars = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(cars.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    for column in CATEGORICAL:
        cars[column] = cars[column].str.strip()
    cars = cars[(cars["km_driven"] > 0) & (cars[TARGET] > 0)]
    # Keep one copy of each row, so the same record cannot be in both train and test.
    return cars.drop_duplicates().reset_index(drop=True)


def split_cars(cars):
    """Return X_train, X_test, price_train, price_test (75% / 25%)."""
    return train_test_split(cars[FEATURES], cars[TARGET], test_size=0.25, random_state=SEED)


def band_limits(price_train):
    """Return the two prices that cut the training cars into three similar-sized groups."""
    low, high = price_train.quantile([1 / 3, 2 / 3])
    return float(low), float(high)


def to_bands(prices, limits):
    """Turn prices into Budget, Mid-range or Premium. A price on a limit goes to the lower band."""
    low, high = limits
    bands = pd.cut(prices, bins=[-np.inf, low, high, np.inf], labels=LABELS)
    return bands.astype(str)
