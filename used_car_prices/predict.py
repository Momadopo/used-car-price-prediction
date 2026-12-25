"""Predict one car.

Example:
    python -m used_car_prices.predict --brand Hyundai --km 60000 --fuel Petrol --owner "First Owner"
"""
import argparse

import joblib
import pandas as pd

from .data import FEATURES, load_cars
from .train import MODEL_PATH


def predict_car(bundle, brand, km_driven, fuel, owner):
    """Return the predicted band and the estimated price."""
    if km_driven <= 0:
        raise ValueError("Kilometers must be more than 0.")
    car = pd.DataFrame([[brand, km_driven, fuel, owner]], columns=FEATURES)
    return {
        "band": str(bundle["band_model"].predict(car)[0]),
        "price": float(bundle["price_model"].predict(car)[0]),
    }


def main():
    cars = load_cars()
    parser = argparse.ArgumentParser(description="Predict the price band and price of a used car.")
    parser.add_argument("--brand", required=True, choices=sorted(cars["brand"].unique()))
    parser.add_argument("--km", required=True, type=float, help="kilometers driven")
    parser.add_argument("--fuel", required=True, choices=sorted(cars["fuel"].unique()))
    parser.add_argument("--owner", required=True, choices=sorted(cars["owner"].unique()))
    args = parser.parse_args()
    if args.km <= 0:
        parser.error("--km must be more than 0")
    if not MODEL_PATH.exists():
        parser.error("no trained model yet. Run: python -m used_car_prices.train")

    bundle = joblib.load(MODEL_PATH)
    result = predict_car(bundle, args.brand, args.km, args.fuel, args.owner)
    print(f"Price band     : {result['band']}")
    print(f"Estimated price: {result['price']:,.0f} (typical error: {bundle['typical_error']:.0%})")


if __name__ == "__main__":
    main()
