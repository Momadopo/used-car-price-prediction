"""Train and compare every model, then save the results.

Run from the project folder:  python -m used_car_prices.train
"""
import json

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, cross_val_score

from . import figures
from .data import LABELS, ROOT, SEED, band_limits, load_cars, split_cars, to_bands
from .models import band_models, price_models

MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"


def compare_band_models(X_train, y_train, X_test, y_test):
    """Score each classifier with cross-validation on the training set, and once on the test set."""
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
    results, fitted = {}, {}
    for name, model in band_models().items():
        cv = cross_val_score(model, X_train, y_train, cv=folds, n_jobs=-1)
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        results[name] = {
            "cv_accuracy": cv.mean(),
            "cv_std": cv.std(),
            "train_accuracy": model.score(X_train, y_train),
            "test_accuracy": accuracy_score(y_test, predicted),
            "test_f1_macro": f1_score(y_test, predicted, average="macro"),
        }
        fitted[name] = model
    return results, fitted


def compare_price_models(X_train, price_train, X_test, price_test):
    """Score each regressor in the same way."""
    folds = RepeatedKFold(n_splits=5, n_repeats=2, random_state=SEED)
    results, fitted = {}, {}
    for name, model in price_models().items():
        cv = -cross_val_score(model, X_train, price_train, cv=folds, n_jobs=-1,
                              scoring="neg_mean_absolute_error")
        model.fit(X_train, price_train)
        predicted = model.predict(X_test)
        results[name] = {
            "cv_mae": cv.mean(),
            "cv_std": cv.std(),
            "test_mae": mean_absolute_error(price_test, predicted),
            "test_rmse": root_mean_squared_error(price_test, predicted),
            "test_r2": r2_score(price_test, predicted),
            "negative_predictions": int((predicted < 0).sum()),
        }
        fitted[name] = model
    return results, fitted


def analyse_errors(X_test, y_test, predicted):
    """Describe the mistakes of the chosen classifier."""
    matrix = confusion_matrix(y_test, predicted, labels=LABELS)
    wrong = int(matrix.sum() - np.trace(matrix))
    correct = np.asarray(y_test == predicted)
    by_owner = X_test.assign(correct=correct).groupby("owner")["correct"].agg(["mean", "size"])
    return {
        "confusion_matrix": matrix.tolist(),
        "recall": dict(zip(LABELS, (matrix.diagonal() / matrix.sum(axis=1)).tolist())),
        "wrong": wrong,
        "wrong_by_two_bands": int(matrix[0, 2] + matrix[2, 0]),
        "accuracy_by_owner": {
            owner: {"accuracy": row["mean"], "cars": int(row["size"])}
            for owner, row in by_owner.iterrows()
        },
    }


def train():
    """Run the whole experiment. Return the saved model bundle and the metrics."""
    cars = load_cars()
    X_train, X_test, price_train, price_test = split_cars(cars)
    limits = band_limits(price_train)
    y_train, y_test = to_bands(price_train, limits), to_bands(price_test, limits)

    band_results, band_fitted = compare_band_models(X_train, y_train, X_test, y_test)
    price_results, price_fitted = compare_price_models(X_train, price_train, X_test, price_test)

    # Choose with cross-validation, never with the test set.
    best_band = max(band_results, key=lambda name: band_results[name]["cv_accuracy"])
    best_price = min(price_results, key=lambda name: price_results[name]["cv_mae"])
    predicted_bands = band_fitted[best_band].predict(X_test)
    predicted_prices = price_fitted[best_price].predict(X_test)

    # Typical relative error on the test set, shown to the user next to each estimate.
    typical_error = float(np.median(np.abs(predicted_prices - price_test) / price_test))

    metrics = {
        "rows": {"clean": len(cars), "train": len(X_train), "test": len(X_test)},
        "band_limits": limits,
        "chosen": {"band": best_band, "price": best_price},
        "band_models": band_results,
        "price_models": price_results,
        "typical_price_error": typical_error,
        "errors": analyse_errors(X_test, y_test, predicted_bands),
    }
    bundle = {
        "band_model": band_fitted[best_band],
        "price_model": price_fitted[best_price],
        "limits": limits,
        "typical_error": typical_error,
    }
    plots = {
        "price_distribution": figures.price_distribution(cars, limits),
        "model_comparison": figures.model_comparison(band_results),
        "confusion_matrix": figures.confusion(metrics["errors"]["confusion_matrix"], best_band),
        "actual_vs_predicted": figures.actual_vs_predicted(price_test, predicted_prices),
    }
    return bundle, metrics, plots


def main():
    bundle, metrics, plots = train()

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    METRICS_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    figures.save_all(plots, ROOT / "reports" / "figures")

    print(f"{'Price band model':32}{'CV accuracy':>16}{'Test':>9}")
    for name, r in metrics["band_models"].items():
        cv = f"{r['cv_accuracy']:.1%} ± {r['cv_std']:.1%}"
        print(f"{name:32}{cv:>16}{r['test_accuracy']:>9.1%}")
    print(f"\n{'Price model':32}{'CV error (MAE)':>20}{'Test MAE':>11}{'Test R2':>9}")
    for name, r in metrics["price_models"].items():
        cv = f"{r['cv_mae']:,.0f} ± {r['cv_std']:,.0f}"
        print(f"{name:32}{cv:>20}{r['test_mae']:>11,.0f}{r['test_r2']:>9.3f}")
    print(f"\nChosen: {metrics['chosen']['band']} and {metrics['chosen']['price']}")


if __name__ == "__main__":
    main()
