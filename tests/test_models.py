import pandas as pd
import pytest

from used_car_prices.data import FEATURES, LABELS, band_limits, load_cars, split_cars, to_bands
from used_car_prices.models import band_models, price_models
from used_car_prices.predict import predict_car


@pytest.fixture(scope="module")
def data():
    X_train, X_test, price_train, price_test = split_cars(load_cars())
    limits = band_limits(price_train)
    return X_train, X_test, price_train, price_test, limits


@pytest.fixture(scope="module")
def bundle(data):
    X_train, _, price_train, _, limits = data
    return {
        "band_model": band_models()["SVM (tuned)"].fit(X_train, to_bands(price_train, limits)),
        "price_model": price_models()["Linear regression (log price)"].fit(X_train, price_train),
    }


def test_svm_is_much_better_than_the_baseline(data, bundle):
    X_train, X_test, price_train, price_test, limits = data
    y_train, y_test = to_bands(price_train, limits), to_bands(price_test, limits)
    baseline = band_models()["Baseline (most common band)"].fit(X_train, y_train)
    assert bundle["band_model"].score(X_test, y_test) > baseline.score(X_test, y_test) + 0.2


def test_log_price_model_never_predicts_a_negative_price(data, bundle):
    assert (bundle["price_model"].predict(data[1]) > 0).all()


def test_an_unknown_brand_does_not_crash(bundle):
    car = pd.DataFrame([["NewBrand", 50000, "Petrol", "First Owner"]], columns=FEATURES)
    assert bundle["band_model"].predict(car)[0] in LABELS


def test_predict_car(bundle):
    old = predict_car(bundle, "Maruti", 150000, "Petrol", "Third Owner")
    luxury = predict_car(bundle, "BMW", 10000, "Diesel", "First Owner")
    assert (old["band"], luxury["band"]) == ("Budget", "Premium")
    assert old["price"] < luxury["price"]


def test_predict_car_refuses_zero_kilometers(bundle):
    with pytest.raises(ValueError, match="Kilometers"):
        predict_car(bundle, "Maruti", 0, "Petrol", "First Owner")
