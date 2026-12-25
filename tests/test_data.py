import pandas as pd
import pytest

from used_car_prices.data import FEATURES, band_limits, load_cars, split_cars, to_bands


def write_csv(path, rows):
    pd.DataFrame(rows, columns=FEATURES + ["selling_price"]).to_csv(path, index=False)
    return path


def test_load_cars_removes_duplicates_spaces_and_bad_rows(tmp_path):
    path = write_csv(tmp_path / "cars.csv", [
        ["Honda", 1000, "Petrol", "First Owner", 200000],
        [" Honda ", 1000, "Petrol", "First Owner", 200000],  # same car after removing spaces
        ["Honda", 0, "Petrol", "First Owner", 200000],       # impossible mileage
        ["Honda", 1000, "Petrol", "First Owner", -5],        # impossible price
    ])
    cars = load_cars(path)
    assert len(cars) == 1
    assert cars.loc[0, "brand"] == "Honda"


def test_load_cars_reports_missing_columns(tmp_path):
    path = tmp_path / "cars.csv"
    pd.DataFrame({"brand": ["Honda"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="km_driven"):
        load_cars(path)


def test_real_data_has_the_expected_size():
    cars = load_cars()
    assert len(cars) == 6450
    X_train, X_test, _, _ = split_cars(cars)
    assert (len(X_train), len(X_test)) == (4837, 1613)
    assert set(X_train.index).isdisjoint(X_test.index)


def test_price_is_never_a_model_input():
    X_train, _, _, _ = split_cars(load_cars())
    assert "selling_price" not in X_train.columns


def test_a_price_on_the_limit_goes_to_the_lower_band():
    bands = to_bands(pd.Series([100, 300, 301, 550, 551]), limits=(300, 550))
    assert bands.tolist() == ["Budget", "Budget", "Mid-range", "Mid-range", "Premium"]


def test_band_limits_cut_prices_into_thirds():
    assert band_limits(pd.Series([1, 2, 3, 4])) == (2.0, 3.0)
