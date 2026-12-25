"""Demo page. Run from the project folder:  streamlit run app.py"""
import joblib
import pandas as pd
import streamlit as st

from used_car_prices.data import load_cars, to_bands
from used_car_prices.predict import predict_car
from used_car_prices.train import MODEL_PATH, train

OWNERS = ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"]

st.set_page_config(page_title="Used car price estimate", page_icon="🚗")


@st.cache_data
def get_cars():
    return load_cars()


@st.cache_resource(show_spinner="Training the models for the first time...")
def get_bundle():
    """Use the saved model, or train one if it does not exist yet."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return train()[0]


cars, bundle = get_cars(), get_bundle()
low, high = bundle["limits"]

st.title("Used car price estimate")
st.write("Describe a car to see its likely price band and an estimated price.")

with st.form("car"):
    left, right = st.columns(2)
    brands = sorted(cars["brand"].unique())
    brand = left.selectbox("Brand", brands, index=brands.index("Hyundai"))
    km_driven = right.number_input("Kilometers driven", min_value=1, max_value=500_000,
                                   value=60_000, step=5_000)
    fuel = left.selectbox("Fuel", ["Petrol", "Diesel", "CNG", "LPG"])
    owner = right.selectbox("Owner", OWNERS)
    submitted = st.form_submit_button("Estimate price", type="primary")

if submitted:
    result = predict_car(bundle, brand, km_driven, fuel, owner)
    left, right = st.columns(2)
    left.metric("Price band", result["band"])
    right.metric("Estimated price", f"about {round(result['price'], -3):,.0f}")
    price_as_band = to_bands(pd.Series([result["price"]]), bundle["limits"])[0]
    if price_as_band != result["band"]:
        st.info(f"The two models disagree: this price is in the {price_as_band} band. "
                "This car is hard to place, so treat both answers with care.")
    st.caption(
        f"Budget is up to {low:,.0f}, Mid-range is up to {high:,.0f}, and Premium is above that. "
        f"On test cars, half of the estimates were wrong by more than {bundle['typical_error']:.0%}."
    )

    similar = cars[(cars["brand"] == brand) & (cars["fuel"] == fuel) & (cars["owner"] == owner)]
    if len(similar) < 20:
        st.warning(f"The data has only {len(similar)} cars like this one, so this estimate is weak.")
    else:
        q1, q3 = similar["selling_price"].quantile([0.25, 0.75])
        st.write(f"The data has {len(similar):,} cars with this brand, fuel and owner. "
                 f"Half of them sold for {q1:,.0f} to {q3:,.0f}.")

st.caption("Student project. The data has no car age or model name, so do not use this to set a real price.")
