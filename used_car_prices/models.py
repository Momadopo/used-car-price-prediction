"""The models that are compared. Each one is a pipeline that starts from the raw columns."""
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data import CATEGORICAL, NUMERIC, SEED


def with_preprocessing(model):
    """Encode the text columns, scale the mileage, then apply the model.

    Encoding and scaling are inside the pipeline, so they only ever learn from training rows.
    """
    preprocessing = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("mileage", StandardScaler(), NUMERIC),
    ])
    return make_pipeline(preprocessing, model)


def band_models():
    """Models that predict the price band."""
    return {
        "Baseline (most common band)": with_preprocessing(DummyClassifier(strategy="most_frequent")),
        "Decision tree": with_preprocessing(DecisionTreeClassifier(random_state=SEED)),
        "KNN (k=5)": with_preprocessing(KNeighborsClassifier(n_neighbors=5)),
        "SVM (default)": with_preprocessing(SVC(kernel="rbf")),
        # C and gamma come from the grid search in notebooks/05_svm.ipynb
        "SVM (tuned)": with_preprocessing(SVC(kernel="rbf", C=100, gamma=0.01)),
    }


def price_models():
    """Models that predict the price itself."""
    return {
        "Baseline (median price)": with_preprocessing(DummyRegressor(strategy="median")),
        "Linear regression": with_preprocessing(LinearRegression()),
        # Learning log(price) means the predicted price can never be negative.
        "Linear regression (log price)": with_preprocessing(
            TransformedTargetRegressor(LinearRegression(), func=np.log, inverse_func=np.exp)
        ),
    }
