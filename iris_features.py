import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]


class IrisFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive area and aspect-ratio features from the four raw Iris measurements.

    add_features=True  -> returns the 4 raw columns + 4 engineered columns (8 features)
    add_features=False -> returns only the 4 raw columns (lets GridSearchCV test whether the new features help)
    """

    def __init__(self, add_features=True):
        self.add_features = add_features

    def fit(self, X, y=None):
        return self  # stateless: nothing is learned from the data, so there is nothing to leak

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            out = X[FEATURE_COLUMNS].copy()
        else:
            out = pd.DataFrame(X, columns=FEATURE_COLUMNS)

        if self.add_features:
            out["petal_area"] = out["petal length (cm)"] * out["petal width (cm)"]
            out["sepal_area"] = out["sepal length (cm)"] * out["sepal width (cm)"]
            out["petal_aspect_ratio"] = out["petal length (cm)"] / np.clip(out["petal width (cm)"], 1e-6, None)
            out["sepal_aspect_ratio"] = out["sepal length (cm)"] / np.clip(out["sepal width (cm)"], 1e-6, None)
        return out