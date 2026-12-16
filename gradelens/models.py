"""Compare models, with every preprocessing step fitted inside each fold."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RepeatedKFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import LEVELS, NUMERIC

MODELS = {
    "Always the mean": DummyRegressor(),
    "KNN (k=5)": KNeighborsRegressor(5),
    "Random forest": RandomForestRegressor(100, random_state=0, n_jobs=-1),
    "Linear regression": LinearRegression(),
}
SCORES = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}


def pipeline(model) -> Pipeline:
    categories = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(drop="first"))
    return Pipeline([
        ("columns", ColumnTransformer([("numbers", StandardScaler(), NUMERIC), ("categories", categories, list(LEVELS))])),
        ("model", model),
    ])


def compare(x: pd.DataFrame, y: pd.Series, repeats: int = 2) -> pd.DataFrame:
    folds = RepeatedKFold(n_splits=5, n_repeats=repeats, random_state=0)
    rows = {}
    for name, model in MODELS.items():
        result = cross_validate(pipeline(model), x, y, cv=folds, scoring=SCORES)
        rows[name] = {score: abs(result[f"test_{score}"].mean()) if score != "r2" else result["test_r2"].mean()
                      for score in SCORES}
    return pd.DataFrame(rows).T
