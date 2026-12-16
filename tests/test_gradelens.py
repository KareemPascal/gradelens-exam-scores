import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from gradelens.data import LEVELS, NUMERIC, encode
from gradelens.formula import recover
from gradelens.models import pipeline


def students(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({c: rng.integers(0, 30, n) for c in NUMERIC})
    return x.assign(**{c: rng.choice(levels, n) for c, levels in LEVELS.items()})


def scores(x, bonus=0):
    f = encode(x)
    raw = 30 + 0.3 * f["Hours_Studied"] + 0.2 * f["Attendance"] + 1.0 * f["Parental_Involvement"] - 1.0 * f["Learning_Disabilities"]
    y = np.floor(raw + 0.5)
    y.iloc[:bonus] += 20
    return y


def test_levels_are_ordered_and_missing_stays_missing():
    x = students(3)
    x["Teacher_Quality"] = ["Low", "High", None]
    encoded = encode(x)["Teacher_Quality"]
    assert encoded[0] == 0 and encoded[1] == 2 and np.isnan(encoded[2])


def test_an_unknown_category_is_an_error():
    x = students(3)
    x.loc[0, "Gender"] = "male"
    with pytest.raises(ValueError, match="Gender"):
        encode(x)


def test_a_known_formula_is_recovered_despite_boosted_scores():
    x = students()
    formula = recover(encode(x), scores(x, bonus=15))
    assert formula.weights.to_dict() == {
        "Hours_Studied": 0.3, "Attendance": 0.2, "Parental_Involvement": 1.0, "Learning_Disabilities": -1.0}
    fresh = students(seed=1)
    assert (formula.predict(encode(fresh)) == scores(fresh)).mean() > 0.95


def test_each_column_enters_the_model_once():
    """The original fed every numeric column in twice, scaled and unscaled."""
    x = students()
    width = pipeline(LinearRegression()).fit(x, scores(x))["columns"].transform(x).shape[1]
    assert width == len(NUMERIC) + sum(len(levels) - 1 for levels in LEVELS.values())


def test_missing_categories_do_not_break_the_pipeline():
    x = students()
    y = scores(x)
    x.loc[:50, "Distance_from_Home"] = None
    assert np.isfinite(pipeline(LinearRegression()).fit(x, y).predict(x)).all()
