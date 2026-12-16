"""Run everything: python -m gradelens data/students.csv"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from .data import encode, load
from .formula import BOOSTED, recover
from .models import compare

INK, MUTED, GRID, BLUE, ORANGE, SURFACE = "#1a1a19", "#6b6a64", "#e4e3dd", "#2a78d6", "#eb6834", "#fcfcfb"


def analyse(x, y):
    models = compare(x, y)

    # The formula needs every column, so rows with a missing value are left out.
    features = encode(x).dropna()
    scores = y[features.index]
    train, test, y_train, y_test = train_test_split(features, scores, test_size=0.2, random_state=42)
    formula = recover(train, y_train)
    predicted = formula.predict(test)
    miss = (y_test - predicted).to_numpy()
    normal = miss <= BOOSTED

    boosted = (scores - formula.predict(features)) > BOOSTED
    folds = StratifiedKFold(10, shuffle=True, random_state=0)
    forest = RandomForestClassifier(500, min_samples_leaf=20, random_state=0, n_jobs=-1)
    chance = cross_val_predict(forest, features, boosted, cv=folds, method="predict_proba")[:, 1]

    result = {
        "students": len(x),
        "models_cv": models.round(3).to_dict("index"),
        "formula": {"constant": formula.constant, "weights": formula.weights.to_dict()},
        "formula_on_test": {
            "students": len(test),
            "exact": round(float((miss == 0).mean()), 3),
            "within_1": round(float((np.abs(miss) <= 1).mean()), 3),
            "r2": round(r2_score(y_test, predicted), 3),
            "r2_without_boosted": round(r2_score(y_test[normal], predicted[normal]), 3),
            "boosted": int((~normal).sum()),
            "boosted_share_of_squared_error": round(float((miss[~normal] ** 2).sum() / (miss**2).sum()), 3),
        },
        "boosted_students": {
            "count": int(boosted.sum()),
            "smallest_gap": int((scores - formula.predict(features))[boosted].min()),
            "largest_gap": int((scores - formula.predict(features))[boosted].max()),
            "auc_predicting_them": round(roc_auc_score(boosted, chance), 3),
        },
    }
    return result, y_test.to_numpy(), predicted, normal


def plot(actual, predicted, normal, path):
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": GRID})
    fig, ax = plt.subplots(figsize=(7.5, 5.2), facecolor=SURFACE, layout="constrained")
    ax.set_facecolor(SURFACE)
    ends = [55, 102]
    ax.plot(ends, ends, color=MUTED, lw=1, zorder=1)
    ax.scatter(predicted[normal], actual[normal], s=36, color=BLUE, edgecolor=SURFACE, lw=0.8,
               label=f"Explained by the formula ({normal.sum():,})")
    ax.scatter(predicted[~normal], actual[~normal], s=64, marker="D", color=ORANGE, edgecolor=SURFACE, lw=0.8,
               label=f"Unexplained bonus ({(~normal).sum()})")
    ax.set(xlabel="Score from the recovered formula", ylabel="Actual exam score")
    ax.set_title("One formula gives nearly every unseen student's score", loc="left", fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(path, dpi=150)


def main():
    out = Path("results")
    out.mkdir(exist_ok=True)
    result, *points = analyse(*load(sys.argv[1] if len(sys.argv) > 1 else "data/students.csv"))
    text = json.dumps(result, indent=2)
    (out / "results.json").write_text(text + "\n", encoding="utf-8")
    plot(*points, out / "formula.png")
    print(text)


if __name__ == "__main__":
    main()
