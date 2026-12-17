"""Explain the trusted, local A5-1 Random Forest on the original holdout."""
import argparse
import hashlib
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

from analysis_clustering import FEATURES, SEED, save_json


def save_figure(path):
    plt.gcf().savefig(path, dpi=145, bbox_inches="tight")
    plt.close(plt.gcf())


def run(data_path, model_path, output):
    frame = pd.read_csv(data_path)
    _, test = train_test_split(frame[FEATURES], test_size=.2, stratify=frame["is_overdue"], random_state=SEED)
    test = test.sort_index()
    # A pickle can execute code. Only use the artifact you generated in A5-1.
    with model_path.open("rb") as stream:
        model = pickle.load(stream)
    preprocess = model.named_steps["preprocess"]
    estimator = model.named_steps["model"]
    names = list(preprocess.get_feature_names_out())
    values = preprocess.transform(test)
    positive = int(np.flatnonzero(estimator.classes_ == 1)[0])
    probability = model.predict_proba(test)[:, positive]
    explanation = shap.TreeExplainer(estimator)(values)[:, :, positive]
    # SHAP sees standardized inputs. Report the same contributions with original values for display.
    explanation = shap.Explanation(values=explanation.values, base_values=explanation.base_values,
                                   data=test[names].to_numpy(), feature_names=names)
    error = np.max(np.abs(explanation.base_values + explanation.values.sum(axis=1) - probability))
    if error > 1e-6:
        raise RuntimeError(f"SHAP additivity check failed: {error}")
    output.mkdir(parents=True, exist_ok=True)

    shap.plots.beeswarm(explanation, show=False)
    save_figure(output / "shap_summary.png")
    means = np.mean(np.abs(explanation.values), axis=0)
    ranking = np.argsort(-means)
    focus = [names[index] for index in ranking[:2]]
    if "debt_ratio" not in focus:
        focus.append("debt_ratio")
    else:
        focus.append("credit_card_count")
    for feature in focus:
        shap.plots.scatter(explanation[:, feature], show=False, hist=False)
        save_figure(output / f"dependence_{feature}.png")

    cases = []
    for label, pool, quantile in (
        ("low_risk", np.flatnonzero(probability < .5), .1),
        ("high_risk", np.flatnonzero(probability >= .5), .9),
    ):
        if not len(pool):
            raise ValueError(f"No {label} examples found.")
        target = np.quantile(probability[pool], quantile)
        row = pool[np.argmin(np.abs(probability[pool] - target))]
        shap.plots.waterfall(explanation[row], show=False)
        save_figure(output / f"waterfall_{label}.png")
        cases.append({"case": label, "synthetic_row": int(test.index[row]), "probability": float(probability[row]),
                      "baseline": float(explanation.base_values[row]), "values": test.iloc[row][names].to_dict(),
                      "contributions": dict(zip(names, explanation.values[row].tolist()))})
    trends = {}
    for feature in focus:
        value = test[feature].to_numpy()
        lower, upper = np.quantile(value, [.25, .75])
        contribution = explanation[:, feature].values
        trends[feature] = {"lower_quartile": float(lower), "upper_quartile": float(upper),
                           "lower_mean": float(contribution[value <= lower].mean()),
                           "upper_mean": float(contribution[value >= upper].mean())}
    save_json(output / "shap_metrics.json", {
        "input_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "holdout_rows": len(test), "max_additivity_error": float(error),
        "importance": {names[i]: float(means[i]) for i in ranking},
        "cases": cases, "trends": trends,
    })
    print(f"{len(test):,} holdout rows; max SHAP additivity error {error:.3e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("../codyssey2026-A5-1/finance_data.csv"))
    parser.add_argument("--model", type=Path, default=Path("../codyssey2026-A5-1/outputs/overdue_model.pkl"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    run(args.data, args.model, args.output)
