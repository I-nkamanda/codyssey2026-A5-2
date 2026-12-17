"""Cluster unchanged A5-1 synthetic customers without using either target."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["age", "annual_income", "spending_score", "debt_ratio", "credit_card_count", "overdue_count_6m"]
SEED = 42


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(path, output):
    frame = pd.read_csv(path)[FEATURES]
    output.mkdir(parents=True, exist_ok=True)
    scaled = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit_transform(frame)
    scores, candidates = [], {}
    for k in range(2, 9):
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(scaled)
        candidates[k] = model.labels_
        scores.append({"k": k, "inertia": float(model.inertia_),
                       "silhouette": float(silhouette_score(scaled, model.labels_, sample_size=2500,
                                                            random_state=SEED))})
    best = max(scores, key=lambda row: row["silhouette"])["k"]
    labels = candidates[best]
    groups = frame.groupby(labels)
    profiles = [{"cluster": int(group), "count": int(groups.size()[group]),
                 "mean": means.to_dict(), "median": groups.median().loc[group].to_dict()}
                for group, means in groups.mean().iterrows()]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), layout="constrained")
    for ax, key in zip(axes, ("inertia", "silhouette")):
        ax.plot([row["k"] for row in scores], [row[key] for row in scores], marker="o")
        ax.axvline(best, ls=":", color="#ba5c29", label=f"Selected K={best}")
        ax.set(xlabel="Number of clusters", ylabel=key.title())
        ax.legend()
    fig.savefig(output / "cluster_selection.png", dpi=140)
    plt.close(fig)

    pca = PCA(n_components=2, random_state=SEED)
    projection = pca.fit_transform(scaled)
    fig, ax = plt.subplots(figsize=(7.8, 4.4), layout="constrained")
    for label in range(best):
        subset = projection[labels == label]
        ax.scatter(*subset.T, s=6, alpha=.35, label=f"Cluster {label}")
    ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
           ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})", title="K-means clusters in a two-axis PCA view")
    ax.legend(markerscale=2)
    fig.savefig(output / "clusters_pca.png", dpi=140)
    plt.close(fig)
    report = {"input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": len(frame),
              "features": FEATURES, "k": best, "scores": scores, "pca_variance": pca.explained_variance_ratio_.tolist(),
              "profiles": profiles}
    save_json(output / "clustering.json", report)
    print(f"{len(frame):,} rows; K={best}; output={output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("../codyssey2026-A5-1/finance_data.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    run(args.data, args.output)
