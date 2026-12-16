"""
Phase 4 - Preprocessing and dimensionality reduction.

CP10K + log1p normalization -> top highly-variable genes -> z-scaling ->
PCA (50 PCs) -> UMAP (2D, for visualization only). Reducing ~22,000 raw /
12,500 QC'd genes to a compact PCA basis is the core "dimensionality
reduction" step the project calls for, feeding both the classifiers in
Phase 5 and the DE analysis in Phase 6.
"""
import matplotlib
matplotlib.use("Agg")  # headless backend

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import umap

from utils import DATA_PROCESSED, FIGURES, MODELS

N_HVG = 2000
N_PCS = 50
TARGET_SUM = 1e4


def main():
    X = sp.load_npz(DATA_PROCESSED / "spot_expression.npz")
    meta = pd.read_csv(DATA_PROCESSED / "spot_metadata.csv")
    gene_names = np.load(DATA_PROCESSED / "gene_names.npy", allow_pickle=True)
    print(f"Loaded {X.shape[0]} spots x {X.shape[1]} genes")

    # CP10K + log1p normalization
    totals = np.asarray(X.sum(axis=1)).ravel()
    totals[totals == 0] = 1
    size_factors = TARGET_SUM / totals
    X_norm = X.multiply(size_factors[:, None]).tocsr()
    X_norm.data = np.log1p(X_norm.data)
    print("Normalized (CP10K + log1p)")

    # Highly variable genes: rank by variance of log-normalized expression
    mean = np.asarray(X_norm.mean(axis=0)).ravel()
    mean_sq = np.asarray(X_norm.multiply(X_norm).mean(axis=0)).ravel()
    var = mean_sq - mean ** 2
    hvg_idx = np.argsort(var)[::-1][:N_HVG]
    hvg_idx.sort()
    hvg_genes = gene_names[hvg_idx]
    X_hvg = np.asarray(X_norm[:, hvg_idx].todense())
    print(f"Selected top {N_HVG} highly-variable genes")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_hvg)
    X_scaled = np.clip(X_scaled, -10, 10)  # standard scanpy-style clipping

    pca = PCA(n_components=N_PCS, random_state=0)
    X_pca = pca.fit_transform(X_scaled)
    print(f"PCA: {N_PCS} components explain {pca.explained_variance_ratio_.sum():.1%} of HVG variance")

    reducer = umap.UMAP(n_components=2, random_state=0)
    X_umap = reducer.fit_transform(X_pca)
    print("UMAP embedding computed")

    np.save(DATA_PROCESSED / "X_pca.npy", X_pca)
    np.save(DATA_PROCESSED / "X_umap.npy", X_umap)
    np.save(DATA_PROCESSED / "hvg_genes.npy", hvg_genes)
    joblib.dump({"scaler": scaler, "pca": pca, "hvg_idx": hvg_idx}, MODELS / "preprocessing_pipeline.joblib")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, hue, title in zip(
        axes, ["disease_label", "region", "disease_stage"],
        ["Disease status", "Anatomical region", "Disease stage"],
    ):
        sns.scatterplot(x=X_umap[:, 0], y=X_umap[:, 1], hue=meta[hue], s=4, alpha=0.5, ax=ax, linewidth=0)
        ax.set_title(f"UMAP colored by {title}")
        ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
        ax.legend(markerscale=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES / "umap_overview.png", dpi=130)
    plt.close(fig)

    plt.figure(figsize=(6, 4))
    plt.plot(np.cumsum(pca.explained_variance_ratio_), marker="o", ms=3)
    plt.xlabel("Number of PCs"); plt.ylabel("Cumulative explained variance")
    plt.title("PCA explained variance")
    plt.tight_layout()
    plt.savefig(FIGURES / "pca_variance.png", dpi=130)
    plt.close()

    print(f"\nSaved PCA/UMAP arrays -> {DATA_PROCESSED}")
    print(f"Saved figures -> {FIGURES / 'umap_overview.png'}, pca_variance.png")


if __name__ == "__main__":
    main()
