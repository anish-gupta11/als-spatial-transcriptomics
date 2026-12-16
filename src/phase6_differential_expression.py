"""
Phase 6 - Differential expression / marker-gene analysis.

For each anatomical region (grey matter, white matter) independently, tests
every QC'd gene for ALS-vs-healthy differential expression on CP10K+log1p
normalized values with a vectorized Welch's t-test (fast, and the standard
quick-DE approach used in tools like scanpy), then Benjamini-Hochberg
corrects across genes. Effect size is the difference of group means in
log1p space (an approximate log2 fold change).

Cross-checks the resulting marker genes against a short list of glial/
neuroinflammatory genes reported as ALS-associated in Maniatis et al. 2019
(Gfap, C1qa/b/c, Trem2, Cd68, B2m, Chit1) as a sanity check that the
pipeline recovers biologically plausible signal instead of noise.
"""
import matplotlib
matplotlib.use("Agg")  # headless backend

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.stats as stats
import matplotlib.pyplot as plt

from utils import DATA_PROCESSED, FIGURES, TABLES

TARGET_SUM = 1e4
FDR_ALPHA = 0.05
TOP_N_REPORT = 25

KNOWN_ALS_MARKERS = ["Gfap", "C1qa", "C1qb", "C1qc", "Trem2", "Cd68", "B2m", "Chit1", "Cd44", "Lyz2"]


def normalize(X):
    totals = np.asarray(X.sum(axis=1)).ravel()
    totals[totals == 0] = 1
    size_factors = TARGET_SUM / totals
    X_norm = X.multiply(size_factors[:, None]).tocsr()
    X_norm.data = np.log1p(X_norm.data)
    return X_norm


def benjamini_hochberg(pvals):
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    padj = np.empty(n)
    padj[order] = np.clip(ranked, 0, 1)
    return padj


def welch_t_test_by_gene(X_norm, mask_a, mask_b):
    """Vectorized Welch's t-test across every gene column at once."""
    Xa, Xb = X_norm[mask_a], X_norm[mask_b]
    na, nb = Xa.shape[0], Xb.shape[0]

    mean_a = np.asarray(Xa.mean(axis=0)).ravel()
    mean_b = np.asarray(Xb.mean(axis=0)).ravel()
    var_a = np.asarray(Xa.multiply(Xa).mean(axis=0)).ravel() - mean_a ** 2
    var_b = np.asarray(Xb.multiply(Xb).mean(axis=0)).ravel() - mean_b ** 2
    var_a, var_b = np.maximum(var_a, 1e-12), np.maximum(var_b, 1e-12)

    se = np.sqrt(var_a / na + var_b / nb)
    t_stat = (mean_a - mean_b) / se
    df = (var_a / na + var_b / nb) ** 2 / (
        (var_a / na) ** 2 / (na - 1) + (var_b / nb) ** 2 / (nb - 1)
    )
    pvals = 2 * stats.t.sf(np.abs(t_stat), df)
    log2fc = (mean_a - mean_b) / np.log(2)
    return pd.DataFrame({"mean_ALS": mean_a, "mean_Healthy": mean_b, "log2fc_ALS_vs_Healthy": log2fc,
                          "t_stat": t_stat, "p_value": pvals})


def analyze_region(gene_names, X_norm, meta, region_name, region_mask):
    sub_idx = np.where(region_mask.values)[0]
    sub_meta = meta.iloc[sub_idx]
    is_als = (sub_meta["disease_label"] == "ALS").values
    X_sub = X_norm[sub_idx]

    print(f"\n=== {region_name}: {is_als.sum()} ALS spots vs {(~is_als).sum()} Healthy spots ===")
    de = welch_t_test_by_gene(X_sub, is_als, ~is_als)
    de.insert(0, "gene", gene_names)
    de["p_adj"] = benjamini_hochberg(de["p_value"].values)
    de["region"] = region_name
    de = de.sort_values("p_value")

    sig = de[de["p_adj"] < FDR_ALPHA]
    print(f"  {len(sig)} / {len(de)} genes significant at FDR<{FDR_ALPHA}")

    up = sig[sig["log2fc_ALS_vs_Healthy"] > 0].sort_values("log2fc_ALS_vs_Healthy", ascending=False)
    down = sig[sig["log2fc_ALS_vs_Healthy"] < 0].sort_values("log2fc_ALS_vs_Healthy")
    print(f"  Top upregulated in ALS: {', '.join(up['gene'].head(10))}")
    print(f"  Top downregulated in ALS: {', '.join(down['gene'].head(10))}")

    hits = sig[sig["gene"].isin(KNOWN_ALS_MARKERS)][["gene", "log2fc_ALS_vs_Healthy", "p_adj"]]
    if len(hits):
        print(f"  Known ALS/neuroinflammation markers recovered as significant:\n{hits.to_string(index=False)}")
    else:
        print("  None of the reference marker genes reached significance here.")

    sod1_hit = sig[sig["gene"] == "Sod1"]
    if len(sod1_hit):
        print("  Note: 'Sod1' itself is also elevated - expected, since SOD1-G93A mice carry an "
              "overexpressed transgene; this is a positive-control artifact of the mouse model, not a "
              "novel disease finding, and is excluded from the reported marker highlights.")

    # Volcano plot
    plt.figure(figsize=(6, 5))
    neg_log_p = -np.log10(de["p_adj"].clip(lower=1e-300))
    colors = np.where(de["p_adj"] >= FDR_ALPHA, "grey",
                       np.where(de["log2fc_ALS_vs_Healthy"] > 0, "crimson", "steelblue"))
    plt.scatter(de["log2fc_ALS_vs_Healthy"], neg_log_p, s=4, c=colors, alpha=0.5, linewidths=0)
    for _, row in pd.concat([up.head(8), down.head(8)]).iterrows():
        plt.annotate(row["gene"], (row["log2fc_ALS_vs_Healthy"], -np.log10(max(row["p_adj"], 1e-300))),
                     fontsize=7)
    plt.axhline(-np.log10(FDR_ALPHA), color="black", linestyle="--", linewidth=0.7)
    plt.xlabel("log2 fold change (ALS vs Healthy)")
    plt.ylabel("-log10(FDR-adjusted p-value)")
    plt.title(f"Differential expression - {region_name}")
    plt.tight_layout()
    plt.savefig(FIGURES / f"volcano_{region_name}.png", dpi=130)
    plt.close()

    return de


def main():
    X = sp.load_npz(DATA_PROCESSED / "spot_expression.npz")
    meta = pd.read_csv(DATA_PROCESSED / "spot_metadata.csv")
    gene_names = np.load(DATA_PROCESSED / "gene_names.npy", allow_pickle=True)
    X_norm = normalize(X)
    print(f"Loaded {X.shape[0]} spots x {X.shape[1]} genes; running per-region DE (ALS vs Healthy)")

    all_de = []
    for region_name in ["grey", "white"]:
        de = analyze_region(gene_names, X_norm, meta, region_name, meta["region"] == region_name)
        all_de.append(de)

    de_all = pd.concat(all_de, ignore_index=True)
    de_all.to_csv(TABLES / "differential_expression_full.csv", index=False)

    # Take the top-N most significant UP and top-N most significant DOWN genes
    # per region separately, so a strong one-sided signal (e.g. the glial
    # activation response) can't crowd the other direction out of the table.
    # Sod1 is excluded from the marker table: SOD1-G93A mice carry an
    # overexpressed human SOD1 transgene, so it trivially reads as "up in
    # ALS" as an artifact of the model rather than a novel finding.
    sig = de_all[(de_all["p_adj"] < FDR_ALPHA) & (de_all["gene"] != "Sod1")]
    half = TOP_N_REPORT // 2
    top_up = sig[sig["log2fc_ALS_vs_Healthy"] > 0].sort_values("p_value").groupby("region").head(half)
    top_down = sig[sig["log2fc_ALS_vs_Healthy"] < 0].sort_values("p_value").groupby("region").head(half)
    top_table = pd.concat([top_up, top_down]).sort_values(["region", "p_value"])
    top_table.to_csv(TABLES / "differential_expression_top_markers.csv", index=False)

    print(f"\nSaved full DE results -> {TABLES / 'differential_expression_full.csv'}")
    print(f"Saved top-{TOP_N_REPORT}-per-region marker table -> {TABLES / 'differential_expression_top_markers.csv'}")
    print(f"Saved volcano plots -> {FIGURES}")


if __name__ == "__main__":
    main()
