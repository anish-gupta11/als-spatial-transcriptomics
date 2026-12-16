"""
Phase 3 - Assemble the combined spot x gene dataset.

For every section in the manifest: load its genes x spots count matrix,
transpose to spots x genes, attach the pathologist grey/white matter label
(matched to each spot by its array coordinate) and the section-level
metadata (disease label, disease stage, sex), then stack every section's
spots into one big sparse matrix over the union of all genes seen anywhere
in the cohort (a gene absent from one section's file is a true structural
zero, not a missing measurement - same reference genome/pipeline throughout).

We use the pathologist annotation (not our own Phase 2 image segmentation)
as the compartment ground truth for downstream modelling: it is
spot-resolved gold-standard data already present in the source files, and
is more reliable than the approximate image-to-array registration in
Phase 2, which had no fiducial file to calibrate against and is reported
there purely as a validated methodological demonstration.

Outputs (data/processed/):
  spot_expression.npz      - sparse (n_spots x n_genes) raw counts
  spot_metadata.csv        - one row per spot: section, disease_label,
                              disease_stage, sex, region, total_counts, n_genes
  gene_names.npy           - column labels for spot_expression.npz
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from utils import DATA_PROCESSED, GREY_MATTER_DOMAINS, WHITE_MATTER_DOMAINS

ROUND_DECIMALS = 3
MIN_TOTAL_COUNTS = 200   # drop very low-depth / background spots
MIN_SPOT_FRACTION_PER_GENE = 0.01  # drop genes detected in <1% of surviving spots


def read_gene_index(path):
    genes = []
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            genes.append(line.split("\t", 1)[0])
    return genes


def load_count_matrix(path):
    df = pd.read_csv(path, sep="\t", index_col=0)
    return df.T  # -> spots x genes, index = "x_y" coordinate strings


def region_from_annotation(ann_path):
    ann = pd.read_csv(ann_path, sep="\t")
    grey_cols = [c for c in GREY_MATTER_DOMAINS if c in ann.columns]
    white_cols = [c for c in WHITE_MATTER_DOMAINS if c in ann.columns]
    is_grey = ann[grey_cols].sum(axis=1) > 0
    is_white = ann[white_cols].sum(axis=1) > 0
    region = np.select([is_grey, is_white], ["grey", "white"], default="undefined")
    key = list(zip(ann["xPos"].round(ROUND_DECIMALS), ann["yPos"].round(ROUND_DECIMALS)))
    return dict(zip(key, region))


def main():
    manifest = pd.read_csv(DATA_PROCESSED / "manifest.csv")
    print(f"Building dataset from {len(manifest)} sections...")

    print("Pass 1/2: scanning gene vocabulary across all sections...")
    gene_union = set()
    for i, row in enumerate(manifest.itertuples(), 1):
        gene_union.update(read_gene_index(row.count_matrix_path))
        if i % 50 == 0:
            print(f"  scanned {i}/{len(manifest)} files, vocabulary so far: {len(gene_union)} genes")
    gene_list = sorted(gene_union)
    gene_to_col = {g: j for j, g in enumerate(gene_list)}
    n_genes = len(gene_list)
    print(f"Total gene vocabulary (union across cohort): {n_genes}")

    print("Pass 2/2: loading + stacking spot x gene blocks...")
    blocks, meta_rows = [], []
    for i, row in enumerate(manifest.itertuples(), 1):
        mat = load_count_matrix(row.count_matrix_path)  # spots x genes(section-local)
        region_map = region_from_annotation(row.annotation_path)

        col_idx = np.fromiter((gene_to_col[g] for g in mat.columns), dtype=np.int64, count=mat.shape[1])
        block = sp.csr_matrix(mat.values.astype(np.float32))
        block_full = sp.csr_matrix((block.data, col_idx[block.indices], block.indptr), shape=(mat.shape[0], n_genes))
        blocks.append(block_full)

        for coord_str in mat.index:
            x_str, y_str = coord_str.split("_")
            key = (round(float(x_str), ROUND_DECIMALS), round(float(y_str), ROUND_DECIMALS))
            meta_rows.append({
                "spot_id": f"{row.sample_name}::{coord_str}",
                "section": row.sample_name,
                "disease_label": row.disease_label,
                "disease_stage": row.disease_stage,
                "sex": row.sex,
                "region": region_map.get(key, "undefined"),
            })
        if i % 50 == 0:
            print(f"  processed {i}/{len(manifest)} sections, spots so far: {sum(b.shape[0] for b in blocks)}")

    X = sp.vstack(blocks, format="csr")
    meta = pd.DataFrame(meta_rows)
    meta["total_counts"] = np.asarray(X.sum(axis=1)).ravel()
    meta["n_genes_detected"] = np.asarray((X > 0).sum(axis=1)).ravel()

    print(f"\nRaw assembled matrix: {X.shape[0]} spots x {X.shape[1]} genes "
          f"(sparsity={100 * (1 - X.nnz / (X.shape[0] * X.shape[1])):.2f}%)")
    print("Region breakdown (pre-QC):")
    print(meta["region"].value_counts())
    print("Disease label breakdown (pre-QC):")
    print(meta["disease_label"].value_counts())

    # QC filtering
    keep_spots = meta["total_counts"] >= MIN_TOTAL_COUNTS
    print(f"\nQC: dropping {(~keep_spots).sum()} spots with < {MIN_TOTAL_COUNTS} total counts")
    X = X[keep_spots.values]
    meta = meta.loc[keep_spots].reset_index(drop=True)

    gene_spot_fraction = np.asarray((X > 0).sum(axis=0)).ravel() / X.shape[0]
    keep_genes = gene_spot_fraction >= MIN_SPOT_FRACTION_PER_GENE
    print(f"QC: dropping {(~keep_genes).sum()} genes detected in < {MIN_SPOT_FRACTION_PER_GENE:.0%} of surviving spots")
    X = X[:, keep_genes]
    gene_list = [g for g, k in zip(gene_list, keep_genes) if k]

    print(f"\nFinal dataset: {X.shape[0]} spots x {X.shape[1]} genes")
    print("Region breakdown (post-QC):")
    print(meta["region"].value_counts())
    print("Disease label x region:")
    print(meta.groupby(["disease_label", "region"]).size().unstack(fill_value=0))
    print(f"Sections represented: {meta['section'].nunique()}")

    sp.save_npz(DATA_PROCESSED / "spot_expression.npz", X)
    meta.to_csv(DATA_PROCESSED / "spot_metadata.csv", index=False)
    np.save(DATA_PROCESSED / "gene_names.npy", np.array(gene_list))
    print(f"\nSaved -> {DATA_PROCESSED / 'spot_expression.npz'}, spot_metadata.csv, gene_names.npy")


if __name__ == "__main__":
    main()
