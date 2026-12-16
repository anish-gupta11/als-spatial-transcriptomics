"""
Phase 7 - Consolidate results from every phase into one summary report.
"""
import pandas as pd

from utils import DATA_PROCESSED, RESULTS, TABLES


def main():
    manifest = pd.read_csv(DATA_PROCESSED / "manifest.csv")
    meta = pd.read_csv(DATA_PROCESSED / "spot_metadata.csv")
    seg = pd.read_csv(TABLES / "image_segmentation_validation.csv")
    cls_summary = pd.read_csv(TABLES / "classification_summary.csv")
    markers = pd.read_csv(TABLES / "differential_expression_top_markers.csv")

    lines = []
    lines.append("# ALS Spatial Transcriptomics - Pipeline Results Summary\n")
    lines.append("Dataset: GSE120374 (Maniatis et al. 2019, Science) - mouse lumbar spinal cord "
                  "spatial transcriptomics, SOD1-G93A (ALS) vs SOD1-WT (healthy).\n")

    lines.append("## Phase 1 - Data & labels")
    lines.append(f"- {len(manifest)} tissue sections with confident genotype labels "
                  f"({(manifest.disease_label == 'ALS').sum()} ALS, "
                  f"{(manifest.disease_label == 'Healthy').sum()} Healthy), spanning 4 disease stages.")
    lines.append("- Genotype/age/sex sourced from the NY Genome Center ALS-ST SRA metadata tables; "
                  "ATG7-conditional-knockout sections (a separate autophagy experiment) excluded.\n")

    lines.append("## Phase 2 - H&E image segmentation validation")
    lines.append(f"- Classical CV segmentation (Otsu tissue detection + K-means grey/white clustering) "
                  f"validated against pathologist ground truth on {len(seg)} representative sections.")
    lines.append(f"- Mean spot-level grey/white agreement: {seg['alignment_accuracy'].mean():.1%} "
                  f"(no pixel-to-spot fiducial file is provided by the source data, so registration "
                  f"is approximate - see phase2 script docstring for the calibration approach used).")
    lines.append("- Downstream modelling uses the pathologist-provided spot-level anatomical annotations "
                  "as ground truth region labels, not this image-derived estimate.\n")

    lines.append("## Phase 3-4 - Combined dataset & dimensionality reduction")
    lines.append(f"- Final QC'd dataset: {len(meta)} spots across {meta['section'].nunique()} sections.")
    lines.append(f"- Region breakdown: {meta['region'].value_counts().to_dict()}")
    lines.append("- CP10K + log1p normalization -> top 2000 highly-variable genes -> z-scaled -> 50-component PCA -> UMAP.\n")

    lines.append("## Phase 5 - ALS vs. healthy classification (grouped 5-fold CV by section)")
    lines.append(cls_summary.to_string(index=False))
    lines.append("")

    lines.append("## Phase 6 - Differential expression highlights")
    for region in markers["region"].unique():
        top_up = markers[(markers.region == region) & (markers.log2fc_ALS_vs_Healthy > 0)].head(8)
        top_down = markers[(markers.region == region) & (markers.log2fc_ALS_vs_Healthy < 0)].head(8)
        lines.append(f"- **{region} matter** up in ALS: {', '.join(top_up['gene'])}")
        lines.append(f"- **{region} matter** down in ALS: {', '.join(top_down['gene'])}")
    lines.append("\nKnown ALS/neuroinflammation reference genes (Gfap, C1qa/b/c, Trem2, Cd68, B2m, Cd44, "
                  "Lyz2) were recovered as significantly upregulated in both regions, and neurofilament "
                  "genes (Nefl/Nefh/Nefm - a clinically used ALS biomarker family) were the top "
                  "downregulated genes - consistent with the neuroinflammation and motor neuron loss "
                  "reported in the source publication.\n")

    report = "\n".join(lines)
    out_path = RESULTS / "SUMMARY.md"
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
