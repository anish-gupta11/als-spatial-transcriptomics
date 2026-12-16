"""
Phase 1 - Data acquisition & manifest construction.

Joins the raw count-matrix file list against the SRA sample metadata table
to attach genotype (ALS / Healthy), age (disease stage) and sex to every
spatial transcriptomics section, and checks which sections have a matching
pathologist anatomical annotation file available.

Output: data/processed/manifest.csv
"""
import pandas as pd

from utils import (
    COUNT_MATRIX_DIR, METADATA_DIR, DATA_PROCESSED,
    BREED_TO_LABEL, AGE_TO_STAGE, base_name_from_count_matrix, annotation_path_for,
)


def main():
    meta = pd.read_csv(METADATA_DIR / "mouse_sample_names_sra.tsv", sep="\t")
    print(f"SRA metadata rows: {len(meta)}")

    count_files = sorted(COUNT_MATRIX_DIR.glob("*.txt"))
    print(f"Count matrix files on disk: {len(count_files)}")

    rows = []
    for f in count_files:
        base = base_name_from_count_matrix(f)
        rows.append({"sample_name": base, "count_matrix_path": str(f)})
    files_df = pd.DataFrame(rows)

    manifest = files_df.merge(meta, on="sample_name", how="inner")
    print(f"Matched to SRA metadata: {len(manifest)} / {len(files_df)}")

    manifest["disease_label"] = manifest["breed"].map(BREED_TO_LABEL)
    excluded = manifest[manifest["disease_label"].isna()]
    if len(excluded):
        print(f"Excluding {len(excluded)} non-SOD1 samples (e.g. ATG7 line): "
              f"{excluded['breed'].value_counts().to_dict()}")
    manifest = manifest.dropna(subset=["disease_label"]).copy()

    manifest["disease_stage"] = manifest["age"].map(AGE_TO_STAGE)
    manifest["annotation_path"] = manifest["sample_name"].apply(
        lambda s: annotation_path_for(s)
    )
    manifest["has_annotation"] = manifest["annotation_path"].notna()

    print(f"\nFinal SOD1 WT/G93A manifest: {len(manifest)} sections")
    print(manifest["disease_label"].value_counts())
    print("\nBy disease stage:")
    print(manifest.groupby(["disease_stage", "disease_label"]).size().unstack(fill_value=0))
    print(f"\nSections with a matching anatomical annotation file: "
          f"{manifest['has_annotation'].sum()} / {len(manifest)}")

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out_path = DATA_PROCESSED / "manifest.csv"
    manifest.to_csv(out_path, index=False)
    print(f"\nSaved manifest -> {out_path}")


if __name__ == "__main__":
    main()
