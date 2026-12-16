"""
Phase 1b - Download a representative subset of H&E histology images from GEO.

GEO deposits one whole-slide H&E image per *section* (e.g. "CN51_C2"), which
can host one or two genotype-specific tissue pieces. We stratify by
disease_label x disease_stage and pull a handful of sections per stratum,
since downloading all ~3.3GB of images is unnecessary for demonstrating the
segmentation step.
"""
import csv
import gzip
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from utils import DATA_PROCESSED, METADATA_DIR, IMAGE_DIR

N_PER_STRATUM = 6


def parse_series_matrix(path: Path) -> pd.DataFrame:
    titles, accessions = None, None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!Sample_title"):
                titles = next(csv.reader([line], delimiter="\t"))[1:]
            elif line.startswith("!Sample_geo_accession"):
                accessions = next(csv.reader([line], delimiter="\t"))[1:]
    return pd.DataFrame({"section": titles, "gsm": accessions})


def main():
    manifest = pd.read_csv(DATA_PROCESSED / "manifest.csv")
    manifest["section"] = manifest["annotation_path"].apply(lambda p: Path(p).name.split(".tsv.annotations.tsv")[0])

    gsm_map = parse_series_matrix(METADATA_DIR / "GSE120374_series_matrix.txt")
    merged = manifest.merge(gsm_map, on="section", how="inner").drop_duplicates("section")
    print(f"Sections resolvable to a GEO image: {merged['section'].nunique()} / {manifest['section'].nunique()}")

    picks = (
        merged.groupby(["disease_label", "disease_stage"], group_keys=False)
        .apply(lambda g: g.sample(n=min(N_PER_STRATUM, len(g)), random_state=0))
    )
    print(f"Selected {len(picks)} sections for image download:")
    print(picks[["section", "gsm", "disease_label", "disease_stage"]].to_string(index=False))

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    ok, fail = 0, 0
    for _, row in picks.iterrows():
        gsm = row["gsm"]
        section = row["section"]
        gsm_stem = gsm[:-3] + "nnn"
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm_stem}/{gsm}/suppl/{gsm}_{section}_HE.jpg.gz"
        gz_path = IMAGE_DIR / f"{section}_HE.jpg.gz"
        jpg_path = IMAGE_DIR / f"{section}_HE.jpg"
        if jpg_path.exists():
            ok += 1
            continue
        result = subprocess.run(
            ["curl", "-s", "-f", "--max-time", "60", "-o", str(gz_path), url],
            capture_output=True,
        )
        if result.returncode != 0 or not gz_path.exists() or gz_path.stat().st_size == 0:
            print(f"  FAILED: {section} ({url})", file=sys.stderr)
            fail += 1
            continue
        with gzip.open(gz_path, "rb") as f_in, open(jpg_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        gz_path.unlink()
        ok += 1

    print(f"\nDownloaded {ok} images ({fail} failed) -> {IMAGE_DIR}")

    picks[["section", "gsm", "disease_label", "disease_stage", "sample_name"]].to_csv(
        DATA_PROCESSED / "image_subset.csv", index=False
    )


if __name__ == "__main__":
    main()
