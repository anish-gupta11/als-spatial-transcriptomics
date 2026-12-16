"""Shared paths and constants for the ALS spatial transcriptomics pipeline."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
MODELS = RESULTS / "models"

COUNT_MATRIX_DIR = DATA_RAW / "count_matrices"
ANNOTATION_DIR = DATA_RAW / "annotations"
IMAGE_DIR = DATA_RAW / "images"
METADATA_DIR = DATA_RAW / "metadata"

COUNT_SUFFIX = "_stdata_aligned_counts_IDs.txt"

# Breed (genotype) -> disease label. ATG7 conditional-knockout mice belong to a
# separate autophagy experiment in this GSE and are excluded from the core
# SOD1 ALS-vs-healthy comparison.
BREED_TO_LABEL = {
    "B6SJLSOD1-G93A": "ALS",
    "B6SJLSOD1-WT": "Healthy",
}

# age (days post-natal) -> ALS disease stage, per Maniatis et al. 2019
AGE_TO_STAGE = {
    "p30": "pre-symptomatic",
    "p70": "onset",
    "p100": "symptomatic",
    "p120": "end-stage",
}

# Pathologist-annotated anatomical domains (one-hot columns in the
# *.tsv.annotations.tsv files) collapsed into the two major compartments.
GREY_MATTER_DOMAINS = ["Vent_Horn", "Med_Grey", "Dors_Horn", "Cent_Can"]
WHITE_MATTER_DOMAINS = [
    "Vent_Med_White", "Vent_Lat_White", "Med_Lat_White", "Dors_Med_White",
    "Vent_Edge", "Med_Edge", "Dors_Edge", "Lat_Edge",
]
ALL_DOMAIN_COLS = GREY_MATTER_DOMAINS + WHITE_MATTER_DOMAINS + ["Undefined"]


def base_name_from_count_matrix(path: Path) -> str:
    return path.name[: -len(COUNT_SUFFIX)]


def annotation_path_for(base_name: str) -> Path:
    """Annotation files are keyed by *section* name. The handful of early
    dual-genotype sections (e.g. CN51_C2_1 / CN51_C2_2) share one annotation
    file named without the trailing _1/_2 genotype suffix."""
    direct = ANNOTATION_DIR / f"{base_name}.tsv.annotations.tsv"
    if direct.exists():
        return direct
    if base_name.endswith(("_1", "_2")):
        stripped = ANNOTATION_DIR / f"{base_name[:-2]}.tsv.annotations.tsv"
        if stripped.exists():
            return stripped
    return None
