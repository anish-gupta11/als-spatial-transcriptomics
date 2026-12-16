# Uncovering Molecular Signatures in ALS via Spatial Transcriptomics

MSc dissertation project by Anish Gupta, University of Surrey.

The analysis covers 56,050 spots and 12,502 genes across 257 sections from
56 isolate IDs. The grey-matter RBF SVM achieved a mean ROC-AUC of 0.906.
Cross-validation held out sections, so different sections from one isolate
could occur in both training and testing. Feature selection, scaling and PCA
also used the full dataset. Performance on unseen animals remains untested.

The [results summary](results/SUMMARY.md), [figures](results/figures)
and [tables](results/tables) are included. Interpret the gene comparisons
as exploratory because spots from the same mouse are correlated. Histology
agreement used the same reference annotations for alignment and scoring.

## Running the project

From the repository root, create a Python environment and install the
dependencies inferred from the scripts. Versions are unpinned.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/raw/{metadata,count_matrices,annotations,images} data/processed results/{models,figures,tables}
```

Supply the original count files in `data/raw/count_matrices/`, spot
annotations in `data/raw/annotations/`, and `mouse_sample_names_sra.tsv`
and `GSE120374_series_matrix.txt` in `data/raw/metadata/`. See the data
sources below and [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE120374).
Phase 1b uses curl. Raw data, processed arrays and fitted models are excluded.
Run the phases in order in a separate clone if you want to preserve the
included results, as the scripts write to the same output paths.

Pipeline built on **GSE120374** (Maniatis et al. 2019, *Science*,
[doi:10.1126/science.aav9776](https://doi.org/10.1126/science.aav9776)):
spatial transcriptomics of lumbar spinal cord from the SOD1-G93A ALS mouse
model vs. SOD1-WT healthy controls, across four disease stages
(pre-symptomatic / onset / symptomatic / end-stage).

GEO itself only hosts pathologist spot annotations and H&E images for this
series — the actual gene x spot count matrices are hosted by the NY Genome
Center at https://als-st.nygenome.org/ (linked from the paper's data
availability statement). This pipeline pulls from both sources.

## Pipeline phases (`src/`)

| Script | What it does |
|---|---|
| `phase1_build_manifest.py` | Joins count-matrix files to SRA sample metadata to attach genotype (ALS/Healthy) and disease stage; excludes the unrelated ATG7-conditional-knockout cohort. |
| `phase1b_download_images.py` | Downloads a stratified subset of whole-slide H&E images from GEO. |
| `phase2_image_segmentation.py` | Classical-CV grey/white matter segmentation (Otsu tissue detection + K-means color clustering), approximately registered onto the spot grid and validated against pathologist ground truth. |
| `phase3_build_dataset.py` | Assembles every section's spots into one big spot x gene sparse matrix, attaching region + disease labels; QC-filters low-depth spots and rarely-detected genes. |
| `phase4_dim_reduction.py` | CP10K + log1p normalization, top-2000 HVGs, z-scaling, 50-component PCA, 2D UMAP. |
| `phase5_classification.py` | Logistic Regression / Random Forest / SVM classifiers (ALS vs. Healthy) on PCA features, evaluated with 5-fold CV grouped by *section* to prevent spot-level leakage; run separately for grey matter, white matter, and all spots. |
| `phase6_differential_expression.py` | Per-region, per-gene Welch's t-test (ALS vs. Healthy) on normalized expression with BH-FDR correction; reports top marker genes and cross-checks against known ALS neuroinflammation genes. |
| `phase7_generate_report.py` | Consolidates all of the above into `results/SUMMARY.md`. |

Run in order from `src/`: `python phase1_build_manifest.py`, etc.

## Key data-engineering decisions worth knowing about

- **Disease label** = genotype (`B6SJLSOD1-G93A` → ALS, `B6SJLSOD1-WT` →
  Healthy) from the SRA sample metadata, joined by exact section name.
  Sections without a confident match are dropped rather than guessed.
- **Region label** (grey/white matter) = the pathologist-annotated spot
  domains already in the source data (`Vent_Horn`, `Med_Grey`, `Dors_Horn`,
  `Cent_Can` → grey; the white-matter tract domains → white), *not* our own
  Phase 2 image segmentation. Phase 2 is a genuine, validated methodological
  demonstration of image-derived compartment labeling, but the pathologist
  annotation is higher-quality ground truth and is what's actually used
  downstream — see the phase2 script docstring for why exact pixel-to-spot
  registration isn't possible with the files GEO provides (no fiducial
  file, and a single whole-slide scan can contain several independently
  mounted tissue pieces).
- **Gene universe**: ~22,900 genes appear somewhere in the cohort (matches
  the ~22,000-gene figure in the project brief); after QC-filtering to
  genes detected in ≥1% of surviving spots, 12,502 genes remain and feed
  the HVG/PCA step.
- **Grouped cross-validation**: spots from the same tissue section are
  highly correlated pseudo-replicates of one animal, so Phase 5 uses
  `GroupKFold` keyed on section — a plain random spot split would leak
  information and overstate accuracy.
- **SVM tractability**: kernel SVM scales poorly past a few thousand rows;
  with 25k-56k spots per subset, its per-fold training set is subsampled
  (documented in the phase5 output) while Random Forest and Logistic
  Regression train on the full data.

## Outputs

- `data/processed/` — manifest, assembled spot x gene matrix, PCA/UMAP arrays.
- `results/figures/` — segmentation overlays, UMAP, PCA variance, ROC curves, volcano plots.
- `results/tables/` — classification CV results, DE tables, marker gene lists.
- `results/models/` — fitted PCA/scaler pipeline and Random Forest classifiers.
- `results/SUMMARY.md` — headline results across all phases.
