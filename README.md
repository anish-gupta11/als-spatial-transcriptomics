# Molecular signatures of ALS in the mouse spinal cord

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-174B69?style=flat-square&logo=scikitlearn&logoColor=F9AB41)](https://scikit-learn.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-006D77?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![GEO dataset GSE120374](https://img.shields.io/badge/GEO-GSE120374-087F78?style=flat-square&labelColor=25364B)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE120374)
[![Source paper in Science, 2019](https://img.shields.io/badge/Science-2019-A93245?style=flat-square&labelColor=25364B)](https://doi.org/10.1126/science.aav9776)

**Anish Gupta** · MSc Research Dissertation · University of Surrey

[Classification](#classification) · [Gene expression](#regional-gene-expression) · [Histology](#histology) · [Run the analysis](#run-the-analysis) · [All figures](results/figures)

How well can gene activity distinguish spinal cord tissue from ALS-model mice and controls? This reanalysis of [GSE120374](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE120374) compares grey and white matter across four disease stages, from pre-symptomatic to end-stage.

![Three views of the same UMAP embedding, coloured by disease status, anatomical region and disease stage](results/figures/umap_overview.png)

*Each point represents one spatial spot. Nearby points have similar expression profiles in the embedding. Their positions here differ from their physical locations in the spinal cord.*

| Isolate IDs | Tissue sections | Spatial spots after QC | Retained genes |
|---:|---:|---:|---:|
| **56** | **257** | **56,050** | **12,502** |

## Classification

The RBF support vector machine achieved nearly identical mean ROC-AUC scores in **grey matter (0.906)** and **white matter (0.905)**. All three classifiers used 50 principal components as inputs.

| Mean ROC-AUC | All spots | Grey matter | White matter |
|---|---:|---:|---:|
| Logistic regression | 0.879 | 0.885 | 0.883 |
| Random forest | 0.895 | 0.898 | 0.898 |
| RBF SVM | **0.897** | **0.906** | **0.905** |

| All spots | Grey matter | White matter |
|:---:|:---:|:---:|
| [![ROC curves for all spots](results/figures/roc_all_spots.png)](results/figures/roc_all_spots.png) | [![ROC curves for grey matter](results/figures/roc_grey_matter.png)](results/figures/roc_grey_matter.png) | [![ROC curves for white matter](results/figures/roc_white_matter.png)](results/figures/roc_white_matter.png) |

The table averages five fold scores. The curves pool predictions from all held-out folds, so the AUC values in their legends can differ slightly. Select a plot to enlarge it.

> [!IMPORTANT]
> Each test fold held out entire tissue sections. Sections from the same isolate could still appear in training and testing, and gene selection, scaling and PCA used the full dataset. Performance on unseen mice remains an open question.

[Accuracy, F1 and ROC-AUC](results/tables/classification_summary.csv) · [Individual folds](results/tables/classification_cv_results.csv)

## Regional gene expression

The analysis compared ALS-model and control spots separately in each region. Each dot represents a gene. Red indicates higher expression in ALS-model tissue, blue indicates lower expression, and grey marks genes with adjusted *p* ≥ 0.05.

| Grey matter | White matter |
|:---:|:---:|
| [![Grey matter volcano plot](results/figures/volcano_grey.png)](results/figures/volcano_grey.png) | [![White matter volcano plot](results/figures/volcano_white.png)](results/figures/volcano_white.png) |
| **7,448 genes** at adjusted *p* < 0.05 | **4,568 genes** at adjusted *p* < 0.05 |
| 1,637 higher · 5,811 lower | 1,851 higher · 2,717 lower |

Grey matter showed higher expression of *Gfap* and *C1qc* alongside lower expression of neurofilament genes such as *Nefl*. In white matter, the myelin-associated genes *Mbp* and *Plp1* showed lower expression.

Welch’s tests used individual spots and applied Benjamini–Hochberg correction within each region. Related spots can make the evidence appear stronger, so these candidates need confirmation using biological replicates.

[Selected markers](results/tables/differential_expression_top_markers.csv) · [Full gene results](results/tables/differential_expression_full.csv)

## Histology

![Section L7CN90A_C1 showing the H&E scan, predicted grey and white matter with the selected tissue outlined in green, and pathologist-labelled spots](results/figures/segmentation_L7CN90A_C1.png)

*Left to right — original H&E scan, two-cluster segmentation, and pathologist annotations. The figure shows the highest-agreement example, rounded to 64%.*

Across [14 evaluated sections](results/tables/image_segmentation_validation.csv), mean spot-level agreement was **58.19%** (range 54.46–63.54%). The pipeline used the reference labels to choose the image alignment and score agreement. The expression analysis used the pathologist’s region labels directly.

## Analysis workflow

| Phase | Method |
|---|---|
| [1 · Cohort](src/phase1_build_manifest.py) | Match 429 count files to sample metadata. Retain 146 SOD1-G93A and 111 SOD1-WT sections, excluding the unrelated ATG7 experiment. |
| [1b · Images](src/phase1b_download_images.py) and [2 · Segmentation](src/phase2_image_segmentation.py) | Sample H&E scans by group and stage. Detect tissue with Otsu thresholding, cluster Lab colours with k-means and align the spot grid. |
| [3 · Quality control](src/phase3_build_dataset.py) | Build a sparse spot-by-gene matrix. Keep spots with at least 200 counts and genes detected in at least 1% of surviving spots. |
| [4 · Dimensionality reduction](src/phase4_dim_reduction.py) | Normalise to 10,000 counts per spot, apply log1p, select 2,000 variable genes and standardise them. Use PCA for modelling and UMAP for visualisation. |
| [5 · Classification](src/phase5_classification.py) | Compare three classifiers with five-fold GroupKFold by section. Cap RBF SVM training at 6,000 spots per fold for computational efficiency. |
| [6 · Gene comparisons](src/phase6_differential_expression.py) and [7 · Report](src/phase7_generate_report.py) | Test all retained genes by region and compile the [results summary](results/SUMMARY.md). |

<details>
<summary><strong>PCA explained variance</strong> · 50 components captured 14.46% of variance in the scaled variable genes</summary>

![Cumulative explained variance as the number of principal components increases from one to fifty](results/figures/pca_variance.png)

</details>

## Run the analysis

The repository includes the scripts, figures and result tables. Raw inputs, processed arrays and fitted models are excluded. Use a fresh clone for reruns because the scripts overwrite outputs.

### 1. Prepare the environment

Run these commands from the repository root in Bash or Zsh. The [Python dependencies](requirements.txt) are unpinned. The image downloader also requires `curl`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/raw/{metadata,count_matrices,annotations,images} data/processed results/{models,figures,tables}
```

### 2. Supply the source files

| Source | Files | Destination |
|---|---|---|
| [NYGC ALS Spatial Transcriptomics](https://als-st.nygenome.org/) | `*_stdata_aligned_counts_IDs.txt` | `data/raw/count_matrices/` |
| NYGC | `mouse_sample_names_sra.tsv` | `data/raw/metadata/` |
| [NCBI GEO GSE120374](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE120374) | `GSE120374_series_matrix.txt` | `data/raw/metadata/` |
| NCBI GEO | `*.tsv.annotations.tsv` | `data/raw/annotations/` |

### 3. Run the phases in order

```bash
cd src
python phase1_build_manifest.py
python phase1b_download_images.py
python phase2_image_segmentation.py
python phase3_build_dataset.py
python phase4_dim_reduction.py
python phase5_classification.py
python phase6_differential_expression.py
python phase7_generate_report.py
```

## Original study

Maniatis et al. (2019). [Spatiotemporal dynamics of molecular pathology in amyotrophic lateral sclerosis](https://doi.org/10.1126/science.aav9776). *Science*.
