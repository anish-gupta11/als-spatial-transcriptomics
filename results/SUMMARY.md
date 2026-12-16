# ALS Spatial Transcriptomics - Pipeline Results Summary

Dataset: GSE120374 (Maniatis et al. 2019, Science) - mouse lumbar spinal cord spatial transcriptomics, SOD1-G93A (ALS) vs SOD1-WT (healthy).

## Phase 1 - Data & labels
- 257 tissue sections with confident genotype labels (146 ALS, 111 Healthy), spanning 4 disease stages.
- Genotype/age/sex sourced from the NY Genome Center ALS-ST SRA metadata tables; ATG7-conditional-knockout sections (a separate autophagy experiment) excluded.

## Phase 2 - H&E image segmentation validation
- Classical CV segmentation (Otsu tissue detection + K-means grey/white clustering) validated against pathologist ground truth on 14 representative sections.
- Mean spot-level grey/white agreement: 58.2% (no pixel-to-spot fiducial file is provided by the source data, so registration is approximate - see phase2 script docstring for the calibration approach used).
- Downstream modelling uses the pathologist-provided spot-level anatomical annotations as ground truth region labels, not this image-derived estimate.

## Phase 3-4 - Combined dataset & dimensionality reduction
- Final QC'd dataset: 56050 spots across 257 sections.
- Region breakdown: {'grey': 25613, 'white': 25579, 'undefined': 4858}
- CP10K + log1p normalization -> top 2000 highly-variable genes -> z-scaled -> 50-component PCA -> UMAP.

## Phase 5 - ALS vs. healthy classification (grouped 5-fold CV by section)
      subset              model  accuracy    f1  roc_auc
   all_spots LogisticRegression     0.788 0.805    0.879
   all_spots       RandomForest     0.800 0.810    0.895
   all_spots            SVM_RBF     0.808 0.830    0.897
 grey_matter LogisticRegression     0.794 0.810    0.885
 grey_matter       RandomForest     0.805 0.816    0.898
 grey_matter            SVM_RBF     0.819 0.841    0.906
white_matter LogisticRegression     0.792 0.809    0.883
white_matter       RandomForest     0.800 0.811    0.898
white_matter            SVM_RBF     0.816 0.837    0.905

## Phase 6 - Differential expression highlights
- **grey matter** up in ALS: Gfap, Ctsz, C1qc, S100a6, Clu, B2m, Ctsb, C1qb
- **grey matter** down in ALS: Nefl, Calm1, Nefm, Nefh, Vamp1, Snap25, Calm2, Cplx1
- **white matter** up in ALS: C1qb, Lyz2, C4b, Serpina3n, Ctsd, Vim, S100a6, Apoe
- **white matter** down in ALS: Fth1, Nefl, Kif5b, Plp1, Mbp, Enpp2, Gpm6b, Hmgcs1

Known ALS/neuroinflammation reference genes (Gfap, C1qa/b/c, Trem2, Cd68, B2m, Cd44, Lyz2) were recovered as significantly upregulated in both regions, and neurofilament genes (Nefl/Nefh/Nefm - a clinically used ALS biomarker family) were the top downregulated genes - consistent with the neuroinflammation and motor neuron loss reported in the source publication.
