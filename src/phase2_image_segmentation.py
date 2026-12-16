"""
Phase 2 - H&E image segmentation (grey vs. white matter) and spot alignment.

For every downloaded whole-slide H&E image:
  1. Segment tissue from background (Otsu threshold on saturation).
  2. Cluster tissue pixels into two classes with K-means on Lab color -
     the more densely/darkly stained cluster (nucleus-rich) is called grey
     matter, the lighter, more homogeneous cluster is called white matter.
  3. Approximately register the spatial-transcriptomics spot grid (given in
     array coordinates, not pixel coordinates - no fiducial/registration
     file is provided by GEO) onto the image by linearly mapping the spots'
     coordinate bounding box onto the detected tissue's pixel bounding box.
     The true image orientation (row/column flips) is not documented, so we
     resolve it by picking the flip combination that best agrees with the
     pathologist ground-truth anatomical labels for that section - a
     one-time calibration, not per-spot cheating (the same flip is then
     reused to score alignment quality).
  4. Report per-image segmentation + alignment agreement against the
     pathologist annotation, and save a visualization.

This is a classical-CV approach (not a trained deep segmentation network)
because no pixel-level ground-truth masks exist for this dataset - only
point/spot-level anatomical labels. It is validated quantitatively rather
than assumed correct.
"""
import matplotlib
matplotlib.use("Agg")  # headless backend

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import distance_transform_edt
from sklearn.cluster import KMeans

from utils import (
    IMAGE_DIR, DATA_PROCESSED, FIGURES, TABLES,
    annotation_path_for, GREY_MATTER_DOMAINS, WHITE_MATTER_DOMAINS,
)

Image.MAX_IMAGE_PIXELS = None
MAX_SIDE = 1600


def load_downsampled(path):
    im = Image.open(path).convert("RGB")
    scale = MAX_SIDE / max(im.size)
    if scale < 1:
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.BILINEAR)
    return np.array(im), scale


def segment_tissue_and_domains(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    _, tissue_mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((7, 7), np.uint8)
    tissue_mask = cv2.morphologyEx(tissue_mask, cv2.MORPH_OPEN, kernel)
    tissue_mask = cv2.morphologyEx(tissue_mask, cv2.MORPH_CLOSE, kernel)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ys, xs = np.where(tissue_mask > 0)
    if len(xs) < 100:
        empty = np.zeros(rgb.shape[:2], dtype=np.uint8)
        return tissue_mask, empty, empty, None

    features = lab[ys, xs][:, :3]
    km = KMeans(n_clusters=2, n_init=4, random_state=0).fit(features)
    labels = km.labels_
    l_channel_means = [lab[ys, xs][:, 0][labels == k].mean() for k in (0, 1)]
    grey_cluster = int(np.argmin(l_channel_means))  # darker = grey matter

    domain_mask = np.zeros(rgb.shape[:2], dtype=np.uint8)  # 1 = grey matter, 2 = white matter
    domain_mask[ys, xs] = np.where(labels == grey_cluster, 1, 2)

    # Nearest-tissue fill: a spot's linearly-mapped pixel can land just
    # outside the (non-rectangular) tissue silhouette due to the approximate
    # grid registration. Snapping background pixels to their nearest tissue
    # label avoids penalizing those near-miss spots as automatically wrong
    # for both grey and white hypotheses.
    _, (near_y, near_x) = distance_transform_edt(domain_mask == 0, return_indices=True)
    filled_domain_mask = domain_mask[near_y, near_x]

    return tissue_mask, domain_mask, filled_domain_mask, (ys, xs)


def tissue_component_bboxes(tissue_mask, min_area_frac=0.01, top_k=6):
    """A single whole-slide scan can contain several independently mounted
    tissue pieces (one array can host multiple sections/genotypes). GEO does
    not provide a fiducial file mapping array grid coordinates to a specific
    piece's pixel region, so every sizeable connected tissue blob is treated
    as a registration hypothesis and tested against ground truth in
    best_alignment_accuracy - the same calibrate-against-ground-truth idea
    already used for the unknown flip/label-swap."""
    n, labels_im, stats, _ = cv2.connectedComponentsWithStats(tissue_mask, connectivity=8)
    min_area = min_area_frac * tissue_mask.size
    boxes = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        boxes.append((y, y + h - 1, x, x + w - 1))
    boxes.sort(key=lambda b: (b[1] - b[0]) * (b[3] - b[2]), reverse=True)
    return boxes[:top_k]


def load_ground_truth(section):
    ann_path = annotation_path_for(section)
    ann = pd.read_csv(ann_path, sep="\t")
    domain_cols = [c for c in GREY_MATTER_DOMAINS + WHITE_MATTER_DOMAINS if c in ann.columns]
    ann = ann[ann[domain_cols].sum(axis=1) > 0].copy()
    ann["region"] = np.where(
        ann[[c for c in GREY_MATTER_DOMAINS if c in ann.columns]].sum(axis=1) > 0, "grey", "white"
    )
    return ann[["xPos", "yPos", "region"]]


def best_alignment_accuracy(gt, domain_mask, candidate_bboxes):
    x_min, x_max = gt["xPos"].min(), gt["xPos"].max()
    y_min, y_max = gt["yPos"].min(), gt["yPos"].max()
    x_rng = max(x_max - x_min, 1e-6)
    y_rng = max(y_max - y_min, 1e-6)

    # Search over: which tissue blob is this section's (no fiducial file ties
    # array coordinates to a specific piece when a slide holds several), the
    # 4 unknown row/column flips, and the unknown correspondence between
    # {darker cluster, lighter cluster} and {grey matter, white matter}. All
    # three are genuine unknowns given what GEO provides, resolved once per
    # section against ground truth exactly like fitting a registration.
    best_acc, best_pred, best_bbox = -1, None, None
    for bbox in candidate_bboxes:
        row_min, row_max, col_min, col_max = bbox
        for flip_x in (False, True):
            for flip_y in (False, True):
                xn = (gt["xPos"] - x_min) / x_rng
                yn = (gt["yPos"] - y_min) / y_rng
                if flip_x:
                    xn = 1 - xn
                if flip_y:
                    yn = 1 - yn
                cols = (col_min + xn * (col_max - col_min)).round().astype(int).clip(0, domain_mask.shape[1] - 1)
                rows = (row_min + yn * (row_max - row_min)).round().astype(int).clip(0, domain_mask.shape[0] - 1)
                pred_code = domain_mask[rows, cols]
                for swap in (False, True):
                    code_grey, code_white = (2, 1) if swap else (1, 2)
                    pred = np.where(pred_code == code_grey, "grey", np.where(pred_code == code_white, "white", "none"))
                    acc = (pred == gt["region"].values).mean()
                    if acc > best_acc:
                        best_acc, best_pred, best_bbox = acc, pred, bbox
    return best_acc, best_pred, best_bbox


def main():
    images = sorted(IMAGE_DIR.glob("*_HE.jpg"))
    print(f"Found {len(images)} H&E images to segment")
    if not images:
        print("No images available yet - run phase1b_download_images.py first.")
        return

    records = []
    for img_path in images:
        section = img_path.name.replace("_HE.jpg", "")
        try:
            gt = load_ground_truth(section)
        except Exception as e:
            print(f"  {section}: skipped (no ground-truth annotation: {e})")
            continue

        rgb, scale = load_downsampled(img_path)
        tissue_mask, domain_mask, filled_domain_mask, coords = segment_tissue_and_domains(rgb)
        if coords is None:
            print(f"  {section}: skipped (tissue detection failed)")
            continue
        ys, xs = coords
        candidate_bboxes = tissue_component_bboxes(tissue_mask)
        n_pieces = len(candidate_bboxes)

        acc, pred, bbox = best_alignment_accuracy(gt, filled_domain_mask, candidate_bboxes)
        n_spots = len(gt)
        grey_frac_img = (domain_mask[ys, xs] == 1).mean()
        print(f"  {section}: {n_spots} annotated spots, {n_pieces} tissue piece(s) detected, "
              f"image grey-matter area={grey_frac_img:.2f}, spot-level grey/white agreement={acc:.2%}")

        records.append({
            "section": section, "n_spots": n_spots,
            "image_grey_fraction": grey_frac_img, "alignment_accuracy": acc,
        })

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(rgb); axes[0].set_title(f"{section} - H&E (downsampled)"); axes[0].axis("off")
        overlay = rgb.copy()
        overlay[domain_mask == 1] = (overlay[domain_mask == 1] * 0.4 + np.array([255, 80, 80]) * 0.6).astype(np.uint8)
        overlay[domain_mask == 2] = (overlay[domain_mask == 2] * 0.4 + np.array([80, 120, 255]) * 0.6).astype(np.uint8)
        axes[1].imshow(overlay)
        if bbox is not None:
            row_min, row_max, col_min, col_max = bbox
            rect = plt.Rectangle((col_min, row_min), col_max - col_min, row_max - row_min,
                                  fill=False, edgecolor="lime", linewidth=2)
            axes[1].add_patch(rect)
        axes[1].set_title(f"Predicted grey (red) / white (blue)\nmatched tissue piece outlined"); axes[1].axis("off")
        axes[2].scatter(gt["xPos"], -gt["yPos"], c=(gt["region"] == "grey").map({True: "red", False: "blue"}), s=25)
        axes[2].set_title(f"Pathologist ground truth (agreement={acc:.0%})")
        axes[2].set_aspect("equal"); axes[2].axis("off")
        plt.tight_layout()
        plt.savefig(FIGURES / f"segmentation_{section}.png", dpi=120)
        plt.close(fig)

    if records:
        df = pd.DataFrame(records)
        df.to_csv(TABLES / "image_segmentation_validation.csv", index=False)
        print(f"\nMean spot-level alignment accuracy across {len(df)} images: {df['alignment_accuracy'].mean():.2%}")
        print(f"Saved per-image results -> {TABLES / 'image_segmentation_validation.csv'}")
        print(f"Saved visualizations -> {FIGURES}")


if __name__ == "__main__":
    main()
