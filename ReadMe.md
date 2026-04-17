# Quadtree-Based Multi-Focus Image Fusion

Implementation of the algorithm described in:

> Bai, X., Zhang, Y., Zhou, F., and Xue, B. "Quadtree-based multi-focus image fusion using a weighted focus-measure." *Information Fusion* 22 (2015) 105–118.

---

## Overview

A camera lens can only focus at one depth at a time, meaning objects at different distances cannot all appear sharp in a single photograph. This project implements a spatial-domain algorithm that fuses two partially focused images of the same scene into one fully focused result.

The algorithm operates by recursively decomposing the source images into blocks of varying size using a quadtree structure. At each block, it determines which source image is more focused using a weighted focus measure, and copies the sharper region into the output. The adaptive block sizing ensures that focus boundaries are localized precisely without the blocking artifacts associated with fixed-block methods.

---

## Algorithm

The implementation follows the paper's proposed pipeline:

**1. Gradient Map Computation**

For each source image, the Weighted Modified Laplacian (WML) is computed. The Modified Laplacian (ML) captures edge strength in both horizontal and vertical directions while preventing sign cancellation. The WML extends this by propagating gradient energy into homogeneous regions using an inverse-distance weighting window, improving focus discrimination in low-texture areas.

**2. Quadtree Decomposition**

Starting from the full image as the root block, the algorithm recursively evaluates each block pair using two measures:
- MDFM (Maximum Difference in Focus Measures): the absolute difference in focus energy between the two source blocks
- SMDG (Sum of Maximum Difference in Gradients): the theoretical maximum difference, approximating what fully focused versus fully defocused blocks would produce

If MDFM >= 0.98 x SMDG, the block is confidently assigned to the sharper source image. Otherwise, the block is subdivided into four quadrants and evaluated at the next level. Subdivision continues until a confident decision is reached or the minimum block size of 2x2 pixels is hit.

**3. Post-Processing**

The raw decision map is refined using two sequential filters. A morphological filter with an alternating open-close operation smooths region boundaries and reconnects nearby fragmented regions. A small region filter removes isolated components whose area falls below M x N / 40, eliminating spurious misclassifications.

**4. Fusion**

Focused regions are copied directly from their assigned source images. Any pixels left unassigned after post-processing are resolved by selecting the pixel from the source with the higher WML gradient at that location, or by averaging if gradients are equal.

---

## Parameters

All parameters are set to the values recommended in the paper.

| Parameter | Value | Description |
|-----------|-------|-------------|
| step | 1 | Spacing in the Modified Laplacian derivative |
| T | 5 | Noise suppression threshold for ML |
| N | 8 | WML window half-size (17x17 window) |
| threshold | 0.98 | MDFM/SMDG ratio for Situation 1 decision |
| Morphological disk radius | 3 | Structuring element size for post-processing |
| Small region threshold | M x N / 40 | Minimum area for connected components |

---

## Requirements

Python 3.8 or higher is required. Install dependencies using:

```bash
pip install numpy opencv-python scipy
```

Or using uv:

```bash
uv venv
source .venv/Scripts/activate  # Windows (Git Bash)
source .venv/bin/activate       # Linux / macOS
uv pip install numpy opencv-python scipy
```

---

## Usage

```bash
python quadtree_fusion.py imageA.bmp imageB.bmp fused_output.bmp
```

With explicit parameters:

```bash
python quadtree_fusion.py imageA.bmp imageB.bmp fused_output.bmp \
    --N 8 --step 1 --T 5 --thr 0.98
```

The script accepts PNG, BMP, JPG, and TIFF formats. Both grayscale and color images are supported. For color images, focus detection is performed on the grayscale channel and the full color information is preserved in the output.

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| image1 | required | Path to first source image |
| image2 | required | Path to second source image |
| output | required | Path for fused output image |
| --N | 8 | WML window half-size |
| --step | 1 | ML step size |
| --T | 5.0 | ML noise threshold |
| --thr | 0.98 | MDFM/SMDG decision threshold |

---

## Input Requirements

- Both source images must have identical dimensions.
- Images should be of the same scene captured with different focus settings.
- No pre-alignment is required if the images are taken from a fixed camera position.

---

## Reference

Bai, X., Zhang, Y., Zhou, F., and Xue, B. (2015). Quadtree-based multi-focus image fusion using a weighted focus-measure. *Information Fusion*, 22, 105–118. https://doi.org/10.1016/j.inffus.2014.05.003