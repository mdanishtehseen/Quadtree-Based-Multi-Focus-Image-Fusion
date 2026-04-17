import numpy as np
import cv2
from scipy.ndimage import convolve
from collections import deque
import os
import sys


# ─────────────────────────────────────────────
# SECTION 1: Focus Measure Computation
# ─────────────────────────────────────────────

def compute_ML(img: np.ndarray, step: int = 1, T: float = 5.0) -> np.ndarray:
    """
    Compute Modified Laplacian (ML) gradient map.
    Equation (15) from the paper.

    ML(x,y) = |2f(x,y) - f(x-step,y) - f(x+step,y)|
            + |2f(x,y) - f(x,y-step) - f(x,y+step)|

    Using absolute values to prevent cancellation of x/y derivatives.
    Threshold T suppresses noise gradients.

    Parameters
    ----------
    img  : 2D float64 grayscale image
    step : spacing for derivative (paper: step=1)
    T    : noise threshold (paper: T=5)

    Returns
    -------
    ml   : ML gradient map, same shape as img
    """
    f = img.astype(np.float64)

    # Horizontal second derivative with border reflection
    ml_x = np.abs(2*f - np.roll(f,  step, axis=1)
                       - np.roll(f, -step, axis=1))
    # Vertical second derivative
    ml_y = np.abs(2*f - np.roll(f,  step, axis=0)
                       - np.roll(f, -step, axis=0))

    ml = ml_x + ml_y
    return ml


def compute_WML(img: np.ndarray, N: int = 8, step: int = 1, T: float = 5.0) -> np.ndarray:
    """
    Compute Weighted Modified Laplacian (WML) gradient map.
    Equation (17) from the paper.

    WML(x,y) = sum_{i=x-N}^{x+N} sum_{j=y-N}^{y+N}
                  ML(i,j) / (1 + sqrt((i-x)^2 + (j-y)^2)),
               only where ML(x,y) > T

    The distance-based inverse weighting propagates energy from nearby
    sharp gradients into homogeneous regions, improving focus discrimination
    in smooth (low-texture) areas.

    Parameters
    ----------
    img  : 2D float64 grayscale image
    N    : window half-size (paper: N=8, window = 17×17)
    step : passed to ML computation
    T    : noise threshold passed to ML

    Returns
    -------
    wml  : WML gradient map
    """
    ml = compute_ML(img, step, T)

    # Build inverse-distance weight kernel of size (2N+1) x (2N+1)
    win = 2 * N + 1
    cy, cx = N, N
    yy, xx = np.mgrid[0:win, 0:win]
    dist = np.sqrt((yy - cy)**2 + (xx - cx)**2)
    kernel = 1.0 / (1.0 + dist)   # center weight = 1.0

    # Weighted sum of ML values in local window (convolution)
    wml_conv = convolve(ml, kernel, mode='reflect')

    # Gate: WML is non-zero only at pixels where ML(x,y) > T
    wml = wml_conv * (ml > T).astype(np.float64)

    return wml


# ─────────────────────────────────────────────
# SECTION 2: Image Padding
# ─────────────────────────────────────────────

def pad_to_power2_square(img: np.ndarray):
    """
    Pad image to a square whose side is the next power of 2 >= max(H, W).
    Required by the quadtree algorithm (paper Section 2.1.2).

    Returns
    -------
    padded      : padded image
    orig_h, orig_w : original dimensions for later crop
    """
    h, w = img.shape[:2]
    max_dim = max(h, w)
    size = 1
    while size < max_dim:
        size *= 2

    if img.ndim == 3:
        padded = np.zeros((size, size, img.shape[2]), dtype=img.dtype)
    else:
        padded = np.zeros((size, size), dtype=img.dtype)

    padded[:h, :w] = img
    return padded, h, w


# ─────────────────────────────────────────────
# SECTION 3: Quadtree Decomposition & Detection
# ─────────────────────────────────────────────

def quadtree_detect(gm1: np.ndarray, gm2: np.ndarray,
                    gm_max: np.ndarray, gm_min: np.ndarray,
                    orig_h: int, orig_w: int,
                    threshold: float = 0.98) -> np.ndarray:
    """
    Detect focused regions using quadtree decomposition.
    Implements Algorithm 1 from the paper.

    At each block level, compute:
      FM_i  = sum of gradient values in block i  (Eq. 9)
      MDFM  = FMmax - FMmin                       (Eq. 12)
      SMDG  = sum(gradmax - gradmin) over block   (Eq. 13)

    If MDFM >= 0.98 * SMDG  →  Situation 1: one block focused
    Else                     →  Situation 2: subdivide into 4

    Parameters
    ----------
    gm1, gm2     : WML gradient maps of source images (padded)
    gm_max, gm_min : pixel-wise max/min of gm1, gm2
    orig_h, orig_w : original image dimensions
    threshold    : paper uses 0.98

    Returns
    -------
    decision : (orig_h, orig_w) int map; 1 = take from img1, 2 = from img2
    """
    pad_size = gm1.shape[0]

    # Max decomposition level (Eq. 14)
    max_level = int(np.floor(np.log2(max(orig_h - 1, orig_w - 1)))) + 1
    max_level = min(max_level, int(np.log2(pad_size)))

    decision = np.zeros((pad_size, pad_size), dtype=np.int32)

    # BFS queue: (x_start, y_start, block_size, current_level)
    queue = deque()
    queue.append((0, 0, pad_size, 1))

    while queue:
        x, y, size, level = queue.popleft()

        if size < 2:
            # Leaf: pick the better image
            if gm1[y, x] >= gm2[y, x]:
                decision[y:y+size, x:x+size] = 1
            else:
                decision[y:y+size, x:x+size] = 2
            continue

        # Slice gradient maps for this block
        b1 = gm1[y:y+size, x:x+size]
        b2 = gm2[y:y+size, x:x+size]
        bmax = gm_max[y:y+size, x:x+size]
        bmin = gm_min[y:y+size, x:x+size]

        fm1 = b1.sum()
        fm2 = b2.sum()

        mdfm = abs(fm1 - fm2)                  # Eq. 12
        smdg = bmax.sum() - bmin.sum()         # Eq. 13

        if smdg > 1e-9 and mdfm >= threshold * smdg:
            # Situation 1: assign entire block to more focused image
            if fm1 >= fm2:
                decision[y:y+size, x:x+size] = 1
            else:
                decision[y:y+size, x:x+size] = 2

        elif level < max_level and size >= 4:
            # Situation 2: subdivide into four quadrants
            half = size // 2
            queue.append((x,        y,        half, level + 1))
            queue.append((x + half, y,        half, level + 1))
            queue.append((x,        y + half, half, level + 1))
            queue.append((x + half, y + half, half, level + 1))

        else:
            # At max level or 2×2: assign to better image
            if fm1 >= fm2:
                decision[y:y+size, x:x+size] = 1
            else:
                decision[y:y+size, x:x+size] = 2

    return decision[:orig_h, :orig_w]


# ─────────────────────────────────────────────
# SECTION 4: Post-Processing Filters
# ─────────────────────────────────────────────

def morphological_filter(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    """
    Alternating opening then closing with disk structuring element.
    Paper Section 2.3.1: eliminates small lines/burrs, connects nearby regions.
    Paper uses radius = 3.
    """
    se = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2*radius + 1, 2*radius + 1)
    )
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  se)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, se)
    return closed


def small_region_filter(mask: np.ndarray,
                        orig_h: int, orig_w: int) -> np.ndarray:
    """
    Remove connected components whose area < (M*N)/40.
    Paper Section 2.3.2.
    """
    min_area = (orig_h * orig_w) // 40
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    out = mask.copy()
    for i in range(1, num_labels):          # label 0 = background
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            out[labels == i] = 0
    return out


def reconstruct_fusion(img1: np.ndarray, img2: np.ndarray,
                       decision: np.ndarray,
                       gm1: np.ndarray, gm2: np.ndarray) -> np.ndarray:
    """
    Build the final fused image from the decision map.
    Paper Section 2.3.3 and Equation (19).

    For unclaimed pixels (both dec1 and dec2 = 0 after filtering):
      - Use pixel from image with higher WML gradient (Eq. 19)
      - If gradients equal, use pixel average
    """
    orig_h, orig_w = decision.shape

    # --- Post-process decision map ---
    dec1 = (decision == 1).astype(np.uint8)
    dec2 = (decision == 2).astype(np.uint8)

    dec1 = morphological_filter(dec1, radius=3)
    dec1 = small_region_filter(dec1, orig_h, orig_w)

    dec2 = morphological_filter(dec2, radius=3)
    dec2 = small_region_filter(dec2, orig_h, orig_w)

    # --- Composite ---
    is_color = (img1.ndim == 3)

    if is_color:
        fusion = np.zeros_like(img1, dtype=np.float64)
        for c in range(img1.shape[2]):
            ch1 = img1[:, :, c].astype(np.float64)
            ch2 = img2[:, :, c].astype(np.float64)
            fusion[:, :, c] = (
                np.where(dec1 > 0, ch1, 0) +
                np.where(dec2 > 0, ch2, 0)
            )
    else:
        f1 = img1.astype(np.float64)
        f2 = img2.astype(np.float64)
        fusion = np.where(dec1 > 0, f1, 0) + np.where(dec2 > 0, f2, 0)

    # --- Handle unclaimed pixels (Eq. 19) ---
    unclaimed = (dec1 == 0) & (dec2 == 0)

    if np.any(unclaimed):
        use1 = gm1 >= gm2          # True where img1 has sharper gradient
        use_avg = gm1 == gm2       # True where gradients equal

        if is_color:
            for c in range(img1.shape[2]):
                ch1 = img1[:, :, c].astype(np.float64)
                ch2 = img2[:, :, c].astype(np.float64)
                fill = np.where(use_avg,
                                (ch1 + ch2) / 2.0,
                                np.where(use1, ch1, ch2))
                fusion[:, :, c] = np.where(unclaimed, fill, fusion[:, :, c])
        else:
            f1 = img1.astype(np.float64)
            f2 = img2.astype(np.float64)
            fill = np.where(use_avg, (f1 + f2) / 2.0,
                            np.where(use1, f1, f2))
            fusion = np.where(unclaimed, fill, fusion)

    return np.clip(fusion, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────
# SECTION 5: Main Pipeline
# ─────────────────────────────────────────────

def fuse_images(path1: str, path2: str,
                output_path: str,
                N: int = 8, step: int = 1, T: float = 5.0,
                threshold: float = 0.98,
                verbose: bool = True) -> np.ndarray:
    """
    Full multi-focus image fusion pipeline.

    Parameters
    ----------
    path1, path2  : paths to the two source images
    output_path   : where to save the fused result
    N             : WML window half-size (paper default: 8)
    step          : ML step size (paper default: 1)
    T             : ML noise threshold (paper default: 5)
    threshold     : MDFM/SMDG ratio for Situation 1 (paper: 0.98)
    verbose       : print progress

    Returns
    -------
    fusion : fused image as uint8 array
    """
    # ── Load ──────────────────────────────────
    img1 = cv2.imread(path1, cv2.IMREAD_UNCHANGED)
    img2 = cv2.imread(path2, cv2.IMREAD_UNCHANGED)

    if img1 is None or img2 is None:
        raise FileNotFoundError(f"Cannot load images:\n  {path1}\n  {path2}")

    assert img1.shape == img2.shape, \
        f"Images must have same dimensions: {img1.shape} vs {img2.shape}"

    orig_h, orig_w = img1.shape[:2]
    if verbose:
        print(f"[1/6] Loaded images: {orig_w}×{orig_h}, "
              f"{'color' if img1.ndim == 3 else 'grayscale'}")

    # ── Grayscale for focus computation ───────
    if img1.ndim == 3:
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float64)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float64)
    else:
        gray1 = img1.astype(np.float64)
        gray2 = img2.astype(np.float64)

    # ── Pad to power-of-2 square ──────────────
    gray1_pad, _, _ = pad_to_power2_square(gray1)
    gray2_pad, _, _ = pad_to_power2_square(gray2)
    img1_pad, _, _  = pad_to_power2_square(img1)
    img2_pad, _, _  = pad_to_power2_square(img2)
    pad_size = gray1_pad.shape[0]

    if verbose:
        print(f"[2/6] Padded to {pad_size}×{pad_size}")

    # ── WML gradient maps ─────────────────────
    if verbose:
        print(f"[3/6] Computing WML gradient maps (N={N}, step={step}, T={T})...")

    gm1 = compute_WML(gray1_pad, N, step, T)
    gm2 = compute_WML(gray2_pad, N, step, T)

    gm_max = np.maximum(gm1, gm2)
    gm_min = np.minimum(gm1, gm2)

    # ── Quadtree detection ────────────────────
    if verbose:
        print(f"[4/6] Running quadtree decomposition (threshold={threshold})...")

    decision = quadtree_detect(gm1, gm2, gm_max, gm_min,
                               orig_h, orig_w, threshold)

    # ── Reconstruct fusion image ──────────────
    if verbose:
        print("[5/6] Reconstructing fused image...")

    # Crop gradient maps to original size for reconstruction
    gm1_crop = gm1[:orig_h, :orig_w]
    gm2_crop = gm2[:orig_h, :orig_w]
    img1_crop = img1_pad[:orig_h, :orig_w]
    img2_crop = img2_pad[:orig_h, :orig_w]

    fusion = reconstruct_fusion(img1_crop, img2_crop,
                                decision, gm1_crop, gm2_crop)

    # ── Save ──────────────────────────────────
    cv2.imwrite(output_path, fusion)
    if verbose:
        print(f"[6/6] Saved result → {output_path}")

    return fusion


# ─────────────────────────────────────────────
# SECTION 6: CLI Entry Point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Quadtree Multi-Focus Image Fusion (Bai et al. 2015)"
    )
    parser.add_argument("image1", help="Path to first source image")
    parser.add_argument("image2", help="Path to second source image")
    parser.add_argument("output", help="Path for fused output image")
    parser.add_argument("--N",    type=int,   default=8,    help="WML window half-size (default: 8)")
    parser.add_argument("--step", type=int,   default=1,    help="ML step size (default: 1)")
    parser.add_argument("--T",    type=float, default=5.0,  help="ML noise threshold (default: 5)")
    parser.add_argument("--thr",  type=float, default=0.98, help="MDFM/SMDG threshold (default: 0.98)")

    args = parser.parse_args()

    fuse_images(
        args.image1, args.image2, args.output,
        N=args.N, step=args.step, T=args.T,
        threshold=args.thr, verbose=True
    )