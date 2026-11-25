"""Native-coordinate preprocessing and bounded pair diagnostics.

Enhanced pixels are for matching, not radiometric temperature measurement. Masks
exclude feature centres only: they neither certify a static scene nor exclude
every descriptor's support. This module does not select keyframes or build a map.
"""
from __future__ import annotations

import math
from collections import Counter
from numbers import Integral
from typing import Iterable

import cv2
import numpy as np

VARIANTS = ("raw", "clahe", "gaussian_clahe")
MIN_IMAGE_SIZE = 8
RESIDUAL_CAVEAT = (
    "RANSAC fitted-inlier residual, not independent registration accuracy. "
    "Diagnostic failure does not prove that the images have no overlap."
)


def _image(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("Expected a uint8 image; implicit intensity rescaling is disabled.")
    if image.ndim == 2:
        gray = image.copy()
    elif image.ndim == 3 and image.shape[2] == 3:
        if min(image.shape[:2]) < MIN_IMAGE_SIZE:
            raise ValueError(f"Image height and width must both be at least {MIN_IMAGE_SIZE}.")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Expected an H x W grayscale or H x W x 3 BGR image.")
    if min(gray.shape) < MIN_IMAGE_SIZE:
        raise ValueError(f"Image height and width must both be at least {MIN_IMAGE_SIZE}.")
    return gray


def _fraction(value, name, upper=1.0, *, strict_upper=False):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite nonnegative fraction.") from exc
    if not math.isfinite(value) or value < 0 or value > upper or (strict_upper and value == upper):
        comparison = "less than" if strict_upper else "at most"
        raise ValueError(f"{name} must be finite, nonnegative, and {comparison} {upper}.")
    return value


def preprocess(image, variant="raw", *, clip_limit=2.0, tile_grid=(8, 8),
               gaussian_sigma=0.6, border_fraction=0.005, boxes=(),
               box_padding_fraction=0.0125, chroma_threshold=None,
               chroma_padding_fraction=0.0125):
    """Prepare a uint8 BGR (or grayscale) image without altering its coordinates.

    Border and padding fractions use min(height, width), rounded up. ``boxes``
    contains finite positive-size (x, y, width, height) rectangles in native
    pixels; off-image portions are clipped. Callers must provide predictions or
    other authorized masks, never evaluation ground truth.

    Colored-pixel exclusion is OFF by default because RGB is valid input.
    Explicitly set ``chroma_threshold`` (0..255 channel spread) only for a
    grayscale-thermal display whose colored overlays should be excluded.
    Intensity processing always precedes, and is independent of, mask creation.
    The original image is copied; no calibration or resampling is performed.
    """
    gray = _image(image)
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}.")
    try:
        clip_limit, gaussian_sigma = float(clip_limit), float(gaussian_sigma)
    except (TypeError, ValueError) as exc:
        raise ValueError("clip_limit and gaussian_sigma must be finite positive numbers.") from exc
    if not all(math.isfinite(v) and v > 0 for v in (clip_limit, gaussian_sigma)):
        raise ValueError("clip_limit and gaussian_sigma must be finite positive numbers.")
    try:
        tile_grid = tuple(tile_grid)
    except TypeError as exc:
        raise ValueError("tile_grid must contain two positive integers.") from exc
    if len(tile_grid) != 2 or any(not isinstance(v, Integral) or isinstance(v, bool) or v <= 0
                                   for v in tile_grid):
        raise ValueError("tile_grid must contain two positive integers.")
    tile_grid = tuple(map(int, tile_grid))
    h, w = gray.shape
    if tile_grid[0] > w or tile_grid[1] > h:
        raise ValueError("tile_grid cannot have more tiles than pixels along either axis.")
    border_fraction = _fraction(border_fraction, "border_fraction", 0.5, strict_upper=True)
    box_padding_fraction = _fraction(box_padding_fraction, "box_padding_fraction")
    chroma_padding_fraction = _fraction(chroma_padding_fraction, "chroma_padding_fraction")
    if chroma_threshold is not None:
        try:
            chroma_threshold = float(chroma_threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError("chroma_threshold must be None or a finite value from 0 to 255.") from exc
        if not math.isfinite(chroma_threshold) or not 0 <= chroma_threshold <= 255:
            raise ValueError("chroma_threshold must be None or a finite value from 0 to 255.")
    normalized_boxes = []
    try:
        for box in boxes:
            values = tuple(map(float, box))
            if len(values) != 4 or not all(math.isfinite(v) for v in values):
                raise ValueError("Each box must have four finite xywh values.")
            x, y, bw, bh = values
            if bw <= 0 or bh <= 0 or not math.isfinite(x + bw) or not math.isfinite(y + bh):
                raise ValueError("Box width and height must be positive with finite endpoints.")
            normalized_boxes.append(values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid boxes: {exc}") from exc

    matching = gray.copy()
    if variant == "gaussian_clahe":
        matching = cv2.GaussianBlur(matching, (0, 0), gaussian_sigma,
                                    borderType=cv2.BORDER_REFLECT_101)
    if variant in ("clahe", "gaussian_clahe"):
        matching = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid).apply(matching)

    scale = min(h, w)
    border_px = math.ceil(scale * border_fraction)
    box_padding_px = math.ceil(scale * box_padding_fraction)
    chroma_padding_px = math.ceil(scale * chroma_padding_fraction)
    border_mask = np.full((h, w), 255, dtype=np.uint8)
    if border_px:
        border_mask[:border_px] = border_mask[-border_px:] = 0
        border_mask[:, :border_px] = border_mask[:, -border_px:] = 0
    chroma = np.zeros((h, w), dtype=np.uint8)
    if chroma_threshold is not None and image.ndim == 3:
        blue, green, red = cv2.split(image)
        spread = cv2.subtract(cv2.max(cv2.max(blue, green), red), cv2.min(cv2.min(blue, green), red))
        chroma[spread > chroma_threshold] = 255
        if chroma_padding_px and np.any(chroma):
            kernel = np.ones((2 * chroma_padding_px + 1,) * 2, dtype=np.uint8)
            chroma = cv2.dilate(chroma, kernel)
    valid = border_mask.copy()
    valid[chroma != 0] = 0
    for x, y, bw, bh in normalized_boxes:
        x0 = max(0, min(w, math.floor(x - box_padding_px)))
        y0 = max(0, min(h, math.floor(y - box_padding_px)))
        x1 = max(0, min(w, math.ceil(x + bw + box_padding_px)))
        y1 = max(0, min(h, math.ceil(y + bh + box_padding_px)))
        if x1 > x0 and y1 > y0:
            valid[y0:y1, x0:x1] = 0
    return {
        "original": image.copy(), "original_gray": gray, "matching": matching,
        "valid_mask": valid, "border_mask": border_mask, "chroma_exclusion_mask": chroma,
        "original_to_match": np.eye(3, dtype=np.float64),
        "match_to_original": np.eye(3, dtype=np.float64), "variant": variant,
        "settings": {"clip_limit": clip_limit, "tile_grid": list(tile_grid),
                     "gaussian_sigma": gaussian_sigma, "border_fraction": border_fraction,
                     "border_px": border_px, "box_padding_fraction": box_padding_fraction,
                     "box_padding_px": box_padding_px, "box_count": len(normalized_boxes),
                     "chroma_threshold": chroma_threshold,
                     "chroma_padding_fraction": chroma_padding_fraction,
                     "chroma_padding_px": chroma_padding_px,
                     "mask_semantics": "feature-centre exclusion; descriptor footprints may cross masks"},
    }


def features(prepared, max_features=4000):
    """Return (SIFT keypoint list, float32 descriptors or None).

    Detect on the intact matching image, apply the centre mask, then retain the
    strongest responses up to the explicit cap (0 means unlimited). Computing
    descriptors after this filtering bounds descriptor/matching work and avoids
    pre-mask feature-cap competition. Detection still scales with image size.
    Use the same cap for every preprocessing variant in a comparison.
    """
    if not isinstance(max_features, Integral) or isinstance(max_features, bool) or max_features < 0:
        raise ValueError("max_features must be a nonnegative integer; 0 means unlimited.")
    matching = prepared["matching"]
    gray = _image(matching)
    if matching.ndim != 2:
        raise ValueError("prepared['matching'] must be single-channel uint8.")
    mask = prepared["valid_mask"]
    if not isinstance(mask, np.ndarray) or mask.shape != gray.shape or mask.dtype != np.uint8:
        raise ValueError("prepared['valid_mask'] must be uint8 with the matching image's shape.")
    if not np.any(mask):
        return [], None
    sift = cv2.SIFT_create(nfeatures=0, nOctaveLayers=3, contrastThreshold=0.04,
                           edgeThreshold=10, sigma=1.6)
    keypoints = sift.detect(gray, None)
    if not keypoints:
        return [], None
    h, w = gray.shape
    keep = [i for i, kp in enumerate(keypoints)
            if math.isfinite(kp.pt[0]) and math.isfinite(kp.pt[1])
            and 0 <= kp.pt[0] < w and 0 <= kp.pt[1] < h
            and mask[int(kp.pt[1]), int(kp.pt[0])] != 0]
    if not keep:
        return [], None
    if max_features and len(keep) > max_features:
        keep = sorted(keep, key=lambda i: (-keypoints[i].response, i))[:max_features]
    selected, descriptors = sift.compute(gray, [keypoints[i] for i in keep])
    if descriptors is None or not selected:
        return [], None
    return list(selected), np.ascontiguousarray(descriptors, dtype=np.float32)


def _shape(shape):
    try:
        h, w = shape[:2]
    except (TypeError, ValueError) as exc:
        raise ValueError("Image shape must start with (height, width).") from exc
    if any(not isinstance(v, Integral) or isinstance(v, bool) or v < MIN_IMAGE_SIZE for v in (h, w)):
        raise ValueError(f"Image height and width must be integers of at least {MIN_IMAGE_SIZE}.")
    return int(h), int(w)


def _hull_fraction(points, shape):
    if len(points) < 3:
        return 0.0
    h, w = shape
    return float(cv2.contourArea(cv2.convexHull(np.float32(points))) / (h * w))


def _grid_cells(points, shape):
    h, w = shape
    return len({(max(0, min(3, int(4 * x / w))), max(0, min(3, int(4 * y / h))))
                for x, y in points})


def _project(points, matrix):
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    denominators = homogeneous[:, 2]
    if not np.isfinite(homogeneous).all() or np.any(np.abs(denominators) < 1e-12):
        return None, denominators
    projected = homogeneous[:, :2] / denominators[:, None]
    return (projected if np.isfinite(projected).all() else None), denominators


def match_pair(features_a, features_b, shape_a, shape_b, seed=0,
               ransac_fraction=0.004, max_median_error_fraction=0.003):
    """Fit a diagnostic A-to-B homography with the same settings for all variants.

    RANSAC's forward threshold is ransac_fraction * B's diagonal. Symmetric
    residual fractions average each direction's error divided by that image's
    diagonal. Hull areas and 4x4 grids use each image's own dimensions. Passing
    is a heuristic for this pair, never permission to advance a pipeline stage.
    """
    shape_a, shape_b = _shape(shape_a), _shape(shape_b)
    ransac_fraction = _fraction(ransac_fraction, "ransac_fraction")
    max_median_error_fraction = _fraction(max_median_error_fraction, "max_median_error_fraction")
    if ransac_fraction == 0 or max_median_error_fraction == 0:
        raise ValueError("Diagnostic error fractions must be greater than zero.")
    if not isinstance(seed, Integral) or isinstance(seed, bool):
        raise ValueError("seed must be an integer.")
    seed = int(seed) % 2147483647
    diagonal_a, diagonal_b = math.hypot(*shape_a), math.hypot(*shape_b)
    ka, da = features_a
    kb, db = features_b
    ka, kb = list(ka), list(kb)
    result = {
        "features_a": len(ka), "features_b": len(kb), "mutual_matches": 0,
        "inliers": 0, "inlier_ratio": 0.0, "fitted": False,
        "median_symmetric_error_px": None, "median_symmetric_error_fraction": None,
        "inlier_hull_fraction_a": None, "inlier_hull_fraction_b": None,
        "minimum_inlier_hull_fraction": None,
        "occupied_grid_cells_a": 0, "occupied_grid_cells_b": 0,
        "plausible_corner_mapping": False, "warped_area_ratio": None,
        "diagnostic_pass": False, "failure_reasons": [],
        "homography_a_to_b": None, "inlier_points_a": [], "inlier_points_b": [],
        "shape_a": list(shape_a), "shape_b": list(shape_b),
        "ransac_threshold_px": ransac_fraction * diagonal_b,
        "settings": {"seed": seed, "lowe_ratio": 0.75,
                     "ransac_fraction": ransac_fraction,
                     "max_median_error_fraction": max_median_error_fraction,
                     "minimum_inliers": 20, "minimum_inlier_ratio": 0.5,
                     "minimum_hull_fraction": 0.1, "minimum_grid_cells": 6,
                     "grid_shape": [4, 4], "warped_area_ratio_bounds": [0.25, 4.0]},
        "residual_caveat": RESIDUAL_CAVEAT,
    }

    def fail(reason):
        result["failure_reasons"].append(reason)
        return result

    if da is None or db is None or min(len(ka), len(kb)) < 2:
        return fail("insufficient_descriptors")
    da, db = np.asarray(da), np.asarray(db)
    if (da.ndim != 2 or db.ndim != 2 or len(da) != len(ka) or len(db) != len(kb)
            or da.shape[1] == 0 or da.shape[1] != db.shape[1]
            or not np.issubdtype(da.dtype, np.number) or not np.issubdtype(db.dtype, np.number)):
        return fail("invalid_descriptors")
    if not np.isfinite(da).all() or not np.isfinite(db).all():
        return fail("nonfinite_descriptors")
    da, db = np.ascontiguousarray(da, dtype=np.float32), np.ascontiguousarray(db, dtype=np.float32)
    if not np.isfinite(da).all() or not np.isfinite(db).all():
        return fail("nonfinite_descriptors")
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def ratio_matches(first, second):
        return {pair[0].queryIdx: pair[0].trainIdx for pair in matcher.knnMatch(first, second, k=2)
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance}

    try:
        ab, ba = ratio_matches(da, db), ratio_matches(db, da)
    except cv2.error:
        return fail("descriptor_matching_failed")
    ids = sorted((i, j) for i, j in ab.items() if ba.get(j) == i)
    result["mutual_matches"] = len(ids)
    if len(ids) < 4:
        return fail("insufficient_mutual_matches")
    try:
        pa = np.asarray([ka[i].pt for i, _ in ids], dtype=np.float64)
        pb = np.asarray([kb[j].pt for _, j in ids], dtype=np.float64)
    except (AttributeError, TypeError, ValueError):
        return fail("invalid_keypoints")
    if pa.shape != (len(ids), 2) or pb.shape != (len(ids), 2):
        return fail("invalid_keypoints")
    for points, (h, w) in ((pa, shape_a), (pb, shape_b)):
        if not np.isfinite(points).all():
            return fail("nonfinite_keypoints")
        if np.any(points < 0) or np.any(points[:, 0] >= w) or np.any(points[:, 1] >= h):
            return fail("keypoints_outside_image")
        if len(np.unique(points, axis=0)) < 4 or _hull_fraction(points, (h, w)) <= 1e-10:
            return fail("degenerate_match_geometry")
    try:
        cv2.setRNGSeed(seed)
        matrix, inlier_mask = cv2.findHomography(
            pa, pb, cv2.RANSAC, result["ransac_threshold_px"], maxIters=5000, confidence=0.999)
    except cv2.error:
        return fail("homography_fit_failed")
    if matrix is None or inlier_mask is None or not np.isfinite(matrix).all():
        return fail("homography_fit_failed")
    norm = np.linalg.norm(matrix)
    if not math.isfinite(norm) or norm == 0:
        return fail("degenerate_homography")
    matrix = matrix / (matrix[2, 2] if abs(matrix[2, 2]) > 1e-12 else norm)
    sa, sb = np.diag([1 / diagonal_a, 1 / diagonal_a, 1.0]), np.diag([1 / diagonal_b, 1 / diagonal_b, 1.0])
    try:
        condition = np.linalg.cond(sb @ matrix @ np.linalg.inv(sa))
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return fail("degenerate_homography")
    if not math.isfinite(condition) or condition > 1e12 or not np.isfinite(inverse).all():
        return fail("degenerate_homography")
    keep = inlier_mask.ravel().astype(bool)
    qa, qb = pa[keep], pb[keep]
    if len(qa) < 4:
        return fail("insufficient_fitted_inliers")
    hull_a, hull_b = _hull_fraction(qa, shape_a), _hull_fraction(qb, shape_b)
    if min(hull_a, hull_b) <= 1e-10:
        return fail("degenerate_inlier_geometry")
    predicted_b, _ = _project(qa, matrix)
    predicted_a, _ = _project(qb, inverse)
    if predicted_a is None or predicted_b is None:
        return fail("nonfinite_projection")
    forward = np.linalg.norm(predicted_b - qb, axis=1)
    backward = np.linalg.norm(predicted_a - qa, axis=1)
    symmetric_px = 0.5 * (forward + backward)
    symmetric_fraction = 0.5 * (forward / diagonal_b + backward / diagonal_a)
    if not np.isfinite(symmetric_px).all() or not np.isfinite(symmetric_fraction).all():
        return fail("nonfinite_residual")
    ha, wa = shape_a
    hb, wb = shape_b
    corners = np.asarray([[0, 0], [wa - 1, 0], [wa - 1, ha - 1], [0, ha - 1]], dtype=np.float64)
    warped, denominators = _project(corners, matrix)
    area_ratio, plausible = None, False
    if (warped is not None and np.max(np.abs(warped)) < 1e12
            and (np.all(denominators > 0) or np.all(denominators < 0))):
        contour = np.float32(warped)
        signed_area = cv2.contourArea(contour, oriented=True)
        area_ratio = float(abs(signed_area) / ((wb - 1) * (hb - 1)))
        plausible = bool(cv2.isContourConvex(contour) and signed_area > 0 and 0.25 < area_ratio < 4.0)
    cells_a, cells_b = _grid_cells(qa, shape_a), _grid_cells(qb, shape_b)
    median_px, median_fraction = float(np.median(symmetric_px)), float(np.median(symmetric_fraction))
    ratio = len(qa) / len(ids)
    result.update({"fitted": True, "inliers": len(qa), "inlier_ratio": ratio,
                   "median_symmetric_error_px": median_px,
                   "median_symmetric_error_fraction": median_fraction,
                   "inlier_hull_fraction_a": hull_a, "inlier_hull_fraction_b": hull_b,
                   "minimum_inlier_hull_fraction": min(hull_a, hull_b),
                   "occupied_grid_cells_a": cells_a, "occupied_grid_cells_b": cells_b,
                   "plausible_corner_mapping": plausible, "warped_area_ratio": area_ratio,
                   "homography_a_to_b": matrix.tolist(),
                   "inlier_points_a": qa.tolist(), "inlier_points_b": qb.tolist()})
    for condition, reason in (
        (len(qa) < 20, "too_few_inliers"), (ratio < 0.5, "low_inlier_ratio"),
        (min(hull_a, hull_b) < 0.1, "limited_inlier_hull_coverage"),
        (min(cells_a, cells_b) < 6, "limited_inlier_grid_coverage"),
        (median_fraction > max_median_error_fraction, "high_fitted_residual"),
        (not plausible, "implausible_corner_mapping"),
    ):
        if condition:
            result["failure_reasons"].append(reason)
    result["diagnostic_pass"] = not result["failure_reasons"]
    return result


def aggregate(rows: Iterable[dict]):
    """JSON-safe pair summary; fit-dependent medians/minima are None without fits.

    Inlier/match counts include every diagnostic pair, including failed fits.
    Hull, grid and residual summaries include fitted pairs only; counts expose
    that denominator rather than presenting failed fits as zero-error success.
    """
    rows = list(rows)
    fitted = [r for r in rows if r.get("fitted", r.get("median_symmetric_error_px") is not None)]

    def numbers(source, key):
        values = []
        for row in source:
            value = row.get(key)
            if value is not None:
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    values.append(value)
        return values

    def median(source, key):
        values = numbers(source, key)
        return float(np.median(values)) if values else None

    def minimum(source, key):
        values = numbers(source, key)
        return min(values) if values else None

    reasons = Counter(reason for row in rows for reason in row.get("failure_reasons", []))
    return {
        "pairs": len(rows), "diagnostic_passes": sum(bool(r.get("diagnostic_pass")) for r in rows),
        "fitted_pairs": len(fitted), "unfitted_pairs": len(rows) - len(fitted),
        "median_mutual_matches": median(rows, "mutual_matches"),
        "median_inliers": median(rows, "inliers"), "minimum_inliers": minimum(rows, "inliers"),
        "median_inlier_ratio": median(rows, "inlier_ratio"),
        "median_inlier_hull_fraction": median(fitted, "minimum_inlier_hull_fraction"),
        "minimum_inlier_hull_fraction": minimum(fitted, "minimum_inlier_hull_fraction"),
        "minimum_occupied_grid_cells_a": minimum(fitted, "occupied_grid_cells_a"),
        "minimum_occupied_grid_cells_b": minimum(fitted, "occupied_grid_cells_b"),
        "median_pair_error_px": median(fitted, "median_symmetric_error_px"),
        "median_pair_error_fraction": median(fitted, "median_symmetric_error_fraction"),
        "failure_reason_counts": dict(sorted(reasons.items())),
        "error_aggregation": "Residual, hull and grid summaries use fitted pairs only; counts use every pair. " + RESIDUAL_CAVEAT,
    }


def scene_change_score(image_a, image_b):
    """Return a dict with a [0, 1] appearance cue and its two components.

    Average a 32-bin grayscale histogram Hellinger distance and mean absolute
    difference after resizing each image to 64x64. Motion, exposure/AGC changes,
    or illumination can raise this score even with valid overlap. Similar scenes
    can score low despite a cut. Never discard pairs solely on this value.
    """
    a, b = _image(image_a), _image(image_b)
    hist_a = np.histogram(a, bins=32, range=(0, 256))[0].astype(np.float64) / a.size
    hist_b = np.histogram(b, bins=32, range=(0, 256))[0].astype(np.float64) / b.size
    histogram_distance = math.sqrt(max(0.0, 1.0 - float(np.sqrt(hist_a * hist_b).sum())))
    small_a = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float64)
    small_b = cv2.resize(b, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float64)
    appearance_distance = float(np.mean(np.abs(small_a - small_b)) / 255.0)
    return {
        "score": float(np.clip(0.5 * (histogram_distance + appearance_distance), 0.0, 1.0)),
        "histogram_distance": float(np.clip(histogram_distance, 0.0, 1.0)),
        "appearance_distance": float(np.clip(appearance_distance, 0.0, 1.0)),
        "caveat": "Appearance-discontinuity cue only: motion or AGC may raise it; "
                  "a cut may score low. Do not discard pairs or infer no overlap from this score.",
    }
