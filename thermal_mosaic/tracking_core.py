"""Bounded optical-flow tracking, SIFT recovery and keyframe motion cues.

All transforms map native A pixels to native B pixels. Pair diagnostics describe
a local planar fit; they do not establish global/map accuracy or static content.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Integral

import cv2
import numpy as np

from .processing import (
    RESIDUAL_CAVEAT, _grid_cells, _hull_fraction, _image, _project, _shape,
    features, match_pair,
)

DEFAULT_CONFIG = {
    "lk_max_points": 1200, "lk_grid_rows": 6, "lk_grid_cols": 8,
    "lk_quality_level": 0.01, "lk_min_distance_fraction": 0.006,
    "lk_window_fraction": 0.04, "lk_pyramid_levels": 3,
    "forward_backward_fraction": 0.002, "ransac_fraction": 0.004,
    "max_median_error_fraction": 0.003, "max_features": 4000, "seed": 0, "threads": 2,
    "min_overlap": 0.70, "displacement_fraction": 0.12,
    "rotation_degrees": 12.0, "max_interval": 3.0,
}


def _config(config):
    if config is not None and not isinstance(config, Mapping):
        raise ValueError("Tracking config must be a mapping or None.")
    result = {**DEFAULT_CONFIG, **(config or {})}
    for key, low, high in (
        ("lk_max_points", 1, 1200), ("lk_grid_rows", 1, 64), ("lk_grid_cols", 1, 64),
        ("lk_pyramid_levels", 0, 8), ("max_features", 0, None), ("threads", 1, None),
    ):
        value = result[key]
        if (not isinstance(value, Integral) or isinstance(value, bool) or value < low
                or (high is not None and value > high)):
            raise ValueError(f"{key} must be an integer in [{low}, {high or 'unbounded'}].")
        result[key] = int(value)
    if not isinstance(result["seed"], Integral) or isinstance(result["seed"], bool):
        raise ValueError("seed must be an integer.")
    result["seed"] = int(result["seed"]) % 2147483647
    for key in ("lk_quality_level", "lk_min_distance_fraction", "lk_window_fraction",
                "forward_backward_fraction", "ransac_fraction", "max_median_error_fraction",
                "min_overlap", "displacement_fraction", "rotation_degrees", "max_interval"):
        try:
            value = float(result[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be a finite positive number.") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a finite positive number.")
        result[key] = value
    for key in ("lk_quality_level", "lk_min_distance_fraction", "lk_window_fraction",
                "forward_backward_fraction", "ransac_fraction", "max_median_error_fraction", "min_overlap"):
        if result[key] > 1:
            raise ValueError(f"{key} must not exceed 1.")
    return result


def _prepared(prepared):
    matching = prepared["matching"]
    gray = _image(matching)
    mask = prepared["valid_mask"]
    if matching.ndim != 2:
        raise ValueError("prepared['matching'] must be single-channel uint8.")
    if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.shape != gray.shape:
        raise ValueError("prepared['valid_mask'] must be a uint8 array matching image dimensions.")
    return gray, mask


def _empty(shape_a, shape_b, cfg, reason=None):
    # Reuse the public empty-result schema without descriptor work.
    result = match_pair(([], None), ([], None), shape_a, shape_b, seed=cfg["seed"],
                        ransac_fraction=cfg["ransac_fraction"],
                        max_median_error_fraction=cfg["max_median_error_fraction"])
    result["failure_reasons"] = [reason] if reason else []
    return result


def _fit_points(pa, pb, shape_a, shape_b, cfg):
    """Fit known correspondences, using processing.match_pair's quality rules."""
    shape_a, shape_b = _shape(shape_a), _shape(shape_b)
    result = _empty(shape_a, shape_b, cfg)

    def fail(reason):
        result["failure_reasons"].append(reason)
        return result

    pa, pb = np.asarray(pa, dtype=np.float64), np.asarray(pb, dtype=np.float64)
    if pa.ndim != 2 or pb.shape != pa.shape or pa.shape[1:] != (2,):
        return fail("invalid_correspondences")
    result.update(features_a=len(pa), features_b=len(pb), mutual_matches=len(pa))
    if len(pa) < 4:
        return fail("insufficient_correspondences")
    for points, shape in ((pa, shape_a), (pb, shape_b)):
        h, w = shape
        if not np.isfinite(points).all():
            return fail("nonfinite_keypoints")
        if np.any(points < 0) or np.any(points[:, 0] >= w) or np.any(points[:, 1] >= h):
            return fail("keypoints_outside_image")
        if len(np.unique(points, axis=0)) < 4 or _hull_fraction(points, shape) <= 1e-10:
            return fail("degenerate_match_geometry")
    try:
        cv2.setRNGSeed(cfg["seed"])
        matrix, inlier_mask = cv2.findHomography(
            pa, pb, cv2.RANSAC, result["ransac_threshold_px"], maxIters=5000, confidence=0.999)
    except cv2.error:
        return fail("homography_fit_failed")
    if matrix is None or inlier_mask is None or not np.isfinite(matrix).all():
        return fail("homography_fit_failed")
    norm = float(np.linalg.norm(matrix))
    if not math.isfinite(norm) or norm == 0:
        return fail("degenerate_homography")
    matrix /= matrix[2, 2] if abs(matrix[2, 2]) > 1e-12 else norm
    da, db = math.hypot(*shape_a), math.hypot(*shape_b)
    sa, sb = np.diag([1 / da, 1 / da, 1.0]), np.diag([1 / db, 1 / db, 1.0])
    try:
        inverse = np.linalg.inv(matrix)
        condition = float(np.linalg.cond(sb @ matrix @ np.linalg.inv(sa)))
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
    pred_b, _ = _project(qa, matrix)
    pred_a, _ = _project(qb, inverse)
    if pred_a is None or pred_b is None:
        return fail("nonfinite_projection")
    forward = np.linalg.norm(pred_b - qb, axis=1)
    backward = np.linalg.norm(pred_a - qa, axis=1)
    errors_px = 0.5 * (forward + backward)
    errors_fraction = 0.5 * (forward / db + backward / da)
    if not np.isfinite(errors_px).all() or not np.isfinite(errors_fraction).all():
        return fail("nonfinite_residual")
    ha, wa = shape_a
    hb, wb = shape_b
    corners = np.array([[0, 0], [wa - 1, 0], [wa - 1, ha - 1], [0, ha - 1]], dtype=np.float64)
    warped, denominators = _project(corners, matrix)
    area_ratio, plausible = None, False
    if (warped is not None and np.max(np.abs(warped)) < 1e12
            and (np.all(denominators > 0) or np.all(denominators < 0))):
        contour = np.float32(warped)
        signed_area = cv2.contourArea(contour, oriented=True)
        area_ratio = float(abs(signed_area) / ((wb - 1) * (hb - 1)))
        plausible = bool(cv2.isContourConvex(contour) and signed_area > 0 and 0.25 < area_ratio < 4)
    cells_a, cells_b = _grid_cells(qa, shape_a), _grid_cells(qb, shape_b)
    median_px = float(np.median(errors_px))
    median_fraction = float(np.median(errors_fraction))
    ratio = len(qa) / len(pa)
    result.update(fitted=True, inliers=len(qa), inlier_ratio=ratio,
                  median_symmetric_error_px=median_px, median_symmetric_error_fraction=median_fraction,
                  inlier_hull_fraction_a=hull_a, inlier_hull_fraction_b=hull_b,
                  minimum_inlier_hull_fraction=min(hull_a, hull_b),
                  occupied_grid_cells_a=cells_a, occupied_grid_cells_b=cells_b,
                  plausible_corner_mapping=plausible, warped_area_ratio=area_ratio,
                  homography_a_to_b=matrix.tolist(), inlier_points_a=qa.tolist(), inlier_points_b=qb.tolist())
    for condition, reason in (
        (len(qa) < 20, "too_few_inliers"), (ratio < 0.5, "low_inlier_ratio"),
        (min(hull_a, hull_b) < 0.1, "limited_inlier_hull_coverage"),
        (min(cells_a, cells_b) < 6, "limited_inlier_grid_coverage"),
        (median_fraction > cfg["max_median_error_fraction"], "high_fitted_residual"),
        (not plausible, "implausible_corner_mapping"),
    ):
        if condition:
            result["failure_reasons"].append(reason)
    result["diagnostic_pass"] = not result["failure_reasons"]
    result["residual_caveat"] = RESIDUAL_CAVEAT
    return result


def _grid_points(gray, mask, cfg):
    """Allocate the bounded point budget evenly across occupied image tiles."""
    h, w = gray.shape
    rows, cols = min(cfg["lk_grid_rows"], h // 3), min(cfg["lk_grid_cols"], w // 3)
    count = rows * cols
    # At most one extra point per tile; budget never exceeds lk_max_points.
    budget = cfg["lk_max_points"]
    base, extra = divmod(budget, count)
    ys, xs = np.linspace(0, h, rows + 1, dtype=int), np.linspace(0, w, cols + 1, dtype=int)
    points = []
    for r in range(rows):
        for c in range(cols):
            tile_index = r * cols + c
            limit = base + (tile_index < extra)
            if limit == 0:
                continue
            y0, y1, x0, x1 = ys[r], ys[r + 1], xs[c], xs[c + 1]
            tile_mask = mask[y0:y1, x0:x1]
            if not np.any(tile_mask):
                continue
            detected = cv2.goodFeaturesToTrack(
                gray[y0:y1, x0:x1], maxCorners=int(limit), qualityLevel=cfg["lk_quality_level"],
                minDistance=max(1.0, math.hypot(h, w) * cfg["lk_min_distance_fraction"]),
                mask=tile_mask, blockSize=3, useHarrisDetector=False)
            if detected is not None:
                points.extend(detected.reshape(-1, 2) + np.array([x0, y0], dtype=np.float32))
    return np.asarray(points, dtype=np.float32).reshape(-1, 2)


def _mask_valid(points, mask):
    h, w = mask.shape
    valid = np.isfinite(points).all(axis=1)
    valid &= (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
    selected = np.flatnonzero(valid)
    if len(selected):
        pixel = np.floor(points[selected]).astype(np.int64)
        valid[selected] &= mask[pixel[:, 1], pixel[:, 0]] != 0
    return valid


def _lk_pair(prepared_a, prepared_b, cfg):
    a, mask_a = _prepared(prepared_a)
    b, mask_b = _prepared(prepared_b)
    result = _empty(a.shape, b.shape, cfg)
    result["method"] = "lk"
    counters = {"source_points": 0, "forward_valid_points": 0, "backward_valid_points": 0,
                "fb_consistent_points": 0, "lk_inliers": 0, "sift_fallback_used": False,
                "source_mask_valid_pixels": int(np.count_nonzero(mask_a)),
                "target_mask_valid_pixels": int(np.count_nonzero(mask_b))}
    result["tracking_counters"] = counters
    fb_threshold = cfg["forward_backward_fraction"] * math.hypot(*a.shape)
    window = max(5, int(round(min(a.shape) * cfg["lk_window_fraction"])) | 1)
    result["tracking_settings"] = {key: cfg[key] for key in DEFAULT_CONFIG if key.startswith("lk_")}
    result["tracking_settings"].update(forward_backward_fraction=cfg["forward_backward_fraction"],
                                       forward_backward_threshold_px=fb_threshold, window_size_px=window,
                                       opencv_threads=cfg["threads"])

    def fail(reason):
        result["failure_reasons"] = [reason]
        return result

    if a.shape != b.shape:
        return fail("lk_requires_equal_image_dimensions")
    if not np.any(mask_a) or not np.any(mask_b):
        return fail("empty_valid_mask")
    try:
        source = _grid_points(a, mask_a, cfg)
        counters["source_points"] = len(source)
        if len(source) < 4:
            return fail("insufficient_lk_corners")
        options = {"winSize": (window, window), "maxLevel": cfg["lk_pyramid_levels"],
                   "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)}
        forward, status, _ = cv2.calcOpticalFlowPyrLK(a, b, source[:, None, :], None, **options)
        if forward is None or status is None:
            return fail("lk_forward_failed")
        target = forward.reshape(-1, 2)
        forward_valid = status.ravel().astype(bool) & _mask_valid(source, mask_a) & _mask_valid(target, mask_b)
        source, target = source[forward_valid], target[forward_valid]
        counters["forward_valid_points"] = len(source)
        if len(source) < 4:
            return fail("insufficient_forward_tracks")
        reverse, backward_status, _ = cv2.calcOpticalFlowPyrLK(b, a, target[:, None, :], None, **options)
        if reverse is None or backward_status is None:
            return fail("lk_backward_failed")
        reverse = reverse.reshape(-1, 2)
        backward_valid = backward_status.ravel().astype(bool) & _mask_valid(reverse, mask_a)
        counters["backward_valid_points"] = int(np.count_nonzero(backward_valid))
        discrepancy = np.linalg.norm(reverse.astype(np.float64) - source, axis=1)
        keep = backward_valid & np.isfinite(discrepancy) & (discrepancy <= fb_threshold)
        source, target = source[keep], target[keep]
        counters["fb_consistent_points"] = len(source)
    except cv2.error:
        return fail("lk_opencv_failure")
    fit = _fit_points(source, target, a.shape, b.shape, cfg)
    result.update(fit)
    result["features_a"] = counters["source_points"]
    result["features_b"] = counters["forward_valid_points"]
    counters["lk_inliers"] = result["inliers"]
    return result


def direct_pair(prepared_a, prepared_b, config=None):
    """Independent direct SIFT pair fit, capped at 4000 descriptors by default."""
    cfg = _config(config)
    a, _ = _prepared(prepared_a)
    b, _ = _prepared(prepared_b)
    cv2.setNumThreads(cfg["threads"])
    fa, fb = features(prepared_a, cfg["max_features"]), features(prepared_b, cfg["max_features"])
    result = match_pair(fa, fb, a.shape, b.shape, seed=cfg["seed"],
                        ransac_fraction=cfg["ransac_fraction"],
                        max_median_error_fraction=cfg["max_median_error_fraction"])
    result["method"] = "direct_sift"
    result["tracking_counters"] = {"sift_features_a": len(fa[0]), "sift_features_b": len(fb[0]),
                                   "sift_fallback_used": False}
    result["settings"]["max_features"] = cfg["max_features"]
    result["settings"]["opencv_threads"] = cfg["threads"]
    return result


def _compact_attempt(diagnostic):
    """Retain fit evidence without nesting point arrays or previous attempts."""
    omitted = {"inlier_points_a", "inlier_points_b", "sift_diagnostic", "lk_diagnostic"}
    return {key: value for key, value in diagnostic.items() if key not in omitted}


def verify_keyframe_pair(prepared_a, prepared_b, config=None):
    """Verify endpoints with SIFT, then fresh direct LK if SIFT fails its gates.

    LK detects new corners on A and reads the original prepared endpoint pair.
    There is no composed homography, prewarp, or initialized flow. Its existing
    forward/backward, endpoint-mask and homography-quality gates are unchanged.
    Both failed attempts remain explicit; selecting one for display never makes
    it trusted. ``direct_pair`` itself remains the pure-SIFT primitive.
    """
    cfg = _config(config)
    sift = direct_pair(prepared_a, prepared_b, cfg)
    if sift["diagnostic_pass"]:
        return sift
    cv2.setNumThreads(cfg["threads"])
    lk = _lk_pair(prepared_a, prepared_b, cfg)
    lk["method"] = "direct_lk_fallback"
    if lk["diagnostic_pass"]:
        result = dict(lk)
    else:
        def failure_rank(diagnostic):
            # Display preference only. Acceptance still requires every gate.
            hull = diagnostic.get("minimum_inlier_hull_fraction")
            return (bool(diagnostic.get("fitted")),
                    -len(diagnostic.get("failure_reasons", [])),
                    float(hull) if hull is not None and math.isfinite(float(hull)) else -1.0,
                    int(diagnostic.get("inliers", 0)))
        result = dict(max((sift, lk), key=failure_rank))
        result["diagnostic_pass"] = False
        result["lk_diagnostic"] = _compact_attempt(lk)
        result["failure_selection_basis"] = (
            "Display the fitted attempt with fewer failed gates, then greater hull coverage/inlier count; "
            "both attempts failed verification."
        )
    result["sift_diagnostic"] = _compact_attempt(sift)
    result["direct_lk_fallback_attempted"] = True
    sift_counts = sift.get("tracking_counters", {})
    result["tracking_counters"] = {
        **result.get("tracking_counters", {}),
        "sift_features_a": sift_counts.get("sift_features_a", sift.get("features_a", 0)),
        "sift_features_b": sift_counts.get("sift_features_b", sift.get("features_b", 0)),
        "direct_lk_fallback_used": True,
    }
    result["verification_initialization"] = "fresh endpoint features and flow; no composed transform or prewarp"
    return result


def track_pair(prepared_a, prepared_b, config=None):
    """Grid-distributed forward/backward LK, with direct SIFT on diagnostic failure.

    Masks apply at both tracked endpoints and reverse endpoints. Descriptor or
    optical-flow windows can still cross exclusions. Inputs are never modified.
    Failed LK results remain in ``lk_diagnostic`` when a fallback is attempted.
    """
    cfg = _config(config)
    cv2.setNumThreads(cfg["threads"])
    lk = _lk_pair(prepared_a, prepared_b, cfg)
    if lk["diagnostic_pass"]:
        return lk
    result = direct_pair(prepared_a, prepared_b, cfg)
    result["method"] = "sift_fallback"
    result["tracking_counters"] = {**lk["tracking_counters"], **result["tracking_counters"],
                                   "sift_fallback_used": True}
    result["lk_diagnostic"] = lk
    return result


def geometry_motion(H, shape_a, shape_b):
    """Describe finite planar motion, independently of pair-fit confidence.

    Overlap is intersection(transformed A footprint, B)/min(the two areas),
    clamped to [0,1]. Displacement uses a 5x5 grid against the same relative
    image locations, divided by B's diagonal. Rotation is the local polar angle
    at A's centre; scale is sqrt(Jacobian determinant), adjusted for image
    diagonal ratio. Perspective makes these local summaries approximate.
    """
    result = {"valid": False, "overlap_fraction": None, "displacement_fraction": None,
              "rotation_degrees": None, "scale": None, "failure_reasons": []}

    def fail(reason):
        result["failure_reasons"] = [reason]
        return result

    try:
        ha, wa = _shape(shape_a)
        hb, wb = _shape(shape_b)
        matrix = np.asarray(H, dtype=np.float64)
    except (TypeError, ValueError):
        return fail("invalid_geometry_input")
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return fail("nonfinite_or_invalid_homography")
    magnitude = float(np.max(np.abs(matrix)))
    if magnitude == 0:
        return fail("degenerate_homography")
    matrix = matrix / magnitude
    try:
        sa = np.diag([1 / math.hypot(ha, wa), 1 / math.hypot(ha, wa), 1.0])
        sb = np.diag([1 / math.hypot(hb, wb), 1 / math.hypot(hb, wb), 1.0])
        condition = float(np.linalg.cond(sb @ matrix @ np.linalg.inv(sa)))
    except np.linalg.LinAlgError:
        return fail("degenerate_homography")
    if not math.isfinite(condition) or condition > 1e12:
        return fail("degenerate_homography")
    corners = np.array([[0, 0], [wa - 1, 0], [wa - 1, ha - 1], [0, ha - 1]], dtype=np.float64)
    warped, denominators = _project(corners, matrix)
    if (warped is None or np.max(np.abs(warped)) >= 1e12
            or not (np.all(denominators > 0) or np.all(denominators < 0))):
        return fail("invalid_footprint_projection")
    footprint = np.float32(warped)
    area_a = float(cv2.contourArea(footprint, oriented=True))
    area_b = float((wb - 1) * (hb - 1))
    if not cv2.isContourConvex(footprint) or area_a <= 1e-10:
        return fail("nonconvex_or_reflected_footprint")
    target = np.float32([[0, 0], [wb - 1, 0], [wb - 1, hb - 1], [0, hb - 1]])
    try:
        intersection, _ = cv2.intersectConvexConvex(footprint, target)
    except cv2.error:
        return fail("footprint_intersection_failed")
    if not math.isfinite(float(intersection)):
        return fail("nonfinite_footprint_intersection")
    grid = np.array([(x, y) for y in np.linspace(0, ha - 1, 5)
                     for x in np.linspace(0, wa - 1, 5)], dtype=np.float64)
    moved, _ = _project(grid, matrix)
    if moved is None:
        return fail("invalid_grid_projection")
    expected = grid * np.array([(wb - 1) / (wa - 1), (hb - 1) / (ha - 1)])
    displacement = float(np.median(np.linalg.norm(moved - expected, axis=1)) / math.hypot(hb, wb))
    centre = np.array([(wa - 1) / 2, (ha - 1) / 2, 1.0])
    projected = matrix @ centre
    denominator = projected[2]
    if abs(denominator) < 1e-12:
        return fail("invalid_centre_projection")
    jacobian = (matrix[:2, :2] * denominator - projected[:2, None] * matrix[2, :2]) / denominator**2
    determinant = float(np.linalg.det(jacobian))
    if not np.isfinite(jacobian).all() or not math.isfinite(determinant) or determinant <= 0:
        return fail("invalid_local_jacobian")
    rotation = math.degrees(math.atan2(jacobian[1, 0] - jacobian[0, 1], jacobian[0, 0] + jacobian[1, 1]))
    scale = math.sqrt(determinant) * math.hypot(ha, wa) / math.hypot(hb, wb)
    if not all(math.isfinite(v) for v in (rotation, scale, displacement)):
        return fail("nonfinite_motion")
    result.update(valid=True, overlap_fraction=float(np.clip(intersection / min(area_a, area_b), 0, 1)),
                  displacement_fraction=displacement, rotation_degrees=rotation, scale=scale)
    return result


def keyframe_reasons(motion, age, config=None):
    """Return threshold reasons; orchestration decides whether to commit a frame.

    A failed geometry cue yields ``invalid_geometry`` and must not be mistaken
    for a trusted new keyframe. ``age`` is elapsed timestamp seconds, not frames.
    """
    cfg = _config(config)
    try:
        age = float(age)
    except (TypeError, ValueError) as exc:
        raise ValueError("age must be finite, nonnegative elapsed seconds.") from exc
    if not math.isfinite(age) or age < 0:
        raise ValueError("age must be finite, nonnegative elapsed seconds.")
    if not isinstance(motion, Mapping) or not motion.get("valid"):
        return ["invalid_geometry"]
    try:
        overlap, displacement, rotation = (float(motion[key]) for key in
                                           ("overlap_fraction", "displacement_fraction", "rotation_degrees"))
    except (KeyError, TypeError, ValueError):
        return ["invalid_geometry"]
    if not all(math.isfinite(v) for v in (overlap, displacement, rotation)) or not 0 <= overlap <= 1 or displacement < 0:
        return ["invalid_geometry"]
    reasons = []
    if overlap < cfg["min_overlap"]:
        reasons.append("low_overlap")
    if displacement >= cfg["displacement_fraction"]:
        reasons.append("displacement")
    if abs(rotation) >= cfg["rotation_degrees"]:
        reasons.append("rotation")
    if age >= cfg["max_interval"] or math.isclose(age, cfg["max_interval"], rel_tol=0.0, abs_tol=1e-9):
        reasons.append("max_interval")
    return reasons
