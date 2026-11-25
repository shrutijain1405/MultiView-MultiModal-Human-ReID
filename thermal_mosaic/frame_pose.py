from __future__ import annotations

import math
from numbers import Integral

import cv2
import numpy as np

from .plane_geometry import PLANE_POLICY, project_world


POSE_POLICY = {
    'name': 'fixed_camera_landmark_pnp_v1',
    'minimum_inliers': 15,
    'minimum_inlier_fraction': 0.5,
    'max_ransac_error_diagonal_fraction': 0.004,
    'max_median_error_diagonal_fraction': 0.0015,
    'max_p90_error_diagonal_fraction': 0.003,
    'minimum_positive_depth_ransac_fraction': 0.95,
    'coverage_grid_side': 4,
    'minimum_occupied_cells': 4,
    'minimum_hull_area_fraction': 0.02,
    'minimum_robust_span_fraction': 0.15,
    'robust_span_percentiles': [10, 90],
    'reprojection_histogram_edges_diagonal_fraction': [0.0, 0.0005, 0.001, 0.002, 0.003, 0.004],
    'ransac_confidence': 0.999,
    'ransac_min_trials': 50,
    'ransac_max_trials': 1000,
    'ransac_threads': 1,
    'refinement_max_iterations': 30,
    'refinement_loss_scale_diagonal_fraction': 0.0015,
    'pixel_coordinates': 'COLMAP corner origin, first pixel center (0.5, 0.5).',
}


def _coordinates(values, dimensions, name):
    coordinates = np.asarray(values, dtype=np.float64)
    if coordinates.shape == (0,):
        coordinates = coordinates.reshape(0, dimensions)
    if coordinates.ndim != 2 or coordinates.shape[1] != dimensions or not np.isfinite(coordinates).all():
        raise ValueError(f'{name} must be a finite N x {dimensions} array.')
    return coordinates


def _landmark_ids(values, count):
    ids = list(values)
    if len(ids) != count or any(not isinstance(value, Integral) or isinstance(value, bool) or value < 0 for value in ids):
        raise ValueError('Supply one nonnegative integer COLMAP point ID per correspondence.')
    ids = [int(value) for value in ids]
    if len(set(ids)) != count:
        raise ValueError('A COLMAP point ID may occur only once per frame.')
    return ids


def _coverage(xy, width, height):
    scaled = xy / [width, height]
    side = POSE_POLICY['coverage_grid_side']
    cells = np.floor(scaled * side).astype(np.int64)
    indices = cells[:, 1] * side + cells[:, 0]
    counts = np.bincount(indices, minlength=side * side).reshape(side, side)
    bounds = np.percentile(scaled, POSE_POLICY['robust_span_percentiles'], axis=0)
    area = cv2.contourArea(cv2.convexHull(scaled.astype(np.float32))) if len(scaled) >= 3 else 0.0
    return {
        'grid_counts_yx': counts.tolist(),
        'occupied_grid_cells': int(np.count_nonzero(counts)),
        'hull_area_fraction': float(area),
        'robust_span_xy_fraction': (bounds[1] - bounds[0]).tolist(),
    }


def _residual_summary(errors, diagonal):
    if len(errors) == 0:
        return None
    percentiles = np.percentile(errors, [50, 90, 95, 100])
    edges = POSE_POLICY['reprojection_histogram_edges_diagonal_fraction']
    histogram = np.histogram(errors, bins=np.asarray(edges) * diagonal)[0]
    return {
        **dict(zip(('median', 'p90', 'p95', 'max'), percentiles.tolist())),
        'rmse': float(np.sqrt(np.mean(np.square(errors)))),
        'histogram_edges_px': [edge * diagonal for edge in edges],
        'histogram_counts': histogram.tolist(),
    }


def estimate_frame_pose(camera, points_xy, points_xyz, point_ids, *, seed=0):
    from pycolmap import (AbsolutePoseEstimationOptions, AbsolutePoseRefinementOptions, Camera,
                         estimate_and_refine_absolute_pose)

    if not isinstance(camera, Camera):
        raise TypeError('camera must be a PyCOLMAP Camera from the fixed reconstruction.')
    params = np.asarray(camera.params, dtype=np.float64).copy()
    width, height = camera.width, camera.height
    if (width <= 0 or height <= 0 or not camera.verify_params() or not np.isfinite(params).all()
            or any(params[index] <= 0 for index in camera.focal_length_idxs())):
        raise ValueError('Camera dimensions, model, and focal lengths must be valid.')
    if not isinstance(seed, Integral) or isinstance(seed, bool) or not 0 <= seed < 2**31:
        raise ValueError('seed must be a nonnegative signed 32-bit integer.')
    xy = _coordinates(points_xy, 2, 'points_xy')
    xyz = _coordinates(points_xyz, 3, 'points_xyz')
    if len(xy) != len(xyz):
        raise ValueError('points_xy and points_xyz must have the same number of rows.')
    ids = _landmark_ids(point_ids, len(xy))
    count = len(xy)
    order = sorted(range(count), key=ids.__getitem__)
    inside = (xy >= 0).all(axis=1) & (xy < [width, height]).all(axis=1)
    selected = [index for index in order if inside[index]]
    xy, xyz = xy[selected], xyz[selected]
    ids = [ids[index] for index in selected]
    result = {
        'status': 'rejected', 'accepted': False, 'reason': None, 'failed_checks': [],
        'world_to_camera': None, 'camera_center': None, 'correspondence_count': count,
        'usable_correspondence_count': len(xy), 'outside_image_count': count - len(xy),
        'ransac_inlier_count': 0, 'inlier_count': 0, 'inlier_fraction': 0.0, 'inlier_point_ids': [],
        'reprojection_error_px': None, 'coverage': None, 'cheirality': None,
    }
    if len(xy) < POSE_POLICY['minimum_inliers']:
        result['reason'] = 'insufficient_correspondences'
        return result
    diagonal = math.hypot(width, height)
    threshold = POSE_POLICY['max_ransac_error_diagonal_fraction'] * diagonal
    estimation = AbsolutePoseEstimationOptions()
    estimation.estimate_focal_length = False
    estimation.ransac.max_error = threshold
    estimation.ransac.min_inlier_ratio = POSE_POLICY['minimum_inlier_fraction']
    estimation.ransac.confidence = POSE_POLICY['ransac_confidence']
    estimation.ransac.min_num_trials = POSE_POLICY['ransac_min_trials']
    estimation.ransac.max_num_trials = POSE_POLICY['ransac_max_trials']
    estimation.ransac.num_threads = POSE_POLICY['ransac_threads']
    estimation.ransac.random_seed = int(seed)
    refinement = AbsolutePoseRefinementOptions()
    refinement.refine_focal_length = False
    refinement.refine_extra_params = False
    refinement.max_num_iterations = POSE_POLICY['refinement_max_iterations']
    refinement.loss_function_scale = POSE_POLICY['refinement_loss_scale_diagonal_fraction'] * diagonal
    frozen_camera = Camera(camera.todict())
    try:
        estimate = estimate_and_refine_absolute_pose(xy, xyz, frozen_camera, estimation, refinement)
    except RuntimeError as error:
        result.update(reason='pose_solver_error', solver_error=str(error))
        return result
    if estimate is None:
        result['reason'] = 'no_ransac_pose'
        return result
    if not np.array_equal(frozen_camera.params, params):
        raise RuntimeError('Absolute pose solver changed fixed intrinsics.')
    pose = estimate['cam_from_world'].matrix()
    rotation, translation = pose[:, :3], pose[:, 3]
    tolerance = PLANE_POLICY['pose_orthogonality_tolerance']
    if (not np.isfinite(pose).all() or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=tolerance)
            or abs(np.linalg.det(rotation) - 1.0) > tolerance):
        result['reason'] = 'invalid_rigid_transform'
        return result
    mask = np.asarray(estimate['inlier_mask'], dtype=bool).reshape(-1)
    if mask.shape != (len(xy),) or int(np.count_nonzero(mask)) != estimate['num_inliers']:
        result['reason'] = 'invalid_ransac_inlier_mask'
        return result
    camera_points = xyz @ rotation.T + translation
    positive = np.isfinite(camera_points).all(axis=1) & (camera_points[:, 2] > 0)
    ransac_inliers = int(np.count_nonzero(mask))
    positive_inliers = int(np.count_nonzero(mask & positive))
    positive_fraction = positive_inliers / ransac_inliers if ransac_inliers else 0.0
    if camera.model.name == 'SIMPLE_RADIAL':
        projected, valid_projection = project_world(xyz, {'model': camera.model.name, 'params': params}, pose)
    else:
        projected = np.full(xy.shape, np.nan)
        if np.any(positive):
            projected[positive] = frozen_camera.img_from_cam(camera_points[positive])
        valid_projection = np.isfinite(projected).all(axis=1)
    error = np.hypot.reduce(projected - xy, axis=1)
    consensus = mask & positive & valid_projection & (error <= threshold)
    retained = int(np.count_nonzero(consensus))
    statistics = _residual_summary(error[consensus], diagonal)
    coverage = _coverage(xy[consensus], width, height) if retained else None
    result.update(
        ransac_inlier_count=ransac_inliers, inlier_count=retained,
        inlier_fraction=retained / count, inlier_point_ids=[point for point, keep in zip(ids, consensus) if keep],
        reprojection_error_px=statistics, coverage=coverage,
        cheirality={'ransac_inliers_positive_depth': positive_inliers, 'ransac_inliers_positive_fraction': positive_fraction},
    )
    checks = (
        (retained >= POSE_POLICY['minimum_inliers'], 'insufficient_verified_inliers'),
        (result['inlier_fraction'] >= POSE_POLICY['minimum_inlier_fraction'], 'insufficient_inlier_fraction'),
        (positive_fraction >= POSE_POLICY['minimum_positive_depth_ransac_fraction'], 'insufficient_positive_depth'),
        (coverage is not None and coverage['occupied_grid_cells'] >= POSE_POLICY['minimum_occupied_cells']
         and coverage['hull_area_fraction'] >= POSE_POLICY['minimum_hull_area_fraction']
         and min(coverage['robust_span_xy_fraction']) >= POSE_POLICY['minimum_robust_span_fraction'], 'insufficient_image_coverage'),
        (statistics is not None and statistics['median'] <= POSE_POLICY['max_median_error_diagonal_fraction'] * diagonal
         and statistics['p90'] <= POSE_POLICY['max_p90_error_diagonal_fraction'] * diagonal, 'reprojection_error_too_high'),
    )
    failed = [reason for passed, reason in checks if not passed]
    center = -rotation.T @ translation
    if not np.isfinite(center).all():
        failed.append('invalid_camera_center')
    if failed:
        result.update(reason=failed[0], failed_checks=failed)
    else:
        result.update(status='accepted', accepted=True,
                      world_to_camera={'rotation': rotation.tolist(), 'translation': translation.tolist()},
                      camera_center=center.tolist())
    return result
