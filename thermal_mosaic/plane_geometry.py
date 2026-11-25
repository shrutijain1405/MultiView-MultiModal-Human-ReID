from __future__ import annotations

from collections import defaultdict
from numbers import Integral

import numpy as np


PLANE_POLICY = {
    'name': 'spatially_balanced_provisional_plane_v1',
    'seed': 0,
    'scene_scale_percentile': 90.0,
    'scene_center': 'Coordinatewise median of finite supplied points.',
    'inlier_threshold_scale_fraction': 0.02,
    'spatial_bounds_percentiles': [2.0, 98.0],
    'voxel_grid_side': 10,
    'spatial_weighting': 'Equal total weight per occupied clipped three-dimensional cell.',
    'ransac_triplets': 2048,
    'triplet_sampling': 'Uniform distinct occupied cells, then one uniform point per cell; points sorted by ID.',
    'tls_refinement_passes': 3,
    'minimum_rank_ratio': 1e-10,
    'triplet_cross_product_minimum': 1e-12,
    'alternate_normal_angle_degrees': 15.0,
    'alternate_offset_scale_fraction': 0.05,
    'alternate_refinement_limit': 32,
    'ambiguity_support_ratio': 0.8,
    'minimum_forward_cosine': 1e-12,
    'minimum_ray_plane_cosine': 1e-10,
    'minimum_radial_derivative': 1e-8,
    'radial_turn_margin_fraction': 1e-10,
    'radial_inverse_bisections': 64,
    'pose_orthogonality_tolerance': 1e-7,
    'normal_orientation': 'Toward the median camera side; largest absolute normal component positive if camera side is unavailable or zero.',
    'basis': 'Project the least-aligned world axis onto the plane for u; v=cross(normal,u). These are arbitrary reconstruction coordinates, not geographic axes.',
    'radial_inverse_domain': 'Only the central injective SIMPLE_RADIAL branch: positive radial scale and derivative. For negative k reject radii at or beyond the first radial turn. No outer branch is selected or treated as independently identified.',
    'pixel_coordinates': 'COLMAP corner origin; first pixel center (0.5,0.5). Subtract 0.5 only when passing coordinates to OpenCV remap.',
    'projection_validity': 'Geometric validity only; callers separately test image bounds and approved masks.',
    'scope': 'A fitted support plane in arbitrary SfM units; fit, support and ambiguity are descriptive evidence, not ground truth or proof of planar terrain.',
    'alternate_search': 'A bounded comparison among sampled hypotheses; absence of an alternative does not prove a unique physical plane.',
    'automatic_parameter_retry': False,
}


def _array(value, columns, name):
    x = np.asarray(value, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != columns:
        raise ValueError(f'{name} must have shape N x {columns}.')
    return x


def _point_ids(values, count):
    values = list(values)
    if len(values) != count:
        raise ValueError('point_ids must have one ID per supplied point.')
    result = []
    for value in values:
        if isinstance(value, Integral) and not isinstance(value, bool):
            result.append(int(value))
        elif isinstance(value, str):
            result.append(value)
        else:
            raise ValueError('Point IDs must be integers or strings.')
    keys = [(type(x).__name__, x) for x in result]
    if len(set(keys)) != count:
        raise ValueError('Point IDs must be unique.')
    return result


def _percentiles(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {'count': 0, 'median': None, 'p90': None, 'p95': None, 'p99': None, 'max': None}
    return dict(zip(('count', 'median', 'p90', 'p95', 'p99', 'max'),
                    [len(values), *map(float, np.percentile(values, [50, 90, 95, 99, 100]))]))


def _tls(x, weights):
    w = weights / np.sum(weights)
    center = np.sum(x * w[:, None], axis=0)
    delta = x - center
    covariance = (delta * w[:, None]).T @ delta
    values, vectors = np.linalg.eigh(covariance)
    if (not np.isfinite(values).all() or values[-1] <= 0
            or values[1] <= values[-1] * PLANE_POLICY['minimum_rank_ratio']):
        return None
    normal = vectors[:, 0]
    return normal, -float(normal @ center)


def _refine(x, weights, normal, offset, threshold):
    mask = np.abs(x @ normal + offset) <= threshold
    passes = 0
    for _ in range(PLANE_POLICY['tls_refinement_passes']):
        if np.count_nonzero(mask) < 3:
            return None
        fitted = _tls(x[mask], weights[mask])
        if fitted is None:
            return None
        normal, offset = fitted
        new_mask = np.abs(x @ normal + offset) <= threshold
        passes += 1
        if np.array_equal(mask, new_mask):
            mask = new_mask
            break
        mask = new_mask
    if np.count_nonzero(mask) < 3:
        return None
    return normal, offset, mask, passes


def _distinct(normal, offset, other_normal, other_offset):
    cosine = float(np.clip(normal @ other_normal, -1.0, 1.0))
    sign = 1.0 if cosine >= 0 else -1.0
    angle = float(np.degrees(np.arccos(abs(cosine))))
    separation = abs(offset - sign * other_offset)
    return (angle >= PLANE_POLICY['alternate_normal_angle_degrees']
            or separation >= PLANE_POLICY['alternate_offset_scale_fraction']), angle, separation


def fit_plane(points, point_ids, camera_centers=None):
    supplied = _array(points, 3, 'points')
    ids = _point_ids(point_ids, len(supplied))
    order = sorted(range(len(ids)), key=lambda i: (type(ids[i]).__name__, ids[i]))
    supplied = supplied[order]
    ids = [ids[i] for i in order]
    finite = np.isfinite(supplied).all(axis=1)
    selected = supplied[finite]
    selected_ids = [fid for fid, keep in zip(ids, finite) if keep]
    result = {
        'status': 'insufficient_geometry', 'valid': False, 'reason': None,
        'policy': dict(PLANE_POLICY), 'input_point_count': len(ids),
        'finite_point_count': len(selected), 'selected_point_ids': selected_ids,
        'excluded_nonfinite_point_ids': [fid for fid, keep in zip(ids, finite) if not keep],
        'inlier_point_ids': [], 'normal': None, 'offset': None, 'origin': None,
        'u': None, 'v': None, 'supported_bounds_uv': None,
        'ambiguity': {'assessed': False, 'ambiguous': None, 'alternative': None},
        'limitations': [PLANE_POLICY['scope'], PLANE_POLICY['alternate_search'],
                        'Point quality and upstream SfM selection are inherited; this fit does not independently validate them.'],
    }
    if len(selected) < 3:
        result['reason'] = 'fewer_than_three_finite_points'
        return result
    center = np.median(selected, axis=0)
    radius = np.hypot.reduce(selected - center, axis=1)
    scale = float(np.percentile(radius, PLANE_POLICY['scene_scale_percentile']))
    result.update(scene_center=center.tolist() if np.isfinite(center).all() else None,
                  scene_scale=scale if np.isfinite(scale) else None)
    if not np.isfinite(scale) or scale <= 0:
        result['reason'] = 'zero_or_nonfinite_scene_scale'
        return result
    x = (selected - center) / scale
    bounds = np.percentile(x, PLANE_POLICY['spatial_bounds_percentiles'], axis=0)
    span = bounds[1] - bounds[0]
    scaled = np.divide(x - bounds[0], span, out=np.zeros_like(x), where=span > 0)
    cell_coordinates = np.clip(np.floor(scaled * PLANE_POLICY['voxel_grid_side']),
                               0, PLANE_POLICY['voxel_grid_side'] - 1).astype(np.int64)
    groups = defaultdict(list)
    for index, cell in enumerate(cell_coordinates):
        groups[tuple(cell)].append(index)
    cells = [np.asarray(groups[key], dtype=np.int64) for key in sorted(groups)]
    weights = np.empty(len(x))
    for cell in cells:
        weights[cell] = 1.0 / (len(cells) * len(cell))
    result.update(occupied_cells=len(cells), normalized_clipped_spatial_bounds=bounds.tolist())
    if len(cells) < 3 or _tls(x, weights) is None:
        result['reason'] = 'point_set_has_less_than_two_dimensional_support'
        return result
    rng = np.random.default_rng(PLANE_POLICY['seed'])
    normals, offsets = [], []
    for _ in range(PLANE_POLICY['ransac_triplets']):
        chosen = rng.choice(len(cells), size=3, replace=False)
        indices = [int(cells[j][rng.integers(len(cells[j]))]) for j in chosen]
        a, b, c = x[indices]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if not np.isfinite(length) or length <= PLANE_POLICY['triplet_cross_product_minimum']:
            continue
        normal /= length
        normals.append(normal)
        offsets.append(-float(normal @ a))
    if not normals:
        result['reason'] = 'no_nondegenerate_sampled_plane'
        return result
    normals, offsets = np.asarray(normals), np.asarray(offsets)
    threshold = PLANE_POLICY['inlier_threshold_scale_fraction']
    scores, costs = np.empty(len(normals)), np.empty(len(normals))
    for start in range(0, len(normals), 32):
        stop = min(start + 32, len(normals))
        residual = np.abs(x @ normals[start:stop].T + offsets[start:stop])
        scores[start:stop] = np.sum((residual <= threshold) * weights[:, None], axis=0)
        costs[start:stop] = np.sum(np.minimum(residual / threshold, 1.) * weights[:, None], axis=0)
    ranked = sorted(range(len(normals)), key=lambda i: (-scores[i], costs[i], i))
    best = _refine(x, weights, normals[ranked[0]], offsets[ranked[0]], threshold)
    if best is None:
        result['reason'] = 'sampled_plane_refinement_is_degenerate'
        return result
    normal, offset, mask, passes = best
    weighted_support = float(np.sum(weights[mask]))
    alternative = None
    refined_alternates = 0
    for index in ranked:
        distinct, _, _ = _distinct(normal, offset, normals[index], offsets[index])
        if not distinct:
            continue
        if refined_alternates >= PLANE_POLICY['alternate_refinement_limit']:
            break
        refined_alternates += 1
        fitted = _refine(x, weights, normals[index], offsets[index], threshold)
        if fitted is None:
            continue
        an, ad, am, _ = fitted
        distinct, angle, separation = _distinct(normal, offset, an, ad)
        if not distinct:
            continue
        support = float(np.sum(weights[am]))
        if alternative is None or support > alternative['weighted_support_fraction']:
            sign = 1.0 if normal @ an >= 0 else -1.0
            an, ad = sign * an, sign * ad
            alternative = {
                'normal': an.tolist(), 'offset': float(ad * scale - an @ center),
                'weighted_support_fraction': support,
                'support_fraction': float(np.mean(am)), 'support_count': int(np.count_nonzero(am)),
                'normal_angle_degrees': angle, 'offset_separation_scale_fraction': separation,
                'support_ratio_to_primary': support / weighted_support,
            }
    origin = center - scale * offset * normal
    orientation = 'largest_absolute_normal_component'
    side = 0.0
    if camera_centers is not None:
        centers = _array(camera_centers, 3, 'camera_centers')
        centers = centers[np.isfinite(centers).all(axis=1)]
        if len(centers):
            side = float(np.median((centers - origin) @ normal))
            if abs(side / scale) > 1e-12:
                orientation = 'median_camera_side'
    sign = (1.0 if side > 0 else -1.0) if orientation == 'median_camera_side' else (1.0 if normal[np.argmax(np.abs(normal))] >= 0 else -1.0)
    normal *= sign
    offset *= sign
    axis = np.eye(3)[int(np.argmin(np.abs(normal)))]
    u = axis - normal * (axis @ normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    uv = (selected - origin) @ np.column_stack((u, v))
    residual = np.abs(x @ normal + offset)
    support_bounds = [*np.min(uv[mask], axis=0), *np.max(uv[mask], axis=0)]
    result.update(status='fitted', valid=True, reason=None,
        normal=normal.tolist(), offset=-float(normal @ origin), origin=origin.tolist(),
        u=u.tolist(), v=v.tolist(), supported_bounds_uv=list(map(float, support_bounds)),
        all_bounds_uv=[*map(float, np.min(uv, axis=0)), *map(float, np.max(uv, axis=0))],
        supported_span_uv=np.ptp(uv[mask], axis=0).tolist(),
        normal_orientation=orientation, inlier_threshold=threshold * scale,
        inlier_count=int(np.count_nonzero(mask)), support_fraction=float(np.mean(mask)),
        weighted_support_fraction=weighted_support,
        inlier_point_ids=[fid for fid, keep in zip(selected_ids, mask) if keep],
        residual_scale_fractions={'all': _percentiles(residual), 'support': _percentiles(residual[mask])},
        residuals={'all': _percentiles(residual * scale), 'support': _percentiles(residual[mask] * scale)},
        sampled_nondegenerate_planes=len(normals), tls_passes=passes,
        ambiguity={'assessed': True, 'ambiguous': bool(alternative is not None and alternative['support_ratio_to_primary'] >= PLANE_POLICY['ambiguity_support_ratio']),
                   'alternative': alternative, 'refined_alternate_hypotheses': refined_alternates})
    return result


def _camera_pose(camera, cam_from_world):
    if camera.get('model') != 'SIMPLE_RADIAL':
        raise ValueError('Only SIMPLE_RADIAL cameras are supported.')
    params = np.asarray(camera.get('params'), dtype=float)
    if params.shape != (4,) or not np.isfinite(params).all() or params[0] <= 0:
        raise ValueError('SIMPLE_RADIAL requires finite [f,cx,cy,k] with positive focal length.')
    pose = np.asarray(cam_from_world, dtype=float)
    if pose.shape == (4, 4):
        if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-12, rtol=0):
            raise ValueError('The homogeneous pose bottom row must be [0,0,0,1].')
        pose = pose[:3]
    if pose.shape != (3, 4) or not np.isfinite(pose).all():
        raise ValueError('cam_from_world must be a finite 3 x 4 rigid pose.')
    r = pose[:, :3]
    tolerance = PLANE_POLICY['pose_orthogonality_tolerance']
    if (not np.allclose(r.T @ r, np.eye(3), atol=tolerance, rtol=0)
            or abs(np.linalg.det(r) - 1.) > tolerance):
        raise ValueError('cam_from_world rotation must be a proper orthonormal rotation.')
    return params, pose


def _plane_basis(plane):
    values = [np.asarray(plane.get(key), dtype=float) for key in ('origin', 'u', 'v', 'normal')]
    if any(value.shape != (3,) or not np.isfinite(value).all() for value in values):
        raise ValueError('Plane basis requires finite origin/u/v/normal vectors.')
    origin, u, v, normal = values
    basis = np.column_stack((u, v, normal))
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-7, rtol=0) or np.linalg.det(basis) <= 0:
        raise ValueError('Plane basis must be orthonormal and right-handed.')
    if 'offset' in plane:
        offset = float(plane['offset'])
        magnitude = max(float(np.max(np.abs(origin))), abs(offset), np.finfo(float).tiny)
        if not np.isfinite(offset) or abs(float(normal @ origin) + offset) > 1e-8 * magnitude:
            raise ValueError('Plane offset and origin disagree.')
    return origin, u, v, normal


def project_world(points, camera, cam_from_world):
    points = _array(points, 3, 'points')
    params, pose = _camera_pose(camera, cam_from_world)
    f, cx, cy, k = params
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        camera_points = points @ pose[:, :3].T + pose[:, 3]
        norm = np.hypot.reduce(camera_points, axis=1)
        valid = np.isfinite(camera_points).all(axis=1) & (camera_points[:, 2] > PLANE_POLICY['minimum_forward_cosine'] * norm)
        normalized = camera_points[:, :2] / camera_points[:, 2, None]
        r2 = np.sum(normalized * normalized, axis=1)
        factor = 1. + k * r2
        derivative = 1. + 3. * (k * r2)
        xy = f * normalized * factor[:, None] + [cx, cy]
        valid &= (factor > 0) & (derivative > PLANE_POLICY['minimum_radial_derivative']) & np.isfinite(xy).all(axis=1)
    xy[~valid] = np.nan
    return xy, valid


def _inverse_radial(xy, params):
    f, cx, cy, k = params
    distorted = (xy - [cx, cy]) / f
    rd = np.hypot.reduce(distorted, axis=1)
    valid = np.isfinite(distorted).all(axis=1) & np.isfinite(rd)
    radius = np.zeros(len(rd))
    if k == 0:
        radius[valid] = rd[valid]
    else:
        low = np.zeros(len(rd))
        high = np.zeros(len(rd))
        if k > 0:
            high[valid] = np.minimum(rd[valid], np.cbrt(rd[valid]) / np.cbrt(k))
        else:
            turn = 1. / (np.sqrt(3.) * np.sqrt(-k))
            limit = (2. / 3.) * turn
            valid &= rd < limit * (1. - PLANE_POLICY['radial_turn_margin_fraction'])
            high[valid] = turn
        target = np.where(valid, rd, 0.)
        with np.errstate(over='ignore', invalid='ignore'):
            for _ in range(PLANE_POLICY['radial_inverse_bisections']):
                middle = (low + high) / 2.
                mapped = middle * (1. + k * middle * middle)
                below = mapped < target
                low = np.where(below, middle, low)
                high = np.where(below, high, middle)
        radius = (low + high) / 2.
        radius[rd == 0] = 0.
    factor = np.divide(radius, rd, out=np.ones_like(radius), where=rd > 0)
    normalized = distorted * factor[:, None]
    with np.errstate(over='ignore', invalid='ignore'):
        derivative = 1. + 3. * (k * radius * radius)
        mapped = radius * (1. + k * radius * radius)
    valid &= (derivative > PLANE_POLICY['minimum_radial_derivative']) & np.isfinite(normalized).all(axis=1)
    valid &= np.abs(mapped - rd) <= 1e-10 * np.maximum(rd, 1.)
    normalized[~valid] = np.nan
    return normalized, valid


def plane_to_image(uv, plane, camera, cam_from_world):
    uv = _array(uv, 2, 'uv')
    origin, u, v, _ = _plane_basis(plane)
    points = origin + uv[:, :1] * u + uv[:, 1:] * v
    xy, valid = project_world(points, camera, cam_from_world)
    if not plane.get('valid', True):
        valid[:] = False
        xy[:] = np.nan
    return xy, valid


def image_to_plane(xy_colmap, plane, camera, cam_from_world):
    xy = _array(xy_colmap, 2, 'xy_colmap')
    params, pose = _camera_pose(camera, cam_from_world)
    origin, u, v, normal = _plane_basis(plane)
    normalized, valid = _inverse_radial(xy, params)
    rays = np.column_stack((normalized, np.ones(len(xy)))) @ pose[:, :3]
    center = -pose[:, :3].T @ pose[:, 3]
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        denominator = rays @ normal
        valid &= np.abs(denominator) > PLANE_POLICY['minimum_ray_plane_cosine'] * np.linalg.norm(rays, axis=1)
        distance = float((origin - center) @ normal) / denominator
        points = center + distance[:, None] * rays
        uv = (points - origin) @ np.column_stack((u, v))
        valid &= (distance > 0) & np.isfinite(uv).all(axis=1)
    if not plane.get('valid', True):
        valid[:] = False
    uv[~valid] = np.nan
    return uv, valid
