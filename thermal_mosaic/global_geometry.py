"""Component-wise projective alignment from measured image correspondences.

The anchor of each connected component is fixed to its native pixel coordinates.
These are image-plane coordinates, not metric or geographic coordinates. No edge
is invented to join disconnected components. NumPy and SciPy are the only
non-standard dependencies; importing this module does not configure BLAS threads.
"""
from __future__ import annotations

from collections import deque
import math
from numbers import Integral
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, csr_matrix

DEFAULT_CONFIG = {
    "max_points_per_edge": 64, "max_nfev": 100, "loss": "soft_l1", "f_scale": 0.003,
    "max_condition_number": 1e12, "min_hull_fraction": 1e-8,
    "max_coordinate_norm": 1e4, "denominator_margin": 1e-7,
    "geometry_barrier_weight": 100.,
    "lsmr_maxiter": 200, "lsmr_atol": 1e-4, "lsmr_btol": 1e-4,
    "jacobian": "analytic",
    "ftol": 1e-6, "xtol": 1e-6, "gtol": 1e-6, "verbose": False,
}


def _settings(config):
    supplied = dict(config or {})
    cfg = {key: supplied.get(key, value) for key, value in DEFAULT_CONFIG.items()}
    for key, minimum in (("max_points_per_edge", 4), ("max_nfev", 1), ("lsmr_maxiter", 1)):
        value = cfg[key]
        if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}.")
        cfg[key] = int(value)
    for key in ("f_scale", "max_condition_number", "min_hull_fraction", "max_coordinate_norm",
                "denominator_margin", "geometry_barrier_weight", "lsmr_atol", "lsmr_btol",
                "ftol", "xtol", "gtol"):
        try:
            value = float(cfg[key])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{key} must be finite and positive.") from error
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive.")
        cfg[key] = value
    if cfg['min_hull_fraction'] >= 1 or cfg['denominator_margin'] >= 1:
        raise ValueError("min_hull_fraction and denominator_margin must be less than one.")
    if cfg['lsmr_atol'] >= 1 or cfg['lsmr_btol'] >= 1:
        raise ValueError("lsmr_atol and lsmr_btol must be less than one.")
    if cfg['max_condition_number'] <= 1 or cfg['max_coordinate_norm'] <= 1:
        raise ValueError("Condition and coordinate limits must exceed one.")
    if cfg['loss'] not in ('linear', 'soft_l1', 'huber', 'cauchy', 'arctan'):
        raise ValueError("Unsupported robust least-squares loss.")
    if cfg['jacobian'] not in ('analytic', '2-point'):
        raise ValueError("jacobian must be 'analytic' or '2-point'.")
    if not isinstance(cfg['verbose'], bool):
        raise ValueError("verbose must be boolean.")
    return cfg


def _normalization(node):
    diagonal = math.hypot(node['width'], node['height'])
    return np.array([[1 / diagonal, 0, -(node['width'] - 1) / (2 * diagonal)],
                     [0, 1 / diagonal, -(node['height'] - 1) / (2 * diagonal)], [0, 0, 1.]])


def _project(points, matrix):
    homogeneous = np.column_stack((points, np.ones(len(points))))
    magnitude = float(np.max(np.abs(matrix)))
    if not math.isfinite(magnitude) or magnitude == 0:
        return np.full((len(points), 2), np.nan), np.zeros(len(points), dtype=bool)
    matrix = matrix/magnitude
    q = homogeneous @ matrix.T
    denominator_scale = np.abs(homogeneous) @ np.abs(matrix[2])
    good = np.isfinite(q).all(axis=1) & (np.abs(q[:, 2]) > 16*np.finfo(float).eps*denominator_scale)
    projected = np.full((len(points), 2), np.nan)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        projected[good] = q[good, :2] / q[good, 2, None]
    good &= np.isfinite(projected).all(axis=1)
    return projected, good


def _corners(node):
    w, h = node['width'], node['height']
    return np.array([[0., 0.], [w - 1., 0.], [w - 1., h - 1.], [0., h - 1.]])


def _normalise_matrix(matrix):
    if matrix is None or np.shape(matrix) != (3, 3) or not np.isfinite(matrix).all():
        return None
    magnitude = float(np.max(np.abs(matrix)))
    if magnitude == 0 or abs(matrix[2, 2]) <= 1e-12 * magnitude:
        return None
    result = matrix / matrix[2, 2]
    return result if np.isfinite(result).all() else None


def _geometry(matrix, node, anchor, cfg):
    """Validate a normalized-node to normalized-anchor transform and footprint."""
    matrix = _normalise_matrix(matrix)
    if matrix is None:
        return {'valid': False, 'reasons': ['nonfinite_or_invalid_center_projection']}
    try:
        condition = float(np.linalg.cond(matrix))
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return {'valid': False, 'reasons': ['singular_transform']}
    if not math.isfinite(condition) or condition > cfg['max_condition_number'] or not np.isfinite(inverse).all():
        return {'valid': False, 'reasons': ['ill_conditioned_transform']}
    normalized_corners, _ = _project(_corners(node), node['_C'])
    homogeneous = np.column_stack((normalized_corners, np.ones(4))) @ matrix.T
    if not np.isfinite(homogeneous).all() or np.any(homogeneous[:, 2] <= cfg['denominator_margin']):
        return {'valid': False, 'reasons': ['horizon_crossing_or_near_horizon']}
    projected = homogeneous[:, :2] / homogeneous[:, 2, None]
    if not np.isfinite(projected).all() or np.max(np.abs(projected)) > cfg['max_coordinate_norm']:
        return {'valid': False, 'reasons': ['unbounded_footprint']}
    sides = np.roll(projected, -1, axis=0) - projected
    next_sides = np.roll(sides, -1, axis=0)
    crosses = sides[:, 0] * next_sides[:, 1] - sides[:, 1] * next_sides[:, 0]
    if np.any(crosses <= 1e-12):
        return {'valid': False, 'reasons': ['folded_reflected_or_degenerate_footprint']}
    native = anchor['_Ci'] @ matrix @ node['_C']
    native_inverse = node['_Ci'] @ inverse @ anchor['_C']
    native_corners, good = _project(_corners(node), native)
    if not good.all() or not np.isfinite(native).all() or not np.isfinite(native_inverse).all():
        return {'valid': False, 'reasons': ['nonfinite_native_transform']}
    return {'valid': True, 'reasons': [], 'matrix': matrix, 'native': native,
            'inverse': native_inverse, 'corners': native_corners, 'condition_number': condition}


def _hull_area(points):
    points = sorted(set(map(tuple, np.asarray(points, dtype=float))))
    if len(points) < 3:
        return 0.
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lower, upper = [], []
    for p in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.asarray(lower[:-1] + upper[:-1])
    return float(abs(np.dot(hull[:, 0], np.roll(hull[:, 1], -1)) -
                     np.dot(hull[:, 1], np.roll(hull[:, 0], -1))) / 2)


def _spatial_indices(points, maximum):
    """Deterministic farthest-point coverage in source-image coordinates."""
    if len(points) <= maximum:
        return np.arange(len(points), dtype=int)
    chosen = [int(np.argmin(np.sum(points**2, axis=1)))]
    distance = np.sum((points - points[chosen[0]])**2, axis=1)
    distance[chosen[0]] = -1
    for _ in range(maximum - 1):
        index = int(np.argmax(distance))
        chosen.append(index)
        distance = np.minimum(distance, np.sum((points - points[index])**2, axis=1))
        distance[chosen] = -1
    return np.array(sorted(chosen), dtype=int)


def _errors(matrix, points_a, points_b):
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return np.array([], dtype=float)
    qa, good_a = _project(points_b, inverse)
    qb, good_b = _project(points_a, matrix)
    good = good_a & good_b
    if not good.any():
        return np.array([], dtype=float)
    with np.errstate(over='ignore', invalid='ignore'):
        errors = .5 * (np.linalg.norm(qa[good]-points_a[good], axis=1) +
                       np.linalg.norm(qb[good]-points_b[good], axis=1))
    return errors[np.isfinite(errors)]


def _fit_similarity(points_a, points_b, robust_scale):
    """Fit an orientation-preserving similarity from measured coordinates.

    Complex least squares gives scale/rotation plus translation. Ten bounded
    Huber reweighting steps reduce the influence of gross residuals; this is only
    a warm start, not a new accepted correspondence test or a motion constraint.
    """
    za = points_a[:, 0] + 1j * points_a[:, 1]
    zb = points_b[:, 0] + 1j * points_b[:, 1]
    weights = np.ones(len(za))
    coefficient, translation = 0j, 0j
    for _ in range(10):
        weight_sum = weights.sum()
        mean_a, mean_b = np.sum(weights * za) / weight_sum, np.sum(weights * zb) / weight_sum
        centered_a, centered_b = za-mean_a, zb-mean_b
        denominator = np.sum(weights * np.abs(centered_a)**2)
        if not np.isfinite(denominator) or denominator <= 1e-15:
            return None
        coefficient = np.sum(weights * np.conjugate(centered_a) * centered_b) / denominator
        translation = mean_b - coefficient * mean_a
        errors = np.abs(coefficient * za + translation - zb)
        if not np.isfinite(errors).all():
            return None
        cutoff = max(robust_scale, 1.5 * float(np.median(errors)))
        weights = np.minimum(1., cutoff / np.maximum(errors, 1e-15))
    real, imaginary = float(coefficient.real), float(coefficient.imag)
    if real**2 + imaginary**2 <= 1e-15:
        return None
    return np.array([[real, -imaginary, translation.real],
                     [imaginary, real, translation.imag], [0., 0., 1.]])


def _stats(errors, expected=None):
    errors = np.asarray(errors, dtype=float)
    errors = errors[np.isfinite(errors)]
    expected = len(errors) if expected is None else expected
    result = {'valid': bool(len(errors) == expected and expected > 0),
              'count': int(expected), 'valid_count': int(len(errors)),
              'median_px': None, 'mean_px': None, 'p90_px': None, 'rmse_px': None, 'max_px': None}
    if len(errors):
        result.update(median_px=float(np.median(errors)), mean_px=float(np.mean(errors)),
                      p90_px=float(np.percentile(errors, 90)),
                      rmse_px=float(np.linalg.norm(errors) / math.sqrt(len(errors))), max_px=float(np.max(errors)))
    return result


class _DisjointSet:
    def __init__(self, ids):
        self.parents = {value: value for value in ids}

    def find(self, value):
        while self.parents[value] != value:
            self.parents[value] = self.parents[self.parents[value]]
            value = self.parents[value]
        return value

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        self.parents[max(a, b)] = min(a, b)
        return True


def _validate(nodes, edges, cfg):
    indexed = {}
    for raw in nodes:
        node = {key: raw.get(key) for key in ('frame_id', 'width', 'height')}
        for key, minimum in (('frame_id', 0), ('width', 2), ('height', 2)):
            if not isinstance(node[key], Integral) or isinstance(node[key], bool) or node[key] < minimum:
                raise ValueError(f"Node {key} must be an integer >= {minimum}.")
            node[key] = int(node[key])
        if node['frame_id'] in indexed:
            raise ValueError('Duplicate frame_id in global alignment nodes.')
        node['_C'] = _normalization(node)
        node['_Ci'] = np.linalg.inv(node['_C'])
        indexed[node['frame_id']] = node
    if not indexed:
        raise ValueError('Global alignment requires at least one node.')
    accepted, rejected, edge_ids = [], [], set()
    for index, raw in enumerate(edges):
        edge_id = str(raw.get('edge_id', f'edge_{index:06d}'))
        if edge_id in edge_ids:
            raise ValueError(f'Duplicate edge_id: {edge_id}')
        edge_ids.add(edge_id)
        a, b = raw.get('a'), raw.get('b')
        if any(not isinstance(value, Integral) or isinstance(value, bool) or value < 0 for value in (a, b)):
            raise ValueError(f'Edge {edge_id} endpoints must be nonnegative integer frame IDs.')
        a, b = int(a), int(b)
        if a not in indexed or b not in indexed:
            raise ValueError(f'Edge {edge_id} references an unknown node.')
        record = {'edge_id': edge_id, 'a': int(a), 'b': int(b), 'kind': str(raw.get('kind', 'temporal'))}
        try:
            pa, pb = np.asarray(raw['points_a'], dtype=float), np.asarray(raw['points_b'], dtype=float)
            matrix = np.asarray(raw['homography_a_to_b'], dtype=float)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f'Invalid correspondence/matrix schema in {edge_id}.') from error
        if pa.ndim != 2 or pa.shape[1:] != (2,) or pb.shape != pa.shape or not np.isfinite(pa).all() or not np.isfinite(pb).all():
            raise ValueError(f'Edge {edge_id} requires equal finite Nx2 correspondence arrays.')
        reasons = []
        if a == b:
            reasons.append('self_edge')
        if len(pa) < 4:
            reasons.append('insufficient_correspondences')
        for points, node in ((pa, indexed[a]), (pb, indexed[b])):
            if np.any(points < 0) or np.any(points[:, 0] >= node['width']) or np.any(points[:, 1] >= node['height']):
                reasons.append('correspondences_outside_image')
            if _hull_area(points) / (node['width'] * node['height']) < cfg['min_hull_fraction']:
                reasons.append('degenerate_correspondence_geometry')
        footprint_reasons = []
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            reasons.append('nonfinite_or_invalid_homography')
            normalized = None
        else:
            magnitude = float(np.max(np.abs(matrix)))
            canonical = matrix/magnitude if magnitude else matrix
            normalized = indexed[b]['_C'] @ canonical @ indexed[a]['_Ci']
            check = _geometry(normalized, indexed[a], indexed[b], cfg)
            if check['valid']:
                normalized = check['matrix']
            else:
                footprint_reasons = check['reasons']
                # A measured homography may be valid over its overlap but have a
                # horizon elsewhere in the full frame. Keep its measured edge
                # eligible for a labeled similarity warm start; malformed or
                # singular homographies are still rejected explicitly.
                if 'ill_conditioned_transform' in footprint_reasons or 'singular_transform' in footprint_reasons:
                    reasons.extend(footprint_reasons)
                else:
                    try:
                        if not np.isfinite(np.linalg.inv(normalized)).all():
                            reasons.append('singular_transform')
                    except np.linalg.LinAlgError:
                        reasons.append('singular_transform')
        if reasons:
            rejected.append({**record, 'reasons': sorted(set(reasons))})
            continue
        na, _ = _project(pa, indexed[a]['_C'])
        nb, _ = _project(pb, indexed[b]['_C'])
        selected = _spatial_indices(na, cfg['max_points_per_edge'])
        similarity = _fit_similarity(na[selected], nb[selected], cfg['f_scale'])
        similarity_check = _geometry(similarity, indexed[a], indexed[b], cfg)
        if not similarity_check['valid']:
            similarity = None
        if footprint_reasons and similarity is None:
            rejected.append({**record, 'reasons': sorted(set(footprint_reasons + ['invalid_similarity_warm_start']))})
            continue
        errors = _errors(normalized, na, nb)
        if len(errors) < 4:
            rejected.append({**record, 'reasons': ['insufficient_finite_measured_projections']})
            continue
        hull = min(_hull_area(pa)/(indexed[a]['width']*indexed[a]['height']),
                   _hull_area(pb)/(indexed[b]['width']*indexed[b]['height']))
        weight = len(pa) * math.sqrt(hull) / (1 + float(np.median(errors))/cfg['f_scale'])
        accepted.append({**record, 'point_count': len(pa), 'used_point_count': len(selected),
                         'initialization_weight': float(weight), '_H': normalized,
                         '_S': similarity, 'homography_footprint_valid': not footprint_reasons,
                         'homography_footprint_failure_reasons': footprint_reasons,
                         '_pa': pa, '_pb': pb, '_na': na[selected], '_nb': nb[selected]})
    return indexed, accepted, rejected


def _initialize(ids, edges, model='homography'):
    tree_set, chosen, adjacency = _DisjointSet(ids), [], {fid: [] for fid in ids}
    for edge in sorted(edges, key=lambda e: (-e['initialization_weight'], e['edge_id'])):
        if tree_set.join(edge['a'], edge['b']):
            chosen.append(edge['edge_id'])
            measured = edge['_S'] if model == 'similarity' else edge['_H']
            adjacency[edge['a']].append((edge['b'], measured, True))
            adjacency[edge['b']].append((edge['a'], measured, False))
    matrices = {min(ids): np.eye(3)}
    queue = deque([min(ids)])
    while queue:
        current = queue.popleft()
        for neighbor, measured, forward in adjacency[current]:
            if neighbor in matrices:
                continue
            try:
                with np.errstate(over='ignore', invalid='ignore'):
                    value = None if matrices[current] is None or measured is None else matrices[current] @ (np.linalg.inv(measured) if forward else measured)
                matrices[neighbor] = _normalise_matrix(value)
            except np.linalg.LinAlgError:
                matrices[neighbor] = None
            queue.append(neighbor)
    return matrices, chosen


def _objective(ids, edges, initial, indexed, cfg):
    positions = {fid: i for i, fid in enumerate(ids)}
    nonanchor = ids[1:]
    x0 = np.concatenate([initial[fid].ravel()[:8] for fid in nonanchor])
    point_a, point_b, point_nodes_a, point_nodes_b = [], [], [], []
    for edge in edges:
        count = len(edge['_na'])
        point_a.append(edge['_na'])
        point_b.append(edge['_nb'])
        point_nodes_a.extend([positions[edge['a']]] * count)
        point_nodes_b.extend([positions[edge['b']]] * count)
    point_a, point_b = np.vstack(point_a), np.vstack(point_b)
    ia, ib = np.asarray(point_nodes_a, dtype=np.int32), np.asarray(point_nodes_b, dtype=np.int32)
    pa = np.column_stack((point_a, np.ones(len(point_a))))
    pb = np.column_stack((point_b, np.ones(len(point_b))))
    normalized_corners = np.stack([_project(_corners(indexed[fid]), indexed[fid]['_C'])[0] for fid in nonanchor])
    homogeneous_corners = np.concatenate((normalized_corners, np.ones((*normalized_corners.shape[:2], 1))), axis=2)
    point_residual_count = 4 * len(pa)
    total_residual_count = point_residual_count + 5 * len(nonanchor)
    rows, cols = [], []
    for endpoint in (ia, ib):
        points = np.flatnonzero(endpoint > 0)
        r = (4 * points[:, None] + np.arange(4))[..., None]
        c = (8 * (endpoint[points, None] - 1) + np.arange(8))[:, None, :]
        rows.append(np.broadcast_to(r, (len(points), 4, 8)).ravel())
        cols.append(np.broadcast_to(c, (len(points), 4, 8)).ravel())
    r = point_residual_count + 5 * np.arange(len(nonanchor))[:, None, None] + np.arange(5)[None, :, None]
    c = 8 * np.arange(len(nonanchor))[:, None, None] + np.arange(8)[None, None, :]
    rows.append(np.broadcast_to(r, (len(nonanchor), 5, 8)).ravel())
    cols.append(np.broadcast_to(c, (len(nonanchor), 5, 8)).ravel())
    row_indices, column_indices = np.concatenate(rows).astype(np.int32), np.concatenate(cols).astype(np.int32)
    sparsity = coo_matrix((np.ones(len(row_indices), dtype=np.uint8), (row_indices, column_indices)),
                          shape=(total_residual_count, len(x0))).tocsr()
    calls = [0, 0]
    parameter_rows = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    parameter_columns = np.array([0, 1, 2, 0, 1, 2, 0, 1])

    def unpack(parameters):
        matrices = np.repeat(np.eye(3)[None, :, :], len(ids), axis=0)
        matrices[1:, :, :] = np.column_stack((parameters.reshape(-1, 8), np.ones(len(nonanchor)))).reshape(-1, 3, 3)
        return matrices

    def residual(parameters):
        calls[0] += 1
        if cfg['verbose'] and calls[0] % 100 == 0:
            print(f"Global alignment anchor {ids[0]}: {calls[0]} residual evaluations; Jacobian={cfg['jacobian']}", flush=True)
        matrices = unpack(parameters)
        try:
            inverses = np.linalg.inv(matrices)
        except np.linalg.LinAlgError:
            return np.full(total_residual_count, 1e3)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            # inv(G_b) @ G_a is the A-to-B transform; never its reverse.
            forward = np.einsum('nij,njk,nk->ni', inverses[ib], matrices[ia], pa)
            backward = np.einsum('nij,njk,nk->ni', inverses[ia], matrices[ib], pb)
            def divide(q):
                denominator = q[:, 2]
                safe = np.where(np.abs(denominator) > 1e-9, denominator, np.where(denominator < 0, -1e-9, 1e-9))
                return q[:, :2] / safe[:, None]
            data = np.column_stack((divide(forward)-point_b, divide(backward)-point_a)).ravel()
            denominators = np.einsum('nkj,nj->nk', homogeneous_corners, matrices[1:, 2, :])
            horizon_penalty = cfg['geometry_barrier_weight'] * np.minimum(0, denominators-cfg['denominator_margin'])
            fold_penalty = cfg['geometry_barrier_weight'] * np.minimum(0, np.linalg.det(matrices[1:])-1e-10)
            penalties = np.column_stack((horizon_penalty, fold_penalty)).ravel()
        return np.clip(np.nan_to_num(np.concatenate((data, penalties)), nan=1e3, posinf=1e3, neginf=-1e3), -1e3, 1e3)

    def jacobian(parameters):
        calls[1] += 1
        matrices = unpack(parameters)
        try:
            inverses = np.linalg.inv(matrices)
        except np.linalg.LinAlgError:
            return csr_matrix(sparsity.shape, dtype=float)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            forward = np.einsum('nij,njk,nk->ni', inverses[ib], matrices[ia], pa)
            backward = np.einsum('nij,njk,nk->ni', inverses[ia], matrices[ib], pb)

            def projection_jacobian(q):
                denominator = q[:, 2]
                unclamped = np.abs(denominator) > 1e-9
                safe = np.where(unclamped, denominator, np.where(denominator < 0, -1e-9, 1e-9))
                projected = q[:, :2]/safe[:, None]
                differential = np.zeros((len(q), 2, 3))
                differential[:, 0, 0] = 1/safe
                differential[:, 1, 1] = 1/safe
                differential[:, :, 2] = np.where(unclamped[:, None], -q[:, :2]/safe[:, None]**2, 0.)
                return projected, differential

            projected_b, forward_projection = projection_jacobian(forward)
            projected_a, backward_projection = projection_jacobian(backward)
            forward_base = np.einsum('nij,njk->nik', forward_projection, inverses[ib])
            backward_base = np.einsum('nij,njk->nik', backward_projection, inverses[ia])
            forward_columns = forward_base[:, :, parameter_rows]
            backward_columns = backward_base[:, :, parameter_rows]
            derivative_a = np.concatenate((forward_columns*pa[:, None, parameter_columns],
                                           -backward_columns*backward[:, None, parameter_columns]), axis=1)
            derivative_b = np.concatenate((-forward_columns*forward[:, None, parameter_columns],
                                           backward_columns*pb[:, None, parameter_columns]), axis=1)
            data = np.column_stack((projected_b-point_b, projected_a-point_a))
            active = np.isfinite(data) & (np.abs(data) < 1e3)
            derivative_a *= active[:, :, None]
            derivative_b *= active[:, :, None]
            denominator = np.einsum('nkj,nj->nk', homogeneous_corners, matrices[1:, 2, :])
            horizon = cfg['geometry_barrier_weight']*np.minimum(0, denominator-cfg['denominator_margin'])
            determinant = np.linalg.det(matrices[1:])
            fold = cfg['geometry_barrier_weight']*np.minimum(0, determinant-1e-10)
            penalty_derivative = np.zeros((len(nonanchor), 5, 8))
            horizon_active = np.isfinite(horizon) & (denominator < cfg['denominator_margin']) & (np.abs(horizon) < 1e3)
            penalty_derivative[:, :4, 6:8] = cfg['geometry_barrier_weight']*normalized_corners*horizon_active[:, :, None]
            cofactor = np.stack((np.cross(matrices[1:, 1], matrices[1:, 2]),
                                 np.cross(matrices[1:, 2], matrices[1:, 0]),
                                 np.cross(matrices[1:, 0], matrices[1:, 1])), axis=1)
            fold_active = np.isfinite(fold) & (determinant < 1e-10) & (np.abs(fold) < 1e3)
            penalty_derivative[:, 4, :] = cfg['geometry_barrier_weight']*cofactor.reshape(-1, 9)[:, :8]*fold_active[:, None]
            values = np.concatenate((derivative_a[ia > 0].ravel(), derivative_b[ib > 0].ravel(), penalty_derivative.ravel()))
        values = np.nan_to_num(values, nan=0., posinf=0., neginf=0.)
        return coo_matrix((values, (row_indices, column_indices)), shape=sparsity.shape).tocsr()

    residual.jacobian = jacobian
    return x0, residual, sparsity, unpack, calls


def _cost(residuals, cfg):
    z = (residuals/cfg['f_scale'])**2
    loss = cfg['loss']
    if loss == 'linear':
        rho = z
    elif loss == 'soft_l1':
        rho = 2 * (np.sqrt(1+z)-1)
    elif loss == 'huber':
        rho = np.where(z <= 1, z, 2*np.sqrt(z)-1)
    elif loss == 'cauchy':
        rho = np.log1p(z)
    else:
        rho = np.arctan(z)
    return float(.5 * cfg['f_scale']**2 * np.sum(rho))


def _edge_statistics(edge, geometry):
    a, b = geometry[edge['a']], geometry[edge['b']]
    if not a['valid'] or not b['valid']:
        return _stats([], edge['point_count']), np.array([])
    relative = b['inverse'] @ a['native']
    errors = _errors(relative, edge['_pa'], edge['_pb'])
    return _stats(errors, edge['point_count']), errors


def _pooled_statistics(edges, geometry):
    errors = [_edge_statistics(edge, geometry)[1] for edge in edges]
    return _stats(np.concatenate(errors) if errors else [], sum(edge['point_count'] for edge in edges))


def solve_global_alignment(nodes, edges, config=None):
    """Solve each measured-constraint component with a fixed lowest-ID anchor.

    Inputs are node dicts (frame_id, width, height) and accepted edge dicts
    (a, b, homography_a_to_b, points_a, points_b, optional kind/edge_id).
    Coordinates must be native finite Nx2 pixels. Schema errors raise ValueError;
    unusable geometric edges are reported under rejected_edges and are excluded.
    Unsafe full-frame homography extrapolations with usable measured points may
    remain graph edges, explicitly labeled for a measurement-derived similarity
    warm start. Similarities are initialization only; the objective remains fully
    projective and uses the unchanged measured correspondences.
    Unknown config keys are ignored so orchestration can pass a shared config.

    Eight parameters per non-anchor normalized homography are optimized jointly
    using symmetric relative reprojection
    residuals. Correspondence capping is deterministic and spatial; published
    pixel diagnostics use ALL supplied correspondences, including outliers.
    LSMR iterations are bounded independently of the outer evaluation budget.
    Only converged, geometrically valid, non-worsening robust-cost results are
    accepted. Exhaustion/failure publishes flagged initialization only. Invalid
    initialization anywhere suppresses the entire component's published layout.
    The final returned solver candidate and its diagnostics are retained under
    candidate_* fields even when convergence/acceptance fails; those fields do
    not authorize treating the candidate as an accepted global layout.
    """
    cfg = _settings(config)
    indexed, accepted, rejected = _validate(list(nodes), list(edges), cfg)
    graph = _DisjointSet(indexed)
    for edge in accepted:
        graph.join(edge['a'], edge['b'])
    grouped = {}
    for fid in sorted(indexed):
        grouped.setdefault(graph.find(fid), []).append(fid)
    result = {'nodes': [], 'components': [], 'edges': [], 'rejected_edges': rejected,
              'settings': cfg, 'limitations': [
                  'Coordinates are projective image-plane pixels within separate components; no metric or geographic accuracy is claimed.',
                  'Residuals use measured correspondences, not independent ground truth; robust loss does not certify correct matches.',
                  'Homographies approximate a planar scene; parallax and biased correspondences may produce misleading layouts.',
                  'Loop-poor graphs may retain substantial projective scale or shape drift despite low fitted residuals and finite footprints.',
                  'Soft horizon/determinant penalties aid optimization; strict footprint validation still gates publication of optimized results.',
                  'Disconnected components are never joined without measured edges. Invalid geometry and unconverged optimization are explicitly flagged.',
              ]}
    for component_id, ids in enumerate(sorted(grouped.values(), key=lambda values: values[0]), 1):
        members = set(ids)
        component_edges = [edge for edge in accepted if edge['a'] in members]
        anchor = indexed[ids[0]]
        initial, tree = _initialize(ids, component_edges)
        initial_geometry = {fid: _geometry(initial.get(fid), indexed[fid], anchor, cfg) for fid in ids}
        initial_valid = all(g['valid'] for g in initial_geometry.values())
        unsafe_tree_edges = [edge['edge_id'] for edge in component_edges
                             if edge['edge_id'] in tree and not edge['homography_footprint_valid']]
        homography_attempt = {'valid': bool(initial_valid and not unsafe_tree_edges),
                              'invalid_nodes': {str(fid): initial_geometry[fid]['reasons']
                                                for fid in ids if not initial_geometry[fid]['valid']},
                              'unsafe_tree_edges': unsafe_tree_edges,
                              'pixel_residuals': _pooled_statistics(component_edges, initial_geometry)}
        initialization_model = 'homography'
        if not homography_attempt['valid']:
            initial, tree = _initialize(ids, component_edges, model='similarity')
            initial_geometry = {fid: _geometry(initial.get(fid), indexed[fid], anchor, cfg) for fid in ids}
            initial_valid = all(g['valid'] for g in initial_geometry.values())
            initialization_model = 'similarity'
        pre_errors = []
        edge_records = []
        for edge in component_edges:
            pre, errors = _edge_statistics(edge, initial_geometry)
            pre_errors.extend(errors.tolist())
            edge_records.append({key: edge[key] for key in ('edge_id', 'a', 'b', 'kind', 'point_count', 'used_point_count', 'initialization_weight',
                                                           'homography_footprint_valid', 'homography_footprint_failure_reasons')})
            edge_records[-1].update(component_id=component_id, in_initialization_tree=edge['edge_id'] in tree,
                                   pre=pre, post=None, candidate=None)
        expected_count = sum(edge['point_count'] for edge in component_edges)
        component = {'component_id': component_id, 'anchor_frame_id': ids[0], 'node_ids': ids,
                     'edge_ids': [edge['edge_id'] for edge in component_edges], 'status': 'initialization_only',
                     'initialization': {'valid': initial_valid, 'method': 'maximum_quality_spanning_tree',
                                        'model': initialization_model, 'homography_attempt': homography_attempt,
                                        'fallback_reason': None if initialization_model == 'homography' else 'Homography tree has unsafe full-frame geometry; similarities are fitted to the measured correspondences.',
                                        'tree_edge_ids': tree, 'pixel_residuals': _stats(pre_errors, expected_count),
                                        'invalid_nodes': {str(fid): initial_geometry[fid]['reasons'] for fid in ids if not initial_geometry[fid]['valid']}},
                     'optimization': {'attempted': False, 'success': False, 'accepted': False,
                                      'message': None, 'nfev': 0, 'njev': 0, 'residual_evaluations': 0,
                                      'jacobian_evaluations': 0, 'jacobian_method': cfg['jacobian'],
                                      'initial_cost': None, 'final_cost': None, 'optimality': None,
                                      'pixel_residuals': None, 'candidate_pixel_residuals': None}}
        final_geometry = initial_geometry
        candidate_geometry, candidate_matrices = None, None
        if cfg['verbose']:
            print(f'Global component {component_id}: anchor={ids[0]}, nodes={len(ids)}, edges={len(component_edges)}, initialization_model={initialization_model}, valid_initialization={initial_valid}', flush=True)
        if not initial_valid:
            component['status'] = 'invalid_initialization'
            component['optimization']['message'] = 'Skipped: at least one spanning-tree node has unusable geometry.'
        elif len(ids) == 1:
            component['status'] = 'isolated'
            component['optimization']['message'] = 'Isolated anchor; no measured relative alignment or optimization.'
        else:
            started = time.monotonic()
            x0, residual, sparsity, unpack, calls = _objective(ids, component_edges, initial, indexed, cfg)
            initial_cost = _cost(residual(x0), cfg)
            optimization = component['optimization']
            optimization.update(attempted=True, initial_cost=initial_cost,
                                setup_seconds=float(time.monotonic()-started))
            solver_started = time.monotonic()
            try:
                solved = least_squares(residual, x0, jac=residual.jacobian if cfg['jacobian'] == 'analytic' else '2-point', jac_sparsity=sparsity,
                                       method='trf', tr_solver='lsmr', x_scale='jac', loss=cfg['loss'],
                                       tr_options={'maxiter': cfg['lsmr_maxiter'],
                                                   'atol': cfg['lsmr_atol'], 'btol': cfg['lsmr_btol']},
                                       f_scale=cfg['f_scale'], max_nfev=cfg['max_nfev'],
                                       ftol=cfg['ftol'], xtol=cfg['xtol'], gtol=cfg['gtol'])
                optimization['solver_seconds'] = float(time.monotonic()-solver_started)
                final_cost = _cost(residual(solved.x), cfg)
                candidate = unpack(solved.x)
                candidate_matrices = dict(zip(ids, candidate))
                candidate_geometry = {fid: _geometry(candidate[i], indexed[fid], anchor, cfg) for i, fid in enumerate(ids)}
                geometrically_valid = all(g['valid'] for g in candidate_geometry.values())
                accepted_solution = bool(solved.success and geometrically_valid and math.isfinite(final_cost)
                                         and final_cost <= initial_cost + max(1e-12, initial_cost*1e-8))
                optimality = getattr(solved, 'optimality', None)
                optimality = float(optimality) if optimality is not None and math.isfinite(float(optimality)) else None
                optimization.update(success=bool(solved.success), accepted=accepted_solution,
                                    message=str(solved.message), solver_status=int(solved.status),
                                    nfev=int(solved.nfev), njev=int(solved.njev or 0), final_cost=final_cost,
                                    geometry_valid=geometrically_valid, optimality=optimality,
                                    invalid_nodes={str(fid): g['reasons'] for fid, g in candidate_geometry.items() if not g['valid']})
                candidate_errors = []
                for edge, record in zip(component_edges, edge_records):
                    stats, errors = _edge_statistics(edge, candidate_geometry)
                    record['candidate'] = stats
                    candidate_errors.extend(errors.tolist())
                optimization['candidate_pixel_residuals'] = _stats(candidate_errors, expected_count)
                if accepted_solution:
                    component['status'] = 'optimized'
                    final_geometry = candidate_geometry
                    for record in edge_records:
                        record['post'] = record['candidate']
                    optimization['pixel_residuals'] = optimization['candidate_pixel_residuals']
                else:
                    optimization['fallback'] = 'Initialization retained; optimizer output is not a published layout.'
            except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError) as error:
                optimization.update(message=f'Optimization failed: {type(error).__name__}: {error}',
                                    fallback='Initialization retained; no successful optimized layout.')
                optimization.setdefault('solver_seconds', float(time.monotonic()-solver_started))
            optimization.update(residual_evaluations=calls[0],
                                jacobian_evaluations=calls[1] if cfg['jacobian'] == 'analytic' else optimization['njev'],
                                elapsed_seconds=float(time.monotonic()-started))
        for fid in ids:
            initial_node, final_node = initial_geometry[fid], final_geometry[fid]
            candidate_node = candidate_geometry[fid] if candidate_geometry is not None else None
            published = initial_valid and final_node['valid']
            initial_native, candidate_native = None, None
            if initial.get(fid) is not None:
                matrix = anchor['_Ci'] @ initial[fid] @ indexed[fid]['_C']
                if np.isfinite(matrix).all():
                    initial_native = matrix.tolist()
            if candidate_matrices is not None:
                matrix = anchor['_Ci'] @ candidate_matrices[fid] @ indexed[fid]['_C']
                if np.isfinite(matrix).all():
                    candidate_native = matrix.tolist()
            result['nodes'].append({
                'frame_id': fid, 'width': indexed[fid]['width'], 'height': indexed[fid]['height'],
                'component_id': component_id, 'is_anchor': fid == ids[0], 'valid': bool(published),
                'frame_to_component': final_node['native'].tolist() if published else None,
                'component_to_frame': final_node['inverse'].tolist() if published else None,
                'corners': final_node['corners'].tolist() if published else None,
                'transform_source': component['status'],
                'failure_reasons': [] if published else ['component_has_invalid_initialization'] + initial_node['reasons'],
                'initial_frame_to_component': initial_native,
                'initial_valid': initial_node['valid'], 'initial_failure_reasons': initial_node['reasons'],
                'initial_corners': initial_node['corners'].tolist() if initial_node['valid'] else None,
                'candidate_frame_to_component': candidate_native,
                'candidate_component_to_frame': candidate_node['inverse'].tolist() if candidate_node and candidate_node['valid'] else None,
                'candidate_corners': candidate_node['corners'].tolist() if candidate_node and candidate_node['valid'] else None,
                'candidate_valid': bool(candidate_node and candidate_node['valid']),
                'candidate_failure_reasons': candidate_node['reasons'] if candidate_node else ['no_solver_candidate'],
            })
        result['components'].append(component)
        result['edges'].extend(edge_records)
        if cfg['verbose']:
            print(f'Global component {component_id} finished: {component["status"]}', flush=True)
    result['nodes'].sort(key=lambda node: node['frame_id'])
    return result
