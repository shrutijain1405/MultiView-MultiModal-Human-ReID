from collections import Counter
from numbers import Integral
import math

import numpy as np


VARIANTS = ('direct', 'initial', 'published', 'candidate')
FIELDS = {'initial': 'initial_frame_to_component', 'published': 'frame_to_component',
          'candidate': 'candidate_frame_to_component'}
DIAGNOSTIC_RULES = {
    'worst_edges_per_component': 5,
    'spatial_grid_shape': [4, 4],
    'residual_variants': list(VARIANTS),
    'reported_percentile': 90,
    'percentile_method': 'linear',
    'projection_relative_epsilon_multiplier': 16,
    'pixel_residual': 'Half the sum of forward and backward Euclidean reprojection errors in native pixels.',
    'fraction_residual': 'Half the sum of forward error divided by target image diagonal and backward error divided by source image diagonal.',
    'normalization': 'Center at ((width-1)/2,(height-1)/2), divide both coordinates by hypot(width,height).',
    'ranking': 'Accepted graph edges only; descending p90_fraction, then ascending source frame ID, target frame ID, edge ID.',
    'pooling': 'All measured correspondences on accepted graph edges; no point capping or edge averaging.',
    'spatial_bins': 'Source-image grid; mean vectors are predicted target minus observed target in native target pixels.',
}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if value is None or isinstance(value, str):
        return value
    raise ValueError('Unsupported value in recorded diagnostic metadata.')


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}.')
    return int(value)


def _finite(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _time(node):
    for field in ('relative_seconds', 'timestamp_seconds'):
        if node.get(field) is not None:
            value = _finite(node[field])
            if value is None:
                raise ValueError(f'Invalid {field} for frame {node["frame_id"]}.')
            return value
    return None


def _normalization(node):
    diagonal = math.hypot(node['width'], node['height'])
    return np.array([[1/diagonal, 0., -(node['width']-1)/(2*diagonal)],
                     [0., 1/diagonal, -(node['height']-1)/(2*diagonal)], [0., 0., 1.]])


def _matrix(value):
    if value is None:
        return None, 'transform_unavailable'
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None, 'invalid_transform_array'
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return None, 'nonfinite_or_invalid_transform'
    magnitude = float(np.max(np.abs(matrix)))
    if magnitude == 0:
        return None, 'singular_transform'
    matrix = matrix / magnitude
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return None, 'singular_transform'
    if not np.isfinite(inverse).all():
        return None, 'nonfinite_transform_inverse'
    return matrix, None


def _points(value, name):
    try:
        points = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} must be a nonempty finite Nx2 array.') from error
    if points.ndim != 2 or points.shape[1:] != (2,) or len(points) == 0 or not np.isfinite(points).all():
        raise ValueError(f'{name} must be a nonempty finite Nx2 array.')
    return points


def _project(points, matrix):
    homogeneous = np.column_stack((points, np.ones(len(points))))
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        projected = homogeneous @ matrix.T
        scale = np.abs(homogeneous) @ np.abs(matrix[2])
        valid = np.isfinite(projected).all(axis=1) & (np.abs(projected[:, 2]) > DIAGNOSTIC_RULES['projection_relative_epsilon_multiplier']*np.finfo(float).eps*scale)
        result = np.full((len(points), 2), np.nan)
        result[valid] = projected[valid, :2] / projected[valid, 2, None]
    valid &= np.isfinite(result).all(axis=1)
    return result, valid


def _stats(errors_px, errors_fraction, available=True, reason=None):
    errors_px, errors_fraction = np.asarray(errors_px), np.asarray(errors_fraction)
    valid = np.isfinite(errors_px) & np.isfinite(errors_fraction)
    result = {'available': bool(available), 'reason': reason, 'count': int(len(errors_px)),
              'valid_count': int(valid.sum()), 'valid': bool(available and len(valid) > 0 and valid.all()),
              'median_px': None, 'p90_px': None, 'rmse_px': None,
              'median_fraction': None, 'p90_fraction': None}
    if valid.any():
        px, fraction = errors_px[valid], errors_fraction[valid]
        maximum = float(np.max(px))
        rmse = maximum * math.sqrt(float(np.mean((px/maximum)**2))) if maximum else 0.
        result.update(median_px=float(np.median(px)), p90_px=float(np.percentile(px, DIAGNOSTIC_RULES['reported_percentile'], method=DIAGNOSTIC_RULES['percentile_method'])),
                      rmse_px=_finite(rmse), median_fraction=float(np.median(fraction)),
                      p90_fraction=float(np.percentile(fraction, DIAGNOSTIC_RULES['reported_percentile'], method=DIAGNOSTIC_RULES['percentile_method'])))
    return result


def _condition(matrix, a, b, reason=None):
    result = {'available': matrix is not None, 'valid': False, 'native_condition': None,
              'normalized_condition': None, 'reason': reason}
    if matrix is not None:
        try:
            normalized = _normalization(b) @ matrix @ np.linalg.inv(_normalization(a))
            result['native_condition'] = _finite(np.linalg.cond(matrix))
            result['normalized_condition'] = _finite(np.linalg.cond(normalized))
            result['valid'] = result['native_condition'] is not None and result['normalized_condition'] is not None
            if not result['valid']:
                result['reason'] = 'nonfinite_condition_number'
        except np.linalg.LinAlgError:
            result['reason'] = 'condition_number_failed'
    return result


def _condition_summary(items):
    result = {'count': len(items), 'available_count': sum(item['available'] for item in items)}
    for source, label in (('native_condition', 'native_condition'), ('normalized_condition', 'normalized_condition')):
        values = [item[source] for item in items if item[source] is not None]
        result['median_'+label] = float(np.median(values)) if values else None
        result['max_'+label] = max(values) if values else None
    return result


def _pair_data(points_a, points_b, matrix, a, b, reason=None):
    count = len(points_a)
    forward, backward = np.full((count, 2), np.nan), np.full((count, 2), np.nan)
    errors_px, errors_fraction = np.full(count, np.nan), np.full(count, np.nan)
    valid = np.zeros(count, dtype=bool)
    if matrix is not None:
        predicted_b, good_b = _project(points_a, matrix)
        predicted_a, good_a = _project(points_b, np.linalg.inv(matrix))
        valid = good_a & good_b
        with np.errstate(over='ignore', invalid='ignore'):
            forward[valid] = predicted_b[valid]-points_b[valid]
            backward[valid] = predicted_a[valid]-points_a[valid]
            ef = np.hypot(forward[:, 0], forward[:, 1])
            eb = np.hypot(backward[:, 0], backward[:, 1])
            errors_px = ef/2 + eb/2
            errors_fraction = ef/(2*math.hypot(b['width'], b['height'])) + eb/(2*math.hypot(a['width'], a['height']))
        valid &= np.isfinite(errors_px) & np.isfinite(errors_fraction)
        forward[~valid], backward[~valid] = np.nan, np.nan
        errors_px[~valid], errors_fraction[~valid] = np.nan, np.nan
    return {'available': matrix is not None, 'reason': reason, 'forward': forward, 'backward': backward,
            'errors_px': errors_px, 'errors_fraction': errors_fraction, 'valid': valid,
            'stats': _stats(errors_px, errors_fraction, matrix is not None, reason)}


def _pooled(items):
    count = sum(len(item['errors_px']) for item in items)
    available = any(item['available'] for item in items)
    reason = None if items and all(item['available'] for item in items) else 'some_transforms_unavailable' if available else 'no_available_observations'
    px = np.concatenate([item['errors_px'] for item in items]) if count else np.empty(0)
    fraction = np.concatenate([item['errors_fraction'] for item in items]) if count else np.empty(0)
    return _stats(px, fraction, available, reason)


def _nullable(values):
    array = np.asarray(values)
    if array.ndim == 1:
        return [float(value) if np.isfinite(value) else None for value in array]
    return [row.tolist() if np.isfinite(row).all() else None for row in array]


def _bins(points, data, node):
    row_count, column_count = DIAGNOSTIC_RULES['spatial_grid_shape']
    columns = np.clip((column_count*points[:, 0]/node['width']).astype(int), 0, column_count-1)
    rows = np.clip((row_count*points[:, 1]/node['height']).astype(int), 0, row_count-1)
    bins = []
    for row in range(row_count):
        for column in range(column_count):
            select = (rows == row) & (columns == column)
            stats = _stats(data['errors_px'][select], data['errors_fraction'][select], data['available'], data['reason'])
            good = select & data['valid']
            mean = np.mean(data['forward'][good], axis=0) if good.any() else [None, None]
            bins.append({'row': row, 'column': column, 'count': stats['count'], 'valid_count': stats['valid_count'],
                         'mean_forward_dx_px': _finite(mean[0]), 'mean_forward_dy_px': _finite(mean[1]),
                         'median_px': stats['median_px'], 'p90_px': stats['p90_px'],
                         'median_fraction': stats['median_fraction'], 'p90_fraction': stats['p90_fraction']})
    return bins


def _inputs(nodes, measured_edges, solution):
    indexed = {}
    for raw in nodes:
        if not isinstance(raw, dict):
            raise ValueError('Nodes must be dictionaries.')
        fid = _integer(raw.get('frame_id'), 'frame_id')
        if fid in indexed:
            raise ValueError(f'Duplicate frame_id {fid}.')
        indexed[fid] = {**raw, 'frame_id': fid,
                        'width': _integer(raw.get('width'), 'width', 2),
                        'height': _integer(raw.get('height'), 'height', 2)}
        _time(indexed[fid])
    if not indexed:
        raise ValueError('Diagnostics require at least one node.')
    if not isinstance(solution, dict):
        raise ValueError('solution must be a dictionary.')
    stored = {}
    for raw in solution.get('nodes', []):
        if not isinstance(raw, dict):
            raise ValueError('Solution nodes must be dictionaries.')
        fid = _integer(raw.get('frame_id'), 'solution frame_id')
        if fid in stored or fid not in indexed:
            raise ValueError('Duplicate or unknown solution frame ID.')
        stored[fid] = raw
    if set(stored) != set(indexed):
        raise ValueError('Solution nodes must match all supplied nodes.')
    components, membership = {}, {}
    for raw in solution.get('components', []):
        if not isinstance(raw, dict):
            raise ValueError('Solution components must be dictionaries.')
        cid = _integer(raw.get('component_id'), 'component_id')
        if cid in components:
            raise ValueError('Duplicate component ID.')
        ids = [_integer(fid, 'component node ID') for fid in raw.get('node_ids', [])]
        if not ids or len(ids) != len(set(ids)) or any(fid not in indexed or fid in membership for fid in ids):
            raise ValueError('Invalid, duplicate, or unknown component nodes.')
        anchor = _integer(raw.get('anchor_frame_id'), 'anchor_frame_id')
        if anchor not in ids:
            raise ValueError('Component anchor is not a component node.')
        components[cid] = {**raw, 'component_id': cid, 'node_ids': sorted(ids), 'anchor_frame_id': anchor}
        membership.update({fid: cid for fid in ids})
    if set(membership) != set(indexed) or any(stored[fid].get('component_id') != membership[fid] for fid in indexed):
        raise ValueError('Solution component membership is inconsistent.')
    rejected, accepted_records = set(), {}
    for edge in solution.get('rejected_edges', []):
        if not isinstance(edge, dict) or 'edge_id' not in edge or str(edge['edge_id']) in rejected:
            raise ValueError('Invalid or duplicate rejected solution edge ID.')
        rejected.add(str(edge['edge_id']))
    for edge in solution.get('edges', []):
        if not isinstance(edge, dict) or 'edge_id' not in edge or str(edge['edge_id']) in accepted_records:
            raise ValueError('Invalid or duplicate accepted solution edge ID.')
        eid = str(edge['edge_id'])
        accepted_records[eid] = (_integer(edge.get('a'), 'solution edge a'), _integer(edge.get('b'), 'solution edge b'))
    accepted_ids = set(accepted_records) if 'edges' in solution else None
    if rejected & set(accepted_records):
        raise ValueError('Solution edge cannot be both accepted and rejected.')
    edges, ids = [], set()
    adjacency = {fid: set() for fid in indexed}
    for index, raw in enumerate(measured_edges):
        if not isinstance(raw, dict):
            raise ValueError('Measured edges must be dictionaries.')
        eid = str(raw.get('edge_id', f'edge_{index:06d}'))
        if eid in ids:
            raise ValueError(f'Duplicate edge_id {eid}.')
        ids.add(eid)
        a, b = _integer(raw.get('a'), 'edge a'), _integer(raw.get('b'), 'edge b')
        if a not in indexed or b not in indexed or a == b:
            raise ValueError(f'Unknown or identical endpoints for edge {eid}.')
        pa, pb = _points(raw.get('points_a'), f'{eid}.points_a'), _points(raw.get('points_b'), f'{eid}.points_b')
        if pa.shape != pb.shape:
            raise ValueError(f'Mismatched correspondence arrays in {eid}.')
        for points, node in ((pa, indexed[a]), (pb, indexed[b])):
            if np.any(points < 0) or np.any(points[:, 0] >= node['width']) or np.any(points[:, 1] >= node['height']):
                raise ValueError(f'Correspondences outside frame dimensions in {eid}.')
        accepted = eid in accepted_ids if accepted_ids is not None else eid not in rejected
        if accepted:
            if eid in accepted_records and accepted_records[eid] != (a, b):
                raise ValueError(f'Solution endpoints conflict with measured edge {eid}.')
            if membership[a] != membership[b]:
                raise ValueError(f'Accepted edge {eid} crosses recorded components.')
            adjacency[a].add(b)
            adjacency[b].add(a)
        edges.append({**raw, 'edge_id': eid, 'a': a, 'b': b, '_pa': pa, '_pb': pb, '_accepted': accepted})
    if accepted_ids is not None and not accepted_ids <= ids:
        raise ValueError('Solution references accepted edges absent from measured_edges.')
    if not rejected <= ids:
        raise ValueError('Solution references rejected edges absent from measured_edges.')
    accepted_component_ids = {cid: set() for cid in components}
    for edge in edges:
        if edge['_accepted']:
            accepted_component_ids[membership[edge['a']]].add(edge['edge_id'])
    for component in components.values():
        start = component['node_ids'][0]
        reached, pending = {start}, [start]
        while pending:
            for neighbor in adjacency[pending.pop()]-reached:
                reached.add(neighbor)
                pending.append(neighbor)
        if reached != set(component['node_ids']):
            raise ValueError('Recorded component merges disconnected measured graphs.')
        if 'edge_ids' in component:
            recorded_ids = [str(eid) for eid in component['edge_ids']]
            actual_ids = accepted_component_ids[component['component_id']]
            if len(recorded_ids) != len(set(recorded_ids)) or set(recorded_ids) != actual_ids:
                raise ValueError('Recorded component edge IDs are inconsistent.')
    return indexed, stored, components, membership, sorted(edges, key=lambda e: (e['a'], e['b'], e['edge_id']))


def build_alignment_diagnostics(nodes, measured_edges, solution, attempts, candidate_plan=None):
    indexed, stored, components, membership, measured = _inputs(list(nodes), list(measured_edges), solution)
    placements, frame_conditioning, warnings = {}, {}, []
    for fid, node in indexed.items():
        placements[fid], frame_conditioning[fid] = {}, {}
        anchor = indexed[components[membership[fid]]['anchor_frame_id']]
        for variant, field in FIELDS.items():
            matrix, reason = _matrix(stored[fid].get(field))
            placements[fid][variant] = (matrix, reason)
            frame_conditioning[fid][variant] = _condition(matrix, node, anchor, reason)
            if matrix is None and stored[fid].get(field) is not None:
                warnings.append({'frame_id': fid, 'variant': variant, 'reason': reason})
    edge_records, raw_data = [], {}
    component_edges = {cid: [] for cid in components}
    component_measured_counts = {cid: 0 for cid in components}
    incident_edges = {fid: [] for fid in indexed}
    measured_incident_counts = {fid: 0 for fid in indexed}
    for edge in measured:
        a, b, eid = edge['a'], edge['b'], edge['edge_id']
        same_component = membership[a] == membership[b]
        cid = membership[a] if same_component else None
        record = {'edge_id': eid, 'a': a, 'b': b, 'kind': str(edge.get('kind', 'unknown')),
                  'component_id': cid, 'component_ids': [membership[a], membership[b]],
                  'accepted_by_solver': edge['_accepted'], 'a_time_seconds': _time(indexed[a]),
                  'b_time_seconds': _time(indexed[b]), 'point_count': len(edge['_pa']),
                  'candidate_accepted': components[cid].get('optimization', {}).get('accepted') is True if cid is not None else False,
                  'residuals': {}, 'conditioning': {},
                  'correspondence_geometry': {'source_rank': int(np.linalg.matrix_rank(edge['_pa']-np.mean(edge['_pa'], axis=0))),
                                              'target_rank': int(np.linalg.matrix_rank(edge['_pb']-np.mean(edge['_pb'], axis=0)))}}
        raw_data[eid] = {}
        for variant in VARIANTS:
            if variant == 'direct':
                matrix, reason = _matrix(edge.get('homography_a_to_b'))
            elif not same_component:
                matrix, reason = None, 'different_component_coordinate_systems'
            else:
                ga, ra = placements[a][variant]
                gb, rb = placements[b][variant]
                if ga is None or gb is None:
                    matrix, reason = None, f'a:{ra};b:{rb}'
                else:
                    matrix, reason = _matrix(np.linalg.inv(gb) @ ga)
            data = _pair_data(edge['_pa'], edge['_pb'], matrix, indexed[a], indexed[b], reason)
            raw_data[eid][variant] = data
            record['residuals'][variant] = data['stats']
            record['conditioning'][variant] = _condition(matrix, indexed[a], indexed[b], reason)
        edge_records.append(record)
        for component_id in set(record['component_ids']):
            component_measured_counts[component_id] += 1
        measured_incident_counts[a] += 1
        measured_incident_counts[b] += 1
        if record['accepted_by_solver']:
            component_edges[cid].append(record)
            incident_edges[a].append(record)
            incident_edges[b].append(record)
    component_records, worst_edges = [], []
    selected_ids = set()
    for cid, component in sorted(components.items()):
        records = component_edges[cid]
        times = [_time(indexed[fid]) for fid in component['node_ids']]
        times = [value for value in times if value is not None]
        optimization = component.get('optimization', {})
        optimization_record = {key: optimization.get(key) for key in ('attempted', 'success', 'accepted', 'message', 'solver_status', 'nfev', 'njev', 'residual_evaluations', 'geometry_valid')}
        for key in ('initial_cost', 'final_cost', 'optimality', 'elapsed_seconds', 'setup_seconds', 'solver_seconds'):
            optimization_record[key] = _finite(optimization.get(key))
        component_records.append({'component_id': cid, 'anchor_frame_id': component['anchor_frame_id'],
                                  'node_ids': component['node_ids'], 'count': len(component['node_ids']),
                                  'accepted_edge_count': len(records), 'measured_edge_count': component_measured_counts[cid],
                                  'start_seconds': min(times) if times else None, 'end_seconds': max(times) if times else None,
                                  'status': component.get('status', 'unknown'),
                                  'initialization_model': component.get('initialization', {}).get('model'),
                                  'optimization': optimization_record,
                                  'source_info': {'initial': 'recorded_initialization', 'published': 'recorded_published_transform',
                                                  'candidate': 'recorded_solver_candidate', 'candidate_accepted': optimization.get('accepted') is True},
                                  'residuals': {v: _pooled([raw_data[e['edge_id']][v] for e in records]) for v in VARIANTS},
                                  'conditioning': {v: _condition_summary([e['conditioning'][v] for e in records]) if v == 'direct' else
                                                    _condition_summary([frame_conditioning[fid][v] for fid in component['node_ids']]) for v in VARIANTS}})
        worst = {'component_id': cid}
        for variant in ('published', 'candidate'):
            eligible = [e for e in records if e['residuals'][variant]['p90_fraction'] is not None]
            selected = sorted(eligible, key=lambda e: (-e['residuals'][variant]['p90_fraction'], e['a'], e['b'], e['edge_id']))[:DIAGNOSTIC_RULES['worst_edges_per_component']]
            worst[variant] = [e['edge_id'] for e in selected]
            selected_ids.update(worst[variant])
        worst_edges.append(worst)
    frames = []
    for fid in sorted(indexed):
        incident = incident_edges[fid]
        frames.append({'frame_id': fid, 'component_id': membership[fid], 'relative_seconds': _time(indexed[fid]),
                       'incident_edge_count': len(incident),
                       'measured_incident_edge_count': measured_incident_counts[fid],
                       'residuals': {v: _pooled([raw_data[e['edge_id']][v] for e in incident]) for v in VARIANTS},
                       'conditioning': frame_conditioning[fid]})
    measured_by_id = {edge['edge_id']: edge for edge in measured}
    selected_pairs = []
    for record in edge_records:
        eid = record['edge_id']
        if eid not in selected_ids:
            continue
        edge = measured_by_id[eid]
        a, b = indexed[edge['a']], indexed[edge['b']]
        selected_pairs.append({**record, 'width_a': a['width'], 'height_a': a['height'],
                               'width_b': b['width'], 'height_b': b['height'],
                               'points_a': edge['_pa'].tolist(), 'points_b': edge['_pb'].tolist(),
                               'point_diagnostics': {v: {'available': raw_data[eid][v]['available'],
                                                        'forward_vectors_px': _nullable(raw_data[eid][v]['forward']),
                                                        'backward_vectors_px': _nullable(raw_data[eid][v]['backward']),
                                                        'errors_px': _nullable(raw_data[eid][v]['errors_px']),
                                                        'errors_fraction': _nullable(raw_data[eid][v]['errors_fraction']),
                                                        'valid': raw_data[eid][v]['valid'].tolist()} for v in VARIANTS},
                               'spatial_bins': {v: _bins(edge['_pa'], raw_data[eid][v], a) for v in VARIANTS}})
    attempts = list(attempts)
    return _json_safe({'schema_version': 1, 'validation': {'valid': True, 'warnings': warnings},
            'rules': DIAGNOSTIC_RULES,
            'summary': {'node_count': len(indexed), 'edge_count': len(measured), 'component_count': len(components),
                        'measured_edge_count': len(measured), 'accepted_edge_count': sum(edge['_accepted'] for edge in measured),
                        'rejected_measured_edge_count': sum(not edge['_accepted'] for edge in measured),
                        'attempt_count': len(attempts), 'accepted_attempt_count': sum(isinstance(row, dict) and row.get('accepted') is True for row in attempts),
                        'edge_kinds': dict(Counter(edge['kind'] for edge in edge_records)),
                        'candidate_plan_present': candidate_plan is not None},
            'components': component_records, 'edges': edge_records, 'frames': frames,
            'rejected_measured_edge_ids': [edge['edge_id'] for edge in measured if not edge['_accepted']],
            'worst_edges': worst_edges, 'selected_pairs': selected_pairs})
