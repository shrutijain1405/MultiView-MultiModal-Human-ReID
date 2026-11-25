from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix

from . import global_geometry as g


def _objective(ids, edges, initial, indexed, cfg):
    _, full_residual, full_sparsity, full_unpack, calls = g._objective(ids, edges, initial, indexed, cfg)
    count = len(ids) - 1
    rows = (8 * np.arange(count)[:, None] + np.array([0, 1, 2, 3, 4, 5])).ravel()
    columns = (4 * np.arange(count)[:, None] + np.array([0, 1, 2, 1, 0, 3])).ravel()
    values = np.tile(np.array([1., -1., 1., 1., 1., 1.]), count)
    embedding = coo_matrix((values, (rows, columns)), shape=(8 * count, 4 * count)).tocsr()
    x0 = np.concatenate([np.array([initial[fid][0, 0], initial[fid][1, 0],
                                   initial[fid][0, 2], initial[fid][1, 2]]) for fid in ids[1:]])
    sparsity = (full_sparsity @ abs(embedding)).astype(bool).astype(np.uint8).tocsr()

    def residual(parameters):
        return full_residual(embedding @ parameters)

    def jacobian(parameters):
        return (full_residual.jacobian(embedding @ parameters) @ embedding).tocsr()

    def unpack(parameters):
        return full_unpack(embedding @ parameters)

    residual.jacobian = jacobian
    return x0, residual, sparsity, unpack, calls


def solve_global_similarity(nodes, training_edges, config=None):
    cfg = g._settings(config)
    indexed, accepted, rejected = g._validate(list(nodes), list(training_edges), cfg)
    graph = g._DisjointSet(indexed)
    for edge in accepted:
        graph.join(edge['a'], edge['b'])
    grouped = {}
    for fid in sorted(indexed):
        grouped.setdefault(graph.find(fid), []).append(fid)
    result = {'nodes': [], 'components': [], 'edges': [], 'rejected_edges': rejected,
              'settings': cfg, 'model': 'similarity', 'limitations': [
                  'Coordinates are image-plane pixels within separate components; no metric or geographic accuracy is claimed.',
                  'Only supplied training correspondences are accessed; no independent validation or ground-truth accuracy is established here.',
                  'Orientation-preserving similarities model translation, rotation and uniform scale; perspective, shear and parallax are not represented.',
                  'Robust loss and numerical convergence do not certify correct matches or a physically accurate layout.',
                  'Disconnected components are never joined without measured edges. Invalid geometry and unconverged optimization are explicitly flagged.',
              ]}
    for component_id, ids in enumerate(sorted(grouped.values(), key=lambda values: values[0]), 1):
        members = set(ids)
        component_edges = [edge for edge in accepted if edge['a'] in members]
        anchor = indexed[ids[0]]
        initial, tree = g._initialize(ids, component_edges, model='similarity')
        initial_geometry = {fid: g._geometry(initial.get(fid), indexed[fid], anchor, cfg) for fid in ids}
        initial_valid = all(value['valid'] for value in initial_geometry.values())
        initialization_model = 'similarity'
        homography_attempt = {'attempted': False, 'valid': None, 'invalid_nodes': {},
                              'unsafe_tree_edges': [], 'pixel_residuals': None}
        pre_errors = []
        edge_records = []
        for edge in component_edges:
            pre, errors = g._edge_statistics(edge, initial_geometry)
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
                                        'fallback_reason': None,
                                        'tree_edge_ids': tree, 'pixel_residuals': g._stats(pre_errors, expected_count),
                                        'invalid_nodes': {str(fid): initial_geometry[fid]['reasons'] for fid in ids if not initial_geometry[fid]['valid']}},
                     'optimization': {'model': 'similarity', 'parameters_per_nonanchor': 4, 'attempted': False, 'success': False, 'accepted': False,
                                      'message': None, 'nfev': 0, 'njev': 0, 'residual_evaluations': 0,
                                      'jacobian_evaluations': 0, 'jacobian_method': cfg['jacobian'],
                                      'initial_cost': None, 'final_cost': None, 'optimality': None,
                                      'pixel_residuals': None, 'candidate_pixel_residuals': None}}
        final_geometry = initial_geometry
        candidate_geometry, candidate_matrices = None, None
        if cfg['verbose']:
            print(f'Global similarity component {component_id}: anchor={ids[0]}, nodes={len(ids)}, edges={len(component_edges)}, initialization_model={initialization_model}, valid_initialization={initial_valid}', flush=True)
        if not initial_valid:
            component['status'] = 'invalid_initialization'
            component['optimization']['message'] = 'Skipped: at least one spanning-tree node has unusable geometry.'
        elif len(ids) == 1:
            component['status'] = 'isolated'
            component['optimization']['message'] = 'Isolated anchor; no measured relative alignment or optimization.'
        else:
            started = time.monotonic()
            x0, residual, sparsity, unpack, calls = _objective(ids, component_edges, initial, indexed, cfg)
            initial_cost = g._cost(residual(x0), cfg)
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
                final_cost = g._cost(residual(solved.x), cfg)
                candidate = unpack(solved.x)
                candidate_matrices = dict(zip(ids, candidate))
                candidate_geometry = {fid: g._geometry(candidate[i], indexed[fid], anchor, cfg) for i, fid in enumerate(ids)}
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
                    stats, errors = g._edge_statistics(edge, candidate_geometry)
                    record['candidate'] = stats
                    candidate_errors.extend(errors.tolist())
                optimization['candidate_pixel_residuals'] = g._stats(candidate_errors, expected_count)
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
            print(f'Global similarity component {component_id} finished: {component["status"]}', flush=True)
    result['nodes'].sort(key=lambda node: node['frame_id'])
    return result
