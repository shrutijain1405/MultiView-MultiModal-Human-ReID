from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
import re

import numpy as np

from . import global_geometry
from .similarity_validation import prepare_similarity_validation


LOOP_AUDIT_POLICY = {
    'name': 'complete_dependency_family_holdout_v1',
    'fold_count': 5,
    'heldout_fold': 0,
    'family_identity': 'Sorted edge IDs and endpoint pairs; shared candidate/support edges are dependency-unioned.',
    'fold_assignment': 'Integer SHA256 of canonical family identity modulo five; only fold zero is withheld.',
    'empty_holdout': 'Do not choose another fold; report that the frozen policy supplied no held-out families.',
    'training': 'One fixed point split and training-only pair fits are shared by all three similarity cases.',
    'family_withholding': 'Remove every member of each held-out family, including candidate/support aliases.',
    'unknown_dependencies': 'Refuse incomplete candidate/support provenance instead of assuming independence.',
    'comparison': 'Temporal-only versus full graph uses the same assessable withheld temporal observations.',
    'family_evaluation': 'Evaluate all original observations of held-out families; disconnected endpoints are unassessable.',
    'no_parameter_retry': True,
}

CASE_NAMES = ('temporal_only', 'full_graph', 'family_holdout')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _pair(a, b):
    if any(type(value) is not int for value in (a, b)):
        raise ValueError('Loop-audit endpoint IDs must be integers.')
    return tuple(sorted((a, b)))


def _components(nodes, edges):
    adjacent = {node['frame_id']: set() for node in nodes}
    for edge in edges:
        adjacent[edge['a']].add(edge['b'])
        adjacent[edge['b']].add(edge['a'])
    remaining, result = set(adjacent), []
    while remaining:
        pending, members = [min(remaining)], set()
        while pending:
            fid = pending.pop()
            if fid not in members:
                members.add(fid)
                pending.extend(adjacent[fid] - members)
        remaining -= members
        result.append({'component_id': len(result) + 1, 'node_ids': sorted(members),
                       'node_count': len(members),
                       'edge_ids': sorted(edge['edge_id'] for edge in edges if edge['a'] in members)})
    return result


def _families(edges, attempts):
    by_pair, non_temporal = {}, {}
    for edge in edges:
        pair = _pair(edge['a'], edge['b'])
        if pair in by_pair:
            raise ValueError('Parallel edge aliases require explicit consolidation before loop-family auditing.')
        if edge.get('kind', 'temporal') not in ('temporal', 'revisit', 'bridge', 'redundant'):
            raise ValueError('Unknown loop-audit edge kind.')
        by_pair[pair] = edge
        if edge.get('kind', 'temporal') != 'temporal':
            non_temporal[edge['edge_id']] = edge
    parents = {eid: eid for eid in non_temporal}

    def find(eid):
        while parents[eid] != eid:
            parents[eid] = parents[parents[eid]]
            eid = parents[eid]
        return eid

    def link(first, second):
        aa, bb = find(first), find(second)
        parents[max(aa, bb)] = min(aa, bb)

    def resolve(pair):
        edge = by_pair.get(pair)
        if edge is None or edge['edge_id'] not in non_temporal:
            raise ValueError(f'Candidate/support dependency lacks a non-temporal measured edge: {pair}')
        return edge['edge_id']

    candidates, supports, dependencies = set(), set(), set()
    for attempt in attempts:
        if attempt.get('accepted') is not True or attempt.get('kind') == 'temporal':
            continue
        candidate = _pair(attempt['a'], attempt['b'])
        eid = resolve(candidate)
        accepted_checks = [row for row in attempt.get('cycle_checks', []) if row.get('accepted') is True]
        if not accepted_checks:
            raise ValueError(f'Accepted candidate has incomplete support provenance: {candidate}')
        candidates.add(candidate)
        for row in accepted_checks:
            support = _pair(row['a_prime'], row['b_prime'])
            if support == candidate:
                raise ValueError('A candidate cannot independently corroborate itself.')
            support_id = resolve(support)
            supports.add(support)
            dependencies.add((eid, support_id))
            link(eid, support_id)
    for eid, edge in non_temporal.items():
        marker = edge.get('corroboration')
        if marker is None or marker == 'neighbor_cycle':
            continue
        match = re.fullmatch(r'support_for_(\d+)_(\d+)', str(marker))
        if not match:
            raise ValueError(f'Unrecognized loop dependency provenance: {eid}')
        candidate = _pair(int(match.group(1)), int(match.group(2)))
        candidate_id = resolve(candidate)
        support = _pair(edge['a'], edge['b'])
        if candidate not in candidates or (candidate_id, eid) not in dependencies:
            raise ValueError(f'Stored support alias lacks matching accepted-cycle evidence: {eid}')
        supports.add(support)
        link(candidate_id, eid)
    if {by_pair[pair]['edge_id'] for pair in candidates | supports} != set(non_temporal):
        raise ValueError('Non-temporal graph contains edges with unresolved candidate/support provenance.')
    groups = defaultdict(list)
    for eid in sorted(non_temporal):
        groups[find(eid)].append(eid)
    families = []
    for edge_ids in groups.values():
        pairs = {_pair(non_temporal[eid]['a'], non_temporal[eid]['b']) for eid in edge_ids}
        identity = {'edge_ids': sorted(edge_ids), 'endpoint_pairs': [list(pair) for pair in sorted(pairs)]}
        fingerprint = _digest(identity)
        fold = int(fingerprint, 16) % LOOP_AUDIT_POLICY['fold_count']
        families.append({'family_id': 'family_' + fingerprint, 'fold': fold,
                         'heldout': fold == LOOP_AUDIT_POLICY['heldout_fold'],
                         'edge_ids': identity['edge_ids'],
                         'candidate_pairs': [list(pair) for pair in sorted(candidates & pairs)],
                         'support_pairs': [list(pair) for pair in sorted(supports & pairs)],
                         'node_ids': sorted({fid for pair in pairs for fid in pair}),
                         'edge_kinds': dict(Counter(non_temporal[eid].get('kind', 'temporal') for eid in edge_ids))})
    families.sort(key=lambda row: row['family_id'])
    accounting = {'accepted_candidate_pairs': len(candidates), 'unique_support_pairs': len(supports),
                  'shared_candidate_support_pairs': len(candidates & supports),
                  'additional_support_only_pairs': len(supports - candidates),
                  'non_temporal_edges': len(non_temporal),
                  'candidate_support_union_matches_graph': len(candidates | supports) == len(non_temporal)}
    return families, accounting


def prepare_loop_audit(nodes, edges, attempts, config=None):
    cfg = global_geometry._settings(config)
    source = {'nodes': _digest(nodes), 'measured_edges': _digest(edges), 'attempts': _digest(attempts)}
    training, point_split = prepare_similarity_validation(nodes, edges, cfg)
    families, accounting = _families(edges, attempts)
    heldout = {eid for family in families if family['heldout'] for eid in family['edge_ids']}
    graphs = {'temporal_only': [edge for edge in training if edge.get('kind', 'temporal') == 'temporal'],
              'full_graph': list(training),
              'family_holdout': [edge for edge in training if edge['edge_id'] not in heldout]}
    temporal = [edge for edge in edges if edge.get('kind', 'temporal') == 'temporal']
    temporal_components = _components(nodes, temporal)
    graph_audit = {'nodes': len(nodes), 'original_edges': len(edges),
                   'edge_kinds': dict(Counter(edge.get('kind', 'temporal') for edge in edges)),
                   'temporal_components': temporal_components,
                   'temporal_component_count': len(temporal_components),
                   'candidate_support_accounting': accounting, 'family_count': len(families),
                   'heldout_family_count': sum(family['heldout'] for family in families),
                   'heldout_edge_count': len(heldout)}
    manifest = {'schema_version': 1, 'policy': dict(LOOP_AUDIT_POLICY), 'solver_settings': cfg,
                'source_payload_sha256': source, 'point_split': point_split, 'families': families,
                'graph_audit': graph_audit,
                'case_training_edge_ids': {name: [edge['edge_id'] for edge in graph] for name, graph in graphs.items()},
                'case_training_payload_sha256': {name: _digest(graph) for name, graph in graphs.items()}}
    manifest['fingerprint_sha256'] = _digest(manifest)
    if source != {'nodes': _digest(nodes), 'measured_edges': _digest(edges), 'attempts': _digest(attempts)}:
        raise ValueError('Loop-audit preparation modified the source observations.')
    return graphs, manifest


def _stats(errors):
    values = np.asarray(errors, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite loop-audit residuals.')
    result = {'available': bool(len(values)), 'count': len(values), 'median_px': None,
              'mean_px': None, 'p90_px': None, 'rmse_px': None, 'max_px': None}
    if len(values):
        result.update(median_px=float(np.median(values)), mean_px=float(np.mean(values)),
                      p90_px=float(np.percentile(values, 90)),
                      rmse_px=float(np.linalg.norm(values) / math.sqrt(len(values))), max_px=float(np.max(values)))
    return result


def _difference(before, after):
    return {key: after[key] - before[key] if before['available'] and after['available'] else None
            for key in ('median_px', 'mean_px', 'p90_px', 'rmse_px', 'max_px')}


def _solution_nodes(solution, nodes, allowed, measured, cfg):
    if solution.get('model') != 'similarity' or solution.get('settings') != cfg:
        raise ValueError('Every loop-audit case must use the same frozen similarity model and settings.')
    indexed = {node['frame_id']: node for node in solution['nodes']}
    if len(indexed) != len(solution['nodes']) or set(indexed) != {node['frame_id'] for node in nodes}:
        raise ValueError('Each loop-audit solution must contain every input node exactly once.')
    declared = {}
    for component in solution['components']:
        for fid in component['node_ids']:
            if fid in declared or fid not in indexed or indexed[fid]['component_id'] != component['component_id']:
                raise ValueError('Loop-audit solution component labels are inconsistent.')
            declared[fid] = component['component_id']
    if set(declared) != set(indexed):
        raise ValueError('Loop-audit solution components do not partition the input nodes.')
    seen = set()
    for edge in solution['edges']:
        eid = edge['edge_id']
        if eid in seen or eid not in allowed or (edge['a'], edge['b']) != (measured[eid]['a'], measured[eid]['b']):
            raise ValueError('A loop-audit solution contains an edge outside its frozen training graph.')
        if declared[edge['a']] != declared[edge['b']]:
            raise ValueError('A loop-audit accepted edge crosses component labels.')
        seen.add(eid)
    return indexed


def _evaluate_edge(edge, indices, solved):
    result = {'status': 'available', 'reason': None, 'statistics': _stats([])}
    a, b = solved.get(edge['a']), solved.get(edge['b'])
    if a is None or b is None:
        result.update(status='missing_frame', reason='One or both endpoint transforms are absent.')
        return result, []
    if a['component_id'] != b['component_id']:
        result.update(status='disconnected', reason='Endpoint gauges belong to different fitted components.')
        return result, []
    if not a.get('valid') or not b.get('valid'):
        result.update(status='invalid_geometry', reason='A retained endpoint transform is not marked valid.')
        return result, []
    try:
        ga, gb = np.asarray(a['frame_to_component'], float), np.asarray(b['frame_to_component'], float)
        if ga.shape != (3, 3) or gb.shape != (3, 3) or not np.isfinite(ga).all() or not np.isfinite(gb).all():
            raise ValueError('Invalid matrix')
        pa, pb = np.asarray(edge['points_a'], float)[indices], np.asarray(edge['points_b'], float)[indices]
        forward = np.column_stack((pa, np.ones(len(pa)))) @ np.linalg.solve(gb, ga).T
        backward = np.column_stack((pb, np.ones(len(pb)))) @ np.linalg.solve(ga, gb).T
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            projected_b = forward[:, :2] / forward[:, 2, None]
            projected_a = backward[:, :2] / backward[:, 2, None]
        errors = .5 * (np.linalg.norm(projected_b - pb, axis=1) + np.linalg.norm(projected_a - pa, axis=1))
        if not np.isfinite(errors).all():
            raise ValueError('Nonfinite projection')
    except (ValueError, TypeError, KeyError, np.linalg.LinAlgError):
        result.update(status='invalid_geometry', reason='Not every requested observation has a finite invertible retained projection.')
        return result, []
    result['statistics'] = _stats(errors)
    return result, errors.tolist()


def _comparison(edge_indices, measured, solved, before_name, after_name, difference_name):
    before_errors, after_errors, rows, common, unavailable = [], [], [], [], []
    requested_points = 0
    for eid, indices in edge_indices:
        edge = measured[eid]
        requested_points += len(indices)
        before, aa = _evaluate_edge(edge, indices, solved[before_name])
        after, bb = _evaluate_edge(edge, indices, solved[after_name])
        row = {'edge_id': eid, 'a': edge['a'], 'b': edge['b'], 'point_count': len(indices),
               before_name: before, after_name: after}
        rows.append(row)
        if before['status'] == after['status'] == 'available' and len(indices):
            common.append(eid)
            before_errors.extend(aa)
            after_errors.extend(bb)
        else:
            unavailable.append({'edge_id': eid, 'reasons': {
                name: result['reason'] or 'No observations selected for this comparison.'
                for name, result in ((before_name, before), (after_name, after))
                if result['status'] != 'available' or not len(indices)}})
    before_stats, after_stats = _stats(before_errors), _stats(after_errors)
    return {'requested_edge_ids': [eid for eid, _ in edge_indices], 'requested_edges': len(edge_indices),
            'common_edge_ids': common, 'common_edges': len(common), 'unassessable_edges': unavailable,
            'requested_points': requested_points, 'common_points': len(before_errors),
            'coverage_fraction': len(before_errors) / requested_points if requested_points else None,
            before_name: before_stats, after_name: after_stats,
            difference_name: _difference(before_stats, after_stats), 'edges': rows}


def evaluate_loop_audit(nodes, original_edges, solutions_by_case, manifest):
    if _digest({key: value for key, value in manifest.items() if key != 'fingerprint_sha256'}) != manifest['fingerprint_sha256']:
        raise ValueError('Frozen loop-audit manifest fingerprint is invalid.')
    if (_digest(nodes) != manifest['source_payload_sha256']['nodes']
            or _digest(original_edges) != manifest['source_payload_sha256']['measured_edges']):
        raise ValueError('Loop-audit observations differ from the frozen manifest.')
    if set(solutions_by_case) != set(CASE_NAMES):
        raise ValueError('Loop audit requires exactly temporal_only, full_graph, and family_holdout solutions.')
    measured = {edge['edge_id']: edge for edge in original_edges}
    solved, cases = {}, {}
    withheld_ids = [family['family_id'] for family in manifest['families'] if family['heldout']]
    for name in CASE_NAMES:
        solution = solutions_by_case[name]
        allowed = manifest['case_training_edge_ids'][name]
        solved[name] = _solution_nodes(solution, nodes, set(allowed), measured, manifest['solver_settings'])
        cases[name] = {'solution': solution, 'training_edge_ids': list(allowed),
                       'withheld_family_ids': withheld_ids if name == 'family_holdout' else [],
                       'counts': {'training_edges': len(allowed), 'components': len(solution['components']),
                                  'accepted_edges': len(solution['edges']),
                                  'numerically_accepted_components': sum(bool(c['optimization']['accepted']) for c in solution['components']),
                                  'valid_nodes': sum(bool(node.get('valid')) for node in solution['nodes'])}}
    point_splits = {row['edge_id']: row for row in manifest['point_split']['edges']}
    temporal_population = [(edge['edge_id'], point_splits[edge['edge_id']]['withheld_indices'])
                           for edge in original_edges if edge.get('kind', 'temporal') == 'temporal'
                           and point_splits[edge['edge_id']]['withheld_indices']]
    temporal_comparison = _comparison(temporal_population, measured, solved,
                                      'temporal_only', 'full_graph', 'delta_full_minus_temporal')
    temporal_comparison['population'] = 'The same withheld temporal observations assessable in both retained layouts.'
    heldout_families = []
    for family in manifest['families']:
        if not family['heldout']:
            continue
        population = [(eid, list(range(len(measured[eid]['points_a'])))) for eid in family['edge_ids']]
        comparison = _comparison(population, measured, solved, 'full_graph', 'family_holdout', 'delta_holdout_minus_full')
        heldout_families.append({'family_id': family['family_id'], 'edge_ids': list(family['edge_ids']), **comparison})
    return {'schema_version': 1, 'policy': dict(manifest['policy']),
            'manifest_fingerprint_sha256': manifest['fingerprint_sha256'],
            'graph_audit': manifest['graph_audit'], 'families': manifest['families'], 'cases': cases,
            'comparisons': {'temporal_only_vs_full_graph': temporal_comparison},
            'heldout_families': heldout_families,
            'limitations': [
                'Whole candidate/support families are withheld together, but shared keypoints, frames, and prior inlier selection remain statistical dependencies.',
                'These observations are not independent ground truth or geographic measurements.',
                'The comparison keeps the same fixed similarity model; it does not test 3D structure, camera calibration, perspective, or parallax.',
                'Disconnected endpoint pairs cannot be evaluated by comparing transforms in unrelated component gauges.',
                'Changes in residuals are descriptive; convergence and lower fitted error do not establish a correct physical loop.',
                'Existing masks, detections, and measured matches are unchanged; there is no new image processing.',
                'Only the fixed SHA256 fold is withheld. Empty or unassessable holdouts are reported without another split or parameter retry.',
            ]}
