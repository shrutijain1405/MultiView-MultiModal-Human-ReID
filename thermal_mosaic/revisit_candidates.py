"""Bounded appearance proposals and independent local-cycle corroboration.

Appearance scores propose pairs only. A new geometrical link additionally needs
a passing independently matched neighbor pair and a consistent four-edge cycle.
No accumulated trajectory or global layout is used here.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math

import cv2
import numpy as np


DEFAULT_CONFIG = {
    'seed': 0,
    'vocabulary_size': 128,
    'max_training_descriptors': 50000,
    'training_descriptors_per_frame': 64,
    'retrieval_descriptors_per_frame': 4096,
    'assignment_batch_size': 512,
    'max_histogram_bytes': 64 * 1024**2,
    'retrieval_top_k': 3,
    'min_temporal_separation_seconds': 10.,
    'max_candidates': 1500,
    'bridge_endpoint_count': 3,
    'redundancy_stride': 10,
    'max_cycle_combinations': 4,
    'min_cycle_points': 12,
    'cycle_median_fraction': .01,
    'cycle_p90_fraction': .03,
}


def _config(config):
    result = dict(DEFAULT_CONFIG)
    if config is not None:
        result.update({key: value for key, value in config.items() if key in result})
    for key in ('vocabulary_size', 'max_training_descriptors', 'training_descriptors_per_frame',
                'retrieval_descriptors_per_frame', 'assignment_batch_size', 'max_histogram_bytes',
                'retrieval_top_k', 'max_candidates', 'bridge_endpoint_count', 'redundancy_stride',
                'max_cycle_combinations', 'min_cycle_points'):
        value = result[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f'{key} must be a positive integer')
    for key, limit in (('vocabulary_size', 128), ('max_training_descriptors', 50000),
                       ('training_descriptors_per_frame', 64), ('retrieval_top_k', 3),
                       ('max_candidates', 1500), ('bridge_endpoint_count', 3), ('max_cycle_combinations', 4)):
        if result[key] > limit:
            raise ValueError(f'{key} must not exceed {limit}')
    if result['min_cycle_points'] < 12:
        raise ValueError('min_cycle_points must be at least 12')
    if not isinstance(result['seed'], int) or isinstance(result['seed'], bool):
        raise ValueError('seed must be an integer')
    for key in ('min_temporal_separation_seconds', 'cycle_median_fraction', 'cycle_p90_fraction'):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be finite and positive')
    if result['cycle_p90_fraction'] < result['cycle_median_fraction']:
        raise ValueError('cycle_p90_fraction must be at least cycle_median_fraction')
    return result


def _nodes(nodes):
    result = list(nodes)
    previous = None
    seen = set()
    for node in result:
        fid = node.get('frame_id')
        if not isinstance(fid, int) or isinstance(fid, bool) or fid <= 0 or fid in seen:
            raise ValueError('Node frame IDs must be unique positive integers')
        for key in ('width', 'height', 'segment_id'):
            if not isinstance(node.get(key), int) or isinstance(node[key], bool) or node[key] <= 0:
                raise ValueError(f'Node {fid} requires a positive integer {key}')
        timestamp = node.get('relative_seconds')
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
            raise ValueError(f'Node {fid} requires finite relative_seconds')
        if previous is not None and (fid <= previous['frame_id'] or timestamp <= previous['relative_seconds']):
            raise ValueError('Nodes must be ordered by increasing frame ID and timestamp')
        seen.add(fid)
        previous = node
    return result


def _descriptors(loader, fid):
    value = loader(fid)
    if value is None:
        return None
    array = np.asarray(value)
    if array.ndim != 2 or array.shape[1] != 128 or array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError(f'Frame {fid} descriptors must be a finite float32 N x 128 array')
    return array if len(array) else None


def _even_rows(array, count):
    count = min(count, len(array))
    if count == len(array):
        return array
    return array[np.linspace(0, len(array) - 1, count, dtype=np.int64)]


def _word_counts(descriptors, centers, batch_size):
    counts = np.zeros(len(centers), dtype=np.float32)
    center_norms = np.sum(centers * centers, axis=1)
    for start in range(0, len(descriptors), batch_size):
        rows = descriptors[start:start + batch_size]
        distances = np.sum(rows * rows, axis=1)[:, None] + center_norms[None, :] - 2 * (rows @ centers.T)
        if not np.isfinite(distances).all():
            raise ValueError('Descriptor magnitudes overflowed finite vocabulary distances')
        counts += np.bincount(np.argmin(distances, axis=1), minlength=len(centers)).astype(np.float32)
    return counts


def propose_candidates(nodes, descriptor_loader, temporal_edges, config=None):
    """Return deterministic bounded bridge, redundancy, and SIFT-BoW proposals.

    The descriptor loader is called at most twice per frame; descriptors are not
    retained for the full video. Training rows and per-frame assignment rows are
    evenly sampled, and cosine retrieval keeps only one score vector in memory.
    Candidate scores are appearance similarity, never geometric acceptance.
    """
    cfg = _config(config)
    nodes = _nodes(nodes)
    ids = [node['frame_id'] for node in nodes]
    by_id = {node['frame_id']: node for node in nodes}
    id_to_row = {fid: row for row, fid in enumerate(ids)}
    existing = {tuple(sorted((edge['a'], edge['b']))) for edge in temporal_edges}
    groups = defaultdict(list)
    for node in nodes:
        groups[node['segment_id']].append(node)
    segments = sorted(groups.values(), key=lambda group: group[0]['relative_seconds'])
    metadata = {'method': 'deterministic SIFT bag-of-words with normalized TF-IDF cosine',
                'config': cfg, 'node_count': len(nodes), 'training_descriptors': 0,
                'training_frames': 0, 'vocabulary_size': 0, 'frames_with_descriptors': 0,
                'descriptor_loader_calls': 0, 'histogram_bytes': 0,
                'scores_are_proposals_only': True, 'candidate_budget': cfg['max_candidates']}
    if not nodes:
        metadata.update(candidate_count=0, candidates_by_kind={}, reason='no_keyframe_nodes')
        return {'candidates': [], 'retrieval': metadata}
    maximum_histogram_bytes = len(nodes) * cfg['vocabulary_size'] * np.dtype(np.float32).itemsize
    if maximum_histogram_bytes > cfg['max_histogram_bytes']:
        raise ValueError('Keyframe histograms exceed max_histogram_bytes; set an explicit larger memory budget')
    budget = min(cfg['max_training_descriptors'], len(nodes) * cfg['training_descriptors_per_frame'])
    base_quota, remainder = divmod(budget, len(nodes))
    extra = set(np.linspace(0, len(nodes) - 1, remainder, dtype=np.int64).tolist()) if remainder else set()
    training = np.empty((budget, 128), dtype=np.float32)
    used = 0
    for row, fid in enumerate(ids):
        descriptors = _descriptors(descriptor_loader, fid)
        metadata['descriptor_loader_calls'] += 1
        quota = base_quota + (row in extra)
        if descriptors is not None and quota:
            picked = _even_rows(descriptors, min(quota, cfg['training_descriptors_per_frame']))
            training[used:used + len(picked)] = picked
            used += len(picked)
            metadata['training_frames'] += 1
    metadata['training_descriptors'] = used
    if used:
        training = training[:used]
        words = min(cfg['vocabulary_size'], used)
        if words == 1:
            centers = np.mean(training, axis=0, keepdims=True, dtype=np.float32)
        else:
            previous_threads = cv2.getNumThreads()
            try:
                cv2.setNumThreads(1)
                cv2.setRNGSeed(cfg['seed'] & 0x7fffffff)
                _, _, centers = cv2.kmeans(
                    training, words, None, (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 30, 1e-4),
                    1, cv2.KMEANS_PP_CENTERS)
            finally:
                cv2.setNumThreads(previous_threads)
        if not np.isfinite(centers).all():
            raise ValueError('Vocabulary training produced nonfinite centers')
        del training
        histograms = np.zeros((len(nodes), len(centers)), dtype=np.float32)
        for row, fid in enumerate(ids):
            descriptors = _descriptors(descriptor_loader, fid)
            metadata['descriptor_loader_calls'] += 1
            if descriptors is None:
                continue
            descriptors = _even_rows(descriptors, cfg['retrieval_descriptors_per_frame'])
            histograms[row] = _word_counts(descriptors, centers, cfg['assignment_batch_size'])
            metadata['frames_with_descriptors'] += 1
        frequency = np.sum(histograms > 0, axis=0)
        idf = np.log((metadata['frames_with_descriptors'] + 1.) / (frequency + 1.)) + 1.
        totals = np.sum(histograms, axis=1, keepdims=True)
        np.divide(histograms, totals, out=histograms, where=totals > 0)
        histograms *= idf.astype(np.float32)
        lengths = np.linalg.norm(histograms, axis=1, keepdims=True)
        np.divide(histograms, lengths, out=histograms, where=lengths > 0)
        metadata.update(vocabulary_size=len(centers), histogram_bytes=histograms.nbytes,
                        vocabulary_sha256=hashlib.sha256(centers.tobytes()).hexdigest(),
                        inverse_document_frequency=idf.tolist())
    else:
        histograms = np.zeros((len(nodes), 0), dtype=np.float32)
        metadata['reason'] = 'no_training_descriptors; only structural proposals are available'

    def similarity(a, b):
        if not histograms.shape[1]:
            return 0.
        return float(np.clip(histograms[id_to_row[a]] @ histograms[id_to_row[b]], 0., 1.))

    proposals = {}
    structural = []
    for before, after in zip(segments, segments[1:]):
        boundary = [(a, b) for a in before[-cfg['bridge_endpoint_count']:] for b in after[:cfg['bridge_endpoint_count']]]
        boundary.sort(key=lambda pair: (abs(pair[1]['relative_seconds'] - pair[0]['relative_seconds']),
                                       pair[0]['frame_id'], pair[1]['frame_id']))
        for first, second in boundary:
            a, b = sorted((first['frame_id'], second['frame_id']))
            structural.append({'a': a, 'b': b, 'kind': 'bridge', 'score': similarity(a, b),
                               'reason': 'endpoint windows across consecutive temporal segments'})
    for group in segments:
        for position in range(0, len(group) - 2, cfg['redundancy_stride']):
            a, b = group[position]['frame_id'], group[position + 2]['frame_id']
            structural.append({'a': a, 'b': b, 'kind': 'redundant', 'score': similarity(a, b),
                               'reason': 'within-segment skip-one temporal redundancy'})
    for proposal in structural:
        pair = (proposal['a'], proposal['b'])
        if pair not in existing:
            proposals.setdefault(pair, proposal)
    structural_count = len(proposals)
    retrieval_pairs = {}
    times = np.asarray([node['relative_seconds'] for node in nodes], dtype=np.float64)
    ids_array = np.asarray(ids, dtype=np.int64)
    nonlocal_hits = 0
    if histograms.shape[1]:
        for row, fid in enumerate(ids):
            if not np.any(histograms[row]):
                continue
            scores = histograms @ histograms[row]
            eligible = np.flatnonzero((np.abs(times - times[row]) >= cfg['min_temporal_separation_seconds']) & (scores > 0))
            if not len(eligible):
                continue
            ranking = eligible[np.lexsort((ids_array[eligible], -scores[eligible]))]
            taken = 0
            for other_row in ranking:
                pair = tuple(sorted((fid, ids[int(other_row)])))
                if pair in existing:
                    continue
                score = float(np.clip(scores[other_row], 0., 1.))
                proposal = {'a': pair[0], 'b': pair[1], 'kind': 'revisit', 'score': score,
                            'reason': 'top nonlocal SIFT TF-IDF cosine similarity'}
                if pair not in retrieval_pairs or score > retrieval_pairs[pair]['score']:
                    retrieval_pairs[pair] = proposal
                nonlocal_hits += 1
                taken += 1
                if taken == cfg['retrieval_top_k']:
                    break
    ranked = sorted(retrieval_pairs.values(), key=lambda p: (-p['score'], p['a'], p['b']))
    for proposal in ranked:
        proposals.setdefault((proposal['a'], proposal['b']), proposal)
    all_candidates = list(proposals.values())
    candidates = all_candidates[:cfg['max_candidates']]
    metadata.update(structural_proposals=structural_count, nonlocal_top_k_hits=nonlocal_hits,
                    unique_nonlocal_proposals=len(retrieval_pairs),
                    unique_proposals_before_budget=len(all_candidates),
                    budget_excluded=max(0, len(all_candidates) - len(candidates)),
                    candidate_count=len(candidates),
                    candidates_by_kind={kind: sum(p['kind'] == kind for p in candidates)
                                        for kind in ('bridge', 'redundant', 'revisit')})
    return {'candidates': candidates, 'retrieval': metadata}


def _matrix(value):
    try:
        matrix = np.asarray(value, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            return None
        inverse = np.linalg.inv(matrix)
        if not np.isfinite(inverse).all():
            return None
        return matrix / matrix[2, 2] if abs(matrix[2, 2]) > 1e-12 else matrix
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return None


def _project(matrix, points):
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    valid = np.isfinite(homogeneous).all(axis=1) & (np.abs(homogeneous[:, 2]) > 1e-12)
    mapped = np.full((len(points), 2), np.nan, dtype=np.float64)
    np.divide(homogeneous[:, :2], homogeneous[:, 2, None], out=mapped, where=valid[:, None])
    return mapped, valid & np.isfinite(mapped).all(axis=1)


def _visible(points, node):
    return np.isfinite(points).all(axis=1) & (points[:, 0] >= 0) & (points[:, 0] < node['width']) & (points[:, 1] >= 0) & (points[:, 1] < node['height'])


def corroborate_candidate(a, b, H, points_a, nodes_by_id, temporal_edges, verify_pair, config=None):
    """Require an independently verified, consistent temporal-neighbor cycle.

    With source→destination homographies, compare H(A′→B′) H(A→A′)
    against H(B→B′) H(A→B), using actual candidate inlier points in A.
    Only direct same-segment previous/next neighbor edges are consulted. Neither
    a temporal chain nor a current global layout participates in this check.
    """
    cfg = _config(config)
    result = {'accepted': False, 'checks': [], 'support_edges': []}

    def refuse(reason, **details):
        result['checks'].append({'accepted': False, 'reason': reason, **details})
        return result

    if a == b or a not in nodes_by_id or b not in nodes_by_id:
        return refuse('invalid_candidate_endpoints')
    ordered_nodes = _nodes(sorted(nodes_by_id.values(), key=lambda node: (node['relative_seconds'], node['frame_id'])))
    matrix = _matrix(H)
    if matrix is None:
        return refuse('invalid_candidate_homography')
    try:
        points = np.asarray(points_a, dtype=np.float64)
    except (TypeError, ValueError):
        return refuse('invalid_candidate_inlier_points')
    if points.ndim != 2 or points.shape[1] != 2:
        return refuse('invalid_candidate_inlier_points')
    points = points[_visible(points, nodes_by_id[a])]
    if len(points) < cfg['min_cycle_points']:
        return refuse('insufficient_candidate_inlier_points', candidate_points=len(points),
                      required_points=cfg['min_cycle_points'])
    directed = {}
    for edge in temporal_edges:
        if edge.get('diagnostic_pass') is False:
            continue
        first, second = edge.get('a'), edge.get('b')
        if first not in nodes_by_id or second not in nodes_by_id or first == second:
            continue
        if nodes_by_id[first]['segment_id'] != nodes_by_id[second]['segment_id']:
            continue
        edge_matrix = _matrix(edge.get('homography_a_to_b'))
        if edge_matrix is None:
            continue
        directed[first, second] = edge_matrix
        directed[second, first] = np.linalg.inv(edge_matrix)
    groups = defaultdict(list)
    for node in ordered_nodes:
        groups[node['segment_id']].append(node['frame_id'])

    def neighbors(fid):
        group = groups[nodes_by_id[fid]['segment_id']]
        position = group.index(fid)
        return [group[p] for p in (position - 1, position + 1)
                if 0 <= p < len(group) and (fid, group[p]) in directed]

    near_a, near_b = neighbors(a), neighbors(b)
    if not near_a or not near_b:
        return refuse('insufficient_temporal_neighbor_support', neighbors_a=near_a, neighbors_b=near_b)
    # Both support endpoints must be new: triangles that reuse either candidate
    # endpoint, and the candidate reversed, are not independent corroboration.
    combinations = [(ap, bp) for ap in near_a for bp in near_b
                    if ap != bp and ap not in (a, b) and bp not in (a, b)]
    combinations.sort(key=lambda pair: (
        abs(nodes_by_id[pair[0]]['relative_seconds'] - nodes_by_id[a]['relative_seconds'])
        + abs(nodes_by_id[pair[1]]['relative_seconds'] - nodes_by_id[b]['relative_seconds']),
        max(abs(nodes_by_id[pair[0]]['relative_seconds'] - nodes_by_id[a]['relative_seconds']),
            abs(nodes_by_id[pair[1]]['relative_seconds'] - nodes_by_id[b]['relative_seconds'])), pair))
    if not combinations:
        return refuse('insufficient_independent_neighbor_pairs', neighbors_a=near_a, neighbors_b=near_b)
    points_b, valid_b = _project(matrix, points)
    for ap, bp in combinations[:cfg['max_cycle_combinations']]:
        diagnostic = verify_pair(ap, bp)
        failure_reasons = diagnostic.get('failure_reasons', [])
        if isinstance(failure_reasons, str):
            failure_reasons = [failure_reasons]
        check = {'a_prime': ap, 'b_prime': bp, 'accepted': False,
                 'support_diagnostic_pass': diagnostic.get('diagnostic_pass') is True,
                 'support_method': diagnostic.get('method'), 'support_inliers': diagnostic.get('inliers'),
                 'support_failure_reasons': failure_reasons,
                 'required_points': cfg['min_cycle_points'],
                 'median_limit_fraction': cfg['cycle_median_fraction'],
                 'p90_limit_fraction': cfg['cycle_p90_fraction']}
        result['checks'].append(check)
        if diagnostic.get('diagnostic_pass') is not True:
            check['reason'] = 'independent_pair_did_not_pass'
            if any(reason in ('budget_exhausted', 'pair_check_budget_exhausted') for reason in failure_reasons):
                break
            continue
        support = _matrix(diagnostic.get('homography_a_to_b'))
        if support is None:
            check['reason'] = 'invalid_independent_homography'
            continue
        in_ap, valid_ap = _project(directed[a, ap], points)
        via_support, valid_support = _project(support, in_ap)
        via_candidate, valid_candidate = _project(directed[b, bp], points_b)
        valid = (valid_b & valid_ap & valid_support & valid_candidate
                 & _visible(points_b, nodes_by_id[b]) & _visible(in_ap, nodes_by_id[ap])
                 & _visible(via_support, nodes_by_id[bp]) & _visible(via_candidate, nodes_by_id[bp]))
        kept = int(np.sum(valid))
        check['visible_cycle_points'] = kept
        if kept < cfg['min_cycle_points']:
            check['reason'] = 'insufficient_visible_cycle_support'
            continue
        errors = np.linalg.norm(via_support[valid] - via_candidate[valid], axis=1)
        diagonal = math.hypot(nodes_by_id[bp]['width'], nodes_by_id[bp]['height'])
        median, p90 = float(np.median(errors)), float(np.percentile(errors, 90))
        check.update(median_cycle_error_px=median, p90_cycle_error_px=p90,
                     median_cycle_error_fraction=median / diagonal,
                     p90_cycle_error_fraction=p90 / diagonal,
                     destination_diagonal_px=diagonal,
                     finite_cycle_points=kept)
        accepted = median / diagonal <= cfg['cycle_median_fraction'] and p90 / diagonal <= cfg['cycle_p90_fraction']
        check.update(accepted=accepted, reason='consistent_independent_cycle' if accepted else 'independent_cycle_disagrees')
        if accepted:
            result['accepted'] = True
            result['support_edges'].append({'a': ap, 'b': bp, 'diagnostic': diagnostic})
            break
    return result
