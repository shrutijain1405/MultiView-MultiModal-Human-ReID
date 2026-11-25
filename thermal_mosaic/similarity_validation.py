from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from numbers import Integral

import numpy as np

from . import global_geometry as g


SPLIT_POLICY = {
    'name': 'spatial_grouped_withholding_v1',
    'grid_side': 4,
    'withhold_every': 5,
    'minimum_unique_pairs': 10,
    'seed': 0,
    'grouping': 'Identical coordinate pairs stay together; no pair is in both subsets.',
    'ordering': 'SHA256 order inside source-image grid cells, interleaved across cells; every fifth group withheld.',
    'initialization': 'Fit pair similarities and tree priorities using training coordinates only; saved homographies are never used.',
    'small_edges': 'Fewer than ten unique pairs are training-only and provide no withheld evidence.',
    'retry': 'No alternative split or parameter retry after fitting or inspection.',
}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _split(edge, node):
    groups = defaultdict(list)
    for index, (pa, pb) in enumerate(zip(edge['points_a'], edge['points_b'])):
        groups[tuple(float(x) for x in (*pa, *pb))].append(index)
    if len(groups) < SPLIT_POLICY['minimum_unique_pairs']:
        return list(range(len(edge['points_a']))), []
    cells = defaultdict(list)
    side = SPLIT_POLICY['grid_side']
    for key, indices in groups.items():
        cell = (min(side-1, int(side*key[0]/node['width'])),
                min(side-1, int(side*key[1]/node['height'])))
        cells[cell].append((_digest([SPLIT_POLICY['seed'], edge['edge_id'], key]), indices))
    ordered = [sorted(cells[cell]) for cell in sorted(cells)]
    sequence = [cell[level][1] for level in range(max(map(len, ordered)))
                for cell in ordered if level < len(cell)]
    withheld = {index for position, group in enumerate(sequence)
                if position % SPLIT_POLICY['withhold_every'] == SPLIT_POLICY['withhold_every']-1
                for index in group}
    training = [index for index in range(len(edge['points_a'])) if index not in withheld]
    return training, sorted(withheld)


def prepare_similarity_validation(nodes, edges, config=None):
    cfg = g._settings(config)
    indexed, _, _ = g._validate(nodes, [], cfg)
    training_edges, manifest, seen = [], [], set()
    for raw in edges:
        edge_id = str(raw.get('edge_id', ''))
        if not edge_id or edge_id in seen:
            raise ValueError('Measured edges require unique nonempty edge IDs.')
        seen.add(edge_id)
        a, b = raw.get('a'), raw.get('b')
        if any(not isinstance(v, Integral) or isinstance(v, bool) or v not in indexed for v in (a, b)):
            raise ValueError(f'Invalid endpoints for {edge_id}.')
        pa, pb = np.asarray(raw.get('points_a'), dtype=float), np.asarray(raw.get('points_b'), dtype=float)
        if pa.ndim != 2 or pa.shape[1:] != (2,) or pb.shape != pa.shape or not np.isfinite(pa).all() or not np.isfinite(pb).all():
            raise ValueError(f'Invalid finite coordinate arrays for {edge_id}.')
        for points, fid in ((pa, a), (pb, b)):
            node = indexed[fid]
            if np.any(points < 0) or np.any(points[:, 0] >= node['width']) or np.any(points[:, 1] >= node['height']):
                raise ValueError(f'Coordinates outside the native raster for {edge_id}.')
        train, withheld = _split(raw, indexed[a])
        row = {'edge_id': edge_id, 'a': int(a), 'b': int(b), 'kind': str(raw.get('kind', 'temporal')),
               'status': 'excluded', 'reason': None, 'training_indices': train,
               'withheld_indices': withheld, 'training_count': len(train), 'withheld_count': len(withheld)}
        manifest.append(row)
        if a == b or len(train) < 4:
            row['reason'] = 'self_edge_or_insufficient_training_coordinates'
            continue
        ta, tb = pa[train], pb[train]
        if min(g._hull_area(ta)/(indexed[a]['width']*indexed[a]['height']),
               g._hull_area(tb)/(indexed[b]['width']*indexed[b]['height'])) < cfg['min_hull_fraction']:
            row['reason'] = 'degenerate_training_geometry'
            continue
        na, _ = g._project(ta, indexed[a]['_C'])
        nb, _ = g._project(tb, indexed[b]['_C'])
        chosen = g._spatial_indices(na, cfg['max_points_per_edge'])
        matrix = g._fit_similarity(na[chosen], nb[chosen], cfg['f_scale'])
        if matrix is None or not g._geometry(matrix, indexed[a], indexed[b], cfg)['valid']:
            row['reason'] = 'unusable_training_similarity'
            continue
        native = indexed[b]['_Ci'] @ matrix @ indexed[a]['_C']
        training_edges.append({'edge_id': edge_id, 'a': int(a), 'b': int(b), 'kind': row['kind'],
                               'points_a': ta.tolist(), 'points_b': tb.tolist(),
                               'homography_a_to_b': native.tolist()})
        row['status'] = 'training'
    result = {'schema_version': 1, 'policy': dict(SPLIT_POLICY), 'edges': manifest,
              'source_points_sha256': _digest([{'edge_id': e['edge_id'], 'a': e['a'], 'b': e['b'],
                  'points_a': e['points_a'], 'points_b': e['points_b']} for e in edges])}
    return training_edges, result


def _transform(node, variant):
    key, valid = {'initial': ('initial_frame_to_component', 'initial_valid'),
                  'retained': ('frame_to_component', 'valid'),
                  'candidate': ('candidate_frame_to_component', 'candidate_valid')}[variant]
    if node is None or not node.get(valid):
        return None
    matrix = node.get(key)
    if matrix is None:
        return None
    matrix = np.asarray(matrix, dtype=float)
    return matrix if matrix.shape == (3, 3) and np.isfinite(matrix).all() else None


def _residuals(edge, indices, ga, gb, node_a, node_b):
    if not indices or ga is None or gb is None:
        return np.empty(0), np.empty(0)
    pa, pb = np.asarray(edge['points_a'])[indices], np.asarray(edge['points_b'])[indices]
    try:
        forward = np.linalg.solve(gb, ga)
        backward = np.linalg.solve(ga, gb)
    except np.linalg.LinAlgError:
        return np.empty(0), np.empty(0)
    qb, okb = g._project(pa, forward)
    qa, oka = g._project(pb, backward)
    good = oka & okb
    ea, eb = np.linalg.norm(qa[good]-pa[good], axis=1), np.linalg.norm(qb[good]-pb[good], axis=1)
    pixels = .5*(ea+eb)
    fractions = .5*(ea/math.hypot(node_a['width'], node_a['height'])+
                    eb/math.hypot(node_b['width'], node_b['height']))
    finite = np.isfinite(pixels) & np.isfinite(fractions)
    return pixels[finite], fractions[finite]


def _stats(pixels, fractions, expected):
    result = g._stats(pixels, expected)
    result.update(median_fraction=None, p90_fraction=None, mean_fraction=None)
    if len(fractions):
        result.update(median_fraction=float(np.median(fractions)),
                      p90_fraction=float(np.percentile(fractions, 90)),
                      mean_fraction=float(np.mean(fractions)))
    return result


def _evidence(rows, stats):
    eligible = [r for r in rows if r['withheld_count'] > 0]
    result = {'status': 'unavailable', 'reason': None, 'edge_count': len(eligible),
              'mean_delta_fraction': None, 'confidence_interval_95': None}
    if not eligible or any(not r['withheld'][v]['valid'] for r in eligible for v in ('initial', 'candidate')):
        result['reason'] = 'Both layouts must project every withheld observation; missing evidence is not treated as improvement.'
        return result
    deltas = np.array([r['withheld']['candidate']['mean_fraction']-r['withheld']['initial']['mean_fraction'] for r in eligible])
    result['mean_delta_fraction'] = float(np.mean(deltas))
    if len(deltas) < 5:
        result.update(status='inconclusive', reason='Fewer than five edges with withheld observations; report measurements without an improvement verdict.')
        return result
    rng = np.random.default_rng(0)
    means = np.array([np.mean(deltas[rng.integers(len(deltas), size=len(deltas))]) for _ in range(1000)])
    low, high = np.percentile(means, [2.5, 97.5]).tolist()
    result['confidence_interval_95'] = [low, high]
    if high < 0 and stats['candidate']['p90_fraction'] <= stats['initial']['p90_fraction']:
        result.update(status='improved', reason='Edge-resampled mean error change is below zero and pooled withheld p90 does not increase.')
    elif low > 0:
        result.update(status='regressed', reason='Edge-resampled mean error change is above zero.')
    else:
        result.update(status='inconclusive', reason='The fixed improvement checks do not establish a consistent gain.')
    return result


def evaluate_similarity_validation(nodes, original_edges, solution, split_manifest):
    indexed = {n['frame_id']: n for n in nodes}
    solved = {n['frame_id']: n for n in solution['nodes']}
    splits = {r['edge_id']: r for r in split_manifest['edges']}
    expected_digest = _digest([{'edge_id': e['edge_id'], 'a': e['a'], 'b': e['b'],
        'points_a': e['points_a'], 'points_b': e['points_b']} for e in original_edges])
    if expected_digest != split_manifest['source_points_sha256'] or len(splits) != len(original_edges):
        raise ValueError('Withheld split does not match the original saved measurements.')
    accepted = {e['edge_id'] for e in solution['edges']}
    variants, subsets = ('initial', 'retained', 'candidate'), ('training', 'withheld')
    rows, pooled = [], defaultdict(lambda: defaultdict(lambda: {v: [[], [], 0] for v in variants}))
    for edge in original_edges:
        split = splits[edge['edge_id']]
        train, withheld = split['training_indices'], split['withheld_indices']
        indices = train+withheld
        if len(set(indices)) != len(indices) or sorted(indices) != list(range(len(edge['points_a']))):
            raise ValueError('Training and withheld indices must partition all measured observations.')
        a, b = edge['a'], edge['b']
        sa, sb = solved.get(a), solved.get(b)
        cid = sa['component_id'] if sa and sb and sa['component_id'] == sb['component_id'] and edge['edge_id'] in accepted else None
        row = {'edge_id': edge['edge_id'], 'a': a, 'b': b, 'kind': edge.get('kind', 'temporal'),
               'component_id': cid, 'training_count': len(train), 'withheld_count': len(withheld),
               'training': {}, 'withheld': {}}
        for subset, selection in (('training', train), ('withheld', withheld)):
            for variant in variants:
                ga, gb = (_transform(sa, variant), _transform(sb, variant)) if cid is not None else (None, None)
                pixels, fractions = _residuals(edge, selection, ga, gb, indexed[a], indexed[b])
                row[subset][variant] = _stats(pixels, fractions, len(selection))
                if cid is not None:
                    target = pooled[cid][subset][variant]
                    target[0].extend(pixels.tolist())
                    target[1].extend(fractions.tolist())
                    target[2] += len(selection)
        rows.append(row)
    components = []
    for component in solution['components']:
        cid = component['component_id']
        row = {'component_id': cid, 'node_count': len(component['node_ids']),
               'numerical_accepted': bool(component['optimization']['accepted'])}
        for subset in subsets:
            row[subset] = {v: _stats(*pooled[cid][subset][v]) for v in variants}
        row['evidence'] = _evidence([e for e in rows if e['component_id'] == cid], row['withheld'])
        components.append(row)
    return {'schema_version': 1, 'policy': {'split': dict(SPLIT_POLICY),
            'comparison': 'Training-only similarity tree versus jointly optimized similarity candidate on the identical withheld coordinates.',
            'summary': 'Paired edge mean normalized symmetric transfer-error changes; 1000 bootstrap resamples, seed 0, percentile 95% interval; at least five edges, and no pooled p90 increase for improved verdict.',
            'approval': 'Numerical acceptance and withheld consistency verdict are separate; neither grants user approval.'},
            'components': components, 'edges': rows,
            'limitations': ['Withheld coordinates were already selected by upstream matching and RANSAC; this is not independent map accuracy.',
                'Physical features can recur across edges; the bootstrap interval is descriptive and does not establish statistical independence.',
                'Earlier baseline fits used all these coordinates and are not a fair held-out comparator.',
                'No physical scale, geographic position, every-frame registration, or newly observed background is established.',
                'Rejected or disconnected training edges retain explicit missing-validation records; no links are fabricated.']}
