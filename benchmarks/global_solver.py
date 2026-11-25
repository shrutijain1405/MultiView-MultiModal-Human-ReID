import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from thermal_mosaic.global_geometry import solve_global_alignment


def project(matrix, points):
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    return homogeneous[:, :2] / homogeneous[:, 2, None]


def normalization(width, height):
    diagonal = math.hypot(width, height)
    return np.array([[1 / diagonal, 0, -(width - 1) / (2 * diagonal)],
                     [0, 1 / diagonal, -(height - 1) / (2 * diagonal)], [0, 0, 1.]])


def fixture(name, seed, count, projective, disconnected):
    rng = np.random.default_rng(seed)
    nodes, truth, edges = [], {}, []
    group_count = 2 if disconnected else 1
    for group in range(group_count):
        ids = [group * 1000 + 11 + 7 * i for i in range(count)]
        matrices = {}
        for i, fid in enumerate(ids):
            width, height = ((640, 480), (512, 640), (960, 720))[i % 3]
            angle = 2 * math.pi * i / count
            rotation = .025 * math.sin(angle) if projective else 0.
            scale = 1 + (.02 * math.cos(angle) if projective else 0.)
            matrices[fid] = np.array([
                [scale * math.cos(rotation), -scale * math.sin(rotation), .12 * math.cos(angle)],
                [scale * math.sin(rotation), scale * math.cos(rotation), .12 * math.sin(angle)],
                [.015 * math.sin(angle) if projective else 0., .01 * math.cos(angle) if projective else 0., 1.],
            ])
            nodes.append({'frame_id': fid, 'width': width, 'height': height})
        group_nodes = {n['frame_id']: n for n in nodes if n['frame_id'] in ids}
        anchor = group_nodes[ids[0]]
        anchor_inverse = np.linalg.inv(normalization(anchor['width'], anchor['height']))
        base_inverse = np.linalg.inv(matrices[ids[0]])
        for fid in ids:
            node = group_nodes[fid]
            truth[fid] = anchor_inverse @ base_inverse @ matrices[fid] @ normalization(node['width'], node['height'])
        pairs = {(min(ids[i], ids[(i + jump) % count]), max(ids[i], ids[(i + jump) % count]))
                 for i in range(count) for jump in (1, 3)}
        for a, b in sorted(pairs):
            na, nb = group_nodes[a], group_nodes[b]
            relation = np.linalg.inv(truth[b]) @ truth[a]
            pa = rng.uniform([10, 10], [na['width'] - 11, na['height'] - 11], (128, 2))
            pb = project(relation, pa)
            inside = np.all(pb >= 10, axis=1) & (pb[:, 0] < nb['width'] - 11) & (pb[:, 1] < nb['height'] - 11)
            pa, pb = pa[inside], pb[inside]
            pa += rng.normal(0, .25, pa.shape)
            pb += rng.normal(0, .25, pb.shape)
            fitted, _ = cv2.findHomography(pa, pb, method=0)
            if fitted is None or len(pa) < 8:
                raise ValueError('Synthetic fixture has insufficient overlap.')
            edges.append({'edge_id': f'{a}_{b}', 'a': a, 'b': b, 'kind': 'synthetic',
                          'points_a': pa.tolist(), 'points_b': pb.tolist(),
                          'homography_a_to_b': fitted.tolist()})
    return {'name': name, 'seed': seed, 'nodes': nodes, 'edges': edges, 'truth': truth}


def evaluate(case, mode):
    settings = {'jacobian': mode, 'max_nfev': 100, 'max_points_per_edge': 32}
    start = time.monotonic()
    result = solve_global_alignment(deepcopy(case['nodes']), deepcopy(case['edges']), settings)
    elapsed = time.monotonic() - start
    by_id = {n['frame_id']: n for n in case['nodes']}
    errors = []
    for node in result['nodes']:
        matrix = node['frame_to_component']
        if matrix is None:
            continue
        original = by_id[node['frame_id']]
        points = np.array([[x * (original['width'] - 1), y * (original['height'] - 1)]
                           for x in (.1, .3, .5, .7, .9) for y in (.1, .3, .5, .7, .9)])
        errors.extend(np.linalg.norm(project(np.array(matrix), points) - project(case['truth'][node['frame_id']], points), axis=1).tolist())
    return {'jacobian': mode, 'elapsed_seconds': elapsed, 'settings': result['settings'],
            'components': [{'status': c['status'], **c['optimization']} for c in result['components']],
            'residual_evaluations': sum(c['optimization']['residual_evaluations'] for c in result['components']),
            'held_out_grid_median_error_px': float(np.median(errors)) if errors else None,
            'held_out_grid_p90_error_px': float(np.percentile(errors, 90)) if errors else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = [fixture('translation_loop', 17, 8, False, False),
             fixture('projective_loop', 29, 12, True, False),
             fixture('disconnected_projective_loops', 43, 6, True, True)]
    report = {'scope': 'Fixed synthetic graphs; no user-video frames, measurements, or tuned settings. Held-out grid points were never fitted.',
              'cases': []}
    for case in cases:
        row = {'name': case['name'], 'seed': case['seed'], 'nodes': len(case['nodes']),
               'edges': len(case['edges']), 'results': []}
        for mode in ('2-point', 'analytic'):
            row['results'].append(evaluate(case, mode))
        report['cases'].append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'report': str(args.output), 'cases': len(cases)}))


if __name__ == '__main__':
    main()
