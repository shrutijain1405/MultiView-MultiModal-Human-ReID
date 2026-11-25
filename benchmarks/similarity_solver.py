import argparse
import json
from pathlib import Path

import numpy as np

from global_solver import fixture, project
from thermal_mosaic.similarity_geometry import solve_global_similarity
from thermal_mosaic.similarity_validation import prepare_similarity_validation, evaluate_similarity_validation


def evaluate(case):
    cfg = {'max_nfev': 100, 'max_points_per_edge': 64, 'jacobian': 'analytic'}
    training, split = prepare_similarity_validation(case['nodes'], case['edges'], cfg)
    result = solve_global_similarity(case['nodes'], training, cfg)
    validation = evaluate_similarity_validation(case['nodes'], case['edges'], result, split)
    indexed = {n['frame_id']: n for n in case['nodes']}
    stats = {}
    for label, field in [('initial', 'initial_frame_to_component'), ('retained', 'frame_to_component')]:
        errors = []
        for node in result['nodes']:
            matrix = node[field]
            if matrix is None:
                continue
            original = indexed[node['frame_id']]
            points = np.array([[x*(original['width']-1), y*(original['height']-1)]
                for x in (.1, .3, .5, .7, .9) for y in (.1, .3, .5, .7, .9)])
            errors.extend(np.linalg.norm(project(np.asarray(matrix), points)-
                project(case['truth'][node['frame_id']], points), axis=1).tolist())
        stats[label] = {'count': len(errors), 'median_px': float(np.median(errors)) if errors else None,
                        'p90_px': float(np.percentile(errors, 90)) if errors else None}
    return {'name': case['name'], 'seed': case['seed'], 'nodes': len(case['nodes']),
            'edges': len(case['edges']), 'statuses': [c['status'] for c in result['components']],
            'withheld_match_evidence': [c['evidence'] for c in validation['components']],
            'independent_known_truth_grid': stats, 'settings': result['settings']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    cases = [fixture('translation_loop', 17, 8, False, False),
             fixture('projective_model_mismatch', 29, 12, True, False),
             fixture('disconnected_projective_model_mismatch', 43, 6, True, True)]
    report = {'scope': 'Fixed synthetic graphs with known truth, mixed image dimensions, and no user-video inputs. Projective cases deliberately violate the similarity model.',
              'cases': [evaluate(case) for case in cases]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
