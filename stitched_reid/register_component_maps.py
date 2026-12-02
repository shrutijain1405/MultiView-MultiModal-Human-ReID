import argparse
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from . import map_registration as raster


def load_components(view_paths):
    components, maps, displays = {}, {}, {}
    for view, run in sorted(view_paths.items()):
        plane = run / 'projection' / 'plane'
        models = json.loads((plane / 'summary.json').read_text())['models']
        display_path = run / 'display-mosaic'
        restored = display_path / 'summary.json'
        display_model = json.loads(restored.read_text())['model_id'] if restored.is_file() else None
        for model in models:
            model_id = int(model['model_id'])
            name = f'{view}{model_id:03d}'
            component = {
                'view': view, 'model_id': model_id, 'image': None, 'display_image': None,
                'width': None, 'height': None, 'visible_pixels': 0, 'status': 'unsupported_plane',
                'reason': model['plane']['reason'] or model['render'].get('reason'),
                'coordinate_group': None, 'path': [], 'to_island_map_pixels': None,
                'to_canvas_map_pixels': None,
            }
            components[name] = component
            if not model['plane']['valid'] or 'preview' not in model['render']:
                continue
            path = plane / model['directory'] / model['render']['preview']
            image = raster.read_image(path)
            shown = display_path / 'mosaic.png' if display_model == model_id else path
            display = raster.read_image(shown) if shown != path else image
            if display.shape != image.shape:
                raise ValueError(f'Display raster dimensions differ for {name}')
            maps[name], displays[name] = image, display
            component.update(
                image=str(path.resolve()), display_image=str(shown.resolve()),
                width=image.shape[1], height=image.shape[0],
                visible_pixels=int(np.count_nonzero(image[..., 3] >= 128)), status='unregistered',
            )
    return components, maps, displays


def match_pairs(maps, ordered_ids):
    accepted, records = [], []
    for first, second in combinations(ordered_ids, 2):
        attempts = []
        for a, b in ((first, second), (second, first)):
            try:
                matrix, fit, validation, evidence = raster.estimate(maps[a], maps[b])
            except ValueError as error:
                attempts.append({'a': a, 'b': b, 'reason': str(error)})
                continue
            record = {
                'a': a, 'b': b, 'status': 'accepted', 'fit': fit, 'validation': validation,
                'b_to_a_map_pixels': raster.map_pixels(matrix).tolist(), 'rejected_attempts': attempts,
            }
            accepted.append((record, matrix, evidence))
            break
        else:
            record = {'a': first, 'b': second, 'status': 'rejected', 'rejected_attempts': attempts}
        records.append(record)
        print(f"{first} / {second} {record['status']}", flush=True)
    return accepted, records


def edge_order(record):
    check = record['validation']
    return (-check['held_out_cell_count'], -check['holdout_inlier_count'],
            check['holdout_median_error_px'] / check['threshold_a_px'], record['a'], record['b'])


def registration_tree(anchor, pending, accepted, maps):
    routes, matrices, tree = {anchor: [anchor]}, {anchor: np.eye(3)}, set()
    while True:
        choices = []
        for record, matrix, _ in accepted:
            a, b = record['a'], record['b']
            if a in routes and b in pending - routes.keys():
                parent, child, step = a, b, matrix
            elif b in routes and a in pending - routes.keys():
                parent, child, step = b, a, np.linalg.inv(matrix)
            else:
                continue
            product = matrices[parent] @ step
            if raster.plausible(product, maps[anchor], maps[child]):
                choices.append((len(routes[parent]), edge_order(record), parent, child, product, (a, b)))
        if not choices:
            return routes, matrices, tree
        _, _, parent, child, matrix, edge = min(choices, key=lambda choice: choice[:4])
        routes[child] = routes[parent] + [child]
        matrices[child] = matrix
        tree.add(edge)


def cycle_checks(accepted, matrices, tree):
    checks = []
    for record, _, evidence in accepted:
        a, b = record['a'], record['b']
        if a not in matrices or b not in matrices or (a, b) in tree:
            continue
        _, _, _, test_a, test_b, trusted = evidence
        predicted = np.linalg.solve(matrices[a], matrices[b])
        error = raster.errors(predicted, test_a[trusted], test_b[trusted])
        validation = record['validation']
        threshold = 2 * validation['threshold_a_px']
        within = error <= threshold
        cells = {tuple(cell) for cell in raster.grid(test_a[trusted][within], validation['cell_size_a_px'])}
        finite_error = error[np.isfinite(error)]
        checks.append({
            'a': a, 'b': b,
            'status': 'consistent' if len(cells) >= 3 and within.sum() >= max(10, .5 * len(error))
            else 'disagrees',
            'trusted_matches': len(error), 'within_tolerance': int(within.sum()), 'support_cells': len(cells),
            'tolerance_a_px': threshold,
            'median_error_a_px': float(np.median(finite_error)) if len(finite_error) else None,
            'p90_error_a_px': float(np.percentile(finite_error, 90)) if len(finite_error) else None,
        })
    return checks


def render_island(maps, displays, routes, matrices, mosaic_path):
    outlines = np.vstack([raster.transform(raster.corners(maps[name]), matrix)
                          for name, matrix in matrices.items()])
    left, top = np.floor(outlines.min(axis=0) + .5).astype(int)
    right, bottom = np.ceil(outlines.max(axis=0) + .5).astype(int)
    translation = np.array([[1., 0., -left], [0., 1., -top], [0., 0., 1.]])
    size = (int(right - left), int(bottom - top))
    transforms = {name: translation @ matrix for name, matrix in matrices.items()}
    anchor = next(iter(routes))
    mosaic = raster.warp(displays[anchor], transforms[anchor], size)
    coverage = np.zeros(mosaic.shape[:2], dtype=bool)
    exposures = {anchor: (1., 0.)}
    for name, route in routes.items():
        image = raster.warp(maps[name], transforms[name], size)
        visible = image[..., 3] > 0
        if name != anchor:
            parent = route[-2]
            fixed = raster.warp(maps[parent], transforms[parent], size)
            gain, offset = raster.exposure(fixed, image, (fixed[..., 3] > 0) & visible)
            parent_gain, parent_offset = exposures[parent]
            gain, offset = parent_gain * gain, parent_gain * offset + parent_offset
            exposures[name] = gain, offset
            shown = (raster.warp(displays[name], transforms[name], size)
                     if displays[name] is not maps[name] else image)
            mosaic, _ = raster.compose(mosaic, shown, gain, offset)
        coverage |= visible
    raster.write_image(mosaic_path, mosaic)
    return transforms, size, int(coverage.sum())


def register(view_paths, output, reference):
    if output.exists():
        raise FileExistsError(output)
    components, maps, displays = load_components(view_paths)
    if not maps:
        raise ValueError('No component has a rendered plane.')
    ordered = sorted(maps, key=lambda name: (-components[name]['visible_pixels'], name))
    reference = reference or ordered[0]
    if reference not in maps:
        raise ValueError(f'Reference component has no rendered plane: {reference}')
    ordered.remove(reference)
    ordered.insert(0, reference)
    accepted, records = match_pairs(maps, ordered)
    result = {
        'status': 'partial', 'reference_component': reference, 'mosaic': 'mosaic.png',
        'coordinate_convention': 'Map pixels originate at the raster edge, with the first pixel center at (0.5, 0.5). Reference scale is preserved.',
        'selection': 'Use the shortest validated route to the reference. For equal route lengths prefer more spatial holdout cells, then more held-out inliers, then lower normalized held-out error.',
        'cycle_validation': 'Compare each unused accepted edge against the route-based transforms on that edge’s held-out inliers. Allow two pairwise residual tolerances for the composed route.',
        'components': components, 'edges': records, 'islands': {}, 'cycles': [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.component-registration-') as temporary:
        stage = Path(temporary) / output.name
        stage.mkdir()
        pending = set(maps)
        for anchor in ordered:
            if anchor not in pending:
                continue
            routes, matrices, tree = registration_tree(anchor, pending, accepted, maps)
            cycles = cycle_checks(accepted, matrices, tree)
            result['cycles'].extend(cycles)
            image_name = result['mosaic'] if anchor == reference else f'mosaic-{anchor}.png'
            transforms, size, covered = render_island(maps, displays, routes, matrices, stage / image_name)
            canvas = {'width': size[0], 'height': size[1]}
            result['islands'][anchor] = {
                'reference_component': anchor, 'canvas': canvas, 'mosaic': image_name,
                'components': list(routes), 'covered_pixels': covered,
                'reference_to_island_map_pixels': raster.map_pixels(transforms[anchor]).tolist(),
            }
            if anchor == reference:
                result['canvas'] = canvas
            for name in routes:
                to_island = raster.map_pixels(transforms[name]).tolist()
                components[name].update(
                    coordinate_group=anchor, path=routes[name], to_island_map_pixels=to_island,
                    to_canvas_map_pixels=to_island if anchor == reference else None,
                    status='registered' if anchor == reference else 'unregistered',
                    reason=None if anchor == reference else 'no_validated_route_to_reference',
                )
            pending.difference_update(routes)
        if all(component['status'] == 'registered' for component in components.values()):
            result['status'] = 'accepted'
        if output.exists():
            raise FileExistsError(output)
        (stage / 'registration.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        stage.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--view', action='append', required=True, metavar='LABEL=RUN_DIRECTORY')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--reference')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    view_paths = {}
    for pair in args.view:
        label, separator, path = pair.partition('=')
        if not separator or not label.isalnum() or label != label.upper() or label in view_paths:
            parser.error(f'Expected a unique uppercase-alphanumeric view label and directory: {pair}')
        view_paths[label] = Path(path).resolve()
    cv2.setNumThreads(args.threads)
    result = register(view_paths, args.output.resolve(), args.reference)
    print(json.dumps({
        'status': result['status'], 'reference': result['reference_component'],
        'islands': {anchor: row['components'] for anchor, row in result['islands'].items()},
        'unsupported': [name for name, row in result['components'].items()
                        if row['status'] == 'unsupported_plane'],
    }))


if __name__ == '__main__':
    main()
