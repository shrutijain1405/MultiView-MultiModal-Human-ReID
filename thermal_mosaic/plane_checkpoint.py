from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import cv2
import numpy as np

from .io import sha256, write_json


CHECKPOINT_POLICY = {
    'name': 'fixed_sfm_provisional_plane_v1',
    'minimum_fit_track_length': 3,
    'point_selection': 'Every finite sparse point with at least three observations; no image-content or fitted-error ranking.',
    'models': 'Every saved reconstruction remains in its own coordinate system.',
    'camera_updates': False,
    'matching_updates': False,
    'mask_updates': False,
    'mask_verification': 'Replay every unchanged approved preprocessing mask recipe and compare exported pixels exactly.',
    'source_rasters': 'Original lossless native RGB display rasters, not matching CLAHE copies.',
    'evaluation': 'Shared fitted landmark observations diagnose plane-induced transfer disagreement; they are not independent map ground truth.',
    'external_retries': 0,
    'changes_approval': False,
}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _verify(hashes):
    for name, expected in hashes.items():
        path = Path(name)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Frozen evidence changed: {name}')


def _merge_hash(hashes, path, digest):
    name = str(Path(path).resolve())
    if name in hashes and hashes[name] != digest:
        raise ValueError(f'Conflicting frozen content identities: {name}')
    hashes[name] = digest


def _inside(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'Missing or unsafe input path: {name}')
    return path


def inspect_plane_inputs(sfm_dir, run_dir=None, native_cache=None):
    source = Path(sfm_dir).expanduser().resolve()
    if not source.is_dir():
        raise ValueError('SfM input must be an existing directory.')
    if run_dir is None:
        roots = [path for path in source.parents if (path / 'workflow.json').is_file()]
        if not roots:
            raise ValueError('Provide --run with the approved pipeline run.')
        run = roots[0]
    else:
        run = Path(run_dir).expanduser().resolve()
    names = ('summary.json', 'models.json', 'images.json', 'policy.json')
    data = {name: _read(_inside(source, name)) for name in names}
    summary, policy = data['summary.json'], data['policy.json']
    if summary.get('status') not in ('reconstructed', 'no_reconstruction') or not summary.get('preservation', {}).get('verified'):
        raise ValueError('SfM must have completed with verified preservation.')
    if summary.get('pycolmap_version') != '4.2.1' or policy.get('pycolmap_version') != '4.2.1':
        raise ValueError('This checkpoint requires the pinned pycolmap 4.2.1 baseline.')
    expected = policy.get('fingerprint_sha256')
    if expected != _digest({key: value for key, value in policy.items() if key != 'fingerprint_sha256'}):
        raise ValueError('SfM policy fingerprint does not match its contents.')
    if summary.get('policy_fingerprint_sha256') != expected:
        raise ValueError('SfM summary and policy disagree.')
    records = data['images.json']
    ids = [row.get('frame_id') for row in records]
    if not ids or any(not isinstance(fid, int) or isinstance(fid, bool) or fid < 1 for fid in ids) or len(ids) != len(set(ids)):
        raise ValueError('Submitted images require unique positive frame IDs.')
    old_roots = [Path(path).parent for path in policy['input_sha256'] if Path(path).name == 'frame_index.json']
    if len(old_roots) != 1:
        raise ValueError('SfM must retain one pipeline frame-index identity.')
    old_run = old_roots[0]
    old_cache = Path(records[0]['native_source']).parent.parent
    cache = Path(native_cache).expanduser().resolve() if native_cache else old_cache.resolve()
    hashes = {str(source / name): sha256(source / name) for name in names}
    for old_name, digest in policy['input_sha256'].items():
        old_path = Path(old_name)
        candidates = [(old, new) for old, new in ((old_run, run), (old_cache, cache)) if old_path.is_relative_to(old)]
        if not candidates:
            raise ValueError('An SfM input cannot be resolved within its run or native cache.')
        old, new = max(candidates, key=lambda pair: len(pair[0].parts))
        path = new / old_path.relative_to(old)
        _merge_hash(hashes, path, digest)
    package = Path(__file__).resolve().parent
    if not policy.get('algorithm_source_sha256'):
        raise ValueError('SfM algorithm source hashes are required.')
    for name, digest in policy['algorithm_source_sha256'].items():
        path = _inside(package, Path(name).name)
        _merge_hash(hashes, path, digest)
    guards = {}
    for name in ('workflow.json', 'selected_preprocessing.json', 'selected_tracking.json', 'selected_alignment.json'):
        path = run / name
        guards[str(path)] = sha256(path) if path.is_file() else None
    relocated = []
    for original in records:
        row = dict(original)
        old_path = Path(row['native_source'])
        if not old_path.is_relative_to(old_cache):
            raise ValueError('Native source rasters must share one verified cache root.')
        native = _inside(cache, old_path.relative_to(old_cache))
        name = row['image_name']
        if Path(name).name != name:
            raise ValueError('Expected a simple image name in the SfM export.')
        mask = _inside(source, Path('masks') / (name + '.png'))
        _merge_hash(hashes, native, row['source_sha256'])
        _merge_hash(hashes, mask, row['mask_sha256'])
        row['native_source'] = str(native)
        relocated.append(row)
    model_ids = []
    for model in data['models.json']['models']:
        model_ids.append(model['model_id'])
        directory = (source / model['path']).resolve()
        if not directory.is_relative_to(source / 'sparse') or not directory.is_dir():
            raise ValueError('Sparse models must be present inside the SfM sparse directory.')
        files = sorted(directory.iterdir())
        if not files or any(not path.is_file() or path.is_symlink() for path in files):
            raise ValueError('Sparse models must contain regular model files.')
        hashes.update({str(path): sha256(path) for path in files})
    if len(model_ids) != len(set(model_ids)) or len(model_ids) != summary['model_count']:
        raise ValueError('SfM model identities are inconsistent.')
    _verify(hashes)
    return {'source': source, 'run': run, 'cache': cache, 'data': data,
            'records': relocated, 'input_sha256': hashes, 'workflow_guards': guards}


def load_sparse_models(inputs):
    import pycolmap

    if pycolmap.__version__ != '4.2.1':
        raise ValueError('Use pycolmap 4.2.1 to read the frozen sparse reconstruction.')
    records = {row['image_name']: row for row in inputs['records']}
    loaded, union = [], set()
    for saved in inputs['data']['models.json']['models']:
        reconstruction = pycolmap.Reconstruction(inputs['source'] / saved['path'])
        registered = {int(image_id): reconstruction.image(image_id) for image_id in reconstruction.reg_image_ids()}
        if len(registered) != saved['registered_image_count'] or reconstruction.num_points3D() != saved['point3D_count']:
            raise ValueError('Sparse model counts differ from the recorded diagnostics.')
        by_id = {frame['image_id']: frame for frame in saved['frames']}
        if set(by_id) != set(registered):
            raise ValueError('Sparse registered image IDs differ from the recorded diagnostics.')
        observations = {}
        for image_id, image in registered.items():
            frame = by_id[image_id]
            if image.name not in records or records[image.name]['frame_id'] != frame['frame_id']:
                raise ValueError('Sparse model image names do not map to the recorded frames.')
            if image.name != frame['image_name'] or int(image.camera_id) != frame['camera_id']:
                raise ValueError('Sparse image identity or calibration assignment differs from the saved frame.')
            pose = np.asarray(image.cam_from_world().matrix())
            if not np.isfinite(pose).all() or not np.allclose(pose, frame['cam_from_world'], rtol=0, atol=1e-12):
                raise ValueError('Saved camera pose differs from the sparse model.')
            if not np.allclose(image.projection_center(), frame['projection_center'], rtol=0, atol=1e-12):
                raise ValueError('Saved camera center differs from the sparse model.')
            observations[frame['frame_id']] = {int(point.point3D_id): np.asarray(point.xy)
                for point in image.points2D if point.has_point3D()}
            union.add(frame['frame_id'])
        for camera in saved['cameras']:
            actual = reconstruction.camera(camera['camera_id'])
            if actual.model.name != 'SIMPLE_RADIAL' or camera['model'] != actual.model.name:
                raise ValueError('Only the frozen SIMPLE_RADIAL baseline is supported.')
            if (actual.width, actual.height) != (camera['width'], camera['height']) or not np.array_equal(actual.params, camera['params']):
                raise ValueError('Sparse calibration differs from the saved camera parameters.')
        point_ids = np.array(sorted(reconstruction.points3D), dtype=np.int64)
        points = np.array([reconstruction.point3D(int(pid)).xyz for pid in point_ids], dtype=float).reshape(-1, 3)
        lengths = np.array([reconstruction.point3D(int(pid)).track.length() for pid in point_ids], dtype=np.int64)
        eligible = np.isfinite(points).all(axis=1) & (lengths >= CHECKPOINT_POLICY['minimum_fit_track_length'])
        loaded.append({'model': saved, 'point_ids': point_ids, 'points': points, 'track_lengths': lengths,
                       'eligible': eligible, 'observations': observations})
    summary = inputs['data']['summary.json']
    if len(union) != summary['registered_unique_image_count']:
        raise ValueError('Registered union differs from the SfM summary.')
    missing = set(row['frame_id'] for row in inputs['records']) - union
    if missing != set(summary['unregistered_frame_ids']):
        raise ValueError('Unregistered frames differ from the SfM summary.')
    return loaded


def verify_approved_masks(inputs):
    from .native_keyframes import FrameCache
    from .sfm_baseline import inspect_sfm_inputs

    approved = inspect_sfm_inputs(inputs['run'], inputs['cache'])
    if {row['frame_id'] for row in inputs['records']} != {row['frame_id'] for row in approved['nodes']}:
        raise ValueError('SfM exported masks must cover every approved keyframe exactly once.')
    for name, digest in approved['input_sha256'].items():
        if inputs['input_sha256'].get(name) != digest:
            raise ValueError(f'Approved mask input is not in the frozen SfM identity: {name}')
    cache = FrameCache(inputs['cache'], approved['preprocessing'], approved['boxes'], capacity=1)
    for row in inputs['records']:
        expected = cache.prepared(row['frame_id'])['valid_mask']
        path = inputs['source'] / 'masks' / (row['image_name'] + '.png')
        actual = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if actual is None or actual.dtype != np.uint8 or not np.array_equal(expected, actual):
            raise ValueError(f'Exported mask differs from approved recipe: frame {row["frame_id"]}')
    return {'verified': True, 'mask_count': len(inputs['records']),
            'method': 'Exact pixel equality after replaying approved preprocessing and prediction masks.'}


def _statistics(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {'count': 0, 'median_px': None, 'p90_px': None, 'mean_px': None}
    return {'count': len(values), 'median_px': float(np.median(values)),
            'p90_px': float(np.percentile(values, 90)), 'mean_px': float(np.mean(values))}


def plane_transfer_diagnostics(model, plane, observations, pairs):
    from .plane_geometry import image_to_plane, plane_to_image

    frames = {frame['frame_id']: frame for frame in model['frames']}
    cameras = {camera['camera_id']: camera for camera in model['cameras']}
    rows = []
    for pair in pairs:
        a, b = pair['a'], pair['b']
        ids = sorted(set(observations[a]) & set(observations[b]))
        first, second = frames[a], frames[b]
        ca, cb = cameras[first['camera_id']], cameras[second['camera_id']]
        if ids:
            xa = np.array([observations[a][pid] for pid in ids])
            xb = np.array([observations[b][pid] for pid in ids])
            ua, va = image_to_plane(xa, plane, ca, first['cam_from_world'])
            ub, vb = image_to_plane(xb, plane, cb, second['cam_from_world'])
            predicted_b, ab = plane_to_image(ua, plane, cb, second['cam_from_world'])
            predicted_a, ba = plane_to_image(ub, plane, ca, first['cam_from_world'])
            valid = va & vb & ab & ba
            da = np.linalg.norm(predicted_a - xa, axis=1)
            db = np.linalg.norm(predicted_b - xb, axis=1)
            valid &= np.isfinite(da) & np.isfinite(db)
            symmetric = (da[valid] + db[valid]) / 2
        else:
            valid, symmetric = np.zeros(0, dtype=bool), np.zeros(0)
        rows.append({'a': a, 'b': b, 'shared_landmarks': len(ids), 'valid_landmarks': int(valid.sum()),
                     'invalid_landmarks': len(ids) - int(valid.sum()), 'symmetric_transfer': _statistics(symmetric),
                     'landmark_ids': ids,
                     'scope': 'All shared retained SfM landmarks for this preselected pair; cameras and points were fitted to these observations. This is a plane-approximation diagnostic, not heldout map accuracy.'})
    return rows


def run_plane_checkpoint(args):
    from .plane_geometry import PLANE_POLICY, fit_plane
    from .plane_render import PLANE_RENDER_POLICY, render_model_preview
    from .plane_review import write_provisional_plane_review

    started = time.monotonic()
    inputs = inspect_plane_inputs(args.sfm, getattr(args, 'run', None), getattr(args, 'native_cache', None))
    output = Path(args.output).expanduser().resolve()
    if output.exists() or any(output.is_relative_to(root) or root.is_relative_to(output)
                              for root in (inputs['source'], inputs['cache'])):
        raise ValueError('Choose a new output directory separate from SfM evidence and native cache.')
    if output == inputs['run']:
        raise ValueError('The output must not replace the pipeline run.')
    if not isinstance(args.threads, int) or isinstance(args.threads, bool) or args.threads < 1:
        raise ValueError('Threads must be a positive integer.')
    package = Path(__file__).resolve().parent
    code_names = ('plane_checkpoint.py', 'plane_geometry.py', 'plane_render.py', 'plane_review.py', 'io.py')
    code_hashes = {str(package / name): sha256(package / name) for name in code_names}
    policy = {'schema_version': 1, 'checkpoint': CHECKPOINT_POLICY, 'plane_fit': PLANE_POLICY,
              'render': PLANE_RENDER_POLICY, 'source_sfm': str(inputs['source']),
              'input_sha256': inputs['input_sha256'], 'algorithm_source_sha256': code_hashes,
              'workflow_guards': inputs['workflow_guards'],
              'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'opencv': cv2.__version__,
                              'pycolmap': '4.2.1', 'threads': args.threads},
              'created_at': datetime.now(timezone.utc).isoformat()}
    policy['fingerprint_sha256'] = _digest(policy)
    output.mkdir(parents=True)
    write_json(output / 'checkpoint_policy.json', policy)
    frozen = {**inputs['input_sha256'], **code_hashes,
              str(output / 'checkpoint_policy.json'): sha256(output / 'checkpoint_policy.json')}
    object_guards = [(policy, _digest(policy)), (inputs['data'], _digest(inputs['data'])),
                     (inputs['records'], _digest(inputs['records']))]
    phase = 'load_frozen_sparse_models'

    def verify():
        _verify(frozen)
        if any(_digest(value) != expected for value, expected in object_guards):
            raise ValueError('Frozen settings or source evidence mutated in memory.')
        for name, expected in inputs['workflow_guards'].items():
            path = Path(name)
            if (sha256(path) if path.is_file() else None) != expected:
                raise ValueError(f'Workflow or approval changed: {name}')

    def progress(**extra):
        value = {'phase': phase, 'elapsed_seconds': time.monotonic() - started, **extra}
        write_json(output / 'progress.json', value)
        print(json.dumps(value), flush=True)

    try:
        cv2.setNumThreads(args.threads)
        phase = 'verify_approved_mask_recipes'
        progress()
        mask_verification = verify_approved_masks(inputs)
        verify()
        phase = 'load_frozen_sparse_models'
        progress()
        loaded = load_sparse_models(inputs)
        for item in loaded:
            for key in ('point_ids', 'points', 'track_lengths', 'eligible'):
                item[key].setflags(write=False)
        verify()
        models = []
        for item in loaded:
            model, eligible = item['model'], item['eligible']
            destination = output / f"model_{model['model_id']:03d}"
            destination.mkdir()
            phase = 'fit_provisional_plane'
            progress(model_id=model['model_id'], eligible_points=int(eligible.sum()))
            np.savez_compressed(destination / 'geometry_input.npz', point_ids=item['point_ids'],
                                points=item['points'], track_lengths=item['track_lengths'], eligible=eligible)
            plane = fit_plane(item['points'][eligible], item['point_ids'][eligible],
                              np.array([frame['projection_center'] for frame in model['frames']]))
            plane['input_selection'] = {'total_sparse_points': len(item['points']),
                'eligible_points': int(eligible.sum()), 'excluded_points': int((~eligible).sum()),
                'minimum_track_length': CHECKPOINT_POLICY['minimum_fit_track_length']}
            write_json(destination / 'plane.json', plane)
            object_guards.append((plane, _digest(plane)))
            frozen[str(destination / 'plane.json')] = sha256(destination / 'plane.json')
            frozen[str(destination / 'geometry_input.npz')] = sha256(destination / 'geometry_input.npz')
            verify()
            phase = 'render_original_native_images'
            progress(model_id=model['model_id'])
            render_destination = destination / 'render'
            if plane.get('valid'):
                rendered = render_model_preview(model, plane, inputs['records'], inputs['source'], render_destination)
            else:
                render_destination.mkdir()
                rendered = {'model_id': model['model_id'], 'status': 'unsupported_plane',
                    'reason': plane.get('reason', 'No mathematically supported plane fit.'),
                    'canvas': None, 'pairs': [], 'frame_coverage': []}
                write_json(render_destination / 'metadata.json', rendered)
            phase = 'evaluate_fixed_overlap_pairs'
            progress(model_id=model['model_id'])
            diagnostics = plane_transfer_diagnostics(model, plane, item['observations'], rendered.get('pairs', []))
            for pair, diagnostic in zip(rendered.get('pairs', []), diagnostics):
                pair['plane_transfer'] = diagnostic
            write_json(destination / 'plane_transfer.json', diagnostics)
            write_json(destination / 'render.json', rendered)
            models.append({'model_id': model['model_id'], 'directory': render_destination.relative_to(output).as_posix(),
                           'evidence_directory': destination.name,
                           'plane': plane, 'render': rendered})
            verify()
        summary = inputs['data']['summary.json']
        report = {'stage': 'provisional_plane_preview', 'status': 'awaiting_review', 'changes_approval': False,
            'policy': policy, 'models': models,
            'input_summary': {key: summary[key] for key in ('submitted_image_count', 'registered_unique_image_count',
                'unregistered_frame_ids', 'model_count')},
            'limitations': [
                'A dominant sparse-point plane is a provisional surface and is not proven ground or terrain.',
                'Camera poses, intrinsics, sparse points and masks remain unchanged; there is no fit retry based on appearance.',
                'A sharp single-source mosaic can conceal geometric disagreement; inspect unblended overlaps and transfer residuals.',
                'Thermal display brightness changes can occur without geometry changes; radiometric temperature is not recovered.',
                'Coordinates and scale are arbitrary, components stay separate, and unsupported regions remain holes.',
                'Only registered keyframes are rendered. This is not every-frame localization or a final tiled map.'
            ], 'provenance': {'inputs_unchanged': True, 'workflow_unchanged': True,
                'approved_masks': mask_verification,
                'policy_fingerprint_sha256': policy['fingerprint_sha256']}}
        phase = 'write_review'
        progress()
        review = write_provisional_plane_review(report, output)
        verify()
        report['review'] = str(Path(review).relative_to(output))
        report['elapsed_seconds'] = time.monotonic() - started
        write_json(output / 'summary.json', report)
        phase = 'complete'
        progress(status='awaiting_review', review=str(review))
        return report
    except Exception as error:
        write_json(output / 'summary.json', {'stage': 'provisional_plane_preview', 'status': 'failed',
            'failed_phase': phase, 'error_type': type(error).__name__, 'error': str(error), 'changes_approval': False})
        raise


def main():
    parser = argparse.ArgumentParser(description='Render a review-gated provisional plane from frozen thermal SfM cameras.')
    parser.add_argument('--sfm', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--native-cache', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    run_plane_checkpoint(parser.parse_args())


if __name__ == '__main__':
    main()
