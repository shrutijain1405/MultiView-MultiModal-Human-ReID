from pathlib import Path
import re

import numpy as np

from .io import sha256, verify_identity
from .plane_checkpoint import _digest, _inside, _merge_hash, _read, _verify
from .sfm_baseline import PYCOLMAP_VERSION, _runtime, inspect_sfm_inputs


def _check_policy(policy, fingerprint, label):
    expected = policy.get('fingerprint_sha256')
    payload = {key: value for key, value in policy.items() if key != 'fingerprint_sha256'}
    if expected != fingerprint or expected != _digest(payload):
        raise ValueError(f'{label} policy fingerprint does not match the recorded evidence.')


def _reference_paths(source, policy, records, reference_run, native_cache):
    index_paths = [Path(name) for name in policy['input_sha256'] if Path(name).name == 'frame_index.json']
    if len(index_paths) != 1 or not records:
        raise ValueError('The reconstruction must bind a frame index and a nonempty submitted image table.')
    original_run = index_paths[0].parent
    original_cache = Path(records[0]['native_source']).parent.parent
    if reference_run is None:
        reference_run = next((parent for parent in source.parents if (parent / 'workflow.json').is_file()), original_run)
    run = Path(reference_run).expanduser().resolve()
    if native_cache is None:
        local = run / 'alignment' / original_cache.name
        native_cache = local if local.is_dir() else original_cache
    cache = Path(native_cache).expanduser().resolve()

    def resolve(name):
        original = Path(name)
        roots = [(before, after) for before, after in ((original_run, run), (original_cache, cache))
                 if original.is_relative_to(before)]
        if not roots:
            raise ValueError(f'Reconstruction evidence is outside the recorded run and cache: {name}')
        before, after = max(roots, key=lambda pair: len(pair[0].parts))
        return _inside(after, original.relative_to(before))

    return run, cache, resolve


def _check_video_index(current, original, expected_sha256):
    identity = current['source_identity']
    verify_identity(identity)
    if str(Path(current['video_path']).resolve()) != identity['path']:
        raise ValueError('The localization frame index and video identity disagree.')
    if identity != original['source_identity'] and expected_sha256 is None:
        raise ValueError('The localization video path or metadata changed. Provide its verified reference SHA-256.')
    if identity['size_bytes'] != original['source_identity']['size_bytes']:
        raise ValueError('The localization video size differs from the reconstruction source.')
    if expected_sha256 is not None:
        if not re.fullmatch(r'[0-9a-fA-F]{64}', expected_sha256) or sha256(Path(identity['path'])) != expected_sha256.lower():
            raise ValueError('The localization video does not match the reference SHA-256.')
        verify_identity(identity)
    fields = ('time_base', 'width', 'height', 'frame_count')
    if any(current[key] != original[key] for key in fields):
        raise ValueError('The localization frame index does not match the reconstruction index.')
    if len(current['frames']) != len(original['frames']) or len(current['frames']) != current['frame_count']:
        raise ValueError('The reference and localization frame counts are inconsistent.')
    fields = ('frame_id', 'pts_ticks', 'timestamp_seconds', 'relative_seconds', 'width', 'height')
    for position, (query, saved) in enumerate(zip(current['frames'], original['frames']), 1):
        if query['frame_id'] != position or any(query[key] != saved[key] for key in fields):
            raise ValueError(f'Localization frame {position} does not match the original indexed raster and timeline.')


def _submitted_images(source, records, index, cache, resolve, hashes):
    names, ids, image_ids = {}, set(), set()
    for record in records:
        fid, name, image_id = record['frame_id'], record['image_name'], record['image_id']
        if (type(fid) is not int or not 1 <= fid <= len(index['frames']) or fid in ids or name in names
                or type(image_id) is not int or image_id < 1 or image_id in image_ids
                or Path(name).name != name):
            raise ValueError('The SfM export contains invalid or repeated image identities.')
        frame = index['frames'][fid - 1]
        if any(record[key] != frame[key] for key in ('timestamp_seconds', 'relative_seconds', 'width', 'height')):
            raise ValueError(f'SfM image {name} disagrees with indexed frame {fid}.')
        native = resolve(record['native_source'])
        if not native.is_relative_to(cache / 'native'):
            raise ValueError(f'The native raster for frame {fid} is outside the verified cache.')
        matching = _inside(source, Path('images') / name)
        mask = _inside(source, Path('masks') / (name + '.png'))
        for path, key in ((native, 'source_sha256'), (matching, 'matching_sha256'), (mask, 'mask_sha256')):
            _merge_hash(hashes, path, record[key])
        names[name] = {**record, 'native_path': native, 'matching_path': matching, 'mask_path': mask}
        ids.add(fid)
        image_ids.add(image_id)
    return names, ids


def _load_model(model_dir, saved, names, index):
    pycolmap = _runtime()
    reconstruction = pycolmap.Reconstruction(model_dir)
    registered = set(reconstruction.reg_image_ids())
    frames = {frame['image_id']: frame for frame in saved['frames']}
    if (set(frames) != registered or len(frames) != len(saved['frames'])
            or len(registered) != saved['registered_image_count']
            or reconstruction.num_points3D() != saved['point3D_count']):
        raise ValueError('Sparse reconstruction counts or registered image IDs differ from the saved model.')
    cameras = {camera['camera_id']: camera for camera in saved['cameras']}
    camera_ids = {frame['camera_id'] for frame in frames.values()}
    if len(camera_ids) != 1 or camera_ids != set(cameras):
        raise ValueError('The selected model requires one fixed calibration for the video raster.')
    camera_id, = camera_ids
    camera = reconstruction.camera(camera_id)
    camera_record = cameras[camera_id]
    if ((camera.width, camera.height) != (index['width'], index['height'])
            or camera.model.name != camera_record['model'] or camera.model.name != 'SIMPLE_RADIAL'
            or not np.isfinite(camera.params).all() or not np.array_equal(camera.params, camera_record['params'])
            or (camera.width, camera.height) != (camera_record['width'], camera_record['height'])):
        raise ValueError('The sparse camera calibration differs from the recorded fixed camera.')
    keyframes, points = {}, {}
    for image_id in sorted(registered):
        image = reconstruction.image(image_id)
        diagnostic = frames[image_id]
        record = names.get(image.name)
        if (record is None or record['image_id'] != image_id or record['frame_id'] != diagnostic['frame_id']
                or record['relative_seconds'] != diagnostic['relative_seconds'] or image.name != diagnostic['image_name']
                or image.camera_id != camera_id or record['camera_id'] != camera_id):
            raise ValueError(f'Sparse image {image_id} cannot be tied to its exported source frame and camera.')
        pose = np.asarray(image.cam_from_world().matrix())
        center = np.asarray(image.projection_center())
        if (not np.isfinite(pose).all() or not np.isfinite(center).all()
                or not np.allclose(pose, diagnostic['cam_from_world'], rtol=0, atol=1e-12)
                or not np.allclose(center, diagnostic['projection_center'], rtol=0, atol=1e-12)):
            raise ValueError(f'Sparse image {image_id} has a different pose from its recorded reference.')
        feature_indices, point_ids, xy, xyz = [], [], [], []
        for feature_index, point in enumerate(image.points2D):
            if not point.has_point3D():
                continue
            point_id = int(point.point3D_id)
            if point_id not in points:
                points[point_id] = np.asarray(reconstruction.point3D(point_id).xyz).copy()
            feature_indices.append(feature_index)
            point_ids.append(point_id)
            xy.append(point.xy.copy())
            xyz.append(points[point_id])
        if len(point_ids) != diagnostic['tracked_points']:
            raise ValueError(f'Sparse image {image_id} has inconsistent fixed landmark observations.')
        raw_observations = len(point_ids)
        arrays = {'feature_indices': np.array(feature_indices, dtype=np.int64),
                  'point_ids': np.array(point_ids, dtype=np.int64), 'xy': np.array(xy, dtype=float).reshape(-1, 2),
                  'xyz': np.array(xyz, dtype=float).reshape(-1, 3)}
        if len(set(point_ids)) < raw_observations:
            projected = camera.img_from_cam(arrays['xyz'] @ pose[:, :3].T + pose[:, 3])
            errors = np.linalg.norm(projected - arrays['xy'], axis=1)
            order = np.lexsort((arrays['feature_indices'], errors, arrays['point_ids']))
            _, offsets = np.unique(arrays['point_ids'][order], return_index=True)
            keep = np.sort(order[offsets])
            arrays = {key: value[keep] for key, value in arrays.items()}
        arrays.update(cam_from_world=pose, camera_center=center)
        for array in arrays.values():
            if not np.isfinite(array).all():
                raise ValueError(f'Sparse image {image_id} has nonfinite fixed landmarks.')
            array.setflags(write=False)
        keyframes[record['frame_id']] = {**record, **arrays, 'raw_observations': raw_observations}
    if set(keyframes) != set(saved['registered_frame_ids']):
        raise ValueError('The registered source frame IDs disagree with the saved model.')
    return reconstruction, camera, camera_record, dict(sorted(keyframes.items()))


def _load_plane(plane_dir, source, selected, hashes):
    root = Path(plane_dir).expanduser().resolve()
    policy_path = _inside(root, 'checkpoint_policy.json')
    summary_path = _inside(root, 'summary.json')
    policy, summary = _read(policy_path), _read(summary_path)
    _check_policy(policy, summary['provenance']['policy_fingerprint_sha256'], 'Plane')
    if (summary['stage'] != 'provisional_plane_preview' or summary['status'] != 'awaiting_review'
            or summary['policy'] != policy or not summary['provenance'].get('inputs_unchanged')
            or not summary['provenance'].get('approved_masks', {}).get('verified')):
        raise ValueError('The plane preview does not have verified fixed reconstruction provenance.')
    expected_source = Path(policy['source_sfm'])
    source_hashes = {str(Path(name).relative_to(expected_source)): digest
                     for name, digest in policy['input_sha256'].items() if Path(name).is_relative_to(expected_source)}
    required = ['summary.json', 'policy.json', 'models.json', 'images.json']
    required.extend(str(path.relative_to(source)) for path in (source / selected['path']).iterdir())
    for name in required:
        path = _inside(source, name)
        if name not in source_hashes:
            raise ValueError(f'The plane policy lacks the selected reconstruction evidence {name}.')
        _merge_hash(hashes, path, source_hashes[name])
    models = [model for model in summary['models'] if model['model_id'] == selected['model_id']]
    if len(models) != 1:
        raise ValueError('The plane preview has no unique entry for the selected reconstruction.')
    model = models[0]
    evidence_paths = [_inside(root, Path(model['evidence_directory']) / name) for name in ('plane.json', 'render.json')]
    if _read(evidence_paths[0]) != model['plane'] or _read(evidence_paths[1]) != model['render']:
        raise ValueError('The recorded plane or map render differs from the standalone evidence.')
    if model['plane'].get('valid') is not True or model['render']['status'] != 'rendered':
        raise ValueError('The selected reconstruction does not have a valid rendered plane.')
    preview = _inside(root, Path(model['directory']) / model['render']['preview'])
    for path in (policy_path, summary_path, *evidence_paths, preview):
        _merge_hash(hashes, path, sha256(path))
    return model['plane'], model['render'], preview


def load_localization_reference(sfm_dir, index, *, reference_run=None, native_cache=None, plane_dir=None,
                                model_id=None, video_sha256=None):
    source = Path(sfm_dir).expanduser().resolve()
    evidence_paths = {name: _inside(source, name) for name in ('summary.json', 'policy.json', 'models.json', 'images.json')}
    summary, policy, model_manifest, records = (_read(path) for path in evidence_paths.values())
    if (summary.get('status') != 'reconstructed' or not summary.get('preservation', {}).get('verified')
            or summary.get('pycolmap_version') != PYCOLMAP_VERSION or policy.get('pycolmap_version') != PYCOLMAP_VERSION):
        raise ValueError('Localization requires a completed, verified PyCOLMAP baseline.')
    _check_policy(policy, summary['policy_fingerprint_sha256'], 'SfM')
    run, cache, resolve = _reference_paths(source, policy, records, reference_run, native_cache)
    hashes = {str(path): sha256(path) for path in evidence_paths.values()}
    for name, digest in policy['input_sha256'].items():
        _merge_hash(hashes, resolve(name), digest)
    original_index = _read(_inside(run, 'frame_index.json'))
    _check_video_index(index, original_index, video_sha256)
    names, submitted = _submitted_images(source, records, index, cache, resolve, hashes)
    approved = inspect_sfm_inputs(run, cache)
    if (submitted != {node['frame_id'] for node in approved['nodes']}
            or approved['preprocessing'] != policy['preprocessing']):
        raise ValueError('The submitted images and preprocessing differ from the original approved evidence.')
    for name, digest in approved['input_sha256'].items():
        _merge_hash(hashes, name, digest)
    models = {model['model_id']: model for model in model_manifest['models']}
    if not models or len(models) != len(model_manifest['models']) or len(models) != summary['model_count']:
        raise ValueError('The reconstruction model inventory is inconsistent.')
    if model_id is None:
        model_id = min(models, key=lambda candidate: (-models[candidate]['registered_image_count'], candidate))
    if type(model_id) is not int or model_id not in models:
        raise ValueError(f'Unknown reference model {model_id}.')
    saved = models[model_id]
    if saved.get('internally_consistent') is not True or not saved['frames']:
        raise ValueError('The selected reconstruction has no internally consistent registered frames.')
    model_dir = (source / saved['path']).resolve()
    if not model_dir.is_relative_to(source / 'sparse') or not model_dir.is_dir():
        raise ValueError('The selected model must be inside the SfM sparse tree.')
    for path in sorted(model_dir.iterdir()):
        if path.is_symlink() or not path.is_file():
            raise ValueError('The selected sparse model must contain regular files only.')
        _merge_hash(hashes, path, sha256(path))
    plane = render = preview = None
    if plane_dir is not None:
        plane, render, preview = _load_plane(plane_dir, source, saved, hashes)
    _verify(hashes)
    reconstruction, camera, camera_record, keyframes = _load_model(model_dir, saved, names, index)
    database_path = source / 'database.db'
    if database_path.exists():
        database_path = _inside(source, 'database.db')
        if (wal := database_path.with_name(database_path.name + '-wal')).exists() and wal.stat().st_size:
            raise ValueError('The COLMAP database has uncommitted WAL contents and is unsuitable as frozen evidence.')
        _merge_hash(hashes, database_path, sha256(database_path))
    else:
        database_path = None
    return {'model_id': model_id, 'reconstruction': reconstruction, 'camera': camera, 'camera_record': camera_record,
            'keyframes': keyframes, 'preprocessing': approved['preprocessing'], 'boxes': approved['boxes'],
            'plane': plane, 'render': render, 'map_preview_path': preview, 'database_path': database_path,
            'fingerprints': hashes, 'submitted_frame_ids': sorted(submitted),
            'other_model_frame_ids': sorted({fid for model in models.values() if model['model_id'] != model_id
                                             for fid in model['registered_frame_ids']} - keyframes.keys()),
            'reference_run': run, 'native_cache': cache, 'sfm_dir': source}


def verify_localization_reference(reference):
    _verify(reference['fingerprints'])
