from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
import platform
import time

import cv2
import numpy as np

from .io import load_boxes, sha256, write_json
from .native_keyframes import FrameCache, _canonical, _file, _read_json, _verify_lineage


PYCOLMAP_VERSION = '4.2.1'
VOCAB_TREE_URL = 'https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin'
VOCAB_TREE_SHA256 = '96ca8ec8ea60b1f73465aaf2c401fd3b3ca75cdba2d3c50d6a2f6f760f275ddc'
SFM_POLICY = {
    'name': 'native_masked_colmap_sift_incremental_v1',
    'camera_model': 'SIMPLE_RADIAL', 'focal_length_factor': 1.2,
    'camera_grouping': 'One shared camera per exact raster size; fixed optics within each group are an unverified assumption.',
    'calibration': 'Uncalibrated heuristic focal seed; principal point fixed at (width/2,height/2); focal length and radial distortion are refined.',
    'seed': 0, 'device': 'cpu', 'max_num_features': 8192,
    'sequential_overlap': 10, 'quadratic_overlap': False,
    'loop_detection': True, 'loop_detection_period': 10, 'loop_detection_num_images': 50,
    'coverage_grid_side': 4, 'triangulation_views_per_track': 32, 'display_points_per_model': 10000,
    'coordinate_convention': 'COLMAP corner origin; top-left pixel center (0.5,0.5). OpenCV display coordinates equal COLMAP coordinates minus 0.5.',
    'native_resolution': 'No input resizing; extraction max_image_size is the largest submitted raster dimension. SIFT uses its own scale pyramid.',
    'mask_semantics': 'Approved feature-center exclusion; images remain intact and descriptor footprints may cross masks.',
    'selection': 'Every approved keyframe; no manual subset or imported matching graph.',
    'external_retries': 0,
    'built_in_recovery': 'Pinned COLMAP incremental mapping may retry initial pairs, relax initialization in two rounds by halving minimum inliers then triangulation angle, and retry registration after bundle adjustment. Stock structure-less fallback remains enabled.',
    'evaluation': 'Registration coverage, fitted reprojection residuals, tracks, sampled triangulation angles and numerical camera checks; no heldout accuracy claim.',
}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, set):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if hasattr(value, 'name'):
        return value.name
    raise TypeError(f'Unsupported policy value {type(value).__name__}')


def _runtime():
    try:
        import pycolmap
    except ImportError as error:
        raise RuntimeError(f'This baseline requires pycolmap {PYCOLMAP_VERSION}.') from error
    if pycolmap.__version__ != PYCOLMAP_VERSION:
        raise ValueError(f'Expected pycolmap {PYCOLMAP_VERSION}; found {pycolmap.__version__}.')
    return pycolmap


def inspect_sfm_inputs(run, native_cache):
    run, cache = Path(run).resolve(), Path(native_cache).resolve()
    config = _read_json(_file(cache, 'config.json', required=True))
    lineage = _verify_lineage(run, config)
    if not lineage['verified']:
        raise ValueError('SfM requires verified preprocessing and tracking approval lineage.')
    workflow = _read_json(_file(run, 'workflow.json', required=True))
    selection = _read_json(_file(run, 'selected_preprocessing.json', required=True))
    tracking = _read_json(_file(run, 'selected_tracking.json', required=True))
    index = _read_json(_file(run, 'frame_index.json', required=True))
    if config.get('source_identity') != index.get('source_identity') or workflow.get('source') != index.get('source_identity'):
        raise ValueError('Native cache, workflow and indexed source identities disagree.')
    keyframe_path = _file(run, str(Path(tracking['directory']) / 'keyframes.json'), required=True)
    keyframes = _read_json(keyframe_path)
    nodes = _read_json(_file(cache, 'nodes.json', required=True))
    proof = _read_json(_file(cache, 'prepared.json', required=True))
    decode_path = _file(cache, 'decode.log.verification.json', required=True)
    decode = _read_json(decode_path)
    if (proof.get('status') != 'prepared' or proof.get('count') != len(nodes)
            or decode.get('status') != 'verified' or decode.get('yielded_frame_count') != len(nodes)
            or sha256(decode_path) != proof.get('decode_proof_sha256')):
        raise ValueError('Native cache lacks a consistent verified decoding proof.')
    ids = [item.get('frame_id') for item in nodes]
    if (not ids or any(not isinstance(fid, Integral) or isinstance(fid, bool) or fid < 1 for fid in ids)
            or len(ids) != len(set(ids))):
        raise ValueError('Native cache requires unique positive integer frame IDs.')
    approved = {item['frame_id']: item for item in keyframes}
    indexed = {item['frame_id']: item for item in index['frames']}
    if len(approved) != len(keyframes) or set(ids) != set(approved):
        raise ValueError('SfM must include every approved tracking keyframe exactly once.')
    expected_native = {f'native/frame_{fid:06d}.png' for fid in ids}
    manifest_native = {name for name in proof['sha256'] if Path(name).parts[0] == 'native'}
    actual_native = {str(path.relative_to(cache)) for path in (cache / 'native').iterdir()}
    if expected_native != manifest_native or actual_native != expected_native:
        raise ValueError('Native cache files and preparation manifest must cover exactly the approved keyframes.')
    native_hashes = {}
    for item in nodes:
        fid = item['frame_id']
        if fid not in indexed or any(item.get(key) != value for key, value in approved[fid].items()):
            raise ValueError(f'Native cache node differs from approved tracking frame {fid}.')
        frame = indexed[fid]
        for key in ('width', 'height', 'timestamp_seconds'):
            if item.get(key) != frame.get(key):
                raise ValueError(f'Native cache {key} differs from indexed frame {fid}.')
        if any(not isinstance(item[key], Integral) or isinstance(item[key], bool) or item[key] < 2 for key in ('width', 'height')):
            raise ValueError('Native dimensions must be integers at least two pixels.')
        name = f'native/frame_{fid:06d}.png'
        path = _file(cache, name, required=True)
        digest = sha256(path)
        if digest != proof['sha256'][name]:
            raise ValueError(f'Native cache checksum mismatch: {name}')
        native_hashes[name] = digest
    pre_record = workflow['reviews'][selection['review']]
    mask_name = str(Path(pre_record['directory']) / 'mask_recipes.jsonl')
    mask_path = _file(run, mask_name, required=True)
    if mask_name not in lineage['approved_inputs_sha256']:
        raise ValueError('Approved native-cache lineage must include its mask recipe.')
    boxes, mask_audit = load_boxes(mask_path, index)
    hashes = {str(_file(run, name, required=True)): digest
              for name, digest in lineage['approved_inputs_sha256'].items()}
    for root, names in ((cache, ('config.json', 'nodes.json', 'prepared.json', 'decode.log.verification.json')),
                        (run, ('workflow.json', 'selected_preprocessing.json', 'selected_tracking.json', 'frame_index.json'))):
        for name in names:
            path = _file(root, name, required=True)
            hashes[str(path)] = sha256(path)
    hashes.update({str(cache / name): digest for name, digest in native_hashes.items()})
    return {'run': run, 'native_cache': cache, 'nodes': sorted(nodes, key=lambda n: n['frame_id']),
            'preprocessing': selection, 'boxes': boxes, 'mask_audit': mask_audit,
            'lineage': lineage, 'input_sha256': hashes}


def _camera_calibration(path, nodes):
    path = Path(path).expanduser().resolve(strict=True)
    digest = sha256(path)
    record = _read_json(path)
    if not isinstance(record, dict) or record.get('model') != 'SIMPLE_RADIAL':
        raise ValueError('Fixed camera calibration must use the SIMPLE_RADIAL model.')
    dimensions = (record.get('width'), record.get('height'))
    if (any(type(value) is not int for value in dimensions)
            or {(node['width'], node['height']) for node in nodes} != {dimensions}):
        raise ValueError('Fixed camera calibration dimensions must match all native keyframes.')
    params = record.get('params')
    if (not isinstance(params, list) or len(params) != 4
            or any(type(value) not in (float, int) or not np.isfinite(value) for value in params) or params[0] <= 0):
        raise ValueError('Fixed camera calibration needs finite COLMAP [f, cx, cy, k] and positive focal length.')
    return {'path': str(path), 'sha256': digest, 'camera': record}


def _options(p, nodes, output, vocab_tree, threads, fixed_camera=None):
    if not isinstance(threads, Integral) or isinstance(threads, bool) or threads < 1:
        raise ValueError('threads must be a positive integer.')
    extraction = p.FeatureExtractionOptions()
    extraction.num_threads = int(threads)
    extraction.use_gpu = False
    extraction.max_image_size = max(max(n['width'], n['height']) for n in nodes)
    extraction.sift.max_num_features = SFM_POLICY['max_num_features']
    matching = p.FeatureMatchingOptions()
    matching.num_threads = int(threads)
    matching.use_gpu = False
    pairing = p.SequentialPairingOptions()
    pairing.num_threads = int(threads)
    for key in ('quadratic_overlap', 'loop_detection', 'loop_detection_period', 'loop_detection_num_images'):
        setattr(pairing, key, SFM_POLICY[key])
    pairing.overlap = SFM_POLICY['sequential_overlap']
    pairing.vocab_tree_path = vocab_tree
    verification = p.TwoViewGeometryOptions()
    verification.ransac.random_seed = SFM_POLICY['seed']
    mapping = p.IncrementalPipelineOptions()
    mapping.num_threads = int(threads)
    mapping.random_seed = SFM_POLICY['seed']
    mapping.mapper.num_threads = int(threads)
    mapping.mapper.random_seed = SFM_POLICY['seed']
    if fixed_camera is not None:
        mapping.mapper.abs_pose_refine_focal_length = False
        mapping.mapper.abs_pose_refine_extra_params = False
    mapping.triangulation.random_seed = SFM_POLICY['seed']
    mapping.ba_refine_principal_point = False
    mapping.ba_refine_focal_length = fixed_camera is None
    mapping.ba_refine_extra_params = fixed_camera is None
    mapping.ba_use_gpu = False
    mapping.use_prior_position = False
    mapping.extract_colors = False
    groups = []
    dimensions = sorted({(item['width'], item['height']) for item in nodes})
    for camera_id, (width, height) in enumerate(dimensions, 1):
        reader = p.ImageReaderOptions()
        reader.camera_model = SFM_POLICY['camera_model']
        reader.default_focal_length_factor = SFM_POLICY['focal_length_factor']
        reader.existing_camera_id = camera_id
        reader.mask_path = output / 'masks'
        groups.append({'camera_id': camera_id, 'width': width, 'height': height,
            'initial_params': [SFM_POLICY['focal_length_factor'] * max(width, height), width / 2, height / 2, 0.],
            'frame_ids': [n['frame_id'] for n in nodes if (n['width'], n['height']) == (width, height)],
            'reader': reader})
        if fixed_camera is not None:
            groups[-1].update(initial_params=fixed_camera['params'], fixed_intrinsics=True)
    return {'extraction': extraction, 'matching': matching, 'pairing': pairing,
            'verification': verification, 'mapping': mapping, 'camera_groups': groups}


def _snapshot_options(options):
    return {key: (_jsonable(value.todict()) if key != 'camera_groups' else
        [{**{k: v for k, v in group.items() if k != 'reader'},
          'reader': _jsonable(group['reader'].todict())} for group in value])
        for key, value in options.items()}


def _verify_hashes(hashes):
    for name, digest in hashes.items():
        if not Path(name).is_file() or sha256(Path(name)) != digest:
            raise ValueError(f'Frozen evidence changed: {name}')


def _distribution(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    result = {'count': int(len(values)), 'finite_count': int(len(finite)),
              'min': None, 'p10': None, 'median': None, 'p90': None, 'max': None, 'mean': None}
    if len(finite):
        result.update(zip(('min', 'p10', 'median', 'p90', 'max'), map(float, np.percentile(finite, [0, 10, 50, 90, 100]))))
        result['mean'] = float(np.mean(finite))
    return result


def _coverage(points, width, height):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not len(points):
        return {'occupied_cells': 0, 'total_cells': SFM_POLICY['coverage_grid_side'] ** 2, 'fraction': 0.}
    side = SFM_POLICY['coverage_grid_side']
    cells = np.clip(np.floor(points / [width, height] * side), 0, side - 1).astype(int)
    occupied = len(np.unique(cells[:, 1] * side + cells[:, 0]))
    return {'occupied_cells': occupied, 'total_cells': side ** 2, 'fraction': occupied / side ** 2}


def _extract(p, output, options, records):
    database_path = output / 'database.db'
    with p.Database.open(database_path) as database:
        for group in options['camera_groups']:
            camera = p.Camera.create_from_model_id(group['camera_id'], p.CameraModelId.SIMPLE_RADIAL,
                group['initial_params'][0], group['width'], group['height'])
            camera.has_prior_focal_length = False
            if group.get('fixed_intrinsics'):
                camera.params = np.asarray(group['initial_params'], dtype=float)
                camera.has_prior_focal_length = True
            database.write_camera(camera, use_camera_id=True)
    names = {item['frame_id']: item['image_name'] for item in records}
    for group in options['camera_groups']:
        p.import_images(database_path, output / 'images', camera_mode=p.CameraMode.SINGLE,
            image_names=[names[fid] for fid in group['frame_ids']], options=group['reader'])
    for group in options['camera_groups']:
        p.extract_features(database_path, output / 'images',
            image_names=[names[fid] for fid in group['frame_ids']], camera_mode=p.CameraMode.SINGLE,
            reader_options=group['reader'], extraction_options=options['extraction'], device=p.Device.cpu)
    with p.Database.open(database_path) as database:
        images = database.read_all_images()
        by_name = {item.name: item for item in images}
        if len(by_name) != len(images) or set(by_name) != set(names.values()):
            raise ValueError('COLMAP extraction did not preserve every submitted image exactly once.')
        for record in records:
            image = by_name[record['image_name']]
            points = database.read_keypoints(image.image_id)[:, :2]
            mask = cv2.imread(str(output / 'masks' / (record['image_name'] + '.png')), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != (record['height'], record['width']):
                raise ValueError('A prepared mask is missing or has changed dimensions.')
            if len(points):
                if (not np.isfinite(points).all() or np.any(points < 0)
                        or np.any(points[:, 0] >= record['width']) or np.any(points[:, 1] >= record['height'])):
                    raise ValueError('COLMAP keypoints leave native image coordinates.')
                pixels = points.astype(int)
                if np.any(mask[pixels[:, 1], pixels[:, 0]] == 0):
                    raise ValueError('COLMAP retained a feature center inside an approved exclusion mask.')
            record.update(image_id=int(image.image_id), camera_id=int(image.camera_id),
                feature_count=int(len(points)), feature_coverage=_coverage(points, record['width'], record['height']))
    return database_path


def _database_summary(p, database_path, records):
    image_to_frame = {item['image_id']: item['frame_id'] for item in records}
    with p.Database.open(database_path) as database:
        ids, geometries = database.read_two_view_geometries()
        rows = []
        for pair_id, geometry in zip(ids, geometries):
            image_b = int(pair_id) % 2147483647
            image_a = (int(pair_id) - image_b) // 2147483647
            rows.append({'a': image_to_frame[image_a], 'b': image_to_frame[image_b],
                'image_id_a': image_a, 'image_id_b': image_b,
                'config': str(geometry.config), 'inlier_count': int(len(geometry.inlier_matches))})
        return {'image_count': len(records), 'feature_count': sum(r['feature_count'] for r in records),
            'zero_feature_frame_ids': [r['frame_id'] for r in records if r['feature_count'] == 0],
            'matched_pair_count': int(database.num_matched_image_pairs()),
            'two_view_pair_count': len(rows), 'two_view_config_counts': dict(Counter(r['config'] for r in rows)),
            'pairs': sorted(rows, key=lambda r: (r['a'], r['b']))}


def summarize_reconstructions(reconstructions, records, mapping_options):
    by_name = {item['image_name']: item for item in records}
    models, registered_union = [], set()
    for model_id, reconstruction in sorted(reconstructions.items()):
        frames, errors, behind = [], [], 0
        centers = {}
        for image_id in sorted(reconstruction.reg_image_ids()):
            image = reconstruction.image(image_id)
            if image.name not in by_name:
                raise ValueError('Reconstruction contains an image outside the approved submitted set.')
            source = by_name[image.name]
            camera = reconstruction.camera(image.camera_id)
            pose = image.cam_from_world()
            center = np.asarray(image.projection_center())
            centers[image_id] = center
            points, image_errors, image_behind = [], [], 0
            for observation in image.points2D:
                if not observation.has_point3D():
                    continue
                point = reconstruction.point3D(observation.point3D_id)
                camera_point = pose * point.xyz
                if not np.isfinite(camera_point).all() or camera_point[2] <= 0:
                    image_behind += 1
                    continue
                projected = camera.img_from_cam(camera_point)
                if projected is None or not np.isfinite(projected).all():
                    image_behind += 1
                    continue
                points.append(observation.xy)
                image_errors.append(float(np.linalg.norm(projected - observation.xy)))
            errors.extend(image_errors)
            behind += image_behind
            registered_union.add(source['frame_id'])
            frames.append({'frame_id': source['frame_id'], 'image_id': int(image_id),
                'image_name': image.name, 'camera_id': int(image.camera_id),
                'relative_seconds': source.get('relative_seconds'),
                'cam_from_world': _jsonable(pose.matrix()), 'projection_center': _jsonable(center),
                'pose_finite': bool(np.isfinite(pose.matrix()).all() and np.isfinite(center).all()),
                'tracked_points': len(points), 'invalid_or_nonpositive_depth_observations': image_behind,
                'observation_coverage': _coverage(points, source['width'], source['height']),
                'fitted_reprojection_error_px': _distribution(image_errors)})
        angles, lengths = [], []
        for point in reconstruction.points3D.values():
            lengths.append(point.track.length())
            image_ids = sorted({element.image_id for element in point.track.elements if element.image_id in centers})
            if len(image_ids) < 2:
                continue
            maximum = SFM_POLICY['triangulation_views_per_track']
            if len(image_ids) > maximum:
                image_ids = [image_ids[i] for i in np.linspace(0, len(image_ids) - 1, maximum).astype(int)]
            rays = np.asarray([centers[i] - point.xyz for i in image_ids])
            norms = np.linalg.norm(rays, axis=1)
            good = np.isfinite(rays).all(axis=1) & np.isfinite(norms) & (norms > 0)
            if good.sum() >= 2:
                rays = rays[good] / norms[good, None]
                angles.append(float(np.degrees(np.arccos(np.clip(np.min(rays @ rays.T), -1., 1.)))))
        cameras = []
        for camera_id, camera in sorted(reconstruction.cameras.items()):
            parameters = np.asarray(camera.params)
            valid = bool(camera.verify_params() and np.isfinite(parameters).all()
                and not camera.has_bogus_params(mapping_options.min_focal_length_ratio,
                                               mapping_options.max_focal_length_ratio,
                                               mapping_options.max_extra_param))
            cameras.append({'camera_id': int(camera_id), 'model': camera.model.name,
                'width': int(camera.width), 'height': int(camera.height), 'params': _jsonable(parameters),
                'params_info': camera.params_info, 'numerically_valid': valid,
                'focal_length_ratio': float(camera.mean_focal_length() / max(camera.width, camera.height)),
                'focal_change_from_heuristic_ratio': float(camera.mean_focal_length() /
                    (SFM_POLICY['focal_length_factor'] * max(camera.width, camera.height))),
                'calibration_status': 'self_estimated_from_uncalibrated_heuristic'})
        point_ids = sorted(reconstruction.points3D)
        display_limit = SFM_POLICY['display_points_per_model']
        if len(point_ids) > display_limit:
            point_ids = [point_ids[i] for i in np.linspace(0, len(point_ids) - 1, display_limit).astype(int)]
        display_points = [{'point3D_id': int(point_id), 'xyz': _jsonable(reconstruction.point3D(point_id).xyz),
            'track_length': reconstruction.point3D(point_id).track.length(),
            'fitted_error_px': _jsonable(float(reconstruction.point3D(point_id).error))} for point_id in point_ids]
        models.append({'model_id': int(model_id), 'path': f'sparse/{model_id}',
            'internally_consistent': bool(reconstruction.is_valid()),
            'registered_image_count': len(frames), 'registered_frame_ids': sorted(f['frame_id'] for f in frames),
            'point3D_count': int(reconstruction.num_points3D()), 'cameras': cameras,
            'display_points': display_points,
            'display_point_selection': 'At most 10000 evenly spaced sorted point IDs; display only, no fitting or diagnostic subsampling.',
            'frames': sorted(frames, key=lambda f: f['frame_id']),
            'track_length': _distribution(lengths), 'fitted_reprojection_error_px': _distribution(errors),
            'invalid_or_nonpositive_depth_observations': behind,
            'sampled_max_triangulation_angle_degrees': _distribution(angles),
            'triangulation_sampling': 'Maximum pair angle among at most 32 evenly spaced image IDs per track; a lower bound on the full-track maximum when sampled.'})
    return _jsonable({'models': models, 'submitted_image_count': len(records),
        'registered_unique_image_count': len(registered_union),
        'registered_fraction': len(registered_union) / len(records) if records else 0.,
        'unregistered_frame_ids': sorted(set(r['frame_id'] for r in records) - registered_union)})


def run_sfm_baseline(args):
    started = time.monotonic()
    inputs = inspect_sfm_inputs(args.run, args.native_cache)
    output = Path(args.output).expanduser().resolve()
    cache = inputs['native_cache']
    if output.exists() or output == inputs['run'] or output.is_relative_to(cache) or cache.is_relative_to(output):
        raise ValueError('SfM output must be a new directory outside the native cache.')
    vocab_tree = Path(args.vocab_tree).expanduser().resolve()
    if not vocab_tree.is_file() or sha256(vocab_tree) != VOCAB_TREE_SHA256:
        raise ValueError('Provide the pinned official SIFT vocabulary tree with its expected SHA256.')
    p = _runtime()
    calibration_path = getattr(args, 'camera_calibration', None)
    calibration = _camera_calibration(calibration_path, inputs['nodes']) if calibration_path is not None else None
    options = _options(p, inputs['nodes'], output, vocab_tree, args.threads,
                       None if calibration is None else calibration['camera'])
    source_hashes = {str(path): sha256(path) for path in sorted(Path(__file__).parent.glob('*.py'))}
    frozen_hashes = {**inputs['input_sha256'], **source_hashes, str(vocab_tree): VOCAB_TREE_SHA256}
    policy = {'schema_version': 1, 'policy': dict(SFM_POLICY), 'pycolmap_version': p.__version__,
        'python_version': platform.python_version(), 'numpy_version': np.__version__, 'opencv_version': cv2.__version__,
        'options': _snapshot_options(options), 'preprocessing': inputs['preprocessing'],
        'input_sha256': inputs['input_sha256'], 'algorithm_source_sha256': source_hashes,
        'vocabulary': {'path': str(vocab_tree), 'url': VOCAB_TREE_URL, 'sha256': VOCAB_TREE_SHA256},
        'source_video_redecoded': False, 'old_features_or_geometry_imported': False, 'changes_approval': False}
    if calibration is not None:
        frozen_hashes[calibration['path']] = calibration['sha256']
        _verify_hashes({calibration['path']: calibration['sha256']})
        policy['fixed_camera_calibration'] = calibration
        policy['policy']['calibration'] = 'Fixed SIMPLE_RADIAL intrinsics supplied in native COLMAP coordinates.'
    policy['fingerprint_sha256'] = hashlib.sha256(_canonical(policy)).hexdigest()
    output.mkdir(parents=True)
    phase = 'prepare_native_images_and_masks'
    write_json(output / 'policy.json', policy)
    frozen_hashes[str(output / 'policy.json')] = sha256(output / 'policy.json')

    def progress(**values):
        record = {'phase': phase, 'elapsed_seconds': time.monotonic() - started, **values}
        write_json(output / 'progress.json', record)
        print(json.dumps(record), flush=True)

    try:
        for folder in ('images', 'masks', 'sparse'):
            (output / folder).mkdir()
        cv2.setNumThreads(args.threads)
        frame_cache = FrameCache(cache, inputs['preprocessing'], inputs['boxes'])
        records = []
        for number, node in enumerate(inputs['nodes'], 1):
            fid = node['frame_id']
            prepared = frame_cache.prepared(fid)
            if prepared['matching'].shape != (node['height'], node['width']):
                raise ValueError('Decoded cache dimensions differ from approved native dimensions.')
            name = f'frame_{fid:012d}.png'
            image_path, mask_path = output / 'images' / name, output / 'masks' / (name + '.png')
            if not cv2.imwrite(str(image_path), prepared['matching']) or not cv2.imwrite(str(mask_path), prepared['valid_mask']):
                raise OSError('Could not write native matching raster or mask.')
            frozen_hashes[str(image_path)], frozen_hashes[str(mask_path)] = sha256(image_path), sha256(mask_path)
            records.append({'frame_id': fid, 'relative_seconds': node.get('relative_seconds'),
                'timestamp_seconds': node['timestamp_seconds'], 'width': node['width'], 'height': node['height'],
                'image_name': name, 'native_source': str(cache / 'native' / f'frame_{fid:06d}.png'),
                'source_sha256': frozen_hashes[str(cache / 'native' / f'frame_{fid:06d}.png')],
                'matching_sha256': frozen_hashes[str(image_path)], 'mask_sha256': frozen_hashes[str(mask_path)],
                'valid_mask_fraction': float(np.count_nonzero(prepared['valid_mask']) / prepared['valid_mask'].size)})
            if number % 25 == 0 or number == len(inputs['nodes']):
                progress(completed=number, total=len(inputs['nodes']))
        write_json(output / 'images.json', records)
        _verify_hashes(frozen_hashes)
        p.set_random_seed(SFM_POLICY['seed'])
        phase = 'extract_colmap_features'
        progress()
        database_path = _extract(p, output, options, records)
        write_json(output / 'images.json', records)
        phase = 'sequential_and_vocabulary_matching'
        progress()
        p.match_sequential(database_path, matching_options=options['matching'],
            pairing_options=options['pairing'], verification_options=options['verification'], device=p.Device.cpu)
        database_summary = _database_summary(p, database_path, records)
        write_json(output / 'database_summary.json', database_summary)
        _verify_hashes(frozen_hashes)
        phase = 'incremental_mapping'
        progress()
        reconstructions = p.incremental_mapping(database_path, output / 'images', output / 'sparse', options=options['mapping'])
        phase = 'summarize_reconstructions'
        progress()
        for model_id, reconstruction in reconstructions.items():
            folder = output / 'sparse' / str(model_id)
            folder.mkdir(exist_ok=True)
            reconstruction.write(folder)
        diagnostics = summarize_reconstructions(reconstructions, records, options['mapping'])
        if calibration is not None:
            for model in diagnostics['models']:
                for camera in model['cameras']:
                    if not np.array_equal(camera['params'], calibration['camera']['params']):
                        raise ValueError('COLMAP changed the supplied fixed camera calibration.')
                    camera['calibration_status'] = 'fixed_from_input_calibration'
        write_json(output / 'models.json', diagnostics)
        _verify_hashes(frozen_hashes)
        summary = {'stage': 'sfm_baseline', 'status': 'reconstructed' if reconstructions else 'no_reconstruction',
            'approval_status': 'awaiting_review', 'changes_approval': False, 'policy_fingerprint_sha256': policy['fingerprint_sha256'],
            'elapsed_seconds': time.monotonic() - started, 'pycolmap_version': p.__version__,
            **{key: value for key, value in diagnostics.items() if key != 'models'},
            'model_count': len(diagnostics['models']), 'database': {key: value for key, value in database_summary.items() if key != 'pairs'},
            'models': [{key: value for key, value in model.items() if key not in ('frames', 'display_points')} for model in diagnostics['models']],
            'preservation': {'verified': True, 'source_video_redecoded': False, 'old_geometry_imported': False},
            'limitations': [
                ('Camera intrinsics are fixed to the supplied calibration. Pose and depth uncertainty remain under planar or weak-parallax motion.'
                 if calibration is not None else 'Thermal video only; unknown intrinsics are self-estimated and may be ambiguous under planar or weak-parallax motion.'),
                'Reprojection errors are fitted residuals, not independent or heldout 3D/map accuracy.',
                'The constant-camera-per-resolution assumption cannot detect zoom, focus changes or electronic stabilization.',
                'Components have independent arbitrary gauges and scales; no metric/geographic frame or forced merging is provided.',
                'Unregistered images retain no pose; no interpolation or fabricated geometry fills missing registrations.',
                'Native-resolution input does not recover detail absent from the encoded thermal video.',
                'A sparse SfM benchmark is not a final orthomosaic, terrain model or every-frame registration.']}
        write_json(output / 'summary.json', _jsonable(summary))
        phase = 'complete'
        progress(status=summary['status'], model_count=summary['model_count'])
        return summary
    except Exception as error:
        write_json(output / 'summary.json', {'stage': 'sfm_baseline', 'status': 'failed',
            'failed_phase': phase, 'error_type': type(error).__name__, 'error': str(error),
            'changes_approval': False, 'elapsed_seconds': time.monotonic() - started})
        raise
