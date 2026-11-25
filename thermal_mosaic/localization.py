from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
import json
import math
import multiprocessing
from pathlib import Path
from shutil import copy2
import time

import cv2
import numpy as np

from .frame_pose import POSE_POLICY, estimate_frame_pose
from .io import sha256, verify_identity, write_json
from .localization_reference import load_localization_reference, verify_localization_reference
from .localization_review import write_localization_review
from .plane_geometry import image_to_plane
from .processing import preprocess
from .tracking_core import DEFAULT_CONFIG
from .tracking_video import iter_tracking_frames


LOCALIZATION_POLICY = {
    'name': 'fixed_colmap_landmark_localization_v1',
    'max_anchor_seconds': DEFAULT_CONFIG['max_interval'],
    'anchors': 'Nearest earlier and later registered frames, within the time bound. Exclude a validation query itself.',
    'max_anchor_landmarks': 1200,
    'anchor_landmark_grid': (6, 8),
    'lk_window_fraction': DEFAULT_CONFIG['lk_window_fraction'],
    'lk_pyramid_levels': DEFAULT_CONFIG['lk_pyramid_levels'],
    'forward_backward_fraction': DEFAULT_CONFIG['forward_backward_fraction'],
    'cross_anchor_match_distance_fraction': DEFAULT_CONFIG['ransac_fraction'],
    'alternate_rotation_limit_degrees': 5.0,
    'alternate_center_distance_depth_fraction': 0.06,
    'max_validation_keyframes': 48,
    'timeline_preview_count': 12,
    'rejected_preview_count': 4,
    'pose': POSE_POLICY,
}


def _mask_centers(xy, mask):
    height, width = mask.shape
    inside = np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1) & (xy < [width, height]).all(axis=1)
    pixels = np.floor(xy[inside]).astype(int)
    inside[inside] = mask[pixels[:, 1], pixels[:, 0]] != 0
    return inside


def _balanced_indices(xy, point_ids, width, height):
    maximum = LOCALIZATION_POLICY['max_anchor_landmarks']
    if len(xy) <= maximum:
        return np.arange(len(xy))
    rows, cols = LOCALIZATION_POLICY['anchor_landmark_grid']
    columns = np.clip(np.floor(xy[:, 0] * cols / width), 0, cols - 1).astype(int)
    lines = np.clip(np.floor(xy[:, 1] * rows / height), 0, rows - 1).astype(int)
    cells = lines * cols + columns
    order = np.argsort(point_ids, kind='stable')
    groups = [deque(order[cells[order] == cell]) for cell in range(rows * cols)]
    selected = []
    while len(selected) < maximum:
        for group in groups:
            if group:
                selected.append(group.popleft())
                if len(selected) == maximum:
                    break
    return np.array(selected)


def _empty_matches():
    return {'xy': np.empty((0, 2)), 'xyz': np.empty((0, 3)), 'point_ids': np.empty(0, dtype=np.int64),
            'scores': np.empty(0)}


def _flow_matches(anchor, target, diagonal):
    if not len(anchor['xy']):
        return _empty_matches()
    a, b = anchor['image'], target['matching']
    window = max(5, round(min(a.shape) * LOCALIZATION_POLICY['lk_window_fraction']) | 1)
    options = {'winSize': (window, window), 'maxLevel': LOCALIZATION_POLICY['lk_pyramid_levels'],
               'criteria': (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)}
    source = np.ascontiguousarray(anchor['xy'] - 0.5, dtype=np.float32)
    forward, status, _ = cv2.calcOpticalFlowPyrLK(a, b, source, None, **options)
    if forward is None or status is None:
        return _empty_matches()
    forward = forward.reshape(-1, 2)
    indices = np.flatnonzero(status.ravel().astype(bool) & _mask_centers(forward + 0.5, target['valid_mask']))
    if not len(indices):
        return _empty_matches()
    points = forward[indices]
    reverse, status, _ = cv2.calcOpticalFlowPyrLK(b, a, points, None, **options)
    if reverse is None or status is None:
        return _empty_matches()
    distance = np.linalg.norm(reverse.reshape(-1, 2) - source[indices], axis=1)
    good = (status.ravel().astype(bool) & _mask_centers(reverse.reshape(-1, 2) + 0.5, anchor['mask'])
            & (distance <= diagonal * LOCALIZATION_POLICY['forward_backward_fraction']))
    return {'xy': points[good].astype(float) + 0.5, 'xyz': anchor['xyz'][indices[good]],
            'point_ids': anchor['point_ids'][indices[good]], 'scores': distance[good]}


def _merge_matches(candidates, diagonal):
    if len(candidates) == 1:
        return candidates[0], 0
    first, second = candidates
    a, b = first['point_ids'], second['point_ids']
    ids, ia, ib = np.intersect1d(a, b, assume_unique=True, return_indices=True)
    distance = np.linalg.norm(first['xy'][ia] - second['xy'][ib], axis=1)
    agreement = distance <= diagonal * LOCALIZATION_POLICY['cross_anchor_match_distance_fraction']
    choose_first = first['scores'][ia] <= second['scores'][ib]
    use_a, use_b = np.ones(len(a), dtype=bool), np.ones(len(b), dtype=bool)
    use_a[ia] = agreement & choose_first
    use_b[ib] = agreement & ~choose_first
    return ({key: np.concatenate((first[key][use_a], second[key][use_b])) for key in first},
            int(len(ids) - np.count_nonzero(agreement)))


def _rotation_difference(first, second):
    trace = np.trace(np.asarray(first) @ np.asarray(second).T)
    return float(np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1))))


class FrameLocalizer:
    def __init__(self, reference):
        self.reference = reference
        self.ids = sorted(reference['keyframes'])
        self.times = [reference['keyframes'][fid]['timestamp_seconds'] for fid in self.ids]
        self.camera = reference['camera']
        self.diagonal = math.hypot(self.camera.width, self.camera.height)
        self.selection = reference['preprocessing']
        self.preprocess_options = {name: self.selection['config'][name] for name in (
            'clip_limit', 'tile_grid', 'gaussian_sigma', 'border_fraction', 'box_padding_fraction',
            'chroma_threshold', 'chroma_padding_fraction') if name in self.selection['config']}
        self.anchor = lru_cache(maxsize=16)(self._load_anchor)
        self.fallback = None
        if reference['database_path'] is not None:
            from .localization_descriptors import DescriptorFallback

            options = json.loads((reference['sfm_dir'] / 'policy.json').read_text())['options']['extraction']
            self.fallback = DescriptorFallback(reference['database_path'], options)

    def _load_anchor(self, fid):
        frame = self.reference['keyframes'][fid]
        image = cv2.imread(str(frame['matching_path']), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        mask = cv2.imread(str(frame['mask_path']), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None or mask is None or mask.shape != image.shape or image.shape != (self.camera.height, self.camera.width):
            raise ValueError(f'Keyframe {fid} matching raster or approved mask cannot be read.')
        valid = np.flatnonzero(_mask_centers(frame['xy'], mask))
        keep = valid[_balanced_indices(frame['xy'][valid], frame['point_ids'][valid], self.camera.width, self.camera.height)]
        return {'image': image, 'mask': mask, **{key: frame[key][keep] for key in ('xy', 'xyz', 'point_ids')}}

    def nearby(self, timestamp):
        before = bisect_left(self.times, timestamp) - 1
        after = bisect_right(self.times, timestamp)
        return [self.ids[position] for position in (before, after)
                if 0 <= position < len(self.ids)
                and abs(self.times[position] - timestamp) <= LOCALIZATION_POLICY['max_anchor_seconds']]

    def _fit(self, candidates, fid):
        combined, conflicts = _merge_matches(candidates, self.diagonal)
        result = self._estimate(combined, fid)
        if not result['accepted'] and len(candidates) == 2 and all(len(candidate['xy']) for candidate in candidates):
            alternatives = [(self._estimate(candidate, fid), candidate) for candidate in candidates]
            good = [(pose, matches) for pose, matches in alternatives if pose['accepted']]
            if len(good) == 2:
                first, second = [item[0] for item in good]
                rotation = _rotation_difference(first['world_to_camera']['rotation'], second['world_to_camera']['rotation'])
                center_delta = np.linalg.norm(np.subtract(first['camera_center'], second['camera_center']))
                depth = min(float(np.median(np.linalg.norm(matches['xyz'] - pose['camera_center'], axis=1)))
                            for pose, matches in good)
                if (rotation > LOCALIZATION_POLICY['alternate_rotation_limit_degrees'] or
                        center_delta > LOCALIZATION_POLICY['alternate_center_distance_depth_fraction'] * depth):
                    result['reason'] = 'inconsistent_anchor_poses'
                    return result, combined, conflicts
            if good:
                result, combined = min(good, key=lambda item: (-item[0]['inlier_count'],
                                                               item[0]['reprojection_error_px']['median']))
        return result, combined, conflicts

    def _estimate(self, matches, fid):
        return estimate_frame_pose(self.camera, matches['xy'], matches['xyz'], matches['point_ids'], seed=fid % (2**31))

    def localize(self, frame, image):
        fid = frame['frame_id']
        anchors = self.nearby(frame['timestamp_seconds'])
        if not anchors:
            return {'status': 'rejected', 'reason': 'no_nearby_registered_anchor', 'anchors': [],
                    'camera_center': None, 'world_to_camera': None, 'inlier_count': 0}, _empty_matches()
        prepared = preprocess(image, self.selection['variant'], boxes=self.reference['boxes'].get(fid, ()),
                              **self.preprocess_options)
        candidates = [_flow_matches(self.anchor(anchor), prepared, self.diagonal) for anchor in anchors]
        result, matches, conflicts = self._fit(candidates, fid)
        attempts = [{'method': 'lk', 'matches_per_anchor': [len(item['xy']) for item in candidates],
                     'conflicting_duplicate_landmarks': conflicts, 'reason': result['reason']}]
        method = 'lk'
        if not result['accepted'] and self.fallback is not None:
            candidates = self.fallback(prepared, [self.reference['keyframes'][anchor] for anchor in anchors])
            recovered, proposed, conflicts = self._fit(candidates, fid)
            attempts.append({'method': 'sift', 'matches_per_anchor': [len(item['xy']) for item in candidates],
                             'conflicting_duplicate_landmarks': conflicts, 'reason': recovered['reason']})
            if recovered['accepted']:
                result, matches, method = recovered, proposed, 'sift'
        result.update(method=method, anchors=anchors, attempts=attempts)
        errors = result.get('reprojection_error_px')
        result['median_reprojection_error_px'] = errors['median'] if errors else None
        return result, matches


def _samples(values, count):
    return [values[int(i)] for i in np.linspace(0, len(values) - 1, min(len(values), count), dtype=int)]


def _validation(localizer, index, executor):
    reference = localizer.reference
    selected = _samples(localizer.ids, LOCALIZATION_POLICY['max_validation_keyframes'])

    def check(fid):
        fixed = reference['keyframes'][fid]
        image = cv2.imread(str(fixed['native_path']), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f'Missing verified native image for validation frame {fid}.')
        result, _ = localizer.localize(index['frames'][fid - 1], image)
        row = {'frame_id': fid, 'status': result['status'], 'reason': result['reason'], 'anchors': result['anchors'],
               'method': result.get('method'), 'inlier_count': result.get('inlier_count', 0)}
        if result['status'] == 'accepted':
            row['rotation_error_degrees'] = _rotation_difference(result['world_to_camera']['rotation'], fixed['cam_from_world'][:, :3])
            row['center_error_model_units'] = float(np.linalg.norm(result['camera_center'] - fixed['camera_center']))
            plane = reference['plane']
            if plane is not None:
                height = abs(float((fixed['camera_center'] - plane['origin']) @ np.asarray(plane['normal'])))
                if height > 0:
                    row['relative_center_error'] = row['center_error_model_units'] / height
        return row

    rows = list(executor.map(check, selected))
    summary = {'tested': len(rows), 'accepted': sum(row['status'] == 'accepted' for row in rows),
               'status': 'completed', 'rows': rows,
               'scope': 'Query frame excluded as a matching anchor; the frozen 3D model was not refit. Agreement with its existing poses is not independent ground truth.'}
    for key in ('relative_center_error', 'rotation_error_degrees', 'center_error_model_units'):
        values = [row[key] for row in rows if key in row]
        if values:
            summary['median_' + key], summary['p90_' + key] = np.percentile(values, [50, 90]).tolist()
    return summary


def _pose_payload(matrix):
    return {'rotation': matrix[:, :3].tolist(), 'translation': matrix[:, 3].tolist()}


def _map_center(record, reference):
    if record['world_to_camera'] is None or reference['plane'] is None:
        return
    camera, pose = reference['camera_record'], record['world_to_camera']
    matrix = np.column_stack((pose['rotation'], pose['translation']))
    center = [[camera['width'] / 2, camera['height'] / 2]]
    uv, valid = image_to_plane(center, reference['plane'], camera, matrix)
    if valid[0]:
        canvas = reference['render']['canvas']
        point = (uv[0] - canvas['bounds_uv'][:2]) / canvas['plane_units_per_pixel']
        record['plane_uv_center'] = uv[0].tolist()
        record['map_xy'] = point.tolist()


def _write_preview(output, frame_id, image, record, matches):
    target = output / 'samples'
    target.mkdir(exist_ok=True)
    original = target / f'{frame_id:09d}.png'
    overlay = target / f'{frame_id:09d}_evidence.png'
    annotated = image.copy()
    inliers = set(record.get('inlier_point_ids', ()))
    for point, identifier in zip(matches['xy'], matches['point_ids']):
        xy = tuple(np.rint(point - 0.5).astype(int))
        color = (99, 230, 137) if identifier in inliers else (97, 120, 238)
        cv2.circle(annotated, xy, 3, color, 1, cv2.LINE_AA)
    if not cv2.imwrite(str(original), image) or not cv2.imwrite(str(overlay), annotated):
        raise OSError('Could not save frame evidence images.')
    write_json(target / f'{frame_id:09d}_evidence.json', {'xy_colmap': matches['xy'].tolist(),
                   'point_ids': matches['point_ids'].tolist(), 'inlier_point_ids': sorted(inliers)})
    events = [f'{len(inliers)} retained landmark matches (green), other proposed matches (red).'] if len(matches['xy']) else []
    return {'frame_id': frame_id, 'original': str(original.relative_to(output)),
            'annotated': str(overlay.relative_to(output)), 'events': events}


def _solve_frame(localizer, frame, image, preview=True):
    reference = localizer.reference
    fid = frame['frame_id']
    if fid in reference['keyframes']:
        keyframe = reference['keyframes'][fid]
        result = {'status': 'fixed', 'reason': None, 'method': 'colmap_reference',
                  'world_to_camera': _pose_payload(keyframe['cam_from_world']),
                  'camera_center': keyframe['camera_center'].tolist()}
        matches = _empty_matches()
    else:
        result, matches = localizer.localize(frame, image)
    record = {**{key: frame[key] for key in ('frame_id', 'timestamp_seconds', 'pts_ticks', 'relative_seconds')},
              'model_id': reference['model_id'], **result}
    _map_center(record, reference)
    return record, matches if preview or record['status'] == 'rejected' else _empty_matches()


_WORKER_LOCALIZER = None


def _initialize_worker(reference):
    from pycolmap import Camera

    global _WORKER_LOCALIZER
    cv2.setNumThreads(1)
    _WORKER_LOCALIZER = FrameLocalizer({**reference, 'camera': Camera(reference['camera_record']['pycolmap'])})


def _solve_in_worker(frame, image, preview):
    return _solve_frame(_WORKER_LOCALIZER, frame, image, preview)


def _worker_reference(reference):
    return {**{key: reference[key] for key in ('model_id', 'keyframes', 'preprocessing', 'boxes', 'plane',
                                              'render', 'database_path', 'sfm_dir')},
            'camera_record': {**reference['camera_record'], 'pycolmap': reference['camera'].todict()}}


def _frame_output(args, index, localizer, output, executor, *, processes=False):
    frames = index['frames']
    previews, rows = [], []
    sample_ids = {frame['frame_id'] for frame in _samples(frames, LOCALIZATION_POLICY['timeline_preview_count'])}
    rejected_samples = 0
    counts, methods, reasons = Counter(), Counter(), Counter()
    started = time.monotonic()

    def publish(future, image, stream):
        nonlocal rejected_samples
        record, matches = future.result()
        fid, status = record['frame_id'], record['status']
        counts[status] += 1
        if status == 'accepted':
            methods[record['method']] += 1
        if status == 'rejected':
            reasons[record['reason']] += 1
        if fid in sample_ids or (status == 'rejected' and rejected_samples < LOCALIZATION_POLICY['rejected_preview_count']):
            previews.append(_write_preview(output, fid, image, record, matches))
            if status == 'rejected' and fid not in sample_ids:
                rejected_samples += 1
        rows.append({key: record[key] for key in ('frame_id', 'timestamp_seconds', 'status', 'reason', 'camera_center',
                                                'map_xy', 'inlier_count', 'median_reprojection_error_px') if key in record})
        stream.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')
        if fid % 500 == 0 or fid == len(frames):
            progress = {'frames': fid, 'total': len(frames), 'counts': dict(counts),
                        'elapsed_seconds': round(time.monotonic() - started, 2)}
            write_json(output / 'progress.json', progress)
            print(json.dumps(progress), flush=True)

    pending = deque()
    log = output / 'decode.log'
    with closing(iter_tracking_frames(index, frames, log, args.ffmpeg, min(args.threads, 4))) as decoded, \
            (output / 'poses.jsonl.pending').open('x', encoding='utf-8') as stream:
        for frame, image in decoded:
            preview = frame['frame_id'] in sample_ids
            future = (executor.submit(_solve_in_worker, frame, image, preview) if processes else
                      executor.submit(_solve_frame, localizer, frame, image, preview))
            pending.append((future, image))
            if len(pending) >= args.threads * 2:
                future, source = pending.popleft()
                publish(future, source, stream)
        while pending:
            future, source = pending.popleft()
            publish(future, source, stream)
    if len(rows) != len(frames):
        raise ValueError('Localization did not produce a status for every indexed frame.')
    return rows, previews, {'counts': dict(counts), 'methods': dict(methods), 'rejection_reasons': dict(reasons)}


def run_localization(args):
    run = args.run.expanduser().resolve()
    index_path = run / 'frame_index.json'
    index = json.loads(index_path.read_text())
    index_hash = sha256(index_path)
    output = args.output.expanduser().resolve()
    sfm = args.sfm.expanduser().resolve()
    frozen_roots = [sfm, *(path.expanduser().resolve() for path in (args.native_cache, args.plane) if path is not None)]
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in frozen_roots):
        raise ValueError('Localization output must be separate from the saved reconstruction and its evidence.')
    if output.exists():
        raise ValueError('Choose a new localization output directory.')
    print('Verifying the fixed reconstruction and source timeline...', flush=True)
    verify_identity(index['source_identity'])
    reference = load_localization_reference(sfm, index, reference_run=args.reference_run, native_cache=args.native_cache,
                                            plane_dir=args.plane, model_id=args.model_id, video_sha256=args.video_sha256)
    if output.is_relative_to(reference['native_cache']) or reference['native_cache'].is_relative_to(output):
        raise ValueError('Localization output must be separate from the saved native keyframe cache.')
    from .localization_descriptors import DESCRIPTOR_POLICY

    localizer = FrameLocalizer(reference)
    output.mkdir(parents=True, exist_ok=False)
    modules = Path(__file__).parent
    names = ('localization.py', 'localization_reference.py', 'localization_descriptors.py', 'frame_pose.py',
             'localization_review.py', 'tracking_video.py', 'processing.py', 'plane_geometry.py')
    implementation = {name: sha256(modules / name) for name in names}
    policy = {'localization': LOCALIZATION_POLICY, 'descriptor_fallback': DESCRIPTOR_POLICY,
              'frame_index_sha256': index_hash, 'reference_model_id': reference['model_id'],
              'camera': reference['camera_record'], 'approved_preprocessing': reference['preprocessing'],
              'reference_inputs_sha256': reference['fingerprints'], 'source_video_sha256': args.video_sha256,
              'algorithm_sha256': implementation, 'cpu_workers': args.threads,
              'worker_start_method': 'spawn', 'opencv_version': cv2.__version__}
    write_json(output / 'policy.json', policy)
    cv2.setNumThreads(1)
    started = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=args.threads) as executor:
            validation = _validation(localizer, index, executor)
            write_json(output / 'validation.json', validation)
            print(json.dumps({'stage': 'held_out_keyframes', **{key: value for key, value in validation.items() if key != 'rows'}}),
                  flush=True)
        with ProcessPoolExecutor(max_workers=args.threads, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=_initialize_worker, initargs=(_worker_reference(reference),)) as executor:
            rows, previews, result = _frame_output(args, index, localizer, output, executor, processes=True)
        verify_identity(index['source_identity'])
        if sha256(index_path) != index_hash:
            raise ValueError('The source frame index changed during localization.')
        if any(sha256(modules / name) != digest for name, digest in implementation.items()):
            raise ValueError('Localization implementation changed during the run.')
        verify_localization_reference(reference)
        mosaic = reference['map_preview_path']
        if mosaic is not None:
            mosaic = Path(copy2(mosaic, output / 'reference-mosaic.png'))
        review = write_localization_review(output, index, rows, previews=previews, mosaic=mosaic,
                                           model_id=reference['model_id'], validation=validation)
        poses = output / 'poses.jsonl'
        (output / 'poses.jsonl.pending').rename(poses)
        write_json(output / 'summary.json', {'status': 'awaiting_review', 'source_frames': index['frame_count'],
                   'model_id': reference['model_id'], 'review': review.name, 'poses_sha256': sha256(poses),
                   'elapsed_seconds': time.monotonic() - started, 'fixed_reference_unchanged': True, **result})
        return review
    except Exception as error:
        write_json(output / 'failure.json', {'status': 'failed', 'error': str(error)})
        raise
