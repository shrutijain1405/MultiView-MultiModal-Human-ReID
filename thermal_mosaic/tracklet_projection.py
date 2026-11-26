from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .io import sha256
from .map_queries import _canvas
from .plane_geometry import _plane_basis, image_to_plane


def _read(path):
    return json.loads(path.read_text())


def _inside(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'Missing or unsafe projection input: {name}.')
    return path


def _rows(path):
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError(f'Invalid JSON in {path.name} at line {number}.') from error
            if not isinstance(row, dict):
                raise ValueError(f'Expected a JSON object in {path.name} at line {number}.')
            yield row


def _remember(hashes, path, expected=None):
    actual = sha256(path)
    if expected is not None and actual != expected:
        raise ValueError(f'Input does not match recorded content: {path.name}.')
    hashes[str(path)] = actual


def _plane_inputs(root, model_id, policy, hashes):
    summary_path = _inside(root, 'summary.json')
    summary = _read(summary_path)
    matches = [model for model in summary['models'] if model['model_id'] == model_id]
    if len(matches) != 1:
        raise ValueError('Choose the saved plane containing the localization model.')
    model = matches[0]
    evidence = Path(model['evidence_directory'])
    plane_path = _inside(root, evidence / 'plane.json')
    render_path = _inside(root, evidence / 'render.json')
    map_path = _inside(root, Path(model['directory']) / model['render']['preview'])
    reference = policy['reference_inputs_sha256']
    for path in (summary_path, plane_path, render_path, map_path):
        expected = reference.get(str(path))
        if expected is None:
            raise ValueError('The supplied plane was not verified by the localization run.')
        _remember(hashes, path, expected)
    plane, render = _read(plane_path), _read(render_path)
    if plane != model['plane'] or render != model['render']:
        raise ValueError('The plane and render differ from their published model record.')
    if plane.get('valid') is not True or render.get('status') != 'rendered':
        raise ValueError('Tracklet projection requires an existing valid plane and map.')
    _plane_basis(plane)
    canvas = render['canvas']
    width, height, _, _ = _canvas(canvas)
    with Image.open(map_path) as image:
        if image.size != (width, height):
            raise ValueError('The saved map raster has different dimensions than its canvas.')
    return plane, canvas, map_path


def _observations(path, frames):
    by_frame, tracks = defaultdict(list), {}
    for row in _rows(path):
        frame_id, track_id = row['frame_id'], row['tracklet_id']
        if type(frame_id) is not int or not 1 <= frame_id <= len(frames):
            raise ValueError('A normalized observation references a frame outside the index.')
        frame = frames[frame_id - 1]
        if row['timestamp_seconds'] != frame['timestamp_seconds']:
            raise ValueError(f'Tracklet timestamp differs from the indexed timestamp at frame {frame_id}.')
        if not isinstance(track_id, str) or not track_id:
            raise ValueError('Each normalized observation needs its original tracklet ID.')
        box = np.asarray(row['bbox_xywh'], dtype=float)
        if (box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= 0)
                or not np.isfinite(box[:2] + box[2:]).all()):
            raise ValueError(f'Invalid native bounding box at frame {frame_id}.')
        by_frame[frame_id].append((track_id, box))
        if track_id not in tracks:
            tracks[track_id] = {'tracklet_id': track_id, 'total_observations': 0, 'observations': []}
        tracks[track_id]['total_observations'] += 1
    if any(len(items) != len({track_id for track_id, _ in items}) for items in by_frame.values()):
        raise ValueError('A tracklet contains repeated observations for a source frame.')
    return by_frame, tracks


def _project_frame(observations, pose, frame, camera, plane, canvas_geometry, tracks, rejected):
    if pose['status'] == 'rejected':
        rejected['unlocalized_frame'] += len(observations)
        return
    if not observations:
        return
    width, height, bounds, spacing = canvas_geometry
    boxes = np.asarray([box for _, box in observations])
    lower = np.maximum(boxes[:, :2], 0.)
    upper = np.minimum(boxes[:, :2] + boxes[:, 2:], [camera['width'], camera['height']])
    visible = (upper > lower).all(axis=1)
    rejected['box_outside_source'] += int((~visible).sum())
    if not visible.any():
        return
    cam_from_world = pose['world_to_camera']
    matrix = np.column_stack((cam_from_world['rotation'], cam_from_world['translation']))
    centers = lower[visible] + (upper[visible] - lower[visible]) * .5
    uv, valid = image_to_plane(centers, plane, camera, matrix)
    with np.errstate(invalid='ignore', over='ignore'):
        xy = (uv - bounds[:2]) / spacing
    inside = np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1) & (xy < [width, height]).all(axis=1)
    rejected['invalid_plane_intersection'] += int((~valid).sum())
    rejected['outside_mosaic'] += int((valid & ~inside).sum())
    for source_position, point in zip(np.flatnonzero(visible)[valid & inside], xy[valid & inside]):
        track_id, box = observations[source_position]
        series = tracks[track_id]['observations']
        frame_id = frame['frame_id']
        series.append({'frame_id': frame_id, 'timestamp_seconds': frame['timestamp_seconds'],
                       'relative_seconds': frame['relative_seconds'], 'bbox_xywh': box.tolist(),
                       'map_xy': point.tolist(), 'starts_segment': not series or series[-1]['frame_id'] + 1 != frame_id})


def project_tracklets(run: Path, localization: Path, plane: Path) -> dict:
    run, localization, plane = (Path(path).expanduser().resolve() for path in (run, localization, plane))
    hashes = {}
    index_path = _inside(run, 'frame_index.json')
    manifest_path = _inside(run, 'tracklets/manifest.json')
    policy_path = _inside(localization, 'policy.json')
    summary_path = _inside(localization, 'summary.json')
    for path in (manifest_path, policy_path, summary_path):
        _remember(hashes, path)
    manifest, policy, summary = (_read(path) for path in (manifest_path, policy_path, summary_path))
    if (manifest.get('status') != 'complete' or summary.get('status') != 'awaiting_review'
            or summary.get('fixed_reference_unchanged') is not True):
        raise ValueError('Tracklet projection requires completed tracklets and localization.')
    if manifest['frame_index_sha256'] != policy['frame_index_sha256']:
        raise ValueError('The tracklets and localization refer to different frame indexes.')
    _remember(hashes, index_path, policy['frame_index_sha256'])
    index = _read(index_path)
    frames = index['frames']
    model_id = policy['reference_model_id']
    camera = policy['camera']
    if (summary['model_id'] != model_id or len(frames) != index['frame_count']
            or summary['source_frames'] != len(frames)
            or any(camera[key] != index[key] for key in ('width', 'height'))):
        raise ValueError('The pose, model, and frame index metadata disagree.')
    for frame_id, frame in enumerate(frames, 1):
        if (frame['frame_id'] != frame_id or not math.isfinite(frame['timestamp_seconds'])
                or any(frame[key] != camera[key] for key in ('width', 'height'))
                or (frame_id > 1 and frame['timestamp_seconds'] <= frames[frame_id - 2]['timestamp_seconds'])):
            raise ValueError('The source frame index is inconsistent.')
    geometry, canvas, map_path = _plane_inputs(plane, model_id, policy, hashes)
    canvas_geometry = _canvas(canvas)
    source = _inside(run / 'tracklets', manifest['observations'])
    poses = _inside(localization, 'poses.jsonl')
    _remember(hashes, source, manifest['observations_sha256'])
    _remember(hashes, poses, summary['poses_sha256'])
    by_frame, tracks = _observations(source, frames)
    pose_counts, rejected = Counter(), Counter()
    localized = 0
    for pose, frame in zip(_rows(poses), frames, strict=True):
        frame_id = frame['frame_id']
        status = pose['status']
        if (status not in ('fixed', 'accepted', 'rejected') or pose['model_id'] != model_id
                or any(pose[key] != frame[key] for key in ('frame_id', 'timestamp_seconds', 'pts_ticks', 'relative_seconds'))
                or (pose.get('world_to_camera') is None) != (status == 'rejected')):
            raise ValueError(f'Pose does not match the source frame or saved model at frame {frame_id}.')
        pose_counts[status] += 1
        observations = by_frame.get(frame_id, ())
        if status != 'rejected':
            localized += len(observations)
        _project_frame(observations, pose, frame, camera, geometry, canvas_geometry, tracks, rejected)
    if dict(pose_counts) != {key: count for key, count in summary['counts'].items() if count}:
        raise ValueError('The localization summaries and pose counts differ.')
    projected = sum(len(track['observations']) for track in tracks.values())
    total = sum(track['total_observations'] for track in tracks.values())
    projected_tracks = sum(bool(track['observations']) for track in tracks.values())
    if projected + sum(rejected.values()) != total:
        raise ValueError('Projection failed to account for every source observation.')
    for path, digest in hashes.items():
        if sha256(Path(path)) != digest:
            raise ValueError(f'Tracklet projection input changed during processing: {path}.')
    return {'tracks': [tracks[track_id] for track_id in sorted(tracks)], 'map_path': map_path,
            'canvas': canvas, 'model_id': model_id, 'index': index, 'input_hashes': hashes,
            'rejection_reasons': {reason: rejected[reason] for reason in sorted(rejected) if rejected[reason]},
            'counts': {'source_observations': total, 'localized_observations': localized,
                       'projected_observations': projected, 'source_tracklets': len(tracks),
                       'projected_tracklets': projected_tracks, 'unmapped_tracklets': len(tracks) - projected_tracks}}
