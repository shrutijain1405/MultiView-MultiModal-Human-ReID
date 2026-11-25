from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import math
from numbers import Integral

import numpy as np

from . import plane_geometry as geometry


MAP_QUERY_POLICY = {
    'name': 'fixed_registered_frame_plane_queries_v1',
    'map_coordinates': 'Raster corner coordinates: pixel (i,j) center is (i+0.5,j+0.5); plane UV equals bounds minimum plus map XY times plane spacing.',
    'native_point_coordinates': 'OpenCV pixel-center coordinates: the first pixel center is (0,0). Add 0.5 before calling COLMAP camera geometry.',
    'native_box_coordinates': 'XYWH raster edge coordinates; clip the box to [0,width] x [0,height] before projecting its perimeter. Preserve the original box separately.',
    'box_samples_per_edge': 9,
    'box_sampling': 'Nine equally spaced samples including both endpoints of each edge, with duplicate corners removed: 32 ordered perimeter locations.',
    'ranking': 'Selected source frame first, then increasing normalized distance from the image center, then increasing frame ID. Mask exclusions do not remove geometric hits.',
    'mapping_mask_rule': 'Every floor/ceil native pixel supporting bilinear interpolation must be valid in the unchanged uint8 binary mask. Per-query checks validate mask type/shape and sampled values; callers verify whole-mask binary provenance at loading. Missing masks remain unknown.',
    'visibility': 'Registered frames only, using the central injective camera branch, positive-depth projection, and half-open native raster support in COLMAP corner coordinates.',
    'occlusion': 'Geometric image coverage only; no depth-map or occlusion test establishes that the corresponding surface is visible.',
    'scope': 'Queries use the saved provisional plane and registered cameras. They do not localize unregistered video frames or establish a three-dimensional object position.',
}


def _positive_id(value, name):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise ValueError(f'{name} must be a positive integer.')
    return int(value)


def _camera(camera):
    width = _positive_id(camera.get('width'), 'Camera width')
    height = _positive_id(camera.get('height'), 'Camera height')
    return width, height


def _canvas(canvas):
    width = _positive_id(canvas.get('width'), 'Canvas width')
    height = _positive_id(canvas.get('height'), 'Canvas height')
    bounds = np.asarray(canvas.get('bounds_uv'), dtype=float)
    try:
        spacing = float(canvas['plane_units_per_pixel'])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('Canvas spacing must be finite and positive.') from error
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError('Canvas spacing must be finite and positive.')
    if bounds.shape != (4,) or not np.isfinite(bounds).all():
        raise ValueError('Canvas bounds must have four finite values.')
    span = bounds[2:] - bounds[:2]
    if not np.isfinite(span).all() or np.any(span <= 0):
        raise ValueError('Canvas bounds must have positive finite extent.')
    ratio = span / spacing
    if not np.isfinite(ratio).all() or np.any(ratio > np.array([width, height]) + 1e-9) or np.any(ratio <= np.array([width, height]) - 1 - 1e-9):
        raise ValueError('Canvas dimensions, bounds, and plane spacing disagree.')
    return width, height, bounds, spacing


def _point_array(values, name):
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f'{name} must have shape N x 2.')
    return array


def _json_points(values, valid=None):
    values = np.asarray(values, dtype=float)
    if valid is None:
        valid = np.isfinite(values).all(axis=1)
    return [[float(x) for x in row] if ok else [None] * values.shape[1]
            for row, ok in zip(values, valid)]


def _inside(points, width, height):
    return np.isfinite(points).all(axis=1) & (points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)


def _model(model):
    cameras, frames = {}, {}
    for camera in model['cameras']:
        cid = _positive_id(camera.get('camera_id'), 'Camera ID')
        if cid in cameras:
            raise ValueError('Camera IDs must be unique.')
        _camera(camera)
        cameras[cid] = camera
    for frame in model['frames']:
        fid = _positive_id(frame.get('frame_id'), 'Frame ID')
        cid = _positive_id(frame.get('camera_id'), 'Frame camera ID')
        if fid in frames or cid not in cameras:
            raise ValueError('Frame IDs must be unique and reference an existing camera.')
        geometry._camera_pose(cameras[cid], frame['cam_from_world'])
        seconds = frame.get('relative_seconds')
        if seconds is not None and (isinstance(seconds, bool) or not isinstance(seconds, (int, float, np.integer, np.floating)) or not np.isfinite(seconds)):
            raise ValueError('Frame relative_seconds must be finite or unavailable.')
        frames[fid] = frame
    return frames, cameras


def _masks(masks, frames, cameras):
    if masks is None:
        return {}
    if not isinstance(masks, Mapping):
        raise ValueError('Masks must be a frame-ID to uint8 binary-array mapping.')
    for fid, mask in masks.items():
        fid = _positive_id(fid, 'Mask frame ID')
        if fid not in frames:
            raise ValueError('Each supplied mask must reference a registered frame in this model.')
        camera = cameras[frames[fid]['camera_id']]
        width, height = _camera(camera)
        if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.shape != (height, width):
            raise ValueError('Every mask must be a native-dimension uint8 binary array.')
    return masks


def _mapping_mask(native_xy, width, height, mask):
    supported = bool(np.isfinite(native_xy).all() and np.all(native_xy >= 0) and np.all(native_xy <= [width - 1, height - 1]))
    if mask is None:
        return 'unknown', None, supported
    if not supported:
        return 'outside_native_interpolation_support', False, False
    location = np.asarray(native_xy, dtype=np.float32)
    low, high = np.floor(location).astype(int), np.ceil(location).astype(int)
    values = [int(mask[y, x]) for y, x in ((low[1], low[0]), (low[1], high[0]), (high[1], low[0]), (high[1], high[0]))]
    if any(value not in (0, 255) for value in values):
        raise ValueError('Sampled mask pixels must be 0 or 255.')
    valid = all(value == 255 for value in values)
    return ('valid_for_mapping' if valid else 'excluded_by_mask'), valid, True


def query_map_point(map_xy, model, plane, canvas, *, masks=None, source_frame_id=None):
    width, height, bounds, spacing = _canvas(canvas)
    point = np.asarray(map_xy, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError('map_xy must contain two finite raster corner coordinates.')
    origin, u, v, _ = geometry._plane_basis(plane)
    frames, cameras = _model(model)
    masks = _masks(masks, frames, cameras)
    if isinstance(source_frame_id, Integral) and not isinstance(source_frame_id, bool) and source_frame_id == 0:
        source_frame_id = None
    if source_frame_id is not None:
        source_frame_id = _positive_id(source_frame_id, 'Source frame ID')
        if source_frame_id not in frames:
            raise ValueError('Source frame ID must reference a registered frame.')
    uv = bounds[:2] + point * spacing
    world = origin + uv[0] * u + uv[1] * v
    inside_canvas = bool(_inside(point[None], width, height)[0])
    supported_extent = bool(np.all(uv >= bounds[:2]) and np.all(uv <= bounds[2:]))
    supported_plane = bool(plane.get('valid', True))
    result = {'status': 'queried', 'map_xy': point.tolist(), 'plane_uv': uv.tolist(),
              'plane_world': world.tolist() if supported_plane and np.isfinite(world).all() else None,
              'inside_canvas': inside_canvas, 'inside_supported_extent': supported_extent,
              'source_frame_id': source_frame_id, 'frames': [], 'excluded_frames': [],
              'registered_frame_count': len(frames), 'evaluated_frame_count': 0,
              'geometric_hit_count': 0, 'mask_counts': {}, 'policy': dict(MAP_QUERY_POLICY)}
    if not supported_plane:
        result['status'] = 'unsupported_plane'
        return result
    if not inside_canvas:
        result['status'] = 'outside_canvas'
        return result
    if not np.isfinite(world).all():
        raise ValueError('The map point does not produce a finite plane location.')
    for fid, frame in sorted(frames.items()):
        camera = cameras[frame['camera_id']]
        cw, ch = _camera(camera)
        xy, valid = geometry.project_world(world[None], camera, frame['cam_from_world'])
        result['evaluated_frame_count'] += 1
        if not valid[0]:
            result['excluded_frames'].append({'frame_id': fid, 'reason': 'invalid_camera_projection'})
            continue
        if not _inside(xy, cw, ch)[0]:
            result['excluded_frames'].append({'frame_id': fid, 'reason': 'outside_native_raster'})
            continue
        native = xy[0] - .5
        mask_status, mask_valid, interpolation_supported = _mapping_mask(native, cw, ch, masks.get(fid))
        radius = float(np.linalg.norm((xy[0] - [cw / 2., ch / 2.]) / [cw / 2., ch / 2.]))
        seconds = frame.get('relative_seconds')
        result['frames'].append({'frame_id': fid, 'camera_id': int(frame['camera_id']),
            'relative_seconds': float(seconds) if seconds is not None else None,
            'native_xy': native.tolist(), 'colmap_xy': xy[0].tolist(),
            'geometric_visibility': True, 'source_first': fid == source_frame_id,
            'normalized_center_radius': radius, 'mask_status': mask_status,
            'mapping_mask_valid': mask_valid, 'interpolation_support_valid': interpolation_supported,
            'mapping_sample_valid': False if not interpolation_supported else mask_valid,
            'reason': None if mask_status == 'valid_for_mapping' else mask_status})
    result['frames'].sort(key=lambda row: (not row['source_first'], row['normalized_center_radius'], row['frame_id']))
    for index, row in enumerate(result['frames'], 1):
        row['rank'] = index
    result['geometric_hit_count'] = len(result['frames'])
    result['mask_counts'] = dict(Counter(row['mask_status'] for row in result['frames']))
    return result


def native_pixels_to_map(native_xy, frame, camera, plane, canvas):
    width, height, bounds, spacing = _canvas(canvas)
    cw, ch = _camera(camera)
    native = _point_array(native_xy, 'native_xy')
    colmap = native + .5
    uv, valid = geometry.image_to_plane(colmap, plane, camera, frame['cam_from_world'])
    with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
        mapped = (uv - bounds[:2]) / spacing
    valid = valid & np.isfinite(mapped).all(axis=1)
    in_canvas = valid & _inside(mapped, width, height)
    in_native = _inside(colmap, cw, ch)
    supported = valid & np.all(uv >= bounds[:2], axis=1) & np.all(uv <= bounds[2:], axis=1)
    return {'native_xy': _json_points(native), 'map_xy': _json_points(mapped, valid),
            'plane_uv': _json_points(uv, valid), 'valid': valid.tolist(),
            'in_canvas': in_canvas.tolist(), 'in_native_frame': in_native.tolist(),
            'inside_supported_extent': supported.tolist(),
            'reason': [None if ok and inside else 'outside_canvas' if ok else 'invalid_ray_plane_intersection'
                       for ok, inside in zip(valid, in_canvas)],
            'policy': dict(MAP_QUERY_POLICY)}


def _segments(points, valid):
    if not len(points) or not np.any(valid):
        return []
    if np.all(valid):
        return [[*points, points[0]]]
    first_invalid = int(np.flatnonzero(~valid)[0])
    order = [(first_invalid + 1 + offset) % len(points) for offset in range(len(points))]
    result, segment = [], []
    for index in order:
        if valid[index]:
            segment.append(points[index])
        elif segment:
            result.append(segment)
            segment = []
    if segment:
        result.append(segment)
    return result


def project_box_to_map(box_xywh, frame, camera, plane, canvas):
    _canvas(canvas)
    width, height = _camera(camera)
    geometry._camera_pose(camera, frame['cam_from_world'])
    geometry._plane_basis(plane)
    box = np.asarray(box_xywh, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= 0):
        raise ValueError('box_xywh must contain finite XYWH values with positive width and height.')
    high = box[:2] + box[2:]
    if not np.isfinite(high).all():
        raise ValueError('Box endpoints must be finite.')
    lower = np.maximum(box[:2], [0., 0.])
    upper = np.minimum(high, [width, height])
    base = {'status': 'no_native_overlap', 'original_box_xywh': box.tolist(),
            'clipped_box_xywh': None, 'was_clipped': True, 'polygon_map': None,
            'segments_map': [], 'perimeter_native_xy': [], 'perimeter_map_xy': [],
            'valid': [], 'in_canvas': [], 'valid_sample_count': 0, 'sample_count': 0,
            'policy': dict(MAP_QUERY_POLICY),
            'interpretation': 'A distortion-aware projection of an image box outline onto the provisional plane, not a reconstructed object footprint or 3D object position.'}
    if np.any(upper <= lower):
        return base
    clipped = np.r_[lower, upper - lower]
    corners = np.array([lower, [upper[0], lower[1]], upper, [lower[0], upper[1]]])
    fractions = np.linspace(0., 1., MAP_QUERY_POLICY['box_samples_per_edge'])[:-1]
    edge_points = np.concatenate([corners[index] + fractions[:, None] * (corners[(index + 1) % 4] - corners[index]) for index in range(4)])
    native = edge_points - .5
    projection = native_pixels_to_map(native, frame, camera, plane, canvas)
    valid = np.asarray(projection['valid'], dtype=bool)
    points = projection['map_xy']
    base.update(status='projected' if valid.all() else 'partial_projection' if valid.any() else 'no_valid_projection',
                clipped_box_xywh=clipped.tolist(), was_clipped=not np.array_equal(box, clipped),
                polygon_map=points if valid.all() else None, segments_map=_segments(points, valid),
                perimeter_native_xy=native.tolist(), perimeter_map_xy=points, valid=valid.tolist(),
                in_canvas=projection['in_canvas'], valid_sample_count=int(valid.sum()), sample_count=len(valid))
    return base
