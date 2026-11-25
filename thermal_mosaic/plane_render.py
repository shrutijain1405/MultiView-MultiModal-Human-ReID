from __future__ import annotations

import math
from numbers import Integral
from pathlib import Path

import cv2
import numpy as np

from .io import sha256, write_json
from .plane_geometry import image_to_plane as _image_to_plane, plane_to_image as _plane_to_image

PLANE_RENDER_POLICY = {
    'name': 'fixed_native_single_source_plane_render_v1',
    'density_grid_side': 5,
    'footprint_grid_side': 33,
    'maximum_long_side': 4096,
    'maximum_pixels': 12000000,
    'row_chunk': 128,
    'maximum_pairs': 12,
    'maximum_pair_candidate_frames': 1024,
    'pairs_per_temporal_stratum': 6,
    'pair_maximum_long_side': 768,
    'detail_maximum_long_side': 768,
    'checkerboard_cell_pixels': 64,
    'edge_thresholds': [50, 150],
    'edge_validity_erosion_side': 3,
    'native_density_difference_pixels': 1.,
    'native_density': 'Median of frame medians of the largest singular value of the forward one-native-pixel ray-plane Jacobian on a fixed 5x5 grid.',
    'source_quality': 'Absolute viewing incidence divided by squared frame spacing relative to common median native spacing and by (1 + normalized image-center radius squared); exact ties use the lowest frame ID.',
    'overlap_selection': 'Positive sampled-footprint bounding-box intersection; split at median temporal separation; up to six farthest-point spatial/time representatives per stratum, deterministic frame-ID ties. Selection precedes reading image intensities.',
    'sampling': 'One bilinear sample from unchanged native color raster at COLMAP xy minus 0.5; require every floor/ceil interpolation-support pixel to be valid in the unchanged binary mask. This is stricter than matching feature-center exclusion.',
    'coordinates': 'Arbitrary plane coordinates and scale; rows increase with plane v. Pixel centers are bounds minimum plus (index + 0.5) times plane_units_per_pixel.',
    'limitations': ['The supported canvas is the recorded inlier bounding extent, not a certified ground boundary.', 'Sampled 33x33 frame footprint bounds can miss support between samples, especially near a horizon; coverage is limited to those bounds. Exact pixel projection and masks determine visible support within them.', 'No blending, exposure correction, local registration, or invented source pixels.', 'Colored edges and checkerboards are visual comparisons; no photometric accuracy score is inferred.'],
}


def _to_plane(xy, camera, frame, plane):
    return _image_to_plane(xy, plane, camera, frame['cam_from_world'])


def _to_image(uv, camera, frame, plane):
    return _plane_to_image(uv, plane, camera, frame['cam_from_world'])


def _bounds(plane):
    values = np.asarray(plane['supported_bounds_uv'], dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all() or not np.isfinite(values[2:] - values[:2]).all() or np.any(values[2:] <= values[:2]):
        raise ValueError('Plane supported_bounds_uv must have finite positive extent.')
    return values


def _grid(width, height, side, inset=0.):
    x = np.linspace(.5 + inset, width - .5 - inset, side)
    y = np.linspace(.5 + inset, height - .5 - inset, side)
    a, b = np.meshgrid(x, y)
    return np.column_stack((a.ravel(), b.ravel()))


def _frame_geometry(frame, camera, plane, bounds):
    width, height = int(camera['width']), int(camera['height'])
    if min(width, height) < 3:
        raise ValueError('Rendering requires raster dimensions of at least three pixels.')
    xy = _grid(width, height, PLANE_RENDER_POLICY['density_grid_side'], 1.)
    uv, valid = _to_plane(xy, camera, frame, plane)
    difference = PLANE_RENDER_POLICY['native_density_difference_pixels']
    ux, vx = _to_plane(xy + [difference, 0.], camera, frame, plane)
    uy, vy = _to_plane(xy + [0., difference], camera, frame, plane)
    valid = valid & vx & vy
    jac = np.stack((ux - uv, uy - uv), axis=2) / difference
    valid &= np.isfinite(jac).all(axis=(1, 2))
    spacing = np.linalg.svd(jac[valid], compute_uv=False)[:, 0] if np.any(valid) else np.empty(0)
    spacing = spacing[np.isfinite(spacing) & (spacing > 0)]
    native = float(np.median(spacing)) if len(spacing) else None
    dense, good = _to_plane(_grid(width, height, PLANE_RENDER_POLICY['footprint_grid_side']), camera, frame, plane)
    good &= np.isfinite(dense).all(axis=1)
    footprint = None
    if np.any(good):
        lower, upper = dense[good].min(axis=0), dense[good].max(axis=0)
        lower, upper = np.maximum(lower, bounds[:2]), np.minimum(upper, bounds[2:])
        if np.all(upper > lower):
            footprint = [*map(float, lower), *map(float, upper)]
    return {'frame_id': int(frame['frame_id']), 'native_plane_units_per_pixel': native,
            'density_sample_count': int(len(spacing)), 'footprint_valid_grid_points': int(good.sum()),
            'bounds_uv': footprint, 'relative_seconds': frame.get('relative_seconds')}


def _canvas(bounds, native_spacing, maximum_side, maximum_pixels=None):
    bounds = np.asarray(bounds, dtype=float)
    if not np.isfinite(native_spacing) or native_spacing <= 0:
        raise ValueError('Native plane sampling density must be finite and positive.')
    extent = bounds[2:] - bounds[:2]
    step = max(float(native_spacing), float(extent.max() / maximum_side))
    if maximum_pixels is not None:
        step = max(step, float(math.sqrt(float(np.prod(extent)) / maximum_pixels)))
    size = np.maximum(1, np.ceil(extent / step).astype(np.int64))
    while int(size[0]) * int(size[1]) > (maximum_pixels or maximum_side ** 2) or int(size.max()) > maximum_side:
        step = np.nextafter(step * max(float(size.max() / maximum_side), math.sqrt(float(size.prod()) / (maximum_pixels or maximum_side ** 2))), math.inf)
        size = np.maximum(1, np.ceil(extent / step).astype(np.int64))
    return {'bounds_uv': bounds.tolist(), 'width': int(size[0]), 'height': int(size[1]),
            'plane_units_per_pixel': float(step), 'native_median_plane_units_per_pixel': float(native_spacing),
            'downsample_factor': float(step / native_spacing)}


def _roi(bounds, canvas):
    origin = np.asarray(canvas['bounds_uv'][:2])
    step = canvas['plane_units_per_pixel']
    lo = np.maximum(0, np.floor((np.asarray(bounds[:2]) - origin) / step).astype(int))
    hi = np.minimum([canvas['width'], canvas['height']], np.ceil((np.asarray(bounds[2:]) - origin) / step).astype(int))
    return int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])


def _coordinates(canvas, x0, x1, y0, y1):
    step = canvas['plane_units_per_pixel']
    x = canvas['bounds_uv'][0] + (np.arange(x0, x1) + .5) * step
    y = canvas['bounds_uv'][1] + (np.arange(y0, y1) + .5) * step
    a, b = np.meshgrid(x, y)
    return np.column_stack((a.ravel(), b.ravel()))


def _load(record, camera, sfm_root):
    path = Path(record['native_source'])
    if sha256(path) != record['source_sha256']:
        raise ValueError(f'Native source hash changed for frame {record["frame_id"]}.')
    mask_path = Path(sfm_root) / 'masks' / (record['image_name'] + '.png')
    if record.get('mask_sha256') is not None and sha256(mask_path) != record['mask_sha256']:
        raise ValueError(f'Approved mask hash changed for frame {record["frame_id"]}.')
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    shape = (int(camera['height']), int(camera['width']))
    if image is None or image.dtype != np.uint8 or image.shape != (*shape, 3):
        raise ValueError('Native source must decode as uint8 color at the camera dimensions.')
    if mask is None or mask.dtype != np.uint8 or mask.shape != shape or not np.isin(mask, [0, 255]).all():
        raise ValueError('Approved mask must be a native-dimension uint8 binary raster.')
    return image, mask


def _sample(uv, frame, camera, plane, image, mask):
    xy, valid = _to_image(uv, camera, frame, plane)
    xy = np.asarray(xy, dtype=float)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(xy).all(axis=1)
    height, width = mask.shape
    valid &= (xy[:, 0] >= .5) & (xy[:, 0] <= width - .5) & (xy[:, 1] >= .5) & (xy[:, 1] <= height - .5)
    safe = np.where(valid[:, None], xy - .5, -1.).astype(np.float32)
    if not len(safe):
        return np.empty((0, 3), np.uint8), valid, xy
    columns = min(len(safe), PLANE_RENDER_POLICY['maximum_long_side'])
    rows = math.ceil(len(safe) / columns)
    padded = np.full((rows * columns, 2), -1., np.float32)
    padded[:len(safe)] = safe
    mapx, mapy = padded[:, 0].reshape(rows, columns), padded[:, 1].reshape(rows, columns)
    sampled = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).reshape(-1, 3)[:len(safe)]
    sampled_mask = cv2.remap(mask, mapx, mapy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT).reshape(-1)[:len(safe)]
    valid &= sampled_mask == 255
    pixel_xy = np.where(valid[:, None], safe, 0.)
    low = np.floor(pixel_xy).astype(np.int64)
    high = np.ceil(pixel_xy).astype(np.int64)
    for ys, xs in ((low[:, 1], low[:, 0]), (low[:, 1], high[:, 0]), (high[:, 1], low[:, 0]), (high[:, 1], high[:, 0])):
        valid &= mask[np.clip(ys, 0, height - 1), np.clip(xs, 0, width - 1)] == 255
    return sampled, valid, xy


def _quality(uv, xy, frame, camera, plane, spacing, reference_spacing):
    world = np.asarray(plane['origin']) + uv[:, :1] * np.asarray(plane['u']) + uv[:, 1:] * np.asarray(plane['v'])
    rays = world - np.asarray(frame['projection_center'])
    norms = np.hypot.reduce(rays, axis=1)
    unit = np.divide(rays, norms[:, None], out=np.zeros_like(rays), where=norms[:, None] > 0)
    incidence = np.abs(unit @ np.asarray(plane['normal']))
    center_distance = np.sum(((xy - [camera['width'] / 2., camera['height'] / 2.]) / [camera['width'] / 2., camera['height'] / 2.]) ** 2, axis=1)
    with np.errstate(all='ignore'):
        result = incidence / ((spacing / reference_spacing) ** 2 * (1. + center_distance))
    return np.where(np.isfinite(result), result, -math.inf)


def select_overlap_pairs(frame_geometry):
    rows = [row for row in frame_geometry if row['bounds_uv'] is not None and row['native_plane_units_per_pixel'] is not None]
    times = np.asarray([row['relative_seconds'] for row in rows], dtype=float)
    if not np.isfinite(times).all():
        raise ValueError('Overlap selection requires finite relative_seconds for every eligible frame.')
    full_count = len(rows)
    rows.sort(key=lambda row: (row['relative_seconds'], row['frame_id']))
    limit = PLANE_RENDER_POLICY['maximum_pair_candidate_frames']
    if len(rows) > limit:
        rows = [rows[idx] for idx in np.linspace(0, len(rows) - 1, limit).astype(int)]
    selection_base = {'selected_before_intensity_loading': True, 'selected_pairs': [], 'eligible_frame_count': full_count, 'retained_candidate_frame_count': len(rows), 'candidate_frame_ids': [row['frame_id'] for row in rows], 'candidate_frame_sampling': 'At most 1024 evenly spaced chronological eligible frames, diagnostic examples only; all registered frames remain eligible for mosaic rendering.'}
    rows.sort(key=lambda row: row['frame_id'])
    if len(rows) < 2:
        return [], {**selection_base, 'candidate_count': 0, 'median_time_separation_seconds': None, 'selected_count': 0}
    bounds = np.asarray([row['bounds_uv'] for row in rows])
    times = np.asarray([row['relative_seconds'] for row in rows], dtype=float)
    candidates = []
    for a in range(len(rows) - 1):
        b = np.arange(a + 1, len(rows))
        low, high = np.maximum(bounds[a, :2], bounds[b, :2]), np.minimum(bounds[a, 2:], bounds[b, 2:])
        good = np.all(high > low, axis=1)
        b, low, high = b[good], low[good], high[good]
        if len(b):
            candidates.append(np.column_stack((np.full(len(b), a), b, low, high, np.abs(times[b] - times[a]), (times[b] + times[a]) / 2)))
    if not candidates:
        return [], {**selection_base, 'candidate_count': 0, 'median_time_separation_seconds': None, 'selected_count': 0}
    data = np.concatenate(candidates)
    median = float(np.median(data[:, 6]))
    chosen = []
    centers = (data[:, 2:4] + data[:, 4:6]) / 2
    features = np.column_stack((centers, data[:, 7]))
    span = np.ptp(features, axis=0)
    features = (features - features.min(axis=0)) / np.where(span > 0, span, 1.)
    for name, indices, reverse in (('long_temporal_return', np.flatnonzero(data[:, 6] > median), True), ('local_temporal_overlap', np.flatnonzero(data[:, 6] <= median), False)):
        if not len(indices):
            continue
        differences = data[indices, 6]
        first = int(indices[np.argmax(differences) if reverse else np.argmin(differences)])
        local = [first]
        distance = np.sum((features[indices] - features[first]) ** 2, axis=1)
        while len(local) < min(PLANE_RENDER_POLICY['pairs_per_temporal_stratum'], len(indices)):
            distance[np.isin(indices, local)] = -1.
            nxt = int(indices[np.argmax(distance)])
            local.append(nxt)
            distance = np.minimum(distance, np.sum((features[indices] - features[nxt]) ** 2, axis=1))
        chosen.extend((idx, name) for idx in local)
    pairs = []
    for idx, reason in chosen[:PLANE_RENDER_POLICY['maximum_pairs']]:
        row = data[idx]
        a, b = rows[int(row[0])], rows[int(row[1])]
        pairs.append({'a': a['frame_id'], 'b': b['frame_id'], 'time_separation_seconds': float(row[6]), 'selection_reason': reason, 'bounds_uv': row[2:6].tolist()})
    return pairs, {**selection_base, 'candidate_count': int(len(data)), 'median_time_separation_seconds': median, 'selected_count': len(pairs), 'selected_before_intensity_loading': True, 'selected_pairs': [[p['a'], p['b']] for p in pairs]}


def _render_view(frame, camera, plane, record, sfm_root, canvas):
    image, mask = _load(record, camera, sfm_root)
    result = np.zeros((canvas['height'], canvas['width'], 4), dtype=np.uint8)
    bound = np.asarray(canvas['bounds_uv'])
    for y0 in range(0, canvas['height'], PLANE_RENDER_POLICY['row_chunk']):
        y1 = min(y0 + PLANE_RENDER_POLICY['row_chunk'], canvas['height'])
        uv = _coordinates(canvas, 0, canvas['width'], y0, y1)
        pixels, valid, _ = _sample(uv, frame, camera, plane, image, mask)
        valid &= np.all(uv >= bound[:2], axis=1) & np.all(uv <= bound[2:], axis=1)
        block = result[y0:y1].reshape(-1, 4)
        block[valid, :3], block[valid, 3] = pixels[valid], 255
    return result


def _save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Could not write {path}.')


def _comparison_assets(a, b, folder, prefix):
    h, w = a.shape[:2]
    cell = PLANE_RENDER_POLICY['checkerboard_cell_pixels']
    choose = ((np.arange(h)[:, None] // cell + np.arange(w)[None, :] // cell) % 2) == 0
    checker = np.where(choose[:, :, None], a, b)
    edge_a = cv2.Canny(cv2.cvtColor(a[:, :, :3], cv2.COLOR_BGR2GRAY), *PLANE_RENDER_POLICY['edge_thresholds'])
    edge_b = cv2.Canny(cv2.cvtColor(b[:, :, :3], cv2.COLOR_BGR2GRAY), *PLANE_RENDER_POLICY['edge_thresholds'])
    erosion = np.ones((PLANE_RENDER_POLICY['edge_validity_erosion_side'],) * 2, np.uint8)
    valid_a = cv2.erode((a[:, :, 3] > 0).astype(np.uint8), erosion) != 0
    valid_b = cv2.erode((b[:, :, 3] > 0).astype(np.uint8), erosion) != 0
    edges = np.zeros_like(a)
    edges[:, :, 3] = np.where((a[:, :, 3] > 0) | (b[:, :, 3] > 0), 255, 0)
    edges[(edge_a > 0) & valid_a, 2] = 255
    edges[(edge_b > 0) & valid_b, 0] = 255
    edges[(edge_b > 0) & valid_b, 1] = 255
    paths = {}
    for name, image in (('a', a), ('b', b), ('checkerboard', checker), ('colored_edges', edges)):
        path = folder / f'{prefix}{name}.png'
        _save(path, image)
        paths[name] = path.name
    return paths


def _index_records(rows, key):
    result = {}
    for row in rows:
        value = row[key]
        if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0 or value in result:
            raise ValueError(f'{key} values must be unique positive integer IDs.')
        result[int(value)] = row
    return result


def render_model_preview(model, plane, image_records, sfm_root, output_dir):
    bounds = _bounds(plane)
    frames = _index_records(model['frames'], 'frame_id')
    cameras = _index_records(model['cameras'], 'camera_id')
    records = _index_records(image_records, 'frame_id')
    if len(frames) != len(model['frames']) or len(cameras) != len(model['cameras']) or len(records) != len(image_records):
        raise ValueError('Frame, camera, and input IDs must be unique.')
    if not frames or any(fid <= 0 or fid not in records for fid in frames):
        raise ValueError('Every positive registered frame ID requires an original source record.')
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError('Plane render output must be a new directory.')
    geometry = [_frame_geometry(frame, cameras[frame['camera_id']], plane, bounds) for fid, frame in sorted(frames.items())]
    usable = [g for g in geometry if g['bounds_uv'] is not None and g['native_plane_units_per_pixel'] is not None]
    pairs, selection = select_overlap_pairs(geometry)
    output_dir.mkdir(parents=True)
    if not usable:
        for g in geometry:
            g.update(valid_canvas_pixels=0, selected_canvas_pixels=0, status='no_valid_density_or_supported_footprint')
        result = {'model_id': model['model_id'], 'status': 'no_valid_plane_views', 'policy': PLANE_RENDER_POLICY, 'canvas': None, 'frame_coverage': geometry, 'pairs': [], 'pair_selection': selection}
        write_json(output_dir / 'metadata.json', result)
        return result
    native = float(np.median([g['native_plane_units_per_pixel'] for g in usable]))
    canvas = _canvas(bounds, native, PLANE_RENDER_POLICY['maximum_long_side'], PLANE_RENDER_POLICY['maximum_pixels'])
    shape = (canvas['height'], canvas['width'])
    preview = np.zeros((*shape, 4), dtype=np.uint8)
    source = np.zeros(shape, dtype=np.int64)
    coverage_count = np.zeros(shape, dtype=np.uint32)
    best = np.full(shape, -np.inf, dtype=np.float64)
    geometry_byid = {g['frame_id']: g for g in geometry}
    usable_ids = {g['frame_id'] for g in usable}
    for g in geometry:
        g['valid_canvas_pixels'], g['selected_canvas_pixels'] = 0, 0
        g['status'] = 'projected' if g['frame_id'] in usable_ids else 'no_valid_density_or_supported_footprint'
        if g['frame_id'] not in usable_ids:
            continue
        frame = frames[g['frame_id']]
        camera = cameras[frame['camera_id']]
        image, mask = _load(records[g['frame_id']], camera, sfm_root)
        x0, y0, x1, y1 = _roi(g['bounds_uv'], canvas)
        if x1 <= x0 or y1 <= y0:
            continue
        for row in range(y0, y1, PLANE_RENDER_POLICY['row_chunk']):
            end = min(y1, row + PLANE_RENDER_POLICY['row_chunk'])
            uv = _coordinates(canvas, x0, x1, row, end)
            pixels, valid, xy = _sample(uv, frame, camera, plane, image, mask)
            valid &= np.all(uv >= bounds[:2], axis=1) & np.all(uv <= bounds[2:], axis=1)
            score = _quality(uv, xy, frame, camera, plane, g['native_plane_units_per_pixel'], native)
            valid &= np.isfinite(score)
            block_shape = (end - row, x1 - x0)
            valid = valid.reshape(block_shape)
            score = score.reshape(block_shape)
            coverage_count[row:end, x0:x1] += valid.astype(np.uint32)
            g['valid_canvas_pixels'] += int(valid.sum())
            replace = valid & (score > best[row:end, x0:x1])
            best[row:end, x0:x1][replace] = score[replace]
            source[row:end, x0:x1][replace] = g['frame_id']
            block = preview[row:end, x0:x1]
            block[replace, :3] = pixels.reshape(*block_shape, 3)[replace]
            block[replace, 3] = 255
    for g in geometry:
        if g['status'] == 'projected' and g['valid_canvas_pixels'] == 0:
            g['status'] = 'no_valid_masked_canvas_pixels'
    ids, counts = np.unique(source[source != 0], return_counts=True)
    for fid, count in zip(ids, counts):
        geometry_byid[int(fid)]['selected_canvas_pixels'] = int(count)
    _save(output_dir / 'preview.png', preview)
    np.save(output_dir / 'source_frame_id.npy', source, allow_pickle=False)
    np.save(output_dir / 'coverage.npy', coverage_count, allow_pickle=False)
    rendered_pairs = []
    for index, selected in enumerate(pairs):
        a, b = selected['a'], selected['b']
        pair_native = float(np.median([geometry_byid[a]['native_plane_units_per_pixel'], geometry_byid[b]['native_plane_units_per_pixel']]))
        viewport = _canvas(selected['bounds_uv'], pair_native, PLANE_RENDER_POLICY['pair_maximum_long_side'])
        folder = output_dir / 'pairs' / f'{index + 1:02d}_{a}_{b}'
        folder.mkdir(parents=True)
        frame_a, frame_b = frames[a], frames[b]
        view_a = _render_view(frame_a, cameras[frame_a['camera_id']], plane, records[a], sfm_root, viewport)
        view_b = _render_view(frame_b, cameras[frame_b['camera_id']], plane, records[b], sfm_root, viewport)
        assets = _comparison_assets(view_a, view_b, folder, '')
        overlap = (view_a[:, :, 3] > 0) & (view_b[:, :, 3] > 0)
        union = (view_a[:, :, 3] > 0) | (view_b[:, :, 3] > 0)
        detail_bounds = np.asarray(selected['bounds_uv'])
        center = (detail_bounds[:2] + detail_bounds[2:]) / 2
        half = np.minimum((detail_bounds[2:] - detail_bounds[:2]) / 2, pair_native * PLANE_RENDER_POLICY['detail_maximum_long_side'] / 2)
        detail = _canvas(np.r_[center - half, center + half], pair_native, PLANE_RENDER_POLICY['detail_maximum_long_side'])
        detail_a = _render_view(frame_a, cameras[frame_a['camera_id']], plane, records[a], sfm_root, detail)
        detail_b = _render_view(frame_b, cameras[frame_b['camera_id']], plane, records[b], sfm_root, detail)
        detail_assets = _comparison_assets(detail_a, detail_b, folder, 'detail_')
        all_assets = {**assets, **{'detail_' + k: v for k, v in detail_assets.items()}}
        all_assets = {key: str((folder / value).relative_to(output_dir)) for key, value in all_assets.items()}
        rendered_pairs.append({**selected, **viewport, 'assets': all_assets, 'detail': detail,
            'overlap_pixel_count': int(overlap.sum()), 'union_pixel_count': int(union.sum()),
            'overlap_fraction': float(overlap.sum() / union.sum()) if np.any(union) else 0.,
            'status': 'rendered' if np.any(overlap) else 'no_valid_masked_overlap',
            'diagnostic_caveat': 'Same fixed plane projection and viewport; no image-dependent shift. Thermal contrast and AGC can change edge visibility.'})
    result = {'model_id': model['model_id'], 'status': 'rendered' if np.any(source) else 'no_valid_masked_pixels',
        'policy': PLANE_RENDER_POLICY, 'canvas': canvas, 'preview': 'preview.png', 'source_frame_id': 'source_frame_id.npy',
        'coverage': 'coverage.npy', 'covered_pixel_count': int(np.count_nonzero(source)),
        'hole_pixel_count': int(source.size - np.count_nonzero(source)), 'frame_coverage': geometry,
        'pair_selection': selection, 'pairs': rendered_pairs,
        'source_semantics': 'Original native uint8 color raster. Zero source ID and alpha zero mark holes; no coordinates or sources inferred there.',
        'coverage_semantics': 'Within sampled footprint bounds, the number of valid projected original-frame samples whose complete bilinear interpolation support is valid in the unchanged approved binary mask; support outside sampled bounds is not counted.',
        'quality_caveat': 'A single-source planar preview preserves sharper source content but does not establish correct terrain geometry or independent mapping accuracy.'}
    write_json(output_dir / 'metadata.json', result)
    return result
