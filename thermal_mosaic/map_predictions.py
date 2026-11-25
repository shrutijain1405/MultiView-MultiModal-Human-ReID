from __future__ import annotations

from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite JSON number.')
    return float(value)


def _identifier(value, name, optional=False):
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)) or str(value).strip() == '':
        raise ValueError(f'{name} must be a nonempty string or integer.')
    return str(value)


def _index(value):
    if isinstance(value, (str, Path)):
        path = Path(value).expanduser().resolve()
        raw = path.read_bytes()
        index = json.loads(raw)
        identity = {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}
    elif isinstance(value, dict):
        index = value
        encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        identity = {'path': None, 'canonical_payload_sha256': hashlib.sha256(encoded).hexdigest()}
    else:
        raise ValueError('frame_index must be a frame-index object or JSON file path.')
    try:
        tick = Fraction(str(index['time_base']))
    except (KeyError, ValueError, ZeroDivisionError) as error:
        raise ValueError('frame_index requires a valid positive source time_base.') from error
    if tick <= 0:
        raise ValueError('frame_index requires a positive source time_base.')
    rows = index.get('frames')
    if not isinstance(rows, list) or not rows:
        raise ValueError('frame_index requires at least one indexed frame.')
    frames, expected = [], {}
    previous_id, previous_time = None, None
    for frame in rows:
        fid = frame.get('frame_id')
        if isinstance(fid, bool) or not isinstance(fid, int) or fid < 1:
            raise ValueError('Indexed frame IDs must be positive integers.')
        timestamp = _number(frame.get('timestamp_seconds'), 'indexed timestamp_seconds')
        ticks = frame.get('pts_ticks')
        if ticks is None:
            exact = Fraction(str(timestamp))
        elif isinstance(ticks, bool) or not isinstance(ticks, int):
            raise ValueError('Indexed pts_ticks must be an integer when supplied.')
        else:
            exact = ticks * tick
            if abs(Fraction(str(timestamp)) - exact) > tick / 2:
                raise ValueError('Indexed timestamp_seconds disagrees with pts_ticks.')
        if previous_id is not None and (fid <= previous_id or exact <= previous_time):
            raise ValueError('Indexed frame IDs and timestamps must be strictly increasing.')
        dimensions = [frame.get(key, index.get(key)) for key in ('width', 'height')]
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in dimensions):
            raise ValueError('Indexed raster dimensions must be positive integers.')
        expected[fid] = {'exact': exact, 'width': dimensions[0], 'height': dimensions[1]}
        frames.append({'frame_id': fid, 'timestamp_seconds': timestamp, 'boxes': []})
        previous_id, previous_time = fid, exact
    return frames, expected, tick, identity


def normalize_predictions(source_jsonl, frame_index, frame_field='source_video_frame',
                          timestamp_field='source_video_pts_seconds', box_field='bbox_xywh_pixels',
                          id_field='trajectory_id', *, preserve_trajectory_id=False):
    fields = (frame_field, timestamp_field, box_field, id_field)
    if any(not isinstance(name, str) or not name for name in fields):
        raise ValueError('Prediction field names must be nonempty strings.')
    frames, expected, tick, index_identity = _index(frame_index)
    by_frame = {row['frame_id']: row for row in frames}
    first_id, last_id = frames[0]['frame_id'], frames[-1]['frame_id']
    source = Path(source_jsonl).expanduser().resolve()
    before = source.stat()
    audit = {'input_rows': 0, 'retained_rows': 0, 'retained_boxes': 0, 'excluded_rows': 0,
        'excluded_before_index_rows': 0, 'excluded_after_index_rows': 0,
        'boxes_extending_outside_raster': 0, 'duplicate_identity_frame_rows': 0,
        'frame_count': len(frames), 'frames_with_boxes': 0, 'timestamp_mismatches': 0,
        'timestamp_tolerance_seconds': float(tick / 2), 'maximum_retained_timestamp_error_seconds': 0.,
        'frame_base': 1, 'time_base': str(tick), 'index_source': index_identity,
        'fields': {'frame': frame_field, 'timestamp': timestamp_field, 'box': box_field, 'id': id_field},
        'offset_applied_seconds': 0., 'offset_policy': 'Use the explicit supplied frame and timestamp fields; never infer trim offsets.',
        'outside_timestamp_scope': 'Excluded rows have no indexed source frame against which to verify their timestamp.',
        'duplicate_policy': 'Preserve original detections and report duplicate identity/frame rows; no inferred merging.',
        'coordinate_policy': 'Preserve supplied native raster-corner XYWH coordinates without clipping, padding, resizing or distortion changes.'}
    labels = Counter()
    identities, tracklets, seen = set(), set(), set()
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for line_number, line in enumerate(stream, 1):
            digest.update(line)
            if not line.strip():
                continue
            audit['input_rows'] += 1
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('Each JSONL row must be an object.')
                fid = row.get(frame_field)
                if isinstance(fid, bool) or not isinstance(fid, int):
                    raise ValueError(f'{frame_field} must be an integer.')
                timestamp = _number(row.get(timestamp_field), timestamp_field)
                exact_time = Fraction(str(timestamp))
                identity = _identifier(row.get(id_field), id_field)
                box = row.get(box_field)
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    raise ValueError(f'{box_field} must be [x,y,width,height].')
                xywh = [_number(value, box_field) for value in box]
                x, y, width, height = xywh
                if width <= 0 or height <= 0 or not math.isfinite(x + width) or not math.isfinite(y + height):
                    raise ValueError('Box dimensions and endpoints must be finite with positive width and height.')
                label, label_field = 'Track ' + identity, 'track_id_fallback'
                for key in ('label', 'class_name', 'category_name', 'class', 'category'):
                    if row.get(key) is not None:
                        label = _identifier(row[key], key)
                        label_field = key
                        break
                score_field = next((key for key in ('score', 'confidence') if row.get(key) is not None), None)
                score = _number(row[score_field], score_field) if score_field else None
                detection = {'id': identity, 'label': label, 'score': score, 'xywh': xywh,
                             'tracklet_id': _identifier(row.get('tracklet_id'), 'tracklet_id', optional=True)}
                if preserve_trajectory_id and row.get('trajectory_id') is not None:
                    detection['trajectory_id'] = _identifier(row['trajectory_id'], 'trajectory_id')
                if row.get('parent_tracklet_id') is not None:
                    detection['parent_tracklet_id'] = _identifier(row['parent_tracklet_id'], 'parent_tracklet_id')
                original = {}
                if row.get('original_source_video_frame') is not None:
                    value = row['original_source_video_frame']
                    if isinstance(value, bool) or not isinstance(value, int):
                        raise ValueError('original_source_video_frame must be an integer.')
                    original['frame_id'] = value
                if row.get('original_source_video_pts_seconds') is not None:
                    original['timestamp_seconds'] = _number(row['original_source_video_pts_seconds'], 'original_source_video_pts_seconds')
                if original:
                    detection['original_source'] = original
                if fid not in expected:
                    if first_id < fid < last_id:
                        raise ValueError('Prediction references a missing frame inside the indexed range.')
                    audit['excluded_rows'] += 1
                    audit['excluded_before_index_rows' if fid < first_id else 'excluded_after_index_rows'] += 1
                    continue
                frame = expected[fid]
                error = abs(exact_time - frame['exact'])
                if error > tick / 2:
                    raise ValueError(f'Timestamp does not match actual indexed PTS for frame {fid}; trim offsets are never inferred.')
                audit['maximum_retained_timestamp_error_seconds'] = max(audit['maximum_retained_timestamp_error_seconds'], float(error))
                if x < 0 or y < 0 or x + width > frame['width'] or y + height > frame['height']:
                    audit['boxes_extending_outside_raster'] += 1
                if (identity, fid) in seen:
                    audit['duplicate_identity_frame_rows'] += 1
                seen.add((identity, fid))
                identities.add(identity)
                if detection['tracklet_id'] is not None:
                    tracklets.add(detection['tracklet_id'])
                labels[label_field] += 1
                by_frame[fid]['boxes'].append(detection)
                audit['retained_rows'] += 1
                audit['retained_boxes'] += 1
            except (ValueError, TypeError, KeyError, UnicodeDecodeError) as error:
                raise ValueError(f'Invalid prediction JSONL at line {line_number}: {error}') from error
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Prediction source changed while being read.')
    audit.update(frames_with_boxes=sum(bool(frame['boxes']) for frame in frames),
                 retained_id_count=len(identities), retained_tracklet_count=len(tracklets),
                 label_sources=dict(labels), source_unchanged_while_reading=True)
    return {'schema_version': 1, 'coordinate_convention': 'raster_corner_xywh',
            'frames': frames, 'audit': audit, 'source': {'path': str(source), 'sha256': digest.hexdigest()}}
