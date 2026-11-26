from collections import Counter, defaultdict
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from .map_predictions import _identifier, _number


FRAME_IOU_THRESHOLD = 0.50
MIN_MATCHED_FRAMES = 5
MIN_IDENTITY_SHARE = 0.80


def _frame_id(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer.')
    return value


def _frames(index):
    frames = {}
    for row in index['frames']:
        fid = _frame_id(row['frame_id'], 'Indexed frame ID')
        pts = _number(row['timestamp_seconds'], 'Indexed timestamp_seconds')
        if fid in frames:
            raise ValueError(f'Duplicate indexed frame ID {fid}.')
        width = _frame_id(row.get('width', index.get('width')), 'Indexed frame width')
        height = _frame_id(row.get('height', index.get('height')), 'Indexed frame height')
        frames[fid] = pts, width, height
    if not frames:
        raise ValueError('Evaluation needs at least one indexed source frame.')
    return frames


def _box(row, field):
    box = row[field]
    if not isinstance(box, (tuple, list)) or len(box) != 4:
        raise ValueError(f'{field} must have four coordinates.')
    x, y, w, h = values = tuple(_number(value, field) for value in box)
    right, bottom, area = x + w, y + h, w * h
    if right <= x or bottom <= y or not 0 < area < math.inf or not all(map(math.isfinite, (right, bottom))):
        raise ValueError(f'{field} needs finite bounds and positive width and height.')
    return values


def _check_pts(value, expected, frame_id, label):
    if _number(value, f'{label} timestamp') != expected:
        raise ValueError(f'{label} timestamp differs from the indexed source at frame {frame_id}.')


def _annotations_by_frame(ground_truth, frames):
    roster = {_identifier(value, 'GT casualty ID') for value in ground_truth.get('metadata', {}).get('casualty_ids', ())}
    selected = {}
    first, last = min(frames), max(frames)
    enabled_inside = enabled_outside = 0
    for row in ground_truth['annotations']:
        if not row['enabled']:
            continue
        identity = _identifier(row['casualty_id'], 'GT casualty ID')
        roster.add(identity)
        fid = _frame_id(row['source_video_frame'], 'GT source frame ID')
        if fid < first or fid > last:
            enabled_outside += 1
            continue
        if fid not in frames:
            raise ValueError(f'GT references a missing indexed frame {fid}.')
        enabled_inside += 1
        pts, width, height = frames[fid]
        _check_pts(row['source_video_pts_seconds'], pts, fid, 'GT')
        if (row['image_width'], row['image_height']) != (width, height):
            raise ValueError(f'GT raster dimensions differ from the indexed source at frame {fid}.')
        bounds = _box(row, 'bbox_xywh_pixels')
        annotation_time = _number(row.get('original_annotation_time_seconds',
                                          row.get('annotation_time_seconds', pts)), 'GT annotation time')
        video_time = _number(row.get('original_source_video_pts_seconds', pts), 'GT source time')
        label_frame = row.get('label_frame', fid)
        if isinstance(label_frame, bool) or not isinstance(label_frame, int):
            raise ValueError('GT label frame ID must be an integer.')
        rank = abs(annotation_time - video_time), label_frame, str(row.get('clip_id', ''))
        key = fid, identity
        if key not in selected or rank < selected[key][0]:
            selected[key] = rank, bounds
    counts = Counter(dict.fromkeys(sorted(roster), 0))
    by_frame = defaultdict(list)
    for (fid, identity), (_, bounds) in selected.items():
        by_frame[fid].append((identity, bounds))
        counts[identity] += 1
    return by_frame, counts, enabled_inside, enabled_outside


def _tracklets_by_frame(observations, frames, annotated_frames):
    by_frame = defaultdict(list)
    totals = Counter()
    annotated = Counter()
    seen = set()
    for row in observations:
        fid = _frame_id(row['frame_id'], 'Tracklet frame ID')
        tid = _identifier(row['tracklet_id'], 'Tracklet ID')
        if fid not in frames:
            raise ValueError(f'Tracklet {tid} references unindexed frame {fid}.')
        if (fid, tid) in seen:
            raise ValueError(f'Tracklet {tid} has multiple observations at frame {fid}.')
        seen.add((fid, tid))
        _check_pts(row['timestamp_seconds'], frames[fid][0], fid, 'Tracklet')
        bounds = _box(row, 'bbox_xywh')
        totals[tid] += 1
        if fid in annotated_frames:
            by_frame[fid].append((tid, bounds))
            annotated[tid] += 1
    return by_frame, totals, annotated


def _matches(truth, predictions):
    gt = np.array([box for _, box in truth])
    pred = np.array([box for _, box in predictions])
    gt_lower, gt_upper = gt[:, :2], gt[:, :2] + gt[:, 2:]
    pred_lower, pred_upper = pred[:, :2], pred[:, :2] + pred[:, 2:]
    overlap = np.minimum(gt_upper[:, None, :], pred_upper) - np.maximum(gt_lower[:, None, :], pred_lower)
    intersection = np.maximum(overlap, 0).prod(axis=2)
    union = gt[:, 2:].prod(axis=1)[:, None] + pred[:, 2:].prod(axis=1) - intersection
    iou = intersection / union
    containment = ((pred_lower >= gt_lower[:, None, :]) & (pred_upper <= gt_upper[:, None, :])).all(axis=2)
    iou_match = iou >= FRAME_IOU_THRESHOLD
    eligible = iou_match | containment
    gt_count, pred_count = eligible.shape
    costs = np.zeros((gt_count, pred_count + gt_count))
    costs[:, :pred_count] = np.where(eligible, -iou, 1e6)
    rows, columns = linear_sum_assignment(costs)
    for i, j in zip(rows, columns):
        if j < pred_count and eligible[i, j]:
            yield truth[i][0], predictions[j][0], bool(iou_match[i, j])


def _status(votes):
    if not votes:
        return 'no_matches', None
    count = votes.total()
    if count < MIN_MATCHED_FRAMES:
        return 'fewer_than_five_matched_frames', None
    identity, matches = votes.most_common(1)[0]
    if matches < MIN_IDENTITY_SHARE * count:
        return 'mixed_identity_votes', None
    return 'assigned', identity


def label_tracklets(index, observations, ground_truth):
    frames = _frames(index)
    truth, gt_counts, enabled_inside, enabled_outside = _annotations_by_frame(ground_truth, frames)
    predicted, pred_counts, positive_frames = _tracklets_by_frame(observations, frames, truth)
    votes = defaultdict(Counter)
    matches = Counter()
    routes = Counter({'iou_at_least_0_50': 0, 'full_containment_only': 0})
    for fid, gt in truth.items():
        if fid not in predicted:
            continue
        for identity, tid, via_iou in _matches(gt, predicted[fid]):
            votes[tid][identity] += 1
            matches[identity] += 1
            routes['iou_at_least_0_50' if via_iou else 'full_containment_only'] += 1
    tracklets = {}
    for tid in sorted(pred_counts):
        status, identity = _status(votes[tid])
        tracklets[tid] = {
            'observations': pred_counts[tid], 'observations_on_gt_positive_frames': positive_frames[tid],
            'assigned_casualty_id': identity, 'status': status, 'matches_by_casualty': dict(votes[tid]),
        }
    return {
        'tracklets': tracklets,
        'ground_truth': {identity: {'annotations': gt_counts[identity], 'matched_annotations': matches[identity]}
                         for identity in sorted(gt_counts)},
        'counts': {
            'indexed_frames': len(frames), 'annotated_frames': len(truth),
            'gt_enabled_rows_in_clip': enabled_inside, 'gt_enabled_rows_outside_clip': enabled_outside,
            'gt_annotations': gt_counts.total(), 'matched_gt_annotations': matches.total(),
            'matching_routes': dict(routes), 'predicted_tracklets': len(tracklets),
            'verified_tracklets': sum(row['assigned_casualty_id'] is not None for row in tracklets.values()),
        },
        'policy': {
            'frame_iou_threshold': FRAME_IOU_THRESHOLD, 'allow_full_box_containment': True,
            'assignment': 'One-to-one frame matching maximizing summed IoU among eligible pairs.',
            'minimum_matched_frames': MIN_MATCHED_FRAMES, 'minimum_identity_share': MIN_IDENTITY_SHARE,
            'deduplication': 'One enabled annotation per casualty and frame, ranked by original timestamp distance, label frame, and clip ID.',
        },
    }
