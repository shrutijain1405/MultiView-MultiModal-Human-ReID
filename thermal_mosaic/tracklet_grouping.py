from itertools import combinations
from math import sqrt

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, squareform


GROUP_DISTANCE_PX = 30.0
GROUP_PERCENTILE = 80
MAX_PATH_SAMPLES = 64


def _sample_path(observations):
    if not observations:
        return np.empty((0, 2), dtype=float)
    ordered = sorted(observations, key=lambda row: (row['timestamp_seconds'], row['frame_id']))
    points = np.asarray([row['map_xy'] for row in ordered], dtype=float)
    times = np.asarray([row['timestamp_seconds'] for row in ordered], dtype=float)
    if points.shape != (len(ordered), 2) or not np.isfinite(points).all():
        raise ValueError('Projected observations must have finite map XY coordinates.')
    if not np.isfinite(times).all() or np.any(times[1:] <= times[:-1]):
        raise ValueError('Projected observations in a tracklet must have distinct finite timestamps.')
    if len(ordered) <= MAX_PATH_SAMPLES:
        return points
    targets = np.linspace(times[0], times[-1], MAX_PATH_SAMPLES)
    right = np.searchsorted(times, targets).clip(0, len(times) - 1)
    left = (right - 1).clip(0)
    sampled = np.where(targets - times[left] <= times[right] - targets, left, right)
    return points[np.unique(sampled)]


def _percentile_distance(squared):
    rank = (len(squared) - 1) * GROUP_PERCENTILE / 100
    lower = int(rank)
    upper = min(lower + 1, len(squared) - 1)
    section = np.partition(squared, (lower, upper))
    fraction = rank - lower
    return (1 - fraction) * sqrt(section[lower]) + fraction * sqrt(section[upper])


def _path_distance(first, second):
    squared = cdist(first, second, 'sqeuclidean')
    return max(_percentile_distance(squared.min(axis=0)), _percentile_distance(squared.min(axis=1)))


def _distance_matrix(paths):
    count = len(paths)
    distances = np.full((count, count), np.nextafter(GROUP_DISTANCE_PX, np.inf))
    np.fill_diagonal(distances, 0.0)
    if count < 2:
        return distances
    lower = np.array([points.min(axis=0) for points in paths])
    upper = np.array([points.max(axis=0) for points in paths])
    for first, points in enumerate(paths[:-1]):
        second_start = first + 1
        gaps = np.maximum(np.maximum(lower[second_start:] - upper[first],
                                     lower[first] - upper[second_start:]), 0.0)
        possible = np.flatnonzero(np.hypot(gaps[:, 0], gaps[:, 1]) <= GROUP_DISTANCE_PX)
        for offset in possible:
            second = second_start + offset
            distance = _path_distance(points, paths[second])
            if distance <= GROUP_DISTANCE_PX:
                distances[first, second] = distances[second, first] = distance
    return distances


def group_tracklets(tracks):
    samples = {}
    for track in tracks:
        tracklet_id = track['tracklet_id']
        if not isinstance(tracklet_id, str) or not tracklet_id.strip():
            raise ValueError('Each tracklet must have a nonempty string ID.')
        if tracklet_id in samples:
            raise ValueError(f'Duplicate tracklet ID: {tracklet_id}.')
        samples[tracklet_id] = _sample_path(track['observations'])

    mapped = sorted(tracklet_id for tracklet_id, points in samples.items() if len(points))
    unmapped = sorted(tracklet_id for tracklet_id, points in samples.items() if not len(points))
    distances = _distance_matrix([samples[tracklet_id] for tracklet_id in mapped])
    if len(mapped) > 1:
        tree = linkage(squareform(distances, checks=False), method='complete')
        labels = fcluster(tree, GROUP_DISTANCE_PX, criterion='distance')
    else:
        labels = np.ones(len(mapped), dtype=int)
    by_label = {}
    for position, label in enumerate(labels):
        by_label.setdefault(label, []).append(position)

    groups, membership = [], {}
    for number, positions in enumerate(sorted(by_label.values(), key=lambda items: (-len(items), items)), 1):
        group_id = f'G{number:03d}'
        ids = [mapped[position] for position in positions]
        pairs = [{'tracklet_ids': [mapped[first], mapped[second]], 'distance_px': float(distances[first, second])}
                 for first, second in combinations(positions, 2)]
        groups.append({'group_id': group_id, 'tracklet_ids': ids,
                       'diameter_px': max((pair['distance_px'] for pair in pairs), default=0.0),
                       'pair_distances': pairs})
        membership.update((tracklet_id, group_id) for tracklet_id in ids)
    return {'threshold_px': GROUP_DISTANCE_PX,
            'policy': {'method': 'complete_linkage', 'distance': 'symmetric_percentile_nearest_path_distance',
                       'directed_percentile': GROUP_PERCENTILE, 'maximum_samples_per_tracklet': MAX_PATH_SAMPLES,
                       'sampling': 'Original observations nearest to equally spaced timestamps; ties use the earlier observation.',
                       'units': 'saved mosaic raster pixels', 'threshold_inclusive': True},
            'groups': groups, 'membership': membership, 'unmapped_tracklet_ids': unmapped}
