from collections import defaultdict
from itertools import combinations, product
from math import floor, isfinite, sqrt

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


def _spatial_edges(paths, threshold=GROUP_DISTANCE_PX):
    if not isfinite(threshold) or threshold <= 0:
        raise ValueError('The spatial threshold must be finite and positive.')
    if len(paths) < 2:
        return {}

    cell_size = 2 * threshold
    occupied = [{(floor(x / cell_size), floor(y / cell_size)) for x, y in points.tolist()} for points in paths]
    grid = defaultdict(list)
    for position, cells in enumerate(occupied):
        for cell in cells:
            grid[cell].append(position)

    lower = np.array([points.min(axis=0) for points in paths])
    upper = np.array([points.max(axis=0) for points in paths])
    offsets = tuple(product((-1, 0, 1), repeat=2))
    edges = {}
    for first, cells in enumerate(occupied):
        nearby = {second for column, row in cells for dx, dy in offsets
                  for second in grid.get((column + dx, row + dy), ()) if second > first}
        if not nearby:
            continue
        candidates = np.asarray(sorted(nearby), dtype=int)
        gaps = np.maximum(np.maximum(lower[candidates] - upper[first],
                                     lower[first] - upper[candidates]), 0.0)
        for position in candidates[np.hypot(gaps[:, 0], gaps[:, 1]) <= threshold]:
            second = int(position)
            distance = _path_distance(paths[first], paths[second])
            if distance <= threshold:
                edges[first, second] = distance
    return edges


def _connected_components(count, edges):
    neighbors = [[] for _ in range(count)]
    for first, second in edges:
        neighbors[first].append(second)
        neighbors[second].append(first)
    visited = set()
    components = []
    for first in range(count):
        if first in visited:
            continue
        pending = [first]
        visited.add(first)
        members = []
        while pending:
            vertex = pending.pop()
            members.append(vertex)
            for neighbor in neighbors[vertex]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    pending.append(neighbor)
        components.append(sorted(members))
    return components


def _complete_linkage_groups(count, edges):
    forward = [[] for _ in range(count)]
    for (first, second), distance in edges.items():
        forward[first].append((second, distance))
    above_cutoff = np.nextafter(GROUP_DISTANCE_PX, np.inf)
    groups = []
    for members in _connected_components(count, edges):
        if len(members) == 1:
            groups.append(members)
            continue
        local_positions = {position: local for local, position in enumerate(members)}
        distances = np.full((len(members), len(members)), above_cutoff)
        np.fill_diagonal(distances, 0.0)
        for first, position in enumerate(members):
            for other, distance in forward[position]:
                second = local_positions[other]
                distances[first, second] = distances[second, first] = distance
        tree = linkage(squareform(distances, checks=False), method='complete')
        labels = fcluster(tree, GROUP_DISTANCE_PX, criterion='distance')
        by_label = defaultdict(list)
        for position, label in zip(members, labels):
            by_label[label].append(position)
        groups.extend(by_label.values())
    return groups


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
    edges = _spatial_edges([samples[tracklet_id] for tracklet_id in mapped])
    grouped_positions = _complete_linkage_groups(len(mapped), edges)

    groups, membership = [], {}
    for number, positions in enumerate(sorted(grouped_positions, key=lambda items: (-len(items), items)), 1):
        group_id = f'G{number:03d}'
        ids = [mapped[position] for position in positions]
        pairs = [{'tracklet_ids': [mapped[first], mapped[second]], 'distance_px': float(edges[first, second])}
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
