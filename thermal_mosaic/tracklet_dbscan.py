import numpy as np
from scipy.spatial import cKDTree

from .tracklet_grouping import GROUP_DISTANCE_PX, MAX_PATH_SAMPLES, _sample_path


DBSCAN_MIN_SAMPLES = 3


def _density_groups(points):
    if not len(points):
        return []

    tree = cKDTree(points)
    neighbor_counts = tree.query_ball_point(points, GROUP_DISTANCE_PX, return_length=True)
    core = neighbor_counts >= DBSCAN_MIN_SAMPLES
    assigned = set()
    groups = []
    for seed in np.flatnonzero(core).tolist():
        if seed in assigned:
            continue
        assigned.add(seed)
        pending = [seed]
        members = [seed]
        while pending:
            position = pending.pop()
            neighbors = set(tree.query_ball_point(points[position], GROUP_DISTANCE_PX)) - assigned
            assigned.update(neighbors)
            members.extend(neighbors)
            pending.extend(neighbor for neighbor in neighbors if core[neighbor])
        groups.append(sorted(members))
    return sorted(groups, key=lambda group: (-len(group), group))


def group_tracklets_dbscan(tracks):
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
    centers = np.array([np.median(samples[tracklet_id], axis=0) for tracklet_id in mapped])
    groups, membership = [], {}
    for number, positions in enumerate(_density_groups(centers), 1):
        group_id = f'G{number:03d}'
        ids = [mapped[position] for position in positions]
        groups.append({'group_id': group_id, 'tracklet_ids': ids, 'diameter_px': None,
                       'pair_distances': [], 'density_noise': False})
        membership.update((tracklet_id, group_id) for tracklet_id in ids)
    return {'threshold_px': GROUP_DISTANCE_PX,
            'policy': {'method': 'dbscan', 'distance': 'euclidean_between_median_map_positions',
                       'epsilon_px': GROUP_DISTANCE_PX,
                       'min_samples': DBSCAN_MIN_SAMPLES, 'min_samples_includes_self': True,
                       'maximum_samples_per_tracklet': MAX_PATH_SAMPLES,
                       'sampling': 'Original observations nearest to equally spaced timestamps; ties use the earlier observation.',
                       'units': 'saved mosaic raster pixels', 'threshold_inclusive': True,
                       'noise': 'discard'},
            'groups': groups, 'membership': membership, 'unmapped_tracklet_ids': unmapped,
            'discarded_tracklet_ids': [tracklet_id for tracklet_id in mapped if tracklet_id not in membership],
            'median_map_xy': {tracklet_id: centers[position].tolist() for position, tracklet_id in enumerate(mapped)
                              if tracklet_id in membership}}
