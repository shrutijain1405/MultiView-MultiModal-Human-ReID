import unittest

from thermal_mosaic.tracklet_dbscan import group_tracklets_dbscan
from thermal_mosaic.tracklet_grouping import GROUP_DISTANCE_PX


def track(tracklet_id, *points):
    return {'tracklet_id': tracklet_id, 'observations': [
        {'frame_id': i, 'timestamp_seconds': float(i), 'map_xy': point} for i, point in enumerate(points, 1)
    ]}


class TrackletDbscanTests(unittest.TestCase):
    def test_density_chain_groups_endpoints_and_retains_each_noise_tracklet(self):
        cutoff = GROUP_DISTANCE_PX
        tracks = [track('a', (0, 0)), track('b', (cutoff, 0)), track('c', (2 * cutoff, 0)),
                  track('d', (0, 5 * cutoff)), track('e', (cutoff, 5 * cutoff))]
        result = group_tracklets_dbscan(tracks)
        self.assertEqual(result, group_tracklets_dbscan(iter(reversed(tracks))))
        self.assertEqual([g['tracklet_ids'] for g in result['groups']], [['a', 'b', 'c'], ['d'], ['e']])
        self.assertEqual([g['density_noise'] for g in result['groups']], [False, True, True])
        self.assertEqual(result['membership'], {'a': 'G001', 'b': 'G001', 'c': 'G001', 'd': 'G002', 'e': 'G003'})

    def test_clustering_uses_median_position_and_retains_unmapped_ids(self):
        tracks = [track('a', (450, 450), (10, -12), (10, -12)), track('b', (15, -12)), track('c', (17, -12)),
                  track('no_path')]
        result = group_tracklets_dbscan(tracks)
        self.assertEqual(result['median_map_xy'], {'a': [10.0, -12.0], 'b': [15.0, -12.0], 'c': [17.0, -12.0]})
        self.assertEqual(result['groups'][0]['tracklet_ids'], ['a', 'b', 'c'])
        self.assertEqual(result['unmapped_tracklet_ids'], ['no_path'])
        empty = group_tracklets_dbscan([track('no_path')])
        self.assertEqual(empty['groups'], [])
        self.assertEqual(empty['median_map_xy'], {})
