import unittest

import numpy as np

from thermal_mosaic.tracklet_dbscan import DBSCAN_RADIUS_PX, MAX_PATH_SAMPLES, _sample_path, group_tracklets_dbscan


def track(tracklet_id, *points):
    return {'tracklet_id': tracklet_id, 'observations': [
        {'frame_id': i, 'timestamp_seconds': float(i), 'map_xy': point} for i, point in enumerate(points, 1)
    ]}


class TrackletDbscanTests(unittest.TestCase):
    def test_density_chain_groups_endpoints_and_discards_noise(self):
        cutoff = DBSCAN_RADIUS_PX
        tracks = [track('a', (0, 0)), track('b', (cutoff, 0)), track('c', (2 * cutoff, 0)),
                  track('d', (0, 5 * cutoff)), track('e', (cutoff, 5 * cutoff))]
        result = group_tracklets_dbscan(tracks)
        self.assertEqual(result, group_tracklets_dbscan(iter(reversed(tracks))))
        self.assertEqual([g['tracklet_ids'] for g in result['groups']], [['a', 'b', 'c']])
        self.assertEqual(result['membership'], {'a': 'G001', 'b': 'G001', 'c': 'G001'})
        self.assertEqual(result['discarded_tracklet_ids'], ['d', 'e'])
        self.assertEqual(result['median_map_xy'], {'a': [0., 0.], 'b': [cutoff, 0.], 'c': [2 * cutoff, 0.]})

    def test_clustering_uses_median_position_and_retains_unmapped_ids(self):
        tracks = [track('a', (450, 450), (10, -12), (10, -12)), track('b', (15, -12)), track('c', (17, -12)),
                  track('no_path')]
        result = group_tracklets_dbscan(tracks)
        self.assertEqual(result['median_map_xy'], {'a': [10.0, -12.0], 'b': [15.0, -12.0], 'c': [17.0, -12.0]})
        self.assertEqual(result['groups'][0]['tracklet_ids'], ['a', 'b', 'c'])
        self.assertEqual(result['unmapped_tracklet_ids'], ['no_path'])
        self.assertEqual(result['discarded_tracklet_ids'], [])

    def test_no_clusters_reports_discarded_and_unmapped_separately(self):
        for tracks, discarded, unmapped in (
            ([], [], []),
            ([track('no_path')], [], ['no_path']),
            ([track('b', (20, 0)), track('a', (0, 0)), track('no_path')], ['a', 'b'], ['no_path']),
        ):
            with self.subTest(tracks=tracks):
                result = group_tracklets_dbscan(tracks)
                self.assertEqual(result['groups'], [])
                self.assertEqual(result['membership'], {})
                self.assertEqual(result['median_map_xy'], {})
                self.assertEqual(result['discarded_tracklet_ids'], discarded)
                self.assertEqual(result['unmapped_tracklet_ids'], unmapped)

    def test_duplicate_or_invalid_tracks_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate tracklet ID'):
            group_tracklets_dbscan([track('repeat'), track('repeat', (0, 0))])
        with self.assertRaisesRegex(ValueError, 'finite map XY'):
            group_tracklets_dbscan([track('invalid', (float('nan'), 1))])

    def test_capped_sampling_retains_original_points_and_time_endpoints(self):
        points = [(float(x), float(x % 7)) for x in range(200)]
        path = track('long', *points)
        sample = _sample_path(list(reversed(path['observations'])))
        self.assertEqual(len(sample), MAX_PATH_SAMPLES)
        np.testing.assert_array_equal(sample[[0, -1]], [points[0], points[-1]])
        self.assertTrue(all(tuple(point) in points for point in sample))
