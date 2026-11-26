import json
import unittest

import numpy as np

from thermal_mosaic.tracklet_grouping import GROUP_DISTANCE_PX, MAX_PATH_SAMPLES, _sample_path, group_tracklets


def track(tracklet_id, *points):
    return {'tracklet_id': tracklet_id, 'observations': [
        {'frame_id': i, 'timestamp_seconds': float(i), 'map_xy': point} for i, point in enumerate(points, 1)
    ]}


class TrackletGroupingTests(unittest.TestCase):
    def test_complete_linkage_disallows_chaining(self):
        tracks = [track('a', (0, 0)), track('b', (20, 0)), track('c', (40, 0))]
        result = group_tracklets(tracks)
        self.assertEqual(result, group_tracklets(list(reversed(tracks))))
        self.assertNotEqual(result['membership']['a'], result['membership']['c'])
        self.assertEqual([len(group['tracklet_ids']) for group in result['groups']], [2, 1])
        self.assertEqual(result['groups'][0]['diameter_px'], 20.0)

    def test_fixed_cutoff_includes_boundary_and_excludes_farther_points(self):
        cutoff = GROUP_DISTANCE_PX
        result = group_tracklets([track('a', (0, 0)), track('b', (cutoff, 0)), track('c', (2 * cutoff + .001, 0))])
        self.assertEqual(result['threshold_px'], cutoff)
        self.assertEqual(result['groups'][0]['tracklet_ids'], ['a', 'b'])
        self.assertEqual(result['groups'][0]['pair_distances'], [{'tracklet_ids': ['a', 'b'], 'distance_px': cutoff}])
        self.assertEqual(result['groups'][1]['tracklet_ids'], ['c'])

    def test_grid_preserves_exact_cutoff_across_negative_cells(self):
        cutoff = GROUP_DISTANCE_PX
        tracks = [track('a', (-1e-15, -60)), track('b', (cutoff, -60)),
                  track('c', (-1e12, -60)), track('d', (-1e12 + cutoff, -60))]
        result = group_tracklets(tracks)
        self.assertEqual([group['tracklet_ids'] for group in result['groups']], [['a', 'b'], ['c', 'd']])
        self.assertEqual([group['diameter_px'] for group in result['groups']], [cutoff, cutoff])

    def test_symmetric_path_distance_rejects_short_overlap(self):
        long = track('long', *((float(x), 0) for x in range(0, 250, 10)))
        short = track('short', (0, 0), (10, 0))
        result = group_tracklets([short, long])
        self.assertNotEqual(result['membership']['long'], result['membership']['short'])

    def test_percentile_ignores_one_isolated_outlier_among_many_observations(self):
        source = [(float(x), 0) for x in range(0, 100, 10)]
        with_outlier = [(x, 6.0) for x, _ in source[:-1]] + [(450, 450)]
        result = group_tracklets([track('a', *source), track('b', *with_outlier)])
        self.assertEqual(len(result['groups']), 1)
        self.assertAlmostEqual(result['groups'][0]['diameter_px'], 6.0)

    def test_empty_unmapped_single_and_invalid_tracklets(self):
        self.assertEqual(group_tracklets([])['groups'], [])
        result = group_tracklets([track('unmapped'), track('one', (0, 0))])
        self.assertEqual(result['unmapped_tracklet_ids'], ['unmapped'])
        self.assertEqual(result['membership'], {'one': 'G001'})
        self.assertEqual(result['groups'][0]['diameter_px'], 0.0)
        json.dumps(result, allow_nan=False)
        with self.assertRaisesRegex(ValueError, 'Duplicate tracklet ID'):
            group_tracklets([track('repeat'), track('repeat', (0, 0))])
        with self.assertRaisesRegex(ValueError, 'finite map XY'):
            group_tracklets([track('invalid', (float('nan'), 1))])

    def test_capped_sampling_retains_original_points_and_time_endpoints(self):
        points = [(float(x), float(x % 7)) for x in range(200)]
        path = track('long', *points)
        sample = _sample_path(list(reversed(path['observations'])))
        self.assertEqual(len(sample), MAX_PATH_SAMPLES)
        np.testing.assert_array_equal(sample[[0, -1]], [points[0], points[-1]])
        self.assertTrue(all(tuple(point) in points for point in sample))
