import unittest

from thermal_mosaic.tracklet_appearance_grouping import merge_appearance_groups


def _baseline(*partition):
    groups = [{'group_id': f'G{index:03d}', 'tracklet_ids': list(members)}
              for index, members in enumerate(partition, 1)]
    return {'groups': groups, 'membership': {member: group['group_id'] for group in groups
                                           for member in group['tracklet_ids']},
            'threshold_px': 30.0, 'policy': {'method': 'complete_linkage'}, 'unmapped_tracklet_ids': ['off-map']}


class TrackletAppearanceGroupingTest(unittest.TestCase):
    def test_distant_pair_blocks_chain_without_sift_match(self):
        baseline = _baseline('ab', 'c')
        edges = {(0, 1): 11.0, (1, 2): 23.0}
        calls = []

        def compare(first, second):
            calls.append((first, second))
            return {'passed': False, 'status': 'insufficient_features'}

        result = merge_appearance_groups(baseline, 'abc', edges, compare, threshold_px=30.0)
        self.assertEqual(result['membership'], baseline['membership'])
        self.assertEqual(calls, [('a', 'c')])
        self.assertEqual(result['appearance']['merge_attempts'][0]['blocking_tracklet_pair'], ['a', 'c'])

    def test_verified_distant_pair_bridges_and_records_real_distance(self):
        baseline = _baseline('ab', 'c', 'd')
        edges = {(0, 1): 11.0, (1, 2): 23.0}
        calls = []

        def compare(first, second):
            calls.append((first, second))
            return {'passed': True, 'distance_px': 34.0}

        result = merge_appearance_groups(baseline, 'abcd', edges, compare, threshold_px=30.0)
        self.assertEqual(result['membership'], {'a': 'G001', 'b': 'G001', 'c': 'G001', 'd': 'G003'})
        self.assertEqual(result['unmapped_tracklet_ids'], ['off-map'])
        self.assertEqual(calls, [('a', 'c')])
        group = result['groups'][0]
        self.assertEqual(group['baseline_group_ids'], ['G001', 'G002'])
        self.assertEqual(group['diameter_px'], 34.0)
        self.assertIn({'tracklet_ids': ['a', 'c'], 'distance_px': 34.0, 'verification': 'sift'}, group['pair_distances'])
        self.assertTrue(result['appearance']['merge_attempts'][0]['accepted'])

    def test_all_distant_cross_pairs_must_pass(self):
        baseline = _baseline('ab', 'c', 'd')
        edges = {(0, 1): 11.0, (1, 2): 12.0, (2, 3): 15.0}
        calls = []

        def compare(first, second):
            calls.append((first, second))
            if (first, second) == ('b', 'd'):
                return {'passed': False}
            return {'passed': True, 'distance_px': 34.0}

        result = merge_appearance_groups(baseline, 'abcd', edges, compare, threshold_px=30.0)
        self.assertEqual(calls, [('a', 'c'), ('a', 'd'), ('b', 'd')])
        self.assertEqual(result['membership'], {'a': 'G001', 'b': 'G001', 'c': 'G001', 'd': 'G003'})

    def test_rejection_is_cached_when_candidate_cluster_grows(self):
        baseline = _baseline('ab', 'c', 'de')
        edges = {(0, 1): 11.0, (1, 2): 12.0, (2, 3): 15.0, (2, 4): 20.0, (3, 4): 8.0}
        calls = []

        def compare(first, second):
            calls.append((first, second))
            return {'passed': False}

        result = merge_appearance_groups(baseline, 'abcde', edges, compare, threshold_px=30.0)
        self.assertEqual(calls, [('a', 'c')])
        self.assertEqual([attempt['accepted'] for attempt in result['appearance']['merge_attempts']], [False, True, False])
        self.assertEqual(result['membership'], {'a': 'G001', 'b': 'G001', 'c': 'G002', 'd': 'G002', 'e': 'G002'})


if __name__ == '__main__':
    unittest.main()
