"""Graph subdivision tests use stub direct fits, independent of image content."""
import unittest
from unittest.mock import patch

from thermal_mosaic.keyframe_path import verify_keyframe_path


class KeyframePathTests(unittest.TestCase):
    @staticmethod
    def buffer(count):
        return [({'frame_id': index + 1, 'timestamp_seconds': index * 0.2}, {'index': index})
                for index in range(count)]

    @staticmethod
    def diagnostic(passed, a, b):
        return {'diagnostic_pass': passed, 'failure_reasons': [] if passed else ['too_few_inliers'],
                'method': 'direct_sift', 'endpoint_order': [a, b],
                'homography_a_to_b': [[1, 0, b-a], [0, 1, 0], [0, 0, 1]] if passed else None}

    def test_passing_endpoints_need_only_one_check(self):
        samples = self.buffer(7)
        with patch('thermal_mosaic.keyframe_path.verify_keyframe_pair',
                   side_effect=lambda a, b, cfg: self.diagnostic(True, a['index'], b['index'])) as verify:
            result = verify_keyframe_path(samples, {'seed': 4})
        self.assertEqual(verify.call_count, 1)
        self.assertEqual([(r['a_index'], r['b_index']) for r in result['leaves']], [(0, 6)])
        self.assertIs(result['checks'][0], result['leaves'][0])
        self.assertTrue(result['checks'][0]['is_leaf'])

    def test_failed_long_link_inserts_midpoint_in_original_direction(self):
        config = {'seed': 2}
        def fit(a, b, cfg):
            self.assertIs(cfg, config)
            self.assertLess(a['index'], b['index'])
            return self.diagnostic(b['index']-a['index'] <= 2, a['index'], b['index'])
        with patch('thermal_mosaic.keyframe_path.verify_keyframe_pair', side_effect=fit):
            result = verify_keyframe_path(self.buffer(5), config)
        self.assertEqual([(r['a_index'], r['b_index']) for r in result['checks']], [(0, 4), (0, 2), (2, 4)])
        self.assertFalse(result['checks'][0]['is_leaf'])
        self.assertEqual([(r['a_index'], r['b_index']) for r in result['leaves']], [(0, 2), (2, 4)])
        self.assertTrue(all(r['diagnostic']['diagnostic_pass'] for r in result['leaves']))
        self.assertTrue(all(r['diagnostic']['endpoint_order'] == [r['a_index'], r['b_index']]
                            for r in result['checks']))

    def test_failed_adjacent_leaf_is_not_promoted(self):
        def fit(a, b, cfg):
            passed = b['index'] - a['index'] == 1 and a['index'] != 1
            return self.diagnostic(passed, a['index'], b['index'])
        with patch('thermal_mosaic.keyframe_path.verify_keyframe_pair', side_effect=fit):
            result = verify_keyframe_path(self.buffer(4))
        self.assertEqual([(r['a_index'], r['b_index']) for r in result['leaves']], [(0, 1), (1, 2), (2, 3)])
        self.assertEqual([r['diagnostic']['diagnostic_pass'] for r in result['leaves']], [True, False, True])
        self.assertIsNone(result['leaves'][1]['diagnostic']['homography_a_to_b'])

    def test_all_failures_hit_exact_linear_check_bound(self):
        for count in (2, 3, 8, 17):
            with patch('thermal_mosaic.keyframe_path.verify_keyframe_pair',
                       side_effect=lambda a, b, cfg: self.diagnostic(False, a['index'], b['index'])) as verify:
                result = verify_keyframe_path(self.buffer(count))
            self.assertEqual(verify.call_count, 2 * count - 3)
            self.assertEqual(len(result['checks']), 2 * count - 3)
            self.assertEqual(len(result['leaves']), count - 1)
            self.assertEqual([(r['a_index'], r['b_index']) for r in result['leaves']],
                             [(i, i+1) for i in range(count-1)])
            self.assertTrue(all(not r['diagnostic']['diagnostic_pass'] for r in result['leaves']))

    def test_singleton_and_invalid_buffers(self):
        with patch('thermal_mosaic.keyframe_path.verify_keyframe_pair') as verify:
            self.assertEqual(verify_keyframe_path(self.buffer(1)), {'checks': [], 'leaves': []})
            verify.assert_not_called()
        for samples in ([], [({},)], [(None, {})], [({}, None)]):
            with self.assertRaises(ValueError):
                verify_keyframe_path(samples)


if __name__ == '__main__':
    unittest.main()
