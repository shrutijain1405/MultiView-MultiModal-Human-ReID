"""Appearance retrieval and independent temporal-neighbor corroboration."""

import json
import unittest

import numpy as np

from thermal_mosaic.revisit_candidates import corroborate_candidate, propose_candidates


def nodes(count, spacing=5., split=None):
    return [{'frame_id': i + 1, 'relative_seconds': i * spacing,
             'segment_id': 1 if split is None or i < split else 2,
             'width': 200, 'height': 160} for i in range(count)]


def translation(x, y=0):
    return np.array([[1., 0, x], [0, 1., y], [0, 0, 1.]])


def edge(a, b, matrix):
    return {'a': a, 'b': b, 'homography_a_to_b': matrix.tolist(), 'diagnostic_pass': True}


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.patterns = [rng.uniform(0, 150, (45, 128)).astype(np.float32) for _ in range(3)]

    def loader(self, fid):
        return self.patterns[(fid - 1) % 3]

    def test_deterministic_temporal_exclusion_dedup_and_descriptor_caps(self):
        frames = nodes(18)
        temporal = [edge(i, i + 1, np.eye(3)) for i in range(1, 18)]
        config = {'seed': 23, 'vocabulary_size': 12, 'max_training_descriptors': 100,
                  'training_descriptors_per_frame': 8, 'redundancy_stride': 5}
        first = propose_candidates(frames, self.loader, temporal, config)
        self.assertEqual(first, propose_candidates(frames, self.loader, temporal, config))
        pairs = [(p['a'], p['b']) for p in first['candidates']]
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertTrue(all(a < b and b != a + 1 for a, b in pairs))
        for candidate in first['candidates']:
            if candidate['kind'] == 'revisit':
                self.assertGreaterEqual((candidate['b'] - candidate['a']) * 5., 10.)
        self.assertLessEqual(first['retrieval']['training_descriptors'], 100)
        self.assertLessEqual(first['retrieval']['vocabulary_size'], 12)
        self.assertEqual(first['retrieval']['descriptor_loader_calls'], 36)
        json.dumps(first, allow_nan=False)
        self.assertEqual(first, propose_candidates(frames, self.loader, temporal, {**config, 'parent_orchestration_setting': True}))

    def test_bridge_priority_and_total_budget(self):
        frames = nodes(10, spacing=1., split=5)
        result = propose_candidates(frames, self.loader, [], {'max_candidates': 4, 'vocabulary_size': 4})
        self.assertEqual(len(result['candidates']), 4)
        self.assertTrue(all(c['kind'] == 'bridge' for c in result['candidates']))
        self.assertEqual((result['candidates'][0]['a'], result['candidates'][0]['b']), (5, 6))
        self.assertGreater(result['retrieval']['budget_excluded'], 0)

    def test_missing_descriptors_preserve_structural_candidates(self):
        result = propose_candidates(nodes(8, split=4), lambda fid: None, [])
        self.assertEqual(result['retrieval']['training_descriptors'], 0)
        self.assertEqual(result['retrieval']['vocabulary_size'], 0)
        self.assertTrue(any(c['kind'] == 'bridge' for c in result['candidates']))
        self.assertTrue(any(c['kind'] == 'redundant' for c in result['candidates']))
        self.assertFalse(any(c['kind'] == 'revisit' for c in result['candidates']))

    def test_existing_pairs_are_excluded_even_when_retrieval_scores_high(self):
        frames = nodes(8, spacing=20.)
        existing = [edge(1, 4, np.eye(3)), edge(1, 3, np.eye(3))]
        result = propose_candidates(frames, self.loader, existing, {'vocabulary_size': 6})
        self.assertNotIn((1, 4), {(c['a'], c['b']) for c in result['candidates']})
        self.assertNotIn((1, 3), {(c['a'], c['b']) for c in result['candidates']})

    def test_empty_nodes_single_descriptor_and_validation(self):
        self.assertEqual(propose_candidates([], lambda fid: None, [])['candidates'], [])
        result = propose_candidates(nodes(1), lambda fid: np.ones((1, 128), np.float32), [])
        self.assertEqual(result['retrieval']['vocabulary_size'], 1)
        for config in ({'max_candidates': 1501}, {'vocabulary_size': 129}, {'seed': True},
                       {'min_temporal_separation_seconds': float('nan')}, {'cycle_median_fraction': 0},
                       {'min_cycle_points': 11}, {'max_histogram_bytes': 1}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                propose_candidates(nodes(2), self.loader, [], config)


class CorroborationTests(unittest.TestCase):
    def setUp(self):
        self.nodes = {node['frame_id']: node for node in nodes(6, spacing=20., split=3)}
        self.edges = [edge(1, 2, translation(2)), edge(2, 3, translation(3)),
                      edge(4, 5, translation(4)), edge(5, 6, translation(5))]
        self.points = np.array([(x, y) for y in (40, 60, 80, 100) for x in (40, 60, 80, 100)], np.float64)
        self.candidate = translation(10)
        self.calls = []

    def verifier(self, a, b):
        self.calls.append((a, b))
        a_shift = {1: -2, 3: 3}[a]
        b_shift = {4: -4, 6: 5}[b]
        matrix = translation(b_shift + 10 - a_shift)
        return {'diagnostic_pass': True, 'failure_reasons': [], 'method': 'sift',
                'inliers': 16, 'homography_a_to_b': matrix.tolist()}

    def test_consistent_cycle_accepts_one_independent_support(self):
        result = corroborate_candidate(2, 5, self.candidate, self.points, self.nodes, self.edges, self.verifier)
        self.assertTrue(result['accepted'])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(result['support_edges']), 1)
        self.assertEqual(result['checks'][0]['visible_cycle_points'], 16)
        self.assertAlmostEqual(result['checks'][0]['median_cycle_error_px'], 0.)
        self.assertNotIn(self.calls[0], [(2, 5), (5, 2)])

    def test_false_cycle_rejected_despite_passing_independent_fit(self):
        def false_match(a, b):
            result = self.verifier(a, b)
            result['homography_a_to_b'][0][2] += 25
            return result
        result = corroborate_candidate(2, 5, self.candidate, self.points, self.nodes, self.edges, false_match)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['support_edges'], [])
        self.assertEqual(len(result['checks']), 4)
        self.assertTrue(all(c['reason'] == 'independent_cycle_disagrees' for c in result['checks']))

    def test_noncommuting_projective_cycle_and_false_loop(self):
        # Independent world-to-image transforms make multiplication-order errors
        # observable; translations alone commute and cannot expose that bug.
        transforms = {
            1: np.array([[1.02, .03, -4], [-.02, .99, 3], [.0001, -.00004, 1]]),
            2: np.array([[1., .02, 2], [-.01, 1., 0], [.00008, .00003, 1]]),
            3: np.array([[.98, -.03, 5], [.04, 1.01, 1], [-.00006, .00002, 1]]),
            4: np.array([[1.01, .04, 12], [-.02, .97, -2], [.00007, -.00003, 1]]),
            5: np.array([[1.03, -.02, 15], [.01, 1.02, 4], [.00002, .00009, 1]]),
            6: np.array([[.99, .01, 18], [.03, 1., 6], [-.00004, .00005, 1]]),
        }
        mapping = lambda a, b: transforms[b] @ np.linalg.inv(transforms[a])
        temporal = [edge(a, b, mapping(a, b)) for a, b in ((1, 2), (2, 3), (4, 5), (5, 6))]
        def independent(a, b):
            return {'diagnostic_pass': True, 'failure_reasons': [], 'method': 'independent_sift',
                    'inliers': 16, 'homography_a_to_b': mapping(a, b).tolist()}
        correct = corroborate_candidate(2, 5, mapping(2, 5), self.points, self.nodes, temporal, independent)
        self.assertTrue(correct['accepted'])
        self.assertLess(correct['checks'][0]['p90_cycle_error_px'], 1e-10)
        false = corroborate_candidate(2, 5, translation(25) @ mapping(2, 5), self.points,
                                       self.nodes, temporal, independent)
        self.assertFalse(false['accepted'])
        self.assertEqual(false['support_edges'], [])
        self.assertTrue(all(c['reason'] == 'independent_cycle_disagrees' for c in false['checks']))

    def test_missing_neighbors_and_insufficient_visible_points_refuse(self):
        result = corroborate_candidate(2, 5, self.candidate, self.points, self.nodes, [], self.verifier)
        self.assertFalse(result['accepted'])
        self.assertEqual(self.calls, [])
        self.assertEqual(result['checks'][0]['reason'], 'insufficient_temporal_neighbor_support')
        result = corroborate_candidate(2, 5, self.candidate, self.points[:5], self.nodes, self.edges, self.verifier)
        self.assertEqual(result['checks'][0]['reason'], 'insufficient_candidate_inlier_points')
        border_points = np.array([(x, y) for y in (40, 60, 80, 100) for x in (185, 190, 195, 199)])
        result = corroborate_candidate(2, 5, self.candidate, border_points, self.nodes, self.edges, self.verifier)
        self.assertFalse(result['accepted'])
        self.assertTrue(all(c['reason'] == 'insufficient_visible_cycle_support' for c in result['checks']))

    def test_inverse_direction_temporal_edges_and_candidate(self):
        reverse_edges = [edge(e['b'], e['a'], np.linalg.inv(e['homography_a_to_b'])) for e in self.edges]
        result = corroborate_candidate(2, 5, self.candidate, self.points, self.nodes, reverse_edges, self.verifier)
        self.assertTrue(result['accepted'])
        def reverse_verifier(a, b):
            forward = self.verifier(b, a)
            forward['homography_a_to_b'] = np.linalg.inv(forward['homography_a_to_b']).tolist()
            return forward
        result = corroborate_candidate(5, 2, np.linalg.inv(self.candidate), self.points + (10, 0),
                                       self.nodes, reverse_edges, reverse_verifier)
        self.assertTrue(result['accepted'])
        self.assertAlmostEqual(result['checks'][0]['median_cycle_error_px'], 0.)

    def test_budget_exhaustion_stops_and_does_not_accept(self):
        for reason in ('budget_exhausted', 'pair_check_budget_exhausted'):
            with self.subTest(reason=reason):
                calls = []
                def exhausted(a, b):
                    calls.append((a, b))
                    return {'diagnostic_pass': False, 'failure_reasons': [reason]}
                result = corroborate_candidate(2, 5, self.candidate, self.points, self.nodes, self.edges, exhausted)
                self.assertFalse(result['accepted'])
                self.assertEqual(len(calls), 1)
                self.assertEqual(result['support_edges'], [])

    def test_only_direct_neighbors_and_no_reversed_candidate_support(self):
        close_nodes = {node['frame_id']: node for node in nodes(2)}
        result = corroborate_candidate(1, 2, translation(2), self.points, close_nodes,
                                       [edge(1, 2, translation(2))], lambda a, b: self.fail('Reversed candidate is not independent'))
        self.assertFalse(result['accepted'])
        self.assertEqual(result['checks'][0]['reason'], 'insufficient_independent_neighbor_pairs')
        triangle_nodes = {node['frame_id']: node for node in nodes(3)}
        result = corroborate_candidate(1, 2, translation(2), self.points, triangle_nodes,
                                       [edge(1, 2, translation(2)), edge(2, 3, translation(3))],
                                       lambda a, b: self.fail('A triangle reusing a candidate endpoint is not independent'))
        self.assertFalse(result['accepted'])
        self.assertEqual(result['checks'][0]['reason'], 'insufficient_independent_neighbor_pairs')
        # An edge to a nonadjacent keyframe must not bypass the missing direct neighbor.
        result = corroborate_candidate(2, 5, self.candidate, self.points, self.nodes,
                                       [edge(1, 3, translation(5)), edge(4, 6, translation(9))], self.verifier)
        self.assertFalse(result['accepted'])


if __name__ == '__main__':
    unittest.main()
