import copy
import json
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from thermal_mosaic import global_geometry as g
from thermal_mosaic.similarity_validation import prepare_similarity_validation, evaluate_similarity_validation, _split, _stats, _evidence


def fixture(count=100):
    rng = np.random.default_rng(2026)
    pa = rng.uniform([40, 40], [260, 180], (count, 2))
    pb = pa + [10, 5]
    nodes = [{'frame_id': i, 'width': 320, 'height': 240} for i in (1, 2)]
    edge = {'edge_id': 'edge', 'a': 1, 'b': 2, 'kind': 'revisit',
            'points_a': pa.tolist(), 'points_b': pb.tolist(),
            'homography_a_to_b': [[1, 0, 99], [0, 1, -99], [0, 0, 1]]}
    return nodes, [edge]


class SimilarityValidationTests(unittest.TestCase):
    def test_partition_reproducible_disjoint_and_spatial(self):
        nodes, edges = fixture()
        before = copy.deepcopy(edges)
        training, split = prepare_similarity_validation(nodes, edges)
        self.assertEqual((training, split), prepare_similarity_validation(nodes, edges))
        row = split['edges'][0]
        self.assertEqual(row['withheld_count'], 20)
        self.assertEqual(row['training_count'], 80)
        self.assertFalse(set(row['training_indices']) & set(row['withheld_indices']))
        self.assertEqual(sorted(row['training_indices']+row['withheld_indices']), list(range(100)))
        self.assertEqual(training[0]['points_a'], [edges[0]['points_a'][i] for i in row['training_indices']])
        self.assertEqual(edges, before)
        cells = {(int(edges[0]['points_a'][i][0]/80), int(edges[0]['points_a'][i][1]/60)) for i in row['withheld_indices']}
        self.assertGreaterEqual(len(cells), 4)

    def test_saved_full_data_homography_is_never_reused(self):
        nodes, edges = fixture()
        training, split = prepare_similarity_validation(nodes, edges)
        edges[0]['homography_a_to_b'] = None
        self.assertEqual((training, split), prepare_similarity_validation(nodes, edges))
        np.testing.assert_allclose(training[0]['homography_a_to_b'], [[1, 0, 10], [0, 1, 5], [0, 0, 1]], atol=1e-10)

    def test_training_fit_matches_only_training_coordinates(self):
        nodes, edges = fixture()
        rng = np.random.default_rng(9)
        edges[0]['points_b'] = (np.asarray(edges[0]['points_b'])+rng.normal(0, 1, (100, 2))).tolist()
        training, split = prepare_similarity_validation(nodes, edges)
        indexed, _, _ = g._validate(nodes, [], g._settings(None))
        chosen = split['edges'][0]['training_indices']
        a, _ = g._project(np.asarray(edges[0]['points_a'])[chosen], indexed[1]['_C'])
        b, _ = g._project(np.asarray(edges[0]['points_b'])[chosen], indexed[2]['_C'])
        capped = g._spatial_indices(a, 64)
        expected = indexed[2]['_Ci'] @ g._fit_similarity(a[capped], b[capped], .003) @ indexed[1]['_C']
        np.testing.assert_allclose(training[0]['homography_a_to_b'], expected, atol=1e-12)

    def test_duplicates_and_row_permutations_preserve_group_membership(self):
        nodes, edges = fixture(20)
        edge = edges[0]
        edge['points_a'] += edge['points_a'][:5]
        edge['points_b'] += edge['points_b'][:5]
        train, held = _split(edge, nodes[0])
        for i in range(5):
            self.assertEqual(i in held, i+20 in held)
        order = np.random.default_rng(3).permutation(25)
        permuted = {**edge, 'points_a': [edge['points_a'][i] for i in order],
                    'points_b': [edge['points_b'][i] for i in order]}
        _, shuffled = _split(permuted, nodes[0])
        self.assertEqual({tuple(edge['points_a'][i]+edge['points_b'][i]) for i in held},
                         {tuple(permuted['points_a'][i]+permuted['points_b'][i]) for i in shuffled})

    def test_small_or_degenerate_edges_do_not_force_a_holdout(self):
        nodes, edges = fixture(6)
        training, split = prepare_similarity_validation(nodes, edges)
        self.assertEqual(split['edges'][0]['withheld_indices'], [])
        self.assertEqual(len(training), 1)
        edges[0]['points_a'] = [[50, 50]]*6
        training, split = prepare_similarity_validation(nodes, edges)
        self.assertEqual(training, [])
        self.assertEqual(split['edges'][0]['reason'], 'degenerate_training_geometry')

    def test_invalid_metadata_and_coordinates_rejected(self):
        nodes, edges = fixture()
        for bad in (True, 1.5, 99):
            broken = copy.deepcopy(edges)
            broken[0]['a'] = bad
            with self.assertRaises(ValueError):
                prepare_similarity_validation(nodes, broken)
        edges[0]['points_a'][0][0] = float('nan')
        with self.assertRaises(ValueError):
            prepare_similarity_validation(nodes, edges)

    def test_evaluation_direction_counts_and_input_integrity(self):
        nodes, edges = fixture()
        training, split = prepare_similarity_validation(nodes, edges)
        solution = g.solve_global_alignment(nodes, training)
        validation = evaluate_similarity_validation(nodes, edges, solution, split)
        row = validation['edges'][0]
        self.assertEqual(row['withheld']['retained']['count'], 20)
        self.assertLess(row['withheld']['retained']['p90_px'], 1e-8)
        self.assertEqual(validation['components'][0]['evidence']['status'], 'inconclusive')
        json.dumps(validation, allow_nan=False)
        edges[0]['points_b'][0][0] += 1
        with self.assertRaises(ValueError):
            evaluate_similarity_validation(nodes, edges, solution, split)

    def test_invalid_candidate_is_not_improved_by_missing_residuals(self):
        nodes, edges = fixture()
        training, split = prepare_similarity_validation(nodes, edges)
        solution = g.solve_global_alignment(nodes, training)
        solution['nodes'][1]['candidate_valid'] = False
        validation = evaluate_similarity_validation(nodes, edges, solution, split)
        self.assertFalse(validation['edges'][0]['withheld']['candidate']['valid'])
        self.assertEqual(validation['components'][0]['evidence']['status'], 'unavailable')

    def test_fixed_evidence_rule_reports_gain_regression_and_mixed_tail(self):
        def assessment(before, after, tail_after=None):
            first, second = _stats([before]*10, [before/400]*10, 10), _stats([after]*10, [after/400]*10, 10)
            rows = [{'withheld_count': 10, 'withheld': {'initial': first, 'candidate': second}} for _ in range(8)]
            stats = {'initial': dict(first), 'candidate': dict(second)}
            if tail_after is not None:
                stats['candidate']['p90_fraction'] = tail_after
            return _evidence(rows, stats)
        self.assertEqual(assessment(3, 1)['status'], 'improved')
        self.assertEqual(assessment(1, 3)['status'], 'regressed')
        self.assertEqual(assessment(3, 1, 1)['status'], 'inconclusive')

    def test_tampered_partition_rejected(self):
        nodes, edges = fixture()
        training, split = prepare_similarity_validation(nodes, edges)
        solution = g.solve_global_alignment(nodes, training)
        split['edges'][0]['withheld_indices'][0] = split['edges'][0]['training_indices'][0]
        with self.assertRaises(ValueError):
            evaluate_similarity_validation(nodes, edges, solution, split)


if __name__ == '__main__':
    unittest.main()
