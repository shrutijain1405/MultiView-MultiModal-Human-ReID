import copy
import json
import unittest

import numpy as np

from thermal_mosaic.alignment_diagnostics import DIAGNOSTIC_RULES, build_alignment_diagnostics


def translation(x, y=0):
    return [[1., 0., x], [0., 1., y], [0., 0., 1.]]


def fixture(candidate=False, heterogeneous=False):
    nodes = [{'frame_id': 0, 'width': 100, 'height': 80, 'relative_seconds': 0.},
             {'frame_id': 1, 'width': 200 if heterogeneous else 100,
              'height': 100 if heterogeneous else 80, 'relative_seconds': 2.}]
    pa = np.array([[20., 15.], [40., 15.], [40., 35.], [20., 35.], [60., 45.]])
    edges = [{'edge_id': 'e01', 'a': 0, 'b': 1, 'kind': 'temporal',
              'homography_a_to_b': translation(-5, -3),
              'points_a': pa.tolist(), 'points_b': (pa-[5, 3]).tolist()}]
    solution_nodes = []
    for fid in (0, 1):
        solution_nodes.append({'frame_id': fid, 'component_id': 1,
                               'initial_frame_to_component': translation(5*fid, 3*fid),
                               'frame_to_component': translation(7*fid, 3*fid),
                               'candidate_frame_to_component': translation(6*fid, 3*fid) if candidate else None})
    solution = {'nodes': solution_nodes,
                'components': [{'component_id': 1, 'anchor_frame_id': 0, 'node_ids': [0, 1],
                                'status': 'initialization_only', 'initialization': {'model': 'similarity'},
                                'optimization': {'success': False, 'accepted': False, 'nfev': 200}}]}
    return nodes, edges, solution


class AlignmentDiagnosticsTests(unittest.TestCase):
    def test_known_transforms_vectors_and_unaccepted_candidate(self):
        nodes, edges, solution = fixture(candidate=True)
        before = copy.deepcopy((nodes, edges, solution))
        result = build_alignment_diagnostics(nodes, edges, solution, [{'accepted': True}])
        record = result['edges'][0]
        self.assertAlmostEqual(record['residuals']['direct']['median_px'], 0., places=12)
        self.assertAlmostEqual(record['residuals']['initial']['median_px'], 0., places=12)
        self.assertAlmostEqual(record['residuals']['published']['median_px'], 2., places=12)
        self.assertAlmostEqual(record['residuals']['candidate']['median_px'], 1., places=12)
        self.assertFalse(record['candidate_accepted'])
        selected = result['selected_pairs'][0]
        np.testing.assert_allclose(selected['point_diagnostics']['published']['forward_vectors_px'],
                                   np.tile([-2., 0.], (5, 1)), atol=1e-12)
        np.testing.assert_allclose(selected['point_diagnostics']['published']['backward_vectors_px'],
                                   np.tile([2., 0.], (5, 1)), atol=1e-12)
        self.assertEqual(sum(item['count'] for item in selected['spatial_bins']['published']), 5)
        self.assertEqual(len(selected['spatial_bins']['published']), 16)
        component = result['components'][0]
        self.assertEqual((component['start_seconds'], component['end_seconds'], component['count']), (0., 2., 2))
        self.assertEqual(component['initialization_model'], 'similarity')
        self.assertFalse(component['optimization']['success'])
        self.assertEqual(result['frames'][1]['relative_seconds'], 2.)
        self.assertEqual(result['frames'][1]['residuals']['published']['count'], 5)
        self.assertEqual((nodes, edges, solution), before)
        json.dumps(result, allow_nan=False)

    def test_heterogeneous_dimensions_use_each_direction_target_diagonal(self):
        nodes, edges, solution = fixture(heterogeneous=True)
        result = build_alignment_diagnostics(nodes, edges, solution, [])
        stats = result['edges'][0]['residuals']['published']
        expected = 1/np.hypot(100, 80)+1/np.hypot(200, 100)
        self.assertAlmostEqual(stats['median_fraction'], expected, places=12)
        self.assertAlmostEqual(stats['median_px'], 2., places=12)
        condition = result['edges'][0]['conditioning']['published']
        self.assertTrue(condition['valid'])
        self.assertNotAlmostEqual(condition['native_condition'], condition['normalized_condition'])

    def test_missing_candidate_is_never_replaced_with_initialization(self):
        result = build_alignment_diagnostics(*fixture(), attempts=[])
        self.assertEqual(result['worst_edges'][0]['candidate'], [])
        for row in result['edges']+result['components']+result['frames']:
            stats = row['residuals']['candidate']
            self.assertFalse(stats['available'])
            self.assertEqual(stats['valid_count'], 0)
            self.assertIsNone(stats['median_px'])
            self.assertIsNone(stats['median_fraction'])
        pair = result['selected_pairs'][0]
        self.assertEqual(pair['point_diagnostics']['candidate']['errors_px'], [None]*5)
        self.assertEqual(pair['point_diagnostics']['candidate']['forward_vectors_px'], [None]*5)
        self.assertTrue(pair['residuals']['initial']['available'])

    def test_disconnected_components_and_isolated_frame(self):
        nodes, edges, solution = fixture()
        nodes.append({'frame_id': 10, 'width': 100, 'height': 80, 'relative_seconds': 20.})
        solution['nodes'].append({'frame_id': 10, 'component_id': 2,
                                  'frame_to_component': translation(0), 'initial_frame_to_component': translation(0)})
        solution['components'].append({'component_id': 2, 'anchor_frame_id': 10, 'node_ids': [10],
                                       'status': 'isolated', 'initialization': {}, 'optimization': {}})
        result = build_alignment_diagnostics(nodes, edges, solution, [])
        self.assertEqual(result['summary']['component_count'], 2)
        self.assertEqual(result['components'][1]['residuals']['published']['count'], 0)
        self.assertIsNone(result['components'][1]['residuals']['published']['median_px'])
        self.assertEqual(result['worst_edges'][1]['published'], [])
        self.assertEqual(result['frames'][2]['incident_edge_count'], 0)
        json.dumps(result, allow_nan=False)

    def test_rejects_malformed_observations_and_duplicate_ids(self):
        modifications = [lambda n, e, s: n.append(copy.deepcopy(n[0])),
                         lambda n, e, s: e.append(copy.deepcopy(e[0])),
                         lambda n, e, s: e[0].update(a=99),
                         lambda n, e, s: e[0].update(points_a=[]),
                         lambda n, e, s: e[0]['points_a'][0].__setitem__(0, float('nan')),
                         lambda n, e, s: e[0]['points_a'][0].__setitem__(0, 1000),
                         lambda n, e, s: e[0]['points_b'].pop(),
                         lambda n, e, s: s['nodes'].append(copy.deepcopy(s['nodes'][0]))]
        for change in modifications:
            nodes, edges, solution = fixture()
            change(nodes, edges, solution)
            with self.assertRaises(ValueError):
                build_alignment_diagnostics(nodes, edges, solution, [])

    def test_rejects_cross_component_edges_and_false_component_merges(self):
        nodes, edges, solution = fixture()
        solution['nodes'][1]['component_id'] = 2
        solution['components'][0]['node_ids'] = [0]
        solution['components'].append({'component_id': 2, 'anchor_frame_id': 1, 'node_ids': [1]})
        with self.assertRaisesRegex(ValueError, 'crosses recorded components'):
            build_alignment_diagnostics(nodes, edges, solution, [])
        nodes, edges, solution = fixture()
        with self.assertRaisesRegex(ValueError, 'disconnected measured graphs'):
            build_alignment_diagnostics(nodes, [], solution, [])

    def test_rejected_measured_edges_are_excluded_from_graph_pools_and_ranking(self):
        nodes, edges, solution = fixture(candidate=True)
        rejected_inside = copy.deepcopy(edges[0])
        rejected_inside['edge_id'] = 'rejected_inside'
        rejected_inside['points_b'] = (np.asarray(rejected_inside['points_b'])+[20., 0.]).tolist()
        rejected_cross = copy.deepcopy(edges[0])
        rejected_cross.update(edge_id='rejected_cross', b=10)
        edges.extend([rejected_inside, rejected_cross])
        nodes.append({'frame_id': 10, 'width': 100, 'height': 80, 'relative_seconds': 20.})
        solution['nodes'].append({'frame_id': 10, 'component_id': 2,
                                  'frame_to_component': translation(0), 'initial_frame_to_component': translation(0)})
        solution['components'].append({'component_id': 2, 'anchor_frame_id': 10, 'node_ids': [10]})
        solution['edges'] = [{'edge_id': 'e01', 'a': 0, 'b': 1}]
        solution['rejected_edges'] = [{'edge_id': 'rejected_inside'}, {'edge_id': 'rejected_cross'}]
        result = build_alignment_diagnostics(nodes, edges, solution, [])
        self.assertEqual(result['summary']['accepted_edge_count'], 1)
        self.assertEqual(result['summary']['measured_edge_count'], 3)
        self.assertEqual(set(result['rejected_measured_edge_ids']), {'rejected_inside', 'rejected_cross'})
        self.assertEqual(result['components'][0]['residuals']['published']['count'], 5)
        self.assertAlmostEqual(result['components'][0]['residuals']['published']['median_px'], 2., places=12)
        self.assertEqual(result['worst_edges'][0]['published'], ['e01'])
        self.assertEqual(result['worst_edges'][0]['candidate'], ['e01'])
        self.assertEqual(result['frames'][0]['incident_edge_count'], 1)
        self.assertEqual(result['frames'][0]['measured_incident_edge_count'], 3)
        self.assertEqual(result['frames'][0]['residuals']['published']['count'], 5)
        self.assertEqual(result['frames'][2]['incident_edge_count'], 0)
        self.assertEqual(len(result['selected_pairs']), 1)
        cross = next(edge for edge in result['edges'] if edge['edge_id'] == 'rejected_cross')
        self.assertTrue(cross['residuals']['direct']['available'])
        self.assertFalse(cross['residuals']['published']['available'])
        json.dumps(result, allow_nan=False)

    def test_solution_edge_duplicates_and_endpoint_conflicts_raise(self):
        for entries in [[{'edge_id': 'e01', 'a': 0, 'b': 1}]*2,
                        [{'edge_id': 'e01', 'a': 1, 'b': 0}]]:
            nodes, edges, solution = fixture()
            solution['edges'] = entries
            with self.assertRaises(ValueError):
                build_alignment_diagnostics(nodes, edges, solution, [])

    def test_rules_are_recorded_and_numpy_metadata_is_json_safe(self):
        nodes, edges, solution = fixture()
        solution['components'][0]['optimization']['nfev'] = np.int64(200)
        result = build_alignment_diagnostics(nodes, edges, solution, [])
        self.assertEqual(result['rules'], DIAGNOSTIC_RULES)
        self.assertEqual(result['rules']['worst_edges_per_component'], 5)
        self.assertEqual(result['rules']['spatial_grid_shape'], [4, 4])
        json.dumps(result, allow_nan=False)

    def test_collinear_points_are_reported_as_degenerate_without_suppressing_errors(self):
        nodes, edges, solution = fixture()
        pa = np.array([[20., 20.], [25., 20.], [30., 20.], [35., 20.]])
        edges[0].update(points_a=pa.tolist(), points_b=(pa-[5, 3]).tolist())
        result = build_alignment_diagnostics(nodes, edges, solution, [])
        self.assertEqual(result['edges'][0]['correspondence_geometry'], {'source_rank': 1, 'target_rank': 1})
        self.assertEqual(result['edges'][0]['residuals']['direct']['valid_count'], 4)

    def test_horizon_projections_remain_counted_and_json_null(self):
        nodes, edges, solution = fixture()
        edges[0]['homography_a_to_b'] = [[1., 0., 0.], [0., 1., 0.], [-.05, 0., 1.]]
        result = build_alignment_diagnostics(nodes, edges, solution, [])
        stats = result['edges'][0]['residuals']['direct']
        self.assertEqual(stats['count'], 5)
        self.assertEqual(stats['valid_count'], 3)
        self.assertFalse(stats['valid'])
        pair = result['selected_pairs'][0]['point_diagnostics']['direct']
        self.assertEqual(len(pair['errors_px']), 5)
        self.assertEqual(sum(value is None for value in pair['errors_px']), 2)
        json.dumps(result, allow_nan=False)

    def test_invalid_stored_transform_is_unavailable(self):
        nodes, edges, solution = fixture(candidate=True)
        solution['nodes'][1]['candidate_frame_to_component'] = [[0.]*3]*3
        result = build_alignment_diagnostics(nodes, edges, solution, [])
        self.assertFalse(result['edges'][0]['residuals']['candidate']['available'])
        self.assertIsNone(result['components'][0]['residuals']['candidate']['p90_fraction'])
        self.assertEqual(result['validation']['warnings'][0]['reason'], 'singular_transform')

    def test_worst_edges_use_frame_id_ties_and_a_five_edge_cap(self):
        nodes, edges, solution = fixture(candidate=True)
        edges = []
        prototype = copy.deepcopy(solution['nodes'][1])
        base_edge = fixture()[1][0]
        for fid in range(1, 8):
            if fid > 1:
                nodes.append({**nodes[1], 'frame_id': fid, 'relative_seconds': float(fid)})
                solution['nodes'].append({**prototype, 'frame_id': fid})
            edges.append({**base_edge, 'edge_id': f'edge_{8-fid}', 'b': fid})
        solution['components'][0]['node_ids'] = list(range(8))
        result = build_alignment_diagnostics(nodes, list(reversed(edges)), solution, [])
        expected = [f'edge_{8-fid}' for fid in range(1, 6)]
        self.assertEqual(result['worst_edges'][0]['published'], expected)
        self.assertEqual(result['worst_edges'][0]['candidate'], expected)
        self.assertEqual([row['b'] for row in result['selected_pairs']], list(range(1, 6)))


if __name__ == '__main__':
    unittest.main()
