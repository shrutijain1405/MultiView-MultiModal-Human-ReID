"""Measured synthetic loops exercise gauge, optimization, and safe failures."""
import copy
import json
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares as scipy_least_squares

from thermal_mosaic.global_geometry import solve_global_alignment


def project(points, matrix):
    q = np.column_stack((points, np.ones(len(points)))) @ np.asarray(matrix).T
    return q[:, :2] / q[:, 2, None]


def translation(x, y):
    return np.array([[1., 0., x], [0., 1., y], [0., 0., 1.]])


def node(frame_id, width=320, height=240):
    return {'frame_id': frame_id, 'width': width, 'height': height}


def grid():
    x, y = np.meshgrid(np.linspace(100, 250, 7), np.linspace(45, 180, 7))
    return np.column_stack((x.ravel(), y.ravel()))


def edge(a, b, ga, gb, points=None, bias=0., kind='temporal'):
    points = grid() if points is None else points
    relative = np.linalg.inv(gb) @ ga
    measured = translation(bias, -bias/2) @ relative
    return {'a': a, 'b': b, 'homography_a_to_b': measured.tolist(),
            'points_a': points.tolist(), 'points_b': project(points, relative).tolist(),
            'kind': kind, 'edge_id': f'{a}-{b}'}


class GlobalGeometryTests(unittest.TestCase):
    def assert_json_finite(self, result):
        json.dumps(result, allow_nan=False)

    def test_native_gauge_direction_variable_sizes_and_inverse(self):
        ga, gb = np.eye(3), translation(42, 13)
        result = solve_global_alignment([node(9, 450, 290), node(3)], [edge(3, 9, ga, gb)])
        self.assertEqual(result['components'][0]['anchor_frame_id'], 3)
        self.assertEqual(result['components'][0]['status'], 'optimized')
        by_id = {item['frame_id']: item for item in result['nodes']}
        np.testing.assert_allclose(by_id[3]['frame_to_component'], ga, atol=1e-10)
        native = np.asarray(by_id[9]['frame_to_component'])
        np.testing.assert_allclose(native / native[2, 2], gb, atol=1e-7)
        np.testing.assert_allclose(np.asarray(by_id[9]['component_to_frame']) @ native,
                                   np.eye(3), atol=1e-10)
        corners = np.array([[0, 0], [449, 0], [449, 289], [0, 289]])
        np.testing.assert_allclose(by_id[9]['corners'], project(corners, gb), atol=1e-7)
        self.assert_json_finite(result)

    def test_loop_optimizes_actual_points_not_supplied_biased_homographies(self):
        theta = np.deg2rad(3)
        poses = [np.eye(3), translation(35, 8),
                 np.array([[np.cos(theta), -np.sin(theta), 65],
                           [np.sin(theta), np.cos(theta), 4], [0, 0, 1.]])]
        edges = [edge(0, 1, poses[0], poses[1], bias=3),
                 edge(1, 2, poses[1], poses[2], bias=-2),
                 edge(0, 2, poses[0], poses[2], bias=4, kind='redundant')]
        before = copy.deepcopy(edges)
        result = solve_global_alignment([node(i) for i in range(3)], edges,
                                        {'max_nfev': 150, 'unrelated_orchestration_setting': True})
        component = result['components'][0]
        self.assertEqual(component['status'], 'optimized')
        self.assertGreater(component['initialization']['pixel_residuals']['median_px'], .5)
        self.assertLess(component['optimization']['pixel_residuals']['median_px'], .01)
        for item, expected in zip(result['nodes'], poses):
            actual = np.asarray(item['frame_to_component'])
            np.testing.assert_allclose(actual / actual[2, 2], expected, atol=.02)
        self.assertEqual(edges, before)
        self.assertEqual(result['edges'][2]['kind'], 'redundant')
        self.assert_json_finite(result)

    def test_disconnected_components_have_independent_anchors(self):
        nodes = [node(i) for i in (1, 2, 7, 8, 20)]
        edges = [edge(1, 2, np.eye(3), translation(20, 0)),
                 edge(7, 8, np.eye(3), translation(10, 0))]
        result = solve_global_alignment(nodes, edges)
        self.assertEqual([c['node_ids'] for c in result['components']], [[1, 2], [7, 8], [20]])
        self.assertEqual([c['anchor_frame_id'] for c in result['components']], [1, 7, 20])
        self.assertEqual(result['components'][2]['status'], 'isolated')
        self.assertIsNone(result['components'][2]['initialization']['pixel_residuals']['median_px'])
        for item in result['nodes']:
            if item['is_anchor']:
                np.testing.assert_allclose(item['frame_to_component'], np.eye(3), atol=1e-12)
        self.assert_json_finite(result)

    def test_robust_loss_reduces_outlier_influence(self):
        poses = [np.eye(3), translation(35, 8), translation(65, 4)]
        edges = [edge(0, 1, poses[0], poses[1], bias=2),
                 edge(1, 2, poses[1], poses[2], bias=-2),
                 edge(0, 2, poses[0], poses[2], bias=3)]
        for item in edges:
            points = np.asarray(item['points_b'])
            points[[2, 11, 20, 29, 38]] += np.array([35., 24.])
            item['points_b'] = points.tolist()
        robust = solve_global_alignment([node(i) for i in range(3)], edges,
                                        {'f_scale': .001, 'max_nfev': 200})
        linear = solve_global_alignment([node(i) for i in range(3)], edges,
                                        {'loss': 'linear', 'max_nfev': 200})
        self.assertEqual(robust['components'][0]['status'], 'optimized')
        self.assertEqual(linear['components'][0]['status'], 'optimized')
        robust_error = robust['components'][0]['optimization']['pixel_residuals']['median_px']
        linear_error = linear['components'][0]['optimization']['pixel_residuals']['median_px']
        self.assertLess(robust_error, .8)
        self.assertLess(robust_error, linear_error * .3)
        self.assertGreater(robust['components'][0]['optimization']['pixel_residuals']['max_px'], 20)
        self.assert_json_finite(robust)

    def test_exhaustion_explicitly_retains_initialization(self):
        result = solve_global_alignment([node(0), node(1)],
                                        [edge(0, 1, np.eye(3), translation(25, 0), bias=5)],
                                        {'max_nfev': 1})
        component = result['components'][0]
        self.assertEqual(component['status'], 'initialization_only')
        self.assertFalse(component['optimization']['success'])
        self.assertFalse(component['optimization']['accepted'])
        self.assertIsNone(component['optimization']['pixel_residuals'])
        self.assertIsNone(result['edges'][0]['post'])
        for item in result['nodes']:
            self.assertTrue(item['valid'])
            self.assertEqual(item['frame_to_component'], item['initial_frame_to_component'])

    def test_improved_nonconverged_candidate_is_retained_but_not_published(self):
        poses = [np.eye(3), translation(35, 8), translation(65, 4)]
        edges = [edge(0, 1, poses[0], poses[1], bias=3),
                 edge(1, 2, poses[1], poses[2], bias=-2),
                 edge(0, 2, poses[0], poses[2], bias=4)]
        result = solve_global_alignment([node(i) for i in range(3)], edges, {'max_nfev': 3})
        component = result['components'][0]
        optimization = component['optimization']
        self.assertEqual(component['status'], 'initialization_only')
        self.assertFalse(optimization['success'])
        self.assertFalse(optimization['accepted'])
        self.assertLess(optimization['final_cost'], optimization['initial_cost'])
        self.assertGreaterEqual(optimization['optimality'], 0)
        self.assertTrue(optimization['candidate_pixel_residuals']['valid'])
        self.assertIsNone(optimization['pixel_residuals'])
        self.assertNotEqual(result['nodes'][1]['candidate_frame_to_component'],
                            result['nodes'][1]['frame_to_component'])
        for item in result['nodes']:
            self.assertTrue(item['candidate_valid'])
            self.assertEqual(item['candidate_failure_reasons'], [])
            self.assertEqual(item['frame_to_component'], item['initial_frame_to_component'])
            np.testing.assert_allclose(np.asarray(item['candidate_component_to_frame']) @
                                       np.asarray(item['candidate_frame_to_component']), np.eye(3), atol=1e-10)
        for item in result['edges']:
            self.assertIsNone(item['post'])
            self.assertTrue(item['candidate']['valid'])
        self.assert_json_finite(result)

    def test_lsmr_limits_are_validated_recorded_and_passed_to_solver(self):
        nodes, edges = [node(0), node(1)], [edge(0, 1, np.eye(3), translation(25, 0))]
        for key, bad in [('lsmr_maxiter', 0), ('lsmr_maxiter', -1), ('lsmr_maxiter', True),
                         ('lsmr_maxiter', 2.5), ('lsmr_atol', 0), ('lsmr_atol', 1),
                         ('lsmr_btol', -1), ('lsmr_btol', float('inf'))]:
            with self.subTest(key=key, value=bad), self.assertRaises(ValueError):
                solve_global_alignment(nodes, edges, {key: bad})
        config = {'lsmr_maxiter': 17, 'lsmr_atol': 2e-4, 'lsmr_btol': 3e-4}
        with patch('thermal_mosaic.global_geometry.least_squares', wraps=scipy_least_squares) as solve:
            result = solve_global_alignment(nodes, edges, config)
        self.assertEqual(solve.call_args.kwargs['tr_options'],
                         {'maxiter': 17, 'atol': 2e-4, 'btol': 3e-4})
        for key, value in config.items():
            self.assertEqual(result['settings'][key], value)
        self.assertEqual(result['settings']['ftol'], 1e-6)
        self.assertEqual(result['components'][0]['status'], 'optimized')

    def test_optimizer_exception_is_a_flagged_initialization(self):
        with patch('thermal_mosaic.global_geometry.least_squares', side_effect=RuntimeError('test failure')):
            result = solve_global_alignment([node(0), node(1)],
                                            [edge(0, 1, np.eye(3), translation(25, 0))])
        component = result['components'][0]
        self.assertEqual(component['status'], 'initialization_only')
        self.assertIn('RuntimeError', component['optimization']['message'])
        self.assertFalse(component['optimization']['accepted'])
        self.assertIsNone(component['optimization']['candidate_pixel_residuals'])
        self.assertTrue(all(not item['candidate_valid'] and item['candidate_frame_to_component'] is None
                            for item in result['nodes']))

    def test_solver_success_cannot_publish_a_horizon_crossing(self):
        def invalid_candidate(fun, x0, **kwargs):
            candidate = x0.copy()
            candidate[6:8] = [4., 0.]
            return SimpleNamespace(x=candidate, success=True, message='Mock solver success',
                                   status=1, nfev=2, njev=1)
        with patch('thermal_mosaic.global_geometry.least_squares', side_effect=invalid_candidate):
            result = solve_global_alignment([node(0), node(1)],
                                            [edge(0, 1, np.eye(3), translation(25, 0))])
        component = result['components'][0]
        self.assertEqual(component['status'], 'initialization_only')
        self.assertTrue(component['optimization']['success'])
        self.assertFalse(component['optimization']['accepted'])
        self.assertFalse(component['optimization']['geometry_valid'])
        self.assertIn('horizon_crossing_or_near_horizon', component['optimization']['invalid_nodes']['1'])
        self.assertEqual(result['nodes'][1]['frame_to_component'],
                         result['nodes'][1]['initial_frame_to_component'])
        self.assertFalse(result['nodes'][1]['candidate_valid'])
        self.assertIsNotNone(result['nodes'][1]['candidate_frame_to_component'])
        self.assertIsNone(result['nodes'][1]['candidate_corners'])
        self.assert_json_finite(result)

    def test_invalid_homography_chain_uses_measured_similarity_warm_start(self):
        measured = np.array([[1., 0., 0.], [0., 1., 0.], [.002, 0., 1.]])
        points = grid()
        edges = [{'a': a, 'b': a+1, 'homography_a_to_b': measured.tolist(),
                  'points_a': points.tolist(), 'points_b': project(points, measured).tolist()}
                 for a in (0, 1)]
        result = solve_global_alignment([node(i) for i in range(3)], edges, {'max_nfev': 1})
        initialization = result['components'][0]['initialization']
        self.assertEqual(initialization['model'], 'similarity')
        self.assertFalse(initialization['homography_attempt']['valid'])
        self.assertIn('2', initialization['homography_attempt']['invalid_nodes'])
        self.assertTrue(initialization['valid'])
        self.assertEqual(result['components'][0]['status'], 'initialization_only')
        self.assertTrue(all(item['valid'] for item in result['nodes']))
        for item in result['nodes']:
            matrix = np.asarray(item['initial_frame_to_component'])
            np.testing.assert_allclose(matrix[2], [0, 0, 1], atol=1e-12)
        self.assert_json_finite(result)

    def test_unsafe_measured_footprint_preserves_only_observed_connectivity(self):
        bad = edge(0, 1, np.eye(3), translation(25, 0))
        bad['homography_a_to_b'] = [[1, 0, 0], [0, 1, 0], [-.01, 0, 1]]
        result = solve_global_alignment([node(0), node(1), node(8)], [bad])
        self.assertEqual(len(result['components']), 2)
        component = result['components'][0]
        self.assertEqual(component['initialization']['model'], 'similarity')
        self.assertEqual(component['status'], 'optimized')
        self.assertFalse(result['edges'][0]['homography_footprint_valid'])
        self.assertLess(component['optimization']['pixel_residuals']['median_px'], 1e-6)
        self.assertEqual(result['rejected_edges'], [])

    def test_singular_and_collinear_correspondences_fail_safely(self):
        singular = edge(0, 1, np.eye(3), translation(10, 0))
        singular['homography_a_to_b'] = [[1, 0, 0], [0, 0, 0], [0, 0, 1]]
        result = solve_global_alignment([node(0), node(1)], [singular])
        self.assertEqual(len(result['rejected_edges']), 1)
        self.assertEqual(len(result['components']), 2)
        collinear = edge(0, 1, np.eye(3), translation(10, 0),
                         points=np.column_stack((np.arange(20, 100, 10), np.ones(8)*30)))
        result = solve_global_alignment([node(0), node(1)], [collinear])
        self.assertIn('degenerate_correspondence_geometry', result['rejected_edges'][0]['reasons'])
        self.assert_json_finite(result)

    def test_schema_validation_and_deterministic_spatial_budget(self):
        good = edge(0, 1, np.eye(3), translation(10, 0))
        for nodes, edges, config in [([], [], {}), ([node(0), node(0)], [], {}),
                                     ([node(0)], [good], {}),
                                     ([node(0)], [], {'max_points_per_edge': 3}),
                                     ([node(0)], [], {'f_scale': float('nan')})]:
            with self.assertRaises(ValueError):
                solve_global_alignment(nodes, edges, config)
        malformed = copy.deepcopy(good)
        malformed['points_a'][0][0] = float('nan')
        with self.assertRaises(ValueError):
            solve_global_alignment([node(0), node(1)], [malformed])
        first = solve_global_alignment([node(0), node(1)], [good], {'max_points_per_edge': 12})
        second = solve_global_alignment([node(0), node(1)], [good], {'max_points_per_edge': 12})
        self.assertEqual(first['edges'][0]['used_point_count'], 12)
        self.assertEqual(first['edges'][0]['pre']['count'], 49)
        self.assertEqual(first['nodes'], second['nodes'])
        self.assert_json_finite(first)


if __name__ == '__main__':
    unittest.main()
