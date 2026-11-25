import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import least_squares as scipy_least_squares
from scipy.sparse import isspmatrix_csr

from thermal_mosaic import global_geometry as g
from thermal_mosaic import similarity_geometry as s


def node(fid, width=320, height=240):
    return {'frame_id': fid, 'width': width, 'height': height}


def similarity(scale=1., angle=0., tx=0., ty=0.):
    a, b = scale * np.cos(angle), scale * np.sin(angle)
    return np.array([[a, -b, tx], [b, a, ty], [0., 0., 1.]])


def project(points, matrix):
    q = np.column_stack((points, np.ones(len(points)))) @ np.asarray(matrix).T
    return q[:, :2] / q[:, 2, None]


def grid():
    x, y = np.meshgrid(np.linspace(110, 210, 5), np.linspace(90, 155, 5))
    return np.column_stack((x.ravel(), y.ravel()))


def edge(a, b, poses, points=None, shift=0.):
    pa = grid() if points is None else points
    relative = np.linalg.inv(poses[b]) @ poses[a]
    measured = similarity(tx=shift) @ relative
    return {'edge_id': f'{a}-{b}', 'a': a, 'b': b, 'kind': 'temporal',
            'homography_a_to_b': measured.tolist(), 'points_a': pa.tolist(),
            'points_b': project(pa, measured).tolist()}


def loop_fixture():
    poses = {0: np.eye(3), 1: similarity(tx=30., ty=6.), 2: similarity(tx=55., ty=10.)}
    edges = [edge(0, 1, poses, shift=3.), edge(1, 2, poses, shift=3.), edge(0, 2, poses)]
    return [node(fid) for fid in poses], edges, poses


def objective_fixture():
    initial = {0: np.eye(3), 1: similarity(1.03, .07, .04, -.03),
               2: similarity(.95, -.05, -.06, .02)}
    indexed = {}
    for fid, (width, height) in enumerate(((320, 240), (640, 512), (450, 290))):
        item = node(fid, width, height)
        item['_C'] = g._normalization(item)
        item['_Ci'] = np.linalg.inv(item['_C'])
        indexed[fid] = item
    pa = np.array([[-.15, -.12], [.15, -.12], [.15, .12], [-.15, .12], [.03, -.02]])
    edges = [{'a': a, 'b': b, '_na': pa,
              '_nb': project(pa, np.linalg.inv(initial[b]) @ initial[a])}
             for a, b in ((0, 1), (1, 0), (1, 2), (2, 0), (2, 1))]
    return s._objective(sorted(initial), edges, initial, indexed, g._settings(None))


def central_difference(function, x, step=2e-6):
    columns = []
    for column in range(len(x)):
        delta = np.zeros_like(x)
        delta[column] = step
        columns.append((function(x + delta) - function(x - delta)) / (2 * step))
    return np.column_stack(columns)


class SimilarityGeometryTests(unittest.TestCase):
    def test_sparse_chain_jacobian_all_endpoint_directions_and_mixed_sizes(self):
        x0, residual, sparsity, unpack, calls = objective_fixture()
        x = x0 + np.linspace(-.002, .003, len(x0))
        actual = residual.jacobian(x)
        self.assertTrue(isspmatrix_csr(actual))
        self.assertEqual(actual.shape, sparsity.shape)
        self.assertEqual(actual.shape[1], 8)
        np.testing.assert_allclose(actual.toarray(), central_difference(residual, x),
                                   atol=2e-8, rtol=2e-5)
        self.assertEqual(calls, [2 * len(x), 1])
        for matrix in unpack(x):
            self.assertAlmostEqual(matrix[0, 0], matrix[1, 1])
            self.assertAlmostEqual(matrix[0, 1], -matrix[1, 0])
            np.testing.assert_array_equal(matrix[2], [0, 0, 1])
            self.assertGreater(np.linalg.det(matrix), 0)

    def test_singular_and_clipped_branches_return_finite_sparse_derivatives(self):
        x0, residual, _, _, _ = objective_fixture()
        singular = x0.copy()
        singular[:2] = 0.
        np.testing.assert_array_equal(residual(singular), 1000.)
        self.assertEqual(residual.jacobian(singular).nnz, 0)
        clipped = x0.copy()
        clipped[2:4] = [2000., 3000.]
        values = residual(clipped)
        rows = np.flatnonzero(np.abs(values) == 1000.)
        self.assertGreater(len(rows), 0)
        actual = residual.jacobian(clipped).toarray()
        np.testing.assert_array_equal(actual[rows], 0.)
        np.testing.assert_allclose(actual, central_difference(residual, clipped), atol=1e-7, rtol=1e-5)

    def test_small_scale_determinant_barrier_chain_derivative(self):
        x0, residual, _, _, _ = objective_fixture()
        x0[:2] = [1e-6, 2e-6]
        actual = residual.jacobian(x0).toarray()
        expected = central_difference(residual, x0, step=1e-8)
        self.assertLess(residual(x0)[-6], 0.)
        np.testing.assert_allclose(actual[-6], expected[-6], atol=1e-10, rtol=1e-6)
        np.testing.assert_allclose(actual[-6, :2], [2e-4, 4e-4], atol=1e-12)

    def test_exact_mixed_resolution_gauge_inverse_and_external_points(self):
        poses = {3: np.eye(3), 9: similarity(1.05, .035, 32., 9.)}
        nodes = [node(9, 450, 290), node(3)]
        result = s.solve_global_similarity(nodes, [edge(9, 3, poses)])
        component = result['components'][0]
        self.assertEqual(component['anchor_frame_id'], 3)
        self.assertEqual(component['status'], 'optimized')
        self.assertEqual(component['initialization']['model'], 'similarity')
        self.assertEqual(component['optimization']['parameters_per_nonanchor'], 4)
        outside_fit = np.array([[15., 20.], [300., 30.], [310., 220.], [25., 215.]])
        for item in result['nodes']:
            expected = poses[item['frame_id']]
            matrix = np.asarray(item['frame_to_component'])
            np.testing.assert_allclose(matrix, expected, atol=1e-8)
            np.testing.assert_allclose(np.asarray(item['component_to_frame']) @ matrix,
                                       np.eye(3), atol=1e-10)
            np.testing.assert_allclose(project(outside_fit, matrix), project(outside_fit, expected), atol=1e-7)
        json.dumps(result, allow_nan=False)

    def test_exact_rotating_scaling_loop_and_no_input_mutation(self):
        poses = {0: np.eye(3), 1: similarity(1.02, .04, 30., 6.),
                 2: similarity(.97, -.02, 55., 10.)}
        nodes = [node(fid) for fid in poses]
        edges = [edge(0, 1, poses), edge(1, 2, poses), edge(2, 0, poses)]
        original = copy.deepcopy((nodes, edges))
        config = {'max_nfev': 50, 'orchestration_field': True}
        result = s.solve_global_similarity(nodes, edges, config)
        self.assertEqual((nodes, edges), original)
        self.assertEqual(result['settings'], g._settings(config))
        self.assertEqual(result['model'], 'similarity')
        self.assertEqual(result['components'][0]['status'], 'optimized')
        for item in result['nodes']:
            np.testing.assert_allclose(item['frame_to_component'], poses[item['frame_id']], atol=1e-7)
        self.assertLess(result['components'][0]['optimization']['pixel_residuals']['max_px'], 1e-7)

    def test_joint_loop_reduces_true_heldout_error_outside_fitting_region(self):
        poses = {fid: similarity(1 + .005 * fid, .01 * fid, 12. * fid, 3. * fid)
                 for fid in range(5)}
        nodes = [node(fid) for fid in poses]
        edges = []
        rng = np.random.default_rng(0)
        pa = grid()
        design = np.zeros((2 * len(pa), 4))
        design[0::2] = np.column_stack((pa[:, 0], -pa[:, 1], np.ones(len(pa)), np.zeros(len(pa))))
        design[1::2] = np.column_stack((pa[:, 1], pa[:, 0], np.zeros(len(pa)), np.ones(len(pa))))
        for a in poses:
            for b in poses:
                if a >= b:
                    continue
                item = edge(a, b, poses)
                pb = np.asarray(item['points_b']) + rng.normal(0., .8, (len(pa), 2))
                real, imaginary, tx, ty = np.linalg.lstsq(design, pb.ravel(), rcond=None)[0]
                item['points_b'] = pb.tolist()
                item['homography_a_to_b'] = [[real, -imaginary, tx], [imaginary, real, ty], [0., 0., 1.]]
                edges.append(item)
        result = s.solve_global_similarity(nodes, edges, {'loss': 'linear', 'max_nfev': 100})
        component = result['components'][0]
        self.assertEqual(component['status'], 'optimized')
        self.assertLess(component['optimization']['final_cost'], component['optimization']['initial_cost'])
        withheld = np.array([[20., 20.], [290., 30.], [290., 210.], [20., 215.]])
        errors = {}
        for field in ('initial_frame_to_component', 'frame_to_component'):
            errors[field] = np.concatenate([np.linalg.norm(project(withheld, item[field]) -
                project(withheld, poses[item['frame_id']]), axis=1)
                for item in result['nodes'] if not item['is_anchor']])
        initial_rmse = np.sqrt(np.mean(errors['initial_frame_to_component'] ** 2))
        final_rmse = np.sqrt(np.mean(errors['frame_to_component'] ** 2))
        self.assertGreater(initial_rmse, .1)
        self.assertLess(final_rmse, .85 * initial_rmse)

    def test_disconnected_and_isolated_components_have_independent_anchors(self):
        nodes = [node(fid) for fid in (1, 2, 7, 8, 20)]
        poses = {1: np.eye(3), 2: similarity(tx=20), 7: np.eye(3), 8: similarity(tx=10)}
        result = s.solve_global_similarity(nodes, [edge(1, 2, poses), edge(7, 8, poses)])
        self.assertEqual([c['node_ids'] for c in result['components']], [[1, 2], [7, 8], [20]])
        self.assertEqual(result['components'][-1]['status'], 'isolated')
        self.assertIsNone(result['nodes'][-1]['candidate_frame_to_component'])
        for item in result['nodes']:
            if item['is_anchor']:
                np.testing.assert_allclose(item['frame_to_component'], np.eye(3), atol=1e-12)
        json.dumps(result, allow_nan=False)

    def test_nonconverged_candidate_remains_separate_from_publication(self):
        nodes, edges, _ = loop_fixture()
        result = s.solve_global_similarity(nodes, edges, {'max_nfev': 2, 'loss': 'linear',
            'ftol': 1e-12, 'xtol': 1e-12, 'gtol': 1e-12})
        component = result['components'][0]
        optimization = component['optimization']
        self.assertEqual(component['status'], 'initialization_only')
        self.assertFalse(optimization['success'])
        self.assertFalse(optimization['accepted'])
        self.assertLess(optimization['final_cost'], optimization['initial_cost'])
        self.assertTrue(optimization['candidate_pixel_residuals']['valid'])
        self.assertIsNone(optimization['pixel_residuals'])
        self.assertTrue(any(item['candidate_frame_to_component'] != item['frame_to_component']
                            for item in result['nodes']))
        for item in result['nodes']:
            self.assertEqual(item['frame_to_component'], item['initial_frame_to_component'])
            self.assertTrue(item['candidate_valid'])
        self.assertTrue(all(item['post'] is None for item in result['edges']))
        json.dumps(result, allow_nan=False)

    def test_success_cannot_publish_degenerate_or_worsening_candidate(self):
        nodes, edges, _ = loop_fixture()
        for mode in ('degenerate', 'worsening'):
            def candidate(fun, x0, **kwargs):
                x = x0.copy()
                if mode == 'degenerate':
                    x[:2] = 0.
                else:
                    x[2] += 1.
                return SimpleNamespace(x=x, success=True, message='Mock success', status=1,
                                       nfev=2, njev=1, optimality=0.)
            with self.subTest(mode=mode), patch.object(s, 'least_squares', side_effect=candidate):
                result = s.solve_global_similarity(nodes, edges)
            optimization = result['components'][0]['optimization']
            self.assertTrue(optimization['success'])
            self.assertFalse(optimization['accepted'])
            self.assertEqual(result['components'][0]['status'], 'initialization_only')
            self.assertEqual(optimization['geometry_valid'], mode != 'degenerate')
            json.dumps(result, allow_nan=False)

    def test_optimizer_exception_does_not_invent_candidate(self):
        nodes, edges, _ = loop_fixture()
        with patch.object(s, 'least_squares', side_effect=RuntimeError('test failure')):
            result = s.solve_global_similarity(nodes, edges)
        self.assertEqual(result['components'][0]['status'], 'initialization_only')
        self.assertIn('RuntimeError', result['components'][0]['optimization']['message'])
        self.assertTrue(all(item['candidate_frame_to_component'] is None for item in result['nodes']))

    def test_validation_degenerate_observations_and_invalid_initialization(self):
        nodes, edges, _ = loop_fixture()
        bad = copy.deepcopy(edges[0])
        bad['b'] = True
        with self.assertRaises(ValueError):
            s.solve_global_similarity(nodes, [bad])
        bad = copy.deepcopy(edges[0])
        bad['points_a'][0][0] = float('nan')
        with self.assertRaises(ValueError):
            s.solve_global_similarity(nodes, [bad])
        poses = {0: np.eye(3), 1: similarity(tx=10.)}
        line = np.column_stack((np.arange(50, 100, 5), np.full(10, 30.)))
        rejected = s.solve_global_similarity([node(0), node(1)], [edge(0, 1, poses, line)])
        self.assertEqual(len(rejected['components']), 2)
        self.assertIn('degenerate_correspondence_geometry', rejected['rejected_edges'][0]['reasons'])
        with patch.object(g, '_initialize', return_value=({0: np.eye(3), 1: None}, ['0-1'])):
            invalid = s.solve_global_similarity([node(0), node(1)], [edge(0, 1, poses)])
        self.assertEqual(invalid['components'][0]['status'], 'invalid_initialization')
        self.assertTrue(all(item['frame_to_component'] is None for item in invalid['nodes']))
        self.assertFalse(invalid['components'][0]['optimization']['attempted'])

    def test_reference_agreement_and_numeric_settings_forwarding(self):
        nodes, edges, _ = loop_fixture()
        cfg = {'loss': 'linear', 'lsmr_maxiter': 17, 'lsmr_atol': 2e-4, 'lsmr_btol': 3e-4}
        with patch.object(s, 'least_squares', wraps=scipy_least_squares) as solver:
            analytic = s.solve_global_similarity(nodes, edges, cfg)
        self.assertEqual(solver.call_args.kwargs['tr_options'],
                         {'maxiter': 17, 'atol': 2e-4, 'btol': 3e-4})
        reference = s.solve_global_similarity(nodes, edges, {**cfg, 'jacobian': '2-point'})
        for result in (analytic, reference):
            self.assertEqual(result['components'][0]['status'], 'optimized')
        self.assertGreater(analytic['components'][0]['optimization']['jacobian_evaluations'], 0)
        self.assertLess(analytic['components'][0]['optimization']['residual_evaluations'],
                        reference['components'][0]['optimization']['residual_evaluations'])
        for a, b in zip(analytic['nodes'], reference['nodes']):
            np.testing.assert_allclose(a['corners'], b['corners'], atol=.003)
        for cfg in ({'max_nfev': 0}, {'jacobian': 'invalid'}, {'lsmr_maxiter': True}):
            with self.assertRaises(ValueError):
                s.solve_global_similarity(nodes, edges, cfg)


if __name__ == '__main__':
    unittest.main()
