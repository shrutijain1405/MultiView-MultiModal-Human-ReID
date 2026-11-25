import json
import unittest

import numpy as np
from scipy.sparse import isspmatrix_csr

from thermal_mosaic.global_geometry import _normalization, _objective, _project, _settings, _validate, solve_global_alignment


def objective_fixture(matrices=None, pairs=None, point_a=None, point_b=None):
    matrices = matrices or {
        0: np.eye(3),
        1: np.array([[1.03, -.07, .04], [.02, .96, -.03], [.08, -.04, 1.]]),
        2: np.array([[.95, .02, -.06], [-.03, 1.05, .02], [-.05, .06, 1.]])}
    dimensions = [(320, 240), (640, 512), (450, 290)]
    indexed = {}
    for fid in matrices:
        width, height = dimensions[fid]
        node = {'frame_id': fid, 'width': width, 'height': height}
        node['_C'] = _normalization(node)
        node['_Ci'] = np.linalg.inv(node['_C'])
        indexed[fid] = node
    points = np.array([[-.15, -.12], [.15, -.12], [.15, .12], [-.15, .12], [.03, -.02]])
    pairs = pairs or [(0, 1), (1, 0), (1, 2), (2, 0), (2, 1)]
    edges = []
    for a, b in pairs:
        pa = points if point_a is None else np.asarray(point_a)
        pb = _project(pa, np.linalg.inv(matrices[b]) @ matrices[a])[0] if point_b is None else np.asarray(point_b)
        edges.append({'a': a, 'b': b, '_na': pa, '_nb': pb})
    return _objective(sorted(matrices), edges, matrices, indexed, _settings(None))


def central_difference(function, x, step=2e-6):
    columns = []
    for column in range(len(x)):
        delta = np.zeros_like(x)
        delta[column] = step
        columns.append((function(x+delta)-function(x-delta))/(2*step))
    return np.column_stack(columns)


def solve_fixture():
    nodes = [{'frame_id': fid, 'width': 320, 'height': 240} for fid in range(3)]
    matrices = [np.eye(3), np.array([[1., -.03, 20.], [.02, 1., 5.], [.0001, -.0001, 1.]]),
                np.array([[.98, .02, 40.], [-.01, 1.02, 10.], [-.0001, .0001, 1.]])]
    x, y = np.meshgrid(np.linspace(80, 230, 5), np.linspace(60, 170, 5))
    pa = np.column_stack((x.ravel(), y.ravel()))
    edges = []
    for index, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
        relative = np.linalg.inv(matrices[b]) @ matrices[a]
        measured = np.array([[1., 0., index+1.], [0., 1., -.5], [0., 0., 1.]]) @ relative
        edges.append({'a': a, 'b': b, 'edge_id': f'{a}-{b}', 'homography_a_to_b': measured.tolist(),
                      'points_a': pa.tolist(), 'points_b': _project(pa, relative)[0].tolist()})
    return nodes, edges


class GlobalGeometryJacobianTests(unittest.TestCase):
    def test_projective_jacobian_all_endpoint_directions_and_heterogeneous_dimensions(self):
        x0, residual, sparsity, _, calls = objective_fixture()
        x = x0+np.linspace(-.002, .003, len(x0))
        actual = residual.jacobian(x)
        expected = central_difference(residual, x)
        self.assertTrue(isspmatrix_csr(actual))
        self.assertEqual(actual.shape, sparsity.shape)
        np.testing.assert_allclose(actual.toarray(), expected, atol=2e-8, rtol=2e-5)
        self.assertEqual(calls[1], 1)
        self.assertEqual(calls[0], 2*len(x))
        self.assertEqual(actual.shape[1], 16)

    def test_active_horizon_penalty_derivatives(self):
        x0, residual, _, _, _ = objective_fixture()
        x0[6:8] = [4., .1]
        actual = residual.jacobian(x0).toarray()
        expected = central_difference(residual, x0)
        self.assertTrue(np.any(residual(x0)[-10:-6] < 0))
        np.testing.assert_allclose(actual, expected, atol=3e-7, rtol=3e-5)

    def test_active_fold_penalty_uses_correct_cofactors(self):
        x0, residual, _, _, _ = objective_fixture()
        x0[0] = -.2
        actual = residual.jacobian(x0).toarray()
        expected = central_difference(residual, x0)
        self.assertLess(residual(x0)[-6], 0.)
        np.testing.assert_allclose(actual, expected, atol=3e-7, rtol=3e-5)

    def test_clipped_horizon_and_fold_penalties_have_zero_derivatives(self):
        for field, value in ((6, 100.), (0, -20.)):
            x0, residual, _, _, _ = objective_fixture()
            x0[field] = value
            values = residual(x0)
            clipped = np.flatnonzero(np.abs(values) == 1000.)
            self.assertGreater(len(clipped), 0)
            actual = residual.jacobian(x0).toarray()
            np.testing.assert_array_equal(actual[clipped], 0.)
            np.testing.assert_allclose(actual, central_difference(residual, x0), atol=3e-5, rtol=5e-5)

    def test_signed_denominator_clamps_have_zero_denominator_derivative(self):
        for sign in (1., -1.):
            target_w = sign*5e-10
            matrix = np.array([[1., 0., .2+4e-10], [0., 1., 2e-10], [(1-target_w)/.2, 0., 1.]])
            for pair, pa, pb, offset in [((1, 0), [[-.2, 0.]], [[.05, .07]], 0),
                                         ((0, 1), [[.05, .07]], [[-.2, 0.]], 2)]:
                x0, residual, _, _, _ = objective_fixture({0: np.eye(3), 1: matrix}, [pair], pa, pb)
                actual = residual.jacobian(x0).toarray()
                expected = central_difference(residual, x0, step=1e-11)
                rows = slice(offset, offset+2)
                np.testing.assert_allclose(actual[rows], expected[rows], atol=2., rtol=2e-5)
                np.testing.assert_array_equal(actual[rows, 6:8], 0.)
                self.assertEqual(np.sign(actual[offset, 2]), sign)

    def test_clipped_data_rows_have_zero_jacobian(self):
        matrix = np.array([[1., 0., 2000.], [0., 1., 3000.], [0., 0., 1.]])
        x0, residual, _, _, _ = objective_fixture({0: np.eye(3), 1: matrix}, [(0, 1)], [[.1, .1]], [[.1, .1]])
        np.testing.assert_array_equal(np.abs(residual(x0)[:4]), 1000.)
        actual = residual.jacobian(x0).toarray()
        np.testing.assert_array_equal(actual[:4], 0.)
        np.testing.assert_allclose(actual, central_difference(residual, x0), atol=1e-8)

    def test_singular_and_nonfinite_parameters_return_finite_jacobians(self):
        x0, residual, _, _, _ = objective_fixture()
        singular = x0.copy()
        singular[:3] = 0.
        np.testing.assert_array_equal(residual(singular), 1000.)
        jacobian = residual.jacobian(singular)
        self.assertTrue(isspmatrix_csr(jacobian))
        self.assertEqual(jacobian.nnz, 0)
        nonfinite = x0.copy()
        nonfinite[0] = float('nan')
        self.assertTrue(np.isfinite(residual(nonfinite)).all())
        self.assertTrue(np.isfinite(residual.jacobian(nonfinite).data).all())

    def test_analytic_and_reference_solvers_agree_without_budget_changes(self):
        nodes, edges = solve_fixture()
        analytic = solve_global_alignment(nodes, edges)
        reference = solve_global_alignment(nodes, edges, {'jacobian': '2-point'})
        a, b = analytic['components'][0], reference['components'][0]
        self.assertEqual(a['status'], 'optimized')
        self.assertEqual(b['status'], 'optimized')
        self.assertEqual(a['optimization']['jacobian_method'], 'analytic')
        self.assertEqual(b['optimization']['jacobian_method'], '2-point')
        self.assertGreater(a['optimization']['jacobian_evaluations'], 0)
        self.assertLess(a['optimization']['residual_evaluations'], b['optimization']['residual_evaluations'])
        self.assertAlmostEqual(a['optimization']['final_cost'], b['optimization']['final_cost'], places=10)
        for an, bn in zip(analytic['nodes'], reference['nodes']):
            np.testing.assert_allclose(an['corners'], bn['corners'], atol=.003)
        self.assertEqual(analytic['settings']['max_nfev'], reference['settings']['max_nfev'])
        json.dumps(analytic, allow_nan=False)
        with self.assertRaises(ValueError):
            solve_global_alignment(nodes, edges, {'jacobian': 'cs'})

    def test_homography_scale_invariance_is_independent_of_jacobian_choice(self):
        nodes = [{'frame_id': fid, 'width': 320, 'height': 240} for fid in (0, 1)]
        points = np.array([[50., 50.], [200., 50.], [200., 180.], [50., 180.]])
        matrix = np.array([[1., 0., -10.], [0., 1., 0.], [0., 0., 1.]])
        for scale in (1., -1., 1e-200, -1e-200, 1e200, -1e200):
            edge = {'a': 0, 'b': 1, 'homography_a_to_b': (scale*matrix).tolist(),
                    'points_a': points.tolist(), 'points_b': (points-[10, 0]).tolist()}
            _, accepted, rejected = _validate(nodes, [edge], _settings(None))
            self.assertEqual(len(accepted), 1)
            self.assertEqual(rejected, [])
            projected, valid = _project(points, scale*matrix)
            self.assertTrue(valid.all())
            np.testing.assert_allclose(projected, points-[10, 0], atol=1e-10)
            for method in ('analytic', '2-point'):
                result = solve_global_alignment(nodes, [edge], {'jacobian': method})
                self.assertEqual(result['components'][0]['status'], 'optimized')
                np.testing.assert_allclose(result['nodes'][1]['frame_to_component'],
                                           [[1., 0., 10.], [0., 1., 0.], [0., 0., 1.]], atol=1e-9)

    def test_boolean_float_and_negative_endpoint_ids_are_rejected(self):
        nodes, edges = solve_fixture()
        for value in (True, False, 1., -.1, -1):
            modified = [dict(edge) for edge in edges]
            modified[0]['b'] = value
            with self.assertRaisesRegex(ValueError, 'integer frame IDs'):
                solve_global_alignment(nodes, modified)


if __name__ == '__main__':
    unittest.main()
