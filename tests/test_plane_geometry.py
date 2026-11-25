import json
import unittest

import numpy as np

from thermal_mosaic.plane_geometry import PLANE_POLICY, fit_plane, image_to_plane, plane_to_image, project_world


def horizontal_plane():
    return {'valid': True, 'normal': [0., 0., 1.], 'offset': 0., 'origin': [0., 0., 0.],
            'u': [1., 0., 0.], 'v': [0., 1., 0.], 'supported_bounds_uv': [-4., -3., 4., 3.]}


def camera(k=0., f=32., cx=32., cy=24.):
    return {'model': 'SIMPLE_RADIAL', 'width': 64, 'height': 48, 'params': [f, cx, cy, k]}


def downward_pose(height=4.):
    return np.array([[1., 0., 0., 0.], [0., -1., 0., 0.], [0., 0., -1., height]])


class PlaneFitTests(unittest.TestCase):
    def test_known_tilted_plane_with_outliers_and_camera_orientation(self):
        rng = np.random.default_rng(3)
        xy = rng.uniform(-5, 5, (240, 2))
        z = .2 * xy[:, 0] - .1 * xy[:, 1] + 2.
        points = np.column_stack((xy, z))
        outliers = rng.uniform([-5, -5, -4], [5, 5, 7], (25, 3))
        all_points = np.concatenate((points, outliers))
        result = fit_plane(all_points, np.arange(100, 100 + len(all_points)), [[0., 0., 12.]])
        self.assertTrue(result['valid'])
        normal = np.array([-.2, .1, 1.]);normal /= np.linalg.norm(normal)
        self.assertGreater(np.dot(result['normal'], normal), .9999)
        self.assertGreaterEqual(result['inlier_count'], 240)
        self.assertGreater(len(set(result['inlier_point_ids']) & set(range(100, 340))), 235)
        self.assertLess(result['residual_scale_fractions']['support']['p90'], .002)
        self.assertEqual(result['normal_orientation'], 'median_camera_side')
        basis = np.column_stack((result['u'], result['v'], result['normal']))
        np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.dot(result['normal'], result['origin'])) + result['offset'], 0.)
        json.dumps(result, allow_nan=False)

    def test_same_fit_for_permuted_ids_and_repeated_calls(self):
        rng = np.random.default_rng(5)
        points = np.column_stack((rng.uniform(-4, 4, (70, 2)), np.zeros(70)))
        ids = np.arange(1, 71) * 7
        first = fit_plane(points, ids)
        order = rng.permutation(len(points))
        self.assertEqual(first, fit_plane(points[order], ids[order]))
        self.assertEqual(first, fit_plane(points, ids))
        self.assertEqual(first['selected_point_ids'], ids.tolist())

    def test_arbitrary_unit_scale_and_translation_do_not_change_support(self):
        rng = np.random.default_rng(6)
        base = rng.uniform(-3, 3, (90, 3));base[:, 2] = .3 * base[:, 0] - .2 * base[:, 1]
        base[-6:, 2] += 2.
        ids = list(range(len(base)))
        reference = fit_plane(base, ids)
        for scale in (1e-120, 1e-9, 1e9, 1e120):
            with self.subTest(scale=scale):
                result = fit_plane((base + [7, -3, 8]) * scale, ids)
                self.assertTrue(result['valid'])
                self.assertEqual(result['inlier_point_ids'], reference['inlier_point_ids'])
                np.testing.assert_allclose(result['normal'], reference['normal'], atol=1e-12)
                self.assertAlmostEqual(result['scene_scale'] / scale, reference['scene_scale'], places=10)

    def test_equal_spatial_cell_weights_limit_dense_patch_dominance(self):
        x, y = np.meshgrid(np.linspace(-5, 5, 10), np.linspace(-5, 5, 10))
        broad = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        rng = np.random.default_rng(4)
        dense = np.column_stack((rng.uniform(-.1, .1, (600, 2)), np.ones(600)))
        points = np.vstack((broad, dense))
        result = fit_plane(points, range(len(points)))
        self.assertTrue(result['valid'])
        self.assertGreater(abs(result['normal'][2]), .999)
        self.assertLess(abs(result['offset']), .02)
        self.assertGreater(result['weighted_support_fraction'], result['support_fraction'])
        self.assertGreater(len(set(result['inlier_point_ids']) & set(range(100))), 95)

    def test_distinct_parallel_planes_report_ambiguity(self):
        x, y = np.meshgrid(np.linspace(-5, 5, 12), np.linspace(-5, 5, 12))
        a = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        b = a + [0, 0, 2.]
        result = fit_plane(np.vstack((a, b)), range(2 * len(a)))
        self.assertTrue(result['valid'])
        self.assertTrue(result['ambiguity']['ambiguous'])
        alt = result['ambiguity']['alternative']
        self.assertGreater(alt['support_ratio_to_primary'], .9)
        self.assertGreater(alt['offset_separation_scale_fraction'], PLANE_POLICY['alternate_offset_scale_fraction'])

    def test_insufficient_geometry_is_a_record_and_nonfinite_ids_are_excluded(self):
        for points in (np.empty((0, 3)), np.zeros((6, 3)), np.array([[i, 0, 0] for i in range(10)])):
            with self.subTest(count=len(points)):
                result = fit_plane(points, range(len(points)))
                self.assertFalse(result['valid'])
                self.assertEqual(result['status'], 'insufficient_geometry')
                self.assertIsNotNone(result['reason'])
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [np.nan, 2., 3.]])
        result = fit_plane(points, ['d', 'b', 'a', 'missing'])
        self.assertTrue(result['valid'])
        self.assertEqual(result['excluded_nonfinite_point_ids'], ['missing'])
        self.assertEqual(result['selected_point_ids'], ['a', 'b', 'd'])
        json.dumps(result, allow_nan=False)

    def test_invalid_ids_and_shapes_are_refused(self):
        with self.assertRaises(ValueError):fit_plane(np.zeros((3, 3)), [1, 1, 2])
        with self.assertRaises(ValueError):fit_plane(np.zeros((3, 3)), [1, 2])
        with self.assertRaises(ValueError):fit_plane(np.zeros((3, 2)), [1, 2, 3])
        with self.assertRaises(ValueError):fit_plane(np.zeros((3, 3)), [True, 2, 3])


class PlaneProjectionTests(unittest.TestCase):
    def test_native_pixel_center_roundtrip_without_half_pixel_shift(self):
        xy = np.array([[.5, .5], [32., 24.], [63.5, 47.5]])
        uv, valid = image_to_plane(xy, horizontal_plane(), camera(), downward_pose())
        self.assertTrue(valid.all())
        np.testing.assert_allclose(uv, np.column_stack(((xy[:, 0] - 32) / 8, (24 - xy[:, 1]) / 8)), atol=1e-12)
        restored, valid = plane_to_image(uv, horizontal_plane(), camera(), downward_pose())
        self.assertTrue(valid.all())
        np.testing.assert_allclose(restored, xy, atol=1e-12)

    def test_positive_and_negative_radial_roundtrip_multiple_cameras(self):
        uv = np.array([[-1., -.7], [.2, .8], [0., 0.], [1.1, -.4]])
        for k in (-.4, 0., .3, 2.):
            for f in (15., 130.):
                with self.subTest(k=k, f=f):
                    cam = camera(k, f, 22., 17.)
                    xy, valid = plane_to_image(uv, horizontal_plane(), cam, downward_pose())
                    self.assertTrue(valid.all())
                    restored, valid = image_to_plane(xy, horizontal_plane(), cam, downward_pose())
                    self.assertTrue(valid.all())
                    np.testing.assert_allclose(restored, uv, atol=2e-12)

    def test_oblique_pose_and_tilted_plane_roundtrip(self):
        angle = .2
        r = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        center = np.array([2., -1., -6.]);pose = np.column_stack((r, -r @ center))
        normal = np.array([.1, .2, 1.]);normal /= np.linalg.norm(normal)
        u = np.array([1., 0, 0]);u -= normal * (u @ normal);u /= np.linalg.norm(u);v = np.cross(normal, u)
        plane = {'origin': [0., 0., 1.], 'normal': normal, 'offset': -normal[2], 'u': u, 'v': v}
        uv = np.array([[-1., -1.], [0., 0.], [.5, 1.]])
        xy, valid = plane_to_image(uv, plane, camera(.2), pose)
        self.assertTrue(valid.all())
        restored, valid = image_to_plane(xy, plane, camera(.2), pose)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(restored, uv, atol=1e-11)

    def test_behind_camera_nonfinite_and_parallel_rays_are_invalid(self):
        xy, valid = project_world(np.array([[0., 0., 0.], [0., 0., 5.], [np.nan, 0., 0.]]), camera(), downward_pose())
        self.assertEqual(valid.tolist(), [True, False, False])
        self.assertTrue(np.isnan(xy[~valid]).all())
        vertical = {'origin': [1., 0., 0.], 'normal': [1., 0., 0.], 'offset': -1., 'u': [0., 1., 0.], 'v': [0., 0., 1.]}
        uv, valid = image_to_plane(np.array([[32., 24.], [24., 24.], [40., 24.]]), vertical, camera(), downward_pose())
        self.assertEqual(valid.tolist(), [False, False, True])
        self.assertTrue(np.isnan(uv[~valid]).all())

    def test_negative_radial_outer_branch_and_turn_are_rejected(self):
        cam = camera(-1., 1., 0., 0.)
        pose = np.column_stack((np.eye(3), np.zeros(3)))
        turn = 1. / np.sqrt(3.)
        points = np.array([[.1, 0., 1.], [turn, 0., 1.], [.8, 0., 1.], [1., 0., 1.]])
        _, valid = project_world(points, cam, pose)
        self.assertEqual(valid.tolist(), [True, False, False, False])
        plane = {**horizontal_plane(), 'origin': [0., 0., 1.], 'offset': -1.}
        maximum = 2. / (3. * np.sqrt(3.))
        uv, valid = image_to_plane(np.array([[0., 0.], [.2, 0.], [maximum, 0.], [maximum + .01, 0.]]), plane, cam, pose)
        self.assertEqual(valid.tolist(), [True, True, False, False])
        self.assertLess(uv[1, 0], turn)

    def test_near_parallel_and_plane_behind_camera_refuse_intersection(self):
        plane = horizontal_plane()
        pose = np.column_stack((np.eye(3), [0., 0., -1.]))
        uv, valid = image_to_plane(np.array([[32., 24.]]), plane, camera(), pose)
        self.assertFalse(valid[0])
        vertical = {'origin': [1., 0., 0.], 'normal': [1., 0., 0.], 'offset': -1., 'u': [0., 1., 0.], 'v': [0., 0., 1.]}
        _, valid = image_to_plane(np.array([[32. + 1e-10, 24.]]), vertical, camera(), downward_pose())
        self.assertFalse(valid[0])

    def test_invalid_camera_pose_and_inconsistent_plane_are_refused(self):
        for cam in ({'model': 'PINHOLE', 'params': [1, 0, 0, 0]}, camera(f=0.)):
            with self.assertRaises(ValueError):project_world(np.zeros((1, 3)), cam, downward_pose())
        pose = downward_pose();pose[0, 0] = 2.
        with self.assertRaises(ValueError):project_world(np.zeros((1, 3)), camera(), pose)
        bad = {**horizontal_plane(), 'offset': 3.}
        with self.assertRaises(ValueError):image_to_plane(np.array([[32., 24.]]), bad, camera(), downward_pose())
        bad = {**horizontal_plane(), 'u': [2., 0., 0.]}
        with self.assertRaises(ValueError):plane_to_image(np.zeros((1, 2)), bad, camera(), downward_pose())

    def test_empty_arrays_and_explicit_invalid_plane_are_safe(self):
        xy, valid = plane_to_image(np.empty((0, 2)), horizontal_plane(), camera(), downward_pose())
        self.assertEqual(xy.shape, (0, 2));self.assertEqual(valid.shape, (0,))
        uv, valid = image_to_plane(np.empty((0, 2)), horizontal_plane(), camera(), downward_pose())
        self.assertEqual(uv.shape, (0, 2));self.assertEqual(valid.shape, (0,))
        uv, valid = image_to_plane(np.array([[32., 24.]]), {**horizontal_plane(), 'valid': False}, camera(), downward_pose())
        self.assertFalse(valid[0]);self.assertTrue(np.isnan(uv).all())


if __name__ == '__main__':
    unittest.main()
