import copy
import json
import unittest

import numpy as np

from thermal_mosaic import map_queries as q


def fixture():
    camera = {'camera_id': 1, 'model': 'SIMPLE_RADIAL', 'width': 64, 'height': 48, 'params': [32., 32., 24., 0.]}
    first = {'frame_id': 1, 'camera_id': 1, 'relative_seconds': 0., 'cam_from_world': [[1., 0., 0., 0.], [0., -1., 0., 0.], [0., 0., -1., 4.]], 'projection_center': [0., 0., 4.]}
    second = {'frame_id': 2, 'camera_id': 1, 'relative_seconds': 1., 'cam_from_world': [[1., 0., 0., -1.], [0., -1., 0., 0.], [0., 0., -1., 4.]], 'projection_center': [1., 0., 4.]}
    third = {'frame_id': 3, 'camera_id': 1, 'relative_seconds': 2., 'cam_from_world': [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., -4.]], 'projection_center': [0., 0., 4.]}
    model = {'model_id': 0, 'frames': [first, second, third], 'cameras': [camera]}
    plane = {'valid': True, 'normal': [0., 0., 1.], 'offset': 0., 'origin': [0., 0., 0.], 'u': [1., 0., 0.], 'v': [0., 1., 0.]}
    canvas = {'width': 64, 'height': 48, 'bounds_uv': [-4., -3., 4., 3.], 'plane_units_per_pixel': .125}
    return model, plane, canvas


class MapQueriesTests(unittest.TestCase):
    def test_map_pixel_center_has_exact_native_half_pixel_convention(self):
        model, plane, canvas = fixture()
        result = q.query_map_point([.5, .5], model, plane, canvas)
        np.testing.assert_allclose(result['plane_uv'], [-3.9375, -2.9375])
        first = next(row for row in result['frames'] if row['frame_id'] == 1)
        np.testing.assert_allclose(first['native_xy'], [0., 47.])
        np.testing.assert_allclose(first['colmap_xy'], [.5, 47.5])
        self.assertEqual(first['mask_status'], 'unknown')
        self.assertIsNone(first['mapping_mask_valid'])
        json.dumps(result, allow_nan=False)

    def test_all_geometric_hits_include_excluded_masks_and_source_ranks_first(self):
        model, plane, canvas = fixture()
        masks = {1: np.full((48, 64), 255, np.uint8), 2: np.zeros((48, 64), np.uint8)}
        result = q.query_map_point([32., 24.], model, plane, canvas, masks=masks, source_frame_id=2)
        self.assertEqual([row['frame_id'] for row in result['frames']], [2, 1])
        self.assertEqual(result['geometric_hit_count'], 2)
        self.assertEqual(result['evaluated_frame_count'], 3)
        self.assertEqual(result['frames'][0]['mask_status'], 'excluded_by_mask')
        self.assertTrue(result['frames'][0]['source_first'])
        self.assertFalse(result['frames'][0]['mapping_mask_valid'])
        self.assertTrue(result['frames'][1]['mapping_mask_valid'])
        self.assertEqual(result['excluded_frames'], [{'frame_id': 3, 'reason': 'invalid_camera_projection'}])

    def test_geometry_center_ranking_is_deterministic_without_masks(self):
        model, plane, canvas = fixture()
        result = q.query_map_point([32., 24.], model, plane, canvas)
        model['frames'].reverse()
        repeat = q.query_map_point([32., 24.], model, plane, canvas, source_frame_id=0)
        self.assertEqual(result, repeat)
        self.assertEqual([row['frame_id'] for row in result['frames']], [1, 2])
        self.assertTrue(all(row['mapping_mask_valid'] is None for row in result['frames']))

    def test_geometric_raster_edge_and_mapping_interpolation_are_distinct(self):
        model, plane, canvas = fixture()
        result = q.query_map_point([0., 24.], model, plane, canvas, masks={1: np.full((48, 64), 255, np.uint8)})
        self.assertEqual(len(result['frames']), 1)
        first = result['frames'][0]
        self.assertEqual(first['native_xy'][0], -.5)
        self.assertTrue(first['geometric_visibility'])
        self.assertFalse(first['interpolation_support_valid'])
        self.assertEqual(first['mask_status'], 'outside_native_interpolation_support')
        self.assertFalse(first['mapping_sample_valid'])

    def test_mask_checks_entire_bilinear_support_and_does_not_mutate(self):
        model, plane, canvas = fixture()
        mask = np.full((48, 64), 255, np.uint8)
        mask[23, 31] = 0
        mask.flags.writeable = False
        before = copy.deepcopy((model, plane, canvas))
        result = q.query_map_point([32., 24.], model, plane, canvas, masks={1: mask})
        self.assertEqual(result['frames'][0]['mask_status'], 'excluded_by_mask')
        self.assertEqual((model, plane, canvas), before)
        self.assertFalse(mask.flags.writeable)
        self.assertEqual(mask[23, 31], 0)

    def test_mask_shape_type_and_sampled_nonbinary_values_fail_closed(self):
        model, plane, canvas = fixture()
        for mask in (np.ones((47, 64), np.uint8), np.ones((48, 64), np.float32), np.full((48, 64), 128, np.uint8)):
            with self.subTest(shape=mask.shape, dtype=str(mask.dtype)), self.assertRaises(ValueError):
                q.query_map_point([32., 24.], model, plane, canvas, masks={1: mask})
        with self.assertRaises(ValueError):
            q.query_map_point([32., 24.], model, plane, canvas, masks={99: np.zeros((48, 64), np.uint8)})

    def test_outside_canvas_is_not_clamped_to_an_inside_query(self):
        model, plane, canvas = fixture()
        for point in ([-.1, 4.], [64., 24.], [12., 48.]):
            result = q.query_map_point(point, model, plane, canvas)
            self.assertEqual(result['status'], 'outside_canvas')
            self.assertFalse(result['inside_canvas'])
            self.assertEqual(result['frames'], [])
            self.assertEqual(result['evaluated_frame_count'], 0)

    def test_native_map_roundtrip_with_positive_and_negative_radial_distortion(self):
        for k in (0., .2, -.05):
            with self.subTest(k=k):
                model, plane, canvas = fixture()
                model['cameras'][0]['params'][3] = k
                pixels = np.array([[8., 10.], [27.2, 20.4], [45., 32.]])
                projected = q.native_pixels_to_map(pixels, model['frames'][0], model['cameras'][0], plane, canvas)
                self.assertTrue(all(projected['valid']))
                for original, mapped in zip(pixels, projected['map_xy']):
                    result = q.query_map_point(mapped, model, plane, canvas)
                    frame = next(row for row in result['frames'] if row['frame_id'] == 1)
                    np.testing.assert_allclose(frame['native_xy'], original, atol=1e-9)

    def test_reverse_preserves_outside_canvas_and_invalid_values_stay_unavailable(self):
        model, plane, canvas = fixture()
        result = q.native_pixels_to_map([[100., 10.], [float('nan'), 5.]], model['frames'][0], model['cameras'][0], plane, canvas)
        self.assertEqual(result['valid'], [True, False])
        self.assertEqual(result['in_canvas'], [False, False])
        self.assertGreater(result['map_xy'][0][0], canvas['width'])
        self.assertEqual(result['map_xy'][1], [None, None])
        self.assertEqual(result['native_xy'][1], [None, None])
        json.dumps(result, allow_nan=False)

    def test_box_corner_edges_and_full_raster_boundary_have_no_half_pixel_shift(self):
        model, plane, canvas = fixture()
        frame, camera = model['frames'][0], model['cameras'][0]
        result = q.project_box_to_map([8., 10., 16., 12.], frame, camera, plane, canvas)
        self.assertEqual(result['status'], 'projected')
        self.assertEqual(result['sample_count'], 32)
        np.testing.assert_allclose(result['perimeter_native_xy'][0], [7.5, 9.5])
        np.testing.assert_allclose(result['polygon_map'][0], [8., 38.])
        full = q.project_box_to_map([0., 0., 64., 48.], frame, camera, plane, canvas)
        self.assertTrue(all(full['valid']))
        self.assertFalse(all(full['in_canvas']))
        self.assertEqual(len(full['polygon_map']), 32)
        np.testing.assert_allclose(np.min(full['polygon_map'], axis=0), [0., 0.])
        np.testing.assert_allclose(np.max(full['polygon_map'], axis=0), [64., 48.])
        self.assertEqual(full['segments_map'][0][0], full['segments_map'][0][-1])

    def test_partial_native_box_is_clipped_and_disjoint_box_is_rejected(self):
        model, plane, canvas = fixture()
        frame, camera = model['frames'][0], model['cameras'][0]
        result = q.project_box_to_map([-10., -5., 20., 15.], frame, camera, plane, canvas)
        self.assertEqual(result['original_box_xywh'], [-10., -5., 20., 15.])
        self.assertEqual(result['clipped_box_xywh'], [0., 0., 10., 10.])
        self.assertTrue(result['was_clipped'])
        self.assertTrue(all(result['valid']))
        outside = q.project_box_to_map([64., 0., 3., 4.], frame, camera, plane, canvas)
        self.assertEqual(outside['status'], 'no_native_overlap')
        self.assertIsNone(outside['polygon_map'])
        self.assertEqual(outside['segments_map'], [])

    def test_box_perimeter_is_distortion_aware_not_four_corner_linear(self):
        model, plane, canvas = fixture()
        model['cameras'][0]['params'][3] = .3
        result = q.project_box_to_map([10., 10., 40., 28.], model['frames'][0], model['cameras'][0], plane, canvas)
        points = np.asarray(result['polygon_map'])
        deviation = np.linalg.norm(points[4] - (points[0] + points[8]) / 2)
        self.assertGreater(deviation, 1e-4)
        self.assertEqual(len(points), 32)

    def test_invalid_radial_perimeter_breaks_segments_without_joining_gaps(self):
        model, plane, canvas = fixture()
        model['cameras'][0]['params'][3] = -1.
        result = q.project_box_to_map([21., 13., 22., 22.], model['frames'][0], model['cameras'][0], plane, canvas)
        self.assertEqual(result['status'], 'partial_projection')
        self.assertIsNone(result['polygon_map'])
        self.assertEqual(len(result['segments_map']), 4)
        self.assertGreater(result['valid_sample_count'], 0)
        self.assertLess(result['valid_sample_count'], 32)
        valid_points = {tuple(point) for point, valid in zip(result['perimeter_map_xy'], result['valid']) if valid}
        for segment in result['segments_map']:
            self.assertTrue(all(tuple(point) in valid_points for point in segment))
            self.assertNotEqual(segment[0], segment[-1])
        json.dumps(result, allow_nan=False)

    def test_behind_and_parallel_rays_do_not_produce_object_positions(self):
        model, plane, canvas = fixture()
        frame, camera = model['frames'][2], model['cameras'][0]
        result = q.project_box_to_map([8., 8., 10., 10.], frame, camera, plane, canvas)
        self.assertEqual(result['status'], 'no_valid_projection')
        self.assertEqual(result['segments_map'], [])
        parallel = {'cam_from_world': [[0., 0., 1., -4.], [0., 1., 0., 0.], [-1., 0., 0., 0.]]}
        rays = q.native_pixels_to_map([[31.5, 23.5]], parallel, camera, plane, canvas)
        self.assertEqual(rays['valid'], [False])
        self.assertEqual(rays['map_xy'], [[None, None]])

    def test_malformed_geometry_and_boxes_fail_closed(self):
        model, plane, canvas = fixture()
        for point in ([float('inf'), 2.], [1., 2., 3.]):
            with self.assertRaises(ValueError):
                q.query_map_point(point, model, plane, canvas)
        for box in ([1., 2., 0., 4.], [1., 2., 3., -4.], [1., 2., float('nan'), 4.]):
            with self.assertRaises(ValueError):
                q.project_box_to_map(box, model['frames'][0], model['cameras'][0], plane, canvas)
        malformed = copy.deepcopy(model)
        malformed['frames'][0]['cam_from_world'][0][0] = 2.
        with self.assertRaises(ValueError):
            q.query_map_point([2., 2.], malformed, plane, canvas)
        with self.assertRaises(ValueError):
            q.query_map_point([2., 2.], model, plane, {**canvas, 'width': 20})
        with self.assertRaises(ValueError):
            q.query_map_point([2., 2.], model, plane, canvas, source_frame_id=True)

    def test_policy_result_cannot_mutate_later_queries(self):
        model, plane, canvas = fixture()
        result = q.query_map_point([32., 24.], model, plane, canvas)
        result['policy']['box_samples_per_edge'] = 100
        self.assertEqual(q.MAP_QUERY_POLICY['box_samples_per_edge'], 9)


if __name__ == '__main__':
    unittest.main()
