from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from thermal_mosaic.frame_pose import estimate_frame_pose
from thermal_mosaic.localization import (LOCALIZATION_POLICY, FrameLocalizer, _empty_matches, _flow_matches,
                                         _frame_output, _merge_matches)


@unittest.skipUnless(importlib.util.find_spec('pycolmap'), 'PyCOLMAP is required')
class FramePoseTests(unittest.TestCase):
    def fixture(self, spread):
        from pycolmap import Camera

        camera = Camera(model='SIMPLE_RADIAL', width=640, height=512, params=[790., 320., 256., -.25])
        random = np.random.default_rng(48)
        normalized = random.uniform(-spread, spread, size=(120, 2))
        depth = random.uniform(4., 8., size=120)
        camera_xyz = np.column_stack((normalized * depth[:, None], depth))
        angle = .12
        rotation = np.array([[np.cos(angle), 0., np.sin(angle)], [0., 1., 0.],
                             [-np.sin(angle), 0., np.cos(angle)]])
        translation = np.array([.31, -.19, 1.45])
        xyz = (camera_xyz - translation) @ rotation
        xy = camera.img_from_cam(camera_xyz)
        return camera, xyz, xy, rotation, translation

    def test_recovers_pose_with_outliers_without_moving_intrinsics(self):
        camera, xyz, xy, rotation, translation = self.fixture(.29)
        params = camera.params.copy()
        xy[:18] += [45., -25.]
        xy[18] = [-1., 33.]
        ids = np.arange(120) + 100
        order = np.random.default_rng(7).permutation(len(ids))
        fitted = estimate_frame_pose(camera, xy[order], xyz[order], ids[order], seed=42)
        self.assertTrue(fitted['accepted'], fitted)
        self.assertEqual(fitted['inlier_point_ids'], ids[19:].tolist())
        self.assertGreaterEqual(fitted['coverage']['occupied_grid_cells'], 8)
        self.assertEqual(fitted['outside_image_count'], 1)
        self.assertLess(fitted['reprojection_error_px']['p90'], .1)
        np.testing.assert_allclose(fitted['world_to_camera']['rotation'], rotation, atol=1e-5)
        np.testing.assert_allclose(fitted['world_to_camera']['translation'], translation, atol=1e-5)
        np.testing.assert_allclose(fitted['camera_center'], -rotation.T @ translation, atol=1e-5)
        np.testing.assert_array_equal(camera.params, params)
        self.assertEqual(fitted, estimate_frame_pose(camera, xy, xyz, ids, seed=42))

    def test_low_spatial_support_never_publishes_a_pose(self):
        camera, xyz, xy, _, _ = self.fixture(.015)
        result = estimate_frame_pose(camera, xy, xyz, np.arange(len(xy)), seed=42)
        self.assertEqual(result['status'], 'rejected')
        self.assertIn('insufficient_image_coverage', result['failed_checks'])
        self.assertIsNone(result['world_to_camera'])
        self.assertIsNone(result['camera_center'])
        self.assertGreater(result['inlier_count'], 100)
        with self.assertRaisesRegex(ValueError, 'point ID may occur only once'):
            estimate_frame_pose(camera, xy, xyz, [2] * len(xy))


class LandmarkTransferTests(unittest.TestCase):
    def test_lk_round_trip_honors_corner_origin_and_valid_pixel_masks(self):
        image = np.zeros((24, 32), dtype=np.uint8)
        anchor = {'image': image, 'mask': np.full_like(image, 255),
                  'point_ids': np.array([101, 102, 103]), 'xyz': np.arange(9).reshape(3, 3),
                  'xy': np.array([[4.5, 5.5], [10.5, 11.5], [22.5, 16.5]])}
        target = {'matching': image, 'valid_mask': np.full_like(image, 255)}
        target['valid_mask'][11, 12] = 0
        anchor['mask'][16, 23] = 0
        direction = iter((False, True))

        def flow(_first, _second, points, _unused, **_options):
            if next(direction):
                np.testing.assert_array_equal(points, [[6., 5.], [24., 16.]])
                return np.array([[[4., 5.]], [[23., 16.]]], dtype=np.float32), np.ones((2, 1)), None
            np.testing.assert_array_equal(points, [[4., 5.], [10., 11.], [22., 16.]])
            return (points + [2., 0.]).astype(np.float32).reshape(-1, 1, 2), np.ones((3, 1)), None

        with patch('thermal_mosaic.localization.cv2.calcOpticalFlowPyrLK', side_effect=flow):
            matches = _flow_matches(anchor, target, 40.)
        np.testing.assert_array_equal(matches['xy'], [[6.5, 5.5]])
        np.testing.assert_array_equal(matches['point_ids'], [101])
        np.testing.assert_array_equal(matches['xyz'], [[0, 1, 2]])
        np.testing.assert_array_equal(matches['scores'], [0.])

    def test_merge_drops_disagreeing_landmarks_and_keeps_stronger_agreements(self):
        first = {'xy': np.array([[20., 20.], [40., 40.], [60., 60.]]), 'xyz': np.zeros((3, 3)),
                 'point_ids': np.array([2, 4, 8]), 'scores': np.array([.14, .29, .3])}
        second = {'xy': np.array([[20.04, 20.], [54., 54.], [10., 10.]]), 'xyz': np.zeros((3, 3)),
                  'point_ids': np.array([2, 4, 3]), 'scores': np.array([.03, .02, .1])}
        matches, conflicts = _merge_matches([first, second], 100.)
        self.assertEqual(conflicts, 1)
        self.assertEqual(sorted(matches['point_ids']), [2, 3, 8])
        np.testing.assert_array_equal(matches['xy'][matches['point_ids'] == 2], [[20.04, 20.]])

    def test_nearby_anchors_skip_the_query_keyframe_and_do_not_bridge_long_gaps(self):
        bound = LOCALIZATION_POLICY['max_anchor_seconds']
        localizer = FrameLocalizer({'keyframes': {2: {'timestamp_seconds': 0.},
                                                  5: {'timestamp_seconds': .5 * bound},
                                                  8: {'timestamp_seconds': bound}},
                                    'camera': SimpleNamespace(width=64, height=48),
                                    'preprocessing': {'variant': 'raw', 'config': {}}, 'database_path': None})
        self.assertEqual(localizer.nearby(.5 * bound), [2, 8])
        self.assertEqual(localizer.nearby(.25 * bound), [2, 5])
        self.assertEqual(localizer.nearby(3. * bound), [])
        result, matches = localizer.localize({'frame_id': 20, 'timestamp_seconds': 3. * bound}, None)
        self.assertEqual(result['reason'], 'no_nearby_registered_anchor')
        self.assertEqual(result['anchors'], [])
        self.assertEqual(len(matches['point_ids']), 0)
        self.assertIsNone(result['world_to_camera'])

    def test_frame_output_retains_reference_rejected_and_estimated_records_in_order(self):
        fixed_pose = np.column_stack((np.eye(3), [-2., 0., 1.]))
        reference = {'model_id': 0, 'plane': None, 'keyframes': {2: {
            'cam_from_world': fixed_pose, 'camera_center': np.array([2., 0., -1.])}}}
        frames = [{'frame_id': frame_id, 'relative_seconds': .04 * (frame_id - 1), 'pts_ticks': (frame_id - 1) * 4,
                   'timestamp_seconds': .04 * (frame_id - 1)} for frame_id in range(1, 4)]
        attempted = []

        def localize(frame, _image):
            attempted.append(frame['frame_id'])
            if frame['frame_id'] == 1:
                return ({'status': 'rejected', 'reason': 'insufficient_correspondences', 'world_to_camera': None,
                         'camera_center': None, 'inlier_count': 0}, _empty_matches())
            return ({'status': 'accepted', 'method': 'lk', 'reason': None,
                     'world_to_camera': {'rotation': np.eye(3).tolist(), 'translation': [0., -1., 1.]},
                     'camera_center': [0., 1., -1.], 'inlier_count': 30}, _empty_matches())

        def decode(*_args):
            for frame in frames:
                yield frame, np.zeros((24, 32, 3), dtype=np.uint8)

        with TemporaryDirectory() as temporary, ThreadPoolExecutor(max_workers=2) as executor:
            output = Path(temporary)
            with patch('thermal_mosaic.localization.iter_tracking_frames', side_effect=decode):
                rows, _, summary = _frame_output(SimpleNamespace(ffmpeg='ffmpeg', threads=2), {'frames': frames},
                                                 SimpleNamespace(reference=reference, localize=localize), output, executor)
            raw = [json.loads(line) for line in (output / 'poses.jsonl.pending').read_text().splitlines()]
        self.assertEqual(sorted(attempted), [1, 3])
        self.assertEqual([row['frame_id'] for row in rows], [1, 2, 3])
        self.assertEqual([row['status'] for row in raw], ['rejected', 'fixed', 'accepted'])
        self.assertEqual(summary['counts'], {'fixed': 1, 'rejected': 1, 'accepted': 1})
        self.assertEqual(summary['rejection_reasons'], {'insufficient_correspondences': 1})
        self.assertIsNone(raw[0]['world_to_camera'])
        self.assertEqual(raw[1]['world_to_camera']['translation'], fixed_pose[:, 3].tolist())
