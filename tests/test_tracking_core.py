"""Synthetic tracking and geometry tests; no user video or GT annotations."""
import json
import math
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from thermal_mosaic.processing import preprocess
from thermal_mosaic.tracking_core import (
    DEFAULT_CONFIG, _fit_points, direct_pair, geometry_motion, keyframe_reasons, track_pair,
    verify_keyframe_pair,
)


class TrackingCoreTests(unittest.TestCase):
    @staticmethod
    def textured_pair(dx=6, dy=4):
        rng = np.random.default_rng(41)
        image = rng.integers(0, 256, (240, 320), dtype=np.uint8)
        image = cv2.GaussianBlur(image, (3, 3), 0.7)
        matrix = np.array([[1.0, 0, dx], [0, 1.0, dy], [0, 0, 1.0]])
        moved = cv2.warpPerspective(image, matrix, (320, 240))
        return image, moved, matrix

    def test_translation_lk_tracks_native_pixels(self):
        a, b, expected = self.textured_pair()
        pa, pb = preprocess(a), preprocess(b)
        before_a, before_b = a.copy(), b.copy()
        result = track_pair(pa, pb)
        self.assertTrue(result["diagnostic_pass"], result["failure_reasons"])
        self.assertEqual(result["method"], "lk")
        self.assertLessEqual(result["tracking_counters"]["source_points"], 1200)
        self.assertGreaterEqual(result["inliers"], 20)
        estimated = np.asarray(result["homography_a_to_b"])
        self.assertAlmostEqual(estimated[0, 2], expected[0, 2], delta=0.4)
        self.assertAlmostEqual(estimated[1, 2], expected[1, 2], delta=0.4)
        np.testing.assert_array_equal(a, before_a)
        np.testing.assert_array_equal(b, before_b)
        json.dumps(result, allow_nan=False)

    def test_tracking_respects_both_endpoint_masks(self):
        a, b, _ = self.textured_pair()
        pa = preprocess(a, boxes=[(30, 30, 65, 80)], box_padding_fraction=0)
        pb = preprocess(b, boxes=[(180, 80, 55, 90)], box_padding_fraction=0)
        result = track_pair(pa, pb)
        self.assertTrue(result["diagnostic_pass"], result["failure_reasons"])
        for key, prepared in (("inlier_points_a", pa), ("inlier_points_b", pb)):
            for x, y in result[key]:
                self.assertNotEqual(prepared["valid_mask"][int(y), int(x)], 0)

    def test_direct_pair_and_sift_fallback(self):
        a, b, _ = self.textured_pair()
        pa, pb = preprocess(a), preprocess(b)
        direct = direct_pair(pa, pb, {"max_features": 800})
        self.assertEqual(direct["method"], "direct_sift")
        self.assertTrue(direct["diagnostic_pass"], direct["failure_reasons"])
        result = track_pair(pa, pb, {"lk_max_points": 4, "max_features": 800})
        self.assertEqual(result["method"], "sift_fallback")
        self.assertTrue(result["tracking_counters"]["sift_fallback_used"])
        self.assertFalse(result["lk_diagnostic"]["diagnostic_pass"])
        self.assertTrue(result["diagnostic_pass"], result["failure_reasons"])
        json.dumps(result, allow_nan=False)

    def test_blank_and_all_masked_fail_without_nonfinite_json(self):
        blank = preprocess(np.zeros((80, 112), dtype=np.uint8))
        for pa, pb in ((blank, blank),
                       (preprocess(np.zeros((80, 112), np.uint8), boxes=[(0, 0, 112, 80)]), blank)):
            result = track_pair(pa, pb)
            self.assertFalse(result["diagnostic_pass"])
            self.assertEqual(result["method"], "sift_fallback")
            self.assertIsNone(result["homography_a_to_b"])
            self.assertTrue(result["lk_diagnostic"]["failure_reasons"])
            json.dumps(result, allow_nan=False)

    def test_collinear_and_nonfinite_correspondences_rejected(self):
        points = np.column_stack((np.linspace(10, 90, 25), np.full(25, 40)))
        result = _fit_points(points, points.copy(), (100, 120), (100, 120), DEFAULT_CONFIG)
        self.assertFalse(result["fitted"])
        self.assertIn("degenerate_match_geometry", result["failure_reasons"])
        points[0, 0] = np.nan
        result = _fit_points(points, points.copy(), (100, 120), (100, 120), DEFAULT_CONFIG)
        self.assertIn("nonfinite_keypoints", result["failure_reasons"])
        json.dumps(result, allow_nan=False)

    def test_geometry_translation_overlap_and_displacement(self):
        matrix = np.array([[1.0, 0, 40.0], [0, 1.0, 0], [0, 0, 1.0]])
        motion = geometry_motion(matrix, (200, 300), (200, 300))
        self.assertTrue(motion["valid"], motion)
        self.assertAlmostEqual(motion["overlap_fraction"], (299 - 40) / 299, places=6)
        self.assertAlmostEqual(motion["displacement_fraction"], 40 / math.hypot(200, 300), places=6)
        self.assertAlmostEqual(motion["rotation_degrees"], 0, places=6)
        self.assertAlmostEqual(motion["scale"], 1, places=6)

    def test_geometry_rotation_scale_and_no_overlap(self):
        affine = cv2.getRotationMatrix2D((149.5, 99.5), 20.0, 1.2)
        motion = geometry_motion(np.vstack((affine, [0, 0, 1])), (200, 300), (200, 300))
        self.assertTrue(motion["valid"], motion)
        self.assertAlmostEqual(abs(motion["rotation_degrees"]), 20.0, places=5)
        self.assertAlmostEqual(motion["scale"], 1.2, places=5)
        self.assertTrue(0 <= motion["overlap_fraction"] <= 1)
        far = geometry_motion([[1, 0, 400], [0, 1, 0], [0, 0, 1]], (200, 300), (200, 300))
        self.assertTrue(far["valid"])
        self.assertEqual(far["overlap_fraction"], 0)

    def test_geometry_rejects_invalid_homographies(self):
        for matrix in (None, np.zeros((3, 3)), np.full((3, 3), np.nan),
                       [[1, 0, 0], [0, 1, 0], [0.01, 0, -1]],
                       [[-1, 0, 299], [0, 1, 0], [0, 0, 1]]):
            result = geometry_motion(matrix, (200, 300), (200, 300))
            self.assertFalse(result["valid"], result)
            self.assertIsNone(result["overlap_fraction"])
            json.dumps(result, allow_nan=False)

    def test_small_rotation_tracking(self):
        a, _, _ = self.textured_pair()
        matrix = cv2.getRotationMatrix2D((159.5, 119.5), 3.0, 1.0)
        b = cv2.warpAffine(a, matrix, (320, 240))
        result = track_pair(preprocess(a), preprocess(b))
        self.assertTrue(result["diagnostic_pass"], result["failure_reasons"])
        motion = geometry_motion(result["homography_a_to_b"], a.shape, b.shape)
        self.assertTrue(motion["valid"])
        self.assertAlmostEqual(abs(motion["rotation_degrees"]), 3, delta=0.3)

    def test_keyframe_thresholds_use_timestamp_age(self):
        identity = geometry_motion(np.eye(3), (100, 200), (100, 200))
        self.assertEqual(keyframe_reasons(identity, 2.9), [])
        self.assertEqual(keyframe_reasons(identity, 3.0), ["max_interval"])
        self.assertEqual(keyframe_reasons(identity, 32.8 - 29.8), ["max_interval"])
        self.assertEqual(keyframe_reasons(identity, 3.0 - 1e-7), [])
        motion = {**identity, "overlap_fraction": 0.6, "displacement_fraction": 0.13,
                  "rotation_degrees": -13}
        self.assertEqual(keyframe_reasons(motion, 4), ["low_overlap", "displacement", "rotation", "max_interval"])
        self.assertEqual(keyframe_reasons({"valid": False}, 4), ["invalid_geometry"])
        with self.assertRaises(ValueError):
            keyframe_reasons(identity, -1)
        with self.assertRaises(ValueError):
            track_pair(preprocess(np.zeros((40, 60), np.uint8)),
                       preprocess(np.zeros((40, 60), np.uint8)), {"lk_max_points": 1201})

    def test_keyframe_sift_success_skips_lk(self):
        success = {"diagnostic_pass": True, "method": "direct_sift"}
        with patch('thermal_mosaic.tracking_core.direct_pair', return_value=success), \
             patch('thermal_mosaic.tracking_core._lk_pair') as lk:
            self.assertIs(verify_keyframe_pair({}, {}), success)
            lk.assert_not_called()

    def test_keyframe_fresh_lk_fallback_preserves_masks_and_gates(self):
        a, b, _ = self.textured_pair()
        pa = preprocess(a, boxes=[(30, 30, 65, 80)], box_padding_fraction=0)
        pb = preprocess(b, boxes=[(180, 80, 55, 90)], box_padding_fraction=0)
        failed_sift = {"diagnostic_pass": False, "method": "direct_sift", "fitted": False,
                       "failure_reasons": ["insufficient_descriptors"], "inliers": 0,
                       "tracking_counters": {"sift_features_a": 7, "sift_features_b": 8},
                       "inlier_points_a": [], "inlier_points_b": []}
        from thermal_mosaic.tracking_core import _lk_pair
        with patch('thermal_mosaic.tracking_core.direct_pair', return_value=failed_sift), \
             patch('thermal_mosaic.tracking_core._lk_pair', wraps=_lk_pair) as lk:
            result = verify_keyframe_pair(pa, pb)
        self.assertTrue(result['diagnostic_pass'], result['failure_reasons'])
        self.assertEqual(result['method'], 'direct_lk_fallback')
        self.assertIs(lk.call_args.args[0], pa)
        self.assertIs(lk.call_args.args[1], pb)
        self.assertEqual(len(lk.call_args.args), 3)
        self.assertFalse(lk.call_args.kwargs)
        self.assertEqual(result['settings']['minimum_inliers'], 20)
        self.assertEqual(result['settings']['minimum_grid_cells'], 6)
        self.assertFalse(result['sift_diagnostic']['diagnostic_pass'])
        self.assertNotIn('inlier_points_a', result['sift_diagnostic'])
        self.assertEqual(result['tracking_counters']['sift_features_a'], 7)
        self.assertEqual(result['tracking_counters']['sift_features_b'], 8)
        for key, prepared in (("inlier_points_a", pa), ("inlier_points_b", pb)):
            for x, y in result[key]:
                self.assertNotEqual(prepared['valid_mask'][int(y), int(x)], 0)
        json.dumps(result, allow_nan=False)

    def test_keyframe_failed_attempts_remain_explicit(self):
        prepared = preprocess(np.zeros((80, 112), np.uint8), boxes=[(0, 0, 112, 80)])
        result = verify_keyframe_pair(prepared, prepared)
        self.assertFalse(result['diagnostic_pass'])
        self.assertFalse(result['sift_diagnostic']['diagnostic_pass'])
        self.assertFalse(result['lk_diagnostic']['diagnostic_pass'])
        self.assertIn('empty_valid_mask', result['lk_diagnostic']['failure_reasons'])
        self.assertIsNone(result['homography_a_to_b'])
        json.dumps(result, allow_nan=False)

    def test_all_entry_points_honor_explicit_thread_count(self):
        prepared = preprocess(np.zeros((40, 60), np.uint8))
        for function in (direct_pair, track_pair, verify_keyframe_pair):
            with patch('thermal_mosaic.tracking_core.cv2.setNumThreads', wraps=cv2.setNumThreads) as setter:
                function(prepared, prepared, {'threads': 1})
            self.assertTrue(setter.call_args_list)
            self.assertTrue(all(call.args == (1,) for call in setter.call_args_list))
            with self.assertRaises(ValueError):
                function(prepared, prepared, {'threads': 0})
        with patch('thermal_mosaic.tracking_core.cv2.setNumThreads', wraps=cv2.setNumThreads) as setter:
            direct_pair(prepared, prepared)
        setter.assert_called_once_with(2)


if __name__ == "__main__":
    unittest.main()
