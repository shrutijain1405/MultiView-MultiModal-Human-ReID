"""Synthetic tests; run from the package root with unittest discovery or pytest."""
import json
import unittest

import cv2
import numpy as np

from thermal_mosaic.processing import (
    VARIANTS, aggregate, features, match_pair, preprocess, scene_change_score,
)


class ProcessingTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(5).integers(0, 256, (96, 160, 3), dtype=np.uint8)

    def test_native_dimensions_and_original_preserved(self):
        before = self.image.copy()
        for variant in VARIANTS:
            prepared = preprocess(self.image, variant)
            self.assertEqual(prepared["matching"].shape, (96, 160))
            self.assertEqual(prepared["valid_mask"].shape, (96, 160))
            np.testing.assert_array_equal(prepared["original"], before)
            np.testing.assert_array_equal(prepared["original_to_match"], np.eye(3))
            self.assertFalse(np.shares_memory(prepared["original"], self.image))
        np.testing.assert_array_equal(self.image, before)
        raw = preprocess(self.image, "raw", border_fraction=0)
        np.testing.assert_array_equal(raw["matching"], cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY))

    def test_masks_never_change_processed_pixels(self):
        for variant in VARIANTS:
            unmasked = preprocess(self.image, variant, border_fraction=0)
            masked = preprocess(self.image, variant, border_fraction=0,
                                boxes=[(20, 30, 10, 15)], box_padding_fraction=0)
            np.testing.assert_array_equal(unmasked["matching"], masked["matching"])
            self.assertTrue(np.all(masked["valid_mask"][30:45, 20:30] == 0))
            self.assertEqual(np.count_nonzero(masked["valid_mask"] == 0), 150)

    def test_rgb_not_automatically_excluded(self):
        image = np.full((40, 60, 3), (0, 0, 255), dtype=np.uint8)
        default = preprocess(image, border_fraction=0)
        self.assertTrue(np.all(default["valid_mask"] == 255))
        self.assertFalse(np.any(default["chroma_exclusion_mask"]))
        thermal_only = preprocess(image, border_fraction=0, chroma_threshold=32,
                                  chroma_padding_fraction=0)
        self.assertFalse(np.any(thermal_only["valid_mask"]))
        np.testing.assert_array_equal(default["matching"], thermal_only["matching"])

    def test_fractional_padding_and_clipping(self):
        image = np.zeros((80, 120, 3), dtype=np.uint8)
        prepared = preprocess(image, border_fraction=0, boxes=[(-2, -2, 5, 5)],
                              box_padding_fraction=0.025)
        self.assertEqual(prepared["settings"]["box_padding_px"], 2)
        self.assertEqual(np.count_nonzero(prepared["valid_mask"] == 0), 25)
        outside = preprocess(image, border_fraction=0, boxes=[(500, 500, 10, 10)])
        self.assertTrue(np.all(outside["valid_mask"] == 255))

    def test_invalid_inputs_are_clear_errors(self):
        for boxes in [[(0, 0, -1, 4)], [(0, 0, float("nan"), 4)], [(0, 0, 3)], None]:
            with self.assertRaises(ValueError):
                preprocess(self.image, boxes=boxes)
        for image in [np.zeros((2, 20, 3), np.uint8), np.zeros((20, 20), np.float32)]:
            with self.assertRaises(ValueError):
                preprocess(image)
        with self.assertRaises(ValueError):
            preprocess(self.image, border_fraction=0.5)
        with self.assertRaises(ValueError):
            preprocess(self.image, chroma_threshold=float("nan"))

    def test_blank_and_all_masked_have_no_features(self):
        blank = preprocess(np.zeros((48, 80, 3), np.uint8))
        kp, desc = features(blank)
        self.assertEqual(kp, [])
        self.assertIsNone(desc)
        masked = preprocess(self.image, boxes=[(0, 0, 160, 96)])
        kp, desc = features(masked)
        self.assertEqual(kp, [])
        self.assertIsNone(desc)
        tiny = preprocess(np.zeros((8, 8, 3), np.uint8), border_fraction=0)
        self.assertEqual(features(tiny)[0], [])

    def test_feature_centres_respect_mask(self):
        prepared = preprocess(self.image, boxes=[(0, 0, 80, 96)], box_padding_fraction=0)
        kp, descriptors = features(prepared)
        for point in kp:
            x, y = point.pt
            self.assertNotEqual(prepared["valid_mask"][int(y), int(x)], 0)
        if descriptors is not None:
            self.assertEqual(len(kp), len(descriptors))

    def test_feature_cap_explicit_and_after_mask(self):
        prepared = preprocess(self.image, border_fraction=0)
        unlimited, _ = features(prepared, max_features=0)
        limited, desc = features(prepared, max_features=3)
        self.assertEqual(len(limited), min(3, len(unlimited)))
        if desc is not None:
            self.assertEqual(len(desc), len(limited))
        with self.assertRaises(ValueError):
            features(prepared, max_features=-1)

    @staticmethod
    def synthetic_features(collinear=False):
        rng = np.random.default_rng(7)
        if collinear:
            points = np.column_stack((np.linspace(20, 180, 36), np.full(36, 60.0)))
        else:
            points = np.array([(x, y) for y in np.linspace(12, 108, 6)
                               for x in np.linspace(20, 180, 6)])
        destination = points * 2.5 + np.array([3.0, -2.0])
        ka = [cv2.KeyPoint(float(x), float(y), 3) for x, y in points]
        kb = [cv2.KeyPoint(float(x), float(y), 3) for x, y in destination]
        descriptors = rng.normal(size=(len(points), 128)).astype(np.float32)
        return (ka, descriptors), (kb, descriptors.copy())

    def test_normalized_pair_diagnostics_different_image_sizes(self):
        a, b = self.synthetic_features()
        result = match_pair(a, b, (120, 200), (300, 500), seed=13)
        self.assertTrue(result["fitted"])
        self.assertTrue(result["diagnostic_pass"], result["failure_reasons"])
        self.assertEqual(result["inliers"], 36)
        self.assertEqual(result["occupied_grid_cells_a"], 16)
        self.assertAlmostEqual(result["inlier_hull_fraction_a"], 0.64, places=5)
        self.assertAlmostEqual(result["inlier_hull_fraction_b"], 0.64, places=5)
        self.assertLess(result["median_symmetric_error_fraction"], 1e-6)
        self.assertAlmostEqual(result["ransac_threshold_px"], np.hypot(300, 500) * 0.004)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result, match_pair(a, b, (120, 200), (300, 500), seed=13))

    def test_degenerate_match_geometry_rejected(self):
        a, b = self.synthetic_features(collinear=True)
        result = match_pair(a, b, (120, 200), (300, 500))
        self.assertFalse(result["diagnostic_pass"])
        self.assertFalse(result["fitted"])
        self.assertIn("degenerate_match_geometry", result["failure_reasons"])
        json.dumps(result, allow_nan=False)

    def test_no_features_and_null_aggregates(self):
        result = match_pair(([], None), ([], None), (96, 160), (160, 96))
        self.assertFalse(result["diagnostic_pass"])
        self.assertEqual(result["failure_reasons"], ["insufficient_descriptors"])
        for rows in [[], [result]]:
            summary = aggregate(rows)
            self.assertEqual(summary["fitted_pairs"], 0)
            self.assertIsNone(summary["median_pair_error_px"])
            self.assertIsNone(summary["median_pair_error_fraction"])
            self.assertIsNone(summary["median_inlier_hull_fraction"])
            self.assertIsNone(summary["minimum_inlier_hull_fraction"])
            json.dumps(summary, allow_nan=False)
        self.assertEqual(aggregate([result])["median_inliers"], 0)

    def test_aggregate_exposes_failed_fit_denominator(self):
        a, b = self.synthetic_features()
        fitted = match_pair(a, b, (120, 200), (300, 500))
        failed = match_pair(([], None), ([], None), (120, 200), (300, 500))
        summary = aggregate([fitted, failed])
        self.assertEqual(summary["pairs"], 2)
        self.assertEqual(summary["fitted_pairs"], 1)
        self.assertEqual(summary["unfitted_pairs"], 1)
        self.assertEqual(summary["minimum_inliers"], 0)
        self.assertAlmostEqual(summary["minimum_inlier_hull_fraction"], 0.64, places=5)
        json.dumps(summary, allow_nan=False)

    def test_scene_change_cue_bounded_and_not_pair_filter(self):
        black = np.zeros((60, 80, 3), np.uint8)
        white = np.full((120, 160, 3), 255, np.uint8)
        self.assertEqual(scene_change_score(black, black)["score"], 0.0)
        self.assertAlmostEqual(scene_change_score(black, white)["score"], 1.0)
        self.assertTrue(0 <= scene_change_score(self.image, black)["score"] <= 1)
        json.dumps(scene_change_score(self.image, black), allow_nan=False)


if __name__ == "__main__":
    unittest.main()
