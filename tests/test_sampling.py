"""Timestamp indexing and selection tests; run with unittest discovery."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from thermal_mosaic.sampling import sample_pairs
from thermal_mosaic.video import probe_video


def make_index(timestamps):
    return {"frames": [
        {"frame_id": i + 1, "pts_ticks": None,
         "timestamp_seconds": t, "relative_seconds": t - timestamps[0],
         "duration_seconds": None, "width": 100, "height": 80}
        for i, t in enumerate(timestamps)
    ]}


class SamplingTests(unittest.TestCase):
    def test_reproducible_and_seed_changes_interior_selection(self):
        index = make_index([i / 25 for i in range(2501)])
        before = copy.deepcopy(index)
        first = sample_pairs(index, seed=71)
        self.assertEqual(first, sample_pairs(index, seed=71))
        second = sample_pairs(index, seed=72)
        self.assertNotEqual(first["selection"]["anchors"], second["selection"]["anchors"])
        self.assertNotEqual([(p["a"], p["b"]) for p in first["pairs"]],
                            [(p["a"], p["b"]) for p in second["pairs"]])
        self.assertEqual(index, before)
        self.assertTrue(first["selection"]["selected_before_scoring"])

    def test_duration_strata_use_time_not_frame_density(self):
        times = [i / 100 for i in range(100)] + [10.0, 20.0, 30.0, 40.0]
        result = sample_pairs(make_index(times), anchors=4, lags=(0.2,), seed=3)
        for i, anchor in enumerate(result["selection"]["anchors"]):
            self.assertLessEqual(i * 10, anchor["draw_timestamp_seconds"])
            self.assertLessEqual(anchor["draw_timestamp_seconds"], (i + 1) * 10)

    def test_one_frame_has_no_pairs_and_reports_skipped_requests(self):
        result = sample_pairs(make_index([37.5]), anchors=3)
        self.assertEqual(result["pairs"], [])
        self.assertEqual([f["frame_id"] for f in result["samples"]], [1])
        self.assertTrue(result["skipped"])
        self.assertIsNone(result["selection"]["median_interval_seconds"])

    def test_short_video_skips_impossible_lags(self):
        result = sample_pairs(make_index([0.0, 0.04, 0.08]), lags=(0.2, 1.0))
        self.assertEqual(result["pairs"], [])
        self.assertTrue(all(s["reason"] in {"target_before_video", "target_after_video"}
                            for s in result["skipped"]))

    def test_low_fps_snaps_to_actual_distinct_frames(self):
        result = sample_pairs(make_index([10.0, 11.0, 12.0]), anchors=0,
                              lags=(0.2, 1.0, 4.0))
        self.assertEqual({(p["a"], p["b"]) for p in result["pairs"]}, {(1, 2), (2, 3)})
        self.assertTrue(all(p["actual_separation_seconds"] == 1 for p in result["pairs"]))
        self.assertTrue(any(s.get("requested_separation_seconds") == 4 for s in result["skipped"]))
        self.assertTrue(any(s["reason"] == "duplicate_pair_merged" for s in result["skipped"]))

    def test_boundaries_cover_first_and_last_without_random_anchors(self):
        result = sample_pairs(make_index([5 + i * 0.1 for i in range(101)]),
                              anchors=0, lags=(1.0,))
        self.assertEqual({(p["a"], p["b"]) for p in result["pairs"]}, {(1, 11), (91, 101)})
        self.assertTrue(all(p["kind"] == "boundary" for p in result["pairs"]))

    def test_mathematical_midpoint_tie_prefers_earlier_despite_float_roundoff(self):
        result = sample_pairs(make_index([254.0, 254.36, 254.44, 255.0]),
                              anchors=0, lags=(0.4,), max_gap_pairs=0)
        beginning = next(p for p in result["pairs"] if p["a"] == 1)
        self.assertEqual(beginning["b"], 2)

    def test_irregular_timestamps_not_frame_number_determine_separation(self):
        result = sample_pairs(make_index([8.0, 8.04, 8.08, 8.16, 8.20]),
                              anchors=0, lags=(0.16,))
        by_endpoints = {(p["a"], p["b"]): p for p in result["pairs"]}
        self.assertIn((1, 4), by_endpoints)
        self.assertAlmostEqual(by_endpoints[(1, 4)]["actual_separation_seconds"], 0.16)
        self.assertEqual(by_endpoints[(3, 4)]["kind"], "timestamp_gap")
        self.assertAlmostEqual(by_endpoints[(3, 4)]["actual_separation_seconds"], 0.08)
        self.assertIsNone(by_endpoints[(3, 4)]["requested_separation_seconds"])

    def test_gap_selection_keeps_largest_with_tie_break_and_configurable_limit(self):
        index = make_index([0, 1, 2, 3, 5, 6, 10, 11, 12, 15, 16, 17])
        result = sample_pairs(index, anchors=0, lags=(), max_gap_pairs=2)
        self.assertEqual({(p["a"], p["b"]) for p in result["pairs"]}, {(6, 7), (9, 10)})
        self.assertEqual(result["selection"]["timestamp_gap_candidates"], 3)
        self.assertEqual(sample_pairs(index, anchors=0, lags=(), max_gap_pairs=0)["pairs"], [])

    def test_gap_duplicate_is_unique_and_marked_stress(self):
        result = sample_pairs(make_index([0, 1, 2, 5]), anchors=0, lags=(3,))
        pairs = [(p["a"], p["b"]) for p in result["pairs"]]
        self.assertEqual(len(pairs), len(set(pairs)))
        stress = next(p for p in result["pairs"] if (p["a"], p["b"]) == (3, 4))
        self.assertEqual(stress["kind"], "timestamp_gap")
        self.assertGreaterEqual(len(stress["reasons"]), 2)
        self.assertIn(3.0, stress["requested_separations_seconds"])

    def test_selected_pairs_reference_samples_and_ids_are_stable(self):
        result = sample_pairs(make_index([i * 0.04 for i in range(1000)]))
        ids = {f["frame_id"] for f in result["samples"]}
        self.assertEqual(len(ids), len(result["samples"]))
        for pair in result["pairs"]:
            self.assertIn(pair["a"], ids)
            self.assertIn(pair["b"], ids)
            self.assertLess(pair["a"], pair["b"])
        self.assertEqual([p["pair_id"] for p in result["pairs"]],
                         [f"pair_{i + 1:04d}" for i in range(len(result["pairs"]))])

    def test_validation(self):
        for times in ([], [1, 1], [2, 1], [0, float("nan")]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                sample_pairs(make_index(times))
        for kwargs in ({"anchors": -1}, {"lags": (0,)}, {"lags": (-1,)},
                       {"lags": (float("inf"),)}, {"max_gap_pairs": -1},
                       {"gap_factor": 0.5}, {"seed": 1.3}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                sample_pairs(make_index([0, 1]), **kwargs)


class ProbeVideoTests(unittest.TestCase):
    def document(self):
        return {
            "streams": [{"codec_type": "video", "index": 0, "width": 13, "height": 9,
                         "time_base": "1/1000", "pix_fmt": "gray16le",
                         "avg_frame_rate": "999/1", "sample_aspect_ratio": "1:1",
                         "side_data_list": [{"rotation": -90}]}],
            "frames": [{"media_type": "video", "width": 13, "height": 9,
                        "pts": pts, "pts_time": f"{pts / 1000:.6f}", "duration": 40}
                       for pts in (1000, 1040, 1120)],
            "format": {"duration": "0.16"},
        }

    def probe(self, doc):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "video.mp4"
            path.touch()
            result = CompletedProcess([], 0, stdout=json.dumps(doc), stderr="")
            with patch("thermal_mosaic.video.subprocess.run", return_value=result) as mocked:
                index = probe_video(path)
            return index, mocked.call_args.args[0]

    def test_probe_preserves_actual_pts_raster_rotation_and_depth(self):
        index, command = self.probe(self.document())
        self.assertEqual([f["pts_ticks"] for f in index["frames"]], [1000, 1040, 1120])
        self.assertEqual([f["timestamp_seconds"] for f in index["frames"]], [1.0, 1.04, 1.12])
        self.assertAlmostEqual(index["frames"][-1]["relative_seconds"], 0.12)
        self.assertEqual((index["width"], index["height"]), (13, 9))
        self.assertEqual(index["rotation_degrees"], -90)
        self.assertFalse(index["rotation_applied"])
        self.assertEqual(index["bit_depth"], 16)
        self.assertEqual(index["sample_aspect_ratio"], "1:1")
        self.assertEqual(command[command.index("-threads") + 1], "2")
        self.assertIn("frame_side_data=", command[command.index("-show_entries") + 1])

    def test_probe_does_not_invent_missing_pts_from_best_effort_or_fps(self):
        doc = self.document()
        del doc["frames"][1]["pts"]
        del doc["frames"][1]["pts_time"]
        doc["frames"][1]["best_effort_timestamp"] = 1040
        with self.assertRaisesRegex(ValueError, "no valid presentation timestamp"):
            self.probe(doc)

    def test_probe_accepts_actual_pts_time_without_ticks(self):
        doc = self.document()
        for frame in doc["frames"]:
            del frame["pts"]
        index, _ = self.probe(doc)
        self.assertTrue(all(f["pts_ticks"] is None for f in index["frames"]))
        self.assertEqual(index["frames"][1]["timestamp_seconds"], 1.04)

    def test_probe_rejects_duplicate_backwards_pts_or_changing_dimensions(self):
        for modification in ({"pts": 1000}, {"pts": 999}, {"width": 14}):
            doc = self.document()
            doc["frames"][1].update(modification)
            with self.subTest(modification=modification), self.assertRaises(ValueError):
                self.probe(doc)


if __name__ == "__main__":
    unittest.main()
