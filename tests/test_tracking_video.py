"""Actual-time tracking selection and small generated streaming fixtures."""

import contextlib
import copy
from fractions import Fraction
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from thermal_mosaic.tracking_video import iter_tracking_frames, select_tracking_frames
from thermal_mosaic.video import probe_video


def index_for(times):
    return {"video_path": "unused.mp4", "width": 4, "height": 2, "time_base": "1/1000",
            "frames": [{"frame_id": i + 1, "timestamp_seconds": t, "relative_seconds": t - times[0],
                        "pts_ticks": round(t * 1000), "width": 4, "height": 2, "duration_seconds": None}
                       for i, t in enumerate(times)]}


class TrackingSelectionTests(unittest.TestCase):
    def test_irregular_actual_times_and_boundaries(self):
        index = index_for([10, 10.1, 10.35, 10.4, 10.9])
        before = copy.deepcopy(index)
        selected = select_tracking_frames(index, 0.2)
        self.assertEqual([frame["frame_id"] for frame in selected], [1, 2, 4, 5])
        self.assertEqual(index, before)

    def test_midpoint_tie_prefers_earlier(self):
        selected = select_tracking_frames(index_for([254, 254.36, 254.44, 255]), 0.4)
        self.assertEqual([f["frame_id"] for f in selected], [1, 2, 4])

    def test_short_one_frame_and_interval_beyond_duration(self):
        self.assertEqual(len(select_tracking_frames(index_for([7.0]))), 1)
        self.assertEqual([f["frame_id"] for f in select_tracking_frames(index_for([1, 1.01, 1.02]), 5)], [1, 3])

    def test_tiny_interval_deduplicates_without_allocating_a_huge_grid(self):
        index = index_for([i / 10 for i in range(100)])
        self.assertEqual(select_tracking_frames(index, 1e-20), index["frames"])

    def test_bad_interval_and_index(self):
        for interval in (0, -1, float("nan"), float("inf"), True, "bad"):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                select_tracking_frames(index_for([0, 1]), interval)
        for times in ([], [0, 0], [1, 0], [0, float("inf")]):
            with self.subTest(times=times), self.assertRaises((ValueError, OverflowError)):
                select_tracking_frames(index_for(times))


HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_FFMPEG = shutil.which("ffmpeg") and shutil.which("ffprobe")


class FakeProcess:
    def __init__(self, output, returncode=0):
        self.stdout = io.BytesIO(output)
        self.pid = 12345
        self.returncode = None
        self.final_code = returncode

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = self.final_code
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.returncode = -9


@unittest.skipUnless(HAS_NUMPY, "NumPy required for raw-frame streaming")
class TrackingDecoderFailureTests(unittest.TestCase):
    def test_truncated_extra_and_error_exit_are_failures(self):
        for output, code, message in ((b"x" * 23, 0, "EOF"), (b"x" * 25, 0, "extra"), (b"x" * 24, 7, "exit code")):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as tmp:
                index = index_for([0])
                log = Path(tmp) / "decode.log"
                process = FakeProcess(output, code)
                with patch("thermal_mosaic.tracking_video._filter_file_option", return_value="-filter_script:v"), \
                     patch("thermal_mosaic.tracking_video.subprocess.Popen", return_value=process):
                    with self.assertRaisesRegex(RuntimeError, message):
                        list(iter_tracking_frames(index, index["frames"], log))
                audit = json.loads(log.with_suffix(".log.verification.json").read_text())
                self.assertEqual(audit["status"], "failed")
                self.assertFalse(audit["decoder_running_after_cleanup"])
                self.assertFalse(Path(audit["filter_script"]).exists())

    def test_exact_integer_ticks_are_required(self):
        index = index_for([0])
        index["frames"][0]["pts_ticks"] = None
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "integer pts_ticks"):
            list(iter_tracking_frames(index, index["frames"], Path(tmp) / "decode.log"))

    def test_long_selection_is_in_filter_script_not_argv(self):
        index = index_for([i for i in range(9750)])
        samples = [index["frames"][(i // 2) * 3 + i % 2] for i in range(6500)]
        seen = {}
        def fake_launch(command, **kwargs):
            seen["command"] = command
            seen["script_size"] = Path(command[command.index("-filter_script:v") + 1]).stat().st_size
            return FakeProcess(b"x" * 24)
        with tempfile.TemporaryDirectory() as tmp:
            with patch("thermal_mosaic.tracking_video._filter_file_option", return_value="-filter_script:v"), \
                 patch("thermal_mosaic.tracking_video.subprocess.Popen", side_effect=fake_launch):
                with contextlib.closing(iter_tracking_frames(index, samples, Path(tmp) / "decode.log")) as decoder:
                    next(decoder)
            self.assertGreater(seen["script_size"], 60000)
            self.assertLess(max(map(len, seen["command"])), 1000)
            self.assertEqual(seen["command"][seen["command"].index("-frames:v") + 1], "6500")


@unittest.skipUnless(HAS_NUMPY and HAS_FFMPEG, "FFmpeg, ffprobe and NumPy required")
class TrackingVideoIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="tracking_video_tests_")
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def video(self, irregular=False, rotation=False, frame_count=8, size=(48, 32), rate=5):
        target = self.root / "fixture.mkv"
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "2",
                   "-f", "lavfi", "-i", f"testsrc2=size={size[0]}x{size[1]}:rate={rate}",
                   "-frames:v", str(frame_count)]
        if irregular:
            command += ["-vf", "setpts=PTS+2/TB+if(gte(N\\,3)\\,0.2/TB\\,0)", "-fps_mode", "vfr"]
        command += ["-c:v", "ffv1", "-threads", "2", str(target)]
        subprocess.run(command, check=True, capture_output=True)
        if rotation:
            plain, rotated = self.root / "plain.mp4", self.root / "rotated.mp4"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(target),
                            "-c:v", "libx264", "-threads", "2", str(plain)], check=True, capture_output=True)
            help_text = subprocess.run(["ffmpeg", "-hide_banner", "-h", "full"], check=True,
                                       capture_output=True, text=True).stdout
            command = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
            if "-display_rotation" in help_text:
                command += ["-display_rotation:v:0", "90", "-noautorotate", "-i", str(plain), "-c", "copy"]
            else:
                command += ["-i", str(plain), "-c", "copy", "-metadata:s:v:0", "rotate=90"]
            subprocess.run(command + [str(rotated)], check=True, capture_output=True)
            target = rotated
        return probe_video(target)

    def test_stream_validates_exact_nonzero_irregular_pts(self):
        import numpy as np
        index = self.video(irregular=True)
        self.assertGreater(index["first_timestamp_seconds"], 0)
        deltas = {round(b["timestamp_seconds"] - a["timestamp_seconds"], 6)
                  for a, b in zip(index["frames"], index["frames"][1:])}
        self.assertGreater(len(deltas), 1)
        samples = select_tracking_frames(index, 0.35)
        log = self.root / "decode.log"
        with contextlib.closing(iter_tracking_frames(index, samples, log)) as decoder:
            yielded = list(decoder)
        self.assertEqual([sample["frame_id"] for sample, _ in yielded], [s["frame_id"] for s in samples])
        self.assertTrue(all(image.shape == (32, 48, 3) and image.dtype == np.uint8 for _, image in yielded))
        audit = json.loads(log.with_suffix(".log.verification.json").read_text())
        self.assertEqual(audit["status"], "verified")
        self.assertTrue(audit["all_pts_match_index"])
        self.assertEqual(len(audit["verified_frames"]), len(samples))
        for actual, expected in zip(audit["verified_frames"], samples):
            self.assertEqual(Fraction(actual["exact_timestamp_seconds"]), expected["pts_ticks"] * Fraction(index["time_base"]))

    def test_rotation_keeps_native_raster(self):
        index = self.video(rotation=True)
        self.assertEqual(abs(index["rotation_degrees"]), 90)
        samples = select_tracking_frames(index, 0.5)
        decoded = list(iter_tracking_frames(index, samples, self.root / "decode.log"))
        self.assertTrue(all(image.shape == (32, 48, 3) for _, image in decoded))

    def test_early_close_terminates_child_and_marks_unverified(self):
        index = self.video()
        log = self.root / "decode.log"
        with contextlib.closing(iter_tracking_frames(index, index["frames"], log)) as decoder:
            next(decoder)
        audit = json.loads(log.with_suffix(".log.verification.json").read_text())
        self.assertEqual(audit["status"], "aborted")
        self.assertEqual(audit["yielded_frame_count"], 1)
        self.assertFalse(audit["all_pts_match_index"])
        self.assertFalse(audit["decoder_running_after_cleanup"])

    def test_false_index_pts_fails_final_validation(self):
        index = self.video()
        index["frames"][0]["pts_ticks"] += 1
        index["frames"][0]["timestamp_seconds"] = float(index["frames"][0]["pts_ticks"] * Fraction(index["time_base"]))
        log = self.root / "decode.log"
        with self.assertRaisesRegex(ValueError, "PTS mismatch"):
            list(iter_tracking_frames(index, index["frames"], log))
        self.assertEqual(json.loads(log.with_suffix(".log.verification.json").read_text())["status"], "failed")

    def test_real_ffmpeg_handles_6500_contiguous_and_irregular_selected_frames(self):
        index = self.video(frame_count=9750, size=(16, 16), rate=100)
        plans = {
            "contiguous": index["frames"][:6500],
            "irregular": [index["frames"][(i // 2) * 3 + i % 2] for i in range(6500)],
        }
        for name, samples in plans.items():
            with self.subTest(plan=name):
                log = self.root / f"{name}.log"
                count = 0
                with contextlib.closing(iter_tracking_frames(index, samples, log)) as decoder:
                    for sample, image in decoder:
                        self.assertEqual(sample["frame_id"], samples[count]["frame_id"])
                        self.assertEqual(image.shape, (16, 16, 3))
                        count += 1
                self.assertEqual(count, 6500)
                audit = json.loads(log.with_suffix(".log.verification.json").read_text())
                self.assertEqual(audit["status"], "verified")
                self.assertEqual(len(audit["verified_frames"]), 6500)
                self.assertTrue(audit["all_pts_match_index"])
                if name == "contiguous":
                    self.assertEqual(audit["selection_expression_terms"], 1)
                else:
                    self.assertGreater(audit["selection_expression_terms"], 3000)


if __name__ == "__main__":
    unittest.main()
