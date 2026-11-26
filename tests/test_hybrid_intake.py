from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from reid_pipeline.hybrid.config import DEFAULTS
from reid_pipeline.hybrid.detection_cache import DetectionCache
from reid_pipeline.hybrid.qwen_detector import parse_detections
from reid_pipeline.hybrid.runner import populate_cache, run_tracking
from reid_pipeline.masks import encode
from thermal_mosaic.io import sha256
from thermal_mosaic.workflow import main


class FakeQwenDetector:
    def __init__(self, config):
        self.config = config
        self.images = []
        self.closed = False

    def detect(self, image):
        self.images.append(image.tobytes())
        raw = '[{"bbox_2d": [125, 125, 375, 625], "label": "person"}]'
        detections, duplicates = parse_detections(raw, *image.size, self.config['coordinate_mode'])
        return {'status': 'success', 'detections': detections, 'raw_response': raw,
                'duplicate_indices': duplicates}

    def close(self):
        self.closed = True


class FakeSamSession:
    def __init__(self, images, first):
        self.images = [image.tobytes() for image in images]
        self.size = images[0].size
        self.frames = []
        self.prompts = []
        self.masks = {}
        self.first = first
        self.closed = False

    def observe(self, frame):
        self.frames.append(frame)
        return dict(self.masks)

    def prompt_many(self, frame, prompts):
        self.prompts.append(frame)
        width, height = self.size
        for track, box in prompts.items():
            x0, y0, x1, y1 = map(int, box)
            pixels = np.zeros((height, width), dtype=bool)
            pixels[y0:y1, x0:x1] = True
            self.masks[track] = encode(pixels)
        return dict(self.masks)

    def retire(self, track):
        self.masks.pop(track)

    def close(self):
        self.closed = True


class FakeSamTracker:
    def __init__(self, config):
        self.sessions = []
        self.closed = False

    def session(self, images, first):
        session = FakeSamSession(images, first)
        self.sessions.append(session)
        return session

    def close(self):
        self.closed = True


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),
                     'FFmpeg and ffprobe required')
class HybridIntakeTests(unittest.TestCase):
    def test_default_backend_integrates_qwen_and_sam_on_the_input_timeline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / 'clip with offset.mkv'
            subprocess.run([
                'ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-f', 'lavfi',
                '-i', 'testsrc2=size=48x32:rate=4', '-frames:v', '8',
                '-vf', 'setpts=PTS+7/TB', '-c:v', 'ffv1', '-pix_fmt', 'yuv420p',
                '-threads', '1', str(video),
            ], check=True, capture_output=True)
            before = sha256(video)
            qwen_model, sam_model = root / 'qwen', root / 'sam'
            for model in (qwen_model, sam_model):
                model.mkdir()
                (model / 'config.json').write_text('{}')
                (model / 'model.safetensors').write_bytes(b'mock weights')
            run = root / 'run'
            detectors, trackers = [], []

            def make_detector(config):
                detector = FakeQwenDetector(config)
                detectors.append(detector)
                return detector

            def make_tracker(config):
                tracker = FakeSamTracker(config)
                trackers.append(tracker)
                return tracker

            with (
                patch('thermal_mosaic.hybrid_tracking._check_runtime', return_value={}),
                patch('reid_pipeline.hybrid.qwen_detector.QwenDetector',
                      side_effect=make_detector),
                patch('reid_pipeline.hybrid.shared_sam_tracker.SharedSamTracker',
                      side_effect=make_tracker),
                redirect_stdout(io.StringIO()),
            ):
                main(['prepare', '--video', str(video), '--output', str(run),
                      '--qwen-model', str(qwen_model), '--sam-model', str(sam_model)])
            self.assertEqual(len(detectors), 1)
            self.assertEqual(len(trackers), 1)
            self.assertEqual(len(trackers[0].sessions), 1)
            session = trackers[0].sessions[0]
            self.assertEqual(session.first, 1)
            self.assertEqual(session.frames, list(range(1, 9)))
            self.assertEqual(session.prompts, [1, 5])
            self.assertEqual(detectors[0].images, [session.images[0], session.images[4]])
            self.assertTrue(detectors[0].closed and session.closed and trackers[0].closed)
            self.assertEqual(sha256(video), before)

            index_path = run / 'frame_index.json'
            index = json.loads(index_path.read_text())
            bundle = run / 'tracklets'
            manifest = json.loads((bundle / 'manifest.json').read_text())
            observations = bundle / 'observations.jsonl'
            rows = [json.loads(line) for line in observations.read_text().splitlines()]
            self.assertEqual(index['first_timestamp_seconds'], 7.0)
            self.assertEqual(manifest['status'], 'complete')
            self.assertEqual(manifest['mode'], 'generated')
            self.assertEqual(manifest['frame_index_sha256'], sha256(index_path))
            self.assertEqual(manifest['observations_sha256'], sha256(observations))
            self.assertEqual(manifest['audit']['retained_tracklet_count'], 1)
            self.assertEqual(manifest['tracker']['backend'], 'qwen3_vl_sam3_shared')
            self.assertEqual(manifest['tracker']['qwen_queries'], 2)
            self.assertEqual([row['frame_id'] for row in rows], list(range(1, 9)))
            self.assertEqual([row['timestamp_seconds'] for row in rows], [7.0 + i / 4 for i in range(8)])
            self.assertEqual({tuple(row['bbox_xywh']) for row in rows}, {(6, 4, 12, 16)})
            self.assertEqual(len({row['tracklet_id'] for row in rows}), 1)
            self.assertEqual(len({row['trajectory_id'] for row in rows}), 1)
            self.assertTrue((bundle / manifest['review']).is_file())

            archived = bundle / 'hybrid' / 'sam'
            raw_observations = archived / 'predictions.jsonl'
            raw_rows = [json.loads(line) for line in raw_observations.read_text().splitlines()]
            hybrid_index = json.loads((archived / 'video_index.json').read_text())
            self.assertEqual(hybrid_index['sha256'], before)
            self.assertEqual(hybrid_index['pts'], [row['timestamp_seconds'] for row in rows])
            qwen_decode = json.loads((archived.parent / 'qwen_decode.log.verification.json').read_text())
            sam_decode = json.loads((archived.parent / 'sam_decode.log.verification.json').read_text())
            self.assertTrue(qwen_decode['all_pts_match_index'] and sam_decode['all_pts_match_index'])
            self.assertEqual(qwen_decode['sample_count'], 2)
            self.assertEqual(sam_decode['sample_count'], 8)
            self.assertEqual(manifest['source']['sha256'], sha256(raw_observations))
            self.assertEqual(len(raw_rows), len(rows))
            for raw, normalized in zip(raw_rows, rows):
                self.assertEqual(raw['tracklet_id'], normalized['tracklet_id'])
                self.assertEqual(raw['trajectory_id'], normalized['trajectory_id'])
                self.assertEqual(raw['source_video_frame'], normalized['frame_id'])
                self.assertEqual(raw['source_video_pts_seconds'], normalized['timestamp_seconds'])
                self.assertEqual(raw['bbox_xywh_pixels'], normalized['bbox_xywh'])
                mask_path, frame = raw['mask_ref'].rsplit('#', 1)
                self.assertEqual(int(frame), normalized['frame_id'])
                self.assertTrue((archived / mask_path).is_file())

    def test_resume_preserves_completed_disjoint_chunks_and_rejects_config_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {**DEFAULTS, 'chunk_duration_s': 2.0, 'minimum_chunk_s': 1.0,
                      'qwen_model': 'mock', 'qwen_revision': 'mock', 'prompt': 'person'}
            index = {'sha256': 'mock-source', 'pts': [0.0, 1.0, 2.0, 3.0],
                     'duration': 4.0, 'frame_count': 4, 'width': 48, 'height': 32}
            frames = [Image.new('RGB', (48, 32)) for _ in index['pts']]

            def images(_, first, stop):
                return frames[first - 1:stop - 1]

            cache = DetectionCache(root / 'cache', index, config)
            populate_cache(index, config, cache, 0.0, 4.0, FakeQwenDetector(config), image_loader=images)
            interrupted = FakeSamTracker(config)
            open_session = interrupted.session

            def interrupt_second_chunk(chunk_frames, first):
                if first == 3:
                    raise RuntimeError('Test interruption')
                return open_session(chunk_frames, first)

            output = root / 'resumed'
            with patch.object(interrupted, 'session', side_effect=interrupt_second_chunk):
                with self.assertRaisesRegex(RuntimeError, 'Test interruption'):
                    run_tracking(index, config, cache, interrupted, output, 0.0, 4.0, image_loader=images)

            self.assertTrue(interrupted.closed)
            checkpoint = json.loads((output / 'checkpoint.json').read_text())
            self.assertEqual(len(checkpoint['committed']), 1)
            with self.assertRaisesRegex(ValueError, 'Resume configuration'):
                wrong_config = {**config, 'chunk_duration_s': 4.0}
                run_tracking(index, wrong_config, cache, FakeSamTracker(wrong_config), output,
                             0.0, 4.0, resume=True, image_loader=images)

            resumed = FakeSamTracker(config)
            summary = run_tracking(index, config, cache, resumed, output, 0.0, 4.0,
                                   resume=True, image_loader=images)
            self.assertEqual([session.first for session in resumed.sessions], [3])
            self.assertEqual(summary, {'frames': 4, 'observations': 4, 'tracklets': 2, 'trajectories': 2})
            fresh = root / 'fresh'
            run_tracking(index, config, cache, FakeSamTracker(config), fresh, 0.0, 4.0, image_loader=images)
            self.assertEqual((output / 'predictions.jsonl').read_bytes(),
                             (fresh / 'predictions.jsonl').read_bytes())


if __name__ == '__main__':
    unittest.main()
