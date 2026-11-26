import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from thermal_mosaic.io import sha256
from thermal_mosaic.native_keyframes import prepare_native_keyframes
from thermal_mosaic.sfm_baseline import inspect_sfm_inputs

import test_tracking_pipeline as fixtures


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required')
class NativeKeyframeTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(prefix='native_keyframes_test_')
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def invoke(self, args, expect=0):
        return fixtures.TrackingPipelineTests.invoke(self, args, expect)

    def test_approved_exact_keyframe_cache_is_used_by_colmap(self):
        run = fixtures.TrackingPipelineTests.setup_video(self, n=12)
        _, _, _, keyframes, _ = fixtures.TrackingPipelineTests.approve_and_track(self, run)
        cache = run / 'alignment' / 'colmap_native'
        with self.assertRaisesRegex(ValueError, 'explicit tracking approval'):
            prepare_native_keyframes(run, cache)
        self.assertFalse(cache.exists())
        self.invoke(['approve', '--run', str(run), '--stage', 'tracking'])
        workflow = (run / 'workflow.json').read_bytes()
        self.assertEqual(prepare_native_keyframes(run, cache), cache)
        self.assertEqual((run / 'workflow.json').read_bytes(), workflow)
        proof = json.loads((cache / 'prepared.json').read_text())
        decode = json.loads((cache / 'decode.log.verification.json').read_text())
        ids = [keyframe['frame_id'] for keyframe in keyframes]
        self.assertEqual(proof['count'], len(ids))
        self.assertEqual(decode['yielded_frame_count'], len(ids))
        self.assertTrue(decode['all_pts_match_index'])
        self.assertEqual(proof['decode_proof_sha256'], sha256(cache / 'decode.log.verification.json'))
        self.assertEqual(set(proof['sha256']), {f'native/frame_{fid:06d}.png' for fid in ids})
        inputs = inspect_sfm_inputs(run, cache)
        self.assertEqual([node['frame_id'] for node in inputs['nodes']], ids)
        with self.assertRaisesRegex(ValueError, 'new native keyframe cache'):
            prepare_native_keyframes(run, cache)
        path = cache / next(iter(proof['sha256']))
        with path.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            inspect_sfm_inputs(run, cache)
