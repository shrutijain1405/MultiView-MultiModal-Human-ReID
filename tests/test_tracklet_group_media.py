from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from thermal_mosaic.io import identity, sha256
from thermal_mosaic.tracklet_group_media import build_group_evidence, CLIP_FPS
from thermal_mosaic.video import probe_video


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg and FFprobe required')
class GroupMediaTest(unittest.TestCase):
    def test_native_crops_and_clips_preserve_indexed_frame_evidence(self):
        encoders = subprocess.check_output(['ffmpeg', '-hide_banner', '-encoders'], text=True)
        if 'libx264' not in encoders:
            self.skipTest('libx264 required')
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            video = output / 'thermal sample.mkv'
            subprocess.run([
                'ffmpeg', '-nostdin', '-loglevel', 'error', '-f', 'lavfi', '-i', 'color=c=gray:size=80x60:rate=25',
                '-frames:v', '18', '-vf', r'setpts=PTS+7/TB+if(gte(N\,8)\,2\,0)', '-fps_mode', 'passthrough',
                '-c:v', 'ffv1', '-threads', '1', str(video),
            ], check=True)
            index = probe_video(video)
            index['source_identity'] = identity(video)
            before = sha256(video)
            frames = index['frames']
            self.assertEqual(frames[0]['timestamp_seconds'], 7.0)
            self.assertGreater(frames[8]['pts_ticks'] - frames[7]['pts_ticks'], frames[7]['pts_ticks'] - frames[6]['pts_ticks'])

            def observed(frame_id, box):
                return {'frame_id': frame_id, 'timestamp_seconds': frames[frame_id - 1]['timestamp_seconds'],
                        'bbox_xywh': box}

            first_id = 'manual/track:α'
            tracks = {first_id: [observed(1, [9.2, 7.7, 14.4, 16.4]), observed(8, [11, 19, 17, 21]),
                                 observed(15, [10, 10, 11, 12]), observed(18, [22, 27, 78, 31])],
                      'single-frame': [observed(17, [0, 0, 20, 30])]}
            groups = [{'group_id': 'G001', 'tracklet_ids': list(tracks)}]
            evidence = build_group_evidence(index, tracks, groups, output, threads=2)
            self.assertEqual(sha256(video), before)
            decode = json.loads((output / 'media/decode.log.verification.json').read_text())
            self.assertTrue(decode['all_pts_match_index'])
            self.assertEqual(evidence['preview_fps'], CLIP_FPS)
            self.assertEqual(set(evidence['tracks']), set(tracks))
            samples = evidence['tracks'][first_id]['samples']
            self.assertEqual(len(samples), 3)
            self.assertEqual((samples[0]['frame_id'], samples[-1]['frame_id']), (1, 18))
            self.assertEqual({row['tracklet_id'] for row in evidence['groups']['G001']}, set(tracks))
            self.assertTrue(all(row['timestamp_seconds'] == frames[row['frame_id'] - 1]['timestamp_seconds']
                                and row['relative_seconds'] == frames[row['frame_id'] - 1]['relative_seconds']
                                for row in evidence['groups']['G001']))
            with Image.open(output / samples[0]['crop']) as crop, Image.open(output / samples[0]['context']) as context:
                self.assertEqual(crop.size, (15, 18))
                self.assertEqual(context.size, (80, 60))

            for track_id, target in evidence['tracks'].items():
                clip = output / target['clip']
                report = subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-show_streams', '-of', 'json', str(clip)])
                stream, = json.loads(report)['streams']
                self.assertEqual(stream['codec_name'], 'h264')
                self.assertEqual(Fraction(stream['avg_frame_rate']), CLIP_FPS)
                start = frames[target['first_frame_id'] - 1]['timestamp_seconds']
                last = frames[target['last_frame_id'] - 1]
                end = (frames[target['last_frame_id']]['timestamp_seconds'] if target['last_frame_id'] < len(frames)
                       else last['timestamp_seconds'] + last['duration_seconds'])
                expected_count = math.ceil((end - start) * CLIP_FPS)
                self.assertEqual(int(stream['nb_read_frames']), expected_count)
                self.assertAlmostEqual(float(stream['duration']), expected_count / CLIP_FPS, places=5)
                if track_id == first_id:
                    pixels = subprocess.check_output(['ffmpeg', '-nostdin', '-loglevel', 'error', '-i', str(clip),
                                                      '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-threads', '1', 'pipe:1'])
                    images = np.frombuffer(pixels, dtype=np.uint8).reshape(expected_count, 60, 80, 3).astype(int)
                    self.assertGreater((images[0, :, :, 0] - images[0, :, :, 2]).max(), 30)
                    self.assertLess((images[1, :, :, 0] - images[1, :, :, 2]).max(), 15)
            self.assertFalse(list(output.glob('.clip-spool-*')))
