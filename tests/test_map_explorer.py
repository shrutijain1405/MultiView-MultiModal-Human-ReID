from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np

from thermal_mosaic.map_explorer import ExplorerHandler, MapExplorer, byte_range
from thermal_mosaic.map_explanation import write_interview_guide


def explorer_fixture():
    camera = {'camera_id': 1, 'model': 'SIMPLE_RADIAL', 'width': 64, 'height': 48, 'params': [32., 32., 24., 0.]}
    frames = [{'frame_id': fid, 'camera_id': 1, 'relative_seconds': time,
        'cam_from_world': [[1., 0., 0., -offset], [0., -1., 0., 0.], [0., 0., -1., 4.]],
        'projection_center': [offset, 0., 4.]} for fid, time, offset in [(1, 0., 0.), (2, 1.37, 1.)]]
    plane = {'valid': True, 'normal': [0., 0., 1.], 'offset': 0., 'origin': [0., 0., 0.], 'u': [1., 0., 0.], 'v': [0., 1., 0.]}
    canvas = {'width': 64, 'height': 48, 'bounds_uv': [-4., -3., 4., 3.], 'plane_units_per_pixel': .125}
    explorer = MapExplorer.__new__(MapExplorer)
    explorer.models = {0: {'model': {'frames': frames, 'cameras': [camera]},
        'frames': {f['frame_id']: f for f in frames}, 'cameras': {1: camera}, 'plane': plane, 'canvas': canvas,
        'source_ids': np.full((48, 64), 2, dtype=np.int64), 'predictions': [],
        'per_frame': {1: [], 2: [{'id': 'known-track', 'box_xyxy': [20, 15, 30, 25]}]}}}
    explorer.masks = {1: np.full((48, 64), 255, np.uint8), 2: np.zeros((48, 64), np.uint8),
                      999: np.ones((10, 10), np.uint8)}
    explorer.records = {f['frame_id']: f for f in frames}
    explorer.meta = {'scope': 'Registered geometry only'}
    return explorer


class MapExplorerTests(unittest.TestCase):
    def test_map_to_frame_keeps_masked_hits_and_exact_timestamps(self):
        explorer = explorer_fixture()
        result = explorer.query(0, 32., 24.)
        self.assertEqual(result['source_frame_id'], 2)
        self.assertEqual([r['frame_id'] for r in result['frames']], [2, 1])
        self.assertTrue(result['frames'][0]['is_source'])
        self.assertFalse(result['frames'][0]['mapping_mask_valid'])
        self.assertEqual(result['frames'][0]['relative_seconds'], 1.37)
        self.assertEqual(result['total'], 2)

    def test_native_marker_and_reverse_share_raster_corner_coordinates(self):
        explorer = explorer_fixture()
        frame = explorer.frame(0, 2, 32., 24.)
        self.assertEqual(frame['query_pixel'], [24., 24.])
        result = explorer.unproject(0, 2, *frame['query_pixel'])
        self.assertTrue(result['valid'])
        np.testing.assert_allclose(result['map_xy'], [32., 24.], atol=1e-10)
        self.assertEqual(frame['predictions'][0]['box_xyxy'], [20, 15, 30, 25])

    def test_hole_and_outside_clicks_do_not_invent_source_frames(self):
        explorer = explorer_fixture()
        explorer.models[0]['source_ids'][:] = 0
        self.assertIsNone(explorer.query(0, 32., 24.)['source_frame_id'])
        result = explorer.query(0, -.01, 24.)
        self.assertEqual(result['frames'], [])
        self.assertFalse(result['inside_canvas'])
        self.assertIsNone(result['source_frame_id'])

    def test_unknown_pose_and_invalid_coordinates_are_not_interpolated(self):
        explorer = explorer_fixture()
        with self.assertRaises(ValueError):
            explorer.frame(0, 999)
        with self.assertRaises(ValueError):
            explorer.query(0, float('nan'), 24.)
        self.assertFalse(explorer.unproject(0, 2, 64., 10.)['valid'])

    def test_range_parser_handles_browser_requests_and_rejects_unsupported_ranges(self):
        self.assertEqual(byte_range(None, 10), (0, 9, False))
        self.assertEqual(byte_range('bytes=2-5', 10), (2, 5, True))
        self.assertEqual(byte_range('bytes=5-', 10), (5, 9, True))
        self.assertEqual(byte_range('bytes=-3', 10), (7, 9, True))
        self.assertEqual(byte_range('bytes=0-99', 10), (0, 9, True))
        for bad in ('bytes=10-', 'bytes=6-2', 'bytes=-0', 'bytes=0-1,4-5', 'bytes=-', 'other=2-4'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                byte_range(bad, 10)

    def test_video_range_response_has_exact_headers_and_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'video.mp4'
            path.write_bytes(b'0123456789')
            for method in ('GET', 'HEAD'):
                handler = ExplorerHandler.__new__(ExplorerHandler)
                handler.headers = {'Range': 'bytes=2-5'}
                handler.command = method
                handler.wfile = BytesIO()
                headers, statuses = {}, []
                handler.send_header = lambda key, value: headers.update({key: value})
                handler.send_response = statuses.append
                handler.end_headers = lambda: None
                handler.file_response(path)
                self.assertEqual(statuses, [206])
                self.assertEqual(headers['Content-Range'], 'bytes 2-5/10')
                self.assertEqual(headers['Content-Length'], '4')
                self.assertEqual(handler.wfile.getvalue(), b'2345' if method == 'GET' else b'')

    def test_interview_guide_uses_current_run_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            target = write_interview_guide(Path(folder) / 'guide.html', {
                'counts': {'video_frames': 123, 'registered_keyframes': 9, 'projected_prediction_observations': 45},
                'projection_diagnostics': [{'model_id': 7, 'eligible_points': 50, 'support_points': 40,
                    'support_fraction': .8, 'weighted_support_fraction': .7, 'pair_median_disagreements_px': [1., 3.]}]})
            html = target.read_text()
            self.assertIn('123 indexed video frames', html)
            self.assertIn('Model 7: plane support 40 / 50', html)
            self.assertNotIn('13,920', html)
            self.assertIn('−Rᵀ t', html)


if __name__ == '__main__':
    unittest.main()
