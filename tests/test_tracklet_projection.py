import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from thermal_mosaic.io import sha256
from thermal_mosaic.tracklet_projection import project_tracklets


def write(path, value):
    path.write_text(json.dumps(value))
    return path


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


class TrackletProjectionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        run = Path(temporary.name)
        self.run_dir = run
        self.localization = run / 'localization'
        self.plane = run / 'plane'
        tracklets = run / 'tracklets'
        for path in (self.localization, tracklets, self.plane / 'model' / 'render'):
            path.mkdir(parents=True)
        frames = [{'frame_id': i, 'timestamp_seconds': i / 2, 'pts_ticks': i, 'relative_seconds': (i - 1) / 2,
                   'width': 100, 'height': 100} for i in range(1, 7)]
        index = write(run / 'frame_index.json', {'frame_count': 6, 'width': 100, 'height': 100, 'frames': frames})
        source = write_rows(tracklets / 'observations.jsonl', [
            {'frame_id': i, 'timestamp_seconds': i / 2, 'tracklet_id': 'a', 'bbox_xywh': [55, 45, 10, 10]}
            for i in range(1, 7)
        ] + [{'frame_id': 2, 'timestamp_seconds': 1, 'tracklet_id': 'b', 'bbox_xywh': [10, 15, 20, 25]}])
        write(tracklets / 'manifest.json', {'status': 'complete', 'frame_index_sha256': sha256(index),
              'observations': source.name, 'observations_sha256': sha256(source)})
        poses = []
        for frame, status, translation in zip(frames, ['accepted', 'rejected', 'accepted', 'fixed', 'accepted', 'accepted'],
                                              [[0, 0, 0], None, [0, 0, 0], [0, 0, 0], [20, 0, 0], [0, 0, -20]]):
            pose = None if translation is None else {'translation': translation, 'rotation': [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
            poses.append({**frame, 'model_id': 0, 'status': status, 'world_to_camera': pose})
        poses_path = write_rows(self.localization / 'poses.jsonl', poses)
        write(self.localization / 'summary.json', {'status': 'awaiting_review', 'fixed_reference_unchanged': True,
              'model_id': 0, 'source_frames': len(frames), 'poses_sha256': sha256(poses_path),
              'counts': {'fixed': 1, 'accepted': 4, 'rejected': 1}})
        plane = {'valid': True, 'origin': [0, 0, 10], 'u': [1, 0, 0], 'v': [0, 1, 0], 'normal': [0, 0, 1]}
        canvas = {'bounds_uv': [-5, -5, 5, 5], 'plane_units_per_pixel': .1, 'width': 100, 'height': 100}
        render = {'status': 'rendered', 'preview': 'preview.png', 'canvas': canvas}
        model = self.plane / 'model'
        map_path = model / 'render' / 'preview.png'
        Image.new('L', (100, 100)).save(map_path)
        self.plane_path = write(model / 'plane.json', plane)
        render_path = write(model / 'render.json', render)
        summary = write(self.plane / 'summary.json', {'models': [{'model_id': 0, 'evidence_directory': 'model',
                        'directory': 'model/render', 'plane': plane, 'render': render}]})
        write(self.localization / 'policy.json', {'frame_index_sha256': sha256(index), 'reference_model_id': 0,
              'camera': {'model': 'SIMPLE_RADIAL', 'params': [100, 50, 50, 0], 'width': 100, 'height': 100},
              'reference_inputs_sha256': {str(path): sha256(path) for path in (summary, self.plane_path, render_path, map_path)}})

    def test_projects_bbox_center_in_corner_coordinates_and_keeps_gaps(self):
        result = project_tracklets(self.run_dir, self.localization, self.plane)
        first, second = result['tracks']
        self.assertEqual(first['tracklet_id'], 'a')
        self.assertEqual(first['total_observations'], 6)
        self.assertEqual(second['observations'], [])
        self.assertEqual([row['frame_id'] for row in first['observations']], [1, 3, 4])
        self.assertEqual([row['starts_segment'] for row in first['observations']], [True, True, False])
        for row in first['observations']:
            self.assertAlmostEqual(row['map_xy'][0], 60)
            self.assertAlmostEqual(row['map_xy'][1], 50)
        self.assertEqual(result['rejection_reasons'], {'invalid_plane_intersection': 1, 'outside_mosaic': 1,
                                                        'unlocalized_frame': 2})

    def test_rejects_changed_plane(self):
        self.plane_path.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Input does not match recorded content'):
            project_tracklets(self.run_dir, self.localization, self.plane)
