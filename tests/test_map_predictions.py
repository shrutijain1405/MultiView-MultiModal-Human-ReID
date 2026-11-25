import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from thermal_mosaic.map_predictions import normalize_predictions


def frame_index():
    return {'time_base': '1/1000', 'width': 80, 'height': 60,
            'frames': [{'frame_id': fid, 'pts_ticks': pts, 'timestamp_seconds': pts / 1000.,
                        'width': 80, 'height': 60} for fid, pts in ((1, 10000), (2, 10040), (3, 10120))]}


def row(fid=1, pts=10., identity='track-A', **extra):
    return {'source_video_frame': fid, 'source_video_pts_seconds': pts,
            'bbox_xywh_pixels': [2, 3, 5, 7], 'trajectory_id': identity, **extra}


class MapPredictionTests(unittest.TestCase):
    def normalize(self, rows, index=None, **kwargs):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'predictions.jsonl'
            path.write_text(''.join(json.dumps(value) + '\n' for value in rows))
            original = path.read_bytes()
            index = frame_index() if index is None else index
            unchanged = copy.deepcopy(index)
            result = normalize_predictions(path, index, **kwargs)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(index, unchanged)
            self.assertEqual(result['source']['sha256'], hashlib.sha256(original).hexdigest())
            return result

    def test_native_coordinates_tracks_and_original_references_are_preserved(self):
        result = self.normalize([row(tracklet_id='part-2', parent_tracklet_id='parent-1',
            original_source_video_frame=91, original_source_video_pts_seconds=800.)])
        self.assertEqual(result['coordinate_convention'], 'raster_corner_xywh')
        box = result['frames'][0]['boxes'][0]
        self.assertEqual(box, {'id': 'track-A', 'label': 'Track track-A', 'score': None,
            'xywh': [2., 3., 5., 7.], 'tracklet_id': 'part-2', 'parent_tracklet_id': 'parent-1',
            'original_source': {'frame_id': 91, 'timestamp_seconds': 800.}})
        self.assertEqual(result['audit']['offset_applied_seconds'], 0.)
        self.assertEqual(result['audit']['label_sources'], {'track_id_fallback': 1})
        self.assertEqual(result['frames'][1]['boxes'], [])
        self.assertEqual(result['frames'][2]['boxes'], [])

    def test_actual_irregular_nonzero_pts_are_used_without_fps_or_offset_inference(self):
        result = self.normalize([row(3, 10.12), row(2, 10.04)])
        self.assertEqual([f['timestamp_seconds'] for f in result['frames']], [10., 10.04, 10.12])
        self.assertEqual(result['audit']['retained_rows'], 2)
        for wrong in (10.08, 134.12):
            with self.subTest(timestamp=wrong), self.assertRaisesRegex(ValueError, 'actual indexed PTS'):
                self.normalize([row(3, wrong)])

    def test_half_tick_boundary_is_accepted_and_larger_error_is_rejected(self):
        result = self.normalize([row(2, 10.0405)])
        self.assertEqual(result['audit']['maximum_retained_timestamp_error_seconds'], .0005)
        with self.assertRaisesRegex(ValueError, 'Timestamp'):
            self.normalize([row(2, 10.04050001)])

    def test_outside_trim_rows_are_explicitly_excluded(self):
        result = self.normalize([row(0, 9.96), row(1, 10.), row(4, 10.16)])
        audit = result['audit']
        self.assertEqual((audit['input_rows'], audit['retained_boxes'], audit['excluded_rows']), (3, 1, 2))
        self.assertEqual(audit['excluded_before_index_rows'], 1)
        self.assertEqual(audit['excluded_after_index_rows'], 1)

    def test_true_labels_and_scores_are_not_fabricated(self):
        result = self.normalize([row(label='vehicle', score=.87), row(2, 10.04, 'B', class_name='person', confidence=.4)])
        a, b = [f['boxes'][0] for f in result['frames'][:2]]
        self.assertEqual((a['label'], a['score']), ('vehicle', .87))
        self.assertEqual((b['label'], b['score']), ('person', .4))
        self.assertEqual(result['audit']['label_sources'], {'label': 1, 'class_name': 1})

    def test_explicit_field_mapping_works_and_integer_ids_normalize_to_strings(self):
        result = self.normalize([{'fid': 2, 'pts': 10.04, 'rect': [1, 2, 3, 4], 'object_id': 42}],
            frame_field='fid', timestamp_field='pts', box_field='rect', id_field='object_id')
        box = result['frames'][1]['boxes'][0]
        self.assertEqual((box['id'], box['label'], box['tracklet_id']), ('42', 'Track 42', None))

    def test_duplicates_and_outside_raster_boxes_are_retained_and_counted(self):
        first = row();second = row(bbox_xywh_pixels=[-3, 2, 90, 5])
        result = self.normalize([first, second])
        self.assertEqual(len(result['frames'][0]['boxes']), 2)
        self.assertEqual(result['audit']['duplicate_identity_frame_rows'], 1)
        self.assertEqual(result['audit']['boxes_extending_outside_raster'], 1)
        self.assertEqual(result['frames'][0]['boxes'][1]['xywh'], [-3., 2., 90., 5.])

    def test_nonfinite_bad_boxes_and_identifiers_fail_even_outside_trim(self):
        examples = [row(source_video_frame=True), row(source_video_pts_seconds=float('nan')),
            row(bbox_xywh_pixels=[0, 0, -1, 2]), row(bbox_xywh_pixels=[0, 0, 1, float('inf')]),
            row(trajectory_id=None), row(score=float('nan')), row(4, 10.16, bbox_xywh_pixels=[1, 2, 0, 4]),
            row(original_source_video_pts_seconds=float('nan'))]
        for example in examples:
            with self.subTest(example=example), self.assertRaisesRegex(ValueError, 'line 1'):
                self.normalize([example])

    def test_missing_internal_frame_is_not_silently_treated_as_trim(self):
        index = frame_index();index['frames'].pop(1)
        with self.assertRaisesRegex(ValueError, 'missing frame inside'):
            self.normalize([row(2, 10.04)], index)

    def test_invalid_index_order_tick_and_stale_pts_are_rejected(self):
        cases = []
        index = frame_index();index['time_base'] = '0/1';cases.append(index)
        index = frame_index();index['frames'][1]['pts_ticks'] = 10000;cases.append(index)
        index = frame_index();index['frames'][1]['frame_id'] = 1;cases.append(index)
        index = frame_index();index['frames'][1]['timestamp_seconds'] = 20.;cases.append(index)
        for index in cases:
            with self.subTest(index=index), self.assertRaises(ValueError):self.normalize([row()], index)

    def test_index_path_source_hash_and_blank_lines(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder);index = root / 'index.json';source = root / 'p.jsonl'
            index.write_text(json.dumps(frame_index()))
            source.write_text('\n' + json.dumps(row()) + '\n\n')
            result = normalize_predictions(source, index)
            self.assertEqual(result['audit']['input_rows'], 1)
            self.assertEqual(result['audit']['index_source']['sha256'], hashlib.sha256(index.read_bytes()).hexdigest())
            source.write_text('\n' + json.dumps(row()) + '\nnot JSON\n')
            with self.assertRaisesRegex(ValueError, 'line 3'):normalize_predictions(source, index)

    def test_empty_predictions_keep_all_frames_without_invented_objects(self):
        result = self.normalize([])
        self.assertEqual(len(result['frames']), 3)
        self.assertTrue(all(f['boxes'] == [] for f in result['frames']))
        self.assertEqual(result['audit']['retained_id_count'], 0)
        json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
