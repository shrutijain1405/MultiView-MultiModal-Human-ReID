import unittest

from thermal_mosaic.tracklet_eval_labels import label_tracklets


def frame_index(count):
    return {'width': 80, 'height': 60, 'frames': [
        {'frame_id': fid, 'timestamp_seconds': fid / 10} for fid in range(1, count + 1)
    ]}


def gt(fid, identity, box):
    return {'enabled': True, 'casualty_id': identity, 'source_video_frame': fid,
            'source_video_pts_seconds': fid / 10, 'annotation_time_seconds': fid / 10,
            'image_width': 80, 'image_height': 60, 'bbox_xywh_pixels': box}


def observation(fid, tracklet_id, box):
    return {'frame_id': fid, 'timestamp_seconds': fid / 10, 'tracklet_id': tracklet_id, 'bbox_xywh': box}


class TrackletLabelTests(unittest.TestCase):
    def test_full_containment_matches_canonical_annotation_at_low_iou(self):
        annotations = []
        observations = []
        for fid in range(1, 6):
            wrong = gt(fid, 'A', [45, 45, 10, 10])
            wrong.update(original_source_video_pts_seconds=100, original_annotation_time_seconds=102)
            correct = gt(fid, 'A', [3, 3, 20, 20])
            correct.update(original_source_video_pts_seconds=100, original_annotation_time_seconds=101,
                           annotation_time_seconds=fid / 10 + 0.1)
            annotations.extend((wrong, correct))
            observations.append(observation(fid, 'tight', [4, 4, 2, 2]))
        annotations.append(gt(6, 'outside', [3, 3, 20, 20]))
        report = label_tracklets(frame_index(5), iter(observations),
                                 {'metadata': {'casualty_ids': ['A', 'roster-only']}, 'annotations': annotations})
        self.assertEqual(report['tracklets']['tight']['assigned_casualty_id'], 'A')
        self.assertEqual(report['tracklets']['tight']['matches_by_casualty'], {'A': 5})
        self.assertEqual(report['ground_truth'], {'A': {'annotations': 5, 'matched_annotations': 5},
                                                 'outside': {'annotations': 0, 'matched_annotations': 0},
                                                 'roster-only': {'annotations': 0, 'matched_annotations': 0}})
        self.assertEqual(report['counts']['gt_enabled_rows_outside_clip'], 1)
        self.assertEqual(report['counts']['matching_routes'], {'iou_at_least_0_50': 0, 'full_containment_only': 5})

    def test_matches_are_exclusive_and_identity_uses_eighty_percent_vote(self):
        frames = range(1, 6)
        box = [3, 3, 20, 20]
        annotations = [gt(fid, 'A' if fid < 5 else 'B', box) for fid in frames]
        observations = [observation(fid, tid, bounds) for fid in frames
                        for tid, bounds in (('full', box), ('tight', [4, 4, 2, 2]))]
        report = label_tracklets(frame_index(5), observations, {'annotations': annotations})
        self.assertEqual(report['tracklets']['full']['assigned_casualty_id'], 'A')
        self.assertEqual(report['tracklets']['full']['matches_by_casualty'], {'A': 4, 'B': 1})
        self.assertEqual(report['tracklets']['tight']['status'], 'no_matches')
        annotations[3]['casualty_id'] = 'B'
        report = label_tracklets(frame_index(5), observations, {'annotations': annotations})
        self.assertEqual(report['tracklets']['full']['status'], 'mixed_identity_votes')

    def test_rejects_timestamp_mismatch_and_duplicate_observations(self):
        box = [3, 3, 20, 20]
        annotations = {'annotations': [gt(1, 'A', box)]}
        row = observation(1, 'one', box)
        with self.assertRaisesRegex(ValueError, 'multiple observations'):
            label_tracklets(frame_index(1), [row, row], annotations)
        with self.assertRaisesRegex(ValueError, 'Tracklet timestamp differs'):
            label_tracklets(frame_index(1), [{**row, 'timestamp_seconds': 0.3}], annotations)
        annotations['annotations'][0]['source_video_pts_seconds'] = 0.3
        with self.assertRaisesRegex(ValueError, 'GT timestamp differs'):
            label_tracklets(frame_index(1), [row], annotations)
