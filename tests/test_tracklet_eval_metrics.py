import unittest

from thermal_mosaic.tracklet_eval_metrics import evaluate_groups


def label_data(verified, casualty_ids):
    return {'tracklets': {tid: {'assigned_casualty_id': cid} for tid, cid in verified.items()},
            'ground_truth': {cid: {'annotations': 20, 'matched_annotations': 9} for cid in casualty_ids}}


class TrackletEvaluationMetricsTests(unittest.TestCase):
    def test_counts_all_members_and_maximizes_one_to_one_overlap(self):
        verified = {'a1': 'A', 'a2': 'A', 'a3': 'A', 'a4': 'A', 'a5': 'A', 'a6': 'A', 'a7': 'A',
                    'b1': 'B', 'b2': 'B', 'b3': 'B', 'c1': 'C', 'd1': 'D', 'e1': 'E',
                    'unknown1': None, 'unknown2': None}
        groups = [{'group_id': 'G1', 'tracklet_ids': ['a1', 'a2', 'a3', 'a4', 'b1', 'b2', 'b3', 'unknown1']},
                  {'group_id': 'G2', 'tracklet_ids': ['a5', 'a6', 'a7', 'c1']},
                  {'group_id': 'G3', 'tracklet_ids': ['unknown2']}]
        grouping = {'groups': groups, 'discarded_tracklet_ids': ['d1'], 'unmapped_tracklet_ids': ['e1']}
        report = evaluate_groups(grouping, label_data(verified, 'ABCDEF'))
        self.assertEqual(report['assignment'], {'G1': 'B', 'G2': 'A'})
        group_one, group_two, group_three = report['predicted_groups']
        self.assertEqual(group_one['verified_id_counts'], {'A': 4, 'B': 3})
        self.assertEqual(group_one['confirmed_match_fraction'], 3 / 8)
        self.assertEqual(group_one['confirmed_different_fraction'], 4 / 8)
        self.assertEqual(group_one['unscored_fraction'], 1 / 8)
        self.assertTrue(group_one['confirmed_mixed'])
        self.assertEqual(group_two['confirmed_match_count'], 3)
        self.assertIsNone(group_three['confirmed_match_fraction'])
        self.assertEqual(group_three['unscored_count'], 1)

        casualty = {row['casualty_id']: row for row in report['ground_truth']}
        self.assertTrue(casualty['A']['split'])
        self.assertEqual(casualty['A']['other_group_verified_tracklets'], 4)
        self.assertEqual(casualty['A']['predicted_groups'],
                         [{'group_id': 'G1', 'verified_tracklets': 4, 'assigned': False},
                          {'group_id': 'G2', 'verified_tracklets': 3, 'assigned': True}])
        self.assertEqual(casualty['C']['status'], 'no_assignment')
        self.assertEqual(casualty['D']['status'], 'no_retained_group')
        self.assertEqual(casualty['D']['discarded_tracklet_ids'], ['d1'])
        self.assertEqual(casualty['E']['unmapped_tracklet_ids'], ['e1'])
        self.assertEqual(casualty['F']['status'], 'no_verified_prediction')
        self.assertEqual(casualty['F']['matched_annotations'], 9)
        self.assertEqual(report['summary']['retained_tracklet_count'], 13)
        self.assertEqual(report['summary']['missed_casualty_count'], 4)

    def test_retained_verified_but_unassigned_tracklets_are_visible(self):
        grouping = {'groups': [{'group_id': 'G1', 'tracklet_ids': ['a1', 'a2']},
                               {'group_id': 'G2', 'tracklet_ids': ['a3']}]}
        report = evaluate_groups(grouping, label_data({'a1': 'A', 'a2': 'A', 'a3': 'A'}, 'A'))
        self.assertEqual(report['assignment'], {'G1': 'A'})
        split = report['predicted_groups'][1]
        self.assertIsNone(split['confirmed_different_fraction'])
        self.assertEqual(split['verified_unassigned_count'], 1)
        self.assertEqual(split['members'][0]['outcome'], 'verified_unassigned')

    def test_empty_groups_and_missing_or_duplicate_roster_entries(self):
        labels = label_data({}, 'A')
        labels['ground_truth']['B'] = {'annotations': 0, 'matched_annotations': 0}
        report = evaluate_groups({'groups': []}, labels)
        self.assertEqual(report['assignment'], {})
        self.assertEqual(report['summary']['missed_casualty_count'], 1)
        self.assertEqual(report['summary']['out_of_scope_casualty_count'], 1)
        self.assertEqual(report['ground_truth'][0]['status'], 'no_verified_prediction')
        self.assertEqual(report['ground_truth'][1]['status'], 'no_in_scope_annotations')
        unlabeled_group = {'groups': [{'group_id': 'G1', 'tracklet_ids': ['t1']}]}
        report = evaluate_groups(unlabeled_group, label_data({'t1': None}, ()))
        self.assertEqual(report['predicted_groups'][0]['unscored_count'], 1)
        with self.assertRaisesRegex(ValueError, 'partition'):
            evaluate_groups({'groups': []}, label_data({'t1': None}, ()))
        with self.assertRaisesRegex(ValueError, 'partition'):
            evaluate_groups({**unlabeled_group, 'discarded_tracklet_ids': ['t1']}, label_data({'t1': None}, ()))
        with self.assertRaisesRegex(ValueError, 'ground-truth'):
            evaluate_groups(unlabeled_group, label_data({'t1': 'A'}, ()))
