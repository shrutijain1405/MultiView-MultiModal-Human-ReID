import base64
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from thermal_mosaic import alignment_diagnostics, cli
from thermal_mosaic.diagnose_alignment import build_connectivity_diagnostics


def identity():
    return [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]


def fixtures():
    chronological = [(91, .02, 7), (3, .4, 29), (800, 1.6, 7), (27, 3.1, 29), (111, 19., 103)]
    nodes = [{'frame_id': fid, 'relative_seconds': timestamp, 'width': 100, 'height': 80}
             for fid, timestamp, _ in chronological]
    nodes = [nodes[i] for i in (2, 4, 1, 0, 3)]
    points = [[12., 13.], [42., 13.], [42., 43.], [12., 43.], [65., 57.]]
    edges = [{'edge_id': name, 'a': a, 'b': b, 'kind': 'temporal',
              'homography_a_to_b': identity(), 'points_a': deepcopy(points),
              'points_b': deepcopy(points), 'inliers': len(points)}
             for name, a, b in (('first_edge', 91, 800), ('other_edge', 3, 27))]
    solution = {
        'nodes': [{'frame_id': fid, 'component_id': cid,
                   'initial_frame_to_component': identity(), 'frame_to_component': identity()}
                  for fid, _, cid in chronological],
        'components': [
            {'component_id': 7, 'anchor_frame_id': 91, 'node_ids': [91, 800],
             'edge_ids': ['first_edge'], 'status': 'initialization_only',
             'initialization': {'model': 'similarity'},
             'optimization': {'success': False, 'accepted': False, 'nfev': 13}},
            {'component_id': 29, 'anchor_frame_id': 3, 'node_ids': [3, 27],
             'edge_ids': ['other_edge'], 'status': 'optimized',
             'initialization': {'model': 'homography'},
             'optimization': {'success': True, 'accepted': True, 'nfev': 2}},
            {'component_id': 103, 'anchor_frame_id': 111, 'node_ids': [111],
             'edge_ids': [], 'status': 'isolated', 'initialization': {}, 'optimization': {}},
        ],
        'edges': [{'edge_id': e['edge_id'], 'a': e['a'], 'b': e['b']} for e in edges],
        'rejected_edges': [],
        'settings': {'max_nfev': 13, 'max_points_per_edge': 4},
    }
    attempts = [
        {'a': 800, 'b': 3, 'kind': 'revisit', 'accepted': False, 'reason': 'uncorroborated_geometry',
         'failure_reasons': [], 'inliers': 5, 'cycle_checks': [{'accepted': False, 'reason': 'cycle_disagrees'}]},
        {'a': 91, 'b': 3, 'kind': 'bridge', 'accepted': False, 'reason': 'pair_rejected',
         'failure_reasons': ['limited_inlier_hull_coverage'], 'inliers': 5,
         'settings': {'minimum_hull_fraction': .1}},
        {'a': 27, 'b': 800, 'kind': 'bridge', 'accepted': False, 'reason': 'pair_rejected',
         'failure_reasons': ['too_few_inliers'], 'inliers': 0},
        {'a': 111, 'b': 91, 'kind': 'revisit', 'accepted': False, 'reason': 'pair_rejected',
         'failure_reasons': ['too_few_matches'], 'inliers': 0},
        {'a': 91, 'b': 800, 'kind': 'temporal', 'accepted': True, 'reason': 'reverified_approved_pair'},
        {'a': 3, 'b': 27, 'kind': 'temporal', 'accepted': True, 'reason': 'reverified_approved_pair'},
    ]
    return nodes, edges, solution, attempts


class ConnectivityDiagnosticsTests(unittest.TestCase):
    def test_irregular_time_and_interleaved_noncontiguous_components(self):
        nodes, _, solution, attempts = fixtures()
        before = deepcopy((nodes, solution, attempts))
        connectivity, examples = build_connectivity_diagnostics(nodes, solution, attempts)
        runs = connectivity['timeline_runs']
        self.assertEqual([row['component_id'] for row in runs], [7, 29, 7, 29, 103])
        self.assertEqual([row['start_frame_id'] for row in runs], [91, 3, 800, 27, 111])
        self.assertEqual([row['start_seconds'] for row in runs], [.02, .4, 1.6, 3.1, 19.])
        self.assertTrue(all(row['keyframe_count'] == 1 for row in runs))
        self.assertEqual([(row['a'], row['b']) for row in connectivity['boundaries']],
                         [(91, 3), (3, 800), (800, 27), (27, 111)])
        self.assertIsNone(connectivity['boundaries'][-1]['attempt'])
        self.assertEqual(connectivity['possible_component_pairs'], 3)
        self.assertEqual(connectivity['attempted_component_pairs'], 2)
        self.assertEqual(connectivity['unattempted_component_pairs'], 1)
        self.assertEqual(len(examples), 2)
        self.assertEqual((nodes, solution, attempts), before)

    def test_all_cross_component_attempts_and_nearest_existing_example_retained(self):
        nodes, _, solution, attempts = fixtures()
        connectivity, examples = build_connectivity_diagnostics(nodes, solution, attempts)
        cross = connectivity['cross_component_attempts']
        self.assertEqual([(row['a'], row['b']) for row in cross],
                         [(800, 3), (91, 3), (27, 800), (111, 91)])
        self.assertEqual([row['attempt_index'] for row in cross], [0, 1, 2, 3])
        self.assertEqual(cross[0]['cycle_checks'], attempts[0]['cycle_checks'])
        self.assertEqual(cross[1]['settings'], attempts[1]['settings'])
        summary = connectivity['cross_component_pairs'][0]
        self.assertEqual(summary['attempt_count'], 3)
        self.assertEqual(summary['accepted_count'], 0)
        self.assertEqual(summary['kind_counts'], {'bridge': 2, 'revisit': 1})
        self.assertEqual(summary['selected_example'], {'a': 91, 'b': 3})
        self.assertEqual([(row['a'], row['b']) for row in examples], [(91, 3), (111, 91)])
        self.assertTrue(all((row['a'], row['b']) in {(a['a'], a['b']) for a in attempts} for row in examples))
        self.assertNotIn((29, 103), {(row['component_a'], row['component_b'])
                                    for row in connectivity['cross_component_pairs']})

    def test_nominal_decimal_gap_ties_choose_earlier_ids(self):
        nodes = [{'frame_id': fid, 'relative_seconds': time}
                 for fid, time in ((41, 832.8), (307, 833.0), (503, 833.6), (999, 833.8))]
        solution = {'nodes': [{'frame_id': n['frame_id'], 'component_id': 5 if i % 2 == 0 else 73}
                              for i, n in enumerate(nodes)]}
        attempts = [{'a': 503, 'b': 999, 'kind': 'bridge', 'accepted': False},
                    {'a': 41, 'b': 307, 'kind': 'bridge', 'accepted': False}]
        _, selected = build_connectivity_diagnostics(nodes, solution, attempts)
        self.assertEqual([(r['a'], r['b']) for r in selected], [(41, 307)])

    def test_singleton_has_no_invented_boundaries_or_attempts(self):
        nodes = [{'frame_id': 707, 'timestamp_seconds': 48.125}]
        solution = {'nodes': [{'frame_id': 707, 'component_id': 81}]}
        connectivity, selected = build_connectivity_diagnostics(nodes, solution, [])
        self.assertEqual(selected, [])
        self.assertEqual(connectivity['boundaries'], [])
        self.assertEqual(connectivity['cross_component_attempts'], [])
        self.assertEqual(connectivity['cross_component_pairs'], [])
        self.assertEqual(connectivity['possible_component_pairs'], 0)
        self.assertEqual(connectivity['timeline_runs'][0]['start_seconds'], 48.125)

    def test_malformed_or_contradictory_connectivity_is_rejected(self):
        mutations = [lambda n, s, a: a[0].update(a=7654321),
                     lambda n, s, a: a[0].update(accepted='false'),
                     lambda n, s, a: n.append(deepcopy(n[0])),
                     lambda n, s, a: n[0].update(relative_seconds=n[1]['relative_seconds'])]
        for index, mutate in enumerate(mutations):
            with self.subTest(case=index):
                nodes, _, solution, attempts = fixtures()
                mutate(nodes, solution, attempts)
                with self.assertRaises(ValueError):
                    build_connectivity_diagnostics(nodes, solution, attempts)


class DiagnoseAlignmentCommandTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='diagnose_alignment_test_')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run = self.root / 'run'
        self.source = self.run / 'alignment' / 'saved_review'
        self.source.mkdir(parents=True)
        self.nodes, self.edges, self.solution, self.attempts = fixtures()
        for name, data in (('nodes.json', self.nodes), ('measured_edges.json', self.edges),
                           ('solution.json', self.solution), ('attempts.json', self.attempts)):
            self.write(self.source / name, data)
        for name, data in (
            ('workflow.json', {'alignment_reviews': {'saved_review': {'status': 'awaiting_approval'}}}),
            ('selected_alignment.json', {'review': 'previous_approved_review'}),
            ('selected_tracking.json', {'review': 'prior_tracking'}),
            ('selected_preprocessing.json', {'variant': 'raw'}),
        ):
            self.write(self.run / name, data)

    def write(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + '\n')

    def hashes(self, root):
        return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in root.rglob('*') if path.is_file()}

    def invoke(self, output):
        arguments = cli.parser().parse_args(['diagnose-alignment', '--alignment', str(self.source),
                                            '--output', str(output)])
        with redirect_stdout(io.StringIO()) as capture:
            result = arguments.func(arguments)
        return result, json.loads(capture.getvalue())

    def thumbnail(self, fid=91):
        node = next(row for row in self.nodes if row['frame_id'] == fid)
        node['thumbnail_path'] = f'thumbnails/frame_{fid}.png'
        path = self.source / node['thumbnail_path']
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aX1sAAAAASUVORK5CYII='))
        self.write(self.source / 'nodes.json', self.nodes)
        return node, path

    def test_genuine_command_reports_without_mutating_inputs_or_approvals(self):
        _, thumbnail = self.thumbnail()
        before = self.hashes(self.run)
        out = self.root / 'diagnosis'
        report, message = self.invoke(out)
        self.assertEqual(self.hashes(self.run), before)
        self.assertEqual(report['status'], 'diagnostic_review_only')
        self.assertTrue(report['provenance']['input_evidence_unchanged'])
        self.assertTrue(report['provenance']['workflow_unchanged'])
        self.assertTrue(report['provenance']['workflow_guard_available'])
        self.assertEqual(report['provenance']['workflow_guard_sha256'],
                         {name: before[name] for name in ('workflow.json', 'selected_alignment.json',
                                                         'selected_tracking.json', 'selected_preprocessing.json')})
        self.assertEqual(json.loads((out / 'diagnostics.json').read_text()), report)
        self.assertTrue((out / 'diagnostic_policy.json').is_file())
        self.assertTrue((out / 'review.html').is_file())
        self.assertEqual(message['report'], str(out / 'review.html'))
        self.assertEqual(report['recorded_alignment_settings'], self.solution['settings'])
        self.assertEqual(report['summary']['accepted_edge_count'], 2)
        asset = out / report['assets']['91']['thumbnail_path']
        self.assertEqual(asset.read_bytes(), thumbnail.read_bytes())
        self.assertFalse(asset.samefile(thumbnail))
        for relative, digest in report['provenance']['input_sha256'].items():
            self.assertEqual(digest, hashlib.sha256((self.source / relative).read_bytes()).hexdigest())

    def test_reports_reproduce_except_generated_timestamp(self):
        first_out, second_out = self.root / 'first', self.root / 'second'
        first, _ = self.invoke(first_out)
        second, _ = self.invoke(second_out)
        first_time = first['provenance'].pop('generated_at')
        second_time = second['provenance'].pop('generated_at')
        self.assertEqual(first, second)
        self.assertEqual((first_out / 'diagnostic_policy.json').read_bytes(),
                         (second_out / 'diagnostic_policy.json').read_bytes())
        self.assertEqual((first_out / 'review.html').read_text().replace(first_time, 'GENERATED'),
                         (second_out / 'review.html').read_text().replace(second_time, 'GENERATED'))

    def test_missing_optional_evidence_is_explicitly_unavailable(self):
        report, _ = self.invoke(self.root / 'missing_optional')
        self.assertFalse(report['summary']['candidate_plan_present'])
        self.assertTrue(all(not asset['thumbnail_path'] for asset in report['assets'].values()))
        self.assertTrue(all('unavailable_reason' in asset for asset in report['assets'].values()))
        self.assertTrue(all(example['point_evidence_available'] is False for example in report['bridge_examples']))
        self.assertTrue(all('unavailable' in example['point_evidence_reason'].lower() for example in report['bridge_examples']))
        self.assertTrue(all(not row['residuals']['candidate']['available'] for row in report['edges']))
        self.assertEqual(report['recorded_run_counts'], {})
        self.assertEqual(len(report['connectivity']['cross_component_attempts']), 4)

    def test_output_must_be_new_and_separate_from_source_tree(self):
        existing = self.root / 'existing'
        existing.mkdir()
        marker = existing / 'keep.txt'
        marker.write_text('preserve')
        before = self.hashes(self.run)
        for output in (self.source, self.source / 'nested', self.source.parent, existing):
            with self.subTest(output=str(output)):
                with self.assertRaises(ValueError):
                    self.invoke(output)
        self.assertEqual(self.hashes(self.run), before)
        self.assertEqual(marker.read_text(), 'preserve')
        self.assertFalse((self.source / 'nested').exists())

    def test_unsafe_and_symlink_thumbnail_escapes_are_rejected(self):
        external = self.root / 'outside.png'
        external.write_bytes(b'outside evidence')
        node = next(row for row in self.nodes if row['frame_id'] == 91)
        thumbnails = self.source / 'thumbnails'
        thumbnails.mkdir()
        (thumbnails / 'escape.png').symlink_to(external)
        for index, value in enumerate((str(external), '../../../outside.png', 'thumbnails/escape.png')):
            with self.subTest(path=value):
                node['thumbnail_path'] = value
                self.write(self.source / 'nodes.json', self.nodes)
                before = self.hashes(self.run)
                out = self.root / f'unsafe_{index}'
                with self.assertRaisesRegex(ValueError, 'relative|escapes'):
                    self.invoke(out)
                self.assertEqual(self.hashes(self.run), before)
                self.assertFalse((out / 'diagnostics.json').exists())
        self.assertEqual(external.read_bytes(), b'outside evidence')

    def test_cached_bridge_points_follow_recorded_attempt_direction(self):
        pa = [[10., 12.], [30., 12.], [30., 32.], [10., 32.], [55., 51.]]
        pb = [[x + 2., y + 1.] for x, y in pa]
        self.write(self.source / 'pair_cache/sift_3_91.json',
                   {'inliers': 5, 'inlier_points_a': pa, 'inlier_points_b': pb})
        report, _ = self.invoke(self.root / 'point_direction')
        example = next(row for row in report['bridge_examples'] if row['a'] == 91 and row['b'] == 3)
        self.assertTrue(example['point_evidence_available'])
        self.assertEqual(example['points_a'], pb)
        self.assertEqual(example['points_b'], pa)
        self.assertIn('pair_cache/sift_3_91.json', report['provenance']['input_sha256'])
        self.assertFalse(example['accepted'])

    def test_matching_accepted_solver_rejected_cross_component_attempt_is_preserved(self):
        rejected = deepcopy(self.edges[0])
        rejected.update(edge_id='rejected_bridge', a=91, b=3, kind='bridge')
        self.edges.append(rejected)
        self.solution['rejected_edges'] = [{'edge_id': 'rejected_bridge', 'a': 91, 'b': 3,
                                            'reasons': ['unusable_graph_geometry']}]
        self.attempts[1].update(accepted=True, reason='corroborated_cycle', failure_reasons=[])
        for name, data in (('measured_edges.json', self.edges), ('solution.json', self.solution),
                           ('attempts.json', self.attempts)):
            self.write(self.source / name, data)
        before = self.hashes(self.run)
        report, _ = self.invoke(self.root / 'matching_accepted_solver_rejected')
        self.assertEqual(self.hashes(self.run), before)
        self.assertEqual(report['summary']['accepted_edge_count'], 2)
        self.assertEqual(report['summary']['measured_edge_count'], 3)
        self.assertEqual(report['summary']['accepted_attempt_count'], 3)
        self.assertEqual(report['connectivity']['cross_component_pairs'][0]['accepted_count'], 1)
        cross = report['connectivity']['cross_component_attempts']
        self.assertEqual(len(cross), 4)
        self.assertTrue(next(row for row in cross if (row['a'], row['b']) == (91, 3))['accepted'])
        measured = next(row for row in report['edges'] if row['edge_id'] == 'rejected_bridge')
        self.assertFalse(measured['accepted_by_solver'])
        self.assertFalse(measured['residuals']['published']['available'])
        self.assertEqual(report['summary']['component_count'], 3)

    def test_evidence_and_approval_mutation_during_diagnostics_are_detected(self):
        original_builder = alignment_diagnostics.build_alignment_diagnostics
        for index, target in enumerate((self.source / 'nodes.json', self.run / 'selected_alignment.json')):
            with self.subTest(path=str(target)):
                original = target.read_bytes()
                def mutate_after_build(*args, **kwargs):
                    result = original_builder(*args, **kwargs)
                    target.write_bytes(original + b'\n')
                    return result
                try:
                    with patch.object(alignment_diagnostics, 'build_alignment_diagnostics', side_effect=mutate_after_build):
                        with self.assertRaisesRegex(ValueError, 'changed during diagnostics'):
                            self.invoke(self.root / f'changed_{index}')
                    self.assertFalse((self.root / f'changed_{index}' / 'diagnostics.json').exists())
                finally:
                    target.write_bytes(original)

    def test_missing_required_or_nonfinite_json_refused_before_output(self):
        path = self.source / 'nodes.json'
        original = path.read_bytes()
        try:
            path.unlink()
            with self.assertRaisesRegex(ValueError, 'Required alignment evidence is missing'):
                self.invoke(self.root / 'missing_required')
            self.assertFalse((self.root / 'missing_required').exists())
            path.write_text('[NaN]')
            with self.assertRaisesRegex(ValueError, 'Nonfinite JSON constant'):
                self.invoke(self.root / 'nonfinite')
            self.assertFalse((self.root / 'nonfinite').exists())
        finally:
            path.write_bytes(original)

    def test_standalone_saved_bundle_reports_absent_workflow_guard(self):
        standalone = self.root / 'standalone'
        shutil.move(str(self.source), standalone)
        self.source = standalone
        before = self.hashes(self.source)
        report, _ = self.invoke(self.root / 'standalone_diagnostics')
        self.assertEqual(self.hashes(self.source), before)
        self.assertFalse(report['provenance']['workflow_guard_available'])
        self.assertEqual(report['provenance']['workflow_guard_sha256'], {})
        self.assertIsNone(report['provenance']['workflow_unchanged'])


if __name__ == '__main__':
    unittest.main()
