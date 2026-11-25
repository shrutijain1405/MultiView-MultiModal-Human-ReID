import ast
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import tokenize
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from thermal_mosaic import global_geometry, refine_alignment


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RefineAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='refine_alignment_test_')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run = self.root / 'run'
        self.source = self.run / 'alignment' / 'saved'
        self.source.mkdir(parents=True)
        self.output = self.root / 'refined'
        self.nodes = [{'frame_id': fid, 'width': 100, 'height': 80, 'relative_seconds': timestamp}
                      for fid, timestamp in ((10, .21), (80, 1.36))]
        points = [[20., 20.], [45., 20.], [45., 45.], [20., 45.], [65., 58.]]
        self.edges = [{'edge_id': 'measured_link', 'a': 10, 'b': 80, 'kind': 'temporal',
                       'homography_a_to_b': [[1., 0., -5.], [0., 1., 0.], [0., 0., 1.]],
                       'points_a': points, 'points_b': [[x - 5, y] for x, y in points], 'inliers': 5}]
        self.attempts = [{'a': 10, 'b': 80, 'kind': 'temporal', 'accepted': True,
                          'reason': 'reverified_approved_pair'}]
        settings = {**global_geometry.DEFAULT_CONFIG, 'max_nfev': 3, 'jacobian': '2-point'}
        self.baseline = global_geometry.solve_global_alignment(self.nodes, self.edges, settings)
        del self.baseline['settings']['jacobian']
        for name, value in (('nodes.json', self.nodes), ('measured_edges.json', self.edges),
                            ('attempts.json', self.attempts), ('solution.json', self.baseline)):
            self.write(self.source / name, value)
        self.write(self.run / 'workflow.json', {'index': {'status': 'approved'},
                   'reviews': {'pre': {'status': 'approved'}},
                   'tracking_reviews': {'track': {'status': 'approved', 'directory': 'tracking/track'}},
                   'alignment_reviews': {'saved': {'status': 'awaiting_approval'}}})
        self.write(self.run / 'selected_tracking.json', {'review': 'track', 'directory': 'tracking/track'})
        self.write(self.run / 'selected_preprocessing.json', {'review': 'pre', 'variant': 'raw'})
        self.write(self.run / 'selected_alignment.json', {'review': 'older_approved_review'})

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + '\n')

    def hashes(self, directory):
        return {p.relative_to(directory).as_posix(): digest(p)
                for p in directory.rglob('*') if p.is_file()}

    def invoke(self, output=None):
        with redirect_stdout(io.StringIO()) as captured:
            result = refine_alignment.run_alignment_refinement(
                SimpleNamespace(alignment=self.source, output=output or self.output))
        return result, json.loads(captured.getvalue())

    def mock_solution(self, nodes, edges, settings):
        result = deepcopy(self.baseline)
        result['settings'] = deepcopy(settings)
        return result

    def thumbnail(self, path='thumbnails/frame_10.png'):
        self.nodes[0]['thumbnail_path'] = path
        self.write(self.source / 'nodes.json', self.nodes)
        return self.source / path

    def approval_manifest(self):
        names = ('selected_tracking.json', 'selected_preprocessing.json')
        manifest = {name: digest(self.run / name) for name in names}
        self.write(self.source / 'config.json', {'approved_inputs_sha256': manifest})
        return manifest

    def test_genuine_solver_and_reports_preserve_source_and_approval(self):
        path = self.thumbnail()
        path.parent.mkdir()
        Image.new('RGB', (50, 40), (90, 110, 130)).save(path)
        manifest = self.approval_manifest()
        before = self.hashes(self.run)
        result, message = self.invoke()
        self.assertEqual(self.hashes(self.run), before)
        self.assertEqual(result['status'], 'awaiting_approval')
        self.assertTrue(result['provenance']['input_evidence_unchanged'])
        self.assertTrue(result['provenance']['workflow_unchanged'])
        self.assertEqual(result['provenance']['approved_lineage']['approved_inputs_sha256'], manifest)
        self.assertFalse(result['provenance']['fresh_source_video_validation'])
        self.assertEqual(result['solver_settings']['changes'], {'jacobian': {'before': '2-point', 'after': 'analytic'}})
        self.assertEqual(result['solver_settings']['inferred_legacy_settings'], {'jacobian': '2-point'})
        self.assertTrue(result['graph_preservation']['measured_nodes_edges_attempts_copied_exactly'])
        self.assertTrue(result['graph_preservation']['solver_validation_edges_unchanged'])
        self.assertEqual(result['counts']['correspondences'], 5)
        for name in ('nodes.json', 'measured_edges.json', 'attempts.json'):
            self.assertEqual((self.source / name).read_bytes(), (self.output / 'evidence' / name).read_bytes())
        copied = self.output / 'evidence' / self.nodes[0]['thumbnail_path']
        self.assertEqual(copied.read_bytes(), path.read_bytes())
        self.assertFalse(copied.samefile(path))
        self.assertEqual((self.output / 'baseline_solution.json').read_bytes(), (self.source / 'solution.json').read_bytes())
        self.assertTrue((self.output / 'diagnostics/review.html').is_file())
        self.assertTrue((self.output / 'review.html').is_file())
        self.assertFalse((self.output / 'selected_alignment.json').exists())
        self.assertEqual(json.loads((self.output / 'refinement_summary.json').read_text()), result)
        self.assertEqual(message['report'], str(self.output / 'review.html'))
        self.assertEqual(set(result['execution_environment']['thread_environment']),
                         {'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'})

    def test_policy_frozen_before_single_solver_call(self):
        def solve(nodes, edges, settings):
            policy = json.loads((self.output / 'refinement_policy.json').read_text())
            fingerprint = policy.pop('fingerprint_sha256')
            self.assertEqual(fingerprint, hashlib.sha256(refine_alignment._canonical(policy)).hexdigest())
            self.assertEqual(policy['solver_settings']['refined'], settings)
            self.assertEqual(policy['baseline_solution_sha256'], digest(self.source / 'solution.json'))
            self.assertFalse(policy['video_decoding'])
            self.assertFalse(policy['matching_rerun'])
            self.assertTrue(policy['no_automatic_parameter_retry'])
            self.assertIn('global_geometry.py', policy['algorithm_sources_sha256'])
            self.assertEqual(nodes, self.nodes)
            self.assertEqual(edges, self.edges)
            return self.mock_solution(nodes, edges, settings)
        with patch.object(global_geometry, 'solve_global_alignment', side_effect=solve) as mocked:
            self.invoke()
        self.assertEqual(mocked.call_count, 1)

    def test_standalone_missing_optional_assets_and_video_are_supported(self):
        source = self.root / 'standalone'
        self.source.rename(source)
        self.source = source
        self.thumbnail('thumbnails/unavailable.png')
        result, _ = self.invoke()
        self.assertFalse(result['provenance']['approved_lineage']['available'])
        self.assertFalse(result['provenance']['workflow_guard_available'])
        self.assertIsNone(result['provenance']['workflow_unchanged'])
        self.assertFalse(result['provenance']['source_video_required'])
        self.assertEqual(len(result['assets']['missing_thumbnails']), 2)
        self.assertIn('alignment_policy.json', result['assets']['missing_optional_evidence'])
        self.assertEqual(result['assets']['copied_thumbnails'], [])

    def test_unknown_or_missing_numeric_settings_rejected_before_output(self):
        for mutation in ('unknown', 'missing'):
            with self.subTest(mutation=mutation):
                value = deepcopy(self.baseline)
                if mutation == 'unknown':
                    value['settings']['future_optimizer_setting'] = 4
                else:
                    value['settings'].pop('lsmr_atol')
                self.write(self.source / 'solution.json', value)
                with patch.object(global_geometry, 'solve_global_alignment') as mocked:
                    with self.assertRaisesRegex(ValueError, 'cannot be preserved exactly'):
                        self.invoke()
                    mocked.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_explicit_analytic_settings_do_not_invent_an_override(self):
        self.baseline['settings']['jacobian'] = 'analytic'
        result = refine_alignment._settings(self.baseline)
        self.assertEqual(result['changes'], {})
        self.assertEqual(result['inferred_legacy_settings'], {})
        self.assertEqual(result['baseline'], result['refined'])

    def test_output_must_be_new_and_separate(self):
        for output in (self.source, self.source / 'child', self.source.parent, self.run):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, 'separate'):
                self.invoke(output)
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.invoke()

    def test_thumbnail_traversal_absolute_and_symlink_rejected_before_output(self):
        outside = self.root / 'outside.png'
        Image.new('RGB', (2, 2)).save(outside)
        symlink = self.source / 'link.png'
        symlink.symlink_to(outside)
        for path in ('../outside.png', str(outside), 'link.png'):
            with self.subTest(path=path):
                self.thumbnail(path)
                with self.assertRaisesRegex(ValueError, 'Unsafe|symlink'):
                    self.invoke()
                self.assertFalse(self.output.exists())

    def test_invalid_approval_hash_fails_before_output(self):
        self.approval_manifest()
        self.write(self.run / 'selected_tracking.json', {'review': 'tampered'})
        with self.assertRaisesRegex(ValueError, 'Approved input changed'):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_nonapproved_lineage_fails_before_output(self):
        self.approval_manifest()
        workflow = json.loads((self.run / 'workflow.json').read_text())
        workflow['index']['status'] = 'awaiting_approval'
        self.write(self.run / 'workflow.json', workflow)
        with self.assertRaisesRegex(ValueError, 'approvals must remain valid'):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_source_mutation_during_solver_is_detected(self):
        def solve(nodes, edges, settings):
            with (self.source / 'attempts.json').open('a') as handle:
                handle.write(' ')
            return self.mock_solution(nodes, edges, settings)
        with patch.object(global_geometry, 'solve_global_alignment', side_effect=solve):
            with self.assertRaisesRegex(ValueError, 'Source evidence changed'):
                self.invoke()
        self.assertFalse((self.output / 'refinement_summary.json').exists())

    def test_approval_mutation_during_solver_is_detected(self):
        def solve(nodes, edges, settings):
            self.write(self.run / 'selected_alignment.json', {'review': 'changed'})
            return self.mock_solution(nodes, edges, settings)
        with patch.object(global_geometry, 'solve_global_alignment', side_effect=solve):
            with self.assertRaisesRegex(ValueError, 'Workflow or approval changed'):
                self.invoke()
        self.assertFalse((self.output / 'refinement_summary.json').exists())

    def test_solver_settings_must_match_frozen_policy(self):
        def solve(nodes, edges, settings):
            result = self.mock_solution(nodes, edges, settings)
            result['settings']['max_nfev'] += 1
            return result
        with patch.object(global_geometry, 'solve_global_alignment', side_effect=solve):
            with self.assertRaisesRegex(ValueError, 'frozen refinement settings'):
                self.invoke()

    def test_corrected_solver_validation_can_change_topology_without_changing_measured_records(self):
        baseline = global_geometry.solve_global_alignment(self.nodes, [], self.baseline['settings'])
        baseline['rejected_edges'] = [{'edge_id': 'measured_link', 'reason': 'historical_scalar_validation'}]
        baseline['settings'].pop('jacobian')
        self.write(self.source / 'solution.json', baseline)
        before = self.hashes(self.run)
        result, _ = self.invoke()
        self.assertEqual(self.hashes(self.run), before)
        self.assertTrue(result['graph_preservation']['measured_nodes_edges_attempts_copied_exactly'])
        self.assertFalse(result['graph_preservation']['solver_validation_edges_unchanged'])
        self.assertFalse(result['graph_preservation']['components_and_anchors_unchanged'])
        self.assertEqual(result['graph_preservation']['added_validated_edges'],
                         [{'edge_id': 'measured_link', 'a': 10, 'b': 80}])
        self.assertEqual(len(result['components']), 3)
        self.assertTrue(all(row['initial_cost_difference'] is None for row in result['components']))
        self.assertEqual(result['assets']['missing_pair_cache'], ['pair_cache/sift_10_80.json'])

    def test_package_code_change_and_renderer_evidence_change_are_detected(self):
        real_sha = refine_alignment.sha256
        active = {'changed': False}
        def altered_sha(path):
            value = real_sha(path)
            return '0' * 64 if active['changed'] and Path(path).name == 'global_geometry.py' else value
        def solve(nodes, edges, settings):
            active['changed'] = True
            return self.mock_solution(nodes, edges, settings)
        with patch.object(refine_alignment, 'sha256', side_effect=altered_sha), \
                patch.object(global_geometry, 'solve_global_alignment', side_effect=solve):
            with self.assertRaisesRegex(ValueError, 'Algorithm source changed'):
                self.invoke()
        active['changed'] = False
        self.output = self.root / 'second'
        def render(baseline, refined, nodes, metadata, output):
            with (output / 'evidence/nodes.json').open('a') as handle:
                handle.write(' ')
            return output / 'review.html'
        with patch('thermal_mosaic.alignment_refinement_report.write_alignment_refinement_report', side_effect=render):
            with self.assertRaisesRegex(ValueError, 'evidence changed unexpectedly'):
                self.invoke()
        self.assertFalse((self.output / 'refinement_summary.json').exists())

    def test_new_code_contains_no_comments_or_docstrings(self):
        for path in (Path(refine_alignment.__file__), Path(__file__)):
            source = path.read_text()
            self.assertFalse([token for token in tokenize.generate_tokens(io.StringIO(source).readline)
                              if token.type == tokenize.COMMENT])
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    self.assertIsNone(ast.get_docstring(node))


if __name__ == '__main__':
    unittest.main()
