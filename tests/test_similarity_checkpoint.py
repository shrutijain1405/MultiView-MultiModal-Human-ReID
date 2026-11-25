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

from thermal_mosaic import global_geometry, similarity_checkpoint


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SimilarityCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='similarity_checkpoint_test_')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run = self.root / 'run'
        self.source = self.run / 'alignment' / 'saved'
        self.source.mkdir(parents=True)
        self.output = self.root / 'checkpoint'
        self.nodes = [{'frame_id': fid, 'width': 100, 'height': 80, 'relative_seconds': timestamp}
                      for fid, timestamp in ((10, .21), (80, 1.36))]
        points = [[float(x), float(y)] for y in (12, 28, 44, 60) for x in (15, 35, 55, 75)]
        self.edges = [{'edge_id': 'measured_link', 'a': 10, 'b': 80, 'kind': 'temporal',
                       'homography_a_to_b': [[1., 0., -5.], [0., 1., 0.], [0., 0., 1.]],
                       'points_a': points, 'points_b': [[x - 5, y] for x, y in points], 'inliers': len(points)}]
        self.attempts = [{'a': 10, 'b': 80, 'kind': 'temporal', 'accepted': True,
                          'reason': 'reverified_approved_pair'}]
        settings = {**global_geometry.DEFAULT_CONFIG, 'max_nfev': 5, 'jacobian': '2-point'}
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
        self.write(self.run / 'selected_alignment.json', {'review': 'previous_approved_review'})

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + '\n')

    def hashes(self, directory):
        return {p.relative_to(directory).as_posix(): digest(p)
                for p in directory.rglob('*') if p.is_file()}

    def invoke(self, output=None):
        with redirect_stdout(io.StringIO()) as captured:
            result = similarity_checkpoint.run_similarity_checkpoint(
                SimpleNamespace(alignment=self.source, output=output or self.output))
        return result, json.loads(captured.getvalue())

    def thumbnail(self, name='thumbnails/frame_10.png'):
        self.nodes[0]['thumbnail_path'] = name
        self.write(self.source / 'nodes.json', self.nodes)
        return self.source / name

    def approval_manifest(self):
        self.write(self.run / 'reviews/pre/mask_recipes.jsonl', {'frame_id': 10, 'boxes_xywh': [[2, 3, 4, 5]]})
        names = ('selected_tracking.json', 'selected_preprocessing.json', 'reviews/pre/mask_recipes.jsonl')
        manifest = {name: digest(self.run / name) for name in names}
        self.write(self.source / 'config.json', {'approved_inputs_sha256': manifest})
        return manifest

    def test_genuine_single_solve_report_and_original_evidence_preservation(self):
        path = self.thumbnail()
        path.parent.mkdir()
        Image.new('RGB', (50, 40), (90, 110, 130)).save(path)
        manifest = self.approval_manifest()
        before = self.hashes(self.run)
        result, message = self.invoke()
        self.assertEqual(self.hashes(self.run), before)
        self.assertEqual(result['status'], 'awaiting_approval')
        self.assertEqual(result['model'], 'similarity')
        self.assertEqual(result['solve_count'], 1)
        self.assertTrue(result['provenance']['input_evidence_unchanged'])
        self.assertTrue(result['provenance']['workflow_unchanged'])
        self.assertEqual(result['provenance']['approved_lineage']['approved_inputs_sha256'], manifest)
        self.assertEqual(result['solver_settings']['changes'], {'jacobian': {'before': '2-point', 'after': 'analytic'}})
        self.assertEqual(result['counts']['original_correspondences'], 16)
        self.assertLess(result['counts']['training_correspondences'], 16)
        for name in ('nodes.json', 'measured_edges.json', 'attempts.json', 'config.json'):
            self.assertEqual((self.source / name).read_bytes(), (self.output / 'evidence' / name).read_bytes())
        copied = self.output / 'evidence' / self.nodes[0]['thumbnail_path']
        self.assertEqual(copied.read_bytes(), path.read_bytes())
        self.assertFalse(copied.samefile(path))
        self.assertEqual((self.output / 'baseline_solution.json').read_bytes(), (self.source / 'solution.json').read_bytes())
        self.assertTrue((self.output / 'review.html').is_file())
        self.assertFalse((self.output / 'selected_alignment.json').exists())
        self.assertFalse((self.output / 'workflow.json').exists())
        self.assertEqual(json.loads((self.output / 'summary.json').read_text()), result)
        self.assertEqual(message['report'], str(self.output / 'review.html'))
        for name, expected in result['provenance']['output_sha256'].items():
            self.assertEqual(digest(self.output / name), expected)

    def test_policy_split_and_training_frozen_before_one_similarity_solve(self):
        from thermal_mosaic.similarity_geometry import solve_global_similarity
        seen = []
        def solve(nodes, edges, settings):
            policy = json.loads((self.output / 'checkpoint_policy.json').read_text())
            fingerprint = policy.pop('fingerprint_sha256')
            self.assertEqual(fingerprint, similarity_checkpoint._payload_sha256(policy))
            self.assertEqual(policy['solver_settings']['refined'], settings)
            self.assertEqual(policy['split_manifest_sha256'], digest(self.output / 'split_manifest.json'))
            self.assertEqual(policy['training_edges_sha256'], digest(self.output / 'training_edges.json'))
            self.assertFalse(policy['video_decoding'])
            self.assertFalse(policy['matching_rerun'])
            self.assertTrue(policy['no_automatic_parameter_retry'])
            self.assertIn('similarity_geometry.py', policy['algorithm_sources_sha256'])
            manifest = policy['split_manifest']
            row = manifest['edges'][0]
            self.assertTrue(row['withheld_indices'])
            self.assertFalse(set(row['training_indices']) & set(row['withheld_indices']))
            for field in ('points_a', 'points_b'):
                self.assertEqual(edges[0][field], [self.edges[0][field][i] for i in row['training_indices']])
            seen.append(deepcopy(edges))
            return solve_global_similarity(nodes, edges, settings)
        with patch('thermal_mosaic.similarity_geometry.solve_global_similarity', side_effect=solve) as mocked, \
                patch.object(global_geometry, 'solve_global_alignment', side_effect=AssertionError('No projective solve')):
            self.invoke()
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(len(seen), 1)

    def test_standalone_missing_optional_assets_needs_no_video(self):
        source = self.root / 'standalone'
        self.source.rename(source)
        self.source = source
        self.thumbnail('thumbnails/unavailable.png')
        result, _ = self.invoke()
        self.assertFalse(result['provenance']['approved_lineage']['available'])
        self.assertFalse(result['provenance']['workflow_guard_available'])
        self.assertIsNone(result['provenance']['workflow_unchanged'])
        self.assertFalse(result['provenance']['source_video_required'])
        self.assertFalse(result['provenance']['fresh_source_video_validation'])
        self.assertEqual(len(result['assets']['missing_thumbnails']), 2)
        self.assertIn('alignment_policy.json', result['assets']['missing_optional_evidence'])

    def test_invalid_or_unknown_settings_rejected_before_output(self):
        for mutation in ('unknown', 'missing', 'invalid'):
            with self.subTest(mutation=mutation):
                value = deepcopy(self.baseline)
                if mutation == 'unknown':
                    value['settings']['future_setting'] = 4
                elif mutation == 'missing':
                    value['settings'].pop('lsmr_atol')
                else:
                    value['settings']['max_nfev'] = -1
                self.write(self.source / 'solution.json', value)
                with patch('thermal_mosaic.similarity_geometry.solve_global_similarity') as mocked:
                    with self.assertRaises(ValueError):
                        self.invoke()
                    mocked.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_output_must_be_new_and_separate(self):
        for output in (self.source, self.source / 'child', self.source.parent, self.run):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, 'separate'):
                self.invoke(output)
        self.output.mkdir()
        marker = self.output / 'summary.json'
        marker.write_text('existing output must remain unchanged')
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.invoke()
        self.assertEqual(marker.read_text(), 'existing output must remain unchanged')

    def test_thumbnail_traversal_absolute_and_symlink_rejected(self):
        outside = self.root / 'outside.png'
        Image.new('RGB', (2, 2)).save(outside)
        (self.source / 'link.png').symlink_to(outside)
        for name in ('../outside.png', str(outside), 'link.png'):
            with self.subTest(path=name):
                self.thumbnail(name)
                with self.assertRaisesRegex(ValueError, 'Unsafe|symlink'):
                    self.invoke()
                self.assertFalse(self.output.exists())

    def test_changed_mask_lineage_rejected_before_output(self):
        self.approval_manifest()
        self.write(self.run / 'reviews/pre/mask_recipes.jsonl', {'frame_id': 10, 'boxes_xywh': []})
        with self.assertRaisesRegex(ValueError, 'Approved input changed'):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_withheld_point_leak_rejected_before_solver(self):
        from thermal_mosaic.similarity_validation import prepare_similarity_validation
        def prepare(nodes, edges, settings):
            training, manifest = prepare_similarity_validation(nodes, edges, settings)
            index = manifest['edges'][0]['withheld_indices'][0]
            training[0]['points_a'].append(deepcopy(edges[0]['points_a'][index]))
            training[0]['points_b'].append(deepcopy(edges[0]['points_b'][index]))
            return training, manifest
        with patch('thermal_mosaic.similarity_validation.prepare_similarity_validation', side_effect=prepare), \
                patch('thermal_mosaic.similarity_geometry.solve_global_similarity') as mocked:
            with self.assertRaisesRegex(ValueError, 'outside the frozen split'):
                self.invoke()
            mocked.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_split_overlap_and_original_mutation_rejected(self):
        from thermal_mosaic.similarity_validation import prepare_similarity_validation
        training, manifest = prepare_similarity_validation(self.nodes, self.edges, self.baseline['settings'])
        bad = deepcopy(manifest)
        bad['edges'][0]['withheld_indices'].append(bad['edges'][0]['training_indices'][0])
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            similarity_checkpoint._validate_split(self.edges, training, bad)
        def prepare(nodes, edges, settings):
            result = prepare_similarity_validation(nodes, edges, settings)
            nodes[0]['relative_seconds'] += .1
            return result
        with patch('thermal_mosaic.similarity_validation.prepare_similarity_validation', side_effect=prepare):
            with self.assertRaisesRegex(ValueError, 'modified original nodes'):
                self.invoke()
        self.assertFalse(self.output.exists())

    def test_small_training_only_edges_are_supported_without_validation_claim(self):
        from thermal_mosaic.similarity_validation import prepare_similarity_validation
        edge = deepcopy(self.edges[0])
        edge['points_a'] = [edge['points_a'][i] for i in (0, 3, 12, 15, 5)]
        edge['points_b'] = [edge['points_b'][i] for i in (0, 3, 12, 15, 5)]
        training, manifest = prepare_similarity_validation(self.nodes, [edge], self.baseline['settings'])
        self.assertEqual(manifest['edges'][0]['status'], 'training')
        self.assertEqual(manifest['edges'][0]['withheld_indices'], [])
        similarity_checkpoint._validate_split([edge], training, manifest)

    def test_self_edges_are_excluded_and_missing_kind_defaults_to_temporal(self):
        edge = deepcopy(self.edges[0])
        edge['b'] = edge['a']
        edge['points_b'] = deepcopy(edge['points_a'])
        del edge['kind']
        self.write(self.source / 'measured_edges.json', [edge])
        self.write(self.source / 'attempts.json', [])
        self.write(self.source / 'solution.json', {'settings': self.baseline['settings']})
        before = self.hashes(self.run)
        result, _ = self.invoke()
        self.assertEqual(self.hashes(self.run), before)
        self.assertEqual(result['counts']['measured_edges'], 1)
        self.assertEqual(result['counts']['training_edges'], 0)
        self.assertEqual(result['counts']['components'], 2)
        split = json.loads((self.output / 'split_manifest.json').read_text())['edges'][0]
        self.assertEqual(split['status'], 'excluded')
        self.assertEqual(split['kind'], 'temporal')
        self.assertEqual(split['reason'], 'self_edge_or_insufficient_training_coordinates')
        validation = json.loads((self.output / 'validation.json').read_text())
        self.assertIsNone(validation['edges'][0]['component_id'])
        self.assertTrue(all(row['evidence']['status'] == 'unavailable' for row in validation['components']))
        self.assertTrue((self.output / 'review.html').is_file())

    def test_identical_coordinate_pairs_cannot_cross_holdout(self):
        from thermal_mosaic.similarity_validation import prepare_similarity_validation
        edge = deepcopy(self.edges[0])
        for field in ('points_a', 'points_b'):
            edge[field].append(deepcopy(edge[field][0]))
        training, manifest = prepare_similarity_validation(self.nodes, [edge], self.baseline['settings'])
        row = manifest['edges'][0]
        source, destination = ('training_indices', 'withheld_indices') if 0 in row['training_indices'] else ('withheld_indices', 'training_indices')
        swap = next(i for i in row[destination] if i not in (0, 16))
        row[source].remove(0)
        row[source].append(swap)
        row[destination].remove(swap)
        row[destination].append(0)
        with self.assertRaisesRegex(ValueError, 'Identical coordinate pairs'):
            similarity_checkpoint._validate_split([edge], training, manifest)

    def test_solver_failure_records_failed_status_without_retry(self):
        before = self.hashes(self.run)
        with patch('thermal_mosaic.similarity_geometry.solve_global_similarity', side_effect=RuntimeError('synthetic solver failure')) as mocked:
            with self.assertRaisesRegex(RuntimeError, 'synthetic solver failure'):
                self.invoke()
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(self.hashes(self.run), before)
        summary = json.loads((self.output / 'summary.json').read_text())
        self.assertEqual(summary['status'], 'failed')
        self.assertEqual(summary['failed_phase'], 'similarity_solve')
        self.assertFalse(summary['changes_approval'])
        self.assertTrue((self.output / 'checkpoint_policy.json').is_file())

    def test_source_and_approval_mutations_during_solver_are_detected(self):
        from thermal_mosaic.similarity_geometry import solve_global_similarity
        for name in ('source', 'approval'):
            with self.subTest(name=name):
                output = self.root / name
                def solve(nodes, edges, settings):
                    target = self.source / 'attempts.json' if name == 'source' else self.run / 'selected_alignment.json'
                    with target.open('a') as handle:
                        handle.write(' ')
                    return solve_global_similarity(nodes, edges, settings)
                with patch('thermal_mosaic.similarity_geometry.solve_global_similarity', side_effect=solve):
                    with self.assertRaisesRegex(ValueError, 'Source evidence changed|Workflow or approval changed'):
                        self.invoke(output)
                self.assertEqual(json.loads((output / 'summary.json').read_text())['status'], 'failed')

    def test_returned_settings_and_training_mutations_fail(self):
        from thermal_mosaic.similarity_geometry import solve_global_similarity
        for mutation in ('settings', 'input_settings', 'training'):
            with self.subTest(mutation=mutation):
                def solve(nodes, edges, settings):
                    solution = solve_global_similarity(nodes, edges, settings)
                    if mutation == 'settings':
                        solution['settings']['max_nfev'] += 1
                    elif mutation == 'input_settings':
                        settings['max_nfev'] += 1
                    else:
                        edges[0]['points_a'][0][0] += 1
                    return solution
                output = self.root / mutation
                with patch('thermal_mosaic.similarity_geometry.solve_global_similarity', side_effect=solve):
                    with self.assertRaisesRegex(ValueError, 'frozen settings|training observations changed'):
                        self.invoke(output)
                self.assertEqual(json.loads((output / 'summary.json').read_text())['status'], 'failed')

    def test_code_and_renderer_evidence_mutations_are_detected(self):
        from thermal_mosaic.similarity_geometry import solve_global_similarity
        real_hashes = similarity_checkpoint._code_hashes
        active = {'changed': False}
        def hashes(package):
            result = real_hashes(package)
            if active['changed']:
                result['similarity_geometry.py'] = '0' * 64
            return result
        def solve(nodes, edges, settings):
            result = solve_global_similarity(nodes, edges, settings)
            active['changed'] = True
            return result
        with patch.object(similarity_checkpoint, '_code_hashes', side_effect=hashes), \
                patch('thermal_mosaic.similarity_geometry.solve_global_similarity', side_effect=solve):
            with self.assertRaisesRegex(ValueError, 'Algorithm source changed'):
                self.invoke()
        def render(nodes, edges, solution, validation, output):
            with (output / 'training_edges.json').open('a') as handle:
                handle.write(' ')
            return output / 'review.html'
        with patch('thermal_mosaic.similarity_review.write_similarity_review', side_effect=render):
            with self.assertRaisesRegex(ValueError, 'evidence changed unexpectedly'):
                self.invoke(self.root / 'second')

    def test_new_code_contains_no_comments_or_docstrings(self):
        for path in (Path(similarity_checkpoint.__file__), Path(__file__)):
            source = path.read_text()
            self.assertFalse([token for token in tokenize.generate_tokens(io.StringIO(source).readline)
                              if token.type == tokenize.COMMENT])
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    self.assertIsNone(ast.get_docstring(node))


if __name__ == '__main__':
    unittest.main()
