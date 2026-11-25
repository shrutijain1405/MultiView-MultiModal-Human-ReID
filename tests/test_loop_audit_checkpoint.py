from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from thermal_mosaic import global_geometry, loop_audit_checkpoint
from thermal_mosaic.cli import parser


class LoopAuditCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'run' / 'alignment' / 'saved'
        self.source.mkdir(parents=True)
        self.output = self.root / 'audit'
        self.nodes = [{'frame_id': f, 'width': 100, 'height': 80, 'relative_seconds': t,
                       'segment_id': 1} for f, t in ((10, .3), (80, 1.7))]
        points = [[float(x), float(y)] for y in (12, 28, 44, 60) for x in (15, 35, 55, 75)]
        self.edges = [{'edge_id': 'temporal_10_80', 'a': 10, 'b': 80, 'kind': 'temporal',
                       'homography_a_to_b': [[1., 0., -5.], [0., 1., 0.], [0., 0., 1.]],
                       'points_a': points, 'points_b': [[x-5, y] for x, y in points]}]
        baseline = global_geometry.solve_global_alignment(self.nodes, self.edges,
                    {**global_geometry.DEFAULT_CONFIG, 'max_nfev': 5})
        for name, value in (('nodes.json', self.nodes), ('measured_edges.json', self.edges),
                            ('attempts.json', []), ('solution.json', baseline)):
            self.write(self.source / name, value)
        self.write(self.source.parent.parent / 'workflow.json', {'status': 'awaiting_approval'})

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, allow_nan=False)+'\n')

    def invoke(self):
        with redirect_stdout(io.StringIO()):
            return loop_audit_checkpoint.run_loop_audit_checkpoint(
                SimpleNamespace(alignment=self.source, output=self.output))

    def hashes(self, root):
        return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in root.rglob('*') if p.is_file()}

    def test_three_fixed_cases_preserve_evidence_and_leave_approval_pending(self):
        image = self.source / 'thumbnails' / 'frame.png'
        image.parent.mkdir()
        Image.new('RGB', (50, 40), (100, 100, 100)).save(image)
        self.nodes[0]['thumbnail_path'] = 'thumbnails/frame.png'
        self.write(self.source / 'nodes.json', self.nodes)
        before = self.hashes(self.source.parent.parent)
        result = self.invoke()
        self.assertEqual(before, self.hashes(self.source.parent.parent))
        self.assertEqual(result['status'], 'awaiting_approval')
        self.assertEqual(result['solve_count'], 3)
        self.assertEqual(set(result['cases']), set(loop_audit_checkpoint.CASES))
        self.assertTrue((self.output / 'review.html').is_file())
        self.assertFalse((self.output / 'selected_alignment.json').exists())
        self.assertTrue(result['provenance']['input_evidence_unchanged'])
        self.assertEqual((self.output / 'evidence/thumbnails/frame.png').read_bytes(), image.read_bytes())

    def test_case_graphs_and_policy_exist_before_first_solve(self):
        from thermal_mosaic.similarity_geometry import solve_global_similarity
        seen = []
        def solve(nodes, edges, settings):
            policy = json.loads((self.output / 'checkpoint_policy.json').read_text())
            self.assertEqual(policy['solve_count'], 3)
            self.assertEqual(policy['solver_settings']['refined'], settings)
            for case in loop_audit_checkpoint.CASES:
                self.assertTrue((self.output / f'cases/{case}/training_edges.json').is_file())
            seen.append(deepcopy(edges))
            return solve_global_similarity(nodes, edges, settings)
        with patch('thermal_mosaic.similarity_geometry.solve_global_similarity', side_effect=solve):
            self.invoke()
        self.assertEqual(len(seen), 3)
        self.assertEqual(seen[0], seen[1])

    def test_mutation_of_frozen_training_data_fails_closed(self):
        from thermal_mosaic.similarity_geometry import solve_global_similarity
        def solve(nodes, edges, settings):
            result = solve_global_similarity(nodes, edges, settings)
            edges[0]['points_a'][0][0] += 1
            return result
        with patch('thermal_mosaic.similarity_geometry.solve_global_similarity', side_effect=solve):
            with self.assertRaisesRegex(ValueError, 'mutated'):
                self.invoke()
        self.assertEqual(json.loads((self.output / 'summary.json').read_text())['status'], 'failed')

    def test_workflow_change_during_solve_is_detected(self):
        from thermal_mosaic.similarity_geometry import solve_global_similarity
        def solve(nodes, edges, settings):
            self.write(self.source.parent.parent / 'workflow.json', {'changed': True})
            return solve_global_similarity(nodes, edges, settings)
        with patch('thermal_mosaic.similarity_geometry.solve_global_similarity', side_effect=solve):
            with self.assertRaisesRegex(ValueError, 'Workflow or approval changed'):
                self.invoke()

    def test_existing_output_is_not_modified(self):
        self.output.mkdir()
        (self.output / 'keep').write_text('original')
        before = self.hashes(self.output)
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.invoke()
        self.assertEqual(before, self.hashes(self.output))

    def test_source_nested_output_and_thumbnail_escape_rejected(self):
        self.output = self.source / 'nested'
        with self.assertRaisesRegex(ValueError, 'separate'):
            self.invoke()
        self.output = self.root / 'audit'
        self.nodes[0]['thumbnail_path'] = '../../escape.png'
        self.write(self.source / 'nodes.json', self.nodes)
        with self.assertRaisesRegex(ValueError, 'Unsafe evidence'):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_cli_routes_both_new_checkpoints(self):
        loop = parser().parse_args(['audit-loops', '--alignment', 'input', '--output', 'output'])
        sfm = parser().parse_args(['sfm-baseline', '--run', 'run', '--native-cache', 'cache',
                                  '--output', 'output', '--vocab-tree', 'vocabulary'])
        self.assertEqual(loop.func.__name__, 'loop_audit_checkpoint_command')
        self.assertEqual(sfm.func.__name__, 'sfm_baseline_command')
        self.assertEqual(sfm.threads, 2)


if __name__ == '__main__':
    unittest.main()
