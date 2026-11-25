import ast
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tokenize
import unittest

import numpy as np

from thermal_mosaic import global_geometry, loop_audit
from thermal_mosaic.similarity_geometry import solve_global_similarity


def edge(eid, a, b, shift, kind='temporal', corroboration=None):
    points = [[float(x), float(y)] for y in (20, 40, 60, 80) for x in (40, 80, 120, 160)]
    result = {'edge_id': eid, 'a': a, 'b': b, 'kind': kind,
              'points_a': points, 'points_b': [[x + shift, y] for x, y in points],
              'homography_a_to_b': [[1., 0., shift], [0., 1., 0.], [0., 0., 1.]]}
    if corroboration:
        result['corroboration'] = corroboration
    return result


def attempt(a, b, ap, bp):
    return {'a': a, 'b': b, 'kind': 'revisit', 'accepted': True,
            'cycle_checks': [{'a_prime': ap, 'b_prime': bp, 'accepted': True}]}


def fixture(loop_shift=-6., connected_temporal=True):
    nodes = [{'frame_id': fid, 'relative_seconds': timestamp, 'width': 200, 'height': 120}
             for fid, timestamp in ((10, .1), (20, .4), (30, 11.2), (40, 25.9))]
    edges = [edge('temporal_10_20', 10, 20, -3.), edge('temporal_30_40', 30, 40, -3.)]
    if connected_temporal:
        edges.insert(1, edge('temporal_20_30', 20, 30, -3.))
    edges.extend([edge('candidate', 10, 30, loop_shift, 'revisit', 'neighbor_cycle'),
                  edge('support', 20, 40, loop_shift, 'revisit', 'support_for_10_30')])
    return nodes, edges, [attempt(10, 30, 20, 40)]


class LoopAuditTests(unittest.TestCase):
    def setUp(self):
        self.settings = {**global_geometry.DEFAULT_CONFIG, 'jacobian': 'analytic', 'verbose': False}

    def solve(self, nodes, edges, attempts):
        graphs, manifest = loop_audit.prepare_loop_audit(nodes, edges, attempts, self.settings)
        solutions = {name: solve_global_similarity(nodes, graph, self.settings) for name, graph in graphs.items()}
        return loop_audit.evaluate_loop_audit(nodes, edges, solutions, manifest), graphs, manifest, solutions

    def test_fixed_fold_withholds_complete_candidate_support_family(self):
        nodes, edges, attempts = fixture()
        before = deepcopy((nodes, edges, attempts))
        graphs, manifest = loop_audit.prepare_loop_audit(nodes, edges, attempts, self.settings)
        self.assertEqual((nodes, edges, attempts), before)
        self.assertEqual(len(manifest['families']), 1)
        family = manifest['families'][0]
        identity = {'edge_ids': ['candidate', 'support'], 'endpoint_pairs': [[10, 30], [20, 40]]}
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        self.assertEqual(family['family_id'], 'family_' + digest)
        self.assertEqual(family['fold'], int(digest, 16) % 5)
        self.assertEqual(family['fold'], 0)
        self.assertTrue(family['heldout'])
        self.assertEqual(family['candidate_pairs'], [[10, 30]])
        self.assertEqual(family['support_pairs'], [[20, 40]])
        self.assertEqual([row['edge_id'] for row in graphs['temporal_only']],
                         [row['edge_id'] for row in graphs['family_holdout']])
        self.assertFalse({'candidate', 'support'} & {row['edge_id'] for row in graphs['family_holdout']})
        self.assertEqual(loop_audit.prepare_loop_audit(nodes, edges, attempts, self.settings), (graphs, manifest))

    def test_shared_candidate_support_aliases_union_transitively(self):
        nodes, edges, attempts = fixture()
        nodes.append({'frame_id': 50, 'relative_seconds': 46.7, 'width': 200, 'height': 120})
        edges.extend([edge('temporal_40_50', 40, 50, -3.),
                      edge('third', 30, 50, -6., 'revisit', 'support_for_20_40')])
        attempts.append(attempt(20, 40, 30, 50))
        graphs, manifest = loop_audit.prepare_loop_audit(nodes, edges, attempts, self.settings)
        self.assertEqual(len(manifest['families']), 1)
        self.assertEqual(manifest['families'][0]['edge_ids'], ['candidate', 'support', 'third'])
        counts = manifest['graph_audit']['candidate_support_accounting']
        self.assertEqual(counts['accepted_candidate_pairs'], 2)
        self.assertEqual(counts['unique_support_pairs'], 2)
        self.assertEqual(counts['shared_candidate_support_pairs'], 1)
        self.assertEqual(counts['additional_support_only_pairs'], 1)
        self.assertEqual(counts['non_temporal_edges'], 3)
        selected = {row['edge_id'] for row in graphs['family_holdout']}
        included = {'candidate', 'support', 'third'} & selected
        self.assertIn(len(included), (0, 3))
        _, reordered = loop_audit.prepare_loop_audit(list(reversed(nodes)), list(reversed(edges)), list(reversed(attempts)), self.settings)
        self.assertEqual(manifest['families'], reordered['families'])

    def test_temporal_components_use_graph_not_frame_number_contiguity(self):
        nodes, edges, attempts = fixture(connected_temporal=False)
        nodes.append({'frame_id': 997, 'relative_seconds': 54.1, 'width': 200, 'height': 120})
        _, manifest = loop_audit.prepare_loop_audit(nodes, edges, attempts, self.settings)
        components = manifest['graph_audit']['temporal_components']
        self.assertEqual([row['node_ids'] for row in components], [[10, 20], [30, 40], [997]])
        self.assertEqual(manifest['graph_audit']['temporal_component_count'], 3)

    def test_no_loops_or_empty_fold_does_not_trigger_another_selection(self):
        nodes, edges, _ = fixture()
        temporal = [row for row in edges if row['kind'] == 'temporal']
        audit, graphs, manifest, _ = self.solve(nodes, temporal, [])
        self.assertEqual(manifest['families'], [])
        self.assertEqual(audit['heldout_families'], [])
        self.assertEqual(graphs['temporal_only'], graphs['full_graph'])
        changed = deepcopy(edges)
        for row in changed:
            if row['edge_id'] == 'candidate': row['edge_id'] = 'a'
            if row['edge_id'] == 'support': row['edge_id'] = 'b'
        graphs, manifest = loop_audit.prepare_loop_audit(nodes, changed, [attempt(10, 30, 20, 40)], self.settings)
        self.assertEqual(manifest['families'][0]['fold'], 4)
        self.assertFalse(manifest['families'][0]['heldout'])
        self.assertEqual(graphs['full_graph'], graphs['family_holdout'])
        self.assertEqual(manifest['policy']['heldout_fold'], 0)

    def test_same_training_point_split_and_pair_fit_used_in_all_cases(self):
        nodes, edges, attempts = fixture()
        graphs, manifest = loop_audit.prepare_loop_audit(nodes, edges, attempts, self.settings)
        source = {row['edge_id']: row for row in edges}
        rows = {row['edge_id']: row for row in manifest['point_split']['edges']}
        full = {row['edge_id']: row for row in graphs['full_graph']}
        for name, graph in graphs.items():
            self.assertEqual(loop_audit._digest(graph), manifest['case_training_payload_sha256'][name])
            for item in graph:
                eid = item['edge_id']
                self.assertEqual(item, full[eid])
                selected = rows[eid]['training_indices']
                self.assertFalse(set(selected) & set(rows[eid]['withheld_indices']))
                for field in ('points_a', 'points_b'):
                    self.assertEqual(item[field], [source[eid][field][i] for i in selected])

    def test_unresolved_or_conflicting_dependency_provenance_is_rejected(self):
        mutations = [lambda e, a: a.clear(),
                     lambda e, a: a[0]['cycle_checks'].clear(),
                     lambda e, a: a[0]['cycle_checks'][0].update(a_prime=10, b_prime=30),
                     lambda e, a: a[0]['cycle_checks'][0].update(a_prime=10, b_prime=40),
                     lambda e, a: e[-1].update(corroboration='support_for_10_40'),
                     lambda e, a: e[-1].update(corroboration='unknown'),
                     lambda e, a: e.append({**deepcopy(e[0]), 'edge_id': 'alias'}),
                     lambda e, a: e[-1].update(kind='unrecognized')]
        for index, mutation in enumerate(mutations):
            with self.subTest(case=index):
                nodes, edges, attempts = fixture()
                mutation(edges, attempts)
                with self.assertRaises(ValueError):
                    loop_audit.prepare_loop_audit(nodes, edges, attempts, self.settings)

    def test_consistent_loops_have_near_zero_shared_and_family_residuals(self):
        audit, _, _, _ = self.solve(*fixture())
        comparison = audit['comparisons']['temporal_only_vs_full_graph']
        self.assertEqual(comparison['requested_points'], 9)
        self.assertEqual(comparison['common_points'], 9)
        self.assertEqual(comparison['coverage_fraction'], 1.)
        self.assertLess(comparison['temporal_only']['max_px'], 1e-6)
        self.assertLess(comparison['full_graph']['max_px'], 1e-6)
        family = audit['heldout_families'][0]
        self.assertEqual(family['common_points'], 32)
        self.assertLess(family['family_holdout']['max_px'], 1e-6)

    def test_inconsistent_locally_corroborated_loop_exposes_error_tradeoff(self):
        audit, _, _, _ = self.solve(*fixture(loop_shift=-20.))
        comparison = audit['comparisons']['temporal_only_vs_full_graph']
        self.assertEqual(comparison['coverage_fraction'], 1.)
        self.assertLess(comparison['temporal_only']['mean_px'], 1e-6)
        self.assertGreater(comparison['full_graph']['mean_px'], .2)
        self.assertGreater(comparison['delta_full_minus_temporal']['mean_px'], .2)
        family = audit['heldout_families'][0]
        self.assertAlmostEqual(family['family_holdout']['mean_px'], 14., places=5)
        self.assertGreater(family['delta_holdout_minus_full']['mean_px'], .2)
        self.assertTrue(any('not independent ground truth' in value for value in audit['limitations']))

    def test_disconnected_heldout_endpoints_are_unassessable_not_zero_error(self):
        audit, _, _, _ = self.solve(*fixture(connected_temporal=False))
        self.assertEqual(audit['cases']['full_graph']['counts']['components'], 1)
        self.assertEqual(audit['cases']['family_holdout']['counts']['components'], 2)
        family = audit['heldout_families'][0]
        self.assertEqual(family['requested_points'], 32)
        self.assertEqual(family['common_points'], 0)
        self.assertEqual(family['coverage_fraction'], 0.)
        self.assertFalse(family['family_holdout']['available'])
        self.assertIsNone(family['family_holdout']['mean_px'])
        self.assertTrue(all(row['family_holdout']['status'] == 'disconnected' for row in family['edges']))
        self.assertEqual(len(family['unassessable_edges']), 2)

    def test_invalid_retained_geometry_reduces_common_comparison_coverage(self):
        nodes, edges, attempts = fixture()
        _, _, manifest, solutions = self.solve(nodes, edges, attempts)
        node = next(row for row in solutions['temporal_only']['nodes'] if row['frame_id'] == 10)
        node['valid'] = False
        audit = loop_audit.evaluate_loop_audit(nodes, edges, solutions, manifest)
        comparison = audit['comparisons']['temporal_only_vs_full_graph']
        self.assertEqual(comparison['requested_points'], 9)
        self.assertEqual(comparison['common_points'], 6)
        self.assertAlmostEqual(comparison['coverage_fraction'], 2 / 3)
        self.assertEqual(len(comparison['unassessable_edges']), 1)
        self.assertEqual(comparison['edges'][0]['temporal_only']['status'], 'invalid_geometry')

    def test_changed_sources_settings_or_leaked_family_edges_are_rejected(self):
        nodes, edges, attempts = fixture()
        _, _, manifest, solutions = self.solve(nodes, edges, attempts)
        wrong = deepcopy(edges)
        wrong[0]['points_a'][0][0] += 1
        with self.assertRaisesRegex(ValueError, 'differ from the frozen'):
            loop_audit.evaluate_loop_audit(nodes, wrong, solutions, manifest)
        wrong_solutions = deepcopy(solutions)
        wrong_solutions['full_graph']['settings']['max_nfev'] += 1
        with self.assertRaisesRegex(ValueError, 'same frozen similarity'):
            loop_audit.evaluate_loop_audit(nodes, edges, wrong_solutions, manifest)
        wrong_solutions = deepcopy(solutions)
        wrong_solutions['family_holdout'] = deepcopy(solutions['full_graph'])
        with self.assertRaisesRegex(ValueError, 'outside its frozen training graph'):
            loop_audit.evaluate_loop_audit(nodes, edges, wrong_solutions, manifest)
        changed_manifest = deepcopy(manifest)
        changed_manifest['policy']['heldout_fold'] = 1
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            loop_audit.evaluate_loop_audit(nodes, edges, solutions, changed_manifest)

    def test_new_code_contains_no_comments_or_docstrings(self):
        for path in (Path(loop_audit.__file__), Path(__file__)):
            source = path.read_text()
            self.assertFalse([token for token in tokenize.generate_tokens(io.StringIO(source).readline)
                              if token.type == tokenize.COMMENT])
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    self.assertIsNone(ast.get_docstring(node))


if __name__ == '__main__':
    unittest.main()
