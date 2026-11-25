"""No-video tests for deterministic alignment policy snapshots and resume gates."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from thermal_mosaic import alignment_policy as policy
from thermal_mosaic import global_geometry, revisit_candidates, tracking_core


class AlignmentPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='alignment_policy_test_')
        self.addCleanup(self.temporary.cleanup)
        self.out = Path(self.temporary.name)
        self.preprocessing = {'variant': 'raw', 'config': {
            'anchors': 12, 'lags': [.2, 1.], 'seed': 0, 'clip_limit': 2.,
            'tile_grid': [8, 8], 'chroma_threshold': None, 'allow_display_conversion': False}}

    def test_default_snapshot_reproducible_and_json_safe_with_no_overrides(self):
        first = policy.snapshot_alignment_policy({}, self.preprocessing)
        second = policy.snapshot_alignment_policy({}, deepcopy(self.preprocessing))
        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), first)
        self.assertTrue(first['no_automatic_parameter_retry'])
        self.assertTrue(all(not overrides for overrides in first['non_default_overrides'].values()))
        payload = {key: value for key, value in first.items() if key != 'fingerprint_sha256'}
        canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
        self.assertEqual(first['fingerprint_sha256'], hashlib.sha256(canonical).hexdigest())
        self.assertNotIn('created_at', first)
        self.assertIn('processing.py', first['algorithm_sources_sha256'])
        self.assertIn('alignment_policy.py', first['algorithm_sources_sha256'])
        self.assertTrue(all(not Path(name).is_absolute() and '__pycache__' not in name
                            for name in first['algorithm_sources_sha256']))

    def test_resolves_implicit_defaults_and_flags_seed_and_solver_overrides(self):
        config = {'seed': 11, 'max_nfev': 200, 'ftol': 1e-4,
                  'matching_config': {'ransac_fraction': .005}}
        snap = policy.snapshot_alignment_policy(config, self.preprocessing)
        self.assertEqual(snap['resolved']['revisit']['seed'], 11)
        self.assertEqual(snap['resolved']['revisit']['cycle_median_fraction'], revisit_candidates.DEFAULT_CONFIG['cycle_median_fraction'])
        self.assertEqual(snap['resolved']['global_alignment']['loss'], global_geometry.DEFAULT_CONFIG['loss'])
        self.assertEqual(snap['resolved']['matching']['lk_max_points'], tracking_core.DEFAULT_CONFIG['lk_max_points'])
        self.assertEqual(snap['non_default_overrides']['revisit']['seed'], {'default': 0, 'value': 11})
        self.assertEqual(snap['non_default_overrides']['global_alignment']['max_nfev']['value'], 200)
        self.assertEqual(snap['non_default_overrides']['global_alignment']['ftol']['value'], 1e-4)
        self.assertEqual(snap['non_default_overrides']['matching']['ransac_fraction']['value'], .005)

    def test_data_paths_and_approval_metadata_are_not_copied_or_hashed(self):
        config = {'source_identity': {'path': '/private/a.mp4'},
                  'approved_inputs_sha256': {'frame_index.json': 'a' * 64},
                  'matching_config': {'seed': 0, 'approved_preprocessing': {'path': '/private/b'},
                                      'approval_note': 'private note', 'interval_seconds': .2}}
        pre = deepcopy(self.preprocessing)
        pre.update(review='private review', approved_at='yesterday', approval_note='private note')
        pre['config'].update(predictions='/private/predictions.jsonl', source={'path': '/private/c'})
        snap = policy.snapshot_alignment_policy(config, pre)
        self.assertEqual(snap, policy.snapshot_alignment_policy({}, self.preprocessing))
        self.assertNotIn('/private/', json.dumps(snap))
        self.assertEqual(set(snap['resolved']['matching']), set(tracking_core.DEFAULT_CONFIG))

    def test_changed_implicit_default_changes_fingerprint(self):
        initial = policy.snapshot_alignment_policy({}, self.preprocessing)
        with patch.dict(revisit_candidates.DEFAULT_CONFIG, cycle_median_fraction=.009):
            changed = policy.snapshot_alignment_policy({}, self.preprocessing)
        self.assertNotEqual(initial['fingerprint_sha256'], changed['fingerprint_sha256'])
        self.assertEqual(changed['resolved']['revisit']['cycle_median_fraction'], .009)
        self.assertEqual(changed['non_default_overrides']['revisit'], {})

    def test_changed_source_digest_changes_fingerprint_and_refuses_resume(self):
        policy.write_or_verify_alignment_policy(self.out, {}, self.preprocessing)
        path = self.out / policy.POLICY_FILENAME
        original = path.read_bytes()
        real_digest = policy._source_sha256
        def altered_digest(source):
            return 'f' * 64 if source.name == 'processing.py' else real_digest(source)
        with patch.object(policy, '_source_sha256', side_effect=altered_digest):
            with self.assertRaisesRegex(ValueError, 'existing policy preserved'):
                policy.write_or_verify_alignment_policy(self.out, {}, self.preprocessing)
        self.assertEqual(path.read_bytes(), original)

    def test_resume_verifies_without_rewriting_and_rejects_policy_change(self):
        first = policy.write_or_verify_alignment_policy(self.out, {}, self.preprocessing)
        path = self.out / policy.POLICY_FILENAME
        original, modified = path.read_bytes(), path.stat().st_mtime_ns
        self.assertEqual(first, policy.write_or_verify_alignment_policy(self.out, {}, self.preprocessing))
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(path.stat().st_mtime_ns, modified)
        with self.assertRaises(ValueError):
            policy.write_or_verify_alignment_policy(self.out, {'max_nfev': 200}, self.preprocessing)
        self.assertEqual(path.read_bytes(), original)

    def test_corrupt_own_fingerprint_rejected_even_if_current_settings_match(self):
        policy.write_or_verify_alignment_policy(self.out, {}, self.preprocessing)
        path = self.out / policy.POLICY_FILENAME
        stored = json.loads(path.read_text())
        stored['fingerprint_sha256'] = '0' * 64
        path.write_text(json.dumps(stored))
        corrupted = path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'fingerprint is invalid'):
            policy.write_or_verify_alignment_policy(self.out, {}, self.preprocessing)
        self.assertEqual(path.read_bytes(), corrupted)

    def test_missing_implicit_default_change_cannot_silently_resume(self):
        policy.write_or_verify_alignment_policy(self.out, {}, self.preprocessing)
        path = self.out / policy.POLICY_FILENAME
        original = path.read_bytes()
        with patch.dict(global_geometry.DEFAULT_CONFIG, f_scale=.004):
            with self.assertRaises(ValueError):
                policy.write_or_verify_alignment_policy(self.out, {}, self.preprocessing)
        self.assertEqual(path.read_bytes(), original)

    def test_invalid_numeric_policy_rejected_without_creating_file(self):
        invalid = deepcopy(self.preprocessing)
        invalid['config']['clip_limit'] = float('nan')
        with self.assertRaises(ValueError):
            policy.write_or_verify_alignment_policy(self.out, {}, invalid)
        self.assertFalse((self.out / policy.POLICY_FILENAME).exists())


if __name__ == '__main__':
    unittest.main()
