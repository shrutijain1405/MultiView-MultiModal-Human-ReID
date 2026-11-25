"""Preparation reuse checks with tiny metadata/files, without video decoding."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from thermal_mosaic import alignment


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AlignmentReuseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='alignment_reuse_test_')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source, self.out = self.root / 'source', self.root / 'fresh'
        self.source.mkdir()
        self.out.mkdir()
        self.config = {
            'seed': 17,
            'approved_inputs_sha256': {'frame_index.json': 'a' * 64, 'selected_tracking.json': 'b' * 64},
            'source_identity': {'path': '/unmounted/test/source.mp4', 'size_bytes': 321, 'mtime_ns': 123456},
            'matching_config': {'ransac_fraction': .003, 'max_median_error_fraction': .004},
            'max_nfev': 25,
            'max_points_per_edge': 64,
            'package_version': 'test-source-version',
        }
        self.destination_config = deepcopy(self.config)
        self.destination_config.update(max_nfev=200, max_points_per_edge=96,
                                       package_version='test-new-version')
        for directory in ('native', 'features', 'thumbnails', 'previews', 'pair_cache'):
            (self.source / directory).mkdir()
            (self.out / directory).mkdir()
        _write_json(self.source / 'config.json', self.config)
        _write_json(self.out / 'config.json', self.destination_config)
        hashes = {}
        for fid in (1, 11):
            for directory, extension in (('native', 'png'), ('features', 'npz')):
                name = f'{directory}/frame_{fid:06d}.{extension}'
                path = self.source / name
                path.write_bytes(f'Tiny opaque {directory} cache for frame {fid}\n'.encode())
                hashes[name] = _sha(path)
            (self.source / 'thumbnails' / f'frame_{fid:06d}.jpg').write_bytes(b'tiny thumbnail')
        for name in ('sift_1_11.json', 'temporal_1_11.json'):
            _write_json(self.source / 'pair_cache' / name,
                        {'diagnostic_pass': False, 'failure_reasons': ['tiny fixture']})
        _write_json(self.source / 'decode.log.verification.json', {
            'status': 'verified', 'sample_count': 2, 'yielded_frame_count': 2,
            'all_pts_match_index': True, 'source_time_base': '1/12800',
            'extraction_time_base': '1/12800', 'video_path': self.config['source_identity']['path'],
            'decoder_returncode': 0, 'decoder_running_after_cleanup': False,
            'verified_frames': [
                {'frame_id': 1, 'source_pts_ticks': 0, 'decoded_pts_ticks': 0,
                 'timestamp_seconds': 0., 'exact_timestamp_seconds': '0'},
                {'frame_id': 11, 'source_pts_ticks': 5120, 'decoded_pts_ticks': 5120,
                 'timestamp_seconds': .4, 'exact_timestamp_seconds': '2/5'},
            ],
        })
        (self.source / 'decode.log').write_text('Tiny recorded decoder log.\n')
        _write_json(self.source / 'prepared.json', {
            'status': 'prepared', 'count': 2, 'created_at': '2026-01-01T00:00:00+00:00',
            'sha256': hashes,
            'decode_proof_sha256': _sha(self.source / 'decode.log.verification.json'),
        })
        # Existing decisions/layouts must not become decisions for the new run.
        _write_json(self.source / 'solution.json', {'fixture': 'old geometry'})
        (self.source / 'previews' / 'old.jpg').write_bytes(b'old decision preview')

    def snapshot(self, directory):
        return {str(path.relative_to(directory)): path.read_bytes()
                for path in directory.rglob('*') if path.is_file()}

    def reuse(self, config=None):
        return alignment.reuse_preparation(self.source, self.out,
                                            self.destination_config if config is None else config)

    def assert_no_cache_copies(self):
        self.assertEqual(self.snapshot(self.out), {'config.json': (self.out / 'config.json').read_bytes()})

    def alter_prepared(self, fn):
        path = self.source / 'prepared.json'
        prepared = json.loads(path.read_text())
        fn(prepared)
        _write_json(path, prepared)

    def test_reuses_measurements_with_new_solver_settings_and_package_version(self):
        before = self.snapshot(self.source)
        destination_config = (self.out / 'config.json').read_bytes()
        self.reuse()
        self.assertEqual(self.snapshot(self.source), before)
        self.assertEqual((self.out / 'config.json').read_bytes(), destination_config)
        names = [name for name in before if name.startswith(('native/', 'features/', 'thumbnails/', 'pair_cache/'))]
        names += ['prepared.json', 'decode.log.verification.json', 'decode.log']
        for name in names:
            with self.subTest(name=name):
                source, destination = self.source / name, self.out / name
                self.assertTrue(destination.is_file())
                self.assertFalse(destination.is_symlink())
                self.assertEqual(destination.read_bytes(), before[name])
                self.assertFalse(source.samefile(destination), 'Cache reuse must copy, not hardlink.')
        provenance = json.loads((self.out / 'cache_reuse.json').read_text())
        self.assertEqual(provenance['source_directory'], str(self.source.resolve()))
        self.assertEqual(provenance['source_config_sha256'], _sha(self.source / 'config.json'))
        self.assertEqual(provenance['source_prepared_sha256'], _sha(self.source / 'prepared.json'))
        self.assertEqual(provenance['copied_sha256'],
                         {name: hashlib.sha256(before[name]).hexdigest() for name in names})
        self.assertFalse((self.out / 'solution.json').exists())
        self.assertEqual(list((self.out / 'previews').iterdir()), [])
        copied = self.out / 'native/frame_000001.png'
        copied.write_bytes(b'changed independent destination')
        self.assertEqual(self.snapshot(self.source), before)

    def test_decoder_text_log_is_optional(self):
        (self.source / 'decode.log').unlink()
        self.reuse()
        self.assertFalse((self.out / 'decode.log').exists())
        self.assertTrue((self.out / 'decode.log.verification.json').is_file())

    def test_provenance_mismatch_refuses_before_copying(self):
        changes = {
            'seed': 18,
            'approved_inputs_sha256': {'frame_index.json': 'c' * 64, 'selected_tracking.json': 'b' * 64},
            'source_identity': {**self.config['source_identity'], 'size_bytes': 999},
            'matching_config': {**self.config['matching_config'], 'ransac_fraction': .01},
        }
        for field, value in changes.items():
            with self.subTest(field=field):
                config = deepcopy(self.destination_config)
                config[field] = value
                before = self.snapshot(self.source)
                with self.assertRaises(ValueError):
                    self.reuse(config)
                self.assert_no_cache_copies()
                self.assertEqual(self.snapshot(self.source), before)

    def test_corrupted_prepared_cache_refuses_before_copying(self):
        (self.source / 'features/frame_000011.npz').write_bytes(b'corrupted after preparation')
        before = self.snapshot(self.source)
        with self.assertRaises(ValueError):
            self.reuse()
        self.assert_no_cache_copies()
        self.assertEqual(self.snapshot(self.source), before)

    def test_corrupted_decode_proof_refuses_before_copying(self):
        path = self.source / 'decode.log.verification.json'
        path.write_text(path.read_text() + '\n')
        with self.assertRaises(ValueError):
            self.reuse()
        self.assert_no_cache_copies()

    def test_unmanifested_preparation_file_refuses_before_copying(self):
        self.alter_prepared(lambda p: p['sha256'].pop('features/frame_000011.npz'))
        (self.source / 'features/frame_000011.npz').write_bytes(b'unverified changed feature cache')
        with self.assertRaises(ValueError):
            self.reuse()
        self.assert_no_cache_copies()

    def test_prepared_count_must_match_native_and_feature_files(self):
        self.alter_prepared(lambda p: p.update(count=3))
        with self.assertRaises(ValueError):
            self.reuse()
        self.assert_no_cache_copies()

    def test_native_and_feature_files_must_describe_same_frames(self):
        previous = 'features/frame_000011.npz'
        changed = 'features/frame_000012.npz'
        (self.source / previous).rename(self.source / changed)
        self.alter_prepared(lambda p: p['sha256'].update({changed: p['sha256'].pop(previous)}))
        with self.assertRaises(ValueError):
            self.reuse()
        self.assert_no_cache_copies()

    def test_unsafe_manifest_entries_refuse_before_copying(self):
        external = self.root / 'outside.npz'
        external.write_bytes(b'outside prepared cache')
        original = (self.source / 'prepared.json').read_bytes()
        entries = ('../outside.npz', str(external.resolve()), 'features/../../outside.npz',
                   'config.json', 'features/../config.json')
        for name in entries:
            with self.subTest(name=name):
                (self.source / 'prepared.json').write_bytes(original)
                target = self.source / name
                self.alter_prepared(lambda p: p['sha256'].update({name: _sha(target)}))
                before = self.snapshot(self.source)
                with self.assertRaises(ValueError):
                    self.reuse()
                self.assert_no_cache_copies()
                self.assertEqual(self.snapshot(self.source), before)

    def test_symlink_manifest_cache_refuses(self):
        external = self.root / 'outside.npz'
        external.write_bytes(b'outside feature cache')
        path = self.source / 'features/frame_000001.npz'
        path.unlink()
        path.symlink_to(external)
        self.alter_prepared(lambda p: p['sha256'].update({'features/frame_000001.npz': _sha(path)}))
        with self.assertRaises(ValueError):
            self.reuse()
        self.assert_no_cache_copies()


if __name__ == '__main__':
    unittest.main()
