from argparse import Namespace
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from thermal_mosaic.io import sha256, write_json
from thermal_mosaic.plane_checkpoint import _digest, inspect_plane_inputs, load_sparse_models, plane_transfer_diagnostics, run_plane_checkpoint

try:
    import pycolmap
except ImportError:
    pycolmap = None


class PlaneCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.run = self.root / 'run'
        self.cache = self.root / 'native_cache'
        self.sfm = self.run / 'sfm' / 'baseline'
        for path in (self.run, self.cache / 'native', self.sfm / 'masks', self.sfm / 'sparse' / '0'):
            path.mkdir(parents=True, exist_ok=True)
        self.output = self.run / 'projection' / 'new'
        write_json(self.run / 'frame_index.json', {'frames': [1, 2, 3]})
        write_json(self.run / 'workflow.json', {'stage': 'approved_tracking'})
        records = []
        for fid in (1, 2, 3):
            native = self.cache / 'native' / f'frame_{fid:06d}.png'
            native.write_bytes(f'original-raster-{fid}'.encode())
            name = f'frame_{fid:012d}.png'
            mask = self.sfm / 'masks' / (name + '.png')
            mask.write_bytes(f'unchanged-mask-{fid}'.encode())
            records.append({'frame_id': fid, 'image_name': name, 'native_source': str(native),
                'source_sha256': sha256(native), 'mask_sha256': sha256(mask), 'relative_seconds': fid - 1,
                'width': 640, 'height': 512})
        self.records = records
        model = {'model_id': 0, 'path': 'sparse/0', 'registered_image_count': 3, 'point3D_count': 6,
            'frames': [{'frame_id': fid, 'image_id': fid, 'projection_center': [fid, 0, 5],
                        'camera_id': 1, 'cam_from_world': [[1, 0, 0, -fid], [0, -1, 0, 0], [0, 0, -1, 5]]}
                       for fid in (1, 2, 3)],
            'cameras': [{'camera_id': 1, 'model': 'SIMPLE_RADIAL', 'width': 640, 'height': 512,
                         'params': [700, 320, 256, 0]}]}
        write_json(self.sfm / 'images.json', records)
        write_json(self.sfm / 'models.json', {'models': [model]})
        (self.sfm / 'sparse' / '0' / 'model.bin').write_bytes(b'frozen sparse geometry')
        import thermal_mosaic.io
        source_file = Path(thermal_mosaic.io.__file__)
        policy = {'pycolmap_version': '4.2.1', 'input_sha256': {
            str(self.run / 'frame_index.json'): sha256(self.run / 'frame_index.json'),
            str(self.run / 'workflow.json'): sha256(self.run / 'workflow.json'),
            **{row['native_source']: row['source_sha256'] for row in records}},
            'algorithm_source_sha256': {str(source_file): sha256(source_file)}}
        policy['fingerprint_sha256'] = _digest(policy)
        write_json(self.sfm / 'policy.json', policy)
        write_json(self.sfm / 'summary.json', {'status': 'reconstructed', 'preservation': {'verified': True},
            'pycolmap_version': '4.2.1', 'policy_fingerprint_sha256': policy['fingerprint_sha256'],
            'model_count': 1, 'submitted_image_count': 3, 'registered_unique_image_count': 3,
            'unregistered_frame_ids': []})
        self.args = Namespace(sfm=self.sfm, run=self.run, native_cache=None, output=self.output, threads=1)

    def tearDown(self):
        self.temporary.cleanup()

    def loaded(self, inputs):
        return [{'model': inputs['data']['models.json']['models'][0],
            'points': np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0], [2, 1, 0]], dtype=float),
            'point_ids': np.arange(1, 7), 'track_lengths': np.array([3, 4, 5, 3, 2, 2]),
            'eligible': np.array([True, True, True, True, False, False]), 'observations': {1: {}, 2: {}, 3: {}}}]

    def invoke(self, fit=None, render=None):
        def default_fit(points, ids, centers):
            self.assertTrue((self.output / 'checkpoint_policy.json').is_file())
            self.assertEqual(ids.tolist(), [1, 2, 3, 4])
            return {'status': 'fitted', 'valid': True, 'reason': 'Synthetic runner-only fixture'}

        def default_render(model, plane, records, sfm_root, output):
            return {'status': 'unavailable', 'pairs': [], 'frame_coverage': []}

        def review(report, destination):
            target = destination / 'review.html'
            target.write_text('<html>Review fixture</html>')
            return target

        with patch('thermal_mosaic.plane_checkpoint.verify_approved_masks', return_value={
                'verified': True, 'mask_count': 3, 'method': 'Synthetic runner-only mask verification fixture.'}) as mask_mock, \
             patch('thermal_mosaic.plane_checkpoint.load_sparse_models', side_effect=self.loaded), \
             patch('thermal_mosaic.plane_geometry.fit_plane', side_effect=fit or default_fit) as fit_mock, \
             patch('thermal_mosaic.plane_render.render_model_preview', side_effect=render or default_render), \
             patch('thermal_mosaic.plane_review.write_provisional_plane_review', side_effect=review):
            value = run_plane_checkpoint(self.args)
            self.assertEqual(fit_mock.call_count, 1)
            self.assertEqual(mask_mock.call_count, 1)
            return value

    def test_freezes_before_one_fit_and_preserves_inputs_and_approval(self):
        before = {str(path): sha256(path) for root in (self.run, self.cache)
                  for path in root.rglob('*') if path.is_file()}
        result = self.invoke()
        self.assertEqual(result['status'], 'awaiting_review')
        self.assertFalse(result['changes_approval'])
        self.assertEqual(result['models'][0]['plane']['input_selection']['excluded_points'], 2)
        self.assertTrue((self.output / 'model_000' / 'geometry_input.npz').is_file())
        self.assertEqual(before, {name: sha256(Path(name)) for name in before})
        saved = json.loads((self.output / 'checkpoint_policy.json').read_text())
        self.assertEqual(saved['checkpoint']['external_retries'], 0)
        self.assertFalse(saved['checkpoint']['camera_updates'])

    def test_relocated_native_cache_and_pipeline_run_keep_hash_identity(self):
        moved_run, moved_cache = self.root / 'copied_run', self.root / 'copied_cache'
        shutil.copytree(self.run, moved_run)
        shutil.copytree(self.cache, moved_cache)
        found = inspect_plane_inputs(moved_run / 'sfm' / 'baseline', moved_run, moved_cache)
        self.assertEqual(len(found['records']), 3)
        self.assertTrue(all(Path(row['native_source']).is_relative_to(moved_cache) for row in found['records']))
        self.assertNotIn(str(self.run / 'workflow.json'), found['input_sha256'])

    def test_native_and_manifest_digest_cannot_override_frozen_policy_identity(self):
        policy_path = self.sfm / 'policy.json'
        policy_before = sha256(policy_path)
        native = Path(self.records[0]['native_source'])
        native.write_bytes(b'changed-raster-with-rewritten-manifest')
        records_path = self.sfm / 'images.json'
        records = json.loads(records_path.read_text())
        records[0]['source_sha256'] = sha256(native)
        write_json(records_path, records)
        with self.assertRaisesRegex(ValueError, 'Conflicting frozen content identities'):
            inspect_plane_inputs(self.sfm, self.run)
        self.assertEqual(sha256(policy_path), policy_before)
        self.assertFalse(self.output.exists())

    def test_originally_nested_native_cache_can_relocate_separately_from_run(self):
        nested_cache = self.run / 'nested_cache'
        shutil.move(self.cache, nested_cache)
        records_path = self.sfm / 'images.json'
        records = json.loads(records_path.read_text())
        for row in records:
            row['native_source'] = str(nested_cache / Path(row['native_source']).relative_to(self.cache))
        write_json(records_path, records)
        policy_path = self.sfm / 'policy.json'
        policy = json.loads(policy_path.read_text())
        policy['input_sha256'] = {
            str(nested_cache / Path(name).relative_to(self.cache))
            if Path(name).is_relative_to(self.cache) else name: digest
            for name, digest in policy['input_sha256'].items()}
        policy['fingerprint_sha256'] = _digest({key: value for key, value in policy.items()
                                               if key != 'fingerprint_sha256'})
        write_json(policy_path, policy)
        summary_path = self.sfm / 'summary.json'
        summary = json.loads(summary_path.read_text())
        summary['policy_fingerprint_sha256'] = policy['fingerprint_sha256']
        write_json(summary_path, summary)
        moved_run, moved_cache = self.root / 'relocated_run', self.root / 'relocated_cache'
        shutil.copytree(self.run, moved_run)
        shutil.move(moved_run / 'nested_cache', moved_cache)
        found = inspect_plane_inputs(moved_run / 'sfm' / 'baseline', moved_run, moved_cache)
        self.assertEqual(len(found['records']), 3)
        self.assertTrue(all(Path(row['native_source']).is_relative_to(moved_cache)
                            for row in found['records']))
        self.assertFalse(any(Path(name).is_relative_to(moved_run / 'nested_cache')
                             for name in found['input_sha256']))
        self.assertTrue(all(str(moved_cache / 'native' / f'frame_{fid:06d}.png')
                            in found['input_sha256'] for fid in (1, 2, 3)))
        self.assertFalse(self.output.exists())

    def test_native_corruption_rejected_before_output_creation(self):
        Path(self.records[1]['native_source']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Frozen evidence changed'):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_changed_policy_fingerprint_rejected_before_output(self):
        path = self.sfm / 'policy.json'
        value = json.loads(path.read_text())
        value['arbitrary_mutation'] = True
        write_json(path, value)
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_insufficient_plane_has_explicit_unavailable_review(self):
        def fit(points, ids, centers):
            return {'status': 'insufficient_geometry', 'valid': False, 'reason': 'Collinear fixture'}
        def render(*args):
            self.fail('An invalid plane must not enter the renderer.')
        result = self.invoke(fit=fit, render=render)
        self.assertEqual(result['models'][0]['render']['status'], 'unsupported_plane')
        self.assertIsNone(result['models'][0]['render']['canvas'])

    def test_output_cannot_overwrite_or_enter_input_tree(self):
        self.args.output = self.sfm / 'nested'
        with self.assertRaisesRegex(ValueError, 'new output'):
            self.invoke()
        self.args.output = self.output
        self.output.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'new output'):
            self.invoke()

    def test_camera_mutation_in_renderer_is_detected(self):
        def render(model, plane, records, sfm_root, output):
            model['cameras'][0]['params'][0] = 200
            return {'status': 'unavailable', 'pairs': []}
        with self.assertRaisesRegex(ValueError, 'mutated in memory'):
            self.invoke(render=render)
        self.assertEqual(json.loads((self.output / 'summary.json').read_text())['status'], 'failed')

    def test_workflow_mutation_during_render_fails_without_retry(self):
        def render(model, plane, records, sfm_root, output):
            write_json(self.run / 'workflow.json', {'changed': True})
            return {'status': 'unavailable', 'pairs': []}
        with self.assertRaisesRegex(ValueError, 'Frozen evidence changed'):
            self.invoke(render=render)
        self.assertEqual(json.loads((self.output / 'summary.json').read_text())['status'], 'failed')


@unittest.skipIf(pycolmap is None, 'Optional pycolmap dependency is not installed')
class FrozenSparseReaderTests(unittest.TestCase):
    def test_actual_sparse_file_poses_points_and_observations_are_preserved(self):
        from thermal_mosaic.sfm_baseline import summarize_reconstructions

        pycolmap.set_random_seed(0)
        options = pycolmap.SyntheticDatasetOptions()
        options.num_rigs = 1
        options.num_frames_per_rig = 4
        options.num_points3D = 30
        reconstruction = pycolmap.synthesize_dataset(options)
        records = [{'image_name': image.name, 'frame_id': image_id,
                    'width': 1024, 'height': 768, 'relative_seconds': float(image_id)}
                   for image_id, image in reconstruction.images.items()]
        saved = summarize_reconstructions({0: reconstruction}, records, pycolmap.IncrementalPipelineOptions())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / 'sparse' / '0'
            target.mkdir(parents=True)
            reconstruction.write(target)
            inputs = {'source': root, 'records': records, 'data': {'models.json': saved, 'summary.json': saved}}
            result = load_sparse_models(inputs)
            self.assertEqual(len(result), 1)
            self.assertEqual(len(result[0]['point_ids']), 30)
            self.assertEqual(int(result[0]['eligible'].sum()), 30)
            self.assertEqual(sum(len(points) for points in result[0]['observations'].values()), 120)
            for pid, xyz in zip(result[0]['point_ids'], result[0]['points']):
                np.testing.assert_array_equal(xyz, reconstruction.point3D(int(pid)).xyz)
            saved['models'][0]['frames'][0]['camera_id'] = 777
            with self.assertRaisesRegex(ValueError, 'calibration assignment'):
                load_sparse_models(inputs)


class PlaneTransferTests(unittest.TestCase):
    def test_known_planar_matches_and_off_plane_parallax(self):
        from thermal_mosaic.plane_geometry import project_world

        plane = {'valid': True, 'origin': [0, 0, 0], 'u': [1, 0, 0], 'v': [0, 1, 0], 'normal': [0, 0, 1]}
        camera = {'camera_id': 1, 'model': 'SIMPLE_RADIAL', 'width': 800, 'height': 600,
                  'params': [400, 400, 300, 0]}
        frames = [{'frame_id': fid, 'camera_id': 1,
                   'cam_from_world': [[1, 0, 0, -x], [0, -1, 0, 0], [0, 0, -1, 5]]}
                  for fid, x in ((1, 0), (2, 1))]
        xyz = np.array([[0, 0, 0], [1, 1, 0], [.3, .7, 1]])
        observations = {}
        for frame in frames:
            xy, valid = project_world(xyz, camera, frame['cam_from_world'])
            self.assertTrue(valid.all())
            observations[frame['frame_id']] = {index: point for index, point in enumerate(xy, 1)}
        result = plane_transfer_diagnostics({'frames': frames, 'cameras': [camera]}, plane, observations, [{'a': 1, 'b': 2}])[0]
        self.assertEqual((result['shared_landmarks'], result['valid_landmarks']), (3, 3))
        self.assertAlmostEqual(result['symmetric_transfer']['median_px'], 0, places=10)
        self.assertAlmostEqual(result['symmetric_transfer']['mean_px'], 20 / 3, places=10)
        self.assertAlmostEqual(result['symmetric_transfer']['p90_px'], 16, places=10)
        self.assertIn('not heldout', result['scope'])

    def test_absent_shared_observations_are_not_zero_error(self):
        plane = {'valid': True}
        camera = {'camera_id': 1}
        model = {'frames': [{'frame_id': 1, 'camera_id': 1}, {'frame_id': 2, 'camera_id': 1}], 'cameras': [camera]}
        result = plane_transfer_diagnostics(model, plane, {1: {}, 2: {}}, [{'a': 1, 'b': 2}])[0]
        self.assertEqual(result['shared_landmarks'], 0)
        self.assertIsNone(result['symmetric_transfer']['median_px'])


if __name__ == '__main__':
    unittest.main()
