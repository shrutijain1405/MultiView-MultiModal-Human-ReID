import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from thermal_mosaic import sfm_baseline as s
from thermal_mosaic.io import sha256, write_json

try:
    import pycolmap
except ImportError:
    pycolmap = None


def fixture(root):
    run, cache = root / 'run', root / 'cache'
    (run / 'reviews' / 'pre').mkdir(parents=True)
    (run / 'tracking' / 'selected').mkdir(parents=True)
    (cache / 'native').mkdir(parents=True)
    source = {'path': 'unavailable-source.mp4', 'size_bytes': 1234, 'mtime_ns': 1}
    frames, nodes, keyframes, hashes = [], [], [], {}
    for fid, (width, height) in enumerate(((128, 96), (160, 120), (128, 96)), 1):
        frame = {'frame_id': fid, 'width': width, 'height': height,
                 'timestamp_seconds': float(fid - 1), 'relative_seconds': float(fid - 1)}
        frames.append(frame)
        keyframe = {'frame_id': fid, 'timestamp_seconds': float(fid - 1), 'relative_seconds': float(fid - 1)}
        keyframes.append(keyframe)
        nodes.append({**keyframe, 'width': width, 'height': height})
        name = f'native/frame_{fid:06d}.png'
        cv2.imwrite(str(cache / name), np.full((height, width, 3), 100, dtype=np.uint8))
        hashes[name] = sha256(cache / name)
    mask_name = 'reviews/pre/mask_recipes.jsonl'
    (run / mask_name).write_text(json.dumps({'frame_id': 1, 'timestamp_seconds': 0.,
        'boxes_xywh': [[30, 20, 20, 20]]}) + '\n')
    write_json(run / 'frame_index.json', {'source_identity': source, 'time_base': '1/25',
        'width': 160, 'height': 120, 'frames': frames})
    write_json(run / 'selected_preprocessing.json', {'review': 'pre', 'variant': 'clahe',
        'config': {'clip_limit': 2., 'tile_grid': [8, 8], 'border_fraction': .005,
                   'box_padding_fraction': .0125, 'chroma_threshold': 32}})
    write_json(run / 'selected_tracking.json', {'review': 'selected', 'directory': 'tracking/selected'})
    write_json(run / 'tracking/selected/keyframes.json', keyframes)
    write_json(run / 'workflow.json', {'source': source, 'index': {'status': 'approved'},
        'reviews': {'pre': {'status': 'approved', 'directory': 'reviews/pre'}},
        'tracking_reviews': {'selected': {'status': 'approved', 'directory': 'tracking/selected'}}})
    names = ('selected_preprocessing.json', 'selected_tracking.json', 'frame_index.json',
             'tracking/selected/keyframes.json', mask_name)
    write_json(cache / 'config.json', {'source_identity': source,
        'approved_inputs_sha256': {name: sha256(run / name) for name in names}})
    write_json(cache / 'nodes.json', nodes)
    write_json(cache / 'decode.log.verification.json', {'status': 'verified', 'yielded_frame_count': 3})
    write_json(cache / 'prepared.json', {'status': 'prepared', 'count': 3, 'sha256': hashes,
        'decode_proof_sha256': sha256(cache / 'decode.log.verification.json')})
    vocab = root / 'vocab.bin'
    vocab.write_bytes(b'synthetic test vocabulary: never passed to a matcher')
    return SimpleNamespace(run=run, native_cache=cache, output=root / 'result', threads=2, vocab_tree=vocab)


class SfmPreparationTests(unittest.TestCase):
    def test_preflight_uses_exact_native_cache_and_all_approved_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            args = fixture(Path(folder))
            result = s.inspect_sfm_inputs(args.run, args.native_cache)
            self.assertEqual([n['frame_id'] for n in result['nodes']], [1, 2, 3])
            self.assertEqual(result['boxes'][1], [[30., 20., 20., 20.]])
            self.assertTrue(result['lineage']['verified'])
            self.assertFalse(args.output.exists())
            self.assertFalse(Path('unavailable-source.mp4').exists())

    def test_native_hash_and_approved_mask_tampering_fail_closed(self):
        for mode in ('native', 'mask'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                args = fixture(Path(folder))
                target = (args.native_cache / 'native/frame_000001.png' if mode == 'native'
                          else args.run / 'reviews/pre/mask_recipes.jsonl')
                target.write_bytes(target.read_bytes() + b'tampered')
                with self.assertRaisesRegex(ValueError, 'checksum|changed'):
                    s.inspect_sfm_inputs(args.run, args.native_cache)

    def test_extra_native_file_missing_keyframe_and_bad_dimensions_fail(self):
        for mode in ('extra', 'missing_node', 'dimensions'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                args = fixture(Path(folder))
                if mode == 'extra':
                    (args.native_cache / 'native/extra.png').write_bytes(b'bad')
                else:
                    nodes = json.loads((args.native_cache / 'nodes.json').read_text())
                    if mode == 'missing_node':
                        nodes.pop()
                    else:
                        nodes[0]['width'] += 1
                    write_json(args.native_cache / 'nodes.json', nodes)
                with self.assertRaises(ValueError):
                    s.inspect_sfm_inputs(args.run, args.native_cache)

    def test_json_safe_statistics_and_coverage(self):
        self.assertEqual(s._coverage([], 640, 512)['fraction'], 0.)
        self.assertEqual(s._coverage([[.5, .5], [639.5, 511.5]], 640, 512)['occupied_cells'], 2)
        stats = s._distribution([1., float('nan'), 3.])
        self.assertEqual((stats['count'], stats['finite_count'], stats['median']), (3, 2, 2.))
        json.dumps(s._jsonable({'x': np.array([float('nan'), 3.]), 'p': Path('test')}), allow_nan=False)


@unittest.skipIf(pycolmap is None, 'Optional pycolmap dependency is not installed')
class SfmRuntimeTests(unittest.TestCase):
    def test_frozen_cpu_native_shared_camera_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            args = fixture(Path(folder))
            nodes = s.inspect_sfm_inputs(args.run, args.native_cache)['nodes']
            options = s._options(pycolmap, nodes, args.output, args.vocab_tree, 2)
            frozen = s._snapshot_options(options)
            self.assertEqual(frozen['extraction']['max_image_size'], 160)
            self.assertEqual(frozen['extraction']['num_threads'], 2)
            self.assertFalse(frozen['extraction']['use_gpu'])
            self.assertEqual([g['frame_ids'] for g in frozen['camera_groups']], [[1, 3], [2]])
            self.assertEqual(frozen['camera_groups'][0]['initial_params'], [153.6, 64., 48., 0.])
            self.assertFalse(frozen['mapping']['ba_refine_principal_point'])
            self.assertTrue(frozen['mapping']['ba_refine_focal_length'])
            self.assertTrue(frozen['mapping']['ba_refine_extra_params'])
            self.assertTrue(frozen['pairing']['loop_detection'])
            self.assertFalse(frozen['pairing']['quadratic_overlap'])
            json.dumps(frozen, allow_nan=False)
            with self.assertRaises(ValueError):
                s._options(pycolmap, nodes, args.output, args.vocab_tree, True)

    def test_real_native_extraction_preserves_masks_and_zero_registration_is_a_result(self):
        with tempfile.TemporaryDirectory() as folder:
            args = fixture(Path(folder))
            original = {str(p): sha256(p) for p in args.native_cache.rglob('*') if p.is_file()}
            with patch.object(s, 'VOCAB_TREE_SHA256', sha256(args.vocab_tree)), \
                    patch.object(pycolmap, 'match_sequential') as match, \
                    patch.object(pycolmap, 'incremental_mapping', return_value={}) as mapper:
                result = s.run_sfm_baseline(args)
            self.assertEqual(result['status'], 'no_reconstruction')
            self.assertEqual(result['submitted_image_count'], 3)
            self.assertEqual(result['registered_unique_image_count'], 0)
            self.assertEqual(result['unregistered_frame_ids'], [1, 2, 3])
            self.assertEqual(match.call_count, 1)
            self.assertEqual(mapper.call_count, 1)
            records = json.loads((args.output / 'images.json').read_text())
            self.assertEqual([r['camera_id'] for r in records], [1, 2, 1])
            self.assertTrue(all(r['feature_count'] == 0 for r in records))
            mask = cv2.imread(str(args.output / 'masks/frame_000000000001.png.png'), cv2.IMREAD_GRAYSCALE)
            image = cv2.imread(str(args.output / 'images/frame_000000000001.png'), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(mask.shape, (96, 128))
            self.assertEqual(mask[25, 35], 0)
            self.assertGreater(image[25, 35], 0)
            self.assertEqual(original, {name: sha256(Path(name)) for name in original})
            json.dumps(result, allow_nan=False)

    def test_actual_synthetic_geometry_summary_has_correct_poses_and_no_double_count(self):
        pycolmap.set_random_seed(0)
        options = pycolmap.SyntheticDatasetOptions()
        options.num_rigs = 1
        options.num_frames_per_rig = 4
        options.num_points3D = 30
        reconstruction = pycolmap.synthesize_dataset(options)
        records = [{'image_name': image.name, 'frame_id': image_id,
                    'width': 1024, 'height': 768, 'relative_seconds': float(image_id)}
                   for image_id, image in reconstruction.images.items()]
        result = s.summarize_reconstructions({0: reconstruction, 1: reconstruction}, records,
                                             pycolmap.IncrementalPipelineOptions())
        self.assertEqual(result['registered_unique_image_count'], 4)
        self.assertEqual(result['registered_fraction'], 1.)
        self.assertEqual(result['unregistered_frame_ids'], [])
        self.assertEqual(len(result['models']), 2)
        model = result['models'][0]
        self.assertTrue(model['internally_consistent'])
        self.assertEqual(model['point3D_count'], 30)
        self.assertLess(model['fitted_reprojection_error_px']['max'], 1e-8)
        self.assertGreater(model['sampled_max_triangulation_angle_degrees']['median'], 0.)
        self.assertEqual(len(model['display_points']), 30)
        self.assertTrue(all(c['numerically_valid'] for c in model['cameras']))
        for frame in model['frames']:
            image = reconstruction.image(frame['image_id'])
            np.testing.assert_allclose(frame['projection_center'], image.projection_center())
            np.testing.assert_allclose(frame['cam_from_world'], image.cam_from_world().matrix())
        json.dumps(result, allow_nan=False)

    def test_textured_native_extraction_obeys_full_and_partial_masks(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / 'images').mkdir()
            (output / 'masks').mkdir()
            nodes, records = [], []
            rng = np.random.default_rng(4)
            texture = np.full((128, 160), 100, np.uint8)
            for _ in range(100):
                center = tuple(map(int, rng.integers([5, 5], [155, 123])))
                cv2.circle(texture, center, int(rng.integers(2, 6)), int(rng.integers(0, 255)), -1)
            for fid in (1, 2):
                name = f'frame_{fid:012d}.png'
                nodes.append({'frame_id': fid, 'width': 160, 'height': 128})
                records.append({'frame_id': fid, 'width': 160, 'height': 128, 'image_name': name})
                mask = np.zeros_like(texture)
                if fid == 2:
                    mask[:, 80:] = 255
                cv2.imwrite(str(output / 'images' / name), texture)
                cv2.imwrite(str(output / 'masks' / (name + '.png')), mask)
            options = s._options(pycolmap, nodes, output, output / 'unused-vocab', 2)
            database_path = s._extract(pycolmap, output, options, records)
            self.assertEqual([r['image_id'] for r in records], [1, 2])
            self.assertEqual(records[0]['feature_count'], 0)
            self.assertGreater(records[1]['feature_count'], 5)
            with pycolmap.Database.open(database_path) as database:
                points = database.read_keypoints(records[1]['image_id'])
                self.assertTrue(np.all(points[:, 0] >= 80))
                camera = database.read_camera(1)
                self.assertFalse(camera.has_prior_focal_length)
                np.testing.assert_allclose(camera.params, [192., 80., 64., 0.])

    def test_processing_exception_is_recorded_without_geometry_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            args = fixture(Path(folder))
            with patch.object(s, 'VOCAB_TREE_SHA256', sha256(args.vocab_tree)), \
                    patch.object(s, '_extract', side_effect=RuntimeError('synthetic extraction failure')) as extract:
                with self.assertRaisesRegex(RuntimeError, 'synthetic extraction failure'):
                    s.run_sfm_baseline(args)
            result = json.loads((args.output / 'summary.json').read_text())
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(result['failed_phase'], 'extract_colmap_features')
            self.assertEqual(extract.call_count, 1)
            self.assertFalse(result['changes_approval'])


if __name__ == '__main__':
    unittest.main()
