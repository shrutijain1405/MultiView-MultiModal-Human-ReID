import copy
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from thermal_mosaic import plane_render as r
from thermal_mosaic.io import sha256


def fixture(root, count=2, full_mask=False):
    native, sfm = root / 'native', root / 'sfm'
    native.mkdir()
    (sfm / 'masks').mkdir(parents=True)
    width, height, focal = 64, 48, 32.
    camera = {'camera_id': 1, 'model': 'SIMPLE_RADIAL', 'width': width, 'height': height, 'params': [focal, width / 2, height / 2, 0.]}
    plane = {'normal': [0., 0., 1.], 'offset': 0., 'origin': [0., 0., 0.], 'u': [1., 0., 0.], 'v': [0., 1., 0.], 'supported_bounds_uv': [-4., -3., 4., 3.]}
    yy, xx = np.indices((height, width))
    original = np.stack((xx, yy, np.full_like(xx, 100)), axis=2).astype(np.uint8)
    frames, records = [], []
    for fid in range(1, count + 1):
        name = f'frame_{fid:012d}.png'
        path = native / name
        image = original.copy()
        image[:, :, 2] = 100 + fid
        mask = np.full((height, width), 0 if full_mask else 255, np.uint8)
        cv2.imwrite(str(path), image)
        mask_path = sfm / 'masks' / (name + '.png')
        cv2.imwrite(str(mask_path), mask)
        records.append({'frame_id': fid, 'image_name': name, 'native_source': str(path), 'source_sha256': sha256(path), 'mask_sha256': sha256(mask_path)})
        frames.append({'frame_id': fid, 'camera_id': 1, 'relative_seconds': float(fid - 1), 'cam_from_world': [[1., 0., 0., 0.], [0., -1., 0., 0.], [0., 0., -1., 4.]], 'projection_center': [0., 0., 4.]})
    return {'model_id': 0, 'frames': frames, 'cameras': [camera]}, plane, records, sfm


class PlaneRenderTests(unittest.TestCase):
    def test_native_sampling_has_no_half_pixel_shift_no_clahe_and_deterministic_ties(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model, plane, records, sfm = fixture(root)
            before = copy.deepcopy((model, plane, records))
            result = r.render_model_preview(model, plane, records, sfm, root / 'render')
            image = cv2.imread(str(root / 'render/preview.png'), cv2.IMREAD_UNCHANGED)
            original = cv2.imread(records[0]['native_source'])
            np.testing.assert_array_equal(image[:, :, :3], original[::-1])
            np.testing.assert_array_equal(image[:, :, 3], 255)
            np.testing.assert_array_equal(np.load(root / 'render/source_frame_id.npy'), 1)
            np.testing.assert_array_equal(np.load(root / 'render/coverage.npy'), 2)
            self.assertEqual(result['canvas']['width'], 64)
            self.assertEqual(result['canvas']['height'], 48)
            self.assertAlmostEqual(result['canvas']['plane_units_per_pixel'], .125)
            self.assertEqual(before, (model, plane, records))
            self.assertEqual(result['pairs'][0]['overlap_fraction'], 1.)
            self.assertTrue(result['pair_selection']['selected_before_intensity_loading'])
            json.dumps(result, allow_nan=False)

    def test_source_choice_prefers_finer_geometry_without_using_colors(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model, plane, records, sfm = fixture(root)
            model['frames'][1]['cam_from_world'][2][3] = 2.
            model['frames'][1]['projection_center'] = [0., 0., 2.]
            result = r.render_model_preview(model, plane, records, sfm, root / 'render')
            sources = np.load(root / 'render/source_frame_id.npy')
            self.assertEqual(sources[sources.shape[0] // 2, sources.shape[1] // 2], 2)
            self.assertIn(1, np.unique(sources))
            self.assertEqual(len(result['frame_coverage']), 2)
            self.assertTrue(all(frame['selected_canvas_pixels'] > 0 for frame in result['frame_coverage']))

    def test_mask_holes_remain_transparent_and_source_count_is_exact(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model, plane, records, sfm = fixture(root)
            for record in records:
                path = sfm / 'masks' / (record['image_name'] + '.png')
                mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                mask[10:15, 20:25] = 0
                cv2.imwrite(str(path), mask)
                record['mask_sha256'] = sha256(path)
            r.render_model_preview(model, plane, records, sfm, root / 'render')
            image = cv2.imread(str(root / 'render/preview.png'), cv2.IMREAD_UNCHANGED)
            source = np.load(root / 'render/source_frame_id.npy')
            coverage = np.load(root / 'render/coverage.npy')
            np.testing.assert_array_equal(image[33:38, 20:25, 3], 0)
            np.testing.assert_array_equal(source[33:38, 20:25], 0)
            np.testing.assert_array_equal(coverage[33:38, 20:25], 0)
            self.assertEqual(np.count_nonzero(source == 0), 25)

    def test_full_mask_keeps_failure_coverage_and_no_overlap_examples(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model, plane, records, sfm = fixture(root, full_mask=True)
            result = r.render_model_preview(model, plane, records, sfm, root / 'render')
            self.assertEqual(result['status'], 'no_valid_masked_pixels')
            self.assertEqual(result['covered_pixel_count'], 0)
            self.assertTrue(all(f['valid_canvas_pixels'] == 0 for f in result['frame_coverage']))
            self.assertEqual(result['pairs'][0]['status'], 'no_valid_masked_overlap')
            self.assertTrue(all(f['status'] == 'no_valid_masked_canvas_pixels' for f in result['frame_coverage']))

    def test_interpolation_requires_all_native_mask_support_without_modifying_mask(self):
        with tempfile.TemporaryDirectory() as folder:
            model, plane, records, sfm = fixture(Path(folder), count=1)
            camera, frame = model['cameras'][0], model['frames'][0]
            image = np.full((48, 64, 3), 80, np.uint8)
            mask = np.full((48, 64), 255, np.uint8)
            mask[23, 31] = 0
            before = mask.copy()
            pixels, valid, xy = r._sample(np.array([[0., 0.], [.125, 0.]]), frame, camera, plane, image, mask)
            self.assertFalse(valid[0])
            self.assertTrue(valid[1])
            np.testing.assert_array_equal(mask, before)
            np.testing.assert_array_equal(pixels[1], [80, 80, 80])

    def test_pair_selection_deterministic_stratified_and_bounded(self):
        rows = [{'frame_id': idx + 1, 'bounds_uv': [idx / 100, 0., 10., 10.], 'native_plane_units_per_pixel': 1., 'relative_seconds': float(idx)} for idx in range(20)]
        pairs, metadata = r.select_overlap_pairs(rows)
        reversed_pairs, reversed_metadata = r.select_overlap_pairs(list(reversed(rows)))
        self.assertEqual(pairs, reversed_pairs)
        self.assertEqual(metadata, reversed_metadata)
        self.assertEqual(len(pairs), 12)
        self.assertEqual(metadata['candidate_count'], 190)
        self.assertEqual(len({(p['a'], p['b']) for p in pairs}), 12)
        self.assertIn((1, 20), {(p['a'], p['b']) for p in pairs})
        self.assertEqual({p['selection_reason'] for p in pairs}, {'local_temporal_overlap', 'long_temporal_return'})

    def test_long_video_pair_candidates_are_bounded_without_filtering_render_frames(self):
        rows = [{'frame_id': idx + 1, 'bounds_uv': [idx * 2., 0., idx * 2. + 1., 1.], 'native_plane_units_per_pixel': 1., 'relative_seconds': float(idx)} for idx in range(1500)]
        pairs, metadata = r.select_overlap_pairs(rows)
        self.assertEqual(pairs, [])
        self.assertEqual(metadata['eligible_frame_count'], 1500)
        self.assertEqual(metadata['retained_candidate_frame_count'], 1024)
        self.assertEqual(metadata['candidate_frame_ids'][0], 1)
        self.assertEqual(metadata['candidate_frame_ids'][-1], 1500)
        self.assertEqual(len(rows), 1500)

    def test_canvas_caps_and_never_finer_than_native_density(self):
        canvas = r._canvas([-10000., -20000., 10000., 20000.], .1, 4096, 12000000)
        self.assertLessEqual(max(canvas['width'], canvas['height']), 4096)
        self.assertLessEqual(canvas['width'] * canvas['height'], 12000000)
        self.assertGreaterEqual(canvas['plane_units_per_pixel'], .1)
        small = r._canvas([0., 0., 2., 2.], .2, 4096, 12000000)
        self.assertEqual(small['downsample_factor'], 1.)

    def test_source_hash_and_binary_mask_fail_closed(self):
        for kind in ('source', 'mask'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                model, plane, records, sfm = fixture(root, count=1)
                if kind == 'source':
                    path = Path(records[0]['native_source'])
                    path.write_bytes(path.read_bytes() + b'changed')
                else:
                    path = sfm / 'masks' / (records[0]['image_name'] + '.png')
                    cv2.imwrite(str(path), np.full((48, 64), 128, np.uint8))
                    records[0]['mask_sha256'] = sha256(path)
                with self.assertRaises(ValueError):
                    r.render_model_preview(model, plane, records, sfm, root / 'render')

    def test_large_projection_batch_avoids_opencv_flat_map_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            model, plane, records, sfm = fixture(Path(folder), count=1)
            frame, camera = model['frames'][0], model['cameras'][0]
            image = np.full((48, 64, 3), 80, np.uint8)
            mask = np.full((48, 64), 255, np.uint8)
            pixels, valid, _ = r._sample(np.zeros((50000, 2)), frame, camera, plane, image, mask)
            self.assertTrue(valid.all())
            self.assertEqual(pixels.shape, (50000, 3))

    def test_behind_camera_plane_has_no_invented_pixels_or_density(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model, plane, records, sfm = fixture(root, count=1)
            model['frames'][0]['cam_from_world'][2][3] = -4.
            model['frames'][0]['projection_center'] = [0., 0., -4.]
            result = r.render_model_preview(model, plane, records, sfm, root / 'render')
            self.assertEqual(result['status'], 'no_valid_plane_views')
            self.assertIsNone(result['canvas'])
            self.assertEqual(result['frame_coverage'][0]['valid_canvas_pixels'], 0)


if __name__ == '__main__':
    unittest.main()
