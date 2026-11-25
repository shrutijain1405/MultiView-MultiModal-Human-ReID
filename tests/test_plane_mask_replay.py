import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from thermal_mosaic import plane_checkpoint
from thermal_mosaic.io import sha256


def fixture(root):
    run, cache, source = root / 'run', root / 'cache', root / 'sfm'
    run.mkdir()
    (cache / 'native').mkdir(parents=True)
    (source / 'masks').mkdir(parents=True)
    selection = {'variant': 'clahe', 'config': {'clip_limit': 2., 'tile_grid': [4, 4],
        'border_fraction': .05, 'box_padding_fraction': .05,
        'chroma_threshold': 10., 'chroma_padding_fraction': 0.}}
    selection_path = run / 'selected_preprocessing.json'
    selection_path.write_text(json.dumps(selection))
    boxes = {7: [[10., 8., 4., 3.]], 41: []}
    approved_hashes = {str(selection_path): sha256(selection_path)}
    records = []
    for fid, width, height in ((7, 32, 24), (41, 40, 32)):
        image = np.full((height, width, 3), 112, np.uint8)
        image[4:6, 20:23] = [0, 0, 255]
        native = cache / 'native' / f'frame_{fid:06d}.png'
        assert cv2.imwrite(str(native), image)
        expected = np.full((height, width), 255, np.uint8)
        expected[:2] = expected[-2:] = 0
        expected[:, :2] = expected[:, -2:] = 0
        expected[4:6, 20:23] = 0
        if fid == 7:
            expected[6:13, 8:16] = 0
        name = f'frame_{fid:012d}.png'
        mask = source / 'masks' / (name + '.png')
        assert cv2.imwrite(str(mask), expected)
        approved_hashes[str(native)] = sha256(native)
        records.append({'frame_id': fid, 'image_name': name, 'width': width, 'height': height,
                        'native_source': str(native), 'mask_sha256': sha256(mask)})
    hashes = dict(approved_hashes)
    for row in records:
        path = source / 'masks' / (row['image_name'] + '.png')
        hashes[str(path)] = sha256(path)
    inputs = {'source': source, 'run': run, 'cache': cache,
              'records': records, 'input_sha256': hashes}
    approved = {'run': run, 'native_cache': cache, 'preprocessing': selection,
                'boxes': boxes, 'input_sha256': approved_hashes,
                'nodes': [{'frame_id': row['frame_id']} for row in records]}
    return inputs, approved


def snapshot(root):
    return {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}


class PlaneMaskReplayTests(unittest.TestCase):
    def test_missing_approved_keyframe_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            inputs, approved = fixture(Path(folder))
            inputs['records'].pop()
            with patch('thermal_mosaic.sfm_baseline.inspect_sfm_inputs', return_value=approved):
                with self.assertRaisesRegex(ValueError, 'every approved keyframe'):
                    plane_checkpoint.verify_approved_masks(inputs)

    def test_exact_approved_border_box_and_chroma_masks_pass_without_source_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inputs, approved = fixture(root)
            before = snapshot(root)
            with patch('thermal_mosaic.sfm_baseline.inspect_sfm_inputs', return_value=approved) as inspect:
                result = plane_checkpoint.verify_approved_masks(inputs)
            inspect.assert_called_once_with(inputs['run'], inputs['cache'])
            self.assertTrue(result['verified'])
            self.assertEqual(result['mask_count'], 2)
            self.assertTrue(result['method'])
            self.assertEqual(before, snapshot(root))

    def test_changed_exported_mask_fails_even_after_record_and_input_hashes_are_updated(self):
        with tempfile.TemporaryDirectory() as folder:
            inputs, approved = fixture(Path(folder))
            row = inputs['records'][0]
            path = inputs['source'] / 'masks' / (row['image_name'] + '.png')
            altered = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            self.assertEqual(altered[9, 11], 0)
            altered[9, 11] = 255
            self.assertTrue(cv2.imwrite(str(path), altered))
            row['mask_sha256'] = sha256(path)
            inputs['input_sha256'][str(path)] = sha256(path)
            with patch('thermal_mosaic.sfm_baseline.inspect_sfm_inputs', return_value=approved):
                with self.assertRaisesRegex(ValueError, '(?i)mask|replay|approved'):
                    plane_checkpoint.verify_approved_masks(inputs)

    def test_conflicting_approved_input_identity_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            inputs, approved = fixture(Path(folder))
            path = next(iter(approved['input_sha256']))
            approved['input_sha256'][path] = '0' * 64
            with patch('thermal_mosaic.sfm_baseline.inspect_sfm_inputs', return_value=approved):
                with self.assertRaisesRegex(ValueError, '(?i)conflict|changed|identity'):
                    plane_checkpoint.verify_approved_masks(inputs)

    def test_new_approved_input_outside_frozen_identity_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            inputs, approved = fixture(Path(folder))
            path = inputs['run'] / 'approved_recipe.json'
            path.write_text('{"approved": true}\n')
            approved['input_sha256'][str(path)] = sha256(path)
            before = dict(inputs['input_sha256'])
            with patch('thermal_mosaic.sfm_baseline.inspect_sfm_inputs', return_value=approved):
                with self.assertRaisesRegex(ValueError, '(?i)frozen|identity'):
                    plane_checkpoint.verify_approved_masks(inputs)
            self.assertEqual(inputs['input_sha256'], before)

    def test_non_uint8_export_is_refused_even_if_values_and_hashes_are_consistent(self):
        with tempfile.TemporaryDirectory() as folder:
            inputs, approved = fixture(Path(folder))
            row = inputs['records'][1]
            path = inputs['source'] / 'masks' / (row['image_name'] + '.png')
            original = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            self.assertTrue(cv2.imwrite(str(path), original.astype(np.uint16)))
            row['mask_sha256'] = sha256(path)
            inputs['input_sha256'][str(path)] = sha256(path)
            with patch('thermal_mosaic.sfm_baseline.inspect_sfm_inputs', return_value=approved):
                with self.assertRaisesRegex(ValueError, '(?i)mask|uint8|replay'):
                    plane_checkpoint.verify_approved_masks(inputs)


if __name__ == '__main__':
    unittest.main()
