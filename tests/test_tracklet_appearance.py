from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from thermal_mosaic.tracklet_appearance import SiftTrackletVerifier


def _pattern(seed):
    rng = np.random.default_rng(seed)
    image = np.zeros((176, 176), dtype=np.uint8)
    for _ in range(90):
        x, y = rng.integers(16, 160, size=2).tolist()
        radius = int(rng.integers(2, 9))
        shade = int(rng.integers(65, 255))
        cv2.circle(image, (x, y), radius, shade, -1)
    return image


class SiftTrackletVerifierTests(unittest.TestCase):
    def test_geometrically_similar_crops_pass_and_comparisons_are_cached(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            first, second = root / 'first.png', root / 'second.png'
            image = _pattern(42)
            transform = cv2.getRotationMatrix2D((88, 88), 13, 0.90)
            moved = cv2.warpAffine(image, transform, (176, 176))
            self.assertTrue(cv2.imwrite(str(first), image))
            self.assertTrue(cv2.imwrite(str(second), moved))

            verifier = SiftTrackletVerifier({'a': [first], 'b': [second]})
            self.assertFalse(verifier.features)
            result = verifier.compare('a', 'b')
            self.assertTrue(result['passed'], result)
            self.assertGreaterEqual(result['best']['inliers'], 6)
            self.assertEqual(result['passing_crop_pairs'], 1)
            self.assertIs(verifier.compare('b', 'a'), result)
            self.assertEqual(set(verifier.features), {first, second})

    def test_unrelated_and_untextured_crops_do_not_pass(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            first, second, blank = root / 'first.png', root / 'second.png', root / 'blank.png'
            self.assertTrue(cv2.imwrite(str(first), _pattern(21)))
            self.assertTrue(cv2.imwrite(str(second), _pattern(86)))
            self.assertTrue(cv2.imwrite(str(blank), np.zeros((40, 40), dtype=np.uint8)))
            verifier = SiftTrackletVerifier({'a': [first], 'b': [second], 'blank': [blank]})

            result = verifier.compare('a', 'b')
            self.assertFalse(result['passed'], result)
            result = verifier.compare('a', 'blank')
            self.assertFalse(result['passed'])
            self.assertEqual(result['reason'], 'insufficient_descriptors')
            result = verifier.compare('a', 'absent')
            self.assertFalse(result['passed'])
            self.assertEqual(result['reason'], 'no_crops')


if __name__ == '__main__':
    unittest.main()
