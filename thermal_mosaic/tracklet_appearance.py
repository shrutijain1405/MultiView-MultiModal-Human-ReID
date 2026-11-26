from dataclasses import dataclass
from math import hypot
from pathlib import Path

import cv2
import numpy as np


LOWE_RATIO = 0.75
MAX_FEATURES = 256
MIN_CROP_SIDE = 8
MIN_INLIERS = 6
MIN_INLIER_FRACTION = 0.60
MAX_ERROR_FRACTION = 0.03
MIN_HULL_FRACTION = 0.01

SIFT_VERIFICATION_POLICY = {
    'image': 'Native grayscale casualty crops',
    'features': 'OpenCV SIFT',
    'maximum_features_per_crop': MAX_FEATURES,
    'minimum_native_crop_side_px': MIN_CROP_SIDE,
    'descriptor_match': 'Reciprocal two-nearest-neighbor Lowe ratio with L2 distance',
    'lowe_ratio': LOWE_RATIO,
    'geometry': 'RANSAC similarity transform with symmetric inlier testing',
    'maximum_error_crop_diagonal_fraction': MAX_ERROR_FRACTION,
    'minimum_unique_inliers': MIN_INLIERS,
    'minimum_inlier_fraction': MIN_INLIER_FRACTION,
    'minimum_inlier_hull_crop_area_fraction': MIN_HULL_FRACTION,
    'tracklet_pair_rule': 'At least one sampled crop pair passes descriptor and geometric verification.',
}


@dataclass(frozen=True)
class _CropFeatures:
    points: np.ndarray
    descriptors: np.ndarray
    area: float


def _ratio_matches(matcher, first, second):
    matches = {}
    for neighbors in matcher.knnMatch(first, second, k=2):
        if len(neighbors) == 2:
            closest, next_closest = neighbors
            if closest.distance < LOWE_RATIO * next_closest.distance:
                matches[closest.queryIdx] = (closest.trainIdx, closest.distance / next_closest.distance)
    return matches


def _matched_points(matcher, first, second):
    forward = _ratio_matches(matcher, first.descriptors, second.descriptors)
    reverse = _ratio_matches(matcher, second.descriptors, first.descriptors)
    candidates = [(max(ratio, reverse[j][1]), i, j) for i, (j, ratio) in forward.items()
                  if j in reverse and reverse[j][0] == i]
    unique_first, unique_second = set(), set()
    first_points, second_points = [], []
    for _, i, j in sorted(candidates):
        a, b = tuple(first.points[i]), tuple(second.points[j])
        if a in unique_first or b in unique_second:
            continue
        unique_first.add(a)
        unique_second.add(b)
        first_points.append(a)
        second_points.append(b)
    return np.asarray(first_points, dtype=np.float32), np.asarray(second_points, dtype=np.float32)


def _transform(points, matrix):
    return points @ matrix[:, :2].T + matrix[:, 2]


def _hull_fraction(points, area):
    if len(points) < 3:
        return 0.0
    return cv2.contourArea(cv2.convexHull(points)) / area


class SiftTrackletVerifier:
    def __init__(self, crops_by_tracklet):
        self.crops = {tracklet: tuple(dict.fromkeys(Path(path) for path in paths))
                      for tracklet, paths in crops_by_tracklet.items()}
        self.sift = cv2.SIFT_create(nfeatures=MAX_FEATURES)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.features = {}
        self.comparisons = {}

    def _features(self, path):
        if path not in self.features:
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None:
                raise ValueError(f'Could not read tracklet crop: {path}')
            height, width = image.shape
            features = None
            if min(width, height) >= MIN_CROP_SIDE:
                keypoints, descriptors = self.sift.detectAndCompute(image, None)
                if descriptors is not None:
                    diagonal = hypot(width, height)
                    points = np.asarray([keypoint.pt for keypoint in keypoints[:MAX_FEATURES]], dtype=np.float32)
                    features = _CropFeatures(points / diagonal, descriptors[:MAX_FEATURES], width * height / diagonal ** 2)
            self.features[path] = features
        return self.features[path]

    def _compare_crops(self, left, right):
        first, second = self._features(left), self._features(right)
        result = {'left_crop': str(left), 'right_crop': str(right),
                  'left_features': len(first.points) if first is not None else 0,
                  'right_features': len(second.points) if second is not None else 0,
                  'mutual_matches': 0, 'inliers': 0, 'inlier_fraction': 0.0,
                  'left_inlier_hull_fraction': 0.0, 'right_inlier_hull_fraction': 0.0,
                  'passed': False, 'reason': 'insufficient_descriptors'}
        if min(result['left_features'], result['right_features']) < MIN_INLIERS:
            return result
        a, b = _matched_points(self.matcher, first, second)
        result.update(mutual_matches=len(a), reason='insufficient_mutual_matches')
        if len(a) < MIN_INLIERS:
            return result
        matrix, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=MAX_ERROR_FRACTION)
        result['reason'] = 'similarity_fit_failed'
        if matrix is None or not np.isfinite(matrix).all() or np.linalg.det(matrix[:, :2]) <= np.finfo(float).eps:
            return result
        reverse = cv2.invertAffineTransform(matrix)
        forward_errors = np.linalg.norm(_transform(a, matrix) - b, axis=1)
        reverse_errors = np.linalg.norm(_transform(b, reverse) - a, axis=1)
        inliers = np.maximum(forward_errors, reverse_errors) <= MAX_ERROR_FRACTION
        count = int(np.count_nonzero(inliers))
        fraction = count / len(a)
        result.update(inliers=count, inlier_fraction=fraction, reason='insufficient_geometric_inliers')
        if count < MIN_INLIERS or fraction < MIN_INLIER_FRACTION:
            return result
        left_hull = _hull_fraction(a[inliers], first.area)
        right_hull = _hull_fraction(b[inliers], second.area)
        result.update(left_inlier_hull_fraction=left_hull, right_inlier_hull_fraction=right_hull,
                      reason='insufficient_spatial_support')
        if min(left_hull, right_hull) >= MIN_HULL_FRACTION:
            result.update(passed=True, reason='geometrically_verified')
        return result

    def compare(self, left_id, right_id):
        if left_id == right_id:
            raise ValueError('SIFT tracklet verification requires two different tracklets.')
        pair = tuple(sorted((left_id, right_id)))
        if pair not in self.comparisons:
            left, right = pair
            results = [self._compare_crops(a, b) for a in self.crops.get(left, ()) for b in self.crops.get(right, ())]
            best = max(results, key=lambda item: (item['passed'], item['inliers'], item['inlier_fraction'],
                                                  item['mutual_matches'], min(item['left_features'], item['right_features'])),
                       default=None)
            self.comparisons[pair] = {
                'tracklet_ids': list(pair), 'passed': bool(best and best['passed']),
                'reason': best['reason'] if best is not None else 'no_crops',
                'compared_crop_pairs': len(results),
                'passing_crop_pairs': sum(item['passed'] for item in results),
                'best': best,
            }
        return self.comparisons[pair]
