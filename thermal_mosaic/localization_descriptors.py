from collections import OrderedDict
from contextlib import closing
from pathlib import Path
import sqlite3
import threading

import cv2
import numpy as np

from .sfm_baseline import _runtime


DESCRIPTOR_POLICY = {
    'name': 'fixed_colmap_sift_mutual_ratio_v1',
    'ratio_limit': 0.8,
    'l2_distance_limit': 0.7,
    'maximum_anchors': 4,
    'database_cache_images': 32,
    'database_cache_bytes': 32 * 1024 * 1024,
    'descriptor_columns': 128,
    'mask_sample': 'Center lookup at floor(COLMAP xy).',
    'descriptor_space': 'L2 unit-normalized CPU COLMAP SIFT with the frozen extraction options.',
}


def _empty():
    return {'xy': np.empty((0, 2)), 'xyz': np.empty((0, 3)),
            'point_ids': np.empty(0, dtype=np.int64), 'scores': np.empty(0)}


def _normalized(descriptors):
    rows = np.ascontiguousarray(descriptors, dtype=np.float32)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError('COLMAP SIFT descriptors must be finite and nonzero.')
    return rows / norms


def _ratio_choices(matcher, source, target):
    choices = {}
    for pair in matcher.knnMatch(source, target, k=2):
        if len(pair) == 2:
            best, second = pair
            if (best.distance <= DESCRIPTOR_POLICY['l2_distance_limit']
                    and best.distance < DESCRIPTOR_POLICY['ratio_limit'] * second.distance):
                choices[best.queryIdx] = (best.trainIdx, best.distance / second.distance, best.distance)
    return choices


class DescriptorFallback:
    def __init__(self, database_path, extraction_options):
        self._pycolmap = _runtime()
        if extraction_options['type'] != 'SIFT' or extraction_options['use_gpu']:
            raise ValueError('Descriptor fallback requires the archived CPU COLMAP SIFT settings.')
        opts = self._pycolmap.FeatureExtractionOptions()
        opts.max_image_size = extraction_options['max_image_size']
        opts.num_threads = 1
        opts.use_gpu = False
        for name, value in extraction_options['sift'].items():
            if name == 'normalization':
                value = getattr(self._pycolmap.Normalization, value)
            setattr(opts.sift, name, value)
        if not opts.check() or not opts.sift.check():
            raise ValueError('Invalid archived descriptor extraction settings.')
        path = Path(database_path).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError('Descriptor fallback requires a regular COLMAP database file.')
        wal = path.with_name(path.name + '-wal')
        if wal.exists() and wal.stat().st_size:
            raise ValueError('The frozen COLMAP database has uncommitted WAL contents.')
        self._uri = path.as_uri() + '?mode=ro&immutable=1'
        self._options = opts
        self._worker = threading.local()
        self._cache = OrderedDict()
        self._cache_bytes = 0
        self._cache_lock = threading.Lock()

    def _source(self, image_id):
        with self._cache_lock:
            if image_id in self._cache:
                self._cache.move_to_end(image_id)
                return self._cache[image_id]
        with closing(sqlite3.connect(self._uri, uri=True)) as database:
            row = database.execute(
                'SELECT d.type, d.rows, d.cols, d.data, k.rows, k.cols, k.data '
                'FROM descriptors d JOIN keypoints k USING (image_id) WHERE image_id = ?',
                (image_id,)).fetchone()
        if row is None:
            raise ValueError(f'Missing COLMAP descriptors or keypoints for reference image {image_id}.')
        kind, count, columns, descriptor_data, keypoint_count, keypoint_columns, keypoint_data = row
        if (kind != self._pycolmap.FeatureExtractorType.SIFT.value
                or columns != DESCRIPTOR_POLICY['descriptor_columns'] or keypoint_columns not in (2, 4, 6)
                or count != keypoint_count or count < 1 or descriptor_data is None or keypoint_data is None
                or len(descriptor_data) != count * columns or len(keypoint_data) != count * keypoint_columns * 4):
            raise ValueError(f'Invalid COLMAP descriptor or keypoint layout for reference image {image_id}.')
        descriptors = np.frombuffer(descriptor_data, dtype=np.uint8).reshape(count, columns)
        coords = np.frombuffer(keypoint_data, dtype='<f4').reshape(count, keypoint_columns)[:, :2]
        size = len(descriptor_data) + len(keypoint_data)
        if size <= DESCRIPTOR_POLICY['database_cache_bytes']:
            with self._cache_lock:
                if image_id not in self._cache:
                    self._cache[image_id] = (descriptors, coords)
                    self._cache_bytes += size
                self._cache.move_to_end(image_id)
                while (self._cache_bytes > DESCRIPTOR_POLICY['database_cache_bytes']
                       or len(self._cache) > DESCRIPTOR_POLICY['database_cache_images']):
                    _, (old_descriptors, old_coords) = self._cache.popitem(last=False)
                    self._cache_bytes -= old_descriptors.nbytes + old_coords.shape[0] * old_coords.strides[0]
        return descriptors, coords

    def _query(self, prepared):
        gray, mask = prepared['matching'], prepared['valid_mask']
        if (gray.dtype != np.uint8 or gray.ndim != 2 or mask.shape != gray.shape or mask.dtype != np.uint8
                or not 1 <= max(gray.shape) <= self._options.max_image_size or min(gray.shape) < 2):
            raise ValueError('Descriptor fallback needs a native grayscale uint8 matching raster and mask.')
        if not hasattr(self._worker, 'extractor'):
            self._worker.extractor = self._pycolmap.Sift(self._options, self._pycolmap.Device.cpu)
        positions, descriptors = self._worker.extractor.extract(np.ascontiguousarray(gray))
        xy = np.asarray(positions[:, :2], dtype=np.float64)
        valid = np.flatnonzero(np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1) & (xy < gray.shape[::-1]).all(axis=1))
        x, y = np.floor(xy[valid]).astype(np.int64).T
        keep = valid[mask[y, x] != 0]
        return xy[keep], _normalized(descriptors[keep])

    def _match(self, anchor, query_xy, query_descriptors, matcher):
        ids = np.asarray(anchor['point_ids'])
        indices = np.asarray(anchor['feature_indices'])
        xy = np.asarray(anchor['xy'], dtype=float)
        xyz = np.asarray(anchor['xyz'], dtype=float)
        count = len(ids)
        if (ids.shape != (count,) or not np.issubdtype(ids.dtype, np.integer)
                or indices.shape != (count,) or not np.issubdtype(indices.dtype, np.integer)
                or len(np.unique(ids)) != count or len(np.unique(indices)) != count
                or xy.shape != (count, 2) or xyz.shape != (count, 3)):
            raise ValueError('Reference landmarks and database feature indices must align one to one.')
        if count < 2:
            return _empty()
        descriptors, positions = self._source(int(anchor['image_id']))
        if (np.any(indices < 0) or np.any(indices >= len(descriptors))
                or not np.array_equal(xy, positions[indices])):
            raise ValueError('Reference landmarks do not align with the frozen database feature rows.')
        reference = _normalized(descriptors[indices])
        forward = _ratio_choices(matcher, query_descriptors, reference)
        reverse = _ratio_choices(matcher, reference, query_descriptors)
        pairs = [(max(score, reverse[landmark][1]), distance, int(ids[landmark]), query, landmark)
                 for query, (landmark, score, distance) in forward.items()
                 if landmark in reverse and reverse[landmark][0] == query]
        matched_xy, matched_xyz, matched_ids, scores, seen = [], [], [], [], set()
        for score, _, point_id, query, landmark in sorted(pairs):
            coordinate = tuple(query_xy[query])
            if coordinate in seen:
                continue
            seen.add(coordinate)
            matched_xy.append(coordinate)
            matched_xyz.append(xyz[landmark])
            matched_ids.append(point_id)
            scores.append(score)
        return {'xy': np.asarray(matched_xy, dtype=float).reshape(-1, 2),
                'xyz': np.asarray(matched_xyz, dtype=float).reshape(-1, 3),
                'point_ids': np.asarray(matched_ids, dtype=np.int64), 'scores': np.asarray(scores, dtype=float)}

    def __call__(self, prepared, anchor_keyframes):
        anchors = list(anchor_keyframes)
        if len(anchors) > DESCRIPTOR_POLICY['maximum_anchors']:
            raise ValueError('Descriptor fallback accepts at most four reference images per query.')
        if not anchors:
            return []
        xy, descriptors = self._query(prepared)
        if len(xy) < 2:
            return [_empty() for _ in anchors]
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        return [self._match(anchor, xy, descriptors, matcher) for anchor in anchors]
