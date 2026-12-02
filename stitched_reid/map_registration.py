import cv2
import numpy as np


BLEND_B_WEIGHT = .35


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise ValueError(f'Expected an 8-bit raster: {path}')
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    if image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    if image.shape[2] != 4 or not np.any(image[..., 3] >= 128):
        raise ValueError(f'Expected a color or grayscale raster with visible pixels: {path}')
    return image


def extract(image, use_clahe):
    mask = np.uint8(image[..., 3] >= 128)
    distance = cv2.distanceTransform(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
                                    cv2.DIST_L2, 5)[1:-1, 1:-1]
    gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    if use_clahe:
        gray = cv2.createCLAHE(2.0, (16, 16)).apply(gray)
    detector = cv2.SIFT_create(nfeatures=10000, contrastThreshold=.012)
    points, descriptors = detector.detectAndCompute(gray, np.uint8(distance >= 12) * 255)
    keep = [i for i, key in enumerate(points)
            if distance[int(key.pt[1]), int(key.pt[0])] >= max(12, min(36, key.size * 2.5))]
    if not keep:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    xy = np.float32([points[i].pt for i in keep])
    roots = descriptors[keep]
    roots = np.sqrt(roots / np.maximum(roots.sum(axis=1, keepdims=True), 1e-6))
    return xy, roots


def mutual_matches(a, b, variant):
    a_xy, a_desc = extract(a, variant == 'clahe')
    b_xy, b_desc = extract(b, variant == 'clahe')
    if min(len(a_desc), len(b_desc)) < 2:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = {m.queryIdx: (m.trainIdx, m.distance / n.distance)
               for m, n in matcher.knnMatch(a_desc, b_desc, k=2) if n.distance > 0}
    matches = []
    for m, n in matcher.knnMatch(b_desc, a_desc, k=2):
        reverse = forward.get(m.trainIdx)
        if n.distance > 0 and reverse is not None and reverse[0] == m.queryIdx:
            ratio = max(reverse[1], m.distance / n.distance)
            if ratio <= .9:
                matches.append((ratio, a_xy[m.trainIdx], b_xy[m.queryIdx]))
    return matches


def deduplicate(matches):
    keys_a, keys_b, result = set(), set(), []
    for score, a, b in sorted(matches, key=lambda row: row[0]):
        ka = tuple(np.rint(a / 3).astype(int))
        kb = tuple(np.rint(b / 3).astype(int))
        if ka not in keys_a and kb not in keys_b:
            keys_a.add(ka)
            keys_b.add(kb)
            result.append((score, a, b))
    return result


def arrays(matches):
    a = np.array([row[1] for row in matches], dtype=np.float64).reshape(-1, 2)
    b = np.array([row[2] for row in matches], dtype=np.float64).reshape(-1, 2)
    return a, b


def transform(points, matrix):
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    return homogeneous[:, :2] / homogeneous[:, 2:]


def grid(points, cell_size):
    return np.floor(points / cell_size).astype(int)


def is_holdout(points, cell_size):
    cells = grid(points, cell_size)
    return (cells[:, 0] + 2 * cells[:, 1]) % 4 == 0


def corners(image):
    h, w = image.shape[:2]
    return np.array([[-.5, -.5], [w - .5, -.5], [w - .5, h - .5], [-.5, h - .5]])


def plausible(matrix, a, b):
    if matrix is None or not np.all(np.isfinite(matrix)) or abs(np.linalg.det(matrix)) < 1e-12:
        return False
    vertices = corners(b)
    z = vertices @ matrix[2, :2] + matrix[2, 2]
    if not (np.all(z > 1e-6) or np.all(z < -1e-6)):
        return False
    warped = transform(vertices, matrix)
    area = cv2.contourArea(warped.astype(np.float32), oriented=True)
    extent = np.ptp(np.vstack((warped, corners(a))), axis=0)
    return area > 0 and float(np.prod(extent)) <= 4 * (a.shape[0] * a.shape[1] + b.shape[0] * b.shape[1])


def errors(matrix, a, b):
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        result = np.linalg.norm(transform(b, matrix) - a, axis=1)
    return np.where(np.isfinite(result), result, np.inf)


def stats(error, mask):
    if not np.any(mask):
        return None, None
    return float(np.median(error[mask])), float(np.percentile(error[mask], 90))


def estimate(a, b):
    cell_size = max(a.shape[:2]) / 9
    tolerance = max(a.shape[:2]) * .003
    matches = {name: mutual_matches(a, b, name) for name in ('raw', 'clahe')}
    matches['combined'] = matches['raw'] + matches['clahe']
    reference = deduplicate([row for row in matches['combined'] if row[0] <= .80])
    ref_a, ref_b = arrays(reference)
    reserved = is_holdout(ref_a, cell_size)
    train_a, train_b = ref_a[~reserved], ref_b[~reserved]
    test_a, test_b = ref_a[reserved], ref_b[reserved]
    candidates = []
    for name, rows in matches.items():
        for ratio in (.80, .85, .90):
            px_a, px_b = arrays(deduplicate([row for row in rows if row[0] <= ratio]))
            keep = ~is_holdout(px_a, cell_size)
            if np.count_nonzero(keep) < 20:
                continue
            cv2.setRNGSeed(0)
            matrix, _ = cv2.findHomography(px_b[keep], px_a[keep], cv2.USAC_MAGSAC, tolerance,
                                           maxIters=20000, confidence=.999)
            if not plausible(matrix, a, b):
                continue
            train_error = errors(matrix, train_a, train_b)
            inliers = train_error <= tolerance
            if np.count_nonzero(inliers) < 20:
                continue
            cells = {tuple(x) for x in grid(train_a[inliers], cell_size)}
            hull_area = cv2.contourArea(cv2.convexHull(train_a[inliers].astype(np.float32)))
            median, p90 = stats(train_error, inliers)
            candidates.append((len(cells), int(inliers.sum()), -median, matrix,
                               {'feature_variant': name, 'fit_ratio': ratio, 'correspondence_count': len(train_a),
                                'hypothesis_correspondence_count': int(keep.sum()), 'inlier_count': int(inliers.sum()),
                                'support_cell_count': len(cells), 'support_hull_area_a_px2': float(hull_area),
                                'median_error_px': median, 'p90_error_px': p90}))
    if not candidates:
        raise ValueError('No well-supported homography was found in the training cells.')
    _, _, _, matrix, fit = max(candidates, key=lambda row: row[:3])
    test_error = errors(matrix, test_a, test_b)
    inlier_train = errors(matrix, train_a, train_b) <= tolerance
    inlier_test = test_error <= tolerance
    test_cells = {tuple(x) for x in grid(test_a[inlier_test], cell_size)}
    support = np.vstack((train_a[inlier_train], test_a[inlier_test]))
    support_hull = cv2.convexHull(support.astype(np.float32)).reshape(-1, 2)
    support_area = cv2.contourArea(support_hull)
    median, p90 = stats(test_error, inlier_test)
    finite_test_error = np.isfinite(test_error)
    median_all, p90_all = stats(test_error, finite_test_error)
    validation = {
        'method': 'Spatially held-out A grid cells; no held-out correspondence was used to select or fit the homography.',
        'cell_size_a_px': cell_size, 'threshold_a_px': tolerance,
        'evaluation_mutual_ratio': .80, 'holdout_correspondence_count': len(test_a),
        'holdout_inlier_count': int(inlier_test.sum()), 'held_out_cell_count': len(test_cells),
        'holdout_median_error_px': median, 'holdout_p90_error_px': p90,
        'all_holdout_finite_median_error_px': median_all, 'all_holdout_finite_p90_error_px': p90_all,
        'all_holdout_finite_count': int(np.count_nonzero(finite_test_error)),
        'support_polygon_a_map_pixels': (support_hull + .5).tolist(),
        'support_hull_area_a_px2': float(support_area),
    }
    if (inlier_test.sum() < max(10, .5 * len(test_a)) or len(test_cells) < 3
            or support_area < .02 * np.count_nonzero(a[..., 3] >= 128)):
        raise ValueError(f'Homography failed the spatial holdout gate: {validation}')
    return matrix, fit, validation, (train_a, train_b, inlier_train, test_a, test_b, inlier_test)


def warp(image, matrix, size):
    alpha = image[..., 3].astype(np.float32) / 255
    premultiplied = image[..., :3].astype(np.float32) * alpha[..., None]
    weight = cv2.warpPerspective(alpha, matrix, size)
    pixels = cv2.warpPerspective(premultiplied, matrix, size)
    pixels = np.uint8(np.clip(np.rint(pixels / np.maximum(weight[..., None], 1e-6)), 0, 255))
    valid = weight >= .5
    pixels[~valid] = 0
    return np.dstack((pixels, np.uint8(valid) * 255))


def exposure(a, b, common):
    a_luma = cv2.cvtColor(a, cv2.COLOR_BGRA2GRAY)[common][::5]
    b_luma = cv2.cvtColor(b, cv2.COLOR_BGRA2GRAY)[common][::5]
    if len(a_luma) < 1000:
        return 1., 0.
    qa = np.percentile(a_luma, [15, 50, 85])
    qb = np.percentile(b_luma, [15, 50, 85])
    gain = float(np.clip((qa[2] - qa[0]) / max(qb[2] - qb[0], 1), .5, 2.5))
    return gain, float(np.clip(qa[1] - gain * qb[1], -96, 96))


def compose(a, b, gain, offset):
    v_a = a[..., 3] > 0
    v_b = b[..., 3] > 0
    width = max(8., max(a.shape[:2]) / 80)
    interior_a = np.clip(cv2.distanceTransform(np.uint8(v_a), cv2.DIST_L2, 5) / width, 0, 1)
    interior_b = np.clip(cv2.distanceTransform(np.uint8(v_b), cv2.DIST_L2, 5) / width, 0, 1)
    a_weight = interior_a * (1 - BLEND_B_WEIGHT * interior_b)
    a_weight[v_a & ~v_b] = 1
    yuv = cv2.cvtColor(b[..., :3], cv2.COLOR_BGR2YCrCb)
    yuv[..., 0] = np.uint8(np.clip(np.rint(gain * yuv[..., 0] + offset), 0, 255))
    b_adjusted = cv2.cvtColor(yuv, cv2.COLOR_YCrCb2BGR)
    pixels = a[..., :3] * a_weight[..., None] + b_adjusted * (1 - a_weight[..., None])
    pixels[~(v_a | v_b)] = 0
    return np.dstack((np.uint8(np.rint(pixels)), np.uint8(v_a | v_b) * 255)), width


def map_pixels(matrix):
    shift = np.array([[1., 0., .5], [0., 1., .5], [0., 0., 1.]])
    return shift @ matrix @ np.linalg.inv(shift)


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Could not write {path}')
