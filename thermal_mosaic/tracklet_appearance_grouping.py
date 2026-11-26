from collections import defaultdict
from heapq import heappop, heappush
from itertools import combinations, count, product
from math import isfinite


def _pair(left, right):
    return (left, right) if left < right else (right, left)


def _base_partition(baseline, tracklet_ids, spatial_edges):
    indices = {tracklet_id: index for index, tracklet_id in enumerate(tracklet_ids)}
    assignments = {}
    clusters = {}
    group_ids = set()
    for group in baseline['groups']:
        group_id = group['group_id']
        ids = group['tracklet_ids']
        if (not ids or group_id in group_ids or len(set(ids)) != len(ids)
                or any(tracklet_id not in indices or tracklet_id in assignments for tracklet_id in ids)):
            raise ValueError('Baseline groups must partition the indexed tracklets with unique group IDs.')
        members = tuple(sorted(indices[tracklet_id] for tracklet_id in ids))
        if any(pair not in spatial_edges for pair in combinations(members, 2)):
            raise ValueError('Every within-group baseline pair must meet the spatial cutoff.')
        group_ids.add(group_id)
        clusters[len(clusters)] = members
        assignments.update((tracklet_id, group_id) for tracklet_id in ids)
    if assignments != baseline['membership'] or assignments.keys() != indices.keys():
        raise ValueError('Baseline group membership disagrees with the indexed tracklet roster.')
    return clusters, assignments


def _candidate_support(clusters, spatial_edges):
    owners = {index: cluster for cluster, members in clusters.items() for index in members}
    support = defaultdict(dict)
    for (i, j), distance in spatial_edges.items():
        left, right = owners[i], owners[j]
        if left != right:
            closest = min(support[left].get(right, float('inf')), distance)
            support[left][right] = support[right][left] = closest
    return support


def _allowed_merge(first, second, spatial_edges, verify):
    for left, right in product(first, second):
        pair = _pair(left, right)
        if pair not in spatial_edges and not verify(pair):
            return False, pair
    return True, None


def _merge_candidates(clusters, spatial_edges, verify, audit):
    support = _candidate_support(clusters, spatial_edges)
    serial = count(len(clusters))
    queue = []

    def propose(left, right, distance):
        left, right = sorted((left, right), key=lambda cluster: clusters[cluster][0])
        heappush(queue, (distance, clusters[left][0], clusters[right][0], left, right))

    for left, neighbors in support.items():
        for right, distance in neighbors.items():
            if left < right:
                propose(left, right, distance)

    while queue:
        distance, _, _, left, right = heappop(queue)
        if left not in clusters or right not in clusters:
            continue
        first, second = clusters[left], clusters[right]
        accepted, blocker = _allowed_merge(first, second, spatial_edges, verify)
        audit(first, second, distance, accepted, blocker)
        if not accepted:
            continue

        merged = next(serial)
        clusters[merged] = tuple(sorted(clusters.pop(left) + clusters.pop(right)))
        near_left, near_right = support.pop(left), support.pop(right)
        for neighbor in (near_left.keys() | near_right.keys()) - {left, right}:
            adjacent = support[neighbor]
            closest = min(adjacent.pop(left, float('inf')), adjacent.pop(right, float('inf')))
            support[merged][neighbor] = adjacent[merged] = closest
            propose(merged, neighbor, closest)


def merge_appearance_groups(baseline, tracklet_ids, spatial_edges, compare, *, threshold_px):
    tracklet_ids = tuple(tracklet_ids)
    if tracklet_ids != tuple(sorted(set(tracklet_ids))):
        raise ValueError('Appearance group tracklet IDs must be unique and sorted.')
    if not isfinite(threshold_px) or threshold_px <= 0 or threshold_px != baseline['threshold_px']:
        raise ValueError('Appearance grouping requires the original positive spatial cutoff.')
    for (i, j), distance in spatial_edges.items():
        if not 0 <= i < j < len(tracklet_ids) or not isfinite(distance) or not 0 <= distance <= threshold_px:
            raise ValueError('Spatial support must be an in-range pair with a distance within the cutoff.')
    clusters, baseline_assignments = _base_partition(baseline, tracklet_ids, spatial_edges)
    comparisons = {}
    attempts = []

    def pair_ids(pair):
        return [tracklet_ids[index] for index in pair]

    def verify(pair):
        if pair not in comparisons:
            ids = pair_ids(pair)
            result = compare(*ids)
            if not isinstance(result, dict) or type(result.get('passed')) is not bool:
                raise ValueError('An appearance comparison must report a boolean pass verdict.')
            if result['passed']:
                distance = result.get('distance_px')
                if distance is None or not isfinite(distance) or not distance > threshold_px:
                    raise ValueError('A verified bridge must include the true distance beyond the spatial cutoff.')
            comparisons[pair] = {**result, 'tracklet_ids': ids}
        return comparisons[pair]['passed']

    def lineage(members):
        return sorted({baseline_assignments[tracklet_ids[index]] for index in members})

    def audit(first, second, distance, accepted, blocker):
        entry = {'left_baseline_group_ids': lineage(first), 'right_baseline_group_ids': lineage(second),
                 'closest_spatial_support_px': float(distance), 'accepted': accepted}
        if blocker is not None:
            entry['blocking_tracklet_pair'] = pair_ids(blocker)
        attempts.append(entry)

    _merge_candidates(clusters, spatial_edges, verify, audit)

    groups, membership = [], {}
    for members in sorted(clusters.values(), key=lambda items: (-len(items), items)):
        baseline_ids = lineage(members)
        group_id = baseline_ids[0]
        ids = [tracklet_ids[index] for index in members]
        pairs = []
        for pair in combinations(members, 2):
            entry = {'tracklet_ids': pair_ids(pair)}
            if pair in spatial_edges:
                entry['distance_px'] = float(spatial_edges[pair])
            else:
                entry.update(distance_px=float(comparisons[pair]['distance_px']), verification='sift')
            pairs.append(entry)
        groups.append({'group_id': group_id, 'tracklet_ids': ids, 'baseline_group_ids': baseline_ids,
                       'diameter_px': max((pair['distance_px'] for pair in pairs), default=0.0),
                       'pair_distances': pairs})
        membership.update((tracklet_id, group_id) for tracklet_id in ids)

    return {**baseline, 'groups': groups, 'membership': membership,
            'policy': {**baseline['policy'], 'method': 'complete_linkage_then_sift_verified_bridges'},
            'appearance': {'comparisons': list(comparisons.values()), 'merge_attempts': attempts}}
