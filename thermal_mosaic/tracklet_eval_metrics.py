from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def _group_roster(grouping, tracklet_ids):
    groups, membership = {}, {}
    for group in grouping['groups']:
        group_id = group['group_id']
        members = sorted(group['tracklet_ids'])
        if group_id in groups or not members:
            raise ValueError('Predicted groups must be nonempty and have unique IDs.')
        if len(members) != len(set(members)) or membership.keys() & set(members):
            raise ValueError('Each retained tracklet must belong to exactly one predicted group.')
        groups[group_id] = members
        membership.update(dict.fromkeys(members, group_id))
    if grouping.get('membership', membership) != membership:
        raise ValueError('The predicted group memberships disagree with their member lists.')

    discarded = sorted(grouping.get('discarded_tracklet_ids', []))
    unmapped = sorted(grouping.get('unmapped_tracklet_ids', []))
    roster = [*membership, *discarded, *unmapped]
    if len(roster) != len(set(roster)) or set(roster) != set(tracklet_ids):
        raise ValueError('Retained, discarded, and unmapped IDs must partition the source tracklets.')
    return groups, discarded, unmapped


def _positive_assignment(group_ids, casualty_ids, group_counts):
    if not group_ids or not casualty_ids:
        return {}
    weights = np.array([[group_counts[group_id][casualty_id] for casualty_id in casualty_ids]
                        for group_id in group_ids], dtype=np.int64)
    rows, columns = linear_sum_assignment(weights, maximize=True)
    return {group_ids[row]: casualty_ids[column] for row, column in zip(rows, columns)
            if weights[row, column] > 0}


def _group_report(group_id, members, verified_ids, counts, assigned_id):
    outcomes = Counter()
    rows = []
    for tracklet_id in members:
        verified_id = verified_ids[tracklet_id]
        if verified_id is None:
            outcome = 'unscored'
        elif assigned_id is None:
            outcome = 'verified_unassigned'
        elif verified_id == assigned_id:
            outcome = 'confirmed_match'
        else:
            outcome = 'confirmed_different'
        outcomes[outcome] += 1
        rows.append({'tracklet_id': tracklet_id, 'ground_truth_casualty_id': verified_id, 'outcome': outcome})

    member_count = len(members)
    match_fraction = outcomes['confirmed_match'] / member_count if assigned_id is not None else None
    different_fraction = outcomes['confirmed_different'] / member_count if assigned_id is not None else None
    return {'group_id': group_id, 'assigned_casualty_id': assigned_id, 'member_count': member_count,
            'confirmed_match_count': outcomes['confirmed_match'],
            'confirmed_different_count': outcomes['confirmed_different'],
            'unscored_count': outcomes['unscored'],
            'verified_unassigned_count': outcomes['verified_unassigned'],
            'confirmed_match_fraction': match_fraction,
            'confirmed_different_fraction': different_fraction,
            'unscored_fraction': outcomes['unscored'] / member_count,
            'verified_unassigned_fraction': outcomes['verified_unassigned'] / member_count,
            'verified_id_counts': dict(sorted(counts.items())),
            'confirmed_mixed': len(counts) > 1,
            'members': rows}


def _verified_exclusions(tracklets, verified_ids):
    exclusions = defaultdict(list)
    for tracklet_id in tracklets:
        casualty_id = verified_ids[tracklet_id]
        if casualty_id is not None:
            exclusions[casualty_id].append(tracklet_id)
    return exclusions


def _casualty_report(casualty_id, annotation_counts, containing_groups, assigned_group,
                     discarded_tracklets, unmapped_tracklets):
    retained_count = sum(containing_groups.values())
    assigned_count = containing_groups.get(assigned_group, 0)
    discarded_count = len(discarded_tracklets)
    unmapped_count = len(unmapped_tracklets)
    verified_count = retained_count + discarded_count + unmapped_count
    if not annotation_counts['annotations']:
        status = 'no_in_scope_annotations'
    elif assigned_group is not None:
        status = 'assigned'
    elif retained_count:
        status = 'no_assignment'
    elif verified_count:
        status = 'no_retained_group'
    else:
        status = 'no_verified_prediction'
    return {'casualty_id': casualty_id,
            'annotations': annotation_counts['annotations'],
            'matched_annotations': annotation_counts['matched_annotations'],
            'assigned_group_id': assigned_group,
            'verified_tracklets': verified_count,
            'retained_verified_tracklets': retained_count,
            'assigned_verified_tracklets': assigned_count,
            'other_group_verified_tracklets': retained_count - assigned_count,
            'discarded_verified_tracklets': discarded_count,
            'unmapped_verified_tracklets': unmapped_count,
            'discarded_tracklet_ids': discarded_tracklets,
            'unmapped_tracklet_ids': unmapped_tracklets,
            'predicted_groups': [{'group_id': group_id, 'verified_tracklets': count,
                                  'assigned': group_id == assigned_group}
                                 for group_id, count in containing_groups.items()],
            'split': len(containing_groups) > 1,
            'status': status}


def evaluate_groups(grouping, labels):
    verified_ids = {tracklet_id: row['assigned_casualty_id'] for tracklet_id, row in labels['tracklets'].items()}
    groups, discarded, unmapped = _group_roster(grouping, verified_ids)
    ground_truth = labels['ground_truth']
    labeled_casualties = set(verified_ids.values()) - {None}
    if labeled_casualties - ground_truth.keys():
        raise ValueError('Every verified identity must appear in the ground-truth casualty roster.')
    if any(not ground_truth[casualty_id]['annotations'] for casualty_id in labeled_casualties):
        raise ValueError('Every verified identity must have an in-scope annotation.')

    group_ids = sorted(groups)
    casualty_ids = sorted(ground_truth)
    counts_by_group = {group_id: Counter(verified_ids[tracklet_id] for tracklet_id in groups[group_id]
                                         if verified_ids[tracklet_id] is not None) for group_id in group_ids}
    counts_by_casualty = defaultdict(dict)
    for group_id, counts in counts_by_group.items():
        for casualty_id, count in counts.items():
            counts_by_casualty[casualty_id][group_id] = count
    assignment = _positive_assignment(group_ids, casualty_ids, counts_by_group)
    assigned_groups = {casualty_id: group_id for group_id, casualty_id in assignment.items()}
    discarded_by_casualty = _verified_exclusions(discarded, verified_ids)
    unmapped_by_casualty = _verified_exclusions(unmapped, verified_ids)

    group_rows = [_group_report(group_id, groups[group_id], verified_ids, counts_by_group[group_id],
                                assignment.get(group_id)) for group_id in group_ids]
    casualty_rows = [_casualty_report(casualty_id, ground_truth[casualty_id], counts_by_casualty[casualty_id],
                                     assigned_groups.get(casualty_id), discarded_by_casualty[casualty_id],
                                     unmapped_by_casualty[casualty_id]) for casualty_id in casualty_ids]
    scores = ('confirmed_match_count', 'confirmed_different_count', 'unscored_count', 'verified_unassigned_count')
    out_of_scope = sum(row['status'] == 'no_in_scope_annotations' for row in casualty_rows)
    in_scope = len(casualty_rows) - out_of_scope
    summary = {'predicted_group_count': len(group_rows),
               'assigned_group_count': len(assignment),
               'mixed_group_count': sum(row['confirmed_mixed'] for row in group_rows),
               'retained_tracklet_count': sum(row['member_count'] for row in group_rows),
               'discarded_tracklet_count': len(discarded),
               'unmapped_tracklet_count': len(unmapped),
               **{score: sum(row[score] for row in group_rows) for score in scores},
               'retained_verified_tracklet_count': sum(row['retained_verified_tracklets'] for row in casualty_rows),
               'discarded_verified_tracklet_count': sum(row['discarded_verified_tracklets'] for row in casualty_rows),
               'unmapped_verified_tracklet_count': sum(row['unmapped_verified_tracklets'] for row in casualty_rows),
               'casualty_count': len(casualty_rows),
               'in_scope_casualty_count': in_scope,
               'out_of_scope_casualty_count': out_of_scope,
               'assigned_casualty_count': len(assigned_groups),
               'missed_casualty_count': in_scope - len(assigned_groups),
               'split_casualty_count': sum(row['split'] for row in casualty_rows)}
    return {'summary': summary, 'predicted_groups': group_rows, 'ground_truth': casualty_rows, 'assignment': assignment}
