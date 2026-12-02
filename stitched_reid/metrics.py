from collections import Counter
from hashlib import file_digest
import json


def load_json(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def load_labels(view, path):
    data = load_json(path)
    labels = {(view, tracklet): row['assigned_casualty_id'] for tracklet, row in data['tracklets'].items()}
    if (len(labels) != data['counts']['predicted_tracklets']
            or sum(identity is not None for identity in labels.values()) != data['counts']['verified_tracklets']):
        raise ValueError(f'Inconsistent tracklet labels in {path}.')
    return labels


def read_retained(view, path):
    with path.open(encoding='utf-8') as stream:
        return {(view, str(json.loads(line)['tracklet_id'])) for line in stream}


def clustering_scores(evaluation, tracking):
    if not evaluation or not tracking:
        return None, None
    verified_input = Counter(row['assigned_casualty_id'] for row in tracking['tracklets'].values()
                             if row['assigned_casualty_id'] is not None)
    precision_sum, recall_sum = 0.0, 0.0
    retained = 0
    for group in evaluation['predicted_groups']:
        members = group['members']
        if not members:
            raise ValueError('A retained group has no members.')
        retained += len(members)
        tally = Counter(row['ground_truth_casualty_id'] for row in members
                        if row['ground_truth_casualty_id'] is not None)
        for identity, count in tally.items():
            precision_sum += count ** 2 / len(members)
            recall_sum += count ** 2 / verified_input[identity]
    verified_count = sum(verified_input.values())
    return (precision_sum / retained if retained else None,
            recall_sum / verified_count if verified_count else None)


def score(groups, labels):
    cohort = Counter(identity for identity in labels.values() if identity is not None)
    members = set()
    present = Counter()
    evaluated_groups = []
    for key, tracks in groups.items():
        if (len(set(tracks)) != len(tracks) or members.intersection(tracks)
                or any(track not in labels for track in tracks)):
            raise ValueError(f'Unknown or duplicate tracklet in group {key}.')
        members.update(tracks)
        identities = [labels[track] for track in tracks]
        present.update(identity for identity in identities if identity is not None)
        evaluated_groups.append({'members': [{'ground_truth_casualty_id': identity} for identity in identities]})
    precision, recall = clustering_scores(
        {'predicted_groups': evaluated_groups},
        {'tracklets': {track: {'assigned_casualty_id': identity} for track, identity in labels.items()}},
    )
    return {
        'b3_precision': precision,
        'b3_recall': recall,
        'groups': len(groups),
        'grouped_tracklets': len(members),
        'grouped_verified_tracklets': present.total(),
        'grouped_unassigned_tracklets': len(members) - present.total(),
        'verified_input_tracklets': cohort.total(),
        'verified_tracklets_outside_groups': cohort.total() - present.total(),
        'ground_truth_identities_in_cohort': len(cohort),
        'verified_identities_in_groups': len(present),
    }
