import numpy as np

from .metrics import load_json


CORRECT = 'matching_verified_identity'
INCORRECT = 'different_verified_identities'
UNVERIFIED = 'unverified_or_mixed_identity'


def load_groups(path):
    document = load_json(path)
    groups = {group_id: [tuple(tracklet) for tracklet in tracks] for group_id, tracks in document['after'].items()}
    islands = {}
    for row in document['final_group_sources']:
        group_id = row['id']
        if group_id in islands or [tuple(track) for track in row['tracklets']] != groups[group_id]:
            raise ValueError(f'Inconsistent final group provenance in {path}: {group_id}')
        islands[group_id] = row['island']
    if islands.keys() != groups.keys():
        raise ValueError(f'Final group provenance in {path} does not cover every group.')
    return groups, islands


def unit_vector(vector):
    norm = np.linalg.norm(vector)
    if vector.ndim != 1 or not np.all(np.isfinite(vector)) or not np.isfinite(norm) or norm <= 0:
        raise ValueError('Expected a finite nonzero embedding vector.')
    return vector / norm


def group_vectors(path, crops, manifest_hash):
    document = load_json(path)
    if document.get('manifest_sha256') != manifest_hash:
        raise ValueError(f'Embeddings in {path} were generated from a different crop manifest.')
    by_group = {}
    seen_crops = set()
    dimensions = set()
    for row in document['crops']:
        crop_id = row['crop_id']
        group = row['group_id']
        if crop_id in seen_crops or crop_id not in crops or crops[crop_id][0] != group:
            raise ValueError(f'Embedding {crop_id} in {path} does not match unique crop provenance.')
        seen_crops.add(crop_id)
        vector = unit_vector(np.asarray(row['embedding'], dtype=np.float64))
        dimensions.add(len(vector))
        by_group.setdefault(group, []).append(vector)
    if seen_crops != crops.keys() or len(dimensions) != 1:
        raise ValueError(f'Expected one consistent embedding per crop in {path}.')
    vectors = {key: unit_vector(np.mean(rows, axis=0)) for key, rows in by_group.items()}
    return document['encoder'], vectors, {key: value for key, value in document.items() if key != 'crops'}
