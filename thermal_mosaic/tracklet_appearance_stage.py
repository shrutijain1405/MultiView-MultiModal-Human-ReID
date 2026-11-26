from collections import Counter
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from urllib.parse import unquote

from PIL import Image

from .io import sha256, write_json
from .plane_checkpoint import _inside
from .tracklet_appearance import SIFT_VERIFICATION_POLICY, SiftTrackletVerifier
from .tracklet_appearance_grouping import merge_appearance_groups
from .tracklet_evidence_stage import _load_groups, _read, _require_digest
from .tracklet_group_media import _group_samples
from .tracklet_group_stage import _group_membership_counts, _video_src
from .tracklet_group_ui import _evidence_url, write_tracklet_group_ui
from .tracklet_grouping import _path_distance, _sample_path, _spatial_edges


def _copy_evidence_media(source, stage, tracks):
    copied = {}
    crops = {}
    for track_id, media in tracks.items():
        samples = media['samples']
        if not samples:
            raise ValueError(f'No original crop samples for tracklet {track_id}.')
        names = [media['clip'], *(sample[kind] for sample in samples for kind in ('crop', 'context'))]
        for name in names:
            if not isinstance(name, str) or not name.startswith('media/') or unquote(_evidence_url(name)) != name:
                raise ValueError('Appearance evidence needs paths inside the media directory.')
            if name in copied:
                raise ValueError(f'Media path is reused across source observations: {name}')
            original = _inside(source, name)
            destination = stage / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            copyfile(original, destination)
            copied[name] = destination
        crops[track_id] = [copied[sample['crop']] for sample in samples]
    return crops


def run_tracklet_appearance_stage(args):
    run, group_run, output = (Path(path).expanduser().resolve() for path in (args.run, args.groups, args.output))
    if (output.exists() or any(output.is_relative_to(root) or root.is_relative_to(output)
                               for root in (group_run, run / 'tracklets'))):
        raise ValueError('Choose a new appearance review directory separate from the input evidence.')
    summary_path, summary, artifacts, baseline, projected = _load_groups(group_run)
    if baseline['policy']['method'] != 'complete_linkage':
        raise ValueError('Start from the spatial complete-linkage review.')
    evidence_path = _inside(group_run, 'evidence.json')
    index_path = _inside(run, 'frame_index.json')
    hashes = {
        **{path: summary['artifacts_sha256'][name] for name, path in artifacts.items()},
        evidence_path: summary['artifacts_sha256']['evidence.json'],
        index_path: summary['source_inputs_sha256'].get(str(index_path)),
        summary_path: sha256(summary_path),
    }
    for path in (evidence_path, index_path):
        _require_digest(path, hashes[path])
    evidence, index = _read(evidence_path), _read(index_path)
    tracks = evidence['tracks']
    if set(tracks) != set(baseline['membership']):
        raise ValueError('The crop and clip roster must match the spatial groups.')
    with Image.open(artifacts['mosaic.png']) as mosaic:
        width, height = mosaic.size

    ids = sorted(tracks)
    samples_by_id = {row['tracklet_id']: _sample_path(row['observations'])
                     for row in projected if row['observations']}
    threshold = baseline['threshold_px']
    spatial_edges = _spatial_edges([samples_by_id[tid] for tid in ids], threshold)
    print(json.dumps({'stage': 'group_appearance', 'tracklets': len(ids), 'spatial_edges': len(spatial_edges)}), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.tracklet-appearance-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'review'
        stage.mkdir()
        for name in ('mosaic.png', 'projected_tracklets.jsonl'):
            copyfile(artifacts[name], stage / name)
        crops = _copy_evidence_media(group_run, stage, tracks)
        verifier = SiftTrackletVerifier(crops)

        def compare(left, right):
            verdict = dict(verifier.compare(left, right))
            if verdict['best'] is not None:
                best = dict(verdict['best'])
                for field in ('left_crop', 'right_crop'):
                    best[field] = Path(best[field]).relative_to(stage).as_posix()
                verdict['best'] = best
            if verdict['passed']:
                verdict['distance_px'] = _path_distance(samples_by_id[left], samples_by_id[right])
            return verdict

        grouping = merge_appearance_groups(baseline, ids, spatial_edges, compare, threshold_px=threshold)
        audit = grouping.pop('appearance')
        appearance = {
            'baseline_groups': len(baseline['groups']),
            'spatial_edges': len(spatial_edges),
            'merge_attempts': len(audit['merge_attempts']),
            'merges_accepted': sum(item['accepted'] for item in audit['merge_attempts']),
            'tracklet_appearance_comparisons': len(audit['comparisons']),
            'tracklet_appearance_scores': dict(Counter(item['reason'] for item in audit['comparisons'])),
            'sift_verified_pairs_in_groups': sum(pair.get('verification') == 'sift' for group in grouping['groups']
                                                 for pair in group['pair_distances']),
        }
        groups = grouping['groups']
        evidence['groups'] = {group['group_id']: _group_samples(group, tracks) for group in groups}
        write_json(stage / 'groups.json', grouping)
        write_json(stage / 'evidence.json', evidence)
        write_json(stage / 'sift_audit.json', {
            'baseline_review': str(group_run), 'spatial_cutoff_px': threshold, 'sift': SIFT_VERIFICATION_POLICY,
            'counts': appearance, **audit,
            'crop_sha256': {path.relative_to(stage).as_posix(): sha256(path) for paths in crops.values() for path in paths},
        })
        review = write_tracklet_group_ui(stage, {
            'groups': groups, 'tracks': projected, 'canvas': {'width': width, 'height': height},
            'threshold_px': threshold, 'video_src': _video_src(index, output), 'evidence': evidence, 'appearance': True,
        })
        for path, digest in hashes.items():
            _require_digest(path, digest)
        write_json(stage / 'summary.json', {
            **summary, 'review': review.name, 'appearance': appearance,
            'counts': {**summary['counts'], **_group_membership_counts(grouping)},
            'media': {**summary['media'], 'group_galleries': len(groups)},
            'appearance_source_inputs_sha256': {str(path): digest for path, digest in hashes.items()},
            'artifacts_sha256': {name: sha256(stage / name) for name in (
                'groups.json', 'evidence.json', 'sift_audit.json', 'mosaic.png', 'projected_tracklets.jsonl',
                'tracklet-map.js', review.name,
            )},
        })
        if output.exists():
            raise FileExistsError(f'Appearance output already exists: {output}')
        stage.rename(output)
    print(json.dumps({'stage': 'group_appearance_complete', **appearance}), flush=True)
    return output / review.name
