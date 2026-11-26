import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from PIL import Image

from .io import sha256, write_json
from .plane_checkpoint import _inside
from .tracklet_dbscan import group_tracklets_dbscan
from .tracklet_evidence_stage import _copy_evidence_media, _load_groups, _read, _require_digest
from .tracklet_group_media import _group_samples
from .tracklet_group_stage import _group_membership_counts, _video_src, _write_projected_tracklets
from .tracklet_group_ui import write_tracklet_group_ui


def run_tracklet_dbscan_stage(args):
    run, group_run, output = (Path(path).expanduser().resolve() for path in (args.run, args.groups, args.output))
    if (output.exists() or any(output.is_relative_to(root) or root.is_relative_to(output)
                               for root in (group_run, run / 'tracklets'))):
        raise ValueError('Choose a new DBSCAN review directory separate from the input evidence.')
    summary_path, summary, artifacts, baseline, projected = _load_groups(group_run)
    index_path = _inside(run, 'frame_index.json')
    hashes = {
        **{path: summary['artifacts_sha256'][name] for name, path in artifacts.items()},
        summary_path: sha256(summary_path),
        index_path: summary['source_inputs_sha256'].get(str(index_path)),
    }
    _require_digest(index_path, hashes[index_path])
    index = _read(index_path)
    evidence = None
    if 'evidence.json' in summary['artifacts_sha256']:
        evidence_path = _inside(group_run, 'evidence.json')
        hashes[evidence_path] = summary['artifacts_sha256']['evidence.json']
        _require_digest(evidence_path, hashes[evidence_path])
        evidence = _read(evidence_path)
        if set(evidence['tracks']) != set(baseline['membership']):
            raise ValueError('The crop and clip roster must match the projected tracklets.')
    with Image.open(artifacts['mosaic.png']) as mosaic:
        width, height = mosaic.size

    grouping = group_tracklets_dbscan(projected)
    groups = grouping['groups']
    policy = grouping['policy']
    retained = set(grouping['membership'])
    discarded = set(grouping['discarded_tracklet_ids'])
    if (not retained.isdisjoint(discarded) or (retained | discarded) != set(baseline['membership']) or
            grouping['unmapped_tracklet_ids'] != sorted(baseline['unmapped_tracklet_ids'])):
        raise ValueError('DBSCAN must account for the same projected and unprojected tracklets.')
    grouping['discarded_tracklet_ids'] = sorted(discarded | set(baseline.get('discarded_tracklet_ids', ())))
    projected = [track for track in projected if track['tracklet_id'] not in discarded]
    counts = {name: summary['counts'][name] for name in (
        'total_tracklets', 'mapped_tracklets', 'unmapped_tracklets', 'total_observations',
        'localized_observations', 'projected_observations',
    )}
    counts.update(_group_membership_counts(grouping))
    print(json.dumps({'stage': 'group_dbscan', 'threshold_px': grouping['threshold_px'],
                      'min_samples': policy['min_samples'], **counts}), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.tracklet-dbscan-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'review'
        stage.mkdir()
        names = ['mosaic.png', 'projected_tracklets.jsonl']
        copyfile(artifacts['mosaic.png'], stage / 'mosaic.png')
        _write_projected_tracklets(stage / 'projected_tracklets.jsonl', projected)
        media = {}
        if evidence is not None:
            tracks = {track_id: track for track_id, track in evidence['tracks'].items()
                      if track_id in retained}
            evidence['tracks'] = tracks
            _copy_evidence_media(group_run, stage, tracks)
            evidence['groups'] = {group['group_id']: _group_samples(group, tracks) for group in groups}
            write_json(stage / 'evidence.json', evidence)
            media['media'] = {'tracklet_clips': len(tracks),
                              'member_image_pairs': sum(len(track['samples']) for track in tracks.values()),
                              'group_galleries': len(groups)}
            names.append('evidence.json')
        write_json(stage / 'groups.json', grouping)
        review = write_tracklet_group_ui(stage, {
            **grouping, 'tracks': projected, 'canvas': {'width': width, 'height': height},
            'video_src': _video_src(index, output), 'evidence': evidence,
        })
        for path, digest in hashes.items():
            _require_digest(path, digest)
        write_json(stage / 'summary.json', {
            'status': 'awaiting_review', 'review': review.name, 'model_id': summary['model_id'],
            'projection_rejection_reasons': summary['projection_rejection_reasons'],
            'source_inputs_sha256': summary['source_inputs_sha256'],
            'threshold_px': grouping['threshold_px'], 'policy': policy, 'counts': counts, **media,
            'dbscan_source_inputs_sha256': {str(path): digest for path, digest in hashes.items()},
            'artifacts_sha256': {name: sha256(stage / name) for name in
                                 (*names, 'groups.json', 'tracklet-map.js', review.name)},
        })
        if output.exists():
            raise FileExistsError(f'DBSCAN output already exists: {output}')
        stage.rename(output)
    return output / review.name
