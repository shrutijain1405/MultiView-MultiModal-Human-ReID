from __future__ import annotations

import json
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from urllib.parse import unquote

from PIL import Image

from .io import sha256, verify_identity, write_json
from .plane_checkpoint import _inside
from .tracklet_group_media import build_group_evidence
from .tracklet_group_stage import _video_src
from .tracklet_group_ui import _evidence_url, write_tracklet_group_ui
from .tracklet_projection import _rows


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _require_digest(path, digest):
    if not isinstance(digest, str) or sha256(path) != digest:
        raise ValueError(f'File differs from the published review evidence: {path.name}.')


def _copy_evidence_media(source, stage, tracks):
    copied = set()
    for track_id, media in tracks.items():
        samples = media['samples']
        if not samples:
            raise ValueError(f'No original crop samples for tracklet {track_id}.')
        names = [media['clip'], *(sample[kind] for sample in samples for kind in ('crop', 'context'))]
        for name in names:
            if not isinstance(name, str) or not name.startswith('media/') or unquote(_evidence_url(name)) != name:
                raise ValueError('Evidence needs paths inside the media directory.')
            if name in copied:
                raise ValueError(f'Media path is reused across source observations: {name}')
            original = _inside(source, name)
            destination = stage / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            copyfile(original, destination)
            copied.add(name)


def _load_groups(group_run):
    summary_path = _inside(group_run, 'summary.json')
    summary = _read(summary_path)
    if summary.get('status') != 'awaiting_review':
        raise ValueError('Build the projected tracklet group review before preparing its media.')
    artifacts = {}
    for name in ('groups.json', 'projected_tracklets.jsonl', 'mosaic.png'):
        path = _inside(group_run, name)
        _require_digest(path, summary['artifacts_sha256'][name])
        artifacts[name] = path
    grouping = _read(artifacts['groups.json'])
    projected = list(_rows(artifacts['projected_tracklets.jsonl']))
    groups = grouping['groups']
    group_ids = [group['group_id'] for group in groups]
    members = [(tracklet_id, group['group_id']) for group in groups for tracklet_id in group['tracklet_ids']]
    path_ids = {track['tracklet_id'] for track in projected}
    discarded = grouping.get('discarded_tracklet_ids', [])
    if (len(group_ids) != len(set(group_ids)) or any(not group['tracklet_ids'] for group in groups)
            or len(members) != len(dict(members)) or dict(members) != grouping['membership']
            or len(path_ids) != len(projected)
            or set(grouping['membership']) != {track['tracklet_id'] for track in projected if track['observations']}
            or sorted(grouping['unmapped_tracklet_ids']) != sorted(track['tracklet_id'] for track in projected
                                                                  if not track['observations'])
            or grouping['threshold_px'] != summary['threshold_px']):
        raise ValueError('The group membership and saved projected paths disagree.')
    if 'discarded_tracklet_ids' in grouping:
        counts = summary['counts']
        if (len(discarded) != len(set(discarded)) or not path_ids.isdisjoint(discarded)
                or any(len(group['tracklet_ids']) < 2 for group in groups)
                or len(discarded) != counts['discarded_singletons']
                or len(members) != counts['retained_mapped_tracklets']
                or len(members) + len(discarded) != counts['mapped_tracklets']):
            raise ValueError('Discarded tracklets disagree with the retained group roster.')
    return summary_path, summary, artifacts, grouping, projected


def _tracklet_input_paths(run, summary=None):
    index_path = _inside(run, 'frame_index.json')
    manifest_path = _inside(run, 'tracklets/manifest.json')
    manifest_digest = sha256(manifest_path) if summary is None else None
    manifest = _read(manifest_path)
    if manifest.get('status') != 'complete':
        raise ValueError('Source tracklets are incomplete.')
    observations_path = _inside(run / 'tracklets', manifest['observations'])
    paths = (index_path, manifest_path, observations_path)
    if summary is None:
        hashes = {str(index_path): manifest['frame_index_sha256'], str(manifest_path): manifest_digest,
                  str(observations_path): manifest['observations_sha256']}
    else:
        hashes = {str(path): summary['source_inputs_sha256'].get(str(path)) for path in paths}
    for path in paths:
        _require_digest(path, hashes[str(path)])
    if (manifest['frame_index_sha256'] != hashes[str(index_path)]
            or manifest['observations_sha256'] != hashes[str(observations_path)]):
        raise ValueError('The tracklet observations and frame index do not share lineage.')
    return index_path, observations_path, hashes


def _load_source(run, summary, member_ids):
    index_path, observations_path, hashes = _tracklet_input_paths(run, summary)
    index = _read(index_path)
    verify_identity(index['source_identity'])
    if index['video_path'] != index['source_identity']['path']:
        raise ValueError('The indexed video path differs from its source identity.')
    tracks = {tracklet_id: [] for tracklet_id in sorted(member_ids)}
    frames = index['frames']
    for row in _rows(observations_path):
        tracklet_id = row['tracklet_id']
        if tracklet_id not in tracks:
            continue
        frame_id = row['frame_id']
        if (type(frame_id) is not int or not 1 <= frame_id <= len(frames)
                or frames[frame_id - 1]['frame_id'] != frame_id
                or row['timestamp_seconds'] != frames[frame_id - 1]['timestamp_seconds']):
            raise ValueError(f'Observation for {tracklet_id} differs from the source timeline.')
        box = row['bbox_xywh']
        if (not isinstance(box, list) or len(box) != 4 or not all(math.isfinite(value) for value in box)
                or box[2] <= 0 or box[3] <= 0):
            raise ValueError(f'Invalid box for {tracklet_id} at frame {frame_id}.')
        tracks[tracklet_id].append(row)
    for tracklet_id, points in tracks.items():
        points.sort(key=lambda row: row['frame_id'])
        if not points or any(left['frame_id'] == right['frame_id'] for left, right in zip(points, points[1:])):
            raise ValueError(f'Missing or duplicated source observations for {tracklet_id}.')
    return index, tracks, hashes


def _check_evidence(stage, index, tracks, groups, evidence):
    if set(evidence['tracks']) != set(tracks) or set(evidence['groups']) != {group['group_id'] for group in groups}:
        raise ValueError('Media does not cover the original grouped tracklets.')
    sample_count = 0
    for tracklet_id, item in evidence['tracks'].items():
        _inside(stage, item['clip'])
        valid_frames = {observation['frame_id'] for observation in tracks[tracklet_id]}
        if not item['samples']:
            raise ValueError(f'No sample images were created for {tracklet_id}.')
        for sample in item['samples']:
            frame_id = sample['frame_id']
            if frame_id not in valid_frames or sample['relative_seconds'] != index['frames'][frame_id - 1]['relative_seconds']:
                raise ValueError(f'A sample frame does not belong to tracklet {tracklet_id}.')
            for role in ('crop', 'context'):
                _inside(stage, sample[role])
            sample_count += 1
    for group in groups:
        gallery = evidence['groups'][group['group_id']]
        if not gallery:
            raise ValueError(f'No samples were created for group {group["group_id"]}.')
        for sample in gallery:
            tracklet_id = sample['tracklet_id']
            if (tracklet_id not in group['tracklet_ids'] or
                    {key: value for key, value in sample.items() if key != 'tracklet_id'}
                    not in evidence['tracks'][tracklet_id]['samples']):
                raise ValueError(f'A gallery sample does not belong to group {group["group_id"]}.')
    return {'tracklet_clips': len(tracks), 'member_image_pairs': sample_count, 'group_galleries': len(groups)}


def run_tracklet_evidence_stage(args):
    run, group_run, output = (Path(path).expanduser().resolve() for path in (args.run, args.groups, args.output))
    if (output.exists() or any(output.is_relative_to(root) or root.is_relative_to(output)
                               for root in (group_run, run / 'tracklets'))):
        raise ValueError('Choose a new evidence output directory separate from the source group and tracklet runs.')
    summary_path, summary, artifacts, grouping, projected = _load_groups(group_run)
    index, tracks, hashes = _load_source(run, summary, grouping['membership'])
    hashes[str(summary_path)] = sha256(summary_path)
    hashes.update({str(path): summary['artifacts_sha256'][name] for name, path in artifacts.items()})
    with Image.open(artifacts['mosaic.png']) as mosaic:
        width, height = mosaic.size
    print(json.dumps({'stage': 'group_media', 'tracklets': len(tracks), 'groups': len(grouping['groups'])}), flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.tracklet-evidence-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'review'
        stage.mkdir()
        for name, path in artifacts.items():
            copyfile(path, stage / name)
        evidence = build_group_evidence(index, tracks, grouping['groups'], stage, ffmpeg=args.ffmpeg, threads=args.threads)
        media_counts = _check_evidence(stage, index, tracks, grouping['groups'], evidence)
        evidence_path = stage / 'evidence.json'
        write_json(evidence_path, evidence)
        review = write_tracklet_group_ui(stage, {
            **grouping, 'tracks': projected, 'canvas': {'width': width, 'height': height},
            'video_src': _video_src(index, output), 'evidence': evidence,
        })
        verify_identity(index['source_identity'])
        for path, digest in hashes.items():
            _require_digest(Path(path), digest)
        write_json(stage / 'summary.json', {
            **summary, 'review': review.name, 'media': media_counts, 'media_source_inputs_sha256': hashes,
            'artifacts_sha256': {name: sha256(stage / name) for name in
                                 (*artifacts, 'evidence.json', 'tracklet-map.js', review.name)},
        })
        if output.exists():
            raise FileExistsError(f'Evidence output already exists: {output}')
        stage.rename(output)
    print(json.dumps({'stage': 'group_media_complete', **media_counts}), flush=True)
    return output / review.name
