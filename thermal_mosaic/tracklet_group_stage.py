from __future__ import annotations

import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from urllib.parse import quote

from .io import sha256, verify_identity, write_json
from .tracklet_dbscan import group_tracklets_dbscan
from .tracklet_grouping import group_tracklets
from .tracklet_projection import project_tracklets


def _video_src(index, output):
    record = index['source_identity']
    try:
        verify_identity(record)
    except (OSError, ValueError):
        return None
    return quote(Path(os.path.relpath(record['path'], output)).as_posix(), safe='/')


def _group_membership_counts(grouping):
    groups = grouping['groups']
    multi = sum(len(group['tracklet_ids']) > 1 for group in groups)
    counts = {
        'group_count': len(groups),
        'multi_track_groups': multi,
        'singleton_groups': len(groups) - multi,
        'tracklets_in_multi_track_groups': sum(len(group['tracklet_ids']) for group in groups if len(group['tracklet_ids']) > 1),
    }
    if 'discarded_tracklet_ids' in grouping:
        counts.update(retained_mapped_tracklets=len(grouping['membership']),
                      discarded_singletons=len(grouping['discarded_tracklet_ids']))
    return counts


def _write_projected_tracklets(path, tracks):
    with path.open('x', encoding='utf-8') as handle:
        for track in tracks:
            handle.write(json.dumps(track, allow_nan=False, separators=(',', ':')) + '\n')


def _group_counts(projection, grouping):
    counts = projection['counts']
    return {
        'total_tracklets': counts['source_tracklets'],
        'mapped_tracklets': counts['projected_tracklets'],
        'unmapped_tracklets': counts['unmapped_tracklets'],
        'total_observations': counts['source_observations'],
        'localized_observations': counts['localized_observations'],
        'projected_observations': counts['projected_observations'],
        **_group_membership_counts(grouping),
    }


def run_tracklet_group_stage(args):
    from .tracklet_group_ui import write_tracklet_group_ui

    run, localization, plane, output = (Path(path).expanduser().resolve() for path in
                                         (args.run, args.localization, args.plane, args.output))
    input_roots = (run / 'tracklets', localization, plane)
    if any(output.is_relative_to(root) or root.is_relative_to(output) for root in input_roots):
        raise ValueError('Create the group review in a separate directory from its input evidence.')
    if output.exists():
        raise ValueError('Choose a new group output directory.')

    projection = project_tracklets(run, localization, plane)
    print(json.dumps({'stage': 'projection', **projection['counts']}), flush=True)
    cluster = group_tracklets_dbscan if getattr(args, 'method', 'complete-linkage') == 'dbscan' else group_tracklets
    grouping = cluster(projection['tracks'])
    counts = _group_counts(projection, grouping)
    discarded = set(grouping.get('discarded_tracklet_ids', ()))
    if (len(grouping['membership']) + len(discarded) != counts['mapped_tracklets'] or
            len(grouping['unmapped_tracklet_ids']) != counts['unmapped_tracklets']):
        raise ValueError('Grouping must account for every original tracklet exactly once.')
    projected = [track for track in projection['tracks'] if track['tracklet_id'] not in discarded]
    summary = {
        'status': 'awaiting_review',
        'model_id': projection['model_id'],
        'threshold_px': grouping['threshold_px'],
        'counts': counts,
        'projection_rejection_reasons': projection['rejection_reasons'],
    }
    data = {
        **grouping,
        'tracks': projected,
        'canvas': projection['canvas'],
        'model_id': projection['model_id'],
        'summary': summary,
        'video_src': _video_src(projection['index'], output),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.tracklet-groups-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'review'
        stage.mkdir()
        copyfile(projection['map_path'], stage / 'mosaic.png')
        projected_path = stage / 'projected_tracklets.jsonl'
        _write_projected_tracklets(projected_path, projected)
        groups_path = stage / 'groups.json'
        write_json(groups_path, grouping)
        review = write_tracklet_group_ui(stage, data)
        write_json(stage / 'summary.json', {
            **summary,
            'review': str(review.relative_to(stage)),
            'source_inputs_sha256': projection['input_hashes'],
            'artifacts_sha256': {str(path.relative_to(stage)): sha256(path)
                                 for path in (stage / 'mosaic.png', projected_path, groups_path)},
        })
        if output.exists():
            raise FileExistsError(f'Group output already exists: {output}')
        stage.rename(output)
    print(json.dumps({'stage': 'grouping', 'threshold_px': grouping['threshold_px'], **counts}), flush=True)
    return output / review.relative_to(stage)
