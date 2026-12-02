from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np

from thermal_mosaic.io import sha256, write_json


AREA_IQR_MULTIPLIER = 3.0
LARGE_BOX_FRACTION = 0.50
MAX_GAP_SECONDS = 1.0


def clean_observations(observations, frames):
    groups = defaultdict(list)
    sizes = []
    max_suffix = 0
    for row in observations:
        tracklet = row['tracklet_id']
        _, _, width, height = row['bbox_xywh']
        area = width * height
        if width <= 0 or height <= 0 or not np.isfinite(area):
            raise ValueError(f'Invalid box area for {tracklet}.')
        groups[tracklet].append((row, area))
        sizes.append(area)
        if suffix := re.search(r'_(\d+)$', tracklet):
            max_suffix = max(max_suffix, int(suffix[1]))

    q25, q75 = np.percentile(sizes, (25, 75), method='linear') if sizes else (0.0, 0.0)
    threshold = float(q75 + AREA_IQR_MULTIPLIER * (q75 - q25))
    cleaned = []
    rejected_tracks = split_count = 0

    for parent, items in groups.items():
        if sum(area > threshold for _, area in items) / len(items) > LARGE_BOX_FRACTION:
            rejected_tracks += 1
            continue
        tracklet = parent
        previous = None
        for row, area in sorted(items, key=lambda item: item[0]['frame_id']):
            if area > threshold:
                continue
            frame = row['frame_id']
            if previous is not None and frame > previous + 1:
                missing_seconds = frames[frame - 1]['timestamp_seconds'] - frames[previous]['timestamp_seconds']
                if missing_seconds > MAX_GAP_SECONDS + 1e-8:
                    max_suffix += 1
                    tracklet = f'track_{max_suffix:05d}'
                    split_count += 1
            cleaned.append(dict(row, tracklet_id=tracklet, parent_tracklet_id=parent))
            previous = frame

    report = dict(
        raw_observations=len(sizes), retained_observations=len(cleaned),
        raw_tracklets=len(groups), retained_tracklets=len(groups) - rejected_tracks + split_count,
        rejected_tracklets=rejected_tracks, split_count=split_count,
        area_q25=float(q25), area_q75=float(q75), area_cutoff_px2=threshold,
        area_iqr_multiplier=AREA_IQR_MULTIPLIER, whole_tracklet_large_fraction=LARGE_BOX_FRACTION,
        max_gap_seconds=MAX_GAP_SECONDS,
    )
    return sorted(cleaned, key=lambda row: (row['frame_id'], row['tracklet_id'])), report


def write_cleaned(run: Path, output: Path):
    source = run / 'tracklets' / 'observations.jsonl'
    manifest = json.loads((source.parent / 'manifest.json').read_text())
    if manifest['status'] != 'complete' or sha256(source) != manifest['observations_sha256']:
        raise ValueError(f'Tracklet input changed since preparation: {source}.')
    frames = json.loads((run / 'frame_index.json').read_text())['frames']
    with source.open(encoding='utf-8') as stream:
        cleaned, report = clean_observations(map(json.loads, stream), frames)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        for row in cleaned:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
    write_json(output.with_suffix('.json'), {
        **report, 'source_observations_sha256': manifest['observations_sha256'],
        'retained_observations_sha256': sha256(output),
    })
