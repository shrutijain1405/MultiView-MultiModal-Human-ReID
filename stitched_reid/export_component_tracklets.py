import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from thermal_mosaic.tracklet_dbscan import _sample_path
from thermal_mosaic.tracklet_projection import project_tracklets


def export_component_tracklets(run, localization, plane, output):
    projection = project_tracklets(run, localization, plane)
    tracks = []
    for track in projection['tracks']:
        observations = track['observations']
        if observations:
            tracks.append({
                **track,
                'model_id': projection['model_id'],
                'projected_observations': len(observations),
                'median_map_xy': np.median(_sample_path(observations), axis=0).tolist(),
            })

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.component-tracklets-', dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        with staged.open('x', encoding='utf-8') as handle:
            for track in tracks:
                handle.write(json.dumps(track, allow_nan=False, separators=(',', ':')) + '\n')
        staged.replace(output)

    return {
        'model_id': projection['model_id'],
        'map': str(projection['map_path']),
        'output': str(output),
        'counts': projection['counts'],
        'projection_rejection_reasons': projection['rejection_reasons'],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--localization', type=Path, required=True)
    parser.add_argument('--plane', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = export_component_tracklets(args.run, args.localization, args.plane, args.output)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
