from collections import Counter
import json

import numpy as np

from .map_geometry import project
from .metrics import score


def component_candidates(root, components, retained):
    candidates = {}
    for component_id, component in sorted(components.items()):
        rows = {}
        candidates[component_id] = rows
        if component["status"] == "unsupported_plane":
            continue
        view = component["view"]
        path = root / f"view-{view.lower()}" / f"model_{component['model_id']:03}" / "all_projected_tracklets.jsonl"
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                tracklet_id = row["tracklet_id"]
                key = (view, tracklet_id)
                count = len(row["observations"])
                if (not count or count != row["projected_observations"] or tracklet_id in rows
                        or row["model_id"] != component["model_id"] or key not in retained):
                    raise ValueError(f"Invalid projected tracklet {key} in {path}.")
                rows[tracklet_id] = row
    return candidates


def metrics_for(groups, labels, projected, scope):
    result = score(groups, labels)
    result["projected_tracklets"] = projected
    result["recall_scope"] = scope
    return result


def chart_track(row, view, component_id, gt_id, matrix, source_url):
    observations = row["observations"]
    points = project([obs["map_xy"] for obs in observations], matrix).round(2).tolist()
    segments = []
    for observation, point in zip(observations, points, strict=True):
        if not segments or observation["starts_segment"]:
            segments.append([])
        segments[-1].append(point)
    start = observations[0]["relative_seconds"]
    return dict(id=f"{view}:{row['tracklet_id']}", view=view, component=component_id, gt_id=gt_id,
                first_frame=observations[0]["frame_id"], last_frame=observations[-1]["frame_id"],
                first_seconds=start, last_seconds=observations[-1]["relative_seconds"],
                source_url=f"{source_url}#t={start:.3f}" if source_url else None,
                projected_observations=len(observations), total_observations=row["total_observations"],
                center=project([row["median_map_xy"]], matrix)[0].round(2).tolist(), segments=segments)


def composition(tracks):
    known = Counter(track["gt_id"] for track in tracks if track["gt_id"] is not None)
    return {
        "ground_truth_counts": dict(sorted(known.items())),
        "unassigned_tracklets": len(tracks) - known.total(),
    }


def review_group(group_id, track_keys, component_for, candidates, labels, transforms, video_urls,
                 source_groups=None, noise=False):
    tracks = [
        chart_track(candidates[component_for[key]][key[1]], key[0], component_for[key],
                    labels[key], transforms[component_for[key]], video_urls.get(key[0]))
        for key in track_keys
    ]
    center = np.median([track["center"] for track in tracks], axis=0).round(2).tolist()
    return dict(id=group_id, tracks=tracks, center=center, noise=noise, source_groups=source_groups or [],
                **composition(tracks))


def write_json(path, data, *, compact=False):
    options = dict(separators=(",", ":")) if compact else dict(indent=2)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, **options) + "\n", encoding="utf-8")
    pending.replace(path)
