from collections import defaultdict
import json


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def members_by_view(groups):
    members = defaultdict(set)
    for group in groups.values():
        for view, tracklet in group:
            if tracklet in members[view]:
                raise ValueError(f"Tracklet {view}:{tracklet} belongs to two groups.")
            members[view].add(tracklet)
    return members


def map_components(view, frames, filtered, spatial):
    view_folder = f"view-{view.lower()}"
    models = read_json(filtered / view_folder / "sfm" / "colmap" / "summary.json")["models"]
    model_frames = {model["model_id"]: set(model["registered_frame_ids"]) for model in models}
    component_paths = spatial / "components" / view_folder
    primary = filtered / view_folder / "localization"
    primary_model = read_json(primary / "summary.json")["model_id"]
    registration = read_json(spatial / "registration" / "registration.json")
    mapped = {}
    for name, row in registration["components"].items():
        if row["view"] != view or not row["image"]:
            continue
        model_id = row["model_id"]
        component = component_paths / f"model_{model_id:03d}"
        poses_dir = primary if model_id == primary_model else component / "localization"
        poses = set()
        for pose in read_jsonl(poses_dir / "poses.jsonl"):
            frame_id = pose["frame_id"]
            if pose["model_id"] != model_id or pose["timestamp_seconds"] != frames[frame_id][0]:
                raise ValueError(f"Pose index mismatch in {name}, frame {frame_id}.")
            if pose["status"] in ("fixed", "accepted"):
                if frame_id in poses or pose["world_to_camera"] is None:
                    raise ValueError(f"Invalid usable pose in {name}, frame {frame_id}.")
                poses.add(frame_id)
        keys = model_frames[model_id]
        if not keys <= poses:
            raise ValueError(f"Some registered keyframes lack a usable pose in {name}.")
        projected = {}
        for track in read_jsonl(component / "all_projected_tracklets.jsonl"):
            if track["model_id"] != model_id:
                raise ValueError(f"Projection model mismatch in {name}.")
            for observation in track["observations"]:
                frame_id = observation["frame_id"]
                key = frame_id, track["tracklet_id"]
                if frame_id not in poses or key in projected:
                    raise ValueError(f"Invalid projection in {name} for {key}.")
                projected[key] = tuple(observation["bbox_xywh"])
        mapped[name] = (row["coordinate_group"], poses, keys, projected)
    return mapped


def count_sum(rows):
    totals = {}
    for row in rows:
        for key, value in row.items():
            if isinstance(value, dict):
                totals[key] = count_sum((totals.get(key, {}), value))
            else:
                totals[key] = totals.get(key, 0) + value
    return totals
