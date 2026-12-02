import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from thermal_mosaic.map_queries import _canvas
from thermal_mosaic.plane_geometry import _plane_basis

from .reference_box_backfill import camera_footprints, observed_boxes, observed_radii, reference_rows


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def group_memberships(groups):
    membership = {tuple(key): group for group, keys in groups.items() for key in keys}
    if len(membership) != sum(map(len, groups.values())):
        raise ValueError("A tracklet belongs to multiple groups.")
    return membership


def source_observations(rebuilt, views, membership):
    existing, observed = defaultdict(set), set()
    for view in views:
        observations = rebuilt / f"view-{view.lower()}" / "tracklets" / "observations.jsonl"
        for row in rows(observations):
            key = (view, row["tracklet_id"])
            if key in membership:
                existing[view, row["frame_id"]].add(membership[key])
                observed.add(key)
    if observed != membership.keys():
        raise ValueError("Some final group members have no confidence-retained observations.")
    return existing


def load_component(component, spec, spatial, rebuilt):
    view, model = spec["view"], spec["model_id"]
    native_dir = f"model_{model:03}"
    view_dir = rebuilt / f"view-{view.lower()}"
    component_dir = spatial / "components" / view_dir.name / native_dir
    localization = view_dir / "localization"
    if read(localization / "policy.json")["reference_model_id"] != model:
        localization = component_dir / "localization"
    policy = read(localization / "policy.json")
    if policy["reference_model_id"] != model:
        raise ValueError(f"Pose model does not match {component}.")
    plane_dir = view_dir / "projection" / "plane" / native_dir
    plane = read(plane_dir / "plane.json")
    width, height, bounds, spacing = _canvas(read(plane_dir / "render.json")["canvas"])
    origin, u, v, _ = _plane_basis(plane)
    poses, timestamps = {}, {}
    for row in rows(localization / "poses.jsonl"):
        if row["status"] in {"accepted", "fixed"}:
            frame = row["frame_id"]
            pose = row["world_to_camera"]
            poses[frame] = np.column_stack((pose["rotation"], pose["translation"]))
            timestamps[frame] = row["timestamp_seconds"]
    if not plane["valid"] or not poses:
        raise ValueError(f"Component {component} lacks a valid plane or poses.")
    return {
        "view": view, "island": spec["coordinate_group"], "camera": policy["camera"], "plane": plane,
        "poses": poses, "timestamps": timestamps, "size": (width, height),
        "bounds": bounds[:2], "spacing": spacing, "origin": origin, "basis": np.vstack((u, v)),
        "transform": np.asarray(spec["to_island_map_pixels"]),
        "tracklets": component_dir / "all_projected_tracklets.jsonl",
    }


def assign_chunks(candidates):
    groups = defaultdict(list)
    for row in candidates.values():
        groups[row["view"], row["group_id"], row["component"], row["method"]].append(row)
    for (view, group, component, method), records in sorted(groups.items()):
        ordered = sorted(records, key=lambda row: row["frame_id"])
        start = 0
        for end in range(1, len(ordered) + 1):
            if end < len(ordered) and ordered[end]["frame_id"] == ordered[end - 1]["frame_id"] + 1:
                continue
            first, last = ordered[start]["frame_id"], ordered[end - 1]["frame_id"]
            for row in ordered[start:end]:
                row["tracklet_id"] = f"gap:{view}:{component}:{group}:{method}:{first}"
                row["chunk_first_frame"], row["chunk_last_frame"] = first, last
            start = end


def reference_candidates(args, components, existing, membership, spatial_tracks):
    references, centers = observed_boxes(components, membership, spatial_tracks, rows)
    geometry = {name: camera_footprints(component) for name, component in components.items()}
    if args.group_radius_map_px is None:
        radii = observed_radii(components, references, centers, geometry)
    else:
        radii = dict.fromkeys(sorted({component["island"] for component in components.values()}),
                              args.group_radius_map_px)
    selected = {}
    for name, component in components.items():
        for row in reference_rows(name, component, references[name], centers, existing, radii[component["island"]],
                                  args.max_reference_gap_seconds, args.min_visible_fraction, geometry[name]):
            key = (row["view"], row["frame_id"], row["group_id"])
            rank = (row["reference_footprint_distance_map_px"], row["reference_temporal_gap_seconds"], name)
            if key not in selected or rank < selected[key][0]:
                selected[key] = (rank, row)
    return {key: row for key, (_, row) in selected.items()}, radii


def run(args):
    registration = read(args.spatial / "registration" / "registration.json")
    spatial_tracks = group_memberships(read(args.spatial / "comparison" / "groups.json")["after"])
    membership = group_memberships(read(args.final_groups)["groups"])
    components = {name: load_component(name, spec, args.spatial, args.rebuilt)
                  for name, spec in registration["components"].items() if spec["coordinate_group"] is not None}
    views = sorted({item["view"] for item in components.values()})
    existing = source_observations(args.rebuilt, views, membership)
    selected, radii = reference_candidates(args, components, existing, membership, spatial_tracks)
    assign_chunks(selected)
    generated = list(selected.values())
    summary = {
        "final_groups": str(args.final_groups),
        "generated_boxes": len(generated),
        "generated_chunks": len({row["tracklet_id"] for row in generated}),
        "counts_by_method": dict(Counter(row["method"] for row in generated)),
        "counts_by_view": dict(Counter(row["view"] for row in generated)),
        "counts_by_view_and_method": {view: dict(Counter(row["method"] for row in generated if row["view"] == view))
                                      for view in views},
        "registered_component_poses": {key: len(value["poses"]) for key, value in components.items()},
        "seed_support": dict(Counter(row["supporting_tracklets"] for row in generated)),
        "min_visible_fraction": args.min_visible_fraction,
        "mode": "reference",
        "group_radius_map_px": args.group_radius_map_px,
        "resolved_group_radii_map_px": radii,
        "max_reference_gap_seconds": args.max_reference_gap_seconds,
        "policy": (
            "Infer each stitched map's radius from the median observed distance between projected frame centers "
            "and their group centers. For a missing group box within that radius, rank original observed boxes "
            "from the same native component by the root mean square distance between corresponding footprint "
            "points. Break ties by timestamp difference, frame ID and tracklet ID. Warp the best visible "
            "reference box with the source pose, fitted ground plane and target pose."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".reference-backfill-") as temporary:
        pending = Path(temporary) / args.output.name
        pending.mkdir()
        with (pending / "boxes.jsonl").open("w") as handle:
            for key in sorted(selected):
                handle.write(json.dumps(selected[key], separators=(",", ":"), allow_nan=False) + "\n")
        (pending / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        pending.rename(args.output)
    keys = ("generated_boxes", "generated_chunks", "counts_by_method")
    print(json.dumps({key: summary[key] for key in keys}))


def main():
    parser = argparse.ArgumentParser(description="Fill missing group boxes using observed reference boxes and map poses.")
    for name in ("spatial", "rebuilt", "final-groups", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--results", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("reference",), default="reference", help=argparse.SUPPRESS)
    parser.add_argument("--group-radius-map-px", type=float)
    parser.add_argument("--max-reference-gap-seconds", type=float)
    parser.add_argument("--min-visible-fraction", type=float, default=.5)
    args = parser.parse_args()
    for value in (args.group_radius_map_px, args.max_reference_gap_seconds):
        if value is not None and (not math.isfinite(value) or value <= 0.):
            parser.error("Radius and reference time limits must be positive and finite.")
    if not 0. < args.min_visible_fraction <= 1.:
        parser.error("--min-visible-fraction must be in (0, 1].")
    if args.output.exists():
        parser.error("--output must be a new directory.")
    run(args)


if __name__ == "__main__":
    main()
