import argparse
from collections import Counter, defaultdict
from colorsys import hls_to_rgb
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from urllib.parse import quote

from .box_data import read_json, read_jsonl
from .metrics import load_labels
from thermal_mosaic.tracklet_eval_labels import _annotations_by_frame, _box, _check_pts, _frames, _tracklets_by_frame


VIEWS = ("A", "B")
FILL_DIRECTORY = "geometric-fill-reference-auto"
UNGROUPED = "#a4a7ad"
IDENTITY_PALETTE = (
    "#ffd44e", "#53dcff", "#ff71a5", "#5bdf89", "#ac8dff", "#ff834c",
    "#698dff", "#c9e34b", "#fa8ee9", "#20d9b6", "#ff6360", "#a5ca76",
    "#c481ee", "#ffb16f", "#a8f0dc", "#dc7699", "#6aa64d", "#e3a4ff",
    "#ffde9e", "#52b7b2", "#b9c1ff", "#eda363",
)


def color_palette(gt_ids, other_ids):
    used = {UNGROUPED}
    palettes = []
    for identities, predefined in ((gt_ids, iter(IDENTITY_PALETTE)), (other_ids, iter(()))):
        colors = {}
        serial = 0
        for identity in sorted(identities):
            color = next(predefined, UNGROUPED)
            while color in used:
                hue = (0.087 + serial * 0.61803398875) % 1
                level = (0.66, 0.79, 0.57)[serial % 3]
                color = "#" + "".join(f"{round(channel * 255):02x}" for channel in hls_to_rgb(hue, level, 0.82))
                serial += 1
            colors[identity] = color
            used.add(color)
        palettes.append(colors)
    return palettes


def write_data(directory, name, data, files):
    encoded = (json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    (directory / name).write_bytes(encoded)
    files[name] = {"bytes": len(encoded), "sha256": sha256(encoded).hexdigest()}
    return name


def box_row(bounds, identity):
    return [*(round(value, 4) for value in bounds), identity]


def load_view(workspace, dataset, filtered, view):
    folder = f"view-{view.lower()}"
    source = filtered / folder
    index = read_json(source / "frame_index.json")
    frames = _frames(index)
    width, height = index["width"], index["height"]
    if list(frames) != list(range(1, index["frame_count"] + 1)):
        raise ValueError(f"Nonsequential frame numbers in {source}.")
    if any((w, h) != (width, height) for _, w, h in frames.values()):
        raise ValueError(f"Raster size changes in {source}.")
    timing = [row["relative_seconds"] for row in index["frames"]]
    if timing[0] != 0 or any(left >= right for left, right in zip(timing, timing[1:])):
        raise ValueError(f"Media timeline is invalid in {source}.")

    video = (dataset / folder / "source_video.mp4").resolve(strict=True)
    if video != Path(index["video_path"]).resolve(strict=True):
        raise ValueError(f"Video source does not match the frame index for {view}.")
    truth, truth_counts, truth_enabled, truth_outside = _annotations_by_frame(
        read_json(dataset / folder / "ground_truth.json"), frames,
    )
    predictions, retained, _ = _tracklets_by_frame(
        read_jsonl(source / "tracklets" / "observations.jsonl"), frames, frames,
    )
    return {
        "frames": frames,
        "meta": {
            "video_url": "/" + quote(video.relative_to(workspace).as_posix(), safe="/"),
            "width": width, "height": height, "frame_count": len(frames),
            "duration_seconds": index["duration_seconds"],
            "counts": {
                "ground_truth": truth_counts.total(),
                "gt_enabled_rows_in_clip": truth_enabled, "gt_enabled_rows_outside_clip": truth_outside,
                "predictions": retained.total(), "retained_tracklets": len(retained),
            },
        },
        "timing": timing, "truth": truth, "truth_counts": truth_counts,
        "predictions": predictions, "retained": retained,
    }


def group_membership(groups, views, labels, gt_ids):
    membership = {}
    metadata = {}
    for group, pairs in sorted(groups.items()):
        votes = Counter()
        for view, tracklet in pairs:
            key = view, tracklet
            if key in membership or tracklet not in views[view]["retained"] or key not in labels:
                raise ValueError(f"Invalid final group membership for {view}:{tracklet}.")
            membership[key] = group
            identity = labels[key]
            if identity is not None:
                identity = str(identity)
                if identity not in gt_ids:
                    raise ValueError(f"Unknown GT identity {identity} in {view}:{tracklet}.")
                votes[identity] += 1
        winner = min(votes, key=lambda identity: (-votes[identity], identity)) if votes else None
        metadata[group] = {
            "gt_identity": winner, "verified_tracklets": votes.total(), "verified_votes": dict(sorted(votes.items())),
            "member_tracklets": len(pairs),
        }
    return membership, metadata


def geometry_frames(path, views, groups):
    result = {view: defaultdict(list) for view in VIEWS}
    methods = {view: Counter() for view in VIEWS}
    seen = set()
    for row in read_jsonl(path):
        view, frame, group = row["view"], row["frame_id"], row["group_id"]
        key = view, frame, group
        if key in seen or group not in groups or frame not in views[view]["frames"]:
            raise ValueError(f"Invalid geometry candidate on {view}:{frame} in group {group}.")
        seen.add(key)
        _check_pts(row["timestamp_seconds"], views[view]["frames"][frame][0], frame, "Gap-fill box")
        result[view][frame].append(box_row(_box(row, "bbox_xywh"), group))
        methods[view][row["method"]] += 1
    return result, methods, seen


def group_data(stage, files, root, groups, metadata, membership, views, policy):
    geometry, methods, keys = geometry_frames(root / FILL_DIRECTORY / "boxes.jsonl", views, groups)
    data = {"groups": metadata, "views": {}, "appearance_policy": policy}
    for view, source in views.items():
        predictions = {}
        counts = Counter()
        for frame, boxes in sorted(source["predictions"].items()):
            entries = []
            for tracklet, bounds in boxes:
                group = membership.get((view, tracklet))
                if (view, frame, group) in keys:
                    raise ValueError(f"Geometry duplicates an existing group box in {view}:{frame}.")
                counts["grouped" if group is not None else "ungrouped"] += 1
                entries.append(box_row(bounds, group))
            predictions[frame] = entries
        data["views"][view] = {
            "predictions_url": write_data(stage, f"{view}-predictions.json", predictions, files),
            "geometry_url": write_data(stage, f"{view}-geometry.json", dict(sorted(geometry[view].items())), files),
            "counts": {
                "grouped": counts["grouped"], "ungrouped": counts["ungrouped"], "geometry": methods[view].total(),
                "geometry_methods": dict(sorted(methods[view].items())),
            },
        }
    return data


def forced_appearance_policy(comparison):
    if comparison.get("mode") != "confidence-forced-recovery":
        raise ValueError("Expected a confidence-forced grouping report.")
    thresholds = comparison.get("fixed_thresholds")
    confidence = comparison.get("forced_recovery", {}).get("qwen_confidence_strictly_above")
    if not isinstance(thresholds, dict) or thresholds.keys() != {"recovery", "standalone"}:
        raise ValueError("Expected recovery and standalone cutoffs in the forced-recovery report.")
    standalone = thresholds["standalone"]
    if (thresholds["recovery"] is not None or type(confidence) not in (int, float) or not 0 <= confidence <= 1
            or (standalone is not None and (type(standalone) not in (int, float) or not -1 <= standalone <= 1))):
        raise ValueError("Invalid confidence-forced recovery policy.")
    return {"mode": comparison["mode"], "qwen_confidence_strictly_above": confidence,
            "recovery_cosine_cutoff": None, "standalone_cosine_cutoff": standalone}


def build(args):
    workspace = args.workspace.resolve(strict=True)
    views = {view: load_view(workspace, args.dataset, args.filtered, view) for view in VIEWS}
    labels = {**load_labels("A", args.labels_a), **load_labels("B", args.labels_b)}
    gt_ids = {identity for source in views.values() for identity in source["truth_counts"]}
    root = args.run / "visual-grouping"
    policy = forced_appearance_policy(read_json(root / "comparison.json"))
    groups = read_json(root / "final-groups.json")["groups"]
    membership, metadata = group_membership(groups, views, labels, gt_ids)
    unverified_ids = {group for group, row in metadata.items() if row["gt_identity"] is None}
    gt_colors, other_colors = color_palette(gt_ids, unverified_ids)
    for group, row in metadata.items():
        identity = row["gt_identity"]
        row["color"] = gt_colors[identity] if identity is not None else other_colors[group]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        pending = Path(tmp) / args.output.name
        stage = pending / "data"
        stage.mkdir(parents=True)
        files = {}
        index = {
            "schema_version": 2, "gt_colors": gt_colors, "ungrouped_color": UNGROUPED, "views": {},
            "color_policy": "Stable majority of verified member identities per final predicted group. Ties use the lowest identity label.",
            "timing_policy": "Exact indexed video-relative presentation timestamp in seconds. Array index plus one is the source frame number.",
        }
        for view, source in views.items():
            truth_rows = {frame: [box_row(bounds, identity) for identity, bounds in sorted(boxes)]
                          for frame, boxes in sorted(source["truth"].items())}
            index["views"][view] = {
                **source["meta"],
                "timing_url": write_data(stage, f"{view}-timing.json", source["timing"], files),
                "gt_url": write_data(stage, f"{view}-ground-truth.json", truth_rows, files),
            }
        index["final_groups"] = group_data(stage, files, root, groups, metadata, membership, views, policy)
        index["files"] = files
        write_data(stage, "index.json", index, {})
        assets = Path(__file__).with_name("final_group_video_overlay")
        for name in ("index.html", "review.css", "review.js"):
            copyfile(assets / name, pending / name)
        pending.rename(args.output)
    return index


def main():
    parser = argparse.ArgumentParser(description="Export frame-exact ground-truth and final-group video overlays.")
    for field in ("workspace", "dataset", "filtered", "run", "labels-a", "labels-b", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory.")
    build(args)


if __name__ == "__main__":
    main()
