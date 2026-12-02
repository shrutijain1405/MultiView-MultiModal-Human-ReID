import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from .evaluate_tracklet_recovery import UNPROJECTED_QUERY_SCOPE, appearance_query_cohort
from .appearance_data import read_scores, write_view_crops
from .prepare_tracklet_verification import crop_geometry, read_json, read_run
from thermal_mosaic.io import sha256


TIGHT_CROP_POLICY = "Use the frame-clipped predicted box, with no padding, masks or marks."
TIGHT_SAMPLE_POLICY = (
    "Keep the three original Qwen sample frames in their original order. "
    "Add the observation nearest in PTS to the midpoint of each pair of consecutive original "
    "samples, resolving ties by earlier frame ID. Use unused observed frames until exhausted, "
    "then permit repetitions from observed frames on short tracklets."
)


def retained_keys(input_views, scores, threshold):
    retained = {(view, tracklet_id) for view, (_, _, tracks) in input_views.items() for tracklet_id in tracks}
    expected = {key for key, row in scores.items() if row["score_yes"] >= threshold}
    if retained != expected:
        raise ValueError(
            f"Confidence-filtered inputs do not match saved scores at {threshold:g}: "
            f"{len(retained - expected)} unexpected and {len(expected - retained)} missing tracklets"
        )
    return retained


def prepare_gallery(spatial, scores, retained, main_island):
    gallery, grouped, islands = {}, set(), set()
    for group in sorted(spatial["final_group_sources"], key=lambda row: row["id"]):
        group_id = group["id"]
        members = [tuple(member) for member in group["tracklets"]]
        if (not members or group_id in gallery or group["tracklets"] != spatial["after"].get(group_id)
                or len(set(members)) != len(members) or grouped.intersection(members)
                or not set(members).issubset(retained)):
            raise ValueError(f"Inconsistent retained membership for {group_id}")
        representative = min(members, key=lambda key: (-scores[key]["score_yes"], key))
        gallery[group_id] = representative
        grouped.update(members)
        islands.add(group["island"])
    declared_main = (spatial.get("appearance_query_scope") == UNPROJECTED_QUERY_SCOPE
                     and main_island == spatial.get("main_island"))
    if set(gallery) != set(spatial["after"]) or (main_island not in islands and not declared_main):
        raise ValueError("Spatial group memberships must cover all final groups and include the main island")
    return gallery, grouped


def prepare_samples(index, observations, score, group_id, number):
    width, height = index["width"], index["height"]
    samples = score["samples"]
    if len(samples) != 3 or [sample["frame_id"] for sample in samples] != score["frame_ids"]:
        raise ValueError(f"Expected the three original Qwen samples for {group_id}")
    view = score["view"].removeprefix("view-").upper()
    crops = []
    for rank, sample in enumerate(samples, 1):
        frame_id = sample["frame_id"]
        box = observations.get(frame_id)
        if box is None or tuple(sample["bbox_xywh"]) != box:
            raise ValueError(f"Qwen sample diverges from retained observations for {group_id} at frame {frame_id}")
        padded, tight = crop_geometry(box, width, height)
        frame = index["frames"][frame_id - 1]
        if padded != sample["crop_xyxy"] or frame["timestamp_seconds"] != sample["timestamp_seconds"]:
            raise ValueError(f"Qwen crop geometry or timestamp differs for {group_id} at frame {frame_id}")
        crops.append({
            "id": f"{group_id}/{rank:02d}", "path": f"images/{number:04d}/{rank:02d}.png",
            "view": view, "tracklet_id": score["tracklet_id"],
            "frame_id": frame_id, "timestamp_seconds": frame["timestamp_seconds"],
            "qwen_score_yes": score["score_yes"], "bbox_xywh": box,
            "crop_xyxy": tight, "baseline_sample": True,
        })
    frames = index["frames"]
    original_ids = score["frame_ids"]
    unused = set(observations).difference(original_ids)
    ticks = {frame_id: frames[frame_id - 1]["pts_ticks"] for frame_id in observations}
    for rank, (before, after) in enumerate(zip(original_ids, original_ids[1:]), 4):
        midpoint_twice = ticks[before] + ticks[after]
        frame_id = min(unused or observations,
                       key=lambda candidate: (abs(2 * ticks[candidate] - midpoint_twice), candidate))
        unused.discard(frame_id)
        box = observations[frame_id]
        _, tight = crop_geometry(box, width, height)
        crops.append({
            "id": f"{group_id}/{rank:02d}", "path": f"images/{number:04d}/{rank:02d}.png",
            "view": view, "tracklet_id": score["tracklet_id"],
            "frame_id": frame_id, "timestamp_seconds": frames[frame_id - 1]["timestamp_seconds"],
            "qwen_score_yes": score["score_yes"], "bbox_xywh": box, "crop_xyxy": tight,
            "baseline_sample": False,
        })
    return crops


def embedding_id(key):
    view, tracklet_id = key
    return f"{view}:{tracklet_id}"


def main():
    parser = argparse.ArgumentParser()
    for flag in ("groups", "scores", "view-a", "view-b", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--main-island", required=True)
    parser.add_argument("--confidence-threshold", type=float, default=0.10)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    threshold = args.confidence_threshold
    if args.threads < 1 or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        parser.error("threads must be positive and the confidence threshold between zero and one")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    input_views = {view: read_run(path.resolve(strict=True))
                   for view, path in (("A", args.view_a), ("B", args.view_b))}
    scores = read_scores(args.scores, input_views)
    retained = retained_keys(input_views, scores, threshold)
    spatial = read_json(args.groups)
    gallery, grouped = prepare_gallery(spatial, scores, retained, args.main_island)
    scope, projected, eligible_queries = appearance_query_cohort(spatial, retained, grouped)
    queries = sorted(eligible_queries)
    requested = sorted(set(queries) | set(gallery.values())) if gallery else []
    groups = []
    crops_by_view = defaultdict(list)
    for number, key in enumerate(requested, 1):
        view, tracklet_id = key
        index, _, tracks = input_views[view]
        group_id = embedding_id(key)
        crops = prepare_samples(index, tracks[tracklet_id], scores[key], group_id, number)
        groups.append({"id": group_id, "view": view, "tracklet_id": tracklet_id,
                       "qwen_score_yes": scores[key]["score_yes"], "crops": crops})
        crops_by_view[view].extend(crops)

    cv2.setNumThreads(1)
    with TemporaryDirectory(prefix=".tracklet-recovery-crops-", dir=output.parent) as directory:
        staging = Path(directory)
        bundle = staging / "bundle"
        bundle.mkdir()
        workers = min(args.threads, len(input_views))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {view: pool.submit(write_view_crops, view, source, crops_by_view[view], staging, bundle,
                                      args.ffmpeg, args.threads // workers)
                    for view, source in input_views.items()}
            audits = {view: job.result() for view, job in jobs.items()}
        crop_count = 5
        counts = {"score_records": len(scores), "retained_tracklets": len(retained),
                  "grouped_tracklets": len(grouped), "queries": len(queries),
                  "gallery_groups": len(gallery), "embedded_tracklets": len(requested),
                  "crops": crop_count * len(requested)}
        manifest = {
            "schema_version": 1, "main_island": args.main_island,
            "confidence_threshold": threshold, "crop_bbox_dimension_scale": 1.0,
            "crops_per_tracklet": crop_count, "groups": groups,
            "gallery": {group_id: embedding_id(key) for group_id, key in gallery.items()},
            "queries": [embedding_id(key) for key in queries],
            "counts": counts, "source_groups_sha256": sha256(args.groups),
            "qwen_scores_sha256": sha256(args.scores), "source_views": audits,
            "crop_policy": TIGHT_CROP_POLICY, "sample_policy": TIGHT_SAMPLE_POLICY,
            "gallery_policy": "Highest saved Qwen confidence within each spatial group, ties by view and tracklet ID.",
        }
        counts["tracklets_with_repeated_frames"] = sum(
            len({crop["frame_id"] for crop in group["crops"]}) < crop_count for group in groups
        )
        manifest["appearance_query_scope"] = scope
        counts["projected_dbscan_noise_tracklets"] = len(projected - grouped)
        with (bundle / "manifest.json").open("w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.write("\n")
        bundle.rename(output)
    print(json.dumps({"output": str(output), "counts": counts, "source_views": audits}, indent=2))


if __name__ == "__main__":
    main()
