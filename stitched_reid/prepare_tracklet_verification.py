import argparse
import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from thermal_mosaic.io import identity, sha256, verify_identity
from thermal_mosaic.tracking_video import iter_tracking_frames


SAMPLE_TENTHS = (2, 5, 8)
BOX_SCALE = 1.30
OUTLINE_BGR = (0, 255, 0)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_run(run):
    index_path = run / "frame_index.json"
    directory = run / "tracklets"
    manifest = read_json(directory / "manifest.json")
    observations_path = directory / "observations.jsonl"
    if manifest["status"] != "complete":
        raise ValueError(f"Tracklet stage is incomplete: {directory}")
    if sha256(index_path) != manifest["frame_index_sha256"]:
        raise ValueError(f"Frame index differs from the tracklet stage input: {index_path}")
    if sha256(observations_path) != manifest["observations_sha256"]:
        raise ValueError(f"Tracklet observations differ from the manifest: {observations_path}")
    index = read_json(index_path)
    if identity(Path(index["video_path"])) != manifest["video_identity"]:
        raise ValueError(f"Video differs from the tracklet stage input: {index['video_path']}")
    tracks = defaultdict(dict)
    frame_count = len(index["frames"])
    with observations_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            tracklet_id = str(row["tracklet_id"])
            frame_id = row["frame_id"]
            if not 1 <= frame_id <= frame_count:
                raise ValueError(f"Tracklet {tracklet_id} has out-of-range frame {frame_id}")
            box = tuple(row["bbox_xywh"])
            previous = tracks[tracklet_id].setdefault(frame_id, box)
            if box != previous:
                raise ValueError(f"Tracklet {tracklet_id} has multiple boxes at frame {frame_id}")
    if len(tracks) != manifest["audit"]["retained_tracklet_count"]:
        raise ValueError(f"Tracklet count differs from the manifest: {directory}")
    return index, manifest, tracks


def choose_frames(frame_ids, index_frames):
    ticks = [index_frames[frame_id - 1]["pts_ticks"] for frame_id in frame_ids]
    first, last = ticks[0], ticks[-1]
    targets = [10 * first + tenth * (last - first) for tenth in SAMPLE_TENTHS]
    if len(frame_ids) < len(targets):
        if len(frame_ids) == 1:
            return frame_ids * len(targets)
        middle = min(frame_ids, key=lambda frame_id: abs(10 * index_frames[frame_id - 1]["pts_ticks"] - targets[1]))
        return [frame_ids[0], middle, frame_ids[-1]]
    best = [(0, ())] + [None] * len(targets)
    for frame_id, tick in zip(frame_ids, ticks):
        for count in range(len(targets), 0, -1):
            prefix = best[count - 1]
            if prefix is None:
                continue
            candidate = (prefix[0] + abs(10 * tick - targets[count - 1]), (*prefix[1], frame_id))
            if best[count] is None or candidate < best[count]:
                best[count] = candidate
    return list(best[-1][1])


def crop_geometry(box, width, height):
    if len(box) != 4 or not all(math.isfinite(value) for value in box) or min(box[2:]) <= 0:
        raise ValueError(f"Invalid predicted box: {box}")
    x, y, w, h = [Decimal(str(value)) for value in box]
    padding_fraction = (Decimal(str(BOX_SCALE)) - 1) / 2
    padx = padding_fraction * w
    pady = padding_fraction * h
    left = max(0, math.floor(x - padx))
    top = max(0, math.floor(y - pady))
    right = min(width, math.ceil(x + w + padx))
    bottom = min(height, math.ceil(y + h + pady))
    box_left = max(left, math.floor(x))
    box_top = max(top, math.floor(y))
    box_right = min(right, math.ceil(x + w))
    box_bottom = min(bottom, math.ceil(y + h))
    if box_right <= box_left or box_bottom <= box_top:
        raise ValueError(f"Predicted box has no intersection with the source frame: {box}")
    return [left, top, right, bottom], [box_left, box_top, box_right, box_bottom]


def write_crop(image, crop_xyxy, box_xyxy, path):
    left, top, right, bottom = crop_xyxy
    box_left, box_top, box_right, box_bottom = box_xyxy
    crop = image[top:bottom, left:right].copy()
    x0, y0 = box_left - left, box_top - top
    x1, y1 = box_right - left, box_bottom - top
    cv2.rectangle(crop, (x0 - 1, y0 - 1), (x1, y1), OUTLINE_BGR, 1)
    if (crop[y0:y1, x0:x1] != image[box_top:box_bottom, box_left:box_right]).any():
        raise ValueError(f"Crop outline altered pixels inside the predicted box: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), crop, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(f"Could not write {path}")


def prepare_view(view, run, bundle, staging, ffmpeg, threads):
    index, source, tracklets = read_run(run)
    frames = index["frames"]
    requests, selection = [], defaultdict(list)
    for number, (tracklet_id, boxes) in enumerate(sorted(tracklets.items()), 1):
        sample_ids = choose_frames(sorted(boxes), frames)
        samples = {}
        for position, frame_id in enumerate(sample_ids, 1):
            if frame_id in samples:
                continue
            path = f"crops/{view}/{number:06d}/{position:02d}.png"
            box = boxes[frame_id]
            crop_xyxy, box_xyxy = crop_geometry(box, index["width"], index["height"])
            selection[frame_id].append((crop_xyxy, box_xyxy, bundle / path))
            samples[frame_id] = {"path": path, "frame_id": frame_id,
                                 "timestamp_seconds": frames[frame_id - 1]["timestamp_seconds"],
                                 "bbox_xywh": box, "crop_xyxy": crop_xyxy}
        evidence = [samples[frame_id] for frame_id in sample_ids]
        requests.append({"view": view, "tracklet_id": tracklet_id, "request_id": f"{view}:{tracklet_id}",
                         "crops": [sample["path"] for sample in evidence], "frame_ids": sample_ids,
                         "distinct_frame_count": len(samples), "observed_frame_count": len(boxes),
                         "samples": evidence})
    log_path = staging / f"{view}.log"
    audit = None
    if selection:
        chosen_frames = [frames[frame_id - 1] for frame_id in sorted(selection)]
        with closing(iter_tracking_frames(index, chosen_frames, log_path, ffmpeg=ffmpeg, threads=threads)) as decoded:
            for frame, image in decoded:
                for geometry, box, path in selection[frame["frame_id"]]:
                    write_crop(image, geometry, box, path)
        audit = read_json(log_path.with_suffix(".log.verification.json"))
        if audit["status"] != "verified" or len(selection) != audit["yielded_frame_count"]:
            raise ValueError(f"Selected frame decoding failed verification: {view}")
    verify_identity(source["video_identity"])
    view_manifest = {
        "view": view,
        "tracklet_count": len(requests),
        "tracklets_with_repeated_frames": sum(row["distinct_frame_count"] < len(SAMPLE_TENTHS) for row in requests),
        "unique_crop_files": sum(row["distinct_frame_count"] for row in requests),
        "decoded_source_frames": len(selection),
        "all_decoded_pts_match_index": audit["all_pts_match_index"] if audit else None,
        "frame_index_sha256": source["frame_index_sha256"],
        "observations_sha256": source["observations_sha256"],
        "raster_width": index["width"],
        "raster_height": index["height"],
    }
    return requests, view_manifest


def main():
    parser = argparse.ArgumentParser()
    for flag in ("view-a", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--view-b", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tracklet-crops-", dir=output.parent) as directory:
        staging = Path(directory)
        bundle = staging / "input"
        bundle.mkdir()
        cv2.setNumThreads(1)
        views = [("view-a", args.view_a)]
        if args.view_b is not None:
            views.append(("view-b", args.view_b))
        workers = min(len(views), args.threads)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            jobs = [executor.submit(prepare_view, view, run.resolve(strict=True), bundle, staging,
                                    args.ffmpeg, args.threads // workers) for view, run in views]
            prepared = [job.result() for job in jobs]
        requests_path = bundle / "requests.jsonl"
        with requests_path.open("w", encoding="utf-8") as stream:
            for requests, _ in prepared:
                for row in requests:
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        summary = {"schema_version": 1, "requests": requests_path.name,
                   "requests_sha256": sha256(requests_path),
                   "sampling_quantiles": [value / 10 for value in SAMPLE_TENTHS],
                   "crop_bbox_dimension_scale": BOX_SCALE, "outline_rgb": list(reversed(OUTLINE_BGR)),
                   "outline_placement": "one pixel outside the raster-rounded box, clipped at crop edges",
                   "views": [manifest for _, manifest in prepared]}
        (bundle / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        bundle.rename(output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
