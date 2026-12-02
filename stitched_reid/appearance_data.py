from collections import defaultdict
from contextlib import closing
import json
import math

import cv2

from .prepare_tracklet_verification import read_json
from thermal_mosaic.io import sha256, verify_identity
from thermal_mosaic.tracking_video import iter_tracking_frames


def read_scores(path, views):
    scores = {}
    source_views = {f"view-{view.lower()}": view for view in views}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = source_views[row["view"]], row["tracklet_id"]
            score = row["score_yes"]
            if key in scores or not isinstance(score, (float, int)) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Invalid Qwen score for {key}")
            scores[key] = row
    return scores


def validate_score_coverage(tracklets, scores):
    if tracklets != scores.keys():
        raise ValueError(
            'Mapped views and Qwen scores must cover the same size-filtered tracklets. '
            f'Scored tracklets missing from the mapped-view inputs ({len(scores.keys() - tracklets)}). '
            f'Mapped-view tracklets without a score ({len(tracklets - scores.keys())}). '
            'Prepare the views with all size-filtered observations.'
        )


def write_view_crops(view, source, crops, staging, bundle, ffmpeg, threads):
    index, provenance, _ = source
    selection = defaultdict(list)
    for crop in crops:
        selection[crop["frame_id"]].append(crop)
    if not selection:
        return {"unique_frames": 0, "crops": 0}
    frames = [index["frames"][frame_id - 1] for frame_id in sorted(selection)]
    log = staging / f"{view}.log"
    with closing(iter_tracking_frames(index, frames, log, ffmpeg=ffmpeg, threads=threads)) as decoded:
        for frame, image in decoded:
            for crop in selection[frame["frame_id"]]:
                left, top, right, bottom = crop["crop_xyxy"]
                path = bundle / crop["path"]
                path.parent.mkdir(exist_ok=True, parents=True)
                if not cv2.imwrite(str(path), image[top:bottom, left:right]):
                    raise OSError(f"Could not write {path}")
                crop["sha256"] = sha256(path)
    audit = read_json(log.with_suffix(".log.verification.json"))
    if audit["status"] != "verified" or not audit["all_pts_match_index"] or len(selection) != audit["yielded_frame_count"]:
        raise ValueError(f"Could not verify decoded source frames for view {view}")
    verify_identity(provenance["video_identity"])
    return {"unique_frames": len(frames), "crops": len(crops), "all_pts_match_index": True,
            "frame_index_sha256": provenance["frame_index_sha256"],
            "observations_sha256": provenance["observations_sha256"]}
