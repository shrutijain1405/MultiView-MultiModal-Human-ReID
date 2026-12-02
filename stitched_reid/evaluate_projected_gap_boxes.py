import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .box_data import count_sum, map_components, members_by_view, read_json, read_jsonl
from .metrics import load_labels
from thermal_mosaic.tracklet_eval_labels import _annotations_by_frame, _box, _check_pts, _frames, _matches


VIEWS = ("A", "B")
REFERENCE_METHOD = "warped_reference"
OUTCOMES = (
    "recovered_gt", "baseline_overlap", "competing_candidate", "unmatched", "unannotated",
)
BOX_COUNTS = ("boxes", "boxes_on_annotated_frames", "boxes_on_unannotated_frames")
FRAME_COUNTS = ("frames", "annotated_frames", "frames_without_grouped_source_boxes",
                "annotated_frames_without_grouped_source_boxes")
RECOVERY_FRAMES = ("annotated_frames_with_recovered_gt", "annotated_empty_baseline_frames_with_recovered_gt")


def ratios(counts):
    marks = {key: counts.get(key, 0) for key in ("true_positives", "false_positives", "false_negatives")}
    tp, fp, fn = marks.values()
    return {**marks, "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None}


def add_detection_counts(counts, predictions, matches, truth_count):
    counts["true_positives"] += matches
    counts["false_positives"] += predictions - matches
    counts["false_negatives"] += truth_count - matches


def new_backfill_counts():
    return {
        "detections": Counter(),
        "added": dict.fromkeys(BOX_COUNTS + FRAME_COUNTS, 0),
        "preserve_baseline": dict.fromkeys(OUTCOMES + RECOVERY_FRAMES, 0),
        "methods": {
            REFERENCE_METHOD: {"added": dict.fromkeys(BOX_COUNTS, 0), "preserve_baseline": dict.fromkeys(OUTCOMES, 0),
                     "recovered_group_identity": Counter()}
        },
    }


def matches(truth, predictions):
    return {prediction_id: casualty for casualty, prediction_id, _ in _matches(truth, predictions)} if truth and predictions else {}


def recovery_outcome(prediction, recovered, remaining, already_matched, truth_boxes):
    pred_id, _ = prediction
    if pred_id in recovered:
        outcome, target = "recovered_gt", recovered[pred_id]
    elif candidates := matches(remaining, [prediction]):
        outcome, target = "competing_candidate", candidates[pred_id]
    elif candidates := matches(already_matched, [prediction]):
        outcome, target = "baseline_overlap", candidates[pred_id]
    else:
        outcome, target = "unmatched", None
    return {
        "outcome": outcome,
        "matched_casualty_id": target,
        "matched_gt_bbox_xywh": truth_boxes.get(target),
    }


def group_identity(casualty, labels, group):
    candidates = labels.get(group, set())
    if not candidates:
        return "group_without_verified_identity"
    if casualty not in candidates:
        return "different_verified_identity"
    return "same_verified_identity" if len(candidates) == 1 else "mixed_group_including_recovered_identity"


def evaluate_backfill(statistics, rows, truth, baseline, baseline_matches, group_labels):
    if not rows:
        if truth:
            add_detection_counts(statistics["detections"], len(baseline), len(baseline_matches), len(truth))
        return {}

    statistics["added"]["frames"] += 1
    statistics["added"]["annotated_frames"] += bool(truth)
    statistics["added"]["frames_without_grouped_source_boxes"] += not baseline
    statistics["added"]["annotated_frames_without_grouped_source_boxes"] += bool(truth) and not baseline
    predictions = [(row["tracklet_id"], row["bbox_xywh"]) for row in rows]
    if truth:
        rematched = matches(truth, baseline + predictions)
        add_detection_counts(statistics["detections"], len(baseline) + len(rows), len(rematched), len(truth))
        existing_casualties = set(baseline_matches.values())
        remaining = [(tid, box) for tid, box in truth if tid not in existing_casualties]
        already_matched = [(tid, box) for tid, box in truth if tid in existing_casualties]
        recovered = matches(remaining, predictions)
        truth_boxes = dict(truth)
        statistics["preserve_baseline"]["annotated_frames_with_recovered_gt"] += bool(recovered)
        statistics["preserve_baseline"]["annotated_empty_baseline_frames_with_recovered_gt"] += bool(recovered) and not baseline

    outcomes = {}
    for row, prediction in zip(rows, predictions, strict=True):
        pred_id, _ = prediction
        entry = statistics["methods"][row["method"]]
        for counts in (statistics["added"], entry["added"]):
            counts["boxes"] += 1
            counts["boxes_on_annotated_frames"] += bool(truth)
            counts["boxes_on_unannotated_frames"] += not truth
        if truth:
            result = recovery_outcome(prediction, recovered, remaining, already_matched, truth_boxes)
            result["matched_casualty_id_after_rematch"] = rematched.get(pred_id)
            if result["outcome"] == "recovered_gt" and group_labels is not None:
                identity = group_identity(result["matched_casualty_id"], group_labels, row["group_id"])
                result["recovered_group_identity"] = identity
                entry["recovered_group_identity"][identity] += 1
        else:
            result = {"outcome": "unannotated"}
        statistics["preserve_baseline"][result["outcome"]] += 1
        entry["preserve_baseline"][result["outcome"]] += 1
        outcomes[pred_id] = result
    return outcomes


def baseline_by_frame(filtered_rows, frames, member_groups):
    predictions, groups = defaultdict(list), defaultdict(set)
    seen = set()
    retained = set()
    for row in filtered_rows:
        track = row["tracklet_id"]
        retained.add(track)
        if track not in member_groups:
            continue
        fid = row["frame_id"]
        if fid not in frames or (fid, track) in seen:
            raise ValueError(f"Invalid retained source row for frame {fid}, tracklet {track}.")
        seen.add((fid, track))
        _check_pts(row["timestamp_seconds"], frames[fid][0], fid, "Tracklet")
        predictions[fid].append((track, _box(row, "bbox_xywh")))
        groups[fid].add(member_groups[track])
    if not member_groups.keys() <= retained:
        raise ValueError("A final group references an excluded or absent tracklet.")
    return predictions, groups


def validate_reference(row, frames, parts, member_groups, source_predictions):
    frame = row["reference_frame_id"]
    track = row["reference_tracklet_id"]
    component = row["seed_source_component"]
    if (component not in parts or frame not in parts[component][1]
            or frame == row["frame_id"] or member_groups.get(track) != row["group_id"]):
        raise ValueError(f"Warped reference is absent, unregistered, or assigned to another group: {row}.")
    _check_pts(row["reference_timestamp_seconds"], frames[frame][0], frame, "Warped reference")
    source_box = _box(row, "reference_bbox_xywh")
    if (track, source_box) not in source_predictions.get(frame, ()):
        raise ValueError(f"Warped reference box differs from the saved tracklet: {row}.")


def generated_by_frame(rows, frames, parts, registration, known_groups, source_groups, source_predictions,
                       member_groups):
    proposals = defaultdict(list)
    seen_groups, seen_ids = set(), set()
    for row in rows:
        fid, group, track = row["frame_id"], row["group_id"], row["tracklet_id"]
        component, source_component = row["component"], row["seed_source_component"]
        if (group not in known_groups or row["method"] != REFERENCE_METHOD
                or component not in parts or fid not in parts[component][1]):
            raise ValueError(f"Generated box has an unknown group, method or registered frame: {row}.")
        island = parts[component][0]
        source = registration.get(source_component, {})
        if row["island"] != island or source.get("coordinate_group") != island or not source.get("image"):
            raise ValueError(f"Generated box seed crosses disconnected components: {row}.")
        if (fid, group) in seen_groups or group in source_groups.get(fid, ()):
            raise ValueError(f"Generated box duplicates a frame and group: {row}.")
        if ((fid, track) in seen_ids or any(tid == track for tid, _ in source_predictions.get(fid, ()))):
            raise ValueError(f"Generated prediction ID is reused on one frame: {row}.")
        seen_groups.add((fid, group))
        seen_ids.add((fid, track))
        _check_pts(row["timestamp_seconds"], frames[fid][0], fid, "Generated box")
        _box(row, "bbox_xywh")
        validate_reference(row, frames, parts, member_groups, source_predictions)
        proposals[fid].append(row)
    return proposals


def audit_view(args, view, groups, group_labels, registration, rows, evidence):
    name = f"view-{view.lower()}"
    filtered = args.filtered / name
    frames = _frames(read_json(filtered / "frame_index.json"))
    truth, _, _, _ = _annotations_by_frame(read_json(args.dataset / name / "ground_truth.json"), frames)
    member_groups = {
        track: group for group, members in groups.items() for member_view, track in members if member_view == view
    }
    filtered_rows = list(read_jsonl(filtered / "tracklets" / "observations.jsonl"))
    baseline, existing = baseline_by_frame(filtered_rows, frames, member_groups)
    parts = map_components(view, frames, args.filtered, args.spatial)
    registered = set().union(*(item[1] for item in parts.values()))
    annotated = registered & truth.keys()
    proposals = generated_by_frame(rows, frames, parts, registration, groups, existing, baseline, member_groups)
    result = {
        "registered_frames": len(registered),
        "annotated_registered_frames": len(annotated),
        "unannotated_registered_frames": len(registered - annotated),
        "ground_truth_boxes": sum(len(truth[fid]) for fid in annotated),
        "baseline": {"detections": Counter(),
                     "registered_frames_without_boxes": len(registered - baseline.keys()),
                     "annotated_registered_frames_without_boxes": len(annotated - baseline.keys())},
        "all_projected": new_backfill_counts(),
    }

    for fid in sorted(registered):
        gt = truth.get(fid, ())
        source = baseline.get(fid, [])
        additions = proposals.get(fid, ())
        baseline_matches = matches(gt, source)
        if gt:
            add_detection_counts(result["baseline"]["detections"], len(source), len(baseline_matches), len(gt))
        outcomes = evaluate_backfill(result["all_projected"], additions, gt, source, baseline_matches, group_labels)
        for row in additions:
            outcome = outcomes[row["tracklet_id"]]
            record = {**row, **outcome, "scenarios": {"all_projected": outcome}}
            evidence.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    return result


def finalize(counts):
    baseline = counts["baseline"]["detections"] = ratios(counts["baseline"]["detections"])
    gt_count = counts["ground_truth_boxes"]
    row = counts["all_projected"]
    current = row["detections"] = ratios(row["detections"])
    row["delta"] = {key: current[key] - baseline[key] for key in ("true_positives", "false_positives", "false_negatives")}
    for key in ("precision", "recall"):
        row["delta"][f"{key}_pp"] = (
            100 * (current[key] - baseline[key]) if current[key] is not None and baseline[key] is not None else None
        )
    stable = row["preserve_baseline"]
    stable["unmatched_on_annotated_frames"] = sum(stable[key] for key in ("baseline_overlap", "competing_candidate", "unmatched"))
    baseline_misses = baseline["false_negatives"]
    stable["fraction_of_baseline_misses_recovered"] = stable["recovered_gt"] / baseline_misses if baseline_misses else None
    if (current["true_positives"] + current["false_negatives"] != gt_count
            or stable["recovered_gt"] + stable["unmatched_on_annotated_frames"]
               != row["added"].get("boxes_on_annotated_frames", 0)
            or stable["unannotated"] != row["added"].get("boxes_on_unannotated_frames", 0)):
        raise ValueError("Backfill counts do not reconcile.")
    return counts


def main():
    parser = argparse.ArgumentParser(description="Evaluate boxes generated by geometric tracklet gap filling.")
    for name in ("dataset", "filtered", "spatial", "final", "generated", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--view-a-labels", type=Path)
    parser.add_argument("--view-b-labels", type=Path)
    args = parser.parse_args()
    if bool(args.view_a_labels) != bool(args.view_b_labels):
        parser.error("Supply both view label paths to enable group-identity diagnostics.")

    groups = read_json(args.final)["groups"]
    members = members_by_view(groups)
    if not set(members) <= set(VIEWS):
        raise ValueError("Unsupported view in final group membership.")
    group_labels = None
    if args.view_a_labels:
        labels = {**load_labels("A", args.view_a_labels), **load_labels("B", args.view_b_labels)}
        group_labels = {
            group: {identity for member in tracks if (identity := labels.get(tuple(member))) is not None}
            for group, tracks in groups.items()
        }
    registration = read_json(args.spatial / "registration" / "registration.json")["components"]
    by_view = defaultdict(list)
    for row in read_jsonl(args.generated):
        view = row["view"]
        if view not in VIEWS:
            raise ValueError(f"Unsupported view {view} in generated boxes.")
        by_view[view].append(row)

    args.output.mkdir(parents=True, exist_ok=True)
    pending = args.output / "box-evidence.tmp"
    with pending.open("w", encoding="utf-8") as evidence:
        views = {
            view: audit_view(args, view, groups, group_labels, registration, by_view[view], evidence)
            for view in VIEWS
        }
    result = {
        "definition": {
            "baseline": "Original source-video boxes from confidence-retained tracklets in the supplied final groups.",
            "scope": "Unique source frames with a usable pose on one or more rendered components, counted once per view.",
            "annotated_frames": "Only frames with one or more enabled, deduplicated GT boxes supply detection TP, FP and FN. Unannotated frames are reported separately.",
            "detections": "Ordinary one-to-one matching re-evaluated with added boxes. IoU at least 0.50 or prediction fully contained by the ground-truth box.",
            "preserve_baseline": "Keep the baseline GT assignments fixed and match added boxes only to residual GT. An unmatched addition may overlap an existing assignment, compete for an unmatched GT box, or have no eligible GT match.",
            "identity_diagnostic": "When labels are supplied, describe whether a recovered GT casualty agrees with the verified member identities of its predicted group.",
        },
        "total": finalize(count_sum(views.values())),
        "views": {view: finalize(counts) for view, counts in views.items()},
    }
    summary = args.output / "evaluation.tmp"
    summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(args.output / "box-evidence.jsonl")
    summary.replace(args.output / "evaluation.json")


if __name__ == "__main__":
    main()
