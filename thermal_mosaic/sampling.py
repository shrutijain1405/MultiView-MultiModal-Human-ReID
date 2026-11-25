"""Choose reproducible frame pairs from timestamps before image scoring."""

from __future__ import annotations

import bisect
import math
import random
import statistics
from typing import Any, Iterable


def sample_pairs(
    index: dict[str, Any],
    anchors: int = 12,
    lags: Iterable[float] = (0.2, 1.0),
    seed: int = 0,
    gap_factor: float = 1.5,
    max_gap_pairs: int = 3,
) -> dict[str, Any]:
    """Select duration-stratified, boundary, and timestamp-gap frame pairs.

    ``a`` and ``b`` are one-based frame IDs referencing the returned ``samples``.
    Temporal targets snap to the nearest eligible actual frame, with earlier
    frames winning ties. Targets outside the recorded timeline are skipped.
    Gap diagnostics are distinguished from ordinary pairs; if endpoints repeat,
    reasons merge and the gap classification takes priority. Selection never
    reads images or alignment scores.
    """
    for name, value in (("anchors", anchors), ("max_gap_pairs", max_gap_pairs)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not math.isfinite(gap_factor) or gap_factor < 1:
        raise ValueError("gap_factor must be finite and at least 1")
    requested_lags = [float(lag) for lag in lags]
    if any(not math.isfinite(lag) or lag <= 0 for lag in requested_lags):
        raise ValueError("lags must contain only finite positive separations")
    unique_lags = list(dict.fromkeys(requested_lags))
    frames = index.get("frames", [])
    if not frames:
        raise ValueError("Cannot sample an empty frame index")
    timestamps: list[float] = []
    for i, frame in enumerate(frames):
        if frame.get("frame_id") != i + 1:
            raise ValueError("Frame IDs must be consecutive and one-based in presentation order")
        try:
            timestamp = float(frame["timestamp_seconds"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Frame {i + 1} has no valid actual timestamp") from error
        if not math.isfinite(timestamp) or (timestamps and timestamp <= timestamps[-1]):
            raise ValueError("Frame timestamps must be finite and strictly increasing")
        timestamps.append(timestamp)
    first, last = timestamps[0], timestamps[-1]
    span = last - first
    # Floating-point tolerance only; never large enough to admit another frame.
    tolerance = max(1e-12, max(abs(first), abs(last), 1.0) * 1e-14)
    rng = random.Random(seed)
    selected: dict[tuple[int, int], dict[str, Any]] = {}
    skipped: list[dict[str, Any]] = []
    anchor_records: list[dict[str, Any]] = []

    def nearest(target: float, lo: int = 0, hi: int | None = None) -> int:
        hi = len(frames) if hi is None else hi
        insertion = bisect.bisect_left(timestamps, target, lo, hi)
        candidates = [i for i in (insertion - 1, insertion) if lo <= i < hi]
        if not candidates:
            raise ValueError("No eligible frame for the requested temporal target")
        nearest_distance = min(abs(timestamps[i] - target) for i in candidates)
        # Subtraction can make mathematically equal distances differ by an ulp.
        return min(i for i in candidates
                   if abs(timestamps[i] - target) <= nearest_distance + tolerance)

    def add_pair(a: int, b: int, lag: float | None, reason: str, kind: str) -> None:
        if a >= b:
            skipped.append({"reason": "no_later_distinct_frame", "request": reason,
                            "a": frames[a]["frame_id"], "requested_separation_seconds": lag})
            return
        key = (frames[a]["frame_id"], frames[b]["frame_id"])
        if key in selected:
            pair = selected[key]
            if reason not in pair["reasons"]:
                pair["reasons"].append(reason)
            if lag is not None and lag not in pair["requested_separations_seconds"]:
                pair["requested_separations_seconds"].append(lag)
            if kind == "timestamp_gap":
                pair["kind"] = kind
                pair["requested_separation_seconds"] = None
            skipped.append({"reason": "duplicate_pair_merged", "request": reason,
                            "a": key[0], "b": key[1], "requested_separation_seconds": lag})
            return
        selected[key] = {
            "a": key[0], "b": key[1],
            "requested_separation_seconds": lag,
            "requested_separations_seconds": [] if lag is None else [lag],
            "actual_separation_seconds": timestamps[b] - timestamps[a],
            "reasons": [reason], "kind": kind,
        }

    def from_anchor(a: int, lag: float, reason: str, kind: str) -> None:
        target = timestamps[a] + lag
        if a == len(frames) - 1 or target > last + tolerance:
            skipped.append({"reason": "target_after_video", "request": reason,
                            "a": frames[a]["frame_id"],
                            "target_timestamp_seconds": target,
                            "requested_separation_seconds": lag})
            return
        b = nearest(min(target, last), lo=a + 1)
        add_pair(a, b, lag, reason, kind)

    # Draw a time uniformly inside each duration stratum, then snap to a frame.
    # Multiple draws can legitimately snap to one frame in low-FPS footage.
    seen_anchors: set[int] = set()
    for number in range(anchors):
        lower = first + span * number / anchors
        upper = first + span * (number + 1) / anchors
        target = rng.uniform(lower, upper)
        a = nearest(target)
        duplicate = a in seen_anchors
        seen_anchors.add(a)
        anchor_records.append({
            "stratum": number + 1,
            "stratum_start_seconds": lower,
            "stratum_end_seconds": upper,
            "draw_timestamp_seconds": target,
            "frame_id": frames[a]["frame_id"],
            "timestamp_seconds": timestamps[a],
            "duplicate_anchor": duplicate,
        })
        for lag in unique_lags:
            from_anchor(a, lag, f"stratum_{number + 1}:lag_{lag:g}s", "stratified")

    # Start/end coverage uses explicit boundary requests, independent of seed.
    for lag in unique_lags:
        from_anchor(0, lag, f"beginning_boundary:lag_{lag:g}s", "boundary")
        target = last - lag
        reason = f"ending_boundary:lag_{lag:g}s"
        if len(frames) < 2 or target < first - tolerance:
            skipped.append({"reason": "target_before_video", "request": reason,
                            "b": frames[-1]["frame_id"],
                            "target_timestamp_seconds": target,
                            "requested_separation_seconds": lag})
        else:
            a = nearest(max(target, first), hi=len(frames) - 1)
            add_pair(a, len(frames) - 1, lag, reason, "boundary")

    intervals = [b - a for a, b in zip(timestamps, timestamps[1:])]
    typical_interval = statistics.median(intervals) if intervals else None
    gaps = []
    if typical_interval is not None:
        gaps = [
            (i, delta) for i, delta in enumerate(intervals)
            if delta > gap_factor * typical_interval + tolerance
        ]
        gaps.sort(key=lambda item: (-item[1], item[0]))
        for rank, (a, delta) in enumerate(gaps[:max_gap_pairs], start=1):
            add_pair(a, a + 1, None, f"timestamp_gap_rank_{rank}", "timestamp_gap")
    pairs = []
    for number, key in enumerate(sorted(selected), start=1):
        pair = selected[key]
        pair["pair_id"] = f"pair_{number:04d}"
        pairs.append(pair)
    # Retain anchor frames as samples even if their requested lags were infeasible.
    sample_ids = {frames[a]["frame_id"] for a in seen_anchors}
    sample_ids.update((frames[0]["frame_id"], frames[-1]["frame_id"]))
    sample_ids.update(pair[endpoint] for pair in pairs for endpoint in ("a", "b"))
    samples = [dict(frames[frame_id - 1]) for frame_id in sorted(sample_ids)]
    return {
        "samples": samples,
        "pairs": pairs,
        "selection": {
            "algorithm": "seeded duration strata plus boundaries and largest timestamp gaps",
            "selected_before_scoring": True,
            "timestamp_basis": "actual frame presentation timestamps",
            "seed": seed,
            "anchors_requested": anchors,
            "unique_stratified_anchor_count": len(seen_anchors),
            "anchors": anchor_records,
            "lags_seconds": unique_lags,
            "duplicate_lags_removed": len(requested_lags) - len(unique_lags),
            "start_timestamp_seconds": first,
            "end_timestamp_seconds": last,
            "presentation_span_seconds": span,
            "snap_policy": "nearest eligible actual frame; earlier frame wins ties",
            "gap_factor": gap_factor,
            "median_interval_seconds": typical_interval,
            "timestamp_gap_candidates": len(gaps),
            "max_gap_pairs": max_gap_pairs,
            "timestamp_gap_pairs": sum(p["kind"] == "timestamp_gap" for p in pairs),
            "ordinary_pairs": sum(p["kind"] != "timestamp_gap" for p in pairs),
            "pair_count": len(pairs),
            "sample_count": len(samples),
        },
        "skipped": skipped,
    }
