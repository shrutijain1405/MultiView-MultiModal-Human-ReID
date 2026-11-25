"""Read a video's decoded presentation timestamps without assuming a frame rate."""

from __future__ import annotations

import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any


def _number(value: Any) -> float | None:
    if value in (None, "", "N/A"):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _positive_int(value: Any) -> int | None:
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def _bit_depth(stream: dict[str, Any]) -> tuple[int | None, str | None]:
    """Return component depth, never bits-per-pixel (e.g. RGB24 is 8-bit)."""
    reported = _positive_int(stream.get("bits_per_raw_sample"))
    if reported is not None:
        return reported, "bits_per_raw_sample"
    pixel_format = str(stream.get("pix_fmt", ""))
    # Standard integer planar formats explicitly encode component depth.
    match = re.search(r"(?:p|gray|ya)(9|10|12|14|16)(?:le|be)?$", pixel_format)
    if match:
        return int(match.group(1)), "pixel_format"
    if re.fullmatch(r"p[024]?(?:10|12|16)(?:le|be)", pixel_format):
        return int(re.search(r"(10|12|16)", pixel_format).group(1)), "pixel_format"
    if pixel_format in {"rgb48le", "rgb48be", "bgr48le", "bgr48be", "rgba64le", "rgba64be", "bgra64le", "bgra64be"}:
        return 16, "pixel_format"
    if pixel_format in {"gray", "gray8", "rgb24", "bgr24", "rgba", "bgra", "argb", "abgr", "rgb0", "bgr0", "0rgb", "0bgr", "nv12", "nv21", "nv16", "nv24", "nv42", "yuyv422", "uyvy422", "gbrp", "gbrap", "pal8"}:
        return 8, "pixel_format"
    if re.fullmatch(r"yuva?j?\d+p", pixel_format):
        return 8, "pixel_format"
    return None, None


def probe_video(video: Path, ffprobe: str = "ffprobe", threads: int = 2) -> dict[str, Any]:
    """Index the first video stream in decoded presentation order.

    ``frame_id`` is one-based. Coordinates retain the encoded raster dimensions:
    ffprobe does not autorotate frames; rotation and sample aspect ratio are
    exposed as metadata so extraction can likewise use ``-noautorotate``.
    Missing, duplicate, or backwards PTS and changing raster sizes are errors.
    A reported FPS is metadata only and is never used to generate timestamps.
    """
    video = Path(video).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video does not exist or is not a file: {video}")
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise ValueError("threads must be a positive integer")
    # Restrict long-video output to timestamp/raster fields and useful metadata.
    # In particular, do not retain unrelated per-frame side data or payloads.
    entries = (
        "frame=media_type,pts,pts_time,pkt_pts,pkt_pts_time,duration,duration_time,"
        "pkt_duration,pkt_duration_time,width,height:frame_side_data=:"
        "stream=index,codec_type,codec_name,width,height,time_base,pix_fmt,"
        "bits_per_raw_sample,bits_per_sample,sample_aspect_ratio,display_aspect_ratio,"
        "avg_frame_rate,r_frame_rate,duration:stream_tags=rotate:"
        "stream_side_data=rotation:format=duration"
    )
    command = [
        str(ffprobe), "-v", "error", "-threads", str(threads),
        "-select_streams", "v:0", "-show_frames", "-show_streams",
        "-show_format", "-show_entries", entries, "-of", "json", str(video),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except FileNotFoundError as error:
        raise RuntimeError(f"ffprobe executable was not found: {ffprobe}") from error
    if result.returncode:
        detail = result.stderr.strip()[-4000:] or "no diagnostic output"
        raise RuntimeError(f"ffprobe failed for {video}: {detail}")
    try:
        document = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError("ffprobe returned invalid JSON") from error
    streams = [s for s in document.get("streams", []) if s.get("codec_type") == "video"]
    if len(streams) != 1:
        raise ValueError(f"Expected one selected video stream; ffprobe returned {len(streams)}")
    stream = streams[0]
    width, height = _positive_int(stream.get("width")), _positive_int(stream.get("height"))
    if width is None or height is None:
        raise ValueError("Video stream has missing or invalid raster dimensions")
    time_base_text = stream.get("time_base")
    try:
        time_base = Fraction(time_base_text)
        if time_base <= 0:
            raise ValueError
    except (TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f"Video stream has an invalid time base: {time_base_text!r}") from error

    frames: list[dict[str, Any]] = []
    first_timestamp: float | None = None
    previous_timestamp: float | None = None
    for raw in document.get("frames", []):
        if raw.get("media_type") != "video":
            continue
        frame_id = len(frames) + 1
        frame_width = _positive_int(raw.get("width"))
        frame_height = _positive_int(raw.get("height"))
        if (frame_width, frame_height) != (width, height):
            raise ValueError(
                f"Frame {frame_id} has missing or changing dimensions "
                f"{frame_width}x{frame_height}; expected {width}x{height}"
            )
        pts_raw = raw.get("pts", raw.get("pkt_pts"))
        pts_ticks: int | None = None
        if pts_raw not in (None, "", "N/A"):
            try:
                pts_ticks = int(pts_raw)
                if str(pts_ticks) != str(pts_raw) and float(pts_raw) != pts_ticks:
                    raise ValueError
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"Frame {frame_id} has an invalid PTS: {pts_raw!r}") from error
            timestamp = float(pts_ticks * time_base)
        else:
            # pts_time is an actual recorded PTS; best_effort_timestamp is not.
            timestamp = _number(raw.get("pts_time", raw.get("pkt_pts_time")))
        if timestamp is None or not math.isfinite(timestamp):
            raise ValueError(
                f"Frame {frame_id} has no valid presentation timestamp; "
                "timestamps will not be fabricated from FPS or best-effort values"
            )
        if previous_timestamp is not None and timestamp <= previous_timestamp:
            raise ValueError(
                f"Frame {frame_id} has non-increasing PTS {timestamp}; "
                f"the previous frame has PTS {previous_timestamp}"
            )
        if first_timestamp is None:
            first_timestamp = timestamp
        duration = _number(raw.get("duration_time", raw.get("pkt_duration_time")))
        if duration is None:
            duration_ticks = _number(raw.get("duration", raw.get("pkt_duration")))
            if duration_ticks is not None:
                duration = float(duration_ticks * time_base)
        if duration is not None and duration <= 0:
            duration = None
        frames.append({
            "frame_id": frame_id,
            "pts_ticks": pts_ticks,
            "timestamp_seconds": timestamp,
            "relative_seconds": timestamp - first_timestamp,
            "duration_seconds": duration,
            "width": width,
            "height": height,
        })
        previous_timestamp = timestamp
    if not frames:
        raise ValueError("ffprobe found no decodable video frames")

    rotation = None
    for side_data in stream.get("side_data_list", []):
        if "rotation" in side_data:
            rotation = _number(side_data["rotation"])
            break
    if rotation is None:
        rotation = _number(stream.get("tags", {}).get("rotate"))
    bit_depth, bit_depth_source = _bit_depth(stream)
    span = frames[-1]["relative_seconds"]
    tail_duration = frames[-1]["duration_seconds"]
    return {
        "video_path": str(video),
        "width": width,
        "height": height,
        "time_base": str(time_base_text),
        "frame_count": len(frames),
        "first_timestamp_seconds": frames[0]["timestamp_seconds"],
        "last_timestamp_seconds": frames[-1]["timestamp_seconds"],
        "presentation_span_seconds": span,
        "duration_seconds": span + tail_duration if tail_duration is not None else None,
        "stream_duration_seconds": _number(stream.get("duration")),
        "format_duration_seconds": _number(document.get("format", {}).get("duration")),
        "stream_index": stream.get("index"),
        "codec_name": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
        "bit_depth": bit_depth,
        "bit_depth_source": bit_depth_source,
        "bits_per_raw_sample": _positive_int(stream.get("bits_per_raw_sample")),
        "bits_per_sample": _positive_int(stream.get("bits_per_sample")),
        "sample_aspect_ratio": stream.get("sample_aspect_ratio"),
        "display_aspect_ratio": stream.get("display_aspect_ratio"),
        "rotation_degrees": rotation,
        "rotation_applied": False,
        "reported_average_frame_rate": stream.get("avg_frame_rate"),
        "reported_nominal_frame_rate": stream.get("r_frame_rate"),
        "timestamp_source": "actual frame PTS; no FPS reconstruction",
        "ffprobe_command": command,
        "ffprobe_diagnostics": result.stderr.strip(),
        "frames": frames,
    }
