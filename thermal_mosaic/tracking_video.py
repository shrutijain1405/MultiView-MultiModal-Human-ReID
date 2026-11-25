"""Actual-PTS tracking samples and bounded-memory native-raster decoding."""

from __future__ import annotations

from collections import deque
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Iterator


def _frames_and_times(index: dict[str, Any]) -> tuple[list[dict[str, Any]], list[float]]:
    frames = index.get("frames", [])
    if not frames:
        raise ValueError("Tracking requires a nonempty frame index")
    times = []
    for position, frame in enumerate(frames, 1):
        if frame.get("frame_id") != position:
            raise ValueError("Tracking frame IDs must be consecutive and one-based")
        try:
            timestamp = float(frame["timestamp_seconds"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Frame {position} has no valid actual timestamp") from error
        if not math.isfinite(timestamp) or (times and timestamp <= times[-1]):
            raise ValueError("Tracking timestamps must be finite and strictly increasing")
        times.append(timestamp)
    return frames, times


def select_tracking_frames(index: dict[str, Any], interval_seconds: float = 0.2) -> list[dict[str, Any]]:
    """Snap a regular time grid to actual frames, always including first/last.

    The grid starts at the first recorded PTS. A midpoint tie selects the earlier
    frame. Repeated selections deduplicate. Exact decimal arithmetic and a
    per-frame Voronoi-cell test keep even very small intervals O(frame_count),
    rather than allocating an enormous regular-grid array. No FPS is assumed.
    """
    if isinstance(interval_seconds, bool):
        raise ValueError("interval_seconds must be finite and positive")
    try:
        interval = float(interval_seconds)
    except (TypeError, ValueError) as error:
        raise ValueError("interval_seconds must be finite and positive") from error
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("interval_seconds must be finite and positive")
    frames, times = _frames_and_times(index)
    step = Fraction(str(interval))
    exact_times = [Fraction(str(value)) for value in times]
    origin, end = exact_times[0], exact_times[-1]
    last_grid_index = (end - origin) // step
    chosen = {0, len(frames) - 1}
    for position in range(1, len(frames) - 1):
        lower = (exact_times[position - 1] + exact_times[position]) / 2
        upper = (exact_times[position] + exact_times[position + 1]) / 2
        # The left midpoint belongs to the previous frame; the right to this one.
        first_grid = (lower - origin) // step + 1
        final_grid = (upper - origin) // step
        if max(0, first_grid) <= min(last_grid_index, final_grid):
            chosen.add(position)
    return [dict(frames[position]) for position in sorted(chosen)]


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read_exact(stream: Any, size: int) -> bytearray:
    pixels = bytearray()
    while len(pixels) < size:
        block = stream.read(size - len(pixels))
        if not block:
            break
        pixels.extend(block)
    return pixels


def _filter_file_option(ffmpeg: str) -> str:
    """Bridge legacy FFmpeg and builds that removed filter_script entirely."""
    try:
        result = subprocess.run([str(ffmpeg), "-hide_banner", "-h", "full"],
                                capture_output=True, text=True, check=False)
    except FileNotFoundError as error:
        raise RuntimeError(f"ffmpeg executable not found: {ffmpeg}") from error
    if result.returncode:
        raise RuntimeError(f"Could not inspect FFmpeg filter-file support: {result.stderr[-1000:]}")
    return "-filter_script:v" if "-filter_script " in result.stdout else "-/filter:v"


def _selection_expression(frame_ids: list[int]) -> tuple[str, int]:
    """Encode exact zero-based frame indices without a deep expression tree.

    Arithmetic runs describe the already selected index list, not a presumed
    frame rate. Contiguous runs use between(); longer strided runs add modulo.
    Any remaining terms are joined in a balanced tree, keeping FFmpeg's parser
    and evaluator depth logarithmic even for irregular multi-thousand samples.
    """
    numbers = [frame_id - 1 for frame_id in frame_ids]
    terms = []
    position = 0
    while position < len(numbers):
        end = position + 1
        stride = None
        if end < len(numbers):
            stride = numbers[end] - numbers[position]
            end += 1
            while end < len(numbers) and numbers[end] - numbers[end - 1] == stride:
                end += 1
        count = end - position
        if stride == 1 and count >= 2:
            terms.append(f"between(n\\,{numbers[position]}\\,{numbers[end - 1]})")
            position = end
        elif stride is not None and count >= 3:
            terms.append(
                f"(between(n\\,{numbers[position]}\\,{numbers[end - 1]})"
                f"*not(mod(n-{numbers[position]}\\,{stride})))"
            )
            position = end
        else:
            terms.append(f"eq(n\\,{numbers[position]})")
            position += 1
    term_count = len(terms)
    while len(terms) > 1:
        terms = [f"({terms[i]}+{terms[i + 1]})" if i + 1 < len(terms) else terms[i]
                 for i in range(0, len(terms), 2)]
    return terms[0], term_count


def _verify_log(log_path: Path, samples: list[dict[str, Any]], source_base: Fraction,
                width: int, height: int) -> tuple[Fraction, list[dict[str, Any]]]:
    bases: set[Fraction] = set()
    observations = []
    row_pattern = re.compile(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:")
    size_pattern = re.compile(r"\bs:(\d+)x(\d+)\b")
    with log_path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if "showinfo" not in line:
                continue
            base = re.search(r"config in time_base:\s*(\d+/\d+)", line)
            if base:
                bases.add(Fraction(base.group(1)))
            row = row_pattern.search(line)
            if row:
                dimensions = size_pattern.search(line)
                if dimensions is None or tuple(map(int, dimensions.groups())) != (width, height):
                    raise ValueError("Tracking decoder showinfo reported unexpected raster dimensions")
                observations.append((int(row.group(1)), int(row.group(2))))
    if len(bases) != 1:
        raise ValueError("Could not establish one exact tracking decoder time base from showinfo")
    actual_base = bases.pop()
    if len(observations) != len(samples):
        raise ValueError(f"Tracking showinfo count {len(observations)} differs from {len(samples)} selected frames")
    verified = []
    for position, ((output_index, ticks), sample) in enumerate(zip(observations, samples)):
        if output_index != position:
            raise ValueError("Tracking decoder showinfo frame numbers are not sequential")
        expected = sample["pts_ticks"] * source_base
        actual = ticks * actual_base
        if actual != expected:
            raise ValueError(
                f"Tracking decoder PTS mismatch for frame {sample['frame_id']}: "
                f"expected {expected} seconds, decoded {actual} seconds"
            )
        verified.append({
            "frame_id": sample["frame_id"],
            "source_pts_ticks": sample["pts_ticks"],
            "decoded_pts_ticks": ticks,
            "timestamp_seconds": sample["timestamp_seconds"],
            "exact_timestamp_seconds": str(actual),
        })
    return actual_base, verified


def iter_tracking_frames(
    index: dict[str, Any], samples: list[dict[str, Any]], log_path: Path,
    ffmpeg: str = "ffmpeg", threads: int = 2,
) -> Iterator[tuple[dict[str, Any], Any]]:
    """Yield selected frames as native-raster uint8 BGR arrays using one decoder.

    Selected frames must carry integer ``pts_ticks``; float-only timestamps cannot
    establish the exact rational PTS guarantee. A successful audit is written to
    ``log_path.with_suffix(log_path.suffix + '.verification.json')`` only AFTER
    complete iterator consumption, including its final EOF/PTS validation.
    Callers that might stop early must use ``contextlib.closing`` or explicitly
    close the generator. Closing terminates the child, removes the temporary
    filter script, and records an aborted audit. Pixel memory is one frame plus
    the caller's retained arrays; no decoded video is materialized on disk.
    """
    import numpy as np

    frames, _ = _frames_and_times(index)
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise ValueError("threads must be a positive integer")
    if not samples:
        raise ValueError("Tracking decoder requires at least one selected frame")
    try:
        source_base = Fraction(index["time_base"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError("Tracking index requires a valid positive time base") from error
    if source_base <= 0:
        raise ValueError("Tracking index requires a valid positive time base")
    width, height = index.get("width"), index.get("height")
    if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in (width, height)):
        raise ValueError("Tracking index requires positive integer raster dimensions")
    selected = []
    previous_id = 0
    for sample in samples:
        frame_id = sample.get("frame_id")
        if not isinstance(frame_id, int) or isinstance(frame_id, bool) or not previous_id < frame_id <= len(frames):
            raise ValueError("Tracking samples must contain unique increasing in-range frame IDs")
        expected = frames[frame_id - 1]
        ticks = sample.get("pts_ticks")
        if not isinstance(ticks, int) or isinstance(ticks, bool):
            raise ValueError(f"Tracking frame {frame_id} requires integer pts_ticks for exact PTS verification")
        for key in ("pts_ticks", "timestamp_seconds", "width", "height"):
            if sample.get(key) != expected.get(key):
                raise ValueError(f"Tracking sample {frame_id} differs from its indexed {key}")
        if (sample.get("width"), sample.get("height")) != (width, height):
            raise ValueError(f"Tracking sample {frame_id} differs from the native raster dimensions")
        selected.append(dict(sample))
        previous_id = frame_id

    log_path = Path(log_path)
    audit_path = log_path.with_suffix(log_path.suffix + ".verification.json")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists() or audit_path.exists():
        raise FileExistsError("Tracking decoder logs/audits already exist; use a new output location")
    expression, selection_terms = _selection_expression([sample["frame_id"] for sample in selected])
    graph = f"select={expression},sidedata=mode=delete:type=DISPLAYMATRIX,format=pix_fmts=bgr24,showinfo\n"
    filter_path = None
    process = None
    log_stream = None
    audit: dict[str, Any] = {
        "status": "running", "sample_count": len(selected), "yielded_frame_count": 0,
        "all_pts_match_index": False, "source_time_base": str(source_base),
        "width": width, "height": height, "pixel_format": "bgr24", "dtype": "uint8",
        "rotation_applied": False, "display_orientation_metadata_removed": True,
        "sample_coordinate_space": "native unrotated encoded raster",
        "video_path": str(index["video_path"]),
        "filter_graph_sha256": hashlib.sha256(graph.encode()).hexdigest(),
        "selection_expression_terms": selection_terms,
        "selection_expression_bytes": len(expression.encode()),
        "selection_expression_structure": "exact arithmetic runs joined by a balanced sum",
    }
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=log_path.parent,
                                         prefix=log_path.stem + ".", suffix=".filter", delete=False) as stream:
            stream.write(graph)
            filter_path = Path(stream.name)
        command = [
            str(ffmpeg), "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info", "-xerror", "-copyts",
            "-threads", str(threads), "-noautorotate", "-i", str(index["video_path"]),
            "-map", "0:v:0", _filter_file_option(ffmpeg), str(filter_path), "-map_metadata", "-1",
            "-fps_mode", "passthrough", "-frames:v", str(len(selected)),
            "-pix_fmt", "bgr24", "-threads", str(threads), "-f", "rawvideo", "pipe:1",
        ]
        audit["command"] = command
        audit["filter_script"] = str(filter_path)
        log_stream = log_path.open("x", encoding="utf-8")
        try:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                       stderr=log_stream, bufsize=0)
        except FileNotFoundError as error:
            raise RuntimeError(f"ffmpeg executable not found: {ffmpeg}") from error
        audit["decoder_pid"] = process.pid
        for sample in selected:
            pixels = _read_exact(process.stdout, width * height * 3)
            if len(pixels) != width * height * 3:
                raise RuntimeError(
                    f"Unexpected tracking decoder EOF at frame {sample['frame_id']}: "
                    f"received {len(pixels)} of {width * height * 3} bytes"
                )
            image = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
            audit["yielded_frame_count"] += 1
            yield dict(sample), image
        if process.stdout.read(1):
            raise RuntimeError("Tracking decoder emitted extra raw frame data beyond the selected samples")
        returncode = process.wait()
        if returncode:
            raise RuntimeError(f"Tracking FFmpeg decoder failed with exit code {returncode}; see {log_path}")
        log_stream.flush()
        actual_base, observations = _verify_log(log_path, selected, source_base, width, height)
        audit.update(status="verified", all_pts_match_index=True,
                     extraction_time_base=str(actual_base), verified_frames=observations)
    except GeneratorExit:
        audit.update(status="aborted", error="Consumer closed the iterator before final EOF and PTS verification")
        raise
    except BaseException as error:
        audit.update(status="failed", error=str(error))
        raise
    finally:
        if process is not None:
            if process.stdout is not None:
                process.stdout.close()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
            audit["decoder_returncode"] = process.returncode
            audit["decoder_running_after_cleanup"] = process.poll() is None
        if log_stream is not None:
            log_stream.close()
        if filter_path is not None:
            filter_path.unlink(missing_ok=True)
            audit["filter_script_removed"] = True
        if log_path.exists():
            with log_path.open(encoding="utf-8", errors="replace") as stream:
                audit["decoder_log_tail"] = "".join(deque(stream, maxlen=12))
        _atomic_json(audit_path, audit)
