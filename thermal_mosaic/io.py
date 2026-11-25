"""Exact sample extraction and explicit, optional exclusion-box adapters."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

from PIL import Image


def write_json(path: Path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha256(path: Path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def identity(path: Path):
    path = Path(path).expanduser().resolve()
    stat = path.stat()
    return {'path': str(path), 'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def verify_identity(record):
    if identity(Path(record['path'])) != record:
        raise ValueError('Input video changed since indexing; create a new run.')


def extract_samples(index, plan, directory: Path, ffmpeg='ffmpeg', threads=2):
    """Select exact decoded frame indices, retain PTS, and verify before rename.

    PNGs are RGB8 display conversions, irrespective of the input codec's color
    packing. Encoded source pixels/bit depth remain preserved in the source file.
    Display-orientation side data is removed without rotating the pixel raster,
    so image viewers cannot silently change the sample coordinate convention.
    Original sample files are immutable inputs to all later preprocessing.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    samples = plan['samples']
    expression = '+'.join(f'eq(n\\,{s["frame_id"]-1})' for s in samples)
    command = [str(ffmpeg), '-hide_banner', '-nostdin', '-n', '-copyts',
               '-threads', str(threads), '-noautorotate', '-i', index['video_path'],
               '-map', '0:v:0', '-vf',
               f'select={expression},sidedata=mode=delete:type=DISPLAYMATRIX,showinfo',
               '-map_metadata', '-1',
               '-fps_mode', 'passthrough', '-pix_fmt', 'rgb24', '-threads', str(threads),
               str(directory/'sample_%06d.png')]
    log_path = directory.parent/'extraction.log'
    try:
        with log_path.open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=log, check=False)
    except FileNotFoundError as error:
        raise RuntimeError(f'ffmpeg executable not found: {ffmpeg}') from error
    log = log_path.read_text(errors='replace')
    if result.returncode:
        raise RuntimeError(f'FFmpeg sample extraction failed; see {log_path}: {log[-1500:]}')
    bases = re.findall(r'config in time_base:\s*(\d+/\d+)', log)
    if not bases or len(set(bases)) != 1:
        raise ValueError('Could not establish a single extraction time base from showinfo.')
    actual_base = Fraction(bases[0])
    actual_pts = [int(value) for value in re.findall(r'n:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:', log)]
    files = sorted(directory.glob('sample_*.png'))
    if len(actual_pts) != len(samples) or len(files) != len(samples):
        raise ValueError('Decoded sample count differs from the selected frame plan.')
    source_base = Fraction(index['time_base'])
    for actual, sample in zip(actual_pts, samples):
        if sample['pts_ticks'] is not None:
            expected = sample['pts_ticks'] * source_base
            valid = actual * actual_base == expected
        else:
            valid = math.isclose(float(actual*actual_base), sample['timestamp_seconds'],
                                 abs_tol=max(float(source_base), 1e-6), rel_tol=0)
        if not valid:
            raise ValueError(f'Extracted PTS differs from index for frame {sample["frame_id"]}.')
    hashes = {}
    for path, sample in zip(files, samples):
        with Image.open(path) as image:
            if image.size != (sample['width'], sample['height']):
                raise ValueError(f'Extracted frame {sample["frame_id"]} has unexpected raster dimensions.')
            if image.getexif().get(274, 1) not in (None, 1):
                raise ValueError(f'Extracted frame {sample["frame_id"]} still carries display-orientation metadata.')
        target = directory/f'frame_{sample["frame_id"]:06d}.png'
        if target.exists():
            raise ValueError(f'Refusing to overwrite original sample {target}')
        path.rename(target)
        hashes[str(sample['frame_id'])] = sha256(target)
    verification = {'sample_count': len(samples), 'all_pts_match_index': True,
                    'source_time_base': str(source_base), 'extraction_time_base': str(actual_base),
                    'rotation_applied': False, 'decoded_sample_format': 'rgb24 display PNG',
                    'display_orientation_metadata_removed': True,
                    'sample_coordinate_space': 'native unrotated encoded raster',
                    'original_sample_sha256': hashes, 'command': command}
    write_json(directory.parent/'extraction_verification.json', verification)
    return verification


def load_boxes(path: Path | None, index, *, frame_base=1, allow_outside=False):
    """Accept one or multiple XYWH boxes per JSONL row; no guessed time offsets.

    Canonical row: {frame_id:1, timestamp_seconds:0.0, boxes_xywh:[[x,y,w,h]]}.
    Also accepts this project's source_video_frame, source_video_pts_seconds,
    bbox_xywh_pixels detection rows. Coordinates refer to the unrotated raster.
    Timestamps are optional but, when supplied, must match absolute indexed PTS.
    """
    by_frame = {}
    report = {'enabled': path is not None, 'input_rows': 0, 'retained_boxes': 0,
              'outside_rows': 0, 'boxes_extending_outside_raster': 0,
              'frame_base': frame_base, 'timestamp_mismatches': 0}
    if path is None:
        return by_frame, report
    path = Path(path).expanduser().resolve()
    report.update(path=str(path), sha256=sha256(path))
    if frame_base not in (0, 1):
        raise ValueError('Prediction frame base must be 0 or 1.')
    frames = index['frames']
    tick = float(Fraction(index['time_base']))
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            report['input_rows'] += 1
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('each JSONL row must be an object')
                identifier = row.get('frame_id', row.get('source_video_frame'))
                if isinstance(identifier, bool) or not isinstance(identifier, int):
                    raise ValueError('frame_id must be an integer')
                fid = identifier + (1-frame_base)
                if not 1 <= fid <= len(frames):
                    if not allow_outside:
                        raise ValueError(f'frame {fid} outside indexed video; explicit --allow-outside-boxes required to skip')
                    report['outside_rows'] += 1
                    continue
                timestamp = row.get('timestamp_seconds', row.get('source_video_pts_seconds'))
                if timestamp is not None and not math.isclose(float(timestamp), frames[fid-1]['timestamp_seconds'],
                                                              rel_tol=0, abs_tol=max(tick/2, 1e-6)):
                    raise ValueError(f'timestamp does not match frame {fid}; offsets are never guessed')
                boxes = row.get('boxes_xywh')
                if boxes is None:
                    box = row.get('bbox_xywh', row.get('bbox_xywh_pixels'))
                    if box is None:
                        raise ValueError('missing boxes_xywh or bbox_xywh')
                    boxes = [box]
                if not isinstance(boxes, list):
                    raise ValueError('boxes_xywh must be a list')
                for box in boxes:
                    if not isinstance(box, (list, tuple)) or len(box) != 4:
                        raise ValueError('each box must contain x,y,width,height')
                    x,y,w,h = map(float, box)
                    if not all(math.isfinite(v) for v in (x,y,w,h)) or w<=0 or h<=0:
                        raise ValueError('nonfinite or nonpositive box dimensions')
                    if x<0 or y<0 or x+w>index['width'] or y+h>index['height']:
                        report['boxes_extending_outside_raster'] += 1
                    by_frame.setdefault(fid, []).append([x,y,w,h])
                    report['retained_boxes'] += 1
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(f'Invalid prediction JSONL at line {line_number}: {error}') from error
    return by_frame, report
