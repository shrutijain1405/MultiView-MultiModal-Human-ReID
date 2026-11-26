from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .io import verify_identity
from .tracking_video import iter_tracking_frames


CLIP_FPS = 12
CLIP_MAX_SIDE = 640
GROUP_SAMPLE_LIMIT = 12


def _clip_box(value, width, height):
    x, y, w, h = np.asarray(value, dtype=float)
    if not all(math.isfinite(v) for v in (x, y, w, h, x + w, y + h)) or w <= 0 or h <= 0:
        raise ValueError('Tracklet observations must contain finite positive native boxes.')
    left = max(0, math.floor(x))
    top = max(0, math.floor(y))
    right = min(width, math.ceil(x + w))
    bottom = min(height, math.ceil(y + h))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _observed_boxes(observations, frames, width, height):
    boxes = {}
    for observation in observations:
        frame_id = observation['frame_id']
        if type(frame_id) is not int or not 1 <= frame_id <= len(frames) or frame_id in boxes:
            raise ValueError('Tracklet frame IDs must be in range and unique within each tracklet.')
        if observation['timestamp_seconds'] != frames[frame_id - 1]['timestamp_seconds']:
            raise ValueError(f'Tracklet timestamp disagrees with the source index at frame {frame_id}.')
        boxes[frame_id] = _clip_box(observation['bbox_xywh'], width, height)
    return boxes


def _track_sample_ids(boxes, frames):
    visible = sorted(frame_id for frame_id, box in boxes.items() if box is not None)
    if len(visible) <= 3:
        return visible
    first, last = visible[0], visible[-1]
    middle_time = (frames[first - 1]['timestamp_seconds'] + frames[last - 1]['timestamp_seconds']) * .5
    middle = min(visible[1:-1], key=lambda fid: (abs(frames[fid - 1]['timestamp_seconds'] - middle_time), fid))
    return [first, middle, last]


def _schedule(first, last, frames, time_base):
    offset = frames[first - 1]['pts_ticks']
    period = time_base * CLIP_FPS
    before = 0
    for frame_id in range(first, last + 1):
        if frame_id < len(frames):
            next_slot = math.ceil((frames[frame_id]['pts_ticks'] - offset) * period)
        else:
            delta = (frames[frame_id - 1]['pts_ticks'] - offset) * time_base
            duration = frames[-1]['duration_seconds']
            tail = Fraction(str(duration)) if duration and duration > 0 else Fraction(1, CLIP_FPS)
            next_slot = math.ceil((delta + tail) * CLIP_FPS)
        repeat = next_slot - before
        if repeat > 0:
            yield frame_id, repeat
        before = next_slot


def _highlight(image, box):
    output = image.copy()
    if box is not None:
        left, top, right, bottom = box
        cv2.rectangle(output, (left, top), (right - 1, bottom - 1), (15, 22, 32), 3)
        cv2.rectangle(output, (left, top), (right - 1, bottom - 1), (66, 202, 255), 1)
    return output


def _fit_clip(image):
    height, width = image.shape[:2]
    side = max(width, height)
    if side <= CLIP_MAX_SIDE:
        return image
    scale = CLIP_MAX_SIDE / side
    dimensions = max(1, round(width * scale)), max(1, round(height * scale))
    return cv2.resize(image, dimensions, interpolation=cv2.INTER_AREA)


def _jpg(image, quality):
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError('Could not encode a tracklet evidence image.')
    return data.tobytes()


def _write_sample(output, folder, frame, image, box):
    frame_id = frame['frame_id']
    left, top, right, bottom = box
    stem = folder / f'frame-{frame_id:09d}'
    crop = stem.with_name(stem.name + '-crop.jpg')
    context = stem.with_name(stem.name + '-context.jpg')
    (output / crop).write_bytes(_jpg(image[top:bottom, left:right], 95))
    (output / context).write_bytes(_jpg(_highlight(image, box), 91))
    return {'frame_id': frame_id, 'timestamp_seconds': frame['timestamp_seconds'],
            'relative_seconds': frame['relative_seconds'], 'crop': crop.as_posix(), 'context': context.as_posix()}


def _encode(ffmpeg, spool, destination):
    command = [str(ffmpeg), '-hide_banner', '-nostdin', '-loglevel', 'error', '-xerror', '-n',
               '-threads', '1', '-filter_threads', '1', '-f', 'image2pipe', '-framerate', str(CLIP_FPS),
               '-vcodec', 'mjpeg', '-i', str(spool), '-an', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
               '-c:v', 'libx264', '-threads', '1', '-preset', 'ultrafast', '-crf', '21', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(destination)]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode or not destination.is_file() or not destination.stat().st_size:
        detail = result.stderr.decode(errors='replace').strip()
        raise RuntimeError(f'Tracklet clip encoding failed for {destination.parent.name}: {detail[-1800:]}')
    spool.unlink()


def _even_items(items, capacity):
    if capacity <= 0:
        return []
    if len(items) <= capacity:
        return items
    if capacity == 1:
        return [items[len(items) // 2]]
    return [items[round(i * (len(items) - 1) / (capacity - 1))] for i in range(capacity)]


def _group_samples(group, tracks):
    def ordered(rows):
        return sorted(rows, key=lambda row: (row['relative_seconds'], row['tracklet_id'], row['frame_id']))

    representatives, other = [], []
    for track_id in group['tracklet_ids']:
        samples = [dict(sample, tracklet_id=track_id) for sample in tracks[track_id]['samples']]
        if samples:
            middle = len(samples) // 2
            representatives.append(samples[middle])
            other.extend(samples[:middle] + samples[middle + 1:])
    selected = _even_items(ordered(representatives), GROUP_SAMPLE_LIMIT)
    selected.extend(_even_items(ordered(other), GROUP_SAMPLE_LIMIT - len(selected)))
    return ordered(selected)


def build_group_evidence(index, tracks_by_id, groups, output: Path, *, ffmpeg='ffmpeg', threads=4):
    if type(threads) is not int or threads < 1:
        raise ValueError('Media worker count must be a positive integer.')
    output = Path(output)
    groups = list(groups)
    ids = [track_id for group in groups for track_id in group['tracklet_ids']]
    if not ids:
        return {'tracks': {}, 'groups': {}, 'preview_fps': CLIP_FPS}
    if len(ids) != len(set(ids)) or any(track_id not in tracks_by_id for track_id in ids):
        raise ValueError('Each grouped tracklet needs one original observation stream.')
    source = index['source_identity']
    verify_identity(source)
    if Path(index['video_path']).resolve() != Path(source['path']):
        raise ValueError('The indexed video path disagrees with its recorded source identity.')
    frames, width, height = index['frames'], index['width'], index['height']
    time_base = Fraction(index['time_base'])
    if time_base <= 0 or any(type(frame['pts_ticks']) is not int for frame in frames):
        raise ValueError('Group evidence requires the exact indexed video timestamps.')

    media = output / 'media'
    media.mkdir(exist_ok=False)
    clip_jobs, sample_jobs = defaultdict(list), defaultdict(list)
    plans, tracks = {}, {}
    with TemporaryDirectory(prefix='.clip-spool-', dir=output) as temporary:
        working = Path(temporary)
        for ordinal, track_id in enumerate(sorted(ids), 1):
            boxes = _observed_boxes(tracks_by_id[track_id], frames, width, height)
            samples = _track_sample_ids(boxes, frames)
            if not samples:
                raise ValueError(f'Tracklet {track_id} has no visible source boxes.')
            first, last = min(boxes), max(boxes)
            folder = Path('media') / f'track-{ordinal:05d}'
            (output / folder).mkdir()
            spool = working / f'{ordinal:05d}.mjpg'
            clip = folder / 'tracklet.mp4'
            plans[track_id] = (spool, output / clip)
            tracks[track_id] = {'clip': clip.as_posix(), 'samples': [], 'first_frame_id': first,
                                'last_frame_id': last, 'start_relative_seconds': frames[first - 1]['relative_seconds']}
            for frame_id in samples:
                sample_jobs[frame_id].append((track_id, folder, boxes[frame_id]))
            for frame_id, repeat in _schedule(first, last, frames, time_base):
                clip_jobs[frame_id].append((spool, boxes.get(frame_id), repeat))
        selection = sorted(sample_jobs.keys() | clip_jobs.keys())
        print(json.dumps({'stage': 'group_evidence_decode', 'source_frames': len(selection), 'tracklets': len(tracks)}), flush=True)
        with closing(iter_tracking_frames(index, [frames[fid - 1] for fid in selection], media / 'decode.log',
                                          ffmpeg=ffmpeg, threads=min(threads, 4))) as decoded:
            for number, (frame, image) in enumerate(decoded, 1):
                frame_id = frame['frame_id']
                for track_id, folder, box in sample_jobs.get(frame_id, ()):
                    tracks[track_id]['samples'].append(_write_sample(output, folder, frame, image, box))
                for spool, box, repeat in clip_jobs.get(frame_id, ()):
                    overlay = _fit_clip(_highlight(image, box))
                    encoded = _jpg(overlay, 86)
                    with spool.open('ab') as handle:
                        for _ in range(repeat):
                            handle.write(encoded)
                if number % 2500 == 0:
                    print(json.dumps({'stage': 'group_evidence_decode', 'frames': number, 'total': len(selection)}), flush=True)
        verify_identity(source)
        with ThreadPoolExecutor(max_workers=min(threads, 4)) as executor:
            def encode(item):
                _encode(ffmpeg, *item)

            for ordinal, _ in enumerate(executor.map(encode, plans.values()), 1):
                if ordinal % 100 == 0 or ordinal == len(plans):
                    print(json.dumps({'stage': 'group_evidence_encode', 'clips': ordinal, 'total': len(plans)}), flush=True)
    return {'tracks': tracks, 'groups': {str(group['group_id']): _group_samples(group, tracks) for group in groups},
            'preview_fps': CLIP_FPS}
