from __future__ import annotations

from fractions import Fraction
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
from statistics import median
from tempfile import NamedTemporaryFile

from .io import identity, sha256


def _local_checkpoint(path: Path) -> Path:
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != '.pt' or path.stat().st_size == 0:
        raise ValueError(f'Expected a nonempty local .pt checkpoint: {path}')
    return path


def _tracking_rate(index: dict) -> int:
    frames = index['frames']
    if len(frames) > 1:
        intervals = [right['timestamp_seconds'] - left['timestamp_seconds']
                     for left, right in zip(frames, frames[1:])]
        if any(not math.isfinite(interval) or interval <= 0 for interval in intervals):
            raise ValueError('Indexed timestamps must increase.')
        return max(1, round(1 / median(intervals)))
    duration = frames[0].get('duration_seconds')
    return max(1, round(1 / duration)) if duration and duration > 0 else 30


def _check_timestamp(decoded, frame: dict, time_base: Fraction) -> float:
    frame_id = frame['frame_id']
    if decoded.pts is None or decoded.time_base is None:
        raise ValueError(f'Decoded frame {frame_id} has no actual presentation timestamp.')
    actual = decoded.pts * Fraction(decoded.time_base)
    ticks = frame['pts_ticks']
    timestamp = frame['timestamp_seconds']
    matches = actual == ticks * time_base if ticks is not None else math.isclose(
        float(actual), timestamp, rel_tol=0, abs_tol=float(time_base / 2))
    if not matches:
        raise ValueError(f'Decoded presentation timestamp disagrees with frame {frame_id} in the index.')
    return float(actual)


def _observations(rows, frame: dict):
    width, height = frame['width'], frame['height']
    frame_id = frame['frame_id']
    seen = set()
    for row in rows:
        if len(row) != 8 or any(not math.isfinite(value) for value in row):
            raise ValueError(f'Invalid BoT-SORT output at frame {frame_id}.')
        x1, y1, x2, y2, track_id, confidence, class_id, _ = map(float, row)
        if (class_id != 0 or not track_id.is_integer() or track_id < 0
                or not 0 <= confidence <= 1 or x2 <= x1 or y2 <= y1):
            raise ValueError(f'Invalid BoT-SORT box, confidence, or identity at frame {frame_id}.')
        if track_id in seen:
            raise ValueError(f'Duplicate BoT-SORT track {int(track_id)} at frame {frame_id}.')
        seen.add(track_id)
        left, top = max(0., x1), max(0., y1)
        right, bottom = min(float(width), x2), min(float(height), y2)
        if right <= left or bottom <= top:
            yield None
            continue
        yield {'frame_id': frame_id, 'timestamp_seconds': frame['timestamp_seconds'],
               'bbox_xywh': [left, top, right - left, bottom - top],
               'tracklet_id': f'track_{int(track_id):06d}', 'confidence': confidence}


def generate_tracklets(video: Path, index: dict, destination: Path, *,
                       detector_weights: Path, reid_weights: Path, device: str, threads: int) -> dict:
    if not isinstance(device, str) or not re.fullmatch(r'cpu|cuda:(0|[1-9][0-9]*)', device):
        raise ValueError('Tracker device must be cpu or cuda:<index>.')
    if type(threads) is not int or threads < 1:
        raise ValueError('Tracker threads must be a positive integer.')
    video = Path(video).expanduser().resolve(strict=True)
    if not video.is_file():
        raise ValueError(f'Expected a video file: {video}')
    source = identity(video)
    if Path(index['video_path']).resolve() != video or index.get('source_identity', source) != source:
        raise ValueError('Tracker video must match the supplied frame index.')
    frames = index['frames']
    if not frames or len(frames) != index['frame_count']:
        raise ValueError('No complete presentation frame index supplied.')
    destination = Path(destination).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Tracker output already exists: {destination}')
    checkpoints = {'detector': _local_checkpoint(detector_weights), 'reid': _local_checkpoint(reid_weights)}
    checkpoint_metadata = {name: {**identity(path), 'sha256': sha256(path)}
                           for name, path in checkpoints.items()}
    time_base = Fraction(index['time_base'])
    if time_base <= 0:
        raise ValueError('Tracker index time base must be positive.')
    config = {'track_high_thresh': .5, 'track_low_thresh': .1, 'new_track_thresh': .6,
              'track_buffer': 30, 'match_thresh': .8, 'proximity_thresh': .5,
              'appearance_thresh': .25, 'use_cmc': True, 'cmc_method': 'ecc',
              'use_embeddings': True, 'variable_dt': True, 'frame_rate': _tracking_rate(index)}
    detection_options = {'classes': [0], 'conf': .1, 'iou': .7, 'imgsz': 640,
                         'device': 'cpu' if device == 'cpu' else device.split(':')[1],
                         'half': False, 'verbose': False, 'save': False}

    previous_env = {key: os.environ.get(key) for key in ('YOLO_OFFLINE', 'YOLO_AUTOINSTALL')}
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    try:
        import av
        import numpy as np
        import torch
        from boxmot import BotSort
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError('Install the optional tracking dependencies to generate person tracklets.') from error
    finally:
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    runtime = {name: version(name) for name in ('av', 'numpy', 'torch', 'torchvision', 'boxmot', 'ultralytics')}
    tracker_device = torch.device(device)
    if tracker_device.type == 'cuda' and (not torch.cuda.is_available() or tracker_device.index >= torch.cuda.device_count()):
        raise ValueError(f'Requested tracker device is unavailable: {device}')
    temporary = None
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        detector = YOLO(str(checkpoints['detector']))
        if detector.task != 'detect' or detector.names.get(0) != 'person':
            raise ValueError('Expected a YOLO detector checkpoint with the COCO person label at class 0.')
        tracker = BotSort(reid_weights=checkpoints['reid'], device=tracker_device, half=False, **config)
        destination.parent.mkdir(parents=True, exist_ok=True)
        reported_count = processed = no_box_frames = discarded = observation_count = 0
        identities = set()
        with (av.open(str(video)) as container,
              NamedTemporaryFile('w', encoding='utf-8', dir=destination.parent,
                                 prefix=f'.{destination.name}.', delete=False) as output):
            temporary = Path(output.name)
            stream = container.streams.video[0]
            if index.get('stream_index') is not None and stream.index != index['stream_index']:
                raise ValueError('Decoded video stream differs from the indexed stream.')
            stream.codec_context.thread_count = threads
            for frame_id, decoded in enumerate(container.decode(stream), start=1):
                if frame_id > len(frames) or frames[frame_id - 1]['frame_id'] != frame_id:
                    raise ValueError(f'Decoded frame {frame_id} differs from indexed presentation order.')
                frame = frames[frame_id - 1]
                timestamp = _check_timestamp(decoded, frame, time_base)
                image = decoded.to_ndarray(format='bgr24')
                if image.shape != (frame['height'], frame['width'], 3):
                    raise ValueError(f'Decoded raster dimensions disagree at frame {frame_id}.')
                result = detector.predict(image, **detection_options)[0]
                detections = result.boxes.data.detach().cpu().numpy().astype(np.float32)
                if detections.ndim != 2 or detections.shape[1] != 6 or not np.isfinite(detections).all():
                    raise ValueError(f'Invalid detector output at frame {frame_id}.')
                rows = tracker.update(detections, image, timestamp_s=timestamp)
                count_before = observation_count
                for row in _observations(rows, frame):
                    reported_count += 1
                    if row is None:
                        discarded += 1
                        continue
                    output.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
                    identities.add(row['tracklet_id'])
                    observation_count += 1
                no_box_frames += int(observation_count == count_before)
                processed += 1
            if processed != len(frames):
                raise ValueError(f'Decoder read {processed} frames but the index contains {len(frames)}.')
            output.flush()
            os.fsync(output.fileno())
        if identity(video) != source:
            raise ValueError('Source video changed during tracklet generation.')
        for name, path in checkpoints.items():
            metadata = checkpoint_metadata[name]
            if identity(path) != {key: metadata[key] for key in ('path', 'size_bytes', 'mtime_ns')}:
                raise ValueError(f'{name} checkpoint changed during tracklet generation.')
        observations_sha256 = sha256(temporary)
        os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        torch.set_num_threads(previous_threads)

    return {'backend': 'ultralytics_yolo_boxmot_botsort', 'source': source, 'device': device,
            'detector': detection_options, 'tracker': config, 'weights': checkpoint_metadata,
            'runtime': runtime, 'threads': threads, 'frame_count': processed,
            'frames_without_observations': no_box_frames, 'tracker_output_rows': reported_count,
            'out_of_raster_rows': discarded, 'observation_count': observation_count,
            'tracklet_count': len(identities), 'observations_sha256': observations_sha256,
            'coordinate_convention': 'unrotated native raster XYWH', 'timestamp_source': 'indexed PTS checked against PyAV'}
