from __future__ import annotations

from importlib.metadata import PackageNotFoundError, distribution, version
import json
import math
from pathlib import Path
import re

from reid_pipeline.hybrid.config import DEFAULTS

from .io import sha256, verify_identity, write_json


QWEN_REVISION = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
SAM_REVISION = '3c879f39826c281e95690f02c7821c4de09afae7'
ARCHIVE_SHA256 = '7aeb0fd0590e6c1dba621eb6376f331f21575949d4e35fd641f594b17b0600c9'
ARCHIVE_IMPLEMENTATION = 'de6689b9208d4cad730f43b16ac019795fdab2d3c31ea3b4f6303813674569e7'
PERSON_PROMPT = (
    'Locate every visible person in the image. Return only a JSON array of '
    '{"bbox_2d": [x1, y1, x2, y2], "label": "person"} objects. Use tight '
    'separate bounding boxes with coordinates normalized to 0–1000. Return [] '
    'when no person is visible.'
)


def _local_snapshot(value, model):
    path = Path(value).expanduser().resolve()
    if not path.is_dir() or not (path / 'config.json').is_file():
        raise ValueError(f'{model} needs a local Hugging Face model snapshot with config.json: {path}')
    single = path / 'model.safetensors'
    if single.is_file() and single.stat().st_size:
        return path
    shard_index = path / 'model.safetensors.index.json'
    if shard_index.is_file():
        shards = set(json.loads(shard_index.read_text())['weight_map'].values())
        if shards and all(isinstance(name, str) and Path(name).name == name and name.endswith('.safetensors')
                          and (path / name).is_file() and (path / name).stat().st_size for name in shards):
            return path
    raise ValueError(f'{model} checkpoint weights are missing or incomplete: {path}')


def _check_runtime(config):
    from reid_pipeline.hybrid.shared_sam_tracker import MODEL_SHA256

    try:
        versions = {name: version(name) for name in ('torch', 'torchvision', 'transformers', 'accelerate')}
    except PackageNotFoundError as error:
        raise RuntimeError('Install the Qwen + SAM3 tracking dependencies before running fresh inference.') from error
    transformers = distribution('transformers')
    model_source = Path(transformers.locate_file('transformers/models/sam3_tracker_video/modeling_sam3_tracker_video.py'))
    if versions['transformers'] != '5.6.2' or not model_source.is_file() or sha256(model_source) != MODEL_SHA256:
        raise RuntimeError('The archived shared SAM3 tracker requires the verified Transformers 5.6.2 model implementation.')
    import torch

    device = torch.device(config['device'])
    if device.type == 'cuda' and (not torch.cuda.is_available() or device.index >= torch.cuda.device_count()):
        raise RuntimeError(f'Requested tracking device is unavailable: {device}')
    return versions


def configure(video, qwen_model, sam_model, *, device, dtype, prompt_file, min_model_load_memory_gib=None):
    if min_model_load_memory_gib is None:
        min_model_load_memory_gib = DEFAULTS['minimum_available_memory_gib']
    runtime_floor = DEFAULTS['runtime_memory_floor_gib']
    if not math.isfinite(min_model_load_memory_gib) or min_model_load_memory_gib < runtime_floor:
        raise ValueError(f'The model-loading memory floor must be finite and at least {runtime_floor:g} GiB.')
    qwen = _local_snapshot(qwen_model, 'Qwen3-VL')
    sam = _local_snapshot(sam_model, 'SAM3')
    device = device or 'cuda:0'
    if not re.fullmatch(r'cpu|cuda:(0|[1-9][0-9]*)', device):
        raise ValueError('The tracking device must be cpu or cuda:N.')
    prompt = Path(prompt_file).expanduser().read_text().strip() if prompt_file else PERSON_PROMPT
    if not prompt:
        raise ValueError('The frame grounding prompt must be nonempty.')
    config = {
        **DEFAULTS,
        'minimum_available_memory_gib': min_model_load_memory_gib,
        'source_video': str(video),
        'qwen_model': str(qwen),
        'qwen_revision': QWEN_REVISION,
        'sam_model': str(sam),
        'sam_revision': SAM_REVISION,
        'prompt': prompt,
        'device': device,
        'dtype': dtype or ('float32' if device == 'cpu' else DEFAULTS['dtype']),
    }
    return config, _check_runtime(config)


def _hybrid_index(index):
    frames = index['frames']
    if any(frame['pts_ticks'] is None for frame in frames):
        raise ValueError('Fresh Qwen + SAM3 tracking requires exact integer frame timestamps.')
    timestamps = [frame['timestamp_seconds'] for frame in frames]
    last = timestamps[-1]
    tail = frames[-1]['duration_seconds']
    end = last + tail if tail is not None else math.nextafter(last, math.inf)
    if end <= last:
        end = math.nextafter(last, math.inf)
    return {'path': index['video_path'], 'sha256': sha256(index['video_path']),
            'width': index['width'], 'height': index['height'], 'pts': timestamps,
            'duration': end, 'frame_count': len(frames), 'frame_number_base': 1}


def generate_tracklets(index, output, *, config, versions, ffmpeg, threads):
    from reid_pipeline.hybrid.detection_cache import DetectionCache
    from reid_pipeline.hybrid.qwen_detector import QwenDetector
    from reid_pipeline.hybrid.runner import implementation_fingerprint, populate_cache, run_tracking
    from reid_pipeline.hybrid.schedule import query_schedule
    from reid_pipeline.hybrid.shared_sam_tracker import SharedSamTracker

    from .hybrid_frames import HybridFrames

    verify_identity(index['source_identity'])
    legacy = _hybrid_index(index)
    if legacy['path'] != config['source_video']:
        raise ValueError('The hybrid config and frame index must refer to the same video.')
    start, end = legacy['pts'][0], legacy['duration']
    samples = index['frames']
    queries = query_schedule(legacy, start, end, config['query_interval_s'])
    output = Path(output)
    output.mkdir()
    cache = DetectionCache(output / 'qwen_cache', legacy, config)
    with HybridFrames(index, [samples[position] for position in queries], output / 'qwen_decode.log',
                      ffmpeg=ffmpeg, threads=threads) as images:
        detection_report = populate_cache(legacy, config, cache, start, end, QwenDetector(config), image_loader=images)
    write_json(output / 'qwen_report.json', detection_report)
    sam = output / 'sam'
    with HybridFrames(index, samples, output / 'sam_decode.log', ffmpeg=ffmpeg, threads=threads) as images:
        summary = run_tracking(legacy, config, cache, SharedSamTracker(config), sam, start, end, image_loader=images)
    verify_identity(index['source_identity'])
    if summary['frames'] != legacy['frame_count']:
        raise ValueError('The hybrid tracker did not publish coverage for every indexed frame.')
    predictions = sam / 'predictions.jsonl'
    return predictions, {
        'backend': 'qwen3_vl_sam3_shared',
        'source_runtime_archive_sha256': ARCHIVE_SHA256,
        'source_campaign_implementation': ARCHIVE_IMPLEMENTATION,
        'implementation_fingerprint': implementation_fingerprint(),
        'video_sha256': legacy['sha256'],
        'options': config,
        'runtime': versions,
        'qwen_queries': len(detection_report),
        'sam_summary': summary,
        'predictions_sha256': sha256(predictions),
    }
