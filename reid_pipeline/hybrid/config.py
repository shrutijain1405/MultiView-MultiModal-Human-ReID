"""Explicit, fingerprinted configuration; ground truth stays in evaluation."""
from copy import deepcopy
from pathlib import Path
import json
import math
from ..common import fingerprint

DEFAULTS = {
    'query_interval_s': 5.0, 'chunk_duration_s': 20.0, 'chunk_overlap_s': 0.0,
    'minimum_chunk_s': 4.0, 'recovery_initial_s': 2.0, 'recovery_max_s': 5.0,
    'evidence_span_s': 0.5, 'min_shared_frames': 5, 'median_mask_iou': 0.5,
    'agreement_iou': 0.5, 'agreement_fraction': 0.7, 'score_margin': 0.1,
    'visible_box_iou': 0.3, 'duplicate_box_iou': 0.95,
    'expire_after_misses': 5, 'tracklet_split_gap_s': 1.0,
    'reliable_history_box_iou': 0.1, 'reliable_history_max_area_ratio': 4.0,
    'minimum_available_memory_gib': 32.0, 'runtime_memory_floor_gib': 8.0,
    'device': 'cuda:0', 'dtype': 'bfloat16', 'seed': 42,
    'qwen_max_new_tokens': 2048, 'qwen_min_pixels': 65536,
    'qwen_max_pixels': 1048576, 'qwen_retries': 1,
    'coordinate_mode': 'normalized_1000', 'local_files_only': True,
    'export_crops': False, 'crop_sampling_hz': 1.0,
    'crop_max_time_difference_seconds': 0.2, 'context_margin_fraction': 0.5,
    'minimum_reid_observed_seconds': 3.0,
    'invalid_qwen_policy': 'error',
    'tracking_mode': 'independent_tracklets',
    'strict_duplicate_mask_iou': 0.8, 'strict_duplicate_containment': 0.9,
    'strict_min_box_iou': 0.1, 'strict_max_area_ratio': 4.0,
}
PROMPT = '''Locate every instance that belongs to the following categories: "person". Report bbox coordinates in JSON format.

This is an overhead drone thermal infrared image from a simulated casualty
scenario. For this task, "person" includes both human actors and human-shaped
mannequins representing casualties. Detect both. They may be lying on the
ground, standing, sitting, crouching, or partially occluded.

In this video's thermal display, human actors are generally warmer than their
surroundings and appear brighter. Mannequins may be cooler and appear darker,
or have a similar temperature and brightness to their surroundings. Use human
body shape, head, torso, limbs, posture, and local context to identify both.
Do not require a target to be bright, and do not treat every bright object as
a person. Distinguish targets from robots, vehicles, equipment, and background.

Return one separate tight bounding box per visible person. Do not group
multiple people into one box or invent fully hidden targets.

Return only JSON. If no targets are visible, return [].'''

def load_config(path):
    raw = json.loads(Path(path).read_text())
    def reject_gt(value):
        if isinstance(value, dict):
            for key, val in value.items():
                if 'ground_truth' in key or key.startswith('gt_') or key == 'casualty_id':
                    raise ValueError('Ground truth is evaluation-only')
                reject_gt(val)
        elif isinstance(value, list):
            for val in value: reject_gt(val)
    reject_gt(raw)
    cfg = deepcopy(DEFAULTS); cfg.update(raw)
    if cfg['invalid_qwen_policy'] not in ('error', 'no_evidence'):
        raise ValueError('invalid_qwen_policy')
    if cfg.get('prompt_file'):
        prompt_path = Path(cfg['prompt_file'])
        if not prompt_path.is_absolute(): prompt_path = Path(path).resolve().parent / prompt_path
        cfg['prompt'] = prompt_path.read_text().strip()
    cfg.setdefault('prompt', PROMPT)
    for key in ('source_video', 'qwen_model', 'qwen_revision', 'sam_model', 'sam_revision'):
        if not cfg.get(key): raise ValueError(f'Missing {key}')
    for key in DEFAULTS:
        if isinstance(DEFAULTS[key], (int, float)) and not isinstance(DEFAULTS[key], bool):
            if isinstance(cfg[key], bool) or not math.isfinite(cfg[key]): raise ValueError(key)
    if cfg['tracking_mode'] not in ('continuous', 'independent_tracklets', 'simple_tracklets'):
        raise ValueError('tracking_mode')
    if cfg['tracking_mode'] in ('independent_tracklets', 'simple_tracklets'):
        if cfg['chunk_overlap_s'] != 0 or not 0 < cfg['minimum_chunk_s'] <= cfg['chunk_duration_s']:
            raise ValueError('Independent tracklets require zero chunk overlap')
    elif not 0 < cfg['chunk_overlap_s'] < cfg['minimum_chunk_s'] <= cfg['chunk_duration_s']:
        raise ValueError('Require overlap < minimum chunk <= chunk duration')
    if not 0 < cfg['recovery_initial_s'] <= cfg['recovery_max_s'] <= 5:
        raise ValueError('Recovery must use 0 < initial <= maximum <= 5 seconds')
    for key in ('query_interval_s', 'evidence_span_s', 'tracklet_split_gap_s'):
        if cfg[key] <= 0: raise ValueError(key)
    for key in ('min_shared_frames', 'expire_after_misses', 'qwen_max_new_tokens'):
        if not isinstance(cfg[key], int) or cfg[key] < 1: raise ValueError(key)
    for key in ('median_mask_iou', 'agreement_iou', 'agreement_fraction', 'score_margin', 'visible_box_iou', 'duplicate_box_iou'):
        if not 0 < cfg[key] <= 1: raise ValueError(key)
    for key in ('strict_duplicate_mask_iou','strict_duplicate_containment','strict_min_box_iou'):
        if not 0 < cfg[key] <= 1: raise ValueError(key)
    if cfg['strict_max_area_ratio'] < 1: raise ValueError('strict_max_area_ratio')
    if cfg['coordinate_mode'] not in ('normalized_1000', 'native_pixels'):
        raise ValueError('Coordinate convention must be explicit')
    if cfg['coordinate_mode']=='native_pixels' and cfg['prompt']==PROMPT:
        raise ValueError('Native-pixel mode requires an explicit matching prompt')
    if cfg['dtype'] not in ('float32', 'float16', 'bfloat16'): raise ValueError('dtype')
    if cfg['qwen_min_pixels'] > cfg['qwen_max_pixels']: raise ValueError('Pixel bounds')
    return cfg

def detector_fingerprint(cfg):
    return fingerprint({'parser_version':3, **{k: cfg[k] for k in ('qwen_model', 'qwen_revision', 'prompt',
        'coordinate_mode', 'qwen_min_pixels', 'qwen_max_pixels', 'qwen_max_new_tokens', 'dtype', 'seed')}})
