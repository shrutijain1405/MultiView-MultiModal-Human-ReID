from ..common import fingerprint

DEFAULTS = {
    'query_interval_s': 1.0, 'chunk_duration_s': 20.0, 'chunk_overlap_s': 0.0,
    'minimum_chunk_s': 4.0, 'score_margin': 0.1,
    'visible_box_iou': 0.3, 'duplicate_box_iou': 0.95,
    'expire_after_misses': 5,
    'minimum_available_memory_gib': 32.0, 'runtime_memory_floor_gib': 8.0,
    'device': 'cuda:0', 'dtype': 'bfloat16', 'seed': 42,
    'qwen_max_new_tokens': 2048, 'qwen_min_pixels': 65536,
    'qwen_max_pixels': 1048576, 'qwen_retries': 0,
    'coordinate_mode': 'normalized_1000', 'local_files_only': True,
    'invalid_qwen_policy': 'no_evidence',
    'tracking_mode': 'simple_tracklets',
}


def detector_fingerprint(cfg):
    return fingerprint({'parser_version':3, **{k: cfg[k] for k in ('qwen_model', 'qwen_revision', 'prompt',
        'coordinate_mode', 'qwen_min_pixels', 'qwen_max_pixels', 'qwen_max_new_tokens', 'dtype', 'seed')}})
