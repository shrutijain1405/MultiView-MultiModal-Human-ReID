from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image


MODEL_ID = 'Qwen/Qwen3-VL-8B-Instruct'
REVISION = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
SEED = 42
MIN_PIXELS = 65536
MAX_PIXELS = 1048576
LABELS = ('YES', 'NO')
PROMPT = '''You are verifying one candidate tracklet from overhead drone thermal infrared video in a simulated casualty scenario.

The three images are chronological crops from the same tracklet. The outlined box in each image marks the tracked target. The surrounding margin provides context. Ignore people visible only in the margin or incidental to the tracked target. If an image repeats because the tracklet is short, count it as a single observation.

For this task, a person includes a human actor or a human-shaped mannequin representing a casualty. A person may be lying down, standing, sitting, crouching, or partially occluded. Look for human body shape, the arrangement of the head, torso and limbs, posture, and local context. Human actors often appear warmer and brighter. Mannequins may be darker or similar in brightness to their surroundings. Use brightness as supporting evidence only. Distinguish people from robots, vehicles, equipment, and background objects.

Assess the three images together. Answer YES if the tracked target clearly looks like a person in at least one crop and the other crops are consistent with that interpretation or too unclear to judge. Also answer YES if several partial views together provide convincing evidence of a person. Answer NO if the tracked target appears to be a background object, the person evidence comes from an incidental object entering the box, or the three crops together provide insufficient evidence of a person.

Return exactly one uppercase word for the entire tracklet: YES or NO. Give no per-image labels, coordinates, explanation, or punctuation.'''


def encode(record):
    return json.dumps(record, ensure_ascii=False, allow_nan=False, sort_keys=True)


def input_requests(bundle):
    manifest = bundle / 'requests.jsonl'
    raw = manifest.read_bytes()
    fingerprint = sha256(raw)
    requests = {}
    files = set()
    for line_number, line in enumerate(raw.splitlines(), 1):
        row = json.loads(line)
        key, view, tracklet = (row[name] for name in ('request_id', 'view', 'tracklet_id'))
        crops, frames = row['crops'], row['frame_ids']
        if (view not in ('view-a', 'view-b') or not isinstance(tracklet, str) or not tracklet
                or key != f'{view}:{tracklet}' or key in requests):
            raise ValueError(f'Invalid or duplicate request at line {line_number}.')
        if (len(crops) != 3 or len(frames) != 3 or any(type(i) is not int or i < 1 for i in frames)
                or sorted(frames) != frames or row['distinct_frame_count'] != len(set(frames))
                or len(set(crops)) != len(set(frames))):
            raise ValueError(f'Expected three chronological crop references for {key}.')
        for name in crops:
            path = (bundle / name).resolve(strict=True)
            if not path.is_relative_to(bundle) or not path.is_file():
                raise ValueError(f'Crop is outside the input bundle for {key}.')
            files.add(path)
        requests[key] = row
    for crop in sorted(files):
        with Image.open(crop) as image:
            image.verify()
        fingerprint.update(str(crop.relative_to(bundle)).encode('utf-8'))
        fingerprint.update(sha256(crop.read_bytes()).digest())
    return requests, fingerprint.hexdigest()


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def save_text(path, content):
    with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    Path(stream.name).replace(path)



class Verifier:
    def __init__(self, device, model_dir):
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch, self.device = torch, device
        if device.startswith('cuda') and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
            raise RuntimeError('A CUDA GPU with bfloat16 support is required.')
        torch.manual_seed(SEED)
        target = str(model_dir) if model_dir else MODEL_ID
        options = {'trust_remote_code': False, 'local_files_only': model_dir is not None}
        if model_dir is None:
            options['revision'] = REVISION
        self.processor = AutoProcessor.from_pretrained(target, **options)
        self.processor.tokenizer.padding_side = 'left'
        messages = [{'role': 'user', 'content': [*({'type': 'image'} for _ in range(3)),
                                                  {'type': 'text', 'text': PROMPT}]}]
        self.text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if self.text.count(self.processor.image_token) != 3:
            raise RuntimeError('The prompt must contain three image placeholders.')
        self.label_tokens = self.possible_labels()
        self.model = AutoModelForImageTextToText.from_pretrained(
            target, dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'': device}, **options,
        ).eval()
        self.versions = {'torch': str(torch.__version__), 'transformers': transformers.__version__}

    def possible_labels(self):
        tokenizer = self.processor.tokenizer
        options = []
        for label in LABELS:
            tokens = tokenizer.encode(label, add_special_tokens=False)
            if len(tokens) != 1 or tokenizer.decode(tokens) != label:
                raise RuntimeError(f'The pinned model tokenizer cannot encode {label} as one exact token.')
            options.extend(tokens)
        return options
