import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

from PIL import Image

from . import run_tracklet_verification as verifier


METHOD = 'first_answer_token_binary_softmax'
PROBABILITY_FIELDS = ('score_yes', 'p_yes', 'p_no', 'answer_mass', 'greedy_token_prob')


def probabilities(torch, logits, label_tokens):
    if logits.ndim != 2 or len(label_tokens) != 2 or label_tokens[0] == label_tokens[1]:
        raise ValueError('Expected a batch of next-token logits and two distinct label tokens.')
    raw = logits.float()
    log_probs = torch.log_softmax(raw, dim=-1)
    label_logits = raw[:, label_tokens]
    label_probs = log_probs[:, label_tokens].exp()
    yes_scores = torch.sigmoid(label_logits[:, 0] - label_logits[:, 1])
    greedy_token_ids = raw.argmax(dim=-1)
    greedy_probs = log_probs.gather(1, greedy_token_ids[:, None]).squeeze(1).exp()
    values = torch.cat((label_logits, label_probs, yes_scores[:, None], greedy_probs[:, None]), dim=1)
    return values.cpu().tolist(), greedy_token_ids.cpu().tolist()


def score_batch(model, bundle, batch):
    images = []
    for row in batch:
        for relative in row['crops']:
            with Image.open(bundle / relative) as image:
                images.append(image.convert('RGB'))
    inputs = model.processor(text=[model.text] * len(batch), images=images, padding=True,
                             return_tensors='pt', min_pixels=verifier.MIN_PIXELS,
                             max_pixels=verifier.MAX_PIXELS).to(model.device)
    with model.torch.inference_mode():
        output = model.model.generate(
            **inputs, max_new_tokens=1, do_sample=False, temperature=None, top_p=None, top_k=None,
            return_dict_in_generate=True, output_logits=True, logits_to_keep=1,
        )
        if len(output.logits) != 1 or output.logits[0].shape[0] != len(batch):
            raise RuntimeError('Expected exactly one raw next-token distribution per tracklet.')
        values, tokens = probabilities(model.torch, output.logits[0], model.label_tokens)
    labels = dict(zip(model.label_tokens, verifier.LABELS, strict=True))
    results = []
    for (yes_logit, no_logit, p_yes, p_no, score_yes, greedy_prob), token in zip(values, tokens, strict=True):
        result = {
            'score_yes': score_yes,
            'p_yes': p_yes,
            'p_no': p_no,
            'answer_mass': min(p_yes + p_no, 1.0),
            'yes_logit': yes_logit,
            'no_logit': no_logit,
            'greedy_token_id': token,
            'greedy_token_text': model.processor.tokenizer.decode([token], skip_special_tokens=False),
            'greedy_token_prob': greedy_prob,
            'greedy_label': labels.get(token),
        }
        validate_score(result)
        results.append(result)
    return results


def batched_scores(model, bundle, batch):
    try:
        return score_batch(model, bundle, batch)
    except model.torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
    model.torch.cuda.empty_cache()
    midpoint = len(batch) // 2
    return batched_scores(model, bundle, batch[:midpoint]) + batched_scores(model, bundle, batch[midpoint:])


def validate_score(row):
    if (any(type(row[field]) not in (int, float) or not 0 <= row[field] <= 1 for field in PROBABILITY_FIELDS)
            or any(not math.isfinite(row[field]) for field in ('yes_logit', 'no_logit'))
            or type(row['greedy_token_id']) is not int or row['greedy_token_id'] < 0
            or not isinstance(row['greedy_token_text'], str)
            or row['greedy_label'] not in (*verifier.LABELS, None)
            or not math.isclose(row['answer_mass'], row['p_yes'] + row['p_no'], abs_tol=2e-7)):
        raise ValueError('Invalid model score or token diagnostics.')


def check_score(row):
    validate_score(row)
    yes, no = row['yes_logit'], row['no_logit']
    tail = math.exp(-abs(yes - no))
    expected = (1 if yes >= no else tail) / (1 + tail)
    if (not math.isclose(row['score_yes'], expected, abs_tol=2e-6)
            or not math.isclose(row['p_yes'], row['score_yes'] * row['answer_mass'], rel_tol=4e-6, abs_tol=1e-7)):
        raise ValueError(f"Inconsistent logits and probabilities for {row['request_id']}.")


def resume(journal, requests, fingerprint):
    if not journal.exists():
        return {}
    completed = {}
    with journal.open('rb+') as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                stream.seek(offset)
                stream.truncate()
                break
            row = json.loads(line)
            key = row['request_id']
            if (row['run_fingerprint'] != fingerprint or key not in requests or key in completed
                    or any(row.get(field) != value for field, value in requests[key].items())):
                raise ValueError(f'Invalid or duplicate score checkpoint at byte {offset}.')
            validate_score(row)
            completed[key] = row
    return completed


def settings_for(input_sha256, device, batch_size):
    settings = {
        'schema_version': 1, 'method': METHOD, 'model': verifier.MODEL_ID, 'revision': verifier.REVISION,
        'dtype': 'bfloat16', 'probability_dtype': 'float32', 'seed': verifier.SEED,
        'device': device, 'batch_size': batch_size, 'labels': list(verifier.LABELS),
        'min_pixels': verifier.MIN_PIXELS, 'max_pixels': verifier.MAX_PIXELS,
        'scorer_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
        'verifier_sha256': sha256(Path(verifier.__file__).read_bytes()).hexdigest(),
        'prompt_sha256': sha256(verifier.PROMPT.encode()).hexdigest(), 'input_sha256': input_sha256,
    }
    return {**settings, 'run_fingerprint': sha256(verifier.encode(settings).encode()).hexdigest()}


def score(bundle, output, device, batch_size, model_dir):
    requests, input_sha256 = verifier.input_requests(bundle)
    run = settings_for(input_sha256, device, batch_size)
    fingerprint = run['run_fingerprint']
    with verifier.run_lock(output):
        provenance, journal = output / 'run.json', output / 'checkpoint.jsonl'
        if provenance.exists() and json.loads(provenance.read_text(encoding='utf-8')) != run:
            raise ValueError('Existing scores are from a different input or runtime configuration.')
        if not provenance.exists():
            verifier.save_text(provenance, verifier.encode(run) + '\n')
        verifier.save_text(output / 'prompt.txt', verifier.PROMPT + '\n')
        completed = resume(journal, requests, fingerprint)
        pending = [row for key, row in requests.items() if key not in completed]
        print(f'Scored {len(completed)}/{len(requests)} tracklets', flush=True)
        runtime = output / 'runtime.json'
        if pending:
            model = verifier.Verifier(device, model_dir)
            versions = {**model.versions, 'label_token_ids': dict(zip(verifier.LABELS, model.label_tokens, strict=True))}
            if runtime.exists() and json.loads(runtime.read_text(encoding='utf-8')) != versions:
                raise ValueError('Resume requires the same runtime versions and label tokens.')
            verifier.save_text(runtime, verifier.encode(versions) + '\n')
            started = time.monotonic()
            with journal.open('a', encoding='utf-8') as checkpoint:
                for start in range(0, len(pending), batch_size):
                    batch = pending[start:start + batch_size]
                    for request, result in zip(batch, batched_scores(model, bundle, batch), strict=True):
                        key = request['request_id']
                        completed[key] = {**request, **result, 'run_fingerprint': fingerprint}
                        checkpoint.write(verifier.encode(completed[key]) + '\n')
                    checkpoint.flush()
                    os.fsync(checkpoint.fileno())
                    if len(completed) % 20 == 0 or len(completed) == len(requests):
                        print(f'Scored {len(completed)}/{len(requests)} tracklets in {time.monotonic() - started:.1f}s',
                              flush=True)
        rows = ''.join(verifier.encode(completed[key]) + '\n' for key in requests)
        views = Counter(row['view'] for row in completed.values())
        summary = {
            **run, 'status': 'complete', 'total': len(completed),
            'scores_sha256': sha256(rows.encode()).hexdigest(),
            'views': {view: {'total': count} for view, count in sorted(views.items())},
            'versions': json.loads(runtime.read_text(encoding='utf-8')) if runtime.is_file() else {},
        }
        verifier.save_text(output / 'scores.jsonl', rows)
        verifier.save_text(output / 'summary.json', verifier.encode(summary) + '\n')
        print(verifier.encode(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description='Score Qwen YES versus NO for three thermal crops per tracklet.')
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    bundle = args.input.resolve(strict=True)
    if args.validate_only:
        requests, fingerprint = verifier.input_requests(bundle)
        print(verifier.encode({'requests': len(requests), **settings_for(fingerprint, args.device, args.batch_size)}))
        return
    if args.output is None or args.batch_size < 1:
        parser.error('Provide --output and a positive --batch-size.')
    output = args.output.resolve()
    if output.is_relative_to(bundle) or bundle.is_relative_to(output):
        parser.error('Use a separate output directory.')
    model_dir = args.model_dir.resolve(strict=True) if args.model_dir else None
    if model_dir and model_dir.name != verifier.REVISION:
        parser.error('The local model directory must be the exact pinned snapshot.')
    score(bundle, output, args.device, args.batch_size, model_dir)


if __name__ == '__main__':
    main()
