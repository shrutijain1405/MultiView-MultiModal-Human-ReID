import argparse
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys

from thermal_mosaic.cli import main as geometry_cli
from thermal_mosaic.io import sha256, write_json

from . import run_tracklet_verification as qwen
from .score_tracklet_confidence import check_score
from .size_filter_tracklets import write_cleaned


CONFIDENCE_CUTOFF = 0.10
VIEW_NAMES = ('view-a', 'view-b')
PREPROCESSING = ('auto', 'raw', 'clahe', 'gaussian_clahe')


def invoke(module, *arguments):
    environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    subprocess.run([sys.executable, '-m', module, *map(str, arguments)], env=environment, check=True)


def run_workflow(*arguments):
    invoke('thermal_mosaic.workflow', *arguments)


def match_scores(bundle, scores):
    requests, input_sha256 = qwen.input_requests(bundle)
    report = json.loads((scores.parent / 'summary.json').read_text(encoding='utf-8'))
    if (report.get('status') != 'complete' or report.get('input_sha256') != input_sha256
            or report.get('model') != qwen.MODEL_ID or report.get('revision') != qwen.REVISION
            or report.get('method') != 'first_answer_token_binary_softmax'
            or report.get('scores_sha256') != sha256(scores)
            or report.get('prompt_sha256') != qwen.sha256(qwen.PROMPT.encode()).hexdigest()):
        raise ValueError('Qwen score provenance does not match the exact prepared crops.')
    values = {}
    with scores.open(encoding='utf-8') as stream:
        for row in map(json.loads, stream):
            key = row['request_id']
            if (key in values or key not in requests or row['run_fingerprint'] != report['run_fingerprint']
                    or any(row.get(field) != value for field, value in requests[key].items())):
                raise ValueError(f'Score row does not match its trajectory and crop evidence: {key}.')
            check_score(row)
            values[key] = row['score_yes']
    if values.keys() != requests.keys() or len(values) != report['total']:
        raise ValueError('Each tracklet must have exactly one Qwen score.')
    return values


def write_selected(prepared, selected, values):
    observations = prepared / 'tracklets' / 'observations.jsonl'
    retained = set()
    selected.parent.mkdir(parents=True, exist_ok=True)
    with observations.open(encoding='utf-8') as source, selected.open('x', encoding='utf-8') as output:
        for line in source:
            tracklet = json.loads(line)['tracklet_id']
            if values[f'{prepared.name}:{tracklet}'] >= CONFIDENCE_CUTOFF:
                retained.add(tracklet)
                output.write(line)
    return len(retained)


def reconstruct(run, vocabulary, preprocessing, media):
    common = ('--run', run)
    note = ('--note', 'Advance the audited production pipeline stage.')
    run_workflow('approve', *common, '--stage', 'index', *note)
    run_workflow('mosaic', *common, '--stage', 'preprocessing', *media)
    if preprocessing == 'auto':
        run_workflow('approve', *common, '--stage', 'preprocessing', *note)
    else:
        geometry_cli(list(map(str, ('approve', *common, '--stage', 'preprocessing',
                                     '--variant', preprocessing, *note))))
    run_workflow('mosaic', *common, '--stage', 'keyframes', *media)
    run_workflow('approve', *common, '--stage', 'tracking', *note)
    run_workflow('mosaic', *common, '--stage', 'colmap', '--vocab-tree', vocabulary, *media)
    run_workflow('approve', *common, '--stage', 'colmap', *note)
    plane = run / 'projection' / 'plane'
    run_workflow('mosaic', *common, '--stage', 'plane', *media)
    run_workflow('localize', *common, '--sfm', run / 'sfm' / 'colmap', '--plane', plane,
                 '--output', run / 'localization', *media)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Track, score and reconstruct two thermal videos independently.')
    for key in ('video-a', 'video-b', 'vocab-tree', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    for key in ('qwen-model', 'sam-model', 'qwen-scorer-model', 'scores', 'tracklets-a', 'tracklets-b',
                'ground-truth-a', 'ground-truth-b', 'prompt-file'):
        parser.add_argument(f'--{key}', type=Path)
    for view in ('a', 'b'):
        parser.add_argument(f'--preprocessing-{view}', choices=PREPROCESSING, default='auto')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--ffprobe', default='ffprobe')
    args = parser.parse_args(argv)
    cached_tracks = (args.tracklets_a, args.tracklets_b)
    ground_truth = (args.ground_truth_a, args.ground_truth_b)
    if any(cached_tracks) and not all(cached_tracks):
        parser.error('Supply normalized size-filtered tracklets for both views.')
    if any(ground_truth) and not all(ground_truth):
        parser.error('Supply ground truth for both views or omit it.')
    if not all(cached_tracks) and not (args.qwen_model and args.sam_model):
        parser.error('Supply Qwen and SAM3 checkpoints to generate fresh tracklets.')
    if args.threads < 1 or args.batch_size < 1:
        parser.error('Thread count and score batch size must be positive.')
    scorer_model = args.qwen_scorer_model or args.qwen_model
    if args.scores is None and scorer_model is None:
        parser.error('Supply a Qwen scorer checkpoint or saved scores with their summary.json.')

    output = args.output.resolve()
    videos = [path.resolve(strict=True) for path in (args.video_a, args.video_b)]
    vocabulary = args.vocab_tree.resolve(strict=True)
    if args.scores is not None:
        args.scores = args.scores.resolve(strict=True)
        if not (args.scores.parent / 'summary.json').is_file():
            parser.error('Saved Qwen scores require their adjacent summary.json.')
    if scorer_model is not None:
        scorer_model = scorer_model.resolve(strict=True)
        if args.scores is None and scorer_model.name != qwen.REVISION:
            parser.error(f'The scorer model must be the pinned snapshot {qwen.REVISION}.')
    output.mkdir(parents=True, exist_ok=False)
    views = [output / name for name in VIEW_NAMES]
    size_stage = [output / 'size-filtered' / name for name in VIEW_NAMES]
    media = ('--threads', args.threads, '--ffmpeg', args.ffmpeg)
    for view, video, cached, truth, size_run in zip(VIEW_NAMES, videos, cached_tracks, ground_truth, size_stage):
        if cached is None:
            raw = output / 'tracked' / view
            prompt = ('--prompt-file', args.prompt_file) if args.prompt_file else ()
            run_workflow('prepare', '--video', video, '--output', raw,
                         '--qwen-model', args.qwen_model, '--sam-model', args.sam_model,
                         '--device', args.device, '--ffprobe', args.ffprobe, *media, *prompt)
            cached = output / 'size-filtered' / f'{view}.jsonl'
            write_cleaned(raw, cached)
        run_workflow('prepare', '--video', video, '--tracklets', cached, '--output', size_run,
                     '--ffprobe', args.ffprobe, *media)
        if truth:
            run_workflow('evaluate-tracklets', '--run', size_run, '--ground-truth', truth,
                         '--output', size_run / 'evaluation' / 'tracklets')

    bundle = output / 'scoring-crops'
    invoke('stitched_reid.prepare_tracklet_verification', '--view-a', size_stage[0], '--view-b', size_stage[1],
           '--output', bundle, *media)
    score_directory = output / 'scorer'
    scores = score_directory / 'scores.jsonl'
    if args.scores is None:
        invoke('stitched_reid.score_tracklet_confidence', '--input', bundle, '--output', score_directory,
               '--model-dir', scorer_model, '--device', args.device, '--batch-size', args.batch_size)
        values = match_scores(bundle, scores)
    else:
        values = match_scores(bundle, args.scores)
        score_directory.mkdir()
        copyfile(args.scores, scores)
        copyfile(args.scores.parent / 'summary.json', score_directory / 'summary.json')

    preprocessing = (args.preprocessing_a, args.preprocessing_b)
    retained = {}
    for view, video, size_run, variant in zip(views, videos, size_stage, preprocessing):
        selected = output / 'confidence-filtered' / f'{view.name}.jsonl'
        retained[view.name] = write_selected(size_run, selected, values)
        run_workflow('prepare', '--video', video, '--tracklets', selected, '--output', view,
                     '--ffprobe', args.ffprobe, *media)
        reconstruct(view, vocabulary, variant, media)

    write_json(output / 'prepared-views.json', {
        'status': 'complete', 'views': dict(zip(VIEW_NAMES, map(str, views))), 'scores': str(scores),
        'scores_sha256': sha256(scores), 'confidence_cutoff': CONFIDENCE_CUTOFF,
        'retained_tracklets': retained, 'source_tracklets': 'imported_size_filtered' if all(cached_tracks) else 'qwen_sam3',
    })


if __name__ == '__main__':
    main()
