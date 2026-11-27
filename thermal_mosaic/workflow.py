from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import cli
from .io import sha256, verify_identity, write_json
from .map_predictions import normalize_predictions


TRACKLET_FIELDS = {
    'canonical': ('frame_id', 'timestamp_seconds', 'bbox_xywh'),
    'legacy': ('source_video_frame', 'source_video_pts_seconds', 'bbox_xywh_pixels'),
}


def write_observations(destination, frames):
    with destination.open('x', encoding='utf-8') as output:
        for frame in frames:
            for detection in frame['boxes']:
                row = {
                    'frame_id': frame['frame_id'],
                    'timestamp_seconds': frame['timestamp_seconds'],
                    'bbox_xywh': detection['xywh'],
                    'tracklet_id': detection['tracklet_id'],
                    'label': detection['label'],
                }
                if detection['score'] is not None:
                    row['confidence'] = detection['score']
                for name in ('trajectory_id', 'parent_tracklet_id'):
                    if name in detection:
                        row[name] = detection[name]
                original = detection.get('original_source', {})
                if 'frame_id' in original:
                    row['original_source_video_frame'] = original['frame_id']
                if 'timestamp_seconds' in original:
                    row['original_source_video_pts_seconds'] = original['timestamp_seconds']
                output.write(json.dumps(row, allow_nan=False) + '\n')


def prepare(args):
    from .tracklet_review import write_tracklet_review

    video = args.video.expanduser().resolve(strict=True)
    if not video.is_file():
        raise ValueError('--video must be a regular video file.')
    supplied = args.tracklets.expanduser().resolve(strict=True) if args.tracklets else None
    hybrid = None
    if supplied is not None:
        if not supplied.is_file():
            raise ValueError('--tracklets must point to a JSONL file.')
        if any(value is not None for value in (args.sam_model, args.device, args.dtype, args.prompt_file,
                                               args.min_model_load_memory_gib)):
            raise ValueError('Qwen + SAM3 inference options apply only to --qwen-model.')
    else:
        from .hybrid_tracking import configure

        if args.sam_model is None:
            raise ValueError('Tracking requires both --qwen-model and --sam-model.')
        if args.allow_trailing_tracklets or args.tracklet_format != 'canonical':
            raise ValueError('Tracklet import options apply only to --tracklets.')
        hybrid = configure(video, args.qwen_model, args.sam_model, device=args.device,
                           dtype=args.dtype, prompt_file=args.prompt_file,
                           min_model_load_memory_gib=args.min_model_load_memory_gib)

    run = args.output.expanduser().resolve()
    run.mkdir(parents=True, exist_ok=False)
    cli.main(['index', '--video', str(video), '--output', str(run), '--ffprobe', args.ffprobe,
              '--threads', str(args.threads)])
    index_path = run / 'frame_index.json'
    index = json.loads(index_path.read_text())
    with TemporaryDirectory(prefix='.tracklets-', dir=run) as staging:
        bundle = Path(staging) / 'tracklets'
        bundle.mkdir()
        source = supplied
        input_format = args.tracklet_format
        generation = None
        if hybrid is not None:
            from .hybrid_tracking import generate_tracklets

            config, versions = hybrid
            source, generation = generate_tracklets(index, bundle / 'hybrid', config=config, versions=versions,
                                                    ffmpeg=args.ffmpeg, threads=args.threads)
            input_format = 'legacy'
        normalized = normalize_predictions(source, index_path, *TRACKLET_FIELDS[input_format],
                                           id_field='tracklet_id', preserve_trajectory_id=True)
        audit = normalized['audit']
        if audit['excluded_before_index_rows'] or (audit['excluded_after_index_rows'] and not args.allow_trailing_tracklets):
            raise ValueError('Tracklets reference frames outside the input. Use --allow-trailing-tracklets only for a verified prefix clip.')
        if audit['duplicate_identity_frame_rows']:
            raise ValueError('Each tracklet may have only one observation per frame.')
        destination = bundle / 'observations.jsonl'
        write_observations(destination, normalized['frames'])
        review = write_tracklet_review(index, normalized['frames'], audit, bundle / 'review',
                                      ffmpeg=args.ffmpeg, threads=args.threads)
        verify_identity(index['source_identity'])
        source_identity = normalized['source']
        if supplied is None:
            source_identity = {**source_identity, 'path': str(source.relative_to(bundle)), 'path_relative_to': 'tracklets'}
        manifest = {
            'schema_version': 1,
            'status': 'complete',
            'mode': 'imported' if supplied is not None else 'generated',
            'video_identity': index['source_identity'],
            'frame_index_sha256': sha256(index_path),
            'source': source_identity,
            'observations': destination.name,
            'observations_sha256': sha256(destination),
            'review': str(review.relative_to(bundle)),
            'allow_trailing_tracklets': args.allow_trailing_tracklets,
            'audit': audit,
            'tracker': generation,
        }
        write_json(bundle / 'manifest.json', manifest)
        bundle.rename(run / 'tracklets')
    return run / 'tracklets' / manifest['review']


def colmap_approval(run):
    approval = run / 'sfm' / 'colmap_approval.json'
    if not approval.is_file():
        return False
    summary = run / 'sfm' / 'colmap' / 'summary.json'
    record = json.loads(approval.read_text())
    return summary.is_file() and record['summary_sha256'] == sha256(summary)


def approve(args):
    run = args.run.expanduser().resolve()
    cli.read_state(run)
    if not (run / 'tracklets' / 'manifest.json').is_file():
        raise ValueError('Prepare and review the person tracklets before approving a stage.')
    if args.stage == 'colmap':
        colmap = run / 'sfm' / 'colmap'
        summary_path = colmap / 'summary.json'
        if not (colmap / 'review.html').is_file() or not summary_path.is_file():
            raise ValueError('A COLMAP review is required before approval.')
        if json.loads(summary_path.read_text())['status'] != 'reconstructed':
            raise ValueError('There is no reconstructed model to approve.')
        write_json(colmap.parent / 'colmap_approval.json', {
            'approved_at': cli.now(), 'note': args.note, 'summary_sha256': sha256(summary_path),
        })
        return None
    command = ['approve', '--run', str(run), '--stage', args.stage, '--note', args.note]
    if args.stage == 'preprocessing':
        command += ['--variant', 'auto']
    cli.main(command)
    return None


def mosaic(args):
    from .mosaic_stages import run_mosaic_stage

    run = args.run.expanduser().resolve()
    return run_mosaic_stage(run, args.stage, vocabulary_tree=args.vocab_tree, ffmpeg=args.ffmpeg,
                            camera_calibration=getattr(args, 'camera_calibration', None),
                            static_exclusions=getattr(args, 'exclude_static_box', None) or (),
                            threads=args.threads, allow_display_conversion=args.allow_display_conversion,
                            sfm_approved=args.stage == 'plane' and colmap_approval(run))


def localize(args):
    from .localization import run_localization

    return run_localization(args)


def group_tracklets_command(args):
    from .tracklet_group_stage import run_tracklet_group_stage

    return run_tracklet_group_stage(args)


def group_media_command(args):
    from .tracklet_evidence_stage import run_tracklet_evidence_stage

    return run_tracklet_evidence_stage(args)


def group_dbscan_command(args):
    from .tracklet_dbscan_stage import run_tracklet_dbscan_stage

    return run_tracklet_dbscan_stage(args)


def evaluate_groups_command(args):
    from .tracklet_eval_stage import run_tracklet_evaluation

    return run_tracklet_evaluation(args)


def evaluate_tracklets_command(args):
    from .tracklet_eval_stage import run_tracking_evaluation

    return run_tracking_evaluation(args)


def parser():
    root = argparse.ArgumentParser(
        prog='video-panorama',
        description='Generate hybrid person tracklets, build a COLMAP mosaic, and group tracklets with DBSCAN.',
    )
    commands = root.add_subparsers(dest='command', required=True)
    intake = commands.add_parser('prepare', help='Index the video, import or generate person tracklets, and write a review.')
    intake.add_argument('--video', type=Path, required=True)
    intake.add_argument('--output', type=Path, required=True)
    source = intake.add_mutually_exclusive_group(required=True)
    source.add_argument('--tracklets', type=Path, help='Existing person observations, one JSON object per line.')
    source.add_argument('--qwen-model', type=Path, help='Local Qwen3-VL-8B-Instruct model snapshot.')
    intake.add_argument('--sam-model', type=Path, help='Local SAM3 model snapshot used with --qwen-model.')
    intake.add_argument('--device', help='cpu or cuda:N for Qwen + SAM3. Default: cuda:0.')
    intake.add_argument('--dtype', choices=['float32', 'float16', 'bfloat16'],
                        help='Tracking precision. Default: bfloat16 on CUDA, float32 on CPU.')
    intake.add_argument('--prompt-file', type=Path, help='Optional grounding prompt with normalized-1000 XYXY JSON output.')
    intake.add_argument('--min-model-load-memory-gib', type=float,
                        help='Required available host RAM before model loading (default 32 GiB).')
    intake.add_argument('--tracklet-format', choices=TRACKLET_FIELDS, default='canonical')
    intake.add_argument('--allow-trailing-tracklets', action='store_true', help='Discard and count observations after a verified prefix clip.')
    intake.add_argument('--ffprobe', default='ffprobe')
    intake.add_argument('--ffmpeg', default='ffmpeg')
    intake.add_argument('--threads', type=int, default=2)
    intake.set_defaults(func=prepare)

    approval = commands.add_parser('approve', help='Approve a completed review, without running the next stage.')
    approval.add_argument('--run', type=Path, required=True)
    approval.add_argument('--stage', choices=['index', 'preprocessing', 'tracking', 'colmap'], required=True)
    approval.add_argument('--note', default='Explicit operator approval through the CLI.')
    approval.set_defaults(func=approve)

    stages = commands.add_parser('mosaic', help='Run one stage and stop with a review.')
    stages.add_argument('--run', type=Path, required=True)
    stages.add_argument('--stage', choices=['preprocessing', 'keyframes', 'colmap', 'plane'], required=True)
    stages.add_argument('--vocab-tree', type=Path)
    stages.add_argument('--camera-calibration', type=Path, help='Fixed native SIMPLE_RADIAL calibration JSON for COLMAP.')
    stages.add_argument('--exclude-static-box', action='append', nargs=4, type=float,
                        metavar=('LEFT', 'TOP', 'WIDTH', 'HEIGHT'), help='Exclude a fixed native-raster rectangle during preprocessing.')
    stages.add_argument('--ffmpeg', default='ffmpeg')
    stages.add_argument('--threads', type=int, default=2)
    stages.add_argument('--allow-display-conversion', action='store_true')
    stages.set_defaults(func=mosaic)

    localization = commands.add_parser('localize', help='Estimate poses for remaining frames against a fixed COLMAP reconstruction.')
    localization.add_argument('--run', type=Path, required=True, help='Indexed video run to localize.')
    localization.add_argument('--sfm', type=Path, required=True, help='Existing completed COLMAP output.')
    localization.add_argument('--output', type=Path, required=True, help='New localization output directory.')
    localization.add_argument('--reference-run', type=Path, help='Original approved mosaic run, if relocated.')
    localization.add_argument('--native-cache', type=Path, help='Original native keyframe cache, if relocated.')
    localization.add_argument('--plane', type=Path, help='Existing plane preview for map coordinates in the review.')
    localization.add_argument('--model-id', type=int, help='Existing sparse model ID. Defaults to the largest registered model.')
    localization.add_argument('--video-sha256', help='Expected original video hash when source identity paths have changed.')
    localization.add_argument('--ffmpeg', default='ffmpeg')
    localization.add_argument('--threads', type=int, default=4, help='Number of CPU workers.')
    localization.set_defaults(func=localize)

    groups = commands.add_parser('group-tracklets', help='Project person tracklets onto the mosaic and group them with DBSCAN.')
    groups.add_argument('--run', type=Path, required=True, help='Indexed run with normalized tracklets.')
    groups.add_argument('--localization', type=Path, required=True, help='Completed per-frame localization.')
    groups.add_argument('--plane', type=Path, required=True, help='Saved plane preview used by localization.')
    groups.add_argument('--output', type=Path, required=True, help='New directory for the group review.')
    groups.set_defaults(func=group_tracklets_command)

    media = commands.add_parser('group-media', help='Add original-video crops, source samples and member clips to a group review.')
    media.add_argument('--run', type=Path, required=True, help='Indexed run with the original tracklet observations.')
    media.add_argument('--groups', type=Path, required=True, help='Existing tracklet group review.')
    media.add_argument('--output', type=Path, required=True, help='New directory for the group evidence review.')
    media.add_argument('--ffmpeg', default='ffmpeg')
    media.add_argument('--threads', type=int, default=4)
    media.set_defaults(func=group_media_command)

    dbscan = commands.add_parser('group-dbscan', help='Regroup projected tracklets by their median map locations.')
    dbscan.add_argument('--run', type=Path, required=True, help='Indexed video run for the group review.')
    dbscan.add_argument('--groups', type=Path, required=True, help='Existing tracklet group review with projected paths.')
    dbscan.add_argument('--output', type=Path, required=True, help='New directory for the DBSCAN review.')
    dbscan.set_defaults(func=group_dbscan_command)

    tracking_evaluation = commands.add_parser('evaluate-tracklets', help='Measure tracklet identity and annotated box coverage.')
    tracking_evaluation.add_argument('--run', type=Path, required=True, help='Indexed run with normalized tracklets.')
    tracking_evaluation.add_argument('--ground-truth', type=Path, required=True, help='Ground-truth JSON in source-frame coordinates.')
    tracking_evaluation.add_argument('--output', type=Path, required=True, help='New directory for the evaluation report.')
    tracking_evaluation.set_defaults(func=evaluate_tracklets_command)

    evaluation = commands.add_parser('evaluate-groups', help='Measure group identities, missed casualties, and splits.')
    evaluation.add_argument('--run', type=Path, required=True, help='Indexed run with normalized tracklets.')
    evaluation.add_argument('--groups', type=Path, required=True, help='Saved review of predicted tracklet groups.')
    evaluation.add_argument('--ground-truth', type=Path, required=True, help='Ground-truth JSON in source-frame coordinates.')
    evaluation.add_argument('--output', type=Path, required=True, help='New directory for the evaluation report.')
    evaluation.set_defaults(func=evaluate_groups_command)
    return root


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    if getattr(args, 'threads', 1) < 1:
        arguments.error('--threads must be positive.')
    try:
        review = args.func(args)
    except (ValueError, RuntimeError, OSError, ImportError, KeyError) as error:
        arguments.exit(2, f'ERROR: {error}\n')
    if review is not None:
        print(json.dumps({'review': str(review)}), flush=True)


if __name__ == '__main__':
    main()
