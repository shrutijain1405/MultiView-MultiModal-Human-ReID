from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path

from .cli import parser, read_state
from .io import sha256


def _run_command(arguments):
    options = parser().parse_args(arguments)
    return options.func(options)


def _tracklet_input(run):
    manifest_path = run / 'tracklets' / 'manifest.json'
    observations = run / 'tracklets' / 'observations.jsonl'
    if not manifest_path.is_file() or not observations.is_file():
        raise ValueError('Prepare and review the person tracklets before running the mosaic stages.')
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict) or manifest.get('status') != 'complete':
        raise ValueError('The person tracklet stage has not completed.')
    digest = sha256(observations)
    if manifest.get('observations_sha256') != digest:
        raise ValueError('The normalized tracklet observations differ from their manifest.')
    if manifest.get('frame_index_sha256') != sha256(run / 'frame_index.json'):
        raise ValueError('The tracklet observations were prepared for a different frame index.')
    return observations, digest


def _check_preprocessing(run, tracklets_digest):
    state = read_state(run)
    selected_path = run / 'selected_preprocessing.json'
    if not selected_path.is_file():
        raise ValueError('Review and approve preprocessing before continuing.')
    selection = json.loads(selected_path.read_text())
    record = state.get('reviews', {}).get(selection.get('review'), {})
    if record.get('status') != 'approved':
        raise ValueError('Review and approve preprocessing before continuing.')
    summary_path = run / record['directory'] / 'summary.json'
    if sha256(summary_path) != selection.get('review_summary_sha256'):
        raise ValueError('The approved preprocessing summary changed.')
    summary = json.loads(summary_path.read_text())
    if summary.get('box_audit', {}).get('sha256') != tracklets_digest:
        raise ValueError('The approved preprocessing review used different person tracklets.')


def run_mosaic_stage(
    run: Path,
    stage: str,
    *,
    vocabulary_tree: Path | None = None,
    camera_calibration: Path | None = None,
    static_exclusions=(),
    ffmpeg: str = 'ffmpeg',
    threads: int = 2,
    allow_display_conversion: bool = False,
    sfm_approved: bool = False,
) -> Path:
    if stage not in ('preprocessing', 'keyframes', 'colmap', 'plane'):
        raise ValueError(f'Unknown mosaic stage: {stage}.')
    if camera_calibration is not None and stage != 'colmap':
        raise ValueError('--camera-calibration applies to the colmap stage.')
    if static_exclusions and stage != 'preprocessing':
        raise ValueError('--exclude-static-box applies to the preprocessing stage.')
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError('Threads must be a positive integer.')
    run = Path(run).expanduser().resolve()
    observations, digest = _tracklet_input(run)
    video_options = ['--run', str(run), f'--ffmpeg={ffmpeg}', '--threads', str(threads)]

    if stage == 'preprocessing':
        command = ['review', *video_options, '--predictions', str(observations)]
        for box in static_exclusions:
            command.extend(['--exclude-static-box', *map(str, box)])
        if allow_display_conversion:
            command.append('--allow-display-conversion')
        _run_command(command)
        return run / 'reviews' / 'preprocessing' / 'review.html'

    _check_preprocessing(run, digest)
    if stage == 'keyframes':
        _run_command(['track', *video_options])
        return run / 'tracking' / 'tracking' / 'review.html'

    native = run / 'alignment' / 'colmap_native'
    sfm = run / 'sfm' / 'colmap'
    if stage == 'colmap':
        from .native_keyframes import prepare_native_keyframes
        from .sfm_baseline import VOCAB_TREE_SHA256, _runtime, run_sfm_baseline
        from .sfm_review import write_sfm_review

        if sfm.exists():
            raise ValueError(f'COLMAP output already exists at {sfm}; use a new run to reconstruct again.')
        if vocabulary_tree is None:
            raise ValueError('Provide the pinned COLMAP vocabulary with --vocab-tree.')
        vocabulary_tree = Path(vocabulary_tree).expanduser().resolve()
        if not vocabulary_tree.is_file() or sha256(vocabulary_tree) != VOCAB_TREE_SHA256:
            raise ValueError('Provide the pinned COLMAP vocabulary tree with its expected SHA-256.')
        _runtime()
        if not (native / 'prepared.json').is_file():
            prepare_native_keyframes(run, native, ffmpeg=ffmpeg, threads=threads)
        run_sfm_baseline(Namespace(run=run, native_cache=native, output=sfm,
                                   vocab_tree=vocabulary_tree, threads=threads, camera_calibration=camera_calibration))
        return write_sfm_review(sfm)

    if sfm_approved is not True:
        raise ValueError('Review and explicitly approve the COLMAP reconstruction before fitting the plane.')
    if not (sfm / 'summary.json').is_file():
        raise ValueError('Run the COLMAP reconstruction before fitting the plane.')
    summary = json.loads((sfm / 'summary.json').read_text())
    if summary.get('status') != 'reconstructed' or not summary.get('model_count'):
        raise ValueError('COLMAP has no reconstructed model for the plane stage. Review its diagnostics.')

    from .plane_checkpoint import run_plane_checkpoint

    output = run / 'projection' / 'plane'
    report = run_plane_checkpoint(Namespace(sfm=sfm, run=run, native_cache=native,
                                           output=output, threads=threads))
    return output / report['review']
