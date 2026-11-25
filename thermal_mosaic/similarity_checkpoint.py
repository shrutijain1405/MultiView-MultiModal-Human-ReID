from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
import scipy

from . import __version__
from .io import sha256, write_json
from .refine_alignment import _canonical, _file, _read_json, _settings, _verify_lineage, _workflow_guards


def _payload_sha256(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _code_hashes(package):
    return {path.relative_to(package).as_posix(): sha256(path)
            for path in sorted(package.rglob('*.py')) if '__pycache__' not in path.parts}


def _validate_split(original_edges, training_edges, manifest):
    original = {edge['edge_id']: edge for edge in original_edges}
    training = {edge['edge_id']: edge for edge in training_edges}
    entries = {row['edge_id']: row for row in manifest['edges']}
    if (len(original) != len(original_edges) or len(training) != len(training_edges)
            or len(entries) != len(manifest['edges']) or set(entries) != set(original)):
        raise ValueError('Validation split must cover each measured edge exactly once.')
    if set(training) != {eid for eid, row in entries.items() if row['status'] == 'training'}:
        raise ValueError('Training edges disagree with the frozen split manifest.')
    source_points = [{'edge_id': edge['edge_id'], 'a': edge['a'], 'b': edge['b'],
                      'points_a': edge['points_a'], 'points_b': edge['points_b']} for edge in original_edges]
    if manifest['source_points_sha256'] != _payload_sha256(source_points):
        raise ValueError('Frozen split source-point fingerprint differs from the original observations.')
    for eid, row in entries.items():
        source = original[eid]
        if (row['a'], row['b'], row['kind']) != (source['a'], source['b'], source.get('kind', 'temporal')):
            raise ValueError(f'Validation split changed measured edge identity: {eid}')
        if row['status'] not in ('training', 'excluded'):
            raise ValueError(f'Unknown validation split status: {eid}')
        selected, withheld = row['training_indices'], row['withheld_indices']
        if (any(type(index) is not int for index in selected + withheld)
                or len(selected) != len(set(selected)) or len(withheld) != len(set(withheld))
                or set(selected) & set(withheld)
                or any(index < 0 or index >= len(source['points_a']) for index in selected + withheld)
                or row['training_count'] != len(selected) or row['withheld_count'] != len(withheld)
                or set(selected) | set(withheld) != set(range(len(source['points_a'])))):
            raise ValueError(f'Invalid or overlapping validation split indices: {eid}')
        train_pairs = {tuple(float(value) for value in source['points_a'][index] + source['points_b'][index])
                       for index in selected}
        held_pairs = {tuple(float(value) for value in source['points_a'][index] + source['points_b'][index])
                      for index in withheld}
        if train_pairs & held_pairs:
            raise ValueError(f'Identical coordinate pairs cross the validation split: {eid}')
        if row['status'] == 'training':
            edge = training[eid]
            if (edge['a'], edge['b'], edge['kind']) != (source['a'], source['b'], source.get('kind', 'temporal')):
                raise ValueError(f'Training edge changed measured identity: {eid}')
            for field in ('points_a', 'points_b'):
                if edge[field] != [source[field][index] for index in selected]:
                    raise ValueError(f'Training observations include points outside the frozen split: {eid}')


def run_similarity_checkpoint(args):
    progress = {'created_output': False, 'stage': 'validate_inputs'}
    try:
        return _run_similarity_checkpoint(args, progress)
    except Exception as error:
        if progress['created_output']:
            write_json(progress['output'] / 'summary.json', {
                'stage': 'similarity_checkpoint', 'status': 'failed',
                'failed_phase': progress['stage'], 'error_type': type(error).__name__,
                'error': str(error), 'changes_approval': False})
        raise


def _run_similarity_checkpoint(args, progress):
    from .similarity_geometry import solve_global_similarity
    from .similarity_review import write_similarity_review
    from .similarity_validation import prepare_similarity_validation, evaluate_similarity_validation

    source = args.alignment.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_dir():
        raise ValueError('The alignment input must be an existing directory.')
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Similarity checkpoint output must be separate from the input tree.')
    if output.exists():
        raise ValueError('Similarity checkpoint output already exists; choose a new directory.')
    required = ('nodes.json', 'measured_edges.json', 'attempts.json', 'solution.json')
    optional = ('summary.json', 'config.json', 'candidate_plan.json', 'alignment_policy.json')
    paths, fingerprints, data = {}, {}, {}
    for name in required + optional:
        path = _file(source, name, required=name in required)
        if path:
            paths[name], fingerprints[name], data[name] = path, sha256(path), _read_json(path)
    settings = _settings(data['solution.json'])
    settings_payload_sha256 = _payload_sha256(settings)
    nodes, original_edges, attempts = data['nodes.json'], data['measured_edges.json'], data['attempts.json']
    assets = {'copied_thumbnails': [], 'missing_thumbnails': [],
              'missing_optional_evidence': [name for name in optional if name not in data]}
    for node in nodes:
        name = node.get('thumbnail_path')
        path = _file(source, name) if name else None
        if path and path.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp'):
            raise ValueError('Saved thumbnails must be PNG, JPEG, or WebP images.')
        if path:
            paths[name], fingerprints[name] = path, sha256(path)
        assets['copied_thumbnails' if path else 'missing_thumbnails'].append(
            {'frame_id': node['frame_id'], 'path': name})
    run, guards = _workflow_guards(source)
    lineage = _verify_lineage(run, data.get('config.json'))
    original_payload_sha256 = {name: _payload_sha256(value)
                               for name, value in (('nodes', nodes), ('measured_edges', original_edges),
                                                   ('attempts', attempts))}
    training_edges, split_manifest = prepare_similarity_validation(nodes, original_edges, settings['refined'])
    _validate_split(original_edges, training_edges, split_manifest)
    for name, value in (('nodes', nodes), ('measured_edges', original_edges), ('attempts', attempts)):
        if _payload_sha256(value) != original_payload_sha256[name]:
            raise ValueError(f'Validation preparation modified original {name}.')
    training_payload_sha256 = _payload_sha256(training_edges)
    split_payload_sha256 = _payload_sha256(split_manifest)
    package = Path(__file__).resolve().parent
    source_hashes = _code_hashes(package)
    environment = {'python': platform.python_version(), 'python_executable': sys.executable,
                   'platform': platform.platform(), 'numpy': np.__version__, 'scipy': scipy.__version__,
                   'package_version': __version__, 'thread_environment': {
                       name: os.environ.get(name) for name in
                       ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}}
    output.mkdir(parents=True)
    progress.update(created_output=True, output=output, stage='freeze_evidence')
    evidence = output / 'evidence'
    evidence.mkdir()
    output_hashes = {}

    def copy_input(name, target):
        if name not in paths:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(paths[name], target)
        if sha256(target) != fingerprints[name]:
            raise ValueError(f'Saved input changed while copying: {name}')
        output_hashes[target.relative_to(output).as_posix()] = fingerprints[name]

    for name in required + optional:
        copy_input(name, output / 'baseline_solution.json' if name == 'solution.json' else evidence / name)
    for name in paths:
        if name not in required + optional:
            copy_input(name, evidence / name)
    write_json(output / 'training_edges.json', training_edges)
    write_json(output / 'split_manifest.json', split_manifest)
    for name in ('training_edges.json', 'split_manifest.json'):
        output_hashes[name] = sha256(output / name)
    policy = {'name': 'saved_observation_similarity_checkpoint_v1', 'model': 'similarity',
              'source_directory': str(source), 'source_input_sha256': dict(fingerprints),
              'baseline_solution_sha256': fingerprints['solution.json'], 'solver_settings': settings,
              'training_edges_sha256': output_hashes['training_edges.json'],
              'split_manifest_sha256': output_hashes['split_manifest.json'],
              'training_edges_payload_sha256': training_payload_sha256,
              'split_manifest_payload_sha256': split_payload_sha256,
              'split_manifest': split_manifest, 'algorithm_sources_sha256': source_hashes,
              'execution_environment': environment, 'no_automatic_parameter_retry': True,
              'solve_count': 1, 'initialization': 'Training observations only; no baseline transforms or held-out observations passed to the solver.',
              'matching_rerun': False, 'video_decoding': False, 'fresh_source_video_validation': False,
              'changes_approval': False, 'source_alignment_policy_present': 'alignment_policy.json' in data,
              'baseline_settings_provenance': 'Inherited saved numeric settings; their earlier selection is not claimed to be untuned.'}
    policy['fingerprint_sha256'] = _payload_sha256(policy)
    write_json(output / 'checkpoint_policy.json', policy)
    output_hashes['checkpoint_policy.json'] = sha256(output / 'checkpoint_policy.json')

    def verify_preservation():
        for name, digest in fingerprints.items():
            if sha256(_file(source, name, required=True)) != digest:
                raise ValueError(f'Source evidence changed during similarity checkpoint: {name}')
        if run is not None:
            for name, digest in guards.items():
                path = _file(run, name)
                if (sha256(path) if path else None) != digest:
                    raise ValueError(f'Workflow or approval changed during similarity checkpoint: {name}')
        _verify_lineage(run, data.get('config.json'))
        if source_hashes != _code_hashes(package):
            raise ValueError('Algorithm source changed during similarity checkpoint.')
        for name, digest in output_hashes.items():
            if sha256(_file(output, name, required=True)) != digest:
                raise ValueError(f'Checkpoint evidence changed unexpectedly: {name}')
        for name, value in (('nodes', nodes), ('measured_edges', original_edges), ('attempts', attempts)):
            if _payload_sha256(value) != original_payload_sha256[name]:
                raise ValueError(f'Original in-memory evidence changed: {name}')
        if _payload_sha256(training_edges) != training_payload_sha256:
            raise ValueError('Frozen training observations changed during similarity checkpoint.')
        if _payload_sha256(split_manifest) != split_payload_sha256:
            raise ValueError('Frozen validation split changed during similarity checkpoint.')
        if _payload_sha256(settings) != settings_payload_sha256:
            raise ValueError('Similarity solver changed the frozen settings.')

    verify_preservation()
    progress['stage'] = 'similarity_solve'
    solution = solve_global_similarity(nodes, training_edges, settings['refined'])
    verify_preservation()
    if solution.get('settings') != settings['refined']:
        raise ValueError('Similarity solver did not preserve the frozen settings.')
    if solution.get('model') != 'similarity':
        raise ValueError('Checkpoint solver must return the similarity model.')
    solved_ids = [node['frame_id'] for node in solution.get('nodes', [])]
    if len(solved_ids) != len(set(solved_ids)) or set(solved_ids) != {node['frame_id'] for node in nodes}:
        raise ValueError('Similarity checkpoint must retain every original node exactly once.')
    progress['stage'] = 'evaluate_withheld_observations'
    validation = evaluate_similarity_validation(nodes, original_edges, solution, split_manifest)
    verify_preservation()
    write_json(output / 'solution.json', solution)
    write_json(output / 'validation.json', validation)
    for name in ('solution.json', 'validation.json'):
        output_hashes[name] = sha256(output / name)
    solution_payload_sha256 = _payload_sha256(solution)
    validation_payload_sha256 = _payload_sha256(validation)
    progress['stage'] = 'render_review'
    report_path = write_similarity_review(nodes, original_edges, solution, validation, output)
    verify_preservation()
    if (_payload_sha256(solution) != solution_payload_sha256
            or _payload_sha256(validation) != validation_payload_sha256):
        raise ValueError('Review rendering changed the solved or validation evidence.')
    counts = {'nodes': len(nodes), 'measured_edges': len(original_edges),
              'original_correspondences': sum(len(edge['points_a']) for edge in original_edges),
              'training_edges': len(training_edges),
              'training_correspondences': sum(len(edge['points_a']) for edge in training_edges),
              'components': len(solution['components']), 'solver_accepted_edges': len(solution.get('edges', []))}
    summary = {'stage': 'similarity_checkpoint', 'status': 'awaiting_approval',
               'created_at': datetime.now(timezone.utc).isoformat(), 'model': 'similarity',
               'counts': counts, 'solver_settings': settings, 'execution_environment': environment,
               'policy_fingerprint_sha256': policy['fingerprint_sha256'],
               'baseline_solution_sha256': fingerprints['solution.json'],
               'no_automatic_parameter_retry': True, 'solve_count': 1, 'assets': assets,
               'components': [{'component_id': c['component_id'], 'node_count': len(c['node_ids']),
                               'anchor_frame_id': c['anchor_frame_id'], 'status': c['status'],
                               'initialization': c.get('initialization'), 'optimization': c.get('optimization')}
                              for c in solution['components']],
               'provenance': {'source_directory': str(source), 'input_sha256': fingerprints,
                              'output_sha256': dict(output_hashes), 'workflow_guard_sha256': guards,
                              'workflow_guard_available': bool(guards), 'approved_lineage': lineage,
                              'input_evidence_unchanged': True, 'workflow_unchanged': True if guards else None,
                              'source_video_required': False, 'fresh_source_video_validation': False},
               'limitations': ['Held-out observations come from previously selected measured matches; they are not independent geographic ground truth.',
                               'Existing object masks and matching decisions are preserved; no new detections or correspondences were generated.',
                               'The saved numeric settings are inherited without claiming their prior selection was untuned.',
                               'A single similarity checkpoint does not establish map accuracy or approve a final map.',
                               'No source-video decoding or fresh source-video identity check was performed.']}
    progress['stage'] = 'complete'
    write_json(output / 'summary.json', summary)
    print(json.dumps({'status': summary['status'], 'report': str(report_path),
                      'summary': str(output / 'summary.json'), 'source_evidence_unchanged': True,
                      'approval_unchanged': True}), flush=True)
    return summary
