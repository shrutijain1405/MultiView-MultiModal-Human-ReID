from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import os
import platform
import shutil
import sys

import numpy as np
import scipy

from . import __version__
from .io import sha256, write_json
from .refine_alignment import _file, _read_json, _settings, _verify_lineage, _workflow_guards
from .similarity_checkpoint import _payload_sha256


CASES = ('temporal_only', 'full_graph', 'family_holdout')
SOURCES = ('loop_audit.py', 'loop_audit_checkpoint.py', 'loop_audit_review.py',
           'similarity_geometry.py', 'similarity_validation.py', 'global_geometry.py',
           'refine_alignment.py', 'similarity_checkpoint.py', 'similarity_review.py',
           'alignment_report.py', 'io.py', '__init__.py')


def run_loop_audit_checkpoint(args):
    progress = {'created': False, 'phase': 'validate_inputs'}
    try:
        return _run(args, progress)
    except Exception as error:
        if progress['created']:
            write_json(progress['output'] / 'summary.json', {
                'stage': 'loop_audit', 'status': 'failed', 'failed_phase': progress['phase'],
                'error_type': type(error).__name__, 'error': str(error), 'changes_approval': False})
        raise


def _run(args, progress):
    from .loop_audit import prepare_loop_audit, evaluate_loop_audit
    from .loop_audit_review import write_loop_audit_review
    from .similarity_geometry import solve_global_similarity

    source, output = args.alignment.expanduser().resolve(), args.output.expanduser().resolve()
    if not source.is_dir():
        raise ValueError('Alignment input must be an existing directory.')
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Loop audit output must be separate from the input tree.')
    if output.exists():
        raise ValueError('Loop audit output already exists; choose a new directory.')
    required = ('nodes.json', 'measured_edges.json', 'attempts.json', 'solution.json')
    optional = ('summary.json', 'config.json', 'candidate_plan.json', 'alignment_policy.json')
    paths, hashes, data = {}, {}, {}
    for name in required + optional:
        path = _file(source, name, required=name in required)
        if path:
            paths[name], hashes[name], data[name] = path, sha256(path), _read_json(path)
    nodes, edges, attempts = data['nodes.json'], data['measured_edges.json'], data['attempts.json']
    settings = _settings(data['solution.json'])
    run, guards = _workflow_guards(source)
    lineage = _verify_lineage(run, data.get('config.json'))
    missing = []
    for node in nodes:
        name = node.get('thumbnail_path')
        path = _file(source, name) if name else None
        if path:
            paths[name], hashes[name] = path, sha256(path)
        else:
            missing.append(node['frame_id'])
    payloads = {name: _payload_sha256(value) for name, value in data.items()}
    graphs, manifest = prepare_loop_audit(nodes, edges, attempts, settings['refined'])
    if set(graphs) != set(CASES):
        raise ValueError('Loop audit must prepare exactly the three declared cases.')
    if any(_payload_sha256(value) != payloads[name] for name, value in data.items()):
        raise ValueError('Loop audit preparation changed the saved evidence.')
    graph_payloads = {name: _payload_sha256(value) for name, value in graphs.items()}
    manifest_payload = _payload_sha256(manifest)
    settings_payload = _payload_sha256(settings)
    package = Path(__file__).resolve().parent
    code_hashes = {name: sha256(package / name) for name in SOURCES}
    environment = {'python': platform.python_version(), 'python_executable': sys.executable,
                   'numpy': np.__version__, 'scipy': scipy.__version__, 'package_version': __version__,
                   'platform': platform.platform(), 'threads': {name: os.environ.get(name) for name in
                   ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}}
    output.mkdir(parents=True)
    progress.update(created=True, output=output, phase='freeze_evidence')
    output_hashes = {}
    for name, path in paths.items():
        target = output / 'evidence' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if sha256(target) != hashes[name]:
            raise ValueError(f'Input changed while copying: {name}')
        output_hashes[target.relative_to(output).as_posix()] = hashes[name]
    write_json(output / 'audit_manifest.json', manifest)
    output_hashes['audit_manifest.json'] = sha256(output / 'audit_manifest.json')
    for case in CASES:
        path = output / 'cases' / case / 'training_edges.json'
        path.parent.mkdir(parents=True)
        write_json(path, graphs[case])
        output_hashes[path.relative_to(output).as_posix()] = sha256(path)
    policy = {'name': 'loop_family_ablation_v1', 'model': 'similarity', 'cases': list(CASES),
              'solve_count': 3, 'source_directory': str(source), 'source_sha256': hashes,
              'graph_payload_sha256': graph_payloads, 'manifest_payload_sha256': manifest_payload,
              'solver_settings': settings, 'algorithm_sources_sha256': code_hashes,
              'execution_environment': environment, 'matching_rerun': False, 'video_decoding': False,
              'changes_approval': False, 'no_automatic_parameter_retry': True,
              'evaluation': 'Compare identical assessable observations; disconnected endpoints remain unavailable.',
              'baseline_settings_provenance': 'Inherited numeric settings; no claim about their earlier selection.'}
    policy['fingerprint_sha256'] = _payload_sha256(policy)
    write_json(output / 'checkpoint_policy.json', policy)
    output_hashes['checkpoint_policy.json'] = sha256(output / 'checkpoint_policy.json')

    def verify():
        for name, digest in hashes.items():
            if sha256(paths[name]) != digest:
                raise ValueError(f'Input evidence changed: {name}')
        for name, digest in output_hashes.items():
            if sha256(_file(output, name, required=True)) != digest:
                raise ValueError(f'Checkpoint evidence changed: {name}')
        for name, digest in code_hashes.items():
            if sha256(package / name) != digest:
                raise ValueError(f'Algorithm source changed: {name}')
        if run:
            for name, digest in guards.items():
                path = _file(run, name)
                if (sha256(path) if path else None) != digest:
                    raise ValueError(f'Workflow or approval changed: {name}')
        _verify_lineage(run, data.get('config.json'))
        if any(_payload_sha256(value) != payloads[name] for name, value in data.items()):
            raise ValueError('Saved evidence mutated in memory.')
        if any(_payload_sha256(value) != graph_payloads[name] for name, value in graphs.items()):
            raise ValueError('Frozen training graph mutated in memory.')
        if _payload_sha256(manifest) != manifest_payload or _payload_sha256(settings) != settings_payload:
            raise ValueError('Frozen settings or manifest changed.')

    verify()
    solutions = {}
    expected_ids = {node['frame_id'] for node in nodes}
    for case in CASES:
        progress['phase'] = f'solve_{case}'
        print(json.dumps({'phase': progress['phase'], 'training_edges': len(graphs[case])}), flush=True)
        solution = solve_global_similarity(nodes, graphs[case], settings['refined'])
        verify()
        solved = [node['frame_id'] for node in solution.get('nodes', [])]
        if len(solved) != len(set(solved)) or set(solved) != expected_ids:
            raise ValueError(f'Case {case} lost or duplicated frame identities.')
        if solution.get('settings') != settings['refined'] or solution.get('model') != 'similarity':
            raise ValueError(f'Case {case} changed the declared model or settings.')
        solutions[case] = solution
        name = f'cases/{case}/solution.json'
        write_json(output / name, solution)
        output_hashes[name] = sha256(output / name)
    solution_payloads = {case: _payload_sha256(value) for case, value in solutions.items()}
    progress['phase'] = 'evaluate_loop_audit'
    audit = evaluate_loop_audit(nodes, edges, solutions, manifest)
    write_json(output / 'audit.json', audit)
    output_hashes['audit.json'] = sha256(output / 'audit.json')
    audit_payload = _payload_sha256(audit)
    verify()
    progress['phase'] = 'render_review'
    report = write_loop_audit_review(nodes, edges, solutions, audit, manifest, output)
    verify()
    if (any(_payload_sha256(value) != solution_payloads[case] for case, value in solutions.items())
            or _payload_sha256(audit) != audit_payload):
        raise ValueError('Audit evaluation or rendering modified solved evidence.')
    summary = {'stage': 'loop_audit', 'status': 'awaiting_approval',
               'created_at': datetime.now(timezone.utc).isoformat(), 'solve_count': 3,
               'report': str(report), 'cases': {case: {'training_edges': len(graphs[case]),
               'components': len(solutions[case]['components']),
               'component_statuses': [c['status'] for c in solutions[case]['components']]}
               for case in CASES}, 'missing_thumbnails': missing,
               'policy_fingerprint_sha256': policy['fingerprint_sha256'],
               'provenance': {'source_sha256': hashes, 'output_sha256': output_hashes,
                              'workflow_guard_sha256': guards, 'approved_lineage': lineage,
                              'input_evidence_unchanged': True, 'workflow_unchanged': True if guards else None},
               'limitations': ['The same 2D similarity model is used in every case; this does not test 3D geometry.',
                               'Saved matches and loop families were selected upstream; withholding is an internal consistency check.',
                               'Different components have independent coordinates and are never positioned relative to each other.',
                               'Masks and prior outputs are unchanged; this checkpoint grants no map approval.']}
    write_json(output / 'summary.json', summary)
    print(json.dumps({'status': summary['status'], 'report': str(report)}), flush=True)
    return summary
