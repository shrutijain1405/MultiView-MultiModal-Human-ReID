from __future__ import annotations

from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import scipy

from . import __version__, global_geometry
from .io import sha256, write_json


def _reject_constant(value):
    raise ValueError(f'Nonfinite JSON constant: {value}')


def _read_json(path):
    return json.loads(path.read_text(), parse_constant=_reject_constant)


def _file(root, relative, required=False):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Unsafe evidence path: {relative}')
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f'Evidence symlinks are not permitted: {relative}')
    if not current.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Evidence path escapes source directory: {relative}')
    if current.exists() and not current.is_file():
        raise ValueError(f'Evidence must be a regular file: {relative}')
    if required and not current.is_file():
        raise ValueError(f'Required saved evidence is missing: {relative}')
    return current if current.is_file() else None


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _settings(baseline):
    raw = baseline.get('settings')
    if not isinstance(raw, dict):
        raise ValueError('Baseline solution must record its solver settings.')
    supported = set(global_geometry.DEFAULT_CONFIG)
    if 'jacobian' not in supported:
        raise ValueError('Installed solver does not support the analytic Jacobian refinement policy.')
    unknown = set(raw) - supported
    missing = supported - set(raw) - {'jacobian'}
    if unknown or missing:
        raise ValueError(f'Baseline solver settings cannot be preserved exactly; unknown={sorted(unknown)}, missing={sorted(missing)}')
    inferred = {} if 'jacobian' in raw else {'jacobian': '2-point'}
    resolved = global_geometry._settings({**raw, **inferred})
    refined = global_geometry._settings({**resolved, 'jacobian': 'analytic'})
    changes = {key: {'before': resolved[key], 'after': refined[key]}
               for key in resolved if resolved[key] != refined[key]}
    if set(changes) - {'jacobian'}:
        raise ValueError('Refinement may change only the Jacobian implementation setting.')
    return {'baseline_recorded': raw, 'baseline': resolved, 'refined': refined,
            'inferred_legacy_settings': inferred, 'changes': changes}


def _workflow_guards(source):
    run = source.parent.parent
    if source.parent.name != 'alignment':
        return None, {}
    guards = {}
    for name in ('workflow.json', 'selected_alignment.json', 'selected_tracking.json', 'selected_preprocessing.json'):
        path = _file(run, name)
        guards[name] = sha256(path) if path else None
    return run, guards


def _verify_lineage(run, source_config):
    manifest = source_config.get('approved_inputs_sha256') if isinstance(source_config, dict) else None
    if run is None or not isinstance(manifest, dict) or not manifest:
        return {'available': False, 'verified': False,
                'reason': 'A complete normal-run approval manifest is unavailable in this standalone saved-evidence input.'}
    for relative, digest in manifest.items():
        path = _file(run, relative, required=True)
        if sha256(path) != digest:
            raise ValueError(f'Approved input changed: {relative}')
    workflow = _read_json(_file(run, 'workflow.json', required=True))
    selected = _read_json(_file(run, 'selected_tracking.json', required=True))
    pre = _read_json(_file(run, 'selected_preprocessing.json', required=True))
    track_record = workflow.get('tracking_reviews', {}).get(selected.get('review'), {})
    pre_record = workflow.get('reviews', {}).get(pre.get('review'), {})
    if (workflow.get('index', {}).get('status') != 'approved'
            or track_record.get('status') != 'approved'
            or track_record.get('directory') != selected.get('directory')
            or pre_record.get('status') != 'approved'):
        raise ValueError('Recorded index, preprocessing, and tracking approvals must remain valid.')
    return {'available': True, 'verified': True, 'approved_inputs_sha256': dict(manifest)}


def _component_metrics(solution):
    return {c['component_id']: {'status': c.get('status'),
             'initialization': c.get('initialization', {}),
             'optimization': c.get('optimization', {}),
             'node_ids': c['node_ids'], 'anchor_frame_id': c['anchor_frame_id']}
            for c in solution['components']}


def _component_comparisons(baseline, refined):
    old, new = _component_metrics(baseline), _component_metrics(refined)
    remaining = set(new)
    rows = []
    for cid, component in old.items():
        matches = [key for key in remaining
                   if set(new[key]['node_ids']) == set(component['node_ids'])
                   and new[key]['anchor_frame_id'] == component['anchor_frame_id']]
        matched = matches[0] if matches else None
        after = new[matched] if matched is not None else None
        if matched is not None:
            remaining.remove(matched)
        before_cost = component['optimization'].get('initial_cost')
        after_cost = after['optimization'].get('initial_cost') if after else None
        difference = (after_cost - before_cost if isinstance(before_cost, (int, float))
                      and isinstance(after_cost, (int, float)) else None)
        rows.append({'baseline_component_id': cid, 'refined_component_id': matched,
                     'same_members_and_anchor': after is not None,
                     'node_count': len(component['node_ids']), 'baseline': component,
                     'refined': after, 'initial_cost_difference': difference})
    for cid in sorted(remaining):
        rows.append({'baseline_component_id': None, 'refined_component_id': cid,
                     'same_members_and_anchor': False, 'node_count': len(new[cid]['node_ids']),
                     'baseline': None, 'refined': new[cid], 'initial_cost_difference': None})
    return rows


def run_alignment_refinement(args):
    from .alignment_diagnostics import build_alignment_diagnostics
    from .diagnose_alignment import build_connectivity_diagnostics, run_alignment_diagnostics
    from .alignment_refinement_report import write_alignment_refinement_report

    source, output = args.alignment.expanduser().resolve(), args.output.expanduser().resolve()
    if not source.is_dir():
        raise ValueError('The alignment input must be an existing directory.')
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Refinement output must be separate from the alignment input tree.')
    if output.exists():
        raise ValueError('Refinement output already exists; choose a new directory.')
    required = ('nodes.json', 'measured_edges.json', 'attempts.json', 'solution.json')
    optional = ('summary.json', 'config.json', 'candidate_plan.json', 'alignment_policy.json')
    paths, fingerprints, data = {}, {}, {}
    for name in required + optional:
        path = _file(source, name, required=name in required)
        if path:
            paths[name], fingerprints[name], data[name] = path, sha256(path), _read_json(path)
    settings = _settings(data['solution.json'])
    nodes, edges, attempts = data['nodes.json'], data['measured_edges.json'], data['attempts.json']
    build_alignment_diagnostics(nodes, edges, data['solution.json'], attempts, data.get('candidate_plan.json'))
    _, bridge_examples = build_connectivity_diagnostics(nodes, data['solution.json'], attempts)
    assets = {'copied_thumbnails': [], 'missing_thumbnails': [],
              'copied_pair_cache': [], 'missing_pair_cache': [],
              'missing_optional_evidence': [name for name in optional if name not in data]}
    for node in nodes:
        name = node.get('thumbnail_path')
        if not name:
            assets['missing_thumbnails'].append({'frame_id': node['frame_id'], 'path': None})
            continue
        path = _file(source, name)
        if path and path.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp'):
            raise ValueError('Saved thumbnails must be PNG, JPEG, or WebP images.')
        if path:
            paths[name], fingerprints[name] = path, sha256(path)
            assets['copied_thumbnails'].append({'frame_id': node['frame_id'], 'path': name})
        else:
            assets['missing_thumbnails'].append({'frame_id': node['frame_id'], 'path': name})
    for example in bridge_examples:
        aa, bb = sorted((example['a'], example['b']))
        name = f'pair_cache/sift_{aa}_{bb}.json'
        path = _file(source, name)
        if path:
            paths[name], fingerprints[name] = path, sha256(path)
        assets['copied_pair_cache' if path else 'missing_pair_cache'].append(name)
    run, guards = _workflow_guards(source)
    lineage = _verify_lineage(run, data.get('config.json'))
    package = Path(__file__).resolve().parent
    source_hashes = {path.relative_to(package).as_posix(): sha256(path)
                     for path in sorted(package.rglob('*.py')) if '__pycache__' not in path.parts}
    environment = {'python': platform.python_version(), 'python_executable': sys.executable,
                   'platform': platform.platform(), 'numpy': np.__version__, 'scipy': scipy.__version__,
                   'package_version': __version__,
                   'thread_environment': {name: os.environ.get(name) for name in
                                          ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}}
    policy = {'name': 'saved_observation_analytic_jacobian_refinement_v1',
              'source_directory': str(source), 'source_input_sha256': dict(fingerprints),
              'baseline_solution_sha256': fingerprints['solution.json'],
              'solver_settings': settings, 'algorithm_sources_sha256': source_hashes,
              'execution_environment': environment, 'no_automatic_parameter_retry': True,
              'initialization': 'Normal solver initialization from the unchanged measured graph; no saved-candidate warm start.',
              'matching_rerun': False, 'video_decoding': False, 'fresh_source_video_validation': False,
              'source_alignment_policy_present': 'alignment_policy.json' in data,
              'changes_approval': False}
    policy['fingerprint_sha256'] = hashlib.sha256(_canonical(policy)).hexdigest()
    output.mkdir(parents=True)
    write_json(output / 'refinement_policy.json', policy)
    evidence = output / 'evidence'
    evidence.mkdir()

    def copy_input(name, destination):
        path = paths.get(name)
        if path is None:
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        if sha256(destination) != fingerprints[name]:
            raise ValueError(f'Saved input changed while copying: {name}')

    for name in ('nodes.json', 'measured_edges.json', 'attempts.json', 'candidate_plan.json'):
        copy_input(name, evidence / name)
    copy_input('solution.json', output / 'baseline_solution.json')
    for name in ('summary.json', 'config.json', 'alignment_policy.json'):
        copy_input(name, evidence / ('source_' + name))
    for node in nodes:
        name = node.get('thumbnail_path')
        if name:
            copy_input(name, evidence / name)
    for name in paths:
        if name.startswith('pair_cache/'):
            copy_input(name, evidence / name)
    solution = global_geometry.solve_global_alignment(nodes, edges, settings['refined'])
    if solution.get('settings') != settings['refined']:
        raise ValueError('Solver did not preserve the frozen refinement settings.')
    if {n['frame_id'] for n in solution.get('nodes', [])} != {n['frame_id'] for n in nodes}:
        raise ValueError('Solver-only refinement must retain every measured input node.')
    build_alignment_diagnostics(nodes, edges, solution, attempts, data.get('candidate_plan.json'))
    write_json(evidence / 'solution.json', solution)
    baseline_graph = {(e['edge_id'], e['a'], e['b']) for e in data['solution.json'].get('edges', [])}
    refined_graph = {(e['edge_id'], e['a'], e['b']) for e in solution.get('edges', [])}
    comparisons = _component_comparisons(data['solution.json'], solution)
    counts = {'nodes': len(nodes), 'measured_edges': len(edges),
              'correspondences': sum(len(e['points_a']) for e in edges),
              'components': len(solution['components']), 'accepted_graph_edges': len(refined_graph)}
    summary = {'stage': 'alignment_refinement', 'status': 'awaiting_approval',
               'created_at': datetime.now(timezone.utc).isoformat(), 'counts': counts,
               'solver_settings': settings, 'execution_environment': environment,
               'policy_fingerprint_sha256': policy['fingerprint_sha256'],
               'baseline_solution_sha256': fingerprints['solution.json'],
               'no_automatic_parameter_retry': True, 'diagnostic_report': 'diagnostics/review.html',
               'components': comparisons, 'assets': assets,
               'graph_preservation': {'measured_nodes_edges_attempts_copied_exactly': True,
                                      'solver_validation_edges_unchanged': baseline_graph == refined_graph,
                                      'components_and_anchors_unchanged': all(c['same_members_and_anchor'] for c in comparisons),
                                      'added_validated_edges': [dict(zip(('edge_id', 'a', 'b'), edge))
                                                                for edge in sorted(refined_graph - baseline_graph)],
                                      'removed_validated_edges': [dict(zip(('edge_id', 'a', 'b'), edge))
                                                                  for edge in sorted(baseline_graph - refined_graph)]},
               'provenance': {'source_directory': str(source), 'input_sha256': fingerprints,
                              'workflow_guard_sha256': guards, 'workflow_guard_available': bool(guards),
                              'approved_lineage': lineage, 'fresh_source_video_validation': False,
                              'input_evidence_unchanged': False, 'workflow_unchanged': None,
                              'output_sha256': {'baseline_solution.json': sha256(output / 'baseline_solution.json'),
                                                'refinement_policy.json': sha256(output / 'refinement_policy.json'),
                                                **{f'evidence/{name}': sha256(evidence / name) for name in
                                                   ('nodes.json', 'measured_edges.json', 'attempts.json', 'solution.json')}},
                              'source_video_required': False},
               'limitations': ['Saved fitted correspondences do not establish independent map accuracy.',
                              'No new frames, matches, edges, video decoding, or approval were added.',
                              'A legacy source without an alignment policy is recorded as such; this new policy is not retroactive.',
                              'A solver candidate remains unaccepted unless the unchanged solver acceptance checks pass.',
                              'Solver validation fixes can change accepted edges or components while preserving measured input records.',
                              'Recorded baseline and new execution times are not a controlled same-machine speed comparison.',
                              'The saved source-video identity is not freshly checked against the unavailable video.']}
    write_json(evidence / 'config.json', {'solver_settings': settings['refined'],
                                        'refinement_policy_sha256': policy['fingerprint_sha256']})
    write_json(evidence / 'summary.json', {'stage': summary['stage'], 'status': summary['status'], 'counts': counts})
    with redirect_stdout(io.StringIO()):
        run_alignment_diagnostics(SimpleNamespace(alignment=evidence, output=output / 'diagnostics'))
    def verify_preservation():
        for name, digest in fingerprints.items():
            if sha256(_file(source, name, required=True)) != digest:
                raise ValueError(f'Source evidence changed during refinement: {name}')
        if run is not None:
            for name, digest in guards.items():
                path = _file(run, name)
                if (sha256(path) if path else None) != digest:
                    raise ValueError(f'Workflow or approval changed during refinement: {name}')
        _verify_lineage(run, data.get('config.json'))
        if source_hashes != {path.relative_to(package).as_posix(): sha256(path)
                             for path in sorted(package.rglob('*.py')) if '__pycache__' not in path.parts}:
            raise ValueError('Algorithm source changed during refinement.')
        for name, digest in summary['provenance']['output_sha256'].items():
            if sha256(output / name) != digest:
                raise ValueError(f'Refinement evidence changed unexpectedly: {name}')

    verify_preservation()
    summary['provenance'].update(input_evidence_unchanged=True, workflow_unchanged=True if guards else None)
    report_path = write_alignment_refinement_report(data['solution.json'], solution, nodes, summary, output)
    verify_preservation()
    write_json(output / 'refinement_summary.json', summary)
    print(json.dumps({'status': summary['status'], 'report': str(report_path),
                      'summary': str(output / 'refinement_summary.json'),
                      'source_evidence_unchanged': True, 'approval_unchanged': True}), flush=True)
    return summary
