from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np

from . import __version__
from .io import sha256, write_json


POLICY = {
    'name': 'alignment_evidence_diagnostics_v1',
    'scope': 'Saved alignment evidence only; no decoding, matching, optimization, or approval.',
    'bridge_example_selection': 'One attempted pair per attempted component pair: smallest absolute gap using decimal representations of stored timestamps, then frame IDs, kind, and original attempt order.',
    'boundary_selection': 'Every change of component between successive selected keyframes in timestamp order.',
    'timeline': 'Consecutive runs of selected keyframes in each component; intervals do not register intermediate source frames.',
    'cross_component_counts': 'Recorded main attempts only; support checks are not counted as additional main attempts.',
    'attempt_acceptance': 'Recorded pair-check acceptance is distinct from final solver-edge acceptance; an accepted attempt may still connect nodes in different final components.',
    'point_overlay_selection': 'All available inlier point coordinates for each automatically selected pair.',
    'threshold_source': 'Recorded gate settings from each attempted pair; no new acceptance thresholds.',
    'missing_evidence': 'Explicitly unavailable; never fabricated or treated as a passing result.',
    'modifies_inputs': False,
    'advances_workflow': False,
    'causal_attribution': 'Fitted residuals cannot identify wrong revisits, parallax, or independent map accuracy by themselves.',
}


def _reject_constant(value):
    raise ValueError(f'Nonfinite JSON constant: {value}')


def _read_json(path):
    return json.loads(Path(path).read_text(), parse_constant=_reject_constant)


def _contained_file(root, relative):
    path = Path(relative)
    if path.is_absolute():
        raise ValueError('Evidence assets must use paths relative to the alignment directory.')
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError('Evidence path escapes the alignment directory.')
    return resolved


def _time(node):
    value = node.get('relative_seconds', node.get('timestamp_seconds'))
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Each node must have a finite timestamp.')
    return float(value)


def _attempt_rank(attempt, by_id, index):
    return (abs(Decimal(str(_time(by_id[attempt['a']]))) - Decimal(str(_time(by_id[attempt['b']])))),
            min(attempt['a'], attempt['b']), max(attempt['a'], attempt['b']),
            str(attempt.get('kind', 'unknown')), index)


def _attempt_summary(attempt):
    fields = ('a', 'b', 'kind', 'accepted', 'reason', 'failure_reasons', 'method',
              'features_a', 'features_b', 'mutual_matches', 'inliers', 'inlier_ratio',
              'inlier_hull_fraction_a', 'inlier_hull_fraction_b',
              'minimum_inlier_hull_fraction', 'occupied_grid_cells_a',
              'occupied_grid_cells_b', 'median_symmetric_error_px',
              'median_symmetric_error_fraction', 'plausible_corner_mapping',
              'warped_area_ratio', 'settings', 'cycle_checks')
    return {key: attempt[key] for key in fields if key in attempt}


def build_connectivity_diagnostics(nodes, solution, attempts):
    by_id = {node['frame_id']: node for node in nodes}
    membership = {node['frame_id']: node['component_id'] for node in solution['nodes']}
    if len(by_id) != len(nodes) or len(membership) != len(solution['nodes']) or set(by_id) != set(membership):
        raise ValueError('Node IDs and solved-node IDs must agree and be unique.')
    ordered = sorted(nodes, key=lambda node: (_time(node), node['frame_id']))
    if any(_time(a) >= _time(b) for a, b in zip(ordered, ordered[1:])):
        raise ValueError('Keyframe timestamps must be distinct.')
    runs = []
    for node in ordered:
        cid, fid, seconds = membership[node['frame_id']], node['frame_id'], _time(node)
        if not runs or runs[-1]['component_id'] != cid:
            runs.append({'component_id': cid, 'start_frame_id': fid, 'end_frame_id': fid,
                         'start_seconds': seconds, 'end_seconds': seconds, 'keyframe_count': 1})
        else:
            runs[-1].update(end_frame_id=fid, end_seconds=seconds,
                            keyframe_count=runs[-1]['keyframe_count'] + 1)
    groups, by_pair = defaultdict(list), defaultdict(list)
    cross_attempts = []
    for index, attempt in enumerate(attempts):
        a, b = attempt.get('a'), attempt.get('b')
        if a not in by_id or b not in by_id or a == b:
            raise ValueError('An attempted pair references invalid frame IDs.')
        if not isinstance(attempt.get('accepted'), bool):
            raise ValueError('Every attempted pair needs a boolean accepted flag.')
        by_pair[tuple(sorted((a, b)))].append((index, attempt))
        ca, cb = membership[a], membership[b]
        if ca != cb:
            groups[tuple(sorted((ca, cb)))].append((index, attempt))
            cross_attempts.append({'attempt_index': index, 'component_a': ca, 'component_b': cb,
                                   'time_a': _time(by_id[a]), 'time_b': _time(by_id[b]),
                                   **_attempt_summary(attempt)})
    cross, selected = [], []
    for (ca, cb), group in sorted(groups.items()):
        chosen_index, chosen = min(group, key=lambda row: _attempt_rank(row[1], by_id, row[0]))
        record = {'component_a': ca, 'component_b': cb, 'attempt_count': len(group),
                  'accepted_count': sum(row['accepted'] for _, row in group),
                  'kind_counts': dict(sorted(Counter(row.get('kind', 'unknown') for _, row in group).items())),
                  'reason_counts': dict(sorted(Counter(row.get('reason', 'unspecified') for _, row in group).items())),
                  'failure_reason_counts': dict(sorted(Counter(reason for _, row in group for reason in row.get('failure_reasons', [])).items())),
                  'selected_example': {'a': chosen['a'], 'b': chosen['b']}}
        cross.append(record)
        selected.append({'attempt_index': chosen_index, 'component_a': membership[chosen['a']],
                         'component_b': membership[chosen['b']], **_attempt_summary(chosen)})
    boundaries = []
    for left, right in zip(ordered, ordered[1:]):
        a, b = left['frame_id'], right['frame_id']
        if membership[a] == membership[b]:
            continue
        direct = by_pair.get(tuple(sorted((a, b))), [])
        attempt = min(direct, key=lambda row: _attempt_rank(row[1], by_id, row[0]))[1] if direct else None
        boundaries.append({'a': a, 'b': b, 'component_a': membership[a], 'component_b': membership[b],
                           'time_a': _time(left), 'time_b': _time(right),
                           'gap_seconds': _time(right) - _time(left),
                           'attempt': _attempt_summary(attempt) if attempt is not None else None})
    count = len(set(membership.values()))
    return {'timeline_runs': runs, 'boundaries': boundaries, 'cross_component_pairs': cross,
            'cross_component_attempts': cross_attempts,
            'possible_component_pairs': count * (count - 1) // 2,
            'attempted_component_pairs': len(cross),
            'unattempted_component_pairs': count * (count - 1) // 2 - len(cross)}, selected


def _bridge_points(source, example, by_id, fingerprints):
    result = dict(example)
    a, b = result['a'], result['b']
    result.update(width_a=by_id[a]['width'], height_a=by_id[a]['height'],
                  width_b=by_id[b]['width'], height_b=by_id[b]['height'],
                  time_a=_time(by_id[a]), time_b=_time(by_id[b]),
                  points_a=[], points_b=[], point_evidence_available=False)
    aa, bb = sorted((a, b))
    relative = f'pair_cache/sift_{aa}_{bb}.json'
    path = _contained_file(source, relative)
    if not path.is_file():
        result['point_evidence_reason'] = 'Cached direct-pair observations are unavailable.'
        return result
    fingerprints[relative] = sha256(path)
    cached = _read_json(path)
    pa, pb = cached.get('inlier_points_a'), cached.get('inlier_points_b')
    if pa is None or pb is None:
        result['point_evidence_reason'] = 'The cached attempt contains no inlier point arrays.'
        return result
    pa, pb = np.asarray(pa, dtype=float), np.asarray(pb, dtype=float)
    if pa.size == 0 and pb.size == 0:
        result['point_evidence_reason'] = 'The cached attempt has no inlier observations.'
        return result
    if pa.ndim != 2 or pa.shape[1] != 2 or pa.shape != pb.shape or not np.isfinite(pa).all() or not np.isfinite(pb).all():
        raise ValueError(f'Invalid cached inlier coordinates: {relative}')
    if cached.get('inliers') != len(pa) or result.get('inliers') != len(pa):
        raise ValueError(f'Cached inlier count disagrees with the recorded attempt: {relative}')
    if a != aa:
        pa, pb = pb, pa
    for points, fid in ((pa, a), (pb, b)):
        if (points[:, 0] < 0).any() or (points[:, 1] < 0).any() or (points[:, 0] >= by_id[fid]['width']).any() or (points[:, 1] >= by_id[fid]['height']).any():
            raise ValueError(f'Cached observations fall outside the native image: {relative}')
    result.update(points_a=pa.tolist(), points_b=pb.tolist(), point_evidence_available=True,
                  point_evidence_source=relative)
    return result


def _copy_assets(source, output, frame_ids, by_id, fingerprints):
    assets = {}
    for fid in sorted(frame_ids):
        node = by_id[fid]
        record = {'width': node['width'], 'height': node['height'], 'thumbnail_path': None}
        value = node.get('thumbnail_path')
        if value:
            path = _contained_file(source, value)
            if path.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp'):
                raise ValueError('Diagnostic thumbnails must be PNG, JPEG, or WebP images.')
            if path.is_file():
                fingerprints[str(Path(value))] = sha256(path)
                relative = f'assets/frame_{fid:09d}{path.suffix.lower()}'
                (output / 'assets').mkdir(exist_ok=True)
                shutil.copyfile(path, output / relative)
                record['thumbnail_path'] = relative
        if record['thumbnail_path'] is None:
            record['unavailable_reason'] = 'No saved source thumbnail is available.'
        assets[str(fid)] = record
    return assets


def run_alignment_diagnostics(args):
    from .alignment_diagnostics import DIAGNOSTIC_RULES, build_alignment_diagnostics
    from .alignment_diagnostic_report import write_alignment_diagnostic_report

    source = args.alignment.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_dir():
        raise ValueError('The alignment input must be an existing directory.')
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Diagnostic output must be separate from the alignment input tree.')
    if output.exists():
        raise ValueError('Diagnostic output already exists; choose a new output directory.')
    required = ('nodes.json', 'solution.json', 'measured_edges.json', 'attempts.json')
    optional = ('summary.json', 'candidate_plan.json', 'config.json', 'alignment_policy.json')
    fingerprints, data = {}, {}
    for relative in required + optional:
        path = _contained_file(source, relative)
        if not path.is_file():
            if relative in required:
                raise ValueError(f'Required alignment evidence is missing: {relative}')
            continue
        fingerprints[relative] = sha256(path)
        data[relative] = _read_json(path)
    package = Path(__file__).parent
    source_hashes = {str(path.relative_to(package)): sha256(path) for path in sorted(package.rglob('*.py'))}
    policy = dict(POLICY)
    policy['numeric_rules'] = dict(DIAGNOSTIC_RULES)
    policy['package_version'] = __version__
    policy['source_sha256'] = source_hashes
    policy['fingerprint_sha256'] = hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    guards = {}
    run = source.parent.parent
    if source.parent.name == 'alignment':
        for name in ('workflow.json', 'selected_alignment.json', 'selected_tracking.json', 'selected_preprocessing.json'):
            path = run / name
            guards[name] = sha256(path) if path.is_file() else None
    output.mkdir(parents=True)
    write_json(output / 'diagnostic_policy.json', policy)
    report = build_alignment_diagnostics(data['nodes.json'], data['measured_edges.json'],
                                         data['solution.json'], data['attempts.json'],
                                         data.get('candidate_plan.json'))
    connectivity, examples = build_connectivity_diagnostics(data['nodes.json'], data['solution.json'], data['attempts.json'])
    by_id = {node['frame_id']: node for node in data['nodes.json']}
    report['connectivity'] = connectivity
    report['bridge_examples'] = [_bridge_points(source, example, by_id, fingerprints) for example in examples]
    selected_ids = {fid for row in report.get('selected_pairs', []) + report['bridge_examples'] for fid in (row['a'], row['b'])}
    report['assets'] = _copy_assets(source, output, selected_ids, by_id, fingerprints)
    report['policy'] = policy
    report['recorded_alignment_settings'] = data['solution.json'].get('settings', {})
    report['recorded_run_counts'] = data.get('summary.json', {}).get('counts', {})
    report['provenance'] = {'input_directory': str(source), 'input_sha256': fingerprints,
                            'package_version': __version__, 'generated_at': datetime.now(timezone.utc).isoformat(),
                            'workflow_guard_sha256': guards, 'diagnostic_policy_sha256': policy['fingerprint_sha256'],
                            'workflow_guard_available': bool(guards),
                            'input_evidence_unchanged': False, 'workflow_unchanged': False}
    report['status'] = 'diagnostic_review_only'
    report['limitations'] = [
        'Residuals reuse observations from pair fitting; pooled plots and rankings use accepted graph edges. They are not independent accuracy measurements.',
        'Candidate transforms may be unaccepted. Published transforms retain the original source-run status.',
        'Direct homography fit and global placement use the same observations. Their disagreement does not isolate parallax, false matches, or numerical error.',
        'These diagnostics evaluate the recorded final solver state; they do not evaluate an iteration trace or a Jacobian spectrum.',
        'Unattempted connections and rejected connections do not prove that images lack overlap.',
        'Each component has an independent coordinate system. Timeline order does not establish spatial placement.',
        'Diagnostic ranking is automatic and descriptive; no rejection gate is relaxed and no edge is removed.',
        'This command changes neither alignment geometry nor workflow approval and does not register additional frames.',
    ]
    for relative, digest in fingerprints.items():
        if sha256(_contained_file(source, relative)) != digest:
            raise ValueError('An input evidence file changed during diagnostics.')
    for name, digest in guards.items():
        path = run / name
        current = sha256(path) if path.is_file() else None
        if current != digest:
            raise ValueError('Workflow or approval state changed during diagnostics.')
    report['provenance'].update(input_evidence_unchanged=True, workflow_unchanged=True if guards else None)
    write_json(output / 'diagnostics.json', report)
    path = write_alignment_diagnostic_report(report, output)
    print(json.dumps({'status': report['status'], 'report': str(path),
                      'diagnostics': str(output / 'diagnostics.json'),
                      'alignment_unchanged': True, 'approval_unchanged': True}), flush=True)
    return report
