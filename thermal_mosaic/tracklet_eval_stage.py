from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .io import sha256, write_json
from .tracklet_eval_labels import label_tracklets
from .tracklet_eval_metrics import evaluate_groups
from .tracklet_eval_report import write_group_evaluation_report, write_tracking_evaluation_report
from .tracklet_evidence_stage import _load_groups, _read, _require_digest, _tracklet_input_paths
from .tracklet_projection import _rows


def _publish_report(output, report, write_report):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.tracklet-evaluation-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'report'
        stage.mkdir()
        write_json(stage / 'metrics.json', report)
        write_report(stage / 'index.html', report)
        for path, digest in report['input_sha256'].items():
            _require_digest(Path(path), digest)
        if output.exists():
            raise FileExistsError(f'Evaluation output already exists: {output}')
        stage.rename(output)
    return output / 'index.html'


def run_tracking_evaluation(args):
    run, ground_truth_path, output = (Path(path).expanduser().resolve()
                                      for path in (args.run, args.ground_truth, args.output))
    if (output.exists() or any(output.is_relative_to(root) or root.is_relative_to(output)
                               for root in (run / 'tracklets', ground_truth_path))):
        raise ValueError('Choose a new evaluation directory separate from the inputs.')
    index_path, observations_path, hashes = _tracklet_input_paths(run)
    hashes[str(ground_truth_path)] = sha256(ground_truth_path)
    ground_truth = _read(ground_truth_path)
    report = label_tracklets(_read(index_path), _rows(observations_path), ground_truth)
    statuses = Counter()
    verified_by_identity = Counter()
    for row in report['tracklets'].values():
        statuses[row['status']] += 1
        if row['assigned_casualty_id'] is not None:
            verified_by_identity[row['assigned_casualty_id']] += 1

    scoped_identities = 0
    for identity, row in report['ground_truth'].items():
        total = row['annotations']
        scoped_identities += total > 0
        row['annotated_box_coverage'] = row['matched_annotations'] / total if total else None
        row['verified_tracklets'] = verified_by_identity[identity]

    counts = report['counts']
    total = counts['gt_annotations']
    counts.update(
        annotated_box_coverage=counts['matched_gt_annotations'] / total if total else None,
        annotated_casualties=scoped_identities,
        casualties_with_verified_tracklets=len(verified_by_identity),
        unscored_tracklets=counts['predicted_tracklets'] - counts['verified_tracklets'],
        tracklet_statuses=dict(sorted(statuses.items())),
    )
    metadata = ground_truth.get('metadata', {})
    report.update(ground_truth_release=metadata.get('release'), ground_truth_status=metadata.get('status'),
                  input_sha256=hashes)
    return _publish_report(output, report, write_tracking_evaluation_report)


def run_tracklet_evaluation(args):
    run, group_run, ground_truth_path, output = (
        Path(path).expanduser().resolve() for path in (args.run, args.groups, args.ground_truth, args.output)
    )
    if (output.exists() or any(output.is_relative_to(root) or root.is_relative_to(output)
                               for root in (group_run, run / 'tracklets', ground_truth_path))):
        raise ValueError('Choose a new evaluation directory separate from the inputs.')
    summary_path, summary, artifacts, grouping, _ = _load_groups(group_run)
    index_path, observations_path, hashes = _tracklet_input_paths(run, summary)
    hashes.update({str(path): summary['artifacts_sha256'][name] for name, path in artifacts.items()})
    hashes[str(summary_path)] = sha256(summary_path)
    hashes[str(ground_truth_path)] = sha256(ground_truth_path)
    ground_truth = _read(ground_truth_path)
    labels = label_tracklets(_read(index_path), _rows(observations_path), ground_truth)
    report = evaluate_groups(grouping, labels)
    report.update(
        frame_matching={'counts': labels['counts'], 'policy': labels['policy']},
        ground_truth_release=ground_truth.get('metadata', {}).get('release'),
        group_policy=grouping['policy'],
        input_sha256=hashes,
    )

    return _publish_report(output, report, write_group_evaluation_report)
