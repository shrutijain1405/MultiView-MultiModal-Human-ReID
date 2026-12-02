from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .io import sha256, write_json
from .plane_checkpoint import _inside
from .tracklet_eval_labels import label_tracklets
from .tracklet_eval_report import write_tracking_evaluation_report
from .tracklet_projection import _rows


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _require_digest(path, digest):
    if not isinstance(digest, str) or sha256(path) != digest:
        raise ValueError(f'File differs from the published review evidence: {path.name}.')


def _tracklet_input_paths(run):
    index_path = _inside(run, 'frame_index.json')
    manifest_path = _inside(run, 'tracklets/manifest.json')
    manifest = _read(manifest_path)
    if manifest.get('status') != 'complete':
        raise ValueError('Source tracklets are incomplete.')
    observations_path = _inside(run / 'tracklets', manifest['observations'])
    hashes = {str(index_path): manifest['frame_index_sha256'], str(manifest_path): sha256(manifest_path),
              str(observations_path): manifest['observations_sha256']}
    for path in (index_path, manifest_path, observations_path):
        _require_digest(path, hashes[str(path)])
    return index_path, observations_path, hashes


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
