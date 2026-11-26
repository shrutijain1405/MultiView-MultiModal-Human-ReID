from pathlib import Path
from tempfile import TemporaryDirectory

from .io import sha256, write_json
from .tracklet_eval_labels import label_tracklets
from .tracklet_eval_metrics import evaluate_groups
from .tracklet_eval_report import write_group_evaluation_report
from .tracklet_evidence_stage import _load_groups, _read, _require_digest, _tracklet_input_paths
from .tracklet_projection import _rows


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

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.tracklet-evaluation-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'report'
        stage.mkdir()
        write_json(stage / 'metrics.json', report)
        write_group_evaluation_report(stage / 'index.html', report)
        for path, digest in hashes.items():
            _require_digest(Path(path), digest)
        if output.exists():
            raise FileExistsError(f'Evaluation output already exists: {output}')
        stage.rename(output)
    return output / 'index.html'
