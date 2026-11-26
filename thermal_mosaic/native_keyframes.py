from collections import OrderedDict
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from .io import sha256, verify_identity, write_json
from .processing import preprocess
from .tracking_video import iter_tracking_frames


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


def _verify_lineage(run, config):
    manifest = config.get('approved_inputs_sha256') if isinstance(config, dict) else None
    if not isinstance(manifest, dict) or not manifest:
        return {'available': False, 'verified': False, 'reason': 'The approved input manifest is unavailable.'}
    for relative, digest in manifest.items():
        if sha256(_file(run, relative, required=True)) != digest:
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


def _approved_keyframes(run):
    workflow_path = _file(run, 'workflow.json', required=True)
    workflow_hash = sha256(workflow_path)
    state = _read_json(workflow_path)
    verify_identity(state['source'])
    selection_path = _file(run, 'selected_tracking.json')
    if selection_path is None:
        raise ValueError('Native keyframe preparation requires explicit tracking approval.')
    selected = _read_json(selection_path)
    record = state.get('tracking_reviews', {}).get(selected.get('review'), {})
    if record.get('status') != 'approved' or record.get('directory') != selected.get('directory'):
        raise ValueError('Selected tracking review is not approved in the workflow.')
    pre_path = _file(run, 'selected_preprocessing.json', required=True)
    pre = _read_json(pre_path)
    pre_record = state.get('reviews', {}).get(pre.get('review'), {})
    if state.get('index', {}).get('status') != 'approved' or pre_record.get('status') != 'approved':
        raise ValueError('Index and preprocessing must remain approved.')

    directory = Path(selected['directory'])
    report_update = _file(run, directory / 'report_update.json')
    reviewed_hashes = selected.get('artifact_sha256', {})
    if not reviewed_hashes and report_update is not None:
        reviewed_hashes = _read_json(report_update).get('geometry_artifact_sha256', {})
    for name, digest in reviewed_hashes.items():
        if sha256(_file(run, directory / name, required=True)) != digest:
            raise ValueError(f'Reviewed tracking artifact changed: {name}')
    summary_path = _file(run, directory / 'summary.json', required=True)
    summary = _read_json(summary_path)
    if sha256(pre_path) != summary['config']['approved_selection_sha256']:
        raise ValueError('Preprocessing approval changed after tracking.')
    mask = _file(run, Path(pre_record['directory']) / 'mask_recipes.jsonl', required=True)
    if sha256(mask) != summary['config']['mask_recipe_sha256']:
        raise ValueError('Mask recipes changed after tracking.')
    if selected.get('config') != summary.get('config') or selected.get('counts') != summary.get('counts'):
        raise ValueError('Tracking selection does not match the reviewed summary.')

    index_path = _file(run, 'frame_index.json', required=True)
    index = _read_json(index_path)
    if index.get('source_identity') != state['source']:
        raise ValueError('Frame index source identity differs from workflow.')
    keyframe_path = _file(run, directory / 'keyframes.json', required=True)
    frames = {row['frame_id']: row for row in index['frames']}
    nodes = _read_json(keyframe_path)
    ids = {node['frame_id'] for node in nodes}
    if len(ids) != len(nodes) or not ids <= frames.keys():
        raise ValueError('Approved keyframes must have unique indexed frame IDs.')
    nodes = [{**node, 'width': frames[node['frame_id']]['width'], 'height': frames[node['frame_id']]['height']}
             for node in sorted(nodes, key=lambda item: item['frame_id'])]
    paths = (selection_path, pre_path, index_path, mask, summary_path, keyframe_path,
             _file(run, directory / 'keyframe_edges.json', required=True))
    config = {'source_identity': state['source'], 'matching_config': selected['config'],
              'approved_inputs_sha256': {str(path.relative_to(run)): sha256(path) for path in paths}}
    return index, nodes, frames, config, workflow_hash


def prepare_native_keyframes(run, output, *, ffmpeg='ffmpeg', threads=2):
    run, output = Path(run).resolve(), Path(output).resolve()
    if output.exists() or run.is_relative_to(output):
        raise ValueError('Choose a new native keyframe cache directory.')
    index, nodes, frames, config, workflow_hash = _approved_keyframes(run)
    if len(nodes) < 2:
        raise ValueError('COLMAP needs at least two approved keyframes with overlapping imagery.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.native-keyframes-', dir=output.parent) as folder:
        stage = Path(folder) / 'cache'
        (stage / 'native').mkdir(parents=True)
        write_json(stage / 'config.json', config)
        write_json(stage / 'nodes.json', nodes)
        samples = [frames[node['frame_id']] for node in nodes]
        hashes = {}
        log = stage / 'decode.log'
        with closing(iter_tracking_frames(index, samples, log, ffmpeg, threads)) as decoder:
            for count, (frame, image) in enumerate(decoder, 1):
                name = f"native/frame_{frame['frame_id']:06d}.png"
                path = stage / name
                if image.shape[:2] != (frame['height'], frame['width']) or not cv2.imwrite(str(path), image):
                    raise OSError(f"Could not save native keyframe {frame['frame_id']}.")
                hashes[name] = sha256(path)
                if count % 25 == 0 or count == len(samples):
                    print(json.dumps({'phase': 'extracting_keyframes', 'completed': count, 'total': len(samples)}),
                          flush=True)
        decode = stage / 'decode.log.verification.json'
        proof = _read_json(decode)
        if (proof.get('status') != 'verified' or proof.get('yielded_frame_count') != len(samples)
                or set(hashes) != {f"native/frame_{sample['frame_id']:06d}.png" for sample in samples}):
            raise ValueError('Keyframe extraction lacks exact timestamp verification.')
        verify_identity(config['source_identity'])
        _verify_lineage(run, config)
        if sha256(run / 'workflow.json') != workflow_hash:
            raise ValueError('The workflow changed while preparing native keyframes.')
        write_json(stage / 'prepared.json', {
            'status': 'prepared', 'created_at': datetime.now(timezone.utc).isoformat(),
            'count': len(samples), 'sha256': hashes, 'decode_proof_sha256': sha256(decode),
        })
        if output.exists():
            raise FileExistsError(f'Native keyframe cache already exists: {output}')
        stage.rename(output)
    return output


class FrameCache:
    def __init__(self, out, selected, boxes, capacity=8):
        self.out, self.selected, self.boxes = Path(out), selected, boxes
        self.capacity = capacity
        self.images = OrderedDict()

    def prepared(self, fid):
        if fid not in self.images:
            path = self.out / 'native' / f'frame_{fid:06d}.png'
            image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None:
                raise ValueError(f'Missing native keyframe {fid}.')
            cfg = self.selected['config']
            keys = ('clip_limit', 'tile_grid', 'gaussian_sigma', 'border_fraction',
                    'box_padding_fraction', 'chroma_threshold', 'chroma_padding_fraction')
            self.images[fid] = preprocess(
                image, self.selected['variant'], **{key: cfg[key] for key in keys if key in cfg},
                boxes=self.boxes.get(fid, ()),
            )
            if len(self.images) > self.capacity:
                self.images.popitem(last=False)
        self.images.move_to_end(fid)
        return self.images[fid]
