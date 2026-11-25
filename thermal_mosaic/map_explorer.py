from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from .io import sha256, write_json
from .plane_checkpoint import _digest, _verify, inspect_plane_inputs


EXPLORER_POLICY = {
    'name': 'fixed_camera_map_explorer_v1',
    'poses': 'Only recovered registered keyframes; no interpolated poses.',
    'queries': 'Plane point projected into every registered camera; this does not test occlusion.',
    'masks': 'Mapping exclusions are reported but do not exclude a camera from geometric lookup.',
    'prediction_geometry': 'Clipped image-box perimeters projected onto the existing plane, not reconstructed object geometry.',
    'time': 'Exact indexed relative presentation timestamps, never frame ID divided by nominal FPS.',
    'prediction_selection': 'All supplied valid detections on registered frames; no score or appearance filtering.',
    'map_changes': False,
}


def _read(path):
    return json.loads(Path(path).read_text())


def _finite(value, name):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f'{name} must be finite.')
    return value


class MapExplorer:
    def __init__(self, projection, output, predictions, video=None, video_manifest=None, prediction_fields=None, reuse=False):
        from .map_predictions import normalize_predictions
        from .map_queries import project_box_to_map
        from .map_explorer_ui import write_map_explorer_ui

        self.projection = Path(projection).resolve()
        self.output = Path(output).resolve()
        prior = None
        if self.output.exists() and not reuse:
            raise ValueError('Choose a new explorer output directory.')
        if self.output.exists():
            prior = _read(self.output / 'manifest.json')
            if prior.get('projection') != str(self.projection):
                raise ValueError('An existing explorer must retain its projection identity.')
            _verify(prior['inputs_sha256'])
        summary_path = self.projection / 'summary.json'
        summary = _read(summary_path)
        policy = _read(self.projection / 'checkpoint_policy.json')
        if summary.get('status') != 'awaiting_review' or policy != summary.get('policy'):
            raise ValueError('A completed, consistent provisional projection is required.')
        if policy['fingerprint_sha256'] != _digest({k: v for k, v in policy.items() if k != 'fingerprint_sha256'}):
            raise ValueError('Projection policy fingerprint is invalid.')
        _verify({**policy['input_sha256'], **policy['algorithm_source_sha256']})
        inputs = inspect_plane_inputs(policy['source_sfm'])
        self.input_hashes = {**inputs['input_sha256'], str(summary_path): sha256(summary_path),
                             str(self.projection / 'checkpoint_policy.json'): sha256(self.projection / 'checkpoint_policy.json')}
        self.index_path = inputs['run'] / 'frame_index.json'
        self.index = _read(self.index_path)
        self.records = {row['frame_id']: row for row in inputs['records']}
        self.models = {}
        self.masks = {}
        self.assets = {}
        self.frame_assets = {}
        normalized = normalize_predictions(Path(predictions), self.index, **(prediction_fields or {}))
        self.input_hashes[str(Path(predictions).resolve())] = sha256(predictions)
        boxes = {row['frame_id']: row['boxes'] for row in normalized['frames']}
        saved_models = {row['model_id']: row for row in inputs['data']['models.json']['models']}
        self.video = Path(video).resolve() if video else None
        self.video_proof = None
        if self.video:
            if video_manifest is None:
                raise ValueError('Playback requires a verified timestamp manifest.')
            self.video_proof = _read(video_manifest)
            proof = self.video_proof
            if (not proof.get('timestamps_verified') or proof.get('frame_count') != self.index['frame_count']
                    or proof.get('width') != self.index['width'] or proof.get('height') != self.index['height']
                    or proof.get('frame_index_sha256') != sha256(self.index_path)
                    or proof.get('sha256') != sha256(self.video)):
                raise ValueError('Playback video does not match the verified frame timeline.')
            self.input_hashes[str(self.video)] = proof['sha256']
            self.input_hashes[str(Path(video_manifest).resolve())] = sha256(video_manifest)
        if prior and (any(prior['inputs_sha256'].get(key) != value for key, value in self.input_hashes.items())
                      or prior.get('video_proof') != self.video_proof):
            raise ValueError('Existing explorer inputs differ; use a new output directory.')
        self.output.mkdir(parents=True, exist_ok=reuse)
        for item in summary['models']:
            if not item['plane'].get('valid') or not item['render'].get('canvas'):
                continue
            model_id, plane, render = item['model_id'], item['plane'], item['render']
            model = saved_models[model_id]
            frames = {row['frame_id']: row for row in model['frames']}
            cameras = {row['camera_id']: row for row in model['cameras']}
            render_root = (self.projection / item['directory']).resolve()
            if not render_root.is_relative_to(self.projection):
                raise ValueError('Render assets must remain within the saved projection.')
            preview = (render_root / render['preview']).resolve()
            source = (render_root / render['source_frame_id']).resolve()
            if not preview.is_relative_to(render_root) or not source.is_relative_to(render_root):
                raise ValueError('Unsafe render asset path.')
            source_ids = np.load(source, allow_pickle=False)
            canvas = render['canvas']
            if source_ids.shape != (canvas['height'], canvas['width']):
                raise ValueError('Source-ID raster shape differs from the saved map.')
            self.input_hashes.update({str(preview): sha256(preview), str(source): sha256(source)})
            self.assets[f'/assets/model_{model_id}/preview.png'] = preview
            projected, per_frame, rejected = [], {}, []
            for fid, frame in frames.items():
                camera, record = cameras[frame['camera_id']], self.records[fid]
                mask_path = inputs['source'] / 'masks' / (record['image_name'] + '.png')
                if fid not in self.masks:
                    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
                    if mask is None or mask.dtype != np.uint8 or mask.shape != (camera['height'], camera['width']):
                        raise ValueError(f'Invalid approved mask for frame {fid}.')
                    mask.setflags(write=False)
                    self.masks[fid] = mask
                self.frame_assets[f'/frames/{fid}.png'] = Path(record['native_source'])
                per_frame[fid] = []
                for number, box in enumerate(boxes.get(fid, [])):
                    x, y, width, height = box['xywh']
                    value = {'id': box['id'], 'observation_id': f'{fid}:{number}', 'frame_id': fid,
                             'relative_seconds': record['relative_seconds'], 'label': box['label'],
                             'score': box.get('score'), 'box_xyxy': [x, y, x + width, y + height],
                             'tracklet_id': box.get('tracklet_id')}
                    per_frame[fid].append(value)
                    geometry = project_box_to_map(box['xywh'], frame, camera, plane, canvas)
                    value = {**value, 'polygon_map': geometry.get('polygon_map'),
                             'segments_map': geometry.get('segments_map', []), 'projection_status': geometry['status'],
                             'was_clipped': geometry.get('was_clipped', False)}
                    if value['polygon_map'] or value['segments_map']:
                        projected.append(value)
                    else:
                        rejected.append({'frame_id': fid, 'id': box['id'], 'reason': geometry['status']})
            self.models[model_id] = {'model': model, 'frames': frames, 'cameras': cameras, 'plane': plane,
                'canvas': canvas, 'source_ids': source_ids, 'predictions': projected, 'per_frame': per_frame,
                'rejected': rejected}
            write_json(self.output / f'predictions_model_{model_id}.json',
                       {'model_id': model_id, 'predictions': projected, 'rejected': rejected})
        if not self.models:
            raise ValueError('No rendered plane model is available to explore.')
        self.meta = {'scope': 'Registered keyframes only. Map coverage is a plane projection, not an occlusion test.',
            'models': [{'model_id': mid, 'label': f'Model {mid}', 'preview_url': f'/assets/model_{mid}/preview.png',
                        **{k: state['canvas'][k] for k in ('width', 'height', 'bounds_uv', 'plane_units_per_pixel')},
                        'frame_count': len(state['frames'])} for mid, state in self.models.items()],
            'video': {'url': '/video' if self.video else None, 'available': self.video is not None,
                      'duration_seconds': self.index['duration_seconds']},
            'explanation_url': '/assets/interview.html',
            'counts': {'video_frames': self.index['frame_count'],
                       'submitted_keyframes': len(self.records),
                       'registered_keyframes': len(set(fid for state in self.models.values() for fid in state['frames'])),
                       'projected_prediction_observations': sum(len(state['predictions']) for state in self.models.values()),
                       'unprojectable_prediction_observations': sum(len(state['rejected']) for state in self.models.values())},
            'prediction_audit': normalized['audit'], 'policy': EXPLORER_POLICY,
            'projection_diagnostics': [{'model_id': item['model_id'],
                'eligible_points': item['plane'].get('input_point_count'),
                'support_points': item['plane'].get('inlier_count'),
                'support_fraction': item['plane'].get('support_fraction'),
                'weighted_support_fraction': item['plane'].get('weighted_support_fraction'),
                'pair_median_disagreements_px': [pair['plane_transfer']['symmetric_transfer']['median_px']
                    for pair in item['render'].get('pairs', []) if pair.get('plane_transfer', {}).get('valid_landmarks', 0)]}
                for item in summary['models']]}
        package = Path(__file__).resolve().parent
        code_names = ('map_explorer.py', 'map_queries.py', 'map_predictions.py', 'map_explorer_ui.py', 'map_explanation.py')
        self.manifest = {'created_at': datetime.now(timezone.utc).isoformat(), 'projection': str(self.projection),
                         'policy': EXPLORER_POLICY, 'inputs_sha256': self.input_hashes,
                         'algorithm_source_sha256': {str(package / name): sha256(package / name) for name in code_names},
                         'prediction_source': normalized.get('source'), 'video_proof': self.video_proof,
                         'counts': self.meta['counts'], 'changes_approval': False}
        write_json(self.output / 'meta.json', self.meta)
        write_json(self.output / 'manifest.json', self.manifest)
        write_map_explorer_ui(self.output)
        self.assets['/'] = self.output / 'index.html'
        self.assets['/index.html'] = self.output / 'index.html'
        self.assets['/assets/interview.html'] = self.output / 'interview.html'
        _verify(self.input_hashes)

    def state(self, model_id):
        if model_id not in self.models:
            raise ValueError('Unknown reconstruction model.')
        return self.models[model_id]

    def query(self, model_id, x, y):
        from .map_queries import query_map_point

        x, y = _finite(x, 'x'), _finite(y, 'y')
        state = self.state(model_id)
        source = state['source_ids']
        fid = int(source[int(y), int(x)]) if 0 <= x < source.shape[1] and 0 <= y < source.shape[0] else 0
        result = query_map_point([x, y], state['model'], state['plane'], state['canvas'],
                                 masks={key: self.masks[key] for key in state['frames']}, source_frame_id=fid or None)
        frames = [{**row, 'thumbnail_url': f'/frames/{row["frame_id"]}.png',
                   'image_url': f'/frames/{row["frame_id"]}.png', 'is_source': row['frame_id'] == fid}
                  for row in result['frames']]
        return {'model_id': model_id, 'x': x, 'y': y, 'source_frame_id': fid or None,
                'plane_uv': result['plane_uv'], 'frames': frames, 'total': len(frames),
                'scope': self.meta['scope'], 'inside_canvas': result['inside_canvas']}

    def frame(self, model_id, fid, x=None, y=None):
        from .plane_geometry import plane_to_image
        from .map_queries import project_box_to_map

        state = self.state(model_id)
        if fid not in state['frames']:
            raise ValueError('This frame has no registered pose in the selected model.')
        frame = state['frames'][fid]
        camera, canvas = state['cameras'][frame['camera_id']], state['canvas']
        query_pixel = None
        if x is not None and y is not None:
            x, y = _finite(x, 'x'), _finite(y, 'y')
            uv = np.array([[canvas['bounds_uv'][0] + x * canvas['plane_units_per_pixel'],
                            canvas['bounds_uv'][1] + y * canvas['plane_units_per_pixel']]])
            xy, valid = plane_to_image(uv, state['plane'], camera, frame['cam_from_world'])
            if valid[0] and 0 <= xy[0, 0] < camera['width'] and 0 <= xy[0, 1] < camera['height']:
                query_pixel = xy[0].tolist()
        footprint = project_box_to_map([0, 0, camera['width'], camera['height']], frame, camera,
                                      state['plane'], canvas)
        return {'model_id': model_id, 'frame_id': fid, 'relative_seconds': self.records[fid]['relative_seconds'],
                'image_url': f'/frames/{fid}.png', 'width': camera['width'], 'height': camera['height'],
                'query_pixel': query_pixel, 'predictions': state['per_frame'][fid],
                'map_footprint': footprint.get('polygon_map')}

    def unproject(self, model_id, fid, x, y):
        from .map_queries import native_pixels_to_map

        state = self.state(model_id)
        if fid not in state['frames']:
            raise ValueError('This frame has no registered pose in the selected model.')
        frame = state['frames'][fid]
        camera = state['cameras'][frame['camera_id']]
        x, y = _finite(x, 'x'), _finite(y, 'y')
        if not (0 <= x < camera['width'] and 0 <= y < camera['height']):
            return {'valid': False, 'map_xy': None, 'reason': 'outside_native_image'}
        result = native_pixels_to_map(np.array([[x - .5, y - .5]]), frame, camera, state['plane'], state['canvas'])
        valid = bool(result['valid'][0])
        return {'valid': valid, 'map_xy': result['map_xy'][0] if valid else None,
                'in_canvas': bool(result['in_canvas'][0]) if valid else False}


def byte_range(header, size):
    if header is None:
        return 0, size - 1, False
    match = re.fullmatch(r'bytes=(\d*)-(\d*)', header.strip())
    if not match or not any(match.groups()) or size <= 0:
        raise ValueError('Unsatisfiable byte range.')
    first, last = match.groups()
    if not first:
        suffix = int(last)
        if suffix <= 0:
            raise ValueError('Unsatisfiable byte range.')
        start, end = max(0, size - suffix), size - 1
    else:
        start, end = int(first), min(int(last), size - 1) if last else size - 1
    if start >= size or end < start:
        raise ValueError('Unsatisfiable byte range.')
    return start, end, True


class ExplorerHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, explorer, **kwargs):
        self.explorer = explorer
        super().__init__(*args, **kwargs)

    def log_message(self, format, *args):
        return

    def json_response(self, value, status=200):
        payload = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(payload)

    def file_response(self, path):
        if not path.is_file():
            self.send_error(404)
            return
        size = path.stat().st_size
        try:
            start, end, ranged = byte_range(self.headers.get('Range'), size)
        except ValueError:
            self.send_response(416)
            self.send_header('Content-Range', f'bytes */{size}')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        self.send_response(206 if ranged else 200)
        self.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end - start + 1))
        if ranged:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        if self.command == 'HEAD':
            return
        try:
            with path.open('rb') as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    data = stream.read(min(1024 * 1024, remaining))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urlsplit(self.path)
        try:
            args = {key: values[0] for key, values in parse_qs(url.query).items() if len(values) == 1}
            if url.path == '/api/meta':
                return self.json_response(self.explorer.meta)
            if url.path == '/api/query':
                return self.json_response(self.explorer.query(int(args['model']), args['x'], args['y']))
            if url.path == '/api/frame':
                return self.json_response(self.explorer.frame(int(args['model']), int(args['frame_id']), args.get('x'), args.get('y')))
            if url.path == '/api/unproject':
                return self.json_response(self.explorer.unproject(int(args['model']), int(args['frame_id']), args['x'], args['y']))
            if url.path == '/api/predictions':
                mid = int(args['model'])
                state = self.explorer.state(mid)
                return self.json_response({'model_id': mid, 'predictions': state['predictions'],
                    'rejected_count': len(state['rejected']), 'scope': EXPLORER_POLICY['prediction_geometry']})
            if url.path == '/video' and self.explorer.video:
                return self.file_response(self.explorer.video)
            assets = {**self.explorer.assets, **self.explorer.frame_assets}
            if url.path in assets:
                return self.file_response(assets[url.path])
            self.send_error(404)
        except (KeyError, ValueError, TypeError) as error:
            self.json_response({'error': str(error)}, 400)


def main():
    parser = argparse.ArgumentParser(description='Explore a frozen thermal plane map and its registered video frames.')
    parser.add_argument('--projection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--video', type=Path)
    parser.add_argument('--video-manifest', type=Path)
    parser.add_argument('--frame-field', default='source_video_frame')
    parser.add_argument('--timestamp-field', default='source_video_pts_seconds')
    parser.add_argument('--box-field', default='bbox_xywh_pixels')
    parser.add_argument('--id-field', default='trajectory_id')
    parser.add_argument('--port', type=int, default=18788)
    parser.add_argument('--reuse', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    fields = {key: getattr(args, key) for key in ('frame_field', 'timestamp_field', 'box_field', 'id_field')}
    explorer = MapExplorer(args.projection, args.output, args.predictions, args.video, args.video_manifest, fields, args.reuse)
    from .map_explanation import write_interview_guide
    write_interview_guide(explorer.output / 'interview.html', explorer.meta)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), partial(ExplorerHandler, explorer=explorer))
    print(json.dumps({'url': f'http://127.0.0.1:{args.port}', 'counts': explorer.meta['counts']}), flush=True)
    server.serve_forever()
