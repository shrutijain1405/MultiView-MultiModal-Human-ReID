"""Approval-gated temporal motion screening and directly verified keyframes.

This stage makes no global map and does not register unsampled source frames.
"""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from . import __version__
from .io import load_boxes, sha256, verify_identity, write_json
from .processing import preprocess
from .tracking_core import DEFAULT_CONFIG, geometry_motion, keyframe_reasons, track_pair
from .keyframe_path import verify_keyframe_path
from .tracking_video import iter_tracking_frames, select_tracking_frames


def now():
    return datetime.now(timezone.utc).isoformat()


def compact_diagnostic(result):
    """Keep reproducible matrices and metrics, without unbounded point arrays."""
    excluded = {'inlier_points_a', 'inlier_points_b', 'lk_diagnostic', 'sift_diagnostic'}
    compact = {key: value for key, value in result.items() if key not in excluded}
    for method in ('lk', 'sift'):
        if f'{method}_diagnostic' in result:
            attempt = result[f'{method}_diagnostic']
            compact[f'{method}_attempt'] = {key: attempt.get(key) for key in (
                'diagnostic_pass', 'fitted', 'failure_reasons', 'inliers', 'tracking_counters')}
    return compact


def save_thumbnail(prepared, path, max_width=320):
    image = prepared['original']
    scale = min(1., max_width / image.shape[1])
    thumbnail = cv2.resize(image, (max(1, round(image.shape[1]*scale)),
                                   max(1, round(image.shape[0]*scale))), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(path), thumbnail, [cv2.IMWRITE_JPEG_QUALITY, 85]):
        raise OSError(f'Could not write thumbnail {path}')


def save_pair_preview(a, b, diagnostic, path, caption):
    """Display-only inlier links, overlap blend, and absolute image difference."""
    ga, gb = a['matching'], b['matching']
    h, w = gb.shape
    # Native-sized rendering is confined to a single diagnostic pair at a time.
    top_a = cv2.cvtColor(ga, cv2.COLOR_GRAY2BGR)
    top_b = cv2.cvtColor(gb, cv2.COLOR_GRAY2BGR)
    for image, prepared in ((top_a, a), (top_b, b)):
        invalid = prepared['valid_mask'] == 0
        image[invalid] = (.65*image[invalid] + .35*np.array([40, 40, 255])).astype(np.uint8)
    top = np.hstack((top_a, top_b))
    points_a, points_b = diagnostic.get('inlier_points_a', []), diagnostic.get('inlier_points_b', [])
    stride = max(1, math.ceil(len(points_a)/100))
    for pa, pb in zip(points_a[::stride], points_b[::stride]):
        aa = tuple(map(lambda x: int(round(x)), pa))
        bb = (int(round(pb[0]))+w, int(round(pb[1])))
        cv2.line(top, aa, bb, (90, 220, 90), 1, cv2.LINE_AA)
        cv2.circle(top, aa, 2, (0, 255, 255), -1)
        cv2.circle(top, bb, 2, (0, 255, 255), -1)
    blend = cv2.cvtColor(gb, cv2.COLOR_GRAY2BGR)
    difference = np.zeros_like(blend)
    matrix = diagnostic.get('homography_a_to_b')
    if matrix is not None:
        H = np.asarray(matrix, dtype=np.float64)
        if H.shape == (3, 3) and np.isfinite(H).all():
            warped = cv2.warpPerspective(ga, H, (w, h))
            support = cv2.warpPerspective(a['valid_mask'], H, (w, h), flags=cv2.INTER_NEAREST)
            valid = (support > 0) & (b['valid_mask'] > 0)
            mean = cv2.addWeighted(warped, .5, gb, .5, 0)
            blend[valid] = cv2.cvtColor(mean, cv2.COLOR_GRAY2BGR)[valid]
            diff = cv2.absdiff(warped, gb)
            difference[valid] = cv2.applyColorMap(diff, cv2.COLORMAP_TURBO)[valid]
    bottom = np.hstack((blend, difference))
    for image, left, right in (
        (top, 'A -> B: fitted inlier links; red = excluded centers', 'B: matching image'),
        (bottom, 'Warp blend in valid overlap (ghosting exposes misalignment)', 'Absolute intensity difference; includes exposure changes'),
    ):
        cv2.rectangle(image, (0, 0), (2*w, 28), (20, 25, 30), -1)
        cv2.putText(image, left, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, .42, (230,230,230), 1, cv2.LINE_AA)
        cv2.putText(image, right, (w+8, 19), cv2.FONT_HERSHEY_SIMPLEX, .42, (230,230,230), 1, cv2.LINE_AA)
    canvas = np.vstack((np.full((45, 2*w, 3), 25, np.uint8), top, bottom))
    cv2.putText(canvas, caption[:160], (10, 27), cv2.FONT_HERSHEY_SIMPLEX, .5,
                (100, 235, 100) if diagnostic.get('diagnostic_pass') else (100, 160, 255), 1, cv2.LINE_AA)
    if canvas.shape[1] > 1280:
        canvas = cv2.resize(canvas, (1280, round(canvas.shape[0]*1280/canvas.shape[1])), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85]):
        raise OSError(f'Could not write pair preview {path}')


def run_tracking(args):
    from .tracking_report import write_tracking_report
    run = args.run.expanduser().resolve()
    state = json.loads((run/'workflow.json').read_text())
    verify_identity(state['source'])
    selected_path = run/'selected_preprocessing.json'
    if not selected_path.exists():
        raise ValueError('Tracking requires explicit preprocessing approval first.')
    selected = json.loads(selected_path.read_text())
    approved = state.get('reviews', {}).get(selected.get('review'), {})
    if state['index']['status'] != 'approved' or approved.get('status') != 'approved':
        raise ValueError('Both timestamp indexing and the selected preprocessing review must be approved.')
    if approved.get('variant') != selected.get('variant'):
        raise ValueError('Selected preprocessing does not match the approved review.')
    if not args.name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.name):
        raise ValueError('Tracking review name must use letters, numbers, underscores, or hyphens.')
    if args.threads < 1 or args.preview_count < 0 or args.failure_previews < 0:
        raise ValueError('threads must be positive; preview budgets must be nonnegative.')
    index = json.loads((run/'frame_index.json').read_text())
    planned = select_tracking_frames(index, args.interval)
    cadence = np.median(np.diff([f['timestamp_seconds'] for f in index['frames']])) if len(index['frames'])>1 else args.interval
    max_gap_seconds = args.max_gap_seconds if args.max_gap_seconds is not None else max(1., args.interval*5, float(cadence)*3)
    if not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
        raise ValueError('max-gap-seconds must be finite and positive.')
    buffer_mb = args.keyframe_buffer_mb
    if not math.isfinite(buffer_mb) or buffer_mb <= 0:
        raise ValueError('keyframe-buffer-mb must be finite and positive.')
    # Eight uint8 channel arrays per prepared frame; OpenCV workspaces are additional.
    frame_bytes = index['width'] * index['height'] * 8
    buffer_capacity = min(128, int(buffer_mb * 1024**2 // frame_bytes))
    if buffer_capacity < 2:
        raise ValueError('keyframe-buffer-mb must hold at least two native prepared frames.')
    mask_path = run/approved['directory']/'mask_recipes.jsonl'
    boxes, mask_audit = load_boxes(mask_path, index)
    preprocessing_config = selected['config']
    config = dict(DEFAULT_CONFIG)
    config.update(interval_seconds=args.interval, max_gap_seconds=max_gap_seconds,
                  min_overlap=args.min_overlap, displacement_fraction=args.displacement_fraction,
                  rotation_degrees=args.rotation_degrees, max_interval=args.max_keyframe_interval,
                  seed=args.seed, threads=args.threads,
                  max_features=preprocessing_config.get('max_features', 4000),
                  ransac_fraction=preprocessing_config.get('ransac_fraction', .004),
                  max_median_error_fraction=preprocessing_config.get('max_median_error_fraction', .003),
                  preview_count=args.preview_count, failure_previews=args.failure_previews,
                  keyframe_buffer_mb=buffer_mb, keyframe_buffer_capacity=buffer_capacity,
                  approved_preprocessing=selected,
                  approved_selection_sha256=sha256(selected_path), mask_recipe_sha256=sha256(mask_path))
    # Validate selection thresholds even for a one-frame input.
    keyframe_reasons(geometry_motion(np.eye(3), (index['height'],index['width']),
                                    (index['height'],index['width'])), 0., config)
    out = run/'tracking'/args.name
    if out.exists():
        raise ValueError('Tracking directory exists; use a new --name to preserve earlier results.')
    out.mkdir(parents=True)
    (out/'thumbnails').mkdir()
    (out/'previews').mkdir()
    state.setdefault('tracking_reviews', {})[args.name] = {
        'status':'running', 'directory':str(out.relative_to(run)), 'started_at':now(),
        'preprocessing_review':selected['review'], 'preprocessing_variant':selected['variant']}
    state['latest_tracking_review'] = args.name
    state['package_version'] = __version__
    state['later_stages'] = 'Global alignment, revisit verification, every-frame map registration, and mosaic rendering require the next approved stage.'
    write_json(run/'workflow.json', state)
    write_json(out/'config.json', config)
    write_json(out/'sample_plan.json', {'interval_seconds':args.interval, 'samples':planned,
                                      'source_frame_count':index['frame_count'],
                                      'sampling_basis':'nearest actual PTS on a regular time grid, including first and last'})
    cv2.setNumThreads(args.threads)
    samples, pairs, keyframes, edges, events = [], [], [], [], []
    by_id = {}
    segment = 0
    active_frame = active_prepared = previous_frame = previous_prepared = None
    cumulative = np.eye(3)
    buffer = []
    failures_shown = 0
    keyframe_previews_shown = 0
    evenly = set(np.linspace(1, len(planned)-1, min(args.preview_count, max(0,len(planned)-1)), dtype=int))
    started = time.monotonic()

    def add_keyframe(frame, prepared, reasons, edge_from=None):
        name = f'frame_{frame["frame_id"]:06d}.jpg'
        save_thumbnail(prepared, out/'thumbnails'/name)
        record = {'frame_id':frame['frame_id'], 'timestamp_seconds':frame['timestamp_seconds'],
                  'relative_seconds':frame['relative_seconds'], 'segment_id':segment,
                  'reasons':reasons, 'thumbnail_path':f'thumbnails/{name}', 'edge_from':edge_from}
        keyframes.append(record)
        by_id[frame['frame_id']].update(keyframe=True, segment_id=segment)
        return record

    def write_progress(count):
        elapsed = time.monotonic()-started
        progress = {'processed':count, 'planned':len(planned), 'elapsed_seconds':elapsed,
                    'keyframes':len(keyframes), 'segments':segment,
                    'passed_pairs':sum(p['diagnostic_pass'] for p in pairs),
                    'failed_pairs':sum(not p['diagnostic_pass'] for p in pairs)}
        write_json(out/'progress.json', progress)
        print(json.dumps(progress), flush=True)

    def commit_buffer_path(buffer, reasons, event_log):
        nonlocal segment, failures_shown, keyframe_previews_shown
        path = verify_keyframe_path(buffer, config)
        event_by_span = {}
        for check in path['checks']:
            af, ap = buffer[check['a_index']]
            bf, bp = buffer[check['b_index']]
            verification = check['diagnostic']
            passed = bool(verification['diagnostic_pass'])
            event = {**compact_diagnostic(verification), 'a':af['frame_id'], 'b':bf['frame_id'],
                     'a_time':af['relative_seconds'], 'b_time':bf['relative_seconds'],
                     'segment_id':None, 'selection_reasons':reasons,
                     'is_leaf':check['is_leaf'],
                     'action':'accepted' if passed else ('unresolved_break' if check['is_leaf'] else 'subdivide'),
                     'directly_verified':passed}
            # Bounded actual overlays include failed coarse attempts and recovered links.
            if keyframe_previews_shown < 3 or (not passed and failures_shown < args.failure_previews):
                name = f'keyframe_{event["a"]:06d}_{event["b"]:06d}.jpg'
                save_pair_preview(ap, bp, verification, out/'previews'/name,
                    f'KEYFRAME {event["a"]}->{event["b"]} | {event["a_time"]:.2f}->{event["b_time"]:.2f}s | {verification["method"]} | {event["action"]}')
                event['preview_path'] = f'previews/{name}'
                keyframe_previews_shown += 1
                if not passed: failures_shown += 1
            event_by_span[(check['a_index'],check['b_index'])] = event
            events.append(event)
        for leaf in path['leaves']:
            ai, bi = leaf['a_index'], leaf['b_index']
            af, _ = buffer[ai]
            bf, bp = buffer[bi]
            event = event_by_span[(ai, bi)]
            leaf_reasons = reasons if bi == len(buffer)-1 else ['bridge_subdivision']
            if event['diagnostic_pass']:
                event['segment_id'] = segment
                for buffered_frame, _ in buffer[ai+1:bi+1]:
                    by_id[buffered_frame['frame_id']].update(segment_id=segment, status='tracked')
                edges.append(event)
                add_keyframe(bf, bp, leaf_reasons, af['frame_id'])
            else:
                # Only an unresolved terminal link disconnects this path.
                segment += 1
                by_id[bf['frame_id']].update(status='segment_seed', segment_id=segment)
                add_keyframe(bf, bp, leaf_reasons+['unresolved_keyframe_link_new_segment'])
        for event in event_by_span.values():
            event_log.write(json.dumps(event, allow_nan=False)+'\n')
        event_log.flush()

    try:
        with closing(iter_tracking_frames(index, planned, out/'decode.log', args.ffmpeg, args.threads)) as stream:
            with (out/'pairs.jsonl').open('w') as pair_log, (out/'keyframe_events.jsonl').open('w') as event_log:
                for position, (frame, image) in enumerate(stream):
                    prepared = preprocess(image, selected['variant'],
                        clip_limit=preprocessing_config['clip_limit'], tile_grid=tuple(preprocessing_config['tile_grid']),
                        gaussian_sigma=preprocessing_config['gaussian_sigma'],
                        border_fraction=preprocessing_config['border_fraction'], boxes=boxes.get(frame['frame_id'], ()),
                        box_padding_fraction=preprocessing_config['box_padding_fraction'],
                        chroma_threshold=preprocessing_config['chroma_threshold'],
                        chroma_padding_fraction=preprocessing_config['chroma_padding_fraction'])
                    record = {'frame_id':frame['frame_id'], 'timestamp_seconds':frame['timestamp_seconds'],
                              'relative_seconds':frame['relative_seconds'], 'segment_id':None,
                              'status':'unregistered', 'keyframe':False,
                              'blur_score':float(cv2.Laplacian(prepared['original_gray'], cv2.CV_64F).var()),
                              'excluded_fraction':float(np.mean(prepared['valid_mask']==0))}
                    samples.append(record); by_id[frame['frame_id']] = record
                    if previous_frame is None:
                        segment = 1
                        record.update(status='segment_seed', segment_id=segment)
                        add_keyframe(frame, prepared, ['first_analysis_frame'])
                        active_frame, active_prepared = frame, prepared
                        buffer = [(frame, prepared)]
                    else:
                        dt = frame['timestamp_seconds']-previous_frame['timestamp_seconds']
                        if dt > max_gap_seconds:
                            diagnostic = {'diagnostic_pass':False, 'fitted':False, 'method':'gap_rejected',
                                          'failure_reasons':['analysis_interval_exceeds_max_gap'], 'inliers':0,
                                          'homography_a_to_b':None}
                        else:
                            diagnostic = track_pair(previous_prepared, prepared, config)
                        motion = geometry_motion(diagnostic.get('homography_a_to_b'),
                                                 previous_prepared['matching'].shape, prepared['matching'].shape)
                        pair = {**compact_diagnostic(diagnostic), 'a':previous_frame['frame_id'], 'b':frame['frame_id'],
                                'a_time':previous_frame['relative_seconds'], 'b_time':frame['relative_seconds'],
                                'dt':dt, 'segment_id':None, 'overlap_fraction':motion.get('overlap_fraction'),
                                'displacement_fraction':motion.get('displacement_fraction'),
                                'rotation_degrees':motion.get('rotation_degrees')}
                        should_preview = position in evenly or (not diagnostic['diagnostic_pass'] and failures_shown < args.failure_previews)
                        if should_preview:
                            name = f'pair_{previous_frame["frame_id"]:06d}_{frame["frame_id"]:06d}.jpg'
                            save_pair_preview(previous_prepared, prepared, diagnostic, out/'previews'/name,
                                f'Frames {pair["a"]}->{pair["b"]} | {pair["a_time"]:.2f}->{pair["b_time"]:.2f}s | {diagnostic["method"]} | {"PASS" if diagnostic["diagnostic_pass"] else "FLAG"}')
                            pair['preview_path'] = f'previews/{name}'
                            if not diagnostic['diagnostic_pass']:
                                failures_shown += 1
                        if diagnostic['diagnostic_pass']:
                            if active_frame is None:
                                segment += 1
                                by_id[previous_frame['frame_id']].update(status='segment_seed', segment_id=segment)
                                add_keyframe(previous_frame, previous_prepared, ['recovery_after_failed_link'])
                                active_frame, active_prepared = previous_frame, previous_prepared
                                cumulative = np.eye(3)
                                buffer = [(previous_frame, previous_prepared)]
                            buffer.append((frame, prepared))
                            pair['segment_id'] = segment
                            record.update(status='tracked', segment_id=segment)
                            cumulative = np.asarray(diagnostic['homography_a_to_b']) @ cumulative
                            if np.isfinite(cumulative).all() and abs(cumulative[2,2]) > 1e-12:
                                cumulative /= cumulative[2,2]
                            motion_key = geometry_motion(cumulative, active_prepared['matching'].shape, prepared['matching'].shape)
                            age = frame['timestamp_seconds']-active_frame['timestamp_seconds']
                            reasons = keyframe_reasons(motion_key, age, config)
                            if len(buffer) >= buffer_capacity:
                                reasons = list(dict.fromkeys(reasons+['buffer_limit']))
                            if position == len(planned)-1:
                                reasons = list(dict.fromkeys(reasons+['last_analysis_frame']))
                            if reasons:
                                commit_buffer_path(buffer, reasons, event_log)
                                active_frame, active_prepared, cumulative = frame, prepared, np.eye(3)
                                buffer = [(frame, prepared)]
                        else:
                            if len(buffer) > 1:
                                # Retain the last usable endpoint; the current failed
                                # frame is not added to this verified path.
                                commit_buffer_path(buffer, ['last_tracked_before_failed_link'], event_log)
                            active_frame = active_prepared = None
                            buffer = []
                            cumulative = np.eye(3)
                        pairs.append(pair)
                        pair_log.write(json.dumps(pair, allow_nan=False)+'\n')
                        if position % 100 == 0: pair_log.flush()
                    previous_frame, previous_prepared = frame, prepared
                    if position % 100 == 0 or position == len(planned)-1:
                        write_progress(position+1)
        # Completion and exact PTS verification happen when the generator exhausts.
        verify_identity(state['source'])
        if sha256(selected_path) != config['approved_selection_sha256'] or sha256(mask_path) != config['mask_recipe_sha256']:
            raise ValueError('Approved preprocessing or mask recipes changed during tracking.')
        # Subdivision can place a break within the buffered span. Reconcile labels
        # after all sampled frame memberships are final; local pair fits stay intact.
        for pair in pairs:
            sa, sb = by_id[pair['a']]['segment_id'], by_id[pair['b']]['segment_id']
            pair['segment_id'] = sa if sa == sb else None
            if pair['diagnostic_pass'] and sa != sb:
                pair['segment_break_reason'] = 'unresolved_keyframe_link'
        with (out/'pairs.jsonl').open('w') as handle:
            for pair in pairs:
                handle.write(json.dumps(pair, allow_nan=False)+'\n')
        write_json(out/'samples.json', samples)
        write_json(out/'keyframes.json', keyframes)
        write_json(out/'keyframe_edges.json', edges)
        write_json(out/'keyframe_events.json', events)
        passes = sum(p['diagnostic_pass'] for p in pairs)
        span = planned[-1]['timestamp_seconds']-planned[0]['timestamp_seconds']
        covered = sum(p['dt'] for p in pairs if p['diagnostic_pass'])
        summary = {'stage':'tracking_and_keyframes', 'status':'awaiting_approval', 'package_version':__version__,
                   'video':{key:value for key,value in index.items() if key!='frames'}, 'source':state['source'],
                   'config':config, 'counts':{'source_frames':index['frame_count'], 'sampled_frames':len(samples),
                     'adjacent_pairs':len(pairs), 'passed_pairs':passes, 'failed_pairs':len(pairs)-passes,
                     'keyframes':len(keyframes), 'segments':segment, 'verified_keyframe_edges':len(edges),
                     'attempted_keyframe_edges':len(events), 'failed_keyframe_edges':len(events)-len(edges),
                     'subdivided_checks':sum(e['action']=='subdivide' for e in events),
                     'unresolved_keyframe_links':sum(e['action']=='unresolved_break' for e in events),
                     'unregistered_analysis_frames':sum(s['status']=='unregistered' for s in samples)},
                   'coverage':{'analysis_span_seconds':span, 'passing_interval_seconds':covered,
                               'passing_interval_fraction':covered/span if span>0 else None,
                               'meaning':'Fraction of sampled timeline intervals with a passing local diagnostic, not map coverage or an accuracy guarantee.'},
                   'keyframe_methods':dict(Counter(e['method'] for e in edges)),
                   'methods':dict(Counter(p['method'] for p in pairs)),
                   'failure_reasons':dict(Counter(reason for p in pairs for reason in p['failure_reasons'])),
                   'keyframe_verification_events':events,
                   'mask_audit':mask_audit, 'elapsed_seconds':time.monotonic()-started, 'completed_at':now(),
                   'versions':{'opencv':cv2.__version__, 'numpy':np.__version__},
                   'limitations':[
                     'Only timestamp-sampled frames were analyzed. Every-source-frame map registration has not started.',
                     'Adjacent motion uses sparse optical flow with SIFT fallback; keyframe links use direct SIFT with fresh, uninitialized optical-flow fallback.',
                     'Composed local motion proposes keyframes only; it is not saved or presented as a globally corrected map.',
                     'Failed coarse keyframe checks trigger midpoint subdivision; only unresolved terminal links and failed adjacent links disconnect temporal segments. These are not proof of scene cuts.',
                     'Only consecutive chosen keyframes are linked; revisit/loop-closure detection and global optimization have not started.',
                     'Homographies approximate a planar scene; parallax, moving objects, weak texture, and repeated patterns can bias accepted fits.',
                     'Residuals are measured on fitted inliers; pass counts and temporal coverage are not independent map accuracy.',
                     'Native encoded pixel coordinates and actual source PTS are preserved. Thumbnails and previews are display-only resizing.',
                     'Ground truth is not used; prediction masks can miss moving objects or mask useful background.',
                   ]}
        write_json(out/'summary.json', summary)
        report = write_tracking_report(summary, samples, pairs, keyframes, edges, out)
        state['tracking_reviews'][args.name].update(status='awaiting_approval', report=str(report.relative_to(run)),
                                                  completed_at=now(), counts=summary['counts'])
        write_json(run/'workflow.json', state)
        print(json.dumps({'status':'awaiting_tracking_approval', 'report':str(report), 'counts':summary['counts']}), flush=True)
    except BaseException as error:
        state['tracking_reviews'][args.name].update(status='failed', error=str(error), failed_at=now())
        write_json(run/'workflow.json', state)
        raise
