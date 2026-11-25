"""Review-gated video indexing, preprocessing, motion, and keyframe diagnostics."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import sys

from . import __version__
from .io import extract_samples, identity, load_boxes, sha256, verify_identity, write_json
from .sampling import sample_pairs
from .video import probe_video


def now():
    return datetime.now(timezone.utc).isoformat()


def read_state(run):
    state = json.loads((run/'workflow.json').read_text())
    verify_identity(state['source'])
    return state


def index_command(args):
    from .report import write_index_report
    run = args.output.expanduser().resolve()
    if run.exists() and any(run.iterdir()):
        raise ValueError('Output must be a new or empty run directory; existing results are never overwritten.')
    source = identity(args.video)
    run.mkdir(parents=True, exist_ok=True)
    state = {'schema_version': 1, 'package_version': __version__, 'source': source,
             'created_at': now(), 'index': {'status': 'running'}, 'reviews': {},
             'later_stages': 'Not implemented; tracking/mapping require a subsequent approved stage.'}
    write_json(run/'workflow.json', state)
    try:
        print('Indexing actual decoded frame timestamps...', flush=True)
        index = probe_video(args.video, args.ffprobe, args.threads)
        verify_identity(source)
        index['source_identity'] = source
        index['coordinate_convention'] = 'Unrotated encoded raster; one-based presentation-order frame IDs.'
        write_json(run/'frame_index.json', index)
        with (run/'frames.jsonl').open('w') as stream:
            for frame in index['frames']:
                stream.write(json.dumps(frame, allow_nan=False)+'\n')
        with sqlite3.connect(run/'frame_index.sqlite') as db:
            db.execute('CREATE TABLE frames(frame_id INTEGER PRIMARY KEY, pts_ticks INTEGER, timestamp_seconds REAL UNIQUE, relative_seconds REAL, duration_seconds REAL, width INTEGER, height INTEGER)')
            db.executemany('INSERT INTO frames VALUES (?,?,?,?,?,?,?)',
                [(f['frame_id'],f['pts_ticks'],f['timestamp_seconds'],f['relative_seconds'],f['duration_seconds'],f['width'],f['height']) for f in index['frames']])
            db.execute('CREATE INDEX frame_time ON frames(timestamp_seconds)')
        report = write_index_report(index, run)
        state['index'] = {'status': 'awaiting_approval', 'frame_count': index['frame_count'],
                          'report': str(report.relative_to(run)), 'completed_at': now()}
        write_json(run/'workflow.json', state)
        print(json.dumps({'status':'awaiting_index_approval','frames':index['frame_count'],
                          'dimensions':[index['width'],index['height']],'report':str(report)}), flush=True)
    except Exception as error:
        state['index'] = {'status':'failed','error':str(error)}
        write_json(run/'workflow.json',state)
        raise


def approve_command(args):
    run = args.run.expanduser().resolve()
    state = read_state(run)
    if args.stage == 'index':
        if state['index']['status'] not in ('awaiting_approval','approved'):
            raise ValueError('Index is not ready for approval.')
        state['index'].update(status='approved', approved_at=now(), approval_note=args.note)
    elif args.stage == 'preprocessing':
        name = args.review or state.get('latest_review')
        record = state['reviews'].get(name)
        if not record or record['status'] not in ('awaiting_approval','approved'):
            raise ValueError('Specified preprocessing review is not ready for approval.')
        summary = json.loads((run/record['directory']/'summary.json').read_text())
        variant, selection_rule = select_preprocessing_variant(summary, args.variant or 'auto')
        selection = {'variant':variant,'selection_rule':selection_rule,'config':summary['config'],
                     'review_summary_sha256':sha256(run/record['directory']/'summary.json'),
                     'review':name,'approved_at':now(),'approval_note':args.note,
                     'coordinate_transform':'identity; encoded native raster',
                     'rendering':'Original source frames; processed copies are for geometry.'}
        write_json(run/'selected_preprocessing.json',selection)
        record.update(status='approved',variant=variant,approved_at=now(),approval_note=args.note)
    elif args.stage == 'tracking':
        name = args.review or state.get('latest_tracking_review')
        record = state.get('tracking_reviews', {}).get(name)
        if not record or record['status'] not in ('awaiting_approval', 'approved'):
            raise ValueError('Specified tracking review is not ready for approval.')
        summary = json.loads((run/record['directory']/'summary.json').read_text())
        if sha256(run/'selected_preprocessing.json') != summary['config']['approved_selection_sha256']:
            raise ValueError('Preprocessing approval changed after this tracking run; review a new tracking run first.')
        write_json(run/'selected_tracking.json', {'review':name, 'directory':record['directory'],
            'config':summary['config'], 'counts':summary['counts'], 'approved_at':now(),
            'artifact_sha256':{filename:sha256(run/record['directory']/filename) for filename in
                ('summary.json','keyframes.json','keyframe_edges.json','keyframe_events.json','samples.json')},
            'approval_note':args.note, 'scope':'Temporal motion and verified consecutive keyframes only; no global map.'})
        record.update(status='approved', approved_at=now(), approval_note=args.note)
    elif args.stage == 'alignment':
        name = args.review or state.get('latest_alignment_review')
        record = state.get('alignment_reviews', {}).get(name)
        if not record or record['status'] not in ('awaiting_approval', 'approved'):
            raise ValueError('Specified alignment review is not ready for approval.')
        summary = json.loads((run/record['directory']/'summary.json').read_text())
        for path, digest in summary['config']['approved_inputs_sha256'].items():
            if sha256(run/path) != digest:
                raise ValueError('Approved inputs changed after alignment; create a new review.')
        write_json(run/'selected_alignment.json', {'review':name,'directory':record['directory'],
            'counts':summary['counts'],'approved_at':now(),'approval_note':args.note,
            'solution_sha256':sha256(run/record['directory']/'solution.json'),
            'scope':'Keyframe-only relative alignment; no every-frame registration or final tile export.'})
        record.update(status='approved', approved_at=now(), approval_note=args.note)
    write_json(run/'workflow.json',state)
    print(f'Recorded {args.stage} approval. No later stage was started.')


def select_preprocessing_variant(summary, requested='auto'):
    """Separate permission to advance from choosing an enhancement by eye."""
    if requested != 'auto':
        if requested not in ('raw','clahe','gaussian_clahe'):
            raise ValueError('Unknown preprocessing variant.')
        return requested, {'method':'explicit_operator_override',
            'complies_with_automatic_selection_policy':False}
    decision = recommend(summary['ordinary_pair_aggregates'])
    if decision['variant'] is None:
        raise ValueError('Automatic preprocessing selection is inconclusive; leave the stage pending. '
                         'Do not retune settings on this video or select an enhancement by appearance.')
    return decision['variant'], {'method':'fixed_candidate_pass_count_v1',
        'complies_with_automatic_selection_policy':True,'decision':decision,
        'uses_timestamp_gap_pairs':False,'uses_visual_review':False}


def recommend(aggregates):
    """Conservative fixed-candidate heuristic; never claim an optimal setting."""
    rows = {r['variant']:r for r in aggregates}
    raw = rows['raw']; n = raw['pairs']
    if n < 6:
        return {'status':'inconclusive','variant':None,'reason':'Fewer than six ordinary pairs; the fixed rule makes no automatic selection.'}
    best_count = max(r['diagnostic_passes'] for r in rows.values())
    if best_count < math.ceil(.5*n):
        return {'status':'inconclusive','variant':None,'reason':'Fewer than half of ordinary pairs pass for every candidate. The stage remains inconclusive; do not tune on this input to force a passing choice.'}
    margin = max(2, math.ceil(.1*n))
    # Prefer fewer transformations when their pass counts differ by less than margin.
    if best_count-raw['diagnostic_passes'] < margin:
        return {'status':'no_clear_improvement','variant':'raw',
                'reason':f'No enhanced candidate gains at least {margin} passing ordinary pairs over the simplest competitive branch. Retain raw as the provisional baseline.'}
    eligible = [v for v in ('clahe','gaussian_clahe')
                if best_count-rows[v]['diagnostic_passes'] < margin
                and rows[v]['diagnostic_passes']-raw['diagnostic_passes'] >= margin]
    choice = eligible[0]
    return {'status':'provisional','variant':choice,
            'reason':f'{choice} gains at least {margin} passing ordinary pairs over raw and is the simplest candidate close to the highest pass count. This is a screening heuristic, not an optimized or independently validated choice.'}


def review_command(args):
    import cv2
    import numpy as np
    from .processing import VARIANTS, aggregate, features, match_pair, preprocess, scene_change_score
    from .report import write_review_report
    run = args.run.expanduser().resolve()
    state = read_state(run)
    if state['index']['status'] != 'approved':
        raise ValueError('Review the index visualization and explicitly approve the index before preprocessing.')
    if not args.name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.name):
        raise ValueError('Review name must contain only letters, numbers, underscores, or hyphens.')
    out = run/'reviews'/args.name
    if out.exists():
        raise ValueError('Review directory already exists; choose a new --name to preserve earlier results.')
    index = json.loads((run/'frame_index.json').read_text())
    if index.get('bit_depth') != 8 and not args.allow_display_conversion:
        raise ValueError('Input component depth is not confirmed 8-bit. Use --allow-display-conversion to explicitly authorize RGB8 display samples; radiometric/HDR values will not be preserved in matching images.')
    if args.anchors < 0 or args.anchors > 200:
        raise ValueError('--anchors must be between 0 and 200 for this bounded diagnostic.')
    if args.threads < 1 or args.max_features < 0:
        raise ValueError('threads must be positive and max-features nonnegative.')
    plan = sample_pairs(index, args.anchors, args.lags, args.seed, args.gap_factor, args.max_gap_pairs)
    boxes, box_audit = load_boxes(args.predictions,index,frame_base=args.prediction_frame_base,
                                  allow_outside=args.allow_outside_boxes)
    config = {'anchors':args.anchors,'lags':args.lags,'seed':args.seed,'gap_factor':args.gap_factor,
              'max_gap_pairs':args.max_gap_pairs,'clip_limit':args.clip_limit,'tile_grid':args.tile_grid,
              'gaussian_sigma':args.gaussian_sigma,'border_fraction':args.border_fraction,
              'box_padding_fraction':args.box_padding_fraction,'chroma_threshold':args.exclude_chroma,
              'chroma_padding_fraction':args.chroma_padding_fraction,'max_features':args.max_features,
              'ransac_fraction':args.ransac_fraction,'max_median_error_fraction':args.error_fraction,
              'allow_display_conversion':args.allow_display_conversion,'threads':args.threads}
    out.mkdir(parents=True)
    state['latest_review'] = args.name
    state['reviews'][args.name] = {'status':'running','directory':str(out.relative_to(run))}
    write_json(run/'workflow.json',state)
    try:
        write_json(out/'sample_plan.json',plan)
        write_json(out/'config.json',config)
        write_json(out/'box_audit.json',box_audit)
        with (out/'mask_recipes.jsonl').open('w') as stream:
            for f in index['frames']:
                stream.write(json.dumps({'frame_id':f['frame_id'],'timestamp_seconds':f['timestamp_seconds'],
                                         'boxes_xywh':boxes.get(f['frame_id'],[])})+'\n')
        print(f'Extracting {len(plan["samples"])} frames for {len(plan["pairs"])} automatically selected pairs...',flush=True)
        extraction = extract_samples(index, plan, out/'original', args.ffmpeg, args.threads)
        cv2.setNumThreads(args.threads)
        native_read_flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        for name in (*VARIANTS,'masks','overlay'):
            (out/name).mkdir()
        descriptors = {}; quality = []
        shape = (index['height'],index['width'])
        def save(path,image):
            if not cv2.imwrite(str(path),image): raise OSError(f'Failed to save {path}')
        for count, f in enumerate(plan['samples'],1):
            fid = f['frame_id']; name=f'frame_{fid:06d}.png'
            source = out/'original'/name
            image = cv2.imread(str(source),native_read_flags)
            if image is None or image.shape[:2] != shape:
                raise ValueError(f'Sample {fid} has unexpected decoded dimensions.')
            reference_mask = None
            for variant in VARIANTS:
                prepared = preprocess(image,variant,clip_limit=args.clip_limit,tile_grid=tuple(args.tile_grid),
                    gaussian_sigma=args.gaussian_sigma,border_fraction=args.border_fraction,
                    boxes=boxes.get(fid,()),box_padding_fraction=args.box_padding_fraction,
                    chroma_threshold=args.exclude_chroma,chroma_padding_fraction=args.chroma_padding_fraction)
                if not np.array_equal(prepared['original'],image) or not np.array_equal(prepared['original_to_match'],np.eye(3)):
                    raise ValueError('Preprocessing changed the original or coordinate transform.')
                if reference_mask is None:
                    reference_mask = prepared['valid_mask'].copy()
                    save(out/'masks'/name,reference_mask)
                    overlay=image.copy(); excluded=reference_mask==0
                    overlay[excluded]=(.55*overlay[excluded]+.45*np.array([70,70,255])).astype(np.uint8)
                    save(out/'overlay'/name,overlay)
                elif not np.array_equal(reference_mask,prepared['valid_mask']):
                    raise ValueError('Comparison branches do not share identical masks.')
                save(out/variant/name,prepared['matching'])
                feature_set = features(prepared,max_features=args.max_features)
                descriptors[fid,variant] = feature_set
                quality.append({'frame_id':fid,'timestamp_seconds':f['timestamp_seconds'],
                    'relative_seconds':f['relative_seconds'],'variant':variant,'features':len(feature_set[0]),
                    'excluded_fraction':float(np.mean(prepared['valid_mask']==0)),
                    'saturated_fraction':float(np.mean((prepared['matching']==0)|(prepared['matching']==255))),
                    'preprocess_settings':prepared['settings']})
            if sha256(source) != extraction['original_sample_sha256'][str(fid)]:
                raise ValueError('An original diagnostic image was modified.')
            print(f'Preprocessing sample {count}/{len(plan["samples"])}',flush=True)
        results=[]
        for pair in plan['pairs']:
            a=cv2.imread(str(out/'original'/f'frame_{pair["a"]:06d}.png'),native_read_flags)
            b=cv2.imread(str(out/'original'/f'frame_{pair["b"]:06d}.png'),native_read_flags)
            change=scene_change_score(a,b)
            for variant in VARIANTS:
                diagnostic=match_pair(descriptors[pair['a'],variant],descriptors[pair['b'],variant],shape,shape,
                    seed=args.seed,ransac_fraction=args.ransac_fraction,max_median_error_fraction=args.error_fraction)
                results.append({**pair,'variant':variant,**diagnostic,'appearance_change':change,
                                'appearance_change_flag':change['score']>=.65})
        aggregates=[]; primary=[]; stress=[]
        for variant in VARIANTS:
            rows=[r for r in results if r['variant']==variant]
            aggregates.append({'variant':variant,**aggregate(rows)})
            primary.append({'variant':variant,**aggregate([r for r in rows if r['kind']!='timestamp_gap'])})
            stress.append({'variant':variant,**aggregate([r for r in rows if r['kind']=='timestamp_gap'])})
        summary={'stage':'preprocessing','status':'awaiting_approval','video':{k:v for k,v in index.items() if k!='frames'},
            'config':config,'sample_count':len(plan['samples']),'pair_count':len(plan['pairs']),
            'selection':plan['selection'],'aggregates':aggregates,'ordinary_pair_aggregates':primary,
            'timestamp_gap_aggregates':stress,'recommendation':recommend(primary),'box_audit':box_audit,
            'versions':{'package':__version__,'python':sys.version.split()[0],'opencv':cv2.__version__,'numpy':np.__version__},
            'ground_truth_used':False,'original_samples_verified_unchanged':True,
            'scope':'Indexing and preprocessing diagnostics only; no tracking, keyframes, or mosaic yet.',
            'limitations':['Three fixed processing candidates; no parameter search or held-out geometric validation.',
                'Fitted-inlier residuals are not independent accuracy measurements; shared-frame pairs are not independent trials.',
                'Scene cuts, parallax, blur, insufficient overlap, and little texture can defeat a planar matching model.',
                'Appearance-change flags are a rough histogram/thumbnail cue, not a reliable scene-cut detector; no pairs are discarded.',
                'Masks filter feature centers, not complete descriptor supports. Optional exclusion boxes can miss moving objects.',
                'Coordinates are native unrotated raster pixels; no camera calibration, geographic location, or metric scale is inferred.']}
        verify_identity(state['source'])
        write_json(out/'pair_metrics.json',results)
        write_json(out/'frame_quality.json',quality)
        write_json(out/'summary.json',summary)
        report=write_review_report(summary,plan,quality,results,out)
        state['reviews'][args.name].update(status='awaiting_approval',completed_at=now(),report=str(report.relative_to(run)))
        write_json(run/'workflow.json',state)
        print(json.dumps({'status':'awaiting_preprocessing_approval','report':str(report),'recommendation':summary['recommendation']}),flush=True)
    except Exception as error:
        state['reviews'][args.name].update(status='failed',error=str(error))
        write_json(run/'workflow.json',state)
        raise


def tracking_command(args):
    from .tracking import run_tracking
    run_tracking(args)


def alignment_command(args):
    from .alignment import run_alignment
    return run_alignment(args)


def alignment_diagnostics_command(args):
    from .diagnose_alignment import run_alignment_diagnostics
    return run_alignment_diagnostics(args)


def alignment_refinement_command(args):
    from .refine_alignment import run_alignment_refinement
    return run_alignment_refinement(args)


def similarity_checkpoint_command(args):
    from .similarity_checkpoint import run_similarity_checkpoint
    return run_similarity_checkpoint(args)


def loop_audit_checkpoint_command(args):
    from .loop_audit_checkpoint import run_loop_audit_checkpoint
    return run_loop_audit_checkpoint(args)


def sfm_baseline_command(args):
    from .sfm_baseline import run_sfm_baseline
    return run_sfm_baseline(args)


def parser():
    root=argparse.ArgumentParser(description=__doc__)
    commands=root.add_subparsers(dest='command',required=True)
    index=commands.add_parser('index',help='Index actual frame PTS and create the first review checkpoint.')
    index.add_argument('--video',type=Path,required=True)
    index.add_argument('--output',type=Path,required=True)
    index.add_argument('--ffprobe',default='ffprobe')
    index.add_argument('--threads',type=int,default=2)
    index.set_defaults(func=index_command)
    approve=commands.add_parser('approve',help='Record an operator approval; never starts a later stage.')
    approve.add_argument('--run',type=Path,required=True)
    approve.add_argument('--stage',choices=['index','preprocessing','tracking','alignment'],required=True)
    approve.add_argument('--review')
    approve.add_argument('--variant',choices=['auto','raw','clahe','gaussian_clahe'],default='auto',
        help='Preprocessing: auto applies the fixed numerical rule; named variants are recorded as operator overrides.')
    approve.add_argument('--note',default='Explicit operator approval through the CLI.')
    approve.set_defaults(func=approve_command)
    review=commands.add_parser('review',help='Automatically sample pairs and compare preprocessing; requires index approval.')
    review.add_argument('--run',type=Path,required=True)
    review.add_argument('--name',default='preprocessing')
    review.add_argument('--anchors',type=int,default=12)
    review.add_argument('--lags',type=float,nargs='+',default=[.2,1.])
    review.add_argument('--seed',type=int,default=0)
    review.add_argument('--gap-factor',type=float,default=1.5)
    review.add_argument('--max-gap-pairs',type=int,default=3)
    review.add_argument('--predictions',type=Path)
    review.add_argument('--prediction-frame-base',type=int,choices=[0,1],default=1)
    review.add_argument('--allow-outside-boxes',action='store_true')
    review.add_argument('--clip-limit',type=float,default=2.)
    review.add_argument('--tile-grid',type=int,nargs=2,default=[8,8])
    review.add_argument('--gaussian-sigma',type=float,default=.6)
    review.add_argument('--border-fraction',type=float,default=.005)
    review.add_argument('--box-padding-fraction',type=float,default=.0125)
    review.add_argument('--exclude-chroma',type=int,default=None,metavar='CHANNEL_SPREAD',help='Opt-in for known monochrome thermal footage with colored graphics. OFF for arbitrary RGB inputs.')
    review.add_argument('--chroma-padding-fraction',type=float,default=.0125)
    review.add_argument('--max-features',type=int,default=4000,help='Explicit per-frame cap after masking; 0 means unlimited.')
    review.add_argument('--ransac-fraction',type=float,default=.004,help='RANSAC threshold as a fraction of the destination image diagonal.')
    review.add_argument('--error-fraction',type=float,default=.003)
    review.add_argument('--allow-display-conversion',action='store_true')
    review.add_argument('--ffmpeg',default='ffmpeg')
    review.add_argument('--threads',type=int,default=2)
    review.set_defaults(func=review_command)
    track=commands.add_parser('track',help='Measure sampled-frame motion and choose verified keyframes; requires preprocessing approval.')
    track.add_argument('--run',type=Path,required=True)
    track.add_argument('--name',default='tracking')
    track.add_argument('--interval',type=float,default=.2,help='Timestamp-grid sampling interval in seconds; this is not every-frame map registration.')
    track.add_argument('--min-overlap',type=float,default=.70)
    track.add_argument('--displacement-fraction',type=float,default=.12)
    track.add_argument('--rotation-degrees',type=float,default=12.)
    track.add_argument('--max-keyframe-interval',type=float,default=3.)
    track.add_argument('--keyframe-buffer-mb',type=float,default=128.,help='Prepared-frame buffer budget in MiB, excluding decoder and OpenCV workspaces; at most 128 frames.')
    track.add_argument('--max-gap-seconds',type=float,default=None,help='Reject longer adjacent analysis gaps. Default derives from sample interval and source cadence.')
    track.add_argument('--seed',type=int,default=0)
    track.add_argument('--threads',type=int,default=2)
    track.add_argument('--preview-count',type=int,default=16)
    track.add_argument('--failure-previews',type=int,default=12)
    track.add_argument('--ffmpeg',default='ffmpeg')
    track.set_defaults(func=tracking_command)
    align=commands.add_parser('align',help='Verify revisits and align approved keyframes; pause with a provisional map review.')
    align.add_argument('--run',type=Path,required=True)
    align.add_argument('--name',default='alignment')
    align.add_argument('--seed',type=int,default=0)
    align.add_argument('--threads',type=int,default=2)
    align.add_argument('--max-candidates',type=int,default=1500)
    align.add_argument('--max-pair-checks',type=int,default=4500,help='Unique direct SIFT checks, including corroboration; temporal revalidation is separate.')
    align.add_argument('--retrieval-top-k',type=int,default=3)
    align.add_argument('--min-revisit-seconds',type=float,default=10.)
    align.add_argument('--max-nfev',type=int,default=100)
    align.add_argument('--optimization-ftol',type=float,default=1e-6,help='Relative objective-change tolerance; numerical convergence does not establish map accuracy.')
    align.add_argument('--lsmr-maxiter',type=int,default=200)
    align.add_argument('--lsmr-atol',type=float,default=1e-4)
    align.add_argument('--lsmr-btol',type=float,default=1e-4)
    align.add_argument('--max-points-per-edge',type=int,default=64)
    align.add_argument('--preview-count',type=int,default=12,help='Maximum accepted and rejected pair previews each.')
    align.add_argument('--ffmpeg',default='ffmpeg')
    align.add_argument('--prepare-only',action='store_true',help='Create a verified native keyframe cache, then stop within this stage.')
    align.add_argument('--match-only',action='store_true',help='Stop after measured temporal/revisit edges; no optimization or approval.')
    align.add_argument('--resume',action='store_true',help='Resume a prepared checkpoint with identical settings and approved inputs.')
    align.add_argument('--reuse-preparation',metavar='REVIEW',help='Copy verified images, features and pair checks from an earlier review into a fresh review with unchanged matching inputs.')
    align.set_defaults(func=alignment_command)
    diagnose=commands.add_parser('diagnose-alignment',help='Read saved alignment evidence and produce a separate diagnostic review without changing geometry or approval.')
    diagnose.add_argument('--alignment',type=Path,required=True,help='Directory containing a completed alignment review and measured observations.')
    diagnose.add_argument('--output',type=Path,required=True,help='New output directory outside the alignment input tree.')
    diagnose.set_defaults(func=alignment_diagnostics_command)
    refine=commands.add_parser('refine-alignment',help='Re-solve saved measured evidence using analytic derivatives and unchanged numeric solver settings, then stop for review.')
    refine.add_argument('--alignment',type=Path,required=True,help='Existing alignment evidence directory with baseline solution and recorded solver settings.')
    refine.add_argument('--output',type=Path,required=True,help='New review directory outside the alignment input tree.')
    refine.set_defaults(func=alignment_refinement_command)
    similarity=commands.add_parser('refine-similarity',help='Jointly optimize global similarities from a frozen training split and show withheld-match and unblended overlap diagnostics.')
    similarity.add_argument('--alignment',type=Path,required=True,help='Saved measured alignment evidence with recorded baseline settings.')
    similarity.add_argument('--output',type=Path,required=True,help='New separate review directory; never overwrites approvals or earlier geometry.')
    similarity.set_defaults(func=similarity_checkpoint_command)
    loop_audit=commands.add_parser('audit-loops',help='Compare temporal-only, full, and loop-family-withheld graphs under identical similarity settings, then stop for review.')
    loop_audit.add_argument('--alignment',type=Path,required=True)
    loop_audit.add_argument('--output',type=Path,required=True)
    loop_audit.set_defaults(func=loop_audit_checkpoint_command)
    sfm=commands.add_parser('sfm-baseline',help='Run an independent native-resolution COLMAP baseline with the existing approved masks and stop for review.')
    sfm.add_argument('--run',type=Path,required=True)
    sfm.add_argument('--native-cache',type=Path,required=True)
    sfm.add_argument('--output',type=Path,required=True)
    sfm.add_argument('--vocab-tree',type=Path,required=True)
    sfm.add_argument('--threads',type=int,default=2)
    sfm.set_defaults(func=sfm_baseline_command)
    return root


def main(argv=None):
    args=parser().parse_args(argv)
    try:
        args.func(args)
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        print(f'ERROR: {error}',file=sys.stderr)
        raise SystemExit(2)
