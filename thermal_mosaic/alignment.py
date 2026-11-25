"""Review-gated keyframe alignment, using measured correspondences only.

Native image/feature caches are disk backed. A preparation checkpoint can be
resumed with identical approved inputs. No source-frame registration or final
tile export is performed by this stage.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

from . import __version__
from .io import load_boxes, sha256, verify_identity, write_json
from .processing import features, match_pair, preprocess
from .tracking import compact_diagnostic, save_pair_preview, save_thumbnail
from .tracking_core import verify_keyframe_pair
from .tracking_video import iter_tracking_frames


def now():
    return datetime.now(timezone.utc).isoformat()


def load_json(path):
    return json.loads(Path(path).read_text())


def approval_inputs(run):
    """Validate provenance before creating any new output directory."""
    state = load_json(run/'workflow.json')
    verify_identity(state['source'])
    selected_path = run/'selected_tracking.json'
    if not selected_path.exists():
        raise ValueError('Alignment requires explicit tracking approval first.')
    selected = load_json(selected_path)
    record = state.get('tracking_reviews', {}).get(selected.get('review'), {})
    if record.get('status') != 'approved' or record.get('directory') != selected.get('directory'):
        raise ValueError('Selected tracking review is not approved in the workflow.')
    pre_path = run/'selected_preprocessing.json'
    pre = load_json(pre_path)
    pre_record = state.get('reviews', {}).get(pre.get('review'), {})
    if state.get('index', {}).get('status') != 'approved' or pre_record.get('status') != 'approved':
        raise ValueError('Index and preprocessing must remain approved.')
    track = run/selected['directory']
    reviewed_hashes=selected.get('artifact_sha256',{})
    # Compatibility with earlier review snapshots that recorded geometry hashes
    # alongside a display-only report update instead of in the selection file.
    if not reviewed_hashes and (track/'report_update.json').exists():
        reviewed_hashes=load_json(track/'report_update.json').get('geometry_artifact_sha256',{})
    for name,digest in reviewed_hashes.items():
        if sha256(track/name)!=digest:
            raise ValueError(f'Reviewed tracking artifact changed: {name}')
    summary = load_json(track/'summary.json')
    if sha256(pre_path) != summary['config']['approved_selection_sha256']:
        raise ValueError('Preprocessing approval changed after tracking.')
    mask = run/pre_record['directory']/'mask_recipes.jsonl'
    if sha256(mask) != summary['config']['mask_recipe_sha256']:
        raise ValueError('Mask recipes changed after tracking.')
    if selected.get('config') != summary.get('config') or selected.get('counts') != summary.get('counts'):
        raise ValueError('Tracking selection does not match the reviewed summary.')
    inputs = {str(p.relative_to(run)):sha256(p) for p in (
        selected_path, pre_path, run/'frame_index.json', mask,
        track/'summary.json', track/'keyframes.json', track/'keyframe_edges.json')}
    index = load_json(run/'frame_index.json')
    if index.get('source_identity') != state['source']:
        raise ValueError('Frame index source identity differs from workflow.')
    return state, selected, pre, track, mask, index, inputs


class FrameCache:
    """Bounded in-memory windows over lossless native image and SIFT caches."""
    def __init__(self, out, selected, boxes, capacity=8):
        self.out, self.selected, self.boxes = Path(out), selected, boxes
        self.capacity = capacity
        self.images, self.feature_sets = OrderedDict(), OrderedDict()

    def image(self, fid):
        path = self.out/'native'/f'frame_{fid:06d}.png'
        image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f'Missing native keyframe {fid}.')
        return image

    def prepare_image(self, fid, image):
        cfg = self.selected['config']
        return preprocess(image, self.selected['variant'], **{
            k:cfg[k] for k in ('clip_limit','tile_grid','gaussian_sigma','border_fraction',
                              'box_padding_fraction','chroma_threshold','chroma_padding_fraction')
            if k in cfg}, boxes=self.boxes.get(fid, ()))

    def prepared(self, fid):
        if fid not in self.images:
            self.images[fid] = self.prepare_image(fid, self.image(fid))
            if len(self.images)>self.capacity:
                self.images.popitem(last=False)
        self.images.move_to_end(fid)
        return self.images[fid]

    def feature_set(self, fid):
        if fid not in self.feature_sets:
            with np.load(self.out/'features'/f'frame_{fid:06d}.npz', allow_pickle=False) as data:
                points = data['points'].copy()
                desc = data['descriptors'].copy()
            self.feature_sets[fid] = ([cv2.KeyPoint(float(x),float(y),1.) for x,y in points],
                                      desc if len(desc) else None)
            if len(self.feature_sets)>self.capacity:
                self.feature_sets.popitem(last=False)
        self.feature_sets.move_to_end(fid)
        return self.feature_sets[fid]

    def descriptors(self, fid):
        return self.feature_set(fid)[1]


def edge_record(a, b, diagnostic, kind, **extra):
    """Preserve actual inlier observations, never manufacture grid matches."""
    if not diagnostic.get('diagnostic_pass'):
        raise ValueError('Cannot add a rejected pair to the alignment graph.')
    H = np.asarray(diagnostic['homography_a_to_b'], float)
    pa, pb = diagnostic['inlier_points_a'], diagnostic['inlier_points_b']
    if a>b:
        a,b,pa,pb,H = b,a,pb,pa,np.linalg.inv(H)
        H /= H[2,2]
    return {'edge_id':f'{kind}_{a}_{b}', 'a':a, 'b':b, 'kind':kind,
            'homography_a_to_b':H.tolist(), 'points_a':pa, 'points_b':pb,
            'inliers':len(pa), 'median_symmetric_error_px':diagnostic.get('median_symmetric_error_px'),
            'minimum_inlier_hull_fraction':diagnostic.get('minimum_inlier_hull_fraction'),
            'method':diagnostic.get('method','direct_sift'), **extra}


def reuse_preparation(source, out, config):
    """Copy verified evidence into a new review; never mutate the source review."""
    source, out = Path(source).resolve(), Path(out).resolve()
    if source == out:
        raise ValueError('Cache reuse requires a different review directory.')
    prior = load_json(source/'config.json')
    for key in ('seed','approved_inputs_sha256','source_identity','matching_config'):
        if prior.get(key) != config.get(key):
            raise ValueError(f'Cache reuse provenance changed: {key}')
    proof = load_json(source/'prepared.json')
    if proof.get('status') != 'prepared':
        raise ValueError('Source cache has no completed preparation proof.')
    actual = {str(p.relative_to(source)) for folder in ('native','features')
              for p in (source/folder).iterdir()}
    if set(proof['sha256']) != actual:
        raise ValueError('Preparation manifest does not cover the exact native/feature cache.')
    stems = [{p.stem for p in (source/folder).iterdir()} for folder in ('native','features')]
    if stems[0] != stems[1] or len(stems[0]) != proof.get('count'):
        raise ValueError('Preparation count or paired native/features files disagree.')
    for name, digest in proof['sha256'].items():
        relative = Path(name)
        if (relative.is_absolute() or '..' in relative.parts or len(relative.parts)!=2
                or relative.parts[0] not in ('native','features')):
            raise ValueError(f'Unsafe prepared cache path: {name}')
        path = source/relative
        if path.is_symlink() or path.resolve().parent.parent != source or sha256(path)!=digest:
            raise ValueError(f'Changed prepared cache: {name}')
    if sha256(source/'decode.log.verification.json') != proof['decode_proof_sha256']:
        raise ValueError('Decode proof changed after preparation.')
    copy_files=[]
    for folder in ('native','features','thumbnails','pair_cache'):
        for path in sorted((source/folder).iterdir()):
            if path.is_symlink() or not path.is_file():
                raise ValueError(f'Cache must contain regular files: {path.name}')
            target=out/folder/path.name
            if target.exists():
                raise ValueError('Cache reuse requires empty destination caches.')
            copy_files.append((path,target))
    for name in ('prepared.json','decode.log.verification.json','decode.log'):
        if (source/name).exists():copy_files.append((source/name,out/name))
    hashes={str(path.relative_to(source)):sha256(path) for path,_ in copy_files}
    for path,target in copy_files:
        shutil.copy2(path,target)
        if sha256(target)!=hashes[str(path.relative_to(source))]:
            raise ValueError(f'Cache changed while copying: {path.name}')
    write_json(out/'cache_reuse.json',{'source_directory':str(source),'copied_at':now(),
        'source_config_sha256':sha256(source/'config.json'),
        'source_prepared_sha256':sha256(source/'prepared.json'),'copied_sha256':hashes})


def run_alignment(args):
    run = args.run.expanduser().resolve()
    state, selected, pre, track, mask_path, index, inputs = approval_inputs(run)
    if not args.name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.name):
        raise ValueError('Alignment name must contain only letters, numbers, underscores, or hyphens.')
    for name in ('threads','max_candidates','max_pair_checks','retrieval_top_k','max_nfev','max_points_per_edge'):
        if getattr(args,name)<1:
            raise ValueError(f'{name} must be positive.')
    if args.preview_count<0 or args.min_revisit_seconds<=0 or not math.isfinite(args.min_revisit_seconds):
        raise ValueError('Preview count must be nonnegative; minimum revisit separation must be finite and positive.')
    if args.max_candidates>1500 or args.retrieval_top_k>3:
        raise ValueError('This bounded review supports at most 1500 candidates and top-k at most 3.')
    if args.resume and args.reuse_preparation:
        raise ValueError('Choose either resume or reuse-preparation, not both.')
    if args.reuse_preparation and any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.reuse_preparation):
        raise ValueError('Reuse source must be a review name, not a path.')
    config = {'seed':args.seed,'threads':args.threads,'max_candidates':args.max_candidates,
        'max_pair_checks':args.max_pair_checks, 'retrieval_top_k':args.retrieval_top_k,
        'min_temporal_separation_seconds':args.min_revisit_seconds,
        'max_nfev':args.max_nfev,'max_points_per_edge':args.max_points_per_edge,
        'ftol':args.optimization_ftol,'lsmr_maxiter':args.lsmr_maxiter,
        'lsmr_atol':args.lsmr_atol,'lsmr_btol':args.lsmr_btol,
        'preview_count':args.preview_count,'approved_inputs_sha256':inputs,
        'source_identity':state['source'],'matching_config':selected['config'],
        'package_version':__version__}
    from .global_geometry import _settings
    _settings(config)  # Reject invalid numerical settings before creating a review.
    out = run/'alignment'/args.name
    if out.exists():
        if not args.resume or not (out/'prepared.json').exists():
            raise ValueError('Alignment directory exists; choose a new name, or resume a completed preparation checkpoint.')
        if load_json(out/'config.json') != config:
            raise ValueError('Resume configuration/approved inputs changed; use a new review name.')
        if (out/'summary.json').exists():
            raise ValueError('Completed alignment reviews cannot be overwritten.')
        if not (out/'alignment_policy.json').is_file():
            raise ValueError('Resume requires the original pre-processing policy snapshot; use a new review name.')
    else:
        if args.resume:
            raise ValueError('No preparation checkpoint exists to resume.')
        out.mkdir(parents=True)
        for folder in ('native','features','thumbnails','previews','pair_cache'):
            (out/folder).mkdir()
        write_json(out/'config.json', config)
    from .alignment_policy import write_or_verify_alignment_policy
    policy=write_or_verify_alignment_policy(out,{**config,'verbose':True},pre)
    if args.reuse_preparation:
        reuse_preparation(run/'alignment'/args.reuse_preparation,out,config)
    record = state.setdefault('alignment_reviews', {}).setdefault(args.name,
        {'status':'running','directory':str(out.relative_to(run)), 'started_at':now(),
         'tracking_review':selected['review']})
    record.update(status='running',last_started_at=now())
    state['latest_alignment_review'] = args.name
    state['later_stages'] = 'Every-frame registration and final tiled mosaic await alignment review and explicit approval.'
    write_json(run/'workflow.json',state)
    boxes, mask_audit = load_boxes(mask_path,index)
    cv2.setNumThreads(args.threads)
    cache = FrameCache(out,pre,boxes)
    keyframes = load_json(track/'keyframes.json')
    source_frames = {f['frame_id']:f for f in index['frames']}
    nodes = [{**k,'width':source_frames[k['frame_id']]['width'],
              'height':source_frames[k['frame_id']]['height']} for k in keyframes]
    if len({n['frame_id'] for n in nodes})!=len(nodes):
        raise ValueError('Duplicate approved keyframe IDs.')
    write_json(out/'nodes.json',nodes)
    nodes_by_id = {n['frame_id']:n for n in nodes}
    started=time.monotonic()

    def progress(phase, **values):
        value={'phase':phase, 'elapsed_seconds':round(time.monotonic()-started,2), **values}
        write_json(out/'progress.json',value)
        print(json.dumps(value),flush=True)

    try:
        if not (out/'prepared.json').exists():
            hashes={}
            samples=[source_frames[n['frame_id']] for n in nodes]
            with closing(iter_tracking_frames(index,samples,out/'decode.log',args.ffmpeg,args.threads)) as decoder:
                for count,(frame,image) in enumerate(decoder,1):
                    fid=frame['frame_id']; path=out/'native'/f'frame_{fid:06d}.png'
                    if not cv2.imwrite(str(path),image):
                        raise OSError(f'Could not save native keyframe {fid}.')
                    prepared=cache.prepare_image(fid,image)
                    kp,desc=features(prepared,max_features=pre['config'].get('max_features',4000))
                    feature_path=out/'features'/f'frame_{fid:06d}.npz'
                    np.savez_compressed(feature_path,points=np.asarray([k.pt for k in kp],np.float32).reshape(-1,2),
                        descriptors=desc if desc is not None else np.zeros((0,128),np.float32))
                    save_thumbnail(prepared,out/'thumbnails'/f'frame_{fid:06d}.jpg')
                    for p in (path,feature_path): hashes[str(p.relative_to(out))]=sha256(p)
                    if count%25==0 or count==len(nodes):
                        progress('extracting_keyframes',completed=count,total=len(nodes))
            verify_identity(state['source'])
            proof=load_json(out/'decode.log.verification.json')
            if proof.get('status')!='verified' or proof.get('yielded_frame_count')!=len(nodes):
                raise ValueError('Keyframe extraction lacks exact timestamp verification.')
            write_json(out/'prepared.json',{'status':'prepared','created_at':now(),'count':len(nodes),
                       'sha256':hashes,'decode_proof_sha256':sha256(out/'decode.log.verification.json')})
        else:
            proof=load_json(out/'prepared.json')
            for name,digest in proof['sha256'].items():
                if sha256(out/name)!=digest: raise ValueError(f'Changed prepared cache: {name}')
            if sha256(out/'decode.log.verification.json')!=proof['decode_proof_sha256']:
                raise ValueError('Decode proof changed after preparation.')
        if args.prepare_only:
            record.update(status='prepared',prepared_at=now())
            write_json(run/'workflow.json',state)
            progress('prepared',keyframes=len(nodes),next='Resume alignment with identical options and --resume.')
            return out

        from .revisit_candidates import propose_candidates, corroborate_candidate
        matching=policy['resolved']['matching']
        attempts=[]; edges=[]; temporal=[]; seen_edges=set()
        pair_checks=len(list((out/'pair_cache').glob('sift_*.json')))

        def direct_sift(a,b):
            nonlocal pair_checks
            aa,bb=sorted((a,b)); path=out/'pair_cache'/f'sift_{aa}_{bb}.json'
            if path.exists():
                result=load_json(path)
            else:
                if pair_checks>=args.max_pair_checks:
                    return {'diagnostic_pass':False,'failure_reasons':['pair_check_budget_exhausted']}
                pair_checks+=1
                na,nb=nodes_by_id[aa],nodes_by_id[bb]
                result=match_pair(cache.feature_set(aa),cache.feature_set(bb),
                    (na['height'],na['width']),(nb['height'],nb['width']),seed=args.seed,
                    ransac_fraction=matching['ransac_fraction'],
                    max_median_error_fraction=matching['max_median_error_fraction'])
                result['method']='direct_sift'
                write_json(path,result)
            if a>b and result.get('homography_a_to_b') is not None:
                result=dict(result)
                H=np.linalg.inv(np.asarray(result['homography_a_to_b'],float)); H/=H[2,2]
                result['homography_a_to_b']=H.tolist()
                result['inlier_points_a'],result['inlier_points_b']=result.get('inlier_points_b',[]),result.get('inlier_points_a',[])
            return result

        def add_edge(a,b,d,kind,**extra):
            key=tuple(sorted((a,b)))
            if key in seen_edges:return
            edge=edge_record(a,b,d,kind,**extra)
            edges.append(edge);seen_edges.add(key)
            if kind=='temporal':temporal.append(edge)

        # Old tracking compacted its point arrays. Re-measure these exact pairs
        # to obtain observations for optimization, preserving the earlier review.
        approved_edges=load_json(track/'keyframe_edges.json')
        for count,old in enumerate(approved_edges,1):
            a,b=old['a'],old['b']; path=out/'pair_cache'/f'temporal_{a}_{b}.json'
            if path.exists():d=load_json(path)
            else:
                d=verify_keyframe_pair(cache.prepared(a),cache.prepared(b),matching)
                write_json(path,d)
            event={'a':a,'b':b,'kind':'temporal','accepted':bool(d['diagnostic_pass']),
                   'reason':'reverified_approved_pair' if d['diagnostic_pass'] else 'temporal_revalidation_failed',
                   **compact_diagnostic(d)}
            attempts.append(event)
            if d['diagnostic_pass']:add_edge(a,b,d,'temporal')
            if count%25==0 or count==len(approved_edges):
                progress('remeasuring_temporal_edges',completed=count,total=len(approved_edges),accepted=len(temporal))
        write_json(out/'temporal_revalidation.json',attempts)
        progress('retrieving_revisits',keyframes=len(nodes))
        proposed=propose_candidates(nodes,cache.descriptors,temporal,policy['resolved']['revisit'])
        write_json(out/'candidate_plan.json',proposed)
        shown=Counter()
        for count,candidate in enumerate(proposed['candidates'],1):
            a,b,kind=candidate['a'],candidate['b'],candidate['kind']
            d=direct_sift(a,b)
            corroboration={'accepted':False,'checks':[],'support_edges':[]}
            if d['diagnostic_pass']:
                corroboration=corroborate_candidate(a,b,d['homography_a_to_b'],d['inlier_points_a'],
                    nodes_by_id,temporal,direct_sift,policy['resolved']['revisit'])
            accepted=bool(d['diagnostic_pass'] and corroboration['accepted'])
            event={**candidate,**compact_diagnostic(d),'accepted':accepted,
                   'reason':'corroborated_cycle' if accepted else ('uncorroborated_geometry' if d['diagnostic_pass'] else 'pair_rejected'),
                   'cycle_checks':corroboration['checks']}
            if accepted:
                add_edge(a,b,d,kind,corroboration='neighbor_cycle')
                for support in corroboration['support_edges']:
                    add_edge(support['a'],support['b'],support['diagnostic'],kind,
                             corroboration=f'support_for_{a}_{b}')
            bucket='accepted' if accepted else 'rejected'
            if shown[bucket]<args.preview_count:
                filename=f'{kind}_{a:06d}_{b:06d}.jpg'
                save_pair_preview(cache.prepared(a),cache.prepared(b),d,out/'previews'/filename,
                    f'{kind.upper()} {a}->{b} | {event["reason"]}')
                event['preview_path']=f'previews/{filename}';shown[bucket]+=1
            attempts.append(event)
            if count%20==0 or count==len(proposed['candidates']):
                progress('verifying_revisits',completed=count,total=len(proposed['candidates']),
                         direct_pair_checks=pair_checks,graph_edges=len(edges))
        write_json(out/'attempts.json',attempts)
        write_json(out/'measured_edges.json',edges)
        if args.match_only:
            record.update(status='matched',matched_at=now())
            write_json(run/'workflow.json',state)
            progress('matched',nodes=len(nodes),edges=len(edges),next='Resume to optimize and render the review.')
            return out
        from .global_geometry import solve_global_alignment
        from .alignment_report import write_alignment_report
        progress('optimizing_global_alignment',nodes=len(nodes),edges=len(edges))
        solution=solve_global_alignment(nodes,edges,policy['resolved']['global_alignment'])
        write_json(out/'solution.json',solution)
        verify_identity(state['source'])
        for name,digest in inputs.items():
            if sha256(run/name)!=digest:raise ValueError(f'Approved input changed while running: {name}')
        counts={'source_frames':index['frame_count'],'keyframes':len(nodes),
                'approved_temporal_segments':len({n['segment_id'] for n in nodes}),
                'temporal_edges':len(temporal),'temporal_revalidation_failures':len(approved_edges)-len(temporal),
                'new_candidate_pairs':len(proposed['candidates']),
                'accepted_new_candidates':sum(a['accepted'] for a in attempts if a['kind']!='temporal'),
                'accepted_graph_edges':len(edges),'graph_edge_kinds':dict(Counter(e['kind'] for e in edges)),
                'components':len(solution['components']),
                'component_statuses':dict(Counter(c['status'] for c in solution['components'])),
                'solver_rejected_edges':len(solution.get('rejected_edges',[])),
                'valid_keyframe_transforms':sum(bool(n.get('valid')) for n in solution['nodes']),
                'direct_pair_checks_including_cache':pair_checks}
        summary={'stage':'alignment','status':'awaiting_approval','completed_at':now(),
                 'policy_fingerprint_sha256':policy['fingerprint_sha256'],
                 'counts':counts,'config':config,'retrieval':proposed['retrieval'],
                 'elapsed_seconds':time.monotonic()-started,'ground_truth_used':False,
                 'versions':{'package':__version__,'opencv':cv2.__version__,'numpy':np.__version__},
                 'scope':'Keyframe-only projective layout and provisional image blend. No every-frame registration or final mosaic.',
                 'limitations':['No geographic location, metric scale, camera calibration, or temperature calibration.',
                     'Fitted residuals and cycle agreement do not establish independent map accuracy.',
                     'Planar homographies can fail under parallax, relief, moving objects, low texture, or thermal appearance changes.',
                     'Bounded retrieval is not exhaustive. Unmatched sections remain separate; no fabricated bridges.',
                     'Neighbor corroboration reduces false matches but does not prove a revisit is correct.',
                     'Provisional blending can show ghosts, exposure seams and moving objects; this is for layout review.']}
        progress('rendering_alignment_review',components=len(solution['components']))
        write_alignment_report(out,summary,nodes,solution,attempts,cache.image)
        write_json(out/'summary.json',summary)
        record.update(status='awaiting_approval',completed_at=now(),report=str((out/'review.html').relative_to(run)))
        write_json(run/'workflow.json',state)
        progress('awaiting_approval',report=str(out/'review.html'),counts=counts)
        return out
    except Exception as error:
        record.update(status='failed',error=str(error),failed_at=now())
        write_json(run/'workflow.json',state)
        raise
