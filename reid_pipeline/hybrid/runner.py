"""Chronological inference, causal overlap replay and atomic chunk commits."""
from bisect import bisect_left
from copy import deepcopy
from pathlib import Path
import json
import time
import numpy as np
from PIL import Image
from ..common import write_json, read_json, fingerprint, sha256, now
from ..video import decode_selected
from .schedule import query_schedule, plan_chunks
from .association import match_visible_tracks, validate_chunk_handoff
from .recovery import recover_recently_lost_tracks
from .lifecycle import Registry
from .export import publish


def load_images(index,first,stop):
    """One-based first inclusive / stop exclusive; preserve decoder source order."""
    return [Image.fromarray(image[:,:,::-1].copy()) for _,image in decode_selected(index,range(first-1,stop-1))]


def populate_cache(index,cfg,cache,start,end,detector,max_queries=None,image_loader=load_images):
    queries=query_schedule(index,start,end,cfg['query_interval_s'])
    selected=list(queries.items())
    if max_queries is not None:selected=selected[:max_queries]
    report=[]
    try:
        for i,q in selected:
            existing=cache.get(q)
            if existing and existing['status'] in ('success','empty'):
                report.append(dict(query_id=q['query_id'],status='cached'));continue
            image=image_loader(index,i+1,i+2)[0];attempts=[]
            for attempt in range(cfg['qwen_retries']+1):
                try:result=detector.detect(image)
                except Exception as exc:
                    # Failures are cached as failures, never as valid negatives.
                    result=dict(status='failed',detections=[],error=f'{type(exc).__name__}: {exc}')
                attempts.append(dict(result))
                result=cache.put(q,dict(result,attempts=attempts))
                if result['status'] in ('success','empty'):break
            report.append(dict(query_id=q['query_id'],status=result['status']))
            if result['status'] not in ('success','empty') and not (result['status']=='invalid' and cfg.get('invalid_qwen_policy')=='no_evidence'):
                raise RuntimeError(f"Qwen query {q['query_id']} failed; cache preserves its diagnostics")
            cache.require_query(q,cfg.get('invalid_qwen_policy','error'))
    finally:detector.close()
    return report


class Engine:
    def __init__(self,index,cfg,cache,backend,image_loader=load_images):
        self.index=index;self.cfg=cfg;self.cache=cache;self.backend=backend;self.image_loader=image_loader
    def _provider(self,detection,first,last,initial):
        images=self.image_loader(self.index,first,last+1)
        session=self.backend.session(images,first)
        try:return session.backward(detection,first,last,initial)
        finally:session.close()
    def confirm_and_correct(self,registry,session,frame,query,matches,obs,ops,events,confirmed):
        for match in matches:
            tid=match['trajectory_id'];d=match['detection']
            registry.confirm(tid,query);confirmed.add(tid)
            mask=session.prompt(tid,frame,box=d['bbox'])
            ops.append(dict(action='prompt',trajectory_id=tid,box=d['bbox'],fresh=False))
            if mask is None:obs.pop(tid,None)
            else:obs[tid]=mask
            events.append(dict(action='confirmed_and_corrected',trajectory_id=tid,detection_id=d['detection_id'],
                               score=match['score'],mask_valid=mask is not None))
    def accept_recoveries(self,registry,session,frame,query,proposals,obs,ops,events,confirmed):
        for proposal in proposals:
            tid=proposal['trajectory_id'];d=proposal['detection']
            if tid in confirmed or registry.tracks[tid]['lifecycle']!='active':raise ValueError('Recovery conflict')
            registry.confirm(tid,query);confirmed.add(tid)
            mask=session.prompt(tid,frame,box=d['bbox'],fresh=True)
            ops.append(dict(action='prompt',trajectory_id=tid,box=d['bbox'],fresh=True))
            if mask is not None:obs[tid]=mask
            else:obs.pop(tid,None)
            events.append(dict(action='recovered',trajectory_id=tid,detection_id=d['detection_id'],score=proposal['score'],mask_valid=mask is not None))
    def initialize_new_tracks(self,registry,session,frame,query,detections,conflicts,obs,ops,events):
        for d in detections:
            if d['detection_id'] in conflicts:
                events.append(dict(action='birth_deferred_visible_conflict',detection_id=d['detection_id']));continue
            tid=registry.reserve_id();mask=session.prompt(tid,frame,box=d['bbox'],fresh=True)
            ops.append(dict(action='prompt',trajectory_id=tid,box=d['bbox'],fresh=True))
            if mask is None:
                ops.append(dict(action='retire',trajectory_id=tid))
                events.append(dict(action='initialization_failed',detection_id=d['detection_id'],provisional_id=tid));continue
            registry.birth(tid,query);obs[tid]=mask
            events.append(dict(action='born',trajectory_id=tid,detection_id=d['detection_id']))
    def process_query(self,registry,session,frame,query,obs):
        result=self.cache.require_query(query,self.cfg.get('invalid_qwen_policy','error'))
        if result['status']=='invalid':
            registry.skip_query(query)
            event=dict(action='qwen_no_evidence',detector_status='invalid',error=result['error'],
                       truncated=bool(result.get('truncated')),generated_tokens=result.get('generated_tokens'))
            return [event],[],dict(query_id=query['query_id'],status='no_evidence',error=result['error'])
        eligible=set(registry.active());confirmed=set();events=[];ops=[]
        visible=match_visible_tracks(result['detections'],obs,self.cfg)
        conflicts=set(visible['conflicted_detection_ids'])
        # Reserve ambiguous visible claims instead of stealing them for recovery.
        recovery_dets=[d for d in visible['remaining'] if d['detection_id'] not in conflicts]
        recovery=recover_recently_lost_tracks(recovery_dets,registry,frame,self._provider)
        self.confirm_and_correct(registry,session,frame,query,visible['matches'],obs,ops,events,confirmed)
        self.accept_recoveries(registry,session,frame,query,recovery['accepted'],obs,ops,events,confirmed)
        remaining=recovery['remaining']+[d for d in visible['remaining'] if d['detection_id'] in conflicts]
        self.initialize_new_tracks(registry,session,frame,query,remaining,conflicts,obs,ops,events)
        events.extend(registry.finish_query(query,eligible,confirmed))
        for tid,t in registry.tracks.items():
            if t['lifecycle']=='expired':session.retire(tid);obs.pop(tid,None);ops.append(dict(action='retire',trajectory_id=tid))
        return events,ops,dict(query_id=query['query_id'],visible=visible,recovery=recovery)
    def execute_chunk(self,chunk,next_start,state,previous,queries):
        registry=Registry(self.index,self.cfg,state)
        images=self.image_loader(self.index,chunk['start']+1,chunk['stop']+1)
        session=self.backend.session(images,chunk['start']+1)
        rows=[];events=[];records={};associations=[];snapshot=None;excluded=set();replay_obs={};handoff=None
        try:
            if previous is not None:
                seed=previous['next_snapshot']
                if seed is None or seed['frame']!=chunk['start']+1:raise ValueError('Missing exact-time handoff snapshot')
                # Only time-correct seed masks and recorded operations reach SAM.
                for tid,mask in seed['masks'].items():
                    session.prompt(tid,seed['frame'],mask=mask,fresh=True)
                excluded.add(seed['frame'])
                for frame in range(chunk['start']+2,chunk['owned_start']+1):
                    obs=session.observe(frame)
                    for op in previous['replay_records'].get(str(frame),[]):
                        tid=op['trajectory_id']
                        if op['action']=='retire':session.retire(tid);obs.pop(tid,None)
                        else:
                            mask=session.prompt(tid,frame,box=op['box'],fresh=op['fresh'])
                            excluded.add(frame)
                            if mask is not None:obs[tid]=mask
                            else:obs.pop(tid,None)
                    for tid,mask in obs.items():replay_obs.setdefault(tid,{})[frame]=mask
                active=set(registry.active())
                old={}
                for row in previous['overlap_rows']:
                    if row['trajectory_id'] in active:old.setdefault(row['trajectory_id'],{})[row['source_video_frame']]=row['mask_rle']
                current={tid:h for tid,h in replay_obs.items() if tid in active}
                handoff=validate_chunk_handoff(old,current,self.index,self.cfg,excluded)
                handoff.update(action='chunk_handoff',chunk_id=chunk['id'],lost_ids=sorted(set(old)-set(current)))
                associations.append(handoff)
                if not handoff['accepted']:raise HandoffError(handoff)
                # The authoritative end registry is adopted only after causal
                # overlap replay; its future state was never supplied to SAM.
            for i in range(chunk['owned_start'],chunk['stop']):
                frame=i+1;obs={k:v for k,v in session.observe(frame).items() if k in registry.active()}
                frame_events=registry.update_visibility(obs);ops=[]
                if i in queries:
                    qe,ops,assoc=self.process_query(registry,session,frame,queries[i],obs)
                    frame_events.extend(qe);associations.append(assoc)
                committed=registry.observe(frame,obs);rows.extend(committed)
                for event in frame_events:
                    events.append(dict(event,source_video_frame=frame,source_video_pts_seconds=self.index['pts'][i],
                        event_id=f"f{frame:09d}-e{len(events):06d}",query_id=queries[i]['query_id'] if i in queries else None))
                if next_start is not None and i>=next_start:records[str(frame)]=ops
                if next_start is not None and i==next_start:
                    snapshot=dict(frame=frame,registry=deepcopy(registry.state),masks={r['trajectory_id']:r['mask_rle'] for r in committed})
            overlap_rows=[r for r in rows if next_start is not None and r['source_video_frame']>=next_start+1]
            return dict(chunk=chunk,status='complete',rows=rows,events=events,associations=associations,
                processed_frames=list(range(chunk['owned_start']+1,chunk['stop']+1)),registry=registry.state,
                next_snapshot=snapshot,replay_records=records,overlap_rows=overlap_rows,handoff=handoff)
        finally:session.close()

class HandoffError(RuntimeError):
    def __init__(self,report):self.report=report;super().__init__('Chunk identity continuity unverified; inspect handoff_failure.json')


def implementation_fingerprint():
    return fingerprint({p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')})

def _run_tracking(index,cfg,cache,backend,output,start,end,resume=False,image_loader=load_images):
    output=Path(output)
    if not resume and output.exists() and any(p.name != '.hybrid.lock' for p in output.iterdir()):raise ValueError('Output must be new/empty; use --resume explicitly')
    output.mkdir(parents=True,exist_ok=True)
    identity=dict(config=cfg,video_sha256=index['sha256'],index=fingerprint(index),start=start,end=end,implementation=implementation_fingerprint())
    fp=fingerprint(identity);checkpoint=output/'checkpoint.json'
    queries=query_schedule(index,start,end,cfg['query_interval_s'])
    # Explicit invalid-response policy; missing cache/infrastructure errors remain fatal.
    for q in queries.values():cache.require_query(q,cfg.get('invalid_qwen_policy','error'))
    committed=[];state=None;previous=None;head=None
    plan=plan_chunks(index,start,end,cfg['chunk_duration_s'],cfg['chunk_overlap_s'])
    if checkpoint.exists():
        if not resume:raise ValueError('Existing checkpoint requires --resume')
        saved=read_json(checkpoint)
        if saved['fingerprint']!=fp:raise ValueError('Resume configuration, source or implementation changed')
        plan=saved['remaining_plan'];head=saved['head']
        chain=None
        for item in saved['committed']:
            path=output/item['file']
            if sha256(path)!=item['sha256']:raise ValueError('Chunk checkpoint hash mismatch')
            part=read_json(path)
            if part['predecessor']!=chain:raise ValueError('Broken checkpoint predecessor chain')
            committed.append(part);chain=item['sha256']
        if chain!=head:raise ValueError('Checkpoint head mismatch')
        if committed:previous=committed[-1];state=previous['registry']
    elif resume and (output/'manifest.json').exists():
        if read_json(output/'manifest.json')['fingerprint']!=fp:raise ValueError('Run identity mismatch')
    write_json(output/'video_index.json',index)
    write_json(output/'manifest.json',dict(status='running',fingerprint=fp,identity=identity,updated=now()))
    if cfg.get('tracking_mode') == 'simple_tracklets':
        from .simple_tracklets import SimpleEngine
        engine=SimpleEngine(index,cfg,cache,backend,image_loader)
    elif cfg.get('tracking_mode') == 'independent_tracklets':
        if cfg['chunk_overlap_s'] != 0:raise ValueError('Independent tracklets require zero overlap')
        from .strict_tracklets import StrictEngine
        engine=StrictEngine(index,cfg,cache,backend,image_loader)
    else:
        engine=Engine(index,cfg,cache,backend,image_loader)
    try:
        while plan:
            chunk=plan[0];next_start=plan[1]['start'] if len(plan)>1 else None
            try:result=engine.execute_chunk(chunk,next_start,state,previous,queries)
            except HandoffError as exc:
                write_json(output/'handoff_failure.json',exc.report);raise
            except Exception as exc:
                if type(exc).__name__!='OutOfMemoryError':raise
                duration=index['pts'][chunk['stop']-1]-index['pts'][chunk['start']]
                shorter=max(cfg['minimum_chunk_s'],duration/2)
                if duration<=cfg['minimum_chunk_s']+1e-8:raise
                replacement=plan_chunks(index,index['pts'][chunk['start']],end,shorter,cfg['chunk_overlap_s'])
                replacement[0]['owned_start']=chunk['owned_start']
                if replacement[0]['stop']<=chunk['owned_start']:raise
                plan=replacement
                import gc;gc.collect()
                import torch;torch.cuda.empty_cache()
                write_json(output/'oom_retry.json',dict(chunk=chunk,retry_duration_s=shorter,error=str(exc)))
                continue
            result['predecessor']=head
            name=f"checkpoints/{len(committed):05d}-{chunk['id']}.json"
            write_json(output/name,result);head=sha256(output/name)
            committed.append(result);state=result['registry'];previous=result;plan=plan[1:]
            entries=[dict(file=f"checkpoints/{i:05d}-{c['chunk']['id']}.json",sha256=sha256(output/f"checkpoints/{i:05d}-{c['chunk']['id']}.json")) for i,c in enumerate(committed)]
            write_json(checkpoint,dict(fingerprint=fp,head=head,committed=entries,remaining_plan=plan))
        registry=Registry(index,cfg,state)
        summary=publish(output,index,cfg,committed,registry)
        write_json(output/'manifest.json',dict(status='complete',fingerprint=fp,identity=identity,summary=summary,updated=now()))
        return summary
    except Exception as exc:
        write_json(output/'manifest.json',dict(status='interrupted',fingerprint=fp,identity=identity,error=f'{type(exc).__name__}: {exc}',updated=now()))
        raise
    finally:backend.close()


def run_tracking(index,cfg,cache,backend,output,start,end,resume=False,image_loader=load_images):
    """One writer per run; the lock protects checkpoint and publication commits."""
    import fcntl
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    with (output/'.hybrid.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another writer owns this run directory')
        try:return _run_tracking(index,cfg,cache,backend,output,start,end,resume,image_loader)
        finally:fcntl.flock(lock,fcntl.LOCK_UN)
