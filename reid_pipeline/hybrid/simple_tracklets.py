"""Independent chunks with Qwen association and SAM-managed mask updates."""
from .association import match_visible_tracks
from .lifecycle import Registry


class SimpleEngine:
    def __init__(self, index, cfg, cache, backend, image_loader):
        self.index = index
        self.cfg = cfg
        self.cache = cache
        self.backend = backend
        self.image_loader = image_loader

    def close(self, registry, session, obs, tid, reason, frame, events):
        track = registry.tracks[tid]
        if track['lifecycle'] != 'active':
            return
        session.retire(tid)
        obs.pop(tid, None)
        track.update(lifecycle='closed', visibility='lost', last_mask=None, history={},
                     closed_frame=frame, close_reason=reason)
        events.append(dict(action='closed', trajectory_id=tid, reason=reason))

    def process_query(self,registry,session,frame,query,obs,events):
        result=self.cache.require_query(query,self.cfg.get('invalid_qwen_policy','error'))
        if result['status']=='invalid':
            registry.skip_query(query)
            events.append(dict(action='qwen_no_evidence',error=result['error']))
            return dict(query_id=query['query_id'],status='no_evidence')
        visible=match_visible_tracks(result['detections'],obs,self.cfg)
        conflicts=set(visible['conflicted_detection_ids']);ambiguous=set()
        for j,did in enumerate(visible['detection_ids']):
            if did in conflicts:
                for i,tid in enumerate(visible['trajectory_ids']):
                    if visible['scores'][i][j]>=self.cfg['visible_box_iou']:ambiguous.add(tid)
        matched={m['trajectory_id'] for m in visible['matches']}
        for tid in sorted(ambiguous-matched):
            events.append(dict(action='qwen_confirmation_ambiguous',trajectory_id=tid))
        for tid in sorted(set(registry.active())-matched-ambiguous):
            t=registry.tracks[tid];t['misses']+=1
            events.append(dict(action='failed_confirmation',trajectory_id=tid,misses=t['misses']))
            if t['misses']>=self.cfg['expire_after_misses']:
                self.close(registry,session,obs,tid,'failed_confirmations',frame,events)
        prompts={m['trajectory_id']:m['detection']['bbox'] for m in visible['matches']}
        newborn={}
        for d in visible['remaining']:
            if d['detection_id'] in conflicts:
                events.append(dict(action='birth_deferred_visible_conflict',detection_id=d['detection_id']))
                continue
            tid=registry.reserve_id();prompts[tid]=d['bbox'];newborn[tid]=d
        if prompts:
            # Add every prompt first, then update all objects together once.
            updated=session.prompt_many(frame,prompts)
            obs.clear();obs.update(updated)
            for tid in list(registry.active()):
                if tid not in obs:self.close(registry,session,obs,tid,'mask_lost',frame,events)
            for m in visible['matches']:
                tid=m['trajectory_id']
                if tid in registry.active():
                    registry.confirm(tid,query)
                    events.append(dict(action='confirmed_and_corrected',trajectory_id=tid,detection_id=m['detection']['detection_id']))
            for tid,d in newborn.items():
                if tid in obs:
                    registry.birth(tid,query)
                    events.append(dict(action='born',trajectory_id=tid,detection_id=d['detection_id']))
                else:
                    session.retire(tid)
                    events.append(dict(action='initialization_failed',provisional_id=tid,detection_id=d['detection_id']))
        registry.skip_query(query)
        return dict(query_id=query['query_id'],visible=visible)

    def execute_chunk(self,chunk,state,queries):
        registry=Registry(self.index,state)
        if registry.active():raise ValueError('Independent chunk must not inherit active IDs')
        if chunk['start']!=chunk['owned_start']:raise ValueError('Independent chunks cannot overlap')
        images=self.image_loader(self.index,chunk['start']+1,chunk['stop']+1)
        session=self.backend.session(images,chunk['start']+1)
        rows=[];events=[];associations=[]
        try:
            for i in range(chunk['start'],chunk['stop']):
                frame=i+1;fe=[]
                obs={t:m for t,m in session.observe(frame).items() if t in registry.active()}
                for tid in list(registry.active()):
                    if tid not in obs:self.close(registry,session,obs,tid,'mask_lost',frame,fe)
                if i in queries:
                    associations.append(self.process_query(registry,session,frame,queries[i],obs,fe))
                rows.extend(registry.observe(frame,obs))
                if i==chunk['stop']-1:
                    for tid in list(registry.active()):self.close(registry,session,obs,tid,'chunk_end',frame,fe)
                for event in fe:
                    events.append(dict(event,source_video_frame=frame,source_video_pts_seconds=self.index['pts'][i],
                        event_id=f'f{frame:09d}-e{len(events):06d}',query_id=queries[i]['query_id'] if i in queries else None))
            return dict(chunk=chunk,status='complete',rows=rows,events=events,associations=associations,
                processed_frames=list(range(chunk['start']+1,chunk['stop']+1)),registry=registry.state)
        finally:session.close()
