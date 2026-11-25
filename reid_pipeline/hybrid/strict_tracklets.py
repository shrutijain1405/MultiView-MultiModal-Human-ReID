"""Independent, irreversible tracklets. No backward recovery or chunk handoff."""
from itertools import combinations
import numpy as np
from .lifecycle import Registry
from .association import mask_box, xyxy_iou, match_visible_tracks
from ..masks import decode, bbox


class StrictRegistry(Registry):
    def observe(self, frame, observations):
        rows=[]
        for tid,t in self.active().items():
            if tid not in observations:raise AssertionError('Lost track was not retired')
            if t['last_valid_frame'] is not None and t['last_valid_frame'] != frame-1:
                raise AssertionError('A closed/gapped identity cannot reappear')
            mask=observations[tid]
            t.update(last_valid_frame=frame,last_mask=mask,visibility='visible',history={})
            rows.append(dict(trajectory_id=tid,tracklet_id=t['tracklet_id'],source_video_frame=frame,
                source_video_pts_seconds=self.index['pts'][frame-1],bbox_xywh_pixels=bbox(decode(mask)),mask_rle=mask))
        return rows


class StrictEngine:
    def __init__(self,index,cfg,cache,backend,image_loader):
        self.index=index;self.cfg=cfg;self.cache=cache;self.backend=backend;self.image_loader=image_loader

    def close(self,registry,session,obs,tid,reason,frame,events):
        t=registry.tracks[tid]
        if t['lifecycle'] != 'active':return
        session.retire(tid);obs.pop(tid,None)
        t.update(lifecycle='closed',visibility='lost',last_mask=None,history={},closed_frame=frame,close_reason=reason)
        events.append(dict(action='closed',trajectory_id=tid,reason=reason))

    def continuous(self,a,b):
        aa=mask_box(a);bb=mask_box(b)
        area=lambda box:(box[2]-box[0])*(box[3]-box[1])
        ratio=area(bb)/area(aa)
        return (xyxy_iou(aa,bb)>=self.cfg['strict_min_box_iou'] and
            1/self.cfg['strict_max_area_ratio']<=ratio<=self.cfg['strict_max_area_ratio'])

    def reject_collisions(self,registry,session,obs,frame,events):
        masks={t:decode(m) for t,m in obs.items()};bad=set()
        for a,b in combinations(sorted(masks),2):
            inter=int(np.logical_and(masks[a],masks[b]).sum())
            small=min(int(masks[a].sum()),int(masks[b].sum()))
            union=int(np.logical_or(masks[a],masks[b]).sum())
            if (inter/union>=self.cfg['strict_duplicate_mask_iou'] or
                    inter/small>=self.cfg['strict_duplicate_containment']):
                bad.update((a,b))
                events.append(dict(action='duplicate_masks_rejected',trajectory_ids=[a,b],
                    mask_iou=inter/union,containment=inter/small))
        # Reject the whole collision group; never choose an arbitrary surviving ID.
        for tid in sorted(bad):self.close(registry,session,obs,tid,'duplicate_mask',frame,events)

    def process_query(self,registry,session,frame,query,obs,events):
        result=self.cache.require_query(query,self.cfg.get('invalid_qwen_policy','error'))
        if result['status']=='invalid':
            registry.skip_query(query)
            events.append(dict(action='qwen_no_evidence',error=result['error']))
            return dict(query_id=query['query_id'],status='no_evidence')
        eligible=set(registry.active());confirmed=set()
        visible=match_visible_tracks(result['detections'],obs,self.cfg)
        conflicts=set(visible['conflicted_detection_ids'])
        # Ambiguity is neither confirmation nor a miss; retain SAM observations.
        ambiguous=set()
        for j,did in enumerate(visible['detection_ids']):
            if did in conflicts:
                for i,tid in enumerate(visible['trajectory_ids']):
                    if visible['scores'][i][j]>=self.cfg['visible_box_iou']:
                        ambiguous.add(tid)
        for tid in sorted(ambiguous):
            events.append(dict(action='qwen_confirmation_ambiguous',trajectory_id=tid))
        for match in visible['matches']:
            tid=match['trajectory_id'];d=match['detection']
            if registry.tracks[tid]['lifecycle']!='active':continue
            before=obs[tid];mask=session.prompt(tid,frame,box=d['bbox'])
            if mask is None:
                self.close(registry,session,obs,tid,'correction_lost',frame,events);continue
            if not self.continuous(before,mask) or xyxy_iou(mask_box(mask),d['bbox'])<self.cfg['visible_box_iou']:
                self.close(registry,session,obs,tid,'correction_jump',frame,events);continue
            obs[tid]=mask;registry.confirm(tid,query);confirmed.add(tid)
            events.append(dict(action='confirmed_and_corrected',trajectory_id=tid,detection_id=d['detection_id']))
        for d in visible['remaining']:
            if d['detection_id'] in conflicts:
                events.append(dict(action='birth_deferred_visible_conflict',detection_id=d['detection_id']));continue
            tid=registry.reserve_id();mask=session.prompt(tid,frame,box=d['bbox'],fresh=True)
            if mask is None or xyxy_iou(mask_box(mask),d['bbox'])<self.cfg['visible_box_iou']:
                session.retire(tid)
                events.append(dict(action='initialization_failed',provisional_id=tid,detection_id=d['detection_id']));continue
            registry.birth(tid,query);obs[tid]=mask
            events.append(dict(action='born',trajectory_id=tid,detection_id=d['detection_id']))
        self.reject_collisions(registry,session,obs,frame,events)
        for tid in sorted(eligible-confirmed-ambiguous):
            t=registry.tracks[tid]
            if t['lifecycle']!='active':continue
            t['misses']+=1;events.append(dict(action='failed_confirmation',trajectory_id=tid,misses=t['misses']))
            if t['misses']>=self.cfg['expire_after_misses']:
                self.close(registry,session,obs,tid,'failed_confirmations',frame,events)
        registry.skip_query(query)
        return dict(query_id=query['query_id'],visible=visible)

    def execute_chunk(self,chunk,next_start,state,previous,queries):
        registry=StrictRegistry(self.index,self.cfg,state)
        if registry.active():raise ValueError('Independent chunk must not inherit active IDs')
        if chunk['start']!=chunk['owned_start']:raise ValueError('Independent chunks cannot overlap')
        images=self.image_loader(self.index,chunk['start']+1,chunk['stop']+1)
        session=self.backend.session(images,chunk['start']+1)
        rows=[];events=[];associations=[]
        try:
            for i in range(chunk['start'],chunk['stop']):
                frame=i+1;fe=[]
                obs={t:m for t,m in session.observe(frame).items() if t in registry.active()}
                for tid,t in list(registry.active().items()):
                    if tid not in obs:self.close(registry,session,obs,tid,'mask_lost',frame,fe)
                    elif t['last_mask'] is not None and not self.continuous(t['last_mask'],obs[tid]):
                        self.close(registry,session,obs,tid,'motion_jump',frame,fe)
                self.reject_collisions(registry,session,obs,frame,fe)
                if i in queries:
                    associations.append(self.process_query(registry,session,frame,queries[i],obs,fe))
                rows.extend(registry.observe(frame,obs))
                if i==chunk['stop']-1:
                    for tid in list(registry.active()):self.close(registry,session,obs,tid,'chunk_end',frame,fe)
                for event in fe:
                    events.append(dict(event,source_video_frame=frame,source_video_pts_seconds=self.index['pts'][i],
                        event_id=f'f{frame:09d}-e{len(events):06d}',query_id=queries[i]['query_id'] if i in queries else None))
            return dict(chunk=chunk,status='complete',rows=rows,events=events,associations=associations,
                processed_frames=list(range(chunk['start']+1,chunk['stop']+1)),registry=registry.state,
                handoff=None,next_snapshot=None,replay_records={},overlap_rows=[])
        finally:session.close()
