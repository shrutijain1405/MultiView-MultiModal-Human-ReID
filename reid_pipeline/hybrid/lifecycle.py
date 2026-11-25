"""Serializable identity state, independent of backend object lifetimes."""
from copy import deepcopy
from ..masks import bbox, decode
from ..video import frame_duration
from .association import mask_box, xyxy_iou

class Registry:
    def __init__(self,index,cfg,state=None):
        self.index=index; self.cfg=cfg
        self.state=deepcopy(state) if state else dict(tracks={},next_trajectory=1,next_tracklet=1,applied_queries=[])
    @property
    def tracks(self): return self.state['tracks']
    def active(self): return {k:v for k,v in self.tracks.items() if v['lifecycle']=='active'}
    def allocate_tracklet(self):
        n=self.state['next_tracklet'];self.state['next_tracklet']+=1;return f'track_{n:05d}'
    def reserve_id(self):
        n=self.state['next_trajectory'];self.state['next_trajectory']+=1;return f'trajectory_{n:05d}'
    def birth(self,tid,query):
        self.tracks[tid]=dict(trajectory_id=tid,tracklet_id=self.allocate_tracklet(),visibility='lost',lifecycle='active',
            last_valid_frame=None,last_confirmed_frame=query['source_video_frame'],last_confirmed_query=query['query_id'],
            misses=0,history={},last_mask=None)
    def confirm(self,tid,query):
        t=self.tracks[tid]
        if t['lifecycle']!='active': raise ValueError('Cannot confirm expired identity')
        t.update(misses=0,last_confirmed_frame=query['source_video_frame'],last_confirmed_query=query['query_id'])
    def update_visibility(self,observations):
        events=[]
        for tid,t in self.active().items():
            visible=tid in observations
            if t['visibility']=='visible' and not visible: events.append(dict(action='lost',trajectory_id=tid))
            t['visibility']='visible' if visible else 'lost'
        return events
    def finish_query(self,query,eligible,confirmed):
        if query['query_id'] in self.state['applied_queries']: raise ValueError('Query applied twice')
        events=[]
        for tid in eligible:
            t=self.tracks[tid]
            if tid in confirmed: continue
            t['misses']+=1
            events.append(dict(action='failed_confirmation',trajectory_id=tid,misses=t['misses']))
            if t['misses']>=self.cfg['expire_after_misses']:
                t['lifecycle']='expired';t['visibility']='lost'
                events.append(dict(action='expired',trajectory_id=tid))
        self.state['applied_queries'].append(query['query_id'])
        return events
    def skip_query(self,query):
        """Consume an invalid detector response exactly once, without evidence."""
        if query['query_id'] in self.state['applied_queries']: raise ValueError('Query applied twice')
        self.state['applied_queries'].append(query['query_id'])
    def observe(self,frame,observations):
        """Commit final valid masks; gap uses missing time, not time between samples."""
        pts=self.index['pts'][frame-1]; rows=[]
        for tid,t in self.active().items():
            mask=observations.get(tid)
            if mask is None: t['visibility']='lost';continue
            prev=t['last_valid_frame']
            if prev is not None:
                missing=pts-self.index['pts'][prev-1]-frame_duration(self.index,prev-1)
                if missing>self.cfg['tracklet_split_gap_s']+1e-8:t['tracklet_id']=self.allocate_tracklet()
            reliable=(pts-self.index['pts'][t['last_confirmed_frame']-1] <= self.cfg['query_interval_s']+1e-8)
            if reliable and t['last_mask'] is not None and frame!=t['last_confirmed_frame']:
                a=mask_box(t['last_mask']);b=mask_box(mask)
                area=lambda b:(b[2]-b[0])*(b[3]-b[1])
                ratio=area(b)/area(a)
                reliable=xyxy_iou(a,b)>=self.cfg['reliable_history_box_iou'] and 1/self.cfg['reliable_history_max_area_ratio']<=ratio<=self.cfg['reliable_history_max_area_ratio']
            if reliable:t['history'][str(frame)]=mask
            t.update(last_valid_frame=frame,last_mask=mask,visibility='visible')
            rows.append(dict(trajectory_id=tid,tracklet_id=t['tracklet_id'],source_video_frame=frame,
                source_video_pts_seconds=pts,bbox_xywh_pixels=bbox(decode(mask)),mask_rle=mask))
        cutoff=pts-self.cfg['recovery_max_s']-self.cfg['evidence_span_s']-self.cfg['chunk_overlap_s']
        for t in self.tracks.values():
            t['history']={f:m for f,m in t['history'].items() if self.index['pts'][int(f)-1]>=cutoff}
        return rows
