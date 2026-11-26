"""Serializable identity state, independent of backend object lifetimes."""
from copy import deepcopy
from ..masks import bbox, decode

class Registry:
    def __init__(self,index,state=None):
        self.index=index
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
    def skip_query(self,query):
        if query['query_id'] in self.state['applied_queries']: raise ValueError('Query applied twice')
        self.state['applied_queries'].append(query['query_id'])

    def observe(self, frame, observations):
        rows = []
        for tid, track in self.active().items():
            if tid not in observations:
                raise AssertionError('Lost track was not retired')
            if track['last_valid_frame'] is not None and track['last_valid_frame'] != frame - 1:
                raise AssertionError('A closed/gapped identity cannot reappear')
            mask = observations[tid]
            track.update(last_valid_frame=frame, last_mask=mask, visibility='visible', history={})
            rows.append(dict(trajectory_id=tid, tracklet_id=track['tracklet_id'], source_video_frame=frame,
                             source_video_pts_seconds=self.index['pts'][frame - 1],
                             bbox_xywh_pixels=bbox(decode(mask)), mask_rle=mask))
        return rows
