"""Backtrack new detections, never a preselected identity."""
from bisect import bisect_left
import numpy as np
from .association import temporal_evidence, assign

def recover_recently_lost_tracks(detections, registry, now_frame, provider):
    cfg=registry.cfg;index=registry.index;now=index['pts'][now_frame-1]
    candidates={}
    for tid,t in registry.active().items():
        hist=t['history']
        if t['visibility']!='lost' or not hist:continue
        last=max(map(int,hist));last_pts=index['pts'][last-1]
        if now-last_pts+cfg['evidence_span_s'] <= cfg['recovery_max_s']+1e-8:
            candidates[tid]=hist
    if not detections or not candidates:return dict(accepted=[],remaining=detections,evidence=[],backward_masks={})
    earliest=min(index['pts'][max(map(int,h))-1]-cfg['evidence_span_s'] for h in candidates.values())
    lookback=min(cfg['recovery_max_s'],max(cfg['recovery_initial_s'],now-earliest))
    start=bisect_left(index['pts'],now-lookback)+1
    tids=sorted(candidates);scores=np.zeros((len(detections),len(tids)));gates=np.zeros_like(scores,dtype=bool)
    evidence=[];backward={}
    for i,d in enumerate(detections):
        # Provider starts at the detection, steps the initial two seconds, then
        # continues to the computed bound only for reachable candidate history.
        masks=provider(d,start,now_frame,cfg['recovery_initial_s'])
        backward[d['detection_id']]=masks
        for j,tid in enumerate(tids):
            ev=temporal_evidence(masks,candidates[tid],index,cfg)
            scores[i,j]=ev['score'];gates[i,j]=ev['valid']
            evidence.append(dict(detection_id=d['detection_id'],trajectory_id=tid,lookback_s=lookback,**ev))
    pairs=assign(scores,gates,cfg['score_margin']);used={i for i,j in pairs}
    return dict(accepted=[dict(detection=detections[i],trajectory_id=tids[j],score=float(scores[i,j])) for i,j in pairs],
        remaining=[d for i,d in enumerate(detections) if i not in used],evidence=evidence,backward_masks=backward)
