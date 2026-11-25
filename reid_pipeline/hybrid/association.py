"""Conservative one-to-one association with explicit unmatched choices."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from ..masks import iou as mask_iou, bbox, decode

def xyxy_iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - ix*iy
    return ix*iy/union if union > 0 else 0.

def mask_box(rle):
    x,y,w,h = bbox(decode(rle)); return [x,y,x+w,y+h]

def assign(scores, eligible, margin):
    scores = np.asarray(scores, dtype=float); eligible = np.asarray(eligible, dtype=bool)
    if scores.shape != eligible.shape or scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError('Invalid score matrix')
    nr, nc = scores.shape
    if not nr or not nc: return []
    valid = eligible.copy()
    # Original eligible matrix remains fixed while ambiguity is tested.
    for i,j in zip(*np.where(eligible)):
        row = [scores[i,k] for k in range(nc) if k != j and eligible[i,k]]
        col = [scores[k,j] for k in range(nr) if k != i and eligible[k,j]]
        if scores[i,j] - max(row + col, default=0.) < margin - 1e-9: valid[i,j] = False
    cost = np.zeros((nr, nc+nr))
    cost[:,:nc] = np.where(valid, -(nr+1+scores), 1e6)
    ri,ci = linear_sum_assignment(cost)
    return [(int(i),int(j)) for i,j in zip(ri,ci) if j < nc and valid[i,j]]

def match_visible_tracks(detections, observations, cfg):
    tids = sorted(observations)
    scores = np.zeros((len(tids), len(detections)))
    for i,tid in enumerate(tids):
        for j,d in enumerate(detections): scores[i,j] = xyxy_iou(mask_box(observations[tid]), d['bbox'])
    eligible = scores >= cfg['visible_box_iou']
    pairs = assign(scores, eligible, cfg['score_margin'])
    used = {j for _,j in pairs}
    return dict(matches=[dict(trajectory_id=tids[i], detection=detections[j], score=float(scores[i,j])) for i,j in pairs],
        remaining=[d for j,d in enumerate(detections) if j not in used],
        conflicted_detection_ids=[d['detection_id'] for j,d in enumerate(detections) if j not in used and eligible[:,j].any()],
        trajectory_ids=tids, detection_ids=[d['detection_id'] for d in detections], scores=scores.tolist())

def temporal_evidence(a, b, index, cfg, excluded=()):
    shared = sorted(set(map(int,a)) & set(map(int,b)) - set(excluded))
    # Map keys to integers so JSON checkpoint round-trips preserve behavior.
    a = {int(k):v for k,v in a.items()}; b = {int(k):v for k,v in b.items()}
    overlaps = [mask_iou(a[f],b[f]) for f in shared]
    span = index['pts'][shared[-1]-1]-index['pts'][shared[0]-1] if shared else 0.
    median = float(np.median(overlaps)) if overlaps else 0.
    agreement = sum(x >= cfg['agreement_iou'] for x in overlaps)/len(overlaps) if overlaps else 0.
    valid = len(shared) >= cfg['min_shared_frames'] and span + 1e-8 >= cfg['evidence_span_s'] and median >= cfg['median_mask_iou'] and agreement >= cfg['agreement_fraction']
    return dict(valid=bool(valid), score=median, agreement=agreement, span_s=span, frames=shared, ious=overlaps)

def validate_chunk_handoff(previous, current, index, cfg, excluded=()):
    left = sorted(previous); right = sorted(current)
    scores = np.zeros((len(left),len(right))); gates = np.zeros_like(scores,dtype=bool); evidence = []
    for i,a in enumerate(left):
        for j,b in enumerate(right):
            ev = temporal_evidence(previous[a],current[b],index,cfg,excluded)
            scores[i,j] = ev['score']; gates[i,j] = ev['valid']
            evidence.append(dict(previous_id=a,current_id=b,**ev))
    pairs = assign(scores,gates,cfg['score_margin'])
    accepted = {(left[i],right[j]) for i,j in pairs}
    expected = set(left) & set(right)
    failed = sorted(t for t in expected if (t,t) not in accepted)
    return dict(accepted=not failed, unverified_ids=failed, pairs=sorted(accepted), evidence=evidence,
                excluded_frames=sorted(excluded))
