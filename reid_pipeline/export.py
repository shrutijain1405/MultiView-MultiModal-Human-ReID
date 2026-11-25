from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
import math
import numpy as np
from .common import write_json,read_json
from .video import decode_selected
from .masks import decode,bbox


def validate_predictions(rows,index):
    seen=set()
    for r in rows:
        key=(r['tracklet_id'],r['source_video_frame'])
        if key in seen:raise ValueError('Duplicate track/source-frame output')
        seen.add(key);i=r['source_video_frame']-1
        if not 0<=i<index['frame_count'] or abs(r['source_video_pts_seconds']-index['pts'][i])>1e-7:raise ValueError('Frame/PTS mismatch')
        if 'casualty_id' in r:raise ValueError('Ground-truth identity leaked into predictions')
        mask=decode(r['mask_rle'])
        if mask.shape!=(index['height'],index['width']) or bbox(mask)!=r['bbox_xywh_pixels']:raise ValueError('Mask/bbox mismatch')
    return len(seen)


def save_assembly(run,assembled,index):
    run=Path(run);validate_predictions(assembled['predictions'],index)
    # Separate potentially large masks from browser-friendly prediction rows.
    compact=[];mask_by_track=defaultdict(list)
    for r in assembled['predictions']:
        r=dict(r);mask=r.pop('mask_rle');tid=r['tracklet_id'];f=r['source_video_frame']
        mask_by_track[tid].append(dict(source_video_frame=f,mask_rle=mask))
        r['mask_ref']=f'masks/{tid}.json#{f}';compact.append(r)
    for tid,records in mask_by_track.items():write_json(run/'masks'/f'{tid}.json',records)
    write_json(run/'tracklets.json',assembled['tracklets']);write_json(run/'associations.json',assembled['associations'])
    # Atomic JSONL publication follows successful validation.
    import json
    temp=run/'predictions.jsonl.pending'
    with temp.open('w') as f:
        for row in compact:f.write(json.dumps(row,separators=(',',':'))+'\n')
    temp.replace(run/'predictions.jsonl')
    write_json(run/'review.json',dict(width=index['width'],height=index['height'],pts=index['pts'],
        tracklets=assembled['tracklets'],predictions=compact,crops=[]))


def crop_jobs(rows,config,index):
    grouped=defaultdict(list);jobs=defaultdict(list)
    for row in rows:grouped[row['tracklet_id']].append(row)
    for tid,items in grouped.items():
        items.sort(key=lambda r:r['source_video_pts_seconds']);times=[r['source_video_pts_seconds'] for r in items];used=set()
        targets=np.arange(times[0],times[-1]+1e-8,1/config['crop_sampling_hz'])
        for target in targets:
            hi=min(len(times)-1,bisect_left(times,target));lo=max(0,hi-1)
            j=lo if abs(times[lo]-target)<=abs(times[hi]-target) else hi;r=items[j]
            if abs(times[j]-target)>config['crop_max_time_difference_seconds'] or r['source_video_frame'] in used:continue
            used.add(r['source_video_frame']);x,y,w,h=r['bbox_xywh_pixels'];m=config['context_margin_fraction']
            context=[max(0,math.floor(x-w*m)),max(0,math.floor(y-h*m)),min(index['width'],math.ceil(x+w*(1+m))),min(index['height'],math.ceil(y+h*(1+m)))]
            jobs[r['source_video_frame']-1].append(dict(tracklet_id=tid,source_video_frame=r['source_video_frame'],source_video_pts_seconds=times[j],
                person_xyxy=[x,y,x+w,y+h],context_xyxy=context,person_file=f'crops/{tid}/{r["source_video_frame"]:06d}.png',
                context_file=f'context/{tid}/{r["source_video_frame"]:06d}.png',mask_ref=f'masks/{tid}.json#{r["source_video_frame"]}'))
    return jobs


def export_crops(run,rows,index,config):
    import cv2
    run=Path(run);jobs=crop_jobs(rows,config,index);manifest=[]
    for i,image in decode_selected(index,jobs):
        for job in jobs[i]:
            for kind in ['person','context']:
                x1,y1,x2,y2=job[f'{kind}_xyxy'];path=run/job[f'{kind}_file'];path.parent.mkdir(parents=True,exist_ok=True)
                if not cv2.imwrite(str(path),image[y1:y2,x1:x2]):raise OSError(path)
                restored=cv2.imread(str(path))
                if not np.array_equal(restored,image[y1:y2,x1:x2]):raise ValueError('PNG crop round-trip failed')
            manifest.append(job)
    write_json(run/'crop_manifest.json',manifest)
    review=read_json(run/'review.json');review['crops']=manifest;write_json(run/'review.json',review)
    return len(manifest)
