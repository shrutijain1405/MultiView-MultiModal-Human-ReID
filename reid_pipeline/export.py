from collections import defaultdict
from pathlib import Path
from .common import write_json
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
