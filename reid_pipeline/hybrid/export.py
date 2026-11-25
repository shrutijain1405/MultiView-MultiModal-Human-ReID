"""Publication compatible with existing evaluation and review utilities."""
from collections import defaultdict
from pathlib import Path
import json
from ..common import write_json
from ..export import save_assembly, export_crops
from ..video import frame_duration

def write_jsonl(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.pending')
    with tmp.open('w') as f:
        for row in rows:f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
        f.flush()
        import os;os.fsync(f.fileno())
    tmp.replace(path)

def publish(run,index,cfg,chunks,registry):
    rows=[];events=[];frames=[];associations=[];by_track=defaultdict(list)
    for chunk in chunks:
        rows.extend(chunk['rows']);events.extend(chunk['events']);frames.extend(chunk['processed_frames'])
        associations.extend(chunk['associations'])
    if len(frames)!=len(set(frames)):raise ValueError('Duplicate processed source frame')
    for row in rows:by_track[row['tracklet_id']].append(row)
    tracks=[]
    for tid,items in sorted(by_track.items()):
        items.sort(key=lambda r:r['source_video_frame'])
        observed=sum(frame_duration(index,r['source_video_frame']-1) for r in items)
        tracks.append(dict(tracklet_id=tid,trajectory_id=items[0]['trajectory_id'],
            start_frame=items[0]['source_video_frame'],end_frame=items[-1]['source_video_frame'],
            start_time=items[0]['source_video_pts_seconds'],end_time=items[-1]['source_video_pts_seconds'],
            observation_count=len(items),observed_seconds=observed,reid_eligible=observed>=cfg['minimum_reid_observed_seconds'],
            local_tracklets=[],quality_flags=[]))
    rows.sort(key=lambda r:(r['source_video_frame'],r['tracklet_id']))
    save_assembly(run,dict(predictions=rows,tracklets=tracks,associations=associations),index)
    write_json(Path(run)/'trajectories.json',registry.state)
    write_jsonl(Path(run)/'events.jsonl',events)
    write_jsonl(Path(run)/'associations.jsonl',associations)
    write_jsonl(Path(run)/'processed_frames.jsonl',[dict(source_video_frame=f,source_video_pts_seconds=index['pts'][f-1]) for f in sorted(frames)])
    # Existing evaluator reads complete chunks. Publish owned ranges only.
    for chunk in chunks:
        c=chunk['chunk']
        write_json(Path(run)/'chunks'/f"{c['id']}.json",dict(status='complete',chunk=dict(c,start=c['owned_start'])))
    if cfg['export_crops']:export_crops(run,rows,index,cfg)
    return dict(frames=len(frames),observations=len(rows),tracklets=len(tracks),trajectories=len(registry.tracks))
