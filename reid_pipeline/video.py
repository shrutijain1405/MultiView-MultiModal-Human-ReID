"""Presentation-frame indexing and lossless sequential decoding; never time * FPS."""
from bisect import bisect_left
from pathlib import Path
import json
import subprocess
from .common import sha256, write_json


def index_video(path):
    path = Path(path).resolve()
    raw = subprocess.check_output(['ffprobe', '-v', 'error', '-threads', '2', '-select_streams', 'v:0',
        '-show_frames', '-show_streams', '-show_format', '-show_entries',
        'frame=best_effort_timestamp_time:stream=width,height:format=duration', '-of', 'json', str(path)])
    d = json.loads(raw); pts = [float(f['best_effort_timestamp_time']) for f in d['frames']]
    if not pts or any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError('Missing or non-monotonic source presentation timestamps')
    return dict(path=str(path),sha256=sha256(path),width=d['streams'][0]['width'],height=d['streams'][0]['height'],
        pts=pts,duration=float(d['format']['duration']),frame_count=len(pts),frame_number_base=1)


def plan_chunks(index, start, end, seconds, overlap):
    if not 0 < overlap < seconds: raise ValueError('Invalid chunk/overlap')
    end = min(end, index['duration']); pts = index['pts']
    first = bisect_left(pts, start); stop = bisect_left(pts, end)
    if first >= stop: raise ValueError('Empty requested video interval')
    chunks = []; lo = first
    while lo < stop:
        hi = min(stop, max(lo + 1, bisect_left(pts, pts[lo] + seconds)))
        chunks.append(dict(id=f'f{lo+1:06d}-{hi:06d}', start=lo, stop=hi))
        if hi == stop: break
        lo = max(lo + 1, bisect_left(pts, pts[hi - 1] - overlap))
    return chunks


def frame_duration(index, i):
    pts = index['pts']
    return (pts[i+1] if i+1 < len(pts) else index['duration']) - pts[i]


def decode_selected(index, indices):
    import cv2
    wanted = set(indices)
    if not wanted: return
    if min(wanted) < 0 or max(wanted) >= index['frame_count']: raise ValueError('Frame outside source')
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(index['path'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]); found = set()
    try:
        for i in range(max(wanted)+1):
            ok, image = cap.read()
            if not ok: raise RuntimeError(f'Decoding stopped before source frame {i+1}')
            if i in wanted:
                if image.shape[:2] != (index['height'], index['width']): raise ValueError('Resolution changed')
                found.add(i); yield i, image
    finally:
        cap.release()
    if found != wanted: raise RuntimeError('Not all requested source frames decoded')


def stage_chunk(index, chunk, directory):
    import cv2
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
    mapping = []
    for i, image in decode_selected(index, range(chunk['start'], chunk['stop'])):
        local = i-chunk['start']; target = directory/f'{local:06d}.png'
        if not cv2.imwrite(str(target), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]): raise OSError(target)
        mapping.append(dict(local_frame=local,source_video_frame=i+1,source_video_pts_seconds=index['pts'][i]))
    return mapping
