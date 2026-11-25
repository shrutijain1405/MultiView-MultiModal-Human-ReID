"""All internal indices are zero based; serialized source frames are one based."""
from bisect import bisect_left
import math

def validate_index(index):
    pts = index['pts']
    if not pts or len(pts) != index['frame_count'] or any(not math.isfinite(t) for t in pts):
        raise ValueError('Invalid timestamp index')
    if any(b <= a for a, b in zip(pts, pts[1:])) or index['duration'] <= pts[-1]:
        raise ValueError('Non-monotonic source timestamps')

def query_schedule(index, start, end, interval=5.0):
    validate_index(index)
    if not math.isfinite(start) or not start < end <= index['duration'] + 1e-8 or interval <= 0:
        raise ValueError('Invalid query interval')
    pts = index['pts']; result = {}; origin = pts[0]
    # Schedule over the whole video first so query IDs do not depend on chunks.
    for n in range(max(0, math.ceil((index['duration'] - origin) / interval))):
        target = origin + n * interval; i = bisect_left(pts, target)
        if i >= len(pts) or not start <= pts[i] < end: continue
        if i in result: result[i]['targets_s'].append(target); continue
        result[i] = dict(query_id=f'q-f{i+1:09d}', source_video_frame=i+1,
                         source_video_pts_seconds=pts[i], targets_s=[target], bootstrap=False)
    first = bisect_left(pts, start)
    if first >= len(pts) or pts[first] >= end: raise ValueError('Empty interval')
    if first not in result:
        result[first] = dict(query_id=f'bootstrap-f{first+1:09d}', source_video_frame=first+1,
                            source_video_pts_seconds=pts[first], targets_s=[start], bootstrap=True)
    return dict(sorted(result.items()))

def plan_chunks(index, start, end, duration=20.0, overlap=2.0):
    validate_index(index)
    if not 0 <= overlap < duration or not math.isfinite(start) or not start < end <= index['duration'] + 1e-8:
        raise ValueError('Invalid chunk interval')
    pts = index['pts']; lo = bisect_left(pts, start); final = bisect_left(pts, end); owned = lo
    if lo >= final: raise ValueError('Empty interval')
    if overlap == 0:
        chunks=[]
        # Wall-clock boundaries prevent VFR rounding from shifting query anchors.
        for n in range(1, math.ceil((end-start)/duration)+1):
            hi=min(final,bisect_left(pts,min(end,start+n*duration)))
            if hi>lo:
                chunks.append(dict(id=f'f{lo+1:06d}-{hi:06d}',start=lo,stop=hi,owned_start=lo))
                lo=hi
        return chunks
    chunks = []
    while lo < final:
        hi = min(final, bisect_left(pts, pts[lo] + duration))
        if hi <= owned: raise ValueError('Chunk adds no owned frames; increase duration')
        chunks.append(dict(id=f'f{lo+1:06d}-{hi:06d}', start=lo, stop=hi, owned_start=owned))
        if hi == final: break
        nxt = bisect_left(pts, pts[lo] + duration - overlap)
        if not lo < nxt < hi: raise ValueError('No shared frames for chunk overlap')
        owned = hi; lo = nxt
    return chunks
