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
