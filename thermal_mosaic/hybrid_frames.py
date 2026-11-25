from bisect import bisect_left
from pathlib import Path

from PIL import Image

from .tracking_video import iter_tracking_frames


class HybridFrames:
    def __init__(self, index: dict, samples: list[dict], log_path: Path, *, ffmpeg: str, threads: int):
        self._index = index
        self._samples = samples
        self._frame_ids = tuple(sample['frame_id'] for sample in samples)
        if not self._frame_ids or any(left >= right for left, right in zip(self._frame_ids, self._frame_ids[1:])):
            raise ValueError('Hybrid decoder needs a nonempty list of increasing frame IDs.')
        self._log_path = log_path
        self._ffmpeg = ffmpeg
        self._threads = threads
        self._iterator = None
        self._offset = 0
        self._buffer = {}
        self._entered = False

    def __enter__(self):
        if self._entered:
            raise RuntimeError('Open a new hybrid decoder for each pass.')
        self._entered = True
        self._iterator = iter_tracking_frames(self._index, self._samples, self._log_path,
                                              self._ffmpeg, self._threads)
        return self

    def __exit__(self, exc_type, exc, traceback):
        iterator, self._iterator = self._iterator, None
        self._buffer.clear()
        try:
            if exc_type is None:
                for _ in iterator:
                    pass
        finally:
            iterator.close()

    def __call__(self, legacy_index, first, stop):
        if self._iterator is None:
            raise RuntimeError('The hybrid decoder must be open before requesting frames.')
        if legacy_index['path'] != self._index['video_path'] or any(
                legacy_index[key] != self._index[key] for key in ('frame_count', 'width', 'height')):
            raise ValueError('The hybrid frame request refers to a different video index.')
        if type(first) is not int or type(stop) is not int or not 1 <= first < stop <= self._index['frame_count'] + 1:
            raise ValueError('Hybrid frame requests use one-based, inclusive-first, exclusive-stop bounds.')
        begin = bisect_left(self._frame_ids, first)
        end = bisect_left(self._frame_ids, stop)
        if end - begin != stop - first:
            raise ValueError(f'Hybrid frame request [{first}, {stop}) includes frames outside its decode plan.')
        if any(frame not in self._buffer for frame in self._frame_ids[begin:min(end, self._offset)]):
            raise ValueError(f'Hybrid frame request [{first}, {stop}) goes back beyond the replay buffer.')
        self._buffer = {frame: image for frame, image in self._buffer.items() if frame >= first}
        while self._offset < end:
            frame, bgr = next(self._iterator)
            if frame['frame_id'] != self._frame_ids[self._offset]:
                raise ValueError('The hybrid decoder returned an unexpected frame ID.')
            self._offset += 1
            if frame['frame_id'] >= first:
                self._buffer[frame['frame_id']] = Image.fromarray(bgr[:, :, ::-1])
        return [self._buffer[frame] for frame in range(first, stop)]
