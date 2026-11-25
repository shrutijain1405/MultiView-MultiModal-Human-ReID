from bisect import bisect_left
import hashlib
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw

from .io import extract_samples


PALETTE = ('#ffd166', '#62e6a5', '#71c9ff', '#ff8da6', '#ddacff', '#ffaf7a')


def _sample_frames(frames, limit=8):
    if len(frames) <= limit:
        return frames
    times = [frame['timestamp_seconds'] for frame in frames]
    first, last = times[0], times[-1]
    positions = []
    for i in range(limit):
        target = first + (last - first) * i / (limit - 1)
        after = min(bisect_left(times, target), len(times) - 1)
        before = max(after - 1, 0)
        nearest = min((before, after), key=lambda position: abs(times[position] - target))
        if not positions or positions[-1] != nearest:
            positions.append(nearest)
    return [frames[position] for position in positions]


def _color(box):
    identifier = str(box.get('tracklet_id') or box['id'])
    return PALETTE[hashlib.sha256(identifier.encode()).digest()[0] % len(PALETTE)]


def _render_sample(source, destination, boxes):
    with Image.open(source) as original:
        image = original.convert('RGB')
    width, height = image.size
    image.thumbnail((960, 720), getattr(Image, 'Resampling', Image).LANCZOS)
    scale_x, scale_y = image.width / width, image.height / height
    draw = ImageDraw.Draw(image)
    for number, box in enumerate(boxes, 1):
        x, y, w, h = box['xywh']
        left, top = round(max(x, 0) * scale_x), round(max(y, 0) * scale_y)
        right = min(image.width - 1, round((x + w) * scale_x))
        bottom = min(image.height - 1, round((y + h) * scale_y))
        if left > right or top > bottom:
            continue
        color = _color(box)
        draw.rectangle((left, top, right, bottom), outline='#1b1f23', width=4)
        draw.rectangle((left, top, right, bottom), outline=color, width=2)
        label = str(number)
        label_width = 7 * len(label) + 6
        label_x = max(0, min(left, image.width - label_width))
        label_y = max(0, top - 16)
        draw.rectangle((label_x, label_y, label_x + label_width, label_y + 15), fill=color)
        draw.text((label_x + 3, label_y + 2), label, fill='#111111')
    image.save(destination)


def _box_rows(boxes):
    if not boxes:
        return '<p class="details">No observations in this frame.</p>'
    rows = []
    for number, box in enumerate(boxes, 1):
        tracklet = box.get('tracklet_id') or box['id']
        source_id = box['id']
        bbox = ', '.join(f'{value:.1f}' for value in box['xywh'])
        rows.append(
            f'<tr><td><span class="key" style="background:{_color(box)}">{number}</span></td>'
            f'<td>{escape(str(tracklet))}</td><td>{escape(str(source_id))}</td><td>{bbox}</td></tr>'
        )
    return (
        '<details class="details"><summary>Box coordinates and IDs</summary><div class="scroll">'
        '<table><thead><tr><th>Box</th><th>Tracklet</th><th>Source ID</th>'
        '<th>Native x, y, w, h</th></tr></thead><tbody>'
        + ''.join(rows) + '</tbody></table></div></details>'
    )


def write_tracklet_review(index, observations, audit, directory, *, ffmpeg='ffmpeg', threads=2):
    frames = index['frames']
    if not frames:
        raise ValueError('A tracklet review requires at least one indexed frame.')
    if isinstance(observations, dict):
        observations = observations['frames']
    boxes_by_frame = {frame['frame_id']: frame['boxes'] for frame in observations}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    originals = directory / 'original'
    rendered = directory / 'samples'
    rendered.mkdir()
    selected = _sample_frames(frames)
    extract_samples(index, {'samples': selected}, originals, ffmpeg, threads)
    cards = []
    for frame in selected:
        fid = frame['frame_id']
        name = f'frame_{fid:06d}.png'
        boxes = boxes_by_frame.get(fid, [])
        _render_sample(originals / name, rendered / name, boxes)
        timestamp = frame['timestamp_seconds']
        cards.append(
            f'<figure><img loading="lazy" src="samples/{name}" alt="Frame {fid} with {len(boxes)} boxes">'
            f'<figcaption><strong>Frame {fid:,}</strong><span>PTS {timestamp:.6f} s · {len(boxes)} boxes</span>'
            f'<a href="original/{name}">Original</a></figcaption>{_box_rows(boxes)}</figure>'
        )

    covered = audit['frames_with_boxes']
    metrics = (
        ('Input observations', f"{audit['input_rows']:,}"),
        ('Retained observations', f"{audit['retained_rows']:,}"),
        ('Outside the indexed video', f"{audit['excluded_rows']:,}"),
        ('Tracklets', f"{audit['retained_tracklet_count']:,}"),
        ('Source IDs', f"{audit['retained_id_count']:,}"),
        ('Frames with boxes', f'{covered:,} / {len(frames):,}'),
    )
    stats = ''.join(f'<div><dt>{label}</dt><dd>{value}</dd></div>' for label, value in metrics)
    page = directory / 'review.html'
    page.write_text(
        '<!doctype html>\n<html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Tracklet review</title><style>'
        ':root{color-scheme:dark;line-height:1.5;font-family:system-ui,sans-serif;background:#111516;color:#edf1eb}'
        'body{margin:0}main{max-width:1160px;margin:auto;padding:clamp(18px,4vw,50px)}'
        'h1{font-size:clamp(29px,4vw,42px);letter-spacing:-.035em;margin:0 0 5px}'
        'p{color:#aab8af;margin:0 0 18px}a{color:#a9e6c5}dl{display:grid;grid-template-columns:'
        'repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:23px 0 18px}dl div{background:#1b2422;border:'
        '1px solid #33443e;padding:12px 14px;border-radius:10px}dt{font-size:13px;color:#bac9c1}dd{margin:'
        '3px 0 0;font-size:22px;font-weight:650;font-variant-numeric:tabular-nums}section{display:grid;'
        'grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr));gap:18px}figure{margin:0;'
        'background:#1b2422;border:1px solid #33443e;border-radius:10px;overflow:hidden}img{display:block;'
        'width:100%;aspect-ratio:auto}figcaption{display:flex;align-items:center;gap:10px;flex-wrap:wrap;'
        'padding:11px 13px;font-size:14px}figcaption span{color:#bac9c1}figcaption a{margin-left:auto}'
        '.details{padding:0 13px 12px;margin:0;font-size:13px}summary{cursor:pointer}.scroll{overflow:auto}'
        'table{border-collapse:collapse;width:100%;margin-top:6px}th,td{border-bottom:1px solid #33443e;'
        'padding:6px;text-align:left;overflow-wrap:anywhere}th{color:#bac9c1}.key{display:inline-block;'
        'border-radius:3px;color:#121719;padding:0 4px;font-weight:700}'
        '</style><main><h1>Tracklet review</h1>'
        f'<p>{len(frames):,} indexed frames · {index["width"]} × {index["height"]} pixels</p>'
        f'<dl>{stats}</dl><p>{covered / len(frames):.1%} of frames have boxes. The samples span the video time range; '
        'boxes use the indexed presentation timestamps.</p>'
        f'<section aria-label="Sample frames">{"".join(cards)}</section></main></html>\n',
        encoding='utf-8',
    )
    return page
