from __future__ import annotations

from collections import Counter
from html import escape
import json
import math
from numbers import Real
import os
from pathlib import Path
from statistics import median
from urllib.parse import quote


STATUS = {
    'fixed': ('Fixed keyframes', '#67ddb0'),
    'accepted': ('Newly localized', '#85baff'),
    'rejected': ('Rejected', '#ff9e86'),
    'unattempted': ('Unattempted', '#a4aebd'),
}
SVG_FONT = 'system-ui, sans-serif'


def _number(value):
    if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _format(value, spec='.3g'):
    number = _number(value)
    return format(number, spec) if number is not None else 'unavailable'


def _positions(index, records):
    timeline = {}
    previous = -math.inf
    for position, frame in enumerate(index['frames'], 1):
        frame_id = frame.get('frame_id')
        timestamp = _number(frame.get('timestamp_seconds'))
        if type(frame_id) is not int or frame_id != position or timestamp is None or timestamp <= previous:
            raise ValueError('The localization review needs contiguous one-based frame IDs and increasing source PTS.')
        timeline[frame_id] = timestamp
        previous = timestamp
    if not timeline or index.get('frame_count', len(timeline)) != len(timeline):
        raise ValueError('The localization review needs a nonempty complete frame index.')

    by_frame = {}
    for record in records:
        frame_id = record.get('frame_id')
        if type(frame_id) is not int or frame_id not in timeline or frame_id in by_frame:
            raise ValueError('Localization records must have distinct frame IDs in the source index.')
        if record.get('status') not in STATUS:
            raise ValueError(f'Unsupported localization status for frame {frame_id}.')
        if 'timestamp_seconds' in record and record['timestamp_seconds'] != timeline[frame_id]:
            raise ValueError(f'Localization timestamp disagrees with the source index for frame {frame_id}.')
        by_frame[frame_id] = record
    return timeline, {
        frame_id: by_frame.get(frame_id, {'frame_id': frame_id, 'status': 'unattempted'})
        for frame_id in timeline
    }


def _write_svg(path, width, height, body, label):
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(label, quote=True)}" '
        f'font-family="{SVG_FONT}">'
        '<rect width="100%" height="100%" rx="12" fill="#111b25"/>'
        + ''.join(body) + '</svg>\n', encoding='utf-8',
    )


def _timeline(path, timeline, by_frame):
    width, height, left, right = 1160, 188, 162, 20
    plot_width = width - left - right
    bins = 480
    first = next(iter(timeline.values()))
    span = next(reversed(timeline.values())) - first
    counts = [Counter() for _ in range(bins)]
    for frame_id, timestamp in timeline.items():
        column = min(bins - 1, int((timestamp - first) / span * bins)) if span else 0
        counts[column][by_frame[frame_id]['status']] += 1
    body = []
    for tick in range(6):
        offset = tick / 5
        xx = left + plot_width * offset
        body.append(f'<path d="M {xx:.2f},15 V 139" stroke="#334154"/>'
                    f'<text x="{xx:.2f}" y="160" fill="#bbcad9" font-size="11" '
                    f'text-anchor="middle">{span * offset:.2f}</text>')
    for lane, (key, (name, color)) in enumerate(STATUS.items()):
        yy = 22 + 30 * lane
        body.append(f'<text x="14" y="{yy + 13}" fill="{color}" font-size="13">{name}</text>'
                    f'<rect x="{left}" y="{yy}" width="{plot_width}" height="18" fill="#202d3a"/>')
        step = plot_width / bins
        for column, count in enumerate(counts):
            if count[key] == 0:
                continue
            share = count[key] / count.total()
            hh = 3 + share * 15
            body.append(f'<rect x="{left + column * step:.2f}" y="{yy + 18 - hh:.2f}" '
                        f'width="{step + .05:.2f}" height="{hh:.2f}" fill="{color}">'
                        f'<title>{name}: {count[key]} of {count.total()} frames in this time bin.</title></rect>')
    body.append(f'<text x="{(left + width - right) / 2}" y="179" fill="#bbcad9" font-size="12" '
                'text-anchor="middle">Elapsed video time (seconds)</text>')
    _write_svg(path, width, height, body, 'Localization status over video time')


def _coords(row, field, size):
    values = row.get(field)
    if not isinstance(values, (list, tuple)) or len(values) != size:
        return None
    converted = tuple(_number(value) for value in values)
    return converted if all(value is not None and abs(value) < 1e100 for value in converted) else None


def _sample(rows, limit):
    if len(rows) <= limit:
        return rows
    return [rows[round(i * (len(rows) - 1) / (limit - 1))] for i in range(limit)]


def _scatter(path, by_frame):
    rows = [row for row in by_frame.values() if row['status'] in ('fixed', 'accepted')]
    map_rows = [(row, _coords(row, 'map_xy', 2)) for row in rows]
    map_rows = [(row, coordinates) for row, coordinates in map_rows if coordinates is not None]
    world_rows = [(row, _coords(row, 'camera_center', 3)) for row in rows]
    world_rows = [(row, coordinates) for row, coordinates in world_rows if coordinates is not None]
    if map_rows and len(map_rows) == len(rows):
        rows = map_rows
        panels = [(0, 1, 'Map coordinates')]
        upward_y = False
        unit = 'map raster coordinates'
        title = 'Image centers projected onto the saved plane'
    elif world_rows:
        rows = world_rows
        panels = [(0, 1, 'World X / Y'), (0, 2, 'World X / Z'), (1, 2, 'World Y / Z')]
        upward_y = True
        unit = 'relative reconstruction units'
        title = 'Camera centers in the reconstruction'
    else:
        return None

    axes = tuple(zip(*(coordinates for _, coordinates in rows)))
    mid = [(min(axis) + max(axis)) / 2 for axis in axes]
    extent = max(max(axis) - min(axis) for axis in axes)
    span = max(extent, 1e-150) if extent else 1.
    panel_side, margin, pad = 300, 14, 31
    scale = panel_side * .90 / span
    height = panel_side + pad + 20
    width = (panel_side + 2 * margin) * len(panels)
    body = []
    selected = {status: _sample([xy for row, xy in rows if row['status'] == status], limit)
                for status, limit in (('accepted', 5000), ('fixed', 2000))}
    for panel, (x_axis, y_axis, label) in enumerate(panels):
        left = panel * (panel_side + 2 * margin) + margin
        cx, cy = left + panel_side / 2, pad + panel_side / 2
        body.append(f'<text x="{cx}" y="21" text-anchor="middle" fill="#e3ebf4" font-size="13">{label}</text>'
                    f'<rect x="{left}" y="{pad}" width="{panel_side}" height="{panel_side}" '
                    'fill="#0a131c" stroke="#3b4a5e"/>'
                    f'<path d="M {cx},{pad} v {panel_side} M {left},{cy} h {panel_side}" '
                    'stroke="#34445a" stroke-dasharray="3 5"/>')
        for key, point_size in (('accepted', 1.4), ('fixed', 2.6)):
            points = sorted({
                (round(cx + (point[x_axis] - mid[x_axis]) * scale, 1),
                 round(cy + (-1 if upward_y else 1) * (point[y_axis] - mid[y_axis]) * scale, 1))
                for point in selected[key]
            })
            if points:
                commands = ''.join(f'M{x},{y}h.01' for x, y in points)
                body.append(f'<path d="{commands}" stroke="{STATUS[key][1]}" stroke-width="{point_size}" '
                            'stroke-linecap="round"/>')
        body.append(f'<text x="{cx}" y="{height-5}" text-anchor="middle" fill="#bbcad9" font-size="11">'
                    f'{panel_side / scale:.4g} {unit} across panel</text>')
    _write_svg(path, width, height, body, title)
    return len(rows), sum(map(len, selected.values())), title


def _href(output, path):
    return quote(Path(os.path.relpath(path, output)).as_posix(), safe='/')


def _preview_path(output, value):
    path = (output / Path(value)).resolve()
    if (not path.is_relative_to(output) or path.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp')
            or not path.is_file()):
        raise ValueError('A localization preview must refer to an existing image inside its output directory.')
    return _href(output, path)


def _preview_cards(output, previews, timeline, by_frame):
    prepared = {}
    for preview in previews:
        frame_id = preview.get('frame_id')
        if type(frame_id) is not int or frame_id not in by_frame or frame_id in prepared:
            raise ValueError('Preview frame IDs must be distinct and belong to the input video.')
        images = {key: _preview_path(output, preview[key]) for key in ('original', 'annotated') if preview.get(key)}
        if not images:
            raise ValueError(f'Preview for frame {frame_id} has no image.')
        prepared[frame_id] = images, preview.get('events')
    prepared = dict(sorted(prepared.items()))
    selected = sorted(frame_id for status in STATUS for frame_id in _sample([
        frame_id for frame_id in prepared if by_frame[frame_id]['status'] == status
    ], 6))
    cards = []
    for frame_id in selected:
        row = by_frame[frame_id]
        images, events = prepared[frame_id]
        display = images.get('annotated', images.get('original'))
        status, color = STATUS[row['status']]
        reason = escape(str(row.get('reason') or '').replace('_', ' '))
        evidence = ''
        if events:
            rendered = json.dumps(events, ensure_ascii=False, default=str, indent=2)
            evidence = '<details><summary>Sample evidence</summary><pre>' + escape(rendered[:2000]) + ('\n…' if len(rendered) > 2000 else '') + '</pre></details>'
        links = ' · '.join(f'<a href="{href}">{key.capitalize()}</a>' for key, href in images.items())
        cards.append(f'<article><img loading="lazy" src="{display}" alt="Frame {frame_id:,} localization evidence">'
                     f'<div class="sample"><h3>Frame {frame_id:,}</h3><div class="muted">PTS {timeline[frame_id]:.6f} s</div>'
                     f'<p><b style="color:{color}">{status}</b>' + (f' · {reason}' if reason else '') + '</p>'
                     f'<p>{links}</p>{evidence}</div></article>')
    if not cards:
        return '<p class="muted">This run supplied no frame previews.</p>'
    return '<div class="samples">' + ''.join(cards) + '</div>'


def _verification(validation):
    if not validation:
        return ''
    tested, accepted = (validation.get(key) for key in ('tested', 'accepted'))
    body = '<h2>Held-out keyframe check</h2><p class="muted">Each check compares a newly estimated pose with the existing COLMAP pose for that keyframe. This measures agreement with the saved reconstruction.</p>'
    rows = []
    if type(tested) is int and type(accepted) is int and 0 <= accepted <= tested:
        rows.append(('Accepted by the localization gates', f'{accepted:,} / {tested:,}'))
    for key, label in (
        ('median_relative_center_error', 'Median camera-center error / height above the plane'),
        ('median_rotation_error_degrees', 'Median rotation error (degrees)'),
    ):
        if _number(validation.get(key)) is not None:
            rows.append((label, _format(validation[key])))
    if 'status' in validation:
        rows.insert(0, ('Check status', str(validation['status']).replace('_', ' ')))
    if rows:
        body += '<table><tbody>' + ''.join(f'<tr><th scope="row">{label}</th><td>{escape(value)}</td></tr>'
                                           for label, value in rows) + '</tbody></table>'
    else:
        body += '<p>No quantitative check results are available.</p>'
    return '<section>' + body + '</section>'


def write_localization_review(output, index, records, *, previews=(), mosaic=None, model_id=None, validation=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for filename in ('review.html', 'localization-timeline.svg', 'localization-camera-centers.svg'):
        if (output / filename).is_symlink():
            raise ValueError(f'Localization review output cannot be a symlink: {filename}.')
    timeline, by_frame = _positions(index, records)
    preview_content = _preview_cards(output, previews, timeline, by_frame)
    mosaic_link = ''
    if mosaic is not None:
        mosaic = Path(mosaic).resolve(strict=True)
        if not mosaic.is_file():
            raise ValueError('The optional saved mosaic link must refer to a file.')
        mosaic_link = f'<p><a href="{_href(output, mosaic)}">Open the saved mosaic</a></p>'

    counts = Counter(row['status'] for row in by_frame.values())
    total = len(timeline)
    localized = counts['fixed'] + counts['accepted']
    remaining = total - counts['fixed']
    attempted = counts['accepted'] + counts['rejected']
    results = (f'{localized:,} of {total:,} source frames have a pose ({localized / total:.1%}). '
               f'{counts["accepted"]:,} of {remaining:,} outside the fixed keyframe set were localized. '
               f'{attempted:,} frames outside the fixed set were attempted.')
    reason_counts = Counter(str(row.get('reason') or 'unspecified') for row in by_frame.values()
                            if row['status'] == 'rejected')
    reason_table = ('<table><thead><tr><th>Reason</th><th>Frames</th></tr></thead><tbody>' + ''.join(
        f'<tr><td>{escape(reason.replace("_", " "))}</td><td>{count:,}</td></tr>'
        for reason, count in sorted(reason_counts.items(), key=lambda item: (-item[1], item[0]))
    ) + '</tbody></table>') if reason_counts else '<p class="muted">No attempted frames were rejected.</p>'
    errors = [error for row in by_frame.values() if row['status'] == 'accepted'
              if (error := _number(row.get('median_reprojection_error_px'))) is not None and error >= 0]
    error_note = (f'<p>The median of per-frame median reprojection errors was {median(errors):.3f} px '
                  f'across {len(errors):,} accepted poses with residuals.</p>') if errors else ''

    _timeline(output / 'localization-timeline.svg', timeline, by_frame)
    scatter = _scatter(output / 'localization-camera-centers.svg', by_frame)
    scatter_title = 'Camera positions'
    scatter_content = '<p class="muted">The run supplied no finite camera positions to draw.</p>'
    if scatter is not None:
        shown, sampled, scatter_title = scatter
        scatter_content = (
            '<a href="localization-camera-centers.svg"><img src="localization-camera-centers.svg" '
            f'alt="{scatter_title}"></a>'
            f'<p class="muted">The plot samples {sampled:,} of {shown:,} positions. '
            'It uses an equal scale on both axes. Gaps have no drawn trajectory.</p>'
        )

    stats = ''.join(f'<div><dt style="color:{color}">{label}</dt><dd>{counts[key]:,}</dd></div>'
                    for key, (label, color) in STATUS.items())
    model = f'COLMAP model {escape(str(model_id))} · ' if model_id is not None else ''
    review = output / 'review.html'
    review.write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>Frame localization review</title>'
        '<style>:root{color-scheme:dark;font:16px/1.55 system-ui,sans-serif;background:#0d151e;color:#e6edf5}'
        'body{margin:0}main{max-width:1160px;margin:auto;padding:clamp(20px,5vw,52px)}'
        'h1{font-size:clamp(32px,5vw,46px);letter-spacing:-.035em;margin:.15em 0}h2{font-size:24px;margin:0 0 .45em}'
        'h3{margin:0}p{margin:.4em 0 .8em}a{color:#a3ceff}.muted{color:#afbcce}'
        'dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(162px,1fr));gap:10px;margin:22px 0}'
        'dl div,article{border:1px solid #344354;border-radius:12px;background:#162130}'
        'dl div{padding:13px 18px}dt{font-size:14px}dd{margin:3px 0 0;font-size:29px;font-weight:650}'
        'section{border-top:1px solid #344354;margin-top:28px;padding-top:20px}img{display:block;max-width:100%;height:auto}'
        'table{width:100%;border-collapse:collapse}th,td{border-bottom:1px solid #344354;text-align:left;padding:9px}'
        'th{font-weight:600}.samples{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,290px),1fr));gap:14px}'
        'article{overflow:hidden}article img{width:100%}.sample{padding:14px}summary{cursor:pointer}'
        'pre{max-height:180px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere}</style></head><body><main>'
        f'<h1>Frame localization review</h1><p class="muted">{model}{total:,} indexed frames</p>'
        f'<dl>{stats}</dl><p>{results}</p>{mosaic_link}'
        '<section><h2>Coverage over time</h2><p class="muted">Each lane summarizes all indexed frames in equal time bins. '
        'A colored bar indicates a status present in that bin. Bar height increases with its share of the frames.</p>'
        '<a href="localization-timeline.svg"><img src="localization-timeline.svg" '
        'alt="Time bins showing the four localization statuses"></a></section>'
        f'<section><h2>{scatter_title}</h2>{scatter_content}</section>'
        f'{_verification(validation)}<section><h2>Localization decisions</h2>{error_note}{reason_table}'
        '<p class="muted">Reprojection errors describe consistency with the fitted model. '
        'Rejected and unattempted frames carry no estimated position in this review.</p></section>'
        f'<section><h2>Sample frames</h2>{preview_content}</section></main></body></html>\n', encoding='utf-8',
    )
    return review
