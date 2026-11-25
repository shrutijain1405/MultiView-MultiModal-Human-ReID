"""Bounded, portable previews of keyframe-only projective components.

All transforms map native frame pixels into an independently anchored component.
Preview blending uses decoded source intensities and never modifies source arrays.
These inspection artifacts are neither approval records nor map accuracy tests.
"""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .report import BG, FG, MUTED, _font, _h, _json, _page


MAX_PREVIEW_FRAMES = 200
MAX_PREVIEW_SIDE = 1800


def _asset(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        return None
    path = PurePosixPath(value)
    return None if path.is_absolute() or ".." in path.parts else str(path)


def _finite(value, default=None):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _geometry(node, solved):
    """Validate the entire native rectangle, including projective horizons."""
    record = {"frame_id": int(node["frame_id"]),
              "relative_seconds": _finite(node.get("relative_seconds")),
              "segment_id": node.get("segment_id"),
              "thumbnail_path": f'thumbnails/frame_{int(node["frame_id"]):06d}.jpg',
              "valid": False, "warning": None}
    try:
        width, height = int(node["width"]), int(node["height"])
        if min(width, height) < 2 or width * height > 25_000_000:
            raise ValueError("Unsupported native image dimensions for this preview.")
        if not solved or solved.get("valid") is False:
            raise ValueError("Missing or invalid solution geometry.")
        transform = np.asarray(solved.get("frame_to_component"), dtype=np.float64)
        if transform.shape != (3, 3) or not np.isfinite(transform).all():
            raise ValueError("Missing or nonfinite frame-to-component homography.")
        magnitude = float(np.max(np.abs(transform)))
        if magnitude == 0:
            raise ValueError("Zero homography.")
        transform = transform / magnitude
        if not np.isfinite(np.linalg.inv(transform)).all():
            raise ValueError("Noninvertible homography.")
        native = np.array([[0, 0, 1], [width-1, 0, 1],
                           [width-1, height-1, 1], [0, height-1, 1]], dtype=np.float64)
        homogeneous = native @ transform.T
        denominator = homogeneous[:, 2]
        if (not (np.all(denominator > 0) or np.all(denominator < 0))
                or np.min(np.abs(denominator)) <= 1e-8*np.max(np.abs(denominator))):
            raise ValueError("A projective horizon crosses or approaches the native image.")
        corners = homogeneous[:, :2] / denominator[:, None]
        if not np.isfinite(corners).all() or np.max(np.abs(corners)) > 1e9:
            raise ValueError("Nonfinite or extreme component coordinates.")
        area = float(abs(cv2.contourArea(corners.astype(np.float32))))
        ratio = area / ((width-1)*(height-1))
        if not 1e-8 <= ratio <= 1e8:
            raise ValueError("Collapsed or excessively enlarged native footprint.")
        if not cv2.isContourConvex(corners.astype(np.float32)):
            raise ValueError("The transformed native footprint is not convex.")
        record.update(valid=True, width=width, height=height,
                      frame_to_component=transform.tolist(), corners=corners.tolist(),
                      area=area, transform_source=solved.get("transform_source"))
    except (ValueError, TypeError, KeyError, OverflowError, np.linalg.LinAlgError) as error:
        record["warning"] = str(error)
    return record


def _choose_frames(records, limit=MAX_PREVIEW_FRAMES):
    """Half temporal quantiles, then farthest footprint centers; deterministic."""
    ordered = sorted(records, key=lambda row: (row.get("relative_seconds") is None,
                                              row.get("relative_seconds") or 0,
                                              row["frame_id"]))
    if len(ordered) <= limit:
        return ordered
    temporal = np.linspace(0, len(ordered)-1, max(2, limit//2)).round().astype(int)
    selected = set(int(i) for i in temporal)
    centers = np.asarray([np.mean(row["corners"], axis=0) for row in ordered])
    centers = (centers-centers.min(axis=0)) / np.maximum(np.ptp(centers, axis=0), 1)
    distances = np.full(len(ordered), np.inf)
    for index in selected:
        distances = np.minimum(distances, np.sum((centers-centers[index])**2, axis=1))
    while len(selected) < limit:
        distances[list(selected)] = -1
        index = int(np.argmax(distances))
        selected.add(index)
        distances = np.minimum(distances, np.sum((centers-centers[index])**2, axis=1))
    return [ordered[index] for index in sorted(selected)]


def _layout(records, preview_limit):
    if not records or any(not row["valid"] for row in records):
        raise ValueError("Preview omitted: at least one component keyframe has missing or unsafe geometry.")
    corners = np.concatenate([np.asarray(row["corners"]) for row in records])
    low, high = corners.min(axis=0), corners.max(axis=0)
    extent = high-low
    if not np.isfinite(extent).all() or min(extent) <= 0 or max(extent) > 1e8:
        raise ValueError("Preview omitted: invalid or extreme component extent.")
    scale = min(1.0, (preview_limit-17)/float(max(extent)+1))
    if scale <= 0 or any(math.sqrt(row["area"])*scale < .5 for row in records):
        raise ValueError("Preview omitted: a footprint collapses below display resolution in this component.")
    width, height = [int(math.ceil(v*scale))+17 for v in extent]
    if max(width, height) > preview_limit or width*height > MAX_PREVIEW_SIDE**2:
        raise ValueError("Preview omitted: requested canvas exceeds the bounded allocation.")
    display = np.array([[scale, 0, 8-scale*low[0]],
                        [0, scale, 8-scale*low[1]], [0, 0, 1]], dtype=np.float64)
    for row in records:
        row["display_corners"] = (np.asarray(row["corners"])*scale + display[:2, 2]).tolist()
    return width, height, display, [float(v) for v in (*low, *high)]


def _blend(records, width, height, display, image_loader, destination):
    """Accumulate only each warped frame's bounding ROI, not a canvas per frame."""
    accumulation = np.zeros((height, width, 3), dtype=np.float32)
    weights = np.zeros((height, width), dtype=np.float32)
    rendered, failures = [], []
    for row in records:
        frame_id = row["frame_id"]
        try:
            image = image_loader(frame_id)
            if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                    or image.shape != (row["height"], row["width"], 3)):
                raise ValueError("Loader must return native-size uint8 BGR source pixels.")
            corners = np.asarray(row["display_corners"])
            lower = np.maximum(np.floor(corners.min(axis=0)).astype(int)-1, 0)
            upper = np.minimum(np.ceil(corners.max(axis=0)).astype(int)+2, [width, height])
            x0, y0 = lower.tolist()
            x1, y1 = upper.tolist()
            if x1 <= x0 or y1 <= y0:
                raise ValueError("Empty warped frame region.")
            shift = np.array([[1., 0, -x0], [0, 1., -y0], [0, 0, 1.]])
            transform = shift @ display @ np.asarray(row["frame_to_component"])
            size = (x1-x0, y1-y0)
            # A warped ones image supplies fractional native-image coverage.
            # Warping black-border source pixels produces matching premultiplication.
            coverage = cv2.warpPerspective(np.ones(image.shape[:2], np.float32), transform, size,
                                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            warped = cv2.warpPerspective(image.astype(np.float32), transform, size,
                                         flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            accumulation[y0:y1, x0:x1] += warped
            weights[y0:y1, x0:x1] += coverage
            rendered.append(frame_id)
        except (ValueError, OSError, cv2.error) as error:
            failures.append({"frame_id": frame_id, "reason": str(error)})
    if not rendered:
        return [], failures
    covered = weights > 1e-6
    accumulation[covered] /= weights[covered, None]
    result = np.clip(np.rint(accumulation), 0, 255).astype(np.uint8)
    rgba = np.concatenate([result[:, :, ::-1], (covered*255).astype(np.uint8)[:, :, None]], axis=2)
    Image.fromarray(rgba).save(destination)
    return rendered, failures


def _footprints(component, destination):
    width, height = component["width"], component["height"]
    records = component["frames"]
    times = [row["relative_seconds"] for row in records if row["relative_seconds"] is not None]
    lo, hi = (min(times), max(times)) if times else (0, 1)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="#111923"/>']
    for row in records:
        if not row.get("display_corners"):
            continue
        hue = 260*(0 if row["relative_seconds"] is None else (row["relative_seconds"]-lo)/max(hi-lo, 1e-9))
        points = " ".join(f"{x:.4f},{y:.4f}" for x, y in row["display_corners"])
        parts.append(f'<polygon points="{points}" fill="none" stroke="hsl({hue:.1f},80%,65%)" stroke-width="1" vector-effect="non-scaling-stroke"><title>Frame {row["frame_id"]}; relative time {_h(row["relative_seconds"])} s</title></polygon>')
    destination.write_text("".join(parts)+"</svg>", encoding="utf-8")


def _contact_sheet(components, out):
    available = [row for row in components if row.get("preview_path")]
    if not available:
        return None
    chosen = [available[int(i)] for i in np.linspace(0, len(available)-1, min(12, len(available))).round()]
    sheet = Image.new("RGB", (1100, 70+math.ceil(len(chosen)/3)*275), BG)
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 18), "Separate component previews — independent coordinate systems", fill=FG, font=_font(20))
    for i, row in enumerate(chosen):
        x, y = 20+(i%3)*360, 65+(i//3)*275
        with Image.open(out/row["preview_path"]) as image:
            thumb = ImageOps.contain(image, (340, 220))
            sheet.paste(thumb, (x+(340-thumb.width)//2, y+(220-thumb.height)//2), thumb if thumb.mode == "RGBA" else None)
        draw.text((x, y+225), f'Component {row["component_id"]}: {len(row["rendered_ids"])} / {len(row["frames"])} frames', fill=FG, font=_font(15))
        draw.text((x, y+247), str(row["status"]), fill=MUTED, font=_font(14))
    path = out/"component_contact_sheet.png"
    sheet.save(path)
    return path.name


def _residual_text(stats):
    if not isinstance(stats, dict) or stats.get("valid") is False:
        return "unavailable"
    median, p90 = _finite(stats.get("median_px")), _finite(stats.get("p90_px"))
    if median is None or p90 is None:
        return "unavailable"
    return f"median {median:.3f} px / p90 {p90:.3f} px ({stats.get('count', 'unknown')} accepted measured point pairs)"


def _solver_outcome(component):
    optimization = component.get("optimization") or {}
    boolean = lambda value: "yes" if value is True else "no" if value is False else "not recorded"
    def cost(value):
        number = _finite(value)
        return "unavailable" if number is None else f"{number:.6g}"
    text = (f"Solver outcome: numerical success {boolean(optimization.get('success'))}; "
            f"candidate accepted {boolean(optimization.get('accepted'))}; "
            f"function evaluations {optimization.get('nfev', 'not recorded')}. "
            f"Termination: {optimization.get('message') or 'not recorded'}. "
            f"Robust objective (initial → solver candidate): "
            f"{cost(optimization.get('initial_cost'))} → {cost(optimization.get('final_cost'))}. "
            "This objective is a fitting criterion, not pixel error or map accuracy.")
    if component.get("status") == "initialization_only":
        text += " The preview shows the retained initialization; no solver candidate was accepted."
    elif optimization.get("attempted") is False:
        text += " No optimization was attempted for this component."
    candidate_stats = optimization.get("candidate_pixel_residuals")
    if candidate_stats is not None:
        label = "accepted" if optimization.get("accepted") is True else "not accepted"
        text += f" Solver-candidate fitted residuals ({label}): {_residual_text(candidate_stats)}. These are not independent accuracy measurements."
    return text


def write_alignment_report(out: Path, summary: dict, nodes: list, solution: dict,
                           attempts: list, image_loader, preview_limit=1800) -> Path:
    """Write local HTML and bounded original-intensity component previews."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    preview_limit = min(MAX_PREVIEW_SIDE, max(64, int(preview_limit)))
    metadata = {int(row["frame_id"]): row for row in nodes}
    solved = {int(row["frame_id"]): row for row in solution.get("nodes", [])}
    component_meta = {str(row["component_id"]): dict(row) for row in solution.get("components", [])}
    grouped = {}
    for frame_id, node in metadata.items():
        geometry = solved.get(frame_id)
        identifier = str(geometry.get("component_id", "unassigned")) if geometry else "unassigned"
        grouped.setdefault(identifier, []).append(_geometry(node, geometry))
    components = []
    for index, (identifier, frames) in enumerate(grouped.items()):
        meta = component_meta.get(identifier, {})
        component = {"component_id": identifier, "status": meta.get("status", "unknown"),
                     "anchor_frame_id": meta.get("anchor_frame_id"), "frames": frames,
                     "optimization": meta.get("optimization", {}), "initialization": meta.get("initialization", {}),
                     "warnings": [], "rendered_ids": [], "selected_ids": [], "preview_path": None,
                     "footprints_path": None, "width": None, "height": None}
        if component["status"] != "optimized":
            component["warnings"].append("Layout status: "+str(component["status"])+". This is not a successfully optimized multi-frame map.")
        try:
            if component["status"] == "invalid_initialization":
                raise ValueError("Preview omitted because component initialization is invalid.")
            width, height, display, bounds = _layout(frames, preview_limit)
            component.update(width=width, height=height, bounds=bounds,
                             component_to_preview=display.tolist())
            selected = _choose_frames(frames)
            component["selected_ids"] = [row["frame_id"] for row in selected]
            filename = f"component_{index:03d}_blend.png"
            rendered, failed = _blend(selected, width, height, display, image_loader, out/filename)
            component["rendered_ids"] = rendered
            component["image_failures"] = failed
            if rendered:
                component["preview_path"] = filename
            if failed:
                component["warnings"].append(f"{len(failed)} selected source images could not be rendered; see component metadata.")
            if not rendered:
                component["warnings"].append("No source images were rendered; footprint geometry can still be inspected.")
            footprint_name = f"component_{index:03d}_footprints.svg"
            _footprints(component, out/footprint_name)
            component["footprints_path"] = footprint_name
        except (ValueError, OverflowError, cv2.error) as error:
            component["warnings"].append(str(error))
        components.append(component)
    checked_attempts = [dict(row, preview_path=_asset(row.get("preview_path"))) for row in attempts]
    edge_rows = solution.get("edges", [])
    point_cap = (solution.get("settings") or {}).get("max_points_per_edge", "a configured number of")
    attempt_counts = Counter((str(row.get("kind", "unknown")), bool(row.get("accepted"))) for row in attempts)
    attempt_table = "".join(f'<tr><td>{_h(kind)}</td><td>{attempt_counts[kind, True]}</td><td>{attempt_counts[kind, False]}</td></tr>'
                            for kind in sorted({key[0] for key in attempt_counts}))
    contact = _contact_sheet(components, out)
    cards = "".join(f'<div class="card"><strong>{_h(label)}</strong>{value}</div>' for label, value in (
        ("Keyframes in input", len(nodes)), ("Observed connected components", len(components)),
        ("Accepted graph edges in solution", len(edge_rows)),
        ("Optimized components", sum(row["status"] == "optimized" for row in components)),
        ("Unsafe / missing frame geometries", sum(not f["valid"] for row in components for f in row["frames"]))))
    panels = []
    for index, component in enumerate(components):
        warnings = "".join(f'<li>{_h(warning)}</li>' for warning in component["warnings"])
        before = _residual_text(component["initialization"].get("pixel_residuals"))
        after = _residual_text(component["optimization"].get("pixel_residuals"))
        available = f'<a href="{component["preview_path"]}">Full preview PNG</a> · ' if component["preview_path"] else ""
        available += f'<a href="{component["footprints_path"]}">Footprints SVG</a>' if component["footprints_path"] else ""
        panels.append(f'''<section class="component" id="component-{index}"><h2>Component {_h(component["component_id"])}</h2>
<p>{len(component["frames"])} keyframes · anchor frame {_h(component["anchor_frame_id"])} · status <strong>{_h(component["status"])}</strong> · preview renders {len(component["rendered_ids"])} / {len(component["frames"])} keyframes. {available}</p>
<p>Before optimization: {_h(before)}. Accepted optimization: {_h(after)}. These pooled residuals cover all accepted measured point pairs, including points outside the optimization subset; they are not independent accuracy measurements.</p>
<p>{_h(_solver_outcome(component))}</p>
{('<ul class="notice">'+warnings+'</ul>') if warnings else ''}
<div class="map-wrap"><canvas id="canvas-{index}" aria-label="Component {_h(component["component_id"])} keyframe footprints"></canvas></div>
<p class="small" id="overlap-{index}">Click inside this component to list overlapping keyframe footprints.</p>
<details><summary>Component geometry, optimization status, and preview selection</summary><pre id="component-data-{index}"></pre></details></section>''')
    body = f'''<style>.component{{border-top:1px solid #34465b;padding-top:12px}}.map-wrap{{background:#080e16;overflow:auto;max-height:850px}}canvas{{display:block;max-width:100%;height:auto;cursor:crosshair}}.source{{max-width:640px;max-height:512px;width:auto;height:auto}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}.warning{{color:#edbe7d}}</style>
<div class="muted">STEP 4 · APPROVAL PENDING</div><h1>Keyframe component alignment review</h1>
<div class="notice"><strong>Review is required before advancing.</strong><p>Each component has its own arbitrary anchor-pixel coordinate system. Separate panels are not aligned to one another. This report grants no approval and does not produce a final mosaic or registration for every source frame.</p></div>
<div class="lookup">{cards}</div>
<p>Previews are arithmetic mean blends of decoded source BGR intensities, with valid native-image coverage and no CLAHE, exposure correction, or temperature calibration. Moving objects and burned-in overlays can remain. Colors and ghosts are inspection cues, not radiometric measurements.</p>
<p>Each canvas is at most {preview_limit} pixels on its longest side. A component uses at most {MAX_PREVIEW_FRAMES} frames, selected by temporal spacing and footprint-center coverage when thinning is needed. All safe keyframe footprints remain available independently of preview thinning. This is not orthorectification, geographic registration, a physical scale estimate, or independently measured accuracy.</p>
<div class="controls"><label>Exact keyframe ID <input id="frame-id" type="number" step="1"></label><button id="find-frame">Find keyframe</button><label><input id="show-footprints" type="checkbox" checked> Show footprints</label></div>
<p id="frame-message" aria-live="polite">Choose a keyframe to highlight its footprint and inspect its cached source thumbnail. Footprint colors progress from red (earlier) to violet (later) within each component.</p><div id="source-frame"></div>
{('<details><summary>Component contact sheet (up to 12 evenly selected components)</summary><img class="wide" src="'+contact+'" alt="Separate component previews"></details>') if contact else ''}
{''.join(panels) if panels else '<p class="warning">No component geometry was supplied.</p>'}
<h2>Fitted graph residuals</h2><p>Pooled and per-edge pixel residuals are computed on all accepted measured point pairs. Optimization fits up to {_h(point_cap)} spatially selected point pairs per edge, as recorded by settings.max_points_per_edge. Its robust objective differs from these all-point pixel statistics: numerical convergence or a lower objective does not guarantee that every displayed statistic improves. These observations are not independent ground truth. A low residual does not rule out parallax or an incorrect revisit. Inspect component status: initialization-only or failed optimization must not be read as an optimized result.</p>
<div class="controls"><button id="edge-prev">Previous page</button><span id="edge-page"></span><button id="edge-next">Next page</button></div><div class="table-scroll"><table><thead><tr><th>Edge</th><th>Kind / component</th><th>Observations</th><th>Before median / p90</th><th>After median / p90</th></tr></thead><tbody id="edge-table"></tbody></table></div>
<h2>Attempted graph links</h2><p>These are observed attempted-link outcomes, not an estimate of all possible revisits. A failed or unattempted bridge does not establish that two sections have no common ground.</p><table><thead><tr><th>Attempt kind</th><th>Accepted</th><th>Rejected</th></tr></thead><tbody>{attempt_table}</tbody></table>
<div class="controls"><label>Attempt outcome <select id="attempt-filter"><option value="all">All</option><option value="accepted">Accepted</option><option value="rejected">Rejected</option></select></label><button id="attempt-prev">Previous page</button><span id="attempt-page"></span><button id="attempt-next">Next page</button></div><div class="table-scroll"><table><thead><tr><th>Frames</th><th>Kind</th><th>Outcome / reason</th><th>Preview</th></tr></thead><tbody id="attempt-table"></tbody></table></div>
<details><summary>Summary and limitations</summary><pre id="summary"></pre></details><p><strong>Step 4 approval remains pending.</strong> No later-stage work is authorized by this report.</p>'''
    data = {"components": components, "edges": edge_rows, "attempts": checked_attempts,
            "summary": summary, "solution_limitations": solution.get("limitations", []),
            "rejected_edges": solution.get("rejected_edges", [])}
    script = "<script>const DATA="+_json(data)+";"+_SCRIPT+"</script>"
    path = out/"report.html"
    document = _page("Keyframe alignment review", body, script)
    path.write_text(document, encoding="utf-8")
    # The stage workflow uses review.html consistently with earlier stages.
    (out/"review.html").write_text(document, encoding="utf-8")
    return path


_SCRIPT = r"""
const components=DATA.components, images=[], canvases=[], selected={frame:null};
const fmt=x=>typeof x==='number'&&Number.isFinite(x)?x.toFixed(3):'—';
const byId=new Map();components.forEach((c,i)=>c.frames.forEach(f=>byId.set(String(f.frame_id),{f,c,i})));
function td(row,text){const x=document.createElement('td');x.textContent=text??'—';row.append(x);return x;}
function polygon(ctx,points){ctx.beginPath();points.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.closePath();}
function draw(i){const c=components[i],canvas=canvases[i],ctx=canvas.getContext('2d');ctx.clearRect(0,0,canvas.width,canvas.height);if(!c.width){ctx.fillStyle='#edbe7d';ctx.font='16px sans-serif';ctx.fillText('Unsafe or missing layout: raster preview omitted.',16,45);return;}if(images[i]?.complete&&images[i].naturalWidth)ctx.drawImage(images[i],0,0);const ts=c.frames.map(f=>f.relative_seconds).filter(t=>typeof t==='number'),lo=ts.length?Math.min(...ts):0,hi=ts.length?Math.max(...ts):1;c.frames.forEach(f=>{if(!f.display_corners)return;const active=selected.frame===f.frame_id;if(!active&&!document.getElementById('show-footprints').checked)return;polygon(ctx,f.display_corners);ctx.lineWidth=active?3:1;ctx.strokeStyle=active?'#ffffff':`hsl(${260*((f.relative_seconds??lo)-lo)/Math.max(hi-lo,1e-9)},80%,65%)`;ctx.globalAlpha=active?1:.45;ctx.stroke();if(active){ctx.fillStyle='#ffffff18';ctx.fill();}ctx.globalAlpha=1;});}
function contains(points,x,y){let inside=false;for(let i=0,j=points.length-1;i<points.length;j=i++){const [xi,yi]=points[i],[xj,yj]=points[j];if(((yi>y)!=(yj>y))&&(x<(xj-xi)*(y-yi)/(yj-yi)+xi))inside=!inside;}return inside;}
function selectFrame(id,scroll=true){const item=byId.get(String(id)),message=document.getElementById('frame-message'),source=document.getElementById('source-frame');source.replaceChildren();selected.frame=null;if(!item){message.textContent='That ID is not a keyframe in this alignment input. No every-frame registration is available.';canvases.forEach((_,i)=>draw(i));return;}const {f,c,i}=item;selected.frame=f.frame_id;document.getElementById('frame-id').value=f.frame_id;message.textContent='Keyframe '+f.frame_id+' · relative time '+fmt(f.relative_seconds)+' s · tracking segment '+(f.segment_id??'unknown')+' · component '+c.component_id+' · '+(f.valid?'native footprint available':f.warning);const image=document.createElement('img');image.className='source';image.alt='Decoded source thumbnail of frame '+f.frame_id;image.src=f.thumbnail_path;image.onerror=()=>{source.textContent='Cached source thumbnail is unavailable for this keyframe.';};source.append(image);canvases.forEach((_,n)=>draw(n));if(scroll)document.getElementById('component-'+i).scrollIntoView({block:'start'});}
components.forEach((c,i)=>{const canvas=document.getElementById('canvas-'+i);canvases.push(canvas);canvas.width=c.width??640;canvas.height=c.height??80;if(!c.width){const ctx=canvas.getContext('2d');ctx.fillStyle='#edbe7d';ctx.font='16px sans-serif';ctx.fillText('Unsafe or missing layout: raster preview omitted.',16,45);}if(c.preview_path){const image=new Image();images[i]=image;image.onload=()=>draw(i);image.src=c.preview_path;}if(c.width)draw(i);const metadata={...c};delete metadata.frames;document.getElementById('component-data-'+i).textContent=JSON.stringify({...metadata,invalid_frames:c.frames.filter(f=>!f.valid)},null,2);canvas.onclick=event=>{if(!c.width)return;const rect=canvas.getBoundingClientRect(),x=(event.clientX-rect.left)*canvas.width/rect.width,y=(event.clientY-rect.top)*canvas.height/rect.height;const hits=c.frames.filter(f=>f.display_corners&&contains(f.display_corners,x,y));const target=document.getElementById('overlap-'+i);target.replaceChildren();target.append(document.createTextNode(hits.length+' keyframe footprints overlap this component location. This lookup excludes non-keyframes. '));hits.slice(0,100).forEach(f=>{const button=document.createElement('button');button.textContent=f.frame_id+' ('+fmt(f.relative_seconds)+' s)';button.onclick=()=>selectFrame(f.frame_id,false);target.append(button);});if(hits.length>100)target.append(document.createTextNode('Showing first 100; exact-ID search remains available.'));};});
document.getElementById('find-frame').onclick=()=>selectFrame(Number(document.getElementById('frame-id').value));document.getElementById('frame-id').onkeydown=e=>{if(e.key==='Enter')document.getElementById('find-frame').click();};document.getElementById('show-footprints').onchange=()=>canvases.forEach((_,i)=>draw(i));
function stats(s){return s&&s.valid!==false?fmt(s.median_px)+' / '+fmt(s.p90_px)+' px':'unavailable';}
let edgePage=0;function edges(){const rows=DATA.edges,pages=Math.max(1,Math.ceil(rows.length/50)),body=document.getElementById('edge-table');edgePage=Math.min(edgePage,pages-1);body.replaceChildren();rows.slice(edgePage*50,(edgePage+1)*50).forEach(e=>{const r=document.createElement('tr');td(r,e.a+' → '+e.b);td(r,(e.kind??'unknown')+' / '+(e.component_id??'unknown'));td(r,e.point_count);td(r,stats(e.pre));td(r,stats(e.post));body.append(r);});document.getElementById('edge-page').textContent=(edgePage+1)+' / '+pages+' · '+rows.length+' edges';document.getElementById('edge-prev').disabled=edgePage===0;document.getElementById('edge-next').disabled=edgePage===pages-1;}
document.getElementById('edge-prev').onclick=()=>{edgePage--;edges();};document.getElementById('edge-next').onclick=()=>{edgePage++;edges();};edges();
let attemptPage=0;function attempts(){const mode=document.getElementById('attempt-filter').value,rows=DATA.attempts.filter(a=>mode==='all'||Boolean(a.accepted)===(mode==='accepted')),pages=Math.max(1,Math.ceil(rows.length/50)),body=document.getElementById('attempt-table');attemptPage=Math.min(attemptPage,pages-1);body.replaceChildren();rows.slice(attemptPage*50,(attemptPage+1)*50).forEach(a=>{const r=document.createElement('tr');td(r,a.a+' → '+a.b);td(r,a.kind);td(r,(a.accepted?'Accepted':'Rejected')+' · '+(a.reason??'no reason supplied'));const cell=td(r,'Not generated');if(a.preview_path){cell.textContent='';const link=document.createElement('a');link.href=a.preview_path;link.textContent='Inspect pair';cell.append(link);}body.append(r);});document.getElementById('attempt-page').textContent=(attemptPage+1)+' / '+pages+' · '+rows.length+' attempts';document.getElementById('attempt-prev').disabled=attemptPage===0;document.getElementById('attempt-next').disabled=attemptPage===pages-1;}
document.getElementById('attempt-filter').onchange=()=>{attemptPage=0;attempts();};document.getElementById('attempt-prev').onclick=()=>{attemptPage--;attempts();};document.getElementById('attempt-next').onclick=()=>{attemptPage++;attempts();};attempts();document.getElementById('summary').textContent=JSON.stringify({summary:DATA.summary,solution_limitations:DATA.solution_limitations,rejected_edges:DATA.rejected_edges},null,2);
"""
