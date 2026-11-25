"""Portable, local HTML reports for indexing and preprocessing diagnostics.

The reports are review artifacts, not approval records. No registration or
keyframe-selection work is started by these functions.
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps


VARIANTS = ("raw", "clahe", "gaussian_clahe")
LABELS = {"raw": "Original luminance", "clahe": "CLAHE",
          "gaussian_clahe": "Blur + CLAHE"}
COLORS = {"raw": "#84b8fa", "clahe": "#79d8b8", "gaussian_clahe": "#edbe7d"}
BG, FG, MUTED = "#111923", "#e9eff6", "#acbdcd"

CSS = """
*{box-sizing:border-box}body{margin:0;background:#111923;color:#e9eff6;font:16px/1.55 system-ui,sans-serif}
main{max-width:1500px;margin:auto;padding:28px}h1{font-size:30px;line-height:1.2}h2{font-size:22px;margin-top:32px}
p,.muted{color:#acbdcd}a{color:#84b8fa}.notice{border-left:4px solid #edbe7d;background:#1b2939;padding:12px 18px}
.card{background:#192637;border-radius:9px;padding:14px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
.grid h3{font-size:18px;margin:0 0 10px}.frame{position:relative}.frame img{display:block;width:100%;height:auto}
.frame .tint{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.stats{font-size:14px;color:#acbdcd;margin-top:10px}
.controls{display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin:24px 0}button,select,input{font:inherit}
button,select,input[type=number]{padding:8px;background:#192637;color:#e9eff6;border:1px solid #657b94;border-radius:5px}
button:disabled{opacity:.45}input[type=range]{width:min(600px,90vw)}label{cursor:pointer}table{width:100%;border-collapse:collapse}
th,td{text-align:left;vertical-align:top;padding:10px;border-bottom:1px solid #34465b}th{color:#acbdcd}td small{display:block;color:#acbdcd}
.table-scroll{overflow-x:auto}.wide{display:block;width:100%;height:auto}.pass{color:#79d8b8}.flag{color:#edbe7d}
.lookup{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px}.lookup strong{display:block;color:#acbdcd;font-size:13px}
details{margin:16px 0}summary{cursor:pointer}code{overflow-wrap:anywhere}.small{font-size:14px}
@media(max-width:850px){main{padding:16px}.grid{grid-template-columns:1fr}h1{font-size:25px}}
"""


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json(value: Any) -> str:
    # Escape '<' as well as JSON quotes: input names must not close a script tag.
    return json.dumps(_clean(value), ensure_ascii=True, allow_nan=False,
                      separators=(",", ":")).replace("<", "\\u003c")


def _h(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _time(frame: dict) -> float:
    return _number(frame.get("relative_seconds", frame.get("timestamp_seconds")))


def _name(frame_id: Any) -> str:
    return f"frame_{int(frame_id):06d}.png"


def _page(title: str, body: str, script: str = "") -> str:
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>{_h(title)}</title><style>{CSS}</style></head><body><main>"
            f"{body}</main>{script}</body></html>")


def _svg_base(width: int, height: int) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            'role="img"><rect width="100%" height="100%" fill="#111923"/>'
            '<g font-family="system-ui,sans-serif" font-size="14" fill="#acbdcd">')


def _timing_svg(frames: list[dict], output: Path) -> None:
    width, height = 1100, 310
    left, right, top, bottom = 78, 1065, 60, 250
    values = [(_time(b), _time(b) - _time(a)) for a, b in zip(frames, frames[1:])]
    end = max([_time(f) for f in frames] + [0.001])
    low = min([d for _, d in values] + [0.0])
    high = max([d for _, d in values] + [0.001])
    span = max(high - low, 0.001)
    x = lambda t: left + (right - left) * t / end
    y = lambda d: bottom - (bottom - top) * (d - low) / span
    parts = [_svg_base(width, height),
             '<text x="24" y="28" fill="#e9eff6" font-size="19">Presentation timestamp spacing</text>']
    for fraction in (0, .5, 1):
        value = low + span * fraction
        yy = y(value)
        parts.append(f'<path d="M{left},{yy:.2f}H{right}" stroke="#34465b"/>')
        parts.append(f'<text x="8" y="{yy + 5:.2f}">{value:.4g} s</text>')
        tt = end * fraction
        parts.append(f'<text x="{x(tt):.2f}" y="{bottom + 26}" text-anchor="middle">{tt:.3f} s</text>')
    # Keep local extrema when reducing a long video for a compact SVG.
    if values:
        bucket = max(1, math.ceil(len(values) / 1200))
        selected = set()
        for start in range(0, len(values), bucket):
            ids = range(start, min(start + bucket, len(values)))
            selected.update((start, min(ids, key=lambda i: values[i][1]),
                             max(ids, key=lambda i: values[i][1])))
        selected.add(len(values) - 1)
        points = " ".join(f"{x(values[i][0]):.2f},{y(values[i][1]):.2f}" for i in sorted(selected))
        parts.append(f'<polyline points="{points}" fill="none" stroke="#79d8b8" stroke-width="1.5"/>')
    else:
        parts.append('<text x="160" y="140">At least two frames are needed for timestamp differences.</text>')
    parts.append('<text x="550" y="302" text-anchor="middle">Relative presentation time; vertical axis is the gap to the preceding decoded frame</text></g></svg>')
    output.write_text("".join(parts), encoding="utf-8")


def write_index_report(index: dict, run_dir: Path) -> Path:
    """Write a timestamp overview and interactive exact-frame lookup."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    frames = list(index.get("frames") or [])
    _timing_svg(frames, run_dir / "timing_overview.svg")
    source = (index.get("video_path") or index.get("source")
              or (index.get("video") or {}).get("path", "Input video"))
    warnings = index.get("warnings") or []
    if isinstance(warnings, str):
        warnings = [warnings]
    warning_html = "".join(f"<li>{_h(item)}</li>" for item in warnings)
    compact = [[f.get("frame_id"), f.get("pts_ticks"), f.get("timestamp_seconds"),
                f.get("relative_seconds"), f.get("width"), f.get("height")] for f in frames]
    body = f"""
<div class="muted">FRAME INDEX · APPROVAL PENDING</div><h1>Video timing and frame lookup</h1>
<p>Source: <code>{_h(source)}</code></p>
<div class="notice"><strong>{len(frames):,} decoded frames indexed.</strong>
<p>This stage records frame identity, presentation timestamps, and dimensions. Review the index before starting preprocessing diagnostics. Tracking and mapping have not started.</p></div>
<h2>Timing overview</h2><img class="wide" src="timing_overview.svg" alt="Presentation timestamp gaps across the input video">
<p class="small">The plot retains local gap extrema when reducing a long sequence for display. This overview is not a camera-motion or image-quality measurement.</p>
<h2>Exact frame lookup</h2><div class="controls"><label>Frame ID <input id="frame-id" type="number" step="1"></label>
<button id="find-frame">Find frame</button><label>Decoded order <input id="frame-slider" type="range" min="0" max="{max(0, len(frames)-1)}" value="0"></label></div>
<p id="lookup-message" aria-live="polite"></p><div id="frame-details" class="lookup"></div>
<p class="small">Frame IDs follow the index's recorded convention. PTS ticks and their time base are the timing reference; nominal FPS is not used for this lookup.</p>
<details><summary>Index metadata</summary><pre id="metadata"></pre></details>
{('<h2>Index warnings</h2><ul>' + warning_html + '</ul>') if warning_html else ''}
"""
    metadata = {key: value for key, value in index.items() if key != "frames"}
    script = "<script>const FRAMES=" + _json(compact) + ";const META=" + _json(metadata) + ";" + """
const slider=document.getElementById('frame-slider'),idInput=document.getElementById('frame-id');
const note=document.getElementById('lookup-message'),details=document.getElementById('frame-details');
const byId=new Map(FRAMES.map((f,i)=>[String(f[0]),i]));
document.getElementById('metadata').textContent=JSON.stringify(META,null,2);
function show(i){details.replaceChildren();if(!FRAMES.length){note.textContent='No indexed frames are available.';return;}
const f=FRAMES[i];slider.value=i;idInput.value=f[0];note.textContent='Decoded position '+(i+1)+' of '+FRAMES.length;
[['Frame ID',f[0]],['PTS ticks',f[1]],['Source timestamp (s)',f[2]],['Relative timestamp (s)',f[3]],['Pixel dimensions',f[4]+' × '+f[5]]].forEach(([k,v])=>{let card=document.createElement('div');card.className='card';let label=document.createElement('strong');label.textContent=k;let value=document.createElement('span');value.textContent=v??'Unavailable';card.append(label,value);details.append(card);});}
slider.oninput=()=>show(Number(slider.value));document.getElementById('find-frame').onclick=()=>{let i=byId.get(String(Number(idInput.value)));if(i===undefined){note.textContent='That frame ID is not in this index.';}else show(i);};
idInput.onkeydown=e=>{if(e.key==='Enter')document.getElementById('find-frame').click();};
if(!FRAMES.length){slider.disabled=true;idInput.disabled=true;document.getElementById('find-frame').disabled=true;}show(0);
</script>"""
    path = run_dir / "index.html"
    path.write_text(_page("Frame index review", body, script), encoding="utf-8")
    return path


def _font(size: int) -> Any:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def _contact_sheet(samples: list[dict], review_dir: Path, video: dict) -> bool:
    if not samples:
        return False
    ids = sorted({0, len(samples) // 2, len(samples) - 1})
    chosen = [samples[i] for i in ids]
    native_w, native_h = max(1, _number(video.get("width"), 4)), max(1, _number(video.get("height"), 3))
    panel_w = 400
    panel_h = max(100, min(500, round(panel_w * native_h / native_w)))
    margin, gap, top = 22, 18, 100
    width = 2 * margin + 3 * panel_w + 2 * gap
    row_h = panel_h + 54
    sheet = Image.new("RGB", (width, top + len(chosen) * row_h + margin), BG)
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 15), "Preprocessing comparison", fill=FG, font=_font(26))
    draw.text((margin, 51), "First, middle and last diagnostic samples; images scaled only for this preview.", fill=MUTED, font=_font(16))
    for column, variant in enumerate(VARIANTS):
        draw.text((margin + column * (panel_w + gap), 77), LABELS[variant], fill=COLORS[variant], font=_font(16))
    for row, sample in enumerate(chosen):
        fid = sample["frame_id"]
        y = top + row * row_h
        for column, variant in enumerate(VARIANTS):
            x = margin + column * (panel_w + gap)
            source = review_dir / variant / _name(fid)
            draw.rectangle((x, y, x + panel_w, y + panel_h), fill="#080e16")
            if source.is_file():
                with Image.open(source) as image:
                    preview = ImageOps.contain(image.convert("RGB"), (panel_w, panel_h), Image.Resampling.LANCZOS)
                    sheet.paste(preview, (x + (panel_w-preview.width)//2, y + (panel_h-preview.height)//2))
            else:
                draw.text((x + 12, y + 20), "Preview unavailable", fill=MUTED, font=_font(16))
            draw.text((x, y + panel_h + 9), f"Frame {fid} | relative time {_time(sample):.3f} s", fill=MUTED, font=_font(15))
    sheet.save(review_dir / "contact_sheet.png")
    return True


def _mask_tints(samples: list[dict], review_dir: Path) -> list[int]:
    """Make file://-safe transparent overlays without changing the input masks."""
    available = []
    for sample in samples:
        fid = int(sample["frame_id"])
        source = review_dir / "masks" / _name(fid)
        if not source.is_file():
            continue
        target = review_dir / "mask_tints" / _name(fid)
        target.parent.mkdir(exist_ok=True)
        with Image.open(source) as mask:
            alpha = mask.convert("L").point(lambda value: 110 if value == 0 else 0)
            tint = Image.new("RGBA", alpha.size, (255, 68, 68, 0))
            tint.putalpha(alpha)
            tint.save(target)
        available.append(fid)
    return available


def _sampling_svg(samples: list[dict], pairs: list[dict], video: dict, path: Path) -> None:
    by_id = {int(f["frame_id"]): f for f in samples}
    end = max([_time(f) for f in samples] +
              [_number(video.get(k)) for k in ("duration_seconds", "last_relative_seconds", "timeline_duration_seconds")] + [.001])
    x = lambda t: 85 + 940 * t / end
    parts = [_svg_base(1100, 230), '<text x="24" y="28" fill="#e9eff6" font-size="19">Diagnostic sampling coverage</text>',
             '<text x="24" y="74">Frames</text><text x="24" y="126">Pairs</text>',
             '<path d="M85,70H1025M85,122H1025" stroke="#34465b"/>']
    for sample in samples:
        tt = _time(sample)
        parts.append(f'<circle cx="{x(tt):.2f}" cy="70" r="3" fill="#84b8fa"><title>Frame {_h(sample["frame_id"])} at {tt:.6f} s</title></circle>')
    for n, pair in enumerate(pairs):
        a, b = by_id.get(int(pair["a"])), by_id.get(int(pair["b"]))
        if a is None or b is None:
            continue
        yy = 112 + (n % 3) * 10
        parts.append(f'<path d="M{x(_time(a)):.2f},{yy}H{x(_time(b)):.2f}" stroke="#79d8b8" stroke-width="3"><title>{_h(pair.get("pair_id", n))}: {_h(pair.get("actual_separation_seconds", "unknown"))} s</title></path>')
    for frac in (0, .25, .5, .75, 1):
        parts.append(f'<text x="{x(end*frac):.2f}" y="169" text-anchor="middle">{end*frac:.3f} s</text>')
    parts.append('<text x="550" y="207" text-anchor="middle">Relative presentation time; short pair segments can overlap at this display scale</text></g></svg>')
    path.write_text("".join(parts), encoding="utf-8")


def write_review_report(summary: dict, plan: dict, quality: list, results: list,
                        review_dir: Path) -> Path:
    """Write a portable Step 2 report without assuming a winning variant."""
    review_dir = Path(review_dir)
    review_dir.mkdir(parents=True, exist_ok=True)
    samples = sorted(plan.get("samples") or [], key=lambda frame: int(frame["frame_id"]))
    pairs = list(plan.get("pairs") or [])
    video = summary.get("video") or {}
    recommendation = summary.get("recommendation") or {}
    variant = recommendation.get("variant")
    proposed = LABELS.get(variant, str(variant)) if variant else "No clear preference"
    reason = recommendation.get("reason") or "Inspect the diagnostics before choosing a preprocessing setting."
    status = recommendation.get("status") or "Awaiting review"
    ordinary = summary.get("ordinary_pair_aggregates") or []
    config = summary.get("config") or {}
    candidate_text = (f"CLAHE clip limit: {config.get('clip_limit', 'see configuration')}; "
                      f"tile grid: {config.get('tile_grid', 'see configuration')}; "
                      f"blur sigma: {config.get('gaussian_sigma', 'see configuration')} pixels.")
    ordinary_table = """
<h2>Ordinary pairs · recommendation basis</h2>
<p>Timestamp-gap stress pairs are excluded from this table and from the automatic recommendation. They remain visible in the all-pair table and individual results.</p>
<div class="table-scroll"><table><thead><tr><th>Variant</th><th>Pairs passing checks</th><th>Fitted pairs</th><th>Median inliers</th><th>Median inlier hull</th><th>Fitted-inlier residual</th></tr></thead><tbody id="ordinary-body"></tbody></table></div>
""" if ordinary else ""
    contact = _contact_sheet(samples, review_dir, video)
    tints = _mask_tints(samples, review_dir)
    _sampling_svg(samples, pairs, video, review_dir / "sampling_timeline.svg")
    warnings = summary.get("warnings") or []
    if isinstance(warnings, str):
        warnings = [warnings]
    warning_html = "".join(f"<li>{_h(item)}</li>" for item in warnings)
    data = {"samples": samples, "pairs": pairs, "quality": quality, "results": results,
            "aggregates": summary.get("aggregates") or [], "ordinary_aggregates": ordinary,
            "mask_frames": tints, "config": config, "video": video}
    body = f"""
<div class="muted">STEP 2 · APPROVAL PENDING</div><h1>Preprocessing diagnostics</h1>
<div class="notice"><strong>Proposed setting: {_h(proposed)}</strong><p>{_h(reason)}</p>
<p class="small">Recommendation status: {_h(status)}. This is a proposal for review; it grants no approval and starts no later stage. The operator may choose a different candidate or leave the choice unresolved.</p></div>
<p>{len(samples):,} distinct diagnostic samples and {len(pairs):,} planned pairs. Every branch uses the same pairs and configured screening rules. These samples are not mosaic keyframes.</p>
<p class="small">Three fixed candidates are compared; no parameter grid search is performed. {_h(candidate_text)} These are candidate settings, not established optimal values.</p>
<h2>Compare matching images</h2><div class="controls"><label>Frame <select id="sample"></select></label>
<label><input id="show-mask" type="checkbox"> Show feature-center exclusion mask</label><button id="previous">Previous</button><button id="next">Next</button></div>
<p id="sample-context" aria-live="polite"></p><div id="images" class="grid"></div>
{('<details><summary>First / middle / last sample contact sheet</summary><img class="wide" src="contact_sheet.png" alt="Three preprocessing branches on first, middle, and last diagnostic samples"></details>') if contact else ''}
{ordinary_table}
<h2>All-pair diagnostics</h2><p>This table includes every planned pair, including timestamp-gap stress pairs. Its denominator can differ from the ordinary-pair recommendation basis above.</p>
<div class="table-scroll"><table><thead><tr><th>Variant</th><th>Pairs passing checks</th><th>Fitted pairs</th><th>Median inliers</th><th>Median inlier hull</th><th>Fitted-inlier residual</th></tr></thead><tbody id="aggregate-body"></tbody></table></div>
<p class="small">A passing pair satisfies configured heuristic checks. A fitted pair can still fail those checks. Residuals are calculated on fitted inliers, not held-out correspondences; their median can omit failed fits.</p>
<h2>Which pairs were used?</h2><img class="wide" src="sampling_timeline.svg" alt="Timeline of all diagnostic samples and pair coverage">
<p>Requested and actual separations are listed separately. Sampling may flag gaps or transitions, but an unsuccessful pair alone does not establish a cut or prove that preprocessing caused a failure.</p>
<div class="table-scroll"><table><thead><tr><th>Pair</th><th>Frame IDs / relative times</th><th>Requested gap</th><th>Actual gap</th><th>Kind / reasons</th><th>Original luminance</th><th>CLAHE</th><th>Blur + CLAHE</th></tr></thead><tbody id="pair-body"></tbody></table></div>
<h2>Interpretation and limits</h2><ul>
<li>These are sample-based diagnostics, not full-video validation, geometric ground truth, or calibrated confidence estimates. Pairs that share frames are not independent trials.</li>
<li>More matches or a smaller fitted-inlier residual do not establish a more accurate map. If all branches fail or evidence is tied, no setting is proven best.</li>
<li>Masks exclude feature centers. Missed objects and descriptor footprints extending outside the valid region remain possible.</li>
<li>Original source images are preserved; enhanced copies support matching. Preview scaling does not change processing coordinates.</li>
{warning_html}</ul><details><summary>Configuration and input metadata</summary><pre id="configuration"></pre></details>
<p><strong>Stop here for review.</strong> Step 3 (tracking and keyframe selection) and mosaic construction have not started. Advance only after explicit approval.</p>
"""
    script = "<script>const DATA=" + _json(data) + ";" + """
const LABELS={raw:'Original luminance',clahe:'CLAHE',gaussian_clahe:'Blur + CLAHE'},VARIANTS=Object.keys(LABELS);
const samples=DATA.samples,select=document.getElementById('sample'),mask=document.getElementById('show-mask');
const fmt=(v,n=3)=>typeof v==='number'&&Number.isFinite(v)?v.toFixed(n):'—';
const pick=(r,keys)=>{for(const k of keys)if(r[k]!==undefined&&r[k]!==null)return r[k];return null;};
const cell=(tr,text,cls)=>{let td=document.createElement('td');td.textContent=text??'—';if(cls)td.className=cls;tr.append(td);return td;};
samples.forEach((s,i)=>select.add(new Option('Frame '+s.frame_id+' · '+fmt(s.relative_seconds??s.timestamp_seconds)+' s',i)));
const qmap=new Map(DATA.quality.map(q=>[q.frame_id+'|'+q.variant,q])),maskFrames=new Set(DATA.mask_frames);
function update(){const grid=document.getElementById('images');grid.replaceChildren();if(!samples.length){document.getElementById('sample-context').textContent='No diagnostic samples are available.';return;}
const s=samples[Number(select.value)],name='frame_'+String(s.frame_id).padStart(6,'0')+'.png';
document.getElementById('sample-context').textContent='Frame '+s.frame_id+' · relative '+fmt(s.relative_seconds??s.timestamp_seconds,6)+' s · source timestamp '+fmt(s.timestamp_seconds,6)+' s · '+s.width+' × '+s.height+' pixels';
VARIANTS.forEach(v=>{const q=qmap.get(s.frame_id+'|'+v)||{},card=document.createElement('div');card.className='card';const title=document.createElement('h3');title.textContent=LABELS[v];
const frame=document.createElement('div');frame.className='frame';const im=document.createElement('img');im.src=v+'/'+name;im.alt=LABELS[v]+' for frame '+s.frame_id;frame.append(im);
if(mask.checked&&maskFrames.has(Number(s.frame_id))){let tint=document.createElement('img');tint.className='tint';tint.src='mask_tints/'+name;tint.alt='Red: excluded feature centers';frame.append(tint);}
const stats=document.createElement('div');stats.className='stats';stats.textContent=(pick(q,['features','features_predicted','feature_count'])??'—')+' eligible features · '+fmt(q.excluded_fraction==null?null:100*q.excluded_fraction,1)+'% excluded';
if(mask.checked&&!maskFrames.has(Number(s.frame_id)))stats.textContent+=' · mask preview unavailable';card.append(title,frame,stats);grid.append(card);});
document.getElementById('previous').disabled=select.selectedIndex===0;document.getElementById('next').disabled=select.selectedIndex===samples.length-1;}
select.onchange=mask.onchange=update;document.getElementById('previous').onclick=()=>{select.selectedIndex--;update();};document.getElementById('next').onclick=()=>{select.selectedIndex++;update();};
if(!samples.length){select.disabled=true;mask.disabled=true;document.getElementById('previous').disabled=true;document.getElementById('next').disabled=true;}
function aggregateTable(rows,target){const body=document.getElementById(target);if(!body)return;rows.forEach(r=>{let tr=document.createElement('tr');cell(tr,LABELS[r.variant]??r.variant);let total=pick(r,['pairs','pair_count','total_pairs']);cell(tr,(pick(r,['diagnostic_passes','passes','passed_pairs'])??'—')+' / '+(total??'—'));cell(tr,pick(r,['fitted_pairs','successful_fits']));cell(tr,fmt(r.median_inliers,1));cell(tr,r.median_inlier_hull_fraction==null?'—':fmt(100*r.median_inlier_hull_fraction,1)+'%');cell(tr,r.median_pair_error_px==null?'—':fmt(r.median_pair_error_px)+' px');body.append(tr);});}
aggregateTable(DATA.aggregates,'aggregate-body');aggregateTable(DATA.ordinary_aggregates,'ordinary-body');
const rmap=new Map(DATA.results.map(r=>[r.pair_id+'|'+r.variant,r])),sampleMap=new Map(samples.map(s=>[Number(s.frame_id),s]));
DATA.pairs.forEach(p=>{let tr=document.createElement('tr');cell(tr,p.pair_id);let frameCell=cell(tr,p.a+' → '+p.b),a=sampleMap.get(Number(p.a)),b=sampleMap.get(Number(p.b));if(a&&b){let times=document.createElement('small');times.textContent=fmt(a.relative_seconds??a.timestamp_seconds)+' → '+fmt(b.relative_seconds??b.timestamp_seconds)+' s';frameCell.append(times);}cell(tr,fmt(p.requested_separation_seconds)+' s');cell(tr,fmt(p.actual_separation_seconds)+' s');
let reasons=Array.isArray(p.reasons)?p.reasons.join('; '):(p.reasons??'');cell(tr,(p.kind??'')+(reasons?' · '+reasons:''));
VARIANTS.forEach(v=>{let r=rmap.get(p.pair_id+'|'+v);if(!r){cell(tr,'Not evaluated','flag');return;}let td=cell(tr,r.diagnostic_pass?'Pass':'Flag',r.diagnostic_pass?'pass':'flag');let detail=document.createElement('small');detail.textContent=(r.inliers??0)+' inliers · '+(r.minimum_inlier_hull_fraction==null?'—':fmt(100*r.minimum_inlier_hull_fraction,1)+'%')+' hull';td.append(detail);let failures=Array.isArray(r.failure_reasons)?r.failure_reasons.join('; '):(r.failure_reasons??'');if(failures){let why=document.createElement('small');why.textContent=failures;td.append(why);}});document.getElementById('pair-body').append(tr);});
document.getElementById('configuration').textContent=JSON.stringify({video:DATA.video,config:DATA.config},null,2);update();
</script>"""
    path = review_dir / "review.html"
    path.write_text(_page("Preprocessing review", body, script), encoding="utf-8")
    return path
