"""Portable review artifacts for sampled motion and adaptive keyframes.

Every graph in this module uses chronological time, never inferred map position.
This module only renders supplied diagnostics; it grants no stage approval.
"""
from __future__ import annotations

import math
from pathlib import Path, PurePosixPath
import statistics

from PIL import Image, ImageDraw, ImageOps

from .report import BG, FG, MUTED, _font, _h, _json, _number, _page, _svg_base


PALETTE = ("#84b8fa", "#79d8b8", "#edbe7d", "#d8a2f1", "#91d2da", "#ef9f9f")


def _asset(value):
    """Accept only assets inside this portable report directory."""
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        return None
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or value.startswith("//"):
        return None
    return str(path)


def _finite(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _time(sample):
    return _number(sample.get("relative_seconds", sample.get("timestamp_seconds")))


def _segment(value):
    return "Unspecified" if value is None else str(value)


def _context(samples):
    by_id = {str(sample["frame_id"]): sample for sample in samples}
    origin = (_number(samples[0].get("timestamp_seconds")) - _time(samples[0])) if samples else 0.0

    def endpoint(record, name):
        sample = by_id.get(str(record.get(name)))
        if sample is not None:
            return _time(sample)
        return _number(record.get(name + "_time"), origin) - origin

    return by_id, endpoint


def _scale(samples, pairs, endpoint):
    times = [_time(sample) for sample in samples]
    times += [endpoint(pair, name) for pair in pairs for name in ("a", "b")]
    low, high = min(times + [0.0]), max(times + [0.0])
    return low, max(high, low + .001)


def _axis(parts, low, high, y, left=100, right=1135):
    for fraction in (0, .25, .5, .75, 1):
        x = left + (right - left) * fraction
        value = low + (high - low) * fraction
        parts.append(f'<path d="M{x:.2f},{y-4}v8" stroke="#657b94"/>')
        parts.append(f'<text x="{x:.2f}" y="{y+24}" text-anchor="middle">{value:.3f} s</text>')


def _motion_timeline(samples, pairs, keyframes, destination):
    _, endpoint = _context(samples)
    low, high = _scale(samples, pairs, endpoint)
    x = lambda t: 100 + 1035 * (t-low)/(high-low)
    parts = [_svg_base(1200, 515),
             '<text x="24" y="29" font-size="20" fill="#e9eff6">Sampled motion, link failures, and keyframe times</text>',
             '<text x="24" y="55">Horizontal position is relative video time. This is not a spatial trajectory.</text>',
             '<text x="18" y="94">Keyframes</text><path d="M100,90H1135" stroke="#34465b"/>']
    for keyframe in keyframes:
        t = _time(keyframe)
        parts.append(f'<circle cx="{x(t):.2f}" cy="90" r="4" fill="#84b8fa"><title>Frame {_h(keyframe.get("frame_id"))}; {t:.6f} s; segment {_h(keyframe.get("segment_id"))}</title></circle>')
    for field, title, top, bottom in (
        ("displacement_fraction", "Pair displacement fraction", 145, 225),
        ("overlap_fraction", "Estimated planar overlap fraction", 285, 365),
    ):
        values = [_finite(pair.get(field)) for pair in pairs]
        values = [value for value in values if value is not None]
        vmin = min([0.0] + values)
        vmax = max([1.0 if field == "overlap_fraction" else .001] + values)
        y = lambda value: bottom - (bottom-top)*(value-vmin)/max(vmax-vmin, .001)
        parts.append(f'<text x="18" y="{top-16}" fill="#e9eff6">{title}</text>')
        for value in (vmin, vmax):
            yy = y(value)
            parts.append(f'<path d="M100,{yy:.2f}H1135" stroke="#34465b"/>')
            parts.append(f'<text x="18" y="{yy+5:.2f}">{value:.4g}</text>')
        groups = {}
        for pair in pairs:
            value = _finite(pair.get(field))
            if value is None:
                continue
            segment = _segment(pair.get("segment_id"))
            groups.setdefault(segment, []).append((endpoint(pair, "b"), value, pair))
        for group in groups.values():
            group.sort(key=lambda item: item[0])
            points = " ".join(f"{x(t):.2f},{y(value):.2f}" for t, value, _ in group)
            parts.append(f'<polyline points="{points}" fill="none" stroke="#79d8b8" stroke-width="1.3"/>')
            for t, value, pair in group:
                if len(group) <= 100 or not pair.get("diagnostic_pass"):
                    color = "#79d8b8" if pair.get("diagnostic_pass") else "#ef9f9f"
                    parts.append(f'<circle cx="{x(t):.2f}" cy="{y(value):.2f}" r="2.5" fill="{color}"><title>{_h(pair.get("a"))} to {_h(pair.get("b"))}: {value:.6g}</title></circle>')
        if not values:
            parts.append(f'<text x="180" y="{(top+bottom)//2}">No finite measurements available.</text>')
    parts.append('<text x="18" y="420">Pair status</text><path d="M100,416H1135" stroke="#34465b"/>')
    for pair in pairs:
        color = "#79d8b8" if pair.get("diagnostic_pass") else "#ef9f9f"
        reasons = pair.get("failure_reasons") or []
        if isinstance(reasons, list):
            reasons = "; ".join(str(value) for value in reasons)
        parts.append(f'<path d="M{x(endpoint(pair,"b")):.2f},409v14" stroke="{color}" stroke-width="2"><title>{_h(pair.get("a"))} to {_h(pair.get("b"))}: {_h("pass" if pair.get("diagnostic_pass") else reasons or "flagged")}</title></path>')
    _axis(parts, low, high, 440)
    parts.append('<text x="600" y="493" text-anchor="middle">Green: passed screening; red: failed or flagged. Missing metrics are not drawn as zero.</text></g></svg>')
    destination.write_text("".join(parts), encoding="utf-8")


def _temporal_graph(samples, keyframes, edges, destination):
    _, endpoint = _context(samples)
    low, high = _scale(samples, edges, endpoint)
    x = lambda t: 100 + 1035 * (t-low)/(high-low)
    segments = list(dict.fromkeys(_segment(row.get("segment_id")) for row in keyframes))
    if not segments:
        segments = list(dict.fromkeys(_segment(row.get("segment_id")) for row in samples))
    positions = {segment: index for index, segment in enumerate(segments)}
    rows = max(1, min(8, len(segments)))
    height = 150 + rows * 42
    y = lambda segment: 80 + (positions.get(_segment(segment), 0) % rows)*42
    parts = [_svg_base(1200, height),
             '<text x="24" y="29" font-size="20" fill="#e9eff6">Chronological keyframe connections by segment</text>',
             '<text x="24" y="54">Rows and colors separate segments for display; they are not map coordinates.</text>']
    for segment in segments:
        members = [sample for sample in samples if _segment(sample.get("segment_id")) == segment]
        if members:
            a, b = min(_time(row) for row in members), max(_time(row) for row in members)
            color = PALETTE[positions[segment] % len(PALETTE)]
            parts.append(f'<path d="M{x(a):.2f},{y(segment)}H{x(b):.2f}" stroke="{color}" stroke-opacity=".28" stroke-width="8"><title>Segment {_h(segment)}</title></path>')
    for edge in edges:
        verified = bool(edge.get("directly_verified") and edge.get("diagnostic_pass"))
        color = "#79d8b8" if verified else "#edbe7d"
        dash = "" if verified else ' stroke-dasharray="5 4"'
        parts.append(f'<path d="M{x(endpoint(edge,"a")):.2f},{y(edge.get("segment_id"))}H{x(endpoint(edge,"b")):.2f}" stroke="{color}" stroke-width="2"{dash}><title>{_h(edge.get("a"))} to {_h(edge.get("b"))}: {_h("directly verified, passed" if verified else "not a directly verified passing edge")}</title></path>')
    for keyframe in keyframes:
        segment = _segment(keyframe.get("segment_id"))
        color = PALETTE[positions.get(segment, 0) % len(PALETTE)]
        parts.append(f'<circle cx="{x(_time(keyframe)):.2f}" cy="{y(segment)}" r="4" fill="{color}"><title>Frame {_h(keyframe.get("frame_id"))}; segment {_h(segment)}</title></circle>')
    if not keyframes:
        parts.append('<text x="180" y="95">No keyframes were supplied.</text>')
    _axis(parts, low, high, 86 + rows*42)
    parts.append(f'<text x="600" y="{height-9}" text-anchor="middle">Solid green edges: directly verified and passed. Dashed amber: unverified or flagged. No loop closure or global optimization.</text></g></svg>')
    destination.write_text("".join(parts), encoding="utf-8")


def _contact_sheet(keyframes, out_dir):
    available = [row for row in keyframes if _asset(row.get("thumbnail_path"))
                 and (out_dir/_asset(row["thumbnail_path"])).is_file()]
    if not available:
        return False
    count = min(6, len(available))
    indices = sorted({round(i*(len(available)-1)/max(1,count-1)) for i in range(count)})
    chosen = [available[i] for i in indices]
    panel_w, panel_h, gap, margin = 370, 280, 18, 22
    rows = math.ceil(len(chosen)/3)
    sheet = Image.new("RGB", (3*panel_w+2*gap+2*margin, 92+rows*(panel_h+62)), BG)
    draw = ImageDraw.Draw(sheet)
    draw.text((margin,18), "Keyframe inspection samples", fill=FG, font=_font(26))
    draw.text((margin,53), "Evenly spaced through available keyframe thumbnails; display scaling only.", fill=MUTED, font=_font(16))
    for i, row in enumerate(chosen):
        x, y = margin+(i%3)*(panel_w+gap), 86+(i//3)*(panel_h+62)
        draw.rectangle((x,y,x+panel_w,y+panel_h),fill="#080e16")
        with Image.open(out_dir/_asset(row["thumbnail_path"])) as original:
            image = ImageOps.contain(original.convert("RGB"),(panel_w,panel_h),Image.Resampling.LANCZOS)
        sheet.paste(image,(x+(panel_w-image.width)//2,y+(panel_h-image.height)//2))
        draw.text((x,y+panel_h+8), f"Frame {row.get('frame_id')} | {_time(row):.3f} s",fill=FG,font=_font(16))
        draw.text((x,y+panel_h+31),f"Segment {_segment(row.get('segment_id'))}",fill=MUTED,font=_font(15))
    sheet.save(out_dir/"tracking_contact_sheet.png")
    return True


def write_tracking_report(summary, samples, pairs, keyframes, edges, out_dir):
    """Render a sampled Step 3 review, including explicit failed-link records."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True,exist_ok=True)
    samples = sorted([dict(row) for row in samples],key=lambda row:int(row["frame_id"]))
    keyframes = sorted([dict(row) for row in keyframes],key=lambda row:int(row["frame_id"]))
    pairs = [dict(row) for row in pairs]
    edges = [dict(row) for row in edges]
    supplied_events = summary.get("keyframe_verification_events")
    verification_events = [dict(row) for row in (edges if supplied_events is None else supplied_events)]
    verification_note = (
        "Passing and failed direct checks are retained here. A failed coarse check may be subdivided into shorter checks; its failure is not itself an unresolved segment break."
        if supplied_events is not None else
        "A complete direct-attempt log was not supplied. This table falls back to the supplied edges; failed attempts absent from that input cannot be inspected here."
    )
    for row in pairs:
        row["preview_path"] = _asset(row.get("preview_path"))
    for row in verification_events:
        row["preview_path"] = _asset(row.get("preview_path"))
    for row in keyframes:
        row["thumbnail_path"] = _asset(row.get("thumbnail_path"))
    _motion_timeline(samples,pairs,keyframes,out_dir/"motion_timeline.svg")
    _temporal_graph(samples,keyframes,edges,out_dir/"temporal_keyframe_graph.svg")
    contact = _contact_sheet(keyframes,out_dir)
    counts = summary.get("counts") or {}
    segment_count = len({_segment(row.get("segment_id")) for row in samples})
    values = [("Analyzed samples",counts.get("sampled_frames",len(samples))),
              ("Source frames",counts.get("source_frames","Not supplied")),
              ("Adjacent pairs",counts.get("adjacent_pairs",len(pairs))),
              ("Passed adjacent pairs",counts.get("passed_pairs",sum(bool(row.get("diagnostic_pass")) for row in pairs))),
              ("Flagged adjacent pairs",counts.get("failed_pairs",sum(not row.get("diagnostic_pass") for row in pairs))),
              ("Keyframes",counts.get("keyframes",len(keyframes))),
              ("Segments",counts.get("segments",segment_count)),
              ("Verified keyframe edges",counts.get("verified_keyframe_edges",sum(bool(row.get("directly_verified") and row.get("diagnostic_pass")) for row in edges)))]
    for key, label in (("subdivided_checks", "Subdivided direct checks"),
                       ("unresolved_keyframe_links", "Unresolved keyframe links")):
        if key in counts:
            values.append((label, counts[key]))
    cards = "".join(f'<div class="card"><strong>{_h(label)}</strong>{_h(value)}</div>' for label,value in values)
    intervals = [_time(b)-_time(a) for a,b in zip(samples,samples[1:]) if _time(b)>_time(a)]
    interval_text = (f"The median observed interval between analyzed samples is {statistics.median(intervals):.6g} seconds."
                     if intervals else "Fewer than two analyzed samples are available.")
    limits = summary.get("limitations") or []
    if isinstance(limits,str):
        limits = [limits]
    limits_html = "".join(f"<li>{_h(value)}</li>" for value in limits)
    data = {"samples":samples,"pairs":pairs,"keyframes":keyframes,"edges":edges,
            "verification_events":verification_events,"summary":summary}
    contact_html = ('<details><summary>Keyframe contact sheet</summary><img class="wide" src="tracking_contact_sheet.png" alt="Keyframes sampled evenly through available thumbnails"></details>' if contact else '')
    body = f"""
<style>.preview{{max-height:650px;object-fit:contain;background:#080e16}}.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px}}.gallery img{{width:100%;height:160px;object-fit:contain;background:#080e16}}.gallery button{{width:100%;text-align:left;border:1px solid #34465b}}.gallery small{{display:block;color:#acbdcd}}.empty{{padding:30px;background:#192637;color:#acbdcd}}.lookup .card{{font-size:19px}}.lookup strong{{margin-bottom:7px}}</style>
<div class="muted">STEP 3 · APPROVAL PENDING</div><h1>Sampled motion and adaptive keyframes</h1>
<div class="notice"><strong>Review this stage before advancing.</strong><p>This report covers sampled-frame motion, failed links, temporal segments, and proposed keyframes. It grants no approval. Global alignment, loop closure, an optimized mosaic, and every-frame map registration are not part of this result.</p></div>
<p>{_h(interval_text)} Sampling does not establish geometry for every source frame. IDs and timestamps below refer to the analyzed source frames.</p>
<div class="lookup">{cards}</div>
<h2>Motion, failures, and keyframe times</h2><img class="wide" src="motion_timeline.svg" alt="Chronological displacement, overlap, failed links, and keyframe events">
<p>Pair overlap and displacement are local planar-fit diagnostics. The timeline and adjacent-pair counts cover sampled-neighbor checks only; direct keyframe verification attempts are listed separately below. Flagged links mark uncertainty; segment IDs show where the supplied tracking result splits the sequence. They do not imply that separate segments are aligned to each other.</p>
<h2>Inspect adjacent-pair and keyframe-check previews</h2><p>Previews are an inspection subset, labelled by check type. Separate diagnostic tables retain all supplied adjacent pairs and direct keyframe attempts, including failed fits.</p>
<div class="controls"><label>Pair preview <select id="preview-pair"></select></label></div><p id="preview-context"></p><div id="preview-image"></div>
<h2>Chronological keyframe graph</h2><img class="wide" src="temporal_keyframe_graph.svg" alt="Keyframe links placed by relative video time and temporal segment">
<p>This is a temporal graph, not a flight trajectory. A directly verified local edge is not evidence of globally consistent map placement.</p>
<h2>Keyframe thumbnails and reasons</h2><div class="controls"><label>Keyframe <select id="keyframe"></select></label><button id="kf-previous">Previous</button><button id="kf-next">Next</button></div>
<p id="keyframe-context"></p><div id="keyframe-image"></div>{contact_html}
<details><summary>Browse keyframe thumbnails</summary><div class="controls"><button id="gallery-previous">Previous page</button><span id="gallery-page"></span><button id="gallery-next">Next page</button></div><div id="gallery" class="gallery"></div></details>
<h2>Keyframe selection record</h2><div class="controls"><button id="kf-record-previous">Previous page</button><span id="kf-record-page"></span><button id="kf-record-next">Next page</button></div>
<div class="table-scroll"><table><thead><tr><th>Source frame ID</th><th>Source timestamp</th><th>Relative time</th><th>Segment</th><th>Selection reasons</th><th>Edge from</th></tr></thead><tbody id="keyframe-table"></tbody></table></div>
<h2>Find an analyzed source frame</h2><div class="controls"><label>Frame ID <input id="sample-id" type="number" step="1"></label><button id="sample-find">Find</button><label>Sample order <input id="sample-slider" type="range" min="0" max="{max(0,len(samples)-1)}" value="0"></label></div>
<p id="sample-note" aria-live="polite"></p><div id="sample-details" class="lookup"></div>
<h2>Adjacent sampled-pair diagnostics</h2><div class="controls"><label>Status <select id="pair-filter"><option value="all">All adjacent pairs</option><option value="flag">Flagged / failed</option><option value="pass">Passed</option></select></label>
<label>Segment <select id="segment-filter"><option value="all">All segments</option></select></label><button id="pair-previous">Previous page</button><span id="pair-page"></span><button id="pair-next">Next page</button></div>
<div class="table-scroll"><table><thead><tr><th>Frames / relative times</th><th>Actual interval</th><th>Segment / method</th><th>Status</th><th>Inliers / ratio</th><th>Inlier hull</th><th>Fitted residual</th><th>Overlap / displacement</th><th>Failure reasons</th></tr></thead><tbody id="pair-table"></tbody></table></div>
<h2>Direct keyframe verification attempts</h2><p>{_h(verification_note)} This table is separate from adjacent-pair diagnostics and from the accepted edges drawn in the temporal graph. Action labels distinguish accepted checks, coarse checks subdivided for another attempt, and unresolved breaks. A leaf is a check with no further subdivision. Missing action or leaf labels in older reports remain unknown. Unverified or flagged checks are not accepted as direct geometric evidence.</p>
<p id="verification-counts"></p><div class="controls"><label>Check status <select id="verification-filter"><option value="all">All direct attempts</option><option value="flag">Flagged / failed</option><option value="pass">Passed</option></select></label><button id="verification-previous">Previous page</button><span id="verification-page"></span><button id="verification-next">Next page</button></div>
<div class="table-scroll"><table><thead><tr><th>Frame IDs</th><th>Relative times</th><th>Segment</th><th>Method</th><th>Direct verification</th><th>Status</th><th>Action</th><th>Leaf</th><th>Inliers</th><th>Selection reasons</th><th>Failure reasons</th><th>Preview</th></tr></thead><tbody id="edge-table"></tbody></table></div>
<h2>Coordinates and limits</h2><ul><li>Coordinates refer to the decoded, unrotated source raster. Preview resizing is for display only. No geographic position, physical scale, or drift-corrected coordinates are inferred.</li>
<li>Fitted-inlier residuals, match support, and overlap estimates are screening diagnostics, not independently measured map accuracy. A failed fit does not prove that two images have no overlap.</li>
<li>No reliable transform is established for unprocessed source frames or unresolved links by this report. A failed coarse check may be recovered through accepted shorter links.</li>{limits_html}</ul>
<details><summary>Source, configuration, coverage, and counts</summary><pre id="metadata"></pre></details>
<p><strong>Approval remains pending.</strong> Inspect representative successful and failed pairs, segment boundaries, and keyframe reasons before advancing to another stage.</p>
"""
    script = "<script>const DATA="+_json(data)+";"+"""
const samples=DATA.samples,pairs=DATA.pairs,kfs=DATA.keyframes,edges=DATA.edges,verificationEvents=DATA.verification_events;
const fmt=(v,n=3)=>typeof v==='number'&&Number.isFinite(v)?v.toFixed(n):'—';
const seg=v=>v==null?'Unspecified':String(v),reasons=v=>Array.isArray(v)?v.join('; '):(v??'');
const actionLabel=e=>({accepted:'Accepted',subdivide:'Subdivided into shorter checks',unresolved_break:'Unresolved break'}[e.action]??e.action??'Not recorded');
const leafLabel=e=>e.is_leaf===true?'yes':e.is_leaf===false?'no':'not recorded';
const pct=v=>v==null?'—':fmt(100*v,1)+'%',smap=new Map(samples.map(s=>[String(s.frame_id),s]));
const origin=samples.length?(samples[0].timestamp_seconds??0)-(samples[0].relative_seconds??0):0;
function time(r,key){const s=smap.get(String(r[key]));return s?(s.relative_seconds??s.timestamp_seconds):(r[key+'_time']==null?null:r[key+'_time']-origin);}
function td(row,value,cls){const c=document.createElement('td');c.textContent=value??'—';if(cls)c.className=cls;row.append(c);return c;}
function picture(target,path,alt){target.replaceChildren();if(!path){let p=document.createElement('p');p.className='empty';p.textContent='No preview was generated for this record.';target.append(p);return;}let image=document.createElement('img');image.className='wide preview';image.src=path;image.alt=alt;image.onerror=()=>{target.replaceChildren();let p=document.createElement('p');p.className='empty';p.textContent='The preview file is unavailable: '+path;target.append(p);};target.append(image);}
document.getElementById('metadata').textContent=JSON.stringify(DATA.summary,null,2);
const previewSelect=document.getElementById('preview-pair'),previewPairs=[...pairs.map(p=>({...p,preview_category:'Adjacent sampled pair'})),...verificationEvents.map((p,i)=>({...p,preview_category:'Direct keyframe check',verification_index:i}))].filter(p=>p.preview_path);
previewPairs.forEach((p,i)=>previewSelect.add(new Option(p.preview_category+' · '+p.a+' → '+p.b+' · '+fmt(time(p,'a'))+'–'+fmt(time(p,'b'))+' s · '+(p.diagnostic_pass?'pass':'flag')+(p.verification_index!==undefined?' · '+actionLabel(p):''),i)));
function preview(){if(!previewPairs.length){previewSelect.disabled=true;document.getElementById('preview-context').textContent='No adjacent-pair or direct-check previews were supplied. Diagnostics remain available below.';picture(document.getElementById('preview-image'),null,'');return;}const p=previewPairs[Number(previewSelect.value)],ta=time(p,'a'),tb=time(p,'b'),dt=p.dt??(ta!=null&&tb!=null?tb-ta:null);document.getElementById('preview-context').textContent=p.preview_category+' · frames '+p.a+' → '+p.b+' · source timestamps '+fmt(smap.get(String(p.a))?.timestamp_seconds??p.a_time,6)+' → '+fmt(smap.get(String(p.b))?.timestamp_seconds??p.b_time,6)+' s · interval '+fmt(dt,6)+' s · segment '+seg(p.segment_id)+' · '+(p.method??'')+' · '+(p.inliers??0)+' inliers'+(p.verification_index!==undefined?' · action: '+actionLabel(p)+' · leaf: '+leafLabel(p):'')+(reasons(p.selection_reasons)?' · selection: '+reasons(p.selection_reasons):'')+(reasons(p.failure_reasons)?' · failure: '+reasons(p.failure_reasons):'');picture(document.getElementById('preview-image'),p.preview_path,p.preview_category+' '+p.a+' to '+p.b+' matching or warp inspection');}
previewSelect.onchange=preview;preview();
const kfSelect=document.getElementById('keyframe');kfs.forEach((k,i)=>kfSelect.add(new Option('Frame '+k.frame_id+' · '+fmt(k.relative_seconds??k.timestamp_seconds)+' s · segment '+seg(k.segment_id),i)));
function showKf(){if(!kfs.length){kfSelect.disabled=true;document.getElementById('kf-previous').disabled=true;document.getElementById('kf-next').disabled=true;document.getElementById('keyframe-context').textContent='No keyframes were supplied.';picture(document.getElementById('keyframe-image'),null,'');return;}let k=kfs[Number(kfSelect.value)];document.getElementById('keyframe-context').textContent='Frame '+k.frame_id+' · source timestamp '+fmt(k.timestamp_seconds,6)+' s · relative '+fmt(k.relative_seconds??k.timestamp_seconds,6)+' s · segment '+seg(k.segment_id)+' · reasons: '+(reasons(k.reasons)||'not supplied');picture(document.getElementById('keyframe-image'),k.thumbnail_path,'Keyframe '+k.frame_id);document.getElementById('kf-previous').disabled=kfSelect.selectedIndex===0;document.getElementById('kf-next').disabled=kfSelect.selectedIndex===kfs.length-1;}
kfSelect.onchange=showKf;document.getElementById('kf-previous').onclick=()=>{kfSelect.selectedIndex--;showKf();};document.getElementById('kf-next').onclick=()=>{kfSelect.selectedIndex++;showKf();};showKf();
let galleryPage=0;function gallery(){const container=document.getElementById('gallery');container.replaceChildren();const pages=Math.max(1,Math.ceil(kfs.length/12));galleryPage=Math.min(galleryPage,pages-1);document.getElementById('gallery-page').textContent='Page '+(galleryPage+1)+' / '+pages+' · '+kfs.length+' keyframes';document.getElementById('gallery-previous').disabled=galleryPage===0;document.getElementById('gallery-next').disabled=galleryPage===pages-1;kfs.slice(galleryPage*12,(galleryPage+1)*12).forEach((k,offset)=>{const button=document.createElement('button');if(k.thumbnail_path){const im=document.createElement('img');im.loading='lazy';im.src=k.thumbnail_path;im.alt='Keyframe '+k.frame_id;button.append(im);}const title=document.createElement('span');title.textContent='Frame '+k.frame_id+' · '+fmt(k.relative_seconds??k.timestamp_seconds)+' s';const why=document.createElement('small');why.textContent='Segment '+seg(k.segment_id)+' · '+(reasons(k.reasons)||'no reason supplied');button.append(title,why);button.onclick=()=>{kfSelect.selectedIndex=galleryPage*12+offset;showKf();document.getElementById('keyframe-context').scrollIntoView({block:'center'});};container.append(button);});}document.getElementById('gallery-previous').onclick=()=>{galleryPage--;gallery();};document.getElementById('gallery-next').onclick=()=>{galleryPage++;gallery();};gallery();
let keyframePage=0;function keyframeTable(){const body=document.getElementById('keyframe-table');body.replaceChildren();const pages=Math.max(1,Math.ceil(kfs.length/50));keyframePage=Math.min(keyframePage,pages-1);kfs.slice(keyframePage*50,(keyframePage+1)*50).forEach(k=>{const row=document.createElement('tr');td(row,k.frame_id);td(row,fmt(k.timestamp_seconds,6)+' s');td(row,fmt(k.relative_seconds??k.timestamp_seconds,6)+' s');td(row,seg(k.segment_id));td(row,reasons(k.reasons)||'not supplied');td(row,k.edge_from==null?'—':typeof k.edge_from==='object'?JSON.stringify(k.edge_from):k.edge_from);body.append(row);});document.getElementById('kf-record-page').textContent='Page '+(keyframePage+1)+' / '+pages+' · '+kfs.length+' keyframes';document.getElementById('kf-record-previous').disabled=keyframePage===0;document.getElementById('kf-record-next').disabled=keyframePage===pages-1;}document.getElementById('kf-record-previous').onclick=()=>{keyframePage--;keyframeTable();};document.getElementById('kf-record-next').onclick=()=>{keyframePage++;keyframeTable();};keyframeTable();
const slider=document.getElementById('sample-slider'),sampleInput=document.getElementById('sample-id'),samplePositions=new Map(samples.map((s,i)=>[String(s.frame_id),i]));
function sample(i){const target=document.getElementById('sample-details');target.replaceChildren();if(!samples.length){document.getElementById('sample-note').textContent='No analyzed samples were supplied.';slider.disabled=true;sampleInput.disabled=true;document.getElementById('sample-find').disabled=true;return;}const s=samples[i];slider.value=i;sampleInput.value=s.frame_id;document.getElementById('sample-note').textContent='Analyzed sample '+(i+1)+' of '+samples.length+'; source frames between analyzed samples are not localized here.';[['Frame ID',s.frame_id],['Source timestamp (s)',fmt(s.timestamp_seconds,6)],['Relative timestamp (s)',fmt(s.relative_seconds??s.timestamp_seconds,6)],['Segment',seg(s.segment_id)],['Status',s.status??'not supplied'],['Keyframe',s.keyframe?'yes':'no'],['Blur score',fmt(s.blur_score)]].forEach(([label,value])=>{let card=document.createElement('div');card.className='card';let strong=document.createElement('strong');strong.textContent=label;let span=document.createElement('span');span.textContent=value;card.append(strong,span);target.append(card);});}
slider.oninput=()=>sample(Number(slider.value));document.getElementById('sample-find').onclick=()=>{const index=samplePositions.get(String(Number(sampleInput.value)));if(index===undefined){document.getElementById('sample-details').replaceChildren();document.getElementById('sample-note').textContent='That source frame was not included among the analyzed samples.';}else sample(index);};sampleInput.onkeydown=e=>{if(e.key==='Enter')document.getElementById('sample-find').click();};sample(0);
const statusFilter=document.getElementById('pair-filter'),segmentFilter=document.getElementById('segment-filter');[...new Set(pairs.map(p=>seg(p.segment_id)))].forEach(s=>segmentFilter.add(new Option(s,s)));let pairPage=0;
function pairTable(){const selected=pairs.filter(p=>(statusFilter.value==='all'||(statusFilter.value==='pass')===Boolean(p.diagnostic_pass))&&(segmentFilter.value==='all'||segmentFilter.value===seg(p.segment_id)));const pages=Math.max(1,Math.ceil(selected.length/50));pairPage=Math.min(pairPage,pages-1);const body=document.getElementById('pair-table');body.replaceChildren();selected.slice(pairPage*50,(pairPage+1)*50).forEach(p=>{const row=document.createElement('tr'),frames=td(row,p.a+' → '+p.b);const times=document.createElement('small');times.textContent=fmt(time(p,'a'),6)+' → '+fmt(time(p,'b'),6)+' s';frames.append(times);td(row,fmt(p.dt,6)+' s');td(row,seg(p.segment_id)+' / '+(p.method??'—'));td(row,(p.diagnostic_pass?'Pass':'Flag')+(p.fitted===false?' · no fit':''),p.diagnostic_pass?'pass':'flag');td(row,(p.inliers??0)+' / '+pct(p.inlier_ratio));td(row,pct(p.minimum_inlier_hull_fraction));td(row,p.median_symmetric_error_px==null?'—':fmt(p.median_symmetric_error_px)+' px');td(row,pct(p.overlap_fraction)+' / '+fmt(p.displacement_fraction,4));td(row,reasons(p.failure_reasons)||'—');body.append(row);});document.getElementById('pair-page').textContent='Page '+(pairPage+1)+' / '+pages+' · '+selected.length+' pairs';document.getElementById('pair-previous').disabled=pairPage===0;document.getElementById('pair-next').disabled=pairPage===pages-1;}
statusFilter.onchange=segmentFilter.onchange=()=>{pairPage=0;pairTable();};document.getElementById('pair-previous').onclick=()=>{pairPage--;pairTable();};document.getElementById('pair-next').onclick=()=>{pairPage++;pairTable();};pairTable();
const edgeBody=document.getElementById('edge-table'),verificationFilter=document.getElementById('verification-filter');let verificationPage=0;
document.getElementById('verification-counts').textContent=verificationEvents.length+' direct attempts supplied · '+verificationEvents.filter(e=>e.diagnostic_pass).length+' passed · '+verificationEvents.filter(e=>!e.diagnostic_pass).length+' flagged / failed. Failed-attempt counts are not segment-break counts; subdivided checks can recover through shorter accepted links. These counts do not change the adjacent-pair totals.';
function verificationTable(){const selected=verificationEvents.map((event,index)=>({event,index})).filter(({event})=>verificationFilter.value==='all'||(verificationFilter.value==='pass')===Boolean(event.diagnostic_pass));const pages=Math.max(1,Math.ceil(selected.length/50));verificationPage=Math.min(verificationPage,pages-1);edgeBody.replaceChildren();selected.slice(verificationPage*50,(verificationPage+1)*50).forEach(({event:e,index})=>{const row=document.createElement('tr');td(row,e.a+' → '+e.b);td(row,fmt(time(e,'a'),6)+' → '+fmt(time(e,'b'),6)+' s');td(row,seg(e.segment_id));td(row,e.method??'—');td(row,e.directly_verified?'yes':'no',e.directly_verified?'pass':'flag');td(row,e.diagnostic_pass?'Pass':'Flag',e.diagnostic_pass?'pass':'flag');td(row,actionLabel(e));td(row,leafLabel(e));td(row,e.inliers??'—');td(row,reasons(e.selection_reasons)||'—');td(row,reasons(e.failure_reasons)||'—');const cell=td(row,'');const previewIndex=previewPairs.findIndex(p=>p.verification_index===index);if(previewIndex>=0){const button=document.createElement('button');button.textContent='Inspect check';button.onclick=()=>{previewSelect.selectedIndex=previewIndex;preview();document.getElementById('preview-context').scrollIntoView({block:'center'});};cell.append(button);}else cell.textContent='Not generated';edgeBody.append(row);});if(!selected.length){const row=document.createElement('tr'),cell=td(row,'No direct verification attempts match this filter.');cell.colSpan=12;edgeBody.append(row);}document.getElementById('verification-page').textContent='Page '+(verificationPage+1)+' / '+pages+' · '+selected.length+' attempts';document.getElementById('verification-previous').disabled=verificationPage===0;document.getElementById('verification-next').disabled=verificationPage===pages-1;}
verificationFilter.onchange=()=>{verificationPage=0;verificationTable();};document.getElementById('verification-previous').onclick=()=>{verificationPage--;verificationTable();};document.getElementById('verification-next').onclick=()=>{verificationPage++;verificationTable();};verificationTable();
</script>"""
    path = out_dir/"review.html"
    path.write_text(_page("Sampled motion and keyframe review",body,script),encoding="utf-8")
    return path
