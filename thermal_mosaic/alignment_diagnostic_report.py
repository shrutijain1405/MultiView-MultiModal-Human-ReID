from __future__ import annotations

import html
import json
import math
from pathlib import Path, PurePosixPath


VARIANTS = ("direct", "initial", "published", "candidate")
LABELS = {"direct": "Direct pair fit", "initial": "Initial layout",
          "published": "Published layout", "candidate": "Solver candidate"}
COLORS = {"direct": "#147d63", "initial": "#b46912", "published": "#1765ba", "candidate": "#9144b4"}


def _h(value):
    return html.escape(str(value), quote=True)


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json(value):
    return json.dumps(_clean(value), ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def _asset(value):
    if not isinstance(value, str) or not value or ":" in value or "\\" in value:
        return None
    path = PurePosixPath(value)
    return None if path.is_absolute() or ".." in path.parts else str(path)


def _number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


def _fmt(value):
    number = _number(value)
    return "unavailable" if number is None else f"{number:.6g}"


def _time(value):
    number = _number(value)
    if number is None:
        return "time unavailable"
    sign = "−" if number < 0 else ""
    minutes, seconds = divmod(abs(number), 60)
    return f"{sign}{int(minutes):02d}:{seconds:06.3f} ({number:.6g} s)"


def _stat(row, metric="p90_fraction"):
    if not isinstance(row, dict) or not row.get("available"):
        return None
    return _number(row.get(metric))


def _svg_start(width, height, label):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{_h(label)}"><rect width="100%" height="100%" fill="#ffffff"/>'


def _timeline(components, runs):
    valid = [row for row in runs if _number(row.get("start_seconds")) is not None and _number(row.get("end_seconds")) is not None]
    if not valid:
        return '<p class="empty">Detailed component timeline runs are unavailable. Component time ranges below do not establish continuous coverage.</p>'
    ids = [str(row["component_id"]) for row in components]
    ids += [str(row["component_id"]) for row in valid if str(row["component_id"]) not in ids]
    ids = list(dict.fromkeys(ids))
    positions = {identifier: index for index, identifier in enumerate(ids)}
    low = min(row["start_seconds"] for row in valid)
    high = max(row["end_seconds"] for row in valid)
    span = max(high-low, 1e-9)
    width, height = 1100, 85+34*len(ids)
    x = lambda value: 145+920*(value-low)/span
    parts = [_svg_start(width, height, "Component membership over source-video time")]
    for identifier, index in positions.items():
        y = 28+34*index
        parts.append(f'<text x="12" y="{y+5}" fill="#26374a" font-size="15">Component {_h(identifier)}</text><path d="M145,{y}H1065" stroke="#e4eaf1"/>')
    for row in valid:
        identifier = str(row["component_id"])
        y = 28+34*positions[identifier]
        xa, xb = x(row["start_seconds"]), x(row["end_seconds"])
        title = f'Component {identifier}; frames {row.get("start_frame_id")}–{row.get("end_frame_id")}; {_time(row["start_seconds"])} to {_time(row["end_seconds"])}; {row.get("keyframe_count", "unknown")} keyframes'
        parts.append(f'<rect data-component="{_h(identifier)}" x="{xa:.4f}" y="{y-7}" width="{max(xb-xa,2):.4f}" height="14" rx="3" fill="hsl({positions[identifier]*137.5%360:.1f},55%,43%)"><title>{_h(title)}</title></rect>')
    y = height-37
    for index in range(6):
        value = low+(high-low)*index/5
        parts.append(f'<text x="{x(value):.4f}" y="{y}" text-anchor="middle" font-size="13" fill="#516174">{value:.4g}s</text>')
    parts.append(f'<text x="605" y="{height-10}" text-anchor="middle" font-size="14" fill="#516174">Time relative to the input video start</text></svg>')
    return "".join(parts)


def _residual_plot(frames, metric):
    points = []
    for row in frames:
        time = _number(row.get("relative_seconds"))
        if time is None:
            continue
        for variant in VARIANTS:
            value = _stat((row.get("residuals") or {}).get(variant), metric)
            if value is not None and value >= 0:
                points.append((time, value, variant, row))
    if not points:
        return '<p class="empty">No available dimension-normalized incident-match residuals for this metric.</p>'
    low, high = min(p[0] for p in points), max(p[0] for p in points)
    peak = max(p[1] for p in points)
    peak = max(peak*1.05 if peak < 1e300 else peak, 1e-9)
    x = lambda value: 100+950*(value-low)/max(high-low, 1e-9)
    y = lambda value: 272-220*(value/peak)
    parts = [_svg_start(1100, 340, "Residuals of matches involving each keyframe, percent of image diagonal")]
    for index in range(6):
        value = peak*index/5
        parts.append(f'<path d="M100,{y(value):.4f}H1050" stroke="#e4eaf1"/><text class="residual-y-label" data-tick-index="{index}" x="90" y="{y(value)+4:.4f}" text-anchor="end" font-size="13" fill="#516174">{value*100:.3g}%</text>')
        value = low+(high-low)*index/5
        parts.append(f'<text x="{x(value):.4f}" y="298" text-anchor="middle" font-size="13" fill="#516174">{value:.4g}s</text>')
    parts.append('<text x="575" y="327" text-anchor="middle" font-size="14" fill="#516174">Time of the keyframe involved in the matches; not a localized error diagnosis</text>')
    for variant in VARIANTS:
        parts.append(f'<g class="residual-series" data-variant="{variant}">')
        for time, value, _, row in sorted((p for p in points if p[2] == variant), key=lambda point: point[0]):
            title = f'{LABELS[variant]}: frame {row.get("frame_id")}, component {row.get("component_id")}, {_time(time)}, {value*100:.6g}% of diagonal, {row.get("incident_edge_count", "unknown")} incident edges'
            parts.append(f'<circle data-frame="{_h(row.get("frame_id"))}" data-residual-value="{value!r}" cx="{x(time):.4f}" cy="{y(value):.4f}" r="2.6" fill="{COLORS[variant]}" opacity=".68"><title>{_h(title)}</title></circle>')
        parts.append('</g>')
    parts.append('</svg>')
    return "".join(parts)


def _component_rows(components):
    rows = []
    for component in components:
        optimization = component.get("optimization") or {}
        accepted = optimization.get("accepted")
        acceptance = "accepted" if accepted is True else "not accepted" if accepted is False else "not recorded"
        success = optimization.get("success")
        convergence = "yes" if success is True else "no" if success is False else "not recorded"
        residuals = component.get("residuals") or {}
        metrics = []
        for variant in VARIANTS:
            value = _stat(residuals.get(variant))
            metrics.append(f'<span class="metric"><b style="color:{COLORS[variant]}">{LABELS[variant]}</b> '+("unavailable" if value is None else f'{value*100:.5g}%')+'</span>')
        rows.append(f'<tr><td><b>{_h(component.get("component_id"))}</b><br>{_h(component.get("count", len(component.get("node_ids", []))))} keyframes</td><td>{_h(_time(component.get("start_seconds")))}<br>to {_h(_time(component.get("end_seconds")))}</td><td><b>{_h(component.get("status", "not recorded"))}</b><br>Initialization: {_h(component.get("initialization_model", "not recorded"))}</td><td>Numerical convergence: {convergence}<br>Candidate: <b>{acceptance}</b><br>Evaluations: {_h(optimization.get("nfev", "not recorded"))}<br>{_h(optimization.get("message") or "No termination message supplied.")}</td><td>{"".join(metrics)}</td></tr>')
    return "".join(rows)


def write_alignment_diagnostic_report(report, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = _clean(report)
    if not isinstance(data, dict):
        raise TypeError("Diagnostic report must be a dictionary.")
    for item in (data.get("assets") or {}).values():
        if isinstance(item, dict):
            item["thumbnail_path"] = _asset(item.get("thumbnail_path"))
            if "preview_path" in item:
                item["preview_path"] = _asset(item["preview_path"])
    for row in data.get("bridge_examples") or []:
        row["preview_path"] = _asset(row.get("preview_path"))
    connectivity = data.get("connectivity") or {}
    for row in connectivity.get("cross_component_attempts") or []:
        row["preview_path"] = _asset(row.get("preview_path"))
    validation = data.get("validation") or {}
    supported = data.get("schema_version") == 1
    components = data.get("components") or []
    frames = data.get("frames") or []
    warnings = validation.get("warnings") or []
    warning_html = "".join(f"<li>{_h(item)}</li>" for item in warnings)
    if not supported:
        body = '<h1>Alignment diagnostic</h1><div class="notice"><b>Unsupported diagnostic schema.</b><p>No charts or geometry have been interpreted. Expected schema version 1; received '+_h(data.get("schema_version"))+'.</p></div><pre>'+_h(json.dumps(data, indent=2))+'</pre>'
        script = ""
    else:
        optimized = sum((row.get("optimization") or {}).get("accepted") is True for row in components)
        unaccepted = sum((row.get("optimization") or {}).get("attempted") is True and (row.get("optimization") or {}).get("accepted") is not True for row in components)
        known_candidate = any(_stat((row.get("residuals") or {}).get("candidate")) is not None for row in frames)
        cards = "".join(f'<div class="card"><span>{_h(label)}</span><b>{value}</b></div>' for label, value in (("Components", len(components)), ("Keyframes", len(frames)), ("Measured edge records", len(data.get("edges") or [])), ("Accepted solver components", optimized), ("Unaccepted solver components", unaccepted)))
        series_controls = "".join(f'<label style="color:{COLORS[variant]}"><input type="checkbox" data-series="{variant}" checked> {LABELS[variant]}</label>' for variant in VARIANTS)
        validation_notice = '<div class="notice danger"><b>Input validation did not pass.</b><p>Inspect the recorded validation details; this page cannot establish a usable alignment.</p></div>' if validation.get("valid") is False else ''
        body = f'''<div class="eyebrow">DIAGNOSTIC ONLY · EXISTING ALIGNMENT UNCHANGED</div>
<h1>Understand the keyframe alignment</h1><p class="lead">Follow when components appear, why attempted links were rejected, and how measured matches behave before and after the solver.</p>
<div class="notice"><b>This page does not approve or refine a layout.</b><p>Unaccepted solver candidates remain diagnostic evidence. Separate components have independent anchor coordinates; their relative location, orientation and scale are not established. This is keyframe analysis, not registration of every video frame.</p></div>
{validation_notice}{('<ul class="notice">'+warning_html+'</ul>') if warnings else ''}<div class="cards">{cards}</div>
<nav><a href="#timing">Timing and solver outcome</a><a href="#links">Links between components</a><a href="#residuals">Match residuals</a><a href="#examples">Image examples</a><a href="#rules">Rules and provenance</a></nav>
<section id="timing"><h2>1. When do the components occur?</h2><p>Each bar is a recorded run of keyframes assigned to a component. A short gap in time does not prove that the neighboring images can be aligned. These rows show chronology, not a flight path.</p><div class="chart timeline">{_timeline(components, connectivity.get("timeline_runs") or [])}</div>
<div class="table-wrap"><table><thead><tr><th>Component</th><th>Time range</th><th>Stored layout</th><th>Solver outcome</th><th>All-point p90 residual / diagonal</th></tr></thead><tbody>{_component_rows(components)}</tbody></table></div>
<p class="small">Numerical convergence means a stopping rule was met. Candidate acceptance is a separate recorded decision. <b>initialization_only</b> means the published layout retains the initialization; it does not use an unaccepted candidate.</p>
<details><summary>Neighboring components along the video</summary><p>These are the supplied temporal boundaries. A missing direct attempt is shown explicitly.</p><div class="table-wrap"><table><thead><tr><th>Frames</th><th>Components</th><th>Times</th><th>Gap</th><th>Recorded attempt</th></tr></thead><tbody id="boundaries"></tbody></table></div><div class="pager" id="boundary-pager"></div></details></section>
<section id="links"><h2>2. What evidence was tried between components?</h2><p id="connectivity-summary"></p><p>Every supplied attempted pair is retained in the table below. Attempt acceptance records the pair-check result. The global solver can subsequently reject its measured edge, so an accepted attempt does not imply final solver-edge acceptance or connected components. Rejected pair checks can still show overlapping scenery. The recorded gates explain the pair-check decision; this page adds no new thresholds or links.</p>
<h3>Attempted component pairs</h3><div class="table-wrap"><table><thead><tr><th>Components</th><th>Attempts / accepted pair checks</th><th>Attempt kinds</th><th>Recorded pair-check rejection reasons</th><th>Nearest-time example</th></tr></thead><tbody id="component-pairs"></tbody></table></div><div class="pager" id="component-pair-pager"></div>
<h3>All recorded cross-component attempts</h3><div class="controls"><label>Pair-check outcome <select id="attempt-filter"><option value="all">All attempts</option><option value="rejected">Rejected pair checks</option><option value="accepted">Accepted pair checks</option></select></label></div><div class="table-wrap"><table><thead><tr><th>Frames / components</th><th>Times</th><th>Kind</th><th>Pair-check decision and reasons</th><th>Recorded gates</th></tr></thead><tbody id="cross-attempts"></tbody></table></div><div class="pager" id="attempt-pager"></div><details id="attempt-evidence"><summary>Selected attempt: recorded evidence and settings</summary><pre id="attempt-details">Select “Inspect evidence” in the table.</pre></details></section>
<section id="residuals"><h2>3. How well do the measured matches agree?</h2><div class="definitions"><div><b>Direct pair fit</b><p>A separate homography measured for an image pair.</p></div><div><b>Initial layout</b><p>Component placement before joint optimization.</p></div><div><b>Published layout</b><p>The transforms actually retained in the saved result. They can equal the initialization.</p></div><div><b>Solver candidate</b><p>The solver’s returned proposal, including proposals that were <b>not accepted</b>.</p></div></div>
<p>These charts show <b>residuals of matches involving each keyframe</b>. A match links two images, so a high value cannot locate the cause in one instant or prove a cause such as blur, parallax, or a wrong revisit. Errors are shown as a percentage of the respective image diagonal (stored fraction × 100), making image dimensions explicit without claiming accuracy.</p>
<div class="controls"><label>Statistic <select id="residual-metric"><option value="p90">90th percentile</option><option value="median">Median</option></select></label>{series_controls}</div>
<div id="residual-p90" class="chart">{_residual_plot(frames, 'p90_fraction')}</div><div id="residual-median" class="chart" hidden>{_residual_plot(frames, 'median_fraction')}</div>
{'' if known_candidate else '<p class="empty">No available candidate residual series was supplied. Missing candidates are not zero-error results.</p>'}
<p class="small">Every point summarizes accepted measured observations on incident edges; it is not an independent test set. The solver may fit a capped spatial subset. Lower robust objective or numerical convergence need not improve every statistic computed on all observations. Hover over a plotted point for its frame, time and component. Overlapping series can hide one another; use the legend switches to compare them. The vertical axis rescales to the visible series; the residual values do not change.</p>
<h3>Worst-pair selections supplied by the diagnostic rules</h3><p>Selections and ranks below come from the recorded policy. Their two endpoint times are kept visible; no midpoint is treated as the location of an error. Select an example to highlight both endpoint keyframes in the charts.</p><div class="table-wrap"><table><thead><tr><th>Component / variant</th><th>Rank / edge</th><th>Frames / endpoint times</th><th>p90 / diagonal</th><th>Example</th></tr></thead><tbody id="worst-edges"></tbody></table></div><div class="pager" id="worst-pager"></div></section>
<section id="examples"><h2>4. Inspect images and measured point support</h2><p>Worst-pair examples follow the recorded residual ranking. Bridge examples use the nearest-in-time attempted pair for each attempted component pair, with frame IDs breaking ties. These are deterministic examples, not a complete manual judgment of the video.</p>
<div class="controls"><label>Example <select id="example-select"></select></label><label>Projection variant <select id="example-variant">{''.join(f'<option value="{variant}">{LABELS[variant]}</option>' for variant in VARIANTS)}</select></label><label><input id="show-vectors" type="checkbox" checked> Show residual vectors at 1× native pixels</label></div>
<p id="example-description"></p><div class="image-pair"><div><h3 id="image-a-title">Image A</h3><canvas id="image-a" width="640" height="400"></canvas></div><div><h3 id="image-b-title">Image B</h3><canvas id="image-b" width="640" height="400"></canvas></div></div>
<p class="small">Dots are supplied observed point coordinates, overlaid using the native dimensions even when the thumbnail is smaller. Lines run from each observed point to the selected model’s projection. They use the same display scale as the image, without magnification. Missing vectors or images are marked explicitly. Point support can cross masked areas through descriptor or flow patches; this view does not certify mask completeness.</p>
<div id="example-statistics" class="definitions"></div><details><summary>Spatial bins, conditioning, recorded gates and point availability</summary><pre id="example-details"></pre></details></section>
<section id="rules"><h2>5. Rules, provenance and limits</h2><p>This renderer uses the supplied diagnostic values. It does not optimize transforms, alter matching thresholds, add edges, or interpret residual patterns as a root-cause verdict. Source hashes make the underlying evidence traceable.</p>
<h3>Recorded selection and diagnostic rules</h3><pre id="policy"></pre><h3>Recorded alignment settings</h3><pre id="settings"></pre><h3>Limitations</h3><ul id="limitations"></ul><details><summary>Validation, source hashes and provenance</summary><pre id="provenance"></pre></details><details><summary>Component numerical conditioning</summary><pre id="conditioning"></pre></details></section>'''
        script = '<script>const DATA='+_json(data)+';'+SCRIPT+'</script>'
    page = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Alignment diagnostic</title><style>'+CSS+'</style></head><body><main>'+body+'</main>'+script+'</body></html>'
    path = output_dir/"review.html"
    path.write_text(page, encoding="utf-8")
    return path


CSS = '''*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#17283b;font:16px/1.55 system-ui,sans-serif}main{max-width:1440px;margin:auto;padding:36px 28px 70px}h1{font-size:clamp(29px,4vw,44px);line-height:1.1;margin:12px 0 18px}h2{font-size:26px;line-height:1.2;margin-top:0}h3{font-size:18px}p{max-width:1100px;color:#46586b}.lead{font-size:20px}.eyebrow{font-size:13px;font-weight:750;letter-spacing:.06em;color:#56687d}.notice{border-left:5px solid #b77c1c;background:#fff4d9;padding:16px 20px;margin:20px 0;border-radius:5px}.notice p{margin:6px 0}.danger{background:#fbe7e7;border-color:#aa2835}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:24px 0}.card{background:white;border:1px solid #dae2ec;padding:16px;border-radius:9px}.card span{display:block;color:#586b80;font-size:13px}.card b{font-size:28px}nav{display:flex;gap:18px;flex-wrap:wrap;margin:28px 0}a{color:#125a9e}section{background:white;border:1px solid #dce4ee;border-radius:12px;padding:26px;margin:28px 0;scroll-margin-top:20px}.chart{background:white;border:1px solid #e0e7ef;border-radius:7px;overflow:auto}.chart svg{display:block;width:100%;min-width:680px}.timeline{max-height:600px}.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;margin:18px 0}th,td{padding:12px;vertical-align:top;text-align:left;border-bottom:1px solid #dce4ee}th{color:#52677d;background:#f5f8fb}td small{display:block}.metric{display:block;white-space:nowrap}.metric b{font-weight:600;margin-right:8px}.small{font-size:13px}.empty{padding:18px;background:#f0f3f7;border-radius:6px}.controls,.pager{display:flex;flex-wrap:wrap;align-items:center;gap:16px;margin:20px 0}label{cursor:pointer}select,button{font:inherit;color:#20344b;background:white;border:1px solid #7a90a8;border-radius:5px;padding:7px 10px}button{cursor:pointer}button:disabled{opacity:.45;cursor:default}select{max-width:100%}#example-select{max-width:760px}.definitions{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin:20px 0}.definitions>div{background:#f2f6fa;border:1px solid #dce4ee;border-radius:7px;padding:15px}.definitions p{margin:7px 0 0;font-size:14px}.image-pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}.image-pair canvas{display:block;width:100%;height:auto;background:#142235;border-radius:5px}.image-pair h3{font-size:16px;margin-bottom:8px}details{margin:18px 0}summary{cursor:pointer;color:#264e77;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#edf2f8;padding:16px;border-radius:7px;font-size:12px;max-height:550px;overflow:auto}.endpoint-highlight{stroke:#111;stroke-width:2;opacity:1!important}input[type=checkbox]{accent-color:#2367a4}@media(max-width:800px){main{padding:20px 12px}section{padding:18px 12px}.image-pair{grid-template-columns:1fr}.lead{font-size:18px}.controls{gap:10px}select{font-size:14px}}'''


SCRIPT = r'''
const conn=DATA.connectivity??{},comps=DATA.components??[],edges=DATA.edges??[],assets=DATA.assets??{},edgeMap=new Map(edges.map(e=>[String(e.edge_id),e]));
const labels={direct:'Direct pair fit',initial:'Initial layout',published:'Published layout',candidate:'Solver candidate'},colors={direct:'#147d63',initial:'#b46912',published:'#1765ba',candidate:'#9144b4'};
const variants=Object.keys(labels),fmt=v=>typeof v==='number'&&Number.isFinite(v)?v.toPrecision(5):'unavailable',percent=v=>typeof v==='number'&&Number.isFinite(v)?fmt(v*100)+'%':'unavailable',times=v=>typeof v==='number'&&Number.isFinite(v)?v.toFixed(3)+' s':'time unavailable',reasons=v=>Array.isArray(v)?v.join('; '):(v==null?'':typeof v==='object'?JSON.stringify(v):String(v));
function cell(row,value){const c=document.createElement('td');c.textContent=value??'unavailable';row.append(c);return c;}
function button(parent,label,action){const b=document.createElement('button');b.textContent=label;b.onclick=action;parent.append(b);return b;}
function paginated(bodyId,pagerId,getRows,render){let page=0;const body=document.getElementById(bodyId),pager=document.getElementById(pagerId);function refresh(reset=false){if(reset)page=0;const rows=getRows(),pages=Math.max(1,Math.ceil(rows.length/25));page=Math.min(page,pages-1);body.replaceChildren();rows.slice(page*25,(page+1)*25).forEach((r,i)=>{const tr=document.createElement('tr');render(tr,r,page*25+i);body.append(tr);});if(!rows.length){const tr=document.createElement('tr'),td=cell(tr,'No supplied records for this view.');td.colSpan=8;body.append(tr);}pager.replaceChildren();const prev=button(pager,'Previous',()=>{page--;refresh();});prev.disabled=page===0;const text=document.createElement('span');text.textContent='Page '+(page+1)+' / '+pages+' · '+rows.length+' records';pager.append(text);const next=button(pager,'Next',()=>{page++;refresh();});next.disabled=page===pages-1;}refresh();return refresh;}
function inspectAttempt(a){document.getElementById('attempt-details').textContent=JSON.stringify(a,null,2);const details=document.getElementById('attempt-evidence');details.open=true;details.scrollIntoView({block:'center'});}
paginated('boundaries','boundary-pager',()=>conn.boundaries??[],(r,b)=>{cell(r,b.a+' → '+b.b);cell(r,b.component_a+' → '+b.component_b);cell(r,times(b.time_a)+' → '+times(b.time_b));cell(r,times(b.gap_seconds));const c=cell(r,b.attempt?(b.attempt.accepted?'Pair check accepted':'Pair check rejected')+' · '+(b.attempt.reason??'reason not recorded'):'No direct attempt recorded');if(b.attempt)button(c,'Inspect evidence',()=>inspectAttempt(b.attempt));});
const pairRows=conn.cross_component_pairs??[],attemptRows=conn.cross_component_attempts??[],possible=conn.possible_component_pairs??comps.length*(comps.length-1)/2;
document.getElementById('connectivity-summary').textContent=pairRows.length+' component pairs have supplied attempt summaries out of '+possible+' possible component pairs. '+(conn.cross_component_attempts?attemptRows.length+' full attempt records are supplied.':'The full cross-component attempt list is unavailable; aggregate summaries do not replace it.');
paginated('component-pairs','component-pair-pager',()=>pairRows,(r,p)=>{cell(r,p.component_a+' ↔ '+p.component_b);cell(r,p.attempt_count+' / '+p.accepted_count);cell(r,reasons(p.kind_counts));cell(r,reasons(p.reason_counts)+'; failure reasons: '+reasons(p.failure_reason_counts));const c=cell(r,p.selected_example?p.selected_example.a+' → '+p.selected_example.b:'No example recorded');if(p.selected_example)button(c,'Show image example',()=>selectBridge(p.selected_example.a,p.selected_example.b));});
const refreshAttempts=paginated('cross-attempts','attempt-pager',()=>attemptRows.filter(a=>document.getElementById('attempt-filter').value==='all'||Boolean(a.accepted)===(document.getElementById('attempt-filter').value==='accepted')),(r,a)=>{cell(r,a.a+' → '+a.b+' · components '+a.component_a+' / '+a.component_b);cell(r,times(a.time_a)+' → '+times(a.time_b));cell(r,a.kind);cell(r,(a.accepted?'Pair check accepted':'Pair check rejected')+' · '+reasons(a.reason)+' · '+reasons(a.failure_reasons));button(cell(r,''),'Inspect evidence',()=>inspectAttempt(a));});document.getElementById('attempt-filter').onchange=()=>refreshAttempts(true);
function rescaleResiduals(){['residual-p90','residual-median'].forEach(id=>{const container=document.getElementById(id),svg=container.querySelector('svg');if(!svg)return;const circles=[];svg.querySelectorAll('.residual-series').forEach(group=>{if(group.style.display!=='none')group.querySelectorAll('[data-residual-value]').forEach(point=>{const value=Number(point.dataset.residualValue);if(Number.isFinite(value)&&value>=0)circles.push({point,value});});});let message=container.querySelector('.residual-empty');if(!message){message=document.createElement('p');message.className='empty residual-empty';container.append(message);}if(!circles.length){svg.style.display='none';message.hidden=false;message.textContent='No visible residual series. Enable a series with available values to restore the plot.';return;}svg.style.display='';message.hidden=true;let peak=0;circles.forEach(({value})=>{peak=Math.max(peak,value);});peak=Math.max(peak<1e300?peak*1.05:peak,1e-9);circles.forEach(({point,value})=>point.setAttribute('cy',String(272-220*(value/peak))));svg.querySelectorAll('.residual-y-label').forEach(label=>{const value=peak*Number(label.dataset.tickIndex)/5;label.textContent=percent(value);});});}
document.getElementById('residual-metric').onchange=e=>{document.getElementById('residual-p90').hidden=e.target.value!=='p90';document.getElementById('residual-median').hidden=e.target.value!=='median';};document.querySelectorAll('[data-series]').forEach(box=>box.onchange=()=>{document.querySelectorAll('.residual-series[data-variant="'+box.dataset.series+'"]').forEach(g=>g.style.display=box.checked?'':'none');rescaleResiduals();});rescaleResiduals();
const worst=[];(DATA.worst_edges??[]).forEach(c=>['published','candidate'].forEach(variant=>(c[variant]??[]).forEach((id,i)=>worst.push({component_id:c.component_id,variant,edge_id:id,rank:i+1}))));
paginated('worst-edges','worst-pager',()=>worst,(r,w)=>{const e=edgeMap.get(String(w.edge_id))??{},s=e.residuals?.[w.variant];cell(r,w.component_id+' / '+labels[w.variant]+(w.variant==='candidate'&&e.candidate_accepted!==true?' (not accepted)':''));cell(r,w.rank+' / '+w.edge_id);cell(r,(e.a??'?')+' → '+(e.b??'?')+' · '+times(e.a_time_seconds)+' → '+times(e.b_time_seconds));cell(r,s?.available?percent(s.p90_fraction):'unavailable');const c=cell(r,'');if((DATA.selected_pairs??[]).some(p=>String(p.edge_id)===String(w.edge_id)))button(c,'Inspect points',()=>selectEdge(w.edge_id,w.variant));else c.textContent='No example data supplied';});
const examples=[...(DATA.selected_pairs??[]).map(p=>({...p,example_type:'residual'})),...(DATA.bridge_examples??[]).map(p=>({...p,example_type:'bridge'}))],exampleSelect=document.getElementById('example-select'),variantSelect=document.getElementById('example-variant');
examples.forEach((p,i)=>exampleSelect.add(new Option((p.example_type==='bridge'?'Bridge check':'Residual example')+' · '+p.a+' → '+p.b+(p.edge_id?' · '+p.edge_id:''),i)));
function selectEdge(id,variant){const i=examples.findIndex(p=>p.example_type==='residual'&&String(p.edge_id)===String(id));if(i<0)return;exampleSelect.value=i;variantSelect.value=variant;showExample();document.getElementById('examples').scrollIntoView({block:'start'});}
function selectBridge(a,b){const i=examples.findIndex(p=>p.example_type==='bridge'&&((p.a===a&&p.b===b)||(p.a===b&&p.b===a)));if(i<0){generation++;document.getElementById('example-description').textContent='The recorded bridge example has no supplied image/point evidence.';document.getElementById('example-statistics').replaceChildren();document.getElementById('example-details').textContent='No example data supplied.';['image-a','image-b'].forEach(id=>{const c=document.getElementById(id);c.getContext('2d').clearRect(0,0,c.width,c.height);});document.getElementById('examples').scrollIntoView({block:'start'});return;}exampleSelect.value=i;showExample();document.getElementById('examples').scrollIntoView({block:'start'});}
let generation=0;
function imagePanel(canvas,p,side,variant,token){const fid=p[side],asset=assets[String(fid)]??{},width=p['width_'+side]??asset.width,height=p['height_'+side]??asset.height;const ctx=canvas.getContext('2d');if(!(Number.isFinite(width)&&Number.isFinite(height)&&width>0&&height>0)){canvas.width=640;canvas.height=100;ctx.fillStyle='#e2eaf2';ctx.font='16px system-ui';ctx.fillText('Native dimensions unavailable; overlay omitted.',12,45);return;}const scale=Math.min(1,640/width,512/height);canvas.width=Math.max(1,Math.round(width*scale));canvas.height=Math.max(1,Math.round(height*scale));const sx=canvas.width/width,sy=canvas.height/height,points=p['points_'+side]??[],diagnostic=p.point_diagnostics?.[variant],vectors=diagnostic?.[side==='a'?'backward_vectors_px':'forward_vectors_px']??[];function paint(image){if(token!==generation)return;ctx.fillStyle='#142235';ctx.fillRect(0,0,canvas.width,canvas.height);if(image)ctx.drawImage(image,0,0,canvas.width,canvas.height);else{ctx.fillStyle='#e2eaf2';ctx.font='14px system-ui';ctx.fillText('Thumbnail unavailable; native coordinate diagram only.',10,23);}ctx.fillStyle='#ffdc39';points.forEach(point=>{if(!Array.isArray(point)||!point.every(Number.isFinite))return;ctx.beginPath();ctx.arc(point[0]*sx,point[1]*sy,2.1,0,2*Math.PI);ctx.fill();});if(document.getElementById('show-vectors').checked&&diagnostic?.available){ctx.strokeStyle='#ed386c';ctx.lineWidth=1.3;points.forEach((point,i)=>{const vector=vectors[i];if(!Array.isArray(point)||!Array.isArray(vector)||!point.every(Number.isFinite)||!vector.every(Number.isFinite))return;ctx.beginPath();ctx.moveTo(point[0]*sx,point[1]*sy);ctx.lineTo((point[0]+vector[0])*sx,(point[1]+vector[1])*sy);ctx.stroke();});}}if(asset.thumbnail_path){const image=new Image();image.onload=()=>paint(image);image.onerror=()=>paint(null);image.src=asset.thumbnail_path;}else paint(null);}
function showExample(){const token=++generation;const description=document.getElementById('example-description'),stats=document.getElementById('example-statistics'),details=document.getElementById('example-details');stats.replaceChildren();if(!examples.length){exampleSelect.disabled=true;variantSelect.disabled=true;description.textContent='No selected pair or bridge examples were supplied. Missing examples are not evidence of zero error or no overlap.';['image-a','image-b'].forEach(id=>{const c=document.getElementById(id);c.width=640;c.height=90;const ctx=c.getContext('2d');ctx.fillStyle='#e2eaf2';ctx.font='16px system-ui';ctx.fillText('No example data supplied.',14,45);});details.textContent='No example data supplied.';return;}const p=examples[Number(exampleSelect.value)],variant=variantSelect.value,e=edgeMap.get(String(p.edge_id))??{},available=p.point_diagnostics?.[variant]?.available===true,candidateAccepted=e.candidate_accepted===true;description.textContent=(p.example_type==='bridge'?'Recorded bridge attempt':'Measured edge '+(p.edge_id??''))+' · frames '+p.a+' → '+p.b+' · '+labels[variant]+(variant==='candidate'?(candidateAccepted?' (accepted)':' (not accepted)'):'')+' · '+(available?'projection vectors available':'projection vectors unavailable')+(p.reason?' · '+p.reason:'')+(p.failure_reasons?.length?' · '+reasons(p.failure_reasons):'');document.getElementById('image-a-title').textContent='A · frame '+p.a;document.getElementById('image-b-title').textContent='B · frame '+p.b;imagePanel(document.getElementById('image-a'),p,'a',variant,token);imagePanel(document.getElementById('image-b'),p,'b',variant,token);variants.forEach(v=>{const s=p.residuals?.[v],card=document.createElement('div'),strong=document.createElement('b'),text=document.createElement('p');strong.textContent=labels[v]+(v==='candidate'&&!candidateAccepted?' (not accepted)':'');strong.style.color=colors[v];text.textContent=s?.available?'Median '+percent(s.median_fraction)+' · p90 '+percent(s.p90_fraction)+' of diagonal; '+s.valid_count+' / '+s.count+' finite point residuals. Pixel median '+fmt(s.median_px)+'.':'Unavailable'+(s?.reason?': '+s.reason:'.');card.append(strong,text);stats.append(card);});const brief={...p,points_a_count:(p.points_a??[]).length,points_b_count:(p.points_b??[]).length};delete brief.points_a;delete brief.points_b;delete brief.point_diagnostics;details.textContent=JSON.stringify(brief,null,2);document.querySelectorAll('[data-frame]').forEach(point=>point.classList.toggle('endpoint-highlight',point.dataset.frame===String(p.a)||point.dataset.frame===String(p.b)));}
exampleSelect.onchange=variantSelect.onchange=showExample;document.getElementById('show-vectors').onchange=showExample;showExample();
document.getElementById('policy').textContent=JSON.stringify(DATA.policy??DATA.rules??{available:false,reason:'No selection-policy description supplied.'},null,2);document.getElementById('settings').textContent=JSON.stringify(DATA.recorded_alignment_settings??{available:false,reason:'Recorded settings unavailable.'},null,2);document.getElementById('provenance').textContent=JSON.stringify({schema_version:DATA.schema_version,validation:DATA.validation,summary:DATA.summary,provenance:DATA.provenance},null,2);document.getElementById('conditioning').textContent=JSON.stringify(comps.map(c=>({component_id:c.component_id,conditioning:c.conditioning})),null,2);const limits=document.getElementById('limitations');(DATA.limitations??['No limitations list was supplied; residual fit alone does not establish accuracy.']).forEach(value=>{const li=document.createElement('li');li.textContent=typeof value==='string'?value:JSON.stringify(value);limits.append(li);});
'''
