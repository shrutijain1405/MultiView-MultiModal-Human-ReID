from __future__ import annotations

import math
from pathlib import Path, PurePosixPath

from .report import _h, _json, _page


MODES = {"a": "Frame A", "b": "Frame B", "checkerboard": "Checkerboard", "colored_edges": "Colored edges"}


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _fmt(value):
    value = _number(value)
    return "unavailable" if value is None else f"{value:.6g}"


def _relative(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        return None
    path = PurePosixPath(value)
    return None if path.is_absolute() or ".." in path.parts else path


def _asset(directory, value, output):
    base, relative = _relative(directory), _relative(value)
    if base is None or relative is None:
        return None
    path = base/relative
    target = output/str(path)
    if not target.resolve().is_relative_to(output.resolve()) or not target.is_file():
        return None
    return str(path)


def _validate(report):
    if not isinstance(report, dict) or not isinstance(report.get("models"), list):
        raise ValueError("A plane review requires an object with a models list.")
    seen = set()
    for model in report["models"]:
        if not isinstance(model, dict) or not isinstance(model.get("model_id"), int) or isinstance(model["model_id"], bool):
            raise ValueError("Each plane model requires an integer model_id.")
        if model["model_id"] in seen:
            raise ValueError("Plane model IDs must be unique.")
        seen.add(model["model_id"])
        if not isinstance(model.get("plane"), dict) or not isinstance(model.get("render"), dict):
            raise ValueError("Each plane model requires plane and render objects.")
        pairs = model["render"].get("pairs", [])
        if not isinstance(pairs, list):
            raise ValueError("Render pairs must be a list.")
        for pair in pairs:
            if not isinstance(pair, dict) or any(not isinstance(pair.get(key), int) or isinstance(pair[key], bool) for key in ("a", "b")):
                raise ValueError("Every pair requires integer frame IDs a and b.")
            if pair["a"] == pair["b"]:
                raise ValueError("A pair must contain two different frames.")


def _plane_record(plane):
    result = {key: value for key, value in plane.items() if key not in ("selected_point_ids", "inlier_point_ids")}
    for key in ("selected_point_ids", "inlier_point_ids"):
        if isinstance(plane.get(key), list):
            result[key+"_count"] = len(plane[key])
    return result


def _coverage_table(rows):
    lines = []
    for row in rows:
        lines.append(f'<tr><td>{_h(row.get("frame_id"))}</td><td>{_fmt(row.get("relative_seconds"))}</td><td>{_h(row.get("status", "not recorded"))}</td><td>{_fmt(row.get("native_plane_units_per_pixel", row.get("native_density")))}</td><td>{_h(row.get("valid_canvas_pixels", "unknown"))}</td><td>{_h(row.get("selected_canvas_pixels", "unknown"))}</td><td>{_h(row.get("bounds_uv"))}</td></tr>')
    return '<div class="table-scroll frame-coverage"><table><thead><tr><th>Frame</th><th>Relative seconds</th><th>Projection status</th><th>Native plane units / source pixel</th><th>Valid canvas pixels</th><th>Selected source pixels</th><th>Supported U/V bounds</th></tr></thead><tbody>'+''.join(lines)+'</tbody></table></div>' if lines else '<p>No per-frame coverage records were supplied.</p>'


def _support_table(plane):
    labels = {"status": "Fit status", "valid": "Mathematically valid plane", "normal": "Normal in model coordinates",
        "offset": "Plane offset", "supported_bounds_uv": "Supported U/V bounds", "input_selection": "Sparse-point selection",
        "selected_point_ids_count": "Selected point IDs", "inlier_point_ids_count": "Inlier point IDs",
        "inlier_count": "Plane-support point count", "support_fraction": "Support fraction of selected points",
        "weighted_support_fraction": "Weighted support fraction", "scene_scale": "Scene scale (arbitrary SfM units)",
        "inlier_threshold": "Recorded plane-distance threshold", "supported_span_uv": "Supported U/V span",
        "residuals": "Point-to-plane distances (arbitrary units)",
        "residual_scale_fractions": "Point-to-plane distance / scene scale"}
    slim = _plane_record(plane)
    rows = []
    for key, label in labels.items():
        if key in slim:
            value = slim[key]
            rows.append(f'<tr><th>{_h(label)}</th><td>{_h(_json(value) if isinstance(value, (dict, list)) else value)}</td></tr>')
    return '<table class="fit-table"><tbody>'+''.join(rows)+'</tbody></table>'


def _ambiguity(plane):
    value = plane.get("ambiguity") or {}
    if value.get("assessed") is not True:
        return "Competing-plane ambiguity was not assessed."
    if value.get("ambiguous") is True:
        return "Competing-plane evidence was reported by the fixed ambiguity check. The preview remains provisional even though the plane is mathematically valid."
    if value.get("ambiguous") is False:
        return "No competitor met the recorded ambiguity criterion. This finite search does not prove that the plane is unique or represents terrain."
    return "The ambiguity result is unavailable."


def write_provisional_plane_review(report, output_dir):
    _validate(report)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    destination = output/"review.html"
    if destination.is_symlink() or not destination.resolve().is_relative_to(output.resolve()):
        raise ValueError("Unsafe review output path.")
    models, sections = [], []
    for index, original in enumerate(report["models"]):
        plane, render = original["plane"], original["render"]
        directory = original.get("directory")
        assets = {key: _asset(directory, render.get(key), output) for key in ("preview", "coverage", "source_frame_id")}
        pairs = []
        for pair in render.get("pairs", []):
            value = dict(pair)
            value["assets"] = {key: _asset(directory, path, output) for key, path in (pair.get("assets") or {}).items()}
            pairs.append(value)
        value = {"model_id": original["model_id"], "directory": directory, "plane": _plane_record(plane),
            "render": {key: item for key, item in render.items() if key not in ("pairs", "frame_coverage")},
            "assets": assets, "pairs": pairs, "frame_coverage": render.get("frame_coverage", [])}
        models.append(value)
        valid = plane.get("valid") is True
        status = plane.get("status", "not recorded")
        canvas = render.get("canvas") or {}
        image = (f'<a href="{_h(assets["preview"])}" class="overview-link"><img src="{_h(assets["preview"])}" alt="Model {_h(original["model_id"])} provisional plane raster from original imagery"></a><p><a href="{_h(assets["preview"])}">Open the raster at its saved resolution</a></p>'
                 if valid and assets["preview"] else '<p class="notice">No supported plane overview is available. Missing or invalid geometry is not filled with inferred imagery.</p>')
        links = []
        for key, label in (("coverage", "Coverage count array"), ("source_frame_id", "Selected source-frame ID array")):
            if assets[key]:
                links.append(f'<a href="{_h(assets[key])}">{label}</a>')
        plane_path = _asset(original.get("evidence_directory", directory), "plane.json", output)
        if plane_path:
            links.append(f'<a href="{_h(plane_path)}">Complete plane-fit record and selected point IDs</a>')
        unsupported = '<p class="notice"><b>Unsupported plane.</b> The fit is not mathematically valid; any saved raster is not presented as a supported projection.</p>' if not valid else '<p class="notice"><b>Provisional surface only.</b> A valid mathematical fit can still be weak or ambiguous and can project roofs, vegetation or other non-ground structure. Inspect the support and ambiguity diagnostics before judging the imagery.</p>'
        mode_buttons = ''.join(f'<button type="button" data-model="{index}" data-mode="{key}" aria-pressed="{str(key=="checkerboard").lower()}">{label}</button>' for key,label in MODES.items())
        pair_ui = f'''<h3>Fixed-viewport overlap inspection</h3><div class="pair-controls"><label>Automatically selected pair<select id="pair-{index}"></select></label><label>Viewport<select id="viewport-{index}"><option value="full">Full selected overlap</option><option value="detail">Fixed center detail</option></select></label></div><div class="mode-tabs" role="group" aria-label="Pair image mode">{mode_buttons}</div><p id="pair-label-{index}"></p><div class="image-surface pair-image" id="pair-image-{index}"></div><p id="pair-note-{index}"></p><p id="transfer-{index}"></p><p class="small">A/B and checkerboard display the same saved plane projection with the same U/V bounds and pixel spacing. Detail uses the same fixed center crop for both frames. Changing a view never adjusts the poses or locally aligns either image. Colored edges: A red, B cyan, coincident edge pixels white.</p><details><summary>Exact pair selection, viewport, overlap and transfer evidence</summary><pre id="pair-data-{index}"></pre></details>'''
        sections.append(f'''<section><h2>Independent SfM model {_h(original['model_id'])}</h2><p>Plane status: <b>{_h(status)}</b>. Render status: <b>{_h(render.get('status', 'not recorded'))}</b>.</p><p>{_h(render.get('reason') or plane.get('reason') or '')}</p>{unsupported}
<div class="two"><div><h3>Provisional plane overview</h3><div class="image-surface overview">{image}</div><p>Saved raster: {_h(canvas.get('width', 'unavailable'))} × {_h(canvas.get('height', 'unavailable'))} pixels. Plane units per raster pixel: {_fmt(canvas.get('plane_units_per_pixel'))}; median native sampling estimate: {_fmt(canvas.get('native_median_plane_units_per_pixel'))}; downsample factor: {_fmt(canvas.get('downsample_factor'))}.</p><p>U/V bounds: {_h(canvas.get('bounds_uv'))}. Covered pixels: {_h(render.get('covered_pixel_count', 'unavailable'))}; holes: {_h(render.get('hole_pixel_count', 'unavailable'))}.</p><p>{' · '.join(links)}</p></div><div><h3>Plane support and ambiguity</h3><p class="notice">{_h(_ambiguity(plane))}</p>{_support_table(plane)}<p id="fit-caveat-{index}"></p><details open><summary>Recorded fit diagnostics</summary><pre id="plane-data-{index}"></pre></details></div></div>
<p class="small"><span class="hole-swatch"></span> Checker-textured transparency denotes holes or excluded samples, not zero temperature. The selected source-ID array uses 0 for holes. The coverage array counts valid original-frame samples at each plane pixel; the preview chooses a single source there. The unchanged binary mask must cover the entire bilinear interpolation support, which is stricter than checking only a feature center.</p>
{pair_ui if valid else '<p>Pair rendering is unavailable because this model has no valid plane.</p>'}
<details><summary>Per-frame projected and selected coverage ({len(render.get('frame_coverage', []))} records)</summary>{_coverage_table(render.get('frame_coverage', []))}<p>Valid canvas coverage and selected source coverage are different: a frame can cover a location without being chosen as its displayed source. Counts describe this finite saved raster, not all ground visible in the video.</p></details></section>''')
    data = {"status": report.get("status"), "models": models, "policy": report.get("policy"),
        "input_summary": report.get("input_summary"), "limitations": report.get("limitations", []),
        "provenance": report.get("provenance")}
    count_valid = sum(model["plane"].get("valid") is True for model in models)
    body = f'''<style>section{{margin-top:30px;padding-top:18px;border-top:1px solid #34465b}}.two{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}}.two>div{{min-width:0}}.image-surface{{background-color:#142131;background-image:linear-gradient(45deg,#26384a 25%,transparent 25%),linear-gradient(-45deg,#26384a 25%,transparent 25%),linear-gradient(45deg,transparent 75%,#26384a 75%),linear-gradient(-45deg,transparent 75%,#26384a 75%);background-size:20px 20px;background-position:0 0,0 10px,10px -10px,-10px 0;border:1px solid #42586e;border-radius:5px}}.image-surface img{{display:block;width:100%;height:auto}}.overview img{{max-height:700px;object-fit:contain}}.overview p{{padding:10px;background:#142131;margin:0}}.pair-image{{min-height:120px;max-width:1100px}}.pair-image p{{padding:20px;background:#142131}}.pair-controls{{display:grid;grid-template-columns:minmax(0,2fr) minmax(160px,1fr);gap:18px;margin:18px 0}}.pair-controls label{{display:flex;flex-direction:column;min-width:0;gap:6px}}.pair-controls select{{width:100%;min-width:0;max-width:100%}}.mode-tabs{{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}}.mode-tabs button[aria-pressed=true]{{background:#356082;border-color:#91c8f2}}.frame-coverage{{max-height:430px}}.fit-table{{font-size:14px}}.fit-table td{{overflow-wrap:anywhere}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;max-height:390px;overflow:auto;font-size:12px}}.hole-swatch{{display:inline-block;width:24px;height:16px;vertical-align:middle;background:repeating-conic-gradient(#26384a 0% 25%,#142131 0% 50%) 50%/8px 8px;border:1px solid #6a7f91}}@media(max-width:850px){{.two,.pair-controls{{grid-template-columns:1fr}}}}</style>
<div class="muted">PROVISIONAL PLANE REPROJECTION · REVIEW CHECKPOINT</div><h1>Original imagery projected onto a provisional plane</h1>
<div class="notice"><b>This is a diagnostic plane preview, not proven terrain or a validated map.</b><p>{count_valid} / {len(models)} models have a mathematically valid fitted plane. Cameras, intrinsics, sparse geometry and masks are unchanged. This page provides no approval control and starts no later stage.</p></div>
<p>Every SfM model retains its own arbitrary coordinates and scale. The preview samples original native imagery using the fixed camera/plane geometry; it does not add calibration, metric scale or geographic position. Only registered keyframes contribute. Unsupported regions remain holes.</p>
<p><b>Sharp pixels do not prove correct alignment.</b> Choosing one source per pixel can hide disagreement that an averaged blend would expose. Inspect the unblended A/B, checkerboard and edge views. Brightness or thermal-contrast changes alone do not prove a geometry change, and display intensities are not calibrated temperatures.</p>
{''.join(sections) if sections else '<section><p>No fitted models were supplied; there is no plane image to review.</p></section>'}
<section><h2>Selection, limitations and provenance</h2><p>Planes and pair examples follow the recorded fixed rules; no frames are handpicked for this report. Pair candidates may use a bounded chronological subset, while all eligible registered frames can still contribute to the overview. The saved selection metadata identifies the tested population.</p><p>Plane-transfer residuals describe disagreement induced by this plane on shared observations already fitted by SfM. They are neither held-out evidence nor independent mapping accuracy. Their landmark population does not change when the viewer switches to a detail crop.</p><ul>{''.join('<li>'+_h(item)+'</li>' for item in report.get('limitations', []))}</ul><details><summary>Input summary, fixed policies and preservation evidence</summary><pre id="evidence"></pre></details></section>'''
    script = '<script>const DATA='+_json(data)+';'+SCRIPT+'</script>'
    destination.write_text(_page("Provisional plane review",body,script),encoding="utf-8")
    return destination


SCRIPT = r'''
const MODES={a:'Frame A',b:'Frame B',checkerboard:'Checkerboard',colored_edges:'Colored edges'},states={};
function number(value){return Number.isFinite(value)?Number(value).toPrecision(6):'unavailable';}
function showPair(i){const model=DATA.models[i],state=states[i],select=document.getElementById('pair-'+i),pair=model.pairs[Number(select.value)],target=document.getElementById('pair-image-'+i);target.replaceChildren();if(!pair){document.getElementById('pair-label-'+i).textContent='No overlap pair was selected or rendered for this model.';document.getElementById('pair-note-'+i).textContent='Unavailable pair evidence is not treated as successful alignment.';document.getElementById('transfer-'+i).textContent='Plane-transfer residuals unavailable.';document.getElementById('pair-data-'+i).textContent=JSON.stringify(model.render.pair_selection??{},null,2);return;}const detail=document.getElementById('viewport-'+i).value==='detail',view=detail?pair.detail:pair,key=(detail?'detail_':'')+state.mode,path=pair.assets?.[key];document.getElementById('pair-label-'+i).textContent='A: frame '+pair.a+'; B: frame '+pair.b+'; separation '+number(pair.time_separation_seconds)+' s. Selection: '+(pair.selection_reason??'not recorded')+'. Status: '+(pair.status??'not recorded')+'.';if(path){const image=document.createElement('img');image.src=path;image.alt=MODES[state.mode]+'; '+(detail?'fixed center detail':'full selected overlap')+'; identical plane viewport';image.onerror=()=>{if(target.contains(image))target.textContent='The saved image asset is unavailable; no replacement image is inferred.';};target.append(image);}else{const p=document.createElement('p');p.textContent='This saved view is unavailable or its local path is unsafe. No alternate alignment is substituted.';target.append(p);}document.getElementById('pair-note-'+i).textContent=MODES[state.mode]+'. '+(detail?'Fixed center detail':'Full selected overlap')+': '+(view?.width??'unknown')+' × '+(view?.height??'unknown')+' pixels; '+number(view?.plane_units_per_pixel)+' arbitrary plane units/pixel; U/V bounds '+JSON.stringify(view?.bounds_uv??null)+'. Full-viewport masked intersection / union: '+number(Number.isFinite(pair.overlap_fraction)?100*pair.overlap_fraction:null)+'% ('+(pair.overlap_pixel_count??'unknown')+' / '+(pair.union_pixel_count??'unknown')+' pixels). '+(pair.diagnostic_caveat??'');const transfer=pair.plane_transfer,stats=transfer?.symmetric_transfer;document.getElementById('transfer-'+i).textContent=transfer?'Plane-induced transfer disagreement on fitted SfM observations: median '+number(stats?.median_px)+' px; p90 '+number(stats?.p90_px)+' px; mean '+number(stats?.mean_px)+' px. Valid landmarks '+(transfer.valid_landmarks??'unknown')+' / '+(transfer.shared_landmarks??'unknown')+'; invalid '+(transfer.invalid_landmarks??'unknown')+'. This is not held-out accuracy; the population is unchanged in detail view.':'No plane-transfer measurement was supplied for this pair.';document.getElementById('pair-data-'+i).textContent=JSON.stringify({pair,selection_policy:model.render.pair_selection,viewport:detail?'fixed_center_detail':'full'},null,2);}
DATA.models.forEach((model,i)=>{document.getElementById('plane-data-'+i).textContent=JSON.stringify(model.plane,null,2);document.getElementById('fit-caveat-'+i).textContent=model.plane.valid===true?'Mathematical validity does not resolve competing surfaces or establish that this plane is ground. Any recorded weakness or ambiguity remains applicable to the preview.':'Insufficient or invalid geometry: a supported plane projection is unavailable.';if(model.plane.valid!==true)return;states[i]={mode:'checkerboard'};const select=document.getElementById('pair-'+i);model.pairs.forEach((pair,j)=>{const option=document.createElement('option');option.value=j;option.textContent=pair.a+' → '+pair.b+' · '+(pair.selection_reason??'selection rule not recorded');select.append(option);});select.onchange=()=>showPair(i);document.getElementById('viewport-'+i).onchange=()=>showPair(i);document.querySelectorAll('button[data-model="'+i+'"]').forEach(button=>{button.onclick=()=>{states[i].mode=button.dataset.mode;document.querySelectorAll('button[data-model="'+i+'"]').forEach(item=>item.setAttribute('aria-pressed',String(item===button)));showPair(i);};});showPair(i);});document.getElementById('evidence').textContent=JSON.stringify({status:DATA.status,input_summary:DATA.input_summary,policy:DATA.policy,provenance:DATA.provenance,limitations:DATA.limitations},null,2);
'''
