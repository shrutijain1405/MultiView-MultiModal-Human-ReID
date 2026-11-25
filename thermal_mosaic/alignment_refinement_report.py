from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .alignment_report import _asset, _footprints, _geometry, _layout
from .report import _h, _json, _page


PREVIEW_SIDE = 800
PREVIEW_FRAMES = 200


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def _fmt(value):
    number = _number(value)
    return "unavailable" if number is None else f"{number:.6g}"


def _boolean(value):
    return "yes" if value is True else "no" if value is False else "not recorded"


def _sample(nodes):
    def time(row):
        relative = _number(row.get("relative_seconds"))
        return relative if relative is not None else _number(row.get("timestamp_seconds"))
    ordered = sorted(nodes, key=lambda row: (time(row) is None, time(row) or 0, int(row["frame_id"])))
    if len(ordered) <= PREVIEW_FRAMES:
        return [int(row["frame_id"]) for row in ordered]
    indices = np.linspace(0, len(ordered)-1, PREVIEW_FRAMES).round().astype(int)
    return [int(ordered[index]["frame_id"]) for index in indices]


def _thumbnail_to_native(native_width, native_height, thumbnail_width, thumbnail_height):
    if min(native_width, native_height, thumbnail_width, thumbnail_height) <= 0:
        raise ValueError("Image dimensions must be positive.")
    sx, sy = native_width/thumbnail_width, native_height/thumbnail_height
    return np.array([[sx, 0., (sx-1)/2], [0., sy, (sy-1)/2], [0., 0., 1.]])


def _thumbnail_blend(records, selected_ids, width, height, display, evidence, destination, node_index):
    sums = np.zeros((height, width, 3), dtype=np.float32)
    weights = np.zeros((height, width), dtype=np.float32)
    indexed = {row["frame_id"]: row for row in records}
    rendered, failures, sources = [], [], []
    evidence_root = evidence.resolve()
    for frame_id in selected_ids:
        try:
            row = indexed[frame_id]
            relative = _asset(node_index[frame_id].get("thumbnail_path"))
            if not relative:
                raise ValueError("No safe relative thumbnail path was supplied.")
            path = (evidence/relative).resolve()
            if not path.is_relative_to(evidence_root):
                raise ValueError("Thumbnail resolves outside the evidence directory.")
            with Image.open(path) as image:
                tw, th = image.size
                if tw*th > 16_000_000:
                    raise ValueError("Thumbnail exceeds the fixed display decoding budget.")
                pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()
            conversion = _thumbnail_to_native(row["width"], row["height"], tw, th)
            corners = np.asarray(row["display_corners"])
            lower = np.maximum(np.floor(corners.min(axis=0)).astype(int)-1, 0)
            upper = np.minimum(np.ceil(corners.max(axis=0)).astype(int)+2, [width, height])
            x0, y0 = lower.tolist()
            x1, y1 = upper.tolist()
            if x1 <= x0 or y1 <= y0:
                raise ValueError("Empty frame region in the bounded preview.")
            shift = np.array([[1., 0, -x0], [0, 1., -y0], [0, 0, 1.]])
            transform = shift @ display @ np.asarray(row["frame_to_component"]) @ conversion
            size = (x1-x0, y1-y0)
            alpha = cv2.warpPerspective(np.ones((th, tw), np.float32), transform, size,
                                       flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            warped = cv2.warpPerspective(pixels.astype(np.float32), transform, size,
                                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            sums[y0:y1, x0:x1] += warped
            weights[y0:y1, x0:x1] += alpha
            rendered.append(frame_id)
            sources.append({"frame_id": frame_id, "thumbnail_path": relative,
                "thumbnail_dimensions": [tw, th], "native_dimensions": [row["width"], row["height"]],
                "thumbnail_to_native": conversion.tolist()})
        except (ValueError, OSError, KeyError, cv2.error) as error:
            failures.append({"frame_id": frame_id, "reason": str(error)})
    if rendered:
        covered = weights > 1e-6
        sums[covered] /= weights[covered, None]
        pixels = np.clip(np.rint(sums), 0, 255).astype(np.uint8)
        rgba = np.concatenate([pixels[:, :, ::-1], (covered*255).astype(np.uint8)[:, :, None]], axis=2)
        Image.fromarray(rgba).save(destination)
    return rendered, failures, sources


def _preview(component, solved, node_index, selected_ids, output_dir, name, candidate=False):
    result = {"image_path": None, "footprints_path": None, "rendered_ids": [],
              "selected_ids": selected_ids, "warnings": [], "candidate": candidate,
              "source": "unaccepted solver candidate" if candidate else "retained layout"}
    if component is None:
        result["warnings"].append("No component with the same keyframe membership is available on this side.")
        return result
    optimization = component.get("optimization") or {}
    if candidate and (optimization.get("accepted") is True or not optimization.get("attempted")):
        result["warnings"].append("No separate unaccepted candidate is available.")
        return result
    records = []
    for frame_id in component.get("node_ids", []):
        frame_id = int(frame_id)
        node, solution = node_index.get(frame_id), solved.get(frame_id)
        if node is None:
            result["warnings"].append(f"Missing native metadata for keyframe {frame_id}.")
            return result
        if candidate:
            solution = {"valid": solution.get("candidate_valid", False),
                        "frame_to_component": solution.get("candidate_frame_to_component")} if solution else None
        records.append(_geometry(node, solution))
    result["unsafe_frames"] = [{"frame_id": row["frame_id"], "reason": row["warning"]}
                               for row in records if not row["valid"]]
    try:
        width, height, display, bounds = _layout(records, PREVIEW_SIDE)
        result.update(width=width, height=height, bounds=bounds, component_to_preview=display.tolist())
        image_name, footprint_name = name+".png", name+"_footprints.svg"
        rendered, failures, sources = _thumbnail_blend(records, selected_ids, width, height, display,
            output_dir/"evidence", output_dir/image_name, node_index)
        result.update(rendered_ids=rendered, image_failures=failures, thumbnail_sources=sources)
        if rendered:
            result["image_path"] = image_name
        else:
            result["warnings"].append("Thumbnails are unavailable; inspect the native-geometry footprints instead.")
        if failures:
            result["warnings"].append(f"{len(failures)} selected thumbnails could not be rendered.")
        _footprints({"width": width, "height": height, "frames": records}, output_dir/footprint_name)
        result["footprints_path"] = footprint_name
    except (ValueError, OverflowError, cv2.error) as error:
        result["warnings"].append(str(error))
    return result


def _signature(component):
    return component.get("anchor_frame_id"), tuple(sorted(int(fid) for fid in component.get("node_ids", [])))


def _comparisons(baseline, refined):
    before = {_signature(row): row for row in baseline.get("components", [])}
    after = {_signature(row): row for row in refined.get("components", [])}
    signatures = list(after)+[key for key in before if key not in after]
    return [(before.get(key), after.get(key), key[1]) for key in signatures]


def _residuals(stats):
    if not isinstance(stats, dict):
        return "unavailable"
    finite = stats.get("valid_count", stats.get("count"))
    return (f"median {_fmt(stats.get('median_px'))} px · p90 {_fmt(stats.get('p90_px'))} px · "
            f"RMSE {_fmt(stats.get('rmse_px'))} px · {finite} / {stats.get('count', 'unknown')} finite observations")


def _solver_card(component, label):
    if component is None:
        return f'<div class="solver-card"><h3>{_h(label)}</h3><p>No component with identical membership exists in this solution.</p></div>'
    optimization = component.get("optimization") or {}
    initial = component.get("initialization") or {}
    retained = optimization.get("pixel_residuals") if optimization.get("accepted") is True else initial.get("pixel_residuals")
    retained_kind = "accepted optimized layout" if optimization.get("accepted") is True else "initialization"
    return f'''<div class="solver-card"><h3>{_h(label)} · component {_h(component.get("component_id"))}</h3>
<p><b>Status: {_h(component.get("status", "not recorded"))}</b><br>Numerical convergence: {_boolean(optimization.get("success"))}<br>Solver candidate accepted: <b>{_boolean(optimization.get("accepted"))}</b><br>Retained result: <b>{retained_kind}</b></p>
<p>{_h(optimization.get("message") or "No solver termination message recorded.")}</p>
<dl><dt>Robust objective: initial → solver candidate</dt><dd>{_fmt(optimization.get("initial_cost"))} → {_fmt(optimization.get("final_cost"))}</dd>
<dt>Function / Jacobian / total residual evaluations</dt><dd>{_h(optimization.get("nfev", "not recorded"))} / {_h(optimization.get("njev", "not recorded"))} / {_h(optimization.get("residual_evaluations", "not recorded"))}</dd>
<dt>Initial all-point residuals</dt><dd>{_h(_residuals(initial.get("pixel_residuals")))}</dd>
<dt>Actually retained all-point residuals</dt><dd>{_h(_residuals(retained))}</dd>
<dt>Solver-candidate all-point residuals ({'accepted' if optimization.get('accepted') is True else 'not accepted'})</dt><dd>{_h(_residuals(optimization.get("candidate_pixel_residuals")))}</dd></dl></div>'''


def write_alignment_refinement_report(baseline_solution, refined_solution, nodes, metadata, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    node_index = {int(row["frame_id"]): dict(row) for row in nodes}
    before_nodes = {int(row["frame_id"]): row for row in baseline_solution.get("nodes", [])}
    after_nodes = {int(row["frame_id"]): row for row in refined_solution.get("nodes", [])}
    comparisons, sections = [], []
    for index, (before, after, ids) in enumerate(_comparisons(baseline_solution, refined_solution)):
        selected_ids = _sample([node_index[fid] for fid in ids if fid in node_index])
        row = {"node_ids": list(ids), "selected_frame_ids": selected_ids,
               "selected_relative_seconds": [node_index[fid].get("relative_seconds") for fid in selected_ids],
               "selected_source_timestamps": [node_index[fid].get("timestamp_seconds") for fid in selected_ids],
               "baseline": before, "refined": after, "previews": {}}
        for side, component, solved in (("baseline", before, before_nodes), ("refined", after, after_nodes)):
            row["previews"][side] = {"retained": _preview(component, solved, node_index, selected_ids,
                output_dir, f"component_{index:03d}_{side}_retained")}
            optimization = (component or {}).get("optimization") or {}
            if optimization.get("attempted") and optimization.get("accepted") is not True:
                row["previews"][side]["candidate"] = _preview(component, solved, node_index, selected_ids,
                    output_dir, f"component_{index:03d}_{side}_UNACCEPTED_candidate", candidate=True)
        comparisons.append(row)
        matching = before is not None and after is not None
        names = f'{before.get("component_id") if before else "unmatched"} → {after.get("component_id") if after else "unmatched"}'
        panels = []
        for side, label in (("baseline", "Baseline"), ("refined", "Refined")):
            candidate_option = '<option value="candidate">UNACCEPTED solver candidate</option>' if "candidate" in row["previews"][side] else ''
            panels.append(f'''<div><h3>{label} thumbnail preview</h3><label>Displayed geometry <select id="choice-{index}-{side}"><option value="retained">Actually retained layout</option>{candidate_option}</select></label>
<p id="preview-note-{index}-{side}"></p><div id="preview-{index}-{side}" class="preview-box"></div><p id="preview-links-{index}-{side}" class="small"></p></div>''')
        warning = '<div class="notice">Component membership or anchor changed. Unmatched components are shown separately; unrelated anchor systems are never overlaid.</div>' if not matching else ''
        sections.append(f'''<section><h2>Component comparison {_h(names)} · {len(ids)} keyframes</h2>{warning}
<div class="pair">{_solver_card(before, "Baseline")}{_solver_card(after, "Refined")}</div>
<p>The same {len(selected_ids)} chronological sample IDs are selected from these {len(ids)} keyframes for each available layout. Every panel fits its own bounds, so display scales can differ.</p>
<div class="pair">{''.join(panels)}</div><details><summary>Exact selected IDs, timestamps, thumbnail dimensions and preview warnings</summary><pre id="comparison-data-{index}"></pre></details></section>''')
    diagnostic = _asset(metadata.get("diagnostic_report", "diagnostics/review.html"))
    diagnostics_link = f'<a class="diagnostic-link" href="{_h(diagnostic)}">Open the detailed refinement diagnostics</a>' if diagnostic else '<span>Detailed diagnostics path is unavailable.</span>'
    counts = metadata.get("counts") or {}
    accepted_before = sum((row.get("optimization") or {}).get("accepted") is True for row in baseline_solution.get("components", []))
    accepted_after = sum((row.get("optimization") or {}).get("accepted") is True for row in refined_solution.get("components", []))
    cards = "".join(f'<div class="card"><strong>{_h(label)}</strong>{_h(value)}</div>' for label, value in (
        ("Input keyframes", len(nodes)), ("Measured input edges", counts.get("measured_edges", "not recorded")),
        ("Accepted solver components: baseline → refined", f"{accepted_before} → {accepted_after}")))
    body = f'''<style>.pair{{display:grid;grid-template-columns:1fr 1fr;gap:22px}}section{{border-top:1px solid #34465b;padding-top:20px;margin-top:32px}}.solver-card{{background:#192637;border-radius:8px;padding:20px}}.solver-card h3{{margin:0 0 14px}}dt{{color:#acbdcd;font-size:13px;margin-top:13px}}dd{{margin:3px 0 0;font-size:14px}}.preview-box{{background:#080e16;min-height:90px;border-radius:6px}}.preview-box img{{width:100%;height:auto;display:block;max-height:850px;object-fit:contain}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;max-height:550px;overflow:auto}}select{{max-width:100%}}.diagnostic-link{{display:inline-block;margin:12px 0;font-size:18px}}@media(max-width:850px){{.pair{{grid-template-columns:1fr}}}}</style>
<div class="muted">ALIGNMENT REFINEMENT REVIEW · APPROVAL PENDING</div><h1>Baseline and refined keyframe alignment</h1>
<div class="notice"><b>This report does not approve a result or start another stage.</b><p>The actually retained layout is shown by default. Unaccepted candidates remain separately labelled inspection evidence. Each component has an independent relative anchor coordinate system; components are not assigned a geographic position, physical scale or connection by this display.</p></div>
<div class="lookup">{cards}</div><p>{diagnostics_link}</p>
<p>The input evidence, numerical settings and changes are recorded below. Solver acceptance and numerical convergence are shown separately. Robust objective values describe the capped fit and are not pixel error or independent accuracy. Pooled pixel residuals use all accepted measured point observations; a lower objective need not improve every all-point statistic. Evaluation counts depend on the Jacobian method.</p>
<p><b>Preview policy:</b> at most {PREVIEW_FRAMES} evenly spaced chronological keyframes per component, chosen without looking at residuals. Each layout canvas is bounded to {PREVIEW_SIDE} pixels on its longest side. These are mean blends of copied, reduced-resolution thermal display thumbnails. Their actual decoded dimensions are explicitly mapped to native frame pixels before applying the native homography. No native detail is invented, and no full-resolution map, every-frame registration, radiometric calibration or metric accuracy is claimed. Ghosting and exposure seams can remain.</p>
{''.join(sections) if sections else '<p class="notice">No component layouts were supplied.</p>'}
<section><h2>Settings, evidence and provenance</h2><pre id="metadata"></pre><p>The source evidence and existing workflow are not modified by this renderer. Inspect the recorded provenance and detailed diagnostics before deciding on this refinement.</p></section>'''
    data = {"metadata": metadata, "comparisons": comparisons,
            "preview_policy": {"max_frames": PREVIEW_FRAMES, "max_side": PREVIEW_SIDE,
                               "selection": "evenly spaced indices after chronological sorting by relative_seconds, falling back to timestamp_seconds",
                               "thumbnail_coordinates": "pixel-center scale from actual decoded dimensions to native raster"}}
    script = '<script>const DATA='+_json(data)+';'+SCRIPT+'</script>'
    path = output_dir/"review.html"
    path.write_text(_page("Alignment refinement comparison", body, script), encoding="utf-8")
    (output_dir/"preview_metadata.json").write_text(_json(data)+"\n", encoding="utf-8")
    return path


SCRIPT = r'''
function showPreview(i,side){const row=DATA.comparisons[i],choice=document.getElementById('choice-'+i+'-'+side).value,p=row.previews[side][choice],target=document.getElementById('preview-'+i+'-'+side),note=document.getElementById('preview-note-'+i+'-'+side),links=document.getElementById('preview-links-'+i+'-'+side);target.replaceChildren();links.replaceChildren();const fit=p.component_to_preview?' Independently fitted bounds ['+p.bounds.map(v=>v.toFixed(2)).join(', ')+']; display scale '+p.component_to_preview[0][0].toPrecision(5)+' preview pixels per component pixel. ':'';note.textContent=(choice==='candidate'?'UNACCEPTED solver candidate — not the retained result. ':'Actually retained layout. ')+p.rendered_ids.length+' / '+p.selected_ids.length+' selected thumbnails rendered.'+fit+(p.warnings??[]).join(' ');const path=p.image_path??p.footprints_path;if(path){const image=document.createElement('img');image.src=path;image.alt=(choice==='candidate'?'Unaccepted candidate':'Retained')+' '+side+' sampled thumbnail or footprint preview';image.onerror=()=>{if(target.contains(image))target.textContent='This preview file is unavailable.';};target.append(image);}else{const text=document.createElement('p');text.className='empty';text.textContent='No safe preview is available for this geometry.';target.append(text);}[[p.image_path,'Sampled thumbnail blend'],[p.footprints_path,'All native keyframe footprints']].forEach(([href,label])=>{if(!href)return;const a=document.createElement('a');a.href=href;a.textContent=label;links.append(a,document.createTextNode(' · '));});}
DATA.comparisons.forEach((row,i)=>{['baseline','refined'].forEach(side=>{document.getElementById('choice-'+i+'-'+side).onchange=()=>showPreview(i,side);showPreview(i,side);});document.getElementById('comparison-data-'+i).textContent=JSON.stringify({selected_frame_ids:row.selected_frame_ids,selected_relative_seconds:row.selected_relative_seconds,selected_source_timestamps:row.selected_source_timestamps,previews:row.previews},null,2);});document.getElementById('metadata').textContent=JSON.stringify({metadata:DATA.metadata,preview_policy:DATA.preview_policy},null,2);
'''
