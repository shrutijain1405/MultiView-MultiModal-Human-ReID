from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .alignment_report import _asset, _footprints, _geometry, _layout
from .alignment_refinement_report import PREVIEW_FRAMES, _preview, _sample, _thumbnail_to_native
from .report import _h, _json, _page


PAIR_LIMIT = 12
TEMPORAL_PAIRS = 8
WORST_PAIRS = 4
DISPLAY_SIDE = 800
CHECKER_SIZE = 24
VARIANTS = ("initial", "retained", "candidate")


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _fmt(value):
    value = _number(value)
    return "unavailable" if value is None else f"{value:.6g}"


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _index(rows, key, label):
    if not isinstance(rows, list):
        raise ValueError(f"{label} must be a list.")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or key not in row:
            raise ValueError(f"Every {label} record requires {key}.")
        value = row[key]
        if not isinstance(value, (int, str)) or isinstance(value, bool) or value in result:
            raise ValueError(f"Invalid or duplicate {key} in {label}.")
        result[value] = row
    return result


def _validate(nodes, edges, solution, validation):
    if not isinstance(solution, dict) or not isinstance(validation, dict):
        raise ValueError("Solution and validation must be objects.")
    if validation.get("schema_version") != 1:
        raise ValueError("Unsupported similarity-validation schema version.")
    ni = _index(nodes, "frame_id", "nodes")
    ei = _index(edges, "edge_id", "original edges")
    si = _index(solution.get("nodes"), "frame_id", "solution nodes")
    ci = _index(solution.get("components"), "component_id", "solution components")
    vi = _index(validation.get("edges"), "edge_id", "validation edges")
    _index(validation.get("components"), "component_id", "validation components")
    for fid, node in ni.items():
        if not isinstance(fid, int) or isinstance(fid, bool):
            raise ValueError("Native frame IDs must be integers.")
        for key in ("width", "height"):
            value = node.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 2:
                raise ValueError("Native dimensions must be integer values of at least two pixels.")
    occupied = set()
    for cid, component in ci.items():
        ids = component.get("node_ids")
        if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
            raise ValueError("Components require distinct node IDs.")
        if component.get("anchor_frame_id") not in ids:
            raise ValueError("A component anchor must belong to its node IDs.")
        for fid in ids:
            if fid not in ni or fid in occupied:
                raise ValueError("Component membership references missing or repeated native nodes.")
            if fid in si and si[fid].get("component_id") != cid:
                raise ValueError("Solution node and component membership disagree.")
            occupied.add(fid)
    if any(fid not in ni for fid in si):
        raise ValueError("Solution references an unknown native frame.")
    if any(row.get("component_id") is not None and row.get("component_id") not in ci for row in si.values()):
        raise ValueError("Solution node references an unknown component.")
    for edge in ei.values():
        if edge.get("a") not in ni or edge.get("b") not in ni:
            raise ValueError("Original edge references missing endpoints.")
    for key, row in vi.items():
        if key not in ei or (row.get("a"), row.get("b")) != (ei[key]["a"], ei[key]["b"]):
            raise ValueError("Validation edge identity or endpoint direction disagrees with original evidence.")
    return ni, ei, si, ci, vi


def _time(node):
    relative = _number(node.get("relative_seconds"))
    return relative if relative is not None else _number(node.get("timestamp_seconds"))


def _select_pairs(edges, validated, nodes):
    def order(edge):
        values = [_time(nodes[edge[side]]) for side in ("a", "b")]
        available = [value for value in values if value is not None]
        return (not available, min(available) if available else min(edge["a"], edge["b"]),
                edge["a"], edge["b"], str(edge["edge_id"]))
    ordered = sorted(edges, key=order)
    chosen = {}
    if ordered:
        for index in np.linspace(0, len(ordered)-1, min(TEMPORAL_PAIRS, len(ordered))).round().astype(int):
            edge = ordered[int(index)]
            chosen.setdefault(edge["edge_id"], {"edge": edge, "reasons": []})["reasons"].append("chronological representative")
    ranked = []
    for edge in ordered:
        row = validated.get(edge["edge_id"], {})
        stats = (row.get("withheld") or {}).get("retained") or {}
        value = _number(stats.get("p90_fraction"))
        if stats.get("valid") is True and value is not None and stats.get("valid_count", 0) > 0:
            ranked.append((value, edge))
    ranked.sort(key=lambda item: (-item[0], str(item[1]["edge_id"])))
    for value, edge in ranked[:WORST_PAIRS]:
        chosen.setdefault(edge["edge_id"], {"edge": edge, "reasons": []})["reasons"].append("largest retained withheld p90 / diagonal")
    return sorted(chosen.values(), key=lambda row: order(row["edge"]))[:PAIR_LIMIT]


def _load_thumbnail(node, evidence):
    relative = _asset(node.get("thumbnail_path"))
    if not relative:
        raise ValueError("No safe relative thumbnail path is recorded.")
    path = (evidence/relative).resolve()
    if not path.is_relative_to(evidence.resolve()):
        raise ValueError("Thumbnail resolves outside the copied evidence directory.")
    with Image.open(path) as source:
        decoded = list(source.size)
        if min(decoded) < 1 or math.prod(decoded) > 16_000_000:
            raise ValueError("Thumbnail exceeds the fixed decoding budget.")
        image = source.convert("RGB")
        image.thumbnail((DISPLAY_SIDE, DISPLAY_SIDE), Image.Resampling.LANCZOS)
        pixels = np.asarray(image, dtype=np.uint8).copy()
    height, width = pixels.shape[:2]
    conversion = _thumbnail_to_native(node["width"], node["height"], width, height)
    return pixels, conversion, {"thumbnail_path": relative, "decoded_dimensions": decoded,
        "display_dimensions": [width, height], "native_dimensions": [node["width"], node["height"]],
        "display_to_native": conversion.tolist()}


def _matrix(node, solved, variant):
    if not solved:
        raise ValueError("No solution record is available for this frame.")
    field = {"initial": "initial_frame_to_component", "retained": "frame_to_component",
             "candidate": "candidate_frame_to_component"}[variant]
    flag = {"initial": "initial_valid", "retained": "valid", "candidate": "candidate_valid"}[variant]
    result = _geometry(node, {"valid": solved.get(flag, True), "frame_to_component": solved.get(field)})
    if not result["valid"]:
        raise ValueError(result["warning"])
    matrix = np.asarray(result["frame_to_component"], dtype=float)
    if abs(matrix[2, 2]) < 1e-15:
        raise ValueError("The supplied geometry is not a finite similarity transform.")
    matrix /= matrix[2, 2]
    linear = matrix[:2, :2]
    scale2 = float(np.sum(linear[:, 0]**2))
    if (not np.allclose(matrix[2], [0, 0, 1], atol=1e-9, rtol=0)
            or np.linalg.det(linear) <= 0 or scale2 <= 0
            or not np.allclose(linear.T@linear, np.eye(2)*scale2, rtol=1e-6, atol=1e-10*scale2)):
        raise ValueError("Geometry violates the orientation-preserving similarity model.")
    return matrix


def _pair_transform(a, b, solved_a, solved_b, variant, conversion_a, conversion_b):
    if a["frame_id"] == b["frame_id"]:
        raise ValueError("Self-edge excluded: this does not provide an inter-frame alignment check.")
    if (not solved_a or not solved_b or solved_a.get("component_id") is None
            or solved_a.get("component_id") != solved_b.get("component_id")):
        raise ValueError("Endpoints have no shared component coordinate system; a relative mapping is unavailable.")
    native = np.linalg.solve(_matrix(b, solved_b, variant), _matrix(a, solved_a, variant))
    preview = np.linalg.solve(conversion_b, native@conversion_a)
    if not np.isfinite(preview).all():
        raise ValueError("The relative thumbnail transform is nonfinite.")
    return native, preview


def _render_overlap(a, b, transform, destination):
    height, width = b.shape[:2]
    support = cv2.warpPerspective(np.ones(a.shape[:2], np.float32), transform, (width, height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    warped = cv2.warpPerspective(a.astype(np.float32), transform, (width, height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    present = support > 1e-6
    warped[present] /= support[present, None]
    warped = np.clip(np.rint(warped), 0, 255).astype(np.uint8)
    rgba = np.dstack((warped, np.clip(np.rint(support*255), 0, 255).astype(np.uint8)))
    a_path = destination.name+"_a.png"
    Image.fromarray(rgba).save(destination.parent/a_path)
    yy, xx = np.indices((height, width))
    use_a = (xx//CHECKER_SIZE+yy//CHECKER_SIZE)%2 == 0
    checker = b.copy()
    checker[use_a] = (31, 42, 55)
    checker[use_a & present] = warped[use_a & present]
    checker_path = destination.name+"_checker.png"
    Image.fromarray(checker).save(destination.parent/checker_path)
    inside = cv2.erode((support > .999).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    a_edges = (cv2.Canny(cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY), 60, 120) > 0) & inside
    b_edges = cv2.Canny(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), 60, 120) > 0
    edges = np.zeros_like(b)
    edges[a_edges] = (0, 225, 255)
    edges[b_edges] = (255, 155, 40)
    edges[a_edges & b_edges] = (255, 255, 255)
    edge_path = destination.name+"_edges.png"
    Image.fromarray(edges).save(destination.parent/edge_path)
    return {"a": a_path, "checker": checker_path, "edges": edge_path,
            "raster_overlap_fraction": float(np.mean(support > .999))}


def _pair_preview(selected, nodes, solved, components, validated, output):
    edge = selected["edge"]
    a, b = nodes[edge["a"]], nodes[edge["b"]]
    sa, sb = solved.get(edge["a"]), solved.get(edge["b"])
    cid = sa.get("component_id") if sa else None
    component = components.get(cid, {})
    accepted = (component.get("optimization") or {}).get("accepted") is True
    row = {"edge_id": edge["edge_id"], "a": edge["a"], "b": edge["b"],
           "a_seconds": _time(a), "b_seconds": _time(b), "kind": edge.get("kind"),
           "selection_reasons": selected["reasons"], "component_id": cid,
           "candidate_accepted": accepted, "validation": validated.get(edge["edge_id"]),
           "variants": {}, "warnings": []}
    val = validated.get(edge["edge_id"])
    row["included_in_validation_graph"] = bool(val is not None and val.get("component_id") is not None)
    if not row["included_in_validation_graph"]:
        row["warnings"].append("Excluded, rejected or disconnected from the validation graph; a relative mapping from other links does not establish this pair's match validity.")
    try:
        pixels_a, ca, meta_a = _load_thumbnail(a, output/"evidence")
        pixels_b, cb, meta_b = _load_thumbnail(b, output/"evidence")
        row.update(source_a=meta_a, source_b=meta_b, viewport={"frame_id": b["frame_id"],
            "width": pixels_b.shape[1], "height": pixels_b.shape[0],
            "bounds": [-.5, -.5, pixels_b.shape[1]-.5, pixels_b.shape[0]-.5],
            "display_to_native": cb.tolist()})
        b_name = f"pair_{selected['index']:03d}_b.png"
        Image.fromarray(pixels_b).save(output/b_name)
        row["b_path"] = b_name
        for variant in VARIANTS:
            label = "Initial training-only tree" if variant == "initial" else "Actually retained similarity" if variant == "retained" else "Accepted solver candidate" if accepted else "UNACCEPTED solver candidate"
            item = {"available": False, "label": label}
            try:
                native, transform = _pair_transform(a, b, sa, sb, variant, ca, cb)
                paths = _render_overlap(pixels_a, pixels_b, transform,
                    output/f"pair_{selected['index']:03d}_{variant}")
                item.update(available=True, native_a_to_b=native.tolist(),
                            thumbnail_a_to_b=transform.tolist(), **paths)
            except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
                item["reason"] = str(error)
            row["variants"][variant] = item
    except (OSError, ValueError, Image.DecompressionBombError, cv2.error) as error:
        row["warnings"].append(str(error))
        for variant in VARIANTS:
            row["variants"][variant] = {"available": False, "reason": "Thumbnail unavailable; no overlap image was rendered."}
    return row


def _stats(value):
    if not isinstance(value, dict) or value.get("valid") is not True:
        return "unavailable"
    fraction = _number(value.get("p90_fraction"))
    percent = "unavailable" if fraction is None else _fmt(fraction*100)+"% of diagonal"
    return f"p90 {percent} ({_fmt(value.get('p90_px'))} native px); median {_fmt(value.get('median_px'))} px; {value.get('valid_count', 'unknown')}/{value.get('count', 'unknown')} valid"


def _component_footprints(component, nodes, solved, output, index):
    previews = {}
    selected_ids = _sample([nodes[fid] for fid in component["node_ids"]])
    for variant in VARIANTS:
        item = {"available": False, "selected_frame_ids": selected_ids}
        try:
            records, aliases = [], {}
            for fid in component["node_ids"]:
                matrix = _matrix(nodes[fid], solved.get(fid), variant)
                aliases[fid] = {"valid": True, "frame_to_component": matrix.tolist()}
                records.append(_geometry(nodes[fid], aliases[fid]))
            width, height, display, bounds = _layout(records, DISPLAY_SIDE)
            name = f"component_{index:03d}_{variant}_footprints.svg"
            _footprints({"width": width, "height": height, "frames": records}, output/name)
            item.update(available=True, path=name, bounds=bounds, width=width, height=height,
                        component_to_preview=display.tolist())
            item["mosaic"] = _preview(component, aliases, nodes, selected_ids, output,
                                     f"component_{index:03d}_{variant}_mean")
            item["mosaic"]["source"] = variant+" similarity geometry"
        except (ValueError, OverflowError, np.linalg.LinAlgError, cv2.error) as error:
            item["reason"] = str(error)
        previews[variant] = item
    return previews


def write_similarity_review(nodes, original_edges, solution, validation, output_dir):
    ni, ei, si, ci, vi = _validate(nodes, original_edges, solution, validation)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    chosen = _select_pairs(original_edges, vi, ni)
    pairs = [_pair_preview(dict(row, index=index), ni, si, ci, vi, output)
             for index, row in enumerate(chosen)]
    vc = {row["component_id"]: row for row in validation["components"]}
    components, sections = [], []
    for index, component in enumerate(ci.values()):
        cid = component["component_id"]
        opt = component.get("optimization") or {}
        val = vc.get(cid, {})
        evidence = val.get("evidence") or {}
        previews = _component_footprints(component, ni, si, output, index)
        components.append({"component": component, "validation": val, "previews": previews})
        residual_rows = []
        for variant in VARIANTS:
            label = {"initial": "Initial training-only tree", "retained": "Actually retained similarity", "candidate": "Solver candidate (accepted)" if opt.get("accepted") is True else "UNACCEPTED solver candidate"}[variant]
            residual_rows.append(f'<tr><td>{_h(label)}</td><td>{_h(_stats((val.get("training") or {}).get(variant)))}</td><td>{_h(_stats((val.get("withheld") or {}).get(variant)))}</td></tr>')
        maps = []
        for variant, preview in previews.items():
            label = {"initial": "Initial training-only tree", "retained": "Actually retained similarity", "candidate": "Accepted candidate" if opt.get("accepted") is True else "UNACCEPTED candidate"}[variant]
            if preview["available"]:
                mosaic = preview.get("mosaic") or {}
                raster = mosaic.get("image_path")
                image = f'<img class="footprint" src="{_h(raster)}" alt="{_h(label)} sampled thumbnail mean blend">' if raster else '<p>Thumbnail blend unavailable; native-geometry footprints remain available.</p>'
                maps.append(f'<div><h4>{_h(label)}</h4>{image}<p>{len(mosaic.get("rendered_ids", []))}/{len(preview["selected_frame_ids"])} selected thumbnails rendered. Independently fitted bounds {_h(preview["bounds"])}; scale {_fmt(preview["component_to_preview"][0][0])} preview px / component px.</p><p><a href="{_h(preview["path"])}">Inspect all native keyframe footprints</a></p><p>{_h(" ".join(mosaic.get("warnings", [])))}</p></div>')
            else:
                maps.append(f'<div><h4>{_h(label)}</h4><p>{_h(preview.get("reason"))}</p></div>')
        sections.append(f'''<section><h2>Component {_h(cid)} · {len(component['node_ids'])} keyframes</h2>
<div class="two"><div><h3>Numerical solve</h3><p>Status: <b>{_h(component.get('status'))}</b><br>Numerical convergence: {_h(opt.get('success', 'not recorded'))}<br>Candidate accepted by solver: <b>{_h(opt.get('accepted', 'not recorded'))}</b><br>Actually retained: {'accepted optimized similarity' if opt.get('accepted') is True else 'training-only initialization'}</p><p>{_h(opt.get('message', 'No termination message recorded.'))}</p><p>Robust training objective: {_fmt(opt.get('initial_cost'))} → {_fmt(opt.get('final_cost'))}; function evaluations: {_h(opt.get('nfev', 'not recorded'))}.</p></div>
<div><h3>Withheld correspondence evidence</h3><p>Recorded assessment: <b>{_h(evidence.get('status', 'unavailable'))}</b></p><p>{_h(evidence.get('reason', 'No held-out assessment was supplied.'))}</p><p>{_h(evidence.get('edge_count', 'unknown'))} assessed edges. Mean normalized change: {_fmt(evidence.get('mean_delta_fraction'))}; recorded 95% interval: {_h(evidence.get('confidence_interval_95'))}.</p><p>This assessment is separate from numerical acceptance. It cannot approve a map or establish physical accuracy.</p></div></div>
<div class="table-scroll"><table><thead><tr><th>Geometry</th><th>Training correspondences</th><th>Withheld correspondences</th></tr></thead><tbody>{''.join(residual_rows)}</tbody></table></div>
<h3>Global layout overview from sampled thumbnails</h3><div class="three">{''.join(maps)}</div><p>Each overview is a diagnostic mean blend of the same at most {PREVIEW_FRAMES} evenly spaced chronological keyframes, bounded to {DISPLAY_SIDE} pixels per side. It is not a native-resolution map or a compositor correction; averaging can hide disagreement, so inspect the unblended pair views below. Panels fit their own bounds and can have different zoom. Components have independent anchor coordinates and no inferred relationship to one another.</p></section>''')
    selection = {"maximum_pairs": PAIR_LIMIT, "chronological_quantiles": TEMPORAL_PAIRS,
        "worst_retained_withheld_p90_fraction": WORST_PAIRS,
        "rule": "Union of eight evenly spaced chronological original-edge indices and four largest valid retained withheld p90_fraction values; ties by edge ID; duplicates retained once. Missing validation is not ranked. Time falls back to source timestamp then frame ID.",
        "selected_edge_ids": [row["edge_id"] for row in pairs], "original_edge_count": len(original_edges)}
    data = _clean({"schema_version": 1, "selection": selection, "pairs": pairs, "components": components,
        "validation": validation, "model": "orientation-preserving similarity", "solution_settings": solution.get("settings"),
        "display_policy": {"max_side": DISPLAY_SIDE, "checker_size": CHECKER_SIZE,
            "component_preview_max_frames": PREVIEW_FRAMES,
            "component_preview_selection": "same evenly spaced chronological keyframe IDs for all variants",
            "canny_thresholds": [60, 120], "edge_thresholds_purpose": "display only; no matching, validation or acceptance changes",
            "raster_support": "Full displayed thumbnail rectangle; geometric support is not the feature exclusion mask."}})
    body = f'''<style>section{{border-top:1px solid #34465b;margin-top:30px;padding-top:18px}}.two,.three{{display:grid;gap:20px;grid-template-columns:repeat(2,minmax(0,1fr))}}.three{{grid-template-columns:repeat(3,minmax(0,1fr))}}.view{{background:#0a1019;min-height:80px;border:1px solid #34465b}}.view img{{display:block;width:100%;height:auto;image-rendering:auto}}.view p{{padding:20px}}.footprint{{width:100%;height:260px;object-fit:contain}}.controls{{display:flex;gap:18px;flex-wrap:wrap;margin:18px 0}}.controls label{{display:flex;flex-direction:column;gap:6px}}.controls select{{max-width:100%;min-width:180px}}.table-scroll{{overflow-x:auto}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;max-height:500px;overflow:auto}}.small{{font-size:13px;color:#acbdcd}}@media(max-width:800px){{.two,.three{{grid-template-columns:1fr}}}}</style>
<div class="muted">SIMILARITY MODEL CHECKPOINT · REVIEW REQUIRED</div><h1>Does a constrained similarity model explain the saved matches?</h1>
<div class="notice"><b>This report records a separate review checkpoint; it does not approve a result or advance the workflow.</b><p>Initial geometry comes from a training-only tree. Solver acceptance and performance on withheld correspondences are reported separately. An unaccepted candidate never replaces the retained layout in this display.</p></div>
<p>A similarity allows translation, rotation and uniform scale. Finite valid transforms do not show that this model describes every visible surface. Parallax, independently moving objects, upstream mismatches and intensity changes can still produce disagreement. No root cause is inferred from the images or residuals alone.</p>
{''.join(sections) if sections else '<p class="notice">No components were supplied.</p>'}
<section><h2>Unblended overlap inspector</h2><p>The same automatically selected pair and the same fixed frame-B thumbnail viewport are used before and after. Switch between warped A, B, a checkerboard and colored edges to inspect disagreement without averaging the two images.</p>
<div class="controls"><label>Pair<select id="pair"></select></label><label>Right-hand geometry<select id="variant"><option value="retained">Actually retained similarity</option><option value="candidate">Solver candidate — acceptance labelled below</option></select></label><label>View<select id="mode"><option value="checker">Unblended checkerboard</option><option value="a">Warped frame A</option><option value="b">Reference frame B</option><option value="edges">Colored edge overlay</option></select></label></div>
<p id="pair-description"></p><div class="two"><div><h3>Initial training-only tree</h3><div id="initial-view" class="view"></div><p id="initial-note"></p></div><div><h3 id="after-title">Actually retained similarity</h3><div id="after-view" class="view"></div><p id="after-note"></p></div></div>
<p class="small">Checkerboard squares select one image at a time; no A/B averaging occurs. Dark A squares indicate no geometric source support. Edge colors: A cyan, B orange, coincident edge pixels white. Edge extraction uses fixed display-only Canny thresholds 60/120; this changes no matching or acceptance rule. Geometric raster support is distinct from the unchanged feature exclusion masks.</p>
<p id="thumbnail-note"></p><details><summary>Exact pair coordinates, selection, transform availability and recorded validation</summary><pre id="pair-data"></pre></details></section>
<section><h2>Selection, scope and provenance</h2><p>{_h(selection['rule'])} Up to {PAIR_LIMIT} examples are displayed; no images are handpicked. Model-invalid or unrecovered selected cases remain visible as unavailable instead of being replaced with more favorable pairs.</p><p>Thumbnails are copied display images, resampled only if larger than {DISPLAY_SIDE} pixels per side. Actual decoded and displayed dimensions are recorded. Each thumbnail pixel center maps to native coordinates before applying A → B = inverse(G_B) × G_A. Full native resolution, radiometric temperature, a complete video map and independent physical accuracy are not claimed.</p><p>Withheld correspondences were already selected as inliers upstream, and different edges can share image features. Holding them out from this fit does not make them independent ground truth. A recorded confidence interval depends on the supplied validation policy and does not quantify map-position uncertainty. No thresholds, mask recipes or geometry are changed by this renderer.</p><details open><summary>Recorded policy, limitations, settings and selection</summary><pre id="policy"></pre></details><p>See the saved validation.json, solution.json and runner provenance alongside this review for the complete evidence. Any original baseline_solution.json is an upstream-informed reference, not the training-only initialization used here.</p></section>'''
    path = output/"review.html"
    path.write_text(_page("Similarity model review", body, '<script>const DATA='+_json(data)+';'+SCRIPT+'</script>'), encoding="utf-8")
    (output/"similarity_preview_metadata.json").write_text(_json(data)+"\n", encoding="utf-8")
    return path


SCRIPT = r'''
const pairControl=document.getElementById('pair'),variantControl=document.getElementById('variant'),modeControl=document.getElementById('mode');
DATA.pairs.forEach((p,i)=>{const o=document.createElement('option');o.value=i;o.textContent=String(p.edge_id)+' · '+p.a+' → '+p.b+' · '+p.selection_reasons.join('; ');pairControl.append(o);});
function displayPair(){const p=DATA.pairs[Number(pairControl.value)],variant=variantControl.value,mode=modeControl.value;if(!p){document.getElementById('pair-description').textContent='No original measured pairs are available for inspection.';return;}const afterLabel=variant==='candidate'?(p.candidate_accepted?'Accepted solver candidate':'UNACCEPTED solver candidate — inspection only'):'Actually retained similarity';document.getElementById('after-title').textContent=afterLabel;document.getElementById('pair-description').textContent='Frame '+p.a+' ('+(p.a_seconds??'unknown')+' s) → frame '+p.b+' ('+(p.b_seconds??'unknown')+' s). '+p.selection_reasons.join('; ')+'. '+p.warnings.join(' ');[['initial','initial-view','initial-note'],[variant,'after-view','after-note']].forEach(([v,id,noteId])=>{const item=p.variants[v],target=document.getElementById(id),note=document.getElementById(noteId);target.replaceChildren();const src=mode==='b'?p.b_path:(item?.available?item[mode]:null);if(src){const image=document.createElement('img');image.src=src;image.alt=(v==='initial'?'Initial training-only tree':afterLabel)+'; '+mode+'; fixed frame B thumbnail coordinates';image.onerror=()=>{if(target.contains(image))target.textContent='Rendered image file is unavailable.';};target.append(image);}else{const paragraph=document.createElement('p');paragraph.textContent=item?.reason??'No safe mapping is available.';target.append(paragraph);}const stats=p.validation?.withheld?.[v];const residual=stats?.valid&&Number.isFinite(stats.p90_fraction)?(100*stats.p90_fraction).toPrecision(5)+'% of diagonal':'unavailable';note.textContent=(item?.available?'Model-valid relative transform. Geometric A coverage of B raster: '+(100*item.raster_overlap_fraction).toFixed(1)+'%. ':'Mapping unavailable: '+(item?.reason??'not recorded')+'. ')+'Withheld p90: '+residual+'.';});const a=p.source_a,b=p.source_b;document.getElementById('thumbnail-note').textContent=a&&b?'A: decoded '+a.decoded_dimensions.join(' × ')+', displayed '+a.display_dimensions.join(' × ')+', native '+a.native_dimensions.join(' × ')+'. B: decoded '+b.decoded_dimensions.join(' × ')+', displayed '+b.display_dimensions.join(' × ')+', native '+b.native_dimensions.join(' × ')+'. Both panels use exactly the same B viewport and scale; detail is limited to these thumbnails.':'No thumbnail comparison is available.';document.getElementById('pair-data').textContent=JSON.stringify(p,null,2);}
pairControl.onchange=displayPair;variantControl.onchange=displayPair;modeControl.onchange=displayPair;displayPair();document.getElementById('policy').textContent=JSON.stringify({selection:DATA.selection,display_policy:DATA.display_policy,validation_policy:DATA.validation.policy,limitations:DATA.validation.limitations,solution_settings:DATA.solution_settings},null,2);
'''
