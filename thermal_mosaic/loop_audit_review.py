from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .alignment_report import _asset
from .alignment_refinement_report import PREVIEW_FRAMES, _preview, _sample
from .report import _h, _json, _page
from .similarity_review import (
    DISPLAY_SIDE, _clean, _fmt, _index, _load_thumbnail, _matrix, _number,
    _pair_transform, _render_overlap, _time, _validate,
)


PAIR_LIMIT = 12
CASE_LABELS = {"temporal_only": "Temporal links only", "full_graph": "Temporal + loop links",
               "family_holdout": "Loop families withheld"}


def _timeline(nodes, solution, edges, training_ids, withheld_ids, destination):
    solved = {row["frame_id"]: row for row in solution["nodes"]}
    components = solution["components"]
    times = {fid: _time(node) for fid, node in nodes.items()}
    all_times = bool(times) and all(value is not None for value in times.values())
    coordinates = times if all_times else {fid: float(fid) for fid in nodes}
    low, high = (min(coordinates.values()), max(coordinates.values())) if coordinates else (0, 1)
    span = max(high-low, 1e-9)
    width, left, right = 1200, 130, 25
    height = max(145, 90+38*len(components))
    rows = {component["component_id"]: 55+38*i for i, component in enumerate(components)}
    def x(fid):
        return left+(coordinates[fid]-low)/span*(width-left-right)
    def y(fid):
        return rows.get((solved.get(fid) or {}).get("component_id"))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Temporal graph with separate component rows">',
             '<rect width="100%" height="100%" fill="#0e1722"/>']
    for cid, yy in rows.items():
        parts.append(f'<text x="8" y="{yy+4}" fill="#dce8f3" font-size="12">Component {_h(cid)}</text><line x1="{left}" y1="{yy}" x2="{width-right}" y2="{yy}" stroke="#243548"/>')
    accepted = {row["edge_id"] for row in solution.get("edges", [])}
    training_ids, withheld_ids = set(training_ids), set(withheld_ids)
    counts = {"active_temporal": 0, "active_non_temporal": 0, "heldout_links": 0,
              "rejected_training_links": 0, "disconnected_chronological_boundaries": 0}
    for edge in edges:
        a, b, eid = edge["a"], edge["b"], edge["edge_id"]
        ya, yb = y(a), y(b)
        if ya is None or yb is None:
            continue
        withheld = eid in withheld_ids
        active = eid in accepted
        rejected = eid in training_ids and not active
        if not (withheld or active or rejected):
            continue
        temporal = edge.get("kind", "temporal") == "temporal"
        color = "#f2bf64" if withheld else "#e58d9b" if rejected else "#55718c" if temporal else "#57d9d0"
        dash = ' stroke-dasharray="5 4"' if withheld else ' stroke-dasharray="2 4"' if rejected else ''
        label = "withheld from this case" if withheld else "rejected training edge" if rejected else "active temporal edge" if temporal else "active non-temporal edge"
        if withheld:
            counts["heldout_links"] += 1
        elif rejected:
            counts["rejected_training_links"] += 1
        else:
            counts["active_temporal" if temporal else "active_non_temporal"] += 1
        xa, xb = x(a), x(b)
        if temporal and not withheld and ya == yb:
            shape = f'<line x1="{xa:.3f}" y1="{ya}" x2="{xb:.3f}" y2="{yb}"'
        else:
            lift = 12+min(20, abs(xb-xa)/25)
            shape = f'<path d="M{xa:.3f},{ya} Q{(xa+xb)/2:.3f},{min(ya,yb)-lift:.3f} {xb:.3f},{yb}" fill="none"'
        parts.append(shape+f' stroke="{color}" stroke-width="1"{dash}><title>{_h(eid)}: {a} → {b}; {label}</title>'+('</line>' if shape.startswith('<line') else '</path>'))
    ordered = sorted(nodes, key=lambda fid: (coordinates[fid], fid))
    boundaries = []
    for a, b in zip(ordered, ordered[1:]):
        ca, cb = (solved.get(a) or {}).get("component_id"), (solved.get(b) or {}).get("component_id")
        if ca != cb:
            xx = (x(a)+x(b))/2
            counts["disconnected_chronological_boundaries"] += 1
            boundaries.append({"a": a, "b": b, "component_a": ca, "component_b": cb})
            parts.append(f'<line x1="{xx:.3f}" y1="25" x2="{xx:.3f}" y2="{height-40}" stroke="#db6a79" stroke-width="1" stroke-dasharray="2 5" opacity=".55"><title>Chronological boundary {a} → {b}: separate components; no relative spatial transform</title></line>')
    for fid in ordered:
        yy = y(fid)
        if yy is not None:
            parts.append(f'<circle cx="{x(fid):.3f}" cy="{yy}" r="1.8" fill="#dce8f3"><title>Frame {fid}; time {_h(times[fid])} s; component {_h(solved[fid].get("component_id"))}</title></circle>')
    for index in range(6):
        value = low+(high-low)*index/5
        xx = left+(width-left-right)*index/5
        parts.append(f'<text x="{xx:.3f}" y="{height-18}" text-anchor="middle" fill="#b5c8da" font-size="11">{value:.3g}</text>')
    unit = "Relative/source timestamp (seconds)" if all_times else "Frame ID (one or more timestamps unavailable)"
    parts.append(f'<text x="{width/2}" y="{height-2}" text-anchor="middle" fill="#b5c8da" font-size="11">{unit}</text></svg>')
    destination.write_text("".join(parts), encoding="utf-8")
    return {"path": destination.name, "counts": counts, "boundaries": boundaries,
            "coordinate": unit, "bounds": [low, high]}


def _overview(solution, nodes, output, case_index):
    solved = {row["frame_id"]: row for row in solution["nodes"]}
    previews = []
    for index, component in enumerate(solution["components"]):
        ids = _sample([nodes[fid] for fid in component["node_ids"]])
        row = {"component_id": component["component_id"], "anchor_frame_id": component["anchor_frame_id"],
            "node_ids": component["node_ids"], "status": component.get("status"),
            "optimization": component.get("optimization") or {}, "selected_frame_ids": ids}
        try:
            aliases = {fid: {"valid": True, "frame_to_component": _matrix(nodes[fid], solved.get(fid), "retained").tolist()}
                       for fid in component["node_ids"]}
            row["preview"] = _preview(component, aliases, nodes, ids, output,
                f"case_{case_index:02d}_component_{index:03d}_retained")
        except (ValueError, np.linalg.LinAlgError) as error:
            row["preview"] = {"image_path": None, "footprints_path": None, "warnings": [str(error)],
                              "selected_ids": ids, "rendered_ids": []}
        previews.append(row)
    return previews


def _pair_case(edge, case, nodes, source_a, source_b, ca, cb, output, name):
    solved = {row["frame_id"]: row for row in case["solution"]["nodes"]}
    sa, sb = solved.get(edge["a"]), solved.get(edge["b"])
    cid = sa.get("component_id") if sa else None
    component = next((row for row in case["solution"]["components"] if row["component_id"] == cid), {})
    accepted = (component.get("optimization") or {}).get("accepted") is True
    row = {"component_a": cid, "component_b": sb.get("component_id") if sb else None,
           "numerically_accepted": accepted, "in_training_graph": edge["edge_id"] in case.get("training_edge_ids", []),
           "solver_edge_accepted": edge["edge_id"] in {item["edge_id"] for item in case["solution"].get("edges", [])},
           "variants": {}}
    for variant in ("retained", "candidate"):
        item = {"available": False, "label": "Actually retained layout" if variant == "retained" else "Accepted solver candidate" if accepted else "UNACCEPTED solver candidate"}
        try:
            native, display = _pair_transform(nodes[edge["a"]], nodes[edge["b"]], sa, sb, variant, ca, cb)
            paths = _render_overlap(source_a, source_b, display, output/(name+"_"+variant))
            item.update(available=True, native_a_to_b=native.tolist(), thumbnail_a_to_b=display.tolist(), **paths)
        except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
            item["reason"] = str(error)
        row["variants"][variant] = item
    return row


def _selected_pairs(edges, families, nodes):
    indexed = {edge["edge_id"]: edge for edge in edges}
    def order(edge):
        times = [_time(nodes[edge[key]]) for key in ("a", "b")]
        known = [value for value in times if value is not None]
        return (not known, min(known) if known else min(edge["a"], edge["b"]),
                edge["a"], edge["b"], str(edge["edge_id"]))
    representatives = []
    for family in families:
        candidates = [indexed[eid] for eid in family.get("edge_ids", []) if eid in indexed]
        if candidates:
            def gap(edge):
                a, b = _time(nodes[edge["a"]]), _time(nodes[edge["b"]])
                return (a is None or b is None, abs(a-b) if a is not None and b is not None else abs(edge["a"]-edge["b"]), str(edge["edge_id"]))
            representatives.append((min(candidates, key=gap), family["family_id"]))
    representatives.sort(key=lambda item: (order(item[0]), str(item[1])))
    chosen = {}
    if representatives:
        for index in np.linspace(0, len(representatives)-1, min(6, len(representatives))).round().astype(int):
            edge, family_id = representatives[int(index)]
            chosen.setdefault(edge["edge_id"], {"edge": edge, "reasons": []})["reasons"].append(f"deterministic loop-family representative: {family_id}")
    temporal = sorted([edge for edge in edges if edge.get("kind", "temporal") == "temporal"] or edges, key=order)
    if temporal:
        for index in np.linspace(0, len(temporal)-1, min(6, len(temporal))).round().astype(int):
            edge = temporal[int(index)]
            chosen.setdefault(edge["edge_id"], {"edge": edge, "reasons": []})["reasons"].append("chronological temporal representative")
    return sorted(chosen.values(), key=lambda item: order(item["edge"]))[:PAIR_LIMIT]


def _pairs(selected, cases, nodes, families, audit, output):
    result = []
    for index, item in enumerate(selected):
        edge = item["edge"]
        row = {"edge_id": edge["edge_id"], "a": edge["a"], "b": edge["b"],
            "a_seconds": _time(nodes[edge["a"]]), "b_seconds": _time(nodes[edge["b"]]),
            "selection_reasons": item["reasons"], "kind": edge.get("kind", "temporal"),
            "family_ids": [family["family_id"] for family in families if edge["edge_id"] in family.get("edge_ids", [])],
            "cases": {}, "warnings": []}
        comparisons = [audit.get("comparisons", {}).get("temporal_only_vs_full_graph", {})]+audit.get("heldout_families", [])
        row["recorded_comparisons"] = [record for comparison in comparisons for record in comparison.get("edges", []) if record.get("edge_id") == edge["edge_id"]]
        try:
            a, ca, ma = _load_thumbnail(nodes[edge["a"]], output/"evidence")
            b, cb, mb = _load_thumbnail(nodes[edge["b"]], output/"evidence")
            row.update(source_a=ma, source_b=mb, viewport={"frame_id": edge["b"], "width": b.shape[1], "height": b.shape[0],
                "bounds": [-.5, -.5, b.shape[1]-.5, b.shape[0]-.5], "display_to_native": cb.tolist()})
            name = f"pair_{index:03d}_reference_b.png"
            Image.fromarray(b).save(output/name)
            row["b_path"] = name
            for case_index, (case_id, case) in enumerate(cases.items()):
                row["cases"][case_id] = _pair_case(edge, case, nodes, a, b, ca, cb, output,
                    f"pair_{index:03d}_case_{case_index:02d}")
        except (OSError, ValueError, Image.DecompressionBombError, cv2.error) as error:
            row["warnings"].append(str(error))
            for case_id in cases:
                row["cases"][case_id] = {"variants": {variant: {"available": False, "reason": "Copied thumbnails unavailable; no overlap image rendered."} for variant in ("retained", "candidate")}}
        result.append(row)
    return result


def _stat(value):
    if not isinstance(value, dict) or value.get("available") is not True:
        return "unavailable"
    return f"p90 {_fmt(value.get('p90_px'))} px; mean {_fmt(value.get('mean_px'))} px; median {_fmt(value.get('median_px'))} px; {value.get('count', 'unknown')} observations"


def _comparison_table(comparison, before, after):
    requested, common = comparison.get("requested_points"), comparison.get("common_points")
    coverage = _number(comparison.get("coverage_fraction"))
    percentage = "unavailable" if coverage is None else _fmt(coverage*100)+"%"
    return f'''<p><b>Common comparison population:</b> {_h(common if common is not None else 'unavailable')} / {_h(requested if requested is not None else 'unknown')} requested point observations ({percentage}); {len(comparison.get('common_edge_ids', []))} common edges. Only the identical observations with valid mappings in both cases enter these pooled scores. Missing coverage is shown separately and is never counted as zero error.</p>
<div class="table-scroll"><table><thead><tr><th>Case</th><th>Residuals on that common population</th></tr></thead><tbody><tr><td>{_h(CASE_LABELS.get(before, before))}</td><td>{_h(_stat(comparison.get(before)))}</td></tr><tr><td>{_h(CASE_LABELS.get(after, after))}</td><td>{_h(_stat(comparison.get(after)))}</td></tr></tbody></table></div>
<p>{len(comparison.get('unassessable_edges', []))} edges have unassessable observations or unavailable comparisons; see the recorded reasons below.</p>'''


def _conclusion(audit):
    common = (audit.get("comparisons") or {}).get("temporal_only_vs_full_graph") or {}
    before, after = common.get("temporal_only") or {}, common.get("full_graph") or {}
    n = common.get("common_points", 0)
    if n and before.get("available") is True and after.get("available") is True:
        lead = (f"On {n} shared withheld temporal observations, the p90 residual is "
                f"{_fmt(before.get('p90_px'))} px with temporal links only and "
                f"{_fmt(after.get('p90_px'))} px with loop links enabled.")
    else:
        lead = "The supplied audit does not provide a shared, valid temporal test population for a direct residual comparison."
    families = audit.get("heldout_families", [])
    comparable = sum(bool(row.get("common_points", 0)) for row in families)
    return lead+f" {comparable} / {len(families)} withheld loop families have at least some comparable observations. Connectivity coverage and the unblended images remain part of the review; these statistics do not establish map accuracy."


def _sfm_section(summary):
    if summary is None:
        return '<section><h2>Optional structure-from-motion evidence</h2><p>No structure-from-motion preflight or reconstruction result was supplied to this report.</p></section>'
    status = summary.get("status", "not recorded") if isinstance(summary, dict) else "unsupported summary"
    visuals = []
    if isinstance(summary, dict):
        for key in ("preview_path", "points_preview_path", "trajectory_preview_path"):
            path = _asset(summary.get(key))
            if path:
                visuals.append(f'<div><img class="overview" src="{_h(path)}" alt="Optional structure-from-motion diagnostic"><p>{_h(key)}</p></div>')
    return f'<section><h2>Optional structure-from-motion evidence</h2><p>Recorded status: <b>{_h(status)}</b>. This section only displays a supplied preflight or result; it does not launch reconstruction or imply that camera registration succeeded.</p><div class="three">{"".join(visuals)}</div><details><summary>Supplied SfM evidence</summary><pre id="sfm-data"></pre></details></section>'


def write_loop_audit_review(nodes, edges, solutions_by_case, audit, manifest, output_dir, sfm_summary=None):
    if not isinstance(audit, dict) or audit.get("schema_version") != 1:
        raise ValueError("Unsupported loop-audit schema version.")
    if not isinstance(solutions_by_case, dict) or not isinstance(manifest, dict):
        raise ValueError("Case solutions and manifest must be objects.")
    if not isinstance(audit.get("cases", {}), dict):
        raise ValueError("Audit cases must be an object.")
    _validate(nodes, edges, {"nodes": [], "components": []}, {"schema_version": 1, "edges": [], "components": []})
    ni = _index(nodes, "frame_id", "nodes")
    ei = _index(edges, "edge_id", "original edges")
    families = audit.get("families", [])
    _index(families, "family_id", "loop families")
    if any(eid not in ei for family in families for eid in family.get("edge_ids", [])):
        raise ValueError("Loop family references an unknown original edge.")
    cases = {}
    for case_id, solution in solutions_by_case.items():
        if not isinstance(case_id, str):
            raise ValueError("Case identifiers must be strings.")
        _validate(nodes, edges, solution, {"schema_version": 1, "edges": [], "components": []})
        recorded = (audit.get("cases") or {}).get(case_id, {})
        case = {"solution": solution, "training_edge_ids": recorded.get("training_edge_ids", []),
                "withheld_family_ids": recorded.get("withheld_family_ids", []), "counts": recorded.get("counts", {})}
        if any(eid not in ei for eid in case["training_edge_ids"]):
            raise ValueError("A training graph references an unknown original edge.")
        cases[case_id] = case
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rendered, sections, counts = {}, [], []
    for index, (case_id, case) in enumerate(cases.items()):
        solution = case["solution"]
        withheld = {eid for family in families if family["family_id"] in case["withheld_family_ids"] for eid in family.get("edge_ids", [])}
        timeline = _timeline(ni, solution, edges, case["training_edge_ids"], withheld, output/f"case_{index:02d}_timeline.svg")
        previews = _overview(solution, ni, output, index)
        numerical = sum((component.get("optimization") or {}).get("accepted") is True for component in solution["components"])
        covered = len({fid for component in solution["components"] for fid in component["node_ids"]})
        valid = sum(row.get("valid") is True for row in solution["nodes"])
        largest = max((len(component["node_ids"]) for component in solution["components"]), default=0)
        coverage = {"input_keyframes": len(nodes), "component_keyframes": covered, "valid_keyframe_transforms": valid,
            "components": len(solution["components"]), "largest_component_keyframes": largest,
            "accepted_optimized_components": numerical, "accepted_solver_edges": len(solution.get("edges", []))}
        rendered[case_id] = {"label": CASE_LABELS.get(case_id, case_id), "coverage": coverage,
            "counts": case["counts"], "training_edge_ids": case["training_edge_ids"],
            "withheld_family_ids": case["withheld_family_ids"], "timeline": timeline, "previews": previews}
        counts.append(f'<tr><td>{_h(CASE_LABELS.get(case_id,case_id))}</td><td>{covered}/{len(nodes)}</td><td>{valid}</td><td>{len(solution["components"])}</td><td>{largest}</td><td>{numerical}/{len(solution["components"])}</td></tr>')
        maps = []
        for component in previews:
            p, opt = component["preview"], component["optimization"]
            path = p.get("image_path") or p.get("footprints_path")
            image = f'<img class="overview" src="{_h(path)}" alt="Retained component layout">' if path else '<p>No safe component preview is available.</p>'
            fit = f'Own bounds {_h(p.get("bounds"))}; scale {_fmt(p.get("component_to_preview", [[None]])[0][0])} display px / component px.'
            links = f'<a href="{_h(p["footprints_path"])}">All keyframe footprints</a>' if p.get("footprints_path") else ''
            maps.append(f'<article><h3>Component {_h(component["component_id"])} · {len(component["node_ids"])} keyframes</h3><p>Retained status: <b>{_h(component["status"])}</b>; numerical convergence {_h(opt.get("success"))}; candidate accepted {_h(opt.get("accepted"))}.</p>{image}<p>{len(p.get("rendered_ids", []))}/{len(component["selected_frame_ids"])} selected thumbnails rendered. {fit} {links}</p><p>{_h(" ".join(p.get("warnings", [])))}</p></article>')
        sections.append(f'<section><h2>{_h(CASE_LABELS.get(case_id,case_id))}</h2><p>{len(case["training_edge_ids"])} training graph edges; withheld families: {_h(case["withheld_family_ids"])}. Component IDs apply only within this case.</p><img class="timeline" src="{_h(timeline["path"])}" alt="Chronological graph and disconnected component boundaries"><p class="small">Gray-blue: active temporal links. Cyan: active non-temporal links. Dashed amber: withheld family links, not active connections. Dotted pink: rejected training links. Red vertical marks: consecutive keyframes in separate components; their spatial relation is unavailable. Horizontal placement is time or frame ID, not a recovered flight path.</p><div class="component-grid">{"".join(maps)}</div></section>')
    selected = _selected_pairs(edges, families, ni)
    pairs = _pairs(selected, cases, ni, families, audit, output)
    temporal = (audit.get("comparisons") or {}).get("temporal_only_vs_full_graph", {})
    family_html = []
    for row in audit.get("heldout_families", []):
        family_html.append(f'<article><h3>Withheld family {_h(row.get("family_id"))}</h3>{_comparison_table(row, "full_graph", "family_holdout")}</article>')
    compact_audit = {key: value for key, value in audit.items() if key != "cases"}
    compact_audit["cases"] = {key: {k: v for k, v in value.items() if k != "solution"} for key, value in (audit.get("cases") or {}).items()}
    data = _clean({"schema_version": 1, "cases": rendered, "pairs": pairs, "audit": compact_audit,
        "manifest": manifest, "sfm_summary": sfm_summary, "selection": {
            "maximum_pairs": PAIR_LIMIT, "selected_edge_ids": [row["edge_id"] for row in pairs],
            "rule": "Up to six chronological quantiles of loop-family representatives, each the shortest-time-span measured edge in its family with edge-ID ties, plus six chronological temporal-edge quantiles (all original edges if no temporal edges). Duplicate pairs retained once; no residual- or image-based selection.",
            "map_max_frames": PREVIEW_FRAMES, "map_max_side": DISPLAY_SIDE}})
    panels = ''.join(f'<div><h3>{_h(row["label"])}</h3><p id="case-label-{index}"></p><div class="pair-image" id="case-image-{index}"></div><p id="case-note-{index}"></p></div>' for index, row in enumerate(rendered.values()))
    body = f'''<style>section{{border-top:1px solid #34465b;margin-top:28px;padding-top:18px}}.three,.component-grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:20px}}.component-grid{{grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}}article{{padding:15px;background:#142131;border-radius:7px}}.overview{{width:100%;height:290px;object-fit:contain;background:#080e16}}.timeline{{display:block;width:100%;min-height:130px}}.controls{{display:flex;gap:18px;flex-wrap:wrap;margin:18px 0}}.controls label{{display:flex;flex-direction:column;gap:5px}}select{{max-width:100%}}.pair-image{{background:#080e16;min-height:90px}}.pair-image img{{display:block;width:100%;height:auto}}.pair-image p{{padding:18px}}.table-scroll{{overflow:auto}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;max-height:500px;overflow:auto}}.small{{font-size:13px;color:#a5b8ca}}@media(max-width:850px){{.three,.component-grid{{grid-template-columns:1fr}}}}</style>
<div class="muted">LOOP EVIDENCE AUDIT · REVIEW CHECKPOINT</div><h1>Do loop links support a more consistent connected layout?</h1><div class="notice"><b>{_h(_conclusion(audit))}</b><p>This report does not approve a map or advance the workflow. It compares retained solutions from the same similarity model and numerical settings. Solver candidates remain explicitly separate.</p></div>
<h2>Connectivity and numerical outcome</h2><div class="table-scroll"><table><thead><tr><th>Case</th><th>Keyframes assigned / input</th><th>Valid frame transforms</th><th>Separate components</th><th>Largest component</th><th>Numerically accepted components</th></tr></thead><tbody>{''.join(counts)}</tbody></table></div><p>Assigned keyframes can belong to isolated or mutually disconnected components. Their presence does not mean the entire video has one map. A component's own residual average is not directly comparable with an average over a different set of observations.</p>
<section><h2>Same-observation temporal test</h2>{_comparison_table(temporal, 'temporal_only', 'full_graph')}<p>This test uses only the supplied common withheld temporal observations. It separates residual change from additional coverage enabled by loops.</p></section>
<section><h2>Withheld loop-family test</h2>{''.join(family_html) if family_html else '<p>No withheld family test was supplied. A result is unavailable, not a passing score.</p>'}<p>Family withholding removes that group's training links. A disconnected pair cannot be compared through arbitrary component anchors. These saved matches were selected upstream and may share physical features; they are not independent map ground truth.</p></section>
<section><h2>Unblended pair inspector</h2><p>All cases use the exact same selected A/B pair and the same frame-B thumbnail bounds and scale. Empty or disconnected cases stay unavailable; they are never shifted into artificial agreement.</p><div class="controls"><label>Pair<select id="pair"></select></label><label>Geometry<select id="variant"><option value="retained">Actually retained layout</option><option value="candidate">Solver candidate — acceptance labelled</option></select></label><label>View<select id="mode"><option value="checker">Unblended checkerboard</option><option value="a">Warped frame A</option><option value="b">Reference frame B</option><option value="edges">Colored edges</option></select></label></div><p id="pair-description"></p><div class="three">{panels}</div><p id="thumbnail-note"></p><p class="small">Checkerboard squares show A or B without averaging. Dark A squares indicate absent geometric raster support. Colored edges: A cyan, B orange, coincident pixels white; fixed display-only edge extraction changes no matching or masks. Raster coverage is not the feature exclusion mask.</p><details><summary>Selected pair evidence and exact transforms</summary><pre id="pair-data"></pre></details></section>
{''.join(sections)}
<p>Component overviews use diagnostic mean blends of at most {PREVIEW_FRAMES} evenly spaced chronological thumbnails per component and an {DISPLAY_SIDE}-pixel maximum canvas side. Each panel fits independently; zoom and component membership can differ across cases. These blends may hide local disagreement and do not change the compositor. Inspect the unblended pair views above. Native frame footprints describe only keyframes; physical scale, geography, full native detail and every-frame registration are not established.</p>
{_sfm_section(sfm_summary)}
<section><h2>Rules, unassessable observations and provenance</h2><p>No source measurements, masks, solver settings or acceptance thresholds are changed by this renderer. Pair choice is deterministic and recorded below. The audit concerns the supplied saved evidence, not an independent survey.</p><details><summary>Selection, graph audit, exact comparison populations, settings and optional SfM evidence</summary><pre id="evidence"></pre></details></section>'''
    path = output/"review.html"
    path.write_text(_page("Loop evidence audit", body, '<script>const DATA='+_json(data)+';'+SCRIPT+'</script>'), encoding="utf-8")
    (output/"loop_audit_preview_metadata.json").write_text(_json(data)+"\n", encoding="utf-8")
    return path


SCRIPT = r'''
const pc=document.getElementById('pair'),vc=document.getElementById('variant'),mc=document.getElementById('mode');DATA.pairs.forEach((p,i)=>{const o=document.createElement('option');o.value=i;o.textContent=p.edge_id+' · '+p.a+' → '+p.b+' · '+p.selection_reasons.join('; ');pc.append(o);});
function display(){const p=DATA.pairs[Number(pc.value)];if(!p){document.getElementById('pair-description').textContent='No original pairs are available for the inspector.';return;}const variant=vc.value,mode=mc.value;document.getElementById('pair-description').textContent='Frame '+p.a+' ('+(p.a_seconds??'unknown')+' s) → '+p.b+' ('+(p.b_seconds??'unknown')+' s); families '+p.family_ids.join(', ')+'. '+p.selection_reasons.join('; ')+'. '+p.warnings.join(' ');Object.keys(DATA.cases).forEach((key,i)=>{const row=p.cases[key],v=row?.variants?.[variant],target=document.getElementById('case-image-'+i);target.replaceChildren();document.getElementById('case-label-'+i).textContent=variant==='retained'?'Actually retained layout':row?.numerically_accepted?'Accepted solver candidate':'UNACCEPTED solver candidate — inspection only';const path=mode==='b'?p.b_path:v?.available?v[mode]:null;if(path){const img=document.createElement('img');img.src=path;img.alt=DATA.cases[key].label+'; '+mode+' in fixed B thumbnail coordinates';img.onerror=()=>{if(target.contains(img))target.textContent='Rendered image file unavailable.';};target.append(img);}else{const text=document.createElement('p');text.textContent=v?.reason??'No safe relative mapping is available.';target.append(text);}document.getElementById('case-note-'+i).textContent=(v?.available?'Relative transform available; A raster covers '+(100*v.raster_overlap_fraction).toFixed(1)+'% of B. ':'Relative transform unavailable: '+(v?.reason??'not recorded')+'. ')+'Endpoint components: '+(row?.component_a??'unknown')+' / '+(row?.component_b??'unknown')+'. Training edge: '+(row?.in_training_graph??'unknown')+'; accepted solver edge: '+(row?.solver_edge_accepted??'unknown')+'. A displayable relative transform can be supported by other graph paths; it does not validate this pair.';});const a=p.source_a,b=p.source_b;document.getElementById('thumbnail-note').textContent=a&&b?'A: decoded '+a.decoded_dimensions.join(' × ')+', displayed '+a.display_dimensions.join(' × ')+', native '+a.native_dimensions.join(' × ')+'. B: decoded '+b.decoded_dimensions.join(' × ')+', displayed '+b.display_dimensions.join(' × ')+', native '+b.native_dimensions.join(' × ')+'. Every panel has identical B bounds and display scale.':'No copied-thumbnail comparison is available.';document.getElementById('pair-data').textContent=JSON.stringify(p,null,2);}
pc.onchange=display;vc.onchange=display;mc.onchange=display;display();document.getElementById('evidence').textContent=JSON.stringify({selection:DATA.selection,audit:DATA.audit,manifest:DATA.manifest,cases:DATA.cases},null,2);const sfm=document.getElementById('sfm-data');if(sfm)sfm.textContent=JSON.stringify(DATA.sfm_summary,null,2);
'''
