from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import html
import json
import math
import os
from pathlib import Path
from urllib.parse import quote


MAX_DISPLAY_POINTS = 10000
MAX_DISPLAY_CAMERAS = 5000
PLOT_SIDE = 300


def _h(value):
    return html.escape(str(value), quote=True)


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _fmt(value):
    value = _number(value)
    return "unavailable" if value is None else f"{value:.6g}"


def _safe_file(root, name, required=False):
    path = root/name
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError(f"Unsafe local report path: {name}")
    if required and not path.is_file():
        raise ValueError(f"Required SfM evidence is missing: {name}")
    return path


def _read(root, name, default, hashes):
    path = _safe_file(root, name)
    if not path.exists():
        return default
    if not path.is_file():
        raise ValueError(f"Expected a regular evidence file: {name}")
    content = path.read_bytes()
    hashes[name] = hashlib.sha256(content).hexdigest()
    return json.loads(content)


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json(value):
    return json.dumps(_clean(value), ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def _unique(rows, key, name):
    if not isinstance(rows, list):
        raise ValueError(f"{name} must be a list.")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get(key), int) or isinstance(row[key], bool) or row[key] in result:
            raise ValueError(f"{name} requires distinct integer {key} values.")
        result[row[key]] = row
    return result


def _sample(rows, key, limit):
    ordered = sorted(rows, key=lambda row: row[key])
    if len(ordered) <= limit:
        return ordered
    return [ordered[round(i*(len(ordered)-1)/(limit-1))] for i in range(limit)]


def _xyz(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    values = [_number(item) for item in value]
    return values if all(item is not None and abs(item) <= 1e100 for item in values) else None


def _coordinate(records):
    if records and all(_number(row.get("relative_seconds")) is not None for row in records):
        return {row["frame_id"]: float(row["relative_seconds"]) for row in records}, "Relative video time (seconds)"
    if records and all(_number(row.get("timestamp_seconds")) is not None for row in records):
        return {row["frame_id"]: float(row["timestamp_seconds"]) for row in records}, "Source timestamp (seconds)"
    return {row["frame_id"]: float(row["frame_id"]) for row in records}, "Frame ID (complete timestamps unavailable)"


def _timeline(records, models, destination, authoritative):
    coordinates, label = _coordinate(records)
    low, high = (min(coordinates.values()), max(coordinates.values())) if coordinates else (0., 1.)
    span = high-low if high > low else 1.
    width, height, left, right = 1200, 85+36*(len(models)+1), 155, 20
    registered = {frame["frame_id"] for model in models for frame in model["frames"]}
    rows = [(f"Model {model['model_id']}", [frame["frame_id"] for frame in model["frames"]], "#68c3f7") for model in models]
    unregistered = sorted(set(coordinates)-registered) if authoritative else []
    rows.append(("Unregistered" if authoritative else "Submission set unknown", unregistered, "#f19684"))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="SfM registration coverage over the submitted frames"><rect width="100%" height="100%" fill="#101b28"/>']
    bins_metadata = []
    for row_index, (name, ids, color) in enumerate(rows):
        yy = 30+36*row_index
        parts.append(f'<text x="8" y="{yy+4}" fill="#d8e8f5" font-size="13">{_h(name)}</text><line x1="{left}" y1="{yy}" x2="{width-right}" y2="{yy}" stroke="#33485b"/>')
        bins = defaultdict(list)
        for fid in ids:
            if fid in coordinates:
                xx = round(left+(coordinates[fid]-low)/span*(width-left-right))
                bins[xx].append(fid)
        for xx, fids in sorted(bins.items()):
            ordered = sorted(fids)
            title = f"{name}: {len(fids)} submitted frame(s); IDs {ordered[0]}–{ordered[-1]}"
            parts.append(f'<line x1="{xx}" y1="{yy-7}" x2="{xx}" y2="{yy+7}" stroke="{color}" stroke-width="2"><title>{_h(title)}</title></line>')
        bins_metadata.append({"label": name, "frame_ids": sorted(ids), "display_bins": len(bins)})
    for tick in range(6):
        value = low+(high-low)*tick/5
        xx = left+(width-left-right)*tick/5
        parts.append(f'<text x="{xx:.3f}" y="{height-27}" text-anchor="middle" fill="#adc4d8" font-size="12">{value:.5g}</text>')
    parts.append(f'<text x="{width/2}" y="{height-7}" text-anchor="middle" fill="#adc4d8" font-size="12">{_h(label)}</text></svg>')
    destination.write_text("".join(parts), encoding="utf-8")
    return {"path": "sfm_review_assets/"+destination.name, "coordinate": label, "bounds": [low, high],
        "authoritative_submission_set": authoritative, "rows": bins_metadata,
        "unregistered_frame_ids": unregistered, "registered_unique_frame_ids": sorted(registered)}


def _projections(model, records, destination):
    points, invalid_points = [], []
    for row in model["display_points"]:
        xyz = _xyz(row.get("xyz"))
        if xyz is None:
            invalid_points.append(row["point3D_id"])
        else:
            points.append(dict(row, xyz=xyz))
    cameras, invalid_cameras = [], []
    for row in model["frames"]:
        xyz = _xyz(row.get("projection_center"))
        if xyz is None or row.get("pose_finite") is False:
            invalid_cameras.append(row["frame_id"])
        else:
            cameras.append(dict(row, xyz=xyz))
    selected_points = _sample(points, "point3D_id", MAX_DISPLAY_POINTS)
    selected_cameras = _sample(cameras, "frame_id", MAX_DISPLAY_CAMERAS)
    all_xyz = [row["xyz"] for row in points+cameras]
    result = {"model_id": model["model_id"], "available": False,
        "displayed_point_ids": [row["point3D_id"] for row in selected_points],
        "displayed_camera_frame_ids": [row["frame_id"] for row in selected_cameras],
        "invalid_point_ids": invalid_points, "invalid_camera_frame_ids": invalid_cameras,
        "provided_display_points": len(model["display_points"]), "registered_frames": len(model["frames"]),
        "selection": "Evenly spaced sorted point IDs / frame IDs only when the fixed display cap is exceeded; bounds use all finite supplied positions."}
    if not all_xyz:
        result["reason"] = "No finite camera centers or supplied 3D display points are available."
        return result
    low = [min(xyz[axis] for xyz in all_xyz) for axis in range(3)]
    high = [max(xyz[axis] for xyz in all_xyz) for axis in range(3)]
    center = [lo/2+hi/2 for lo, hi in zip(low, high)]
    extent = max(hi-lo for lo, hi in zip(low, high))
    span = max(extent*1.1, 1e-150) if extent > 0 else 1.
    scale = PLOT_SIDE/span
    positions, coordinate_label = _coordinate(records)
    time_low, time_high = (min(positions.values()), max(positions.values())) if positions else (0., 1.)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 430" role="img" aria-label="Equal-scale XY XZ and YZ projections of one independent SfM model"><rect width="100%" height="100%" fill="#101b28"/>']
    panels = []
    axes = [(0,1,"XY"),(0,2,"XZ"),(1,2,"YZ")]
    for panel_index, (axis_x, axis_y, title) in enumerate(axes):
        left, top = 65+400*panel_index, 50
        def pixel(xyz):
            return left+PLOT_SIDE/2+(xyz[axis_x]-center[axis_x])*scale, top+PLOT_SIDE/2-(xyz[axis_y]-center[axis_y])*scale
        parts.append(f'<text x="{left+PLOT_SIDE/2}" y="25" text-anchor="middle" fill="#edf6ff" font-size="17">{title}</text><rect x="{left}" y="{top}" width="{PLOT_SIDE}" height="{PLOT_SIDE}" fill="#0a111b" stroke="#546d83"/>')
        for tick in range(5):
            xx, yy = left+PLOT_SIDE*tick/4, top+PLOT_SIDE-PLOT_SIDE*tick/4
            vx, vy = center[axis_x]-span/2+span*tick/4, center[axis_y]-span/2+span*tick/4
            parts.append(f'<line x1="{xx}" y1="{top}" x2="{xx}" y2="{top+PLOT_SIDE}" stroke="#223243"/><line x1="{left}" y1="{yy}" x2="{left+PLOT_SIDE}" y2="{yy}" stroke="#223243"/><text x="{xx}" y="{top+PLOT_SIDE+18}" text-anchor="middle" fill="#a8bfd2" font-size="10">{vx:.3g}</text><text x="{left-5}" y="{yy+3}" text-anchor="end" fill="#a8bfd2" font-size="10">{vy:.3g}</text>')
        for row in selected_points:
            xx, yy = pixel(row["xyz"])
            parts.append(f'<circle cx="{xx:.5f}" cy="{yy:.5f}" r=".8" fill="#91a7b9" opacity=".65"/>')
        for row in selected_cameras:
            xx, yy = pixel(row["xyz"])
            time = positions.get(row["frame_id"])
            hue = 220 if time is None else 240*(1-(time-time_low)/max(time_high-time_low, 1e-12))
            title_text = f"Frame {row['frame_id']}; {coordinate_label} {_fmt(time)}; camera center {row['xyz']} in this model's arbitrary units"
            parts.append(f'<circle cx="{xx:.5f}" cy="{yy:.5f}" r="3" fill="hsl({hue:.3f},85%,65%)" stroke="#e7f4ff" stroke-width=".35"><title>{_h(title_text)}</title></circle>')
        parts.append(f'<text x="{left+PLOT_SIDE/2}" y="395" text-anchor="middle" fill="#c7d8e8" font-size="12">{"XYZ"[axis_x]} / {"XYZ"[axis_y]} · arbitrary model units</text>')
        panels.append({"name": title, "axes": [axis_x, axis_y], "x_scale_px_per_unit": scale,
            "y_scale_px_per_unit": scale, "axis_limits": [[center[axis_x]-span/2,center[axis_x]+span/2],
                                                         [center[axis_y]-span/2,center[axis_y]+span/2]],
            "plot_rect": [left,top,PLOT_SIDE,PLOT_SIDE]})
    parts.append('<text x="600" y="421" text-anchor="middle" fill="#adc4d8" font-size="12">Gray: selected 3D points · colored dots: registered camera centers, blue earlier → red later · no interpolated trajectory</text></svg>')
    destination.write_text("".join(parts), encoding="utf-8")
    result.update(available=True,path="sfm_review_assets/"+destination.name,bounds_3d=[low,high],center=center,
        common_span=span,degenerate_extent=extent==0,panels=panels,coordinate_units="arbitrary model units")
    return result


def _distribution(value, unit=""):
    if not isinstance(value, dict):
        return "unavailable"
    return f"median {_fmt(value.get('median'))}{unit}; p10 {_fmt(value.get('p10'))}{unit}; p90 {_fmt(value.get('p90'))}{unit}; finite {value.get('finite_count', 'unknown')} / {value.get('count', 'unknown')}"


def write_sfm_review(run_dir, loop_audit=None):
    root = Path(run_dir).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("SfM output directory does not exist.")
    hashes = {}
    summary = _read(root, "summary.json", None, hashes)
    if not isinstance(summary, dict):
        raise ValueError("summary.json must contain an object.")
    diagnostics = _read(root, "models.json", {"models": []}, hashes)
    if not isinstance(diagnostics, dict):
        raise ValueError("models.json must contain an object.")
    models = list(_unique(diagnostics.get("models", []), "model_id", "models").values())
    records = _read(root, "images.json", None, hashes)
    authoritative = records is not None
    warnings = []
    for model in models:
        _unique(model.get("frames"), "frame_id", "registered frames")
        _unique(model.get("display_points"), "point3D_id", "3D display points")
    if records is None:
        merged = {row["frame_id"]: row for model in models for row in model.get("frames", [])}
        records = list(merged.values())
        warnings.append("images.json is absent: the submitted frame population and registration gaps cannot be independently reconstructed from this report input.")
    indexed = _unique(records, "frame_id", "submitted images")
    registered = {row["frame_id"] for model in models for row in model["frames"]}
    if authoritative and any(fid not in indexed for fid in registered):
        raise ValueError("A registered frame is outside the recorded submitted image set.")
    if summary.get("registered_unique_image_count") is not None and summary["registered_unique_image_count"] != len(registered):
        warnings.append("The summary's registered-image count differs from models.json; both values are displayed without inventing missing poses.")
    policy = _read(root, "policy.json", {}, hashes)
    database = _read(root, "database_summary.json", summary.get("database", {}), hashes)
    assets = _safe_file(root, "sfm_review_assets")
    assets.mkdir(exist_ok=True)
    timeline = _timeline(records, models, _safe_file(root,"sfm_review_assets/registration_timeline.svg"), authoritative)
    sections, projections = [], []
    for index, model in enumerate(models):
        projection = _projections(model,records,_safe_file(root,f"sfm_review_assets/model_{index:03d}_projections.svg"))
        projections.append(projection)
        image = f'<a href="{_h(projection["path"])}"><img class="wide" src="{_h(projection["path"])}" alt="Model {_h(model["model_id"])} equal-scale XY XZ YZ projections"></a>' if projection["available"] else f'<p class="notice">{_h(projection["reason"])}</p>'
        camera_rows = []
        for camera in model.get("cameras", []):
            camera_rows.append(f'<tr><td>{_h(camera.get("camera_id"))}</td><td>{_h(camera.get("model"))}<br>{_h(camera.get("width"))} × {_h(camera.get("height"))}</td><td>{_h(camera.get("numerically_valid"))}</td><td>{_fmt(camera.get("focal_length_ratio"))}</td><td>{_fmt(camera.get("focal_change_from_heuristic_ratio"))}</td><td>{_h(camera.get("params_info"))}<br>{_h(camera.get("params"))}</td></tr>')
        frame_rows = []
        for frame in model["frames"]:
            frame_rows.append(f'<tr><td>{_h(frame["frame_id"])}</td><td>{_fmt(frame.get("relative_seconds"))}</td><td>{_h(frame.get("pose_finite"))}</td><td>{_h(frame.get("tracked_points"))}</td><td>{_fmt((frame.get("observation_coverage") or {}).get("fraction"))}</td><td>{_h(_distribution(frame.get("fitted_reprojection_error_px")," px"))}</td></tr>')
        sections.append(f'''<section><h2>Independent model {_h(model['model_id'])}</h2><p><b>{len(model['frames'])} registered images</b>; {_h(model.get('point3D_count', 'unknown'))} triangulated points. Internal reconstruction consistency: {_h(model.get('internally_consistent', 'not recorded'))}. This numerical flag is not an accuracy certificate.</p>{image}
<p>Each model has its own arbitrary origin, orientation and scale. XY, XZ and YZ share a cubic display bound and equal axis scales within this model. Different models are fitted independently and cannot be spatially compared or merged from these panels. No axis is identified as geographic north, height above ground or meters.</p>
<p>{len(projection['displayed_point_ids'])} / {projection['provided_display_points']} supplied display points and {len(projection['displayed_camera_frame_ids'])} / {projection['registered_frames']} camera centers shown. Invalid or extreme coordinates omitted: {len(projection['invalid_point_ids'])} points, {len(projection['invalid_camera_frame_ids'])} cameras. The full 3D point count can exceed the upstream display subset.</p>
<div class="cards"><div><h3>Fitted reprojection residuals</h3><p>{_h(_distribution(model.get('fitted_reprojection_error_px'), ' px'))}</p><p>Measured on fitted observations; no held-out or independent accuracy claim.</p></div><div><h3>Track length</h3><p>{_h(_distribution(model.get('track_length'), ' views'))}</p><p>Track length measures observing images, not independent physical points or spatial coverage.</p></div><div><h3>Sampled triangulation angle</h3><p>{_h(_distribution(model.get('sampled_max_triangulation_angle_degrees'), '°'))}</p><p>{_h(model.get('triangulation_sampling', 'Sampling rule not recorded.'))}</p></div></div>
<p>Invalid or nonpositive-depth observations: {_h(model.get('invalid_or_nonpositive_depth_observations', 'unknown'))}. Observation coverage uses the recorded image-grid occupancy; it does not measure mapped ground area.</p>
<h3>Self-estimated cameras</h3><div class="scroll"><table><thead><tr><th>Camera</th><th>Model / native raster</th><th>Numerically valid</th><th>Focal / max raster side</th><th>Focal / heuristic start</th><th>Parameters</th></tr></thead><tbody>{''.join(camera_rows)}</tbody></table></div><p>The focal and distortion estimates are inferred from these images. Numerical bounds do not remove planar or weak-parallax calibration ambiguity.</p>
<details><summary>Registered frame diagnostics</summary><div class="scroll frame-table"><table><thead><tr><th>Frame ID</th><th>Relative seconds</th><th>Finite pose</th><th>Tracked observations</th><th>Grid coverage fraction</th><th>Fitted residuals</th></tr></thead><tbody>{''.join(frame_rows)}</tbody></table></div></details></section>''')
    link = ''
    if loop_audit is not None:
        target = Path(loop_audit).expanduser().resolve()
        if not target.is_file() or target.suffix.lower() not in (".html", ".htm"):
            raise ValueError("The optional loop-audit link must name an existing local HTML report.")
        relative = Path(os.path.relpath(target, root)).as_posix()
        link = f'<p><a href="{_h(quote(relative, safe="/.-_"))}">Open the separate loop audit</a></p>'
    status = summary.get("status", "unknown")
    denominator = len(records) if authoritative else summary.get("submitted_image_count")
    fraction = len(registered)/denominator if isinstance(denominator, int) and denominator > 0 else None
    lead = (f"{len(registered)} / {denominator if denominator is not None else 'unknown'} submitted images are registered in the supplied records across {len(models)} independent models."
            if models else "No reconstructed camera poses are present in the supplied model diagnostics.")
    failed = f'<p>Failure phase: {_h(summary.get("failed_phase"))}; {_h(summary.get("error_type"))}: {_h(summary.get("error"))}</p>' if status == "failed" else ''
    limitations = summary.get("limitations") or []
    data = {"renderer": "thermal_mosaic/sfm_review.py", "source_sha256": hashes,
        "summary": summary, "policy": policy, "database": database, "warnings": warnings,
        "registration": timeline, "projections": projections,
        "display_policy": {"maximum_points_per_model": MAX_DISPLAY_POINTS,
            "maximum_cameras_per_model": MAX_DISPLAY_CAMERAS,"equal_axis_scale": True,
            "projection_bounds": "one cubic bound per model over all finite supplied points and camera centers",
            "timeline": "all submitted frames included, aggregated into display pixel bins; no interpolation"}}
    body = f'''<div class="muted">THERMAL STRUCTURE-FROM-MOTION BASELINE · REVIEW ONLY</div><h1>Sparse 3D reconstruction review</h1><div class="notice"><b>Status: {_h(status)}. {_h(lead)}</b><p>This is a diagnostic benchmark, not an approved map. A registered camera belongs only to its model's relative coordinate system. Missing registrations have no inferred pose.</p>{failed}</div>{link}
<div class="cards"><div><h3>Recorded unique coverage</h3><p>{_fmt(fraction*100 if fraction is not None else None)}% of submitted images</p></div><div><h3>Independent models</h3><p>{len(models)}</p></div><div><h3>Unregistered submitted frames</h3><p>{len(timeline['unregistered_frame_ids']) if authoritative else 'unavailable'}</p></div></div>
<section><h2>Registration over the submitted video samples</h2><img class="wide" src="{_h(timeline['path'])}" alt="Registration timeline by independent reconstruction model"><p>Each tick represents one or more submitted keyframes in the same display pixel bin. The lower row shows frames absent from every model when the submission list is available. A frame can occur in more than one model; unique coverage uses the union. Rows are separate reconstructions, not a shared trajectory. No unregistered interval is interpolated.</p><p>{_h(' '.join(warnings))}</p></section>
{''.join(sections) if sections else '<section><h2>No 3D layout to display</h2><p>No camera path or 3D point cloud is invented for an absent or failed reconstruction. Consult the recorded status and evidence below.</p></section>'}
<section><h2>Interpretation and evidence</h2><p>Thermal imagery alone provides no GPS, IMU, calibrated camera or physical scale here. Weak parallax and planar structure may permit ambiguous camera and depth estimates even when fitted pixel errors are small. This sparse reconstruction is not a terrain model, orthomosaic or registration of every video frame.</p><ul>{''.join('<li>'+_h(item)+'</li>' for item in limitations)}</ul><details><summary>Source hashes, numerical diagnostics, policy and exact plotted sample IDs</summary><pre>{_h(json.dumps(_clean(data),indent=2,allow_nan=False))}</pre></details></section>'''
    css = 'body{margin:0;background:#101923;color:#e6f1fa;font:16px/1.55 system-ui,sans-serif}main{max-width:1450px;margin:auto;padding:28px}h1{font-size:31px;line-height:1.2}h2{font-size:23px}h3{font-size:17px}p,.muted{color:#b2c6d8}a{color:#8dcbff}.notice{border-left:4px solid #efbc70;background:#1b2a3b;padding:16px}.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px;margin:20px 0}.cards>div{background:#172637;padding:16px;border-radius:8px}.wide{display:block;width:100%;height:auto}section{border-top:1px solid #344a5f;margin-top:30px;padding-top:18px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse}td,th{text-align:left;vertical-align:top;padding:10px;border-bottom:1px solid #344a5f}th{color:#adc4d8}.frame-table{max-height:450px}details{margin:18px 0}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:600px;overflow:auto;font-size:12px}@media(max-width:800px){main{padding:16px}.cards{grid-template-columns:1fr}}'
    page = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SfM baseline review</title><style>'+css+'</style></head><body><main>'+body+'</main></body></html>'
    for name, digest in hashes.items():
        if hashlib.sha256(_safe_file(root,name,True).read_bytes()).hexdigest() != digest:
            raise ValueError("SfM evidence changed while the display report was rendering.")
    metadata = _safe_file(root,"sfm_review_metadata.json")
    metadata.write_text(_json(data)+"\n",encoding="utf-8")
    destination = _safe_file(root,"review.html")
    destination.write_text(page,encoding="utf-8")
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--loop-audit", type=Path)
    args = parser.parse_args()
    print(write_sfm_review(args.run, args.loop_audit))


if __name__ == "__main__":
    main()
