from pathlib import Path
import json
from urllib.parse import quote, unquote, urlsplit


PAGE = '''<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tracklet groups</title>
<style>
:root{color-scheme:dark;font:15px/1.45 system-ui,sans-serif;background:#101316;color:#edf0f3}
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0}h1,h2,p{margin:0}h1{font-size:1.55rem;letter-spacing:-.035em}h2{font-size:1rem}
header{padding:17px 22px 13px;display:flex;align-items:baseline;gap:15px;flex-wrap:wrap;background:#161b20}
.summary,.muted,small{color:#a9b4c0}.summary{font-size:.87rem;font-variant-numeric:tabular-nums}
main{display:grid;grid-template-columns:minmax(0,2.45fr) minmax(300px,1fr);height:calc(100dvh - 65px);min-height:530px;border-top:1px solid #343d47}
.viewer{min-width:0;min-height:0;display:grid;grid-template-rows:auto minmax(0,1fr);background:#090b0d;border-right:1px solid #343d47}
.toolbar{display:flex;align-items:center;gap:7px;padding:8px 12px;background:#1b2229;border-bottom:1px solid #343d47;flex-wrap:wrap;color:#dce5ee}
.toolbar label{display:inline-flex;align-items:center;gap:5px;font-size:.84rem;cursor:pointer}.toolbar input{margin:0}
.toolbar label+label{margin-left:7px}.toolbar .spacer{flex:1;min-width:6px}button,input[type=search],select{font:inherit;color:inherit;border:1px solid #414d58;background:#222b34;border-radius:6px}
button{padding:4px 9px;cursor:pointer}button:hover{background:#2e3c48}button:focus-visible,input:focus-visible,select:focus-visible,canvas:focus-visible{outline:2px solid #83d5ef;outline-offset:-2px}
button:disabled{opacity:.45;cursor:default}.zoom{min-width:32px;font-size:1rem;line-height:1.35}#zoom-label{min-width:42px;color:#afbbc8;text-align:center;font-variant-numeric:tabular-nums;font-size:.8rem}
.map-region{position:relative;min-height:0;overflow:hidden}canvas{display:block;width:100%;height:100%;touch-action:none;cursor:grab}canvas.dragging{cursor:grabbing}
#map-message{position:absolute;left:12px;bottom:12px;background:#111923e8;color:#ccd9e5;border:1px solid #384757;border-radius:6px;padding:4px 8px;font-size:.81rem;pointer-events:none}
aside{min-width:0;min-height:0;background:#161b20;display:flex;flex-direction:column}.group-section{min-height:118px;display:flex;flex-direction:column;flex:1;overflow:hidden}
.group-header{padding:12px 14px 10px;display:flex;align-items:center;gap:10px;flex-wrap:wrap;border-bottom:1px solid #343d47}.group-header h2{flex:1}
input[type=search]{padding:6px 9px;min-width:120px;flex:1.6;font-size:.83rem}input[type=search]::placeholder{color:#aab6c1}
#groups{position:relative;padding:5px 8px 8px;overflow:auto;min-height:0;scrollbar-gutter:stable}.group{width:100%;display:flex;align-items:center;text-align:left;gap:8px;margin:2px 0;padding:6px 9px;background:transparent;border-color:transparent}
.group[aria-selected=true]{background:#273944;border-color:#527381}.dot{flex:none;width:9px;height:9px;border-radius:50%;background:var(--dot)}.group strong{flex:1;min-width:0;overflow-wrap:anywhere;font-size:.85rem}.group small{font-size:.78rem;white-space:nowrap}
.details{min-height:150px;max-height:60%;overflow:auto;border-top:1px solid #343d47;padding:12px 14px;display:grid;gap:10px;align-content:start;font-size:.87rem}
.detail-head,.source-controls{display:flex;align-items:center;justify-content:space-between;gap:8px}.detail-head button{font-size:.78rem}.details .muted,.help{font-size:.81rem}.help{padding:8px}
.member-label{display:grid;grid-template-columns:auto minmax(0,1fr);align-items:center;gap:8px}.member-label select{padding:4px 6px;min-width:0}
.source-controls input{flex:1;min-width:0;margin:0;accent-color:#85cadf}.source-controls button{font-size:.85rem}
#frame-info{font-size:.85rem;font-variant-numeric:tabular-nums}#video{display:block;width:100%;max-height:220px;background:#080a0c}#video[hidden]{display:none}details summary{color:#b9c9d6;cursor:pointer;font-size:.83rem}#pair-list{margin:6px 0 0;padding-left:16px;font-variant-numeric:tabular-nums}#pair-list li{overflow-wrap:anywhere;padding:2px 0}
#evidence-brief{display:grid;gap:8px}#evidence-brief button{justify-self:start}#evidence-strip{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:5px}#evidence-strip button{min-width:0;padding:0;overflow:hidden;background:#080b0e}#evidence-strip img{display:block;width:100%;height:48px;object-fit:contain}
dialog{width:min(1140px,calc(100% - 28px));max-height:calc(100dvh - 28px);padding:0;border:1px solid #435564;border-radius:12px;color:#edf0f3;background:#161b20;overflow:auto}dialog::backdrop{background:#06090cd1}
.evidence-header{position:sticky;top:0;z-index:1;display:flex;justify-content:space-between;align-items:center;gap:14px;padding:13px 20px;background:#1d2730;border-bottom:1px solid #3a4752}.evidence-header h2{font-size:1.24rem}.evidence-header button{flex:none}
.evidence-body{display:grid;gap:24px;padding:18px 20px 24px}.evidence-body section{display:grid;gap:9px;min-width:0}.evidence-body h3{margin:0;font-size:1rem}.evidence-body a{color:#9bdcdc}.evidence-body a:focus-visible{outline:2px solid #83d5ef;outline-offset:2px}.evidence-pick{display:flex;align-items:center;gap:10px}.evidence-pick select{width:min(390px,100%);min-width:0;padding:6px 8px}.evidence-media{display:grid;grid-template-columns:minmax(220px,1.08fr) minmax(0,1fr);gap:20px}.evidence-body video{width:100%;max-height:320px;background:#080b0e;border-radius:7px}
.evidence-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(142px,100%),1fr));gap:10px}.evidence-card{overflow:hidden;min-width:0;border:1px solid #3a4752;border-radius:7px;background:#1d2630}.evidence-card img{display:block;width:100%;height:108px;object-fit:contain;background:#080b0e}.evidence-card p{padding:6px 8px;font-size:.77rem;line-height:1.4;overflow-wrap:anywhere}.evidence-card button{margin:0 8px 8px;font-size:.77rem}
@media(max-width:780px){header{padding:12px}main{grid-template-columns:1fr;height:auto;min-height:0}.viewer{height:57dvh;min-height:360px;border-right:0;border-bottom:1px solid #343d47}aside{max-height:none}.group-section{height:215px;flex:auto}.details{max-height:none}}
@media(max-width:680px){.evidence-media{grid-template-columns:1fr}.evidence-header,.evidence-body{padding-left:11px;padding-right:11px}}
</style>
<header><h1 id="review-title">Tracklet groups</h1><p id="summary" class="summary"></p></header>
<main>
<section class="viewer" aria-label="Thermal mosaic">
<div class="toolbar" aria-label="Map controls">
<label><input id="only-selected" type="checkbox">Selected group only</label>
<label id="singleton-control"><input id="show-singletons" type="checkbox" checked>Include singletons</label>
<span class="spacer"></span>
<button id="zoom-out" type="button" class="zoom" aria-label="Zoom out">−</button>
<span id="zoom-label"></span>
<button id="zoom-in" type="button" class="zoom" aria-label="Zoom in">+</button>
<button id="fit" type="button">Fit map</button>
</div>
<div class="map-region">
<canvas id="map" tabindex="0" aria-label="Projected paths on the thermal mosaic. Drag or use arrow keys to pan. Scroll or use the zoom controls to zoom."></canvas>
<p id="map-message" role="status">Loading mosaic…</p>
</div>
</section>
<aside aria-label="Tracklet group inspector">
<section class="group-section">
<div class="group-header"><h2>Groups</h2><input id="search" type="search" placeholder="Group or tracklet ID" aria-label="Filter groups by group or tracklet ID"></div>
<div id="groups" aria-label="Groups" role="listbox" tabindex="0"></div>
</section>
<section class="details" id="details" aria-label="Selected group details">
<p id="empty" class="muted">Select a group or click a path to inspect the tracklets.</p>
<div class="detail-head" id="detail-head" hidden><h2 id="group-title"></h2><button id="focus-group" type="button">Zoom to group</button></div>
<p id="group-stats" class="muted" hidden></p>
<section id="evidence-brief" aria-label="Group casualty images" hidden>
<div id="evidence-strip"></div>
<button id="open-evidence" type="button">View group evidence</button>
</section>
<label id="member-field" class="member-label" hidden>Tracklet<select id="member"></select></label>
<p id="member-stats" class="muted" hidden></p>
<div class="source-controls" id="source-controls" hidden>
<button id="prev" type="button" aria-label="Previous observation">‹</button>
<input id="observation" type="range" min="0" max="0" value="0" aria-label="Source observation">
<button id="next" type="button" aria-label="Next observation">›</button>
</div>
<p id="frame-info" aria-live="polite" hidden></p>
<button id="seek" type="button" hidden>Open frame in video</button>
<video id="video" controls playsinline preload="metadata" hidden></video>
<p id="video-error" class="muted" hidden></p>
<details id="pairs" hidden><summary id="pair-heading">Pairwise distances</summary><ul id="pair-list"></ul></details>
</section>
</aside>
</main>
<dialog id="group-evidence" aria-labelledby="evidence-title">
<div class="evidence-header"><h2 id="evidence-title">Group evidence</h2><form method="dialog"><button type="submit" autofocus>Close</button></form></div>
<div class="evidence-body">
<label class="evidence-pick">Tracklet <select id="evidence-member"></select></label>
<div class="evidence-media">
<section aria-labelledby="evidence-clip-title">
<h3 id="evidence-clip-title">Tracklet video</h3>
<video id="evidence-video" controls playsinline preload="metadata" aria-label="Selected tracklet clip" hidden></video>
<a id="download-evidence-video" download hidden>Save clip</a>
<p id="evidence-video-message" class="muted" role="status" hidden></p>
</section>
<section aria-labelledby="evidence-crop-title">
<h3 id="evidence-crop-title">Casualty crops</h3>
<div id="evidence-crops" class="evidence-grid"></div>
</section>
</div>
<section aria-labelledby="evidence-frames-title">
<h3 id="evidence-frames-title">Sampled source frames across the group</h3>
<div id="evidence-frames" class="evidence-grid"></div>
</section>
</div>
</dialog>
<noscript><p>Enable JavaScript to view the projected groups.</p></noscript>
<script src="tracklet-map.js" defer></script>
</html>
'''


APP = '''
(() => {
  "use strict";

  const data = DATA;
  const el = id => document.getElementById(id);
  const map = el("map");
  const context = map.getContext("2d");
  const image = new Image();
  const width = data.canvas.width;
  const height = data.canvas.height;
  const groupById = new Map(data.groups.map(group => [group.id, group]));
  const trackById = new Map(data.tracks.map(track => [track.id, track]));
  const medianPositions = new Map(Object.entries(data.dbscan?.centers ?? {}));
  const colors = ["#61dafb", "#ffd166", "#ee87b4", "#72e2a4", "#bfadff", "#ff9d69", "#6ae7db", "#eeed80", "#84abff", "#faa9f3", "#afdf75", "#ff8b91"];
  const membership = new Map();
  const showSingletons = el("show-singletons");
  const onlySelected = el("only-selected");
  const search = el("search");
  const list = el("groups");
  const member = el("member");
  const slider = el("observation");
  const video = el("video");
  const evidenceDialog = el("group-evidence");
  const evidenceMember = el("evidence-member");
  const evidenceVideo = el("evidence-video");
  const trackEvidence = new Map(Object.entries(data.evidence?.tracks ?? {}));
  const groupEvidence = new Map(Object.entries(data.evidence?.groups ?? {}));
  const view = {x: 0, y: 0, scale: 1, fit: 1, width: 1, height: 1, dpr: 1};
  let selected = null;
  let selectedTrack = null;
  let frameIndex = 0;
  let drag = null;
  let drawing = false;
  let videoTime = null;
  let needsFit = true;
  let evidenceGroup = null;

  function count(value) {
    return value.toLocaleString();
  }

  function countLabel(value, singular) {
    return `${count(value)} ${singular}${value === 1 ? "" : "s"}`;
  }

  data.groups.forEach((group, i) => {
    group.color = colors[i % colors.length];
    group.search = `${group.id} ${group.baseline.join(" ")} ${group.members.join(" ")}`.toLowerCase();
    group.solo = group.members.length === 1;
    group.members.forEach(id => membership.set(id, group));
  });

  data.tracks.forEach(track => {
    const lines = new Path2D();
    const dots = new Path2D();
    track.points.forEach((point, i) => {
      const [x, y, , , start] = point;
      if (start || i === 0) lines.moveTo(x, y);
      else lines.lineTo(x, y);
      if (start || i === 0) {
        dots.moveTo(x, y);
        dots.lineTo(x + 0.01, y);
      }
    });
    track.lines = lines;
    track.dots = dots;
  });

  const grouped = data.groups.filter(group => !group.solo).length;
  const projected = data.tracks.reduce((sum, track) => sum + track.points.length, 0);
  const mapped = data.tracks.filter(track => track.points.length > 0).length;
  const coverage = `${count(mapped)} of ${count(data.tracks.length)} tracklets projected`;
  if (data.dbscan) {
    const clusters = data.groups.filter(group => !group.densityNoise).length;
    const singletons = data.groups.length - clusters;
    const filtered = data.dbscan.discardedSingletons !== undefined;
    const trackletCounts = filtered ? [
      countLabel(mapped, "retained tracklet"),
      countLabel(data.dbscan.discardedSingletons, "discarded singleton"),
      countLabel(data.dbscan.unmapped, "unmapped tracklet")
    ].join(" · ") : `${countLabel(singletons, "singleton")} · ${coverage}`;
    el("singleton-control").hidden = filtered;
    document.title = el("review-title").textContent = "DBSCAN tracklet groups";
    el("summary").textContent = `${countLabel(clusters, "cluster")} · ${trackletCounts} · ${data.threshold} map px radius · ${data.dbscan.min_samples}-tracklet core minimum`;
  } else {
    const rule = data.appearance ? `${data.threshold} px spatial cutoff · SIFT checks farther pairs` : `${data.threshold} px cutoff`;
    el("summary").textContent = `${count(grouped)} multi-track groups · ${count(data.groups.length - grouped)} singletons · ${coverage} · ${rule}`;
  }
  el("map-message").textContent = `${count(projected)} projected detections`;

  function enabled(track) {
    const group = membership.get(track.id);
    return !!group && (showSingletons.checked || !group.solo || group.id === selected)
      && (!onlySelected.checked || group.id === selected);
  }

  function repaint() {
    if (drawing) return;
    drawing = true;
    requestAnimationFrame(() => {
      drawing = false;
      const {x, y, scale, dpr} = view;
      context.setTransform(1, 0, 0, 1, 0, 0);
      context.fillStyle = "#090b0d";
      context.fillRect(0, 0, map.width, map.height);
      context.setTransform(scale * dpr, 0, 0, scale * dpr, x * dpr, y * dpr);
      if (image.complete && image.naturalWidth) context.drawImage(image, 0, 0, width, height);
      context.lineCap = "round";
      context.lineJoin = "round";

      function draw(track) {
        const group = membership.get(track.id);
        const active = group.id === selected;
        context.globalAlpha = active ? 0.97 : selected ? 0.20 : group.solo ? 0.53 : 0.83;
        const thickness = track.id === selectedTrack ? 2.8 : active ? 2.0 : 1.35;
        context.strokeStyle = "#17202a";
        context.lineWidth = (thickness + 1.6) / scale;
        context.stroke(track.lines);
        context.strokeStyle = group.color;
        context.lineWidth = thickness / scale;
        context.stroke(track.lines);
        context.lineWidth = (thickness + 2.7) / scale;
        context.stroke(track.dots);
      }

      data.tracks.filter(track => enabled(track) && membership.get(track.id).id !== selected).forEach(draw);
      const group = groupById.get(selected);
      if (group) group.members.map(id => trackById.get(id)).filter(track => track.id !== selectedTrack && enabled(track)).forEach(draw);
      const current = trackById.get(selectedTrack);
      if (current && enabled(current) && current.points.length) {
        draw(current);
        if (medianPositions.size) {
          context.globalAlpha = 1;
          for (const id of group.members) {
            const center = medianPositions.get(id);
            if (!center) continue;
            const [mx, my] = center;
            const radius = (id === selectedTrack ? 6.5 : 4) / scale;
            context.beginPath();
            context.moveTo(mx, my - radius);
            context.lineTo(mx + radius, my);
            context.lineTo(mx, my + radius);
            context.lineTo(mx - radius, my);
            context.closePath();
            context.strokeStyle = "#101820";
            context.lineWidth = 2 / scale;
            context.stroke();
            context.fillStyle = id === selectedTrack ? "#f9fdff" : group.color;
            context.fill();
          }
        }
        const [px, py] = current.points[frameIndex];
        context.globalAlpha = 1;
        context.beginPath();
        context.arc(px, py, 6 / scale, 0, 2 * Math.PI);
        context.strokeStyle = "#101820";
        context.lineWidth = 4 / scale;
        context.stroke();
        context.strokeStyle = "#f9fdff";
        context.lineWidth = 1.8 / scale;
        context.stroke();
      }
      context.globalAlpha = 1;
      el("zoom-label").textContent = `${Math.round(100 * view.scale / view.fit)}%`;
    });
  }

  function fitMap() {
    view.scale = view.fit;
    view.x = (view.width - width * view.scale) / 2;
    view.y = (view.height - height * view.scale) / 2;
    repaint();
  }

  function resize() {
    const rect = map.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) return;
    const centerX = (view.width / 2 - view.x) / view.scale;
    const centerY = (view.height / 2 - view.y) / view.scale;
    const ratio = view.scale / view.fit;
    view.width = rect.width;
    view.height = rect.height;
    view.dpr = Math.min(window.devicePixelRatio || 1, 2);
    map.width = Math.round(view.width * view.dpr);
    map.height = Math.round(view.height * view.dpr);
    view.fit = Math.min((view.width - 22) / width, (view.height - 22) / height);
    if (needsFit || ratio === 1) {
      needsFit = false;
      fitMap();
    } else {
      view.scale = view.fit * ratio;
      view.x = view.width / 2 - centerX * view.scale;
      view.y = view.height / 2 - centerY * view.scale;
      repaint();
    }
  }

  function zoom(factor, x = view.width / 2, y = view.height / 2) {
    const next = Math.min(view.fit * 60, Math.max(view.fit * 0.2, view.scale * factor));
    view.x = x - (x - view.x) * next / view.scale;
    view.y = y - (y - view.y) * next / view.scale;
    view.scale = next;
    repaint();
  }

  function groupBounds(group) {
    const bounds = [Infinity, Infinity, -Infinity, -Infinity];
    group.members.forEach(id => trackById.get(id).points.forEach(([x, y]) => {
      bounds[0] = Math.min(bounds[0], x);
      bounds[1] = Math.min(bounds[1], y);
      bounds[2] = Math.max(bounds[2], x);
      bounds[3] = Math.max(bounds[3], y);
    }));
    return bounds;
  }

  function focusGroup() {
    const group = groupById.get(selected);
    if (!group) return;
    const [left, top, right, bottom] = groupBounds(group);
    const padding = Math.max(12, data.threshold);
    const scale = Math.min(view.width / (right - left + padding * 2), view.height / (bottom - top + padding * 2));
    view.scale = Math.min(view.fit * 60, scale);
    view.x = view.width / 2 - (left + right) * 0.5 * view.scale;
    view.y = view.height / 2 - (top + bottom) * 0.5 * view.scale;
    repaint();
  }

  function renderList() {
    const query = search.value.trim().toLowerCase();
    const fragment = document.createDocumentFragment();
    const choices = data.groups.filter(group => (showSingletons.checked || !group.solo || group.id === selected)
      && group.search.includes(query));
    choices.forEach(group => {
      const row = document.createElement("button");
      row.className = "group";
      row.type = "button";
      row.dataset.group = group.id;
      row.setAttribute("role", "option");
      row.setAttribute("aria-selected", String(selected === group.id));
      const marker = document.createElement("span");
      marker.className = "dot";
      marker.style.setProperty("--dot", group.color);
      const label = document.createElement("strong");
      label.textContent = group.solo ? `${group.id} · ${group.members[0]}` : group.id;
      const metadata = document.createElement("small");
      metadata.textContent = group.solo ? "Singleton" : `${group.members.length} tracklets`;
      row.append(marker, label, metadata);
      fragment.append(row);
    });
    if (!choices.length) {
      const empty = document.createElement("p");
      empty.className = "help muted";
      empty.textContent = "No groups match this filter.";
      fragment.append(empty);
    }
    list.replaceChildren(fragment);
  }

  function chooseGroup(id, trackId = null, observationIndex = 0) {
    const group = groupById.get(id);
    if (!group) return;
    selected = id;
    selectedTrack = group.members.includes(trackId) ? trackId : group.members[0];
    frameIndex = observationIndex;
    renderList();
    const active = [...list.querySelectorAll("button")].find(button => button.dataset.group === id);
    if (active && (active.offsetTop < list.scrollTop || active.offsetTop + active.offsetHeight > list.scrollTop + list.clientHeight)) {
      list.scrollTop = active.offsetTop - 4;
    }
    renderDetails();
    repaint();
  }

  function thumb(url, label, className = "") {
    const image = document.createElement("img");
    image.src = url;
    image.alt = label;
    image.loading = "lazy";
    image.decoding = "async";
    image.className = className;
    return image;
  }

  function sampleLabel(sample) {
    return `Frame ${count(sample.frame_id)} · ${sample.relative_seconds.toFixed(3)} s`;
  }

  function selectMember(id) {
    if (!groupById.get(selected)?.members.includes(id)) return;
    selectedTrack = id;
    frameIndex = 0;
    member.value = id;
    renderFrame();
    if (evidenceDialog.open) renderEvidence();
  }

  function renderEvidenceBrief(group) {
    const samples = groupEvidence.get(group.id) ?? [];
    const brief = el("evidence-brief");
    brief.hidden = !samples.length && !group.members.some(id => trackEvidence.has(id));
    const available = samples.filter(sample => sample.crop);
    const shown = available.length > 3 ? [available[0], available[Math.floor(available.length / 2)], available.at(-1)] : available;
    el("evidence-strip").replaceChildren(...shown.map(sample => {
      const button = document.createElement("button");
      button.type = "button";
      const title = `${sample.tracklet_id} · ${sampleLabel(sample)}`;
      button.title = title;
      button.append(thumb(sample.crop, title));
      button.addEventListener("click", () => {
        selectMember(sample.tracklet_id);
        openEvidence();
      });
      return button;
    }));
  }

  function sampleCards(element, samples, kind, empty, showMember = false) {
    const available = samples.filter(sample => sample[kind]);
    if (available.length === 0) {
      const message = document.createElement("p");
      message.className = "muted";
      message.textContent = empty;
      element.replaceChildren(message);
      return;
    }
    const fragment = document.createDocumentFragment();
    for (const sample of available) {
      const card = document.createElement("article");
      card.className = "evidence-card";
      const link = document.createElement("a");
      const label = `${showMember ? `${sample.tracklet_id} · ` : ""}${sampleLabel(sample)}`;
      link.href = sample[kind];
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.append(thumb(sample[kind], `${kind === "crop" ? "Casualty crop" : "Source image"} · ${label}`, kind));
      const caption = document.createElement("p");
      caption.textContent = label;
      card.append(link, caption);
      if (showMember) {
        const choose = document.createElement("button");
        choose.type = "button";
        choose.textContent = "Show tracklet";
        choose.addEventListener("click", () => selectMember(sample.tracklet_id));
        card.append(choose);
      }
      fragment.append(card);
    }
    element.replaceChildren(fragment);
  }

  function renderEvidence() {
    const group = groupById.get(selected);
    if (!group || !evidenceDialog.open) return;
    if (evidenceGroup !== group.id) {
      evidenceGroup = group.id;
      el("evidence-title").textContent = `${group.id} · Group evidence`;
      evidenceMember.replaceChildren(...group.members.map(id => new Option(id, id)));
      sampleCards(el("evidence-frames"), groupEvidence.get(group.id) ?? [], "context", "No group frames were saved.", true);
    }
    evidenceMember.value = selectedTrack;
    const evidence = trackEvidence.get(selectedTrack);
    sampleCards(el("evidence-crops"), evidence?.samples ?? [], "crop", "No crops were saved for this tracklet.");
    const clip = evidence?.clip;
    const download = el("download-evidence-video");
    const message = el("evidence-video-message");
    evidenceVideo.hidden = !clip;
    download.hidden = !clip;
    message.hidden = !!clip;
    message.textContent = clip ? "" : "No video was saved for this tracklet.";
    if (clip) {
      download.href = clip;
      if (evidenceVideo.getAttribute("src") !== clip) {
        evidenceVideo.pause();
        evidenceVideo.src = clip;
      }
    } else if (evidenceVideo.hasAttribute("src")) {
      evidenceVideo.pause();
      evidenceVideo.removeAttribute("src");
      evidenceVideo.load();
    }
  }

  function openEvidence() {
    video.pause();
    if (!evidenceDialog.open) evidenceDialog.showModal();
    renderEvidence();
    evidenceDialog.scrollTop = 0;
  }

  function renderDetails() {
    const group = groupById.get(selected);
    if (!group) return;
    el("empty").hidden = true;
    ["detail-head", "group-stats", "member-field", "member-stats", "source-controls", "frame-info"].forEach(id => { el(id).hidden = false; });
    el("group-title").textContent = group.id;
    if (data.dbscan) {
      el("group-stats").textContent = group.densityNoise ? "1 tracklet · density outlier" : `${count(group.members.length)} tracklets`;
    } else {
      el("group-stats").textContent = group.solo ? "1 tracklet" : `${group.members.length} tracklets · widest pair ${group.diameter.toFixed(1)} map px`;
    }
    if (group.baseline.length > 1) {
      el("group-stats").textContent += ` · merged ${group.baseline.join(", ")}`;
    }
    renderEvidenceBrief(group);
    const options = group.members.map(id => new Option(id, id));
    member.replaceChildren(...options);
    member.value = selectedTrack;
    el("pairs").hidden = !group.pairs.length;
    const pairs = group.pairs.slice().sort((first, second) => second[2] - first[2]).slice(0, 100);
    el("pair-heading").textContent = group.pairs.length > pairs.length ? `Widest ${pairs.length} of ${count(group.pairs.length)} pairs` : "Pairwise distances";
    el("pair-list").replaceChildren(...pairs.map(([first, second, distance, verification]) => {
      const item = document.createElement("li");
      const evidence = verification === "sift" ? " · SIFT verified" : "";
      item.textContent = `${first} ↔ ${second} · ${distance.toFixed(1)} px${evidence}`;
      return item;
    }));
    renderFrame();
  }

  function renderFrame() {
    const track = trackById.get(selectedTrack);
    const total = track.points.length;
    el("member-stats").textContent = `${count(total)} of ${count(track.total)} observations projected`;
    slider.max = String(Math.max(total - 1, 0));
    frameIndex = Math.min(Math.max(frameIndex, 0), Math.max(total - 1, 0));
    slider.value = String(frameIndex);
    slider.disabled = total < 2;
    el("prev").disabled = frameIndex === 0;
    el("next").disabled = frameIndex + 1 >= total;
    el("seek").hidden = !data.video || !total;
    if (total) {
      const [x, y, frame, relative] = track.points[frameIndex];
      el("frame-info").textContent = `Frame ${count(frame)} · ${relative.toFixed(3)} s · map (${x.toFixed(1)}, ${y.toFixed(1)})`;
      slider.setAttribute("aria-valuetext", `Frame ${frame} at ${relative.toFixed(3)} seconds`);
      const median = medianPositions.get(track.id);
      if (median) el("member-stats").textContent += ` · Median marker at (${median[0].toFixed(1)}, ${median[1].toFixed(1)})`;
    } else {
      el("frame-info").textContent = "No projected observations.";
    }
    repaint();
  }

  function seekVideo() {
    const track = trackById.get(selectedTrack);
    if (!track || !track.points.length || !data.video) return;
    videoTime = track.points[frameIndex][3];
    el("video-error").hidden = true;
    video.hidden = false;
    if (!video.hasAttribute("src")) video.src = data.video;
    if (video.readyState >= 1) applyVideoSeek();
  }

  function applyVideoSeek() {
    if (videoTime === null) return;
    video.pause();
    video.currentTime = Math.min(Math.max(0, videoTime), Number.isFinite(video.duration) ? video.duration : videoTime);
    videoTime = null;
  }

  function clickMap(x, y) {
    const mx = (x - view.x) / view.scale;
    const my = (y - view.y) / view.scale;
    let nearest = null;
    let best = (13 / view.scale) ** 2;
    for (const track of data.tracks) {
      if (!enabled(track)) continue;
      for (let i = 0; i < track.points.length; i += 1) {
        const [px, py] = track.points[i];
        const squared = (px - mx) ** 2 + (py - my) ** 2;
        if (squared < best || (squared === best && track.id === selectedTrack)) {
          nearest = [track, i];
          best = squared;
        }
      }
    }
    if (nearest) chooseGroup(membership.get(nearest[0].id).id, nearest[0].id, nearest[1]);
  }

  map.addEventListener("pointerdown", event => {
    if (event.button !== 0 || drag !== null) return;
    map.setPointerCapture(event.pointerId);
    drag = {id: event.pointerId, x: event.clientX, y: event.clientY, left: view.x, top: view.y, moved: false};
  });
  map.addEventListener("pointermove", event => {
    if (!drag || event.pointerId !== drag.id) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (Math.hypot(dx, dy) > 4) drag.moved = true;
    if (drag.moved) {
      map.classList.add("dragging");
      view.x = drag.left + dx;
      view.y = drag.top + dy;
      repaint();
    }
  });
  function endDrag(event, select) {
    if (!drag || event.pointerId !== drag.id) return;
    if (!drag.moved && select) {
      const rect = map.getBoundingClientRect();
      clickMap(event.clientX - rect.left, event.clientY - rect.top);
    }
    drag = null;
    map.classList.remove("dragging");
  }
  map.addEventListener("pointerup", event => endDrag(event, true));
  map.addEventListener("pointercancel", event => endDrag(event, false));
  map.addEventListener("lostpointercapture", event => endDrag(event, false));
  map.addEventListener("wheel", event => {
    event.preventDefault();
    const rect = map.getBoundingClientRect();
    zoom(Math.exp(-Math.max(-200, Math.min(200, event.deltaY)) * 0.003), event.clientX - rect.left, event.clientY - rect.top);
  }, {passive: false});
  map.addEventListener("keydown", event => {
    const directions = {ArrowUp: [0, 38], ArrowDown: [0, -38], ArrowLeft: [38, 0], ArrowRight: [-38, 0]};
    if (directions[event.key]) {
      const [dx, dy] = directions[event.key];
      view.x += dx;
      view.y += dy;
      repaint();
    } else if (event.key === "+" || event.key === "=") zoom(1.4);
    else if (event.key === "-") zoom(1 / 1.4);
    else if (event.key === "Home") fitMap();
    else return;
    event.preventDefault();
  });

  list.addEventListener("click", event => {
    const row = event.target.closest("button[data-group]");
    if (row) {
      chooseGroup(row.dataset.group);
      const replacement = [...list.querySelectorAll("button")].find(button => button.dataset.group === selected);
      replacement?.focus({preventScroll: true});
    }
  });
  list.addEventListener("keydown", event => {
    const options = [...list.querySelectorAll("button")];
    if (!options.length || !["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) return;
    const current = options.indexOf(document.activeElement);
    let next = event.key === "ArrowDown" ? current + 1 : current - 1;
    if (event.key === "Home") next = 0;
    if (event.key === "End") next = options.length - 1;
    options[Math.max(0, Math.min(options.length - 1, next))].focus();
    event.preventDefault();
  });
  search.addEventListener("input", renderList);
  showSingletons.addEventListener("change", () => { renderList(); repaint(); });
  onlySelected.addEventListener("change", () => {
    if (onlySelected.checked && selected === null) {
      const first = data.groups.find(group => showSingletons.checked || !group.solo);
      if (first) chooseGroup(first.id);
    }
    repaint();
  });
  member.addEventListener("change", () => selectMember(member.value));
  evidenceMember.addEventListener("change", () => selectMember(evidenceMember.value));
  el("open-evidence").addEventListener("click", openEvidence);
  evidenceDialog.addEventListener("close", () => {
    evidenceVideo.pause();
    if (evidenceVideo.hasAttribute("src")) {
      evidenceVideo.removeAttribute("src");
      evidenceVideo.load();
    }
  });
  evidenceVideo.addEventListener("error", () => {
    if (!evidenceVideo.hasAttribute("src")) return;
    const message = el("evidence-video-message");
    message.hidden = false;
    message.textContent = "This browser could not play the clip. Use Save clip to open it in a media player.";
  });
  slider.addEventListener("input", () => { frameIndex = Number(slider.value); renderFrame(); });
  el("prev").addEventListener("click", () => { frameIndex -= 1; renderFrame(); });
  el("next").addEventListener("click", () => { frameIndex += 1; renderFrame(); });
  el("seek").addEventListener("click", seekVideo);
  video.addEventListener("loadedmetadata", applyVideoSeek);
  video.addEventListener("error", () => {
    el("video-error").hidden = false;
    el("video-error").textContent = "This browser could not open the saved video. The source frame number and timestamp are shown above.";
  });
  el("fit").addEventListener("click", fitMap);
  el("focus-group").addEventListener("click", focusGroup);
  el("zoom-in").addEventListener("click", () => zoom(1.4));
  el("zoom-out").addEventListener("click", () => zoom(1 / 1.4));
  image.addEventListener("load", repaint);
  image.addEventListener("error", () => { el("map-message").textContent = "Could not open mosaic.png"; });
  image.src = "mosaic.png";
  new ResizeObserver(resize).observe(map);
  renderList();
  resize();
})();
'''


def _evidence_url(value):
    if value is None:
        return None
    if not isinstance(value, str) or any(ord(character) < 32 for character in value):
        raise ValueError('Evidence media must use relative paths inside the review directory.')
    address = urlsplit(value)
    path = unquote(address.path)
    if (address.scheme or address.netloc or address.query or address.fragment or '\\' in path
            or any(part in ('', '.', '..') for part in path.split('/'))
            or any(ord(character) < 32 for character in path)):
        raise ValueError('Evidence media must use relative paths inside the review directory.')
    return quote(path, safe='/')


def _evidence_sample(sample):
    return {'frame_id': sample['frame_id'], 'relative_seconds': sample['relative_seconds'],
            'crop': _evidence_url(sample.get('crop')), 'context': _evidence_url(sample.get('context'))}


def _evidence_payload(evidence):
    return {
        'tracks': {
            str(track_id): {'clip': _evidence_url(record.get('clip')),
                            'samples': [_evidence_sample(sample) for sample in record.get('samples', ())]}
            for track_id, record in evidence.get('tracks', {}).items()
        },
        'groups': {
            str(group_id): [{**_evidence_sample(sample), 'tracklet_id': str(sample['tracklet_id'])}
                            for sample in samples]
            for group_id, samples in evidence.get('groups', {}).items()
        },
    }


def write_tracklet_group_ui(output: Path, data: dict) -> Path:
    output = Path(output)
    if not (output / 'mosaic.png').is_file():
        raise ValueError('Tracklet map UI needs mosaic.png in its output directory.')
    video = data.get('video_src')
    if video is not None:
        address = urlsplit(video)
        if (not address.path or address.scheme or address.netloc or address.path.startswith('/')
                or '\\' in address.path):
            raise ValueError('The review video must be a relative local URL.')
    policy = data.get('policy', {})
    dbscan = ({'min_samples': policy['min_samples'], 'centers': data['median_map_xy']}
              if policy.get('method') == 'dbscan' else None)
    if dbscan is not None and 'discarded_tracklet_ids' in data:
        dbscan['discardedSingletons'] = len(data['discarded_tracklet_ids'])
        dbscan['unmapped'] = len(data['unmapped_tracklet_ids'])
    payload = {
        'canvas': {key: data['canvas'][key] for key in ('width', 'height')},
        'threshold': data['threshold_px'],
        'video': video,
        'appearance': bool(data.get('appearance')),
        'dbscan': dbscan,
        'evidence': _evidence_payload(data['evidence']) if data.get('evidence') is not None else None,
        'groups': [
            {'id': str(group['group_id']), 'members': [str(value) for value in group['tracklet_ids']],
             'diameter': group['diameter_px'],
             'densityNoise': bool(group.get('density_noise')),
             'baseline': group.get('baseline_group_ids', []),
             'pairs': [[str(pair['tracklet_ids'][0]), str(pair['tracklet_ids'][1]), pair['distance_px'], pair.get('verification')]
                       for pair in group.get('pair_distances', ())]}
            for group in data['groups']
        ],
        'tracks': [
            {'id': str(track['tracklet_id']), 'total': track['total_observations'],
             'points': [[*item['map_xy'], item['frame_id'], item['relative_seconds'], bool(item['starts_segment'])]
                        for item in track['observations']]}
            for track in data['tracks']
        ],
    }
    serialized = json.dumps(payload, separators=(',', ':'), allow_nan=False)
    script = APP.replace('const data = DATA;', 'const data = JSON.parse(' + json.dumps(serialized) + ');', 1)
    assets = ((output / 'tracklet-map.js', script), (output / 'index.html', PAGE))
    if any(path.exists() or path.is_symlink() for path, _ in assets):
        raise FileExistsError('Tracklet map UI artifacts already exist.')
    for path, content in assets:
        with path.open('x', encoding='utf-8') as stream:
            stream.write(content)
    return output / 'index.html'
