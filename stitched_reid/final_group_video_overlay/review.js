const $ = (id) => document.getElementById(id);
const video = $("video");
const overlay = $("overlay");
const svgNS = "http://www.w3.org/2000/svg";
const indexURL = new URL("data/index.json", document.baseURI);
const number = new Intl.NumberFormat();
const ids = new Intl.Collator(undefined, { numeric: true });
const pendingJSON = new Map();
const transport = ["play", "timeline", "previous", "next", "frame-input", "speed"];
const toggles = ["show-gt", "show-grouped", "show-ungrouped", "show-geometry"];
const query = new URL(location.href).searchParams;
const state = {
  view: query.get("view") ?? "A",
  desiredFrame: Number(query.get("frame")) || 1,
  frame: 0,
  version: 0,
};

function node(tag, value, className) {
  const element = document.createElement(tag);
  if (value != null) element.textContent = value;
  if (className) element.className = className;
  return element;
}

function svg(tag, attributes) {
  const item = document.createElementNS(svgNS, tag);
  for (const [name, value] of Object.entries(attributes)) item.setAttribute(name, value);
  return item;
}

function localURL(value) {
  const url = new URL(value, indexURL);
  if (url.origin !== location.origin || !["http:", "https:"].includes(url.protocol)) {
    throw new Error("Video and annotation files must use the local review server.");
  }
  return url;
}

function json(value) {
  const url = localURL(value).href;
  if (!pendingJSON.has(url)) {
    const pending = fetch(url).then((response) => {
      if (!response.ok) throw new Error(`Could not load ${new URL(url).pathname.split("/").at(-1)}.`);
      return response.json();
    }).catch((error) => {
      pendingJSON.delete(url);
      throw error;
    });
    pendingJSON.set(url, pending);
  }
  return pendingJSON.get(url);
}

function formatTime(time) {
  const milliseconds = Math.max(0, Math.round(time * 1000));
  const minutes = Math.floor(milliseconds / 60000);
  const seconds = Math.floor(milliseconds / 1000) % 60;
  return `${minutes}:${String(seconds).padStart(2, "0")}.${String(milliseconds % 1000).padStart(3, "0")}`;
}

function writeAddress() {
  const url = new URL(location.href);
  url.searchParams.set("view", state.view);
  url.searchParams.set("frame", String(state.desiredFrame));
  if (url.href !== location.href) history.replaceState(null, "", url);
}

function renderSwitches() {
  $("views").replaceChildren(...Object.keys(state.index.views).map((key) => {
    const button = node("button", `View ${key}`);
    button.type = "button";
    button.setAttribute("aria-pressed", state.view === key);
    button.addEventListener("click", () => {
      if (state.view === key) return;
      state.desiredFrame = 1;
      state.view = key;
      loadConfiguration();
    });
    return button;
  }));
}

function keyRow(color, title, groups = []) {
  const row = node("li");
  const swatch = node("span", null, "swatch");
  swatch.style.setProperty("--swatch-color", color);
  swatch.setAttribute("aria-hidden", "true");
  const detail = node("div");
  detail.append(node("strong", title));
  if (groups.length) detail.append(node("p", groups.join(" · "), "predicted-key"));
  row.append(swatch, detail);
  return row;
}

function renderLegend() {
  const byIdentity = new Map();
  const unpaired = [];
  for (const [group, entry] of Object.entries(state.groups).sort(([a], [b]) => ids.compare(a, b))) {
    if (entry.gt_identity == null) {
      unpaired.push(keyRow(predictionColor(entry), group));
    } else {
      const identity = String(entry.gt_identity);
      if (!byIdentity.has(identity)) byIdentity.set(identity, []);
      byIdentity.get(identity).push(group);
    }
  }
  const key = node("ul", null, "key-list");
  key.append(keyRow(state.index.ungrouped_color, "Ungrouped or unmatched prediction"));
  for (const [identity, color] of Object.entries(state.index.gt_colors).sort(([a], [b]) => ids.compare(a, b))) {
    key.append(keyRow(color, `GT ${identity}`, byIdentity.get(identity)));
  }
  $("legend").replaceChildren(key);
  if (unpaired.length) {
    const other = node("details");
    const list = node("ul", null, "key-list");
    list.append(...unpaired);
    other.append(node("summary", `Unmatched predicted groups (${unpaired.length})`), list);
    $("legend").append(other);
  }
}

function setVideoStatus(message) {
  $("video-status").textContent = message;
  $("video-status").hidden = !message;
}

function setTransport(enabled) {
  for (const id of transport) $(id).disabled = !enabled;
  if (enabled) {
    $("previous").disabled = state.desiredFrame <= 1;
    $("next").disabled = state.desiredFrame >= state.times.length;
  }
}

function clampFrame(frame) {
  const requested = Math.round(Number(frame));
  return Math.min(state.times.length, Math.max(1, Number.isFinite(requested) ? requested : 1));
}

function frameAtTime(timestamp, presented) {
  const times = state.times;
  const time = timestamp + (state.source.video_time_offset_seconds ?? 0);
  let first = 0;
  let last = times.length;
  while (first < last) {
    const middle = (first + last) >>> 1;
    if (times[middle] <= time) first = middle + 1;
    else last = middle;
  }
  const preceding = Math.max(0, first - 1);
  if (presented && first < times.length && Math.abs(times[first] - time) < Math.abs(times[preceding] - time)) {
    return first + 1;
  }
  return preceding + 1;
}

function updateReadout(frame) {
  $("frame-readout").textContent = `Frame ${number.format(frame)} of ${number.format(state.times.length)}`;
  $("time-readout").textContent = formatTime(state.times[frame - 1]);
  $("timeline").value = frame;
  if (document.activeElement !== $("frame-input")) $("frame-input").value = frame;
  setTransport(true);
}

function outline(box, kind, color, label, labels) {
  const [x, y, width, height] = box;
  const frameWidth = state.source.width;
  const frameHeight = state.source.height;
  const rect = { x, y, width, height };
  if (kind === "predicted" || kind === "projected") {
    overlay.append(svg("rect", { ...rect, class: `dash-casing ${kind}` }));
  }
  overlay.append(svg("rect", { ...rect, class: `outline ${kind}`, stroke: color }));
  if (label) labels.push({ kind, color, label, x, y, height, frameWidth, frameHeight });
}

function drawLabels(labels) {
  const font = Math.max(8, state.source.height / 49);
  const labelHeight = font + 4;
  for (const entry of labels) {
    const { kind, color, label, x, y, height, frameWidth, frameHeight } = entry;
    const labelWidth = Math.min(frameWidth, Math.ceil(font * label.length * .66 + 8));
    const left = Math.max(0, Math.min(frameWidth - labelWidth, x));
    const top = kind === "known" ? y - labelHeight - 2 : y + height + 2;
    const labelY = Math.max(0, Math.min(frameHeight - labelHeight, top));
    overlay.append(svg("rect", { x: left, y: labelY, width: labelWidth, height: labelHeight, rx: 2,
      class: "box-label-background" }));
    const text = svg("text", { x: left + 4, y: labelY + labelHeight / 2, "font-size": font,
      class: "box-label-text", fill: color });
    text.textContent = label;
    overlay.append(text);
  }
}

function predictedLabel(group) {
  return group.gt_identity == null ? "Unmatched" : `Pred ${group.gt_identity}`;
}

function predictionColor(group) {
  return group.gt_identity == null ? state.index.ungrouped_color : group.color;
}

function drawFrame(frame) {
  overlay.replaceChildren();
  const { gt, predicted, geometry } = state.frames;
  const labels = [];
  const truth = gt[frame] ?? [];
  const proposals = predicted[frame] ?? [];
  const fills = geometry[frame] ?? [];
  let grouped = 0;
  let ungrouped = 0;
  let projected = 0;
  const showTruth = $("show-gt").checked;
  if ($("show-ungrouped").checked) {
    for (const box of proposals) {
      if (box[4] != null) continue;
      outline(box, "ungrouped", state.index.ungrouped_color, null, labels);
      ungrouped += 1;
    }
  }
  if (showTruth) {
    for (const box of truth) {
      outline(box, "known", state.index.gt_colors[box[4]], `GT ${box[4]}`, labels);
    }
  }
  if ($("show-geometry").checked) {
    for (const box of fills) {
      const group = state.groups[box[4]];
      if (!group) continue;
      outline(box, "projected", predictionColor(group), `${predictedLabel(group)} · fill`, labels);
      projected += 1;
    }
  }
  if ($("show-grouped").checked) {
    for (const box of proposals) {
      const group = state.groups[box[4]];
      if (!group) continue;
      outline(box, "predicted", predictionColor(group), predictedLabel(group), labels);
      grouped += 1;
    }
  }
  drawLabels(labels);
  $("frame-counts").textContent = `${showTruth ? truth.length : 0} GT · ${grouped} grouped · ${ungrouped} ungrouped · ${projected} fills shown`;
}

function present(timestamp, presented = false) {
  if (!state.frames || video.seeking || video.readyState < 2) return;
  const frame = frameAtTime(timestamp, presented);
  if (state.pendingFrame && frame !== state.pendingFrame && presented) return;
  state.pendingFrame = null;
  state.desiredFrame = frame;
  if (state.frame !== frame) {
    state.frame = frame;
    updateReadout(frame);
    drawFrame(frame);
  } else {
    setTransport(true);
  }
  $("stage").classList.remove("seeking");
}

function seekFrame(value, persist = true) {
  if (!state.frames) return;
  const frame = clampFrame(value);
  state.desiredFrame = frame;
  state.pendingFrame = frame;
  video.pause();
  updateReadout(frame);
  $("frame-input").value = frame;
  if (persist) writeAddress();
  if (video.readyState < 1) return;
  const time = state.times[frame - 1] - (state.source.video_time_offset_seconds ?? 0);
  const lastTime = Number.isFinite(video.duration) ? video.duration : state.source.duration_seconds;
  const next = frame < state.times.length ? state.times[frame] - (state.source.video_time_offset_seconds ?? 0) : lastTime;
  const middle = next > time ? (time + next) / 2 : time;
  if (Math.abs(video.currentTime - middle) < .0001) {
    present(video.currentTime);
  } else {
    $("stage").classList.add("seeking");
    video.currentTime = middle;
  }
}

async function loadConfiguration() {
  const version = ++state.version;
  video.pause();
  state.frames = null;
  state.frame = 0;
  setTransport(false);
  setVideoStatus("Loading video and overlays…");
  overlay.replaceChildren();
  $("frame-counts").textContent = "";
  renderSwitches();
  const source = state.index.views[state.view];
  const finalGroups = state.index.final_groups;
  const files = finalGroups.views[state.view];
  try {
    const [times, gt, predicted, geometry] = await Promise.all([
      json(source.timing_url), json(source.gt_url), json(files.predictions_url), json(files.geometry_url),
    ]);
    if (version !== state.version) return;
    if (!times.length || times.length !== source.frame_count || times.some((time, i) =>
      !Number.isFinite(time) || (i > 0 && time <= times[i - 1]))) {
      throw new Error("The video frame index is invalid.");
    }
    Object.assign(state, { source, times, frames: { gt, predicted, geometry }, groups: finalGroups.groups });
    state.desiredFrame = clampFrame(state.desiredFrame);
    $("timeline").max = $("frame-input").max = times.length;
    $("stage").style.aspectRatio = `${source.width} / ${source.height}`;
    overlay.setAttribute("viewBox", `0 0 ${source.width} ${source.height}`);
    video.setAttribute("aria-label", `Thermal source video, View ${state.view}`);
    renderLegend();
    updateReadout(state.desiredFrame);
    setVideoStatus("");
    writeAddress();
    const url = localURL(source.video_url).href;
    if (video.src !== url) {
      setTransport(false);
      $("stage").classList.add("seeking");
      video.src = url;
    } else {
      seekFrame(state.desiredFrame, false);
    }
  } catch (error) {
    if (version === state.version) setVideoStatus(error.message);
  }
}

video.addEventListener("loadedmetadata", () => {
  if (!state.source) return;
  if (video.videoWidth !== state.source.width || video.videoHeight !== state.source.height) {
    setVideoStatus("Video dimensions differ from the annotation index.");
    state.frames = null;
    setTransport(false);
    return;
  }
  seekFrame(state.desiredFrame, false);
});

video.addEventListener("error", () => {
  setVideoStatus("The thermal video could not be played.");
  setTransport(false);
});

for (const event of ["loadeddata", "seeked"]) {
  video.addEventListener(event, () => {
    if (!video.seeking) present(video.currentTime);
  });
}

video.addEventListener("seeking", () => $("stage").classList.add("seeking"));
video.addEventListener("pause", () => {
  $("play").textContent = "Play";
  writeAddress();
});
video.addEventListener("play", () => { $("play").textContent = "Pause"; });
video.addEventListener("ended", () => { $("play").textContent = "Play"; writeAddress(); });

if ("requestVideoFrameCallback" in video) {
  const onPresented = (_, metadata) => {
    present(metadata.mediaTime, true);
    video.requestVideoFrameCallback(onPresented);
  };
  video.requestVideoFrameCallback(onPresented);
} else {
  video.addEventListener("timeupdate", () => present(video.currentTime));
}

$("play").addEventListener("click", async () => {
  if (!video.paused) {
    video.pause();
    return;
  }
  try {
    await video.play();
  } catch (error) {
    setVideoStatus(error.message);
  }
});

$("next").addEventListener("click", () => seekFrame(state.desiredFrame + 1));
$("previous").addEventListener("click", () => seekFrame(state.desiredFrame - 1));
$("timeline").addEventListener("input", (event) => seekFrame(event.target.value));
$("frame-input").addEventListener("change", (event) => seekFrame(event.target.value));
$("speed").addEventListener("change", (event) => { video.playbackRate = Number(event.target.value); });
for (const id of toggles) $(id).addEventListener("change", () => { if (state.frame) drawFrame(state.frame); });
setTransport(false);

async function start() {
  try {
    state.index = await json(indexURL);
    if (!Object.hasOwn(state.index.views, state.view)) state.view = Object.keys(state.index.views)[0];
    $("review").hidden = false;
    $("load-status").textContent = "Bold outlines show ground truth. Dashed outlines show predicted groups and geometric fills.";
    await loadConfiguration();
  } catch (error) {
    $("load-status").textContent = error.message;
  }
}

start();
