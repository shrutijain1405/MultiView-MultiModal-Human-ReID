const $ = (id) => document.getElementById(id)
const SVG = "http://www.w3.org/2000/svg"
const number = new Intl.NumberFormat("en-US")
const percent = new Intl.NumberFormat("en-US", { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 })
const palette = ["#63edc1", "#ffbf69", "#7ebcfa", "#ffaadc", "#e7e971", "#c7afff", "#ff987b", "#8df2ed", "#a1e57e", "#f8a5a8", "#c8eafa", "#e6ac73"]
const state = { data: null, stage: "component", component: null, island: null, map: null, group: null, track: null, viewport: null, pan: null, suppressClick: false, marks: [], centers: [], buttons: [] }

function node(tag, text, className) {
  const element = document.createElement(tag)
  if (text != null) element.textContent = text
  if (className) element.className = className
  return element
}

function svgNode(tag, attributes) {
  const element = document.createElementNS(SVG, tag)
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value)
  return element
}

function textOrHide(id, text) {
  $(id).textContent = text || ""
  $(id).hidden = !text
}

function format(value, formatter = number) {
  return Number.isFinite(value) ? formatter.format(value) : "—"
}

function metricsOf(entry) {
  return entry?.metrics || entry || {}
}

function selectMap(map, restoreChoice = false) {
  if (state.stage === "component") state.component = map.id
  else state.island = map.id
  renderStage()
  const nextFocus = restoreChoice ? $("map-choices").querySelector('[aria-pressed="true"]') : $("map-title")
  nextFocus?.focus({ preventScroll: restoreChoice })
}

function choiceButton(map, selected) {
  const button = node("button", null, "choice-button")
  button.type = "button"
  button.setAttribute("aria-pressed", String(selected))
  button.append(map.choice_label || (state.stage === "component" ? map.id : map.label || map.id))
  if (map.main && state.stage === "component") button.append(node("span", "Main", "main-label"))
  button.addEventListener("click", () => selectMap(map, true))
  return button
}

function renderChoices(maps) {
  const choices = $("map-choices")
  choices.replaceChildren()
  if (state.stage === "merge") {
    if (maps.length > 1) {
      const group = node("div", null, "choice-group")
      group.append(node("span", "Registered maps", "choice-label"))
      for (const map of maps) group.append(choiceButton(map, map === state.map))
      choices.append(group)
    }
  } else {
    const views = new Map()
    for (const map of maps) {
      if (!views.has(map.view)) views.set(map.view, [])
      views.get(map.view).push(map)
    }
    for (const [view, viewMaps] of views) {
      const group = node("div", null, "choice-group")
      group.append(node("span", view ? `View ${view}` : "Components", `choice-label view-${String(view).toLowerCase()}`))
      for (const map of viewMaps) group.append(choiceButton(map, map === state.map))
      choices.append(group)
    }
  }
  choices.hidden = !choices.childElementCount
}

function renderOverview() {
  const rows = $("aggregate-rows")
  rows.replaceChildren()
  const entries = [
    ["Main components only", state.data.baseline],
    ["Within each component", state.data.before],
    ["After map registration", state.data.after],
  ]
  for (const [label, entry] of entries) {
    if (!entry) continue
    const metrics = metricsOf(entry)
    const row = node("tr")
    const heading = node("th", entry.label || label)
    heading.scope = "row"
    row.append(
      heading,
      node("td", format(metrics.b3_precision, percent)),
      node("td", format(metrics.b3_recall, percent)),
      node("td", format(metrics.groups)),
      node("td", format(metrics.grouped_tracklets)),
      node("td", format(metrics.grouped_unassigned_tracklets)),
    )
    rows.append(row)
  }
  textOrHide("aggregate-note", state.data.metric_note || metricsOf(state.data.before).recall_scope)
}

function renderMapScores(maps) {
  $("map-scores-title").textContent = state.stage === "merge" ? "B³ by registered or standalone map" : "B³ by component"
  const rows = $("map-score-rows")
  rows.replaceChildren()
  for (const map of maps) {
    const button = node("button", map.score_label || map.label || map.id, "map-score-button")
    button.type = "button"
    button.setAttribute("aria-pressed", String(map === state.map))
    button.addEventListener("click", () => selectMap(map))
    const heading = node("th")
    heading.scope = "row"
    heading.append(button)
    const metrics = metricsOf(map.metrics)
    const row = node("tr")
    row.append(
      heading,
      node("td", format(metrics.b3_precision, percent)),
      node("td", format(metrics.b3_recall, percent)),
      node("td", format(metrics.groups)),
      node("td", format(metrics.projected_tracklets)),
      node("td", format(metrics.grouped_tracklets)),
    )
    rows.append(row)
  }
}

function renderMetrics(map, metrics) {
  const stats = $("map-metrics")
  stats.replaceChildren()
  const entries = [
    ["B³ precision", metrics.b3_precision, percent],
    ["B³ recall", metrics.b3_recall, percent],
    ["Groups", metrics.groups],
    ["Grouped tracklets", metrics.grouped_tracklets],
    ["Projected tracklets", metrics.projected_tracklets],
    ["Verified evaluation inputs", metrics.verified_input_tracklets],
    ["Grouped with GT", metrics.grouped_verified_tracklets],
    ["Grouped without GT", metrics.grouped_unassigned_tracklets],
    ["Candidate tracklets", map.candidate_tracklets],
    ["Assigned to another component", map.assigned_elsewhere],
  ]
  for (const [label, value, formatter] of entries) {
    if (!Number.isFinite(value) && !formatter) continue
    const stat = node("div", null, formatter ? "stat primary" : "stat")
    stat.append(node("dt", label), node("dd", format(value, formatter)))
    stats.append(stat)
  }
  textOrHide("scope-note", [metrics.recall_scope, metrics.note].filter(Boolean).join(" "))
}

function isPoint(value) {
  return Array.isArray(value) && Number.isFinite(value[0]) && Number.isFinite(value[1])
}

function trackSegments(track) {
  const segments = track.segments || [track.points || []]
  return segments.map((segment) => segment.filter(isPoint)).filter((segment) => segment.length)
}

function groupColor(group, index) {
  if (group.noise) return "#d2dce8"
  return palette[index] || `hsl(${Math.round(index * 137.508) % 360}deg 80% 69%)`
}

function resizeMarkers() {
  if (!state.viewport) return
  const scale = Math.min($("map-svg").clientWidth / state.viewport.width, $("map-svg").clientHeight / state.viewport.height)
  if (scale <= 0) return
  for (const { circle, hit } of state.marks) {
    circle?.setAttribute("r", 2.8 / scale)
    hit?.setAttribute("r", 7 / scale)
  }
  for (const { circle, label } of state.centers) {
    const digits = label.textContent.length
    circle.setAttribute("r", Math.max(8, 5 + digits * 2) / scale)
    label.setAttribute("font-size", 9 / scale)
  }
}

function setViewport(viewport) {
  const { width: mapWidth, height: mapHeight } = state.map
  const { width, height } = viewport
  const x = Math.max(0, Math.min(mapWidth - width, viewport.x))
  const y = Math.max(0, Math.min(mapHeight - height, viewport.y))
  state.viewport = { x, y, width, height }
  $("map-svg").setAttribute("viewBox", `${x} ${y} ${width} ${height}`)
  for (const [name, value] of Object.entries(state.viewport)) $("viewport-rect").setAttribute(name, value)
  $("map-image").setAttribute("width", mapWidth)
  $("map-image").setAttribute("height", mapHeight)
  $("zoom-out").disabled = width >= mapWidth - .0001
  $("zoom-in").disabled = width <= mapWidth / 16 + .0001
  resizeMarkers()
}

function fitMap() {
  if (state.viewport) setViewport({ x: 0, y: 0, width: state.map.width, height: state.map.height })
}

function zoomBy(factor, anchor) {
  if (!state.viewport) return
  const { x, y, width, height } = state.viewport
  const zoom = Math.max(1, Math.min(16, state.map.width * factor / width))
  const nextWidth = state.map.width / zoom
  const nextHeight = state.map.height / zoom
  const focusX = anchor?.x ?? x + width / 2
  const focusY = anchor?.y ?? y + height / 2
  const anchorX = Math.max(0, Math.min(1, (focusX - x) / width))
  const anchorY = Math.max(0, Math.min(1, (focusY - y) / height))
  setViewport({ x: focusX - nextWidth * anchorX, y: focusY - nextHeight * anchorY, width: nextWidth, height: nextHeight })
  $("map-tooltip").hidden = true
}

function assignMapTarget(element, group, track) {
  element.dataset.group = group.id
  if (track) element.dataset.track = track.id
}

function drawTrack(group, track, layer) {
  const holder = svgNode("g", {})
  holder.style.setProperty("--group-color", group.color)
  for (const segment of trackSegments(track)) {
    const [[x, y]] = segment
    if (segment.length === 1) {
      const circle = svgNode("circle", { cx: x, cy: y, class: "track-dot" })
      const hit = svgNode("circle", { cx: x, cy: y, class: "track-dot-hit" })
      assignMapTarget(hit, group, track)
      holder.append(circle, hit)
      state.marks.push({ circle, hit, holder, group, track })
    } else {
      const path = segment.map((point, index) => `${index ? "L" : "M"}${point[0]},${point[1]}`).join("")
      const line = svgNode("path", { d: path, class: "trajectory" })
      const hit = svgNode("path", { d: path, class: "trajectory-hit" })
      assignMapTarget(hit, group, track)
      holder.append(line, hit)
    }
  }
  if (holder.childElementCount) {
    layer.append(holder)
    state.marks.push({ holder, group, track })
  }
}

function centerOf(group) {
  if (isPoint(group.center)) return group.center
  const middlePoints = group.tracks.flatMap((track) => {
    const segments = trackSegments(track)
    if (!segments.length) return []
    const longest = segments.reduce((left, right) => left.length >= right.length ? left : right)
    return [longest[Math.floor(longest.length / 2)]]
  })
  if (!middlePoints.length) return null
  const sum = middlePoints.reduce(([x, y], point) => [x + point[0], y + point[1]], [0, 0])
  return sum.map((coordinate) => coordinate / middlePoints.length)
}

function drawCenter(group, index) {
  const position = centerOf(group)
  if (!position) return
  const [x, y] = position
  const holder = svgNode("g", { class: "center-marker", transform: `translate(${x},${y})` })
  const circle = svgNode("circle", { cx: 0, cy: 0 })
  const label = svgNode("text", { x: 0, y: 0 })
  label.textContent = group.id.match(/(?:^|\D)(\d+)$/)?.[1]?.replace(/^0+(?=\d)/, "") || String(index + 1)
  holder.style.setProperty("--group-color", group.color)
  assignMapTarget(holder, group)
  holder.append(circle, label)
  $("center-layer").append(holder)
  state.centers.push({ holder, circle, label, group })
}

function projectedGroups(map) {
  return (map.groups || []).map((group, index) => ({
    ...group,
    id: String(group.id),
    color: groupColor(group, index),
    tracks: (group.tracks || []).map((track) => ({ ...track, id: String(track.id) })),
  }))
}

function renderRaster(map) {
  const canDraw = Boolean(map.image_url && map.width > 0 && map.height > 0)
  const canPreview = !canDraw && Boolean(map.sparse_url)
  const image = $("map-image")
  const sparse = $("sparse-image")
  $("map-svg").toggleAttribute("hidden", !canDraw)
  $("map-controls").hidden = !canDraw
  sparse.hidden = !canPreview
  $("map-placeholder").hidden = canDraw || canPreview
  if (!canDraw && !canPreview) $("map-placeholder").textContent = "No mosaic is available for this reconstruction."
  $("fit-map").disabled = !canDraw
  $("zoom-in").disabled = !canDraw
  $("zoom-out").disabled = !canDraw
  image.removeAttribute("href")
  sparse.removeAttribute("src")
  state.viewport = null
  state.marks = []
  state.centers = []
  state.pan = null
  $("map-tooltip").hidden = true
  for (const layer of [$("trajectory-layer"), $("noise-layer"), $("center-layer")]) layer.replaceChildren()
  if (canPreview) sparse.src = map.sparse_url
  if (!canDraw) return
  image.setAttribute("href", map.image_url)
  for (const [index, group] of map.groups.entries()) {
    const layer = group.noise ? $("noise-layer") : $("trajectory-layer")
    for (const track of group.tracks) drawTrack(group, track, layer)
    if (!group.noise) drawCenter(group, index)
  }
  setViewport({ x: 0, y: 0, width: map.width, height: map.height })
  $("noise-toggle").hidden = !map.groups.some((group) => group.noise && group.tracks.length)
  syncLayers()
}

function metadata(label, value, entries) {
  if (value != null && value !== "") entries.append(node("dt", label), node("dd", String(value)))
}

function renderSelection(focus) {
  const { group, track } = state
  const panel = $("selection")
  panel.replaceChildren()
  $("clear-selection").hidden = !group
  for (const { button, entry } of state.buttons) button.setAttribute("aria-pressed", String(entry === group))
  for (const mark of state.marks) {
    const active = mark.group === group && (!track || mark.track === track)
    mark.holder.classList.toggle("active", active)
    mark.holder.classList.toggle("dim", Boolean(group) && !active)
  }
  for (const center of state.centers) center.holder.classList.toggle("dim", Boolean(group) && center.group !== group)
  if (!group) return
  panel.append(node("h3", group.noise ? "Ungrouped tracklets" : `Group ${group.id}`))
  panel.append(node("p", `${number.format(group.tracks.length)} projected ${group.tracks.length === 1 ? "tracklet" : "tracklets"}`))
  const groupMetadata = node("dl")
  const identityCounts = Object.entries(group.ground_truth_counts || {})
  if (identityCounts.length) {
    const values = identityCounts.sort((left, right) => right[1] - left[1] || left[0].localeCompare(right[0])).map(([id, count]) => `${id} (${format(count)})`)
    metadata("GT counts", values.join(" · "), groupMetadata)
  }
  if (Number.isFinite(group.unassigned_tracklets)) metadata("Without GT", format(group.unassigned_tracklets), groupMetadata)
  if (group.source_groups?.length) metadata("Source groups", group.source_groups.join(" · "), groupMetadata)
  if (groupMetadata.childElementCount) panel.append(groupMetadata)
  if (track) {
    const entries = node("dl")
    metadata("Tracklet", track.id, entries)
    metadata("Source", track.component || (track.view ? `View ${track.view}` : null), entries)
    if (track.first_frame != null || track.last_frame != null) {
      const frames = track.first_frame === track.last_frame ? track.first_frame : `${track.first_frame ?? "?"}–${track.last_frame ?? "?"}`
      metadata("Projected frames", frames, entries)
    }
    metadata("GT identity", track.gt_id ?? "Unassigned", entries)
    if (Number.isFinite(track.projected_observations)) {
      const projected = format(track.projected_observations)
      const count = Number.isFinite(track.total_observations) ? `${projected} / ${format(track.total_observations)}` : projected
      metadata("Projected boxes", count, entries)
    }
    panel.append(entries)
    if (track.source_url) {
      const link = node("a", "Open video at first projected frame ↗", "source-link")
      link.href = track.source_url
      link.target = "_blank"
      link.rel = "noopener"
      panel.append(link)
    }
  }
  const tracks = node("div", null, "track-list")
  for (const item of group.tracks) {
    const button = node("button", item.id, "list-entry")
    button.type = "button"
    button.dataset.trackId = item.id
    button.setAttribute("aria-pressed", String(item === track))
    if (item.component) button.append(node("span", item.component, "list-detail"))
    button.addEventListener("click", () => {
      state.track = item === state.track ? null : item
      renderSelection(item.id)
    })
    tracks.append(button)
  }
  panel.append(tracks)
  if (focus != null) {
    Array.from(tracks.children).find((button) => button.dataset.trackId === focus)?.focus({ preventScroll: true })
  }
}

function selectGroup(group, track = null) {
  state.group = group
  state.track = track
  renderSelection()
}

function renderGroups(groups) {
  state.buttons = []
  const list = $("group-list")
  list.replaceChildren()
  const grouped = groups.filter((group) => !group.noise)
  if (!grouped.length) list.append(node("p", "No groups on this map.", "empty"))
  for (const group of grouped) {
    const button = node("button", null, "list-entry")
    button.type = "button"
    button.style.setProperty("--group-color", group.color)
    button.append(node("span", null, "list-swatch"), node("span", group.id), node("span", `${number.format(group.tracks.length)} ${group.tracks.length === 1 ? "tracklet" : "tracklets"}`, "list-detail"))
    button.addEventListener("click", () => selectGroup(state.group === group ? null : group))
    list.append(button)
    state.buttons.push({ button, entry: group })
  }
  selectGroup(null)
}

function setRoute() {
  const url = new URL(window.location.href)
  url.searchParams.set("stage", state.stage)
  for (const key of ["component", "island"]) {
    if (state[key]) url.searchParams.set(key, state[key])
  }
  window.history.replaceState(null, "", url)
}

function renderStage() {
  const merging = state.stage === "merge"
  $("component-stage").setAttribute("aria-pressed", String(!merging))
  $("merge-stage").setAttribute("aria-pressed", String(merging))
  const maps = merging ? state.data.islands : state.data.components
  const key = merging ? "island" : "component"
  const selected = maps.find((map) => map.id === state[key]) || maps.find((map) => map.main) || maps[0]
  $("registration-link").hidden = !merging || !state.data.registration_url
  if (!selected) {
    textOrHide("load-status", merging ? "No registered maps are available." : "No reconstruction components are available.")
    $("review").hidden = true
    setRoute()
    return
  }
  state[key] = selected.id
  state.map = selected
  renderChoices(maps)
  renderMapScores(maps)
  $("map-title").textContent = selected.label || selected.id
  const componentList = merging && selected.components?.length ? selected.components.join(" · ") : ""
  const rawStatus = selected.status || ""
  const status = { unsupported_plane: "Sparse reconstruction", unregistered: "Unregistered component", registered: "Registered map" }[rawStatus] || rawStatus
  textOrHide("map-status", selected.status_label || componentList || status)
  textOrHide("map-note", selected.note)
  renderMetrics(selected, metricsOf(selected.metrics))
  renderGroups(selected.groups)
  $("review").hidden = false
  $("load-status").hidden = true
  renderRaster(selected)
  setRoute()
}

function syncLayers() {
  $("trajectory-layer").style.display = $("show-tracks").checked ? "" : "none"
  $("center-layer").style.display = $("show-centers").checked ? "" : "none"
  $("noise-layer").style.display = $("show-noise").checked ? "" : "none"
  if (state.group?.noise && !$("show-noise").checked) selectGroup(null)
}

function targetSelection(event) {
  const item = event.target.closest("[data-group]")
  if (!item) return {}
  const group = state.map.groups.find((entry) => entry.id === item.dataset.group)
  const track = group?.tracks.find((entry) => entry.id === item.dataset.track)
  return { group, track }
}

function hoverMap(event) {
  const tooltip = $("map-tooltip")
  const { group, track } = state.pan?.moved ? {} : targetSelection(event)
  tooltip.hidden = !group || event.pointerType === "touch"
  if (tooltip.hidden) return
  const label = group.noise ? "Ungrouped" : group.id
  tooltip.textContent = track ? `${track.id} · ${label}` : `${label} · ${number.format(group.tracks.length)} ${group.tracks.length === 1 ? "tracklet" : "tracklets"}`
  const rect = $("map-view").getBoundingClientRect()
  tooltip.style.left = `${Math.max(3, Math.min(rect.width - tooltip.offsetWidth - 3, event.clientX - rect.left + 12))}px`
  tooltip.style.top = `${Math.max(3, Math.min(rect.height - tooltip.offsetHeight - 3, event.clientY - rect.top + 12))}px`
}

function beginPan(event) {
  if (!state.viewport || event.button !== 0) return
  state.suppressClick = false
  const matrix = $("map-svg").getScreenCTM()
  if (!matrix) return
  state.pan = { pointer: event.pointerId, x: event.clientX, y: event.clientY, units: 1 / matrix.a, viewport: state.viewport, moved: false }
}

function movePan(event) {
  const pan = state.pan
  if (pan?.pointer !== event.pointerId) return
  const dx = event.clientX - pan.x
  const dy = event.clientY - pan.y
  if (!pan.moved && Math.hypot(dx, dy) < 5) return
  if (!pan.moved) $("map-svg").setPointerCapture(event.pointerId)
  pan.moved = true
  $("map-svg").classList.add("panning")
  setViewport({ ...pan.viewport, x: pan.viewport.x - dx * pan.units, y: pan.viewport.y - dy * pan.units })
}

function endPan(event) {
  if (state.pan?.pointer !== event.pointerId) return
  state.suppressClick = state.pan.moved
  state.pan = null
  $("map-svg").classList.remove("panning")
}

function setUpControls() {
  $("component-stage").addEventListener("click", () => { state.stage = "component"; renderStage() })
  $("merge-stage").addEventListener("click", () => { state.stage = "merge"; renderStage() })
  $("zoom-out").addEventListener("click", () => zoomBy(1 / 1.5))
  $("zoom-in").addEventListener("click", () => zoomBy(1.5))
  $("fit-map").addEventListener("click", fitMap)
  $("clear-selection").addEventListener("click", () => selectGroup(null))
  for (const id of ["show-tracks", "show-centers", "show-noise"]) $(id).addEventListener("change", syncLayers)
  const map = $("map-svg")
  map.addEventListener("pointerdown", beginPan)
  map.addEventListener("pointermove", (event) => { movePan(event); hoverMap(event) })
  window.addEventListener("pointerup", endPan)
  window.addEventListener("pointercancel", endPan)
  map.addEventListener("pointerleave", () => { $("map-tooltip").hidden = true })
  map.addEventListener("click", (event) => {
    if (state.suppressClick) return
    const { group, track } = targetSelection(event)
    if (group) selectGroup(group, track)
  })
  map.addEventListener("wheel", (event) => {
    if (!event.ctrlKey && !event.metaKey) return
    event.preventDefault()
    const matrix = map.getScreenCTM()
    if (!matrix) return
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse())
    zoomBy(event.deltaY < 0 ? 1.25 : 1 / 1.25, point)
  }, { passive: false })
  new ResizeObserver(resizeMarkers).observe(map)
}

async function init() {
  try {
    const response = await fetch("./review-data.json")
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    state.data = await response.json()
    for (const key of ["components", "islands"]) {
      state.data[key] = (state.data[key] || []).map((map) => ({ ...map, groups: projectedGroups(map) }))
    }
    if (state.data.back_url) {
      $("back-link").href = state.data.back_url
      $("back-link").hidden = false
    }
    if (state.data.registration_url) $("registration-link").href = state.data.registration_url
    const route = new URLSearchParams(window.location.search)
    const stitchFirst = state.data.mode === "stitch-first-dbscan"
    if (stitchFirst) {
      $("pipeline-description").textContent = "Inspect DBSCAN groups on each stitched or standalone map."
      $("component-stage").parentElement.hidden = true
    }
    state.stage = stitchFirst || route.get("stage") === "merge" ? "merge" : "component"
    state.component = route.get("component")
    state.island = route.get("island")
    setUpControls()
    renderOverview()
    renderStage()
  } catch (error) {
    textOrHide("load-status", `Could not load grouping results. ${error.message}`)
  }
}

init()
