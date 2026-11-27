from html import escape
from pathlib import Path


GROUP_SEGMENTS = (
    ('match', 'Confirmed assigned ID', 'confirmed_match_count'),
    ('different', 'Confirmed different ID', 'confirmed_different_count'),
    ('unscored', 'Unscored', 'unscored_count'),
    ('other', 'Verified in unassigned group', 'verified_unassigned_count'),
)
CASUALTY_SEGMENTS = (
    ('match', 'Assigned group', 'assigned_verified_tracklets'),
    ('other', 'Other predicted groups', 'other_group_verified_tracklets'),
    ('different', 'Discarded tracklets', 'discarded_verified_tracklets'),
    ('unscored', 'Unmapped tracklets', 'unmapped_verified_tracklets'),
)
CASUALTY_STATUS = {
    'no_in_scope_annotations': 'Outside annotated scope',
    'no_verified_prediction': 'No verified prediction',
    'no_retained_group': 'No retained group',
    'no_assignment': 'No assigned group',
    'assigned': 'Assigned',
}
MEMBER_OUTCOME = {
    'confirmed_match': 'Confirmed assigned ID',
    'confirmed_different': 'Confirmed different ID',
    'unscored': 'Unscored',
    'verified_unassigned': 'Verified in unassigned group',
}
TRACKLET_STATUS = {
    'assigned': 'Verified',
    'no_matches': 'No matched boxes',
    'fewer_than_five_matched_frames': 'Fewer than five matched frames',
    'mixed_identity_votes': 'Mixed identity votes',
}


STYLE = '''
:root {
  color-scheme: light dark;
  --canvas: #f4f7fa;
  --paper: #ffffff;
  --ink: #132434;
  --muted: #4c6275;
  --rule: #d9e2e9;
  --track: #e8edf2;
  --link: #135a83;
  --match: #177855;
  --different: #b64b2b;
  --unscored: #718496;
  --other: #336ba0;
  --alert: #a43c22;
  --alert-bg: #faeae1;
  --active: #e7f0fa;
}
@media (prefers-color-scheme: dark) {
  :root {
    --canvas: #101922;
    --paper: #1a2733;
    --ink: #e8eef4;
    --muted: #b0c0ce;
    --rule: #344756;
    --track: #273846;
    --link: #9aceff;
    --match: #51be91;
    --different: #ed8c6f;
    --unscored: #8596a6;
    --other: #72a9e5;
    --alert: #ffb397;
    --alert-bg: #592d25;
    --active: #223f58;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  color: var(--ink);
  background: var(--canvas);
  font: 1rem/1.5 system-ui, sans-serif;
}
main { max-width: 73rem; margin: 0 auto; padding: 2.5rem 2rem 4rem; }
h1, h2, p, dl { margin: 0; }
h1 { font-size: clamp(1.8rem, 4vw, 3rem); letter-spacing: -.04em; line-height: 1.1; }
h2 { font-size: clamp(1.15rem, 3vw, 1.5rem); letter-spacing: -.02em; }
header > p { margin-top: .7rem; max-width: 50rem; color: var(--muted); }
nav { display: flex; flex-wrap: wrap; gap: .45rem 1.25rem; margin-top: 1rem; }
a { color: var(--link); text-underline-offset: .15em; }
summary, select { cursor: pointer; }
summary:focus-visible, select:focus-visible, a:focus-visible { outline: .18rem solid var(--link); outline-offset: .13rem; }
.metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .75rem; margin: 1.5rem 0 2rem; }
.metric { padding: .9rem 1rem; background: var(--paper); border: 1px solid var(--rule); border-radius: .7rem; }
.metric dt { color: var(--muted); font-size: .82rem; }
.metric dd { font-weight: 700; font-size: clamp(1.05rem, 3vw, 1.6rem); margin: .12rem 0 0; line-height: 1.2; }
.panel { background: var(--paper); border: 1px solid var(--rule); border-radius: .85rem; margin-top: 1.15rem; }
.panel-heading { padding: 1.1rem 1.2rem .85rem; display: flex; justify-content: space-between; align-items: start; gap: .8rem; }
.panel-heading p { color: var(--muted); margin-top: .25rem; font-size: .88rem; }
.filter { display: flex; flex-direction: column; gap: .2rem; color: var(--muted); font-size: .78rem; }
select { padding: .45rem .6rem; border: 1px solid var(--rule); border-radius: .45rem; background: var(--paper); color: var(--ink); font: inherit; font-size: .91rem; }
.legend { display: flex; flex-wrap: wrap; gap: .35rem 1.1rem; list-style: none; padding: 0 1.2rem .8rem; margin: 0; color: var(--muted); font-size: .8rem; }
.legend li { display: inline-flex; gap: .4rem; align-items: center; }
.legend i { width: .68rem; height: .68rem; border-radius: .13rem; }
.match { background: var(--match); }
.different { background: var(--different); }
.unscored { background: var(--unscored); }
.other { background: var(--other); }
.scale { display: grid; grid-template-columns: 11rem minmax(6rem, 1fr) 12rem; gap: .95rem; padding: 0 2.2rem 0 1.2rem; }
.scale-range { color: var(--muted); display: flex; justify-content: space-between; font-size: .75rem; }
.row { border-top: 1px solid var(--rule); scroll-margin-top: .8rem; }
.row summary {
  display: grid;
  grid-template-columns: 11rem minmax(6rem, 1fr) 12rem 1rem;
  align-items: center;
  gap: .95rem;
  padding: .72rem 1.2rem;
  list-style: none;
}
.row summary::-webkit-details-marker { display: none; }
.row summary::after { content: '+'; font-size: 1.2rem; text-align: center; color: var(--muted); }
.row[open] summary::after { content: '−'; }
.row summary:hover, .row[open] > summary, .row:target > summary { background: var(--active); }
.row-label, .row-chart, .row-result { display: flex; flex-direction: column; min-width: 0; }
.label-main { font-weight: 650; font-size: .93rem; overflow-wrap: anywhere; }
.label-secondary { color: var(--muted); font-size: .78rem; line-height: 1.35; overflow-wrap: anywhere; }
.bar { width: 100%; height: .65rem; border-radius: 999px; overflow: hidden; background: var(--track); display: flex; }
.bar i { flex: none; display: block; height: 100%; }
.row-chart .label-secondary { margin-top: .32rem; }
.row-result { align-items: flex-start; gap: .2rem; font-variant-numeric: tabular-nums; }
.badge { padding: .12rem .4rem; background: var(--active); color: var(--link); border-radius: .28rem; font-size: .75rem; font-weight: 650; }
.badge-alert { background: var(--alert-bg); color: var(--alert); }
.row-detail { padding: .85rem 1.2rem 1.15rem; }
.row-detail p + p, .row-detail p + ul, .row-detail p + .table-wrap { margin-top: .6rem; }
.row-detail ul { padding-left: 1.3rem; margin-bottom: 0; }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: .86rem; }
th, td { text-align: left; padding: .34rem .55rem; border-bottom: 1px solid var(--rule); overflow-wrap: anywhere; }
th { color: var(--muted); }
.empty { padding: .9rem 1.2rem; color: var(--muted); border-top: 1px solid var(--rule); }
.scope { color: var(--muted); margin-top: 1.2rem; font-size: .86rem; }
.scope p + p { margin-top: .38rem; }
@media (max-width: 850px) {
  .row summary { grid-template-columns: 7.8rem minmax(4rem, 1fr) 9rem 1rem; gap: .65rem; }
  .scale { grid-template-columns: 7.8rem minmax(4rem, 1fr) 9rem; gap: .65rem; }
}
@media (max-width: 640px) {
  main { padding: 1.4rem .7rem 2rem; }
  .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .panel-heading { flex-direction: column; }
  .row summary { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) 1rem; }
  .row-label { grid-row: 1; grid-column: 1; }
  .row-result { grid-row: 1; grid-column: 2; }
  .row summary::after { grid-row: 1; grid-column: 3; }
  .row-chart { grid-row: 2; grid-column: 1 / -1; }
  .scale { display: block; padding-right: 1.2rem; }
}
[hidden] { display: none !important; }
'''


SCRIPT = '''
function filterRows(select) {
  const panel = select.closest('.panel');
  const rows = [...panel.querySelectorAll('.row')];
  let visible = 0;
  for (const row of rows) {
    row.hidden = select.value !== 'all' && row.dataset[select.value] !== 'true';
    if (!row.hidden) visible += 1;
  }
  panel.querySelector('.filter-empty').hidden = visible !== 0 || rows.length === 0;
}

const filters = document.querySelectorAll('select[data-row-filter]');
for (const select of filters) {
  select.addEventListener('change', () => filterRows(select));
  filterRows(select);
}

function openLinkedRow(id) {
  const row = document.getElementById(id);
  if (!row || !row.classList.contains('row')) return;
  if (row.hidden) {
    const filter = row.closest('.panel').querySelector('select[data-row-filter]');
    filter.value = 'all';
    filterRows(filter);
  }
  row.open = true;
}

document.addEventListener('click', event => {
  const link = event.target.closest?.('a[data-open-row]');
  if (link) openLinkedRow(link.hash.slice(1));
});
window.addEventListener('hashchange', () => openLinkedRow(location.hash.slice(1)));
openLinkedRow(location.hash.slice(1));
'''


def _h(value):
    return escape(str(value), quote=True)


def _legend(segments):
    items = ''.join(f'<li><i class="{color}" aria-hidden="true"></i>{label}</li>' for color, label, _ in segments)
    return f'<ul class="legend" aria-label="Chart legend">{items}</ul>'


def _chart(row, segments, scale):
    marks = []
    values = []
    for color, label, key in segments:
        count = row[key]
        if count:
            width = 100 * count / scale
            marks.append(f'<i class="{color}" style="width:{width:.10f}%"></i>')
        values.append(f'{label} {count:,}')
    description = ', '.join(values)
    return f'<span class="bar" role="img" aria-label="{_h(description)}">{"".join(marks)}</span>'


def _filter(label, options):
    rendered = ''.join(f'<option value="{value}">{text}</option>' for value, text in options)
    return f'<label class="filter">{label}<select data-row-filter>{rendered}</select></label>'


def _link(anchor, label):
    return f'<a href="#{anchor}" data-open-row>{_h(label)}</a>'


def _members(rows):
    rendered = []
    for item in rows:
        identity = item['ground_truth_casualty_id']
        identity = '—' if identity is None else _h(identity)
        rendered.append(f'<tr><td>{_h(item["tracklet_id"])}</td><td>{identity}</td>'
                        f'<td>{MEMBER_OUTCOME[item["outcome"]]}</td></tr>')
    return ('<div class="table-wrap"><table><thead><tr><th scope="col">Tracklet</th>'
            '<th scope="col">Verified ID</th><th scope="col">Outcome</th></tr></thead>'
            f'<tbody>{"".join(rendered)}</tbody></table></div>')


def _group_row(row, group_anchors, casualty_anchors):
    total = row['member_count']
    match = row['confirmed_match_count']
    different = row['confirmed_different_count']
    unscored = row['unscored_count']
    unassigned = row['verified_unassigned_count']
    casualty = row['assigned_casualty_id']
    assignment = f'Assigned to {_h(casualty)}' if casualty is not None else 'Unassigned'
    headline = f'{match:,} of {total:,} · {match / total:.2%}' if casualty is not None else '—'
    detail = [f'{match:,} confirmed', f'{different:,} different', f'{unscored:,} unscored']
    if unassigned:
        detail.append(f'{unassigned:,} verified without assignment')
    mixture = '<span class="badge badge-alert">Confirmed mix</span>' if row['confirmed_mixed'] else ''
    known_ids = row['verified_id_counts']
    ties = ', '.join(f'{_link(casualty_anchors[identity], identity)} ({count:,})' for identity, count in known_ids.items())
    if not ties:
        ties = 'None verified'
    return f'''
<details class="row" id="{group_anchors[row['group_id']]}" data-mixed="{str(row['confirmed_mixed']).lower()}"
         data-unscored="{str(unscored > 0).lower()}" data-unassigned="{str(casualty is None).lower()}">
  <summary>
    <span class="row-label"><span class="label-main">{_h(row['group_id'])}</span><span class="label-secondary">{assignment}</span></span>
    <span class="row-chart">{_chart(row, GROUP_SEGMENTS, total)}<span class="label-secondary">{' · '.join(detail)}</span></span>
    <span class="row-result"><span class="label-main">{headline}</span>{mixture}</span>
  </summary>
  <div class="row-detail"><p>Verified casualty IDs · {ties}</p>{_members(row['members'])}</div>
</details>'''


def _casualty_row(row, scale, group_anchors, casualty_anchors):
    casualty = row['casualty_id']
    assigned = row['assigned_group_id']
    status = row['status']
    split = row['split']
    outside_scope = status == 'no_in_scope_annotations'
    missed = status != 'assigned' and not outside_scope
    group_count = len(row['predicted_groups'])
    headline = (f'Assigned group {_h(assigned)}' if assigned is not None
                else f'{row["verified_tracklets"]:,} verified tracklets')
    status_badge = f'<span class="badge badge-alert">{CASUALTY_STATUS[status]}</span>' if missed else ''
    if outside_scope:
        status_badge = f'<span class="badge">{CASUALTY_STATUS[status]}</span>'
    if split:
        status_badge += f'<span class="badge">Split across {group_count:,} groups</span>'
    locations = []
    for part in row['predicted_groups']:
        number = part['verified_tracklets']
        unit = 'tracklet' if number == 1 else 'tracklets'
        note = ' · Assigned group' if part['assigned'] else ''
        locations.append(f'<li>{_link(group_anchors[part["group_id"]], part["group_id"])} · {number:,} verified {unit}{note}</li>')
    if row['discarded_tracklet_ids']:
        identifiers = ', '.join(_h(tracklet) for tracklet in row['discarded_tracklet_ids'])
        locations.append(f'<li>Discarded · {identifiers}</li>')
    if row['unmapped_tracklet_ids']:
        identifiers = ', '.join(_h(tracklet) for tracklet in row['unmapped_tracklet_ids'])
        locations.append(f'<li>Unmapped · {identifiers}</li>')
    gt_boxes = f'{row["matched_annotations"]:,} of {row["annotations"]:,} annotated boxes matched'
    sources = f'<ul>{"".join(locations)}</ul>' if locations else ''
    detail = (f'{row["assigned_verified_tracklets"]:,} assigned · {row["other_group_verified_tracklets"]:,} elsewhere · '
              f'{row["discarded_verified_tracklets"]:,} discarded · {row["unmapped_verified_tracklets"]:,} unmapped')
    return f'''
<details class="row" id="{casualty_anchors[casualty]}" data-missed="{str(missed).lower()}"
         data-split="{str(split).lower()}" data-outside="{str(outside_scope).lower()}">
  <summary>
    <span class="row-label"><span class="label-main">Casualty {_h(casualty)}</span><span class="label-secondary">{headline}</span></span>
    <span class="row-chart">{_chart(row, CASUALTY_SEGMENTS, scale)}<span class="label-secondary">{detail}</span></span>
    <span class="row-result">{status_badge}</span>
  </summary>
  <div class="row-detail"><p>{gt_boxes}</p>{sources}</div>
</details>'''


def write_group_evaluation_report(path, report):
    path = Path(path)
    groups, truth, summary = report['predicted_groups'], report['ground_truth'], report['summary']
    group_anchors = {row['group_id']: f'group-{i}' for i, row in enumerate(groups, 1)}
    casualty_anchors = {row['casualty_id']: f'casualty-{i}' for i, row in enumerate(truth, 1)}
    scale = max((row['verified_tracklets'] for row in truth), default=0) or 1
    group_rows = ''.join(_group_row(row, group_anchors, casualty_anchors) for row in groups)
    gt_rows = ''.join(_casualty_row(row, scale, group_anchors, casualty_anchors) for row in truth)
    group_filter = _filter('Show groups', (('all', 'All groups'), ('mixed', 'Confirmed mixes'),
                                          ('unscored', 'Contains unscored members'), ('unassigned', 'Unassigned')))
    gt_options = [('all', 'All casualties'), ('missed', 'Without an assigned group'), ('split', 'Split across groups')]
    if summary['out_of_scope_casualty_count']:
        gt_options.append(('outside', 'Outside annotated scope'))
    gt_filter = _filter('Show casualties', gt_options)
    confirmed = summary['confirmed_match_count']
    total = summary['retained_tracklet_count']
    group_summary = group_rows or '<p class="empty">No predicted groups.</p>'
    gt_summary = gt_rows or '<p class="empty">No ground-truth casualties.</p>'
    release = report.get('ground_truth_release')
    release_note = f'<p>Ground-truth release · {_h(release)}</p>' if release else ''
    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tracklet group evaluation</title><style>{STYLE}</style></head>
<body><main>
  <header>
    <h1>Tracklet group evaluation</h1>
    <p>Verified identities come from the boxes matched to each tracklet. Each predicted group and each casualty can have at most one assignment.</p>
    <nav aria-label="Report sections"><a href="#predicted">Predicted group quality</a><a href="#truth">Ground-truth coverage</a><a href="metrics.json">Metrics JSON</a></nav>
  </header>
  <dl class="metrics">
    <div class="metric"><dt>Predicted groups</dt><dd>{summary['predicted_group_count']:,}</dd></div>
    <div class="metric"><dt>Confirmed assigned ID</dt><dd>{confirmed:,} / {total:,}</dd></div>
    <div class="metric"><dt>Annotated GT IDs without an assignment</dt><dd>{summary['missed_casualty_count']:,} / {summary['in_scope_casualty_count']:,}</dd></div>
    <div class="metric"><dt>GT IDs split across groups</dt><dd>{summary['split_casualty_count']:,}</dd></div>
  </dl>
  <section class="panel" id="predicted" aria-labelledby="predicted-title">
    <div class="panel-heading"><div><h2 id="predicted-title">Predicted group quality</h2>
      <p>Percentages use all members of each group. Unscored identities are unknown.</p></div>{group_filter}</div>
    {_legend(GROUP_SEGMENTS)}
    {group_summary}
    <p class="empty filter-empty" role="status" hidden>No groups match this filter.</p>
  </section>
  <section class="panel" id="truth" aria-labelledby="truth-title">
    <div class="panel-heading"><div><h2 id="truth-title">Ground-truth coverage</h2>
      <p>Bars count verified tracklets. Expand a casualty to see its tracklet counts in each predicted group.</p></div>{gt_filter}</div>
    {_legend(CASUALTY_SEGMENTS)}
    <div class="scale" aria-hidden="true"><span></span><span class="scale-range"><span>0</span><span>{scale:,} verified tracklets</span></span></div>
    {gt_summary}
    <p class="empty filter-empty" role="status" hidden>No casualties match this filter.</p>
  </section>
  <footer class="scope">
    <p>Evaluation scope · {total:,} retained · {summary['discarded_tracklet_count']:,} discarded · {summary['unmapped_tracklet_count']:,} unmapped tracklets.</p>
    {release_note}
  </footer>
</main><script>{SCRIPT}</script></body></html>
'''
    path.write_text(html, encoding='utf-8')
    return path


def _box_coverage(percentage):
    return '—' if percentage is None else f'{percentage:.1%}'


def write_tracking_evaluation_report(path, report):
    path = Path(path)
    counts = report['counts']
    policy = report['policy']
    truth_rows = []
    for identity, row in report['ground_truth'].items():
        coverage = _box_coverage(row['annotated_box_coverage'])
        truth_rows.append(f'<tr><th scope="row">{_h(identity)}</th><td>{row["annotations"]:,}</td>'
                          f'<td>{row["matched_annotations"]:,}</td><td>{coverage}</td>'
                          f'<td>{row["verified_tracklets"]:,}</td></tr>')
    tracklet_rows = []
    for tracklet, row in report['tracklets'].items():
        identity = row['assigned_casualty_id']
        votes = row['matches_by_casualty']
        ballot = ', '.join(f'{_h(key)} ({value:,})' for key, value in sorted(votes.items()))
        tracklet_rows.append(f'<tr><th scope="row">{_h(tracklet)}</th>'
                             f'<td>{_h(identity) if identity is not None else "—"}</td>'
                             f'<td>{TRACKLET_STATUS[row["status"]]}</td><td>{row["observations"]:,}</td>'
                             f'<td>{sum(votes.values()):,}</td><td>{ballot or "—"}</td></tr>')
    release = report.get('ground_truth_release')
    release_note = f'<p>Ground-truth release · {_h(release)}</p>' if release else ''
    coverage = _box_coverage(counts['annotated_box_coverage'])
    provisional = ('<p><strong>Provisional metrics.</strong> The ground-truth annotations have not been reviewed.</p>'
                   if report.get('ground_truth_status') == 'unreviewed_annotation_export' else '')
    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tracklet evaluation</title><style>{STYLE}</style></head>
<body><main>
  <header>
    <h1>Tracklet evaluation</h1>
    <p>Frame-level matching uses IoU of at least {policy['frame_iou_threshold']:.2f} or full containment of the prediction.
      An identity is verified when at least {policy['minimum_matched_frames']} frames match and at least {policy['minimum_identity_share']:.0%} of the matches agree.</p>
    {provisional}
    <nav aria-label="Report sections"><a href="#truth">Ground-truth coverage</a><a href="#tracklets">Tracklets</a><a href="metrics.json">Metrics JSON</a></nav>
  </header>
  <dl class="metrics">
    <div class="metric"><dt>Matched annotated boxes</dt><dd>{counts['matched_gt_annotations']:,} / {counts['gt_annotations']:,}</dd></div>
    <div class="metric"><dt>Annotated box coverage</dt><dd>{coverage}</dd></div>
    <div class="metric"><dt>Verified tracklets</dt><dd>{counts['verified_tracklets']:,} / {counts['predicted_tracklets']:,}</dd></div>
    <div class="metric"><dt>Casualties with verified tracklets</dt><dd>{counts['casualties_with_verified_tracklets']:,} / {counts['annotated_casualties']:,}</dd></div>
  </dl>
  <section class="panel" id="truth" aria-labelledby="truth-title">
    <div class="panel-heading"><h2 id="truth-title">Ground-truth coverage</h2></div>
    <div class="table-wrap"><table><thead><tr><th scope="col">Casualty</th><th scope="col">Annotated boxes</th>
      <th scope="col">Matched boxes</th><th scope="col">Coverage</th><th scope="col">Verified tracklets</th>
      </tr></thead><tbody>{''.join(truth_rows)}</tbody></table></div>
  </section>
  <section class="panel" id="tracklets" aria-labelledby="tracklets-title">
    <div class="panel-heading"><div><h2 id="tracklets-title">Tracklets</h2><p>{counts['unscored_tracklets']:,} unscored</p></div></div>
    <div class="table-wrap"><table><thead><tr><th scope="col">Tracklet</th><th scope="col">Verified ID</th>
      <th scope="col">Status</th><th scope="col">Observations</th><th scope="col">Matched frames</th><th scope="col">Identity votes</th>
      </tr></thead><tbody>{''.join(tracklet_rows)}</tbody></table></div>
  </section>
  <footer class="scope">
    <p>Annotations were available on {counts['annotated_frames']:,} of {counts['indexed_frames']:,} indexed frames.</p>
    {release_note}
  </footer>
</main></body></html>
'''
    path.write_text(html, encoding='utf-8')
    return path
