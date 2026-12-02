import argparse
from collections import Counter
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np

from .map_geometry import project, transform_matrix
from .metrics import load_json, load_labels, read_retained, sha256
from .group_data import component_candidates, metrics_for, review_group, write_json
from thermal_mosaic.tracklet_dbscan import DBSCAN_MIN_SAMPLES, DBSCAN_RADIUS_PX, _sample_path, group_tracklets_dbscan


def registered_transforms(registration):
    components = registration["components"]
    transforms = {}
    for island_id, island in registration["islands"].items():
        members = island["components"]
        if island["reference_component"] not in members:
            raise ValueError(f"Map {island_id} has no reference component.")
        for component_id in members:
            component = components[component_id]
            if component_id in transforms or component["coordinate_group"] != island_id:
                raise ValueError(f"Invalid map assignment for component {component_id}.")
            transforms[component_id] = transform_matrix(component, ("to_island_map_pixels",))
    usable = {name for name, component in components.items() if component["status"] != "unsupported_plane"}
    if transforms.keys() != usable:
        raise ValueError("Every component with a usable ground plane must occur on one registered or standalone map.")
    return transforms


def assign_projections(candidates, components, reference_component, transforms):
    best = {}
    for component_id, rows in candidates.items():
        for tracklet_id, row in rows.items():
            key = (components[component_id]["view"], tracklet_id)
            rank = (-row["projected_observations"], component_id != reference_component, component_id)
            if key not in best or rank < best[key][0]:
                best[key] = (rank, component_id)

    projected = {component_id: {} for component_id in candidates}
    assignments = {}
    for key, (_, component_id) in sorted(best.items()):
        row = candidates[component_id][key[1]]
        points = project([observation["map_xy"] for observation in row["observations"]], transforms[component_id])
        observations = [dict(observation, map_xy=point.tolist()) for observation, point in
                        zip(row["observations"], points, strict=True)]
        projected[component_id][key[1]] = dict(row, observations=observations,
                                             median_map_xy=np.median(_sample_path(observations), axis=0).tolist())
        assignments[key] = component_id
    return assignments, projected


def map_groups(island_id, island, assignments, projected):
    keys = {f"{key[0]}:{key[1]}": key
            for key, component in assignments.items() if component in island["components"]}
    rows = [dict(projected[assignments[key]][key[1]], tracklet_id=track_id) for track_id, key in keys.items()]
    clusters = group_tracklets_dbscan(rows)
    groups = {f"{island_id}:{cluster['group_id']}": [keys[track_id] for track_id in cluster["tracklet_ids"]]
              for cluster in clusters["groups"]}
    noise = [keys[track_id] for track_id in clusters["discarded_tracklet_ids"]]
    if clusters["unmapped_tracklet_ids"] or sum(map(len, groups.values())) + len(noise) != len(keys):
        raise ValueError(f"Database clustering did not account for every tracklet on {island_id}.")
    return groups, noise, keys.values()


def arguments_by_view(rows):
    result = {view: Path(path).resolve(strict=True) for view, path in rows}
    if len(rows) != len(result):
        raise ValueError("Each view can be supplied only once for each input type.")
    return result


def build(args):
    registration = load_json(args.registration)
    components = registration["components"]
    source_views = arguments_by_view(args.view)
    label_paths = arguments_by_view(args.labels)
    video_paths = arguments_by_view(args.video)
    if {component["view"] for component in components.values()} != source_views.keys():
        raise ValueError("Retained observations must cover exactly the views in the registration.")
    if label_paths and label_paths.keys() != source_views.keys():
        raise ValueError("Supply evaluation labels for every view or omit them.")
    retained = {(view, track_id) for view, path in source_views.items() for _, track_id in read_retained(view, path)}
    labels = {key: label for view, path in label_paths.items() for key, label in load_labels(view, path).items()}
    if labels and not retained <= labels.keys():
        raise ValueError("Some retained tracklets are missing from the evaluation cohort.")
    transforms = registered_transforms(registration)
    reference = registration["reference_component"]
    if reference not in registration["islands"]:
        raise ValueError("The reference component must be the anchor of a registered map.")
    candidates = component_candidates(args.candidate_root, components, retained)
    assigned, projected = assign_projections(candidates, components, reference, transforms)
    unprojected = sorted(retained - assigned.keys())

    def asset_url(path):
        return "/" + quote(path.resolve(strict=True).relative_to(args.workspace).as_posix(), safe="/")

    video_urls = {view: asset_url(path) for view, path in video_paths.items()}
    identity = {name: np.eye(3) for name in transforms}
    groups, sources, noise, maps = {}, [], [], []
    for island_id, island in sorted(registration["islands"].items()):
        found, left_out, keys = map_groups(island_id, island, assigned, projected)
        groups.update(found)
        noise.extend(left_out)
        sources.extend(dict(id=group_id, island=island_id, tracklets=tracks,
                            components=sorted({assigned[key] for key in tracks}),
                            views=sorted({key[0] for key in tracks})) for group_id, tracks in found.items())
        visual = [review_group(group, tracks, assigned, projected, labels if labels else dict.fromkeys(tracks),
                               identity, video_urls) for group, tracks in found.items()]
        if left_out:
            visual.append(review_group(f"{island_id}:noise", left_out, assigned, projected,
                                       labels if labels else dict.fromkeys(left_out), identity, video_urls, noise=True))
        map_scores = (metrics_for(found, {key: labels[key] for key in keys}, len(keys),
                                  "Verified tracklets projected on this map") if labels else
                      dict(groups=len(found), grouped_tracklets=sum(map(len, found.values())),
                           projected_tracklets=len(keys)))
        maps.append(dict(id=island_id, label=f"{island_id} · {'main map' if island_id == reference else 'separate map'}",
                         main=island_id == reference, **island["canvas"], components=island["components"],
                         image_url=asset_url(args.registration.parent / island["mosaic"]),
                         dbscan_noise_tracklets=len(left_out), metrics=map_scores, groups=visual))

    scope = "All verified input tracklets before the confidence filter."
    stats = dict(retained_tracklets=len(retained), projected_tracklets=len(assigned),
                 unprojected_tracklets=len(unprojected), dbscan_noise_tracklets=len(noise),
                 candidate_projections=sum(map(len, candidates.values())),
                 projected_in_multiple_components=sum(count > 1 for count in Counter(
                     (components[name]["view"], tracklet_id) for name, rows in candidates.items()
                     for tracklet_id in rows).values()))
    metrics = (metrics_for(groups, labels, len(assigned), scope) if labels else
               dict(groups=len(groups), grouped_tracklets=sum(map(len, groups.values()))))
    metrics.update(multi_component_groups=sum(len(row["components"]) > 1 for row in sources),
                   cross_view_groups=sum(len(row["views"]) > 1 for row in sources))
    policy = dict(order="Stitch map components before clustering individual tracklets on each resulting map.",
                  component_assignment="Use the most projected observations, then the reference component and component ID.",
                  dbscan=dict(radius_px=DBSCAN_RADIUS_PX, min_samples=DBSCAN_MIN_SAMPLES,
                              coordinates="Resulting map pixels", noise="leave ungrouped"),
                  appearance_query_scope="unprojected")
    summary = dict(mode="stitch-first-dbscan", after=dict(label="DBSCAN on stitched and standalone maps", metrics=metrics),
                   policy=policy, counts=stats, registration_status=registration["status"],
                   islands=[{key: value for key, value in item.items() if key != "groups"} for item in maps])
    sources_path = {"registration_sha256": sha256(args.registration),
                    "retained_observations_sha256": {view: sha256(path) for view, path in source_views.items()}}
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".registered-tracklets-") as temporary:
        pending = Path(temporary) / "comparison"
        pending.mkdir()
        write_json(pending / "groups.json", dict(
            mode=summary["mode"], appearance_query_scope=policy["appearance_query_scope"], main_island=reference,
            after=groups, final_group_sources=sources, unprojected_tracklets=unprojected,
            dbscan_noise_tracklets=sorted(noise),
            component_assignments=[dict(view=key[0], tracklet_id=key[1], component=component,
                                        island=components[component]["coordinate_group"])
                                   for key, component in assigned.items()],
            provenance=sources_path))
        write_json(pending / "metrics.json", summary)
        write_json(pending / "review-data.json", dict(summary, islands=maps, registration_url=asset_url(args.registration),
                   metric_note=(scope + " Tracklets without a verified identity count against precision." if labels else None)),
                   compact=True)
        for filename in ("index.html", "review.css", "review.js"):
            copyfile(Path(__file__).with_name("component_clustering_review") / filename, pending / filename)
        pending.rename(output)
    print(json.dumps(dict(after=metrics, counts=stats), indent=2))


def main():
    parser = argparse.ArgumentParser(description="Run DBSCAN on tracklets after stitching map components.")
    for name in ("workspace", "candidate-root", "registration", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--view", action="append", nargs=2, metavar=("VIEW", "OBSERVATIONS"), required=True)
    parser.add_argument("--labels", action="append", nargs=2, metavar=("VIEW", "METRICS"), default=[])
    parser.add_argument("--video", action="append", nargs=2, metavar=("VIEW", "PATH"), default=[])
    args = parser.parse_args()
    args.workspace = args.workspace.resolve(strict=True)
    build(args)


if __name__ == "__main__":
    main()
