from collections import defaultdict

import numpy as np

from thermal_mosaic.map_queries import _inside
from thermal_mosaic.plane_geometry import PLANE_POLICY, _inverse_radial, image_to_plane, project_world


BOX_SAMPLE = np.asarray([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [.5, .5]])
FOOTPRINT_SAMPLE = .2 + .6 * BOX_SAMPLE


def raster_size(component):
    camera = component["camera"]
    return np.asarray((camera["width"], camera["height"]), dtype=float)


def island_points(points, component):
    shape = points.shape
    flat = points.reshape(-1, 2)
    xyw = np.column_stack((flat, np.ones(len(flat)))) @ component["transform"].T
    with np.errstate(divide="ignore", invalid="ignore"):
        return (xyw[:, :2] / xyw[:, 2:]).reshape(shape)


def camera_footprints(component):
    frames = np.asarray(sorted(component["poses"]), dtype=int)
    poses = np.asarray([component["poses"][frame] for frame in frames])
    normalized, invertible = _inverse_radial(FOOTPRINT_SAMPLE * raster_size(component), component["camera"]["params"])
    camera_rays = np.column_stack((normalized, np.ones(len(normalized))))
    rotations = poses[:, :, :3]
    rays = camera_rays @ rotations
    centers = -np.einsum("nij,ni->nj", rotations, poses[:, :, 3])
    normal = np.asarray(component["plane"]["normal"])
    denominator = rays @ normal
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = ((component["origin"] - centers) @ normal)[:, None] / denominator
        points = centers[:, None] + distance[..., None] * rays
        uv = (points - component["origin"]) @ component["basis"].T
    valid = (invertible & (distance > 0.) &
             (np.abs(denominator) > PLANE_POLICY["minimum_ray_plane_cosine"] * np.linalg.norm(rays, axis=2)))
    xy = island_points((uv - component["bounds"]) / component["spacing"], component)
    keep = valid.all(axis=1) & np.isfinite(xy).all(axis=(1, 2))
    return frames[keep], xy[keep]


def observed_boxes(components, membership, spatial_tracks, rows):
    references = defaultdict(lambda: defaultdict(list))
    track_positions = defaultdict(lambda: defaultdict(list))
    for name, component in components.items():
        for track in rows(component["tracklets"]):
            key = (component["view"], track["tracklet_id"])
            if key not in spatial_tracks or key not in membership:
                continue
            group = membership[key]
            observed = [row for row in track["observations"] if row["frame_id"] in component["poses"]]
            if not observed:
                continue
            references[name][group].extend((key[1], row) for row in observed)
            positions = island_points(np.asarray([row["map_xy"] for row in observed]), component)
            positions = positions[np.isfinite(positions).all(axis=1)]
            if len(positions):
                track_positions[component["island"], group][key].append(np.median(positions, axis=0))
    centers = {key: np.median([np.median(values, axis=0) for values in tracks.values()], axis=0)
               for key, tracks in track_positions.items()}
    return references, centers


def observed_radii(components, references, centers, geometry):
    distances = defaultdict(list)
    for name, component in components.items():
        island = component["island"]
        frames, footprints = geometry[name]
        footprint_centers = dict(zip(frames, footprints[:, 4], strict=True))
        for group, observations in references[name].items():
            center = centers.get((island, group))
            if center is None:
                continue
            observed_frames = {row["frame_id"] for _, row in observations} & footprint_centers.keys()
            distances[island].extend(float(np.linalg.norm(footprint_centers[frame] - center))
                                     for frame in sorted(observed_frames))
    islands = sorted({component["island"] for component in components.values()})
    return {island: float(np.median(distances[island])) if distances[island] else 0. for island in islands}


def source_box_on_plane(component, frame, bbox):
    box = np.asarray(bbox)
    lower = np.maximum(box[:2], 0.)
    upper = np.minimum(box[:2] + box[2:], raster_size(component))
    if (upper <= lower).any():
        return None
    xy = lower + BOX_SAMPLE * (upper - lower)
    uv, valid = image_to_plane(xy, component["plane"], component["camera"], component["poses"][frame])
    if not valid.all():
        return None
    return component["origin"] + uv @ component["basis"]


def transferred_box(component, frame, world_points, min_visible):
    xy, valid = project_world(world_points, component["camera"], component["poses"][frame])
    size = raster_size(component)
    if not valid.all() or not _inside(xy[4:5], *size)[0]:
        return None
    lower, upper = xy[:4].min(axis=0), xy[:4].max(axis=0)
    clipped_lower = np.maximum(lower, 0.)
    span, clipped_span = upper - lower, np.minimum(upper, size) - clipped_lower
    if (clipped_span < 1.).any() or float(np.prod(clipped_span) / np.prod(span)) < min_visible:
        return None
    return np.concatenate((clipped_lower, clipped_span)).tolist(), xy[:4].tolist()


def reference_rows(name, component, groups, centers, existing, radius, max_gap, min_visible, geometry):
    frames, footprints = geometry
    frame_index = {frame: idx for idx, frame in enumerate(frames)}
    timestamps = component["timestamps"]
    for group, observations in sorted(groups.items()):
        center = centers.get((component["island"], group))
        if center is None:
            continue
        center_distances = np.linalg.norm(footprints[:, 4] - center, axis=1)
        targets = [idx for idx in np.flatnonzero(center_distances <= radius)
                   if group not in existing.get((component["view"], frames[idx]), ())]
        if not targets:
            continue
        references = [(track, obs) for track, obs in observations if obs["frame_id"] in frame_index]
        if not references:
            continue
        reference_frames = np.asarray([obs["frame_id"] for _, obs in references])
        reference_tracks = np.asarray([track for track, _ in references])
        supporting_tracklets = len(set(reference_tracks))
        source_footprints = footprints[[frame_index[frame] for frame in reference_frames]]
        source_times = np.asarray([timestamps[frame] for frame in reference_frames])
        world_cache = {}
        for idx in targets:
            frame = int(frames[idx])
            elapsed = np.abs(source_times - timestamps[frame])
            frame_distance = np.sqrt(np.mean(np.sum((source_footprints - footprints[idx]) ** 2, axis=2), axis=1))
            choices = np.lexsort((reference_tracks, reference_frames, elapsed, frame_distance))
            for chosen in choices:
                if max_gap is not None and elapsed[chosen] > max_gap:
                    continue
                track, observation = references[chosen]
                source_frame = observation["frame_id"]
                if chosen not in world_cache:
                    world_cache[chosen] = source_box_on_plane(component, source_frame, observation["bbox_xywh"])
                source_points = world_cache[chosen]
                if source_points is None:
                    continue
                transferred = transferred_box(component, frame, source_points, min_visible)
                if transferred is None:
                    continue
                box, projected_corners = transferred
                yield {
                    "view": component["view"], "frame_id": frame, "timestamp_seconds": timestamps[frame],
                    "component": name, "island": component["island"], "group_id": group,
                    "bbox_xywh": box, "method": "warped_reference", "seed_source_component": name,
                    "supporting_tracklets": supporting_tracklets, "anchor_frames": [source_frame],
                    "reference_frame_id": source_frame, "reference_tracklet_id": track,
                    "reference_timestamp_seconds": timestamps[source_frame],
                    "reference_bbox_xywh": observation["bbox_xywh"], "warped_reference_corners_xy": projected_corners,
                    "reference_footprint_distance_map_px": float(frame_distance[chosen]),
                    "group_center_map_distance_px": float(center_distances[idx]),
                    "reference_temporal_gap_seconds": float(elapsed[chosen]),
                }
                break
