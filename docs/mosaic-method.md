# COLMAP mosaic method

The mapping stages use a single video and the native-raster boxes produced by the hybrid tracker. The [run sequence](../README.md) describes the approval checkpoints. Each stage records the source identity, policy, and hashes of the inputs it uses.

## Frame identity and masking

FFprobe supplies presentation-order frame IDs, actual timestamps, and encoded raster dimensions. The pipeline uses these timestamps throughout decoding, tracking, and evaluation. The source pixel convention is the unrotated encoded raster.

The preprocessing review compares a fixed set of contrast treatments on time-sampled pairs. The automatic selection uses geometric match pass counts on ordinary pairs. A separate timestamp-gap sample helps inspect timing discontinuities. If the evidence is inconclusive, the approval stays pending.

Approved mask recipes exclude tracklet boxes and image borders from feature selection. Geometry runs on the prepared matching copies. The renderer samples original image colors. Detections, masks, and frame identities remain linked through run manifests.

## Camera keyframes and reconstruction

The camera-motion stage tracks sparse features with forward and backward optical flow and uses direct feature matching when needed. It selects keyframes from elapsed time, overlap, displacement, and rotation. It verifies each new link directly and can subdivide an interval when a proposed link fails. Failed links can leave separate temporal segments.

The COLMAP stage exports every approved keyframe at native resolution with its approved mask. It extracts SIFT features, matches up to ten sequential neighbors, and runs vocabulary retrieval every ten images with up to fifty candidates per query. The incremental mapper verifies correspondences, registers cameras, triangulates sparse landmarks, and refines the model with bundle adjustment.

Cameras use `SIMPLE_RADIAL` intrinsics with a shared calibration per raster size. The calibration starts from a focal-length heuristic. Models from disconnected parts of the flight have separate coordinate systems. Inspect the SfM review for registration coverage and fitted geometry before approving the plane stage.

## Plane and map pixels

The plane stage fits a spatially balanced support plane to the reconstructed landmarks. For a camera center `C` and an undistorted world ray direction `r`, the ray meets the plane `n · X + d = 0` at

```text
lambda = -(n · C + d) / (n · r)
X = C + lambda * r
```

Intersections require finite coordinates and positive depth. The renderer projects the original keyframe rasters onto that surface using the saved camera model. Its raster bounds and relative units per pixel are recorded in `render.json`. The base mosaic chooses a supported source image per pixel and records the contributing source frame. The plane preview includes overlap views for judging local agreement.

## Video coverage and tracklet projection

[Localization](localization.md) attempts a pose for each indexed frame against the fixed reconstruction. Rejected frames retain a failure reason. To group tracks, the pipeline projects each supported detection center onto the same fitted plane and uses the resulting map coordinates. The reported map distances use the saved raster's pixel scale.

The optional `video-mosaic-explorer` displays the saved plane and its registered keyframes. Use the DBSCAN review for projected tracklet paths, assigned group IDs, and member clips.

## Review files

| Stage | Review inside the run |
| --- | --- |
| Video and person tracklets | `tracklets/review/review.html` |
| Contrast selection and masks | `reviews/preprocessing/review.html` |
| Camera keyframes | `tracking/tracking/review.html` |
| COLMAP model | `sfm/colmap/review.html` |
| Plane projection | `projection/plane/review.html` |
| Frame localization | `localization/review.html` |
| DBSCAN groups | `tracklet-groups/index.html` |
| Group evaluation | `evaluation/group-review/index.html` |
