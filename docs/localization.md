# Localizing frames against a saved COLMAP model

This stage reads the exact indexed video and a completed reconstruction. It keeps the camera intrinsics, saved keyframe poses, and 3D landmarks fixed. The default reference is the sparse model with the most registered keyframes, with lower model ID breaking ties. Each model has its own coordinate system.

```text
verify video timeline, saved inputs, and model
for each frame in presentation order:
    if the frame already has a pose in the reference model:
        record the original pose
    otherwise:
        find the closest earlier and later registered frames in the time window
        replay the approved preprocessing and masks
        transfer each anchor's observed 3D landmark pixels by forward and backward optical flow
        discard inconsistent matches and repeated votes for the same 3D landmark
        fit a pose from the remaining 2D–3D correspondences with fixed intrinsics
        try SIFT landmark matches if the flow fit fails and descriptors are available
        retain the pose only if its evidence meets the recorded checks
```

The default temporal search uses the original keyframe selection's 3-second interval. The forward/backward flow discrepancy must pass a resolution-normalized gate, and both rasters retain the approved exclusions. The SIFT fallback matches against the archived descriptors in the same time-bounded anchors. Each pose needs at least 15 verified landmark matches, an inlier fraction of at least one-half, positive depth, enough spread in the image, and low reprojection error. Exact thresholds and the fixed model references are recorded in `policy.json`. Unreliable frames have null transforms and a reason. A successful fit in a monocular model provides a pose in the model's relative coordinates.

The held-out diagnostic tries the same procedure on up to 48 time-spanning keyframes, excluding the query itself from the anchor list. It compares the result with the saved pose. The original 3D model includes evidence from those views, so this check measures agreement with the reconstruction. Scene depth, motion blur, and repeated texture can still produce pose errors on other frames.

The video is decoded in one pass. `--threads` selects a CPU worker count and leaves the numerical policy fixed. Worker processes handle each frame independently and the writer publishes them in source order. `policy.json` records the implementation and reference hashes that are rechecked before publication.

## Resuming from an archived reconstruction

For a freshly run pipeline, `--sfm` supplies the original run and native-cache paths through its policy. For a relocated run, pass `--reference-run`, `--native-cache`, and the `--video-sha256` recorded for the same video in the original backup manifest. The stage verifies the live video against that hash and checks the full frame index. `--plane` is optional. When supplied, the stage checks the plane's input evidence against the chosen model.

```bash
video-panorama localize --run "$RUN" --sfm "$SAVED_SFM" \
  --reference-run "$SAVED_RUN" --native-cache "$SAVED_KEYFRAMES" \
  --plane "$SAVED_PLANE" --video-sha256 "$ORIGINAL_VIDEO_SHA256" \
  --output "$RUN/localization"
```

## Outputs

`poses.jsonl` is ordered by one-based source frame ID. Rows include actual presentation timestamps, a model ID, and a status of `fixed`, `accepted`, or `rejected`. An accepted or fixed transform uses `camera_point = rotation @ world_point + translation`. When a plane is available, `map_xy` is the map pixel coordinate where the image center ray intersects that plane. `review.html` shows pose coverage, sample matches, and the held-out check. The stage rechecks the saved reference hashes and validates every decoded timestamp before publishing the pose file.
