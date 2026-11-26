# Video Panorama and Tracklets

Build person tracklets and a planar mosaic from a single video. Bring saved tracklet observations or generate them with the project's Qwen3-VL + SAM3 hybrid tracker. The mosaic pipeline uses the tracklet boxes to mask people, selects camera keyframes based on measured motion, reconstructs camera poses and sparse scene structure in COLMAP, then projects the original keyframes onto a fitted plane.

Inputs and output paths are arguments. Use overlapping views with a mostly static, textured background and enough camera motion for reconstruction. Coverage and geometric quality depend on the recording. Monocular reconstructions have arbitrary scale, and disconnected models have separate coordinate systems. Each stage writes a review and stops.

## Setup

Use Python 3.10 or later and put `ffmpeg` and `ffprobe` on `PATH`. FFmpeg must support `-fps_mode`. The archived hybrid inference runtime used Python 3.12 on Linux.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[sfm]'
```

COLMAP uses the [official vocabulary tree](https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin). Pass the local path with `--vocab-tree`. The stage checks its SHA-256 against the pinned digest `96ca8ec8ea60b1f73465aaf2c401fd3b3ca75cdba2d3c50d6a2f6f760f275ddc`.

## Prepare the video and person tracklets

If you have tracklets, supply one observation per line. Each row uses a one-based frame number in decoded presentation order, the frame's actual presentation timestamp in seconds, a box in unrotated source pixels, and the original tracklet ID. `confidence`, `label`, and `trajectory_id` are optional. `trajectory_id`, when supplied, preserves an upstream association without replacing `tracklet_id`.

```json
{"frame_id": 1, "timestamp_seconds": 0.0, "bbox_xywh": [120, 60, 20, 34], "tracklet_id": "track_001", "confidence": 0.91}
```

```bash
video-panorama prepare --video "$VIDEO" --tracklets "$TRACKLETS" --output "$RUN"
```

For a saved Re-ID export with `source_video_frame`, `source_video_pts_seconds`, and `bbox_xywh_pixels`, add `--tracklet-format legacy`. `--allow-trailing-tracklets` is intended for a verified prefix cut with unchanged timestamps. It counts and drops rows beyond the clip. A trim that changes the first frame or rebases timestamps requires an explicit mapping before import.

To generate tracklets from a new clip, install the tracking extra and supply complete local Qwen3-VL-8B-Instruct and SAM3 model snapshots. The archived tracker queries Qwen once per second, then propagates and updates masks in shared SAM3 sessions over independent 20-second chunks. The default device is `cuda:0`. The generic grounding prompt accepts an explicit `--prompt-file` override. See [hybrid tracking setup and provenance](docs/hybrid-tracking.md).

```bash
python -m pip install -e '.[sfm,tracking]'
video-panorama prepare --video "$VIDEO" --qwen-model "$QWEN_SNAPSHOT" \
  --sam-model "$SAM_SNAPSHOT" --output "$RUN"
```

Open `tracklets/review/review.html` inside the run. It shows exact-frame samples, box overlays, retained tracklet IDs, and import coverage. `tracklets/observations.jsonl` is the normalized observation stream and `tracklets/manifest.json` records its provenance and the frame index hash.

## Build and review the mosaic

Run one line at a time. Inspect the report printed by each stage before issuing the next approval. Preprocessing uses a fixed set of candidates and selects automatically from their measured results. An inconclusive review stops the pipeline.

```bash
video-panorama approve --run "$RUN" --stage index
video-panorama mosaic --run "$RUN" --stage preprocessing
video-panorama approve --run "$RUN" --stage preprocessing
video-panorama mosaic --run "$RUN" --stage keyframes
video-panorama approve --run "$RUN" --stage tracking
video-panorama mosaic --run "$RUN" --stage colmap --vocab-tree "$VOCAB_TREE"
video-panorama approve --run "$RUN" --stage colmap
video-panorama mosaic --run "$RUN" --stage plane
```

`keyframes` tracks camera motion and selects frames for reconstruction. Person tracklets were produced in `prepare`. `colmap` performs feature extraction and sequential plus vocabulary retrieval matching on the selected frames, then saves the sparse models and a registration review. `plane` writes a provisional mosaic and projected keyframe footprints. Each run is independent. A new input or a changed configuration should use a new output directory.

| Review | Path inside the run |
| --- | --- |
| Input and person tracklets | `tracklets/review/review.html` |
| Feature preprocessing | `reviews/preprocessing/review.html` |
| Camera keyframes | `tracking/tracking/review.html` |
| Sparse reconstruction | `sfm/colmap/review.html` |
| Plane mosaic | `projection/plane/review.html` |

The preserved keyframe explorer can be launched for a freshly generated plane with `video-mosaic-explorer`. It serves locally and accepts `--frame-field frame_id --timestamp-field timestamp_seconds --box-field bbox_xywh --id-field tracklet_id` for the normalized JSONL. Archived runs can reference their original absolute paths, which need to resolve when reopening their frozen evidence.

## Project layout

| Path | Contents |
| --- | --- |
| `thermal_mosaic/` | Video intake, tracking adapter, existing geometry pipeline, and report tools |
| `reid_pipeline/hybrid/` | Archived project Qwen detector, shared SAM3 tracker, chunk orchestration and export |
| `tests/` | Existing unit and synthetic integration checks |
| `benchmarks/` | Solver benchmarks |
| [`docs/mosaic-method.md`](docs/mosaic-method.md) | Geometry, selection rules, masks, and validation details |

Run the tests with `python -m unittest discover -s tests`. Keep datasets, model weights, vocabulary files, and generated work under an ignored folder or outside the repo.

## Localize the remaining frames

After reviewing the reconstruction, run localization against its fixed camera and 3D landmarks. A saved plane is optional for showing where the image centers project onto the map. For an archived run, supply the relocated keyframe cache and the verified original video hash. See [localization details](docs/localization.md).

```bash
video-panorama localize --run "$RUN" --sfm "$RUN/sfm/colmap" \
  --plane "$RUN/projection/plane" --output "$RUN/localization"
```

The localization review and pose file distinguish fixed keyframes, newly accepted poses, and unsupported frames.

## Review spatial tracklet groups

Use the same saved plane that was supplied during localization. The grouping stage projects each visible box center onto the map, then indexes sampled path points in a spatial grid. It measures path distance for nearby candidates and runs complete linkage separately in each connected neighborhood. Every pair of tracklets in a spatial group meets the **30-pixel mosaic cutoff**.

```bash
video-panorama group-tracklets --run "$RUN" --localization "$RUN/localization" \
  --plane "$RUN/projection/plane" --output "$RUN/tracklet-groups"
```

Open the printed `index.html` to view groups on the map and inspect original tracklet IDs and source timestamps. `groups.json` records group membership and pair distances. `projected_tracklets.jsonl` records the projected observations and breaks in the paths. Groups describe spatial proximity while retaining the original tracklet IDs. A different saved mosaic resolution changes the distance represented by 30 raster pixels.

To add images and clips to a saved group review, run `group-media` with the indexed source video still available. This step requires an FFmpeg build with the `libx264` encoder.

```bash
video-panorama group-media --run "$RUN" --groups "$RUN/tracklet-groups" \
  --output "$RUN/tracklet-groups-with-media"
```

Select a group and open **View group evidence**. The member picker shows each tracklet’s 12 fps preview clip and up to three native bounding-box crops sampled across its source interval. The group gallery shows wider source images with the boxes marked. Samples retain the source frame IDs and verified timestamps. The new review reuses the original map, paths, and group assignments.

## Verify spatial group merges with SIFT

```bash
video-panorama group-appearance --run "$RUN" --groups "$RUN/tracklet-groups-with-media" \
  --output "$RUN/tracklet-groups-with-appearance"
```

This stage considers two groups when at least one cross-group tracklet pair is within 30 mosaic pixels. It checks every farther cross-group pair against the saved casualty crops. A pair passes when at least one crop pair has reciprocal SIFT descriptor matches that agree on a geometric transform. All farther pairs must pass for the merge to proceed. Crops with too few consistent features leave the merge unverified.

The appearance review includes the original member clips and crops. Open **Pairwise distances** to see which pairs were verified using SIFT. `sift_audit.json` records the crop comparisons, the merge decisions, and the settings.

## Group projected tracklets with DBSCAN

```bash
video-panorama group-dbscan --run "$RUN" --groups "$RUN/tracklet-groups-with-media" \
  --output "$RUN/tracklet-groups-dbscan"
```

The DBSCAN step takes the median map location of each sampled tracklet path. A core tracklet has at least three tracklets, including itself, within a **30-pixel radius**. Density-connected tracklets form clusters. The review retains only cluster members and lists excluded tracklet IDs in `groups.json`. It includes the retained paths, clips, and crops when those assets were present in the input review.

For a new run, pass `--method dbscan` to `group-tracklets` to project the paths and cluster them in one command. Use `group-media` to add the clips and crops to that review.

## Evaluate groups against ground truth

```bash
video-panorama evaluate-groups --run "$RUN" --groups "$RUN/tracklet-groups-dbscan" \
  --ground-truth "$GROUND_TRUTH_JSON" --output "$RUN/evaluation/group-review"
```

Use the ground-truth export for the same footage. It contains an `annotations` array with casualty IDs, enabled flags, one-based source frame IDs, actual source timestamps, image sizes, and native `bbox_xywh_pixels`. The evaluator checks the source timeline and raster dimensions. It matches boxes one-to-one on each frame at IoU of at least 0.50 or full containment. It assigns a verified casualty ID to a tracklet when at least five matches are available and at least 80% agree on the ID.

The command writes `index.html` and `metrics.json`. The predicted-group chart uses every group member as its denominator and separates verified matches, verified different IDs, and unscored members. The ground-truth chart shows where verified tracklets ended up, including other predicted groups, discarded singletons, and unmapped paths. Casualties with no retained evidence or no assigned group are marked separately. Select a row for the tracklet breakdown.
