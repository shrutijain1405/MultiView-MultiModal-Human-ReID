# Thermal Video Mosaic and Tracklet Re-ID

Generate person tracklets with Qwen3-VL and SAM3, reconstruct a COLMAP mosaic, localize the video frames, and group tracklets by their positions on the mosaic with DBSCAN. When ground truth is available, use Hungarian matching to evaluate each group's assigned casualty, missed casualties, and splits.

## Datasets

The drone thermal clip and ground-robot near-IR video each come with annotations in the shared evaluator format. See [Dataset setup](datasets/README.md) to fetch the Git LFS objects and assemble the drone clip, and the [project handoff](docs/handoff.md) for the drone results and artifact locations.

## Setup

Use Python 3.10 or later and FFmpeg with `-fps_mode` support. Install the COLMAP and tracking dependencies for a fresh run. Use `.[sfm]` when importing saved hybrid tracklets.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[sfm,tracking]'
```

Download the pinned [COLMAP vocabulary tree](https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin) and set `VOCAB_TREE` to its local path. The COLMAP stage verifies the file hash. Local snapshots for Qwen3-VL-8B-Instruct and SAM3 are described in [Hybrid tracking setup](docs/hybrid-tracking.md).

## 1. Prepare the video and tracklets

```bash
video-panorama prepare --video "$VIDEO" --qwen-model "$QWEN_SNAPSHOT" \
  --sam-model "$SAM_SNAPSHOT" --output "$RUN"
```

The hybrid tracker queries Qwen at one-second intervals and follows the detections with shared SAM3 sessions in disjoint 20-second chunks. Open `tracklets/review/review.html` to inspect exact-frame samples and retained IDs. The normalized observations are saved as `tracklets/observations.jsonl`.

The drone demonstration uses saved hybrid tracklets. To reuse a normalized export, replace the model arguments with `--tracklets "$TRACKLETS"`. Each JSONL row has a one-based presentation frame ID, its actual timestamp, a box in unrotated source pixels, and the original tracklet ID.

```json
{"frame_id": 1, "timestamp_seconds": 0.0, "bbox_xywh": [120, 60, 20, 34], "tracklet_id": "track_001"}
```

For saved hybrid exports with `source_video_frame`, `source_video_pts_seconds`, and `bbox_xywh_pixels`, add `--tracklet-format legacy`. Use `--allow-trailing-tracklets` for a verified prefix clip with the original frame numbering and timestamps.

With ground truth, run `video-panorama evaluate-tracklets --run "$RUN" --ground-truth "$GROUND_TRUTH_JSON" --output "$RUN/evaluation/tracklets"` before mapping. The report shows annotated box coverage and verified identities using the same frame matching rules as group evaluation.

## 2. Build the COLMAP mosaic

Run one command at a time and review the printed output before approving the next stage.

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

The geometry stages mask predicted people, select keyframes from measured camera motion, reconstruct poses and landmarks in COLMAP, and blend the original keyframes on a fitted plane. The map uses relative coordinates and scale. See [Mosaic geometry and provenance](docs/mosaic-method.md).

Use `--exclude-static-box LEFT TOP WIDTH HEIGHT` on the preprocessing stage to mask a fixed overlay in native pixels. Use `--camera-calibration PATH` on the COLMAP stage to hold known intrinsics fixed. Supply a JSON object with `model` set to `SIMPLE_RADIAL`, the native `width` and `height`, and `params` as `[f, cx, cy, k]` in COLMAP’s pixel convention, where the first pixel center is `(0.5, 0.5)`.

## 3. Localize the video frames

```bash
video-panorama localize --run "$RUN" --sfm "$RUN/sfm/colmap" \
  --plane "$RUN/projection/plane" --output "$RUN/localization"
```

Localization attempts a pose for every indexed frame against the fixed COLMAP model. The pose file records each frame as fixed, accepted, or rejected. See [Frame localization and archived inputs](docs/localization.md).

## 4. Group projected tracklets

```bash
video-panorama group-tracklets --run "$RUN" --localization "$RUN/localization" \
  --plane "$RUN/projection/plane" --output "$RUN/tracklet-groups"
```

DBSCAN uses the median map position of each sampled tracklet path. A core position needs at least three tracklets, including itself, within 30 mosaic pixels. Tracklets outside the resulting clusters are discarded from the review. `groups.json` records the retained IDs, unmapped tracklets, and discarded singletons.

Open the printed `index.html` to inspect the groups on the map. To add member clips and image crops, run `group-media` with an FFmpeg build that includes `libx264`. To reuse saved projected paths, call `group-dbscan` with the previous review directory instead of projecting the paths again.

```bash
video-panorama group-media --run "$RUN" --groups "$RUN/tracklet-groups" \
  --output "$RUN/tracklet-groups-with-media"
```

## 5. Evaluate the groups

```bash
video-panorama evaluate-groups --run "$RUN" --groups "$RUN/tracklet-groups" \
  --ground-truth "$GROUND_TRUTH_JSON" --output "$RUN/evaluation/group-review"
```

The ground-truth export for the same footage provides an `annotations` array with casualty IDs, enabled flags, one-based source frame IDs, source timestamps, image sizes, and native `bbox_xywh_pixels`. The evaluator checks timeline and raster alignment. It matches boxes one-to-one per frame using IoU of at least 0.50 or full containment of the prediction. A tracklet receives a verified casualty ID after at least five frame matches with at least 80% agreement on the ID.

Hungarian matching assigns predicted groups to ground-truth casualties one-to-one, maximizing the number of verified tracklets that agree. The report divides each group's confirmed matches by its **full membership** and shows verified different IDs and unscored tracklets separately. The ground-truth chart shows verified tracklets in each predicted group and flags missed assignments, splits, discarded singletons, and unmapped tracks. Open `index.html` for the charts and `metrics.json` for the counts.

## Development

Run the checks with `python -m unittest discover -s tests`. Keep model weights, the vocabulary tree, generated runs, and other input data outside tracked files.
