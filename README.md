# UAV person tracking and re-identification

The objective is to re-identify the same people across two UAV videos captured from different views and sensors. The current workflow is designed for downward-looking thermal footage with shared ground coverage. It links detections to common identity groups and uses image-derived map coordinates.

![UAV person Re-ID workflow showing per-view tracking and mapping, map merging, spatial grouping, visual recovery, cross-map grouping, and box backfill](docs/uav-reid-workflow.svg)

## How the pipeline works

- **Track people in each view.** Qwen detects people in sampled frames. The Segment Anything video tracker propagates those detections through the footage to form tracklets. Size filtering removes box outliers before the tracklets go to mapping.
- **Score tracklet confidence.** Qwen sees padded crops sampled across each tracklet and estimates how likely they are to show a person from its yes and no answer scores. The pipeline saves this confidence for appearance matching and passes all size-filtered tracklets to mapping.
- **Build per-view maps.** Mask people, select keyframes, and use COLMAP to match static features and estimate camera poses. Fit ground planes to the reconstructions, render mosaics, and localize additional frames where the geometry supports a pose.
- **Merge overlapping maps.** Match features across component mosaics and validate overlap using held-out correspondences. Warp aligned components into a shared map with homographies. Usable components without validated alignment keep their own map coordinates.
- **Group tracklets by location.** Project observed box centers onto the ground plane and summarize each tracklet by its median map position. Run DBSCAN separately in each map coordinate system. Keep unprojected tracklets available for visual recovery.
- **Recover unprojected tracklets by appearance.** Encode tight thermal crops with frozen AnyThermal, then average and normalize their embeddings. Represent each spatial group by its highest-confidence tracklet. Match eligible unprojected tracklets above the confidence cutoff to the group with the highest cosine similarity.
- **Link identity groups across maps.** Refresh the group representatives after visual recovery. Compare groups on standalone maps to groups on the main map and merge a best match when its cosine similarity passes the cutoff.
- **Backfill missing observations.** Find localized frames near the group's mapped location where a box is missing. Choose an observed box from the same group and reconstruction component by comparing camera footprints. Project the reference box through the ground plane into the target frame and record its group ID and source frame.

## Quick start

### Set up the environment

Use Linux with Python 3.12, FFmpeg with `-fps_mode` support, and FFprobe. For fresh tracking and confidence scoring, use a CUDA-capable GPU and install the pinned PyTorch build compatible with your runtime. See the [tracking environment and model requirements](docs/hybrid-tracking.md).

The clone command skips the bundled video downloads. If you need the bundled videos, install Git LFS and follow the [dataset guide](datasets/README.md).

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/shrutijain1405/MultiView-MultiModal-Human-ReID.git
cd MultiView-MultiModal-Human-ReID

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[sfm,tracking]'
```

### Download the model snapshots

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) to download the pinned snapshots. Request access to [SAM3](https://huggingface.co/facebook/sam3) and sign in with `hf auth login` before downloading its weights. The commands set the paths used by the run commands.

```bash
QWEN="$(hf download Qwen/Qwen3-VL-8B-Instruct \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --quiet)"
SAM="$(hf download facebook/sam3 \
  --revision 3c879f39826c281e95690f02c7821c4de09afae7 --exclude sam3.pt --quiet)"
ANYTHERMAL="$(hf download theairlabcmu/AnyThermal \
  config.json preprocessor_config.json model.safetensors \
  --revision 76742480d895aa78754a705e3a798e565eb9ae14 --quiet)"

VOCAB="$PWD/weights/colmap/vocab_tree_faiss_flickr100K_words256K.bin"
curl --fail --location --create-dirs --output "$VOCAB" \
  https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin
```

If you already have the weights, set these variables to their local paths. Keep the Qwen snapshot's revision directory name because the scorer checks it. AnyThermal inference runs on CPU by default. If its dependencies are in a separate environment, pass that environment's Python path via `--encoder-python` to `uav-reid`.

### Run tracking, mapping, and Re-ID

Replace the video paths with your own files. Run from the repository root and choose unused output directories. Keep the videos inside the workspace if you want the review to link to the source footage.

```bash
VIDEO_A="$PWD/data/view-a.mp4"
VIDEO_B="$PWD/data/view-b.mp4"

uav-reid-prepare \
  --video-a "$VIDEO_A" --video-b "$VIDEO_B" \
  --qwen-model "$QWEN" --sam-model "$SAM" \
  --vocab-tree "$VOCAB" --output runs/prepared

uav-reid \
  --mapped-views runs/prepared \
  --scores runs/prepared/scorer/scores.jsonl \
  --anythermal "$ANYTHERMAL" --output runs/stitched
```

You can reuse canonical size-filtered observations with `--tracklets-a` and `--tracklets-b` on `uav-reid-prepare`. To reuse confidence scores, pass `--scores` and keep its `summary.json` next to it. The saved observations and scores must match the source videos and crop provenance.

## Review the results

From the repository root, run `python -m http.server --bind 127.0.0.1 8000` and open the [interactive map review](http://127.0.0.1:8000/runs/stitched/comparison/index.html).

| Output under `runs/stitched/` | Contents |
| --- | --- |
| `registration/registration.json` | Map coordinates and component transforms. Rendered mosaics are in the same directory. |
| `comparison/index.html` | Projected tracklets and spatial groups. |
| `visual-grouping/final-groups.json` | Final Re-ID membership, visual matches, and unassigned tracklets. |
| `visual-grouping/comparison.json` | Appearance match evidence and tracklet grouping scores when labels are supplied. |
| `visual-grouping/geometric-fill-reference-auto/boxes.jsonl` | Backfilled boxes with group IDs and source-frame provenance. |

Ground truth is optional. For grouping metrics, pass `--ground-truth-a` and `--ground-truth-b` to `uav-reid-prepare`. Then pass the resulting `size-filtered/view-a/evaluation/tracklets/metrics.json` and `size-filtered/view-b/evaluation/tracklets/metrics.json` files under the prepared directory as `--view-a-labels` and `--view-b-labels` to `uav-reid`. For box metrics on annotated, localized frames, pass `--evaluation-dataset` pointing to a directory containing each view's `ground_truth.json` under `view-a/` and `view-b/`. The pipeline writes `evaluation.json` next to the backfilled boxes.

See the [mapping method](docs/mosaic-method.md) and [frame localization guide](docs/localization.md) for implementation details. The [benchmark handoff](docs/handoff.md) documents the inputs used for the poster results. Run the repository checks with `python -m unittest discover -s tests`.
