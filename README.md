# Two-view thermal UAV tracking and Re-ID

Build a separate COLMAP mosaic from each downward-looking thermal video. Register overlapping components, group trajectories in the resulting maps, recover identities visually, and transfer observed boxes into missing localized frames. Maps use relative image-derived coordinates.

The poster has an overview and eight enlarged module panels in the [editable diagrams.net file](docs/pipeline-diagram.drawio) and the [vector PDF](docs/pipeline-poster.pdf). The [pipeline summary](docs/pipeline-summary.pdf) describes each module's inputs and outputs. See the [benchmark handoff](docs/handoff.md) for the measured two-view result.

| Module | Consumes | Produces |
|---|---|---|
| Tracker | Indexed thermal video | Size-filtered Qwen3-VL and SAM3 trajectories |
| Trajectory confidence | Three padded crops per trajectory | Saved Qwen YES vs NO confidence for visual grouping |
| Per-view map stitching | Thermal frames and masks from all size-filtered tracklets | COLMAP components, plane mosaics and frame poses |
| Map merging | Rendered components from both views | Validated homographies and one common coordinate system per resulting map |
| Spatial grouping | Projected trajectories in each resulting map | 30-map-pixel DBSCAN clusters, projected noise and unprojected trajectories |
| Visual grouping · unmapped | Unprojected trajectories and the spatial gallery | One best AnyThermal group per unmapped trajectory with confidence strictly >0.70 |
| Visual grouping · standalone | Standalone and main map groups | Accepted standalone-to-main merges at cosine ≥0.85 |
| Backfill | Final identities, observed boxes and registered frames | Warped reference boxes for missing group observations |

Every size-filtered trajectory goes to mapping. Qwen scores select group representatives and determine which unmapped trajectories qualify for forced visual matching.

## Install and prepare models

Use Python 3.10 or later. Install FFmpeg with `-fps_mode` support, a compatible CUDA runtime for Qwen and SAM3, and the pinned PyCOLMAP dependency.

```bash
python -m pip install -e '.[sfm,tracking]'
```

See [model setup](docs/hybrid-tracking.md) for Qwen3-VL-8B-Instruct and SAM3. Download the [pinned COLMAP vocabulary tree](https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin) and the [AnyThermal checkpoint](https://huggingface.co/theairlabcmu/AnyThermal) at revision `76742480d895aa78754a705e3a798e565eb9ae14`. Supply local model directories. The visual stage can use a separate Python environment with PyTorch, torchvision and Transformers via `--encoder-python`.

## Run on two videos

Set `VIDEO_A`, `VIDEO_B`, `QWEN`, `SAM`, `VOCAB`, and `ANYTHERMAL` to the corresponding local paths. The following commands use two new output directories.

```bash
uav-reid-prepare \
  --video-a "$VIDEO_A" --video-b "$VIDEO_B" \
  --qwen-model "$QWEN" --sam-model "$SAM" \
  --vocab-tree "$VOCAB" --output runs/prepared

uav-reid --mapped-views runs/prepared --scores runs/prepared/scorer/scores.jsonl \
  --anythermal "$ANYTHERMAL" --output runs/stitched
```

For reproducibility, `uav-reid-prepare` accepts `--tracklets-a` and `--tracklets-b` for saved, size-filtered canonical observation JSONL files, and `--scores` for saved Qwen scores and their adjacent `summary.json`. These inputs are verified against the prepared frames and scoring crops. The original [dataset package](datasets/README.md) remains available through Git LFS.

Optional `--ground-truth-a` and `--ground-truth-b` on the prepare command write verified tracklet labels. To evaluate Re-ID, pass the resulting `size-filtered/view-{a,b}/evaluation/tracklets/metrics.json` files as `--view-a-labels` and `--view-b-labels` to `uav-reid`. Use `--evaluation-dataset` with matching `view-a/ground_truth.json` and `view-b/ground_truth.json` to evaluate boxes on annotated, localized frames.

## Output

- `registration/registration.json` and its mosaics describe the final map coordinates.
- `comparison/index.html` shows spatial groups, including their projected trajectories. Serve the workspace over HTTP to load assets.
- `visual-grouping/final-groups.json` gives final membership, forced assignments and unmatched singletons.
- `visual-grouping/comparison.json` records assignment evidence and B³ scores when labels are supplied.
- `visual-grouping/geometric-fill-reference-auto/boxes.jsonl` records backfilled boxes and their source frames. `evaluation.json` reports before and after box metrics when ground truth is supplied.

Use `python -m unittest discover -s tests` to run the repository checks.
