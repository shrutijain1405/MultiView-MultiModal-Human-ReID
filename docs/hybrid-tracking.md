# Qwen + SAM3 tracking

The source is the project's `hybrid_simple_samonly_v2_runtime.tar.gz` backup. Its SHA-256 is `7aeb0fd0590e6c1dba621eb6376f331f21575949d4e35fd641f594b17b0600c9`. The archived runner fingerprint `de6689b9208d4cad730f43b16ac019795fdab2d3c31ea3b4f6303813674569e7` matches the pilot and all three original campaign shards.

The source modules under `reid_pipeline/` preserve the archived Qwen grounding parser, detection cache, simple chunk engine, shared SAM3 session, and mask export. The archived campaign supplied cached Qwen responses from an earlier pass. A fresh run calls the same `QwenDetector` to populate its own timestamped cache, then the campaign's `SharedSamTracker` and `run_tracking` to produce tracklets. The native video adapter adds a frame-loader hook to `populate_cache` and lets the existing schedule start at a negative source PTS. The inference and association code keeps the historical 1-second sampling schedule, 20-second disjoint chunks, and no-evidence policy for malformed Qwen responses.

## Runtime and input

The original run used Linux, Python 3.12, PyTorch 2.11.0 with CUDA 13, torchvision 0.26.0, Transformers 5.6.2, and Accelerate 1.13.0. Select the PyTorch build for your hardware. Shared SAM3 checks the installed `modeling_sam3_tracker_video.py` hash because the archived object-retirement code depends on its session layout. The original memory gates require 32 GiB of available host memory before model loading and 8 GiB during inference. A measured pilot can set a different startup threshold with `--min-model-load-memory-gib`. The 8 GiB inference floor still applies.

Supply local Hugging Face snapshot directories containing config, processor files, and weights. The archived model revisions are:

| Model | Revision |
| --- | --- |
| Qwen3-VL-8B-Instruct | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| SAM3 | `3c879f39826c281e95690f02c7821c4de09afae7` |

The tracker loads the supplied snapshots in offline mode. The default prompt asks for visible people and normalized XYXY boxes from 0 to 1000. Pass a prompt file when a project has a specific labeling definition, such as treating human-shaped mannequins as people. Use one consistent prompt across videos you want to compare.

From the repository root, pass the approved [ground-robot near-IR prompt](prompts/ground-robot-near-ir.txt) as an input file.

```bash
video-panorama prepare --video "$VIDEO" --qwen-model "$QWEN_SNAPSHOT" \
  --sam-model "$SAM_SNAPSHOT" --prompt-file docs/prompts/ground-robot-near-ir.txt \
  --output "$RUN"
```

## Run outputs

`tracklets/hybrid/qwen_cache/` stores detector responses. `tracklets/hybrid/sam/` stores the archived tracklet IDs, predictions, masks, chunk records, and processed frames. The intake adapter verifies native-raster decoding against the video index and passes normalized boxes to COLMAP using `tracklets/observations.jsonl`. The manifest records the source and current implementation fingerprints, device, model paths, and result hashes.

The drone demonstration uses the saved, size-filtered tracklets through `--tracklets`. Its upstream filtering is reflected in those saved files. A fresh run exports the original hybrid tracker output for review.
