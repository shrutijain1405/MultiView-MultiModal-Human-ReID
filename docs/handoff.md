# Thermal mosaic and tracklet Re-ID handoff

## Project goal and status

The project aims to track and re-identify casualties across two viewpoints and infrared modalities. The downward-looking drone camera captures thermal infrared (IR), and the front-facing ground robot camera captures near-infrared (near-IR). The goal is to follow each casualty within each video, reconnect fragmented tracklets, and recognize the same casualty across the drone and robot views under one identity. Each identity should link back to the source frames and, where geometry supports it, to its location on the map.

| Scope | Current status |
| --- | --- |
| Within the drone video | The pipeline has been run end to end using saved Qwen3-VL + SAM3 tracklets. The COLMAP mosaic, frame localization, projected-tracklet viewer, DBSCAN grouping, and evaluation against accepted drone ground truth are available. See [Completed drone run](#completed-drone-run). |
| Within the ground-robot video | The full video and converted annotations are packaged. Frame alignment and annotation format are verified. The production robot tracking, BEV reconstruction, frame localization, grouping, and evaluation are pending. |
| Across the drone and robot views | Cross-view, cross-modal matching and its evaluation are pending. The two annotation releases share 14 label values that can be used as candidates for verifying cross-view identities. The drone results below measure Re-ID within the drone video. |

The current single-video pipeline generates Qwen3-VL + SAM3 tracklets or imports an existing hybrid export, builds a COLMAP mosaic, localizes the remaining source frames, and uses spatial DBSCAN to group projected tracklets. The viewer links map positions to member tracklets, sampled crops, and clips. Hungarian matching evaluates each group's assigned identity and reports missed or split ground-truth identities.

## Data

- **Drone thermal** in `datasets/drone-thermal-clipped-v1/`. The 20:35 clip is the exact working source for the completed run, with 30,874 frames at 640 × 512. The accepted ground truth contains 22 casualty IDs and 72,410 enabled annotation rows. The run reused the finalized size-filtered Qwen/SAM predictions.
- **Ground robot near-IR** in `datasets/ground-robot-near-ir-v1/`. The full RealSense MP4 has 22,544 frames at 848 × 480 and 30 fps. The converted Label Studio export has 15 IDs and 28,644 enabled rows. The video and annotation timeline and schema were verified. Treat any metrics against this export as provisional until its labels are reviewed.
- Each directory contains `ground_truth.json` and a `manifest.json` with checksums and provenance. See [Dataset setup](../datasets/README.md) for Git LFS and drone clip assembly.

## Pipeline and entry points

| Stage | Implementation |
| --- | --- |
| Workflow and CLI | [thermal_mosaic/workflow.py](../thermal_mosaic/workflow.py) |
| Qwen3-VL detections and SAM3 propagation, or import saved tracklets | [thermal_mosaic/hybrid_tracking.py](../thermal_mosaic/hybrid_tracking.py), [reid_pipeline/hybrid/](../reid_pipeline/hybrid/) |
| Mask people, select keyframes, run COLMAP, fit a plane, render mosaic | [thermal_mosaic/mosaic_stages.py](../thermal_mosaic/mosaic_stages.py), [mosaic geometry](mosaic-method.md) |
| Localize remaining frames with nearby landmark matches and pose estimation against the fixed reconstruction | [thermal_mosaic/localization.py](../thermal_mosaic/localization.py), [localization method](localization.md) |
| Project tracklet paths, group with DBSCAN, and build the map viewer | [thermal_mosaic/tracklet_projection.py](../thermal_mosaic/tracklet_projection.py), [thermal_mosaic/tracklet_dbscan.py](../thermal_mosaic/tracklet_dbscan.py), [thermal_mosaic/tracklet_group_ui.py](../thermal_mosaic/tracklet_group_ui.py) |
| Score assigned groups and ground-truth coverage | [thermal_mosaic/tracklet_eval_labels.py](../thermal_mosaic/tracklet_eval_labels.py), [thermal_mosaic/tracklet_eval_metrics.py](../thermal_mosaic/tracklet_eval_metrics.py), [thermal_mosaic/tracklet_eval_report.py](../thermal_mosaic/tracklet_eval_report.py) |

Follow the [project README](../README.md) for the reviewed commands. Geometry and map distances use a relative coordinate system. The current DBSCAN run uses the median sampled map position of each tracklet, a 30-mosaic-pixel radius and a minimum of three neighbors including the tracklet itself. Noise and singletons are excluded. Tracklets without usable map points are counted as unmapped.

## Completed drone run

- **Localization.** Every one of the 30,874 frames has a status. The reference model supplied 994 fixed poses, 28,950 additional frames passed localization checks, and 930 were rejected. Pose coverage was 97.0%.
- **Grouping.** There were 654 imported tracklets. Of those, 544 were retained in 35 groups, 79 were discarded as DBSCAN noise or singletons, and 31 were unmapped.
- **Evaluation.** Of all 544 retained members, 342 matched their group's assigned casualty (62.9%), 13 had a different verified casualty (2.4%), and 189 had insufficient evidence to score (34.7%). The assignment covered 20 of 22 ground-truth identities. One group had verified members from multiple identities. No verified identity was split across retained groups.
- **Mixed and missed identities.** G005 was assigned casualty 51 and has 13 verified tracklets from 51, 13 from 53, and four unscored. Casualty 53 has verified members in G005 and no assigned group. Casualty 57's only verified tracklet was discarded as a singleton.

### Reading the metrics

For each source frame, eligible prediction and annotation boxes have IoU of at least 0.50 or meet the full prediction-inside-annotation containment rule. A one-to-one assignment maximizes the sum of IoUs over eligible matches. A predicted tracklet gets a verified ID when at least five frames match and at least 80% of the matches agree on the same casualty. A second Hungarian assignment matches each predicted group to at most one casualty and vice versa, maximizing the number of verified agreeing tracklets. Each group's confirmed-match percentage divides the number of agreeing tracklets by the total group size. Unscored indicates insufficient evidence for a verified identity.

### Existing artifacts

The workstation's completed run lives under `runs/drone-clipped/` in the pipeline checkout. Generated runs are outside Git.

| Artifact | Path within `runs/drone-clipped/` |
| --- | --- |
| Frame index and imported tracks | `frame_index.json`, `tracklets/observations.jsonl` |
| Frame pose review and pose rows | `localization-v2/review.html`, `localization-v2/poses.jsonl` |
| Interactive map groups and media | `tracklet-groups-dbscan-nosingletons/index.html`, `tracklet-groups-dbscan-nosingletons/media/` |
| Cluster memberships and projected paths | `tracklet-groups-dbscan-nosingletons/groups.json`, `tracklet-groups-dbscan-nosingletons/projected_tracklets.jsonl` |
| Evaluation charts and machine-readable counts | `evaluation/dbscan-nosingletons-report/index.html`, `evaluation/dbscan-nosingletons-report/metrics.json` |

For a workstation restore, the backup is under `~/projects/reid_panorama_backup_20261108/`. Under its `related_local_work/thermal_mosaic_20261105/`, find the original COLMAP reconstruction in `outputs/portable_run_v1/sfm/colmap_v1/` and the plane mosaic in `outputs/portable_run_v1/projection/plane_v1/`. The finalized legacy hybrid predictions, native keyframe cache and vocabulary tree are in `work/portable_pipeline/map_explorer_inputs/predictions.jsonl`, `work/portable_pipeline/native_alignment_v2/` and `work/portable_pipeline/vocab_tree_faiss_flickr100K_words256K.bin`, respectively. Keep the reconstructed model, windowed keyframe observations and plane transform together when relocalizing.

Earlier comparisons of platform timestamps and casualty logs are archived under the same backup root at `remote_supplement_20261108/dataset/NIGHT_AMBUSH_AND_CROSS_YEAR_FINDINGS.md`. They provide hypotheses to check. Visual drone-to-robot identity matches still need verification.

## Next steps

1. Validate a ground-plane BEV on a short robot segment with translation and a turn. Reuse COLMAP for reconstruction and localization, identify the ground plane explicitly, and check that repeated ground features align across views.
2. Run the robot tracking and mapping pipeline in a new run directory with the pinned Qwen/SAM snapshots and COLMAP vocabulary. Use the visible ground contact or footprint when projecting casualties from the front-facing camera. Review the robot annotations before treating the evaluation as ground truth.
3. Verify cross-view identity correspondences and establish which time or map relationships the two recordings support. Then match casualty tracks across the drone thermal and robot near-IR views and evaluate the shared identities against the verified correspondences.
