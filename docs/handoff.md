# Selected two-view UAV benchmark

The experiment uses two disjoint sections of one 20:35 downward-looking thermal UAV recording. Both contain all 22 annotated identities. View B has a 30° rotation, horizontal shear, 1.52× magnification and lower luminance and contrast. Its saved predictions were transformed into the same image coordinates. The run used size-filtered hybrid tracking predictions from the original flight, remapped into the two clips.

## Results at the selected operating point

All 571 size-filtered tracklets entered mapping. Validated registration produced one main map and two standalone maps. Post-merge DBSCAN formed 40 groups from 398 projected tracklets. Another 83 projected tracklets were DBSCAN noise and 90 had no usable map position.

Strict Qwen confidence >0.70 selected 39 of the unprojected tracklets. Five tight crops per tracklet feed a frozen AnyThermal encoder. The best cosine match receives each selected trajectory. Of the 39 assignments, 16 were confirmed correct, 5 were confirmed wrong, and 18 had insufficient or mixed label evidence. Fifty-one singletons remained unmatched. Standalone merging at cosine ≥0.85 accepted zero links. The final 40 groups contained 437 tracklets.

| Evaluation | Precision | Recall | F1 |
|---|---:|---:|---:|
| Tracklet Re-ID, B³-style | 58.75% | 71.08% | 64.33% |
| Boxes after backfill, fixed benchmark | 56.58% | 65.64% | 60.77% |
| Boxes after backfill, this run's localized frames | 56.22% | 66.01% | 60.72% |

The fixed box benchmark uses the same 17,028 annotated frames as the original pipeline comparison. The post-backfill totals are 29,893 true positives, 22,941 false positives, and 15,646 false negatives. On this run's 17,408 annotated localized frames, the 13,288 backfill proposals recovered 3,896 missed ground-truth boxes. B³ precision gives unverified group members zero confirmed credit. Recall uses all 338 verified size-filtered input trajectories, including ungrouped verified tracklets.

## Reproduction scope

The benchmark used archived Qwen/SAM outputs, Qwen trajectory scores and independent COLMAP model checkpoints. The selected pipeline uses these artifacts to replay registration, spatial clustering, visual assignments and projection backfill. Artifacts record the source video, frame index, observations, crops and embedding hashes. The fresh-video path can also run tracking and scoring with local model weights and a matching GPU environment. The saved benchmark preprocessing was CLAHE for A and Gaussian plus CLAHE for B.

See the [repository run instructions](../README.md) and [pipeline summary](pipeline-summary.pdf).
