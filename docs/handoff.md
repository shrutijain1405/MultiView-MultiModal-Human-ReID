# Selected two-view UAV benchmark

The experiment uses two disjoint sections of one 20:35 downward-looking thermal UAV recording. Both contain all 22 annotated identities. View B has a 30° rotation, horizontal shear, 1.52× magnification and lower luminance and contrast. Its saved predictions were transformed into the same image coordinates. The run used size-filtered hybrid tracking predictions from the original flight, remapped into the two clips.

## Results at the selected operating point

The trajectory filter retained 448 of 571 tracklets at Qwen confidence ≥0.10. Validated registration produced one main map and two standalone maps. Post-merge DBSCAN formed 39 groups from 281 projected tracklets. Another 54 projected tracklets were DBSCAN noise and 113 had no usable map position.

Strict Qwen confidence >0.70 selected 73 of the unprojected tracklets. Five tight crops per tracklet feed a frozen AnyThermal encoder. The best cosine match receives each selected trajectory. Of the 73 assignments, 26 were confirmed correct, 25 were confirmed wrong and 22 had insufficient or mixed label evidence. Forty singletons remained unmatched. Standalone merging at cosine ≥0.85 accepted zero links. The final 39 groups contained 354 tracklets.

| Evaluation | Precision | Recall | F1 |
|---|---:|---:|---:|
| Tracklet Re-ID, B³-style | 53.35% | 40.42% | 45.99% |
| Boxes before backfill | 63.37% | 50.55% | 56.24% |
| Boxes after backfill | 53.51% | 59.66% | 56.42% |

The box evaluation covers 17,028 annotated, localized frames across the two views. The post-backfill totals are 27,169 true positives, 23,604 false positives and 18,370 false negatives. The backfill transferred 15,457 candidate boxes and recovered 4,151 missed ground-truth boxes. B³ precision gives unverified group members zero confirmed credit. Recall uses all 338 verified size-filtered input trajectories so filtered or ungrouped verified tracklets count against recall.

## Reproduction scope

The benchmark used archived Qwen/SAM outputs, Qwen trajectory scores and independent COLMAP model checkpoints. The selected pipeline uses these artifacts to replay registration, spatial clustering, visual assignments and projection backfill. Artifacts record the source video, frame index, observations, crops and embedding hashes. The fresh-video path can also run tracking and scoring with local model weights and a matching GPU environment. The saved benchmark preprocessing was CLAHE for A and Gaussian plus CLAHE for B.

See the [repository run instructions](../README.md) and [pipeline summary](pipeline-summary.pdf).
