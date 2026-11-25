# Reusable video mosaic pipeline

This package implements **timestamp indexing, preprocessing review, sampled motion, adaptive keyframes, verified revisit candidates, global keyframe alignment, saved-evidence alignment diagnostics, sparse structure from motion, and provisional plane previews**. It accepts a video path and produces visual reports at explicit approval checkpoints. Every-frame registration, final tiled rendering, and full-video map queries remain subsequent stages.

The defaults are starting settings, not parameters optimized for every video. A video with little texture, no overlap, scene cuts, substantial parallax, or extreme motion may not support a single planar mosaic. The pipeline reports failed or inconclusive diagnostics rather than requiring an enhancement to win.

## Setup and execution

Requires Python 3.10+, FFmpeg/ffprobe with FFmpeg's `-fps_mode` option available, NumPy, SciPy, OpenCV with SIFT, and Pillow. The Python dependencies are installed with the package; FFmpeg and ffprobe must be available separately on `PATH` or supplied with `--ffmpeg` / `--ffprobe` for the relevant command.

```bash
python -m pip install -e /path/to/video_mosaic_pipeline

# 1. Read the actual presentation timestamps; do not reconstruct them from FPS.
video-mosaic index --video "/path/to/any video.mp4" --output "/path/to/new_run"

# Open new_run/index.html and review it before recording approval.
video-mosaic approve --run "/path/to/new_run" --stage index

# 2. Select pairs automatically and generate preprocessing visualizations.
video-mosaic review --run "/path/to/new_run" --seed 0 --anchors 12 --lags 0.2 1.0

# Open new_run/reviews/preprocessing/review.html and review it.
# Approval permits advancing; the fixed numerical rule chooses the variant.
video-mosaic approve --run "/path/to/new_run" --stage preprocessing --variant auto

# 3. Only after preprocessing approval, screen motion and choose keyframes.
video-mosaic track --run "/path/to/new_run" --interval 0.2

# Open new_run/tracking/tracking/review.html. Only after reviewing it:
video-mosaic approve --run "/path/to/new_run" --stage tracking

# 4. Retrieve and verify nonlocal views, then align the keyframe graph.
video-mosaic align --run "/path/to/new_run"

# Open new_run/alignment/alignment/review.html. Only after reviewing it:
video-mosaic approve --run "/path/to/new_run" --stage alignment
```

Preprocessing approval defaults to `auto`: recompute the existing fixed pass-count rule on ordinary diagnostic pairs, excluding timestamp-gap stress pairs. Inconclusive evidence leaves approval pending. No image is inspected to choose between variants. Explicit `raw`, `clahe`, or `gaussian_clahe` choices remain available for controlled experiments but are recorded as operator overrides, not automatic selections. Recording approval never launches another stage. A second comparison or tracking run must use a fresh `--name`, preserving earlier results. Approval targets the latest review of its stage unless `--review NAME` is supplied. The HTML files are review snapshots; `workflow.json` records the current approval state.

Without installing the package, run `python /path/to/video_mosaic_pipeline/run_pipeline.py ...` with the same arguments. On Bridges, use the existing project launcher:

```bash
python3 scripts/bridges_python.py --env validation -- thermal-mosaic-pipeline/run_pipeline.py index --video INPUT --output NEW_RUN
```

The library has no project-specific paths, frame counts, dimensions, timestamps, or trim endpoint. If an input needs trimming, make a separate trimmed input first and review that stage. The library never trims or overwrites the source implicitly.

## Protocol without target-video tuning

Use one version of this package and its default numeric settings across the evaluation videos. Fix the input representation, masks, random seed, candidate budgets and solver settings before evaluating any new video. The algorithm may estimate descriptors, transforms and graph connectivity from each input, and take branches defined below; the operator must not change the rules after viewing a map or its scores. These defaults are engineering choices, not universally optimal or independently validated thermal-video parameters.

- The video-only baseline uses the supplied video extent, no external boxes, and colored-pixel exclusion OFF. A user-specified trim or externally supplied masks are separate input preparation. They must be documented and fixed consistently across the evaluation cohort. Do not automatically remove a presumed landing interval or interpret pseudocolor as an overlay.
- Pair sampling uses actual timestamps and a fixed seed before image scoring. Preprocessing compares only the three existing fixed candidates. `--variant auto` selects from measured passing-pair counts; it never searches new CLAHE parameters or selects by image appearance. Human review provides the requested permission to advance, not a parameter-selection mechanism.
- Tracking applies the same forward/backward flow, SIFT, overlap, motion, time-gap and recursive intermediate-keyframe rules to every input. A threshold failure triggers only the coded fallback or a split. No frame ID is manually excluded to improve the map.
- Alignment uses the same proposal, matching, neighbor-cycle, spanning-tree, initialization, optimization and geometry gates for every input. `alignment_policy.json` records resolved retrieval, solver, inherited matching and preprocessing settings plus algorithm-source hashes before extraction or matching. It identifies overrides from the package retrieval/solver defaults. Resume verifies the policy fingerprint and exact snapshot; a changed rule requires a new review.
- A failed pair, exhausted search budget, disconnected component, invalid footprint or nonconverged solve remains explicitly reported. There is no automatic parameter-search/retry loop. Do not increase budgets, relax tolerances, choose a different model or manually join components after inspecting this particular result. A future algorithm revision must apply consistently across a separate validation set.
- The policy snapshot documents a run; it does not certify that its configuration was chosen before anyone saw the source footage. Explicit CLI overrides are supported but must not be represented as a default, target-blind evaluation. The source hashes also bind fixed numerical gates inside the implementation that are not exposed as CLI options.

Earlier development runs are not retroactively covered by this protocol. The saved alignment v2 experiment changed the outer evaluation limit from 100 to 200 and the objective tolerance from `1e-6` to `1e-4` after a failed solve, and introduced bounded inner LSMR settings. Those were development interventions, not a predeclared automatic retry rule. The historical preprocessing run also explicitly enabled colored-overlay exclusion and supplied prediction masks. The existing reports and approvals retain those facts; none is rewritten as a strict video-only baseline.

The current model can be attempted on compatible thermal UAV inputs, but it cannot guarantee a complete map for every video. It needs usable static texture and overlap, and represents each frame with a planar projective transform. Unsupported encodings/timestamps are rejected; insufficient evidence, parallax, repeated texture, moving objects or numerical failure can leave separate groups or no accepted map. Synthetic tests cover input variations and failure handling; they do not establish accuracy on unseen thermal datasets.

## How pairs are selected

The earlier clip-specific analysis used 13 manually specified anchors: 0, 120, 240, 254.20, 360, 480, 600, 720, 840, 960, 1080, 1200, and 1233.96 seconds. Each was paired with a frame approximately 0.2 and 1.0 seconds later, producing 26 pairs. The 0.2-second request at 254.20 seconds used the frame at 254.36 seconds, so its actual separation was 0.16 seconds. These timestamps were selected before scoring, but the gap and endpoint anchors depended on that particular video.

The reusable sampler instead:

1. Reads every decoded frame's actual presentation timestamp and dimensions.
2. Splits the first-to-last-frame time span into `anchors` equal-duration strata.
3. Draws one time per stratum using a recorded random seed and snaps it to an actual frame.
4. Requests later frames at configurable time separations, defaulting to 0.2 and 1.0 seconds. It uses timestamps, not an assumed frame rate.
5. Adds start/end boundary pairs and up to three pairs bracketing the largest timestamp intervals above 1.5 times the median interval. A large interval is a timing diagnostic, not proof of dropped frames.
6. Merges repeated endpoint pairs, skips out-of-range requests, and records requested versus actual separations and reasons.

Selection happens **before reading images or calculating match quality**. Failed matches remain in the report. Timestamp-gap pairs are separate stress diagnostics and do not influence the preprocessing recommendation. Ordinary boundary pairs contribute. When a duplicate pair is selected both as an ordinary pair and as a timestamp-gap diagnostic, its reasons are merged and the timestamp-gap classification takes priority, excluding it from the recommendation. Shared-frame pairs are not independent statistical trials.

```python
frames = decode_frame_metadata(video)  # actual PTS, native width/height, frame IDs
require_valid_increasing_timestamps(frames)
rng = Random(seed)
pairs = {}

for interval in equal_time_strata(frames.first_time, frames.last_time, anchors):
    anchor = nearest_actual_frame(rng.uniform(interval.start, interval.end))
    for lag in requested_lags:
        add_nearest_later_pair_if_in_range(anchor, anchor.time + lag,
                                          reason="duration stratum")

add_start_and_end_pairs(requested_lags)
add_largest_timestamp_gap_pairs(max_pairs=3, gap_factor=1.5)
merge_duplicate_endpoint_pairs_and_preserve_all_reasons()
save_pair_plan_before_scoring(pairs)
```

Ties snap to the earlier eligible frame. Sparse, short, and one-frame videos can produce fewer pairs or no pairs. The default sample size is a bounded screening budget; `--anchors` accepts 0 through 200, and can be increased for longer or more varied material. Fixed lags are configurable probes, not an estimate of camera speed or overlap. Later tracking must choose connections from measured overlap and quality.

## Preprocessing and comparison

The extracted RGB8 diagnostic display images are kept separately and verified unchanged. They are decoded display representations, not copies of the source codec's pixel format or radiometric values. Matching copies retain native encoded pixel coordinates; no resize or rotation is applied. The original-to-matching transform is explicitly the identity.

```python
plan = sample_pairs(actual_timestamp_index, config)
samples = extract_exact_frames_with_pts_verification(video, plan)

for sample in samples:
    gray = grayscale(sample.original)
    mask = valid_image_region(sample.shape)
    mask.exclude_border(fraction=config.border_fraction)
    mask.exclude_optional_prediction_boxes(padding_fraction=config.box_padding_fraction)
    mask.exclude_colored_graphics_only_if_explicitly_enabled()

    candidates = {
        "raw": gray,
        "clahe": CLAHE(gray, clip_limit=config.clip_limit,
                       tile_grid=config.tile_grid),
        "gaussian_clahe": CLAHE(Gaussian(gray, sigma=config.gaussian_sigma),
                                clip_limit=config.clip_limit,
                                tile_grid=config.tile_grid),
    }
    for name, image in candidates.items():
        keypoints = detect_SIFT(image)
        keypoints = keep_centers_inside_mask(keypoints, mask)
        keypoints = strongest_responses(keypoints, cap=config.max_features)
        features[sample.id, name] = compute_descriptors(image, keypoints)

for pair in plan.pairs:
    for name in candidates:
        matches = mutual_ratio_matches(features[pair.a, name], features[pair.b, name])
        fit = robust_homography(matches, threshold=config.ransac_fraction * image_diagonal)
        metrics = inspect_inliers_coverage_residuals_and_warp_plausibility(fit)
        save_metrics_or_explicit_failure(pair, name, metrics)

recommendation = conservative_fixed_candidate_comparison(ordinary_pairs_only)
write_visual_review(samples, plan, metrics, recommendation)
stop_until_operator_approval()
```

“Mild CLAHE” was an informal description of the fixed candidate with OpenCV `clipLimit=2.0` and an 8-by-8 tile grid. It is not a separate algorithm or an optimized setting. The grid is the number of tiles, not a tile size in pixels. The package uses the concrete name `clahe` and records its parameters. These three candidates are a limited comparison, not a parameter sweep.

All branches use identical selected pairs, masks, feature caps, and geometric thresholds. Pass checks include at least 20 inliers, inlier ratio at least 0.5, coverage of at least 10% of each image and six cells in each 4-by-4 grid, a bounded normalized fitted residual, and a plausible corner mapping. These are explicit, conservative screening heuristics. A homography residual measured on fitted inliers is not an independent accuracy measurement.

The recommendation is inconclusive with fewer than six ordinary pairs or if all candidates pass fewer than half of ordinary pairs. Define `margin = max(2, ceil(0.1 * ordinary_pair_count))`. If the best candidate gains fewer than `margin` passes over raw, raw remains the provisional baseline. Otherwise eligible enhancements must gain at least `margin` passes over raw and finish fewer than `margin` passes behind the highest count; CLAHE is preferred to blur plus CLAHE when both are eligible. This is an engineering screening rule, not a statistical significance test or proof of optimal settings. The HTML separates ordinary-pair results from all-pair results, which also include timestamp-gap stress pairs. No recommendation counts as user approval.

## Step 3: sampled motion and adaptive keyframes

This stage requires the selected preprocessing review to be approved. It reuses the approved variant, parameters, and per-frame mask recipes, and records their hashes. It does not choose a different enhancement or use ground truth.

The default `--interval 0.2` requests a regular time grid, snaps to actual indexed frames, removes duplicates, and retains the first and last source frames. A single FFmpeg process streams those frames at native resolution; the complete selected sequence is checked against exact integer PTS after decoding. Missing integer PTS is a clear tracking-stage error. Source file identity is checked again at completion. The whole decoded video is never saved in memory or as individual image files.

For each adjacent pair of sampled frames:

1. Detect at most 1,200 corners distributed across a 6-by-8 image grid, outside the approved masks.
2. Track them with pyramidal Lucas–Kanade flow, then track backward. Reject inconsistent tracks and points whose destination lies inside a mask.
3. Fit a robust homography and check inlier count, spatial coverage, residual, and corner mapping. If this fails, try direct SIFT matching with the same geometric checks. Keep failed links visible.
4. Accumulate accepted local motion only to decide when to propose another keyframe. A candidate triggers when overlap falls below 0.70, median grid displacement exceeds 0.12 image diagonals, rotation exceeds 12 degrees, or three seconds have elapsed. All selection thresholds are CLI options.
5. Verify a proposed keyframe directly against the active keyframe using SIFT, then fresh uninitialized optical flow if SIFT fails. Both use the same geometric gates. If both fail, split the buffered interval at its midpoint and verify each half recursively. Save only passing terminal links and select any intermediate endpoints as additional keyframes. A failed link between two adjacent buffered frames starts a new temporal segment. Failed coarse attempts remain visible even when shorter links recover the path. Before a failed adjacent link suspends the active segment, the pipeline directly verifies and commits the buffered path to the last successfully tracked frame; a subsequent passing pair seeds a new one. A failed final link leaves the last sample explicitly unregistered rather than forcing an untrusted keyframe. These breaks do not establish scene cuts.

Overlap is the intersection of the transformed source footprint and the destination rectangle divided by the smaller footprint area. Rotation and scale are local homography-Jacobian measurements. These are screening cues, not calibrated camera poses. A maximum elapsed interval limits long local transform chains; it does not make every keyframe uniformly spaced.

```python
require_approved_preprocessing()
samples = nearest_frames_on_time_grid(actual_PTS, interval_seconds)
active_keyframe = first_sample
buffer = [first_sample]

def verify_path(frames):
    direct = direct_SIFT_then_RANSAC(frames[0], frames[-1])
    if not direct.passes_checks:
        direct = fresh_uninitialized_LK_then_RANSAC(frames[0], frames[-1])
    record_verification_attempt(direct)
    if direct.passes_checks:
        save_verified_keyframe_edge(frames[0], frames[-1], direct.H)
        select_keyframe(frames[-1])
    elif len(frames) > 2:
        midpoint = (len(frames)-1) // 2
        verify_path(frames[:midpoint+1])
        verify_path(frames[midpoint:])
    else:
        start_new_segment_with_seed(frames[-1])

for previous, current in consecutive_decoded_samples(samples):
    fit = forward_backward_optical_flow_then_RANSAC(previous, current)
    if not fit.passes_checks:
        fit = direct_SIFT_then_RANSAC(previous, current)
    if not fit.passes_checks:
        mark_unregistered_interval()
        if len(buffer) > 1:
            verify_path(buffer)  # Ends at previous; excludes current failed frame.
        suspend_current_segment()
        buffer = []
        continue

    if segment_is_suspended:
        start_new_segment_with_seed(previous)
        active_keyframe = previous
        reset_accumulated_motion()
        buffer = [previous]
    accumulate_motion_for_keyframe_selection(fit)
    buffer.append(current)
    if motion_or_overlap_threshold_reached() or keyframe_age_limit() or buffer_full() or is_last_sample():
        verify_path(buffer)  # Definition below; records failed attempts as well.
        active_keyframe = current
        reset_accumulated_motion()
        buffer = [current]

verify_all_decoded_PTS_and_source_identity()
render_motion_timelines_keyframes_and_alignment_previews()
wait_for_user_approval()
```

The prepared-frame buffer defaults to 128 MiB (`--keyframe-buffer-mb`) and at most 128 frames. Reaching the capacity proposes a keyframe early. The budget covers retained prepared images, not FFmpeg/OpenCV working memory, and must hold at least two native frames. Recursive verification makes at most `2*N-3` direct checks for an `N`-frame buffer. No composed warp initializes direct optical flow or substitutes for a verified edge.

`track --max-gap-seconds` can explicitly bound analyzed time gaps. Its default is the maximum of one second, five analysis intervals, and three median source-frame intervals, so sparse source videos are not automatically rejected by a fixed high-frame-rate assumption. It remains possible for a correctly decoded sparse video to lack usable overlap.

Tracking outputs under `tracking/NAME/` include `sample_plan.json`, `config.json`, `decode.log.verification.json`, `samples.json`, incremental `pairs.jsonl`, `keyframes.json`, `keyframe_edges.json`, and all attempted direct checks in `keyframe_events.json`. Each verification action is `accepted`, `subdivide`, or `unresolved_break`; failed coarse checks are not counted as unresolved links. Each record retains exact frame identity and source/relative timestamps. The visual review includes chronological motion plots, component breaks, thumbnail/keyframe reasons, inlier links, warp blends, and intensity differences. JPEG resizing is for display only; stored homographies use native pixels.

The pass-interval percentage measures time covered by accepted **local sampled-pair diagnostics**. It is not full-video map coverage. Masks exclude feature centers, not complete descriptor or optical-flow patch support. The stage uses a planar model and has no global drift correction, loop closures, independent geometric accuracy, or registration of unsampled frames. The next approval enables work on those later stages.

## Step 4: verified revisits and global keyframe alignment

The stage requires explicit tracking approval and verifies the approved preprocessing, mask recipes, frame index, and tracking artifacts. It extracts only selected keyframes, at native resolution and exact indexed timestamps, into a lossless disk cache. SIFT descriptors and observations are disk backed; the in-memory frame/feature caches retain at most eight entries each. Source video and earlier reviews remain unchanged.

Step 3 retained compact homographies rather than point arrays. Step 4 remeasures its exact approved temporal edges to obtain actual observed inlier correspondences. A temporal pair that fails revalidation is recorded and omitted. Optimization never substitutes synthetic grid points for measured observations.

Candidate generation is generic:

- Compare the last three/first three keyframes at consecutive temporal-section boundaries.
- Add sparse skip-one temporal constraints to check accumulated local drift.
- Train a bounded, deterministic SIFT visual-word vocabulary on descriptors distributed across keyframes. Build normalized TF-IDF histograms and retrieve the top three temporally separated views per keyframe by cosine similarity. The default minimum separation is ten seconds; the total candidate budget is 1,500.

Image similarity proposes pairs only. Each new pair must pass the same direct SIFT homography checks used earlier. It must also agree with an independently verified pair between immediate temporal neighbors of its two endpoints. The four-image cycle uses only directly measured adjacent transforms, not the current global layout. By default, at least 12 observed candidate inliers must remain visible in both neighboring images, with median cycle disagreement at most 0.01 image diagonals and 90th percentile at most 0.03. These are recorded engineering thresholds, not a proof of a correct revisit. A failed or budget-exhausted check cannot add an edge. The unique direct-pair budget, including corroboration, defaults to 4,500; temporal revalidation is separate.

Each connected component has its own fixed anchor and relative coordinate system. The solver starts from a quality-ranked spanning tree, then jointly adjusts frame homographies using robust symmetric reprojection of measured correspondences. If the homography chain has invalid full-frame geometry, a labeled fallback fits similarities to the measured points for initialization; optimization still uses the full projective model. It uses image-diagonal normalization, deterministic spatial subsampling (up to 64 observations per edge), a sparse Jacobian, and bounded optimization. Invalid or nonconverged results are explicitly flagged. Disconnected components are never assigned an invented relative position. Matrix direction is native frame pixels → component-anchor pixels; its inverse supports keyframe lookup only.

The solver fits up to `settings.max_points_per_edge` spatially selected measured point pairs per edge (default 64). Reported pooled and per-edge pixel residuals use **all accepted measured point pairs**, including observations outside that subset. The robust fitting objective also differs from the displayed pixel median, percentile, and RMSE. Numerical convergence or a lower objective therefore does not guarantee improvement in every reported statistic; none of these statistics is an independent map-accuracy measurement.

```python
require_approved_tracking_and_unchanged_inputs()
policy = resolve_defaults_and_explicit_inputs_before_processing()
save_or_verify_policy_settings_and_algorithm_source_hashes(policy)
cache = decode_exact_native_keyframes_and_SIFT()
temporal_edges = []
for a, b in approved_temporal_keyframe_pairs:
    fit = direct_SIFT(a, b)
    if not fit.passes_all_gates:
        fit = fresh_forward_backward_LK(a, b)  # Same fixed endpoint checks.
    if fit.passes_all_gates:
        temporal_edges.append(edge(a, b, fit.H, fit.actual_inlier_correspondences))
    else:
        record_revalidation_failure(a, b)
candidates = boundary_bridges_and_sparse_temporal_checks(temporal_edges)
candidates += retrieve_nonlocal_views_with_visual_words(cache)
measured_edges = list(temporal_edges)

for a, b in bounded_unique_candidates(candidates):
    fit = direct_SIFT_homography(a, b)
    if not fit.passes_all_geometric_checks:
        record_rejected_attempt()
        continue
    cycle = independently_match_and_check_temporal_neighbors(a, b, fit)
    if cycle.passes:
        add_unique(measured_edges, edge(a, b, fit.H, fit.inlier_points))
        add_unique(measured_edges, cycle.measured_support_edge)
    else:
        record_uncorroborated_attempt()

for component in connected_components(nodes, measured_edges):
    fix_lowest_frame_id_as_anchor(component)
    if component.has_one_frame:
        report_isolated_identity_anchor(component)
        continue
    tree = maximum_quality_spanning_tree(component)
    initial = compose_measured_homographies(tree)
    if not safe_full_frame_geometry(initial):
        initial = compose_similarities_fitted_to_measured_tree_points(tree)
    if not safe_full_frame_geometry(initial):
        report_invalid_component_and_skip_optimization(component)
        continue

    # Optimize ALL accepted graph edges, not just the initialization tree.
    observations = deterministic_spatial_subset(component.edges, cap_per_edge=64)
    candidate = bounded_robust_relative_reprojection_solve(initial, observations, policy)
    save_candidate_even_if_not_converged(candidate)
    if (candidate.converged and safe_full_frame_geometry(candidate)
            and candidate.robust_cost <= initial.robust_cost + numerical_slack):
        publish(candidate)
    else:
        retain_and_label_initialization(initial)
        # No parameter search, relaxed threshold, or manual frame deletion.
    report_pixel_residuals_using_all_measured_correspondences(component)

render_separate_component_layouts_and_original_image_blends()
save_all_attempts_observations_transforms_and_failure_flags()
stop_for_user_approval()  # No unsampled frame is registered here.
```

The direct SIFT gate requires at least 20 inliers, at least 50% inliers, an inlier hull covering at least 10% of each image, and at least six occupied cells of a 4×4 grid in each image. The median symmetric error must be at most 0.003 image diagonals. Warped corners must be finite, convex, orientation-preserving, free of a projective pole across the image, and have area ratio strictly between 0.25 and 4. RANSAC uses a threshold of 0.004 destination-image diagonals, 5,000 maximum iterations and 0.999 confidence. These are fixed heuristics applied identically to all pairs, not guarantees of correct correspondence.

For frame-to-component matrices `G_i` and `G_j` in normalized coordinates, an observed point in frame `i` is predicted in frame `j` by `project(inv(G_j) @ G_i, point_i)`. The solver also evaluates the reverse direction. It minimizes coordinatewise soft-L1 losses on these measured residuals plus geometric penalties. Native transforms are obtained by undoing the coordinate normalization. A map click is tested against each transformed keyframe polygon; `inv(G_i_native)` maps an in-footprint map point back into that frame. Each disconnected component retains an independent coordinate system.

`align --prepare-only` stops after verified extraction; `--match-only` stops after measured edges. Resume either checkpoint using the same options plus `--resume`; cache hashes and approved inputs must match. Completed reviews cannot be overwritten. Use a new `--name` for a new experiment.

For a solver-only revision, use `align --run RUN --name NEW --reuse-preparation OLD`. This independently copies verified native images, features, and pair evidence while preserving the previous review. Source identity, approval hashes, matching settings, and random seed must agree. Candidate retrieval and graph assembly run again; numerical solver settings may differ. The copy hashes and source review are recorded in `cache_reuse.json`.

The inner LSMR solve defaults to at most 200 iterations with `atol=btol=1e-4`; these limits are configurable. `--optimization-ftol` controls relative objective-change convergence (default `1e-6`), and `--max-nfev` bounds outer iterations. Convergence means the numerical stopping rule was met, not that geographic or registration accuracy is established. Every solver candidate is retained with its own transforms, geometry flags, and pixel residuals, even if nonconvergence prevents it from becoming the published layout.

Outputs in `alignment/NAME/` include `nodes.json`, `candidate_plan.json`, `attempts.json`, `measured_edges.json`, `solution.json`, `summary.json`, exact decode verification, and the visual review. Native images, descriptors, and detailed pair evidence stay in separate cache directories. The provisional blends use original display intensities, not CLAHE images. They are bounded review previews and may show parallax ghosts, moving subjects, or thermal exposure seams. No absolute scale, geographic position, orthographic accuracy, temperature calibration, or full-video map coverage is established by this stage.

## Step 4 diagnostics: a separate evidence review

The diagnostic command reads an existing alignment directory and creates a new report. It does not decode video, detect or match features, optimize transforms, change acceptance gates, remove graph edges, register additional frames, or record approval. The same calculations and example-selection rules apply to every input. No frame IDs, video dimensions, timestamps, or component identities are configured by the operator.

```bash
video-mosaic diagnose-alignment --alignment /path/to/run/alignment/alignment --output /path/to/run/diagnostics/alignment_diagnostics
```

The input needs `nodes.json`, `solution.json`, `measured_edges.json`, and `attempts.json`. Saved summaries, candidate plans, thumbnails, and direct-pair caches supply additional context when present. The output must be a new directory outside the input alignment tree. The original video is not required, so a downloaded evidence bundle can be inspected locally without reconnecting to its source machine. Missing candidate transforms, images, or rejected-pair point arrays remain explicitly unavailable.

The command writes `diagnostic_policy.json` before calculations, including package version and algorithm-source hashes. It records hashes for every consumed evidence file and checks them again before publishing the report. In the normal run layout it also verifies that workflow and approval records, including the absence of alignment approval, remain unchanged. These fingerprints establish what was processed and whether it changed during this invocation; they do not establish independent map accuracy or certify that an earlier run used a target-blind policy.

The diagnostic rules are fixed:

1. Independently recompute symmetric reprojection residuals from the stored measured point correspondences. Evaluate direct pair homographies, initial placements, published placements, and saved solver candidates separately. A rejected candidate retains its unaccepted status.
2. Report both native pixel error and dimension-normalized error. Normalize each directional error by the diagonal of the image in which that error is measured, then average the two directions. This permits comparisons across image sizes without assuming any fixed resolution. Counts, medians, percentiles, and RMSE are calculated from the observations rather than averages of per-edge medians.
3. Rank accepted edges within each component by the 90th-percentile normalized error, with deterministic frame-ID tie breaks. Select up to five examples for published placements and separately up to five for candidate placements. Ranking chooses what to inspect; it never rejects an edge or changes a transformation. Spatial bins summarize where selected-pair residuals occur within native images.
4. Order keyframes by recorded timestamps and list every component boundary. A timeline interval means the span between selected keyframes, not successful registration of all intervening source frames.
5. Aggregate all recorded cross-component main attempts and preserve each event for inspection. An unattempted component pair is not a failed match. Neighbor-support checks do not count as additional main attempts.
6. For each attempted component pair, select its closest-in-time attempted frame pair, resolving ties by frame IDs, attempt kind, and original attempt order. Display its recorded gate values and cached inlier coordinates when available. This applies to every component pair, irrespective of component size or location in the video.
7. Report the saved solver's convergence flag, acceptance flag, stopping message, evaluation count, and objective values. A numerical evaluation limit is observable evidence of nonconvergence; the remaining residual pattern alone cannot distinguish an incorrect revisit from parallax or numerical difficulty.

The output contains `diagnostics.json`, `diagnostic_policy.json`, copied display assets, and `review.html`. All observations used in the residual plots already participated in pair fitting; these are consistency diagnostics, not an independent validation set. Smaller native errors do not establish metric accuracy. Each disconnected component still has its own coordinate system.

Recorded attempt acceptance and final solver-edge acceptance are separate stages. A pair can pass its matching checks and subsequently have its measured edge rejected by the solver. The report preserves that attempt and its recorded outcome even when the two frames belong to different final components.

This diagnostic stage ends at a visual review. Any subsequent algorithm revision must be a documented rule that applies consistently to the validation cohort, rather than a threshold adjustment or manual frame exclusion chosen to repair one video.

## Step 4 refinement: analytic derivatives on saved measurements

Version 0.4.0 computes an analytic sparse Jacobian of the existing symmetric reprojection objective. It replaces numerical parameter perturbations with derivatives calculated from each observed point and the two frame transforms. The correspondence set, robust loss, spatial observation cap, initialization procedure, geometric publication checks, and numerical stopping rules retain their roles. This is a numerical implementation change, not a new matching model or a guarantee of convergence.

For a forward homogeneous projection `q = inverse(G_b) @ G_a @ p_a`, changing entry `(r,c)` of `G_a` gives `dq = inverse(G_b)[:,r] * p_a[c]`; changing the same entry of `G_b` gives `dq = -inverse(G_b)[:,r] * q[c]`. The reverse residual exchanges the endpoints. Perspective-division derivatives, the existing denominator clamp, residual clipping, and geometric penalties are included. The anchor has no free parameters. Only the two incident frames contribute columns to a point's Jacobian rows. SciPy applies the chosen robust-loss transformation; the implementation supplies derivatives of the unweighted residuals. See the [SciPy least-squares interface](https://docs.scipy.org/doc/scipy-1.15.3/reference/generated/scipy.optimize.least_squares.html).

Homography validation also respects its arbitrary nonzero scalar representation: `H` and a finite representable nonzero multiple of `H` describe the same projection. Synthetic regressions cover very small, large, and negative multipliers. Boolean or fractional edge identifiers are rejected rather than silently treated as integer frame IDs.

```bash
video-mosaic refine-alignment --alignment /path/to/saved/alignment --output /path/to/new/refinement
```

This command reads the saved nodes, measured correspondences, attempts, baseline solution, and recorded solver settings. It freezes the policy, code hashes, and evidence hashes before solving. All numeric solver settings are inherited unchanged; the derivative method becomes `analytic`. It performs one bounded solve from the normal measured-edge initialization, with no parameter sweep, extra iteration budget, manual exclusions, new feature matching, or reuse of an unaccepted candidate as a warm start. Missing required settings fail explicitly instead of silently substituting new defaults. The `2-point` method remains available through the Python solver API as a numerical reference for validation.

The new directory contains `evidence/`, `diagnostics/`, the recorded refinement policy and summary, and a comparison review. Original evidence and approval records remain unchanged. The original video is not needed for this numerical stage; this means it does not freshly verify or decode that video. Thumbnail-based visualizations explicitly account for thumbnail-to-native coordinate scaling and are reduced-resolution review previews. Separate components retain separate coordinate systems.

```python
baseline = load_saved_evidence_and_recorded_settings(input_directory)
settings = require_complete_supported_settings(baseline)
settings.jacobian = "analytic"
freeze_policy_code_and_evidence_hashes(settings)
copy_evidence_into_new_review()
result = solve_each_measured_component_once(settings)
verify_source_evidence_and_approval_records_unchanged()
render_baseline_and_new_results_with_acceptance_labels(result)
render_detailed_residual_diagnostics(result)
wait_for_user_approval()
```

Derivative validation compares the analytic matrix with numerical differences on synthetic projective examples, including clamp and penalty branches. The fixed synthetic benchmark in `benchmarks/global_solver.py` compares both derivative methods on translation loops, projective loops, different image dimensions, and disconnected components. Its evaluation grid was not used for fitting. These tests support implementation correctness; they do not establish that a single homography mosaic is adequate for every thermal video.

## Global similarity checkpoint with withheld observations

`refine-similarity` jointly optimizes rotation, uniform scale, and translation for every keyframe in each connected component. It is a review checkpoint, not a final map or automatic selection of an alignment. It reads saved measured correspondences and copied thumbnails, preserves the existing prediction masks, and never decodes the source video or regenerates matches.

```bash
video-mosaic refine-similarity --alignment /path/to/saved/alignment --output /path/to/new/similarity-review
```

The command freezes a deterministic split before solving. Exact duplicate coordinate pairs stay in the same subset. Unique pairs are grouped into a fixed 4-by-4 source-image grid, hashed within each cell, and interleaved across cells. Every fifth group is withheld. Edges with fewer than ten unique pairs remain training-only and contribute no withheld validation. Training geometry must pass the existing nondegeneracy checks; unusable training edges are recorded, without trying another split. Component membership can therefore change, and no missing link is invented.

Pair similarities and initialization-tree priorities are recomputed from training coordinates only. The previously fitted homographies and baseline transforms are not reused for initialization. The training pool is subject to the inherited spatial cap on fitted observations per edge; the report also evaluates the complete training pool. The same saved numerical solver settings apply, with an analytic sparse Jacobian and one bounded solve per component. Nothing is adjusted based on the resulting mosaic.

For frame `i`, the normalized-frame-to-component transform is

```text
G_i = [[a_i, -b_i, tx_i],
       [b_i,  a_i, ty_i],
       [  0,    0,    1]]

G_anchor = identity
A_to_B = inverse(G_B) * G_A
```

The solver minimizes the same robust symmetric image-space transfer error as the projective solver, restricted to four parameters per nonanchor frame. Its Jacobian is the existing exact projective Jacobian multiplied by a constant sparse parameter embedding. Numerical acceptance requires solver convergence, finite valid geometry, and nonincreasing training cost. Failed candidates remain separately inspectable.

The withheld assessment compares the training-only similarity tree with the new similarity candidate on exactly the same unused coordinates. Pixel error is the mean of forward and backward Euclidean transfer errors. Normalized error divides each direction by its destination image diagonal before averaging. The reported training errors describe the full training pool, including training coordinates outside the fitted spatial cap.

For components with at least five eligible edges, a fixed descriptive bootstrap uses 1,000 paired edge resamples, seed zero, and a percentile 95% interval for the mean normalized-error change. `improved` requires its upper endpoint below zero and no increase in pooled withheld p90; `regressed` requires the lower endpoint above zero; otherwise the evidence is `inconclusive`. Missing projections produce `unavailable`, never an apparent improvement through dropping points. This assessment does not override numerical acceptance or grant workflow approval.

The unused coordinates were already selected by upstream matching and RANSAC, and physical features can recur across edges. Consequently this is an internal generalization check, not independent map accuracy, and the descriptive bootstrap is not an independence guarantee. Old baseline results fitted all these observations and are retained only as historical reference, not a fair withheld comparator. Mathematical footprint validity does not establish physical or geographic accuracy. Similarities do not represent perspective, shear, lens distortion, rolling shutter, or parallax.

```text
read saved evidence and verify approved masks and tracking lineage
partition coordinate-pair groups using the frozen spatial rule
fit pair similarities using training coordinates only
freeze evidence hashes, split, training data, code, and settings
for each training-graph component:
    initialize a similarity tree with a fixed anchor
    jointly optimize similarities against all training edges
    retain the candidate only if numerical checks pass
evaluate initial, retained, and candidate layouts on unused coordinates
select representative chronological overlaps and worst retained withheld discrepancies
render A/B switching, checkerboards, and colored edges on identical target-frame bounds
verify inputs, masks, approvals, and frozen code remain unchanged
stop with status awaiting_approval
```

The unblended examples use the actual saved thumbnail dimensions and explicit pixel-center conversion to native coordinates. Before/after variants share the same B-image viewport. They do not add native detail. Component footprint views show relative placement; separate components have independent coordinates. No local mesh, projective warm-start refinement, every-frame registration, or final tile export is performed at this checkpoint.

`benchmarks/similarity_solver.py` exercises fixed synthetic loops with mixed image dimensions and independent known-truth grid points, including deliberate projective model mismatch. This benchmark contains no user-video measurements.

## Inputs, masks, and coordinate conventions

- Video is required; boxes, RGB, GPS, IMU, and ground truth are not required. Ground truth is not used to select preprocessing.
- FFmpeg must decode the input. This version always uses the first video stream (`v:0`); it does not offer a stream-selection argument. Audio is not analyzed. Frames must have finite, strictly increasing presentation timestamps and a constant raster size. The smallest supported preprocessing dimension is eight pixels. Missing, duplicate, or backwards timestamps are rejected.
- Frame IDs are one-based, in presentation order. Integer PTS ticks are retained when exposed by ffprobe; recorded `pts_time` is accepted when ticks are unavailable. Timestamps are actual stream PTS in seconds; `relative_seconds` is measured from the first frame. Nonzero start times and variable frame rates are supported. Times are never reconstructed from nominal FPS.
- Coordinates use the **encoded, unrotated raster**, with x increasing right and y increasing down. Rotation and sample aspect ratio are recorded, but not applied; consumers must use the same convention.
- Native 8-bit inputs use RGB8 diagnostic display samples. If the component depth is higher or uncertain, review requires `--allow-display-conversion`. These matching images do not preserve radiometric/HDR values. The source file remains unchanged.
- Color exclusion is off by default. `--exclude-chroma 32` is a specific opt-in for monochrome thermal footage containing colored graphics. It should not be applied to ordinary RGB videos by default.
- Border and box padding are fractions of the smaller image dimension. RANSAC distance thresholds scale with the image diagonal. Other detector settings remain explicit defaults and may need adjustment for a new domain.
- Masks exclude feature centers. Descriptor support can cross a mask, and missing predictions can leave moving objects unmasked.

Supply optional JSONL masks with `review --predictions /path/to/boxes.jsonl`. The canonical format uses one record per frame; repeated records for the same frame are also accepted and their boxes are accumulated:

```json
{"frame_id": 1, "timestamp_seconds": 5.0, "boxes_xywh": [[12, 24, 18, 30]]}
```

`timestamp_seconds` is optional; when present it must agree with the indexed absolute PTS. Boxes are native-pixel `[x, y, width, height]` rectangles with positive extents. `--prediction-frame-base 0` adapts zero-based IDs. The existing legacy detection rows with `source_video_frame`, `source_video_pts_seconds`, and `bbox_xywh_pixels` are also supported. No time offset is guessed. Rows outside a trimmed input require explicit `--allow-outside-boxes`, and their count is audited.

## Output contracts

| Artifact | Purpose |
|---|---|
| `frame_index.json`, `frames.jsonl`, `frame_index.sqlite` | Exact frame identity, PTS, dimensions, and relative time |
| `index.html`, `timing_overview.svg` | Timestamp visualization and frame lookup |
| `workflow.json` | Running/failed/awaiting-approval/approved states |
| `reviews/NAME/sample_plan.json` | Every selected pair, selection reason, actual lag, and skipped request |
| `reviews/NAME/config.json` | Exact review settings |
| `reviews/NAME/box_audit.json`, `reviews/NAME/mask_recipes.jsonl` | Optional mask provenance and per-frame boxes |
| `reviews/NAME/extraction.log`, `reviews/NAME/extraction_verification.json` | Extraction command, PTS checks, and hashes of original diagnostic PNGs |
| `reviews/NAME/original/` | Unchanged extracted RGB8 display samples |
| `reviews/NAME/raw/`, `reviews/NAME/clahe/`, `reviews/NAME/gaussian_clahe/` | Matching copies for the three candidates |
| `reviews/NAME/masks/`, `reviews/NAME/overlay/`, `reviews/NAME/mask_tints/` | Binary feature-center masks, full-image mask previews, and transparent report overlays |
| `reviews/NAME/pair_metrics.json`, `reviews/NAME/frame_quality.json` | Per-pair/per-frame diagnostics, including failures |
| `reviews/NAME/summary.json` | Aggregate scores, versions, limitations, provisional recommendation |
| `reviews/NAME/review.html`, `reviews/NAME/contact_sheet.png`, `reviews/NAME/sampling_timeline.svg` | Visual review |
| `selected_preprocessing.json` | Created only after explicit preprocessing approval |

Review HTML and its companion files can be copied together and opened locally or served by a static HTTP server. At stage boundaries, source identity checks compare the resolved path, file size, and modification timestamp recorded during indexing; they do not hash the complete input video. Extracted diagnostic PNGs are separately checked with SHA-256. Create a new run for a new input.

## Remaining pipeline, with one approval per stage

These are design contracts for later implementation, **not executable features in this version**:

1. **Every-frame registration:** Register each frame to nearby mapped keyframes; verify the fit and record a valid/failed status. Do not fabricate transforms across failures. Show timeline coverage and representative overlays. Ask for approval.
2. **Tile rendering:** Render from original source imagery, handle seams and moving-object masks, and preserve source provenance for each map region. Show full map and detailed tiles. Ask for approval.
3. **Bidirectional queries:** Persist frame-to-map transforms and footprints, plus a spatial index from map locations to all observing frames. Check round trips on valid regions and independently assess image correspondences; inverse-transform round trips alone only establish algebraic consistency. Show the interactive map/frame viewer. Ask for approval.

```python
# Future mapping contract, once each stage is separately implemented and approved:
for frame in all_frames:
    registration = register_to_verified_map_neighbors(frame)
    if registration.is_valid:
        H = registration.frame_to_map
        save(frame.id, frame.pts, H, inverse(H), valid_footprint(H), quality)
        spatial_index.insert(frame.id, valid_footprint(H))
    else:
        save_failure(frame.id, frame.pts, registration.reason)

def frame_pixel_to_map(frame_id, xy):
    require_valid_registration_and_pixel(frame_id, xy)
    return homogeneous_project(H[frame_id], xy)

def map_point_to_observations(map_xy):
    answers = []
    for frame_id in spatial_index.candidates(map_xy):
        xy = homogeneous_project(inverse(H[frame_id]), map_xy)
        if pixel_is_valid_and_inside(frame_id, xy):
            answers.append((frame_id, timestamp[frame_id], xy, quality[frame_id]))
    return answers
```

A map point can have many observing frames. Homographies describe a planar approximation; parallax or terrain relief may require a more suitable model. Without external scale or georeferencing, map coordinates are arbitrary map pixels, not latitude/longitude or meters.

## Verification

```bash
python /path/to/video_mosaic_pipeline/run_tests.py

# Optional: retain generated videos and HTML reports in a new directory.
python /path/to/video_mosaic_pipeline/run_tests.py \
  --artifacts /path/to/new_validation_directory \
  --report /path/to/test_report.json
```

The tests cover deterministic timestamp sampling, invalid metadata, short and sparse sequences, mask schemas, recommendation behavior, preprocessing invariants, fitting failures, and generated end-to-end videos. Integration cases include RGB landscape, grayscale portrait, a different frame rate, variable timestamps with a nonzero start, a one-frame clip, a featureless clip, and encoded rotation metadata. Tracking adds exact streaming-PTS checks, interrupted-decoder cleanup, known translations/rotations, endpoint masks, SIFT recovery, fresh direct-flow fallback, midpoint subdivision, buffer limits, featureless-interval graph breaks, and native keyframe-edge invariants. The tests also verify approval gates, refusal to overwrite a review, source preservation, and native dimensions. Synthetic fixtures validate behavior; they do not establish real-world map accuracy.

## Loop-family audit

`audit-loops --alignment RUN/alignment/REVIEW --output RUN/diagnostics/NEW_REVIEW` compares three saved-observation experiments under identical similarity geometry and inherited numeric solver settings. It does not select a final map, change masks, rerun matching, or change approval state.

The three cases are temporal links only, the full measured graph, and the full graph with a fixed subset of complete loop families removed. A family includes an accepted candidate and its corroborating support links, transitively joined whenever candidates share a support edge. Accepted-attempt provenance and saved support aliases must agree; incomplete dependency information is rejected. Shared frames or physical features alone do not define these families, so they remain statistically dependent.

Each family is assigned by the SHA256 of its canonical sorted edge identities and endpoint pairs, modulo five. Fold zero is withheld. There is no replacement fold if this leaves no usable test families. Every case uses the same pre-existing deterministic point-level training split and training-only pair initialization. All three graphs, their hashes, the source code, and settings are recorded before the first solve.

Temporal-only versus full-graph scores use exactly the same withheld temporal observations with valid mappings in both cases. Held-out family scores use all original observations belonging to the withheld edges. The full-graph result has seen training observations from those edges, so that comparison describes sensitivity to removing their constraints; it is not an unbiased comparison between two independently tested methods. Endpoints in separate components are unassessable and contribute to missing coverage, never zero error. Lower local temporal error can coexist with larger accumulated drift, so the audit does not automatically reject loop links based on that statistic.

```python
graphs, manifest = prepare_loop_audit(nodes, measured_edges, attempts, fixed_settings)
save_frozen_policy_and_all_three_training_graphs(graphs, manifest)
solutions = {}
for case in ("temporal_only", "full_graph", "family_holdout"):
    solutions[case] = solve_global_similarity(nodes, graphs[case], fixed_settings)
audit = evaluate_loop_audit(nodes, measured_edges, solutions, manifest)
write_loop_audit_review(nodes, measured_edges, solutions, audit, manifest, output)
stop_for_user_review()
```

The review includes graph timelines, individual component previews and unblended A/B, checkerboard and edge views. Pair selection is deterministic. Disconnected components have separate coordinate systems; their previews are not geographic placements. This experiment tests the graph within one 2D model and cannot establish whether camera perspective, distortion or scene relief requires a different model.

## Independent native-resolution SfM baseline

Install the optional dependency with `pip install '.[sfm]'`. The baseline pins `pycolmap==4.2.1`. `sfm-baseline --run RUN --native-cache CACHE --output NEW_OUTPUT --vocab-tree VOCABULARY --threads 2` requires the approved preprocessing/tracking lineage and the lossless native cache from alignment preparation. `CACHE` contains `native/`, `nodes.json`, `config.json`, `prepared.json`, and `decode.log.verification.json`. The command verifies the cache hashes and decoded frame identities before using every approved keyframe.

The official SIFT vocabulary is `https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin`, with SHA256 `96ca8ec8ea60b1f73465aaf2c401fd3b3ca75cdba2d3c50d6a2f6f760f275ddc`. Supply the downloaded local file explicitly. No private images are uploaded to obtain this public dependency.

Matching images and masks are regenerated from the unchanged approved preprocessing and mask recipes. The original rasters remain intact. COLMAP independently extracts SIFT and performs sequential matching with vocabulary-based loop detection; none of the earlier accepted feature pairs, image homographies or layouts are imported. There is no input resizing. COLMAP uses a pixel-corner origin with the first pixel center at `(0.5, 0.5)`; this differs by half a pixel from the pipeline's OpenCV coordinate convention. Re-extracting through COLMAP avoids incorrectly importing old feature coordinates.

The uncalibrated default is one shared `SIMPLE_RADIAL` camera per raster size, a focal seed of `1.2 * max(width, height)`, centered principal point and zero initial radial distortion. Focal length and distortion may refine; the principal point is fixed. Constant optics within each size group is an explicit assumption, not inferred proof that a video has no zoom or electronic stabilization. This initial calibration is a heuristic, not a measured sensor calibration.

Sequential matching uses ten local neighbors, vocabulary queries every ten images and fifty retrieved images per query. The CPU device, feature limit, random seeds and all resolved library options are frozen before processing. The wrapper performs no outcome-driven retries. The pinned COLMAP mapper has its own recorded initialization/registration recovery behavior, including threshold relaxation; those built-in actions are part of the baseline policy.

```python
inputs = verify_approved_native_cache_and_masks(run, native_cache)
options = resolve_and_freeze_pinned_colmap_options(inputs)
images, masks = prepare_every_approved_keyframe(inputs)
features = extract_native_colmap_sift(images, masks, options)
match_sequential_neighbors_and_retrieved_loops(features, options)
models = reconstruct_cameras_and_sparse_points(options)
report_registration_coverage_tracks_calibration_and_fitted_residuals(models)
stop_for_user_review()
```

Outputs retain the COLMAP database, sparse models, frame-name mapping, camera poses, estimated camera parameters, tracking coverage, fitted reprojection residuals, track lengths and sampled triangulation angles. Unregistered frames keep no pose. Different reconstructions have independent arbitrary scales and coordinates. Neither a low fitted reprojection error nor successful numerical reconstruction establishes physical map accuracy. These statistics are not directly comparable to the 2D audit's symmetric transfer errors. A failure to reconstruct is retained rather than hidden by changing the camera model or acceptance thresholds.

Render the standalone review with `video-mosaic-sfm-review --run NEW_OUTPUT`. It displays registration coverage and separate XY/XZ/YZ views of each sparse model. Dense terrain, surface-aware visibility, and registration of remaining video frames are later stages.


## Provisional plane preview from frozen SfM

Run `python preview_plane.py --sfm RUN/sfm/REVIEW --output RUN/projection/NEW_REVIEW --threads 4` after reviewing the SfM baseline. This separate executable preserves the earlier source files and their recorded hashes. It is a diagnostic approval checkpoint; it does not select a final map, update camera poses, change masks, register remaining frames, or advance workflow approvals. The output directory must be new and separate from source evidence.

The command verifies the SfM policy fingerprint, complete native-raster and mask hashes, saved sparse models, camera assignments and numerical poses, original algorithm sources, and the workflow. Every exported mask is also checked pixel-for-pixel against a replay of its approved preprocessing and prediction-box recipe. Supply `--run RUN --native-cache CACHE` when relocating the verified data; content identities must still match. Rendering uses the original native RGB display rasters. Matching CLAHE images are not rendered, and radiometric temperature is not recovered from encoded display imagery.

Every finite sparse point seen in at least three images is eligible for the plane fit. The fixed policy balances occupied spatial cells, normalizes distances by scene scale, samples deterministic RANSAC proposals, and reports support, residuals, and competing-plane ambiguity. A dominant plane is a provisional hypothesis, not proof of ground: roof points, walls, textureless terrain, or an inaccurate reconstruction can invalidate that interpretation. Failure to fit leaves an explicit unavailable review; it does not trigger parameter tuning or a different model automatically.

Each independent SfM model keeps its own arbitrary coordinates. The canvas is bounded by the fitted plane's recorded point support; it is not guaranteed to cover the entire video footprint. Rendering combines distortion correction and plane projection in one bilinear resampling from a native image. A pixel is usable only when every interpolation-support pixel is valid in the unchanged binary mask. This is deliberately stricter than the earlier feature-center exclusion semantics.

Sampling density is derived from projected one-pixel displacements with fixed canvas resource caps. Each covered output pixel keeps one source frame chosen from viewing incidence, projected sampling density, and distance from image center, with deterministic ties. No exposure correction or blending is used. Source IDs and valid-source counts are saved as arrays, and missing support remains transparent. Frame bounds come from a fixed projected grid; extreme nonlinear or near-horizon views can have unsampled support between grid samples. This approximation and per-frame projection availability remain visible.

Overlap diagnostics are selected before reading image intensities. A fixed chronological cap bounds the candidate-frame set for long inputs; all registered frames remain eligible for the main rendering. Spatial and temporal representatives include short and long separations. Every pair is shown in one common plane viewport with original A/B images, checkerboards, colored edges, and central detail views. Brightness changes from thermal display processing are not treated as geometric error by themselves.

Shared-landmark plane-transfer residuals reproject each pair's retained SfM observations through the fitted plane in both directions. Their camera parameters were fitted to those observations, so these are conditional plane-approximation diagnostics, not held-out ground-truth accuracy. Missing projections contribute to missing coverage rather than zero error.

```python
inputs = verify_frozen_sfm_native_rasters_masks_and_workflow()
freeze_plane_and_rendering_policy_before_fitting()
for model in inputs.independent_models:
    plane = fit_spatially_balanced_provisional_plane(model.points_with_at_least_three_views)
    if plane.valid:
        pairs = select_overlaps_by_fixed_geometry_and_time_rules(model, plane)
        preview = render_original_frames_with_fixed_cameras_and_masks(model, plane)
        diagnostics = render_unblended_pairs_and_measure_plane_transfer(pairs)
    else:
        record_unavailable_plane(model)
write_review_and_verify_inputs_unchanged()
stop_for_user_review()
```

The review must establish whether the planar rendering is useful before a later stage considers a varying-height surface, remaining-frame localization, tile export, or bidirectional surface-aware queries.

## Interactive map, registered frames, and prediction overlays

`python serve_map.py --projection RUN/projection/REVIEW --predictions PREDICTIONS.jsonl --output NEW_EXPLORER --video DISPLAY.mp4 --video-manifest DISPLAY.verification.json --port 18788` starts a local explorer at `http://127.0.0.1:18788`. The output directory must be new on the first launch. Add `--reuse` to restart an existing explorer only when its frozen input hashes and playback proof still match; this regenerates the UI without refitting or rerendering the map. Omit both video arguments to inspect exact cached keyframes without playback. The server binds only to the loopback interface and serves explicitly registered assets.

Map clicks project the selected plane point into every registered camera in its reconstruction model. Results retain frames whose prediction masks excluded that pixel from stitching, and distinguish geometric coverage from mapping-mask eligibility and the single displayed source. Click a result to inspect its exact original image and seek its indexed video timestamp. Click the native image to project back to the map. Canvas coordinates use pixel edges; OpenCV sampling uses pixel centers; the conversion to COLMAP coordinates is explicit.

The prediction adapter accepts JSONL observations with one-based frame IDs, actual presentation timestamps, pixel XYWH boxes, and object IDs. Its defaults are `source_video_frame`, `source_video_pts_seconds`, `bbox_xywh_pixels`, and `trajectory_id`; override these using `--frame-field`, `--timestamp-field`, `--box-field`, and `--id-field`. Timestamps are validated against the frame index within half its time-base tick. Rows beyond the approved trim are counted and excluded. Class labels and confidence scores are retained only when supplied; otherwise overlays use track IDs and no invented confidence. The adapter does not infer trim offsets or replace predictions with ground truth.

Each box is clipped to its native raster, then its perimeter is sampled with nine points per edge (32 distinct points total). The existing distortion-aware camera rays intersect the unchanged plane. Invalid intersections leave gaps. These outlines are projected detection rectangles, not segmentation boundaries or physical 3D object footprints. Selected-frame and all-mapped-frame modes, with time filters, keep different observations distinguishable. Boxes on unregistered frames have no map placement.

Playback requires a manifest with `timestamps_verified: true`, `sha256`, `frame_index_sha256`, `frame_count`, `width`, and `height` matching the current video and index. A playback proxy must retain source presentation timestamps, frame count and raster dimensions; it is never used for geometric fitting or native frame inspection. The server supports HTTP byte ranges for seeking. Playback between registered keyframes does not invent camera poses. The `How it works` tab contains the interview guide, equations, pseudocode, assumptions and practice questions.

```python
verify_frozen_projection_and_input_identities()
predictions = normalize_and_validate_frame_timestamps(input_predictions, frame_index)
for model in independently_reconstructed_models:
    project_registered_frame_box_perimeters_onto_existing_plane(predictions, model)
on_map_click:
    plane_point = map_raster_to_plane_point(click)
    hits = project_into_every_registered_camera(plane_point)
    report_geometric_hits_including_mapping_mask_exclusions(hits)
on_frame_click:
    map_point = intersect_camera_ray_with_existing_plane(click)
serve_exact_cached_frames_and_verified_video_timestamps()
```
