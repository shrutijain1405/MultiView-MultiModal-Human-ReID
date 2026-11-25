from __future__ import annotations

from html import escape
from pathlib import Path


def write_interview_guide(path, meta):
    count = meta['counts']
    body = r'''<h1>From a thermal video to a map you can query</h1>
<p class="lead">We estimated how the camera moved from repeated visual landmarks, reconstructed sparse 3D geometry, fitted a provisional surface, and projected original video imagery onto that surface. The same camera geometry connects map points and video pixels in both directions.</p>
<nav><a href="#pitch">Interview pitch</a><a href="#basics">Basics</a><a href="#pipeline">Pipeline</a><a href="#math">Geometry</a><a href="#lookup">Interactive lookup</a><a href="#tradeoffs">Tradeoffs</a><a href="#questions">Practice questions</a></nav>
<h2 id="pitch">A 60-second explanation</h2>
<blockquote>I built an offline mapping pipeline for a downward-looking thermal UAV video without GPS, IMU, RGB, or measured camera calibration. I indexed actual frame timestamps, used approved exclusion masks and contrast-enhanced copies for matching, and selected keyframes. A COLMAP structure-from-motion baseline matched nearby views and retrieved revisits, then estimated camera poses, intrinsics, and sparse 3D landmarks together. I fitted a robust, spatially balanced plane and projected original image pixels onto it. Each output pixel retains its source-frame identity. The explorer projects a clicked map point into registered cameras to retrieve relevant video timestamps, and projects detection-box outlines back onto the plane. It produces a useful relative map, while explicitly retaining holes, unregistered frames, and the limits of a single-plane approximation.</blockquote>
<p>Be precise about ownership: the wrapper, indexing, review stages, masking integration, plane renderer, provenance, queries, and UI are our pipeline. SIFT extraction, incremental reconstruction, and bundle adjustment in the final baseline are supplied by COLMAP.</p>
<h2 id="basics">The basic ideas</h2>
<dl><dt>Image coordinates</dt><dd>A location in a frame, measured in pixels. Two frames can see the same physical point at different pixel locations.</dd>
<dt>Camera intrinsics</dt><dd>How a camera turns a direction into a pixel: focal length, principal point, and lens distortion. They are different from where the camera is located.</dd>
<dt>Camera pose</dt><dd>The camera's rotation and translation relative to the reconstructed scene. Six degrees of freedom: three rotational and three translational.</dd>
<dt>Landmark</dt><dd>A scene point observed in multiple images. Matching its observations connects cameras; triangulation estimates its 3D position.</dd>
<dt>Structure from motion, or SfM</dt><dd>Recovering camera geometry and scene structure from overlapping images. Here the output is a sparse collection of landmarks and camera poses, not a dense terrain model. <a href="https://colmap.github.io/tutorial.html">COLMAP tutorial</a>.</dd>
<dt>Keyframe</dt><dd>A selected video frame used to represent a view without processing every highly redundant neighboring frame in reconstruction.</dd>
<dt>Plane map</dt><dd>A 2D coordinate system on a fitted plane in the reconstruction. It is not latitude/longitude, and its units are not measured meters.</dd></dl>
<h2 id="pipeline">What we actually did</h2>
<div class="flow"><span>Actual timestamps</span><b>→</b><span>Masks + matching copies</span><b>→</b><span>Keyframes</span><b>→</b><span>SfM cameras + points</span><b>→</b><span>Provisional plane</span><b>→</b><span>Original-image map</span><b>→</b><span>Queries + boxes</span></div>
<ol class="steps"><li><strong>Preserve frame identity.</strong> We used the approved trimmed input. FFprobe supplied presentation timestamps and native image dimensions. IDs are one-based presentation-order IDs. We kept the same coordinate system and did not reconstruct timing from nominal FPS. This matters because a video can contain missing or irregular presentation intervals.</li>
<li><strong>Prepare images for matching.</strong> The approved matching variant uses CLAHE with clip limit 2.0 and an 8×8 tile grid. CLAHE improves local contrast; clipping limits histogram peaks to reduce excessive contrast amplification. The raw source images are retained. The approved border, prediction-box and colored-overlay exclusions help keep feature centers off unsuitable regions. Masking detections is a heuristic: it can remove static objects and cannot guarantee every moving object is excluded. Enhancement does not create new geometric information or recover temperature. <a href="https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html">OpenCV histogram equalization and CLAHE</a>.</li>
<li><strong>Select and review keyframes.</strong> Earlier motion tracking and verified intermediate links produced the approved keyframe set. Those choices follow recorded automatic rules. Low-texture gaps and failed matching remain visible; the pipeline does not force unsupported connections.</li>
<li><strong>Run an independent native-resolution SfM baseline.</strong> COLMAP 4.2.1 extracts SIFT on the approved matching copies. Local sequential matching uses ten neighboring images. Vocabulary retrieval queries every ten images and proposes fifty candidates per query, allowing distant-in-time views of the same place to connect. Retrieval proposes hypotheses; geometric verification decides which matches are compatible. The old 2D homographies were not imported into this reconstruction.</li>
<li><strong>Estimate cameras and sparse points jointly.</strong> Incremental SfM initializes a reconstruction, registers additional images using landmark correspondences, triangulates more points, and refines camera/point parameters through bundle adjustment. Our baseline uses one shared SIMPLE_RADIAL camera per raster-size group; focal length and radial distortion can refine, while the principal point stays centered. Shared optics is an assumption, not proof that there is no zoom or electronic stabilization.</li>
<li><strong>Fit a provisional surface.</strong> Use finite sparse points seen in at least three images. Normalize distances by the scene's 90th-percentile radius. Balance spatial cells so a highly textured patch does not dominate solely through its point count. With seed 0, test 2,048 nondegenerate three-point plane proposals, use a distance threshold of 2% of scene scale, and refine the chosen support by weighted total least squares for at most three passes. Report competing-plane evidence rather than pretending the largest support automatically means ground.</li>
<li><strong>Render the original imagery.</strong> For each map pixel, project its plane point into cameras. Correct perspective and radial distortion in one inverse-mapping operation, then bilinearly sample an original image. A candidate requires valid interpolation support in the unchanged mask. A geometric score considers viewing incidence, estimated projected sampling density, and distance from image center. Keep one source per map pixel, with deterministic ties. Save the source-ID and coverage arrays. Leave unsupported pixels transparent.</li>
<li><strong>Inspect geometric agreement separately from appearance.</strong> Twelve pairs were selected using geometry and temporal coverage before loading their intensities. A/B images, checkerboards, colored edges, and shared-landmark transfer residuals expose disagreement a sharp single-source mosaic may hide. We did not adjust settings after looking at the output.</li>
<li><strong>Add the explorer.</strong> Reuse the frozen cameras and plane. Map clicks search registered views, frame buttons seek the actual video timestamps, frame clicks project back to the map, and detection outlines use the same inverse projection. None of these UI operations refits the map.</li></ol>
<h2 id="math">The geometry, one equation at a time</h2>
<p>Let <code>X</code> be a world point and <code>R, t</code> map world coordinates into a camera. Then:</p>
<pre>X_camera = R X + t
C_camera_in_world = −Rᵀ t
x = X_camera.x / X_camera.z
y = X_camera.y / X_camera.z
r² = x² + y²
x_distorted = x (1 + k r²)
y_distorted = y (1 + k r²)
pixel = (f x_distorted + cx, f y_distorted + cy)</pre>
<p>Points behind the camera or outside the valid distortion domain are rejected. SIMPLE_RADIAL has four parameters: <code>f, cx, cy, k</code>. COLMAP stores world-to-camera poses, so the camera position is not simply <code>t</code>. <a href="https://colmap.github.io/format.html">COLMAP output conventions</a>.</p>
<p>Bundle adjustment reduces disagreement between measured feature locations and projections predicted by cameras and 3D landmarks:</p>
<pre>minimize over cameras, calibration, and 3D points:
    Σ observed(i,j) ρ( ‖ measured_pixel[i,j] − project(camera[i], point[j]) ‖² )</pre>
<p>This is the general bundle-adjustment objective. In the pinned baseline, local bundle adjustment uses a soft-L1 loss; global bundle adjustment uses ordinary squared residuals on retained observations. COLMAP's observation filtering is separate from the loss. A small fitted error means consistency with the observations used for fitting; it is not independent proof of map accuracy.</p>
<p>The fitted plane has normal <code>n</code>, offset <code>d</code>, origin <code>O</code>, and orthonormal in-plane axes <code>u, v</code>:</p>
<pre>n · X + d = 0
X(U,V) = O + U u + V v</pre>
<p>To map an image point back onto this plane, invert the radial distortion and intrinsics to obtain a camera ray <code>q</code>. Transform its direction to world coordinates and intersect it with the plane:</p>
<pre>C = −Rᵀ t
direction = Rᵀ q
λ = −(n · C + d) / (n · direction)
X = C + λ direction
U = (X − O) · u
V = (X − O) · v</pre>
<p>Reject a nearly parallel ray, invalid radial inverse, nonfinite intersection, or intersection behind the camera. There is no unique depth from one image pixel alone; the plane supplies the missing surface constraint.</p>
<p>For a pinhole camera and a plane, this mapping can be written as a homography, a 3×3 matrix defined up to scale with eight degrees of freedom. Radial distortion is nonlinear, so our implementation uses the camera model plus ray/plane geometry instead of treating raw distorted pixels as a pure homography. <a href="https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html">OpenCV homography tutorial</a>.</p>
<h2 id="lookup">How clicking the map works</h2>
<pre>on_map_click(raster_x, raster_y):
    U = minimum_U + raster_x * plane_units_per_pixel
    V = minimum_V + raster_y * plane_units_per_pixel
    X = O + U*u + V*v
    results = []
    for each registered camera in the selected model:
        pixel, valid = project(X, camera)
        if valid and pixel lies inside the native image:
            results.append(frame_id, indexed_timestamp, pixel, mask_status)
    rank the displayed source first, then by distance from image center
    show relevant frames and let the user seek their timestamps</pre>
<p>Two sets must stay distinct: a camera may geometrically see the plane point even when its pixel was excluded from stitching by a prediction mask. The explorer retains that frame and labels the exclusion. It also distinguishes the single displayed source from the many other projected views. This is a camera-footprint lookup; occlusion by buildings, vehicles or vegetation is not modeled.</p>
<p>The native frame image is the exact cached keyframe. The browser video is a timestamp-verified display proxy and may stop at a nearby decoded presentation time during seeking. Playback between registered frames does not create a camera pose, and the selected-frame map overlays remain tied to that explicit registered frame.</p>
<h2>How predicted boxes are overlaid</h2>
<pre>for each prediction on a registered frame:
    join to the actual indexed frame and validate its timestamp
    preserve the native box and track identity
    clip its outline to the native image rectangle
    sample a fixed number of points along each edge
    undistort each point and intersect its camera ray with the plane
    convert plane coordinates to map raster coordinates
    draw valid outlines; keep gaps where the projection is invalid</pre>
<p>Distortion makes straight image-box edges curve after projection, so a sampled outline is preferable to transforming only four corners. The resulting polygon is the projection of a 2D detection rectangle onto the plane. It is not a physical footprint, a segmentation mask, or a reconstruction of an object's 3D extent. Elevated objects can be displaced, and a moving object's observations at different times stay separate. These predictions supply track IDs but no semantic class labels or confidence scores.</p>
<h2 id="tradeoffs">What improved, and what remains uncertain</h2>
<p>The final approach estimates cameras and landmarks in one reconstruction before choosing a rendering surface. Earlier pairwise 2D alignments had a more restrictive geometric model and could accumulate inconsistency. Global SfM and nonlocal matches provide a different mechanism for maintaining consistency. We did not run a controlled ablation proving exactly which change caused the visual improvement.</p>
<table><thead><tr><th>Question</th><th>Answer for this implementation</th></tr></thead><tbody>
<tr><td>Is this SLAM?</td><td>It shares feature matching, geometric verification, revisit constraints, and joint optimization ideas with visual SLAM. It is an offline SfM reconstruction and renderer, not a real-time tracking/localization system.</td></tr>
<tr><td>Can it return meters or GPS coordinates?</td><td>No. Monocular reconstruction lacks metric scale and geographic alignment without additional constraints. The coordinate frame and scale are arbitrary.</td></tr>
<tr><td>Why not average all images?</td><td>Averaging can blur misaligned structure and moving objects. One-source rendering preserves local detail, but creates visible seams and can conceal disagreement; that is why overlap diagnostics are retained.</td></tr>
<tr><td>Why do objects still look distorted?</td><td>The surface is planar, while objects and terrain may have height. Camera calibration error, residual pose error, motion and thermal appearance changes can also contribute. The current evidence does not isolate a single cause.</td></tr>
<tr><td>Does passing tests prove accuracy?</td><td>No. Tests and audits check implementation, coordinate conventions, masks, identities and calculations. Independent geographic accuracy would require external evidence.</td></tr>
<tr><td>Does this generalize to every thermal video?</td><td>The steps and defaults are reusable; success is not guaranteed. Texture, overlap, parallax, stable optics and sufficient static structure matter. Failures remain explicit rather than being repaired through manual scene-specific tuning.</td></tr>
<tr><td>What is still needed for the original full-video goal?</td><td>Localize remaining video frames against the map, validate those poses, and build complete temporal/spatial indexes. A varying-height surface may be needed where the planar approximation is inadequate.</td></tr>
</tbody></table>
<h2 id="questions">Interview questions to practice</h2>
<details><summary>Why is a single image insufficient to recover a 3D point?</summary><p>A pixel identifies a viewing ray, not a distance along that ray. Multiple views with parallax can triangulate depth; alternatively a known surface can constrain the ray intersection.</p></details>
<details><summary>What is the difference between matching and geometric verification?</summary><p>Appearance similarity proposes correspondences. A geometric model tests whether those correspondences can jointly arise from compatible camera views. Descriptor similarity alone can confuse repeated patterns.</p></details>
<details><summary>How do RANSAC and bundle adjustment differ?</summary><p>RANSAC seeks a model supported by a consensus despite outliers. Bundle adjustment continuously optimizes camera and landmark parameters to reduce reprojection error. Here RANSAC also fits the later provisional plane; that is separate from SfM's match verification.</p></details>
<details><summary>Why use nonconsecutive matches?</summary><p>A revisit connects distant times through shared scene evidence. That can constrain accumulated drift, but a false revisit can damage the reconstruction, so retrieval must be followed by verification.</p></details>
<details><summary>Why do coordinate conventions matter?</summary><p>COLMAP's first pixel center is at (0.5,0.5); OpenCV sampling uses (0,0). Browser canvas coordinates refer to pixel edges. The implementation converts explicitly rather than silently introducing a half-pixel offset.</p></details>
<details><summary>What would you evaluate next?</summary><p>Separate coverage, correspondence quality, camera stability, surface-model adequacy, and final alignment. Use automatically selected held-out evidence or independent ground references where available. Measure failure coverage as well as residuals on successful observations.</p></details>
'''
    descriptions = []
    for model in meta.get('projection_diagnostics', []):
        if model.get('support_fraction') is not None:
            descriptions.append(f'Model {model["model_id"]}: plane support {model["support_points"]:,} / '
                f'{model["eligible_points"]:,} eligible points ({model["support_fraction"]:.2%}; '
                f'{model["weighted_support_fraction"]:.2%} spatially balanced).')
        errors = model.get('pair_median_disagreements_px', [])
        if errors:
            descriptions.append(f'Available pair median plane-transfer disagreements range from {min(errors):.2f} '
                                f'to {max(errors):.2f} pixels.')
    statistics = (f'<aside>Current explorer: {count["video_frames"]:,} indexed video frames, '
                  f'{count["registered_keyframes"]:,} registered keyframes, '
                  f'{count["projected_prediction_observations"]:,} projected detection observations. '
                  + escape(' '.join(descriptions)) + ' '
                  'These are fitted-observation diagnostics, not ground-truth accuracy.</aside>')
    html = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Thermal mapping interview guide</title><style>
body{margin:0 auto;padding:32px;max-width:1040px;background:#101923;color:#e8edf4;font:16px/1.65 system-ui,sans-serif}h1{font-size:34px;line-height:1.2}h2{margin-top:48px;color:#a9d9ff}p,li,dd{max-width:94ch}a{color:#8ed8ff}nav{display:flex;gap:18px;flex-wrap:wrap}pre{overflow:auto;white-space:pre-wrap;background:#09121d;border:1px solid #34485e;border-radius:10px;padding:20px;font-size:14px}code{color:#c2e6ff}blockquote,aside{border-left:4px solid #7fcbbd;padding:18px 24px;background:#1b2b39;margin:28px 0}.lead{font-size:19px}dt{font-weight:bold;color:#c9e1f8;margin-top:18px}dd{margin-left:0}.steps>li{margin:22px 0}.flow{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.flow span{padding:10px 14px;background:#253c4c;border-radius:8px}table{border-collapse:collapse;width:100%}th,td{text-align:left;vertical-align:top;padding:15px;border-bottom:1px solid #34485e}th{color:#b6dcf5}details{padding:15px;border-bottom:1px solid #34485e}summary{cursor:pointer;font-weight:bold}@media(max-width:600px){body{padding:18px}h1{font-size:28px}th,td{padding:8px}}
</style></head><body>'''+body.replace('<h2 id="basics">', statistics+'<h2 id="basics">', 1)+'</body></html>'
    target = Path(path)
    target.write_text(html)
    return target
