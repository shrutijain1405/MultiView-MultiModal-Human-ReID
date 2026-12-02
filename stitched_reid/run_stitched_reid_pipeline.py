import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .appearance_data import read_scores, validate_score_coverage
from .metrics import read_retained, sha256


STAGES = ("stitch", "project", "dbscan", "visual-grouping", "backfill")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RECOVERY_CONFIDENCE = 0.70
STANDALONE_SIMILARITY = 0.85
FILL_DIRECTORY = "geometric-fill-reference-auto"


def read_json(path):
    return json.loads(path.read_bytes())


def run_module(environment, module, *options, executable=sys.executable):
    subprocess.run([str(executable), "-m", module, *map(str, options)], env=environment, check=True)


def export_projections(registration, views, output, environment, threads, ffmpeg):
    for component in registration["components"].values():
        if component["coordinate_group"] is None:
            continue
        view = views[component["view"]]
        model = component["model_id"]
        plane = view / "projection" / "plane"
        directory = output / view.name / f"model_{model:03d}"
        localization = view / "localization"
        if read_json(localization / "policy.json")["reference_model_id"] != model:
            localization = directory / "localization"
            if not (localization / "summary.json").is_file():
                run_module(environment, "thermal_mosaic.workflow", "localize",
                           "--run", view, "--sfm", view / "sfm" / "colmap", "--plane", plane,
                           "--model-id", model, "--output", localization, "--threads", threads, "--ffmpeg", ffmpeg)
        run_module(environment, "stitched_reid.export_component_tracklets",
                   "--run", view, "--localization", localization, "--plane", plane,
                   "--output", directory / "all_projected_tracklets.jsonl")


def run_visual_grouping(args, run, groups, views, main, label_options, environment):
    embedded = args.appearance_cache.resolve(strict=True) if args.appearance_cache is not None else run
    manifest = embedded / "crops" / "manifest.json"
    embeddings = embedded / "embeddings" / "anythermal.json"
    if args.appearance_cache is None:
        run_module(environment, "stitched_reid.prepare_tracklet_recovery_crops",
                   "--groups", groups, "--scores", args.scores, "--view-a", views["A"], "--view-b", views["B"],
                   "--output", run / "crops", "--main-island", main, "--threads", args.threads, "--ffmpeg", args.ffmpeg)
    document = read_json(manifest)
    if document.get("confidence_threshold", 0.0) != 0.0:
        raise ValueError("Rebuild appearance artifacts from the complete size-filtered trajectory set.")
    if (document["source_groups_sha256"] != sha256(groups) or document["qwen_scores_sha256"] != sha256(args.scores)
            or document["crops_per_tracklet"] != 5 or document["crop_bbox_dimension_scale"] != 1.0):
        raise ValueError("Appearance artifacts do not match the final spatial groups, scores, and crop policy.")
    for label, view in views.items():
        source = document["source_views"][label]
        if source["crops"]:
            checks = {"observations_sha256": view / "tracklets" / "observations.jsonl",
                      "frame_index_sha256": view / "frame_index.json"}
            for digest, path in checks.items():
                if source.get(digest) != sha256(path):
                    raise ValueError(f"Appearance artifacts for view {label} do not match {path.name}.")
    if document["groups"] and args.appearance_cache is None:
        if args.anythermal is None:
            raise ValueError("--anythermal is required when producing new embeddings.")
        run_module(environment, "stitched_reid.embed_group_appearance_crops", "--manifest", manifest,
                   "--output", embeddings, "--anythermal", args.anythermal, "--threads", args.threads,
                   executable=args.encoder_python)
    run_module(environment, "stitched_reid.evaluate_tracklet_recovery", "--groups", groups,
               "--manifest", manifest, "--embeddings", embeddings, "--main-island", main,
               "--view-a-retained", views["A"] / "tracklets" / "observations.jsonl",
               "--view-b-retained", views["B"] / "tracklets" / "observations.jsonl",
               "--force-recovery-above-confidence", RECOVERY_CONFIDENCE, "--standalone-threshold",
               STANDALONE_SIMILARITY, "--output", run / "comparison.json", "--final-groups",
               run / "final-groups.json", *label_options)


def main():
    parser = argparse.ArgumentParser(description="Merge mapped views, group trajectories, and backfill detections.")
    for flag in ("mapped-views", "scores", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--anythermal", type=Path)
    parser.add_argument("--appearance-cache", type=Path,
                        help="Reuse a visual-grouping directory with a matching appearance manifest and embeddings.")
    parser.add_argument("--pipeline-repo", type=Path, default=PACKAGE_ROOT)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--view-a-labels", type=Path)
    parser.add_argument("--view-b-labels", type=Path)
    parser.add_argument("--evaluation-dataset", type=Path, help="Evaluate final boxes against these annotated views.")
    parser.add_argument("--reference")
    parser.add_argument("--encoder-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--start", choices=STAGES, default=STAGES[0])
    args = parser.parse_args()
    if args.threads < 1 or (args.view_a_labels is None) != (args.view_b_labels is None):
        parser.error("Use a positive thread count and supply either both view label files or neither.")

    workspace = args.workspace.resolve(strict=True)
    output = args.output.resolve()
    mapped_views = args.mapped_views.resolve(strict=True)
    views = {label: (mapped_views / f"view-{label.lower()}").resolve(strict=True) for label in ("A", "B")}
    if not output.is_relative_to(workspace) or output.is_relative_to(mapped_views):
        parser.error("Write the merged run inside the workspace, in a separate directory from the per-view runs.")
    labels = {"A": args.view_a_labels, "B": args.view_b_labels} if args.view_a_labels else {}
    if args.start != "backfill":
        tracklets = set().union(*(read_retained(label, path / "tracklets" / "observations.jsonl")
                                  for label, path in views.items()))
        try:
            validate_score_coverage(tracklets, read_scores(args.scores, views))
        except ValueError as error:
            parser.error(str(error))
    label_options = [item for label, path in labels.items() for item in (f"--view-{label.lower()}-labels", path)]
    registration_dir = output / "registration"
    registration_path = registration_dir / "registration.json"
    projections = output / "components"
    comparison = output / "comparison"
    visual = output / "visual-grouping"
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    paths = (str(PACKAGE_ROOT), str(args.pipeline_repo.resolve(strict=True)), environment.get("PYTHONPATH"))
    environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(filter(None, paths)))

    def invoke(module, *options):
        run_module(environment, f"stitched_reid.{module}", *options)

    for stage in STAGES[STAGES.index(args.start):]:
        print(f"Stitched Re-ID · {stage}", flush=True)
        if stage == "stitch":
            inputs = [item for label, view in views.items() for item in ("--view", f"{label}={view}")]
            reference = ("--reference", args.reference) if args.reference else ()
            invoke("register_component_maps", *inputs, "--output", registration_dir, "--threads", args.threads, *reference)
        elif stage == "project":
            export_projections(read_json(registration_path), views, projections, environment, args.threads, args.ffmpeg)
        elif stage == "dbscan":
            observations = [item for label, view in views.items()
                            for item in ("--view", label, view / "tracklets" / "observations.jsonl")]
            spatial_label_options = [item for label, path in labels.items() for item in ("--labels", label, path)]
            videos = {label: Path(read_json(view / "frame_index.json")["video_path"]).resolve()
                      for label, view in views.items()}
            media = [item for label, path in videos.items() if path.is_relative_to(workspace)
                     for item in ("--video", label, path)]
            invoke("cluster_registered_tracklets", "--workspace", workspace, "--candidate-root", projections,
                   "--registration", registration_path, "--output", comparison, *observations, *spatial_label_options, *media)
        elif stage == "visual-grouping":
            main = read_json(registration_path)["reference_component"]
            run_visual_grouping(args, visual, comparison / "groups.json", views, main, label_options, environment)
        elif stage == "backfill":
            fill = visual / FILL_DIRECTORY
            final_groups = visual / "final-groups.json"
            invoke("project_group_gap_boxes", "--spatial", output, "--rebuilt", mapped_views,
                   "--final-groups", final_groups, "--output", fill)
            if args.evaluation_dataset is not None:
                invoke("evaluate_projected_gap_boxes", "--dataset", args.evaluation_dataset, "--filtered", mapped_views,
                       "--spatial", output, "--final", final_groups, "--generated", fill / "boxes.jsonl",
                       "--output", fill, *label_options)


if __name__ == "__main__":
    main()
