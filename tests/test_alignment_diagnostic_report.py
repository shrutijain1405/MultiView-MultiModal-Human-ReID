import ast
import copy
import io
import json
from pathlib import Path
import re
import tempfile
import tokenize
import unittest
import xml.etree.ElementTree as ET

from thermal_mosaic.alignment_diagnostic_report import _residual_plot, _timeline, write_alignment_diagnostic_report


def stats(value, available=True):
    return {"available": available, "count": 8, "valid_count": 8 if available else 0,
            "valid": available, "median_fraction": value, "p90_fraction": value,
            "median_px": value*100 if value is not None else None,
            "p90_px": value*100 if value is not None else None, "rmse_px": value*100 if value is not None else None}


def fixture():
    residuals = {"direct": stats(.002), "initial": stats(.01), "published": stats(.01), "candidate": stats(.005)}
    return {
        "schema_version": 1, "validation": {"valid": True, "warnings": []},
        "components": [{"component_id": "A", "count": 2, "node_ids": [4, 8],
            "start_seconds": 10, "end_seconds": 20, "status": "initialization_only",
            "initialization_model": "similarity", "optimization": {"attempted": True,
                "success": False, "accepted": False, "nfev": 200, "message": "Evaluation budget reached"},
            "residuals": residuals}],
        "frames": [{"frame_id": 4, "component_id": "A", "relative_seconds": 10,
                    "incident_edge_count": 1, "residuals": residuals},
                   {"frame_id": 8, "component_id": "A", "relative_seconds": 20,
                    "incident_edge_count": 1, "residuals": {"direct": stats(.003),
                    "initial": stats(.02), "published": stats(.02), "candidate": stats(None, False)}}],
        "edges": [{"edge_id": "edge-x", "a": 4, "b": 8, "a_time_seconds": 10,
                   "b_time_seconds": 20, "candidate_accepted": False, "residuals": residuals}],
        "worst_edges": [{"component_id": "A", "published": ["edge-x"], "candidate": ["edge-x"]}],
        "selected_pairs": [{"edge_id": "edge-x", "a": 4, "b": 8,
                            "width_a": 200, "height_a": 100, "width_b": 400, "height_b": 200,
                            "points_a": [[150, 25], [20, 80]], "points_b": [[300, 50], [40, 160]],
                            "residuals": residuals, "point_diagnostics": {"published": {
                                "available": True, "forward_vectors_px": [[4, -3], None],
                                "backward_vectors_px": [[-2, 1.5], None]}}}],
        "assets": {"4": {"thumbnail_path": "assets/frame_4.jpg", "width": 200, "height": 100}},
        "connectivity": {"timeline_runs": [{"component_id": "A", "start_frame_id": 4,
                            "end_frame_id": 8, "start_seconds": 10, "end_seconds": 20, "keyframe_count": 2}],
                         "boundaries": [], "cross_component_pairs": [], "cross_component_attempts": []},
        "policy": {"worst_rank": "p90_fraction", "new_thresholds": False},
        "recorded_alignment_settings": {"max_points_per_edge": 64},
        "provenance": {"solution_sha256": "abc123"}, "limitations": ["No independent ground truth."]}


def embedded(path):
    return json.JSONDecoder().raw_decode(path.read_text().split("<script>const DATA=", 1)[1])[0]


class AlignmentDiagnosticReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="alignment-diagnostic-report-")
        self.out = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_residual_plot_uses_endpoint_time_and_percent_without_zero_filling_candidate(self):
        svg = _residual_plot(fixture()["frames"], "p90_fraction")
        root = ET.fromstring(svg)
        ns = {"s": "http://www.w3.org/2000/svg"}
        groups = {g.attrib["data-variant"]: g for g in root.findall("s:g", ns)}
        self.assertEqual(len(groups["candidate"].findall("s:circle", ns)), 1)
        published = groups["published"].findall("s:circle", ns)
        self.assertEqual([float(c.attrib["cx"]) for c in published], [100.0, 1050.0])
        self.assertEqual([c.attrib["data-frame"] for c in published], ["4", "8"])
        self.assertLess(float(published[1].attrib["cy"]), float(published[0].attrib["cy"]))
        self.assertIn("1% of diagonal", published[0].find("s:title", ns).text)
        self.assertEqual(len(groups["initial"].findall("s:circle", ns)), 2)
        self.assertNotIn("polyline", svg)

    def test_timeline_keeps_disjoint_runs_separate(self):
        components = [{"component_id": "A"}, {"component_id": "B"}]
        runs = [{"component_id": "A", "start_seconds": 0, "end_seconds": 1},
                {"component_id": "B", "start_seconds": 1.5, "end_seconds": 2.5},
                {"component_id": "A", "start_seconds": 3, "end_seconds": 4}]
        root = ET.fromstring(_timeline(components, runs))
        bars = [e for e in root.iter() if "data-component" in e.attrib]
        self.assertEqual([r.attrib["data-component"] for r in bars], ["A", "B", "A"])
        self.assertEqual(float(bars[0].attrib["width"]), 230)
        self.assertEqual(bars[0].attrib["y"], bars[2].attrib["y"])
        self.assertGreater(float(bars[2].attrib["x"]), float(bars[0].attrib["x"])+float(bars[0].attrib["width"]))

    def test_rescaling_hooks_preserve_exact_raw_values_and_axis_tick_positions(self):
        frames = fixture()["frames"]
        before = copy.deepcopy(frames)
        svg = ET.fromstring(_residual_plot(frames, "p90_fraction"))
        circles = [e for e in svg.iter() if "data-residual-value" in e.attrib]
        observed = [(int(e.attrib["data-frame"]), float(e.attrib["data-residual-value"])) for e in circles]
        expected = [(row["frame_id"], s["p90_fraction"]) for row in frames
                    for s in row["residuals"].values() if s["available"]]
        self.assertCountEqual(observed, expected)
        ticks = [e for e in svg.iter() if e.attrib.get("class") == "residual-y-label"]
        self.assertEqual([int(e.attrib["data-tick-index"]) for e in ticks], list(range(6)))
        self.assertEqual([float(e.attrib["y"]) for e in ticks], [276, 232, 188, 144, 100, 56])
        self.assertEqual(frames, before)

    def test_report_preserves_all_attempts_native_coordinates_and_input(self):
        report = fixture()
        report["connectivity"]["cross_component_attempts"] = [
            {"a": i, "b": i+1, "component_a": "A", "component_b": "B", "accepted": False,
             "reason": "coverage", "settings": {"min_cells": 6}} for i in range(58)]
        before = copy.deepcopy(report)
        path = write_alignment_diagnostic_report(report, self.out)
        payload = embedded(path)
        self.assertEqual(report, before)
        self.assertEqual(len(payload["connectivity"]["cross_component_attempts"]), 58)
        self.assertEqual(payload["selected_pairs"], report["selected_pairs"])
        self.assertEqual(payload["assets"]["4"]["width"], 200)
        document = path.read_text()
        self.assertIn("Numerical convergence: no", document)
        self.assertIn("Candidate: <b>not accepted</b>", document)
        self.assertIn("initialization_only", document)
        self.assertIn("residuals of matches involving each keyframe", document)
        self.assertNotRegex(document, r'<(?:script|link)[^>]+(?:src|href)="https?://')

    def test_escaping_and_asset_safety_do_not_create_active_external_resources(self):
        report = fixture()
        hostile = '</script><img src="https://evil.invalid/x" onerror="alert(1)">'
        report["components"][0]["optimization"]["message"] = hostile
        report["provenance"]["path"] = hostile
        report["assets"] = {"4": {"thumbnail_path": "https://evil.invalid/x"},
                            "8": {"thumbnail_path": "../private.png"},
                            "9": {"thumbnail_path": "assets/safe image.jpg"}}
        report["bridge_examples"] = [{"a": 4, "b": 8, "preview_path": "javascript:alert(1)"}]
        path = write_alignment_diagnostic_report(report, self.out)
        document = path.read_text()
        self.assertNotIn(hostile, document)
        self.assertIn("&lt;/script&gt;", document)
        self.assertIn("\\u003c/script", document)
        payload = embedded(path)
        self.assertIsNone(payload["assets"]["4"]["thumbnail_path"])
        self.assertIsNone(payload["assets"]["8"]["thumbnail_path"])
        self.assertEqual(payload["assets"]["9"]["thumbnail_path"], "assets/safe image.jpg")
        self.assertIsNone(payload["bridge_examples"][0]["preview_path"])

    def test_missing_candidate_and_empty_inputs_are_explicit(self):
        report = fixture()
        for frame in report["frames"]:
            frame["residuals"]["candidate"] = stats(None, False)
        report["selected_pairs"] = []
        path = write_alignment_diagnostic_report(report, self.out)
        self.assertIn("No available candidate residual series was supplied", path.read_text())
        empty = write_alignment_diagnostic_report({"schema_version": 1, "validation": {"valid": False}}, self.out/"empty")
        self.assertIn("Input validation did not pass", empty.read_text())
        self.assertIn("Detailed component timeline runs are unavailable", empty.read_text())
        self.assertIn("No available dimension-normalized", empty.read_text())

    def test_unsupported_schema_is_not_silently_interpreted(self):
        report = fixture()
        report["schema_version"] = 999
        path = write_alignment_diagnostic_report(report, self.out)
        self.assertIn("Unsupported diagnostic schema", path.read_text())
        self.assertNotIn("<script>", path.read_text())
        self.assertNotIn("<canvas", path.read_text())

    def test_accepted_pair_check_across_components_does_not_imply_solver_connection(self):
        report = fixture()
        report["components"].append({"component_id": "B", "count": 1, "node_ids": [12],
            "start_seconds": 21, "end_seconds": 21, "status": "isolated",
            "optimization": {"attempted": False, "success": False, "accepted": False}})
        attempt = {"a": 8, "b": 12, "component_a": "A", "component_b": "B",
                   "accepted": True, "reason": "pair_checks_passed", "kind": "bridge"}
        report["connectivity"]["cross_component_attempts"] = [attempt]
        report["connectivity"]["cross_component_pairs"] = [{"component_a": "A", "component_b": "B",
            "attempt_count": 1, "accepted_count": 1, "kind_counts": {"bridge": 1}}]
        report["edges"].append({"edge_id": "rejected-by-solver", "a": 8, "b": 12,
                               "component_ids": ["A", "B"], "accepted_by_solver": False})
        path = write_alignment_diagnostic_report(report, self.out)
        payload = embedded(path)
        self.assertEqual(len(payload["components"]), 2)
        self.assertTrue(payload["connectivity"]["cross_component_attempts"][0]["accepted"])
        self.assertEqual(payload["connectivity"]["cross_component_pairs"][0]["accepted_count"], 1)
        self.assertFalse(payload["edges"][-1]["accepted_by_solver"])
        self.assertIn("Attempts / accepted pair checks", path.read_text())
        self.assertIn("does not imply final solver-edge acceptance or connected components", path.read_text())
        self.assertIn("Accepted pair checks</option>", path.read_text())

    def test_new_renderer_has_no_comments_or_docstrings(self):
        import thermal_mosaic.alignment_diagnostic_report as module
        source = Path(module.__file__).read_text()
        self.assertFalse([token for token in tokenize.generate_tokens(io.StringIO(source).readline)
                          if token.type == tokenize.COMMENT])
        for item in ast.walk(ast.parse(source)):
            if isinstance(item, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.assertIsNone(ast.get_docstring(item))


if __name__ == "__main__":
    unittest.main()
