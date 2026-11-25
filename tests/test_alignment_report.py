"""Synthetic geometry and disclosure checks for bounded alignment previews."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from thermal_mosaic.alignment_report import write_alignment_report, _geometry


def node(fid, **kwargs):
    return dict(frame_id=fid, width=12, height=10, relative_seconds=fid*.2,
                segment_id=0, **kwargs)


def solved(fid, component=1, dx=0, **kwargs):
    return dict(frame_id=fid, component_id=component, valid=True,
                frame_to_component=[[1, 0, dx], [0, 1, 0], [0, 0, 1]], **kwargs)


def solution(rows, status="optimized"):
    ids = sorted({row["component_id"] for row in rows})
    return dict(nodes=rows, edges=[], components=[dict(component_id=i, status=status,
                anchor_frame_id=min(row["frame_id"] for row in rows if row["component_id"] == i),
                initialization={}, optimization={}) for i in ids])


def data(path):
    return json.loads(path.read_text().split("<script>const DATA=", 1)[1].split(";\nconst components=", 1)[0])


class AlignmentReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="alignment-report-")
        self.out = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_two_components_direction_mean_blend_and_source_immutability(self):
        images = {1:np.full((10,12,3),(0,0,200),np.uint8),
                  2:np.full((10,12,3),(0,100,0),np.uint8),
                  3:np.full((10,12,3),(180,0,0),np.uint8)}
        before = {key: value.copy() for key,value in images.items()}
        result = write_alignment_report(self.out, {}, [node(i) for i in (1,2,3)],
                                        solution([solved(1),solved(2,dx=6),solved(3,component=2)]),
                                        [], images.__getitem__)
        payload = data(result)
        self.assertEqual(len(payload["components"]), 2)
        a,b = payload["components"]
        with Image.open(self.out/a["preview_path"]) as image:
            self.assertEqual(image.getpixel((10,10)), (200,0,0,255))
            self.assertEqual(image.getpixel((16,10)), (100,50,0,255))
            self.assertEqual(image.getpixel((23,10)), (0,100,0,255))
            self.assertEqual(image.getpixel((0,0))[3], 0)
        with Image.open(self.out/b["preview_path"]) as image:
            self.assertEqual(image.getpixel((10,10)), (0,0,180,255))
        self.assertEqual(a["frames"][1]["corners"][0], [6.0,0.0])
        self.assertEqual(a["frames"][1]["display_corners"][0], [14.0,8.0])
        for key in images:
            np.testing.assert_array_equal(images[key],before[key])
        ET.parse(self.out/a["footprints_path"])
        self.assertEqual(result.read_bytes(), (self.out/"review.html").read_bytes())

    def test_missing_horizon_nonfinite_and_collapsed_geometry_skip_loader(self):
        cases = [None,
                 dict(solved(1),frame_to_component=[[1,0,0],[0,1,0],[1,0,-5]]),
                 dict(solved(1),frame_to_component=[[1,0,float("nan")],[0,1,0],[0,0,1]]),
                 dict(solved(1),frame_to_component=[[1e-9,0,0],[0,1e-9,0],[0,0,1]])]
        for index, row in enumerate(cases):
            with self.subTest(index=index):
                with patch("builtins.print"):
                    result = write_alignment_report(self.out/str(index), {}, [node(1)],
                        solution([row]) if row else {}, [],
                        lambda fid: self.fail("Unsafe geometry must not load an image"))
                component = data(result)["components"][0]
                self.assertFalse(component["frames"][0]["valid"])
                self.assertIsNone(component["preview_path"])
                self.assertTrue(component["warnings"])

    def test_canvas_bound_and_roi_warp_allocations(self):
        original = cv2.warpPerspective
        with patch("thermal_mosaic.alignment_report.cv2.warpPerspective", wraps=original) as warp:
            path = write_alignment_report(self.out, {}, [node(1),node(2)],
                  solution([solved(1),solved(2,dx=900)]), [],
                  lambda fid: np.full((10,12,3), 100, np.uint8), preview_limit=640)
        comp = data(path)["components"][0]
        self.assertLessEqual(max(comp["width"],comp["height"]),640)
        self.assertEqual(len(warp.call_args_list),4)
        for call in warp.call_args_list:
            self.assertLess(max(call.args[2]),30)

    def test_display_collapse_skips_raster_and_marks_warning(self):
        path = write_alignment_report(self.out, {}, [node(1),node(2)],
                solution([solved(1),solved(2,dx=10_000_000)]), [],
                lambda fid: self.fail("Tiny display footprints must not be rasterized"))
        comp = data(path)["components"][0]
        self.assertIsNone(comp["preview_path"])
        self.assertIn("collapses below display", " ".join(comp["warnings"]))

    def test_invalid_initialization_and_failed_source_are_explicit(self):
        path = write_alignment_report(self.out/"invalid", {}, [node(1)],
                solution([solved(1)],status="invalid_initialization"), [],
                lambda fid: self.fail("Invalid initialization must not be rendered"))
        self.assertIsNone(data(path)["components"][0]["preview_path"])
        path = write_alignment_report(self.out/"init", {}, [node(1)],
                solution([solved(1)],status="initialization_only"), [], lambda fid: None)
        comp = data(path)["components"][0]
        self.assertEqual(comp["status"],"initialization_only")
        self.assertEqual(len(comp["image_failures"]),1)
        self.assertIsNotNone(comp["footprints_path"])
        self.assertIn("not a successfully optimized",path.read_text())

    def test_escape_and_reject_external_or_traversal_preview_paths(self):
        hostile = '</script><script>alert("x")</script>'
        attempts=[dict(a=1,b=2,kind=hostile,accepted=False,reason=hostile,preview_path=path)
                  for path in ("javascript:alert(1)","../outside.jpg","previews/pair.jpg")]
        path=write_alignment_report(self.out,{"source":hostile},[],{},attempts,lambda fid:None)
        document=path.read_text()
        self.assertNotIn(hostile,document)
        self.assertIn("&lt;/script&gt;",document)
        self.assertIn("\\u003c/script",document)
        self.assertEqual([r["preview_path"] for r in data(path)["attempts"]],
                         [None,None,"previews/pair.jpg"])
        self.assertIn("No component geometry was supplied",document)
        self.assertIn("APPROVAL PENDING",document)

    def test_preview_thinning_keeps_all_footprints(self):
        rows=[solved(i,dx=i) for i in range(205)]
        calls=[]
        def load(fid):
            calls.append(fid)
            return np.full((10,12,3),100,np.uint8)
        path=write_alignment_report(self.out,{},[node(i) for i in range(205)],
                                    solution(rows),[],load)
        comp=data(path)["components"][0]
        self.assertEqual(len(comp["frames"]),205)
        self.assertEqual(len(comp["selected_ids"]),200)
        self.assertEqual(len(calls),200)
        self.assertIn(0,calls)
        self.assertIn(204,calls)

    def test_unaccepted_solver_candidate_is_visible_but_never_rendered(self):
        result=solution([solved(1)],status="initialization_only")
        result["nodes"][0]["candidate_frame_to_component"]=[[1,0,999],[0,1,0],[0,0,1]]
        result["components"][0]["optimization"]={
            "attempted":True,"success":False,"accepted":False,"nfev":100,
            "message":"Maximum function evaluations exceeded.",
            "initial_cost":1.863,"final_cost":.481,
            "candidate_pixel_residuals":{"valid":True,"count":40,"median_px":.8,"p90_px":1.4}}
        path=write_alignment_report(self.out,{},[node(1)],result,[],
                                    lambda fid:np.full((10,12,3),100,np.uint8))
        html=path.read_text()
        for phrase in ["numerical success no; candidate accepted no; function evaluations 100",
                       "Maximum function evaluations exceeded.","1.863 → 0.481",
                       "preview shows the retained initialization",
                       "Solver-candidate fitted residuals (not accepted): median 0.800 px",
                       "Accepted optimization: unavailable"]:
            self.assertIn(phrase,html)
        self.assertEqual(data(path)["components"][0]["frames"][0]["corners"][0],[0.0,0.0])

    def test_solver_success_does_not_imply_acceptance_and_missing_candidate_stats_stay_absent(self):
        result=solution([solved(1)],status="initialization_only")
        result["components"][0]["optimization"]={
            "attempted":True,"success":True,"accepted":False,"nfev":7,
            "message":"<script>invalid candidate</script>","initial_cost":1,"final_cost":2}
        path=write_alignment_report(self.out,{},[node(1)],result,[],lambda fid:None)
        html=path.read_text()
        self.assertIn("numerical success yes; candidate accepted no",html)
        self.assertIn("&lt;script&gt;invalid candidate&lt;/script&gt;",html)
        self.assertNotIn("Solver-candidate fitted residuals (",html)


if __name__ == "__main__":
    unittest.main()
