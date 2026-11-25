import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import tokenize
import unittest

import numpy as np
from PIL import Image

from thermal_mosaic.similarity_review import (
    PAIR_LIMIT, _pair_transform, _select_pairs, write_similarity_review,
)
from thermal_mosaic.alignment_refinement_report import _thumbnail_to_native


def stats(value=.01, count=10):
    return dict(count=count, valid_count=count, valid=count > 0, median_px=value*100,
                p90_px=value*200, rmse_px=value*150, median_fraction=value,
                p90_fraction=value*2, mean_fraction=value)


def fixture():
    nodes = [dict(frame_id=1, width=40, height=30, relative_seconds=1,
                  thumbnail_path="thumbnails/a.png"),
             dict(frame_id=2, width=80, height=60, relative_seconds=2,
                  thumbnail_path="thumbnails/b.png")]
    rows = []
    for fid, x, y in [(1, 10, 7), (2, 2, 1)]:
        rows.append(dict(frame_id=fid, component_id=1, valid=True, initial_valid=True,
            candidate_valid=True, frame_to_component=[[1,0,x],[0,1,y],[0,0,1]],
            initial_frame_to_component=[[1,0,x+4*(fid==1)],[0,1,y],[0,0,1]],
            candidate_frame_to_component=[[1,0,x+8*(fid==1)],[0,1,y],[0,0,1]]))
    solution = dict(nodes=rows, settings=dict(model="similarity"), components=[dict(
        component_id=1, anchor_frame_id=1, node_ids=[1,2], status="initialization_only",
        optimization=dict(attempted=True,success=False,accepted=False,nfev=10,
                          initial_cost=5,final_cost=2,message="Maximum evaluations"))])
    edges = [dict(edge_id="edge-1",a=1,b=2,kind="temporal",points_a=[[3,4]],points_b=[[4,5]])]
    measured = dict(initial=stats(.02),retained=stats(.03),candidate=stats(.01))
    validation = dict(schema_version=1,policy=dict(method="fixed withheld subset"),limitations=["Shared features"],
        components=[dict(component_id=1,node_count=2,numerical_accepted=False,
            training=copy.deepcopy(measured),withheld=copy.deepcopy(measured),
            evidence=dict(status="regressed",reason="Recorded paired edge comparison",edge_count=1,
                          mean_delta_fraction=.01,confidence_interval_95=None))],
        edges=[dict(edge_id="edge-1",a=1,b=2,kind="temporal",component_id=1,
                    training_count=10,withheld_count=10,training=copy.deepcopy(measured),withheld=copy.deepcopy(measured))])
    return nodes, edges, solution, validation


class SimilarityReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="similarity-review-")
        self.output = Path(self.temp.name)
        self.evidence = self.output/"evidence/thumbnails"
        self.evidence.mkdir(parents=True)

    def tearDown(self):
        self.temp.cleanup()

    def thumbnails(self):
        a = Image.new("RGB",(20,10))
        a.putpixel((3,2),(255,0,0))
        a.save(self.evidence/"a.png")
        b = Image.new("RGB",(20,15),(20,60,90))
        b.save(self.evidence/"b.png")

    def data(self):
        return json.loads((self.output/"similarity_preview_metadata.json").read_text())

    def test_native_direction_and_mixed_thumbnail_dimensions_use_fixed_b_viewport(self):
        self.thumbnails()
        args = fixture()
        write_similarity_review(*args, self.output)
        pair = self.data()["pairs"][0]
        retained = pair["variants"]["retained"]
        np.testing.assert_allclose(retained["native_a_to_b"],[[1,0,8],[0,1,6],[0,0,1]])
        np.testing.assert_allclose(retained["thumbnail_a_to_b"],[[.5,0,1.75],[0,.75,1.375],[0,0,1]])
        self.assertEqual(pair["source_a"]["decoded_dimensions"],[20,10])
        self.assertEqual(pair["source_b"]["native_dimensions"],[80,60])
        self.assertEqual(pair["viewport"]["bounds"],[-.5,-.5,19.5,14.5])
        sizes = []
        for variant in ("initial","retained","candidate"):
            with Image.open(self.output/pair["variants"][variant]["a"]) as image:
                sizes.append(image.size)
        self.assertEqual(sizes,[(20,15)]*3)
        with Image.open(self.output/retained["a"]) as image:
            red = np.asarray(image)[:,:,0].astype(float)
        yy,xx = np.indices(red.shape)
        self.assertAlmostEqual(float((red*xx).sum()/red.sum()),3.25,delta=.3)
        self.assertAlmostEqual(float((red*yy).sum()/red.sum()),2.875,delta=.3)

    def test_inverse_b_order_is_correct_with_scale_and_shared_component_required(self):
        nodes, _, solution, _ = fixture()
        a,b = solution["nodes"]
        a["frame_to_component"] = [[2,0,12],[0,2,8],[0,0,1]]
        b["frame_to_component"] = [[2,0,4],[0,2,2],[0,0,1]]
        identity = np.eye(3)
        native, _ = _pair_transform(nodes[0],nodes[1],a,b,"retained",identity,identity)
        np.testing.assert_allclose(native,[[1,0,4],[0,1,3],[0,0,1]])
        b["component_id"] = 2
        with self.assertRaisesRegex(ValueError,"shared component"):
            _pair_transform(nodes[0],nodes[1],a,b,"retained",identity,identity)
        a["component_id"], b["component_id"] = None, None
        with self.assertRaisesRegex(ValueError,"shared component"):
            _pair_transform(nodes[0],nodes[1],a,b,"retained",identity,identity)

    def test_selection_deterministic_stratified_plus_worst_withheld_never_image_selected(self):
        nodes = {i:dict(frame_id=i,timestamp_seconds=i*.3) for i in range(1,32)}
        edges = [dict(edge_id=f"e{i:02d}",a=i,b=i+1) for i in range(1,31)]
        validation = {row["edge_id"]:dict(withheld=dict(retained=stats(.01))) for row in edges}
        for i in [3,4,5,6]:
            validation[f"e{i:02d}"]["withheld"]["retained"] = stats(i)
        selected = _select_pairs(list(reversed(edges)),validation,nodes)
        ids = [row["edge"]["edge_id"] for row in selected]
        self.assertLessEqual(len(ids),PAIR_LIMIT)
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(ids[0],"e01")
        self.assertEqual(ids[-1],"e30")
        self.assertTrue({"e03","e04","e05","e06"}.issubset(ids))
        self.assertEqual(selected,_select_pairs(edges,validation,nodes))
        validation["e05"]["withheld"]["retained"] = stats(100,0)
        selected = _select_pairs(edges,validation,nodes)
        for row in selected:
            if row["edge"]["edge_id"] == "e05":
                self.assertNotIn("largest retained withheld p90 / diagonal",row["reasons"])

    def test_missing_or_unsafe_thumbnails_remain_explicit_without_outside_reads(self):
        args = fixture()
        write_similarity_review(*args,self.output)
        self.assertTrue(self.data()["pairs"][0]["warnings"])
        self.assertFalse(self.data()["pairs"][0]["variants"]["retained"]["available"])
        self.thumbnails()
        args[0][0]["thumbnail_path"] = "../outside.png"
        write_similarity_review(*args,self.output)
        self.assertIn("safe relative",self.data()["pairs"][0]["warnings"][0])
        outside = self.output/"outside.png"
        Image.new("RGB",(5,5)).save(outside)
        link = self.evidence/"escape.png"
        link.symlink_to(outside)
        args[0][0]["thumbnail_path"] = "thumbnails/escape.png"
        write_similarity_review(*args,self.output)
        self.assertIn("outside",self.data()["pairs"][0]["warnings"][0])

    def test_model_invalid_and_absent_candidates_do_not_render(self):
        self.thumbnails()
        args = fixture()
        args[2]["nodes"][0]["frame_to_component"] = [[1,.2,0],[0,1,0],[0,0,1]]
        args[2]["nodes"][0]["candidate_frame_to_component"] = None
        write_similarity_review(*args,self.output)
        variants = self.data()["pairs"][0]["variants"]
        self.assertTrue(variants["initial"]["available"])
        self.assertFalse(variants["retained"]["available"])
        self.assertIn("similarity model",variants["retained"]["reason"])
        self.assertFalse(variants["candidate"]["available"])

    def test_report_labels_acceptance_and_holdout_separately_and_preserves_input_bytes(self):
        self.thumbnails()
        args = fixture()
        originals = copy.deepcopy(args)
        hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(self.evidence.iterdir())]
        page = write_similarity_review(*args,self.output)
        self.assertEqual(args,originals)
        self.assertEqual(hashes,[hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(self.evidence.iterdir())])
        html = page.read_text()
        for text in ["Candidate accepted by solver", "Recorded assessment", "regressed", "UNACCEPTED solver candidate",
                     "Initial training-only tree", "fixed frame-B thumbnail viewport", "already selected as inliers upstream",
                     "no A/B averaging", "feature exclusion masks"]:
            self.assertIn(text,html)
        pair = self.data()["pairs"][0]
        self.assertFalse(pair["candidate_accepted"])
        self.assertTrue(pair["variants"]["candidate"]["available"])
        previews = self.data()["components"][0]["previews"]
        for variant in ("initial","retained","candidate"):
            self.assertEqual(previews[variant]["selected_frame_ids"],[1,2])
            self.assertEqual(previews[variant]["mosaic"]["rendered_ids"],[1,2])
            with Image.open(self.output/previews[variant]["mosaic"]["image_path"]) as image:
                self.assertLessEqual(max(image.size),800)
        self.assertIn("diagnostic mean blend",html)

    def test_excluded_self_edge_is_preserved_as_unavailable_not_identity_evidence(self):
        self.thumbnails()
        args = fixture()
        args[1].append(dict(edge_id="self",a=1,b=1,kind="unsupported"))
        args[3]["edges"].append(dict(edge_id="self",a=1,b=1,component_id=None,
            training_count=0,withheld_count=0,training={},withheld={}))
        write_similarity_review(*args,self.output)
        pair = next(row for row in self.data()["pairs"] if row["edge_id"] == "self")
        self.assertFalse(pair["included_in_validation_graph"])
        for variant in ("initial","retained","candidate"):
            self.assertFalse(pair["variants"][variant]["available"])
            self.assertIn("Self-edge excluded",pair["variants"][variant]["reason"])
        self.assertTrue(any("validation graph" in warning for warning in pair["warnings"]))

    def test_malformed_identity_is_rejected_and_html_input_is_escaped(self):
        self.thumbnails()
        args = fixture()
        bad = copy.deepcopy(args)
        bad[0].append(copy.deepcopy(bad[0][0]))
        with self.assertRaisesRegex(ValueError,"duplicate"):
            write_similarity_review(*bad,self.output)
        bad = copy.deepcopy(args)
        bad[3]["edges"][0]["a"] = 2
        with self.assertRaisesRegex(ValueError,"direction"):
            write_similarity_review(*bad,self.output)
        bad = copy.deepcopy(args)
        bad[3]["schema_version"] = 2
        with self.assertRaisesRegex(ValueError,"schema"):
            write_similarity_review(*bad,self.output)
        payload = '</script><img src="https://invalid.example/">'
        args[3]["components"][0]["evidence"]["reason"] = payload
        args[3]["policy"]["unsafe"] = payload
        page = write_similarity_review(*args,self.output)
        self.assertNotIn(payload,page.read_text())
        self.assertIn("&lt;/script&gt;",page.read_text())

    def test_empty_input_is_supported_and_new_code_has_no_comments_or_docstrings(self):
        write_similarity_review([],[],dict(nodes=[],components=[]),
            dict(schema_version=1,components=[],edges=[]),self.output)
        self.assertEqual(self.data()["pairs"],[])
        import thermal_mosaic.similarity_review as module
        source = Path(module.__file__).read_text()
        self.assertFalse([token for token in tokenize.generate_tokens(io.StringIO(source).readline) if token.type == tokenize.COMMENT])
        for item in ast.walk(ast.parse(source)):
            if isinstance(item,(ast.Module,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                self.assertIsNone(ast.get_docstring(item))


if __name__ == "__main__":
    unittest.main()
