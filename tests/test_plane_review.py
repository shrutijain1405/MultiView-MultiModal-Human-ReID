import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import tokenize
import unittest

from PIL import Image

from thermal_mosaic.plane_review import write_provisional_plane_review


def fixture():
    canvas = dict(bounds_uv=[-2,-1,2,1],width=80,height=40,plane_units_per_pixel=.05,
        native_median_plane_units_per_pixel=.025,downsample_factor=2)
    pair = dict(a=1,b=4,time_separation_seconds=2,selection_reason="long_temporal_return",
        status="rendered",**canvas,detail=dict(bounds_uv=[-1,-.5,1,.5],width=80,height=40,
            plane_units_per_pixel=.025),overlap_pixel_count=2000,union_pixel_count=3000,
        overlap_fraction=2/3,assets={key:f"pairs/{key}.png" for key in (
            "a","b","checkerboard","colored_edges","detail_a","detail_b","detail_checkerboard","detail_colored_edges")},
        plane_transfer=dict(a=1,b=4,shared_landmarks=12,valid_landmarks=10,invalid_landmarks=2,
            symmetric_transfer=dict(count=10,median_px=1.2,p90_px=3.4,mean_px=1.8),
            landmark_ids=list(range(12)),scope="Already fitted SfM observations"))
    plane = dict(status="fitted",valid=True,normal=[0,0,1],offset=0,origin=[0,0,0],u=[1,0,0],v=[0,1,0],
        supported_bounds_uv=[-2,-1,2,1],selected_point_ids=[1,2,3,4],inlier_point_ids=[1,2,3],
        support_fraction=.75,weighted_support_fraction=.7,inlier_count=3,
        ambiguity=dict(assessed=True,ambiguous=True,alternative=dict(support_ratio_to_primary=.9)))
    rendered = dict(status="rendered",canvas=canvas,preview="preview.png",coverage="coverage.npy",
        source_frame_id="source_frame_id.npy",covered_pixel_count=2800,hole_pixel_count=400,
        pairs=[pair],pair_selection=dict(selected_before_intensity_loading=True,selected_pairs=[[1,4]],
            candidate_count=8,eligible_frame_count=4,retained_candidate_frame_count=4),
        frame_coverage=[dict(frame_id=1,relative_seconds=0,status="projected",native_plane_units_per_pixel=.025,
            valid_canvas_pixels=2400,selected_canvas_pixels=1600,bounds_uv=[-2,-1,1,1])])
    return dict(status="awaiting_review",policy=dict(fixed=True),models=[dict(model_id=0,
        directory="model_000/render",evidence_directory="model_000",plane=plane,render=rendered)],
        input_summary=dict(registered_unique_image_count=4),limitations=["Not proven terrain"],
        provenance=dict(inputs_unchanged=True,workflow_unchanged=True))


class PlaneReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="plane-review-")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def assets(self, report):
        model = report["models"][0]
        root = self.root/model["directory"]
        root.mkdir(parents=True)
        paths = ["preview.png"]+list(model["render"]["pairs"][0]["assets"].values())
        for relative in paths:
            path = root/relative
            path.parent.mkdir(parents=True,exist_ok=True)
            Image.new("RGBA",(80,40),(100,120,140,255)).save(path)
        for relative in ("coverage.npy","source_frame_id.npy"):
            (root/relative).write_bytes(b"test diagnostic array")
        (self.root/model["evidence_directory"]/"plane.json").write_text(json.dumps(model["plane"]))

    def data(self,page):
        match = re.search(r"<script>const DATA=(.*?);\nconst MODES=",page.read_text(),re.S)
        self.assertIsNotNone(match)
        return json.loads(match.group(1))

    def test_model_asset_root_and_evidence_root_are_distinct_and_inputs_unchanged(self):
        report = fixture()
        self.assets(report)
        original = copy.deepcopy(report)
        hashes = {str(path.relative_to(self.root)):hashlib.sha256(path.read_bytes()).hexdigest() for path in self.root.rglob("*") if path.is_file()}
        page = write_provisional_plane_review(report,self.root)
        data = self.data(page)
        self.assertEqual(data["models"][0]["assets"]["preview"],"model_000/render/preview.png")
        self.assertIn('href="model_000/plane.json"',page.read_text())
        self.assertEqual(data["models"][0]["pairs"][0]["assets"]["detail_b"],"model_000/render/pairs/detail_b.png")
        self.assertEqual(report,original)
        for name,digest in hashes.items():
            self.assertEqual(hashlib.sha256((self.root/name).read_bytes()).hexdigest(),digest)

    def test_valid_but_ambiguous_plane_keeps_preview_and_prominent_caveat(self):
        report = fixture()
        self.assets(report)
        page = write_provisional_plane_review(report,self.root)
        html = page.read_text()
        self.assertIn("Competing-plane evidence was reported",html)
        self.assertIn('src="model_000/render/preview.png"',html)
        self.assertIn("Sharp pixels do not prove correct alignment",html)
        self.assertIn("not proven terrain",html)
        self.assertIn("Support fraction of selected points",html)

    def test_unsupported_and_zero_masked_coverage_are_not_successfully_filled(self):
        report = fixture()
        report["models"][0]["plane"] = dict(status="insufficient_geometry",valid=False,reason="collinear points")
        report["models"][0]["render"] = dict(status="unsupported_plane",reason="collinear points",canvas=None,pairs=[],frame_coverage=[])
        page = write_provisional_plane_review(report,self.root)
        self.assertIn("Unsupported plane",page.read_text())
        self.assertIn("collinear points",page.read_text())
        self.assertNotIn('id="pair-0"',page.read_text())
        report = fixture()
        self.assets(report)
        report["models"][0]["render"]["status"] = "no_valid_masked_pixels"
        report["models"][0]["render"]["covered_pixel_count"] = 0
        report["models"][0]["render"]["pairs"][0]["status"] = "no_valid_masked_overlap"
        page = write_provisional_plane_review(report,self.root)
        self.assertIn("no_valid_masked_pixels",page.read_text())
        self.assertIn("Covered pixels: 0",page.read_text())
        self.assertEqual(self.data(page)["models"][0]["pairs"][0]["status"],"no_valid_masked_overlap")

    def test_pair_viewports_transfer_population_and_full_vs_detail_assets_are_preserved(self):
        report = fixture()
        self.assets(report)
        page = write_provisional_plane_review(report,self.root)
        pair = self.data(page)["models"][0]["pairs"][0]
        self.assertEqual(pair["bounds_uv"],[-2,-1,2,1])
        self.assertEqual(pair["detail"]["bounds_uv"],[-1,-.5,1,.5])
        self.assertEqual(pair["plane_transfer"]["valid_landmarks"],10)
        self.assertIn("neither held-out evidence nor independent mapping accuracy",page.read_text())
        self.assertIn("population does not change",page.read_text())
        self.assertIn("A red, B cyan",page.read_text())
        self.assertIn("Selected source pixels",page.read_text())

    def test_missing_traversal_external_and_symlink_assets_are_unavailable(self):
        report = fixture()
        page = write_provisional_plane_review(report,self.root)
        self.assertIsNone(self.data(page)["models"][0]["assets"]["preview"])
        self.assets(report)
        report["models"][0]["render"]["preview"] = "../../outside.png"
        report["models"][0]["render"]["pairs"][0]["assets"]["a"] = "https://invalid.example/image.png"
        outside = self.root.parent/(self.root.name+"-outside.png")
        try:
            outside.write_bytes(b"outside")
            link = self.root/"model_000/render/pairs/symlink.png"
            link.symlink_to(outside)
            report["models"][0]["render"]["pairs"][0]["assets"]["b"] = "pairs/symlink.png"
            data = self.data(write_provisional_plane_review(report,self.root))
            self.assertIsNone(data["models"][0]["assets"]["preview"])
            self.assertIsNone(data["models"][0]["pairs"][0]["assets"]["a"])
            self.assertIsNone(data["models"][0]["pairs"][0]["assets"]["b"])
        finally:
            outside.unlink(missing_ok=True)

    def test_malformed_ids_and_output_symlink_fail_and_text_is_escaped(self):
        report = fixture()
        bad = copy.deepcopy(report)
        bad["models"].append(copy.deepcopy(bad["models"][0]))
        with self.assertRaisesRegex(ValueError,"unique"):
            write_provisional_plane_review(bad,self.root)
        bad = copy.deepcopy(report)
        bad["models"][0]["render"]["pairs"][0]["b"] = 1
        with self.assertRaisesRegex(ValueError,"different frames"):
            write_provisional_plane_review(bad,self.root)
        report["limitations"] = ['</script><img src="https://invalid.example">']
        page = write_provisional_plane_review(report,self.root)
        self.assertNotIn(report["limitations"][0],page.read_text())
        self.assertIn("&lt;/script&gt;",page.read_text())
        page.unlink()
        target = self.root/"keep.html"
        target.write_text("unchanged")
        page.symlink_to(target)
        with self.assertRaisesRegex(ValueError,"Unsafe review"):
            write_provisional_plane_review(report,self.root)
        self.assertEqual(target.read_text(),"unchanged")

    def test_empty_models_and_comment_free_new_code(self):
        page = write_provisional_plane_review(dict(status="awaiting_review",models=[]),self.root)
        self.assertIn("No fitted models were supplied",page.read_text())
        import thermal_mosaic.plane_review as module
        source = Path(module.__file__).read_text()
        self.assertFalse([token for token in tokenize.generate_tokens(io.StringIO(source).readline) if token.type==tokenize.COMMENT])
        for item in ast.walk(ast.parse(source)):
            if isinstance(item,(ast.Module,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                self.assertIsNone(ast.get_docstring(item))


if __name__ == "__main__":
    unittest.main()
