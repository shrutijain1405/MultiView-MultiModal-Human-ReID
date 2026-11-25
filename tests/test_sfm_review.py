import ast
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import tokenize
import unittest
import xml.etree.ElementTree as ET


SCRIPT_PATH = Path(__file__).resolve().parents[1]/"thermal_mosaic/sfm_review.py"
SPEC = importlib.util.spec_from_file_location("portable_sfm_review", SCRIPT_PATH)
REVIEW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REVIEW)


def distribution(value):
    return dict(count=4,finite_count=4,min=value/2,p10=value/2,median=value,p90=value*2,max=value*3,mean=value)


def frame(fid, center):
    return dict(frame_id=fid,relative_seconds=(fid-1)*.2,projection_center=center,pose_finite=True,
        tracked_points=10,invalid_or_nonpositive_depth_observations=0,observation_coverage=dict(fraction=.5),
        fitted_reprojection_error_px=distribution(1))


def model(mid, frames, points):
    return dict(model_id=mid,path=f"sparse/{mid}",internally_consistent=True,frames=frames,
        registered_image_count=len(frames),registered_frame_ids=[row["frame_id"] for row in frames],
        point3D_count=len(points),display_points=[dict(point3D_id=i,xyz=xyz,track_length=3,fitted_error_px=.5) for i,xyz in enumerate(points)],
        cameras=[dict(camera_id=1,model="SIMPLE_RADIAL",width=40,height=30,params=[45,20,15,0],params_info="f,cx,cy,k",
            numerically_valid=True,focal_length_ratio=1.125,focal_change_from_heuristic_ratio=.9)],
        track_length=distribution(3),fitted_reprojection_error_px=distribution(1),
        invalid_or_nonpositive_depth_observations=0,sampled_max_triangulation_angle_degrees=distribution(2),
        triangulation_sampling="Maximum pair angle among at most 32 views per track")


class SfmReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="sfm-review-")
        self.root = Path(self.temp.name)/"sfm"
        self.root.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def write(self,name,value):
        (self.root/name).write_text(json.dumps(value))

    def fixture(self):
        models = [model(0,[frame(1,[0,10,20]),frame(3,[10,20,30])],[[-10,-20,-30],[10,20,30]]),
                  model(8,[frame(1,[1000,2000,3000])],[[1000,2000,3000]])]
        self.write("summary.json",dict(status="reconstructed",submitted_image_count=3,
            registered_unique_image_count=2,registered_fraction=2/3,model_count=2,limitations=["No independent accuracy"]))
        self.write("models.json",dict(models=models))
        self.write("images.json",[dict(frame_id=i,relative_seconds=(i-1)*.2,timestamp_seconds=100+(i-1)*.2) for i in (1,2,3)])
        self.write("policy.json",dict(frozen=True))
        return models

    def data(self):
        return json.loads((self.root/"sfm_review_metadata.json").read_text())

    def test_xyz_projections_use_equal_aspect_and_common_scale_within_each_model(self):
        self.fixture()
        REVIEW.write_sfm_review(self.root)
        projections = self.data()["projections"]
        first = projections[0]
        self.assertEqual(first["bounds_3d"],[[-10,-20,-30],[10,20,30]])
        self.assertAlmostEqual(first["common_span"],66)
        scales = []
        for panel in first["panels"]:
            self.assertAlmostEqual(panel["x_scale_px_per_unit"],panel["y_scale_px_per_unit"])
            self.assertEqual(panel["plot_rect"][2:],[300,300])
            scales.append(panel["x_scale_px_per_unit"])
        self.assertEqual(len(set(scales)),1)
        self.assertNotEqual(first["center"],projections[1]["center"])
        self.assertTrue(projections[1]["degenerate_extent"])
        svg = ET.parse(self.root/first["path"])
        cameras = [item for item in svg.getroot().iter() if item.tag.endswith("circle") and item.attrib.get("r")=="3"]
        self.assertEqual(len(cameras),6)
        self.assertAlmostEqual(float(cameras[0].attrib["cx"]),215,places=4)
        self.assertAlmostEqual(float(cameras[0].attrib["cy"]),200-10*300/66,places=4)

    def test_unique_registration_union_and_gaps_do_not_sum_overlapping_models(self):
        self.fixture()
        page = REVIEW.write_sfm_review(self.root)
        data = self.data()
        self.assertEqual(data["registration"]["registered_unique_frame_ids"],[1,3])
        self.assertEqual(data["registration"]["unregistered_frame_ids"],[2])
        self.assertIn("2 / 3 submitted images",page.read_text())
        self.assertIn("66.6667%",page.read_text())
        timeline = self.root/data["registration"]["path"]
        ET.parse(timeline)
        self.assertIn("Unregistered: 1",timeline.read_text())

    def test_invalid_coordinates_are_omitted_and_counted_without_fabricated_positions(self):
        models = self.fixture()
        models[0]["display_points"].append(dict(point3D_id=99,xyz=[None,0,0]))
        models[0]["frames"][0]["projection_center"] = [float("inf"),0,0]
        self.write("models.json",dict(models=models))
        REVIEW.write_sfm_review(self.root)
        projection = self.data()["projections"][0]
        self.assertEqual(projection["invalid_point_ids"],[99])
        self.assertEqual(projection["invalid_camera_frame_ids"],[1])
        self.assertNotIn(99,projection["displayed_point_ids"])
        self.assertNotIn(1,projection["displayed_camera_frame_ids"])
        svg = (self.root/projection["path"]).read_text().lower()
        self.assertNotIn('cx="nan',svg)
        self.assertNotIn('cy="inf',svg)

    def test_failed_no_model_and_missing_submission_inputs_are_explicit(self):
        self.write("summary.json",dict(status="failed",failed_phase="mapping",error_type="RuntimeError",error="No model"))
        page = REVIEW.write_sfm_review(self.root)
        self.assertEqual(self.data()["projections"],[])
        self.assertFalse(self.data()["registration"]["authoritative_submission_set"])
        self.assertIn("Failure phase: mapping",page.read_text())
        self.assertIn("No 3D layout to display",page.read_text())
        self.assertIn("submission list is available",page.read_text())

    def test_sources_are_unchanged_and_local_loop_link_is_portable(self):
        self.fixture()
        before = {path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in self.root.glob("*.json")}
        loop = self.root.parent/"loop audit.html"
        loop.write_text("<html>loop review</html>")
        page = REVIEW.write_sfm_review(self.root,loop)
        self.assertIn('href="../loop%20audit.html"',page.read_text())
        for name,digest in before.items():
            self.assertEqual(hashlib.sha256((self.root/name).read_bytes()).hexdigest(),digest)
        self.assertEqual(self.data()["source_sha256"],before)

    def test_unsafe_paths_duplicates_and_html_payloads_are_rejected_or_escaped(self):
        self.fixture()
        outside = self.root.parent/"outside.html"
        outside.write_text("untouched")
        (self.root/"review.html").symlink_to(outside)
        with self.assertRaisesRegex(ValueError,"Unsafe local"):
            REVIEW.write_sfm_review(self.root)
        self.assertEqual(outside.read_text(),"untouched")
        (self.root/"review.html").unlink()
        payload = '</script><img src="https://invalid.example">'
        self.write("summary.json",dict(status=payload))
        page = REVIEW.write_sfm_review(self.root)
        self.assertNotIn(payload,page.read_text())
        self.assertIn("&lt;/script&gt;",page.read_text())
        self.write("images.json",[dict(frame_id=1),dict(frame_id=1)])
        with self.assertRaisesRegex(ValueError,"distinct integer"):
            REVIEW.write_sfm_review(self.root)
        self.fixture()
        self.write("models.json",dict(models=[dict(model_id=1,frames=[])]))
        with self.assertRaisesRegex(ValueError,"3D display points must be a list"):
            REVIEW.write_sfm_review(self.root)

    def test_display_selection_is_bounded_and_deterministic_and_code_has_no_comments(self):
        rows = [dict(point3D_id=i) for i in range(20)]
        selected = REVIEW._sample(rows,"point3D_id",5)
        self.assertEqual([row["point3D_id"] for row in selected],[0,5,10,14,19])
        self.assertEqual(selected,REVIEW._sample(list(reversed(rows)),"point3D_id",5))
        source = SCRIPT_PATH.read_text()
        self.assertFalse([token for token in tokenize.generate_tokens(io.StringIO(source).readline) if token.type==tokenize.COMMENT])
        for item in ast.walk(ast.parse(source)):
            if isinstance(item,(ast.Module,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                self.assertIsNone(ast.get_docstring(item))


if __name__ == "__main__":
    unittest.main()
