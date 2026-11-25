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

from thermal_mosaic.alignment_refinement_report import (
    PREVIEW_FRAMES, _comparisons, _sample, _thumbnail_to_native, write_alignment_refinement_report,
)


def stats(value):
    return dict(valid=True, count=20, valid_count=20, median_px=value, p90_px=value*2, rmse_px=value*1.5)


def node(fid):
    return dict(frame_id=fid, width=40, height=30, relative_seconds=fid*.2,
                thumbnail_path=f"thumbnails/frame_{fid:06d}.png")


def solved(fid, component=1, dx=0):
    return dict(frame_id=fid, component_id=component, valid=True,
                frame_to_component=[[1,0,dx],[0,1,0],[0,0,1]],
                candidate_valid=True, candidate_frame_to_component=[[1,0,dx+4],[0,1,0],[0,0,1]])


def solution(ids, accepted=False, component=1, anchor=None):
    return dict(nodes=[solved(fid,component,(fid-ids[0])*5) for fid in ids],
                components=[dict(component_id=component,anchor_frame_id=ids[0] if anchor is None else anchor,
                    node_ids=ids,status="optimized" if accepted else "initialization_only",
                    initialization=dict(model="similarity",pixel_residuals=stats(2)),
                    optimization=dict(attempted=True,success=accepted,accepted=accepted,nfev=20,njev=19,
                        residual_evaluations=20 if accepted else 100,initial_cost=2,final_cost=.5,
                        message="Converged" if accepted else "Maximum evaluations",
                        pixel_residuals=stats(1) if accepted else None,candidate_pixel_residuals=stats(.8)))])


class AlignmentRefinementReportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="alignment-refinement-report-")
        self.out=Path(self.temp.name)
        (self.out/"evidence/thumbnails").mkdir(parents=True)

    def tearDown(self):
        self.temp.cleanup()

    def save_thumbnail(self,fid,marker=False):
        path=self.out/"evidence/thumbnails"/f"frame_{fid:06d}.png"
        image=Image.new("RGB",(20,10),(0,0,0) if marker else (100,130,150))
        if marker:image.putpixel((3,2),(255,0,0))
        image.save(path)
        return path

    def test_actual_thumbnail_dimensions_and_pixel_centers_drive_native_warp(self):
        self.save_thumbnail(1,marker=True)
        write_alignment_refinement_report(solution([1]),solution([1],True),[node(1)],{},self.out)
        data=json.loads((self.out/"preview_metadata.json").read_text())
        preview=data["comparisons"][0]["previews"]["baseline"]["retained"]
        source=preview["thumbnail_sources"][0]
        self.assertEqual(source["thumbnail_dimensions"],[20,10])
        self.assertEqual(source["native_dimensions"],[40,30])
        np.testing.assert_allclose(source["thumbnail_to_native"],[[2,0,.5],[0,3,1],[0,0,1]])
        with Image.open(self.out/preview["image_path"]) as image:
            red=np.asarray(image)[:,:,0].astype(float)
        yy,xx=np.indices(red.shape)
        self.assertAlmostEqual(float((red*xx).sum()/red.sum()),14.5,places=1)
        self.assertAlmostEqual(float((red*yy).sum()/red.sum()),15,places=1)
        self.assertLessEqual(max(preview["width"],preview["height"]),800)

    def test_retained_candidate_stats_and_images_stay_separate_without_input_mutation(self):
        paths=[self.save_thumbnail(fid) for fid in [1,2]]
        before,after=solution([1,2]),solution([1,2],True)
        originals=copy.deepcopy((before,after))
        hashes=[hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        page=write_alignment_refinement_report(before,after,[node(1),node(2)],
            dict(diagnostic_report="diagnostics/review.html",counts=dict(measured_edges=1)),self.out)
        data=json.loads((self.out/"preview_metadata.json").read_text())
        row=data["comparisons"][0]
        self.assertEqual(row["selected_frame_ids"],[1,2])
        self.assertIn("candidate",row["previews"]["baseline"])
        self.assertNotIn("candidate",row["previews"]["refined"])
        self.assertEqual(row["previews"]["baseline"]["retained"]["rendered_ids"],[1,2])
        self.assertEqual(row["previews"]["baseline"]["candidate"]["rendered_ids"],[1,2])
        self.assertNotEqual(row["previews"]["baseline"]["candidate"]["image_path"],row["previews"]["baseline"]["retained"]["image_path"])
        self.assertEqual((before,after),originals)
        self.assertEqual([hashlib.sha256(path.read_bytes()).hexdigest() for path in paths],hashes)
        self.assertIn("Actually retained all-point residuals",page.read_text())
        self.assertIn("UNACCEPTED solver candidate",page.read_text())
        self.assertIn('href="diagnostics/review.html"',page.read_text())

    def test_missing_thumbnails_use_footprints_and_invalid_geometry_is_not_rasterized(self):
        before,after=solution([1]),solution([1],True)
        after["nodes"][0]["frame_to_component"]=[[1,0,0],[0,1,0],[1,0,-10]]
        write_alignment_refinement_report(before,after,[node(1)],{},self.out)
        row=json.loads((self.out/"preview_metadata.json").read_text())["comparisons"][0]
        base=row["previews"]["baseline"]["retained"]
        refined=row["previews"]["refined"]["retained"]
        self.assertIsNone(base["image_path"])
        self.assertIsNotNone(base["footprints_path"])
        self.assertIsNone(refined["image_path"])
        self.assertIsNone(refined["footprints_path"])
        self.assertTrue(refined["unsafe_frames"])

    def test_chronological_sampling_is_even_bounded_and_layout_independent(self):
        nodes=[node(fid) for fid in range(300,0,-1)]
        ids=_sample(nodes)
        self.assertEqual(len(ids),PREVIEW_FRAMES)
        self.assertEqual(ids[0],1)
        self.assertEqual(ids[-1],300)
        self.assertEqual(ids,sorted(set(ids)))
        self.assertLessEqual(max(b-a for a,b in zip(ids,ids[1:])),2)
        self.assertEqual(_sample([dict(frame_id=1,timestamp_seconds=5),
            dict(frame_id=2,timestamp_seconds=1,relative_seconds=None),
            dict(frame_id=3,timestamp_seconds=3)]),[2,3,1])

    def test_component_matching_requires_same_members_and_anchor_not_component_id(self):
        before=solution([1,2],component=7)
        same=solution([1,2],True,component=99)
        self.assertEqual(len(_comparisons(before,same)),1)
        changed_anchor=solution([1,2],True,component=7,anchor=2)
        rows=_comparisons(before,changed_anchor)
        self.assertEqual(len(rows),2)
        self.assertTrue(all(a is None or b is None for a,b,_ in rows))
        changed_members=solution([1],True,component=7)
        self.assertEqual(len(_comparisons(before,changed_members)),2)

    def test_relative_path_safety_escaping_and_no_comments(self):
        path=self.save_thumbnail(1)
        invalid_node=dict(node(1),thumbnail_path="../thumbnails/frame_000001.png")
        source=solution([1])
        source["components"][0]["optimization"]["message"]='</script><img src="https://evil.invalid">'
        page=write_alignment_refinement_report(source,solution([1],True),[invalid_node],
                                              dict(diagnostic_report="javascript:alert(1)"),self.out)
        html=page.read_text()
        self.assertNotIn('</script><img src="https://evil.invalid">',html)
        self.assertIn("&lt;/script&gt;",html)
        self.assertNotIn('href="javascript:',html)
        data=json.loads((self.out/"preview_metadata.json").read_text())
        self.assertEqual(data["comparisons"][0]["previews"]["baseline"]["retained"]["rendered_ids"],[])
        import thermal_mosaic.alignment_refinement_report as module
        source_text=Path(module.__file__).read_text()
        self.assertFalse([t for t in tokenize.generate_tokens(io.StringIO(source_text).readline) if t.type==tokenize.COMMENT])
        for item in ast.walk(ast.parse(source_text)):
            if isinstance(item,(ast.Module,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                self.assertIsNone(ast.get_docstring(item))


if __name__=="__main__":
    unittest.main()
