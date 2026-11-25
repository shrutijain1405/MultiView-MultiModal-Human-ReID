import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import tokenize
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from thermal_mosaic.loop_audit_review import _selected_pairs, write_loop_audit_review


def stats(value, count=4):
    return dict(available=count > 0, count=count, mean_px=value if count else None,
                median_px=value if count else None,p90_px=value*2 if count else None,
                rmse_px=value if count else None,max_px=value*3 if count else None)


def solution(groups, edge_ids):
    nodes, components = [], []
    for cid, ids in enumerate(groups,1):
        for fid in ids:
            matrix = [[1,0,(fid-ids[0])*4],[0,1,0],[0,0,1]]
            nodes.append(dict(frame_id=fid,component_id=cid,valid=True,initial_valid=True,
                candidate_valid=True,frame_to_component=matrix,initial_frame_to_component=matrix,
                candidate_frame_to_component=matrix))
        components.append(dict(component_id=cid,anchor_frame_id=ids[0],node_ids=ids,
            status="optimized",optimization=dict(accepted=True,success=True,attempted=True)))
    return dict(nodes=nodes,components=components,edges=[dict(edge_id=eid) for eid in edge_ids])


def fixture():
    nodes = [dict(frame_id=i,width=40,height=30,relative_seconds=i*.2,
                  thumbnail_path=f"thumbnails/{i}.png") for i in range(1,5)]
    edges = [dict(edge_id="t12",a=1,b=2,kind="temporal"),
             dict(edge_id="t34",a=3,b=4,kind="temporal"),
             dict(edge_id="loop23",a=2,b=3,kind="revisit")]
    solutions = dict(temporal_only=solution([[1,2],[3,4]],["t12","t34"]),
        full_graph=solution([[1,2,3,4]],["t12","t34","loop23"]),
        family_holdout=solution([[1,2],[3,4]],["t12","t34"]))
    families = [dict(family_id="f1",fold=0,heldout=True,edge_ids=["loop23"],
        candidate_pairs=[[2,3]],support_pairs=[],node_ids=[2,3],edge_kinds=["revisit"])]
    common = dict(requested_points=8,common_points=4,coverage_fraction=.5,
        common_edge_ids=["t12"],unassessable_edges=[dict(edge_id="t34",reasons=dict(full_graph="invalid_geometry"))],
        temporal_only=stats(2),full_graph=stats(1),delta_full_minus_temporal=dict(mean_px=-1),edges=[])
    held = dict(family_id="f1",edge_ids=["loop23"],requested_points=4,common_points=0,
        coverage_fraction=0,common_edge_ids=[],unassessable_edges=[dict(edge_id="loop23",reasons=dict(family_holdout="disconnected"))],
        full_graph=stats(0,0),family_holdout=stats(0,0),delta_holdout_minus_full=dict(mean_px=None),
        edges=[dict(edge_id="loop23",a=2,b=3,point_count=4,
            full_graph=dict(status="available",statistics=stats(1)),
            family_holdout=dict(status="disconnected",reason="different components",statistics=stats(0,0)))])
    audit = dict(schema_version=1,policy=dict(fixed=True),graph_audit=dict(temporal_components=2),
        families=families,cases={key:dict(training_edge_ids=[row["edge_id"] for row in value["edges"]],
            withheld_family_ids=["f1"] if key=="family_holdout" else [],counts={}) for key,value in solutions.items()},
        comparisons=dict(temporal_only_vs_full_graph=common),heldout_families=[held],limitations=["No ground truth"])
    return nodes,edges,solutions,audit,dict(schema_version=1,policy=dict(fixed=True))


class LoopAuditReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="loop-audit-review-")
        self.output = Path(self.temp.name)
        self.evidence = self.output/"evidence/thumbnails"
        self.evidence.mkdir(parents=True)

    def tearDown(self):
        self.temp.cleanup()

    def thumbnails(self):
        for fid in range(1,5):
            image = Image.new("RGB",(20,15),(fid*20,30,60))
            image.putpixel((8,7),(255,255,255))
            image.save(self.evidence/f"{fid}.png")

    def data(self):
        return json.loads((self.output/"loop_audit_preview_metadata.json").read_text())

    def test_disconnected_endpoints_never_receive_invented_common_coordinates(self):
        self.thumbnails()
        args = fixture()
        page = write_loop_audit_review(*args,self.output)
        pair = next(row for row in self.data()["pairs"] if row["edge_id"]=="loop23")
        for case in ("temporal_only","family_holdout"):
            self.assertFalse(pair["cases"][case]["variants"]["retained"]["available"])
            self.assertIn("shared component",pair["cases"][case]["variants"]["retained"]["reason"])
        full = pair["cases"]["full_graph"]["variants"]["retained"]
        self.assertTrue(full["available"])
        np.testing.assert_allclose(full["native_a_to_b"],[[1,0,-4],[0,1,0],[0,0,1]])
        np.testing.assert_allclose(full["thumbnail_a_to_b"],[[1,0,-2],[0,1,0],[0,0,1]])
        self.assertIn("never shifted into artificial agreement",page.read_text())

    def test_same_pairs_and_b_viewport_are_shared_and_component_coverage_remains_separate(self):
        self.thumbnails()
        write_loop_audit_review(*fixture(),self.output)
        data = self.data()
        pair = next(row for row in data["pairs"] if row["edge_id"]=="t12")
        self.assertEqual(pair["viewport"]["bounds"],[-.5,-.5,19.5,14.5])
        for case in data["cases"]:
            with Image.open(self.output/pair["cases"][case]["variants"]["retained"]["checker"]) as image:
                self.assertEqual(image.size,(20,15))
        self.assertEqual(data["cases"]["temporal_only"]["coverage"]["components"],2)
        self.assertEqual(data["cases"]["full_graph"]["coverage"]["components"],1)
        for case in data["cases"].values():
            self.assertEqual(case["coverage"]["component_keyframes"],4)
            for component in case["previews"]:
                with Image.open(self.output/component["preview"]["image_path"]) as image:
                    self.assertLessEqual(max(image.size),800)

    def test_graph_timeline_marks_heldout_links_and_disconnected_boundaries(self):
        self.thumbnails()
        write_loop_audit_review(*fixture(),self.output)
        data = self.data()
        timeline = data["cases"]["family_holdout"]["timeline"]
        self.assertEqual(timeline["counts"]["heldout_links"],1)
        self.assertEqual(timeline["counts"]["disconnected_chronological_boundaries"],1)
        self.assertEqual(timeline["boundaries"][0]["a"],2)
        svg = self.output/timeline["path"]
        ET.parse(svg)
        self.assertIn("withheld from this case",svg.read_text())
        self.assertIn("no relative spatial transform",svg.read_text())

    def test_common_population_and_unavailable_family_metrics_are_not_zero_error(self):
        page = write_loop_audit_review(*fixture(),self.output)
        html = page.read_text()
        self.assertIn("On 4 shared withheld temporal observations",html)
        self.assertIn("4 / 8 requested point observations (50%)",html)
        self.assertIn("0 / 1 withheld loop families",html)
        self.assertIn("unavailable</td>",html)
        self.assertIn("Missing coverage is shown separately",html)

    def test_automatic_selection_is_deterministic_bounded_and_includes_family_representatives(self):
        nodes = {i:dict(frame_id=i,timestamp_seconds=i*.2) for i in range(1,70)}
        edges = [dict(edge_id=f"t{i}",a=i,b=i+1,kind="temporal") for i in range(1,35)]
        loops = [dict(edge_id=f"l{i}",a=i,b=i+30,kind="revisit") for i in range(1,15)]
        edges += loops
        families = [dict(family_id=f"f{i}",edge_ids=[row["edge_id"]]) for i,row in enumerate(loops)]
        chosen = _selected_pairs(edges,families,nodes)
        self.assertLessEqual(len(chosen),12)
        self.assertEqual(chosen,_selected_pairs(list(reversed(edges)),list(reversed(families)),nodes))
        ids = {row["edge"]["edge_id"] for row in chosen}
        self.assertTrue({"t1","t34","l1","l14"}.issubset(ids))

    def test_missing_and_unsafe_thumbnails_fall_back_without_source_mutation(self):
        args = fixture()
        original = copy.deepcopy(args)
        write_loop_audit_review(*args,self.output)
        data = self.data()
        self.assertTrue(all(row["warnings"] for row in data["pairs"]))
        self.assertTrue(data["cases"]["full_graph"]["previews"][0]["preview"]["footprints_path"])
        self.assertEqual(args,original)
        self.thumbnails()
        hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.evidence.iterdir()}
        args[0][0]["thumbnail_path"] = "../../outside.png"
        write_loop_audit_review(*args,self.output)
        pair = next(row for row in self.data()["pairs"] if row["a"]==1)
        self.assertIn("safe relative",pair["warnings"][0])
        self.assertEqual(hashes,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.evidence.iterdir()})

    def test_malformed_identity_escaping_and_optional_sfm_are_safe(self):
        args = fixture()
        bad = copy.deepcopy(args)
        bad[3]["families"][0]["edge_ids"] = ["unknown"]
        with self.assertRaisesRegex(ValueError,"unknown original"):
            write_loop_audit_review(*bad,self.output)
        payload = '</script><img src="https://invalid.example/">'
        args[3]["policy"]["injection"] = payload
        page = write_loop_audit_review(*args,self.output,sfm_summary=dict(status=payload,preview_path="https://invalid.example/a.png"))
        html = page.read_text()
        self.assertNotIn(payload,html)
        self.assertNotIn('src="https://invalid.example/a.png"',html)
        self.assertIn("does not launch reconstruction",html)

    def test_empty_inputs_and_comment_free_module(self):
        page = write_loop_audit_review([],[],{},dict(schema_version=1,cases={},families=[]),{},self.output)
        self.assertEqual(self.data()["pairs"],[])
        self.assertIn("does not provide a shared",page.read_text())
        import thermal_mosaic.loop_audit_review as module
        source = Path(module.__file__).read_text()
        self.assertFalse([token for token in tokenize.generate_tokens(io.StringIO(source).readline) if token.type==tokenize.COMMENT])
        for item in ast.walk(ast.parse(source)):
            if isinstance(item,(ast.Module,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                self.assertIsNone(ast.get_docstring(item))


if __name__ == "__main__":
    unittest.main()
