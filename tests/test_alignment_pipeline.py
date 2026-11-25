"""Approval and exact-cache tests for alignment orchestration."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from thermal_mosaic.alignment import edge_record
import test_tracking_pipeline as fixtures


class EdgeObservationTests(unittest.TestCase):
    def test_inverse_direction_preserves_measured_observations(self):
        d={'diagnostic_pass':True,'homography_a_to_b':[[1,0,4],[0,1,7],[0,0,1]],
           'inlier_points_a':[[1,2],[3,4]],'inlier_points_b':[[5,9],[7,11]]}
        edge=edge_record(9,3,d,'revisit')
        self.assertEqual((edge['a'],edge['b']),(3,9))
        self.assertEqual(edge['points_a'],d['inlier_points_b'])
        np.testing.assert_allclose(edge['homography_a_to_b'],[[1,0,-4],[0,1,-7],[0,0,1]])

    def test_cannot_promote_failed_pair(self):
        with self.assertRaises(ValueError):edge_record(1,2,{'diagnostic_pass':False},'bridge')


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
class AlignmentPipelineTests(unittest.TestCase):
    def setUp(self):self.root=Path(tempfile.mkdtemp(prefix='alignment_pipeline_test_'))
    def tearDown(self):shutil.rmtree(self.root)
    def invoke(self,args,expect=0):return fixtures.TrackingPipelineTests.invoke(self,args,expect)
    def setup_video(self,n=12):return fixtures.TrackingPipelineTests.setup_video(self,n=n)
    def approve_and_track(self,run):return fixtures.TrackingPipelineTests.approve_and_track(self,run)

    def setup_tracking(self,n=12):
        run=self.setup_video(n=n)
        self.approve_and_track(run)
        return run

    def test_gate_prepare_resume_integrity_and_no_implicit_approval(self):
        run=self.setup_tracking()
        self.invoke(['align','--run',str(run),'--prepare-only'],expect=2)
        self.assertFalse((run/'alignment').exists())
        self.invoke(['approve','--run',str(run),'--stage','tracking'])
        self.invoke(['align','--run',str(run),'--prepare-only'])
        out=run/'alignment/alignment'
        proof=json.loads((out/'prepared.json').read_text())
        policy=json.loads((out/'alignment_policy.json').read_text())
        self.assertEqual(policy['resolved']['global_alignment']['max_nfev'],100)
        self.assertEqual(policy['resolved']['revisit']['cycle_median_fraction'],.01)
        self.assertTrue(policy['no_automatic_parameter_retry'])
        self.assertGreater(proof['count'],1)
        decode=json.loads((out/'decode.log.verification.json').read_text())
        self.assertEqual(decode['yielded_frame_count'],proof['count'])
        self.assertTrue(decode['all_pts_match_index'])
        self.assertFalse((run/'selected_alignment.json').exists())
        self.invoke(['align','--run',str(run),'--resume','--prepare-only'])
        self.invoke(['align','--run',str(run),'--resume','--match-only'])
        self.assertTrue((out/'measured_edges.json').exists())
        self.assertFalse((out/'solution.json').exists())
        self.invoke(['align','--run',str(run),'--resume','--prepare-only','--seed','8'],expect=2)
        policy_bytes=(out/'alignment_policy.json').read_bytes()
        (out/'alignment_policy.json').unlink()
        self.invoke(['align','--run',str(run),'--resume','--prepare-only'],expect=2)
        self.assertFalse((out/'alignment_policy.json').exists())
        (out/'alignment_policy.json').write_bytes(policy_bytes)
        cache=out/next(iter(proof['sha256']))
        with cache.open('ab') as stream:stream.write(b'changed')
        self.invoke(['align','--run',str(run),'--resume','--prepare-only'],expect=2)

    def test_end_to_end_synthetic_alignment_and_explicit_approval(self):
        run=self.setup_tracking()
        self.invoke(['approve','--run',str(run),'--stage','tracking'])
        self.invoke(['align','--run',str(run),'--max-candidates','20','--max-pair-checks','40','--max-nfev','25'])
        out=run/'alignment/alignment'
        summary=json.loads((out/'summary.json').read_text())
        policy=json.loads((out/'alignment_policy.json').read_text())
        self.assertEqual(summary['policy_fingerprint_sha256'],policy['fingerprint_sha256'])
        self.assertEqual(summary['status'],'awaiting_approval')
        self.assertEqual(summary['counts']['components'],1)
        self.assertTrue((out/'review.html').exists())
        self.assertFalse((run/'selected_alignment.json').exists())
        solution=json.loads((out/'solution.json').read_text())
        self.assertEqual(len(solution['nodes']),summary['counts']['keyframes'])
        original_solution=(out/'solution.json').read_bytes()
        self.invoke(['align','--run',str(run),'--name','solver_copy',
                     '--reuse-preparation','alignment','--max-candidates','20',
                     '--max-pair-checks','40','--max-nfev','30','--optimization-ftol','1e-4'])
        copied=run/'alignment/solver_copy'
        self.assertEqual((out/'solution.json').read_bytes(),original_solution)
        self.assertEqual(json.loads((copied/'measured_edges.json').read_text()),
                         json.loads((out/'measured_edges.json').read_text()))
        self.assertTrue((copied/'cache_reuse.json').exists())
        self.assertFalse((run/'selected_alignment.json').exists())
        self.invoke(['approve','--run',str(run),'--stage','alignment'])
        self.assertTrue((run/'selected_alignment.json').exists())
        self.assertFalse((run/'registration').exists())

    def test_single_frame_stays_a_separate_anchor(self):
        run=self.setup_tracking(n=1)
        self.invoke(['approve','--run',str(run),'--stage','tracking'])
        self.invoke(['align','--run',str(run)])
        summary=json.loads((run/'alignment/alignment/summary.json').read_text())
        self.assertEqual(summary['counts']['accepted_graph_edges'],0)
        self.assertEqual(summary['counts']['components'],1)
