"""End-to-end approval, tracking-loss, and graph-consistency regression checks."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import test_integration as fixtures


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required')
class TrackingPipelineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='tracking_pipeline_test_'))

    def tearDown(self):
        shutil.rmtree(self.root)

    def invoke(self, args, expect=0):
        return fixtures.VideoIntegrationTests.invoke(self, args, expect)

    def setup_video(self, blank_gap=False, n=18):
        folder, video = fixtures.VideoIntegrationTests.video(self, 'clip', 320, 240, n, rate=5, color=True)
        if blank_gap:
            for i in range(5,10):
                self.assertTrue(cv2.imwrite(str(folder/'input_frames'/f'{i:04d}.png'), np.full((240,320,3),96,np.uint8)))
            video=folder/'gap_video.mkv'
            subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-framerate','5',
                '-i',str(folder/'input_frames/%04d.png'),'-c:v','ffv1','-pix_fmt','bgr0','-threads','2',str(video)],check=True,capture_output=True)
        run=folder/'run'
        self.invoke(['index','--video',str(video),'--output',str(run)])
        self.invoke(['approve','--run',str(run),'--stage','index'])
        self.invoke(['review','--run',str(run),'--anchors','0'])
        return run

    def approve_and_track(self, run):
        self.invoke(['approve','--run',str(run),'--stage','preprocessing','--variant','clahe'])
        self.invoke(['track','--run',str(run),'--max-keyframe-interval','0.6',
                     '--preview-count','2','--failure-previews','2'])
        out=run/'tracking/tracking'
        summary=json.loads((out/'summary.json').read_text())
        samples=json.loads((out/'samples.json').read_text())
        keyframes=json.loads((out/'keyframes.json').read_text())
        edges=json.loads((out/'keyframe_edges.json').read_text())
        ids={k['frame_id']:k for k in keyframes}
        for edge in edges:
            self.assertTrue(edge['directly_verified'])
            self.assertTrue(edge['diagnostic_pass'])
            self.assertEqual(ids[edge['a']]['segment_id'],ids[edge['b']]['segment_id'])
            self.assertEqual(ids[edge['a']]['segment_id'],edge['segment_id'])
            self.assertEqual(np.asarray(edge['homography_a_to_b']).shape,(3,3))
        self.assertEqual(summary['counts']['adjacent_pairs'],len(samples)-1)
        self.assertEqual(summary['status'],'awaiting_approval')
        self.assertTrue((out/'decode.log.verification.json').exists())
        self.assertTrue((out/'review.html').exists())
        self.assertFalse((run/'selected_tracking.json').exists())
        self.assertEqual(json.loads((run/'workflow.json').read_text())['tracking_reviews']['tracking']['status'],'awaiting_approval')
        return out,summary,samples,keyframes,edges

    def test_preprocessing_gate_verified_edges_and_no_implicit_approval(self):
        run=self.setup_video()
        self.invoke(['track','--run',str(run)],expect=2)
        self.assertFalse((run/'tracking').exists())
        out,summary,samples,keyframes,edges=self.approve_and_track(run)
        self.assertGreater(len(edges),0)
        self.assertEqual(summary['counts']['segments'],1)
        self.assertEqual(summary['counts']['failed_pairs'],0)
        self.assertEqual(samples[0]['frame_id'],1)
        self.assertEqual(samples[-1]['frame_id'],18)
        self.assertEqual(len({k['frame_id'] for k in keyframes}),len(keyframes))
        self.invoke(['track','--run',str(run)],expect=2)
        self.invoke(['approve','--run',str(run),'--stage','tracking'])
        self.assertTrue((run/'selected_tracking.json').exists())
        self.assertEqual(json.loads((run/'workflow.json').read_text())['tracking_reviews']['tracking']['status'],'approved')

    def test_featureless_interval_splits_graph_without_fabricated_edges(self):
        run=self.setup_video(blank_gap=True)
        _,summary,samples,keyframes,edges=self.approve_and_track(run)
        self.assertGreater(summary['counts']['failed_pairs'],0)
        self.assertGreaterEqual(summary['counts']['segments'],2)
        self.assertTrue(any(s['status']=='unregistered' for s in samples))
        self.assertFalse(any(edge['a']<=5 and edge['b']>=11 for edge in edges))
        self.assertFalse(any(7<=k['frame_id']<=9 for k in keyframes))

    def test_single_frame_review_is_valid_but_has_no_motion_evidence(self):
        run=self.setup_video(n=1)
        _,summary,samples,keyframes,edges=self.approve_and_track(run)
        self.assertEqual(summary['counts']['adjacent_pairs'],0)
        self.assertEqual(len(keyframes),1)
        self.assertEqual(edges,[])
        self.assertIsNone(summary['coverage']['passing_interval_fraction'])

    def test_failed_direct_checks_do_not_exceed_preview_budget(self):
        run=self.setup_video()
        self.invoke(['approve','--run',str(run),'--stage','preprocessing','--variant','clahe'])
        failure={'diagnostic_pass':False,'fitted':False,'method':'direct_sift',
                 'failure_reasons':['injected_verification_failure'],'inliers':0,'homography_a_to_b':None}
        with mock.patch('thermal_mosaic.keyframe_path.verify_keyframe_pair',return_value=failure):
            self.invoke(['track','--run',str(run),'--max-keyframe-interval','0.2',
                         '--preview-count','0','--failure-previews','0'])
        out=run/'tracking/tracking'
        events=json.loads((out/'keyframe_events.json').read_text())
        self.assertGreater(len(events),3)
        self.assertEqual(json.loads((out/'keyframe_edges.json').read_text()),[])
        self.assertEqual(len(list((out/'previews').glob('*.jpg'))),3)

    def test_failed_coarse_check_recovers_with_verified_intermediate_links(self):
        run=self.setup_video()
        self.invoke(['approve','--run',str(run),'--stage','preprocessing','--variant','clahe'])
        from thermal_mosaic.tracking_core import verify_keyframe_pair as actual_verify
        calls=0
        def fail_first(a,b,config):
            nonlocal calls
            calls+=1
            if calls==1:
                return {'diagnostic_pass':False,'fitted':False,'method':'direct_sift',
                        'failure_reasons':['injected_coarse_failure'],'inliers':0,'homography_a_to_b':None}
            return actual_verify(a,b,config)
        with mock.patch('thermal_mosaic.keyframe_path.verify_keyframe_pair',side_effect=fail_first):
            self.invoke(['track','--run',str(run),'--max-keyframe-interval','0.6',
                         '--preview-count','0','--failure-previews','0'])
        out=run/'tracking/tracking'
        summary=json.loads((out/'summary.json').read_text())
        events=json.loads((out/'keyframe_events.json').read_text())
        keys=json.loads((out/'keyframes.json').read_text())
        edges=json.loads((out/'keyframe_edges.json').read_text())
        self.assertEqual(events[0]['action'],'subdivide')
        self.assertEqual(summary['counts']['segments'],1)
        self.assertEqual(summary['counts']['unresolved_keyframe_links'],0)
        self.assertGreaterEqual(summary['counts']['subdivided_checks'],1)
        self.assertTrue(any('bridge_subdivision' in k['reasons'] for k in keys))
        self.assertEqual(len(edges),len(keys)-1)
        self.assertTrue(all(e['is_leaf'] and e['directly_verified'] for e in edges))
        self.assertEqual([(e['a'],e['b']) for e in edges],
                         [(a['frame_id'],b['frame_id']) for a,b in zip(keys,keys[1:])])

    def test_unresolved_subdivision_leaf_preserves_two_verified_components(self):
        run=self.setup_video(n=4)
        self.invoke(['approve','--run',str(run),'--stage','preprocessing','--variant','clahe'])
        from thermal_mosaic.tracking_core import verify_keyframe_pair as actual_verify
        calls=0
        def inject_break(a,b,config):
            nonlocal calls
            calls+=1
            if calls in (1,3,4):
                return {'diagnostic_pass':False,'fitted':False,'method':'direct_sift',
                        'failure_reasons':['injected_path_break'],'inliers':0,'homography_a_to_b':None}
            return actual_verify(a,b,config)
        with mock.patch('thermal_mosaic.keyframe_path.verify_keyframe_pair',side_effect=inject_break):
            self.invoke(['track','--run',str(run),'--max-keyframe-interval','0.6',
                         '--preview-count','0','--failure-previews','0'])
        out=run/'tracking/tracking'
        samples=json.loads((out/'samples.json').read_text())
        edges=json.loads((out/'keyframe_edges.json').read_text())
        pairs=[json.loads(line) for line in (out/'pairs.jsonl').read_text().splitlines()]
        counts=json.loads((out/'summary.json').read_text())['counts']
        self.assertEqual([(e['a'],e['b'],e['segment_id']) for e in edges],[(1,2,1),(3,4,2)])
        self.assertEqual([s['segment_id'] for s in samples],[1,1,2,2])
        self.assertEqual([p['segment_id'] for p in pairs],[1,None,2])
        self.assertEqual(pairs[1]['segment_break_reason'],'unresolved_keyframe_link')
        self.assertEqual(counts['unresolved_keyframe_links'],1)
        self.assertEqual(counts['subdivided_checks'],2)
        self.assertEqual(counts['segments'],2)
        self.assertEqual(counts['keyframes']-counts['segments'],len(edges))

    def test_buffer_budget_is_enforced_and_can_trigger_keyframes(self):
        run=self.setup_video(n=6)
        self.invoke(['approve','--run',str(run),'--stage','preprocessing','--variant','clahe'])
        self.invoke(['track','--run',str(run),'--keyframe-buffer-mb','0.01'],expect=2)
        self.assertFalse((run/'tracking').exists())
        self.invoke(['track','--run',str(run),'--keyframe-buffer-mb','1.3',
                     '--preview-count','0','--failure-previews','0'])
        out=run/'tracking/tracking'
        config=json.loads((out/'config.json').read_text())
        keys=json.loads((out/'keyframes.json').read_text())
        self.assertEqual(config['keyframe_buffer_capacity'],2)
        self.assertEqual(len(keys),6)
        self.assertTrue(all('buffer_limit' in k['reasons'] for k in keys[1:]))

    def test_failed_final_link_does_not_force_untrusted_last_keyframe(self):
        run=self.setup_video(n=18)
        self.invoke(['approve','--run',str(run),'--stage','preprocessing','--variant','clahe'])
        from thermal_mosaic.tracking_core import track_pair as actual_track_pair
        calls=0
        def final_failure(a,b,config):
            nonlocal calls
            calls+=1
            if calls==17:
                return {'diagnostic_pass':False,'fitted':False,'method':'sift_fallback',
                        'failure_reasons':['injected_terminal_failure'],'inliers':0,'homography_a_to_b':None}
            return actual_track_pair(a,b,config)
        with mock.patch('thermal_mosaic.tracking.track_pair',side_effect=final_failure):
            self.invoke(['track','--run',str(run),'--preview-count','0','--failure-previews','0'])
        out=run/'tracking/tracking'
        samples=json.loads((out/'samples.json').read_text())
        keyframes=json.loads((out/'keyframes.json').read_text())
        self.assertEqual(samples[-1]['status'],'unregistered')
        self.assertFalse(samples[-1]['keyframe'])
        self.assertFalse(any(k['frame_id']==18 for k in keyframes))
        previous=[k for k in keyframes if k['frame_id']==17]
        self.assertEqual(len(previous),1)
        self.assertIn('last_tracked_before_failed_link',previous[0]['reasons'])
        edges=json.loads((out/'keyframe_edges.json').read_text())
        self.assertTrue(any(e['b']==17 and e['directly_verified'] for e in edges))


if __name__=='__main__':unittest.main()
