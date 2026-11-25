"""End-to-end tests with generated videos, never private or external fixtures."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

from thermal_mosaic.cli import main
from thermal_mosaic.io import sha256


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg and ffprobe required')
class VideoIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(2)
        destination=os.environ.get('VIDEO_MOSAIC_TEST_ARTIFACTS')
        if destination:
            cls.root=Path(destination);cls.root.mkdir(parents=True,exist_ok=False);cls.keep=True
        else:
            cls.root=Path(tempfile.mkdtemp(prefix='video_mosaic_tests_'));cls.keep=False
        cls.records=[]

    @classmethod
    def tearDownClass(cls):
        (cls.root/'validation_cases.json').write_text(json.dumps(cls.records,indent=2)+'\n')
        if not cls.keep:shutil.rmtree(cls.root)

    def invoke(self,args,expect=0):
        output=io.StringIO()
        with contextlib.redirect_stdout(output),contextlib.redirect_stderr(output):
            try:
                main(args)
                code=0
            except SystemExit as error:
                code=error.code
        self.assertEqual(code,expect,output.getvalue())
        return output.getvalue()

    def video(self,name,w,h,n,rate=10,color=False,blank=False,offset=0,vfr=False,rotation=False):
        folder=self.root/name;folder.mkdir()
        frames=folder/'input_frames';frames.mkdir()
        rng=np.random.default_rng(7)
        base=rng.integers(0,256,(h,w,3 if color else 1),dtype=np.uint8)
        base=cv2.GaussianBlur(base,(5,5),1.)
        if base.ndim==2:base=cv2.cvtColor(base,cv2.COLOR_GRAY2BGR)
        if not color:base[:]=cv2.cvtColor(cv2.cvtColor(base,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR)
        for i in range(70):
            x=int(rng.integers(4,w-15));y=int(rng.integers(4,h-15))
            color_value=tuple(map(int,rng.integers(0,256,3))) if color else (int(rng.integers(0,256)),)*3
            cv2.rectangle(base,(x,y),(min(w-1,x+10),min(h-1,y+8)),color_value,-1)
        for i in range(n):
            image=np.full((h,w,3),96,np.uint8) if blank else cv2.warpAffine(base,np.float32([[1,0,i*.7],[0,1,i*.3]]),(w,h),borderMode=cv2.BORDER_REFLECT)
            Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)).save(frames/f'{i:04d}.png')
        target=folder/'input video.mkv'
        command=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-threads','2']
        if vfr:
            concat=folder/'frames.txt'
            durations=[.08,.08,.32,.08,.12,.16,.08,.24]
            text=[]
            for i in range(n):
                text += [f"file 'input_frames/{i:04d}.png'",f'duration {durations[i%len(durations)]}']
            concat.write_text('\n'.join(text)+'\n')
            command += ['-f','concat','-safe','0','-i',str(concat),'-fps_mode','vfr']
        else:
            command += ['-framerate',str(rate),'-i',str(frames/'%04d.png')]
        if offset:command += ['-vf',f'setpts=PTS+{offset}/TB']
        command += ['-c:v','ffv1','-pix_fmt','bgr0','-threads','2',str(target)]
        subprocess.run(command,check=True,capture_output=True)
        if rotation:
            plain=folder/'plain.mp4'; rotated=folder/'rotated.mp4'
            subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-i',str(target),'-c:v','libx264','-pix_fmt','yuv420p','-threads','2',str(plain)],check=True,capture_output=True)
            help_text=subprocess.run(['ffmpeg','-hide_banner','-h','full'],check=True,capture_output=True,text=True).stdout
            rotate_command=['ffmpeg','-hide_banner','-loglevel','error','-nostdin']
            if '-display_rotation' in help_text:
                # Modern FFmpeg uses input display-matrix overrides; setting a
                # rotate output tag can silently produce an identity matrix.
                rotate_command += ['-display_rotation:v:0','90','-noautorotate','-i',str(plain),'-c','copy']
            else:
                rotate_command += ['-i',str(plain),'-c','copy','-metadata:s:v:0','rotate=90']
            subprocess.run(rotate_command+[str(rotated)],check=True,capture_output=True)
            # Verify the fixture itself independently before testing our index.
            metadata=json.loads(subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_streams','-of','json',str(rotated)],check=True,capture_output=True,text=True).stdout)['streams'][0]
            angle=next((s['rotation'] for s in metadata.get('side_data_list',[]) if 'rotation' in s),metadata.get('tags',{}).get('rotate'))
            self.assertIsNotNone(angle,'Rotation fixture has no display rotation metadata')
            self.assertAlmostEqual(abs(float(angle)),90,msg='Rotation fixture did not encode its requested display matrix')
            self.assertEqual((metadata['width'],metadata['height']),(w,h))
            target=rotated
        return folder,target

    def run_case(self,name,w,h,n,**options):
        folder,video=self.video(name,w,h,n,**options)
        before=sha256(video)
        run=folder/'run'
        self.invoke(['index','--video',str(video),'--output',str(run)])
        index=json.loads((run/'frame_index.json').read_text())
        self.assertEqual((index['width'],index['height']),(w,h))
        self.assertEqual(index['frame_count'],n)
        self.invoke(['review','--run',str(run),'--anchors','3'],expect=2)
        self.assertFalse((run/'reviews').exists())
        self.invoke(['approve','--run',str(run),'--stage','index','--note','Synthetic integration fixture approval.'])
        self.invoke(['review','--run',str(run),'--anchors','3','--seed','13'])
        out=run/'reviews/preprocessing'
        summary=json.loads((out/'summary.json').read_text())
        plan=json.loads((out/'sample_plan.json').read_text())
        self.assertEqual(summary['status'],'awaiting_approval')
        self.assertIsNone(summary['config']['chroma_threshold'])
        self.assertFalse(summary['box_audit']['enabled'])
        self.assertEqual(before,sha256(video))
        self.assertTrue(summary['original_samples_verified_unchanged'])
        self.assertTrue((out/'review.html').exists())
        self.assertTrue((out/'contact_sheet.png').exists())
        self.assertEqual(len(plan['pairs']),len({(p['a'],p['b']) for p in plan['pairs']}))
        for p in plan['pairs']:
            self.assertGreater(p['b'],p['a'])
            self.assertAlmostEqual(p['actual_separation_seconds'],index['frames'][p['b']-1]['timestamp_seconds']-index['frames'][p['a']-1]['timestamp_seconds'])
        for sample in plan['samples']:
            self.assertEqual(Image.open(out/'original'/f'frame_{sample["frame_id"]:06d}.png').size,(w,h))
        self.invoke(['review','--run',str(run),'--anchors','3'],expect=2)
        self.assertFalse((run/'selected_preprocessing.json').exists())
        self.records.append({'case':name,'width':w,'height':h,'frames':n,'pairs':len(plan['pairs']),
            'source_unchanged':True,'index_gate_enforced':True,'preprocessing_gate_pending':True,
            'recommendation':summary['recommendation'],'report':str(out/'review.html')})
        return index,plan,summary

    def test_rgb_landscape(self):
        self.run_case('rgb_landscape',384,240,30,rate=12,color=True)

    def test_grayscale_portrait_different_rate(self):
        self.run_case('gray_portrait',192,320,18,rate=7)

    def test_irregular_pts_and_nonzero_start(self):
        index,plan,_=self.run_case('vfr_offset',352,192,8,vfr=True,offset=5)
        self.assertGreaterEqual(index['first_timestamp_seconds'],4.99)
        self.assertGreater(plan['selection']['timestamp_gap_pairs'],0)
        intervals={round(b['timestamp_seconds']-a['timestamp_seconds'],3) for a,b in zip(index['frames'],index['frames'][1:])}
        self.assertGreater(len(intervals),1)

    def test_single_frame(self):
        _,plan,summary=self.run_case('single_frame',160,120,1,rate=5)
        self.assertEqual(plan['pairs'],[])
        self.assertEqual(summary['recommendation']['status'],'inconclusive')

    def test_featureless_video(self):
        _,_,summary=self.run_case('featureless',256,144,24,rate=10,blank=True)
        self.assertEqual(summary['recommendation']['status'],'inconclusive')
        self.assertTrue(all(a['fitted_pairs']==0 and a['median_pair_error_px'] is None for a in summary['aggregates']))

    def test_rotation_metadata_preserves_encoded_coordinates(self):
        index,plan,_=self.run_case('rotation',240,160,12,rate=6,color=True,rotation=True)
        self.assertAlmostEqual(abs(index['rotation_degrees']),90)
        self.assertFalse(index['rotation_applied'])
        review=self.root/'rotation/run/reviews/preprocessing'
        verification=json.loads((review/'extraction_verification.json').read_text())
        self.assertTrue(verification['display_orientation_metadata_removed'])
        for sample in plan['samples']:
            path=review/'original'/f'frame_{sample["frame_id"]:06d}.png'
            with Image.open(path) as image:
                self.assertEqual(image.size,(240,160))
                self.assertIn(image.getexif().get(274,1),(None,1))
            displayed=cv2.imread(str(path),cv2.IMREAD_COLOR)
            native=cv2.imread(str(path),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            self.assertEqual(displayed.shape[:2],(160,240))
            self.assertTrue(np.array_equal(displayed,native))


if __name__=='__main__':unittest.main()
