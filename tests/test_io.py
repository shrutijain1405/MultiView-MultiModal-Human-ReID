import json
from pathlib import Path
import tempfile
import unittest

from thermal_mosaic.io import load_boxes, identity, verify_identity
from thermal_mosaic.cli import recommend


class AnnotationAndSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.path=Path(self.temp.name)/'boxes.jsonl'
        self.index={'width':320,'height':180,'time_base':'1/1000',
                    'frames':[{'frame_id':1,'timestamp_seconds':5.0},{'frame_id':2,'timestamp_seconds':5.12}]}

    def tearDown(self):
        self.temp.cleanup()

    def put(self,rows):
        self.path.write_text(''.join(json.dumps(row)+'\n' for row in rows))

    def test_optional(self):
        boxes,audit=load_boxes(None,self.index)
        self.assertEqual(boxes,{})
        self.assertFalse(audit['enabled'])

    def test_bases_and_absolute_pts(self):
        self.put([{'frame_id':0,'timestamp_seconds':5.,'boxes_xywh':[[1,2,3,4]]}])
        boxes,audit=load_boxes(self.path,self.index,frame_base=0)
        self.assertEqual(boxes,{1:[[1.,2.,3.,4.]]})
        self.assertEqual(audit['retained_boxes'],1)

    def test_timestamp_offset_not_guessed(self):
        self.put([{'frame_id':1,'timestamp_seconds':0.,'boxes_xywh':[[1,2,3,4]]}])
        with self.assertRaisesRegex(ValueError,'timestamp does not match'):
            load_boxes(self.path,self.index)

    def test_outside_explicit(self):
        self.put([{'source_video_frame':3,'bbox_xywh_pixels':[1,2,3,4]}])
        with self.assertRaisesRegex(ValueError,'outside'):
            load_boxes(self.path,self.index)
        boxes,audit=load_boxes(self.path,self.index,allow_outside=True)
        self.assertEqual(audit['outside_rows'],1)

    def test_malformed_and_nonfinite_boxes(self):
        for row in [[],{'frame_id':1,'boxes_xywh':[[0,0,-1,4]]},
                    {'frame_id':1,'boxes_xywh':[[float('nan'),0,1,4]]}]:
            self.put([row])
            with self.assertRaises(ValueError):load_boxes(self.path,self.index)

    def test_input_change_detected(self):
        self.path.write_text('a'); record=identity(self.path)
        self.path.write_text('changed')
        with self.assertRaisesRegex(ValueError,'changed'):verify_identity(record)

    def test_no_forced_preprocessing_winner(self):
        def rows(counts,n=20):
            return [{'variant':v,'pairs':n,'diagnostic_passes':p}
                    for v,p in zip(['raw','clahe','gaussian_clahe'],counts)]
        self.assertEqual(recommend(rows([0,0,0]))['status'],'inconclusive')
        self.assertEqual(recommend(rows([19,20,20]))['variant'],'raw')
        self.assertEqual(recommend(rows([5,17,17]))['variant'],'clahe')
        self.assertEqual(recommend(rows([5,6,18]))['variant'],'gaussian_clahe')
        self.assertIsNone(recommend(rows([1,1,1],n=1))['variant'])


if __name__=='__main__':unittest.main()
