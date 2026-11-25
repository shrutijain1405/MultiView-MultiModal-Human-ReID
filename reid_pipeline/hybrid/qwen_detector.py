"""Lazy local Qwen inference; strict JSON boxes in an explicit coordinate system."""
import json
import math
import re
import time
from pathlib import Path
from ..common import require_memory
from .association import xyxy_iou


def parse_detections(text, width, height, mode='normalized_1000', duplicate_iou=.95):
    text = text.strip()
    if text.startswith('```'):
        match = re.fullmatch(r'```(?:json)?\s*([\s\S]*?)\s*```',text)
        if not match: raise ValueError('Incomplete code fence')
        text = match.group(1)
    def no_duplicates(pairs):
        result = {}
        for k,v in pairs:
            if k in result: raise ValueError('Duplicate JSON key')
            result[k] = v
        return result
    data = json.loads(text,object_pairs_hook=no_duplicates,parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
    official_schema = isinstance(data,list)
    if official_schema:
        rows = data
    elif isinstance(data,dict) and set(data)=={'detections'} and isinstance(data['detections'],list):
        rows = data['detections']  # Compatibility with earlier explicit prompts.
    else:
        raise ValueError('Require a bbox_2d JSON array or legacy {"detections": [...]}')
    detections = []; duplicates = []
    limits = [1000,1000,1000,1000] if mode=='normalized_1000' else [width,height,width,height]
    for i,row in enumerate(rows):
        if official_schema:
            if not isinstance(row,dict) or set(row)!={'bbox_2d','label'} or row['label']!='person':
                raise ValueError('Require bbox_2d and label "person" for tracking targets')
            box=row['bbox_2d']
        elif isinstance(row,list):
            box=row  # Explicit alternate schema: detections: [[x1,y1,x2,y2], ...]
        elif isinstance(row,dict) and set(row)=={'bbox'}:
            box=row['bbox']
        else:raise ValueError('Invalid detection schema')
        if not isinstance(box,list) or len(box)!=4:raise ValueError('Invalid box schema')
        if any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or not 0 <= v <= limit for v,limit in zip(box,limits)):
            raise ValueError('Invalid/out-of-bounds box; query is not negative evidence')
        if box[0] >= box[2] or box[1] >= box[3]: raise ValueError('Degenerate/inverted box')
        native = [float(v)*dim/1000 for v,dim in zip(box,[width,height,width,height])] if mode=='normalized_1000' else list(map(float,box))
        if any(xyxy_iou(native,d['bbox']) >= duplicate_iou for d in detections):
            duplicates.append(i); continue
        detections.append(dict(detection_id=f'd{i:04d}',bbox=native,raw_bbox=box))
    return detections, duplicates

class QwenDetector:
    def __init__(self,cfg,before_device_transfer=None):
        self.cfg=cfg; self.model=None; self.processor=None
        self.before_device_transfer=before_device_transfer
    def load(self):
        if self.model is not None: return
        require_memory(self.cfg['minimum_available_memory_gib'])
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        torch.manual_seed(self.cfg['seed'])
        kw=dict(revision=self.cfg['qwen_revision'],local_files_only=self.cfg['local_files_only'],trust_remote_code=False)
        self.processor=AutoProcessor.from_pretrained(self.cfg['qwen_model'],**kw)
        model=AutoModelForImageTextToText.from_pretrained(self.cfg['qwen_model'],dtype=getattr(torch,self.cfg['dtype']),attn_implementation='sdpa',**kw)
        if self.before_device_transfer is not None:
            self.before_device_transfer()
        self.model=model.to(self.cfg['device']).eval()
    def detect(self, image):
        self.load()
        import torch
        require_memory(self.cfg['runtime_memory_floor_gib'])
        start=time.monotonic()
        messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':self.cfg['prompt']}]}]
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        # Full image, no crop/padding. Explicit min/max pixel controls are cached.
        inputs=self.processor(text=[text],images=[image],return_tensors='pt',
            min_pixels=self.cfg['qwen_min_pixels'],max_pixels=self.cfg['qwen_max_pixels']).to(self.cfg['device'])
        with torch.inference_mode():
            generated=self.model.generate(**inputs,max_new_tokens=self.cfg['qwen_max_new_tokens'],do_sample=False,temperature=None,top_p=None,top_k=None)
        new=generated[0,inputs['input_ids'].shape[-1]:]
        raw=self.processor.decode(new,skip_special_tokens=True)
        eos=self.model.generation_config.eos_token_id
        eos=[eos] if isinstance(eos,int) else (eos or [])
        truncated=len(new)>=self.cfg['qwen_max_new_tokens'] and int(new[-1]) not in eos
        result=dict(raw_response=raw,elapsed_s=time.monotonic()-start,generated_tokens=len(new),truncated=truncated)
        try:
            if truncated: raise ValueError('Token limit reached without EOS')
            dets,duplicates=parse_detections(raw,*image.size,self.cfg['coordinate_mode'],self.cfg['duplicate_box_iou'])
            return dict(result,status='success' if dets else 'empty',detections=dets,duplicate_indices=duplicates)
        except (ValueError,TypeError) as exc:
            return dict(result,status='invalid',detections=[],error=str(exc))
    def close(self):
        self.model=None; self.processor=None
        import gc
        gc.collect()
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()
