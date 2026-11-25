"""SAM3 PVS wrapper, pinned to the inspected Transformers session contract.

Object states are isolated; processed frames and image-feature cache are shared
within a chunk. This permits safe object retirement and failed-correction isolation
without touching undocumented multi-object removal machinery.
"""
from pathlib import Path
import json
import numpy as np
from ..common import require_memory
from ..masks import encode, decode

class SamTracker:
    def __init__(self,cfg,before_device_transfer=None):
        self.cfg=cfg;self.model=None;self.processor=None;self.before_device_transfer=before_device_transfer
    def load(self):
        if self.model is not None:return
        require_memory(self.cfg['minimum_available_memory_gib'])
        import torch
        from transformers import AutoConfig, Sam3TrackerVideoModel, Sam3TrackerVideoProcessor
        kw=dict(revision=self.cfg['sam_revision'],local_files_only=self.cfg['local_files_only'])
        config=AutoConfig.from_pretrained(self.cfg['sam_model'],**kw)
        # Transformers 5.6.2 supplies the shared backbone/tracker-neck mapping
        # from sam3_video to sam3_tracker_video. Do not rename checkpoint files.
        model,info=Sam3TrackerVideoModel.from_pretrained(self.cfg['sam_model'],config=config,
            dtype=getattr(torch,self.cfg['dtype']),output_loading_info=True,**kw)
        if info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs'):
            raise RuntimeError(f'Incomplete PVS checkpoint load: {info}')
        self.loading_info={k:sorted(v) if isinstance(v,set) else v for k,v in info.items()}
        self.processor=Sam3TrackerVideoProcessor.from_pretrained(self.cfg['sam_model'],**kw)
        if self.before_device_transfer is not None:self.before_device_transfer()
        self.model=model.to(self.cfg['device']).eval()
    def session(self,images,start_frame):
        self.load();return SamSession(self,images,start_frame)
    def close(self):
        self.model=None;self.processor=None
        import gc;gc.collect()
        import torch
        if torch.cuda.is_available():torch.cuda.empty_cache()

class SamSession:
    def __init__(self,backend,images,start_frame):
        import torch
        self.backend=backend;self.start=start_frame;self.stop=start_frame+len(images)
        self.dtype=getattr(torch,backend.cfg['dtype']);self.objects={};self.next_id=1
        self.kw=dict(inference_device=backend.cfg['device'],inference_state_device='cpu',
            processing_device='cpu',video_storage_device='cpu',dtype=self.dtype)
        self.base=backend.processor.init_video_session(video=images,**self.kw)
        if self.base.num_frames != len(images):raise ValueError('Processor changed source frame count')
    def _new(self):
        session=self.backend.processor.init_video_session(**self.kw)
        session.video_height=self.base.video_height;session.video_width=self.base.video_width
        session.processed_frames=self.base.processed_frames
        session.cache=self.base.cache
        return session
    def _step(self,session,frame,reverse=False):
        import torch
        if not self.start<=frame<self.stop:raise ValueError('Frame outside SAM session')
        require_memory(self.backend.cfg['runtime_memory_floor_gib'])
        with torch.inference_mode():
            output=self.backend.model(inference_session=session,frame_idx=frame-self.start,reverse=reverse)
            logits=self.backend.processor.post_process_masks([output.pred_masks],
                original_sizes=[[session.video_height,session.video_width]],binarize=False)[0]
        if output.frame_idx!=frame-self.start or len(output.object_ids)!=1:raise RuntimeError('Unexpected PVS frame/object output')
        score=float(output.object_score_logits.float().flatten()[0].cpu())
        mask=logits.float().detach().cpu().numpy().reshape((-1,session.video_height,session.video_width))
        if len(mask)!=1 or not np.isfinite(mask).all() or not np.isfinite(score):raise RuntimeError('Invalid PVS logits')
        mask=mask[0]>0
        return encode(mask) if score>0 and mask.any() else None
    def observe(self,frame):
        result={}
        for tid,s in list(self.objects.items()):
            mask=self._step(s,frame)
            if mask is not None:result[tid]=mask
        return result
    def prompt(self,tid,frame,box=None,mask=None,fresh=False):
        if fresh or tid not in self.objects:self.objects[tid]=self._new()
        s=self.objects[tid]
        kwargs={'input_masks':decode(mask)} if mask is not None else {'input_boxes':[[box]]}
        self.backend.processor.add_inputs_to_inference_session(s,frame_idx=frame-self.start,obj_ids=1,**kwargs)
        result=self._step(s,frame)
        if result is None:self.retire(tid)
        return result
    def retire(self,tid):self.objects.pop(tid,None)
    def backward(self,detection,first,last,initial_seconds=2.):
        # Explicit source-frame traversal avoids the iterator count+1 ambiguity.
        mask=self.prompt('recovery',last,box=detection['bbox'],fresh=True)
        result={last:mask} if mask is not None else {}
        if mask is None:return result
        for frame in range(last-1,first-1,-1):
            observed=self._step(self.objects['recovery'],frame,reverse=True)
            if observed is not None:result[frame]=observed
        return result
    def close(self):self.objects.clear();self.base=None
