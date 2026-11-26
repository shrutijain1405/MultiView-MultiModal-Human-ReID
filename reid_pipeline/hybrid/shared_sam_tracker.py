"""Multi-object SAM3 tracker session; retirement adapter pinned to Transformers 5.6.2."""
from collections import OrderedDict
import gc
import hashlib
import inspect
from pathlib import Path

import numpy as np

from ..common import require_memory
from ..masks import encode

MODEL_SHA256='c197e20874edb24b97bf5137ecdfe605ca48a800c10d9689a76da583788f36c3'
OBJECT_FIELDS=('point_inputs_per_obj','mask_inputs_per_obj','output_dict_per_obj','frames_tracked_per_obj')

def retire_object(session,obj_id):
    """Compact indices without copying tensors or resetting survivor history."""
    if obj_id not in session._obj_id_to_idx:return
    survivors=[(oid,idx) for oid,idx in session._obj_id_to_idx.items() if oid!=obj_id]
    assert session.obj_ids==list(session._obj_id_to_idx)
    assert list(session._obj_idx_to_id)==list(range(len(session.obj_ids)))
    for name in OBJECT_FIELDS:
        old=getattr(session,name)
        assert set(old)==set(range(len(session.obj_ids))),name
        setattr(session,name,{new:old[previous] for new,(_,previous) in enumerate(survivors)})
    session._obj_id_to_idx=OrderedDict((oid,i) for i,(oid,_) in enumerate(survivors))
    session._obj_idx_to_id=OrderedDict((i,oid) for i,(oid,_) in enumerate(survivors))
    session.obj_ids=list(session._obj_id_to_idx)
    session.obj_with_new_inputs=[oid for oid in session.obj_with_new_inputs if oid!=obj_id]

class SharedSamTracker:
    def __init__(self, cfg, before_device_transfer=None):
        self.cfg = cfg
        self.model = None
        self.processor = None
        self.before_device_transfer = before_device_transfer

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoConfig, Sam3TrackerVideoModel, Sam3TrackerVideoProcessor
        from transformers.models.sam3_tracker_video import modeling_sam3_tracker_video as module

        if hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest() != MODEL_SHA256:
            raise RuntimeError('SAM tracker source changed; retirement adapter requires revalidation')
        require_memory(self.cfg['minimum_available_memory_gib'])
        options = dict(revision=self.cfg['sam_revision'], local_files_only=self.cfg['local_files_only'])
        config = AutoConfig.from_pretrained(self.cfg['sam_model'], **options)
        model, info = Sam3TrackerVideoModel.from_pretrained(
            self.cfg['sam_model'], config=config, dtype=getattr(torch, self.cfg['dtype']),
            output_loading_info=True, **options)
        if info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs'):
            raise RuntimeError(f'Incomplete PVS checkpoint load: {info}')
        self.loading_info = {key: sorted(value) if isinstance(value, set) else value for key, value in info.items()}
        self.processor = Sam3TrackerVideoProcessor.from_pretrained(self.cfg['sam_model'], **options)
        if self.before_device_transfer is not None:
            self.before_device_transfer()
        self.model = model.to(self.cfg['device']).eval()

    def session(self,images,start_frame):
        self.load();return SharedSession(self,images,start_frame)

    def close(self):
        import torch

        self.model = None
        self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class SharedSession:
    def __init__(self,backend,images,start_frame):
        import torch
        self.backend=backend;self.start=start_frame;self.stop=start_frame+len(images)
        self.session=backend.processor.init_video_session(video=images,inference_device=backend.cfg['device'],
            inference_state_device='cpu',processing_device='cpu',video_storage_device='cpu',dtype=getattr(torch,backend.cfg['dtype']))
        assert self.session.num_frames==len(images)
        self.ids={};self.next_id=1
    def _step(self,frame):
        if not self.ids:return {}
        import torch
        if not self.start<=frame<self.stop:raise ValueError('Frame outside SAM session')
        require_memory(self.backend.cfg['runtime_memory_floor_gib'])
        s=self.session
        with torch.inference_mode():
            output=self.backend.model(inference_session=s,frame_idx=frame-self.start)
            logits=self.backend.processor.post_process_masks([output.pred_masks],original_sizes=[[s.video_height,s.video_width]],binarize=False)[0]
        assert output.frame_idx==frame-self.start
        masks=logits.float().detach().cpu().numpy().reshape((-1,s.video_height,s.video_width))
        scores=output.object_score_logits.float().flatten().detach().cpu().numpy()
        assert len(masks)==len(scores)==len(output.object_ids)==len(self.ids)
        if not np.isfinite(masks).all() or not np.isfinite(scores).all():raise RuntimeError('Invalid SAM logits')
        reverse={v:k for k,v in self.ids.items()};result={}
        for oid,score,mask in zip(output.object_ids,scores,masks):
            binary=mask>0
            if score>0 and binary.any():result[reverse[oid]]=encode(binary)
        return result
    def observe(self,frame):return self._step(frame)
    def prompt_many(self,frame,prompts):
        if not prompts:return self._step(frame)
        obj_ids=[];boxes=[]
        for tid,box in prompts.items():
            if tid not in self.ids:self.ids[tid]=self.next_id;self.next_id+=1
            obj_ids.append(self.ids[tid]);boxes.append(box)
        # The processor replaces obj_with_new_inputs on every call. Submit the
        # complete prompt batch once so every object gets initialization/update.
        self.backend.processor.add_inputs_to_inference_session(self.session,frame_idx=frame-self.start,
            obj_ids=obj_ids,input_boxes=[boxes])
        if self.session.obj_with_new_inputs!=obj_ids:
            raise RuntimeError('Processor did not register every prompted object')
        return self._step(frame)
    def retire(self,tid):
        if tid in self.ids:retire_object(self.session,self.ids.pop(tid))
    def close(self):self.ids.clear();self.session=None
