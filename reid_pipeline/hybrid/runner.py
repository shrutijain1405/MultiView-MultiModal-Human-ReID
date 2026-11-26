from pathlib import Path

from PIL import Image

from ..common import write_json, read_json, fingerprint, sha256, now
from ..video import decode_selected
from .export import publish
from .lifecycle import Registry
from .schedule import query_schedule, plan_chunks
from .simple_tracklets import SimpleEngine


def load_images(index,first,stop):
    """One-based first inclusive / stop exclusive; preserve decoder source order."""
    return [Image.fromarray(image[:,:,::-1].copy()) for _,image in decode_selected(index,range(first-1,stop-1))]


def populate_cache(index,cfg,cache,start,end,detector,max_queries=None,image_loader=load_images):
    queries=query_schedule(index,start,end,cfg['query_interval_s'])
    selected=list(queries.items())
    if max_queries is not None:selected=selected[:max_queries]
    report=[]
    try:
        for i,q in selected:
            existing=cache.get(q)
            if existing and existing['status'] in ('success','empty'):
                report.append(dict(query_id=q['query_id'],status='cached'));continue
            image=image_loader(index,i+1,i+2)[0];attempts=[]
            for attempt in range(cfg['qwen_retries']+1):
                try:result=detector.detect(image)
                except Exception as exc:
                    # Failures are cached as failures, never as valid negatives.
                    result=dict(status='failed',detections=[],error=f'{type(exc).__name__}: {exc}')
                attempts.append(dict(result))
                result=cache.put(q,dict(result,attempts=attempts))
                if result['status'] in ('success','empty'):break
            report.append(dict(query_id=q['query_id'],status=result['status']))
            if result['status'] not in ('success','empty') and not (result['status']=='invalid' and cfg.get('invalid_qwen_policy')=='no_evidence'):
                raise RuntimeError(f"Qwen query {q['query_id']} failed; cache preserves its diagnostics")
            cache.require_query(q,cfg.get('invalid_qwen_policy','error'))
    finally:detector.close()
    return report


def implementation_fingerprint():
    return fingerprint({p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')})

def _run_tracking(index,cfg,cache,backend,output,start,end,resume=False,image_loader=load_images):
    if cfg.get('tracking_mode', 'simple_tracklets') != 'simple_tracklets' or cfg.get('chunk_overlap_s', 0) != 0:
        raise ValueError('Qwen and shared SAM3 tracklets use disjoint chunks.')
    output=Path(output)
    if not resume and output.exists() and any(p.name != '.hybrid.lock' for p in output.iterdir()):raise ValueError('Output must be new/empty; use --resume explicitly')
    output.mkdir(parents=True,exist_ok=True)
    identity=dict(config=cfg,video_sha256=index['sha256'],index=fingerprint(index),start=start,end=end,implementation=implementation_fingerprint())
    fp=fingerprint(identity);checkpoint=output/'checkpoint.json'
    queries=query_schedule(index,start,end,cfg['query_interval_s'])
    # Explicit invalid-response policy; missing cache/infrastructure errors remain fatal.
    for q in queries.values():cache.require_query(q,cfg.get('invalid_qwen_policy','error'))
    committed=[];state=None;head=None
    plan=plan_chunks(index,start,end,cfg['chunk_duration_s'])
    if checkpoint.exists():
        if not resume:raise ValueError('Existing checkpoint requires --resume')
        saved=read_json(checkpoint)
        if saved['fingerprint']!=fp:raise ValueError('Resume configuration, source or implementation changed')
        plan=saved['remaining_plan'];head=saved['head']
        chain=None
        for item in saved['committed']:
            path=output/item['file']
            if sha256(path)!=item['sha256']:raise ValueError('Chunk checkpoint hash mismatch')
            part=read_json(path)
            if part['predecessor']!=chain:raise ValueError('Broken checkpoint predecessor chain')
            committed.append(part);chain=item['sha256']
        if chain!=head:raise ValueError('Checkpoint head mismatch')
        if committed:state=committed[-1]['registry']
    elif resume and (output/'manifest.json').exists():
        if read_json(output/'manifest.json')['fingerprint']!=fp:raise ValueError('Run identity mismatch')
    write_json(output/'video_index.json',index)
    write_json(output/'manifest.json',dict(status='running',fingerprint=fp,identity=identity,updated=now()))
    engine=SimpleEngine(index,cfg,cache,backend,image_loader)
    try:
        while plan:
            chunk=plan[0]
            try:result=engine.execute_chunk(chunk,state,queries)
            except Exception as exc:
                if type(exc).__name__!='OutOfMemoryError':raise
                duration=index['pts'][chunk['stop']-1]-index['pts'][chunk['start']]
                shorter=max(cfg['minimum_chunk_s'],duration/2)
                if duration<=cfg['minimum_chunk_s']+1e-8:raise
                replacement=plan_chunks(index,index['pts'][chunk['start']],end,shorter)
                if replacement[0]['stop']<=chunk['start']:raise
                plan=replacement
                import gc;gc.collect()
                import torch;torch.cuda.empty_cache()
                write_json(output/'oom_retry.json',dict(chunk=chunk,retry_duration_s=shorter,error=str(exc)))
                continue
            result['predecessor']=head
            name=f"checkpoints/{len(committed):05d}-{chunk['id']}.json"
            write_json(output/name,result);head=sha256(output/name)
            committed.append(result);state=result['registry'];plan=plan[1:]
            entries=[dict(file=f"checkpoints/{i:05d}-{c['chunk']['id']}.json",sha256=sha256(output/f"checkpoints/{i:05d}-{c['chunk']['id']}.json")) for i,c in enumerate(committed)]
            write_json(checkpoint,dict(fingerprint=fp,head=head,committed=entries,remaining_plan=plan))
        registry=Registry(index,state)
        summary=publish(output,index,committed,registry)
        write_json(output/'manifest.json',dict(status='complete',fingerprint=fp,identity=identity,summary=summary,updated=now()))
        return summary
    except Exception as exc:
        write_json(output/'manifest.json',dict(status='interrupted',fingerprint=fp,identity=identity,error=f'{type(exc).__name__}: {exc}',updated=now()))
        raise
    finally:backend.close()


def run_tracking(index,cfg,cache,backend,output,start,end,resume=False,image_loader=load_images):
    """One writer per run; the lock protects checkpoint and publication commits."""
    import fcntl
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    with (output/'.hybrid.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another writer owns this run directory')
        try:return _run_tracking(index,cfg,cache,backend,output,start,end,resume,image_loader)
        finally:fcntl.flock(lock,fcntl.LOCK_UN)
