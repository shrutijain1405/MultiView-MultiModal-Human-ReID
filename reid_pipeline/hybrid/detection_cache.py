"""Atomic caches distinguish failed inference from valid negative evidence."""
from pathlib import Path
from ..common import write_json, read_json, fingerprint
from .config import detector_fingerprint

class DetectionCache:
    def __init__(self, root, index, cfg):
        self.root = Path(root)
        self.identity = dict(video_sha256=index['sha256'], detector=detector_fingerprint(cfg))
        self.namespace = fingerprint(self.identity)
    def path(self, query):
        # Bootstrap and scheduled calls for the same frame share actual inference.
        return self.root/self.namespace/f"f{query['source_video_frame']:09d}.json"
    def get(self, query):
        p = self.path(query)
        if not p.exists(): return None
        record = read_json(p)
        if record['cache_identity'] != self.identity or record['source_video_frame'] != query['source_video_frame'] or abs(record['source_video_pts_seconds']-query['source_video_pts_seconds']) > 1e-8:
            raise ValueError('Cache identity or frame mismatch')
        return dict(record,query_id=query['query_id'],bootstrap=query['bootstrap'])
    def put(self, query, result):
        record = dict(result, **query, cache_identity=self.identity)
        write_json(self.path(query), record)
        return record
    def require_success(self, query):
        record = self.get(query)
        if record is None or record['status'] not in ('success', 'empty'):
            raise RuntimeError(f"Missing successful Qwen query: {query['query_id']}; populate detector cache first")
        if (record['status']=='empty') != (not record['detections']): raise ValueError('Inconsistent query status')
        return record
    def require_query(self, query, policy='error'):
        if policy not in ('error', 'no_evidence'): raise ValueError('Unknown invalid-query policy')
        record = self.get(query)
        if policy == 'no_evidence' and record is not None and record['status'] == 'invalid':
            if record.get('detections') != [] or not isinstance(record.get('raw_response'), str) or not record.get('error'):
                raise ValueError('Invalid response must preserve diagnostics and contain no usable detections')
            return record
        # Missing records, failed inference and corrupt records remain fatal.
        return self.require_success(query)
