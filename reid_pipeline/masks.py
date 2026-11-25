"""Uncompressed COCO-style column-major RLE; bbox uses exclusive right/bottom."""
import numpy as np


def encode(mask):
    a=np.asarray(mask,dtype=bool)
    if a.ndim != 2: raise ValueError('Mask must be HxW')
    flat=a.ravel(order='F'); counts=[]; previous=False; length=0
    changes=np.flatnonzero(flat[1:] != flat[:-1])+1
    runs=np.diff(np.r_[0,changes,len(flat)]).tolist()
    if len(flat) and flat[0]: counts.append(0)
    counts.extend(runs)
    return {'size':list(a.shape),'counts':counts,'order':'F'}


def decode(rle):
    if rle.get('order','F') != 'F': raise ValueError('Unsupported RLE order')
    h,w=rle['size']; counts=rle['counts']
    if any(not isinstance(n,int) or n<0 for n in counts) or sum(counts)!=h*w:
        raise ValueError('Invalid RLE counts')
    values=np.arange(len(counts))%2
    return np.repeat(values,counts).astype(bool).reshape((h,w),order='F')


def bbox(mask):
    y,x=np.nonzero(mask)
    if not len(x): return None
    return [int(x.min()),int(y.min()),int(x.max()-x.min()+1),int(y.max()-y.min()+1)]


def iou(a,b):
    a=decode(a); b=decode(b)
    if a.shape!=b.shape: raise ValueError('Mask shape mismatch')
    union=np.logical_or(a,b).sum()
    return float(np.logical_and(a,b).sum()/union) if union else 0.0
