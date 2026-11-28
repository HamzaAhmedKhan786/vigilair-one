"""Bounded small-object refinement, following the slice/detect/merge principle."""
from math import ceil
import numpy as np

def overlap(a,b):
    l,t=max(a[0],b[0]),max(a[1],b[1]);r,d=min(a[2],b[2]),min(a[3],b[3])
    intersection=max(0,r-l)*max(0,d-t)
    return intersection/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)

def merge(detections,iou=.5):
    ordered=sorted(detections,key=lambda d:-d['confidence']);kept=[]
    for item in ordered:
        if not any(item['class_id']==k['class_id'] and overlap(item['bbox_xyxy'],k['bbox_xyxy'])>=iou for k in kept):kept.append(item)
    return kept[:100]

def refine(rgb,predict,mode='quad',full=None):
    height,width=rgb.shape[:2]
    full=predict(rgb) if full is None else full
    if max(width,height)<=512:return full
    if mode=='anchored':return anchored(rgb,predict,full)
    regions=[]
    if mode=='quad':
        tw,th=min(width,ceil(width/1.8)),min(height,ceil(height/1.8))
        regions=[(x,y,x+tw,y+th) for y in (0,height-th) for x in (0,width-tw)]
    elif mode=='roi':
        candidates=sorted((p for p in full if p['class_id']==0 and p['confidence']>=.01),key=lambda p:-p['confidence'])
        for p in candidates:
            l,t,r,b=p['bbox_xyxy'];cx,cy=(l+r)/2,(t+b)/2
            side=min(max(width,height)*.4,max(width,height));tw=min(width,int(side));th=min(height,int(side))
            x=max(0,min(width-tw,int(cx-tw/2)));y=max(0,min(height-th,int(cy-th/2)));region=(x,y,x+tw,y+th)
            if any(overlap(region,old)>.5 for old in regions):continue
            regions.append(region)
            if len(regions)==2:break
    else:raise ValueError('Unknown refinement mode')
    combined=list(full)
    for l,t,r,b in regions:
        for p in predict(np.ascontiguousarray(rgb[t:b,l:r])):
            if p['class_id']!=0:continue
            x1,y1,x2,y2=p['bbox_xyxy']
            combined.append(dict(p,bbox_xyxy=[x1+l,y1+t,x2+l,y2+t]))
    return merge(combined)


def anchored(rgb,predict,full):
    """Replace a small coarse query only with a stronger nearby crop result."""
    height,width=rgb.shape[:2];combined=list(full);regions=[]
    candidates=sorted((p for p in full if p['class_id']==0 and p['confidence']>=.1
        and max((p['bbox_xyxy'][2]-p['bbox_xyxy'][0])*384/width,(p['bbox_xyxy'][3]-p['bbox_xyxy'][1])*384/height)<24),key=lambda p:-p['confidence'])
    for anchor in candidates:
        l,t,r,b=anchor['bbox_xyxy'];cx,cy=(l+r)/2,(t+b)/2;side=int(max(width,height)*.4)
        tw,th=min(width,side),min(height,side);x=max(0,min(width-tw,int(cx-tw/2)));y=max(0,min(height-th,int(cy-th/2)));region=(x,y,x+tw,y+th)
        if any(overlap(region,old)>.5 for old in regions):continue
        regions.append(region);near=[]
        for p in predict(np.ascontiguousarray(rgb[y:y+th,x:x+tw])):
            if p['class_id']!=0 or p['confidence']<anchor['confidence']:continue
            a,c,d,e=p['bbox_xyxy'];px,py=(a+d)/2+x,(c+e)/2+y
            if (px-cx)**2+(py-cy)**2>(side*.08)**2:continue
            near.append(dict(p,bbox_xyxy=[a+x,c+y,d+x,e+y]))
        if near:
            combined=[p for p in combined if p is not anchor];combined.append(max(near,key=lambda p:p['confidence']))
        if len(regions)==2:break
    return merge(combined)


def reject_class_conflicts(detections,target_ids=(0,),iou=.5):
    """Reject target boxes with a stronger, overlapping alternative class."""
    other=[p for p in detections if p['class_id'] not in target_ids]
    return [p for p in detections if p['class_id'] not in target_ids or not any(
        q['confidence']>p['confidence'] and overlap(q['bbox_xyxy'],p['bbox_xyxy'])>=iou for q in other)]
