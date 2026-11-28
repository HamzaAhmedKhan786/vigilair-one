import numpy as np
from backend.sensors.small_object_refinement import refine,merge

def detection(box,score=.9,cls=0):return dict(bbox_xyxy=box,confidence=score,class_id=cls,class_name='drone')

def test_roi_restores_full_image_coordinates_and_bounds_work():
    image=np.zeros((600,1000,3),np.uint8);calls=[]
    coarse=[detection([890,490,910,510],.1)]
    def cropped(pixels):
        calls.append(pixels.shape)
        return [detection([290,290,310,310]),detection([10,10,20,20],cls=1)]
    result=refine(image,cropped,'roi',coarse)
    assert calls==[(400,400,3)]
    assert result[0]['bbox_xyxy']==[890,490,910,510]
    assert len(result)==1 # Duplicate coarse query suppressed; other-class crop discarded.

def test_crop_budget_and_class_aware_duplicate_suppression():
    image=np.zeros((700,1000,3),np.uint8);calls=[]
    coarse=[detection([x,20,x+10,30],.5) for x in [20,500,900]]
    refine(image,lambda p:calls.append(p.shape) or [],'roi',coarse)
    assert len(calls)<=2
    result=merge([detection([0,0,10,10]),detection([0,0,10,10],.8),detection([0,0,10,10],.7,1)])
    assert len(result)==2
