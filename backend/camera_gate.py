"""Image-hex camera lifecycle for uploaded recordings."""
from math import sqrt,floor,hypot

def image_hex(x,y,size):
    q=(sqrt(3)/3*x-y/3)/size;r=2*y/3/size
    a,b,c=(floor(v+.5) for v in (q,r,-q-r))
    da,db,dc=abs(a-q),abs(b-r),abs(c+q+r)
    if da>db and da>dc:a=-b-c
    elif db>dc:b=-a-c
    return {'q':a,'r':b,'x':size*sqrt(3)*(a+b/2),'y':size*1.5*b}

def point(box):
    l,t,r,b=box['xyxy']
    return {'x':(l+r)/2,'y':(t+b)/2,'area':(r-l)*(b-t),'id':box.get('track_id')}

class CameraGate:
    def __init__(self):
        self.phase='listening';self.target=None;self.home=None;self.pending=None
        self.locate_count=0;self.exit_count=0;self.quiet_since=None;self.last_handoff=None
    @property
    def active(self):return self.phase in ('searching','tracking','reacquiring')
    def audio(self,flagged,now):
        if self.phase=='handed-off':
            if flagged:self.quiet_since=None
            else:
                if self.quiet_since is None:self.quiet_since=now
                if now-self.quiet_since>=1:
                    event=self.last_handoff;self.__init__();self.last_handoff=event
        elif flagged and self.phase=='listening':self.phase='searching'
    def observe(self,boxes,width,height,now):
        if not self.active:return
        candidates=[b for b in boxes if b['confidence']>=.5]
        reference=self.target or self.pending;chosen=None
        if not reference:chosen=max(candidates,key=lambda b:b['confidence'],default=None)
        else:
            chosen=next((b for b in candidates if b.get('track_id')==reference['id'] and reference['id'] is not None),None)
            if chosen is None:
                near=[]
                for box in candidates:
                    p=point(box);d=hypot(p['x']-reference['x'],p['y']-reference['y'])
                    if d<=hypot(width,height)*.12 and .2<=p['area']/reference['area']<=5:near.append((d,box))
                if near:chosen=min(near,key=lambda item:item[0])[1]
        if chosen is None:
            if self.target:self.phase='reacquiring';self.exit_count=0
            else:self.locate_count=0;self.pending=None
            return
        p=point(chosen);size=max(width,height)/14;p['cell']=image_hex(p['x'],p['y'],size);p['seen']=now
        if not self.target:
            self.locate_count+=1;self.pending=p
            if self.locate_count>=2:self.target=p;self.home=p['cell'];self.phase='tracking';self.pending=None
            return
        self.target=p;self.phase='tracking';dx=p['x']-self.home['x'];dy=p['y']-self.home['y']
        outside=max(abs(dx),abs(.5*dx+sqrt(3)/2*dy),abs(-.5*dx+sqrt(3)/2*dy))>size*sqrt(3)/2*1.1
        changed=(p['cell']['q'],p['cell']['r'])!=(self.home['q'],self.home['r'])
        self.exit_count=self.exit_count+1 if outside and changed else 0
        if self.exit_count>=3:
            self.phase='handed-off';self.quiet_since=None
            self.last_handoff={'from':self.home,'to':p['cell'],'offset_s':now,'target_id':p['id']}
    def snapshot(self):
        return {'camera_phase':self.phase,'home_hex':self.home,'target_hex':self.target['cell'] if self.target else None}
