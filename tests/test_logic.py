import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "persone_confermate/app"))
import numpy as np, cv2
from logic import *

BED=(.2,.3,.8,1.); DOOR=(.85,.2,1.,.9)
A=(.25,.4,.42,.9); B=(.5,.4,.68,.9); BOTH=(.25,.4,.68,.9)
def feed(r,boxes,t,sec):
    for _ in range(sec): t+=1; r.update(boxes,t)
    return t
def room(**k): return Room(BED,DOOR,**k)

def test_flash_is_ignored():
    r=room(); r.update([A],1); r.update([],2); r.update([],3); assert r.count==0
def test_two_merge_into_one_stay_two():
    r=room(); t=feed(r,[A,B],0,5); assert r.count==2
    t=feed(r,[BOTH],t,3600*3); assert r.count==2 and len(r.remembered)==1
    t=feed(r,[A,B],t,5); assert r.count==2 and not r.remembered
def test_one_of_two_leaves():
    r=room(); t=feed(r,[A,B],0,5); t=feed(r,[BOTH],t,60)
    for x in np.linspace(.5,.84,12): t=feed(r,[A,(x,.3,x+.15,.85)],t,1)
    t=feed(r,[A],t,10); assert r.count==1
def test_walk_out_gives_zero():
    r=room(); t=0
    for x in np.linspace(.5,.84,12): t=feed(r,[(x,.1,x+.15,.6)],t,1)
    t=feed(r,[],t,6); assert r.count==0
def test_small_door_in_corner():
    r=Room((.23,.05,.76,1.),(.02,.92,.08,1.)); t=0
    for x in np.linspace(.15,.0,8): t=feed(r,[(x,.3,x+.18,1.)],t,1)
    assert r.count==1
    t=feed(r,[],t,5); assert r.count==0
def test_small_door_does_not_empty_bed():
    r=Room((.23,.05,.76,1.),(.02,.92,.08,1.)); t=feed(r,[(.3,.3,.7,.9)],0,5)
    feed(r,[],t,60); assert r.count==1
def test_hidden_alone_expires():
    r=room(hold_alone=600); t=feed(r,[A],0,5); t=feed(r,[],t,300); assert r.count==1
    t=feed(r,[],t,400); assert r.count==0
def test_no_zones_goes_to_zero():
    r=Room(); t=feed(r,[A],0,5); feed(r,[],t,30); assert r.count==0
def test_newcomer_with_one_in_bed():
    r=room(); t=feed(r,[A],0,5); feed(r,[A,(.86,.2,.98,.8)],t,4); assert r.count==2

def scene(seed=1):
    g=np.random.default_rng(seed); im=cv2.resize(g.integers(0,255,(27,48),np.uint8),(1920,1080),interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(im,(780,40),(1010,320),200,-1)
    for y in range(80,300,40): cv2.line(im,(800,y),(990,y),40,8)
    return im
STUFA=(780/1920,40/1080,1010/1920,320/1080)
def test_stove_known_but_not_blind():
    im=scene(); t=[Taught("stufa",STUFA,[patch(im,STUFA)])]; d=Det("persona",.8,STUFA)
    noise=np.random.default_rng(3).normal(0,6,im.shape)
    dim=np.clip(im*.6+15+noise,0,255).astype(np.uint8)
    assert explain_by_object(d,im,t)=="stufa" and explain_by_object(d,dim,t)=="stufa"
    p=im.copy(); cv2.ellipse(p,(895,190),(80,150),0,0,360,90,-1); cv2.circle(p,(895,90),45,170,-1)
    assert explain_by_object(d,p,t) is None
    assert explain_by_object(Det("persona",.8,(.4,.03,.55,.95)),im,t) is None
def test_double_box_same_body():
    assert len(merge_people([Det("p",.84,(.51,.31,.71,.87)),Det("p",.7,(.44,.06,.71,.87))]))==1
    assert len(merge_people([Det("p",.84,A),Det("p",.8,B)]))==2
