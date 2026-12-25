import sys, json, os, gzip
os.chdir('/home/user/v100/r53'); sys.path[:0]=['/home/user/v100/r53','/home/user/v100/src','/home/user/v100/nb','/mnt/project-files/notes/demo_video_2911']
import tinh53 as t, fa26_common as C, numpy as np, random
from multiprocessing import Pool
H={'B-V1':['Lp2tnd'],'B-V2':['Ld4v','Ld4s1v'],'B-V3':t.V3,'khong_syn':t.KSYN}
YP='/tmp/kq82/du_doan_%s_nomad_lat.json.gz'
def Yd(d,gt):
    nm={i['file_name']:i['id'] for i in gt['images']}; o=[]; mat=0
    for k,v in d.items():
        q=nm.get(k) or next((nm[x] for x in (k,'nomad/'+k,k.split('/')[-1]) if x in nm),None)
        if q is None: mat+=1; continue
        for b in v:
            sc=b['score'] if isinstance(b,dict) else b[4]; bb=b['bbox'] if isinstance(b,dict) else b[:4]
            if sc>=t.CUT: o.append(dict(image_id=q,bbox=bb,score=sc,category_id=1))
    print('khong khop ten',mat,len(o)); return o
def lay(h):
    if h not in ('yolo26l','yolov8l','yolo11l'): return t.he(H[h],'test','nomad')
    d=json.load(gzip.open(YP%h)); gt=t.P('Lp2tnd','test','nomad')['gt']; return gt,Yd(d,gt)
def f(j):
    a,b,k=j; xs=t.KC[k] if k in t.KC else (10,30,50,70,90); gt,da=lay(a); _,db=lay(b); act={i['id']:i['actor'] for i in gt['images']}
    im=t.nid(gt,xs); AC=sorted({act[i] for i in im}); vt={x:q for q,x in enumerate(AC)}; r=[]
    for d in (da,db):
        T,I,N=t.khop(gt,d,set(range(101)),im); na=np.zeros(len(AC))
        for i,n in N.items(): na[vt[act[i]]]+=n
        r.append((T,np.array([vt[act[i]] for i in I],int),na))
    g=lambda w:[t.ap(T,w[I],float(w@na)) for T,I,na in r]; p=g(np.ones(len(AC))); rng=random.Random(0); X=[]
    for _ in range(2000):
        w=np.zeros(len(AC))
        for _ in AC: w[rng.randrange(len(AC))]+=1
        x=g(w); X.append(x[0]-x[1])
    X=np.array(X); return j,[round(v,2) for v in p],round(p[0]-p[1],2),[round(float(np.quantile(X,q)),2) for q in (.025,.975)],int((X<=0).sum())
def don(r):
    gt,d=t.he([r],'test','nomad'); return r,[round(C.coco_metrics(gt,d,img_ids=t.nid(gt,x))['AP50'],2) for x in ((10,30,50),(70,90))]
def yolo(_):
    gt,d=lay('YOLO26l'); o={}
    for k,xs in {'10-50m':(10,30,50),'70-90m':(70,90),'tat_ca':(10,30,50,70,90)}.items():
        im=t.nid(gt,xs); o[k]=[C.coco_metrics(gt,d,img_ids=im)['AP50'],{v:x[1] for v,x in t.bang(gt,d,im).items() if 'dung' in v}]
    return o
def diem(h):
    gt,d=lay(h); return h,{k:round(C.coco_metrics(gt,d,img_ids=t.nid(gt,x))['AP50'],2) for k,x in {'10-50':(10,30,50),'70-90':(70,90),'het':(10,30,50,70,90)}.items()}
if __name__=='__main__':
    with Pool(4) as p:
        z=p.map_async(diem,['yolo26l','yolov8l','yolo11l'],1)
        for r in p.imap(f,[('yolo26l','yolov8l','10-50m'),('yolo26l','yolo11l','10-50m')],1): print(*r,flush=True)
        for r in z.get(): print(*r)
