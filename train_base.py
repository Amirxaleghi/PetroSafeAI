"""GPU training, validation-only threshold selection, and frozen held-out evaluation."""
import csv,gc,hashlib,json,os,shutil,sys,time,zipfile
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'outputs'; DATA=ROOT/'dataset'
THRESHOLDS=[.005,.01,.025,.05,.075,.1,.125,.15,.175,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95]
NAMES=['Helmet','No_Helmet']

def dump(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def clear():
    gc.collect();torch.cuda.empty_cache()
def metric(tp,fp,fn):
    p=tp/(tp+fp) if tp+fp else 0.;r=tp/(tp+fn) if tp+fn else 0.
    return dict(tp=tp,fp=fp,fn=fn,precision=p,recall=r,f2=5*p*r/(4*p+r) if 4*p+r else 0.)
def iou(a,b):
    x1=np.maximum(a[0],b[:,0]);y1=np.maximum(a[1],b[:,1]);x2=np.minimum(a[2],b[:,2]);y2=np.minimum(a[3],b[:,3]);i=np.maximum(x2-x1,0)*np.maximum(y2-y1,0)
    u=(a[2]-a[0])*(a[3]-a[1])+(b[:,2]-b[:,0])*(b[:,3]-b[:,1])-i
    return i/np.maximum(u,1e-12)
def match(gt,pred):
    """Confidence-ordered one-to-one matches, class-specific IoU >=0.5."""
    if not len(pred):return []
    used=set(); matches=[]
    for p in sorted(pred,key=lambda x:-x[4]):
        ix=[j for j,g in enumerate(gt) if j not in used and int(g[4])==int(p[5])]
        correct=False
        if ix:
            scores=iou(p[:4],gt[ix,:4]);j=int(np.argmax(scores))
            if scores[j]>=.5:used.add(ix[j]);correct=True
        matches.append((int(p[5]),float(p[4]),correct))
    return matches

def counts_at(matches,gtcounts,thresholds):
    out=[]
    for c,t in enumerate(thresholds):
        tp=sum(1 for k,s,ok in matches if k==c and s>=t and ok)
        fp=sum(1 for k,s,ok in matches if k==c and s>=t and not ok)
        out.append(dict(class_name=NAMES[c],threshold=t,**metric(tp,fp,gtcounts[c]-tp)))
    return out

def select_threshold(rows):
    eligible=[r for r in rows if r['precision']>=.90 and r['tp']>0]
    if eligible:return max(eligible,key=lambda r:(r['recall'],r['precision'],-r['threshold'])),True
    return max(rows,key=lambda r:(r['f2'],r['precision'],-r['threshold'])),False

def ground_truth(p,w,h):
    out=[]
    for line in p.read_text().splitlines():
        c,x,y,bw,bh=map(float,line.split());out.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h,c])
    return np.asarray(out,dtype=float).reshape(-1,5)
def write_csv(p,rows):
    if not rows:return
    with p.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def evaluate(weight,split,size,work,thresholds=None):
    """AP from Ultralytics; independent operating point matching with directory loader."""
    print('Evaluating',split,flush=True)
    dest=work/'evaluation'/split;dest.mkdir(parents=True,exist_ok=True)
    m=YOLO(str(weight));v=m.val(data=str(DATA/(split+'.yaml')),imgsz=size,batch=8,workers=2,device=0,half=True,plots=True,project=str(dest),name='ap',exist_ok=True,conf=.001,iou=.7,max_det=300,verbose=True)
    box=v.box
    ap=dict(precision=float(box.mp),recall=float(box.mr),mAP50=float(box.map50),mAP50_95=float(box.map),per_class={})
    for i,c in enumerate(box.ap_class_index):
        p,r,a50,a=box.class_result(i);ap['per_class'][NAMES[int(c)]]=dict(precision=float(p),recall=float(r),AP50=float(a50),AP50_95=float(a))
    ap['speed_ms']={k:float(x) for k,x in v.speed.items()};dump(dest/'ap_metrics.json',ap);del m,v,box;clear()
    paths=DATA/'images'/split;expected=set(json.loads((DATA/'ready.json').read_text())['files'][split]);seen=set();gtcounts=[0,0];matches=[]
    m=YOLO(str(weight));gen=m.predict(source=str(paths),stream=True,batch=8,imgsz=size,device=0,half=True,conf=.001,iou=.7,max_det=300,verbose=False,agnostic_nms=False)
    for res in gen:
        name=Path(res.path).name; assert name in expected and name not in seen,name;seen.add(name)
        h,w=res.orig_shape;gt=ground_truth(DATA/'labels'/split/(Path(name).stem+'.txt'),w,h)
        for c in range(2):gtcounts[c]+=int((gt[:,4]==c).sum())
        b=res.boxes
        pred=np.column_stack((b.xyxy.float().cpu().numpy(),b.conf.float().cpu().numpy(),b.cls.float().cpu().numpy())) if b is not None and len(b) else np.empty((0,6))
        matches.extend(match(gt,pred))
    del gen,m;clear();assert seen==expected,(split,len(seen),len(expected))
    ready=json.loads((DATA/'ready.json').read_text())['counts'][split]; assert gtcounts==[ready['Helmet'],ready['No_Helmet']],(gtcounts,ready)
    if thresholds is None:
        rows=[r for t in THRESHOLDS for r in counts_at(matches,gtcounts,[t,t])];write_csv(dest/'threshold_grid.csv',rows)
        chosen=[select_threshold([r for r in rows if r['class_name']==n]) for n in NAMES];thresholds=[r['threshold'] for r,ok in chosen]
        dump(work/'thresholds.json',dict(source='valid (HHW only)',minimum_precision=.90,thresholds=dict(zip(NAMES,thresholds)),precision_floor_met=dict(zip(NAMES,[ok for r,ok in chosen])),selection=[r for r,ok in chosen],weight_sha256=digest(weight),imgsz=size,matching_iou=.5,predict_nms_iou=.7,max_det=300))
    op=counts_at(matches,gtcounts,thresholds);write_csv(dest/'fixed_operating_points.csv',op)
    return dict(images=len(seen),ground_truth=dict(zip(NAMES,gtcounts)),ap=ap,operating_points=op),thresholds

def main():
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    assert torch.cuda.is_available()
    model=os.environ.get('MODEL','yolo11m').removesuffix('.pt');assert model in ['yolo11s','yolo11m','yolo11l','yolo11x']
    epochs=int(os.environ.get('EPOCHS','80'));size=int(os.environ.get('IMGSZ','640'));assert epochs>=1 and size%32==0 and 320<=size<=1280
    batch=float(os.environ.get('BATCH','.75'));assert batch>0 and (batch<1 or batch.is_integer());batch=int(batch) if batch>=1 else batch
    cpu=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1
    # Avoid spawning too many loader processes on limited RAM/shared memory.
    workers=min(6,max(0,cpu-2));shm=shutil.disk_usage('/dev/shm').total if Path('/dev/shm').exists() else 0
    if shm<512*1024**2: workers=0
    elif shm<2*1024**3:workers=min(workers,2)
    workers=int(os.environ.get('WORKERS',str(workers)));assert workers>=0
    config=dict(model=model,epochs=epochs,imgsz=size,batch=batch,workers=workers,seed=42,archive_sha256=json.loads((DATA/'ready.json').read_text())['archive_sha256'],optimizer='AdamW',lr0=.001,lrf=.05)
    tag=model+f'_{size}_{epochs}_'+hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:8]
    work=OUT/tag;work.mkdir(parents=True,exist_ok=True);dump(work/'config.json',config)
    run=work/'training';last=run/'weights'/'last.pt';best=run/'weights'/'best.pt';done=work/'training_done.json'
    print('Training config:',config,'\nOutput:',work,flush=True)
    if not done.exists():
        resumed=False;completed=False;start=time.time()
        if last.exists():
            # Local checkpoint written by this pipeline only; never load untrusted .pt files.
            ckpt=torch.load(last,map_location='cpu',weights_only=False);completed=ckpt.get('optimizer') is None and int(ckpt.get('epoch',-1))==-1 and best.exists();del ckpt;clear()
            if not completed:
                print('Resuming last checkpoint:',last,flush=True);YOLO(str(last)).train(resume=True,device=0);resumed=True;clear()
        if not resumed and not completed:
            kwargs=dict(data=str(DATA/'valid.yaml'),epochs=epochs,imgsz=size,batch=batch,device=0,workers=workers,cache='disk',amp=True,patience=18,optimizer='AdamW',lr0=.001,lrf=.05,cos_lr=True,seed=42,deterministic=False,mosaic=.65,close_mosaic=10,scale=.4,translate=.1,fliplr=.5,hsv_h=.015,hsv_s=.5,hsv_v=.35,mixup=0.,save=True,save_period=5,plots=True,project=str(work),name='training',exist_ok=True,val=True)
            retry=False
            try: YOLO(model+'.pt').train(**kwargs)
            except torch.cuda.OutOfMemoryError:
                if last.exists():raise RuntimeError('CUDA OOM after checkpoint; rerun with same options after freeing GPU memory; do not change the config mid-run.')
                retry=True
            clear()
            if retry:
                print('Initial GPU OOM; retry with conservative batch=8',flush=True);kwargs['batch']=8;YOLO(model+'.pt').train(**kwargs)
            clear()
        assert best.is_file(),'best.pt not found'
        dump(done,dict(weight_sha256=digest(best),elapsed_this_invocation_seconds=time.time()-start,resumed=resumed,recovered_completed=completed))
    else:
        assert best.is_file() and json.loads(done.read_text())['weight_sha256']==digest(best),'Training weight changed'
    # Keep the initialization checkpoint for domain adaptation. No test tuning.
    shutil.copy2(best, OUT / 'selected_helmet.pt')
    print('Initialization checkpoint:', OUT / 'selected_helmet.pt', flush=True)

if __name__ == '__main__':
    main()
