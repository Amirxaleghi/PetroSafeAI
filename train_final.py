"""Final: domain adaptation + validation-only model and threshold selection.
No new external downloads. Historical tests are optional post-selection regression only.
"""
import os, sys, json, shutil, hashlib, csv, time, zipfile, collections, gc, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from ultralytics import YOLO
import ultralytics
ROOT=Path(os.environ.get('PETRO_BASE',Path(__file__).resolve().parent)).resolve()
sys.path.insert(0,str(ROOT))
import prepare_data as oldprep
import train_base as oldeval
OUT=ROOT/'outputs_final'; OLD=ROOT/'dataset'; DATA=ROOT/'dataset_final'; BASE=ROOT/'outputs'/'selected_helmet.pt'
REFERENCE_BASE_SHA='fbd1a7dc9ec8cb08341123e40470a400e77580454d10460494ecb763ab9ae055'
BASE_SHA = None
ARCH_SHA='f506db54ad03383ee1a4b1afaba36bddbd3348b45c6076940d1f9838cffb2b96'
NAMES=['Helmet','No_Helmet']; SPLITS=('valid','warehouse_valid')
GRID=sorted(set(oldeval.THRESHOLDS+[.3,.4,.5,.6,.7,.8,.9,.95]))
EXT={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}

def load(p):return json.loads(p.read_text())
def sha(p):return oldprep.sha(p)
def dump(p,x):oldeval.dump(p,x)
def clear():gc.collect();torch.cuda.empty_cache()
def copy(src,dst):
    if dst.exists():raise RuntimeError(f'Duplicate destination {dst}')
    shutil.copy2(src,dst)
def verify_split(root,split,manifest):
    d=root/'images'/split; labs=root/'labels'/split
    actual={p.name for p in d.iterdir() if p.is_file() and p.suffix.lower() in EXT}
    if actual!=set(manifest):raise RuntimeError(f'Image set changed: {split}')
    if {p.name for p in labs.glob('*.txt')}!={Path(n).stem+'.txt' for n in manifest}:raise RuntimeError(f'Label set changed: {split}')
    for n,checks in manifest.items():
        if [sha(d/n),sha(labs/(Path(n).stem+'.txt'))]!=checks:raise RuntimeError(f'Hash mismatch {split}/{n}')
def yamlfile(p,train,val):
    # JSON arrays/strings are valid YAML and preserve absolute paths.
    p.write_text('path: '+json.dumps(str(ROOT))+'\ntrain: '+json.dumps(str(train))+'\nval: '+json.dumps(val)+'\nnames: [Helmet, No_Helmet]\n')

def prepare_data():
    ready=load(OLD/'ready.json'); audit=load(ROOT/'outputs'/'data_audit.json')
    assert ready['archive_sha256']==ARCH_SHA==audit['archive_sha256']
    assert len(ready['files']['train'])==4847
    for split in ('train',*SPLITS):verify_split(OLD,split,ready['files'][split])
    source_sha=audit['source_json_sha256']['train']; found=[]
    for p in (ROOT/'downloads'/'raw').rglob('_annotations.coco.json'):
        if p.parent.name=='train' and sha(p)==source_sha:found.append(p)
    if len(found)!=1:raise RuntimeError('Original train COCO not found. Preserve initial-stage downloads/raw.')
    p=found[0]; doc=load(p); assert {c['id']:c['name'] for c in doc['categories']}=={0:'head',1:'helmet'}
    images=[i for i in doc['images'] if i['source_dataset']=='helmet_dataset_industrial']; assert len(images)==570
    assert {int(i['frame']) for i in images}==set(range(1,571)), 'Unexpected frame ranges'
    groups=collections.defaultdict(list)
    for a in doc['annotations']:groups[a['image_id']].append(a)
    # Held-out hashes used only as metadata for exact dedup; no held-out image bytes opened here.
    existing={h[0] for files in ready['files'].values() for h in files.values()}
    with ThreadPoolExecutor(max_workers=6) as ex:
        checked=list(ex.map(oldprep.inspect,[('train',p,i,groups[i['id']]) for i in images]))
    accepted=[]; rejected=[]
    for r,e in checked:
        if e:rejected.append(e);continue
        if r['sha'] in existing:rejected.append(dict(name=r['name'],reason='exact duplicate'));continue
        existing.add(r['sha']);accepted.append(r)
    if len(accepted)<500:raise RuntimeError('Too many missing/duplicate warehouse frames; inspect data before training')
    marker=DATA/'ready.json'
    info=dict(archive_sha256=ARCH_SHA,original_train_json_sha256=source_sha,base_train=4847,warehouse_unique=len(accepted),warehouse_repetitions=2,warehouse_boxes={NAMES[c]:sum(r['counts'][c] for r in accepted) for c in range(2)},rejected=rejected,warehouse_frame_range=[1,570],notes=['Repeat warehouse training images intentionally; not independent observations','Warehouse validation frames 581–733 and test 744–815 from same video','No original files changed; exact duplicate filtering is not scene independence'])
    expected={}
    for n,checks in ready['files']['train'].items():expected['hhw_'+n]=checks
    for r in accepted:
        labhash=hashlib.sha256(r['label'].encode('ascii')).hexdigest()
        for j in range(2):expected[f'wh{j}_'+r['name']]=[r['sha'],labhash]
    if marker.exists():
        existing_marker=load(marker);assert existing_marker['files']==expected and existing_marker['info']==info,'Prepared Final data changed'
        verify_split(DATA,'train',expected)
    else:
        # Incomplete builds can be inspected; only delete the explicitly scoped staging directory.
        stage=ROOT/'dataset_final_staging'
        if DATA.exists():raise RuntimeError('Unmarked dataset_final exists; move it aside manually.')
        if stage.exists():shutil.rmtree(stage)
        di=stage/'images'/'train';dl=stage/'labels'/'train';di.mkdir(parents=True);dl.mkdir(parents=True)
        for n in ready['files']['train']:
            copy(OLD/'images'/'train'/n,di/('hhw_'+n));copy(OLD/'labels'/'train'/(Path(n).stem+'.txt'),dl/('hhw_'+Path(n).stem+'.txt'))
        for r in accepted:
            for j in range(2):
                n=f'wh{j}_'+r['name'];copy(r['path'],di/n);(dl/(Path(n).stem+'.txt')).write_text(r['label'],encoding='ascii')
        verify_split(stage,'train',expected);dump(stage/'ready.json',dict(files=expected,info=info));stage.rename(DATA)
    yamlfile(DATA/'train.yaml',DATA/'images'/'train',[str(OLD/'images'/s) for s in SPLITS])
    dump(OUT/'data_audit_final.json',info|{'training_entries':len(expected),'unique_training_images':4847+len(accepted)})
    print('Final training entries:',len(expected),'warehouse unique:',len(accepted),flush=True)
    return ready

def train_model():
    epochs=int(os.environ.get('PETRO_EPOCHS','40'));size=int(os.environ.get('PETRO_IMGSZ','800'));batch=float(os.environ.get('PETRO_BATCH','.90'))
    assert 10<=epochs<=150 and 640<=size<=960 and size%32==0 and batch>0 and (batch<1 or batch.is_integer())
    batch=int(batch) if batch>=1 else batch
    workers=min(6,max(0,len(os.sched_getaffinity(0))-2)); shm=shutil.disk_usage('/dev/shm').total
    if shm<512*1024**2:workers=0
    elif shm<2*1024**3:workers=min(workers,2)
    config=dict(epochs=epochs,imgsz=size,batch=batch,workers=workers,base_sha256=BASE_SHA,seed=42,lr0=.00025,optimizer='AdamW',data_sha256=sha(DATA/'ready.json'))
    cp=OUT/'config.json'
    if cp.exists() and load(cp)!=config:raise RuntimeError('Final settings changed. Resume with original settings, or move outputs_final to a backup before a new experiment.')
    dump(cp,config)
    work=OUT/'training';last=work/'weights'/'last.pt';best=work/'weights'/'best.pt';done=OUT/'training_done.json'
    if done.exists():
        d=load(done); assert sha(best)==d['best_sha256'] and sha(last)==d['last_sha256'];return best,last,size
    kwargs=dict(data=str(DATA/'train.yaml'),epochs=epochs,imgsz=size,batch=batch,workers=workers,device=0,amp=True,cache='disk',patience=12,optimizer='AdamW',lr0=.00025,lrf=.08,cos_lr=True,warmup_epochs=2,seed=42,deterministic=False,mosaic=.30,close_mosaic=8,scale=.30,translate=.08,degrees=5,hsv_h=.012,hsv_s=.35,hsv_v=.35,fliplr=.5,mixup=0.,save=True,save_period=5,plots=True,project=str(OUT),name='training',exist_ok=True,val=True)
    start=time.time(); attempts=[]; current_batch=batch; finished=False
    # OOM fallback restarts only this process/model, retaining completed epoch checkpoints.
    for attempt in range(3):
        resume=False
        if last.exists():
            ck=torch.load(last,map_location='cpu',weights_only=False)
            finished=ck.get('optimizer') is None and int(ck.get('epoch',-1))==-1 and best.exists()
            if not finished and int(ck.get('epoch',-1))+1>=epochs and best.exists():finished=True
            resume=not finished;del ck;clear()
        if finished:break
        try:
            if resume:
                args=dict(resume=True,device=0)
                if attempt:args['batch']=current_batch
                YOLO(str(last)).train(**args)
            else:YOLO(str(BASE)).train(**(kwargs|{'batch':current_batch}))
            finished=True
        except torch.cuda.OutOfMemoryError as exc:
            attempts.append(dict(attempt=attempt+1,batch=current_batch,error=str(exc)))
            print('OOM; will retry with smaller batch.',flush=True)
        clear()
        if finished:break
        current_batch=8 if attempt==0 else 4
    if not finished:raise RuntimeError('Training failed after memory fallback; checkpoints retained')
    assert best.exists() and last.exists()
    dump(done,dict(best_sha256=sha(best),last_sha256=sha(last),elapsed_this_invocation_seconds=time.time()-start,oom_retries=attempts))
    return best,last,size

def scan(weight,split,size,ready):
    # Directory loader honors batch=8; never pass thousands of file paths as one in-memory list.
    expected=ready['files'][split]; d=OLD/'images'/split
    for batch in (8,2,1):
        model=None;gen=None;res=None;bad=False;records={}
        try:
            model=YOLO(str(weight));gen=model.predict(source=str(d),stream=True,batch=batch,imgsz=size,device=0,half=True,conf=.001,iou=.7,max_det=300,verbose=False,agnostic_nms=False)
            for res in gen:
                n=Path(res.path).name; assert n in expected and n not in records
                h,w=res.orig_shape;gt=oldeval.ground_truth(OLD/'labels'/split/(Path(n).stem+'.txt'),w,h);b=res.boxes
                pr=np.column_stack((b.xyxy.float().cpu().numpy(),b.conf.float().cpu().numpy(),b.cls.float().cpu().numpy())) if b is not None and len(b) else np.empty((0,6))
                records[n]=([int((gt[:,4]==c).sum()) for c in range(2)],oldeval.match(gt,pr))
        except torch.cuda.OutOfMemoryError:bad=True
        finally:
            if gen is not None:gen.close()
            del gen,model,res;clear()
        if bad:print('Inference OOM, reduce batch:',batch,flush=True);continue
        assert set(records)==set(expected)
        assert [sum(v[0][c] for v in records.values()) for c in range(2)]==[ready['counts'][split][n] for n in NAMES]
        return records
    raise RuntimeError('Inference OOM even at batch 1')

def grid_for(records):
    totals=[sum(v[0][c] for v in records.values()) for c in range(2)]
    matches=[m for v in records.values() for m in v[1]]
    return {t:oldeval.counts_at(matches,totals,[t,t]) for t in GRID}

def choose(grids,c):
    rows=[]
    for t in GRID:
        a,b=[grids[s][t][c] for s in SPLITS]; floor=a['precision']>=.90 and b['precision']>=.90 and min(a['tp'],b['tp'])>0
        rows.append(dict(threshold=t,floor=floor,worst_recall=min(a['recall'],b['recall']),worst_f2=min(a['f2'],b['f2']),mean_recall=(a['recall']+b['recall'])/2,domains={SPLITS[0]:a,SPLITS[1]:b}))
    feasible=[r for r in rows if r['floor']]
    return max(feasible,key=lambda r:(r['worst_recall'],r['mean_recall'],r['worst_f2'])) if feasible else max(rows,key=lambda r:(r['worst_f2'],r['worst_recall'],r['mean_recall']))

def rank(c,ref):
    nh=c['selection']['No_Helmet'];h=c['selection']['Helmet'];
    # Prevent buying warehouse improvement with a large HHW no-helmet recall regression.
    guard=nh['domains']['valid']['recall']>=ref['selection']['No_Helmet']['domains']['valid']['recall']-.02
    return (guard,nh['floor'],nh['worst_recall'] if nh['floor'] else nh['worst_f2'],h['floor'],h['worst_f2'],nh['mean_recall'],-c['imgsz'])

def ap(weight,split,size):
    dest=OUT/'ap'/split;dest.mkdir(parents=True,exist_ok=True)
    for batch in (4,1):
        model=None;v=None;bad=False
        try:
            model=YOLO(str(weight));v=model.val(data=str(OLD/(split+'.yaml')),imgsz=size,batch=batch,workers=2,device=0,half=True,plots=True,project=str(dest),name='metrics',exist_ok=True,conf=.001,iou=.7,max_det=300,verbose=False)
            b=v.box;out=dict(precision=float(b.mp),recall=float(b.mr),mAP50=float(b.map50),mAP50_95=float(b.map),per_class={})
            for i,c in enumerate(b.ap_class_index):
                p,r,a50,a=b.class_result(i);out['per_class'][NAMES[int(c)]]=dict(precision=float(p),recall=float(r),AP50=float(a50),AP50_95=float(a))
            out['speed_ms']={k:float(x) for k,x in v.speed.items()};del b
        except torch.cuda.OutOfMemoryError:bad=True
        finally:del model,v;clear()
        if not bad:return out
    raise RuntimeError('AP OOM at batch 1')

def operational(records,thresholds,split):
    totals=[sum(v[0][c] for v in records.values()) for c in range(2)];matches=[m for v in records.values() for m in v[1]]
    errors=[]
    for n,(g,m) in records.items():
        row=oldeval.counts_at(m,g,thresholds)[1]
        if row['fp'] or row['fn']:errors.append(dict(image=n,tp=row['tp'],fp=row['fp'],fn=row['fn']))
    oldeval.write_csv(OUT/f'errors_{split}.csv',sorted(errors,key=lambda x:(-x['fn'],-x['fp'],x['image'])))
    return oldeval.counts_at(matches,totals,thresholds)

def make_report():
    tmp=OUT/'RESULTS_FINAL.tmp.zip'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob('*'):
            if not p.is_file() or p.suffix.lower() not in {'.json','.csv','.png','.jpg','.yaml','.log','.txt'} or p.stat().st_size>25*1024**2:continue
            z.write(p,str(p.relative_to(OUT)))
        for p in (Path(__file__),ROOT/'prepare_data.py',ROOT/'train_base.py',ROOT/'README.md',ROOT/'docs'/'DATA.md'):
            if p.exists():z.write(p,'source/'+p.name)
    tmp.replace(OUT/'RESULTS_FINAL.zip')

def main():
    OUT.mkdir(exist_ok=True);assert ultralytics.__version__=='8.3.161';assert torch.cuda.is_available()
    prop=torch.cuda.get_device_properties(0);assert prop.total_memory>=20*2**30
    global BASE_SHA
    BASE_SHA = sha(BASE)
    if BASE_SHA != REFERENCE_BASE_SHA:
        print('New initialization checkpoint: retraining is not expected to reproduce the archived weight bit-for-bit.', flush=True)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;torch.set_float32_matmul_precision('high')
    print('GPU:',prop.name,prop.total_memory/2**30,'GiB',flush=True)
    ready=prepare_data();best,last,size=train_model()
    specs=[('base_640',BASE,640),('base_800',BASE,800),('adapted_best_'+str(size),best,size),('adapted_best_960',best,960)]
    if sha(last)!=sha(best):specs.append(('adapted_last_'+str(size),last,size))
    seen=set();candidates=[];cached={}
    for name,w,sz in specs:
        k=(sha(w),sz)
        if k in seen:continue
        seen.add(k);print('Validation candidate',name,flush=True)
        records={s:scan(w,s,sz,ready) for s in SPLITS};grids={s:grid_for(records[s]) for s in SPLITS};cached[name]=records
        c=dict(name=name,weight=str(w),weight_sha256=k[0],imgsz=sz,selection={n:choose(grids,i) for i,n in enumerate(NAMES)})
        if name=='base_640':c['original_thresholds']={s:oldeval.counts_at([m for x in records[s].values() for m in x[1]],[sum(x[0][i] for x in records[s].values()) for i in range(2)],[.125,.4]) for s in SPLITS}
        candidates.append(c);dump(OUT/'candidates.json',candidates)
    ref=candidates[0];selected=max(candidates,key=lambda c:rank(c,ref));thresholds=[selected['selection'][n]['threshold'] for n in NAMES]
    selected_config=dict(name=selected['name'],weight_sha256=selected['weight_sha256'],imgsz=selected['imgsz'],thresholds=dict(zip(NAMES,thresholds)),precision_floor_met={n:selected['selection'][n]['floor'] for n in NAMES},matching_iou=.5,predict_nms_iou=.7,max_det=300,source='HHW and warehouse validation only',selection_rule='HHW no-helmet recall drop at most 2 percentage points vs recalibrated baseline; then prioritize both-domain NH precision floor 90%, worst-domain recall or F2 fallback; helmet secondary')
    # Freeze before historical test evaluation. Re-running with same checkpoints must make same selection.
    lock=OUT/'thresholds.json'
    if lock.exists():assert load(lock)==selected_config,'Selection differs on rerun; preserve existing results and investigate nondeterminism.'
    else:dump(lock,selected_config)
    shutil.copy2(selected['weight'],OUT/'selected_helmet.pt');assert sha(OUT/'selected_helmet.pt')==selected['weight_sha256']
    print('Frozen selection:',selected_config,flush=True)
    results={}
    for s in SPLITS:
        results[s]=dict(images=len(ready['files'][s]),operating_points=operational(cached[selected['name']][s],thresholds,s),ap=ap(OUT/'selected_helmet.pt',s,selected['imgsz']))
    del cached;clear()
    if os.environ.get('PETRO_HISTORICAL_TEST','1')=='1':
        for s in ('test','warehouse_test'):
            print('Historical regression (not blind):',s,flush=True);verify_split(OLD,s,ready['files'][s]);records=scan(OUT/'selected_helmet.pt',s,selected['imgsz'],ready)
            results[s]=dict(images=len(records),operating_points=operational(records,thresholds,s),ap=ap(OUT/'selected_helmet.pt',s,selected['imgsz']))
    dump(OUT/'summary.json',dict(selected=selected_config,results=results,notes=['Test sets previously reported; not fresh blind tests. Selection does not use test metrics.','Warehouse training/validation/test originate from one fixed-camera video. Adaptation is not independent site generalization.','A fresh labeled oil-and-gas site/camera test is required.','Precision floor not guaranteed; fallback explicitly flagged.','Unknown/occluded heads require human review; absence of detection is not compliance.']))
    make_report();print(json.dumps(load(OUT/'summary.json'),indent=2),flush=True)

if __name__=='__main__':main()
