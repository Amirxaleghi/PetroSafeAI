"""Download handled in shell; validate source and create new YOLO dataset without altering it."""
import collections, hashlib, json, math, os, re, shutil, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'; DATA=ROOT/'dataset'; RAW=ROOT/'downloads'/'raw'; ARCH=ROOT/'downloads'/'helmet_dataset_v1.zip'
EXPECTED={'train':(5486,19259,4916,570),'valid':(1566,5496,1413,153),'test':(778,2766,706,72)}
HHW='helmet_dataset_chinese'; WARE='helmet_dataset_industrial'
PARTS=('train','valid','test','warehouse_valid','warehouse_test')

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8'); tmp.replace(p)
def extract(z,d):
    d.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(z) as f:
        if sum(i.file_size for i in f.infolist())>12*1024**3: raise ValueError('ZIP exceeds 12 GiB expanded limit')
        for i in f.infolist():
            p=(d/i.filename).resolve()
            if not p.is_relative_to(d.resolve()) or (i.external_attr>>16)&0o170000==0o120000: raise ValueError('Unsafe ZIP entry')
        f.extractall(d)
def source_files(raw):
    found={}
    for p in raw.rglob('_annotations.coco.json'):
        x=json.loads(p.read_text(encoding='utf-8-sig'))
        m=re.search(r'\bsplit=(train|valid|test)\b',x['info']['description'])
        if not m: continue
        split=m.group(1)
        if split in found: raise ValueError('Multiple annotation files for '+split)
        found[split]=(p,x)
    return found

def convert(im,anns):
    W,H=int(im['width']),int(im['height'])
    if W<=0 or H<=0: raise ValueError('invalid image dimensions')
    lines=[]; counts=[0,0]; boxes=set()
    for a in anns:
        x,y,w,h=map(float,a['bbox']); c=int(a['category_id'])
        if c not in (0,1) or a.get('iscrowd',0) or not all(map(math.isfinite,(x,y,w,h))) or w<=0 or h<=0: raise ValueError('invalid bbox/class')
        # Tolerate only tiny numerical rounding, reject materially out-of-frame boxes.
        if min(x,y)<-0.05 or x+w>W+0.05 or y+h>H+0.05: raise ValueError('bbox outside image')
        x1,y1=max(0,x),max(0,y); x2,y2=min(W,x+w),min(H,y+h)
        k=1-c; bw,bh=x2-x1,y2-y1
        if min(bw,bh)<=0: raise ValueError('empty clipped bbox')
        b=(k,*(round(v,9) for v in ((x1+x2)/(2*W),(y1+y2)/(2*H),bw/W,bh/H)))
        if b in boxes: raise ValueError('duplicate annotation')
        boxes.add(b);counts[k]+=1;lines.append(str(k)+' '+' '.join(f'{v:.9f}' for v in b[1:]))
    return '\n'.join(lines)+'\n' if lines else '',counts

def dhash(im):
    im=ImageOps.grayscale(im).resize((9,8),Image.Resampling.LANCZOS); p=list(im.getdata()); v=0
    for y in range(8):
        for x in range(8): v=(v<<1)|int(p[y*9+x]>p[y*9+x+1])
    return v

def inspect(rec):
    split,p,im,anns=rec
    try:
        name=im['file_name']; path=(p.parent/name).resolve()
        if Path(name).name!=name or not path.is_relative_to(p.parent.resolve()): raise ValueError('invalid image path')
        with Image.open(path) as image:
            if image.size!=(im['width'],im['height']): raise ValueError('image size mismatch')
            image.load(); h=dhash(image)
        label,counts=convert(im,anns)
        return dict(split=split,path=path,name=name,source=im['source_dataset'],sha=sha(path),dhash=h,label=label,counts=counts),None
    except (OSError,ValueError,KeyError,TypeError) as e: return None,dict(split=split,name=im.get('file_name'),reason=str(e))

class NearIndex:
    def __init__(self): self.buckets=collections.defaultdict(list)
    def add(self,h,name):
        for i in range(4): self.buckets[(i,(h>>(16*i))&65535)].append((h,name))
    def find(self,h):
        for i in range(4):
            for other,name in self.buckets[(i,(h>>(16*i))&65535)]:
                if (h^other).bit_count()<=3: return name
        return None

def dedup(rows):
    # Reserve test first; then validation; then training. Only compare dHash across HHW splits.
    # Warehouse is a video, so perceptual dedup across its temporal blocks would change its test domain.
    hashes={}; near=NearIndex(); keep=[]; excluded=[]
    for split in ('warehouse_test','test','warehouse_valid','valid','train'):
        accepted=[]
        for r in sorted((r for r in rows if r['split']==split),key=lambda r:r['name']):
            reason=None; match=hashes.get(r['sha'])
            if match: reason='exact_duplicate'
            elif r['source']==HHW and split in ('train','valid'):
                match=near.find(r['dhash'])
                if match: reason='possible_near_duplicate_cross_split'
            if reason:
                excluded.append(dict(split=split,name=r['name'],reason=reason,match=match));continue
            hashes[r['sha']]=split+'/'+r['name']; accepted.append(r)
        for r in accepted:
            if r['source']==HHW: near.add(r['dhash'],split+'/'+r['name'])
        keep.extend(accepted)
    return keep,excluded

def main():
    OUT.mkdir(exist_ok=True)
    if not ARCH.is_file():
        raise FileNotFoundError(f"Download the original dataset ZIP to {ARCH}")
    digest=sha(ARCH); marker=DATA/'ready.json'
    if marker.exists():
        ready=json.loads(marker.read_text()); assert ready['archive_sha256']==digest,'Archive changed: use fresh project directory.'
        for split,files in ready['files'].items():
            for name,checks in files.items():
                im=DATA/'images'/split/name; lab=DATA/'labels'/split/(Path(name).stem+'.txt')
                if not im.is_file() or not lab.is_file() or [sha(im),sha(lab)]!=checks: raise ValueError('Prepared file changed: '+str(im))
        print('Prepared dataset hashes verified.');return
    if RAW.exists(): shutil.rmtree(RAW)
    extract(ARCH,RAW); files=source_files(RAW)
    if not files:
        inner=list(RAW.rglob('helmet_dataset_v1.zip'))
        if len(inner)!=1: raise ValueError('Expected three COCO splits or one nested helmet_dataset_v1.zip')
        extract(inner[0],RAW/'inner'); files=source_files(RAW/'inner')
    assert set(files)==set(EXPECTED),f'Missing splits: {set(EXPECTED)-set(files)}'
    queue=[]; source_hashes={}; source_counts={}
    for split,(p,d) in files.items():
        categories={c['id']:c['name'] for c in d['categories']}; assert categories=={0:'head',1:'helmet'},categories
        src=collections.Counter(i['source_dataset'] for i in d['images']); actual=(len(d['images']),len(d['annotations']),src[HHW],src[WARE]); assert actual==EXPECTED[split],(split,actual)
        source_hashes[split]=sha(p);source_counts[split]=actual
        images={i['id']:i for i in d['images']}; assert len(images)==len(d['images']); assert len({i['file_name'] for i in images.values()})==len(images)
        groups=collections.defaultdict(list);ids=set()
        for a in d['annotations']:
            assert a['id'] not in ids and a['image_id'] in images;ids.add(a['id']);groups[a['image_id']].append(a)
        for im in images.values():
            source=im['source_dataset'];assert source in (HHW,WARE)
            if source==WARE and split=='train': continue
            target=('warehouse_'+split if source==WARE else split)
            queue.append((target,p,im,groups[im['id']]))
    print('Inspecting',len(queue),'images with CPU threads')
    with ThreadPoolExecutor(max_workers=min(8,os.cpu_count() or 1)) as ex: results=list(ex.map(inspect,queue))
    rows=[r for r,e in results if r];bad=[e for r,e in results if e]
    if len(bad)>0.02*len(queue): raise ValueError(f'Too many invalid records: {len(bad)}; inspect source')
    rows,excluded=dedup(rows)
    if DATA.exists(): shutil.rmtree(DATA)
    counts={s:dict(images=0,Helmet=0,No_Helmet=0) for s in PARTS}; manifest={s:{} for s in PARTS}
    for split in PARTS:
        (DATA/'images'/split).mkdir(parents=True);(DATA/'labels'/split).mkdir(parents=True)
    for r in rows:
        split=r['split']; name=r['name']; im=DATA/'images'/split/name; lab=DATA/'labels'/split/(Path(name).stem+'.txt')
        if im.exists() or lab.exists(): raise ValueError('output filename conflict')
        shutil.copy2(r['path'],im);lab.write_text(r['label'],encoding='ascii')
        manifest[split][name]=[r['sha'],sha(lab)]; c=counts[split];c['images']+=1;c['Helmet']+=r['counts'][0];c['No_Helmet']+=r['counts'][1]
    for split,c in counts.items(): assert c['images'] and c['Helmet'] and c['No_Helmet'],(split,c)
    # Explicit data yamls; training never uses warehouse or test paths.
    for split in PARTS[1:]:
        (DATA/(split+'.yaml')).write_text(f'path: {json.dumps(str(DATA))}\ntrain: images/train\nval: images/{split}\nnames: [Helmet, No_Helmet]\n',encoding='utf-8')
    audit=dict(archive_sha256=digest,source_json_sha256=source_hashes,source_counts=source_counts,counts=counts,invalid=bad,excluded=excluded,warehouse_train_not_used=570,notes=['dHash <=3 is heuristic, not proof of independence','No visual audit of every annotation','Warehouse frames from one video; prior project has used portions of these source tests'])
    dump(OUT/'data_audit.json',audit);dump(marker,dict(archive_sha256=digest,files=manifest,counts=counts))
    print(json.dumps(counts,indent=2)); print('Invalid',len(bad),'duplicate/near duplicate exclusions',len(excluded))

if __name__=='__main__': main()
