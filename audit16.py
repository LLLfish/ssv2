from pathlib import Path
import hashlib,os,time,json,collections,datetime,sys
from PIL import Image
os.chdir('work/complete')
out=Path('audit16');out.mkdir(exist_ok=True)
src=Path('inventory.py').read_text().split("Path('inventory.tmp')")[0]
src=src.replace('counts[codec]+=1','counts[codec]+=1;allrows.append(dict(r,bucket=pool,origin=src))')
def run():
 allrows=[]
 ctx=dict(allrows=allrows)
 exec(src,ctx)
 errors=ctx['errors']
 good=[];bad=[];scenes={};near=[]
 cache=out/'verified.jsonl'
 known={r['path']:r for r in map(json.loads,cache.read_text().splitlines())} if cache.exists() else {}
 for i,r in enumerate(allrows):
  p=Path(r['path'])
  try:
   key=[p.stat().st_mtime_ns,p.stat().st_size,r['sha256']]
   if known.get(str(p),{}).get('verified')!=key:
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==r['sha256'],'hash'
    with Image.open(p) as im:
     im.load()
     assert im.size==(r['width'],r['height'])
     if r.get('codec') in ('JPEG','PNG'):assert im.format==r['codec'],'codec'
     assert 'synthetic_' not in r['ref_id']
   scene=(r['origin'],r.get('member') or r.get('title') or r.get('source_sha256') or r['ref_id'])
   if scene in scenes:near.append([scene,scenes[scene],str(p)])
   scenes[scene]=str(p)
   good.append(dict(r,verified=key))
  except Exception as e:bad.append([str(p),repr(e)])
  if i%250==0:print(time.ctime(),i,len(bad),flush=True)
 for name,data in [('verified.jsonl',''.join(json.dumps(r)+'\n' for r in good)),('report.json',json.dumps(dict(count=len(good),failed=bad,issues=errors,scene_candidates=near,by_pool=collections.Counter(r['bucket'] for r in good),time=time.ctime()),indent=2)),('wiki.json',json.dumps({k:{x:v for x,v in ctx['report'][k].items() if x.startswith('Wiki')} for k in ctx['quota']},indent=2))]:
  tmp=out/(name+'.tmp');tmp.write_text(data);tmp.replace(out/name)
 print('audit',len(good),len(bad),len(errors),len(near),flush=True)
for _ in range(72):
 run()
 time.sleep(1800)
