from pathlib import Path as P
from PIL import Image
import hashlib,random,json,sys,time,collections
from saysee.conditions import FIG3_FORMAT_CONDITIONS as grid
d=P('work/complete'); out=P('work/r16');out.mkdir(exist_ok=True)
def sha(p):
 with P(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return list(map(json.loads,P(p).read_text().splitlines()))
def save(name,rows):
 p=out/(name+'.jsonl');s=''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows)
 if p.exists():assert p.read_text()==s
 else:
  tmp=p.with_suffix('.tmp');tmp.write_text(s);tmp.replace(p)
 print(name,len(rows),sha(p),flush=True)
def five():
 files=random.Random(20261216).sample(sorted((d/'fit/FiveK').glob('*.json')),60)
 rows=[]
 for i,f in enumerate(files):
  r=json.loads(f.read_text());p=P(r['path']);assert sha(p)==r['sha256'] and sha(p.with_suffix('.dng'))==r['source_sha256']
  jpg=out/(p.stem+'.jpg')
  with Image.open(p) as im:
   assert im.format=='PNG'
   im.convert('RGB').save(jpg,quality=95,subsampling=2)
  with Image.open(jpg) as im:im.load()
  for history,q in [('clean',p),('jpeg95',jpg)]:
   h=sha(q)
   for size in ['448','1024','native']:
    for codec in ['png','jpeg95','jpeg70','webp80']:
     rows.append(dict(path=str(q.resolve()),ref_id=r['ref_id'],source='FiveK',family='format',format_grid='paper_fig3',history=history,split='fit' if i<30 else 'val' if i<40 else 'hold',condition=size+'_'+codec,sha256=h))
  if i%10==0:print(i,flush=True)
 assert len(rows)==1440 and len(set(r['sha256'] for r in rows))==120
 save('history',rows)
def eight(check=False):
 rows=read(d/'format4_originals.r4.jsonl')
 for src,n,m in [('LSDIR',11,4),('FODB',8,3),('Cube++',22,14),('PASCALRAW',18,8)]:
  a=[json.loads(p.read_text()) for p in sorted((d/'format'/src).glob('*.json'))]
  print(src,collections.Counter(r['split'] for r in a),flush=True)
  if check and src=='PASCALRAW':continue
  assert collections.Counter(r['split'] for r in a)==dict(fit=n,val=m)
  rows+=a
 for k in ['ref_id','sha256']:assert len({r[k] for r in rows})==len(rows),k
 for r in rows:
  assert sha(r['path'])==r['sha256']
  with Image.open(r['path']) as im:
   assert im.size==(r['width'],r['height'])
   im.load()
 if check:return
 assert len(rows)==291 and sum(r['split']=='fit' for r in rows)==211
 for pool in ['fit','val']:
  other={json.loads(p.read_text())['ref_id'] for p in (d/pool/'PASCALRAW').glob('*.json')}
  assert not other.intersection(r['ref_id'] for r in rows)
 old=read('work/multisource/format4.jsonl')
 ix={(r['ref_id'],r['sha256'],r['condition']):i for i,r in enumerate(old)}
 full=[];reuse=[];delta=[]
 for r in rows:
  for c in grid:
   j=ix.get((r['ref_id'],r['sha256'],c))
   z=dict(r,condition=c,format_grid='paper_fig3',family='format',old_index=j,full_index=len(full))
   full.append(z)
   (delta if j is None else reuse).append(z)
 assert len(full)==38703
 save('eight',full)
 save('delta8',delta+random.Random(16).sample(reuse,min(266,len(reuse))))
 print('reuse',len(reuse),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='five':five()
 elif sys.argv[1]=='check':eight(True)
 else:
  while not (d/'rawdet/format-val.jsonl').exists():time.sleep(60)
  eight()
