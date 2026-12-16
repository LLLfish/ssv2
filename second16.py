from prep16 import *
import csv,os
from saysee.conditions import CONTENT_SYMBOLS
def prepare():
 src=d/'audit16/verified.jsonl'
 while not src.exists():time.sleep(60)
 rows=read(src);rng=random.Random(20261216)
 rng.shuffle(rows)
 for name,groups in [('topics',('fit','val')),('types',('types',))]:
  selected=[r for r in rows if r['bucket'] in groups]
  if name=='topics':
   by=collections.defaultdict(list)
   for r in selected:by[r['bucket'],r['origin']].append(r)
   selected=[v[i] for i in range(220) for v in by.values() if len(v)>i][:220]
  with (out/(name+'-review.csv')).open('w',encoding='utf-8-sig') as f:
   w=csv.writer(f);w.writerow(['ref_id','source','split','path','scene_id','primary','secondary','ambiguous','accepted','reviewer'])
   for r in selected:w.writerow([r['ref_id'],r['origin'],r['bucket'],r['path'],'','','','','',''])
 (out/'topic-vocabulary.json').write_text(json.dumps(CONTENT_SYMBOLS))
 images=[dict(path=r['path'],ref_id=r['ref_id'],sha256=r['sha256'],source=r['origin'],pool=r['bucket']) for r in rows if r['bucket'] in ['fit','val','types']]
 save('precache16',images)
 old=read('work/manifests/ref_type.jsonl')
 cross=[]
 for label,cond in [('COCO','photograph'),('PolyHaven','3d_render')]:
  a=[r for r in old if r['condition']==cond and r['split']=='fit' and P(r['path']).is_file()]
  if label=='PolyHaven':a=[r for r in a if 'polyhaven.com' in r.get('source_url','')]
  for r in rng.sample(a,80):cross.append(dict(r,source=label,sha256=sha(r['path'])))
 for label,n in [('Wikimedia',43),('HDR+',30),('FODB',7),('Hypersim',80)]:
  a=[r for r in rows if r['origin']==label and (label=='Hypersim' or (r['bucket']=='fit' and P(r['path']).suffix.lower() in ['.jpg','.jpeg']))]
  if label=='Hypersim':a=list({r['member'].split('/')[0]:r for r in a}.values())
  print(label,len(a),flush=True)
  for r in rng.sample(a,n):cross.append(dict(r,source=label))
 assert len(set(r['sha256'] for r in cross))==320
 save('cross16',cross)
def gpu():
 while not (d/'logs/gpu16.status').exists():time.sleep(60)
 from gpu16 import extract,torch,np
 for n in ['precache16','cross16']:
  if not (out/(n+'.jsonl')).exists():continue
  for m in ('pe','moe'):
   r,z,_=extract(m,n)
   if n=='cross16':
    w=np.asarray(torch.load(P('results')/m/'format4_refs_bicubic.pt',map_location='cpu',weights_only=False)['w'])
    avg={k:float(np.mean(z[ix]@w)) for k,ix in [('COCO',slice(0,80)),('PolyHaven',slice(80,160)),('mixed',slice(160,240)),('Hypersim',slice(240,320))]}
    diffs={a+'-'+b:avg[a]-avg[b] for a in ['PolyHaven','Hypersim'] for b in ['COCO','mixed']}
    (out/(m+'-type-pilot.json')).write_text(json.dumps(dict(mean=avg,unclipped=diffs),indent=2))
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 else:
  while not (d/'logs/review16.status').exists():time.sleep(60)
  gpu()
