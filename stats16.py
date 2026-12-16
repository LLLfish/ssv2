from prep16 import *
import torch,numpy as np,csv
from run_format4 import family_fit,correction,build_family
def loadz(m,name,manifest):
 b=P('results')/m/name
 st=json.loads((b/(name+'.state.json')).read_text())
 assert st['manifest_sha256']==sha(manifest) and not st['failures']
 rows=read(manifest);z=np.load(b/(name+'.z.npy'))
 assert st['completed']==len(rows)==len(z) and np.isfinite(z).all() and np.all(np.linalg.norm(z,axis=1)>0)
 return rows,z,st
def report(r,x,w,label,fam=None):
 if fam is None:fam=family_fit(r,x,w,'format','1024_png')
 idx=np.array(fam['holdout_indices'])
 z=x[idx]; held=[r[i] for i in idx];raw=z@w;_,ded=correction(fam,z)
 ids={a['ref_id']:i for i,a in enumerate(held) if a['condition']=='1024_png'}
 base=np.array([ids[a['ref_id']] for a in held])
 before=raw-raw[base];after=before-(ded-ded[base])
 src=np.array([a['source'] for a in held]);cond=np.array([a['condition'] for a in held])
 with (out/(label+'.csv')).open('w') as f:
  wr=csv.writer(f);wr.writerow(['source','condition','n','before','after','abs_worse','sign_flip'])
  for s in ['all']+sorted(set(src)):
   for c in sorted(set(cond)):
    mask=(cond==c)&((src==s)|(s=='all'));a=before[mask];b=after[mask]
    wr.writerow([s,c,len(a),a.mean(),b.mean(),np.mean(abs(b)>abs(a)),np.mean(a*b<0)])
 rms=[float(np.mean([v[cond==c].mean()**2 for c in set(cond)])**.5) for v in (before,after)]
 print(label,len(ids),rms,flush=True)
 (out/(label+'.json')).write_text(json.dumps(dict(n=len(ids),raw_rms=rms,temperature=float(fam['lambda']))))
 return fam
def historical(m):
 r,x,_=loadz(m,'format4','work/multisource/format4.jsonl')
 obj=torch.load(P('results')/m/'format4_refs_bicubic.pt',map_location='cpu',weights_only=False)
 w=np.asarray(obj['w']);x=x.astype(float)
 report(r,x,w,m+'-original',obj['families']['format'])
 keep=[i for i,a in enumerate(r) if 'synthetic_' not in a['ref_id']]
 report([r[i] for i in keep],x[keep],w,m+'-exclude')
if __name__=='__main__':
 for m in ['pe','moe']:historical(m)
