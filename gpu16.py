from stats16 import *
import subprocess,os,fcntl
log=d/'logs'
lock=open(log/'gpu16.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def extract(m,n):
 p=out/(n+'.jsonl');dst=P('results')/m/n
 module='g14.pe_g14.saysee_g14' if m=='pe' else 'g14.moevie.saysee_moevie'
 mem=13500 if m=='pe' else 21600
 print(time.ctime(),'WAIT',m,n,mem,flush=True)
 count=0
 while count<3:
  free,util=map(int,subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).split(','))
  count=count+1 if free>=mem and util<15 else 0
  if count<3:time.sleep(30)
 print(time.ctime(),'START',m,n,flush=True)
 subprocess.run([sys.executable,'-u','-m',module,'extract','--dtype','bf16','--batch-size','2','--workers','2','--name',n,'--manifest',str(p),'--out-dir',str(dst)],check=True)
 return loadz(m,n,p)
def history(m,w):
 rows,z,_=extract(m,'history')
 hist={}
 for h in ['clean','jpeg95']:
  ix=[i for i,r in enumerate(rows) if r['history']==h]
  r=[rows[i] for i in ix];x=z[ix].astype(float)
  fam=build_family(r,x,w,family='format',reference='1024_png',clip_offsets=False)
  fam['holdout_indices']=[i for i,a in enumerate(r) if a['split']=='hold']
  hist[h]=(r,x,fam)
 for h,(r,x,_) in hist.items():
  for key,(_,_,fam) in hist.items():report(r,x,w,m+'-hist-'+h+'-using-'+key,fam)
 with (out/(m+'-history-paired.csv')).open('w') as f:
  wr=csv.writer(f);wr.writerow(['ref_id','condition','lossless','jpeg95','difference'])
  shifts=[]
  for r,x,_ in hist.values():
   a=x@w;ref={q['ref_id']:v for q,v in zip(r,a) if q['condition']=='1024_png'}
   shifts.append({(q['ref_id'],q['condition']):v-ref[q['ref_id']] for q,v in zip(r,a) if q['split']=='hold'})
  for k,a in shifts[0].items():
   b=shifts[1][k];wr.writerow([*k,a,b,b-a])
def eightgpu(m,w):
 rows=read(out/'eight.jsonl')
 dr,dz,ds=extract(m,'delta8')
 old,x,st=loadz(m,'format4','work/multisource/format4.jsonl')
 ok=all(ds[k]==st[k] for k in ['pixel_protocol','encoder_dtype']) and all(ds['format_identity'][k]==st['format_identity'][k] for k in ['backbone','preprocess','pillow','codecs'])
 ix=[i for i,r in enumerate(dr) if r['old_index'] is not None]
 if ix:
  a=x[[dr[i]['old_index'] for i in ix]].astype(float);b=dz[ix].astype(float)
  sim=(a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1)
  ok=ok and sim.min()>=.99999 and np.max(abs(a-b))<.001
  print(m,'cache probe',len(ix),sim.min(),np.max(abs(a-b)),ok,flush=True)
 else:ok=False
 if ok:
  z=np.zeros((len(rows),x.shape[1]),dtype=x.dtype)
  for i,r in enumerate(rows):
   j=r['old_index']
   if j is not None:
    assert all(old[j][k]==r[k] for k in ['condition','path','sha256','ref_id'])
    z[i]=x[j]
  for r,v in zip(dr,dz):
   if r['old_index'] is None:z[r['full_index']]=v
 else:rows,z,_=extract(m,'eight')
 assert len(z)==38703 and np.isfinite(z).all() and (np.linalg.norm(z,axis=1)>0).all()
 np.save(out/(m+'-eight.npy'),z)
 fam=report(rows,z.astype(float),w,m+'-eight')
 assert fam['diagnostics']['tune_originals']==71 and len(fam['holdout_indices'])==80*133
 torch.save(dict(w=w,format=fam,manifest=sha(out/'eight.jsonl'),incremental=bool(ok)),out/(m+'-eight.pt'))
def waitfor(n):
 p=log/(n+'.status')
 while not p.exists():time.sleep(45)
 assert p.read_text().strip()=='0',n
if __name__=='__main__':
 import traceback
 failures=[]
 for tag,task in [('five16',history),('eight16',eightgpu)]:
  for m in ['pe','moe']:
   try:
    waitfor(tag)
    w=np.asarray(torch.load(P('results')/m/'format4_refs_bicubic.pt',map_location='cpu',weights_only=False)['w'])
    task(m,w)
    print('DONE',tag,m,flush=True)
   except Exception:
    traceback.print_exc();failures.append((tag,m))
 assert not failures,failures
