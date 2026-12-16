"""R0/R1: historical feature replay and bicubic input repair. Legacy reference sources."""
from pathlib import Path
import json, hashlib, sys
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from saysee.see import build_family, correction
from saysee.prompts import build_spec
from g14.pe_g14.imaging import image_to_crops
from g14.pe_g14.saysee_g14 import _compute_directions

root = Path("results")
man = Path("work/manifests")
legacy = Path("../saysee-reproduction/g14")
names = ["ref_type","ref_content","bfree","wildrf","synthbuster"]
def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]

def prepare():
    patch = root/"inputs"
    patch.mkdir(exist_ok=True)
    counts = {}
    for name in names:
        rows = read(man/f"{name}.jsonl")
        selected, bad = [], []
        for i, row in enumerate(rows):
            try:
                with Image.open(row["path"]) as im:
                    if min(im.size)<448:
                        selected.append(dict(row,original_index=i))
            except (OSError,ValueError):
                bad.append(i)
        counts[name] = dict(n=len(rows),small=len(selected),bad=bad)
        (patch/f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in selected))
    for r in read(man/"ref_format_fig3.jsonl"):
        assert min(r["width"],r["height"])>=448
    for side in (224,256,384,447,448,449,512,1024):
        for w,h in [(side,side),(side,2*side),(2*side,side)]:
            im=Image.new("RGB",(w,h),"white")
            a=image_to_crops(im)
            assert a.shape==(5,3,448,448) and (a==1).all()
    print(counts)
    (root/"input_audit.json").write_text(json.dumps(counts,indent=2))

def family_fit(rows,z,w,f,ref):
    # On the old pool keep 80 format originals entirely out of tuning.
    rng=np.random.default_rng(20261215)
    ids=sorted({r["ref_id"] for r in rows if r["split"]=="fit"})
    if f=="format":
        tune=set(rng.permutation(ids)[:round(len(ids)*71/211)])
        part=[dict(r,split="val" if r["ref_id"] in tune else "fit") for r in rows]
        active=np.array([r["split"]=="fit" for r in rows])
        fit=build_family([r for i,r in enumerate(part) if active[i]],z[active],w,
                         family=f,reference=ref,clip_offsets=False)
        all_rows=[dict(r,split="fit" if r["split"]=="fit" else "hold") for r in rows]
        # Refit with fixed temperature, omitting final holdout from estimation and tuning.
        fam=build_family(all_rows,z,w,family=f,reference=ref,clip_offsets=False,fixed_lambda=fit["lambda"])
        fam["diagnostics"]["tune_originals"]=len(tune)
        fam["diagnostics"]["tune_nll"]=fit["diagnostics"]["val_nll"]
        test=~active
    else:
        held=np.array([i for i,r in enumerate(rows) if r["split"]=="val"])
        test=np.zeros(len(rows),bool)
        test[rng.permutation(held)[:len(held)//2]]=True
        part=[dict(r,split="hold" if test[i] else r["split"]) for i,r in enumerate(rows)]
        fam=build_family(part,z,w,family=f,reference=ref,clip_offsets=True)
    fam["tuning_indices"] = [i for i,r in enumerate(part) if r["split"]=="val" and not test[i]]
    assert not set(fam["tuning_indices"]).intersection(np.flatnonzero(test))
    fam["holdout_indices"]=np.flatnonzero(test).tolist()
    return fam

def run(model,mode):
    out=root/model
    base=legacy/("artifacts" if model=="pe" else "artifacts_moevie_rgb_v2")
    direction=torch.load(out/"say.pt",map_location="cpu",weights_only=True)
    old=torch.load(next(base.glob("say_direction_*.pt")),map_location="cpu",weights_only=False)
    spec=build_spec()
    assert direction["texts"]==spec["texts"]
    emb=direction["text_embeddings"].float()
    assert torch.isfinite(emb).all()
    from torch.nn.functional import normalize,cosine_similarity
    w=_compute_directions(normalize(emb,dim=-1),spec)["w"].double().numpy()
    result=dict(model=model,inputs=mode,references="format4 + legacy type/content",cosine=float(cosine_similarity(old["w"],torch.tensor(w),dim=0)),datasets={},families={})
    def features(name):
        file=man/f"{name}.jsonl"
        if name=="ref_format_fig3":
            file=Path("work/multisource/format4.jsonl")
            rows=read(file)
            cache=out/"format4"
            x=np.load(cache/"format4.z.npy",mmap_mode="r")
            state=json.loads((cache/"format4.state.json").read_text())
            assert len(rows)==state["completed"]==len(x)==26999 and not state["failures"]
            assert state["manifest_sha256"]==hashlib.sha256(file.read_bytes()).hexdigest()
            assert np.isfinite(x).all() and (np.linalg.norm(x,axis=1)>0).all()
            return rows,x.astype(float)
        rows=read(file)
        state=json.loads((base/f"features/{name}.state.json").read_text())
        if "manifest_sha256" in state:
            assert hashlib.sha256(file.read_bytes()).hexdigest()==state["manifest_sha256"]
        x=np.load(base/f"features/{name}.z.npy").astype(float)
        assert state["completed"]==len(rows)==len(x)
        if mode=="bicubic" and name in names:
            replace=read(root/f"inputs/{name}.jsonl")
            delta=np.load(out/f"delta/{name}.z.npy")
            log=json.loads((out/f"delta/{name}.state.json").read_text())
            assert len(delta)==len(replace)==log["completed"] and not log["failures"]
            assert log["manifest_sha256"]==hashlib.sha256((root/f"inputs/{name}.jsonl").read_bytes()).hexdigest()
            x[[r["original_index"] for r in replace]]=delta
        ok=np.isfinite(x).all(1)&np.any(x!=0,axis=1)
        ok[state["failures"]]=False
        if name.startswith("ref_"): assert ok.all()
        return [r for i,r in enumerate(rows) if ok[i]],x[ok]
    families={}
    for f,ref in [("format","1024_png"),("type","photograph"),("content","__global__")]:
        rows,z=features("ref_format_fig3" if f=="format" else "ref_"+f)
        fam=family_fit(rows,z,w,f,ref)
        families[f]=fam
        held=np.array(fam["holdout_indices"])
        assert len(held)>0
        zh=z[held]
        _,ded=correction(fam,zh)
        cond=np.array([rows[i]["condition"] for i in held])
        before=zh@w
        reference=(before[cond==ref].mean() if ref!="__global__" else before.mean())
        after=before-ded
        adj_reference=(after[cond==ref].mean() if ref!="__global__" else after.mean())
        deltas={k:[float(before[cond==k].mean()-reference),float(after[cond==k].mean()-adj_reference)]
                for k in sorted(set(cond))}
        fam["diagnostics"]["holdout_rows"]=len(held)
        fam["diagnostics"]["held_rms"]=np.sqrt(np.mean(np.array(list(deltas.values()))**2,axis=0)).tolist()
        result["families"][f]=dict(fam["diagnostics"],held_delta=deltas)
        print(f,fam["diagnostics"],flush=True)
    torch.save(dict(w=w,families=families,protocol=mode),out/f"format4_refs_{mode}.pt")
    for name in names[2:]:
        rows,x=features(name)
        y=np.array([r["label"] for r in rows])
        raw=x@w
        offsets={f:correction(fam,x)[1] for f,fam in families.items()}
        scores=dict(old_say=x@old["w"].double().numpy(),say=raw,see=raw-sum(offsets.values()))
        scores.update({f:raw-v for f,v in offsets.items()})
        result["datasets"][name]=dict(n=len(y),**{k:float(roc_auc_score(y,v)) for k,v in scores.items()})
        np.savez_compressed(out/f"format4_{mode}_{name}.npz",paths=[r["path"] for r in rows],labels=y,**scores)
    print(result["datasets"])
    (out/f"format4_refs_{mode}.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    else:run(*sys.argv[1:])
