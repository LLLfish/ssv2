import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch, glob, json
from PIL import Image
from g14.pe_g14 import spec
from g14.pe_g14.imaging import image_to_center_crop, image_to_crops, encode_single, encode_crops

paths = [r['path'] for r in (json.loads(l) for l in open(ROOT / "work/manifests/synthbuster.jsonl", encoding='utf-8'))][:32]

def cuda_state():
    return {'alloc_gb': round(torch.cuda.memory_allocated()/1e9,2),
            'reserved_gb': round(torch.cuda.memory_reserved()/1e9,2),
            'free_gb': round(torch.cuda.mem_get_info()[0]/1e9,2)}

report = {'protocol':'g14-fp32-448','device':torch.cuda.get_device_name(0)}
t0=time.time()
enc = spec.load_visual(device='cuda', verify_hash=False, dtype='fp32')
report['after_load'] = cuda_state(); report['load_seconds']=round(time.time()-t0,1)
torch.cuda.reset_peak_memory_stats()
report['after_load_peak'] = {'peak_gb': round(torch.cuda.max_memory_allocated()/1e9,2)}

center = [image_to_center_crop(Image.open(p)) for p in paths]
five = [image_to_crops(Image.open(p)) for p in paths]

def bench(kind, sizes):
    out = []
    for bs in sizes:
        tensors = center if kind=='center' else five
        stack = torch.stack(tensors[:bs]) if kind=='center' else torch.stack(tensors[:bs])
        torch.cuda.reset_peak_memory_stats()
        t=time.time()
        with torch.no_grad():
            if kind=='center':
                encode_single(enc, stack, device='cuda')
            else:
                encode_crops(enc, stack, device='cuda')
        torch.cuda.synchronize()
        dt=time.time()-t
        out.append({'batch':bs,'peak_alloc_gb':round(torch.cuda.max_memory_allocated()/1e9,2),
                    'reserved_gb':round(torch.cuda.memory_reserved()/1e9,2),
                    'seconds':round(dt,2),'img_per_s':round(bs/dt,2)})
        del stack
        torch.cuda.empty_cache()
    return out

report['center_crop'] = bench('center',[1,4,8,16])
report['five_crop'] = bench('five',[2,4,8])
print(json.dumps(report, indent=2))
open(ROOT / "g14/logs/vram_fp32.json",'w',encoding='utf-8').write(json.dumps(report, indent=2))
