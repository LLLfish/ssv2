import sys, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.saysee.constants import DATASETS
import torch, glob
from PIL import Image
from g14.pe_g14 import spec
try:
    spec._import_pe()
    from core.vision_encoder import pe as pe_mod
    from g14.pe_g14.imaging import image_to_center_crop, encode_single
    t0 = time.time()
    with torch.device('meta'):
        enc = pe_mod.VisionTransformer.from_config(spec.MODEL_NAME, pretrained=False)
    print('meta ok', flush=True)
    state = torch.load(spec.weights_path(), map_location='cpu', weights_only=True, mmap=True)
    visual = {k[7:]: v for k, v in state.items() if k.startswith('visual.')}
    enc.load_state_dict(visual, strict=True, assign=True)
    del state, visual
    print('assign ok', round(time.time()-t0,1), flush=True)
    meta_buffers = [(n, b.device) for n, b in enc.named_buffers() if b.device.type == 'meta']
    print('meta buffers', len(meta_buffers), meta_buffers[:5], flush=True)
    enc = enc.to(device='cuda', dtype=torch.bfloat16)
    enc.eval()
    print('cuda ok', round(time.time()-t0,1), 'alloc_gb', round(torch.cuda.memory_allocated()/1e9,2), flush=True)
    path = glob.glob(str(DATASETS["synthbuster"] / "real_RAISE_1k/**/*.jpg"), recursive=True)[0]
    ten = image_to_center_crop(Image.open(path)).unsqueeze(0)
    feat = encode_single(enc, ten, device='cuda')
    print('feature', tuple(feat.shape), 'norm', round(float(feat.norm()),4), flush=True)
    print('gpu_peak_gb', round(torch.cuda.max_memory_allocated()/1e9,2), flush=True)
except Exception:
    traceback.print_exc(); sys.exit(2)
