import sys, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.saysee.constants import DATASETS
import torch, glob
from PIL import Image
from g14.pe_g14 import spec
from g14.pe_g14.imaging import image_to_center_crop, encode_single
dtype = sys.argv[1] if len(sys.argv) > 1 else 'bf16'
try:
    t0 = time.time()
    enc = spec.load_visual(device='cuda', verify_hash=False, dtype=dtype)
    print('loaded', dtype, 'in', round(time.time()-t0,1), 's gpu_alloc_gb', round(torch.cuda.memory_allocated()/1e9,2), flush=True)
    path = glob.glob(str(DATASETS["synthbuster"] / "real_RAISE_1k/**/*.jpg"), recursive=True)[0]
    ten = image_to_center_crop(Image.open(path)).unsqueeze(0)
    feat = encode_single(enc, ten, device='cuda')
    print('feature', tuple(feat.shape), 'norm', round(float(feat.norm()),4), flush=True)
    print('gpu_peak_gb', round(torch.cuda.max_memory_allocated()/1e9,2), flush=True)
except Exception:
    traceback.print_exc(); sys.exit(2)
