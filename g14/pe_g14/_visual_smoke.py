import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.saysee.constants import DATASETS
import torch
from g14.pe_g14 import spec
from g14.pe_g14.imaging import image_to_center_crop, encode_single
from PIL import Image
t0 = time.time()
encoder = spec.load_visual(device='cuda', verify_hash=False)
print('visual loaded in', round(time.time()-t0,1), 's', encoder.pe_metadata, flush=True)
import glob
cands = glob.glob(str(DATASETS["synthbuster"] / "real_RAISE_1k/**/*.jpg"), recursive=True)
path = cands[0] if cands else None
print('image', path, flush=True)
img = Image.open(path)
ten = image_to_center_crop(img).unsqueeze(0)
with torch.no_grad():
    feat = encode_single(encoder, ten, device='cuda')
print('feature', tuple(feat.shape), feat.dtype, 'norm', round(float(feat.norm()),4), flush=True)
print('gpu_peak_gb', round(torch.cuda.max_memory_allocated()/1e9,2), flush=True)
