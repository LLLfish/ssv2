import sys, time, gc, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.saysee.constants import DATASETS
stage = int(sys.argv[1])
print('start stage', stage, flush=True)
try:
    from g14.pe_g14 import spec
    t0 = time.time()
    meta = spec.verify_weights(verify_hash=False)
    print('verified size/rev', meta['size'], meta['code_revision'], flush=True)
    spec._import_pe()
    import torch
    from core.vision_encoder import pe as pe_mod
    state = torch.load(meta['path'], map_location='cpu', weights_only=True, mmap=True)
    visual = {k[7:]: v for k, v in state.items() if k.startswith('visual.')}
    print('mmap loaded', len(visual), 'tensors', round(time.time()-t0,1), 's', flush=True)
    if stage < 2:
        sys.exit(0)
    encoder = pe_mod.VisionTransformer.from_config(spec.MODEL_NAME, pretrained=False)
    print('model constructed', round(time.time()-t0,1), 's', flush=True)
    if stage < 3:
        sys.exit(0)
    encoder.load_state_dict(visual, strict=True, assign=True)
    print('state loaded assign', round(time.time()-t0,1), 's', flush=True)
    del state
    gc.collect()
    if stage < 4:
        sys.exit(0)
    encoder = encoder.to('cuda')
    encoder.eval()
    print('moved to cuda', round(time.time()-t0,1), 's', flush=True)
    if stage < 5:
        sys.exit(0)
    from g14.pe_g14.imaging import image_to_center_crop, encode_single
    from PIL import Image
    import glob
    path = glob.glob(str(DATASETS["synthbuster"] / "real_RAISE_1k/**/*.jpg"), recursive=True)[0]
    ten = image_to_center_crop(Image.open(path)).unsqueeze(0)
    with torch.no_grad():
        feat = encode_single(encoder, ten, device='cuda')
    print('feature', tuple(feat.shape), float(feat.norm()), flush=True)
    print('gpu_peak', round(torch.cuda.max_memory_allocated()/1e9,2), flush=True)
except Exception:
    traceback.print_exc()
    sys.exit(2)
