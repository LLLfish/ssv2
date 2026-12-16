import sys, json, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from g14.pe_g14.data import ManifestCropDataset
rows = [json.loads(l) for l in open(ROOT / "work/manifests/synthbuster.jsonl", encoding='utf-8')][:2]
print('rows', rows[0]['path'])
ds = ManifestCropDataset(rows, five=True)
idx, crops, ok = ds[0]
print('ok', ok, 'shape', tuple(crops.shape))
# direct call to see the exception
from g14.pe_g14.imaging import load_rgb, image_to_crops
try:
    arr = load_rgb(rows[0]['path']); print('decoded', arr.shape)
    c = image_to_crops(__import__('PIL.Image', fromlist=['Image']).fromarray(arr))
    print('crops', tuple(c.shape))
except Exception:
    traceback.print_exc()
