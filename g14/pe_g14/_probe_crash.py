import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from g14.pe_g14.data import ManifestCropDataset
rows = [json.loads(l) for l in open(ROOT / "work/manifests/wildrf.jsonl", encoding='utf-8')]
ds = ManifestCropDataset(rows, five=True)
for i in range(648, 780):
    print('start', i, flush=True)
    idx, crops, ok = ds[i]
    print('done', i, ok, tuple(crops.shape), float(crops.abs().mean()), flush=True)
