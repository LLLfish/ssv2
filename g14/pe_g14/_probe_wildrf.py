import sys, json, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from PIL import Image
rows = [json.loads(l) for l in open(ROOT / "work/manifests/wildrf.jsonl", encoding='utf-8')]
for i in range(640, 700):
    r = rows[i]
    p = Path(r['path'])
    try:
        size = p.stat().st_size
        with Image.open(p) as im:
            print(i, im.size, im.mode, p.suffix, size, flush=True)
    except Exception as e:
        print(i, 'ERR', type(e).__name__, str(e)[:80], flush=True)
