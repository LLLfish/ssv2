"""Compare local variants on the same test images; paper values are reference only."""
from pathlib import Path
import json,numpy as np
paper={'pe':{'bfree':92.2,'wildrf':99.4,'synthbuster':99.9},
       'moe':{'bfree':99.4,'wildrf':99.7,'synthbuster':100.0}}
lines=['# Four-source format calibration vs SaySee v2', '',
       'Table 1/2 AUROC in percent. Local snapshots and reference data differ. Type and content use legacy sources.',
       '','|Model|Dataset|N|Say|Old Format + Type + Content|Four-source Format only|Four-source full|Paper full|Local minus paper (pp)|',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|']
rms=[]
for m in paper:
    folder=Path('results')/m
    old=json.loads((folder/'legacy_refs_bicubic.json').read_text())
    f=folder/'format4_refs_bicubic.json'
    new=json.loads(f.read_text()) if f.exists() else None
    for name,target in paper[m].items():
        a=old['datasets'][name]
        begin=f"|{m}|{name}|{a['n']}|{a['say']*100:.4f}|{a['see']*100:.4f}|"
        if new:
            b=new['datasets'][name]
            with np.load(folder/f'bicubic_{name}.npz') as u,np.load(folder/f'format4_bicubic_{name}.npz') as v:
                for k in ['paths','labels','say','type','content']:
                    np.testing.assert_array_equal(u[k],v[k])
            lines.append(begin+f"{b['format']*100:.4f}|{b['see']*100:.4f}|{target:.1f}|{b['see']*100-target:+.4f}|")
        else:
            lines.append(begin+f"pending|pending|{target:.1f}|pending|")
    if new:
        fm=new['families']['format']
        assert fm['holdout_rows']==51*133
        rms.append(f"{m} format-only raw RMS on 51 holdout originals: {fm['held_rms']}. The paper uses 80 originals and sigma from 2510 shared held-out photos.")
lines.extend(['','## Format validation',*rms,'','S24 targets (24-set mAUC / 16-pair mean / gap / worst): PE 96.80 / 95.66 / 2.80 / 93.56; MoE 98.15 / 97.19 / 2.48 / 94.57. Requires separate 24-set protocol.'])
p=Path('results/format4_comparison.md')
p.with_suffix('.tmp').write_text('\n'.join(lines)+'\n')
p.with_suffix('.tmp').replace(p)
