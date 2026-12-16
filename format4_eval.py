from pathlib import Path
import sys
src=Path('rebuild.py').read_text()
head,tail=src.split('    def features(name):')
head=head.replace('references="legacy sources"', 'references="format4 + legacy type/content"')
tail=tail.replace('file=man/f"{name}.jsonl"', '''file=man/f"{name}.jsonl"
        if name=="ref_format_fig3":
            file=Path("work/multisource/format4.jsonl")
            rows=read(file)
            cache=out/"format4"
            x=np.load(cache/"format4.z.npy",mmap_mode="r")
            state=json.loads((cache/"format4.state.json").read_text())
            assert len(rows)==state["completed"]==len(x)==26999 and not state["failures"]
            assert state["manifest_sha256"]==hashlib.sha256(file.read_bytes()).hexdigest()
            assert np.isfinite(x).all() and (np.linalg.norm(x,axis=1)>0).all()
            return rows,x.astype(float)''')
tail=tail.replace('legacy_refs_{mode}', 'format4_refs_{mode}').replace('f"{mode}_{name}.npz"', 'f"format4_{mode}_{name}.npz"')
Path('run_format4.py').write_text(head+'    def features(name):'+tail)
