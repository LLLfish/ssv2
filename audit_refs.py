"""Check whether the input pool matches the public v2 quotas before strict runs."""
from collections import Counter
from pathlib import Path
import json
import sys
from saysee.conditions import FIG3_FORMAT_CONDITIONS

base=Path(sys.argv[1] if len(sys.argv)>1 else "work/manifests")
sources={"HDR+":(59,19),"FiveK":(43,16),"Wikimedia":(40,16),"Cube++":(22,14),
         "PASCALRAW":(18,8),"LSDIR":(11,4),"DIV2K":(10,0),"FODB":(8,3)}
types={"photograph":(4862,2510),"painting":(800,756),"illustration":(168,192),
       "3d_render":(327,340),"screenshot":(295,297),"document_page":(321,317)}
themes={"buildings":1588,"landscape":1389,"plants":1088,"vehicles":1034,"indoor":805,
        "people":783,"sky":731,"portraits":617,"animals":604,"objects":590,"food":495}
def load(name):
    return [json.loads(l) for l in (base/f"ref_{name}.jsonl").read_text().splitlines()]
def counts(rows,field):
    return {k:[sum(1 for r in rows if r.get(field,"unknown")==k and r["split"]==s)
               for s in ("fit","val")] for k in sorted({r.get(field,"unknown") for r in rows})}
fmt=load("format_fig3")
for row in fmt:
    if row.get("source_url","").startswith("https://commons.wikimedia.org/"):
        row.setdefault("source","Wikimedia")
group={}
for row in fmt:
    group.setdefault(row["ref_id"],[]).append(row)
for rows in group.values():
    assert Counter(r["condition"] for r in rows)==Counter(FIG3_FORMAT_CONDITIONS)
    assert len({(r["path"],r["split"]) for r in rows})==1
phot=load("type")
content=load("content")
report={}
for name,rows,key,expected in [("format",[rs[0] for rs in group.values()],"source",sources),
                                 ("type",phot,"condition",types)]:
    measured=counts(rows,key)
    report[name]=dict(measured=measured,target=expected,
                      match=measured=={k:list(v) for k,v in expected.items()})
measured=counts(content,"condition")
report["content"]=dict(measured=measured,target=themes,heldout_target=2510,
                        match=({k:v[0] for k,v in measured.items()}==themes and sum(v[1] for v in measured.values())==2510))
print(json.dumps(report,ensure_ascii=False,indent=2))
