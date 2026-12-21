"""Independent readback. No project scorer, labels API, model or pickle is imported here."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
ARCH=HERE.parents[1]/"dugong_contour_verifier_20261203/artifacts"
INV=json.loads((ARCH/"inventory.json").read_text())["recordings"]
RAW=json.loads((ARCH/"annotations.json").read_text())
TRUTH=defaultdict(list)
for v in RAW:
    if v["disposition"] in ("chirp","trill"):
        TRUTH[v["recording"]].append(v)
FIELDS=["matched","time50","joint","through","found","found_observed","typed","right_on_match"]


def compute(rows,refs,curves):
    n,m=len(refs),len(rows)
    if n==0 or m==0:
        return {},0,0
    kind=np.array([v["disposition"]=="trill" for v in refs],int)
    pred=np.array([v["Type"]=="trill" for v in rows],int)
    truth=np.array([[r["start_sample"]/48000,r["stop_sample"]/48000,r["low_hz"],r["high_hz"]] for r in refs])
    boxes=np.array([[float(r[k]) for k in ("Begin Time (s)","End Time (s)","Low Freq (Hz)","High Freq (Hz)")]
                    for r in rows])
    def iou(j):
        a,b=truth[:,j,None],truth[:,j+1,None]
        c,d=boxes[:,j],boxes[:,j+1]
        inter=np.maximum(0.,np.minimum(b,d)-np.maximum(a,c))
        return inter/((b-a)+(d-c)-inter)
    t,f=iou(0),iou(2)
    def match(q):
        hit=np.zeros(n,bool)
        typed=np.zeros(n,bool)
        if q.any():
            # Full rectangular cost matrix, zero-cost null edges. Verify
            # cardinality again with Hopcroft-Karp on the feasible graph.
            i,j=linear_sum_assignment(np.where(q,-(max(n,m)+2+t),0.))
            yes=q[i,j]
            hit[i[yes]]=True
            typed[i[yes]]=kind[i[yes]]==pred[j[yes]]
            assert hit.sum()==(maximum_bipartite_matching(csr_matrix(q),perm_type="column")>=0).sum()
        return hit,typed
    result={}
    q=t>=.30
    result["matched"],result["right_on_match"]=match(q)
    result["time50"]=match(t>=.50)[0]
    result["joint"]=match(q & (f>=.10))[0]
    result["typed"]=match(q & (kind[:,None]==pred))[0]
    reached=np.zeros(n,bool)
    observed=np.zeros(n,bool)
    for i,j in zip(*np.nonzero(t>0)):
        r=rows[j]
        if r["Source"]=="box":
            assert int(r["First frame"])==int(r["Last frame"])==-1
            continue
        first,last=int(r["First frame"]),int(r["Last frame"])
        token=(r["Parent"],first,last)
        if token not in curves["cache"]:
            start,end=curves["lookup"][r["Parent"]]
            raw=curves["frame"][start:end]
            ix=(raw>=first)&(raw<=last)
            y=curves["freq"][start:end][ix]
            raw=raw[ix]
            assert raw[0]==first and raw[-1]==last
            grid=np.arange(first,last+1)
            v=np.interp(grid,raw,y)
            if len(v)>=5:
                pad=np.pad(v,2,mode="edge")
                v=(pad[:-4]+2*pad[1:-3]+3*pad[2:-2]+2*pad[3:-1]+pad[4:])/9
            curves["cache"][token]=raw,grid*256/48000,v
        raw,time,y=curves["cache"][token]
        a,b,low,high=truth[i]
        grid=np.linspace(a,b,40)
        v=np.interp(grid,time,y,left=np.nan,right=np.nan)
        ok=(v>low-150)&(v<high+150)
        reached[i] |= ok.sum()>=20
        observed[i] |= (ok & np.isin(np.rint(grid/(256/48000)),raw)).sum()>=20
    result["through"]=reached
    result["found"]=result["matched"]|reached
    result["found_observed"]=result["matched"]|observed
    return {k:np.bincount(kind[v],minlength=2) for k,v in result.items()},int(q.any(0).sum()-result["matched"].sum()),int((q.sum(0)>1).sum())


def detector(pool):
    index=json.loads((OUT/"raven"/(pool+".json")).read_text())
    zpath=OUT/"raven"/(pool+".zip")
    assert index["zip_sha256"]==sha256(zpath.read_bytes()).hexdigest()
    with np.load(OUT/"tracks"/(pool+".npz")) as f:
        curves=dict(frame=f["frame"],freq=f["freq"],cache={})
        off,idx=f["offset"],np.flatnonzero(f["member"]==0)
        curves["lookup"]={uid:(off[i],off[i+1]) for uid,i in zip(f["pid"],idx,strict=True)}
    expected=index["expected"]
    result={}
    with zipfile.ZipFile(zpath) as z:
        assert len(z.namelist())==len(expected)*len(INV)
        for name,b in expected.items():
            totals={k:np.zeros(2,int) for k in FIELDS}
            n=dup=merge=0
            seen=set()
            zero=0
            parents=set()
            for key in sorted(INV):
                values=z.read(f"{name}/{key}.Table.1.selections.txt").decode()
                rows=list(csv.DictReader(io.StringIO(values),delimiter="\t"))
                end=INV[key]["frames"]/48000
                if end==0:
                    assert not rows
                zero+=not bool(rows)
                prev=-1
                bounds={}
                for rank,r in enumerate(rows,1):
                    a=float(r["Begin Time (s)"])
                    c=float(r["End Time (s)"])
                    assert 0<=a<c<=end and a>=prev and float(r["File Offset (s)"])==a
                    assert int(r["Selection"])==rank and int(r["Channel"])==1
                    assert key.endswith("/"+r["Begin File"]) and r["Table profile"]==name
                    assert 0<=float(r["Low Freq (Hz)"])<float(r["High Freq (Hz)"])<=24000
                    assert r["Type"] in ("chirp","trill") and r["ID"] not in seen
                    assert r["Parent"] in curves["lookup"] or r["Source"]=="box"
                    assert a>=bounds.get(r["Parent"],0.)-1.e-9
                    bounds[r["Parent"]]=c
                    parents.add(r["Parent"])
                    seen.add(r["ID"])
                    prev=a
                n+=len(rows)
                m,d,l=compute(rows,TRUTH[key],curves)
                for k,v in m.items():
                    totals[k]+=v
                dup+=d
                merge+=l
            got={k:v.tolist() for k,v in totals.items()}
            got.update(alerts=n,parents=len(parents),duplicates=dup,merge_risks=merge)
            for k,v in got.items():
                assert v==b[k], (pool,name,k,v,b[k])
            got["empty_tables"]=zero
            result[name]=got
            print(pool,name,got["matched"],got["found"],flush=True)
    return dict(digest=index["zip_sha256"],queues=result,tables=len(INV)*len(expected))


def main():
    out={p:detector(p) for p in ("june_b2","april_b")}
    (OUT/"raven"/"recount.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()
