"""Time-ordered per-recording Raven tables. One directory per research queue inside each ZIP."""
import csv
import io
from pathlib import Path
import zipfile

import numpy as np

from common import INV, KINDS, OUT, POOLS, SR, digest, load, parents, read, save
from ranking import chosen, path, predictions
from segments import MODES, retrieve

DIR = OUT/"raven"
COLUMNS = ["Selection","View","Channel","Begin Time (s)","End Time (s)","Low Freq (Hz)","High Freq (Hz)",
           "Begin File","File Offset (s)","Type","Row","Source","Score S","Score C","Parent","ID",
           "First frame","Last frame","Table profile"]


def add(z,profile,indices,g,types,local,context,source):
    use=np.zeros(len(g),bool)
    use[indices]=True
    assert use.sum()==len(indices)
    for k in sorted(INV):
        ids = g.files.get(k, np.empty(0,int))
        sel = ids[use[ids]]
        rows = sel[np.argsort(g.boxes[sel,0],kind="stable")]
        buf = io.StringIO()
        w = csv.writer(buf,delimiter="\t",lineterminator="\n")
        w.writerow(COLUMNS)
        for rank,j in enumerate(rows,1):
            a,b,lo,hi=g.boxes[j]
            a,b=max(0.,a),min(b,INV[k]["frames"]/SR)
            assert b>a and lo<hi
            e=g.ev[j]
            left,right=(int(e["frame"][0]),int(e["frame"][-1])) if e else (-1,-1)
            w.writerow((rank,"Spectrogram 1",1,a,b,lo,hi,k.split("/")[1],a,KINDS[int(types[j])],j,
                    source[j],local[j],context[j],g.pid[j],g.uid[j],left,right,profile))
        info=zipfile.ZipInfo(f"{profile}/{k}.Table.1.selections.txt",date_time=(2026,12,13,0,0,0))
        z.writestr(info,buf.getvalue(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)


def run(pool):
    from metrics import Geometry
    p = predictions(path(pool))
    t = parents(pool)
    main = Geometry.from_table(t)
    dest = DIR/(pool+".zip")
    expected={}
    with zipfile.ZipFile(dest.with_suffix(".new"),mode="w") as z:
        rows = read(OUT/path(pool)/"summary.json")
        for a in ("C","S","G"):
            for n in ("24","28",1233,3452):
                name = f"parent_{a}_{n}"
                ids = chosen(p,a,n)
                add(z,name,ids,main,p["type_p"]>.5,p["score_S"],p["score_C"],["parent"]*len(main))
                expected[name]=rows[f"{a}_{n}"]
        routed=load(OUT/"routing"/pool/"predictions.npz")
        assert np.array_equal(routed["uid"],p["uid"])
        route_summary=read(OUT/"routing"/pool/"summary.json")
        for n in ("10","24","28",1233,3452):
            name=f"parent_R_{n}"
            ids=routed["R_order"][:n] if isinstance(n,int) else np.flatnonzero(routed[f"R_{n}"])
            source=np.where(p["type_p"]>.5,"local","context")
            add(z,name,ids,main,p["type_p"]>.5,p["score_S"],p["score_C"],source)
            expected[name]=route_summary[f"R_{n}"]
        results=read(OUT/"events"/pool/"summary.json")
        for m in MODES:
            part=retrieve(pool,t,m)
            pred=p if m=="grown" else predictions("events/"+pool+"/"+m)
            for n in (1233,3452,6166):
                name=f"event_{m}_{n}"
                add(z,name,pred["order_C"][:n],part.g,pred["type_p"]>.5,pred["score_S"],pred["score_C"],
                    ["event"]*len(part.g))
                expected[name]=results[m]["equal"][f"C_{n}"]
            if m not in ("conservative","grown"):
                continue
            folder=OUT/"fallback"/pool/m
            b=load(folder/"predictions.npz")
            primary=part.g.subset(b["primary"])
            other=len(b["uid"])-len(primary)
            assert np.array_equal(b["uid"][:len(primary)],primary.uid)
            combined=Geometry(b["rec"],b["pid"],b["uid"],b["boxes"],primary.ev+[None]*other)
            name=f"hybrid_{m}_6166"
            # On the backup row Score S is the local box score. Score C is unavailable.
            add(z,name,b["slots"],combined,b["type"],[*pred["score_S"][b["primary"]], *b["score"][len(primary):]],
                [*b["score"][:len(primary)], *(["-"]*other)], ["event"]*len(primary)+["box"]*other)
            expected[name]=read(folder/"summary.json")["hybrid"]
    dest.with_suffix(".new").replace(dest)
    save(DIR/(pool+".json"),dict(zip_sha256=digest(dest),expected=expected,files=len(INV)))
    print(pool,len(expected),"queues",len(INV),"tables each",flush=True)


def main():
    DIR.mkdir(exist_ok=True)
    for pool in POOLS:
        run(pool)


if __name__=="__main__":
    main()
