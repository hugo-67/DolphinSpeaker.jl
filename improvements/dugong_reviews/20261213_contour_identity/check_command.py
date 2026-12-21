"""Re-run the ordinary file command on the deployment edge, a busy recording and the empty FLAC."""
import csv
import subprocess
import sys

import numpy as np

from common import CACHE, HERE, INV, OLD, OUT, SR, digest, parents, read, save
import detect
import data

KEYS = ("D1_120426/20260412_084505.flac","D1_120426/20260413_200000.flac","D1_120426/20260415_120000.flac")


def run():
    args = [sys.executable, "-B", "-u", str(HERE/"run.py"),"detect"]
    target = OUT/"cli"
    cut = detect.FROZEN["cuts"]["24/h"]
    subprocess.run([*args,*(str(data.ROOT/k) for k in KEYS),"--out",str(target/"whole"),"--score",repr(cut)],check=True)
    subprocess.run([*args,*(str(data.ROOT/k) for k in KEYS),"--out",str(target/"masked"),
                    "--masks",str(HERE/"example_mask.json")],check=True)
    subprocess.run([*args,*(str(data.ROOT/k) for k in KEYS),"--out",str(target/"native4"),"--batch","4"],check=True)


def verify():
    _,model = detect.weights()
    report = {"june":detect.parity(),"files":{}}
    t = parents("april_b",True)
    from common import crop
    for tag in ("whole","masked","native4"):
        path = OUT/"cli"/tag
        index = read(path/"scan.json")
        for k in KEYS:
            file = k.split("/")[-1]
            saved = index["files"][file]
            assert saved["seconds"]==INV[k]["frames"]/SR
            archive = crop(t,t["rec"]==k)
            v = detect.masked(archive,saved["intervals"],saved["seconds"])
            z = np.load(path/(file+".npz"))
            table = path/(file+".Table.1.selections.txt")
            with table.open() as f:
                rows = list(csv.DictReader(f,delimiter="\t"))
            assert len(rows)==saved["accepted"] and saved["digest"]==digest(table)
            if not v["ev"]:
                assert not rows and not len(z["score"])
                report["files"][tag+"/"+file]=dict(empty=True,alerts=0)
                continue
            score,kind,keep = detect.decide(v,model,index["score"])
            spans = np.array([(e["start"],e["end"]) for e in v["ev"]])
            if tag=="native4":
                from collections import Counter
                left,right = [Counter(map(tuple,r)) for r in (spans[keep],z["span"][z["accepted"]])]
                report["files"][tag+"/"+file]=dict(cached=len(spans),native=len(z["span"]),
                    cached_alerts=int(keep.sum()),native_alerts=len(rows),identical_spans=sum((left & right).values()))
                continue
            assert np.array_equal(spans,z["span"])
            assert np.array_equal(keep,z["accepted"])
            for r,i in zip(rows,np.flatnonzero(keep),strict=True):
                assert float(r["Score"])==z["score"][i] and float(r["Score"])>=index["score"]
                assert (r["Type"]=="trill")==kind[i]
                assert float(r["End Time (s)"])<=saved["seconds"]
                if tag=="masked":
                    assert any(a<=float(r["Begin Time (s)"])<=float(r["End Time (s)"])<=b for a,b in saved["intervals"])
            report["files"][tag+"/"+file] = dict(scanned=len(spans),max_score_delta=np.max(np.abs(z["score"]-score)),
                exact_mask=True,all_type_differences=int((kind!=z["trill"]).sum()),alerts=len(rows))
    save(OUT/"cli/parity.json",report)
    print(report)


if __name__=="__main__":
    if "--verify-only" not in sys.argv:
        run()
    verify()
