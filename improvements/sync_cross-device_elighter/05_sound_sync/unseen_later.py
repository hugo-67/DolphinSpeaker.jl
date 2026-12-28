"""Later stretches of the unseen sessions (40 s of the old device, 45 s of A and B): is everything still lined up?"""
import csv, os, re, glob, numpy as np, sessions as se, soundsync as ss
from unseen import D
# seconds of sound in the recorder files before this one (from their sizes; the files themselves are not in the copy)
BEFORE={"2026-03-05_TT_Do_An_To/A/260305_002_0002.WAV":745.0109,
        "2026-03-05_TT_Do_An_To/B/260305_001_0002.WAV":745.0109,
        "2026-08-12_Double_7males/A/260812_001_0002.WAV":745.0109,
        "2026-08-12_Double_7males/A/260812_001_0003.WAV":1490.0219,
        "2026-08-12_Double_7males/B/260812_001_0002.WAV":745.0109,
        "2026-08-12_Double_7males/B/260812_001_0003.WAV":1489.9551,
        "2026-11-24_Single_Do_Gn_Ra/A/261124_001_0002.WAV":745.0109,
        "2026-11-24_Single_Do_Gn_Ra/A/261124_001_0003.WAV":1490.0219,
        "2026-11-24_Single_Do_Gn_Ra/B/261124_001_0002.WAV":745.0109,
        "2026-11-24_Single_Do_Gn_Ra/B/261124_001_0003.WAV":1490.0219,
        "2026-12-23_TT_7males/A/261223_001_0002.WAV":745.0777,
        "2026-12-23_TT_7males/A/261223_001_0003.WAV":1490.0219,
        "2026-12-23_TT_7males/B/261223_001_0002.WAV":745.0777,
        "2026-12-23_TT_7males/B/261223_001_0003.WAV":1490.0219}
M=[r for r in csv.DictReader(open(D+"manifest.csv")) if r["kind"]=="sound"]
def t0(r): return BEFORE.get("/".join(r["target"].split("/")[:2])+"/"+os.path.basename(r["source"]),0.)
S={}
for r in M: S.setdefault(r["target"].split("/")[0],[]).append(r)
for s,R in sorted(S.items()):
    p=f"results/unseen_{s}.csv"; K={x["rig"]:float(x["start_on_A_s"]) for x in csv.DictReader(open(p))}; print(f"== {s}: from the first 150 s: B {K['B']:+.3f}, old file 1 {K['Old']:+.3f}")
    o1=[r for r in R if "/Old_device/" in r["target"] and float(r["duration_s"])==150][0]; L=[r for r in R if float(r["duration_s"])<100]; olds=sorted((r for r in L if "/Old_device/" in r["target"]),key=lambda r:r["target"]); GA=sorted((r for r in L if "/A/" in r["target"]),key=lambda r:r["target"]); GB=sorted((r for r in L if "/B/" in r["target"]),key=lambda r:r["target"])
    for o,a,b in zip(olds,GA,GB):
        A,B,O=(ss.curves([D+x["target"]]) for x in (a,b,o)); ta,tb,to=t0(a)+float(a["start_s"]),t0(b)+float(b["start_s"]),float(o["start_s"])
        kb=ss.link(B,A,tb+K["B"]-ta,maxlag=2.,win=10,step=5); offB=kb["start"]+ta-tb; ka=ss.link(O,A,2.5,maxlag=2.4,win=10,step=5); k2=ss.link(O,B,2.5,maxlag=2.4,win=10,step=5); f=lambda k:f"{k['votes']}/{k['windows']} (rival {k['rival']})"
        sa,sb=ka["start"]+ta-to,k2["start"]+tb-to; n=se.name_s(o["source"])-se.name_s(o1["source"])
        print(f"   {ta/60:4.1f} min: B-A {offB:+.3f} s, change {1000*(offB-K['B']):+4.0f} ms, votes {f(kb)} | old file start on A {sa:9.3f}, votes {f(ka)}; through B {sb+offB:9.3f}, votes {f(k2)}; differ {1000*(sa-sb-offB):+.0f} ms; minus file-name time {sa-n:+.3f}")
