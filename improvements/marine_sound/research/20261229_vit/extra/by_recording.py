# Is the lead for Irrawaddy whistles there in each of the five recordings? The last number: all but the largest together. The border keeps 98% of the dugong calls. Writes nothing.
import sys; sys.path.insert(0,".")
import numpy as np, evaluate as e
with np.load("artifacts/scores.npz") as f: S={k.split("|")[0]:f[k].astype(float) for k in f.files if k.endswith("|irrawaddy")}
r=e.rec[e.irrawaddy]; names=sorted(set(r),key=lambda n:-(r==n).sum())
for n in names:
    i=np.flatnonzero(e.irrawaddy&(e.rec==n)); print(n,len(i),"whistles",{str(e.rows[j]["source"]) for j in i})
def shares(s):
    c=np.sort(s[e.call]); b=c[np.searchsorted(np.arange(1,len(c)+1)/len(c),0.02)]
    known=s<b; return [100*known[e.irrawaddy&(e.rec==n)].mean() for n in names]+[100*known[e.irrawaddy&(e.rec!=names[0])].mean()]
for k,s in S.items():
    if k in (e.OURS,e.VERSION_4) or "swapped" in k and "neutral" not in k: print(f"{k:78}",*(f"{x:6.0f}" for x in shares(s)))
