import sys; sys.path.insert(0,".")
import numpy as np, evaluate as e, json
with np.load("artifacts/scores.npz") as f: S={}; [S.setdefault(k.split("|")[0],{}).__setitem__(k.split("|")[1],f[k].astype(float)) for k in f.files]
rng=np.random.default_rng(0); names,where=np.unique(e.rec,return_inverse=True)
draws=[np.bincount(rng.integers(len(names),size=len(names)),minlength=len(names))[where].astype(float) for _ in range(400)]
def known(s,w,lost=0.02):                      # weighted share of whistles below the border where this share of the calls is lost
    j=np.flatnonzero(e.call&(w>0)); j=j[np.argsort(s[j])]; c=np.cumsum(w[j])/w[j].sum(); b=s[j][np.searchsorted(c,lost)]
    q=e.irrawaddy&(w>0); return 100*(w[q]*(s[q]<b)).sum()/max(w[q].sum(),1e-9)
one=np.ones(len(e.rows)); ours=S[e.OURS]["irrawaddy"]; O={l:np.array([known(ours,w,l) for w in (one,*draws)]) for l in (0.01,0.02,0.05)}
def line(name,s):
    out=[]
    for l in (0.01,0.02,0.05):
        v=np.array([known(s,w,l) for w in (one,*draws)]); d=v-O[l]; out.append(f"{v[0]:5.1f}% lead {d[0]:+5.1f} ({np.nanpercentile(d[1:],2.5):+4.0f} to {np.nanpercentile(d[1:],97.5):+4.0f})")
    print(f"{name:62}"," | ".join(out), f" AUC {e.auc(s,*e.QUESTIONS['Dugong call or Irrawaddy whistle?'][1:]):.3f}")
print("whistles recognised if 1%, 2%, 5% of the calls may be lost, and the lead over our 34 measurements")
line(e.OURS,ours); line(e.VERSION_4,S[e.VERSION_4]["irrawaddy"])
for size in "SB":
    st,ne=e.tuned(size,"swapped")
    for k,s in st.items(): line(f"{e.NAMES[size]}, swapped water, {k}",s["irrawaddy"])
    line(f"{e.NAMES[size]}, swapped water, judged in neutral water",ne["irrawaddy"])
    line(f"ours and {e.NAMES[size]}, swapped water",S[f"ours and {e.NAMES[size]}, taught with swapped water"]["irrawaddy"])
line("DINOv3 ViT-L, frozen, only the line",S["DINOv3 ViT-L, frozen, only the line"]["irrawaddy"])
t=json.load(open("results/answers.json"))["tried"]
for k in t:
    if "swapped" in k: print(k,{n:{q[:28]:round(v,3) for q,v in d.items()} for n,d in t[k].items()})
