import sys; sys.path.insert(0,".")
import numpy as np, evaluate as e
with np.load("artifacts/scores.npz") as f: S={k:f[k].astype(float) for k in f.files}
m=lambda n,l:S[f"{n}|{l}"]
nets=["DINOv3 ViT-S, frozen, whole crop","DINOv3 ViT-L, frozen, whole crop","DINOv3 ViT-L, frozen, only the line","Bird-MAE ViT-B, frozen, as recorded","DINOv3 ViT-S, taught end to end","Bird-MAE ViT-B, taught end to end","DINOv3 ConvNeXt, taught end to end"]
c_in,c_out=e.within&e.of("call"),e.into&e.of("call"); w_in,w_out=e.within&e.of("irrawaddy"),e.into&e.of("irrawaddy")
print("Of 600 dugong calls still taken for one, if the border keeps 95% of the calls as recorded (question: sound from elsewhere?); and whistles called dugong at the border that loses 2% of calls")
for n in nets:
    s=m(n,"elsewhere"); b=np.quantile(s[e.call],0.05); i=m(n,"irrawaddy"); k=np.quantile(i[e.call],0.02)
    print(f"  {n:42} moved within {100*(s[c_in]>=b).mean():5.1f}%  into other water {100*(s[c_out]>=b).mean():5.1f}% | whistles taken for dugongs: as recorded {100*(i[e.irrawaddy]>=k).mean():5.1f}%, within {100*(i[w_in]>=k).mean():5.1f}%, in the dugong site's water {100*(i[w_out]>=k).mean():5.1f}%")
rng=np.random.default_rng(0); names,where=np.unique(e.rec,return_inverse=True)
draws=[np.bincount(rng.integers(len(names),size=len(names)),minlength=len(names))[where] for _ in range(400)]
z=lambda s:(s-s[e.real].mean())/s[e.real].std()
print("\nDugong site, version 4 with a second opinion (site lesson), AUC and lead over version 4")
for q in ("At the dugong site in April: real or wrong?","At the dugong site in June: real or wrong?"):
    _,a,b=e.QUESTIONS[q]; v=m(e.VERSION_4,"site"); base=np.array([e.auc(v,a*d,b*d) for d in (e.ones,*draws)]); print(q, round(base[0],3))
    for n in [e.OURS,e.WITH_COMPANY,"DINOv3 ViT-L, frozen, whole crop","Bird-MAE ViT-B, frozen, slowed down","DINOv3 ViT-S, taught end to end","Bird-MAE ViT-B, taught end to end","DINOv3 ConvNeXt, taught end to end"]:
        t=z(v)+z(m(n,"site")); g=np.array([e.auc(t,a*d,b*d) for d in (e.ones,*draws)]); d=g-base
        print(f"  and {n:42} {g[0]:.3f}  {d[0]:+.3f} ({np.percentile(d[1:],2.5):+.3f} to {np.percentile(d[1:],97.5):+.3f})")
print("\nHow alike are the opinions at the dugong site (judged sounds, rank correlation)")
from scipy.stats import spearmanr
j=e.judged&(e.april|e.june); L=[e.VERSION_4,e.OURS,"DINOv3 ViT-S, taught end to end","Bird-MAE ViT-B, taught end to end","DINOv3 ConvNeXt, taught end to end"]
for a in L: print("  ",f"{a:42}",[round(spearmanr(m(a,"site")[j],m(b,"site")[j])[0],2) for b in L])
print("\nBy trip: whistles recognised at the price of 2% of calls")
for n in [e.VERSION_4,e.OURS,*nets]:
    i=m(n,"irrawaddy"); k=np.quantile(i[e.call],0.02); print(f"  {n:42}",{t[10:]:round(100*(i[e.irrawaddy&(e.source==t)]<k).mean()) for t in np.unique(e.source[e.irrawaddy])})
