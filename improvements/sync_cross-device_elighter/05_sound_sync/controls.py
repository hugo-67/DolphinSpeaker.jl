"""False-accept test: every old-device file against the GoPro recorders of all other sessions (whole recording, blind search)."""
import os, sys, numpy as np, sessions as se, soundsync as ss
import pool
def have(f): 
    import hashlib; return os.path.exists(f"{ss.CACHE}/{hashlib.md5('|'.join(f'{x}{os.path.getsize(x)}' for x in f).encode()+b'v2').hexdigest()[:16]}.npy")
def one(q):
    s,i,r=q; O=ss.curves(se.S[s]["Old"][i]) if i>=0 else ss.curves(se.S[s]["B"][0]); R=ss.curves(se.S[r[0]][r[1]][0]); b=ss.blind(O,R); k=ss.link(O,R,b[0],step=20. if i>=0 else 30.)
    return s,i,r,b[1],b[1]/b[2],ss.accepted(k),k and (k["votes"],k["windows"],k["rival"],round(k["ratio"],2))
if __name__=="__main__":
    G=[(s,r) for s in se.S for r in "AB" if r in se.S[s] and have(se.S[s][r][0])]; J=[(s,i,g) for s in se.S for i in range(len(se.S[s].get("Old",[]))) if have(se.S[s]["Old"][i]) for g in G if g[0]!=s]+[(s,-1,g) for s,r in G if r=="B" for g in G if g[0][:10]!=s[:10]]
    with pool.pool(1.5,2) as ex: X=list(ex.map(one,J,chunksize=4))
    bad=[x for x in X if x[5]]; print(len(X),"wrong pairs tested,",len(bad),"accepted"); [print("  ACCEPTED",x) for x in bad]
    v=[x[6][0] for x in X if x[6]]; print("votes in wrong pairs:",{n:v.count(n) for n in sorted(set(v))},"highest peak ratio",max(x[6][3] for x in X if x[6]),"highest blind z",round(max(x[3] for x in X),1))
