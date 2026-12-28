"""Short-file rule (search +-2 s around a hint): how often is it wrong at wrong moments, and how often right at the right one?"""
import numpy as np, sessions as se, soundsync as ss
import pool
T={"2026-12-16":[.316,361.129,721.877,1082.622,1443.376],"2026-02-06":[37.366,398.195,758.953,1119.712],"2025-12-05":[1.995,363.102,723.906,1084.641],"2025-11-26":[8.754,369.525,730.274,1091.049],"2025-10-24":[-31.363,329.501,690.245,1050.96],"2025-10-06":[-5.363,355.445,716.216,1076.94,1437.669]}
def rule(k): return bool(k and k["votes"]>=3 and k["votes"]>=2*k["rival"] and k["ratio"]>=1.3)
def one(q):
    s,i,seed=q; g=np.random.default_rng(seed); O=ss.curves(se.S[s]["Old"][i]); R=ss.curves(se.S[s]["A"][0]); out=[]
    for n in range(int(__import__('os').environ.get('N','6'))):
        L=int(g.uniform(20,100)*1000); a=int(g.integers(0,O.shape[1]-L)); o=O[:,a:a+L]; w=min(20.,L/3000); true=T[s][i]+a/1000
        k=ss.link(o,R,true+g.uniform(-1,1),maxlag=2.,win=w,step=w/2); out.append((L,"right",k,bool(k and abs(k["start"]-true)<.03)))
        wr=true+g.choice([-1,1])*g.uniform(20,300); k=ss.link(o,R,wr,maxlag=2.,win=w,step=w/2); out.append((L,"wrong",k,False))
    return out
if __name__=="__main__":
    with pool.pool(1.5,2) as ex: X=[y for x in ex.map(one,[(s,i,100*j+i) for j,s in enumerate(T) for i in range(len(T[s]))]) for y in x]
    print(len(X)//2,"right and as many wrong places")
    for nm,f in {"votes>=3, 2x rival, peak 1.3 (old)":rule,"votes>=3, 3x rival, peak 1.3":lambda k:k["votes"]>=3 and k["votes"]>=3*k["rival"] and k["ratio"]>=1.3,"votes>=3, 3x rival, peak 1.5":lambda k:k["votes"]>=3 and k["votes"]>=3*k["rival"] and k["ratio"]>=1.5,"votes>=4, 2x rival, peak 1.5":lambda k:k["votes"]>=4 and k["votes"]>=2*k["rival"] and k["ratio"]>=1.5,"votes>=4, 3x rival, peak 1.5":lambda k:k["votes"]>=4 and k["votes"]>=3*k["rival"] and k["ratio"]>=1.5,"votes>=half, 3x rival, peak 1.5":lambda k:k["votes"]>=max(3,.5*k["windows"]) and k["votes"]>=3*k["rival"] and k["ratio"]>=1.5}.items():
        r=[(f(x[2]),x[3]) for x in X if x[1]=="right" and x[2]]; w=[f(x[2]) for x in X if x[1]=="wrong" and x[2]]; print(f"  {nm:40s} right {sum(a for a,_ in r)}/{len(r)} (wrong answer {sum(a and not b for a,b in r)}), wrong places {sum(w)}/{len(w)}")
