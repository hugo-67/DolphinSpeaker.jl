"""Known sessions, but only their first SEC seconds (like the network samples): right, wrong or refused? usage: short_start.py SEC"""
import sys, numpy as np, soundfile as sf, sessions as se, soundsync as ss, lighter as li, solve, os, contextlib, io
import pool
T={"2026-12-16":(.342,.316),"2026-02-06":(-.576,37.366),"2025-12-05":(None,1.995),"2025-11-26":(None,8.754),"2025-10-24":(None,-31.363),"2025-10-06":(None,-5.363),"2025-09-30":(None,-.548)}
SEC=float(sys.argv[1]); C=ss.CACHE+"/short"; os.makedirs(C,exist_ok=True)
def cut(f,s,r):
    p=f"{C}/{s}_{r}_{SEC:.0f}.wav"
    if not os.path.exists(p):
        x,fs,_,_=next(ss.blocks(f,SEC)); sf.write(p,x[:int(SEC*fs)]/max(1,abs(x).max()),fs,subtype="FLOAT")
    return p
def one(q):
    s,g=q; d=se.S[s]; e={r:[[cut(d[r][0][0],s,r)]] for r in ("A","B","Old") if r in d}
    if g: e={"A":[[cut(se.S[g]["A"][0][0],g,"A")]],"Old":e["Old"]}
    e={r:v for r,v in e.items()}
    with contextlib.redirect_stdout(io.StringIO()): R=solve.solve(e,s,save=False)
    return s,g,[(r[0],round(float(r[2]),3),r[4],r[5]) for r in R[1:]]
if __name__=="__main__":
    import re
    se.name_s=lambda f:0
    wrong=len(sys.argv)>2; J=[(s,g) for s in T for g in T if g!=s] if wrong else [(s,None) for s in T]
    with pool.pool(3.,2) as ex:
        n=0
        for s,g,R in ex.map(one,J):
            if wrong: n+=1; [print("  wrong pair",s,g,r) for r in R if r[2]!="failed"]; continue
            for r in R: tr=T[s][0 if r[0]=="B" else 1]; print(f"{s} {r[0]:3s} true {tr:8.3f} found {r[1]:8.3f} {'RIGHT' if abs(r[1]-tr)<.05 else 'wrong' if r[2]!='failed' else '-':5s} {r[2]:6s} {r[3]}")
        if wrong: print(n,"wrong pairs done")
