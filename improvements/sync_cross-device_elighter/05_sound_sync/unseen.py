"""Test on the short stretches copied from the network. usage: unseen.py [first letters of the session ...]"""
import glob, os, sys, solve
from sessions import U
D=U+"sync_cross-device/"
def run(only):
    for s in sorted(os.listdir(D)):
        if s.startswith("_") or not os.path.isdir(D+s) or (only and not any(s.startswith(a) for a in only)): continue
        d={}
        for r,n in (("A","A"),("B","B"),("Old_device","Old")):
            f=sorted(glob.glob(glob.escape(D+s+"/"+r)+"/*__0-150s.wav"))
            if f: d[n]=[[f[0]]]
        if "A" in d and len(d)>1: solve.solve(d,"unseen_"+s)
if __name__=="__main__": run(sys.argv[1:])
