"""Line up a whole session: every recording's start on the clock of rig A, with the evidence and a verdict.
usage: solve.py SESSION [...]   -> prints and writes results/<session>.csv   (sessions are defined in sessions.py)"""
import sys, os, csv, time, numpy as np, soundfile as sf, sessions as se, soundsync as ss, lighter as li
HERE=os.path.dirname(os.path.abspath(__file__))
def note(k): return f"sound {k['votes']}/{k['windows']} windows, rival {k['rival']}, peak {k['ratio']:.1f}x"
def old_hears(presses,files,start):
    """A's lighter tone in this old recording at the expected moment: (time error, strength, ...) of the clearest press; None if no press falls into it"""
    out=[]; T=0.
    for f in files:
        D=ss.length(f)
        for p in presses:
            e=p["t0"]+6/li.FB-start-T
            if not 0<=e<=D-(p["t1"]-p["t0"]): continue
            a=max(0.,e-25); x,fs,_,_=next(ss.blocks(f,50+p["t1"]-p["t0"],a)); r=li.in_old(p,x,fs,e-a)
            if not r: continue
            b=li.edges(x-x.mean(0),fs,2*p["f0"],e-a,e-a+p["t1"]-p["t0"]); q=(b[0]-(e-6/li.FB-a),b[1]-(e-6/li.FB-a+p["t1"]-p["t0"]))
            out.append(((q[0]+q[1])/2,r[1],"edges") if b[2]>=20 and abs(q[0]-q[1])<.03 and abs(q[0])<.15 else (r[0],r[1],"phase"))         # edges are exact, phase matching only to about 0.1 s
        T+=D
    return max(out,key=lambda r:r[1],default=None)
def solve(d,name,save=True):
    t0=time.time(); rows=[]; A=ss.curves(d["A"][0]); PA=li.presses(d["A"][0]); refs=[(A,0.)]; good=[]
    rows.append(["A",1,0.,0.,"ok","reference"]); true=[p for p in PA if p["score"]>=40]
    if "B" in d:
        # B's start is given at its first sample: the windows give it for the middle of the session, the drift does the rest
        B=ss.curves(d["B"][0]); PB=li.presses(d["B"][0]); k=ss.link(B,A,ss.blind(B,A)[0],step=30. if B.shape[1]>600000 else 10.,parts=True); ok=ss.accepted(k); dr,why=k["drift"],note(k); s=k["start"]-(dr*1e-6*float(np.median(k["t"])) if len(k["t"]) and np.isfinite(dr) else 0.); al=li.alone(PA,PB); c=li.confirms(PA,PB,s) if ok else []
        if ok: v="ok" ; why+="; lighter "+(f"agrees ({len(c)} press{'es' if len(c)>1 else ''}, {1000*(np.median([q[0] for q in c])-s):+.0f} ms)" if c else "DISAGREES" if al else "not used"); v="check" if al and not c else "ok"
        elif al and abs(al[0]-k["added"])<.05: s,dr,v,why=al[0],np.nan,"ok",f"lighter and sound agree ({1000*(k['added']-al[0]):+.0f} ms), each found on its own; "+why
        elif al: s,dr,v,why=al[0],np.nan,"check","lighter only; "+why
        else: v,why="failed",why
        if c: true=[q[2] for q in c]
        elif al: true=[al[2]]
        rows.append(["B",1,s,dr,v,why]); 
        if v=="ok": refs.append((B,s))
    O=[ss.curves(f) for f in d.get("Old",[])]; nm=[se.name_s(f[0]) for f in d.get("Old",[])]; K=[None]*len(O); how=[""]*len(O); tone={}
    for i,o in enumerate(O):
        g=max((ss.blind(o,R)+(sh,) for R,sh in refs),key=lambda b:b[1]); k=ss.link(o,refs,g[0]+g[3],parts=True)
        if ss.accepted(k): K[i],how[i]=k,note(k)
        elif true:                                                                         # lighter and sound, each searched on its own
            pl=[q for p in true if p["t1"]-p["t0"]>.5 for q in li.places_in_old(p,d["Old"][i])]; near=lambda q:.05 if q[2]=="edges" else .25
            for q in sorted(pl,key=lambda q:-q[1])[:1]:
                if k and abs(k["added"]-q[0])<near(q): K[i],how[i]=k,f"lighter ({q[1]:.0f}x) and sound agree ({1000*(k['added']-q[0]):+.0f} ms{'' if q[2]=='edges' else ', lighter timed roughly'}), each found on its own; "+note(k)
                else: tone[i]=q
    base=[K[i]["start"]-nm[i] for i in range(len(O)) if K[i]]
    for i,o in enumerate(O):                                                               # short files: file-name time as a hint, +-2 s
        if K[i] is None and len(base)>=2:
            k=ss.link(o,refs,np.median(base)+nm[i],maxlag=2.,win=min(20.,o.shape[1]/ss.RATE/3),step=min(20.,o.shape[1]/ss.RATE/6),parts=True)
            if k and k["votes"]>=4 and k["votes"]>=2*k["rival"] and k["ratio"]>=1.5: K[i],how[i]=k,"near the file-name time: "+note(k)
    pts=[(t-np.mean(k["t"]),l-np.mean(k["l"])) for k in K if k and k["votes"]>=6 for t,l in zip(k["t"],k["l"])]; dr=float(np.sum([a*b for a,b in pts])/np.sum([a*a for a,_ in pts])*1e6) if pts else 0.
    odd=[K[i]["start"]-nm[i]-np.median(base) for i in range(len(O)) if K[i]]
    for i,k in enumerate(K):
        if not k:
            if i in tone: rows.append(["Old",i+1,float(tone[i][0]),dr,"check",f"lighter only ({tone[i][1]:.0f}x)"]); continue
            if base: rows.append(["Old",i+1,float(np.median(base)+nm[i]),dr,"check","NO sound match; only an estimate from the file-name time, +-1 s"])
            else: rows.append(["Old",i+1,np.nan,np.nan,"failed","no clear match"])
            continue
        s=k["start"]-dr*1e-6*(float(np.median(k["t"]))); r=old_hears(true,d["Old"][i],s); w=how[i]; v="ok"
        if r: w+="; lighter not audible" if r[1]<1.3 else f"; lighter heard ({r[1]:.1f}x, "+(f"{1000*r[0]:+.0f} ms)" if r[2]=="edges" else "too faint for exact timing)")
        if abs(K[i]["start"]-nm[i]-np.median(base))>2.: v="check"; w+="; far from the file-name time"
        rows.append(["Old",i+1,s,dr,v,w])
    print(f"== {name}   ({time.time()-t0:.0f} s)\n"+"\n".join(f"  {r[0]:3s} {r[1]}  start {r[2]:9.3f} s  drift {r[3]:+6.1f} ppm  {r[4]:6s} {r[5]}" for r in rows),flush=True)
    if save:
        os.makedirs(HERE+"/results",exist_ok=True); w=csv.writer(open(f"{HERE}/results/{name}.csv","w")); w.writerow("rig,recording,first_file,start_on_A_s,drift_ppm,verdict,evidence".split(","))
        for r in rows: w.writerow([r[0],r[1],d[r[0]][r[1]-1][0],*(round(x,4) for x in r[2:4]),*r[4:]])
    return rows
if __name__=="__main__":
    for s in sys.argv[1:]: solve(se.S[s],s)
