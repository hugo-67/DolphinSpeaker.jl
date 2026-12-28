"""The lighter as an independent check of the sound match (and as fallback).
presses(files)        candidate presses in one GoPro recorder: first and last 4 minutes, any pitch
pair(PA,PB)           presses that appear in both recorders with the same pitch and length -> offset between them
in_old(press,...)     is A's tone in the old device's recording at the expected moment? matched in phase, compared with all other moments"""
import os, sys, pickle, hashlib, numpy as np, soundfile as sf
from scipy.signal import fftconvolve, firwin, upfirdn
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/../03_tone_detector"); import tonefind as tf, soundsync as ss
FB=4000; dur=lambda f:sf.info(f).frames/sf.info(f).samplerate
def base(x,fs,F):
    """x shifted down by F Hz and reduced to FB values per second (in blocks and in two steps, to save memory and time)"""
    d1={125:25,48:8}.get(fs//FB,1); d2=fs//FB//d1; N=2**20//d1*d1; E=np.exp(-2j*np.pi*((F/fs*np.arange(N))%1.)).astype(np.complex64); z=np.empty(len(x),np.complex64)
    for a in range(0,len(x),N): m=min(N,len(x)-a); z[a:a+m]=x[a:a+m]*(E[:m]*np.complex64(np.exp(-2j*np.pi*((F/fs*a)%1.))))
    if d1>1: z=upfirdn(firwin(d1*8+1,6000,fs=fs).astype(np.float32),z,1,d1)[4:4+-(-len(x)//d1)]
    return upfirdn(firwin(d2*20+1,FB*.4,fs=fs/d1).astype(np.float32),z,1,d2)[10:10+-(-len(x)//(d1*d2))]
def edges(X,fs,F,t0,t1):
    """start and end of the tone near t0..t1, from all hydrophones together (one alone fades in and out because of echoes)"""
    a=max(0,int((t0-1.)*fs)); Y=X[a:int((t1+1.)*fs)].astype(np.float64); n=np.arange(len(Y)); d=fs//2000; w=np.exp(-2j*np.pi*F*n/fs); s=f=0
    t=a/fs+np.arange(len(n[::d]))*d/fs; k=(t>t0-.3)&(t<t1+.3)
    for c in range(Y.shape[1]):
        def env(ms): h=np.hanning(int(fs*ms/1000)|1); return np.abs(fftconvolve(Y[:,c]*w,h/h.sum(),"same"))[::d]**2
        e,g=env(60),env(12); m=np.median(e[~k]) if (~k).any() else np.median(e); mg=np.median(g[~k]) if (~k).any() else np.median(g); s=s+e/m; f=f+g/mg
    s,f=10*np.log10(s/Y.shape[1]),10*np.log10(f/Y.shape[1]); i=int(np.argmax(np.where(k,s,-99))); h=max(f[max(0,i-60):i+60].max()/2,f[max(0,i-60):i+60].max()-14); b=f>h; l=r=i; gap=200
    while l>0 and b[max(0,l-gap):l].any(): l-=1
    while r<len(b)-1 and b[r+1:r+1+gap].any(): r+=1
    q=np.flatnonzero(b[l:r+1])+l
    return (t[q[0]],t[q[-1]],s[i]) if len(q) else (t[i],t[i],0.)
def presses(files,sec=240.,thr=13.):
    key=hashlib.md5(("|".join(files)+f"{sec}{thr}v4").encode()).hexdigest()[:16]; p=f"{ss.CACHE}/press_{key}.pkl"
    if os.path.exists(p): return pickle.load(open(p,"rb"))
    T0=np.cumsum([0]+[dur(f) for f in files]); out=[]; parts=[("start",0,0.)]; L=dur(files[-1])
    if T0[-1]>2*sec: parts.append(("end",len(files)-1,max(0.,L-sec)))
    for nm,i,a in parts:
        fs=sf.info(files[i]).samplerate; X,_=sf.read(files[i],start=int(a*fs),stop=int((a+sec)*fs),dtype="float32",always_2d=True); X=X[:,2:5] if X.shape[1]>=5 else X[:,:3]
        for e in tf.find(X,fs,[1,2,3],thr=thr,top=15)[0]:
            b=edges(X,fs,2*e["f0"],e["t0"],e["t1"])
            if b[1]-b[0]<.05: continue
            u=X[int(max(0,b[0]-.05)*fs):int((b[1]+.05)*fs),e["ch"]-1]; z=base(u,fs,2*e["f0"]); k=int((b[0]-max(0,b[0]-.05))*FB); z=z[k+6:k+int((b[1]-b[0])*FB)-6]
            out.append(dict(part=nm,score=e["score"],f0=e["f0"],t0=T0[i]+a+b[0],t1=T0[i]+a+b[1],snr=b[2],tone=z))
    pickle.dump(out,open(p,"wb")); return out
def pair(PA,PB,offset=None,tol=.05):
    """[(offset, combined score, press in A, press in B)], best first; offset = time in A minus time in B"""
    r=[]
    for a in PA:
        for b in PB:
            d0,d1=a["t0"]-b["t0"],a["t1"]-b["t1"]
            if a["part"]!=b["part"] or abs(a["f0"]-b["f0"])>60 or abs(d0-d1)>.04: continue
            o=(d0+d1)/2
            if offset is not None and abs(o-offset)>tol: continue
            r.append((o,a["score"]+b["score"],a,b))
    return sorted(r,key=lambda q:-q[1])
def in_old(press,x,fs,expect,search=.15):
    """x = old recording (samples x hydrophones). Returns best channel's (time - expect, strength relative to the strongest 1 % of all other moments, channel)"""
    r=press["tone"]; n=len(r)
    if n<300: return None
    t=np.arange(n)/FB; best=None
    for c in range(x.shape[1]):
        y=base(x[:,c]-x[:,c].mean(),fs,2*press["f0"]); p=np.sqrt(np.maximum(fftconvolve(np.abs(y)**2,np.ones(n),"valid"),1e-30)*np.sum(np.abs(r)**2)); q=0
        for df in np.arange(-2.4,2.41,.4): q=np.maximum(q,np.abs(fftconvolve(y,np.conj((r*np.exp(2j*np.pi*df*t))[::-1]),"valid"))/p)
        s=np.arange(len(q))/FB; near=np.abs(s-expect)<=search
        if not near.any(): continue
        far=np.abs(s-expect)>2.; i=np.flatnonzero(near)[np.argmax(q[near])]; v=(float(s[i]-expect),float(q[i]/q[far].max()),c+1,float(q[i]),float(np.mean(q[far]>=q[i])))
        if best is None or v[1]>best[1]: best=v
    return best

def confirms(PA,PB,offset): return [q for q in pair(PA,PB,offset) if q[1]>=40]           # two rigs, same moment, pitch and length
def alone(PA,PB):
    """offset from the lighter only: the best pair must be loud and far ahead of any pair that says something else"""
    p=pair(PA,PB)
    if not p or p[0][1]<100: return None
    o=[q[1] for q in p if abs(q[0]-p[0][0])>.05]; return p[0] if not o or p[0][1]>1.5*max(o) else None

def places_in_old(press,files,maxsec=300.):
    """where in the old recording is this press? Searched everywhere in its first minutes, no expectation used.
    [(start of the old recording on A's clock, clearness against the next best place, 'edges'|'phase')], only clear ones"""
    r=press["tone"]; n=len(r)
    if n<300: return []
    x,fs,_,_=next(ss.blocks(files[0],maxsec)); t=np.arange(n)/FB; L=press["t1"]-press["t0"]; Q=[]
    for c in range(x.shape[1]):
        y=base(x[:,c]-x[:,c].mean(),fs,2*press["f0"]); q=0; e=np.sqrt(np.maximum(fftconvolve(np.abs(y)**2,np.ones(n),"valid"),1e-30)*np.sum(np.abs(r)**2))
        for df in np.arange(-2.4,2.41,.4): q=np.maximum(q,np.abs(fftconvolve(y,np.conj((r*np.exp(2j*np.pi*df*t))[::-1]),"valid"))/e)
        i=int(np.argmax(q)); w=q.copy(); w[max(0,i-FB):i+FB]=0; Q.append((q[i]/w.max(),i/FB))
    m,at=max(Q)
    if m<2: return []                                                                       # hum next to the tone never gets there
    b=edges(x-x.mean(0),fs,2*press["f0"],at,at+L)
    if b[2]>=20 and abs(b[1]-b[0]-L)<.03: return [((press["t0"]-b[0]+press["t1"]-b[1])/2,float(m),"edges")]
    return [(press["t0"]+6/FB-at,float(m),"phase")]
