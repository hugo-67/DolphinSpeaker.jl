"""Line up recorders by the sound they share: voices, steps, splashes, dolphins. No lighter, clicker or clock needed.

curves(files)   loudness in 6 frequency bands, 1000 values per second, all hydrophones added up (cached)
blind(O,R)      where does O start on R's clock? Whole recording against whole recording, every possible lag
link(O,R,g)     precise answer near g: every 20 s window searches +-20 s on its own, then they vote
All times in seconds; "start" = moment on R's clock at which O's clock reads 0.
"""
import os, re, hashlib, tempfile, numpy as np, soundfile as sf
from scipy.fft import rfft, irfft, next_fast_len
from scipy.ndimage import uniform_filter1d
CACHE=os.environ.get("SYNC_CACHE",os.path.join(tempfile.gettempdir(),"sync_rigs")); os.makedirs(CACHE,exist_ok=True); RATE=1000
BANDS=[(1000,2000),(2000,4000),(4000,8000),(8000,14000),(14000,24000),(24000,40000)]; USE=[1,2,3,4]     # 2-24 kHz links best (tested)

def blocks(f,sec,t0=0.,t1=1e9):
    """(samples x hydrophones, rate) in pieces of `sec` seconds, each with 3 ms of overlap at its end; only t0..t1; .wav/.flac/.mat"""
    if f.lower().endswith(".mat"):
        import h5py; h=h5py.File(f,"r"); d=h["data"]; fs=500000; wide=d.shape[0]<d.shape[1]; n=max(d.shape); get=lambda a,b:(d[:3,a:b].T if wide else d[a:b,:3]).astype(np.float32)
    else:
        i=sf.info(f); fs,n=i.samplerate,i.frames; h=sf.SoundFile(f); c=slice(2,5) if i.channels>=5 else slice(0,3)
        def get(a,b): h.seek(a); return h.read(b-a,dtype="float32",always_2d=True)[:,c]
    step=int(sec*fs); w=3*fs//RATE
    for a in range(int(t0*fs),min(n,int(t1*fs)),step): yield get(a,min(n,a+step+w-fs//RATE)),fs,a,n

def length(f):
    """seconds"""
    if f.lower().endswith(".mat"):
        import h5py; h=h5py.File(f,"r"); return max(h["data"].shape)/500000
    i=sf.info(f); return i.frames/i.samplerate

def curves(files):
    """files = one continuous recording (several files without a gap). Returns bands x milliseconds."""
    key=hashlib.md5("|".join(f"{f}{os.path.getsize(f)}" for f in files).encode()+b"v2").hexdigest()[:16]; p=f"{CACHE}/{key}.npy"
    if os.path.exists(p): return np.load(p)
    out=[]
    for f in files:
        for x,fs,a,n in blocks(f,20):
            hop=fs//RATE; w=3*hop; m=(len(x)-w)//hop+1; 
            if m<1: continue
            idx=np.arange(w)[None]+hop*np.arange(m)[:,None]; win=np.hanning(w).astype(np.float32); P=0; x=x-x.mean(0)
            for c in range(x.shape[1]): X=rfft(x[:,c][idx]*win,axis=1,workers=4); P=P+X.real**2+X.imag**2
            fr=np.arange(P.shape[1])*fs/w; out.append(np.stack([np.log10(P[:,(fr>=lo)&(fr<hi)].sum(1)+1e-20) for lo,hi in BANDS]).astype(np.float32))
    E=np.concatenate(out,1); np.save(p,E); return E

def flat(E,ms=2000):
    """remove slow changes, bring every band to the same scale, limit extremes so that one bang cannot decide"""
    E=E.astype(np.float64); E=E-uniform_filter1d(E,ms+1,axis=1,mode="reflect"); return np.clip(E/(1.4826*np.median(np.abs(E),1,keepdims=True)+1e-9),-3,10)

def xcurve(o,r):
    """normalised match of o (bands x n) at every position of r (bands x m, m>=n)"""
    n,m=o.shape[1],r.shape[1]; N=next_fast_len(n+m); o=o-o.mean(1,keepdims=True)
    num=irfft((rfft(r,N,axis=1)*np.conj(rfft(o,N,axis=1))).sum(0),N)[:m-n+1]
    c=np.cumsum(np.pad(r,((0,0),(1,0))),1); c2=np.cumsum(np.pad(r*r,((0,0),(1,0))),1); s=c[:,n:]-c[:,:-n]; e=(c2[:,n:]-c2[:,:-n]-s*s/n).sum(0)
    return num/np.sqrt(np.maximum(e,1e-9)*np.sum(o*o))

def blind(O,R,piece=120.,ds=5):
    """start of O on R's clock from scratch. Pieces of O are searched over all of R (padded), their curves are added at equal start time."""
    d=lambda E:flat(E)[USE][:,:E.shape[1]//ds*ds].reshape(len(USE),-1,ds).mean(2); o,r=d(O),d(R); f=RATE/ds; n=int(piece*f); T0=o.shape[1]; tot=np.zeros(T0+r.shape[1]); cnt=np.zeros_like(tot)
    r=np.pad(r,((0,0),(n//2,n//2)))
    for a in range(0,max(1,T0-n//2),n):
        w=o[:,a:a+n]; q=xcurve(w,r); q=np.nan_to_num(q); q/=np.std(q); s=np.arange(len(q))-n//2-a+T0; k=(s>=0)&(s<len(tot)); tot[s[k]]+=q[k]; cnt[s[k]]+=1
    z=tot/np.sqrt(np.maximum(cnt,1)); i=int(np.argmax(z)); w=z.copy(); w[max(0,i-int(f)):i+int(f)]=-1; return (i-T0)/f,z[i],w.max()

def link(O,R,guess,maxlag=20.,win=20.,step=20.,tol=.020,parts=False):
    """R = curves of one recorder, or [(curves, shift), ...] for several already lined up (shift = their start on the common clock).
    dict: start (s), drift (ppm), votes (windows within 20 ms of the added-up result), rival (largest group elsewhere), ratio (peak against the next one)"""
    if not isinstance(R,list): R=[(R,0.)]
    o=flat(O)[USE]; n=int(win*RATE); ML=int(maxlag*RATE); L=[];T=[];S=np.zeros(2*ML+1); c=0
    for Rk,sh in R:
        r=flat(Rk)[USE]; g0=int(round((guess-sh)*RATE)); fr=guess-sh-g0/RATE
        for a in range(1000 if o.shape[1]>n+2000 else 0,o.shape[1]-n+1,int(step*RATE)):
            lo=a+g0-ML; hi=lo+n+2*ML; pl,pr=max(0,-lo),max(0,hi-r.shape[1])
            if hi-lo-pl-pr<n+ML: continue
            q=xcurve(o[:,a:a+n],np.pad(r[:,max(0,lo):min(hi,r.shape[1])],((0,0),(pl,pr)))); i=int(np.argmax(q)); S+=q/np.std(q); c+=1
            d=0 if i in (0,len(q)-1) else .5*(q[i-1]-q[i+1])/(q[i-1]-2*q[i]+q[i+1]); L.append((lo+i+d-a)/RATE+sh); T.append((a+n/2)/RATE)
    L,T=np.array(L),np.array(T)
    if len(L)==0: return None
    i=int(np.argmax(S)); w=S.copy(); w[max(0,i-150):i+150]=-1; d=0 if i in (0,len(S)-1) else .5*(S[i-1]-S[i+1])/(S[i-1]-2*S[i]+S[i+1]); top=(i+d-ML)/RATE+guess
    m=np.abs(L-top)<=tol; far=L[np.abs(L-top)>.060]                                     # sound paths differ by some ms; 60 ms away is another answer
    rival=max([int(np.sum(np.abs(far-v)<=tol)) for v in far],default=0); st=float(np.median(L[m])) if m.any() else top; dr=np.nan
    if m.sum()>=6: dr=float(np.polyfit(T[m],L[m],1)[0]*1e6)
    k=dict(start=st,drift=dr,votes=int(m.sum()),windows=len(L),rival=rival,added=float(top),ratio=float(S[i]/w.max()),spread=float(np.std(L[m])*1000) if m.any() else np.nan,z=float(S[i]/np.sqrt(c)))
    if parts: k["t"],k["l"]=T[m],L[m]
    return k

def accepted(k):
    """clear majority over any other answer, and the added-up curves point to the same place"""
    return bool(k and k["votes"]>=3 and k["votes"]>=3*k["rival"] and abs(k["added"]-k["start"])<.015 and k["ratio"]>=1.3)
