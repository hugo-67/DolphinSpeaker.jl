"""Prototype: find the e-lighter's tone in ONE recorder file, without knowing its time or exact pitch.

The arc makes a steady tone and its overtones: f0, 2 f0, 3 f0, 4 f0 with f0 near 17.6 kHz (2 f0 = 35.2 kHz is the strongest).
Steps
 1. spectrum every 10 ms (20 ms windows, 50 Hz bins), in dB
 2. remove each frequency's own running background (constant hum lines disappear)
 3. subtract what the neighbouring frequencies do at that moment (clicks and splashes are broadband and disappear)
 4. for every pitch f0 add up its overtones, average over 0.6 s, take the best channel
 5. peaks above a threshold are events; start and end come from the 2 ms envelope around the found pitch
"""
import sys, numpy as np, soundfile as sf
from concurrent.futures import ThreadPoolExecutor
from scipy.fft import rfft, next_fast_len
from scipy.ndimage import uniform_filter1d, median_filter, maximum_filter1d
from scipy.signal import fftconvolve
WIN,HOP=0.020,0.010
F0=(14000.,24000.)          # pitch range searched
def spect(x,fs,fmax=96000.):
    n=int(round(WIN*fs)); h=int(round(HOP*fs)); w=np.hanning(n).astype(np.float32); m=1+(len(x)-n)//h; nb=int(min(fmax,fs/2)/(fs/n))
    out=np.empty((m,nb),np.float32)
    for a in range(0,m,2048):
        b=min(m,a+2048); idx=np.arange(n)[None]+h*np.arange(a,b)[:,None]
        X=rfft(x[idx]*w,axis=1,workers=-1)[:,:nb]; out[a:b]=10*np.log10(X.real**2+X.imag**2+1e-20)
    return out,fs/n,(np.arange(m)*h+n/2)/fs
def flatten(D,df):
    m=D.shape[0]; k=max(1,m//200) if m<6000 else 30                    # running background: median in ~4 s blocks, smoothed over blocks
    B=400; nb=max(1,-(-m//B)); med=np.array([np.median(D[i*B:(i+1)*B],0) for i in range(nb)])
    med=median_filter(med,size=(min(nb|1,5),1),mode="nearest"); D=D-med[np.minimum(np.arange(m)//B,nb-1)]
    r=int(round(600/df)); g=int(round(150/df))                          # neighbours: 150..600 Hz away on both sides
    s=np.cumsum(np.pad(D,((0,0),(r+1,r)),mode="edge"),1); N=D.shape[1]; i=np.arange(N)
    wide=s[:,i+2*r+1]-s[:,i]; near=s[:,i+r+g+1]-s[:,i+r-g]; return D-(wide-near)/(2*(r-g))
def comb(D,df,L=0.6):
    f0=np.arange(F0[0],F0[1],df/4); T=uniform_filter1d(np.clip(D,-6,25),int(L/HOP),axis=0); sc=np.zeros((D.shape[0],len(f0)),np.float32); h2=np.zeros_like(sc)
    for k in (1,2,3,4):
        j=np.round(k*f0/df).astype(int); ok=j<D.shape[1]-2
        v=np.maximum(np.maximum(T[:,j[ok]],T[:,j[ok]-1]*0.9),T[:,np.minimum(j[ok]+1,D.shape[1]-1)]*0.9); sc[:,ok]+=v
        if k==2: h2[:,ok]=v
    return f0,sc,h2
def edges(x,fs,f,t0,t1,pad=1.5):
    a=max(0,int((t0-pad)*fs)); b=min(len(x),int((t1+pad)*fs)); y=x[a:b].astype(np.float64); n=np.arange(len(y))
    h=np.hanning(int(fs*.004)|1); h/=h.sum(); e=np.abs(fftconvolve(y*np.exp(-2j*np.pi*f*n/fs),h,"same")); t=(a+n)/fs
    on=np.median(e[(t>t0+.1)&(t<t1-.1)]) if t1-t0>.3 else e.max(); bg=np.median(e[(t<t0-.3)|(t>t1+.3)]); k=np.flatnonzero(e>bg+(on-bg)*.5)
    k=k[(t[k]>t0-.4)&(t[k]<t1+.4)]; return (t[k[0]],t[k[-1]],20*np.log10(on/bg)) if len(k) else (t0,t1,0.)
def find(X,fs,chans,thr=14.,top=12,off=0.):
    def one(c):
        D,df,t=spect(X[:,c-1],fs); f0,sc,h2=comb(flatten(D,df),df); m,i=sc.max(1),sc.argmax(1); return np.c_[m,f0[i],np.full(len(t),c),h2[np.arange(len(t)),i]],t
    with ThreadPoolExecutor(len(chans)) as ex: R=list(ex.map(one,chans))                    # hydrophones side by side
    t=R[0][1]; B=np.stack([r[0] for r in R]); best=B[B[:,:,0].argmax(0),np.arange(len(t))]
    ev=[]; s=best[:,0].copy()
    while len(ev)<top:
        i=int(np.argmax(s)); 
        if s[i]<thr: break
        a=i; b=i; lim=max(thr*.5,s[i]*.5)
        while a>0 and best[a-1,0]>lim and abs(best[a-1,1]-best[i,1])<120: a-=1
        while b<len(s)-1 and best[b+1,0]>lim and abs(best[b+1,1]-best[i,1])<120: b+=1
        ev.append(dict(score=float(s[i]),t0=float(t[a]),t1=float(t[b]),f0=float(best[i,1]),ch=int(best[i,2]),h2=float(best[i,3]))); s[max(0,a-60):b+61]=-1e9
    q=np.percentile(best[:,0],[50,99,99.9]); return ev,q,best,t
if __name__=="__main__":
    f=sys.argv[1]; chans=[int(c) for c in sys.argv[2].split(",")]; dur=float(sys.argv[3]) if len(sys.argv)>3 else None
    fs=sf.info(f).samplerate; X,_=sf.read(f,stop=int(dur*fs) if dur else None,dtype="float32",always_2d=True)
    ev,q,_,_=find(X,fs,chans); print(f.split("/")[-1],"%.0f s"%(len(X)/fs),"background score median %.1f, 99%% %.1f, 99.9%% %.1f"%tuple(q))
    for e in ev:
        a,b,snr=edges(X[:,e["ch"]-1],fs,2*e["f0"],e["t0"],e["t1"]); print("   score %.1f  f0 %.0f Hz (2f0 part %.1f) ch%d  rough %.2f-%.2f s  edges %.3f-%.3f s (%.2f s)"%(e["score"],e["f0"],e["h2"],e["ch"],e["t0"],e["t1"],a,b,b-a))
