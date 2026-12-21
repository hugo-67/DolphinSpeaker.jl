"""How precise would a trajectory have to be for a phase-continuity test? Diagnostic only."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.metrics import roc_auc_score

from common import CACHE, OUT, SR, arrays, digest, load, read, save

IN=OUT/"injections"


def compare(meta):
    n=meta["pair"]
    z=load(CACHE/"injections/stimuli"/f"{n:03}.npz")
    a,b=meta["a"]-meta["begin"],meta["b"]-meta["begin"]
    noise=z["x"][meta["begin"]:meta["end"]]
    wave=noise[None,:]+meta["gain"]*z["signal"]
    wave=np.vstack([wave,noise])
    guard=int(.015*SR)
    width=int(.05*SR)
    assert a-guard>=width and wave.shape[1]-b-guard>=width
    left=slice(a-guard-width,a-guard)
    right=slice(b+guard,b+guard+width)
    t=np.arange(len(noise))/SR
    f=z["f"].astype(float)
    phase=np.cumsum(f)*2*np.pi/SR
    w=np.hanning(width)
    middle=np.hanning(b-a)
    band=np.exp(-2j*np.pi*t[None,a:b]*np.array([-555,-330,-225,225,330,555])[:,None])
    sign=np.random.default_rng(67+n).choice([-1,1])
    result=[]
    for off in (0.,1.,3.,23.4375,450.):
        trace=wave*np.exp(-1j*(phase+sign*off*t*2*np.pi))
        u=(trace[:,left]@w)*np.conj(trace[:,right]@w)
        still=u.real/(np.abs(u)+1.e-25)
        mix=trace[:,a:b]*middle
        signal=np.abs(mix.sum(1))**2
        side=np.median(np.abs(mix@band.T)**2,1)
        snr=10*np.log10((signal+1.e-24)/(side+1.e-24))
        result.append([still,snr])
    return result


def pair_stats(q):
    r=q[:,0]-q[:,1]
    y=np.r_[np.ones(len(q)),np.zeros(len(q))]
    return dict(n=len(q),paired=float((r>0).mean()+.5*(r==0).mean()),
                auc=roc_auc_score(y,np.r_[q[:,0],q[:,1]]),
                median_continuous_two_sham=np.median(q,0))


def main():
    meta=read(IN/"stimuli.json")
    with ThreadPoolExecutor(3) as pool:
        scores=np.asarray(list(pool.map(compare,meta)))
    assert scores.shape==(400,5,2,3)
    np.testing.assert_array_equal(scores[:,0,1,1],scores[:,0,1,2])
    arrays(IN/"oracle.npz",scores=scores,offset_hz=[0,1,3,23.4375,450],features=["phase","power"],
           columns=["one","two","sham"])
    parts={"all":np.ones(len(meta),bool),"echo":np.array([r["echo"]>0 for r in meta]),
           "quiet_gap":np.array([r["fade_db"]>=20 for r in meta]),
           "lower_level":np.array([r["energy_db_per_hann"]<9.5 for r in meta])}
    out={}
    for group,ix in parts.items():
        out[group]={}
        for j,hz in enumerate((0,1,3,23.4375,450)):
            out[group][str(hz)]={name:pair_stats(scores[ix,j,k,:]) for k,name in enumerate(("phase","power"))}
            if group=="all":
                print(hz,{k:(round(v["auc"],3),round(v["paired"],3)) for k,v in out[group][str(hz)].items()})
    save(IN/"oracle.json",dict(source=digest(IN/"stimuli.json"),diagnostic_only=True,results=out))


if __name__=="__main__":
    main()
