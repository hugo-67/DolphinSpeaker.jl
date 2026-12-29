"""evaluate.main() with the scores of the methods that have not changed since the last run."""
import sys; sys.path.insert(0,".")
import json, time, numpy as np, evaluate as e
t=time.time(); old=json.loads((e.RESULTS/"answers.json").read_text())
with np.load(e.ARTIFACTS/"scores.npz") as f: S={}; [S.setdefault(k.split("|")[0],{}).__setitem__(k.split("|")[1],f[k].astype(float)) for k in f.files]
scores={m:s for m,s in S.items() if not m.startswith("ours and") and "taught" not in m}; tried={m:old["tried"][m] for m in scores if m in old["tried"]}; chosen={m:old["chosen"][m] for m in tried}
def take(name,tries):
    every={k:{q:e.auc(s[l],a,b) for q,(l,a,b) in e.QUESTIONS.items() if l in s} for k,s in tries.items()}; best=list(every)[-1]; scores[name],tried[name],chosen[name]=tries[best],every,best
draws={}
for size,way,draw in e.JOBS:
    if not e.tuned_file(size,way,draw).exists(): print("missing",size,way,draw); continue
    stages,neutral=e.tuned(size,way,draw); name=f"{e.NAMES[size]}, taught end to end" if way=="mixed" else f"{e.NAMES[size]}, taught with swapped water"
    take(name+(f", draw {draw}" if draw>1 else ""),stages)
    if draw==1 and neutral: take(f"{name}, judged in neutral water",{"1000 steps":neutral})
    draws.setdefault(name,[]).append(list(stages.values())[-1])
for name,some in draws.items():
    if len(some)>1: take(f"{name}, {len(some)} draws together",{"1000 steps":{k:np.mean([s[k] for s in some],0) for k in some[0]}})
for m in list(scores):
    if m.startswith(tuple(e.NAMES.values())): scores[f"ours and {m}"]=e.together(scores[e.OURS],scores[m])
if len(sys.argv)>1: e.DRAWS=int(sys.argv[1])
np.savez_compressed(e.ARTIFACTS/"scores.npz",**{f"{m}|{l}":v.astype(np.float32) for m,s in scores.items() for l,v in s.items()})
out=dict(old,methods=e.report(scores),chosen=chosen,tried=tried); print("report",round(time.time()-t),"s",flush=True)
out["new_water"]=e.new_water(scores); print("water",round(time.time()-t),"s",flush=True); out["second_opinion"]=e.second_opinion(scores)
(e.RESULTS/"answers.json").write_text(json.dumps(out,indent=1,default=float)+"\n"); print("done",round(time.time()-t),"s")
