import json
d=json.load(open("results/answers.json")); m=d["methods"]
qs=list(m["DINOv3 ViT-S, taught with swapped water"]); qs.remove("in use")
short=lambda q:q[:44]
sel=["version 4 as it is","our 34 measurements of the sound itself"]+[k for k in m if "swapped" in k]
for q in qs:
    print("==",q)
    for k in sel:
        if q in m[k]:
            e=m[k][q]; o=e.get("better than ours by"); v=e.get("better than version 4 by")
            print(f"  {k:78}{e['auc']:.3f} ({e['between'][0]:.2f} to {e['between'][1]:.2f})"+(f"  ours {o[0]:+.3f} ({o[1]:+.3f} to {o[2]:+.3f})" if o else "")+(f"  v4 {v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})" if v else ""))
print("== in use", list(m[sel[0]]["in use"]))
for k in sel: print(f"  {k:78}",*(f"{x:6.1f}" for x in m[k]["in use"].values()))
print("== new water"); [print(f"  {k:78}",*(f"{x:6.1f}" for x in v.values())) for k,v in d["new_water"].items() if "swapped" in k or k in sel]
print("== second opinion"); [print(f"  {k:78}",*(f"{x['auc']:.3f} {x['lead'][0]:+.3f} ({x['lead'][1]:+.3f} to {x['lead'][2]:+.3f}) {x['removed']:.0f}%" for x in v.values())) for k,v in d["second_opinion"].items() if "taught" in k]
